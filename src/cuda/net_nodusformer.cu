#include "ferminet/cuda/net.hpp"
#include "src/cuda/net_common.cuh"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace ferminet::cuda {

namespace {

constexpr double kRmsNormEps = 1e-5;
constexpr double kRbfCoreC = 0.3;
constexpr std::size_t kNumRbfShells = 12;
constexpr std::size_t kNumRbfInvPow = 3;
constexpr std::size_t kNumRbfPerSpin = 16;
constexpr std::size_t kPairFeatDim = 32;
constexpr unsigned int kFullMask = 0xffffffffu;

__device__ __constant__ double c_rbf_mus[kNumRbfShells] = {
    0.30, 0.50, 0.75, 1.05, 1.40, 1.80, 2.30, 2.90, 3.60, 4.40, 5.40, 6.60};
__device__ __constant__ double c_rbf_sigmas[kNumRbfShells] = {
    0.25, 0.28, 0.32, 0.38, 0.45, 0.52, 0.62, 0.72, 0.85, 1.00, 1.15, 1.35};
__device__ __constant__ double c_rbf_as[kNumRbfInvPow] = {0.30, 0.50, 1.00};
__device__ __constant__ double c_rbf_ps[kNumRbfInvPow] = {0.50, 1.00, 0.50};

__device__ __forceinline__ double warp_sum_nf(double val) {
  for (int offset = 16; offset > 0; offset >>= 1) {
    val += __shfl_xor_sync(kFullMask, val, offset);
  }
  return val;
}

__device__ __forceinline__ void eval_rbf_16_dev(double u,
                                                double vals[16],
                                                double d1[16],
                                                double d2[16]) {
  vals[0] = 1.0;
  if (d1) d1[0] = 0.0;
  if (d2) d2[0] = 0.0;

  const double s = sqrt(u + kRbfCoreC * kRbfCoreC);
  const double inv_s = 1.0 / s;
  const double s_prime = 0.5 * inv_s;
  const double s_dprime = -0.25 * (inv_s * inv_s * inv_s);

  for (int m = 0; m < static_cast<int>(kNumRbfShells); ++m) {
    const double sig = c_rbf_sigmas[m];
    const double inv_sig2 = 1.0 / (sig * sig);
    const double ds = s - c_rbf_mus[m];
    const double g = exp(-0.5 * inv_sig2 * ds * ds);
    vals[1 + m] = g;
    if (d1 || d2) {
      const double f_s = -inv_sig2 * ds * g;
      if (d1) d1[1 + m] = f_s * s_prime;
      if (d2) {
        const double f_ss = inv_sig2 * (inv_sig2 * ds * ds - 1.0) * g;
        d2[1 + m] = f_ss * (s_prime * s_prime) + f_s * s_dprime;
      }
    }
  }
  for (int m = 0; m < static_cast<int>(kNumRbfInvPow); ++m) {
    const double a = c_rbf_as[m];
    const double p = c_rbf_ps[m];
    const double w = 1.0 / (u + a * a);
    const double ip = pow(w, p);
    vals[13 + m] = ip;
    if (d1) d1[13 + m] = -p * ip * w;
    if (d2) d2[13 + m] = p * (p + 1.0) * ip * (w * w);
  }
}

template <typename T>
__device__ __forceinline__ void get_pair_jac_T(std::size_t b,
                                               std::size_t i,
                                               std::size_t j,
                                               std::size_t ne,
                                               const T* metric_b,
                                               double Ji[3][3],
                                               double Jj[3][3]) {
  if (!metric_b) {
    for (int c = 0; c < 3; ++c) {
      for (int a = 0; a < 3; ++a) {
        Ji[c][a] = (c == a) ? -1.0 : 0.0;
        Jj[c][a] = (c == a) ? 1.0 : 0.0;
      }
    }
  } else {
    const T* Li = metric_b + (b * ne + i) * 9;
    const T* Lj = metric_b + (b * ne + j) * 9;
    for (int c = 0; c < 3; ++c) {
      for (int a = 0; a < 3; ++a) {
        Ji[c][a] = -static_cast<double>(Li[a * 3 + c]);
        Jj[c][a] = static_cast<double>(Lj[a * 3 + c]);
      }
    }
  }
}

// =============================================================================
// 1. Basic Elementwise / RMSNorm / Pair-RBF Primal Kernels
// =============================================================================

template <typename T>
__global__ void tanh_bias_nf_kernel(const T* lin, const T* bias, T* out, std::size_t rows, std::size_t cols) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= rows * cols) return;
  const double v = static_cast<double>(lin[idx]) + static_cast<double>(bias[idx % cols]);
  out[idx] = static_cast<T>(tanh(v));
}

template <typename T>
__global__ void add_residual_g0_kernel(const T* g_in,
                                       const T* z_mlp,
                                       const T* g0,
                                       const T* g0_scale,
                                       T* out,
                                       std::size_t rows,
                                       std::size_t cols) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= rows * cols) return;
  double v = static_cast<double>(g_in[idx]) + static_cast<double>(z_mlp[idx]);
  if (g0_scale != nullptr) {
    v += static_cast<double>(g0_scale[idx % cols]) * static_cast<double>(g0[idx]);
  }
  out[idx] = static_cast<T>(v);
}

template <typename T>
__global__ void rmsnorm_primal_warp_kernel(const T* X,
                                           const T* scale,
                                           T* Y,
                                           std::size_t rows,
                                           std::size_t C) {
  const std::size_t row = (static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x) / 32;
  const int lane = threadIdx.x & 31;
  if (row >= rows || C == 0) return;

  const T* xr = X + row * C;
  T* yr = Y + row * C;
  double ms = 0.0;
  for (std::size_t c = lane; c < C; c += 32) {
    const double v = static_cast<double>(xr[c]);
    ms = fma(v, v, ms);
  }
  const double s = rsqrt(warp_sum_nf(ms) / static_cast<double>(C) + kRmsNormEps);
  for (std::size_t c = lane; c < C; c += 32) {
    yr[c] = static_cast<T>(static_cast<double>(scale[c]) * static_cast<double>(xr[c]) * s);
  }
}

template <typename T>
__global__ void build_pair_rbf_primal_kernel(std::size_t B_c,
                                             std::size_t ne,
                                             const T* d_ee,
                                             const T* d_spins,
                                             T* pair_f_out) {
  const std::size_t p_tot = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t npairs = ne * ne;
  if (p_tot >= B_c * npairs) return;
  const std::size_t p = p_tot % npairs;
  const std::size_t i = p / ne;
  const std::size_t j = p % ne;
  T* dst = pair_f_out + p_tot * kPairFeatDim;
  for (std::size_t m = 0; m < kPairFeatDim; ++m) dst[m] = T(0);
  if (i == j) return;

  const T* ee = d_ee + p_tot * 3;
  const double vx = static_cast<double>(ee[0]);
  const double vy = static_cast<double>(ee[1]);
  const double vz = static_cast<double>(ee[2]);
  const double u = vx * vx + vy * vy + vz * vz;
  double vals[16];
  eval_rbf_16_dev(u, vals, nullptr, nullptr);
  const bool same = (static_cast<double>(d_spins[i]) * static_cast<double>(d_spins[j]) > 0.0);
  const std::size_t off = same ? 0 : kNumRbfPerSpin;
  for (std::size_t m = 0; m < kNumRbfPerSpin; ++m) dst[off + m] = static_cast<T>(vals[m]);
}

// 1 thread per (b, h, i) pair-biased attention primal (optionally caches P[b, h, i, j]).
template <typename T>
__global__ void biased_attention_primal_kernel(std::size_t B_c,
                                               std::size_t ne,
                                               std::size_t H,
                                               std::size_t qk_dim,
                                               std::size_t v_dim,
                                               const T* Q,
                                               const T* K,
                                               const T* V,
                                               const T* bias,
                                               T* out,
                                               bool accum_out,
                                               T* probs_out) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= B_c * H * ne) return;
  const std::size_t i = idx % ne;
  std::size_t rem = idx / ne;
  const std::size_t h = rem % H;
  const std::size_t b = rem / H;

  const std::size_t d_qk = H * qk_dim;
  const std::size_t d_v = H * v_dim;
  const T* qi = Q + (b * ne + i) * d_qk + h * qk_dim;

  double max_z = -1.0e300;
  for (std::size_t j = 0; j < ne; ++j) {
    const T* kj = K + (b * ne + j) * d_qk + h * qk_dim;
    double z = static_cast<double>(bias[((b * ne + i) * ne + j) * H + h]);
    for (std::size_t m = 0; m < qk_dim; ++m) {
      z = fma(static_cast<double>(qi[m]), static_cast<double>(kj[m]), z);
    }
    if (z > max_z) max_z = z;
  }
  double sum_e = 0.0;
  for (std::size_t j = 0; j < ne; ++j) {
    const T* kj = K + (b * ne + j) * d_qk + h * qk_dim;
    double z = static_cast<double>(bias[((b * ne + i) * ne + j) * H + h]);
    for (std::size_t m = 0; m < qk_dim; ++m) {
      z = fma(static_cast<double>(qi[m]), static_cast<double>(kj[m]), z);
    }
    sum_e += exp(z - max_z);
  }
  const double inv_s = 1.0 / sum_e;

  T* oi = out + (b * ne + i) * d_v + h * v_dim;
  for (std::size_t d = 0; d < v_dim; ++d) {
    double acc = accum_out ? static_cast<double>(oi[d]) : 0.0;
    for (std::size_t j = 0; j < ne; ++j) {
      const T* kj = K + (b * ne + j) * d_qk + h * qk_dim;
      double z = static_cast<double>(bias[((b * ne + i) * ne + j) * H + h]);
      for (std::size_t m = 0; m < qk_dim; ++m) {
        z = fma(static_cast<double>(qi[m]), static_cast<double>(kj[m]), z);
      }
      const double p = exp(z - max_z) * inv_s;
      if (d == 0 && probs_out != nullptr) {
        probs_out[((b * H + h) * ne + i) * ne + j] = static_cast<T>(p);
      }
      const T* vj = V + (b * ne + j) * d_v + h * v_dim;
      acc = fma(p, static_cast<double>(vj[d]), acc);
    }
    oi[d] = static_cast<T>(acc);
  }
}

// Scatter spin-channel rows [B_c, ns, K*M] -> [B_c, K, N, M] after multiplying by envelope (and optional bias).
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
  if (idx >= total) return;
  const std::size_t m = idx % M;
  std::size_t rem = idx / M;
  const std::size_t k = rem % k_tot;
  rem /= k_tot;
  const std::size_t il = rem % ns;
  const std::size_t b = rem / ns;

  const std::size_t col = k * M + m;
  const std::size_t src_i = (b * ns + il) * (k_tot * M) + col;
  const double lv = static_cast<double>(lin_ch[src_i]) + (bias ? static_cast<double>(bias[col]) : 0.0);
  if (lin_plus_bias_out) lin_plus_bias_out[src_i] = static_cast<T>(lv);
  const double val = lv * static_cast<double>(env_ch[src_i]);
  dst_b_k_n_m[((b * k_tot + k) * ne + (s0 + il)) * M + m] = static_cast<T>(val);
}

// Assemble full A[b, k, i, j] = A_1e[b, k, i, j] + sum_r P[b, k, i, r] * V[k, r, j]
template <typename T>
__global__ void assemble_lowrank_A_kernel(std::size_t B_c,
                                          std::size_t k_tot,
                                          std::size_t ne,
                                          std::size_t rank,
                                          const T* a1e,
                                          const T* plr,
                                          const T* v_mat,
                                          T* full_A) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t total = B_c * k_tot * ne * ne;
  if (idx >= total) return;
  const std::size_t j = idx % ne;
  std::size_t rem = idx / ne;
  const std::size_t i = rem % ne;
  rem /= ne;
  const std::size_t k = rem % k_tot;
  const std::size_t b = rem / k_tot;

  double acc = static_cast<double>(a1e[idx]);
  const T* p_row = plr + ((b * k_tot + k) * ne + i) * rank;
  const T* v_k = v_mat + k * rank * ne;
  for (std::size_t r = 0; r < rank; ++r) {
    acc = fma(static_cast<double>(p_row[r]), static_cast<double>(v_k[r * ne + j]), acc);
  }
  full_A[idx] = static_cast<T>(acc);
}

// FP64-promoted per-matrix LU slogdet + optional inverse A^{-1} (works for arbitrary N <= 128).
// 1 thread per (b, k) matrix -> zero shared memory limits, exact FP64 pivoting!
template <typename T>
__global__ void fp64_slogdet_and_inv_kernel(std::size_t M_mats,
                                            std::size_t N,
                                            const T* A_mats,
                                            double* lu_scratch,
                                            int* piv_scratch,
                                            double* signs_out,
                                            double* logdets_out,
                                            double* ainv_out) {
  const std::size_t m = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (m >= M_mats) return;

  const std::size_t nn = N * N;
  double* lu = lu_scratch + m * nn;
  int* piv = piv_scratch + m * N;
  const T* src = A_mats + m * nn;
  for (std::size_t i = 0; i < nn; ++i) lu[i] = static_cast<double>(src[i]);
  for (std::size_t i = 0; i < N; ++i) piv[i] = static_cast<int>(i);

  int sign_i = 1;
  bool singular = false;
  for (std::size_t k = 0; k < N; ++k) {
    std::size_t p_row = k;
    double max_a = fabs(lu[k * N + k]);
    for (std::size_t r = k + 1; r < N; ++r) {
      const double v = fabs(lu[r * N + k]);
      if (v > max_a) {
        max_a = v;
        p_row = r;
      }
    }
    if (max_a == 0.0) {
      singular = true;
      break;
    }
    if (p_row != k) {
      sign_i = -sign_i;
      const int tp = piv[k];
      piv[k] = piv[p_row];
      piv[p_row] = tp;
      for (std::size_t c = 0; c < N; ++c) {
        const double tmp = lu[k * N + c];
        lu[k * N + c] = lu[p_row * N + c];
        lu[p_row * N + c] = tmp;
      }
    }
    const double diag = lu[k * N + k];
    if (diag < 0.0) sign_i = -sign_i;
    const double inv_d = 1.0 / diag;
    for (std::size_t r = k + 1; r < N; ++r) {
      const double f = lu[r * N + k] * inv_d;
      lu[r * N + k] = f;
      for (std::size_t c = k + 1; c < N; ++c) {
        lu[r * N + c] = fma(-f, lu[k * N + c], lu[r * N + c]);
      }
    }
  }

  if (singular) {
    signs_out[m] = 0.0;
    logdets_out[m] = -INFINITY;
    if (ainv_out) {
      double* inv = ainv_out + m * nn;
      for (std::size_t i = 0; i < nn; ++i) inv[i] = 0.0;
    }
    return;
  }

  double ld = 0.0;
  for (std::size_t k = 0; k < N; ++k) ld += log(fabs(lu[k * N + k]));
  signs_out[m] = static_cast<double>(sign_i);
  logdets_out[m] = ld;

  if (ainv_out) {
    double* inv = ainv_out + m * nn;
    // Solve A * X = I column by column: P A = L U -> L U x = P e_col
    for (std::size_t col = 0; col < N; ++col) {
      // Forward substitution L y = P e_col (store y temporarily in column `col` of inv)
      for (std::size_t r = 0; r < N; ++r) {
        double y = (piv[r] == static_cast<int>(col)) ? 1.0 : 0.0;
        for (std::size_t k = 0; k < r; ++k) {
          y = fma(-lu[r * N + k], inv[k * N + col], y);
        }
        inv[r * N + col] = y;
      }
      // Backward substitution U x = y
      for (std::size_t r = N; r-- > 0;) {
        double x = inv[r * N + col];
        for (std::size_t k = r + 1; k < N; ++k) {
          x = fma(-lu[r * N + k], inv[k * N + col], x);
        }
        inv[r * N + col] = x / lu[r * N + r];
      }
    }
  }
}

// Combine K determinants via logsumexp + post-det jastrow + state_scale, optionally writing
// dA_k = w_k * A^{-T} * walker_weight for VJP (`state_idx` selects state `0 .. num_states-1`).
template <typename T>
__global__ void combine_logsumexp_primal_vjp_kernel(std::size_t B_c,
                                                    std::size_t k_tot,
                                                    std::size_t K_det,
                                                    std::size_t ne,
                                                    const double* signs_k,
                                                    const double* logdets_k,
                                                    const double* ainv_k,
                                                    const T* j_simple,
                                                    const T* j_neural,
                                                    double state_scale,
                                                    const T* walker_weights,
                                                    T* sign_out,
                                                    T* log_abs_out,
                                                    T* dA_out,
                                                    std::size_t state_idx = 0) {
  const std::size_t b = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (b >= B_c) return;

  const std::size_t k_base = state_idx * K_det;
  const std::size_t k0 = b * k_tot + k_base;
  double max_ld = -INFINITY;
  for (std::size_t k = 0; k < K_det; ++k) {
    if (logdets_k[k0 + k] > max_ld) max_ld = logdets_k[k0 + k];
  }
  double sum_s = 0.0;
  if (isfinite(max_ld)) {
    for (std::size_t k = 0; k < K_det; ++k) {
      sum_s += signs_k[k0 + k] * exp(logdets_k[k0 + k] - max_ld);
    }
  }
  const double sgn = (sum_s > 0.0) ? 1.0 : ((sum_s < 0.0) ? -1.0 : 0.0);
  double la = (sum_s == 0.0) ? -INFINITY : (log(fabs(sum_s)) + max_ld);
  if (j_simple) la += static_cast<double>(j_simple[b]);
  if (j_neural) la += static_cast<double>(j_neural[b]);
  la += state_scale;
  if (sign_out) sign_out[b] = static_cast<T>(sgn);
  if (log_abs_out) log_abs_out[b] = static_cast<T>(la);

  if (dA_out && ainv_k) {
    const double ww = walker_weights ? static_cast<double>(walker_weights[b]) : 1.0;
    const double inv_sum = (sum_s != 0.0 && isfinite(max_ld)) ? (1.0 / sum_s) : 0.0;
    const std::size_t nn = ne * ne;
    const std::size_t kb = b * k_tot;
    for (std::size_t k = 0; k < k_tot; ++k) {
      const bool in_state = (k >= k_base && k < k_base + K_det);
      const double wk = (in_state && inv_sum != 0.0)
                            ? (signs_k[kb + k] * exp(logdets_k[kb + k] - max_ld) * inv_sum * ww)
                            : 0.0;
      const double* inv = ainv_k + (kb + k) * nn;
      T* dAk = dA_out + (kb + k) * nn;
      for (std::size_t i = 0; i < ne; ++i) {
        for (std::size_t j = 0; j < ne; ++j) {
          dAk[i * ne + j] = static_cast<T>(wk * inv[j * ne + i]);
        }
      }
    }
  }
}

// Neural pair Jastrow context builder (primal): pctx [B_c * N*N, 32 + 2*d_u]
template <typename T>
__global__ void build_nj_pctx_primal_kernel(std::size_t B_c,
                                            std::size_t ne,
                                            std::size_t d_u,
                                            const T* pair_f,
                                            const T* u_ctx,
                                            T* pctx_out) {
  const std::size_t p_tot = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t npairs = ne * ne;
  if (p_tot >= B_c * npairs) return;
  const std::size_t b = p_tot / npairs;
  const std::size_t p = p_tot % npairs;
  const std::size_t i = p / ne;
  const std::size_t j = p % ne;
  const std::size_t pair_in = kPairFeatDim + 2 * d_u;
  T* dst = pctx_out + p_tot * pair_in;
  if (i == j) {
    for (std::size_t c = 0; c < pair_in; ++c) dst[c] = T(0);
    return;
  }
  const T* pf = pair_f + p_tot * kPairFeatDim;
  for (std::size_t c = 0; c < kPairFeatDim; ++c) dst[c] = pf[c];
  const T* ui = u_ctx + (b * ne + i) * d_u;
  const T* uj = u_ctx + (b * ne + j) * d_u;
  for (std::size_t c = 0; c < d_u; ++c) {
    const double a = static_cast<double>(ui[c]);
    const double bv = static_cast<double>(uj[c]);
    const double diff = a - bv;
    dst[kPairFeatDim + c] = static_cast<T>(0.5 * (a + bv));
    dst[kPairFeatDim + d_u + c] = static_cast<T>(0.5 * diff * diff);
  }
}

template <typename T>
__global__ void nj_damped_tanh_sum_primal_kernel(std::size_t B_c,
                                                 std::size_t ne,
                                                 double scale,
                                                 double alpha,
                                                 const T* d_ee,
                                                 const T* z_mat,
                                                 T* j_out,
                                                 const T* walker_weights,
                                                 T* dz_out) {
  const std::size_t b = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (b >= B_c) return;
  const std::size_t npairs = ne * ne;
  const double ww = walker_weights ? static_cast<double>(walker_weights[b]) : 1.0;
  double sum = 0.0;
  for (std::size_t i = 0; i < ne; ++i) {
    for (std::size_t j = 0; j < ne; ++j) {
      const std::size_t idx = b * npairs + i * ne + j;
      if (i == j) {
        if (dz_out) dz_out[idx] = T(0);
        continue;
      }
      const T* ee = d_ee + idx * 3;
      const double u_sq = static_cast<double>(ee[0]) * static_cast<double>(ee[0]) +
                          static_cast<double>(ee[1]) * static_cast<double>(ee[1]) +
                          static_cast<double>(ee[2]) * static_cast<double>(ee[2]);
      const double gd = scale / (1.0 + alpha * u_sq);
      const double tv = tanh(static_cast<double>(z_mat[idx]));
      sum += 0.5 * gd * tv;
      if (dz_out) dz_out[idx] = static_cast<T>(0.5 * gd * (1.0 - tv * tv) * ww);
    }
  }
  if (j_out) j_out[b] = static_cast<T>(sum);
}

// =============================================================================
// 2. Forward-Laplacian Jet Kernels (5-plane 1e, 8-plane pair, Attention, Low-Rank Det)
// =============================================================================

template <typename T>
__global__ void extract_1e_feat_5p_kernel(std::size_t B_c,
                                          std::size_t ne,
                                          std::size_t d1_in,
                                          ConstDeviceJetView<T> ae_feat_full,
                                          const T* d_spins,
                                          DeviceJetView<T> feat_5p) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t d_in = d1_in + 1;
  if (idx >= B_c * ne * d_in) return;
  const std::size_t c = idx % d_in;
  std::size_t rem = idx / d_in;
  const std::size_t i = rem % ne;
  const std::size_t b = rem / ne;

  if (c == d1_in) {
    feat_5p.val_ptr(b)[i * d_in + c] = d_spins[i];
    feat_5p.grad_ptr(b, 0)[i * d_in + c] = T(0);
    feat_5p.grad_ptr(b, 1)[i * d_in + c] = T(0);
    feat_5p.grad_ptr(b, 2)[i * d_in + c] = T(0);
    feat_5p.lap_ptr(b)[i * d_in + c] = T(0);
    return;
  }
  feat_5p.val_ptr(b)[i * d_in + c] = ae_feat_full.val_ptr(b)[i * d1_in + c];
  feat_5p.grad_ptr(b, 0)[i * d_in + c] = ae_feat_full.grad_ptr(b, 3 * i + 0)[i * d1_in + c];
  feat_5p.grad_ptr(b, 1)[i * d_in + c] = ae_feat_full.grad_ptr(b, 3 * i + 1)[i * d1_in + c];
  feat_5p.grad_ptr(b, 2)[i * d_in + c] = ae_feat_full.grad_ptr(b, 3 * i + 2)[i * d1_in + c];
  feat_5p.lap_ptr(b)[i * d_in + c] = ae_feat_full.lap_ptr(b)[i * d1_in + c];
}

template <typename T>
__global__ void add_g0_scale_jet_5p_kernel(std::size_t B_c,
                                           std::size_t ne,
                                           std::size_t d_g,
                                           const T* g0_scale,
                                           ConstDeviceJetView<T> g0_5p,
                                           DeviceJetView<T> g_5p) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= B_c * 5 * ne * d_g) return;
  const std::size_t c = idx % d_g;
  std::size_t rem = idx / d_g;
  const std::size_t i = rem % ne;
  rem /= ne;
  const std::size_t pl = rem % 5;
  const std::size_t b = rem / 5;
  const double sc = static_cast<double>(g0_scale[c]);
  T* dst = g_5p.data() + (b * 5 + pl) * ne * d_g + i * d_g + c;
  const T* src = g0_5p.data() + (b * 5 + pl) * ne * d_g + i * d_g + c;
  *dst = static_cast<T>(static_cast<double>(*dst) + sc * static_cast<double>(*src));
}

// Exact RMSNorm Forward-Laplacian for any DeviceJetView<T> (5-plane or (3N+2)-plane).
// 1 warp per (b, token).
template <typename T>
__global__ void rmsnorm_jet_warp_kernel(ConstDeviceJetView<T> X,
                                        const T* scale,
                                        DeviceJetView<T> Y) {
  const std::size_t B_c = X.batch_size();
  const std::size_t D = X.coord_dim();
  const std::size_t T_tok = X.num_tokens();
  const std::size_t C = X.channels();

  const std::size_t bt = (static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x) / 32;
  const int lane = threadIdx.x & 31;
  if (bt >= B_c * T_tok || C == 0) return;

  const std::size_t b = bt / T_tok;
  const std::size_t t = bt % T_tok;
  const double inv_c = 1.0 / static_cast<double>(C);

  const T* x = X.val_ptr(b) + t * C;
  const T* lx = X.lap_ptr(b) + t * C;
  T* y_out = Y.val_ptr(b) + t * C;
  T* ly_out = Y.lap_ptr(b) + t * C;

  double ms = 0.0;
  for (std::size_t c = lane; c < C; c += 32) {
    const double xv = static_cast<double>(x[c]);
    ms = fma(xv, xv, ms);
  }
  const double s = rsqrt(warp_sum_nf(ms) * inv_c + kRmsNormEps);

  double beta_acc = 0.0;
  for (std::size_t c = lane; c < C; c += 32) {
    const double yu = static_cast<double>(x[c]) * s;
    y_out[c] = static_cast<T>(static_cast<double>(scale[c]) * yu);
    beta_acc = fma(yu, static_cast<double>(lx[c]), beta_acc);
  }
  const double beta = warp_sum_nf(beta_acc) * inv_c;

  // Initialize ly_out with s * (lx - yu * beta) and accumulate -2*s^2 * sum_k alpha_k g_k + s^2 * yu * sum_quad
  for (std::size_t c = lane; c < C; c += 32) {
    const double yu = static_cast<double>(x[c]) * s;
    ly_out[c] = static_cast<T>(s * (static_cast<double>(lx[c]) - yu * beta));
  }

  double sum_quad = 0.0;
  const double s2 = s * s;
  for (std::size_t k = 0; k < D; ++k) {
    const T* gk = X.grad_ptr(b, k) + t * C;
    T* dyk = Y.grad_ptr(b, k) + t * C;
    double a_loc = 0.0;
    double g2_loc = 0.0;
    for (std::size_t c = lane; c < C; c += 32) {
      const double yu = static_cast<double>(x[c]) * s;
      const double g = static_cast<double>(gk[c]);
      a_loc = fma(yu, g, a_loc);
      g2_loc = fma(g, g, g2_loc);
    }
    const double alpha = warp_sum_nf(a_loc) * inv_c;
    const double g2 = warp_sum_nf(g2_loc) * inv_c;
    sum_quad += 3.0 * alpha * alpha - g2;

    for (std::size_t c = lane; c < C; c += 32) {
      const double yu = static_cast<double>(x[c]) * s;
      const double g = static_cast<double>(gk[c]);
      dyk[c] = static_cast<T>(static_cast<double>(scale[c]) * s * (g - yu * alpha));
      ly_out[c] = static_cast<T>(static_cast<double>(ly_out[c]) - 2.0 * s2 * alpha * g);
    }
  }
  for (std::size_t c = lane; c < C; c += 32) {
    const double yu = static_cast<double>(x[c]) * s;
    const double lu = static_cast<double>(ly_out[c]) + s2 * yu * sum_quad;
    ly_out[c] = static_cast<T>(static_cast<double>(scale[c]) * lu);
  }
}

template <typename T>
__global__ void build_pair_rbf_8p_kernel(std::size_t B_c,
                                         std::size_t ne,
                                         const T* d_R,
                                         const T* d_spins,
                                         const T* d_metric,
                                         DeviceJetView<T> pair_rbf_8p) {
  const std::size_t p_tot = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t npairs = ne * ne;
  if (p_tot >= B_c * npairs) return;
  const std::size_t b = p_tot / npairs;
  const std::size_t p = p_tot % npairs;
  const std::size_t i = p / ne;
  const std::size_t j = p % ne;

  for (std::size_t pl = 0; pl < 8; ++pl) {
    T* row = pair_rbf_8p.data() + (b * 8 + pl) * npairs * kPairFeatDim + p * kPairFeatDim;
    for (std::size_t m = 0; m < kPairFeatDim; ++m) row[m] = T(0);
  }
  if (i == j) return;

  const T* ri = d_R + (b * ne + i) * 3;
  const T* rj = d_R + (b * ne + j) * 3;
  const double v[3] = {static_cast<double>(rj[0]) - static_cast<double>(ri[0]),
                       static_cast<double>(rj[1]) - static_cast<double>(ri[1]),
                       static_cast<double>(rj[2]) - static_cast<double>(ri[2])};
  const double u = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
  double vals[16], d1[16], d2[16];
  eval_rbf_16_dev(u, vals, d1, d2);

  double Ji[3][3], Jj[3][3];
  get_pair_jac_T(b, i, j, ne, d_metric, Ji, Jj);
  double du_i[3] = {0.0, 0.0, 0.0}, du_j[3] = {0.0, 0.0, 0.0};
  double du_lap = 0.0, du_sq = 0.0;
  for (int c = 0; c < 3; ++c) {
    double gi = 0.0, gj = 0.0;
    for (int a = 0; a < 3; ++a) {
      gi += v[a] * Ji[c][a];
      gj += v[a] * Jj[c][a];
      du_lap += 2.0 * (Ji[c][a] * Ji[c][a] + Jj[c][a] * Jj[c][a]);
    }
    du_i[c] = 2.0 * gi;
    du_j[c] = 2.0 * gj;
    du_sq += du_i[c] * du_i[c] + du_j[c] * du_j[c];
  }

  const std::size_t off = (static_cast<double>(d_spins[i]) * static_cast<double>(d_spins[j]) > 0.0)
                              ? 0
                              : kNumRbfPerSpin;
  T* vp = pair_rbf_8p.val_ptr(b) + p * kPairFeatDim + off;
  T* lp = pair_rbf_8p.lap_ptr(b) + p * kPairFeatDim + off;
  for (std::size_t m = 0; m < kNumRbfPerSpin; ++m) {
    vp[m] = static_cast<T>(vals[m]);
    lp[m] = static_cast<T>(d1[m] * du_lap + d2[m] * du_sq);
  }
  for (int c = 0; c < 3; ++c) {
    T* gip = pair_rbf_8p.grad_ptr(b, static_cast<std::size_t>(c)) + p * kPairFeatDim + off;
    T* gjp = pair_rbf_8p.grad_ptr(b, static_cast<std::size_t>(3 + c)) + p * kPairFeatDim + off;
    for (std::size_t m = 0; m < kNumRbfPerSpin; ++m) {
      gip[m] = static_cast<T>(du_i[c] * d1[m]);
      gjp[m] = static_cast<T>(du_j[c] * d1[m]);
    }
  }
}

template <typename T>
__global__ void sparse_dense_add_jet_kernel(std::size_t B_c,
                                            std::size_t ne,
                                            std::size_t C,
                                            ConstDeviceJetView<T> s_5p,
                                            DeviceJetView<T> d_full) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= B_c * ne * C) return;
  const std::size_t c = idx % C;
  std::size_t rem = idx / C;
  const std::size_t i = rem % ne;
  const std::size_t b = rem / ne;

  d_full.val_ptr(b)[i * C + c] =
      static_cast<T>(static_cast<double>(d_full.val_ptr(b)[i * C + c]) +
                     static_cast<double>(s_5p.val_ptr(b)[i * C + c]));
  d_full.lap_ptr(b)[i * C + c] =
      static_cast<T>(static_cast<double>(d_full.lap_ptr(b)[i * C + c]) +
                     static_cast<double>(s_5p.lap_ptr(b)[i * C + c]));
  for (int a = 0; a < 3; ++a) {
    const std::size_t ec = 3 * i + static_cast<std::size_t>(a);
    d_full.grad_ptr(b, ec)[i * C + c] =
        static_cast<T>(static_cast<double>(d_full.grad_ptr(b, ec)[i * C + c]) +
                       static_cast<double>(s_5p.grad_ptr(b, static_cast<std::size_t>(a))[i * C + c]));
  }
}

// Sparse-qk (5-plane q, k, v) + pair-sparse (8-plane b) attention Forward-Laplacian.
// 1 thread per (b, h, i) -> O(B * H * N) parallel threads, exact FP64 accumulation!
template <typename T>
__global__ void sparse_qk_bias_attention_jet_kernel(std::size_t B_c,
                                                    std::size_t ne,
                                                    std::size_t H,
                                                    std::size_t qk_dim,
                                                    std::size_t v_dim,
                                                    ConstDeviceJetView<T> q_5p,
                                                    ConstDeviceJetView<T> k_5p,
                                                    ConstDeviceJetView<T> v_5p,
                                                    ConstDeviceJetView<T> b_8p,
                                                    DeviceJetView<T> out,
                                                    double* scratch_per_bhi,
                                                    std::size_t scratch_stride) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= B_c * H * ne) return;
  const std::size_t i = idx % ne;
  std::size_t rem = idx / ne;
  const std::size_t h = rem % H;
  const std::size_t b = rem / H;

  const std::size_t d_qk = H * qk_dim;
  const std::size_t d_v = H * v_dim;
  const std::size_t qh0 = h * qk_dim;
  const std::size_t vh0 = h * v_dim;

  double* scr = scratch_per_bhi + idx * scratch_stride;
  double* s_arr = scr;
  double* dqk = s_arr + ne;
  double* qdk = dqk + 3 * ne;
  double* dqk_c = qdk + 3 * ne;
  double* lz = dqk_c + 3 * ne;
  double* ls = lz + ne;
  double* o_row = ls + ne;

  const T* qix = q_5p.val_ptr(b) + i * d_qk + qh0;
  const T* qil = q_5p.lap_ptr(b) + i * d_qk + qh0;
  const T* qig[3] = {q_5p.grad_ptr(b, 0) + i * d_qk + qh0,
                     q_5p.grad_ptr(b, 1) + i * d_qk + qh0,
                     q_5p.grad_ptr(b, 2) + i * d_qk + qh0};

  double max_z = -1.0e300;
  for (std::size_t j = 0; j < ne; ++j) {
    const T* kjx = k_5p.val_ptr(b) + j * d_qk + qh0;
    double z = static_cast<double>(b_8p.val_ptr(b)[(i * ne + j) * H + h]);
    for (std::size_t m = 0; m < qk_dim; ++m) {
      z = fma(static_cast<double>(qix[m]), static_cast<double>(kjx[m]), z);
    }
    s_arr[j] = z;
    if (z > max_z) max_z = z;
  }
  double sum_e = 0.0;
  for (std::size_t j = 0; j < ne; ++j) {
    s_arr[j] = exp(s_arr[j] - max_z);
    sum_e += s_arr[j];
  }
  const double inv_s = 1.0 / sum_e;
  for (std::size_t j = 0; j < ne; ++j) s_arr[j] *= inv_s;

  for (std::size_t d = 0; d < v_dim; ++d) o_row[d] = 0.0;
  for (std::size_t j = 0; j < ne; ++j) {
    const double sij = s_arr[j];
    const T* vjx = v_5p.val_ptr(b) + j * d_v + vh0;
    for (std::size_t d = 0; d < v_dim; ++d) o_row[d] = fma(sij, static_cast<double>(vjx[d]), o_row[d]);
  }
  T* out_v = out.val_ptr(b) + i * d_v + vh0;
  for (std::size_t d = 0; d < v_dim; ++d) out_v[d] = static_cast<T>(o_row[d]);

  for (std::size_t j = 0; j < ne; ++j) {
    const std::size_t p = i * ne + j;
    const T* kjx = k_5p.val_ptr(b) + j * d_qk + qh0;
    const T* kjl = k_5p.lap_ptr(b) + j * d_qk + qh0;
    double lzj = static_cast<double>(b_8p.lap_ptr(b)[p * H + h]);
    for (std::size_t m = 0; m < qk_dim; ++m) {
      lzj += static_cast<double>(qil[m]) * static_cast<double>(kjx[m]) +
             static_cast<double>(qix[m]) * static_cast<double>(kjl[m]);
    }
    for (int c = 0; c < 3; ++c) {
      const T* kjg = k_5p.grad_ptr(b, static_cast<std::size_t>(c)) + j * d_qk + qh0;
      double d_q = static_cast<double>(b_8p.grad_ptr(b, static_cast<std::size_t>(c))[p * H + h]);
      double d_k = static_cast<double>(b_8p.grad_ptr(b, static_cast<std::size_t>(3 + c))[p * H + h]);
      for (std::size_t m = 0; m < qk_dim; ++m) {
        d_q += static_cast<double>(qig[c][m]) * static_cast<double>(kjx[m]);
        d_k += static_cast<double>(qix[m]) * static_cast<double>(kjg[m]);
        if (j == i) lzj += 2.0 * static_cast<double>(qig[c][m]) * static_cast<double>(kjg[m]);
      }
      dqk[c * ne + j] = d_q;
      qdk[c * ne + j] = d_k;
    }
    lz[j] = lzj;
  }

  for (int c = 0; c < 3; ++c) {
    double mean_dq = 0.0;
    for (std::size_t j = 0; j < ne; ++j) mean_dq += s_arr[j] * dqk[c * ne + j];
    for (std::size_t j = 0; j < ne; ++j) dqk_c[c * ne + j] = dqk[c * ne + j] - mean_dq;
  }

  double sum_s2_qdk2 = 0.0;
  for (std::size_t j = 0; j < ne; ++j) {
    const double q2 = qdk[j] * qdk[j] + qdk[ne + j] * qdk[ne + j] + qdk[2 * ne + j] * qdk[2 * ne + j];
    sum_s2_qdk2 += s_arr[j] * s_arr[j] * q2;
  }
  const double s_ii = s_arr[i];
  double mean_in = 0.0;
  for (std::size_t j = 0; j < ne; ++j) {
    const double q2 = qdk[j] * qdk[j] + qdk[ne + j] * qdk[ne + j] + qdk[2 * ne + j] * qdk[2 * ne + j];
    const double dqc2 = dqk_c[j] * dqk_c[j] + dqk_c[ne + j] * dqk_c[ne + j] + dqk_c[2 * ne + j] * dqk_c[2 * ne + j];
    double cross = 0.0;
    for (int c = 0; c < 3; ++c) {
      cross += dqk_c[c * ne + j] * (-s_ii * qdk[c * ne + i]);
      if (j == i) cross += dqk_c[c * ne + i] * qdk[c * ne + i];
    }
    const double inn = lz[j] + (1.0 - 2.0 * s_arr[j]) * q2 + sum_s2_qdk2 + dqc2 + 2.0 * cross;
    ls[j] = inn;
    mean_in += s_arr[j] * inn;
  }
  for (std::size_t j = 0; j < ne; ++j) ls[j] = s_arr[j] * (ls[j] - mean_in);

  for (std::size_t e = 0; e < ne; ++e) {
    const T* vex = v_5p.val_ptr(b) + e * d_v + vh0;
    const double sie = s_arr[e];
    for (int c = 0; c < 3; ++c) {
      const double s_q = sie * qdk[c * ne + e];
      const T* veg = v_5p.grad_ptr(b, static_cast<std::size_t>(c)) + e * d_v + vh0;
      T* dst = out.grad_ptr(b, e * 3 + static_cast<std::size_t>(c)) + i * d_v + vh0;
      for (std::size_t d = 0; d < v_dim; ++d) {
        double acc = s_q * (static_cast<double>(vex[d]) - o_row[d]) + sie * static_cast<double>(veg[d]);
        if (e == i) {
          for (std::size_t j = 0; j < ne; ++j) {
            acc += s_arr[j] * dqk_c[c * ne + j] * static_cast<double>(v_5p.val_ptr(b)[j * d_v + vh0 + d]);
          }
        }
        dst[d] = static_cast<T>(acc);
      }
    }
  }

  T* l_dst = out.lap_ptr(b) + i * d_v + vh0;
  for (std::size_t d = 0; d < v_dim; ++d) {
    double acc = 0.0;
    for (std::size_t j = 0; j < ne; ++j) {
      const double sij = s_arr[j];
      acc += ls[j] * static_cast<double>(v_5p.val_ptr(b)[j * d_v + vh0 + d]) +
             sij * static_cast<double>(v_5p.lap_ptr(b)[j * d_v + vh0 + d]);
      for (int c = 0; c < 3; ++c) {
        double cd = (1.0 - sij) * qdk[c * ne + j];
        if (j == i) cd += dqk_c[c * ne + i];
        acc += 2.0 * sij * cd * static_cast<double>(v_5p.grad_ptr(b, static_cast<std::size_t>(c))[j * d_v + vh0 + d]);
      }
    }
    l_dst[d] = static_cast<T>(acc);
  }
}

// Factored dense-q + 1e-sparse k, v + pair-sparse b attention Forward-Laplacian (accumulates into `out`).
template <typename T>
__global__ void factored_dense_q_bias_attention_jet_accum_kernel(std::size_t B_c,
                                                                 std::size_t ne,
                                                                 std::size_t H,
                                                                 std::size_t qk_dim,
                                                                 std::size_t v_dim,
                                                                 ConstDeviceJetView<T> q_full,
                                                                 ConstDeviceJetView<T> k_5p,
                                                                 ConstDeviceJetView<T> v_5p,
                                                                 ConstDeviceJetView<T> b_8p,
                                                                 DeviceJetView<T> out,
                                                                 double* scratch_per_bhi,
                                                                 std::size_t scratch_stride) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= B_c * H * ne) return;
  const std::size_t i = idx % ne;
  std::size_t rem = idx / ne;
  const std::size_t h = rem % H;
  const std::size_t b = rem / H;

  const std::size_t D = 3 * ne;
  const std::size_t d_qk = H * qk_dim;
  const std::size_t d_v = H * v_dim;
  const std::size_t qh0 = h * qk_dim;
  const std::size_t vh0 = h * v_dim;

  double* scr = scratch_per_bhi + idx * scratch_stride;
  double* s_arr = scr;
  double* o_row = s_arr + ne;
  double* k_bar = o_row + v_dim;
  double* m_cov = k_bar + qk_dim;
  double* g_cov = m_cov + qk_dim * v_dim;
  double* b_j = g_cov + qk_dim * qk_dim;
  double* a_c = b_j + 3 * ne;
  double* u_bar = a_c + 3 * ne;
  double* c_coeff = u_bar + qk_dim;
  double* c_q_diag = c_coeff + qk_dim;
  double* ls_rem = c_q_diag + 3 * ne;

  const T* qix = q_full.val_ptr(b) + i * d_qk + qh0;
  const T* qil = q_full.lap_ptr(b) + i * d_qk + qh0;

  double max_z = -1.0e300;
  for (std::size_t j = 0; j < ne; ++j) {
    const T* kjx = k_5p.val_ptr(b) + j * d_qk + qh0;
    double z = static_cast<double>(b_8p.val_ptr(b)[(i * ne + j) * H + h]);
    for (std::size_t m = 0; m < qk_dim; ++m) {
      z = fma(static_cast<double>(qix[m]), static_cast<double>(kjx[m]), z);
    }
    s_arr[j] = z;
    if (z > max_z) max_z = z;
  }
  double sum_e = 0.0;
  for (std::size_t j = 0; j < ne; ++j) {
    s_arr[j] = exp(s_arr[j] - max_z);
    sum_e += s_arr[j];
  }
  const double inv_s = 1.0 / sum_e;
  for (std::size_t j = 0; j < ne; ++j) s_arr[j] *= inv_s;

  for (std::size_t d = 0; d < v_dim; ++d) o_row[d] = 0.0;
  for (std::size_t m = 0; m < qk_dim; ++m) {
    k_bar[m] = 0.0;
    for (std::size_t d = 0; d < v_dim; ++d) m_cov[m * v_dim + d] = 0.0;
  }
  for (std::size_t j = 0; j < ne; ++j) {
    const double sij = s_arr[j];
    const T* kjx = k_5p.val_ptr(b) + j * d_qk + qh0;
    const T* vjx = v_5p.val_ptr(b) + j * d_v + vh0;
    for (std::size_t d = 0; d < v_dim; ++d) o_row[d] = fma(sij, static_cast<double>(vjx[d]), o_row[d]);
    for (std::size_t m = 0; m < qk_dim; ++m) {
      const double sk = sij * static_cast<double>(kjx[m]);
      k_bar[m] += sk;
      for (std::size_t d = 0; d < v_dim; ++d) {
        m_cov[m * v_dim + d] = fma(sk, static_cast<double>(vjx[d]), m_cov[m * v_dim + d]);
      }
    }
  }
  for (std::size_t m = 0; m < qk_dim; ++m) {
    for (std::size_t d = 0; d < v_dim; ++d) m_cov[m * v_dim + d] -= k_bar[m] * o_row[d];
  }
  T* out_v = out.val_ptr(b) + i * d_v + vh0;
  for (std::size_t d = 0; d < v_dim; ++d) {
    out_v[d] = static_cast<T>(static_cast<double>(out_v[d]) + o_row[d]);
  }

  for (int c = 0; c < 3; ++c) {
    double mean_bi = 0.0;
    for (std::size_t j = 0; j < ne; ++j) {
      const std::size_t p = i * ne + j;
      const T* kjg = k_5p.grad_ptr(b, static_cast<std::size_t>(c)) + j * d_qk + qh0;
      double bj = static_cast<double>(b_8p.grad_ptr(b, static_cast<std::size_t>(3 + c))[p * H + h]);
      for (std::size_t m = 0; m < qk_dim; ++m) {
        bj += static_cast<double>(qix[m]) * static_cast<double>(kjg[m]);
      }
      b_j[c * ne + j] = bj;
      const double bi = static_cast<double>(b_8p.grad_ptr(b, static_cast<std::size_t>(c))[p * H + h]);
      a_c[c * ne + j] = bi;
      mean_bi += s_arr[j] * bi;
    }
    for (std::size_t j = 0; j < ne; ++j) a_c[c * ne + j] -= mean_bi;
  }

  for (std::size_t e = 0; e < ne; ++e) {
    const double sie = s_arr[e];
    const T* vex = v_5p.val_ptr(b) + e * d_v + vh0;
    for (int c = 0; c < 3; ++c) {
      const std::size_t ec = e * 3 + static_cast<std::size_t>(c);
      const T* qg = q_full.grad_ptr(b, ec) + i * d_qk + qh0;
      const T* veg = v_5p.grad_ptr(b, static_cast<std::size_t>(c)) + e * d_v + vh0;
      const double s_sm = sie * b_j[c * ne + e];
      T* dst = out.grad_ptr(b, ec) + i * d_v + vh0;
      for (std::size_t d = 0; d < v_dim; ++d) {
        double acc = static_cast<double>(dst[d]) +
                     s_sm * (static_cast<double>(vex[d]) - o_row[d]) +
                     sie * static_cast<double>(veg[d]);
        for (std::size_t m = 0; m < qk_dim; ++m) {
          acc = fma(static_cast<double>(qg[m]), m_cov[m * v_dim + d], acc);
        }
        if (e == i) {
          for (std::size_t j = 0; j < ne; ++j) {
            acc += s_arr[j] * a_c[c * ne + j] * static_cast<double>(v_5p.val_ptr(b)[j * d_v + vh0 + d]);
          }
        }
        dst[d] = static_cast<T>(acc);
      }
    }
  }

  for (std::size_t mn = 0; mn < qk_dim * qk_dim; ++mn) g_cov[mn] = 0.0;
  for (std::size_t ec = 0; ec < D; ++ec) {
    const T* qg = q_full.grad_ptr(b, ec) + i * d_qk + qh0;
    for (std::size_t m = 0; m < qk_dim; ++m) {
      const double qgm = static_cast<double>(qg[m]);
      for (std::size_t n = 0; n < qk_dim; ++n) {
        g_cov[m * qk_dim + n] = fma(qgm, static_cast<double>(qg[n]), g_cov[m * qk_dim + n]);
      }
    }
  }

  for (std::size_t m = 0; m < qk_dim; ++m) u_bar[m] = 0.0;
  for (std::size_t e = 0; e < ne; ++e) {
    for (int c = 0; c < 3; ++c) {
      const double s_sm = s_arr[e] * b_j[c * ne + e];
      const T* qg = q_full.grad_ptr(b, e * 3 + static_cast<std::size_t>(c)) + i * d_qk + qh0;
      for (std::size_t m = 0; m < qk_dim; ++m) u_bar[m] += s_sm * static_cast<double>(qg[m]);
    }
  }
  for (std::size_t m = 0; m < qk_dim; ++m) {
    double gk = 0.0;
    for (std::size_t n = 0; n < qk_dim; ++n) gk += g_cov[m * qk_dim + n] * k_bar[n];
    c_coeff[m] = static_cast<double>(qil[m]) - 2.0 * gk - 2.0 * u_bar[m];
  }

  double qgi_kbar[3] = {0.0, 0.0, 0.0};
  for (int c = 0; c < 3; ++c) {
    const T* qgi = q_full.grad_ptr(b, i * 3 + static_cast<std::size_t>(c)) + i * d_qk + qh0;
    for (std::size_t m = 0; m < qk_dim; ++m) qgi_kbar[c] += static_cast<double>(qgi[m]) * k_bar[m];
  }

  const double s_ii = s_arr[i];
  double mean_ir = 0.0;
  for (std::size_t j = 0; j < ne; ++j) {
    const std::size_t p = i * ne + j;
    const T* kjx = k_5p.val_ptr(b) + j * d_qk + qh0;
    const T* kjl = k_5p.lap_ptr(b) + j * d_qk + qh0;
    double q_kl = 0.0, g_k2 = 0.0;
    for (std::size_t m = 0; m < qk_dim; ++m) {
      q_kl += static_cast<double>(qix[m]) * static_cast<double>(kjl[m]);
      double gk = 0.0;
      for (std::size_t n = 0; n < qk_dim; ++n) gk += g_cov[m * qk_dim + n] * static_cast<double>(kjx[n]);
      g_k2 += static_cast<double>(kjx[m]) * gk;
    }
    double qg_kj = 0.0, bj_sq = 0.0, bj_cqd = 0.0, ac_sq = 0.0, ac_cqi = 0.0, ac_bii = 0.0;
    for (int c = 0; c < 3; ++c) {
      const T* qgj = q_full.grad_ptr(b, j * 3 + static_cast<std::size_t>(c)) + i * d_qk + qh0;
      const T* qgi = q_full.grad_ptr(b, i * 3 + static_cast<std::size_t>(c)) + i * d_qk + qh0;
      const T* kjg = k_5p.grad_ptr(b, static_cast<std::size_t>(c)) + j * d_qk + qh0;
      double cqd = 0.0, cqi = -qgi_kbar[c];
      for (std::size_t m = 0; m < qk_dim; ++m) {
        const double qgjm = static_cast<double>(qgj[m]);
        const double kjxm = static_cast<double>(kjx[m]);
        qg_kj += qgjm * static_cast<double>(kjg[m]);
        cqd += qgjm * (kjxm - k_bar[m]);
        cqi += static_cast<double>(qgi[m]) * kjxm;
      }
      c_q_diag[c * ne + j] = cqd;
      const double bj = b_j[c * ne + j];
      const double ac = a_c[c * ne + j];
      const double bii = b_j[c * ne + i];
      bj_sq += bj * bj;
      bj_cqd += bj * cqd;
      ac_sq += ac * ac;
      ac_cqi += ac * cqi;
      ac_bii += ac * (-s_ii * bii);
      if (j == i) ac_bii += ac * bii;
    }
    const double ir = q_kl + 2.0 * qg_kj + g_k2 + 2.0 * bj_cqd + (1.0 - 2.0 * s_arr[j]) * bj_sq +
                      static_cast<double>(b_8p.lap_ptr(b)[p * H + h]) + ac_sq + 2.0 * ac_cqi + 2.0 * ac_bii;
    ls_rem[j] = ir;
    mean_ir += s_arr[j] * ir;
  }
  for (std::size_t j = 0; j < ne; ++j) ls_rem[j] = s_arr[j] * (ls_rem[j] - mean_ir);

  T* l_dst = out.lap_ptr(b) + i * d_v + vh0;
  for (std::size_t d = 0; d < v_dim; ++d) {
    double acc = static_cast<double>(l_dst[d]);
    for (std::size_t m = 0; m < qk_dim; ++m) acc += c_coeff[m] * m_cov[m * v_dim + d];
    for (std::size_t j = 0; j < ne; ++j) {
      const double sij = s_arr[j];
      acc += ls_rem[j] * static_cast<double>(v_5p.val_ptr(b)[j * d_v + vh0 + d]) +
             sij * static_cast<double>(v_5p.lap_ptr(b)[j * d_v + vh0 + d]);
      for (int c = 0; c < 3; ++c) {
        double cd = c_q_diag[c * ne + j] + (1.0 - sij) * b_j[c * ne + j];
        if (j == i) cd += a_c[c * ne + i];
        acc += 2.0 * sij * cd * static_cast<double>(v_5p.grad_ptr(b, static_cast<std::size_t>(c))[j * d_v + vh0 + d]);
      }
    }
    l_dst[d] = static_cast<T>(acc);
  }
}

// Extract spin slice [s0 : s0+ns] of a JetView into a contiguous channel JetView.
template <typename T>
__global__ void slice_jet_tokens_kernel(std::size_t B_c,
                                        std::size_t n_planes,
                                        std::size_t ne,
                                        std::size_t s0,
                                        std::size_t ns,
                                        std::size_t C,
                                        const T* src_jet,
                                        T* dst_jet) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= B_c * n_planes * ns * C) return;
  const std::size_t c = idx % C;
  std::size_t rem = idx / C;
  const std::size_t il = rem % ns;
  rem /= ns;
  const std::size_t pl = rem % n_planes;
  const std::size_t b = rem / n_planes;
  dst_jet[idx] = src_jet[((b * n_planes + pl) * ne + (s0 + il)) * C + c];
}

// Fuse isotropic envelope directly into a 5-plane 1e orbital Jet [B_c, 5, ns, k_tot*N] and scatter into
// A_1e (val [B_c, k_tot, N, N], grad [B_c, 3, k_tot, N, N], lap [B_c, k_tot, N, N]).
// Supports Isotropic and Null envelopes cleanly in 5 planes (general PRE_DETERMINANT uses full path).
template <typename T>
__global__ void fuse_iso_env_1e_5p_scatter_kernel(std::size_t B_c,
                                                  std::size_t ne,
                                                  std::size_t na,
                                                  std::size_t ns,
                                                  std::size_t s0,
                                                  std::size_t k_tot,
                                                  bool is_null_env,
                                                  const T* env_pi,
                                                  const T* env_sigma,
                                                  ConstDeviceJetView<T> rae_loc_5p_all,
                                                  ConstDeviceJetView<T> o1_5p,
                                                  T* a1e_val,
                                                  T* a1e_grad,
                                                  T* a1e_lap) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t M = k_tot * ne;
  if (idx >= B_c * ns * M) return;
  const std::size_t col = idx % M;
  std::size_t rem = idx / M;
  const std::size_t il = rem % ns;
  const std::size_t b = rem / ns;
  const std::size_t k = col / ne;
  const std::size_t j = col % ne;
  const std::size_t ig = s0 + il;

  double ev = 1.0, eg0 = 0.0, eg1 = 0.0, eg2 = 0.0, el = 0.0;
  if (!is_null_env) {
    ev = 0.0;
    const std::size_t be = b * ne + ig;
    const T* rv = rae_loc_5p_all.val_ptr(be);
    const T* rg0 = rae_loc_5p_all.grad_ptr(be, 0);
    const T* rg1 = rae_loc_5p_all.grad_ptr(be, 1);
    const T* rg2 = rae_loc_5p_all.grad_ptr(be, 2);
    const T* rl = rae_loc_5p_all.lap_ptr(be);
    for (std::size_t I = 0; I < na; ++I) {
      const double r = static_cast<double>(rv[I]);
      const double g0 = static_cast<double>(rg0[I]);
      const double g1 = static_cast<double>(rg1[I]);
      const double g2 = static_cast<double>(rg2[I]);
      const double lr = static_cast<double>(rl[I]);
      const double s = static_cast<double>(env_sigma[I * M + col]);
      const double e = static_cast<double>(env_pi[I * M + col]) * exp(-s * r);
      const double df = -s * e;
      const double d2f = s * s * e;
      ev += e;
      eg0 += df * g0;
      eg1 += df * g1;
      eg2 += df * g2;
      el += df * lr + d2f * (g0 * g0 + g1 * g1 + g2 * g2);
    }
  }

  const double ox = static_cast<double>(o1_5p.val_ptr(b)[il * M + col]);
  const double og0 = static_cast<double>(o1_5p.grad_ptr(b, 0)[il * M + col]);
  const double og1 = static_cast<double>(o1_5p.grad_ptr(b, 1)[il * M + col]);
  const double og2 = static_cast<double>(o1_5p.grad_ptr(b, 2)[il * M + col]);
  const double ol = static_cast<double>(o1_5p.lap_ptr(b)[il * M + col]);

  const std::size_t dst_off = ((b * k_tot + k) * ne + ig) * ne + j;
  a1e_val[dst_off] = static_cast<T>(ox * ev);
  a1e_lap[dst_off] = static_cast<T>(ol * ev + ox * el + 2.0 * (og0 * eg0 + og1 * eg1 + og2 * eg2));
  a1e_grad[(((b * 3 + 0) * k_tot + k) * ne + ig) * ne + j] = static_cast<T>(og0 * ev + ox * eg0);
  a1e_grad[(((b * 3 + 1) * k_tot + k) * ne + ig) * ne + j] = static_cast<T>(og1 * ev + ox * eg1);
  a1e_grad[(((b * 3 + 2) * k_tot + k) * ne + ig) * ne + j] = static_cast<T>(og2 * ev + ox * eg2);
}

// Scatter full (3N+2)-plane P_ch [B_c, 3N+2, ns, k_tot*R] -> plr_val [B_c, k_tot, N, R],
// plr_grad [B_c, 3N, k_tot, N, R], plr_lap [B_c, k_tot, N, R].
template <typename T>
__global__ void scatter_plr_jet_kernel(std::size_t B_c,
                                       std::size_t ne,
                                       std::size_t ns,
                                       std::size_t s0,
                                       std::size_t k_tot,
                                       std::size_t rank,
                                       ConstDeviceJetView<T> p_ch,
                                       T* plr_val,
                                       T* plr_grad,
                                       T* plr_lap) {
  const std::size_t D = 3 * ne;
  const std::size_t n_pl = D + 2;
  const std::size_t mr = k_tot * rank;
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= B_c * n_pl * ns * mr) return;

  const std::size_t col = idx % mr;
  std::size_t rem = idx / mr;
  const std::size_t il = rem % ns;
  rem /= ns;
  const std::size_t pl = rem % n_pl;
  const std::size_t b = rem / n_pl;

  const std::size_t k = col / rank;
  const std::size_t r = col % rank;
  const std::size_t ig = s0 + il;
  const T val = p_ch.data()[idx];
  if (pl == 0) {
    plr_val[((b * k_tot + k) * ne + ig) * rank + r] = val;
  } else if (pl == D + 1) {
    plr_lap[((b * k_tot + k) * ne + ig) * rank + r] = val;
  } else {
    const std::size_t ec = pl - 1;
    plr_grad[(((b * D + ec) * k_tot + k) * ne + ig) * rank + r] = val;
  }
}

// Exact FP64-promoted O(K N^3 + 3 K N^2 R^2) Low-Rank slogdet Forward-Laplacian kernel!
// 1 thread per (b, k) matrix: computes M = A_1e + P @ V, FP64 LU + M^{-1}, B = V M^{-1},
// exact grad d_logdet[b, k, ec] and laplacian l_logdet[b, k].
template <typename T>
__global__ void lowrank_slogdet_jet_fp64_kernel(std::size_t B_c,
                                                std::size_t k_tot,
                                                std::size_t ne,
                                                std::size_t rank,
                                                const T* a1e_val,
                                                const T* a1e_grad,
                                                const T* a1e_lap,
                                                const T* plr_val,
                                                const T* plr_grad,
                                                const T* plr_lap,
                                                const T* v_mat,
                                                double* mat_scratch,
                                                int* piv_scratch,
                                                double* signs_out,
                                                double* logdets_out,
                                                double* dlog_out,
                                                double* llog_out) {
  const std::size_t bk = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (bk >= B_c * k_tot) return;
  const std::size_t b = bk / k_tot;
  const std::size_t k = bk % k_tot;
  const std::size_t D = 3 * ne;
  const std::size_t nn = ne * ne;

  const std::size_t stride_s = 2 * nn + rank * ne + rank * rank + ne + rank;
  double* lu = mat_scratch + bk * stride_s;
  double* minv = lu + nn;
  double* bmat = minv + nn;
  double* cmat = bmat + rank * ne;
  double* h_vec = cmat + rank * rank;
  double* hp_vec = h_vec + ne;
  int* piv = piv_scratch + bk * ne;

  const T* a0 = a1e_val + bk * nn;
  const T* l0 = a1e_lap + bk * nn;
  const T* p0 = plr_val + bk * ne * rank;
  const T* lp = plr_lap + bk * ne * rank;
  const T* vk = v_mat + k * rank * ne;

  // Assemble M = A_1e + P @ V in FP64
  for (std::size_t i = 0; i < ne; ++i) {
    for (std::size_t j = 0; j < ne; ++j) {
      double acc = static_cast<double>(a0[i * ne + j]);
      for (std::size_t r = 0; r < rank; ++r) {
        acc = fma(static_cast<double>(p0[i * rank + r]), static_cast<double>(vk[r * ne + j]), acc);
      }
      lu[i * ne + j] = acc;
    }
    piv[i] = static_cast<int>(i);
  }

  int sign_i = 1;
  bool singular = false;
  for (std::size_t p = 0; p < ne; ++p) {
    std::size_t p_row = p;
    double max_a = fabs(lu[p * ne + p]);
    for (std::size_t r = p + 1; r < ne; ++r) {
      const double v = fabs(lu[r * ne + p]);
      if (v > max_a) {
        max_a = v;
        p_row = r;
      }
    }
    if (max_a == 0.0) {
      singular = true;
      break;
    }
    if (p_row != p) {
      sign_i = -sign_i;
      const int tp = piv[p];
      piv[p] = piv[p_row];
      piv[p_row] = tp;
      for (std::size_t c = 0; c < ne; ++c) {
        const double tmp = lu[p * ne + c];
        lu[p * ne + c] = lu[p_row * ne + c];
        lu[p_row * ne + c] = tmp;
      }
    }
    const double diag = lu[p * ne + p];
    if (diag < 0.0) sign_i = -sign_i;
    const double inv_d = 1.0 / diag;
    for (std::size_t r = p + 1; r < ne; ++r) {
      const double f = lu[r * ne + p] * inv_d;
      lu[r * ne + p] = f;
      for (std::size_t c = p + 1; c < ne; ++c) {
        lu[r * ne + c] = fma(-f, lu[p * ne + c], lu[r * ne + c]);
      }
    }
  }

  if (singular) {
    signs_out[bk] = 0.0;
    logdets_out[bk] = -INFINITY;
    llog_out[bk] = 0.0;
    for (std::size_t ec = 0; ec < D; ++ec) dlog_out[bk * D + ec] = 0.0;
    return;
  }

  double ld = 0.0;
  for (std::size_t p = 0; p < ne; ++p) ld += log(fabs(lu[p * ne + p]));
  signs_out[bk] = static_cast<double>(sign_i);
  logdets_out[bk] = ld;

  // Invert M into minv
  for (std::size_t col = 0; col < ne; ++col) {
    for (std::size_t r = 0; r < ne; ++r) {
      double y = (piv[r] == static_cast<int>(col)) ? 1.0 : 0.0;
      for (std::size_t p = 0; p < r; ++p) y = fma(-lu[r * ne + p], minv[p * ne + col], y);
      minv[r * ne + col] = y;
    }
    for (std::size_t r = ne; r-- > 0;) {
      double x = minv[r * ne + col];
      for (std::size_t p = r + 1; p < ne; ++p) x = fma(-lu[r * ne + p], minv[p * ne + col], x);
      minv[r * ne + col] = x / lu[r * ne + r];
    }
  }

  // B = V @ M^{-1} : [rank, ne]
  for (std::size_t r = 0; r < rank; ++r) {
    for (std::size_t i = 0; i < ne; ++i) {
      double acc = 0.0;
      for (std::size_t j = 0; j < ne; ++j) {
        acc = fma(static_cast<double>(vk[r * ne + j]), minv[j * ne + i], acc);
      }
      bmat[r * ne + i] = acc;
    }
  }

  double tr_lap = 0.0;
  for (std::size_t i = 0; i < ne; ++i) {
    for (std::size_t j = 0; j < ne; ++j) tr_lap = fma(minv[j * ne + i], static_cast<double>(l0[i * ne + j]), tr_lap);
    for (std::size_t r = 0; r < rank; ++r) tr_lap = fma(bmat[r * ne + i], static_cast<double>(lp[i * rank + r]), tr_lap);
  }

  double q11 = 0.0, q22 = 0.0, q12 = 0.0;
  for (std::size_t e = 0; e < ne; ++e) {
    for (int c = 0; c < 3; ++c) {
      const std::size_t ec = e * 3 + static_cast<std::size_t>(c);
      const T* g_ec = a1e_grad + (((b * 3 + static_cast<std::size_t>(c)) * k_tot + k) * ne + e) * ne;
      const T* dp_ec = plr_grad + ((b * D + ec) * k_tot + k) * ne * rank;

      double t1 = 0.0;
      for (std::size_t j = 0; j < ne; ++j) t1 = fma(minv[j * ne + e], static_cast<double>(g_ec[j]), t1);
      q11 += t1 * t1;

      for (std::size_t r = 0; r < rank; ++r) {
        for (std::size_t s = 0; s < rank; ++s) {
          double acc = 0.0;
          for (std::size_t i = 0; i < ne; ++i) {
            acc = fma(bmat[r * ne + i], static_cast<double>(dp_ec[i * rank + s]), acc);
          }
          cmat[r * rank + s] = acc;
        }
      }
      double t2 = 0.0;
      for (std::size_t r = 0; r < rank; ++r) {
        t2 += cmat[r * rank + r];
        for (std::size_t s = 0; s < rank; ++s) q22 += cmat[r * rank + s] * cmat[s * rank + r];
      }
      dlog_out[bk * D + ec] = t1 + t2;

      for (std::size_t i = 0; i < ne; ++i) {
        double acc = 0.0;
        for (std::size_t j = 0; j < ne; ++j) acc = fma(static_cast<double>(g_ec[j]), minv[j * ne + i], acc);
        h_vec[i] = acc;
      }
      double cross = 0.0;
      for (std::size_t r = 0; r < rank; ++r) {
        double hp = 0.0;
        for (std::size_t i = 0; i < ne; ++i) hp = fma(h_vec[i], static_cast<double>(dp_ec[i * rank + r]), hp);
        hp_vec[r] = hp;
        cross = fma(hp, bmat[r * ne + e], cross);
      }
      q12 += 2.0 * cross;
    }
  }
  llog_out[bk] = tr_lap - (q11 + q22 + q12);
}

// Build 8-plane neural pair Jastrow context features [B_c, 8, N*N, 32 + 2*d_u]
template <typename T>
__global__ void build_nj_pctx_8p_kernel(std::size_t B_c,
                                        std::size_t ne,
                                        std::size_t d_u,
                                        ConstDeviceJetView<T> pair_rbf_8p,
                                        ConstDeviceJetView<T> u_5p,
                                        DeviceJetView<T> pctx_8p) {
  const std::size_t p_tot = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t npairs = ne * ne;
  if (p_tot >= B_c * npairs) return;
  const std::size_t b = p_tot / npairs;
  const std::size_t p = p_tot % npairs;
  const std::size_t i = p / ne;
  const std::size_t j = p % ne;
  const std::size_t pair_in = kPairFeatDim + 2 * d_u;

  for (std::size_t pl = 0; pl < 8; ++pl) {
    T* dst = pctx_8p.data() + (b * 8 + pl) * npairs * pair_in + p * pair_in;
    if (i == j) {
      for (std::size_t c = 0; c < pair_in; ++c) dst[c] = T(0);
    } else {
      const T* src = pair_rbf_8p.data() + (b * 8 + pl) * npairs * kPairFeatDim + p * kPairFeatDim;
      for (std::size_t c = 0; c < kPairFeatDim; ++c) dst[c] = src[c];
    }
  }
  if (i == j) return;

  const T* uix = u_5p.val_ptr(b) + i * d_u;
  const T* ujx = u_5p.val_ptr(b) + j * d_u;
  const T* uil = u_5p.lap_ptr(b) + i * d_u;
  const T* ujl = u_5p.lap_ptr(b) + j * d_u;
  T* vp = pctx_8p.val_ptr(b) + p * pair_in + kPairFeatDim;
  T* lp = pctx_8p.lap_ptr(b) + p * pair_in + kPairFeatDim;

  for (std::size_t c = 0; c < d_u; ++c) {
    const double ui = static_cast<double>(uix[c]);
    const double uj = static_cast<double>(ujx[c]);
    const double diff = ui - uj;
    vp[c] = static_cast<T>(0.5 * (ui + uj));
    vp[d_u + c] = static_cast<T>(0.5 * diff * diff);
    double uig2 = 0.0, ujg2 = 0.0;
    for (int a = 0; a < 3; ++a) {
      const double gi = static_cast<double>(u_5p.grad_ptr(b, static_cast<std::size_t>(a))[i * d_u + c]);
      const double gj = static_cast<double>(u_5p.grad_ptr(b, static_cast<std::size_t>(a))[j * d_u + c]);
      uig2 += gi * gi;
      ujg2 += gj * gj;
      pctx_8p.grad_ptr(b, static_cast<std::size_t>(a))[p * pair_in + kPairFeatDim + c] = static_cast<T>(0.5 * gi);
      pctx_8p.grad_ptr(b, static_cast<std::size_t>(3 + a))[p * pair_in + kPairFeatDim + c] = static_cast<T>(0.5 * gj);
      pctx_8p.grad_ptr(b, static_cast<std::size_t>(a))[p * pair_in + kPairFeatDim + d_u + c] = static_cast<T>(diff * gi);
      pctx_8p.grad_ptr(b, static_cast<std::size_t>(3 + a))[p * pair_in + kPairFeatDim + d_u + c] = static_cast<T>(-diff * gj);
    }
    lp[c] = static_cast<T>(0.5 * (static_cast<double>(uil[c]) + static_cast<double>(ujl[c])));
    lp[d_u + c] = static_cast<T>(diff * (static_cast<double>(uil[c]) - static_cast<double>(ujl[c])) + uig2 + ujg2);
  }
}

// Accumulate damped-tanh neural pair Jastrow Jet into (log_abs, grad_r, lap_r) per walker.
template <typename T>
__global__ void nj_damped_tanh_jet_accum_kernel(std::size_t B_c,
                                                std::size_t ne,
                                                double scale,
                                                double alpha,
                                                const T* d_R,
                                                const T* d_metric,
                                                ConstDeviceJetView<T> z_8p,
                                                T* log_abs_io,
                                                T* grad_r_io,
                                                T* lap_r_io) {
  const std::size_t b = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (b >= B_c) return;
  const std::size_t D = 3 * ne;
  double j_val = 0.0, j_lap = 0.0;
  double Ji[3][3], Jj[3][3];
  for (std::size_t i = 0; i < ne; ++i) {
    const T* ri = d_R + (b * ne + i) * 3;
    for (std::size_t j = 0; j < ne; ++j) {
      if (i == j) continue;
      const std::size_t p = i * ne + j;
      const T* rj = d_R + (b * ne + j) * 3;
      const double v[3] = {static_cast<double>(rj[0]) - static_cast<double>(ri[0]),
                           static_cast<double>(rj[1]) - static_cast<double>(ri[1]),
                           static_cast<double>(rj[2]) - static_cast<double>(ri[2])};
      const double u_sq = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
      const double q = 1.0 / (1.0 + alpha * u_sq);
      const double gd = scale * q;
      const double g1 = -scale * alpha * q * q;
      const double g2 = 2.0 * scale * alpha * alpha * q * q * q;

      get_pair_jac_T(b, i, j, ne, d_metric, Ji, Jj);
      double du_i[3] = {0.0, 0.0, 0.0}, du_j[3] = {0.0, 0.0, 0.0};
      double du_lap = 0.0, du_sq = 0.0;
      for (int c = 0; c < 3; ++c) {
        double gi = 0.0, gj = 0.0;
        for (int a = 0; a < 3; ++a) {
          gi += v[a] * Ji[c][a];
          gj += v[a] * Jj[c][a];
          du_lap += 2.0 * (Ji[c][a] * Ji[c][a] + Jj[c][a] * Jj[c][a]);
        }
        du_i[c] = 2.0 * gi;
        du_j[c] = 2.0 * gj;
        du_sq += du_i[c] * du_i[c] + du_j[c] * du_j[c];
      }
      const double g_lap = g1 * du_lap + g2 * du_sq;

      const double tv = tanh(static_cast<double>(z_8p.val_ptr(b)[p]));
      const double t1 = 1.0 - tv * tv;
      const double t2 = -2.0 * tv * t1;
      double z_g2 = 0.0, g_t_dot = 0.0;
      for (int c = 0; c < 3; ++c) {
        const double gji = g1 * du_i[c];
        const double gjj = g1 * du_j[c];
        const double zji = static_cast<double>(z_8p.grad_ptr(b, static_cast<std::size_t>(c))[p]);
        const double zjj = static_cast<double>(z_8p.grad_ptr(b, static_cast<std::size_t>(3 + c))[p]);
        const double tji = t1 * zji;
        const double tjj = t1 * zjj;
        z_g2 += zji * zji + zjj * zjj;
        g_t_dot += gji * tji + gjj * tjj;
        const std::size_t gi_idx = b * D + i * 3 + static_cast<std::size_t>(c);
        const std::size_t gj_idx = b * D + j * 3 + static_cast<std::size_t>(c);
        grad_r_io[gi_idx] = static_cast<T>(static_cast<double>(grad_r_io[gi_idx]) + 0.5 * (gji * tv + gd * tji));
        grad_r_io[gj_idx] = static_cast<T>(static_cast<double>(grad_r_io[gj_idx]) + 0.5 * (gjj * tv + gd * tjj));
      }
      const double t_lap = t1 * static_cast<double>(z_8p.lap_ptr(b)[p]) + t2 * z_g2;
      j_val += 0.5 * gd * tv;
      j_lap += 0.5 * (g_lap * tv + gd * t_lap + 2.0 * g_t_dot);
    }
  }
  log_abs_io[b] = static_cast<T>(static_cast<double>(log_abs_io[b]) + j_val);
  lap_r_io[b] = static_cast<T>(static_cast<double>(lap_r_io[b]) + j_lap);
}

// Combine K determinants via logsumexp Forward-Laplacian for `state_idx` (1 thread per walker).
template <typename T>
__global__ void combine_logsumexp_jet_kernel(std::size_t B_c,
                                             std::size_t k_tot,
                                             std::size_t K_det,
                                             std::size_t D,
                                             const double* signs_k,
                                             const double* logdets_k,
                                             const double* dlog_k,
                                             const double* llog_k,
                                             double state_scale,
                                             T* sign_out,
                                             T* log_abs_out,
                                             T* grad_r_out,
                                             T* lap_r_out,
                                             std::size_t state_idx = 0) {
  const std::size_t b = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (b >= B_c) return;
  const std::size_t k0 = b * k_tot + state_idx * K_det;
  double max_ld = -INFINITY;
  for (std::size_t k = 0; k < K_det; ++k) {
    if (logdets_k[k0 + k] > max_ld) max_ld = logdets_k[k0 + k];
  }
  double sum_s = 0.0;
  if (isfinite(max_ld)) {
    for (std::size_t k = 0; k < K_det; ++k) {
      sum_s += signs_k[k0 + k] * exp(logdets_k[k0 + k] - max_ld);
    }
  }
  const double sgn = (sum_s > 0.0) ? 1.0 : ((sum_s < 0.0) ? -1.0 : 0.0);
  double la = (sum_s == 0.0) ? -INFINITY : (log(fabs(sum_s)) + max_ld);
  la += state_scale;
  sign_out[b] = static_cast<T>(sgn);
  log_abs_out[b] = static_cast<T>(la);

  T* g_out = grad_r_out + b * D;
  for (std::size_t ec = 0; ec < D; ++ec) g_out[ec] = T(0);
  double lap_det = 0.0;
  if (sum_s != 0.0 && isfinite(max_ld)) {
    const double inv_s = 1.0 / sum_s;
    double sum_w_g2 = 0.0;
    for (std::size_t k = 0; k < K_det; ++k) {
      const double wk = signs_k[k0 + k] * exp(logdets_k[k0 + k] - max_ld) * inv_s;
      const double* dk = dlog_k + (k0 + k) * D;
      double gk2 = 0.0;
      for (std::size_t ec = 0; ec < D; ++ec) {
        g_out[ec] = static_cast<T>(static_cast<double>(g_out[ec]) + wk * dk[ec]);
        gk2 += dk[ec] * dk[ec];
      }
      lap_det += wk * llog_k[k0 + k];
      sum_w_g2 += wk * gk2;
    }
    double g_tot2 = 0.0;
    for (std::size_t ec = 0; ec < D; ++ec) {
      const double g = static_cast<double>(g_out[ec]);
      g_tot2 += g * g;
    }
    lap_det += sum_w_g2 - g_tot2;
  }
  lap_r_out[b] = static_cast<T>(lap_det);
}

// =============================================================================
// 3. Reverse-Mode VJP Kernels (RMSNorm, g0_scale, Attention, Low-Rank V, NJ)
// =============================================================================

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
  if (row >= rows || C == 0) return;

  const T* xr = X + row * C;
  const T* dyr = dY + row * C;
  T* dxr = dX + row * C;
  T* dsr = dy_yu_out + row * C;
  const double inv_c = 1.0 / static_cast<double>(C);

  double ms = 0.0;
  for (std::size_t c = lane; c < C; c += 32) {
    const double xv = static_cast<double>(xr[c]);
    ms = fma(xv, xv, ms);
  }
  const double s = rsqrt(warp_sum_nf(ms) * inv_c + kRmsNormEps);

  double dot = 0.0;
  for (std::size_t c = lane; c < C; c += 32) {
    const double yu = static_cast<double>(xr[c]) * s;
    const double dy = static_cast<double>(dyr[c]);
    dsr[c] = static_cast<T>(dy * yu);
    dot = fma(dy * static_cast<double>(scale[c]), yu, dot);
  }
  const double coeff = warp_sum_nf(dot) * inv_c;
  for (std::size_t c = lane; c < C; c += 32) {
    const double yu = static_cast<double>(xr[c]) * s;
    const double dy = static_cast<double>(dyr[c]);
    dxr[c] = static_cast<T>(s * (dy * static_cast<double>(scale[c]) - yu * coeff));
  }
}

template <typename T>
__global__ void reduce_scale_per_walker_kernel(std::size_t B_c,
                                               std::size_t ne,
                                               std::size_t C,
                                               const T* per_token_ds,
                                               T* ds_per_b_out,
                                               DeviceMatrixView<T> spring_dO,
                                               std::size_t off_scale) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= B_c * C) return;
  const std::size_t b = idx / C;
  const std::size_t c = idx % C;
  double sum = 0.0;
  for (std::size_t i = 0; i < ne; ++i) sum += static_cast<double>(per_token_ds[(b * ne + i) * C + c]);
  ds_per_b_out[idx] = static_cast<T>(sum);
  if (!spring_dO.empty()) spring_dO(b, off_scale + c) = static_cast<T>(sum);
}

template <typename T>
__global__ void reduce_col_sum_accum_kernel(std::size_t B_c,
                                            std::size_t C,
                                            const T* mat,
                                            T* dst_acc) {
  const std::size_t c = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (c >= C) return;
  double sum = 0.0;
  for (std::size_t b = 0; b < B_c; ++b) sum += static_cast<double>(mat[b * C + c]);
  dst_acc[c] = static_cast<T>(static_cast<double>(dst_acc[c]) + sum);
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
  if (idx >= B_c * ne * d_g) return;
  const std::size_t c = idx % d_g;
  const double d = static_cast<double>(dg[idx]);
  dgs_per_tok[idx] = static_cast<T>(d * static_cast<double>(g0[idx]));
  dg0_acc[idx] = static_cast<T>(static_cast<double>(dg0_acc[idx]) + d * static_cast<double>(g0_scale[c]));
}

// Pair-biased attention VJP: computes dP -> dS (= dBias), then dQ, dK, dV.
// Kernel 1 (1 thread per (b, h, i)): computes dBias[b, i, j, h] and dQ[b, i, h, m].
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
                                                double inv_sqrt_qk,
                                                T* dBias_out,
                                                T* dQ_out) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= B_c * H * ne) return;
  const std::size_t i = idx % ne;
  std::size_t rem = idx / ne;
  const std::size_t h = rem % H;
  const std::size_t b = rem / H;

  const std::size_t d_qk = H * qk_dim;
  const std::size_t d_v = H * v_dim;
  const T* p_row = P_probs + ((b * H + h) * ne + i) * ne;
  const T* doi = dOut + (b * ne + i) * d_v + h * v_dim;

  double dot_p = 0.0;
  for (std::size_t j = 0; j < ne; ++j) {
    const T* vj = V + (b * ne + j) * d_v + h * v_dim;
    double dp = 0.0;
    for (std::size_t d = 0; d < v_dim; ++d) dp = fma(static_cast<double>(doi[d]), static_cast<double>(vj[d]), dp);
    dot_p = fma(static_cast<double>(p_row[j]), dp, dot_p);
  }

  T* dqi = dQ_out + (b * ne + i) * d_qk + h * qk_dim;
  for (std::size_t m = 0; m < qk_dim; ++m) dqi[m] = T(0);

  for (std::size_t j = 0; j < ne; ++j) {
    const T* vj = V + (b * ne + j) * d_v + h * v_dim;
    double dp = 0.0;
    for (std::size_t d = 0; d < v_dim; ++d) dp = fma(static_cast<double>(doi[d]), static_cast<double>(vj[d]), dp);
    const double dz = static_cast<double>(p_row[j]) * (dp - dot_p);
    dBias_out[((b * ne + i) * ne + j) * H + h] = static_cast<T>(dz);
    const T* kj = K + (b * ne + j) * d_qk + h * qk_dim;
    const double dz_sc = dz * inv_sqrt_qk;
    for (std::size_t m = 0; m < qk_dim; ++m) {
      dqi[m] = static_cast<T>(static_cast<double>(dqi[m]) + dz_sc * static_cast<double>(kj[m]));
    }
  }
}

// Kernel 2 (1 thread per (b, h, j)): computes dK[b, j, h, m] and dV[b, j, h, d] cleanly with ZERO atomics!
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
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= B_c * H * ne) return;
  const std::size_t j = idx % ne;
  std::size_t rem = idx / ne;
  const std::size_t h = rem % H;
  const std::size_t b = rem / H;

  const std::size_t d_qk = H * qk_dim;
  const std::size_t d_v = H * v_dim;
  T* dkj = dK_out + (b * ne + j) * d_qk + h * qk_dim;
  for (std::size_t m = 0; m < qk_dim; ++m) {
    double acc = 0.0;
    for (std::size_t i = 0; i < ne; ++i) {
      const double dz = static_cast<double>(dBias[((b * ne + i) * ne + j) * H + h]);
      acc = fma(dz, static_cast<double>(Q[(b * ne + i) * d_qk + h * qk_dim + m]), acc);
    }
    dkj[m] = static_cast<T>(acc);
  }
  T* dvj = dV_out + (b * ne + j) * d_v + h * v_dim;
  for (std::size_t d = 0; d < v_dim; ++d) {
    double acc = 0.0;
    for (std::size_t i = 0; i < ne; ++i) {
      const double p = static_cast<double>(P_probs[((b * H + h) * ne + i) * ne + j]);
      acc = fma(p, static_cast<double>(dOut[(b * ne + i) * d_v + h * v_dim + d]), acc);
    }
    dvj[d] = static_cast<T>(acc);
  }
}

// Low-rank VJP: dP[b, k, i, r] = sum_j dA[b, k, i, j] * V[k, r, j]
template <typename T>
__global__ void lowrank_dP_kernel(std::size_t B_c,
                                  std::size_t k_tot,
                                  std::size_t ne,
                                  std::size_t rank,
                                  const T* dA,
                                  const T* v_mat,
                                  T* dP_out) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= B_c * k_tot * ne * rank) return;
  const std::size_t r = idx % rank;
  std::size_t rem = idx / rank;
  const std::size_t i = rem % ne;
  rem /= ne;
  const std::size_t k = rem % k_tot;
  const std::size_t b = rem / k_tot;

  const T* dAi = dA + ((b * k_tot + k) * ne + i) * ne;
  const T* vkr = v_mat + (k * rank + r) * ne;
  double acc = 0.0;
  for (std::size_t j = 0; j < ne; ++j) acc = fma(static_cast<double>(dAi[j]), static_cast<double>(vkr[j]), acc);
  dP_out[idx] = static_cast<T>(acc);
}

// Low-rank VJP for V: dV_b[b, k, r, j] = sum_i P[b, k, i, r] * dA[b, k, i, j],
// writes into spring_dO[b, off_v + (k*R+r)*N + j] if enabled, and reduces into d_grad_params[off_v + ...].
template <typename T>
__global__ void lowrank_dV_per_walker_kernel(std::size_t B_c,
                                             std::size_t k_tot,
                                             std::size_t ne,
                                             std::size_t rank,
                                             const T* plr,
                                             const T* dA,
                                             T* dV_b_out,
                                             DeviceMatrixView<T> spring_dO,
                                             std::size_t off_v) {
  const std::size_t sz_v = k_tot * rank * ne;
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= B_c * sz_v) return;
  const std::size_t v_idx = idx % sz_v;
  const std::size_t b = idx / sz_v;
  const std::size_t j = v_idx % ne;
  std::size_t rem = v_idx / ne;
  const std::size_t r = rem % rank;
  const std::size_t k = rem / rank;

  const T* Pk = plr + (b * k_tot + k) * ne * rank;
  const T* dAk = dA + (b * k_tot + k) * ne * ne;
  double acc = 0.0;
  for (std::size_t i = 0; i < ne; ++i) {
    acc = fma(static_cast<double>(Pk[i * rank + r]), static_cast<double>(dAk[i * ne + j]), acc);
  }
  dV_b_out[idx] = static_cast<T>(acc);
  if (!spring_dO.empty()) spring_dO(b, off_v + v_idx) = static_cast<T>(acc);
}

// Gather dA/dP [B_c, k_tot, ne, M] into spin-channel dY [B_c * ns, k_tot * M]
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
  if (idx >= B_c * ns * km) return;
  const std::size_t col = idx % km;
  std::size_t rem = idx / km;
  const std::size_t il = rem % ns;
  const std::size_t b = rem / ns;
  const std::size_t k = col / M;
  const std::size_t m = col % M;
  dst_bns_km[idx] = src_b_k_n_m[((b * k_tot + k) * ne + (s0 + il)) * M + m];
}

// Accumulate spin-channel dx [B_c * ns, C] into full [B_c * ne, C]
template <typename T>
__global__ void scatter_add_spin_dx_kernel(std::size_t B_c,
                                           std::size_t ne,
                                           std::size_t ns,
                                           std::size_t s0,
                                           std::size_t C,
                                           const T* src_bns_c,
                                           T* dst_bne_c) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= B_c * ns * C) return;
  const std::size_t c = idx % C;
  std::size_t rem = idx / C;
  const std::size_t il = rem % ns;
  const std::size_t b = rem / ns;
  const std::size_t dst_i = (b * ne + (s0 + il)) * C + c;
  dst_bne_c[dst_i] = static_cast<T>(static_cast<double>(dst_bne_c[dst_i]) + static_cast<double>(src_bns_c[idx]));
}

// Slice [B_c * ne, C] -> [B_c * ns, C]
template <typename T>
__global__ void gather_spin_rows_kernel(std::size_t B_c,
                                        std::size_t ne,
                                        std::size_t ns,
                                        std::size_t s0,
                                        std::size_t C,
                                        const T* src_bne_c,
                                        T* dst_bns_c) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= B_c * ns * C) return;
  const std::size_t c = idx % C;
  std::size_t rem = idx / C;
  const std::size_t il = rem % ns;
  const std::size_t b = rem / ns;
  dst_bns_c[idx] = src_bne_c[(b * ne + (s0 + il)) * C + c];
}

// Neural pair Jastrow VJP: dpctx [B_c, N, N, 32 + 2*d_u] -> du [B_c * N, d_u] (no atomics!)
template <typename T>
__global__ void nj_dpctx_to_du_kernel(std::size_t B_c,
                                      std::size_t ne,
                                      std::size_t d_u,
                                      const T* u_ctx,
                                      const T* dpctx,
                                      T* du_out) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= B_c * ne * d_u) return;
  const std::size_t c = idx % d_u;
  std::size_t rem = idx / d_u;
  const std::size_t i = rem % ne;
  const std::size_t b = rem / ne;
  const std::size_t pair_in = kPairFeatDim + 2 * d_u;
  const double ui = static_cast<double>(u_ctx[(b * ne + i) * d_u + c]);
  double acc = 0.0;
  for (std::size_t j = 0; j < ne; ++j) {
    if (j == i) continue;
    const double uj = static_cast<double>(u_ctx[(b * ne + j) * d_u + c]);
    // Pair (i, j): u_i appears in +0.5*(ui+uj) and +0.5*(ui-uj)^2
    const std::size_t p_ij = (b * ne + i) * ne + j;
    const double ds_ij = static_cast<double>(dpctx[p_ij * pair_in + kPairFeatDim + c]);
    const double dq_ij = static_cast<double>(dpctx[p_ij * pair_in + kPairFeatDim + d_u + c]);
    acc += 0.5 * ds_ij + dq_ij * (ui - uj);
    // Pair (j, i): u_i appears as second electron in +0.5*(uj+ui) and +0.5*(uj-ui)^2
    const std::size_t p_ji = (b * ne + j) * ne + i;
    const double ds_ji = static_cast<double>(dpctx[p_ji * pair_in + kPairFeatDim + c]);
    const double dq_ji = static_cast<double>(dpctx[p_ji * pair_in + kPairFeatDim + d_u + c]);
    acc += 0.5 * ds_ji - dq_ji * (uj - ui);
  }
  du_out[idx] = static_cast<T>(acc);
}

// HF Orbital MSE loss + cotangent for full_det NodusFormer (no j_scale since Jastrow is post-det!)
template <typename T>
__global__ void nf_orb_mse_loss_cot_kernel(std::size_t B_c,
                                           std::size_t K_state,
                                           std::size_t K_det,
                                           std::size_t ne,
                                           std::size_t na,
                                           std::size_t nb,
                                           double inv_denom,
                                           const T* full_A,
                                           const T* target_alpha,
                                           const T* target_beta,
                                           T* cot_A_out,
                                           double* loss_b_out) {
  const std::size_t b = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (b >= B_c) return;
  const std::size_t k_tot = K_state * K_det;
  const std::size_t nn = ne * ne;
  double l_acc = 0.0;
  for (std::size_t s = 0; s < K_state; ++s) {
    const T* ta = (na > 0 && target_alpha) ? (target_alpha + (b * K_state + s) * na * na) : nullptr;
    const T* tb = (nb > 0 && target_beta) ? (target_beta + (b * K_state + s) * nb * nb) : nullptr;
    for (std::size_t k = 0; k < K_det; ++k) {
      const std::size_t base = (b * k_tot + (s * K_det + k)) * nn;
      for (std::size_t i = 0; i < ne; ++i) {
        for (std::size_t j = 0; j < ne; ++j) {
          double t_val = 0.0;
          if (i < na && j < na && ta) t_val = static_cast<double>(ta[i * na + j]);
          else if (i >= na && j >= na && tb) t_val = static_cast<double>(tb[(i - na) * nb + (j - na)]);
          const double diff = static_cast<double>(full_A[base + i * ne + j]) - t_val;
          l_acc += diff * diff * inv_denom;
          if (cot_A_out) cot_A_out[base + i * ne + j] = static_cast<T>(2.0 * diff * inv_denom);
        }
      }
    }
  }
  loss_b_out[b] = l_acc;
}

template <typename T>
void eval_rmsnorm_vjp_helper(CudaContext& ctx,
                             std::size_t B_c,
                             std::size_t ne,
                             std::size_t C,
                             const net::NodusFormerWavefunction::ScaleRef& sr,
                             const T* P,
                             ConstDeviceMatrixView<T> X_in,
                             ConstDeviceMatrixView<T> dY,
                             DeviceMatrixView<T> dX_out,
                             T* d_grad_params_acc,
                             DeviceMatrixView<T> spring_dO) {
  DeviceArenaScope scope(ctx.arena());
  const std::size_t rows = B_c * ne;
  T* dy_yu = ctx.arena().alloc<T>(rows * C);
  const unsigned int warp_blks = static_cast<unsigned int>((rows * 32 + 127) / 128);
  rmsnorm_vjp_tokens_warp_kernel<T><<<warp_blks, 128, 0, ctx.stream()>>>(
      X_in.data(), P + sr.off, dY.data(), dX_out.data(), dy_yu, rows, C);
  T* ds_b = ctx.arena().alloc<T>(B_c * C);
  reduce_scale_per_walker_kernel<T>
      <<<static_cast<unsigned int>((B_c * C + 255) / 256), 256, 0, ctx.stream()>>>(
          B_c, ne, C, dy_yu, ds_b, spring_dO, sr.off);
  if (d_grad_params_acc) {
    reduce_col_sum_accum_kernel<T>
        <<<static_cast<unsigned int>((C + 255) / 256), 256, 0, ctx.stream()>>>(
            B_c, C, ds_b, d_grad_params_acc + sr.off);
  }
}

}  // namespace

// =============================================================================
// GpuNodusFormer<T> Constructors & Parameter Sync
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

  const std::size_t ne = sys_.num_electrons();
  const std::size_t d_a = lay_.many_body_dim;
  const std::size_t jet_bytes_per_walker =
      (3 * ne + 2) * (ne * d_a * 4 + lay_.k_tot * ne * cfg_.lowrank_rank * 2) * sizeof(T) +
      (ne * ne * 8 * 96) * sizeof(T);
  const std::size_t target_budget = 160ULL * 1024ULL * 1024ULL;
  this->jet_chunk_size_ = std::max<std::size_t>(
      16, std::min<std::size_t>(512, target_budget / std::max<std::size_t>(1, jet_bytes_per_walker)));
  this->vjp_chunk_size_ = 512;
  this->log_psi_chunk_size_ = 2048;
}

template <typename T>
GpuNodusFormer<T>::GpuNodusFormer(CudaContext& ctx,
                                  SystemSpec sys,
                                  net::NodusFormerConfig cfg,
                                  std::uint64_t init_seed)
    : GpuNodusFormer(ctx, net::NodusFormerWavefunction(std::move(sys), std::move(cfg), init_seed)) {}

template <typename T>
void GpuNodusFormer<T>::upload_params(CudaContext& ctx, const double* h_params) {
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
  spins_ = std::move(spins);
  detail::upload_fp64_array<T>(ctx, spins_.data(), d_spins_.data(), spins_.size());
}

// =============================================================================
// Primal Batched Evaluation (`eval_log_psi_batch`)
// =============================================================================

template <typename T>
void GpuNodusFormer<T>::eval_log_psi_chunk(CudaContext& ctx,
                                           std::size_t B_c,
                                           const T* d_R_c,
                                           T* d_sign_c,
                                           T* d_log_abs_c) const {
  DeviceArenaScope scope(ctx.arena());
  const std::size_t ne = sys_.num_electrons();
  const std::size_t na = sys_.num_atoms();
  const std::size_t npairs = ne * ne;
  const std::size_t d_in = lay_.feat_spec.d1_in + 1;
  const std::size_t d_g = cfg_.embed_dim;
  const std::size_t d_a = lay_.many_body_dim;
  const std::size_t d_qk = cfg_.num_heads * cfg_.qk_dim;
  const std::size_t k_tot = lay_.k_tot;
  const std::size_t rank = cfg_.lowrank_rank;
  const T inv_sqrt_qk = static_cast<T>(1.0 / std::sqrt(static_cast<double>(cfg_.qk_dim)));
  const T* P = d_params_.data();

  T* d_ae = (na > 0) ? ctx.arena().alloc<T>(B_c * ne * na * 3) : nullptr;
  T* d_r_ae = (na > 0) ? ctx.arena().alloc<T>(B_c * ne * na) : nullptr;
  T* d_ee = ctx.arena().alloc<T>(B_c * npairs * 3);
  T* d_r_ee = ctx.arena().alloc<T>(B_c * npairs);
  detail::cuda_build_raw_coords_batch<T>(ctx, B_c, ne, na, d_R_c, d_atoms_.data(), d_ae, d_r_ae, d_ee, d_r_ee);

  T* d_ae_f = ctx.arena().alloc<T>(B_c * ne * lay_.feat_spec.d1_in);
  detail::cuda_eval_input_features_primal_batch<T>(
      ctx, B_c, detail::GpuFeatureParams::from_spec(lay_.feat_spec), d_ae, d_r_ae, nullptr, nullptr, d_ae_f, nullptr);
  DeviceMatrixView<T> feat = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, d_in);
  detail::cuda_append_spins_primal_batch<T>(ctx, B_c, ne, lay_.feat_spec.d1_in, d_ae_f, d_spins_.data(), feat.data());

  DeviceMatrixView<T> pair_f = make_device_arena_matrix<T>(ctx.arena(), B_c * npairs, kPairFeatDim);
  build_pair_rbf_primal_kernel<T>
      <<<static_cast<unsigned int>((B_c * npairs + 255) / 256), 256, 0, ctx.stream()>>>(
          B_c, ne, d_ee, d_spins_.data(), pair_f.data());

  DeviceMatrixView<T> g0 = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, d_g);
  blas::gemm<T>(ctx, feat, ConstDeviceMatrixView<T>(P + lay_.embed.off_w, d_in, d_g), g0);
  DeviceMatrixView<T> g = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, d_g);
  FERMINET_CUDA_CHECK(cudaMemcpyAsync(g.data(), g0.data(), g.size() * sizeof(T), cudaMemcpyDeviceToDevice, ctx.stream()));

  DeviceMatrixView<T> a = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, d_a);
  DeviceMatrixView<T> q_buf = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, d_qk);
  DeviceMatrixView<T> k_buf = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, d_qk);
  DeviceMatrixView<T> v_buf = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, d_a);
  DeviceMatrixView<T> b_buf = make_device_arena_matrix<T>(ctx.arena(), B_c * npairs, cfg_.num_heads);
  DeviceMatrixView<T> tmp_a = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, d_a);

  const unsigned int rn_blks = static_cast<unsigned int>((B_c * ne * 32 + 127) / 128);
  const unsigned int attn_blks = static_cast<unsigned int>((B_c * cfg_.num_heads * ne + 255) / 256);

  std::size_t d_idx = 0;
  for (std::size_t t = 0; t < cfg_.num_layers; ++t) {
    DeviceMatrixView<T> z = g;
    for (const auto& mr : lay_.mlp[t]) {
      DeviceMatrixView<T> zn = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, mr.out_dim);
      blas::gemm<T>(ctx, z, ConstDeviceMatrixView<T>(P + mr.off_w, mr.in_dim, mr.out_dim), zn);
      tanh_bias_nf_kernel<T>
          <<<static_cast<unsigned int>((zn.size() + 255) / 256), 256, 0, ctx.stream()>>>(
              zn.data(), P + mr.off_b, zn.data(), B_c * ne, mr.out_dim);
      z = zn;
    }
    const T* gs_ptr = (t > 0) ? (P + lay_.g0_scale[t - 1].off) : nullptr;
    add_residual_g0_kernel<T>
        <<<static_cast<unsigned int>((g.size() + 255) / 256), 256, 0, ctx.stream()>>>(
            g.data(), z.data(), g0.data(), gs_ptr, g.data(), B_c * ne, d_g);
    if (cfg_.use_layer_norm) {
      rmsnorm_primal_warp_kernel<T><<<rn_blks, 128, 0, ctx.stream()>>>(
          g.data(), P + lay_.norm_g[t].off, g.data(), B_c * ne, d_g);
    }

    if (t == 0) {
      const auto& a0 = lay_.attn_l0;
      blas::gemm<T>(ctx, g, ConstDeviceMatrixView<T>(P + a0.q_w.off_w, d_g, d_qk), q_buf, inv_sqrt_qk, T(0));
      blas::gemm<T>(ctx, g, ConstDeviceMatrixView<T>(P + a0.k_w.off_w, d_g, d_qk), k_buf);
      blas::gemm<T>(ctx, g, ConstDeviceMatrixView<T>(P + a0.v_w.off_w, d_g, d_a), v_buf);
      blas::gemm<T>(ctx, pair_f, ConstDeviceMatrixView<T>(P + a0.pair_w.off_w, kPairFeatDim, cfg_.num_heads), b_buf);
      biased_attention_primal_kernel<T><<<attn_blks, 256, 0, ctx.stream()>>>(
          B_c, ne, cfg_.num_heads, cfg_.qk_dim, cfg_.heads_dim,
          q_buf.data(), k_buf.data(), v_buf.data(), b_buf.data(), a.data(), false, nullptr);
      if (cfg_.use_layer_norm) {
        rmsnorm_primal_warp_kernel<T><<<rn_blks, 128, 0, ctx.stream()>>>(
            a.data(), P + lay_.norm_a0.off, a.data(), B_c * ne, d_a);
      }
    } else if (d_idx < lay_.dense_steps.size() && lay_.dense_steps[d_idx] == t) {
      const auto& da = lay_.dense_attn[d_idx];
      blas::gemm<T>(ctx, g, ConstDeviceMatrixView<T>(P + da.q_w.off_w, d_g, d_qk), q_buf, inv_sqrt_qk, T(0));
      blas::gemm<T>(ctx, a, ConstDeviceMatrixView<T>(P + da.q_w_a.off_w, d_a, d_qk), q_buf, inv_sqrt_qk, T(1));
      blas::gemm<T>(ctx, g, ConstDeviceMatrixView<T>(P + da.k_w.off_w, d_g, d_qk), k_buf);
      blas::gemm<T>(ctx, g, ConstDeviceMatrixView<T>(P + da.v_w.off_w, d_g, d_a), v_buf);
      blas::gemm<T>(ctx, pair_f, ConstDeviceMatrixView<T>(P + da.pair_w.off_w, kPairFeatDim, cfg_.num_heads), b_buf);
      biased_attention_primal_kernel<T><<<attn_blks, 256, 0, ctx.stream()>>>(
          B_c, ne, cfg_.num_heads, cfg_.qk_dim, cfg_.heads_dim,
          q_buf.data(), k_buf.data(), v_buf.data(), b_buf.data(), a.data(), true, nullptr);

      const auto& dm = lay_.dense_mlp[d_idx];
      blas::gemm<T>(ctx, g, ConstDeviceMatrixView<T>(P + dm.w_ga.off_w, d_g, d_a), tmp_a);
      blas::gemm<T>(ctx, a, ConstDeviceMatrixView<T>(P + dm.w_aa.off_w, d_a, d_a), tmp_a, T(1), T(1));
      tanh_bias_nf_kernel<T>
          <<<static_cast<unsigned int>((tmp_a.size() + 255) / 256), 256, 0, ctx.stream()>>>(
              tmp_a.data(), P + dm.off_b_a, tmp_a.data(), B_c * ne, d_a);
      blas::axpy<T>(ctx, a.size(), T(1), tmp_a.data(), a.data());
      if (cfg_.use_layer_norm) {
        rmsnorm_primal_warp_kernel<T><<<rn_blks, 128, 0, ctx.stream()>>>(
            a.data(), P + lay_.dense_norm_a[d_idx].off, a.data(), B_c * ne, d_a);
      }
      ++d_idx;
    }
  }

  // Orbitals A_1e [B_c, k_tot, N, N] & P_lr [B_c, k_tot, N, R]
  T* a1e = ctx.arena().alloc<T>(B_c * k_tot * ne * ne);
  T* plr = ctx.arena().alloc<T>(B_c * k_tot * ne * rank);
  for (std::size_t ch = 0; ch < lay_.active_spin_counts.size(); ++ch) {
    const std::size_t ns = lay_.active_spin_counts[ch];
    const std::size_t s0 = lay_.active_spin_offsets[ch];
    const std::size_t m1 = k_tot * ne;
    const std::size_t mr = k_tot * rank;

    DeviceMatrixView<T> g_ch = make_device_arena_matrix<T>(ctx.arena(), B_c * ns, d_g);
    gather_spin_rows_kernel<T>
        <<<static_cast<unsigned int>((g_ch.size() + 255) / 256), 256, 0, ctx.stream()>>>(
            B_c, ne, ns, s0, d_g, g.data(), g_ch.data());
    DeviceMatrixView<T> o1_ch = make_device_arena_matrix<T>(ctx.arena(), B_c * ns, m1);
    const auto& o1 = lay_.orbital_1e[ch];
    blas::gemm<T>(ctx, g_ch, ConstDeviceMatrixView<T>(P + o1.off_w, d_g, m1), o1_ch);
    DeviceMatrixView<T> env1 = make_device_arena_matrix<T>(ctx.arena(), B_c * ns, m1);
    detail::cuda_eval_envelope_channel_primal_batch<T>(
        ctx, B_c, ne, s0, lay_.env_1e_spec, ch, P, d_kpoints_.data(), d_ae, d_r_ae, env1);
    scatter_orb_env_kernel<T>
        <<<static_cast<unsigned int>((B_c * ns * m1 + 255) / 256), 256, 0, ctx.stream()>>>(
            B_c, ne, ns, s0, k_tot, ne, o1_ch.data(), o1.has_bias ? (P + o1.off_b) : nullptr,
            env1.data(), nullptr, a1e);

    DeviceMatrixView<T> a_ch = make_device_arena_matrix<T>(ctx.arena(), B_c * ns, d_a);
    gather_spin_rows_kernel<T>
        <<<static_cast<unsigned int>((a_ch.size() + 255) / 256), 256, 0, ctx.stream()>>>(
            B_c, ne, ns, s0, d_a, a.data(), a_ch.data());
    DeviceMatrixView<T> olr_ch = make_device_arena_matrix<T>(ctx.arena(), B_c * ns, mr);
    const auto& olr = lay_.orbital_lr[ch];
    blas::gemm<T>(ctx, a_ch, ConstDeviceMatrixView<T>(P + olr.off_w, d_a, mr), olr_ch);
    DeviceMatrixView<T> envr = make_device_arena_matrix<T>(ctx.arena(), B_c * ns, mr);
    detail::cuda_eval_envelope_channel_primal_batch<T>(
        ctx, B_c, ne, s0, lay_.env_lr_spec, ch, P, d_kpoints_.data(), d_ae, d_r_ae, envr);
    scatter_orb_env_kernel<T>
        <<<static_cast<unsigned int>((B_c * ns * mr + 255) / 256), 256, 0, ctx.stream()>>>(
            B_c, ne, ns, s0, k_tot, rank, olr_ch.data(), nullptr, envr.data(), nullptr, plr);
  }

  T* full_A = ctx.arena().alloc<T>(B_c * k_tot * ne * ne);
  assemble_lowrank_A_kernel<T>
      <<<static_cast<unsigned int>((B_c * k_tot * ne * ne + 255) / 256), 256, 0, ctx.stream()>>>(
          B_c, k_tot, ne, rank, a1e, plr, P + lay_.off_lowrank_v, full_A);

  const std::size_t M_mats = B_c * k_tot;
  double* lu_scr = ctx.arena().alloc<double>(M_mats * ne * ne);
  int* piv_scr = ctx.arena().alloc<int>(M_mats * ne);
  double* signs_k = ctx.arena().alloc<double>(M_mats);
  double* logdets_k = ctx.arena().alloc<double>(M_mats);
  fp64_slogdet_and_inv_kernel<T>
      <<<static_cast<unsigned int>((M_mats + 127) / 128), 128, 0, ctx.stream()>>>(
          M_mats, ne, full_A, lu_scr, piv_scr, signs_k, logdets_k, nullptr);

  T* j_simple = nullptr;
  if (lay_.jas_spec.kind == net::JastrowKind::kSimpleEE) {
    j_simple = ctx.arena().alloc<T>(B_c);
    detail::cuda_eval_jastrow_primal_batch<T>(
        ctx, B_c, detail::GpuJastrowParams::from_spec(lay_.jas_spec), P, d_ee, d_r_ee, j_simple);
  }
  T* j_neural = nullptr;
  if (lay_.nj.enabled) {
    const std::size_t d_u = cfg_.pair_jastrow_ctx_dim;
    const std::size_t d_h = cfg_.pair_jastrow_hidden_dim;
    const std::size_t pair_in = kPairFeatDim + 2 * d_u;
    const double alpha = 1.0 / (cfg_.pair_jastrow_r0 * cfg_.pair_jastrow_r0);
    DeviceMatrixView<T> u_ctx = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, d_u);
    blas::gemm<T>(ctx, g, ConstDeviceMatrixView<T>(P + lay_.nj.w_u.off_w, d_g, d_u), u_ctx);
    DeviceMatrixView<T> pctx = make_device_arena_matrix<T>(ctx.arena(), B_c * npairs, pair_in);
    build_nj_pctx_primal_kernel<T>
        <<<static_cast<unsigned int>((B_c * npairs + 255) / 256), 256, 0, ctx.stream()>>>(
            B_c, ne, d_u, pair_f.data(), u_ctx.data(), pctx.data());
    DeviceMatrixView<T> h_mat = make_device_arena_matrix<T>(ctx.arena(), B_c * npairs, d_h);
    blas::gemm<T>(ctx, pctx, ConstDeviceMatrixView<T>(P + lay_.nj.w1.off_w, pair_in, d_h), h_mat);
    tanh_bias_nf_kernel<T>
        <<<static_cast<unsigned int>((h_mat.size() + 255) / 256), 256, 0, ctx.stream()>>>(
            h_mat.data(), P + lay_.nj.off_b1, h_mat.data(), B_c * npairs, d_h);
    DeviceMatrixView<T> z_mat = make_device_arena_matrix<T>(ctx.arena(), B_c * npairs, 1);
    blas::gemm<T>(ctx, h_mat, ConstDeviceMatrixView<T>(P + lay_.nj.w2.off_w, d_h, 1), z_mat);
    j_neural = ctx.arena().alloc<T>(B_c);
    nj_damped_tanh_sum_primal_kernel<T>
        <<<static_cast<unsigned int>((B_c + 255) / 256), 256, 0, ctx.stream()>>>(
            B_c, ne, cfg_.pair_jastrow_scale, alpha, d_ee, z_mat.data(), j_neural, nullptr, nullptr);
  }

  const std::size_t s_idx = (this->active_state() < lay_.num_states) ? this->active_state() : 0;
  const double s_scale = (s_idx < cfg_.state_scale.size()) ? cfg_.state_scale[s_idx] : 0.0;
  combine_logsumexp_primal_vjp_kernel<T>
      <<<static_cast<unsigned int>((B_c + 255) / 256), 256, 0, ctx.stream()>>>(
          B_c, k_tot, cfg_.determinants, ne, signs_k, logdets_k, nullptr,
          j_simple, j_neural, s_scale, nullptr, d_sign_c, d_log_abs_c, nullptr, s_idx);
}

template <typename T>
void GpuNodusFormer<T>::eval_log_psi_batch(CudaContext& ctx,
                                           std::size_t B,
                                           const T* d_R,
                                           T* d_sign,
                                           T* d_log_abs) const {
  if (B == 0) return;
  const std::size_t D = 3 * sys_.num_electrons();
  const std::size_t chunk = this->log_psi_chunk_size_;
  for (std::size_t b0 = 0; b0 < B; b0 += chunk) {
    const std::size_t B_c = std::min(chunk, B - b0);
    eval_log_psi_chunk(ctx, B_c, d_R + b0 * D, d_sign + b0, d_log_abs + b0);
  }
}

// =============================================================================
// Batched Analytical Forward-Laplacian (`eval_jet_batch`)
// =============================================================================

template <typename T>
void GpuNodusFormer<T>::eval_jet_chunk(CudaContext& ctx,
                                       std::size_t B_c,
                                       const T* d_R_c,
                                       T* d_sign_c,
                                       T* d_log_abs_c,
                                       T* d_grad_c,
                                       T* d_lap_c,
                                       const T* d_metric_c) const {
  DeviceArenaScope scope(ctx.arena());
  const std::size_t ne = sys_.num_electrons();
  const std::size_t na = sys_.num_atoms();
  const std::size_t D = 3 * ne;
  const std::size_t npairs = ne * ne;
  const std::size_t d_in = lay_.feat_spec.d1_in + 1;
  const std::size_t d_g = cfg_.embed_dim;
  const std::size_t d_a = lay_.many_body_dim;
  const std::size_t d_qk = cfg_.num_heads * cfg_.qk_dim;
  const std::size_t k_tot = lay_.k_tot;
  const std::size_t rank = cfg_.lowrank_rank;
  const T inv_sqrt_qk = static_cast<T>(1.0 / std::sqrt(static_cast<double>(cfg_.qk_dim)));
  const T* P = d_params_.data();

  // 1. 1e features + local 5-plane ae/rae + extract 5-plane feat_5p [B_c, 5, ne, d_in]
  DeviceJetView<T> ae_feat_full = make_device_arena_jet<T>(ctx.arena(), B_c, D, ne, lay_.feat_spec.d1_in);
  DeviceJetView<T> ae_loc_5p = make_device_arena_jet<T>(ctx.arena(), B_c * ne, 3, na, 3);
  DeviceJetView<T> rae_loc_5p = make_device_arena_jet<T>(ctx.arena(), B_c * ne, 3, na, 1);
  detail::cuda_build_one_electron_feature_jet_batch<T>(
      ctx, B_c, detail::GpuFeatureParams::from_spec(lay_.feat_spec), d_R_c, d_atoms_.data(),
      d_metric_c, ae_feat_full, ae_loc_5p, rae_loc_5p);

  DeviceJetView<T> feat_5p = make_device_arena_jet<T>(ctx.arena(), B_c, 3, ne, d_in);
  extract_1e_feat_5p_kernel<T>
      <<<static_cast<unsigned int>((B_c * ne * d_in + 255) / 256), 256, 0, ctx.stream()>>>(
          B_c, ne, lay_.feat_spec.d1_in, ae_feat_full, d_spins_.data(), feat_5p);

  DeviceJetView<T> g0_5p = make_device_arena_jet<T>(ctx.arena(), B_c, 3, ne, d_g);
  cuda_linear_jet<T>(ctx, feat_5p, ConstDeviceMatrixView<T>(P + lay_.embed.off_w, d_in, d_g), nullptr, g0_5p);
  DeviceJetView<T> g_5p = make_device_arena_jet<T>(ctx.arena(), B_c, 3, ne, d_g);
  cuda_copy_jet<T>(ctx, g0_5p, g_5p);

  // 2. 8-plane pair-sparse smooth RBFs [B_c, 8, ne*ne, 32]
  DeviceJetView<T> pair_rbf_8p = make_device_arena_jet<T>(ctx.arena(), B_c, 6, npairs, kPairFeatDim);
  build_pair_rbf_8p_kernel<T>
      <<<static_cast<unsigned int>((B_c * npairs + 255) / 256), 256, 0, ctx.stream()>>>(
          B_c, ne, d_R_c, d_spins_.data(), d_metric_c, pair_rbf_8p);

  // 3. Fast-1e / Slow-many-body Loop Transformer
  DeviceJetView<T> a_full = make_device_arena_jet<T>(ctx.arena(), B_c, D, ne, d_a);
  DeviceJetView<T> q_5p = make_device_arena_jet<T>(ctx.arena(), B_c, 3, ne, d_qk);
  DeviceJetView<T> k_5p = make_device_arena_jet<T>(ctx.arena(), B_c, 3, ne, d_qk);
  DeviceJetView<T> v_5p = make_device_arena_jet<T>(ctx.arena(), B_c, 3, ne, d_a);
  DeviceJetView<T> b_8p = make_device_arena_jet<T>(ctx.arena(), B_c, 6, npairs, cfg_.num_heads);
  DeviceJetView<T> q_full = make_device_arena_jet<T>(ctx.arena(), B_c, D, ne, d_qk);
  DeviceJetView<T> hg_5p = make_device_arena_jet<T>(ctx.arena(), B_c, 3, ne, d_a);
  DeviceJetView<T> ha_full = make_device_arena_jet<T>(ctx.arena(), B_c, D, ne, d_a);
  DeviceJetView<T> g_tmp = make_device_arena_jet<T>(ctx.arena(), B_c, 3, ne, d_g);
  DeviceJetView<T> a_tmp = make_device_arena_jet<T>(ctx.arena(), B_c, D, ne, d_a);

  const std::size_t scr_l0 = 12 * ne + cfg_.heads_dim;
  const std::size_t scr_dn = 11 * ne + cfg_.heads_dim + 3 * cfg_.qk_dim +
                             cfg_.qk_dim * cfg_.heads_dim + cfg_.qk_dim * cfg_.qk_dim;
  const std::size_t scr_stride = std::max(scr_l0, scr_dn);
  double* attn_scr = ctx.arena().alloc<double>(B_c * cfg_.num_heads * ne * scr_stride);

  const unsigned int rn_blks = static_cast<unsigned int>((B_c * ne * 32 + 127) / 128);
  const unsigned int attn_blks = static_cast<unsigned int>((B_c * cfg_.num_heads * ne + 127) / 128);

  std::size_t d_idx = 0;
  for (std::size_t t = 0; t < cfg_.num_layers; ++t) {
    DeviceJetView<T> z_5p = g_5p;
    for (const auto& mr : lay_.mlp[t]) {
      DeviceJetView<T> zn = make_device_arena_jet<T>(ctx.arena(), B_c, 3, ne, mr.out_dim);
      cuda_linear_jet<T>(ctx, z_5p, ConstDeviceMatrixView<T>(P + mr.off_w, mr.in_dim, mr.out_dim),
                         P + mr.off_b, zn);
      cuda_tanh_jet<T>(ctx, zn, zn);
      z_5p = zn;
    }
    cuda_axpy_jet<T>(ctx, T(1), z_5p, g_5p);
    if (t > 0) {
      add_g0_scale_jet_5p_kernel<T>
          <<<static_cast<unsigned int>((B_c * 5 * ne * d_g + 255) / 256), 256, 0, ctx.stream()>>>(
              B_c, ne, d_g, P + lay_.g0_scale[t - 1].off, g0_5p, g_5p);
    }
    if (cfg_.use_layer_norm) {
      rmsnorm_jet_warp_kernel<T><<<rn_blks, 128, 0, ctx.stream()>>>(g_5p, P + lay_.norm_g[t].off, g_tmp);
      cuda_copy_jet<T>(ctx, g_tmp, g_5p);
    }

    if (t == 0) {
      const auto& a0 = lay_.attn_l0;
      cuda_linear_jet<T>(ctx, g_5p, ConstDeviceMatrixView<T>(P + a0.q_w.off_w, d_g, d_qk), nullptr, q_5p);
      cuda_scale_jet<T>(ctx, inv_sqrt_qk, q_5p);
      cuda_linear_jet<T>(ctx, g_5p, ConstDeviceMatrixView<T>(P + a0.k_w.off_w, d_g, d_qk), nullptr, k_5p);
      cuda_linear_jet<T>(ctx, g_5p, ConstDeviceMatrixView<T>(P + a0.v_w.off_w, d_g, d_a), nullptr, v_5p);
      cuda_linear_jet<T>(ctx, pair_rbf_8p,
                         ConstDeviceMatrixView<T>(P + a0.pair_w.off_w, kPairFeatDim, cfg_.num_heads),
                         nullptr, b_8p);
      sparse_qk_bias_attention_jet_kernel<T><<<attn_blks, 128, 0, ctx.stream()>>>(
          B_c, ne, cfg_.num_heads, cfg_.qk_dim, cfg_.heads_dim,
          q_5p, k_5p, v_5p, b_8p, a_full, attn_scr, scr_stride);
      if (cfg_.use_layer_norm) {
        rmsnorm_jet_warp_kernel<T><<<rn_blks, 128, 0, ctx.stream()>>>(a_full, P + lay_.norm_a0.off, a_tmp);
        cuda_copy_jet<T>(ctx, a_tmp, a_full);
      }
    } else if (d_idx < lay_.dense_steps.size() && lay_.dense_steps[d_idx] == t) {
      const auto& da = lay_.dense_attn[d_idx];
      cuda_linear_jet<T>(ctx, g_5p, ConstDeviceMatrixView<T>(P + da.q_w.off_w, d_g, d_qk), nullptr, q_5p);
      cuda_linear_jet<T>(ctx, a_full, ConstDeviceMatrixView<T>(P + da.q_w_a.off_w, d_a, d_qk), nullptr, q_full);
      sparse_dense_add_jet_kernel<T>
          <<<static_cast<unsigned int>((B_c * ne * d_qk + 255) / 256), 256, 0, ctx.stream()>>>(
              B_c, ne, d_qk, q_5p, q_full);
      cuda_scale_jet<T>(ctx, inv_sqrt_qk, q_full);
      cuda_linear_jet<T>(ctx, g_5p, ConstDeviceMatrixView<T>(P + da.k_w.off_w, d_g, d_qk), nullptr, k_5p);
      cuda_linear_jet<T>(ctx, g_5p, ConstDeviceMatrixView<T>(P + da.v_w.off_w, d_g, d_a), nullptr, v_5p);
      cuda_linear_jet<T>(ctx, pair_rbf_8p,
                         ConstDeviceMatrixView<T>(P + da.pair_w.off_w, kPairFeatDim, cfg_.num_heads),
                         nullptr, b_8p);
      factored_dense_q_bias_attention_jet_accum_kernel<T><<<attn_blks, 128, 0, ctx.stream()>>>(
          B_c, ne, cfg_.num_heads, cfg_.qk_dim, cfg_.heads_dim,
          q_full, k_5p, v_5p, b_8p, a_full, attn_scr, scr_stride);

      const auto& dm = lay_.dense_mlp[d_idx];
      cuda_linear_jet<T>(ctx, g_5p, ConstDeviceMatrixView<T>(P + dm.w_ga.off_w, d_g, d_a),
                         P + dm.off_b_a, hg_5p);
      cuda_linear_jet<T>(ctx, a_full, ConstDeviceMatrixView<T>(P + dm.w_aa.off_w, d_a, d_a),
                         nullptr, ha_full);
      sparse_dense_add_jet_kernel<T>
          <<<static_cast<unsigned int>((B_c * ne * d_a + 255) / 256), 256, 0, ctx.stream()>>>(
              B_c, ne, d_a, hg_5p, ha_full);
      cuda_tanh_jet<T>(ctx, ha_full, ha_full);
      cuda_axpy_jet<T>(ctx, T(1), ha_full, a_full);
      if (cfg_.use_layer_norm) {
        rmsnorm_jet_warp_kernel<T><<<rn_blks, 128, 0, ctx.stream()>>>(
            a_full, P + lay_.dense_norm_a[d_idx].off, a_tmp);
        cuda_copy_jet<T>(ctx, a_tmp, a_full);
      }
      ++d_idx;
    }
  }

  // 4. Orbital factors A_1e (5-plane) & P_lr (full (3N+2)-plane)
  T* a1e_val = ctx.arena().alloc<T>(B_c * k_tot * ne * ne);
  T* a1e_grad = ctx.arena().alloc<T>(B_c * 3 * k_tot * ne * ne);
  T* a1e_lap = ctx.arena().alloc<T>(B_c * k_tot * ne * ne);
  T* plr_val = ctx.arena().alloc<T>(B_c * k_tot * ne * rank);
  T* plr_grad = ctx.arena().alloc<T>(B_c * D * k_tot * ne * rank);
  T* plr_lap = ctx.arena().alloc<T>(B_c * k_tot * ne * rank);

  for (std::size_t ch = 0; ch < lay_.active_spin_counts.size(); ++ch) {
    const std::size_t ns = lay_.active_spin_counts[ch];
    const std::size_t s0 = lay_.active_spin_offsets[ch];
    const std::size_t m1 = k_tot * ne;
    const std::size_t mr = k_tot * rank;

    DeviceJetView<T> g_ch = make_device_arena_jet<T>(ctx.arena(), B_c, 3, ns, d_g);
    slice_jet_tokens_kernel<T>
        <<<static_cast<unsigned int>((B_c * 5 * ns * d_g + 255) / 256), 256, 0, ctx.stream()>>>(
            B_c, 5, ne, s0, ns, d_g, g_5p.data(), g_ch.data());
    const auto& o1 = lay_.orbital_1e[ch];
    DeviceJetView<T> o1_5p = make_device_arena_jet<T>(ctx.arena(), B_c, 3, ns, m1);
    cuda_linear_jet<T>(ctx, g_ch, ConstDeviceMatrixView<T>(P + o1.off_w, d_g, m1),
                       o1.has_bias ? (P + o1.off_b) : nullptr, o1_5p);

    const bool is_null = (lay_.env_1e_spec.cfg.kind == net::EnvelopeKind::kNull);
    const auto& cm1 = lay_.env_1e_spec.channels[ch];
    fuse_iso_env_1e_5p_scatter_kernel<T>
        <<<static_cast<unsigned int>((B_c * ns * m1 + 255) / 256), 256, 0, ctx.stream()>>>(
            B_c, ne, na, ns, s0, k_tot, is_null,
            is_null ? nullptr : (P + cm1.off_pi),
            is_null ? nullptr : (P + cm1.off_sigma),
            rae_loc_5p, o1_5p, a1e_val, a1e_grad, a1e_lap);

    DeviceJetView<T> a_ch = make_device_arena_jet<T>(ctx.arena(), B_c, D, ns, d_a);
    slice_jet_tokens_kernel<T>
        <<<static_cast<unsigned int>((B_c * (D + 2) * ns * d_a + 255) / 256), 256, 0, ctx.stream()>>>(
            B_c, D + 2, ne, s0, ns, d_a, a_full.data(), a_ch.data());
    const auto& olr = lay_.orbital_lr[ch];
    DeviceJetView<T> p_ch = make_device_arena_jet<T>(ctx.arena(), B_c, D, ns, mr);
    cuda_linear_jet<T>(ctx, a_ch, ConstDeviceMatrixView<T>(P + olr.off_w, d_a, mr), nullptr, p_ch);
    detail::cuda_fuse_envelope_jet_sparse_batch<T>(
        ctx, B_c, ne, s0, lay_.env_lr_spec, ch, P, d_kpoints_.data(), ae_loc_5p, rae_loc_5p, p_ch);
    scatter_plr_jet_kernel<T>
        <<<static_cast<unsigned int>((B_c * (D + 2) * ns * mr + 255) / 256), 256, 0, ctx.stream()>>>(
            B_c, ne, ns, s0, k_tot, rank, p_ch, plr_val, plr_grad, plr_lap);
  }

  // 5. FP64-promoted O(K N^3 + 3 K N^2 R^2) Low-Rank slogdet Jet
  const std::size_t M_mats = B_c * k_tot;
  const std::size_t stride_s = 2 * ne * ne + rank * ne + rank * rank + ne + rank;
  double* det_scr = ctx.arena().alloc<double>(M_mats * stride_s);
  int* piv_scr = ctx.arena().alloc<int>(M_mats * ne);
  double* signs_k = ctx.arena().alloc<double>(M_mats);
  double* logdets_k = ctx.arena().alloc<double>(M_mats);
  double* dlog_k = ctx.arena().alloc<double>(M_mats * D);
  double* llog_k = ctx.arena().alloc<double>(M_mats);

  lowrank_slogdet_jet_fp64_kernel<T>
      <<<static_cast<unsigned int>((M_mats + 127) / 128), 128, 0, ctx.stream()>>>(
          B_c, k_tot, ne, rank, a1e_val, a1e_grad, a1e_lap, plr_val, plr_grad, plr_lap,
          P + lay_.off_lowrank_v, det_scr, piv_scr, signs_k, logdets_k, dlog_k, llog_k);

  const std::size_t s_idx = (this->active_state() < lay_.num_states) ? this->active_state() : 0;
  const double s_scale = (s_idx < cfg_.state_scale.size()) ? cfg_.state_scale[s_idx] : 0.0;
  combine_logsumexp_jet_kernel<T>
      <<<static_cast<unsigned int>((B_c + 255) / 256), 256, 0, ctx.stream()>>>(
          B_c, k_tot, cfg_.determinants, D, signs_k, logdets_k, dlog_k, llog_k,
          s_scale, d_sign_c, d_log_abs_c, d_grad_c, d_lap_c, s_idx);

  // 6. Post-det Jastrows (simple_ee + bounded short-range neural pair Jastrow)
  if (lay_.jas_spec.kind == net::JastrowKind::kSimpleEE) {
    detail::cuda_eval_jastrow_jet_accum_batch<T>(
        ctx, B_c, detail::GpuJastrowParams::from_spec(lay_.jas_spec), P, d_R_c, d_metric_c,
        d_log_abs_c, d_grad_c, d_lap_c);
  }
  if (lay_.nj.enabled) {
    const std::size_t d_u = cfg_.pair_jastrow_ctx_dim;
    const std::size_t d_h = cfg_.pair_jastrow_hidden_dim;
    const std::size_t pair_in = kPairFeatDim + 2 * d_u;
    const double alpha = 1.0 / (cfg_.pair_jastrow_r0 * cfg_.pair_jastrow_r0);

    DeviceJetView<T> u_5p = make_device_arena_jet<T>(ctx.arena(), B_c, 3, ne, d_u);
    cuda_linear_jet<T>(ctx, g_5p, ConstDeviceMatrixView<T>(P + lay_.nj.w_u.off_w, d_g, d_u), nullptr, u_5p);

    DeviceJetView<T> pctx_8p = make_device_arena_jet<T>(ctx.arena(), B_c, 6, npairs, pair_in);
    build_nj_pctx_8p_kernel<T>
        <<<static_cast<unsigned int>((B_c * npairs + 255) / 256), 256, 0, ctx.stream()>>>(
            B_c, ne, d_u, pair_rbf_8p, u_5p, pctx_8p);

    DeviceJetView<T> h_8p = make_device_arena_jet<T>(ctx.arena(), B_c, 6, npairs, d_h);
    cuda_linear_jet<T>(ctx, pctx_8p, ConstDeviceMatrixView<T>(P + lay_.nj.w1.off_w, pair_in, d_h),
                       P + lay_.nj.off_b1, h_8p);
    cuda_tanh_jet<T>(ctx, h_8p, h_8p);

    DeviceJetView<T> z_8p = make_device_arena_jet<T>(ctx.arena(), B_c, 6, npairs, 1);
    cuda_linear_jet<T>(ctx, h_8p, ConstDeviceMatrixView<T>(P + lay_.nj.w2.off_w, d_h, 1), nullptr, z_8p);

    nj_damped_tanh_jet_accum_kernel<T>
        <<<static_cast<unsigned int>((B_c + 255) / 256), 256, 0, ctx.stream()>>>(
            B_c, ne, cfg_.pair_jastrow_scale, alpha, d_R_c, d_metric_c, z_8p,
            d_log_abs_c, d_grad_c, d_lap_c);
  }
}

template <typename T>
void GpuNodusFormer<T>::eval_jet_batch(CudaContext& ctx,
                                       std::size_t B,
                                       const T* d_R,
                                       T* d_sign,
                                       T* d_log_abs,
                                       T* d_grad_r,
                                       T* d_lap_r,
                                       const T* d_metric_chol_LT) const {
  if (B == 0) return;
  const std::size_t ne = sys_.num_electrons();
  const std::size_t D = 3 * ne;
  const std::size_t chunk = this->jet_chunk_size_;
  for (std::size_t b0 = 0; b0 < B; b0 += chunk) {
    const std::size_t B_c = std::min(chunk, B - b0);
    const T* m_c = d_metric_chol_LT ? (d_metric_chol_LT + b0 * ne * 9) : nullptr;
    eval_jet_chunk(ctx, B_c, d_R + b0 * D, d_sign + b0, d_log_abs + b0,
                   d_grad_r + b0 * D, d_lap_r + b0, m_c);
  }
}

// =============================================================================
// Single-Pass Reverse-Mode VJP + KFAC + SPRING (`eval_param_grad_batch_view`)
// =============================================================================

template <typename T>
void GpuNodusFormer<T>::eval_param_grad_chunk(CudaContext& ctx,
                                              std::size_t B_c,
                                              std::size_t B_total,
                                              const T* d_R_c,
                                              const T* d_weights_c,
                                              T* d_grad_params_acc,
                                              bool first_chunk,
                                              DeviceMatrixView<T> d_spring_O_c,
                                              DeviceKfacStats<T>* kfac_stats,
                                              T* d_sign_c,
                                              T* d_log_abs_c) const {
  (void)first_chunk;
  DeviceArenaScope scope(ctx.arena());
  const std::size_t ne = sys_.num_electrons();
  const std::size_t na = sys_.num_atoms();
  const std::size_t npairs = ne * ne;
  const std::size_t d_in = lay_.feat_spec.d1_in + 1;
  const std::size_t d_g = cfg_.embed_dim;
  const std::size_t d_a = lay_.many_body_dim;
  const std::size_t d_qk = cfg_.num_heads * cfg_.qk_dim;
  const std::size_t k_tot = lay_.k_tot;
  const std::size_t rank = cfg_.lowrank_rank;
  const std::size_t n_dense = lay_.dense_steps.size();
  const double inv_sqrt_qk_d = 1.0 / std::sqrt(static_cast<double>(cfg_.qk_dim));
  const T inv_sqrt_qk = static_cast<T>(inv_sqrt_qk_d);
  const T* P = d_params_.data();

  // If KFAC diagonal stats are requested and no caller SPRING buffer was provided,
  // allocate a temporary unit-seed spring_dO buffer so all Diagonal/ScaleShiftDiagonal blocks get exact Fisher!
  const bool need_diag_kfac = (kfac_stats != nullptr);
  const bool has_caller_spring = !d_spring_O_c.empty();
  DeviceMatrixView<T> spring_buf = d_spring_O_c;
  if (!has_caller_spring && need_diag_kfac) {
    spring_buf = make_device_arena_matrix<T>(ctx.arena(), B_c, num_params_);
    FERMINET_CUDA_CHECK(cudaMemsetAsync(spring_buf.data(), 0, spring_buf.size() * sizeof(T), ctx.stream()));
  } else if (has_caller_spring) {
    FERMINET_CUDA_CHECK(cudaMemsetAsync(spring_buf.data(), 0, spring_buf.size() * sizeof(T), ctx.stream()));
  }

  // Note: when caller passes d_weights_c != nullptr AND wants spring_buf (unit-seed) or kfac_stats (unit-seed),
  // we compute unit-seed backward into spring_buf (when needed) or weighted backward directly.
  // For exact unity with GpuPsiformer: if !spring_buf.empty() and d_weights_c != nullptr, run unit-seed
  // backward into spring_buf and contract d_grad_params_acc += d_weights_c^T @ spring_buf!
  const bool use_unit_seed_then_contract = (!spring_buf.empty() && d_weights_c != nullptr);
  const T* eff_weights = use_unit_seed_then_contract ? nullptr : d_weights_c;
  T* eff_grad_acc = use_unit_seed_then_contract ? nullptr : d_grad_params_acc;

  // ---------------- FORWARD WITH ACTIVATION TAPE ----------------
  T* d_ae = (na > 0) ? ctx.arena().alloc<T>(B_c * ne * na * 3) : nullptr;
  T* d_r_ae = (na > 0) ? ctx.arena().alloc<T>(B_c * ne * na) : nullptr;
  T* d_ee = ctx.arena().alloc<T>(B_c * npairs * 3);
  T* d_r_ee = ctx.arena().alloc<T>(B_c * npairs);
  detail::cuda_build_raw_coords_batch<T>(ctx, B_c, ne, na, d_R_c, d_atoms_.data(), d_ae, d_r_ae, d_ee, d_r_ee);

  T* d_ae_f = ctx.arena().alloc<T>(B_c * ne * lay_.feat_spec.d1_in);
  detail::cuda_eval_input_features_primal_batch<T>(
      ctx, B_c, detail::GpuFeatureParams::from_spec(lay_.feat_spec), d_ae, d_r_ae, nullptr, nullptr, d_ae_f, nullptr);
  DeviceMatrixView<T> feat = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, d_in);
  detail::cuda_append_spins_primal_batch<T>(ctx, B_c, ne, lay_.feat_spec.d1_in, d_ae_f, d_spins_.data(), feat.data());

  DeviceMatrixView<T> pair_f = make_device_arena_matrix<T>(ctx.arena(), B_c * npairs, kPairFeatDim);
  build_pair_rbf_primal_kernel<T>
      <<<static_cast<unsigned int>((B_c * npairs + 255) / 256), 256, 0, ctx.stream()>>>(
          B_c, ne, d_ee, d_spins_.data(), pair_f.data());

  DeviceMatrixView<T> g0 = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, d_g);
  blas::gemm<T>(ctx, feat, ConstDeviceMatrixView<T>(P + lay_.embed.off_w, d_in, d_g), g0);

  std::vector<DeviceMatrixView<T>> g_in_t(cfg_.num_layers);
  std::vector<std::vector<DeviceMatrixView<T>>> mlp_x(cfg_.num_layers), mlp_y(cfg_.num_layers);
  std::vector<DeviceMatrixView<T>> g_prenorm(cfg_.num_layers), g_post(cfg_.num_layers);

  DeviceMatrixView<T> q0 = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, d_qk);
  DeviceMatrixView<T> k0 = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, d_qk);
  DeviceMatrixView<T> v0 = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, d_a);
  DeviceMatrixView<T> b0 = make_device_arena_matrix<T>(ctx.arena(), B_c * npairs, cfg_.num_heads);
  T* p0_probs = ctx.arena().alloc<T>(B_c * cfg_.num_heads * npairs);
  DeviceMatrixView<T> a0_prenorm = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, d_a);
  DeviceMatrixView<T> a_cur = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, d_a);

  std::vector<DeviceMatrixView<T>> da_in(n_dense), dq_mat(n_dense), dk_mat(n_dense), dv_mat(n_dense), db_mat(n_dense);
  std::vector<T*> dp_probs(n_dense);
  std::vector<DeviceMatrixView<T>> da_after_attn(n_dense), dm_tanh(n_dense), da_prenorm(n_dense);

  const unsigned int rn_blks = static_cast<unsigned int>((B_c * ne * 32 + 127) / 128);
  const unsigned int attn_blks = static_cast<unsigned int>((B_c * cfg_.num_heads * ne + 255) / 256);

  DeviceMatrixView<T> g_cur = g0;
  std::size_t d_idx = 0;
  for (std::size_t t = 0; t < cfg_.num_layers; ++t) {
    g_in_t[t] = g_cur;
    const std::size_t n_mlp = lay_.mlp[t].size();
    mlp_x[t].resize(n_mlp);
    mlp_y[t].resize(n_mlp);
    DeviceMatrixView<T> z = g_cur;
    for (std::size_t p = 0; p < n_mlp; ++p) {
      mlp_x[t][p] = z;
      const auto& mr = lay_.mlp[t][p];
      DeviceMatrixView<T> zn = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, mr.out_dim);
      blas::gemm<T>(ctx, z, ConstDeviceMatrixView<T>(P + mr.off_w, mr.in_dim, mr.out_dim), zn);
      tanh_bias_nf_kernel<T>
          <<<static_cast<unsigned int>((zn.size() + 255) / 256), 256, 0, ctx.stream()>>>(
              zn.data(), P + mr.off_b, zn.data(), B_c * ne, mr.out_dim);
      mlp_y[t][p] = zn;
      z = zn;
    }
    g_prenorm[t] = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, d_g);
    const T* gs_ptr = (t > 0) ? (P + lay_.g0_scale[t - 1].off) : nullptr;
    add_residual_g0_kernel<T>
        <<<static_cast<unsigned int>((g_cur.size() + 255) / 256), 256, 0, ctx.stream()>>>(
            g_cur.data(), z.data(), g0.data(), gs_ptr, g_prenorm[t].data(), B_c * ne, d_g);
    if (cfg_.use_layer_norm) {
      g_post[t] = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, d_g);
      rmsnorm_primal_warp_kernel<T><<<rn_blks, 128, 0, ctx.stream()>>>(
          g_prenorm[t].data(), P + lay_.norm_g[t].off, g_post[t].data(), B_c * ne, d_g);
    } else {
      g_post[t] = g_prenorm[t];
    }
    g_cur = g_post[t];

    if (t == 0) {
      const auto& a0 = lay_.attn_l0;
      blas::gemm<T>(ctx, g_cur, ConstDeviceMatrixView<T>(P + a0.q_w.off_w, d_g, d_qk), q0, inv_sqrt_qk, T(0));
      blas::gemm<T>(ctx, g_cur, ConstDeviceMatrixView<T>(P + a0.k_w.off_w, d_g, d_qk), k0);
      blas::gemm<T>(ctx, g_cur, ConstDeviceMatrixView<T>(P + a0.v_w.off_w, d_g, d_a), v0);
      blas::gemm<T>(ctx, pair_f, ConstDeviceMatrixView<T>(P + a0.pair_w.off_w, kPairFeatDim, cfg_.num_heads), b0);
      biased_attention_primal_kernel<T><<<attn_blks, 256, 0, ctx.stream()>>>(
          B_c, ne, cfg_.num_heads, cfg_.qk_dim, cfg_.heads_dim,
          q0.data(), k0.data(), v0.data(), b0.data(), a0_prenorm.data(), false, p0_probs);
      if (cfg_.use_layer_norm) {
        rmsnorm_primal_warp_kernel<T><<<rn_blks, 128, 0, ctx.stream()>>>(
            a0_prenorm.data(), P + lay_.norm_a0.off, a_cur.data(), B_c * ne, d_a);
      } else {
        FERMINET_CUDA_CHECK(cudaMemcpyAsync(a_cur.data(), a0_prenorm.data(), a_cur.size() * sizeof(T),
                                            cudaMemcpyDeviceToDevice, ctx.stream()));
      }
    } else if (d_idx < n_dense && lay_.dense_steps[d_idx] == t) {
      da_in[d_idx] = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, d_a);
      FERMINET_CUDA_CHECK(cudaMemcpyAsync(da_in[d_idx].data(), a_cur.data(), a_cur.size() * sizeof(T),
                                          cudaMemcpyDeviceToDevice, ctx.stream()));
      const auto& da = lay_.dense_attn[d_idx];
      dq_mat[d_idx] = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, d_qk);
      dk_mat[d_idx] = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, d_qk);
      dv_mat[d_idx] = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, d_a);
      db_mat[d_idx] = make_device_arena_matrix<T>(ctx.arena(), B_c * npairs, cfg_.num_heads);
      dp_probs[d_idx] = ctx.arena().alloc<T>(B_c * cfg_.num_heads * npairs);

      blas::gemm<T>(ctx, g_cur, ConstDeviceMatrixView<T>(P + da.q_w.off_w, d_g, d_qk), dq_mat[d_idx], inv_sqrt_qk, T(0));
      blas::gemm<T>(ctx, da_in[d_idx], ConstDeviceMatrixView<T>(P + da.q_w_a.off_w, d_a, d_qk), dq_mat[d_idx], inv_sqrt_qk, T(1));
      blas::gemm<T>(ctx, g_cur, ConstDeviceMatrixView<T>(P + da.k_w.off_w, d_g, d_qk), dk_mat[d_idx]);
      blas::gemm<T>(ctx, g_cur, ConstDeviceMatrixView<T>(P + da.v_w.off_w, d_g, d_a), dv_mat[d_idx]);
      blas::gemm<T>(ctx, pair_f, ConstDeviceMatrixView<T>(P + da.pair_w.off_w, kPairFeatDim, cfg_.num_heads), db_mat[d_idx]);

      da_after_attn[d_idx] = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, d_a);
      FERMINET_CUDA_CHECK(cudaMemcpyAsync(da_after_attn[d_idx].data(), da_in[d_idx].data(), a_cur.size() * sizeof(T),
                                          cudaMemcpyDeviceToDevice, ctx.stream()));
      biased_attention_primal_kernel<T><<<attn_blks, 256, 0, ctx.stream()>>>(
          B_c, ne, cfg_.num_heads, cfg_.qk_dim, cfg_.heads_dim,
          dq_mat[d_idx].data(), dk_mat[d_idx].data(), dv_mat[d_idx].data(), db_mat[d_idx].data(),
          da_after_attn[d_idx].data(), true, dp_probs[d_idx]);

      const auto& dm = lay_.dense_mlp[d_idx];
      dm_tanh[d_idx] = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, d_a);
      blas::gemm<T>(ctx, g_cur, ConstDeviceMatrixView<T>(P + dm.w_ga.off_w, d_g, d_a), dm_tanh[d_idx]);
      blas::gemm<T>(ctx, da_after_attn[d_idx], ConstDeviceMatrixView<T>(P + dm.w_aa.off_w, d_a, d_a),
                    dm_tanh[d_idx], T(1), T(1));
      tanh_bias_nf_kernel<T>
          <<<static_cast<unsigned int>((dm_tanh[d_idx].size() + 255) / 256), 256, 0, ctx.stream()>>>(
              dm_tanh[d_idx].data(), P + dm.off_b_a, dm_tanh[d_idx].data(), B_c * ne, d_a);
      da_prenorm[d_idx] = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, d_a);
      add_residual_g0_kernel<T>
          <<<static_cast<unsigned int>((a_cur.size() + 255) / 256), 256, 0, ctx.stream()>>>(
              da_after_attn[d_idx].data(), dm_tanh[d_idx].data(), nullptr, nullptr,
              da_prenorm[d_idx].data(), B_c * ne, d_a);
      if (cfg_.use_layer_norm) {
        rmsnorm_primal_warp_kernel<T><<<rn_blks, 128, 0, ctx.stream()>>>(
            da_prenorm[d_idx].data(), P + lay_.dense_norm_a[d_idx].off, a_cur.data(), B_c * ne, d_a);
      } else {
        FERMINET_CUDA_CHECK(cudaMemcpyAsync(a_cur.data(), da_prenorm[d_idx].data(), a_cur.size() * sizeof(T),
                                            cudaMemcpyDeviceToDevice, ctx.stream()));
      }
      ++d_idx;
    }
  }

  // Orbital heads forward tape
  const std::size_t n_ch = lay_.active_spin_counts.size();
  std::vector<DeviceMatrixView<T>> g_ch_v(n_ch), a_ch_v(n_ch), o1_lin(n_ch), olr_lin(n_ch);
  T* a1e = ctx.arena().alloc<T>(B_c * k_tot * ne * ne);
  T* plr = ctx.arena().alloc<T>(B_c * k_tot * ne * rank);
  for (std::size_t ch = 0; ch < n_ch; ++ch) {
    const std::size_t ns = lay_.active_spin_counts[ch];
    const std::size_t s0 = lay_.active_spin_offsets[ch];
    const std::size_t m1 = k_tot * ne;
    const std::size_t mr = k_tot * rank;

    g_ch_v[ch] = make_device_arena_matrix<T>(ctx.arena(), B_c * ns, d_g);
    gather_spin_rows_kernel<T>
        <<<static_cast<unsigned int>((g_ch_v[ch].size() + 255) / 256), 256, 0, ctx.stream()>>>(
            B_c, ne, ns, s0, d_g, g_cur.data(), g_ch_v[ch].data());
    o1_lin[ch] = make_device_arena_matrix<T>(ctx.arena(), B_c * ns, m1);
    const auto& o1 = lay_.orbital_1e[ch];
    blas::gemm<T>(ctx, g_ch_v[ch], ConstDeviceMatrixView<T>(P + o1.off_w, d_g, m1), o1_lin[ch]);
    DeviceMatrixView<T> env1 = make_device_arena_matrix<T>(ctx.arena(), B_c * ns, m1);
    detail::cuda_eval_envelope_channel_primal_batch<T>(
        ctx, B_c, ne, s0, lay_.env_1e_spec, ch, P, d_kpoints_.data(), d_ae, d_r_ae, env1);
    scatter_orb_env_kernel<T>
        <<<static_cast<unsigned int>((B_c * ns * m1 + 255) / 256), 256, 0, ctx.stream()>>>(
            B_c, ne, ns, s0, k_tot, ne, o1_lin[ch].data(), o1.has_bias ? (P + o1.off_b) : nullptr,
            env1.data(), o1_lin[ch].data(), a1e);

    a_ch_v[ch] = make_device_arena_matrix<T>(ctx.arena(), B_c * ns, d_a);
    gather_spin_rows_kernel<T>
        <<<static_cast<unsigned int>((a_ch_v[ch].size() + 255) / 256), 256, 0, ctx.stream()>>>(
            B_c, ne, ns, s0, d_a, a_cur.data(), a_ch_v[ch].data());
    olr_lin[ch] = make_device_arena_matrix<T>(ctx.arena(), B_c * ns, mr);
    const auto& olr = lay_.orbital_lr[ch];
    blas::gemm<T>(ctx, a_ch_v[ch], ConstDeviceMatrixView<T>(P + olr.off_w, d_a, mr), olr_lin[ch]);
    DeviceMatrixView<T> envr = make_device_arena_matrix<T>(ctx.arena(), B_c * ns, mr);
    detail::cuda_eval_envelope_channel_primal_batch<T>(
        ctx, B_c, ne, s0, lay_.env_lr_spec, ch, P, d_kpoints_.data(), d_ae, d_r_ae, envr);
    scatter_orb_env_kernel<T>
        <<<static_cast<unsigned int>((B_c * ns * mr + 255) / 256), 256, 0, ctx.stream()>>>(
            B_c, ne, ns, s0, k_tot, rank, olr_lin[ch].data(), nullptr, envr.data(), nullptr, plr);
  }

  T* full_A = ctx.arena().alloc<T>(B_c * k_tot * ne * ne);
  assemble_lowrank_A_kernel<T>
      <<<static_cast<unsigned int>((B_c * k_tot * ne * ne + 255) / 256), 256, 0, ctx.stream()>>>(
          B_c, k_tot, ne, rank, a1e, plr, P + lay_.off_lowrank_v, full_A);

  const std::size_t M_mats = B_c * k_tot;
  double* lu_scr = ctx.arena().alloc<double>(M_mats * ne * ne);
  int* piv_scr = ctx.arena().alloc<int>(M_mats * ne);
  double* signs_k = ctx.arena().alloc<double>(M_mats);
  double* logdets_k = ctx.arena().alloc<double>(M_mats);
  double* ainv_k = ctx.arena().alloc<double>(M_mats * ne * ne);
  fp64_slogdet_and_inv_kernel<T>
      <<<static_cast<unsigned int>((M_mats + 127) / 128), 128, 0, ctx.stream()>>>(
          M_mats, ne, full_A, lu_scr, piv_scr, signs_k, logdets_k, ainv_k);

  T* j_simple = nullptr;
  if (lay_.jas_spec.kind == net::JastrowKind::kSimpleEE) {
    j_simple = ctx.arena().alloc<T>(B_c);
    detail::cuda_eval_jastrow_primal_batch<T>(
        ctx, B_c, detail::GpuJastrowParams::from_spec(lay_.jas_spec), P, d_ee, d_r_ee, j_simple);
  }

  DeviceMatrixView<T> nj_u, nj_pctx, nj_h, nj_z;
  T* j_neural = nullptr;
  T* nj_dz = nullptr;
  if (lay_.nj.enabled) {
    const std::size_t d_u = cfg_.pair_jastrow_ctx_dim;
    const std::size_t d_h = cfg_.pair_jastrow_hidden_dim;
    const std::size_t pair_in = kPairFeatDim + 2 * d_u;
    const double alpha = 1.0 / (cfg_.pair_jastrow_r0 * cfg_.pair_jastrow_r0);
    nj_u = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, d_u);
    blas::gemm<T>(ctx, g_cur, ConstDeviceMatrixView<T>(P + lay_.nj.w_u.off_w, d_g, d_u), nj_u);
    nj_pctx = make_device_arena_matrix<T>(ctx.arena(), B_c * npairs, pair_in);
    build_nj_pctx_primal_kernel<T>
        <<<static_cast<unsigned int>((B_c * npairs + 255) / 256), 256, 0, ctx.stream()>>>(
            B_c, ne, d_u, pair_f.data(), nj_u.data(), nj_pctx.data());
    nj_h = make_device_arena_matrix<T>(ctx.arena(), B_c * npairs, d_h);
    blas::gemm<T>(ctx, nj_pctx, ConstDeviceMatrixView<T>(P + lay_.nj.w1.off_w, pair_in, d_h), nj_h);
    tanh_bias_nf_kernel<T>
        <<<static_cast<unsigned int>((nj_h.size() + 255) / 256), 256, 0, ctx.stream()>>>(
            nj_h.data(), P + lay_.nj.off_b1, nj_h.data(), B_c * npairs, d_h);
    nj_z = make_device_arena_matrix<T>(ctx.arena(), B_c * npairs, 1);
    blas::gemm<T>(ctx, nj_h, ConstDeviceMatrixView<T>(P + lay_.nj.w2.off_w, d_h, 1), nj_z);
    j_neural = ctx.arena().alloc<T>(B_c);
    nj_dz = ctx.arena().alloc<T>(B_c * npairs);
    nj_damped_tanh_sum_primal_kernel<T>
        <<<static_cast<unsigned int>((B_c + 255) / 256), 256, 0, ctx.stream()>>>(
            B_c, ne, cfg_.pair_jastrow_scale, alpha, d_ee, nj_z.data(), j_neural, eff_weights, nj_dz);
  }

  T* dA = ctx.arena().alloc<T>(B_c * k_tot * ne * ne);
  const std::size_t s_idx = (this->active_state() < lay_.num_states) ? this->active_state() : 0;
  const double s_scale = (s_idx < cfg_.state_scale.size()) ? cfg_.state_scale[s_idx] : 0.0;
  combine_logsumexp_primal_vjp_kernel<T>
      <<<static_cast<unsigned int>((B_c + 255) / 256), 256, 0, ctx.stream()>>>(
          B_c, k_tot, cfg_.determinants, ne, signs_k, logdets_k, ainv_k,
          j_simple, j_neural, s_scale, eff_weights, d_sign_c, d_log_abs_c, dA, s_idx);

  // ---------------- BACKWARD PASS ----------------
  DeviceMatrixView<T> dg_cur = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, d_g);
  DeviceMatrixView<T> da_cur = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, d_a);
  FERMINET_CUDA_CHECK(cudaMemsetAsync(dg_cur.data(), 0, dg_cur.size() * sizeof(T), ctx.stream()));
  FERMINET_CUDA_CHECK(cudaMemsetAsync(da_cur.data(), 0, da_cur.size() * sizeof(T), ctx.stream()));

  // 1. Post-det Jastrows backward
  if (lay_.jas_spec.kind == net::JastrowKind::kSimpleEE) {
    detail::cuda_eval_jastrow_vjp_batch<T>(
        ctx, B_c, detail::GpuJastrowParams::from_spec(lay_.jas_spec), P, d_ee, d_r_ee,
        eff_weights, eff_grad_acc, spring_buf);
  }
  if (lay_.nj.enabled) {
    const std::size_t d_u = cfg_.pair_jastrow_ctx_dim;
    const std::size_t d_h = cfg_.pair_jastrow_hidden_dim;
    const std::size_t pair_in = kPairFeatDim + 2 * d_u;

    DeviceMatrixView<T> dh = make_device_arena_matrix<T>(ctx.arena(), B_c * npairs, d_h);
    detail::linear_vjp_chunked<T>(
        ctx, B_c, B_total, npairs, nj_h,
        ConstDeviceMatrixView<T>(P + lay_.nj.w2.off_w, d_h, 1),
        ConstDeviceMatrixView<T>(nj_dz, B_c * npairs, 1), dh,
        eff_grad_acc ? DeviceMatrixView<T>(eff_grad_acc + lay_.nj.w2.off_w, d_h, 1) : DeviceMatrixView<T>{},
        nullptr, true, false, kfac_stats, lay_.nj.w2.blk_idx, false, spring_buf, lay_.nj.w2.off_w, 0);
    cuda_tanh_vjp_from_output<T>(ctx, nj_h.data(), dh.data(), dh.data(), dh.size(), false);

    DeviceMatrixView<T> dpctx = make_device_arena_matrix<T>(ctx.arena(), B_c * npairs, pair_in);
    detail::linear_vjp_chunked<T>(
        ctx, B_c, B_total, npairs, nj_pctx,
        ConstDeviceMatrixView<T>(P + lay_.nj.w1.off_w, pair_in, d_h), dh, dpctx,
        eff_grad_acc ? DeviceMatrixView<T>(eff_grad_acc + lay_.nj.w1.off_w, pair_in, d_h) : DeviceMatrixView<T>{},
        eff_grad_acc ? (eff_grad_acc + lay_.nj.off_b1) : nullptr,
        true, false, kfac_stats, lay_.nj.w1.blk_idx, true, spring_buf, lay_.nj.w1.off_w, lay_.nj.off_b1);

    DeviceMatrixView<T> du = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, d_u);
    nj_dpctx_to_du_kernel<T>
        <<<static_cast<unsigned int>((du.size() + 255) / 256), 256, 0, ctx.stream()>>>(
            B_c, ne, d_u, nj_u.data(), dpctx.data(), du.data());
    detail::linear_vjp_chunked<T>(
        ctx, B_c, B_total, ne, g_cur,
        ConstDeviceMatrixView<T>(P + lay_.nj.w_u.off_w, d_g, d_u), du, dg_cur,
        eff_grad_acc ? DeviceMatrixView<T>(eff_grad_acc + lay_.nj.w_u.off_w, d_g, d_u) : DeviceMatrixView<T>{},
        nullptr, true, true, kfac_stats, lay_.nj.w_u.blk_idx, false, spring_buf, lay_.nj.w_u.off_w, 0);
  }

  // 2. Low-rank orbital head backward: dP, dV, envelopes, orbital_1e, orbital_lr
  T* dP = ctx.arena().alloc<T>(B_c * k_tot * ne * rank);
  lowrank_dP_kernel<T>
      <<<static_cast<unsigned int>((B_c * k_tot * ne * rank + 255) / 256), 256, 0, ctx.stream()>>>(
          B_c, k_tot, ne, rank, dA, P + lay_.off_lowrank_v, dP);

  const std::size_t sz_v = k_tot * rank * ne;
  T* dV_b = ctx.arena().alloc<T>(B_c * sz_v);
  lowrank_dV_per_walker_kernel<T>
      <<<static_cast<unsigned int>((B_c * sz_v + 255) / 256), 256, 0, ctx.stream()>>>(
          B_c, k_tot, ne, rank, plr, dA, dV_b, spring_buf, lay_.off_lowrank_v);
  if (eff_grad_acc) {
    reduce_col_sum_accum_kernel<T>
        <<<static_cast<unsigned int>((sz_v + 255) / 256), 256, 0, ctx.stream()>>>(
            B_c, sz_v, dV_b, eff_grad_acc + lay_.off_lowrank_v);
  }

  for (std::size_t ch = 0; ch < n_ch; ++ch) {
    const std::size_t ns = lay_.active_spin_counts[ch];
    const std::size_t s0 = lay_.active_spin_offsets[ch];
    const std::size_t m1 = k_tot * ne;
    const std::size_t mr = k_tot * rank;

    DeviceMatrixView<T> dY1 = make_device_arena_matrix<T>(ctx.arena(), B_c * ns, m1);
    gather_dorb_channel_kernel<T>
        <<<static_cast<unsigned int>((dY1.size() + 255) / 256), 256, 0, ctx.stream()>>>(
            B_c, ne, ns, s0, k_tot, ne, dA, dY1.data());
    DeviceMatrixView<T> dX1 = make_device_arena_matrix<T>(ctx.arena(), B_c * ns, m1);
    detail::cuda_eval_envelope_channel_vjp_batch<T>(
        ctx, B_c, B_total, ne, s0, lay_.env_1e_spec, ch, P, d_kpoints_.data(), d_ae, d_r_ae,
        o1_lin[ch], dY1, dX1, eff_grad_acc, spring_buf, kfac_stats);
    DeviceMatrixView<T> dg_ch = make_device_arena_matrix<T>(ctx.arena(), B_c * ns, d_g);
    const auto& o1 = lay_.orbital_1e[ch];
    detail::linear_vjp_chunked<T>(
        ctx, B_c, B_total, ns, g_ch_v[ch],
        ConstDeviceMatrixView<T>(P + o1.off_w, d_g, m1), dX1, dg_ch,
        eff_grad_acc ? DeviceMatrixView<T>(eff_grad_acc + o1.off_w, d_g, m1) : DeviceMatrixView<T>{},
        (eff_grad_acc && o1.has_bias) ? (eff_grad_acc + o1.off_b) : nullptr,
        true, false, kfac_stats, o1.blk_idx, o1.has_bias, spring_buf, o1.off_w, o1.off_b);
    scatter_add_spin_dx_kernel<T>
        <<<static_cast<unsigned int>((dg_ch.size() + 255) / 256), 256, 0, ctx.stream()>>>(
            B_c, ne, ns, s0, d_g, dg_ch.data(), dg_cur.data());

    DeviceMatrixView<T> dYr = make_device_arena_matrix<T>(ctx.arena(), B_c * ns, mr);
    gather_dorb_channel_kernel<T>
        <<<static_cast<unsigned int>((dYr.size() + 255) / 256), 256, 0, ctx.stream()>>>(
            B_c, ne, ns, s0, k_tot, rank, dP, dYr.data());
    DeviceMatrixView<T> dXr = make_device_arena_matrix<T>(ctx.arena(), B_c * ns, mr);
    detail::cuda_eval_envelope_channel_vjp_batch<T>(
        ctx, B_c, B_total, ne, s0, lay_.env_lr_spec, ch, P, d_kpoints_.data(), d_ae, d_r_ae,
        olr_lin[ch], dYr, dXr, eff_grad_acc, spring_buf, kfac_stats);
    DeviceMatrixView<T> da_ch = make_device_arena_matrix<T>(ctx.arena(), B_c * ns, d_a);
    const auto& olr = lay_.orbital_lr[ch];
    detail::linear_vjp_chunked<T>(
        ctx, B_c, B_total, ns, a_ch_v[ch],
        ConstDeviceMatrixView<T>(P + olr.off_w, d_a, mr), dXr, da_ch,
        eff_grad_acc ? DeviceMatrixView<T>(eff_grad_acc + olr.off_w, d_a, mr) : DeviceMatrixView<T>{},
        nullptr, true, false, kfac_stats, olr.blk_idx, false, spring_buf, olr.off_w, 0);
    scatter_add_spin_dx_kernel<T>
        <<<static_cast<unsigned int>((da_ch.size() + 255) / 256), 256, 0, ctx.stream()>>>(
            B_c, ne, ns, s0, d_a, da_ch.data(), da_cur.data());
  }

  // 3. Backbone backward (ti = num_layers - 1 .. 0)
  DeviceMatrixView<T> dg0_acc = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, d_g);
  FERMINET_CUDA_CHECK(cudaMemsetAsync(dg0_acc.data(), 0, dg0_acc.size() * sizeof(T), ctx.stream()));
  DeviceMatrixView<T> dQ = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, d_qk);
  DeviceMatrixView<T> dK = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, d_qk);
  DeviceMatrixView<T> dV = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, d_a);
  DeviceMatrixView<T> dB = make_device_arena_matrix<T>(ctx.arena(), B_c * npairs, cfg_.num_heads);
  DeviceMatrixView<T> d_tmp_a = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, d_a);
  DeviceMatrixView<T> d_tmp_g = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, d_g);

  std::size_t rev_d = n_dense;
  for (std::size_t ti = cfg_.num_layers; ti-- > 0;) {
    if (rev_d > 0 && lay_.dense_steps[rev_d - 1] == ti) {
      const std::size_t d = --rev_d;
      if (cfg_.use_layer_norm) {
        eval_rmsnorm_vjp_helper<T>(ctx, B_c, ne, d_a, lay_.dense_norm_a[d], P,
                                   da_prenorm[d], da_cur, d_tmp_a, eff_grad_acc, spring_buf);
        FERMINET_CUDA_CHECK(cudaMemcpyAsync(da_cur.data(), d_tmp_a.data(), da_cur.size() * sizeof(T),
                                            cudaMemcpyDeviceToDevice, ctx.stream()));
      }
      cuda_tanh_vjp_from_output<T>(ctx, dm_tanh[d].data(), da_cur.data(), d_tmp_a.data(), d_tmp_a.size(), false);
      const auto& dm = lay_.dense_mlp[d];
      detail::linear_vjp_chunked<T>(
          ctx, B_c, B_total, ne, g_post[ti],
          ConstDeviceMatrixView<T>(P + dm.w_ga.off_w, d_g, d_a), d_tmp_a, dg_cur,
          eff_grad_acc ? DeviceMatrixView<T>(eff_grad_acc + dm.w_ga.off_w, d_g, d_a) : DeviceMatrixView<T>{},
          eff_grad_acc ? (eff_grad_acc + dm.off_b_a) : nullptr,
          true, true, kfac_stats, dm.w_ga.blk_idx, true, spring_buf, dm.w_ga.off_w, dm.off_b_a);
      detail::linear_vjp_chunked<T>(
          ctx, B_c, B_total, ne, da_after_attn[d],
          ConstDeviceMatrixView<T>(P + dm.w_aa.off_w, d_a, d_a), d_tmp_a, da_cur,
          eff_grad_acc ? DeviceMatrixView<T>(eff_grad_acc + dm.w_aa.off_w, d_a, d_a) : DeviceMatrixView<T>{},
          nullptr, true, true, kfac_stats, dm.w_aa.blk_idx, false, spring_buf, dm.w_aa.off_w, 0);

      biased_attn_vjp_dbias_dq_kernel<T><<<attn_blks, 256, 0, ctx.stream()>>>(
          B_c, ne, cfg_.num_heads, cfg_.qk_dim, cfg_.heads_dim,
          dk_mat[d].data(), dv_mat[d].data(), dp_probs[d], da_cur.data(), inv_sqrt_qk_d,
          dB.data(), dQ.data());
      biased_attn_vjp_dk_dv_kernel<T><<<attn_blks, 256, 0, ctx.stream()>>>(
          B_c, ne, cfg_.num_heads, cfg_.qk_dim, cfg_.heads_dim,
          dq_mat[d].data(), dp_probs[d], dB.data(), da_cur.data(), dK.data(), dV.data());

      const auto& da = lay_.dense_attn[d];
      detail::linear_vjp_chunked<T>(
          ctx, B_c, B_total, ne, g_post[ti], ConstDeviceMatrixView<T>(P + da.q_w.off_w, d_g, d_qk), dQ, dg_cur,
          eff_grad_acc ? DeviceMatrixView<T>(eff_grad_acc + da.q_w.off_w, d_g, d_qk) : DeviceMatrixView<T>{},
          nullptr, true, true, kfac_stats, da.q_w.blk_idx, false, spring_buf, da.q_w.off_w, 0);
      detail::linear_vjp_chunked<T>(
          ctx, B_c, B_total, ne, da_in[d], ConstDeviceMatrixView<T>(P + da.q_w_a.off_w, d_a, d_qk), dQ, da_cur,
          eff_grad_acc ? DeviceMatrixView<T>(eff_grad_acc + da.q_w_a.off_w, d_a, d_qk) : DeviceMatrixView<T>{},
          nullptr, true, true, kfac_stats, da.q_w_a.blk_idx, false, spring_buf, da.q_w_a.off_w, 0);
      detail::linear_vjp_chunked<T>(
          ctx, B_c, B_total, ne, g_post[ti], ConstDeviceMatrixView<T>(P + da.k_w.off_w, d_g, d_qk), dK, dg_cur,
          eff_grad_acc ? DeviceMatrixView<T>(eff_grad_acc + da.k_w.off_w, d_g, d_qk) : DeviceMatrixView<T>{},
          nullptr, true, true, kfac_stats, da.k_w.blk_idx, false, spring_buf, da.k_w.off_w, 0);
      detail::linear_vjp_chunked<T>(
          ctx, B_c, B_total, ne, g_post[ti], ConstDeviceMatrixView<T>(P + da.v_w.off_w, d_g, d_a), dV, dg_cur,
          eff_grad_acc ? DeviceMatrixView<T>(eff_grad_acc + da.v_w.off_w, d_g, d_a) : DeviceMatrixView<T>{},
          nullptr, true, true, kfac_stats, da.v_w.blk_idx, false, spring_buf, da.v_w.off_w, 0);
      detail::linear_vjp_chunked<T>(
          ctx, B_c, B_total, npairs, pair_f,
          ConstDeviceMatrixView<T>(P + da.pair_w.off_w, kPairFeatDim, cfg_.num_heads), dB, {},
          eff_grad_acc ? DeviceMatrixView<T>(eff_grad_acc + da.pair_w.off_w, kPairFeatDim, cfg_.num_heads) : DeviceMatrixView<T>{},
          nullptr, true, false, kfac_stats, da.pair_w.blk_idx, false, spring_buf, da.pair_w.off_w, 0);
    } else if (ti == 0) {
      if (cfg_.use_layer_norm) {
        eval_rmsnorm_vjp_helper<T>(ctx, B_c, ne, d_a, lay_.norm_a0, P,
                                   a0_prenorm, da_cur, d_tmp_a, eff_grad_acc, spring_buf);
        FERMINET_CUDA_CHECK(cudaMemcpyAsync(da_cur.data(), d_tmp_a.data(), da_cur.size() * sizeof(T),
                                            cudaMemcpyDeviceToDevice, ctx.stream()));
      }
      biased_attn_vjp_dbias_dq_kernel<T><<<attn_blks, 256, 0, ctx.stream()>>>(
          B_c, ne, cfg_.num_heads, cfg_.qk_dim, cfg_.heads_dim,
          k0.data(), v0.data(), p0_probs, da_cur.data(), inv_sqrt_qk_d, dB.data(), dQ.data());
      biased_attn_vjp_dk_dv_kernel<T><<<attn_blks, 256, 0, ctx.stream()>>>(
          B_c, ne, cfg_.num_heads, cfg_.qk_dim, cfg_.heads_dim,
          q0.data(), p0_probs, dB.data(), da_cur.data(), dK.data(), dV.data());
      const auto& a0 = lay_.attn_l0;
      detail::linear_vjp_chunked<T>(
          ctx, B_c, B_total, ne, g_post[0], ConstDeviceMatrixView<T>(P + a0.q_w.off_w, d_g, d_qk), dQ, dg_cur,
          eff_grad_acc ? DeviceMatrixView<T>(eff_grad_acc + a0.q_w.off_w, d_g, d_qk) : DeviceMatrixView<T>{},
          nullptr, true, true, kfac_stats, a0.q_w.blk_idx, false, spring_buf, a0.q_w.off_w, 0);
      detail::linear_vjp_chunked<T>(
          ctx, B_c, B_total, ne, g_post[0], ConstDeviceMatrixView<T>(P + a0.k_w.off_w, d_g, d_qk), dK, dg_cur,
          eff_grad_acc ? DeviceMatrixView<T>(eff_grad_acc + a0.k_w.off_w, d_g, d_qk) : DeviceMatrixView<T>{},
          nullptr, true, true, kfac_stats, a0.k_w.blk_idx, false, spring_buf, a0.k_w.off_w, 0);
      detail::linear_vjp_chunked<T>(
          ctx, B_c, B_total, ne, g_post[0], ConstDeviceMatrixView<T>(P + a0.v_w.off_w, d_g, d_a), dV, dg_cur,
          eff_grad_acc ? DeviceMatrixView<T>(eff_grad_acc + a0.v_w.off_w, d_g, d_a) : DeviceMatrixView<T>{},
          nullptr, true, true, kfac_stats, a0.v_w.blk_idx, false, spring_buf, a0.v_w.off_w, 0);
      detail::linear_vjp_chunked<T>(
          ctx, B_c, B_total, npairs, pair_f,
          ConstDeviceMatrixView<T>(P + a0.pair_w.off_w, kPairFeatDim, cfg_.num_heads), dB, {},
          eff_grad_acc ? DeviceMatrixView<T>(eff_grad_acc + a0.pair_w.off_w, kPairFeatDim, cfg_.num_heads) : DeviceMatrixView<T>{},
          nullptr, true, false, kfac_stats, a0.pair_w.blk_idx, false, spring_buf, a0.pair_w.off_w, 0);
    }

    if (cfg_.use_layer_norm) {
      eval_rmsnorm_vjp_helper<T>(ctx, B_c, ne, d_g, lay_.norm_g[ti], P,
                                 g_prenorm[ti], dg_cur, d_tmp_g, eff_grad_acc, spring_buf);
      FERMINET_CUDA_CHECK(cudaMemcpyAsync(dg_cur.data(), d_tmp_g.data(), dg_cur.size() * sizeof(T),
                                          cudaMemcpyDeviceToDevice, ctx.stream()));
    }

    if (ti > 0) {
      const auto& gsr = lay_.g0_scale[ti - 1];
      T* dgs_tok = ctx.arena().alloc<T>(B_c * ne * d_g);
      g0_scale_vjp_kernel<T>
          <<<static_cast<unsigned int>((B_c * ne * d_g + 255) / 256), 256, 0, ctx.stream()>>>(
              B_c, ne, d_g, g0.data(), P + gsr.off, dg_cur.data(), dg0_acc.data(), dgs_tok);
      T* dgs_b = ctx.arena().alloc<T>(B_c * d_g);
      reduce_scale_per_walker_kernel<T>
          <<<static_cast<unsigned int>((B_c * d_g + 255) / 256), 256, 0, ctx.stream()>>>(
              B_c, ne, d_g, dgs_tok, dgs_b, spring_buf, gsr.off);
      if (eff_grad_acc) {
        reduce_col_sum_accum_kernel<T>
            <<<static_cast<unsigned int>((d_g + 255) / 256), 256, 0, ctx.stream()>>>(
                B_c, d_g, dgs_b, eff_grad_acc + gsr.off);
      }
    }

    // 1e MLP[ti] backward
    DeviceMatrixView<T> dz = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, d_g);
    FERMINET_CUDA_CHECK(cudaMemcpyAsync(dz.data(), dg_cur.data(), dg_cur.size() * sizeof(T),
                                        cudaMemcpyDeviceToDevice, ctx.stream()));
    for (std::size_t pi = lay_.mlp[ti].size(); pi-- > 0;) {
      const auto& mr = lay_.mlp[ti][pi];
      cuda_tanh_vjp_from_output<T>(ctx, mlp_y[ti][pi].data(), dz.data(), dz.data(), dz.size(), false);
      DeviceMatrixView<T> dz_prev = (pi == 0)
          ? dg_cur
          : make_device_arena_matrix<T>(ctx.arena(), B_c * ne, mr.in_dim);
      detail::linear_vjp_chunked<T>(
          ctx, B_c, B_total, ne, mlp_x[ti][pi],
          ConstDeviceMatrixView<T>(P + mr.off_w, mr.in_dim, mr.out_dim), dz, dz_prev,
          eff_grad_acc ? DeviceMatrixView<T>(eff_grad_acc + mr.off_w, mr.in_dim, mr.out_dim) : DeviceMatrixView<T>{},
          eff_grad_acc ? (eff_grad_acc + mr.off_b) : nullptr,
          true, (pi == 0), kfac_stats, mr.blk_idx, true, spring_buf, mr.off_w, mr.off_b);
      dz = dz_prev;
    }
  }

  blas::axpy<T>(ctx, dg_cur.size(), T(1), dg0_acc.data(), dg_cur.data());
  detail::linear_vjp_chunked<T>(
      ctx, B_c, B_total, ne, feat, ConstDeviceMatrixView<T>(P + lay_.embed.off_w, d_in, d_g), dg_cur, {},
      eff_grad_acc ? DeviceMatrixView<T>(eff_grad_acc + lay_.embed.off_w, d_in, d_g) : DeviceMatrixView<T>{},
      nullptr, true, false, kfac_stats, lay_.embed.blk_idx, false, spring_buf, lay_.embed.off_w, 0);

  if (kfac_stats != nullptr) {
    detail::accumulate_kfac_diagonals_from_spring_O<T>(ctx, B_c, B_total, spring_buf, *kfac_stats);
  }
  if (use_unit_seed_then_contract && d_grad_params_acc != nullptr) {
    // d_grad_params_acc += spring_buf^T @ d_weights_c
    blas::gemv<T>(ctx, blas::Transpose::kTrans, B_c, num_params_, T(1),
                  spring_buf.data(), spring_buf.ld(), d_weights_c, T(1), d_grad_params_acc);
  }
}

template <typename T>
void GpuNodusFormer<T>::eval_param_grad_batch_view(CudaContext& ctx,
                                                   std::size_t B,
                                                   const T* d_R,
                                                   const T* d_walker_weights,
                                                   T* d_grad_params_out,
                                                   DeviceMatrixView<T> d_spring_O_out,
                                                   DeviceKfacStats<T>* kfac_stats,
                                                   T* d_sign_out,
                                                   T* d_log_abs_out) const {
  if (d_grad_params_out != nullptr && num_params_ > 0) {
    FERMINET_CUDA_CHECK(cudaMemsetAsync(d_grad_params_out, 0, num_params_ * sizeof(T), ctx.stream()));
  }
  if (kfac_stats != nullptr) {
    kfac_stats->init(blocks_);
    kfac_stats->zero_async(ctx);
  }
  if (B == 0) return;

  const std::size_t D = 3 * sys_.num_electrons();
  const std::size_t chunk = this->vjp_chunk_size_;
  for (std::size_t b0 = 0; b0 < B; b0 += chunk) {
    const std::size_t B_c = std::min(chunk, B - b0);
    const T* w_c = d_walker_weights ? (d_walker_weights + b0) : nullptr;
    T* s_c = d_sign_out ? (d_sign_out + b0) : nullptr;
    T* l_c = d_log_abs_out ? (d_log_abs_out + b0) : nullptr;
    DeviceMatrixView<T> sp_c =
        d_spring_O_out.empty()
            ? DeviceMatrixView<T>{}
            : DeviceMatrixView<T>(d_spring_O_out.data() + b0 * d_spring_O_out.ld(), B_c,
                                  d_spring_O_out.cols(), d_spring_O_out.ld());
    eval_param_grad_chunk(ctx, B_c, B, d_R + b0 * D, w_c, d_grad_params_out, b0 == 0,
                          sp_c, kfac_stats, s_c, l_c);
  }
}

// =============================================================================
// HF Orbital-MSE Pretraining VJP (`eval_orbitals_mse_grad_batch`)
// =============================================================================

template <typename T>
double GpuNodusFormer<T>::eval_orbitals_mse_grad_chunk(CudaContext& ctx,
                                                       std::size_t B_c,
                                                       std::size_t B_total,
                                                       const T* d_R_c,
                                                       const T* d_target_alpha_c,
                                                       const T* d_target_beta_c,
                                                       T* d_grad_params_acc) const {
  DeviceArenaScope scope(ctx.arena());
  const std::size_t ne = sys_.num_electrons();
  const std::size_t na = sys_.num_atoms();
  const std::size_t npairs = ne * ne;
  const std::size_t d_in = lay_.feat_spec.d1_in + 1;
  const std::size_t d_g = cfg_.embed_dim;
  const std::size_t d_a = lay_.many_body_dim;
  const std::size_t d_qk = cfg_.num_heads * cfg_.qk_dim;
  const std::size_t k_tot = lay_.k_tot;
  const std::size_t rank = cfg_.lowrank_rank;
  const std::size_t n_dense = lay_.dense_steps.size();
  const double inv_sqrt_qk_d = 1.0 / std::sqrt(static_cast<double>(cfg_.qk_dim));
  const T inv_sqrt_qk = static_cast<T>(inv_sqrt_qk_d);
  const T* P = d_params_.data();
  const bool need_grad = (d_grad_params_acc != nullptr);

  T* d_ae = (na > 0) ? ctx.arena().alloc<T>(B_c * ne * na * 3) : nullptr;
  T* d_r_ae = (na > 0) ? ctx.arena().alloc<T>(B_c * ne * na) : nullptr;
  T* d_ee = ctx.arena().alloc<T>(B_c * npairs * 3);
  T* d_r_ee = ctx.arena().alloc<T>(B_c * npairs);
  detail::cuda_build_raw_coords_batch<T>(ctx, B_c, ne, na, d_R_c, d_atoms_.data(), d_ae, d_r_ae, d_ee, d_r_ee);

  T* d_ae_f = ctx.arena().alloc<T>(B_c * ne * lay_.feat_spec.d1_in);
  detail::cuda_eval_input_features_primal_batch<T>(
      ctx, B_c, detail::GpuFeatureParams::from_spec(lay_.feat_spec), d_ae, d_r_ae, nullptr, nullptr, d_ae_f, nullptr);
  DeviceMatrixView<T> feat = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, d_in);
  detail::cuda_append_spins_primal_batch<T>(ctx, B_c, ne, lay_.feat_spec.d1_in, d_ae_f, d_spins_.data(), feat.data());

  DeviceMatrixView<T> pair_f = make_device_arena_matrix<T>(ctx.arena(), B_c * npairs, kPairFeatDim);
  build_pair_rbf_primal_kernel<T>
      <<<static_cast<unsigned int>((B_c * npairs + 255) / 256), 256, 0, ctx.stream()>>>(
          B_c, ne, d_ee, d_spins_.data(), pair_f.data());

  DeviceMatrixView<T> g0 = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, d_g);
  blas::gemm<T>(ctx, feat, ConstDeviceMatrixView<T>(P + lay_.embed.off_w, d_in, d_g), g0);

  std::vector<std::vector<DeviceMatrixView<T>>> mlp_x(cfg_.num_layers), mlp_y(cfg_.num_layers);
  std::vector<DeviceMatrixView<T>> g_prenorm(cfg_.num_layers), g_post(cfg_.num_layers);
  DeviceMatrixView<T> q0 = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, d_qk);
  DeviceMatrixView<T> k0 = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, d_qk);
  DeviceMatrixView<T> v0 = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, d_a);
  DeviceMatrixView<T> b0 = make_device_arena_matrix<T>(ctx.arena(), B_c * npairs, cfg_.num_heads);
  T* p0_probs = ctx.arena().alloc<T>(B_c * cfg_.num_heads * npairs);
  DeviceMatrixView<T> a0_prenorm = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, d_a);
  DeviceMatrixView<T> a_cur = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, d_a);

  std::vector<DeviceMatrixView<T>> da_in(n_dense), dq_mat(n_dense), dk_mat(n_dense), dv_mat(n_dense), db_mat(n_dense);
  std::vector<T*> dp_probs(n_dense);
  std::vector<DeviceMatrixView<T>> da_after_attn(n_dense), dm_tanh(n_dense), da_prenorm(n_dense);

  const unsigned int rn_blks = static_cast<unsigned int>((B_c * ne * 32 + 127) / 128);
  const unsigned int attn_blks = static_cast<unsigned int>((B_c * cfg_.num_heads * ne + 255) / 256);

  DeviceMatrixView<T> g_cur = g0;
  std::size_t d_idx = 0;
  for (std::size_t t = 0; t < cfg_.num_layers; ++t) {
    const std::size_t n_mlp = lay_.mlp[t].size();
    mlp_x[t].resize(n_mlp);
    mlp_y[t].resize(n_mlp);
    DeviceMatrixView<T> z = g_cur;
    for (std::size_t p = 0; p < n_mlp; ++p) {
      mlp_x[t][p] = z;
      const auto& mr = lay_.mlp[t][p];
      DeviceMatrixView<T> zn = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, mr.out_dim);
      blas::gemm<T>(ctx, z, ConstDeviceMatrixView<T>(P + mr.off_w, mr.in_dim, mr.out_dim), zn);
      tanh_bias_nf_kernel<T>
          <<<static_cast<unsigned int>((zn.size() + 255) / 256), 256, 0, ctx.stream()>>>(
              zn.data(), P + mr.off_b, zn.data(), B_c * ne, mr.out_dim);
      mlp_y[t][p] = zn;
      z = zn;
    }
    g_prenorm[t] = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, d_g);
    const T* gs_ptr = (t > 0) ? (P + lay_.g0_scale[t - 1].off) : nullptr;
    add_residual_g0_kernel<T>
        <<<static_cast<unsigned int>((g_cur.size() + 255) / 256), 256, 0, ctx.stream()>>>(
            g_cur.data(), z.data(), g0.data(), gs_ptr, g_prenorm[t].data(), B_c * ne, d_g);
    if (cfg_.use_layer_norm) {
      g_post[t] = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, d_g);
      rmsnorm_primal_warp_kernel<T><<<rn_blks, 128, 0, ctx.stream()>>>(
          g_prenorm[t].data(), P + lay_.norm_g[t].off, g_post[t].data(), B_c * ne, d_g);
    } else {
      g_post[t] = g_prenorm[t];
    }
    g_cur = g_post[t];

    if (t == 0) {
      const auto& a0 = lay_.attn_l0;
      blas::gemm<T>(ctx, g_cur, ConstDeviceMatrixView<T>(P + a0.q_w.off_w, d_g, d_qk), q0, inv_sqrt_qk, T(0));
      blas::gemm<T>(ctx, g_cur, ConstDeviceMatrixView<T>(P + a0.k_w.off_w, d_g, d_qk), k0);
      blas::gemm<T>(ctx, g_cur, ConstDeviceMatrixView<T>(P + a0.v_w.off_w, d_g, d_a), v0);
      blas::gemm<T>(ctx, pair_f, ConstDeviceMatrixView<T>(P + a0.pair_w.off_w, kPairFeatDim, cfg_.num_heads), b0);
      biased_attention_primal_kernel<T><<<attn_blks, 256, 0, ctx.stream()>>>(
          B_c, ne, cfg_.num_heads, cfg_.qk_dim, cfg_.heads_dim,
          q0.data(), k0.data(), v0.data(), b0.data(), a0_prenorm.data(), false, p0_probs);
      if (cfg_.use_layer_norm) {
        rmsnorm_primal_warp_kernel<T><<<rn_blks, 128, 0, ctx.stream()>>>(
            a0_prenorm.data(), P + lay_.norm_a0.off, a_cur.data(), B_c * ne, d_a);
      } else {
        FERMINET_CUDA_CHECK(cudaMemcpyAsync(a_cur.data(), a0_prenorm.data(), a_cur.size() * sizeof(T),
                                            cudaMemcpyDeviceToDevice, ctx.stream()));
      }
    } else if (d_idx < n_dense && lay_.dense_steps[d_idx] == t) {
      da_in[d_idx] = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, d_a);
      FERMINET_CUDA_CHECK(cudaMemcpyAsync(da_in[d_idx].data(), a_cur.data(), a_cur.size() * sizeof(T),
                                          cudaMemcpyDeviceToDevice, ctx.stream()));
      const auto& da = lay_.dense_attn[d_idx];
      dq_mat[d_idx] = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, d_qk);
      dk_mat[d_idx] = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, d_qk);
      dv_mat[d_idx] = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, d_a);
      db_mat[d_idx] = make_device_arena_matrix<T>(ctx.arena(), B_c * npairs, cfg_.num_heads);
      dp_probs[d_idx] = ctx.arena().alloc<T>(B_c * cfg_.num_heads * npairs);

      blas::gemm<T>(ctx, g_cur, ConstDeviceMatrixView<T>(P + da.q_w.off_w, d_g, d_qk), dq_mat[d_idx], inv_sqrt_qk, T(0));
      blas::gemm<T>(ctx, da_in[d_idx], ConstDeviceMatrixView<T>(P + da.q_w_a.off_w, d_a, d_qk), dq_mat[d_idx], inv_sqrt_qk, T(1));
      blas::gemm<T>(ctx, g_cur, ConstDeviceMatrixView<T>(P + da.k_w.off_w, d_g, d_qk), dk_mat[d_idx]);
      blas::gemm<T>(ctx, g_cur, ConstDeviceMatrixView<T>(P + da.v_w.off_w, d_g, d_a), dv_mat[d_idx]);
      blas::gemm<T>(ctx, pair_f, ConstDeviceMatrixView<T>(P + da.pair_w.off_w, kPairFeatDim, cfg_.num_heads), db_mat[d_idx]);

      da_after_attn[d_idx] = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, d_a);
      FERMINET_CUDA_CHECK(cudaMemcpyAsync(da_after_attn[d_idx].data(), da_in[d_idx].data(), a_cur.size() * sizeof(T),
                                          cudaMemcpyDeviceToDevice, ctx.stream()));
      biased_attention_primal_kernel<T><<<attn_blks, 256, 0, ctx.stream()>>>(
          B_c, ne, cfg_.num_heads, cfg_.qk_dim, cfg_.heads_dim,
          dq_mat[d_idx].data(), dk_mat[d_idx].data(), dv_mat[d_idx].data(), db_mat[d_idx].data(),
          da_after_attn[d_idx].data(), true, dp_probs[d_idx]);

      const auto& dm = lay_.dense_mlp[d_idx];
      dm_tanh[d_idx] = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, d_a);
      blas::gemm<T>(ctx, g_cur, ConstDeviceMatrixView<T>(P + dm.w_ga.off_w, d_g, d_a), dm_tanh[d_idx]);
      blas::gemm<T>(ctx, da_after_attn[d_idx], ConstDeviceMatrixView<T>(P + dm.w_aa.off_w, d_a, d_a),
                    dm_tanh[d_idx], T(1), T(1));
      tanh_bias_nf_kernel<T>
          <<<static_cast<unsigned int>((dm_tanh[d_idx].size() + 255) / 256), 256, 0, ctx.stream()>>>(
              dm_tanh[d_idx].data(), P + dm.off_b_a, dm_tanh[d_idx].data(), B_c * ne, d_a);
      da_prenorm[d_idx] = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, d_a);
      add_residual_g0_kernel<T>
          <<<static_cast<unsigned int>((a_cur.size() + 255) / 256), 256, 0, ctx.stream()>>>(
              da_after_attn[d_idx].data(), dm_tanh[d_idx].data(), nullptr, nullptr,
              da_prenorm[d_idx].data(), B_c * ne, d_a);
      if (cfg_.use_layer_norm) {
        rmsnorm_primal_warp_kernel<T><<<rn_blks, 128, 0, ctx.stream()>>>(
            da_prenorm[d_idx].data(), P + lay_.dense_norm_a[d_idx].off, a_cur.data(), B_c * ne, d_a);
      } else {
        FERMINET_CUDA_CHECK(cudaMemcpyAsync(a_cur.data(), da_prenorm[d_idx].data(), a_cur.size() * sizeof(T),
                                            cudaMemcpyDeviceToDevice, ctx.stream()));
      }
      ++d_idx;
    }
  }

  const std::size_t n_ch = lay_.active_spin_counts.size();
  std::vector<DeviceMatrixView<T>> g_ch_v(n_ch), a_ch_v(n_ch), o1_lin(n_ch), olr_lin(n_ch);
  T* a1e = ctx.arena().alloc<T>(B_c * k_tot * ne * ne);
  T* plr = ctx.arena().alloc<T>(B_c * k_tot * ne * rank);
  for (std::size_t ch = 0; ch < n_ch; ++ch) {
    const std::size_t ns = lay_.active_spin_counts[ch];
    const std::size_t s0 = lay_.active_spin_offsets[ch];
    const std::size_t m1 = k_tot * ne;
    const std::size_t mr = k_tot * rank;

    g_ch_v[ch] = make_device_arena_matrix<T>(ctx.arena(), B_c * ns, d_g);
    gather_spin_rows_kernel<T>
        <<<static_cast<unsigned int>((g_ch_v[ch].size() + 255) / 256), 256, 0, ctx.stream()>>>(
            B_c, ne, ns, s0, d_g, g_cur.data(), g_ch_v[ch].data());
    o1_lin[ch] = make_device_arena_matrix<T>(ctx.arena(), B_c * ns, m1);
    const auto& o1 = lay_.orbital_1e[ch];
    blas::gemm<T>(ctx, g_ch_v[ch], ConstDeviceMatrixView<T>(P + o1.off_w, d_g, m1), o1_lin[ch]);
    DeviceMatrixView<T> env1 = make_device_arena_matrix<T>(ctx.arena(), B_c * ns, m1);
    detail::cuda_eval_envelope_channel_primal_batch<T>(
        ctx, B_c, ne, s0, lay_.env_1e_spec, ch, P, d_kpoints_.data(), d_ae, d_r_ae, env1);
    scatter_orb_env_kernel<T>
        <<<static_cast<unsigned int>((B_c * ns * m1 + 255) / 256), 256, 0, ctx.stream()>>>(
            B_c, ne, ns, s0, k_tot, ne, o1_lin[ch].data(), o1.has_bias ? (P + o1.off_b) : nullptr,
            env1.data(), o1_lin[ch].data(), a1e);

    a_ch_v[ch] = make_device_arena_matrix<T>(ctx.arena(), B_c * ns, d_a);
    gather_spin_rows_kernel<T>
        <<<static_cast<unsigned int>((a_ch_v[ch].size() + 255) / 256), 256, 0, ctx.stream()>>>(
            B_c, ne, ns, s0, d_a, a_cur.data(), a_ch_v[ch].data());
    olr_lin[ch] = make_device_arena_matrix<T>(ctx.arena(), B_c * ns, mr);
    const auto& olr = lay_.orbital_lr[ch];
    blas::gemm<T>(ctx, a_ch_v[ch], ConstDeviceMatrixView<T>(P + olr.off_w, d_a, mr), olr_lin[ch]);
    DeviceMatrixView<T> envr = make_device_arena_matrix<T>(ctx.arena(), B_c * ns, mr);
    detail::cuda_eval_envelope_channel_primal_batch<T>(
        ctx, B_c, ne, s0, lay_.env_lr_spec, ch, P, d_kpoints_.data(), d_ae, d_r_ae, envr);
    scatter_orb_env_kernel<T>
        <<<static_cast<unsigned int>((B_c * ns * mr + 255) / 256), 256, 0, ctx.stream()>>>(
            B_c, ne, ns, s0, k_tot, rank, olr_lin[ch].data(), nullptr, envr.data(), nullptr, plr);
  }

  T* full_A = ctx.arena().alloc<T>(B_c * k_tot * ne * ne);
  assemble_lowrank_A_kernel<T>
      <<<static_cast<unsigned int>((B_c * k_tot * ne * ne + 255) / 256), 256, 0, ctx.stream()>>>(
          B_c, k_tot, ne, rank, a1e, plr, P + lay_.off_lowrank_v, full_A);

  const double inv_denom =
      1.0 / static_cast<double>(B_total * lay_.num_states * cfg_.determinants * ne * ne);
  T* cot_A = need_grad ? ctx.arena().alloc<T>(B_c * k_tot * ne * ne) : nullptr;
  double* d_loss_b = ctx.arena().alloc<double>(B_c);
  nf_orb_mse_loss_cot_kernel<T>
      <<<static_cast<unsigned int>((B_c + 255) / 256), 256, 0, ctx.stream()>>>(
          B_c, lay_.num_states, cfg_.determinants, ne, sys_.n_alpha(), sys_.n_beta(),
          inv_denom, full_A, d_target_alpha_c, d_target_beta_c, cot_A, d_loss_b);

  std::vector<double> h_loss(B_c);
  FERMINET_CUDA_CHECK(cudaMemcpyAsync(h_loss.data(), d_loss_b, B_c * sizeof(double),
                                      cudaMemcpyDeviceToHost, ctx.stream()));
  ctx.synchronize();
  double chunk_loss = 0.0;
  for (double v : h_loss) chunk_loss += v;
  if (!need_grad) return chunk_loss;

  // Backward through orbitals & backbone (exact same as VJP, no Jastrows, no KFAC/SPRING)
  DeviceMatrixView<T> dg_cur = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, d_g);
  DeviceMatrixView<T> da_cur = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, d_a);
  FERMINET_CUDA_CHECK(cudaMemsetAsync(dg_cur.data(), 0, dg_cur.size() * sizeof(T), ctx.stream()));
  FERMINET_CUDA_CHECK(cudaMemsetAsync(da_cur.data(), 0, da_cur.size() * sizeof(T), ctx.stream()));

  T* dP = ctx.arena().alloc<T>(B_c * k_tot * ne * rank);
  lowrank_dP_kernel<T>
      <<<static_cast<unsigned int>((B_c * k_tot * ne * rank + 255) / 256), 256, 0, ctx.stream()>>>(
          B_c, k_tot, ne, rank, cot_A, P + lay_.off_lowrank_v, dP);
  const std::size_t sz_v = k_tot * rank * ne;
  T* dV_b = ctx.arena().alloc<T>(B_c * sz_v);
  lowrank_dV_per_walker_kernel<T>
      <<<static_cast<unsigned int>((B_c * sz_v + 255) / 256), 256, 0, ctx.stream()>>>(
          B_c, k_tot, ne, rank, plr, cot_A, dV_b, DeviceMatrixView<T>{}, lay_.off_lowrank_v);
  reduce_col_sum_accum_kernel<T>
      <<<static_cast<unsigned int>((sz_v + 255) / 256), 256, 0, ctx.stream()>>>(
          B_c, sz_v, dV_b, d_grad_params_acc + lay_.off_lowrank_v);

  for (std::size_t ch = 0; ch < n_ch; ++ch) {
    const std::size_t ns = lay_.active_spin_counts[ch];
    const std::size_t s0 = lay_.active_spin_offsets[ch];
    const std::size_t m1 = k_tot * ne;
    const std::size_t mr = k_tot * rank;

    DeviceMatrixView<T> dY1 = make_device_arena_matrix<T>(ctx.arena(), B_c * ns, m1);
    gather_dorb_channel_kernel<T>
        <<<static_cast<unsigned int>((dY1.size() + 255) / 256), 256, 0, ctx.stream()>>>(
            B_c, ne, ns, s0, k_tot, ne, cot_A, dY1.data());
    DeviceMatrixView<T> dX1 = make_device_arena_matrix<T>(ctx.arena(), B_c * ns, m1);
    detail::cuda_eval_envelope_channel_vjp_batch<T>(
        ctx, B_c, B_total, ne, s0, lay_.env_1e_spec, ch, P, d_kpoints_.data(), d_ae, d_r_ae,
        o1_lin[ch], dY1, dX1, d_grad_params_acc, {}, nullptr);
    DeviceMatrixView<T> dg_ch = make_device_arena_matrix<T>(ctx.arena(), B_c * ns, d_g);
    const auto& o1 = lay_.orbital_1e[ch];
    cuda_linear_vjp_batched<T>(
        ctx, g_ch_v[ch], B_c, ns, ConstDeviceMatrixView<T>(P + o1.off_w, d_g, m1), dX1, dg_ch,
        DeviceMatrixView<T>(d_grad_params_acc + o1.off_w, d_g, m1),
        o1.has_bias ? (d_grad_params_acc + o1.off_b) : nullptr, true, false);
    scatter_add_spin_dx_kernel<T>
        <<<static_cast<unsigned int>((dg_ch.size() + 255) / 256), 256, 0, ctx.stream()>>>(
            B_c, ne, ns, s0, d_g, dg_ch.data(), dg_cur.data());

    DeviceMatrixView<T> dYr = make_device_arena_matrix<T>(ctx.arena(), B_c * ns, mr);
    gather_dorb_channel_kernel<T>
        <<<static_cast<unsigned int>((dYr.size() + 255) / 256), 256, 0, ctx.stream()>>>(
            B_c, ne, ns, s0, k_tot, rank, dP, dYr.data());
    DeviceMatrixView<T> dXr = make_device_arena_matrix<T>(ctx.arena(), B_c * ns, mr);
    detail::cuda_eval_envelope_channel_vjp_batch<T>(
        ctx, B_c, B_total, ne, s0, lay_.env_lr_spec, ch, P, d_kpoints_.data(), d_ae, d_r_ae,
        olr_lin[ch], dYr, dXr, d_grad_params_acc, {}, nullptr);
    DeviceMatrixView<T> da_ch = make_device_arena_matrix<T>(ctx.arena(), B_c * ns, d_a);
    const auto& olr = lay_.orbital_lr[ch];
    cuda_linear_vjp_batched<T>(
        ctx, a_ch_v[ch], B_c, ns, ConstDeviceMatrixView<T>(P + olr.off_w, d_a, mr), dXr, da_ch,
        DeviceMatrixView<T>(d_grad_params_acc + olr.off_w, d_a, mr), nullptr, true, false);
    scatter_add_spin_dx_kernel<T>
        <<<static_cast<unsigned int>((da_ch.size() + 255) / 256), 256, 0, ctx.stream()>>>(
            B_c, ne, ns, s0, d_a, da_ch.data(), da_cur.data());
  }

  DeviceMatrixView<T> dg0_acc = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, d_g);
  FERMINET_CUDA_CHECK(cudaMemsetAsync(dg0_acc.data(), 0, dg0_acc.size() * sizeof(T), ctx.stream()));
  DeviceMatrixView<T> dQ = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, d_qk);
  DeviceMatrixView<T> dK = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, d_qk);
  DeviceMatrixView<T> dV = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, d_a);
  DeviceMatrixView<T> dB = make_device_arena_matrix<T>(ctx.arena(), B_c * npairs, cfg_.num_heads);
  DeviceMatrixView<T> d_tmp_a = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, d_a);
  DeviceMatrixView<T> d_tmp_g = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, d_g);

  std::size_t rev_d = n_dense;
  for (std::size_t ti = cfg_.num_layers; ti-- > 0;) {
    if (rev_d > 0 && lay_.dense_steps[rev_d - 1] == ti) {
      const std::size_t d = --rev_d;
      if (cfg_.use_layer_norm) {
        eval_rmsnorm_vjp_helper<T>(ctx, B_c, ne, d_a, lay_.dense_norm_a[d], P,
                                   da_prenorm[d], da_cur, d_tmp_a, d_grad_params_acc, {});
        FERMINET_CUDA_CHECK(cudaMemcpyAsync(da_cur.data(), d_tmp_a.data(), da_cur.size() * sizeof(T),
                                            cudaMemcpyDeviceToDevice, ctx.stream()));
      }
      cuda_tanh_vjp_from_output<T>(ctx, dm_tanh[d].data(), da_cur.data(), d_tmp_a.data(), d_tmp_a.size(), false);
      const auto& dm = lay_.dense_mlp[d];
      cuda_linear_vjp_batched<T>(ctx, g_post[ti], B_c, ne, ConstDeviceMatrixView<T>(P + dm.w_ga.off_w, d_g, d_a),
                                 d_tmp_a, dg_cur, DeviceMatrixView<T>(d_grad_params_acc + dm.w_ga.off_w, d_g, d_a),
                                 d_grad_params_acc + dm.off_b_a, true, true);
      cuda_linear_vjp_batched<T>(ctx, da_after_attn[d], B_c, ne, ConstDeviceMatrixView<T>(P + dm.w_aa.off_w, d_a, d_a),
                                 d_tmp_a, da_cur, DeviceMatrixView<T>(d_grad_params_acc + dm.w_aa.off_w, d_a, d_a),
                                 nullptr, true, true);
      biased_attn_vjp_dbias_dq_kernel<T><<<attn_blks, 256, 0, ctx.stream()>>>(
          B_c, ne, cfg_.num_heads, cfg_.qk_dim, cfg_.heads_dim,
          dk_mat[d].data(), dv_mat[d].data(), dp_probs[d], da_cur.data(), inv_sqrt_qk_d, dB.data(), dQ.data());
      biased_attn_vjp_dk_dv_kernel<T><<<attn_blks, 256, 0, ctx.stream()>>>(
          B_c, ne, cfg_.num_heads, cfg_.qk_dim, cfg_.heads_dim,
          dq_mat[d].data(), dp_probs[d], dB.data(), da_cur.data(), dK.data(), dV.data());
      const auto& da = lay_.dense_attn[d];
      cuda_linear_vjp_batched<T>(ctx, g_post[ti], B_c, ne, ConstDeviceMatrixView<T>(P + da.q_w.off_w, d_g, d_qk),
                                 dQ, dg_cur, DeviceMatrixView<T>(d_grad_params_acc + da.q_w.off_w, d_g, d_qk), nullptr, true, true);
      cuda_linear_vjp_batched<T>(ctx, da_in[d], B_c, ne, ConstDeviceMatrixView<T>(P + da.q_w_a.off_w, d_a, d_qk),
                                 dQ, da_cur, DeviceMatrixView<T>(d_grad_params_acc + da.q_w_a.off_w, d_a, d_qk), nullptr, true, true);
      cuda_linear_vjp_batched<T>(ctx, g_post[ti], B_c, ne, ConstDeviceMatrixView<T>(P + da.k_w.off_w, d_g, d_qk),
                                 dK, dg_cur, DeviceMatrixView<T>(d_grad_params_acc + da.k_w.off_w, d_g, d_qk), nullptr, true, true);
      cuda_linear_vjp_batched<T>(ctx, g_post[ti], B_c, ne, ConstDeviceMatrixView<T>(P + da.v_w.off_w, d_g, d_a),
                                 dV, dg_cur, DeviceMatrixView<T>(d_grad_params_acc + da.v_w.off_w, d_g, d_a), nullptr, true, true);
      cuda_linear_vjp_batched<T>(ctx, pair_f, B_c, npairs, ConstDeviceMatrixView<T>(P + da.pair_w.off_w, kPairFeatDim, cfg_.num_heads),
                                 dB, {}, DeviceMatrixView<T>(d_grad_params_acc + da.pair_w.off_w, kPairFeatDim, cfg_.num_heads), nullptr, true, false);
    } else if (ti == 0) {
      if (cfg_.use_layer_norm) {
        eval_rmsnorm_vjp_helper<T>(ctx, B_c, ne, d_a, lay_.norm_a0, P,
                                   a0_prenorm, da_cur, d_tmp_a, d_grad_params_acc, {});
        FERMINET_CUDA_CHECK(cudaMemcpyAsync(da_cur.data(), d_tmp_a.data(), da_cur.size() * sizeof(T),
                                            cudaMemcpyDeviceToDevice, ctx.stream()));
      }
      biased_attn_vjp_dbias_dq_kernel<T><<<attn_blks, 256, 0, ctx.stream()>>>(
          B_c, ne, cfg_.num_heads, cfg_.qk_dim, cfg_.heads_dim,
          k0.data(), v0.data(), p0_probs, da_cur.data(), inv_sqrt_qk_d, dB.data(), dQ.data());
      biased_attn_vjp_dk_dv_kernel<T><<<attn_blks, 256, 0, ctx.stream()>>>(
          B_c, ne, cfg_.num_heads, cfg_.qk_dim, cfg_.heads_dim,
          q0.data(), p0_probs, dB.data(), da_cur.data(), dK.data(), dV.data());
      const auto& a0 = lay_.attn_l0;
      cuda_linear_vjp_batched<T>(ctx, g_post[0], B_c, ne, ConstDeviceMatrixView<T>(P + a0.q_w.off_w, d_g, d_qk),
                                 dQ, dg_cur, DeviceMatrixView<T>(d_grad_params_acc + a0.q_w.off_w, d_g, d_qk), nullptr, true, true);
      cuda_linear_vjp_batched<T>(ctx, g_post[0], B_c, ne, ConstDeviceMatrixView<T>(P + a0.k_w.off_w, d_g, d_qk),
                                 dK, dg_cur, DeviceMatrixView<T>(d_grad_params_acc + a0.k_w.off_w, d_g, d_qk), nullptr, true, true);
      cuda_linear_vjp_batched<T>(ctx, g_post[0], B_c, ne, ConstDeviceMatrixView<T>(P + a0.v_w.off_w, d_g, d_a),
                                 dV, dg_cur, DeviceMatrixView<T>(d_grad_params_acc + a0.v_w.off_w, d_g, d_a), nullptr, true, true);
      cuda_linear_vjp_batched<T>(ctx, pair_f, B_c, npairs, ConstDeviceMatrixView<T>(P + a0.pair_w.off_w, kPairFeatDim, cfg_.num_heads),
                                 dB, {}, DeviceMatrixView<T>(d_grad_params_acc + a0.pair_w.off_w, kPairFeatDim, cfg_.num_heads), nullptr, true, false);
    }

    if (cfg_.use_layer_norm) {
      eval_rmsnorm_vjp_helper<T>(ctx, B_c, ne, d_g, lay_.norm_g[ti], P,
                                 g_prenorm[ti], dg_cur, d_tmp_g, d_grad_params_acc, {});
      FERMINET_CUDA_CHECK(cudaMemcpyAsync(dg_cur.data(), d_tmp_g.data(), dg_cur.size() * sizeof(T),
                                          cudaMemcpyDeviceToDevice, ctx.stream()));
    }
    if (ti > 0) {
      const auto& gsr = lay_.g0_scale[ti - 1];
      T* dgs_tok = ctx.arena().alloc<T>(B_c * ne * d_g);
      g0_scale_vjp_kernel<T>
          <<<static_cast<unsigned int>((B_c * ne * d_g + 255) / 256), 256, 0, ctx.stream()>>>(
              B_c, ne, d_g, g0.data(), P + gsr.off, dg_cur.data(), dg0_acc.data(), dgs_tok);
      T* dgs_b = ctx.arena().alloc<T>(B_c * d_g);
      reduce_scale_per_walker_kernel<T>
          <<<static_cast<unsigned int>((B_c * d_g + 255) / 256), 256, 0, ctx.stream()>>>(
              B_c, ne, d_g, dgs_tok, dgs_b, DeviceMatrixView<T>{}, gsr.off);
      reduce_col_sum_accum_kernel<T>
          <<<static_cast<unsigned int>((d_g + 255) / 256), 256, 0, ctx.stream()>>>(
              B_c, d_g, dgs_b, d_grad_params_acc + gsr.off);
    }
    DeviceMatrixView<T> dz = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, d_g);
    FERMINET_CUDA_CHECK(cudaMemcpyAsync(dz.data(), dg_cur.data(), dg_cur.size() * sizeof(T),
                                        cudaMemcpyDeviceToDevice, ctx.stream()));
    for (std::size_t pi = lay_.mlp[ti].size(); pi-- > 0;) {
      const auto& mr = lay_.mlp[ti][pi];
      cuda_tanh_vjp_from_output<T>(ctx, mlp_y[ti][pi].data(), dz.data(), dz.data(), dz.size(), false);
      DeviceMatrixView<T> dz_prev = (pi == 0)
          ? dg_cur
          : make_device_arena_matrix<T>(ctx.arena(), B_c * ne, mr.in_dim);
      cuda_linear_vjp_batched<T>(ctx, mlp_x[ti][pi], B_c, ne,
                                 ConstDeviceMatrixView<T>(P + mr.off_w, mr.in_dim, mr.out_dim), dz, dz_prev,
                                 DeviceMatrixView<T>(d_grad_params_acc + mr.off_w, mr.in_dim, mr.out_dim),
                                 d_grad_params_acc + mr.off_b, true, (pi == 0));
      dz = dz_prev;
    }
  }
  blas::axpy<T>(ctx, dg_cur.size(), T(1), dg0_acc.data(), dg_cur.data());
  cuda_linear_vjp_batched<T>(ctx, feat, B_c, ne, ConstDeviceMatrixView<T>(P + lay_.embed.off_w, d_in, d_g),
                             dg_cur, {}, DeviceMatrixView<T>(d_grad_params_acc + lay_.embed.off_w, d_in, d_g),
                             nullptr, true, false);
  return chunk_loss;
}

template <typename T>
double GpuNodusFormer<T>::eval_orbitals_mse_grad_batch(CudaContext& ctx,
                                                       std::size_t B,
                                                       const T* d_R,
                                                       const T* d_target_alpha,
                                                       const T* d_target_beta,
                                                       T* d_grad_params_out) const {
  if (d_grad_params_out != nullptr && num_params_ > 0) {
    FERMINET_CUDA_CHECK(cudaMemsetAsync(d_grad_params_out, 0, num_params_ * sizeof(T), ctx.stream()));
  }
  if (B == 0) return 0.0;
  const std::size_t D = 3 * sys_.num_electrons();
  const std::size_t K_state = lay_.num_states;
  const std::size_t na = sys_.n_alpha();
  const std::size_t nb = sys_.n_beta();
  const std::size_t chunk = this->vjp_chunk_size_;
  double total_loss = 0.0;
  for (std::size_t b0 = 0; b0 < B; b0 += chunk) {
    const std::size_t B_c = std::min(chunk, B - b0);
    const T* ta_c = (d_target_alpha && na > 0) ? (d_target_alpha + b0 * K_state * na * na) : nullptr;
    const T* tb_c = (d_target_beta && nb > 0) ? (d_target_beta + b0 * K_state * nb * nb) : nullptr;
    total_loss += eval_orbitals_mse_grad_chunk(ctx, B_c, B, d_R + b0 * D, ta_c, tb_c, d_grad_params_out);
  }
  return total_loss;
}

template class GpuNodusFormer<float>;
template class GpuNodusFormer<double>;

}  // namespace ferminet::cuda
