#include "ferminet/cuda/opt_second_order.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <type_traits>
#include <vector>

#include "ferminet/cuda/blas.hpp"

extern "C" {
void dgesvd_(const char* jobu,
             const char* jobvt,
             const int* m,
             const int* n,
             double* a,
             const int* lda,
             double* s,
             double* u,
             const int* ldu,
             double* vt,
             const int* ldvt,
             double* work,
             const int* lwork,
             int* info);

void dgeev_(const char* jobvl,
            const char* jobvr,
            const int* n,
            double* a,
            const int* lda,
            double* wr,
            double* wi,
            double* vl,
            const int* ldvl,
            double* vr,
            const int* ldvr,
            double* work,
            const int* lwork,
            int* info);

void dsyevd_(const char* jobz,
             const char* uplo,
             const int* n,
             double* a,
             const int* lda,
             double* w,
             double* work,
             const int* lwork,
             int* iwork,
             const int* liwork,
             int* info);
}

namespace ferminet::cuda::opt {

namespace {

constexpr unsigned int kSoThreads = 256;

__device__ __forceinline__ double so_warp_sum_f64(double v) {
  for (int off = 16; off > 0; off >>= 1) {
    v += __shfl_down_sync(0xffffffffu, v, off);
  }
  return v;
}

__device__ __forceinline__ double so_block_sum_f64(double v, double* smem) {
  const int lane = threadIdx.x & 31;
  const int wid = threadIdx.x >> 5;
  v = so_warp_sum_f64(v);
  if (lane == 0)
    smem[wid] = v;
  __syncthreads();
  const int nwarps = blockDim.x >> 5;
  double out = (threadIdx.x < nwarps) ? smem[threadIdx.x] : 0.0;
  if (wid == 0)
    out = so_warp_sum_f64(out);
  return out;
}

inline unsigned int so_reduce_blocks(std::size_t n) {
  const std::size_t blk = (n + kSoThreads - 1) / kSoThreads;
  return static_cast<unsigned int>(std::min<std::size_t>(std::max<std::size_t>(blk, 1), 1024));
}

template <typename T>
__global__ void so_add_scaled_vec_kernel(const T* base, const T* dir, double alpha, std::size_t n, T* dst) {
  const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) {
    dst[i] = static_cast<T>(static_cast<double>(base[i]) + alpha * static_cast<double>(dir[i]));
  }
}

template <typename T>
__global__ void so_scale_copy_kernel(const T* src, double scale, std::size_t n, T* dst) {
  const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) {
    dst[i] = static_cast<T>(scale * static_cast<double>(src[i]));
  }
}

template <typename T>
__global__ void so_norm_sq_and_finite_partials_kernel(const T* vec, std::size_t n, double* partials, int* bad_flag) {
  __shared__ double smem[8];
  const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
  double acc = 0.0;
  int bad = 0;
  for (std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) {
    const double v = static_cast<double>(vec[i]);
    if (!isfinite(v)) {
      bad = 1;
    } else {
      acc = fma(v, v, acc);
    }
  }
  const double bsum = so_block_sum_f64(acc, smem);
  if (threadIdx.x == 0)
    partials[blockIdx.x] = bsum;
  if (bad != 0)
    atomicExch(bad_flag, 1);
}

__global__ void so_finalize_sum_f64_kernel(const double* partials, std::size_t nb, double* out) {
  __shared__ double smem[8];
  double acc = 0.0;
  for (std::size_t i = threadIdx.x; i < nb; i += blockDim.x) {
    acc += partials[i];
  }
  const double tot = so_block_sum_f64(acc, smem);
  if (threadIdx.x == 0)
    *out = tot;
}

/// FP64-accumulated basis transformation `V_hat[a, p] = sum_j T_orth[j * k_eff + a] * V[j, p]`.
template <typename T>
__global__ void so_transform_basis_kernel(const T* V_in_k_x_p,
                                          const double* T_orth_k_x_keff,
                                          std::size_t k_in,
                                          std::size_t k_eff,
                                          std::size_t P,
                                          T* V_hat_keff_x_p) {
  const std::size_t p = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t a = blockIdx.y;
  if (p >= P || a >= k_eff)
    return;
  double acc = 0.0;
  for (std::size_t j = 0; j < k_in; ++j) {
    acc = fma(T_orth_k_x_keff[j * k_eff + a], static_cast<double>(V_in_k_x_p[j * P + p]), acc);
  }
  V_hat_keff_x_p[a * P + p] = static_cast<T>(acc);
}

/// FP64-accumulated linear combination `delta[p] = sum_{a=0}^{k_eff-1} alpha[a] * V_hat[a, p]`.
template <typename T>
__global__ void so_combine_basis_kernel(const T* V_hat_keff_x_p,
                                        const double* alpha_f64,
                                        std::size_t k_eff,
                                        std::size_t P,
                                        T* delta_out) {
  const std::size_t p = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (p >= P)
    return;
  double acc = 0.0;
  for (std::size_t a = 0; a < k_eff; ++a) {
    acc = fma(alpha_f64[a], static_cast<double>(V_hat_keff_x_p[a * P + p]), acc);
  }
  delta_out[p] = static_cast<T>(acc);
}

template <typename T>
bool compute_vec_norm_and_finite_gpu(CudaContext& ctx, const T* d_vec, std::size_t n, double& norm_out) {
  if (n == 0 || d_vec == nullptr) {
    norm_out = 0.0;
    return false;
  }
  ctx.bind_device();
  DeviceArenaScope scope(ctx.arena());
  const unsigned int nb = so_reduce_blocks(n);
  double* d_part = ctx.arena().alloc<double>(nb);
  double* d_sum = ctx.arena().alloc<double>(1);
  int* d_bad = ctx.arena().alloc_zero<int>(1, ctx.stream());
  so_norm_sq_and_finite_partials_kernel<T><<<nb, kSoThreads, 0, ctx.stream()>>>(d_vec, n, d_part, d_bad);
  FERMINET_CUDA_LAUNCH_CHECK();
  so_finalize_sum_f64_kernel<<<1, kSoThreads, 0, ctx.stream()>>>(d_part, nb, d_sum);
  FERMINET_CUDA_LAUNCH_CHECK();
  double h_sum = 0.0;
  int h_bad = 0;
  FERMINET_CUDA_CHECK(cudaMemcpyAsync(&h_sum, d_sum, sizeof(double), cudaMemcpyDeviceToHost, ctx.stream()));
  FERMINET_CUDA_CHECK(cudaMemcpyAsync(&h_bad, d_bad, sizeof(int), cudaMemcpyDeviceToHost, ctx.stream()));
  ctx.synchronize();
  if (h_bad != 0 || !std::isfinite(h_sum) || h_sum < 0.0) {
    norm_out = 0.0;
    return false;
  }
  norm_out = std::sqrt(h_sum);
  return std::isfinite(norm_out);
}

template <typename T>
std::vector<double> download_vec_f64(CudaContext& ctx, const T* d_src, std::size_t n) {
  std::vector<double> out(n, 0.0);
  if (n == 0 || d_src == nullptr)
    return out;
  ctx.bind_device();
  if constexpr (std::is_same_v<T, double>) {
    FERMINET_CUDA_CHECK(cudaMemcpyAsync(out.data(), d_src, n * sizeof(double), cudaMemcpyDeviceToHost, ctx.stream()));
    ctx.synchronize();
  } else {
    std::vector<T> tmp(n);
    FERMINET_CUDA_CHECK(cudaMemcpyAsync(tmp.data(), d_src, n * sizeof(T), cudaMemcpyDeviceToHost, ctx.stream()));
    ctx.synchronize();
    for (std::size_t i = 0; i < n; ++i)
      out[i] = static_cast<double>(tmp[i]);
  }
  return out;
}

template <typename T>
std::vector<double> download_normalized_weights_f64(CudaContext& ctx, const T* d_walker_weights, std::size_t B) {
  std::vector<double> p(B, (B > 0) ? (1.0 / static_cast<double>(B)) : 0.0);
  if (B == 0 || d_walker_weights == nullptr)
    return p;
  std::vector<double> raw = download_vec_f64<T>(ctx, d_walker_weights, B);
  double s = 0.0;
  for (std::size_t i = 0; i < B; ++i) {
    if (std::isfinite(raw[i]) && raw[i] > 0.0) {
      s += raw[i];
    } else {
      raw[i] = 0.0;
    }
  }
  if (s > 0.0) {
    const double inv_s = 1.0 / s;
    for (std::size_t i = 0; i < B; ++i)
      p[i] = raw[i] * inv_s;
  }
  return p;
}

double compute_median_host(std::vector<double> v) {
  if (v.empty())
    return 0.0;
  const std::size_t n = v.size();
  const std::size_t mid = n / 2;
  std::nth_element(v.begin(), v.begin() + static_cast<std::ptrdiff_t>(mid), v.end());
  const double hi = v[mid];
  if ((n & 1ULL) != 0ULL)
    return hi;
  const double lo = *std::max_element(v.begin(), v.begin() + static_cast<std::ptrdiff_t>(mid));
  return 0.5 * (lo + hi);
}

void apply_mad_clip_host(std::vector<double>& vals, double c_mad) {
  if (vals.empty())
    return;
  std::vector<double> fin;
  fin.reserve(vals.size());
  for (double x : vals) {
    if (std::isfinite(x))
      fin.push_back(x);
  }
  if (fin.empty()) {
    std::fill(vals.begin(), vals.end(), 0.0);
    return;
  }
  const double med = compute_median_host(fin);
  for (double& x : vals) {
    if (!std::isfinite(x))
      x = med;
  }
  if (c_mad <= 0.0)
    return;

  std::vector<double> abs_dev(vals.size());
  for (std::size_t i = 0; i < vals.size(); ++i) {
    abs_dev[i] = std::abs(vals[i] - med);
  }
  const double mad = compute_median_host(std::move(abs_dev));
  const double scale = 1.4826 * mad;
  if (scale <= 1.0e-15)
    return;
  const double lo = med - c_mad * scale;
  const double hi = med + c_mad * scale;
  for (double& x : vals) {
    x = std::clamp(x, lo, hi);
  }
}

}  // namespace

// =============================================================================
// Pure FP64 Host Math Helpers
// =============================================================================

bool compute_correlated_stage1_host(std::size_t B,
                                    const double* log_psi_0,
                                    const double* log_psi_cand,
                                    const double* p_base,
                                    double ess_min,
                                    std::vector<double>& w_out,
                                    double& ess_out) {
  w_out.assign(B, 0.0);
  ess_out = 0.0;
  if (B == 0 || log_psi_0 == nullptr || log_psi_cand == nullptr)
    return false;

  const double inv_b = 1.0 / static_cast<double>(B);
  std::vector<double> log_u(B, -std::numeric_limits<double>::infinity());
  double max_log_u = -std::numeric_limits<double>::infinity();

  for (std::size_t b = 0; b < B; ++b) {
    const double pb = (p_base != nullptr) ? p_base[b] : inv_b;
    if (pb <= 0.0)
      continue;
    if (!std::isfinite(pb) || !std::isfinite(log_psi_0[b]) || !std::isfinite(log_psi_cand[b])) {
      return false;
    }
    const double delta = log_psi_cand[b] - log_psi_0[b];
    if (!std::isfinite(delta))
      return false;
    const double a = std::log(pb) + 2.0 * delta;
    log_u[b] = a;
    if (a > max_log_u)
      max_log_u = a;
  }
  if (!std::isfinite(max_log_u))
    return false;

  double z_sum = 0.0;
  for (std::size_t b = 0; b < B; ++b) {
    if (std::isfinite(log_u[b])) {
      const double u = std::exp(log_u[b] - max_log_u);
      w_out[b] = u;
      z_sum += u;
    }
  }
  if (!std::isfinite(z_sum) || z_sum <= 0.0)
    return false;

  const double inv_z = 1.0 / z_sum;
  double sum_w2 = 0.0;
  for (std::size_t b = 0; b < B; ++b) {
    w_out[b] *= inv_z;
    sum_w2 += w_out[b] * w_out[b];
  }
  if (!std::isfinite(sum_w2) || sum_w2 <= 0.0)
    return false;

  ess_out = 1.0 / (static_cast<double>(B) * sum_w2);
  if (!std::isfinite(ess_out)) {
    ess_out = 0.0;
    return false;
  }
  double ess_base = 1.0;
  if (p_base != nullptr) {
    double sum_p2 = 0.0;
    for (std::size_t b = 0; b < B; ++b) {
      const double pb = p_base[b];
      if (std::isfinite(pb) && pb > 0.0)
        sum_p2 += pb * pb;
    }
    if (sum_p2 > 0.0) {
      ess_base = std::min(1.0, 1.0 / (static_cast<double>(B) * sum_p2));
    }
  }
  // When `p_base` is uniform (`ess_base == 1.0`), `eff_ess_min == ess_min` identically.
  // Under tempered MCMC (`ess_base < 1.0`), gate relative to `ess_base` with an absolute floor.
  const double eff_ess_min = std::max(std::min(0.15, ess_min), ess_min * ess_base);
  return ess_out >= eff_ess_min;
}

bool compute_correlated_stage2_host(std::size_t B,
                                    const double* E_L_0,
                                    const double* E_L_cand,
                                    const double* p_base,
                                    const double* w_cand,
                                    double pred_dE_lin,
                                    double ucb_kappa,
                                    CorrelatedCandidateEval& eval_inout) {
  eval_inout.valid_stage2 = false;
  if (B == 0 || E_L_0 == nullptr || E_L_cand == nullptr || w_cand == nullptr)
    return false;

  const double inv_b = 1.0 / static_cast<double>(B);
  double e_bar = 0.0;
  for (std::size_t b = 0; b < B; ++b) {
    const double pb = (p_base != nullptr) ? p_base[b] : inv_b;
    const double wb = w_cand[b];
    if (!std::isfinite(pb) || pb < 0.0 || !std::isfinite(wb) || wb < 0.0 || (pb > 0.0 && !std::isfinite(E_L_0[b])) ||
        (wb > 0.0 && !std::isfinite(E_L_cand[b]))) {
      return false;
    }
    if (pb > 0.0) {
      e_bar += pb * E_L_0[b];
    }
  }
  if (!std::isfinite(e_bar))
    return false;

  // Exact paired zero-variance correlated energy difference (guarding zero-weight non-finite walkers
  // so IEEE-754 `0.0 * NaN` / `0.0 * Inf` never poisons `dE` or `var_sum`):
  //   dE = sum_b w_b (E_L^(m)_b - E_L_b) + sum_b (w_b - p_b) (E_L_b - E_bar)
  // Note: algebraically identical to `sum_b [ w_b * (E_L^(m)_b - e_bar) - p_b * (E_L_b - e_bar) ]`,
  // which only accesses `E_L_0[b]` when `pb > 0` and `E_L_cand[b]` when `wb > 0` while preserving
  // exact paired cancellation when both `pb > 0` and `wb > 0`.
  double term1 = 0.0;
  double term2 = 0.0;
  double e_cand_direct = 0.0;
  for (std::size_t b = 0; b < B; ++b) {
    const double pb = (p_base != nullptr) ? p_base[b] : inv_b;
    const double wb = w_cand[b];
    if (pb <= 0.0 && wb <= 0.0)
      continue;
    if (pb > 0.0 && wb > 0.0) {
      const double diff_b = E_L_cand[b] - E_L_0[b];
      term1 += wb * diff_b;
      term2 += (wb - pb) * (E_L_0[b] - e_bar);
      e_cand_direct += wb * E_L_cand[b];
    } else if (wb > 0.0) {
      term1 += wb * (E_L_cand[b] - e_bar);
      e_cand_direct += wb * E_L_cand[b];
    } else {
      // pb > 0.0 && wb == 0.0
      term2 += (-pb) * (E_L_0[b] - e_bar);
    }
  }
  const double dE = term1 + term2;
  if (!std::isfinite(dE))
    return false;

  // Exact delta-method paired variance (captures both diff_b and importance-weight fluctuations,
  // strictly zero at Delta_theta = 0 and at exact eigenstates):
  double var_sum = 0.0;
  for (std::size_t b = 0; b < B; ++b) {
    const double pb = (p_base != nullptr) ? p_base[b] : inv_b;
    const double wb = w_cand[b];
    if (pb <= 0.0 && wb <= 0.0)
      continue;
    double z_b = 0.0;
    if (pb > 0.0 && wb > 0.0) {
      const double diff_b = E_L_cand[b] - E_L_0[b];
      z_b = wb * (diff_b - dE) + (wb - pb) * (E_L_0[b] - e_bar);
    } else if (wb > 0.0) {
      z_b = wb * ((E_L_cand[b] - e_bar) - dE);
    } else {
      z_b = (-pb) * (E_L_0[b] - e_bar);
    }
    var_sum += z_b * z_b;
  }
  const double bessel = (B > 1) ? (static_cast<double>(B) / static_cast<double>(B - 1)) : 1.0;
  const double se = std::sqrt(std::max(var_sum * bessel, 0.0));
  if (!std::isfinite(se))
    return false;

  const double pred_drop = -pred_dE_lin;
  double rho = 0.0;
  if (std::isfinite(pred_drop) && pred_drop > 1.0e-18) {
    rho = (-dE) / pred_drop;
  } else {
    rho = (dE < 0.0) ? 1.0 : 0.0;
  }

  eval_inout.valid_stage2 = true;
  eval_inout.delta_E = dE;
  eval_inout.se = se;
  eval_inout.ucb = dE + ucb_kappa * se;
  eval_inout.rho = rho;
  eval_inout.direct_reweighted_dE = e_cand_direct - e_bar;
  return true;
}

TangentOrthonormResult orthonormalize_tangent_basis_svd(std::size_t B,
                                                        std::size_t k,
                                                        const double* Y_b_x_k_rowmajor,
                                                        const double* p_base,
                                                        double svd_tol) {
  TangentOrthonormResult res;
  res.k_in = k;
  if (B == 0 || k == 0 || Y_b_x_k_rowmajor == nullptr)
    return res;

  const double inv_b = 1.0 / static_cast<double>(B);
  std::vector<double> sqrt_p(B, 0.0);
  double p_norm_sq = 0.0;
  for (std::size_t i = 0; i < B; ++i) {
    const double pi = (p_base != nullptr) ? ((std::isfinite(p_base[i]) && p_base[i] > 0.0) ? p_base[i] : 0.0) : inv_b;
    sqrt_p[i] = std::sqrt(pi);
    p_norm_sq += pi;
  }
  if (p_norm_sq <= 0.0)
    return res;
  const double inv_p_norm = 1.0 / std::sqrt(p_norm_sq);
  for (std::size_t i = 0; i < B; ++i)
    sqrt_p[i] *= inv_p_norm;

  // Pack column-major `Y_col` (`B x k`) while enforcing exact orthogonality to `sqrt_p` (centered O_bar):
  std::vector<double> Y_col(B * k, 0.0);
  for (std::size_t c = 0; c < k; ++c) {
    double proj = 0.0;
    for (std::size_t i = 0; i < B; ++i) {
      const double val = Y_b_x_k_rowmajor[i * k + c];
      if (!std::isfinite(val))
        return res;
      proj += sqrt_p[i] * val;
    }
    for (std::size_t i = 0; i < B; ++i) {
      Y_col[c * B + i] = Y_b_x_k_rowmajor[i * k + c] - proj * sqrt_p[i];
    }
  }

  const std::size_t min_bk = std::min(B, k);
  std::vector<double> S(min_bk, 0.0);
  std::vector<double> U_col(B * min_bk, 0.0);
  std::vector<double> VT_col(min_bk * k, 0.0);

  const char job = 'S';
  const int m_i = static_cast<int>(B);
  const int n_i = static_cast<int>(k);
  const int min_i = static_cast<int>(min_bk);
  int lwork = -1;
  int info = 0;
  double work_query = 0.0;
  dgesvd_(&job, &job, &m_i, &n_i, Y_col.data(), &m_i, S.data(), U_col.data(), &m_i, VT_col.data(), &min_i, &work_query,
          &lwork, &info);
  if (info != 0)
    return res;

  lwork = std::max(1, static_cast<int>(std::ceil(work_query)) + 32);
  std::vector<double> work(static_cast<std::size_t>(lwork), 0.0);
  dgesvd_(&job, &job, &m_i, &n_i, Y_col.data(), &m_i, S.data(), U_col.data(), &m_i, VT_col.data(), &min_i, work.data(),
          &lwork, &info);
  if (info != 0)
    return res;

  res.singular_values = S;
  const double s_max = S.empty() ? 0.0 : S[0];
  if (!std::isfinite(s_max) || s_max <= 1.0e-12)
    return res;

  const double thresh = std::max(svd_tol * s_max, 1.0e-12);
  std::size_t k_eff = 0;
  for (std::size_t a = 0; a < min_bk; ++a) {
    if (std::isfinite(S[a]) && S[a] >= thresh) {
      ++k_eff;
    } else {
      break;
    }
  }
  if (k_eff == 0)
    return res;

  res.k_eff = k_eff;
  res.Y_hat.assign(B * k_eff, 0.0);
  res.T_orth.assign(k * k_eff, 0.0);

  // `U_col[a * B + i]` -> `Y_hat[i * k_eff + a]`
  for (std::size_t a = 0; a < k_eff; ++a) {
    // Re-project out any 1e-16 component along `sqrt_p` for exact `S_{a0} = 0`:
    double dot_sp = 0.0;
    for (std::size_t i = 0; i < B; ++i)
      dot_sp += sqrt_p[i] * U_col[a * B + i];
    double norm_sq = 0.0;
    for (std::size_t i = 0; i < B; ++i) {
      const double u = U_col[a * B + i] - dot_sp * sqrt_p[i];
      res.Y_hat[i * k_eff + a] = u;
      norm_sq += u * u;
    }
    const double inv_n = (norm_sq > 0.0) ? (1.0 / std::sqrt(norm_sq)) : 1.0;
    for (std::size_t i = 0; i < B; ++i)
      res.Y_hat[i * k_eff + a] *= inv_n;

    // `VT_col` is `min_bk x k` column-major (`ldvt = min_bk`), so `(V^T)_{a, c} = W_{c, a} = VT_col[c * min_bk + a]`:
    const double inv_sa = inv_n / S[a];
    for (std::size_t c = 0; c < k; ++c) {
      res.T_orth[c * k_eff + a] = VT_col[c * min_bk + a] * inv_sa;
    }
  }

  // Diagnostic check: `max_{a,b} |(Y_hat^T Y_hat)_{ab} - delta_{ab}|` and `max_a |sqrt(p)^T Y_hat_a|`:
  double max_err = 0.0;
  for (std::size_t a = 0; a < k_eff; ++a) {
    double s0 = 0.0;
    for (std::size_t i = 0; i < B; ++i)
      s0 += sqrt_p[i] * res.Y_hat[i * k_eff + a];
    max_err = std::max(max_err, std::abs(s0));
    for (std::size_t b = 0; b < k_eff; ++b) {
      double sab = 0.0;
      for (std::size_t i = 0; i < B; ++i) {
        sab += res.Y_hat[i * k_eff + a] * res.Y_hat[i * k_eff + b];
      }
      const double target = (a == b) ? 1.0 : 0.0;
      max_err = std::max(max_err, std::abs(sab - target));
    }
  }
  res.max_orth_err = max_err;
  return res;
}

std::vector<double> assemble_slm_hamiltonian_host(std::size_t B,
                                                  std::size_t k_eff,
                                                  const double* p_base,
                                                  const double* Y_hat_b_x_keff,
                                                  const double* E_L_0,
                                                  const double* dE_L_dot_keff_x_b,
                                                  double mad_clip) {
  const std::size_t m = k_eff + 1;
  std::vector<double> dH(m * m, 0.0);
  if (B == 0 || k_eff == 0 || Y_hat_b_x_keff == nullptr || E_L_0 == nullptr || dE_L_dot_keff_x_b == nullptr) {
    return dH;
  }

  const double inv_b = 1.0 / static_cast<double>(B);
  std::vector<double> p(B, inv_b);
  std::vector<double> sqrt_p(B, std::sqrt(inv_b));
  if (p_base != nullptr) {
    double s = 0.0;
    for (std::size_t i = 0; i < B; ++i) {
      p[i] = (std::isfinite(p_base[i]) && p_base[i] > 0.0) ? p_base[i] : 0.0;
      s += p[i];
    }
    if (s > 0.0) {
      const double inv_s = 1.0 / s;
      for (std::size_t i = 0; i < B; ++i) {
        p[i] *= inv_s;
        sqrt_p[i] = std::sqrt(p[i]);
      }
    }
  }

  // Robust MAD clipping of `E_L_0` -> exact zero-mean residual `delta_E_i`:
  std::vector<double> e0(E_L_0, E_L_0 + B);
  apply_mad_clip_host(e0, mad_clip);
  double e_mean = 0.0;
  for (std::size_t i = 0; i < B; ++i)
    e_mean += p[i] * e0[i];
  std::vector<double> dE(B, 0.0);
  for (std::size_t i = 0; i < B; ++i)
    dE[i] = e0[i] - e_mean;

  // Robust MAD clipping of each directional local-energy derivative `dE_L_dot[a, :]`:
  std::vector<std::vector<double>> e_dot(k_eff);
  for (std::size_t a = 0; a < k_eff; ++a) {
    e_dot[a].assign(dE_L_dot_keff_x_b + a * B, dE_L_dot_keff_x_b + (a + 1) * B);
    apply_mad_clip_host(e_dot[a], mad_clip);
  }

  // Exact strong-zero-variance shifted Hamiltonian in orthonormalized basis (`Y_hat = sqrt(p) * O_bar_hat`):
  //   dH_{00} = 0
  //   dH_{a0} = sum_i sqrt(p_i) Y_hat_{ia} dE_i
  //   dH_{0b} = sum_i (sqrt(p_i) Y_hat_{ib} dE_i + p_i e_dot_{bi})
  //   dH_{ab} = sum_i (Y_hat_{ia} Y_hat_{ib} dE_i + sqrt(p_i) Y_hat_{ia} e_dot_{bi})
  dH[0] = 0.0;
  for (std::size_t a = 0; a < k_eff; ++a) {
    double ha0 = 0.0;
    double h0a_dot = 0.0;
    for (std::size_t i = 0; i < B; ++i) {
      ha0 += sqrt_p[i] * Y_hat_b_x_keff[i * k_eff + a] * dE[i];
      h0a_dot += p[i] * e_dot[a][i];
    }
    dH[(a + 1) * m + 0] = ha0;
    dH[0 * m + (a + 1)] = ha0 + h0a_dot;
  }

  for (std::size_t a = 0; a < k_eff; ++a) {
    for (std::size_t b = 0; b < k_eff; ++b) {
      double hab = 0.0;
      for (std::size_t i = 0; i < B; ++i) {
        const double ya = Y_hat_b_x_keff[i * k_eff + a];
        const double yb = Y_hat_b_x_keff[i * k_eff + b];
        hab += ya * yb * dE[i] + sqrt_p[i] * ya * e_dot[b][i];
      }
      dH[(a + 1) * m + (b + 1)] = hab;
    }
  }
  return dH;
}

SlmSubspaceSolveOut solve_slm_eigenproblem_host(std::size_t k_eff,
                                                const double* dH0_rowmajor,
                                                double a_diag,
                                                double xi,
                                                double r_max) {
  SlmSubspaceSolveOut out;
  if (k_eff == 0 || dH0_rowmajor == nullptr)
    return out;

  const std::size_t m = k_eff + 1;
  const int mi = static_cast<int>(m);
  constexpr double kMinC0Overlap = 0.25;

  // Build shifted matrix `A = dH0 + a_diag * diag(0, 1, ..., 1)` in column-major layout for LAPACK:
  std::vector<double> A_row(m * m, 0.0);
  for (std::size_t r = 0; r < m; ++r) {
    for (std::size_t c = 0; c < m; ++c) {
      const double v = dH0_rowmajor[r * m + c] + ((r == c && r > 0) ? a_diag : 0.0);
      if (!std::isfinite(v))
        return out;
      A_row[r * m + c] = v;
    }
  }

  std::vector<double> A_col(m * m, 0.0);
  for (std::size_t r = 0; r < m; ++r) {
    for (std::size_t c = 0; c < m; ++c) {
      A_col[c * m + r] = A_row[r * m + c];
    }
  }

  std::vector<double> wr(m, 0.0), wi(m, 0.0);
  std::vector<double> vr(m * m, 0.0);
  const char jobvl = 'N';
  const char jobvr = 'V';
  const int one_i = 1;
  int lwork = -1;
  int info = 0;
  double work_q = 0.0;
  dgeev_(&jobvl, &jobvr, &mi, A_col.data(), &mi, wr.data(), wi.data(), nullptr, &one_i, vr.data(), &mi, &work_q, &lwork,
         &info);

  bool found = false;
  double best_eig = std::numeric_limits<double>::infinity();
  double best_c0 = 0.0;
  std::vector<double> best_vec(m, 0.0);

  if (info == 0) {
    lwork = std::max(4 * mi, static_cast<int>(std::ceil(work_q)) + 32);
    std::vector<double> work(static_cast<std::size_t>(lwork), 0.0);
    dgeev_(&jobvl, &jobvr, &mi, A_col.data(), &mi, wr.data(), wi.data(), nullptr, &one_i, vr.data(), &mi, work.data(),
           &lwork, &info);
    if (info == 0) {
      for (std::size_t j = 0; j < m; ++j) {
        // In LAPACK `dgeev_`, whenever `wi[j] != 0.0`, `(j, j+1)` form a complex-conjugate pair
        // with `vr[:, j] = Re(v)` and `vr[:, j+1] = Im(v)`. Always advance past `j+1` so `Im(v)`
        // is never misinterpreted as an independent real eigenvector!
        const std::size_t j_cur = j;
        if (std::isfinite(wi[j_cur]) && wi[j_cur] != 0.0 && j_cur + 1 < m)
          ++j;
        if (!std::isfinite(wr[j_cur]) || !std::isfinite(wi[j_cur]))
          continue;
        const double im_tol = 1.0e-8 * std::max(1.0, std::abs(wr[j_cur]));
        if (std::abs(wi[j_cur]) > im_tol)
          continue;

        double nrm_sq = 0.0;
        bool fin_vec = true;
        for (std::size_t r = 0; r < m; ++r) {
          const double xr = vr[j_cur * m + r];
          if (!std::isfinite(xr)) {
            fin_vec = false;
            break;
          }
          nrm_sq += xr * xr;
        }
        if (!fin_vec || nrm_sq <= 0.0)
          continue;
        const double inv_n = 1.0 / std::sqrt(nrm_sq);
        const double c0_abs = std::abs(vr[j_cur * m + 0]) * inv_n;
        if (c0_abs < kMinC0Overlap)
          continue;

        const bool better = !found || (wr[j_cur] < best_eig - 1.0e-12) ||
                            (std::abs(wr[j_cur] - best_eig) <= 1.0e-12 && c0_abs > best_c0);
        if (better) {
          found = true;
          best_eig = wr[j_cur];
          best_c0 = c0_abs;
          for (std::size_t r = 0; r < m; ++r)
            best_vec[r] = vr[j_cur * m + r] * inv_n;
        }
      }
    }
  }

  // Symmetrized fallback `0.5 * (dH + dH^T)` via `dsyevd_` (guaranteed real + orthonormal -> max|c0| >= 1/sqrt(m)):
  if (!found) {
    std::vector<double> Asym_col(m * m, 0.0);
    for (std::size_t r = 0; r < m; ++r) {
      for (std::size_t c = 0; c < m; ++c) {
        Asym_col[c * m + r] = 0.5 * (A_row[r * m + c] + A_row[c * m + r]);
      }
    }
    std::vector<double> w_sym(m, 0.0);
    const char jobz = 'V';
    const char uplo = 'U';
    int lw = -1;
    int liw = -1;
    double wq = 0.0;
    int iwq = 0;
    int info_sym = 0;
    dsyevd_(&jobz, &uplo, &mi, Asym_col.data(), &mi, w_sym.data(), &wq, &lw, &iwq, &liw, &info_sym);
    if (info_sym != 0)
      return out;
    lw = std::max(1, static_cast<int>(std::ceil(wq)) + 32);
    liw = std::max(1, iwq + 16);
    std::vector<double> work(static_cast<std::size_t>(lw), 0.0);
    std::vector<int> iwork(static_cast<std::size_t>(liw), 0);
    dsyevd_(&jobz, &uplo, &mi, Asym_col.data(), &mi, w_sym.data(), work.data(), &lw, iwork.data(), &liw, &info_sym);
    if (info_sym != 0)
      return out;

    // First try lowest eigenvalue with `|c0| >= kMinC0Overlap`; if none, pick largest `|c0|`:
    for (int pass = 0; pass < 2 && !found; ++pass) {
      for (std::size_t j = 0; j < m; ++j) {
        if (!std::isfinite(w_sym[j]))
          continue;
        const double c0_abs = std::abs(Asym_col[j * m + 0]);
        if (pass == 0 && c0_abs < kMinC0Overlap)
          continue;
        if (pass == 1 && c0_abs < 1.0e-12)
          continue;

        const bool better = (pass == 0) ? (!found || w_sym[j] < best_eig - 1.0e-12 ||
                                           (std::abs(w_sym[j] - best_eig) <= 1.0e-12 && c0_abs > best_c0))
                                        : (!found || c0_abs > best_c0);
        if (better) {
          found = true;
          best_eig = w_sym[j];
          best_c0 = c0_abs;
          for (std::size_t r = 0; r < m; ++r)
            best_vec[r] = Asym_col[j * m + r];
        }
      }
    }
    out.used_sym_fallback = true;
  }

  if (!found || std::abs(best_vec[0]) < 1.0e-12)
    return out;

  // Compute `alpha = c_{1:k'} / c_0` + Toulouse-Umrigar rescaling + FS radius cap:
  const double inv_c0 = 1.0 / best_vec[0];
  std::vector<double> alpha(k_eff, 0.0);
  double raw_sq = 0.0;
  for (std::size_t a = 0; a < k_eff; ++a) {
    alpha[a] = best_vec[a + 1] * inv_c0;
    if (!std::isfinite(alpha[a]))
      return out;
    raw_sq += alpha[a] * alpha[a];
  }
  const double raw_norm = std::sqrt(raw_sq);
  const double xi_clamped = std::clamp(xi, 0.0, 1.0);
  const double tu_denom = std::max(1.0 - xi_clamped + xi_clamped * std::sqrt(1.0 + raw_sq), 1.0e-30);
  double scale = 1.0 / tu_denom;
  double eff_norm = raw_norm * scale;
  if (r_max > 0.0 && eff_norm > r_max) {
    scale *= (r_max / eff_norm);
    eff_norm = r_max;
  }

  out.alpha_eff.resize(k_eff);
  for (std::size_t a = 0; a < k_eff; ++a) {
    out.alpha_eff[a] = alpha[a] * scale;
    if (!std::isfinite(out.alpha_eff[a]))
      return out;
  }

  out.valid = true;
  out.delta_eig = best_eig;
  out.c0_overlap = best_c0;
  out.raw_alpha_norm = raw_norm;
  out.eff_alpha_norm = eff_norm;
  return out;
}

// =============================================================================
// GPU Two-Stage Correlated-Sampling Evaluator
// =============================================================================

template <typename T>
CorrelatedBatchSummary evaluate_correlated_candidates_gpu(CudaContext& ctx,
                                                          std::size_t B,
                                                          std::size_t P,
                                                          const T* d_params,
                                                          const T* d_log_abs_0,
                                                          const T* d_E_L_0,
                                                          const T* d_walker_weights,
                                                          std::size_t num_candidates,
                                                          const T* const* d_deltas,
                                                          const double* pred_dE_lin,
                                                          const std::uint8_t* valid_mask,
                                                          double ess_min,
                                                          double ucb_kappa,
                                                          const SecondOrderLogPsiMultiFn<T>& log_psi_multi_fn,
                                                          const SecondOrderEnergyMultiFn<T>& energy_multi_fn) {
  CorrelatedBatchSummary summary;
  summary.evals.resize(num_candidates);
  if (B == 0 || P == 0 || num_candidates == 0 || d_params == nullptr || d_log_abs_0 == nullptr || d_E_L_0 == nullptr ||
      !log_psi_multi_fn || !energy_multi_fn) {
    return summary;
  }
  ctx.bind_device();

  const std::vector<double> h_p = download_normalized_weights_f64<T>(ctx, d_walker_weights, B);
  double ess_base = 1.0;
  {
    double sum_p2 = 0.0;
    for (std::size_t b = 0; b < B; ++b) {
      if (std::isfinite(h_p[b]) && h_p[b] > 0.0)
        sum_p2 += h_p[b] * h_p[b];
    }
    if (sum_p2 > 0.0)
      ess_base = std::min(1.0, 1.0 / (static_cast<double>(B) * sum_p2));
  }
  const std::vector<double> h_lp0 = download_vec_f64<T>(ctx, d_log_abs_0, B);

  DeviceArenaScope scope(ctx.arena());
  const unsigned int p_blk = static_cast<unsigned int>((P + kSoThreads - 1) / kSoThreads);

  // Build perturbed candidate parameter buffers for all valid candidates:
  std::vector<std::size_t> stage1_idx;
  std::vector<T*> d_cand_params(num_candidates, nullptr);
  std::vector<T*> d_cand_lp(num_candidates, nullptr);
  std::vector<const T*> lp_p_ptrs;
  std::vector<T*> lp_out_ptrs;

  for (std::size_t m = 0; m < num_candidates; ++m) {
    const bool ok = (valid_mask == nullptr || valid_mask[m] != 0) && (d_deltas[m] != nullptr);
    if (!ok)
      continue;
    d_cand_params[m] = ctx.arena().alloc<T>(P);
    d_cand_lp[m] = ctx.arena().alloc<T>(B);
    so_add_scaled_vec_kernel<T>
        <<<p_blk, kSoThreads, 0, ctx.stream()>>>(d_params, d_deltas[m], 1.0, P, d_cand_params[m]);
    FERMINET_CUDA_LAUNCH_CHECK();
    stage1_idx.push_back(m);
    lp_p_ptrs.push_back(d_cand_params[m]);
    lp_out_ptrs.push_back(d_cand_lp[m]);
  }
  if (stage1_idx.empty())
    return summary;

  // Stage 1: Cheap forward-only `log|Psi|` ESS screen (single save/restore of wavefunction params!):
  log_psi_multi_fn(ctx, stage1_idx.size(), lp_p_ptrs.data(), lp_out_ptrs.data());
  summary.log_psi_evals = stage1_idx.size();

  std::vector<std::vector<double>> cand_weights(num_candidates);
  std::vector<std::size_t> stage2_idx;
  std::vector<const T*> en_p_ptrs;
  std::vector<T*> en_out_ptrs;
  std::vector<T*> d_cand_E(num_candidates, nullptr);

  for (std::size_t m : stage1_idx) {
    const std::vector<double> h_lpm = download_vec_f64<T>(ctx, d_cand_lp[m], B);
    double ess = 0.0;
    const bool survived =
        compute_correlated_stage1_host(B, h_lp0.data(), h_lpm.data(), h_p.data(), ess_min, cand_weights[m], ess);
    summary.evals[m].ess = ess;
    summary.evals[m].ess_rel = std::min(1.0, ess / std::max(ess_base, 1.0e-12));
    summary.evals[m].survived_stage1 = survived;
    if (survived) {
      d_cand_E[m] = ctx.arena().alloc<T>(B);
      stage2_idx.push_back(m);
      en_p_ptrs.push_back(d_cand_params[m]);
      en_out_ptrs.push_back(d_cand_E[m]);
    }
  }

  if (stage2_idx.empty())
    return summary;

  // Stage 2: Paired zero-variance correlated energy difference ONLY on Stage-1 survivors!
  const std::vector<double> h_E0 = download_vec_f64<T>(ctx, d_E_L_0, B);
  energy_multi_fn(ctx, stage2_idx.size(), en_p_ptrs.data(), en_out_ptrs.data());
  summary.energy_evals = stage2_idx.size();

  for (std::size_t m : stage2_idx) {
    const std::vector<double> h_Em = download_vec_f64<T>(ctx, d_cand_E[m], B);
    const double pred = (pred_dE_lin != nullptr) ? pred_dE_lin[m] : 0.0;
    compute_correlated_stage2_host(B, h_E0.data(), h_Em.data(), h_p.data(), cand_weights[m].data(), pred, ucb_kappa,
                                   summary.evals[m]);
  }
  return summary;
}

// =============================================================================
// GpuSecondOrderController<T>
// =============================================================================

template <typename T>
GpuSecondOrderController<T>::GpuSecondOrderController(ferminet::opt::SecondOrderConfig cfg) : cfg_(cfg) {
  state_.slm_a_diag = std::clamp(cfg_.slm_diag_shift, cfg_.slm_shift_min, cfg_.slm_shift_max);
}

template <typename T>
void GpuSecondOrderController<T>::initialize(double base_nc, double base_damping) noexcept {
  const double nc0 = (base_nc > 0.0) ? base_nc : cfg_.cs_nc_min;
  const double lam0 = (base_damping > 0.0) ? base_damping : 1.0e-3;
  state_.nc_dyn = std::clamp(nc0, cfg_.cs_nc_min, cfg_.cs_nc_max);
  state_.lambda_dyn = std::clamp(lam0, cfg_.cs_damping_min, cfg_.cs_damping_max);
  state_.slm_a_diag = std::clamp(cfg_.slm_diag_shift, cfg_.slm_shift_min, cfg_.slm_shift_max);
  state_.initialized = true;
}

template <typename T>
void GpuSecondOrderController<T>::reset_dynamic_state(double base_nc, double base_damping) noexcept {
  initialize(base_nc, base_damping);
}

template <typename T>
bool GpuSecondOrderController<T>::should_run_cs_tr(std::int64_t step) const noexcept {
  if (!cfg_.cs_tr)
    return false;
  if (step < cfg_.cs_warmup_steps)
    return false;
  const int every = std::max(1, cfg_.cs_every);
  return ((step - cfg_.cs_warmup_steps) % every) == 0;
}

template <typename T>
bool GpuSecondOrderController<T>::should_run_slm(std::int64_t step) const noexcept {
  if (!cfg_.slm)
    return false;
  if (step < cfg_.slm_warmup_steps)
    return false;
  const int every = std::max(1, cfg_.slm_every);
  return ((step - cfg_.slm_warmup_steps) % every) == 0;
}

template <typename T>
std::vector<SecondOrderCandidateSpec> GpuSecondOrderController<T>::build_cs_tr_specs(double base_lambda,
                                                                                     double base_nc,
                                                                                     bool force_scale_mode) const {
  const double lam =
      state_.initialized ? state_.lambda_dyn : std::clamp(base_lambda, cfg_.cs_damping_min, cfg_.cs_damping_max);
  const double nc = state_.initialized
                        ? state_.nc_dyn
                        : std::clamp((base_nc > 0.0 ? base_nc : cfg_.cs_nc_min), cfg_.cs_nc_min, cfg_.cs_nc_max);
  const double fac = std::max(cfg_.cs_damping_factor, 1.01);
  const bool use_scale = force_scale_mode || cfg_.cs_use_scale_candidates;

  std::vector<SecondOrderCandidateSpec> specs(3);
  if (use_scale) {
    // 0: aggressive (2x step), 1: current (1x step), 2: conservative (0.5x step)
    specs[0] = SecondOrderCandidateSpec{lam, nc, 2.0, true, true};
    specs[1] = SecondOrderCandidateSpec{lam, nc, 1.0, true, true};
    specs[2] = SecondOrderCandidateSpec{lam, nc, 0.5, true, true};
  } else {
    // 0: aggressive (lam / f), 1: current (lam), 2: conservative (f * lam)
    const double lam_lo = std::clamp(lam / fac, cfg_.cs_damping_min, cfg_.cs_damping_max);
    const double lam_hi = std::clamp(lam * fac, cfg_.cs_damping_min, cfg_.cs_damping_max);
    specs[0] = SecondOrderCandidateSpec{lam_lo, nc, 1.0, true, true};
    specs[1] = SecondOrderCandidateSpec{lam, nc, 1.0, true, true};
    specs[2] = SecondOrderCandidateSpec{lam_hi, nc, 1.0, true, true};
  }
  return specs;
}

template <typename T>
std::vector<SecondOrderCandidateSpec>
GpuSecondOrderController<T>::build_slm_basis_specs(double ref_lambda, double ref_nc, bool include_base_fallback) const {
  const double lam = std::clamp((ref_lambda > 0.0 ? ref_lambda : 1.0e-3), 1.0e-6, 1.0);
  const double nc = (ref_nc > 0.0) ? ref_nc : 1.0e-3;
  const int n_md = (cfg_.slm_dim >= 6) ? 4 : std::min(3, std::max(1, cfg_.slm_dim));

  std::vector<SecondOrderCandidateSpec> specs;
  specs.reserve(static_cast<std::size_t>(n_md) + (include_base_fallback ? 1ULL : 0ULL));

  // Pure multi-damping natural-gradient directions (`include_momentum = false` avoids near-collinearity
  // when `mu ~ 0.99`, since carried velocity `phi_{t-1}` is added explicitly as its own basis column!):
  const double lam_grid[4] = {
      std::clamp(lam / 10.0, 1.0e-6, 1.0),
      lam,
      std::clamp(lam * 10.0, 1.0e-6, 1.0),
      std::clamp(lam / 100.0, 1.0e-6, 1.0),
  };
  for (int i = 0; i < n_md; ++i) {
    specs.push_back(SecondOrderCandidateSpec{lam_grid[i], nc, 1.0, false, false});
  }
  if (include_base_fallback) {
    specs.push_back(SecondOrderCandidateSpec{lam, nc, 1.0, true, true});
  }
  return specs;
}

template <typename T>
CsTrDecision GpuSecondOrderController<T>::evaluate_and_decide_cs_tr(
    CudaContext& ctx,
    std::size_t B,
    std::size_t P,
    const T* d_params,
    const T* d_log_abs_0,
    const T* d_E_L_0,
    const T* d_walker_weights,
    const T* const* d_deltas,
    const std::vector<SecondOrderCandidateOut>& cand_outs,
    const SecondOrderLogPsiMultiFn<T>& log_psi_multi_fn,
    const SecondOrderEnergyMultiFn<T>& energy_multi_fn) {
  CsTrDecision dec;
  const std::size_t M = cand_outs.size();
  if (!state_.initialized && M > 0) {
    const std::size_t mid = M / 2;
    initialize(cand_outs[mid].stats.norm_constraint, cand_outs[mid].stats.damping);
  }
  dec.new_nc = state_.nc_dyn;
  dec.new_lambda = state_.lambda_dyn;
  if (M == 0)
    return dec;

  std::vector<double> pred_dE_lin(M, 0.0);
  std::vector<std::uint8_t> valid_mask(M, 0);
  for (std::size_t m = 0; m < M; ++m) {
    // True first-order energy change is `<grad E, delta> = 2 * <g_1x, delta>` (1x FermiNet convention!).
    pred_dE_lin[m] = 2.0 * cand_outs[m].grad_dot_delta_1x;
    valid_mask[m] = cand_outs[m].valid ? 1 : 0;
  }

  dec.cs = evaluate_correlated_candidates_gpu<T>(ctx, B, P, d_params, d_log_abs_0, d_E_L_0, d_walker_weights, M,
                                                 d_deltas, pred_dE_lin.data(), valid_mask.data(), cfg_.cs_ess_min,
                                                 cfg_.cs_ucb_kappa, log_psi_multi_fn, energy_multi_fn);

  int best_m = -1;
  double best_ucb = std::numeric_limits<double>::infinity();
  for (std::size_t m = 0; m < M; ++m) {
    const auto& ev = dec.cs.evals[m];
    if (!ev.survived_stage1 || !ev.valid_stage2)
      continue;
    if (ev.ucb < best_ucb) {
      best_ucb = ev.ucb;
      best_m = static_cast<int>(m);
    }
  }

  ++state_.cs_steps;
  if (best_m >= 0 && dec.cs.evals[static_cast<std::size_t>(best_m)].delta_E <
                         0.5 * dec.cs.evals[static_cast<std::size_t>(best_m)].se) {
    const auto& win = dec.cs.evals[static_cast<std::size_t>(best_m)];
    dec.accepted = true;
    dec.winner_idx = best_m;
    ++state_.cs_accepts;
    state_.last_cs_dE = win.delta_E;
    state_.last_cs_se = win.se;
    state_.last_cs_ess = win.ess;
    state_.last_cs_rho = win.rho;
    state_.last_cs_winner = best_m;

    // Trust-region adaptation:
    //   - Aggressive candidate (0) won with high linear agreement (rho > 0.75) & high ESS (> 0.85) -> EXPAND
    //   - Conservative candidate (last) won OR low gain ratio (rho < 0.25) -> TIGHTEN
    const int conservative_idx = static_cast<int>(M) - 1;
    const double win_ess_rel = (win.ess_rel > 0.0) ? win.ess_rel : win.ess;
    if (best_m == 0 && win.rho > 0.75 && win_ess_rel > 0.85) {
      state_.nc_dyn = std::min(1.25 * state_.nc_dyn, cfg_.cs_nc_max);
      state_.lambda_dyn = std::max(state_.lambda_dyn / 1.5, cfg_.cs_damping_min);
    } else if ((M >= 2 && best_m == conservative_idx) || win.rho < 0.25) {
      state_.nc_dyn = std::max(0.70 * state_.nc_dyn, cfg_.cs_nc_min);
      state_.lambda_dyn = std::min(2.0 * state_.lambda_dyn, cfg_.cs_damping_max);
    }
  } else {
    // Reject: keep theta unchanged and tighten damping & trust region aggressively!
    dec.accepted = false;
    dec.winner_idx = -1;
    ++state_.cs_rejects;
    if (best_m >= 0) {
      const auto& w = dec.cs.evals[static_cast<std::size_t>(best_m)];
      state_.last_cs_dE = w.delta_E;
      state_.last_cs_se = w.se;
      state_.last_cs_ess = w.ess;
      state_.last_cs_rho = w.rho;
    } else {
      state_.last_cs_dE = 0.0;
      state_.last_cs_se = 0.0;
      state_.last_cs_ess = 0.0;
      state_.last_cs_rho = 0.0;
    }
    state_.last_cs_winner = -1;
    state_.lambda_dyn = std::min(4.0 * state_.lambda_dyn, cfg_.cs_damping_max);
    state_.nc_dyn = std::max(0.5 * state_.nc_dyn, cfg_.cs_nc_min);
  }

  dec.new_nc = state_.nc_dyn;
  dec.new_lambda = state_.lambda_dyn;
  return dec;
}

template <typename T>
SlmStepDecision GpuSecondOrderController<T>::run_slm_step(CudaContext& ctx,
                                                          std::size_t B,
                                                          std::size_t P,
                                                          const T* d_params,
                                                          const T* d_log_abs_0,
                                                          const T* d_E_L_0,
                                                          const T* d_walker_weights,
                                                          const std::vector<const T*>& d_basis_vecs,
                                                          const SecondOrderLogPsiMultiFn<T>& log_psi_multi_fn,
                                                          const SecondOrderEnergyMultiFn<T>& energy_multi_fn,
                                                          const SecondOrderApplyOBarBasisFn<T>& exact_o_bar_basis_fn,
                                                          T* d_slm_delta_out) {
  SlmStepDecision dec;
  dec.new_a_diag = state_.slm_a_diag;
  ++state_.slm_steps;

  if (B < 2 || P == 0 || d_params == nullptr || d_log_abs_0 == nullptr || d_E_L_0 == nullptr || !log_psi_multi_fn ||
      !energy_multi_fn || d_slm_delta_out == nullptr) {
    ++state_.slm_fallbacks;
    return dec;
  }
  ctx.bind_device();

  const std::size_t max_k = static_cast<std::size_t>(std::clamp(cfg_.slm_dim, 1, 8));
  DeviceArenaScope scope(ctx.arena());
  const unsigned int p_blk = static_cast<unsigned int>((P + kSoThreads - 1) / kSoThreads);

  // 1. Collect up to `slm_dim` finite, non-zero candidate basis vectors and Euclidean-normalize each:
  T* d_V = ctx.arena().alloc<T>(max_k * P);
  std::size_t k_in = 0;
  for (const T* d_v : d_basis_vecs) {
    if (k_in >= max_k)
      break;
    if (d_v == nullptr)
      continue;
    double nrm = 0.0;
    if (!compute_vec_norm_and_finite_gpu<T>(ctx, d_v, P, nrm) || nrm <= 1.0e-30)
      continue;
    so_scale_copy_kernel<T><<<p_blk, kSoThreads, 0, ctx.stream()>>>(d_v, 1.0 / nrm, P, d_V + k_in * P);
    FERMINET_CUDA_LAUNCH_CHECK();
    ++k_in;
  }
  dec.k_in = k_in;
  if (k_in == 0) {
    ++state_.slm_fallbacks;
    return dec;
  }

  const std::vector<double> h_p = download_normalized_weights_f64<T>(ctx, d_walker_weights, B);
  const std::vector<double> h_E0 = download_vec_f64<T>(ctx, d_E_L_0, B);

  // 2. Compute centered weighted tangent matrix `Y [B, k_in]`:
  //    - Path A: exact `O_bar * V^T` when `exact_o_bar_basis_fn` is provided (dense SPRING)
  //    - Path B: 2-pt centered FD of `log|Psi|` in ONE batched forward call (EK-SPRING / zero `[B,P]` VRAM!)
  std::vector<double> h_Y(B * k_in, 0.0);
  if (exact_o_bar_basis_fn) {
    DeviceArenaScope y_scope(ctx.arena());
    T* d_Y = ctx.arena().alloc<T>(B * k_in);
    exact_o_bar_basis_fn(ctx, ConstDeviceMatrixView<T>(d_V, k_in, P, P), DeviceMatrixView<T>(d_Y, B, k_in, k_in));
    h_Y = download_vec_f64<T>(ctx, d_Y, B * k_in);
  } else {
    double param_norm = 0.0;
    compute_vec_norm_and_finite_gpu<T>(ctx, d_params, P, param_norm);
    const double rms_theta = std::max(param_norm / std::sqrt(static_cast<double>(P)), 1.0e-2);
    const double rms_v = 1.0 / std::sqrt(static_cast<double>(P));
    double eps_psi = cfg_.slm_log_psi_fd_eps;
    if (eps_psi <= 0.0) {
      if constexpr (std::is_same_v<T, double>) {
        eps_psi = std::clamp(1.0e-5 * rms_theta / rms_v, 1.0e-6, 1.0e-3);
      } else {
        eps_psi = std::clamp(1.0e-3 * rms_theta / rms_v, 5.0e-4, 5.0e-2);
      }
    }

    DeviceArenaScope fd_scope(ctx.arena());
    const std::size_t n_pts = 2 * k_in;
    T* d_p_fd = ctx.arena().alloc<T>(n_pts * P);
    T* d_lp_fd = ctx.arena().alloc<T>(n_pts * B);
    std::vector<const T*> p_ptrs(n_pts);
    std::vector<T*> lp_ptrs(n_pts);
    for (std::size_t a = 0; a < k_in; ++a) {
      T* p_plus = d_p_fd + (2 * a + 0) * P;
      T* p_minus = d_p_fd + (2 * a + 1) * P;
      so_add_scaled_vec_kernel<T><<<p_blk, kSoThreads, 0, ctx.stream()>>>(d_params, d_V + a * P, +eps_psi, P, p_plus);
      FERMINET_CUDA_LAUNCH_CHECK();
      so_add_scaled_vec_kernel<T><<<p_blk, kSoThreads, 0, ctx.stream()>>>(d_params, d_V + a * P, -eps_psi, P, p_minus);
      FERMINET_CUDA_LAUNCH_CHECK();
      p_ptrs[2 * a + 0] = p_plus;
      p_ptrs[2 * a + 1] = p_minus;
      lp_ptrs[2 * a + 0] = d_lp_fd + (2 * a + 0) * B;
      lp_ptrs[2 * a + 1] = d_lp_fd + (2 * a + 1) * B;
    }
    log_psi_multi_fn(ctx, n_pts, p_ptrs.data(), lp_ptrs.data());
    const std::vector<double> h_lp_all = download_vec_f64<T>(ctx, d_lp_fd, n_pts * B);

    const double inv_2eps = 1.0 / (2.0 * eps_psi);
    for (std::size_t a = 0; a < k_in; ++a) {
      const double* lp_p = h_lp_all.data() + (2 * a + 0) * B;
      const double* lp_m = h_lp_all.data() + (2 * a + 1) * B;
      double mean_j = 0.0;
      bool col_ok = true;
      std::vector<double> j_col(B, 0.0);
      for (std::size_t i = 0; i < B; ++i) {
        if (h_p[i] <= 0.0)
          continue;
        const double ji = (lp_p[i] - lp_m[i]) * inv_2eps;
        if (!std::isfinite(ji)) {
          col_ok = false;
          break;
        }
        j_col[i] = ji;
        mean_j += h_p[i] * ji;
      }
      if (!col_ok) {
        for (std::size_t i = 0; i < B; ++i)
          h_Y[i * k_in + a] = 0.0;
      } else {
        for (std::size_t i = 0; i < B; ++i) {
          h_Y[i * k_in + a] = std::sqrt(h_p[i]) * (j_col[i] - mean_j);
        }
      }
    }
  }

  // 3. Orthonormalize `Y = U Sigma W^T` -> exact `S_sub = I_{k'+1}` and unit FS norm basis `V_hat`:
  const TangentOrthonormResult orth =
      orthonormalize_tangent_basis_svd(B, k_in, h_Y.data(), h_p.data(), cfg_.slm_svd_tol);
  dec.k_eff = orth.k_eff;
  dec.max_orth_err = orth.max_orth_err;
  state_.last_slm_eff_dim = static_cast<int>(orth.k_eff);
  if (orth.k_eff == 0) {
    ++state_.slm_fallbacks;
    return dec;
  }

  const std::size_t k_eff = orth.k_eff;
  T* d_V_hat = ctx.arena().alloc<T>(k_eff * P);
  {
    DeviceArenaScope t_scope(ctx.arena());
    double* d_T_orth = ctx.arena().alloc<double>(k_in * k_eff);
    FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_T_orth, orth.T_orth.data(), k_in * k_eff * sizeof(double),
                                        cudaMemcpyHostToDevice, ctx.stream()));
    const dim3 tgrid(p_blk, static_cast<unsigned int>(k_eff));
    so_transform_basis_kernel<T><<<tgrid, kSoThreads, 0, ctx.stream()>>>(d_V, d_T_orth, k_in, k_eff, P, d_V_hat);
    FERMINET_CUDA_LAUNCH_CHECK();
  }

  // 4. Directional local-energy derivatives `dE_L_a(x_i) = (E_L(theta + eps * v_hat_a) - E_L(theta)) / eps`:
  double eps_E = cfg_.slm_fd_eps;
  if (eps_E <= 0.0) {
    eps_E = std::is_same_v<T, double> ? 2.0e-3 : 5.0e-3;
  }

  std::vector<double> h_e_dot(k_eff * B, 0.0);
  {
    DeviceArenaScope ed_scope(ctx.arena());
    T* d_p_ed = ctx.arena().alloc<T>(k_eff * P);
    T* d_E_ed = ctx.arena().alloc<T>(k_eff * B);
    std::vector<const T*> p_ptrs(k_eff);
    std::vector<T*> e_ptrs(k_eff);
    for (std::size_t a = 0; a < k_eff; ++a) {
      T* pa = d_p_ed + a * P;
      so_add_scaled_vec_kernel<T><<<p_blk, kSoThreads, 0, ctx.stream()>>>(d_params, d_V_hat + a * P, eps_E, P, pa);
      FERMINET_CUDA_LAUNCH_CHECK();
      p_ptrs[a] = pa;
      e_ptrs[a] = d_E_ed + a * B;
    }
    energy_multi_fn(ctx, k_eff, p_ptrs.data(), e_ptrs.data());
    const std::vector<double> h_E_ed = download_vec_f64<T>(ctx, d_E_ed, k_eff * B);
    const double inv_eps = 1.0 / eps_E;
    const std::size_t max_bad = std::max<std::size_t>(1, B / 20);
    for (std::size_t a = 0; a < k_eff; ++a) {
      std::size_t n_bad = 0;
      for (std::size_t i = 0; i < B; ++i) {
        const double d = (h_E_ed[a * B + i] - h_E0[i]) * inv_eps;
        if (!std::isfinite(d))
          ++n_bad;
        h_e_dot[a * B + i] = d;
      }
      if (n_bad > max_bad) {
        std::fill(h_e_dot.begin() + static_cast<std::ptrdiff_t>(a * B),
                  h_e_dot.begin() + static_cast<std::ptrdiff_t>((a + 1) * B), 0.0);
      }
    }
  }

  // 5. Assemble exact strong-zero-variance shifted Hamiltonian `dH0 [(k'+1) x (k'+1)]`:
  dec.dH0 = assemble_slm_hamiltonian_host(B, k_eff, h_p.data(), orth.Y_hat.data(), h_E0.data(), h_e_dot.data(),
                                          cfg_.slm_mad_clip);

  // 6. Solve `(k'+1) x (k'+1)` eigenproblem at 3 shifts `{0.1 * a_t, a_t, 10 * a_t}` & form 3 candidates:
  const double a_cur = std::clamp(state_.slm_a_diag, cfg_.slm_shift_min, cfg_.slm_shift_max);
  const double a_shifts[3] = {
      std::clamp(0.1 * a_cur, cfg_.slm_shift_min, cfg_.slm_shift_max),
      a_cur,
      std::clamp(10.0 * a_cur, cfg_.slm_shift_min, cfg_.slm_shift_max),
  };

  SlmSubspaceSolveOut solves[3];
  T* d_cands = ctx.arena().alloc<T>(3 * P);
  const T* d_cand_ptrs[3] = {d_cands + 0 * P, d_cands + 1 * P, d_cands + 2 * P};
  double pred_dE[3] = {0.0, 0.0, 0.0};
  std::uint8_t valid_mask[3] = {0, 0, 0};

  double* d_alpha_buf = ctx.arena().alloc<double>(k_eff);
  const std::size_t m_dim = k_eff + 1;

  for (int s = 0; s < 3; ++s) {
    solves[s] = solve_slm_eigenproblem_host(k_eff, dec.dH0.data(), a_shifts[s], cfg_.slm_xi, cfg_.slm_max_radius);
    if (!solves[s].valid || solves[s].eff_alpha_norm <= 1.0e-15)
      continue;
    FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_alpha_buf, solves[s].alpha_eff.data(), k_eff * sizeof(double),
                                        cudaMemcpyHostToDevice, ctx.stream()));
    so_combine_basis_kernel<T><<<p_blk, kSoThreads, 0, ctx.stream()>>>(d_V_hat, d_alpha_buf, k_eff, P,
                                                                       d_cands + static_cast<std::size_t>(s) * P);
    FERMINET_CUDA_LAUNCH_CHECK();
    double cand_norm = 0.0;
    if (compute_vec_norm_and_finite_gpu<T>(ctx, d_cand_ptrs[s], P, cand_norm) && cand_norm > 1.0e-30) {
      valid_mask[s] = 1;
      // First-order predicted energy change in orthonormal basis: `2 * sum_a dH_{a0} * alpha_a`:
      double g_dot_a = 0.0;
      for (std::size_t a = 0; a < k_eff; ++a) {
        g_dot_a += dec.dH0[(a + 1) * m_dim + 0] * solves[s].alpha_eff[a];
      }
      pred_dE[s] = 2.0 * g_dot_a;
    }
  }

  // 7. Correlated-Sampling Stage 1 + Stage 2 verification on the 3 shift candidates:
  dec.cs = evaluate_correlated_candidates_gpu<T>(ctx, B, P, d_params, d_log_abs_0, d_E_L_0, d_walker_weights, 3,
                                                 d_cand_ptrs, pred_dE, valid_mask, cfg_.slm_ess_min, cfg_.slm_ucb_kappa,
                                                 log_psi_multi_fn, energy_multi_fn);

  int best_s = -1;
  double best_ucb = std::numeric_limits<double>::infinity();
  for (int s = 0; s < 3; ++s) {
    const auto& ev = dec.cs.evals[static_cast<std::size_t>(s)];
    if (!ev.survived_stage1 || !ev.valid_stage2)
      continue;
    if (ev.ucb < best_ucb) {
      best_ucb = ev.ucb;
      best_s = s;
    }
  }

  // Note: `best_s >= 0` already guarantees `ev.survived_stage1 == true`, which applied the
  // base-ESS-scaled threshold under tempered/PT MCMC (`eff_ess_min`). Do not re-gate on raw
  // `cfg_.slm_ess_min`, which would spuriously reject all SLM steps when `ess_base < slm_ess_min`.
  if (best_s >= 0 && dec.cs.evals[static_cast<std::size_t>(best_s)].delta_E <
                         0.5 * dec.cs.evals[static_cast<std::size_t>(best_s)].se) {
    const auto& win = dec.cs.evals[static_cast<std::size_t>(best_s)];
    FERMINET_CUDA_CHECK(
        cudaMemcpyAsync(d_slm_delta_out, d_cand_ptrs[best_s], P * sizeof(T), cudaMemcpyDeviceToDevice, ctx.stream()));
    state_.slm_a_diag = a_shifts[best_s];
    ++state_.slm_accepts;
    state_.last_slm_dE = win.delta_E;
    state_.last_slm_se = win.se;
    state_.last_slm_ess = win.ess;

    dec.accepted = true;
    dec.winner_idx = best_s;
    dec.a_diag_used = a_shifts[best_s];
    dec.new_a_diag = state_.slm_a_diag;
    dec.alpha_norm = solves[best_s].eff_alpha_norm;
    dec.delta_eig = solves[best_s].delta_eig;
    dec.used_sym_fallback = solves[best_s].used_sym_fallback;
  } else {
    state_.slm_a_diag = std::clamp(10.0 * a_cur, cfg_.slm_shift_min, cfg_.slm_shift_max);
    ++state_.slm_fallbacks;
    if (best_s >= 0) {
      const auto& w = dec.cs.evals[static_cast<std::size_t>(best_s)];
      state_.last_slm_dE = w.delta_E;
      state_.last_slm_se = w.se;
      state_.last_slm_ess = w.ess;
    } else {
      state_.last_slm_dE = 0.0;
      state_.last_slm_se = 0.0;
      state_.last_slm_ess = 0.0;
    }
    dec.accepted = false;
    dec.winner_idx = -1;
    dec.new_a_diag = state_.slm_a_diag;
  }

  return dec;
}

// Explicit instantiations (`float` and `double`)
template CorrelatedBatchSummary evaluate_correlated_candidates_gpu<float>(CudaContext&,
                                                                          std::size_t,
                                                                          std::size_t,
                                                                          const float*,
                                                                          const float*,
                                                                          const float*,
                                                                          const float*,
                                                                          std::size_t,
                                                                          const float* const*,
                                                                          const double*,
                                                                          const std::uint8_t*,
                                                                          double,
                                                                          double,
                                                                          const SecondOrderLogPsiMultiFn<float>&,
                                                                          const SecondOrderEnergyMultiFn<float>&);
template CorrelatedBatchSummary evaluate_correlated_candidates_gpu<double>(CudaContext&,
                                                                           std::size_t,
                                                                           std::size_t,
                                                                           const double*,
                                                                           const double*,
                                                                           const double*,
                                                                           const double*,
                                                                           std::size_t,
                                                                           const double* const*,
                                                                           const double*,
                                                                           const std::uint8_t*,
                                                                           double,
                                                                           double,
                                                                           const SecondOrderLogPsiMultiFn<double>&,
                                                                           const SecondOrderEnergyMultiFn<double>&);

template class GpuSecondOrderController<float>;
template class GpuSecondOrderController<double>;

}  // namespace ferminet::cuda::opt
