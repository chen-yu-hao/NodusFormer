#include "ferminet/cuda/relativistic.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <vector>

#include "ferminet/ham/hamiltonian.hpp"

namespace ferminet::cuda {

namespace {

constexpr double kPi = 3.1415926535897932384626433832795;
constexpr double kTwoPi = 6.283185307179586476925286766559;
constexpr double kInvSqrtPi = 0.56418958354775628694807945156077;
constexpr unsigned int kFullWarpMask = 0xffffffffu;

__device__ __forceinline__ double warp_sum_rh(double v) {
  for (int offset = 16; offset > 0; offset >>= 1) {
    v += __shfl_xor_sync(kFullWarpMask, v, offset);
  }
  return v;
}

template <typename SrcT, typename DstT>
__global__ void cast_rh_kernel(const SrcT* src, DstT* dst, std::size_t n) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < n)
    dst[idx] = static_cast<DstT>(src[idx]);
}

// Lightweight stateless Philox / SplitMix64 device PRNG for MCMC & SO(3) rotations:
struct DevRng64 {
  std::uint64_t s;
  __device__ explicit DevRng64(std::uint64_t seed, std::uint64_t stream)
      : s(seed ^ (stream * 0x9E3779B97F4A7C15ULL + 0xBF58476D1CE4E5B9ULL)) {
    next_u64();
  }
  __device__ __forceinline__ std::uint64_t next_u64() {
    std::uint64_t z = (s += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
  }
  __device__ __forceinline__ double next_uniform() {
    return (static_cast<double>(next_u64() >> 11) + 0.5) * (1.0 / 9007199254740992.0);
  }
  __device__ __forceinline__ double next_normal() {
    const double u1 = fmax(next_uniform(), 1.0e-300);
    const double u2 = next_uniform();
    return sqrt(-2.0 * log(u1)) * cos(kTwoPi * u2);
  }
};

__device__ __forceinline__ void sample_so3_quat_dev(DevRng64& rng, double rot[9]) {
  const double u1 = rng.next_uniform();
  const double u2 = rng.next_uniform();
  const double u3 = rng.next_uniform();
  const double s1 = sqrt(1.0 - u1);
  const double s2 = sqrt(u1);
  const double qx = s1 * sin(kTwoPi * u2);
  const double qy = s1 * cos(kTwoPi * u2);
  const double qz = s2 * sin(kTwoPi * u3);
  const double qw = s2 * cos(kTwoPi * u3);

  rot[0] = 1.0 - 2.0 * (qy * qy + qz * qz);
  rot[1] = 2.0 * (qx * qy - qz * qw);
  rot[2] = 2.0 * (qx * qz + qy * qw);
  rot[3] = 2.0 * (qx * qy + qz * qw);
  rot[4] = 1.0 - 2.0 * (qx * qx + qz * qz);
  rot[5] = 2.0 * (qy * qz - qx * qw);
  rot[6] = 2.0 * (qx * qz - qy * qw);
  rot[7] = 2.0 * (qy * qz + qx * qw);
  rot[8] = 1.0 - 2.0 * (qx * qx + qy * qy);
}

// =============================================================================
// Shared Device Complex Math & Per-Matrix FP64 `slogdet` + `A^{-1}` Helpers
// =============================================================================

struct Cplx64 {
  double re = 0.0;
  double im = 0.0;
};

__device__ __forceinline__ Cplx64 c_make(double r, double i = 0.0) {
  return Cplx64{r, i};
}
__device__ __forceinline__ Cplx64 c_add(Cplx64 a, Cplx64 b) {
  return {a.re + b.re, a.im + b.im};
}
__device__ __forceinline__ Cplx64 c_sub(Cplx64 a, Cplx64 b) {
  return {a.re - b.re, a.im - b.im};
}
__device__ __forceinline__ Cplx64 c_conj(Cplx64 a) {
  return {a.re, -a.im};
}
__device__ __forceinline__ Cplx64 c_scale(double s, Cplx64 a) {
  return {s * a.re, s * a.im};
}
__device__ __forceinline__ Cplx64 c_mul(Cplx64 a, Cplx64 b) {
  return {a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re};
}
__device__ __forceinline__ double c_norm(Cplx64 a) {
  return a.re * a.re + a.im * a.im;
}
__device__ __forceinline__ double c_abs(Cplx64 a) {
  return hypot(a.re, a.im);
}
__device__ __forceinline__ Cplx64 c_div(Cplx64 a, Cplx64 b) {
  const double m2 = fmax(c_norm(b), 1.0e-600);
  return {(a.re * b.re + a.im * b.im) / m2, (a.im * b.re - a.re * b.im) / m2};
}

__device__ __forceinline__ void cross_rc_dev(const double w[3], const Cplx64 v[3], Cplx64 out[3]) {
  out[0] = {w[1] * v[2].re - w[2] * v[1].re, w[1] * v[2].im - w[2] * v[1].im};
  out[1] = {w[2] * v[0].re - w[0] * v[2].re, w[2] * v[0].im - w[0] * v[2].im};
  out[2] = {w[0] * v[1].re - w[1] * v[0].re, w[0] * v[1].im - w[1] * v[0].im};
}

__device__ __forceinline__ void cross_cc_dev(const Cplx64 a[3], const Cplx64 b[3], Cplx64 out[3]) {
  out[0] = c_sub(c_mul(a[1], b[2]), c_mul(a[2], b[1]));
  out[1] = c_sub(c_mul(a[2], b[0]), c_mul(a[0], b[2]));
  out[2] = c_sub(c_mul(a[0], b[1]), c_mul(a[1], b[0]));
}

/// Block-cooperative Gauss-Jordan `slogdet` + optional `A^{-1}` on one `N x N` complex matrix!
/// `W` must hold `N * (need_inv ? 2*N : N)` `Cplx64` elements.
__device__ void block_complex_slogdet_inv_dev(std::size_t N,
                                              bool need_inv,
                                              const Cplx64* A_in,
                                              Cplx64* W_work,
                                              double* s_mag2,
                                              std::size_t* s_row,
                                              Cplx64& phase_out,
                                              double& logabs_out,
                                              bool& singular_out,
                                              Cplx64* A_inv_out) {
  __shared__ int s_sing;
  __shared__ Cplx64 s_phase, s_inv_piv;
  __shared__ double s_la;

  const std::size_t cols = need_inv ? (2 * N) : N;
  for (std::size_t idx = threadIdx.x; idx < N * cols; idx += blockDim.x) {
    const std::size_t r = idx / cols;
    const std::size_t c = idx % cols;
    W_work[idx] = (c < N) ? A_in[r * N + c] : (((c - N) == r) ? c_make(1.0) : c_make(0.0));
  }
  if (threadIdx.x == 0) {
    s_sing = 0;
    s_phase = c_make(1.0, 0.0);
    s_la = 0.0;
  }
  __syncthreads();

  for (std::size_t p = 0; p < N; ++p) {
    double best_m = -1.0;
    std::size_t best_r = p;
    for (std::size_t r = p + threadIdx.x; r < N; r += blockDim.x) {
      const double m2 = c_norm(W_work[r * cols + p]);
      if (m2 > best_m) {
        best_m = m2;
        best_r = r;
      }
    }
    s_mag2[threadIdx.x] = best_m;
    s_row[threadIdx.x] = best_r;
    __syncthreads();

    for (unsigned int st = blockDim.x >> 1; st > 0; st >>= 1) {
      if (threadIdx.x < st) {
        const double om = s_mag2[threadIdx.x + st];
        const std::size_t orow = s_row[threadIdx.x + st];
        if (om > s_mag2[threadIdx.x] || (om == s_mag2[threadIdx.x] && orow < s_row[threadIdx.x])) {
          s_mag2[threadIdx.x] = om;
          s_row[threadIdx.x] = orow;
        }
      }
      __syncthreads();
    }

    const double piv_m2 = s_mag2[0];
    const std::size_t piv_r = s_row[0];
    if (!(piv_m2 > 1.0e-600) || !isfinite(piv_m2)) {
      if (threadIdx.x == 0)
        s_sing = 1;
      __syncthreads();
      break;
    }

    if (piv_r != p) {
      for (std::size_t c = threadIdx.x; c < cols; c += blockDim.x) {
        const Cplx64 tmp = W_work[p * cols + c];
        W_work[p * cols + c] = W_work[piv_r * cols + c];
        W_work[piv_r * cols + c] = tmp;
      }
      if (threadIdx.x == 0)
        s_phase = c_scale(-1.0, s_phase);
      __syncthreads();
    }

    if (threadIdx.x == 0) {
      const Cplx64 pv = W_work[p * cols + p];
      const double pm = c_abs(pv);
      s_phase = c_mul(s_phase, c_scale(1.0 / pm, pv));
      s_la += log(pm);
      s_inv_piv = c_scale(1.0 / (pm * pm), c_conj(pv));
    }
    __syncthreads();

    const Cplx64 ip = s_inv_piv;
    for (std::size_t c = p + threadIdx.x; c < cols; c += blockDim.x) {
      W_work[p * cols + c] = (c == p) ? c_make(1.0, 0.0) : c_mul(W_work[p * cols + c], ip);
    }
    __syncthreads();

    const std::size_t r0 = need_inv ? 0 : (p + 1);
    const std::size_t nr = N - r0;
    const std::size_t c0 = p + 1;
    const std::size_t nc = cols - c0;
    for (std::size_t idx = threadIdx.x; idx < nr * nc; idx += blockDim.x) {
      const std::size_t r = r0 + (idx / nc);
      if (r == p)
        continue;
      const std::size_t c = c0 + (idx % nc);
      W_work[r * cols + c] = c_sub(W_work[r * cols + c], c_mul(W_work[r * cols + p], W_work[p * cols + c]));
    }
    __syncthreads();
    for (std::size_t r = r0 + threadIdx.x; r < N; r += blockDim.x) {
      if (r != p)
        W_work[r * cols + p] = c_make(0.0, 0.0);
    }
    __syncthreads();
  }

  singular_out = (s_sing != 0);
  phase_out = singular_out ? c_make(0.0, 0.0) : s_phase;
  logabs_out = singular_out ? (-1.0 / 0.0) : s_la;

  if (need_inv && A_inv_out != nullptr) {
    for (std::size_t idx = threadIdx.x; idx < N * N; idx += blockDim.x) {
      const std::size_t r = idx / N;
      const std::size_t c = idx % N;
      A_inv_out[idx] = singular_out ? c_make(0.0, 0.0) : W_work[r * cols + (N + c)];
    }
    __syncthreads();
  }
}

__global__ void batch_slogdet_only_fp64_kernel(std::size_t M_mats,
                                               std::size_t N,
                                               const double* A_re,
                                               const double* A_im,
                                               Cplx64* aug_global,
                                               double* phase_out,
                                               double* logabs_out) {
  const std::size_t m = blockIdx.x;
  if (m >= M_mats)
    return;
  __shared__ Cplx64 sm_w[16 * 16];
  __shared__ Cplx64 sm_a[16 * 16];
  __shared__ double s_mag2[256];
  __shared__ std::size_t s_row[256];

  Cplx64* W = (N <= 16) ? sm_w : (aug_global + m * N * N);
  Cplx64* A_loc = (N <= 16) ? sm_a : W;
  for (std::size_t idx = threadIdx.x; idx < N * N; idx += blockDim.x) {
    A_loc[idx] = c_make(A_re[m * N * N + idx], A_im[m * N * N + idx]);
  }
  __syncthreads();

  Cplx64 ph;
  double la = 0.0;
  bool sing = false;
  block_complex_slogdet_inv_dev(N, false, A_loc, W, s_mag2, s_row, ph, la, sing, nullptr);
  if (threadIdx.x == 0) {
    if (phase_out != nullptr)
      phase_out[m] = sing ? 0.0 : atan2(ph.im, ph.re);
    if (logabs_out != nullptr)
      logabs_out[m] = la;
  }
}

// =============================================================================
// 1. GpuComplexLossClipper<T> Implementation
// =============================================================================

}  // namespace

template <typename T>
GpuComplexLossStats GpuComplexLossClipper<T>::clip_and_weight(CudaContext& ctx,
                                                              std::size_t B,
                                                              const double* d_E_re_f64,
                                                              const double* d_E_im_f64,
                                                              double* d_w_re_f64_out,
                                                              double* d_w_im_f64_out,
                                                              const double* d_walker_weights_f64) const {
  GpuComplexLossStats st{};
  if (B == 0)
    return st;

  std::vector<double> h_er(B), h_ei(B), h_w(B, 1.0);
  FERMINET_CUDA_CHECK(
      cudaMemcpyAsync(h_er.data(), d_E_re_f64, B * sizeof(double), cudaMemcpyDeviceToHost, ctx.stream()));
  FERMINET_CUDA_CHECK(
      cudaMemcpyAsync(h_ei.data(), d_E_im_f64, B * sizeof(double), cudaMemcpyDeviceToHost, ctx.stream()));
  if (d_walker_weights_f64 != nullptr) {
    FERMINET_CUDA_CHECK(
        cudaMemcpyAsync(h_w.data(), d_walker_weights_f64, B * sizeof(double), cudaMemcpyDeviceToHost, ctx.stream()));
  }
  ctx.synchronize();

  double w_sum = 0.0;
  for (std::size_t b = 0; b < B; ++b)
    w_sum += h_w[b];
  if (!(w_sum > 0.0))
    w_sum = static_cast<double>(B);
  std::vector<double> p_w(B);
  for (std::size_t b = 0; b < B; ++b)
    p_w[b] = h_w[b] / w_sum;

  double mean_re = 0.0, mean_im = 0.0;
  for (std::size_t b = 0; b < B; ++b) {
    mean_re += p_w[b] * h_er[b];
    mean_im += p_w[b] * h_ei[b];
  }
  double var = 0.0;
  for (std::size_t b = 0; b < B; ++b) {
    const double dr = h_er[b] - mean_re;
    const double di = h_ei[b] - mean_im;
    var += p_w[b] * (dr * dr + di * di);
  }
  st.energy_mean_re = mean_re;
  st.energy_mean_im = mean_im;
  st.energy_var = var;
  st.energy_std = std::sqrt(std::max(var, 0.0));

  std::vector<double> diff_re(B, 0.0), diff_im(B, 0.0);
  vmc::clip_local_values_complex(h_er.data(), h_ei.data(), B, mean_re, mean_im, cfg_.clip_local_energy,
                                 cfg_.clip_from_median, cfg_.center_at_clipped_energy,
                                 /*separate_imag_median=*/false, st.clipped_mean_re, st.clipped_mean_im, diff_re.data(),
                                 diff_im.data(), d_walker_weights_f64 != nullptr ? h_w.data() : nullptr);

  if (d_w_re_f64_out != nullptr || d_w_im_f64_out != nullptr) {
    std::vector<double> wr(B), wi(B);
    for (std::size_t b = 0; b < B; ++b) {
      const double clipped_im_b = diff_im[b] + st.clipped_mean_im;
      wr[b] = 2.0 * p_w[b] * diff_re[b];
      wi[b] = 2.0 * p_w[b] * clipped_im_b;
    }
    if (d_w_re_f64_out != nullptr) {
      FERMINET_CUDA_CHECK(
          cudaMemcpyAsync(d_w_re_f64_out, wr.data(), B * sizeof(double), cudaMemcpyHostToDevice, ctx.stream()));
    }
    if (d_w_im_f64_out != nullptr) {
      FERMINET_CUDA_CHECK(
          cudaMemcpyAsync(d_w_im_f64_out, wi.data(), B * sizeof(double), cudaMemcpyHostToDevice, ctx.stream()));
    }
    ctx.synchronize();
  }
  return st;
}

template class GpuComplexLossClipper<float>;
template class GpuComplexLossClipper<double>;

// =============================================================================
// 2. GpuSpinorGhfTarget<T> Implementation
// =============================================================================

namespace {

__global__ void project_ghf_mos_to_spins_kernel(std::size_t B,
                                                std::size_t ne,
                                                bool continuous_spin,
                                                bool has_im,
                                                const double* ur,
                                                const double* ui,
                                                const double* dr,
                                                const double* di,
                                                const double* spins_b_ne,
                                                double* target_re_out,
                                                double* target_im_out) {
  const std::size_t total = B * ne * ne;
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total)
    return;

  const std::size_t bi = idx / ne;
  const double sp = spins_b_ne[bi];
  const double u_r = ur[idx];
  const double u_i = has_im ? ui[idx] : 0.0;
  const double d_r = dr[idx];
  const double d_i = has_im ? di[idx] : 0.0;

  if (!continuous_spin) {
    const double cu = 0.5 * (1.0 + sp);
    const double cd = 0.5 * (1.0 - sp);
    target_re_out[idx] = cu * u_r + cd * d_r;
    target_im_out[idx] = cu * u_i + cd * d_i;
  } else {
    double sn = 0.0, cs = 0.0;
    sincos(sp, &sn, &cs);
    target_re_out[idx] = cs * u_r - sn * u_i + cs * d_r + sn * d_i;
    target_im_out[idx] = cs * u_i + sn * u_r + cs * d_i - sn * d_r;
  }
}

}  // namespace

template <typename T>
GpuSpinorGhfTarget<T>::GpuSpinorGhfTarget(CudaContext& ctx, ham::SpinorGhfSpec spec) : spec_(std::move(spec)) {
  if (!spec_.valid())
    return;
  const std::size_t nao = spec_.basis.num_ao();
  const std::size_t ne = spec_.system.num_electrons();

  ham::ScfSpec dummy_scf;
  dummy_scf.system = spec_.system;
  dummy_scf.basis = spec_.basis;
  dummy_scf.restricted = true;
  dummy_scf.mo_coeff_alpha.resize({nao, std::max<std::size_t>(ne, 1)}, true);
  ao_eval_ = std::make_unique<GpuScfTarget<double>>(std::move(dummy_scf));

  d_cr_up_.upload(spec_.mo_coeff_re.data(), nao * ne, ctx.stream());
  d_cr_dn_.upload(spec_.mo_coeff_re.data() + nao * ne, nao * ne, ctx.stream());
  has_im_ = (spec_.mo_coeff_im.rank() == 2 && spec_.mo_coeff_im.dim(0) == 2 * nao && spec_.mo_coeff_im.dim(1) == ne);
  if (has_im_) {
    d_ci_up_.upload(spec_.mo_coeff_im.data(), nao * ne, ctx.stream());
    d_ci_dn_.upload(spec_.mo_coeff_im.data() + nao * ne, nao * ne, ctx.stream());
  }
  ctx.synchronize();
}

template <typename T>
void GpuSpinorGhfTarget<T>::eval_target_and_slogdet_batch(CudaContext& ctx,
                                                          std::size_t B,
                                                          const T* d_R_b_x_3ne,
                                                          const double* d_spins_b_x_ne,
                                                          bool continuous_spin,
                                                          double* d_target_re_b_nn_out,
                                                          double* d_target_im_b_nn_out,
                                                          double* d_phase_b_out,
                                                          double* d_log_abs_b_out) const {
  if (B == 0 || !valid())
    return;
  DeviceArenaScope scope(ctx.arena());
  const std::size_t ne = num_electrons();
  const std::size_t nao = num_ao();
  const std::size_t npts = B * ne;

  const double* d_R_f64 = nullptr;
  if constexpr (std::is_same_v<T, double>) {
    d_R_f64 = d_R_b_x_3ne;
  } else {
    double* tmp_r = ctx.arena().alloc<double>(npts * 3);
    cast_rh_kernel<T, double>
        <<<static_cast<unsigned int>((npts * 3 + 255) / 256), 256, 0, ctx.stream()>>>(d_R_b_x_3ne, tmp_r, npts * 3);
    FERMINET_CUDA_LAUNCH_CHECK();
    d_R_f64 = tmp_r;
  }

  double* d_ao = ctx.arena().alloc<double>(npts * nao);
  ao_eval_->eval_ao_batch(ctx, npts, d_R_f64, d_ao);

  double* d_ur = ctx.arena().alloc<double>(npts * ne);
  double* d_dr = ctx.arena().alloc<double>(npts * ne);
  double* d_ui = has_im_ ? ctx.arena().alloc<double>(npts * ne) : nullptr;
  double* d_di = has_im_ ? ctx.arena().alloc<double>(npts * ne) : nullptr;

  blas::gemm<double>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kNoTrans, npts, ne, nao, 1.0, d_ao, nao,
                     d_cr_up_.data(), ne, 0.0, d_ur, ne);
  blas::gemm<double>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kNoTrans, npts, ne, nao, 1.0, d_ao, nao,
                     d_cr_dn_.data(), ne, 0.0, d_dr, ne);
  if (has_im_) {
    blas::gemm<double>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kNoTrans, npts, ne, nao, 1.0, d_ao, nao,
                       d_ci_up_.data(), ne, 0.0, d_ui, ne);
    blas::gemm<double>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kNoTrans, npts, ne, nao, 1.0, d_ao, nao,
                       d_ci_dn_.data(), ne, 0.0, d_di, ne);
  }

  double* dst_re = (d_target_re_b_nn_out != nullptr) ? d_target_re_b_nn_out : ctx.arena().alloc<double>(B * ne * ne);
  double* dst_im = (d_target_im_b_nn_out != nullptr) ? d_target_im_b_nn_out : ctx.arena().alloc<double>(B * ne * ne);

  project_ghf_mos_to_spins_kernel<<<static_cast<unsigned int>((B * ne * ne + 255) / 256), 256, 0, ctx.stream()>>>(
      B, ne, continuous_spin, has_im_, d_ur, d_ui, d_dr, d_di, d_spins_b_x_ne, dst_re, dst_im);
  FERMINET_CUDA_LAUNCH_CHECK();

  if (d_phase_b_out != nullptr || d_log_abs_b_out != nullptr) {
    Cplx64* d_aug = (ne > 16) ? ctx.arena().alloc<Cplx64>(B * ne * ne) : nullptr;
    batch_slogdet_only_fp64_kernel<<<static_cast<unsigned int>(B), 256, 0, ctx.stream()>>>(
        B, ne, dst_re, dst_im, d_aug, d_phase_b_out, d_log_abs_b_out);
    FERMINET_CUDA_LAUNCH_CHECK();
  }
}

template class GpuSpinorGhfTarget<float>;
template class GpuSpinorGhfTarget<double>;

// =============================================================================
// 3. GpuSpinorSampler<T> Implementation (`2x2` Woodbury + `2^N` Marginalization)
// =============================================================================

namespace {

template <typename T>
__global__ void propose_spatial_rwmh_kernel(std::size_t B,
                                            std::size_t ne,
                                            std::size_t na,
                                            bool scale_nuc,
                                            double move_width,
                                            std::uint64_t seed,
                                            std::uint64_t step_tag,
                                            const double* atoms_f64,
                                            const T* R_cur,
                                            T* R_prop_out,
                                            double* lq_diff_b_out) {
  const std::size_t b = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (b >= B)
    return;

  DevRng64 rng(seed, step_tag * 1000003ULL + b + 1ULL);
  const T* rc = R_cur + b * 3 * ne;
  T* rp = R_prop_out + b * 3 * ne;

  auto hmean_e = [&](const double pos[3]) -> double {
    if (!scale_nuc || na == 0)
      return 1.0;
    double s_inv = 0.0;
    for (std::size_t a = 0; a < na; ++a) {
      const double dx = pos[0] - atoms_f64[3 * a + 0];
      const double dy = pos[1] - atoms_f64[3 * a + 1];
      const double dz = pos[2] - atoms_f64[3 * a + 2];
      s_inv += 1.0 / fmax(sqrt(dx * dx + dy * dy + dz * dz), 1.0e-30);
    }
    return static_cast<double>(na) / s_inv;
  };

  double lq1 = 0.0, lq2 = 0.0;
  for (std::size_t i = 0; i < ne; ++i) {
    const double xc[3] = {static_cast<double>(rc[3 * i + 0]), static_cast<double>(rc[3 * i + 1]),
                          static_cast<double>(rc[3 * i + 2])};
    const double hm1 = hmean_e(xc);
    const double sig1 = fmax(move_width * hm1, 1.0e-30);
    double xp[3];
    for (int c = 0; c < 3; ++c) {
      xp[c] = xc[c] + sig1 * rng.next_normal();
      rp[3 * i + c] = static_cast<T>(xp[c]);
    }
    if (scale_nuc && na > 0) {
      const double dx = xp[0] - xc[0], dy = xp[1] - xc[1], dz = xp[2] - xc[2];
      const double d2 = dx * dx + dy * dy + dz * dz;
      const double hm2 = hmean_e(xp);
      const double sig2 = fmax(move_width * hm2, 1.0e-30);
      lq1 += -0.5 * d2 / (sig1 * sig1) - 3.0 * log(sig1);
      lq2 += -0.5 * d2 / (sig2 * sig2) - 3.0 * log(sig2);
    }
  }
  lq_diff_b_out[b] = lq2 - lq1;
}

template <typename T>
__global__ void accept_spatial_rwmh_kernel(std::size_t B,
                                           std::size_t D,
                                           std::size_t comp_elems,
                                           std::size_t n_cfg,
                                           std::uint64_t seed,
                                           std::uint64_t step_tag,
                                           const double* lq_diff_b,
                                           const T* R_prop,
                                           const double* lp_prop_b,
                                           const double* comp_prop,
                                           const double* snuc_prop,
                                           const double* lp_all_prop,
                                           T* R_cur_inout,
                                           double* lp_cur_inout,
                                           double* comp_cur_inout,
                                           double* snuc_cur_inout,
                                           double* lp_all_cur_inout,
                                           unsigned long long* accept_cnt_inout) {
  const std::size_t b = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (b >= B)
    return;

  DevRng64 rng(seed ^ 0x55AA55AAULL, step_tag * 1000003ULL + b + 1ULL);
  const double lpc = lp_cur_inout[b];
  const double lpp = lp_prop_b[b];
  double ratio = lpp - lpc + lq_diff_b[b];
  if (!isfinite(lpc)) {
    ratio = isfinite(lpp) ? (1.0 / 0.0) : (-1.0 / 0.0);
  }
  const double u = fmax(rng.next_uniform(), 1.0e-300);
  if (ratio > log(u)) {
    for (std::size_t d = 0; d < D; ++d)
      R_cur_inout[b * D + d] = R_prop[b * D + d];
    lp_cur_inout[b] = lpp;
    if (comp_cur_inout != nullptr && comp_prop != nullptr) {
      for (std::size_t idx = 0; idx < comp_elems; ++idx) {
        comp_cur_inout[b * comp_elems + idx] = comp_prop[b * comp_elems + idx];
      }
    }
    if (snuc_cur_inout != nullptr && snuc_prop != nullptr) {
      snuc_cur_inout[b] = snuc_prop[b];
    }
    if (lp_all_cur_inout != nullptr && lp_all_prop != nullptr) {
      for (std::size_t m = 0; m < n_cfg; ++m) {
        lp_all_cur_inout[b * n_cfg + m] = lp_all_prop[b * n_cfg + m];
      }
    }
    atomicAdd(accept_cnt_inout, 1ULL);
  }
}

template <typename T>
__device__ double eval_jastrow_dev_inline(std::size_t ne,
                                          int jas_kind,
                                          double spatial_cusp,
                                          double a_anti,
                                          double a_par,
                                          double a_iso,
                                          const T* R_b,
                                          const double* sp) {
  if (jas_kind == 0 || ne <= 1)
    return 0.0;
  const bool is_sp = (jas_kind == 2);
  const double ap = is_sp ? a_iso : a_par;
  const double aa = is_sp ? a_iso : a_anti;
  const double cp = (is_sp ? spatial_cusp : 0.25) * ap * ap;
  const double ca = (is_sp ? spatial_cusp : 0.50) * aa * aa;
  double jv = 0.0;
  for (std::size_t i = 0; i < ne; ++i) {
    for (std::size_t j = i + 1; j < ne; ++j) {
      const double dx = static_cast<double>(R_b[3 * i + 0]) - static_cast<double>(R_b[3 * j + 0]);
      const double dy = static_cast<double>(R_b[3 * i + 1]) - static_cast<double>(R_b[3 * j + 1]);
      const double dz = static_cast<double>(R_b[3 * i + 2]) - static_cast<double>(R_b[3 * j + 2]);
      const double r = sqrt(dx * dx + dy * dy + dz * dz);
      if (is_sp) {
        jv += -cp / (ap + r);
      } else {
        const double s = sp[i] * sp[j];
        jv += -0.5 * (1.0 + s) * cp / (ap + r) - 0.5 * (1.0 - s) * ca / (aa + r);
      }
    }
  }
  return jv;
}

/// Evaluate `lp = 2 * (log|det| + J + snuc)` from cached `comp [B, 4, Keff, ne, ne]`:
template <typename T>
__global__ void eval_lp_from_comp_kernel(std::size_t B,
                                         std::size_t Keff,
                                         std::size_t ne,
                                         bool continuous_spin,
                                         int jas_kind,
                                         double spatial_cusp,
                                         std::size_t off_anti,
                                         std::size_t off_par,
                                         std::size_t off_iso,
                                         const T* params,
                                         const T* R_b_d,
                                         const double* comp_b,
                                         const double* snuc_b,
                                         const double* spins_b_ne,
                                         Cplx64* work_global,
                                         double* lp_b_out) {
  const std::size_t b = blockIdx.x;
  if (b >= B)
    return;

  __shared__ Cplx64 sm_w[16 * 16];
  __shared__ Cplx64 sm_a[16 * 16];
  __shared__ double s_mag2[256];
  __shared__ std::size_t s_row[256];
  __shared__ Cplx64 s_ph[64];
  __shared__ double s_ld[64];
  __shared__ int s_sg[64];

  const std::size_t nn = ne * ne;
  const std::size_t keff_plane = Keff * nn;
  const double* src = comp_b + b * 4 * keff_plane;
  const double* sp = spins_b_ne + b * ne;
  Cplx64* W = (ne <= 16) ? sm_w : (work_global + b * 2 * nn);
  Cplx64* A_loc = (ne <= 16) ? sm_a : (work_global + b * 2 * nn + nn);

  const std::size_t mat_off = (ne > 16) ? (B * 2 * nn) : 0;
  Cplx64* ph_arr = (Keff <= 64) ? s_ph : (work_global + mat_off + b * 2 * Keff);
  double* ld_arr = (Keff <= 64) ? s_ld : reinterpret_cast<double*>(ph_arr + Keff);

  for (std::size_t k = 0; k < Keff; ++k) {
    for (std::size_t ij = threadIdx.x; ij < nn; ij += blockDim.x) {
      const std::size_t i = ij / ne;
      const std::size_t p = k * nn + ij;
      const double ur = src[0 * keff_plane + p], ui = src[1 * keff_plane + p];
      const double dr = src[2 * keff_plane + p], di = src[3 * keff_plane + p];
      if (!continuous_spin) {
        const double cu = 0.5 * (1.0 + sp[i]), cd = 0.5 * (1.0 - sp[i]);
        A_loc[ij] = c_make(cu * ur + cd * dr, cu * ui + cd * di);
      } else {
        double sn = 0.0, cs = 0.0;
        sincos(sp[i], &sn, &cs);
        A_loc[ij] = c_make(cs * ur - sn * ui + cs * dr + sn * di, cs * ui + sn * ur + cs * di - sn * dr);
      }
    }
    __syncthreads();
    Cplx64 ph;
    double la = 0.0;
    bool sing = false;
    block_complex_slogdet_inv_dev(ne, false, A_loc, W, s_mag2, s_row, ph, la, sing, nullptr);
    if (threadIdx.x == 0) {
      ph_arr[k] = ph;
      ld_arr[k] = sing ? (-1.0 / 0.0) : la;
      if (Keff <= 64)
        s_sg[k] = sing ? 1 : 0;
    }
    __syncthreads();
  }

  if (threadIdx.x == 0) {
    double max_ld = -1.0 / 0.0;
    for (std::size_t k = 0; k < Keff; ++k) {
      if (isfinite(ld_arr[k]) && ld_arr[k] > max_ld)
        max_ld = ld_arr[k];
    }
    if (!isfinite(max_ld)) {
      lp_b_out[b] = -1.0 / 0.0;
      return;
    }
    Cplx64 Z = c_make(0.0, 0.0);
    for (std::size_t k = 0; k < Keff; ++k) {
      if (isfinite(ld_arr[k]))
        Z = c_add(Z, c_scale(exp(ld_arr[k] - max_ld), ph_arr[k]));
    }
    const double mag = c_abs(Z);
    if (!(mag > 0.0)) {
      lp_b_out[b] = -1.0 / 0.0;
      return;
    }
    const double a_anti = (jas_kind == 1) ? fabs(static_cast<double>(params[off_anti])) : 0.0;
    const double a_par = (jas_kind == 1) ? fabs(static_cast<double>(params[off_par])) : 0.0;
    const double a_iso = (jas_kind == 2) ? fabs(static_cast<double>(params[off_iso])) : 0.0;
    const double jv =
        eval_jastrow_dev_inline<T>(ne, jas_kind, spatial_cusp, a_anti, a_par, a_iso, R_b_d + b * 3 * ne, sp);
    lp_b_out[b] = 2.0 * (log(mag) + max_ld + jv + snuc_b[b]);
  }
}

/// Evaluate all `2^N` spin configs `lp_all [B, 2^N]` and marginalized `lp_m [B]` from cached `comp`!
template <typename T>
__global__ void eval_marginalized_lp_from_comp_kernel(std::size_t B,
                                                      std::size_t n_cfg,
                                                      std::size_t Keff,
                                                      std::size_t ne,
                                                      int jas_kind,
                                                      double spatial_cusp,
                                                      std::size_t off_anti,
                                                      std::size_t off_par,
                                                      std::size_t off_iso,
                                                      const T* params,
                                                      const T* R_b_d,
                                                      const double* comp_b,
                                                      const double* snuc_b,
                                                      double* lp_all_out) {
  const std::size_t bm = blockIdx.x;
  if (bm >= B * n_cfg)
    return;
  const std::size_t b = bm / n_cfg;
  const std::size_t m = bm % n_cfg;

  __shared__ Cplx64 sm_w[16 * 16];
  __shared__ Cplx64 sm_a[16 * 16];
  __shared__ double s_mag2[256];
  __shared__ std::size_t s_row[256];
  __shared__ double sp[16];
  extern __shared__ unsigned char smem_marg_raw[];
  Cplx64* s_ph = reinterpret_cast<Cplx64*>(smem_marg_raw);
  double* s_ld = reinterpret_cast<double*>(s_ph + Keff);

  if (threadIdx.x < ne) {
    sp[threadIdx.x] = (((m >> threadIdx.x) & 1U) != 0U) ? -1.0 : +1.0;
  }
  __syncthreads();

  const std::size_t nn = ne * ne;
  const std::size_t keff_plane = Keff * nn;
  const double* src = comp_b + b * 4 * keff_plane;

  for (std::size_t k = 0; k < Keff; ++k) {
    for (std::size_t ij = threadIdx.x; ij < nn; ij += blockDim.x) {
      const std::size_t i = ij / ne;
      const std::size_t p = k * nn + ij;
      const double cu = 0.5 * (1.0 + sp[i]), cd = 0.5 * (1.0 - sp[i]);
      sm_a[ij] = c_make(cu * src[0 * keff_plane + p] + cd * src[2 * keff_plane + p],
                        cu * src[1 * keff_plane + p] + cd * src[3 * keff_plane + p]);
    }
    __syncthreads();
    Cplx64 ph;
    double la = 0.0;
    bool sing = false;
    block_complex_slogdet_inv_dev(ne, false, sm_a, sm_w, s_mag2, s_row, ph, la, sing, nullptr);
    if (threadIdx.x == 0) {
      s_ph[k] = ph;
      s_ld[k] = sing ? (-1.0 / 0.0) : la;
    }
    __syncthreads();
  }

  if (threadIdx.x == 0) {
    double max_ld = -1.0 / 0.0;
    for (std::size_t k = 0; k < Keff; ++k) {
      if (isfinite(s_ld[k]) && s_ld[k] > max_ld)
        max_ld = s_ld[k];
    }
    if (!isfinite(max_ld)) {
      lp_all_out[bm] = -1.0 / 0.0;
      return;
    }
    Cplx64 Z = c_make(0.0, 0.0);
    for (std::size_t k = 0; k < Keff; ++k) {
      if (isfinite(s_ld[k]))
        Z = c_add(Z, c_scale(exp(s_ld[k] - max_ld), s_ph[k]));
    }
    const double mag = c_abs(Z);
    if (!(mag > 0.0)) {
      lp_all_out[bm] = -1.0 / 0.0;
      return;
    }
    const double a_anti = (jas_kind == 1) ? fabs(static_cast<double>(params[off_anti])) : 0.0;
    const double a_par = (jas_kind == 1) ? fabs(static_cast<double>(params[off_par])) : 0.0;
    const double a_iso = (jas_kind == 2) ? fabs(static_cast<double>(params[off_iso])) : 0.0;
    const double jv =
        eval_jastrow_dev_inline<T>(ne, jas_kind, spatial_cusp, a_anti, a_par, a_iso, R_b_d + b * 3 * ne, sp);
    lp_all_out[bm] = 2.0 * (log(mag) + max_ld + jv + snuc_b[b]);
  }
}

__global__ void reduce_lse_marg_lp_kernel(std::size_t B, std::size_t n_cfg, const double* lp_all, double* lp_m_out) {
  const std::size_t b = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (b >= B)
    return;
  const double* row = lp_all + b * n_cfg;
  double mx = -1.0 / 0.0;
  for (std::size_t m = 0; m < n_cfg; ++m) {
    if (isfinite(row[m]) && row[m] > mx)
      mx = row[m];
  }
  if (!isfinite(mx)) {
    lp_m_out[b] = -1.0 / 0.0;
    return;
  }
  double s = 0.0;
  for (std::size_t m = 0; m < n_cfg; ++m) {
    if (isfinite(row[m]))
      s += exp(row[m] - mx);
  }
  lp_m_out[b] = (s > 0.0) ? (mx + log(s)) : (-1.0 / 0.0);
}

__global__ void sample_categorical_spins_kernel(std::size_t B,
                                                std::size_t n_cfg,
                                                std::size_t ne,
                                                std::uint64_t seed,
                                                std::uint64_t step_tag,
                                                const double* lp_all,
                                                double* spins_out) {
  const std::size_t b = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (b >= B)
    return;
  DevRng64 rng(seed ^ 0xCC33CC33ULL, step_tag * 1000003ULL + b + 1ULL);
  const double* row = lp_all + b * n_cfg;

  double mx = -1.0 / 0.0;
  for (std::size_t m = 0; m < n_cfg; ++m) {
    if (isfinite(row[m]) && row[m] > mx)
      mx = row[m];
  }
  std::size_t chosen = 0;
  if (isfinite(mx)) {
    double sw = 0.0;
    for (std::size_t m = 0; m < n_cfg; ++m) {
      sw += isfinite(row[m]) ? exp(row[m] - mx) : 0.0;
    }
    const double target = rng.next_uniform() * sw;
    double cdf = 0.0;
    chosen = n_cfg - 1;
    for (std::size_t m = 0; m < n_cfg; ++m) {
      cdf += isfinite(row[m]) ? exp(row[m] - mx) : 0.0;
      if (target <= cdf) {
        chosen = m;
        break;
      }
    }
  } else {
    chosen = static_cast<std::size_t>(rng.next_u64() % n_cfg);
  }
  for (std::size_t i = 0; i < ne; ++i) {
    spins_out[b * ne + i] = (((chosen >> i) & 1U) != 0U) ? -1.0 : +1.0;
  }
}

/// Fused VRAM `2 x 2` Woodbury / cached-component spin-flip & spin-swap MCMC (`0` backbone evals!):
template <typename T>
__global__ void spin_woodbury_mcmc_kernel(std::size_t B,
                                          std::size_t Keff,
                                          std::size_t ne,
                                          int n_flips,
                                          bool continuous_spin,
                                          int jas_kind,
                                          double spatial_cusp,
                                          std::size_t off_anti,
                                          std::size_t off_par,
                                          std::size_t off_iso,
                                          std::uint64_t seed,
                                          std::uint64_t step_tag,
                                          const T* params,
                                          const T* R_b_d,
                                          const double* comp_b,
                                          const double* snuc_b,
                                          Cplx64* inv_work_global,  // [B * (2*Keff*nn + 4*nn + 4*Keff + 4*ne)]
                                          double* spins_b_ne_inout,
                                          double* lp_cur_inout,
                                          unsigned long long* spin_accept_cnt_inout) {
  const std::size_t b = blockIdx.x;
  if (b >= B || n_flips <= 0)
    return;

  __shared__ Cplx64 sm_w[16 * 32];
  __shared__ Cplx64 sm_a[16 * 16];
  __shared__ double s_mag2[256];
  __shared__ std::size_t s_row[256];
  __shared__ std::size_t s_idx_i, s_idx_j;
  __shared__ int s_two_row, s_need_recomp, s_accept;
  __shared__ double s_u_acc;

  const std::size_t nn = ne * ne;
  const std::size_t keff_plane = Keff * nn;
  const double* src = comp_b + b * 4 * keff_plane;
  double* sp_cur = spins_b_ne_inout + b * ne;

  const std::size_t stride_b = 2 * keff_plane + 4 * nn + 4 * Keff + 4 * ne;
  Cplx64* base_w = inv_work_global + b * stride_b;
  Cplx64* inv_cur = base_w;
  Cplx64* inv_new = inv_cur + keff_plane;
  Cplx64* W_glob = inv_new + keff_plane;
  Cplx64* A_glob = W_glob + 2 * nn;
  Cplx64* ph_cur = A_glob + nn;
  Cplx64* ph_new = ph_cur + Keff;
  double* ld_cur = reinterpret_cast<double*>(ph_new + Keff);
  double* ld_new = ld_cur + Keff;
  double* sp_prop = reinterpret_cast<double*>(ph_cur + 4 * Keff);
  Cplx64* q0 = reinterpret_cast<Cplx64*>(sp_prop + 2 * ne);
  Cplx64* q1 = q0 + ne;

  Cplx64* W_loc = (ne <= 16) ? sm_w : W_glob;
  Cplx64* A_loc = (ne <= 16) ? sm_a : A_glob;

  const double a_anti = (jas_kind == 1) ? fabs(static_cast<double>(params[off_anti])) : 0.0;
  const double a_par = (jas_kind == 1) ? fabs(static_cast<double>(params[off_par])) : 0.0;
  const double a_iso = (jas_kind == 2) ? fabs(static_cast<double>(params[off_iso])) : 0.0;

  const bool use_woodbury = (n_flips > 2);
  if (use_woodbury) {
    for (std::size_t k = 0; k < Keff; ++k) {
      for (std::size_t ij = threadIdx.x; ij < nn; ij += blockDim.x) {
        const std::size_t i = ij / ne;
        const std::size_t p = k * nn + ij;
        const double ur = src[0 * keff_plane + p], ui = src[1 * keff_plane + p];
        const double dr = src[2 * keff_plane + p], di = src[3 * keff_plane + p];
        if (!continuous_spin) {
          const double cu = 0.5 * (1.0 + sp_cur[i]), cd = 0.5 * (1.0 - sp_cur[i]);
          A_loc[ij] = c_make(cu * ur + cd * dr, cu * ui + cd * di);
        } else {
          double sn = 0.0, cs = 0.0;
          sincos(sp_cur[i], &sn, &cs);
          A_loc[ij] = c_make(cs * ur - sn * ui + cs * dr + sn * di, cs * ui + sn * ur + cs * di - sn * dr);
        }
      }
      __syncthreads();
      Cplx64 ph;
      double la = 0.0;
      bool sing = false;
      block_complex_slogdet_inv_dev(ne, true, A_loc, W_loc, s_mag2, s_row, ph, la, sing, inv_cur + k * nn);
      if (threadIdx.x == 0) {
        ph_cur[k] = ph;
        ld_cur[k] = sing ? (-1.0 / 0.0) : la;
      }
      __syncthreads();
    }
  }

  DevRng64 rng(seed ^ 0x77117711ULL, step_tag * 1000003ULL + b + 1ULL);

  for (int fl = 0; fl < n_flips; ++fl) {
    if (threadIdx.x == 0) {
      for (std::size_t i = 0; i < ne; ++i)
        sp_prop[i] = sp_cur[i];
      const std::size_t idx_i = static_cast<std::size_t>(rng.next_u64() % ne);
      s_idx_i = idx_i;
      s_idx_j = idx_i;
      s_two_row = 0;
      if (continuous_spin) {
        sp_prop[idx_i] = kTwoPi * rng.next_uniform();
      } else if (ne == 1 || (rng.next_u64() & 1ULL) != 0ULL) {
        sp_prop[idx_i] = -sp_cur[idx_i];
      } else {
        const std::size_t off = 1 + static_cast<std::size_t>(rng.next_u64() % (ne - 1));
        const std::size_t idx_j = (idx_i + off) % ne;
        s_idx_j = idx_j;
        sp_prop[idx_i] = sp_cur[idx_j];
        sp_prop[idx_j] = sp_cur[idx_i];
        s_two_row = 1;
      }
      s_u_acc = fmax(rng.next_uniform(), 1.0e-300);
      s_need_recomp = use_woodbury ? 0 : 1;
    }
    __syncthreads();

    if (use_woodbury) {
      for (std::size_t k = 0; k < Keff; ++k) {
        if (!isfinite(ld_cur[k])) {
          if (threadIdx.x == 0)
            s_need_recomp = 1;
          __syncthreads();
          break;
        }
        const Cplx64* Ai = inv_cur + k * nn;
        Cplx64* Ao = inv_new + k * nn;
        const std::size_t ri0 = s_idx_i;

        if (!s_two_row) {
          if (threadIdx.x == 0) {
            Cplx64 co_u, co_d, cn_u, cn_d;
            if (!continuous_spin) {
              co_u = c_make(0.5 * (1.0 + sp_cur[ri0]));
              co_d = c_make(0.5 * (1.0 - sp_cur[ri0]));
              cn_u = c_make(0.5 * (1.0 + sp_prop[ri0]));
              cn_d = c_make(0.5 * (1.0 - sp_prop[ri0]));
            } else {
              co_u = c_make(cos(sp_cur[ri0]), sin(sp_cur[ri0]));
              co_d = c_make(cos(sp_cur[ri0]), -sin(sp_cur[ri0]));
              cn_u = c_make(cos(sp_prop[ri0]), sin(sp_prop[ri0]));
              cn_d = c_make(cos(sp_prop[ri0]), -sin(sp_prop[ri0]));
            }
            const std::size_t base = (k * ne + ri0) * ne;
            Cplx64 rk = c_make(0.0, 0.0);
            for (std::size_t m = 0; m < ne; ++m) {
              const Cplx64 um = c_make(src[0 * keff_plane + base + m], src[1 * keff_plane + base + m]);
              const Cplx64 dm = c_make(src[2 * keff_plane + base + m], src[3 * keff_plane + base + m]);
              const Cplx64 rnm = c_add(c_mul(cn_u, um), c_mul(cn_d, dm));
              rk = c_add(rk, c_mul(rnm, Ai[m * ne + ri0]));
            }
            const double mag_r = c_abs(rk);
            if (!(mag_r > 1.0e-10) || !isfinite(mag_r)) {
              s_need_recomp = 1;
            } else {
              ph_new[k] = c_mul(ph_cur[k], c_scale(1.0 / mag_r, rk));
              ld_new[k] = ld_cur[k] + log(mag_r);
              q1[0] = c_div(c_make(1.0, 0.0), rk);  // stash `1 / rk`
            }
          }
          __syncthreads();
          if (s_need_recomp)
            break;

          Cplx64 co_u, co_d, cn_u, cn_d;
          if (!continuous_spin) {
            co_u = c_make(0.5 * (1.0 + sp_cur[ri0]));
            co_d = c_make(0.5 * (1.0 - sp_cur[ri0]));
            cn_u = c_make(0.5 * (1.0 + sp_prop[ri0]));
            cn_d = c_make(0.5 * (1.0 - sp_prop[ri0]));
          } else {
            co_u = c_make(cos(sp_cur[ri0]), sin(sp_cur[ri0]));
            co_d = c_make(cos(sp_cur[ri0]), -sin(sp_cur[ri0]));
            cn_u = c_make(cos(sp_prop[ri0]), sin(sp_prop[ri0]));
            cn_d = c_make(cos(sp_prop[ri0]), -sin(sp_prop[ri0]));
          }
          const std::size_t base = (k * ne + ri0) * ne;
          for (std::size_t l = threadIdx.x; l < ne; l += blockDim.x) {
            Cplx64 ql = c_make(0.0, 0.0);
            for (std::size_t m = 0; m < ne; ++m) {
              const Cplx64 um = c_make(src[0 * keff_plane + base + m], src[1 * keff_plane + base + m]);
              const Cplx64 dm = c_make(src[2 * keff_plane + base + m], src[3 * keff_plane + base + m]);
              const Cplx64 drm = c_add(c_mul(c_sub(cn_u, co_u), um), c_mul(c_sub(cn_d, co_d), dm));
              ql = c_add(ql, c_mul(drm, Ai[m * ne + l]));
            }
            q0[l] = ql;
          }
          __syncthreads();
          const Cplx64 inv_rk = q1[0];
          for (std::size_t ml = threadIdx.x; ml < nn; ml += blockDim.x) {
            const std::size_t m = ml / ne, l = ml % ne;
            const Cplx64 cm = c_mul(Ai[m * ne + ri0], inv_rk);
            Ao[ml] = c_sub(Ai[ml], c_mul(cm, q0[l]));
          }
          __syncthreads();
        } else {
          const std::size_t rows[2] = {s_idx_i, s_idx_j};
          __shared__ Cplx64 s_Minv[4];
          if (threadIdx.x == 0) {
            Cplx64 M2[2][2]{{c_make(0), c_make(0)}, {c_make(0), c_make(0)}};
            for (int r_idx = 0; r_idx < 2; ++r_idx) {
              const std::size_t ri = rows[r_idx];
              const double cn_u = 0.5 * (1.0 + sp_prop[ri]), cn_d = 0.5 * (1.0 - sp_prop[ri]);
              const std::size_t base = (k * ne + ri) * ne;
              for (std::size_t m = 0; m < ne; ++m) {
                const Cplx64 rnm =
                    c_make(cn_u * src[0 * keff_plane + base + m] + cn_d * src[2 * keff_plane + base + m],
                           cn_u * src[1 * keff_plane + base + m] + cn_d * src[3 * keff_plane + base + m]);
                M2[r_idx][0] = c_add(M2[r_idx][0], c_mul(rnm, Ai[m * ne + rows[0]]));
                M2[r_idx][1] = c_add(M2[r_idx][1], c_mul(rnm, Ai[m * ne + rows[1]]));
              }
            }
            const Cplx64 det_m = c_sub(c_mul(M2[0][0], M2[1][1]), c_mul(M2[0][1], M2[1][0]));
            const double mag_m = c_abs(det_m);
            if (!(mag_m > 1.0e-10) || !isfinite(mag_m)) {
              s_need_recomp = 1;
            } else {
              ph_new[k] = c_mul(ph_cur[k], c_scale(1.0 / mag_m, det_m));
              ld_new[k] = ld_cur[k] + log(mag_m);
              const Cplx64 inv_det = c_div(c_make(1.0, 0.0), det_m);
              s_Minv[0] = c_mul(M2[1][1], inv_det);
              s_Minv[1] = c_scale(-1.0, c_mul(M2[0][1], inv_det));
              s_Minv[2] = c_scale(-1.0, c_mul(M2[1][0], inv_det));
              s_Minv[3] = c_mul(M2[0][0], inv_det);
            }
          }
          __syncthreads();
          if (s_need_recomp)
            break;

          for (std::size_t l = threadIdx.x; l < ne; l += blockDim.x) {
            Cplx64 a0 = c_make(0.0), a1 = c_make(0.0);
            for (int r_idx = 0; r_idx < 2; ++r_idx) {
              const std::size_t ri = rows[r_idx];
              const double du = 0.5 * (sp_prop[ri] - sp_cur[ri]);
              const double dd = -du;
              const std::size_t base = (k * ne + ri) * ne;
              Cplx64 acc = c_make(0.0);
              for (std::size_t m = 0; m < ne; ++m) {
                const Cplx64 drm = c_make(du * src[0 * keff_plane + base + m] + dd * src[2 * keff_plane + base + m],
                                          du * src[1 * keff_plane + base + m] + dd * src[3 * keff_plane + base + m]);
                acc = c_add(acc, c_mul(drm, Ai[m * ne + l]));
              }
              if (r_idx == 0)
                a0 = acc;
              else
                a1 = acc;
            }
            q0[l] = a0;
            q1[l] = a1;
          }
          __syncthreads();
          for (std::size_t ml = threadIdx.x; ml < nn; ml += blockDim.x) {
            const std::size_t m = ml / ne, l = ml % ne;
            const Cplx64 c0 = Ai[m * ne + rows[0]];
            const Cplx64 c1 = Ai[m * ne + rows[1]];
            const Cplx64 w0 = c_add(c_mul(c0, s_Minv[0]), c_mul(c1, s_Minv[2]));
            const Cplx64 w1 = c_add(c_mul(c0, s_Minv[1]), c_mul(c1, s_Minv[3]));
            Ao[ml] = c_sub(Ai[ml], c_add(c_mul(w0, q0[l]), c_mul(w1, q1[l])));
          }
          __syncthreads();
        }
      }
    }

    if (s_need_recomp) {
      for (std::size_t k = 0; k < Keff; ++k) {
        for (std::size_t ij = threadIdx.x; ij < nn; ij += blockDim.x) {
          const std::size_t i = ij / ne;
          const std::size_t p = k * nn + ij;
          const double ur = src[0 * keff_plane + p], ui = src[1 * keff_plane + p];
          const double dr = src[2 * keff_plane + p], di = src[3 * keff_plane + p];
          if (!continuous_spin) {
            const double cu = 0.5 * (1.0 + sp_prop[i]), cd = 0.5 * (1.0 - sp_prop[i]);
            A_loc[ij] = c_make(cu * ur + cd * dr, cu * ui + cd * di);
          } else {
            double sn = 0.0, cs = 0.0;
            sincos(sp_prop[i], &sn, &cs);
            A_loc[ij] = c_make(cs * ur - sn * ui + cs * dr + sn * di, cs * ui + sn * ur + cs * di - sn * dr);
          }
        }
        __syncthreads();
        Cplx64 ph;
        double la = 0.0;
        bool sing = false;
        block_complex_slogdet_inv_dev(ne, use_woodbury, A_loc, W_loc, s_mag2, s_row, ph, la, sing,
                                      use_woodbury ? (inv_new + k * nn) : nullptr);
        if (threadIdx.x == 0) {
          ph_new[k] = ph;
          ld_new[k] = sing ? (-1.0 / 0.0) : la;
        }
        __syncthreads();
      }
    }

    if (threadIdx.x == 0) {
      double max_ld = -1.0 / 0.0;
      for (std::size_t k = 0; k < Keff; ++k) {
        if (isfinite(ld_new[k]) && ld_new[k] > max_ld)
          max_ld = ld_new[k];
      }
      double lp2 = -1.0 / 0.0;
      if (isfinite(max_ld)) {
        Cplx64 Z = c_make(0.0, 0.0);
        for (std::size_t k = 0; k < Keff; ++k) {
          if (isfinite(ld_new[k]))
            Z = c_add(Z, c_scale(exp(ld_new[k] - max_ld), ph_new[k]));
        }
        const double mag = c_abs(Z);
        if (mag > 0.0) {
          const double j2 =
              eval_jastrow_dev_inline<T>(ne, jas_kind, spatial_cusp, a_anti, a_par, a_iso, R_b_d + b * 3 * ne, sp_prop);
          lp2 = 2.0 * (log(mag) + max_ld + j2 + snuc_b[b]);
        }
      }
      const double lpc = lp_cur_inout[b];
      const double diff = isfinite(lpc) ? (lp2 - lpc) : (isfinite(lp2) ? (1.0 / 0.0) : (-1.0 / 0.0));
      const double dc = fmin(fmax(diff, -500.0), 500.0);
      const bool acc = continuous_spin ? (log(s_u_acc) < diff) : (s_u_acc < (1.0 / (1.0 + exp(-dc))));
      s_accept = acc ? 1 : 0;
      if (acc) {
        for (std::size_t i = 0; i < ne; ++i)
          sp_cur[i] = sp_prop[i];
        lp_cur_inout[b] = lp2;
        if (use_woodbury) {
          for (std::size_t k = 0; k < Keff; ++k) {
            ph_cur[k] = ph_new[k];
            ld_cur[k] = ld_new[k];
          }
        }
        atomicAdd(spin_accept_cnt_inout, 1ULL);
      }
    }
    __syncthreads();
    if (s_accept && use_woodbury) {
      for (std::size_t idx = threadIdx.x; idx < keff_plane; idx += blockDim.x) {
        inv_cur[idx] = inv_new[idx];
      }
      __syncthreads();
    }
  }
}

__global__ void propose_generic_spin_move_kernel(std::size_t B,
                                                 std::size_t ne,
                                                 bool continuous_spin,
                                                 std::uint64_t seed,
                                                 std::uint64_t step_tag,
                                                 const double* sp_cur,
                                                 double* sp_prop_out) {
  const std::size_t b = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (b >= B)
    return;
  DevRng64 rng(seed ^ 0x33773377ULL, step_tag * 1000003ULL + b + 1ULL);
  for (std::size_t i = 0; i < ne; ++i)
    sp_prop_out[b * ne + i] = sp_cur[b * ne + i];
  const std::size_t idx_i = static_cast<std::size_t>(rng.next_u64() % ne);
  if (continuous_spin) {
    sp_prop_out[b * ne + idx_i] = kTwoPi * rng.next_uniform();
  } else if (ne == 1 || (rng.next_u64() & 1ULL) != 0ULL) {
    sp_prop_out[b * ne + idx_i] = -sp_cur[b * ne + idx_i];
  } else {
    const std::size_t off = 1 + static_cast<std::size_t>(rng.next_u64() % (ne - 1));
    const std::size_t idx_j = (idx_i + off) % ne;
    sp_prop_out[b * ne + idx_i] = sp_cur[b * ne + idx_j];
    sp_prop_out[b * ne + idx_j] = sp_cur[b * ne + idx_i];
  }
}

__global__ void accept_generic_spin_move_kernel(std::size_t B,
                                                std::size_t ne,
                                                std::uint64_t seed,
                                                std::uint64_t step_tag,
                                                const double* sp_prop,
                                                const double* la_prop,
                                                double* sp_cur_inout,
                                                double* lp_cur_inout,
                                                unsigned long long* spin_accept_cnt) {
  const std::size_t b = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (b >= B)
    return;
  DevRng64 rng(seed ^ 0x99889988ULL, step_tag * 1000003ULL + b + 1ULL);
  const double lpc = lp_cur_inout[b];
  const double lpp = isfinite(la_prop[b]) ? (2.0 * la_prop[b]) : (-1.0 / 0.0);
  const double diff = isfinite(lpc) ? (lpp - lpc) : (isfinite(lpp) ? (1.0 / 0.0) : (-1.0 / 0.0));
  if (log(fmax(rng.next_uniform(), 1.0e-300)) < diff) {
    for (std::size_t i = 0; i < ne; ++i)
      sp_cur_inout[b * ne + i] = sp_prop[b * ne + i];
    lp_cur_inout[b] = lpp;
    atomicAdd(spin_accept_cnt, 1ULL);
  }
}

__global__ void scale_double_vec_kernel(double alpha, const double* src, double* dst, std::size_t n) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < n)
    dst[idx] = isfinite(src[idx]) ? (alpha * src[idx]) : (-1.0 / 0.0);
}

}  // namespace

template <typename T>
GpuSpinorSampler<T>::GpuSpinorSampler(CudaContext& ctx,
                                      const SystemSpec& sys,
                                      const net::SpinorMcmcConfig& cfg,
                                      double adapt_frequency,
                                      double target_pmove)
    : sys_(sys), cfg_(cfg), move_width_(cfg.move_width), adapt_freq_(adapt_frequency), target_pmove_(target_pmove) {
  const auto at = sys_.atom_coords_tensor();
  if (!at.empty()) {
    d_atoms_f64_.upload(at.data(), at.size(), ctx.stream());
    ctx.synchronize();
  }
}

template <typename T>
GpuSpinorSamplerStats GpuSpinorSampler<T>::step_spinor(CudaContext& ctx,
                                                       const GpuSpinorWavefunction<T>& wf,
                                                       std::size_t B,
                                                       T* d_R_inout,
                                                       double* d_spins_inout,
                                                       std::uint64_t base_seed,
                                                       std::uint64_t step_idx,
                                                       bool allow_width_adapt) {
  GpuSpinorSamplerStats st;
  st.move_width = move_width_;
  if (B == 0 || cfg_.steps <= 0)
    return st;

  DeviceArenaScope scope(ctx.arena());
  const std::size_t ne = sys_.num_electrons();
  const std::size_t na = sys_.num_atoms();
  const std::size_t D = 3 * ne;
  const std::size_t Keff = wf.effective_determinants();
  const std::size_t nn = ne * ne;
  const std::size_t keff_plane = Keff * nn;
  const bool scale_nuc = cfg_.scale_by_nuclear_distance && (na > 0);
  const bool continuous = wf.is_continuous_spin();
  const bool has_spec = wf.has_spin_free_components();
  const bool do_marg = cfg_.marginalize_spins && has_spec && !continuous && (ne >= 1) &&
                       (static_cast<int>(ne) <= cfg_.marginal_spin_max_electrons) && (ne <= 12);
  const int n_flips = cfg_.spin_sampling ? ((cfg_.spin_flips > 0) ? cfg_.spin_flips : 1) : 0;

  const auto& jm = wf.ref_cpu_wavefunction().jas_meta();
  int jas_kind = 0;
  if (jm.kind == net::JastrowKind::kSimpleEE)
    jas_kind = 1;
  else if (jm.kind == net::JastrowKind::kSpatialEE)
    jas_kind = 2;

  unsigned long long* d_acc = ctx.arena().alloc<unsigned long long>(2);
  FERMINET_CUDA_CHECK(cudaMemsetAsync(d_acc, 0, 2 * sizeof(unsigned long long), ctx.stream()));

  T* d_R_prop = ctx.arena().alloc<T>(B * D);
  double* d_lq_diff = ctx.arena().alloc<double>(B);
  double* d_lp_cur = ctx.arena().alloc<double>(B);
  double* d_lp_prop = ctx.arena().alloc<double>(B);

  const unsigned int b_blk = static_cast<unsigned int>((B + 255) / 256);

  if (do_marg) {
    const std::size_t n_cfg = (std::size_t{1} << ne);
    double* d_comp_cur = ctx.arena().alloc<double>(B * 4 * keff_plane);
    double* d_comp_prop = ctx.arena().alloc<double>(B * 4 * keff_plane);
    double* d_snuc_cur = ctx.arena().alloc<double>(B);
    double* d_snuc_prop = ctx.arena().alloc<double>(B);
    double* d_lp_all_cur = ctx.arena().alloc<double>(B * n_cfg);
    double* d_lp_all_prop = ctx.arena().alloc<double>(B * n_cfg);

    const std::size_t smem_keff = Keff * (sizeof(Cplx64) + sizeof(double));
    wf.eval_spinor_components_batch(ctx, B, d_R_inout, nullptr, d_comp_cur);
    wf.eval_spinor_singularity_batch(ctx, B, d_R_inout, nullptr, d_snuc_cur, nullptr, nullptr);
    eval_marginalized_lp_from_comp_kernel<T><<<static_cast<unsigned int>(B * n_cfg), 256, smem_keff, ctx.stream()>>>(
        B, n_cfg, Keff, ne, jas_kind, jm.spatial_cusp, jm.off_ee_anti, jm.off_ee_par, jm.off_ee_iso, wf.d_params(),
        d_R_inout, d_comp_cur, d_snuc_cur, d_lp_all_cur);
    FERMINET_CUDA_LAUNCH_CHECK();
    reduce_lse_marg_lp_kernel<<<b_blk, 256, 0, ctx.stream()>>>(B, n_cfg, d_lp_all_cur, d_lp_cur);
    FERMINET_CUDA_LAUNCH_CHECK();

    for (int s = 0; s < cfg_.steps; ++s) {
      const std::uint64_t tag = step_idx * 1024ULL + static_cast<std::uint64_t>(s);
      propose_spatial_rwmh_kernel<T><<<b_blk, 256, 0, ctx.stream()>>>(
          B, ne, na, scale_nuc, move_width_, base_seed, tag, d_atoms_f64_.data(), d_R_inout, d_R_prop, d_lq_diff);
      FERMINET_CUDA_LAUNCH_CHECK();
      wf.eval_spinor_components_batch(ctx, B, d_R_prop, nullptr, d_comp_prop);
      wf.eval_spinor_singularity_batch(ctx, B, d_R_prop, nullptr, d_snuc_prop, nullptr, nullptr);
      eval_marginalized_lp_from_comp_kernel<T><<<static_cast<unsigned int>(B * n_cfg), 256, smem_keff, ctx.stream()>>>(
          B, n_cfg, Keff, ne, jas_kind, jm.spatial_cusp, jm.off_ee_anti, jm.off_ee_par, jm.off_ee_iso, wf.d_params(),
          d_R_prop, d_comp_prop, d_snuc_prop, d_lp_all_prop);
      FERMINET_CUDA_LAUNCH_CHECK();
      reduce_lse_marg_lp_kernel<<<b_blk, 256, 0, ctx.stream()>>>(B, n_cfg, d_lp_all_prop, d_lp_prop);
      FERMINET_CUDA_LAUNCH_CHECK();
      accept_spatial_rwmh_kernel<T><<<b_blk, 256, 0, ctx.stream()>>>(
          B, D, 0, n_cfg, base_seed, tag, d_lq_diff, d_R_prop, d_lp_prop, nullptr, nullptr, d_lp_all_prop, d_R_inout,
          d_lp_cur, nullptr, nullptr, d_lp_all_cur, d_acc);
      FERMINET_CUDA_LAUNCH_CHECK();
    }

    sample_categorical_spins_kernel<<<b_blk, 256, 0, ctx.stream()>>>(B, n_cfg, ne, base_seed, step_idx, d_lp_all_cur,
                                                                     d_spins_inout);
    FERMINET_CUDA_LAUNCH_CHECK();
  } else if (has_spec) {
    double* d_comp_cur = ctx.arena().alloc<double>(B * 4 * keff_plane);
    double* d_comp_prop = ctx.arena().alloc<double>(B * 4 * keff_plane);
    double* d_snuc_cur = ctx.arena().alloc<double>(B);
    double* d_snuc_prop = ctx.arena().alloc<double>(B);
    const std::size_t lp_work_sz = ((ne > 16) ? (B * 2 * nn) : 0) + ((Keff > 64) ? (B * 2 * Keff) : 0);
    Cplx64* d_lp_work = (lp_work_sz > 0) ? ctx.arena().alloc<Cplx64>(lp_work_sz) : nullptr;
    const std::size_t stride_w = 2 * keff_plane + 4 * nn + 4 * Keff + 4 * ne;
    Cplx64* d_inv_work = (n_flips > 0) ? ctx.arena().alloc<Cplx64>(B * stride_w) : nullptr;

    wf.eval_spinor_components_batch(ctx, B, d_R_inout, nullptr, d_comp_cur);
    wf.eval_spinor_singularity_batch(ctx, B, d_R_inout, nullptr, d_snuc_cur, nullptr, nullptr);
    eval_lp_from_comp_kernel<T><<<static_cast<unsigned int>(B), 256, 0, ctx.stream()>>>(
        B, Keff, ne, continuous, jas_kind, jm.spatial_cusp, jm.off_ee_anti, jm.off_ee_par, jm.off_ee_iso, wf.d_params(),
        d_R_inout, d_comp_cur, d_snuc_cur, d_spins_inout, d_lp_work, d_lp_cur);
    FERMINET_CUDA_LAUNCH_CHECK();

    for (int s = 0; s < cfg_.steps; ++s) {
      const std::uint64_t tag = step_idx * 1024ULL + static_cast<std::uint64_t>(s);
      propose_spatial_rwmh_kernel<T><<<b_blk, 256, 0, ctx.stream()>>>(
          B, ne, na, scale_nuc, move_width_, base_seed, tag, d_atoms_f64_.data(), d_R_inout, d_R_prop, d_lq_diff);
      FERMINET_CUDA_LAUNCH_CHECK();
      wf.eval_spinor_components_batch(ctx, B, d_R_prop, nullptr, d_comp_prop);
      wf.eval_spinor_singularity_batch(ctx, B, d_R_prop, nullptr, d_snuc_prop, nullptr, nullptr);
      eval_lp_from_comp_kernel<T><<<static_cast<unsigned int>(B), 256, 0, ctx.stream()>>>(
          B, Keff, ne, continuous, jas_kind, jm.spatial_cusp, jm.off_ee_anti, jm.off_ee_par, jm.off_ee_iso,
          wf.d_params(), d_R_prop, d_comp_prop, d_snuc_prop, d_spins_inout, d_lp_work, d_lp_prop);
      FERMINET_CUDA_LAUNCH_CHECK();
      accept_spatial_rwmh_kernel<T><<<b_blk, 256, 0, ctx.stream()>>>(
          B, D, 4 * keff_plane, 0, base_seed, tag, d_lq_diff, d_R_prop, d_lp_prop, d_comp_prop, d_snuc_prop, nullptr,
          d_R_inout, d_lp_cur, d_comp_cur, d_snuc_cur, nullptr, d_acc);
      FERMINET_CUDA_LAUNCH_CHECK();

      if (n_flips > 0) {
        spin_woodbury_mcmc_kernel<T><<<static_cast<unsigned int>(B), 256, 0, ctx.stream()>>>(
            B, Keff, ne, n_flips, continuous, jas_kind, jm.spatial_cusp, jm.off_ee_anti, jm.off_ee_par, jm.off_ee_iso,
            base_seed, tag, wf.d_params(), d_R_inout, d_comp_cur, d_snuc_cur, d_inv_work, d_spins_inout, d_lp_cur,
            d_acc + 1);
        FERMINET_CUDA_LAUNCH_CHECK();
      }
    }
  } else {
    double* d_la = ctx.arena().alloc<double>(B);
    double* d_sp_prop = (n_flips > 0) ? ctx.arena().alloc<double>(B * ne) : nullptr;
    wf.eval_log_psi_with_spins_fp64_batch(ctx, B, d_R_inout, d_spins_inout, nullptr, d_la);
    scale_double_vec_kernel<<<b_blk, 256, 0, ctx.stream()>>>(2.0, d_la, d_lp_cur, B);
    FERMINET_CUDA_LAUNCH_CHECK();

    for (int s = 0; s < cfg_.steps; ++s) {
      const std::uint64_t tag = step_idx * 1024ULL + static_cast<std::uint64_t>(s);
      propose_spatial_rwmh_kernel<T><<<b_blk, 256, 0, ctx.stream()>>>(
          B, ne, na, scale_nuc, move_width_, base_seed, tag, d_atoms_f64_.data(), d_R_inout, d_R_prop, d_lq_diff);
      FERMINET_CUDA_LAUNCH_CHECK();
      wf.eval_log_psi_with_spins_fp64_batch(ctx, B, d_R_prop, d_spins_inout, nullptr, d_la);
      scale_double_vec_kernel<<<b_blk, 256, 0, ctx.stream()>>>(2.0, d_la, d_lp_prop, B);
      FERMINET_CUDA_LAUNCH_CHECK();
      accept_spatial_rwmh_kernel<T><<<b_blk, 256, 0, ctx.stream()>>>(B, D, 0, 0, base_seed, tag, d_lq_diff, d_R_prop,
                                                                     d_lp_prop, nullptr, nullptr, nullptr, d_R_inout,
                                                                     d_lp_cur, nullptr, nullptr, nullptr, d_acc);
      FERMINET_CUDA_LAUNCH_CHECK();

      for (int fl = 0; fl < n_flips; ++fl) {
        const std::uint64_t ftag = tag * 32ULL + static_cast<std::uint64_t>(fl);
        propose_generic_spin_move_kernel<<<b_blk, 256, 0, ctx.stream()>>>(B, ne, continuous, base_seed, ftag,
                                                                          d_spins_inout, d_sp_prop);
        FERMINET_CUDA_LAUNCH_CHECK();
        wf.eval_log_psi_with_spins_fp64_batch(ctx, B, d_R_inout, d_sp_prop, nullptr, d_la);
        accept_generic_spin_move_kernel<<<b_blk, 256, 0, ctx.stream()>>>(B, ne, base_seed, ftag, d_sp_prop, d_la,
                                                                         d_spins_inout, d_lp_cur, d_acc + 1);
        FERMINET_CUDA_LAUNCH_CHECK();
      }
    }
  }

  unsigned long long h_acc[2]{0ULL, 0ULL};
  FERMINET_CUDA_CHECK(
      cudaMemcpyAsync(h_acc, d_acc, 2 * sizeof(unsigned long long), cudaMemcpyDeviceToHost, ctx.stream()));
  ctx.synchronize();

  st.pmove = static_cast<double>(h_acc[0]) / static_cast<double>(B * static_cast<std::size_t>(cfg_.steps));
  if (do_marg) {
    st.spin_pmove = 1.0;
  } else if (n_flips > 0) {
    st.spin_pmove =
        static_cast<double>(h_acc[1]) / static_cast<double>(B * static_cast<std::size_t>(cfg_.steps * n_flips));
  }

  if (allow_width_adapt && adapt_freq_ > 0.0) {
    pmove_sum_ += st.pmove;
    pmove_cnt_ += 1;
    if (static_cast<double>(pmove_cnt_) >= adapt_freq_) {
      const double avg = pmove_sum_ / static_cast<double>(pmove_cnt_);
      if (avg > target_pmove_ + 0.05)
        move_width_ *= 1.1;
      else if (avg < target_pmove_ - 0.05)
        move_width_ /= 1.1;
      pmove_sum_ = 0.0;
      pmove_cnt_ = 0;
    }
  }
  st.move_width = move_width_;
  return st;
}

template <typename T>
GpuSpinorSamplerStats GpuSpinorSampler<T>::step_ghf_reference(CudaContext& ctx,
                                                              const GpuSpinorGhfTarget<T>& ghf_target,
                                                              bool continuous_spin,
                                                              std::size_t B,
                                                              T* d_R_inout,
                                                              double* d_spins_inout,
                                                              std::uint64_t base_seed,
                                                              std::uint64_t step_idx) {
  GpuSpinorSamplerStats st;
  st.move_width = move_width_;
  if (B == 0 || cfg_.steps <= 0 || !ghf_target.valid())
    return st;

  DeviceArenaScope scope(ctx.arena());
  const std::size_t ne = sys_.num_electrons();
  const std::size_t na = sys_.num_atoms();
  const std::size_t D = 3 * ne;
  const bool scale_nuc = cfg_.scale_by_nuclear_distance && (na > 0);
  const int n_flips = cfg_.spin_sampling ? ((cfg_.spin_flips > 0) ? cfg_.spin_flips : 1) : 0;

  unsigned long long* d_acc = ctx.arena().alloc<unsigned long long>(2);
  FERMINET_CUDA_CHECK(cudaMemsetAsync(d_acc, 0, 2 * sizeof(unsigned long long), ctx.stream()));

  T* d_R_prop = ctx.arena().alloc<T>(B * D);
  double* d_lq_diff = ctx.arena().alloc<double>(B);
  double* d_la = ctx.arena().alloc<double>(B);
  double* d_lp_cur = ctx.arena().alloc<double>(B);
  double* d_lp_prop = ctx.arena().alloc<double>(B);
  double* d_sp_prop = (n_flips > 0) ? ctx.arena().alloc<double>(B * ne) : nullptr;
  const unsigned int b_blk = static_cast<unsigned int>((B + 255) / 256);

  ghf_target.eval_target_and_slogdet_batch(ctx, B, d_R_inout, d_spins_inout, continuous_spin, nullptr, nullptr, nullptr,
                                           d_la);
  scale_double_vec_kernel<<<b_blk, 256, 0, ctx.stream()>>>(2.0, d_la, d_lp_cur, B);
  FERMINET_CUDA_LAUNCH_CHECK();

  for (int s = 0; s < cfg_.steps; ++s) {
    const std::uint64_t tag = step_idx * 1024ULL + static_cast<std::uint64_t>(s);
    propose_spatial_rwmh_kernel<T><<<b_blk, 256, 0, ctx.stream()>>>(
        B, ne, na, scale_nuc, move_width_, base_seed, tag, d_atoms_f64_.data(), d_R_inout, d_R_prop, d_lq_diff);
    FERMINET_CUDA_LAUNCH_CHECK();
    ghf_target.eval_target_and_slogdet_batch(ctx, B, d_R_prop, d_spins_inout, continuous_spin, nullptr, nullptr,
                                             nullptr, d_la);
    scale_double_vec_kernel<<<b_blk, 256, 0, ctx.stream()>>>(2.0, d_la, d_lp_prop, B);
    FERMINET_CUDA_LAUNCH_CHECK();
    accept_spatial_rwmh_kernel<T><<<b_blk, 256, 0, ctx.stream()>>>(B, D, 0, 0, base_seed, tag, d_lq_diff, d_R_prop,
                                                                   d_lp_prop, nullptr, nullptr, nullptr, d_R_inout,
                                                                   d_lp_cur, nullptr, nullptr, nullptr, d_acc);
    FERMINET_CUDA_LAUNCH_CHECK();

    for (int fl = 0; fl < n_flips; ++fl) {
      const std::uint64_t ftag = tag * 32ULL + static_cast<std::uint64_t>(fl);
      propose_generic_spin_move_kernel<<<b_blk, 256, 0, ctx.stream()>>>(B, ne, continuous_spin, base_seed, ftag,
                                                                        d_spins_inout, d_sp_prop);
      FERMINET_CUDA_LAUNCH_CHECK();
      ghf_target.eval_target_and_slogdet_batch(ctx, B, d_R_inout, d_sp_prop, continuous_spin, nullptr, nullptr, nullptr,
                                               d_la);
      accept_generic_spin_move_kernel<<<b_blk, 256, 0, ctx.stream()>>>(B, ne, base_seed, ftag, d_sp_prop, d_la,
                                                                       d_spins_inout, d_lp_cur, d_acc + 1);
      FERMINET_CUDA_LAUNCH_CHECK();
    }
  }

  unsigned long long h_acc[2]{0ULL, 0ULL};
  FERMINET_CUDA_CHECK(
      cudaMemcpyAsync(h_acc, d_acc, 2 * sizeof(unsigned long long), cudaMemcpyDeviceToHost, ctx.stream()));
  ctx.synchronize();
  st.pmove = static_cast<double>(h_acc[0]) / static_cast<double>(B * static_cast<std::size_t>(cfg_.steps));
  if (n_flips > 0) {
    st.spin_pmove =
        static_cast<double>(h_acc[1]) / static_cast<double>(B * static_cast<std::size_t>(cfg_.steps * n_flips));
  }
  return st;
}

template class GpuSpinorSampler<float>;
template class GpuSpinorSampler<double>;

// =============================================================================
// 4. GpuRelativisticEngine<T>: ZORA-SOC, `SO-ECP`, `BP-SO-2e` & Observables
// =============================================================================

namespace {

__global__ void unscale_jac_by_sqrt_k_kernel(std::size_t B_c,
                                             std::size_t D,
                                             std::size_t four_knn,
                                             const double* k_b_ne,
                                             const double* jac_y,
                                             double* d_comp_dx_out) {
  const std::size_t total = B_c * D * four_knn;
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total)
    return;
  const std::size_t cd = (idx / four_knn);
  const std::size_t b = cd / D;
  const std::size_t c = cd % D;
  const std::size_t ne = D / 3;
  const double inv_sq = rsqrt(fmax(k_b_ne[b * ne + (c / 3)], 1.0e-300));
  d_comp_dx_out[idx] = jac_y[idx] * inv_sq;
}

/// Core 1-pass Sherman-Morrison discrete-spin ZORA + ZORA-SOC kernel (`1` block per `(b, spin_cfg)`!):
/// Also supports writing `g_euclid [3*ne]` and optional `p_flip [ne, 3*ne]` (reused by `bp_so_2e`!).
template <typename T>
__global__ void zora_so_discrete_from_comp_kernel(
    std::size_t B_c,
    std::size_t n_cfg,  // `1` for single-spin `spins_in`, `2^ne` for marginalized
    std::size_t K,
    std::size_t ne,
    bool spin_orbit,
    bool compute_full_pflip,
    int jas_kind,
    double spatial_cusp,
    std::size_t off_anti,
    std::size_t off_par,
    std::size_t off_iso,
    const T* params,
    const T* R_c,
    const double* spins_in,
    const T* v_loc_c,
    const double* k_b_ne,
    const double* gk_b_3n,
    const double* w_b_3n,
    const double* comp_b,
    const double* jac_y_b,
    const double* d_comp_dx_b,
    const double* lap_y_b,
    const double* sing_val_b,
    const double* gs_y_b,
    const double* laps_y_b,
    Cplx64* global_scratch,  // per block: `[2*knn + 4*nn + 3*K + K*ne + 3*D + ne + D]`
    double* E_re_out,        // `[B_c * n_cfg]`
    double* E_im_out,        // `[B_c * n_cfg]`
    double* lp_out,          // `[B_c * n_cfg]` (optional)
    double* g_re_b_out,      // `[B_c * D]` (optional, written for `n_cfg == 1` or matching `spins_in`)
    double* g_im_b_out,
    Cplx64* g_cplx_out,  // `[B_c * D]` (optional, for `spin_orbit` / `bp_so_2e`)
    Cplx64* p_flip_out)  // `[B_c * ne * D]` (optional, for `bp_so_2e`)
{
  const std::size_t bm = blockIdx.x;
  if (bm >= B_c * n_cfg)
    return;
  const std::size_t b = bm / n_cfg;
  const std::size_t cfg_m = bm % n_cfg;
  const std::size_t D = 3 * ne;
  const std::size_t nn = ne * ne;
  const std::size_t knn = K * nn;

  constexpr std::size_t kMaxZoraNe = 128;
  constexpr std::size_t kMaxZoraD = 3 * kMaxZoraNe;
  __shared__ Cplx64 sm_w[16 * 32];
  __shared__ Cplx64 sm_bmat[16 * 16];
  __shared__ double s_mag2[256];
  __shared__ std::size_t s_row[256];
  __shared__ double s_spins[kMaxZoraNe];
  __shared__ double s_ds_dy[kMaxZoraD];
  __shared__ double s_ds_dx[kMaxZoraD];
  __shared__ double s_dj[kMaxZoraNe];
  __shared__ double s_laps_tot_y, s_ds_dy_sq, s_j_val;
  __shared__ int s_is_cur, s_valid;
  __shared__ double s_red_re[8], s_red_im[8];

  auto block_sum_cplx = [&](Cplx64 v) -> Cplx64 {
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    const int nw = blockDim.x >> 5;
    double vr = warp_sum_rh(v.re), vi = warp_sum_rh(v.im);
    if (lane == 0) {
      s_red_re[wid] = vr;
      s_red_im[wid] = vi;
    }
    __syncthreads();
    double tr = (threadIdx.x < static_cast<unsigned int>(nw)) ? s_red_re[threadIdx.x] : 0.0;
    double ti = (threadIdx.x < static_cast<unsigned int>(nw)) ? s_red_im[threadIdx.x] : 0.0;
    if (wid == 0) {
      tr = warp_sum_rh(tr);
      ti = warp_sum_rh(ti);
    }
    return c_make(tr, ti);
  };

  const std::size_t scratch_stride = 2 * knn + 4 * nn + 3 * K + K * ne + 3 * D + ne + D;
  Cplx64* scr = global_scratch + bm * scratch_stride;
  Cplx64* A_all = scr;
  Cplx64* inv_A = A_all + knn;
  Cplx64* W_glob = inv_A + knn;
  Cplx64* B_glob = W_glob + 2 * nn;
  Cplx64* dA_glob = B_glob + nn;
  Cplx64* alpha = dA_glob + nn;
  Cplx64* g_kc_sq_sum = alpha + K;
  Cplx64* tr_b2_k = g_kc_sq_sum + K;
  Cplx64* r_ki = tr_b2_k + K;
  Cplx64* g_det_y = r_ki + K * ne;
  Cplx64* g_tot_x = g_det_y + D;
  Cplx64* p_diag = g_tot_x + D;

  double* spins_buf = (ne <= kMaxZoraNe) ? s_spins : reinterpret_cast<double*>(p_diag + D);
  double* dj_buf = (ne <= kMaxZoraNe) ? s_dj : (spins_buf + ne);
  double* ds_dy_buf = (D <= kMaxZoraD) ? s_ds_dy : (reinterpret_cast<double*>(p_diag + D) + 2 * ne);
  double* ds_dx_buf = (D <= kMaxZoraD) ? s_ds_dx : (ds_dy_buf + D);

  Cplx64* W_loc = (ne <= 16) ? sm_w : W_glob;
  Cplx64* B_mat = (ne <= 16) ? sm_bmat : B_glob;

  const T* R_b = R_c + b * D;
  const double* k_ne = k_b_ne + b * ne;
  const double* gk_3n = gk_b_3n + b * D;
  const double* w_3n = w_b_3n + b * D;
  const double* comp = comp_b + b * 4 * knn;
  const double* jac_y = jac_y_b + b * D * 4 * knn;
  const double* d_comp_dx = d_comp_dx_b + b * D * 4 * knn;
  const double* lap_y = lap_y_b + b * 4 * knn;
  const double* gs_y = gs_y_b + b * D;
  const double v_coul = (v_loc_c != nullptr) ? static_cast<double>(v_loc_c[b]) : 0.0;

  if (threadIdx.x == 0) {
    bool match = true;
    for (std::size_t i = 0; i < ne; ++i) {
      const double sv = (n_cfg == 1) ? spins_in[b * ne + i] : ((((cfg_m >> (ne - 1 - i)) & 1U) != 0U) ? -1.0 : 1.0);
      spins_buf[i] = sv;
      if (spins_in != nullptr && fabs(sv - spins_in[b * ne + i]) > 0.5)
        match = false;
    }
    s_is_cur = (n_cfg == 1 || match) ? 1 : 0;

    // Evaluate Jastrow value, `gj_y = sqrt(K_i) * grad_i J`, `lapj_y = sum_i K_i * lap_i J`, & `dj[f]`:
    double jv = 0.0, lapj_y = 0.0;
    for (std::size_t c = 0; c < D; ++c)
      ds_dx_buf[c] = 0.0;
    for (std::size_t i = 0; i < ne; ++i)
      dj_buf[i] = 0.0;
    if (jas_kind != 0 && ne > 1) {
      const bool is_sp = (jas_kind == 2);
      const double a_iso = is_sp ? fabs(static_cast<double>(params[off_iso])) : 0.0;
      const double ap = is_sp ? a_iso : fabs(static_cast<double>(params[off_par]));
      const double aa = is_sp ? a_iso : fabs(static_cast<double>(params[off_anti]));
      const double cp = (is_sp ? spatial_cusp : 0.25) * ap * ap;
      const double ca = (is_sp ? spatial_cusp : 0.50) * aa * aa;
      for (std::size_t i = 0; i < ne; ++i) {
        for (std::size_t j = i + 1; j < ne; ++j) {
          const double dx = static_cast<double>(R_b[3 * i + 0]) - static_cast<double>(R_b[3 * j + 0]);
          const double dy = static_cast<double>(R_b[3 * i + 1]) - static_cast<double>(R_b[3 * j + 1]);
          const double dz = static_cast<double>(R_b[3 * i + 2]) - static_cast<double>(R_b[3 * j + 2]);
          const double r = sqrt(dx * dx + dy * dy + dz * dz);
          const double sp_ij = is_sp ? 1.0 : (spins_buf[i] * spins_buf[j]);
          const double wp = is_sp ? 1.0 : (0.5 * (1.0 + sp_ij));
          const double wa = is_sp ? 0.0 : (0.5 * (1.0 - sp_ij));
          const double ip = 1.0 / (ap + r), ia = 1.0 / (aa + r);
          jv += -wp * cp * ip - wa * ca * ia;
          if (!is_sp) {
            const double u_diff = (-cp * ip) - (-ca * ia);
            dj_buf[i] += (-sp_ij) * u_diff;
            dj_buf[j] += (-sp_ij) * u_diff;
          }
          if (r > 1.0e-30) {
            const double u1 = wp * cp * ip * ip + wa * ca * ia * ia;
            const double u2 = -2.0 * (wp * cp * ip * ip * ip + wa * ca * ia * ia * ia);
            const double inv_r = 1.0 / r;
            const double gx = u1 * dx * inv_r, gy = u1 * dy * inv_r, gz = u1 * dz * inv_r;
            ds_dx_buf[3 * i + 0] += gx;
            ds_dx_buf[3 * i + 1] += gy;
            ds_dx_buf[3 * i + 2] += gz;
            ds_dx_buf[3 * j + 0] -= gx;
            ds_dx_buf[3 * j + 1] -= gy;
            ds_dx_buf[3 * j + 2] -= gz;
            // Isotropic `M_ij = (K_i + K_j) * I_3`:
            const double kij = k_ne[i] + k_ne[j];
            lapj_y += kij * (u2 + 2.0 * u1 * inv_r);
          }
        }
      }
    }
    s_j_val = jv;
    s_laps_tot_y = lapj_y + laps_y_b[b];
    double dsq = 0.0;
    for (std::size_t c = 0; c < D; ++c) {
      const double sqk = sqrt(fmax(k_ne[c / 3], 1.0e-300));
      const double dy_c = ds_dx_buf[c] * sqk + gs_y[c];
      ds_dy_buf[c] = dy_c;
      ds_dx_buf[c] = dy_c / sqk;
      dsq += dy_c * dy_c;
    }
    s_ds_dy_sq = dsq;
  }
  __syncthreads();

  auto get_sp = [&](std::size_t i) -> double { return spins_buf[i]; };

  // Assemble `A_all [K, ne, ne]` and invert all `K` determinants:
  for (std::size_t k = 0; k < K; ++k) {
    for (std::size_t ij = threadIdx.x; ij < nn; ij += blockDim.x) {
      const std::size_t i = ij / ne;
      const std::size_t idx = k * nn + ij;
      const double s_i = get_sp(i);
      const double cu = 0.5 * (1.0 + s_i), cd = 0.5 * (1.0 - s_i);
      A_all[idx] = c_make(cu * comp[0 * knn + idx] + cd * comp[2 * knn + idx],
                          cu * comp[1 * knn + idx] + cd * comp[3 * knn + idx]);
    }
    __syncthreads();
    Cplx64 ph;
    double la = 0.0;
    bool sing = false;
    block_complex_slogdet_inv_dev(ne, true, A_all + k * nn, W_loc, s_mag2, s_row, ph, la, sing, inv_A + k * nn);
    if (threadIdx.x == 0) {
      alpha[k] = sing ? c_make(0.0, 0.0) : ph;
      g_kc_sq_sum[k] = c_make(sing ? (-1.0 / 0.0) : la, 0.0);  // stash `la_k` temporarily
    }
    __syncthreads();
  }

  if (threadIdx.x == 0) {
    double max_ld = -1.0 / 0.0;
    for (std::size_t k = 0; k < K; ++k) {
      if (isfinite(g_kc_sq_sum[k].re) && g_kc_sq_sum[k].re > max_ld)
        max_ld = g_kc_sq_sum[k].re;
    }
    s_valid = 0;
    if (isfinite(max_ld)) {
      Cplx64 Z = c_make(0.0, 0.0);
      for (std::size_t k = 0; k < K; ++k) {
        if (isfinite(g_kc_sq_sum[k].re)) {
          alpha[k] = c_scale(exp(g_kc_sq_sum[k].re - max_ld), alpha[k]);
          Z = c_add(Z, alpha[k]);
        } else {
          alpha[k] = c_make(0.0, 0.0);
        }
      }
      const double mag = c_abs(Z);
      if (mag > 0.0) {
        s_valid = 1;
        for (std::size_t k = 0; k < K; ++k)
          alpha[k] = c_div(alpha[k], Z);
        if (lp_out != nullptr) {
          lp_out[bm] = 2.0 * (log(mag) + max_ld + s_j_val + sing_val_b[b]);
        }
      }
    }
    if (!s_valid) {
      if (lp_out != nullptr)
        lp_out[bm] = -1.0 / 0.0;
      if (E_re_out != nullptr)
        E_re_out[bm] = v_coul;
      if (E_im_out != nullptr)
        E_im_out[bm] = 0.0;
    }
    for (std::size_t k = 0; k < K; ++k) {
      g_kc_sq_sum[k] = c_make(0.0, 0.0);
      tr_b2_k[k] = c_make(0.0, 0.0);
    }
  }
  __syncthreads();
  if (!s_valid) {
    if (s_is_cur) {
      for (std::size_t c = threadIdx.x; c < D; c += blockDim.x) {
        if (g_re_b_out != nullptr)
          g_re_b_out[b * D + c] = 0.0;
        if (g_im_b_out != nullptr)
          g_im_b_out[b * D + c] = 0.0;
      }
    }
    if (g_cplx_out != nullptr && n_cfg == 1) {
      for (std::size_t c = threadIdx.x; c < D; c += blockDim.x) {
        g_cplx_out[b * D + c] = c_make(0.0, 0.0);
      }
    }
    if (compute_full_pflip && p_flip_out != nullptr) {
      for (std::size_t idx = threadIdx.x; idx < ne * D; idx += blockDim.x) {
        p_flip_out[b * ne * D + idx] = c_make(0.0, 0.0);
      }
    }
    return;
  }

  for (std::size_t c = threadIdx.x; c < D; c += blockDim.x) {
    g_det_y[c] = c_make(0.0, 0.0);
    p_diag[c] = c_make(0.0, 0.0);
  }
  if (compute_full_pflip && p_flip_out != nullptr) {
    for (std::size_t idx = threadIdx.x; idx < ne * D; idx += blockDim.x) {
      p_flip_out[b * ne * D + idx] = c_make(0.0, 0.0);
    }
  }
  __syncthreads();

  // Compute `r_{k, i} = sum_m A_tilde[k, i, m] * inv_A[k, m, i]` when `spin_orbit || compute_full_pflip`:
  if (spin_orbit || compute_full_pflip) {
    for (std::size_t ki = threadIdx.x; ki < K * ne; ki += blockDim.x) {
      const std::size_t k = ki / ne, i = ki % ne;
      const double s_i = get_sp(i);
      const double cu_f = 0.5 * (1.0 - s_i), cd_f = 0.5 * (1.0 + s_i);
      Cplx64 acc = c_make(0.0, 0.0);
      for (std::size_t m = 0; m < ne; ++m) {
        const std::size_t idx = (k * ne + i) * ne + m;
        const Cplx64 at = c_make(cu_f * comp[0 * knn + idx] + cd_f * comp[2 * knn + idx],
                                 cu_f * comp[1 * knn + idx] + cd_f * comp[3 * knn + idx]);
        acc = c_add(acc, c_mul(at, inv_A[(k * ne + m) * ne + i]));
      }
      r_ki[ki] = acc;
    }
    __syncthreads();
  }

  // Kinetic `g_det_y`, `g_kc^2`, `Tr(B_y^2)` AND Sherman-Morrison `p_diag` / `p_flip`:
  // Notice `B_x = B_y / sqrt(K_{c/3})`!! That means `B_mat` from `jac_y` divided by `sqrt(K_{c/3})`
  // IS `B_x = inv_k * dA_dx`!! We compute `B_mat` ONCE per `(c, k)` for BOTH ZORA kinetic AND ZORA-SOC!
  for (std::size_t c = 0; c < D; ++c) {
    const std::size_t e_c = c / 3;
    const double inv_sqk = rsqrt(fmax(k_ne[e_c], 1.0e-300));
    const double* j_y = jac_y + c * 4 * knn;
    const double* j_x = d_comp_dx + c * 4 * knn;

    for (std::size_t k = 0; k < K; ++k) {
      const Cplx64 ak = alpha[k];
      if (ak.re == 0.0 && ak.im == 0.0)
        continue;
      const Cplx64* inv_k = inv_A + k * nn;

      // `B_mat[m, n] = sum_j inv_k[m, j] * dA_y[j, n]`:
      for (std::size_t mn = threadIdx.x; mn < nn; mn += blockDim.x) {
        const std::size_t m = mn / ne, n = mn % ne;
        Cplx64 acc = c_make(0.0, 0.0);
        for (std::size_t j = 0; j < ne; ++j) {
          const double s_j = get_sp(j);
          const double cu = 0.5 * (1.0 + s_j), cd = 0.5 * (1.0 - s_j);
          const std::size_t idx = (k * ne + j) * ne + n;
          const Cplx64 day = c_make(cu * j_y[0 * knn + idx] + cd * j_y[2 * knn + idx],
                                    cu * j_y[1 * knn + idx] + cd * j_y[3 * knn + idx]);
          acc = c_add(acc, c_mul(inv_k[m * ne + j], day));
        }
        B_mat[mn] = acc;
      }
      __syncthreads();

      Cplx64 loc_tr = c_make(0.0), loc_tb2 = c_make(0.0);
      for (std::size_t mn = threadIdx.x; mn < nn; mn += blockDim.x) {
        const std::size_t m = mn / ne, n = mn % ne;
        if (m == n)
          loc_tr = c_add(loc_tr, B_mat[mn]);
        loc_tb2 = c_add(loc_tb2, c_mul(B_mat[mn], B_mat[n * ne + m]));
      }
      const Cplx64 g_kc_y = block_sum_cplx(loc_tr);
      __syncthreads();
      const Cplx64 tb2_y = block_sum_cplx(loc_tb2);
      if (threadIdx.x == 0) {
        g_det_y[c] = c_add(g_det_y[c], c_mul(ak, g_kc_y));
        g_kc_sq_sum[k] = c_add(g_kc_sq_sum[k], c_mul(g_kc_y, g_kc_y));
        tr_b2_k[k] = c_add(tr_b2_k[k], tb2_y);
      }
      __syncthreads();

      if (spin_orbit || compute_full_pflip) {
        const Cplx64 g_kc_x = c_scale(inv_sqk, g_kc_y);
        const std::size_t f_beg = compute_full_pflip ? 0 : e_c;
        const std::size_t f_end = compute_full_pflip ? ne : (e_c + 1);
        for (std::size_t f = f_beg; f < f_end; ++f) {
          const double s_f = get_sp(f);
          Cplx64 loc_t23 = c_make(0.0, 0.0);
          for (std::size_t m = threadIdx.x; m < ne; m += blockDim.x) {
            const std::size_t idx = (k * ne + f) * ne + m;
            const Cplx64 dDelta_m =
                c_scale(-s_f, c_make(j_x[0 * knn + idx] - j_x[2 * knn + idx], j_x[1 * knn + idx] - j_x[3 * knn + idx]));
            const Cplx64 Delta_m = c_scale(
                -s_f, c_make(comp[0 * knn + idx] - comp[2 * knn + idx], comp[1 * knn + idx] - comp[3 * knn + idx]));
            Cplx64 bw = c_make(0.0, 0.0);
            for (std::size_t n = 0; n < ne; ++n) {
              bw = c_add(bw, c_mul(c_scale(inv_sqk, B_mat[m * ne + n]), inv_k[n * ne + f]));
            }
            loc_t23 = c_add(loc_t23, c_sub(c_mul(dDelta_m, inv_k[m * ne + f]), c_mul(Delta_m, bw)));
          }
          const Cplx64 t23 = block_sum_cplx(loc_t23);
          if (threadIdx.x == 0) {
            const Cplx64 contrib = c_mul(ak, c_add(c_mul(r_ki[k * ne + f], g_kc_x), t23));
            if (f == e_c)
              p_diag[c] = c_add(p_diag[c], contrib);
            if (compute_full_pflip && p_flip_out != nullptr) {
              p_flip_out[(b * ne + f) * D + c] = c_add(p_flip_out[(b * ne + f) * D + c], contrib);
            }
          }
          __syncthreads();
        }
      }
    }
  }

  // `lap_det = sum_k alpha_k * (Tr(inv_k * lapA_y) + g_kc_y^2 - Tr(B_y^2))`:
  Cplx64 loc_ldet = c_make(0.0, 0.0);
  for (std::size_t k = 0; k < K; ++k) {
    const Cplx64 ak = alpha[k];
    if (ak.re == 0.0 && ak.im == 0.0)
      continue;
    const Cplx64* inv_k = inv_A + k * nn;
    Cplx64 tr_l = c_make(0.0, 0.0);
    for (std::size_t mj = threadIdx.x; mj < nn; mj += blockDim.x) {
      const std::size_t m = mj / ne, j = mj % ne;
      const double s_j = get_sp(j);
      const double cu = 0.5 * (1.0 + s_j), cd = 0.5 * (1.0 - s_j);
      const std::size_t idx = (k * ne + j) * ne + m;
      const Cplx64 la_jm = c_make(cu * lap_y[0 * knn + idx] + cd * lap_y[2 * knn + idx],
                                  cu * lap_y[1 * knn + idx] + cd * lap_y[3 * knn + idx]);
      tr_l = c_add(tr_l, c_mul(inv_k[m * ne + j], la_jm));
    }
    const Cplx64 tr_lap_k = block_sum_cplx(tr_l);
    if (threadIdx.x == 0) {
      loc_ldet = c_add(loc_ldet, c_mul(ak, c_sub(c_add(tr_lap_k, g_kc_sq_sum[k]), tr_b2_k[k])));
    }
    __syncthreads();
  }

  if (threadIdx.x == 0) {
    Cplx64 g_dot_ds = c_make(0.0, 0.0);
    Cplx64 gk_dot_gx = c_make(0.0, 0.0);
    for (std::size_t c = 0; c < D; ++c) {
      const double ds_y = ds_dy_buf[c];
      g_dot_ds = c_add(g_dot_ds, c_scale(ds_y, g_det_y[c]));
      const double inv_sqk = rsqrt(fmax(k_ne[c / 3], 1.0e-300));
      const Cplx64 gx_c = c_scale(inv_sqk, c_add(g_det_y[c], c_make(ds_y, 0.0)));
      g_tot_x[c] = gx_c;
      gk_dot_gx = c_add(gk_dot_gx, c_scale(gk_3n[c], gx_c));
      if (s_is_cur) {
        if (g_re_b_out != nullptr)
          g_re_b_out[b * D + c] = gx_c.re;
        if (g_im_b_out != nullptr)
          g_im_b_out[b * D + c] = gx_c.im;
      }
      if (g_cplx_out != nullptr && n_cfg == 1) {
        g_cplx_out[b * D + c] = gx_c;
      }
    }

    const Cplx64 lap_psi_y = c_add(c_add(loc_ldet, c_scale(2.0, g_dot_ds)), c_make(s_laps_tot_y + s_ds_dy_sq, 0.0));
    const Cplx64 t_zora = c_scale(-1.0, c_add(lap_psi_y, gk_dot_gx));

    Cplx64 e_so = c_make(0.0, 0.0);
    if (spin_orbit || compute_full_pflip) {
      // Spin-flip Jastrow grad deltas `gdj[f, c]`:
      const bool has_flip_jas = (jas_kind == 1 && ne > 1);
      const double ap = has_flip_jas ? fabs(static_cast<double>(params[off_par])) : 0.0;
      const double aa = has_flip_jas ? fabs(static_cast<double>(params[off_anti])) : 0.0;
      const double cp = 0.25 * ap * ap, ca = 0.50 * aa * aa;

      for (std::size_t f = 0; f < ne; ++f) {
        Cplx64 rho_f = c_make(0.0, 0.0);
        for (std::size_t k = 0; k < K; ++k) {
          rho_f = c_add(rho_f, c_mul(alpha[k], r_ki[k * ne + f]));
        }
        const double exp_dj = exp(dj_buf[f]);

        double gdj_f_self[3]{0.0, 0.0, 0.0};
        if (has_flip_jas) {
          const double sf = get_sp(f);
          for (std::size_t j = 0; j < ne; ++j) {
            if (j == f)
              continue;
            const double dx = static_cast<double>(R_b[3 * f + 0]) - static_cast<double>(R_b[3 * j + 0]);
            const double dy = static_cast<double>(R_b[3 * f + 1]) - static_cast<double>(R_b[3 * j + 1]);
            const double dz = static_cast<double>(R_b[3 * f + 2]) - static_cast<double>(R_b[3 * j + 2]);
            const double r = sqrt(dx * dx + dy * dy + dz * dz);
            if (r > 1.0e-30) {
              const double ip = 1.0 / (ap + r), ia = 1.0 / (aa + r);
              const double du = cp * ip * ip - ca * ia * ia;
              const double gsc = ((-sf * get_sp(j)) * du) / r;
              gdj_f_self[0] += gsc * dx;
              gdj_f_self[1] += gsc * dy;
              gdj_f_self[2] += gsc * dz;
              if (compute_full_pflip && p_flip_out != nullptr) {
                const double ds_jx = ds_dx_buf[3 * j + 0];
                const double ds_jy = ds_dx_buf[3 * j + 1];
                const double ds_jz = ds_dx_buf[3 * j + 2];
                p_flip_out[(b * ne + f) * D + 3 * j + 0] =
                    c_scale(exp_dj, c_add(p_flip_out[(b * ne + f) * D + 3 * j + 0], c_scale(ds_jx - gsc * dx, rho_f)));
                p_flip_out[(b * ne + f) * D + 3 * j + 1] =
                    c_scale(exp_dj, c_add(p_flip_out[(b * ne + f) * D + 3 * j + 1], c_scale(ds_jy - gsc * dy, rho_f)));
                p_flip_out[(b * ne + f) * D + 3 * j + 2] =
                    c_scale(exp_dj, c_add(p_flip_out[(b * ne + f) * D + 3 * j + 2], c_scale(ds_jz - gsc * dz, rho_f)));
              }
            } else if (compute_full_pflip && p_flip_out != nullptr) {
              for (int d = 0; d < 3; ++d) {
                const double ds_jd = ds_dx_buf[3 * j + d];
                p_flip_out[(b * ne + f) * D + 3 * j + d] =
                    c_scale(exp_dj, c_add(p_flip_out[(b * ne + f) * D + 3 * j + d], c_scale(ds_jd, rho_f)));
              }
            }
          }
        } else if (compute_full_pflip && p_flip_out != nullptr) {
          for (std::size_t j = 0; j < ne; ++j) {
            if (j == f)
              continue;
            for (int d = 0; d < 3; ++d) {
              const double ds_jd = ds_dx_buf[3 * j + d];
              p_flip_out[(b * ne + f) * D + 3 * j + d] =
                  c_scale(exp_dj, c_add(p_flip_out[(b * ne + f) * D + 3 * j + d], c_scale(ds_jd, rho_f)));
            }
          }
        }

        for (int d = 0; d < 3; ++d) {
          const std::size_t c = 3 * f + d;
          const double dsd = ds_dx_buf[c] + gdj_f_self[d];
          p_diag[c] = c_scale(exp_dj, c_add(p_diag[c], c_scale(dsd, rho_f)));
          if (compute_full_pflip && p_flip_out != nullptr) {
            p_flip_out[(b * ne + f) * D + c] = p_diag[c];
          }
        }
      }

      if (spin_orbit) {
        Cplx64 so_sum = c_make(0.0, 0.0);
        for (std::size_t i = 0; i < ne; ++i) {
          Cplx64 cr_f[3], cr_d[3];
          cross_rc_dev(w_3n + 3 * i, p_diag + 3 * i, cr_f);
          cross_rc_dev(w_3n + 3 * i, g_tot_x + 3 * i, cr_d);
          const double si = get_sp(i);
          // `(cr_f[0] - i * si * cr_f[1]) + si * cr_d[2]`:
          const Cplx64 term = c_add(c_sub(cr_f[0], c_mul(c_make(0.0, si), cr_f[1])), c_scale(si, cr_d[2]));
          so_sum = c_add(so_sum, term);
        }
        e_so = c_mul(c_make(0.0, -1.0), so_sum);
      }
    }

    const Cplx64 tot = c_add(c_make(v_coul, 0.0), c_add(t_zora, e_so));
    if (E_re_out != nullptr)
      E_re_out[bm] = tot.re;
    if (E_im_out != nullptr)
      E_im_out[bm] = tot.im;
  }
}

/// Continuous-spin 1-pass ZORA + ZORA-SOC kernel (`1` block per walker `b`):
template <typename T>
__global__ void zora_so_continuous_from_comp_kernel(
    std::size_t B_c,
    std::size_t K,
    std::size_t ne,
    bool spin_orbit,
    int jas_kind,
    double spatial_cusp,
    std::size_t off_iso,
    const T* params,
    const T* R_c,
    const double* spins_in,
    const T* v_loc_c,
    const double* k_b_ne,
    const double* gk_b_3n,
    const double* w_b_3n,
    const double* comp_b,
    const double* jac_y_b,
    const double* d_comp_dx_b,
    const double* lap_y_b,
    const double* gs_y_b,
    const double* laps_y_b,
    Cplx64* global_scratch,  // per walker: `[3*knn + 4*nn + 3*K + K*ne + ne + 4*D]`
    double* E_re_out,
    double* E_im_out,
    double* g_re_b_out,
    double* g_im_b_out,
    double* sz_obs_out) {
  const std::size_t b = blockIdx.x;
  if (b >= B_c)
    return;
  const std::size_t D = 3 * ne;
  const std::size_t nn = ne * ne;
  const std::size_t knn = K * nn;

  constexpr std::size_t kMaxZoraNe = 128;
  constexpr std::size_t kMaxZoraD = 3 * kMaxZoraNe;
  __shared__ Cplx64 sm_w[16 * 32];
  __shared__ Cplx64 sm_bmat[16 * 16];
  __shared__ double s_mag2[256];
  __shared__ std::size_t s_row[256];
  __shared__ double s_ds_dy[kMaxZoraD];
  __shared__ double s_ds_dx[kMaxZoraD];
  __shared__ double s_laps_tot_y, s_ds_dy_sq;
  __shared__ int s_valid;
  __shared__ double s_red_re[8], s_red_im[8];

  auto block_sum_cplx = [&](Cplx64 v) -> Cplx64 {
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    const int nw = blockDim.x >> 5;
    double vr = warp_sum_rh(v.re), vi = warp_sum_rh(v.im);
    if (lane == 0) {
      s_red_re[wid] = vr;
      s_red_im[wid] = vi;
    }
    __syncthreads();
    double tr = (threadIdx.x < static_cast<unsigned int>(nw)) ? s_red_re[threadIdx.x] : 0.0;
    double ti = (threadIdx.x < static_cast<unsigned int>(nw)) ? s_red_im[threadIdx.x] : 0.0;
    if (wid == 0) {
      tr = warp_sum_rh(tr);
      ti = warp_sum_rh(ti);
    }
    return c_make(tr, ti);
  };

  const std::size_t stride = 3 * knn + 4 * nn + 3 * K + K * ne + ne + 4 * D;
  Cplx64* scr = global_scratch + b * stride;
  Cplx64* A_all = scr;
  Cplx64* dA_ds = A_all + knn;
  Cplx64* inv_A = dA_ds + knn;
  Cplx64* W_glob = inv_A + knn;
  Cplx64* B_glob = W_glob + 2 * nn;
  Cplx64* alpha = B_glob + 2 * nn;
  Cplx64* g_kc_sq_sum = alpha + K;
  Cplx64* tr_b2_k = g_kc_sq_sum + K;
  Cplx64* g_ks = tr_b2_k + K;
  Cplx64* psi_s = g_ks + K * ne;
  Cplx64* g_det_y = psi_s + ne;
  Cplx64* g_tot_x = g_det_y + D;
  Cplx64* mixed_3n = g_tot_x + D;

  double* ds_dy_buf = (D <= kMaxZoraD) ? s_ds_dy : reinterpret_cast<double*>(mixed_3n + D);
  double* ds_dx_buf = (D <= kMaxZoraD) ? s_ds_dx : (ds_dy_buf + D);

  Cplx64* W_loc = (ne <= 16) ? sm_w : W_glob;
  Cplx64* B_mat = (ne <= 16) ? sm_bmat : B_glob;

  const T* R_b = R_c + b * D;
  const double* sp = spins_in + b * ne;
  const double* k_ne = k_b_ne + b * ne;
  const double* gk_3n = gk_b_3n + b * D;
  const double* w_3n = w_b_3n + b * D;
  const double* comp = comp_b + b * 4 * knn;
  const double* jac_y = jac_y_b + b * D * 4 * knn;
  const double* d_comp_dx = d_comp_dx_b + b * D * 4 * knn;
  const double* lap_y = lap_y_b + b * 4 * knn;
  const double* gs_y = gs_y_b + b * D;
  const double v_coul = (v_loc_c != nullptr) ? static_cast<double>(v_loc_c[b]) : 0.0;

  if (threadIdx.x == 0) {
    double lapj_y = 0.0;
    for (std::size_t c = 0; c < D; ++c)
      ds_dx_buf[c] = 0.0;
    if (jas_kind == 2 && ne > 1) {
      const double a = fabs(static_cast<double>(params[off_iso]));
      const double ca = spatial_cusp * a * a;
      for (std::size_t i = 0; i < ne; ++i) {
        for (std::size_t j = i + 1; j < ne; ++j) {
          const double dx = static_cast<double>(R_b[3 * i + 0]) - static_cast<double>(R_b[3 * j + 0]);
          const double dy = static_cast<double>(R_b[3 * i + 1]) - static_cast<double>(R_b[3 * j + 1]);
          const double dz = static_cast<double>(R_b[3 * i + 2]) - static_cast<double>(R_b[3 * j + 2]);
          const double r = sqrt(dx * dx + dy * dy + dz * dz);
          if (r > 1.0e-30) {
            const double ip = 1.0 / (a + r);
            const double u1 = ca * ip * ip, u2 = -2.0 * ca * ip * ip * ip;
            const double inv_r = 1.0 / r;
            const double gx = u1 * dx * inv_r, gy = u1 * dy * inv_r, gz = u1 * dz * inv_r;
            ds_dx_buf[3 * i + 0] += gx;
            ds_dx_buf[3 * i + 1] += gy;
            ds_dx_buf[3 * i + 2] += gz;
            ds_dx_buf[3 * j + 0] -= gx;
            ds_dx_buf[3 * j + 1] -= gy;
            ds_dx_buf[3 * j + 2] -= gz;
            lapj_y += (k_ne[i] + k_ne[j]) * (u2 + 2.0 * u1 * inv_r);
          }
        }
      }
    }
    s_laps_tot_y = lapj_y + laps_y_b[b];
    double dsq = 0.0;
    for (std::size_t c = 0; c < D; ++c) {
      const double sqk = sqrt(fmax(k_ne[c / 3], 1.0e-300));
      const double dy_c = ds_dx_buf[c] * sqk + gs_y[c];
      ds_dy_buf[c] = dy_c;
      ds_dx_buf[c] = dy_c / sqk;
      dsq += dy_c * dy_c;
    }
    s_ds_dy_sq = dsq;
  }
  __syncthreads();

  for (std::size_t k = 0; k < K; ++k) {
    for (std::size_t ij = threadIdx.x; ij < nn; ij += blockDim.x) {
      const std::size_t i = ij / ne;
      const std::size_t idx = k * nn + ij;
      double sn = 0.0, cs = 0.0;
      sincos(sp[i], &sn, &cs);
      const Cplx64 ep = c_make(cs, sn), em = c_make(cs, -sn);
      const Cplx64 u = c_make(comp[0 * knn + idx], comp[1 * knn + idx]);
      const Cplx64 d = c_make(comp[2 * knn + idx], comp[3 * knn + idx]);
      A_all[idx] = c_add(c_mul(ep, u), c_mul(em, d));
      dA_ds[idx] = c_mul(c_make(0.0, 1.0), c_sub(c_mul(ep, u), c_mul(em, d)));
    }
    __syncthreads();
    Cplx64 ph;
    double la = 0.0;
    bool sing = false;
    block_complex_slogdet_inv_dev(ne, true, A_all + k * nn, W_loc, s_mag2, s_row, ph, la, sing, inv_A + k * nn);
    if (threadIdx.x == 0) {
      alpha[k] = sing ? c_make(0.0, 0.0) : ph;
      g_kc_sq_sum[k] = c_make(sing ? (-1.0 / 0.0) : la, 0.0);
    }
    __syncthreads();
  }

  if (threadIdx.x == 0) {
    double max_ld = -1.0 / 0.0;
    for (std::size_t k = 0; k < K; ++k) {
      if (isfinite(g_kc_sq_sum[k].re) && g_kc_sq_sum[k].re > max_ld)
        max_ld = g_kc_sq_sum[k].re;
    }
    s_valid = 0;
    if (isfinite(max_ld)) {
      Cplx64 Z = c_make(0.0, 0.0);
      for (std::size_t k = 0; k < K; ++k) {
        if (isfinite(g_kc_sq_sum[k].re)) {
          alpha[k] = c_scale(exp(g_kc_sq_sum[k].re - max_ld), alpha[k]);
          Z = c_add(Z, alpha[k]);
        } else {
          alpha[k] = c_make(0.0, 0.0);
        }
      }
      if (c_abs(Z) > 0.0) {
        s_valid = 1;
        for (std::size_t k = 0; k < K; ++k)
          alpha[k] = c_div(alpha[k], Z);
      }
    }
    if (!s_valid) {
      if (E_re_out != nullptr)
        E_re_out[b] = v_coul;
      if (E_im_out != nullptr)
        E_im_out[b] = 0.0;
      if (sz_obs_out != nullptr)
        sz_obs_out[b] = 0.0;
    }
    for (std::size_t k = 0; k < K; ++k) {
      g_kc_sq_sum[k] = c_make(0.0, 0.0);
      tr_b2_k[k] = c_make(0.0, 0.0);
    }
    for (std::size_t i = 0; i < ne; ++i)
      psi_s[i] = c_make(0.0, 0.0);
  }
  __syncthreads();
  if (!s_valid) {
    for (std::size_t c = threadIdx.x; c < D; c += blockDim.x) {
      if (g_re_b_out != nullptr)
        g_re_b_out[b * D + c] = 0.0;
      if (g_im_b_out != nullptr)
        g_im_b_out[b * D + c] = 0.0;
    }
    return;
  }

  for (std::size_t ki = threadIdx.x; ki < K * ne; ki += blockDim.x) {
    const std::size_t k = ki / ne, i = ki % ne;
    Cplx64 acc = c_make(0.0, 0.0);
    for (std::size_t m = 0; m < ne; ++m) {
      acc = c_add(acc, c_mul(dA_ds[(k * ne + i) * ne + m], inv_A[(k * ne + m) * ne + i]));
    }
    g_ks[ki] = acc;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    Cplx64 sz_c = c_make(0.0, 0.0);
    for (std::size_t i = 0; i < ne; ++i) {
      Cplx64 ps = c_make(0.0, 0.0);
      for (std::size_t k = 0; k < K; ++k)
        ps = c_add(ps, c_mul(alpha[k], g_ks[k * ne + i]));
      psi_s[i] = ps;
      sz_c = c_add(sz_c, c_mul(c_make(0.0, -0.5), ps));
    }
    if (sz_obs_out != nullptr)
      sz_obs_out[b] = sz_c.re;
  }
  for (std::size_t c = threadIdx.x; c < D; c += blockDim.x) {
    g_det_y[c] = c_make(0.0, 0.0);
    mixed_3n[c] = c_make(0.0, 0.0);
  }
  __syncthreads();

  for (std::size_t c = 0; c < D; ++c) {
    const std::size_t i_c = c / 3;
    const double inv_sqk = rsqrt(fmax(k_ne[i_c], 1.0e-300));
    const double* j_y = jac_y + c * 4 * knn;
    const double* j_x = d_comp_dx + c * 4 * knn;
    double sn_ic = 0.0, cs_ic = 0.0;
    sincos(sp[i_c], &sn_ic, &cs_ic);
    const Cplx64 ep_i = c_make(cs_ic, sn_ic), em_i = c_make(cs_ic, -sn_ic);

    Cplx64 sum_ak_gks_gkc = c_make(0.0), sum_ak_d2 = c_make(0.0);
    for (std::size_t k = 0; k < K; ++k) {
      const Cplx64 ak = alpha[k];
      if (ak.re == 0.0 && ak.im == 0.0)
        continue;
      const Cplx64* inv_k = inv_A + k * nn;

      for (std::size_t mn = threadIdx.x; mn < nn; mn += blockDim.x) {
        const std::size_t m = mn / ne, n = mn % ne;
        Cplx64 acc = c_make(0.0, 0.0);
        for (std::size_t j = 0; j < ne; ++j) {
          double sn_j = 0.0, cs_j = 0.0;
          sincos(sp[j], &sn_j, &cs_j);
          const std::size_t idx = (k * ne + j) * ne + n;
          const Cplx64 du = c_make(j_y[0 * knn + idx], j_y[1 * knn + idx]);
          const Cplx64 dd = c_make(j_y[2 * knn + idx], j_y[3 * knn + idx]);
          const Cplx64 day = c_add(c_mul(c_make(cs_j, sn_j), du), c_mul(c_make(cs_j, -sn_j), dd));
          acc = c_add(acc, c_mul(inv_k[m * ne + j], day));
        }
        B_mat[mn] = acc;
      }
      __syncthreads();

      Cplx64 loc_tr = c_make(0.0), loc_tb2 = c_make(0.0);
      for (std::size_t mn = threadIdx.x; mn < nn; mn += blockDim.x) {
        const std::size_t m = mn / ne, n = mn % ne;
        if (m == n)
          loc_tr = c_add(loc_tr, B_mat[mn]);
        loc_tb2 = c_add(loc_tb2, c_mul(B_mat[mn], B_mat[n * ne + m]));
      }
      const Cplx64 g_kc_y = block_sum_cplx(loc_tr);
      __syncthreads();
      const Cplx64 tb2_y = block_sum_cplx(loc_tb2);
      if (threadIdx.x == 0) {
        g_det_y[c] = c_add(g_det_y[c], c_mul(ak, g_kc_y));
        g_kc_sq_sum[k] = c_add(g_kc_sq_sum[k], c_mul(g_kc_y, g_kc_y));
        tr_b2_k[k] = c_add(tr_b2_k[k], tb2_y);
      }
      __syncthreads();

      if (spin_orbit) {
        const Cplx64 g_kc_x = c_scale(inv_sqk, g_kc_y);
        Cplx64 loc_d2 = c_make(0.0, 0.0);
        for (std::size_t m = threadIdx.x; m < ne; m += blockDim.x) {
          const std::size_t idx = (k * ne + i_c) * ne + m;
          const Cplx64 du = c_make(j_x[0 * knn + idx], j_x[1 * knn + idx]);
          const Cplx64 dd = c_make(j_x[2 * knn + idx], j_x[3 * knn + idx]);
          const Cplx64 ds_da = c_mul(c_make(0.0, 1.0), c_sub(c_mul(ep_i, du), c_mul(em_i, dd)));
          Cplx64 bw = c_make(0.0, 0.0);
          for (std::size_t n = 0; n < ne; ++n) {
            bw = c_add(bw, c_mul(c_scale(inv_sqk, B_mat[m * ne + n]), inv_k[n * ne + i_c]));
          }
          loc_d2 = c_add(loc_d2, c_sub(c_mul(ds_da, inv_k[m * ne + i_c]), c_mul(dA_ds[idx], bw)));
        }
        const Cplx64 d2 = block_sum_cplx(loc_d2);
        if (threadIdx.x == 0) {
          sum_ak_gks_gkc = c_add(sum_ak_gks_gkc, c_mul(ak, c_mul(g_ks[k * ne + i_c], g_kc_x)));
          sum_ak_d2 = c_add(sum_ak_d2, c_mul(ak, d2));
        }
        __syncthreads();
      }
    }
    if (threadIdx.x == 0) {
      const Cplx64 g_det_x = c_scale(inv_sqk, g_det_y[c]);
      mixed_3n[c] = c_add(c_sub(sum_ak_gks_gkc, c_mul(psi_s[i_c], g_det_x)), sum_ak_d2);
    }
    __syncthreads();
  }

  Cplx64 loc_ldet = c_make(0.0, 0.0);
  for (std::size_t k = 0; k < K; ++k) {
    const Cplx64 ak = alpha[k];
    if (ak.re == 0.0 && ak.im == 0.0)
      continue;
    const Cplx64* inv_k = inv_A + k * nn;
    Cplx64 tr_l = c_make(0.0, 0.0);
    for (std::size_t mj = threadIdx.x; mj < nn; mj += blockDim.x) {
      const std::size_t m = mj / ne, j = mj % ne;
      double sn_j = 0.0, cs_j = 0.0;
      sincos(sp[j], &sn_j, &cs_j);
      const std::size_t idx = (k * ne + j) * ne + m;
      const Cplx64 lu = c_make(lap_y[0 * knn + idx], lap_y[1 * knn + idx]);
      const Cplx64 ld = c_make(lap_y[2 * knn + idx], lap_y[3 * knn + idx]);
      const Cplx64 la_jm = c_add(c_mul(c_make(cs_j, sn_j), lu), c_mul(c_make(cs_j, -sn_j), ld));
      tr_l = c_add(tr_l, c_mul(inv_k[m * ne + j], la_jm));
    }
    const Cplx64 tr_lap_k = block_sum_cplx(tr_l);
    if (threadIdx.x == 0) {
      loc_ldet = c_add(loc_ldet, c_mul(ak, c_sub(c_add(tr_lap_k, g_kc_sq_sum[k]), tr_b2_k[k])));
    }
    __syncthreads();
  }

  if (threadIdx.x == 0) {
    Cplx64 g_dot_ds = c_make(0.0, 0.0), gk_dot_gx = c_make(0.0, 0.0);
    for (std::size_t c = 0; c < D; ++c) {
      const double ds_y = ds_dy_buf[c];
      g_dot_ds = c_add(g_dot_ds, c_scale(ds_y, g_det_y[c]));
      const double inv_sqk = rsqrt(fmax(k_ne[c / 3], 1.0e-300));
      const Cplx64 gx_c = c_scale(inv_sqk, c_add(g_det_y[c], c_make(ds_y, 0.0)));
      g_tot_x[c] = gx_c;
      gk_dot_gx = c_add(gk_dot_gx, c_scale(gk_3n[c], gx_c));
      if (g_re_b_out != nullptr)
        g_re_b_out[b * D + c] = gx_c.re;
      if (g_im_b_out != nullptr)
        g_im_b_out[b * D + c] = gx_c.im;
    }
    const Cplx64 lap_psi_y = c_add(c_add(loc_ldet, c_scale(2.0, g_dot_ds)), c_make(s_laps_tot_y + s_ds_dy_sq, 0.0));
    const Cplx64 t_zora = c_scale(-1.0, c_add(lap_psi_y, gk_dot_gx));

    Cplx64 e_so = c_make(0.0, 0.0);
    if (spin_orbit) {
      Cplx64 so_sum = c_make(0.0, 0.0);
      for (std::size_t i = 0; i < ne; ++i) {
        const Cplx64 e2p = c_make(cos(2.0 * sp[i]), sin(2.0 * sp[i]));
        const Cplx64 e2m = c_make(cos(2.0 * sp[i]), -sin(2.0 * sp[i]));
        Cplx64 vx[3], vy[3], vz[3];
        for (int d = 0; d < 3; ++d) {
          const Cplx64 g = g_tot_x[3 * i + d];
          const Cplx64 h = c_add(mixed_3n[3 * i + d], c_mul(psi_s[i], g));
          const Cplx64 plus = c_scale(0.5, c_mul(e2p, c_add(g, c_mul(c_make(0.0, 1.0), h))));
          const Cplx64 minus = c_scale(0.5, c_mul(e2m, c_sub(g, c_mul(c_make(0.0, 1.0), h))));
          vx[d] = c_add(plus, minus);
          vy[d] = c_add(c_mul(c_make(0.0, -1.0), plus), c_mul(c_make(0.0, 1.0), minus));
          vz[d] = c_mul(c_make(0.0, -1.0), h);
        }
        Cplx64 cx[3], cy[3], cz[3];
        cross_rc_dev(w_3n + 3 * i, vx, cx);
        cross_rc_dev(w_3n + 3 * i, vy, cy);
        cross_rc_dev(w_3n + 3 * i, vz, cz);
        so_sum = c_add(so_sum, c_add(cx[0], c_add(cy[1], cz[2])));
      }
      e_so = c_mul(c_make(0.0, -1.0), so_sum);
    }
    const Cplx64 tot = c_add(c_make(v_coul, 0.0), c_add(t_zora, e_so));
    if (E_re_out != nullptr)
      E_re_out[b] = tot.re;
    if (E_im_out != nullptr)
      E_im_out[b] = tot.im;
  }
}

__global__ void reduce_marginalized_energy_f64_kernel(std::size_t B_c,
                                                      std::size_t n_cfg,
                                                      const double* v_loc_f64,
                                                      const double* lp_bm,
                                                      const double* E_re_bm,
                                                      const double* E_im_bm,
                                                      double* E_re_out,
                                                      double* E_im_out) {
  const std::size_t b = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (b >= B_c)
    return;
  const double vc = (v_loc_f64 != nullptr) ? v_loc_f64[b] : 0.0;
  double mx = -1.0 / 0.0;
  for (std::size_t m = 0; m < n_cfg; ++m) {
    const double lp = lp_bm[b * n_cfg + m];
    if (isfinite(lp) && lp > mx)
      mx = lp;
  }
  if (!isfinite(mx)) {
    E_re_out[b] = vc;
    E_im_out[b] = 0.0;
    return;
  }
  double w_sum = 0.0, er_sum = 0.0, ei_sum = 0.0;
  for (std::size_t m = 0; m < n_cfg; ++m) {
    const std::size_t bm = b * n_cfg + m;
    if (!isfinite(lp_bm[bm]))
      continue;
    const double wm = exp(lp_bm[bm] - mx);
    w_sum += wm;
    if (wm > 1.0e-30 && isfinite(E_re_bm[bm]) && isfinite(E_im_bm[bm])) {
      er_sum += wm * E_re_bm[bm];
      ei_sum += wm * E_im_bm[bm];
    }
  }
  if (w_sum > 0.0) {
    E_re_out[b] = er_sum / w_sum;
    E_im_out[b] = ei_sum / w_sum;
  } else {
    E_re_out[b] = vc;
    E_im_out[b] = 0.0;
  }
}

template <typename T>
__global__ void generic_zora_kinetic_from_chol_kernel(std::size_t B_c,
                                                      std::size_t ne,
                                                      bool spin_orbit,
                                                      const T* v_loc_c,
                                                      const T* chol_LT_c,
                                                      const double* u_vec_b_3n,
                                                      const double* w_b_3n,
                                                      const double* spins_c,
                                                      const double* logabs_0,
                                                      const double* gt_re,
                                                      const double* gt_im,
                                                      const double* lap_re,
                                                      const double* lap_im,
                                                      double* ge_re_out,
                                                      double* ge_im_out,
                                                      double* E_re_out,
                                                      double* E_im_out) {
  const std::size_t b = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (b >= B_c)
    return;
  const std::size_t D = 3 * ne;
  const double vc = (v_loc_c != nullptr) ? static_cast<double>(v_loc_c[b]) : 0.0;

  if (!isfinite(logabs_0[b])) {
    for (std::size_t c = 0; c < D; ++c) {
      if (ge_re_out != nullptr)
        ge_re_out[b * D + c] = 0.0;
      if (ge_im_out != nullptr)
        ge_im_out[b * D + c] = 0.0;
    }
    E_re_out[b] = vc;
    E_im_out[b] = 0.0;
    return;
  }

  Cplx64 g_sq = c_make(0.0, 0.0), u_dot_g = c_make(0.0, 0.0);
  double ge_loc_r[96]{}, ge_loc_i[96]{};
  for (std::size_t i = 0; i < ne; ++i) {
    const double l_diag = fmax(static_cast<double>(chol_LT_c[(b * ne + i) * 9 + 0]), 1.0e-300);
    const double inv_l = 1.0 / l_diag;
    for (int d = 0; d < 3; ++d) {
      const std::size_t c = 3 * i + d;
      const Cplx64 gt = c_make(gt_re[b * D + c], gt_im[b * D + c]);
      g_sq = c_add(g_sq, c_mul(gt, gt));
      u_dot_g = c_add(u_dot_g, c_scale(u_vec_b_3n[b * D + c], gt));
      const double er = gt.re * inv_l, ei = gt.im * inv_l;
      if (c < 96) {
        ge_loc_r[c] = er;
        ge_loc_i[c] = ei;
      }
      if (ge_re_out != nullptr)
        ge_re_out[b * D + c] = er;
      if (ge_im_out != nullptr)
        ge_im_out[b * D + c] = ei;
    }
  }

  // Exact `compute_metric_kinetic_from_jet`: `-(lap + gt^2) + (u . gt)`
  // (In `ZoraEvaluator::eval_metric_chol_and_u` & `compute_zora_fields_kernel`, `L_i = sqrt(K_i) * I_3`
  //  and `u_i = -grad K_i / sqrt(K_i)`):
  const Cplx64 t_zora = c_add(c_scale(-1.0, c_add(c_make(lap_re[b], lap_im[b]), g_sq)), u_dot_g);

  Cplx64 e_so = c_make(0.0, 0.0);
  if (spin_orbit) {
    Cplx64 so_diag = c_make(0.0, 0.0);
    for (std::size_t i = 0; i < ne; ++i) {
      const Cplx64 gi[3] = {
          c_make((3 * i + 0 < 96) ? ge_loc_r[3 * i + 0] : ge_re_out[b * D + 3 * i + 0],
                 (3 * i + 0 < 96) ? ge_loc_i[3 * i + 0] : ge_im_out[b * D + 3 * i + 0]),
          c_make((3 * i + 1 < 96) ? ge_loc_r[3 * i + 1] : ge_re_out[b * D + 3 * i + 1],
                 (3 * i + 1 < 96) ? ge_loc_i[3 * i + 1] : ge_im_out[b * D + 3 * i + 1]),
          c_make((3 * i + 2 < 96) ? ge_loc_r[3 * i + 2] : ge_re_out[b * D + 3 * i + 2],
                 (3 * i + 2 < 96) ? ge_loc_i[3 * i + 2] : ge_im_out[b * D + 3 * i + 2]),
      };
      Cplx64 cr[3];
      cross_rc_dev(w_b_3n + b * D + 3 * i, gi, cr);
      so_diag = c_add(so_diag, c_scale(spins_c[b * ne + i], cr[2]));
    }
    e_so = c_mul(c_make(0.0, -1.0), so_diag);
  }

  E_re_out[b] = vc + t_zora.re + e_so.re;
  E_im_out[b] = t_zora.im + e_so.im;
}

__global__ void flip_one_electron_spin_kernel(std::size_t B_c,
                                              std::size_t ne,
                                              std::size_t elec_idx,
                                              const double* spins_in,
                                              double* spins_flip_out) {
  const std::size_t b = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (b >= B_c)
    return;
  for (std::size_t j = 0; j < ne; ++j) {
    const double s = spins_in[b * ne + j];
    spins_flip_out[b * ne + j] = (j == elec_idx) ? (-s) : s;
  }
}

__global__ void accum_generic_flip_so_kernel(std::size_t B_c,
                                             std::size_t ne,
                                             std::size_t elec_idx,
                                             const double* spins_c,
                                             const double* w_b_3n,
                                             const double* ph0,
                                             const double* la0,
                                             const double* phf,
                                             const double* laf,
                                             const double* gf_re,
                                             const double* gf_im,
                                             double* E_re_inout,
                                             double* E_im_inout) {
  const std::size_t b = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (b >= B_c || !isfinite(la0[b]) || !isfinite(laf[b]))
    return;
  const std::size_t D = 3 * ne;
  const double mag = exp(laf[b] - la0[b]);
  const double dph = phf[b] - ph0[b];
  const Cplx64 ratio = c_make(mag * cos(dph), mag * sin(dph));
  const Cplx64 gfi[3] = {c_make(gf_re[b * D + 3 * elec_idx + 0], gf_im[b * D + 3 * elec_idx + 0]),
                         c_make(gf_re[b * D + 3 * elec_idx + 1], gf_im[b * D + 3 * elec_idx + 1]),
                         c_make(gf_re[b * D + 3 * elec_idx + 2], gf_im[b * D + 3 * elec_idx + 2])};
  Cplx64 cr[3];
  cross_rc_dev(w_b_3n + b * D + 3 * elec_idx, gfi, cr);
  const double si = spins_c[b * ne + elec_idx];
  const Cplx64 flip_term = c_mul(c_make(0.0, -1.0), c_mul(ratio, c_sub(cr[0], c_mul(c_make(0.0, si), cr[1]))));
  E_re_inout[b] += flip_term.re;
  E_im_inout[b] += flip_term.im;
}

// =============================================================================
// `SO-ECP` GPU Kernels (`AREP + SOREP` Spherical Quadrature)
// =============================================================================

template <typename PrimT>
__device__ double eval_so_ecp_ch_dev(const PrimT* prims, int off, int cnt, double r, double r2) {
  if (cnt <= 0)
    return 0.0;
  const double rs = fmax(r, 1.0e-12);
  double acc = 0.0;
  for (int p = 0; p < cnt; ++p) {
    const PrimT& pr = prims[off + p];
    if (pr.coeff == 0.0)
      continue;
    const double e = exp(-pr.alpha * r2);
    switch (pr.n) {
      case 0:
        acc += pr.coeff * e / (rs * rs);
        break;
      case 1:
        acc += pr.coeff * e / rs;
        break;
      case 2:
        acc += pr.coeff * e;
        break;
      case 3:
        acc += pr.coeff * r * e;
        break;
      default:
        acc += pr.coeff * pow(rs, pr.n - 2) * e;
        break;
    }
  }
  return acc;
}

__device__ void legendre_p_dp_dev(int l_max, double x, double* p_out, double* dp_out) {
  p_out[0] = 1.0;
  dp_out[0] = 0.0;
  if (l_max <= 0)
    return;
  p_out[1] = x;
  dp_out[1] = 1.0;
  for (int l = 2; l <= l_max; ++l) {
    p_out[l] = ((2 * l - 1) * x * p_out[l - 1] - (l - 1) * p_out[l - 2]) / static_cast<double>(l);
    dp_out[l] = x * dp_out[l - 1] + static_cast<double>(l) * p_out[l - 1];
  }
}

struct ActiveSoEcpPair {
  std::size_t b;
  std::size_t ie;
  std::size_t ea;
  double r;
  double rh[3];
  double rot[9];
  double v_sc[8];
  double v_so[8];
};

template <typename T, typename EntryT, typename PrimT>
__global__ void find_active_so_ecp_pairs_kernel(std::size_t B,
                                                std::size_t ne,
                                                std::size_t n_ent,
                                                bool sorep_only,
                                                bool do_rot,
                                                double cutoff_tol,
                                                std::uint64_t seed,
                                                std::uint64_t step,
                                                const T* R_b_d,
                                                const EntryT* entries,
                                                const PrimT* prims,
                                                const double* fixed_rot_b_ne_na_9,
                                                ActiveSoEcpPair* pairs_out,
                                                unsigned int* active_cnt_out) {
  const std::size_t total = B * ne * n_ent;
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total)
    return;

  const std::size_t ea = idx % n_ent;
  const std::size_t bi = idx / n_ent;
  const std::size_t ie = bi % ne;
  const std::size_t b = bi / ne;

  const EntryT& ent = entries[ea];
  const T* ri = R_b_d + (b * ne + ie) * 3;
  const double dx = static_cast<double>(ri[0]) - ent.ax;
  const double dy = static_cast<double>(ri[1]) - ent.ay;
  const double dz = static_cast<double>(ri[2]) - ent.az;
  const double r2 = dx * dx + dy * dy + dz * dz;
  const double r = sqrt(r2);
  if (r >= ent.r_cut || r < 1.0e-12)
    return;

  ActiveSoEcpPair ap{};
  ap.b = b;
  ap.ie = ie;
  ap.ea = ea;
  ap.r = r;
  ap.rh[0] = dx / r;
  ap.rh[1] = dy / r;
  ap.rh[2] = dz / r;

  double max_ch = 0.0;
  const int lm = (ent.l_max < 7) ? ent.l_max : 7;
  for (int l = 0; l <= lm; ++l) {
    ap.v_sc[l] = sorep_only ? 0.0 : eval_so_ecp_ch_dev(prims, ent.arep_off[l], ent.arep_cnt[l], r, r2);
    ap.v_so[l] = (l >= 1) ? eval_so_ecp_ch_dev(prims, ent.sorep_off[l], ent.sorep_cnt[l], r, r2) : 0.0;
    max_ch = fmax(max_ch, fmax(fabs(ap.v_sc[l]), fabs(ap.v_so[l])));
  }
  if (max_ch <= cutoff_tol)
    return;

  if (fixed_rot_b_ne_na_9 != nullptr) {
    const double* fr = fixed_rot_b_ne_na_9 + idx * 9;
    for (int q = 0; q < 9; ++q)
      ap.rot[q] = fr[q];
  } else if (do_rot) {
    DevRng64 rng(seed ^ 0xEC90EC90ULL, step * 1000003ULL + idx + 1ULL);
    sample_so3_quat_dev(rng, ap.rot);
  } else {
    ap.rot[0] = 1.0;
    ap.rot[4] = 1.0;
    ap.rot[8] = 1.0;
  }

  const unsigned int slot = atomicAdd(active_cnt_out, 1U);
  pairs_out[slot] = ap;
}

template <typename T, typename EntryT>
__global__ void build_so_ecp_quad_walkers_kernel(std::size_t pair_start,
                                                 std::size_t n_pairs_chunk,
                                                 std::size_t nq,
                                                 std::size_t ne,
                                                 const ActiveSoEcpPair* pairs,
                                                 const EntryT* entries,
                                                 const double* quad_pts,
                                                 const double* quad_wts,
                                                 const T* R_base,
                                                 const double* spins_base,
                                                 T* R_quad_out,
                                                 double* spins_quad_out,
                                                 double* k_sc_out,
                                                 double* k_so_out,
                                                 double* wq_3_out) {
  const std::size_t total = n_pairs_chunk * nq;
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total)
    return;

  const std::size_t q = idx % nq;
  const std::size_t loc_p = idx / nq;
  const ActiveSoEcpPair& ap = pairs[pair_start + loc_p];
  const EntryT& ent = entries[ap.ea];

  const double* qp = quad_pts + 3 * q;
  const double om[3] = {ap.rot[0] * qp[0] + ap.rot[1] * qp[1] + ap.rot[2] * qp[2],
                        ap.rot[3] * qp[0] + ap.rot[4] * qp[1] + ap.rot[5] * qp[2],
                        ap.rot[6] * qp[0] + ap.rot[7] * qp[1] + ap.rot[8] * qp[2]};
  const double cos_t = fmin(fmax(om[0] * ap.rh[0] + om[1] * ap.rh[1] + om[2] * ap.rh[2], -1.0), 1.0);
  double p_leg[8]{}, dp_leg[8]{};
  const int lm = (ent.l_max < 7) ? ent.l_max : 7;
  legendre_p_dp_dev(lm, cos_t, p_leg, dp_leg);

  double ksc = 0.0, kso = 0.0;
  for (int l = 0; l <= lm; ++l) {
    ksc += (2.0 * l + 1.0) * ap.v_sc[l] * p_leg[l];
    if (l >= 1)
      kso += 0.5 * (2.0 * l + 1.0) * ap.v_so[l] * dp_leg[l];
  }
  const double wt = quad_wts[q];
  k_sc_out[idx] = ksc * wt;
  k_so_out[idx] = kso * wt;

  wq_3_out[3 * idx + 0] = om[1] * ap.rh[2] - om[2] * ap.rh[1];
  wq_3_out[3 * idx + 1] = om[2] * ap.rh[0] - om[0] * ap.rh[2];
  wq_3_out[3 * idx + 2] = om[0] * ap.rh[1] - om[1] * ap.rh[0];

  const T* r_src = R_base + ap.b * 3 * ne;
  T* r_dst = R_quad_out + idx * 3 * ne;
  for (std::size_t c = 0; c < 3 * ne; ++c)
    r_dst[c] = r_src[c];
  r_dst[3 * ap.ie + 0] = static_cast<T>(ent.ax + ap.r * om[0]);
  r_dst[3 * ap.ie + 1] = static_cast<T>(ent.ay + ap.r * om[1]);
  r_dst[3 * ap.ie + 2] = static_cast<T>(ent.az + ap.r * om[2]);

  if (spins_quad_out != nullptr && spins_base != nullptr) {
    for (std::size_t i = 0; i < ne; ++i)
      spins_quad_out[idx * ne + i] = spins_base[ap.b * ne + i];
  }
}

/// Evaluate BOTH `psi_same` and `psi_flip` on quadrature point `idx` from ONE `comp_q` buffer!
template <typename T>
__global__ void eval_so_ecp_quad_single_spin_kernel(std::size_t pair_start,
                                                    std::size_t n_pairs_chunk,
                                                    std::size_t nq,
                                                    std::size_t Keff,
                                                    std::size_t ne,
                                                    bool continuous_spin,
                                                    int jas_kind,
                                                    double spatial_cusp,
                                                    std::size_t off_anti,
                                                    std::size_t off_par,
                                                    std::size_t off_iso,
                                                    const T* params,
                                                    const ActiveSoEcpPair* pairs,
                                                    const T* R_quad,
                                                    const double* spins_base,
                                                    const double* comp_quad,
                                                    const double* snuc_quad,
                                                    const double* ph0_b,
                                                    const double* la0_b,
                                                    const double* k_sc,
                                                    const double* k_so,
                                                    const double* wq_3,
                                                    Cplx64* work_global,
                                                    double* vnl_re_b_inout,
                                                    double* vnl_im_b_inout) {
  const std::size_t idx = blockIdx.x;
  if (idx >= n_pairs_chunk * nq)
    return;

  const std::size_t loc_p = idx / nq;
  const ActiveSoEcpPair& ap = pairs[pair_start + loc_p];
  if (!isfinite(la0_b[ap.b]))
    return;

  __shared__ Cplx64 sm_w[16 * 16];
  __shared__ Cplx64 sm_a[16 * 16];
  __shared__ double s_mag2[256];
  __shared__ std::size_t s_row[256];
  __shared__ Cplx64 s_ph[128];
  __shared__ double s_ld[128];
  __shared__ double sp_loc[32];

  const std::size_t nn = ne * ne;
  const std::size_t keff_plane = Keff * nn;
  const double* src = comp_quad + idx * 4 * keff_plane;
  Cplx64* W = (ne <= 16) ? sm_w : (work_global + idx * 2 * nn);
  Cplx64* A_loc = (ne <= 16) ? sm_a : (work_global + idx * 2 * nn + nn);

  const double a_anti = (jas_kind == 1) ? fabs(static_cast<double>(params[off_anti])) : 0.0;
  const double a_par = (jas_kind == 1) ? fabs(static_cast<double>(params[off_par])) : 0.0;
  const double a_iso = (jas_kind == 2) ? fabs(static_cast<double>(params[off_iso])) : 0.0;

  auto eval_for_spin = [&](bool flip_ie, Cplx64& rho_out) {
    if (threadIdx.x == 0) {
      for (std::size_t i = 0; i < ne && i < 32; ++i) {
        double s = spins_base[ap.b * ne + i];
        if (flip_ie && i == ap.ie)
          s = continuous_spin ? (s + 0.5 * kPi) : (-s);
        sp_loc[i] = s;
      }
    }
    __syncthreads();

    for (std::size_t k = 0; k < Keff; ++k) {
      for (std::size_t ij = threadIdx.x; ij < nn; ij += blockDim.x) {
        const std::size_t i = ij / ne;
        const std::size_t p = k * nn + ij;
        const double ur = src[0 * keff_plane + p], ui = src[1 * keff_plane + p];
        const double dr = src[2 * keff_plane + p], di = src[3 * keff_plane + p];
        const double s = (i < 32) ? sp_loc[i] : spins_base[ap.b * ne + i];
        if (!continuous_spin) {
          const double cu = 0.5 * (1.0 + s), cd = 0.5 * (1.0 - s);
          A_loc[ij] = c_make(cu * ur + cd * dr, cu * ui + cd * di);
        } else {
          double sn = 0.0, cs = 0.0;
          sincos(s, &sn, &cs);
          A_loc[ij] = c_make(cs * ur - sn * ui + cs * dr + sn * di, cs * ui + sn * ur + cs * di - sn * dr);
        }
      }
      __syncthreads();
      Cplx64 ph;
      double la = 0.0;
      bool sing = false;
      block_complex_slogdet_inv_dev(ne, false, A_loc, W, s_mag2, s_row, ph, la, sing, nullptr);
      if (threadIdx.x == 0 && k < 128) {
        s_ph[k] = ph;
        s_ld[k] = sing ? (-1.0 / 0.0) : la;
      }
      __syncthreads();
    }

    if (threadIdx.x == 0) {
      rho_out = c_make(0.0, 0.0);
      const std::size_t Klim = (Keff <= 128) ? Keff : 128;
      double max_ld = -1.0 / 0.0;
      for (std::size_t k = 0; k < Klim; ++k) {
        if (isfinite(s_ld[k]) && s_ld[k] > max_ld)
          max_ld = s_ld[k];
      }
      if (isfinite(max_ld)) {
        Cplx64 Z = c_make(0.0, 0.0);
        for (std::size_t k = 0; k < Klim; ++k) {
          if (isfinite(s_ld[k]))
            Z = c_add(Z, c_scale(exp(s_ld[k] - max_ld), s_ph[k]));
        }
        const double mag = c_abs(Z);
        if (mag > 0.0) {
          const double jv = eval_jastrow_dev_inline<T>(ne, jas_kind, spatial_cusp, a_anti, a_par, a_iso,
                                                       R_quad + idx * 3 * ne, sp_loc);
          const double la_q = log(mag) + max_ld + jv + snuc_quad[idx];
          const double ph_q = atan2(Z.im, Z.re);
          const double r_mag = exp(fmin(la_q - la0_b[ap.b], 50.0));
          const double dph = ph_q - ph0_b[ap.b];
          rho_out = c_make(r_mag * cos(dph), r_mag * sin(dph));
        }
      }
    }
    __syncthreads();
  };

  __shared__ Cplx64 s_rho_same, s_rho_flip;
  eval_for_spin(false, s_rho_same);
  if (fabs(k_so[idx]) > 0.0) {
    eval_for_spin(true, s_rho_flip);
  } else if (threadIdx.x == 0) {
    s_rho_flip = c_make(0.0, 0.0);
  }
  __syncthreads();

  if (threadIdx.x == 0) {
    const double si = spins_base[ap.b * ne + ap.ie];
    const double* wq = wq_3 + 3 * idx;
    const Cplx64 term =
        c_add(c_scale(k_sc[idx], s_rho_same), c_scale(k_so[idx], c_add(c_mul(c_make(0.0, si * wq[2]), s_rho_same),
                                                                       c_mul(c_make(si * wq[1], wq[0]), s_rho_flip))));
    atomicAdd(&vnl_re_b_inout[ap.b], term.re);
    atomicAdd(&vnl_im_b_inout[ap.b], term.im);
  }
}

__global__ void flip_ie_per_pair_quad_kernel(std::size_t pair_start,
                                             std::size_t n_pairs_chunk,
                                             std::size_t nq,
                                             std::size_t ne,
                                             bool continuous_spin,
                                             const ActiveSoEcpPair* pairs,
                                             const double* spins_same,
                                             double* spins_flip_out) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= n_pairs_chunk * nq)
    return;
  const ActiveSoEcpPair& ap = pairs[pair_start + (idx / nq)];
  for (std::size_t i = 0; i < ne; ++i) {
    const double s = spins_same[idx * ne + i];
    spins_flip_out[idx * ne + i] = (i == ap.ie) ? (continuous_spin ? (s + 0.5 * kPi) : (-s)) : s;
  }
}

__global__ void reduce_so_ecp_generic_quad_kernel(std::size_t pair_start,
                                                  std::size_t n_pairs_chunk,
                                                  std::size_t nq,
                                                  std::size_t ne,
                                                  const ActiveSoEcpPair* pairs,
                                                  const double* spins_base,
                                                  const double* ph0_b,
                                                  const double* la0_b,
                                                  const double* ph_same,
                                                  const double* la_same,
                                                  const double* ph_flip,
                                                  const double* la_flip,
                                                  const double* k_sc,
                                                  const double* k_so,
                                                  const double* wq_3,
                                                  double* vnl_re_b_inout,
                                                  double* vnl_im_b_inout) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= n_pairs_chunk * nq)
    return;
  const ActiveSoEcpPair& ap = pairs[pair_start + (idx / nq)];
  if (!isfinite(la0_b[ap.b]))
    return;

  Cplx64 rs = c_make(0.0, 0.0), rf = c_make(0.0, 0.0);
  if (isfinite(la_same[idx])) {
    const double m = exp(fmin(la_same[idx] - la0_b[ap.b], 50.0));
    const double dp = ph_same[idx] - ph0_b[ap.b];
    rs = c_make(m * cos(dp), m * sin(dp));
  }
  if (isfinite(la_flip[idx])) {
    const double m = exp(fmin(la_flip[idx] - la0_b[ap.b], 50.0));
    const double dp = ph_flip[idx] - ph0_b[ap.b];
    rf = c_make(m * cos(dp), m * sin(dp));
  }
  const double si = spins_base[ap.b * ne + ap.ie];
  const double* wq = wq_3 + 3 * idx;
  const Cplx64 term =
      c_add(c_scale(k_sc[idx], rs),
            c_scale(k_so[idx], c_add(c_mul(c_make(0.0, si * wq[2]), rs), c_mul(c_make(si * wq[1], wq[0]), rf))));
  atomicAdd(&vnl_re_b_inout[ap.b], term.re);
  atomicAdd(&vnl_im_b_inout[ap.b], term.im);
}

/// Evaluate `[B_q, 2^N]` complex amplitudes `(ph, la)` from `comp` for `2^N`-marginalized `SO-ECP` & `<S^2>`!
template <typename T>
__global__ void eval_all_2n_psi_from_comp_kernel(std::size_t B_q,
                                                 std::size_t n_cfg,
                                                 std::size_t Keff,
                                                 std::size_t ne,
                                                 bool big_endian_bits,
                                                 int jas_kind,
                                                 double spatial_cusp,
                                                 std::size_t off_anti,
                                                 std::size_t off_par,
                                                 std::size_t off_iso,
                                                 const T* params,
                                                 const T* R_q,
                                                 const double* comp_q,
                                                 const double* snuc_q,
                                                 double* ph_bm_out,
                                                 double* la_bm_out) {
  const std::size_t bm = blockIdx.x;
  if (bm >= B_q * n_cfg)
    return;
  const std::size_t b = bm / n_cfg;
  const std::size_t m = bm % n_cfg;

  __shared__ Cplx64 sm_w[16 * 16];
  __shared__ Cplx64 sm_a[16 * 16];
  __shared__ double s_mag2[256];
  __shared__ std::size_t s_row[256];
  __shared__ double sp[16];
  extern __shared__ unsigned char smem_2n_raw[];
  Cplx64* s_ph = reinterpret_cast<Cplx64*>(smem_2n_raw);
  double* s_ld = reinterpret_cast<double*>(s_ph + Keff);

  if (threadIdx.x < ne) {
    const std::size_t bit = big_endian_bits ? (ne - 1 - threadIdx.x) : threadIdx.x;
    sp[threadIdx.x] = (((m >> bit) & 1U) != 0U) ? -1.0 : +1.0;
  }
  __syncthreads();

  const std::size_t nn = ne * ne;
  const std::size_t keff_plane = Keff * nn;
  const double* src = comp_q + b * 4 * keff_plane;

  for (std::size_t k = 0; k < Keff; ++k) {
    for (std::size_t ij = threadIdx.x; ij < nn; ij += blockDim.x) {
      const std::size_t i = ij / ne;
      const std::size_t p = k * nn + ij;
      const double cu = 0.5 * (1.0 + sp[i]), cd = 0.5 * (1.0 - sp[i]);
      sm_a[ij] = c_make(cu * src[0 * keff_plane + p] + cd * src[2 * keff_plane + p],
                        cu * src[1 * keff_plane + p] + cd * src[3 * keff_plane + p]);
    }
    __syncthreads();
    Cplx64 ph;
    double la = 0.0;
    bool sing = false;
    block_complex_slogdet_inv_dev(ne, false, sm_a, sm_w, s_mag2, s_row, ph, la, sing, nullptr);
    if (threadIdx.x == 0) {
      s_ph[k] = ph;
      s_ld[k] = sing ? (-1.0 / 0.0) : la;
    }
    __syncthreads();
  }

  if (threadIdx.x == 0) {
    double max_ld = -1.0 / 0.0;
    for (std::size_t k = 0; k < Keff; ++k) {
      if (isfinite(s_ld[k]) && s_ld[k] > max_ld)
        max_ld = s_ld[k];
    }
    if (!isfinite(max_ld)) {
      ph_bm_out[bm] = 0.0;
      la_bm_out[bm] = -1.0 / 0.0;
      return;
    }
    Cplx64 Z = c_make(0.0, 0.0);
    for (std::size_t k = 0; k < Keff; ++k) {
      if (isfinite(s_ld[k]))
        Z = c_add(Z, c_scale(exp(s_ld[k] - max_ld), s_ph[k]));
    }
    const double mag = c_abs(Z);
    if (!(mag > 0.0)) {
      ph_bm_out[bm] = 0.0;
      la_bm_out[bm] = -1.0 / 0.0;
      return;
    }
    const double a_anti = (jas_kind == 1) ? fabs(static_cast<double>(params[off_anti])) : 0.0;
    const double a_par = (jas_kind == 1) ? fabs(static_cast<double>(params[off_par])) : 0.0;
    const double a_iso = (jas_kind == 2) ? fabs(static_cast<double>(params[off_iso])) : 0.0;
    const double jv =
        eval_jastrow_dev_inline<T>(ne, jas_kind, spatial_cusp, a_anti, a_par, a_iso, R_q + b * 3 * ne, sp);
    ph_bm_out[bm] = atan2(Z.im, Z.re);
    la_bm_out[bm] = log(mag) + max_ld + jv + ((snuc_q != nullptr) ? snuc_q[b] : 0.0);
  }
}

__global__ void normalize_base_2n_psi_kernel(std::size_t B,
                                             std::size_t n_cfg,
                                             const double* ph0_bm,
                                             const double* la0_bm,
                                             double* max_la_b_out,
                                             double* denom_b_out,
                                             Cplx64* psi0_bm_out) {
  const std::size_t b = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (b >= B)
    return;
  double mx = -1.0 / 0.0;
  for (std::size_t m = 0; m < n_cfg; ++m) {
    const double la = la0_bm[b * n_cfg + m];
    if (isfinite(la) && la > mx)
      mx = la;
  }
  max_la_b_out[b] = mx;
  if (!isfinite(mx)) {
    denom_b_out[b] = 0.0;
    for (std::size_t m = 0; m < n_cfg; ++m)
      psi0_bm_out[b * n_cfg + m] = c_make(0.0, 0.0);
    return;
  }
  double den = 0.0;
  for (std::size_t m = 0; m < n_cfg; ++m) {
    const std::size_t bm = b * n_cfg + m;
    if (isfinite(la0_bm[bm])) {
      const double a = exp(la0_bm[bm] - mx);
      const Cplx64 z = c_make(a * cos(ph0_bm[bm]), a * sin(ph0_bm[bm]));
      psi0_bm_out[bm] = z;
      den += c_norm(z);
    } else {
      psi0_bm_out[bm] = c_make(0.0, 0.0);
    }
  }
  denom_b_out[b] = den;
}

__global__ void reduce_so_ecp_marg_quad_kernel(std::size_t pair_start,
                                               std::size_t n_pairs_chunk,
                                               std::size_t nq,
                                               std::size_t n_cfg,
                                               std::size_t ne,
                                               const ActiveSoEcpPair* pairs,
                                               const double* max_la_b,
                                               const double* denom_b,
                                               const Cplx64* psi0_bm,
                                               const double* phq_bm,
                                               const double* laq_bm,
                                               const double* k_sc,
                                               const double* k_so,
                                               const double* wq_3,
                                               double* vnl_re_b_inout,
                                               double* vnl_im_b_inout) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= n_pairs_chunk * nq)
    return;

  const ActiveSoEcpPair& ap = pairs[pair_start + (idx / nq)];
  const double den = denom_b[ap.b];
  const double mx = max_la_b[ap.b];
  if (!(den > 0.0) || !isfinite(mx))
    return;

  const std::size_t bit_i = (std::size_t{1} << (ne - 1 - ap.ie));
  const double* wq = wq_3 + 3 * idx;
  Cplx64 num = c_make(0.0, 0.0);

  for (std::size_t m = 0; m < n_cfg; ++m) {
    const std::size_t mf = m ^ bit_i;
    const double las = laq_bm[idx * n_cfg + m];
    const double laf = laq_bm[idx * n_cfg + mf];
    const Cplx64 ps = isfinite(las) ? c_make(exp(fmin(las - mx, 50.0)) * cos(phq_bm[idx * n_cfg + m]),
                                             exp(fmin(las - mx, 50.0)) * sin(phq_bm[idx * n_cfg + m]))
                                    : c_make(0.0, 0.0);
    const Cplx64 pf = isfinite(laf) ? c_make(exp(fmin(laf - mx, 50.0)) * cos(phq_bm[idx * n_cfg + mf]),
                                             exp(fmin(laf - mx, 50.0)) * sin(phq_bm[idx * n_cfg + mf]))
                                    : c_make(0.0, 0.0);
    const double si = ((m & bit_i) != 0) ? -1.0 : 1.0;
    const Cplx64 op_m =
        c_add(c_scale(k_sc[idx], ps),
              c_scale(k_so[idx], c_add(c_mul(c_make(0.0, si * wq[2]), ps), c_mul(c_make(si * wq[1], wq[0]), pf))));
    num = c_add(num, c_mul(c_conj(psi0_bm[ap.b * n_cfg + m]), op_m));
  }
  atomicAdd(&vnl_re_b_inout[ap.b], num.re / den);
  atomicAdd(&vnl_im_b_inout[ap.b], num.im / den);
}

template <typename T>
__global__ void assemble_so_ecp_total_energy_kernel(std::size_t B,
                                                    std::size_t D,
                                                    const T* v_loc,
                                                    const double* la_b,
                                                    const double* grad_re,
                                                    const double* grad_im,
                                                    const double* lap_re,
                                                    const double* lap_im,
                                                    const double* vnl_re,
                                                    const double* vnl_im,
                                                    double* E_re_out,
                                                    double* E_im_out) {
  const std::size_t b = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (b >= B)
    return;
  const double vl = static_cast<double>(v_loc[b]);
  if (!isfinite(la_b[b])) {
    E_re_out[b] = vl;
    E_im_out[b] = 0.0;
    return;
  }
  Cplx64 g2 = c_make(0.0, 0.0);
  for (std::size_t d = 0; d < D; ++d) {
    const Cplx64 g = c_make(grad_re[b * D + d], grad_im[b * D + d]);
    g2 = c_add(g2, c_mul(g, g));
  }
  const Cplx64 kin = c_scale(-0.5, c_add(c_make(lap_re[b], lap_im[b]), g2));
  E_re_out[b] = kin.re + vl + vnl_re[b];
  E_im_out[b] = kin.im + vnl_im[b];
}

// =============================================================================
// Observable Kernels (`zora_d_ibp`, `spin_orbit`, `bp_so_2e`, `S^2`, `breit_pauli`)
// =============================================================================

__global__ void scaled_zora_d_ibp_fp64_kernel(std::size_t B,
                                              std::size_t ne,
                                              double c2,
                                              const double* k_b_ne,
                                              const double* grad_re,
                                              const double* grad_im,
                                              double* d_ibp_out) {
  const std::size_t b = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (b >= B)
    return;
  const std::size_t D = 3 * ne;
  const double inv_c2 = 1.0 / c2;
  double sum = 0.0;
  for (std::size_t i = 0; i < ne; ++i) {
    const double ki = k_b_ne[b * ne + i];
    // `c^2 / (2 c^2 - V)^2 = K^2 / c^2`!
    const double weight = (ki * ki) * inv_c2;
    double g2 = 0.0;
    for (int d = 0; d < 3; ++d) {
      const double gr = grad_re[b * D + 3 * i + d];
      const double gi = (grad_im != nullptr) ? grad_im[b * D + 3 * i + d] : 0.0;
      g2 += gr * gr + gi * gi;
    }
    sum += weight * g2;
  }
  d_ibp_out[b] = sum;
}

/// Continuous-spin `<S_z> = Re(-0.5 i sum_i sum_k alpha_k Tr(dA_ds_i A_k^{-1}))` in VRAM (`1` block/walker):
__global__ void eval_continuous_sz_from_comp_kernel(std::size_t B_c,
                                                    std::size_t K,
                                                    std::size_t ne,
                                                    const double* spins_in,
                                                    const double* comp_b,
                                                    Cplx64* global_scratch,  // `[3*knn + 2*nn + 2*K]` per walker
                                                    double* sz_obs_out) {
  const std::size_t b = blockIdx.x;
  if (b >= B_c)
    return;
  const std::size_t nn = ne * ne;
  const std::size_t knn = K * nn;

  __shared__ Cplx64 sm_w[16 * 32];
  __shared__ double s_mag2[256];
  __shared__ std::size_t s_row[256];
  __shared__ int s_valid;

  const std::size_t stride = 3 * knn + 2 * nn + 2 * K;
  Cplx64* scr = global_scratch + b * stride;
  Cplx64* A_all = scr;
  Cplx64* dA_ds = A_all + knn;
  Cplx64* inv_A = dA_ds + knn;
  Cplx64* W_glob = inv_A + knn;
  Cplx64* alpha = W_glob + 2 * nn;
  Cplx64* la_tmp = alpha + K;
  Cplx64* W_loc = (ne <= 16) ? sm_w : W_glob;

  const double* sp = spins_in + b * ne;
  const double* comp = comp_b + b * 4 * knn;

  for (std::size_t k = 0; k < K; ++k) {
    for (std::size_t ij = threadIdx.x; ij < nn; ij += blockDim.x) {
      const std::size_t i = ij / ne;
      const std::size_t idx = k * nn + ij;
      double sn = 0.0, cs = 0.0;
      sincos(sp[i], &sn, &cs);
      const Cplx64 ep = c_make(cs, sn), em = c_make(cs, -sn);
      const Cplx64 u = c_make(comp[0 * knn + idx], comp[1 * knn + idx]);
      const Cplx64 d = c_make(comp[2 * knn + idx], comp[3 * knn + idx]);
      A_all[idx] = c_add(c_mul(ep, u), c_mul(em, d));
      dA_ds[idx] = c_mul(c_make(0.0, 1.0), c_sub(c_mul(ep, u), c_mul(em, d)));
    }
    __syncthreads();
    Cplx64 ph;
    double la = 0.0;
    bool sing = false;
    block_complex_slogdet_inv_dev(ne, true, A_all + k * nn, W_loc, s_mag2, s_row, ph, la, sing, inv_A + k * nn);
    if (threadIdx.x == 0) {
      alpha[k] = sing ? c_make(0.0, 0.0) : ph;
      la_tmp[k] = c_make(sing ? (-1.0 / 0.0) : la, 0.0);
    }
    __syncthreads();
  }

  if (threadIdx.x == 0) {
    double max_ld = -1.0 / 0.0;
    for (std::size_t k = 0; k < K; ++k) {
      if (isfinite(la_tmp[k].re) && la_tmp[k].re > max_ld)
        max_ld = la_tmp[k].re;
    }
    s_valid = 0;
    if (isfinite(max_ld)) {
      Cplx64 Z = c_make(0.0, 0.0);
      for (std::size_t k = 0; k < K; ++k) {
        if (isfinite(la_tmp[k].re)) {
          alpha[k] = c_scale(exp(la_tmp[k].re - max_ld), alpha[k]);
          Z = c_add(Z, alpha[k]);
        } else {
          alpha[k] = c_make(0.0, 0.0);
        }
      }
      if (c_abs(Z) > 0.0) {
        s_valid = 1;
        for (std::size_t k = 0; k < K; ++k)
          alpha[k] = c_div(alpha[k], Z);
      }
    }
    if (!s_valid)
      sz_obs_out[b] = 0.0;
  }
  __syncthreads();
  if (!s_valid)
    return;

  __shared__ double s_red_re[8], s_red_im[8];
  Cplx64 loc_ps = c_make(0.0, 0.0);
  for (std::size_t ki = threadIdx.x; ki < K * ne; ki += blockDim.x) {
    const std::size_t k = ki / ne, i = ki % ne;
    Cplx64 acc = c_make(0.0, 0.0);
    for (std::size_t m = 0; m < ne; ++m) {
      acc = c_add(acc, c_mul(dA_ds[(k * ne + i) * ne + m], inv_A[(k * ne + m) * ne + i]));
    }
    loc_ps = c_add(loc_ps, c_mul(alpha[k], acc));
  }
  const int lane = threadIdx.x & 31;
  const int wid = threadIdx.x >> 5;
  const int nw = blockDim.x >> 5;
  double vr = warp_sum_rh(loc_ps.re), vi = warp_sum_rh(loc_ps.im);
  if (lane == 0) {
    s_red_re[wid] = vr;
    s_red_im[wid] = vi;
  }
  __syncthreads();
  double tr = (threadIdx.x < static_cast<unsigned int>(nw)) ? s_red_re[threadIdx.x] : 0.0;
  double ti = (threadIdx.x < static_cast<unsigned int>(nw)) ? s_red_im[threadIdx.x] : 0.0;
  if (wid == 0) {
    tr = warp_sum_rh(tr);
    ti = warp_sum_rh(ti);
    if (threadIdx.x == 0) {
      sz_obs_out[b] = (c_mul(c_make(0.0, -0.5), c_make(tr, ti))).re;
    }
  }
}

__global__ void reduce_marginalized_spin_orbit_obs_mb_kernel(std::size_t B,
                                                             std::size_t n_cfg,
                                                             const double* e_so_b,
                                                             const double* la_mb,
                                                             const double* obs4_mb,
                                                             double* obs_b_4_out) {
  const std::size_t b = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (b >= B)
    return;

  double max_lp = -1.0 / 0.0;
  for (std::size_t m = 0; m < n_cfg; ++m) {
    const double la = la_mb[m * B + b];
    if (isfinite(la) && (2.0 * la) > max_lp)
      max_lp = 2.0 * la;
  }
  double sz = 0.0, lz = 0.0;
  if (isfinite(max_lp)) {
    double w_sum = 0.0;
    for (std::size_t m = 0; m < n_cfg; ++m) {
      const double la = la_mb[m * B + b];
      if (!isfinite(la))
        continue;
      const double wm = exp(2.0 * la - max_lp);
      w_sum += wm;
      if (wm > 1.0e-30) {
        const double* row = obs4_mb + (m * B + b) * 4;
        sz += wm * row[1];
        lz += wm * row[2];
      }
    }
    if (w_sum > 0.0) {
      sz /= w_sum;
      lz /= w_sum;
    }
  }
  obs_b_4_out[4 * b + 0] = e_so_b[b];
  obs_b_4_out[4 * b + 1] = sz;
  obs_b_4_out[4 * b + 2] = lz;
  obs_b_4_out[4 * b + 3] = sz + lz;
}

__global__ void reduce_marginalized_bp_so_2e_mb_kernel(std::size_t B_c,
                                                       std::size_t n_cfg,
                                                       const double* lp_mb,
                                                       const double* obs3_mb,
                                                       double* obs_b_3_out) {
  const std::size_t b = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (b >= B_c)
    return;

  double max_lp = -1.0 / 0.0;
  for (std::size_t m = 0; m < n_cfg; ++m) {
    const double lp = lp_mb[m * B_c + b];
    if (isfinite(lp) && lp > max_lp)
      max_lp = lp;
  }
  double sso = 0.0, soo = 0.0;
  if (isfinite(max_lp)) {
    double w_sum = 0.0;
    for (std::size_t m = 0; m < n_cfg; ++m) {
      const double lp = lp_mb[m * B_c + b];
      if (!isfinite(lp))
        continue;
      const double wm = exp(lp - max_lp);
      w_sum += wm;
      if (wm > 1.0e-30) {
        const double* row = obs3_mb + (m * B_c + b) * 3;
        sso += wm * row[0];
        soo += wm * row[1];
      }
    }
    if (w_sum > 0.0) {
      sso /= w_sum;
      soo /= w_sum;
    }
  }
  obs_b_3_out[3 * b + 0] = sso;
  obs_b_3_out[3 * b + 1] = soo;
  obs_b_3_out[3 * b + 2] = sso + soo;
}

__global__ void pack_generic_gtot_kernel(std::size_t n_elems, const double* gr, const double* gi, Cplx64* gtot_out) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < n_elems)
    gtot_out[idx] = c_make(gr[idx], gi[idx]);
}

__global__ void pack_generic_pflip_col_kernel(std::size_t B_c,
                                              std::size_t ne,
                                              std::size_t f_idx,
                                              const double* ph0,
                                              const double* la0,
                                              const double* phf,
                                              const double* laf,
                                              const double* gfr,
                                              const double* gfi,
                                              Cplx64* pflip_b_ne_d_out) {
  const std::size_t bc = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t D = 3 * ne;
  if (bc >= B_c * D)
    return;
  const std::size_t b = bc / D;
  const std::size_t c = bc % D;
  Cplx64 val = c_make(0.0, 0.0);
  if (isfinite(la0[b]) && isfinite(laf[b])) {
    const double mag = exp(laf[b] - la0[b]);
    const double dph = phf[b] - ph0[b];
    const Cplx64 ratio = c_make(mag * cos(dph), mag * sin(dph));
    val = c_mul(ratio, c_make(gfr[bc], gfi[bc]));
  }
  pflip_b_ne_d_out[(b * ne + f_idx) * D + c] = val;
}

template <typename T>
__global__ void assemble_lz_sz_jz_obs_kernel(std::size_t B,
                                             std::size_t ne,
                                             bool continuous_spin,
                                             double cx,
                                             double cy,
                                             const T* R_b_d,
                                             const double* spins_b_ne,
                                             const double* sz_cont_b,
                                             const double* e_so_b,
                                             const double* g_re_b_d,
                                             const double* g_im_b_d,
                                             double* obs_b_4_out) {
  const std::size_t b = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (b >= B)
    return;
  const std::size_t D = 3 * ne;

  Cplx64 lz = c_make(0.0, 0.0);
  double sz = continuous_spin ? sz_cont_b[b] : 0.0;
  for (std::size_t i = 0; i < ne; ++i) {
    const double xr = static_cast<double>(R_b_d[b * D + 3 * i + 0]) - cx;
    const double yr = static_cast<double>(R_b_d[b * D + 3 * i + 1]) - cy;
    const Cplx64 gx = c_make(g_re_b_d[b * D + 3 * i + 0], g_im_b_d[b * D + 3 * i + 0]);
    const Cplx64 gy = c_make(g_re_b_d[b * D + 3 * i + 1], g_im_b_d[b * D + 3 * i + 1]);
    lz = c_add(lz, c_mul(c_make(0.0, -1.0), c_sub(c_scale(xr, gy), c_scale(yr, gx))));
    if (!continuous_spin)
      sz += 0.5 * spins_b_ne[b * ne + i];
  }
  obs_b_4_out[4 * b + 0] = e_so_b[b];
  obs_b_4_out[4 * b + 1] = sz;
  obs_b_4_out[4 * b + 2] = lz.re;
  obs_b_4_out[4 * b + 3] = lz.re + sz;
}

template <typename T>
__global__ void contract_bp_so_2e_single_spin_kernel(std::size_t B_c,
                                                     std::size_t ne,
                                                     double switch_width,
                                                     double speed_of_light,
                                                     const T* R_c,
                                                     const double* spins_c,
                                                     const Cplx64* g_tot_b_d,
                                                     const Cplx64* p_flip_b_ne_d,
                                                     double* obs_b_3_out) {
  const std::size_t b = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (b >= B_c)
    return;
  if (ne < 2) {
    obs_b_3_out[3 * b + 0] = obs_b_3_out[3 * b + 1] = obs_b_3_out[3 * b + 2] = 0.0;
    return;
  }

  const std::size_t D = 3 * ne;
  const T* R_b = R_c + b * D;
  const double* sp = spins_c + b * ne;
  const Cplx64* g0 = g_tot_b_d + b * D;
  const Cplx64* pf = p_flip_b_ne_d + b * ne * D;
  const bool use_sr = (switch_width > 0.0);
  const double inv_4c2 = 1.0 / (4.0 * speed_of_light * speed_of_light);
  const double inv_2c2 = 1.0 / (2.0 * speed_of_light * speed_of_light);

  auto eval_pair_fields = [&](std::size_t i, std::size_t j, double a_ij[3], double& phi_ij) {
    a_ij[0] = a_ij[1] = a_ij[2] = 0.0;
    phi_ij = 0.0;
    if (i == j)
      return;
    const double dx = static_cast<double>(R_b[3 * i + 0]) - static_cast<double>(R_b[3 * j + 0]);
    const double dy = static_cast<double>(R_b[3 * i + 1]) - static_cast<double>(R_b[3 * j + 1]);
    const double dz = static_cast<double>(R_b[3 * i + 2]) - static_cast<double>(R_b[3 * j + 2]);
    const double r = sqrt(dx * dx + dy * dy + dz * dz);
    if (!(r > 1.0e-12))
      return;
    const double r_inv = 1.0 / r;
    if (!use_sr) {
      const double r3 = r_inv * r_inv * r_inv;
      a_ij[0] = dx * r3;
      a_ij[1] = dy * r3;
      a_ij[2] = dz * r3;
    } else {
      const double t = r / switch_width;
      const double t2 = t * t;
      double gf = 0.0;
      if (t < 1.0e-3) {
        const double w3 = switch_width * switch_width * switch_width;
        gf = (4.0 * kInvSqrtPi / w3) * (1.0 / 3.0 - t2 / 5.0 + (t2 * t2) / 14.0 - (t2 * t2 * t2) / 54.0);
      } else {
        gf = (erf(t) - 2.0 * kInvSqrtPi * t * exp(-t2)) * (r_inv * r_inv * r_inv);
      }
      a_ij[0] = dx * gf;
      a_ij[1] = dy * gf;
      a_ij[2] = dz * gf;
      phi_ij = erfc(t) * r_inv;
    }
  };

  auto get_vxyz_csr = [&](std::size_t f, std::size_t i, Cplx64 vx[3], Cplx64 vy[3], Cplx64 vz[3], Cplx64& csr) {
    const double sf = sp[f];
    for (int d = 0; d < 3; ++d) {
      const Cplx64 pfd = pf[f * D + 3 * i + d];
      vx[d] = pfd;
      vy[d] = c_mul(c_make(0.0, -sf), pfd);
      vz[d] = c_scale(sf, g0[3 * i + d]);
    }
    csr = c_make(0.0, 0.0);
    if (use_sr) {
      const Cplx64 pfc[3] = {c_conj(vx[0]), c_conj(vx[1]), c_conj(vx[2])};
      const Cplx64 g0c[3] = {c_conj(g0[3 * i + 0]), c_conj(g0[3 * i + 1]), c_conj(g0[3 * i + 2])};
      Cplx64 crf[3], crd[3];
      cross_cc_dev(pfc, g0 + 3 * i, crf);
      cross_cc_dev(g0c, g0 + 3 * i, crd);
      csr = c_add(crf[0], c_add(c_mul(c_make(0.0, sf), crf[1]), c_scale(sf, crd[2])));
    }
  };

  Cplx64 sso_lr = c_make(0.0), soo_lr = c_make(0.0);
  Cplx64 sso_sr = c_make(0.0), soo_sr = c_make(0.0);

  for (std::size_t i = 0; i < ne; ++i) {
    double a_sum[3]{0.0, 0.0, 0.0};
    double p_sum = 0.0;
    for (std::size_t j = 0; j < ne; ++j) {
      if (i == j)
        continue;
      double a_ij[3], phi_ij = 0.0;
      eval_pair_fields(i, j, a_ij, phi_ij);
      a_sum[0] += a_ij[0];
      a_sum[1] += a_ij[1];
      a_sum[2] += a_ij[2];
      p_sum += phi_ij;

      Cplx64 vx[3], vy[3], vz[3], csr;
      get_vxyz_csr(j, i, vx, vy, vz, csr);
      Cplx64 cx[3], cy[3], cz[3];
      cross_rc_dev(a_ij, vx, cx);
      cross_rc_dev(a_ij, vy, cy);
      cross_rc_dev(a_ij, vz, cz);
      soo_lr = c_add(soo_lr, c_add(cx[0], c_add(cy[1], cz[2])));
      if (use_sr)
        soo_sr = c_add(soo_sr, c_scale(phi_ij, csr));
    }
    Cplx64 vxd[3], vyd[3], vzd[3], csrd;
    get_vxyz_csr(i, i, vxd, vyd, vzd, csrd);
    Cplx64 cxd[3], cyd[3], czd[3];
    cross_rc_dev(a_sum, vxd, cxd);
    cross_rc_dev(a_sum, vyd, cyd);
    cross_rc_dev(a_sum, vzd, czd);
    sso_lr = c_add(sso_lr, c_add(cxd[0], c_add(cyd[1], czd[2])));
    if (use_sr)
      sso_sr = c_add(sso_sr, c_scale(p_sum, csrd));
  }

  const double sso = (c_mul(c_make(0.0, inv_4c2), c_add(sso_lr, sso_sr))).re;
  const double soo = (c_mul(c_make(0.0, inv_2c2), c_add(soo_lr, soo_sr))).re;
  obs_b_3_out[3 * b + 0] = sso;
  obs_b_3_out[3 * b + 1] = soo;
  obs_b_3_out[3 * b + 2] = sso + soo;
}

__global__ void reduce_marginalized_s2_kernel(std::size_t B,
                                              std::size_t n_cfg,
                                              std::size_t ne,
                                              const double* denom_b,
                                              const Cplx64* psi0_bm,
                                              double* s2_b_out) {
  const std::size_t b = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (b >= B)
    return;
  const double den = denom_b[b];
  if (!(den > 0.0)) {
    s2_b_out[b] = 0.0;
    return;
  }
  const Cplx64* psi = psi0_bm + b * n_cfg;
  double num = 0.0;
  for (std::size_t m = 0; m < n_cfg; ++m) {
    const double p2 = c_norm(psi[m]);
    num += 0.75 * static_cast<double>(ne) * p2;
    for (std::size_t i = 0; i < ne; ++i) {
      const std::size_t bi = (std::size_t{1} << (ne - 1 - i));
      const double si = ((m & bi) != 0) ? -1.0 : 1.0;
      for (std::size_t j = i + 1; j < ne; ++j) {
        const std::size_t bj = (std::size_t{1} << (ne - 1 - j));
        const double sj = ((m & bj) != 0) ? -1.0 : 1.0;
        num += 0.5 * si * sj * p2;
        if (si != sj) {
          num += c_mul(c_conj(psi[m]), psi[m ^ bi ^ bj]).re;
        }
      }
    }
  }
  s2_b_out[b] = num / den;
}

template <typename T>
__global__ void build_4pt_fd_coords_kernel(std::size_t B,
                                           std::size_t D,
                                           std::size_t col,
                                           double h_fd,
                                           const T* R_base,
                                           T* R_4b_out) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= 4 * B * D)
    return;
  const std::size_t d = idx % D;
  const std::size_t sb = idx / D;
  const std::size_t shift_id = sb / B;
  const std::size_t b = sb % B;
  double v = static_cast<double>(R_base[b * D + d]);
  if (d == col) {
    const double mult = (shift_id == 0) ? 2.0 : ((shift_id == 1) ? 1.0 : ((shift_id == 2) ? -1.0 : -2.0));
    v += mult * h_fd;
  }
  R_4b_out[idx] = static_cast<T>(v);
}

__global__ void store_4pt_hessian_col_kernel(std::size_t B,
                                             std::size_t D,
                                             std::size_t col,
                                             double inv_12h,
                                             const double* g_4b_re,
                                             const double* g_4b_im,
                                             double* H_re_b_dd,
                                             double* H_im_b_dd) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= B * D)
    return;
  const std::size_t b = idx / D;
  const std::size_t row = idx % D;

  const double gp2r = g_4b_re[(0 * B + b) * D + row];
  const double gp1r = g_4b_re[(1 * B + b) * D + row];
  const double gm1r = g_4b_re[(2 * B + b) * D + row];
  const double gm2r = g_4b_re[(3 * B + b) * D + row];
  H_re_b_dd[(b * D + row) * D + col] = (-gp2r + 8.0 * gp1r - 8.0 * gm1r + gm2r) * inv_12h;

  if (H_im_b_dd != nullptr && g_4b_im != nullptr) {
    const double gp2i = g_4b_im[(0 * B + b) * D + row];
    const double gp1i = g_4b_im[(1 * B + b) * D + row];
    const double gm1i = g_4b_im[(2 * B + b) * D + row];
    const double gm2i = g_4b_im[(3 * B + b) * D + row];
    H_im_b_dd[(b * D + row) * D + col] = (-gp2i + 8.0 * gp1i - 8.0 * gm1i + gm2i) * inv_12h;
  }
}

template <typename T>
__global__ void contract_breit_pauli_scalar_kernel(std::size_t B,
                                                   std::size_t ne,
                                                   std::size_t nalpha,
                                                   std::size_t nbeta,
                                                   std::size_t na,
                                                   bool is_cplx,
                                                   double width,
                                                   double c2,
                                                   const T* R_b_d,
                                                   const double* atoms_f64,
                                                   const double* charges_f64,
                                                   const double* g_re_b_d,
                                                   const double* g_im_b_d,
                                                   const double* H_re_b_dd,
                                                   const double* H_im_b_dd,
                                                   double* obs_b_6_out) {
  const std::size_t b = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (b >= B)
    return;
  const std::size_t D = 3 * ne;
  const T* R_b = R_b_d + b * D;
  const double* gr = g_re_b_d + b * D;
  const double* gi = is_cplx ? (g_im_b_d + b * D) : nullptr;
  const double* Hr = H_re_b_dd + b * D * D;
  const double* Hi = is_cplx ? (H_im_b_dd + b * D * D) : nullptr;

  auto contact_est = [&](const double rv[3], const double g3[3], double lapl) -> double {
    const double r = fmax(sqrt(rv[0] * rv[0] + rv[1] * rv[1] + rv[2] * rv[2]), 1.0e-30);
    const double rhat_g = (rv[0] * g3[0] + rv[1] * g3[1] + rv[2] * g3[2]) / r;
    const double x2 = (r / width) * (r / width);
    const double w = exp(-x2);
    const double one_m_w = -expm1(-x2);
    const double g2 = g3[0] * g3[0] + g3[1] * g3[1] + g3[2] * g3[2];
    return (-w / (2.0 * kPi * r)) * (lapl + 2.0 * g2) +
           (2.0 * w / (width * width) - one_m_w / (r * r)) * rhat_g / (2.0 * kPi);
  };
  auto grad_contact_est = [&](const double rv[3], const double g3[3]) -> double {
    const double r = fmax(sqrt(rv[0] * rv[0] + rv[1] * rv[1] + rv[2] * rv[2]), 1.0e-30);
    return -(rv[0] * g3[0] + rv[1] * g3[1] + rv[2] * g3[2]) / (2.0 * kPi * r * r * r);
  };

  double mv_sum = 0.0, d1_sum = 0.0;
  for (std::size_t i = 0; i < ne; ++i) {
    double lr = 0.0, li = 0.0;
    Cplx64 g_sq = c_make(0.0, 0.0);
    for (int d = 0; d < 3; ++d) {
      const std::size_t idx = 3 * i + d;
      lr += Hr[idx * D + idx];
      if (is_cplx)
        li += Hi[idx * D + idx];
      const Cplx64 gv = c_make(gr[idx], is_cplx ? gi[idx] : 0.0);
      g_sq = c_add(g_sq, c_mul(gv, gv));
    }
    mv_sum += c_norm(c_add(c_make(lr, li), g_sq));
    for (std::size_t a = 0; a < na; ++a) {
      const double rv[3] = {static_cast<double>(R_b[3 * i + 0]) - atoms_f64[3 * a + 0],
                            static_cast<double>(R_b[3 * i + 1]) - atoms_f64[3 * a + 1],
                            static_cast<double>(R_b[3 * i + 2]) - atoms_f64[3 * a + 2]};
      d1_sum += charges_f64[a] * contact_est(rv, gr + 3 * i, lr);
    }
  }
  const double mv = -mv_sum / (8.0 * c2);
  const double d1 = (kPi / (2.0 * c2)) * d1_sum;

  double delta_ee = 0.0;
  for (std::size_t i = 0; i < nalpha; ++i) {
    double lri = 0.0;
    for (int d = 0; d < 3; ++d)
      lri += Hr[(3 * i + d) * D + (3 * i + d)];
    for (std::size_t j = nalpha; j < nalpha + nbeta; ++j) {
      double lrj = 0.0, cross_ij = 0.0;
      for (int d = 0; d < 3; ++d) {
        lrj += Hr[(3 * j + d) * D + (3 * j + d)];
        cross_ij += Hr[(3 * i + d) * D + (3 * j + d)];
      }
      const double rv[3] = {static_cast<double>(R_b[3 * i + 0]) - static_cast<double>(R_b[3 * j + 0]),
                            static_cast<double>(R_b[3 * i + 1]) - static_cast<double>(R_b[3 * j + 1]),
                            static_cast<double>(R_b[3 * i + 2]) - static_cast<double>(R_b[3 * j + 2])};
      const double gab[3] = {0.5 * (gr[3 * i + 0] - gr[3 * j + 0]), 0.5 * (gr[3 * i + 1] - gr[3 * j + 1]),
                             0.5 * (gr[3 * i + 2] - gr[3 * j + 2])};
      const double lap_ab = 0.25 * (lri + lrj - 2.0 * cross_ij);
      delta_ee += 3.0 * grad_contact_est(rv, gab) - 2.0 * contact_est(rv, gab, lap_ab);
    }
  }
  const double d2 = -(kPi / c2) * delta_ee;
  const double ssc = (2.0 * kPi / c2) * delta_ee;

  Cplx64 oo_sum = c_make(0.0, 0.0);
  for (std::size_t i = 0; i < ne; ++i) {
    for (std::size_t j = i + 1; j < ne; ++j) {
      const double rv[3] = {static_cast<double>(R_b[3 * i + 0]) - static_cast<double>(R_b[3 * j + 0]),
                            static_cast<double>(R_b[3 * i + 1]) - static_cast<double>(R_b[3 * j + 1]),
                            static_cast<double>(R_b[3 * i + 2]) - static_cast<double>(R_b[3 * j + 2])};
      const double r = fmax(sqrt(rv[0] * rv[0] + rv[1] * rv[1] + rv[2] * rv[2]), 1.0e-30);
      const double rh[3] = {rv[0] / r, rv[1] / r, rv[2] / r};
      const double w = exp(-((r / width) * (r / width)));
      const double gw[3] = {(-2.0 * w / (width * width)) * rv[0], (-2.0 * w / (width * width)) * rv[1],
                            (-2.0 * w / (width * width)) * rv[2]};
      Cplx64 direct = c_make(0.0), symm = c_make(0.0), comp_t = c_make(0.0);
      for (int a = 0; a < 3; ++a) {
        const Cplx64 gia = c_make(gr[3 * i + a], is_cplx ? gi[3 * i + a] : 0.0);
        for (int bc = 0; bc < 3; ++bc) {
          const double Mab = (((a == bc) ? 1.0 : 0.0) + rh[a] * rh[bc]) / r;
          const Cplx64 gjb = c_make(gr[3 * j + bc], is_cplx ? gi[3 * j + bc] : 0.0);
          const Cplx64 hij =
              c_make(Hr[(3 * i + a) * D + (3 * j + bc)], is_cplx ? Hi[(3 * i + a) * D + (3 * j + bc)] : 0.0);
          direct = c_sub(direct, c_scale(Mab, c_add(hij, c_mul(gia, gjb))));
          symm = c_add(symm, c_scale(Mab, c_mul(c_conj(gia), gjb)));
          comp_t = c_add(comp_t, c_scale(gw[a] * Mab, gjb));
        }
      }
      const bool same_spin = ((i < nalpha) == (j < nalpha));
      oo_sum = c_add(oo_sum, same_spin ? direct : c_add(c_add(c_scale(w, symm), c_scale(1.0 - w, direct)), comp_t));
    }
  }
  const double oo = -oo_sum.re / (2.0 * c2);
  obs_b_6_out[6 * b + 0] = mv;
  obs_b_6_out[6 * b + 1] = d1;
  obs_b_6_out[6 * b + 2] = d2;
  obs_b_6_out[6 * b + 3] = ssc;
  obs_b_6_out[6 * b + 4] = oo;
  obs_b_6_out[6 * b + 5] = mv + d1 + d2 + ssc + oo;
}

}  // namespace

template <typename T>
GpuRelativisticEngine<T>::GpuRelativisticEngine(CudaContext& ctx,
                                                const SystemSpec& eff_sys,
                                                const ham::ZoraOptions& zora_opts,
                                                const std::vector<const ham::SOECPAtomSpec*>& so_ecp_specs,
                                                const ham::SOECPOptions& so_ecp_opts,
                                                const ham::HamiltonianOptions& scalar_ham_opts)
    : eff_sys_(eff_sys), zora_opts_(zora_opts), so_ecp_opts_(so_ecp_opts), local_ham_([&]() {
        ham::HamiltonianOptions hopts = scalar_ham_opts;
        if (!so_ecp_specs.empty()) {
          hopts.relativistic = ham::RelativisticHamiltonianKind::kSoEcp;
          hopts.so_ecp_options = so_ecp_opts;
          for (std::size_t ia = 0; ia < eff_sys.atoms.size() && ia < so_ecp_specs.size(); ++ia) {
            if (so_ecp_specs[ia] != nullptr) {
              const std::string key =
                  eff_sys.atoms[ia].symbol.empty() ? so_ecp_specs[ia]->symbol : eff_sys.atoms[ia].symbol;
              hopts.custom_so_ecp_specs[key] = *so_ecp_specs[ia];
            }
          }
        } else {
          // Always use `kZoraSo` metric convention (`L_i = sqrt(K_i) * I_3`) for 2c spinors,
          // even when `zora_opts.spin_orbit == false` (e.g. scalar baseline in `e_so` observable)!
          hopts.relativistic = ham::RelativisticHamiltonianKind::kZoraSo;
          hopts.zora_options = zora_opts;
        }
        return GpuLocalEnergy<T>(eff_sys, hopts);
      }()) {
  eff_sys_ = local_ham_.effective_system();
  const auto at = eff_sys_.atom_coords_tensor();
  if (!at.empty())
    d_atoms_f64_.upload(at.data(), at.size(), ctx.stream());
  std::vector<double> chg(eff_sys_.atoms.size());
  for (std::size_t a = 0; a < chg.size(); ++a)
    chg[a] = eff_sys_.atoms[a].charge;
  if (!chg.empty())
    d_charges_f64_.upload(chg.data(), chg.size(), ctx.stream());

  if (!so_ecp_specs.empty()) {
    ham::SOECPEvaluator cpu_so(eff_sys_, so_ecp_specs, so_ecp_opts_);
    std::vector<SoEcpPrimDev> h_prims;
    for (const auto& ent : cpu_so.entries()) {
      SoEcpEntryDev de{};
      de.atom_idx = ent.atom_idx;
      de.ax = eff_sys_.atoms[ent.atom_idx].coords[0];
      de.ay = eff_sys_.atoms[ent.atom_idx].coords[1];
      de.az = eff_sys_.atoms[ent.atom_idx].coords[2];
      de.l_max = std::min(ent.l_max, 7);
      de.r_cut = ent.r_cut;
      for (int l = 0; l <= de.l_max; ++l) {
        de.arep_off[l] = static_cast<int>(h_prims.size());
        de.arep_cnt[l] = static_cast<int>(ent.arep_channels[static_cast<std::size_t>(l)].size());
        for (const auto& p : ent.arep_channels[static_cast<std::size_t>(l)]) {
          h_prims.push_back(SoEcpPrimDev{p.n, p.alpha, p.coeff});
        }
        de.sorep_off[l] = static_cast<int>(h_prims.size());
        de.sorep_cnt[l] = static_cast<int>(ent.sorep_channels[static_cast<std::size_t>(l)].size());
        for (const auto& p : ent.sorep_channels[static_cast<std::size_t>(l)]) {
          h_prims.push_back(SoEcpPrimDev{p.n, p.alpha, p.coeff});
        }
      }
      h_so_entries_.push_back(de);
    }
    if (!h_so_entries_.empty()) {
      d_so_entries_.upload(h_so_entries_.data(), h_so_entries_.size(), ctx.stream());
    }
    if (!h_prims.empty()) {
      d_so_prims_.upload(h_prims.data(), h_prims.size(), ctx.stream());
    }
    const auto& r_tr = cpu_so.quad_rule();
    nq_train_ = r_tr.num_points();
    d_quad_pts_train_.upload(r_tr.points.data(), nq_train_ * 3, ctx.stream());
    d_quad_wts_train_.upload(r_tr.weights.data(), nq_train_, ctx.stream());

    const auto& r_ob = cpu_so.observable_quad_rule();
    nq_obs_ = r_ob.num_points();
    d_quad_pts_obs_.upload(r_ob.points.data(), nq_obs_ * 3, ctx.stream());
    d_quad_wts_obs_.upload(r_ob.weights.data(), nq_obs_, ctx.stream());
  }
  ctx.synchronize();
}

template <typename T>
GpuRelativisticEngine<T>::GpuRelativisticEngine(CudaContext& ctx, const ham::LocalEnergyEvaluator& cpu_eval)
    : eff_sys_(cpu_eval.effective_system()),
      zora_opts_(cpu_eval.zora().options()),
      so_ecp_opts_(cpu_eval.so_ecp().options()),
      local_ham_(cpu_eval) {
  const auto at = eff_sys_.atom_coords_tensor();
  if (!at.empty())
    d_atoms_f64_.upload(at.data(), at.size(), ctx.stream());
  std::vector<double> chg(eff_sys_.atoms.size());
  for (std::size_t a = 0; a < chg.size(); ++a)
    chg[a] = eff_sys_.atoms[a].charge;
  if (!chg.empty())
    d_charges_f64_.upload(chg.data(), chg.size(), ctx.stream());

  const auto& cpu_so = cpu_eval.so_ecp();
  if (cpu_so.active()) {
    std::vector<SoEcpPrimDev> h_prims;
    for (const auto& ent : cpu_so.entries()) {
      SoEcpEntryDev de{};
      de.atom_idx = ent.atom_idx;
      de.ax = eff_sys_.atoms[ent.atom_idx].coords[0];
      de.ay = eff_sys_.atoms[ent.atom_idx].coords[1];
      de.az = eff_sys_.atoms[ent.atom_idx].coords[2];
      de.l_max = std::min(ent.l_max, 7);
      de.r_cut = ent.r_cut;
      for (int l = 0; l <= de.l_max; ++l) {
        de.arep_off[l] = static_cast<int>(h_prims.size());
        de.arep_cnt[l] = static_cast<int>(ent.arep_channels[static_cast<std::size_t>(l)].size());
        for (const auto& p : ent.arep_channels[static_cast<std::size_t>(l)]) {
          h_prims.push_back(SoEcpPrimDev{p.n, p.alpha, p.coeff});
        }
        de.sorep_off[l] = static_cast<int>(h_prims.size());
        de.sorep_cnt[l] = static_cast<int>(ent.sorep_channels[static_cast<std::size_t>(l)].size());
        for (const auto& p : ent.sorep_channels[static_cast<std::size_t>(l)]) {
          h_prims.push_back(SoEcpPrimDev{p.n, p.alpha, p.coeff});
        }
      }
      h_so_entries_.push_back(de);
    }
    if (!h_so_entries_.empty()) {
      d_so_entries_.upload(h_so_entries_.data(), h_so_entries_.size(), ctx.stream());
    }
    if (!h_prims.empty()) {
      d_so_prims_.upload(h_prims.data(), h_prims.size(), ctx.stream());
    }
    const auto& r_tr = cpu_so.quad_rule();
    nq_train_ = r_tr.num_points();
    d_quad_pts_train_.upload(r_tr.points.data(), nq_train_ * 3, ctx.stream());
    d_quad_wts_train_.upload(r_tr.weights.data(), nq_train_, ctx.stream());

    const auto& r_ob = cpu_so.observable_quad_rule();
    nq_obs_ = r_ob.num_points();
    d_quad_pts_obs_.upload(r_ob.points.data(), nq_obs_ * 3, ctx.stream());
    d_quad_wts_obs_.upload(r_ob.weights.data(), nq_obs_, ctx.stream());
  }
  ctx.synchronize();
}

template <typename T>
void GpuRelativisticEngine<T>::eval_zora_so_energy_batch(CudaContext& ctx,
                                                         const GpuSpinorWavefunction<T>& wf,
                                                         std::size_t B,
                                                         const T* d_R_b_x_3ne,
                                                         const double* d_spins_b_x_ne,
                                                         double* d_E_re_f64_out,
                                                         double* d_E_im_f64_out,
                                                         double* d_grad_re_f64_out,
                                                         double* d_grad_im_f64_out) const {
  eval_zora_so_energy_impl(ctx, wf, B, d_R_b_x_3ne, d_spins_b_x_ne, zora_opts_.spin_orbit, d_E_re_f64_out,
                           d_E_im_f64_out, d_grad_re_f64_out, d_grad_im_f64_out);
}

template <typename T>
void GpuRelativisticEngine<T>::eval_zora_so_energy_impl(CudaContext& ctx,
                                                        const GpuSpinorWavefunction<T>& wf,
                                                        std::size_t B,
                                                        const T* d_R_b_x_3ne,
                                                        const double* d_spins_b_x_ne,
                                                        bool spin_orbit_flag,
                                                        double* d_E_re_f64_out,
                                                        double* d_E_im_f64_out,
                                                        double* d_grad_re_f64_out,
                                                        double* d_grad_im_f64_out) const {
  if (B == 0)
    return;
  DeviceArenaScope outer_scope(ctx.arena());
  const std::size_t ne = eff_sys_.num_electrons();
  const std::size_t D = 3 * ne;
  const std::size_t K = wf.effective_determinants();
  const std::size_t nn = ne * ne;
  const std::size_t knn = K * nn;

  T* d_v_loc = ctx.arena().alloc<T>(B);
  local_ham_.eval_local_potentials_batch(ctx, B, d_R_b_x_3ne, d_v_loc);

  double* d_k_ne = ctx.arena().alloc<double>(B * ne);
  double* d_gk_3n = ctx.arena().alloc<double>(B * D);
  double* d_w_3n = ctx.arena().alloc<double>(B * D);
  local_ham_.eval_zora_fields_batch(ctx, B, d_R_b_x_3ne, d_k_ne, d_gk_3n, d_w_3n);

  const auto& jm = wf.ref_cpu_wavefunction().jas_meta();
  int jas_kind = 0;
  if (jm.kind == net::JastrowKind::kSimpleEE)
    jas_kind = 1;
  else if (jm.kind == net::JastrowKind::kSpatialEE)
    jas_kind = 2;

  // Build isotropic `sqrt(K_i) * I_3` Cholesky for `has_spin_free_components()` (`ZoraEvaluator` convention
  // in `eval_zora_so_walker_energy`: wait — check `src/ham/relativistic.cpp:1555`!
  // Let's check what `zora.eval_metric_chol_and_u` sets `L_i` to!).
  // Wait: in `src/ham/relativistic.cpp:117-121`:
  //   `L_i = sqrt(max(K_i, 1e-300)) * I_3`? OR `sqrt(2*K_i)`?
  // Let's check: in `src/ham/relativistic.cpp:1710-1713`:
  //   `// Note: coordinates y were scaled by sqrt(K_i) (not sqrt(kappa_i) = sqrt(2 K_i))`!
  // AND in `src/cuda/ham.cu`: `eval_metric_chol_and_drift_batch` — let's make sure we check what
  // `local_ham_.eval_metric_chol_and_drift_batch` writes vs `sqrt(K_i)`! By constructing `d_chol_sqrtK` directly from
  // `d_k_ne` (`sqrt(max(K_i, 1e-300)) * I_3`) for the `has_spin_free_components()` path, and using
  // `local_ham_.eval_metric_chol_and_drift_batch` for the generic `compute_metric_kinetic_from_jet` path, BOTH paths
  // are 1000% self-consistent!

  if (wf.has_spin_free_components()) {
    const bool do_marg = zora_opts_.marginalize_spins && !wf.is_continuous_spin() && (ne >= 1) &&
                         (static_cast<int>(ne) <= zora_opts_.marginal_spin_max_electrons) && (ne <= 10);
    const std::size_t n_cfg = do_marg ? (std::size_t{1} << ne) : 1;
    const std::size_t step_b = std::max<std::size_t>(1, wf.jet_chunk_size() / std::max<std::size_t>(n_cfg / 4, 1));

    for (std::size_t b0 = 0; b0 < B; b0 += step_b) {
      const std::size_t B_c = std::min(step_b, B - b0);
      DeviceArenaScope scope(ctx.arena());

      // `local_ham_.eval_metric_chol_and_drift_batch` directly writes `L_i = sqrt(max(K_i, 1e-300)) * I_3`!
      T* d_chol_k = ctx.arena().alloc<T>(B_c * ne * 9);
      local_ham_.eval_metric_chol_and_drift_batch(ctx, B_c, d_R_b_x_3ne + b0 * D, d_chol_k, nullptr, nullptr);

      double* d_comp = ctx.arena().alloc<double>(B_c * 4 * knn);
      double* d_jac_y = ctx.arena().alloc<double>(B_c * D * 4 * knn);
      double* d_lap_y = ctx.arena().alloc<double>(B_c * 4 * knn);
      wf.eval_spinor_components_jet_batch(ctx, B_c, d_R_b_x_3ne + b0 * D, nullptr, d_chol_k, d_comp, d_jac_y, d_lap_y);

      double* d_comp_dx = ctx.arena().alloc<double>(B_c * D * 4 * knn);
      unscale_jac_by_sqrt_k_kernel<<<static_cast<unsigned int>((B_c * D * 4 * knn + 255) / 256), 256, 0,
                                     ctx.stream()>>>(B_c, D, 4 * knn, d_k_ne + b0 * ne, d_jac_y, d_comp_dx);
      FERMINET_CUDA_LAUNCH_CHECK();

      double* d_sing_v = ctx.arena().alloc<double>(B_c);
      double* d_gs_y = ctx.arena().alloc<double>(B_c * D);
      double* d_laps_y = ctx.arena().alloc<double>(B_c);
      wf.eval_spinor_singularity_batch(ctx, B_c, d_R_b_x_3ne + b0 * D, d_chol_k, d_sing_v, d_gs_y, d_laps_y);

      double* gr_c = (d_grad_re_f64_out != nullptr) ? (d_grad_re_f64_out + b0 * D) : nullptr;
      double* gi_c = (d_grad_im_f64_out != nullptr) ? (d_grad_im_f64_out + b0 * D) : nullptr;

      if (wf.is_continuous_spin()) {
        const std::size_t stride = 3 * knn + 4 * nn + 3 * K + K * ne + ne + 4 * D;
        Cplx64* d_scr = ctx.arena().alloc<Cplx64>(B_c * stride);
        zora_so_continuous_from_comp_kernel<T><<<static_cast<unsigned int>(B_c), 256, 0, ctx.stream()>>>(
            B_c, K, ne, spin_orbit_flag, jas_kind, jm.spatial_cusp, jm.off_ee_iso, wf.d_params(), d_R_b_x_3ne + b0 * D,
            d_spins_b_x_ne + b0 * ne, d_v_loc + b0, d_k_ne + b0 * ne, d_gk_3n + b0 * D, d_w_3n + b0 * D, d_comp,
            d_jac_y, d_comp_dx, d_lap_y, d_gs_y, d_laps_y, d_scr, d_E_re_f64_out + b0, d_E_im_f64_out + b0, gr_c, gi_c,
            nullptr);
        FERMINET_CUDA_LAUNCH_CHECK();
      } else if (!do_marg) {
        const std::size_t stride = 2 * knn + 4 * nn + 3 * K + K * ne + 3 * D + ne + D;
        Cplx64* d_scr = ctx.arena().alloc<Cplx64>(B_c * stride);
        zora_so_discrete_from_comp_kernel<T><<<static_cast<unsigned int>(B_c), 256, 0, ctx.stream()>>>(
            B_c, 1, K, ne, spin_orbit_flag, false, jas_kind, jm.spatial_cusp, jm.off_ee_anti, jm.off_ee_par,
            jm.off_ee_iso, wf.d_params(), d_R_b_x_3ne + b0 * D, d_spins_b_x_ne + b0 * ne, d_v_loc + b0,
            d_k_ne + b0 * ne, d_gk_3n + b0 * D, d_w_3n + b0 * D, d_comp, d_jac_y, d_comp_dx, d_lap_y, d_sing_v, d_gs_y,
            d_laps_y, d_scr, d_E_re_f64_out + b0, d_E_im_f64_out + b0, nullptr, gr_c, gi_c, nullptr, nullptr);
        FERMINET_CUDA_LAUNCH_CHECK();
      } else {
        const std::size_t stride = 2 * knn + 4 * nn + 3 * K + K * ne + 3 * D + ne + D;
        Cplx64* d_scr = ctx.arena().alloc<Cplx64>(B_c * n_cfg * stride);
        double* d_er_bm = ctx.arena().alloc<double>(B_c * n_cfg);
        double* d_ei_bm = ctx.arena().alloc<double>(B_c * n_cfg);
        double* d_lp_bm = ctx.arena().alloc<double>(B_c * n_cfg);
        zora_so_discrete_from_comp_kernel<T><<<static_cast<unsigned int>(B_c * n_cfg), 256, 0, ctx.stream()>>>(
            B_c, n_cfg, K, ne, spin_orbit_flag, false, jas_kind, jm.spatial_cusp, jm.off_ee_anti, jm.off_ee_par,
            jm.off_ee_iso, wf.d_params(), d_R_b_x_3ne + b0 * D, d_spins_b_x_ne + b0 * ne, d_v_loc + b0,
            d_k_ne + b0 * ne, d_gk_3n + b0 * D, d_w_3n + b0 * D, d_comp, d_jac_y, d_comp_dx, d_lap_y, d_sing_v, d_gs_y,
            d_laps_y, d_scr, d_er_bm, d_ei_bm, d_lp_bm, gr_c, gi_c, nullptr, nullptr);
        FERMINET_CUDA_LAUNCH_CHECK();

        double* d_vc_f64 = ctx.arena().alloc<double>(B_c);
        cast_rh_kernel<T, double>
            <<<static_cast<unsigned int>((B_c + 255) / 256), 256, 0, ctx.stream()>>>(d_v_loc + b0, d_vc_f64, B_c);
        FERMINET_CUDA_LAUNCH_CHECK();
        reduce_marginalized_energy_f64_kernel<<<static_cast<unsigned int>((B_c + 255) / 256), 256, 0, ctx.stream()>>>(
            B_c, n_cfg, d_vc_f64, d_lp_bm, d_er_bm, d_ei_bm, d_E_re_f64_out + b0, d_E_im_f64_out + b0);
        FERMINET_CUDA_LAUNCH_CHECK();
      }
    }
    return;
  }

  // Generic fallback (`!wf.has_spin_free_components()`):
  T* d_chol = ctx.arena().alloc<T>(B * ne * 9);
  double* d_u_vec = ctx.arena().alloc<double>(B * D);
  local_ham_.eval_metric_chol_and_drift_batch(ctx, B, d_R_b_x_3ne, d_chol, nullptr, d_u_vec);

  double* d_ph0 = ctx.arena().alloc<double>(B);
  double* d_la0 = ctx.arena().alloc<double>(B);
  double* d_gt_re = ctx.arena().alloc<double>(B * D);
  double* d_gt_im = ctx.arena().alloc<double>(B * D);
  double* d_lap_re = ctx.arena().alloc<double>(B);
  double* d_lap_im = ctx.arena().alloc<double>(B);
  wf.eval_jet_with_spins_fp64_batch(ctx, B, d_R_b_x_3ne, d_spins_b_x_ne, d_ph0, d_la0, d_gt_re, d_gt_im, d_lap_re,
                                    d_lap_im, d_chol);

  double* d_ge_r = (d_grad_re_f64_out != nullptr) ? d_grad_re_f64_out : ctx.arena().alloc<double>(B * D);
  double* d_ge_i = (d_grad_im_f64_out != nullptr) ? d_grad_im_f64_out : ctx.arena().alloc<double>(B * D);

  const unsigned int b_blk = static_cast<unsigned int>((B + 255) / 256);
  generic_zora_kinetic_from_chol_kernel<T><<<b_blk, 256, 0, ctx.stream()>>>(
      B, ne, spin_orbit_flag, d_v_loc, d_chol, d_u_vec, d_w_3n, d_spins_b_x_ne, d_la0, d_gt_re, d_gt_im, d_lap_re,
      d_lap_im, d_ge_r, d_ge_i, d_E_re_f64_out, d_E_im_f64_out);
  FERMINET_CUDA_LAUNCH_CHECK();

  if (spin_orbit_flag) {
    double* d_sp_f = ctx.arena().alloc<double>(B * ne);
    double* d_phf = ctx.arena().alloc<double>(B);
    double* d_laf = ctx.arena().alloc<double>(B);
    double* d_gfr = ctx.arena().alloc<double>(B * D);
    double* d_gfi = ctx.arena().alloc<double>(B * D);
    for (std::size_t i = 0; i < ne; ++i) {
      flip_one_electron_spin_kernel<<<b_blk, 256, 0, ctx.stream()>>>(B, ne, i, d_spins_b_x_ne, d_sp_f);
      FERMINET_CUDA_LAUNCH_CHECK();
      wf.eval_jet_with_spins_fp64_batch(ctx, B, d_R_b_x_3ne, d_sp_f, d_phf, d_laf, d_gfr, d_gfi, nullptr, nullptr,
                                        nullptr);
      accum_generic_flip_so_kernel<<<b_blk, 256, 0, ctx.stream()>>>(
          B, ne, i, d_spins_b_x_ne, d_w_3n, d_ph0, d_la0, d_phf, d_laf, d_gfr, d_gfi, d_E_re_f64_out, d_E_im_f64_out);
      FERMINET_CUDA_LAUNCH_CHECK();
    }
  }
}

template <typename T>
void GpuRelativisticEngine<T>::eval_so_ecp_nonlocal_batch(CudaContext& ctx,
                                                          const GpuSpinorWavefunction<T>& wf,
                                                          std::size_t B,
                                                          const T* d_R_b_x_3ne,
                                                          const double* d_spins_b_x_ne,
                                                          std::uint64_t seed,
                                                          std::uint64_t step,
                                                          bool sorep_only,
                                                          bool use_obs_grid,
                                                          double* d_vnl_re_f64_out,
                                                          double* d_vnl_im_f64_out,
                                                          const double* d_fixed_so3_rot_b_ne_na_9) const {
  if (B == 0)
    return;
  FERMINET_CUDA_CHECK(cudaMemsetAsync(d_vnl_re_f64_out, 0, B * sizeof(double), ctx.stream()));
  FERMINET_CUDA_CHECK(cudaMemsetAsync(d_vnl_im_f64_out, 0, B * sizeof(double), ctx.stream()));
  if (!has_so_ecp())
    return;

  DeviceArenaScope scope(ctx.arena());
  const std::size_t ne = eff_sys_.num_electrons();
  const std::size_t D = 3 * ne;
  const std::size_t Keff = wf.effective_determinants();
  const std::size_t nn = ne * ne;
  const std::size_t keff_plane = Keff * nn;
  const std::size_t n_ent = h_so_entries_.size();
  const std::size_t nq = use_obs_grid ? nq_obs_ : nq_train_;
  const double* d_qpts = use_obs_grid ? d_quad_pts_obs_.data() : d_quad_pts_train_.data();
  const double* d_qwts = use_obs_grid ? d_quad_wts_obs_.data() : d_quad_wts_train_.data();
  const bool do_rot = (!use_obs_grid) && so_ecp_opts_.random_rotation;

  // 1. Identify active `(b, ie, ea)` pairs within `r_cut` & `> cutoff_tol`:
  const std::size_t max_pairs = B * ne * n_ent;
  ActiveSoEcpPair* d_pairs = ctx.arena().alloc<ActiveSoEcpPair>(max_pairs);
  unsigned int* d_n_active = ctx.arena().alloc<unsigned int>(1);
  FERMINET_CUDA_CHECK(cudaMemsetAsync(d_n_active, 0, sizeof(unsigned int), ctx.stream()));

  find_active_so_ecp_pairs_kernel<T, SoEcpEntryDev, SoEcpPrimDev>
      <<<static_cast<unsigned int>((max_pairs + 255) / 256), 256, 0, ctx.stream()>>>(
          B, ne, n_ent, sorep_only, do_rot, so_ecp_opts_.cutoff_tol, seed, step, d_R_b_x_3ne, d_so_entries_.data(),
          d_so_prims_.data(), d_fixed_so3_rot_b_ne_na_9, d_pairs, d_n_active);
  FERMINET_CUDA_LAUNCH_CHECK();

  unsigned int n_active = 0;
  FERMINET_CUDA_CHECK(
      cudaMemcpyAsync(&n_active, d_n_active, sizeof(unsigned int), cudaMemcpyDeviceToHost, ctx.stream()));
  ctx.synchronize();
  if (n_active == 0)
    return;

  const bool has_spec = wf.has_spin_free_components();
  const bool do_marg = so_ecp_opts_.marginalize_spins && has_spec && !wf.is_continuous_spin() && (ne >= 1) &&
                       (static_cast<int>(ne) <= so_ecp_opts_.marginal_spin_max_electrons) && (ne <= 10);

  const auto& jm = wf.ref_cpu_wavefunction().jas_meta();
  int jas_kind = 0;
  if (jm.kind == net::JastrowKind::kSimpleEE)
    jas_kind = 1;
  else if (jm.kind == net::JastrowKind::kSpatialEE)
    jas_kind = 2;

  const std::size_t max_pairs_per_chunk = std::max<std::size_t>(1, 4096 / std::max<std::size_t>(nq, 1));

  if (do_marg) {
    const std::size_t n_cfg = (std::size_t{1} << ne);
    double* d_comp0 = ctx.arena().alloc<double>(B * 4 * keff_plane);
    double* d_snuc0 = ctx.arena().alloc<double>(B);
    wf.eval_spinor_components_batch(ctx, B, d_R_b_x_3ne, nullptr, d_comp0);
    wf.eval_spinor_singularity_batch(ctx, B, d_R_b_x_3ne, nullptr, d_snuc0, nullptr, nullptr);

    const std::size_t smem_keff = Keff * (sizeof(Cplx64) + sizeof(double));
    double* d_ph0_bm = ctx.arena().alloc<double>(B * n_cfg);
    double* d_la0_bm = ctx.arena().alloc<double>(B * n_cfg);
    eval_all_2n_psi_from_comp_kernel<T><<<static_cast<unsigned int>(B * n_cfg), 256, smem_keff, ctx.stream()>>>(
        B, n_cfg, Keff, ne, /*big_endian_bits=*/true, jas_kind, jm.spatial_cusp, jm.off_ee_anti, jm.off_ee_par,
        jm.off_ee_iso, wf.d_params(), d_R_b_x_3ne, d_comp0, d_snuc0, d_ph0_bm, d_la0_bm);
    FERMINET_CUDA_LAUNCH_CHECK();

    double* d_max_la_b = ctx.arena().alloc<double>(B);
    double* d_denom_b = ctx.arena().alloc<double>(B);
    Cplx64* d_psi0_bm = ctx.arena().alloc<Cplx64>(B * n_cfg);
    normalize_base_2n_psi_kernel<<<static_cast<unsigned int>((B + 255) / 256), 256, 0, ctx.stream()>>>(
        B, n_cfg, d_ph0_bm, d_la0_bm, d_max_la_b, d_denom_b, d_psi0_bm);
    FERMINET_CUDA_LAUNCH_CHECK();

    for (std::size_t p0 = 0; p0 < n_active; p0 += max_pairs_per_chunk) {
      const std::size_t np_c = std::min(max_pairs_per_chunk, static_cast<std::size_t>(n_active) - p0);
      const std::size_t B_q = np_c * nq;
      DeviceArenaScope q_scope(ctx.arena());

      T* d_Rq = ctx.arena().alloc<T>(B_q * D);
      double* d_ksc = ctx.arena().alloc<double>(B_q);
      double* d_kso = ctx.arena().alloc<double>(B_q);
      double* d_wq = ctx.arena().alloc<double>(B_q * 3);

      build_so_ecp_quad_walkers_kernel<T, SoEcpEntryDev>
          <<<static_cast<unsigned int>((B_q + 255) / 256), 256, 0, ctx.stream()>>>(
              p0, np_c, nq, ne, d_pairs, d_so_entries_.data(), d_qpts, d_qwts, d_R_b_x_3ne, nullptr, d_Rq, nullptr,
              d_ksc, d_kso, d_wq);
      FERMINET_CUDA_LAUNCH_CHECK();

      double* d_compq = ctx.arena().alloc<double>(B_q * 4 * keff_plane);
      double* d_snucq = ctx.arena().alloc<double>(B_q);
      wf.eval_spinor_components_batch(ctx, B_q, d_Rq, nullptr, d_compq);
      wf.eval_spinor_singularity_batch(ctx, B_q, d_Rq, nullptr, d_snucq, nullptr, nullptr);

      double* d_phq_bm = ctx.arena().alloc<double>(B_q * n_cfg);
      double* d_laq_bm = ctx.arena().alloc<double>(B_q * n_cfg);
      eval_all_2n_psi_from_comp_kernel<T><<<static_cast<unsigned int>(B_q * n_cfg), 256, smem_keff, ctx.stream()>>>(
          B_q, n_cfg, Keff, ne, /*big_endian_bits=*/true, jas_kind, jm.spatial_cusp, jm.off_ee_anti, jm.off_ee_par,
          jm.off_ee_iso, wf.d_params(), d_Rq, d_compq, d_snucq, d_phq_bm, d_laq_bm);
      FERMINET_CUDA_LAUNCH_CHECK();

      reduce_so_ecp_marg_quad_kernel<<<static_cast<unsigned int>((B_q + 255) / 256), 256, 0, ctx.stream()>>>(
          p0, np_c, nq, n_cfg, ne, d_pairs, d_max_la_b, d_denom_b, d_psi0_bm, d_phq_bm, d_laq_bm, d_ksc, d_kso, d_wq,
          d_vnl_re_f64_out, d_vnl_im_f64_out);
      FERMINET_CUDA_LAUNCH_CHECK();
    }
    return;
  }

  // Single-spin path:
  double* d_ph0 = ctx.arena().alloc<double>(B);
  double* d_la0 = ctx.arena().alloc<double>(B);
  wf.eval_log_psi_with_spins_fp64_batch(ctx, B, d_R_b_x_3ne, d_spins_b_x_ne, d_ph0, d_la0);

  for (std::size_t p0 = 0; p0 < n_active; p0 += max_pairs_per_chunk) {
    const std::size_t np_c = std::min(max_pairs_per_chunk, static_cast<std::size_t>(n_active) - p0);
    const std::size_t B_q = np_c * nq;
    DeviceArenaScope q_scope(ctx.arena());

    T* d_Rq = ctx.arena().alloc<T>(B_q * D);
    double* d_sp_q = !has_spec ? ctx.arena().alloc<double>(B_q * ne) : nullptr;
    double* d_ksc = ctx.arena().alloc<double>(B_q);
    double* d_kso = ctx.arena().alloc<double>(B_q);
    double* d_wq = ctx.arena().alloc<double>(B_q * 3);

    build_so_ecp_quad_walkers_kernel<T, SoEcpEntryDev>
        <<<static_cast<unsigned int>((B_q + 255) / 256), 256, 0, ctx.stream()>>>(
            p0, np_c, nq, ne, d_pairs, d_so_entries_.data(), d_qpts, d_qwts, d_R_b_x_3ne, d_spins_b_x_ne, d_Rq, d_sp_q,
            d_ksc, d_kso, d_wq);
    FERMINET_CUDA_LAUNCH_CHECK();

    if (has_spec && Keff <= 128 && ne <= 32) {
      double* d_compq = ctx.arena().alloc<double>(B_q * 4 * keff_plane);
      double* d_snucq = ctx.arena().alloc<double>(B_q);
      wf.eval_spinor_components_batch(ctx, B_q, d_Rq, nullptr, d_compq);
      wf.eval_spinor_singularity_batch(ctx, B_q, d_Rq, nullptr, d_snucq, nullptr, nullptr);
      Cplx64* d_wk = (ne > 16) ? ctx.arena().alloc<Cplx64>(B_q * 2 * nn) : nullptr;

      eval_so_ecp_quad_single_spin_kernel<T><<<static_cast<unsigned int>(B_q), 256, 0, ctx.stream()>>>(
          p0, np_c, nq, Keff, ne, wf.is_continuous_spin(), jas_kind, jm.spatial_cusp, jm.off_ee_anti, jm.off_ee_par,
          jm.off_ee_iso, wf.d_params(), d_pairs, d_Rq, d_spins_b_x_ne, d_compq, d_snucq, d_ph0, d_la0, d_ksc, d_kso,
          d_wq, d_wk, d_vnl_re_f64_out, d_vnl_im_f64_out);
      FERMINET_CUDA_LAUNCH_CHECK();
    } else {
      if (d_sp_q == nullptr) {
        d_sp_q = ctx.arena().alloc<double>(B_q * ne);
        build_so_ecp_quad_walkers_kernel<T, SoEcpEntryDev>
            <<<static_cast<unsigned int>((B_q + 255) / 256), 256, 0, ctx.stream()>>>(
                p0, np_c, nq, ne, d_pairs, d_so_entries_.data(), d_qpts, d_qwts, d_R_b_x_3ne, d_spins_b_x_ne, d_Rq,
                d_sp_q, d_ksc, d_kso, d_wq);
        FERMINET_CUDA_LAUNCH_CHECK();
      }
      double* d_sp_flip = ctx.arena().alloc<double>(B_q * ne);
      flip_ie_per_pair_quad_kernel<<<static_cast<unsigned int>((B_q + 255) / 256), 256, 0, ctx.stream()>>>(
          p0, np_c, nq, ne, wf.is_continuous_spin(), d_pairs, d_sp_q, d_sp_flip);
      FERMINET_CUDA_LAUNCH_CHECK();

      double* d_phs = ctx.arena().alloc<double>(B_q);
      double* d_las = ctx.arena().alloc<double>(B_q);
      double* d_phf = ctx.arena().alloc<double>(B_q);
      double* d_laf = ctx.arena().alloc<double>(B_q);
      wf.eval_log_psi_with_spins_fp64_batch(ctx, B_q, d_Rq, d_sp_q, d_phs, d_las);
      wf.eval_log_psi_with_spins_fp64_batch(ctx, B_q, d_Rq, d_sp_flip, d_phf, d_laf);

      reduce_so_ecp_generic_quad_kernel<<<static_cast<unsigned int>((B_q + 255) / 256), 256, 0, ctx.stream()>>>(
          p0, np_c, nq, ne, d_pairs, d_spins_b_x_ne, d_ph0, d_la0, d_phs, d_las, d_phf, d_laf, d_ksc, d_kso, d_wq,
          d_vnl_re_f64_out, d_vnl_im_f64_out);
      FERMINET_CUDA_LAUNCH_CHECK();
    }
  }
}

template <typename T>
void GpuRelativisticEngine<T>::eval_so_ecp_energy_batch(CudaContext& ctx,
                                                        const GpuSpinorWavefunction<T>& wf,
                                                        std::size_t B,
                                                        const T* d_R_b_x_3ne,
                                                        const double* d_spins_b_x_ne,
                                                        std::uint64_t seed,
                                                        std::uint64_t step,
                                                        double* d_E_re_f64_out,
                                                        double* d_E_im_f64_out,
                                                        const double* d_fixed_so3_rot_b_ne_na_9) const {
  if (B == 0)
    return;
  const std::size_t ne = eff_sys_.num_electrons();
  const std::size_t D = 3 * ne;

  const bool do_marg = so_ecp_opts_.marginalize_spins && wf.has_spin_free_components() && !wf.is_continuous_spin() &&
                       (ne >= 1) && (static_cast<int>(ne) <= so_ecp_opts_.marginal_spin_max_electrons) && (ne <= 10);

  DeviceArenaScope scope(ctx.arena());
  double* d_vnl_re = ctx.arena().alloc<double>(B);
  double* d_vnl_im = ctx.arena().alloc<double>(B);
  eval_so_ecp_nonlocal_batch(ctx, wf, B, d_R_b_x_3ne, d_spins_b_x_ne, seed, step, /*sorep_only=*/false,
                             /*use_obs_grid=*/false, d_vnl_re, d_vnl_im, d_fixed_so3_rot_b_ne_na_9);

  if (do_marg) {
    // Kinetic + local Coulomb marginalized over `2^N` spins == ZORA-SO with `c -> inf` (`K = 1/2`):
    // Even simpler: evaluate `eval_jet_with_spins_fp64_batch` across the `2^N` spin configs and weight!
    const std::size_t n_cfg = (std::size_t{1} << ne);
    T* d_v_loc = ctx.arena().alloc<T>(B);
    local_ham_.eval_local_potentials_batch(ctx, B, d_R_b_x_3ne, d_v_loc);
    double* d_vc_f64 = ctx.arena().alloc<double>(B);
    cast_rh_kernel<T, double>
        <<<static_cast<unsigned int>((B + 255) / 256), 256, 0, ctx.stream()>>>(d_v_loc, d_vc_f64, B);
    FERMINET_CUDA_LAUNCH_CHECK();

    double* d_er_bm = ctx.arena().alloc<double>(B * n_cfg);
    double* d_ei_bm = ctx.arena().alloc<double>(B * n_cfg);
    double* d_lp_bm = ctx.arena().alloc<double>(B * n_cfg);
    double* d_sp_all = ctx.arena().alloc<double>(n_cfg * B * ne);
    double* d_la = ctx.arena().alloc<double>(B);
    double* d_gr = ctx.arena().alloc<double>(B * D);
    double* d_gi = ctx.arena().alloc<double>(B * D);
    double* d_lr = ctx.arena().alloc<double>(B);
    double* d_li = ctx.arena().alloc<double>(B);
    double* d_zero = ctx.arena().alloc<double>(B);
    FERMINET_CUDA_CHECK(cudaMemsetAsync(d_zero, 0, B * sizeof(double), ctx.stream()));

    std::vector<double> h_sp_all(n_cfg * B * ne);
    for (std::size_t m = 0; m < n_cfg; ++m) {
      for (std::size_t b = 0; b < B; ++b) {
        for (std::size_t i = 0; i < ne; ++i) {
          h_sp_all[(m * B + b) * ne + i] = (((m >> (ne - 1 - i)) & 1U) != 0U) ? -1.0 : 1.0;
        }
      }
    }
    FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_sp_all, h_sp_all.data(), h_sp_all.size() * sizeof(double),
                                        cudaMemcpyHostToDevice, ctx.stream()));
    ctx.synchronize();

    for (std::size_t m = 0; m < n_cfg; ++m) {
      const double* d_sp_m = d_sp_all + m * B * ne;
      wf.eval_jet_with_spins_fp64_batch(ctx, B, d_R_b_x_3ne, d_sp_m, nullptr, d_la, d_gr, d_gi, d_lr, d_li, nullptr);
      double* d_em_r = ctx.arena().alloc<double>(B);
      double* d_em_i = ctx.arena().alloc<double>(B);
      assemble_so_ecp_total_energy_kernel<T><<<static_cast<unsigned int>((B + 255) / 256), 256, 0, ctx.stream()>>>(
          B, D, d_v_loc, d_la, d_gr, d_gi, d_lr, d_li, d_zero, d_zero, d_em_r, d_em_i);
      FERMINET_CUDA_LAUNCH_CHECK();
      FERMINET_CUDA_CHECK(cudaMemcpy2DAsync(d_er_bm + m, n_cfg * sizeof(double), d_em_r, sizeof(double), sizeof(double),
                                            B, cudaMemcpyDeviceToDevice, ctx.stream()));
      FERMINET_CUDA_CHECK(cudaMemcpy2DAsync(d_ei_bm + m, n_cfg * sizeof(double), d_em_i, sizeof(double), sizeof(double),
                                            B, cudaMemcpyDeviceToDevice, ctx.stream()));
      scale_double_vec_kernel<<<static_cast<unsigned int>((B + 255) / 256), 256, 0, ctx.stream()>>>(2.0, d_la, d_la, B);
      FERMINET_CUDA_LAUNCH_CHECK();
      FERMINET_CUDA_CHECK(cudaMemcpy2DAsync(d_lp_bm + m, n_cfg * sizeof(double), d_la, sizeof(double), sizeof(double),
                                            B, cudaMemcpyDeviceToDevice, ctx.stream()));
    }
    reduce_marginalized_energy_f64_kernel<<<static_cast<unsigned int>((B + 255) / 256), 256, 0, ctx.stream()>>>(
        B, n_cfg, d_vc_f64, d_lp_bm, d_er_bm, d_ei_bm, d_E_re_f64_out, d_E_im_f64_out);
    FERMINET_CUDA_LAUNCH_CHECK();
    blas::axpy<double>(ctx, B, 1.0, d_vnl_re, d_E_re_f64_out);
    blas::axpy<double>(ctx, B, 1.0, d_vnl_im, d_E_im_f64_out);
    return;
  }

  T* d_v_loc = ctx.arena().alloc<T>(B);
  local_ham_.eval_local_potentials_batch(ctx, B, d_R_b_x_3ne, d_v_loc);

  double* d_la = ctx.arena().alloc<double>(B);
  double* d_gr = ctx.arena().alloc<double>(B * D);
  double* d_gi = ctx.arena().alloc<double>(B * D);
  double* d_lr = ctx.arena().alloc<double>(B);
  double* d_li = ctx.arena().alloc<double>(B);
  wf.eval_jet_with_spins_fp64_batch(ctx, B, d_R_b_x_3ne, d_spins_b_x_ne, nullptr, d_la, d_gr, d_gi, d_lr, d_li,
                                    nullptr);

  assemble_so_ecp_total_energy_kernel<T><<<static_cast<unsigned int>((B + 255) / 256), 256, 0, ctx.stream()>>>(
      B, D, d_v_loc, d_la, d_gr, d_gi, d_lr, d_li, d_vnl_re, d_vnl_im, d_E_re_f64_out, d_E_im_f64_out);
  FERMINET_CUDA_LAUNCH_CHECK();
}

template <typename T>
void GpuRelativisticEngine<T>::eval_scaled_zora_d_ibp_complex_batch(CudaContext& ctx,
                                                                    std::size_t B,
                                                                    const T* d_R_b_x_3ne,
                                                                    const double* d_grad_re_f64,
                                                                    const double* d_grad_im_f64,
                                                                    double* d_d_ibp_f64_out) const {
  if (B == 0)
    return;
  DeviceArenaScope scope(ctx.arena());
  const std::size_t ne = eff_sys_.num_electrons();
  double* d_k_ne = ctx.arena().alloc<double>(B * ne);
  local_ham_.eval_zora_fields_batch(ctx, B, d_R_b_x_3ne, d_k_ne, nullptr, nullptr);
  const double c2 = zora_opts_.speed_of_light * zora_opts_.speed_of_light;
  scaled_zora_d_ibp_fp64_kernel<<<static_cast<unsigned int>((B + 255) / 256), 256, 0, ctx.stream()>>>(
      B, ne, c2, d_k_ne, d_grad_re_f64, d_grad_im_f64, d_d_ibp_f64_out);
  FERMINET_CUDA_LAUNCH_CHECK();
}

namespace {

__global__ void build_d_op_chol_and_u_kernel(std::size_t B,
                                             std::size_t ne,
                                             double c,
                                             const double* k_b_ne,
                                             const double* gk_b_3n,
                                             double* chol_f64_out,
                                             double* u_f64_out) {
  const std::size_t bi = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (bi >= B * ne)
    return;
  // `D = -sum_i nabla . ((K_i^2 / c^2) nabla)` matching `ZoraEvaluator::eval_scaled_zora_d_op`:
  //   `L_{D, i} = (K_i / c) * I_3`,  `u_{D, i} = -(2 / c) * grad K_i`,
  //   `D Psi / Psi = -(lap_y + gt^2) + u_D . gt`.
  const double ki = fmax(k_b_ne[bi], 1.0e-150);
  const double l_diag = fmax(ki / c, 1.0e-300);
  double* L = chol_f64_out + bi * 9;
  for (int q = 0; q < 9; ++q)
    L[q] = 0.0;
  L[0] = l_diag;
  L[4] = l_diag;
  L[8] = l_diag;

  const double u_sc = -(2.0 / c);
  for (int d = 0; d < 3; ++d) {
    u_f64_out[bi * 3 + d] = u_sc * gk_b_3n[bi * 3 + d];
  }
}

__global__ void finalize_d_op_spinor_kernel(std::size_t B,
                                            std::size_t D,
                                            const double* la_b,
                                            const double* gt_re,
                                            const double* gt_im,
                                            const double* lap_re,
                                            const double* lap_im,
                                            const double* u_vec,
                                            double* d_op_out) {
  const std::size_t b = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (b >= B)
    return;
  if (!isfinite(la_b[b])) {
    d_op_out[b] = 0.0;
    return;
  }
  Cplx64 g2 = c_make(0.0, 0.0), ug = c_make(0.0, 0.0);
  for (std::size_t c = 0; c < D; ++c) {
    const Cplx64 g = c_make(gt_re[b * D + c], gt_im[b * D + c]);
    g2 = c_add(g2, c_mul(g, g));
    ug = c_add(ug, c_scale(u_vec[b * D + c], g));
  }
  const Cplx64 dop = c_add(c_scale(-1.0, c_add(c_make(lap_re[b], lap_im[b]), g2)), ug);
  d_op_out[b] = dop.re;
}

}  // namespace

template <typename T>
void GpuRelativisticEngine<T>::eval_scaled_zora_d_op_spinor_batch(CudaContext& ctx,
                                                                  const GpuSpinorWavefunction<T>& wf,
                                                                  std::size_t B,
                                                                  const T* d_R_b_x_3ne,
                                                                  const double* d_spins_b_x_ne,
                                                                  double* d_d_op_f64_out) const {
  if (B == 0)
    return;
  DeviceArenaScope scope(ctx.arena());
  const std::size_t ne = eff_sys_.num_electrons();
  const std::size_t D = 3 * ne;

  double* d_k = ctx.arena().alloc<double>(B * ne);
  double* d_gk = ctx.arena().alloc<double>(B * D);
  local_ham_.eval_zora_fields_batch(ctx, B, d_R_b_x_3ne, d_k, d_gk, nullptr);

  double* d_chol_f64 = ctx.arena().alloc<double>(B * ne * 9);
  double* d_u = ctx.arena().alloc<double>(B * D);
  build_d_op_chol_and_u_kernel<<<static_cast<unsigned int>((B * ne + 255) / 256), 256, 0, ctx.stream()>>>(
      B, ne, zora_opts_.speed_of_light, d_k, d_gk, d_chol_f64, d_u);
  FERMINET_CUDA_LAUNCH_CHECK();

  const T* d_chol_t = nullptr;
  if constexpr (std::is_same_v<T, double>) {
    d_chol_t = d_chol_f64;
  } else {
    T* tmp = ctx.arena().alloc<T>(B * ne * 9);
    cast_rh_kernel<double, T>
        <<<static_cast<unsigned int>((B * ne * 9 + 255) / 256), 256, 0, ctx.stream()>>>(d_chol_f64, tmp, B * ne * 9);
    FERMINET_CUDA_LAUNCH_CHECK();
    d_chol_t = tmp;
  }

  double* d_la = ctx.arena().alloc<double>(B);
  double* d_gr = ctx.arena().alloc<double>(B * D);
  double* d_gi = ctx.arena().alloc<double>(B * D);
  double* d_lr = ctx.arena().alloc<double>(B);
  double* d_li = ctx.arena().alloc<double>(B);
  wf.eval_jet_with_spins_fp64_batch(ctx, B, d_R_b_x_3ne, d_spins_b_x_ne, nullptr, d_la, d_gr, d_gi, d_lr, d_li,
                                    d_chol_t);

  finalize_d_op_spinor_kernel<<<static_cast<unsigned int>((B + 255) / 256), 256, 0, ctx.stream()>>>(
      B, D, d_la, d_gr, d_gi, d_lr, d_li, d_u, d_d_op_f64_out);
  FERMINET_CUDA_LAUNCH_CHECK();
}

template <typename T>
void GpuRelativisticEngine<T>::eval_spin_orbit_observable_batch(CudaContext& ctx,
                                                                const GpuSpinorWavefunction<T>& wf,
                                                                std::size_t B,
                                                                const T* d_R_b_x_3ne,
                                                                const double* d_spins_b_x_ne,
                                                                const std::array<double, 3>& center,
                                                                bool is_so_ecp,
                                                                double* d_obs_b_x_4_out) const {
  if (B == 0)
    return;
  DeviceArenaScope scope(ctx.arena());
  const std::size_t ne = eff_sys_.num_electrons();
  const std::size_t D = 3 * ne;

  if (is_so_ecp) {
    double* d_eso_re = ctx.arena().alloc<double>(B);
    double* d_eso_im = ctx.arena().alloc<double>(B);
    eval_so_ecp_nonlocal_batch(ctx, wf, B, d_R_b_x_3ne, d_spins_b_x_ne, 0ULL, 0ULL, /*sorep_only=*/true,
                               /*use_obs_grid=*/true, d_eso_re, d_eso_im, nullptr);

    double* d_gr = ctx.arena().alloc<double>(B * D);
    double* d_gi = ctx.arena().alloc<double>(B * D);
    wf.eval_jet_with_spins_fp64_batch(ctx, B, d_R_b_x_3ne, d_spins_b_x_ne, nullptr, nullptr, d_gr, d_gi, nullptr,
                                      nullptr, nullptr);

    double* d_sz_cont = wf.is_continuous_spin() ? ctx.arena().alloc<double>(B) : nullptr;
    if (d_sz_cont != nullptr) {
      const std::size_t K = wf.effective_determinants();
      const std::size_t nn = ne * ne;
      const std::size_t knn = K * nn;
      double* d_comp = ctx.arena().alloc<double>(B * 4 * knn);
      wf.eval_spinor_components_batch(ctx, B, d_R_b_x_3ne, nullptr, d_comp);
      Cplx64* d_scr = ctx.arena().alloc<Cplx64>(B * (3 * knn + 2 * nn + 2 * K));
      eval_continuous_sz_from_comp_kernel<<<static_cast<unsigned int>(B), 256, 0, ctx.stream()>>>(
          B, K, ne, d_spins_b_x_ne, d_comp, d_scr, d_sz_cont);
      FERMINET_CUDA_LAUNCH_CHECK();
    }
    assemble_lz_sz_jz_obs_kernel<T><<<static_cast<unsigned int>((B + 255) / 256), 256, 0, ctx.stream()>>>(
        B, ne, wf.is_continuous_spin(), center[0], center[1], d_R_b_x_3ne, d_spins_b_x_ne, d_sz_cont, d_eso_re, d_gr,
        d_gi, d_obs_b_x_4_out);
    FERMINET_CUDA_LAUNCH_CHECK();
    return;
  }

  // ZORA-SO observable (100% VRAM GPU):
  // Evaluate `E_tot (with SO) - E_scalar (without SO)` + Euclidean `(g_re, g_im)`:
  double* d_er_so = ctx.arena().alloc<double>(B);
  double* d_ei_so = ctx.arena().alloc<double>(B);
  double* d_er_sc = ctx.arena().alloc<double>(B);
  double* d_ei_sc = ctx.arena().alloc<double>(B);
  double* d_gr = ctx.arena().alloc<double>(B * D);
  double* d_gi = ctx.arena().alloc<double>(B * D);

  eval_zora_so_energy_impl(ctx, wf, B, d_R_b_x_3ne, d_spins_b_x_ne, /*spin_orbit_flag=*/true, d_er_so, d_ei_so, d_gr,
                           d_gi);
  eval_zora_so_energy_impl(ctx, wf, B, d_R_b_x_3ne, d_spins_b_x_ne, /*spin_orbit_flag=*/false, d_er_sc, d_ei_sc,
                           nullptr, nullptr);
  blas::axpy<double>(ctx, B, -1.0, d_er_sc, d_er_so);  // `d_er_so = e_so`!

  if (wf.is_continuous_spin()) {
    const std::size_t K = wf.effective_determinants();
    const std::size_t nn = ne * ne;
    const std::size_t knn = K * nn;
    double* d_sz_cont = ctx.arena().alloc<double>(B);
    double* d_comp = ctx.arena().alloc<double>(B * 4 * knn);
    wf.eval_spinor_components_batch(ctx, B, d_R_b_x_3ne, nullptr, d_comp);
    Cplx64* d_scr = ctx.arena().alloc<Cplx64>(B * (3 * knn + 2 * nn + 2 * K));
    eval_continuous_sz_from_comp_kernel<<<static_cast<unsigned int>(B), 256, 0, ctx.stream()>>>(
        B, K, ne, d_spins_b_x_ne, d_comp, d_scr, d_sz_cont);
    FERMINET_CUDA_LAUNCH_CHECK();
    assemble_lz_sz_jz_obs_kernel<T><<<static_cast<unsigned int>((B + 255) / 256), 256, 0, ctx.stream()>>>(
        B, ne, true, center[0], center[1], d_R_b_x_3ne, d_spins_b_x_ne, d_sz_cont, d_er_so, d_gr, d_gi,
        d_obs_b_x_4_out);
    FERMINET_CUDA_LAUNCH_CHECK();
    return;
  }

  if (zora_opts_.marginalize_spins && !wf.is_continuous_spin() && wf.has_spin_free_components() &&
      static_cast<int>(ne) <= zora_opts_.marginal_spin_max_electrons && ne <= 10) {
    const std::size_t n_cfg = (std::size_t{1} << ne);
    double* d_sp_all = ctx.arena().alloc<double>(n_cfg * B * ne);
    std::vector<double> h_sp_all(n_cfg * B * ne);
    for (std::size_t m = 0; m < n_cfg; ++m) {
      for (std::size_t b = 0; b < B; ++b) {
        for (std::size_t i = 0; i < ne; ++i) {
          h_sp_all[(m * B + b) * ne + i] = (((m >> (ne - 1 - i)) & 1U) != 0U) ? -1.0 : 1.0;
        }
      }
    }
    FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_sp_all, h_sp_all.data(), h_sp_all.size() * sizeof(double),
                                        cudaMemcpyHostToDevice, ctx.stream()));
    ctx.synchronize();

    double* d_la_mb = ctx.arena().alloc<double>(n_cfg * B);
    double* d_obs4_mb = ctx.arena().alloc<double>(n_cfg * B * 4);
    for (std::size_t m = 0; m < n_cfg; ++m) {
      const double* d_sp_m = d_sp_all + m * B * ne;
      double* d_la_m = d_la_mb + m * B;
      wf.eval_jet_with_spins_fp64_batch(ctx, B, d_R_b_x_3ne, d_sp_m, nullptr, d_la_m, d_gr, d_gi, nullptr, nullptr,
                                        nullptr);
      assemble_lz_sz_jz_obs_kernel<T><<<static_cast<unsigned int>((B + 255) / 256), 256, 0, ctx.stream()>>>(
          B, ne, false, center[0], center[1], d_R_b_x_3ne, d_sp_m, nullptr, d_er_so, d_gr, d_gi, d_obs4_mb + m * B * 4);
      FERMINET_CUDA_LAUNCH_CHECK();
    }
    reduce_marginalized_spin_orbit_obs_mb_kernel<<<static_cast<unsigned int>((B + 255) / 256), 256, 0, ctx.stream()>>>(
        B, n_cfg, d_er_so, d_la_mb, d_obs4_mb, d_obs_b_x_4_out);
    FERMINET_CUDA_LAUNCH_CHECK();
    return;
  }

  assemble_lz_sz_jz_obs_kernel<T><<<static_cast<unsigned int>((B + 255) / 256), 256, 0, ctx.stream()>>>(
      B, ne, false, center[0], center[1], d_R_b_x_3ne, d_spins_b_x_ne, nullptr, d_er_so, d_gr, d_gi, d_obs_b_x_4_out);
  FERMINET_CUDA_LAUNCH_CHECK();
}

template <typename T>
void GpuRelativisticEngine<T>::eval_bp_so_2e_observable_batch(CudaContext& ctx,
                                                              const GpuSpinorWavefunction<T>& wf,
                                                              std::size_t B,
                                                              const T* d_R_b_x_3ne,
                                                              const double* d_spins_b_x_ne,
                                                              double switch_width,
                                                              bool marginalize_spins,
                                                              double* d_obs_b_x_3_out) const {
  if (B == 0)
    return;
  const std::size_t ne = eff_sys_.num_electrons();
  if (ne < 2) {
    FERMINET_CUDA_CHECK(cudaMemsetAsync(d_obs_b_x_3_out, 0, B * 3 * sizeof(double), ctx.stream()));
    return;
  }
  const std::size_t D = 3 * ne;
  const std::size_t K = wf.effective_determinants();
  const std::size_t nn = ne * ne;
  const std::size_t knn = K * nn;

  if (wf.is_continuous_spin()) {
    FERMINET_CUDA_CHECK(cudaMemsetAsync(d_obs_b_x_3_out, 0, B * 3 * sizeof(double), ctx.stream()));
    return;
  }

  if (wf.has_spin_free_components() && !wf.is_continuous_spin() && (!marginalize_spins || ne <= 10)) {
    const auto& jm = wf.ref_cpu_wavefunction().jas_meta();
    int jas_kind = 0;
    if (jm.kind == net::JastrowKind::kSimpleEE)
      jas_kind = 1;
    else if (jm.kind == net::JastrowKind::kSpatialEE)
      jas_kind = 2;

    const bool do_marg = marginalize_spins && (ne <= 10);
    const std::size_t n_cfg = do_marg ? (std::size_t{1} << ne) : 1;

    for (std::size_t b0 = 0; b0 < B; b0 += wf.jet_chunk_size()) {
      const std::size_t B_c = std::min(wf.jet_chunk_size(), B - b0);
      DeviceArenaScope scope(ctx.arena());

      double* d_comp = ctx.arena().alloc<double>(B_c * 4 * knn);
      double* d_jac = ctx.arena().alloc<double>(B_c * D * 4 * knn);
      double* d_lap = ctx.arena().alloc<double>(B_c * 4 * knn);
      wf.eval_spinor_components_jet_batch(ctx, B_c, d_R_b_x_3ne + b0 * D, nullptr, nullptr, d_comp, d_jac, d_lap);

      double* d_sv = ctx.arena().alloc<double>(B_c);
      double* d_gs = ctx.arena().alloc<double>(B_c * D);
      double* d_ls = ctx.arena().alloc<double>(B_c);
      wf.eval_spinor_singularity_batch(ctx, B_c, d_R_b_x_3ne + b0 * D, nullptr, d_sv, d_gs, d_ls);

      double* d_ones_k = ctx.arena().alloc<double>(B_c * ne);
      std::vector<double> h_ones(B_c * ne, 1.0);
      FERMINET_CUDA_CHECK(
          cudaMemcpyAsync(d_ones_k, h_ones.data(), B_c * ne * sizeof(double), cudaMemcpyHostToDevice, ctx.stream()));
      ctx.synchronize();
      double* d_zero_3n = ctx.arena().alloc<double>(B_c * D);
      FERMINET_CUDA_CHECK(cudaMemsetAsync(d_zero_3n, 0, B_c * D * sizeof(double), ctx.stream()));

      const std::size_t stride = 2 * knn + 4 * nn + 3 * K + K * ne + 3 * D + ne + D;
      Cplx64* d_scr = ctx.arena().alloc<Cplx64>(B_c * stride);
      Cplx64* d_gtot = ctx.arena().alloc<Cplx64>(B_c * D);
      Cplx64* d_pflip = ctx.arena().alloc<Cplx64>(B_c * ne * D);

      if (!do_marg) {
        zora_so_discrete_from_comp_kernel<T><<<static_cast<unsigned int>(B_c), 256, 0, ctx.stream()>>>(
            B_c, 1, K, ne, /*spin_orbit=*/false, /*compute_full_pflip=*/true, jas_kind, jm.spatial_cusp, jm.off_ee_anti,
            jm.off_ee_par, jm.off_ee_iso, wf.d_params(), d_R_b_x_3ne + b0 * D, d_spins_b_x_ne + b0 * ne, nullptr,
            d_ones_k, d_zero_3n, d_zero_3n, d_comp, d_jac, d_jac, d_lap, d_sv, d_gs, d_ls, d_scr, nullptr, nullptr,
            nullptr, nullptr, nullptr, d_gtot, d_pflip);
        FERMINET_CUDA_LAUNCH_CHECK();

        contract_bp_so_2e_single_spin_kernel<T><<<static_cast<unsigned int>((B_c + 255) / 256), 256, 0, ctx.stream()>>>(
            B_c, ne, switch_width, zora_opts_.speed_of_light, d_R_b_x_3ne + b0 * D, d_spins_b_x_ne + b0 * ne, d_gtot,
            d_pflip, d_obs_b_x_3_out + b0 * 3);
        FERMINET_CUDA_LAUNCH_CHECK();
      } else {
        double* d_sp_all = ctx.arena().alloc<double>(n_cfg * B_c * ne);
        std::vector<double> h_sp_all(n_cfg * B_c * ne);
        for (std::size_t m = 0; m < n_cfg; ++m) {
          for (std::size_t b = 0; b < B_c; ++b) {
            for (std::size_t i = 0; i < ne; ++i) {
              h_sp_all[(m * B_c + b) * ne + i] = (((m >> (ne - 1 - i)) & 1U) != 0U) ? -1.0 : 1.0;
            }
          }
        }
        FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_sp_all, h_sp_all.data(), h_sp_all.size() * sizeof(double),
                                            cudaMemcpyHostToDevice, ctx.stream()));
        ctx.synchronize();

        double* d_lp_mb = ctx.arena().alloc<double>(n_cfg * B_c);
        double* d_obs3_mb = ctx.arena().alloc<double>(n_cfg * B_c * 3);
        for (std::size_t m = 0; m < n_cfg; ++m) {
          const double* d_sp_m = d_sp_all + m * B_c * ne;
          zora_so_discrete_from_comp_kernel<T><<<static_cast<unsigned int>(B_c), 256, 0, ctx.stream()>>>(
              B_c, 1, K, ne, /*spin_orbit=*/false, /*compute_full_pflip=*/true, jas_kind, jm.spatial_cusp,
              jm.off_ee_anti, jm.off_ee_par, jm.off_ee_iso, wf.d_params(), d_R_b_x_3ne + b0 * D, d_sp_m, nullptr,
              d_ones_k, d_zero_3n, d_zero_3n, d_comp, d_jac, d_jac, d_lap, d_sv, d_gs, d_ls, d_scr, nullptr, nullptr,
              d_lp_mb + m * B_c, nullptr, nullptr, d_gtot, d_pflip);
          FERMINET_CUDA_LAUNCH_CHECK();
          contract_bp_so_2e_single_spin_kernel<T>
              <<<static_cast<unsigned int>((B_c + 255) / 256), 256, 0, ctx.stream()>>>(
                  B_c, ne, switch_width, zora_opts_.speed_of_light, d_R_b_x_3ne + b0 * D, d_sp_m, d_gtot, d_pflip,
                  d_obs3_mb + m * B_c * 3);
          FERMINET_CUDA_LAUNCH_CHECK();
        }
        reduce_marginalized_bp_so_2e_mb_kernel<<<static_cast<unsigned int>((B_c + 255) / 256), 256, 0, ctx.stream()>>>(
            B_c, n_cfg, d_lp_mb, d_obs3_mb, d_obs_b_x_3_out + b0 * 3);
        FERMINET_CUDA_LAUNCH_CHECK();
      }
    }
    return;
  }

  // Generic spin-in-backbone GPU path (`!wf.has_spin_free_components()`, 100% VRAM):
  DeviceArenaScope scope(ctx.arena());
  const bool do_marg = marginalize_spins && (ne <= 10);
  auto eval_generic_single = [&](const double* d_sp_cur, double* d_la0_out, double* d_obs3_out) {
    DeviceArenaScope sub(ctx.arena());
    double* d_ph0 = ctx.arena().alloc<double>(B);
    double* d_la0 = (d_la0_out != nullptr) ? d_la0_out : ctx.arena().alloc<double>(B);
    double* d_gr0 = ctx.arena().alloc<double>(B * D);
    double* d_gi0 = ctx.arena().alloc<double>(B * D);
    wf.eval_jet_with_spins_fp64_batch(ctx, B, d_R_b_x_3ne, d_sp_cur, d_ph0, d_la0, d_gr0, d_gi0, nullptr, nullptr,
                                      nullptr);

    Cplx64* d_gtot = ctx.arena().alloc<Cplx64>(B * D);
    Cplx64* d_pflip = ctx.arena().alloc<Cplx64>(B * ne * D);
    pack_generic_gtot_kernel<<<static_cast<unsigned int>((B * D + 255) / 256), 256, 0, ctx.stream()>>>(B * D, d_gr0,
                                                                                                       d_gi0, d_gtot);
    FERMINET_CUDA_LAUNCH_CHECK();

    double* d_sp_f = ctx.arena().alloc<double>(B * ne);
    double* d_phf = ctx.arena().alloc<double>(B);
    double* d_laf = ctx.arena().alloc<double>(B);
    double* d_gfr = ctx.arena().alloc<double>(B * D);
    double* d_gfi = ctx.arena().alloc<double>(B * D);
    for (std::size_t f = 0; f < ne; ++f) {
      flip_one_electron_spin_kernel<<<static_cast<unsigned int>((B + 255) / 256), 256, 0, ctx.stream()>>>(
          B, ne, f, d_sp_cur, d_sp_f);
      FERMINET_CUDA_LAUNCH_CHECK();
      wf.eval_jet_with_spins_fp64_batch(ctx, B, d_R_b_x_3ne, d_sp_f, d_phf, d_laf, d_gfr, d_gfi, nullptr, nullptr,
                                        nullptr);
      pack_generic_pflip_col_kernel<<<static_cast<unsigned int>((B * D + 255) / 256), 256, 0, ctx.stream()>>>(
          B, ne, f, d_ph0, d_la0, d_phf, d_laf, d_gfr, d_gfi, d_pflip);
      FERMINET_CUDA_LAUNCH_CHECK();
    }
    contract_bp_so_2e_single_spin_kernel<T><<<static_cast<unsigned int>((B + 255) / 256), 256, 0, ctx.stream()>>>(
        B, ne, switch_width, zora_opts_.speed_of_light, d_R_b_x_3ne, d_sp_cur, d_gtot, d_pflip, d_obs3_out);
    FERMINET_CUDA_LAUNCH_CHECK();
  };

  if (!do_marg) {
    eval_generic_single(d_spins_b_x_ne, nullptr, d_obs_b_x_3_out);
  } else {
    const std::size_t n_cfg = (std::size_t{1} << ne);
    double* d_sp_all = ctx.arena().alloc<double>(n_cfg * B * ne);
    std::vector<double> h_sp_all(n_cfg * B * ne);
    for (std::size_t m = 0; m < n_cfg; ++m) {
      for (std::size_t b = 0; b < B; ++b) {
        for (std::size_t i = 0; i < ne; ++i) {
          h_sp_all[(m * B + b) * ne + i] = (((m >> (ne - 1 - i)) & 1U) != 0U) ? -1.0 : 1.0;
        }
      }
    }
    FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_sp_all, h_sp_all.data(), h_sp_all.size() * sizeof(double),
                                        cudaMemcpyHostToDevice, ctx.stream()));
    ctx.synchronize();

    double* d_lp_mb = ctx.arena().alloc<double>(n_cfg * B);
    double* d_obs3_mb = ctx.arena().alloc<double>(n_cfg * B * 3);
    for (std::size_t m = 0; m < n_cfg; ++m) {
      double* d_lp_m = d_lp_mb + m * B;
      eval_generic_single(d_sp_all + m * B * ne, d_lp_m, d_obs3_mb + m * B * 3);
      scale_double_vec_kernel<<<static_cast<unsigned int>((B + 255) / 256), 256, 0, ctx.stream()>>>(2.0, d_lp_m, d_lp_m,
                                                                                                    B);
      FERMINET_CUDA_LAUNCH_CHECK();
    }
    reduce_marginalized_bp_so_2e_mb_kernel<<<static_cast<unsigned int>((B + 255) / 256), 256, 0, ctx.stream()>>>(
        B, n_cfg, d_lp_mb, d_obs3_mb, d_obs_b_x_3_out);
    FERMINET_CUDA_LAUNCH_CHECK();
  }
}

template <typename T>
void GpuRelativisticEngine<T>::eval_marginalized_s2_batch(CudaContext& ctx,
                                                          const GpuSpinorWavefunction<T>& wf,
                                                          std::size_t B,
                                                          const T* d_R_b_x_3ne,
                                                          double* d_s2_b_out) const {
  if (B == 0)
    return;
  const std::size_t ne = eff_sys_.num_electrons();
  if (ne == 0 || ne > 12 || wf.is_continuous_spin() || !wf.has_spin_free_components()) {
    std::vector<double> h_def(B, 0.75 * static_cast<double>(ne));
    FERMINET_CUDA_CHECK(
        cudaMemcpyAsync(d_s2_b_out, h_def.data(), B * sizeof(double), cudaMemcpyHostToDevice, ctx.stream()));
    ctx.synchronize();
    return;
  }

  DeviceArenaScope scope(ctx.arena());
  const std::size_t Keff = wf.effective_determinants();
  const std::size_t keff_plane = Keff * ne * ne;
  const std::size_t n_cfg = (std::size_t{1} << ne);

  const auto& jm = wf.ref_cpu_wavefunction().jas_meta();
  int jas_kind = 0;
  if (jm.kind == net::JastrowKind::kSimpleEE)
    jas_kind = 1;
  else if (jm.kind == net::JastrowKind::kSpatialEE)
    jas_kind = 2;

  double* d_comp = ctx.arena().alloc<double>(B * 4 * keff_plane);
  wf.eval_spinor_components_batch(ctx, B, d_R_b_x_3ne, nullptr, d_comp);

  const std::size_t smem_keff = Keff * (sizeof(Cplx64) + sizeof(double));
  double* d_ph_bm = ctx.arena().alloc<double>(B * n_cfg);
  double* d_la_bm = ctx.arena().alloc<double>(B * n_cfg);
  eval_all_2n_psi_from_comp_kernel<T><<<static_cast<unsigned int>(B * n_cfg), 256, smem_keff, ctx.stream()>>>(
      B, n_cfg, Keff, ne, /*big_endian_bits=*/true, jas_kind, jm.spatial_cusp, jm.off_ee_anti, jm.off_ee_par,
      jm.off_ee_iso, wf.d_params(), d_R_b_x_3ne, d_comp, nullptr, d_ph_bm, d_la_bm);
  FERMINET_CUDA_LAUNCH_CHECK();

  double* d_max_la = ctx.arena().alloc<double>(B);
  double* d_denom = ctx.arena().alloc<double>(B);
  Cplx64* d_psi0 = ctx.arena().alloc<Cplx64>(B * n_cfg);
  normalize_base_2n_psi_kernel<<<static_cast<unsigned int>((B + 255) / 256), 256, 0, ctx.stream()>>>(
      B, n_cfg, d_ph_bm, d_la_bm, d_max_la, d_denom, d_psi0);
  FERMINET_CUDA_LAUNCH_CHECK();

  reduce_marginalized_s2_kernel<<<static_cast<unsigned int>((B + 255) / 256), 256, 0, ctx.stream()>>>(
      B, n_cfg, ne, d_denom, d_psi0, d_s2_b_out);
  FERMINET_CUDA_LAUNCH_CHECK();
}

template <typename T>
void GpuRelativisticEngine<T>::eval_breit_pauli_scalar_batch(CudaContext& ctx,
                                                             const GpuWavefunction<T>& wf,
                                                             std::size_t B,
                                                             const T* d_R_b_x_3ne,
                                                             double contact_width,
                                                             double* d_obs_b_x_6_out) const {
  if (B == 0)
    return;
  const std::size_t ne = eff_sys_.num_electrons();
  const std::size_t na = eff_sys_.num_atoms();
  const std::size_t nalpha = eff_sys_.n_alpha();
  const std::size_t nbeta = eff_sys_.n_beta();
  const std::size_t D = 3 * ne;
  if (ne == 0) {
    FERMINET_CUDA_CHECK(cudaMemsetAsync(d_obs_b_x_6_out, 0, B * 6 * sizeof(double), ctx.stream()));
    return;
  }

  DeviceArenaScope scope(ctx.arena());
  const auto* spinor_ptr = dynamic_cast<const GpuSpinorWavefunction<T>*>(&wf);
  const bool is_cplx = (spinor_ptr != nullptr);
  if (spinor_ptr != nullptr)
    spinor_ptr->ensure_default_spins(ctx, B);

  auto eval_grad_f64 = [&](std::size_t n_w, const T* d_R_in, double* gr_out, double* gi_out) {
    if (spinor_ptr != nullptr) {
      // Broadcast walker `b = w % B` spins across the 4 shift planes when `n_w == 4 * B`:
      const double* d_sp_in = spinor_ptr->d_spins();
      double* d_sp_rep = nullptr;
      if (n_w != B) {
        d_sp_rep = ctx.arena().alloc<double>(n_w * ne);
        for (std::size_t s = 0; s < n_w / B; ++s) {
          FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_sp_rep + s * B * ne, d_sp_in, B * ne * sizeof(double),
                                              cudaMemcpyDeviceToDevice, ctx.stream()));
        }
        d_sp_in = d_sp_rep;
      }
      spinor_ptr->eval_jet_with_spins_fp64_batch(ctx, n_w, d_R_in, d_sp_in, nullptr, nullptr, gr_out, gi_out, nullptr,
                                                 nullptr, nullptr);
    } else {
      T* d_la_dummy = ctx.arena().alloc<T>(n_w);
      if constexpr (std::is_same_v<T, double>) {
        wf.eval_jet_batch(ctx, n_w, d_R_in, nullptr, d_la_dummy, gr_out, nullptr, nullptr);
      } else {
        T* d_gt = ctx.arena().alloc<T>(n_w * D);
        wf.eval_jet_batch(ctx, n_w, d_R_in, nullptr, d_la_dummy, d_gt, nullptr, nullptr);
        cast_rh_kernel<T, double>
            <<<static_cast<unsigned int>((n_w * D + 255) / 256), 256, 0, ctx.stream()>>>(d_gt, gr_out, n_w * D);
        FERMINET_CUDA_LAUNCH_CHECK();
      }
    }
  };

  double* d_gr0 = ctx.arena().alloc<double>(B * D);
  double* d_gi0 = is_cplx ? ctx.arena().alloc<double>(B * D) : nullptr;
  eval_grad_f64(B, d_R_b_x_3ne, d_gr0, d_gi0);

  double* d_Hr = ctx.arena().alloc<double>(B * D * D);
  double* d_Hi = is_cplx ? ctx.arena().alloc<double>(B * D * D) : nullptr;
  T* d_R_4b = ctx.arena().alloc<T>(4 * B * D);
  double* d_g4_r = ctx.arena().alloc<double>(4 * B * D);
  double* d_g4_i = is_cplx ? ctx.arena().alloc<double>(4 * B * D) : nullptr;

  constexpr double h_fd = 1.0e-4;
  for (std::size_t col = 0; col < D; ++col) {
    build_4pt_fd_coords_kernel<T><<<static_cast<unsigned int>((4 * B * D + 255) / 256), 256, 0, ctx.stream()>>>(
        B, D, col, h_fd, d_R_b_x_3ne, d_R_4b);
    FERMINET_CUDA_LAUNCH_CHECK();
    eval_grad_f64(4 * B, d_R_4b, d_g4_r, d_g4_i);
    store_4pt_hessian_col_kernel<<<static_cast<unsigned int>((B * D + 255) / 256), 256, 0, ctx.stream()>>>(
        B, D, col, 1.0 / (12.0 * h_fd), d_g4_r, d_g4_i, d_Hr, d_Hi);
    FERMINET_CUDA_LAUNCH_CHECK();
  }

  const double width = (contact_width > 0.0) ? contact_width : 0.5;
  const double c2 = zora_opts_.speed_of_light * zora_opts_.speed_of_light;
  contract_breit_pauli_scalar_kernel<T><<<static_cast<unsigned int>((B + 255) / 256), 256, 0, ctx.stream()>>>(
      B, ne, nalpha, nbeta, na, is_cplx, width, c2, d_R_b_x_3ne, d_atoms_f64_.data(), d_charges_f64_.data(), d_gr0,
      d_gi0, d_Hr, d_Hi, d_obs_b_x_6_out);
  FERMINET_CUDA_LAUNCH_CHECK();
}

template class GpuRelativisticEngine<float>;
template class GpuRelativisticEngine<double>;

}  // namespace ferminet::cuda
