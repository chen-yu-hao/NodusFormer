#include "ferminet/cuda/symmetry.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

#include "ferminet/cuda/blas.hpp"

namespace ferminet::cuda {

namespace {

constexpr unsigned int kFullWarpMask = 0xffffffffu;

inline bool mat3_is_identity(const net::Mat3& m) noexcept {
  const net::Mat3 eye = net::identity_matrix_3x3();
  for (int i = 0; i < 9; ++i) {
    if (std::abs(m[static_cast<std::size_t>(i)] - eye[static_cast<std::size_t>(i)]) > 1e-12) {
      return false;
    }
  }
  return true;
}

inline std::uint64_t double_to_canonical_bits(double x) noexcept {
  if (x == 0.0) x = 0.0;  // Canonicalize -0.0 -> +0.0 while preserving exact non-zero FP64 bits.
  std::uint64_t bits = 0;
  std::memcpy(&bits, &x, sizeof(double));
  return bits;
}

template <typename T>
inline void resolve_base_psi(CudaContext& ctx,
                             const GpuWavefunction<T>& wf,
                             std::size_t B,
                             const T* d_R,
                             const T* d_base_sign,
                             const T* d_base_log_abs,
                             GpuSymmetryEvalCache<T>* eval_cache,
                             const T*& s0_out,
                             const T*& l0_out) {
  if (d_base_sign != nullptr && d_base_log_abs != nullptr) {
    s0_out = d_base_sign;
    l0_out = d_base_log_abs;
    return;
  }
  if (eval_cache != nullptr) {
    const auto base_key = GpuSymmetryEvalCache<T>::make_key(
        net::identity_matrix_3x3(), std::array<double, 3>{0.0, 0.0, 0.0}, d_R, B, &wf,
        ctx.device_id(), /*flags=*/1ULL);
    if (const auto hit = eval_cache->lookup(base_key)) {
      s0_out = hit.d_sign;
      l0_out = hit.d_log_abs;
      return;
    }
    auto slot = eval_cache->acquire_slot(ctx, base_key);
    wf.eval_log_psi_batch(ctx, B, d_R, slot.d_sign, slot.d_log_abs);
    eval_cache->commit_slot(slot.index);
    s0_out = slot.d_sign;
    l0_out = slot.d_log_abs;
    return;
  }
  T* s0_tmp = ctx.arena().alloc<T>(B);
  T* l0_tmp = ctx.arena().alloc<T>(B);
  wf.eval_log_psi_batch(ctx, B, d_R, s0_tmp, l0_tmp);
  s0_out = s0_tmp;
  l0_out = l0_tmp;
}

__device__ __forceinline__ double warp_sum_f64_symm(double val) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    val += __shfl_xor_sync(kFullWarpMask, val, offset);
  }
  return val;
}

__device__ __forceinline__ uint4 philox4x32_10_symm(uint4 ctr, uint2 key) {
  constexpr std::uint32_t kM0 = 0xD2511F53u;
  constexpr std::uint32_t kM1 = 0xCD9E8D57u;
  constexpr std::uint32_t kW0 = 0x9E3779B9u;
  constexpr std::uint32_t kW1 = 0xBB67AE85u;
#pragma unroll
  for (int r = 0; r < 10; ++r) {
    const std::uint32_t hi0 = __umulhi(kM0, ctr.x);
    const std::uint32_t lo0 = kM0 * ctr.x;
    const std::uint32_t hi1 = __umulhi(kM1, ctr.z);
    const std::uint32_t lo1 = kM1 * ctr.z;
    ctr = make_uint4(hi1 ^ ctr.y ^ key.x, lo1, hi0 ^ ctr.w ^ key.y, lo0);
    key.x += kW0;
    key.y += kW1;
  }
  return ctr;
}

__device__ __forceinline__ double u32_pair_open01_symm(std::uint32_t lo, std::uint32_t hi) {
  const std::uint64_t u53 = ((static_cast<std::uint64_t>(hi) << 32) | lo) >> 11;
  return (static_cast<double>(u53) + 0.5) * 0x1.0p-53;
}

__device__ __forceinline__ void sample_so3_philox_symm(std::uint64_t seed,
                                                       std::uint64_t step,
                                                       std::uint64_t uid,
                                                       double Q[9]) {
  const uint2 key = make_uint2(static_cast<std::uint32_t>(seed ^ 0x517CC1B7u),
                               static_cast<std::uint32_t>((seed >> 32) ^ 0x27220A95u));
  const uint4 c0 = make_uint4(static_cast<std::uint32_t>(uid * 2ULL + 0ULL),
                              static_cast<std::uint32_t>((uid * 2ULL + 0ULL) >> 32),
                              static_cast<std::uint32_t>(step),
                              static_cast<std::uint32_t>(step >> 32));
  const uint4 c1 = make_uint4(static_cast<std::uint32_t>(uid * 2ULL + 1ULL),
                              static_cast<std::uint32_t>((uid * 2ULL + 1ULL) >> 32),
                              static_cast<std::uint32_t>(step),
                              static_cast<std::uint32_t>(step >> 32));
  const uint4 r0 = philox4x32_10_symm(c0, key);
  const uint4 r1 = philox4x32_10_symm(c1, key);

  const double u0 = u32_pair_open01_symm(r0.x, r0.y);
  const double u1 = u32_pair_open01_symm(r0.z, r0.w);
  const double u2 = u32_pair_open01_symm(r1.x, r1.y);
  const double u3 = u32_pair_open01_symm(r1.z, r1.w);

  const double m0 = sqrt(-2.0 * log(u0));
  const double m1 = sqrt(-2.0 * log(u2));
  double s0 = 0.0, cs0 = 0.0, s1 = 0.0, cs1 = 0.0;
  sincos(6.283185307179586476925286766559 * u1, &s0, &cs0);
  sincos(6.283185307179586476925286766559 * u3, &s1, &cs1);

  double q0 = m0 * cs0;
  double q1 = m0 * s0;
  double q2 = m1 * cs1;
  double q3 = m1 * s1;
  const double n2 = q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3;
  if (n2 > 1e-24) {
    const double inv_n = rsqrt(n2);
    q0 *= inv_n;
    q1 *= inv_n;
    q2 *= inv_n;
    q3 *= inv_n;
  } else {
    q0 = 1.0;
    q1 = q2 = q3 = 0.0;
  }

  Q[0] = 1.0 - 2.0 * (q2 * q2 + q3 * q3);
  Q[1] = 2.0 * (q1 * q2 - q0 * q3);
  Q[2] = 2.0 * (q1 * q3 + q0 * q2);
  Q[3] = 2.0 * (q1 * q2 + q0 * q3);
  Q[4] = 1.0 - 2.0 * (q1 * q1 + q3 * q3);
  Q[5] = 2.0 * (q2 * q3 - q0 * q1);
  Q[6] = 2.0 * (q1 * q3 - q0 * q2);
  Q[7] = 2.0 * (q2 * q3 + q0 * q1);
  Q[8] = 1.0 - 2.0 * (q1 * q1 + q2 * q2);
}

__device__ __forceinline__ double clipped_real_ratio_dev(double s0,
                                                         double l0,
                                                         double sg,
                                                         double lg,
                                                         double log_clip) {
  if (s0 == 0.0 || sg == 0.0 || !isfinite(l0) || !isfinite(lg)) return 0.0;
  double dlog = lg - l0;
  if (log_clip > 0.0) {
    dlog = fmin(fmax(dlog, -log_clip), log_clip);
  }
  return (s0 * sg) * exp(dlog);
}

// =============================================================================
// Device Kernels
// =============================================================================

template <typename T>
__global__ void transform_positions_3d_kernel(std::size_t B,
                                              std::size_t ne,
                                              const T* __restrict__ R_in,
                                              const double* __restrict__ M,
                                              double ox,
                                              double oy,
                                              double oz,
                                              T* __restrict__ R_out) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t total = B * ne;
  if (idx >= total) return;
  const std::size_t base = 3 * idx;
  const double dx = static_cast<double>(R_in[base + 0]) - ox;
  const double dy = static_cast<double>(R_in[base + 1]) - oy;
  const double dz = static_cast<double>(R_in[base + 2]) - oz;
  R_out[base + 0] = static_cast<T>(ox + M[0] * dx + M[1] * dy + M[2] * dz);
  R_out[base + 1] = static_cast<T>(oy + M[3] * dx + M[4] * dy + M[5] * dz);
  R_out[base + 2] = static_cast<T>(oz + M[6] * dx + M[7] * dy + M[8] * dz);
}

template <typename T>
__global__ void transform_metric_chol_kernel(std::size_t B,
                                             std::size_t ne,
                                             const T* __restrict__ L_in,
                                             const double* __restrict__ M,
                                             T* __restrict__ L_out) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t total = B * ne;
  if (idx >= total) return;
  const T* Le = L_in + 9 * idx;
  T* Lpe = L_out + 9 * idx;
  double le[9];
#pragma unroll
  for (int i = 0; i < 9; ++i) le[i] = static_cast<double>(Le[i]);
#pragma unroll
  for (int a = 0; a < 3; ++a) {
#pragma unroll
    for (int b = 0; b < 3; ++b) {
      Lpe[3 * a + b] = static_cast<T>(M[3 * a + 0] * le[0 + b] + M[3 * a + 1] * le[3 + b] +
                                      M[3 * a + 2] * le[6 + b]);
    }
  }
}

template <typename T>
__global__ void rotate_grad_back_kernel(std::size_t B,
                                        std::size_t ne,
                                        const double* __restrict__ M,
                                        T* __restrict__ grad) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t total = B * ne;
  if (idx >= total) return;
  const std::size_t base = 3 * idx;
  const double gx = static_cast<double>(grad[base + 0]);
  const double gy = static_cast<double>(grad[base + 1]);
  const double gz = static_cast<double>(grad[base + 2]);
  grad[base + 0] = static_cast<T>(M[0] * gx + M[3] * gy + M[6] * gz);
  grad[base + 1] = static_cast<T>(M[1] * gx + M[4] * gy + M[7] * gz);
  grad[base + 2] = static_cast<T>(M[2] * gx + M[5] * gy + M[8] * gz);
}

template <typename T>
__global__ void combine_projected_log_psi_kernel(std::size_t B,
                                                 std::size_t nt,
                                                 const double* __restrict__ coeffs,
                                                 const T* __restrict__ all_sign,
                                                 const T* __restrict__ all_log,
                                                 T* __restrict__ out_sign,
                                                 T* __restrict__ out_log,
                                                 T* __restrict__ out_alpha) {
  const std::size_t b = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (b >= B) return;

  double shift = -1e30;
  bool any_valid = false;
  for (std::size_t m = 0; m < nt; ++m) {
    const double cm = coeffs[m];
    const double lm = static_cast<double>(all_log[m * B + b]);
    if (cm != 0.0 && isfinite(lm)) {
      shift = any_valid ? fmax(shift, lm) : lm;
      any_valid = true;
    }
  }
  if (!any_valid) {
    if (out_sign != nullptr) out_sign[b] = T(1);
    if (out_log != nullptr) out_log[b] = static_cast<T>(-INFINITY);
    if (out_alpha != nullptr) {
      for (std::size_t m = 0; m < nt; ++m) out_alpha[m * B + b] = T(0);
    }
    return;
  }

  double w_sum = 0.0;
  for (std::size_t m = 0; m < nt; ++m) {
    const double cm = coeffs[m];
    const double sm = static_cast<double>(all_sign[m * B + b]);
    const double lm = static_cast<double>(all_log[m * B + b]);
    if (cm != 0.0 && sm != 0.0 && isfinite(lm)) {
      w_sum += cm * sm * exp(lm - shift);
    }
  }
  const double abs_sum = fabs(w_sum);
  if (out_sign != nullptr) out_sign[b] = (w_sum < 0.0) ? T(-1) : T(1);
  if (out_log != nullptr) {
    out_log[b] = (abs_sum > 0.0) ? static_cast<T>(shift + log(abs_sum)) : static_cast<T>(-INFINITY);
  }
  if (out_alpha != nullptr) {
    if (abs_sum > 0.0) {
      const double inv_w = 1.0 / w_sum;
      for (std::size_t m = 0; m < nt; ++m) {
        const double cm = coeffs[m];
        const double sm = static_cast<double>(all_sign[m * B + b]);
        const double lm = static_cast<double>(all_log[m * B + b]);
        const double wm = (cm != 0.0 && sm != 0.0 && isfinite(lm)) ? (cm * sm * exp(lm - shift)) : 0.0;
        out_alpha[m * B + b] = static_cast<T>(wm * inv_w);
      }
    } else {
      for (std::size_t m = 0; m < nt; ++m) out_alpha[m * B + b] = T(0);
    }
  }
}

// 1 block per walker `b`, 256 threads per block; dynamic shared memory = `(nt + 256) * sizeof(double)`.
template <typename T>
__global__ void combine_projected_jet_kernel(std::size_t B,
                                             std::size_t D,
                                             std::size_t nt,
                                             const double* __restrict__ coeffs,
                                             const T* __restrict__ all_sign,
                                             const T* __restrict__ all_log,
                                             const T* __restrict__ all_grad,
                                             const T* __restrict__ all_lap,
                                             T* __restrict__ out_sign,
                                             T* __restrict__ out_log,
                                             T* __restrict__ out_grad,
                                             T* __restrict__ out_lap) {
  extern __shared__ double smem[];
  double* s_alpha = smem;          // `[nt]`
  double* s_red = smem + nt;       // `[blockDim.x]`

  const std::size_t b = static_cast<std::size_t>(blockIdx.x);
  if (b >= B) return;
  const unsigned int tid = threadIdx.x;

  __shared__ int s_valid_nonzero;
  if (tid == 0) {
    double shift = -1e30;
    bool any_valid = false;
    for (std::size_t m = 0; m < nt; ++m) {
      const double cm = coeffs[m];
      const double lm = static_cast<double>(all_log[m * B + b]);
      if (cm != 0.0 && isfinite(lm)) {
        shift = any_valid ? fmax(shift, lm) : lm;
        any_valid = true;
      }
    }
    if (!any_valid) {
      if (out_sign != nullptr) out_sign[b] = T(1);
      if (out_log != nullptr) out_log[b] = static_cast<T>(-INFINITY);
      if (out_lap != nullptr) out_lap[b] = T(0);
      for (std::size_t m = 0; m < nt; ++m) s_alpha[m] = 0.0;
      s_valid_nonzero = 0;
    } else {
      double w_sum = 0.0;
      for (std::size_t m = 0; m < nt; ++m) {
        const double cm = coeffs[m];
        const double sm = static_cast<double>(all_sign[m * B + b]);
        const double lm = static_cast<double>(all_log[m * B + b]);
        const double wm =
            (cm != 0.0 && sm != 0.0 && isfinite(lm)) ? (cm * sm * exp(lm - shift)) : 0.0;
        s_alpha[m] = wm;
        w_sum += wm;
      }
      const double abs_sum = fabs(w_sum);
      if (out_sign != nullptr) out_sign[b] = (w_sum < 0.0) ? T(-1) : T(1);
      if (out_log != nullptr) {
        out_log[b] =
            (abs_sum > 0.0) ? static_cast<T>(shift + log(abs_sum)) : static_cast<T>(-INFINITY);
      }
      if (abs_sum > 0.0) {
        const double inv_w = 1.0 / w_sum;
        for (std::size_t m = 0; m < nt; ++m) s_alpha[m] *= inv_w;
        s_valid_nonzero = 1;
      } else {
        if (out_lap != nullptr) out_lap[b] = T(0);
        for (std::size_t m = 0; m < nt; ++m) s_alpha[m] = 0.0;
        s_valid_nonzero = 0;
      }
    }
  }
  __syncthreads();

  if (!s_valid_nonzero) {
    if (out_grad != nullptr) {
      for (std::size_t d = tid; d < D; d += blockDim.x) out_grad[b * D + d] = T(0);
    }
    return;
  }

  double local_lap = 0.0;
  if (tid == 0 && out_lap != nullptr) {
    for (std::size_t m = 0; m < nt; ++m) {
      const double am = s_alpha[m];
      if (am != 0.0) local_lap += am * static_cast<double>(all_lap[m * B + b]);
    }
  }

  if (all_grad != nullptr) {
    for (std::size_t d = tid; d < D; d += blockDim.x) {
      double gbar = 0.0;
      for (std::size_t m = 0; m < nt; ++m) {
        const double am = s_alpha[m];
        if (am != 0.0) {
          gbar += am * static_cast<double>(all_grad[(m * B + b) * D + d]);
        }
      }
      if (out_grad != nullptr) out_grad[b * D + d] = static_cast<T>(gbar);
      if (out_lap != nullptr) {
        for (std::size_t m = 0; m < nt; ++m) {
          const double am = s_alpha[m];
          if (am != 0.0) {
            const double diff = static_cast<double>(all_grad[(m * B + b) * D + d]) - gbar;
            local_lap += am * diff * diff;
          }
        }
      }
    }
  }

  if (out_lap != nullptr) {
    s_red[tid] = local_lap;
    __syncthreads();
    for (unsigned int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
      if (tid < stride) s_red[tid] += s_red[tid + stride];
      __syncthreads();
    }
    if (tid == 0) out_lap[b] = static_cast<T>(s_red[0]);
  }
}

template <typename T>
__global__ void mul_walker_weights_kernel(std::size_t B,
                                          const T* __restrict__ alpha_m,
                                          const T* __restrict__ walker_weights,
                                          T* __restrict__ eff_weights) {
  const std::size_t b = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (b >= B) return;
  const double a = static_cast<double>(alpha_m[b]);
  const double w = (walker_weights != nullptr) ? static_cast<double>(walker_weights[b]) : 1.0;
  eff_weights[b] = static_cast<T>(a * w);
}

template <typename T>
__global__ void axpy_weighted_rows_kernel(std::size_t B_c,
                                          std::size_t P,
                                          const T* __restrict__ alpha_m_chunk,
                                          const T* __restrict__ O_tmp,
                                          std::size_t ld_tmp,
                                          T* __restrict__ O_dst,
                                          std::size_t ld_dst) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t total = B_c * P;
  if (idx >= total) return;
  const std::size_t b = idx / P;
  const std::size_t p = idx - b * P;
  const double a = static_cast<double>(alpha_m_chunk[b]);
  const double v = static_cast<double>(O_dst[b * ld_dst + p]) +
                   a * static_cast<double>(O_tmp[b * ld_tmp + p]);
  O_dst[b * ld_dst + p] = static_cast<T>(v);
}

template <typename T>
__global__ void fill_constant_kernel(std::size_t n, T val, T* out) {
  const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) out[i] = val;
}

template <typename T>
__global__ void accum_ratio_term_kernel(std::size_t B,
                                        double coeff,
                                        double log_clip,
                                        const T* __restrict__ s0,
                                        const T* __restrict__ l0,
                                        const T* __restrict__ sg,
                                        const T* __restrict__ lg,
                                        double* __restrict__ acc_f64) {
  const std::size_t b = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (b >= B) return;
  const double r = clipped_real_ratio_dev(static_cast<double>(s0[b]), static_cast<double>(l0[b]),
                                          static_cast<double>(sg[b]), static_cast<double>(lg[b]),
                                          log_clip);
  acc_f64[b] += coeff * r;
}

template <typename T>
__global__ void transform_random_so3_pair_kernel(std::size_t B,
                                                 std::size_t ne,
                                                 std::uint64_t seed,
                                                 std::uint64_t step_idx,
                                                 const T* __restrict__ R_in,
                                                 double ox,
                                                 double oy,
                                                 double oz,
                                                 T* __restrict__ R_plus,
                                                 T* __restrict__ R_minus) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t total = B * ne;
  if (idx >= total) return;
  const std::size_t b = idx / ne;
  double Q[9];
  sample_so3_philox_symm(seed, step_idx, b, Q);

  const std::size_t base = 3 * idx;
  const double dx = static_cast<double>(R_in[base + 0]) - ox;
  const double dy = static_cast<double>(R_in[base + 1]) - oy;
  const double dz = static_cast<double>(R_in[base + 2]) - oz;

  // R_plus = o + Q * (r - o)
  R_plus[base + 0] = static_cast<T>(ox + Q[0] * dx + Q[1] * dy + Q[2] * dz);
  R_plus[base + 1] = static_cast<T>(oy + Q[3] * dx + Q[4] * dy + Q[5] * dz);
  R_plus[base + 2] = static_cast<T>(oz + Q[6] * dx + Q[7] * dy + Q[8] * dz);

  // R_minus = o + Q^T * (r - o)
  R_minus[base + 0] = static_cast<T>(ox + Q[0] * dx + Q[3] * dy + Q[6] * dz);
  R_minus[base + 1] = static_cast<T>(oy + Q[1] * dx + Q[4] * dy + Q[7] * dz);
  R_minus[base + 2] = static_cast<T>(oz + Q[2] * dx + Q[5] * dy + Q[8] * dz);
}

template <typename T>
__global__ void accum_so3_pair_penalty_kernel(std::size_t B,
                                              double so3_weight,
                                              double log_clip,
                                              const T* __restrict__ s0,
                                              const T* __restrict__ l0,
                                              const T* __restrict__ sp,
                                              const T* __restrict__ lp,
                                              const T* __restrict__ sm,
                                              const T* __restrict__ lm,
                                              double* __restrict__ acc_f64) {
  const std::size_t b = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (b >= B) return;
  const double s0d = static_cast<double>(s0[b]);
  const double l0d = static_cast<double>(l0[b]);
  const double rp =
      clipped_real_ratio_dev(s0d, l0d, static_cast<double>(sp[b]), static_cast<double>(lp[b]), log_clip);
  const double rm =
      clipped_real_ratio_dev(s0d, l0d, static_cast<double>(sm[b]), static_cast<double>(lm[b]), log_clip);
  acc_f64[b] += so3_weight * (2.0 - rp - rm);
}

template <typename T>
__global__ void finalize_and_sum_f64_kernel(std::size_t B,
                                            const double* __restrict__ src_f64,
                                            double energy_scale,
                                            T* __restrict__ out_val,
                                            T* __restrict__ add_to_energy,
                                            double* __restrict__ sum_scalar) {
  const std::size_t b = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  double v = 0.0;
  if (b < B) {
    v = src_f64[b];
    if (out_val != nullptr) out_val[b] = static_cast<T>(v);
    if (add_to_energy != nullptr && energy_scale != 0.0) {
      add_to_energy[b] = static_cast<T>(static_cast<double>(add_to_energy[b]) + energy_scale * v);
    }
  }
  const double wsum = warp_sum_f64_symm(v);
  if ((threadIdx.x & 31u) == 0u) {
    atomicAdd(sum_scalar, wsum);
  }
}

template <typename T>
__global__ void store_ratio_row_kernel(std::size_t B,
                                       double log_clip,
                                       const T* __restrict__ s0,
                                       const T* __restrict__ l0,
                                       const T* __restrict__ sg,
                                       const T* __restrict__ lg,
                                       double* __restrict__ ratio_row_f64) {
  const std::size_t b = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (b >= B) return;
  ratio_row_f64[b] = clipped_real_ratio_dev(static_cast<double>(s0[b]), static_cast<double>(l0[b]),
                                            static_cast<double>(sg[b]), static_cast<double>(lg[b]),
                                            log_clip);
}

__global__ void reduce_symmetry_obs_kernel(std::size_t B,
                                           std::size_t n_ops,
                                           const double* __restrict__ all_ratios,
                                           const int* __restrict__ op_offsets,
                                           const int* __restrict__ op_mat_indices,
                                           double* __restrict__ out_sums_2x_nops) {
  const std::size_t b = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  for (std::size_t i = 0; i < n_ops; ++i) {
    double k_val = 0.0;
    double k2_val = 0.0;
    if (b < B) {
      const int beg = op_offsets[i];
      const int end = op_offsets[i + 1];
      double k_sum = 0.0;
      for (int idx = beg; idx < end; ++idx) {
        const int m_idx = op_mat_indices[idx];
        k_sum += all_ratios[static_cast<std::size_t>(m_idx) * B + b];
      }
      k_val = k_sum / static_cast<double>(end - beg);
      k2_val = k_val * k_val;
    }
    const double wk = warp_sum_f64_symm(k_val);
    const double wk2 = warp_sum_f64_symm(k2_val);
    if ((threadIdx.x & 31u) == 0u) {
      atomicAdd(&out_sums_2x_nops[2 * i + 0], wk);
      atomicAdd(&out_sums_2x_nops[2 * i + 1], wk2);
    }
  }
}

template <typename T>
__global__ void build_swapped_pairs_kernel(std::size_t B,
                                           std::size_t ne,
                                           std::size_t n_up,
                                           std::size_t n_dn,
                                           std::size_t pair_start,
                                           std::size_t n_pairs_chunk,
                                           const T* __restrict__ R_in,
                                           T* __restrict__ R_swap_out) {
  const std::size_t D = 3 * ne;
  const std::size_t total = n_pairs_chunk * B * D;
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;

  const std::size_t d = idx % D;
  const std::size_t rem = idx / D;
  const std::size_t b = rem % B;
  const std::size_t local_p = rem / B;

  const std::size_t pair_id = pair_start + local_p;
  const std::size_t ia = pair_id / n_dn;
  const std::size_t ib = n_up + (pair_id % n_dn);
  const std::size_t e = d / 3;
  const std::size_t c = d - 3 * e;

  std::size_t src_e = e;
  if (e == ia) src_e = ib;
  else if (e == ib) src_e = ia;
  R_swap_out[idx] = R_in[b * D + 3 * src_e + c];
}

template <typename T>
__global__ void accum_s2_pairs_kernel(std::size_t B,
                                      std::size_t n_pairs_chunk,
                                      double log_clip,
                                      const T* __restrict__ s0,
                                      const T* __restrict__ l0,
                                      const T* __restrict__ s_swap,
                                      const T* __restrict__ l_swap,
                                      double* __restrict__ s2_acc_f64) {
  const std::size_t b = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (b >= B) return;
  const double s0d = static_cast<double>(s0[b]);
  const double l0d = static_cast<double>(l0[b]);
  if (s0d == 0.0 || !isfinite(l0d)) return;

  double sub = 0.0;
  for (std::size_t p = 0; p < n_pairs_chunk; ++p) {
    sub += clipped_real_ratio_dev(s0d, l0d, static_cast<double>(s_swap[p * B + b]),
                                  static_cast<double>(l_swap[p * B + b]), log_clip);
  }
  s2_acc_f64[b] -= sub;
}

}  // namespace

// =============================================================================
// 1. `GpuSymmetryProjectedWavefunction<T>`
// =============================================================================

template <typename T>
GpuSymmetryProjectedWavefunction<T>::GpuSymmetryProjectedWavefunction(
    std::shared_ptr<GpuWavefunction<T>> inner,
    std::vector<net::SymmetryTerm> terms,
    std::array<double, 3> origin)
    : inner_(std::move(inner)), terms_(std::move(terms)), origin_(origin) {
  if (!inner_) {
    throw std::invalid_argument("GpuSymmetryProjectedWavefunction requires non-null inner wavefunction");
  }
  if (inner_->system().ndim != 3) {
    throw std::invalid_argument("GpuSymmetryProjectedWavefunction requires 3D system");
  }
  if (terms_.empty()) {
    throw std::invalid_argument("GpuSymmetryProjectedWavefunction requires non-empty projection terms");
  }
  this->set_chunk_sizes(inner_->log_psi_chunk_size(), inner_->jet_chunk_size(),
                        inner_->vjp_chunk_size());

  const std::size_t nt = terms_.size();
  is_identity_.resize(nt, false);
  std::vector<double> h_mats(nt * 9, 0.0);
  std::vector<double> h_coeffs(nt, 0.0);
  for (std::size_t m = 0; m < nt; ++m) {
    is_identity_[m] = mat3_is_identity(terms_[m].matrix);
    for (int k = 0; k < 9; ++k) h_mats[m * 9 + k] = terms_[m].matrix[static_cast<std::size_t>(k)];
    h_coeffs[m] = terms_[m].coeff;
  }
  d_matrices_.upload(h_mats.data(), nt * 9);
  d_coeffs_.upload(h_coeffs.data(), nt);
}

template <typename T>
void GpuSymmetryProjectedWavefunction<T>::eval_log_psi_batch(CudaContext& ctx,
                                                             std::size_t B,
                                                             const T* d_R,
                                                             T* d_sign,
                                                             T* d_log_abs) const {
  ctx.bind_device();
  if (B == 0) return;
  const std::size_t ne = system().num_electrons();
  const std::size_t D = 3 * ne;
  const std::size_t nt = terms_.size();
  const std::size_t chunk = std::max<std::size_t>(1, this->log_psi_chunk_size_);

  for (std::size_t b0 = 0; b0 < B; b0 += chunk) {
    const std::size_t B_c = std::min(chunk, B - b0);
    DeviceArenaScope scope(ctx.arena());
    T* d_all_sign = ctx.arena().alloc<T>(nt * B_c);
    T* d_all_log = ctx.arena().alloc<T>(nt * B_c);
    T* d_R_rot = ctx.arena().alloc<T>(B_c * D);
    const T* d_R_c = d_R + b0 * D;

    const unsigned int rot_blocks = static_cast<unsigned int>((B_c * ne + 255) / 256);
    for (std::size_t m = 0; m < nt; ++m) {
      const T* d_Rm = d_R_c;
      if (!is_identity_[m]) {
        transform_positions_3d_kernel<T><<<rot_blocks, 256, 0, ctx.stream()>>>(
            B_c, ne, d_R_c, d_matrices_.data() + m * 9, origin_[0], origin_[1], origin_[2],
            d_R_rot);
        FERMINET_CUDA_LAUNCH_CHECK();
        d_Rm = d_R_rot;
      }
      inner_->eval_log_psi_batch(ctx, B_c, d_Rm, d_all_sign + m * B_c, d_all_log + m * B_c);
    }

    const unsigned int comb_blocks = static_cast<unsigned int>((B_c + 255) / 256);
    combine_projected_log_psi_kernel<T><<<comb_blocks, 256, 0, ctx.stream()>>>(
        B_c, nt, d_coeffs_.data(), d_all_sign, d_all_log,
        (d_sign != nullptr) ? (d_sign + b0) : nullptr,
        (d_log_abs != nullptr) ? (d_log_abs + b0) : nullptr, nullptr);
    FERMINET_CUDA_LAUNCH_CHECK();
  }
}

template <typename T>
void GpuSymmetryProjectedWavefunction<T>::eval_jet_batch(CudaContext& ctx,
                                                         std::size_t B,
                                                         const T* d_R,
                                                         T* d_sign,
                                                         T* d_log_abs,
                                                         T* d_grad_r,
                                                         T* d_lap_r,
                                                         const T* d_metric_chol_LT) const {
  ctx.bind_device();
  if (B == 0) return;
  const std::size_t ne = system().num_electrons();
  const std::size_t D = 3 * ne;
  const std::size_t nt = terms_.size();
  const bool need_grad_buf = (d_grad_r != nullptr) || (d_lap_r != nullptr);
  // Keep peak temporary `[nt * B_c * D]` well bounded even for `nt = 24` (`D6h`).
  const std::size_t max_b_for_grad =
      (need_grad_buf && nt * D > 0)
          ? std::max<std::size_t>(16, (64ULL * 1024ULL * 1024ULL) / (nt * D * sizeof(T)))
          : this->jet_chunk_size_;
  const std::size_t chunk = std::max<std::size_t>(1, std::min(this->jet_chunk_size_, max_b_for_grad));

  for (std::size_t b0 = 0; b0 < B; b0 += chunk) {
    const std::size_t B_c = std::min(chunk, B - b0);
    DeviceArenaScope scope(ctx.arena());
    T* d_all_sign = ctx.arena().alloc<T>(nt * B_c);
    T* d_all_log = ctx.arena().alloc<T>(nt * B_c);
    T* d_all_grad = need_grad_buf ? ctx.arena().alloc<T>(nt * B_c * D) : nullptr;
    T* d_all_lap = (d_lap_r != nullptr) ? ctx.arena().alloc<T>(nt * B_c) : nullptr;
    T* d_R_rot = ctx.arena().alloc<T>(B_c * D);
    T* d_L_rot = (d_metric_chol_LT != nullptr) ? ctx.arena().alloc<T>(B_c * ne * 9) : nullptr;

    const T* d_R_c = d_R + b0 * D;
    const T* d_L_c = (d_metric_chol_LT != nullptr) ? (d_metric_chol_LT + b0 * ne * 9) : nullptr;
    const unsigned int rot_blocks = static_cast<unsigned int>((B_c * ne + 255) / 256);

    for (std::size_t m = 0; m < nt; ++m) {
      const T* d_Rm = d_R_c;
      const T* d_Lm = d_L_c;
      if (!is_identity_[m]) {
        transform_positions_3d_kernel<T><<<rot_blocks, 256, 0, ctx.stream()>>>(
            B_c, ne, d_R_c, d_matrices_.data() + m * 9, origin_[0], origin_[1], origin_[2],
            d_R_rot);
        FERMINET_CUDA_LAUNCH_CHECK();
        d_Rm = d_R_rot;
        if (d_L_c != nullptr) {
          transform_metric_chol_kernel<T><<<rot_blocks, 256, 0, ctx.stream()>>>(
              B_c, ne, d_L_c, d_matrices_.data() + m * 9, d_L_rot);
          FERMINET_CUDA_LAUNCH_CHECK();
          d_Lm = d_L_rot;
        }
      }

      T* g_m = need_grad_buf ? (d_all_grad + m * B_c * D) : nullptr;
      T* lap_m = (d_lap_r != nullptr) ? (d_all_lap + m * B_c) : nullptr;
      inner_->eval_jet_batch(ctx, B_c, d_Rm, d_all_sign + m * B_c, d_all_log + m * B_c, g_m, lap_m,
                             d_Lm);

      // Euclidean mode: rotate `grad_{R'_e}` back via `M^T` (`Laplacian` is O(3)-invariant).
      if (!is_identity_[m] && d_L_c == nullptr && g_m != nullptr) {
        rotate_grad_back_kernel<T><<<rot_blocks, 256, 0, ctx.stream()>>>(
            B_c, ne, d_matrices_.data() + m * 9, g_m);
        FERMINET_CUDA_LAUNCH_CHECK();
      }
    }

    const unsigned int block_threads = 256;
    const std::size_t shmem_bytes = (nt + block_threads) * sizeof(double);
    combine_projected_jet_kernel<T>
        <<<static_cast<unsigned int>(B_c), block_threads, shmem_bytes, ctx.stream()>>>(
            B_c, D, nt, d_coeffs_.data(), d_all_sign, d_all_log, d_all_grad, d_all_lap,
            (d_sign != nullptr) ? (d_sign + b0) : nullptr,
            (d_log_abs != nullptr) ? (d_log_abs + b0) : nullptr,
            (d_grad_r != nullptr) ? (d_grad_r + b0 * D) : nullptr,
            (d_lap_r != nullptr) ? (d_lap_r + b0) : nullptr);
    FERMINET_CUDA_LAUNCH_CHECK();
  }
}

template <typename T>
void GpuSymmetryProjectedWavefunction<T>::eval_param_grad_batch_view(
    CudaContext& ctx,
    std::size_t B,
    const T* d_R,
    const T* d_walker_weights,
    T* d_grad_params_out,
    DeviceMatrixView<T> d_spring_O_out,
    DeviceKfacStats<T>* kfac_stats,
    T* d_sign_out,
    T* d_log_abs_out) const {
  ctx.bind_device();
  const std::size_t P = num_params();
  if (kfac_stats != nullptr) {
    if (kfac_stats->num_blocks() != param_blocks().size()) {
      kfac_stats->init(param_blocks());
    }
    kfac_stats->zero_async(ctx);
  }
  if (B == 0) {
    if (d_grad_params_out != nullptr && P > 0) {
      FERMINET_CUDA_CHECK(cudaMemsetAsync(d_grad_params_out, 0, P * sizeof(T), ctx.stream()));
    }
    return;
  }
  if (P == 0) {
    if (d_sign_out != nullptr || d_log_abs_out != nullptr) {
      eval_log_psi_batch(ctx, B, d_R, d_sign_out, d_log_abs_out);
    }
    return;
  }

  const std::size_t ne = system().num_electrons();
  const std::size_t D = 3 * ne;
  const std::size_t nt = terms_.size();

  DeviceArenaScope scope(ctx.arena());

  // 1. Forward primal pass to compute exact normalized projection weights `d_alpha [nt, B]`:
  T* d_all_sign = ctx.arena().alloc<T>(nt * B);
  T* d_all_log = ctx.arena().alloc<T>(nt * B);
  T* d_alpha = ctx.arena().alloc<T>(nt * B);
  T* d_R_rot = ctx.arena().alloc<T>(B * D);

  const unsigned int rot_blocks_all = static_cast<unsigned int>((B * ne + 255) / 256);
  for (std::size_t m = 0; m < nt; ++m) {
    const T* d_Rm = d_R;
    if (!is_identity_[m]) {
      transform_positions_3d_kernel<T><<<rot_blocks_all, 256, 0, ctx.stream()>>>(
          B, ne, d_R, d_matrices_.data() + m * 9, origin_[0], origin_[1], origin_[2], d_R_rot);
      FERMINET_CUDA_LAUNCH_CHECK();
      d_Rm = d_R_rot;
    }
    inner_->eval_log_psi_batch(ctx, B, d_Rm, d_all_sign + m * B, d_all_log + m * B);
  }
  {
    const unsigned int comb_blocks = static_cast<unsigned int>((B + 255) / 256);
    combine_projected_log_psi_kernel<T><<<comb_blocks, 256, 0, ctx.stream()>>>(
        B, nt, d_coeffs_.data(), d_all_sign, d_all_log, d_sign_out, d_log_abs_out, d_alpha);
    FERMINET_CUDA_LAUNCH_CHECK();
  }

  // 2A. Fast weighted-gradient / KFAC path (zero `[B, P]` allocation!):
  if (d_spring_O_out.empty()) {
    T* d_eff_w = ctx.arena().alloc<T>(B);
    T* d_grad_tmp = (nt > 1 && d_grad_params_out != nullptr) ? ctx.arena().alloc<T>(P) : nullptr;
    const unsigned int w_blocks = static_cast<unsigned int>((B + 255) / 256);

    for (std::size_t m = 0; m < nt; ++m) {
      const T* d_Rm = d_R;
      if (!is_identity_[m]) {
        transform_positions_3d_kernel<T><<<rot_blocks_all, 256, 0, ctx.stream()>>>(
            B, ne, d_R, d_matrices_.data() + m * 9, origin_[0], origin_[1], origin_[2], d_R_rot);
        FERMINET_CUDA_LAUNCH_CHECK();
        d_Rm = d_R_rot;
      }
      mul_walker_weights_kernel<T><<<w_blocks, 256, 0, ctx.stream()>>>(
          B, d_alpha + m * B, d_walker_weights, d_eff_w);
      FERMINET_CUDA_LAUNCH_CHECK();
      T* g_dst = (d_grad_params_out == nullptr) ? nullptr : ((m == 0) ? d_grad_params_out : d_grad_tmp);
      inner_->eval_param_grad_batch_view(ctx, B, d_Rm, d_eff_w, g_dst, DeviceMatrixView<T>{},
                                         (m == 0) ? kfac_stats : nullptr, nullptr, nullptr);
      if (m > 0 && d_grad_params_out != nullptr) {
        blas::axpy<T>(ctx, P, T(1), d_grad_tmp, d_grad_params_out);
      }
      if (d_grad_params_out == nullptr) break;
    }
    return;
  }

  // 2B. Full score matrix `d_spring_O_out [B, P]` path (chunked over `B` for bounded VRAM):
  const std::size_t max_o_rows =
      std::max<std::size_t>(16, (128ULL * 1024ULL * 1024ULL) / (P * sizeof(T)));
  const std::size_t chunk = std::max<std::size_t>(1, std::min(this->vjp_chunk_size_, max_o_rows));

  // If both `d_spring_O_out` and `kfac_stats` are requested and chunked, compute KFAC stats cleanly
  // in one full-batch `m == 0` pass so inner chunking accumulates properly.
  if (kfac_stats != nullptr && chunk < B) {
    const T* d_R0 = d_R;
    if (!is_identity_[0]) {
      transform_positions_3d_kernel<T><<<rot_blocks_all, 256, 0, ctx.stream()>>>(
          B, ne, d_R, d_matrices_.data(), origin_[0], origin_[1], origin_[2], d_R_rot);
      FERMINET_CUDA_LAUNCH_CHECK();
      d_R0 = d_R_rot;
    }
    inner_->eval_param_grad_batch_view(ctx, B, d_R0, nullptr, nullptr, DeviceMatrixView<T>{},
                                       kfac_stats, nullptr, nullptr);
  }

  for (std::size_t b0 = 0; b0 < B; b0 += chunk) {
    const std::size_t B_c = std::min(chunk, B - b0);
    DeviceArenaScope cscope(ctx.arena());
    T* d_O_tmp = ctx.arena().alloc<T>(B_c * P);
    DeviceMatrixView<T> O_tmp_view(d_O_tmp, B_c, P);
    DeviceMatrixView<T> O_sub = d_spring_O_out.submatrix(b0, 0, B_c, P);

    FERMINET_CUDA_CHECK(cudaMemset2DAsync(O_sub.data(), O_sub.ld() * sizeof(T), 0, P * sizeof(T),
                                          B_c, ctx.stream()));

    const T* d_R_c = d_R + b0 * D;
    const unsigned int rot_blocks_c = static_cast<unsigned int>((B_c * ne + 255) / 256);
    const unsigned int axpy_blocks = static_cast<unsigned int>((B_c * P + 255) / 256);

    for (std::size_t m = 0; m < nt; ++m) {
      const T* d_Rm = d_R_c;
      if (!is_identity_[m]) {
        transform_positions_3d_kernel<T><<<rot_blocks_c, 256, 0, ctx.stream()>>>(
            B_c, ne, d_R_c, d_matrices_.data() + m * 9, origin_[0], origin_[1], origin_[2],
            d_R_rot);
        FERMINET_CUDA_LAUNCH_CHECK();
        d_Rm = d_R_rot;
      }
      DeviceKfacStats<T>* pass_kfac = (chunk >= B && b0 == 0 && m == 0) ? kfac_stats : nullptr;
      inner_->eval_param_grad_batch_view(ctx, B_c, d_Rm, nullptr, nullptr, O_tmp_view, pass_kfac,
                                         nullptr, nullptr);
      axpy_weighted_rows_kernel<T><<<axpy_blocks, 256, 0, ctx.stream()>>>(
          B_c, P, d_alpha + m * B + b0, d_O_tmp, P, O_sub.data(), O_sub.ld());
      FERMINET_CUDA_LAUNCH_CHECK();
    }
  }

  if (d_grad_params_out != nullptr) {
    const T* w_ptr = d_walker_weights;
    if (w_ptr == nullptr) {
      T* d_ones = ctx.arena().alloc<T>(B);
      const unsigned int b_blk = static_cast<unsigned int>((B + 255) / 256);
      fill_constant_kernel<T><<<b_blk, 256, 0, ctx.stream()>>>(B, T(1), d_ones);
      FERMINET_CUDA_LAUNCH_CHECK();
      w_ptr = d_ones;
    }
    blas::gemv<T>(ctx, blas::Transpose::kTrans, B, P, T(1), d_spring_O_out.data(),
                  d_spring_O_out.ld(), w_ptr, T(0), d_grad_params_out);
  }
}

// =============================================================================
// 1B. `GpuSymmetryEvalCache<T>`
// =============================================================================

template <typename T>
bool GpuSymmetryEvalCache<T>::Key::operator==(const Key& other) const noexcept {
  return mat_bits == other.mat_bits && origin_bits == other.origin_bits && flags == other.flags &&
         d_R_ptr == other.d_R_ptr && B == other.B && wf_ptr == other.wf_ptr &&
         device_id == other.device_id;
}

template <typename T>
typename GpuSymmetryEvalCache<T>::Key GpuSymmetryEvalCache<T>::make_key(
    const net::Mat3& matrix,
    const std::array<double, 3>& origin,
    const T* d_R_ptr,
    std::size_t B,
    const void* wf_ptr,
    int device_id,
    std::uint64_t flags) noexcept {
  Key k{};
  for (std::size_t i = 0; i < 9; ++i) {
    k.mat_bits[i] = double_to_canonical_bits(matrix[i]);
  }
  for (std::size_t i = 0; i < 3; ++i) {
    k.origin_bits[i] = double_to_canonical_bits(origin[i]);
  }
  k.flags = flags;
  k.d_R_ptr = d_R_ptr;
  k.B = B;
  k.wf_ptr = wf_ptr;
  k.device_id = device_id;
  return k;
}

template <typename T>
void GpuSymmetryEvalCache<T>::begin_step(const T* d_R_ptr, std::size_t B) noexcept {
  for (Entry& e : entries_) {
    e.valid = false;
  }
  step_R_ptr_ = d_R_ptr;
  step_B_ = B;
}

template <typename T>
void GpuSymmetryEvalCache<T>::invalidate() noexcept {
  for (Entry& e : entries_) {
    e.valid = false;
  }
  step_R_ptr_ = nullptr;
  step_B_ = 0;
}

template <typename T>
typename GpuSymmetryEvalCache<T>::View GpuSymmetryEvalCache<T>::lookup(const Key& key) noexcept {
  for (const Entry& e : entries_) {
    if (e.valid && e.key == key) {
      ++hits_;
      return View{e.d_sign.data(), e.d_log_abs.data()};
    }
  }
  ++misses_;
  return View{};
}

template <typename T>
typename GpuSymmetryEvalCache<T>::MutableSlot GpuSymmetryEvalCache<T>::acquire_slot(
    CudaContext& ctx,
    const Key& key) {
  ctx.bind_device();
  const int dev = ctx.device_id();

  std::size_t idx = entries_.size();
  // Prefer an existing slot matching the same key (even if stale) on the same device.
  for (std::size_t i = 0; i < entries_.size(); ++i) {
    if (entries_[i].alloc_device_id == dev && entries_[i].key == key) {
      idx = i;
      break;
    }
  }
  // Otherwise reuse any stale slot already allocated on this device (zero cudaMalloc/cudaFree).
  if (idx == entries_.size()) {
    for (std::size_t i = 0; i < entries_.size(); ++i) {
      if (!entries_[i].valid &&
          (entries_[i].alloc_device_id == dev || entries_[i].alloc_device_id == -1)) {
        idx = i;
        break;
      }
    }
  }
  if (idx == entries_.size()) {
    entries_.emplace_back();
  }

  Entry& e = entries_[idx];
  e.valid = false;
  e.key = key;
  e.alloc_device_id = dev;
  e.d_sign.resize(key.B, false, ctx.stream());
  e.d_log_abs.resize(key.B, false, ctx.stream());
  return MutableSlot{idx, e.d_sign.data(), e.d_log_abs.data()};
}

template <typename T>
void GpuSymmetryEvalCache<T>::commit_slot(std::size_t slot_index) noexcept {
  if (slot_index < entries_.size()) {
    entries_[slot_index].valid = true;
  }
}

template <typename T>
std::size_t GpuSymmetryEvalCache<T>::num_valid() const noexcept {
  std::size_t count = 0;
  for (const Entry& e : entries_) {
    if (e.valid) ++count;
  }
  return count;
}

// =============================================================================
// 2. `GpuSymmetryPenalty<T>`
// =============================================================================

template <typename T>
GpuSymmetryPenalty<T>::GpuSymmetryPenalty(std::vector<net::SymmetryOp> ops,
                                          std::array<double, 3> origin,
                                          double log_ratio_clip)
    : origin_(origin), log_ratio_clip_(log_ratio_clip) {
  net::SymmetryPenaltyEvaluator cpu_pen(std::move(ops), origin, log_ratio_clip);
  c0_total_ = cpu_pen.c0_total();
  unique_terms_ = cpu_pen.unique_terms();
  so3_weight_ = cpu_pen.so3_weight();

  const std::size_t nt = unique_terms_.size();
  if (nt > 0) {
    std::vector<double> h_mats(nt * 9, 0.0);
    std::vector<double> h_coeffs(nt, 0.0);
    for (std::size_t m = 0; m < nt; ++m) {
      for (int k = 0; k < 9; ++k) {
        h_mats[m * 9 + k] = unique_terms_[m].matrix[static_cast<std::size_t>(k)];
      }
      h_coeffs[m] = unique_terms_[m].coeff;
    }
    d_matrices_.upload(h_mats.data(), nt * 9);
    d_coeffs_.upload(h_coeffs.data(), nt);
  }
}

template <typename T>
double GpuSymmetryPenalty<T>::eval_batch(CudaContext& ctx,
                                         const GpuWavefunction<T>& wf,
                                         std::size_t B,
                                         const T* d_R,
                                         const T* d_base_sign,
                                         const T* d_base_log_abs,
                                         std::uint64_t seed,
                                         std::uint64_t step_idx,
                                         T* d_penalty_out,
                                         T* d_add_to_energy,
                                         GpuSymmetryEvalCache<T>* eval_cache) const {
  ctx.bind_device();
  if (B == 0) return 0.0;
  const std::size_t ne = wf.system().num_electrons();
  const std::size_t D = 3 * ne;
  const std::size_t nt = unique_terms_.size();

  DeviceArenaScope scope(ctx.arena());
  const T* s0 = d_base_sign;
  const T* l0 = d_base_log_abs;
  if (nt > 0 || so3_weight_ > 0.0) {
    resolve_base_psi(ctx, wf, B, d_R, d_base_sign, d_base_log_abs, eval_cache, s0, l0);
  }

  double* d_acc = ctx.arena().alloc<double>(B);
  const unsigned int b_blocks = static_cast<unsigned int>((B + 255) / 256);
  fill_constant_kernel<double><<<b_blocks, 256, 0, ctx.stream()>>>(B, c0_total_, d_acc);
  FERMINET_CUDA_LAUNCH_CHECK();

  if (nt > 0) {
    T* d_R_rot = (eval_cache == nullptr) ? ctx.arena().alloc<T>(B * D) : nullptr;
    T* d_sg = (eval_cache == nullptr) ? ctx.arena().alloc<T>(B) : nullptr;
    T* d_lg = (eval_cache == nullptr) ? ctx.arena().alloc<T>(B) : nullptr;
    const unsigned int rot_blocks = static_cast<unsigned int>((B * ne + 255) / 256);
    for (std::size_t m = 0; m < nt; ++m) {
      const T* sg_m = nullptr;
      const T* lg_m = nullptr;
      if (eval_cache != nullptr) {
        const auto key = GpuSymmetryEvalCache<T>::make_key(
            unique_terms_[m].matrix, origin_, d_R, B, &wf, ctx.device_id(), /*flags=*/0ULL);
        if (const auto hit = eval_cache->lookup(key)) {
          sg_m = hit.d_sign;
          lg_m = hit.d_log_abs;
        } else {
          if (d_R_rot == nullptr) d_R_rot = ctx.arena().alloc<T>(B * D);
          auto slot = eval_cache->acquire_slot(ctx, key);
          transform_positions_3d_kernel<T><<<rot_blocks, 256, 0, ctx.stream()>>>(
              B, ne, d_R, d_matrices_.data() + m * 9, origin_[0], origin_[1], origin_[2], d_R_rot);
          FERMINET_CUDA_LAUNCH_CHECK();
          wf.eval_log_psi_batch(ctx, B, d_R_rot, slot.d_sign, slot.d_log_abs);
          eval_cache->commit_slot(slot.index);
          sg_m = slot.d_sign;
          lg_m = slot.d_log_abs;
        }
      } else {
        transform_positions_3d_kernel<T><<<rot_blocks, 256, 0, ctx.stream()>>>(
            B, ne, d_R, d_matrices_.data() + m * 9, origin_[0], origin_[1], origin_[2], d_R_rot);
        FERMINET_CUDA_LAUNCH_CHECK();
        wf.eval_log_psi_batch(ctx, B, d_R_rot, d_sg, d_lg);
        sg_m = d_sg;
        lg_m = d_lg;
      }
      accum_ratio_term_kernel<T><<<b_blocks, 256, 0, ctx.stream()>>>(
          B, unique_terms_[m].coeff, log_ratio_clip_, s0, l0, sg_m, lg_m, d_acc);
      FERMINET_CUDA_LAUNCH_CHECK();
    }
  }

  if (so3_weight_ > 0.0) {
    T* d_R_plus = ctx.arena().alloc<T>(B * D);
    T* d_R_minus = ctx.arena().alloc<T>(B * D);
    T* d_sp = ctx.arena().alloc<T>(B);
    T* d_lp = ctx.arena().alloc<T>(B);
    T* d_sm = ctx.arena().alloc<T>(B);
    T* d_lm = ctx.arena().alloc<T>(B);
    const unsigned int rot_blocks = static_cast<unsigned int>((B * ne + 255) / 256);
    transform_random_so3_pair_kernel<T><<<rot_blocks, 256, 0, ctx.stream()>>>(
        B, ne, seed, step_idx, d_R, origin_[0], origin_[1], origin_[2], d_R_plus, d_R_minus);
    FERMINET_CUDA_LAUNCH_CHECK();
    wf.eval_log_psi_batch(ctx, B, d_R_plus, d_sp, d_lp);
    wf.eval_log_psi_batch(ctx, B, d_R_minus, d_sm, d_lm);
    accum_so3_pair_penalty_kernel<T><<<b_blocks, 256, 0, ctx.stream()>>>(
        B, so3_weight_, log_ratio_clip_, s0, l0, d_sp, d_lp, d_sm, d_lm, d_acc);
    FERMINET_CUDA_LAUNCH_CHECK();
  }

  double* d_sum = ctx.arena().alloc<double>(1);
  FERMINET_CUDA_CHECK(cudaMemsetAsync(d_sum, 0, sizeof(double), ctx.stream()));
  finalize_and_sum_f64_kernel<T><<<b_blocks, 256, 0, ctx.stream()>>>(
      B, d_acc, (d_add_to_energy != nullptr) ? 1.0 : 0.0, d_penalty_out, d_add_to_energy, d_sum);
  FERMINET_CUDA_LAUNCH_CHECK();

  double h_sum = 0.0;
  FERMINET_CUDA_CHECK(
      cudaMemcpyAsync(&h_sum, d_sum, sizeof(double), cudaMemcpyDeviceToHost, ctx.stream()));
  ctx.synchronize();
  return h_sum / static_cast<double>(B);
}

// =============================================================================
// 3. `GpuSymmetryObservable<T>`
// =============================================================================

template <typename T>
GpuSymmetryObservable<T>::GpuSymmetryObservable(std::vector<net::SymmetryOp> ops,
                                                std::array<double, 3> origin,
                                                double log_ratio_clip)
    : cpu_obs_(std::move(ops), origin, log_ratio_clip) {
  const auto& umats = cpu_obs_.unique_mats();
  if (!umats.empty()) {
    std::vector<double> h_mats(umats.size() * 9, 0.0);
    for (std::size_t j = 0; j < umats.size(); ++j) {
      for (int k = 0; k < 9; ++k) h_mats[j * 9 + k] = umats[j][static_cast<std::size_t>(k)];
    }
    d_unique_mats_.upload(h_mats.data(), h_mats.size());
  }

  const auto& op_idx = cpu_obs_.op_mat_indices();
  std::vector<int> h_off(op_idx.size() + 1, 0);
  std::vector<int> h_flat;
  for (std::size_t i = 0; i < op_idx.size(); ++i) {
    for (std::size_t m_idx : op_idx[i]) h_flat.push_back(static_cast<int>(m_idx));
    h_off[i + 1] = static_cast<int>(h_flat.size());
  }
  if (!h_off.empty()) d_op_offsets_.upload(h_off.data(), h_off.size());
  if (!h_flat.empty()) d_op_mat_indices_.upload(h_flat.data(), h_flat.size());
}

template <typename T>
net::SymmetryStatsReport GpuSymmetryObservable<T>::eval_batch(
    CudaContext& ctx,
    const GpuWavefunction<T>& wf,
    std::size_t B,
    const T* d_R,
    const T* d_base_sign,
    const T* d_base_log_abs,
    double err_tol,
    double var_tol,
    GpuSymmetryEvalCache<T>* eval_cache) const {
  ctx.bind_device();
  const std::size_t n_ops = cpu_obs_.num_static_ops();
  if (n_ops == 0 || B == 0) return net::SymmetryStatsReport{};

  const std::size_t ne = wf.system().num_electrons();
  const std::size_t D = 3 * ne;
  const auto& umats = cpu_obs_.unique_mats();
  const std::size_t nu = umats.size();
  const auto& origin = cpu_obs_.origin();
  const double log_clip = cpu_obs_.log_ratio_clip();

  DeviceArenaScope scope(ctx.arena());
  const T* s0 = d_base_sign;
  const T* l0 = d_base_log_abs;
  resolve_base_psi(ctx, wf, B, d_R, d_base_sign, d_base_log_abs, eval_cache, s0, l0);

  double* d_ratios = ctx.arena().alloc<double>(nu * B);
  T* d_R_rot = (eval_cache == nullptr) ? ctx.arena().alloc<T>(B * D) : nullptr;
  T* d_sg = (eval_cache == nullptr) ? ctx.arena().alloc<T>(B) : nullptr;
  T* d_lg = (eval_cache == nullptr) ? ctx.arena().alloc<T>(B) : nullptr;
  const unsigned int rot_blocks = static_cast<unsigned int>((B * ne + 255) / 256);
  const unsigned int b_blocks = static_cast<unsigned int>((B + 255) / 256);

  for (std::size_t j = 0; j < nu; ++j) {
    const T* sg_j = nullptr;
    const T* lg_j = nullptr;
    if (eval_cache != nullptr) {
      const auto key = GpuSymmetryEvalCache<T>::make_key(
          umats[j], origin, d_R, B, &wf, ctx.device_id(), /*flags=*/0ULL);
      if (const auto hit = eval_cache->lookup(key)) {
        sg_j = hit.d_sign;
        lg_j = hit.d_log_abs;
      } else {
        if (d_R_rot == nullptr) d_R_rot = ctx.arena().alloc<T>(B * D);
        auto slot = eval_cache->acquire_slot(ctx, key);
        transform_positions_3d_kernel<T><<<rot_blocks, 256, 0, ctx.stream()>>>(
            B, ne, d_R, d_unique_mats_.data() + j * 9, origin[0], origin[1], origin[2], d_R_rot);
        FERMINET_CUDA_LAUNCH_CHECK();
        wf.eval_log_psi_batch(ctx, B, d_R_rot, slot.d_sign, slot.d_log_abs);
        eval_cache->commit_slot(slot.index);
        sg_j = slot.d_sign;
        lg_j = slot.d_log_abs;
      }
    } else {
      transform_positions_3d_kernel<T><<<rot_blocks, 256, 0, ctx.stream()>>>(
          B, ne, d_R, d_unique_mats_.data() + j * 9, origin[0], origin[1], origin[2], d_R_rot);
      FERMINET_CUDA_LAUNCH_CHECK();
      wf.eval_log_psi_batch(ctx, B, d_R_rot, d_sg, d_lg);
      sg_j = d_sg;
      lg_j = d_lg;
    }
    store_ratio_row_kernel<T><<<b_blocks, 256, 0, ctx.stream()>>>(
        B, log_clip, s0, l0, sg_j, lg_j, d_ratios + j * B);
    FERMINET_CUDA_LAUNCH_CHECK();
  }

  double* d_sums = ctx.arena().alloc<double>(2 * n_ops);
  FERMINET_CUDA_CHECK(cudaMemsetAsync(d_sums, 0, 2 * n_ops * sizeof(double), ctx.stream()));
  reduce_symmetry_obs_kernel<<<b_blocks, 256, 0, ctx.stream()>>>(
      B, n_ops, d_ratios, d_op_offsets_.data(), d_op_mat_indices_.data(), d_sums);
  FERMINET_CUDA_LAUNCH_CHECK();

  core::Tensor<double> mean_kk2({n_ops, 2}, true);
  FERMINET_CUDA_CHECK(cudaMemcpyAsync(mean_kk2.data(), d_sums, 2 * n_ops * sizeof(double),
                                      cudaMemcpyDeviceToHost, ctx.stream()));
  ctx.synchronize();

  const double inv_b = 1.0 / static_cast<double>(B);
  for (std::size_t i = 0; i < 2 * n_ops; ++i) mean_kk2.data()[i] *= inv_b;
  return cpu_obs_.summarize(mean_kk2.matrix_view(), err_tol, var_tol);
}

template <typename T>
net::SymmetryStatsReport GpuSymmetryObservable<T>::merge_shard_reports(
    const std::vector<net::SymmetryStatsReport>& shard_reports,
    const std::vector<std::size_t>& shard_counts,
    double err_tol,
    double var_tol) {
  if (shard_reports.size() != shard_counts.size()) {
    throw std::invalid_argument(
        "GpuSymmetryObservable::merge_shard_reports: shard_reports and shard_counts size mismatch");
  }

  std::size_t total_n = 0;
  std::size_t first_active = shard_reports.size();
  for (std::size_t g = 0; g < shard_counts.size(); ++g) {
    if (shard_counts[g] == 0) continue;
    if (first_active == shard_reports.size()) first_active = g;
    total_n += shard_counts[g];
  }
  if (total_n == 0 || first_active == shard_reports.size()) {
    return net::SymmetryStatsReport{};
  }

  const std::size_t n_ops = shard_reports[first_active].ops.size();
  if (n_ops == 0) {
    return net::SymmetryStatsReport{};
  }
  for (std::size_t g = 0; g < shard_counts.size(); ++g) {
    if (shard_counts[g] == 0) continue;
    if (shard_reports[g].ops.size() != n_ops) {
      throw std::invalid_argument(
          "GpuSymmetryObservable::merge_shard_reports: mismatched operator count across shards");
    }
  }

  const double inv_total = 1.0 / static_cast<double>(total_n);
  net::SymmetryStatsReport merged;
  merged.ops.reserve(n_ops);
  for (std::size_t i = 0; i < n_ops; ++i) {
    const auto& tmpl = shard_reports[first_active].ops[i];
    double mean_sum = 0.0;
    for (std::size_t g = 0; g < shard_counts.size(); ++g) {
      if (shard_counts[g] == 0) continue;
      mean_sum += static_cast<double>(shard_counts[g]) * shard_reports[g].ops[i].mean;
    }
    const double mean = mean_sum * inv_total;

    double m2_sum = 0.0;
    for (std::size_t g = 0; g < shard_counts.size(); ++g) {
      if (shard_counts[g] == 0) continue;
      const double ng = static_cast<double>(shard_counts[g]);
      const double dm = shard_reports[g].ops[i].mean - mean;
      const double vg = std::max(0.0, shard_reports[g].ops[i].var);
      m2_sum += ng * vg + ng * dm * dm;
    }
    const double var = std::max(0.0, m2_sum * inv_total);
    const double err = std::abs(mean - tmpl.target);
    merged.ops.push_back(net::SymmetryOpSummary{tmpl.name, mean, tmpl.target, err, var});
    merged.max_err = std::max(merged.max_err, err);
    merged.max_var = std::max(merged.max_var, var);
  }
  merged.passed = (merged.max_err < err_tol) && (merged.max_var < var_tol);
  return merged;
}

// =============================================================================
// 4. `GpuS2Evaluator<T>`
// =============================================================================

template <typename T>
GpuS2Evaluator<T>::GpuS2Evaluator(const SystemSpec& sys,
                                  double log_ratio_clip,
                                  std::size_t max_swap_batch)
    : n_up_(static_cast<std::size_t>(sys.nspins[0])),
      n_dn_(static_cast<std::size_t>(sys.nspins[1])),
      ne_(n_up_ + n_dn_),
      log_ratio_clip_(log_ratio_clip),
      max_swap_batch_(std::max<std::size_t>(1, max_swap_batch)) {
  if (ne_ == 0) {
    c0_ = 0.0;
  } else if (ne_ == 1) {
    c0_ = 0.75;
  } else {
    const double na = static_cast<double>(std::max(n_up_, n_dn_));
    const double nb = static_cast<double>(std::min(n_up_, n_dn_));
    const double ms = 0.5 * (na - nb);
    c0_ = ms * (ms + 1.0) + nb;
  }
}

template <typename T>
double GpuS2Evaluator<T>::eval_batch(CudaContext& ctx,
                                     const GpuWavefunction<T>& wf,
                                     std::size_t B,
                                     const T* d_R,
                                     const T* d_base_sign,
                                     const T* d_base_log_abs,
                                     T* d_s2_out,
                                     double spin_energy_weight,
                                     T* d_add_to_energy) const {
  ctx.bind_device();
  if (B == 0) return 0.0;
  const std::size_t D = 3 * ne_;
  const std::size_t total_pairs = n_up_ * n_dn_;

  DeviceArenaScope scope(ctx.arena());
  double* d_acc = ctx.arena().alloc<double>(B);
  const unsigned int b_blocks = static_cast<unsigned int>((B + 255) / 256);
  fill_constant_kernel<double><<<b_blocks, 256, 0, ctx.stream()>>>(B, c0_, d_acc);
  FERMINET_CUDA_LAUNCH_CHECK();

  if (total_pairs > 0) {
    const T* s0 = d_base_sign;
    const T* l0 = d_base_log_abs;
    if (s0 == nullptr || l0 == nullptr) {
      T* s0_tmp = ctx.arena().alloc<T>(B);
      T* l0_tmp = ctx.arena().alloc<T>(B);
      wf.eval_log_psi_batch(ctx, B, d_R, s0_tmp, l0_tmp);
      s0 = s0_tmp;
      l0 = l0_tmp;
    }

    const std::size_t pairs_per_chunk =
        std::max<std::size_t>(1, std::min(total_pairs, max_swap_batch_ / std::max<std::size_t>(1, B)));
    T* d_R_swap = ctx.arena().alloc<T>(pairs_per_chunk * B * D);
    T* d_s_swap = ctx.arena().alloc<T>(pairs_per_chunk * B);
    T* d_l_swap = ctx.arena().alloc<T>(pairs_per_chunk * B);

    for (std::size_t p0 = 0; p0 < total_pairs; p0 += pairs_per_chunk) {
      const std::size_t np = std::min(pairs_per_chunk, total_pairs - p0);
      const std::size_t swap_batch = np * B;
      const unsigned int cp_blocks = static_cast<unsigned int>((swap_batch * D + 255) / 256);
      build_swapped_pairs_kernel<T><<<cp_blocks, 256, 0, ctx.stream()>>>(
          B, ne_, n_up_, n_dn_, p0, np, d_R, d_R_swap);
      FERMINET_CUDA_LAUNCH_CHECK();
      wf.eval_log_psi_batch(ctx, swap_batch, d_R_swap, d_s_swap, d_l_swap);
      accum_s2_pairs_kernel<T><<<b_blocks, 256, 0, ctx.stream()>>>(
          B, np, log_ratio_clip_, s0, l0, d_s_swap, d_l_swap, d_acc);
      FERMINET_CUDA_LAUNCH_CHECK();
    }
  }

  double* d_sum = ctx.arena().alloc<double>(1);
  FERMINET_CUDA_CHECK(cudaMemsetAsync(d_sum, 0, sizeof(double), ctx.stream()));
  finalize_and_sum_f64_kernel<T><<<b_blocks, 256, 0, ctx.stream()>>>(
      B, d_acc, (d_add_to_energy != nullptr) ? spin_energy_weight : 0.0, d_s2_out, d_add_to_energy,
      d_sum);
  FERMINET_CUDA_LAUNCH_CHECK();

  double h_sum = 0.0;
  FERMINET_CUDA_CHECK(
      cudaMemcpyAsync(&h_sum, d_sum, sizeof(double), cudaMemcpyDeviceToHost, ctx.stream()));
  ctx.synchronize();
  return h_sum / static_cast<double>(B);
}

// =============================================================================
// Explicit Template Instantiations (`float` & `double`)
// =============================================================================

template class GpuSymmetryProjectedWavefunction<float>;
template class GpuSymmetryProjectedWavefunction<double>;
template class GpuSymmetryEvalCache<float>;
template class GpuSymmetryEvalCache<double>;
template class GpuSymmetryPenalty<float>;
template class GpuSymmetryPenalty<double>;
template class GpuSymmetryObservable<float>;
template class GpuSymmetryObservable<double>;
template class GpuS2Evaluator<float>;
template class GpuS2Evaluator<double>;

}  // namespace ferminet::cuda
