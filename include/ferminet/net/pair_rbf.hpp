#pragma once

#include <cmath>
#include <cstddef>
#include <type_traits>

#ifdef __CUDACC__
#define NF_RBF_HD __host__ __device__ __forceinline__
#else
#define NF_RBF_HD inline
#endif

namespace ferminet::net {

constexpr std::size_t kNfNumRbfShells = 12;
constexpr std::size_t kNfNumRbfInvPow = 3;
constexpr std::size_t kNfNumRbfPerSpin = 1 + kNfNumRbfShells + kNfNumRbfInvPow;  // 16
constexpr std::size_t kNfPairFeatDim = 2 * kNfNumRbfPerSpin;                     // 32

template <typename T>
NF_RBF_HD T rbf_rsqrt_hd(T x) noexcept {
#ifdef __CUDA_ARCH__
  if constexpr (std::is_same_v<T, float>) return rsqrtf(x);
  else return rsqrt(x);
#else
  return T(1) / std::sqrt(x);
#endif
}

template <typename T>
NF_RBF_HD T rbf_exp_hd(T x) noexcept {
#ifdef __CUDA_ARCH__
  if constexpr (std::is_same_v<T, float>) return expf(x);
  else return exp(x);
#else
  return std::exp(x);
#endif
}

template <typename T, bool CoreRbf>
NF_RBF_HD constexpr T rbf_core_c_sq() noexcept {
  if constexpr (!CoreRbf) {
    return static_cast<T>(0.30 * 0.30);
  } else {
    return static_cast<T>(0.12 * 0.12);
  }
}

template <typename T, bool CoreRbf>
NF_RBF_HD void rbf_shell_params_hd(int m, T& mu, T& inv_sig2) noexcept {
  if constexpr (!CoreRbf) {
    switch (m) {
      case 0:  { constexpr T s = T(0.25); mu = T(0.30); inv_sig2 = T(1) / (s * s); break; }
      case 1:  { constexpr T s = T(0.28); mu = T(0.50); inv_sig2 = T(1) / (s * s); break; }
      case 2:  { constexpr T s = T(0.32); mu = T(0.75); inv_sig2 = T(1) / (s * s); break; }
      case 3:  { constexpr T s = T(0.38); mu = T(1.05); inv_sig2 = T(1) / (s * s); break; }
      case 4:  { constexpr T s = T(0.45); mu = T(1.40); inv_sig2 = T(1) / (s * s); break; }
      case 5:  { constexpr T s = T(0.52); mu = T(1.80); inv_sig2 = T(1) / (s * s); break; }
      case 6:  { constexpr T s = T(0.62); mu = T(2.30); inv_sig2 = T(1) / (s * s); break; }
      case 7:  { constexpr T s = T(0.72); mu = T(2.90); inv_sig2 = T(1) / (s * s); break; }
      case 8:  { constexpr T s = T(0.85); mu = T(3.60); inv_sig2 = T(1) / (s * s); break; }
      case 9:  { constexpr T s = T(1.00); mu = T(4.40); inv_sig2 = T(1) / (s * s); break; }
      case 10: { constexpr T s = T(1.15); mu = T(5.40); inv_sig2 = T(1) / (s * s); break; }
      default: { constexpr T s = T(1.35); mu = T(6.60); inv_sig2 = T(1) / (s * s); break; }
    }
  } else {
    // Core-resolved log-spaced shells resolving 1s^2 core (r ~ 0.10-0.30 bohr) through valence (6.4 bohr)
    switch (m) {
      case 0:  { constexpr T s = T(0.09); mu = T(0.12); inv_sig2 = T(1) / (s * s); break; }
      case 1:  { constexpr T s = T(0.13); mu = T(0.22); inv_sig2 = T(1) / (s * s); break; }
      case 2:  { constexpr T s = T(0.18); mu = T(0.36); inv_sig2 = T(1) / (s * s); break; }
      case 3:  { constexpr T s = T(0.24); mu = T(0.55); inv_sig2 = T(1) / (s * s); break; }
      case 4:  { constexpr T s = T(0.32); mu = T(0.80); inv_sig2 = T(1) / (s * s); break; }
      case 5:  { constexpr T s = T(0.42); mu = T(1.15); inv_sig2 = T(1) / (s * s); break; }
      case 6:  { constexpr T s = T(0.54); mu = T(1.60); inv_sig2 = T(1) / (s * s); break; }
      case 7:  { constexpr T s = T(0.68); mu = T(2.20); inv_sig2 = T(1) / (s * s); break; }
      case 8:  { constexpr T s = T(0.84); mu = T(2.95); inv_sig2 = T(1) / (s * s); break; }
      case 9:  { constexpr T s = T(1.02); mu = T(3.85); inv_sig2 = T(1) / (s * s); break; }
      case 10: { constexpr T s = T(1.25); mu = T(5.00); inv_sig2 = T(1) / (s * s); break; }
      default: { constexpr T s = T(1.50); mu = T(6.40); inv_sig2 = T(1) / (s * s); break; }
    }
  }
}

template <typename T, bool CoreRbf>
NF_RBF_HD constexpr T rbf_inv_pow_a(int m) noexcept {
  if constexpr (!CoreRbf) {
    return (m == 0) ? T(0.30) : ((m == 1) ? T(0.50) : T(1.00));
  } else {
    return (m == 0) ? T(0.15) : ((m == 1) ? T(0.30) : T(0.80));
  }
}

template <typename T, bool CoreRbf>
NF_RBF_HD void eval_rbf_single_hd(int k, T u, T& val, T* d1_out, T* d2_out) noexcept {
  if (k == 0) {
    val = T(1);
    if (d1_out) *d1_out = T(0);
    if (d2_out) *d2_out = T(0);
    return;
  }
  if (k <= static_cast<int>(kNfNumRbfShells)) {
    constexpr T kC2 = rbf_core_c_sq<T, CoreRbf>();
    const T u_c2 = u + kC2;
    const T inv_s = rbf_rsqrt_hd(u_c2);
    const T s = u_c2 * inv_s;
    T mu = T(0), inv_sig2 = T(0);
    rbf_shell_params_hd<T, CoreRbf>(k - 1, mu, inv_sig2);
    const T ds = s - mu;
    const T g = rbf_exp_hd(static_cast<T>(-0.5) * inv_sig2 * ds * ds);
    val = g;
    if (d1_out || d2_out) {
      const T s_prime = static_cast<T>(0.5) * inv_s;
      const T f_s = -inv_sig2 * ds * g;
      if (d1_out) *d1_out = f_s * s_prime;
      if (d2_out) {
        const T s_dprime = static_cast<T>(-0.25) * (inv_s * inv_s * inv_s);
        const T f_ss = inv_sig2 * (inv_sig2 * ds * ds - T(1)) * g;
        *d2_out = f_ss * (s_prime * s_prime) + f_s * s_dprime;
      }
    }
    return;
  }
  const int m = k - 13;
  const T a = rbf_inv_pow_a<T, CoreRbf>(m);
  const T q = u + a * a;
  if (m == 1) {
    const T w = T(1) / q;
    val = w;
    if (d1_out) *d1_out = -w * w;
    if (d2_out) *d2_out = T(2) * w * w * w;
  } else {
    const T ip = rbf_rsqrt_hd(q);
    const T w = ip * ip;
    val = ip;
    if (d1_out) *d1_out = static_cast<T>(-0.5) * ip * w;
    if (d2_out) *d2_out = static_cast<T>(0.75) * ip * (w * w);
  }
}

}  // namespace ferminet::net

#undef NF_RBF_HD
