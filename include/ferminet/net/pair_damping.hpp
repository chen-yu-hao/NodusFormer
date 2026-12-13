#pragma once

#include <cmath>

#ifdef __CUDACC__
#define NF_PAIR_HD __host__ __device__
#else
#define NF_PAIR_HD
#endif

namespace ferminet::net {

// Radial factor and its derivatives with respect to u = |ri-rj|^2.
// The optional FiR P4 window is C2 at the cutoff and has zero cusp.
template <typename T>
struct PairDamping {
  T alpha, cutoff;
  PairDamping(double r0, double radius)
      : alpha(static_cast<T>(1.0 / (r0 * r0))), cutoff(static_cast<T>(radius)) {}

  struct Jet { T value, first, second; };
  NF_PAIR_HD Jet eval(T scale, T u) const {
    const T q = T(1) / (T(1) + alpha * u);
    const T g = scale * q, d = -scale * alpha * q * q;
    const T dd = T(2) * scale * alpha * alpha * q * q * q;
    if (cutoff == T(0)) return {g, d, dd};
    if (u >= cutoff * cutoff) return {T(0), T(0), T(0)};
    const T x = std::sqrt(u) / cutoff;
    const T t = T(1) - x, ic2 = T(1) / (cutoff * cutoff);
    const T p = t * t * t * (T(1) + x * (T(3) + x * (T(6) + T(10) * x)));
    const T dp = -T(30) * ic2 * x * x * t * t;
    const T ddp = -T(30) * ic2 * ic2 * t * (T(1) - T(2) * x);
    return {g * p, d * p + g * dp, dd * p + T(2) * d * dp + g * ddp};
  }

  NF_PAIR_HD T value(T scale, T u) const {
    if (cutoff == T(0)) return scale / (T(1) + alpha * u);
    return eval(scale, u).value;
  }
};

}  // namespace ferminet::net

#undef NF_PAIR_HD
