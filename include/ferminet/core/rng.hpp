#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>

/// Centralized `__extension__` compatibility helper for CUDA (`__CUDACC__`) vs GCC/Clang hosts.
#if defined(__CUDACC__)
#ifndef FERMINET_EXTENSION
#define FERMINET_EXTENSION
#endif
#if !defined(__extension__)
#define __extension__
#endif
#else
#ifndef FERMINET_EXTENSION
#define FERMINET_EXTENSION __extension__
#endif
#endif

namespace ferminet::core {

/// Fast, statistically strong 64-bit SplitMix64 seed mixer (Steele et al. 2014).
class SplitMix64 {
 public:
  explicit constexpr SplitMix64(std::uint64_t seed) noexcept : state_(seed) {}

  constexpr std::uint64_t next() noexcept {
    std::uint64_t z = (state_ += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
  }

  /// Hash `(base_seed, step, walker_id, substream)` into an independent 64-bit seed.
  static constexpr std::uint64_t hash_combine(std::uint64_t seed,
                                              std::uint64_t a,
                                              std::uint64_t b = 0,
                                              std::uint64_t c = 0) noexcept {
    SplitMix64 sm(seed ^ (a * 0xD1B54A32D192ED03ULL));
    std::uint64_t h = sm.next();
    SplitMix64 sm2(h ^ (b * 0x94D049BB133111EBULL));
    h = sm2.next();
    SplitMix64 sm3(h ^ (c * 0xBF58476D1CE4E5B9ULL));
    return sm3.next();
  }

 private:
  std::uint64_t state_;
};

/// Deterministic, thread-safe per-walker 128-bit PCG64 (PCG-XSL-RR-128/64, O'Neill 2014).
/// Period 2^128 with 2^127 independent streams; bit-identical regardless of OpenMP thread count.
class PCG64 {
 public:
  FERMINET_EXTENSION using u128 = unsigned __int128;

  static constexpr u128 kMultiplier =
      (static_cast<u128>(2549297995355413924ULL) << 64) | 4865540595714422341ULL;

  explicit PCG64(std::uint64_t seed = 0x853C49E6748FEA9BULL,
                 std::uint64_t stream = 0xDA3E39CB94B95BDBULL) noexcept {
    seed_rng(seed, stream);
  }

  /// Construct a deterministic, statistically independent RNG for `(base_seed, step, walker_id)`.
  static PCG64 for_walker(std::uint64_t base_seed,
                          std::uint64_t step,
                          std::uint64_t walker_id,
                          std::uint64_t substream = 0) noexcept {
    SplitMix64 sm1(SplitMix64::hash_combine(base_seed, step, walker_id, substream));
    const std::uint64_t s_lo = sm1.next();
    const std::uint64_t s_hi = sm1.next();
    const std::uint64_t inc_lo = sm1.next();
    const std::uint64_t inc_hi = sm1.next();
    PCG64 rng;
    rng.seed_128((static_cast<u128>(s_hi) << 64) | s_lo,
                 (static_cast<u128>(inc_hi) << 64) | inc_lo);
    return rng;
  }

  void seed_rng(std::uint64_t seed, std::uint64_t stream = 1ULL) noexcept {
    SplitMix64 sm(seed);
    const std::uint64_t state_hi = sm.next();
    const std::uint64_t state_lo = sm.next();
    const u128 init_state = (static_cast<u128>(state_hi) << 64) | state_lo;
    SplitMix64 sm_inc(stream);
    const std::uint64_t seq_hi = sm_inc.next();
    const std::uint64_t seq_lo = sm_inc.next();
    const u128 init_seq = (static_cast<u128>(seq_hi) << 64) | seq_lo;
    seed_128(init_state, init_seq);
  }

  void seed_128(u128 init_state, u128 init_seq) noexcept {
    state_ = 0U;
    inc_ = (init_seq << 1U) | 1U;
    has_spare_normal_ = false;
    spare_normal_ = 0.0;
    step_state();
    state_ += init_state;
    step_state();
  }

  /// Fork an independent child RNG stream deterministically from this generator.
  PCG64 split(std::uint64_t tag = 0) noexcept {
    const std::uint64_t a = next_u64() ^ tag;
    const std::uint64_t b = next_u64();
    return PCG64(a, b);
  }

  /// Uniform 64-bit unsigned integer in `[0, 2^64 - 1]`.
  std::uint64_t next_u64() noexcept {
    step_state();
    const std::uint64_t xorshifted =
        static_cast<std::uint64_t>(state_ >> 64U) ^ static_cast<std::uint64_t>(state_);
    const unsigned int rot = static_cast<unsigned int>(state_ >> 122U);
    return (xorshifted >> rot) | (xorshifted << ((-rot) & 63U));
  }

  /// Uniform IEEE-754 double in `[0, 1)` with full 53-bit mantissa precision.
  double uniform_01() noexcept {
    return static_cast<double>(next_u64() >> 11U) * 0x1.0p-53;
  }

  /// Strictly positive uniform double in `(0, 1]` (safe for `std::log`).
  double uniform_open_closed() noexcept {
    return (static_cast<double>(next_u64() >> 11U) + 1.0) * 0x1.0p-53;
  }

  /// Uniform double in `[low, high)`.
  double uniform(double low, double high) noexcept {
    return low + (high - low) * uniform_01();
  }

  /// Uniform integer in `[0, bound)` without modulo bias (Lemire's method).
  std::uint64_t bounded_u64(std::uint64_t bound) noexcept {
    if (bound <= 1) return 0;
    const std::uint64_t threshold = (-bound) % bound;
    while (true) {
      const std::uint64_t r = next_u64();
      const u128 m = static_cast<u128>(r) * static_cast<u128>(bound);
      const std::uint64_t l = static_cast<std::uint64_t>(m);
      if (l >= threshold) {
        return static_cast<std::uint64_t>(m >> 64U);
      }
    }
  }

  /// Standard normal `N(0, 1)` via Marsaglia polar method (caches second variate, zero trig!).
  double normal() noexcept {
    if (has_spare_normal_) {
      has_spare_normal_ = false;
      return spare_normal_;
    }
    double u = 0.0;
    double v = 0.0;
    double s = 0.0;
    do {
      u = 2.0 * uniform_01() - 1.0;
      v = 2.0 * uniform_01() - 1.0;
      s = u * u + v * v;
    } while (s >= 1.0 || s == 0.0);
    const double mul = std::sqrt(-2.0 * std::log(s) / s);
    spare_normal_ = v * mul;
    has_spare_normal_ = true;
    return u * mul;
  }

  void fill_uniform(double* out, std::size_t n) noexcept {
    for (std::size_t i = 0; i < n; ++i) {
      out[i] = uniform_01();
    }
  }

  void fill_normal(double* out, std::size_t n, double mean = 0.0, double stddev = 1.0) noexcept {
    for (std::size_t i = 0; i < n; ++i) {
      out[i] = mean + stddev * normal();
    }
  }

  /// Generate a random 3x3 proper orthogonal rotation matrix `SO(3)` (Haar measure, Arvo 1992)
  /// used for unbiased spherical quadrature rotation in nonlocal ECP evaluation!
  void random_so3(double R[9]) noexcept {
    constexpr double kTwoPi = 6.283185307179586476925286766559;
    const double theta = kTwoPi * uniform_01();
    const double phi = kTwoPi * uniform_01();
    const double z = uniform_01();

    const double r = std::sqrt(z);
    const double ux = std::cos(phi) * r;
    const double uy = std::sin(phi) * r;
    const double uz = std::sqrt(1.0 - z);

    const double st = std::sin(theta);
    const double ct = std::cos(theta);
    // s = R_z(theta)^T * u, with det(R_z) = +1 and det(2 u u^T - I_3) = (-1)^3 * (-1) = +1:
    const double sx = ux * ct - uy * st;
    const double sy = ux * st + uy * ct;

    R[0] = 2.0 * ux * sx - ct;
    R[1] = 2.0 * ux * sy - st;
    R[2] = 2.0 * ux * uz;

    R[3] = 2.0 * uy * sx + st;
    R[4] = 2.0 * uy * sy - ct;
    R[5] = 2.0 * uy * uz;

    R[6] = 2.0 * uz * sx;
    R[7] = 2.0 * uz * sy;
    R[8] = 2.0 * uz * uz - 1.0;
  }

 private:
  void step_state() noexcept {
    state_ = state_ * kMultiplier + inc_;
  }

  u128 state_ = 0;
  u128 inc_ = 1;
  double spare_normal_ = 0.0;
  bool has_spare_normal_ = false;
};

}  // namespace ferminet::core
