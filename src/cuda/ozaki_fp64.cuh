#pragma once

#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace ferminet::cuda::ozaki {

// =============================================================================
// 1. 16-Modulus Ozaki-II CRT Constants (PTX INT8 Tensor-Core GEMM Engine)
//    Zero runtime `__constant__` upload / zero DCL race (`__device__ constexpr`).
// =============================================================================

inline constexpr int kOzNumMod = 16;
inline constexpr int kOzScaleBits = 57;
inline constexpr int kOzZeroExp = -32768;
inline constexpr int kOzNanExp = -32767;

__device__ static constexpr std::int32_t kOzMod[kOzNumMod] = {256, 251, 243, 241, 239, 233, 229, 227,
                                                              223, 211, 199, 197, 193, 191, 181, 179};
__device__ static constexpr std::uint32_t kOzMu[kOzNumMod] = {
    16777216u, 17111423u, 17674762u, 17821441u, 17970574u, 18433336u, 18755315u, 18920560u,
    19259943u, 20355295u, 21582750u, 21801864u, 22253716u, 22486739u, 23729101u, 23994230u};
__device__ static constexpr std::int32_t kOzPow30[kOzNumMod] = {0,   219, 154, 64, 147, 2,   212, 44,
                                                                169, 171, 111, 22, 27,  180, 49,  121};
__device__ static constexpr std::int32_t kOzCrtQ[kOzNumMod] = {63, 237, 236, 79, 81,  168, 50, 18,
                                                               59, 74,  31,  27, 172, 154, 90, 9};
__device__ static constexpr std::uint64_t kOzInvQ64[kOzNumMod] = {
    72057594037927936ULL, 73493004277727297ULL, 75912527052302682ULL,  76542506529915152ULL,
    77183029597111095ULL, 79170575423646144ULL, 80553467570784068ULL,  81263189752024456ULL,
    82720825442643729ULL, 87425327363552377ULL, 92697206400550511ULL,  93638294790403815ULL,
    95578984837873324ULL, 96579811904238490ULL, 101915713114417412ULL, 103054436165975149ULL};
__device__ static constexpr double kOzMHi = 2.39983325690919504e+37;
__device__ static constexpr double kOzMLo = -1.77381388364562275e+21;

__device__ __forceinline__ std::int32_t oz_fast_mod_u32(std::uint32_t x, std::int32_t m, std::uint32_t mu) noexcept {
  const std::uint32_t q = __umulhi(x, mu);
  std::int32_t r = static_cast<std::int32_t>(x - q * static_cast<std::uint32_t>(m));
  if (r >= m)
    r -= m;
  return r;
}

__device__ __forceinline__ std::int8_t oz_i64_to_centered_mod(std::int64_t val, int s) noexcept {
  if (s == 0)
    return static_cast<std::int8_t>(val & 0xFF);
  const std::int32_t m = kOzMod[s];
  const std::uint32_t mu = kOzMu[s];
  const std::int32_t p30 = kOzPow30[s];
  const bool neg = (val < 0);
  const std::uint64_t uv = neg ? static_cast<std::uint64_t>(-val) : static_cast<std::uint64_t>(val);
  const std::uint32_t lo = static_cast<std::uint32_t>(uv & ((1ULL << 30) - 1ULL));
  const std::uint32_t hi = static_cast<std::uint32_t>(uv >> 30);
  const std::int32_t r_lo = oz_fast_mod_u32(lo, m, mu);
  const std::int32_t r_hi = oz_fast_mod_u32(hi, m, mu);
  std::int32_t r = oz_fast_mod_u32(
      static_cast<std::uint32_t>(r_hi) * static_cast<std::uint32_t>(p30) + static_cast<std::uint32_t>(r_lo), m, mu);
  if (neg && r != 0)
    r = m - r;
  if (r >= (m >> 1))
    r -= m;
  return static_cast<std::int8_t>(r);
}

__device__ __forceinline__ int oz_max_exp_f64_checked(double mx, bool any_bad) noexcept {
  if (any_bad || !isfinite(mx))
    return kOzNanExp;
  if (!(mx > 0.0))
    return kOzZeroExp;
  const std::uint64_t bits = static_cast<std::uint64_t>(__double_as_longlong(mx));
  int e = static_cast<int>((bits >> 52) & 0x7FFu) - 1022;
  if (e < -940)
    e = -940;
  if (e > 940)
    e = 940;
  return e;
}

__device__ __forceinline__ double oz_u64_to_f64(std::uint64_t u,
                                                int ea,
                                                int eb,
                                                int scale_bits = kOzScaleBits) noexcept {
  if (ea == kOzNanExp || eb == kOzNanExp)
    return NAN;
  if (ea == kOzZeroExp || eb == kOzZeroExp)
    return 0.0;
  const std::int64_t f = static_cast<std::int64_t>(u);
  const std::int64_t f_hi_i = (f >> 20) << 20;
  const double fhi = static_cast<double>(f_hi_i);
  const double flo = static_cast<double>(f - f_hi_i);
  const double sv = fma(fhi, kOzMHi, fma(flo, kOzMHi, fhi * kOzMLo));
  return ldexp(sv, ea + eb - 2 * scale_bits - 64);
}

// =============================================================================
// 2. 15-Modulus Ozaki-II CRT Constants (cuBLAS INT8 GEMM Engine in `opt*.cu`)
//    All constants are `__device__ constexpr` — zero `__constant__` DCL race
//    and supports arbitrary GPU device IDs (`dev >= 32` works unconditionally).
// =============================================================================

inline constexpr int kOzakiS = 15;
inline constexpr int kOzakiBits = 57;
inline constexpr int kTcNonFiniteExp = 0x40000000;

__device__ static constexpr int kOzakiMods[kOzakiS] = {256, 255, 253, 251, 247, 241, 239, 233,
                                                       229, 227, 223, 217, 211, 199, 197};
__device__ static constexpr int kOzakiCrtQinv[kOzakiS] = {225, 137, 191, 181, 120, 1,   140, 80,
                                                          65,  63,  95,  80,  48,  128, 91};
__device__ static constexpr std::uint64_t kOzakiInvHi64[kOzakiS] = {
    72057594037927936ULL, 72340172838076673ULL, 72912031911895460ULL, 73493004277727297ULL, 74683174387488063ULL,
    76542506529915151ULL, 77183029597111094ULL, 79170575423646144ULL, 80553467570784068ULL, 81263189752024456ULL,
    82720825442643729ULL, 85008037206034800ULL, 87425327363552377ULL, 92697206400550510ULL, 93638294790403815ULL};
__device__ static constexpr std::uint32_t kOzakiInvLo32[kOzakiS] = {
    0u,         16843009u,   4006372655u, 1180688220u, 956369235u,  4009824239u, 2695586169u, 1179733506u,
    825233890u, 1967738320u, 943737208u,  316679616u,  1404515371u, 2719426529u, 1329913731u};
__device__ static constexpr double kOzakiMHi = 0x1.b88e245754182p+117;
__device__ static constexpr double kOzakiMLo = -0x1.df666905d3cbcp+63;

template <int M_VAL>
__device__ __forceinline__ std::int8_t oz_mod_center_64(std::int64_t q) noexcept {
  if constexpr (M_VAL == 256) {
    return static_cast<std::int8_t>(q & 255);
  } else {
    const std::int32_t q_lo = static_cast<std::int32_t>(q & ((1LL << 30) - 1));
    const std::int32_t q_hi = static_cast<std::int32_t>(q >> 30);
    constexpr std::int32_t P30 = static_cast<std::int32_t>((1LL << 30) % M_VAL);
    std::int32_t r = ((q_hi % M_VAL) * P30 + (q_lo % M_VAL)) % M_VAL;
    constexpr std::int32_t HALF = M_VAL >> 1;
    if (r > HALF)
      r -= M_VAL;
    else if (r < -HALF)
      r += M_VAL;
    return static_cast<std::int8_t>(r);
  }
}

__device__ __forceinline__ void oz_write_15_slices(std::int64_t q,
                                                   std::size_t off,
                                                   std::size_t slice_stride,
                                                   std::int8_t* X_q) noexcept {
  X_q[0 * slice_stride + off] = oz_mod_center_64<256>(q);
  X_q[1 * slice_stride + off] = oz_mod_center_64<255>(q);
  X_q[2 * slice_stride + off] = oz_mod_center_64<253>(q);
  X_q[3 * slice_stride + off] = oz_mod_center_64<251>(q);
  X_q[4 * slice_stride + off] = oz_mod_center_64<247>(q);
  X_q[5 * slice_stride + off] = oz_mod_center_64<241>(q);
  X_q[6 * slice_stride + off] = oz_mod_center_64<239>(q);
  X_q[7 * slice_stride + off] = oz_mod_center_64<233>(q);
  X_q[8 * slice_stride + off] = oz_mod_center_64<229>(q);
  X_q[9 * slice_stride + off] = oz_mod_center_64<227>(q);
  X_q[10 * slice_stride + off] = oz_mod_center_64<223>(q);
  X_q[11 * slice_stride + off] = oz_mod_center_64<217>(q);
  X_q[12 * slice_stride + off] = oz_mod_center_64<211>(q);
  X_q[13 * slice_stride + off] = oz_mod_center_64<199>(q);
  X_q[14 * slice_stride + off] = oz_mod_center_64<197>(q);
}

template <int S_IDX, int M_VAL>
__device__ __forceinline__ void oz_crt_acc_term(std::int32_t c_s,
                                                std::uint64_t& acc_hi,
                                                std::uint32_t& acc_lo) noexcept {
  std::uint32_t u;
  if constexpr (M_VAL == 256) {
    u = (static_cast<std::uint32_t>(c_s) * static_cast<std::uint32_t>(kOzakiCrtQinv[S_IDX])) & 255u;
  } else {
    std::int32_t r = c_s % M_VAL;
    if (r < 0)
      r += M_VAL;
    u = static_cast<std::uint32_t>((r * kOzakiCrtQinv[S_IDX]) % M_VAL);
  }
  const std::uint64_t p_lo = static_cast<std::uint64_t>(u) * static_cast<std::uint64_t>(kOzakiInvLo32[S_IDX]);
  const std::uint32_t new_lo = acc_lo + static_cast<std::uint32_t>(p_lo);
  const std::uint64_t carry = static_cast<std::uint64_t>(new_lo < acc_lo) + (p_lo >> 32);
  acc_lo = new_lo;
  acc_hi += static_cast<std::uint64_t>(u) * kOzakiInvHi64[S_IDX] + carry;
}

__device__ __forceinline__ void oz_two_sum(double a, double b, double& s, double& e) noexcept {
  s = a + b;
  const double bb = s - a;
  e = (a - (s - bb)) + (b - bb);
}

__device__ __forceinline__ double oz_crt_reconstruct_15_f64(const std::int32_t* __restrict__ C_q,
                                                            std::size_t slice_stride,
                                                            std::size_t pos,
                                                            int exp_sum) noexcept {
  std::uint64_t acc_hi = 0;
  std::uint32_t acc_lo = 0;
  oz_crt_acc_term<0, 256>(C_q[0 * slice_stride + pos], acc_hi, acc_lo);
  oz_crt_acc_term<1, 255>(C_q[1 * slice_stride + pos], acc_hi, acc_lo);
  oz_crt_acc_term<2, 253>(C_q[2 * slice_stride + pos], acc_hi, acc_lo);
  oz_crt_acc_term<3, 251>(C_q[3 * slice_stride + pos], acc_hi, acc_lo);
  oz_crt_acc_term<4, 247>(C_q[4 * slice_stride + pos], acc_hi, acc_lo);
  oz_crt_acc_term<5, 241>(C_q[5 * slice_stride + pos], acc_hi, acc_lo);
  oz_crt_acc_term<6, 239>(C_q[6 * slice_stride + pos], acc_hi, acc_lo);
  oz_crt_acc_term<7, 233>(C_q[7 * slice_stride + pos], acc_hi, acc_lo);
  oz_crt_acc_term<8, 229>(C_q[8 * slice_stride + pos], acc_hi, acc_lo);
  oz_crt_acc_term<9, 227>(C_q[9 * slice_stride + pos], acc_hi, acc_lo);
  oz_crt_acc_term<10, 223>(C_q[10 * slice_stride + pos], acc_hi, acc_lo);
  oz_crt_acc_term<11, 217>(C_q[11 * slice_stride + pos], acc_hi, acc_lo);
  oz_crt_acc_term<12, 211>(C_q[12 * slice_stride + pos], acc_hi, acc_lo);
  oz_crt_acc_term<13, 199>(C_q[13 * slice_stride + pos], acc_hi, acc_lo);
  oz_crt_acc_term<14, 197>(C_q[14 * slice_stride + pos], acc_hi, acc_lo);

  const std::int64_t shi = static_cast<std::int64_t>(acc_hi);
  const double hi_part = static_cast<double>(shi >> 32) * 2.3283064365386962890625e-10;
  const double mid_u =
      static_cast<double>(static_cast<std::uint32_t>(shi & 0xffffffffULL)) * 5.4210108624275221700372640043497e-20;
  const double lo_u = static_cast<double>(acc_lo) * 1.2621774483536188886587657044525e-29;
  double t_hi = 0.0, t_lo = 0.0, frac_hi = 0.0, frac_lo = 0.0;
  oz_two_sum(hi_part, mid_u, t_hi, t_lo);
  oz_two_sum(t_hi, t_lo + lo_u, frac_hi, frac_lo);

  const double p_hi = frac_hi * kOzakiMHi;
  const double p_lo = fma(frac_hi, kOzakiMHi, -p_hi) + frac_hi * kOzakiMLo + frac_lo * kOzakiMHi;
  return ldexp(p_hi + p_lo, -exp_sum);
}

}  // namespace ferminet::cuda::ozaki
