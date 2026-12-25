#pragma once

#include "ferminet/net/fir_nodusformer.hpp"
#include "net_common.cuh"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace ferminet::cuda::fir_math {

constexpr unsigned int kFullMask = 0xffffffffu;
constexpr double kRmsNormEps = 1e-5;
constexpr double kRbfCoreC = 0.3;
constexpr std::size_t kNumRbfShells = 12;
constexpr std::size_t kNumRbfInvPow = 3;
constexpr std::size_t kNumRbfPerSpin = 16;
constexpr std::size_t kPairFeatDim = 32;

template <typename T>
__device__ __forceinline__ T fma_t(T a, T b, T c) {
  if constexpr (std::is_same_v<T, float>)
    return fmaf(a, b, c);
  else
    return fma(a, b, c);
}

template <typename T>
__device__ __forceinline__ T exp_t(T x) {
  if constexpr (std::is_same_v<T, float>)
    return expf(x);
  else
    return exp(x);
}

// Exact 2^(j/256) lookup table (j = 0..255) in read-only global memory (loaded once per 256-thread
// CTA into `__shared__ double s_exp_tbl[256]` via a single coalesced `LDG.E.64.CONSTANT`).
static __device__ const double kExp2Tbl256[256] = {
    1.00000000000000000e+00, 1.00271127505020252e+00, 1.00542990111280273e+00, 1.00815589811841755e+00,
    1.01088928605170048e+00, 1.01363008495148943e+00, 1.01637831491095310e+00, 1.01913399607773791e+00,
    1.02189714865411663e+00, 1.02466779289713572e+00, 1.02744594911876375e+00, 1.03023163768604098e+00,
    1.03302487902122841e+00, 1.03582569360195720e+00, 1.03863410196137873e+00, 1.04145012468831610e+00,
    1.04427378242741375e+00, 1.04710509587928979e+00, 1.04994408580068721e+00, 1.05279077300462642e+00,
    1.05564517836055716e+00, 1.05850732279451276e+00, 1.06137722728926209e+00, 1.06425491288446450e+00,
    1.06714040067682370e+00, 1.07003371182024187e+00, 1.07293486752597556e+00, 1.07584388906279105e+00,
    1.07876079775711986e+00, 1.08168561499321525e+00, 1.08461836221330921e+00, 1.08755906091776966e+00,
    1.09050773266525769e+00, 1.09346439907288584e+00, 1.09642908181637688e+00, 1.09940180263022191e+00,
    1.10238258330784089e+00, 1.10537144570174117e+00, 1.10836841172367873e+00, 1.11137350334481755e+00,
    1.11438674259589243e+00, 1.11740815156736928e+00, 1.12043775240960675e+00, 1.12347556733301990e+00,
    1.12652161860824185e+00, 1.12957592856628808e+00, 1.13263851959871920e+00, 1.13570941415780546e+00,
    1.13878863475669156e+00, 1.14187620396956158e+00, 1.14497214443180417e+00, 1.14807647884017894e+00,
    1.15118922995298267e+00, 1.15431042059021594e+00, 1.15744007363375112e+00, 1.16057821202749878e+00,
    1.16372485877757748e+00, 1.16688003695248166e+00, 1.17004376968325019e+00, 1.17321608016363732e+00,
    1.17639699165028122e+00, 1.17958652746287584e+00, 1.18278471098434101e+00, 1.18599156566099384e+00,
    1.18920711500272103e+00, 1.19243138258315118e+00, 1.19566439203982733e+00, 1.19890616707438058e+00,
    1.20215673145270308e+00, 1.20541610900512386e+00, 1.20868432362658162e+00, 1.21196139927680124e+00,
    1.21524735998046896e+00, 1.21854222982740845e+00, 1.22184603297275762e+00, 1.22515879363714553e+00,
    1.22848053610687002e+00, 1.23181128473407586e+00, 1.23515106393693341e+00, 1.23849989819981654e+00,
    1.24185781207348400e+00, 1.24522483017525798e+00, 1.24860097718920482e+00, 1.25198627786631622e+00,
    1.25538075702469110e+00, 1.25878443954971653e+00, 1.26219735039425074e+00, 1.26561951457880628e+00,
    1.26905095719173322e+00, 1.27249170338940276e+00, 1.27594177839639200e+00, 1.27940120750566932e+00,
    1.28287001607877826e+00, 1.28634822954602557e+00, 1.28983587340666572e+00, 1.29333297322908947e+00,
    1.29683955465100964e+00, 1.30035564337965059e+00, 1.30388126519193581e+00, 1.30741644593467732e+00,
    1.31096121152476441e+00, 1.31451558794935464e+00, 1.31807960126606405e+00, 1.32165327760315754e+00,
    1.32523664315974132e+00, 1.32882972420595435e+00, 1.33243254708316150e+00, 1.33604513820414583e+00,
    1.33966752405330292e+00, 1.34329973118683532e+00, 1.34694178623294580e+00, 1.35059371589203447e+00,
    1.35425554693689265e+00, 1.35792730621290114e+00, 1.36160902063822475e+00, 1.36530071720401192e+00,
    1.36900242297459052e+00, 1.37271416508766841e+00, 1.37643597075453017e+00, 1.38016786726023799e+00,
    1.38390988196383202e+00, 1.38766204229852907e+00, 1.39142437577192624e+00, 1.39519690996620027e+00,
    1.39897967253831124e+00, 1.40277269122020476e+00, 1.40657599381901544e+00, 1.41038960821727066e+00,
    1.41421356237309515e+00, 1.41804788432041518e+00, 1.42189260216916558e+00, 1.42574774410549421e+00,
    1.42961333839197002e+00, 1.43348941336778890e+00, 1.43737599744898237e+00, 1.44127311912862566e+00,
    1.44518080697704665e+00, 1.44909908964203504e+00, 1.45302799584905262e+00, 1.45696755440144377e+00,
    1.46091779418064704e+00, 1.46487874414640573e+00, 1.46885043333698184e+00, 1.47283289086936753e+00,
    1.47682614593949935e+00, 1.48083022782247187e+00, 1.48484516587275239e+00, 1.48887098952439700e+00,
    1.49290772829126484e+00, 1.49695541176723546e+00, 1.50101406962642558e+00, 1.50508373162340647e+00,
    1.50916442759342284e+00, 1.51325618745260981e+00, 1.51735904119821474e+00, 1.52147301890881459e+00,
    1.52559815074453842e+00, 1.52973446694728699e+00, 1.53388199784095591e+00, 1.53804077383165683e+00,
    1.54221082540794074e+00, 1.54639218314102145e+00, 1.55058487768499997e+00, 1.55478893977708865e+00,
    1.55900440023783693e+00, 1.56323128997135763e+00, 1.56746963996555300e+00, 1.57171948129234140e+00,
    1.57598084510788650e+00, 1.58025376265282458e+00, 1.58453826525249375e+00, 1.58883438431716395e+00,
    1.59314215134226700e+00, 1.59746159790862707e+00, 1.60179275568269341e+00, 1.60613565641677103e+00,
    1.61049033194925428e+00, 1.61485681420486071e+00, 1.61923513519486373e+00, 1.62362532701732887e+00,
    1.62802742185734783e+00, 1.63244145198727497e+00, 1.63686744976696441e+00, 1.64130544764400632e+00,
    1.64575547815396495e+00, 1.65021757392061774e+00, 1.65469176765619430e+00, 1.65917809216161616e+00,
    1.66367658032673638e+00, 1.66818726513058246e+00, 1.67271017964159663e+00, 1.67724535701787847e+00,
    1.68179283050742900e+00, 1.68635263344839337e+00, 1.69092479926930528e+00, 1.69550936148933262e+00,
    1.70010635371852348e+00, 1.70471580965805125e+00, 1.70933776310046293e+00, 1.71397224792992597e+00,
    1.71861929812247793e+00, 1.72327894774627399e+00, 1.72795123096183767e+00, 1.73263618202231107e+00,
    1.73733383527370622e+00, 1.74204422515515644e+00, 1.74676738619916905e+00, 1.75150335303187821e+00,
    1.75625216037329945e+00, 1.76101384303758390e+00, 1.76578843593327273e+00, 1.77057597406355471e+00,
    1.77537649252652119e+00, 1.78019002651542446e+00, 1.78501661131893496e+00, 1.78985628232140104e+00,
    1.79470907500310717e+00, 1.79957502494053512e+00, 1.80445416780662393e+00, 1.80934653937103196e+00,
    1.81425217550039886e+00, 1.81917111215860849e+00, 1.82410338540705341e+00, 1.82904903140489727e+00,
    1.83400808640934243e+00, 1.83898058677589371e+00, 1.84396656895862598e+00, 1.84896606951045084e+00,
    1.85397912508338547e+00, 1.85900577242882048e+00, 1.86404604839778898e+00, 1.86909998994123860e+00,
    1.87416763411029996e+00, 1.87924901805656019e+00, 1.88434417903233453e+00, 1.88945315439093919e+00,
    1.89457598158696561e+00, 1.89971269817655530e+00, 1.90486334181767414e+00, 1.91002795027038985e+00,
    1.91520656139714740e+00, 1.92039921316304740e+00, 1.92560594363612503e+00, 1.93082679098762711e+00,
    1.93606179349229435e+00, 1.94131098952864045e+00, 1.94657441757923322e+00, 1.95185211623097832e+00,
    1.95714412417540018e+00, 1.96245048020892732e+00, 1.96777122323317588e+00, 1.97310639225523432e+00,
    1.97845602638795093e+00, 1.98382016485021939e+00, 1.98919884696726634e+00, 1.99459211217094023e+00};

/// Hardware `MUFU.EX2` (`2^y_log2`, FTZ `< 2^-126 -> 0`, ~2 ULP) for FP32 envelope inner loops.
__device__ __forceinline__ float exp2_ftz_f32(float y_log2) {
  float out;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(out) : "f"(y_log2));
  return out;
}

/// Branchless `<= 1.00 ULP` FP64 `exp(x)` using SMEM-cached `2^(j/256)` table + degree-4 Taylor:
/// empirically 13-16% faster on A100 than degree-8 zero-SMEM minimax because FP64 DFMA throughput
/// dominates while LSU hides the `LDS.64` lookup (`[-708, 708]`, max rel err `2.22e-16`).
__device__ __forceinline__ double exp_fp64_tbl256(double x, const double* __restrict__ s_tbl) {
  constexpr double kInvLn2_256 = 3.69329930467574627e+02;
  constexpr double kLn2_256_Hi = 2.70760617377163726e-03;
  constexpr double kLn2_256_Lo = 2.90649105859859252e-13;
  constexpr double kMagic = 6755399441055744.0;  // 1.5 * 2^52

  const bool under = (x <= -708.0);
  const bool over = (x >= 708.0);
  const double xc = (under || over) ? 0.0 : x;

  const double kd = fma(xc, kInvLn2_256, kMagic);
  const double n = kd - kMagic;
  const int ki = __double2loint(kd);
  double r = fma(-n, kLn2_256_Hi, xc);
  r = fma(-n, kLn2_256_Lo, r);

  const double p = fma(r, fma(r, 1.0 / 24.0, 1.0 / 6.0), 0.5);
  const double poly = fma(r * r, p, r);

  const int idx = ki & 255;
  const int q = ki >> 8;
  const double tv = s_tbl[idx];
  const int hi_scaled =
      static_cast<int>(static_cast<unsigned int>(__double2hiint(tv)) + (static_cast<unsigned int>(q) << 20));
  const double t_scaled = __hiloint2double(hi_scaled, __double2loint(tv));
  const double res = fma(t_scaled, poly, t_scaled);
  return under ? 0.0 : (over ? INFINITY : res);
}

/// Pre-scale `-sigma` once outside the row/walker loop (`-sigma * log2(e)` in FP32, `-sigma` in FP64).
template <typename T>
__device__ __forceinline__ T exp_env_scale(T sigma) {
  if constexpr (std::is_same_v<T, float>)
    return -sigma * 1.4426950408889634f;
  else
    return -sigma;
}

/// Evaluate `exp(-sigma * r)` from pre-scaled `scaled_neg_s = exp_env_scale(sigma)`.
template <typename T>
__device__ __forceinline__ T exp_env_eval(T scaled_neg_s, T r, const double* __restrict__ s_exp_tbl) {
  if constexpr (std::is_same_v<T, float>) {
    return exp2_ftz_f32(scaled_neg_s * r);
  } else {
    return exp_fp64_tbl256(scaled_neg_s * r, s_exp_tbl);
  }
}

template <typename T>
__device__ __forceinline__ T tanh_t(T x) {
  if constexpr (std::is_same_v<T, float>)
    return tanhf(x);
  else
    return tanh(x);
}

template <typename T>
__device__ __forceinline__ T sqrt_t(T x) {
  if constexpr (std::is_same_v<T, float>)
    return sqrtf(x);
  else
    return sqrt(x);
}

template <typename T>
__device__ __forceinline__ T rsqrt_t(T x) {
  if constexpr (std::is_same_v<T, float>)
    return rsqrtf(x);
  else
    return rsqrt(x);
}

template <typename T>
__device__ __forceinline__ T fabs_t(T x) {
  if constexpr (std::is_same_v<T, float>)
    return fabsf(x);
  else
    return fabs(x);
}

template <typename T>
__device__ __forceinline__ T log_t(T x) {
  if constexpr (std::is_same_v<T, float>)
    return logf(x);
  else
    return log(x);
}

template <typename T>
__device__ __forceinline__ T log1p_t(T x) {
  if constexpr (std::is_same_v<T, float>)
    return log1pf(x);
  else
    return log1p(x);
}

template <typename T>
__device__ __forceinline__ T neg_inf_t() {
  return static_cast<T>(-INFINITY);
}

template <typename T>
__device__ __forceinline__ void atomic_add_t(T* addr, T val) {
  if constexpr (std::is_same_v<T, float>) {
    atomicAdd(addr, val);
  } else {
#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ >= 600)
    atomicAdd(addr, val);
#else
    unsigned long long int* address_as_ull = reinterpret_cast<unsigned long long int*>(addr);
    unsigned long long int old = *address_as_ull, assumed;
    do {
      assumed = old;
      old = atomicCAS(address_as_ull, assumed, __double_as_longlong(val + __longlong_as_double(assumed)));
    } while (assumed != old);
#endif
  }
}

template <typename T>
__device__ __forceinline__ T warp_sum(T val) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    val += __shfl_xor_sync(kFullMask, val, offset);
  }
  return val;
}

template <typename T>
__device__ __forceinline__ T warp_max(T val) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    const T other = __shfl_xor_sync(kFullMask, val, offset);
    if (other > val)
      val = other;
  }
  return val;
}

/// Exact neighbor inclusion predicate (`u < c^2 && sqrt(u)/c < 1`), matching CPU verbatim.
template <typename T>
__device__ __forceinline__ bool is_within_cutoff_u(T u, T cutoff) {
  const T c2 = cutoff * cutoff;
  if (!(u < c2))
    return false;
  const T x = sqrt_t(u) * (T(1) / cutoff);
  return (x < T(1));
}

/// Cancellation-free smooth p=4 C^2 cutoff `g(u) = t^3 (1 + 3x + 6x^2 + 10x^3)` (`t = 1 - x`)
/// and division-free `u = r^2` derivatives (`dg/du`, `d2g/du2`).
template <typename T>
__device__ __forceinline__ bool eval_p4_cutoff_u(T u, T cutoff, T& g, T& dg_du, T& d2g_du2) {
  const T c2 = cutoff * cutoff;
  if (!(u < c2)) {
    g = T(0);
    dg_du = T(0);
    d2g_du2 = T(0);
    return false;
  }
  const T inv_c = T(1) / cutoff;
  const T x = sqrt_t(u) * inv_c;
  if (!(x < T(1))) {
    g = T(0);
    dg_du = T(0);
    d2g_du2 = T(0);
    return false;
  }
  const T t = T(1) - x;
  const T t2 = t * t;
  const T inv_c2 = inv_c * inv_c;
  g = (t2 * t) * (T(1) + x * (T(3) + x * (T(6) + T(10) * x)));
  dg_du = (T(-30) * inv_c2) * (x * x) * t2;
  d2g_du2 = (T(-30) * inv_c2 * inv_c2) * t * (T(1) - T(2) * x);
  return true;
}

/// Radial form `f_cut(r/c)` and derivatives `(f, f_r, f_rr)` wrt `r = sqrt(u)`.
template <typename T>
__device__ __forceinline__ bool eval_p4_cutoff_r(T u, T cutoff, T& r_out, T& f, T& f_r, T& f_rr) {
  const T c2 = cutoff * cutoff;
  if (!(u < c2)) {
    r_out = sqrt_t(u);
    f = T(0);
    f_r = T(0);
    f_rr = T(0);
    return false;
  }
  const T r = sqrt_t(u);
  const T inv_c = T(1) / cutoff;
  const T x = r * inv_c;
  r_out = r;
  if (!(x < T(1))) {
    f = T(0);
    f_r = T(0);
    f_rr = T(0);
    return false;
  }
  const T t = T(1) - x;
  const T t2 = t * t;
  const T x2 = x * x;
  f = (t2 * t) * (T(1) + x * (T(3) + x * (T(6) + T(10) * x)));
  f_r = (T(-60) * inv_c) * (x2 * x) * t2;
  f_rr = (T(-60) * inv_c * inv_c) * x2 * t * (T(3) - T(5) * x);
  return true;
}

/// Fast radial p=4 C^2 cutoff value when `r >= 0` is already known (zero redundant `sqrt(r * r)`!).
template <typename T>
__device__ __forceinline__ bool eval_p4_cutoff_val_from_r(T r, T cutoff, T& f) {
  if (!(r < cutoff)) {
    f = T(0);
    return false;
  }
  const T x = r * (T(1) / cutoff);
  if (!(x < T(1))) {
    f = T(0);
    return false;
  }
  const T t = T(1) - x;
  const T t2 = t * t;
  f = (t2 * t) * (T(1) + x * (T(3) + x * (T(6) + T(10) * x)));
  return true;
}

/// Fast radial p=4 C^2 cutoff `(f, f_r, f_rr)` when `r >= 0` is already known (zero `sqrt`).
template <typename T>
__device__ __forceinline__ bool eval_p4_cutoff_derivs_from_r(T r, T cutoff, T& f, T& f_r, T& f_rr) {
  if (!(r < cutoff)) {
    f = T(0);
    f_r = T(0);
    f_rr = T(0);
    return false;
  }
  const T inv_c = T(1) / cutoff;
  const T x = r * inv_c;
  if (!(x < T(1))) {
    f = T(0);
    f_r = T(0);
    f_rr = T(0);
    return false;
  }
  const T t = T(1) - x;
  const T t2 = t * t;
  const T x2 = x * x;
  f = (t2 * t) * (T(1) + x * (T(3) + x * (T(6) + T(10) * x)));
  f_r = (T(-60) * inv_c) * (x2 * x) * t2;
  f_rr = (T(-60) * inv_c * inv_c) * x2 * t * (T(3) - T(5) * x);
  return true;
}

template <typename T>
__device__ __forceinline__ void rbf_shell_params(int m, T& mu, T& inv_sig2) {
  switch (m) {
    case 0: {
      constexpr T s = T(0.25);
      mu = T(0.30);
      inv_sig2 = T(1) / (s * s);
      break;
    }
    case 1: {
      constexpr T s = T(0.28);
      mu = T(0.50);
      inv_sig2 = T(1) / (s * s);
      break;
    }
    case 2: {
      constexpr T s = T(0.32);
      mu = T(0.75);
      inv_sig2 = T(1) / (s * s);
      break;
    }
    case 3: {
      constexpr T s = T(0.38);
      mu = T(1.05);
      inv_sig2 = T(1) / (s * s);
      break;
    }
    case 4: {
      constexpr T s = T(0.45);
      mu = T(1.40);
      inv_sig2 = T(1) / (s * s);
      break;
    }
    case 5: {
      constexpr T s = T(0.52);
      mu = T(1.80);
      inv_sig2 = T(1) / (s * s);
      break;
    }
    case 6: {
      constexpr T s = T(0.62);
      mu = T(2.30);
      inv_sig2 = T(1) / (s * s);
      break;
    }
    case 7: {
      constexpr T s = T(0.72);
      mu = T(2.90);
      inv_sig2 = T(1) / (s * s);
      break;
    }
    case 8: {
      constexpr T s = T(0.85);
      mu = T(3.60);
      inv_sig2 = T(1) / (s * s);
      break;
    }
    case 9: {
      constexpr T s = T(1.00);
      mu = T(4.40);
      inv_sig2 = T(1) / (s * s);
      break;
    }
    case 10: {
      constexpr T s = T(1.15);
      mu = T(5.40);
      inv_sig2 = T(1) / (s * s);
      break;
    }
    default: {
      constexpr T s = T(1.35);
      mu = T(6.60);
      inv_sig2 = T(1) / (s * s);
      break;
    }
  }
}

template <typename T>
__device__ __forceinline__ void eval_rbf_single(int k, T u, T& val, T* d1_out, T* d2_out) {
  if (k == 0) {
    val = T(1);
    if (d1_out)
      *d1_out = T(0);
    if (d2_out)
      *d2_out = T(0);
    return;
  }
  if (k <= static_cast<int>(kNumRbfShells)) {
    constexpr T kC2 = static_cast<T>(kRbfCoreC * kRbfCoreC);
    const T u_c2 = u + kC2;
    const T inv_s = rsqrt_t(u_c2);
    const T s = u_c2 * inv_s;
    T mu = T(0), inv_sig2 = T(0);
    rbf_shell_params<T>(k - 1, mu, inv_sig2);
    const T ds = s - mu;
    const T g = exp_t(static_cast<T>(-0.5) * inv_sig2 * ds * ds);
    val = g;
    if (d1_out || d2_out) {
      const T s_prime = static_cast<T>(0.5) * inv_s;
      const T f_s = -inv_sig2 * ds * g;
      if (d1_out)
        *d1_out = f_s * s_prime;
      if (d2_out) {
        const T s_dprime = static_cast<T>(-0.25) * (inv_s * inv_s * inv_s);
        const T f_ss = inv_sig2 * (inv_sig2 * ds * ds - T(1)) * g;
        *d2_out = f_ss * (s_prime * s_prime) + f_s * s_dprime;
      }
    }
    return;
  }
  const int m = k - 13;
  const T a = (m == 0) ? T(0.30) : ((m == 1) ? T(0.50) : T(1.00));
  const T p = (m == 1) ? T(1.00) : T(0.50);
  const T q = u + a * a;
  if (m == 1) {
    const T w = T(1) / q;
    val = w;
    if (d1_out)
      *d1_out = -w * w;
    if (d2_out)
      *d2_out = T(2) * w * w * w;
  } else {
    const T ip = rsqrt_t(q);
    const T w = ip * ip;
    val = ip;
    if (d1_out)
      *d1_out = -p * ip * w;
    if (d2_out)
      *d2_out = p * (p + T(1)) * ip * (w * w);
  }
}

template <typename T>
__device__ __forceinline__ void
get_pair_jac(std::size_t b, std::size_t i, std::size_t j, std::size_t ne, const T* metric_b, T Ji[3][3], T Jj[3][3]) {
  if (!metric_b) {
#pragma unroll
    for (int c = 0; c < 3; ++c) {
#pragma unroll
      for (int a = 0; a < 3; ++a) {
        Ji[c][a] = (c == a) ? T(-1) : T(0);
        Jj[c][a] = (c == a) ? T(1) : T(0);
      }
    }
  } else {
    const T* Li = metric_b + (b * ne + i) * 9;
    const T* Lj = metric_b + (b * ne + j) * 9;
#pragma unroll
    for (int c = 0; c < 3; ++c) {
#pragma unroll
      for (int a = 0; a < 3; ++a) {
        Ji[c][a] = -Li[a * 3 + c];
        Jj[c][a] = Lj[a * 3 + c];
      }
    }
  }
}

template <typename T>
__device__ __forceinline__ void eval_pair_u_derivs(std::size_t b,
                                                   std::size_t i,
                                                   std::size_t j,
                                                   std::size_t ne,
                                                   const T* d_R,
                                                   const T* metric_b,
                                                   T& u_sq,
                                                   T du_i[3],
                                                   T du_j[3],
                                                   T& du_sq,
                                                   T& du_lap) {
  const T* ri = d_R + (b * ne + i) * 3;
  const T* rj = d_R + (b * ne + j) * 3;
  const T v[3] = {rj[0] - ri[0], rj[1] - ri[1], rj[2] - ri[2]};
  u_sq = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
  if (!metric_b) {
    du_i[0] = T(-2) * v[0];
    du_i[1] = T(-2) * v[1];
    du_i[2] = T(-2) * v[2];
    du_j[0] = T(2) * v[0];
    du_j[1] = T(2) * v[1];
    du_j[2] = T(2) * v[2];
    du_sq = T(8) * u_sq;
    du_lap = T(12);
    return;
  }
  T Ji[3][3], Jj[3][3];
  get_pair_jac<T>(b, i, j, ne, metric_b, Ji, Jj);
  du_lap = T(0);
  du_sq = T(0);
#pragma unroll
  for (int c = 0; c < 3; ++c) {
    T gi = T(0), gj = T(0);
#pragma unroll
    for (int a = 0; a < 3; ++a) {
      gi = fma_t(v[a], Ji[c][a], gi);
      gj = fma_t(v[a], Jj[c][a], gj);
      du_lap += T(2) * (Ji[c][a] * Ji[c][a] + Jj[c][a] * Jj[c][a]);
    }
    du_i[c] = T(2) * gi;
    du_j[c] = T(2) * gj;
    du_sq += du_i[c] * du_i[c] + du_j[c] * du_j[c];
  }
}

template <typename T>
__device__ __forceinline__ void rescale_derivs_dev(T r, T& s, T& ds, T& d2s) {
  constexpr T kThresh = std::is_same_v<T, float> ? static_cast<T>(0.18) : static_cast<T>(1e-4);
  if (r < kThresh) {
    s = static_cast<T>(1.0 / 11.0);
    s = static_cast<T>(-1.0 / 10.0) + r * s;
    s = static_cast<T>(1.0 / 9.0) + r * s;
    s = static_cast<T>(-1.0 / 8.0) + r * s;
    s = static_cast<T>(1.0 / 7.0) + r * s;
    s = static_cast<T>(-1.0 / 6.0) + r * s;
    s = static_cast<T>(1.0 / 5.0) + r * s;
    s = static_cast<T>(-1.0 / 4.0) + r * s;
    s = static_cast<T>(1.0 / 3.0) + r * s;
    s = static_cast<T>(-1.0 / 2.0) + r * s;
    s = T(1) + r * s;

    ds = static_cast<T>(10.0 / 11.0);
    ds = static_cast<T>(-9.0 / 10.0) + r * ds;
    ds = static_cast<T>(8.0 / 9.0) + r * ds;
    ds = static_cast<T>(-7.0 / 8.0) + r * ds;
    ds = static_cast<T>(6.0 / 7.0) + r * ds;
    ds = static_cast<T>(-5.0 / 6.0) + r * ds;
    ds = static_cast<T>(4.0 / 5.0) + r * ds;
    ds = static_cast<T>(-3.0 / 4.0) + r * ds;
    ds = static_cast<T>(2.0 / 3.0) + r * ds;
    ds = static_cast<T>(-1.0 / 2.0) + r * ds;

    d2s = static_cast<T>(90.0 / 11.0);
    d2s = static_cast<T>(-72.0 / 10.0) + r * d2s;
    d2s = static_cast<T>(56.0 / 9.0) + r * d2s;
    d2s = static_cast<T>(-42.0 / 8.0) + r * d2s;
    d2s = static_cast<T>(30.0 / 7.0) + r * d2s;
    d2s = static_cast<T>(-20.0 / 6.0) + r * d2s;
    d2s = static_cast<T>(12.0 / 5.0) + r * d2s;
    d2s = static_cast<T>(-6.0 / 4.0) + r * d2s;
    d2s = static_cast<T>(2.0 / 3.0) + r * d2s;
  } else {
    const T lp = log1p_t(r);
    const T inv_r = T(1) / r;
    const T inv_1pr = T(1) / (T(1) + r);
    s = lp * inv_r;
    ds = (inv_1pr - s) * inv_r;
    d2s = (T(2) * lp * inv_r - (T(2) + T(3) * r) * inv_1pr * inv_1pr) * inv_r * inv_r;
  }
}

/// Evaluate OBC 1e primal features (4D or 8D ZORA) for a single `(electron, atom)` pair.
template <typename T>
__device__ __forceinline__ void eval_obc_1e_atom_primal(bool rescale_inputs,
                                                        bool zora_features,
                                                        T z_scale,
                                                        const T u_val[3],
                                                        T r,
                                                        T out_f[8]) {
  if (!rescale_inputs) {
    out_f[0] = r;
    out_f[1] = u_val[0];
    out_f[2] = u_val[1];
    out_f[3] = u_val[2];
  } else {
    T s = T(0), ds = T(0), d2s = T(0);
    rescale_derivs_dev<T>(r, s, ds, d2s);
    out_f[0] = log1p_t(r);
    out_f[1] = u_val[0] * s;
    out_f[2] = u_val[1] * s;
    out_f[3] = u_val[2] * s;
  }
  if (zora_features) {
    const T zr = z_scale * r;
    const T g = z_scale / (T(1) + zr);
    out_f[4] = log1p_t(zr);
    out_f[5] = u_val[0] * g;
    out_f[6] = u_val[1] * g;
    out_f[7] = u_val[2] * g;
  }
}

/// Evaluate OBC 1e 5-plane Jet features (4D or 8D ZORA) for a single `(electron, atom)` pair.
template <typename T>
__device__ __forceinline__ void eval_obc_1e_atom_5p(bool rescale_inputs,
                                                    bool zora_features,
                                                    T z_scale,
                                                    const T u_val[3],
                                                    const T u_grad[3][3],
                                                    T& r_val_out,
                                                    T r_grad_out[3],
                                                    T& r_lap_out,
                                                    T feat[5][8]) {
  const T r2 = u_val[0] * u_val[0] + u_val[1] * u_val[1] + u_val[2] * u_val[2];
  const T r = sqrt_t(r2);
  r_val_out = r;
  constexpr T kTiny = std::is_same_v<T, float> ? static_cast<T>(1e-30f) : static_cast<T>(1e-30);
  if (r <= kTiny) {
    r_grad_out[0] = T(0);
    r_grad_out[1] = T(0);
    r_grad_out[2] = T(0);
    r_lap_out = T(0);
  } else {
    const T inv_r = T(1) / r;
    T gu_frob2 = T(0);
    T gr_norm2 = T(0);
#pragma unroll
    for (int d = 0; d < 3; ++d) {
      const T g0 = u_grad[d][0], g1 = u_grad[d][1], g2 = u_grad[d][2];
      gu_frob2 += g0 * g0 + g1 * g1 + g2 * g2;
      const T grd = (u_val[0] * g0 + u_val[1] * g1 + u_val[2] * g2) * inv_r;
      r_grad_out[d] = grd;
      gr_norm2 += grd * grd;
    }
    r_lap_out = (gu_frob2 - gr_norm2) * inv_r;
  }

  const T gr_norm2 = r_grad_out[0] * r_grad_out[0] + r_grad_out[1] * r_grad_out[1] + r_grad_out[2] * r_grad_out[2];

  if (!rescale_inputs) {
    feat[0][0] = r;
    feat[0][1] = u_val[0];
    feat[0][2] = u_val[1];
    feat[0][3] = u_val[2];
#pragma unroll
    for (int d = 0; d < 3; ++d) {
      feat[1 + d][0] = r_grad_out[d];
      feat[1 + d][1] = u_grad[d][0];
      feat[1 + d][2] = u_grad[d][1];
      feat[1 + d][3] = u_grad[d][2];
    }
    feat[4][0] = r_lap_out;
    feat[4][1] = T(0);
    feat[4][2] = T(0);
    feat[4][3] = T(0);
  } else {
    const T inv_1pr = T(1) / (T(1) + r);
    const T inv_1pr2 = inv_1pr * inv_1pr;
    T s = T(0), ds = T(0), d2s = T(0);
    rescale_derivs_dev<T>(r, s, ds, d2s);
    feat[0][0] = log1p_t(r);
    feat[1][0] = inv_1pr * r_grad_out[0];
    feat[2][0] = inv_1pr * r_grad_out[1];
    feat[3][0] = inv_1pr * r_grad_out[2];
    feat[4][0] = inv_1pr * r_lap_out - inv_1pr2 * gr_norm2;

    const T gs0 = ds * r_grad_out[0];
    const T gs1 = ds * r_grad_out[1];
    const T gs2 = ds * r_grad_out[2];
    const T lap_s = ds * r_lap_out + d2s * gr_norm2;
#pragma unroll
    for (int a = 0; a < 3; ++a) {
      feat[0][1 + a] = u_val[a] * s;
      const T gu0 = u_grad[0][a], gu1 = u_grad[1][a], gu2 = u_grad[2][a];
      feat[1][1 + a] = gu0 * s + u_val[a] * gs0;
      feat[2][1 + a] = gu1 * s + u_val[a] * gs1;
      feat[3][1 + a] = gu2 * s + u_val[a] * gs2;
      feat[4][1 + a] = u_val[a] * lap_s + T(2) * (gu0 * gs0 + gu1 * gs1 + gu2 * gs2);
    }
  }

  if (zora_features) {
    const T zr = z_scale * r;
    const T g = z_scale / (T(1) + zr);
    const T dg = -g * g;
    const T d2g = T(2) * g * g * g;
    feat[0][4] = log1p_t(zr);
    feat[1][4] = g * r_grad_out[0];
    feat[2][4] = g * r_grad_out[1];
    feat[3][4] = g * r_grad_out[2];
    feat[4][4] = g * r_lap_out + dg * gr_norm2;

    const T gg0 = dg * r_grad_out[0];
    const T gg1 = dg * r_grad_out[1];
    const T gg2 = dg * r_grad_out[2];
    const T lap_g = dg * r_lap_out + d2g * gr_norm2;
#pragma unroll
    for (int a = 0; a < 3; ++a) {
      feat[0][5 + a] = u_val[a] * g;
      const T gu0 = u_grad[0][a], gu1 = u_grad[1][a], gu2 = u_grad[2][a];
      feat[1][5 + a] = gu0 * g + u_val[a] * gg0;
      feat[2][5 + a] = gu1 * g + u_val[a] * gg1;
      feat[3][5 + a] = gu2 * g + u_val[a] * gg2;
      feat[4][5 + a] = u_val[a] * lap_g + T(2) * (gu0 * gg0 + gu1 * gg1 + gu2 * gg2);
    }
  }
}

/// Apply 5-plane scalar cutoff Jet `(w, w_g[0..2], w_lap)` onto `feat[5][d_atom]` in-place.
template <typename T>
__device__ __forceinline__ void apply_1e_cutoff_5p_inplace(int d_atom,
                                                           const T u_val[3],
                                                           const T u_grad[3][3],
                                                           T cutoff,
                                                           T feat[5][8]) {
  const T u_sq = u_val[0] * u_val[0] + u_val[1] * u_val[1] + u_val[2] * u_val[2];
  T w = T(0), dw = T(0), d2w = T(0);
  if (!eval_p4_cutoff_u<T>(u_sq, cutoff, w, dw, d2w)) {
    for (int p = 0; p < 5; ++p) {
      for (int a = 0; a < d_atom; ++a)
        feat[p][a] = T(0);
    }
    return;
  }
  T du_c[3];
  T du_sq = T(0), du_lap = T(0);
#pragma unroll
  for (int c = 0; c < 3; ++c) {
    T dot = T(0);
#pragma unroll
    for (int a = 0; a < 3; ++a) {
      dot = fma_t(u_val[a], u_grad[c][a], dot);
      du_lap += T(2) * u_grad[c][a] * u_grad[c][a];
    }
    du_c[c] = T(2) * dot;
    du_sq += du_c[c] * du_c[c];
  }
  const T wg0 = dw * du_c[0];
  const T wg1 = dw * du_c[1];
  const T wg2 = dw * du_c[2];
  const T wlap = fma_t(dw, du_lap, d2w * du_sq);

  for (int a = 0; a < d_atom; ++a) {
    const T fv = feat[0][a];
    const T fg0 = feat[1][a];
    const T fg1 = feat[2][a];
    const T fg2 = feat[3][a];
    const T fl = feat[4][a];
    feat[0][a] = w * fv;
    feat[1][a] = fma_t(wg0, fv, w * fg0);
    feat[2][a] = fma_t(wg1, fv, w * fg1);
    feat[3][a] = fma_t(wg2, fv, w * fg2);
    feat[4][a] = wlap * fv + w * fl + T(2) * (wg0 * fg0 + wg1 * fg1 + wg2 * fg2);
  }
}

__device__ __forceinline__ int lower_bound_i32(const int* arr, int n, int key) {
  int lo = 0, hi = n;
  while (lo < hi) {
    const int mid = (lo + hi) >> 1;
    if (arr[mid] < key)
      lo = mid + 1;
    else
      hi = mid;
  }
  return lo;
}

__device__ __forceinline__ int binary_search_i32(const int* arr, int n, int key) {
  const int pos = lower_bound_i32(arr, n, key);
  return (pos < n && arr[pos] == key) ? pos : -1;
}

}  // namespace ferminet::cuda::fir_math

namespace ferminet::cuda::fir_nbr {

// =============================================================================
// 1. Multi-Level GPU Exclusive Prefix Sum on `std::size_t`
// =============================================================================

namespace scan_detail {

constexpr int kScanBlock = 256;

static __global__ void block_excl_scan_kernel(const std::size_t* __restrict__ in,
                                              std::size_t* __restrict__ out,
                                              std::size_t* __restrict__ block_sums,
                                              std::size_t* __restrict__ total_out,
                                              std::size_t n) {
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int wid = tid >> 5;
  const std::size_t gid = static_cast<std::size_t>(blockIdx.x) * kScanBlock + tid;

  const std::size_t val = (gid < n) ? in[gid] : 0;
  std::size_t x = val;
#pragma unroll
  for (int off = 1; off < 32; off <<= 1) {
    const std::size_t y = __shfl_up_sync(fir_math::kFullMask, x, off);
    if (lane >= off)
      x += y;
  }

  __shared__ std::size_t s_warp_sums[8];
  if (lane == 31)
    s_warp_sums[wid] = x;
  __syncthreads();

  if (wid == 0) {
    const std::size_t wv = (lane < 8) ? s_warp_sums[lane] : 0;
    std::size_t ws = wv;
#pragma unroll
    for (int off = 1; off < 8; off <<= 1) {
      const std::size_t y = __shfl_up_sync(fir_math::kFullMask, ws, off);
      if (lane >= off)
        ws += y;
    }
    if (lane < 8)
      s_warp_sums[lane] = ws - wv;
    if (lane == 7) {
      if (block_sums != nullptr)
        block_sums[blockIdx.x] = ws;
      if (total_out != nullptr && gridDim.x == 1)
        *total_out = ws;
    }
  }
  __syncthreads();

  if (gid < n) {
    out[gid] = (x - val) + s_warp_sums[wid];
  }
}

static __global__ void add_block_offsets_kernel(std::size_t* __restrict__ out,
                                                const std::size_t* __restrict__ block_offsets,
                                                std::size_t n) {
  const std::size_t gid = static_cast<std::size_t>(blockIdx.x) * kScanBlock + threadIdx.x;
  if (gid < n) {
    out[gid] += block_offsets[blockIdx.x];
  }
}

}  // namespace scan_detail

/// Compute exclusive prefix sum of `d_in[0..n-1]` into `d_out[0..n]`, setting `d_out[n] = total`
/// (and optionally copying `total` to `d_total_out`). Works for arbitrary `n >= 0`.
inline void exclusive_scan_size_t(CudaContext& ctx,
                                  DeviceArena& arena,
                                  const std::size_t* d_in,
                                  std::size_t* d_out,
                                  std::size_t n,
                                  std::size_t* d_total_out = nullptr) {
  if (n == 0) {
    FERMINET_CUDA_CHECK(cudaMemsetAsync(d_out, 0, sizeof(std::size_t), ctx.stream()));
    if (d_total_out != nullptr) {
      FERMINET_CUDA_CHECK(cudaMemsetAsync(d_total_out, 0, sizeof(std::size_t), ctx.stream()));
    }
    return;
  }
  const std::size_t num_blks = (n + scan_detail::kScanBlock - 1) / scan_detail::kScanBlock;
  if (num_blks == 1) {
    scan_detail::block_excl_scan_kernel<<<1, scan_detail::kScanBlock, 0, ctx.stream()>>>(d_in, d_out, nullptr,
                                                                                         d_out + n, n);
    FERMINET_CUDA_LAUNCH_CHECK();
  } else {
    DeviceArenaScope scope(arena);
    std::size_t* d_blk_sums = arena.alloc<std::size_t>(num_blks);
    std::size_t* d_blk_offs = arena.alloc<std::size_t>(num_blks + 1);
    scan_detail::
        block_excl_scan_kernel<<<static_cast<unsigned int>(num_blks), scan_detail::kScanBlock, 0, ctx.stream()>>>(
            d_in, d_out, d_blk_sums, nullptr, n);
    FERMINET_CUDA_LAUNCH_CHECK();
    exclusive_scan_size_t(ctx, arena, d_blk_sums, d_blk_offs, num_blks, d_out + n);
    scan_detail::
        add_block_offsets_kernel<<<static_cast<unsigned int>(num_blks), scan_detail::kScanBlock, 0, ctx.stream()>>>(
            d_out, d_blk_offs, n);
    FERMINET_CUDA_LAUNCH_CHECK();
  }
  if (d_total_out != nullptr) {
    FERMINET_CUDA_CHECK(
        cudaMemcpyAsync(d_total_out, d_out + n, sizeof(std::size_t), cudaMemcpyDeviceToDevice, ctx.stream()));
  }
}

// =============================================================================
// 2. Fixed-Cap Neighbor Tables (Zero D2H Sync — CUDA Graph Capture Safe!)
// =============================================================================

struct FixedCapGraphs {
  std::size_t B_c = 0;
  std::size_t ne = 0;
  std::size_t na = 0;
  std::size_t ee_nbr_cap = 0;
  std::size_t ee_upair_cap = 0;
  std::size_t en_nbr_cap = 0;
  std::size_t jas_upair_cap = 0;
  bool has_en_cutoff = false;
  bool has_sep_jas = false;

  int* ee_nbr_cnt = nullptr;             // [B_c * ne]
  int* ee_nbr_idx = nullptr;             // [B_c * ne * ee_nbr_cap]
  int* ee_nbr_to_upair = nullptr;        // [B_c * ne * ee_nbr_cap]
  int* ee_nbr_rev_slot = nullptr;        // [B_c * ne * ee_nbr_cap] (non-null for val_grad)
  int* ee_edge_cnt = nullptr;            // [B_c]
  std::uint32_t* ee_upair_ab = nullptr;  // [B_c * ee_upair_cap]

  int* en_nbr_cnt = nullptr;  // [B_c * ne]
  int* en_nbr_idx = nullptr;  // [B_c * ne * en_nbr_cap]

  int* jas_edge_cnt = nullptr;            // [B_c] (aliased to ee_edge_cnt if !has_sep_jas)
  std::uint32_t* jas_upair_ab = nullptr;  // [B_c * jas_upair_cap] (aliased if !has_sep_jas)
};

template <typename T>
__global__ void build_ee_fixed_cap_nbrs_kernel(std::size_t B_c,
                                               std::size_t ne,
                                               std::size_t ee_nbr_cap,
                                               T ee_cutoff,
                                               const T* __restrict__ d_R,
                                               int* __restrict__ ee_nbr_cnt,
                                               int* __restrict__ ee_nbr_idx,
                                               int* __restrict__ ee_u_row_cnt,
                                               int* __restrict__ d_overflow_flag) {
  const std::size_t bi = (static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  if (bi >= B_c * ne)
    return;
  const std::size_t b = bi / ne;
  const std::size_t i = bi % ne;

  const T* ri = d_R + bi * 3;
  const T rix = ri[0], riy = ri[1], riz = ri[2];
  int* dst_idx = (ee_nbr_cap > 0) ? (ee_nbr_idx + bi * ee_nbr_cap) : nullptr;

  int cnt = 0;
  int u_cnt = 0;
  bool overflow = false;
  for (std::size_t j0 = 0; j0 < ne; j0 += 32) {
    const std::size_t j = j0 + static_cast<std::size_t>(lane);
    bool act = false;
    if (j < ne && j != i) {
      const T* rj = d_R + (b * ne + j) * 3;
      const T vx = rj[0] - rix;
      const T vy = rj[1] - riy;
      const T vz = rj[2] - riz;
      const T u = vx * vx + vy * vy + vz * vz;
      act = fir_math::is_within_cutoff_u<T>(u, ee_cutoff);
    }
    const unsigned int mask = __ballot_sync(fir_math::kFullMask, act);
    const int rank = __popc(mask & ((1u << lane) - 1u));
    // Count unordered (j > i) pairs ONLY for neighbors actually stored under the fixed cap, so
    // `ee_u_row_cnt == cnt_i - split_i` exactly and `ee_upair_ab` never contains unwritten holes
    // (dropped pairs are recovered by the exact-CSR overflow fallback).
    const bool stored = act && ((cnt + rank) < static_cast<int>(ee_nbr_cap));
    const unsigned int u_mask = __ballot_sync(fir_math::kFullMask, stored && (j > i));
    if (act) {
      const int pos = cnt + rank;
      if (pos < static_cast<int>(ee_nbr_cap)) {
        dst_idx[pos] = static_cast<int>(j);
      } else {
        overflow = true;
      }
    }
    cnt += __popc(mask);
    u_cnt += __popc(u_mask);
  }

  if (cnt > static_cast<int>(ee_nbr_cap))
    overflow = true;
  if (__any_sync(fir_math::kFullMask, overflow)) {
    if (lane == 0)
      atomicOr(d_overflow_flag, 1);
  }
  if (lane == 0) {
    ee_nbr_cnt[bi] = (cnt < static_cast<int>(ee_nbr_cap)) ? cnt : static_cast<int>(ee_nbr_cap);
    ee_u_row_cnt[bi] = u_cnt;
  }
}

static __global__ void scan_per_walker_u_rows_kernel(std::size_t B_c,
                                                     std::size_t ne,
                                                     std::size_t upair_cap,
                                                     const int* __restrict__ u_row_cnt,
                                                     int* __restrict__ u_row_off,
                                                     int* __restrict__ edge_cnt_out,
                                                     int* __restrict__ d_overflow_flag) {
  const std::size_t b = static_cast<std::size_t>(blockIdx.x);
  if (b >= B_c)
    return;
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int wid = tid >> 5;

  __shared__ int s_warp_sums[8];
  __shared__ int s_chunk_sum;
  int carry = 0;
  const int* src_b = u_row_cnt + b * ne;
  int* dst_b = u_row_off + b * ne;

  for (std::size_t i0 = 0; i0 < ne; i0 += 256) {
    const std::size_t i = i0 + static_cast<std::size_t>(tid);
    const int v = (i < ne) ? src_b[i] : 0;
    int x = v;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
      const int y = __shfl_up_sync(fir_math::kFullMask, x, off);
      if (lane >= off)
        x += y;
    }
    if (lane == 31)
      s_warp_sums[wid] = x;
    __syncthreads();

    if (wid == 0) {
      const int wv = (lane < 8) ? s_warp_sums[lane] : 0;
      int ws = wv;
#pragma unroll
      for (int off = 1; off < 8; off <<= 1) {
        const int y = __shfl_up_sync(fir_math::kFullMask, ws, off);
        if (lane >= off)
          ws += y;
      }
      if (lane < 8)
        s_warp_sums[lane] = ws - wv;
      if (lane == 7)
        s_chunk_sum = ws;
    }
    __syncthreads();

    const int w_off = s_warp_sums[wid];
    const int c_sum = s_chunk_sum;
    if (i < ne) {
      dst_b[i] = carry + (x - v) + w_off;
    }
    carry += c_sum;
    if (i0 + 256 < ne)
      __syncthreads();
  }

  if (tid == 0) {
    if (carry > static_cast<int>(upair_cap)) {
      atomicOr(d_overflow_flag, 1);
      edge_cnt_out[b] = static_cast<int>(upair_cap);
    } else {
      edge_cnt_out[b] = carry;
    }
  }
}

static __global__ void build_ee_fixed_cap_upair_maps_kernel(std::size_t B_c,
                                                            std::size_t ne,
                                                            std::size_t ee_nbr_cap,
                                                            std::size_t ee_upair_cap,
                                                            const int* __restrict__ ee_nbr_cnt,
                                                            const int* __restrict__ ee_nbr_idx,
                                                            const int* __restrict__ u_row_off,
                                                            int* __restrict__ ee_nbr_to_upair,
                                                            int* __restrict__ ee_nbr_rev_slot,
                                                            std::uint32_t* __restrict__ ee_upair_ab) {
  const std::size_t bi = (static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  if (bi >= B_c * ne || ee_nbr_cap == 0)
    return;

  const std::size_t b = bi / ne;
  const int i = static_cast<int>(bi % ne);
  const int cnt_i = ee_nbr_cnt[bi];
  const int* nbr_i = ee_nbr_idx + bi * ee_nbr_cap;
  const int split_i = fir_math::lower_bound_i32(nbr_i, cnt_i, i);
  const int u_off_i = u_row_off[bi];

  int* dst_u = ee_nbr_to_upair + bi * ee_nbr_cap;
  int* dst_rev = (ee_nbr_rev_slot != nullptr) ? (ee_nbr_rev_slot + bi * ee_nbr_cap) : nullptr;
  std::uint32_t* up_b = ee_upair_ab + b * ee_upair_cap;

  for (int s = lane; s < cnt_i; s += 32) {
    const int j = nbr_i[s];
    const std::size_t bj = b * ne + static_cast<std::size_t>(j);
    const int cnt_j = ee_nbr_cnt[bj];
    const int* nbr_j = ee_nbr_idx + bj * ee_nbr_cap;
    if (i < j) {
      const int u = u_off_i + (s - split_i);
      if (u >= 0 && u < static_cast<int>(ee_upair_cap)) {
        up_b[u] = (static_cast<std::uint32_t>(i) << 16) | static_cast<std::uint32_t>(j);
        dst_u[s] = u;
      } else {
        dst_u[s] = -1;
      }
      if (dst_rev != nullptr) {
        dst_rev[s] = fir_math::binary_search_i32(nbr_j, cnt_j, i);
      }
    } else {
      const int s_rev = fir_math::binary_search_i32(nbr_j, cnt_j, i);
      if (s_rev >= 0) {
        const int split_j = fir_math::lower_bound_i32(nbr_j, cnt_j, j);
        const int u = u_row_off[bj] + (s_rev - split_j);
        dst_u[s] = (u >= 0 && u < static_cast<int>(ee_upair_cap)) ? u : -1;
      } else {
        dst_u[s] = -1;
      }
      if (dst_rev != nullptr)
        dst_rev[s] = s_rev;
    }
  }
}

template <typename T>
__global__ void build_en_fixed_cap_nbrs_kernel(std::size_t B_c,
                                               std::size_t ne,
                                               std::size_t na,
                                               std::size_t en_nbr_cap,
                                               T en_cutoff,
                                               const T* __restrict__ d_R,
                                               const T* __restrict__ d_atoms,
                                               int* __restrict__ en_nbr_cnt,
                                               int* __restrict__ en_nbr_idx,
                                               int* __restrict__ d_overflow_flag) {
  const std::size_t bi = (static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  if (bi >= B_c * ne)
    return;

  const T* ri = d_R + bi * 3;
  const T rix = ri[0], riy = ri[1], riz = ri[2];
  int* dst_idx = (en_nbr_cap > 0) ? (en_nbr_idx + bi * en_nbr_cap) : nullptr;

  int cnt = 0;
  bool overflow = false;
  for (std::size_t m0 = 0; m0 < na; m0 += 32) {
    const std::size_t m = m0 + static_cast<std::size_t>(lane);
    bool act = false;
    if (m < na) {
      const T* am = d_atoms + m * 3;
      const T ux = rix - am[0];
      const T uy = riy - am[1];
      const T uz = riz - am[2];
      const T u = ux * ux + uy * uy + uz * uz;
      act = fir_math::is_within_cutoff_u<T>(u, en_cutoff);
    }
    const unsigned int mask = __ballot_sync(fir_math::kFullMask, act);
    const int rank = __popc(mask & ((1u << lane) - 1u));
    if (act) {
      const int pos = cnt + rank;
      if (pos < static_cast<int>(en_nbr_cap)) {
        dst_idx[pos] = static_cast<int>(m);
      } else {
        overflow = true;
      }
    }
    cnt += __popc(mask);
  }
  if (cnt > static_cast<int>(en_nbr_cap))
    overflow = true;
  if (__any_sync(fir_math::kFullMask, overflow)) {
    if (lane == 0)
      atomicOr(d_overflow_flag, 1);
  }
  if (lane == 0) {
    en_nbr_cnt[bi] = (cnt < static_cast<int>(en_nbr_cap)) ? cnt : static_cast<int>(en_nbr_cap);
  }
}

template <typename T>
__global__ void count_sep_jas_u_rows_kernel(std::size_t B_c,
                                            std::size_t ne,
                                            T jas_cutoff,
                                            const T* __restrict__ d_R,
                                            int* __restrict__ u_row_cnt) {
  const std::size_t bi = (static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  if (bi >= B_c * ne)
    return;
  const std::size_t b = bi / ne;
  const std::size_t i = bi % ne;
  const T* ri = d_R + bi * 3;
  const T rix = ri[0], riy = ri[1], riz = ri[2];

  int u_cnt = 0;
  for (std::size_t j = i + 1 + static_cast<std::size_t>(lane); j < ne; j += 32) {
    const T* rj = d_R + (b * ne + j) * 3;
    const T vx = rj[0] - rix, vy = rj[1] - riy, vz = rj[2] - riz;
    if (fir_math::is_within_cutoff_u<T>(vx * vx + vy * vy + vz * vz, jas_cutoff))
      ++u_cnt;
  }
  u_cnt = fir_math::warp_sum<int>(u_cnt);
  if (lane == 0)
    u_row_cnt[bi] = u_cnt;
}

template <typename T>
__global__ void fill_sep_jas_fixed_cap_upairs_kernel(std::size_t B_c,
                                                     std::size_t ne,
                                                     std::size_t jas_upair_cap,
                                                     T jas_cutoff,
                                                     const T* __restrict__ d_R,
                                                     const int* __restrict__ u_row_off,
                                                     std::uint32_t* __restrict__ jas_upair_ab) {
  const std::size_t bi = (static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  if (bi >= B_c * ne || jas_upair_cap == 0)
    return;
  const std::size_t b = bi / ne;
  const std::size_t i = bi % ne;
  const T* ri = d_R + bi * 3;
  const T rix = ri[0], riy = ri[1], riz = ri[2];

  int base = u_row_off[bi];
  std::uint32_t* dst = jas_upair_ab + b * jas_upair_cap;
  for (std::size_t j0 = i + 1; j0 < ne; j0 += 32) {
    const std::size_t j = j0 + static_cast<std::size_t>(lane);
    bool act = false;
    if (j < ne) {
      const T* rj = d_R + (b * ne + j) * 3;
      const T vx = rj[0] - rix, vy = rj[1] - riy, vz = rj[2] - riz;
      act = fir_math::is_within_cutoff_u<T>(vx * vx + vy * vy + vz * vz, jas_cutoff);
    }
    const unsigned int mask = __ballot_sync(fir_math::kFullMask, act);
    const int rank = __popc(mask & ((1u << lane) - 1u));
    if (act) {
      const int u = base + rank;
      if (u < static_cast<int>(jas_upair_cap)) {
        dst[u] = (static_cast<std::uint32_t>(i) << 16) | static_cast<std::uint32_t>(j);
      }
    }
    base += __popc(mask);
  }
}

template <typename T>
inline FixedCapGraphs build_fixed_cap_graphs(CudaContext& ctx,
                                             DeviceArena& arena,
                                             std::size_t B_c,
                                             std::size_t ne,
                                             std::size_t na,
                                             std::size_t ee_nbr_cap,
                                             std::size_t ee_upair_cap,
                                             std::size_t en_nbr_cap,
                                             std::size_t jas_upair_cap,
                                             double ee_cutoff,
                                             double en_cutoff,
                                             double jas_cutoff,
                                             bool need_sep_jas,
                                             bool need_rev_slot,
                                             const T* d_R,
                                             const T* d_atoms,
                                             int* d_overflow_flag) {
  FixedCapGraphs g{};
  g.B_c = B_c;
  g.ne = ne;
  g.na = na;
  g.ee_nbr_cap = ee_nbr_cap;
  g.ee_upair_cap = ee_upair_cap;
  g.en_nbr_cap = en_nbr_cap;
  g.jas_upair_cap = need_sep_jas ? jas_upair_cap : ee_upair_cap;
  g.has_en_cutoff = (en_cutoff > 0.0 && na > 0);
  g.has_sep_jas = need_sep_jas;

  FERMINET_CUDA_CHECK(cudaMemsetAsync(d_overflow_flag, 0, sizeof(int), ctx.stream()));

  g.ee_nbr_cnt = arena.alloc<int>(B_c * ne);
  g.ee_nbr_idx = (ee_nbr_cap > 0) ? arena.alloc<int>(B_c * ne * ee_nbr_cap) : nullptr;
  g.ee_nbr_to_upair = (ee_nbr_cap > 0) ? arena.alloc<int>(B_c * ne * ee_nbr_cap) : nullptr;
  g.ee_nbr_rev_slot = (need_rev_slot && ee_nbr_cap > 0) ? arena.alloc<int>(B_c * ne * ee_nbr_cap) : nullptr;
  g.ee_edge_cnt = arena.alloc<int>(B_c);
  g.ee_upair_ab = (ee_upair_cap > 0) ? arena.alloc<std::uint32_t>(B_c * ee_upair_cap) : nullptr;

  if (g.has_en_cutoff) {
    g.en_nbr_cnt = arena.alloc<int>(B_c * ne);
    g.en_nbr_idx = (en_nbr_cap > 0) ? arena.alloc<int>(B_c * ne * en_nbr_cap) : nullptr;
  }

  if (need_sep_jas) {
    g.jas_edge_cnt = arena.alloc<int>(B_c);
    g.jas_upair_ab = (jas_upair_cap > 0) ? arena.alloc<std::uint32_t>(B_c * jas_upair_cap) : nullptr;
  } else {
    g.jas_edge_cnt = g.ee_edge_cnt;
    g.jas_upair_ab = g.ee_upair_ab;
  }

  const unsigned int warp_blks = static_cast<unsigned int>((B_c * ne * 32 + 127) / 128);
  {
    DeviceArenaScope tmp_scope(arena);
    int* u_row_cnt = arena.alloc<int>(B_c * ne);
    int* u_row_off = arena.alloc<int>(B_c * ne);

    build_ee_fixed_cap_nbrs_kernel<T><<<warp_blks, 128, 0, ctx.stream()>>>(
        B_c, ne, ee_nbr_cap, static_cast<T>(ee_cutoff), d_R, g.ee_nbr_cnt, g.ee_nbr_idx, u_row_cnt, d_overflow_flag);
    FERMINET_CUDA_LAUNCH_CHECK();
    scan_per_walker_u_rows_kernel<<<static_cast<unsigned int>(B_c), 256, 0, ctx.stream()>>>(
        B_c, ne, ee_upair_cap, u_row_cnt, u_row_off, g.ee_edge_cnt, d_overflow_flag);
    FERMINET_CUDA_LAUNCH_CHECK();
    if (ee_nbr_cap > 0) {
      build_ee_fixed_cap_upair_maps_kernel<<<warp_blks, 128, 0, ctx.stream()>>>(
          B_c, ne, ee_nbr_cap, ee_upair_cap, g.ee_nbr_cnt, g.ee_nbr_idx, u_row_off, g.ee_nbr_to_upair,
          g.ee_nbr_rev_slot, g.ee_upair_ab);
      FERMINET_CUDA_LAUNCH_CHECK();
    }

    if (g.has_en_cutoff) {
      build_en_fixed_cap_nbrs_kernel<T>
          <<<warp_blks, 128, 0, ctx.stream()>>>(B_c, ne, na, en_nbr_cap, static_cast<T>(en_cutoff), d_R, d_atoms,
                                                g.en_nbr_cnt, g.en_nbr_idx, d_overflow_flag);
      FERMINET_CUDA_LAUNCH_CHECK();
    }

    if (need_sep_jas) {
      count_sep_jas_u_rows_kernel<T>
          <<<warp_blks, 128, 0, ctx.stream()>>>(B_c, ne, static_cast<T>(jas_cutoff), d_R, u_row_cnt);
      FERMINET_CUDA_LAUNCH_CHECK();
      scan_per_walker_u_rows_kernel<<<static_cast<unsigned int>(B_c), 256, 0, ctx.stream()>>>(
          B_c, ne, jas_upair_cap, u_row_cnt, u_row_off, g.jas_edge_cnt, d_overflow_flag);
      FERMINET_CUDA_LAUNCH_CHECK();
      if (jas_upair_cap > 0) {
        fill_sep_jas_fixed_cap_upairs_kernel<T><<<warp_blks, 128, 0, ctx.stream()>>>(
            B_c, ne, jas_upair_cap, static_cast<T>(jas_cutoff), d_R, u_row_off, g.jas_upair_ab);
        FERMINET_CUDA_LAUNCH_CHECK();
      }
    }
  }
  return g;
}

// =============================================================================
// 3. Exact Un-Capped CSR + Compacted Edge Lists (Zero Dropped Edges!)
// =============================================================================

struct ExactCsrGraphs {
  std::size_t B_c = 0;
  std::size_t ne = 0;
  std::size_t na = 0;

  std::size_t E_dir_total = 0;
  std::size_t E_u_total = 0;
  std::size_t E_en_total = 0;
  std::size_t E_jas_dir_total = 0;
  std::size_t E_jas_u_total = 0;

  std::size_t E_dir_alloc = 0;
  std::size_t E_u_alloc = 0;
  std::size_t E_en_alloc = 0;
  std::size_t E_jas_dir_alloc = 0;
  std::size_t E_jas_u_alloc = 0;

  // Optional precomputed spin-channel directed e-e edge totals (`SIZE_MAX` if not requested),
  // copied in the SINGLE D2H sync inside `build_exact_csr_graphs` so `launch_project_and_fuse_orbital_lr_sparse`
  // needs ZERO extra host synchronizations!
  std::size_t ch0_n_el = 0;
  std::size_t n_nb_ch0 = SIZE_MAX;
  std::size_t n_nb_ch1 = SIZE_MAX;

  std::size_t spin_ch_nb_edges(std::size_t row_off, std::size_t n_el) const noexcept {
    if (row_off == 0 && n_el == ne)
      return E_dir_total;
    if (n_nb_ch0 != SIZE_MAX) {
      if (row_off == 0 && n_el == ch0_n_el)
        return n_nb_ch0;
      if (row_off == ch0_n_el && row_off + n_el == ne)
        return n_nb_ch1;
    }
    return SIZE_MAX;
  }

  bool has_en_cutoff = false;
  bool has_sep_jas = false;

  // e-e CSR:
  std::size_t* ee_row_ptr = nullptr;        // [B_c * ne + 1]
  int* ee_col_idx = nullptr;                // [E_dir_alloc] (j)
  int* ee_edge_w = nullptr;                 // [E_dir_alloc] (b)
  int* ee_edge_src = nullptr;               // [E_dir_alloc] (i)
  std::size_t* ee_rev_edge = nullptr;       // [E_dir_alloc] (p_rev = (j -> i))
  std::size_t* ee_edge_to_upair = nullptr;  // [E_dir_alloc] (u in [0, E_u_total))

  std::size_t* ee_u_row_ptr = nullptr;     // [B_c * ne + 1]
  int* ee_upair_w = nullptr;               // [E_u_alloc] (b)
  std::uint32_t* ee_upair_ab = nullptr;    // [E_u_alloc] ((a<<16)|b_e)
  std::size_t* ee_upair_to_fwd = nullptr;  // [E_u_alloc] (p_fwd = (a -> b_e))

  // e-n CSR (only when has_en_cutoff):
  std::size_t* en_row_ptr = nullptr;  // [B_c * ne + 1]
  int* en_col_idx = nullptr;          // [E_en_alloc] (atom m)
  int* en_edge_bi = nullptr;          // [E_en_alloc] (b * ne + i)

  // Jastrow CSR (aliased to e-e when !has_sep_jas):
  std::size_t* jas_row_ptr = nullptr;
  int* jas_col_idx = nullptr;
  std::size_t* jas_edge_to_upair = nullptr;
  std::size_t* jas_u_row_ptr = nullptr;
  int* jas_upair_w = nullptr;
  std::uint32_t* jas_upair_ab = nullptr;
};

template <typename T>
__global__ void count_ee_csr_kernel(std::size_t B_c,
                                    std::size_t ne,
                                    T cutoff,
                                    const T* __restrict__ d_R,
                                    std::size_t* __restrict__ deg_out,
                                    std::size_t* __restrict__ u_deg_out) {
  const std::size_t bi = (static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  if (bi >= B_c * ne)
    return;
  const std::size_t b = bi / ne;
  const std::size_t i = bi % ne;
  const T* ri = d_R + bi * 3;
  const T rix = ri[0], riy = ri[1], riz = ri[2];

  int d_loc = 0, u_loc = 0;
  for (std::size_t j = static_cast<std::size_t>(lane); j < ne; j += 32) {
    if (j == i)
      continue;
    const T* rj = d_R + (b * ne + j) * 3;
    const T vx = rj[0] - rix, vy = rj[1] - riy, vz = rj[2] - riz;
    if (fir_math::is_within_cutoff_u<T>(vx * vx + vy * vy + vz * vz, cutoff)) {
      ++d_loc;
      if (j > i)
        ++u_loc;
    }
  }
  d_loc = fir_math::warp_sum<int>(d_loc);
  u_loc = fir_math::warp_sum<int>(u_loc);
  if (lane == 0) {
    deg_out[bi] = static_cast<std::size_t>(d_loc);
    u_deg_out[bi] = static_cast<std::size_t>(u_loc);
  }
}

template <typename T>
__global__ void fill_ee_csr_kernel(std::size_t B_c,
                                   std::size_t ne,
                                   T cutoff,
                                   const T* __restrict__ d_R,
                                   const std::size_t* __restrict__ row_ptr,
                                   const std::size_t* __restrict__ u_row_ptr,
                                   int* __restrict__ col_idx,
                                   int* __restrict__ edge_w,
                                   int* __restrict__ edge_src,
                                   std::size_t* __restrict__ edge_to_upair,
                                   int* __restrict__ upair_w,
                                   std::uint32_t* __restrict__ upair_ab,
                                   std::size_t* __restrict__ upair_to_fwd) {
  const std::size_t bi = (static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  if (bi >= B_c * ne)
    return;
  const std::size_t b = bi / ne;
  const std::size_t i = bi % ne;
  const T* ri = d_R + bi * 3;
  const T rix = ri[0], riy = ri[1], riz = ri[2];

  std::size_t p_base = row_ptr[bi];
  std::size_t u_base = u_row_ptr[bi];

  for (std::size_t j0 = 0; j0 < ne; j0 += 32) {
    const std::size_t j = j0 + static_cast<std::size_t>(lane);
    bool act = false;
    if (j < ne && j != i) {
      const T* rj = d_R + (b * ne + j) * 3;
      const T vx = rj[0] - rix, vy = rj[1] - riy, vz = rj[2] - riz;
      act = fir_math::is_within_cutoff_u<T>(vx * vx + vy * vy + vz * vz, cutoff);
    }
    const unsigned int mask = __ballot_sync(fir_math::kFullMask, act);
    const unsigned int u_mask = __ballot_sync(fir_math::kFullMask, act && (j > i));
    const int p_rank = __popc(mask & ((1u << lane) - 1u));
    const int u_rank = __popc(u_mask & ((1u << lane) - 1u));
    if (act) {
      const std::size_t p = p_base + static_cast<std::size_t>(p_rank);
      col_idx[p] = static_cast<int>(j);
      if (edge_w != nullptr)
        edge_w[p] = static_cast<int>(b);
      if (edge_src != nullptr)
        edge_src[p] = static_cast<int>(i);
      if (j > i) {
        const std::size_t u = u_base + static_cast<std::size_t>(u_rank);
        edge_to_upair[p] = u;
        upair_w[u] = static_cast<int>(b);
        upair_ab[u] = (static_cast<std::uint32_t>(i) << 16) | static_cast<std::uint32_t>(j);
        if (upair_to_fwd != nullptr)
          upair_to_fwd[u] = p;
      }
    }
    p_base += static_cast<std::size_t>(__popc(mask));
    u_base += static_cast<std::size_t>(__popc(u_mask));
  }
}

static __global__ void link_ee_csr_rev_and_upair_kernel(std::size_t E_dir_total,
                                                        std::size_t ne,
                                                        const std::size_t* __restrict__ row_ptr,
                                                        const int* __restrict__ col_idx,
                                                        const int* __restrict__ edge_w,
                                                        const int* __restrict__ edge_src,
                                                        std::size_t* __restrict__ rev_edge,
                                                        std::size_t* __restrict__ edge_to_upair) {
  const std::size_t p = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (p >= E_dir_total)
    return;

  const int b = edge_w[p];
  const int i = edge_src[p];
  const int j = col_idx[p];
  const std::size_t bj = static_cast<std::size_t>(b) * ne + static_cast<std::size_t>(j);
  const std::size_t r0 = row_ptr[bj];
  const int deg_j = static_cast<int>(row_ptr[bj + 1] - r0);
  const int pos = fir_math::binary_search_i32(col_idx + r0, deg_j, i);
  const std::size_t p_rev = r0 + static_cast<std::size_t>(pos);
  if (rev_edge != nullptr)
    rev_edge[p] = p_rev;
  if (i > j && edge_to_upair != nullptr) {
    // `p_rev = (j -> i)` has `j < i` and was already written in `fill_ee_csr_kernel`!
    edge_to_upair[p] = edge_to_upair[p_rev];
  }
}

template <typename T>
__global__ void count_en_csr_kernel(std::size_t B_c,
                                    std::size_t ne,
                                    std::size_t na,
                                    T en_cutoff,
                                    const T* __restrict__ d_R,
                                    const T* __restrict__ d_atoms,
                                    std::size_t* __restrict__ deg_out) {
  const std::size_t bi = (static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  if (bi >= B_c * ne)
    return;
  const T* ri = d_R + bi * 3;
  const T rix = ri[0], riy = ri[1], riz = ri[2];

  int cnt = 0;
  for (std::size_t m = static_cast<std::size_t>(lane); m < na; m += 32) {
    const T* am = d_atoms + m * 3;
    const T ux = rix - am[0], uy = riy - am[1], uz = riz - am[2];
    if (fir_math::is_within_cutoff_u<T>(ux * ux + uy * uy + uz * uz, en_cutoff))
      ++cnt;
  }
  cnt = fir_math::warp_sum<int>(cnt);
  if (lane == 0)
    deg_out[bi] = static_cast<std::size_t>(cnt);
}

template <typename T>
__global__ void fill_en_csr_kernel(std::size_t B_c,
                                   std::size_t ne,
                                   std::size_t na,
                                   T en_cutoff,
                                   const T* __restrict__ d_R,
                                   const T* __restrict__ d_atoms,
                                   const std::size_t* __restrict__ en_row_ptr,
                                   int* __restrict__ en_col_idx,
                                   int* __restrict__ en_edge_bi) {
  const std::size_t bi = (static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  if (bi >= B_c * ne)
    return;
  const T* ri = d_R + bi * 3;
  const T rix = ri[0], riy = ri[1], riz = ri[2];
  std::size_t base = en_row_ptr[bi];

  for (std::size_t m0 = 0; m0 < na; m0 += 32) {
    const std::size_t m = m0 + static_cast<std::size_t>(lane);
    bool act = false;
    if (m < na) {
      const T* am = d_atoms + m * 3;
      const T ux = rix - am[0], uy = riy - am[1], uz = riz - am[2];
      act = fir_math::is_within_cutoff_u<T>(ux * ux + uy * uy + uz * uz, en_cutoff);
    }
    const unsigned int mask = __ballot_sync(fir_math::kFullMask, act);
    const int rank = __popc(mask & ((1u << lane) - 1u));
    if (act) {
      const std::size_t p = base + static_cast<std::size_t>(rank);
      en_col_idx[p] = static_cast<int>(m);
      en_edge_bi[p] = static_cast<int>(bi);
    }
    base += static_cast<std::size_t>(__popc(mask));
  }
}

template <typename T>
__global__ void probe_max_ee_caps_kernel(std::size_t B_probe,
                                         std::size_t ne,
                                         T cutoff,
                                         const T* __restrict__ d_R,
                                         int* __restrict__ d_walker_upairs,
                                         int* __restrict__ d_max_deg) {
  const std::size_t bi = (static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  if (bi >= B_probe * ne)
    return;

  const std::size_t b = bi / ne;
  const std::size_t i = bi % ne;
  const T* ri = d_R + bi * 3;
  const T* Rb = d_R + b * ne * 3;

  int deg = 0;
  int udeg = 0;
  for (std::size_t j = static_cast<std::size_t>(lane); j < ne; j += 32) {
    if (j == i)
      continue;
    const T* rj = Rb + j * 3;
    const T dx = rj[0] - ri[0], dy = rj[1] - ri[1], dz = rj[2] - ri[2];
    const T u = dx * dx + dy * dy + dz * dz;
    if (fir_math::is_within_cutoff_u<T>(u, cutoff)) {
      ++deg;
      if (j > i)
        ++udeg;
    }
  }
  deg = fir_math::warp_sum<int>(deg);
  udeg = fir_math::warp_sum<int>(udeg);
  if (lane == 0) {
    if (d_max_deg != nullptr && deg > 0)
      atomicMax(d_max_deg, deg);
    if (d_walker_upairs != nullptr && udeg > 0)
      atomicAdd(&d_walker_upairs[b], udeg);
  }
}

template <typename T>
__global__ void probe_max_en_caps_kernel(std::size_t B_probe,
                                         std::size_t ne,
                                         std::size_t na,
                                         T cutoff,
                                         const T* __restrict__ d_R,
                                         const T* __restrict__ d_atoms,
                                         int* __restrict__ d_max_deg) {
  const std::size_t bi = (static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  if (bi >= B_probe * ne)
    return;

  const T* ri = d_R + bi * 3;
  int deg = 0;
  for (std::size_t m = static_cast<std::size_t>(lane); m < na; m += 32) {
    const T* am = d_atoms + m * 3;
    const T dx = ri[0] - am[0], dy = ri[1] - am[1], dz = ri[2] - am[2];
    const T u = dx * dx + dy * dy + dz * dz;
    if (fir_math::is_within_cutoff_u<T>(u, cutoff))
      ++deg;
  }
  deg = fir_math::warp_sum<int>(deg);
  if (lane == 0 && deg > 0)
    atomicMax(d_max_deg, deg);
}

static __global__ void reduce_walker_max_kernel(std::size_t n,
                                                const int* __restrict__ src,
                                                int* __restrict__ d_max_out) {
  const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n && src[i] > 0)
    atomicMax(d_max_out, src[i]);
}

struct ProbedGraphMax {
  std::size_t max_ee_deg = 0;
  std::size_t max_ee_upairs = 0;
  std::size_t max_en_deg = 0;
  std::size_t max_jas_upairs = 0;
};

template <typename T>
inline ProbedGraphMax probe_max_graph_caps(CudaContext& ctx,
                                           DeviceArena& arena,
                                           std::size_t B_probe,
                                           std::size_t ne,
                                           std::size_t na,
                                           double ee_cutoff,
                                           double en_cutoff,
                                           double jas_cutoff,
                                           bool need_sep_jas,
                                           const T* d_R,
                                           const T* d_atoms) {
  ProbedGraphMax out{};
  if (B_probe == 0 || ne == 0)
    return out;
  DeviceArenaScope scope(arena);
  const std::size_t bn = B_probe * ne;
  const unsigned int warp_blks = static_cast<unsigned int>((bn * 32 + 127) / 128);
  int* d_max = arena.alloc<int>(4);
  int* d_w_u = arena.alloc<int>(B_probe);
  FERMINET_CUDA_CHECK(cudaMemsetAsync(d_max, 0, 4 * sizeof(int), ctx.stream()));
  FERMINET_CUDA_CHECK(cudaMemsetAsync(d_w_u, 0, B_probe * sizeof(int), ctx.stream()));

  if (ne > 1) {
    probe_max_ee_caps_kernel<T>
        <<<warp_blks, 128, 0, ctx.stream()>>>(B_probe, ne, static_cast<T>(ee_cutoff), d_R, d_w_u, d_max + 0);
    FERMINET_CUDA_LAUNCH_CHECK();
    reduce_walker_max_kernel<<<static_cast<unsigned int>((B_probe + 255) / 256), 256, 0, ctx.stream()>>>(B_probe, d_w_u,
                                                                                                         d_max + 1);
    FERMINET_CUDA_LAUNCH_CHECK();
  }
  if (en_cutoff > 0.0 && na > 0) {
    probe_max_en_caps_kernel<T>
        <<<warp_blks, 128, 0, ctx.stream()>>>(B_probe, ne, na, static_cast<T>(en_cutoff), d_R, d_atoms, d_max + 2);
    FERMINET_CUDA_LAUNCH_CHECK();
  }
  if (need_sep_jas && ne > 1) {
    FERMINET_CUDA_CHECK(cudaMemsetAsync(d_w_u, 0, B_probe * sizeof(int), ctx.stream()));
    probe_max_ee_caps_kernel<T>
        <<<warp_blks, 128, 0, ctx.stream()>>>(B_probe, ne, static_cast<T>(jas_cutoff), d_R, d_w_u, nullptr);
    FERMINET_CUDA_LAUNCH_CHECK();
    reduce_walker_max_kernel<<<static_cast<unsigned int>((B_probe + 255) / 256), 256, 0, ctx.stream()>>>(B_probe, d_w_u,
                                                                                                         d_max + 3);
    FERMINET_CUDA_LAUNCH_CHECK();
  }
  int* h_max = ctx.staging_ptr<int>(4);
  FERMINET_CUDA_CHECK(cudaMemcpyAsync(h_max, d_max, 4 * sizeof(int), cudaMemcpyDeviceToHost, ctx.stream()));
  ctx.synchronize();
  out.max_ee_deg = static_cast<std::size_t>(std::max(0, h_max[0]));
  out.max_ee_upairs = static_cast<std::size_t>(std::max(0, h_max[1]));
  out.max_en_deg = static_cast<std::size_t>(std::max(0, h_max[2]));
  out.max_jas_upairs = need_sep_jas ? static_cast<std::size_t>(std::max(0, h_max[3])) : out.max_ee_upairs;
  return out;
}

static __global__ void sum_spin_ch_ee_edges_kernel(std::size_t B_c,
                                                   std::size_t ne,
                                                   std::size_t ch0_n_el,
                                                   const std::size_t* __restrict__ ee_row_ptr,
                                                   std::size_t* __restrict__ d_tot_ch0,
                                                   std::size_t* __restrict__ d_tot_ch1) {
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int wid = tid >> 5;
  std::size_t s0 = 0;
  std::size_t s1 = 0;
  for (std::size_t b = static_cast<std::size_t>(tid); b < B_c; b += 256) {
    const std::size_t r0 = ee_row_ptr[b * ne];
    const std::size_t rm = ee_row_ptr[b * ne + ch0_n_el];
    const std::size_t r1 = ee_row_ptr[(b + 1) * ne];
    s0 += (rm - r0);
    s1 += (r1 - rm);
  }
  s0 = fir_math::warp_sum<std::size_t>(s0);
  s1 = fir_math::warp_sum<std::size_t>(s1);
  __shared__ std::size_t sh0[8];
  __shared__ std::size_t sh1[8];
  if (lane == 0) {
    sh0[wid] = s0;
    sh1[wid] = s1;
  }
  __syncthreads();
  if (tid == 0) {
    std::size_t tot0 = 0, tot1 = 0;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
      tot0 += sh0[w];
      tot1 += sh1[w];
    }
    *d_tot_ch0 = tot0;
    *d_tot_ch1 = tot1;
  }
}

template <typename T>
inline ExactCsrGraphs build_exact_csr_graphs(CudaContext& ctx,
                                             DeviceArena& arena,
                                             std::size_t B_c,
                                             std::size_t ne,
                                             std::size_t na,
                                             std::size_t ee_nbr_cap,
                                             std::size_t ee_upair_cap,
                                             std::size_t en_nbr_cap,
                                             std::size_t jas_upair_cap,
                                             double ee_cutoff,
                                             double en_cutoff,
                                             double jas_cutoff,
                                             bool need_sep_jas,
                                             const T* d_R,
                                             const T* d_atoms,
                                             bool probe_worst_case = false,
                                             std::size_t ch0_n_el = SIZE_MAX) {
  ExactCsrGraphs g{};
  g.B_c = B_c;
  g.ne = ne;
  g.na = na;
  g.has_en_cutoff = (en_cutoff > 0.0 && na > 0);
  g.has_sep_jas = need_sep_jas;

  const std::size_t bn = B_c * ne;
  const unsigned int warp_blks = static_cast<unsigned int>((bn * 32 + 127) / 128);
  const bool compute_ch_split = (ch0_n_el != SIZE_MAX && ch0_n_el > 0 && ch0_n_el < ne && B_c > 0);

  g.ee_row_ptr = arena.alloc<std::size_t>(bn + 1);
  g.ee_u_row_ptr = arena.alloc<std::size_t>(bn + 1);
  if (g.has_en_cutoff) {
    g.en_row_ptr = arena.alloc<std::size_t>(bn + 1);
  }
  if (need_sep_jas) {
    g.jas_row_ptr = arena.alloc<std::size_t>(bn + 1);
    g.jas_u_row_ptr = arena.alloc<std::size_t>(bn + 1);
  }

  std::size_t* d_totals = nullptr;
  {
    DeviceArenaScope count_scope(arena);
    std::size_t* d_deg = arena.alloc<std::size_t>(bn);
    std::size_t* d_udeg = arena.alloc<std::size_t>(bn);
    d_totals = arena.alloc<std::size_t>(7);
    FERMINET_CUDA_CHECK(cudaMemsetAsync(d_totals, 0, 7 * sizeof(std::size_t), ctx.stream()));

    count_ee_csr_kernel<T><<<warp_blks, 128, 0, ctx.stream()>>>(B_c, ne, static_cast<T>(ee_cutoff), d_R, d_deg, d_udeg);
    FERMINET_CUDA_LAUNCH_CHECK();
    exclusive_scan_size_t(ctx, arena, d_deg, g.ee_row_ptr, bn, d_totals + 0);
    exclusive_scan_size_t(ctx, arena, d_udeg, g.ee_u_row_ptr, bn, d_totals + 1);
    if (compute_ch_split) {
      sum_spin_ch_ee_edges_kernel<<<1, 256, 0, ctx.stream()>>>(B_c, ne, ch0_n_el, g.ee_row_ptr, d_totals + 5,
                                                               d_totals + 6);
      FERMINET_CUDA_LAUNCH_CHECK();
    }

    if (g.has_en_cutoff) {
      count_en_csr_kernel<T>
          <<<warp_blks, 128, 0, ctx.stream()>>>(B_c, ne, na, static_cast<T>(en_cutoff), d_R, d_atoms, d_deg);
      FERMINET_CUDA_LAUNCH_CHECK();
      exclusive_scan_size_t(ctx, arena, d_deg, g.en_row_ptr, bn, d_totals + 2);
    }

    if (need_sep_jas) {
      count_ee_csr_kernel<T>
          <<<warp_blks, 128, 0, ctx.stream()>>>(B_c, ne, static_cast<T>(jas_cutoff), d_R, d_deg, d_udeg);
      FERMINET_CUDA_LAUNCH_CHECK();
      exclusive_scan_size_t(ctx, arena, d_deg, g.jas_row_ptr, bn, d_totals + 3);
      exclusive_scan_size_t(ctx, arena, d_udeg, g.jas_u_row_ptr, bn, d_totals + 4);
    }

    std::size_t* h_totals = ctx.staging_ptr<std::size_t>(7);
    FERMINET_CUDA_CHECK(
        cudaMemcpyAsync(h_totals, d_totals, 7 * sizeof(std::size_t), cudaMemcpyDeviceToHost, ctx.stream()));
    ctx.synchronize();
    g.E_dir_total = h_totals[0];
    g.E_u_total = h_totals[1];
    g.E_en_total = g.has_en_cutoff ? h_totals[2] : (bn * na);
    g.E_jas_dir_total = need_sep_jas ? h_totals[3] : g.E_dir_total;
    g.E_jas_u_total = need_sep_jas ? h_totals[4] : g.E_u_total;
    if (ch0_n_el != SIZE_MAX && ch0_n_el <= ne) {
      g.ch0_n_el = ch0_n_el;
      if (ch0_n_el == 0) {
        g.n_nb_ch0 = 0;
        g.n_nb_ch1 = g.E_dir_total;
      } else if (ch0_n_el == ne) {
        g.n_nb_ch0 = g.E_dir_total;
        g.n_nb_ch1 = 0;
      } else {
        g.n_nb_ch0 = h_totals[5];
        g.n_nb_ch1 = h_totals[6];
      }
    }
  }

  // Exact edge-count allocation on all normal chunks; modest 2x headroom ONLY during walker-0
  // (`B_c == 1`) calibration so empty walker 0 still yields a safe `walker_bytes_` estimate without
  // bloating full-batch sparse buffers by `ee_nbr_cap / avg_deg`!
  if (probe_worst_case) {
    const std::size_t probe_ee_deg = std::min<std::size_t>(
        ee_nbr_cap, std::max<std::size_t>(16, (2 * g.E_dir_total) / std::max<std::size_t>(1, bn) + 4));
    const std::size_t probe_ee_u = std::min<std::size_t>(
        ee_upair_cap, std::max<std::size_t>(16, (2 * g.E_u_total) / std::max<std::size_t>(1, B_c) + ne));
    const std::size_t probe_en_deg = std::min<std::size_t>(
        en_nbr_cap, std::max<std::size_t>(16, (2 * g.E_en_total) / std::max<std::size_t>(1, bn) + 4));
    const std::size_t probe_jas_u = std::min<std::size_t>(
        jas_upair_cap, std::max<std::size_t>(16, (2 * g.E_jas_u_total) / std::max<std::size_t>(1, B_c) + ne));
    g.E_dir_alloc = std::max<std::size_t>(g.E_dir_total, bn * probe_ee_deg);
    g.E_u_alloc = std::max<std::size_t>(g.E_u_total, B_c * probe_ee_u);
    g.E_en_alloc = g.has_en_cutoff ? std::max<std::size_t>(g.E_en_total, bn * probe_en_deg) : (bn * na);
    g.E_jas_dir_alloc = need_sep_jas ? std::max<std::size_t>(g.E_jas_dir_total, B_c * 2 * probe_jas_u) : g.E_dir_alloc;
    g.E_jas_u_alloc = need_sep_jas ? std::max<std::size_t>(g.E_jas_u_total, B_c * probe_jas_u) : g.E_u_alloc;
  } else {
    g.E_dir_alloc = g.E_dir_total;
    g.E_u_alloc = g.E_u_total;
    g.E_en_alloc = g.E_en_total;
    g.E_jas_dir_alloc = g.E_jas_dir_total;
    g.E_jas_u_alloc = g.E_jas_u_total;
  }

  if (g.E_dir_alloc > 0) {
    g.ee_col_idx = arena.alloc<int>(g.E_dir_alloc);
    g.ee_edge_w = arena.alloc<int>(g.E_dir_alloc);
    g.ee_edge_src = arena.alloc<int>(g.E_dir_alloc);
    g.ee_rev_edge = arena.alloc<std::size_t>(g.E_dir_alloc);
    g.ee_edge_to_upair = arena.alloc<std::size_t>(g.E_dir_alloc);
  }
  if (g.E_u_alloc > 0) {
    g.ee_upair_w = arena.alloc<int>(g.E_u_alloc);
    g.ee_upair_ab = arena.alloc<std::uint32_t>(g.E_u_alloc);
    g.ee_upair_to_fwd = arena.alloc<std::size_t>(g.E_u_alloc);
  }
  if (g.E_dir_total > 0) {
    fill_ee_csr_kernel<T><<<warp_blks, 128, 0, ctx.stream()>>>(
        B_c, ne, static_cast<T>(ee_cutoff), d_R, g.ee_row_ptr, g.ee_u_row_ptr, g.ee_col_idx, g.ee_edge_w, g.ee_edge_src,
        g.ee_edge_to_upair, g.ee_upair_w, g.ee_upair_ab, g.ee_upair_to_fwd);
    FERMINET_CUDA_LAUNCH_CHECK();
    link_ee_csr_rev_and_upair_kernel<<<static_cast<unsigned int>((g.E_dir_total + 255) / 256), 256, 0, ctx.stream()>>>(
        g.E_dir_total, ne, g.ee_row_ptr, g.ee_col_idx, g.ee_edge_w, g.ee_edge_src, g.ee_rev_edge, g.ee_edge_to_upair);
    FERMINET_CUDA_LAUNCH_CHECK();
  }

  if (g.has_en_cutoff) {
    if (g.E_en_alloc > 0) {
      g.en_col_idx = arena.alloc<int>(g.E_en_alloc);
      g.en_edge_bi = arena.alloc<int>(g.E_en_alloc);
    }
    if (g.E_en_total > 0) {
      fill_en_csr_kernel<T><<<warp_blks, 128, 0, ctx.stream()>>>(B_c, ne, na, static_cast<T>(en_cutoff), d_R, d_atoms,
                                                                 g.en_row_ptr, g.en_col_idx, g.en_edge_bi);
      FERMINET_CUDA_LAUNCH_CHECK();
    }
  }

  if (need_sep_jas) {
    if (g.E_jas_dir_alloc > 0) {
      g.jas_col_idx = arena.alloc<int>(g.E_jas_dir_alloc);
      g.jas_edge_to_upair = arena.alloc<std::size_t>(g.E_jas_dir_alloc);
    }
    if (g.E_jas_u_alloc > 0) {
      g.jas_upair_w = arena.alloc<int>(g.E_jas_u_alloc);
      g.jas_upair_ab = arena.alloc<std::uint32_t>(g.E_jas_u_alloc);
    }
    if (g.E_jas_dir_total > 0) {
      DeviceArenaScope jtmp_scope(arena);
      int* jas_ew = arena.alloc<int>(g.E_jas_dir_alloc);
      int* jas_es = arena.alloc<int>(g.E_jas_dir_alloc);
      fill_ee_csr_kernel<T><<<warp_blks, 128, 0, ctx.stream()>>>(
          B_c, ne, static_cast<T>(jas_cutoff), d_R, g.jas_row_ptr, g.jas_u_row_ptr, g.jas_col_idx, jas_ew, jas_es,
          g.jas_edge_to_upair, g.jas_upair_w, g.jas_upair_ab, nullptr);
      FERMINET_CUDA_LAUNCH_CHECK();
      link_ee_csr_rev_and_upair_kernel<<<static_cast<unsigned int>((g.E_jas_dir_total + 255) / 256), 256, 0,
                                         ctx.stream()>>>(g.E_jas_dir_total, ne, g.jas_row_ptr, g.jas_col_idx, jas_ew,
                                                         jas_es, nullptr, g.jas_edge_to_upair);
      FERMINET_CUDA_LAUNCH_CHECK();
    }
  } else {
    g.jas_row_ptr = g.ee_row_ptr;
    g.jas_col_idx = g.ee_col_idx;
    g.jas_edge_to_upair = g.ee_edge_to_upair;
    g.jas_u_row_ptr = g.ee_u_row_ptr;
    g.jas_upair_w = g.ee_upair_w;
    g.jas_upair_ab = g.ee_upair_ab;
  }

  return g;
}

// =============================================================================
// 4. Sparse & Dense 1e Features + `layers/embed` (Primal, 5p Jet, ValGrad, VJP+KFAC)
// =============================================================================

/// Build raw `ae [B_c*ne*na*3]` and `r_ae [B_c*ne*na]` for global envelopes (`na > 0`).
template <typename T>
__global__ void build_raw_ae_kernel(std::size_t B_c,
                                    std::size_t ne,
                                    std::size_t na,
                                    const T* __restrict__ d_R,
                                    const T* __restrict__ d_atoms,
                                    T* __restrict__ ae_out,
                                    T* __restrict__ r_ae_out) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= B_c * ne * na)
    return;
  const std::size_t m = idx % na;
  const std::size_t bi = idx / na;
  const T* ri = d_R + bi * 3;
  const T* am = d_atoms + m * 3;
  const T ux = ri[0] - am[0];
  const T uy = ri[1] - am[1];
  const T uz = ri[2] - am[2];
  if (ae_out != nullptr) {
    ae_out[idx * 3 + 0] = ux;
    ae_out[idx * 3 + 1] = uy;
    ae_out[idx * 3 + 2] = uz;
  }
  if (r_ae_out != nullptr) {
    r_ae_out[idx] = fir_math::sqrt_t(ux * ux + uy * uy + uz * uz);
  }
}

/// Build local 5-plane `ae_loc_5p` (`[B_c*ne, 5, na, 3]`, optional) and `rae_loc_5p` (`[B_c*ne, 5, na, 1]`).
template <typename T>
__global__ void build_ae_rae_loc_5p_kernel(std::size_t B_c,
                                           std::size_t ne,
                                           std::size_t na,
                                           const T* __restrict__ d_R,
                                           const T* __restrict__ d_atoms,
                                           const T* __restrict__ d_metric,
                                           DeviceJetView<T> ae_loc_5p,
                                           DeviceJetView<T> rae_loc_5p,
                                           T* __restrict__ d_ae_raw = nullptr,
                                           T* __restrict__ d_rae_raw = nullptr) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= B_c * ne * na)
    return;
  const std::size_t m = idx % na;
  const std::size_t bi = idx / na;
  const T* ri = d_R + bi * 3;
  const T* am = d_atoms + m * 3;
  const T u_val[3] = {ri[0] - am[0], ri[1] - am[1], ri[2] - am[2]};
  T u_grad[3][3];
  if (!d_metric) {
#pragma unroll
    for (int d = 0; d < 3; ++d) {
#pragma unroll
      for (int a = 0; a < 3; ++a)
        u_grad[d][a] = (d == a) ? T(1) : T(0);
    }
  } else {
    const T* Li = d_metric + bi * 9;
#pragma unroll
    for (int d = 0; d < 3; ++d) {
#pragma unroll
      for (int a = 0; a < 3; ++a)
        u_grad[d][a] = Li[a * 3 + d];
    }
  }

  const T r2 = u_val[0] * u_val[0] + u_val[1] * u_val[1] + u_val[2] * u_val[2];
  const T r = fir_math::sqrt_t(r2);
  T r_grad[3]{T(0), T(0), T(0)};
  T r_lap = T(0);
  constexpr T kTiny = std::is_same_v<T, float> ? static_cast<T>(1e-30f) : static_cast<T>(1e-30);
  if (r > kTiny) {
    const T inv_r = T(1) / r;
    T gu_frob2 = T(0), gr_n2 = T(0);
#pragma unroll
    for (int d = 0; d < 3; ++d) {
      const T g0 = u_grad[d][0], g1 = u_grad[d][1], g2 = u_grad[d][2];
      gu_frob2 += g0 * g0 + g1 * g1 + g2 * g2;
      const T grd = (u_val[0] * g0 + u_val[1] * g1 + u_val[2] * g2) * inv_r;
      r_grad[d] = grd;
      gr_n2 += grd * grd;
    }
    r_lap = (gu_frob2 - gr_n2) * inv_r;
  }

  if (d_ae_raw != nullptr) {
    d_ae_raw[idx * 3 + 0] = u_val[0];
    d_ae_raw[idx * 3 + 1] = u_val[1];
    d_ae_raw[idx * 3 + 2] = u_val[2];
  }
  if (d_rae_raw != nullptr)
    d_rae_raw[idx] = r;

  if (!ae_loc_5p.empty()) {
    T* aev = ae_loc_5p.val_ptr(bi) + m * 3;
    T* ael = ae_loc_5p.lap_ptr(bi) + m * 3;
#pragma unroll
    for (int a = 0; a < 3; ++a) {
      aev[a] = u_val[a];
      ael[a] = T(0);
#pragma unroll
      for (int d = 0; d < 3; ++d) {
        ae_loc_5p.grad_ptr(bi, static_cast<std::size_t>(d))[m * 3 + a] = u_grad[d][a];
      }
    }
  }
  if (!rae_loc_5p.empty()) {
    rae_loc_5p.val_ptr(bi)[m] = r;
    rae_loc_5p.grad_ptr(bi, 0)[m] = r_grad[0];
    rae_loc_5p.grad_ptr(bi, 1)[m] = r_grad[1];
    rae_loc_5p.grad_ptr(bi, 2)[m] = r_grad[2];
    rae_loc_5p.lap_ptr(bi)[m] = r_lap;
  }
}

/// Dense 1e features (`en_cutoff <= 0`): primal `[B_c*ne, na*d_atom + 1]`.
template <typename T>
__global__ void build_dense_1e_feat_primal_kernel(std::size_t B_c,
                                                  std::size_t ne,
                                                  std::size_t na,
                                                  bool rescale_inputs,
                                                  bool zora_features,
                                                  const T* __restrict__ d_R,
                                                  const T* __restrict__ d_atoms,
                                                  const T* __restrict__ d_spins,
                                                  const T* __restrict__ d_z_scales,
                                                  T* __restrict__ feat_out) {
  const std::size_t bi = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (bi >= B_c * ne)
    return;
  const std::size_t i = bi % ne;
  const std::size_t d_atom = zora_features ? 8 : 4;
  const std::size_t d1_in = na * d_atom;
  const std::size_t d_in = d1_in + 1;

  T* dst = feat_out + bi * d_in;
  dst[d1_in] = d_spins[i];
  const T* ri = d_R + bi * 3;
  for (std::size_t m = 0; m < na; ++m) {
    const T* am = d_atoms + m * 3;
    const T u_val[3] = {ri[0] - am[0], ri[1] - am[1], ri[2] - am[2]};
    const T r = fir_math::sqrt_t(u_val[0] * u_val[0] + u_val[1] * u_val[1] + u_val[2] * u_val[2]);
    T f[8];
    const T zs = (zora_features && d_z_scales != nullptr) ? d_z_scales[m] : T(1);
    fir_math::eval_obc_1e_atom_primal<T>(rescale_inputs, zora_features, zs, u_val, r, f);
    for (std::size_t a = 0; a < d_atom; ++a)
      dst[m * d_atom + a] = f[a];
  }
}

/// Dense 1e features (`en_cutoff <= 0`): 5-plane Jet `[B_c, 5, ne, na*d_atom + 1]`.
template <typename T>
__global__ void build_dense_1e_feat_5p_jet_kernel(std::size_t B_c,
                                                  std::size_t ne,
                                                  std::size_t na,
                                                  bool rescale_inputs,
                                                  bool zora_features,
                                                  const T* __restrict__ d_R,
                                                  const T* __restrict__ d_atoms,
                                                  const T* __restrict__ d_spins,
                                                  const T* __restrict__ d_z_scales,
                                                  const T* __restrict__ d_metric,
                                                  DeviceJetView<T> feat_5p) {
  const std::size_t bi = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (bi >= B_c * ne)
    return;
  const std::size_t b = bi / ne;
  const std::size_t i = bi % ne;
  const std::size_t d_atom = zora_features ? 8 : 4;
  const std::size_t d1_in = na * d_atom;
  const std::size_t d_in = d1_in + 1;

  const std::size_t row_off = i * d_in;
  feat_5p.val_ptr(b)[row_off + d1_in] = d_spins[i];
  feat_5p.grad_ptr(b, 0)[row_off + d1_in] = T(0);
  feat_5p.grad_ptr(b, 1)[row_off + d1_in] = T(0);
  feat_5p.grad_ptr(b, 2)[row_off + d1_in] = T(0);
  feat_5p.lap_ptr(b)[row_off + d1_in] = T(0);

  T u_grad[3][3];
  if (!d_metric) {
#pragma unroll
    for (int d = 0; d < 3; ++d) {
#pragma unroll
      for (int a = 0; a < 3; ++a)
        u_grad[d][a] = (d == a) ? T(1) : T(0);
    }
  } else {
    const T* Li = d_metric + bi * 9;
#pragma unroll
    for (int d = 0; d < 3; ++d) {
#pragma unroll
      for (int a = 0; a < 3; ++a)
        u_grad[d][a] = Li[a * 3 + d];
    }
  }

  const T* ri = d_R + bi * 3;
  for (std::size_t m = 0; m < na; ++m) {
    const T* am = d_atoms + m * 3;
    const T u_val[3] = {ri[0] - am[0], ri[1] - am[1], ri[2] - am[2]};
    T r_v = T(0), r_g[3]{}, r_l = T(0);
    T f5[5][8];
    const T zs = (zora_features && d_z_scales != nullptr) ? d_z_scales[m] : T(1);
    fir_math::eval_obc_1e_atom_5p<T>(rescale_inputs, zora_features, zs, u_val, u_grad, r_v, r_g, r_l, f5);
    for (std::size_t a = 0; a < d_atom; ++a) {
      const std::size_t col = row_off + m * d_atom + a;
      feat_5p.val_ptr(b)[col] = f5[0][a];
      feat_5p.grad_ptr(b, 0)[col] = f5[1][a];
      feat_5p.grad_ptr(b, 1)[col] = f5[2][a];
      feat_5p.grad_ptr(b, 2)[col] = f5[3][a];
      feat_5p.lap_ptr(b)[col] = f5[4][a];
    }
  }
}

/// Sparse e-n active-edge primal (and optional 3-plane grad) feature evaluation for Fixed-Cap tables!
template <typename T>
__global__ void eval_en_feat_fixed_cap_kernel(std::size_t B_c,
                                              std::size_t ne,
                                              std::size_t en_nbr_cap,
                                              bool rescale_inputs,
                                              bool zora_features,
                                              T en_cutoff,
                                              const T* __restrict__ d_R,
                                              const T* __restrict__ d_atoms,
                                              const T* __restrict__ d_z_scales,
                                              const T* __restrict__ d_metric,
                                              const int* __restrict__ en_nbr_cnt,
                                              const int* __restrict__ en_nbr_idx,
                                              T* __restrict__ f_en_out,
                                              T* __restrict__ f_en_grad_out) {
  const std::size_t slot = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (slot >= B_c * ne * en_nbr_cap)
    return;
  const std::size_t bi = slot / en_nbr_cap;
  const int s = static_cast<int>(slot % en_nbr_cap);
  const int d_atom = zora_features ? 8 : 4;
  if (s >= en_nbr_cnt[bi])
    return;

  const int m = en_nbr_idx[slot];
  const T* ri = d_R + bi * 3;
  const T* am = d_atoms + static_cast<std::size_t>(m) * 3;
  const T u_val[3] = {ri[0] - am[0], ri[1] - am[1], ri[2] - am[2]};
  const T zs = (zora_features && d_z_scales != nullptr) ? d_z_scales[m] : T(1);

  if (f_en_grad_out == nullptr) {
    const T u_sq = u_val[0] * u_val[0] + u_val[1] * u_val[1] + u_val[2] * u_val[2];
    T w = T(0), dw = T(0), d2w = T(0);
    fir_math::eval_p4_cutoff_u<T>(u_sq, en_cutoff, w, dw, d2w);
    T f[8];
    fir_math::eval_obc_1e_atom_primal<T>(rescale_inputs, zora_features, zs, u_val, fir_math::sqrt_t(u_sq), f);
    T* dst = f_en_out + slot * static_cast<std::size_t>(d_atom);
    for (int a = 0; a < d_atom; ++a)
      dst[a] = w * f[a];
  } else {
    T u_grad[3][3];
    if (!d_metric) {
#pragma unroll
      for (int d = 0; d < 3; ++d) {
#pragma unroll
        for (int a = 0; a < 3; ++a)
          u_grad[d][a] = (d == a) ? T(1) : T(0);
      }
    } else {
      const T* Li = d_metric + bi * 9;
#pragma unroll
      for (int d = 0; d < 3; ++d) {
#pragma unroll
        for (int a = 0; a < 3; ++a)
          u_grad[d][a] = Li[a * 3 + d];
      }
    }
    T r_v = T(0), r_g[3]{}, r_l = T(0);
    T f5[5][8];
    fir_math::eval_obc_1e_atom_5p<T>(rescale_inputs, zora_features, zs, u_val, u_grad, r_v, r_g, r_l, f5);
    fir_math::apply_1e_cutoff_5p_inplace<T>(d_atom, u_val, u_grad, en_cutoff, f5);
    T* dst_v = f_en_out + slot * static_cast<std::size_t>(d_atom);
    T* dst_g = f_en_grad_out + slot * static_cast<std::size_t>(3 * d_atom);
    for (int a = 0; a < d_atom; ++a) {
      dst_v[a] = f5[0][a];
      dst_g[0 * d_atom + a] = f5[1][a];
      dst_g[1 * d_atom + a] = f5[2][a];
      dst_g[2 * d_atom + a] = f5[3][a];
    }
  }
}

/// Sparse `layers/embed` primal projection `O(B_c * N_e * k_en * d_g)` on Fixed-Cap e-n table!
/// For the standard `d_g == 256` (`blockDim.x == 256`) case, tiles `kTileE` (16 in FP32 / 8 in FP64)
/// electrons per active block with SMEM-cached neighbor features and bitmask-skipped atom tiles,
/// reusing every `W_emb` load `8x-16x` across electrons!
template <typename T>
__global__ void sparse_embed_primal_fixed_cap_kernel(std::size_t B_c,
                                                     std::size_t ne,
                                                     std::size_t en_nbr_cap,
                                                     std::size_t d_atom,
                                                     std::size_t d1_in,
                                                     std::size_t d_g,
                                                     const T* __restrict__ d_spins,
                                                     const int* __restrict__ en_nbr_cnt,
                                                     const int* __restrict__ en_nbr_idx,
                                                     const T* __restrict__ f_en,
                                                     const T* __restrict__ W_emb,
                                                     T* __restrict__ g0_out) {
  const std::size_t bn = B_c * ne;
  if (d_g == 256 && blockDim.x == 256 && gridDim.x == bn && (d_atom == 4 || d_atom == 8)) {
    constexpr int kTileE = std::is_same_v<T, float> ? 16 : 8;
    const std::size_t bx = static_cast<std::size_t>(blockIdx.x);
    if ((bx & static_cast<std::size_t>(kTileE - 1)) != 0u)
      return;
    const std::size_t bi0 = bx;
    const int n_e = (bn - bi0 < static_cast<std::size_t>(kTileE)) ? static_cast<int>(bn - bi0) : kTileE;
    const int tid = static_cast<int>(threadIdx.x);

    const T w_spin = __ldg(W_emb + d1_in * 256u + static_cast<std::size_t>(tid));
    T acc[kTileE];
#pragma unroll
    for (int u = 0; u < kTileE; ++u) {
      acc[u] = (u < n_e) ? (__ldg(d_spins + ((bi0 + static_cast<std::size_t>(u)) % ne)) * w_spin) : T(0);
    }

    if (en_nbr_cap > 0 && d1_in > 0 && en_nbr_idx != nullptr && f_en != nullptr) {
      __shared__ int s_cnt[kTileE];
      __shared__ int s_off[kTileE + 1];
      __shared__ int s_min_m;
      __shared__ int s_max_m;
      __shared__ unsigned int s_act[32];
      __shared__ T s_feat[kTileE][128];

      if (tid < kTileE) {
        s_cnt[tid] = (tid < n_e) ? en_nbr_cnt[bi0 + static_cast<std::size_t>(tid)] : 0;
      }
      if (tid == 0) {
        s_min_m = 0x7fffffff;
        s_max_m = -1;
      }
      __syncthreads();
      if (tid == 0) {
        int acc_o = 0;
        for (int u = 0; u < kTileE; ++u) {
          s_off[u] = acc_o;
          acc_o += s_cnt[u];
        }
        s_off[kTileE] = acc_o;
      }
      __syncthreads();

      const int e_tot = s_off[kTileE];
      if (e_tot > 0) {
        const int atom_tile = (d_atom == 4) ? 32 : 16;
        const int na_i = static_cast<int>(d1_in / d_atom);
        int m_lo = 0;
        int m_hi = na_i - 1;
        if (na_i > atom_tile) {
          int loc_min = 0x7fffffff;
          int loc_max = -1;
          for (int e = tid; e < e_tot; e += 256) {
            int u = 0;
            while (u + 1 < n_e && e >= s_off[u + 1])
              ++u;
            const int s = e - s_off[u];
            const int m = en_nbr_idx[(bi0 + static_cast<std::size_t>(u)) * en_nbr_cap + static_cast<std::size_t>(s)];
            if (m < loc_min)
              loc_min = m;
            if (m > loc_max)
              loc_max = m;
          }
#pragma unroll
          for (int off = 16; off > 0; off >>= 1) {
            const int omin = __shfl_xor_sync(fir_math::kFullMask, loc_min, off);
            const int omax = __shfl_xor_sync(fir_math::kFullMask, loc_max, off);
            if (omin < loc_min)
              loc_min = omin;
            if (omax > loc_max)
              loc_max = omax;
          }
          if ((tid & 31) == 0 && loc_max >= 0) {
            atomicMin(&s_min_m, loc_min);
            atomicMax(&s_max_m, loc_max);
          }
          __syncthreads();
          m_lo = s_min_m;
          m_hi = s_max_m;
        }

        for (int m0 = m_lo; m0 <= m_hi; m0 += atom_tile) {
          const int n_mt = (m_hi - m0 + 1 < atom_tile) ? (m_hi - m0 + 1) : atom_tile;
          if (tid < n_mt)
            s_act[tid] = 0u;
          __syncthreads();

          for (int e = tid; e < e_tot; e += 256) {
            int u = 0;
            while (u + 1 < n_e && e >= s_off[u + 1])
              ++u;
            const std::size_t slot =
                (bi0 + static_cast<std::size_t>(u)) * en_nbr_cap + static_cast<std::size_t>(e - s_off[u]);
            const int m = en_nbr_idx[slot];
            if (m >= m0 && m < m0 + n_mt) {
              const int ml = m - m0;
              const T* fm = f_en + slot * d_atom;
              T* dst = &s_feat[u][ml * static_cast<int>(d_atom)];
              if (d_atom == 4) {
                dst[0] = fm[0];
                dst[1] = fm[1];
                dst[2] = fm[2];
                dst[3] = fm[3];
              } else {
#pragma unroll
                for (int a = 0; a < 8; ++a)
                  dst[a] = fm[a];
              }
              atomicOr(&s_act[ml], 1u << u);
            }
          }
          __syncthreads();

          if (d_atom == 4) {
            for (int ml = 0; ml < n_mt; ++ml) {
              const unsigned int amask = s_act[ml];
              if (amask == 0u)
                continue;
              const T* Wm = W_emb + (static_cast<std::size_t>(m0 + ml) * 4u) * 256u + static_cast<std::size_t>(tid);
              const T w0 = __ldg(Wm + 0u * 256u);
              const T w1 = __ldg(Wm + 1u * 256u);
              const T w2 = __ldg(Wm + 2u * 256u);
              const T w3 = __ldg(Wm + 3u * 256u);
              const int f_off = ml * 4;
#pragma unroll
              for (int u = 0; u < kTileE; ++u) {
                if (amask & (1u << u)) {
                  const T* fm = &s_feat[u][f_off];
                  acc[u] = fir_math::fma_t(
                      fm[0], w0,
                      fir_math::fma_t(fm[1], w1, fir_math::fma_t(fm[2], w2, fir_math::fma_t(fm[3], w3, acc[u]))));
                }
              }
            }
          } else {
            for (int ml = 0; ml < n_mt; ++ml) {
              const unsigned int amask = s_act[ml];
              if (amask == 0u)
                continue;
              const T* Wm = W_emb + (static_cast<std::size_t>(m0 + ml) * 8u) * 256u + static_cast<std::size_t>(tid);
              const int f_off = ml * 8;
#pragma unroll
              for (int a0 = 0; a0 < 8; a0 += 4) {
                const T w0 = __ldg(Wm + static_cast<std::size_t>(a0 + 0) * 256u);
                const T w1 = __ldg(Wm + static_cast<std::size_t>(a0 + 1) * 256u);
                const T w2 = __ldg(Wm + static_cast<std::size_t>(a0 + 2) * 256u);
                const T w3 = __ldg(Wm + static_cast<std::size_t>(a0 + 3) * 256u);
#pragma unroll
                for (int u = 0; u < kTileE; ++u) {
                  if (amask & (1u << u)) {
                    const T* fm = &s_feat[u][f_off + a0];
                    acc[u] = fir_math::fma_t(
                        fm[0], w0,
                        fir_math::fma_t(fm[1], w1, fir_math::fma_t(fm[2], w2, fir_math::fma_t(fm[3], w3, acc[u]))));
                  }
                }
              }
            }
          }
          if (m0 + atom_tile <= m_hi)
            __syncthreads();
        }
      }
    }

#pragma unroll
    for (int u = 0; u < kTileE; ++u) {
      if (u < n_e) {
        g0_out[(bi0 + static_cast<std::size_t>(u)) * 256u + static_cast<std::size_t>(tid)] = acc[u];
      }
    }
    return;
  }

  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= bn * d_g)
    return;
  const std::size_t c = idx % d_g;
  const std::size_t bi = idx / d_g;
  const std::size_t i = bi % ne;

  T acc = d_spins[i] * __ldg(W_emb + d1_in * d_g + c);
  const int cnt = en_nbr_cnt[bi];
  const std::size_t slot0 = bi * en_nbr_cap;
  if (d_atom == 4) {
    for (int s = 0; s < cnt; ++s) {
      const std::size_t slot = slot0 + static_cast<std::size_t>(s);
      const std::size_t m = static_cast<std::size_t>(en_nbr_idx[slot]);
      const T* fm = f_en + (slot << 2);
      const T* Wm = W_emb + (m << 2) * d_g + c;
      acc = fir_math::fma_t(fm[0], __ldg(Wm + 0 * d_g),
                            fir_math::fma_t(fm[1], __ldg(Wm + 1 * d_g),
                                            fir_math::fma_t(fm[2], __ldg(Wm + 2 * d_g),
                                                            fir_math::fma_t(fm[3], __ldg(Wm + 3 * d_g), acc))));
    }
  } else {
    for (int s = 0; s < cnt; ++s) {
      const std::size_t slot = slot0 + static_cast<std::size_t>(s);
      const std::size_t m = static_cast<std::size_t>(en_nbr_idx[slot]);
      const T* fm = f_en + slot * d_atom;
      const T* Wm = W_emb + (m * d_atom) * d_g + c;
      for (std::size_t a = 0; a < d_atom; ++a) {
        acc = fir_math::fma_t(fm[a], __ldg(Wm + a * d_g), acc);
      }
    }
  }
  g0_out[idx] = acc;
}

/// Sparse `layers/embed` 1st-order spatial coord VJP (`val_grad`) on Fixed-Cap e-n table!
/// Swaps the channel reduction to the outside (3 warp reductions total instead of `cnt * d_atom`!),
/// caches `dg_cur` once in registers, and for `d_g == 256` tiles `kTileE` (8 FP32 / 4 FP64)
/// electrons per active block so every `W_emb` load is reused `4x-8x`!
template <typename T>
__global__ void sparse_embed_coord_vjp_fixed_cap_kernel(std::size_t B_c,
                                                        std::size_t ne,
                                                        std::size_t en_nbr_cap,
                                                        std::size_t d_atom,
                                                        std::size_t d_g,
                                                        const int* __restrict__ en_nbr_cnt,
                                                        const int* __restrict__ en_nbr_idx,
                                                        const T* __restrict__ f_en_grad,
                                                        const T* __restrict__ W_emb,
                                                        const T* __restrict__ dg_cur,
                                                        T* __restrict__ grad_r_acc) {
  const std::size_t bn = B_c * ne;
  if (d_g == 256 && blockDim.x == 128 && gridDim.x == ((bn + 3u) >> 2) && (d_atom == 4 || d_atom == 8)) {
    constexpr int kTileE = std::is_same_v<T, float> ? 8 : 4;
    if constexpr (kTileE == 8) {
      if ((blockIdx.x & 1u) != 0u)
        return;
    }
    const std::size_t bi0 = static_cast<std::size_t>(blockIdx.x) * 4u;
    if (bi0 >= bn)
      return;
    const int n_e = (bn - bi0 < static_cast<std::size_t>(kTileE)) ? static_cast<int>(bn - bi0) : kTileE;
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int wid = tid >> 5;

    __shared__ int s_cnt[kTileE];
    __shared__ int s_off[kTileE + 1];
    __shared__ int s_min_m;
    __shared__ int s_max_m;
    __shared__ unsigned int s_act[32];
    __shared__ T s_fg[kTileE][384];
    __shared__ T s_red[kTileE][3][4];

    if (tid < kTileE) {
      s_cnt[tid] = (tid < n_e) ? en_nbr_cnt[bi0 + static_cast<std::size_t>(tid)] : 0;
    }
    if (tid == 0) {
      s_min_m = 0x7fffffff;
      s_max_m = -1;
    }
    __syncthreads();
    if (tid == 0) {
      int acc_o = 0;
      for (int u = 0; u < kTileE; ++u) {
        s_off[u] = acc_o;
        acc_o += s_cnt[u];
      }
      s_off[kTileE] = acc_o;
    }
    __syncthreads();

    const int e_tot = s_off[kTileE];
    if (e_tot == 0 || en_nbr_cap == 0)
      return;

    int loc_min = 0x7fffffff;
    int loc_max = -1;
    for (int e = tid; e < e_tot; e += 128) {
      int u = 0;
      while (u + 1 < n_e && e >= s_off[u + 1])
        ++u;
      const int m =
          en_nbr_idx[(bi0 + static_cast<std::size_t>(u)) * en_nbr_cap + static_cast<std::size_t>(e - s_off[u])];
      if (m < loc_min)
        loc_min = m;
      if (m > loc_max)
        loc_max = m;
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      const int omin = __shfl_xor_sync(fir_math::kFullMask, loc_min, off);
      const int omax = __shfl_xor_sync(fir_math::kFullMask, loc_max, off);
      if (omin < loc_min)
        loc_min = omin;
      if (omax > loc_max)
        loc_max = omax;
    }
    if (lane == 0 && loc_max >= 0) {
      atomicMin(&s_min_m, loc_min);
      atomicMax(&s_max_m, loc_max);
    }
    __syncthreads();

    const int m_lo = s_min_m;
    const int m_hi = s_max_m;
    if (m_hi < 0)
      return;

    const std::size_t c0 = static_cast<std::size_t>(tid);
    const std::size_t c1 = static_cast<std::size_t>(tid + 128);
    T dg0[kTileE], dg1[kTileE];
    T g0[kTileE], g1[kTileE], g2[kTileE];
#pragma unroll
    for (int u = 0; u < kTileE; ++u) {
      if (u < n_e) {
        const T* dg_u = dg_cur + (bi0 + static_cast<std::size_t>(u)) * 256u;
        dg0[u] = __ldg(dg_u + c0);
        dg1[u] = __ldg(dg_u + c1);
      } else {
        dg0[u] = T(0);
        dg1[u] = T(0);
      }
      g0[u] = T(0);
      g1[u] = T(0);
      g2[u] = T(0);
    }

    const int atom_tile = (d_atom == 4) ? 32 : 16;
    const int fg_stride = static_cast<int>(3u * d_atom);
    for (int m0 = m_lo; m0 <= m_hi; m0 += atom_tile) {
      const int n_mt = (m_hi - m0 + 1 < atom_tile) ? (m_hi - m0 + 1) : atom_tile;
      if (tid < n_mt)
        s_act[tid] = 0u;
      __syncthreads();

      for (int e = tid; e < e_tot; e += 128) {
        int u = 0;
        while (u + 1 < n_e && e >= s_off[u + 1])
          ++u;
        const std::size_t slot =
            (bi0 + static_cast<std::size_t>(u)) * en_nbr_cap + static_cast<std::size_t>(e - s_off[u]);
        const int m = en_nbr_idx[slot];
        if (m >= m0 && m < m0 + n_mt) {
          const int ml = m - m0;
          const T* src = f_en_grad + slot * static_cast<std::size_t>(fg_stride);
          T* dst = &s_fg[u][ml * fg_stride];
#pragma unroll
          for (int k = 0; k < 12; ++k)
            dst[k] = src[k];
          if (d_atom == 8) {
#pragma unroll
            for (int k = 12; k < 24; ++k)
              dst[k] = src[k];
          }
          atomicOr(&s_act[ml], 1u << u);
        }
      }
      __syncthreads();

      if (d_atom == 4) {
        for (int ml = 0; ml < n_mt; ++ml) {
          const unsigned int amask = s_act[ml];
          if (amask == 0u)
            continue;
          const T* Wm = W_emb + (static_cast<std::size_t>(m0 + ml) * 4u) * 256u;
          const T w00 = __ldg(Wm + 0u * 256u + c0), w10 = __ldg(Wm + 0u * 256u + c1);
          const T w01 = __ldg(Wm + 1u * 256u + c0), w11 = __ldg(Wm + 1u * 256u + c1);
          const T w02 = __ldg(Wm + 2u * 256u + c0), w12 = __ldg(Wm + 2u * 256u + c1);
          const T w03 = __ldg(Wm + 3u * 256u + c0), w13 = __ldg(Wm + 3u * 256u + c1);
          const int fg_off = ml * 12;
#pragma unroll
          for (int u = 0; u < kTileE; ++u) {
            if (amask & (1u << u)) {
              const T* fg = &s_fg[u][fg_off];
              const T d0 = dg0[u], d1 = dg1[u];
              const T df0 = fir_math::fma_t(d0, w00, d1 * w10);
              const T df1 = fir_math::fma_t(d0, w01, d1 * w11);
              const T df2 = fir_math::fma_t(d0, w02, d1 * w12);
              const T df3 = fir_math::fma_t(d0, w03, d1 * w13);
              g0[u] = fir_math::fma_t(
                  df0, fg[0],
                  fir_math::fma_t(df1, fg[1], fir_math::fma_t(df2, fg[2], fir_math::fma_t(df3, fg[3], g0[u]))));
              g1[u] = fir_math::fma_t(
                  df0, fg[4],
                  fir_math::fma_t(df1, fg[5], fir_math::fma_t(df2, fg[6], fir_math::fma_t(df3, fg[7], g1[u]))));
              g2[u] = fir_math::fma_t(
                  df0, fg[8],
                  fir_math::fma_t(df1, fg[9], fir_math::fma_t(df2, fg[10], fir_math::fma_t(df3, fg[11], g2[u]))));
            }
          }
        }
      } else {
        for (int ml = 0; ml < n_mt; ++ml) {
          const unsigned int amask = s_act[ml];
          if (amask == 0u)
            continue;
          const T* Wm = W_emb + (static_cast<std::size_t>(m0 + ml) * 8u) * 256u;
          const int fg_off = ml * 24;
#pragma unroll
          for (int a0 = 0; a0 < 8; a0 += 4) {
            const T w00 = __ldg(Wm + static_cast<std::size_t>(a0 + 0) * 256u + c0);
            const T w10 = __ldg(Wm + static_cast<std::size_t>(a0 + 0) * 256u + c1);
            const T w01 = __ldg(Wm + static_cast<std::size_t>(a0 + 1) * 256u + c0);
            const T w11 = __ldg(Wm + static_cast<std::size_t>(a0 + 1) * 256u + c1);
            const T w02 = __ldg(Wm + static_cast<std::size_t>(a0 + 2) * 256u + c0);
            const T w12 = __ldg(Wm + static_cast<std::size_t>(a0 + 2) * 256u + c1);
            const T w03 = __ldg(Wm + static_cast<std::size_t>(a0 + 3) * 256u + c0);
            const T w13 = __ldg(Wm + static_cast<std::size_t>(a0 + 3) * 256u + c1);
#pragma unroll
            for (int u = 0; u < kTileE; ++u) {
              if (amask & (1u << u)) {
                const T* fg = &s_fg[u][fg_off + a0];
                const T d0 = dg0[u], d1 = dg1[u];
                const T df0 = fir_math::fma_t(d0, w00, d1 * w10);
                const T df1 = fir_math::fma_t(d0, w01, d1 * w11);
                const T df2 = fir_math::fma_t(d0, w02, d1 * w12);
                const T df3 = fir_math::fma_t(d0, w03, d1 * w13);
                g0[u] = fir_math::fma_t(
                    df0, fg[0],
                    fir_math::fma_t(df1, fg[1], fir_math::fma_t(df2, fg[2], fir_math::fma_t(df3, fg[3], g0[u]))));
                g1[u] = fir_math::fma_t(
                    df0, fg[8],
                    fir_math::fma_t(df1, fg[9], fir_math::fma_t(df2, fg[10], fir_math::fma_t(df3, fg[11], g1[u]))));
                g2[u] = fir_math::fma_t(
                    df0, fg[16],
                    fir_math::fma_t(df1, fg[17], fir_math::fma_t(df2, fg[18], fir_math::fma_t(df3, fg[19], g2[u]))));
              }
            }
          }
        }
      }
      if (m0 + atom_tile <= m_hi)
        __syncthreads();
    }

#pragma unroll
    for (int u = 0; u < kTileE; ++u) {
      if (u < n_e) {
        const T r0 = fir_math::warp_sum<T>(g0[u]);
        const T r1 = fir_math::warp_sum<T>(g1[u]);
        const T r2 = fir_math::warp_sum<T>(g2[u]);
        if (lane == 0) {
          s_red[u][0][wid] = r0;
          s_red[u][1][wid] = r1;
          s_red[u][2][wid] = r2;
        }
      }
    }
    __syncthreads();
    if (tid < n_e * 3) {
      const int u = tid / 3;
      const int d = tid % 3;
      grad_r_acc[(bi0 + static_cast<std::size_t>(u)) * 3u + static_cast<std::size_t>(d)] +=
          (s_red[u][d][0] + s_red[u][d][1]) + (s_red[u][d][2] + s_red[u][d][3]);
    }
    return;
  }

  // General fallback (arbitrary `d_g` / `d_atom`): outer channel tiling + only 3 warp_sums!
  const std::size_t bi = (static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  if (bi >= bn)
    return;

  const int cnt = en_nbr_cnt[bi];
  if (cnt == 0 || en_nbr_cap == 0)
    return;
  const T* dg_i = dg_cur + bi * d_g;
  const std::size_t slot0 = bi * en_nbr_cap;
  T g0 = T(0), g1 = T(0), g2 = T(0);

  for (std::size_t c0 = 0; c0 < d_g; c0 += 256) {
    T dg_reg[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const std::size_t c = c0 + static_cast<std::size_t>(k * 32 + lane);
      dg_reg[k] = (c < d_g) ? __ldg(dg_i + c) : T(0);
    }
    for (int s = 0; s < cnt; ++s) {
      const std::size_t slot = slot0 + static_cast<std::size_t>(s);
      const std::size_t m = static_cast<std::size_t>(en_nbr_idx[slot]);
      const T* fg = f_en_grad + slot * (3 * d_atom);
      const T* Wm = W_emb + (m * d_atom) * d_g;
      for (std::size_t a = 0; a < d_atom; ++a) {
        const T* Wma = Wm + a * d_g;
        T df_loc = T(0);
#pragma unroll
        for (int k = 0; k < 8; ++k) {
          const std::size_t c = c0 + static_cast<std::size_t>(k * 32 + lane);
          if (c < d_g)
            df_loc = fir_math::fma_t(dg_reg[k], __ldg(Wma + c), df_loc);
        }
        g0 = fir_math::fma_t(df_loc, fg[0 * d_atom + a], g0);
        g1 = fir_math::fma_t(df_loc, fg[1 * d_atom + a], g1);
        g2 = fir_math::fma_t(df_loc, fg[2 * d_atom + a], g2);
      }
    }
  }
  g0 = fir_math::warp_sum<T>(g0);
  g1 = fir_math::warp_sum<T>(g1);
  g2 = fir_math::warp_sum<T>(g2);
  if (lane == 0) {
    grad_r_acc[bi * 3 + 0] += g0;
    grad_r_acc[bi * 3 + 1] += g1;
    grad_r_acc[bi * 3 + 2] += g2;
  }
}

/// Sparse e-n active-edge primal / 3-plane / 5-plane features on Exact CSR (`[E_en_total, ...]`).
template <typename T>
__global__ void eval_en_feat_csr_kernel(std::size_t E_en_total,
                                        bool rescale_inputs,
                                        bool zora_features,
                                        T en_cutoff,
                                        const T* __restrict__ d_R,
                                        const T* __restrict__ d_atoms,
                                        const T* __restrict__ d_z_scales,
                                        const T* __restrict__ d_metric,
                                        const int* __restrict__ en_edge_bi,
                                        const int* __restrict__ en_col_idx,
                                        T* __restrict__ f_en_val_out,
                                        T* __restrict__ f_en_grad_out,
                                        T* __restrict__ f_en_lap_out) {
  const std::size_t p = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (p >= E_en_total)
    return;

  const std::size_t bi = static_cast<std::size_t>(en_edge_bi[p]);
  const std::size_t m = static_cast<std::size_t>(en_col_idx[p]);
  const int d_atom = zora_features ? 8 : 4;
  const T* ri = d_R + bi * 3;
  const T* am = d_atoms + m * 3;
  const T u_val[3] = {ri[0] - am[0], ri[1] - am[1], ri[2] - am[2]};
  const T zs = (zora_features && d_z_scales != nullptr) ? d_z_scales[m] : T(1);

  if (f_en_grad_out == nullptr && f_en_lap_out == nullptr) {
    const T u_sq = u_val[0] * u_val[0] + u_val[1] * u_val[1] + u_val[2] * u_val[2];
    T w = T(0), dw = T(0), d2w = T(0);
    fir_math::eval_p4_cutoff_u<T>(u_sq, en_cutoff, w, dw, d2w);
    T f[8];
    fir_math::eval_obc_1e_atom_primal<T>(rescale_inputs, zora_features, zs, u_val, fir_math::sqrt_t(u_sq), f);
    T* dst = f_en_val_out + p * static_cast<std::size_t>(d_atom);
    for (int a = 0; a < d_atom; ++a)
      dst[a] = w * f[a];
    return;
  }

  T u_grad[3][3];
  if (!d_metric) {
#pragma unroll
    for (int d = 0; d < 3; ++d) {
#pragma unroll
      for (int a = 0; a < 3; ++a)
        u_grad[d][a] = (d == a) ? T(1) : T(0);
    }
  } else {
    const T* Li = d_metric + bi * 9;
#pragma unroll
    for (int d = 0; d < 3; ++d) {
#pragma unroll
      for (int a = 0; a < 3; ++a)
        u_grad[d][a] = Li[a * 3 + d];
    }
  }
  T r_v = T(0), r_g[3]{}, r_l = T(0);
  T f5[5][8];
  fir_math::eval_obc_1e_atom_5p<T>(rescale_inputs, zora_features, zs, u_val, u_grad, r_v, r_g, r_l, f5);
  fir_math::apply_1e_cutoff_5p_inplace<T>(d_atom, u_val, u_grad, en_cutoff, f5);
  T* dst_v = f_en_val_out + p * static_cast<std::size_t>(d_atom);
  T* dst_g = f_en_grad_out + p * static_cast<std::size_t>(3 * d_atom);
  T* dst_l = (f_en_lap_out != nullptr) ? (f_en_lap_out + p * static_cast<std::size_t>(d_atom)) : nullptr;
  for (int a = 0; a < d_atom; ++a) {
    dst_v[a] = f5[0][a];
    dst_g[0 * d_atom + a] = f5[1][a];
    dst_g[1 * d_atom + a] = f5[2][a];
    dst_g[2 * d_atom + a] = f5[3][a];
    if (dst_l != nullptr)
      dst_l[a] = f5[4][a];
  }
}

/// Sparse `layers/embed` primal projection on Exact CSR (`O(B_c * N_e * k_en * d_g)`).
/// Uses the same `kTileE` (16 FP32 / 8 FP64) SMEM-tiled `W_emb`-reusing fast path for `d_g == 256`!
template <typename T>
__global__ void sparse_embed_primal_csr_kernel(std::size_t B_c,
                                               std::size_t ne,
                                               std::size_t d_atom,
                                               std::size_t d1_in,
                                               std::size_t d_g,
                                               const T* __restrict__ d_spins,
                                               const std::size_t* __restrict__ en_row_ptr,
                                               const int* __restrict__ en_col_idx,
                                               const T* __restrict__ f_en_val,
                                               const T* __restrict__ W_emb,
                                               T* __restrict__ g0_out) {
  const std::size_t bn = B_c * ne;
  if (d_g == 256 && blockDim.x == 256 && gridDim.x == bn && (d_atom == 4 || d_atom == 8)) {
    constexpr int kTileE = std::is_same_v<T, float> ? 16 : 8;
    const std::size_t bx = static_cast<std::size_t>(blockIdx.x);
    if ((bx & static_cast<std::size_t>(kTileE - 1)) != 0u)
      return;
    const std::size_t bi0 = bx;
    const int n_e = (bn - bi0 < static_cast<std::size_t>(kTileE)) ? static_cast<int>(bn - bi0) : kTileE;
    const int tid = static_cast<int>(threadIdx.x);

    const T w_spin = __ldg(W_emb + d1_in * 256u + static_cast<std::size_t>(tid));
    T acc[kTileE];
#pragma unroll
    for (int u = 0; u < kTileE; ++u) {
      acc[u] = (u < n_e) ? (__ldg(d_spins + ((bi0 + static_cast<std::size_t>(u)) % ne)) * w_spin) : T(0);
    }

    if (d1_in > 0 && en_col_idx != nullptr && f_en_val != nullptr) {
      __shared__ std::size_t s_p0[kTileE];
      __shared__ int s_cnt[kTileE];
      __shared__ int s_off[kTileE + 1];
      __shared__ int s_min_m;
      __shared__ int s_max_m;
      __shared__ unsigned int s_act[32];
      __shared__ T s_feat[kTileE][128];

      if (tid < kTileE) {
        if (tid < n_e) {
          const std::size_t bi_u = bi0 + static_cast<std::size_t>(tid);
          const std::size_t p0 = en_row_ptr[bi_u];
          const std::size_t p1 = en_row_ptr[bi_u + 1];
          s_p0[tid] = p0;
          s_cnt[tid] = static_cast<int>(p1 - p0);
        } else {
          s_p0[tid] = 0;
          s_cnt[tid] = 0;
        }
      }
      if (tid == 0) {
        s_min_m = 0x7fffffff;
        s_max_m = -1;
      }
      __syncthreads();
      if (tid == 0) {
        int acc_o = 0;
        for (int u = 0; u < kTileE; ++u) {
          s_off[u] = acc_o;
          acc_o += s_cnt[u];
        }
        s_off[kTileE] = acc_o;
      }
      __syncthreads();

      const int e_tot = s_off[kTileE];
      if (e_tot > 0) {
        const int atom_tile = (d_atom == 4) ? 32 : 16;
        const int na_i = static_cast<int>(d1_in / d_atom);
        int m_lo = 0;
        int m_hi = na_i - 1;
        if (na_i > atom_tile) {
          int loc_min = 0x7fffffff;
          int loc_max = -1;
          for (int e = tid; e < e_tot; e += 256) {
            int u = 0;
            while (u + 1 < n_e && e >= s_off[u + 1])
              ++u;
            const int m = en_col_idx[s_p0[u] + static_cast<std::size_t>(e - s_off[u])];
            if (m < loc_min)
              loc_min = m;
            if (m > loc_max)
              loc_max = m;
          }
#pragma unroll
          for (int off = 16; off > 0; off >>= 1) {
            const int omin = __shfl_xor_sync(fir_math::kFullMask, loc_min, off);
            const int omax = __shfl_xor_sync(fir_math::kFullMask, loc_max, off);
            if (omin < loc_min)
              loc_min = omin;
            if (omax > loc_max)
              loc_max = omax;
          }
          if ((tid & 31) == 0 && loc_max >= 0) {
            atomicMin(&s_min_m, loc_min);
            atomicMax(&s_max_m, loc_max);
          }
          __syncthreads();
          m_lo = s_min_m;
          m_hi = s_max_m;
        }

        for (int m0 = m_lo; m0 <= m_hi; m0 += atom_tile) {
          const int n_mt = (m_hi - m0 + 1 < atom_tile) ? (m_hi - m0 + 1) : atom_tile;
          if (tid < n_mt)
            s_act[tid] = 0u;
          __syncthreads();

          for (int e = tid; e < e_tot; e += 256) {
            int u = 0;
            while (u + 1 < n_e && e >= s_off[u + 1])
              ++u;
            const std::size_t p = s_p0[u] + static_cast<std::size_t>(e - s_off[u]);
            const int m = en_col_idx[p];
            if (m >= m0 && m < m0 + n_mt) {
              const int ml = m - m0;
              const T* fm = f_en_val + p * d_atom;
              T* dst = &s_feat[u][ml * static_cast<int>(d_atom)];
              if (d_atom == 4) {
                dst[0] = fm[0];
                dst[1] = fm[1];
                dst[2] = fm[2];
                dst[3] = fm[3];
              } else {
#pragma unroll
                for (int a = 0; a < 8; ++a)
                  dst[a] = fm[a];
              }
              atomicOr(&s_act[ml], 1u << u);
            }
          }
          __syncthreads();

          if (d_atom == 4) {
            for (int ml = 0; ml < n_mt; ++ml) {
              const unsigned int amask = s_act[ml];
              if (amask == 0u)
                continue;
              const T* Wm = W_emb + (static_cast<std::size_t>(m0 + ml) * 4u) * 256u + static_cast<std::size_t>(tid);
              const T w0 = __ldg(Wm + 0u * 256u);
              const T w1 = __ldg(Wm + 1u * 256u);
              const T w2 = __ldg(Wm + 2u * 256u);
              const T w3 = __ldg(Wm + 3u * 256u);
              const int f_off = ml * 4;
#pragma unroll
              for (int u = 0; u < kTileE; ++u) {
                if (amask & (1u << u)) {
                  const T* fm = &s_feat[u][f_off];
                  acc[u] = fir_math::fma_t(
                      fm[0], w0,
                      fir_math::fma_t(fm[1], w1, fir_math::fma_t(fm[2], w2, fir_math::fma_t(fm[3], w3, acc[u]))));
                }
              }
            }
          } else {
            for (int ml = 0; ml < n_mt; ++ml) {
              const unsigned int amask = s_act[ml];
              if (amask == 0u)
                continue;
              const T* Wm = W_emb + (static_cast<std::size_t>(m0 + ml) * 8u) * 256u + static_cast<std::size_t>(tid);
              const int f_off = ml * 8;
#pragma unroll
              for (int a0 = 0; a0 < 8; a0 += 4) {
                const T w0 = __ldg(Wm + static_cast<std::size_t>(a0 + 0) * 256u);
                const T w1 = __ldg(Wm + static_cast<std::size_t>(a0 + 1) * 256u);
                const T w2 = __ldg(Wm + static_cast<std::size_t>(a0 + 2) * 256u);
                const T w3 = __ldg(Wm + static_cast<std::size_t>(a0 + 3) * 256u);
#pragma unroll
                for (int u = 0; u < kTileE; ++u) {
                  if (amask & (1u << u)) {
                    const T* fm = &s_feat[u][f_off + a0];
                    acc[u] = fir_math::fma_t(
                        fm[0], w0,
                        fir_math::fma_t(fm[1], w1, fir_math::fma_t(fm[2], w2, fir_math::fma_t(fm[3], w3, acc[u]))));
                  }
                }
              }
            }
          }
          if (m0 + atom_tile <= m_hi)
            __syncthreads();
        }
      }
    }

#pragma unroll
    for (int u = 0; u < kTileE; ++u) {
      if (u < n_e) {
        g0_out[(bi0 + static_cast<std::size_t>(u)) * 256u + static_cast<std::size_t>(tid)] = acc[u];
      }
    }
    return;
  }

  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= bn * d_g)
    return;
  const std::size_t c = idx % d_g;
  const std::size_t bi = idx / d_g;
  const std::size_t i = bi % ne;

  T acc = d_spins[i] * __ldg(W_emb + d1_in * d_g + c);
  const std::size_t p0 = en_row_ptr[bi];
  const std::size_t p1 = en_row_ptr[bi + 1];
  if (d_atom == 4) {
    for (std::size_t p = p0; p < p1; ++p) {
      const std::size_t m = static_cast<std::size_t>(en_col_idx[p]);
      const T* fm = f_en_val + (p << 2);
      const T* Wm = W_emb + (m << 2) * d_g + c;
      acc = fir_math::fma_t(fm[0], __ldg(Wm + 0 * d_g),
                            fir_math::fma_t(fm[1], __ldg(Wm + 1 * d_g),
                                            fir_math::fma_t(fm[2], __ldg(Wm + 2 * d_g),
                                                            fir_math::fma_t(fm[3], __ldg(Wm + 3 * d_g), acc))));
    }
  } else {
    for (std::size_t p = p0; p < p1; ++p) {
      const std::size_t m = static_cast<std::size_t>(en_col_idx[p]);
      const T* fm = f_en_val + p * d_atom;
      const T* Wm = W_emb + (m * d_atom) * d_g + c;
      for (std::size_t a = 0; a < d_atom; ++a) {
        acc = fir_math::fma_t(fm[a], __ldg(Wm + a * d_g), acc);
      }
    }
  }
  g0_out[idx] = acc;
}

/// Sparse `layers/embed` 5-plane Jet projection on Exact CSR (`O(B_c * N_e * k_en * d_g)`).
/// Tiles 4 electrons per active block (`d_g == 256`), reusing every `W_emb` load across
/// `4 electrons x 5 planes = 20 FMAs`!
template <typename T>
__global__ void sparse_embed_5p_jet_csr_kernel(std::size_t B_c,
                                               std::size_t ne,
                                               std::size_t d_atom,
                                               std::size_t d1_in,
                                               std::size_t d_g,
                                               const T* __restrict__ d_spins,
                                               const std::size_t* __restrict__ en_row_ptr,
                                               const int* __restrict__ en_col_idx,
                                               const T* __restrict__ f_en_val,
                                               const T* __restrict__ f_en_grad,
                                               const T* __restrict__ f_en_lap,
                                               const T* __restrict__ W_emb,
                                               DeviceJetView<T> g0_5p) {
  const std::size_t bn = B_c * ne;
  if (d_g == 256 && blockDim.x == 256 && gridDim.x == bn && (d_atom == 4 || d_atom == 8)) {
    constexpr int kTileE = 4;
    const std::size_t bx = static_cast<std::size_t>(blockIdx.x);
    if ((bx & 3u) != 0u)
      return;
    const std::size_t bi0 = bx;
    const int n_e = (bn - bi0 < 4u) ? static_cast<int>(bn - bi0) : kTileE;
    const int tid = static_cast<int>(threadIdx.x);

    const T w_spin = __ldg(W_emb + d1_in * 256u + static_cast<std::size_t>(tid));
    T v[kTileE], g0[kTileE], g1[kTileE], g2[kTileE], lp[kTileE];
#pragma unroll
    for (int u = 0; u < kTileE; ++u) {
      v[u] = (u < n_e) ? (__ldg(d_spins + ((bi0 + static_cast<std::size_t>(u)) % ne)) * w_spin) : T(0);
      g0[u] = T(0);
      g1[u] = T(0);
      g2[u] = T(0);
      lp[u] = T(0);
    }

    if (d1_in > 0 && en_col_idx != nullptr && f_en_val != nullptr) {
      __shared__ std::size_t s_p0[kTileE];
      __shared__ int s_cnt[kTileE];
      __shared__ int s_off[kTileE + 1];
      __shared__ int s_min_m;
      __shared__ int s_max_m;
      __shared__ unsigned int s_act[16];
      __shared__ T s_feat[kTileE][320];  // 16 atoms * 5 * 4 OR 8 atoms * 5 * 8

      if (tid < kTileE) {
        if (tid < n_e) {
          const std::size_t bi_u = bi0 + static_cast<std::size_t>(tid);
          const std::size_t p0 = en_row_ptr[bi_u];
          const std::size_t p1 = en_row_ptr[bi_u + 1];
          s_p0[tid] = p0;
          s_cnt[tid] = static_cast<int>(p1 - p0);
        } else {
          s_p0[tid] = 0;
          s_cnt[tid] = 0;
        }
      }
      if (tid == 0) {
        s_min_m = 0x7fffffff;
        s_max_m = -1;
      }
      __syncthreads();
      if (tid == 0) {
        int acc_o = 0;
        for (int u = 0; u < kTileE; ++u) {
          s_off[u] = acc_o;
          acc_o += s_cnt[u];
        }
        s_off[kTileE] = acc_o;
      }
      __syncthreads();

      const int e_tot = s_off[kTileE];
      if (e_tot > 0) {
        const int atom_tile = (d_atom == 4) ? 16 : 8;
        const int na_i = static_cast<int>(d1_in / d_atom);
        int m_lo = 0;
        int m_hi = na_i - 1;
        if (na_i > atom_tile) {
          int loc_min = 0x7fffffff;
          int loc_max = -1;
          for (int e = tid; e < e_tot; e += 256) {
            int u = 0;
            while (u + 1 < n_e && e >= s_off[u + 1])
              ++u;
            const int m = en_col_idx[s_p0[u] + static_cast<std::size_t>(e - s_off[u])];
            if (m < loc_min)
              loc_min = m;
            if (m > loc_max)
              loc_max = m;
          }
#pragma unroll
          for (int off = 16; off > 0; off >>= 1) {
            const int omin = __shfl_xor_sync(fir_math::kFullMask, loc_min, off);
            const int omax = __shfl_xor_sync(fir_math::kFullMask, loc_max, off);
            if (omin < loc_min)
              loc_min = omin;
            if (omax > loc_max)
              loc_max = omax;
          }
          if ((tid & 31) == 0 && loc_max >= 0) {
            atomicMin(&s_min_m, loc_min);
            atomicMax(&s_max_m, loc_max);
          }
          __syncthreads();
          m_lo = s_min_m;
          m_hi = s_max_m;
        }

        const int f_stride = static_cast<int>(5u * d_atom);
        for (int m0 = m_lo; m0 <= m_hi; m0 += atom_tile) {
          const int n_mt = (m_hi - m0 + 1 < atom_tile) ? (m_hi - m0 + 1) : atom_tile;
          if (tid < n_mt)
            s_act[tid] = 0u;
          __syncthreads();

          for (int e = tid; e < e_tot; e += 256) {
            int u = 0;
            while (u + 1 < n_e && e >= s_off[u + 1])
              ++u;
            const std::size_t p = s_p0[u] + static_cast<std::size_t>(e - s_off[u]);
            const int m = en_col_idx[p];
            if (m >= m0 && m < m0 + n_mt) {
              const int ml = m - m0;
              const T* fv = f_en_val + p * d_atom;
              const T* fg = f_en_grad + p * (3u * d_atom);
              const T* fl = f_en_lap + p * d_atom;
              T* dst = &s_feat[u][ml * f_stride];
              const int da = static_cast<int>(d_atom);
              for (int a = 0; a < da; ++a) {
                dst[0 * da + a] = fv[a];
                dst[1 * da + a] = fg[0 * da + a];
                dst[2 * da + a] = fg[1 * da + a];
                dst[3 * da + a] = fg[2 * da + a];
                dst[4 * da + a] = fl[a];
              }
              atomicOr(&s_act[ml], 1u << u);
            }
          }
          __syncthreads();

          const int da = static_cast<int>(d_atom);
          for (int ml = 0; ml < n_mt; ++ml) {
            const unsigned int amask = s_act[ml];
            if (amask == 0u)
              continue;
            const T* Wm = W_emb + (static_cast<std::size_t>(m0 + ml) * d_atom) * 256u + static_cast<std::size_t>(tid);
            const int f_off = ml * f_stride;
            for (int a = 0; a < da; ++a) {
              const T w = __ldg(Wm + static_cast<std::size_t>(a) * 256u);
#pragma unroll
              for (int u = 0; u < kTileE; ++u) {
                if (amask & (1u << u)) {
                  const T* fp = &s_feat[u][f_off + a];
                  v[u] = fir_math::fma_t(fp[0 * da], w, v[u]);
                  g0[u] = fir_math::fma_t(fp[1 * da], w, g0[u]);
                  g1[u] = fir_math::fma_t(fp[2 * da], w, g1[u]);
                  g2[u] = fir_math::fma_t(fp[3 * da], w, g2[u]);
                  lp[u] = fir_math::fma_t(fp[4 * da], w, lp[u]);
                }
              }
            }
          }
          if (m0 + atom_tile <= m_hi)
            __syncthreads();
        }
      }
    }

#pragma unroll
    for (int u = 0; u < kTileE; ++u) {
      if (u < n_e) {
        const std::size_t bi = bi0 + static_cast<std::size_t>(u);
        const std::size_t b = bi / ne;
        const std::size_t i = bi % ne;
        const std::size_t off = i * 256u + static_cast<std::size_t>(tid);
        g0_5p.val_ptr(b)[off] = v[u];
        g0_5p.grad_ptr(b, 0)[off] = g0[u];
        g0_5p.grad_ptr(b, 1)[off] = g1[u];
        g0_5p.grad_ptr(b, 2)[off] = g2[u];
        g0_5p.lap_ptr(b)[off] = lp[u];
      }
    }
    return;
  }

  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= bn * d_g)
    return;
  const std::size_t c = idx % d_g;
  const std::size_t bi = idx / d_g;
  const std::size_t b = bi / ne;
  const std::size_t i = bi % ne;

  T v = d_spins[i] * __ldg(W_emb + d1_in * d_g + c);
  T g0 = T(0), g1 = T(0), g2 = T(0), lp = T(0);
  const std::size_t p0 = en_row_ptr[bi];
  const std::size_t p1 = en_row_ptr[bi + 1];
  for (std::size_t p = p0; p < p1; ++p) {
    const std::size_t m = static_cast<std::size_t>(en_col_idx[p]);
    const T* fv = f_en_val + p * d_atom;
    const T* fg = f_en_grad + p * (3 * d_atom);
    const T* fl = f_en_lap + p * d_atom;
    const T* Wm = W_emb + (m * d_atom) * d_g + c;
    for (std::size_t a = 0; a < d_atom; ++a) {
      const T w = __ldg(Wm + a * d_g);
      v = fir_math::fma_t(fv[a], w, v);
      g0 = fir_math::fma_t(fg[0 * d_atom + a], w, g0);
      g1 = fir_math::fma_t(fg[1 * d_atom + a], w, g1);
      g2 = fir_math::fma_t(fg[2 * d_atom + a], w, g2);
      lp = fir_math::fma_t(fl[a], w, lp);
    }
  }
  const std::size_t off = i * d_g + c;
  g0_5p.val_ptr(b)[off] = v;
  g0_5p.grad_ptr(b, 0)[off] = g0;
  g0_5p.grad_ptr(b, 1)[off] = g1;
  g0_5p.grad_ptr(b, 2)[off] = g2;
  g0_5p.lap_ptr(b)[off] = lp;
}

/// Sparse `layers/embed` coord VJP on Exact CSR (`val_grad` overflow fallback).
/// Uses the same outer-channel reduction + `kTileE` SMEM-tiled `W_emb` reuse for `d_g == 256`!
template <typename T>
__global__ void sparse_embed_coord_vjp_csr_kernel(std::size_t B_c,
                                                  std::size_t ne,
                                                  std::size_t d_atom,
                                                  std::size_t d_g,
                                                  const std::size_t* __restrict__ en_row_ptr,
                                                  const int* __restrict__ en_col_idx,
                                                  const T* __restrict__ f_en_grad,
                                                  const T* __restrict__ W_emb,
                                                  const T* __restrict__ dg_cur,
                                                  T* __restrict__ grad_r_acc) {
  const std::size_t bn = B_c * ne;
  if (d_g == 256 && blockDim.x == 128 && gridDim.x == ((bn + 3u) >> 2) && (d_atom == 4 || d_atom == 8)) {
    constexpr int kTileE = std::is_same_v<T, float> ? 8 : 4;
    if constexpr (kTileE == 8) {
      if ((blockIdx.x & 1u) != 0u)
        return;
    }
    const std::size_t bi0 = static_cast<std::size_t>(blockIdx.x) * 4u;
    if (bi0 >= bn)
      return;
    const int n_e = (bn - bi0 < static_cast<std::size_t>(kTileE)) ? static_cast<int>(bn - bi0) : kTileE;
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int wid = tid >> 5;

    __shared__ std::size_t s_p0[kTileE];
    __shared__ int s_cnt[kTileE];
    __shared__ int s_off[kTileE + 1];
    __shared__ int s_min_m;
    __shared__ int s_max_m;
    __shared__ unsigned int s_act[32];
    __shared__ T s_fg[kTileE][384];
    __shared__ T s_red[kTileE][3][4];

    if (tid < kTileE) {
      if (tid < n_e) {
        const std::size_t bi_u = bi0 + static_cast<std::size_t>(tid);
        const std::size_t p0 = en_row_ptr[bi_u];
        const std::size_t p1 = en_row_ptr[bi_u + 1];
        s_p0[tid] = p0;
        s_cnt[tid] = static_cast<int>(p1 - p0);
      } else {
        s_p0[tid] = 0;
        s_cnt[tid] = 0;
      }
    }
    if (tid == 0) {
      s_min_m = 0x7fffffff;
      s_max_m = -1;
    }
    __syncthreads();
    if (tid == 0) {
      int acc_o = 0;
      for (int u = 0; u < kTileE; ++u) {
        s_off[u] = acc_o;
        acc_o += s_cnt[u];
      }
      s_off[kTileE] = acc_o;
    }
    __syncthreads();

    const int e_tot = s_off[kTileE];
    if (e_tot == 0 || en_col_idx == nullptr || f_en_grad == nullptr)
      return;

    int loc_min = 0x7fffffff;
    int loc_max = -1;
    for (int e = tid; e < e_tot; e += 128) {
      int u = 0;
      while (u + 1 < n_e && e >= s_off[u + 1])
        ++u;
      const int m = en_col_idx[s_p0[u] + static_cast<std::size_t>(e - s_off[u])];
      if (m < loc_min)
        loc_min = m;
      if (m > loc_max)
        loc_max = m;
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      const int omin = __shfl_xor_sync(fir_math::kFullMask, loc_min, off);
      const int omax = __shfl_xor_sync(fir_math::kFullMask, loc_max, off);
      if (omin < loc_min)
        loc_min = omin;
      if (omax > loc_max)
        loc_max = omax;
    }
    if (lane == 0 && loc_max >= 0) {
      atomicMin(&s_min_m, loc_min);
      atomicMax(&s_max_m, loc_max);
    }
    __syncthreads();

    const int m_lo = s_min_m;
    const int m_hi = s_max_m;
    if (m_hi < 0)
      return;

    const std::size_t c0 = static_cast<std::size_t>(tid);
    const std::size_t c1 = static_cast<std::size_t>(tid + 128);
    T dg0[kTileE], dg1[kTileE];
    T g0[kTileE], g1[kTileE], g2[kTileE];
#pragma unroll
    for (int u = 0; u < kTileE; ++u) {
      if (u < n_e) {
        const T* dg_u = dg_cur + (bi0 + static_cast<std::size_t>(u)) * 256u;
        dg0[u] = __ldg(dg_u + c0);
        dg1[u] = __ldg(dg_u + c1);
      } else {
        dg0[u] = T(0);
        dg1[u] = T(0);
      }
      g0[u] = T(0);
      g1[u] = T(0);
      g2[u] = T(0);
    }

    const int atom_tile = (d_atom == 4) ? 32 : 16;
    const int fg_stride = static_cast<int>(3u * d_atom);
    for (int m0 = m_lo; m0 <= m_hi; m0 += atom_tile) {
      const int n_mt = (m_hi - m0 + 1 < atom_tile) ? (m_hi - m0 + 1) : atom_tile;
      if (tid < n_mt)
        s_act[tid] = 0u;
      __syncthreads();

      for (int e = tid; e < e_tot; e += 128) {
        int u = 0;
        while (u + 1 < n_e && e >= s_off[u + 1])
          ++u;
        const std::size_t p = s_p0[u] + static_cast<std::size_t>(e - s_off[u]);
        const int m = en_col_idx[p];
        if (m >= m0 && m < m0 + n_mt) {
          const int ml = m - m0;
          const T* src = f_en_grad + p * static_cast<std::size_t>(fg_stride);
          T* dst = &s_fg[u][ml * fg_stride];
#pragma unroll
          for (int k = 0; k < 12; ++k)
            dst[k] = src[k];
          if (d_atom == 8) {
#pragma unroll
            for (int k = 12; k < 24; ++k)
              dst[k] = src[k];
          }
          atomicOr(&s_act[ml], 1u << u);
        }
      }
      __syncthreads();

      if (d_atom == 4) {
        for (int ml = 0; ml < n_mt; ++ml) {
          const unsigned int amask = s_act[ml];
          if (amask == 0u)
            continue;
          const T* Wm = W_emb + (static_cast<std::size_t>(m0 + ml) * 4u) * 256u;
          const T w00 = __ldg(Wm + 0u * 256u + c0), w10 = __ldg(Wm + 0u * 256u + c1);
          const T w01 = __ldg(Wm + 1u * 256u + c0), w11 = __ldg(Wm + 1u * 256u + c1);
          const T w02 = __ldg(Wm + 2u * 256u + c0), w12 = __ldg(Wm + 2u * 256u + c1);
          const T w03 = __ldg(Wm + 3u * 256u + c0), w13 = __ldg(Wm + 3u * 256u + c1);
          const int fg_off = ml * 12;
#pragma unroll
          for (int u = 0; u < kTileE; ++u) {
            if (amask & (1u << u)) {
              const T* fg = &s_fg[u][fg_off];
              const T d0 = dg0[u], d1 = dg1[u];
              const T df0 = fir_math::fma_t(d0, w00, d1 * w10);
              const T df1 = fir_math::fma_t(d0, w01, d1 * w11);
              const T df2 = fir_math::fma_t(d0, w02, d1 * w12);
              const T df3 = fir_math::fma_t(d0, w03, d1 * w13);
              g0[u] = fir_math::fma_t(
                  df0, fg[0],
                  fir_math::fma_t(df1, fg[1], fir_math::fma_t(df2, fg[2], fir_math::fma_t(df3, fg[3], g0[u]))));
              g1[u] = fir_math::fma_t(
                  df0, fg[4],
                  fir_math::fma_t(df1, fg[5], fir_math::fma_t(df2, fg[6], fir_math::fma_t(df3, fg[7], g1[u]))));
              g2[u] = fir_math::fma_t(
                  df0, fg[8],
                  fir_math::fma_t(df1, fg[9], fir_math::fma_t(df2, fg[10], fir_math::fma_t(df3, fg[11], g2[u]))));
            }
          }
        }
      } else {
        for (int ml = 0; ml < n_mt; ++ml) {
          const unsigned int amask = s_act[ml];
          if (amask == 0u)
            continue;
          const T* Wm = W_emb + (static_cast<std::size_t>(m0 + ml) * 8u) * 256u;
          const int fg_off = ml * 24;
#pragma unroll
          for (int a0 = 0; a0 < 8; a0 += 4) {
            const T w00 = __ldg(Wm + static_cast<std::size_t>(a0 + 0) * 256u + c0);
            const T w10 = __ldg(Wm + static_cast<std::size_t>(a0 + 0) * 256u + c1);
            const T w01 = __ldg(Wm + static_cast<std::size_t>(a0 + 1) * 256u + c0);
            const T w11 = __ldg(Wm + static_cast<std::size_t>(a0 + 1) * 256u + c1);
            const T w02 = __ldg(Wm + static_cast<std::size_t>(a0 + 2) * 256u + c0);
            const T w12 = __ldg(Wm + static_cast<std::size_t>(a0 + 2) * 256u + c1);
            const T w03 = __ldg(Wm + static_cast<std::size_t>(a0 + 3) * 256u + c0);
            const T w13 = __ldg(Wm + static_cast<std::size_t>(a0 + 3) * 256u + c1);
#pragma unroll
            for (int u = 0; u < kTileE; ++u) {
              if (amask & (1u << u)) {
                const T* fg = &s_fg[u][fg_off + a0];
                const T d0 = dg0[u], d1 = dg1[u];
                const T df0 = fir_math::fma_t(d0, w00, d1 * w10);
                const T df1 = fir_math::fma_t(d0, w01, d1 * w11);
                const T df2 = fir_math::fma_t(d0, w02, d1 * w12);
                const T df3 = fir_math::fma_t(d0, w03, d1 * w13);
                g0[u] = fir_math::fma_t(
                    df0, fg[0],
                    fir_math::fma_t(df1, fg[1], fir_math::fma_t(df2, fg[2], fir_math::fma_t(df3, fg[3], g0[u]))));
                g1[u] = fir_math::fma_t(
                    df0, fg[8],
                    fir_math::fma_t(df1, fg[9], fir_math::fma_t(df2, fg[10], fir_math::fma_t(df3, fg[11], g1[u]))));
                g2[u] = fir_math::fma_t(
                    df0, fg[16],
                    fir_math::fma_t(df1, fg[17], fir_math::fma_t(df2, fg[18], fir_math::fma_t(df3, fg[19], g2[u]))));
              }
            }
          }
        }
      }
      if (m0 + atom_tile <= m_hi)
        __syncthreads();
    }

#pragma unroll
    for (int u = 0; u < kTileE; ++u) {
      if (u < n_e) {
        const T r0 = fir_math::warp_sum<T>(g0[u]);
        const T r1 = fir_math::warp_sum<T>(g1[u]);
        const T r2 = fir_math::warp_sum<T>(g2[u]);
        if (lane == 0) {
          s_red[u][0][wid] = r0;
          s_red[u][1][wid] = r1;
          s_red[u][2][wid] = r2;
        }
      }
    }
    __syncthreads();
    if (tid < n_e * 3) {
      const int u = tid / 3;
      const int d = tid % 3;
      grad_r_acc[(bi0 + static_cast<std::size_t>(u)) * 3u + static_cast<std::size_t>(d)] +=
          (s_red[u][d][0] + s_red[u][d][1]) + (s_red[u][d][2] + s_red[u][d][3]);
    }
    return;
  }

  const std::size_t bi = (static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  if (bi >= bn)
    return;

  const std::size_t p0 = en_row_ptr[bi];
  const std::size_t p1 = en_row_ptr[bi + 1];
  if (p0 == p1)
    return;
  const T* dg_i = dg_cur + bi * d_g;
  T g0 = T(0), g1 = T(0), g2 = T(0);

  for (std::size_t c0 = 0; c0 < d_g; c0 += 256) {
    T dg_reg[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const std::size_t c = c0 + static_cast<std::size_t>(k * 32 + lane);
      dg_reg[k] = (c < d_g) ? __ldg(dg_i + c) : T(0);
    }
    for (std::size_t p = p0; p < p1; ++p) {
      const std::size_t m = static_cast<std::size_t>(en_col_idx[p]);
      const T* fg = f_en_grad + p * (3 * d_atom);
      const T* Wm = W_emb + (m * d_atom) * d_g;
      for (std::size_t a = 0; a < d_atom; ++a) {
        const T* Wma = Wm + a * d_g;
        T df_loc = T(0);
#pragma unroll
        for (int k = 0; k < 8; ++k) {
          const std::size_t c = c0 + static_cast<std::size_t>(k * 32 + lane);
          if (c < d_g)
            df_loc = fir_math::fma_t(dg_reg[k], __ldg(Wma + c), df_loc);
        }
        g0 = fir_math::fma_t(df_loc, fg[0 * d_atom + a], g0);
        g1 = fir_math::fma_t(df_loc, fg[1 * d_atom + a], g1);
        g2 = fir_math::fma_t(df_loc, fg[2 * d_atom + a], g2);
      }
    }
  }
  g0 = fir_math::warp_sum<T>(g0);
  g1 = fir_math::warp_sum<T>(g1);
  g2 = fir_math::warp_sum<T>(g2);
  if (lane == 0) {
    grad_r_acc[bi * 3 + 0] += g0;
    grad_r_acc[bi * 3 + 1] += g1;
    grad_r_acc[bi * 3 + 2] += g2;
  }
}

/// Sparse `layers/embed` spin-channel parameter gradient (`1` block of `256` threads per col `c`).
template <typename T>
__global__ void sparse_embed_dw_spin_kernel(std::size_t B_c,
                                            std::size_t ne,
                                            std::size_t d1_in,
                                            std::size_t d_g,
                                            const T* __restrict__ d_spins,
                                            const T* __restrict__ dg_cur,
                                            const T* __restrict__ walker_weights,
                                            T* __restrict__ dW_emb) {
  const std::size_t c = static_cast<std::size_t>(blockIdx.x);
  if (c >= d_g)
    return;
  const int tid = static_cast<int>(threadIdx.x);
  const std::size_t bn = B_c * ne;
  double acc = 0.0;
  for (std::size_t bi = static_cast<std::size_t>(tid); bi < bn; bi += 256) {
    const std::size_t b = bi / ne;
    const std::size_t i = bi % ne;
    const double wb = (walker_weights != nullptr) ? static_cast<double>(walker_weights[b]) : 1.0;
    acc += wb * static_cast<double>(d_spins[i]) * static_cast<double>(dg_cur[bi * d_g + c]);
  }
  acc = fir_math::warp_sum<double>(acc);
  __shared__ double s_sum[8];
  if ((tid & 31) == 0)
    s_sum[tid >> 5] = acc;
  __syncthreads();
  if (tid == 0) {
    double tot = 0.0;
#pragma unroll
    for (int w = 0; w < 8; ++w)
      tot += s_sum[w];
    dW_emb[d1_in * d_g + c] = static_cast<T>(static_cast<double>(dW_emb[d1_in * d_g + c]) + tot);
  }
}

template <typename T>
__global__ void sparse_embed_dw_atoms_kernel(std::size_t E_en_total,
                                             std::size_t ne,
                                             std::size_t d_atom,
                                             std::size_t d_g,
                                             const int* __restrict__ en_edge_bi,
                                             const int* __restrict__ en_col_idx,
                                             const T* __restrict__ f_en_val,
                                             const T* __restrict__ dg_cur,
                                             const T* __restrict__ walker_weights,
                                             T* __restrict__ dW_emb) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= E_en_total * d_g)
    return;
  const std::size_t c = idx % d_g;
  const std::size_t p = idx / d_g;
  const std::size_t bi = static_cast<std::size_t>(en_edge_bi[p]);
  const std::size_t b = bi / ne;
  const std::size_t m = static_cast<std::size_t>(en_col_idx[p]);
  const T wb = (walker_weights != nullptr) ? walker_weights[b] : T(1);
  const T dg = wb * dg_cur[bi * d_g + c];
  const T* fm = f_en_val + p * d_atom;
  T* dWm = dW_emb + (m * d_atom) * d_g + c;
  for (std::size_t a = 0; a < d_atom; ++a) {
    fir_math::atomic_add_t<T>(&dWm[a * d_g], fm[a] * dg);
  }
}

/// Sparse `layers/embed` per-walker `spring_dO` (`O(B_c * N_e * k_en * d_g)`, ZERO atomics!).
template <typename T>
__global__ void sparse_embed_spring_O_kernel(std::size_t B_c,
                                             std::size_t ne,
                                             std::size_t d_atom,
                                             std::size_t d1_in,
                                             std::size_t d_g,
                                             std::size_t off_w,
                                             const T* __restrict__ d_spins,
                                             const std::size_t* __restrict__ en_row_ptr,
                                             const int* __restrict__ en_col_idx,
                                             const T* __restrict__ f_en_val,
                                             const T* __restrict__ dg_cur,
                                             DeviceMatrixView<T> spring_dO) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= B_c * d_g)
    return;
  const std::size_t c = idx % d_g;
  const std::size_t b = idx / d_g;

  T* row_O = spring_dO.row_ptr(b) + off_w;
  T spin_acc = T(0);
  for (std::size_t i = 0; i < ne; ++i) {
    const std::size_t bi = b * ne + i;
    const T dg = dg_cur[bi * d_g + c];
    spin_acc = fir_math::fma_t(d_spins[i], dg, spin_acc);
    const std::size_t p0 = en_row_ptr[bi];
    const std::size_t p1 = en_row_ptr[bi + 1];
    for (std::size_t p = p0; p < p1; ++p) {
      const std::size_t m = static_cast<std::size_t>(en_col_idx[p]);
      const T* fm = f_en_val + p * d_atom;
      T* dst = row_O + (m * d_atom) * d_g + c;
      for (std::size_t a = 0; a < d_atom; ++a) {
        dst[a * d_g] = fir_math::fma_t(fm[a], dg, dst[a * d_g]);
      }
    }
  }
  row_O[d1_in * d_g + c] = spin_acc;
}

/// Scatter sparse CSR e-n features + spin column into zeroed dense `[bn_tile, feat_ld]` tile
/// (1 warp per electron row; optional `walker_weights_fold` folds walker weights directly).
template <typename T>
__global__ void scatter_sparse_en_to_dense_feat_kernel(std::size_t bi_start,
                                                       std::size_t bn_tile,
                                                       std::size_t ne,
                                                       std::size_t d_atom,
                                                       std::size_t d1_in,
                                                       std::size_t feat_ld,
                                                       const T* __restrict__ d_spins,
                                                       const std::size_t* __restrict__ en_row_ptr,
                                                       const int* __restrict__ en_col_idx,
                                                       const T* __restrict__ f_en_val,
                                                       const T* __restrict__ walker_weights_fold,
                                                       T* __restrict__ feat_out) {
  const std::size_t bi_loc = (static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  if (bi_loc >= bn_tile)
    return;

  const std::size_t bi = bi_start + bi_loc;
  const std::size_t i = bi % ne;
  const T w_sc = (walker_weights_fold != nullptr) ? walker_weights_fold[bi / ne] : T(1);
  T* dst = feat_out + bi_loc * feat_ld;
  if (lane == 0) {
    dst[d1_in] = w_sc * d_spins[i];
  }
  const std::size_t p0 = en_row_ptr[bi];
  const std::size_t p1 = en_row_ptr[bi + 1];
  const std::size_t deg = p1 - p0;
  if (deg == 0)
    return;

  if (d_atom == 4) {
    const std::size_t tot = deg << 2;
    for (std::size_t t = static_cast<std::size_t>(lane); t < tot; t += 32) {
      const std::size_t p = p0 + (t >> 2);
      const std::size_t a = t & 3u;
      const std::size_t m = static_cast<std::size_t>(en_col_idx[p]);
      dst[(m << 2) + a] = w_sc * f_en_val[(p << 2) + a];
    }
  } else if (d_atom == 8) {
    const std::size_t tot = deg << 3;
    for (std::size_t t = static_cast<std::size_t>(lane); t < tot; t += 32) {
      const std::size_t p = p0 + (t >> 3);
      const std::size_t a = t & 7u;
      const std::size_t m = static_cast<std::size_t>(en_col_idx[p]);
      dst[(m << 3) + a] = w_sc * f_en_val[(p << 3) + a];
    }
  } else {
    const std::size_t tot = deg * d_atom;
    for (std::size_t t = static_cast<std::size_t>(lane); t < tot; t += 32) {
      const std::size_t p = p0 + (t / d_atom);
      const std::size_t a = t % d_atom;
      const std::size_t m = static_cast<std::size_t>(en_col_idx[p]);
      dst[m * d_atom + a] = w_sc * f_en_val[p * d_atom + a];
    }
  }
}

template <typename T>
__global__ void scale_dg_rows_by_walker_weight_kernel(std::size_t b0,
                                                      std::size_t b_len,
                                                      std::size_t ne,
                                                      std::size_t d_g,
                                                      std::size_t src_ld,
                                                      const T* __restrict__ dg_src,
                                                      const T* __restrict__ walker_weights,
                                                      T* __restrict__ dg_dst) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t tot = b_len * ne * d_g;
  if (idx >= tot)
    return;
  const std::size_t c = idx % d_g;
  const std::size_t row = idx / d_g;
  const std::size_t bw = row / ne;
  dg_dst[idx] = walker_weights[b0 + bw] * dg_src[row * src_ld + c];
}

template <typename T>
__global__ void accum_2d_strided_kernel(const T* __restrict__ src,
                                        std::size_t src_ld,
                                        T* __restrict__ dst,
                                        std::size_t dst_ld,
                                        std::size_t rows,
                                        std::size_t cols) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= rows * cols)
    return;
  const std::size_t r = idx / cols;
  const std::size_t c = idx % cols;
  dst[r * dst_ld + c] += src[r * src_ld + c];
}

/// Sparse `layers/embed` KFAC input Gram `A_emb` fallback for `d_in > 2048` (1 warp per electron).
template <typename T>
__global__ void sparse_embed_kfac_A_kernel(std::size_t B_c,
                                           std::size_t ne,
                                           std::size_t d_atom,
                                           std::size_t d1_in,
                                           T inv_bn_total,
                                           const T* __restrict__ d_spins,
                                           const std::size_t* __restrict__ en_row_ptr,
                                           const int* __restrict__ en_col_idx,
                                           const T* __restrict__ f_en_val,
                                           DeviceMatrixView<T> A_emb) {
  const std::size_t bi = (static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  if (bi >= B_c * ne)
    return;
  const std::size_t i = bi % ne;
  const T si = d_spins[i];

  if (lane == 0) {
    fir_math::atomic_add_t<T>(&A_emb(d1_in, d1_in), inv_bn_total * si * si);
  }

  const std::size_t p0 = en_row_ptr[bi];
  const std::size_t p1 = en_row_ptr[bi + 1];
  const std::size_t deg = p1 - p0;
  for (std::size_t p = p0; p < p1; ++p) {
    const std::size_t m1 = static_cast<std::size_t>(en_col_idx[p]);
    const T* f1 = f_en_val + p * d_atom;
    if (static_cast<std::size_t>(lane) < d_atom) {
      const std::size_t r = m1 * d_atom + static_cast<std::size_t>(lane);
      const T v_sp = inv_bn_total * f1[lane] * si;
      fir_math::atomic_add_t<T>(&A_emb(r, d1_in), v_sp);
      fir_math::atomic_add_t<T>(&A_emb(d1_in, r), v_sp);
    }
    for (std::size_t q_off = static_cast<std::size_t>(lane); q_off < deg; q_off += 32) {
      const std::size_t q = p0 + q_off;
      const std::size_t m2 = static_cast<std::size_t>(en_col_idx[q]);
      const T* f2 = f_en_val + q * d_atom;
      for (std::size_t a1 = 0; a1 < d_atom; ++a1) {
        const std::size_t r = m1 * d_atom + a1;
        const T s1 = inv_bn_total * f1[a1];
        for (std::size_t a2 = 0; a2 < d_atom; ++a2) {
          const std::size_t c = m2 * d_atom + a2;
          fir_math::atomic_add_t<T>(&A_emb(r, c), s1 * f2[a2]);
        }
      }
    }
  }
}

template <typename T>
inline void launch_sparse_embed_vjp_kfac(CudaContext& ctx,
                                         std::size_t B_c,
                                         std::size_t B_total,
                                         const ExactCsrGraphs& g,
                                         std::size_t d_atom,
                                         std::size_t d1_in,
                                         std::size_t d_g,
                                         const net::FirNodusFormerWavefunction::LinearRef& emb_ref,
                                         const T* d_spins,
                                         const T* f_en_val,
                                         ConstDeviceMatrixView<T> dg_cur,
                                         T* eff_grad_acc,
                                         DeviceMatrixView<T> spring_buf,
                                         DeviceKfacStats<T>* kfac_stats,
                                         const T* linear_walker_weights) {
  const std::size_t ne = g.ne;
  if (B_c == 0 || ne == 0)
    return;

  const bool want_kfac = (kfac_stats != nullptr && B_total > 0 && emb_ref.blk_idx < kfac_stats->num_blocks() &&
                          (*kfac_stats)[emb_ref.blk_idx].has_kronecker());
  const bool want_spring = !spring_buf.empty();
  const bool want_grad = (eff_grad_acc != nullptr);
  if (!want_kfac && !want_spring && !want_grad)
    return;

  const std::size_t d_in = d1_in + 1;

  // Fast atomic-free cuBLAS GEMM path for `d_in <= 2048` (covers up to `na = 511` atoms!):
  // Materializes walker-tiled dense `feat_tile [b_tile * ne, d_in]` (<= 32 MB scratch),
  // eliminating the catastrophic global `atomicAdd` storm in KFAC `A_emb` and `dW_emb`!
  if (d_in <= 2048) {
    DeviceArenaScope scope(ctx.arena());
    constexpr std::size_t kAlignEl = std::is_same_v<T, float> ? 4u : 2u;
    const std::size_t feat_ld = (d_in + kAlignEl - 1u) & ~(kAlignEl - 1u);

    DeviceMatrixView<T> A_emb{};
    T inv_bn = T(0);
    if (want_kfac) {
      auto& kp = (*kfac_stats)[emb_ref.blk_idx].kron[0];
      A_emb = kp.A_view();
      inv_bn = static_cast<T>(1.0 / static_cast<double>(B_total * ne));
      const T two_inv_bn = static_cast<T>(2.0 / static_cast<double>(B_total * ne));
      blas::gemm<T>(ctx, dg_cur, dg_cur, kp.G_view(), two_inv_bn, T(1), blas::Transpose::kTrans,
                    blas::Transpose::kNoTrans);
    }

    const bool a_aligned =
        want_kfac && ((reinterpret_cast<std::uintptr_t>(A_emb.data()) & 15u) == 0u) && ((A_emb.ld() % kAlignEl) == 0u);
    T* A_tmp = (want_kfac && !a_aligned) ? ctx.arena().alloc<T>(d_in * feat_ld) : nullptr;

    T* dW_emb = want_grad ? (eff_grad_acc + emb_ref.off_w) : nullptr;
    const bool dw_aligned =
        want_grad && (d_g > 0) && ((reinterpret_cast<std::uintptr_t>(dW_emb) & 15u) == 0u) && ((d_g % kAlignEl) == 0u);
    const std::size_t dw_ld = (d_g + kAlignEl - 1u) & ~(kAlignEl - 1u);
    T* dW_tmp = (want_grad && d_g > 0 && !dw_aligned) ? ctx.arena().alloc<T>(d_in * dw_ld) : nullptr;

    const bool fold_w_into_feat = want_grad && (linear_walker_weights != nullptr) && !want_kfac && !want_spring;
    const bool need_dg_w = want_grad && (d_g > 0) && (linear_walker_weights != nullptr) && !fold_w_into_feat;

    const std::size_t bytes_per_w = std::max<std::size_t>(1, ne * (feat_ld + (need_dg_w ? d_g : 0)) * sizeof(T));
    const std::size_t b_tile = std::max<std::size_t>(1, std::min<std::size_t>(B_c, (32ULL << 20) / bytes_per_w));

    T* feat_tile = ctx.arena().alloc<T>(b_tile * ne * feat_ld);
    T* dg_w_tile = need_dg_w ? ctx.arena().alloc<T>(b_tile * ne * d_g) : nullptr;

    for (std::size_t b0 = 0; b0 < B_c; b0 += b_tile) {
      const std::size_t b_len = std::min<std::size_t>(b_tile, B_c - b0);
      const std::size_t bn_t = b_len * ne;
      const std::size_t bi0 = b0 * ne;

      FERMINET_CUDA_CHECK(cudaMemsetAsync(feat_tile, 0, bn_t * feat_ld * sizeof(T), ctx.stream()));
      scatter_sparse_en_to_dense_feat_kernel<T>
          <<<static_cast<unsigned int>((bn_t * 32 + 127) / 128), 128, 0, ctx.stream()>>>(
              bi0, bn_t, ne, d_atom, d1_in, feat_ld, d_spins, g.en_row_ptr, g.en_col_idx, f_en_val,
              fold_w_into_feat ? linear_walker_weights : nullptr, feat_tile);
      FERMINET_CUDA_LAUNCH_CHECK();

      ConstDeviceMatrixView<T> feat_view(feat_tile, bn_t, d_in, feat_ld);
      ConstDeviceMatrixView<T> dg_slice(dg_cur.data() + bi0 * dg_cur.ld(), bn_t, d_g, dg_cur.ld());

      if (want_kfac) {
        DeviceMatrixView<T> a_dst = a_aligned ? A_emb : DeviceMatrixView<T>(A_tmp, d_in, d_in, feat_ld);
        const T beta_a = (a_aligned || b0 > 0) ? T(1) : T(0);
        blas::gemm<T>(ctx, feat_view, feat_view, a_dst, inv_bn, beta_a, blas::Transpose::kTrans,
                      blas::Transpose::kNoTrans);
      }

      if (want_spring && d_g > 0) {
        blas::gemm_strided_batched<T>(ctx, blas::Transpose::kTrans, blas::Transpose::kNoTrans, d_in, d_g, ne, T(1),
                                      feat_tile, feat_ld, static_cast<long long>(ne * feat_ld), dg_slice.data(),
                                      dg_slice.ld(), static_cast<long long>(ne * dg_slice.ld()), T(0),
                                      spring_buf.data() + b0 * spring_buf.ld() + emb_ref.off_w, d_g,
                                      static_cast<long long>(spring_buf.ld()), b_len);
      }

      if (want_grad && d_g > 0) {
        ConstDeviceMatrixView<T> dg_eff = dg_slice;
        if (need_dg_w) {
          const std::size_t tot_dg = bn_t * d_g;
          scale_dg_rows_by_walker_weight_kernel<T>
              <<<static_cast<unsigned int>((tot_dg + 255) / 256), 256, 0, ctx.stream()>>>(
                  b0, b_len, ne, d_g, dg_slice.ld(), dg_slice.data(), linear_walker_weights, dg_w_tile);
          FERMINET_CUDA_LAUNCH_CHECK();
          dg_eff = ConstDeviceMatrixView<T>(dg_w_tile, bn_t, d_g, d_g);
        }
        DeviceMatrixView<T> dw_dst =
            dw_aligned ? DeviceMatrixView<T>(dW_emb, d_in, d_g, d_g) : DeviceMatrixView<T>(dW_tmp, d_in, d_g, dw_ld);
        const T beta_w = (dw_aligned || b0 > 0) ? T(1) : T(0);
        blas::gemm<T>(ctx, feat_view, dg_eff, dw_dst, T(1), beta_w, blas::Transpose::kTrans, blas::Transpose::kNoTrans);
      }
    }

    if (want_kfac && !a_aligned) {
      const std::size_t tot_a = d_in * d_in;
      accum_2d_strided_kernel<T><<<static_cast<unsigned int>((tot_a + 255) / 256), 256, 0, ctx.stream()>>>(
          A_tmp, feat_ld, A_emb.data(), A_emb.ld(), d_in, d_in);
      FERMINET_CUDA_LAUNCH_CHECK();
    }
    if (want_grad && d_g > 0 && !dw_aligned) {
      const std::size_t tot_w = d_in * d_g;
      accum_2d_strided_kernel<T><<<static_cast<unsigned int>((tot_w + 255) / 256), 256, 0, ctx.stream()>>>(
          dW_tmp, dw_ld, dW_emb, d_g, d_in, d_g);
      FERMINET_CUDA_LAUNCH_CHECK();
    }
    return;
  }

  // Fallback for ultra-large atom counts (`d_in > 2048`, `na > 511`):
  if (want_kfac) {
    auto& kp = (*kfac_stats)[emb_ref.blk_idx].kron[0];
    const T inv_bn = static_cast<T>(1.0 / static_cast<double>(B_total * ne));
    const T two_inv_bn = static_cast<T>(2.0 / static_cast<double>(B_total * ne));
    sparse_embed_kfac_A_kernel<T><<<static_cast<unsigned int>((B_c * ne * 32 + 127) / 128), 128, 0, ctx.stream()>>>(
        B_c, ne, d_atom, d1_in, inv_bn, d_spins, g.en_row_ptr, g.en_col_idx, f_en_val, kp.A_view());
    FERMINET_CUDA_LAUNCH_CHECK();
    blas::gemm<T>(ctx, dg_cur, dg_cur, kp.G_view(), two_inv_bn, T(1), blas::Transpose::kTrans,
                  blas::Transpose::kNoTrans);
  }

  if (want_spring) {
    sparse_embed_spring_O_kernel<T><<<static_cast<unsigned int>((B_c * d_g + 255) / 256), 256, 0, ctx.stream()>>>(
        B_c, ne, d_atom, d1_in, d_g, emb_ref.off_w, d_spins, g.en_row_ptr, g.en_col_idx, f_en_val, dg_cur.data(),
        spring_buf);
    FERMINET_CUDA_LAUNCH_CHECK();
  }

  if (want_grad) {
    T* dW_emb = eff_grad_acc + emb_ref.off_w;
    if (d_g > 0) {
      sparse_embed_dw_spin_kernel<T><<<static_cast<unsigned int>(d_g), 256, 0, ctx.stream()>>>(
          B_c, ne, d1_in, d_g, d_spins, dg_cur.data(), linear_walker_weights, dW_emb);
      FERMINET_CUDA_LAUNCH_CHECK();
    }
    if (g.E_en_total > 0) {
      sparse_embed_dw_atoms_kernel<T>
          <<<static_cast<unsigned int>((g.E_en_total * d_g + 255) / 256), 256, 0, ctx.stream()>>>(
              g.E_en_total, ne, d_atom, d_g, g.en_edge_bi, g.en_col_idx, f_en_val, dg_cur.data(), linear_walker_weights,
              dW_emb);
      FERMINET_CUDA_LAUNCH_CHECK();
    }
  }
}

// =============================================================================
// 5. Active-Edge Pair RBFs & Cutoff 8-Plane Jets (Fixed-Cap & Compacted CSR)
// =============================================================================

/// Fixed-cap unordered-edge primal RBFs (`[B_c * upair_cap, 32]`, zeroing inactive slots)
/// plus optional `pair_d1_u [B_c * upair_cap, 16]` and `c_val_u [B_c * upair_cap]`.
template <typename T>
__global__ void build_active_upair_rbf_fixed_cap_kernel(std::size_t B_c,
                                                        std::size_t ne,
                                                        std::size_t upair_cap,
                                                        T cutoff,
                                                        const T* __restrict__ d_R,
                                                        const T* __restrict__ d_spins,
                                                        const int* __restrict__ edge_cnt,
                                                        const std::uint32_t* __restrict__ upair_ab,
                                                        T* __restrict__ pair_f_u_out,
                                                        T* __restrict__ pair_d1_u_out,
                                                        T* __restrict__ c_val_u_out) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t up_tot = idx >> 5;
  if (up_tot >= B_c * upair_cap)
    return;
  const int m = static_cast<int>(idx & 31);
  const std::size_t b = up_tot / upair_cap;
  const int u_loc = static_cast<int>(up_tot % upair_cap);

  if (u_loc >= edge_cnt[b]) {
    pair_f_u_out[idx] = T(0);
    if (pair_d1_u_out != nullptr && m < 16)
      pair_d1_u_out[up_tot * 16 + m] = T(0);
    if (c_val_u_out != nullptr && m == 0)
      c_val_u_out[up_tot] = T(0);
    return;
  }

  const std::uint32_t ab = upair_ab[up_tot];
  const std::size_t i = static_cast<std::size_t>(ab >> 16);
  const std::size_t j = static_cast<std::size_t>(ab & 0xffffu);

  const T* ri = d_R + (b * ne + i) * 3;
  const T* rj = d_R + (b * ne + j) * 3;
  const T vx = rj[0] - ri[0], vy = rj[1] - ri[1], vz = rj[2] - ri[2];
  const T u_sq = vx * vx + vy * vy + vz * vz;

  if (c_val_u_out != nullptr && m == 0) {
    T g = T(0), g1 = T(0), g2 = T(0);
    fir_math::eval_p4_cutoff_u<T>(u_sq, cutoff, g, g1, g2);
    c_val_u_out[up_tot] = g;
  }

  const int off = (d_spins[i] * d_spins[j] > T(0)) ? 0 : static_cast<int>(fir_math::kNumRbfPerSpin);
  const int k = m - off;
  if (k < 0 || k >= static_cast<int>(fir_math::kNumRbfPerSpin)) {
    pair_f_u_out[idx] = T(0);
    return;
  }
  T val = T(0), d1 = T(0);
  fir_math::eval_rbf_single<T>(k, u_sq, val, (pair_d1_u_out != nullptr) ? &d1 : nullptr, nullptr);
  pair_f_u_out[idx] = val;
  if (pair_d1_u_out != nullptr) {
    pair_d1_u_out[up_tot * 16 + static_cast<std::size_t>(k)] = d1;
  }
}

/// Compacted exact-CSR unordered-edge primal RBFs (`[E_u_total, 32]`), optional `pair_d1_u`, `c_val_u`.
template <typename T>
__global__ void build_active_upair_rbf_csr_kernel(std::size_t E_u_total,
                                                  std::size_t ne,
                                                  T cutoff,
                                                  const T* __restrict__ d_R,
                                                  const T* __restrict__ d_spins,
                                                  const int* __restrict__ upair_w,
                                                  const std::uint32_t* __restrict__ upair_ab,
                                                  T* __restrict__ pair_f_u_out,
                                                  T* __restrict__ pair_d1_u_out,
                                                  T* __restrict__ c_val_u_out) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t u = idx >> 5;
  if (u >= E_u_total)
    return;
  const int m = static_cast<int>(idx & 31);

  const std::size_t b = static_cast<std::size_t>(upair_w[u]);
  const std::uint32_t ab = upair_ab[u];
  const std::size_t i = static_cast<std::size_t>(ab >> 16);
  const std::size_t j = static_cast<std::size_t>(ab & 0xffffu);

  const T* ri = d_R + (b * ne + i) * 3;
  const T* rj = d_R + (b * ne + j) * 3;
  const T vx = rj[0] - ri[0], vy = rj[1] - ri[1], vz = rj[2] - ri[2];
  const T u_sq = vx * vx + vy * vy + vz * vz;

  if (c_val_u_out != nullptr && m == 0) {
    T g = T(0), g1 = T(0), g2 = T(0);
    fir_math::eval_p4_cutoff_u<T>(u_sq, cutoff, g, g1, g2);
    c_val_u_out[u] = g;
  }

  const int off = (d_spins[i] * d_spins[j] > T(0)) ? 0 : static_cast<int>(fir_math::kNumRbfPerSpin);
  const int k = m - off;
  if (k < 0 || k >= static_cast<int>(fir_math::kNumRbfPerSpin)) {
    pair_f_u_out[idx] = T(0);
    return;
  }
  T val = T(0), d1 = T(0);
  fir_math::eval_rbf_single<T>(k, u_sq, val, (pair_d1_u_out != nullptr) ? &d1 : nullptr, nullptr);
  pair_f_u_out[idx] = val;
  if (pair_d1_u_out != nullptr) {
    pair_d1_u_out[u * 16 + static_cast<std::size_t>(k)] = d1;
  }
}

/// Compacted exact-CSR 8-plane unordered-edge RBFs (`[E_u_total, 8, 32]`) + optional `c_8p_u [E_u_total, 8]`!
/// Layout of `pair_rbf_8p_u`: row-major `[E_u_total * 8, 32]` so `b_8p_u = pair_rbf_8p_u @ pair_w_cat`
/// is ONE single cuBLAS GEMM with exact row count `8 * E_u_total`!
template <typename T>
__global__ void build_active_upair_rbf_8p_csr_kernel(std::size_t E_u_total,
                                                     std::size_t ne,
                                                     T ee_cutoff,
                                                     const T* __restrict__ d_R,
                                                     const T* __restrict__ d_spins,
                                                     const T* __restrict__ d_metric,
                                                     const int* __restrict__ upair_w,
                                                     const std::uint32_t* __restrict__ upair_ab,
                                                     T* __restrict__ pair_rbf_8p_out,
                                                     T* __restrict__ c_8p_out) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t u = idx >> 5;
  if (u >= E_u_total)
    return;
  const int m = static_cast<int>(idx & 31);

  const std::size_t b = static_cast<std::size_t>(upair_w[u]);
  const std::uint32_t ab = upair_ab[u];
  const std::size_t i = static_cast<std::size_t>(ab >> 16);
  const std::size_t j = static_cast<std::size_t>(ab & 0xffffu);

  T u_sq = T(0), du_i[3], du_j[3], du_sq = T(0), du_lap = T(0);
  fir_math::eval_pair_u_derivs<T>(b, i, j, ne, d_R, d_metric, u_sq, du_i, du_j, du_sq, du_lap);

  if (c_8p_out != nullptr && m == 0) {
    T cg = T(0), c1 = T(0), c2 = T(0);
    fir_math::eval_p4_cutoff_u<T>(u_sq, ee_cutoff, cg, c1, c2);
    T* cd = c_8p_out + u * 8;
    cd[0] = cg;
    cd[1] = c1 * du_i[0];
    cd[2] = c1 * du_i[1];
    cd[3] = c1 * du_i[2];
    cd[4] = c1 * du_j[0];
    cd[5] = c1 * du_j[1];
    cd[6] = c1 * du_j[2];
    cd[7] = fir_math::fma_t(c1, du_lap, c2 * du_sq);
  }

  T* dst_u = pair_rbf_8p_out + u * (8 * fir_math::kPairFeatDim);
  const int off = (d_spins[i] * d_spins[j] > T(0)) ? 0 : static_cast<int>(fir_math::kNumRbfPerSpin);
  const int k = m - off;
  if (k < 0 || k >= static_cast<int>(fir_math::kNumRbfPerSpin)) {
#pragma unroll
    for (int pl = 0; pl < 8; ++pl) {
      dst_u[static_cast<std::size_t>(pl) * fir_math::kPairFeatDim + static_cast<std::size_t>(m)] = T(0);
    }
    return;
  }

  T val = T(0), d1 = T(0), d2 = T(0);
  fir_math::eval_rbf_single<T>(k, u_sq, val, &d1, &d2);
  dst_u[0 * fir_math::kPairFeatDim + static_cast<std::size_t>(m)] = val;
#pragma unroll
  for (int c = 0; c < 3; ++c) {
    dst_u[static_cast<std::size_t>(1 + c) * fir_math::kPairFeatDim + static_cast<std::size_t>(m)] = du_i[c] * d1;
    dst_u[static_cast<std::size_t>(4 + c) * fir_math::kPairFeatDim + static_cast<std::size_t>(m)] = du_j[c] * d1;
  }
  dst_u[7 * fir_math::kPairFeatDim + static_cast<std::size_t>(m)] = fir_math::fma_t(d1, du_lap, d2 * du_sq);
}

// =============================================================================
// 6. Cutoff-Aware Orbital Envelopes (`kNull`, `kIsotropic`, `kBottleneck`, `kDiagonal`, `kFull`)
// =============================================================================

namespace env_detail {

template <typename T>
__device__ __forceinline__ void scaled_norm_5p(const T u_val[3],
                                               const T u_grad[3][3],
                                               T& r_val,
                                               T r_grad[3],
                                               T& r_lap) {
  const T r2 = u_val[0] * u_val[0] + u_val[1] * u_val[1] + u_val[2] * u_val[2];
  const T r = fir_math::sqrt_t(r2);
  r_val = r;
  constexpr T kTiny = std::is_same_v<T, float> ? static_cast<T>(1e-30f) : static_cast<T>(1e-30);
  if (r <= kTiny) {
    r_grad[0] = r_grad[1] = r_grad[2] = T(0);
    r_lap = T(0);
    return;
  }
  const T inv_r = T(1) / r;
  T gu_frob2 = T(0), gr_n2 = T(0);
#pragma unroll
  for (int d = 0; d < 3; ++d) {
    const T g0 = u_grad[d][0], g1 = u_grad[d][1], g2 = u_grad[d][2];
    gu_frob2 += g0 * g0 + g1 * g1 + g2 * g2;
    const T grd = (u_val[0] * g0 + u_val[1] * g1 + u_val[2] * g2) * inv_r;
    r_grad[d] = grd;
    gr_n2 += grd * grd;
  }
  r_lap = (gu_frob2 - gr_n2) * inv_r;
}

template <typename T, bool HasCutoff, int kTileRows>
__global__ __launch_bounds__(256) void env_iso_cutoff_primal_tiled_kernel(std::size_t B_c,
                                                                          std::size_t ne_tot,
                                                                          std::size_t row_off,
                                                                          std::size_t n_el,
                                                                          std::size_t na,
                                                                          std::size_t D_out,
                                                                          T env_cutoff,
                                                                          const T* __restrict__ pi,
                                                                          const T* __restrict__ sigma,
                                                                          const T* __restrict__ r_ae_all,
                                                                          T* __restrict__ env_out) {
  constexpr int kAtomTile = 64;
  const std::size_t rows = B_c * n_el;
  const std::size_t row0 = static_cast<std::size_t>(blockIdx.x) * static_cast<std::size_t>(kTileRows);
  if (row0 >= rows)
    return;
  const int n_rows = (rows - row0 < static_cast<std::size_t>(kTileRows)) ? static_cast<int>(rows - row0) : kTileRows;
  const int tid = static_cast<int>(threadIdx.x);
  const std::size_t m = static_cast<std::size_t>(blockIdx.y) * 256u + static_cast<std::size_t>(tid);
  const bool valid_m = (m < D_out);

  __shared__ T s_r[kTileRows][kAtomTile];
  __shared__ T s_f[HasCutoff ? kTileRows : 1][HasCutoff ? kAtomTile : 1];
  __shared__ unsigned int s_act[HasCutoff ? kAtomTile : 1];
  __shared__ std::size_t s_bi[kTileRows];
  __shared__ double s_exp_tbl[std::is_same_v<T, double> ? 256 : 1];

  if constexpr (std::is_same_v<T, double>) {
    s_exp_tbl[tid] = fir_math::kExp2Tbl256[tid];
  }
  if (tid < n_rows) {
    const std::size_t row = row0 + static_cast<std::size_t>(tid);
    const std::size_t b =
        (rows <= 0xffffffffULL)
            ? static_cast<std::size_t>(static_cast<unsigned int>(row) / static_cast<unsigned int>(n_el))
            : (row / n_el);
    s_bi[tid] = b * ne_tot + row_off + (row - b * n_el);
  }
  __syncthreads();

  T acc[kTileRows];
#pragma unroll
  for (int u = 0; u < kTileRows; ++u)
    acc[u] = T(0);

  for (std::size_t I0 = 0; I0 < na; I0 += static_cast<std::size_t>(kAtomTile)) {
    const int n_at = (na - I0 < static_cast<std::size_t>(kAtomTile)) ? static_cast<int>(na - I0) : kAtomTile;
    if constexpr (HasCutoff) {
      if (tid < n_at)
        s_act[tid] = 0u;
      __syncthreads();
    }
    const int tot_load = kTileRows * n_at;
    for (int idx = tid; idx < tot_load; idx += 256) {
      const int u = idx / n_at;
      const int il = idx - u * n_at;
      if (u >= n_rows) {
        s_r[u][il] = T(0);
        continue;
      }
      const T r = r_ae_all[s_bi[u] * na + I0 + static_cast<std::size_t>(il)];
      s_r[u][il] = r;
      if constexpr (HasCutoff) {
        T fv = T(0);
        if (fir_math::eval_p4_cutoff_val_from_r<T>(r, env_cutoff, fv)) {
          s_f[u][il] = fv;
          atomicOr(&s_act[il], 1u << u);
        } else {
          s_f[u][il] = T(0);
        }
      }
    }
    __syncthreads();

    if (valid_m) {
      for (int il = 0; il < n_at; ++il) {
        if constexpr (HasCutoff) {
          const unsigned int amask = s_act[il];
          if (amask == 0u)
            continue;
          const std::size_t pm = (I0 + static_cast<std::size_t>(il)) * D_out + m;
          const T w = __ldg(pi + pm);
          const T ns_sc = fir_math::exp_env_scale<T>(__ldg(sigma + pm));
#pragma unroll
          for (int u = 0; u < kTileRows; ++u) {
            if (amask & (1u << u)) {
              acc[u] = fir_math::fma_t(w * s_f[u][il], fir_math::exp_env_eval<T>(ns_sc, s_r[u][il], s_exp_tbl), acc[u]);
            }
          }
        } else {
          const std::size_t pm = (I0 + static_cast<std::size_t>(il)) * D_out + m;
          const T w = __ldg(pi + pm);
          const T ns_sc = fir_math::exp_env_scale<T>(__ldg(sigma + pm));
#pragma unroll
          for (int u = 0; u < kTileRows; ++u) {
            acc[u] = fir_math::fma_t(w, fir_math::exp_env_eval<T>(ns_sc, s_r[u][il], s_exp_tbl), acc[u]);
          }
        }
      }
    }
    if (I0 + static_cast<std::size_t>(kAtomTile) < na)
      __syncthreads();
  }

  if (valid_m) {
#pragma unroll
    for (int u = 0; u < kTileRows; ++u) {
      if (u < n_rows) {
        env_out[(row0 + static_cast<std::size_t>(u)) * D_out + m] = acc[u];
      }
    }
  }
}

template <typename T>
__global__ void env_iso_cutoff_primal_kernel(std::size_t B_c,
                                             std::size_t ne_tot,
                                             std::size_t row_off,
                                             std::size_t n_el,
                                             std::size_t na,
                                             std::size_t D_out,
                                             T env_cutoff,
                                             const T* __restrict__ pi,
                                             const T* __restrict__ sigma,
                                             const T* __restrict__ r_ae_all,
                                             T* __restrict__ env_out) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t rows = B_c * n_el;
  if (idx >= rows * D_out)
    return;
  const std::size_t m = idx % D_out;
  const std::size_t row = idx / D_out;
  const std::size_t b = row / n_el;
  const std::size_t bi = b * ne_tot + row_off + (row % n_el);
  const T* r_ae = r_ae_all + bi * na;

  T acc = T(0);
  for (std::size_t I = 0; I < na; ++I) {
    const T r = r_ae[I];
    T f = T(1);
    if (env_cutoff > T(0)) {
      if (!fir_math::eval_p4_cutoff_val_from_r<T>(r, env_cutoff, f))
        continue;
    }
    const std::size_t pm = I * D_out + m;
    acc = fir_math::fma_t(pi[pm] * f, fir_math::exp_t(-sigma[pm] * r), acc);
  }
  env_out[idx] = acc;
}

template <typename T>
__global__ void env_diag_cutoff_primal_kernel(std::size_t B_c,
                                              std::size_t ne_tot,
                                              std::size_t row_off,
                                              std::size_t n_el,
                                              std::size_t na,
                                              std::size_t D_out,
                                              T env_cutoff,
                                              const T* __restrict__ pi,
                                              const T* __restrict__ sigma,
                                              const T* __restrict__ ae_all,
                                              T* __restrict__ env_out) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t rows = B_c * n_el;
  if (idx >= rows * D_out)
    return;
  const std::size_t m = idx % D_out;
  const std::size_t row = idx / D_out;
  const std::size_t b = row / n_el;
  const std::size_t bi = b * ne_tot + row_off + (row % n_el);
  const T* ae_e = ae_all + bi * na * 3;

  double acc = 0.0;
  for (std::size_t I = 0; I < na; ++I) {
    const T ux_t = ae_e[I * 3 + 0], uy_t = ae_e[I * 3 + 1], uz_t = ae_e[I * 3 + 2];
    T f = T(1);
    if (env_cutoff > T(0)) {
      T g1 = T(0), g2 = T(0);
      if (!fir_math::eval_p4_cutoff_u<T>(ux_t * ux_t + uy_t * uy_t + uz_t * uz_t, env_cutoff, f, g1, g2)) {
        continue;
      }
    }
    const double vx = static_cast<double>(ux_t) * static_cast<double>(sigma[(I * 3 + 0) * D_out + m]);
    const double vy = static_cast<double>(uy_t) * static_cast<double>(sigma[(I * 3 + 1) * D_out + m]);
    const double vz = static_cast<double>(uz_t) * static_cast<double>(sigma[(I * 3 + 2) * D_out + m]);
    acc += static_cast<double>(pi[I * D_out + m]) * exp(-sqrt(vx * vx + vy * vy + vz * vz)) * static_cast<double>(f);
  }
  env_out[idx] = static_cast<T>(acc);
}

template <typename T>
__global__ void env_full_cutoff_primal_kernel(std::size_t B_c,
                                              std::size_t ne_tot,
                                              std::size_t row_off,
                                              std::size_t n_el,
                                              std::size_t na,
                                              std::size_t D_out,
                                              T env_cutoff,
                                              const T* __restrict__ pi,
                                              const T* __restrict__ sigma,
                                              const T* __restrict__ ae_all,
                                              T* __restrict__ env_out) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t rows = B_c * n_el;
  if (idx >= rows * D_out)
    return;
  const std::size_t m = idx % D_out;
  const std::size_t row = idx / D_out;
  const std::size_t b = row / n_el;
  const std::size_t bi = b * ne_tot + row_off + (row % n_el);
  const T* ae_e = ae_all + bi * na * 3;

  double acc = 0.0;
  for (std::size_t I = 0; I < na; ++I) {
    const T ux_t = ae_e[I * 3 + 0], uy_t = ae_e[I * 3 + 1], uz_t = ae_e[I * 3 + 2];
    T f = T(1);
    if (env_cutoff > T(0)) {
      T g1 = T(0), g2 = T(0);
      if (!fir_math::eval_p4_cutoff_u<T>(ux_t * ux_t + uy_t * uy_t + uz_t * uz_t, env_cutoff, f, g1, g2)) {
        continue;
      }
    }
    const double ux = static_cast<double>(ux_t);
    const double uy = static_cast<double>(uy_t);
    const double uz = static_cast<double>(uz_t);
    double u[3];
#pragma unroll
    for (int beta = 0; beta < 3; ++beta) {
      u[beta] = ux * static_cast<double>(sigma[((0 * 3 + beta) * na + I) * D_out + m]) +
                uy * static_cast<double>(sigma[((1 * 3 + beta) * na + I) * D_out + m]) +
                uz * static_cast<double>(sigma[((2 * 3 + beta) * na + I) * D_out + m]);
    }
    acc += static_cast<double>(pi[I * D_out + m]) * exp(-sqrt(u[0] * u[0] + u[1] * u[1] + u[2] * u[2])) *
           static_cast<double>(f);
  }
  env_out[idx] = static_cast<T>(acc);
}

template <typename T, bool HasCutoff, int kTileRows>
__global__ __launch_bounds__(256) void env_iso_cutoff_5p_jet_tiled_kernel(std::size_t B_c,
                                                                          std::size_t ne_tot,
                                                                          std::size_t row_off,
                                                                          std::size_t n_el,
                                                                          std::size_t na,
                                                                          std::size_t D_out,
                                                                          T env_cutoff,
                                                                          const T* __restrict__ pi,
                                                                          const T* __restrict__ sigma,
                                                                          ConstDeviceJetView<T> rae_loc_5p,
                                                                          DeviceJetView<T> env_5p_out) {
  constexpr int kAtomTile = 32;
  const std::size_t rows = B_c * n_el;
  const std::size_t row0 = static_cast<std::size_t>(blockIdx.x) * static_cast<std::size_t>(kTileRows);
  if (row0 >= rows)
    return;
  const int n_rows = (rows - row0 < static_cast<std::size_t>(kTileRows)) ? static_cast<int>(rows - row0) : kTileRows;
  const int tid = static_cast<int>(threadIdx.x);
  const std::size_t m = static_cast<std::size_t>(blockIdx.y) * 256u + static_cast<std::size_t>(tid);
  const bool valid_m = (m < D_out);

  __shared__ T s_r[kTileRows][kAtomTile];
  __shared__ T s_rg0[kTileRows][kAtomTile];
  __shared__ T s_rg1[kTileRows][kAtomTile];
  __shared__ T s_rg2[kTileRows][kAtomTile];
  __shared__ T s_rl[kTileRows][kAtomTile];
  __shared__ T s_gn2[kTileRows][kAtomTile];
  __shared__ T s_f[HasCutoff ? kTileRows : 1][HasCutoff ? kAtomTile : 1];
  __shared__ T s_fr[HasCutoff ? kTileRows : 1][HasCutoff ? kAtomTile : 1];
  __shared__ T s_frr[HasCutoff ? kTileRows : 1][HasCutoff ? kAtomTile : 1];
  __shared__ unsigned int s_act[HasCutoff ? kAtomTile : 1];
  __shared__ std::size_t s_bi[kTileRows];
  __shared__ double s_exp_tbl[std::is_same_v<T, double> ? 256 : 1];

  if constexpr (std::is_same_v<T, double>) {
    s_exp_tbl[tid] = fir_math::kExp2Tbl256[tid];
  }
  if (tid < n_rows) {
    const std::size_t row = row0 + static_cast<std::size_t>(tid);
    const std::size_t b =
        (rows <= 0xffffffffULL)
            ? static_cast<std::size_t>(static_cast<unsigned int>(row) / static_cast<unsigned int>(n_el))
            : (row / n_el);
    s_bi[tid] = b * ne_tot + row_off + (row - b * n_el);
  }
  __syncthreads();

  T v[kTileRows], g0[kTileRows], g1[kTileRows], g2[kTileRows], lp[kTileRows];
#pragma unroll
  for (int u = 0; u < kTileRows; ++u) {
    v[u] = T(0);
    g0[u] = T(0);
    g1[u] = T(0);
    g2[u] = T(0);
    lp[u] = T(0);
  }

  for (std::size_t I0 = 0; I0 < na; I0 += static_cast<std::size_t>(kAtomTile)) {
    const int n_at = (na - I0 < static_cast<std::size_t>(kAtomTile)) ? static_cast<int>(na - I0) : kAtomTile;
    if constexpr (HasCutoff) {
      if (tid < n_at)
        s_act[tid] = 0u;
      __syncthreads();
    }
    const int tot_load = kTileRows * n_at;
    for (int idx = tid; idx < tot_load; idx += 256) {
      const int u = idx / n_at;
      const int il = idx - u * n_at;
      if (u >= n_rows) {
        s_r[u][il] = T(0);
        s_rg0[u][il] = T(0);
        s_rg1[u][il] = T(0);
        s_rg2[u][il] = T(0);
        s_rl[u][il] = T(0);
        s_gn2[u][il] = T(0);
        continue;
      }
      const std::size_t bi = s_bi[u];
      const std::size_t I = I0 + static_cast<std::size_t>(il);
      const T r = rae_loc_5p.val_ptr(bi)[I];
      s_r[u][il] = r;
      if constexpr (HasCutoff) {
        T f = T(0), fr = T(0), frr = T(0);
        if (fir_math::eval_p4_cutoff_derivs_from_r<T>(r, env_cutoff, f, fr, frr)) {
          s_f[u][il] = f;
          s_fr[u][il] = fr;
          s_frr[u][il] = frr;
          const T r0 = rae_loc_5p.grad_ptr(bi, 0)[I];
          const T r1 = rae_loc_5p.grad_ptr(bi, 1)[I];
          const T r2 = rae_loc_5p.grad_ptr(bi, 2)[I];
          s_rg0[u][il] = r0;
          s_rg1[u][il] = r1;
          s_rg2[u][il] = r2;
          s_rl[u][il] = rae_loc_5p.lap_ptr(bi)[I];
          s_gn2[u][il] = r0 * r0 + r1 * r1 + r2 * r2;
          atomicOr(&s_act[il], 1u << u);
        }
      } else {
        const T r0 = rae_loc_5p.grad_ptr(bi, 0)[I];
        const T r1 = rae_loc_5p.grad_ptr(bi, 1)[I];
        const T r2 = rae_loc_5p.grad_ptr(bi, 2)[I];
        s_rg0[u][il] = r0;
        s_rg1[u][il] = r1;
        s_rg2[u][il] = r2;
        s_rl[u][il] = rae_loc_5p.lap_ptr(bi)[I];
        s_gn2[u][il] = r0 * r0 + r1 * r1 + r2 * r2;
      }
    }
    __syncthreads();

    if (valid_m) {
      for (int il = 0; il < n_at; ++il) {
        if constexpr (HasCutoff) {
          const unsigned int amask = s_act[il];
          if (amask == 0u)
            continue;
          const std::size_t pm = (I0 + static_cast<std::size_t>(il)) * D_out + m;
          const T s = __ldg(sigma + pm);
          const T w = __ldg(pi + pm);
          const T ns_sc = fir_math::exp_env_scale<T>(s);
          const T s2 = s * s;
#pragma unroll
          for (int u = 0; u < kTileRows; ++u) {
            if (amask & (1u << u)) {
              const T e = w * fir_math::exp_env_eval<T>(ns_sc, s_r[u][il], s_exp_tbl);
              const T f = s_f[u][il];
              const T fr = s_fr[u][il];
              const T hp = e * (-s * f + fr);
              const T hpp = e * (s2 * f - T(2) * s * fr + s_frr[u][il]);
              v[u] += e * f;
              g0[u] = fir_math::fma_t(hp, s_rg0[u][il], g0[u]);
              g1[u] = fir_math::fma_t(hp, s_rg1[u][il], g1[u]);
              g2[u] = fir_math::fma_t(hp, s_rg2[u][il], g2[u]);
              lp[u] = fir_math::fma_t(hp, s_rl[u][il], fir_math::fma_t(hpp, s_gn2[u][il], lp[u]));
            }
          }
        } else {
          const std::size_t pm = (I0 + static_cast<std::size_t>(il)) * D_out + m;
          const T s = __ldg(sigma + pm);
          const T w = __ldg(pi + pm);
          const T ns_sc = fir_math::exp_env_scale<T>(s);
          const T s2 = s * s;
#pragma unroll
          for (int u = 0; u < kTileRows; ++u) {
            const T e = w * fir_math::exp_env_eval<T>(ns_sc, s_r[u][il], s_exp_tbl);
            const T df = -s * e;
            const T d2f = s2 * e;
            v[u] += e;
            g0[u] = fir_math::fma_t(df, s_rg0[u][il], g0[u]);
            g1[u] = fir_math::fma_t(df, s_rg1[u][il], g1[u]);
            g2[u] = fir_math::fma_t(df, s_rg2[u][il], g2[u]);
            lp[u] = fir_math::fma_t(df, s_rl[u][il], fir_math::fma_t(d2f, s_gn2[u][il], lp[u]));
          }
        }
      }
    }
    if (I0 + static_cast<std::size_t>(kAtomTile) < na)
      __syncthreads();
  }

  if (valid_m) {
#pragma unroll
    for (int u = 0; u < kTileRows; ++u) {
      if (u < n_rows) {
        const std::size_t row = row0 + static_cast<std::size_t>(u);
        env_5p_out.val_ptr(row)[m] = v[u];
        env_5p_out.grad_ptr(row, 0)[m] = g0[u];
        env_5p_out.grad_ptr(row, 1)[m] = g1[u];
        env_5p_out.grad_ptr(row, 2)[m] = g2[u];
        env_5p_out.lap_ptr(row)[m] = lp[u];
      }
    }
  }
}

// -----------------------------------------------------------------------------
// Fused Native-`T` (`exp2_ftz_f32` / `exp_fp64_tbl256`) Row-Tiled
// Isotropic Envelope Kernels (Primal, 5-Plane Jet, 1st-Order Coord VJP, Param VJP + KFAC)
// -----------------------------------------------------------------------------

template <typename T>
struct alignas(16) EnvRDirPack {
  T r, d0, d1, d2;
};

template <typename T>
__device__ __forceinline__ void store_rdir(EnvRDirPack<T>& dst, T r, T d0, T d1, T d2) {
  if constexpr (std::is_same_v<T, float>) {
    *reinterpret_cast<float4*>(&dst) = make_float4(r, d0, d1, d2);
  } else {
    *reinterpret_cast<double2*>(&dst.r) = make_double2(r, d0);
    *reinterpret_cast<double2*>(&dst.d1) = make_double2(d1, d2);
  }
}

template <typename T>
__device__ __forceinline__ void load_rdir(const EnvRDirPack<T>& src, T& r, T& d0, T& d1, T& d2) {
  if constexpr (std::is_same_v<T, float>) {
    const float4 v = *reinterpret_cast<const float4*>(&src);
    r = v.x;
    d0 = v.y;
    d1 = v.z;
    d2 = v.w;
  } else {
    const double2 a = *reinterpret_cast<const double2*>(&src.r);
    const double2 b = *reinterpret_cast<const double2*>(&src.d1);
    r = a.x;
    d0 = a.y;
    d1 = b.x;
    d2 = b.y;
  }
}

template <typename T, bool HasCutoff, int kTileRows, bool SaveCoord>
__global__ __launch_bounds__(256, 4) void fir_iso_env_plr_primal_tiled_kernel(std::size_t B_c,
                                                                              std::size_t ne,
                                                                              std::size_t na,
                                                                              std::size_t ns,
                                                                              std::size_t s0,
                                                                              std::size_t k_tot,
                                                                              std::size_t k_start,
                                                                              std::size_t K_det,
                                                                              std::size_t rank,
                                                                              std::size_t olr_ld,
                                                                              bool is_null_env,
                                                                              T env_cutoff,
                                                                              const T* __restrict__ pi,
                                                                              const T* __restrict__ sigma,
                                                                              const T* __restrict__ r_ae_all,
                                                                              ConstDeviceJetView<T> rae_loc_5p,
                                                                              const T* __restrict__ olr_ch,
                                                                              T* __restrict__ env_saved_out,
                                                                              T* __restrict__ env_coord_out,
                                                                              T* __restrict__ plr_out) {
  constexpr int kAtomTile = SaveCoord ? 32 : 64;
  const std::size_t rows = B_c * ns;
  const std::size_t mr_act = K_det * rank;
  const std::size_t mr_full = k_tot * rank;
  const std::size_t row0 = static_cast<std::size_t>(blockIdx.x) * static_cast<std::size_t>(kTileRows);
  if (row0 >= rows)
    return;
  const int n_rows = (rows - row0 < static_cast<std::size_t>(kTileRows)) ? static_cast<int>(rows - row0) : kTileRows;
  const int tid = static_cast<int>(threadIdx.x);
  const unsigned int col_a = blockIdx.y * 256u + static_cast<unsigned int>(tid);
  const bool valid_c = (static_cast<std::size_t>(col_a) < mr_act);

  __shared__ T s_r[SaveCoord ? 1 : kTileRows][SaveCoord ? 1 : kAtomTile];
  __shared__ EnvRDirPack<T> s_rd[SaveCoord ? kTileRows : 1][SaveCoord ? kAtomTile : 1];
  __shared__ T s_f[HasCutoff ? kTileRows : 1][HasCutoff ? kAtomTile : 1];
  __shared__ T s_fr[(HasCutoff && SaveCoord) ? kTileRows : 1][(HasCutoff && SaveCoord) ? kAtomTile : 1];
  __shared__ unsigned int s_act[HasCutoff ? kAtomTile : 1];
  __shared__ std::size_t s_b[kTileRows];
  __shared__ std::size_t s_ig[kTileRows];
  __shared__ std::size_t s_bi[kTileRows];
  __shared__ double s_exp_tbl[std::is_same_v<T, double> ? 256 : 1];

  if constexpr (std::is_same_v<T, double>) {
    s_exp_tbl[tid] = fir_math::kExp2Tbl256[tid];
  }
  if (tid < n_rows) {
    const std::size_t row = row0 + static_cast<std::size_t>(tid);
    const std::size_t b = (rows <= 0xffffffffULL)
                              ? static_cast<std::size_t>(static_cast<unsigned int>(row) / static_cast<unsigned int>(ns))
                              : (row / ns);
    const std::size_t ig = s0 + (row - b * ns);
    s_b[tid] = b;
    s_ig[tid] = ig;
    s_bi[tid] = b * ne + ig;
  }
  __syncthreads();

  T ev[kTileRows];
  T d0[SaveCoord ? kTileRows : 1];
  T d1[SaveCoord ? kTileRows : 1];
  T d2[SaveCoord ? kTileRows : 1];
#pragma unroll
  for (int u = 0; u < kTileRows; ++u) {
    ev[u] = is_null_env ? T(1) : T(0);
    if constexpr (SaveCoord) {
      d0[u] = T(0);
      d1[u] = T(0);
      d2[u] = T(0);
    }
  }

  const std::size_t col_f = k_start * rank + static_cast<std::size_t>(col_a);
  if (!is_null_env && na > 0) {
    for (std::size_t I0 = 0; I0 < na; I0 += static_cast<std::size_t>(kAtomTile)) {
      const int n_at = (na - I0 < static_cast<std::size_t>(kAtomTile)) ? static_cast<int>(na - I0) : kAtomTile;
      if constexpr (HasCutoff) {
        if (tid < n_at)
          s_act[tid] = 0u;
        __syncthreads();
      }
      const int tot_load = kTileRows * n_at;
      for (int idx = tid; idx < tot_load; idx += 256) {
        const int u = idx / n_at;
        const int il = idx - u * n_at;
        if (u >= n_rows) {
          if constexpr (SaveCoord) {
            store_rdir<T>(s_rd[u][il], T(0), T(0), T(0), T(0));
          } else {
            s_r[u][il] = T(0);
          }
          continue;
        }
        const std::size_t bi = s_bi[u];
        const std::size_t I = I0 + static_cast<std::size_t>(il);
        const T dist = SaveCoord ? rae_loc_5p.val_ptr(bi)[I] : r_ae_all[bi * na + I];
        if constexpr (HasCutoff) {
          if constexpr (SaveCoord) {
            T f = T(0), fr = T(0), frr = T(0);
            if (fir_math::eval_p4_cutoff_derivs_from_r<T>(dist, env_cutoff, f, fr, frr)) {
              s_f[u][il] = f;
              s_fr[u][il] = fr;
              store_rdir<T>(s_rd[u][il], dist, rae_loc_5p.grad_ptr(bi, 0)[I], rae_loc_5p.grad_ptr(bi, 1)[I],
                            rae_loc_5p.grad_ptr(bi, 2)[I]);
              atomicOr(&s_act[il], 1u << u);
            }
          } else {
            s_r[u][il] = dist;
            T f = T(0);
            if (fir_math::eval_p4_cutoff_val_from_r<T>(dist, env_cutoff, f)) {
              s_f[u][il] = f;
              atomicOr(&s_act[il], 1u << u);
            }
          }
        } else if constexpr (SaveCoord) {
          store_rdir<T>(s_rd[u][il], dist, rae_loc_5p.grad_ptr(bi, 0)[I], rae_loc_5p.grad_ptr(bi, 1)[I],
                        rae_loc_5p.grad_ptr(bi, 2)[I]);
        } else {
          s_r[u][il] = dist;
        }
      }
      __syncthreads();

      if (valid_c) {
        for (int il = 0; il < n_at; ++il) {
          if constexpr (HasCutoff) {
            const unsigned int amask = s_act[il];
            if (amask == 0u)
              continue;
            const std::size_t pm = (I0 + static_cast<std::size_t>(il)) * mr_full + col_f;
            const T w = __ldg(pi + pm);
            const T s = __ldg(sigma + pm);
            const T ns_sc = fir_math::exp_env_scale<T>(s);
#pragma unroll
            for (int u = 0; u < kTileRows; ++u) {
              if (amask & (1u << u)) {
                if constexpr (SaveCoord) {
                  T rv, dr0, dr1, dr2;
                  load_rdir<T>(s_rd[u][il], rv, dr0, dr1, dr2);
                  const T ex = w * fir_math::exp_env_eval<T>(ns_sc, rv, s_exp_tbl);
                  const T f = s_f[u][il];
                  ev[u] = fir_math::fma_t(ex, f, ev[u]);
                  const T hp = ex * (-s * f + s_fr[u][il]);
                  d0[u] = fir_math::fma_t(hp, dr0, d0[u]);
                  d1[u] = fir_math::fma_t(hp, dr1, d1[u]);
                  d2[u] = fir_math::fma_t(hp, dr2, d2[u]);
                } else {
                  const T ex = w * fir_math::exp_env_eval<T>(ns_sc, s_r[u][il], s_exp_tbl);
                  ev[u] = fir_math::fma_t(ex, s_f[u][il], ev[u]);
                }
              }
            }
          } else {
            const std::size_t pm = (I0 + static_cast<std::size_t>(il)) * mr_full + col_f;
            const T w = __ldg(pi + pm);
            const T s = __ldg(sigma + pm);
            const T ns_sc = fir_math::exp_env_scale<T>(s);
            const T sw = -s * w;
#pragma unroll
            for (int u = 0; u < kTileRows; ++u) {
              if constexpr (SaveCoord) {
                T rv, dr0, dr1, dr2;
                load_rdir<T>(s_rd[u][il], rv, dr0, dr1, dr2);
                const T e = fir_math::exp_env_eval<T>(ns_sc, rv, s_exp_tbl);
                ev[u] = fir_math::fma_t(w, e, ev[u]);
                const T hp = sw * e;
                d0[u] = fir_math::fma_t(hp, dr0, d0[u]);
                d1[u] = fir_math::fma_t(hp, dr1, d1[u]);
                d2[u] = fir_math::fma_t(hp, dr2, d2[u]);
              } else {
                const T e = fir_math::exp_env_eval<T>(ns_sc, s_r[u][il], s_exp_tbl);
                ev[u] = fir_math::fma_t(w, e, ev[u]);
              }
            }
          }
        }
      }
      if (I0 + static_cast<std::size_t>(kAtomTile) < na)
        __syncthreads();
    }
  }

  if (!valid_c)
    return;
  const unsigned int rank_u = static_cast<unsigned int>(rank);
  const unsigned int k = col_a / rank_u;
  const unsigned int r_idx = col_a % rank_u;
  const std::size_t src_col = (olr_ld == mr_act) ? static_cast<std::size_t>(col_a) : col_f;

#pragma unroll
  for (int u = 0; u < kTileRows; ++u) {
    if (u < n_rows) {
      const std::size_t row = row0 + static_cast<std::size_t>(u);
      const T lv = olr_ch[row * olr_ld + src_col];
      if (env_saved_out != nullptr)
        env_saved_out[row * mr_act + col_a] = ev[u];
      if constexpr (SaveCoord) {
        if (env_coord_out != nullptr) {
          T* ec = env_coord_out + row * (3u * mr_act);
          __stcs(&ec[0u * mr_act + col_a], d0[u]);
          __stcs(&ec[1u * mr_act + col_a], d1[u]);
          __stcs(&ec[2u * mr_act + col_a], d2[u]);
        }
      }
      plr_out[((s_b[u] * K_det + k) * ne + s_ig[u]) * rank + r_idx] = lv * ev[u];
    }
  }
}

template <typename T, bool HasCutoff, int kTileRows, bool SaveCoord>
__global__ __launch_bounds__(256) void fir_iso_env_1e_and_lowrank_A_primal_tiled_kernel(
    std::size_t B_c,
    std::size_t ne,
    std::size_t na,
    std::size_t ns,
    std::size_t s0,
    std::size_t k_tot,
    std::size_t k_start,
    std::size_t K_det,
    std::size_t rank,
    std::size_t o1_ld,
    bool is_null_env,
    bool use_smem_plr,
    T env_cutoff,
    const T* o1_ch,
    const T* __restrict__ bias,
    const T* __restrict__ pi,
    const T* __restrict__ sigma,
    const T* __restrict__ r_ae_all,
    ConstDeviceJetView<T> rae_loc_5p,
    const T* __restrict__ plr_in,
    const T* __restrict__ v_active,
    T* o1_biased_out,
    T* __restrict__ env_saved_out,
    T* __restrict__ env_coord_out,
    T* __restrict__ full_A_out) {
  constexpr int kAtomTile = SaveCoord ? 32 : 64;
  const std::size_t rows = B_c * ns;
  const std::size_t m1_act = K_det * ne;
  const std::size_t m1_full = k_tot * ne;
  const std::size_t row0 = static_cast<std::size_t>(blockIdx.x) * static_cast<std::size_t>(kTileRows);
  if (row0 >= rows)
    return;
  const int n_rows = (rows - row0 < static_cast<std::size_t>(kTileRows)) ? static_cast<int>(rows - row0) : kTileRows;
  const int tid = static_cast<int>(threadIdx.x);
  const unsigned int col_base = blockIdx.y * 256u;
  const unsigned int col_a = col_base + static_cast<unsigned int>(tid);
  const bool valid_c = (static_cast<std::size_t>(col_a) < m1_act);

  extern __shared__ unsigned char smem_dyn[];
  T* s_plr = reinterpret_cast<T*>(smem_dyn);

  __shared__ T s_r[SaveCoord ? 1 : kTileRows][SaveCoord ? 1 : kAtomTile];
  __shared__ EnvRDirPack<T> s_rd[SaveCoord ? kTileRows : 1][SaveCoord ? kAtomTile : 1];
  __shared__ T s_f[HasCutoff ? kTileRows : 1][HasCutoff ? kAtomTile : 1];
  __shared__ T s_fr[(HasCutoff && SaveCoord) ? kTileRows : 1][(HasCutoff && SaveCoord) ? kAtomTile : 1];
  __shared__ unsigned int s_act[HasCutoff ? kAtomTile : 1];
  __shared__ std::size_t s_b[kTileRows];
  __shared__ std::size_t s_ig[kTileRows];
  __shared__ std::size_t s_bi[kTileRows];
  __shared__ double s_exp_tbl[std::is_same_v<T, double> ? 256 : 1];

  if constexpr (std::is_same_v<T, double>) {
    s_exp_tbl[tid] = fir_math::kExp2Tbl256[tid];
  }
  if (tid < n_rows) {
    const std::size_t row = row0 + static_cast<std::size_t>(tid);
    const std::size_t b = (rows <= 0xffffffffULL)
                              ? static_cast<std::size_t>(static_cast<unsigned int>(row) / static_cast<unsigned int>(ns))
                              : (row / ns);
    const std::size_t ig = s0 + (row - b * ns);
    s_b[tid] = b;
    s_ig[tid] = ig;
    s_bi[tid] = b * ne + ig;
  }
  __syncthreads();

  const unsigned int ne_u = static_cast<unsigned int>(ne);
  const unsigned int rank_u = static_cast<unsigned int>(rank);
  const unsigned int k_min = col_base / ne_u;
  const unsigned int col_end =
      (static_cast<std::size_t>(col_base) + 256u < m1_act) ? (col_base + 255u) : static_cast<unsigned int>(m1_act - 1u);
  const unsigned int k_max = col_end / ne_u;
  const unsigned int n_k_blk = k_max - k_min + 1u;
  const unsigned int kr_blk = n_k_blk * rank_u;

  if (use_smem_plr && plr_in != nullptr && v_active != nullptr && rank > 0) {
    const unsigned int tot_p = static_cast<unsigned int>(n_rows) * kr_blk;
    for (unsigned int idx = static_cast<unsigned int>(tid); idx < tot_p; idx += 256u) {
      const unsigned int u = idx / kr_blk;
      const unsigned int rem = idx - u * kr_blk;
      const unsigned int kl = rem / rank_u;
      const unsigned int r_idx = rem - kl * rank_u;
      s_plr[idx] = plr_in[((s_b[u] * K_det + (k_min + kl)) * ne + s_ig[u]) * rank + r_idx];
    }
  }

  T ev[kTileRows];
  T d0[SaveCoord ? kTileRows : 1];
  T d1[SaveCoord ? kTileRows : 1];
  T d2[SaveCoord ? kTileRows : 1];
#pragma unroll
  for (int u = 0; u < kTileRows; ++u) {
    ev[u] = is_null_env ? T(1) : T(0);
    if constexpr (SaveCoord) {
      d0[u] = T(0);
      d1[u] = T(0);
      d2[u] = T(0);
    }
  }

  const std::size_t col_f = k_start * ne + static_cast<std::size_t>(col_a);
  if (!is_null_env && na > 0) {
    for (std::size_t I0 = 0; I0 < na; I0 += static_cast<std::size_t>(kAtomTile)) {
      const int n_at = (na - I0 < static_cast<std::size_t>(kAtomTile)) ? static_cast<int>(na - I0) : kAtomTile;
      if constexpr (HasCutoff) {
        if (tid < n_at)
          s_act[tid] = 0u;
        __syncthreads();
      }
      const int tot_load = kTileRows * n_at;
      for (int idx = tid; idx < tot_load; idx += 256) {
        const int u = idx / n_at;
        const int il = idx - u * n_at;
        if (u >= n_rows) {
          if constexpr (SaveCoord) {
            store_rdir<T>(s_rd[u][il], T(0), T(0), T(0), T(0));
          } else {
            s_r[u][il] = T(0);
          }
          continue;
        }
        const std::size_t bi = s_bi[u];
        const std::size_t I = I0 + static_cast<std::size_t>(il);
        const T dist = SaveCoord ? rae_loc_5p.val_ptr(bi)[I] : r_ae_all[bi * na + I];
        if constexpr (HasCutoff) {
          if constexpr (SaveCoord) {
            T f = T(0), fr = T(0), frr = T(0);
            if (fir_math::eval_p4_cutoff_derivs_from_r<T>(dist, env_cutoff, f, fr, frr)) {
              s_f[u][il] = f;
              s_fr[u][il] = fr;
              store_rdir<T>(s_rd[u][il], dist, rae_loc_5p.grad_ptr(bi, 0)[I], rae_loc_5p.grad_ptr(bi, 1)[I],
                            rae_loc_5p.grad_ptr(bi, 2)[I]);
              atomicOr(&s_act[il], 1u << u);
            }
          } else {
            s_r[u][il] = dist;
            T f = T(0);
            if (fir_math::eval_p4_cutoff_val_from_r<T>(dist, env_cutoff, f)) {
              s_f[u][il] = f;
              atomicOr(&s_act[il], 1u << u);
            }
          }
        } else if constexpr (SaveCoord) {
          store_rdir<T>(s_rd[u][il], dist, rae_loc_5p.grad_ptr(bi, 0)[I], rae_loc_5p.grad_ptr(bi, 1)[I],
                        rae_loc_5p.grad_ptr(bi, 2)[I]);
        } else {
          s_r[u][il] = dist;
        }
      }
      __syncthreads();

      if (valid_c) {
        for (int il = 0; il < n_at; ++il) {
          if constexpr (HasCutoff) {
            const unsigned int amask = s_act[il];
            if (amask == 0u)
              continue;
            const std::size_t pm = (I0 + static_cast<std::size_t>(il)) * m1_full + col_f;
            const T w = __ldg(pi + pm);
            const T s = __ldg(sigma + pm);
            const T ns_sc = fir_math::exp_env_scale<T>(s);
#pragma unroll
            for (int u = 0; u < kTileRows; ++u) {
              if (amask & (1u << u)) {
                if constexpr (SaveCoord) {
                  T rv, dr0, dr1, dr2;
                  load_rdir<T>(s_rd[u][il], rv, dr0, dr1, dr2);
                  const T ex = w * fir_math::exp_env_eval<T>(ns_sc, rv, s_exp_tbl);
                  const T f = s_f[u][il];
                  ev[u] = fir_math::fma_t(ex, f, ev[u]);
                  const T hp = ex * (-s * f + s_fr[u][il]);
                  d0[u] = fir_math::fma_t(hp, dr0, d0[u]);
                  d1[u] = fir_math::fma_t(hp, dr1, d1[u]);
                  d2[u] = fir_math::fma_t(hp, dr2, d2[u]);
                } else {
                  const T ex = w * fir_math::exp_env_eval<T>(ns_sc, s_r[u][il], s_exp_tbl);
                  ev[u] = fir_math::fma_t(ex, s_f[u][il], ev[u]);
                }
              }
            }
          } else {
            const std::size_t pm = (I0 + static_cast<std::size_t>(il)) * m1_full + col_f;
            const T w = __ldg(pi + pm);
            const T s = __ldg(sigma + pm);
            const T ns_sc = fir_math::exp_env_scale<T>(s);
            const T sw = -s * w;
#pragma unroll
            for (int u = 0; u < kTileRows; ++u) {
              if constexpr (SaveCoord) {
                T rv, dr0, dr1, dr2;
                load_rdir<T>(s_rd[u][il], rv, dr0, dr1, dr2);
                const T e = fir_math::exp_env_eval<T>(ns_sc, rv, s_exp_tbl);
                ev[u] = fir_math::fma_t(w, e, ev[u]);
                const T hp = sw * e;
                d0[u] = fir_math::fma_t(hp, dr0, d0[u]);
                d1[u] = fir_math::fma_t(hp, dr1, d1[u]);
                d2[u] = fir_math::fma_t(hp, dr2, d2[u]);
              } else {
                const T e = fir_math::exp_env_eval<T>(ns_sc, s_r[u][il], s_exp_tbl);
                ev[u] = fir_math::fma_t(w, e, ev[u]);
              }
            }
          }
        }
      }
      if (I0 + static_cast<std::size_t>(kAtomTile) < na)
        __syncthreads();
    }
  } else if (use_smem_plr && plr_in != nullptr && v_active != nullptr && rank > 0) {
    __syncthreads();
  }

  if (!valid_c)
    return;
  const unsigned int k = col_a / ne_u;
  const unsigned int j = col_a % ne_u;
  const T b_val = (bias != nullptr) ? __ldg(bias + col_f) : T(0);
  const std::size_t src_col = (o1_ld == m1_act) ? static_cast<std::size_t>(col_a) : col_f;

  T acc[kTileRows];
#pragma unroll
  for (int u = 0; u < kTileRows; ++u) {
    if (u < n_rows) {
      const std::size_t row = row0 + static_cast<std::size_t>(u);
      const std::size_t src_idx = row * o1_ld + src_col;
      const T lv = o1_ch[src_idx] + b_val;
      if (o1_biased_out != nullptr)
        o1_biased_out[src_idx] = lv;
      if (env_saved_out != nullptr)
        env_saved_out[row * m1_act + col_a] = ev[u];
      if constexpr (SaveCoord) {
        if (env_coord_out != nullptr) {
          T* ec = env_coord_out + row * (3u * m1_act);
          __stcs(&ec[0u * m1_act + col_a], d0[u]);
          __stcs(&ec[1u * m1_act + col_a], d1[u]);
          __stcs(&ec[2u * m1_act + col_a], d2[u]);
        }
      }
      acc[u] = lv * ev[u];
    } else {
      acc[u] = T(0);
    }
  }

  if (plr_in != nullptr && v_active != nullptr && rank > 0) {
    const T* v_k = v_active + static_cast<std::size_t>(k) * rank * ne + j;
    if (use_smem_plr) {
      const unsigned int p_off = (k - k_min) * rank_u;
      for (unsigned int r = 0u; r < rank_u; ++r) {
        const T vrj = __ldg(v_k + static_cast<std::size_t>(r) * ne);
#pragma unroll
        for (int u = 0; u < kTileRows; ++u) {
          if (u < n_rows) {
            acc[u] = fir_math::fma_t(s_plr[static_cast<unsigned int>(u) * kr_blk + p_off + r], vrj, acc[u]);
          }
        }
      }
    } else {
      for (unsigned int r = 0u; r < rank_u; ++r) {
        const T vrj = __ldg(v_k + static_cast<std::size_t>(r) * ne);
#pragma unroll
        for (int u = 0; u < kTileRows; ++u) {
          if (u < n_rows) {
            const T pr = plr_in[((s_b[u] * K_det + k) * ne + s_ig[u]) * rank + r];
            acc[u] = fir_math::fma_t(pr, vrj, acc[u]);
          }
        }
      }
    }
  }

#pragma unroll
  for (int u = 0; u < kTileRows; ++u) {
    if (u < n_rows) {
      full_A_out[((s_b[u] * K_det + k) * ne + s_ig[u]) * ne + j] = acc[u];
    }
  }
}

template <typename T, bool HasCutoff, int kTileRows>
__global__ __launch_bounds__(256) void fir_fuse_iso_env_1e_5p_scatter_tiled_kernel(std::size_t B_c,
                                                                                   std::size_t ne,
                                                                                   std::size_t na,
                                                                                   std::size_t ns,
                                                                                   std::size_t s0,
                                                                                   std::size_t k_tot,
                                                                                   std::size_t k_start,
                                                                                   std::size_t K_det,
                                                                                   bool is_null_env,
                                                                                   T env_cutoff,
                                                                                   const T* __restrict__ pi,
                                                                                   const T* __restrict__ sigma,
                                                                                   ConstDeviceJetView<T> rae_loc_5p,
                                                                                   ConstDeviceJetView<T> orb1e_5p,
                                                                                   T* __restrict__ a1e_val,
                                                                                   T* __restrict__ a1e_grad,
                                                                                   T* __restrict__ a1e_lap,
                                                                                   T* __restrict__ env_val_out) {
  constexpr int kAtomTile = 32;
  const std::size_t rows = B_c * ns;
  const std::size_t m1_act = K_det * ne;
  const std::size_t m1_full = k_tot * ne;
  const std::size_t row0 = static_cast<std::size_t>(blockIdx.x) * static_cast<std::size_t>(kTileRows);
  if (row0 >= rows)
    return;
  const int n_rows = (rows - row0 < static_cast<std::size_t>(kTileRows)) ? static_cast<int>(rows - row0) : kTileRows;
  const int tid = static_cast<int>(threadIdx.x);
  const unsigned int col_a = blockIdx.y * 256u + static_cast<unsigned int>(tid);
  const bool valid_c = (static_cast<std::size_t>(col_a) < m1_act);

  __shared__ T s_r[kTileRows][kAtomTile];
  __shared__ T s_rg0[kTileRows][kAtomTile];
  __shared__ T s_rg1[kTileRows][kAtomTile];
  __shared__ T s_rg2[kTileRows][kAtomTile];
  __shared__ T s_rl[kTileRows][kAtomTile];
  __shared__ T s_gn2[kTileRows][kAtomTile];
  __shared__ T s_f[HasCutoff ? kTileRows : 1][HasCutoff ? kAtomTile : 1];
  __shared__ T s_fr[HasCutoff ? kTileRows : 1][HasCutoff ? kAtomTile : 1];
  __shared__ T s_frr[HasCutoff ? kTileRows : 1][HasCutoff ? kAtomTile : 1];
  __shared__ unsigned int s_act[HasCutoff ? kAtomTile : 1];
  __shared__ std::size_t s_b[kTileRows];
  __shared__ std::size_t s_ig[kTileRows];
  __shared__ std::size_t s_bi[kTileRows];
  __shared__ double s_exp_tbl[std::is_same_v<T, double> ? 256 : 1];

  if constexpr (std::is_same_v<T, double>) {
    s_exp_tbl[tid] = fir_math::kExp2Tbl256[tid];
  }
  if (tid < n_rows) {
    const std::size_t row = row0 + static_cast<std::size_t>(tid);
    const std::size_t b = (rows <= 0xffffffffULL)
                              ? static_cast<std::size_t>(static_cast<unsigned int>(row) / static_cast<unsigned int>(ns))
                              : (row / ns);
    const std::size_t ig = s0 + (row - b * ns);
    s_b[tid] = b;
    s_ig[tid] = ig;
    s_bi[tid] = b * ne + ig;
  }
  __syncthreads();

  T ev[kTileRows], eg0[kTileRows], eg1[kTileRows], eg2[kTileRows], el[kTileRows];
#pragma unroll
  for (int u = 0; u < kTileRows; ++u) {
    ev[u] = is_null_env ? T(1) : T(0);
    eg0[u] = T(0);
    eg1[u] = T(0);
    eg2[u] = T(0);
    el[u] = T(0);
  }

  const std::size_t col_f = k_start * ne + static_cast<std::size_t>(col_a);
  if (!is_null_env && na > 0) {
    for (std::size_t I0 = 0; I0 < na; I0 += static_cast<std::size_t>(kAtomTile)) {
      const int n_at = (na - I0 < static_cast<std::size_t>(kAtomTile)) ? static_cast<int>(na - I0) : kAtomTile;
      if constexpr (HasCutoff) {
        if (tid < n_at)
          s_act[tid] = 0u;
        __syncthreads();
      }
      const int tot_load = kTileRows * n_at;
      for (int idx = tid; idx < tot_load; idx += 256) {
        const int u = idx / n_at;
        const int il = idx - u * n_at;
        if (u >= n_rows) {
          s_r[u][il] = T(0);
          s_rg0[u][il] = T(0);
          s_rg1[u][il] = T(0);
          s_rg2[u][il] = T(0);
          s_rl[u][il] = T(0);
          s_gn2[u][il] = T(0);
          continue;
        }
        const std::size_t bi = s_bi[u];
        const std::size_t I = I0 + static_cast<std::size_t>(il);
        const T r = rae_loc_5p.val_ptr(bi)[I];
        s_r[u][il] = r;
        if constexpr (HasCutoff) {
          T f = T(0), fr = T(0), frr = T(0);
          if (fir_math::eval_p4_cutoff_derivs_from_r<T>(r, env_cutoff, f, fr, frr)) {
            s_f[u][il] = f;
            s_fr[u][il] = fr;
            s_frr[u][il] = frr;
            const T r0 = rae_loc_5p.grad_ptr(bi, 0)[I];
            const T r1 = rae_loc_5p.grad_ptr(bi, 1)[I];
            const T r2 = rae_loc_5p.grad_ptr(bi, 2)[I];
            s_rg0[u][il] = r0;
            s_rg1[u][il] = r1;
            s_rg2[u][il] = r2;
            s_rl[u][il] = rae_loc_5p.lap_ptr(bi)[I];
            s_gn2[u][il] = r0 * r0 + r1 * r1 + r2 * r2;
            atomicOr(&s_act[il], 1u << u);
          }
        } else {
          const T r0 = rae_loc_5p.grad_ptr(bi, 0)[I];
          const T r1 = rae_loc_5p.grad_ptr(bi, 1)[I];
          const T r2 = rae_loc_5p.grad_ptr(bi, 2)[I];
          s_rg0[u][il] = r0;
          s_rg1[u][il] = r1;
          s_rg2[u][il] = r2;
          s_rl[u][il] = rae_loc_5p.lap_ptr(bi)[I];
          s_gn2[u][il] = r0 * r0 + r1 * r1 + r2 * r2;
        }
      }
      __syncthreads();

      if (valid_c) {
        for (int il = 0; il < n_at; ++il) {
          if constexpr (HasCutoff) {
            const unsigned int amask = s_act[il];
            if (amask == 0u)
              continue;
            const std::size_t pm = (I0 + static_cast<std::size_t>(il)) * m1_full + col_f;
            const T s = __ldg(sigma + pm);
            const T w = __ldg(pi + pm);
            const T ns_sc = fir_math::exp_env_scale<T>(s);
            const T s2 = s * s;
#pragma unroll
            for (int u = 0; u < kTileRows; ++u) {
              if (amask & (1u << u)) {
                const T e = w * fir_math::exp_env_eval<T>(ns_sc, s_r[u][il], s_exp_tbl);
                const T f = s_f[u][il];
                const T fr = s_fr[u][il];
                const T hp = e * (-s * f + fr);
                const T hpp = e * (s2 * f - T(2) * s * fr + s_frr[u][il]);
                ev[u] += e * f;
                eg0[u] = fir_math::fma_t(hp, s_rg0[u][il], eg0[u]);
                eg1[u] = fir_math::fma_t(hp, s_rg1[u][il], eg1[u]);
                eg2[u] = fir_math::fma_t(hp, s_rg2[u][il], eg2[u]);
                el[u] = fir_math::fma_t(hp, s_rl[u][il], fir_math::fma_t(hpp, s_gn2[u][il], el[u]));
              }
            }
          } else {
            const std::size_t pm = (I0 + static_cast<std::size_t>(il)) * m1_full + col_f;
            const T s = __ldg(sigma + pm);
            const T w = __ldg(pi + pm);
            const T ns_sc = fir_math::exp_env_scale<T>(s);
            const T s2 = s * s;
#pragma unroll
            for (int u = 0; u < kTileRows; ++u) {
              const T e = w * fir_math::exp_env_eval<T>(ns_sc, s_r[u][il], s_exp_tbl);
              const T df = -s * e;
              const T d2f = s2 * e;
              ev[u] += e;
              eg0[u] = fir_math::fma_t(df, s_rg0[u][il], eg0[u]);
              eg1[u] = fir_math::fma_t(df, s_rg1[u][il], eg1[u]);
              eg2[u] = fir_math::fma_t(df, s_rg2[u][il], eg2[u]);
              el[u] = fir_math::fma_t(df, s_rl[u][il], fir_math::fma_t(d2f, s_gn2[u][il], el[u]));
            }
          }
        }
      }
      if (I0 + static_cast<std::size_t>(kAtomTile) < na)
        __syncthreads();
    }
  }

  if (!valid_c)
    return;
  const unsigned int ne_u = static_cast<unsigned int>(ne);
  const unsigned int k = col_a / ne_u;
  const unsigned int j = col_a % ne_u;

#pragma unroll
  for (int u = 0; u < kTileRows; ++u) {
    if (u < n_rows) {
      const std::size_t row = row0 + static_cast<std::size_t>(u);
      if (env_val_out != nullptr)
        env_val_out[row * m1_act + col_a] = ev[u];
      const T ox = orb1e_5p.val_ptr(row)[col_a];
      const T og0 = orb1e_5p.grad_ptr(row, 0)[col_a];
      const T og1 = orb1e_5p.grad_ptr(row, 1)[col_a];
      const T og2 = orb1e_5p.grad_ptr(row, 2)[col_a];
      const T ol = orb1e_5p.lap_ptr(row)[col_a];

      const std::size_t m_det = s_b[u] * K_det + k;
      const std::size_t dst_off = (m_det * ne + s_ig[u]) * ne + j;
      a1e_val[dst_off] = ox * ev[u];
      a1e_lap[dst_off] = ol * ev[u] + ox * el[u] + T(2) * (og0 * eg0[u] + og1 * eg1[u] + og2 * eg2[u]);
      const std::size_t gbase = (m_det * ne + s_ig[u]) * (3u * ne);
      a1e_grad[gbase + 0u * ne + j] = fir_math::fma_t(og0, ev[u], ox * eg0[u]);
      a1e_grad[gbase + 1u * ne + j] = fir_math::fma_t(og1, ev[u], ox * eg1[u]);
      a1e_grad[gbase + 2u * ne + j] = fir_math::fma_t(og2, ev[u], ox * eg2[u]);
    }
  }
}

/// Fused Row-Tiled Isotropic/Null Envelope Coordinate VJP (safe for `dX_out == env_saved` in-place!).
/// Eliminates the `na`-fold reload of `dY`/`o_lin`, eliminates the `radial[rows * na]` buffer,
/// eliminates `fir_apply_iso_env_vjp_kernel`, and reads `pi`/`sigma` `kTileRows`x fewer times (L2-pinned)!
/// When `FromDM == true`, reads `dM_b_k_ne_M` (`invT` or `dP`) + optional `wk_k` directly (skipping `dA`/`dY`!).
template <typename T, bool HasCutoff, int kTileRows, bool FromDM>
__global__ __launch_bounds__(256) void fir_iso_env_coord_vjp_tiled_kernel(std::size_t rows,
                                                                          std::size_t ne,
                                                                          std::size_t s0,
                                                                          std::size_t ns,
                                                                          std::size_t na,
                                                                          std::size_t K_det,
                                                                          std::size_t M,
                                                                          std::size_t channels,
                                                                          std::size_t col_off,
                                                                          std::size_t env_ld,
                                                                          bool is_null_env,
                                                                          T env_cutoff,
                                                                          const T* __restrict__ o_lin,
                                                                          const T* env_saved,
                                                                          const T* __restrict__ dY_or_dM,
                                                                          const double* __restrict__ wk_k,
                                                                          const T* __restrict__ pi,
                                                                          const T* __restrict__ sigma,
                                                                          ConstDeviceJetView<T> rae_loc_5p,
                                                                          T* dX_out,
                                                                          T* __restrict__ grad_r_acc) {
  constexpr int kAtomTile = 32;
  const std::size_t row0 = static_cast<std::size_t>(blockIdx.x) * static_cast<std::size_t>(kTileRows);
  if (row0 >= rows)
    return;
  const int n_rows = (rows - row0 < static_cast<std::size_t>(kTileRows)) ? static_cast<int>(rows - row0) : kTileRows;
  const int tid = static_cast<int>(threadIdx.x);
  const unsigned int col_a = blockIdx.y * 256u + static_cast<unsigned int>(tid);
  const bool valid_c = (static_cast<std::size_t>(col_a) < channels);

  __shared__ EnvRDirPack<T> s_rd[kTileRows][kAtomTile];
  __shared__ T s_f[HasCutoff ? kTileRows : 1][HasCutoff ? kAtomTile : 1];
  __shared__ T s_fr[HasCutoff ? kTileRows : 1][HasCutoff ? kAtomTile : 1];
  __shared__ unsigned int s_act[HasCutoff ? kAtomTile : 1];
  __shared__ T s_red[kTileRows][3][8];
  __shared__ std::size_t s_b[kTileRows];
  __shared__ std::size_t s_ig[kTileRows];
  __shared__ std::size_t s_bi[kTileRows];
  __shared__ double s_exp_tbl[std::is_same_v<T, double> ? 256 : 1];

  const bool do_grad = (!is_null_env && grad_r_acc != nullptr && na > 0);
  if constexpr (std::is_same_v<T, double>) {
    if (do_grad)
      s_exp_tbl[tid] = fir_math::kExp2Tbl256[tid];
  }
  if (tid < n_rows) {
    const std::size_t row = row0 + static_cast<std::size_t>(tid);
    const std::size_t b = (rows <= 0xffffffffULL)
                              ? static_cast<std::size_t>(static_cast<unsigned int>(row) / static_cast<unsigned int>(ns))
                              : (row / ns);
    const std::size_t ig = s0 + (row - b * ns);
    s_b[tid] = b;
    s_ig[tid] = ig;
    s_bi[tid] = b * ne + ig;
  }
  __syncthreads();

  T de[kTileRows];
  T g0[kTileRows], g1[kTileRows], g2[kTileRows];
  {
    const unsigned int M_u = FromDM ? static_cast<unsigned int>(M) : 1u;
    const unsigned int k_det = FromDM ? (col_a / M_u) : 0u;
    const unsigned int j_col = FromDM ? (col_a % M_u) : 0u;
#pragma unroll
    for (int u = 0; u < kTileRows; ++u) {
      de[u] = T(0);
      g0[u] = T(0);
      g1[u] = T(0);
      g2[u] = T(0);
      if (u < n_rows && valid_c) {
        const std::size_t row = row0 + static_cast<std::size_t>(u);
        T dy_v;
        if constexpr (FromDM) {
          const std::size_t b = s_b[u];
          const std::size_t ig = s_ig[u];
          dy_v = dY_or_dM[((b * K_det + k_det) * ne + ig) * M + j_col];
          if (wk_k != nullptr) {
            dy_v = static_cast<T>(__ldg(wk_k + (b * K_det + k_det)) * static_cast<double>(dy_v));
          }
        } else {
          dy_v = dY_or_dM[row * channels + col_a];
        }
        const std::size_t off = row * channels + col_a;
        if (dX_out != nullptr) {
          dX_out[off] = (is_null_env || env_saved == nullptr) ? dy_v : (dy_v * env_saved[off]);
        }
        if (do_grad) {
          de[u] = dy_v * o_lin[off];
        }
      }
    }
  }

  if (!do_grad)
    return;

  const std::size_t col_f = col_off + static_cast<std::size_t>(col_a);
  for (std::size_t I0 = 0; I0 < na; I0 += static_cast<std::size_t>(kAtomTile)) {
    const int n_at = (na - I0 < static_cast<std::size_t>(kAtomTile)) ? static_cast<int>(na - I0) : kAtomTile;
    if constexpr (HasCutoff) {
      if (tid < n_at)
        s_act[tid] = 0u;
      __syncthreads();
    }
    const int tot_load = kTileRows * n_at;
    for (int idx = tid; idx < tot_load; idx += 256) {
      const int u = idx / n_at;
      const int il = idx - u * n_at;
      if (u >= n_rows) {
        store_rdir<T>(s_rd[u][il], T(0), T(0), T(0), T(0));
        continue;
      }
      const std::size_t bi = s_bi[u];
      const std::size_t I = I0 + static_cast<std::size_t>(il);
      const T r = rae_loc_5p.val_ptr(bi)[I];
      if constexpr (HasCutoff) {
        T f = T(0), fr = T(0), frr = T(0);
        if (fir_math::eval_p4_cutoff_derivs_from_r<T>(r, env_cutoff, f, fr, frr)) {
          s_f[u][il] = f;
          s_fr[u][il] = fr;
          store_rdir<T>(s_rd[u][il], r, rae_loc_5p.grad_ptr(bi, 0)[I], rae_loc_5p.grad_ptr(bi, 1)[I],
                        rae_loc_5p.grad_ptr(bi, 2)[I]);
          atomicOr(&s_act[il], 1u << u);
        }
      } else {
        store_rdir<T>(s_rd[u][il], r, rae_loc_5p.grad_ptr(bi, 0)[I], rae_loc_5p.grad_ptr(bi, 1)[I],
                      rae_loc_5p.grad_ptr(bi, 2)[I]);
      }
    }
    __syncthreads();

    if (valid_c) {
      for (int il = 0; il < n_at; ++il) {
        if constexpr (HasCutoff) {
          const unsigned int amask = s_act[il];
          if (amask == 0u)
            continue;
          const std::size_t pm = (I0 + static_cast<std::size_t>(il)) * env_ld + col_f;
          const T w = __ldg(pi + pm);
          const T s = __ldg(sigma + pm);
          const T ns_sc = fir_math::exp_env_scale<T>(s);
#pragma unroll
          for (int u = 0; u < kTileRows; ++u) {
            if (amask & (1u << u)) {
              T rv, dr0, dr1, dr2;
              load_rdir<T>(s_rd[u][il], rv, dr0, dr1, dr2);
              const T ex = w * fir_math::exp_env_eval<T>(ns_sc, rv, s_exp_tbl);
              const T term = de[u] * (ex * (-s * s_f[u][il] + s_fr[u][il]));
              g0[u] = fir_math::fma_t(term, dr0, g0[u]);
              g1[u] = fir_math::fma_t(term, dr1, g1[u]);
              g2[u] = fir_math::fma_t(term, dr2, g2[u]);
            }
          }
        } else {
          const std::size_t pm = (I0 + static_cast<std::size_t>(il)) * env_ld + col_f;
          const T w = __ldg(pi + pm);
          const T s = __ldg(sigma + pm);
          const T ns_sc = fir_math::exp_env_scale<T>(s);
          const T sw = -s * w;
#pragma unroll
          for (int u = 0; u < kTileRows; ++u) {
            T rv, dr0, dr1, dr2;
            load_rdir<T>(s_rd[u][il], rv, dr0, dr1, dr2);
            const T term = de[u] * (sw * fir_math::exp_env_eval<T>(ns_sc, rv, s_exp_tbl));
            g0[u] = fir_math::fma_t(term, dr0, g0[u]);
            g1[u] = fir_math::fma_t(term, dr1, g1[u]);
            g2[u] = fir_math::fma_t(term, dr2, g2[u]);
          }
        }
      }
    }
    if (I0 + static_cast<std::size_t>(kAtomTile) < na)
      __syncthreads();
  }

  const int lane = tid & 31;
  const int wid = tid >> 5;
#pragma unroll
  for (int u = 0; u < kTileRows; ++u) {
    if (u < n_rows) {
      const T r0 = fir_math::warp_sum<T>(g0[u]);
      const T r1 = fir_math::warp_sum<T>(g1[u]);
      const T r2 = fir_math::warp_sum<T>(g2[u]);
      if (lane == 0) {
        s_red[u][0][wid] = r0;
        s_red[u][1][wid] = r1;
        s_red[u][2][wid] = r2;
      }
    }
  }
  __syncthreads();

  if (tid < n_rows * 3) {
    const int u = tid / 3;
    const int d = tid % 3;
    const T tot = (s_red[u][d][0] + s_red[u][d][1]) + (s_red[u][d][2] + s_red[u][d][3]) +
                  (s_red[u][d][4] + s_red[u][d][5]) + (s_red[u][d][6] + s_red[u][d][7]);
    const std::size_t bi = s_bi[u];
    if (gridDim.y == 1) {
      grad_r_acc[bi * 3u + static_cast<std::size_t>(d)] += tot;
    } else {
      fir_math::atomic_add_t<T>(&grad_r_acc[bi * 3u + static_cast<std::size_t>(d)], tot);
    }
  }
}

/// Zero-`exp` cached-`env_coord` isotropic/null envelope coordinate VJP (in-place safe for `dX_out == env_saved`).
template <typename T, bool FromDM>
__global__ __launch_bounds__(256) void fir_iso_env_coord_vjp_cached_kernel(std::size_t ne,
                                                                           std::size_t s0,
                                                                           std::size_t ns,
                                                                           std::size_t K_det,
                                                                           std::size_t M,
                                                                           std::size_t channels,
                                                                           bool is_null_env,
                                                                           const T* __restrict__ o_lin,
                                                                           const T* env_saved,
                                                                           const T* __restrict__ env_coord,
                                                                           const T* __restrict__ dY_or_dM,
                                                                           const double* __restrict__ wk_k,
                                                                           T* dX_out,
                                                                           T* __restrict__ grad_r_acc) {
  const unsigned int row_u = blockIdx.x;
  const std::size_t row = static_cast<std::size_t>(row_u);
  const unsigned int ns_u = static_cast<unsigned int>(ns);
  const unsigned int b_u = row_u / ns_u;
  const std::size_t b = static_cast<std::size_t>(b_u);
  const std::size_t ig = s0 + static_cast<std::size_t>(row_u - b_u * ns_u);
  const std::size_t bi = b * ne + ig;
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int wid = tid >> 5;
  const unsigned int M_u = FromDM ? static_cast<unsigned int>(M) : 1u;

  __shared__ double s_wk[FromDM ? 64 : 1];
  const bool use_smem_wk = (FromDM && wk_k != nullptr && K_det <= 64);
  if constexpr (FromDM) {
    if (use_smem_wk) {
      if (static_cast<std::size_t>(tid) < K_det) {
        s_wk[tid] = __ldg(wk_k + b * K_det + static_cast<std::size_t>(tid));
      }
      __syncthreads();
    }
  }

  const T* o_r = o_lin + row * channels;
  const T* ev_r = (!is_null_env && env_saved != nullptr) ? (env_saved + row * channels) : nullptr;
  const T* ec_r = (!is_null_env && env_coord != nullptr) ? (env_coord + row * (3u * channels)) : nullptr;
  T* dx_r = (dX_out != nullptr) ? (dX_out + row * channels) : nullptr;

  unsigned int k_cur = 0u, j_cur = 0u, dk = 0u, dj = 0u;
  const T* dm_base = nullptr;
  std::size_t dm_k_stride = 0;
  if constexpr (FromDM) {
    k_cur = static_cast<unsigned int>(tid) / M_u;
    j_cur = static_cast<unsigned int>(tid) - k_cur * M_u;
    dk = 256u / M_u;
    dj = 256u - dk * M_u;
    dm_base = dY_or_dM + (b * K_det * ne + ig) * M;
    dm_k_stride = ne * M;
  }

  T g0 = T(0), g1 = T(0), g2 = T(0);
  for (std::size_t c = static_cast<std::size_t>(tid); c < channels; c += 256u) {
    T dy_v;
    if constexpr (FromDM) {
      dy_v = __ldg(dm_base + static_cast<std::size_t>(k_cur) * dm_k_stride + static_cast<std::size_t>(j_cur));
      if (wk_k != nullptr) {
        const double wk_v = use_smem_wk ? s_wk[k_cur] : __ldg(wk_k + b * K_det + static_cast<std::size_t>(k_cur));
        dy_v = static_cast<T>(wk_v * static_cast<double>(dy_v));
      }
      k_cur += dk;
      j_cur += dj;
      if (j_cur >= M_u) {
        j_cur -= M_u;
        ++k_cur;
      }
    } else {
      dy_v = __ldg(dY_or_dM + row * channels + c);
    }
    if (dx_r != nullptr) {
      dx_r[c] = (ev_r != nullptr) ? (dy_v * ev_r[c]) : dy_v;
    }
    if (ec_r != nullptr && grad_r_acc != nullptr) {
      const T w = dy_v * __ldg(o_r + c);
      g0 = fir_math::fma_t(w, __ldcs(ec_r + 0u * channels + c), g0);
      g1 = fir_math::fma_t(w, __ldcs(ec_r + 1u * channels + c), g1);
      g2 = fir_math::fma_t(w, __ldcs(ec_r + 2u * channels + c), g2);
    }
  }

  if (ec_r == nullptr || grad_r_acc == nullptr)
    return;
  g0 = fir_math::warp_sum<T>(g0);
  g1 = fir_math::warp_sum<T>(g1);
  g2 = fir_math::warp_sum<T>(g2);
  __shared__ T s_g[3][8];
  if (lane == 0) {
    s_g[0][wid] = g0;
    s_g[1][wid] = g1;
    s_g[2][wid] = g2;
  }
  __syncthreads();
  if (tid < 3) {
    const T tot = (s_g[tid][0] + s_g[tid][1]) + (s_g[tid][2] + s_g[tid][3]) + (s_g[tid][4] + s_g[tid][5]) +
                  (s_g[tid][6] + s_g[tid][7]);
    grad_r_acc[bi * 3u + static_cast<std::size_t>(tid)] += tot;
  }
}

/// 4-atom-per-thread L2-tiled isotropic envelope SPRING `O` kernel (`grid = dim3((na+3)/4, (D_out+31)/32, n_bz)`).
template <typename T, bool HasCutoff>
__global__ __launch_bounds__(256) void fir_iso_env_vjp_spring_O_4atom_kernel(std::size_t B_c,
                                                                             std::size_t ne_tot,
                                                                             std::size_t row_off,
                                                                             std::size_t n_el,
                                                                             std::size_t na,
                                                                             std::size_t D_out,
                                                                             std::size_t off_pi,
                                                                             std::size_t off_sig,
                                                                             T env_cutoff,
                                                                             const T* __restrict__ pi,
                                                                             const T* __restrict__ sigma,
                                                                             const T* __restrict__ r_ae_all,
                                                                             const T* __restrict__ dEnv,
                                                                             DeviceMatrixView<T> spring_dO) {
  const int tx = static_cast<int>(threadIdx.x);
  const int ty = static_cast<int>(threadIdx.y);
  __shared__ double s_exp_tbl[std::is_same_v<T, double> ? 256 : 1];
  if constexpr (std::is_same_v<T, double>) {
    const int tid_flat = ty * 32 + tx;
    s_exp_tbl[tid_flat] = fir_math::kExp2Tbl256[tid_flat];
    __syncthreads();
  }
  const std::size_t I0 = static_cast<std::size_t>(blockIdx.x) * 4u;
  const std::size_t m = static_cast<std::size_t>(blockIdx.y) * 32u + static_cast<std::size_t>(tx);
  if (m >= D_out)
    return;
  const int n_act = (na - I0 < 4u) ? static_cast<int>(na - I0) : 4;

  T ns_sc[4]{T(0), T(0), T(0), T(0)};
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    if (k < n_act) {
      const std::size_t pm = (I0 + static_cast<std::size_t>(k)) * D_out + m;
      ns_sc[k] = fir_math::exp_env_scale<T>(__ldg(sigma + pm));
    }
  }

  const std::size_t b_stride = static_cast<std::size_t>(gridDim.z) * 8u;
  for (std::size_t b = static_cast<std::size_t>(blockIdx.z) * 8u + static_cast<std::size_t>(ty); b < B_c;
       b += b_stride) {
    T g_pi[4]{T(0), T(0), T(0), T(0)};
    T g_sig[4]{T(0), T(0), T(0), T(0)};
    const T* r_ptr = r_ae_all + (b * ne_tot + row_off) * na + I0;
    const T* d_ptr = dEnv + (b * n_el) * D_out + m;
    for (std::size_t i_loc = 0; i_loc < n_el; ++i_loc) {
      if constexpr (HasCutoff) {
        const T de_base = *d_ptr;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          if (k < n_act) {
            const T rk = r_ptr[k];
            T fk = T(0);
            if (fir_math::eval_p4_cutoff_val_from_r<T>(rk, env_cutoff, fk)) {
              const T dex = (de_base * fk) * fir_math::exp_env_eval<T>(ns_sc[k], rk, s_exp_tbl);
              g_pi[k] += dex;
              g_sig[k] = fir_math::fma_t(dex, rk, g_sig[k]);
            }
          }
        }
      } else {
        const T de = *d_ptr;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          if (k < n_act) {
            const T rk = r_ptr[k];
            const T dex = de * fir_math::exp_env_eval<T>(ns_sc[k], rk, s_exp_tbl);
            g_pi[k] += dex;
            g_sig[k] = fir_math::fma_t(dex, rk, g_sig[k]);
          }
        }
      }
      r_ptr += na;
      d_ptr += D_out;
    }
    T* row_O = spring_dO.row_ptr(b);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      if (k < n_act) {
        const std::size_t pm = (I0 + static_cast<std::size_t>(k)) * D_out + m;
        row_O[off_pi + pm] = g_pi[k];
        row_O[off_sig + pm] = -__ldg(pi + pm) * g_sig[k];
      }
    }
  }
}

template <typename T, bool HasCutoff>
__global__ void fir_iso_env_vjp_spring_O_kernel(std::size_t B_c,
                                                std::size_t ne_tot,
                                                std::size_t row_off,
                                                std::size_t n_el,
                                                std::size_t na,
                                                std::size_t D_out,
                                                std::size_t off_pi,
                                                std::size_t off_sig,
                                                T env_cutoff,
                                                const T* __restrict__ pi,
                                                const T* __restrict__ sigma,
                                                const T* __restrict__ r_ae_all,
                                                const T* __restrict__ dEnv,
                                                DeviceMatrixView<T> spring_dO) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t sz = na * D_out;
  if (idx >= B_c * sz)
    return;
  const std::size_t b = idx / sz;
  const std::size_t pm = idx % sz;
  const std::size_t I = pm / D_out;
  const std::size_t m = pm % D_out;

  const T pi_v = pi[pm];
  const T sig_v = sigma[pm];
  T g_pi = T(0), g_sig = T(0);
  const T* r_ptr = r_ae_all + (b * ne_tot + row_off) * na + I;
  const T* d_ptr = dEnv + (b * n_el) * D_out + m;
  for (std::size_t i_loc = 0; i_loc < n_el; ++i_loc) {
    const T r = *r_ptr;
    r_ptr += na;
    const T de_raw = *d_ptr;
    d_ptr += D_out;
    T f = T(1);
    if constexpr (HasCutoff) {
      if (!fir_math::eval_p4_cutoff_val_from_r<T>(r, env_cutoff, f))
        continue;
    }
    const T dex = (de_raw * f) * fir_math::exp_t(-sig_v * r);
    g_pi += dex;
    g_sig = fir_math::fma_t(dex, r, g_sig);
  }
  g_sig *= -pi_v;
  T* row_O = spring_dO.row_ptr(b);
  row_O[off_pi + pm] = g_pi;
  row_O[off_sig + pm] = g_sig;
}

/// L2-tiled 4-atom-per-thread isotropic envelope parameter VJP + KFAC kernel (arbitrary `b_end - b_start`!).
/// `grid = dim3((na + 3)/4, (D_out + 31)/32, n_bz)`, `block = dim3(32, 8)` (each warp `ty` strides walkers).
/// Keeps `dEnv` L2-resident across all `atom4` tiles for the same `m_tile`, cuts `dEnv` reads 4x,
/// loads 4 contiguous atoms of `r_ae_all`, exposes 4x `exp` ILP, and uses `n_bz > 1` only when needed to
/// saturate all SMs (with `UseAtomic = false` / zero atomics whenever `n_bz == 1`)!
template <typename T, bool HasCutoff, bool UseAtomic, bool DoKfac>
__global__ __launch_bounds__(256) void fir_iso_env_vjp_fused_grad_kfac_4atom_kernel(
    std::size_t b_start,
    std::size_t b_end,
    std::size_t ne_tot,
    std::size_t row_off,
    std::size_t n_el,
    std::size_t na,
    std::size_t D_out,
    double inv_b_total,
    T env_cutoff,
    const T* __restrict__ pi,
    const T* __restrict__ sigma,
    const T* __restrict__ r_ae_all,
    const T* __restrict__ dEnv,
    const T* __restrict__ walker_weights,
    T* __restrict__ grad_pi_acc,
    T* __restrict__ grad_sig_acc,
    T* __restrict__ kfac_pi_diag,
    T* __restrict__ kfac_pi_sum,
    T* __restrict__ kfac_sig_diag,
    T* __restrict__ kfac_sig_sum) {
  const int tx = static_cast<int>(threadIdx.x);
  const int ty = static_cast<int>(threadIdx.y);
  const std::size_t I0 = static_cast<std::size_t>(blockIdx.x) * 4u;
  const std::size_t m = static_cast<std::size_t>(blockIdx.y) * 32u + static_cast<std::size_t>(tx);
  const int n_act = (na - I0 < 4u) ? static_cast<int>(na - I0) : 4;
  const bool valid_m = (m < D_out);

  __shared__ union {
    double exp_tbl[std::is_same_v<T, double> ? 256 : 1];
    struct {
      double a[8][33];
      double b[8][33];
    } red;
  } sh;
  if constexpr (std::is_same_v<T, double>) {
    const int tid_flat = ty * 32 + tx;
    sh.exp_tbl[tid_flat] = fir_math::kExp2Tbl256[tid_flat];
    __syncthreads();
  }

  double w_pi[4]{0.0, 0.0, 0.0, 0.0};
  double w_sig[4]{0.0, 0.0, 0.0, 0.0};
  double sq_pi[DoKfac ? 4 : 1]{};
  double s_pi[DoKfac ? 4 : 1]{};
  double sq_sig[DoKfac ? 4 : 1]{};
  double s_sig[DoKfac ? 4 : 1]{};

  if (valid_m) {
    T ns_sc[4]{T(0), T(0), T(0), T(0)};
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      if (k < n_act) {
        const std::size_t pm = (I0 + static_cast<std::size_t>(k)) * D_out + m;
        ns_sc[k] = fir_math::exp_env_scale<T>(__ldg(sigma + pm));
      }
    }
    const bool has_grad = (grad_pi_acc != nullptr);
    const bool has_kpi = DoKfac && (kfac_pi_diag != nullptr);
    const bool has_ksig = DoKfac && (kfac_sig_diag != nullptr);
    const std::size_t b_stride = static_cast<std::size_t>(gridDim.z) * 8u;
    for (std::size_t b = b_start + static_cast<std::size_t>(blockIdx.z) * 8u + static_cast<std::size_t>(ty); b < b_end;
         b += b_stride) {
      T g_pi[4]{T(0), T(0), T(0), T(0)};
      T g_sig[4]{T(0), T(0), T(0), T(0)};
      const T* r_ptr = r_ae_all + (b * ne_tot + row_off) * na + I0;
      const T* d_ptr = dEnv + (b * n_el) * D_out + m;
      for (std::size_t i_loc = 0; i_loc < n_el; ++i_loc) {
        if constexpr (HasCutoff) {
          const T de_base = *d_ptr;
#pragma unroll
          for (int k = 0; k < 4; ++k) {
            if (k < n_act) {
              const T rk = r_ptr[k];
              T fk = T(0);
              if (fir_math::eval_p4_cutoff_val_from_r<T>(rk, env_cutoff, fk)) {
                const T dex = (de_base * fk) * fir_math::exp_env_eval<T>(ns_sc[k], rk, sh.exp_tbl);
                g_pi[k] += dex;
                g_sig[k] = fir_math::fma_t(dex, rk, g_sig[k]);
              }
            }
          }
        } else {
          const T de = *d_ptr;
#pragma unroll
          for (int k = 0; k < 4; ++k) {
            if (k < n_act) {
              const T rk = r_ptr[k];
              const T dex = de * fir_math::exp_env_eval<T>(ns_sc[k], rk, sh.exp_tbl);
              g_pi[k] += dex;
              g_sig[k] = fir_math::fma_t(dex, rk, g_sig[k]);
            }
          }
        }
        r_ptr += na;
        d_ptr += D_out;
      }
      const T wb = has_grad ? ((walker_weights != nullptr) ? walker_weights[b] : T(1)) : T(0);
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        if (k < n_act) {
          const double gp = static_cast<double>(g_pi[k]);
          const double gs = static_cast<double>(g_sig[k]);  // -pi_v[k] factored into epilogue!
          if (has_grad) {
            const double wbd = static_cast<double>(wb);
            w_pi[k] = fma(wbd, gp, w_pi[k]);
            w_sig[k] = fma(wbd, gs, w_sig[k]);
          }
          if constexpr (DoKfac) {
            if (has_kpi) {
              sq_pi[k] = fma(gp, gp, sq_pi[k]);
              s_pi[k] += gp;
            }
            if (has_ksig) {
              sq_sig[k] = fma(gs, gs, sq_sig[k]);
              s_sig[k] += gs;
            }
          }
        }
      }
    }
  }

  if constexpr (std::is_same_v<T, double>) {
    __syncthreads();
  }

  for (int k = 0; k < n_act; ++k) {
    const std::size_t pm = (I0 + static_cast<std::size_t>(k)) * D_out + m;
    const double neg_pi = valid_m ? -static_cast<double>(__ldg(pi + pm)) : 0.0;
    if (grad_pi_acc != nullptr) {
      sh.red.a[ty][tx] = static_cast<double>(w_pi[k]);
      sh.red.b[ty][tx] = static_cast<double>(w_sig[k]);
      __syncthreads();
      if (ty == 0 && valid_m) {
        double tp = 0.0, ts = 0.0;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
          tp += sh.red.a[w][tx];
          ts += sh.red.b[w][tx];
        }
        ts *= neg_pi;
        if constexpr (UseAtomic) {
          fir_math::atomic_add_t<T>(&grad_pi_acc[pm], static_cast<T>(tp));
          fir_math::atomic_add_t<T>(&grad_sig_acc[pm], static_cast<T>(ts));
        } else {
          grad_pi_acc[pm] = static_cast<T>(static_cast<double>(grad_pi_acc[pm]) + tp);
          grad_sig_acc[pm] = static_cast<T>(static_cast<double>(grad_sig_acc[pm]) + ts);
        }
      }
      __syncthreads();
    }
    if constexpr (DoKfac) {
      if (kfac_pi_diag != nullptr) {
        sh.red.a[ty][tx] = static_cast<double>(sq_pi[k]);
        sh.red.b[ty][tx] = static_cast<double>(s_pi[k]);
        __syncthreads();
        if (ty == 0 && valid_m) {
          double tsq = 0.0, tsm = 0.0;
#pragma unroll
          for (int w = 0; w < 8; ++w) {
            tsq += sh.red.a[w][tx];
            tsm += sh.red.b[w][tx];
          }
          const double d_add = (2.0 * inv_b_total) * tsq;
          const double s_add = inv_b_total * tsm;
          if constexpr (UseAtomic) {
            fir_math::atomic_add_t<T>(&kfac_pi_diag[pm], static_cast<T>(d_add));
            if (kfac_pi_sum != nullptr) {
              fir_math::atomic_add_t<T>(&kfac_pi_sum[pm], static_cast<T>(s_add));
            }
          } else {
            kfac_pi_diag[pm] = static_cast<T>(static_cast<double>(kfac_pi_diag[pm]) + d_add);
            if (kfac_pi_sum != nullptr) {
              kfac_pi_sum[pm] = static_cast<T>(static_cast<double>(kfac_pi_sum[pm]) + s_add);
            }
          }
        }
        __syncthreads();
      }
      if (kfac_sig_diag != nullptr) {
        sh.red.a[ty][tx] = static_cast<double>(sq_sig[k]);
        sh.red.b[ty][tx] = static_cast<double>(s_sig[k]);
        __syncthreads();
        if (ty == 0 && valid_m) {
          double tsq = 0.0, tsm = 0.0;
#pragma unroll
          for (int w = 0; w < 8; ++w) {
            tsq += sh.red.a[w][tx];
            tsm += sh.red.b[w][tx];
          }
          const double d_add = (neg_pi == 0.0) ? 0.0 : ((2.0 * inv_b_total) * (neg_pi * neg_pi) * tsq);
          const double s_add = (neg_pi == 0.0) ? 0.0 : (inv_b_total * neg_pi * tsm);
          if constexpr (UseAtomic) {
            fir_math::atomic_add_t<T>(&kfac_sig_diag[pm], static_cast<T>(d_add));
            if (kfac_sig_sum != nullptr) {
              fir_math::atomic_add_t<T>(&kfac_sig_sum[pm], static_cast<T>(s_add));
            }
          } else {
            kfac_sig_diag[pm] = static_cast<T>(static_cast<double>(kfac_sig_diag[pm]) + d_add);
            if (kfac_sig_sum != nullptr) {
              kfac_sig_sum[pm] = static_cast<T>(static_cast<double>(kfac_sig_sum[pm]) + s_add);
            }
          }
        }
        __syncthreads();
      }
    }
  }
}

/// L2-tiled general isotropic envelope parameter VJP + KFAC kernel (`grid = dim3(na, (D_out+31)/32)`).
template <typename T, bool HasCutoff>
__global__ __launch_bounds__(256) void fir_iso_env_vjp_fused_grad_kfac_kernel(std::size_t b_start,
                                                                              std::size_t b_end,
                                                                              std::size_t ne_tot,
                                                                              std::size_t row_off,
                                                                              std::size_t n_el,
                                                                              std::size_t na,
                                                                              std::size_t D_out,
                                                                              double inv_b_total,
                                                                              T env_cutoff,
                                                                              const T* __restrict__ pi,
                                                                              const T* __restrict__ sigma,
                                                                              const T* __restrict__ r_ae_all,
                                                                              const T* __restrict__ dEnv,
                                                                              const T* __restrict__ walker_weights,
                                                                              T* __restrict__ grad_pi_acc,
                                                                              T* __restrict__ grad_sig_acc,
                                                                              T* __restrict__ kfac_pi_diag,
                                                                              T* __restrict__ kfac_pi_sum,
                                                                              T* __restrict__ kfac_sig_diag,
                                                                              T* __restrict__ kfac_sig_sum) {
  const int tx = static_cast<int>(threadIdx.x);
  const int ty = static_cast<int>(threadIdx.y);
  const std::size_t I = static_cast<std::size_t>(blockIdx.x);
  const std::size_t m = static_cast<std::size_t>(blockIdx.y) * 32 + static_cast<std::size_t>(tx);
  const bool valid_m = (m < D_out);
  const std::size_t pm = I * D_out + m;

  double w_pi = 0.0, w_sig = 0.0;
  double sq_pi = 0.0, s_pi = 0.0;
  double sq_sig = 0.0, s_sig = 0.0;

  if (valid_m) {
    const T pi_v = pi[pm];
    const T sig_v = sigma[pm];
    for (std::size_t b = b_start + static_cast<std::size_t>(ty); b < b_end; b += 8) {
      T g_pi = T(0), g_sig = T(0);
      const T* r_ptr = r_ae_all + (b * ne_tot + row_off) * na + I;
      const T* d_ptr = dEnv + (b * n_el) * D_out + m;
      for (std::size_t i_loc = 0; i_loc < n_el; ++i_loc) {
        const T r = *r_ptr;
        r_ptr += na;
        const T de_raw = *d_ptr;
        d_ptr += D_out;
        T f = T(1);
        if constexpr (HasCutoff) {
          if (!fir_math::eval_p4_cutoff_val_from_r<T>(r, env_cutoff, f))
            continue;
        }
        const T dex = (de_raw * f) * fir_math::exp_t(-sig_v * r);
        g_pi += dex;
        g_sig = fir_math::fma_t(dex, r, g_sig);
      }
      g_sig *= -pi_v;
      const double gp = static_cast<double>(g_pi);
      const double gs = static_cast<double>(g_sig);
      if (grad_pi_acc != nullptr) {
        const double wb = (walker_weights != nullptr) ? static_cast<double>(walker_weights[b]) : 1.0;
        w_pi += wb * gp;
        w_sig += wb * gs;
      }
      if (kfac_pi_diag != nullptr) {
        sq_pi += gp * gp;
        s_pi += gp;
      }
      if (kfac_sig_diag != nullptr) {
        sq_sig += gs * gs;
        s_sig += gs;
      }
    }
  }

  __shared__ double sh_a[8][33];
  __shared__ double sh_b[8][33];

  if (grad_pi_acc != nullptr) {
    sh_a[ty][tx] = w_pi;
    sh_b[ty][tx] = w_sig;
    __syncthreads();
    if (ty == 0 && valid_m) {
      double tp = 0.0, ts = 0.0;
#pragma unroll
      for (int w = 0; w < 8; ++w) {
        tp += sh_a[w][tx];
        ts += sh_b[w][tx];
      }
      grad_pi_acc[pm] = static_cast<T>(static_cast<double>(grad_pi_acc[pm]) + tp);
      grad_sig_acc[pm] = static_cast<T>(static_cast<double>(grad_sig_acc[pm]) + ts);
    }
    __syncthreads();
  }
  if (kfac_pi_diag != nullptr) {
    sh_a[ty][tx] = sq_pi;
    sh_b[ty][tx] = s_pi;
    __syncthreads();
    if (ty == 0 && valid_m) {
      double tsq = 0.0, tsm = 0.0;
#pragma unroll
      for (int w = 0; w < 8; ++w) {
        tsq += sh_a[w][tx];
        tsm += sh_b[w][tx];
      }
      kfac_pi_diag[pm] = static_cast<T>(static_cast<double>(kfac_pi_diag[pm]) + (2.0 * inv_b_total) * tsq);
      if (kfac_pi_sum != nullptr) {
        kfac_pi_sum[pm] = static_cast<T>(static_cast<double>(kfac_pi_sum[pm]) + inv_b_total * tsm);
      }
    }
    __syncthreads();
  }
  if (kfac_sig_diag != nullptr) {
    sh_a[ty][tx] = sq_sig;
    sh_b[ty][tx] = s_sig;
    __syncthreads();
    if (ty == 0 && valid_m) {
      double tsq = 0.0, tsm = 0.0;
#pragma unroll
      for (int w = 0; w < 8; ++w) {
        tsq += sh_a[w][tx];
        tsm += sh_b[w][tx];
      }
      kfac_sig_diag[pm] = static_cast<T>(static_cast<double>(kfac_sig_diag[pm]) + (2.0 * inv_b_total) * tsq);
      if (kfac_sig_sum != nullptr) {
        kfac_sig_sum[pm] = static_cast<T>(static_cast<double>(kfac_sig_sum[pm]) + inv_b_total * tsm);
      }
    }
  }
}

template <typename T>
__global__ void env_diag_cutoff_5p_jet_kernel(std::size_t B_c,
                                              std::size_t ne_tot,
                                              std::size_t row_off,
                                              std::size_t n_el,
                                              std::size_t na,
                                              std::size_t D_out,
                                              T env_cutoff,
                                              const T* __restrict__ pi,
                                              const T* __restrict__ sigma,
                                              ConstDeviceJetView<T> ae_loc_5p,
                                              DeviceJetView<T> env_5p_out) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t rows = B_c * n_el;
  if (idx >= rows * D_out)
    return;
  const std::size_t m = idx % D_out;
  const std::size_t row = idx / D_out;
  const std::size_t b = row / n_el;
  const std::size_t bi = b * ne_tot + row_off + (row % n_el);

  double v = 0.0, g0 = 0.0, g1 = 0.0, g2 = 0.0, lp = 0.0;
  for (std::size_t I = 0; I < na; ++I) {
    T aev[3], aeg[3][3];
#pragma unroll
    for (int a = 0; a < 3; ++a) {
      aev[a] = ae_loc_5p.val_ptr(bi)[I * 3 + a];
      aeg[0][a] = ae_loc_5p.grad_ptr(bi, 0)[I * 3 + a];
      aeg[1][a] = ae_loc_5p.grad_ptr(bi, 1)[I * 3 + a];
      aeg[2][a] = ae_loc_5p.grad_ptr(bi, 2)[I * 3 + a];
    }
    double w = 1.0, wg0 = 0.0, wg1 = 0.0, wg2 = 0.0, wlap = 0.0;
    if (env_cutoff > T(0)) {
      const T u_sq = aev[0] * aev[0] + aev[1] * aev[1] + aev[2] * aev[2];
      T wt = T(0), dwt = T(0), d2wt = T(0);
      if (!fir_math::eval_p4_cutoff_u<T>(u_sq, env_cutoff, wt, dwt, d2wt))
        continue;
      double du_c[3], du_sq = 0.0, du_lap = 0.0;
#pragma unroll
      for (int c = 0; c < 3; ++c) {
        double dot = 0.0;
#pragma unroll
        for (int a = 0; a < 3; ++a) {
          dot += static_cast<double>(aev[a]) * static_cast<double>(aeg[c][a]);
          du_lap += 2.0 * static_cast<double>(aeg[c][a]) * static_cast<double>(aeg[c][a]);
        }
        du_c[c] = 2.0 * dot;
        du_sq += du_c[c] * du_c[c];
      }
      w = static_cast<double>(wt);
      wg0 = static_cast<double>(dwt) * du_c[0];
      wg1 = static_cast<double>(dwt) * du_c[1];
      wg2 = static_cast<double>(dwt) * du_c[2];
      wlap = static_cast<double>(dwt) * du_lap + static_cast<double>(d2wt) * du_sq;
    }

    double u_val[3], u_grad[3][3];
#pragma unroll
    for (int a = 0; a < 3; ++a) {
      const double sm = static_cast<double>(sigma[(I * 3 + a) * D_out + m]);
      u_val[a] = static_cast<double>(aev[a]) * sm;
      u_grad[0][a] = static_cast<double>(aeg[0][a]) * sm;
      u_grad[1][a] = static_cast<double>(aeg[1][a]) * sm;
      u_grad[2][a] = static_cast<double>(aeg[2][a]) * sm;
    }
    double r = 0.0, rg[3]{}, rlp = 0.0;
    scaled_norm_5p<double>(u_val, u_grad, r, rg, rlp);
    const double e = static_cast<double>(pi[I * D_out + m]) * exp(-r);
    const double eg0 = -e * rg[0], eg1 = -e * rg[1], eg2 = -e * rg[2];
    const double elp = -e * rlp + e * (rg[0] * rg[0] + rg[1] * rg[1] + rg[2] * rg[2]);

    v += e * w;
    g0 += eg0 * w + e * wg0;
    g1 += eg1 * w + e * wg1;
    g2 += eg2 * w + e * wg2;
    lp += elp * w + e * wlap + 2.0 * (eg0 * wg0 + eg1 * wg1 + eg2 * wg2);
  }

  env_5p_out.val_ptr(row)[m] = static_cast<T>(v);
  env_5p_out.grad_ptr(row, 0)[m] = static_cast<T>(g0);
  env_5p_out.grad_ptr(row, 1)[m] = static_cast<T>(g1);
  env_5p_out.grad_ptr(row, 2)[m] = static_cast<T>(g2);
  env_5p_out.lap_ptr(row)[m] = static_cast<T>(lp);
}

template <typename T>
__global__ void env_full_cutoff_5p_jet_kernel(std::size_t B_c,
                                              std::size_t ne_tot,
                                              std::size_t row_off,
                                              std::size_t n_el,
                                              std::size_t na,
                                              std::size_t D_out,
                                              T env_cutoff,
                                              const T* __restrict__ pi,
                                              const T* __restrict__ sigma,
                                              ConstDeviceJetView<T> ae_loc_5p,
                                              DeviceJetView<T> env_5p_out) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t rows = B_c * n_el;
  if (idx >= rows * D_out)
    return;
  const std::size_t m = idx % D_out;
  const std::size_t row = idx / D_out;
  const std::size_t b = row / n_el;
  const std::size_t bi = b * ne_tot + row_off + (row % n_el);

  double v = 0.0, g0 = 0.0, g1 = 0.0, g2 = 0.0, lp = 0.0;
  for (std::size_t I = 0; I < na; ++I) {
    T aev[3], aeg[3][3];
#pragma unroll
    for (int a = 0; a < 3; ++a) {
      aev[a] = ae_loc_5p.val_ptr(bi)[I * 3 + a];
      aeg[0][a] = ae_loc_5p.grad_ptr(bi, 0)[I * 3 + a];
      aeg[1][a] = ae_loc_5p.grad_ptr(bi, 1)[I * 3 + a];
      aeg[2][a] = ae_loc_5p.grad_ptr(bi, 2)[I * 3 + a];
    }
    double w = 1.0, wg0 = 0.0, wg1 = 0.0, wg2 = 0.0, wlap = 0.0;
    if (env_cutoff > T(0)) {
      const T u_sq = aev[0] * aev[0] + aev[1] * aev[1] + aev[2] * aev[2];
      T wt = T(0), dwt = T(0), d2wt = T(0);
      if (!fir_math::eval_p4_cutoff_u<T>(u_sq, env_cutoff, wt, dwt, d2wt))
        continue;
      double du_c[3], du_sq = 0.0, du_lap = 0.0;
#pragma unroll
      for (int c = 0; c < 3; ++c) {
        double dot = 0.0;
#pragma unroll
        for (int a = 0; a < 3; ++a) {
          dot += static_cast<double>(aev[a]) * static_cast<double>(aeg[c][a]);
          du_lap += 2.0 * static_cast<double>(aeg[c][a]) * static_cast<double>(aeg[c][a]);
        }
        du_c[c] = 2.0 * dot;
        du_sq += du_c[c] * du_c[c];
      }
      w = static_cast<double>(wt);
      wg0 = static_cast<double>(dwt) * du_c[0];
      wg1 = static_cast<double>(dwt) * du_c[1];
      wg2 = static_cast<double>(dwt) * du_c[2];
      wlap = static_cast<double>(dwt) * du_lap + static_cast<double>(d2wt) * du_sq;
    }

    double u_val[3]{0.0, 0.0, 0.0}, u_grad[3][3]{};
#pragma unroll
    for (int alpha = 0; alpha < 3; ++alpha) {
#pragma unroll
      for (int beta = 0; beta < 3; ++beta) {
        const double s = static_cast<double>(sigma[((alpha * 3 + beta) * na + I) * D_out + m]);
        u_val[beta] += static_cast<double>(aev[alpha]) * s;
        u_grad[0][beta] += static_cast<double>(aeg[0][alpha]) * s;
        u_grad[1][beta] += static_cast<double>(aeg[1][alpha]) * s;
        u_grad[2][beta] += static_cast<double>(aeg[2][alpha]) * s;
      }
    }
    double r = 0.0, rg[3]{}, rlp = 0.0;
    scaled_norm_5p<double>(u_val, u_grad, r, rg, rlp);
    const double e = static_cast<double>(pi[I * D_out + m]) * exp(-r);
    const double eg0 = -e * rg[0], eg1 = -e * rg[1], eg2 = -e * rg[2];
    const double elp = -e * rlp + e * (rg[0] * rg[0] + rg[1] * rg[1] + rg[2] * rg[2]);

    v += e * w;
    g0 += eg0 * w + e * wg0;
    g1 += eg1 * w + e * wg1;
    g2 += eg2 * w + e * wg2;
    lp += elp * w + e * wlap + 2.0 * (eg0 * wg0 + eg1 * wg1 + eg2 * wg2);
  }

  env_5p_out.val_ptr(row)[m] = static_cast<T>(v);
  env_5p_out.grad_ptr(row, 0)[m] = static_cast<T>(g0);
  env_5p_out.grad_ptr(row, 1)[m] = static_cast<T>(g1);
  env_5p_out.grad_ptr(row, 2)[m] = static_cast<T>(g2);
  env_5p_out.lap_ptr(row)[m] = static_cast<T>(lp);
}

template <typename T>
__global__ void fill_null_env_5p_kernel(std::size_t rows, std::size_t D_out, DeviceJetView<T> env_5p_out) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= rows * D_out)
    return;
  const std::size_t row = idx / D_out;
  const std::size_t m = idx % D_out;
  env_5p_out.val_ptr(row)[m] = T(1);
  env_5p_out.grad_ptr(row, 0)[m] = T(0);
  env_5p_out.grad_ptr(row, 1)[m] = T(0);
  env_5p_out.grad_ptr(row, 2)[m] = T(0);
  env_5p_out.lap_ptr(row)[m] = T(0);
}

template <typename T>
__global__ void env_iso_cutoff_vjp_per_walker_kernel(std::size_t B_c,
                                                     std::size_t ne_tot,
                                                     std::size_t row_off,
                                                     std::size_t n_el,
                                                     std::size_t na,
                                                     std::size_t D_out,
                                                     T env_cutoff,
                                                     const T* __restrict__ pi,
                                                     const T* __restrict__ sigma,
                                                     const T* __restrict__ r_ae_all,
                                                     const T* __restrict__ dEnv,
                                                     T* __restrict__ dpi_b_out,
                                                     T* __restrict__ dsig_b_out) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t sz = na * D_out;
  if (idx >= B_c * sz)
    return;
  const std::size_t b = idx / sz;
  const std::size_t pm = idx % sz;
  const std::size_t I = pm / D_out;
  const std::size_t m = pm % D_out;

  const T pi_v = pi[pm];
  const T sig_v = sigma[pm];
  T g_pi = T(0), g_sig = T(0);
  for (std::size_t i_loc = 0; i_loc < n_el; ++i_loc) {
    const std::size_t bi = b * ne_tot + row_off + i_loc;
    const T r = r_ae_all[bi * na + I];
    T f = T(1);
    if (env_cutoff > T(0)) {
      if (!fir_math::eval_p4_cutoff_val_from_r<T>(r, env_cutoff, f))
        continue;
    }
    const T de = dEnv[(b * n_el + i_loc) * D_out + m] * f;
    const T ex = fir_math::exp_t(-sig_v * r);
    const T dex = de * ex;
    g_pi += dex;
    g_sig = fir_math::fma_t(-dex * pi_v, r, g_sig);
  }
  dpi_b_out[idx] = g_pi;
  dsig_b_out[idx] = g_sig;
}

template <typename T>
__global__ void env_diag_cutoff_vjp_per_walker_kernel(std::size_t B_c,
                                                      std::size_t ne_tot,
                                                      std::size_t row_off,
                                                      std::size_t n_el,
                                                      std::size_t na,
                                                      std::size_t D_out,
                                                      T env_cutoff,
                                                      const T* __restrict__ pi,
                                                      const T* __restrict__ sigma,
                                                      const T* __restrict__ ae_all,
                                                      const T* __restrict__ dEnv,
                                                      T* __restrict__ dpi_b_out,
                                                      T* __restrict__ dsig_b_out) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t sz_pi = na * D_out;
  const std::size_t sz_sig = na * 3 * D_out;
  if (idx >= B_c * sz_pi)
    return;
  const std::size_t b = idx / sz_pi;
  const std::size_t pm = idx % sz_pi;
  const std::size_t I = pm / D_out;
  const std::size_t m = pm % D_out;

  const double pi_v = static_cast<double>(pi[pm]);
  const double s0 = static_cast<double>(sigma[(I * 3 + 0) * D_out + m]);
  const double s1 = static_cast<double>(sigma[(I * 3 + 1) * D_out + m]);
  const double s2 = static_cast<double>(sigma[(I * 3 + 2) * D_out + m]);

  double g_pi = 0.0, gs0 = 0.0, gs1 = 0.0, gs2 = 0.0;
  for (std::size_t i_loc = 0; i_loc < n_el; ++i_loc) {
    const std::size_t bi = b * ne_tot + row_off + i_loc;
    const T* ae_e = ae_all + (bi * na + I) * 3;
    const T ux_t = ae_e[0], uy_t = ae_e[1], uz_t = ae_e[2];
    T f = T(1);
    if (env_cutoff > T(0)) {
      T g1 = T(0), g2 = T(0);
      if (!fir_math::eval_p4_cutoff_u<T>(ux_t * ux_t + uy_t * uy_t + uz_t * uz_t, env_cutoff, f, g1, g2)) {
        continue;
      }
    }
    const double ux = static_cast<double>(ux_t), uy = static_cast<double>(uy_t), uz = static_cast<double>(uz_t);
    const double vx = ux * s0, vy = uy * s1, vz = uz * s2;
    const double r = sqrt(vx * vx + vy * vy + vz * vz);
    const double ex = exp(-r);
    const double inv_r = (r > 1e-30) ? (1.0 / r) : 0.0;
    const double de = static_cast<double>(dEnv[(b * n_el + i_loc) * D_out + m]) * static_cast<double>(f);
    g_pi += de * ex;
    const double sc = -de * pi_v * ex * inv_r;
    gs0 += sc * vx * ux;
    gs1 += sc * vy * uy;
    gs2 += sc * vz * uz;
  }
  dpi_b_out[idx] = static_cast<T>(g_pi);
  dsig_b_out[b * sz_sig + (I * 3 + 0) * D_out + m] = static_cast<T>(gs0);
  dsig_b_out[b * sz_sig + (I * 3 + 1) * D_out + m] = static_cast<T>(gs1);
  dsig_b_out[b * sz_sig + (I * 3 + 2) * D_out + m] = static_cast<T>(gs2);
}

template <typename T>
__global__ void env_full_cutoff_vjp_per_walker_kernel(std::size_t B_c,
                                                      std::size_t ne_tot,
                                                      std::size_t row_off,
                                                      std::size_t n_el,
                                                      std::size_t na,
                                                      std::size_t D_out,
                                                      T env_cutoff,
                                                      const T* __restrict__ pi,
                                                      const T* __restrict__ sigma,
                                                      const T* __restrict__ ae_all,
                                                      const T* __restrict__ dEnv,
                                                      T* __restrict__ dpi_b_out,
                                                      T* __restrict__ dsig_b_out,
                                                      T* __restrict__ dU_all_atoms_out) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t sz_im = na * D_out;
  if (idx >= B_c * sz_im)
    return;
  const std::size_t b = idx / sz_im;
  const std::size_t im = idx % sz_im;
  const std::size_t I = im / D_out;
  const std::size_t m = im % D_out;

  double s_mat[3][3];
#pragma unroll
  for (int alpha = 0; alpha < 3; ++alpha) {
#pragma unroll
    for (int beta = 0; beta < 3; ++beta) {
      s_mat[alpha][beta] = static_cast<double>(sigma[((alpha * 3 + beta) * na + I) * D_out + m]);
    }
  }
  const double pi_v = static_cast<double>(pi[im]);
  double g_pi = 0.0;
  double g_sig[3][3]{};

  for (std::size_t i_loc = 0; i_loc < n_el; ++i_loc) {
    const std::size_t bi = b * ne_tot + row_off + i_loc;
    const T* ae_e = ae_all + (bi * na + I) * 3;
    const T ux_t = ae_e[0], uy_t = ae_e[1], uz_t = ae_e[2];
    T f = T(1);
    if (env_cutoff > T(0)) {
      T g1 = T(0), g2 = T(0);
      if (!fir_math::eval_p4_cutoff_u<T>(ux_t * ux_t + uy_t * uy_t + uz_t * uz_t, env_cutoff, f, g1, g2)) {
        continue;
      }
    }
    const double u_vec[3] = {static_cast<double>(ux_t), static_cast<double>(uy_t), static_cast<double>(uz_t)};
    double um[3];
#pragma unroll
    for (int beta = 0; beta < 3; ++beta) {
      um[beta] = u_vec[0] * s_mat[0][beta] + u_vec[1] * s_mat[1][beta] + u_vec[2] * s_mat[2][beta];
    }
    const double r = sqrt(um[0] * um[0] + um[1] * um[1] + um[2] * um[2]);
    const double inv_r = (r > 1e-30) ? (1.0 / r) : 0.0;
    const double de = static_cast<double>(dEnv[(b * n_el + i_loc) * D_out + m]) * static_cast<double>(f);
    const double ex = exp(-r);
    g_pi += de * ex;
    const double sc = -de * pi_v * ex * inv_r;
    const std::size_t row_bt = b * n_el + i_loc;
#pragma unroll
    for (int beta = 0; beta < 3; ++beta) {
      const double du = sc * um[beta];
      if (dU_all_atoms_out != nullptr) {
        dU_all_atoms_out[(I * (B_c * n_el) + row_bt) * (3 * D_out) + static_cast<std::size_t>(beta) * D_out + m] =
            static_cast<T>(du);
      }
#pragma unroll
      for (int alpha = 0; alpha < 3; ++alpha) {
        g_sig[alpha][beta] += u_vec[alpha] * du;
      }
    }
  }
  dpi_b_out[idx] = static_cast<T>(g_pi);
  const std::size_t sz_sig = 3 * 3 * sz_im;
#pragma unroll
  for (int alpha = 0; alpha < 3; ++alpha) {
#pragma unroll
    for (int beta = 0; beta < 3; ++beta) {
      dsig_b_out[b * sz_sig + ((alpha * 3 + beta) * na + I) * D_out + m] = static_cast<T>(g_sig[alpha][beta]);
    }
  }
}

template <typename T>
__global__ void gather_ae_atom_fir_kernel(std::size_t B_c,
                                          std::size_t ne_tot,
                                          std::size_t row_off,
                                          std::size_t n_el,
                                          std::size_t na,
                                          std::size_t atom_I,
                                          T env_cutoff,
                                          const T* __restrict__ ae_all,
                                          T* __restrict__ ae_atom_out) {
  const std::size_t row = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (row >= B_c * n_el)
    return;
  const std::size_t b = row / n_el;
  const std::size_t bi = b * ne_tot + row_off + (row % n_el);
  const T* src = ae_all + (bi * na + atom_I) * 3;
  const T ux = src[0], uy = src[1], uz = src[2];
  if (env_cutoff > T(0)) {
    const T u_sq = ux * ux + uy * uy + uz * uz;
    if (!fir_math::is_within_cutoff_u<T>(u_sq, env_cutoff)) {
      ae_atom_out[row * 3 + 0] = T(0);
      ae_atom_out[row * 3 + 1] = T(0);
      ae_atom_out[row * 3 + 2] = T(0);
      return;
    }
  }
  ae_atom_out[row * 3 + 0] = ux;
  ae_atom_out[row * 3 + 1] = uy;
  ae_atom_out[row * 3 + 2] = uz;
}

template <typename T>
__global__ void accum_env_5p_coord_vjp_warp_kernel(std::size_t B_c,
                                                   std::size_t ne_tot,
                                                   std::size_t row_off,
                                                   std::size_t n_el,
                                                   std::size_t D_out,
                                                   ConstDeviceJetView<T> env_5p,
                                                   const T* __restrict__ o_lin,
                                                   const T* __restrict__ dY,
                                                   T* __restrict__ dX_out,
                                                   T* __restrict__ grad_r_acc) {
  const std::size_t row = (static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  if (row >= B_c * n_el)
    return;

  const std::size_t b = row / n_el;
  const std::size_t bi = b * ne_tot + row_off + (row % n_el);
  const T* ev = env_5p.val_ptr(row);
  const T* eg0 = env_5p.grad_ptr(row, 0);
  const T* eg1 = env_5p.grad_ptr(row, 1);
  const T* eg2 = env_5p.grad_ptr(row, 2);
  const T* ol = o_lin + row * D_out;
  const T* dy = dY + row * D_out;
  T* dx = dX_out + row * D_out;

  T g0 = T(0), g1 = T(0), g2 = T(0);
  for (std::size_t m = static_cast<std::size_t>(lane); m < D_out; m += 32) {
    const T dym = dy[m];
    dx[m] = dym * ev[m];
    const T de = dym * ol[m];
    g0 = fir_math::fma_t(de, eg0[m], g0);
    g1 = fir_math::fma_t(de, eg1[m], g1);
    g2 = fir_math::fma_t(de, eg2[m], g2);
  }
  g0 = fir_math::warp_sum<T>(g0);
  g1 = fir_math::warp_sum<T>(g1);
  g2 = fir_math::warp_sum<T>(g2);
  if (lane == 0 && grad_r_acc != nullptr) {
    grad_r_acc[bi * 3 + 0] += g0;
    grad_r_acc[bi * 3 + 1] += g1;
    grad_r_acc[bi * 3 + 2] += g2;
  }
}

}  // namespace env_detail

/// Cutoff-aware primal envelope `[B_c * n_el, D_out]`.
template <typename T>
inline void eval_fir_envelope_primal(CudaContext& ctx,
                                     DeviceArena& arena,
                                     std::size_t B_c,
                                     std::size_t ne_tot,
                                     std::size_t row_off,
                                     const net::EnvelopeSpec& spec,
                                     std::size_t ch_idx,
                                     double env_cutoff,
                                     const T* P,
                                     const T* d_ae_all,
                                     const T* d_r_ae_all,
                                     DeviceMatrixView<T> env_out) {
  const auto& cm = spec.channels[ch_idx];
  const std::size_t n_el = cm.n_elec_ch;
  const std::size_t D_out = cm.out_dim;
  const std::size_t na = spec.natoms;
  const std::size_t rows = B_c * n_el;
  const std::size_t tot = rows * D_out;
  if (tot == 0)
    return;

  auto launch_iso_primal = [&](std::size_t cols, T* dst) {
    const std::size_t n_col_blks = (cols + 255) / 256;
    const T cut = (env_cutoff > 0.0) ? static_cast<T>(env_cutoff) : T(0);
    if (n_col_blks <= 65535) {
      if constexpr (std::is_same_v<T, float>) {
        if (rows >= 256) {
          const dim3 grid(static_cast<unsigned int>((rows + 7) / 8), static_cast<unsigned int>(n_col_blks));
          if (env_cutoff > 0.0) {
            env_detail::env_iso_cutoff_primal_tiled_kernel<T, true, 8><<<grid, 256, 0, ctx.stream()>>>(
                B_c, ne_tot, row_off, n_el, na, cols, cut, P + cm.off_pi, P + cm.off_sigma, d_r_ae_all, dst);
            FERMINET_CUDA_LAUNCH_CHECK();
          } else {
            env_detail::env_iso_cutoff_primal_tiled_kernel<T, false, 8><<<grid, 256, 0, ctx.stream()>>>(
                B_c, ne_tot, row_off, n_el, na, cols, T(0), P + cm.off_pi, P + cm.off_sigma, d_r_ae_all, dst);
            FERMINET_CUDA_LAUNCH_CHECK();
          }
          return;
        }
      }
      const dim3 grid(static_cast<unsigned int>((rows + 3) / 4), static_cast<unsigned int>(n_col_blks));
      if (env_cutoff > 0.0) {
        env_detail::env_iso_cutoff_primal_tiled_kernel<T, true, 4><<<grid, 256, 0, ctx.stream()>>>(
            B_c, ne_tot, row_off, n_el, na, cols, cut, P + cm.off_pi, P + cm.off_sigma, d_r_ae_all, dst);
        FERMINET_CUDA_LAUNCH_CHECK();
      } else {
        env_detail::env_iso_cutoff_primal_tiled_kernel<T, false, 4><<<grid, 256, 0, ctx.stream()>>>(
            B_c, ne_tot, row_off, n_el, na, cols, T(0), P + cm.off_pi, P + cm.off_sigma, d_r_ae_all, dst);
        FERMINET_CUDA_LAUNCH_CHECK();
      }
      return;
    }
    env_detail::env_iso_cutoff_primal_kernel<T>
        <<<static_cast<unsigned int>((rows * cols + 255) / 256), 256, 0, ctx.stream()>>>(
            B_c, ne_tot, row_off, n_el, na, cols, cut, P + cm.off_pi, P + cm.off_sigma, d_r_ae_all, dst);
    FERMINET_CUDA_LAUNCH_CHECK();
  };

  if (spec.cfg.kind == net::EnvelopeKind::kIsotropic) {
    launch_iso_primal(D_out, env_out.data());
    return;
  }
  if (spec.cfg.kind == net::EnvelopeKind::kBottleneck) {
    DeviceArenaScope scope(arena);
    const std::size_t nenv = spec.cfg.bottleneck_nenv;
    DeviceMatrixView<T> bn = make_device_arena_matrix<T>(arena, rows, nenv);
    launch_iso_primal(nenv, bn.data());
    blas::gemm<T>(ctx, bn, ConstDeviceMatrixView<T>(P + cm.off_w, nenv, D_out), env_out);
    return;
  }

  if (env_cutoff <= 0.0) {
    detail::cuda_eval_envelope_channel_primal_batch<T>(ctx, B_c, ne_tot, row_off, spec, ch_idx, P, nullptr, d_ae_all,
                                                       d_r_ae_all, env_out);
    return;
  }

  const T cut = static_cast<T>(env_cutoff);
  switch (spec.cfg.kind) {
    case net::EnvelopeKind::kNull: {
      detail::cuda_eval_envelope_channel_primal_batch<T>(ctx, B_c, ne_tot, row_off, spec, ch_idx, P, nullptr, d_ae_all,
                                                         d_r_ae_all, env_out);
      return;
    }
    case net::EnvelopeKind::kDiagonal: {
      env_detail::env_diag_cutoff_primal_kernel<T>
          <<<static_cast<unsigned int>((tot + 255) / 256), 256, 0, ctx.stream()>>>(
              B_c, ne_tot, row_off, n_el, na, D_out, cut, P + cm.off_pi, P + cm.off_sigma, d_ae_all, env_out.data());
      FERMINET_CUDA_LAUNCH_CHECK();
      return;
    }
    case net::EnvelopeKind::kFull: {
      env_detail::env_full_cutoff_primal_kernel<T>
          <<<static_cast<unsigned int>((tot + 255) / 256), 256, 0, ctx.stream()>>>(
              B_c, ne_tot, row_off, n_el, na, D_out, cut, P + cm.off_pi, P + cm.off_sigma, d_ae_all, env_out.data());
      FERMINET_CUDA_LAUNCH_CHECK();
      return;
    }
    default:
      throw std::invalid_argument("GpuFirNodusFormer: unsupported envelope kind");
  }
}

/// Cutoff-aware 5-plane envelope Jet `[B_c * n_el, 5, 1, D_out]`.
template <typename T>
inline void eval_fir_envelope_5p_jet(CudaContext& ctx,
                                     DeviceArena& arena,
                                     std::size_t B_c,
                                     std::size_t ne_tot,
                                     std::size_t row_off,
                                     const net::EnvelopeSpec& spec,
                                     std::size_t ch_idx,
                                     double env_cutoff,
                                     const T* P,
                                     ConstDeviceJetView<T> ae_loc_5p,
                                     ConstDeviceJetView<T> rae_loc_5p,
                                     DeviceJetView<T> env_5p_out) {
  const auto& cm = spec.channels[ch_idx];
  const std::size_t n_el = cm.n_elec_ch;
  const std::size_t D_out = cm.out_dim;
  const std::size_t na = spec.natoms;
  const std::size_t rows = B_c * n_el;
  const std::size_t tot = rows * D_out;
  if (tot == 0)
    return;

  const T cut = (env_cutoff > 0.0) ? static_cast<T>(env_cutoff) : T(0);
  auto launch_iso_5p = [&](std::size_t cols, DeviceJetView<T> out_jet) {
    const dim3 grid(static_cast<unsigned int>((rows + 3) / 4), static_cast<unsigned int>((cols + 255) / 256));
    if (env_cutoff > 0.0) {
      env_detail::env_iso_cutoff_5p_jet_tiled_kernel<T, true, 4><<<grid, 256, 0, ctx.stream()>>>(
          B_c, ne_tot, row_off, n_el, na, cols, cut, P + cm.off_pi, P + cm.off_sigma, rae_loc_5p, out_jet);
      FERMINET_CUDA_LAUNCH_CHECK();
    } else {
      env_detail::env_iso_cutoff_5p_jet_tiled_kernel<T, false, 4><<<grid, 256, 0, ctx.stream()>>>(
          B_c, ne_tot, row_off, n_el, na, cols, T(0), P + cm.off_pi, P + cm.off_sigma, rae_loc_5p, out_jet);
      FERMINET_CUDA_LAUNCH_CHECK();
    }
  };

  switch (spec.cfg.kind) {
    case net::EnvelopeKind::kNull: {
      env_detail::fill_null_env_5p_kernel<T>
          <<<static_cast<unsigned int>((tot + 255) / 256), 256, 0, ctx.stream()>>>(rows, D_out, env_5p_out);
      FERMINET_CUDA_LAUNCH_CHECK();
      return;
    }
    case net::EnvelopeKind::kIsotropic: {
      launch_iso_5p(D_out, env_5p_out);
      return;
    }
    case net::EnvelopeKind::kBottleneck: {
      DeviceArenaScope scope(arena);
      const std::size_t nenv = spec.cfg.bottleneck_nenv;
      DeviceJetView<T> bn_5p = make_device_arena_jet<T>(arena, rows, 3, 1, nenv);
      launch_iso_5p(nenv, bn_5p);
      cuda_linear_jet<T>(ctx, bn_5p, ConstDeviceMatrixView<T>(P + cm.off_w, nenv, D_out), nullptr, env_5p_out);
      return;
    }
    case net::EnvelopeKind::kDiagonal: {
      env_detail::env_diag_cutoff_5p_jet_kernel<T>
          <<<static_cast<unsigned int>((tot + 255) / 256), 256, 0, ctx.stream()>>>(
              B_c, ne_tot, row_off, n_el, na, D_out, cut, P + cm.off_pi, P + cm.off_sigma, ae_loc_5p, env_5p_out);
      FERMINET_CUDA_LAUNCH_CHECK();
      return;
    }
    case net::EnvelopeKind::kFull: {
      env_detail::env_full_cutoff_5p_jet_kernel<T>
          <<<static_cast<unsigned int>((tot + 255) / 256), 256, 0, ctx.stream()>>>(
              B_c, ne_tot, row_off, n_el, na, D_out, cut, P + cm.off_pi, P + cm.off_sigma, ae_loc_5p, env_5p_out);
      FERMINET_CUDA_LAUNCH_CHECK();
      return;
    }
    default:
      throw std::invalid_argument("GpuFirNodusFormer: unsupported envelope kind");
  }
}

/// Cutoff-aware envelope 1st-order coordinate VJP (`val_grad`): computes `dX = dY * env` AND
/// accumulates `grad_r += sum_m (dY * o_lin) * grad(env)`.
template <typename T>
inline void eval_fir_envelope_coord_vjp(CudaContext& ctx,
                                        DeviceArena& arena,
                                        std::size_t B_c,
                                        std::size_t ne_tot,
                                        std::size_t row_off,
                                        const net::EnvelopeSpec& spec,
                                        std::size_t ch_idx,
                                        double env_cutoff,
                                        const T* P,
                                        ConstDeviceJetView<T> ae_loc_5p,
                                        ConstDeviceJetView<T> rae_loc_5p,
                                        const T* o_lin,
                                        const T* dY,
                                        T* dX_out,
                                        T* grad_r_acc) {
  const auto& cm = spec.channels[ch_idx];
  const std::size_t n_el = cm.n_elec_ch;
  const std::size_t D_out = cm.out_dim;
  const std::size_t rows = B_c * n_el;
  if (rows * D_out == 0)
    return;

  if (spec.cfg.kind == net::EnvelopeKind::kNull) {
    FERMINET_CUDA_CHECK(cudaMemcpyAsync(dX_out, dY, rows * D_out * sizeof(T), cudaMemcpyDeviceToDevice, ctx.stream()));
    return;
  }

  DeviceArenaScope scope(arena);
  DeviceJetView<T> env_5p = make_device_arena_jet<T>(arena, rows, 3, 1, D_out);
  eval_fir_envelope_5p_jet<T>(ctx, arena, B_c, ne_tot, row_off, spec, ch_idx, env_cutoff, P, ae_loc_5p, rae_loc_5p,
                              env_5p);
  env_detail::accum_env_5p_coord_vjp_warp_kernel<T>
      <<<static_cast<unsigned int>((rows * 32 + 127) / 128), 128, 0, ctx.stream()>>>(
          B_c, ne_tot, row_off, n_el, D_out, env_5p, o_lin, dY, dX_out, grad_r_acc);
  FERMINET_CUDA_LAUNCH_CHECK();
}

/// Fast fused launchers for `kIsotropic` / `kNull` envelopes across Primal, Jet, and ValGrad.
/// Optional trailing `rae_loc_5p` + `env_coord_out` computes `[B_c*ns, 3, K_det*rank]` coordinate
/// gradients of the envelope in the same `exp` pass (zero extra `exp` in backward when cached!).
template <typename T>
inline void launch_fir_iso_env_plr_primal(CudaContext& ctx,
                                          std::size_t B_c,
                                          std::size_t ne,
                                          std::size_t row_off,
                                          const net::EnvelopeSpec& spec,
                                          std::size_t ch_idx,
                                          std::size_t k_tot,
                                          std::size_t k_start,
                                          std::size_t K_det,
                                          std::size_t rank,
                                          std::size_t olr_ld,
                                          double env_cutoff,
                                          const T* P,
                                          const T* d_r_ae_all,
                                          const T* olr_ch,
                                          T* env_saved_out,
                                          T* plr_out,
                                          ConstDeviceJetView<T> rae_loc_5p = {},
                                          T* env_coord_out = nullptr) {
  const auto& cm = spec.channels[ch_idx];
  const std::size_t ns = cm.n_elec_ch;
  const std::size_t na = spec.natoms;
  const std::size_t rows = B_c * ns;
  const std::size_t mr_act = K_det * rank;
  if (rows * mr_act == 0)
    return;
  const bool is_null = (spec.cfg.kind == net::EnvelopeKind::kNull);
  const bool has_cut = (env_cutoff > 0.0 && !is_null);
  const bool save_coord = (!is_null && env_coord_out != nullptr && !rae_loc_5p.empty());
  const T* pi = is_null ? nullptr : (P + cm.off_pi);
  const T* sig = is_null ? nullptr : (P + cm.off_sigma);
  const T cut = has_cut ? static_cast<T>(env_cutoff) : T(0);
  const unsigned int col_blks = static_cast<unsigned int>((mr_act + 255) / 256);

  if (save_coord) {
    if constexpr (std::is_same_v<T, float>) {
      if (rows >= 256) {
        const dim3 grid(static_cast<unsigned int>((rows + 7) / 8), col_blks);
        if (has_cut) {
          env_detail::fir_iso_env_plr_primal_tiled_kernel<T, true, 8, true><<<grid, 256, 0, ctx.stream()>>>(
              B_c, ne, na, ns, row_off, k_tot, k_start, K_det, rank, olr_ld, false, cut, pi, sig, d_r_ae_all,
              rae_loc_5p, olr_ch, env_saved_out, env_coord_out, plr_out);
          FERMINET_CUDA_LAUNCH_CHECK();
        } else {
          env_detail::fir_iso_env_plr_primal_tiled_kernel<T, false, 8, true><<<grid, 256, 0, ctx.stream()>>>(
              B_c, ne, na, ns, row_off, k_tot, k_start, K_det, rank, olr_ld, false, T(0), pi, sig, d_r_ae_all,
              rae_loc_5p, olr_ch, env_saved_out, env_coord_out, plr_out);
          FERMINET_CUDA_LAUNCH_CHECK();
        }
        return;
      }
    }
    const dim3 grid(static_cast<unsigned int>((rows + 3) / 4), col_blks);
    if (has_cut) {
      env_detail::fir_iso_env_plr_primal_tiled_kernel<T, true, 4, true><<<grid, 256, 0, ctx.stream()>>>(
          B_c, ne, na, ns, row_off, k_tot, k_start, K_det, rank, olr_ld, false, cut, pi, sig, d_r_ae_all, rae_loc_5p,
          olr_ch, env_saved_out, env_coord_out, plr_out);
      FERMINET_CUDA_LAUNCH_CHECK();
    } else {
      env_detail::fir_iso_env_plr_primal_tiled_kernel<T, false, 4, true><<<grid, 256, 0, ctx.stream()>>>(
          B_c, ne, na, ns, row_off, k_tot, k_start, K_det, rank, olr_ld, false, T(0), pi, sig, d_r_ae_all, rae_loc_5p,
          olr_ch, env_saved_out, env_coord_out, plr_out);
      FERMINET_CUDA_LAUNCH_CHECK();
    }
    return;
  }

  if constexpr (std::is_same_v<T, float>) {
    if (rows >= 256) {
      const dim3 grid(static_cast<unsigned int>((rows + 7) / 8), col_blks);
      if (has_cut) {
        env_detail::fir_iso_env_plr_primal_tiled_kernel<T, true, 8, false>
            <<<grid, 256, 0, ctx.stream()>>>(B_c, ne, na, ns, row_off, k_tot, k_start, K_det, rank, olr_ld, false, cut,
                                             pi, sig, d_r_ae_all, rae_loc_5p, olr_ch, env_saved_out, nullptr, plr_out);
        FERMINET_CUDA_LAUNCH_CHECK();
      } else {
        env_detail::fir_iso_env_plr_primal_tiled_kernel<T, false, 8, false><<<grid, 256, 0, ctx.stream()>>>(
            B_c, ne, na, ns, row_off, k_tot, k_start, K_det, rank, olr_ld, is_null, T(0), pi, sig, d_r_ae_all,
            rae_loc_5p, olr_ch, env_saved_out, nullptr, plr_out);
        FERMINET_CUDA_LAUNCH_CHECK();
      }
      return;
    }
  }
  const dim3 grid(static_cast<unsigned int>((rows + 3) / 4), col_blks);
  if (has_cut) {
    env_detail::fir_iso_env_plr_primal_tiled_kernel<T, true, 4, false>
        <<<grid, 256, 0, ctx.stream()>>>(B_c, ne, na, ns, row_off, k_tot, k_start, K_det, rank, olr_ld, false, cut, pi,
                                         sig, d_r_ae_all, rae_loc_5p, olr_ch, env_saved_out, nullptr, plr_out);
    FERMINET_CUDA_LAUNCH_CHECK();
  } else {
    env_detail::fir_iso_env_plr_primal_tiled_kernel<T, false, 4, false>
        <<<grid, 256, 0, ctx.stream()>>>(B_c, ne, na, ns, row_off, k_tot, k_start, K_det, rank, olr_ld, is_null, T(0),
                                         pi, sig, d_r_ae_all, rae_loc_5p, olr_ch, env_saved_out, nullptr, plr_out);
    FERMINET_CUDA_LAUNCH_CHECK();
  }
}

template <typename T>
inline void launch_fir_iso_env_1e_and_lowrank_A_primal(CudaContext& ctx,
                                                       std::size_t B_c,
                                                       std::size_t ne,
                                                       std::size_t row_off,
                                                       const net::EnvelopeSpec& spec,
                                                       std::size_t ch_idx,
                                                       std::size_t k_tot,
                                                       std::size_t k_start,
                                                       std::size_t K_det,
                                                       std::size_t rank,
                                                       std::size_t o1_ld,
                                                       double env_cutoff,
                                                       const T* P,
                                                       const T* bias,
                                                       const T* d_r_ae_all,
                                                       const T* o1_ch,
                                                       const T* plr_in,
                                                       const T* v_active,
                                                       T* o1_biased_out,
                                                       T* env_saved_out,
                                                       T* full_A_out,
                                                       ConstDeviceJetView<T> rae_loc_5p = {},
                                                       T* env_coord_out = nullptr) {
  const auto& cm = spec.channels[ch_idx];
  const std::size_t ns = cm.n_elec_ch;
  const std::size_t na = spec.natoms;
  const std::size_t rows = B_c * ns;
  const std::size_t m1_act = K_det * ne;
  if (rows * m1_act == 0)
    return;
  const bool is_null = (spec.cfg.kind == net::EnvelopeKind::kNull);
  const bool has_cut = (env_cutoff > 0.0 && !is_null);
  const bool save_coord = (!is_null && env_coord_out != nullptr && !rae_loc_5p.empty());
  const T* pi = is_null ? nullptr : (P + cm.off_pi);
  const T* sig = is_null ? nullptr : (P + cm.off_sigma);
  const T cut = has_cut ? static_cast<T>(env_cutoff) : T(0);
  const unsigned int col_blks = static_cast<unsigned int>((m1_act + 255) / 256);

  const std::size_t max_k_blk = (ne > 0) ? std::min<std::size_t>(K_det, (255u / ne) + 2u) : 1u;
  const std::size_t plr_elems_per_row =
      (plr_in != nullptr && v_active != nullptr && rank > 0) ? (max_k_blk * rank) : 0u;

  if (save_coord) {
    if constexpr (std::is_same_v<T, float>) {
      if (rows >= 256) {
        const bool use_smem_plr = (plr_elems_per_row > 0 && plr_elems_per_row <= 512);
        const std::size_t smem_b = use_smem_plr ? (8u * plr_elems_per_row * sizeof(T)) : 0u;
        const dim3 grid(static_cast<unsigned int>((rows + 7) / 8), col_blks);
        if (has_cut) {
          env_detail::fir_iso_env_1e_and_lowrank_A_primal_tiled_kernel<T, true, 8, true>
              <<<grid, 256, smem_b, ctx.stream()>>>(B_c, ne, na, ns, row_off, k_tot, k_start, K_det, rank, o1_ld, false,
                                                    use_smem_plr, cut, o1_ch, bias, pi, sig, d_r_ae_all, rae_loc_5p,
                                                    plr_in, v_active, o1_biased_out, env_saved_out, env_coord_out,
                                                    full_A_out);
          FERMINET_CUDA_LAUNCH_CHECK();
        } else {
          env_detail::fir_iso_env_1e_and_lowrank_A_primal_tiled_kernel<T, false, 8, true>
              <<<grid, 256, smem_b, ctx.stream()>>>(B_c, ne, na, ns, row_off, k_tot, k_start, K_det, rank, o1_ld, false,
                                                    use_smem_plr, T(0), o1_ch, bias, pi, sig, d_r_ae_all, rae_loc_5p,
                                                    plr_in, v_active, o1_biased_out, env_saved_out, env_coord_out,
                                                    full_A_out);
          FERMINET_CUDA_LAUNCH_CHECK();
        }
        return;
      }
    }
    const bool use_smem_plr = (plr_elems_per_row > 0 && plr_elems_per_row <= 512);
    const std::size_t smem_b = use_smem_plr ? (4u * plr_elems_per_row * sizeof(T)) : 0u;
    const dim3 grid(static_cast<unsigned int>((rows + 3) / 4), col_blks);
    if (has_cut) {
      env_detail::fir_iso_env_1e_and_lowrank_A_primal_tiled_kernel<T, true, 4, true>
          <<<grid, 256, smem_b, ctx.stream()>>>(B_c, ne, na, ns, row_off, k_tot, k_start, K_det, rank, o1_ld, false,
                                                use_smem_plr, cut, o1_ch, bias, pi, sig, d_r_ae_all, rae_loc_5p, plr_in,
                                                v_active, o1_biased_out, env_saved_out, env_coord_out, full_A_out);
      FERMINET_CUDA_LAUNCH_CHECK();
    } else {
      env_detail::fir_iso_env_1e_and_lowrank_A_primal_tiled_kernel<T, false, 4, true>
          <<<grid, 256, smem_b, ctx.stream()>>>(
              B_c, ne, na, ns, row_off, k_tot, k_start, K_det, rank, o1_ld, false, use_smem_plr, T(0), o1_ch, bias, pi,
              sig, d_r_ae_all, rae_loc_5p, plr_in, v_active, o1_biased_out, env_saved_out, env_coord_out, full_A_out);
      FERMINET_CUDA_LAUNCH_CHECK();
    }
    return;
  }

  if constexpr (std::is_same_v<T, float>) {
    if (rows >= 256) {
      const bool use_smem_plr = (plr_elems_per_row > 0 && plr_elems_per_row <= 512);
      const std::size_t smem_b = use_smem_plr ? (8u * plr_elems_per_row * sizeof(T)) : 0u;
      const dim3 grid(static_cast<unsigned int>((rows + 7) / 8), col_blks);
      if (has_cut) {
        env_detail::fir_iso_env_1e_and_lowrank_A_primal_tiled_kernel<T, true, 8, false>
            <<<grid, 256, smem_b, ctx.stream()>>>(B_c, ne, na, ns, row_off, k_tot, k_start, K_det, rank, o1_ld, false,
                                                  use_smem_plr, cut, o1_ch, bias, pi, sig, d_r_ae_all, rae_loc_5p,
                                                  plr_in, v_active, o1_biased_out, env_saved_out, nullptr, full_A_out);
        FERMINET_CUDA_LAUNCH_CHECK();
      } else {
        env_detail::fir_iso_env_1e_and_lowrank_A_primal_tiled_kernel<T, false, 8, false>
            <<<grid, 256, smem_b, ctx.stream()>>>(B_c, ne, na, ns, row_off, k_tot, k_start, K_det, rank, o1_ld, is_null,
                                                  use_smem_plr, T(0), o1_ch, bias, pi, sig, d_r_ae_all, rae_loc_5p,
                                                  plr_in, v_active, o1_biased_out, env_saved_out, nullptr, full_A_out);
        FERMINET_CUDA_LAUNCH_CHECK();
      }
      return;
    }
  }
  const bool use_smem_plr = (plr_elems_per_row > 0 && plr_elems_per_row <= 512);
  const std::size_t smem_b = use_smem_plr ? (4u * plr_elems_per_row * sizeof(T)) : 0u;
  const dim3 grid(static_cast<unsigned int>((rows + 3) / 4), col_blks);
  if (has_cut) {
    env_detail::fir_iso_env_1e_and_lowrank_A_primal_tiled_kernel<T, true, 4, false>
        <<<grid, 256, smem_b, ctx.stream()>>>(B_c, ne, na, ns, row_off, k_tot, k_start, K_det, rank, o1_ld, false,
                                              use_smem_plr, cut, o1_ch, bias, pi, sig, d_r_ae_all, rae_loc_5p, plr_in,
                                              v_active, o1_biased_out, env_saved_out, nullptr, full_A_out);
    FERMINET_CUDA_LAUNCH_CHECK();
  } else {
    env_detail::fir_iso_env_1e_and_lowrank_A_primal_tiled_kernel<T, false, 4, false>
        <<<grid, 256, smem_b, ctx.stream()>>>(B_c, ne, na, ns, row_off, k_tot, k_start, K_det, rank, o1_ld, is_null,
                                              use_smem_plr, T(0), o1_ch, bias, pi, sig, d_r_ae_all, rae_loc_5p, plr_in,
                                              v_active, o1_biased_out, env_saved_out, nullptr, full_A_out);
    FERMINET_CUDA_LAUNCH_CHECK();
  }
}

template <typename T>
inline void launch_fir_fuse_iso_env_1e_5p_scatter(CudaContext& ctx,
                                                  std::size_t B_c,
                                                  std::size_t ne,
                                                  std::size_t row_off,
                                                  const net::EnvelopeSpec& spec,
                                                  std::size_t ch_idx,
                                                  std::size_t k_tot,
                                                  std::size_t k_start,
                                                  std::size_t K_det,
                                                  double env_cutoff,
                                                  const T* P,
                                                  ConstDeviceJetView<T> rae_loc_5p,
                                                  ConstDeviceJetView<T> orb1e_5p,
                                                  T* a1e_val,
                                                  T* a1e_grad,
                                                  T* a1e_lap,
                                                  T* env_val_out = nullptr) {
  const auto& cm = spec.channels[ch_idx];
  const std::size_t ns = cm.n_elec_ch;
  const std::size_t na = spec.natoms;
  const std::size_t rows = B_c * ns;
  const std::size_t m1_act = K_det * ne;
  if (rows * m1_act == 0)
    return;
  const bool is_null = (spec.cfg.kind == net::EnvelopeKind::kNull);
  const T* pi = is_null ? nullptr : (P + cm.off_pi);
  const T* sig = is_null ? nullptr : (P + cm.off_sigma);
  const dim3 grid(static_cast<unsigned int>((rows + 3) / 4), static_cast<unsigned int>((m1_act + 255) / 256));
  if (env_cutoff > 0.0 && !is_null) {
    env_detail::fir_fuse_iso_env_1e_5p_scatter_tiled_kernel<T, true, 4><<<grid, 256, 0, ctx.stream()>>>(
        B_c, ne, na, ns, row_off, k_tot, k_start, K_det, false, static_cast<T>(env_cutoff), pi, sig, rae_loc_5p,
        orb1e_5p, a1e_val, a1e_grad, a1e_lap, env_val_out);
    FERMINET_CUDA_LAUNCH_CHECK();
  } else {
    env_detail::fir_fuse_iso_env_1e_5p_scatter_tiled_kernel<T, false, 4>
        <<<grid, 256, 0, ctx.stream()>>>(B_c, ne, na, ns, row_off, k_tot, k_start, K_det, is_null, T(0), pi, sig,
                                         rae_loc_5p, orb1e_5p, a1e_val, a1e_grad, a1e_lap, env_val_out);
    FERMINET_CUDA_LAUNCH_CHECK();
  }
}

/// Fused isotropic/null envelope coordinate VJP from contiguous channel `dY [B_c*ns, channels]`.
/// Safe for `dX_out == env_saved` in-place! Optional `env_coord` skips all backward `exp` calls.
template <typename T>
inline void launch_fir_iso_env_coord_vjp(CudaContext& ctx,
                                         DeviceArena& arena,
                                         std::size_t B_c,
                                         std::size_t ne,
                                         std::size_t row_off,
                                         const net::EnvelopeSpec& spec,
                                         std::size_t ch_idx,
                                         std::size_t channels,
                                         std::size_t col_off,
                                         std::size_t env_ld,
                                         double env_cutoff,
                                         const T* P,
                                         ConstDeviceJetView<T> rae_loc_5p,
                                         const T* o_lin,
                                         const T* env_saved,
                                         const T* dY,
                                         T* dX_out,
                                         T* grad_r_acc,
                                         const T* env_coord = nullptr) {
  (void)arena;
  const auto& cm = spec.channels[ch_idx];
  const std::size_t ns = cm.n_elec_ch;
  const std::size_t na = spec.natoms;
  const std::size_t rows = B_c * ns;
  if (rows * channels == 0)
    return;

  const bool is_null = (spec.cfg.kind == net::EnvelopeKind::kNull);
  if (is_null) {
    if (dX_out != nullptr && dX_out != dY) {
      FERMINET_CUDA_CHECK(
          cudaMemcpyAsync(dX_out, dY, rows * channels * sizeof(T), cudaMemcpyDeviceToDevice, ctx.stream()));
    }
    return;
  }

  if (env_coord != nullptr) {
    env_detail::fir_iso_env_coord_vjp_cached_kernel<T, false>
        <<<static_cast<unsigned int>(rows), 256, 0, ctx.stream()>>>(ne, row_off, ns, 1, channels, channels, false,
                                                                    o_lin, env_saved, env_coord, dY, nullptr, dX_out,
                                                                    grad_r_acc);
    FERMINET_CUDA_LAUNCH_CHECK();
    return;
  }

  const bool has_cut = (env_cutoff > 0.0);
  const T cut = has_cut ? static_cast<T>(env_cutoff) : T(0);
  const unsigned int col_blks = static_cast<unsigned int>((channels + 255) / 256);
  if constexpr (std::is_same_v<T, float>) {
    if (rows >= 256) {
      const dim3 grid(static_cast<unsigned int>((rows + 7) / 8), col_blks);
      if (has_cut) {
        env_detail::fir_iso_env_coord_vjp_tiled_kernel<T, true, 8, false><<<grid, 256, 0, ctx.stream()>>>(
            rows, ne, row_off, ns, na, 1, channels, channels, col_off, env_ld, false, cut, o_lin, env_saved, dY,
            nullptr, P + cm.off_pi, P + cm.off_sigma, rae_loc_5p, dX_out, grad_r_acc);
        FERMINET_CUDA_LAUNCH_CHECK();
      } else {
        env_detail::fir_iso_env_coord_vjp_tiled_kernel<T, false, 8, false><<<grid, 256, 0, ctx.stream()>>>(
            rows, ne, row_off, ns, na, 1, channels, channels, col_off, env_ld, false, T(0), o_lin, env_saved, dY,
            nullptr, P + cm.off_pi, P + cm.off_sigma, rae_loc_5p, dX_out, grad_r_acc);
        FERMINET_CUDA_LAUNCH_CHECK();
      }
      return;
    }
  }
  const dim3 grid(static_cast<unsigned int>((rows + 3) / 4), col_blks);
  if (has_cut) {
    env_detail::fir_iso_env_coord_vjp_tiled_kernel<T, true, 4, false><<<grid, 256, 0, ctx.stream()>>>(
        rows, ne, row_off, ns, na, 1, channels, channels, col_off, env_ld, false, cut, o_lin, env_saved, dY, nullptr,
        P + cm.off_pi, P + cm.off_sigma, rae_loc_5p, dX_out, grad_r_acc);
    FERMINET_CUDA_LAUNCH_CHECK();
  } else {
    env_detail::fir_iso_env_coord_vjp_tiled_kernel<T, false, 4, false><<<grid, 256, 0, ctx.stream()>>>(
        rows, ne, row_off, ns, na, 1, channels, channels, col_off, env_ld, false, T(0), o_lin, env_saved, dY, nullptr,
        P + cm.off_pi, P + cm.off_sigma, rae_loc_5p, dX_out, grad_r_acc);
    FERMINET_CUDA_LAUNCH_CHECK();
  }
}

/// Fused gather + scaling + isotropic/null envelope coordinate VJP directly from `[B_c, K_det, ne, M]`
/// (`invT` with `M = ne` and `wk_k = det_weights`, OR `dP` with `M = rank` and `wk_k = nullptr`)!
/// Skips `scale_ainv_T_to_dA_kernel`, `gather_dorb_channel_slice_kernel`, and `dA`/`dY` buffers!
/// Safe for `dX_out == env_saved` in-place! Optional `env_coord` skips all backward `exp` calls.
template <typename T>
inline void launch_fir_iso_env_coord_vjp_from_dM(CudaContext& ctx,
                                                 std::size_t B_c,
                                                 std::size_t ne,
                                                 std::size_t row_off,
                                                 const net::EnvelopeSpec& spec,
                                                 std::size_t ch_idx,
                                                 std::size_t K_det,
                                                 std::size_t M,
                                                 std::size_t col_off,
                                                 std::size_t env_ld,
                                                 double env_cutoff,
                                                 const T* P,
                                                 ConstDeviceJetView<T> rae_loc_5p,
                                                 const T* o_lin,
                                                 const T* env_saved,
                                                 const T* dM_b_k_ne_M,
                                                 const double* wk_k,
                                                 T* dX_out,
                                                 T* grad_r_acc,
                                                 const T* env_coord = nullptr) {
  const auto& cm = spec.channels[ch_idx];
  const std::size_t ns = cm.n_elec_ch;
  const std::size_t na = spec.natoms;
  const std::size_t rows = B_c * ns;
  const std::size_t channels = K_det * M;
  if (rows * channels == 0)
    return;

  const bool is_null = (spec.cfg.kind == net::EnvelopeKind::kNull);
  if (is_null || env_coord != nullptr) {
    env_detail::fir_iso_env_coord_vjp_cached_kernel<T, true><<<static_cast<unsigned int>(rows), 256, 0, ctx.stream()>>>(
        ne, row_off, ns, K_det, M, channels, is_null, o_lin, env_saved, env_coord, dM_b_k_ne_M, wk_k, dX_out,
        grad_r_acc);
    FERMINET_CUDA_LAUNCH_CHECK();
    return;
  }

  const bool has_cut = (env_cutoff > 0.0);
  const T cut = has_cut ? static_cast<T>(env_cutoff) : T(0);
  const unsigned int col_blks = static_cast<unsigned int>((channels + 255) / 256);
  const T* pi = P + cm.off_pi;
  const T* sig = P + cm.off_sigma;
  if constexpr (std::is_same_v<T, float>) {
    if (rows >= 256) {
      const dim3 grid(static_cast<unsigned int>((rows + 7) / 8), col_blks);
      if (has_cut) {
        env_detail::fir_iso_env_coord_vjp_tiled_kernel<T, true, 8, true><<<grid, 256, 0, ctx.stream()>>>(
            rows, ne, row_off, ns, na, K_det, M, channels, col_off, env_ld, false, cut, o_lin, env_saved, dM_b_k_ne_M,
            wk_k, pi, sig, rae_loc_5p, dX_out, grad_r_acc);
        FERMINET_CUDA_LAUNCH_CHECK();
      } else {
        env_detail::fir_iso_env_coord_vjp_tiled_kernel<T, false, 8, true><<<grid, 256, 0, ctx.stream()>>>(
            rows, ne, row_off, ns, na, K_det, M, channels, col_off, env_ld, false, T(0), o_lin, env_saved, dM_b_k_ne_M,
            wk_k, pi, sig, rae_loc_5p, dX_out, grad_r_acc);
        FERMINET_CUDA_LAUNCH_CHECK();
      }
      return;
    }
  }
  const dim3 grid(static_cast<unsigned int>((rows + 3) / 4), col_blks);
  if (has_cut) {
    env_detail::fir_iso_env_coord_vjp_tiled_kernel<T, true, 4, true>
        <<<grid, 256, 0, ctx.stream()>>>(rows, ne, row_off, ns, na, K_det, M, channels, col_off, env_ld, false, cut,
                                         o_lin, env_saved, dM_b_k_ne_M, wk_k, pi, sig, rae_loc_5p, dX_out, grad_r_acc);
    FERMINET_CUDA_LAUNCH_CHECK();
  } else {
    env_detail::fir_iso_env_coord_vjp_tiled_kernel<T, false, 4, true>
        <<<grid, 256, 0, ctx.stream()>>>(rows, ne, row_off, ns, na, K_det, M, channels, col_off, env_ld, false, T(0),
                                         o_lin, env_saved, dM_b_k_ne_M, wk_k, pi, sig, rae_loc_5p, dX_out, grad_r_acc);
    FERMINET_CUDA_LAUNCH_CHECK();
  }
}

/// Cutoff-aware envelope parameter VJP + KFAC (`eval_param_grad` / `eval_orbitals_mse_grad`).
/// When `env_precomp != nullptr` and `spec.cfg.kind == kIsotropic`, reuses the forward-computed
/// envelope (zero duplicate `env_isotropic_primal_kernel`!) and fuses parameter VJP + KFAC without
/// materializing `[B_c, na, D_out]` `dpi_b` / `dsig_b`!
template <typename T>
inline void eval_fir_envelope_vjp(CudaContext& ctx,
                                  DeviceArena& arena,
                                  std::size_t B_c,
                                  std::size_t B_total,
                                  std::size_t ne_tot,
                                  std::size_t row_off,
                                  const net::EnvelopeSpec& spec,
                                  std::size_t ch_idx,
                                  double env_cutoff,
                                  const T* P,
                                  const T* d_ae_all,
                                  const T* d_r_ae_all,
                                  ConstDeviceMatrixView<T> X_pre_env,
                                  ConstDeviceMatrixView<T> dY,
                                  DeviceMatrixView<T> dX_out,
                                  T* d_grad_params_acc,
                                  DeviceMatrixView<T> spring_dO,
                                  DeviceKfacStats<T>* kfac_stats,
                                  const T* d_walker_weights = nullptr,
                                  const T* env_precomp = nullptr) {
  if (spec.cfg.kind == net::EnvelopeKind::kIsotropic) {
    const auto& cm = spec.channels[ch_idx];
    const std::size_t n_el = cm.n_elec_ch;
    const std::size_t D_out = cm.out_dim;
    const std::size_t na = spec.natoms;
    const std::size_t rows = B_c * n_el;
    const std::size_t tot = rows * D_out;
    if (tot == 0)
      return;

    DeviceArenaScope scope(arena);
    const T* env_ptr = env_precomp;
    if (env_ptr == nullptr) {
      DeviceMatrixView<T> env_mat = make_device_arena_matrix<T>(arena, rows, D_out);
      eval_fir_envelope_primal<T>(ctx, arena, B_c, ne_tot, row_off, spec, ch_idx, env_cutoff, P, d_ae_all, d_r_ae_all,
                                  env_mat);
      env_ptr = env_mat.data();
    }
    DeviceMatrixView<T> dEnv = make_device_arena_matrix<T>(arena, rows, D_out);
    cuda_mul_vjp<T>(ctx, X_pre_env.data(), env_ptr, dY.data(), dX_out.empty() ? nullptr : dX_out.data(), dEnv.data(),
                    tot, false);

    const std::size_t sz = na * D_out;
    if (sz == 0)
      return;
    const T cut = (env_cutoff > 0.0) ? static_cast<T>(env_cutoff) : T(0);
    const std::size_t n_m_tiles = (D_out + 31) / 32;
    const std::size_t n_a4_tiles = (na + 3) / 4;

    if (!spring_dO.empty()) {
      if (n_m_tiles <= 65535 && n_a4_tiles <= 65535) {
        const std::size_t n_b_blks = std::min<std::size_t>(65535, std::max<std::size_t>(1, (B_c + 7) / 8));
        const dim3 grid_o(static_cast<unsigned int>(n_a4_tiles), static_cast<unsigned int>(n_m_tiles),
                          static_cast<unsigned int>(n_b_blks));
        if (env_cutoff > 0.0) {
          env_detail::fir_iso_env_vjp_spring_O_4atom_kernel<T, true><<<grid_o, dim3(32, 8), 0, ctx.stream()>>>(
              B_c, ne_tot, row_off, n_el, na, D_out, cm.off_pi, cm.off_sigma, cut, P + cm.off_pi, P + cm.off_sigma,
              d_r_ae_all, dEnv.data(), spring_dO);
          FERMINET_CUDA_LAUNCH_CHECK();
        } else {
          env_detail::fir_iso_env_vjp_spring_O_4atom_kernel<T, false><<<grid_o, dim3(32, 8), 0, ctx.stream()>>>(
              B_c, ne_tot, row_off, n_el, na, D_out, cm.off_pi, cm.off_sigma, T(0), P + cm.off_pi, P + cm.off_sigma,
              d_r_ae_all, dEnv.data(), spring_dO);
          FERMINET_CUDA_LAUNCH_CHECK();
        }
      } else {
        const unsigned int blks = static_cast<unsigned int>((B_c * sz + 255) / 256);
        if (env_cutoff > 0.0) {
          env_detail::fir_iso_env_vjp_spring_O_kernel<T, true>
              <<<blks, 256, 0, ctx.stream()>>>(B_c, ne_tot, row_off, n_el, na, D_out, cm.off_pi, cm.off_sigma, cut,
                                               P + cm.off_pi, P + cm.off_sigma, d_r_ae_all, dEnv.data(), spring_dO);
          FERMINET_CUDA_LAUNCH_CHECK();
        } else {
          env_detail::fir_iso_env_vjp_spring_O_kernel<T, false>
              <<<blks, 256, 0, ctx.stream()>>>(B_c, ne_tot, row_off, n_el, na, D_out, cm.off_pi, cm.off_sigma, T(0),
                                               P + cm.off_pi, P + cm.off_sigma, d_r_ae_all, dEnv.data(), spring_dO);
          FERMINET_CUDA_LAUNCH_CHECK();
        }
      }
    }

    T* grad_pi = (d_grad_params_acc != nullptr) ? (d_grad_params_acc + cm.off_pi) : nullptr;
    T* grad_sig = (d_grad_params_acc != nullptr) ? (d_grad_params_acc + cm.off_sigma) : nullptr;
    T* kfac_pi_d = nullptr;
    T* kfac_pi_s = nullptr;
    T* kfac_sig_d = nullptr;
    T* kfac_sig_s = nullptr;
    if (spring_dO.empty() && kfac_stats != nullptr && B_total > 0) {
      if (cm.blk_pi < kfac_stats->num_blocks() && (*kfac_stats)[cm.blk_pi].has_diagonal()) {
        kfac_pi_d = (*kfac_stats)[cm.blk_pi].d_diag.data();
        kfac_pi_s = (*kfac_stats)[cm.blk_pi].d_diag_sum.data();
      }
      if (cm.blk_sigma < kfac_stats->num_blocks() && (*kfac_stats)[cm.blk_sigma].has_diagonal()) {
        kfac_sig_d = (*kfac_stats)[cm.blk_sigma].d_diag.data();
        kfac_sig_s = (*kfac_stats)[cm.blk_sigma].d_diag_sum.data();
      }
    }
    const bool do_kfac = (kfac_pi_d != nullptr || kfac_sig_d != nullptr);
    if (grad_pi == nullptr && !do_kfac)
      return;
    const double inv_b = (B_total > 0) ? (1.0 / static_cast<double>(B_total)) : 0.0;
    const std::size_t walker_denv_bytes = std::max<std::size_t>(1, n_el * D_out * sizeof(T));
    const std::size_t b_tile =
        std::max<std::size_t>(8, std::min<std::size_t>(B_c, ((24ULL << 20) / walker_denv_bytes) & ~std::size_t(7)));
    if (n_m_tiles <= 65535 && n_a4_tiles <= 65535) {
      const std::size_t xy_blks = n_a4_tiles * n_m_tiles;
      auto launch_4a = [&](auto tag_cut, auto tag_atom, auto tag_kfac, const dim3& g4, std::size_t b0, std::size_t b1) {
        constexpr bool kCut = decltype(tag_cut)::value;
        constexpr bool kAtom = decltype(tag_atom)::value;
        constexpr bool kKfac = decltype(tag_kfac)::value;
        env_detail::fir_iso_env_vjp_fused_grad_kfac_4atom_kernel<T, kCut, kAtom, kKfac>
            <<<g4, dim3(32, 8), 0, ctx.stream()>>>(b0, b1, ne_tot, row_off, n_el, na, D_out, inv_b, kCut ? cut : T(0),
                                                   P + cm.off_pi, P + cm.off_sigma, d_r_ae_all, dEnv.data(),
                                                   d_walker_weights, grad_pi, grad_sig, kfac_pi_d, kfac_pi_s,
                                                   kfac_sig_d, kfac_sig_s);
        FERMINET_CUDA_LAUNCH_CHECK();
      };
      for (std::size_t b0 = 0; b0 < B_c; b0 += b_tile) {
        const std::size_t b1 = std::min(B_c, b0 + b_tile);
        const std::size_t b_len = b1 - b0;
        const std::size_t max_bz = std::max<std::size_t>(1, (b_len + 7) / 8);
        std::size_t n_bz = 1;
        if (xy_blks < 216 && max_bz > 1) {
          n_bz = std::min<std::size_t>(65535, std::min<std::size_t>(max_bz, (216 + xy_blks - 1) / xy_blks));
        }
        const dim3 grid4(static_cast<unsigned int>(n_a4_tiles), static_cast<unsigned int>(n_m_tiles),
                         static_cast<unsigned int>(n_bz));
        const bool has_cut = (env_cutoff > 0.0);
        const bool use_atom = (n_bz > 1);
        if (do_kfac) {
          if (use_atom) {
            if (has_cut)
              launch_4a(std::true_type{}, std::true_type{}, std::true_type{}, grid4, b0, b1);
            else
              launch_4a(std::false_type{}, std::true_type{}, std::true_type{}, grid4, b0, b1);
          } else {
            if (has_cut)
              launch_4a(std::true_type{}, std::false_type{}, std::true_type{}, grid4, b0, b1);
            else
              launch_4a(std::false_type{}, std::false_type{}, std::true_type{}, grid4, b0, b1);
          }
        } else {
          if (use_atom) {
            if (has_cut)
              launch_4a(std::true_type{}, std::true_type{}, std::false_type{}, grid4, b0, b1);
            else
              launch_4a(std::false_type{}, std::true_type{}, std::false_type{}, grid4, b0, b1);
          } else {
            if (has_cut)
              launch_4a(std::true_type{}, std::false_type{}, std::false_type{}, grid4, b0, b1);
            else
              launch_4a(std::false_type{}, std::false_type{}, std::false_type{}, grid4, b0, b1);
          }
        }
      }
    } else {
      const dim3 grid1(static_cast<unsigned int>(na), static_cast<unsigned int>(n_m_tiles));
      for (std::size_t b0 = 0; b0 < B_c; b0 += b_tile) {
        const std::size_t b1 = std::min(B_c, b0 + b_tile);
        if (env_cutoff > 0.0) {
          env_detail::fir_iso_env_vjp_fused_grad_kfac_kernel<T, true><<<grid1, dim3(32, 8), 0, ctx.stream()>>>(
              b0, b1, ne_tot, row_off, n_el, na, D_out, inv_b, cut, P + cm.off_pi, P + cm.off_sigma, d_r_ae_all,
              dEnv.data(), d_walker_weights, grad_pi, grad_sig, kfac_pi_d, kfac_pi_s, kfac_sig_d, kfac_sig_s);
          FERMINET_CUDA_LAUNCH_CHECK();
        } else {
          env_detail::fir_iso_env_vjp_fused_grad_kfac_kernel<T, false><<<grid1, dim3(32, 8), 0, ctx.stream()>>>(
              b0, b1, ne_tot, row_off, n_el, na, D_out, inv_b, T(0), P + cm.off_pi, P + cm.off_sigma, d_r_ae_all,
              dEnv.data(), d_walker_weights, grad_pi, grad_sig, kfac_pi_d, kfac_pi_s, kfac_sig_d, kfac_sig_s);
          FERMINET_CUDA_LAUNCH_CHECK();
        }
      }
    }
    return;
  }

  if (env_cutoff <= 0.0) {
    detail::cuda_eval_envelope_channel_vjp_batch<T>(ctx, B_c, B_total, ne_tot, row_off, spec, ch_idx, P, nullptr,
                                                    d_ae_all, d_r_ae_all, X_pre_env, dY, dX_out, d_grad_params_acc,
                                                    spring_dO, kfac_stats, d_walker_weights);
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

  if (spec.cfg.kind == net::EnvelopeKind::kNull) {
    if (!dX_out.empty() && dX_out.data() != dY.data()) {
      FERMINET_CUDA_CHECK(
          cudaMemcpyAsync(dX_out.data(), dY.data(), tot * sizeof(T), cudaMemcpyDeviceToDevice, ctx.stream()));
    }
    return;
  }

  DeviceArenaScope scope(arena);
  DeviceMatrixView<T> env_mat = make_device_arena_matrix<T>(arena, rows, D_out);
  eval_fir_envelope_primal<T>(ctx, arena, B_c, ne_tot, row_off, spec, ch_idx, env_cutoff, P, d_ae_all, d_r_ae_all,
                              env_mat);

  DeviceMatrixView<T> dEnv = make_device_arena_matrix<T>(arena, rows, D_out);
  cuda_mul_vjp<T>(ctx, X_pre_env.data(), env_mat.data(), dY.data(), dX_out.empty() ? nullptr : dX_out.data(),
                  dEnv.data(), tot, false);

  auto commit_block = [&](const T* d_per_w, std::size_t off, std::size_t sz, std::size_t blk_idx) {
    detail::commit_per_walker_param_block<T>(ctx, B_c, B_total, d_per_w, off, sz, d_walker_weights, d_grad_params_acc,
                                             spring_dO, kfac_stats, blk_idx);
  };
  const T cut = static_cast<T>(env_cutoff);

  switch (spec.cfg.kind) {
    case net::EnvelopeKind::kIsotropic: {
      const std::size_t sz = na * D_out;
      T* dpi_b = arena.alloc<T>(B_c * sz);
      T* dsig_b = arena.alloc<T>(B_c * sz);
      env_detail::env_iso_cutoff_vjp_per_walker_kernel<T>
          <<<static_cast<unsigned int>((B_c * sz + 255) / 256), 256, 0, ctx.stream()>>>(
              B_c, ne_tot, row_off, n_el, na, D_out, cut, P + cm.off_pi, P + cm.off_sigma, d_r_ae_all, dEnv.data(),
              dpi_b, dsig_b);
      FERMINET_CUDA_LAUNCH_CHECK();
      commit_block(dpi_b, cm.off_pi, sz, cm.blk_pi);
      commit_block(dsig_b, cm.off_sigma, sz, cm.blk_sigma);
      return;
    }
    case net::EnvelopeKind::kBottleneck: {
      const std::size_t nenv = spec.cfg.bottleneck_nenv;
      DeviceMatrixView<T> bn_mat = make_device_arena_matrix<T>(arena, rows, nenv);
      env_detail::env_iso_cutoff_primal_kernel<T>
          <<<static_cast<unsigned int>((rows * nenv + 255) / 256), 256, 0, ctx.stream()>>>(
              B_c, ne_tot, row_off, n_el, na, nenv, cut, P + cm.off_pi, P + cm.off_sigma, d_r_ae_all, bn_mat.data());
      FERMINET_CUDA_LAUNCH_CHECK();
      DeviceMatrixView<T> dBn = make_device_arena_matrix<T>(arena, rows, nenv);
      DeviceMatrixView<T> dW = (d_grad_params_acc != nullptr)
                                   ? DeviceMatrixView<T>(d_grad_params_acc + cm.off_w, nenv, D_out)
                                   : DeviceMatrixView<T>{};
      detail::linear_vjp_chunked<T>(ctx, B_c, B_total, n_el, bn_mat,
                                    ConstDeviceMatrixView<T>(P + cm.off_w, nenv, D_out), dEnv, dBn, dW, nullptr, true,
                                    false, kfac_stats, cm.blk_w, false, spring_dO, cm.off_w, 0, d_walker_weights);
      const std::size_t sz = na * nenv;
      T* dpi_b = arena.alloc<T>(B_c * sz);
      T* dsig_b = arena.alloc<T>(B_c * sz);
      env_detail::env_iso_cutoff_vjp_per_walker_kernel<T>
          <<<static_cast<unsigned int>((B_c * sz + 255) / 256), 256, 0, ctx.stream()>>>(
              B_c, ne_tot, row_off, n_el, na, nenv, cut, P + cm.off_pi, P + cm.off_sigma, d_r_ae_all, dBn.data(), dpi_b,
              dsig_b);
      FERMINET_CUDA_LAUNCH_CHECK();
      commit_block(dpi_b, cm.off_pi, sz, cm.blk_pi);
      commit_block(dsig_b, cm.off_sigma, sz, cm.blk_sigma);
      return;
    }
    case net::EnvelopeKind::kDiagonal: {
      const std::size_t sz_pi = na * D_out;
      const std::size_t sz_sig = na * 3 * D_out;
      T* dpi_b = arena.alloc<T>(B_c * sz_pi);
      T* dsig_b = arena.alloc<T>(B_c * sz_sig);
      env_detail::env_diag_cutoff_vjp_per_walker_kernel<T>
          <<<static_cast<unsigned int>((B_c * sz_pi + 255) / 256), 256, 0, ctx.stream()>>>(
              B_c, ne_tot, row_off, n_el, na, D_out, cut, P + cm.off_pi, P + cm.off_sigma, d_ae_all, dEnv.data(), dpi_b,
              dsig_b);
      FERMINET_CUDA_LAUNCH_CHECK();
      commit_block(dpi_b, cm.off_pi, sz_pi, cm.blk_pi);
      commit_block(dsig_b, cm.off_sigma, sz_sig, cm.blk_sigma);
      return;
    }
    case net::EnvelopeKind::kFull: {
      const std::size_t sz_im = na * D_out;
      const std::size_t sz_sig = 3 * 3 * sz_im;
      T* dpi_b = arena.alloc<T>(B_c * sz_im);
      T* dsig_b = arena.alloc<T>(B_c * sz_sig);
      const bool need_qmc_kfac = (kfac_stats != nullptr && cm.blk_sigma < kfac_stats->num_blocks() &&
                                  !(*kfac_stats)[cm.blk_sigma].kron.empty());
      T* dU_atoms = need_qmc_kfac ? arena.alloc<T>(na * rows * 3 * D_out) : nullptr;
      if (dU_atoms != nullptr) {
        FERMINET_CUDA_CHECK(cudaMemsetAsync(dU_atoms, 0, na * rows * 3 * D_out * sizeof(T), ctx.stream()));
      }
      env_detail::env_full_cutoff_vjp_per_walker_kernel<T>
          <<<static_cast<unsigned int>((B_c * sz_im + 255) / 256), 256, 0, ctx.stream()>>>(
              B_c, ne_tot, row_off, n_el, na, D_out, cut, P + cm.off_pi, P + cm.off_sigma, d_ae_all, dEnv.data(), dpi_b,
              dsig_b, dU_atoms);
      FERMINET_CUDA_LAUNCH_CHECK();
      commit_block(dpi_b, cm.off_pi, sz_im, cm.blk_pi);
      commit_block(dsig_b, cm.off_sigma, sz_sig, cm.blk_sigma);
      if (need_qmc_kfac) {
        auto& st_sig = (*kfac_stats)[cm.blk_sigma];
        DeviceMatrixView<T> ae_atom = make_device_arena_matrix<T>(arena, rows, 3);
        const T alpha_a = static_cast<T>(1.0 / static_cast<double>(B_total * n_el));
        const T alpha_g = static_cast<T>(2.0 / static_cast<double>(B_total * n_el));
        for (std::size_t I = 0; I < na && I < st_sig.kron.size(); ++I) {
          env_detail::gather_ae_atom_fir_kernel<T>
              <<<static_cast<unsigned int>((rows + 255) / 256), 256, 0, ctx.stream()>>>(
                  B_c, ne_tot, row_off, n_el, na, I, cut, d_ae_all, ae_atom.data());
          FERMINET_CUDA_LAUNCH_CHECK();
          ConstDeviceMatrixView<T> dU_I(dU_atoms + I * rows * 3 * D_out, rows, 3 * D_out);
          blas::gemm<T>(ctx, ae_atom, ae_atom, st_sig.kron[I].A_view(), alpha_a, T(1), blas::Transpose::kTrans,
                        blas::Transpose::kNoTrans);
          blas::gemm<T>(ctx, dU_I, dU_I, st_sig.kron[I].G_view(), alpha_g, T(1), blas::Transpose::kTrans,
                        blas::Transpose::kNoTrans);
        }
      }
      return;
    }
    default:
      return;
  }
}

}  // namespace ferminet::cuda::fir_nbr
