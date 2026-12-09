#include "ferminet/cuda/net.hpp"

#include "net_fir_nodusformer_attn.cuh"
#include "net_fir_nodusformer_jastrow.cuh"
#include "net_fir_nodusformer_nbr.cuh"
#include "net_fir_nodusformer_slater.cuh"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <stdexcept>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

namespace ferminet::cuda {

namespace {

// Per-instance adaptive runtime fixed-cap state for CUDA-Graph-captured `log_psi` and `val_grad`
// (stored out-of-line so `include/ferminet/cuda/net.hpp` ABI stays untouched).
struct FirRuntimeCaps {
  std::size_t ee_nbr = 0;
  std::size_t ee_upair = 0;
  std::size_t en_nbr = 0;
  std::size_t jas_upair = 0;
  bool can_overflow = false;
  bool tuned = false;
};

std::mutex& runtime_caps_mutex() {
  static std::mutex m;
  return m;
}

std::unordered_map<const void*, FirRuntimeCaps>& runtime_caps_map() {
  static std::unordered_map<const void*, FirRuntimeCaps> map;
  return map;
}

void set_runtime_caps(const void* key, const FirRuntimeCaps& c) {
  std::lock_guard<std::mutex> lk(runtime_caps_mutex());
  runtime_caps_map()[key] = c;
}

void erase_runtime_caps(const void* key) noexcept {
  try {
    std::lock_guard<std::mutex> lk(runtime_caps_mutex());
    runtime_caps_map().erase(key);
  } catch (...) {
  }
}

FirRuntimeCaps get_runtime_caps(const void* key,
                                std::size_t def_ee_nbr,
                                std::size_t def_ee_upair,
                                std::size_t def_en_nbr,
                                std::size_t def_jas_upair,
                                bool def_can_overflow) {
  std::lock_guard<std::mutex> lk(runtime_caps_mutex());
  auto it = runtime_caps_map().find(key);
  if (it != runtime_caps_map().end()) return it->second;
  return FirRuntimeCaps{def_ee_nbr, def_ee_upair, def_en_nbr, def_jas_upair, def_can_overflow, false};
}

// Run `fn` under an EXTERNAL (caller-owned) CUDA Graph capture, where the D2H overflow flag cannot be
// checked and the exact-CSR fallback cannot run: auto-tuned (shrunk) runtime caps are temporarily
// widened back to the configured caps for this call; configured caps that can themselves truncate
// neighbor lists are rejected instead of silently dropping edges.
template <typename Fn>
void run_with_capture_safe_caps(const void* key,
                                std::size_t cfg_ee_nbr,
                                std::size_t cfg_ee_upair,
                                std::size_t cfg_en_nbr,
                                std::size_t cfg_jas_upair,
                                bool cfg_can_overflow,
                                Fn&& fn) {
  const auto rc =
      get_runtime_caps(key, cfg_ee_nbr, cfg_ee_upair, cfg_en_nbr, cfg_jas_upair, cfg_can_overflow);
  if (!rc.can_overflow) {
    fn();
    return;
  }
  if (cfg_can_overflow) {
    throw std::runtime_error(
        "GpuFirNodusFormer: eval under an external CUDA Graph capture with truncating fixed neighbor "
        "caps (max_ee_neighbors < ne - 1 / max_en_neighbors < na) cannot detect overflow; raise the "
        "caps or call outside stream capture");
  }
  set_runtime_caps(key, FirRuntimeCaps{cfg_ee_nbr, cfg_ee_upair, cfg_en_nbr, cfg_jas_upair, false,
                                       rc.tuned});
  try {
    fn();
  } catch (...) {
    set_runtime_caps(key, rc);
    throw;
  }
  set_runtime_caps(key, rc);
}

template <typename T>
FirRuntimeCaps ensure_tuned_runtime_caps(const void* key,
                                         CudaContext& ctx,
                                         std::size_t B,
                                         std::size_t ne,
                                         std::size_t na,
                                         std::size_t cfg_ee_nbr,
                                         std::size_t cfg_ee_upair,
                                         std::size_t cfg_en_nbr,
                                         std::size_t cfg_jas_upair,
                                         bool cfg_can_overflow,
                                         double ee_cutoff,
                                         double en_cutoff,
                                         double jas_cutoff,
                                         bool need_sep_jas,
                                         const T* d_R,
                                         const T* d_atoms) {
  auto cur =
      get_runtime_caps(key, cfg_ee_nbr, cfg_ee_upair, cfg_en_nbr, cfg_jas_upair, cfg_can_overflow);
  if (cur.tuned || B == 0) return cur;
  if (cfg_ee_nbr <= 16 && cfg_en_nbr <= 16 && cfg_ee_upair <= 64 && cfg_jas_upair <= 64) {
    cur.tuned = true;
    set_runtime_caps(key, cur);
    return cur;
  }
  cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
  FERMINET_CUDA_CHECK(cudaStreamIsCapturing(ctx.stream(), &cap_st));
  if (cap_st != cudaStreamCaptureStatusNone) return cur;

  const std::size_t B_probe = std::min<std::size_t>(B, 64);
  const auto pm = fir_nbr::probe_max_graph_caps<T>(ctx, ctx.arena(), B_probe, ne, na, ee_cutoff,
                                                   en_cutoff, jas_cutoff, need_sep_jas, d_R,
                                                   d_atoms);
  const bool has_en = (en_cutoff > 0.0 && na > 0);
  cur.ee_nbr = (ne <= 1) ? 0
                         : std::min<std::size_t>(cfg_ee_nbr,
                                                 std::max<std::size_t>(16, 2 * pm.max_ee_deg + 4));
  cur.ee_upair =
      (ne <= 1) ? 0
                : std::min<std::size_t>(
                      cfg_ee_upair,
                      std::max<std::size_t>(64, (3 * pm.max_ee_upairs) / 2 + ne));
  cur.en_nbr = has_en ? std::min<std::size_t>(cfg_en_nbr,
                                              std::max<std::size_t>(16, (3 * pm.max_en_deg) / 2 + 4))
                      : cfg_en_nbr;
  cur.jas_upair =
      need_sep_jas
          ? ((ne <= 1) ? 0
                       : std::min<std::size_t>(
                             cfg_jas_upair,
                             std::max<std::size_t>(64, (3 * pm.max_jas_upairs) / 2 + ne)))
          : cur.ee_upair;
  const std::size_t max_all_upairs = (ne > 1) ? (ne * (ne - 1)) / 2 : 0;
  cur.can_overflow = cfg_can_overflow ||
                     (ne > 1 && (cur.ee_nbr < ne - 1 || cur.ee_upair < max_all_upairs)) ||
                     (has_en && cur.en_nbr < na) ||
                     (need_sep_jas && ne > 1 && cur.jas_upair < max_all_upairs);
  cur.tuned = true;
  set_runtime_caps(key, cur);
  return cur;
}

bool maybe_expand_runtime_caps(const void* key,
                               std::size_t ne,
                               std::size_t na,
                               bool has_en,
                               bool need_sep_jas,
                               std::size_t cfg_ee_nbr,
                               std::size_t cfg_ee_upair,
                               std::size_t cfg_en_nbr,
                               std::size_t cfg_jas_upair,
                               bool cfg_can_overflow) {
  std::lock_guard<std::mutex> lk(runtime_caps_mutex());
  auto it = runtime_caps_map().find(key);
  if (it == runtime_caps_map().end()) return false;
  auto& c = it->second;
  if (c.ee_nbr >= cfg_ee_nbr && c.ee_upair >= cfg_ee_upair && c.en_nbr >= cfg_en_nbr &&
      c.jas_upair >= cfg_jas_upair) {
    return false;
  }
  c.ee_nbr = std::min<std::size_t>(cfg_ee_nbr, std::max<std::size_t>(c.ee_nbr * 2, 16));
  c.ee_upair = std::min<std::size_t>(cfg_ee_upair, std::max<std::size_t>(c.ee_upair * 2, 64));
  c.en_nbr = std::min<std::size_t>(cfg_en_nbr, std::max<std::size_t>(c.en_nbr * 2, 16));
  c.jas_upair =
      need_sep_jas ? std::min<std::size_t>(cfg_jas_upair, std::max<std::size_t>(c.jas_upair * 2, 64))
                   : c.ee_upair;
  const std::size_t max_all_upairs = (ne > 1) ? (ne * (ne - 1)) / 2 : 0;
  c.can_overflow = cfg_can_overflow ||
                   (ne > 1 && (c.ee_nbr < ne - 1 || c.ee_upair < max_all_upairs)) ||
                   (has_en && c.en_nbr < na) ||
                   (need_sep_jas && ne > 1 && c.jas_upair < max_all_upairs);
  return true;
}

// =============================================================================
// 1e Backbone & Dense-MLP Helper Kernels (Primal, 5-Plane Jet, VJP, ValGrad)
// =============================================================================

template <typename T>
__global__ void rmsnorm_primal_warp_kernel(const T* X,
                                           const T* gamma,
                                           T* Y,
                                           std::size_t rows,
                                           std::size_t C) {
  const std::size_t row =
      (static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  if (row >= rows) return;

  const T* xr = X + row * C;
  T* yr = Y + row * C;
  double ss = 0.0;
  for (std::size_t c = static_cast<std::size_t>(lane); c < C; c += 32) {
    const double v = static_cast<double>(xr[c]);
    ss += v * v;
  }
  const double inv_rms = rsqrt(fir_math::warp_sum<double>(ss) / static_cast<double>(C) +
                               fir_math::kRmsNormEps);
  for (std::size_t c = static_cast<std::size_t>(lane); c < C; c += 32) {
    const double gc = (gamma != nullptr) ? static_cast<double>(gamma[c]) : 1.0;
    yr[c] = static_cast<T>(gc * static_cast<double>(xr[c]) * inv_rms);
  }
}

template <typename T>
__global__ void fused_tanh_res_g0_rmsnorm_primal_warp_kernel(const T* skip_in,
                                                             const T* lin_in,
                                                             const T* bias,
                                                             const T* g0_in,
                                                             const T* g0_scale,
                                                             const T* norm_scale,
                                                             T* tanh_out,
                                                             T* pre_out,
                                                             T* out,
                                                             std::size_t rows,
                                                             std::size_t C) {
  const std::size_t row =
      (static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  if (row >= rows) return;

  const T* sk = skip_in + row * C;
  const T* li = lin_in + row * C;
  const T* g0 = (g0_in != nullptr) ? (g0_in + row * C) : nullptr;
  T* th_dst = (tanh_out != nullptr) ? (tanh_out + row * C) : nullptr;
  T* pr_dst = (pre_out != nullptr) ? (pre_out + row * C) : nullptr;
  T* y_dst = out + row * C;

  double ss = 0.0;
  for (std::size_t c = static_cast<std::size_t>(lane); c < C; c += 32) {
    const double b = (bias != nullptr) ? static_cast<double>(bias[c]) : 0.0;
    const double t = tanh(static_cast<double>(li[c]) + b);
    if (th_dst != nullptr) th_dst[c] = static_cast<T>(t);
    double pre = static_cast<double>(sk[c]) + t;
    if (g0 != nullptr && g0_scale != nullptr) {
      pre += static_cast<double>(g0_scale[c]) * static_cast<double>(g0[c]);
    }
    if (pr_dst != nullptr) pr_dst[c] = static_cast<T>(pre);
    if (norm_scale == nullptr) {
      y_dst[c] = static_cast<T>(pre);
    } else {
      ss += pre * pre;
      if (pr_dst == nullptr) y_dst[c] = static_cast<T>(pre);
    }
  }
  if (norm_scale == nullptr) return;

  const double inv_rms = rsqrt(fir_math::warp_sum<double>(ss) / static_cast<double>(C) +
                               fir_math::kRmsNormEps);
  const T* pre_src = (pr_dst != nullptr) ? pr_dst : y_dst;
  for (std::size_t c = static_cast<std::size_t>(lane); c < C; c += 32) {
    y_dst[c] = static_cast<T>(static_cast<double>(norm_scale[c]) *
                              static_cast<double>(pre_src[c]) * inv_rms);
  }
}

template <typename T>
__global__ void rmsnorm_vjp_dx_and_invrms_kernel(const T* __restrict__ X,
                                                 const T* __restrict__ gamma,
                                                 const T* __restrict__ dY,
                                                 T* __restrict__ dX_out,
                                                 double* __restrict__ inv_rms_out,
                                                 std::size_t rows,
                                                 std::size_t C) {
  const std::size_t row =
      (static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  if (row >= rows) return;

  const T* xr = X + row * C;
  const T* dyr = dY + row * C;
  T* dxr = dX_out + row * C;

  double ss = 0.0;
  for (std::size_t c = static_cast<std::size_t>(lane); c < C; c += 32) {
    const double v = static_cast<double>(xr[c]);
    ss += v * v;
  }
  const double inv_c = 1.0 / static_cast<double>(C);
  const double inv_rms = rsqrt(fir_math::warp_sum<double>(ss) * inv_c + fir_math::kRmsNormEps);
  if (lane == 0 && inv_rms_out != nullptr) inv_rms_out[row] = inv_rms;

  double dot_ug = 0.0;
  for (std::size_t c = static_cast<std::size_t>(lane); c < C; c += 32) {
    const double gc = (gamma != nullptr) ? static_cast<double>(gamma[c]) : 1.0;
    const double u = gc * static_cast<double>(dyr[c]);
    const double xh = inv_rms * static_cast<double>(xr[c]);
    dot_ug += u * xh;
  }
  const double mean_ug = fir_math::warp_sum<double>(dot_ug) * inv_c;

  for (std::size_t c = static_cast<std::size_t>(lane); c < C; c += 32) {
    const double gc = (gamma != nullptr) ? static_cast<double>(gamma[c]) : 1.0;
    const double u = gc * static_cast<double>(dyr[c]);
    const double xh = inv_rms * static_cast<double>(xr[c]);
    dxr[c] = static_cast<T>(inv_rms * (u - xh * mean_ug));
  }
}

template <typename T>
__global__ void rmsnorm_vjp_dgamma_per_walker_kernel(std::size_t B_c,
                                                     std::size_t ne,
                                                     std::size_t C,
                                                     const T* __restrict__ X,
                                                     const T* __restrict__ dY,
                                                     const double* __restrict__ inv_rms,
                                                     T* __restrict__ dgamma_b_out) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= B_c * C) return;
  const std::size_t c = idx % C;
  const std::size_t b = idx / C;
  double acc = 0.0;
  for (std::size_t i = 0; i < ne; ++i) {
    const std::size_t bi = b * ne + i;
    acc += static_cast<double>(dY[bi * C + c]) *
           (inv_rms[bi] * static_cast<double>(X[bi * C + c]));
  }
  dgamma_b_out[idx] = static_cast<T>(acc);
}

template <typename T>
inline void launch_rmsnorm_vjp_commit(CudaContext& ctx,
                                      DeviceArena& arena,
                                      std::size_t B_c,
                                      std::size_t B_total,
                                      std::size_t ne,
                                      std::size_t C,
                                      const T* X,
                                      const T* P,
                                      const net::FirNodusFormerWavefunction::ScaleRef& sref,
                                      const T* dY,
                                      T* dX_out,
                                      bool commit_params,
                                      T* eff_grad_acc,
                                      DeviceMatrixView<T> spring_buf,
                                      DeviceKfacStats<T>* kfac_stats,
                                      const T* linear_walker_weights) {
  const std::size_t rows = B_c * ne;
  if (rows == 0 || C == 0) return;
  DeviceArenaScope scope(arena);
  double* inv_rms = commit_params ? arena.alloc<double>(rows) : nullptr;
  rmsnorm_vjp_dx_and_invrms_kernel<T>
      <<<static_cast<unsigned int>((rows * 32 + 127) / 128), 128, 0, ctx.stream()>>>(
          X, P + sref.off, dY, dX_out, inv_rms, rows, C);
  if (!commit_params) return;
  T* dgamma_b = arena.alloc<T>(B_c * C);
  rmsnorm_vjp_dgamma_per_walker_kernel<T>
      <<<static_cast<unsigned int>((B_c * C + 255) / 256), 256, 0, ctx.stream()>>>(
          B_c, ne, C, X, dY, inv_rms, dgamma_b);
  detail::commit_per_walker_param_block<T>(ctx, B_c, B_total, dgamma_b, sref.off, C,
                                           linear_walker_weights, eff_grad_acc, spring_buf,
                                           kfac_stats, sref.blk_idx);
}

template <typename T>
__global__ void tanh_res_g0_vjp_kernel(std::size_t rows,
                                       std::size_t C,
                                       const T* dg_pre,
                                       const T* tanh_saved,
                                       const T* g0_scale,
                                       T* dz_out,
                                       T* dg_skip_out,
                                       T* dg0_acc) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= rows * C) return;
  const std::size_t c = idx % C;
  const T dg = dg_pre[idx];
  const T th = tanh_saved[idx];
  dz_out[idx] = dg * (T(1) - th * th);
  if (dg_skip_out != nullptr) dg_skip_out[idx] = dg;
  if (g0_scale != nullptr && dg0_acc != nullptr) {
    dg0_acc[idx] = fir_math::fma_t(g0_scale[c], dg, dg0_acc[idx]);
  }
}

template <typename T>
__global__ void g0_scale_per_walker_grad_kernel(std::size_t B_c,
                                                std::size_t ne,
                                                std::size_t C,
                                                const T* __restrict__ dg_pre,
                                                const T* __restrict__ g0,
                                                T* __restrict__ dg0_scale_b_out) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= B_c * C) return;
  const std::size_t c = idx % C;
  const std::size_t b = idx / C;
  double acc = 0.0;
  for (std::size_t i = 0; i < ne; ++i) {
    const std::size_t bi = b * ne + i;
    acc += static_cast<double>(dg_pre[bi * C + c]) * static_cast<double>(g0[bi * C + c]);
  }
  dg0_scale_b_out[idx] = static_cast<T>(acc);
}

template <typename T>
__global__ void tanh_res_g0_5p_jet_kernel(std::size_t B_c,
                                          std::size_t ne,
                                          std::size_t C,
                                          ConstDeviceJetView<T> g_in_5p,
                                          ConstDeviceJetView<T> zn_5p,
                                          const T* __restrict__ bias,
                                          ConstDeviceJetView<T> g0_5p,
                                          const T* __restrict__ g0_scale,
                                          DeviceJetView<T> out_5p) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= B_c * ne * C) return;
  const std::size_t c = idx % C;
  const std::size_t bi = idx / C;
  const std::size_t b = bi / ne;
  const std::size_t i = bi % ne;
  const std::size_t ic = i * C + c;

  const T b_c = (bias != nullptr) ? bias[c] : T(0);
  const T zv = zn_5p.val_ptr(b)[ic] + b_c;
  const T zg0 = zn_5p.grad_ptr(b, 0)[ic];
  const T zg1 = zn_5p.grad_ptr(b, 1)[ic];
  const T zg2 = zn_5p.grad_ptr(b, 2)[ic];
  const T zl = zn_5p.lap_ptr(b)[ic];

  const T th = fir_math::tanh_t(zv);
  const T s2 = T(1) - th * th;
  const T tpp = T(-2) * th * s2;
  const T gn2 = zg0 * zg0 + zg1 * zg1 + zg2 * zg2;

  T ov = g_in_5p.val_ptr(b)[ic] + th;
  T og0 = g_in_5p.grad_ptr(b, 0)[ic] + s2 * zg0;
  T og1 = g_in_5p.grad_ptr(b, 1)[ic] + s2 * zg1;
  T og2 = g_in_5p.grad_ptr(b, 2)[ic] + s2 * zg2;
  T ol = g_in_5p.lap_ptr(b)[ic] + fir_math::fma_t(s2, zl, tpp * gn2);

  if (g0_scale != nullptr && !g0_5p.empty()) {
    const T gs = g0_scale[c];
    ov = fir_math::fma_t(gs, g0_5p.val_ptr(b)[ic], ov);
    og0 = fir_math::fma_t(gs, g0_5p.grad_ptr(b, 0)[ic], og0);
    og1 = fir_math::fma_t(gs, g0_5p.grad_ptr(b, 1)[ic], og1);
    og2 = fir_math::fma_t(gs, g0_5p.grad_ptr(b, 2)[ic], og2);
    ol = fir_math::fma_t(gs, g0_5p.lap_ptr(b)[ic], ol);
  }

  out_5p.val_ptr(b)[ic] = ov;
  out_5p.grad_ptr(b, 0)[ic] = og0;
  out_5p.grad_ptr(b, 1)[ic] = og1;
  out_5p.grad_ptr(b, 2)[ic] = og2;
  out_5p.lap_ptr(b)[ic] = ol;
}

template <typename T>
__global__ void gather_spin_5p_jet_kernel(std::size_t B_c,
                                          std::size_t ne,
                                          std::size_t n_el,
                                          std::size_t row_off,
                                          std::size_t C,
                                          ConstDeviceJetView<T> src_5p,
                                          DeviceJetView<T> dst_5p) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= B_c * n_el * C) return;
  const std::size_t c = idx % C;
  const std::size_t row = idx / C;
  const std::size_t b = row / n_el;
  const std::size_t ig = row_off + (row % n_el);
  const std::size_t sic = ig * C + c;
  dst_5p.val_ptr(row)[c] = src_5p.val_ptr(b)[sic];
  dst_5p.grad_ptr(row, 0)[c] = src_5p.grad_ptr(b, 0)[sic];
  dst_5p.grad_ptr(row, 1)[c] = src_5p.grad_ptr(b, 1)[sic];
  dst_5p.grad_ptr(row, 2)[c] = src_5p.grad_ptr(b, 2)[sic];
  dst_5p.lap_ptr(row)[c] = src_5p.lap_ptr(b)[sic];
}

/// Dense 1e feature (`en_cutoff <= 0`) 1st-order coordinate VJP (`eval_val_grad`).
template <typename T>
__global__ void dense_1e_feat_coord_vjp_kernel(std::size_t B_c,
                                               std::size_t ne,
                                               std::size_t na,
                                               bool rescale_inputs,
                                               bool zora_features,
                                               const T* __restrict__ d_R,
                                               const T* __restrict__ d_atoms,
                                               const T* __restrict__ d_z_scales,
                                               const T* __restrict__ d_metric,
                                               const T* __restrict__ dfeat,
                                               T* __restrict__ grad_r_acc) {
  const std::size_t bi = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (bi >= B_c * ne) return;

  const int d_atom = zora_features ? 8 : 4;
  const std::size_t d_in = na * static_cast<std::size_t>(d_atom) + 1;
  const T* df_i = dfeat + bi * d_in;
  const T* ri = d_R + bi * 3;

  T u_grad[3][3];
  if (!d_metric) {
#pragma unroll
    for (int d = 0; d < 3; ++d) {
#pragma unroll
      for (int a = 0; a < 3; ++a) u_grad[d][a] = (d == a) ? T(1) : T(0);
    }
  } else {
    const T* Li = d_metric + bi * 9;
#pragma unroll
    for (int d = 0; d < 3; ++d) {
#pragma unroll
      for (int a = 0; a < 3; ++a) u_grad[d][a] = Li[a * 3 + d];
    }
  }

  double g0 = 0.0, g1 = 0.0, g2 = 0.0;
  for (std::size_t m = 0; m < na; ++m) {
    const T* am = d_atoms + m * 3;
    const T u_val[3] = {ri[0] - am[0], ri[1] - am[1], ri[2] - am[2]};
    T r_v = T(0), r_g[3]{}, r_l = T(0);
    T f5[5][8];
    const T zs = (zora_features && d_z_scales != nullptr) ? d_z_scales[m] : T(1);
    fir_math::eval_obc_1e_atom_5p<T>(rescale_inputs, zora_features, zs, u_val, u_grad, r_v, r_g,
                                     r_l, f5);
    const T* dfm = df_i + m * static_cast<std::size_t>(d_atom);
    for (int a = 0; a < d_atom; ++a) {
      const double df = static_cast<double>(dfm[a]);
      g0 += df * static_cast<double>(f5[1][a]);
      g1 += df * static_cast<double>(f5[2][a]);
      g2 += df * static_cast<double>(f5[3][a]);
    }
  }
  grad_r_acc[bi * 3 + 0] += static_cast<T>(g0);
  grad_r_acc[bi * 3 + 1] += static_cast<T>(g1);
  grad_r_acc[bi * 3 + 2] += static_cast<T>(g2);
}

template <typename T>
__global__ void add_vec_inplace_kernel(std::size_t n,
                                       const T* __restrict__ src,
                                       T* __restrict__ dst) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < n) dst[idx] += src[idx];
}

template <typename T>
__global__ void copy_vec_with_scale_kernel(std::size_t n,
                                           T scale,
                                           const T* __restrict__ src,
                                           T* __restrict__ dst) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < n) dst[idx] = scale * src[idx];
}

}  // namespace

// =============================================================================
// Constructors, Destructor, Parameter & Spin Management, Graph Invalidation
// =============================================================================

template <typename T>
GpuFirNodusFormer<T>::GpuFirNodusFormer(CudaContext& ctx,
                                        const net::FirNodusFormerWavefunction& cpu_wf)
    // Bind the context's device BEFORE any member `DeviceBuffer` allocation (multi-GPU safety).
    : sys_((ctx.bind_device(), cpu_wf.system())),
      cfg_(cpu_wf.config()),
      lay_(cpu_wf.layout()),
      spins_(cpu_wf.spins()),
      num_params_(cpu_wf.num_params()),
      blocks_(cpu_wf.param_blocks()),
      d_params_(num_params_, false, ctx.stream()),
      d_atoms_(sys_.num_atoms() * 3, false, ctx.stream()),
      d_spins_(sys_.num_electrons(), false, ctx.stream()),
      d_z_scales_(lay_.feat_spec.z_scale.size(), false, ctx.stream()),
      d_overflow_flag_(1, true, ctx.stream()) {
  const std::size_t ne = sys_.num_electrons();
  const std::size_t na = sys_.num_atoms();

  ee_nbr_cap_ = (ne <= 1) ? 0
                : ((cfg_.max_ee_neighbors > 0)
                       ? std::min<std::size_t>(ne - 1, cfg_.max_ee_neighbors)
                       : (ne - 1));
  en_nbr_cap_ = (cfg_.en_cutoff > 0.0)
                    ? ((cfg_.max_en_neighbors > 0) ? std::min<std::size_t>(na, cfg_.max_en_neighbors)
                                                   : na)
                    : na;
  ee_upair_cap_ = (ne <= 1) ? 0
                  : std::min<std::size_t>((ne * (ne - 1)) / 2, (ne * ee_nbr_cap_ + 1) / 2);
  jas_upair_cap_ =
      lay_.share_ee_jastrow_graph
          ? ee_upair_cap_
          : ((ne <= 1)
                 ? 0
                 : std::min<std::size_t>(
                       (ne * (ne - 1)) / 2,
                       (ne * std::min<std::size_t>(
                                 ne - 1, std::max<std::size_t>(ee_nbr_cap_, lay_.m_rep_jas / ne)) +
                        1) /
                           2));
  graph_can_overflow_ =
      (ne > 1 && ee_nbr_cap_ < ne - 1) ||
      (cfg_.en_cutoff > 0.0 && na > 0 && en_nbr_cap_ < na) ||
      (!lay_.share_ee_jastrow_graph && lay_.nj.enabled && ne > 1 &&
       jas_upair_cap_ < (ne * (ne - 1)) / 2);

  FERMINET_CUDA_CHECK(cudaHostAlloc(reinterpret_cast<void**>(&h_overflow_flag_), sizeof(int),
                                    cudaHostAllocDefault));
  *h_overflow_flag_ = 0;

  set_runtime_caps(this, FirRuntimeCaps{ee_nbr_cap_, ee_upair_cap_, en_nbr_cap_, jas_upair_cap_,
                                        graph_can_overflow_, false});

  if (num_params_ > 0) {
    detail::upload_fp64_array<T>(ctx, cpu_wf.params_data(), d_params_.data(), num_params_);
  }
  if (na > 0) {
    detail::upload_fp64_array<T>(ctx, cpu_wf.atoms_tensor().data(), d_atoms_.data(), na * 3);
  }
  if (ne > 0) {
    detail::upload_fp64_array<T>(ctx, spins_.data(), d_spins_.data(), ne);
  }
  if (!lay_.feat_spec.z_scale.empty()) {
    detail::upload_fp64_array<T>(ctx, lay_.feat_spec.z_scale.data(), d_z_scales_.data(),
                                 lay_.feat_spec.z_scale.size());
  }
  // Pre-configure the panel-blocked LU opt-in SMEM outside any CUDA Graph capture so the first
  // captured `log_psi` / `val_grad` never silently falls back to cuBLAS getrf.
  if (ne > 48) {
    (void)fir_slater::large_detail::can_use_panel_blocked_lu<T>(ctx, ne);
  }
  ctx.synchronize();
}

template <typename T>
GpuFirNodusFormer<T>::GpuFirNodusFormer(CudaContext& ctx,
                                        SystemSpec sys,
                                        net::FirNodusFormerConfig cfg,
                                        std::uint64_t init_seed)
    : GpuFirNodusFormer(ctx, net::FirNodusFormerWavefunction(std::move(sys), std::move(cfg), init_seed)) {}

template <typename T>
GpuFirNodusFormer<T>::~GpuFirNodusFormer() {
  erase_runtime_caps(this);
  invalidate_graphs();
  if (h_overflow_flag_ != nullptr) {
    (void)cudaFreeHost(h_overflow_flag_);
    h_overflow_flag_ = nullptr;
  }
}

template <typename T>
void GpuFirNodusFormer<T>::invalidate_graphs() const noexcept {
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
    bk.stream = nullptr;
    bk.bc = 0;
  }
  for (int i = 0; i < kNumDirectSlots; ++i) {
    if (val_grad_direct_slots_[i].exec != nullptr) {
      (void)cudaGraphExecDestroy(val_grad_direct_slots_[i].exec);
      val_grad_direct_slots_[i].exec = nullptr;
    }
    val_grad_direct_slots_[i].r_ptr = nullptr;
    val_grad_direct_slots_[i].s_ptr = nullptr;
    val_grad_direct_slots_[i].l_ptr = nullptr;
    val_grad_direct_slots_[i].g_ptr = nullptr;
  }
  val_grad_graph_stream_ = nullptr;
  val_grad_graph_bc_ = 0;
}

template <typename T>
void GpuFirNodusFormer<T>::upload_params(CudaContext& ctx, const double* h_params) {
  ctx.bind_device();
  if (num_params_ == 0) return;
  detail::upload_fp64_array<T>(ctx, h_params, d_params_.data(), num_params_);
  ctx.synchronize();
}

template <typename T>
void GpuFirNodusFormer<T>::download_params(CudaContext& ctx, double* h_params) const {
  ctx.bind_device();
  if (num_params_ == 0) return;
  detail::download_fp64_array<T>(ctx, d_params_.data(), h_params, num_params_);
  ctx.synchronize();
}

template <typename T>
void GpuFirNodusFormer<T>::set_spins(CudaContext& ctx, std::vector<double> spins) {
  ctx.bind_device();
  if (spins.size() != sys_.num_electrons()) {
    throw std::invalid_argument("GpuFirNodusFormer::set_spins: size mismatch");
  }
  spins_ = std::move(spins);
  if (!spins_.empty()) {
    detail::upload_fp64_array<T>(ctx, spins_.data(), d_spins_.data(), spins_.size());
    ctx.synchronize();
  }
  invalidate_graphs();
}

// =============================================================================
// 1. Primal Evaluation (`eval_log_psi_chunk_impl` Fixed-Cap, `_exact_csr`, Graph Cache)
// =============================================================================

template <typename T>
void GpuFirNodusFormer<T>::eval_log_psi_chunk_impl(CudaContext& ctx,
                                                   DeviceArena& arena,
                                                   std::size_t B_c,
                                                   const T* d_R_c,
                                                   T* d_sign_c,
                                                   T* d_log_abs_c) const {
  if (B_c == 0) return;
  DeviceArenaScope scope(arena);

  const std::size_t ne = sys_.num_electrons();
  const std::size_t na = sys_.num_atoms();
  const std::size_t d_in = lay_.feat_spec.d1_in + 1;
  const std::size_t d_atom = lay_.feat_spec.cfg.zora_features ? 8 : 4;
  const std::size_t d_g = cfg_.embed_dim;
  const std::size_t d_a = lay_.many_body_dim;
  const std::size_t H = cfg_.num_heads;
  const std::size_t d_qk = H * cfg_.qk_dim;
  const std::size_t k_tot = lay_.k_tot;
  const std::size_t K_det = cfg_.determinants;
  const std::size_t s_idx = (this->active_state() < lay_.num_states) ? this->active_state() : 0;
  const std::size_t k_start = s_idx * K_det;
  const double s_scale = (s_idx < cfg_.state_scale.size()) ? cfg_.state_scale[s_idx] : 0.0;
  const std::size_t rank = cfg_.lowrank_rank;
  const std::size_t n_dense = lay_.dense_steps.size();
  const T inv_sqrt_qk = static_cast<T>(1.0 / std::sqrt(static_cast<double>(cfg_.qk_dim)));
  const T* P = d_params_.data();
  const T* z_ptr = d_z_scales_.empty() ? nullptr : d_z_scales_.data();

  const bool need_sep_jas = lay_.nj.enabled && !lay_.share_ee_jastrow_graph;
  const auto rc = get_runtime_caps(this, ee_nbr_cap_, ee_upair_cap_, en_nbr_cap_, jas_upair_cap_,
                                   graph_can_overflow_);
  auto g = fir_nbr::build_fixed_cap_graphs<T>(
      ctx, arena, B_c, ne, na, rc.ee_nbr, rc.ee_upair, rc.en_nbr, rc.jas_upair, cfg_.ee_cutoff,
      cfg_.en_cutoff, lay_.effective_jastrow_cutoff, need_sep_jas, /*need_rev_slot=*/false, d_R_c,
      d_atoms_.data(), const_cast<int*>(d_overflow_flag_.data()));

  // Raw `ae` (only if Diagonal/Full envelope) and `r_ae` for envelopes
  const bool need_ae_vec = (lay_.env_1e_spec.cfg.kind == net::EnvelopeKind::kDiagonal ||
                            lay_.env_1e_spec.cfg.kind == net::EnvelopeKind::kFull ||
                            lay_.env_lr_spec.cfg.kind == net::EnvelopeKind::kDiagonal ||
                            lay_.env_lr_spec.cfg.kind == net::EnvelopeKind::kFull);
  T* d_ae = (na > 0 && need_ae_vec) ? arena.alloc<T>(B_c * ne * na * 3) : nullptr;
  T* d_r_ae = (na > 0) ? arena.alloc<T>(B_c * ne * na) : nullptr;
  if (na > 0) {
    fir_nbr::build_raw_ae_kernel<T>
        <<<static_cast<unsigned int>((B_c * ne * na + 255) / 256), 256, 0, ctx.stream()>>>(
            B_c, ne, na, d_R_c, d_atoms_.data(), d_ae, d_r_ae);
  }

  // Active-edge unordered pair RBFs + cutoff `c_val_u` + single fused `B_u_all` GEMM
  const std::size_t n_attn = 1 + n_dense;
  const std::size_t B_stride = n_attn * H;
  T* pair_f_ee_u = (rc.ee_upair > 0) ? arena.alloc<T>(B_c * rc.ee_upair * fir_math::kPairFeatDim)
                                     : nullptr;
  T* c_val_ee_u = (rc.ee_upair > 0) ? arena.alloc<T>(B_c * rc.ee_upair) : nullptr;
  T* B_u_all = (rc.ee_upair > 0) ? arena.alloc<T>(B_c * rc.ee_upair * B_stride) : nullptr;
  if (rc.ee_upair > 0) {
    fir_nbr::build_active_upair_rbf_fixed_cap_kernel<T>
        <<<static_cast<unsigned int>((B_c * rc.ee_upair * fir_math::kPairFeatDim + 255) / 256), 256,
           0, ctx.stream()>>>(B_c, ne, rc.ee_upair, static_cast<T>(cfg_.ee_cutoff), d_R_c,
                              d_spins_.data(), g.ee_edge_cnt, g.ee_upair_ab, pair_f_ee_u, nullptr,
                              c_val_ee_u);
    DeviceArenaScope pw_scope(arena);
    ScopedHighPrecisionMatmul pw_hp(ctx);
    T* W_cat = fir_attn::build_pair_w_cat<T>(ctx, arena, lay_, H, P);
    blas::gemm<T>(ctx, ConstDeviceMatrixView<T>(pair_f_ee_u, B_c * rc.ee_upair, fir_math::kPairFeatDim),
                  ConstDeviceMatrixView<T>(W_cat, fir_math::kPairFeatDim, B_stride),
                  DeviceMatrixView<T>(B_u_all, B_c * rc.ee_upair, B_stride));
  }

  T* pair_f_jas_u = pair_f_ee_u;
  if (need_sep_jas && rc.jas_upair > 0) {
    pair_f_jas_u = arena.alloc<T>(B_c * rc.jas_upair * fir_math::kPairFeatDim);
    fir_nbr::build_active_upair_rbf_fixed_cap_kernel<T>
        <<<static_cast<unsigned int>((B_c * rc.jas_upair * fir_math::kPairFeatDim + 255) / 256),
           256, 0, ctx.stream()>>>(B_c, ne, rc.jas_upair,
                                   static_cast<T>(lay_.effective_jastrow_cutoff), d_R_c,
                                   d_spins_.data(), g.jas_edge_cnt, g.jas_upair_ab, pair_f_jas_u,
                                   nullptr, nullptr);
  }

  // 1e input embedding `g0` (`en_cutoff > 0` sparse vs dense)
  DeviceMatrixView<T> g0 = make_device_arena_matrix<T>(arena, B_c * ne, d_g);
  {
    DeviceArenaScope emb_scope(arena);
    if (g.has_en_cutoff) {
      T* f_en = (rc.en_nbr > 0) ? arena.alloc<T>(B_c * ne * rc.en_nbr * d_atom) : nullptr;
      if (rc.en_nbr > 0) {
        fir_nbr::eval_en_feat_fixed_cap_kernel<T>
            <<<static_cast<unsigned int>((B_c * ne * rc.en_nbr + 255) / 256), 256, 0,
               ctx.stream()>>>(B_c, ne, rc.en_nbr, lay_.feat_spec.cfg.rescale_inputs,
                               lay_.feat_spec.cfg.zora_features, static_cast<T>(cfg_.en_cutoff),
                               d_R_c, d_atoms_.data(), z_ptr, nullptr, g.en_nbr_cnt, g.en_nbr_idx,
                               f_en, nullptr);
      }
      fir_nbr::sparse_embed_primal_fixed_cap_kernel<T>
          <<<static_cast<unsigned int>((B_c * ne * d_g + 255) / 256), 256, 0, ctx.stream()>>>(
              B_c, ne, rc.en_nbr, d_atom, lay_.feat_spec.d1_in, d_g, d_spins_.data(), g.en_nbr_cnt,
              g.en_nbr_idx, f_en, P + lay_.embed.off_w, g0.data());
    } else {
      DeviceMatrixView<T> feat = make_device_arena_matrix<T>(arena, B_c * ne, d_in);
      fir_nbr::build_dense_1e_feat_primal_kernel<T>
          <<<static_cast<unsigned int>((B_c * ne + 255) / 256), 256, 0, ctx.stream()>>>(
              B_c, ne, na, lay_.feat_spec.cfg.rescale_inputs, lay_.feat_spec.cfg.zora_features,
              d_R_c, d_atoms_.data(), d_spins_.data(), z_ptr, feat.data());
      blas::gemm<T>(ctx, feat, ConstDeviceMatrixView<T>(P + lay_.embed.off_w, d_in, d_g), g0);
    }
  }

  // Fast-Slow Loop Backbone (`t = 0 .. L-1`)
  DeviceMatrixView<T> g_cur = make_device_arena_matrix<T>(arena, B_c * ne, d_g);
  DeviceMatrixView<T> a_cur = make_device_arena_matrix<T>(arena, B_c * ne, d_a);
  const unsigned int rn_blks = static_cast<unsigned int>((B_c * ne * 32 + 127) / 128);
  {
    DeviceArenaScope bb_scope(arena);
    DeviceMatrixView<T> q_mat = make_device_arena_matrix<T>(arena, B_c * ne, d_qk);
    DeviceMatrixView<T> k_mat = make_device_arena_matrix<T>(arena, B_c * ne, d_qk);
    DeviceMatrixView<T> v_mat = make_device_arena_matrix<T>(arena, B_c * ne, d_a);
    DeviceMatrixView<T> tmp_a = make_device_arena_matrix<T>(arena, B_c * ne, d_a);

    std::size_t d_idx = 0;
    for (std::size_t t = 0; t < cfg_.num_layers; ++t) {
      DeviceMatrixView<T> g_in = (t == 0) ? g0 : g_cur;
      const std::size_t n_mlp = lay_.mlp[t].size();
      if (n_mlp == 0 && t == 0) {
        FERMINET_CUDA_CHECK(cudaMemcpyAsync(g_cur.data(), g0.data(), g_cur.size() * sizeof(T),
                                            cudaMemcpyDeviceToDevice, ctx.stream()));
      }
      {
        DeviceArenaScope mlp_scope(arena);
        DeviceMatrixView<T> z = g_in;
        for (std::size_t p = 0; p < n_mlp; ++p) {
          const auto& mr = lay_.mlp[t][p];
          DeviceMatrixView<T> zn = make_device_arena_matrix<T>(arena, B_c * ne, mr.out_dim);
          blas::gemm<T>(ctx, z, ConstDeviceMatrixView<T>(P + mr.off_w, mr.in_dim, mr.out_dim), zn);
          if (p + 1 < n_mlp) {
            fir_jas::tanh_add_bias_kernel<T>
                <<<static_cast<unsigned int>((zn.size() + 255) / 256), 256, 0, ctx.stream()>>>(
                    B_c * ne, mr.out_dim, P + mr.off_b, zn.data());
            z = zn;
          } else {
            const T* gs_ptr = (t > 0) ? (P + lay_.g0_scale[t - 1].off) : nullptr;
            const T* ns_ptr = cfg_.use_layer_norm ? (P + lay_.norm_g[t].off) : nullptr;
            fused_tanh_res_g0_rmsnorm_primal_warp_kernel<T><<<rn_blks, 128, 0, ctx.stream()>>>(
                g_in.data(), zn.data(), P + mr.off_b, g0.data(), gs_ptr, ns_ptr, nullptr, nullptr,
                g_cur.data(), B_c * ne, d_g);
          }
        }
      }

      if (t == 0) {
        const auto& a0 = lay_.attn_l0;
        blas::gemm<T>(ctx, g_cur, ConstDeviceMatrixView<T>(P + a0.q_w.off_w, d_g, d_qk), q_mat,
                      inv_sqrt_qk, T(0));
        blas::gemm<T>(ctx, g_cur, ConstDeviceMatrixView<T>(P + a0.k_w.off_w, d_g, d_qk), k_mat);
        blas::gemm<T>(ctx, g_cur, ConstDeviceMatrixView<T>(P + a0.v_w.off_w, d_g, d_a), v_mat);
        fir_attn::launch_fir_attn_primal_fixed_cap<T>(
            ctx, g, H, cfg_.qk_dim, cfg_.heads_dim, B_stride, 0, false, q_mat.data(), k_mat.data(),
            v_mat.data(), B_u_all, c_val_ee_u, a_cur.data());
        if (cfg_.use_layer_norm) {
          rmsnorm_primal_warp_kernel<T><<<rn_blks, 128, 0, ctx.stream()>>>(
              a_cur.data(), P + lay_.norm_a0.off, a_cur.data(), B_c * ne, d_a);
        }
      } else if (d_idx < n_dense && lay_.dense_steps[d_idx] == t) {
        const auto& da = lay_.dense_attn[d_idx];
        blas::gemm<T>(ctx, g_cur, ConstDeviceMatrixView<T>(P + da.q_w.off_w, d_g, d_qk), q_mat,
                      inv_sqrt_qk, T(0));
        blas::gemm<T>(ctx, a_cur, ConstDeviceMatrixView<T>(P + da.q_w_a.off_w, d_a, d_qk), q_mat,
                      inv_sqrt_qk, T(1));
        blas::gemm<T>(ctx, g_cur, ConstDeviceMatrixView<T>(P + da.k_w.off_w, d_g, d_qk), k_mat);
        blas::gemm<T>(ctx, g_cur, ConstDeviceMatrixView<T>(P + da.v_w.off_w, d_g, d_a), v_mat);
        fir_attn::launch_fir_attn_primal_fixed_cap<T>(
            ctx, g, H, cfg_.qk_dim, cfg_.heads_dim, B_stride, (1 + d_idx) * H, true, q_mat.data(),
            k_mat.data(), v_mat.data(), B_u_all, c_val_ee_u, a_cur.data());

        const auto& dm = lay_.dense_mlp[d_idx];
        blas::gemm<T>(ctx, g_cur, ConstDeviceMatrixView<T>(P + dm.w_ga.off_w, d_g, d_a), tmp_a);
        blas::gemm<T>(ctx, a_cur, ConstDeviceMatrixView<T>(P + dm.w_aa.off_w, d_a, d_a), tmp_a,
                      T(1), T(1));
        const T* ns_a = cfg_.use_layer_norm ? (P + lay_.dense_norm_a[d_idx].off) : nullptr;
        fused_tanh_res_g0_rmsnorm_primal_warp_kernel<T><<<rn_blks, 128, 0, ctx.stream()>>>(
            a_cur.data(), tmp_a.data(), P + dm.off_b_a, nullptr, nullptr, ns_a, nullptr, nullptr,
            a_cur.data(), B_c * ne, d_a);
        ++d_idx;
      }
    }
  }

  // Active-state low-rank Slater determinants (`A = A_1e + P @ V`, FP64-promoted LU)
  const std::size_t M_mats = B_c * K_det;
  double* signs_k = arena.alloc<double>(M_mats);
  double* logdets_k = arena.alloc<double>(M_mats);
  {
    ScopedHighPrecisionMatmul hp_guard(ctx);
    DeviceArenaScope orb_scope(arena);
    T* full_A = arena.alloc<T>(M_mats * ne * ne);
    T* plr = arena.alloc<T>(M_mats * ne * rank);
    const std::size_t n_ch = lay_.active_spin_counts.size();
    const bool fast_env_lr = (lay_.env_lr_spec.cfg.kind == net::EnvelopeKind::kIsotropic ||
                              lay_.env_lr_spec.cfg.kind == net::EnvelopeKind::kNull);
    const bool fast_env_1e = (lay_.env_1e_spec.cfg.kind == net::EnvelopeKind::kIsotropic ||
                              lay_.env_1e_spec.cfg.kind == net::EnvelopeKind::kNull);
    const T* v_act = P + lay_.off_lowrank_v + k_start * rank * ne;
    for (std::size_t ch = 0; ch < n_ch; ++ch) {
      const std::size_t ns = lay_.active_spin_counts[ch];
      const std::size_t s0 = lay_.active_spin_offsets[ch];
      const std::size_t m1 = k_tot * ne;
      const std::size_t mr = k_tot * rank;
      const std::size_t m1_act = K_det * ne;
      const std::size_t mr_act = K_det * rank;

      {
        DeviceArenaScope lr_scope(arena);
        DeviceMatrixView<T> a_ch = make_device_arena_matrix<T>(arena, B_c * ns, d_a);
        fir_slater::gather_spin_rows_kernel<T>
            <<<static_cast<unsigned int>((a_ch.size() + 255) / 256), 256, 0, ctx.stream()>>>(
                B_c, ne, ns, s0, d_a, a_cur.data(), a_ch.data());
        const auto& olr_ref = lay_.orbital_lr[ch];
        if (fast_env_lr) {
          DeviceMatrixView<T> olr = make_device_arena_matrix<T>(arena, B_c * ns, mr_act);
          blas::gemm<T>(ctx, a_ch,
                        ConstDeviceMatrixView<T>(P + olr_ref.off_w + k_start * rank, d_a, mr_act, mr),
                        olr);
          fir_nbr::launch_fir_iso_env_plr_primal<T>(ctx, B_c, ne, s0, lay_.env_lr_spec, ch, k_tot,
                                                    k_start, K_det, rank, mr_act,
                                                    cfg_.envelope_cutoff, P, d_r_ae, olr.data(),
                                                    nullptr, plr);
        } else {
          DeviceMatrixView<T> olr = make_device_arena_matrix<T>(arena, B_c * ns, mr);
          blas::gemm<T>(ctx, a_ch, ConstDeviceMatrixView<T>(P + olr_ref.off_w, d_a, mr), olr);
          DeviceMatrixView<T> envr = make_device_arena_matrix<T>(arena, B_c * ns, mr);
          fir_nbr::eval_fir_envelope_primal<T>(ctx, arena, B_c, ne, s0, lay_.env_lr_spec, ch,
                                               cfg_.envelope_cutoff, P, d_ae, d_r_ae, envr);
          fir_slater::scatter_orb_env_slice_kernel<T>
              <<<static_cast<unsigned int>((B_c * ns * mr + 255) / 256), 256, 0, ctx.stream()>>>(
                  B_c, ne, ns, s0, k_tot, k_start, K_det, rank, olr.data(), nullptr, envr.data(),
                  nullptr, plr);
        }
      }
      {
        DeviceArenaScope e1_scope(arena);
        DeviceMatrixView<T> g_ch = make_device_arena_matrix<T>(arena, B_c * ns, d_g);
        fir_slater::gather_spin_rows_kernel<T>
            <<<static_cast<unsigned int>((g_ch.size() + 255) / 256), 256, 0, ctx.stream()>>>(
                B_c, ne, ns, s0, d_g, g_cur.data(), g_ch.data());
        const auto& o1_ref = lay_.orbital_1e[ch];
        if (fast_env_1e) {
          DeviceMatrixView<T> o1 = make_device_arena_matrix<T>(arena, B_c * ns, m1_act);
          blas::gemm<T>(ctx, g_ch,
                        ConstDeviceMatrixView<T>(P + o1_ref.off_w + k_start * ne, d_g, m1_act, m1),
                        o1);
          fir_nbr::launch_fir_iso_env_1e_and_lowrank_A_primal<T>(
              ctx, B_c, ne, s0, lay_.env_1e_spec, ch, k_tot, k_start, K_det, rank, m1_act,
              cfg_.envelope_cutoff, P, o1_ref.has_bias ? (P + o1_ref.off_b) : nullptr, d_r_ae,
              o1.data(), plr, v_act, nullptr, nullptr, full_A);
        } else {
          DeviceMatrixView<T> o1 = make_device_arena_matrix<T>(arena, B_c * ns, m1);
          blas::gemm<T>(ctx, g_ch, ConstDeviceMatrixView<T>(P + o1_ref.off_w, d_g, m1), o1);
          DeviceMatrixView<T> env1 = make_device_arena_matrix<T>(arena, B_c * ns, m1);
          fir_nbr::eval_fir_envelope_primal<T>(ctx, arena, B_c, ne, s0, lay_.env_1e_spec, ch,
                                               cfg_.envelope_cutoff, P, d_ae, d_r_ae, env1);
          fir_slater::scatter_orb_env_slice_kernel<T>
              <<<static_cast<unsigned int>((B_c * ns * m1 + 255) / 256), 256, 0, ctx.stream()>>>(
                  B_c, ne, ns, s0, k_tot, k_start, K_det, ne, o1.data(),
                  o1_ref.has_bias ? (P + o1_ref.off_b) : nullptr, env1.data(), nullptr, full_A);
        }
      }
    }

    if (!fast_env_1e) {
      fir_slater::assemble_lowrank_A_kernel<T>
          <<<static_cast<unsigned int>((M_mats * ne * ne + 255) / 256), 256, 0, ctx.stream()>>>(
              B_c, K_det, ne, rank, plr, v_act, full_A);
    }
    fir_slater::launch_fir_slogdet_and_inv<T>(ctx, arena, M_mats, ne, full_A, signs_k, logdets_k,
                                              nullptr);
  }

  // Three-term post-determinant Jastrows
  const auto jp = detail::GpuJastrowParams::from_spec(lay_.jas_spec);
  T* j_simple = (jp.enabled && ne >= 2) ? arena.alloc<T>(B_c) : nullptr;
  if (j_simple != nullptr) {
    fir_jas::launch_fir_simple_ee_primal_and_vjp<T>(
        ctx, arena, B_c, B_c, jp, P, d_R_c, j_simple, false, nullptr, nullptr, {}, nullptr);
  }
  T* j_neural = lay_.nj.enabled ? arena.alloc<T>(B_c) : nullptr;
  if (j_neural != nullptr) {
    fir_jas::launch_fir_nj_fixed_cap<T>(ctx, arena, g, cfg_, lay_, P, d_R_c, d_spins_.data(),
                                        nullptr, pair_f_jas_u, nullptr, g_cur, j_neural, false, {},
                                        nullptr);
  }
  T* j_reg = lay_.reg.enabled ? arena.alloc<T>(B_c) : nullptr;
  if (j_reg != nullptr) {
    fir_jas::launch_fir_reg_jastrow_primal_or_val_grad<T>(
        ctx, arena, B_c, ne, cfg_, lay_, P, d_spins_.data(), g_cur, a_cur, j_reg, false, {}, {});
  }

  fir_slater::combine_logsumexp_primal_kernel<T>
      <<<static_cast<unsigned int>((B_c + 255) / 256), 256, 0, ctx.stream()>>>(
          B_c, K_det, s_scale, signs_k, logdets_k, j_simple, j_neural, j_reg, d_sign_c,
          d_log_abs_c, nullptr);
}

template <typename T>
void GpuFirNodusFormer<T>::eval_log_psi_chunk_exact_csr(CudaContext& ctx,
                                                        DeviceArena& arena,
                                                        std::size_t B_c,
                                                        const T* d_R_c,
                                                        T* d_sign_c,
                                                        T* d_log_abs_c) const {
  if (B_c == 0) return;
  DeviceArenaScope scope(arena);

  const std::size_t ne = sys_.num_electrons();
  const std::size_t na = sys_.num_atoms();
  const std::size_t d_in = lay_.feat_spec.d1_in + 1;
  const std::size_t d_atom = lay_.feat_spec.cfg.zora_features ? 8 : 4;
  const std::size_t d_g = cfg_.embed_dim;
  const std::size_t d_a = lay_.many_body_dim;
  const std::size_t H = cfg_.num_heads;
  const std::size_t d_qk = H * cfg_.qk_dim;
  const std::size_t k_tot = lay_.k_tot;
  const std::size_t K_det = cfg_.determinants;
  const std::size_t s_idx = (this->active_state() < lay_.num_states) ? this->active_state() : 0;
  const std::size_t k_start = s_idx * K_det;
  const double s_scale = (s_idx < cfg_.state_scale.size()) ? cfg_.state_scale[s_idx] : 0.0;
  const std::size_t rank = cfg_.lowrank_rank;
  const std::size_t n_dense = lay_.dense_steps.size();
  const T inv_sqrt_qk = static_cast<T>(1.0 / std::sqrt(static_cast<double>(cfg_.qk_dim)));
  const T* P = d_params_.data();
  const T* z_ptr = d_z_scales_.empty() ? nullptr : d_z_scales_.data();

  const bool need_sep_jas = lay_.nj.enabled && !lay_.share_ee_jastrow_graph;
  const bool probe_wc = (this->walker_bytes_[this->Forward][0] == 0 && B_c == 1);
  auto g = fir_nbr::build_exact_csr_graphs<T>(
      ctx, arena, B_c, ne, na, ee_nbr_cap_, ee_upair_cap_, en_nbr_cap_, jas_upair_cap_,
      cfg_.ee_cutoff, cfg_.en_cutoff, lay_.effective_jastrow_cutoff, need_sep_jas, d_R_c,
      d_atoms_.data(), probe_wc);

  const bool need_ae_vec = (lay_.env_1e_spec.cfg.kind == net::EnvelopeKind::kDiagonal ||
                            lay_.env_1e_spec.cfg.kind == net::EnvelopeKind::kFull ||
                            lay_.env_lr_spec.cfg.kind == net::EnvelopeKind::kDiagonal ||
                            lay_.env_lr_spec.cfg.kind == net::EnvelopeKind::kFull);
  T* d_ae = (na > 0 && need_ae_vec) ? arena.alloc<T>(B_c * ne * na * 3) : nullptr;
  T* d_r_ae = (na > 0) ? arena.alloc<T>(B_c * ne * na) : nullptr;
  if (na > 0) {
    fir_nbr::build_raw_ae_kernel<T>
        <<<static_cast<unsigned int>((B_c * ne * na + 255) / 256), 256, 0, ctx.stream()>>>(
            B_c, ne, na, d_R_c, d_atoms_.data(), d_ae, d_r_ae);
  }

  const std::size_t B_stride = (1 + n_dense) * H;
  T* pair_f_ee_u =
      (g.E_u_alloc > 0) ? arena.alloc<T>(g.E_u_alloc * fir_math::kPairFeatDim) : nullptr;
  T* c_val_ee_u = (g.E_u_alloc > 0) ? arena.alloc<T>(g.E_u_alloc) : nullptr;
  T* B_u_all = (g.E_u_alloc > 0) ? arena.alloc<T>(g.E_u_alloc * B_stride) : nullptr;
  if (g.E_u_total > 0) {
    fir_nbr::build_active_upair_rbf_csr_kernel<T>
        <<<static_cast<unsigned int>((g.E_u_total * fir_math::kPairFeatDim + 255) / 256), 256, 0,
           ctx.stream()>>>(g.E_u_total, ne, static_cast<T>(cfg_.ee_cutoff), d_R_c, d_spins_.data(),
                           g.ee_upair_w, g.ee_upair_ab, pair_f_ee_u, nullptr, c_val_ee_u);
    DeviceArenaScope pw_scope(arena);
    ScopedHighPrecisionMatmul pw_hp(ctx);
    T* W_cat = fir_attn::build_pair_w_cat<T>(ctx, arena, lay_, H, P);
    blas::gemm<T>(ctx, ConstDeviceMatrixView<T>(pair_f_ee_u, g.E_u_total, fir_math::kPairFeatDim),
                  ConstDeviceMatrixView<T>(W_cat, fir_math::kPairFeatDim, B_stride),
                  DeviceMatrixView<T>(B_u_all, g.E_u_total, B_stride));
  }

  T* pair_f_jas_u = pair_f_ee_u;
  if (need_sep_jas && g.E_jas_u_alloc > 0) {
    pair_f_jas_u = arena.alloc<T>(g.E_jas_u_alloc * fir_math::kPairFeatDim);
    if (g.E_jas_u_total > 0) {
      fir_nbr::build_active_upair_rbf_csr_kernel<T>
          <<<static_cast<unsigned int>((g.E_jas_u_total * fir_math::kPairFeatDim + 255) / 256),
             256, 0, ctx.stream()>>>(g.E_jas_u_total, ne,
                                     static_cast<T>(lay_.effective_jastrow_cutoff), d_R_c,
                                     d_spins_.data(), g.jas_upair_w, g.jas_upair_ab, pair_f_jas_u,
                                     nullptr, nullptr);
    }
  }

  DeviceMatrixView<T> g0 = make_device_arena_matrix<T>(arena, B_c * ne, d_g);
  {
    DeviceArenaScope emb_scope(arena);
    if (g.has_en_cutoff) {
      T* f_en = (g.E_en_alloc > 0) ? arena.alloc<T>(g.E_en_alloc * d_atom) : nullptr;
      if (g.E_en_total > 0) {
        fir_nbr::eval_en_feat_csr_kernel<T>
            <<<static_cast<unsigned int>((g.E_en_total + 255) / 256), 256, 0, ctx.stream()>>>(
                g.E_en_total, lay_.feat_spec.cfg.rescale_inputs, lay_.feat_spec.cfg.zora_features,
                static_cast<T>(cfg_.en_cutoff), d_R_c, d_atoms_.data(), z_ptr, nullptr,
                g.en_edge_bi, g.en_col_idx, f_en, nullptr, nullptr);
      }
      fir_nbr::sparse_embed_primal_csr_kernel<T>
          <<<static_cast<unsigned int>((B_c * ne * d_g + 255) / 256), 256, 0, ctx.stream()>>>(
              B_c, ne, d_atom, lay_.feat_spec.d1_in, d_g, d_spins_.data(), g.en_row_ptr,
              g.en_col_idx, f_en, P + lay_.embed.off_w, g0.data());
    } else {
      DeviceMatrixView<T> feat = make_device_arena_matrix<T>(arena, B_c * ne, d_in);
      fir_nbr::build_dense_1e_feat_primal_kernel<T>
          <<<static_cast<unsigned int>((B_c * ne + 255) / 256), 256, 0, ctx.stream()>>>(
              B_c, ne, na, lay_.feat_spec.cfg.rescale_inputs, lay_.feat_spec.cfg.zora_features,
              d_R_c, d_atoms_.data(), d_spins_.data(), z_ptr, feat.data());
      blas::gemm<T>(ctx, feat, ConstDeviceMatrixView<T>(P + lay_.embed.off_w, d_in, d_g), g0);
    }
  }

  DeviceMatrixView<T> g_cur = make_device_arena_matrix<T>(arena, B_c * ne, d_g);
  DeviceMatrixView<T> a_cur = make_device_arena_matrix<T>(arena, B_c * ne, d_a);
  const unsigned int rn_blks = static_cast<unsigned int>((B_c * ne * 32 + 127) / 128);
  {
    DeviceArenaScope bb_scope(arena);
    DeviceMatrixView<T> q_mat = make_device_arena_matrix<T>(arena, B_c * ne, d_qk);
    DeviceMatrixView<T> k_mat = make_device_arena_matrix<T>(arena, B_c * ne, d_qk);
    DeviceMatrixView<T> v_mat = make_device_arena_matrix<T>(arena, B_c * ne, d_a);
    DeviceMatrixView<T> tmp_a = make_device_arena_matrix<T>(arena, B_c * ne, d_a);

    std::size_t d_idx = 0;
    for (std::size_t t = 0; t < cfg_.num_layers; ++t) {
      DeviceMatrixView<T> g_in = (t == 0) ? g0 : g_cur;
      const std::size_t n_mlp = lay_.mlp[t].size();
      if (n_mlp == 0 && t == 0) {
        FERMINET_CUDA_CHECK(cudaMemcpyAsync(g_cur.data(), g0.data(), g_cur.size() * sizeof(T),
                                            cudaMemcpyDeviceToDevice, ctx.stream()));
      }
      {
        DeviceArenaScope mlp_scope(arena);
        DeviceMatrixView<T> z = g_in;
        for (std::size_t p = 0; p < n_mlp; ++p) {
          const auto& mr = lay_.mlp[t][p];
          DeviceMatrixView<T> zn = make_device_arena_matrix<T>(arena, B_c * ne, mr.out_dim);
          blas::gemm<T>(ctx, z, ConstDeviceMatrixView<T>(P + mr.off_w, mr.in_dim, mr.out_dim), zn);
          if (p + 1 < n_mlp) {
            fir_jas::tanh_add_bias_kernel<T>
                <<<static_cast<unsigned int>((zn.size() + 255) / 256), 256, 0, ctx.stream()>>>(
                    B_c * ne, mr.out_dim, P + mr.off_b, zn.data());
            z = zn;
          } else {
            const T* gs_ptr = (t > 0) ? (P + lay_.g0_scale[t - 1].off) : nullptr;
            const T* ns_ptr = cfg_.use_layer_norm ? (P + lay_.norm_g[t].off) : nullptr;
            fused_tanh_res_g0_rmsnorm_primal_warp_kernel<T><<<rn_blks, 128, 0, ctx.stream()>>>(
                g_in.data(), zn.data(), P + mr.off_b, g0.data(), gs_ptr, ns_ptr, nullptr, nullptr,
                g_cur.data(), B_c * ne, d_g);
          }
        }
      }

      if (t == 0) {
        const auto& a0 = lay_.attn_l0;
        blas::gemm<T>(ctx, g_cur, ConstDeviceMatrixView<T>(P + a0.q_w.off_w, d_g, d_qk), q_mat,
                      inv_sqrt_qk, T(0));
        blas::gemm<T>(ctx, g_cur, ConstDeviceMatrixView<T>(P + a0.k_w.off_w, d_g, d_qk), k_mat);
        blas::gemm<T>(ctx, g_cur, ConstDeviceMatrixView<T>(P + a0.v_w.off_w, d_g, d_a), v_mat);
        fir_attn::launch_fir_attn_primal_csr<T>(
            ctx, g, H, cfg_.qk_dim, cfg_.heads_dim, B_stride, 0, false, q_mat.data(), k_mat.data(),
            v_mat.data(), B_u_all, c_val_ee_u, a_cur.data());
        if (cfg_.use_layer_norm) {
          rmsnorm_primal_warp_kernel<T><<<rn_blks, 128, 0, ctx.stream()>>>(
              a_cur.data(), P + lay_.norm_a0.off, a_cur.data(), B_c * ne, d_a);
        }
      } else if (d_idx < n_dense && lay_.dense_steps[d_idx] == t) {
        const auto& da = lay_.dense_attn[d_idx];
        blas::gemm<T>(ctx, g_cur, ConstDeviceMatrixView<T>(P + da.q_w.off_w, d_g, d_qk), q_mat,
                      inv_sqrt_qk, T(0));
        blas::gemm<T>(ctx, a_cur, ConstDeviceMatrixView<T>(P + da.q_w_a.off_w, d_a, d_qk), q_mat,
                      inv_sqrt_qk, T(1));
        blas::gemm<T>(ctx, g_cur, ConstDeviceMatrixView<T>(P + da.k_w.off_w, d_g, d_qk), k_mat);
        blas::gemm<T>(ctx, g_cur, ConstDeviceMatrixView<T>(P + da.v_w.off_w, d_g, d_a), v_mat);
        fir_attn::launch_fir_attn_primal_csr<T>(
            ctx, g, H, cfg_.qk_dim, cfg_.heads_dim, B_stride, (1 + d_idx) * H, true, q_mat.data(),
            k_mat.data(), v_mat.data(), B_u_all, c_val_ee_u, a_cur.data());

        const auto& dm = lay_.dense_mlp[d_idx];
        blas::gemm<T>(ctx, g_cur, ConstDeviceMatrixView<T>(P + dm.w_ga.off_w, d_g, d_a), tmp_a);
        blas::gemm<T>(ctx, a_cur, ConstDeviceMatrixView<T>(P + dm.w_aa.off_w, d_a, d_a), tmp_a,
                      T(1), T(1));
        const T* ns_a = cfg_.use_layer_norm ? (P + lay_.dense_norm_a[d_idx].off) : nullptr;
        fused_tanh_res_g0_rmsnorm_primal_warp_kernel<T><<<rn_blks, 128, 0, ctx.stream()>>>(
            a_cur.data(), tmp_a.data(), P + dm.off_b_a, nullptr, nullptr, ns_a, nullptr, nullptr,
            a_cur.data(), B_c * ne, d_a);
        ++d_idx;
      }
    }
  }

  const std::size_t M_mats = B_c * K_det;
  double* signs_k = arena.alloc<double>(M_mats);
  double* logdets_k = arena.alloc<double>(M_mats);
  {
    ScopedHighPrecisionMatmul hp_guard(ctx);
    DeviceArenaScope orb_scope(arena);
    T* full_A = arena.alloc<T>(M_mats * ne * ne);
    T* plr = arena.alloc<T>(M_mats * ne * rank);
    const std::size_t n_ch = lay_.active_spin_counts.size();
    const bool fast_env_lr = (lay_.env_lr_spec.cfg.kind == net::EnvelopeKind::kIsotropic ||
                              lay_.env_lr_spec.cfg.kind == net::EnvelopeKind::kNull);
    const bool fast_env_1e = (lay_.env_1e_spec.cfg.kind == net::EnvelopeKind::kIsotropic ||
                              lay_.env_1e_spec.cfg.kind == net::EnvelopeKind::kNull);
    const T* v_act = P + lay_.off_lowrank_v + k_start * rank * ne;
    for (std::size_t ch = 0; ch < n_ch; ++ch) {
      const std::size_t ns = lay_.active_spin_counts[ch];
      const std::size_t s0 = lay_.active_spin_offsets[ch];
      const std::size_t m1 = k_tot * ne;
      const std::size_t mr = k_tot * rank;
      const std::size_t m1_act = K_det * ne;
      const std::size_t mr_act = K_det * rank;

      {
        DeviceArenaScope lr_scope(arena);
        DeviceMatrixView<T> a_ch = make_device_arena_matrix<T>(arena, B_c * ns, d_a);
        fir_slater::gather_spin_rows_kernel<T>
            <<<static_cast<unsigned int>((a_ch.size() + 255) / 256), 256, 0, ctx.stream()>>>(
                B_c, ne, ns, s0, d_a, a_cur.data(), a_ch.data());
        const auto& olr_ref = lay_.orbital_lr[ch];
        if (fast_env_lr) {
          DeviceMatrixView<T> olr = make_device_arena_matrix<T>(arena, B_c * ns, mr_act);
          blas::gemm<T>(ctx, a_ch,
                        ConstDeviceMatrixView<T>(P + olr_ref.off_w + k_start * rank, d_a, mr_act, mr),
                        olr);
          fir_nbr::launch_fir_iso_env_plr_primal<T>(ctx, B_c, ne, s0, lay_.env_lr_spec, ch, k_tot,
                                                    k_start, K_det, rank, mr_act,
                                                    cfg_.envelope_cutoff, P, d_r_ae, olr.data(),
                                                    nullptr, plr);
        } else {
          DeviceMatrixView<T> olr = make_device_arena_matrix<T>(arena, B_c * ns, mr);
          blas::gemm<T>(ctx, a_ch, ConstDeviceMatrixView<T>(P + olr_ref.off_w, d_a, mr), olr);
          DeviceMatrixView<T> envr = make_device_arena_matrix<T>(arena, B_c * ns, mr);
          fir_nbr::eval_fir_envelope_primal<T>(ctx, arena, B_c, ne, s0, lay_.env_lr_spec, ch,
                                               cfg_.envelope_cutoff, P, d_ae, d_r_ae, envr);
          fir_slater::scatter_orb_env_slice_kernel<T>
              <<<static_cast<unsigned int>((B_c * ns * mr + 255) / 256), 256, 0, ctx.stream()>>>(
                  B_c, ne, ns, s0, k_tot, k_start, K_det, rank, olr.data(), nullptr, envr.data(),
                  nullptr, plr);
        }
      }
      {
        DeviceArenaScope e1_scope(arena);
        DeviceMatrixView<T> g_ch = make_device_arena_matrix<T>(arena, B_c * ns, d_g);
        fir_slater::gather_spin_rows_kernel<T>
            <<<static_cast<unsigned int>((g_ch.size() + 255) / 256), 256, 0, ctx.stream()>>>(
                B_c, ne, ns, s0, d_g, g_cur.data(), g_ch.data());
        const auto& o1_ref = lay_.orbital_1e[ch];
        if (fast_env_1e) {
          DeviceMatrixView<T> o1 = make_device_arena_matrix<T>(arena, B_c * ns, m1_act);
          blas::gemm<T>(ctx, g_ch,
                        ConstDeviceMatrixView<T>(P + o1_ref.off_w + k_start * ne, d_g, m1_act, m1),
                        o1);
          fir_nbr::launch_fir_iso_env_1e_and_lowrank_A_primal<T>(
              ctx, B_c, ne, s0, lay_.env_1e_spec, ch, k_tot, k_start, K_det, rank, m1_act,
              cfg_.envelope_cutoff, P, o1_ref.has_bias ? (P + o1_ref.off_b) : nullptr, d_r_ae,
              o1.data(), plr, v_act, nullptr, nullptr, full_A);
        } else {
          DeviceMatrixView<T> o1 = make_device_arena_matrix<T>(arena, B_c * ns, m1);
          blas::gemm<T>(ctx, g_ch, ConstDeviceMatrixView<T>(P + o1_ref.off_w, d_g, m1), o1);
          DeviceMatrixView<T> env1 = make_device_arena_matrix<T>(arena, B_c * ns, m1);
          fir_nbr::eval_fir_envelope_primal<T>(ctx, arena, B_c, ne, s0, lay_.env_1e_spec, ch,
                                               cfg_.envelope_cutoff, P, d_ae, d_r_ae, env1);
          fir_slater::scatter_orb_env_slice_kernel<T>
              <<<static_cast<unsigned int>((B_c * ns * m1 + 255) / 256), 256, 0, ctx.stream()>>>(
                  B_c, ne, ns, s0, k_tot, k_start, K_det, ne, o1.data(),
                  o1_ref.has_bias ? (P + o1_ref.off_b) : nullptr, env1.data(), nullptr, full_A);
        }
      }
    }

    if (!fast_env_1e) {
      fir_slater::assemble_lowrank_A_kernel<T>
          <<<static_cast<unsigned int>((M_mats * ne * ne + 255) / 256), 256, 0, ctx.stream()>>>(
              B_c, K_det, ne, rank, plr, v_act, full_A);
    }
    fir_slater::launch_fir_slogdet_and_inv<T>(ctx, arena, M_mats, ne, full_A, signs_k, logdets_k,
                                              nullptr);
  }

  const auto jp = detail::GpuJastrowParams::from_spec(lay_.jas_spec);
  T* j_simple = (jp.enabled && ne >= 2) ? arena.alloc<T>(B_c) : nullptr;
  if (j_simple != nullptr) {
    fir_jas::launch_fir_simple_ee_primal_and_vjp<T>(
        ctx, arena, B_c, B_c, jp, P, d_R_c, j_simple, false, nullptr, nullptr, {}, nullptr);
  }
  T* j_neural = lay_.nj.enabled ? arena.alloc<T>(B_c) : nullptr;
  if (j_neural != nullptr) {
    fir_jas::launch_fir_nj_csr<T>(ctx, arena, g, cfg_, lay_, P, d_R_c, d_spins_.data(), nullptr,
                                  pair_f_jas_u, nullptr, g_cur, j_neural, false, {}, nullptr);
  }
  T* j_reg = lay_.reg.enabled ? arena.alloc<T>(B_c) : nullptr;
  if (j_reg != nullptr) {
    fir_jas::launch_fir_reg_jastrow_primal_or_val_grad<T>(
        ctx, arena, B_c, ne, cfg_, lay_, P, d_spins_.data(), g_cur, a_cur, j_reg, false, {}, {});
  }

  fir_slater::combine_logsumexp_primal_kernel<T>
      <<<static_cast<unsigned int>((B_c + 255) / 256), 256, 0, ctx.stream()>>>(
          B_c, K_det, s_scale, signs_k, logdets_k, j_simple, j_neural, j_reg, d_sign_c,
          d_log_abs_c, nullptr);
}

template <typename T>
void GpuFirNodusFormer<T>::eval_log_psi_chunk(CudaContext& ctx,
                                              std::size_t B_c,
                                              const T* d_R_c,
                                              T* d_sign_c,
                                              T* d_log_abs_c) const {
  if (B_c == 0) return;

  cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
  FERMINET_CUDA_CHECK(cudaStreamIsCapturing(ctx.stream(), &cap_status));
  if (cap_status != cudaStreamCaptureStatusNone) {
    run_with_capture_safe_caps(this, ee_nbr_cap_, ee_upair_cap_, en_nbr_cap_, jas_upair_cap_,
                               graph_can_overflow_, [&]() {
                                 eval_log_psi_chunk_impl(ctx, ctx.arena(), B_c, d_R_c, d_sign_c,
                                                         d_log_abs_c);
                               });
    return;
  }

  auto maybe_fallback = [&]() {
    const auto rc = get_runtime_caps(this, ee_nbr_cap_, ee_upair_cap_, en_nbr_cap_, jas_upair_cap_,
                                     graph_can_overflow_);
    if (!rc.can_overflow) return;
    FERMINET_CUDA_CHECK(cudaMemcpyAsync(h_overflow_flag_, d_overflow_flag_.data(), sizeof(int),
                                        cudaMemcpyDeviceToHost, ctx.stream()));
    ctx.synchronize();
    if (*h_overflow_flag_ != 0) {
      ++overflow_fallback_count_;
      eval_log_psi_chunk_exact_csr(ctx, ctx.arena(), B_c, d_R_c, d_sign_c, d_log_abs_c);
      const bool need_sep_jas = lay_.nj.enabled && !lay_.share_ee_jastrow_graph;
      const bool has_en = (cfg_.en_cutoff > 0.0 && sys_.num_atoms() > 0);
      if (maybe_expand_runtime_caps(this, sys_.num_electrons(), sys_.num_atoms(), has_en,
                                    need_sep_jas, ee_nbr_cap_, ee_upair_cap_, en_nbr_cap_,
                                    jas_upair_cap_, graph_can_overflow_)) {
        invalidate_graphs();
        this->walker_bytes_[this->Forward][0] = 0;
        this->walker_bytes_[this->Jet][2] = 0;
        this->walker_bytes_[this->Jet][3] = 0;
        caps_expanded_pending_ = true;
      }
    }
  };

  const std::size_t D = sys_.coord_dim();
  const std::size_t s_idx = (this->active_state() < lay_.num_states) ? this->active_state() : 0;
  const double s_scale = (s_idx < cfg_.state_scale.size()) ? cfg_.state_scale[s_idx] : 0.0;
  const MatmulPrecision prec = ctx.matmul_precision();

  int b_idx = -1;
  for (int b = 0; b < kNumLogPsiBuckets; ++b) {
    const auto& bk = log_psi_buckets_[b];
    if (bk.bc == B_c && bk.stream == ctx.stream() && bk.prec == prec && bk.state == s_idx &&
        bk.scale == s_scale) {
      b_idx = b;
      break;
    }
  }

  if (b_idx < 0) {
    int victim = 0;
    for (int b = 0; b < kNumLogPsiBuckets; ++b) {
      if (log_psi_buckets_[b].bc == 0) {
        victim = b;
        break;
      }
      if (log_psi_buckets_[b].last_use < log_psi_buckets_[victim].last_use) {
        victim = b;
      }
    }
    auto& bk = log_psi_buckets_[victim];
    const auto bytes_per_walker = this->walker_bytes_[this->Forward][0];
    const auto avail = bk.arena.reusable_bytes() + ctx.free_and_total_vram().first / 2;
    const auto graph_budget =
        this->workspace_budget_ ? std::min(this->workspace_budget_, avail) : avail;
    if (bytes_per_walker && B_c > graph_budget / bytes_per_walker) {
      eval_log_psi_chunk_impl(ctx, ctx.arena(), B_c, d_R_c, d_sign_c, d_log_abs_c);
      maybe_fallback();
      return;
    }
    // The victim's graphs / arena may still be in flight on another stream: drain before reuse.
    if (bk.bc != 0 && bk.stream != nullptr && bk.stream != ctx.stream()) {
      FERMINET_CUDA_CHECK(cudaDeviceSynchronize());
    }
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
    bk.stream = ctx.stream();
    bk.prec = prec;
    bk.bc = B_c;
    bk.state = s_idx;
    bk.scale = s_scale;
    bk.last_use = ++log_psi_lru_tick_;
    eval_log_psi_chunk_impl(ctx, bk.arena, B_c, d_R_c, d_sign_c, d_log_abs_c);
    maybe_fallback();
    return;
  }

  auto& bk = log_psi_buckets_[b_idx];
  bk.last_use = ++log_psi_lru_tick_;

  for (int i = 0; i < kNumDirectSlots; ++i) {
    const auto& slot = bk.direct_slots[i];
    if (slot.exec != nullptr && slot.r_ptr == d_R_c && slot.s_ptr == d_sign_c &&
        slot.l_ptr == d_log_abs_c) {
      FERMINET_CUDA_CHECK(cudaGraphLaunch(slot.exec, ctx.stream()));
      maybe_fallback();
      return;
    }
  }

  for (int i = 0; i < kNumDirectSlots; ++i) {
    auto& slot = bk.direct_slots[i];
    if (slot.exec == nullptr) {
      cudaGraph_t graph = nullptr;
      FERMINET_CUDA_CHECK(cudaStreamBeginCapture(ctx.stream(), cudaStreamCaptureModeThreadLocal));
      eval_log_psi_chunk_impl(ctx, bk.arena, B_c, d_R_c, d_sign_c, d_log_abs_c);
      FERMINET_CUDA_CHECK(cudaStreamEndCapture(ctx.stream(), &graph));
      FERMINET_CUDA_CHECK(cudaGraphInstantiate(&slot.exec, graph, nullptr, nullptr, 0));
      FERMINET_CUDA_CHECK(cudaGraphDestroy(graph));
      slot.r_ptr = d_R_c;
      slot.s_ptr = d_sign_c;
      slot.l_ptr = d_log_abs_c;
      FERMINET_CUDA_CHECK(cudaGraphLaunch(slot.exec, ctx.stream()));
      maybe_fallback();
      return;
    }
  }

  if (bk.staging_exec == nullptr) {
    bk.staging_R.resize(B_c * D, false, ctx.stream());
    bk.staging_sign.resize(B_c, false, ctx.stream());
    bk.staging_log.resize(B_c, false, ctx.stream());
    cudaGraph_t graph = nullptr;
    FERMINET_CUDA_CHECK(cudaStreamBeginCapture(ctx.stream(), cudaStreamCaptureModeThreadLocal));
    eval_log_psi_chunk_impl(ctx, bk.arena, B_c, bk.staging_R.data(), bk.staging_sign.data(),
                            bk.staging_log.data());
    FERMINET_CUDA_CHECK(cudaStreamEndCapture(ctx.stream(), &graph));
    FERMINET_CUDA_CHECK(cudaGraphInstantiate(&bk.staging_exec, graph, nullptr, nullptr, 0));
    FERMINET_CUDA_CHECK(cudaGraphDestroy(graph));
  }
  FERMINET_CUDA_CHECK(cudaMemcpyAsync(bk.staging_R.data(), d_R_c, B_c * D * sizeof(T),
                                      cudaMemcpyDeviceToDevice, ctx.stream()));
  FERMINET_CUDA_CHECK(cudaGraphLaunch(bk.staging_exec, ctx.stream()));
  if (d_sign_c != nullptr) {
    FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_sign_c, bk.staging_sign.data(), B_c * sizeof(T),
                                        cudaMemcpyDeviceToDevice, ctx.stream()));
  }
  if (d_log_abs_c != nullptr) {
    FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_log_abs_c, bk.staging_log.data(), B_c * sizeof(T),
                                        cudaMemcpyDeviceToDevice, ctx.stream()));
  }
  maybe_fallback();
}

template <typename T>
void GpuFirNodusFormer<T>::eval_log_psi_batch(CudaContext& ctx,
                                              std::size_t B,
                                              const T* d_R,
                                              T* d_sign,
                                              T* d_log_abs) const {
  ctx.bind_device();
  if (B == 0) return;
  const std::size_t ne = sys_.num_electrons();
  const std::size_t na = sys_.num_atoms();
  const std::size_t D = sys_.coord_dim();
  const bool need_sep_jas = lay_.nj.enabled && !lay_.share_ee_jastrow_graph;
  const auto rc = ensure_tuned_runtime_caps<T>(
      this, ctx, B, ne, na, ee_nbr_cap_, ee_upair_cap_, en_nbr_cap_, jas_upair_cap_,
      graph_can_overflow_, cfg_.ee_cutoff, cfg_.en_cutoff, lay_.effective_jastrow_cutoff,
      need_sep_jas, d_R, d_atoms_.data());

  const std::size_t lp_cap = this->log_psi_chunk_size();
  const std::size_t auto_cap =
      (ne >= 250) ? 256 : ((ne >= 150) ? 512 : ((ne >= 80) ? 1024 : (lp_cap > 0 ? lp_cap : 4096)));
  std::size_t chunk = (lp_cap > 0) ? std::min(lp_cap, auto_cap) : auto_cap;
  const std::size_t lp_bytes = this->walker_bytes_[this->Forward][0];
  const bool calibrating = (lp_bytes == 0);
  cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
  FERMINET_CUDA_CHECK(cudaStreamIsCapturing(ctx.stream(), &capture));
  if (!calibrating && capture == cudaStreamCaptureStatusNone) {
    std::size_t reusable = 0;
    for (const auto& b : log_psi_buckets_) {
      if (b.bc == chunk) reusable = std::max(reusable, b.arena.reusable_bytes());
    }
    const std::size_t graph_avail = ctx.free_and_total_vram().first + reusable;
    const std::size_t graph_budget =
        this->workspace_budget_ ? std::min(this->workspace_budget_, graph_avail / 2)
                                : (graph_avail / 2);
    if (chunk * lp_bytes > graph_budget) {
      chunk = std::max<std::size_t>(1, graph_budget / lp_bytes);
    }
  }
  this->walker_chunks(ctx, B, chunk, this->Forward, 0,
                      [&](std::size_t b0, std::size_t B_c) {
                        T* s_c = (d_sign != nullptr) ? (d_sign + b0) : nullptr;
                        T* l_c = (d_log_abs != nullptr) ? (d_log_abs + b0) : nullptr;
                        if (calibrating || B_c < this->last_chunks_[this->Forward]) {
                          {
                            DeviceArenaScope tail_scope(ctx.arena());
                            eval_log_psi_chunk_impl(ctx, ctx.arena(), B_c, d_R + b0 * D, s_c, l_c);
                          }
                          if (rc.can_overflow && capture == cudaStreamCaptureStatusNone) {
                            FERMINET_CUDA_CHECK(cudaMemcpyAsync(h_overflow_flag_,
                                                                d_overflow_flag_.data(), sizeof(int),
                                                                cudaMemcpyDeviceToHost, ctx.stream()));
                            ctx.synchronize();
                            if (*h_overflow_flag_ != 0) {
                              ++overflow_fallback_count_;
                              eval_log_psi_chunk_exact_csr(ctx, ctx.arena(), B_c, d_R + b0 * D, s_c,
                                                           l_c);
                              const bool has_en = (cfg_.en_cutoff > 0.0 && na > 0);
                              if (maybe_expand_runtime_caps(this, ne, na, has_en, need_sep_jas,
                                                            ee_nbr_cap_, ee_upair_cap_, en_nbr_cap_,
                                                            jas_upair_cap_, graph_can_overflow_)) {
                                invalidate_graphs();
                                this->walker_bytes_[this->Forward][0] = 0;
                                this->walker_bytes_[this->Jet][2] = 0;
                                this->walker_bytes_[this->Jet][3] = 0;
                                caps_expanded_pending_ = true;
                              }
                            }
                          }
                        } else {
                          eval_log_psi_chunk(ctx, B_c, d_R + b0 * D, s_c, l_c);
                        }
                      });

  // `walker_chunks` re-maxes `walker_bytes_` from the arena peak after each chunk, overwriting the
  // in-loop reset; re-zero after it returns so the next call recalibrates for the expanded caps.
  if (caps_expanded_pending_) {
    caps_expanded_pending_ = false;
    this->walker_bytes_[this->Forward][0] = 0;
    this->walker_bytes_[this->Jet][2] = 0;
    this->walker_bytes_[this->Jet][3] = 0;
  }
}

// =============================================================================
// 2. First-Order Value + Coordinate Gradient (`eval_val_grad` Fixed-Cap & CSR)
// =============================================================================

template <typename T>
void GpuFirNodusFormer<T>::eval_val_grad_chunk_impl(CudaContext& ctx,
                                                    DeviceArena& arena,
                                                    std::size_t B_c,
                                                    const T* d_R_c,
                                                    T* d_sign_c,
                                                    T* d_log_abs_c,
                                                    T* d_grad_c,
                                                    const T* d_metric_c) const {
  if (B_c == 0) return;
  if (d_grad_c == nullptr) {
    eval_log_psi_chunk_impl(ctx, arena, B_c, d_R_c, d_sign_c, d_log_abs_c);
    return;
  }

  DeviceArenaScope scope(arena);
  const std::size_t ne = sys_.num_electrons();
  const std::size_t na = sys_.num_atoms();
  const std::size_t D = 3 * ne;
  const std::size_t d_in = lay_.feat_spec.d1_in + 1;
  const std::size_t d_atom = lay_.feat_spec.cfg.zora_features ? 8 : 4;
  const std::size_t d_g = cfg_.embed_dim;
  const std::size_t d_a = lay_.many_body_dim;
  const std::size_t H = cfg_.num_heads;
  const std::size_t d_qk = H * cfg_.qk_dim;
  const std::size_t k_tot = lay_.k_tot;
  const std::size_t K_det = cfg_.determinants;
  const std::size_t s_idx = (this->active_state() < lay_.num_states) ? this->active_state() : 0;
  const std::size_t k_start = s_idx * K_det;
  const double s_scale = (s_idx < cfg_.state_scale.size()) ? cfg_.state_scale[s_idx] : 0.0;
  const std::size_t rank = cfg_.lowrank_rank;
  const std::size_t n_dense = lay_.dense_steps.size();
  const T inv_sqrt_qk = static_cast<T>(1.0 / std::sqrt(static_cast<double>(cfg_.qk_dim)));
  const T* P = d_params_.data();
  const T* z_ptr = d_z_scales_.empty() ? nullptr : d_z_scales_.data();

  FERMINET_CUDA_CHECK(cudaMemsetAsync(d_grad_c, 0, B_c * D * sizeof(T), ctx.stream()));

  const bool need_sep_jas = lay_.nj.enabled && !lay_.share_ee_jastrow_graph;
  const auto rc = get_runtime_caps(this, ee_nbr_cap_, ee_upair_cap_, en_nbr_cap_, jas_upair_cap_,
                                   graph_can_overflow_);
  auto g = fir_nbr::build_fixed_cap_graphs<T>(
      ctx, arena, B_c, ne, na, rc.ee_nbr, rc.ee_upair, rc.en_nbr, rc.jas_upair, cfg_.ee_cutoff,
      cfg_.en_cutoff, lay_.effective_jastrow_cutoff, need_sep_jas, /*need_rev_slot=*/true, d_R_c,
      d_atoms_.data(), const_cast<int*>(d_overflow_flag_.data()));

  // Build local 5-plane `ae_loc_5p` / `rae_loc_5p` AND raw `d_ae` (only if Diagonal/Full) / `d_r_ae`
  const bool need_ae_vec = (lay_.env_1e_spec.cfg.kind == net::EnvelopeKind::kDiagonal ||
                            lay_.env_1e_spec.cfg.kind == net::EnvelopeKind::kFull ||
                            lay_.env_lr_spec.cfg.kind == net::EnvelopeKind::kDiagonal ||
                            lay_.env_lr_spec.cfg.kind == net::EnvelopeKind::kFull);
  DeviceJetView<T> ae_loc_5p =
      (na > 0 && need_ae_vec) ? make_device_arena_jet<T>(arena, B_c * ne, 3, na, 3)
                              : DeviceJetView<T>{};
  DeviceJetView<T> rae_loc_5p =
      (na > 0) ? make_device_arena_jet<T>(arena, B_c * ne, 3, na, 1) : DeviceJetView<T>{};
  T* d_ae = (na > 0 && need_ae_vec) ? arena.alloc<T>(B_c * ne * na * 3) : nullptr;
  T* d_r_ae = (na > 0) ? arena.alloc<T>(B_c * ne * na) : nullptr;
  if (na > 0) {
    fir_nbr::build_ae_rae_loc_5p_kernel<T>
        <<<static_cast<unsigned int>((B_c * ne * na + 255) / 256), 256, 0, ctx.stream()>>>(
            B_c, ne, na, d_R_c, d_atoms_.data(), d_metric_c, ae_loc_5p, rae_loc_5p, d_ae, d_r_ae);
  }

  // Active-edge unordered pair RBFs + `pair_d1_u` + `c_val_u` + `B_u_all`
  const std::size_t B_stride = (1 + n_dense) * H;
  T* pair_f_ee_u = (rc.ee_upair > 0) ? arena.alloc<T>(B_c * rc.ee_upair * fir_math::kPairFeatDim)
                                     : nullptr;
  T* pair_d1_ee_u =
      (rc.ee_upair > 0) ? arena.alloc<T>(B_c * rc.ee_upair * fir_math::kNumRbfPerSpin) : nullptr;
  T* c_val_ee_u = (rc.ee_upair > 0) ? arena.alloc<T>(B_c * rc.ee_upair) : nullptr;
  T* B_u_all = (rc.ee_upair > 0) ? arena.alloc<T>(B_c * rc.ee_upair * B_stride) : nullptr;
  T* pair_w_cat = (rc.ee_upair > 0) ? fir_attn::build_pair_w_cat<T>(ctx, arena, lay_, H, P) : nullptr;
  if (rc.ee_upair > 0) {
    fir_nbr::build_active_upair_rbf_fixed_cap_kernel<T>
        <<<static_cast<unsigned int>((B_c * rc.ee_upair * fir_math::kPairFeatDim + 255) / 256), 256,
           0, ctx.stream()>>>(B_c, ne, rc.ee_upair, static_cast<T>(cfg_.ee_cutoff), d_R_c,
                              d_spins_.data(), g.ee_edge_cnt, g.ee_upair_ab, pair_f_ee_u,
                              pair_d1_ee_u, c_val_ee_u);
    {
      ScopedHighPrecisionMatmul pw_hp(ctx);
      blas::gemm<T>(ctx,
                    ConstDeviceMatrixView<T>(pair_f_ee_u, B_c * rc.ee_upair, fir_math::kPairFeatDim),
                    ConstDeviceMatrixView<T>(pair_w_cat, fir_math::kPairFeatDim, B_stride),
                    DeviceMatrixView<T>(B_u_all, B_c * rc.ee_upair, B_stride));
    }
  }

  T* pair_f_jas_u = pair_f_ee_u;
  T* pair_d1_jas_u = pair_d1_ee_u;
  if (need_sep_jas && rc.jas_upair > 0) {
    pair_f_jas_u = arena.alloc<T>(B_c * rc.jas_upair * fir_math::kPairFeatDim);
    pair_d1_jas_u = arena.alloc<T>(B_c * rc.jas_upair * fir_math::kNumRbfPerSpin);
    fir_nbr::build_active_upair_rbf_fixed_cap_kernel<T>
        <<<static_cast<unsigned int>((B_c * rc.jas_upair * fir_math::kPairFeatDim + 255) / 256),
           256, 0, ctx.stream()>>>(B_c, ne, rc.jas_upair,
                                   static_cast<T>(lay_.effective_jastrow_cutoff), d_R_c,
                                   d_spins_.data(), g.jas_edge_cnt, g.jas_upair_ab, pair_f_jas_u,
                                   pair_d1_jas_u, nullptr);
  }

  // 1e input embedding `g0` + saved `f_en_grad` (if sparse)
  T* f_en_grad = (g.has_en_cutoff && rc.en_nbr > 0)
                     ? arena.alloc<T>(B_c * ne * rc.en_nbr * 3 * d_atom)
                     : nullptr;
  DeviceMatrixView<T> g0 = make_device_arena_matrix<T>(arena, B_c * ne, d_g);
  {
    DeviceArenaScope emb_scope(arena);
    if (g.has_en_cutoff) {
      T* f_en_val = (rc.en_nbr > 0) ? arena.alloc<T>(B_c * ne * rc.en_nbr * d_atom) : nullptr;
      if (rc.en_nbr > 0) {
        fir_nbr::eval_en_feat_fixed_cap_kernel<T>
            <<<static_cast<unsigned int>((B_c * ne * rc.en_nbr + 255) / 256), 256, 0,
               ctx.stream()>>>(B_c, ne, rc.en_nbr, lay_.feat_spec.cfg.rescale_inputs,
                               lay_.feat_spec.cfg.zora_features, static_cast<T>(cfg_.en_cutoff),
                               d_R_c, d_atoms_.data(), z_ptr, d_metric_c, g.en_nbr_cnt, g.en_nbr_idx,
                               f_en_val, f_en_grad);
      }
      fir_nbr::sparse_embed_primal_fixed_cap_kernel<T>
          <<<static_cast<unsigned int>((B_c * ne * d_g + 255) / 256), 256, 0, ctx.stream()>>>(
              B_c, ne, rc.en_nbr, d_atom, lay_.feat_spec.d1_in, d_g, d_spins_.data(), g.en_nbr_cnt,
              g.en_nbr_idx, f_en_val, P + lay_.embed.off_w, g0.data());
    } else {
      DeviceMatrixView<T> feat = make_device_arena_matrix<T>(arena, B_c * ne, d_in);
      fir_nbr::build_dense_1e_feat_primal_kernel<T>
          <<<static_cast<unsigned int>((B_c * ne + 255) / 256), 256, 0, ctx.stream()>>>(
              B_c, ne, na, lay_.feat_spec.cfg.rescale_inputs, lay_.feat_spec.cfg.zora_features,
              d_R_c, d_atoms_.data(), d_spins_.data(), z_ptr, feat.data());
      blas::gemm<T>(ctx, feat, ConstDeviceMatrixView<T>(P + lay_.embed.off_w, d_in, d_g), g0);
    }
  }

  // Forward Backbone saving activations for coordinate VJP
  const std::size_t L = cfg_.num_layers;
  std::vector<std::vector<DeviceMatrixView<T>>> mlp_y(L);
  std::vector<DeviceMatrixView<T>> g_prenorm(L), g_post(L);
  DeviceMatrixView<T> q0 = make_device_arena_matrix<T>(arena, B_c * ne, d_qk);
  DeviceMatrixView<T> k0 = make_device_arena_matrix<T>(arena, B_c * ne, d_qk);
  DeviceMatrixView<T> v0 = make_device_arena_matrix<T>(arena, B_c * ne, d_a);
  T* alpha_self0 = arena.alloc<T>(B_c * ne * H);
  T* alpha_edge0 = (rc.ee_nbr > 0) ? arena.alloc<T>(B_c * ne * rc.ee_nbr * H) : nullptr;
  T* edivz_edge0 = (rc.ee_nbr > 0) ? arena.alloc<T>(B_c * ne * rc.ee_nbr * H) : nullptr;
  DeviceMatrixView<T> a0_prenorm = make_device_arena_matrix<T>(arena, B_c * ne, d_a);

  std::vector<DeviceMatrixView<T>> dq_mat(n_dense), dk_mat(n_dense), dv_mat(n_dense);
  std::vector<T*> d_alpha_self(n_dense, nullptr), d_alpha_edge(n_dense, nullptr),
      d_edivz_edge(n_dense, nullptr);
  std::vector<DeviceMatrixView<T>> dm_tanh(n_dense), da_prenorm(n_dense);

  DeviceMatrixView<T> a_cur = make_device_arena_matrix<T>(arena, B_c * ne, d_a);
  DeviceMatrixView<T> tmp_a = make_device_arena_matrix<T>(arena, B_c * ne, d_a);
  const unsigned int rn_blks = static_cast<unsigned int>((B_c * ne * 32 + 127) / 128);

  std::size_t d_idx = 0;
  for (std::size_t t = 0; t < L; ++t) {
    DeviceMatrixView<T> g_in = (t == 0) ? g0 : g_post[t - 1];
    const std::size_t n_mlp = lay_.mlp[t].size();
    mlp_y[t].resize(n_mlp);
    g_prenorm[t] = make_device_arena_matrix<T>(arena, B_c * ne, d_g);
    g_post[t] = cfg_.use_layer_norm ? make_device_arena_matrix<T>(arena, B_c * ne, d_g) : g_prenorm[t];

    if (n_mlp == 0) {
      FERMINET_CUDA_CHECK(cudaMemcpyAsync(g_post[t].data(), g_in.data(), g_in.size() * sizeof(T),
                                          cudaMemcpyDeviceToDevice, ctx.stream()));
    } else {
      DeviceMatrixView<T> z = g_in;
      for (std::size_t p = 0; p < n_mlp; ++p) {
        const auto& mr = lay_.mlp[t][p];
        mlp_y[t][p] = make_device_arena_matrix<T>(arena, B_c * ne, mr.out_dim);
        blas::gemm<T>(ctx, z, ConstDeviceMatrixView<T>(P + mr.off_w, mr.in_dim, mr.out_dim),
                      mlp_y[t][p]);
        if (p + 1 < n_mlp) {
          fir_jas::tanh_add_bias_kernel<T>
              <<<static_cast<unsigned int>((mlp_y[t][p].size() + 255) / 256), 256, 0,
                 ctx.stream()>>>(B_c * ne, mr.out_dim, P + mr.off_b, mlp_y[t][p].data());
          z = mlp_y[t][p];
        } else {
          const T* gs_ptr = (t > 0) ? (P + lay_.g0_scale[t - 1].off) : nullptr;
          const T* ns_ptr = cfg_.use_layer_norm ? (P + lay_.norm_g[t].off) : nullptr;
          fused_tanh_res_g0_rmsnorm_primal_warp_kernel<T><<<rn_blks, 128, 0, ctx.stream()>>>(
              g_in.data(), mlp_y[t][p].data(), P + mr.off_b, g0.data(), gs_ptr, ns_ptr,
              mlp_y[t][p].data(), g_prenorm[t].data(), g_post[t].data(), B_c * ne, d_g);
        }
      }
    }

    if (t == 0) {
      const auto& a0 = lay_.attn_l0;
      blas::gemm<T>(ctx, g_post[0], ConstDeviceMatrixView<T>(P + a0.q_w.off_w, d_g, d_qk), q0,
                    inv_sqrt_qk, T(0));
      blas::gemm<T>(ctx, g_post[0], ConstDeviceMatrixView<T>(P + a0.k_w.off_w, d_g, d_qk), k0);
      blas::gemm<T>(ctx, g_post[0], ConstDeviceMatrixView<T>(P + a0.v_w.off_w, d_g, d_a), v0);
      fir_attn::launch_fir_attn_primal_fixed_cap<T>(
          ctx, g, H, cfg_.qk_dim, cfg_.heads_dim, B_stride, 0, false, q0.data(), k0.data(),
          v0.data(), B_u_all, c_val_ee_u, a0_prenorm.data(), alpha_self0, alpha_edge0, edivz_edge0);
      if (cfg_.use_layer_norm) {
        rmsnorm_primal_warp_kernel<T><<<rn_blks, 128, 0, ctx.stream()>>>(
            a0_prenorm.data(), P + lay_.norm_a0.off, a_cur.data(), B_c * ne, d_a);
      } else {
        FERMINET_CUDA_CHECK(cudaMemcpyAsync(a_cur.data(), a0_prenorm.data(),
                                            a_cur.size() * sizeof(T), cudaMemcpyDeviceToDevice,
                                            ctx.stream()));
      }
    } else if (d_idx < n_dense && lay_.dense_steps[d_idx] == t) {
      const auto& da = lay_.dense_attn[d_idx];
      dq_mat[d_idx] = make_device_arena_matrix<T>(arena, B_c * ne, d_qk);
      dk_mat[d_idx] = make_device_arena_matrix<T>(arena, B_c * ne, d_qk);
      dv_mat[d_idx] = make_device_arena_matrix<T>(arena, B_c * ne, d_a);
      d_alpha_self[d_idx] = arena.alloc<T>(B_c * ne * H);
      d_alpha_edge[d_idx] = (rc.ee_nbr > 0) ? arena.alloc<T>(B_c * ne * rc.ee_nbr * H) : nullptr;
      d_edivz_edge[d_idx] = (rc.ee_nbr > 0) ? arena.alloc<T>(B_c * ne * rc.ee_nbr * H) : nullptr;
      dm_tanh[d_idx] = make_device_arena_matrix<T>(arena, B_c * ne, d_a);
      da_prenorm[d_idx] = make_device_arena_matrix<T>(arena, B_c * ne, d_a);

      blas::gemm<T>(ctx, g_post[t], ConstDeviceMatrixView<T>(P + da.q_w.off_w, d_g, d_qk),
                    dq_mat[d_idx], inv_sqrt_qk, T(0));
      blas::gemm<T>(ctx, a_cur, ConstDeviceMatrixView<T>(P + da.q_w_a.off_w, d_a, d_qk),
                    dq_mat[d_idx], inv_sqrt_qk, T(1));
      blas::gemm<T>(ctx, g_post[t], ConstDeviceMatrixView<T>(P + da.k_w.off_w, d_g, d_qk),
                    dk_mat[d_idx]);
      blas::gemm<T>(ctx, g_post[t], ConstDeviceMatrixView<T>(P + da.v_w.off_w, d_g, d_a),
                    dv_mat[d_idx]);
      fir_attn::launch_fir_attn_primal_fixed_cap<T>(
          ctx, g, H, cfg_.qk_dim, cfg_.heads_dim, B_stride, (1 + d_idx) * H, true,
          dq_mat[d_idx].data(), dk_mat[d_idx].data(), dv_mat[d_idx].data(), B_u_all, c_val_ee_u,
          a_cur.data(), d_alpha_self[d_idx], d_alpha_edge[d_idx], d_edivz_edge[d_idx]);

      const auto& dm = lay_.dense_mlp[d_idx];
      blas::gemm<T>(ctx, g_post[t], ConstDeviceMatrixView<T>(P + dm.w_ga.off_w, d_g, d_a), tmp_a);
      blas::gemm<T>(ctx, a_cur, ConstDeviceMatrixView<T>(P + dm.w_aa.off_w, d_a, d_a), tmp_a, T(1),
                    T(1));
      const T* ns_a = cfg_.use_layer_norm ? (P + lay_.dense_norm_a[d_idx].off) : nullptr;
      fused_tanh_res_g0_rmsnorm_primal_warp_kernel<T><<<rn_blks, 128, 0, ctx.stream()>>>(
          a_cur.data(), tmp_a.data(), P + dm.off_b_a, nullptr, nullptr, ns_a, dm_tanh[d_idx].data(),
          da_prenorm[d_idx].data(), a_cur.data(), B_c * ne, d_a);
      ++d_idx;
    }
  }
  DeviceMatrixView<T> g_final = g_post[L - 1];

  // Active-state orbitals, envelopes, low-rank Slater LU+inv + Three-Term Jastrow coord VJP
  const std::size_t n_ch = lay_.active_spin_counts.size();
  const std::size_t M_mats = B_c * K_det;
  DeviceMatrixView<T> dg_cur = make_device_arena_matrix<T>(arena, B_c * ne, d_g);
  DeviceMatrixView<T> da_cur = make_device_arena_matrix<T>(arena, B_c * ne, d_a);
  FERMINET_CUDA_CHECK(cudaMemsetAsync(dg_cur.data(), 0, dg_cur.size() * sizeof(T), ctx.stream()));
  FERMINET_CUDA_CHECK(cudaMemsetAsync(da_cur.data(), 0, da_cur.size() * sizeof(T), ctx.stream()));

  {
    ScopedHighPrecisionMatmul hp_guard(ctx);
    DeviceArenaScope sl_scope(arena);
    std::vector<DeviceMatrixView<T>> o1_pre_env(n_ch), olr_lin(n_ch);
    std::vector<DeviceMatrixView<T>> env1_saved(n_ch), envr_saved(n_ch);
    const bool fast_env_lr = (lay_.env_lr_spec.cfg.kind == net::EnvelopeKind::kIsotropic ||
                              lay_.env_lr_spec.cfg.kind == net::EnvelopeKind::kNull);
    const bool fast_env_1e = (lay_.env_1e_spec.cfg.kind == net::EnvelopeKind::kIsotropic ||
                              lay_.env_1e_spec.cfg.kind == net::EnvelopeKind::kNull);
    const T* v_act = P + lay_.off_lowrank_v + k_start * rank * ne;
    T* full_A = arena.alloc<T>(M_mats * ne * ne);
    T* plr = arena.alloc<T>(M_mats * ne * rank);
    for (std::size_t ch = 0; ch < n_ch; ++ch) {
      const std::size_t ns = lay_.active_spin_counts[ch];
      const std::size_t s0 = lay_.active_spin_offsets[ch];
      const std::size_t m1 = k_tot * ne;
      const std::size_t mr = k_tot * rank;
      const std::size_t m1_act = K_det * ne;
      const std::size_t mr_act = K_det * rank;

      const auto& olr_ref = lay_.orbital_lr[ch];
      if (fast_env_lr) {
        olr_lin[ch] = make_device_arena_matrix<T>(arena, B_c * ns, mr_act);
        if (lay_.env_lr_spec.cfg.kind == net::EnvelopeKind::kIsotropic) {
          envr_saved[ch] = make_device_arena_matrix<T>(arena, B_c * ns, mr_act);
        }
        DeviceArenaScope lr_tmp(arena);
        DeviceMatrixView<T> a_ch = make_device_arena_matrix<T>(arena, B_c * ns, d_a);
        fir_slater::gather_spin_rows_kernel<T>
            <<<static_cast<unsigned int>((a_ch.size() + 255) / 256), 256, 0, ctx.stream()>>>(
                B_c, ne, ns, s0, d_a, a_cur.data(), a_ch.data());
        blas::gemm<T>(ctx, a_ch,
                      ConstDeviceMatrixView<T>(P + olr_ref.off_w + k_start * rank, d_a, mr_act, mr),
                      olr_lin[ch]);
        fir_nbr::launch_fir_iso_env_plr_primal<T>(
            ctx, B_c, ne, s0, lay_.env_lr_spec, ch, k_tot, k_start, K_det, rank, mr_act,
            cfg_.envelope_cutoff, P, d_r_ae, olr_lin[ch].data(),
            envr_saved[ch].empty() ? nullptr : envr_saved[ch].data(), plr);
      } else {
        olr_lin[ch] = make_device_arena_matrix<T>(arena, B_c * ns, mr);
        DeviceArenaScope lr_tmp(arena);
        DeviceMatrixView<T> a_ch = make_device_arena_matrix<T>(arena, B_c * ns, d_a);
        fir_slater::gather_spin_rows_kernel<T>
            <<<static_cast<unsigned int>((a_ch.size() + 255) / 256), 256, 0, ctx.stream()>>>(
                B_c, ne, ns, s0, d_a, a_cur.data(), a_ch.data());
        blas::gemm<T>(ctx, a_ch, ConstDeviceMatrixView<T>(P + olr_ref.off_w, d_a, mr), olr_lin[ch]);
        DeviceMatrixView<T> envr = make_device_arena_matrix<T>(arena, B_c * ns, mr);
        fir_nbr::eval_fir_envelope_primal<T>(ctx, arena, B_c, ne, s0, lay_.env_lr_spec, ch,
                                             cfg_.envelope_cutoff, P, d_ae, d_r_ae, envr);
        fir_slater::scatter_orb_env_slice_kernel<T>
            <<<static_cast<unsigned int>((B_c * ns * mr + 255) / 256), 256, 0, ctx.stream()>>>(
                B_c, ne, ns, s0, k_tot, k_start, K_det, rank, olr_lin[ch].data(), nullptr,
                envr.data(), nullptr, plr);
      }

      const auto& o1_ref = lay_.orbital_1e[ch];
      if (fast_env_1e) {
        o1_pre_env[ch] = make_device_arena_matrix<T>(arena, B_c * ns, m1_act);
        if (lay_.env_1e_spec.cfg.kind == net::EnvelopeKind::kIsotropic) {
          env1_saved[ch] = make_device_arena_matrix<T>(arena, B_c * ns, m1_act);
        }
        DeviceArenaScope e1_tmp(arena);
        DeviceMatrixView<T> g_ch = make_device_arena_matrix<T>(arena, B_c * ns, d_g);
        fir_slater::gather_spin_rows_kernel<T>
            <<<static_cast<unsigned int>((g_ch.size() + 255) / 256), 256, 0, ctx.stream()>>>(
                B_c, ne, ns, s0, d_g, g_final.data(), g_ch.data());
        blas::gemm<T>(ctx, g_ch,
                      ConstDeviceMatrixView<T>(P + o1_ref.off_w + k_start * ne, d_g, m1_act, m1),
                      o1_pre_env[ch]);
        fir_nbr::launch_fir_iso_env_1e_and_lowrank_A_primal<T>(
            ctx, B_c, ne, s0, lay_.env_1e_spec, ch, k_tot, k_start, K_det, rank, m1_act,
            cfg_.envelope_cutoff, P, o1_ref.has_bias ? (P + o1_ref.off_b) : nullptr, d_r_ae,
            o1_pre_env[ch].data(), plr, v_act, o1_pre_env[ch].data(),
            env1_saved[ch].empty() ? nullptr : env1_saved[ch].data(), full_A);
      } else {
        o1_pre_env[ch] = make_device_arena_matrix<T>(arena, B_c * ns, m1);
        DeviceArenaScope e1_tmp(arena);
        DeviceMatrixView<T> g_ch = make_device_arena_matrix<T>(arena, B_c * ns, d_g);
        fir_slater::gather_spin_rows_kernel<T>
            <<<static_cast<unsigned int>((g_ch.size() + 255) / 256), 256, 0, ctx.stream()>>>(
                B_c, ne, ns, s0, d_g, g_final.data(), g_ch.data());
        blas::gemm<T>(ctx, g_ch, ConstDeviceMatrixView<T>(P + o1_ref.off_w, d_g, m1),
                      o1_pre_env[ch]);
        DeviceMatrixView<T> env1 = make_device_arena_matrix<T>(arena, B_c * ns, m1);
        fir_nbr::eval_fir_envelope_primal<T>(ctx, arena, B_c, ne, s0, lay_.env_1e_spec, ch,
                                             cfg_.envelope_cutoff, P, d_ae, d_r_ae, env1);
        fir_slater::scatter_orb_env_slice_kernel<T>
            <<<static_cast<unsigned int>((B_c * ns * m1 + 255) / 256), 256, 0, ctx.stream()>>>(
                B_c, ne, ns, s0, k_tot, k_start, K_det, ne, o1_pre_env[ch].data(),
                o1_ref.has_bias ? (P + o1_ref.off_b) : nullptr, env1.data(), o1_pre_env[ch].data(),
                full_A);
      }
    }

    if (!fast_env_1e) {
      fir_slater::assemble_lowrank_A_kernel<T>
          <<<static_cast<unsigned int>((M_mats * ne * ne + 255) / 256), 256, 0, ctx.stream()>>>(
              B_c, K_det, ne, rank, plr, v_act, full_A);
    }

    double* signs_k = arena.alloc<double>(M_mats);
    double* logdets_k = arena.alloc<double>(M_mats);
    double* det_weights = arena.alloc<double>(M_mats);
    T* ainv = arena.alloc<T>(M_mats * ne * ne);
    fir_slater::launch_fir_slogdet_and_inv<T>(ctx, arena, M_mats, ne, full_A, signs_k, logdets_k,
                                              ainv);

    const auto jp = detail::GpuJastrowParams::from_spec(lay_.jas_spec);
    T* j_simple = (jp.enabled && ne >= 2) ? arena.alloc<T>(B_c) : nullptr;
    if (j_simple != nullptr) {
      fir_jas::launch_fir_simple_ee_primal_and_vjp<T>(
          ctx, arena, B_c, B_c, jp, P, d_R_c, j_simple, false, nullptr, nullptr, {}, nullptr);
      detail::cuda_eval_jastrow_jet_accum_batch<T>(ctx, B_c, jp, P, d_R_c, d_metric_c, nullptr,
                                                   d_grad_c, nullptr);
    }
    T* j_neural = lay_.nj.enabled ? arena.alloc<T>(B_c) : nullptr;
    if (j_neural != nullptr) {
      fir_jas::launch_fir_nj_fixed_cap<T>(ctx, arena, g, cfg_, lay_, P, d_R_c, d_spins_.data(),
                                          d_metric_c, pair_f_jas_u, pair_d1_jas_u, g_final,
                                          j_neural, true, dg_cur, d_grad_c);
    }
    T* j_reg = lay_.reg.enabled ? arena.alloc<T>(B_c) : nullptr;
    if (j_reg != nullptr) {
      fir_jas::launch_fir_reg_jastrow_primal_or_val_grad<T>(
          ctx, arena, B_c, ne, cfg_, lay_, P, d_spins_.data(), g_final, a_cur, j_reg, true, dg_cur,
          da_cur);
    }

    fir_slater::combine_logsumexp_primal_kernel<T>
        <<<static_cast<unsigned int>((B_c + 255) / 256), 256, 0, ctx.stream()>>>(
            B_c, K_det, s_scale, signs_k, logdets_k, j_simple, j_neural, j_reg, d_sign_c,
            d_log_abs_c, det_weights);

    T* dA = arena.alloc<T>(M_mats * ne * ne);
    fir_slater::scale_ainv_T_to_dA_kernel<T>
        <<<static_cast<unsigned int>((M_mats * ne * ne + 255) / 256), 256, 0, ctx.stream()>>>(
            B_c, K_det, ne, det_weights, nullptr, ainv, dA);
    T* dP = arena.alloc<T>(M_mats * ne * rank);
    fir_slater::lowrank_dP_kernel<T>
        <<<static_cast<unsigned int>((M_mats * ne * rank + 255) / 256), 256, 0, ctx.stream()>>>(
            B_c, K_det, ne, rank, dA, v_act, dP);

    for (std::size_t ch = 0; ch < n_ch; ++ch) {
      const std::size_t ns = lay_.active_spin_counts[ch];
      const std::size_t s0 = lay_.active_spin_offsets[ch];
      const std::size_t m1 = k_tot * ne;
      const std::size_t mr = k_tot * rank;
      const std::size_t m1_act = K_det * ne;
      const std::size_t mr_act = K_det * rank;

      {
        DeviceArenaScope e1_bwd(arena);
        DeviceMatrixView<T> dg_ch = make_device_arena_matrix<T>(arena, B_c * ns, d_g);
        if (fast_env_1e) {
          DeviceMatrixView<T> dY1 = make_device_arena_matrix<T>(arena, B_c * ns, m1_act);
          DeviceMatrixView<T> dX1 = make_device_arena_matrix<T>(arena, B_c * ns, m1_act);
          fir_slater::gather_dorb_channel_slice_kernel<T>
              <<<static_cast<unsigned int>((B_c * ns * m1_act + 255) / 256), 256, 0,
                 ctx.stream()>>>(B_c, ne, ns, s0, K_det, 0, K_det, ne, dA, dY1.data());
          fir_nbr::launch_fir_iso_env_coord_vjp<T>(
              ctx, arena, B_c, ne, s0, lay_.env_1e_spec, ch, m1_act, k_start * ne, m1,
              cfg_.envelope_cutoff, P, rae_loc_5p, o1_pre_env[ch].data(),
              env1_saved[ch].empty() ? nullptr : env1_saved[ch].data(), dY1.data(), dX1.data(),
              d_grad_c);
          blas::gemm<T>(ctx, dX1,
                        ConstDeviceMatrixView<T>(P + lay_.orbital_1e[ch].off_w + k_start * ne, d_g,
                                                 m1_act, m1),
                        dg_ch, T(1), T(0), blas::Transpose::kNoTrans, blas::Transpose::kTrans);
        } else {
          DeviceMatrixView<T> dY1 = make_device_arena_matrix<T>(arena, B_c * ns, m1);
          DeviceMatrixView<T> dX1 = make_device_arena_matrix<T>(arena, B_c * ns, m1);
          fir_slater::gather_dorb_channel_slice_kernel<T>
              <<<static_cast<unsigned int>((B_c * ns * m1 + 255) / 256), 256, 0, ctx.stream()>>>(
                  B_c, ne, ns, s0, k_tot, k_start, K_det, ne, dA, dY1.data());
          fir_nbr::eval_fir_envelope_coord_vjp<T>(ctx, arena, B_c, ne, s0, lay_.env_1e_spec, ch,
                                                  cfg_.envelope_cutoff, P, ae_loc_5p, rae_loc_5p,
                                                  o1_pre_env[ch].data(), dY1.data(), dX1.data(),
                                                  d_grad_c);
          blas::gemm<T>(ctx, dX1, ConstDeviceMatrixView<T>(P + lay_.orbital_1e[ch].off_w, d_g, m1),
                        dg_ch, T(1), T(0), blas::Transpose::kNoTrans, blas::Transpose::kTrans);
        }
        fir_slater::scatter_add_spin_rows_kernel<T>
            <<<static_cast<unsigned int>((dg_ch.size() + 255) / 256), 256, 0, ctx.stream()>>>(
                B_c, ne, ns, s0, d_g, dg_ch.data(), dg_cur.data());
      }

      {
        DeviceArenaScope lr_bwd(arena);
        DeviceMatrixView<T> da_ch = make_device_arena_matrix<T>(arena, B_c * ns, d_a);
        if (fast_env_lr) {
          DeviceMatrixView<T> dYr = make_device_arena_matrix<T>(arena, B_c * ns, mr_act);
          DeviceMatrixView<T> dXr = make_device_arena_matrix<T>(arena, B_c * ns, mr_act);
          fir_slater::gather_dorb_channel_slice_kernel<T>
              <<<static_cast<unsigned int>((B_c * ns * mr_act + 255) / 256), 256, 0,
                 ctx.stream()>>>(B_c, ne, ns, s0, K_det, 0, K_det, rank, dP, dYr.data());
          fir_nbr::launch_fir_iso_env_coord_vjp<T>(
              ctx, arena, B_c, ne, s0, lay_.env_lr_spec, ch, mr_act, k_start * rank, mr,
              cfg_.envelope_cutoff, P, rae_loc_5p, olr_lin[ch].data(),
              envr_saved[ch].empty() ? nullptr : envr_saved[ch].data(), dYr.data(), dXr.data(),
              d_grad_c);
          blas::gemm<T>(ctx, dXr,
                        ConstDeviceMatrixView<T>(P + lay_.orbital_lr[ch].off_w + k_start * rank,
                                                 d_a, mr_act, mr),
                        da_ch, T(1), T(0), blas::Transpose::kNoTrans, blas::Transpose::kTrans);
        } else {
          DeviceMatrixView<T> dYr = make_device_arena_matrix<T>(arena, B_c * ns, mr);
          DeviceMatrixView<T> dXr = make_device_arena_matrix<T>(arena, B_c * ns, mr);
          fir_slater::gather_dorb_channel_slice_kernel<T>
              <<<static_cast<unsigned int>((B_c * ns * mr + 255) / 256), 256, 0, ctx.stream()>>>(
                  B_c, ne, ns, s0, k_tot, k_start, K_det, rank, dP, dYr.data());
          fir_nbr::eval_fir_envelope_coord_vjp<T>(ctx, arena, B_c, ne, s0, lay_.env_lr_spec, ch,
                                                  cfg_.envelope_cutoff, P, ae_loc_5p, rae_loc_5p,
                                                  olr_lin[ch].data(), dYr.data(), dXr.data(),
                                                  d_grad_c);
          blas::gemm<T>(ctx, dXr, ConstDeviceMatrixView<T>(P + lay_.orbital_lr[ch].off_w, d_a, mr),
                        da_ch, T(1), T(0), blas::Transpose::kNoTrans, blas::Transpose::kTrans);
        }
        fir_slater::scatter_add_spin_rows_kernel<T>
            <<<static_cast<unsigned int>((da_ch.size() + 255) / 256), 256, 0, ctx.stream()>>>(
                B_c, ne, ns, s0, d_a, da_ch.data(), da_cur.data());
      }
    }
  }

  // Reverse-mode Backbone Coordinate VJP
  T* dB_u_all = (rc.ee_upair > 0) ? arena.alloc<T>(B_c * rc.ee_upair * B_stride) : nullptr;
  T* dc_u = (rc.ee_upair > 0) ? arena.alloc<T>(B_c * rc.ee_upair) : nullptr;
  if (rc.ee_upair > 0) {
    FERMINET_CUDA_CHECK(
        cudaMemsetAsync(dB_u_all, 0, B_c * rc.ee_upair * B_stride * sizeof(T), ctx.stream()));
    FERMINET_CUDA_CHECK(cudaMemsetAsync(dc_u, 0, B_c * rc.ee_upair * sizeof(T), ctx.stream()));
  }

  DeviceMatrixView<T> dg0 = make_device_arena_matrix<T>(arena, B_c * ne, d_g);
  FERMINET_CUDA_CHECK(cudaMemsetAsync(dg0.data(), 0, dg0.size() * sizeof(T), ctx.stream()));
  DeviceMatrixView<T> dQ_tmp = make_device_arena_matrix<T>(arena, B_c * ne, d_qk);
  DeviceMatrixView<T> dK_tmp = make_device_arena_matrix<T>(arena, B_c * ne, d_qk);
  DeviceMatrixView<T> dV_tmp = make_device_arena_matrix<T>(arena, B_c * ne, d_a);
  DeviceMatrixView<T> da_tmp = make_device_arena_matrix<T>(arena, B_c * ne, d_a);
  DeviceMatrixView<T> dz_a = make_device_arena_matrix<T>(arena, B_c * ne, d_a);
  DeviceMatrixView<T> dg_pre = make_device_arena_matrix<T>(arena, B_c * ne, d_g);
  DeviceMatrixView<T> dg_in = make_device_arena_matrix<T>(arena, B_c * ne, d_g);

  std::size_t rev_d = n_dense;
  for (std::size_t t = L; t-- > 0;) {
    if (rev_d > 0 && lay_.dense_steps[rev_d - 1] == t) {
      --rev_d;
      const auto& da = lay_.dense_attn[rev_d];
      const auto& dm = lay_.dense_mlp[rev_d];

      DeviceMatrixView<T> da_pre = da_cur;
      if (cfg_.use_layer_norm) {
        rmsnorm_vjp_dx_and_invrms_kernel<T><<<rn_blks, 128, 0, ctx.stream()>>>(
            da_prenorm[rev_d].data(), P + lay_.dense_norm_a[rev_d].off, da_cur.data(),
            da_tmp.data(), nullptr, B_c * ne, d_a);
        da_pre = da_tmp;
      }

      tanh_res_g0_vjp_kernel<T>
          <<<static_cast<unsigned int>((B_c * ne * d_a + 255) / 256), 256, 0, ctx.stream()>>>(
              B_c * ne, d_a, da_pre.data(), dm_tanh[rev_d].data(), nullptr, dz_a.data(),
              da_cur.data(), nullptr);
      blas::gemm<T>(ctx, dz_a, ConstDeviceMatrixView<T>(P + dm.w_ga.off_w, d_g, d_a), dg_cur, T(1),
                    T(1), blas::Transpose::kNoTrans, blas::Transpose::kTrans);
      blas::gemm<T>(ctx, dz_a, ConstDeviceMatrixView<T>(P + dm.w_aa.off_w, d_a, d_a), da_cur, T(1),
                    T(1), blas::Transpose::kNoTrans, blas::Transpose::kTrans);

      fir_attn::launch_fir_attn_vjp_fixed_cap<T>(
          ctx, arena, g, H, cfg_.qk_dim, cfg_.heads_dim, B_stride, (1 + rev_d) * H,
          dq_mat[rev_d].data(), dk_mat[rev_d].data(), dv_mat[rev_d].data(), da_cur.data(),
          d_alpha_self[rev_d], d_alpha_edge[rev_d], d_edivz_edge[rev_d], dQ_tmp.data(),
          dK_tmp.data(), dV_tmp.data(), dB_u_all, dc_u);
      blas::gemm<T>(ctx, dQ_tmp, ConstDeviceMatrixView<T>(P + da.q_w.off_w, d_g, d_qk), dg_cur,
                    T(1), T(1), blas::Transpose::kNoTrans, blas::Transpose::kTrans);
      blas::gemm<T>(ctx, dK_tmp, ConstDeviceMatrixView<T>(P + da.k_w.off_w, d_g, d_qk), dg_cur,
                    T(1), T(1), blas::Transpose::kNoTrans, blas::Transpose::kTrans);
      blas::gemm<T>(ctx, dV_tmp, ConstDeviceMatrixView<T>(P + da.v_w.off_w, d_g, d_a), dg_cur,
                    T(1), T(1), blas::Transpose::kNoTrans, blas::Transpose::kTrans);
      blas::gemm<T>(ctx, dQ_tmp, ConstDeviceMatrixView<T>(P + da.q_w_a.off_w, d_a, d_qk), da_cur,
                    T(1), T(1), blas::Transpose::kNoTrans, blas::Transpose::kTrans);
    } else if (t == 0) {
      DeviceMatrixView<T> da_pre = da_cur;
      if (cfg_.use_layer_norm) {
        rmsnorm_vjp_dx_and_invrms_kernel<T><<<rn_blks, 128, 0, ctx.stream()>>>(
            a0_prenorm.data(), P + lay_.norm_a0.off, da_cur.data(), da_tmp.data(), nullptr,
            B_c * ne, d_a);
        da_pre = da_tmp;
      }
      const auto& a0 = lay_.attn_l0;
      fir_attn::launch_fir_attn_vjp_fixed_cap<T>(
          ctx, arena, g, H, cfg_.qk_dim, cfg_.heads_dim, B_stride, 0, q0.data(), k0.data(),
          v0.data(), da_pre.data(), alpha_self0, alpha_edge0, edivz_edge0, dQ_tmp.data(),
          dK_tmp.data(), dV_tmp.data(), dB_u_all, dc_u);
      blas::gemm<T>(ctx, dQ_tmp, ConstDeviceMatrixView<T>(P + a0.q_w.off_w, d_g, d_qk), dg_cur,
                    T(1), T(1), blas::Transpose::kNoTrans, blas::Transpose::kTrans);
      blas::gemm<T>(ctx, dK_tmp, ConstDeviceMatrixView<T>(P + a0.k_w.off_w, d_g, d_qk), dg_cur,
                    T(1), T(1), blas::Transpose::kNoTrans, blas::Transpose::kTrans);
      blas::gemm<T>(ctx, dV_tmp, ConstDeviceMatrixView<T>(P + a0.v_w.off_w, d_g, d_a), dg_cur,
                    T(1), T(1), blas::Transpose::kNoTrans, blas::Transpose::kTrans);
    }

    const std::size_t n_mlp = lay_.mlp[t].size();
    if (n_mlp == 0) continue;
    DeviceMatrixView<T> dpre = dg_cur;
    if (cfg_.use_layer_norm) {
      rmsnorm_vjp_dx_and_invrms_kernel<T><<<rn_blks, 128, 0, ctx.stream()>>>(
          g_prenorm[t].data(), P + lay_.norm_g[t].off, dg_cur.data(), dg_pre.data(), nullptr,
          B_c * ne, d_g);
      dpre = dg_pre;
    }
    DeviceArenaScope mlp_vjp_scope(arena);
    DeviceMatrixView<T> dz = make_device_arena_matrix<T>(arena, B_c * ne, d_g);
    const T* gs_ptr = (t > 0) ? (P + lay_.g0_scale[t - 1].off) : nullptr;
    tanh_res_g0_vjp_kernel<T>
        <<<static_cast<unsigned int>((B_c * ne * d_g + 255) / 256), 256, 0, ctx.stream()>>>(
            B_c * ne, d_g, dpre.data(), mlp_y[t][n_mlp - 1].data(), gs_ptr, dz.data(), dg_in.data(),
            dg0.data());

    for (std::size_t p = n_mlp; p-- > 0;) {
      const auto& mr = lay_.mlp[t][p];
      if (p == 0) {
        blas::gemm<T>(ctx, dz, ConstDeviceMatrixView<T>(P + mr.off_w, mr.in_dim, mr.out_dim), dg_in,
                      T(1), T(1), blas::Transpose::kNoTrans, blas::Transpose::kTrans);
      } else {
        DeviceMatrixView<T> dx = make_device_arena_matrix<T>(arena, B_c * ne, mr.in_dim);
        blas::gemm<T>(ctx, dz, ConstDeviceMatrixView<T>(P + mr.off_w, mr.in_dim, mr.out_dim), dx,
                      T(1), T(0), blas::Transpose::kNoTrans, blas::Transpose::kTrans);
        cuda_tanh_vjp_from_output<T>(ctx, mlp_y[t][p - 1].data(), dx.data(), dx.data(), dx.size(),
                                     false);
        dz = dx;
      }
    }
    FERMINET_CUDA_CHECK(cudaMemcpyAsync(dg_cur.data(), dg_in.data(), dg_cur.size() * sizeof(T),
                                        cudaMemcpyDeviceToDevice, ctx.stream()));
  }

  add_vec_inplace_kernel<T>
      <<<static_cast<unsigned int>((dg0.size() + 255) / 256), 256, 0, ctx.stream()>>>(
          dg0.size(), dg_cur.data(), dg0.data());

  // 1e input coordinate VJP
  if (na > 0) {
    if (g.has_en_cutoff) {
      if (rc.en_nbr > 0) {
        fir_nbr::sparse_embed_coord_vjp_fixed_cap_kernel<T>
            <<<static_cast<unsigned int>((B_c * ne * 32 + 127) / 128), 128, 0, ctx.stream()>>>(
                B_c, ne, rc.en_nbr, d_atom, d_g, g.en_nbr_cnt, g.en_nbr_idx, f_en_grad,
                P + lay_.embed.off_w, dg0.data(), d_grad_c);
      }
    } else {
      DeviceArenaScope df_scope(arena);
      DeviceMatrixView<T> dfeat = make_device_arena_matrix<T>(arena, B_c * ne, d_in);
      blas::gemm<T>(ctx, dg0, ConstDeviceMatrixView<T>(P + lay_.embed.off_w, d_in, d_g), dfeat,
                    T(1), T(0), blas::Transpose::kNoTrans, blas::Transpose::kTrans);
      dense_1e_feat_coord_vjp_kernel<T>
          <<<static_cast<unsigned int>((B_c * ne + 255) / 256), 256, 0, ctx.stream()>>>(
              B_c, ne, na, lay_.feat_spec.cfg.rescale_inputs, lay_.feat_spec.cfg.zora_features,
              d_R_c, d_atoms_.data(), z_ptr, d_metric_c, dfeat.data(), d_grad_c);
    }
  }

  // Attention Pair RBF + Cutoff coordinate VJP
  if (rc.ee_upair > 0) {
    DeviceArenaScope pv_scope(arena);
    const std::size_t M_up = B_c * rc.ee_upair;
    DeviceMatrixView<T> d_pair_f = make_device_arena_matrix<T>(arena, M_up, fir_math::kPairFeatDim);
    blas::gemm<T>(ctx, ConstDeviceMatrixView<T>(dB_u_all, M_up, B_stride),
                  ConstDeviceMatrixView<T>(pair_w_cat, fir_math::kPairFeatDim, B_stride), d_pair_f,
                  T(1), T(0), blas::Transpose::kNoTrans, blas::Transpose::kTrans);
    T* d_u_sc = arena.alloc<T>(M_up);
    fir_attn::pair_u_scalar_fixed_cap_kernel<T>
        <<<static_cast<unsigned int>((M_up + 255) / 256), 256, 0, ctx.stream()>>>(
            B_c, ne, rc.ee_upair, static_cast<T>(cfg_.ee_cutoff), d_R_c, d_spins_.data(),
            g.ee_edge_cnt, g.ee_upair_ab, d_pair_f.data(), pair_d1_ee_u, dc_u, d_u_sc);
    fir_attn::accum_ee_pair_coord_grad_fixed_cap_kernel<T>
        <<<static_cast<unsigned int>((B_c * ne + 255) / 256), 256, 0, ctx.stream()>>>(
            B_c, ne, rc.ee_nbr, rc.ee_upair, g.ee_nbr_cnt, g.ee_nbr_idx, g.ee_nbr_to_upair, d_R_c,
            d_metric_c, d_u_sc, d_grad_c);
  }
}

template <typename T>
void GpuFirNodusFormer<T>::eval_val_grad_chunk_exact_csr(CudaContext& ctx,
                                                         DeviceArena& arena,
                                                         std::size_t B_c,
                                                         const T* d_R_c,
                                                         T* d_sign_c,
                                                         T* d_log_abs_c,
                                                         T* d_grad_c,
                                                         const T* d_metric_c) const {
  if (B_c == 0) return;
  if (d_grad_c == nullptr) {
    eval_log_psi_chunk_exact_csr(ctx, arena, B_c, d_R_c, d_sign_c, d_log_abs_c);
    return;
  }

  DeviceArenaScope scope(arena);
  const std::size_t ne = sys_.num_electrons();
  const std::size_t na = sys_.num_atoms();
  const std::size_t D = 3 * ne;
  const std::size_t d_in = lay_.feat_spec.d1_in + 1;
  const std::size_t d_atom = lay_.feat_spec.cfg.zora_features ? 8 : 4;
  const std::size_t d_g = cfg_.embed_dim;
  const std::size_t d_a = lay_.many_body_dim;
  const std::size_t H = cfg_.num_heads;
  const std::size_t d_qk = H * cfg_.qk_dim;
  const std::size_t k_tot = lay_.k_tot;
  const std::size_t K_det = cfg_.determinants;
  const std::size_t s_idx = (this->active_state() < lay_.num_states) ? this->active_state() : 0;
  const std::size_t k_start = s_idx * K_det;
  const double s_scale = (s_idx < cfg_.state_scale.size()) ? cfg_.state_scale[s_idx] : 0.0;
  const std::size_t rank = cfg_.lowrank_rank;
  const std::size_t n_dense = lay_.dense_steps.size();
  const T inv_sqrt_qk = static_cast<T>(1.0 / std::sqrt(static_cast<double>(cfg_.qk_dim)));
  const T* P = d_params_.data();
  const T* z_ptr = d_z_scales_.empty() ? nullptr : d_z_scales_.data();

  FERMINET_CUDA_CHECK(cudaMemsetAsync(d_grad_c, 0, B_c * D * sizeof(T), ctx.stream()));

  const bool need_sep_jas = lay_.nj.enabled && !lay_.share_ee_jastrow_graph;
  const unsigned vg_mode = 2u + (d_metric_c != nullptr ? 1u : 0u);
  const bool probe_wc = (this->walker_bytes_[this->Jet][vg_mode] == 0 && B_c == 1);
  auto g = fir_nbr::build_exact_csr_graphs<T>(
      ctx, arena, B_c, ne, na, ee_nbr_cap_, ee_upair_cap_, en_nbr_cap_, jas_upair_cap_,
      cfg_.ee_cutoff, cfg_.en_cutoff, lay_.effective_jastrow_cutoff, need_sep_jas, d_R_c,
      d_atoms_.data(), probe_wc);

  const bool need_ae_vec = (lay_.env_1e_spec.cfg.kind == net::EnvelopeKind::kDiagonal ||
                            lay_.env_1e_spec.cfg.kind == net::EnvelopeKind::kFull ||
                            lay_.env_lr_spec.cfg.kind == net::EnvelopeKind::kDiagonal ||
                            lay_.env_lr_spec.cfg.kind == net::EnvelopeKind::kFull);
  DeviceJetView<T> ae_loc_5p =
      (na > 0 && need_ae_vec) ? make_device_arena_jet<T>(arena, B_c * ne, 3, na, 3)
                              : DeviceJetView<T>{};
  DeviceJetView<T> rae_loc_5p =
      (na > 0) ? make_device_arena_jet<T>(arena, B_c * ne, 3, na, 1) : DeviceJetView<T>{};
  T* d_ae = (na > 0 && need_ae_vec) ? arena.alloc<T>(B_c * ne * na * 3) : nullptr;
  T* d_r_ae = (na > 0) ? arena.alloc<T>(B_c * ne * na) : nullptr;
  if (na > 0) {
    fir_nbr::build_ae_rae_loc_5p_kernel<T>
        <<<static_cast<unsigned int>((B_c * ne * na + 255) / 256), 256, 0, ctx.stream()>>>(
            B_c, ne, na, d_R_c, d_atoms_.data(), d_metric_c, ae_loc_5p, rae_loc_5p, d_ae, d_r_ae);
  }

  const std::size_t B_stride = (1 + n_dense) * H;
  T* pair_f_ee_u =
      (g.E_u_alloc > 0) ? arena.alloc<T>(g.E_u_alloc * fir_math::kPairFeatDim) : nullptr;
  T* pair_d1_ee_u =
      (g.E_u_alloc > 0) ? arena.alloc<T>(g.E_u_alloc * fir_math::kNumRbfPerSpin) : nullptr;
  T* c_val_ee_u = (g.E_u_alloc > 0) ? arena.alloc<T>(g.E_u_alloc) : nullptr;
  T* B_u_all = (g.E_u_alloc > 0) ? arena.alloc<T>(g.E_u_alloc * B_stride) : nullptr;
  T* pair_w_cat = (g.E_u_total > 0) ? fir_attn::build_pair_w_cat<T>(ctx, arena, lay_, H, P) : nullptr;
  if (g.E_u_total > 0) {
    fir_nbr::build_active_upair_rbf_csr_kernel<T>
        <<<static_cast<unsigned int>((g.E_u_total * fir_math::kPairFeatDim + 255) / 256), 256, 0,
           ctx.stream()>>>(g.E_u_total, ne, static_cast<T>(cfg_.ee_cutoff), d_R_c, d_spins_.data(),
                           g.ee_upair_w, g.ee_upair_ab, pair_f_ee_u, pair_d1_ee_u, c_val_ee_u);
    {
      ScopedHighPrecisionMatmul pw_hp(ctx);
      blas::gemm<T>(ctx, ConstDeviceMatrixView<T>(pair_f_ee_u, g.E_u_total, fir_math::kPairFeatDim),
                    ConstDeviceMatrixView<T>(pair_w_cat, fir_math::kPairFeatDim, B_stride),
                    DeviceMatrixView<T>(B_u_all, g.E_u_total, B_stride));
    }
  }

  T* pair_f_jas_u = pair_f_ee_u;
  T* pair_d1_jas_u = pair_d1_ee_u;
  if (need_sep_jas && g.E_jas_u_alloc > 0) {
    pair_f_jas_u = arena.alloc<T>(g.E_jas_u_alloc * fir_math::kPairFeatDim);
    pair_d1_jas_u = arena.alloc<T>(g.E_jas_u_alloc * fir_math::kNumRbfPerSpin);
    if (g.E_jas_u_total > 0) {
      fir_nbr::build_active_upair_rbf_csr_kernel<T>
          <<<static_cast<unsigned int>((g.E_jas_u_total * fir_math::kPairFeatDim + 255) / 256),
             256, 0, ctx.stream()>>>(g.E_jas_u_total, ne,
                                     static_cast<T>(lay_.effective_jastrow_cutoff), d_R_c,
                                     d_spins_.data(), g.jas_upair_w, g.jas_upair_ab, pair_f_jas_u,
                                     pair_d1_jas_u, nullptr);
    }
  }

  T* f_en_grad =
      (g.has_en_cutoff && g.E_en_alloc > 0) ? arena.alloc<T>(g.E_en_alloc * 3 * d_atom) : nullptr;
  DeviceMatrixView<T> g0 = make_device_arena_matrix<T>(arena, B_c * ne, d_g);
  {
    DeviceArenaScope emb_scope(arena);
    if (g.has_en_cutoff) {
      T* f_en_val = (g.E_en_alloc > 0) ? arena.alloc<T>(g.E_en_alloc * d_atom) : nullptr;
      if (g.E_en_total > 0) {
        fir_nbr::eval_en_feat_csr_kernel<T>
            <<<static_cast<unsigned int>((g.E_en_total + 255) / 256), 256, 0, ctx.stream()>>>(
                g.E_en_total, lay_.feat_spec.cfg.rescale_inputs, lay_.feat_spec.cfg.zora_features,
                static_cast<T>(cfg_.en_cutoff), d_R_c, d_atoms_.data(), z_ptr, d_metric_c,
                g.en_edge_bi, g.en_col_idx, f_en_val, f_en_grad, nullptr);
      }
      fir_nbr::sparse_embed_primal_csr_kernel<T>
          <<<static_cast<unsigned int>((B_c * ne * d_g + 255) / 256), 256, 0, ctx.stream()>>>(
              B_c, ne, d_atom, lay_.feat_spec.d1_in, d_g, d_spins_.data(), g.en_row_ptr,
              g.en_col_idx, f_en_val, P + lay_.embed.off_w, g0.data());
    } else {
      DeviceMatrixView<T> feat = make_device_arena_matrix<T>(arena, B_c * ne, d_in);
      fir_nbr::build_dense_1e_feat_primal_kernel<T>
          <<<static_cast<unsigned int>((B_c * ne + 255) / 256), 256, 0, ctx.stream()>>>(
              B_c, ne, na, lay_.feat_spec.cfg.rescale_inputs, lay_.feat_spec.cfg.zora_features,
              d_R_c, d_atoms_.data(), d_spins_.data(), z_ptr, feat.data());
      blas::gemm<T>(ctx, feat, ConstDeviceMatrixView<T>(P + lay_.embed.off_w, d_in, d_g), g0);
    }
  }

  const std::size_t L = cfg_.num_layers;
  std::vector<std::vector<DeviceMatrixView<T>>> mlp_y(L);
  std::vector<DeviceMatrixView<T>> g_prenorm(L), g_post(L);
  DeviceMatrixView<T> q0 = make_device_arena_matrix<T>(arena, B_c * ne, d_qk);
  DeviceMatrixView<T> k0 = make_device_arena_matrix<T>(arena, B_c * ne, d_qk);
  DeviceMatrixView<T> v0 = make_device_arena_matrix<T>(arena, B_c * ne, d_a);
  T* alpha_self0 = arena.alloc<T>(B_c * ne * H);
  T* alpha_edge0 = (g.E_dir_alloc > 0) ? arena.alloc<T>(g.E_dir_alloc * H) : nullptr;
  T* edivz_edge0 = (g.E_dir_alloc > 0) ? arena.alloc<T>(g.E_dir_alloc * H) : nullptr;
  DeviceMatrixView<T> a0_prenorm = make_device_arena_matrix<T>(arena, B_c * ne, d_a);

  std::vector<DeviceMatrixView<T>> dq_mat(n_dense), dk_mat(n_dense), dv_mat(n_dense);
  std::vector<T*> d_alpha_self(n_dense, nullptr), d_alpha_edge(n_dense, nullptr),
      d_edivz_edge(n_dense, nullptr);
  std::vector<DeviceMatrixView<T>> dm_tanh(n_dense), da_prenorm(n_dense);

  DeviceMatrixView<T> a_cur = make_device_arena_matrix<T>(arena, B_c * ne, d_a);
  DeviceMatrixView<T> tmp_a = make_device_arena_matrix<T>(arena, B_c * ne, d_a);
  const unsigned int rn_blks = static_cast<unsigned int>((B_c * ne * 32 + 127) / 128);

  std::size_t d_idx = 0;
  for (std::size_t t = 0; t < L; ++t) {
    DeviceMatrixView<T> g_in = (t == 0) ? g0 : g_post[t - 1];
    const std::size_t n_mlp = lay_.mlp[t].size();
    mlp_y[t].resize(n_mlp);
    g_prenorm[t] = make_device_arena_matrix<T>(arena, B_c * ne, d_g);
    g_post[t] = cfg_.use_layer_norm ? make_device_arena_matrix<T>(arena, B_c * ne, d_g) : g_prenorm[t];

    if (n_mlp == 0) {
      FERMINET_CUDA_CHECK(cudaMemcpyAsync(g_post[t].data(), g_in.data(), g_in.size() * sizeof(T),
                                          cudaMemcpyDeviceToDevice, ctx.stream()));
    } else {
      DeviceMatrixView<T> z = g_in;
      for (std::size_t p = 0; p < n_mlp; ++p) {
        const auto& mr = lay_.mlp[t][p];
        mlp_y[t][p] = make_device_arena_matrix<T>(arena, B_c * ne, mr.out_dim);
        blas::gemm<T>(ctx, z, ConstDeviceMatrixView<T>(P + mr.off_w, mr.in_dim, mr.out_dim),
                      mlp_y[t][p]);
        if (p + 1 < n_mlp) {
          fir_jas::tanh_add_bias_kernel<T>
              <<<static_cast<unsigned int>((mlp_y[t][p].size() + 255) / 256), 256, 0,
                 ctx.stream()>>>(B_c * ne, mr.out_dim, P + mr.off_b, mlp_y[t][p].data());
          z = mlp_y[t][p];
        } else {
          const T* gs_ptr = (t > 0) ? (P + lay_.g0_scale[t - 1].off) : nullptr;
          const T* ns_ptr = cfg_.use_layer_norm ? (P + lay_.norm_g[t].off) : nullptr;
          fused_tanh_res_g0_rmsnorm_primal_warp_kernel<T><<<rn_blks, 128, 0, ctx.stream()>>>(
              g_in.data(), mlp_y[t][p].data(), P + mr.off_b, g0.data(), gs_ptr, ns_ptr,
              mlp_y[t][p].data(), g_prenorm[t].data(), g_post[t].data(), B_c * ne, d_g);
        }
      }
    }

    if (t == 0) {
      const auto& a0 = lay_.attn_l0;
      blas::gemm<T>(ctx, g_post[0], ConstDeviceMatrixView<T>(P + a0.q_w.off_w, d_g, d_qk), q0,
                    inv_sqrt_qk, T(0));
      blas::gemm<T>(ctx, g_post[0], ConstDeviceMatrixView<T>(P + a0.k_w.off_w, d_g, d_qk), k0);
      blas::gemm<T>(ctx, g_post[0], ConstDeviceMatrixView<T>(P + a0.v_w.off_w, d_g, d_a), v0);
      fir_attn::launch_fir_attn_primal_csr<T>(
          ctx, g, H, cfg_.qk_dim, cfg_.heads_dim, B_stride, 0, false, q0.data(), k0.data(),
          v0.data(), B_u_all, c_val_ee_u, a0_prenorm.data(), alpha_self0, alpha_edge0, edivz_edge0);
      if (cfg_.use_layer_norm) {
        rmsnorm_primal_warp_kernel<T><<<rn_blks, 128, 0, ctx.stream()>>>(
            a0_prenorm.data(), P + lay_.norm_a0.off, a_cur.data(), B_c * ne, d_a);
      } else {
        FERMINET_CUDA_CHECK(cudaMemcpyAsync(a_cur.data(), a0_prenorm.data(),
                                            a_cur.size() * sizeof(T), cudaMemcpyDeviceToDevice,
                                            ctx.stream()));
      }
    } else if (d_idx < n_dense && lay_.dense_steps[d_idx] == t) {
      const auto& da = lay_.dense_attn[d_idx];
      dq_mat[d_idx] = make_device_arena_matrix<T>(arena, B_c * ne, d_qk);
      dk_mat[d_idx] = make_device_arena_matrix<T>(arena, B_c * ne, d_qk);
      dv_mat[d_idx] = make_device_arena_matrix<T>(arena, B_c * ne, d_a);
      d_alpha_self[d_idx] = arena.alloc<T>(B_c * ne * H);
      d_alpha_edge[d_idx] = (g.E_dir_alloc > 0) ? arena.alloc<T>(g.E_dir_alloc * H) : nullptr;
      d_edivz_edge[d_idx] = (g.E_dir_alloc > 0) ? arena.alloc<T>(g.E_dir_alloc * H) : nullptr;
      dm_tanh[d_idx] = make_device_arena_matrix<T>(arena, B_c * ne, d_a);
      da_prenorm[d_idx] = make_device_arena_matrix<T>(arena, B_c * ne, d_a);

      blas::gemm<T>(ctx, g_post[t], ConstDeviceMatrixView<T>(P + da.q_w.off_w, d_g, d_qk),
                    dq_mat[d_idx], inv_sqrt_qk, T(0));
      blas::gemm<T>(ctx, a_cur, ConstDeviceMatrixView<T>(P + da.q_w_a.off_w, d_a, d_qk),
                    dq_mat[d_idx], inv_sqrt_qk, T(1));
      blas::gemm<T>(ctx, g_post[t], ConstDeviceMatrixView<T>(P + da.k_w.off_w, d_g, d_qk),
                    dk_mat[d_idx]);
      blas::gemm<T>(ctx, g_post[t], ConstDeviceMatrixView<T>(P + da.v_w.off_w, d_g, d_a),
                    dv_mat[d_idx]);
      fir_attn::launch_fir_attn_primal_csr<T>(
          ctx, g, H, cfg_.qk_dim, cfg_.heads_dim, B_stride, (1 + d_idx) * H, true,
          dq_mat[d_idx].data(), dk_mat[d_idx].data(), dv_mat[d_idx].data(), B_u_all, c_val_ee_u,
          a_cur.data(), d_alpha_self[d_idx], d_alpha_edge[d_idx], d_edivz_edge[d_idx]);

      const auto& dm = lay_.dense_mlp[d_idx];
      blas::gemm<T>(ctx, g_post[t], ConstDeviceMatrixView<T>(P + dm.w_ga.off_w, d_g, d_a), tmp_a);
      blas::gemm<T>(ctx, a_cur, ConstDeviceMatrixView<T>(P + dm.w_aa.off_w, d_a, d_a), tmp_a, T(1),
                    T(1));
      const T* ns_a = cfg_.use_layer_norm ? (P + lay_.dense_norm_a[d_idx].off) : nullptr;
      fused_tanh_res_g0_rmsnorm_primal_warp_kernel<T><<<rn_blks, 128, 0, ctx.stream()>>>(
          a_cur.data(), tmp_a.data(), P + dm.off_b_a, nullptr, nullptr, ns_a, dm_tanh[d_idx].data(),
          da_prenorm[d_idx].data(), a_cur.data(), B_c * ne, d_a);
      ++d_idx;
    }
  }
  DeviceMatrixView<T> g_final = g_post[L - 1];

  const std::size_t n_ch = lay_.active_spin_counts.size();
  const std::size_t M_mats = B_c * K_det;
  DeviceMatrixView<T> dg_cur = make_device_arena_matrix<T>(arena, B_c * ne, d_g);
  DeviceMatrixView<T> da_cur = make_device_arena_matrix<T>(arena, B_c * ne, d_a);
  FERMINET_CUDA_CHECK(cudaMemsetAsync(dg_cur.data(), 0, dg_cur.size() * sizeof(T), ctx.stream()));
  FERMINET_CUDA_CHECK(cudaMemsetAsync(da_cur.data(), 0, da_cur.size() * sizeof(T), ctx.stream()));

  {
    ScopedHighPrecisionMatmul hp_guard(ctx);
    DeviceArenaScope sl_scope(arena);
    std::vector<DeviceMatrixView<T>> o1_pre_env(n_ch), olr_lin(n_ch);
    std::vector<DeviceMatrixView<T>> env1_saved(n_ch), envr_saved(n_ch);
    const bool fast_env_lr = (lay_.env_lr_spec.cfg.kind == net::EnvelopeKind::kIsotropic ||
                              lay_.env_lr_spec.cfg.kind == net::EnvelopeKind::kNull);
    const bool fast_env_1e = (lay_.env_1e_spec.cfg.kind == net::EnvelopeKind::kIsotropic ||
                              lay_.env_1e_spec.cfg.kind == net::EnvelopeKind::kNull);
    const T* v_act = P + lay_.off_lowrank_v + k_start * rank * ne;
    T* full_A = arena.alloc<T>(M_mats * ne * ne);
    T* plr = arena.alloc<T>(M_mats * ne * rank);
    for (std::size_t ch = 0; ch < n_ch; ++ch) {
      const std::size_t ns = lay_.active_spin_counts[ch];
      const std::size_t s0 = lay_.active_spin_offsets[ch];
      const std::size_t m1 = k_tot * ne;
      const std::size_t mr = k_tot * rank;
      const std::size_t m1_act = K_det * ne;
      const std::size_t mr_act = K_det * rank;

      const auto& olr_ref = lay_.orbital_lr[ch];
      if (fast_env_lr) {
        olr_lin[ch] = make_device_arena_matrix<T>(arena, B_c * ns, mr_act);
        if (lay_.env_lr_spec.cfg.kind == net::EnvelopeKind::kIsotropic) {
          envr_saved[ch] = make_device_arena_matrix<T>(arena, B_c * ns, mr_act);
        }
        DeviceArenaScope lr_tmp(arena);
        DeviceMatrixView<T> a_ch = make_device_arena_matrix<T>(arena, B_c * ns, d_a);
        fir_slater::gather_spin_rows_kernel<T>
            <<<static_cast<unsigned int>((a_ch.size() + 255) / 256), 256, 0, ctx.stream()>>>(
                B_c, ne, ns, s0, d_a, a_cur.data(), a_ch.data());
        blas::gemm<T>(ctx, a_ch,
                      ConstDeviceMatrixView<T>(P + olr_ref.off_w + k_start * rank, d_a, mr_act, mr),
                      olr_lin[ch]);
        fir_nbr::launch_fir_iso_env_plr_primal<T>(
            ctx, B_c, ne, s0, lay_.env_lr_spec, ch, k_tot, k_start, K_det, rank, mr_act,
            cfg_.envelope_cutoff, P, d_r_ae, olr_lin[ch].data(),
            envr_saved[ch].empty() ? nullptr : envr_saved[ch].data(), plr);
      } else {
        olr_lin[ch] = make_device_arena_matrix<T>(arena, B_c * ns, mr);
        DeviceArenaScope lr_tmp(arena);
        DeviceMatrixView<T> a_ch = make_device_arena_matrix<T>(arena, B_c * ns, d_a);
        fir_slater::gather_spin_rows_kernel<T>
            <<<static_cast<unsigned int>((a_ch.size() + 255) / 256), 256, 0, ctx.stream()>>>(
                B_c, ne, ns, s0, d_a, a_cur.data(), a_ch.data());
        blas::gemm<T>(ctx, a_ch, ConstDeviceMatrixView<T>(P + olr_ref.off_w, d_a, mr), olr_lin[ch]);
        DeviceMatrixView<T> envr = make_device_arena_matrix<T>(arena, B_c * ns, mr);
        fir_nbr::eval_fir_envelope_primal<T>(ctx, arena, B_c, ne, s0, lay_.env_lr_spec, ch,
                                             cfg_.envelope_cutoff, P, d_ae, d_r_ae, envr);
        fir_slater::scatter_orb_env_slice_kernel<T>
            <<<static_cast<unsigned int>((B_c * ns * mr + 255) / 256), 256, 0, ctx.stream()>>>(
                B_c, ne, ns, s0, k_tot, k_start, K_det, rank, olr_lin[ch].data(), nullptr,
                envr.data(), nullptr, plr);
      }

      const auto& o1_ref = lay_.orbital_1e[ch];
      if (fast_env_1e) {
        o1_pre_env[ch] = make_device_arena_matrix<T>(arena, B_c * ns, m1_act);
        if (lay_.env_1e_spec.cfg.kind == net::EnvelopeKind::kIsotropic) {
          env1_saved[ch] = make_device_arena_matrix<T>(arena, B_c * ns, m1_act);
        }
        DeviceArenaScope e1_tmp(arena);
        DeviceMatrixView<T> g_ch = make_device_arena_matrix<T>(arena, B_c * ns, d_g);
        fir_slater::gather_spin_rows_kernel<T>
            <<<static_cast<unsigned int>((g_ch.size() + 255) / 256), 256, 0, ctx.stream()>>>(
                B_c, ne, ns, s0, d_g, g_final.data(), g_ch.data());
        blas::gemm<T>(ctx, g_ch,
                      ConstDeviceMatrixView<T>(P + o1_ref.off_w + k_start * ne, d_g, m1_act, m1),
                      o1_pre_env[ch]);
        fir_nbr::launch_fir_iso_env_1e_and_lowrank_A_primal<T>(
            ctx, B_c, ne, s0, lay_.env_1e_spec, ch, k_tot, k_start, K_det, rank, m1_act,
            cfg_.envelope_cutoff, P, o1_ref.has_bias ? (P + o1_ref.off_b) : nullptr, d_r_ae,
            o1_pre_env[ch].data(), plr, v_act, o1_pre_env[ch].data(),
            env1_saved[ch].empty() ? nullptr : env1_saved[ch].data(), full_A);
      } else {
        o1_pre_env[ch] = make_device_arena_matrix<T>(arena, B_c * ns, m1);
        DeviceArenaScope e1_tmp(arena);
        DeviceMatrixView<T> g_ch = make_device_arena_matrix<T>(arena, B_c * ns, d_g);
        fir_slater::gather_spin_rows_kernel<T>
            <<<static_cast<unsigned int>((g_ch.size() + 255) / 256), 256, 0, ctx.stream()>>>(
                B_c, ne, ns, s0, d_g, g_final.data(), g_ch.data());
        blas::gemm<T>(ctx, g_ch, ConstDeviceMatrixView<T>(P + o1_ref.off_w, d_g, m1),
                      o1_pre_env[ch]);
        DeviceMatrixView<T> env1 = make_device_arena_matrix<T>(arena, B_c * ns, m1);
        fir_nbr::eval_fir_envelope_primal<T>(ctx, arena, B_c, ne, s0, lay_.env_1e_spec, ch,
                                             cfg_.envelope_cutoff, P, d_ae, d_r_ae, env1);
        fir_slater::scatter_orb_env_slice_kernel<T>
            <<<static_cast<unsigned int>((B_c * ns * m1 + 255) / 256), 256, 0, ctx.stream()>>>(
                B_c, ne, ns, s0, k_tot, k_start, K_det, ne, o1_pre_env[ch].data(),
                o1_ref.has_bias ? (P + o1_ref.off_b) : nullptr, env1.data(), o1_pre_env[ch].data(),
                full_A);
      }
    }

    if (!fast_env_1e) {
      fir_slater::assemble_lowrank_A_kernel<T>
          <<<static_cast<unsigned int>((M_mats * ne * ne + 255) / 256), 256, 0, ctx.stream()>>>(
              B_c, K_det, ne, rank, plr, v_act, full_A);
    }

    double* signs_k = arena.alloc<double>(M_mats);
    double* logdets_k = arena.alloc<double>(M_mats);
    double* det_weights = arena.alloc<double>(M_mats);
    T* ainv = arena.alloc<T>(M_mats * ne * ne);
    fir_slater::launch_fir_slogdet_and_inv<T>(ctx, arena, M_mats, ne, full_A, signs_k, logdets_k,
                                              ainv);

    const auto jp = detail::GpuJastrowParams::from_spec(lay_.jas_spec);
    T* j_simple = (jp.enabled && ne >= 2) ? arena.alloc<T>(B_c) : nullptr;
    if (j_simple != nullptr) {
      fir_jas::launch_fir_simple_ee_primal_and_vjp<T>(
          ctx, arena, B_c, B_c, jp, P, d_R_c, j_simple, false, nullptr, nullptr, {}, nullptr);
      detail::cuda_eval_jastrow_jet_accum_batch<T>(ctx, B_c, jp, P, d_R_c, d_metric_c, nullptr,
                                                   d_grad_c, nullptr);
    }
    T* j_neural = lay_.nj.enabled ? arena.alloc<T>(B_c) : nullptr;
    if (j_neural != nullptr) {
      fir_jas::launch_fir_nj_csr<T>(ctx, arena, g, cfg_, lay_, P, d_R_c, d_spins_.data(),
                                    d_metric_c, pair_f_jas_u, pair_d1_jas_u, g_final, j_neural,
                                    true, dg_cur, d_grad_c);
    }
    T* j_reg = lay_.reg.enabled ? arena.alloc<T>(B_c) : nullptr;
    if (j_reg != nullptr) {
      fir_jas::launch_fir_reg_jastrow_primal_or_val_grad<T>(
          ctx, arena, B_c, ne, cfg_, lay_, P, d_spins_.data(), g_final, a_cur, j_reg, true, dg_cur,
          da_cur);
    }

    fir_slater::combine_logsumexp_primal_kernel<T>
        <<<static_cast<unsigned int>((B_c + 255) / 256), 256, 0, ctx.stream()>>>(
            B_c, K_det, s_scale, signs_k, logdets_k, j_simple, j_neural, j_reg, d_sign_c,
            d_log_abs_c, det_weights);

    T* dA = arena.alloc<T>(M_mats * ne * ne);
    fir_slater::scale_ainv_T_to_dA_kernel<T>
        <<<static_cast<unsigned int>((M_mats * ne * ne + 255) / 256), 256, 0, ctx.stream()>>>(
            B_c, K_det, ne, det_weights, nullptr, ainv, dA);
    T* dP = arena.alloc<T>(M_mats * ne * rank);
    fir_slater::lowrank_dP_kernel<T>
        <<<static_cast<unsigned int>((M_mats * ne * rank + 255) / 256), 256, 0, ctx.stream()>>>(
            B_c, K_det, ne, rank, dA, v_act, dP);

    for (std::size_t ch = 0; ch < n_ch; ++ch) {
      const std::size_t ns = lay_.active_spin_counts[ch];
      const std::size_t s0 = lay_.active_spin_offsets[ch];
      const std::size_t m1 = k_tot * ne;
      const std::size_t mr = k_tot * rank;
      const std::size_t m1_act = K_det * ne;
      const std::size_t mr_act = K_det * rank;

      {
        DeviceArenaScope e1_bwd(arena);
        DeviceMatrixView<T> dg_ch = make_device_arena_matrix<T>(arena, B_c * ns, d_g);
        if (fast_env_1e) {
          DeviceMatrixView<T> dY1 = make_device_arena_matrix<T>(arena, B_c * ns, m1_act);
          DeviceMatrixView<T> dX1 = make_device_arena_matrix<T>(arena, B_c * ns, m1_act);
          fir_slater::gather_dorb_channel_slice_kernel<T>
              <<<static_cast<unsigned int>((B_c * ns * m1_act + 255) / 256), 256, 0,
                 ctx.stream()>>>(B_c, ne, ns, s0, K_det, 0, K_det, ne, dA, dY1.data());
          fir_nbr::launch_fir_iso_env_coord_vjp<T>(
              ctx, arena, B_c, ne, s0, lay_.env_1e_spec, ch, m1_act, k_start * ne, m1,
              cfg_.envelope_cutoff, P, rae_loc_5p, o1_pre_env[ch].data(),
              env1_saved[ch].empty() ? nullptr : env1_saved[ch].data(), dY1.data(), dX1.data(),
              d_grad_c);
          blas::gemm<T>(ctx, dX1,
                        ConstDeviceMatrixView<T>(P + lay_.orbital_1e[ch].off_w + k_start * ne, d_g,
                                                 m1_act, m1),
                        dg_ch, T(1), T(0), blas::Transpose::kNoTrans, blas::Transpose::kTrans);
        } else {
          DeviceMatrixView<T> dY1 = make_device_arena_matrix<T>(arena, B_c * ns, m1);
          DeviceMatrixView<T> dX1 = make_device_arena_matrix<T>(arena, B_c * ns, m1);
          fir_slater::gather_dorb_channel_slice_kernel<T>
              <<<static_cast<unsigned int>((B_c * ns * m1 + 255) / 256), 256, 0, ctx.stream()>>>(
                  B_c, ne, ns, s0, k_tot, k_start, K_det, ne, dA, dY1.data());
          fir_nbr::eval_fir_envelope_coord_vjp<T>(ctx, arena, B_c, ne, s0, lay_.env_1e_spec, ch,
                                                  cfg_.envelope_cutoff, P, ae_loc_5p, rae_loc_5p,
                                                  o1_pre_env[ch].data(), dY1.data(), dX1.data(),
                                                  d_grad_c);
          blas::gemm<T>(ctx, dX1, ConstDeviceMatrixView<T>(P + lay_.orbital_1e[ch].off_w, d_g, m1),
                        dg_ch, T(1), T(0), blas::Transpose::kNoTrans, blas::Transpose::kTrans);
        }
        fir_slater::scatter_add_spin_rows_kernel<T>
            <<<static_cast<unsigned int>((dg_ch.size() + 255) / 256), 256, 0, ctx.stream()>>>(
                B_c, ne, ns, s0, d_g, dg_ch.data(), dg_cur.data());
      }

      {
        DeviceArenaScope lr_bwd(arena);
        DeviceMatrixView<T> da_ch = make_device_arena_matrix<T>(arena, B_c * ns, d_a);
        if (fast_env_lr) {
          DeviceMatrixView<T> dYr = make_device_arena_matrix<T>(arena, B_c * ns, mr_act);
          DeviceMatrixView<T> dXr = make_device_arena_matrix<T>(arena, B_c * ns, mr_act);
          fir_slater::gather_dorb_channel_slice_kernel<T>
              <<<static_cast<unsigned int>((B_c * ns * mr_act + 255) / 256), 256, 0,
                 ctx.stream()>>>(B_c, ne, ns, s0, K_det, 0, K_det, rank, dP, dYr.data());
          fir_nbr::launch_fir_iso_env_coord_vjp<T>(
              ctx, arena, B_c, ne, s0, lay_.env_lr_spec, ch, mr_act, k_start * rank, mr,
              cfg_.envelope_cutoff, P, rae_loc_5p, olr_lin[ch].data(),
              envr_saved[ch].empty() ? nullptr : envr_saved[ch].data(), dYr.data(), dXr.data(),
              d_grad_c);
          blas::gemm<T>(ctx, dXr,
                        ConstDeviceMatrixView<T>(P + lay_.orbital_lr[ch].off_w + k_start * rank,
                                                 d_a, mr_act, mr),
                        da_ch, T(1), T(0), blas::Transpose::kNoTrans, blas::Transpose::kTrans);
        } else {
          DeviceMatrixView<T> dYr = make_device_arena_matrix<T>(arena, B_c * ns, mr);
          DeviceMatrixView<T> dXr = make_device_arena_matrix<T>(arena, B_c * ns, mr);
          fir_slater::gather_dorb_channel_slice_kernel<T>
              <<<static_cast<unsigned int>((B_c * ns * mr + 255) / 256), 256, 0, ctx.stream()>>>(
                  B_c, ne, ns, s0, k_tot, k_start, K_det, rank, dP, dYr.data());
          fir_nbr::eval_fir_envelope_coord_vjp<T>(ctx, arena, B_c, ne, s0, lay_.env_lr_spec, ch,
                                                  cfg_.envelope_cutoff, P, ae_loc_5p, rae_loc_5p,
                                                  olr_lin[ch].data(), dYr.data(), dXr.data(),
                                                  d_grad_c);
          blas::gemm<T>(ctx, dXr, ConstDeviceMatrixView<T>(P + lay_.orbital_lr[ch].off_w, d_a, mr),
                        da_ch, T(1), T(0), blas::Transpose::kNoTrans, blas::Transpose::kTrans);
        }
        fir_slater::scatter_add_spin_rows_kernel<T>
            <<<static_cast<unsigned int>((da_ch.size() + 255) / 256), 256, 0, ctx.stream()>>>(
                B_c, ne, ns, s0, d_a, da_ch.data(), da_cur.data());
      }
    }
  }

  T* dB_u_all = (g.E_u_alloc > 0) ? arena.alloc<T>(g.E_u_alloc * B_stride) : nullptr;
  T* dc_u = (g.E_u_alloc > 0) ? arena.alloc<T>(g.E_u_alloc) : nullptr;
  if (g.E_u_total > 0) {
    FERMINET_CUDA_CHECK(
        cudaMemsetAsync(dB_u_all, 0, g.E_u_total * B_stride * sizeof(T), ctx.stream()));
    FERMINET_CUDA_CHECK(cudaMemsetAsync(dc_u, 0, g.E_u_total * sizeof(T), ctx.stream()));
  }

  DeviceMatrixView<T> dg0 = make_device_arena_matrix<T>(arena, B_c * ne, d_g);
  FERMINET_CUDA_CHECK(cudaMemsetAsync(dg0.data(), 0, dg0.size() * sizeof(T), ctx.stream()));
  DeviceMatrixView<T> dQ_tmp = make_device_arena_matrix<T>(arena, B_c * ne, d_qk);
  DeviceMatrixView<T> dK_tmp = make_device_arena_matrix<T>(arena, B_c * ne, d_qk);
  DeviceMatrixView<T> dV_tmp = make_device_arena_matrix<T>(arena, B_c * ne, d_a);
  DeviceMatrixView<T> da_tmp = make_device_arena_matrix<T>(arena, B_c * ne, d_a);
  DeviceMatrixView<T> dz_a = make_device_arena_matrix<T>(arena, B_c * ne, d_a);
  DeviceMatrixView<T> dg_pre = make_device_arena_matrix<T>(arena, B_c * ne, d_g);
  DeviceMatrixView<T> dg_in = make_device_arena_matrix<T>(arena, B_c * ne, d_g);

  std::size_t rev_d = n_dense;
  for (std::size_t t = L; t-- > 0;) {
    if (rev_d > 0 && lay_.dense_steps[rev_d - 1] == t) {
      --rev_d;
      const auto& da = lay_.dense_attn[rev_d];
      const auto& dm = lay_.dense_mlp[rev_d];

      DeviceMatrixView<T> da_pre = da_cur;
      if (cfg_.use_layer_norm) {
        rmsnorm_vjp_dx_and_invrms_kernel<T><<<rn_blks, 128, 0, ctx.stream()>>>(
            da_prenorm[rev_d].data(), P + lay_.dense_norm_a[rev_d].off, da_cur.data(),
            da_tmp.data(), nullptr, B_c * ne, d_a);
        da_pre = da_tmp;
      }

      tanh_res_g0_vjp_kernel<T>
          <<<static_cast<unsigned int>((B_c * ne * d_a + 255) / 256), 256, 0, ctx.stream()>>>(
              B_c * ne, d_a, da_pre.data(), dm_tanh[rev_d].data(), nullptr, dz_a.data(),
              da_cur.data(), nullptr);
      blas::gemm<T>(ctx, dz_a, ConstDeviceMatrixView<T>(P + dm.w_ga.off_w, d_g, d_a), dg_cur, T(1),
                    T(1), blas::Transpose::kNoTrans, blas::Transpose::kTrans);
      blas::gemm<T>(ctx, dz_a, ConstDeviceMatrixView<T>(P + dm.w_aa.off_w, d_a, d_a), da_cur, T(1),
                    T(1), blas::Transpose::kNoTrans, blas::Transpose::kTrans);

      fir_attn::launch_fir_attn_vjp_csr<T>(
          ctx, arena, g, H, cfg_.qk_dim, cfg_.heads_dim, B_stride, (1 + rev_d) * H,
          dq_mat[rev_d].data(), dk_mat[rev_d].data(), dv_mat[rev_d].data(), da_cur.data(),
          d_alpha_self[rev_d], d_alpha_edge[rev_d], d_edivz_edge[rev_d], dQ_tmp.data(),
          dK_tmp.data(), dV_tmp.data(), nullptr, dB_u_all, dc_u);
      blas::gemm<T>(ctx, dQ_tmp, ConstDeviceMatrixView<T>(P + da.q_w.off_w, d_g, d_qk), dg_cur,
                    T(1), T(1), blas::Transpose::kNoTrans, blas::Transpose::kTrans);
      blas::gemm<T>(ctx, dK_tmp, ConstDeviceMatrixView<T>(P + da.k_w.off_w, d_g, d_qk), dg_cur,
                    T(1), T(1), blas::Transpose::kNoTrans, blas::Transpose::kTrans);
      blas::gemm<T>(ctx, dV_tmp, ConstDeviceMatrixView<T>(P + da.v_w.off_w, d_g, d_a), dg_cur,
                    T(1), T(1), blas::Transpose::kNoTrans, blas::Transpose::kTrans);
      blas::gemm<T>(ctx, dQ_tmp, ConstDeviceMatrixView<T>(P + da.q_w_a.off_w, d_a, d_qk), da_cur,
                    T(1), T(1), blas::Transpose::kNoTrans, blas::Transpose::kTrans);
    } else if (t == 0) {
      DeviceMatrixView<T> da_pre = da_cur;
      if (cfg_.use_layer_norm) {
        rmsnorm_vjp_dx_and_invrms_kernel<T><<<rn_blks, 128, 0, ctx.stream()>>>(
            a0_prenorm.data(), P + lay_.norm_a0.off, da_cur.data(), da_tmp.data(), nullptr,
            B_c * ne, d_a);
        da_pre = da_tmp;
      }
      const auto& a0 = lay_.attn_l0;
      fir_attn::launch_fir_attn_vjp_csr<T>(
          ctx, arena, g, H, cfg_.qk_dim, cfg_.heads_dim, B_stride, 0, q0.data(), k0.data(),
          v0.data(), da_pre.data(), alpha_self0, alpha_edge0, edivz_edge0, dQ_tmp.data(),
          dK_tmp.data(), dV_tmp.data(), nullptr, dB_u_all, dc_u);
      blas::gemm<T>(ctx, dQ_tmp, ConstDeviceMatrixView<T>(P + a0.q_w.off_w, d_g, d_qk), dg_cur,
                    T(1), T(1), blas::Transpose::kNoTrans, blas::Transpose::kTrans);
      blas::gemm<T>(ctx, dK_tmp, ConstDeviceMatrixView<T>(P + a0.k_w.off_w, d_g, d_qk), dg_cur,
                    T(1), T(1), blas::Transpose::kNoTrans, blas::Transpose::kTrans);
      blas::gemm<T>(ctx, dV_tmp, ConstDeviceMatrixView<T>(P + a0.v_w.off_w, d_g, d_a), dg_cur,
                    T(1), T(1), blas::Transpose::kNoTrans, blas::Transpose::kTrans);
    }

    const std::size_t n_mlp = lay_.mlp[t].size();
    if (n_mlp == 0) continue;
    DeviceMatrixView<T> dpre = dg_cur;
    if (cfg_.use_layer_norm) {
      rmsnorm_vjp_dx_and_invrms_kernel<T><<<rn_blks, 128, 0, ctx.stream()>>>(
          g_prenorm[t].data(), P + lay_.norm_g[t].off, dg_cur.data(), dg_pre.data(), nullptr,
          B_c * ne, d_g);
      dpre = dg_pre;
    }
    DeviceArenaScope mlp_vjp_scope(arena);
    DeviceMatrixView<T> dz = make_device_arena_matrix<T>(arena, B_c * ne, d_g);
    const T* gs_ptr = (t > 0) ? (P + lay_.g0_scale[t - 1].off) : nullptr;
    tanh_res_g0_vjp_kernel<T>
        <<<static_cast<unsigned int>((B_c * ne * d_g + 255) / 256), 256, 0, ctx.stream()>>>(
            B_c * ne, d_g, dpre.data(), mlp_y[t][n_mlp - 1].data(), gs_ptr, dz.data(), dg_in.data(),
            dg0.data());

    for (std::size_t p = n_mlp; p-- > 0;) {
      const auto& mr = lay_.mlp[t][p];
      if (p == 0) {
        blas::gemm<T>(ctx, dz, ConstDeviceMatrixView<T>(P + mr.off_w, mr.in_dim, mr.out_dim), dg_in,
                      T(1), T(1), blas::Transpose::kNoTrans, blas::Transpose::kTrans);
      } else {
        DeviceMatrixView<T> dx = make_device_arena_matrix<T>(arena, B_c * ne, mr.in_dim);
        blas::gemm<T>(ctx, dz, ConstDeviceMatrixView<T>(P + mr.off_w, mr.in_dim, mr.out_dim), dx,
                      T(1), T(0), blas::Transpose::kNoTrans, blas::Transpose::kTrans);
        cuda_tanh_vjp_from_output<T>(ctx, mlp_y[t][p - 1].data(), dx.data(), dx.data(), dx.size(),
                                     false);
        dz = dx;
      }
    }
    FERMINET_CUDA_CHECK(cudaMemcpyAsync(dg_cur.data(), dg_in.data(), dg_cur.size() * sizeof(T),
                                        cudaMemcpyDeviceToDevice, ctx.stream()));
  }

  add_vec_inplace_kernel<T>
      <<<static_cast<unsigned int>((dg0.size() + 255) / 256), 256, 0, ctx.stream()>>>(
          dg0.size(), dg_cur.data(), dg0.data());

  if (na > 0) {
    if (g.has_en_cutoff) {
      if (g.E_en_total > 0) {
        fir_nbr::sparse_embed_coord_vjp_csr_kernel<T>
            <<<static_cast<unsigned int>((B_c * ne * 32 + 127) / 128), 128, 0, ctx.stream()>>>(
                B_c, ne, d_atom, d_g, g.en_row_ptr, g.en_col_idx, f_en_grad, P + lay_.embed.off_w,
                dg0.data(), d_grad_c);
      }
    } else {
      DeviceArenaScope df_scope(arena);
      DeviceMatrixView<T> dfeat = make_device_arena_matrix<T>(arena, B_c * ne, d_in);
      blas::gemm<T>(ctx, dg0, ConstDeviceMatrixView<T>(P + lay_.embed.off_w, d_in, d_g), dfeat,
                    T(1), T(0), blas::Transpose::kNoTrans, blas::Transpose::kTrans);
      dense_1e_feat_coord_vjp_kernel<T>
          <<<static_cast<unsigned int>((B_c * ne + 255) / 256), 256, 0, ctx.stream()>>>(
              B_c, ne, na, lay_.feat_spec.cfg.rescale_inputs, lay_.feat_spec.cfg.zora_features,
              d_R_c, d_atoms_.data(), z_ptr, d_metric_c, dfeat.data(), d_grad_c);
    }
  }

  if (g.E_u_total > 0) {
    DeviceArenaScope pv_scope(arena);
    T* dp_buf = arena.alloc<T>(g.E_u_alloc * fir_math::kPairFeatDim);
    DeviceMatrixView<T> d_pair_f(dp_buf, g.E_u_total, fir_math::kPairFeatDim);
    blas::gemm<T>(ctx, ConstDeviceMatrixView<T>(dB_u_all, g.E_u_total, B_stride),
                  ConstDeviceMatrixView<T>(pair_w_cat, fir_math::kPairFeatDim, B_stride), d_pair_f,
                  T(1), T(0), blas::Transpose::kNoTrans, blas::Transpose::kTrans);
    T* d_u_sc = arena.alloc<T>(g.E_u_alloc);
    fir_attn::pair_u_scalar_csr_kernel<T>
        <<<static_cast<unsigned int>((g.E_u_total + 255) / 256), 256, 0, ctx.stream()>>>(
            g.E_u_total, ne, static_cast<T>(cfg_.ee_cutoff), d_R_c, d_spins_.data(), g.ee_upair_w,
            g.ee_upair_ab, d_pair_f.data(), pair_d1_ee_u, dc_u, d_u_sc);
    fir_attn::accum_pair_coord_grad_csr_kernel<T>
        <<<static_cast<unsigned int>((B_c * ne + 255) / 256), 256, 0, ctx.stream()>>>(
            B_c, ne, g.ee_row_ptr, g.ee_col_idx, g.ee_edge_to_upair, d_R_c, d_metric_c, d_u_sc,
            d_grad_c);
  }
}

template <typename T>
void GpuFirNodusFormer<T>::eval_val_grad_chunk(CudaContext& ctx,
                                               std::size_t B_c,
                                               const T* d_R_c,
                                               T* d_sign_c,
                                               T* d_log_abs_c,
                                               T* d_grad_c,
                                               const T* d_metric_c) const {
  if (d_grad_c == nullptr) {
    eval_log_psi_chunk(ctx, B_c, d_R_c, d_sign_c, d_log_abs_c);
    return;
  }
  if (B_c == 0) return;

  cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
  FERMINET_CUDA_CHECK(cudaStreamIsCapturing(ctx.stream(), &cap_status));
  if (cap_status != cudaStreamCaptureStatusNone) {
    run_with_capture_safe_caps(this, ee_nbr_cap_, ee_upair_cap_, en_nbr_cap_, jas_upair_cap_,
                               graph_can_overflow_, [&]() {
                                 eval_val_grad_chunk_impl(ctx, ctx.arena(), B_c, d_R_c, d_sign_c,
                                                          d_log_abs_c, d_grad_c, d_metric_c);
                               });
    return;
  }

  auto maybe_fallback = [&]() {
    const auto rc = get_runtime_caps(this, ee_nbr_cap_, ee_upair_cap_, en_nbr_cap_, jas_upair_cap_,
                                     graph_can_overflow_);
    if (!rc.can_overflow) return;
    FERMINET_CUDA_CHECK(cudaMemcpyAsync(h_overflow_flag_, d_overflow_flag_.data(), sizeof(int),
                                        cudaMemcpyDeviceToHost, ctx.stream()));
    ctx.synchronize();
    if (*h_overflow_flag_ != 0) {
      ++overflow_fallback_count_;
      eval_val_grad_chunk_exact_csr(ctx, ctx.arena(), B_c, d_R_c, d_sign_c, d_log_abs_c, d_grad_c,
                                    d_metric_c);
      const bool need_sep_jas = lay_.nj.enabled && !lay_.share_ee_jastrow_graph;
      const bool has_en = (cfg_.en_cutoff > 0.0 && sys_.num_atoms() > 0);
      if (maybe_expand_runtime_caps(this, sys_.num_electrons(), sys_.num_atoms(), has_en,
                                    need_sep_jas, ee_nbr_cap_, ee_upair_cap_, en_nbr_cap_,
                                    jas_upair_cap_, graph_can_overflow_)) {
        invalidate_graphs();
        this->walker_bytes_[this->Forward][0] = 0;
        this->walker_bytes_[this->Jet][2] = 0;
        this->walker_bytes_[this->Jet][3] = 0;
        caps_expanded_pending_ = true;
      }
    }
  };

  if (d_metric_c != nullptr) {
    eval_val_grad_chunk_impl(ctx, ctx.arena(), B_c, d_R_c, d_sign_c, d_log_abs_c, d_grad_c,
                             d_metric_c);
    maybe_fallback();
    return;
  }

  const std::size_t s_idx = (this->active_state() < lay_.num_states) ? this->active_state() : 0;
  const double s_scale = (s_idx < cfg_.state_scale.size()) ? cfg_.state_scale[s_idx] : 0.0;
  const MatmulPrecision prec = ctx.matmul_precision();
  const bool key_match = (val_grad_graph_stream_ == ctx.stream() && val_grad_graph_prec_ == prec &&
                          val_grad_graph_bc_ == B_c && val_grad_graph_state_ == s_idx &&
                          val_grad_graph_scale_ == s_scale);

  if (!key_match) {
    const auto vg_bytes = this->walker_bytes_[this->Jet][2];
    const auto avail = val_grad_graph_arena_.reusable_bytes() + ctx.free_and_total_vram().first / 2;
    const auto graph_budget =
        this->workspace_budget_ ? std::min(this->workspace_budget_, avail) : avail;
    if (vg_bytes && B_c > graph_budget / vg_bytes) {
      eval_val_grad_chunk_impl(ctx, ctx.arena(), B_c, d_R_c, d_sign_c, d_log_abs_c, d_grad_c,
                               nullptr);
      maybe_fallback();
      return;
    }
    // Previous val_grad graphs / arena may still be in flight on another stream: drain before reuse.
    if (val_grad_graph_bc_ != 0 && val_grad_graph_stream_ != nullptr &&
        val_grad_graph_stream_ != ctx.stream()) {
      FERMINET_CUDA_CHECK(cudaDeviceSynchronize());
    }
    for (int i = 0; i < kNumDirectSlots; ++i) {
      if (val_grad_direct_slots_[i].exec != nullptr) {
        (void)cudaGraphExecDestroy(val_grad_direct_slots_[i].exec);
        val_grad_direct_slots_[i].exec = nullptr;
      }
      val_grad_direct_slots_[i].r_ptr = nullptr;
      val_grad_direct_slots_[i].s_ptr = nullptr;
      val_grad_direct_slots_[i].l_ptr = nullptr;
      val_grad_direct_slots_[i].g_ptr = nullptr;
    }
    val_grad_graph_stream_ = ctx.stream();
    val_grad_graph_prec_ = prec;
    val_grad_graph_bc_ = B_c;
    val_grad_graph_state_ = s_idx;
    val_grad_graph_scale_ = s_scale;
    eval_val_grad_chunk_impl(ctx, val_grad_graph_arena_, B_c, d_R_c, d_sign_c, d_log_abs_c,
                             d_grad_c, nullptr);
    maybe_fallback();
    return;
  }

  for (int i = 0; i < kNumDirectSlots - 1; ++i) {
    const auto& slot = val_grad_direct_slots_[i];
    if (slot.exec != nullptr && slot.r_ptr == d_R_c && slot.s_ptr == d_sign_c &&
        slot.l_ptr == d_log_abs_c && slot.g_ptr == d_grad_c) {
      FERMINET_CUDA_CHECK(cudaGraphLaunch(slot.exec, ctx.stream()));
      maybe_fallback();
      return;
    }
  }

  for (int i = 0; i < kNumDirectSlots - 1; ++i) {
    auto& slot = val_grad_direct_slots_[i];
    if (slot.exec == nullptr) {
      cudaGraph_t graph = nullptr;
      FERMINET_CUDA_CHECK(cudaStreamBeginCapture(ctx.stream(), cudaStreamCaptureModeThreadLocal));
      eval_val_grad_chunk_impl(ctx, val_grad_graph_arena_, B_c, d_R_c, d_sign_c, d_log_abs_c,
                               d_grad_c, nullptr);
      FERMINET_CUDA_CHECK(cudaStreamEndCapture(ctx.stream(), &graph));
      FERMINET_CUDA_CHECK(cudaGraphInstantiate(&slot.exec, graph, nullptr, nullptr, 0));
      FERMINET_CUDA_CHECK(cudaGraphDestroy(graph));
      slot.r_ptr = d_R_c;
      slot.s_ptr = d_sign_c;
      slot.l_ptr = d_log_abs_c;
      slot.g_ptr = d_grad_c;
      FERMINET_CUDA_CHECK(cudaGraphLaunch(slot.exec, ctx.stream()));
      maybe_fallback();
      return;
    }
  }

  auto& slot = val_grad_direct_slots_[kNumDirectSlots - 1];
  DeviceArenaScope staging_scope(val_grad_graph_arena_);
  const std::size_t coords = B_c * sys_.coord_dim();
  T* r = val_grad_graph_arena_.template alloc<T>(2 * coords + 2 * B_c);
  T* grad = r + coords;
  T* sign = grad + coords;
  T* log_abs = sign + B_c;
  FERMINET_CUDA_CHECK(cudaMemcpyAsync(r, d_R_c, coords * sizeof(T), cudaMemcpyDeviceToDevice,
                                      ctx.stream()));
  if (slot.r_ptr != r) {
    if (slot.exec != nullptr) {
      (void)cudaGraphExecDestroy(slot.exec);
      slot.exec = nullptr;
    }
    eval_val_grad_chunk_impl(ctx, val_grad_graph_arena_, B_c, r, sign, log_abs, grad, nullptr);
    slot.r_ptr = r;
  } else {
    if (slot.exec == nullptr) {
      cudaGraph_t graph = nullptr;
      FERMINET_CUDA_CHECK(cudaStreamBeginCapture(ctx.stream(), cudaStreamCaptureModeThreadLocal));
      eval_val_grad_chunk_impl(ctx, val_grad_graph_arena_, B_c, r, sign, log_abs, grad, nullptr);
      FERMINET_CUDA_CHECK(cudaStreamEndCapture(ctx.stream(), &graph));
      FERMINET_CUDA_CHECK(cudaGraphInstantiate(&slot.exec, graph, nullptr, nullptr, 0));
      FERMINET_CUDA_CHECK(cudaGraphDestroy(graph));
    }
    FERMINET_CUDA_CHECK(cudaGraphLaunch(slot.exec, ctx.stream()));
  }
  if (d_sign_c != nullptr) {
    FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_sign_c, sign, B_c * sizeof(T), cudaMemcpyDeviceToDevice,
                                        ctx.stream()));
  }
  if (d_log_abs_c != nullptr) {
    FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_log_abs_c, log_abs, B_c * sizeof(T),
                                        cudaMemcpyDeviceToDevice, ctx.stream()));
  }
  FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_grad_c, grad, coords * sizeof(T), cudaMemcpyDeviceToDevice,
                                      ctx.stream()));
  maybe_fallback();
}

template <typename T>
void GpuFirNodusFormer<T>::eval_val_grad_batch(CudaContext& ctx,
                                               std::size_t B,
                                               const T* d_R,
                                               T* d_sign,
                                               T* d_log_abs,
                                               T* d_grad_r,
                                               const T* d_metric_chol_LT) const {
  ctx.bind_device();
  if (B == 0) return;
  if (d_grad_r == nullptr) {
    eval_log_psi_batch(ctx, B, d_R, d_sign, d_log_abs);
    return;
  }
  const std::size_t D = sys_.coord_dim();
  const std::size_t ne = sys_.num_electrons();
  const std::size_t na = sys_.num_atoms();
  const bool need_sep_jas = lay_.nj.enabled && !lay_.share_ee_jastrow_graph;
  const auto rc = ensure_tuned_runtime_caps<T>(
      this, ctx, B, ne, na, ee_nbr_cap_, ee_upair_cap_, en_nbr_cap_, jas_upair_cap_,
      graph_can_overflow_, cfg_.ee_cutoff, cfg_.en_cutoff, lay_.effective_jastrow_cutoff,
      need_sep_jas, d_R, d_atoms_.data());

  const std::size_t coord_cap = this->coordinate_chunk_size();
  const std::size_t base_cap = (coord_cap > 0) ? coord_cap : 256;
  const std::size_t auto_cap =
      std::is_same_v<T, float>
          ? ((ne >= 250) ? 32 : ((ne >= 150) ? 64 : ((ne >= 80) ? 128 : base_cap)))
          : base_cap;
  std::size_t chunk = std::min(base_cap, auto_cap);
  const unsigned vg_mode = 2u + (d_metric_chol_LT != nullptr ? 1u : 0u);
  const std::size_t vg_bytes = this->walker_bytes_[this->Jet][vg_mode];
  const bool calibrating = (vg_bytes == 0);
  cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
  FERMINET_CUDA_CHECK(cudaStreamIsCapturing(ctx.stream(), &capture));
  if (!calibrating && capture == cudaStreamCaptureStatusNone) {
    const std::size_t graph_avail =
        ctx.free_and_total_vram().first + val_grad_graph_arena_.reusable_bytes();
    const std::size_t graph_budget =
        this->workspace_budget_ ? std::min(this->workspace_budget_, graph_avail / 2)
                                : (graph_avail / 2);
    if (chunk * vg_bytes > graph_budget) {
      chunk = std::max<std::size_t>(1, graph_budget / vg_bytes);
    }
  }
  this->walker_chunks(ctx, B, chunk, this->Jet, vg_mode,
                      [&](std::size_t b0, std::size_t B_c) {
                        T* s_c = (d_sign != nullptr) ? (d_sign + b0) : nullptr;
                        T* l_c = (d_log_abs != nullptr) ? (d_log_abs + b0) : nullptr;
                        T* g_c = d_grad_r + b0 * D;
                        const T* m_c =
                            d_metric_chol_LT ? (d_metric_chol_LT + b0 * ne * 9) : nullptr;
                        if (calibrating || B_c < this->last_chunks_[this->Jet]) {
                          {
                            DeviceArenaScope tail_scope(ctx.arena());
                            eval_val_grad_chunk_impl(ctx, ctx.arena(), B_c, d_R + b0 * D, s_c, l_c,
                                                     g_c, m_c);
                          }
                          if (rc.can_overflow && capture == cudaStreamCaptureStatusNone) {
                            FERMINET_CUDA_CHECK(cudaMemcpyAsync(h_overflow_flag_,
                                                                d_overflow_flag_.data(), sizeof(int),
                                                                cudaMemcpyDeviceToHost, ctx.stream()));
                            ctx.synchronize();
                            if (*h_overflow_flag_ != 0) {
                              ++overflow_fallback_count_;
                              eval_val_grad_chunk_exact_csr(ctx, ctx.arena(), B_c, d_R + b0 * D,
                                                            s_c, l_c, g_c, m_c);
                              const bool has_en = (cfg_.en_cutoff > 0.0 && na > 0);
                              if (maybe_expand_runtime_caps(this, ne, na, has_en, need_sep_jas,
                                                            ee_nbr_cap_, ee_upair_cap_, en_nbr_cap_,
                                                            jas_upair_cap_, graph_can_overflow_)) {
                                invalidate_graphs();
                                this->walker_bytes_[this->Forward][0] = 0;
                                this->walker_bytes_[this->Jet][2] = 0;
                                this->walker_bytes_[this->Jet][3] = 0;
                                caps_expanded_pending_ = true;
                              }
                            }
                          }
                        } else {
                          eval_val_grad_chunk(ctx, B_c, d_R + b0 * D, s_c, l_c, g_c, m_c);
                        }
                      });

  // `walker_chunks` re-maxes `walker_bytes_` from the arena peak after each chunk, overwriting the
  // in-loop reset; re-zero after it returns so the next call recalibrates for the expanded caps.
  if (caps_expanded_pending_) {
    caps_expanded_pending_ = false;
    this->walker_bytes_[this->Forward][0] = 0;
    this->walker_bytes_[this->Jet][2] = 0;
    this->walker_bytes_[this->Jet][3] = 0;
  }
}

// =============================================================================
// 3. Analytical 1-Hop Sparse Forward-Laplacian Jet (`eval_jet_chunk` / `_batch`)
// =============================================================================

template <typename T>
void GpuFirNodusFormer<T>::eval_jet_chunk(CudaContext& ctx,
                                          std::size_t B_c,
                                          const T* d_R_c,
                                          T* d_sign_c,
                                          T* d_log_abs_c,
                                          T* d_grad_c,
                                          T* d_lap_c,
                                          const T* d_metric_c) const {
  if (B_c == 0) return;
  DeviceArena& arena = ctx.arena();
  DeviceArenaScope scope(arena);

  const std::size_t ne = sys_.num_electrons();
  const std::size_t na = sys_.num_atoms();
  const std::size_t d_in = lay_.feat_spec.d1_in + 1;
  const std::size_t d_atom = lay_.feat_spec.cfg.zora_features ? 8 : 4;
  const std::size_t d_g = cfg_.embed_dim;
  const std::size_t d_a = lay_.many_body_dim;
  const std::size_t H = cfg_.num_heads;
  const std::size_t d_qk = H * cfg_.qk_dim;
  const std::size_t k_tot = lay_.k_tot;
  const std::size_t K_det = cfg_.determinants;
  const std::size_t s_idx = (this->active_state() < lay_.num_states) ? this->active_state() : 0;
  const std::size_t k_start = s_idx * K_det;
  const double s_scale = (s_idx < cfg_.state_scale.size()) ? cfg_.state_scale[s_idx] : 0.0;
  const std::size_t rank = cfg_.lowrank_rank;
  const std::size_t n_dense = lay_.dense_steps.size();
  const T inv_sqrt_qk = static_cast<T>(1.0 / std::sqrt(static_cast<double>(cfg_.qk_dim)));
  const T* P = d_params_.data();
  const T* z_ptr = d_z_scales_.empty() ? nullptr : d_z_scales_.data();

  const bool need_sep_jas = lay_.nj.enabled && !lay_.share_ee_jastrow_graph;
  const bool probe_wc =
      (this->walker_bytes_[this->Jet][d_metric_c != nullptr ? 1u : 0u] == 0 && B_c == 1);
  auto g = fir_nbr::build_exact_csr_graphs<T>(
      ctx, arena, B_c, ne, na, ee_nbr_cap_, ee_upair_cap_, en_nbr_cap_, jas_upair_cap_,
      cfg_.ee_cutoff, cfg_.en_cutoff, lay_.effective_jastrow_cutoff, need_sep_jas, d_R_c,
      d_atoms_.data(), probe_wc);

  // Local 5-plane `ae_loc_5p` / `rae_loc_5p` for envelopes
  const bool need_ae_vec = (lay_.env_1e_spec.cfg.kind == net::EnvelopeKind::kDiagonal ||
                            lay_.env_1e_spec.cfg.kind == net::EnvelopeKind::kFull ||
                            lay_.env_lr_spec.cfg.kind == net::EnvelopeKind::kDiagonal ||
                            lay_.env_lr_spec.cfg.kind == net::EnvelopeKind::kFull);
  DeviceJetView<T> ae_loc_5p =
      (na > 0 && need_ae_vec) ? make_device_arena_jet<T>(arena, B_c * ne, 3, na, 3)
                              : DeviceJetView<T>{};
  DeviceJetView<T> rae_loc_5p =
      (na > 0) ? make_device_arena_jet<T>(arena, B_c * ne, 3, na, 1) : DeviceJetView<T>{};
  if (na > 0) {
    fir_nbr::build_ae_rae_loc_5p_kernel<T>
        <<<static_cast<unsigned int>((B_c * ne * na + 255) / 256), 256, 0, ctx.stream()>>>(
            B_c, ne, na, d_R_c, d_atoms_.data(), d_metric_c, ae_loc_5p, rae_loc_5p, nullptr,
            nullptr);
  }

  // Active-edge unordered 8-plane Pair RBFs + 8-plane cutoff `c_8p_u` + 1-GEMM `b_8p_u`
  const std::size_t B_stride = (1 + n_dense) * H;
  T* pair_rbf_8p_u =
      (g.E_u_alloc > 0) ? arena.alloc<T>(g.E_u_alloc * 8 * fir_math::kPairFeatDim) : nullptr;
  T* c_8p_u = (g.E_u_alloc > 0) ? arena.alloc<T>(g.E_u_alloc * 8) : nullptr;
  T* b_8p_u = (g.E_u_alloc > 0) ? arena.alloc<T>(g.E_u_alloc * 8 * B_stride) : nullptr;
  if (g.E_u_total > 0) {
    fir_nbr::build_active_upair_rbf_8p_csr_kernel<T>
        <<<static_cast<unsigned int>((g.E_u_total * fir_math::kPairFeatDim + 255) / 256), 256, 0,
           ctx.stream()>>>(g.E_u_total, ne, static_cast<T>(cfg_.ee_cutoff), d_R_c, d_spins_.data(),
                           d_metric_c, g.ee_upair_w, g.ee_upair_ab, pair_rbf_8p_u, c_8p_u);
    DeviceArenaScope pw_scope(arena);
    ScopedHighPrecisionMatmul pw_hp(ctx);
    T* W_cat = fir_attn::build_pair_w_cat<T>(ctx, arena, lay_, H, P);
    blas::gemm<T>(ctx,
                  ConstDeviceMatrixView<T>(pair_rbf_8p_u, 8 * g.E_u_total, fir_math::kPairFeatDim),
                  ConstDeviceMatrixView<T>(W_cat, fir_math::kPairFeatDim, B_stride),
                  DeviceMatrixView<T>(b_8p_u, 8 * g.E_u_total, B_stride));
  }

  // 1e input embedding 5-plane Jet `g0_5p [B_c, 5, ne, d_g]`
  DeviceJetView<T> g0_5p = make_device_arena_jet<T>(arena, B_c, 3, ne, d_g);
  {
    DeviceArenaScope emb_scope(arena);
    if (g.has_en_cutoff) {
      T* f_val = (g.E_en_alloc > 0) ? arena.alloc<T>(g.E_en_alloc * d_atom) : nullptr;
      T* f_grad = (g.E_en_alloc > 0) ? arena.alloc<T>(g.E_en_alloc * 3 * d_atom) : nullptr;
      T* f_lap = (g.E_en_alloc > 0) ? arena.alloc<T>(g.E_en_alloc * d_atom) : nullptr;
      if (g.E_en_total > 0) {
        fir_nbr::eval_en_feat_csr_kernel<T>
            <<<static_cast<unsigned int>((g.E_en_total + 255) / 256), 256, 0, ctx.stream()>>>(
                g.E_en_total, lay_.feat_spec.cfg.rescale_inputs, lay_.feat_spec.cfg.zora_features,
                static_cast<T>(cfg_.en_cutoff), d_R_c, d_atoms_.data(), z_ptr, d_metric_c,
                g.en_edge_bi, g.en_col_idx, f_val, f_grad, f_lap);
      }
      fir_nbr::sparse_embed_5p_jet_csr_kernel<T>
          <<<static_cast<unsigned int>((B_c * ne * d_g + 255) / 256), 256, 0, ctx.stream()>>>(
              B_c, ne, d_atom, lay_.feat_spec.d1_in, d_g, d_spins_.data(), g.en_row_ptr,
              g.en_col_idx, f_val, f_grad, f_lap, P + lay_.embed.off_w, g0_5p);
    } else {
      DeviceJetView<T> feat_5p = make_device_arena_jet<T>(arena, B_c, 3, ne, d_in);
      fir_nbr::build_dense_1e_feat_5p_jet_kernel<T>
          <<<static_cast<unsigned int>((B_c * ne + 255) / 256), 256, 0, ctx.stream()>>>(
              B_c, ne, na, lay_.feat_spec.cfg.rescale_inputs, lay_.feat_spec.cfg.zora_features,
              d_R_c, d_atoms_.data(), d_spins_.data(), z_ptr, d_metric_c, feat_5p);
      cuda_linear_jet<T>(ctx, feat_5p, ConstDeviceMatrixView<T>(P + lay_.embed.off_w, d_in, d_g),
                         nullptr, g0_5p);
    }
  }

  // Fast-Slow Loop 5-plane + 1-hop Sparse Forward-Laplacian Backbone
  DeviceJetView<T> g_cur_5p = make_device_arena_jet<T>(arena, B_c, 3, ne, d_g);
  auto a_sparse =
      fir_attn::make_fir_sparse_jet<T>(arena, B_c, ne, g.E_dir_total, g.E_dir_alloc, d_a);
  {
    DeviceArenaScope bb_scope(arena);
    DeviceJetView<T> Q_5p = make_device_arena_jet<T>(arena, B_c, 3, ne, d_qk);
    DeviceJetView<T> K_5p = make_device_arena_jet<T>(arena, B_c, 3, ne, d_qk);
    DeviceJetView<T> V_5p = make_device_arena_jet<T>(arena, B_c, 3, ne, d_a);
    DeviceJetView<T> hg_5p = make_device_arena_jet<T>(arena, B_c, 3, ne, d_a);
    auto Q_sp = (n_dense > 0)
                    ? fir_attn::make_fir_sparse_jet<T>(arena, B_c, ne, g.E_dir_total, g.E_dir_alloc,
                                                       d_qk)
                    : fir_attn::FirSparseJetView<T>{};
    auto ha_sp = (n_dense > 0)
                     ? fir_attn::make_fir_sparse_jet<T>(arena, B_c, ne, g.E_dir_total,
                                                        g.E_dir_alloc, d_a)
                     : fir_attn::FirSparseJetView<T>{};

    std::size_t d_idx = 0;
    for (std::size_t t = 0; t < cfg_.num_layers; ++t) {
      DeviceJetView<T> g_in_5p = (t == 0) ? g0_5p : g_cur_5p;
      const std::size_t n_mlp = lay_.mlp[t].size();
      if (n_mlp == 0 && t == 0) {
        cuda_copy_jet<T>(ctx, g0_5p, g_cur_5p);
      } else if (n_mlp > 0) {
        DeviceArenaScope mlp_scope(arena);
        DeviceJetView<T> z = g_in_5p;
        for (std::size_t p = 0; p < n_mlp; ++p) {
          const auto& mr = lay_.mlp[t][p];
          DeviceJetView<T> zn = make_device_arena_jet<T>(arena, B_c, 3, ne, mr.out_dim);
          if (p + 1 < n_mlp) {
            cuda_linear_jet<T>(ctx, z, ConstDeviceMatrixView<T>(P + mr.off_w, mr.in_dim, mr.out_dim),
                               P + mr.off_b, zn);
            DeviceJetView<T> zt = make_device_arena_jet<T>(arena, B_c, 3, ne, mr.out_dim);
            cuda_tanh_jet<T>(ctx, zn, zt);
            z = zt;
          } else {
            cuda_linear_jet<T>(ctx, z, ConstDeviceMatrixView<T>(P + mr.off_w, mr.in_dim, mr.out_dim),
                               nullptr, zn);
            DeviceJetView<T> g_pre_5p = cfg_.use_layer_norm
                                            ? make_device_arena_jet<T>(arena, B_c, 3, ne, d_g)
                                            : g_cur_5p;
            const T* gs_ptr = (t > 0) ? (P + lay_.g0_scale[t - 1].off) : nullptr;
            tanh_res_g0_5p_jet_kernel<T>
                <<<static_cast<unsigned int>((B_c * ne * d_g + 255) / 256), 256, 0,
                   ctx.stream()>>>(B_c, ne, d_g, g_in_5p, zn, P + mr.off_b, g0_5p, gs_ptr,
                                   g_pre_5p);
            if (cfg_.use_layer_norm) {
              cuda_rmsnorm_jet<T>(ctx, g_pre_5p, P + lay_.norm_g[t].off, fir_math::kRmsNormEps,
                                  g_cur_5p);
            }
          }
        }
      }

      if (t == 0) {
        const auto& a0 = lay_.attn_l0;
        blas::gemm<T>(ctx, g_cur_5p.stacked_matrix(),
                      ConstDeviceMatrixView<T>(P + a0.q_w.off_w, d_g, d_qk), Q_5p.stacked_matrix(),
                      inv_sqrt_qk, T(0));
        cuda_linear_jet<T>(ctx, g_cur_5p, ConstDeviceMatrixView<T>(P + a0.k_w.off_w, d_g, d_qk),
                           nullptr, K_5p);
        cuda_linear_jet<T>(ctx, g_cur_5p, ConstDeviceMatrixView<T>(P + a0.v_w.off_w, d_g, d_a),
                           nullptr, V_5p);
        fir_attn::launch_fir_attn_l0_jet_csr<T>(ctx, g, H, cfg_.qk_dim, cfg_.heads_dim, B_stride, 0,
                                                Q_5p, K_5p, V_5p, c_8p_u, b_8p_u, a_sparse);
        if (cfg_.use_layer_norm) {
          fir_attn::launch_sparse_rmsnorm_jet<T>(ctx, arena, g, a_sparse, P + lay_.norm_a0.off,
                                                 fir_math::kRmsNormEps, a_sparse);
        }
      } else if (d_idx < n_dense && lay_.dense_steps[d_idx] == t) {
        const auto& da = lay_.dense_attn[d_idx];
        fir_attn::launch_sparse_linear_jet<T>(
            ctx, a_sparse, ConstDeviceMatrixView<T>(P + da.q_w_a.off_w, d_a, d_qk), nullptr, Q_sp,
            inv_sqrt_qk, T(0));
        blas::gemm<T>(ctx, g_cur_5p.stacked_matrix(),
                      ConstDeviceMatrixView<T>(P + da.q_w.off_w, d_g, d_qk), Q_5p.stacked_matrix(),
                      inv_sqrt_qk, T(0));
        fir_attn::launch_add_5p_to_sparse_jet<T>(ctx, Q_5p, Q_sp);
        cuda_linear_jet<T>(ctx, g_cur_5p, ConstDeviceMatrixView<T>(P + da.k_w.off_w, d_g, d_qk),
                           nullptr, K_5p);
        cuda_linear_jet<T>(ctx, g_cur_5p, ConstDeviceMatrixView<T>(P + da.v_w.off_w, d_g, d_a),
                           nullptr, V_5p);
        fir_attn::launch_fir_dense_attn_jet_csr<T>(
            ctx, arena, g, H, cfg_.qk_dim, cfg_.heads_dim, B_stride, (1 + d_idx) * H, Q_sp, K_5p,
            V_5p, c_8p_u, b_8p_u, a_sparse);

        const auto& dm = lay_.dense_mlp[d_idx];
        fir_attn::launch_sparse_linear_jet<T>(
            ctx, a_sparse, ConstDeviceMatrixView<T>(P + dm.w_aa.off_w, d_a, d_a), nullptr, ha_sp);
        cuda_linear_jet<T>(ctx, g_cur_5p, ConstDeviceMatrixView<T>(P + dm.w_ga.off_w, d_g, d_a),
                           nullptr, hg_5p);
        fir_attn::launch_sparse_tanh_res_jet<T>(ctx, g, hg_5p, ha_sp, P + dm.off_b_a, a_sparse);
        if (cfg_.use_layer_norm) {
          fir_attn::launch_sparse_rmsnorm_jet<T>(ctx, arena, g, a_sparse,
                                                 P + lay_.dense_norm_a[d_idx].off,
                                                 fir_math::kRmsNormEps, a_sparse);
        }
        ++d_idx;
      }
    }
  }

  // Orbitals + Envelopes + Sparse-Row Low-Rank Slater Jet
  {
    DeviceArenaScope sl_scope(arena);
    const std::size_t M_mats = B_c * K_det;
    const std::size_t n_ch = lay_.active_spin_counts.size();
    T* a1e_val = arena.alloc<T>(M_mats * ne * ne);
    T* a1e_grad = arena.alloc<T>(M_mats * ne * 3 * ne);
    T* a1e_lap = arena.alloc<T>(M_mats * ne * ne);
    auto plr_sparse = fir_attn::make_fir_sparse_jet<T>(arena, B_c, ne, g.E_dir_total, g.E_dir_alloc,
                                                       k_tot * rank);
    {
      ScopedHighPrecisionMatmul hp_guard(ctx);
      const bool fast_env_1e = (lay_.env_1e_spec.cfg.kind == net::EnvelopeKind::kIsotropic ||
                                lay_.env_1e_spec.cfg.kind == net::EnvelopeKind::kNull);
      for (std::size_t ch = 0; ch < n_ch; ++ch) {
        const std::size_t ns = lay_.active_spin_counts[ch];
        const std::size_t s0 = lay_.active_spin_offsets[ch];
        const std::size_t m1 = k_tot * ne;
        const std::size_t mr = k_tot * rank;
        const std::size_t m1_act = K_det * ne;

        {
          DeviceArenaScope e1_scope(arena);
          DeviceJetView<T> g_ch_5p = make_device_arena_jet<T>(arena, B_c * ns, 3, 1, d_g);
          gather_spin_5p_jet_kernel<T>
              <<<static_cast<unsigned int>((B_c * ns * d_g + 255) / 256), 256, 0, ctx.stream()>>>(
                  B_c, ne, ns, s0, d_g, g_cur_5p, g_ch_5p);
          const auto& o1_ref = lay_.orbital_1e[ch];
          if (fast_env_1e) {
            DeviceJetView<T> orb1e_5p = make_device_arena_jet<T>(arena, B_c * ns, 3, 1, m1_act);
            cuda_linear_jet<T>(
                ctx, g_ch_5p,
                ConstDeviceMatrixView<T>(P + o1_ref.off_w + k_start * ne, d_g, m1_act, m1),
                o1_ref.has_bias ? (P + o1_ref.off_b + k_start * ne) : nullptr, orb1e_5p);
            fir_nbr::launch_fir_fuse_iso_env_1e_5p_scatter<T>(
                ctx, B_c, ne, s0, lay_.env_1e_spec, ch, k_tot, k_start, K_det,
                cfg_.envelope_cutoff, P, rae_loc_5p, orb1e_5p, a1e_val, a1e_grad, a1e_lap);
          } else {
            DeviceJetView<T> orb1e_5p = make_device_arena_jet<T>(arena, B_c * ns, 3, 1, m1);
            cuda_linear_jet<T>(ctx, g_ch_5p, ConstDeviceMatrixView<T>(P + o1_ref.off_w, d_g, m1),
                               o1_ref.has_bias ? (P + o1_ref.off_b) : nullptr, orb1e_5p);
            DeviceJetView<T> env1e_5p = make_device_arena_jet<T>(arena, B_c * ns, 3, 1, m1);
            fir_nbr::eval_fir_envelope_5p_jet<T>(ctx, arena, B_c, ne, s0, lay_.env_1e_spec, ch,
                                                 cfg_.envelope_cutoff, P, ae_loc_5p, rae_loc_5p,
                                                 env1e_5p);
            fir_slater::fuse_env_1e_5p_scatter_active_kernel<T>
                <<<static_cast<unsigned int>((B_c * ns * K_det * ne + 255) / 256), 256, 0,
                   ctx.stream()>>>(B_c, ne, ns, s0, k_tot, k_start, K_det, orb1e_5p, env1e_5p,
                                   a1e_val, a1e_grad, a1e_lap);
          }
        }

        {
          DeviceArenaScope lr_scope(arena);
          DeviceJetView<T> envlr_5p = make_device_arena_jet<T>(arena, B_c * ns, 3, 1, mr);
          fir_nbr::eval_fir_envelope_5p_jet<T>(ctx, arena, B_c, ne, s0, lay_.env_lr_spec, ch,
                                               cfg_.envelope_cutoff, P, ae_loc_5p, rae_loc_5p,
                                               envlr_5p);
          fir_attn::launch_project_and_fuse_orbital_lr_sparse<T>(
              ctx, arena, g, s0, ns, (n_ch == 1 && ns == ne && s0 == 0), a_sparse,
              ConstDeviceMatrixView<T>(P + lay_.orbital_lr[ch].off_w, d_a, mr), envlr_5p,
              plr_sparse);
        }
      }
    }

    fir_slater::launch_fir_lowrank_slogdet_jet_sparse<T>(
        ctx, arena, g, K_det, k_start, k_tot, rank, s_scale, a1e_val, a1e_grad, a1e_lap,
        plr_sparse, P + lay_.off_lowrank_v, d_sign_c, d_log_abs_c, d_grad_c, d_lap_c);
  }

  // Three-Term Post-Determinant Jastrow Forward-Laplacian Jets
  const auto jp = detail::GpuJastrowParams::from_spec(lay_.jas_spec);
  if (jp.enabled && ne >= 2) {
    detail::cuda_eval_jastrow_jet_accum_batch<T>(ctx, B_c, jp, P, d_R_c, d_metric_c, d_log_abs_c,
                                                 d_grad_c, d_lap_c);
  }
  if (lay_.nj.enabled) {
    fir_jas::launch_fir_nj_jet_accum_csr<T>(ctx, arena, g, cfg_, lay_, P, d_R_c, d_spins_.data(),
                                            d_metric_c, pair_rbf_8p_u, g_cur_5p, d_log_abs_c,
                                            d_grad_c, d_lap_c);
  }
  if (lay_.reg.enabled) {
    fir_jas::launch_fir_reg_jastrow_jet_accum<T>(ctx, arena, g, cfg_, lay_, P, d_spins_.data(),
                                                 g_cur_5p, a_sparse, d_log_abs_c, d_grad_c,
                                                 d_lap_c);
  }
}

template <typename T>
void GpuFirNodusFormer<T>::eval_jet_batch(CudaContext& ctx,
                                          std::size_t B,
                                          const T* d_R,
                                          T* d_sign,
                                          T* d_log_abs,
                                          T* d_grad_r,
                                          T* d_lap_r,
                                          const T* d_metric_chol_LT) const {
  ctx.bind_device();
  if (B == 0) return;
  if (d_lap_r == nullptr) {
    eval_val_grad_batch(ctx, B, d_R, d_sign, d_log_abs, d_grad_r, d_metric_chol_LT);
    return;
  }
  const std::size_t D = sys_.coord_dim();
  const std::size_t ne = sys_.num_electrons();
  const unsigned mode = d_metric_chol_LT ? 1u : 0u;
  this->walker_chunks(ctx, B, this->jet_chunk_size(), this->Jet, mode,
                      [&](std::size_t b0, std::size_t B_c) {
                        eval_jet_chunk(ctx, B_c, d_R + b0 * D, d_sign ? (d_sign + b0) : nullptr,
                                       d_log_abs ? (d_log_abs + b0) : nullptr,
                                       d_grad_r ? (d_grad_r + b0 * D) : nullptr, d_lap_r + b0,
                                       d_metric_chol_LT ? (d_metric_chol_LT + b0 * ne * 9) : nullptr);
                      });
}

// =============================================================================
// 4. Reverse-Mode Parameter VJP + P-SPRING `O` + Bit-Consistent Sparse KFAC
// =============================================================================

template <typename T>
void GpuFirNodusFormer<T>::eval_param_grad_chunk(CudaContext& ctx,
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
  if (B_c == 0) return;

  DeviceArena& arena = ctx.arena();
  DeviceArenaScope scope(arena);

  const std::size_t ne = sys_.num_electrons();
  const std::size_t na = sys_.num_atoms();
  const std::size_t d_in = lay_.feat_spec.d1_in + 1;
  const std::size_t d_atom = lay_.feat_spec.cfg.zora_features ? 8 : 4;
  const std::size_t d_g = cfg_.embed_dim;
  const std::size_t d_a = lay_.many_body_dim;
  const std::size_t H = cfg_.num_heads;
  const std::size_t d_qk = H * cfg_.qk_dim;
  const std::size_t k_tot = lay_.k_tot;
  const std::size_t K_det = cfg_.determinants;
  const std::size_t s_idx = (this->active_state() < lay_.num_states) ? this->active_state() : 0;
  const std::size_t k_start = s_idx * K_det;
  const double s_scale = (s_idx < cfg_.state_scale.size()) ? cfg_.state_scale[s_idx] : 0.0;
  const std::size_t rank = cfg_.lowrank_rank;
  const std::size_t n_dense = lay_.dense_steps.size();
  const T inv_sqrt_qk = static_cast<T>(1.0 / std::sqrt(static_cast<double>(cfg_.qk_dim)));
  const T* P = d_params_.data();
  const T* z_ptr = d_z_scales_.empty() ? nullptr : d_z_scales_.data();

  const bool has_caller_spring = !d_spring_O_c.empty();
  const bool unit_seed_kfac_only = (!has_caller_spring && kfac_stats != nullptr);
  const bool use_unit_seed = has_caller_spring || unit_seed_kfac_only;
  const T* slater_weights = use_unit_seed ? nullptr : d_weights_c;
  const T* linear_walker_weights = unit_seed_kfac_only ? d_weights_c : nullptr;
  T* eff_grad_acc = has_caller_spring ? nullptr : d_grad_params_acc;
  DeviceMatrixView<T> spring_buf = d_spring_O_c;
  const bool need_any_vjp = (d_grad_params_acc != nullptr) || has_caller_spring || (kfac_stats != nullptr);

  if (has_caller_spring) {
    FERMINET_CUDA_CHECK(cudaMemset2DAsync(spring_buf.data(), spring_buf.ld() * sizeof(T), 0,
                                          spring_buf.cols() * sizeof(T), spring_buf.rows(),
                                          ctx.stream()));
  }

  const bool need_sep_jas = lay_.nj.enabled && !lay_.share_ee_jastrow_graph;
  const unsigned vjp_m = this->vjp_mode(kfac_stats, d_spring_O_c, d_grad_params_acc);
  const bool probe_wc = (this->walker_bytes_[this->Vjp][vjp_m] == 0 && B_c == 1);
  auto g = fir_nbr::build_exact_csr_graphs<T>(
      ctx, arena, B_c, ne, na, ee_nbr_cap_, ee_upair_cap_, en_nbr_cap_, jas_upair_cap_,
      cfg_.ee_cutoff, cfg_.en_cutoff, lay_.effective_jastrow_cutoff, need_sep_jas, d_R_c,
      d_atoms_.data(), probe_wc);

  const bool need_ae_vec = (lay_.env_1e_spec.cfg.kind == net::EnvelopeKind::kDiagonal ||
                            lay_.env_1e_spec.cfg.kind == net::EnvelopeKind::kFull ||
                            lay_.env_lr_spec.cfg.kind == net::EnvelopeKind::kDiagonal ||
                            lay_.env_lr_spec.cfg.kind == net::EnvelopeKind::kFull);
  T* d_ae = (na > 0 && need_ae_vec) ? arena.alloc<T>(B_c * ne * na * 3) : nullptr;
  T* d_r_ae = (na > 0) ? arena.alloc<T>(B_c * ne * na) : nullptr;
  if (na > 0) {
    fir_nbr::build_raw_ae_kernel<T>
        <<<static_cast<unsigned int>((B_c * ne * na + 255) / 256), 256, 0, ctx.stream()>>>(
            B_c, ne, na, d_R_c, d_atoms_.data(), d_ae, d_r_ae);
  }

  // Active-edge unordered pair RBFs + cutoff `c_val_u` + single fused `B_u_all`
  const std::size_t B_stride = (1 + n_dense) * H;
  T* pair_f_ee_u =
      (g.E_u_alloc > 0) ? arena.alloc<T>(g.E_u_alloc * fir_math::kPairFeatDim) : nullptr;
  T* c_val_ee_u = (g.E_u_alloc > 0) ? arena.alloc<T>(g.E_u_alloc) : nullptr;
  T* B_u_all = (g.E_u_alloc > 0) ? arena.alloc<T>(g.E_u_alloc * B_stride) : nullptr;
  if (g.E_u_total > 0) {
    fir_nbr::build_active_upair_rbf_csr_kernel<T>
        <<<static_cast<unsigned int>((g.E_u_total * fir_math::kPairFeatDim + 255) / 256), 256, 0,
           ctx.stream()>>>(g.E_u_total, ne, static_cast<T>(cfg_.ee_cutoff), d_R_c, d_spins_.data(),
                           g.ee_upair_w, g.ee_upair_ab, pair_f_ee_u, nullptr, c_val_ee_u);
    DeviceArenaScope pw_scope(arena);
    ScopedHighPrecisionMatmul pw_hp(ctx);
    T* W_cat = fir_attn::build_pair_w_cat<T>(ctx, arena, lay_, H, P);
    blas::gemm<T>(ctx, ConstDeviceMatrixView<T>(pair_f_ee_u, g.E_u_total, fir_math::kPairFeatDim),
                  ConstDeviceMatrixView<T>(W_cat, fir_math::kPairFeatDim, B_stride),
                  DeviceMatrixView<T>(B_u_all, g.E_u_total, B_stride));
  }

  T* pair_f_jas_u = pair_f_ee_u;
  if (need_sep_jas && g.E_jas_u_alloc > 0) {
    pair_f_jas_u = arena.alloc<T>(g.E_jas_u_alloc * fir_math::kPairFeatDim);
    if (g.E_jas_u_total > 0) {
      fir_nbr::build_active_upair_rbf_csr_kernel<T>
          <<<static_cast<unsigned int>((g.E_jas_u_total * fir_math::kPairFeatDim + 255) / 256),
             256, 0, ctx.stream()>>>(g.E_jas_u_total, ne,
                                     static_cast<T>(lay_.effective_jastrow_cutoff), d_R_c,
                                     d_spins_.data(), g.jas_upair_w, g.jas_upair_ab, pair_f_jas_u,
                                     nullptr, nullptr);
    }
  }

  // 1e input features & embedding `g0` (saved for `embed` VJP + KFAC)
  T* f_en_val = (g.has_en_cutoff && g.E_en_alloc > 0) ? arena.alloc<T>(g.E_en_alloc * d_atom) : nullptr;
  DeviceMatrixView<T> feat_dense =
      g.has_en_cutoff ? DeviceMatrixView<T>{} : make_device_arena_matrix<T>(arena, B_c * ne, d_in);
  DeviceMatrixView<T> g0 = make_device_arena_matrix<T>(arena, B_c * ne, d_g);
  if (g.has_en_cutoff) {
    if (g.E_en_total > 0) {
      fir_nbr::eval_en_feat_csr_kernel<T>
          <<<static_cast<unsigned int>((g.E_en_total + 255) / 256), 256, 0, ctx.stream()>>>(
              g.E_en_total, lay_.feat_spec.cfg.rescale_inputs, lay_.feat_spec.cfg.zora_features,
              static_cast<T>(cfg_.en_cutoff), d_R_c, d_atoms_.data(), z_ptr, nullptr, g.en_edge_bi,
              g.en_col_idx, f_en_val, nullptr, nullptr);
    }
    fir_nbr::sparse_embed_primal_csr_kernel<T>
        <<<static_cast<unsigned int>((B_c * ne * d_g + 255) / 256), 256, 0, ctx.stream()>>>(
            B_c, ne, d_atom, lay_.feat_spec.d1_in, d_g, d_spins_.data(), g.en_row_ptr, g.en_col_idx,
            f_en_val, P + lay_.embed.off_w, g0.data());
  } else {
    fir_nbr::build_dense_1e_feat_primal_kernel<T>
        <<<static_cast<unsigned int>((B_c * ne + 255) / 256), 256, 0, ctx.stream()>>>(
            B_c, ne, na, lay_.feat_spec.cfg.rescale_inputs, lay_.feat_spec.cfg.zora_features,
            d_R_c, d_atoms_.data(), d_spins_.data(), z_ptr, feat_dense.data());
    blas::gemm<T>(ctx, feat_dense, ConstDeviceMatrixView<T>(P + lay_.embed.off_w, d_in, d_g), g0);
  }

  // Forward Backbone saving all activations for reverse VJP + KFAC
  const std::size_t L = cfg_.num_layers;
  std::vector<std::vector<DeviceMatrixView<T>>> mlp_y(L);
  std::vector<DeviceMatrixView<T>> g_prenorm(L), g_post(L);

  DeviceMatrixView<T> q0 = make_device_arena_matrix<T>(arena, B_c * ne, d_qk);
  DeviceMatrixView<T> k0 = make_device_arena_matrix<T>(arena, B_c * ne, d_qk);
  DeviceMatrixView<T> v0 = make_device_arena_matrix<T>(arena, B_c * ne, d_a);
  T* alpha_self0 = arena.alloc<T>(B_c * ne * H);
  T* alpha_edge0 = (g.E_dir_alloc > 0) ? arena.alloc<T>(g.E_dir_alloc * H) : nullptr;
  DeviceMatrixView<T> a0_prenorm = make_device_arena_matrix<T>(arena, B_c * ne, d_a);

  std::vector<DeviceMatrixView<T>> da_in(n_dense), dq_mat(n_dense), dk_mat(n_dense), dv_mat(n_dense);
  std::vector<T*> d_alpha_self(n_dense, nullptr), d_alpha_edge(n_dense, nullptr);
  std::vector<DeviceMatrixView<T>> da_after_attn(n_dense), dm_tanh(n_dense), da_prenorm(n_dense);

  DeviceMatrixView<T> a_cur = make_device_arena_matrix<T>(arena, B_c * ne, d_a);
  DeviceMatrixView<T> tmp_a = make_device_arena_matrix<T>(arena, B_c * ne, d_a);
  const unsigned int rn_blks = static_cast<unsigned int>((B_c * ne * 32 + 127) / 128);

  std::size_t d_idx = 0;
  for (std::size_t t = 0; t < L; ++t) {
    DeviceMatrixView<T> g_in = (t == 0) ? g0 : g_post[t - 1];
    const std::size_t n_mlp = lay_.mlp[t].size();
    mlp_y[t].resize(n_mlp);
    g_prenorm[t] = make_device_arena_matrix<T>(arena, B_c * ne, d_g);
    g_post[t] = cfg_.use_layer_norm ? make_device_arena_matrix<T>(arena, B_c * ne, d_g) : g_prenorm[t];

    if (n_mlp == 0) {
      FERMINET_CUDA_CHECK(cudaMemcpyAsync(g_post[t].data(), g_in.data(), g_in.size() * sizeof(T),
                                          cudaMemcpyDeviceToDevice, ctx.stream()));
    } else {
      DeviceMatrixView<T> z = g_in;
      for (std::size_t p = 0; p < n_mlp; ++p) {
        const auto& mr = lay_.mlp[t][p];
        mlp_y[t][p] = make_device_arena_matrix<T>(arena, B_c * ne, mr.out_dim);
        blas::gemm<T>(ctx, z, ConstDeviceMatrixView<T>(P + mr.off_w, mr.in_dim, mr.out_dim),
                      mlp_y[t][p]);
        if (p + 1 < n_mlp) {
          fir_jas::tanh_add_bias_kernel<T>
              <<<static_cast<unsigned int>((mlp_y[t][p].size() + 255) / 256), 256, 0,
                 ctx.stream()>>>(B_c * ne, mr.out_dim, P + mr.off_b, mlp_y[t][p].data());
          z = mlp_y[t][p];
        } else {
          const T* gs_ptr = (t > 0) ? (P + lay_.g0_scale[t - 1].off) : nullptr;
          const T* ns_ptr = cfg_.use_layer_norm ? (P + lay_.norm_g[t].off) : nullptr;
          fused_tanh_res_g0_rmsnorm_primal_warp_kernel<T><<<rn_blks, 128, 0, ctx.stream()>>>(
              g_in.data(), mlp_y[t][p].data(), P + mr.off_b, g0.data(), gs_ptr, ns_ptr,
              mlp_y[t][p].data(), g_prenorm[t].data(), g_post[t].data(), B_c * ne, d_g);
        }
      }
    }

    if (t == 0) {
      const auto& a0 = lay_.attn_l0;
      blas::gemm<T>(ctx, g_post[0], ConstDeviceMatrixView<T>(P + a0.q_w.off_w, d_g, d_qk), q0,
                    inv_sqrt_qk, T(0));
      blas::gemm<T>(ctx, g_post[0], ConstDeviceMatrixView<T>(P + a0.k_w.off_w, d_g, d_qk), k0);
      blas::gemm<T>(ctx, g_post[0], ConstDeviceMatrixView<T>(P + a0.v_w.off_w, d_g, d_a), v0);
      fir_attn::launch_fir_attn_primal_csr<T>(
          ctx, g, H, cfg_.qk_dim, cfg_.heads_dim, B_stride, 0, false, q0.data(), k0.data(),
          v0.data(), B_u_all, c_val_ee_u, a0_prenorm.data(), alpha_self0, alpha_edge0, nullptr);
      if (cfg_.use_layer_norm) {
        rmsnorm_primal_warp_kernel<T><<<rn_blks, 128, 0, ctx.stream()>>>(
            a0_prenorm.data(), P + lay_.norm_a0.off, a_cur.data(), B_c * ne, d_a);
      } else {
        FERMINET_CUDA_CHECK(cudaMemcpyAsync(a_cur.data(), a0_prenorm.data(),
                                            a_cur.size() * sizeof(T), cudaMemcpyDeviceToDevice,
                                            ctx.stream()));
      }
    } else if (d_idx < n_dense && lay_.dense_steps[d_idx] == t) {
      const auto& da = lay_.dense_attn[d_idx];
      da_in[d_idx] = make_device_arena_matrix<T>(arena, B_c * ne, d_a);
      FERMINET_CUDA_CHECK(cudaMemcpyAsync(da_in[d_idx].data(), a_cur.data(),
                                          a_cur.size() * sizeof(T), cudaMemcpyDeviceToDevice,
                                          ctx.stream()));
      dq_mat[d_idx] = make_device_arena_matrix<T>(arena, B_c * ne, d_qk);
      dk_mat[d_idx] = make_device_arena_matrix<T>(arena, B_c * ne, d_qk);
      dv_mat[d_idx] = make_device_arena_matrix<T>(arena, B_c * ne, d_a);
      d_alpha_self[d_idx] = arena.alloc<T>(B_c * ne * H);
      d_alpha_edge[d_idx] = (g.E_dir_alloc > 0) ? arena.alloc<T>(g.E_dir_alloc * H) : nullptr;
      da_after_attn[d_idx] = make_device_arena_matrix<T>(arena, B_c * ne, d_a);
      dm_tanh[d_idx] = make_device_arena_matrix<T>(arena, B_c * ne, d_a);
      da_prenorm[d_idx] = make_device_arena_matrix<T>(arena, B_c * ne, d_a);

      blas::gemm<T>(ctx, g_post[t], ConstDeviceMatrixView<T>(P + da.q_w.off_w, d_g, d_qk),
                    dq_mat[d_idx], inv_sqrt_qk, T(0));
      blas::gemm<T>(ctx, da_in[d_idx], ConstDeviceMatrixView<T>(P + da.q_w_a.off_w, d_a, d_qk),
                    dq_mat[d_idx], inv_sqrt_qk, T(1));
      blas::gemm<T>(ctx, g_post[t], ConstDeviceMatrixView<T>(P + da.k_w.off_w, d_g, d_qk),
                    dk_mat[d_idx]);
      blas::gemm<T>(ctx, g_post[t], ConstDeviceMatrixView<T>(P + da.v_w.off_w, d_g, d_a),
                    dv_mat[d_idx]);
      FERMINET_CUDA_CHECK(cudaMemcpyAsync(da_after_attn[d_idx].data(), da_in[d_idx].data(),
                                          a_cur.size() * sizeof(T), cudaMemcpyDeviceToDevice,
                                          ctx.stream()));
      fir_attn::launch_fir_attn_primal_csr<T>(
          ctx, g, H, cfg_.qk_dim, cfg_.heads_dim, B_stride, (1 + d_idx) * H, true,
          dq_mat[d_idx].data(), dk_mat[d_idx].data(), dv_mat[d_idx].data(), B_u_all, c_val_ee_u,
          da_after_attn[d_idx].data(), d_alpha_self[d_idx], d_alpha_edge[d_idx], nullptr);

      const auto& dm = lay_.dense_mlp[d_idx];
      blas::gemm<T>(ctx, g_post[t], ConstDeviceMatrixView<T>(P + dm.w_ga.off_w, d_g, d_a), tmp_a);
      blas::gemm<T>(ctx, da_after_attn[d_idx], ConstDeviceMatrixView<T>(P + dm.w_aa.off_w, d_a, d_a),
                    tmp_a, T(1), T(1));
      const T* ns_a = cfg_.use_layer_norm ? (P + lay_.dense_norm_a[d_idx].off) : nullptr;
      fused_tanh_res_g0_rmsnorm_primal_warp_kernel<T><<<rn_blks, 128, 0, ctx.stream()>>>(
          da_after_attn[d_idx].data(), tmp_a.data(), P + dm.off_b_a, nullptr, nullptr, ns_a,
          dm_tanh[d_idx].data(), da_prenorm[d_idx].data(), a_cur.data(), B_c * ne, d_a);
      ++d_idx;
    }
  }
  DeviceMatrixView<T> g_final = g_post[L - 1];

  // Active-state orbitals, low-rank Slater LU+inv, and Three-Term Jastrow forward+VJP
  const std::size_t n_ch = lay_.active_spin_counts.size();
  const std::size_t M_mats = B_c * K_det;
  DeviceMatrixView<T> dg_cur = make_device_arena_matrix<T>(arena, B_c * ne, d_g);
  DeviceMatrixView<T> da_cur = make_device_arena_matrix<T>(arena, B_c * ne, d_a);
  if (need_any_vjp) {
    FERMINET_CUDA_CHECK(cudaMemsetAsync(dg_cur.data(), 0, dg_cur.size() * sizeof(T), ctx.stream()));
    FERMINET_CUDA_CHECK(cudaMemsetAsync(da_cur.data(), 0, da_cur.size() * sizeof(T), ctx.stream()));
  }

  {
    ScopedHighPrecisionMatmul hp_guard(ctx);
    DeviceArenaScope sl_scope(arena);
    std::vector<DeviceMatrixView<T>> g_ch_v(n_ch), a_ch_v(n_ch), o1_pre_env(n_ch), olr_lin(n_ch);
    std::vector<DeviceMatrixView<T>> env1_saved(n_ch), envr_saved(n_ch);
    const bool iso_lr = (lay_.env_lr_spec.cfg.kind == net::EnvelopeKind::kIsotropic);
    const bool iso_1e = (lay_.env_1e_spec.cfg.kind == net::EnvelopeKind::kIsotropic);
    const bool single_state = (k_tot == K_det && k_start == 0);
    const bool fast_lr_fuse =
        single_state && (iso_lr || lay_.env_lr_spec.cfg.kind == net::EnvelopeKind::kNull);
    const bool fast_1e_fuse =
        single_state && (iso_1e || lay_.env_1e_spec.cfg.kind == net::EnvelopeKind::kNull);
    const T* v_act = P + lay_.off_lowrank_v + k_start * rank * ne;
    T* full_A = arena.alloc<T>(M_mats * ne * ne);
    T* plr = arena.alloc<T>(M_mats * ne * rank);
    for (std::size_t ch = 0; ch < n_ch; ++ch) {
      const std::size_t ns = lay_.active_spin_counts[ch];
      const std::size_t s0 = lay_.active_spin_offsets[ch];
      const std::size_t m1 = k_tot * ne;
      const std::size_t mr = k_tot * rank;

      a_ch_v[ch] = make_device_arena_matrix<T>(arena, B_c * ns, d_a);
      fir_slater::gather_spin_rows_kernel<T>
          <<<static_cast<unsigned int>((a_ch_v[ch].size() + 255) / 256), 256, 0, ctx.stream()>>>(
              B_c, ne, ns, s0, d_a, a_cur.data(), a_ch_v[ch].data());
      olr_lin[ch] = make_device_arena_matrix<T>(arena, B_c * ns, mr);
      const auto& olr_ref = lay_.orbital_lr[ch];
      blas::gemm<T>(ctx, a_ch_v[ch], ConstDeviceMatrixView<T>(P + olr_ref.off_w, d_a, mr),
                    olr_lin[ch]);
      if (iso_lr) envr_saved[ch] = make_device_arena_matrix<T>(arena, B_c * ns, mr);
      if (fast_lr_fuse) {
        fir_nbr::launch_fir_iso_env_plr_primal<T>(
            ctx, B_c, ne, s0, lay_.env_lr_spec, ch, k_tot, 0, K_det, rank, mr,
            cfg_.envelope_cutoff, P, d_r_ae, olr_lin[ch].data(),
            envr_saved[ch].empty() ? nullptr : envr_saved[ch].data(), plr);
      } else {
        DeviceArenaScope er_tmp(arena);
        DeviceMatrixView<T> envr =
            iso_lr ? envr_saved[ch] : make_device_arena_matrix<T>(arena, B_c * ns, mr);
        fir_nbr::eval_fir_envelope_primal<T>(ctx, arena, B_c, ne, s0, lay_.env_lr_spec, ch,
                                             cfg_.envelope_cutoff, P, d_ae, d_r_ae, envr);
        fir_slater::scatter_orb_env_slice_kernel<T>
            <<<static_cast<unsigned int>((B_c * ns * mr + 255) / 256), 256, 0, ctx.stream()>>>(
                B_c, ne, ns, s0, k_tot, k_start, K_det, rank, olr_lin[ch].data(), nullptr,
                envr.data(), nullptr, plr);
      }

      g_ch_v[ch] = make_device_arena_matrix<T>(arena, B_c * ns, d_g);
      fir_slater::gather_spin_rows_kernel<T>
          <<<static_cast<unsigned int>((g_ch_v[ch].size() + 255) / 256), 256, 0, ctx.stream()>>>(
              B_c, ne, ns, s0, d_g, g_final.data(), g_ch_v[ch].data());
      o1_pre_env[ch] = make_device_arena_matrix<T>(arena, B_c * ns, m1);
      const auto& o1_ref = lay_.orbital_1e[ch];
      blas::gemm<T>(ctx, g_ch_v[ch], ConstDeviceMatrixView<T>(P + o1_ref.off_w, d_g, m1),
                    o1_pre_env[ch]);
      if (iso_1e) env1_saved[ch] = make_device_arena_matrix<T>(arena, B_c * ns, m1);
      if (fast_1e_fuse) {
        fir_nbr::launch_fir_iso_env_1e_and_lowrank_A_primal<T>(
            ctx, B_c, ne, s0, lay_.env_1e_spec, ch, k_tot, 0, K_det, rank, m1,
            cfg_.envelope_cutoff, P, o1_ref.has_bias ? (P + o1_ref.off_b) : nullptr, d_r_ae,
            o1_pre_env[ch].data(), plr, v_act, o1_pre_env[ch].data(),
            env1_saved[ch].empty() ? nullptr : env1_saved[ch].data(), full_A);
      } else {
        DeviceArenaScope e1_tmp(arena);
        DeviceMatrixView<T> env1 =
            iso_1e ? env1_saved[ch] : make_device_arena_matrix<T>(arena, B_c * ns, m1);
        fir_nbr::eval_fir_envelope_primal<T>(ctx, arena, B_c, ne, s0, lay_.env_1e_spec, ch,
                                             cfg_.envelope_cutoff, P, d_ae, d_r_ae, env1);
        fir_slater::scatter_orb_env_slice_kernel<T>
            <<<static_cast<unsigned int>((B_c * ns * m1 + 255) / 256), 256, 0, ctx.stream()>>>(
                B_c, ne, ns, s0, k_tot, k_start, K_det, ne, o1_pre_env[ch].data(),
                o1_ref.has_bias ? (P + o1_ref.off_b) : nullptr, env1.data(), o1_pre_env[ch].data(),
                full_A);
      }
    }

    if (!fast_1e_fuse) {
      fir_slater::assemble_lowrank_A_kernel<T>
          <<<static_cast<unsigned int>((M_mats * ne * ne + 255) / 256), 256, 0, ctx.stream()>>>(
              B_c, K_det, ne, rank, plr, v_act, full_A);
    }

    double* signs_k = arena.alloc<double>(M_mats);
    double* logdets_k = arena.alloc<double>(M_mats);
    double* det_weights = need_any_vjp ? arena.alloc<double>(M_mats) : nullptr;
    T* ainv = need_any_vjp ? arena.alloc<T>(M_mats * ne * ne) : nullptr;
    fir_slater::launch_fir_slogdet_and_inv<T>(ctx, arena, M_mats, ne, full_A, signs_k, logdets_k,
                                              ainv);

    // Three-term Jastrows (forward + VJP + KFAC)
    const auto jp = detail::GpuJastrowParams::from_spec(lay_.jas_spec);
    T* j_simple = (jp.enabled && ne >= 2) ? arena.alloc<T>(B_c) : nullptr;
    if (j_simple != nullptr) {
      const T* simple_w = has_caller_spring ? nullptr : d_weights_c;
      fir_jas::launch_fir_simple_ee_primal_and_vjp<T>(
          ctx, arena, B_c, B_total, jp, P, d_R_c, j_simple, need_any_vjp, simple_w, eff_grad_acc,
          spring_buf, kfac_stats);
    }

    T* j_neural = lay_.nj.enabled ? arena.alloc<T>(B_c) : nullptr;
    fir_jas::FirNjVjpCache<T> nj_cache{};
    if (lay_.nj.enabled) {
      nj_cache = fir_jas::launch_fir_nj_csr_forward_for_vjp<T>(
          ctx, arena, g, cfg_, lay_, P, d_R_c, pair_f_jas_u, g_final, slater_weights, j_neural);
    }

    T* j_reg = lay_.reg.enabled ? arena.alloc<T>(B_c) : nullptr;
    fir_jas::FirRegVjpCache<T> reg_cache{};
    if (lay_.reg.enabled) {
      reg_cache = fir_jas::launch_fir_reg_forward_for_vjp<T>(
          ctx, arena, B_c, ne, cfg_, lay_, P, d_spins_.data(), g_final, a_cur, j_reg);
    }

    fir_slater::combine_logsumexp_primal_kernel<T>
        <<<static_cast<unsigned int>((B_c + 255) / 256), 256, 0, ctx.stream()>>>(
            B_c, K_det, s_scale, signs_k, logdets_k, j_simple, j_neural, j_reg, d_sign_c,
            d_log_abs_c, det_weights);

    if (!need_any_vjp) return;

    if (lay_.nj.enabled) {
      fir_jas::launch_fir_nj_csr_vjp_kfac<T>(ctx, arena, g, B_total, cfg_, lay_, P, g_final,
                                             nj_cache, dg_cur, eff_grad_acc, spring_buf, kfac_stats,
                                             linear_walker_weights);
    }
    if (lay_.reg.enabled) {
      fir_jas::launch_fir_reg_vjp_kfac<T>(ctx, arena, B_c, B_total, ne, cfg_, lay_, P,
                                          d_spins_.data(), g_final, a_cur, reg_cache,
                                          slater_weights, dg_cur, da_cur, eff_grad_acc, spring_buf,
                                          kfac_stats, linear_walker_weights);
    }

    // Slater `dA`, `dP`, `lowrank_v` VJP
    T* dA = arena.alloc<T>(M_mats * ne * ne);
    fir_slater::scale_ainv_T_to_dA_kernel<T>
        <<<static_cast<unsigned int>((M_mats * ne * ne + 255) / 256), 256, 0, ctx.stream()>>>(
            B_c, K_det, ne, det_weights, slater_weights, ainv, dA);
    T* dP = arena.alloc<T>(M_mats * ne * rank);
    fir_slater::lowrank_dP_kernel<T>
        <<<static_cast<unsigned int>((M_mats * ne * rank + 255) / 256), 256, 0, ctx.stream()>>>(
            B_c, K_det, ne, rank, dA, P + lay_.off_lowrank_v + k_start * rank * ne, dP);

    {
      DeviceArenaScope dv_scope(arena);
      const std::size_t rn = rank * ne;
      T* dV_act = arena.alloc<T>(M_mats * rn);
      blas::gemm_strided_batched<T>(
          ctx, blas::Transpose::kTrans, blas::Transpose::kNoTrans, rank, ne, ne, T(1), plr, rank,
          static_cast<long long>(ne * rank), dA, ne, static_cast<long long>(ne * ne), T(0), dV_act,
          ne, static_cast<long long>(rn), M_mats);
      const std::size_t sz_v = k_tot * rn;
      const T* dV_commit = dV_act;
      if (lay_.num_states > 1) {
        T* dV_full = arena.alloc<T>(B_c * sz_v);
        fir_slater::scatter_active_dV_kernel<T>
            <<<static_cast<unsigned int>((B_c * sz_v + 255) / 256), 256, 0, ctx.stream()>>>(
                B_c, k_tot, k_start, K_det, rn, dV_act, dV_full);
        dV_commit = dV_full;
      }
      detail::commit_per_walker_param_block<T>(ctx, B_c, B_total, dV_commit, lay_.off_lowrank_v,
                                               sz_v, linear_walker_weights, eff_grad_acc,
                                               spring_buf, kfac_stats, lay_.blk_lowrank_v);
    }

    // Orbital & Envelope VJPs (`orbital_1e`, `envelope_1e`, `orbital_lr`, `envelope_lr`)
    for (std::size_t ch = 0; ch < n_ch; ++ch) {
      const std::size_t ns = lay_.active_spin_counts[ch];
      const std::size_t s0 = lay_.active_spin_offsets[ch];
      const std::size_t m1 = k_tot * ne;
      const std::size_t mr = k_tot * rank;

      DeviceArenaScope ch_scope(arena);
      DeviceMatrixView<T> dY1 = make_device_arena_matrix<T>(arena, B_c * ns, m1);
      DeviceMatrixView<T> dX1 = make_device_arena_matrix<T>(arena, B_c * ns, m1);
      fir_slater::gather_dorb_channel_slice_kernel<T>
          <<<static_cast<unsigned int>((B_c * ns * m1 + 255) / 256), 256, 0, ctx.stream()>>>(
              B_c, ne, ns, s0, k_tot, k_start, K_det, ne, dA, dY1.data());
      fir_nbr::eval_fir_envelope_vjp<T>(ctx, arena, B_c, B_total, ne, s0, lay_.env_1e_spec, ch,
                                        cfg_.envelope_cutoff, P, d_ae, d_r_ae, o1_pre_env[ch], dY1,
                                        dX1, eff_grad_acc, spring_buf, kfac_stats,
                                        linear_walker_weights,
                                        env1_saved[ch].empty() ? nullptr : env1_saved[ch].data());
      DeviceMatrixView<T> dg_ch = make_device_arena_matrix<T>(arena, B_c * ns, d_g);
      const auto& o1_ref = lay_.orbital_1e[ch];
      detail::linear_vjp_chunked<T>(
          ctx, B_c, B_total, ns, g_ch_v[ch], ConstDeviceMatrixView<T>(P + o1_ref.off_w, d_g, m1),
          dX1, dg_ch,
          eff_grad_acc ? DeviceMatrixView<T>(eff_grad_acc + o1_ref.off_w, d_g, m1)
                       : DeviceMatrixView<T>{},
          (eff_grad_acc && o1_ref.has_bias) ? (eff_grad_acc + o1_ref.off_b) : nullptr, true, false,
          kfac_stats, o1_ref.blk_idx, o1_ref.has_bias, spring_buf, o1_ref.off_w,
          o1_ref.has_bias ? o1_ref.off_b : 0, linear_walker_weights);
      fir_slater::scatter_add_spin_rows_kernel<T>
          <<<static_cast<unsigned int>((dg_ch.size() + 255) / 256), 256, 0, ctx.stream()>>>(
              B_c, ne, ns, s0, d_g, dg_ch.data(), dg_cur.data());

      DeviceMatrixView<T> dYr = make_device_arena_matrix<T>(arena, B_c * ns, mr);
      DeviceMatrixView<T> dXr = make_device_arena_matrix<T>(arena, B_c * ns, mr);
      fir_slater::gather_dorb_channel_slice_kernel<T>
          <<<static_cast<unsigned int>((B_c * ns * mr + 255) / 256), 256, 0, ctx.stream()>>>(
              B_c, ne, ns, s0, k_tot, k_start, K_det, rank, dP, dYr.data());
      fir_nbr::eval_fir_envelope_vjp<T>(ctx, arena, B_c, B_total, ne, s0, lay_.env_lr_spec, ch,
                                        cfg_.envelope_cutoff, P, d_ae, d_r_ae, olr_lin[ch], dYr,
                                        dXr, eff_grad_acc, spring_buf, kfac_stats,
                                        linear_walker_weights,
                                        envr_saved[ch].empty() ? nullptr : envr_saved[ch].data());
      DeviceMatrixView<T> da_ch = make_device_arena_matrix<T>(arena, B_c * ns, d_a);
      const auto& olr_ref = lay_.orbital_lr[ch];
      detail::linear_vjp_chunked<T>(
          ctx, B_c, B_total, ns, a_ch_v[ch], ConstDeviceMatrixView<T>(P + olr_ref.off_w, d_a, mr),
          dXr, da_ch,
          eff_grad_acc ? DeviceMatrixView<T>(eff_grad_acc + olr_ref.off_w, d_a, mr)
                       : DeviceMatrixView<T>{},
          nullptr, true, false, kfac_stats, olr_ref.blk_idx, false, spring_buf, olr_ref.off_w, 0,
          linear_walker_weights);
      fir_slater::scatter_add_spin_rows_kernel<T>
          <<<static_cast<unsigned int>((da_ch.size() + 255) / 256), 256, 0, ctx.stream()>>>(
              B_c, ne, ns, s0, d_a, da_ch.data(), da_cur.data());
    }
  }

  // Precompute shared KFAC `pair_f_gram = (2 / (B_total * m_rep_ee)) * P_u^T @ P_u` ONCE!
  T* pair_f_gram = nullptr;
  if (kfac_stats != nullptr && B_total > 0 && g.E_u_total > 0) {
    ScopedHighPrecisionMatmul hp_guard(ctx);
    pair_f_gram = arena.alloc<T>(fir_math::kPairFeatDim * fir_math::kPairFeatDim);
    const T scale = static_cast<T>(2.0 / static_cast<double>(B_total * lay_.m_rep_ee));
    ConstDeviceMatrixView<T> Pu(pair_f_ee_u, g.E_u_total, fir_math::kPairFeatDim);
    blas::gemm<T>(ctx, Pu, Pu,
                  DeviceMatrixView<T>(pair_f_gram, fir_math::kPairFeatDim, fir_math::kPairFeatDim),
                  scale, T(0), blas::Transpose::kTrans, blas::Transpose::kNoTrans);
  }

  // Reverse-mode Backbone VJP + KFAC
  DeviceMatrixView<T> dg0 = make_device_arena_matrix<T>(arena, B_c * ne, d_g);
  FERMINET_CUDA_CHECK(cudaMemsetAsync(dg0.data(), 0, dg0.size() * sizeof(T), ctx.stream()));
  DeviceMatrixView<T> dQ_tmp = make_device_arena_matrix<T>(arena, B_c * ne, d_qk);
  DeviceMatrixView<T> dK_tmp = make_device_arena_matrix<T>(arena, B_c * ne, d_qk);
  DeviceMatrixView<T> dV_tmp = make_device_arena_matrix<T>(arena, B_c * ne, d_a);
  DeviceMatrixView<T> da_tmp = make_device_arena_matrix<T>(arena, B_c * ne, d_a);
  DeviceMatrixView<T> dz_a = make_device_arena_matrix<T>(arena, B_c * ne, d_a);
  DeviceMatrixView<T> dg_pre = make_device_arena_matrix<T>(arena, B_c * ne, d_g);
  DeviceMatrixView<T> dg_in = make_device_arena_matrix<T>(arena, B_c * ne, d_g);
  T* dB_dir_tmp = (g.E_dir_alloc > 0) ? arena.alloc<T>(g.E_dir_alloc * H) : nullptr;

  std::size_t rev_d = n_dense;
  for (std::size_t t = L; t-- > 0;) {
    if (rev_d > 0 && lay_.dense_steps[rev_d - 1] == t) {
      --rev_d;
      const auto& da = lay_.dense_attn[rev_d];
      const auto& dm = lay_.dense_mlp[rev_d];

      DeviceMatrixView<T> da_pre = da_cur;
      if (cfg_.use_layer_norm) {
        launch_rmsnorm_vjp_commit<T>(ctx, arena, B_c, B_total, ne, d_a, da_prenorm[rev_d].data(), P,
                                     lay_.dense_norm_a[rev_d], da_cur.data(), da_tmp.data(), true,
                                     eff_grad_acc, spring_buf, kfac_stats, linear_walker_weights);
        da_pre = da_tmp;
      }

      tanh_res_g0_vjp_kernel<T>
          <<<static_cast<unsigned int>((B_c * ne * d_a + 255) / 256), 256, 0, ctx.stream()>>>(
              B_c * ne, d_a, da_pre.data(), dm_tanh[rev_d].data(), nullptr, dz_a.data(),
              da_cur.data(), nullptr);

      // `dense_mlp[rev_d]/w_ga` (`has_bias = true`, `off_b = dm.off_b_a`) & `w_aa` (`has_bias = false`)
      detail::linear_vjp_chunked<T>(
          ctx, B_c, B_total, ne, g_post[t], ConstDeviceMatrixView<T>(P + dm.w_ga.off_w, d_g, d_a),
          dz_a, dg_cur,
          eff_grad_acc ? DeviceMatrixView<T>(eff_grad_acc + dm.w_ga.off_w, d_g, d_a)
                       : DeviceMatrixView<T>{},
          eff_grad_acc ? (eff_grad_acc + dm.off_b_a) : nullptr, true, true, kfac_stats,
          dm.w_ga.blk_idx, true, spring_buf, dm.w_ga.off_w, dm.off_b_a, linear_walker_weights);
      detail::linear_vjp_chunked<T>(
          ctx, B_c, B_total, ne, da_after_attn[rev_d],
          ConstDeviceMatrixView<T>(P + dm.w_aa.off_w, d_a, d_a), dz_a, da_cur,
          eff_grad_acc ? DeviceMatrixView<T>(eff_grad_acc + dm.w_aa.off_w, d_a, d_a)
                       : DeviceMatrixView<T>{},
          nullptr, true, true, kfac_stats, dm.w_aa.blk_idx, false, spring_buf, dm.w_aa.off_w, 0,
          linear_walker_weights);

      fir_attn::launch_fir_attn_vjp_csr<T>(
          ctx, arena, g, H, cfg_.qk_dim, cfg_.heads_dim, B_stride, (1 + rev_d) * H,
          dq_mat[rev_d].data(), dk_mat[rev_d].data(), dv_mat[rev_d].data(), da_cur.data(),
          d_alpha_self[rev_d], d_alpha_edge[rev_d], nullptr, dQ_tmp.data(), dK_tmp.data(),
          dV_tmp.data(), dB_dir_tmp);
      {
        ScopedHighPrecisionMatmul hp_guard(ctx);
        fir_attn::launch_fir_pair_w_vjp_kfac_csr<T>(
            ctx, arena, g, B_total, lay_.m_rep_ee, H, da.pair_w, pair_f_ee_u, pair_f_gram,
            dB_dir_tmp, eff_grad_acc, spring_buf, kfac_stats, linear_walker_weights);
      }

      detail::linear_vjp_chunked<T>(
          ctx, B_c, B_total, ne, g_post[t], ConstDeviceMatrixView<T>(P + da.q_w.off_w, d_g, d_qk),
          dQ_tmp, dg_cur,
          eff_grad_acc ? DeviceMatrixView<T>(eff_grad_acc + da.q_w.off_w, d_g, d_qk)
                       : DeviceMatrixView<T>{},
          nullptr, true, true, kfac_stats, da.q_w.blk_idx, false, spring_buf, da.q_w.off_w, 0,
          linear_walker_weights);
      detail::linear_vjp_chunked<T>(
          ctx, B_c, B_total, ne, da_in[rev_d],
          ConstDeviceMatrixView<T>(P + da.q_w_a.off_w, d_a, d_qk), dQ_tmp, da_cur,
          eff_grad_acc ? DeviceMatrixView<T>(eff_grad_acc + da.q_w_a.off_w, d_a, d_qk)
                       : DeviceMatrixView<T>{},
          nullptr, true, true, kfac_stats, da.q_w_a.blk_idx, false, spring_buf, da.q_w_a.off_w, 0,
          linear_walker_weights);
      detail::linear_vjp_chunked<T>(
          ctx, B_c, B_total, ne, g_post[t], ConstDeviceMatrixView<T>(P + da.k_w.off_w, d_g, d_qk),
          dK_tmp, dg_cur,
          eff_grad_acc ? DeviceMatrixView<T>(eff_grad_acc + da.k_w.off_w, d_g, d_qk)
                       : DeviceMatrixView<T>{},
          nullptr, true, true, kfac_stats, da.k_w.blk_idx, false, spring_buf, da.k_w.off_w, 0,
          linear_walker_weights);
      detail::linear_vjp_chunked<T>(
          ctx, B_c, B_total, ne, g_post[t], ConstDeviceMatrixView<T>(P + da.v_w.off_w, d_g, d_a),
          dV_tmp, dg_cur,
          eff_grad_acc ? DeviceMatrixView<T>(eff_grad_acc + da.v_w.off_w, d_g, d_a)
                       : DeviceMatrixView<T>{},
          nullptr, true, true, kfac_stats, da.v_w.blk_idx, false, spring_buf, da.v_w.off_w, 0,
          linear_walker_weights);
    } else if (t == 0) {
      DeviceMatrixView<T> da_pre = da_cur;
      if (cfg_.use_layer_norm) {
        launch_rmsnorm_vjp_commit<T>(ctx, arena, B_c, B_total, ne, d_a, a0_prenorm.data(), P,
                                     lay_.norm_a0, da_cur.data(), da_tmp.data(), true, eff_grad_acc,
                                     spring_buf, kfac_stats, linear_walker_weights);
        da_pre = da_tmp;
      }
      const auto& a0 = lay_.attn_l0;
      fir_attn::launch_fir_attn_vjp_csr<T>(
          ctx, arena, g, H, cfg_.qk_dim, cfg_.heads_dim, B_stride, 0, q0.data(), k0.data(),
          v0.data(), da_pre.data(), alpha_self0, alpha_edge0, nullptr, dQ_tmp.data(), dK_tmp.data(),
          dV_tmp.data(), dB_dir_tmp);
      {
        ScopedHighPrecisionMatmul hp_guard(ctx);
        fir_attn::launch_fir_pair_w_vjp_kfac_csr<T>(
            ctx, arena, g, B_total, lay_.m_rep_ee, H, a0.pair_w, pair_f_ee_u, pair_f_gram,
            dB_dir_tmp, eff_grad_acc, spring_buf, kfac_stats, linear_walker_weights);
      }

      detail::linear_vjp_chunked<T>(
          ctx, B_c, B_total, ne, g_post[0], ConstDeviceMatrixView<T>(P + a0.q_w.off_w, d_g, d_qk),
          dQ_tmp, dg_cur,
          eff_grad_acc ? DeviceMatrixView<T>(eff_grad_acc + a0.q_w.off_w, d_g, d_qk)
                       : DeviceMatrixView<T>{},
          nullptr, true, true, kfac_stats, a0.q_w.blk_idx, false, spring_buf, a0.q_w.off_w, 0,
          linear_walker_weights);
      detail::linear_vjp_chunked<T>(
          ctx, B_c, B_total, ne, g_post[0], ConstDeviceMatrixView<T>(P + a0.k_w.off_w, d_g, d_qk),
          dK_tmp, dg_cur,
          eff_grad_acc ? DeviceMatrixView<T>(eff_grad_acc + a0.k_w.off_w, d_g, d_qk)
                       : DeviceMatrixView<T>{},
          nullptr, true, true, kfac_stats, a0.k_w.blk_idx, false, spring_buf, a0.k_w.off_w, 0,
          linear_walker_weights);
      detail::linear_vjp_chunked<T>(
          ctx, B_c, B_total, ne, g_post[0], ConstDeviceMatrixView<T>(P + a0.v_w.off_w, d_g, d_a),
          dV_tmp, dg_cur,
          eff_grad_acc ? DeviceMatrixView<T>(eff_grad_acc + a0.v_w.off_w, d_g, d_a)
                       : DeviceMatrixView<T>{},
          nullptr, true, true, kfac_stats, a0.v_w.blk_idx, false, spring_buf, a0.v_w.off_w, 0,
          linear_walker_weights);
    }

    const std::size_t n_mlp = lay_.mlp[t].size();
    if (n_mlp == 0) continue;

    DeviceMatrixView<T> dpre = dg_cur;
    if (cfg_.use_layer_norm) {
      launch_rmsnorm_vjp_commit<T>(ctx, arena, B_c, B_total, ne, d_g, g_prenorm[t].data(), P,
                                   lay_.norm_g[t], dg_cur.data(), dg_pre.data(), true, eff_grad_acc,
                                   spring_buf, kfac_stats, linear_walker_weights);
      dpre = dg_pre;
    }

    DeviceArenaScope mlp_vjp_scope(arena);
    if (t > 0) {
      T* dg0_scale_b = arena.alloc<T>(B_c * d_g);
      g0_scale_per_walker_grad_kernel<T>
          <<<static_cast<unsigned int>((B_c * d_g + 255) / 256), 256, 0, ctx.stream()>>>(
              B_c, ne, d_g, dpre.data(), g0.data(), dg0_scale_b);
      detail::commit_per_walker_param_block<T>(ctx, B_c, B_total, dg0_scale_b,
                                               lay_.g0_scale[t - 1].off, d_g, linear_walker_weights,
                                               eff_grad_acc, spring_buf, kfac_stats,
                                               lay_.g0_scale[t - 1].blk_idx);
    }

    DeviceMatrixView<T> dz = make_device_arena_matrix<T>(arena, B_c * ne, d_g);
    const T* gs_ptr = (t > 0) ? (P + lay_.g0_scale[t - 1].off) : nullptr;
    tanh_res_g0_vjp_kernel<T>
        <<<static_cast<unsigned int>((B_c * ne * d_g + 255) / 256), 256, 0, ctx.stream()>>>(
            B_c * ne, d_g, dpre.data(), mlp_y[t][n_mlp - 1].data(), gs_ptr, dz.data(), dg_in.data(),
            dg0.data());

    ConstDeviceMatrixView<T> g_in_mat = (t == 0) ? g0 : g_post[t - 1];
    for (std::size_t p = n_mlp; p-- > 0;) {
      const auto& mr = lay_.mlp[t][p];
      ConstDeviceMatrixView<T> X_p = (p == 0) ? g_in_mat : ConstDeviceMatrixView<T>(mlp_y[t][p - 1]);
      DeviceMatrixView<T> dW_p =
          eff_grad_acc ? DeviceMatrixView<T>(eff_grad_acc + mr.off_w, mr.in_dim, mr.out_dim)
                       : DeviceMatrixView<T>{};
      T* db_p = eff_grad_acc ? (eff_grad_acc + mr.off_b) : nullptr;
      if (p == 0) {
        detail::linear_vjp_chunked<T>(
            ctx, B_c, B_total, ne, X_p, ConstDeviceMatrixView<T>(P + mr.off_w, mr.in_dim, mr.out_dim),
            dz, dg_in, dW_p, db_p, true, true, kfac_stats, mr.blk_idx, true, spring_buf, mr.off_w,
            mr.off_b, linear_walker_weights);
      } else {
        DeviceMatrixView<T> dx = make_device_arena_matrix<T>(arena, B_c * ne, mr.in_dim);
        detail::linear_vjp_chunked<T>(
            ctx, B_c, B_total, ne, X_p, ConstDeviceMatrixView<T>(P + mr.off_w, mr.in_dim, mr.out_dim),
            dz, dx, dW_p, db_p, true, false, kfac_stats, mr.blk_idx, true, spring_buf, mr.off_w,
            mr.off_b, linear_walker_weights);
        cuda_tanh_vjp_from_output<T>(ctx, mlp_y[t][p - 1].data(), dx.data(), dx.data(), dx.size(),
                                     false);
        dz = dx;
      }
    }
    FERMINET_CUDA_CHECK(cudaMemcpyAsync(dg_cur.data(), dg_in.data(), dg_cur.size() * sizeof(T),
                                        cudaMemcpyDeviceToDevice, ctx.stream()));
  }

  add_vec_inplace_kernel<T>
      <<<static_cast<unsigned int>((dg0.size() + 255) / 256), 256, 0, ctx.stream()>>>(
          dg0.size(), dg_cur.data(), dg0.data());

  // `layers/embed` VJP + KFAC (sparse when `en_cutoff > 0`, dense otherwise)
  if (g.has_en_cutoff) {
    fir_nbr::launch_sparse_embed_vjp_kfac<T>(ctx, B_c, B_total, g, d_atom, lay_.feat_spec.d1_in,
                                             d_g, lay_.embed, d_spins_.data(), f_en_val, dg0,
                                             eff_grad_acc, spring_buf, kfac_stats,
                                             linear_walker_weights);
  } else {
    detail::linear_vjp_chunked<T>(
        ctx, B_c, B_total, ne, feat_dense,
        ConstDeviceMatrixView<T>(P + lay_.embed.off_w, d_in, d_g), dg0, DeviceMatrixView<T>{},
        eff_grad_acc ? DeviceMatrixView<T>(eff_grad_acc + lay_.embed.off_w, d_in, d_g)
                     : DeviceMatrixView<T>{},
        nullptr, true, false, kfac_stats, lay_.embed.blk_idx, false, spring_buf, lay_.embed.off_w,
        0, linear_walker_weights);
  }

  if (has_caller_spring) {
    if (kfac_stats != nullptr) {
      detail::accumulate_kfac_diagonals_from_spring_O<T>(ctx, B_c, B_total, spring_buf, *kfac_stats);
    }
    if (d_grad_params_acc != nullptr) {
      const T* w_ptr = (d_weights_c != nullptr) ? d_weights_c : ctx.ones_ptr<T>(B_c);
      blas::gemv<T>(ctx, blas::Transpose::kTrans, B_c, num_params_, T(1), spring_buf.data(),
                    spring_buf.ld(), w_ptr, T(1), d_grad_params_acc);
    }
  }
}

template <typename T>
void GpuFirNodusFormer<T>::eval_param_grad_batch_view(CudaContext& ctx,
                                                      std::size_t B,
                                                      const T* d_R,
                                                      const T* d_walker_weights,
                                                      T* d_grad_params_out,
                                                      DeviceMatrixView<T> d_spring_O_out,
                                                      DeviceKfacStats<T>* kfac_stats,
                                                      T* d_sign_out,
                                                      T* d_log_abs_out) const {
  ctx.bind_device();
  if (d_grad_params_out != nullptr && num_params_ > 0) {
    FERMINET_CUDA_CHECK(
        cudaMemsetAsync(d_grad_params_out, 0, num_params_ * sizeof(T), ctx.stream()));
  }
  if (kfac_stats != nullptr) {
    if (kfac_stats->empty()) kfac_stats->init(blocks_);
    kfac_stats->zero_async(ctx);
  }
  if (B == 0) return;

  const std::size_t D = sys_.coord_dim();
  const unsigned mode = this->vjp_mode(kfac_stats, d_spring_O_out, d_grad_params_out);
  this->walker_chunks(ctx, B, this->vjp_chunk_size(), this->Vjp, mode,
                      [&](std::size_t b0, std::size_t B_c) {
                        DeviceMatrixView<T> o_slice =
                            d_spring_O_out.empty()
                                ? DeviceMatrixView<T>{}
                                : DeviceMatrixView<T>(d_spring_O_out.row_ptr(b0), B_c, num_params_,
                                                      d_spring_O_out.ld());
                        eval_param_grad_chunk(
                            ctx, B_c, B, d_R + b0 * D,
                            d_walker_weights ? (d_walker_weights + b0) : nullptr, d_grad_params_out,
                            (b0 == 0), o_slice, kfac_stats, d_sign_out ? (d_sign_out + b0) : nullptr,
                            d_log_abs_out ? (d_log_abs_out + b0) : nullptr);
                      });
}

// =============================================================================
// 5. On-GPU Hartree-Fock Orbital-MSE Pretraining Loss & Gradient
// =============================================================================

template <typename T>
double GpuFirNodusFormer<T>::eval_orbitals_mse_grad_chunk(CudaContext& ctx,
                                                          std::size_t B_c,
                                                          std::size_t B_total,
                                                          const T* d_R_c,
                                                          const T* d_target_alpha_c,
                                                          const T* d_target_beta_c,
                                                          T* d_grad_params_acc) const {
  if (B_c == 0) return 0.0;
  DeviceArena& arena = ctx.arena();
  DeviceArenaScope scope(arena);

  const std::size_t ne = sys_.num_electrons();
  const std::size_t na = sys_.num_atoms();
  const std::size_t d_in = lay_.feat_spec.d1_in + 1;
  const std::size_t d_atom = lay_.feat_spec.cfg.zora_features ? 8 : 4;
  const std::size_t d_g = cfg_.embed_dim;
  const std::size_t d_a = lay_.many_body_dim;
  const std::size_t H = cfg_.num_heads;
  const std::size_t d_qk = H * cfg_.qk_dim;
  const std::size_t k_tot = lay_.k_tot;
  const std::size_t rank = cfg_.lowrank_rank;
  const std::size_t n_dense = lay_.dense_steps.size();
  const T inv_sqrt_qk = static_cast<T>(1.0 / std::sqrt(static_cast<double>(cfg_.qk_dim)));
  const T* P = d_params_.data();
  const T* z_ptr = d_z_scales_.empty() ? nullptr : d_z_scales_.data();
  const bool need_grad = (d_grad_params_acc != nullptr);

  const bool probe_wc =
      (this->walker_bytes_[this->Pretrain][need_grad ? 1u : 0u] == 0 && B_c == 1);
  auto g = fir_nbr::build_exact_csr_graphs<T>(
      ctx, arena, B_c, ne, na, ee_nbr_cap_, ee_upair_cap_, en_nbr_cap_, jas_upair_cap_,
      cfg_.ee_cutoff, cfg_.en_cutoff, lay_.effective_jastrow_cutoff, /*need_sep_jas=*/false, d_R_c,
      d_atoms_.data(), probe_wc);

  const bool need_ae_vec = (lay_.env_1e_spec.cfg.kind == net::EnvelopeKind::kDiagonal ||
                            lay_.env_1e_spec.cfg.kind == net::EnvelopeKind::kFull ||
                            lay_.env_lr_spec.cfg.kind == net::EnvelopeKind::kDiagonal ||
                            lay_.env_lr_spec.cfg.kind == net::EnvelopeKind::kFull);
  T* d_ae = (na > 0 && need_ae_vec) ? arena.alloc<T>(B_c * ne * na * 3) : nullptr;
  T* d_r_ae = (na > 0) ? arena.alloc<T>(B_c * ne * na) : nullptr;
  if (na > 0) {
    fir_nbr::build_raw_ae_kernel<T>
        <<<static_cast<unsigned int>((B_c * ne * na + 255) / 256), 256, 0, ctx.stream()>>>(
            B_c, ne, na, d_R_c, d_atoms_.data(), d_ae, d_r_ae);
  }

  const std::size_t B_stride = (1 + n_dense) * H;
  T* pair_f_ee_u =
      (g.E_u_alloc > 0) ? arena.alloc<T>(g.E_u_alloc * fir_math::kPairFeatDim) : nullptr;
  T* c_val_ee_u = (g.E_u_alloc > 0) ? arena.alloc<T>(g.E_u_alloc) : nullptr;
  T* B_u_all = (g.E_u_alloc > 0) ? arena.alloc<T>(g.E_u_alloc * B_stride) : nullptr;
  if (g.E_u_total > 0) {
    fir_nbr::build_active_upair_rbf_csr_kernel<T>
        <<<static_cast<unsigned int>((g.E_u_total * fir_math::kPairFeatDim + 255) / 256), 256, 0,
           ctx.stream()>>>(g.E_u_total, ne, static_cast<T>(cfg_.ee_cutoff), d_R_c, d_spins_.data(),
                           g.ee_upair_w, g.ee_upair_ab, pair_f_ee_u, nullptr, c_val_ee_u);
    DeviceArenaScope pw_scope(arena);
    ScopedHighPrecisionMatmul pw_hp(ctx);
    T* W_cat = fir_attn::build_pair_w_cat<T>(ctx, arena, lay_, H, P);
    blas::gemm<T>(ctx, ConstDeviceMatrixView<T>(pair_f_ee_u, g.E_u_total, fir_math::kPairFeatDim),
                  ConstDeviceMatrixView<T>(W_cat, fir_math::kPairFeatDim, B_stride),
                  DeviceMatrixView<T>(B_u_all, g.E_u_total, B_stride));
  }

  T* f_en_val = (g.has_en_cutoff && g.E_en_alloc > 0) ? arena.alloc<T>(g.E_en_alloc * d_atom) : nullptr;
  DeviceMatrixView<T> feat_dense =
      g.has_en_cutoff ? DeviceMatrixView<T>{} : make_device_arena_matrix<T>(arena, B_c * ne, d_in);
  DeviceMatrixView<T> g0 = make_device_arena_matrix<T>(arena, B_c * ne, d_g);
  if (g.has_en_cutoff) {
    if (g.E_en_total > 0) {
      fir_nbr::eval_en_feat_csr_kernel<T>
          <<<static_cast<unsigned int>((g.E_en_total + 255) / 256), 256, 0, ctx.stream()>>>(
              g.E_en_total, lay_.feat_spec.cfg.rescale_inputs, lay_.feat_spec.cfg.zora_features,
              static_cast<T>(cfg_.en_cutoff), d_R_c, d_atoms_.data(), z_ptr, nullptr, g.en_edge_bi,
              g.en_col_idx, f_en_val, nullptr, nullptr);
    }
    fir_nbr::sparse_embed_primal_csr_kernel<T>
        <<<static_cast<unsigned int>((B_c * ne * d_g + 255) / 256), 256, 0, ctx.stream()>>>(
            B_c, ne, d_atom, lay_.feat_spec.d1_in, d_g, d_spins_.data(), g.en_row_ptr, g.en_col_idx,
            f_en_val, P + lay_.embed.off_w, g0.data());
  } else {
    fir_nbr::build_dense_1e_feat_primal_kernel<T>
        <<<static_cast<unsigned int>((B_c * ne + 255) / 256), 256, 0, ctx.stream()>>>(
            B_c, ne, na, lay_.feat_spec.cfg.rescale_inputs, lay_.feat_spec.cfg.zora_features,
            d_R_c, d_atoms_.data(), d_spins_.data(), z_ptr, feat_dense.data());
    blas::gemm<T>(ctx, feat_dense, ConstDeviceMatrixView<T>(P + lay_.embed.off_w, d_in, d_g), g0);
  }

  const std::size_t L = cfg_.num_layers;
  std::vector<std::vector<DeviceMatrixView<T>>> mlp_y(L);
  std::vector<DeviceMatrixView<T>> g_prenorm(L), g_post(L);

  DeviceMatrixView<T> q0 = make_device_arena_matrix<T>(arena, B_c * ne, d_qk);
  DeviceMatrixView<T> k0 = make_device_arena_matrix<T>(arena, B_c * ne, d_qk);
  DeviceMatrixView<T> v0 = make_device_arena_matrix<T>(arena, B_c * ne, d_a);
  T* alpha_self0 = arena.alloc<T>(B_c * ne * H);
  T* alpha_edge0 = (g.E_dir_alloc > 0) ? arena.alloc<T>(g.E_dir_alloc * H) : nullptr;
  DeviceMatrixView<T> a0_prenorm = make_device_arena_matrix<T>(arena, B_c * ne, d_a);

  std::vector<DeviceMatrixView<T>> da_in(n_dense), dq_mat(n_dense), dk_mat(n_dense), dv_mat(n_dense);
  std::vector<T*> d_alpha_self(n_dense, nullptr), d_alpha_edge(n_dense, nullptr);
  std::vector<DeviceMatrixView<T>> da_after_attn(n_dense), dm_tanh(n_dense), da_prenorm(n_dense);

  DeviceMatrixView<T> a_cur = make_device_arena_matrix<T>(arena, B_c * ne, d_a);
  DeviceMatrixView<T> tmp_a = make_device_arena_matrix<T>(arena, B_c * ne, d_a);
  const unsigned int rn_blks = static_cast<unsigned int>((B_c * ne * 32 + 127) / 128);

  std::size_t d_idx = 0;
  for (std::size_t t = 0; t < L; ++t) {
    DeviceMatrixView<T> g_in = (t == 0) ? g0 : g_post[t - 1];
    const std::size_t n_mlp = lay_.mlp[t].size();
    mlp_y[t].resize(n_mlp);
    g_prenorm[t] = make_device_arena_matrix<T>(arena, B_c * ne, d_g);
    g_post[t] = cfg_.use_layer_norm ? make_device_arena_matrix<T>(arena, B_c * ne, d_g) : g_prenorm[t];

    if (n_mlp == 0) {
      FERMINET_CUDA_CHECK(cudaMemcpyAsync(g_post[t].data(), g_in.data(), g_in.size() * sizeof(T),
                                          cudaMemcpyDeviceToDevice, ctx.stream()));
    } else {
      DeviceMatrixView<T> z = g_in;
      for (std::size_t p = 0; p < n_mlp; ++p) {
        const auto& mr = lay_.mlp[t][p];
        mlp_y[t][p] = make_device_arena_matrix<T>(arena, B_c * ne, mr.out_dim);
        blas::gemm<T>(ctx, z, ConstDeviceMatrixView<T>(P + mr.off_w, mr.in_dim, mr.out_dim),
                      mlp_y[t][p]);
        if (p + 1 < n_mlp) {
          fir_jas::tanh_add_bias_kernel<T>
              <<<static_cast<unsigned int>((mlp_y[t][p].size() + 255) / 256), 256, 0,
                 ctx.stream()>>>(B_c * ne, mr.out_dim, P + mr.off_b, mlp_y[t][p].data());
          z = mlp_y[t][p];
        } else {
          const T* gs_ptr = (t > 0) ? (P + lay_.g0_scale[t - 1].off) : nullptr;
          const T* ns_ptr = cfg_.use_layer_norm ? (P + lay_.norm_g[t].off) : nullptr;
          fused_tanh_res_g0_rmsnorm_primal_warp_kernel<T><<<rn_blks, 128, 0, ctx.stream()>>>(
              g_in.data(), mlp_y[t][p].data(), P + mr.off_b, g0.data(), gs_ptr, ns_ptr,
              mlp_y[t][p].data(), g_prenorm[t].data(), g_post[t].data(), B_c * ne, d_g);
        }
      }
    }

    if (t == 0) {
      const auto& a0 = lay_.attn_l0;
      blas::gemm<T>(ctx, g_post[0], ConstDeviceMatrixView<T>(P + a0.q_w.off_w, d_g, d_qk), q0,
                    inv_sqrt_qk, T(0));
      blas::gemm<T>(ctx, g_post[0], ConstDeviceMatrixView<T>(P + a0.k_w.off_w, d_g, d_qk), k0);
      blas::gemm<T>(ctx, g_post[0], ConstDeviceMatrixView<T>(P + a0.v_w.off_w, d_g, d_a), v0);
      fir_attn::launch_fir_attn_primal_csr<T>(
          ctx, g, H, cfg_.qk_dim, cfg_.heads_dim, B_stride, 0, false, q0.data(), k0.data(),
          v0.data(), B_u_all, c_val_ee_u, a0_prenorm.data(), alpha_self0, alpha_edge0, nullptr);
      if (cfg_.use_layer_norm) {
        rmsnorm_primal_warp_kernel<T><<<rn_blks, 128, 0, ctx.stream()>>>(
            a0_prenorm.data(), P + lay_.norm_a0.off, a_cur.data(), B_c * ne, d_a);
      } else {
        FERMINET_CUDA_CHECK(cudaMemcpyAsync(a_cur.data(), a0_prenorm.data(),
                                            a_cur.size() * sizeof(T), cudaMemcpyDeviceToDevice,
                                            ctx.stream()));
      }
    } else if (d_idx < n_dense && lay_.dense_steps[d_idx] == t) {
      const auto& da = lay_.dense_attn[d_idx];
      da_in[d_idx] = make_device_arena_matrix<T>(arena, B_c * ne, d_a);
      FERMINET_CUDA_CHECK(cudaMemcpyAsync(da_in[d_idx].data(), a_cur.data(),
                                          a_cur.size() * sizeof(T), cudaMemcpyDeviceToDevice,
                                          ctx.stream()));
      dq_mat[d_idx] = make_device_arena_matrix<T>(arena, B_c * ne, d_qk);
      dk_mat[d_idx] = make_device_arena_matrix<T>(arena, B_c * ne, d_qk);
      dv_mat[d_idx] = make_device_arena_matrix<T>(arena, B_c * ne, d_a);
      d_alpha_self[d_idx] = arena.alloc<T>(B_c * ne * H);
      d_alpha_edge[d_idx] = (g.E_dir_alloc > 0) ? arena.alloc<T>(g.E_dir_alloc * H) : nullptr;
      da_after_attn[d_idx] = make_device_arena_matrix<T>(arena, B_c * ne, d_a);
      dm_tanh[d_idx] = make_device_arena_matrix<T>(arena, B_c * ne, d_a);
      da_prenorm[d_idx] = make_device_arena_matrix<T>(arena, B_c * ne, d_a);

      blas::gemm<T>(ctx, g_post[t], ConstDeviceMatrixView<T>(P + da.q_w.off_w, d_g, d_qk),
                    dq_mat[d_idx], inv_sqrt_qk, T(0));
      blas::gemm<T>(ctx, da_in[d_idx], ConstDeviceMatrixView<T>(P + da.q_w_a.off_w, d_a, d_qk),
                    dq_mat[d_idx], inv_sqrt_qk, T(1));
      blas::gemm<T>(ctx, g_post[t], ConstDeviceMatrixView<T>(P + da.k_w.off_w, d_g, d_qk),
                    dk_mat[d_idx]);
      blas::gemm<T>(ctx, g_post[t], ConstDeviceMatrixView<T>(P + da.v_w.off_w, d_g, d_a),
                    dv_mat[d_idx]);
      FERMINET_CUDA_CHECK(cudaMemcpyAsync(da_after_attn[d_idx].data(), da_in[d_idx].data(),
                                          a_cur.size() * sizeof(T), cudaMemcpyDeviceToDevice,
                                          ctx.stream()));
      fir_attn::launch_fir_attn_primal_csr<T>(
          ctx, g, H, cfg_.qk_dim, cfg_.heads_dim, B_stride, (1 + d_idx) * H, true,
          dq_mat[d_idx].data(), dk_mat[d_idx].data(), dv_mat[d_idx].data(), B_u_all, c_val_ee_u,
          da_after_attn[d_idx].data(), d_alpha_self[d_idx], d_alpha_edge[d_idx], nullptr);

      const auto& dm = lay_.dense_mlp[d_idx];
      blas::gemm<T>(ctx, g_post[t], ConstDeviceMatrixView<T>(P + dm.w_ga.off_w, d_g, d_a), tmp_a);
      blas::gemm<T>(ctx, da_after_attn[d_idx], ConstDeviceMatrixView<T>(P + dm.w_aa.off_w, d_a, d_a),
                    tmp_a, T(1), T(1));
      const T* ns_a = cfg_.use_layer_norm ? (P + lay_.dense_norm_a[d_idx].off) : nullptr;
      fused_tanh_res_g0_rmsnorm_primal_warp_kernel<T><<<rn_blks, 128, 0, ctx.stream()>>>(
          da_after_attn[d_idx].data(), tmp_a.data(), P + dm.off_b_a, nullptr, nullptr, ns_a,
          dm_tanh[d_idx].data(), da_prenorm[d_idx].data(), a_cur.data(), B_c * ne, d_a);
      ++d_idx;
    }
  }
  DeviceMatrixView<T> g_final = g_post[L - 1];

  const std::size_t n_ch = lay_.active_spin_counts.size();
  const std::size_t M_all = B_c * k_tot;
  std::vector<DeviceMatrixView<T>> g_ch_v(n_ch), a_ch_v(n_ch), o1_pre_env(n_ch), olr_lin(n_ch);
  std::vector<DeviceMatrixView<T>> env1_saved(n_ch), envr_saved(n_ch);
  const bool iso_lr = (lay_.env_lr_spec.cfg.kind == net::EnvelopeKind::kIsotropic);
  const bool iso_1e = (lay_.env_1e_spec.cfg.kind == net::EnvelopeKind::kIsotropic);
  const bool fast_lr_fuse = (iso_lr || lay_.env_lr_spec.cfg.kind == net::EnvelopeKind::kNull);
  const bool fast_1e_fuse = (iso_1e || lay_.env_1e_spec.cfg.kind == net::EnvelopeKind::kNull);
  T* full_A = arena.alloc<T>(M_all * ne * ne);
  T* plr = arena.alloc<T>(M_all * ne * rank);
  {
    ScopedHighPrecisionMatmul hp_guard(ctx);
    for (std::size_t ch = 0; ch < n_ch; ++ch) {
      const std::size_t ns = lay_.active_spin_counts[ch];
      const std::size_t s0 = lay_.active_spin_offsets[ch];
      const std::size_t m1 = k_tot * ne;
      const std::size_t mr = k_tot * rank;

      a_ch_v[ch] = make_device_arena_matrix<T>(arena, B_c * ns, d_a);
      fir_slater::gather_spin_rows_kernel<T>
          <<<static_cast<unsigned int>((a_ch_v[ch].size() + 255) / 256), 256, 0, ctx.stream()>>>(
              B_c, ne, ns, s0, d_a, a_cur.data(), a_ch_v[ch].data());
      olr_lin[ch] = make_device_arena_matrix<T>(arena, B_c * ns, mr);
      const auto& olr_ref = lay_.orbital_lr[ch];
      blas::gemm<T>(ctx, a_ch_v[ch], ConstDeviceMatrixView<T>(P + olr_ref.off_w, d_a, mr),
                    olr_lin[ch]);
      if (iso_lr && need_grad) envr_saved[ch] = make_device_arena_matrix<T>(arena, B_c * ns, mr);
      if (fast_lr_fuse) {
        fir_nbr::launch_fir_iso_env_plr_primal<T>(
            ctx, B_c, ne, s0, lay_.env_lr_spec, ch, k_tot, 0, k_tot, rank, mr,
            cfg_.envelope_cutoff, P, d_r_ae, olr_lin[ch].data(),
            envr_saved[ch].empty() ? nullptr : envr_saved[ch].data(), plr);
      } else {
        DeviceArenaScope er_tmp(arena);
        DeviceMatrixView<T> envr = make_device_arena_matrix<T>(arena, B_c * ns, mr);
        fir_nbr::eval_fir_envelope_primal<T>(ctx, arena, B_c, ne, s0, lay_.env_lr_spec, ch,
                                             cfg_.envelope_cutoff, P, d_ae, d_r_ae, envr);
        fir_slater::scatter_orb_env_slice_kernel<T>
            <<<static_cast<unsigned int>((B_c * ns * mr + 255) / 256), 256, 0, ctx.stream()>>>(
                B_c, ne, ns, s0, k_tot, 0, k_tot, rank, olr_lin[ch].data(), nullptr, envr.data(),
                nullptr, plr);
      }

      g_ch_v[ch] = make_device_arena_matrix<T>(arena, B_c * ns, d_g);
      fir_slater::gather_spin_rows_kernel<T>
          <<<static_cast<unsigned int>((g_ch_v[ch].size() + 255) / 256), 256, 0, ctx.stream()>>>(
              B_c, ne, ns, s0, d_g, g_final.data(), g_ch_v[ch].data());
      o1_pre_env[ch] = make_device_arena_matrix<T>(arena, B_c * ns, m1);
      const auto& o1_ref = lay_.orbital_1e[ch];
      blas::gemm<T>(ctx, g_ch_v[ch], ConstDeviceMatrixView<T>(P + o1_ref.off_w, d_g, m1),
                    o1_pre_env[ch]);
      if (iso_1e && need_grad) env1_saved[ch] = make_device_arena_matrix<T>(arena, B_c * ns, m1);
      if (fast_1e_fuse) {
        fir_nbr::launch_fir_iso_env_1e_and_lowrank_A_primal<T>(
            ctx, B_c, ne, s0, lay_.env_1e_spec, ch, k_tot, 0, k_tot, rank, m1,
            cfg_.envelope_cutoff, P, o1_ref.has_bias ? (P + o1_ref.off_b) : nullptr, d_r_ae,
            o1_pre_env[ch].data(), plr, P + lay_.off_lowrank_v, o1_pre_env[ch].data(),
            env1_saved[ch].empty() ? nullptr : env1_saved[ch].data(), full_A);
      } else {
        DeviceArenaScope e1_tmp(arena);
        DeviceMatrixView<T> env1 = make_device_arena_matrix<T>(arena, B_c * ns, m1);
        fir_nbr::eval_fir_envelope_primal<T>(ctx, arena, B_c, ne, s0, lay_.env_1e_spec, ch,
                                             cfg_.envelope_cutoff, P, d_ae, d_r_ae, env1);
        fir_slater::scatter_orb_env_slice_kernel<T>
            <<<static_cast<unsigned int>((B_c * ns * m1 + 255) / 256), 256, 0, ctx.stream()>>>(
                B_c, ne, ns, s0, k_tot, 0, k_tot, ne, o1_pre_env[ch].data(),
                o1_ref.has_bias ? (P + o1_ref.off_b) : nullptr, env1.data(), o1_pre_env[ch].data(),
                full_A);
      }
    }

    if (!fast_1e_fuse) {
      fir_slater::assemble_lowrank_A_kernel<T>
          <<<static_cast<unsigned int>((M_all * ne * ne + 255) / 256), 256, 0, ctx.stream()>>>(
              B_c, k_tot, ne, rank, plr, P + lay_.off_lowrank_v, full_A);
    }
  }

  const double inv_denom =
      1.0 / static_cast<double>(B_total * lay_.num_states * cfg_.determinants * ne * ne);
  T* cot_A = need_grad ? arena.alloc<T>(M_all * ne * ne) : nullptr;
  double* d_loss_b = arena.alloc<double>(B_c);
  fir_slater::fir_orb_mse_loss_cot_warp_kernel<T>
      <<<static_cast<unsigned int>((B_c * 32 + 127) / 128), 128, 0, ctx.stream()>>>(
          B_c, lay_.num_states, cfg_.determinants, ne, sys_.n_alpha(), sys_.n_beta(), inv_denom,
          full_A, d_target_alpha_c, d_target_beta_c, cot_A, d_loss_b);

  if (need_grad) {
    DeviceMatrixView<T> dg_cur = make_device_arena_matrix<T>(arena, B_c * ne, d_g);
    DeviceMatrixView<T> da_cur = make_device_arena_matrix<T>(arena, B_c * ne, d_a);
    FERMINET_CUDA_CHECK(cudaMemsetAsync(dg_cur.data(), 0, dg_cur.size() * sizeof(T), ctx.stream()));
    FERMINET_CUDA_CHECK(cudaMemsetAsync(da_cur.data(), 0, da_cur.size() * sizeof(T), ctx.stream()));

    {
      ScopedHighPrecisionMatmul hp_guard(ctx);
      T* dP = arena.alloc<T>(M_all * ne * rank);
      fir_slater::lowrank_dP_kernel<T>
          <<<static_cast<unsigned int>((M_all * ne * rank + 255) / 256), 256, 0, ctx.stream()>>>(
              B_c, k_tot, ne, rank, cot_A, P + lay_.off_lowrank_v, dP);

      const std::size_t sz_v = k_tot * rank * ne;
      T* dV_b = arena.alloc<T>(B_c * sz_v);
      blas::gemm_strided_batched<T>(
          ctx, blas::Transpose::kTrans, blas::Transpose::kNoTrans, rank, ne, ne, T(1), plr, rank,
          static_cast<long long>(ne * rank), cot_A, ne, static_cast<long long>(ne * ne), T(0), dV_b,
          ne, static_cast<long long>(rank * ne), M_all);
      detail::commit_per_walker_param_block<T>(ctx, B_c, B_total, dV_b, lay_.off_lowrank_v, sz_v,
                                               nullptr, d_grad_params_acc, {}, nullptr,
                                               lay_.blk_lowrank_v);

      for (std::size_t ch = 0; ch < n_ch; ++ch) {
        const std::size_t ns = lay_.active_spin_counts[ch];
        const std::size_t s0 = lay_.active_spin_offsets[ch];
        const std::size_t m1 = k_tot * ne;
        const std::size_t mr = k_tot * rank;

        DeviceArenaScope ch_scope(arena);
        DeviceMatrixView<T> dY1 = make_device_arena_matrix<T>(arena, B_c * ns, m1);
        DeviceMatrixView<T> dX1 = make_device_arena_matrix<T>(arena, B_c * ns, m1);
        fir_slater::gather_dorb_channel_slice_kernel<T>
            <<<static_cast<unsigned int>((B_c * ns * m1 + 255) / 256), 256, 0, ctx.stream()>>>(
                B_c, ne, ns, s0, k_tot, 0, k_tot, ne, cot_A, dY1.data());
        fir_nbr::eval_fir_envelope_vjp<T>(
            ctx, arena, B_c, B_total, ne, s0, lay_.env_1e_spec, ch, cfg_.envelope_cutoff, P, d_ae,
            d_r_ae, o1_pre_env[ch], dY1, dX1, d_grad_params_acc, {}, nullptr, nullptr,
            env1_saved[ch].empty() ? nullptr : env1_saved[ch].data());
        DeviceMatrixView<T> dg_ch = make_device_arena_matrix<T>(arena, B_c * ns, d_g);
        const auto& o1_ref = lay_.orbital_1e[ch];
        detail::linear_vjp_chunked<T>(
            ctx, B_c, B_total, ns, g_ch_v[ch], ConstDeviceMatrixView<T>(P + o1_ref.off_w, d_g, m1),
            dX1, dg_ch, DeviceMatrixView<T>(d_grad_params_acc + o1_ref.off_w, d_g, m1),
            o1_ref.has_bias ? (d_grad_params_acc + o1_ref.off_b) : nullptr, true, false, nullptr,
            o1_ref.blk_idx, o1_ref.has_bias, {}, o1_ref.off_w, o1_ref.has_bias ? o1_ref.off_b : 0,
            nullptr);
        fir_slater::scatter_add_spin_rows_kernel<T>
            <<<static_cast<unsigned int>((dg_ch.size() + 255) / 256), 256, 0, ctx.stream()>>>(
                B_c, ne, ns, s0, d_g, dg_ch.data(), dg_cur.data());

        DeviceMatrixView<T> dYr = make_device_arena_matrix<T>(arena, B_c * ns, mr);
        DeviceMatrixView<T> dXr = make_device_arena_matrix<T>(arena, B_c * ns, mr);
        fir_slater::gather_dorb_channel_slice_kernel<T>
            <<<static_cast<unsigned int>((B_c * ns * mr + 255) / 256), 256, 0, ctx.stream()>>>(
                B_c, ne, ns, s0, k_tot, 0, k_tot, rank, dP, dYr.data());
        fir_nbr::eval_fir_envelope_vjp<T>(
            ctx, arena, B_c, B_total, ne, s0, lay_.env_lr_spec, ch, cfg_.envelope_cutoff, P, d_ae,
            d_r_ae, olr_lin[ch], dYr, dXr, d_grad_params_acc, {}, nullptr, nullptr,
            envr_saved[ch].empty() ? nullptr : envr_saved[ch].data());
        DeviceMatrixView<T> da_ch = make_device_arena_matrix<T>(arena, B_c * ns, d_a);
        const auto& olr_ref = lay_.orbital_lr[ch];
        detail::linear_vjp_chunked<T>(
            ctx, B_c, B_total, ns, a_ch_v[ch], ConstDeviceMatrixView<T>(P + olr_ref.off_w, d_a, mr),
            dXr, da_ch, DeviceMatrixView<T>(d_grad_params_acc + olr_ref.off_w, d_a, mr), nullptr,
            true, false, nullptr, olr_ref.blk_idx, false, {}, olr_ref.off_w, 0, nullptr);
        fir_slater::scatter_add_spin_rows_kernel<T>
            <<<static_cast<unsigned int>((da_ch.size() + 255) / 256), 256, 0, ctx.stream()>>>(
                B_c, ne, ns, s0, d_a, da_ch.data(), da_cur.data());
      }
    }

    DeviceMatrixView<T> dg0 = make_device_arena_matrix<T>(arena, B_c * ne, d_g);
    FERMINET_CUDA_CHECK(cudaMemsetAsync(dg0.data(), 0, dg0.size() * sizeof(T), ctx.stream()));
    DeviceMatrixView<T> dQ_tmp = make_device_arena_matrix<T>(arena, B_c * ne, d_qk);
    DeviceMatrixView<T> dK_tmp = make_device_arena_matrix<T>(arena, B_c * ne, d_qk);
    DeviceMatrixView<T> dV_tmp = make_device_arena_matrix<T>(arena, B_c * ne, d_a);
    DeviceMatrixView<T> da_tmp = make_device_arena_matrix<T>(arena, B_c * ne, d_a);
    DeviceMatrixView<T> dz_a = make_device_arena_matrix<T>(arena, B_c * ne, d_a);
    DeviceMatrixView<T> dg_pre = make_device_arena_matrix<T>(arena, B_c * ne, d_g);
    DeviceMatrixView<T> dg_in = make_device_arena_matrix<T>(arena, B_c * ne, d_g);
    T* dB_dir_tmp = (g.E_dir_alloc > 0) ? arena.alloc<T>(g.E_dir_alloc * H) : nullptr;

    std::size_t rev_d = n_dense;
    for (std::size_t t = L; t-- > 0;) {
      if (rev_d > 0 && lay_.dense_steps[rev_d - 1] == t) {
        --rev_d;
        const auto& da = lay_.dense_attn[rev_d];
        const auto& dm = lay_.dense_mlp[rev_d];

        DeviceMatrixView<T> da_pre = da_cur;
        if (cfg_.use_layer_norm) {
          launch_rmsnorm_vjp_commit<T>(ctx, arena, B_c, B_total, ne, d_a, da_prenorm[rev_d].data(),
                                       P, lay_.dense_norm_a[rev_d], da_cur.data(), da_tmp.data(),
                                       true, d_grad_params_acc, {}, nullptr, nullptr);
          da_pre = da_tmp;
        }
        tanh_res_g0_vjp_kernel<T>
            <<<static_cast<unsigned int>((B_c * ne * d_a + 255) / 256), 256, 0, ctx.stream()>>>(
                B_c * ne, d_a, da_pre.data(), dm_tanh[rev_d].data(), nullptr, dz_a.data(),
                da_cur.data(), nullptr);

        detail::linear_vjp_chunked<T>(
            ctx, B_c, B_total, ne, g_post[t], ConstDeviceMatrixView<T>(P + dm.w_ga.off_w, d_g, d_a),
            dz_a, dg_cur, DeviceMatrixView<T>(d_grad_params_acc + dm.w_ga.off_w, d_g, d_a),
            d_grad_params_acc + dm.off_b_a, true, true, nullptr, dm.w_ga.blk_idx, true, {},
            dm.w_ga.off_w, dm.off_b_a, nullptr);
        detail::linear_vjp_chunked<T>(
            ctx, B_c, B_total, ne, da_after_attn[rev_d],
            ConstDeviceMatrixView<T>(P + dm.w_aa.off_w, d_a, d_a), dz_a, da_cur,
            DeviceMatrixView<T>(d_grad_params_acc + dm.w_aa.off_w, d_a, d_a), nullptr, true, true,
            nullptr, dm.w_aa.blk_idx, false, {}, dm.w_aa.off_w, 0, nullptr);

        fir_attn::launch_fir_attn_vjp_csr<T>(
            ctx, arena, g, H, cfg_.qk_dim, cfg_.heads_dim, B_stride, (1 + rev_d) * H,
            dq_mat[rev_d].data(), dk_mat[rev_d].data(), dv_mat[rev_d].data(), da_cur.data(),
            d_alpha_self[rev_d], d_alpha_edge[rev_d], nullptr, dQ_tmp.data(), dK_tmp.data(),
            dV_tmp.data(), dB_dir_tmp);
        fir_attn::launch_fir_pair_w_vjp_kfac_csr<T>(
            ctx, arena, g, B_total, lay_.m_rep_ee, H, da.pair_w, pair_f_ee_u, nullptr, dB_dir_tmp,
            d_grad_params_acc, {}, nullptr, nullptr);

        detail::linear_vjp_chunked<T>(
            ctx, B_c, B_total, ne, g_post[t], ConstDeviceMatrixView<T>(P + da.q_w.off_w, d_g, d_qk),
            dQ_tmp, dg_cur, DeviceMatrixView<T>(d_grad_params_acc + da.q_w.off_w, d_g, d_qk),
            nullptr, true, true, nullptr, da.q_w.blk_idx, false, {}, da.q_w.off_w, 0, nullptr);
        detail::linear_vjp_chunked<T>(
            ctx, B_c, B_total, ne, da_in[rev_d],
            ConstDeviceMatrixView<T>(P + da.q_w_a.off_w, d_a, d_qk), dQ_tmp, da_cur,
            DeviceMatrixView<T>(d_grad_params_acc + da.q_w_a.off_w, d_a, d_qk), nullptr, true, true,
            nullptr, da.q_w_a.blk_idx, false, {}, da.q_w_a.off_w, 0, nullptr);
        detail::linear_vjp_chunked<T>(
            ctx, B_c, B_total, ne, g_post[t], ConstDeviceMatrixView<T>(P + da.k_w.off_w, d_g, d_qk),
            dK_tmp, dg_cur, DeviceMatrixView<T>(d_grad_params_acc + da.k_w.off_w, d_g, d_qk),
            nullptr, true, true, nullptr, da.k_w.blk_idx, false, {}, da.k_w.off_w, 0, nullptr);
        detail::linear_vjp_chunked<T>(
            ctx, B_c, B_total, ne, g_post[t], ConstDeviceMatrixView<T>(P + da.v_w.off_w, d_g, d_a),
            dV_tmp, dg_cur, DeviceMatrixView<T>(d_grad_params_acc + da.v_w.off_w, d_g, d_a),
            nullptr, true, true, nullptr, da.v_w.blk_idx, false, {}, da.v_w.off_w, 0, nullptr);
      } else if (t == 0) {
        DeviceMatrixView<T> da_pre = da_cur;
        if (cfg_.use_layer_norm) {
          launch_rmsnorm_vjp_commit<T>(ctx, arena, B_c, B_total, ne, d_a, a0_prenorm.data(), P,
                                       lay_.norm_a0, da_cur.data(), da_tmp.data(), true,
                                       d_grad_params_acc, {}, nullptr, nullptr);
          da_pre = da_tmp;
        }
        const auto& a0 = lay_.attn_l0;
        fir_attn::launch_fir_attn_vjp_csr<T>(
            ctx, arena, g, H, cfg_.qk_dim, cfg_.heads_dim, B_stride, 0, q0.data(), k0.data(),
            v0.data(), da_pre.data(), alpha_self0, alpha_edge0, nullptr, dQ_tmp.data(),
            dK_tmp.data(), dV_tmp.data(), dB_dir_tmp);
        fir_attn::launch_fir_pair_w_vjp_kfac_csr<T>(
            ctx, arena, g, B_total, lay_.m_rep_ee, H, a0.pair_w, pair_f_ee_u, nullptr, dB_dir_tmp,
            d_grad_params_acc, {}, nullptr, nullptr);

        detail::linear_vjp_chunked<T>(
            ctx, B_c, B_total, ne, g_post[0], ConstDeviceMatrixView<T>(P + a0.q_w.off_w, d_g, d_qk),
            dQ_tmp, dg_cur, DeviceMatrixView<T>(d_grad_params_acc + a0.q_w.off_w, d_g, d_qk),
            nullptr, true, true, nullptr, a0.q_w.blk_idx, false, {}, a0.q_w.off_w, 0, nullptr);
        detail::linear_vjp_chunked<T>(
            ctx, B_c, B_total, ne, g_post[0], ConstDeviceMatrixView<T>(P + a0.k_w.off_w, d_g, d_qk),
            dK_tmp, dg_cur, DeviceMatrixView<T>(d_grad_params_acc + a0.k_w.off_w, d_g, d_qk),
            nullptr, true, true, nullptr, a0.k_w.blk_idx, false, {}, a0.k_w.off_w, 0, nullptr);
        detail::linear_vjp_chunked<T>(
            ctx, B_c, B_total, ne, g_post[0], ConstDeviceMatrixView<T>(P + a0.v_w.off_w, d_g, d_a),
            dV_tmp, dg_cur, DeviceMatrixView<T>(d_grad_params_acc + a0.v_w.off_w, d_g, d_a),
            nullptr, true, true, nullptr, a0.v_w.blk_idx, false, {}, a0.v_w.off_w, 0, nullptr);
      }

      const std::size_t n_mlp = lay_.mlp[t].size();
      if (n_mlp == 0) continue;

      DeviceMatrixView<T> dpre = dg_cur;
      if (cfg_.use_layer_norm) {
        launch_rmsnorm_vjp_commit<T>(ctx, arena, B_c, B_total, ne, d_g, g_prenorm[t].data(), P,
                                     lay_.norm_g[t], dg_cur.data(), dg_pre.data(), true,
                                     d_grad_params_acc, {}, nullptr, nullptr);
        dpre = dg_pre;
      }

      DeviceArenaScope mlp_vjp_scope(arena);
      if (t > 0) {
        T* dg0_scale_b = arena.alloc<T>(B_c * d_g);
        g0_scale_per_walker_grad_kernel<T>
            <<<static_cast<unsigned int>((B_c * d_g + 255) / 256), 256, 0, ctx.stream()>>>(
                B_c, ne, d_g, dpre.data(), g0.data(), dg0_scale_b);
        detail::commit_per_walker_param_block<T>(ctx, B_c, B_total, dg0_scale_b,
                                                 lay_.g0_scale[t - 1].off, d_g, nullptr,
                                                 d_grad_params_acc, {}, nullptr,
                                                 lay_.g0_scale[t - 1].blk_idx);
      }

      DeviceMatrixView<T> dz = make_device_arena_matrix<T>(arena, B_c * ne, d_g);
      const T* gs_ptr = (t > 0) ? (P + lay_.g0_scale[t - 1].off) : nullptr;
      tanh_res_g0_vjp_kernel<T>
          <<<static_cast<unsigned int>((B_c * ne * d_g + 255) / 256), 256, 0, ctx.stream()>>>(
              B_c * ne, d_g, dpre.data(), mlp_y[t][n_mlp - 1].data(), gs_ptr, dz.data(),
              dg_in.data(), dg0.data());

      ConstDeviceMatrixView<T> g_in_mat = (t == 0) ? g0 : g_post[t - 1];
      for (std::size_t p = n_mlp; p-- > 0;) {
        const auto& mr = lay_.mlp[t][p];
        ConstDeviceMatrixView<T> X_p =
            (p == 0) ? g_in_mat : ConstDeviceMatrixView<T>(mlp_y[t][p - 1]);
        DeviceMatrixView<T> dW_p(d_grad_params_acc + mr.off_w, mr.in_dim, mr.out_dim);
        T* db_p = d_grad_params_acc + mr.off_b;
        if (p == 0) {
          detail::linear_vjp_chunked<T>(
              ctx, B_c, B_total, ne, X_p,
              ConstDeviceMatrixView<T>(P + mr.off_w, mr.in_dim, mr.out_dim), dz, dg_in, dW_p, db_p,
              true, true, nullptr, mr.blk_idx, true, {}, mr.off_w, mr.off_b, nullptr);
        } else {
          DeviceMatrixView<T> dx = make_device_arena_matrix<T>(arena, B_c * ne, mr.in_dim);
          detail::linear_vjp_chunked<T>(
              ctx, B_c, B_total, ne, X_p,
              ConstDeviceMatrixView<T>(P + mr.off_w, mr.in_dim, mr.out_dim), dz, dx, dW_p, db_p,
              true, false, nullptr, mr.blk_idx, true, {}, mr.off_w, mr.off_b, nullptr);
          cuda_tanh_vjp_from_output<T>(ctx, mlp_y[t][p - 1].data(), dx.data(), dx.data(), dx.size(),
                                       false);
          dz = dx;
        }
      }
      FERMINET_CUDA_CHECK(cudaMemcpyAsync(dg_cur.data(), dg_in.data(), dg_cur.size() * sizeof(T),
                                          cudaMemcpyDeviceToDevice, ctx.stream()));
    }

    add_vec_inplace_kernel<T>
        <<<static_cast<unsigned int>((dg0.size() + 255) / 256), 256, 0, ctx.stream()>>>(
            dg0.size(), dg_cur.data(), dg0.data());

    if (g.has_en_cutoff) {
      fir_nbr::launch_sparse_embed_vjp_kfac<T>(ctx, B_c, B_total, g, d_atom, lay_.feat_spec.d1_in,
                                               d_g, lay_.embed, d_spins_.data(), f_en_val, dg0,
                                               d_grad_params_acc, {}, nullptr, nullptr);
    } else {
      detail::linear_vjp_chunked<T>(
          ctx, B_c, B_total, ne, feat_dense,
          ConstDeviceMatrixView<T>(P + lay_.embed.off_w, d_in, d_g), dg0, DeviceMatrixView<T>{},
          DeviceMatrixView<T>(d_grad_params_acc + lay_.embed.off_w, d_in, d_g), nullptr, true,
          false, nullptr, lay_.embed.blk_idx, false, {}, lay_.embed.off_w, 0, nullptr);
    }
  }

  std::vector<double> h_loss(B_c, 0.0);
  FERMINET_CUDA_CHECK(cudaMemcpyAsync(h_loss.data(), d_loss_b, B_c * sizeof(double),
                                      cudaMemcpyDeviceToHost, ctx.stream()));
  ctx.synchronize();
  double sum_loss = 0.0;
  for (double v : h_loss) sum_loss += v;
  return sum_loss;
}

template <typename T>
double GpuFirNodusFormer<T>::eval_orbitals_mse_grad_batch(CudaContext& ctx,
                                                          std::size_t B,
                                                          const T* d_R,
                                                          const T* d_target_alpha,
                                                          const T* d_target_beta,
                                                          T* d_grad_params_out) const {
  ctx.bind_device();
  if (d_grad_params_out != nullptr && num_params_ > 0) {
    FERMINET_CUDA_CHECK(
        cudaMemsetAsync(d_grad_params_out, 0, num_params_ * sizeof(T), ctx.stream()));
  }
  if (B == 0) return 0.0;

  const std::size_t D = sys_.coord_dim();
  const std::size_t n_alpha = sys_.n_alpha();
  const std::size_t n_beta = sys_.n_beta();
  const std::size_t s_a = lay_.num_states * n_alpha * n_alpha;
  const std::size_t s_b = lay_.num_states * n_beta * n_beta;
  const unsigned mode = d_grad_params_out ? 1u : 0u;

  double total_loss = 0.0;
  this->walker_chunks(ctx, B, this->vjp_chunk_size(), this->Pretrain, mode,
                      [&](std::size_t b0, std::size_t B_c) {
                        const T* ta_c =
                            (d_target_alpha != nullptr) ? (d_target_alpha + b0 * s_a) : nullptr;
                        const T* tb_c =
                            (d_target_beta != nullptr) ? (d_target_beta + b0 * s_b) : nullptr;
                        total_loss += eval_orbitals_mse_grad_chunk(ctx, B_c, B, d_R + b0 * D, ta_c,
                                                                   tb_c, d_grad_params_out);
                      });
  return total_loss;
}

// =============================================================================
// Explicit Instantiations (`float` and `double`)
// =============================================================================

template class GpuFirNodusFormer<float>;
template class GpuFirNodusFormer<double>;

}  // namespace ferminet::cuda
