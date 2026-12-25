#pragma once

#include "ferminet/cuda/net.hpp"
#include "net_fir_nodusformer_attn.cuh"
#include "net_fir_nodusformer_jastrow.cuh"
#include "net_fir_nodusformer_nbr.cuh"
#include "net_fir_nodusformer_slater.cuh"
#include "net_tape.cuh"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

namespace ferminet::cuda {

namespace detail {

struct FirNodusFormerAccess {
  template <typename T>
  static const SystemSpec& sys(const GpuFirNodusFormer<T>& wf) noexcept {
    return wf.sys_;
  }
};

}  // namespace detail

namespace detail_fir {

inline constexpr bool kHasFirSlaterTapeHook = true;

struct FirRuntimeCaps {
  std::size_t ee_nbr = 0;
  std::size_t ee_upair = 0;
  std::size_t en_nbr = 0;
  std::size_t jas_upair = 0;
  bool can_overflow = false;
  bool tuned = false;
};

void set_runtime_caps(const void* key, const FirRuntimeCaps& c);
void erase_runtime_caps(const void* key) noexcept;
FirRuntimeCaps get_runtime_caps(const void* key,
                                std::size_t def_ee_nbr,
                                std::size_t def_ee_upair,
                                std::size_t def_en_nbr,
                                std::size_t def_jas_upair,
                                bool def_can_overflow);
bool maybe_expand_runtime_caps(const void* key,
                               std::size_t ne,
                               std::size_t na,
                               bool has_en,
                               bool need_sep_jas,
                               std::size_t cfg_ee_nbr,
                               std::size_t cfg_ee_upair,
                               std::size_t cfg_en_nbr,
                               std::size_t cfg_jas_upair,
                               bool cfg_can_overflow);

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
                                         const T* d_atoms);

template <typename Fn>
inline void run_with_capture_safe_caps(const void* key,
                                       std::size_t cfg_ee_nbr,
                                       std::size_t cfg_ee_upair,
                                       std::size_t cfg_en_nbr,
                                       std::size_t cfg_jas_upair,
                                       bool cfg_can_overflow,
                                       Fn&& fn) {
  const auto rc = get_runtime_caps(key, cfg_ee_nbr, cfg_ee_upair, cfg_en_nbr, cfg_jas_upair, cfg_can_overflow);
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
  set_runtime_caps(key, FirRuntimeCaps{cfg_ee_nbr, cfg_ee_upair, cfg_en_nbr, cfg_jas_upair, false, rc.tuned});
  try {
    fn();
  } catch (...) {
    set_runtime_caps(key, rc);
    throw;
  }
  set_runtime_caps(key, rc);
}

template <typename T>
__device__ __forceinline__ T ldg_t(const T* ptr) {
#if defined(__CUDA_ARCH__)
  return __ldg(ptr);
#else
  return *ptr;
#endif
}

template <typename T>
inline bool is_aligned16(const T* ptr) noexcept {
  return (ptr == nullptr) || ((reinterpret_cast<std::uintptr_t>(ptr) & 15u) == 0u);
}

template <typename T, int kLanes>
__device__ __forceinline__ T subwarp_sum_t(T v) {
#pragma unroll
  for (int offset = kLanes >> 1; offset > 0; offset >>= 1) {
    v += __shfl_xor_sync(0xffffffffu, v, offset, kLanes);
  }
  return v;
}

template <typename T>
void launch_rmsnorm_primal(CudaContext& ctx, const T* X, const T* gamma, T* Y, std::size_t rows, std::size_t C);

template <typename T>
void launch_fused_tanh_res_g0_rmsnorm_primal(CudaContext& ctx,
                                             const T* skip_in,
                                             const T* lin_in,
                                             const T* bias,
                                             const T* g0_in,
                                             const T* g0_scale,
                                             const T* norm_scale,
                                             T* tanh_out,
                                             T* pre_out,
                                             T* out,
                                             std::size_t rows,
                                             std::size_t C);

template <typename T>
void launch_fused_rmsnorm_tanh_res_g0_vjp(CudaContext& ctx,
                                          const T* prenorm,
                                          const T* norm_scale,
                                          const T* dy_in,
                                          const T* tanh_saved,
                                          const T* skip_in,
                                          const T* g0_in,
                                          const T* g0_scale,
                                          T* inv_rms_out,
                                          T* dz_out,
                                          T* dx_skip_out,
                                          T* dg0_acc,
                                          std::size_t rows,
                                          std::size_t C);

template <typename T>
void launch_tanh_add_bias(CudaContext& ctx, std::size_t rows, std::size_t C, const T* bias, T* mat);

template <typename T>
void launch_tanh_vjp_inplace(CudaContext& ctx, const T* y, T* dx, std::size_t n);

template <typename T>
ConstDeviceMatrixView<T> pack_w_qk(CudaContext& ctx,
                                   DeviceArena& arena,
                                   const T* w_q,
                                   const T* w_k,
                                   std::size_t d_g,
                                   std::size_t d_qk);

template <typename T>
void launch_split_qk(CudaContext& ctx,
                     const T* qk_in,
                     std::size_t rows,
                     std::size_t d_qk,
                     T q_scale,
                     T* q_out,
                     T* k_out);

template <typename T>
void launch_add_vec_inplace(CudaContext& ctx, std::size_t n, const T* src, T* dst);

}  // namespace detail_fir

}  // namespace ferminet::cuda
