#pragma once

#include <type_traits>

#include "ferminet/cuda/buffer.hpp"
#include "ferminet/cuda/runtime.hpp"

namespace ferminet::cuda::detail {

// A changed parameter vector can differ at millions of bytes. Vote once per
// block, preserving bitwise equality (including signed zeros and NaN payloads).
template <typename T>
__global__ void compare_tape_kernel(const T* positions, const T* R, std::size_t nr,
                                    const T* params, const T* current, std::size_t np,
                                    int* mismatch) {
  const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  bool different = false;
  if (i < nr + np) {
    const T a = i < nr ? positions[i] : params[i - nr];
    const T b = i < nr ? R[i] : current[i - nr];
    if constexpr (std::is_same_v<T, float>) {
      different = __float_as_uint(a) != __float_as_uint(b);
    } else {
      different = __double_as_longlong(a) != __double_as_longlong(b);
    }
  }
  if (__syncthreads_or(different) && threadIdx.x == 0) atomicExch(mismatch, 1);
}

template <typename T>
bool tape_inputs_match(CudaContext& ctx, const DeviceBuffer<T>& positions, const T* R,
                       const DeviceBuffer<T>& params, const T* current, DeviceBuffer<int>& flag) {
  const std::size_t n = positions.size() + params.size();
  if (!n) return true;
  flag.zero(ctx.stream());
  compare_tape_kernel<<<static_cast<unsigned int>((n + 255) / 256), 256, 0, ctx.stream()>>>(
      positions.data(), R, positions.size(), params.data(), current, params.size(), flag.data());
  FERMINET_CUDA_CHECK(cudaGetLastError());
  int mismatch = 0;
  flag.download(&mismatch, 1, ctx.stream());
  ctx.synchronize();
  return mismatch == 0;
}

}  // namespace ferminet::cuda::detail
