#pragma once

#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <cusolverDn.h>

#include <cstddef>
#include <string>
#include <utility>

#include "ferminet/cuda/buffer.hpp"

namespace ferminet::cuda {

namespace detail {
void check_cublas_call(cublasStatus_t st, const char* expr, const char* file, int line);
void check_cusolver_call(cusolverStatus_t st, const char* expr, const char* file, int line);
}  // namespace detail

#define FERMINET_CUBLAS_CHECK(expr) \
  ::ferminet::cuda::detail::check_cublas_call((expr), #expr, __FILE__, __LINE__)

#define FERMINET_CUSOLVER_CHECK(expr) \
  ::ferminet::cuda::detail::check_cusolver_call((expr), #expr, __FILE__, __LINE__)

enum class MatmulPrecision {
  kPedanticFp32 = 0,  ///< Strict IEEE-754 FP32 FMA (`CUBLAS_PEDANTIC_MATH`, 82.6 TFLOPS on RTX 4090!)
  kDefaultFp32 = 1,   ///< cuBLAS default IEEE FP32 (`CUBLAS_DEFAULT_MATH`)
  kTensorTf32 = 2,    ///< Optional TensorCore TF32 (`CUBLAS_TF32_TENSOR_OP_MATH`)
};

struct CudaDeviceProps {
  int device_id = 0;
  std::string name;
  int major = 0;
  int minor = 0;
  int sm_count = 0;
  std::size_t total_vram_bytes = 0;
  std::size_t shared_mem_per_block = 0;
  std::size_t shared_mem_per_block_optin = 0;
  std::size_t l2_cache_bytes = 0;
};

int device_count();
CudaDeviceProps query_device_props(int device_id = 0);

/// Persistent single-GPU execution context owning a `cudaStream_t`, `cublasHandle_t`,
/// `cusolverDnHandle_t`, a zero-`cudaMalloc` `DeviceArena`, and a pinned host staging buffer.
class CudaContext {
 public:
  explicit CudaContext(int device_id = 0,
                       std::size_t initial_arena_bytes = 256ULL * 1024ULL * 1024ULL,
                       MatmulPrecision precision = MatmulPrecision::kPedanticFp32);

  ~CudaContext();

  CudaContext(const CudaContext&) = delete;
  CudaContext& operator=(const CudaContext&) = delete;

  int device_id() const noexcept { return device_id_; }
  const CudaDeviceProps& props() const noexcept { return props_; }
  cudaStream_t stream() const noexcept { return stream_; }
  cublasHandle_t cublas() const noexcept { return cublas_; }
  cusolverDnHandle_t cusolver() const noexcept { return cusolver_; }

  DeviceArena& arena() noexcept { return arena_; }
  PinnedHostBuffer<std::uint8_t>& pinned_staging() noexcept { return staging_; }

  template <typename T>
  T* staging_ptr(std::size_t count) {
    staging_.resize(count * sizeof(T));
    return reinterpret_cast<T*>(staging_.data());
  }

  void set_matmul_precision(MatmulPrecision mode);
  MatmulPrecision matmul_precision() const noexcept { return precision_; }

  void synchronize() const;

  std::pair<std::size_t, std::size_t> free_and_total_vram() const;

 private:
  int device_id_ = 0;
  CudaDeviceProps props_{};
  cudaStream_t stream_ = nullptr;
  cublasHandle_t cublas_ = nullptr;
  cusolverDnHandle_t cusolver_ = nullptr;
  MatmulPrecision precision_ = MatmulPrecision::kPedanticFp32;
  DeviceArena arena_;
  PinnedHostBuffer<std::uint8_t> staging_;
};

}  // namespace ferminet::cuda
