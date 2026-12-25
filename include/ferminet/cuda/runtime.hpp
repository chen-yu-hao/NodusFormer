#pragma once

#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <cusolverDn.h>

#include <cstddef>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <type_traits>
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
  void bind_device() const;
  const CudaDeviceProps& props() const noexcept { return props_; }
  cudaStream_t stream() const noexcept { return stream_; }
  cublasHandle_t cublas() const noexcept { return cublas_; }
  cusolverDnHandle_t cusolver() const noexcept { return cusolver_; }

  DeviceArena& arena() noexcept { return arena_; }
  PinnedHostBuffer<std::uint8_t>& pinned_staging() noexcept { return staging_; }
  std::recursive_mutex& mutex() const noexcept { return mu_; }

  template <typename T>
  T* staging_ptr(std::size_t count) {
    if (count > std::numeric_limits<std::size_t>::max() / sizeof(T)) {
      throw std::overflow_error("CudaContext::staging_ptr byte size overflow");
    }
    staging_.resize(count * sizeof(T));
    return reinterpret_cast<T*>(staging_.data());
  }

  // Execute per-walker projections `[planes * tokens, in_dim] x [in_dim, out_dim]` in a single
  // zero-copy `cublasSgemmStridedBatched` launch (`strideW = 0`), safe inside or outside stream capture.
  void project_walkers_fp32(ConstDeviceJetView<float> x, ConstDeviceMatrixView<float> w,
                            DeviceJetView<float> y);

  void set_matmul_precision(MatmulPrecision mode);
  bool set_matmul_precision_nothrow(MatmulPrecision mode) noexcept;
  MatmulPrecision matmul_precision() const noexcept { return precision_; }

  const float* ones_f32(std::size_t count);
  const double* ones_f64(std::size_t count);

  template <typename T>
  const T* ones_ptr(std::size_t count) {
    if constexpr (std::is_same_v<T, float>) {
      return ones_f32(count);
    } else {
      return ones_f64(count);
    }
  }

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
  DeviceBuffer<float> ones_f32_;
  DeviceBuffer<double> ones_f64_;
  mutable std::recursive_mutex mu_;
};

/// RAII guard that locks `ctx.mutex()` and binds the calling thread to `ctx.device_id()`.
class ScopedCudaContextLock {
 public:
  explicit ScopedCudaContextLock(const CudaContext& ctx) : lock_(ctx.mutex()) {
    ctx.bind_device();
  }

  ScopedCudaContextLock(const ScopedCudaContextLock&) = delete;
  ScopedCudaContextLock& operator=(const ScopedCudaContextLock&) = delete;

 private:
  std::lock_guard<std::recursive_mutex> lock_;
};

/// RAII guard that temporarily switches `ctx` to `mode` if different.
class ScopedMatmulPrecision {
 public:
  ScopedMatmulPrecision(CudaContext& ctx, MatmulPrecision mode)
      : ctx_(ctx), prev_(ctx.matmul_precision()) {
    if (prev_ != mode) ctx_.set_matmul_precision(mode);
  }
  ~ScopedMatmulPrecision() noexcept {
    if (ctx_.matmul_precision() != prev_) {
      (void)ctx_.set_matmul_precision_nothrow(prev_);
    }
  }
  ScopedMatmulPrecision(const ScopedMatmulPrecision&) = delete;
  ScopedMatmulPrecision& operator=(const ScopedMatmulPrecision&) = delete;

 private:
  CudaContext& ctx_;
  MatmulPrecision prev_;
};

/// RAII guard that upgrades `kTensorTf32` to IEEE FP32 (`kDefaultFp32`) for critical orbital/Slater
/// GEMMs (matching JAX `lax.Precision.HIGHEST`), while remaining a zero-cost no-op in FP32/FP64 modes.
class ScopedHighPrecisionMatmul {
 public:
  explicit ScopedHighPrecisionMatmul(CudaContext& ctx)
      : ctx_(ctx), prev_(ctx.matmul_precision()) {
    if (prev_ == MatmulPrecision::kTensorTf32) {
      ctx_.set_matmul_precision(MatmulPrecision::kDefaultFp32);
    }
  }
  ~ScopedHighPrecisionMatmul() noexcept {
    if (prev_ == MatmulPrecision::kTensorTf32) {
      (void)ctx_.set_matmul_precision_nothrow(prev_);
    }
  }
  ScopedHighPrecisionMatmul(const ScopedHighPrecisionMatmul&) = delete;
  ScopedHighPrecisionMatmul& operator=(const ScopedHighPrecisionMatmul&) = delete;

 private:
  CudaContext& ctx_;
  MatmulPrecision prev_;
};

/// Move-only RAII wrapper for `cudaEvent_t`.
class CudaEventHandle {
 public:
  CudaEventHandle() noexcept = default;
  explicit CudaEventHandle(unsigned flags) { ensure_created(flags); }
  ~CudaEventHandle() noexcept { reset(); }

  CudaEventHandle(CudaEventHandle&& other) noexcept : ev_(other.ev_) { other.ev_ = nullptr; }
  CudaEventHandle& operator=(CudaEventHandle&& other) noexcept {
    if (this != &other) {
      reset();
      ev_ = other.ev_;
      other.ev_ = nullptr;
    }
    return *this;
  }

  CudaEventHandle(const CudaEventHandle&) = delete;
  CudaEventHandle& operator=(const CudaEventHandle&) = delete;

  void reset() noexcept {
    if (ev_ != nullptr) {
      (void)cudaEventDestroy(ev_);
      ev_ = nullptr;
    }
  }

  void ensure_created(unsigned flags = cudaEventDisableTiming) {
    if (ev_ == nullptr) {
      FERMINET_CUDA_CHECK(cudaEventCreateWithFlags(&ev_, flags));
    }
  }

  void record(cudaStream_t stream) {
    ensure_created();
    FERMINET_CUDA_CHECK(cudaEventRecord(ev_, stream));
  }

  void synchronize() const {
    if (ev_ != nullptr) {
      FERMINET_CUDA_CHECK(cudaEventSynchronize(ev_));
    }
  }

  float elapsed_ms(const CudaEventHandle& start) const {
    float ms = 0.0f;
    FERMINET_CUDA_CHECK(cudaEventElapsedTime(&ms, start.ev_, ev_));
    return ms;
  }

  cudaEvent_t get() const noexcept { return ev_; }
  explicit operator bool() const noexcept { return ev_ != nullptr; }

 private:
  cudaEvent_t ev_ = nullptr;
};

/// Move-only RAII wrapper for `cudaGraph_t`.
class CudaGraphHandle {
 public:
  CudaGraphHandle() noexcept = default;
  explicit CudaGraphHandle(cudaGraph_t g) noexcept : graph_(g) {}
  ~CudaGraphHandle() noexcept { reset(); }

  CudaGraphHandle(CudaGraphHandle&& other) noexcept : graph_(other.graph_) {
    other.graph_ = nullptr;
  }
  CudaGraphHandle& operator=(CudaGraphHandle&& other) noexcept {
    if (this != &other) {
      reset();
      graph_ = other.graph_;
      other.graph_ = nullptr;
    }
    return *this;
  }

  CudaGraphHandle(const CudaGraphHandle&) = delete;
  CudaGraphHandle& operator=(const CudaGraphHandle&) = delete;

  void reset() noexcept {
    if (graph_ != nullptr) {
      (void)cudaGraphDestroy(graph_);
      graph_ = nullptr;
    }
  }

  cudaGraphExec_t instantiate() const {
    cudaGraphExec_t exec = nullptr;
    FERMINET_CUDA_CHECK(cudaGraphInstantiate(&exec, graph_, nullptr, nullptr, 0));
    return exec;
  }

  cudaGraph_t get() const noexcept { return graph_; }
  cudaGraph_t release() noexcept {
    cudaGraph_t g = graph_;
    graph_ = nullptr;
    return g;
  }
  explicit operator bool() const noexcept { return graph_ != nullptr; }

 private:
  cudaGraph_t graph_ = nullptr;
};

/// Exception-safe RAII guard for CUDA stream capture (`cudaStreamBeginCapture` / `EndCapture`).
class CudaGraphCapture {
 public:
  explicit CudaGraphCapture(cudaStream_t stream,
                            cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed)
      : stream_(stream), active_(true) {
    FERMINET_CUDA_CHECK(cudaStreamBeginCapture(stream_, mode));
  }

  ~CudaGraphCapture() noexcept {
    if (active_ && stream_ != nullptr) {
      cudaGraph_t abandoned = nullptr;
      (void)cudaStreamEndCapture(stream_, &abandoned);
      if (abandoned != nullptr) {
        (void)cudaGraphDestroy(abandoned);
      }
      active_ = false;
    }
  }

  CudaGraphCapture(const CudaGraphCapture&) = delete;
  CudaGraphCapture& operator=(const CudaGraphCapture&) = delete;

  CudaGraphHandle finish() {
    if (!active_) return CudaGraphHandle{};
    cudaGraph_t graph = nullptr;
    active_ = false;
    FERMINET_CUDA_CHECK(cudaStreamEndCapture(stream_, &graph));
    return CudaGraphHandle(graph);
  }

 private:
  cudaStream_t stream_ = nullptr;
  bool active_ = false;
};

/// Thread-safe, stream-capture-aware shared-memory configuration cache keyed by `(device_id, kernel_fn)`.
bool configure_kernel_smem_raw(const CudaContext& ctx,
                               const void* kernel_fn,
                               std::size_t smem_bytes,
                               bool max_carveout = true);

template <typename KernelFn>
inline bool configure_kernel_smem(const CudaContext& ctx,
                                  KernelFn kernel_fn,
                                  std::size_t smem_bytes,
                                  bool max_carveout = true) {
  return configure_kernel_smem_raw(ctx, reinterpret_cast<const void*>(kernel_fn), smem_bytes,
                                   max_carveout);
}

}  // namespace ferminet::cuda
