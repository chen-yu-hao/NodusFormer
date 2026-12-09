#include "ferminet/cuda/runtime.hpp"

#include <algorithm>
#include <cassert>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace ferminet::cuda {

namespace {
template <typename T>
__global__ void fill_constant_kernel(T* dst, std::size_t n, T val) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < n) dst[idx] = val;
}
}  // namespace

namespace detail {

namespace {
const char* cublas_status_string(cublasStatus_t st) noexcept {
  switch (st) {
    case CUBLAS_STATUS_SUCCESS: return "CUBLAS_STATUS_SUCCESS";
    case CUBLAS_STATUS_NOT_INITIALIZED: return "CUBLAS_STATUS_NOT_INITIALIZED";
    case CUBLAS_STATUS_ALLOC_FAILED: return "CUBLAS_STATUS_ALLOC_FAILED";
    case CUBLAS_STATUS_INVALID_VALUE: return "CUBLAS_STATUS_INVALID_VALUE";
    case CUBLAS_STATUS_ARCH_MISMATCH: return "CUBLAS_STATUS_ARCH_MISMATCH";
    case CUBLAS_STATUS_MAPPING_ERROR: return "CUBLAS_STATUS_MAPPING_ERROR";
    case CUBLAS_STATUS_EXECUTION_FAILED: return "CUBLAS_STATUS_EXECUTION_FAILED";
    case CUBLAS_STATUS_INTERNAL_ERROR: return "CUBLAS_STATUS_INTERNAL_ERROR";
    case CUBLAS_STATUS_NOT_SUPPORTED: return "CUBLAS_STATUS_NOT_SUPPORTED";
    default: return "CUBLAS_STATUS_UNKNOWN";
  }
}
}  // namespace

void check_cublas_call(cublasStatus_t st, const char* expr, const char* file, int line) {
  if (st != CUBLAS_STATUS_SUCCESS) {
    throw std::runtime_error(std::string("cuBLAS error at ") + file + ":" + std::to_string(line) +
                             " in `" + expr + "`: " + cublas_status_string(st) + " (" +
                             std::to_string(static_cast<int>(st)) + ")");
  }
}

void check_cusolver_call(cusolverStatus_t st, const char* expr, const char* file, int line) {
  if (st != CUSOLVER_STATUS_SUCCESS) {
    throw std::runtime_error(std::string("cuSOLVER error at ") + file + ":" + std::to_string(line) +
                             " in `" + expr + "`: code " + std::to_string(static_cast<int>(st)));
  }
}

}  // namespace detail

int device_count() {
  int n = 0;
  cudaError_t err = cudaGetDeviceCount(&n);
  if (err == cudaErrorNoDevice || err == cudaErrorInsufficientDriver) {
    (void)cudaGetLastError();
    return 0;
  }
  FERMINET_CUDA_CHECK(err);
  return n;
}

CudaDeviceProps query_device_props(int device_id) {
  cudaDeviceProp p{};
  FERMINET_CUDA_CHECK(cudaGetDeviceProperties(&p, device_id));
  CudaDeviceProps out;
  out.device_id = device_id;
  out.name = p.name;
  out.major = p.major;
  out.minor = p.minor;
  out.sm_count = p.multiProcessorCount;
  out.total_vram_bytes = p.totalGlobalMem;
  out.shared_mem_per_block = p.sharedMemPerBlock;
  out.shared_mem_per_block_optin = p.sharedMemPerBlockOptin;
  out.l2_cache_bytes = static_cast<std::size_t>(p.l2CacheSize);
  return out;
}

void CudaContext::bind_device() const {
  int cur_dev = -1;
  if (cudaGetDevice(&cur_dev) != cudaSuccess || cur_dev != device_id_) {
    FERMINET_CUDA_CHECK(cudaSetDevice(device_id_));
  }
}

void CudaContext::project_walkers_fp32(ConstDeviceJetView<float> x, ConstDeviceMatrixView<float> w,
                                       DeviceJetView<float> y) {
  assert(x.batch_size() == y.batch_size() && x.coord_dim() == y.coord_dim());
  assert(x.num_tokens() == y.num_tokens());
  assert(x.channels() == w.rows() && y.channels() == w.cols());
  assert(x.data() != y.data());
  if (x.empty() || y.empty()) return;
  bind_device();

  const std::size_t rows = x.num_planes() * x.num_tokens();
  const std::size_t k = x.channels();
  const std::size_t n = y.channels();
  if (k == 0) {
    FERMINET_CUDA_CHECK(cudaMemsetAsync(y.data(), 0, y.total_size() * sizeof(float), stream_));
    return;
  }

  const float one = 1.0f, zero = 0.0f;
  // Row-major Y[b] = X[b] * W  <=>  Col-major Y[b]^T = W^T * X[b]^T with `strideW = 0`:
  FERMINET_CUBLAS_CHECK(cublasSgemmStridedBatched(
      cublas_, CUBLAS_OP_N, CUBLAS_OP_N, static_cast<int>(n), static_cast<int>(rows),
      static_cast<int>(k), &one, w.data(), static_cast<int>(w.ld()), 0LL, x.data(),
      static_cast<int>(k), static_cast<long long>(x.walker_stride()), &zero, y.data(),
      static_cast<int>(n), static_cast<long long>(y.walker_stride()),
      static_cast<int>(x.batch_size())));
}

CudaContext::CudaContext(int device_id,
                         std::size_t initial_arena_bytes,
                         MatmulPrecision precision)
    : device_id_(device_id) {
  FERMINET_CUDA_CHECK(cudaSetDevice(device_id_));
  props_ = query_device_props(device_id_);

  try {
    FERMINET_CUDA_CHECK(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking));
    FERMINET_CUBLAS_CHECK(cublasCreate(&cublas_));
    FERMINET_CUBLAS_CHECK(cublasSetStream(cublas_, stream_));
    precision_ = static_cast<MatmulPrecision>(-1);
    set_matmul_precision(precision);

    FERMINET_CUSOLVER_CHECK(cusolverDnCreate(&cusolver_));
    FERMINET_CUSOLVER_CHECK(cusolverDnSetStream(cusolver_, stream_));

    if (initial_arena_bytes > 0) {
      void* p = arena_.allocate_bytes(initial_arena_bytes);
      (void)p;
      arena_.reset();
    }
    staging_.resize(4096);
    (void)ones_f32(524288);
    (void)ones_f64(131072);
  } catch (...) {
    if (cusolver_ != nullptr) {
      (void)cusolverDnDestroy(cusolver_);
      cusolver_ = nullptr;
    }
    if (cublas_ != nullptr) {
      (void)cublasDestroy(cublas_);
      cublas_ = nullptr;
    }
    if (stream_ != nullptr) {
      (void)cudaStreamDestroy(stream_);
      stream_ = nullptr;
    }
    throw;
  }
}

CudaContext::~CudaContext() {
  if (cusolver_ != nullptr) {
    (void)cusolverDnDestroy(cusolver_);
  }
  if (cublas_ != nullptr) {
    (void)cublasDestroy(cublas_);
  }
  if (stream_ != nullptr) {
    (void)cudaStreamDestroy(stream_);
  }
}

void CudaContext::set_matmul_precision(MatmulPrecision mode) {
  if (precision_ == mode) return;
  bind_device();
  precision_ = mode;
  cublasMath_t math_mode = CUBLAS_PEDANTIC_MATH;
  switch (mode) {
    case MatmulPrecision::kPedanticFp32:
      math_mode = CUBLAS_PEDANTIC_MATH;
      break;
    case MatmulPrecision::kDefaultFp32:
      math_mode = CUBLAS_DEFAULT_MATH;
      break;
    case MatmulPrecision::kTensorTf32:
      math_mode = CUBLAS_TF32_TENSOR_OP_MATH;
      break;
  }
  FERMINET_CUBLAS_CHECK(cublasSetMathMode(cublas_, math_mode));
}

const float* CudaContext::ones_f32(std::size_t count) {
  if (count > ones_f32_.size()) {
    bind_device();
    const std::size_t new_cap = std::max(count, std::max<std::size_t>(65536, ones_f32_.size() * 2));
    ones_f32_.resize(new_cap, false);
    fill_constant_kernel<float>
        <<<static_cast<unsigned int>((new_cap + 255) / 256), 256, 0, stream_>>>(ones_f32_.data(),
                                                                                new_cap, 1.0f);
  }
  return ones_f32_.data();
}

const double* CudaContext::ones_f64(std::size_t count) {
  if (count > ones_f64_.size()) {
    bind_device();
    const std::size_t new_cap = std::max(count, std::max<std::size_t>(16384, ones_f64_.size() * 2));
    ones_f64_.resize(new_cap, false);
    fill_constant_kernel<double>
        <<<static_cast<unsigned int>((new_cap + 255) / 256), 256, 0, stream_>>>(ones_f64_.data(),
                                                                                new_cap, 1.0);
  }
  return ones_f64_.data();
}

void CudaContext::synchronize() const {
  bind_device();
  FERMINET_CUDA_CHECK(cudaStreamSynchronize(stream_));
}

std::pair<std::size_t, std::size_t> CudaContext::free_and_total_vram() const {
  bind_device();
  std::size_t free_b = 0;
  std::size_t total_b = 0;
  FERMINET_CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
  return {free_b, total_b};
}

}  // namespace ferminet::cuda
