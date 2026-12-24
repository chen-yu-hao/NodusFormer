#include "ferminet/cuda/runtime.hpp"

#include <algorithm>
#include <cassert>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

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

namespace {
struct RegisteredStream {
  int device_id = 0;
  cudaStream_t stream = nullptr;
};

std::mutex& stream_registry_mutex() {
  static std::mutex mu;
  return mu;
}

std::vector<RegisteredStream>& registered_streams() {
  static std::vector<RegisteredStream> streams;
  return streams;
}

void register_cuda_stream(int device_id, cudaStream_t s) noexcept {
  if (s == nullptr) return;
  try {
    std::lock_guard<std::mutex> lk(stream_registry_mutex());
    registered_streams().push_back(RegisteredStream{device_id, s});
  } catch (...) {
  }
}

void unregister_cuda_stream(cudaStream_t s) noexcept {
  if (s == nullptr) return;
  try {
    std::lock_guard<std::mutex> lk(stream_registry_mutex());
    auto& vec = registered_streams();
    auto it = std::find_if(vec.begin(), vec.end(),
                           [s](const RegisteredStream& entry) { return entry.stream == s; });
    if (it != vec.end()) vec.erase(it);
  } catch (...) {
  }
}
}  // namespace

bool any_registered_stream_capturing() noexcept {
  try {
    int cur_dev = -1;
    const bool have_dev = (cudaGetDevice(&cur_dev) == cudaSuccess);
    std::lock_guard<std::mutex> lk(stream_registry_mutex());
    for (const RegisteredStream& entry : registered_streams()) {
      if (have_dev && entry.device_id != cur_dev) continue;
      cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
      if (cudaStreamIsCapturing(entry.stream, &st) == cudaSuccess &&
          st != cudaStreamCaptureStatusNone) {
        return true;
      }
    }
  } catch (...) {
  }
  return false;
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
    detail::register_cuda_stream(device_id_, stream_);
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
      detail::unregister_cuda_stream(stream_);
      (void)cudaStreamDestroy(stream_);
      stream_ = nullptr;
    }
    throw;
  }
}

CudaContext::~CudaContext() {
  int prev_dev = -1;
  const bool have_prev = (cudaGetDevice(&prev_dev) == cudaSuccess);
  const bool switched = have_prev && (prev_dev != device_id_);
  if (switched) {
    (void)cudaSetDevice(device_id_);
  }
  if (cusolver_ != nullptr) {
    (void)cusolverDnDestroy(cusolver_);
  }
  if (cublas_ != nullptr) {
    (void)cublasDestroy(cublas_);
  }
  if (stream_ != nullptr) {
    detail::unregister_cuda_stream(stream_);
    (void)cudaStreamDestroy(stream_);
  }
  if (switched) {
    (void)cudaSetDevice(prev_dev);
  }
}

namespace {
cublasMath_t to_cublas_math_mode(MatmulPrecision mode) noexcept {
  switch (mode) {
    case MatmulPrecision::kPedanticFp32: return CUBLAS_PEDANTIC_MATH;
    case MatmulPrecision::kDefaultFp32: return CUBLAS_DEFAULT_MATH;
    case MatmulPrecision::kTensorTf32: return CUBLAS_TF32_TENSOR_OP_MATH;
  }
  return CUBLAS_PEDANTIC_MATH;
}
}  // namespace

bool CudaContext::set_matmul_precision_nothrow(MatmulPrecision mode) noexcept {
  if (precision_ == mode) return true;
  if (cublas_ == nullptr) return false;
  int cur_dev = -1;
  if (cudaGetDevice(&cur_dev) != cudaSuccess || cur_dev != device_id_) {
    if (cudaSetDevice(device_id_) != cudaSuccess) return false;
  }
  const cublasMath_t math_mode = to_cublas_math_mode(mode);
  if (cublasSetMathMode(cublas_, math_mode) != CUBLAS_STATUS_SUCCESS) {
    return false;
  }
  precision_ = mode;
  return true;
}

void CudaContext::set_matmul_precision(MatmulPrecision mode) {
  if (precision_ == mode) return;
  bind_device();
  const cublasMath_t math_mode = to_cublas_math_mode(mode);
  FERMINET_CUBLAS_CHECK(cublasSetMathMode(cublas_, math_mode));
  precision_ = mode;
}

bool configure_kernel_smem_raw(const CudaContext& ctx,
                               const void* kernel_fn,
                               std::size_t smem_bytes,
                               bool max_carveout) {
  if (kernel_fn == nullptr) return false;
  ctx.bind_device();
  const std::size_t def_smem = ctx.props().shared_mem_per_block;
  const std::size_t max_smem = std::max(def_smem, ctx.props().shared_mem_per_block_optin);
  if (smem_bytes > max_smem) return false;

  struct CacheEntry {
    bool inited = false;
    std::size_t static_smem = 0;
    std::size_t max_dyn_smem = 0;
    bool carveout_set = false;
  };
  using CacheKey = std::pair<int, const void*>;
  static std::mutex s_mu;
  static std::map<CacheKey, CacheEntry> s_cache;
  const CacheKey key{ctx.device_id(), kernel_fn};

  {
    std::lock_guard<std::mutex> lk(s_mu);
    auto it = s_cache.find(key);
    if (it != s_cache.end() && it->second.inited) {
      const CacheEntry& e = it->second;
      if (smem_bytes + e.static_smem > max_smem) return false;
      const std::size_t def_dyn = (def_smem > e.static_smem) ? (def_smem - e.static_smem) : 0;
      const bool dyn_ok = (smem_bytes <= def_dyn || smem_bytes <= e.max_dyn_smem);
      if (dyn_ok && (!max_carveout || e.carveout_set)) {
        return true;
      }
    }
  }

  cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
  if (cudaStreamIsCapturing(ctx.stream(), &cap_st) != cudaSuccess ||
      cap_st != cudaStreamCaptureStatusNone) {
    std::lock_guard<std::mutex> lk(s_mu);
    auto it = s_cache.find(key);
    if (it != s_cache.end() && it->second.inited) {
      const CacheEntry& e = it->second;
      if (smem_bytes + e.static_smem > max_smem) return false;
      const std::size_t def_dyn = (def_smem > e.static_smem) ? (def_smem - e.static_smem) : 0;
      return (smem_bytes <= def_dyn || smem_bytes <= e.max_dyn_smem);
    }
    return smem_bytes + 256 <= def_smem;
  }

  std::lock_guard<std::mutex> lk(s_mu);
  CacheEntry& e = s_cache[key];
  if (!e.inited) {
    cudaFuncAttributes attr{};
    FERMINET_CUDA_CHECK(cudaFuncGetAttributes(&attr, kernel_fn));
    e.static_smem = attr.sharedSizeBytes;
    e.inited = true;
  }
  if (smem_bytes + e.static_smem > max_smem) return false;
  const std::size_t def_dyn = (def_smem > e.static_smem) ? (def_smem - e.static_smem) : 0;
  if (max_carveout && !e.carveout_set) {
    if (cudaFuncSetAttribute(kernel_fn, cudaFuncAttributePreferredSharedMemoryCarveout,
                             cudaSharedmemCarveoutMaxShared) != cudaSuccess) {
      (void)cudaGetLastError();
    }
    e.carveout_set = true;
  }
  if (smem_bytes > def_dyn && smem_bytes > e.max_dyn_smem) {
    FERMINET_CUDA_CHECK(cudaFuncSetAttribute(
        kernel_fn, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem_bytes)));
    e.max_dyn_smem = smem_bytes;
  }
  return true;
}

const float* CudaContext::ones_f32(std::size_t count) {
  if (count > ones_f32_.size()) {
    bind_device();
    const std::size_t new_cap = std::max(count, std::max<std::size_t>(65536, ones_f32_.size() * 2));
    ones_f32_.resize(new_cap, false);
    fill_constant_kernel<float>
        <<<static_cast<unsigned int>((new_cap + 255) / 256), 256, 0, stream_>>>(ones_f32_.data(),
                                                                                new_cap, 1.0f);
    FERMINET_CUDA_LAUNCH_CHECK();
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
    FERMINET_CUDA_LAUNCH_CHECK();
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
