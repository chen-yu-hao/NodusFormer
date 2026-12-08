#include "ferminet/cuda/runtime.hpp"

#include <tuple>

#include <algorithm>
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

// A cuBLAS handle is permanently bound to each auxiliary stream, so short GEMMs
// from different walkers can overlap without competing for a handle's workspace.
class CudaContext::ProjectionStreams {
 public:
  explicit ProjectionStreams(std::size_t helpers) : lanes_(helpers) {}
  ProjectionStreams(const ProjectionStreams&) = delete;
  ProjectionStreams& operator=(const ProjectionStreams&) = delete;

  void initialize() {
    FERMINET_CUDA_CHECK(cudaEventCreateWithFlags(&ready_, cudaEventDisableTiming));
    FERMINET_CUDA_CHECK(cudaEventCreateWithFlags(&replayed_, cudaEventDisableTiming));
    for (auto& lane : lanes_) {
      FERMINET_CUDA_CHECK(cudaStreamCreateWithFlags(&lane.stream, cudaStreamNonBlocking));
      FERMINET_CUDA_CHECK(cudaEventCreateWithFlags(&lane.done, cudaEventDisableTiming));
      FERMINET_CUBLAS_CHECK(cublasCreate(&lane.handle));
      FERMINET_CUBLAS_CHECK(cublasSetStream(lane.handle, lane.stream));
    }
  }

  ~ProjectionStreams() {
    if (replayed_) (void)cudaEventSynchronize(replayed_);
    for (auto& graph : graphs_) {
      if (graph.exec) (void)cudaGraphExecDestroy(graph.exec);
    }
    for (auto& lane : lanes_) {
      if (lane.handle) (void)cublasDestroy(lane.handle);
      if (lane.done) (void)cudaEventDestroy(lane.done);
      if (lane.stream) (void)cudaStreamDestroy(lane.stream);
    }
    if (replayed_) (void)cudaEventDestroy(replayed_);
    if (ready_) (void)cudaEventDestroy(ready_);
  }

  void multiply(CudaContext& ctx, ConstDeviceJetView<float> x, ConstDeviceMatrixView<float> w,
                DeviceJetView<float> y) {
    cublasMath_t mode;
    FERMINET_CUBLAS_CHECK(cublasGetMathMode(ctx.cublas(), &mode));
    if (!configured_ || mode != math_mode_) {
      for (auto& lane : lanes_) {
        FERMINET_CUBLAS_CHECK(cublasSetMathMode(lane.handle, mode));
      }
      math_mode_ = mode;
      configured_ = true;
    }
    // Input, packed weight and output are live allocations from this call. A
    // replay can use arena storage only after its exact addresses recur.
    const Key key{x.data(), w.data(), y.data(), x.batch_size(), x.num_planes() * x.num_tokens(),
                  x.channels(), y.channels(), w.ld(), mode};
    const auto tick = ++tick_;
    auto entry = std::find_if(graphs_.begin(), graphs_.end(),
                              [&](const Graph& g) { return g.key == key; });
    if (entry == graphs_.end()) {
      if (graphs_.size() < kMaxGraphs) {
        graphs_.push_back({key, tick, nullptr});
      } else {
        auto oldest = std::min_element(graphs_.begin(), graphs_.end(),
                                       [](const Graph& a, const Graph& b) { return a.tick < b.tick; });
        if (oldest->exec) {
          // All launches enter the same context stream. The latest replay event
          // covers every cached executable, including one still queued for use.
          FERMINET_CUDA_CHECK(cudaEventSynchronize(replayed_));
          FERMINET_CUDA_CHECK(cudaGraphExecDestroy(oldest->exec));
        }
        *oldest = {key, tick, nullptr};
      }
      dispatch(ctx, x, w, y, false);
      return;
    }

    entry->tick = tick;
    if (!entry->exec) {
      // The first call already warmed cuBLAS and its stream-private workspaces.
      cudaGraph_t graph = nullptr;
      FERMINET_CUDA_CHECK(cudaStreamBeginCapture(ctx.stream(), cudaStreamCaptureModeThreadLocal));
      try {
        dispatch(ctx, x, w, y, true);
      } catch (...) {
        (void)cudaStreamEndCapture(ctx.stream(), &graph);
        if (graph) (void)cudaGraphDestroy(graph);
        throw;
      }
      FERMINET_CUDA_CHECK(cudaStreamEndCapture(ctx.stream(), &graph));
      const auto status = cudaGraphInstantiate(&entry->exec, graph, nullptr, nullptr, 0);
      (void)cudaGraphDestroy(graph);
      FERMINET_CUDA_CHECK(status);
    }
    FERMINET_CUDA_CHECK(cudaGraphLaunch(entry->exec, ctx.stream()));
    FERMINET_CUDA_CHECK(cudaEventRecord(replayed_, ctx.stream()));
  }

 private:
  struct Lane {
    cudaStream_t stream{};
    cudaEvent_t done{};
    cublasHandle_t handle{};
  };
  using Key = std::tuple<const float*, const float*, float*, std::size_t, std::size_t,
                         std::size_t, std::size_t, std::size_t, cublasMath_t>;
  struct Graph {
    Key key;
    std::uint64_t tick;
    cudaGraphExec_t exec;
  };
  static constexpr std::size_t kMaxGraphs = 48;
  std::vector<Lane> lanes_;
  std::vector<Graph> graphs_;
  std::uint64_t tick_ = 0;
  cudaEvent_t ready_{};
  cudaEvent_t replayed_{};
  cublasMath_t math_mode_ = CUBLAS_DEFAULT_MATH;
  bool configured_ = false;

  void dispatch(CudaContext& ctx, ConstDeviceJetView<float> x, ConstDeviceMatrixView<float> w,
                DeviceJetView<float> y, bool capturing) {
    const std::size_t helpers = std::min(x.batch_size() - 1, lanes_.size());
    FERMINET_CUDA_CHECK(cudaEventRecord(ready_, ctx.stream()));
    const int rows = static_cast<int>(x.num_planes() * x.num_tokens());
    const int k = static_cast<int>(x.channels());
    const int n = static_cast<int>(y.channels());
    const float one = 1.0f, zero = 0.0f;
    try {
      for (std::size_t i = 0; i < helpers; ++i) {
        FERMINET_CUDA_CHECK(cudaStreamWaitEvent(lanes_[i].stream, ready_));
      }
      for (std::size_t i = 0; i < x.batch_size(); ++i) {
        const std::size_t lane = i % (helpers + 1);
        const auto handle = lane == 0 ? ctx.cublas() : lanes_[lane - 1].handle;
        // Identical to the row-major singleton projection in blas::gemm<float>.
        FERMINET_CUBLAS_CHECK(cublasSgemm(
            handle, CUBLAS_OP_N, CUBLAS_OP_N, n, rows, k, &one, w.data(), static_cast<int>(w.ld()),
            x.walker_ptr(i), k, &zero, y.walker_ptr(i), n));
      }
      for (std::size_t i = 0; i < helpers; ++i) {
        FERMINET_CUDA_CHECK(cudaEventRecord(lanes_[i].done, lanes_[i].stream));
        FERMINET_CUDA_CHECK(cudaStreamWaitEvent(ctx.stream(), lanes_[i].done));
      }
    } catch (...) {
      for (std::size_t i = 0; i < helpers; ++i) {
        if (capturing) {
          (void)cudaEventRecord(lanes_[i].done, lanes_[i].stream);
          (void)cudaStreamWaitEvent(ctx.stream(), lanes_[i].done);
        } else {
          (void)cudaStreamSynchronize(lanes_[i].stream);
        }
      }
      throw;
    }
  }
};

void CudaContext::project_walkers_fp32(ConstDeviceJetView<float> x, ConstDeviceMatrixView<float> w,
                                       DeviceJetView<float> y) {
  if (!projection_streams_) {
    // Wide A100s can overlap more of the small, independent per-walker SGEMMs.
    const bool wide_sm80 = props_.major == 8 && props_.minor == 0 && props_.sm_count >= 108;
    auto streams = std::make_unique<ProjectionStreams>(wide_sm80 ? 7 : 3);
    streams->initialize();
    projection_streams_ = std::move(streams);
  }
  projection_streams_->multiply(*this, x, w, y);
}

CudaContext::CudaContext(int device_id,
                         std::size_t initial_arena_bytes,
                         MatmulPrecision precision)
    : device_id_(device_id) {
  FERMINET_CUDA_CHECK(cudaSetDevice(device_id_));
  props_ = query_device_props(device_id_);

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
}

CudaContext::~CudaContext() {
  if (projection_streams_) {
    int previous = -1;
    (void)cudaGetDevice(&previous);
    if (previous != device_id_) (void)cudaSetDevice(device_id_);
    projection_streams_.reset();
    if (previous >= 0 && previous != device_id_) (void)cudaSetDevice(previous);
  }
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
    const std::size_t new_cap = std::max(count, std::max<std::size_t>(16384, ones_f64_.size() * 2));
    ones_f64_.resize(new_cap, false);
    fill_constant_kernel<double>
        <<<static_cast<unsigned int>((new_cap + 255) / 256), 256, 0, stream_>>>(ones_f64_.data(),
                                                                                new_cap, 1.0);
  }
  return ones_f64_.data();
}

void CudaContext::synchronize() const {
  FERMINET_CUDA_CHECK(cudaStreamSynchronize(stream_));
}

std::pair<std::size_t, std::size_t> CudaContext::free_and_total_vram() const {
  FERMINET_CUDA_CHECK(cudaSetDevice(device_id_));
  std::size_t free_b = 0;
  std::size_t total_b = 0;
  FERMINET_CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
  return {free_b, total_b};
}

}  // namespace ferminet::cuda
