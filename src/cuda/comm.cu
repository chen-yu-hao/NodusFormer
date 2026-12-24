#include "ferminet/cuda/comm.hpp"

#include <algorithm>
#include <cctype>
#include <charconv>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <vector>

namespace ferminet::cuda {

namespace {

class ScopedDeviceRestore {
 public:
  ScopedDeviceRestore() noexcept {
    if (cudaGetDevice(&prev_dev_) == cudaSuccess && prev_dev_ >= 0) {
      valid_ = true;
    } else {
      (void)cudaGetLastError();
      valid_ = false;
    }
  }
  ~ScopedDeviceRestore() noexcept {
    if (valid_) {
      (void)cudaSetDevice(prev_dev_);
    }
  }
  ScopedDeviceRestore(const ScopedDeviceRestore&) = delete;
  ScopedDeviceRestore& operator=(const ScopedDeviceRestore&) = delete;

 private:
  int prev_dev_ = -1;
  bool valid_ = false;
};

std::string trim_ascii(const std::string& s) {
  std::size_t start = 0;
  while (start < s.size() && std::isspace(static_cast<unsigned char>(s[start]))) ++start;
  std::size_t end = s.size();
  while (end > start && std::isspace(static_cast<unsigned char>(s[end - 1]))) --end;
  return s.substr(start, end - start);
}

std::string to_lower_ascii(std::string s) {
  for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  return s;
}

std::size_t checked_mul(std::size_t a, std::size_t b, const char* ctx) {
  if (a != 0 && b > std::numeric_limits<std::size_t>::max() / a) {
    throw std::overflow_error(std::string(ctx) + ": size overflow");
  }
  return a * b;
}

std::size_t checked_add(std::size_t a, std::size_t b, const char* ctx) {
  if (b > std::numeric_limits<std::size_t>::max() - a) {
    throw std::overflow_error(std::string(ctx) + ": size overflow");
  }
  return a + b;
}

unsigned int grid_blocks_1d(std::size_t n) noexcept {
  constexpr std::size_t kThreads = 256;
  constexpr std::size_t kMaxBlocks = 65535;
  const std::size_t blocks = (n + kThreads - 1) / kThreads;
  return static_cast<unsigned int>(std::min(blocks, kMaxBlocks));
}

template <typename T>
__global__ void scale_copy_f64_kernel(const T* src, T* dst, std::size_t n, double w) {
  const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
  for (std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < n; idx += stride) {
    dst[idx] = static_cast<T>(w * static_cast<double>(src[idx]));
  }
}

template <typename T>
__global__ void add_inplace_kernel(T* dst, const T* src, std::size_t n) {
  const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
  for (std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < n; idx += stride) {
    dst[idx] += src[idx];
  }
}

template <typename T>
__global__ void axpy_f64_inplace_kernel(T* dst, const T* src, std::size_t n, double w) {
  const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
  for (std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < n; idx += stride) {
    dst[idx] = static_cast<T>(static_cast<double>(dst[idx]) + w * static_cast<double>(src[idx]));
  }
}

template <typename T>
void init_leader_buffer(cudaStream_t stream,
                        const T* src0,
                        T* dst,
                        std::size_t count,
                        bool weighted,
                        double w0) {
  if (count == 0) return;
  const std::size_t bytes = checked_mul(count, sizeof(T), "init_leader_buffer");
  if (!weighted || w0 == 1.0) {
    if (dst != src0) {
      FERMINET_CUDA_CHECK(cudaMemcpyAsync(dst, src0, bytes, cudaMemcpyDeviceToDevice, stream));
    }
    return;
  }
  if (w0 == 0.0) {
    FERMINET_CUDA_CHECK(cudaMemsetAsync(dst, 0, bytes, stream));
    return;
  }
  scale_copy_f64_kernel<T><<<grid_blocks_1d(count), 256, 0, stream>>>(src0, dst, count, w0);
  FERMINET_CUDA_LAUNCH_CHECK();
}

template <typename T>
void accum_leader_buffer(cudaStream_t stream,
                         T* dst,
                         const T* scratch,
                         std::size_t count,
                         bool weighted,
                         double wg) {
  if (count == 0) return;
  if (!weighted || wg == 1.0) {
    add_inplace_kernel<T><<<grid_blocks_1d(count), 256, 0, stream>>>(dst, scratch, count);
    FERMINET_CUDA_LAUNCH_CHECK();
  } else {
    axpy_f64_inplace_kernel<T><<<grid_blocks_1d(count), 256, 0, stream>>>(dst, scratch, count, wg);
    FERMINET_CUDA_LAUNCH_CHECK();
  }
}

}  // namespace

// =============================================================================
// Device ID Parsing, Validation & Walker Partitioning
// =============================================================================

void validate_gpu_device_ids(const std::vector<int>& device_ids) {
  if (device_ids.empty()) {
    throw std::invalid_argument("GPU device list must not be empty");
  }
  const int n_dev = device_count();
  std::unordered_set<int> seen;
  seen.reserve(device_ids.size());
  for (int id : device_ids) {
    if (id < 0 || id >= n_dev) {
      throw std::invalid_argument("Invalid CUDA device id " + std::to_string(id) +
                                  " (available CUDA devices: " + std::to_string(n_dev) + ")");
    }
    if (!seen.insert(id).second) {
      throw std::invalid_argument("Duplicate CUDA device id in specification: " +
                                  std::to_string(id));
    }
  }
}

std::vector<int> parse_gpu_device_ids(const std::string& spec) {
  const std::string trimmed = trim_ascii(spec);
  if (trimmed.empty()) {
    throw std::invalid_argument("GPU device specification must not be empty");
  }
  const int n_dev = device_count();
  if (to_lower_ascii(trimmed) == "all") {
    if (n_dev <= 0) {
      throw std::invalid_argument("No CUDA devices available for GPU spec 'all'");
    }
    std::vector<int> ids(static_cast<std::size_t>(n_dev));
    for (int i = 0; i < n_dev; ++i) ids[static_cast<std::size_t>(i)] = i;
    return ids;
  }

  std::vector<int> ids;
  std::size_t pos = 0;
  while (true) {
    const std::size_t comma = trimmed.find(',', pos);
    const std::string tok = trim_ascii(
        comma == std::string::npos ? trimmed.substr(pos) : trimmed.substr(pos, comma - pos));
    if (tok.empty()) {
      throw std::invalid_argument("Empty device ordinal in GPU specification: '" + spec + "'");
    }
    for (char c : tok) {
      if (!std::isdigit(static_cast<unsigned char>(c))) {
        throw std::invalid_argument("Invalid CUDA device ordinal '" + tok + "' in '" + spec + "'");
      }
    }
    int id = -1;
    const char* first = tok.data();
    const char* last = tok.data() + tok.size();
    const auto res = std::from_chars(first, last, id);
    if (res.ec != std::errc{} || res.ptr != last) {
      throw std::invalid_argument("Invalid CUDA device ordinal '" + tok + "' in '" + spec + "'");
    }
    ids.push_back(id);
    if (comma == std::string::npos) break;
    pos = comma + 1;
  }

  validate_gpu_device_ids(ids);
  return ids;
}

WalkerPartition partition_walkers(std::size_t total, std::size_t num_ranks) {
  if (num_ranks == 0) {
    throw std::invalid_argument("partition_walkers: num_ranks must be >= 1");
  }
  WalkerPartition part;
  part.counts.resize(num_ranks);
  part.offsets.resize(num_ranks);
  const std::size_t base = total / num_ranks;
  const std::size_t rem = total % num_ranks;
  std::size_t off = 0;
  for (std::size_t g = 0; g < num_ranks; ++g) {
    const std::size_t cnt = base + (g < rem ? 1 : 0);
    part.counts[g] = cnt;
    part.offsets[g] = off;
    off += cnt;
  }
  return part;
}

// =============================================================================
// DeviceWorkerPool
// =============================================================================

DeviceWorkerPool::DeviceWorkerPool(const std::vector<int>& device_ids) : device_ids_(device_ids) {
  validate_gpu_device_ids(device_ids_);

  if (device_ids_.size() == 1) {
    FERMINET_CUDA_CHECK(cudaSetDevice(device_ids_[0]));
    return;
  }

  const std::size_t G = device_ids_.size();
  workers_.reserve(G);
  try {
    for (std::size_t g = 0; g < G; ++g) {
      workers_.emplace_back(&DeviceWorkerPool::worker_loop, this, static_cast<int>(g));
    }
    std::exception_ptr startup_exc = nullptr;
    {
      std::unique_lock<std::mutex> lk(mu_);
      cv_done_.wait(lk, [&] { return ready_count_ == G; });
      startup_exc = startup_exception_;
    }
    if (startup_exc) {
      shutdown_threads();
      std::rethrow_exception(startup_exc);
    }
  } catch (...) {
    shutdown_threads();
    throw;
  }
}

DeviceWorkerPool::~DeviceWorkerPool() noexcept { shutdown_threads(); }

void DeviceWorkerPool::shutdown_threads() noexcept {
  {
    std::lock_guard<std::mutex> lk(mu_);
    stop_ = true;
  }
  cv_work_.notify_all();
  for (auto& t : workers_) {
    if (t.joinable()) {
      t.join();
    }
  }
  workers_.clear();
}

void DeviceWorkerPool::worker_loop(int rank) {
  try {
    FERMINET_CUDA_CHECK(cudaSetDevice(device_ids_[static_cast<std::size_t>(rank)]));
  } catch (...) {
    std::lock_guard<std::mutex> lk(mu_);
    if (!startup_exception_) startup_exception_ = std::current_exception();
    ++ready_count_;
    if (ready_count_ == device_ids_.size()) cv_done_.notify_one();
    return;
  }
  {
    std::lock_guard<std::mutex> lk(mu_);
    ++ready_count_;
    if (ready_count_ == device_ids_.size()) cv_done_.notify_one();
  }

  std::uint64_t seen_gen = 0;
  while (true) {
    const std::function<void(int)>* fn_ptr = nullptr;
    {
      std::unique_lock<std::mutex> lk(mu_);
      cv_work_.wait(lk, [&] { return stop_ || generation_ != seen_gen; });
      if (stop_) return;
      seen_gen = generation_;
      fn_ptr = current_fn_;
    }

    std::exception_ptr local_exc = nullptr;
    try {
      (*fn_ptr)(rank);
    } catch (...) {
      local_exc = std::current_exception();
    }

    {
      std::lock_guard<std::mutex> lk(mu_);
      if (local_exc && !first_exception_) {
        first_exception_ = local_exc;
      }
      --pending_;
      if (pending_ == 0) {
        cv_done_.notify_one();
      }
    }
  }
}

void DeviceWorkerPool::parallel_for(const std::function<void(int rank)>& fn) {
  if (!fn) {
    throw std::invalid_argument("DeviceWorkerPool::parallel_for: empty callable");
  }
  if (device_ids_.size() == 1) {
    fn(0);
    return;
  }

  std::lock_guard<std::mutex> call_lk(call_mu_);
  {
    std::lock_guard<std::mutex> lk(mu_);
    current_fn_ = &fn;
    first_exception_ = nullptr;
    pending_ = device_ids_.size();
    ++generation_;
  }
  cv_work_.notify_all();

  std::exception_ptr exc = nullptr;
  {
    std::unique_lock<std::mutex> lk(mu_);
    cv_done_.wait(lk, [&] { return pending_ == 0; });
    current_fn_ = nullptr;
    exc = first_exception_;
    first_exception_ = nullptr;
  }
  if (exc) {
    std::rethrow_exception(exc);
  }
}

// =============================================================================
// CudaP2PComm
// =============================================================================

CudaP2PComm::CudaP2PComm(const std::vector<int>& device_ids, bool enable_p2p)
    : device_ids_(device_ids) {
  validate_gpu_device_ids(device_ids_);

  const std::size_t G = device_ids_.size();
  can_p2p_.assign(G * G, 0);
  for (std::size_t i = 0; i < G; ++i) {
    can_p2p_[i * G + i] = 1;
  }

  if (G == 1) {
    return;
  }

  ScopedDeviceRestore dev_guard;

  bool any_fallback = false;
  for (std::size_t src = 0; src < G; ++src) {
    for (std::size_t dst = 0; dst < G; ++dst) {
      if (src == dst) continue;
      if (!enable_p2p) {
        any_fallback = true;
        continue;
      }
      const int src_dev = device_ids_[src];
      const int dst_dev = device_ids_[dst];
      int can_access = 0;
      const cudaError_t probe_err = cudaDeviceCanAccessPeer(&can_access, dst_dev, src_dev);
      if (probe_err != cudaSuccess) {
        (void)cudaGetLastError();
        any_fallback = true;
        continue;
      }
      if (can_access == 0) {
        any_fallback = true;
        continue;
      }
      FERMINET_CUDA_CHECK(cudaSetDevice(dst_dev));
      const cudaError_t enable_err = cudaDeviceEnablePeerAccess(src_dev, 0);
      if (enable_err == cudaSuccess) {
        can_p2p_[src * G + dst] = 1;
      } else if (enable_err == cudaErrorPeerAccessAlreadyEnabled) {
        (void)cudaGetLastError();
        can_p2p_[src * G + dst] = 1;
      } else {
        (void)cudaGetLastError();
        any_fallback = true;
      }
    }
  }

  // Pre-allocate leader device scratch and leader-owned CUDA events on rank 0:
  FERMINET_CUDA_CHECK(cudaSetDevice(device_ids_[0]));
  leader_scratch_.resize(kInitialScratchBytes);
  leader_event_.ensure_created(cudaEventDisableTiming);
  leader_read_events_.resize(G);
  for (std::size_t g = 0; g < G; ++g) {
    leader_read_events_[g].ensure_created(cudaEventDisableTiming);
  }

  // Pre-create per-rank events on each rank's owning device:
  rank_events_.resize(G);
  host_staging_events_.resize(G);
  host_staging_dirty_.assign(G, 0);
  for (std::size_t g = 0; g < G; ++g) {
    FERMINET_CUDA_CHECK(cudaSetDevice(device_ids_[g]));
    rank_events_[g].ensure_created(cudaEventDisableTiming);
    host_staging_events_[g].ensure_created(cudaEventDisableTiming);
  }

  // Pre-allocate persistent pinned host staging (full initial size if any pair falls back):
  FERMINET_CUDA_CHECK(cudaSetDevice(device_ids_[0]));
  host_staging_.resize(any_fallback ? kInitialScratchBytes : 4096);
}

CudaP2PComm::~CudaP2PComm() noexcept {
  ScopedDeviceRestore dev_guard;
  const std::size_t G = device_ids_.size();
  for (std::size_t g = 0; g < G; ++g) {
    if (cudaSetDevice(device_ids_[g]) == cudaSuccess) {
      if (g < rank_events_.size()) rank_events_[g].reset();
      if (g < host_staging_events_.size()) host_staging_events_[g].reset();
    } else {
      (void)cudaGetLastError();
    }
  }
  if (!device_ids_.empty()) {
    if (cudaSetDevice(device_ids_[0]) == cudaSuccess) {
      leader_event_.reset();
      for (auto& ev : leader_read_events_) ev.reset();
      leader_scratch_ = DeviceBuffer<std::uint8_t>{};
    } else {
      (void)cudaGetLastError();
    }
  }
}

bool CudaP2PComm::can_p2p(int src_rank, int dst_rank) const noexcept {
  const int G = static_cast<int>(device_ids_.size());
  if (src_rank < 0 || dst_rank < 0 || src_rank >= G || dst_rank >= G) return false;
  return can_p2p_[static_cast<std::size_t>(src_rank) * static_cast<std::size_t>(G) +
                  static_cast<std::size_t>(dst_rank)] != 0;
}

void CudaP2PComm::validate_contexts(const std::vector<CudaContext*>& ctxs,
                                    const char* op_name) const {
  if (ctxs.size() != device_ids_.size()) {
    throw std::invalid_argument(std::string(op_name) + ": expected " +
                                std::to_string(device_ids_.size()) + " CudaContext pointers, got " +
                                std::to_string(ctxs.size()));
  }
  for (std::size_t g = 0; g < device_ids_.size(); ++g) {
    if (ctxs[g] == nullptr) {
      throw std::invalid_argument(std::string(op_name) + ": null CudaContext at rank " +
                                  std::to_string(g));
    }
    if (ctxs[g]->device_id() != device_ids_[g]) {
      throw std::invalid_argument(std::string(op_name) + ": rank " + std::to_string(g) +
                                  " context bound to device " +
                                  std::to_string(ctxs[g]->device_id()) + ", expected device " +
                                  std::to_string(device_ids_[g]));
    }
  }
}

void CudaP2PComm::ensure_leader_scratch(CudaContext& leader_ctx, std::size_t bytes) {
  if (bytes <= leader_scratch_.capacity()) return;
  leader_ctx.bind_device();
  leader_ctx.synchronize();
  const std::size_t grown =
      std::max(bytes, std::min(kMaxStagingChunkBytes, leader_scratch_.capacity() * 2));
  leader_scratch_.resize(grown);
}

void CudaP2PComm::wait_host_staging_idle_on(cudaStream_t stream) const {
  for (std::size_t k = 0; k < host_staging_dirty_.size(); ++k) {
    if (host_staging_dirty_[k]) {
      FERMINET_CUDA_CHECK(cudaStreamWaitEvent(stream, host_staging_events_[k].get(), 0));
    }
  }
}

void CudaP2PComm::sync_host_staging_dirty() {
  for (std::size_t k = 0; k < host_staging_dirty_.size(); ++k) {
    if (host_staging_dirty_[k]) {
      host_staging_events_[k].synchronize();
      host_staging_dirty_[k] = 0;
    }
  }
}

void CudaP2PComm::ensure_host_staging(std::size_t bytes) {
  if (bytes <= host_staging_.capacity()) return;
  sync_host_staging_dirty();
  const std::size_t grown =
      std::max(bytes, std::min(kMaxStagingChunkBytes, host_staging_.capacity() * 2));
  host_staging_.resize(grown);
}

// =============================================================================
// Templated Collective Implementations (explicitly instantiated for float/double)
// =============================================================================

template <typename T>
void CudaP2PComm::allreduce_sum_to_leader_typed(const std::vector<CudaContext*>& ctxs,
                                                const std::vector<const T*>& srcs,
                                                T* dst_leader,
                                                std::size_t count,
                                                const std::vector<double>& weights) {
  std::lock_guard<std::mutex> lk(comm_mu_);
  validate_contexts(ctxs, "CudaP2PComm::allreduce_sum_to_leader");
  const std::size_t G = device_ids_.size();
  if (srcs.size() != G) {
    throw std::invalid_argument("CudaP2PComm::allreduce_sum_to_leader: srcs size mismatch");
  }
  const bool weighted = !weights.empty();
  if (weighted && weights.size() != G) {
    throw std::invalid_argument("CudaP2PComm::allreduce_sum_to_leader: weights size mismatch");
  }
  if (count == 0) return;
  if (dst_leader == nullptr) {
    throw std::invalid_argument("CudaP2PComm::allreduce_sum_to_leader: null dst_leader");
  }
  for (std::size_t g = 0; g < G; ++g) {
    if ((!weighted || weights[g] != 0.0) && srcs[g] == nullptr) {
      throw std::invalid_argument("CudaP2PComm::allreduce_sum_to_leader: null src at rank " +
                                  std::to_string(g));
    }
  }

  (void)checked_mul(count, sizeof(T), "CudaP2PComm::allreduce_sum_to_leader");

  CudaContext* leader_ctx = ctxs[0];
  cudaStream_t stream0 = leader_ctx->stream();

  leader_ctx->bind_device();
  init_leader_buffer<T>(stream0, srcs[0], dst_leader, count, weighted,
                        weighted ? weights[0] : 1.0);
  if (G == 1) return;

  constexpr std::size_t kMaxChunkElems = kMaxStagingChunkBytes / sizeof(T);

  for (std::size_t g = 1; g < G; ++g) {
    const double wg = weighted ? weights[g] : 1.0;
    if (weighted && wg == 0.0) continue;

    const bool p2p = can_p2p(static_cast<int>(g), 0);
    if (p2p) {
      ctxs[g]->bind_device();
      rank_events_[g].record(ctxs[g]->stream());

      leader_ctx->bind_device();
      FERMINET_CUDA_CHECK(cudaStreamWaitEvent(stream0, rank_events_[g].get(), 0));

      for (std::size_t off = 0; off < count; off += kMaxChunkElems) {
        const std::size_t chunk_elems = std::min(count - off, kMaxChunkElems);
        const std::size_t chunk_bytes = chunk_elems * sizeof(T);
        ensure_leader_scratch(*leader_ctx, chunk_bytes);
        FERMINET_CUDA_CHECK(cudaMemcpyPeerAsync(leader_scratch_.data(), device_ids_[0],
                                                srcs[g] + off, device_ids_[g], chunk_bytes,
                                                stream0));
        accum_leader_buffer<T>(stream0, dst_leader + off,
                               reinterpret_cast<const T*>(leader_scratch_.data()), chunk_elems,
                               weighted, wg);
      }

      leader_read_events_[g].record(stream0);
      ctxs[g]->bind_device();
      FERMINET_CUDA_CHECK(
          cudaStreamWaitEvent(ctxs[g]->stream(), leader_read_events_[g].get(), 0));
    } else {
      for (std::size_t off = 0; off < count; off += kMaxChunkElems) {
        const std::size_t chunk_elems = std::min(count - off, kMaxChunkElems);
        const std::size_t chunk_bytes = chunk_elems * sizeof(T);
        ensure_host_staging(chunk_bytes);
        ensure_leader_scratch(*leader_ctx, chunk_bytes);

        ctxs[g]->bind_device();
        wait_host_staging_idle_on(ctxs[g]->stream());
        FERMINET_CUDA_CHECK(cudaMemcpyAsync(host_staging_.data(), srcs[g] + off, chunk_bytes,
                                            cudaMemcpyDeviceToHost, ctxs[g]->stream()));
        host_staging_events_[g].record(ctxs[g]->stream());
        std::fill(host_staging_dirty_.begin(), host_staging_dirty_.end(), 0);
        host_staging_dirty_[g] = 1;

        leader_ctx->bind_device();
        FERMINET_CUDA_CHECK(cudaStreamWaitEvent(stream0, host_staging_events_[g].get(), 0));
        FERMINET_CUDA_CHECK(cudaMemcpyAsync(leader_scratch_.data(), host_staging_.data(),
                                            chunk_bytes, cudaMemcpyHostToDevice, stream0));
        host_staging_events_[0].record(stream0);
        std::fill(host_staging_dirty_.begin(), host_staging_dirty_.end(), 0);
        host_staging_dirty_[0] = 1;

        accum_leader_buffer<T>(stream0, dst_leader + off,
                               reinterpret_cast<const T*>(leader_scratch_.data()), chunk_elems,
                               weighted, wg);
      }
    }
  }

  leader_ctx->bind_device();
}

template <typename T>
void CudaP2PComm::broadcast_from_leader_typed(const std::vector<CudaContext*>& ctxs,
                                              const T* src_leader,
                                              const std::vector<T*>& dsts,
                                              std::size_t count) {
  std::lock_guard<std::mutex> lk(comm_mu_);
  validate_contexts(ctxs, "CudaP2PComm::broadcast_from_leader");
  const std::size_t G = device_ids_.size();
  if (dsts.size() != G) {
    throw std::invalid_argument("CudaP2PComm::broadcast_from_leader: dsts size mismatch");
  }
  if (count == 0) return;
  if (src_leader == nullptr) {
    throw std::invalid_argument("CudaP2PComm::broadcast_from_leader: null src_leader");
  }
  for (std::size_t g = 0; g < G; ++g) {
    if (dsts[g] == nullptr) {
      throw std::invalid_argument("CudaP2PComm::broadcast_from_leader: null dst at rank " +
                                  std::to_string(g));
    }
  }

  const std::size_t bytes = checked_mul(count, sizeof(T), "CudaP2PComm::broadcast_from_leader");
  CudaContext* leader_ctx = ctxs[0];
  cudaStream_t stream0 = leader_ctx->stream();

  leader_ctx->bind_device();
  if (G > 1) {
    leader_event_.record(stream0);
  }
  if (dsts[0] != src_leader) {
    FERMINET_CUDA_CHECK(
        cudaMemcpyAsync(dsts[0], src_leader, bytes, cudaMemcpyDeviceToDevice, stream0));
  }
  if (G == 1) return;

  std::vector<std::size_t> p2p_ranks;
  std::vector<std::size_t> fallback_ranks;
  p2p_ranks.reserve(G - 1);
  fallback_ranks.reserve(G - 1);
  for (std::size_t g = 1; g < G; ++g) {
    if (can_p2p(0, static_cast<int>(g))) {
      p2p_ranks.push_back(g);
    } else {
      fallback_ranks.push_back(g);
    }
  }

  for (std::size_t g : p2p_ranks) {
    ctxs[g]->bind_device();
    FERMINET_CUDA_CHECK(cudaStreamWaitEvent(ctxs[g]->stream(), leader_event_.get(), 0));
    FERMINET_CUDA_CHECK(cudaMemcpyPeerAsync(dsts[g], device_ids_[g], src_leader, device_ids_[0],
                                            bytes, ctxs[g]->stream()));
    rank_events_[g].record(ctxs[g]->stream());
  }

  if (!p2p_ranks.empty()) {
    leader_ctx->bind_device();
    for (std::size_t g : p2p_ranks) {
      FERMINET_CUDA_CHECK(cudaStreamWaitEvent(stream0, rank_events_[g].get(), 0));
    }
  }

  if (!fallback_ranks.empty()) {
    const auto* src_bytes = reinterpret_cast<const std::uint8_t*>(src_leader);
    for (std::size_t off = 0; off < bytes; off += kMaxStagingChunkBytes) {
      const std::size_t chunk_bytes = std::min(bytes - off, kMaxStagingChunkBytes);
      ensure_host_staging(chunk_bytes);

      leader_ctx->bind_device();
      wait_host_staging_idle_on(stream0);
      FERMINET_CUDA_CHECK(cudaMemcpyAsync(host_staging_.data(), src_bytes + off, chunk_bytes,
                                          cudaMemcpyDeviceToHost, stream0));
      host_staging_events_[0].record(stream0);
      std::fill(host_staging_dirty_.begin(), host_staging_dirty_.end(), 0);
      host_staging_dirty_[0] = 1;

      for (std::size_t g : fallback_ranks) {
        auto* dst_bytes = reinterpret_cast<std::uint8_t*>(dsts[g]);
        ctxs[g]->bind_device();
        FERMINET_CUDA_CHECK(
            cudaStreamWaitEvent(ctxs[g]->stream(), host_staging_events_[0].get(), 0));
        FERMINET_CUDA_CHECK(cudaMemcpyAsync(dst_bytes + off, host_staging_.data(), chunk_bytes,
                                            cudaMemcpyHostToDevice, ctxs[g]->stream()));
        host_staging_events_[g].record(ctxs[g]->stream());
        host_staging_dirty_[g] = 1;
      }
    }
  }

  leader_ctx->bind_device();
}

template <typename T>
void CudaP2PComm::gather_rows_to_leader_typed(const std::vector<CudaContext*>& ctxs,
                                              const std::vector<const T*>& srcs,
                                              const std::vector<std::size_t>& row_counts,
                                              std::size_t cols,
                                              T* dst_leader) {
  std::lock_guard<std::mutex> lk(comm_mu_);
  validate_contexts(ctxs, "CudaP2PComm::gather_rows_to_leader");
  const std::size_t G = device_ids_.size();
  if (srcs.size() != G || row_counts.size() != G) {
    throw std::invalid_argument("CudaP2PComm::gather_rows_to_leader: srcs/row_counts size mismatch");
  }

  std::vector<std::size_t> row_offsets(G, 0);
  std::size_t total_rows = 0;
  for (std::size_t g = 0; g < G; ++g) {
    row_offsets[g] = total_rows;
    total_rows = checked_add(total_rows, row_counts[g], "CudaP2PComm::gather_rows_to_leader");
  }
  const std::size_t total_elems =
      checked_mul(total_rows, cols, "CudaP2PComm::gather_rows_to_leader");
  (void)checked_mul(total_elems, sizeof(T), "CudaP2PComm::gather_rows_to_leader");
  if (total_elems == 0) return;

  if (dst_leader == nullptr) {
    throw std::invalid_argument("CudaP2PComm::gather_rows_to_leader: null dst_leader");
  }
  for (std::size_t g = 0; g < G; ++g) {
    if (row_counts[g] > 0 && srcs[g] == nullptr) {
      throw std::invalid_argument("CudaP2PComm::gather_rows_to_leader: null src at rank " +
                                  std::to_string(g));
    }
  }

  CudaContext* leader_ctx = ctxs[0];
  cudaStream_t stream0 = leader_ctx->stream();

  leader_ctx->bind_device();
  if (G > 1) {
    leader_event_.record(stream0);
  }
  if (row_counts[0] > 0 && dst_leader != srcs[0]) {
    const std::size_t bytes0 = row_counts[0] * cols * sizeof(T);
    FERMINET_CUDA_CHECK(
        cudaMemcpyAsync(dst_leader, srcs[0], bytes0, cudaMemcpyDeviceToDevice, stream0));
  }
  if (G == 1) return;

  std::vector<std::size_t> async_push_ranks;
  async_push_ranks.reserve(G - 1);

  for (std::size_t g = 1; g < G; ++g) {
    if (row_counts[g] == 0) continue;
    const std::size_t slice_bytes = row_counts[g] * cols * sizeof(T);
    T* dst_slice = dst_leader + row_offsets[g] * cols;

    if (can_p2p(static_cast<int>(g), 0) && can_p2p(0, static_cast<int>(g))) {
      // Push disjoint slice concurrently from rank g's own stream:
      ctxs[g]->bind_device();
      FERMINET_CUDA_CHECK(cudaStreamWaitEvent(ctxs[g]->stream(), leader_event_.get(), 0));
      FERMINET_CUDA_CHECK(cudaMemcpyPeerAsync(dst_slice, device_ids_[0], srcs[g], device_ids_[g],
                                              slice_bytes, ctxs[g]->stream()));
      rank_events_[g].record(ctxs[g]->stream());
      async_push_ranks.push_back(g);
    } else if (can_p2p(static_cast<int>(g), 0)) {
      // Unidirectional P2P pull on leader stream:
      ctxs[g]->bind_device();
      rank_events_[g].record(ctxs[g]->stream());

      leader_ctx->bind_device();
      FERMINET_CUDA_CHECK(cudaStreamWaitEvent(stream0, rank_events_[g].get(), 0));
      FERMINET_CUDA_CHECK(cudaMemcpyPeerAsync(dst_slice, device_ids_[0], srcs[g], device_ids_[g],
                                              slice_bytes, stream0));
      leader_read_events_[g].record(stream0);

      ctxs[g]->bind_device();
      FERMINET_CUDA_CHECK(
          cudaStreamWaitEvent(ctxs[g]->stream(), leader_read_events_[g].get(), 0));
    } else {
      const auto* src_bytes = reinterpret_cast<const std::uint8_t*>(srcs[g]);
      auto* dst_bytes = reinterpret_cast<std::uint8_t*>(dst_slice);
      for (std::size_t off = 0; off < slice_bytes; off += kMaxStagingChunkBytes) {
        const std::size_t chunk_bytes = std::min(slice_bytes - off, kMaxStagingChunkBytes);
        ensure_host_staging(chunk_bytes);

        ctxs[g]->bind_device();
        wait_host_staging_idle_on(ctxs[g]->stream());
        FERMINET_CUDA_CHECK(cudaMemcpyAsync(host_staging_.data(), src_bytes + off, chunk_bytes,
                                            cudaMemcpyDeviceToHost, ctxs[g]->stream()));
        host_staging_events_[g].record(ctxs[g]->stream());
        std::fill(host_staging_dirty_.begin(), host_staging_dirty_.end(), 0);
        host_staging_dirty_[g] = 1;

        leader_ctx->bind_device();
        FERMINET_CUDA_CHECK(cudaStreamWaitEvent(stream0, host_staging_events_[g].get(), 0));
        FERMINET_CUDA_CHECK(cudaMemcpyAsync(dst_bytes + off, host_staging_.data(), chunk_bytes,
                                            cudaMemcpyHostToDevice, stream0));
        host_staging_events_[0].record(stream0);
        std::fill(host_staging_dirty_.begin(), host_staging_dirty_.end(), 0);
        host_staging_dirty_[0] = 1;
      }
    }
  }

  leader_ctx->bind_device();
  for (std::size_t g : async_push_ranks) {
    FERMINET_CUDA_CHECK(cudaStreamWaitEvent(stream0, rank_events_[g].get(), 0));
  }
}

template <typename T>
void CudaP2PComm::scatter_rows_from_leader_typed(const std::vector<CudaContext*>& ctxs,
                                                 const T* src_leader,
                                                 const std::vector<std::size_t>& row_counts,
                                                 std::size_t cols,
                                                 const std::vector<T*>& dsts) {
  std::lock_guard<std::mutex> lk(comm_mu_);
  validate_contexts(ctxs, "CudaP2PComm::scatter_rows_from_leader");
  const std::size_t G = device_ids_.size();
  if (dsts.size() != G || row_counts.size() != G) {
    throw std::invalid_argument(
        "CudaP2PComm::scatter_rows_from_leader: dsts/row_counts size mismatch");
  }

  std::vector<std::size_t> row_offsets(G, 0);
  std::size_t total_rows = 0;
  for (std::size_t g = 0; g < G; ++g) {
    row_offsets[g] = total_rows;
    total_rows = checked_add(total_rows, row_counts[g], "CudaP2PComm::scatter_rows_from_leader");
  }
  const std::size_t total_elems =
      checked_mul(total_rows, cols, "CudaP2PComm::scatter_rows_from_leader");
  (void)checked_mul(total_elems, sizeof(T), "CudaP2PComm::scatter_rows_from_leader");
  if (total_elems == 0) return;

  if (src_leader == nullptr) {
    throw std::invalid_argument("CudaP2PComm::scatter_rows_from_leader: null src_leader");
  }
  for (std::size_t g = 0; g < G; ++g) {
    if (row_counts[g] > 0 && dsts[g] == nullptr) {
      throw std::invalid_argument("CudaP2PComm::scatter_rows_from_leader: null dst at rank " +
                                  std::to_string(g));
    }
  }

  CudaContext* leader_ctx = ctxs[0];
  cudaStream_t stream0 = leader_ctx->stream();

  leader_ctx->bind_device();
  if (G > 1) {
    leader_event_.record(stream0);
  }
  if (row_counts[0] > 0 && dsts[0] != src_leader) {
    const std::size_t bytes0 = row_counts[0] * cols * sizeof(T);
    FERMINET_CUDA_CHECK(
        cudaMemcpyAsync(dsts[0], src_leader, bytes0, cudaMemcpyDeviceToDevice, stream0));
  }
  if (G == 1) return;

  std::vector<std::size_t> p2p_ranks;
  std::vector<std::size_t> fallback_ranks;
  p2p_ranks.reserve(G - 1);
  fallback_ranks.reserve(G - 1);
  for (std::size_t g = 1; g < G; ++g) {
    if (row_counts[g] == 0) continue;
    if (can_p2p(0, static_cast<int>(g))) {
      p2p_ranks.push_back(g);
    } else {
      fallback_ranks.push_back(g);
    }
  }

  for (std::size_t g : p2p_ranks) {
    const std::size_t slice_bytes = row_counts[g] * cols * sizeof(T);
    const T* src_slice = src_leader + row_offsets[g] * cols;
    ctxs[g]->bind_device();
    FERMINET_CUDA_CHECK(cudaStreamWaitEvent(ctxs[g]->stream(), leader_event_.get(), 0));
    FERMINET_CUDA_CHECK(cudaMemcpyPeerAsync(dsts[g], device_ids_[g], src_slice, device_ids_[0],
                                            slice_bytes, ctxs[g]->stream()));
    rank_events_[g].record(ctxs[g]->stream());
  }

  if (!p2p_ranks.empty()) {
    leader_ctx->bind_device();
    for (std::size_t g : p2p_ranks) {
      FERMINET_CUDA_CHECK(cudaStreamWaitEvent(stream0, rank_events_[g].get(), 0));
    }
  }

  for (std::size_t g : fallback_ranks) {
    const std::size_t slice_bytes = row_counts[g] * cols * sizeof(T);
    const auto* src_bytes =
        reinterpret_cast<const std::uint8_t*>(src_leader + row_offsets[g] * cols);
    auto* dst_bytes = reinterpret_cast<std::uint8_t*>(dsts[g]);
    for (std::size_t off = 0; off < slice_bytes; off += kMaxStagingChunkBytes) {
      const std::size_t chunk_bytes = std::min(slice_bytes - off, kMaxStagingChunkBytes);
      ensure_host_staging(chunk_bytes);

      leader_ctx->bind_device();
      wait_host_staging_idle_on(stream0);
      FERMINET_CUDA_CHECK(cudaMemcpyAsync(host_staging_.data(), src_bytes + off, chunk_bytes,
                                          cudaMemcpyDeviceToHost, stream0));
      host_staging_events_[0].record(stream0);
      std::fill(host_staging_dirty_.begin(), host_staging_dirty_.end(), 0);
      host_staging_dirty_[0] = 1;

      ctxs[g]->bind_device();
      FERMINET_CUDA_CHECK(
          cudaStreamWaitEvent(ctxs[g]->stream(), host_staging_events_[0].get(), 0));
      FERMINET_CUDA_CHECK(cudaMemcpyAsync(dst_bytes + off, host_staging_.data(), chunk_bytes,
                                          cudaMemcpyHostToDevice, ctxs[g]->stream()));
      host_staging_events_[g].record(ctxs[g]->stream());
      std::fill(host_staging_dirty_.begin(), host_staging_dirty_.end(), 0);
      host_staging_dirty_[g] = 1;
    }
  }

  leader_ctx->bind_device();
}

template <typename T>
void CudaP2PComm::allreduce_kfac_stats_to_leader_typed(
    const std::vector<CudaContext*>& ctxs,
    const std::vector<const DeviceKfacStats<T>*>& srcs,
    DeviceKfacStats<T>& dst_leader,
    const std::vector<double>& weights) {
  std::lock_guard<std::mutex> lk(comm_mu_);
  validate_contexts(ctxs, "CudaP2PComm::allreduce_kfac_stats_to_leader");
  const std::size_t G = device_ids_.size();
  if (srcs.size() != G) {
    throw std::invalid_argument("CudaP2PComm::allreduce_kfac_stats_to_leader: srcs size mismatch");
  }
  const bool weighted = !weights.empty();
  if (weighted && weights.size() != G) {
    throw std::invalid_argument(
        "CudaP2PComm::allreduce_kfac_stats_to_leader: weights size mismatch");
  }
  const std::size_t nb = dst_leader.num_blocks();
  for (std::size_t g = 0; g < G; ++g) {
    if (srcs[g] == nullptr) {
      throw std::invalid_argument(
          "CudaP2PComm::allreduce_kfac_stats_to_leader: null DeviceKfacStats at rank " +
          std::to_string(g));
    }
    if (srcs[g]->num_blocks() != nb) {
      throw std::invalid_argument(
          "CudaP2PComm::allreduce_kfac_stats_to_leader: block count mismatch at rank " +
          std::to_string(g));
    }
  }
  if (nb == 0) return;

  // Validate per-block buffer layout across all ranks and collect flat non-empty buffer views:
  struct FlatBuf {
    T* dst;
    std::size_t count;
    std::size_t block_idx;
    int kind;  // 0: kron A, 1: kron G, 2: diag, 3: diag_sum
    std::size_t sub_idx;
  };
  std::vector<FlatBuf> bufs;
  bufs.reserve(nb * 2);

  for (std::size_t bi = 0; bi < nb; ++bi) {
    auto& dblk = dst_leader[bi];
    const std::size_t nk = dblk.kron.size();
    for (std::size_t g = 0; g < G; ++g) {
      const auto& sblk = (*srcs[g])[bi];
      if (sblk.kron.size() != nk) {
        throw std::invalid_argument(
            "CudaP2PComm::allreduce_kfac_stats_to_leader: kron sub-block count mismatch");
      }
      for (std::size_t j = 0; j < nk; ++j) {
        if (sblk.kron[j].d_A.size() != dblk.kron[j].d_A.size() ||
            sblk.kron[j].d_G.size() != dblk.kron[j].d_G.size()) {
          throw std::invalid_argument(
              "CudaP2PComm::allreduce_kfac_stats_to_leader: kron A/G buffer size mismatch");
        }
      }
      if (sblk.d_diag.size() != dblk.d_diag.size() ||
          sblk.d_diag_sum.size() != dblk.d_diag_sum.size()) {
        throw std::invalid_argument(
            "CudaP2PComm::allreduce_kfac_stats_to_leader: diag buffer size mismatch");
      }
    }
    for (std::size_t j = 0; j < nk; ++j) {
      if (!dblk.kron[j].d_A.empty()) {
        bufs.push_back(FlatBuf{dblk.kron[j].d_A.data(), dblk.kron[j].d_A.size(), bi, 0, j});
      }
      if (!dblk.kron[j].d_G.empty()) {
        bufs.push_back(FlatBuf{dblk.kron[j].d_G.data(), dblk.kron[j].d_G.size(), bi, 1, j});
      }
    }
    if (!dblk.d_diag.empty()) {
      bufs.push_back(FlatBuf{dblk.d_diag.data(), dblk.d_diag.size(), bi, 2, 0});
    }
    if (!dblk.d_diag_sum.empty()) {
      bufs.push_back(FlatBuf{dblk.d_diag_sum.data(), dblk.d_diag_sum.size(), bi, 3, 0});
    }
  }
  if (bufs.empty()) return;

  auto get_src_ptr = [&](std::size_t g, const FlatBuf& b) -> const T* {
    const auto& sblk = (*srcs[g])[b.block_idx];
    switch (b.kind) {
      case 0: return sblk.kron[b.sub_idx].d_A.data();
      case 1: return sblk.kron[b.sub_idx].d_G.data();
      case 2: return sblk.d_diag.data();
      default: return sblk.d_diag_sum.data();
    }
  };

  CudaContext* leader_ctx = ctxs[0];
  cudaStream_t stream0 = leader_ctx->stream();

  // Initialize rank 0 buffers on leader stream:
  leader_ctx->bind_device();
  const double w0 = weighted ? weights[0] : 1.0;
  for (const auto& b : bufs) {
    init_leader_buffer<T>(stream0, get_src_ptr(0, b), b.dst, b.count, weighted, w0);
  }
  if (G == 1) return;

  // Record one completion event per active P2P replica stream up front (avoids per-block event
  // overhead across all KFAC blocks):
  std::vector<std::size_t> p2p_active_ranks;
  p2p_active_ranks.reserve(G - 1);
  for (std::size_t g = 1; g < G; ++g) {
    if (weighted && weights[g] == 0.0) continue;
    if (can_p2p(static_cast<int>(g), 0)) {
      ctxs[g]->bind_device();
      rank_events_[g].record(ctxs[g]->stream());
      p2p_active_ranks.push_back(g);
    }
  }

  constexpr std::size_t kMaxChunkElems = kMaxStagingChunkBytes / sizeof(T);

  // Deterministic ordered accumulation `rank 1 -> G-1`:
  for (std::size_t g = 1; g < G; ++g) {
    const double wg = weighted ? weights[g] : 1.0;
    if (weighted && wg == 0.0) continue;

    if (can_p2p(static_cast<int>(g), 0)) {
      leader_ctx->bind_device();
      FERMINET_CUDA_CHECK(cudaStreamWaitEvent(stream0, rank_events_[g].get(), 0));

      for (const auto& b : bufs) {
        const T* src_ptr = get_src_ptr(g, b);
        for (std::size_t off = 0; off < b.count; off += kMaxChunkElems) {
          const std::size_t chunk_elems = std::min(b.count - off, kMaxChunkElems);
          const std::size_t chunk_bytes = chunk_elems * sizeof(T);
          ensure_leader_scratch(*leader_ctx, chunk_bytes);
          FERMINET_CUDA_CHECK(cudaMemcpyPeerAsync(leader_scratch_.data(), device_ids_[0],
                                                  src_ptr + off, device_ids_[g], chunk_bytes,
                                                  stream0));
          accum_leader_buffer<T>(stream0, b.dst + off,
                                 reinterpret_cast<const T*>(leader_scratch_.data()), chunk_elems,
                                 weighted, wg);
        }
      }
      leader_read_events_[g].record(stream0);
    } else {
      for (const auto& b : bufs) {
        const T* src_ptr = get_src_ptr(g, b);
        for (std::size_t off = 0; off < b.count; off += kMaxChunkElems) {
          const std::size_t chunk_elems = std::min(b.count - off, kMaxChunkElems);
          const std::size_t chunk_bytes = chunk_elems * sizeof(T);
          ensure_host_staging(chunk_bytes);
          ensure_leader_scratch(*leader_ctx, chunk_bytes);

          ctxs[g]->bind_device();
          wait_host_staging_idle_on(ctxs[g]->stream());
          FERMINET_CUDA_CHECK(cudaMemcpyAsync(host_staging_.data(), src_ptr + off, chunk_bytes,
                                              cudaMemcpyDeviceToHost, ctxs[g]->stream()));
          host_staging_events_[g].record(ctxs[g]->stream());
          std::fill(host_staging_dirty_.begin(), host_staging_dirty_.end(), 0);
          host_staging_dirty_[g] = 1;

          leader_ctx->bind_device();
          FERMINET_CUDA_CHECK(cudaStreamWaitEvent(stream0, host_staging_events_[g].get(), 0));
          FERMINET_CUDA_CHECK(cudaMemcpyAsync(leader_scratch_.data(), host_staging_.data(),
                                              chunk_bytes, cudaMemcpyHostToDevice, stream0));
          host_staging_events_[0].record(stream0);
          std::fill(host_staging_dirty_.begin(), host_staging_dirty_.end(), 0);
          host_staging_dirty_[0] = 1;

          accum_leader_buffer<T>(stream0, b.dst + off,
                                 reinterpret_cast<const T*>(leader_scratch_.data()), chunk_elems,
                                 weighted, wg);
        }
      }
    }
  }

  for (std::size_t g : p2p_active_ranks) {
    ctxs[g]->bind_device();
    FERMINET_CUDA_CHECK(cudaStreamWaitEvent(ctxs[g]->stream(), leader_read_events_[g].get(), 0));
  }

  leader_ctx->bind_device();
}

// =============================================================================
// Virtual Dispatch Overrides & Explicit Template Instantiations
// =============================================================================

void CudaP2PComm::do_allreduce_sum_to_leader(const std::vector<CudaContext*>& ctxs,
                                             const std::vector<const float*>& srcs,
                                             float* dst_leader,
                                             std::size_t count,
                                             const std::vector<double>& weights) {
  allreduce_sum_to_leader_typed<float>(ctxs, srcs, dst_leader, count, weights);
}

void CudaP2PComm::do_allreduce_sum_to_leader(const std::vector<CudaContext*>& ctxs,
                                             const std::vector<const double*>& srcs,
                                             double* dst_leader,
                                             std::size_t count,
                                             const std::vector<double>& weights) {
  allreduce_sum_to_leader_typed<double>(ctxs, srcs, dst_leader, count, weights);
}

void CudaP2PComm::do_broadcast_from_leader(const std::vector<CudaContext*>& ctxs,
                                           const float* src_leader,
                                           const std::vector<float*>& dsts,
                                           std::size_t count) {
  broadcast_from_leader_typed<float>(ctxs, src_leader, dsts, count);
}

void CudaP2PComm::do_broadcast_from_leader(const std::vector<CudaContext*>& ctxs,
                                           const double* src_leader,
                                           const std::vector<double*>& dsts,
                                           std::size_t count) {
  broadcast_from_leader_typed<double>(ctxs, src_leader, dsts, count);
}

void CudaP2PComm::do_gather_rows_to_leader(const std::vector<CudaContext*>& ctxs,
                                           const std::vector<const float*>& srcs,
                                           const std::vector<std::size_t>& row_counts,
                                           std::size_t cols,
                                           float* dst_leader) {
  gather_rows_to_leader_typed<float>(ctxs, srcs, row_counts, cols, dst_leader);
}

void CudaP2PComm::do_gather_rows_to_leader(const std::vector<CudaContext*>& ctxs,
                                           const std::vector<const double*>& srcs,
                                           const std::vector<std::size_t>& row_counts,
                                           std::size_t cols,
                                           double* dst_leader) {
  gather_rows_to_leader_typed<double>(ctxs, srcs, row_counts, cols, dst_leader);
}

void CudaP2PComm::do_scatter_rows_from_leader(const std::vector<CudaContext*>& ctxs,
                                              const float* src_leader,
                                              const std::vector<std::size_t>& row_counts,
                                              std::size_t cols,
                                              const std::vector<float*>& dsts) {
  scatter_rows_from_leader_typed<float>(ctxs, src_leader, row_counts, cols, dsts);
}

void CudaP2PComm::do_scatter_rows_from_leader(const std::vector<CudaContext*>& ctxs,
                                              const double* src_leader,
                                              const std::vector<std::size_t>& row_counts,
                                              std::size_t cols,
                                              const std::vector<double*>& dsts) {
  scatter_rows_from_leader_typed<double>(ctxs, src_leader, row_counts, cols, dsts);
}

void CudaP2PComm::do_allreduce_kfac_stats_to_leader(
    const std::vector<CudaContext*>& ctxs,
    const std::vector<const DeviceKfacStats<float>*>& srcs,
    DeviceKfacStats<float>& dst_leader,
    const std::vector<double>& weights) {
  allreduce_kfac_stats_to_leader_typed<float>(ctxs, srcs, dst_leader, weights);
}

void CudaP2PComm::do_allreduce_kfac_stats_to_leader(
    const std::vector<CudaContext*>& ctxs,
    const std::vector<const DeviceKfacStats<double>*>& srcs,
    DeviceKfacStats<double>& dst_leader,
    const std::vector<double>& weights) {
  allreduce_kfac_stats_to_leader_typed<double>(ctxs, srcs, dst_leader, weights);
}

template void CudaP2PComm::allreduce_sum_to_leader_typed<float>(
    const std::vector<CudaContext*>&, const std::vector<const float*>&, float*, std::size_t,
    const std::vector<double>&);
template void CudaP2PComm::allreduce_sum_to_leader_typed<double>(
    const std::vector<CudaContext*>&, const std::vector<const double*>&, double*, std::size_t,
    const std::vector<double>&);

template void CudaP2PComm::broadcast_from_leader_typed<float>(
    const std::vector<CudaContext*>&, const float*, const std::vector<float*>&, std::size_t);
template void CudaP2PComm::broadcast_from_leader_typed<double>(
    const std::vector<CudaContext*>&, const double*, const std::vector<double*>&, std::size_t);

template void CudaP2PComm::gather_rows_to_leader_typed<float>(
    const std::vector<CudaContext*>&, const std::vector<const float*>&,
    const std::vector<std::size_t>&, std::size_t, float*);
template void CudaP2PComm::gather_rows_to_leader_typed<double>(
    const std::vector<CudaContext*>&, const std::vector<const double*>&,
    const std::vector<std::size_t>&, std::size_t, double*);

template void CudaP2PComm::scatter_rows_from_leader_typed<float>(
    const std::vector<CudaContext*>&, const float*, const std::vector<std::size_t>&, std::size_t,
    const std::vector<float*>&);
template void CudaP2PComm::scatter_rows_from_leader_typed<double>(
    const std::vector<CudaContext*>&, const double*, const std::vector<std::size_t>&, std::size_t,
    const std::vector<double*>&);

template void CudaP2PComm::allreduce_kfac_stats_to_leader_typed<float>(
    const std::vector<CudaContext*>&, const std::vector<const DeviceKfacStats<float>*>&,
    DeviceKfacStats<float>&, const std::vector<double>&);
template void CudaP2PComm::allreduce_kfac_stats_to_leader_typed<double>(
    const std::vector<CudaContext*>&, const std::vector<const DeviceKfacStats<double>*>&,
    DeviceKfacStats<double>&, const std::vector<double>&);

}  // namespace ferminet::cuda
