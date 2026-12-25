#pragma once

#include <cuda_runtime.h>

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#ifdef __CUDACC__
#define FERMINET_HD __host__ __device__
#else
#define FERMINET_HD
#endif

namespace ferminet::cuda {

inline constexpr std::size_t kCudaAlign = 256;

namespace detail {
inline void check_cuda_call(cudaError_t err, const char* expr, const char* file, int line) {
  if (err != cudaSuccess) {
    (void)cudaGetLastError();
    throw std::runtime_error(std::string("CUDA error at ") + file + ":" + std::to_string(line) +
                             " in `" + expr + "`: " + cudaGetErrorString(err));
  }
}

bool any_registered_stream_capturing() noexcept;

inline void maybe_sync_launch_check(const char* file, int line) {
#if defined(FERMINET_CUDA_LAUNCH_CHECK_SYNC)
  cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
  if (cudaStreamIsCapturing(nullptr, &cap_st) == cudaSuccess &&
      cap_st != cudaStreamCaptureStatusNone) {
    return;
  }
  if (cudaStreamIsCapturing(cudaStreamPerThread, &cap_st) == cudaSuccess &&
      cap_st != cudaStreamCaptureStatusNone) {
    return;
  }
  if (any_registered_stream_capturing()) {
    return;
  }
  const cudaError_t sync_err = cudaDeviceSynchronize();
  if (sync_err == cudaErrorStreamCaptureUnsupported) {
    (void)cudaGetLastError();
    return;
  }
  check_cuda_call(sync_err, "cudaDeviceSynchronize (launch check)", file, line);
#else
  (void)file;
  (void)line;
#endif
}

inline std::size_t checked_mul_cuda(std::size_t a, std::size_t b, const char* what) {
  if (a != 0 && b > std::numeric_limits<std::size_t>::max() / a) {
    throw std::overflow_error(what);
  }
  return a * b;
}
}  // namespace detail

#define FERMINET_CUDA_CHECK(expr) \
  ::ferminet::cuda::detail::check_cuda_call((expr), #expr, __FILE__, __LINE__)

#define FERMINET_CUDA_LAUNCH_CHECK()                                                \
  do {                                                                              \
    ::ferminet::cuda::detail::check_cuda_call(cudaPeekAtLastError(),                \
                                              "kernel launch", __FILE__, __LINE__); \
    ::ferminet::cuda::detail::maybe_sync_launch_check(__FILE__, __LINE__);          \
  } while (0)

constexpr FERMINET_HD std::size_t align_up_cuda(std::size_t n,
                                                std::size_t align = kCudaAlign) noexcept {
  return (n + align - 1) & ~(align - 1);
}

// =============================================================================
// Non-Owning Device Views (`__host__ __device__`, trivially copyable to kernels)
// =============================================================================

/// Non-owning 2D row-major matrix view in device memory (`rows x cols`, row stride `ld >= cols`).
template <typename T = float>
class DeviceMatrixView {
 public:
  using value_type = T;

  constexpr FERMINET_HD DeviceMatrixView() noexcept = default;

  constexpr FERMINET_HD DeviceMatrixView(T* data,
                                         std::size_t rows,
                                         std::size_t cols,
                                         std::size_t ld) noexcept
      : data_(data), rows_(rows), cols_(cols), ld_(ld) {}

  constexpr FERMINET_HD DeviceMatrixView(T* data, std::size_t rows, std::size_t cols) noexcept
      : data_(data), rows_(rows), cols_(cols), ld_(cols) {}

  template <typename U = T, typename = std::enable_if_t<!std::is_const_v<U>>>
  constexpr FERMINET_HD operator DeviceMatrixView<const U>() const noexcept {
    return DeviceMatrixView<const U>(data_, rows_, cols_, ld_);
  }

  constexpr FERMINET_HD T* data() const noexcept { return data_; }
  constexpr FERMINET_HD std::size_t rows() const noexcept { return rows_; }
  constexpr FERMINET_HD std::size_t cols() const noexcept { return cols_; }
  constexpr FERMINET_HD std::size_t ld() const noexcept { return ld_; }
  constexpr FERMINET_HD std::size_t size() const noexcept { return rows_ * cols_; }
  constexpr FERMINET_HD bool empty() const noexcept {
    return data_ == nullptr || rows_ == 0 || cols_ == 0;
  }
  constexpr FERMINET_HD bool is_contiguous() const noexcept { return ld_ == cols_ || rows_ <= 1; }

  constexpr FERMINET_HD T& operator()(std::size_t r, std::size_t c) const noexcept {
    return data_[r * ld_ + c];
  }

  constexpr FERMINET_HD T* row_ptr(std::size_t r) const noexcept {
    return data_ + r * ld_;
  }

  constexpr FERMINET_HD DeviceMatrixView submatrix(std::size_t r0,
                                                   std::size_t c0,
                                                   std::size_t nr,
                                                   std::size_t nc) const noexcept {
    return DeviceMatrixView(data_ + r0 * ld_ + c0, nr, nc, ld_);
  }

  constexpr FERMINET_HD DeviceMatrixView row_slice(std::size_t r0, std::size_t nr) const noexcept {
    return DeviceMatrixView(data_ + r0 * ld_, nr, cols_, ld_);
  }

 private:
  T* data_ = nullptr;
  std::size_t rows_ = 0;
  std::size_t cols_ = 0;
  std::size_t ld_ = 0;
};

template <typename T>
using ConstDeviceMatrixView = DeviceMatrixView<const T>;

/// Walker-batched Forward-Laplacian Jet view in device memory with contiguous row-major layout
/// `[B, (D + 2), T_tok, C]`:
///   - `b in [0, B)`: walker index (`walker_stride = (D + 2) * T_tok * C`)
///   - `p = 0`:       primal value `[T_tok, C]`
///   - `p = 1 + d`:   Jacobian `d x / d r_d` `[T_tok, C]` (`0 <= d < D`)
///   - `p = D + 1`:   Laplacian `Delta_r x` `[T_tok, C]`
///
/// Crucially, `[B, (D + 2), T_tok, C]` is SIMULTANEOUSLY a contiguous 2D matrix of shape
/// `[B * (D + 2) * T_tok, C]`! Thus `cuda_linear_jet` across ALL `B` walkers and `T_tok` tokens
/// executes in ONE SINGLE `cublasSgemm` / `cublasDgemm` call!
template <typename T = float>
class DeviceJetView {
 public:
  using value_type = T;

  constexpr FERMINET_HD DeviceJetView() noexcept = default;

  constexpr FERMINET_HD DeviceJetView(T* data,
                                      std::size_t batch_size,
                                      std::size_t coord_dim,
                                      std::size_t num_tokens,
                                      std::size_t channels) noexcept
      : data_(data),
        batch_size_(batch_size),
        coord_dim_(coord_dim),
        num_tokens_(num_tokens),
        channels_(channels) {}

  template <typename U = T, typename = std::enable_if_t<!std::is_const_v<U>>>
  constexpr FERMINET_HD operator DeviceJetView<const U>() const noexcept {
    return DeviceJetView<const U>(data_, batch_size_, coord_dim_, num_tokens_, channels_);
  }

  constexpr FERMINET_HD T* data() const noexcept { return data_; }
  constexpr FERMINET_HD std::size_t batch_size() const noexcept { return batch_size_; }
  constexpr FERMINET_HD std::size_t coord_dim() const noexcept { return coord_dim_; }
  constexpr FERMINET_HD std::size_t num_planes() const noexcept { return coord_dim_ + 2; }
  constexpr FERMINET_HD std::size_t num_tokens() const noexcept { return num_tokens_; }
  constexpr FERMINET_HD std::size_t channels() const noexcept { return channels_; }
  constexpr FERMINET_HD std::size_t flat_dim() const noexcept { return num_tokens_ * channels_; }
  constexpr FERMINET_HD std::size_t walker_stride() const noexcept {
    return (coord_dim_ + 2) * flat_dim();
  }
  constexpr FERMINET_HD std::size_t total_size() const noexcept {
    return batch_size_ * walker_stride();
  }
  constexpr FERMINET_HD bool empty() const noexcept {
    return data_ == nullptr || total_size() == 0;
  }

  constexpr FERMINET_HD DeviceJetView reshape_tokens(std::size_t new_tokens,
                                                     std::size_t new_channels) const noexcept {
    assert(new_tokens * new_channels == flat_dim());
    return DeviceJetView(data_, batch_size_, coord_dim_, new_tokens, new_channels);
  }

  constexpr FERMINET_HD T* walker_ptr(std::size_t b) const noexcept {
    return data_ + b * walker_stride();
  }
  constexpr FERMINET_HD T* val_ptr(std::size_t b) const noexcept { return walker_ptr(b); }
  constexpr FERMINET_HD T* grad_ptr(std::size_t b, std::size_t d) const noexcept {
    return walker_ptr(b) + (1 + d) * flat_dim();
  }
  constexpr FERMINET_HD T* lap_ptr(std::size_t b) const noexcept {
    return walker_ptr(b) + (coord_dim_ + 1) * flat_dim();
  }

  /// Stacked `[B * (D + 2) * T_tok, C]` view for single-call cuBLAS `cuda_linear_jet`.
  constexpr FERMINET_HD DeviceMatrixView<T> stacked_matrix() const noexcept {
    return DeviceMatrixView<T>(data_, batch_size_ * (coord_dim_ + 2) * num_tokens_, channels_,
                               channels_);
  }

 private:
  T* data_ = nullptr;
  std::size_t batch_size_ = 0;
  std::size_t coord_dim_ = 0;
  std::size_t num_tokens_ = 0;
  std::size_t channels_ = 0;
};

template <typename T>
using ConstDeviceJetView = DeviceJetView<const T>;

// =============================================================================
// RAII Device & Pinned Host Buffers
// =============================================================================

template <typename T = float>
class DeviceBuffer {
  static_assert(std::is_trivially_copyable_v<T>, "DeviceBuffer requires trivially copyable T");

 public:
  DeviceBuffer() noexcept = default;

  explicit DeviceBuffer(std::size_t count, bool zero_init = false, cudaStream_t stream = nullptr) {
    resize(count, zero_init, stream);
  }

  ~DeviceBuffer() {
    if (ptr_ != nullptr) {
      (void)cudaFree(ptr_);
    }
  }

  DeviceBuffer(const DeviceBuffer&) = delete;
  DeviceBuffer& operator=(const DeviceBuffer&) = delete;

  DeviceBuffer(DeviceBuffer&& other) noexcept
      : ptr_(other.ptr_), size_(other.size_), capacity_(other.capacity_) {
    other.ptr_ = nullptr;
    other.size_ = 0;
    other.capacity_ = 0;
  }

  DeviceBuffer& operator=(DeviceBuffer&& other) noexcept {
    if (this != &other) {
      if (ptr_ != nullptr) (void)cudaFree(ptr_);
      ptr_ = other.ptr_;
      size_ = other.size_;
      capacity_ = other.capacity_;
      other.ptr_ = nullptr;
      other.size_ = 0;
      other.capacity_ = 0;
    }
    return *this;
  }

  void resize(std::size_t count, bool zero_init = false, cudaStream_t stream = nullptr) {
    if (count > std::numeric_limits<std::size_t>::max() / sizeof(T)) {
      throw std::overflow_error("DeviceBuffer::resize: byte size overflow");
    }
    if (count > capacity_) {
      if (ptr_ != nullptr) {
        const cudaError_t free_err = cudaFree(ptr_);
        ptr_ = nullptr;
        capacity_ = 0;
        size_ = 0;
        FERMINET_CUDA_CHECK(free_err);
      }
      T* new_ptr = nullptr;
      FERMINET_CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&new_ptr), count * sizeof(T)));
      ptr_ = new_ptr;
      capacity_ = count;
    }
    size_ = count;
    if (zero_init && size_ > 0) {
      zero(stream);
    }
  }

  void zero(cudaStream_t stream = nullptr) {
    if (size_ == 0) return;
    if (stream != nullptr) {
      FERMINET_CUDA_CHECK(cudaMemsetAsync(ptr_, 0, size_ * sizeof(T), stream));
    } else {
      FERMINET_CUDA_CHECK(cudaMemset(ptr_, 0, size_ * sizeof(T)));
    }
  }

  void upload(const T* host_src, std::size_t count, cudaStream_t stream = nullptr) {
    if (count > size_) resize(count, false, stream);
    if (count == 0) return;
    if (stream != nullptr) {
      FERMINET_CUDA_CHECK(
          cudaMemcpyAsync(ptr_, host_src, count * sizeof(T), cudaMemcpyHostToDevice, stream));
    } else {
      FERMINET_CUDA_CHECK(cudaMemcpy(ptr_, host_src, count * sizeof(T), cudaMemcpyHostToDevice));
    }
  }

  void download(T* host_dst, std::size_t count, cudaStream_t stream = nullptr) const {
    assert(count <= size_);
    if (count == 0) return;
    if (stream != nullptr) {
      FERMINET_CUDA_CHECK(
          cudaMemcpyAsync(host_dst, ptr_, count * sizeof(T), cudaMemcpyDeviceToHost, stream));
    } else {
      FERMINET_CUDA_CHECK(cudaMemcpy(host_dst, ptr_, count * sizeof(T), cudaMemcpyDeviceToHost));
    }
  }

  T* data() noexcept { return ptr_; }
  const T* data() const noexcept { return ptr_; }
  std::size_t size() const noexcept { return size_; }
  std::size_t capacity() const noexcept { return capacity_; }
  std::size_t bytes() const noexcept { return size_ * sizeof(T); }
  bool empty() const noexcept { return size_ == 0; }

  DeviceMatrixView<T> matrix_view(std::size_t rows, std::size_t cols) noexcept {
    assert(rows * cols <= size_);
    return DeviceMatrixView<T>(ptr_, rows, cols, cols);
  }
  ConstDeviceMatrixView<T> matrix_view(std::size_t rows, std::size_t cols) const noexcept {
    assert(rows * cols <= size_);
    return ConstDeviceMatrixView<T>(ptr_, rows, cols, cols);
  }

  DeviceJetView<T> jet_view(std::size_t B, std::size_t D, std::size_t T_tok, std::size_t C) noexcept {
    assert(B * (D + 2) * T_tok * C <= size_);
    return DeviceJetView<T>(ptr_, B, D, T_tok, C);
  }
  ConstDeviceJetView<T> jet_view(std::size_t B,
                                 std::size_t D,
                                 std::size_t T_tok,
                                 std::size_t C) const noexcept {
    assert(B * (D + 2) * T_tok * C <= size_);
    return ConstDeviceJetView<T>(ptr_, B, D, T_tok, C);
  }

 private:
  T* ptr_ = nullptr;
  std::size_t size_ = 0;
  std::size_t capacity_ = 0;
};

/// Page-locked (`cudaHostAlloc`) host buffer for high-bandwidth async PCIe DMA staging.
template <typename T = float>
class PinnedHostBuffer {
  static_assert(std::is_trivially_copyable_v<T>, "PinnedHostBuffer requires trivially copyable T");

 public:
  PinnedHostBuffer() noexcept = default;

  explicit PinnedHostBuffer(std::size_t count) { resize(count); }

  ~PinnedHostBuffer() {
    if (ptr_ != nullptr) {
      (void)cudaFreeHost(ptr_);
    }
  }

  PinnedHostBuffer(const PinnedHostBuffer&) = delete;
  PinnedHostBuffer& operator=(const PinnedHostBuffer&) = delete;

  PinnedHostBuffer(PinnedHostBuffer&& other) noexcept
      : ptr_(other.ptr_), size_(other.size_), capacity_(other.capacity_) {
    other.ptr_ = nullptr;
    other.size_ = 0;
    other.capacity_ = 0;
  }

  PinnedHostBuffer& operator=(PinnedHostBuffer&& other) noexcept {
    if (this != &other) {
      if (ptr_ != nullptr) (void)cudaFreeHost(ptr_);
      ptr_ = other.ptr_;
      size_ = other.size_;
      capacity_ = other.capacity_;
      other.ptr_ = nullptr;
      other.size_ = 0;
      other.capacity_ = 0;
    }
    return *this;
  }

  void resize(std::size_t count) {
    if (count > std::numeric_limits<std::size_t>::max() / sizeof(T)) {
      throw std::overflow_error("PinnedHostBuffer::resize: byte size overflow");
    }
    if (count > capacity_) {
      if (ptr_ != nullptr) {
        const cudaError_t free_err = cudaFreeHost(ptr_);
        ptr_ = nullptr;
        capacity_ = 0;
        size_ = 0;
        FERMINET_CUDA_CHECK(free_err);
      }
      T* new_ptr = nullptr;
      FERMINET_CUDA_CHECK(
          cudaHostAlloc(reinterpret_cast<void**>(&new_ptr), count * sizeof(T), cudaHostAllocDefault));
      ptr_ = new_ptr;
      capacity_ = count;
    }
    size_ = count;
  }

  T* data() noexcept { return ptr_; }
  const T* data() const noexcept { return ptr_; }
  std::size_t size() const noexcept { return size_; }
  std::size_t capacity() const noexcept { return capacity_; }
  T& operator[](std::size_t i) noexcept { return ptr_[i]; }
  const T& operator[](std::size_t i) const noexcept { return ptr_[i]; }

 private:
  T* ptr_ = nullptr;
  std::size_t size_ = 0;
  std::size_t capacity_ = 0;
};

// =============================================================================
// Zero-`cudaMalloc` Bump-Pointer DeviceArena & Scoped Checkpoint Guard
// =============================================================================

class DeviceArena {
 public:
  explicit DeviceArena(std::size_t initial_bytes = 0) {
    if (initial_bytes > 0) {
      if (initial_bytes > std::numeric_limits<std::size_t>::max() - (kCudaAlign - 1)) {
        throw std::overflow_error("DeviceArena: initial_bytes alignment overflow");
      }
      add_slab(align_up_cuda(initial_bytes, kCudaAlign));
    }
  }

  ~DeviceArena() {
    for (auto& s : slabs_) {
      if (s.ptr != nullptr) {
        (void)cudaFree(s.ptr);
      }
    }
  }

  DeviceArena(const DeviceArena&) = delete;
  DeviceArena& operator=(const DeviceArena&) = delete;

  DeviceArena(DeviceArena&& other) noexcept
      : slabs_(std::move(other.slabs_)), slab_idx_(other.slab_idx_), offset_(other.offset_),
        live_(other.live_), peak_(other.peak_) {
    other.slab_idx_ = 0;
    other.offset_ = other.live_ = other.peak_ = 0;
  }

  struct Checkpoint {
    std::size_t slab_idx;
    std::size_t offset;
    std::size_t live;
  };

  Checkpoint save() const noexcept { return Checkpoint{slab_idx_, offset_, live_}; }

  void restore(Checkpoint cp) noexcept {
    assert(cp.slab_idx <= slabs_.size());
    slab_idx_ = cp.slab_idx;
    offset_ = cp.offset;
    live_ = cp.live;
  }

  void reset() noexcept {
    live_ = 0;
    slab_idx_ = 0;
    offset_ = 0;
  }

  std::size_t reusable_bytes() const noexcept {
    std::size_t available = 0;
    for (std::size_t i = slab_idx_; i < slabs_.size(); ++i) available += slabs_[i].capacity;
    return available - offset_;
  }

  // Nested arena scopes may release their allocations before the walker chunk returns.
  class Peak {
   public:
    explicit Peak(DeviceArena& arena) : arena_(arena), previous_(arena.peak_), start_(arena.live_) {
      arena_.peak_ = start_;
    }
    ~Peak() { arena_.peak_ = std::max(previous_, arena_.peak_); }
    std::size_t bytes() const { return arena_.peak_ - start_; }
   private:
    DeviceArena& arena_;
    std::size_t previous_, start_;
  };

  void* allocate_bytes(std::size_t bytes, std::size_t align = kCudaAlign) {
    if (align == 0 || (align & (align - 1)) != 0) {
      throw std::invalid_argument("DeviceArena::allocate_bytes: align must be a power of 2");
    }
    if (bytes == 0) bytes = align;
    const std::size_t max_align = std::max(align, kCudaAlign);
    if (bytes > std::numeric_limits<std::size_t>::max() - (max_align - 1)) {
      throw std::overflow_error("DeviceArena::allocate_bytes: byte size overflow");
    }
    if (slabs_.empty()) {
      add_slab(std::max<std::size_t>(align_up_cuda(bytes, max_align), 64ULL << 20));
    }
    std::size_t idx = slab_idx_;
    std::size_t cur_off = offset_;
    while (idx < slabs_.size()) {
      Slab& cur = slabs_[idx];
      if (cur_off <= cur.capacity &&
          cur_off <= std::numeric_limits<std::size_t>::max() - (align - 1)) {
        const std::size_t off = align_up_cuda(cur_off, align);
        if (off <= cur.capacity && bytes <= cur.capacity - off) {
          void* p = cur.ptr + off;
          slab_idx_ = idx;
          live_ += (off - cur_off) + bytes;
          peak_ = std::max(peak_, live_);
          offset_ = off + bytes;
          return p;
        }
      }
      ++idx;
      cur_off = 0;
    }
    const std::size_t last_cap = slabs_.back().capacity;
    const std::size_t doubled = (last_cap <= (128ULL << 20)) ? (last_cap * 2) : (256ULL << 20);
    const std::size_t next_cap = std::max(doubled, align_up_cuda(bytes, max_align));
    add_slab(next_cap);
    slab_idx_ = slabs_.size() - 1;
    offset_ = bytes;
    live_ += bytes;
    peak_ = std::max(peak_, live_);
    return slabs_.back().ptr;
  }

  template <typename T>
  T* alloc(std::size_t count, std::size_t align = kCudaAlign) {
    if (count > std::numeric_limits<std::size_t>::max() / sizeof(T)) {
      throw std::overflow_error("DeviceArena::alloc: byte size overflow");
    }
    return static_cast<T*>(allocate_bytes(count * sizeof(T), std::max(align, alignof(T))));
  }

  template <typename T>
  T* alloc_zero(std::size_t count, cudaStream_t stream = nullptr, std::size_t align = kCudaAlign) {
    T* p = alloc<T>(count, align);
    if (count > 0) {
      if (stream != nullptr) {
        FERMINET_CUDA_CHECK(cudaMemsetAsync(p, 0, count * sizeof(T), stream));
      } else {
        FERMINET_CUDA_CHECK(cudaMemset(p, 0, count * sizeof(T)));
      }
    }
    return p;
  }

  std::size_t total_capacity_bytes() const noexcept {
    std::size_t tot = 0;
    for (const auto& s : slabs_) tot += s.capacity;
    return tot;
  }

 private:
  struct Slab {
    std::uint8_t* ptr = nullptr;
    std::size_t capacity = 0;
  };

  void add_slab(std::size_t cap) {
    if (cap > std::numeric_limits<std::size_t>::max() - (kCudaAlign - 1)) {
      throw std::overflow_error("DeviceArena::add_slab: capacity alignment overflow");
    }
    const std::size_t aligned = align_up_cuda(cap, kCudaAlign);
    slabs_.reserve(slabs_.size() + 1);
    void* raw = nullptr;
    FERMINET_CUDA_CHECK(cudaMalloc(&raw, aligned));
    slabs_.push_back(Slab{static_cast<std::uint8_t*>(raw), aligned});
  }

  std::vector<Slab> slabs_;
  std::size_t slab_idx_ = 0;
  std::size_t offset_ = 0;
  std::size_t live_ = 0, peak_ = 0;
};

class DeviceArenaScope {
 public:
  explicit DeviceArenaScope(DeviceArena& arena) noexcept : arena_(arena), cp_(arena.save()) {}
  ~DeviceArenaScope() noexcept { arena_.restore(cp_); }

  DeviceArenaScope(const DeviceArenaScope&) = delete;
  DeviceArenaScope& operator=(const DeviceArenaScope&) = delete;

 private:
  DeviceArena& arena_;
  DeviceArena::Checkpoint cp_;
};

template <typename T = float>
inline DeviceMatrixView<T> make_device_arena_matrix(DeviceArena& arena,
                                                    std::size_t rows,
                                                    std::size_t cols,
                                                    bool zero_init = false,
                                                    cudaStream_t stream = nullptr) {
  const std::size_t total =
      detail::checked_mul_cuda(rows, cols, "make_device_arena_matrix: dimension overflow");
  T* p = zero_init ? arena.alloc_zero<T>(total, stream) : arena.alloc<T>(total);
  return DeviceMatrixView<T>(p, rows, cols, cols);
}

template <typename T = float>
inline DeviceJetView<T> make_device_arena_jet(DeviceArena& arena,
                                              std::size_t batch_size,
                                              std::size_t coord_dim,
                                              std::size_t num_tokens,
                                              std::size_t channels,
                                              bool zero_init = false,
                                              cudaStream_t stream = nullptr) {
  if (coord_dim > std::numeric_limits<std::size_t>::max() - 2) {
    throw std::overflow_error("make_device_arena_jet: coord_dim overflow");
  }
  const std::size_t planes = coord_dim + 2;
  const std::size_t bp =
      detail::checked_mul_cuda(batch_size, planes, "make_device_arena_jet: dimension overflow");
  const std::size_t bpt =
      detail::checked_mul_cuda(bp, num_tokens, "make_device_arena_jet: dimension overflow");
  const std::size_t total =
      detail::checked_mul_cuda(bpt, channels, "make_device_arena_jet: dimension overflow");
  T* p = zero_init ? arena.alloc_zero<T>(total, stream) : arena.alloc<T>(total);
  return DeviceJetView<T>(p, batch_size, coord_dim, num_tokens, channels);
}

}  // namespace ferminet::cuda
