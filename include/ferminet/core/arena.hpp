#pragma once

#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <new>
#include <type_traits>
#include <vector>

namespace ferminet::core {

/// Cache-line & AVX-512 ZMM register alignment (64 bytes = 8 doubles = 16 floats).
inline constexpr std::size_t kCacheLineAlign = 64;

/// Round `n` up to the next multiple of `align` (`align` must be a power of 2).
constexpr std::size_t align_up(std::size_t n, std::size_t align = kCacheLineAlign) noexcept {
  return (n + align - 1) & ~(align - 1);
}

/// Allocate 64-byte aligned raw memory using POSIX aligned_alloc / posix_memalign.
inline void* aligned_malloc(std::size_t bytes, std::size_t align = kCacheLineAlign) {
  if (bytes == 0) {
    return nullptr;
  }
  const std::size_t padded = align_up(bytes, align);
  void* ptr = nullptr;
  if (posix_memalign(&ptr, align, padded) != 0 || ptr == nullptr) {
    throw std::bad_alloc();
  }
  return ptr;
}

inline void aligned_free(void* ptr) noexcept {
  std::free(ptr);
}

/// Zero-allocation bump-pointer Arena for hot per-walker loops (MCMC, Forward-Laplacian Jet, ECP).
/// Automatically grows by adding 64-byte aligned slabs if capacity is exceeded, and resets in O(1)
/// to reuse warm L2/L3 cache pages across VMC steps with zero OS/malloc contention.
class Arena {
 public:
  explicit Arena(std::size_t initial_bytes = 4ULL * 1024ULL * 1024ULL) {
    if (initial_bytes > 0) {
      add_slab(align_up(initial_bytes, kCacheLineAlign));
    }
  }

  ~Arena() {
    for (auto& s : slabs_) {
      aligned_free(s.ptr);
    }
  }

  Arena(const Arena&) = delete;
  Arena& operator=(const Arena&) = delete;

  Arena(Arena&& other) noexcept
      : slabs_(std::move(other.slabs_)),
        slab_idx_(other.slab_idx_),
        offset_(other.offset_) {
    other.slab_idx_ = 0;
    other.offset_ = 0;
  }

  Arena& operator=(Arena&& other) noexcept {
    if (this != &other) {
      for (auto& s : slabs_) {
        aligned_free(s.ptr);
      }
      slabs_ = std::move(other.slabs_);
      slab_idx_ = other.slab_idx_;
      offset_ = other.offset_;
      other.slab_idx_ = 0;
      other.offset_ = 0;
    }
    return *this;
  }

  struct Checkpoint {
    std::size_t slab_idx;
    std::size_t offset;
  };

  /// Save current bump pointer position for O(1) scoped rewind.
  Checkpoint save() const noexcept {
    return Checkpoint{slab_idx_, offset_};
  }

  /// Rewind bump pointer back to a saved checkpoint in O(1).
  void restore(Checkpoint cp) noexcept {
    assert(cp.slab_idx <= slabs_.size());
    slab_idx_ = cp.slab_idx;
    offset_ = cp.offset;
  }

  /// Reset the entire arena to empty in O(1), keeping allocated slabs warm for reuse.
  void reset() noexcept {
    slab_idx_ = 0;
    offset_ = 0;
  }

  /// Allocate `bytes` aligned to `align` (default 64B for AVX-512).
  void* allocate_bytes(std::size_t bytes, std::size_t align = kCacheLineAlign) {
    if (bytes == 0) {
      bytes = align;
    }
    assert((align & (align - 1)) == 0 && "Alignment must be a power of 2");
    if (slabs_.empty()) {
      add_slab(std::max<std::size_t>(align_up(bytes, align), 1ULL << 20));
    }

    while (true) {
      Slab& cur = slabs_[slab_idx_];
      const std::size_t aligned_off = align_up(offset_, align);
      if (aligned_off + bytes <= cur.capacity) {
        void* p = cur.ptr + aligned_off;
        offset_ = aligned_off + bytes;
        return p;
      }
      if (slab_idx_ + 1 < slabs_.size()) {
        ++slab_idx_;
        offset_ = 0;
      } else {
        const std::size_t next_cap = std::max(cur.capacity * 2, align_up(bytes, align));
        add_slab(next_cap);
        ++slab_idx_;
        offset_ = 0;
      }
    }
  }

  /// Allocate uninitialized array of `count` trivially copyable elements, 64-byte aligned.
  template <typename T>
  T* alloc(std::size_t count, std::size_t align = kCacheLineAlign) {
    static_assert(std::is_trivially_destructible_v<T>,
                  "Arena::alloc requires trivially destructible types");
    const std::size_t eff_align = std::max(align, alignof(T));
    return static_cast<T*>(allocate_bytes(count * sizeof(T), eff_align));
  }

  /// Allocate zero-initialized array of `count` elements, 64-byte aligned.
  template <typename T>
  T* alloc_zero(std::size_t count, std::size_t align = kCacheLineAlign) {
    T* ptr = alloc<T>(count, align);
    if (count > 0) {
      std::memset(static_cast<void*>(ptr), 0, count * sizeof(T));
    }
    return ptr;
  }

  std::size_t total_capacity_bytes() const noexcept {
    std::size_t total = 0;
    for (const auto& s : slabs_) {
      total += s.capacity;
    }
    return total;
  }

  std::size_t used_bytes_in_current_slab() const noexcept {
    return offset_;
  }

 private:
  struct Slab {
    std::uint8_t* ptr = nullptr;
    std::size_t capacity = 0;
  };

  void add_slab(std::size_t cap) {
    const std::size_t aligned_cap = align_up(cap, kCacheLineAlign);
    auto* mem = static_cast<std::uint8_t*>(aligned_malloc(aligned_cap, kCacheLineAlign));
    slabs_.push_back(Slab{mem, aligned_cap});
  }

  std::vector<Slab> slabs_;
  std::size_t slab_idx_ = 0;
  std::size_t offset_ = 0;
};

/// RAII scope guard that rewinds an Arena to its entry checkpoint on scope exit.
class ArenaScope {
 public:
  explicit ArenaScope(Arena& arena) noexcept : arena_(arena), cp_(arena.save()) {}
  ~ArenaScope() noexcept { arena_.restore(cp_); }

  ArenaScope(const ArenaScope&) = delete;
  ArenaScope& operator=(const ArenaScope&) = delete;

  Arena& arena() noexcept { return arena_; }

 private:
  Arena& arena_;
  Arena::Checkpoint cp_;
};

}  // namespace ferminet::core
