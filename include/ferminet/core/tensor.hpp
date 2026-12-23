#pragma once

#include <algorithm>
#include <array>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <vector>

#include "ferminet/core/arena.hpp"

namespace ferminet::core {

inline constexpr std::size_t kMaxTensorRank = 6;

/// Non-owning 2D row-major matrix view with configurable leading dimension (`ld`).
/// Supports zero-copy row slicing, submatrix views, and Arena-backed scratch matrices.
template <typename T = double>
class MatrixView {
 public:
  using value_type = T;

  constexpr MatrixView() noexcept = default;

  constexpr MatrixView(T* data, std::size_t rows, std::size_t cols, std::size_t ld) noexcept
      : data_(data), rows_(rows), cols_(cols), ld_(ld) {
    assert(ld >= cols);
  }

  constexpr MatrixView(T* data, std::size_t rows, std::size_t cols) noexcept
      : data_(data), rows_(rows), cols_(cols), ld_(cols) {}

  /// Implicit conversion from mutable view to const view: `MatrixView<T>` -> `MatrixView<const T>`.
  template <typename U = T, typename = std::enable_if_t<!std::is_const_v<U>>>
  constexpr operator MatrixView<const U>() const noexcept {
    return MatrixView<const U>(data_, rows_, cols_, ld_);
  }

  constexpr T* data() const noexcept { return data_; }
  constexpr std::size_t rows() const noexcept { return rows_; }
  constexpr std::size_t cols() const noexcept { return cols_; }
  constexpr std::size_t ld() const noexcept { return ld_; }
  constexpr std::size_t size() const noexcept { return rows_ * cols_; }
  constexpr bool empty() const noexcept { return rows_ == 0 || cols_ == 0; }
  constexpr bool is_contiguous() const noexcept { return ld_ == cols_ || rows_ <= 1; }

  constexpr T& operator()(std::size_t r, std::size_t c) const noexcept {
    assert(r < rows_ && c < cols_);
    return data_[r * ld_ + c];
  }

  constexpr T* row_ptr(std::size_t r) const noexcept {
    assert(r < rows_);
    return data_ + r * ld_;
  }

  constexpr MatrixView submatrix(std::size_t r0, std::size_t c0,
                                 std::size_t nr, std::size_t nc) const noexcept {
    assert(r0 + nr <= rows_ && c0 + nc <= cols_);
    return MatrixView(data_ + r0 * ld_ + c0, nr, nc, ld_);
  }

  constexpr MatrixView row_slice(std::size_t r0, std::size_t nr) const noexcept {
    assert(r0 + nr <= rows_);
    return MatrixView(data_ + r0 * ld_, nr, cols_, ld_);
  }

  template <typename U = T, typename = std::enable_if_t<!std::is_const_v<U>>>
  void fill(U val) const noexcept {
    if (is_contiguous()) {
      std::fill(data_, data_ + rows_ * cols_, val);
    } else {
      for (std::size_t r = 0; r < rows_; ++r) {
        std::fill(row_ptr(r), row_ptr(r) + cols_, val);
      }
    }
  }

  template <typename U = T, typename = std::enable_if_t<!std::is_const_v<U>>>
  void set_zero() const noexcept {
    if (empty()) return;
    if (is_contiguous()) {
      std::memset(data_, 0, rows_ * cols_ * sizeof(U));
    } else {
      for (std::size_t r = 0; r < rows_; ++r) {
        std::memset(row_ptr(r), 0, cols_ * sizeof(U));
      }
    }
  }

 private:
  T* data_ = nullptr;
  std::size_t rows_ = 0;
  std::size_t cols_ = 0;
  std::size_t ld_ = 0;
};

using ConstMatrixView = MatrixView<const double>;
using ConstMatrixViewF = MatrixView<const float>;

/// Non-owning contiguous row-major N-dimensional tensor view (up to rank 6).
template <typename T = double>
class TensorView {
 public:
  using value_type = T;

  constexpr TensorView() noexcept = default;

  TensorView(T* data, std::initializer_list<std::size_t> dims) noexcept
      : data_(data), rank_(dims.size()) {
    assert(rank_ <= kMaxTensorRank);
    std::size_t idx = 0;
    for (std::size_t d : dims) {
      shape_[idx++] = d;
    }
    compute_strides_and_size();
  }

  TensorView(T* data, const std::size_t* dims, std::size_t rank) noexcept
      : data_(data), rank_(rank) {
    assert(rank_ <= kMaxTensorRank);
    for (std::size_t i = 0; i < rank_; ++i) {
      shape_[i] = dims[i];
    }
    compute_strides_and_size();
  }

  template <typename U = T, typename = std::enable_if_t<!std::is_const_v<U>>>
  operator TensorView<const U>() const noexcept {
    return TensorView<const U>(data_, shape_.data(), rank_);
  }

  constexpr T* data() const noexcept { return data_; }
  constexpr std::size_t rank() const noexcept { return rank_; }
  constexpr std::size_t size() const noexcept { return size_; }
  constexpr bool empty() const noexcept { return size_ == 0; }

  constexpr std::size_t dim(std::size_t axis) const noexcept {
    assert(axis < rank_);
    return shape_[axis];
  }

  constexpr std::size_t stride(std::size_t axis) const noexcept {
    assert(axis < rank_);
    return strides_[axis];
  }

  const std::array<std::size_t, kMaxTensorRank>& shape() const noexcept { return shape_; }
  const std::array<std::size_t, kMaxTensorRank>& strides() const noexcept { return strides_; }

  constexpr T& operator[](std::size_t flat_idx) const noexcept {
    assert(flat_idx < size_);
    return data_[flat_idx];
  }

  constexpr T& operator()(std::size_t i0) const noexcept {
    assert(rank_ == 1 && i0 < shape_[0]);
    return data_[i0];
  }

  constexpr T& operator()(std::size_t i0, std::size_t i1) const noexcept {
    assert(rank_ == 2 && i0 < shape_[0] && i1 < shape_[1]);
    return data_[i0 * strides_[0] + i1];
  }

  constexpr T& operator()(std::size_t i0, std::size_t i1, std::size_t i2) const noexcept {
    assert(rank_ == 3 && i0 < shape_[0] && i1 < shape_[1] && i2 < shape_[2]);
    return data_[i0 * strides_[0] + i1 * strides_[1] + i2];
  }

  constexpr T& operator()(std::size_t i0, std::size_t i1,
                          std::size_t i2, std::size_t i3) const noexcept {
    assert(rank_ == 4 && i0 < shape_[0] && i1 < shape_[1] && i2 < shape_[2] && i3 < shape_[3]);
    return data_[i0 * strides_[0] + i1 * strides_[1] + i2 * strides_[2] + i3];
  }

  MatrixView<T> as_matrix() const noexcept {
    assert(rank_ == 2);
    return MatrixView<T>(data_, shape_[0], shape_[1], shape_[1]);
  }

  MatrixView<T> flatten_to_matrix(std::size_t rows, std::size_t cols) const noexcept {
    assert(rows * cols == size_);
    return MatrixView<T>(data_, rows, cols, cols);
  }

  TensorView<T> reshape(std::initializer_list<std::size_t> new_dims) const noexcept {
    TensorView<T> out(data_, new_dims);
    assert(out.size() == size_);
    return out;
  }

  template <typename U = T, typename = std::enable_if_t<!std::is_const_v<U>>>
  void fill(U val) const noexcept {
    std::fill(data_, data_ + size_, val);
  }

  template <typename U = T, typename = std::enable_if_t<!std::is_const_v<U>>>
  void set_zero() const noexcept {
    if (size_ > 0) {
      std::memset(data_, 0, size_ * sizeof(U));
    }
  }

 private:
  void compute_strides_and_size() noexcept {
    if (rank_ == 0) {
      size_ = 0;
      return;
    }
    std::size_t s = 1;
    for (std::size_t i = rank_; i > 0; --i) {
      strides_[i - 1] = s;
      s *= shape_[i - 1];
    }
    size_ = s;
  }

  T* data_ = nullptr;
  std::size_t rank_ = 0;
  std::size_t size_ = 0;
  std::array<std::size_t, kMaxTensorRank> shape_{};
  std::array<std::size_t, kMaxTensorRank> strides_{};
};

using ConstTensorView = TensorView<const double>;
using ConstTensorViewF = TensorView<const float>;

/// Owning 64-byte aligned contiguous Tensor (`double` primary, `float` supported).
template <typename T = double>
class Tensor {
  static_assert(std::is_trivially_copyable_v<T>, "Tensor requires trivially copyable scalar type");

 public:
  using value_type = T;

  Tensor() noexcept = default;

  explicit Tensor(std::initializer_list<std::size_t> dims, bool zero_init = true) {
    resize(dims, zero_init);
  }

  Tensor(const std::size_t* dims, std::size_t rank, bool zero_init = true) {
    resize(dims, rank, zero_init);
  }

  explicit Tensor(const std::vector<std::size_t>& dims, bool zero_init = true) {
    resize(dims.data(), dims.size(), zero_init);
  }

  ~Tensor() {
    aligned_free(data_);
  }

  Tensor(const Tensor& other) {
    if (other.rank_ > 0) {
      resize(other.shape_.data(), other.rank_, false);
      if (size_ > 0) {
        std::memcpy(data_, other.data_, size_ * sizeof(T));
      }
    }
  }

  Tensor& operator=(const Tensor& other) {
    if (this != &other) {
      if (other.rank_ == 0) {
        clear();
      } else {
        resize(other.shape_.data(), other.rank_, false);
        if (size_ > 0) {
          std::memcpy(data_, other.data_, size_ * sizeof(T));
        }
      }
    }
    return *this;
  }

  Tensor(Tensor&& other) noexcept
      : data_(other.data_),
        capacity_(other.capacity_),
        rank_(other.rank_),
        size_(other.size_),
        shape_(other.shape_),
        strides_(other.strides_) {
    other.data_ = nullptr;
    other.capacity_ = 0;
    other.rank_ = 0;
    other.size_ = 0;
  }

  Tensor& operator=(Tensor&& other) noexcept {
    if (this != &other) {
      aligned_free(data_);
      data_ = other.data_;
      capacity_ = other.capacity_;
      rank_ = other.rank_;
      size_ = other.size_;
      shape_ = other.shape_;
      strides_ = other.strides_;
      other.data_ = nullptr;
      other.capacity_ = 0;
      other.rank_ = 0;
      other.size_ = 0;
    }
    return *this;
  }

  void clear() noexcept {
    rank_ = 0;
    size_ = 0;
  }

  void resize(std::initializer_list<std::size_t> dims, bool zero_init = true) {
    if (dims.size() > kMaxTensorRank) {
      throw std::invalid_argument("Tensor rank exceeds kMaxTensorRank (6)");
    }
    std::array<std::size_t, kMaxTensorRank> tmp{};
    std::size_t idx = 0;
    for (std::size_t d : dims) {
      tmp[idx++] = d;
    }
    resize(tmp.data(), dims.size(), zero_init);
  }

  void resize(const std::size_t* dims, std::size_t rank, bool zero_init = true) {
    if (rank > kMaxTensorRank) {
      throw std::invalid_argument("Tensor rank exceeds kMaxTensorRank (6)");
    }
    if (rank == 0) {
      rank_ = 0;
      size_ = 0;
      shape_.fill(0);
      strides_.fill(0);
      return;
    }
    if (dims == nullptr) {
      throw std::invalid_argument("Tensor::resize: null dims pointer for non-zero rank");
    }
    std::array<std::size_t, kMaxTensorRank> new_shape{};
    std::array<std::size_t, kMaxTensorRank> new_strides{};
    for (std::size_t i = 0; i < rank; ++i) {
      new_shape[i] = dims[i];
    }
    std::size_t new_size = 1;
    for (std::size_t i = rank; i > 0; --i) {
      new_strides[i - 1] = new_size;
      const std::size_t d = new_shape[i - 1];
      if (d != 0 && new_size > std::numeric_limits<std::size_t>::max() / d) {
        throw std::overflow_error("Tensor element count overflow");
      }
      new_size *= d;
    }
    constexpr std::size_t kMaxAllocBytes =
        std::numeric_limits<std::size_t>::max() - (kCacheLineAlign - 1);
    if (new_size > kMaxAllocBytes / sizeof(T)) {
      throw std::overflow_error("Tensor byte size overflow");
    }
    if (new_size > capacity_) {
      T* new_data = static_cast<T*>(aligned_malloc(new_size * sizeof(T), kCacheLineAlign));
      aligned_free(data_);
      data_ = new_data;
      capacity_ = new_size;
    }
    rank_ = rank;
    size_ = new_size;
    shape_ = new_shape;
    strides_ = new_strides;
    if (zero_init && size_ > 0) {
      std::memset(data_, 0, size_ * sizeof(T));
    }
  }

  T* data() noexcept { return data_; }
  const T* data() const noexcept { return data_; }
  std::size_t rank() const noexcept { return rank_; }
  std::size_t size() const noexcept { return size_; }
  std::size_t capacity() const noexcept { return capacity_; }
  bool empty() const noexcept { return size_ == 0; }

  bool is_aligned(std::size_t align = kCacheLineAlign) const noexcept {
    return (reinterpret_cast<std::uintptr_t>(data_) % align) == 0;
  }

  std::size_t dim(std::size_t axis) const noexcept {
    assert(axis < rank_);
    return shape_[axis];
  }

  std::size_t stride(std::size_t axis) const noexcept {
    assert(axis < rank_);
    return strides_[axis];
  }

  const std::array<std::size_t, kMaxTensorRank>& shape() const noexcept { return shape_; }

  T& operator[](std::size_t flat_idx) noexcept {
    assert(flat_idx < size_);
    return data_[flat_idx];
  }
  const T& operator[](std::size_t flat_idx) const noexcept {
    assert(flat_idx < size_);
    return data_[flat_idx];
  }

  T& operator()(std::size_t i0) noexcept {
    assert(rank_ == 1 && i0 < shape_[0]);
    return data_[i0];
  }
  const T& operator()(std::size_t i0) const noexcept {
    assert(rank_ == 1 && i0 < shape_[0]);
    return data_[i0];
  }

  T& operator()(std::size_t i0, std::size_t i1) noexcept {
    assert(rank_ == 2 && i0 < shape_[0] && i1 < shape_[1]);
    return data_[i0 * strides_[0] + i1];
  }
  const T& operator()(std::size_t i0, std::size_t i1) const noexcept {
    assert(rank_ == 2 && i0 < shape_[0] && i1 < shape_[1]);
    return data_[i0 * strides_[0] + i1];
  }

  T& operator()(std::size_t i0, std::size_t i1, std::size_t i2) noexcept {
    assert(rank_ == 3 && i0 < shape_[0] && i1 < shape_[1] && i2 < shape_[2]);
    return data_[i0 * strides_[0] + i1 * strides_[1] + i2];
  }
  const T& operator()(std::size_t i0, std::size_t i1, std::size_t i2) const noexcept {
    assert(rank_ == 3 && i0 < shape_[0] && i1 < shape_[1] && i2 < shape_[2]);
    return data_[i0 * strides_[0] + i1 * strides_[1] + i2];
  }

  T& operator()(std::size_t i0, std::size_t i1, std::size_t i2, std::size_t i3) noexcept {
    assert(rank_ == 4 && i0 < shape_[0] && i1 < shape_[1] && i2 < shape_[2] && i3 < shape_[3]);
    return data_[i0 * strides_[0] + i1 * strides_[1] + i2 * strides_[2] + i3];
  }
  const T& operator()(std::size_t i0, std::size_t i1,
                      std::size_t i2, std::size_t i3) const noexcept {
    assert(rank_ == 4 && i0 < shape_[0] && i1 < shape_[1] && i2 < shape_[2] && i3 < shape_[3]);
    return data_[i0 * strides_[0] + i1 * strides_[1] + i2 * strides_[2] + i3];
  }

  void fill(T val) noexcept {
    std::fill(data_, data_ + size_, val);
  }

  void set_zero() noexcept {
    if (size_ > 0) {
      std::memset(data_, 0, size_ * sizeof(T));
    }
  }

  TensorView<T> view() noexcept { return TensorView<T>(data_, shape_.data(), rank_); }
  TensorView<const T> view() const noexcept {
    return TensorView<const T>(data_, shape_.data(), rank_);
  }

  MatrixView<T> matrix_view() noexcept {
    assert(rank_ == 2);
    return MatrixView<T>(data_, shape_[0], shape_[1], shape_[1]);
  }
  MatrixView<const T> matrix_view() const noexcept {
    assert(rank_ == 2);
    return MatrixView<const T>(data_, shape_[0], shape_[1], shape_[1]);
  }

 private:
  T* data_ = nullptr;
  std::size_t capacity_ = 0;
  std::size_t rank_ = 0;
  std::size_t size_ = 0;
  std::array<std::size_t, kMaxTensorRank> shape_{};
  std::array<std::size_t, kMaxTensorRank> strides_{};
};

using TensorF = Tensor<float>;

/// Allocate a 64-byte aligned `MatrixView<T>` directly on an `Arena` with zero heap allocation.
template <typename T = double>
inline MatrixView<T> make_arena_matrix(Arena& arena, std::size_t rows, std::size_t cols,
                                       bool zero_init = false) {
  T* ptr = zero_init ? arena.alloc_zero<T>(rows * cols) : arena.alloc<T>(rows * cols);
  return MatrixView<T>(ptr, rows, cols, cols);
}

/// Allocate a 64-byte aligned `TensorView<T>` directly on an `Arena` with zero heap allocation.
template <typename T = double>
inline TensorView<T> make_arena_tensor(Arena& arena, std::initializer_list<std::size_t> dims,
                                       bool zero_init = false) {
  std::size_t total = 1;
  for (std::size_t d : dims) {
    total *= d;
  }
  T* ptr = zero_init ? arena.alloc_zero<T>(total) : arena.alloc<T>(total);
  return TensorView<T>(ptr, dims);
}

}  // namespace ferminet::core
