#pragma once

#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <functional>
#include <mutex>
#include <string>
#include <thread>
#include <type_traits>
#include <vector>

#include "ferminet/cuda/buffer.hpp"
#include "ferminet/cuda/runtime.hpp"
#include "ferminet/cuda/wavefunction.hpp"

namespace ferminet::cuda {

namespace detail {
template <typename T>
struct type_identity {
  using type = T;
};
template <typename T>
using type_identity_t = typename type_identity<T>::type;
}  // namespace detail

/// Validate that `device_ids` is non-empty, duplicate-free, and every ordinal lies in
/// `[0, device_count())`. Throws `std::invalid_argument` on violation.
void validate_gpu_device_ids(const std::vector<int>& device_ids);

/// Parse a GPU specification string (`"0,1,2,3"` or `"all"`, case-insensitive) into validated,
/// duplicate-free CUDA device ordinals in `[0, device_count())`.
std::vector<int> parse_gpu_device_ids(const std::string& spec);

/// Contiguous balanced partition of `total` walkers across `num_ranks` devices:
/// `counts[g] = floor(total / num_ranks) + (g < total % num_ranks ? 1 : 0)`.
struct WalkerPartition {
  std::vector<std::size_t> counts;
  std::vector<std::size_t> offsets;

  std::size_t num_ranks() const noexcept { return counts.size(); }
  std::size_t total() const noexcept {
    return counts.empty() ? 0 : (offsets.back() + counts.back());
  }
};

/// Partition `total` walkers across `num_ranks >= 1` ranks.
WalkerPartition partition_walkers(std::size_t total, std::size_t num_ranks);

/// Deterministically derive a per-rank 64-bit RNG seed from `(seed, rank)`.
/// Returns `seed` unchanged for `rank == 0` (preserving single-GPU determinism) and a SplitMix64-
/// mixed seed distinct from `seed` and all other ranks for `rank != 0`.
inline std::uint64_t derive_rank_seed(std::uint64_t seed, int rank) noexcept {
  if (rank == 0) return seed;
  std::uint64_t x = seed ^ (static_cast<std::uint64_t>(rank) * 0x9E3779B97F4A7C15ULL);
  x += 0x9E3779B97F4A7C15ULL;
  x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
  x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
  x ^= (x >> 31);
  if (x == seed) x ^= 0x9E3779B97F4A7C15ULL;
  return x;
}

/// Persistent one-thread-per-GPU worker pool.
///
/// For `G > 1`, spawns `G` persistent `std::thread`s that each call `cudaSetDevice(device_ids[g])`
/// once at startup. For `G == 1`, spawns no threads and executes `parallel_for` inline on the
/// caller thread with zero synchronization overhead.
class DeviceWorkerPool {
 public:
  explicit DeviceWorkerPool(const std::vector<int>& device_ids);
  ~DeviceWorkerPool() noexcept;

  DeviceWorkerPool(const DeviceWorkerPool&) = delete;
  DeviceWorkerPool& operator=(const DeviceWorkerPool&) = delete;
  DeviceWorkerPool(DeviceWorkerPool&&) = delete;
  DeviceWorkerPool& operator=(DeviceWorkerPool&&) = delete;

  int rank_count() const noexcept { return static_cast<int>(device_ids_.size()); }
  int size() const noexcept { return rank_count(); }
  const std::vector<int>& device_ids() const noexcept { return device_ids_; }

  /// Dispatch `fn(rank)` across all `rank in [0, rank_count())` concurrently and wait for all
  /// ranks to finish. If any rank throws, waits for all other ranks to complete cleanly and
  /// rethrows the first captured exception via `std::exception_ptr`.
  void parallel_for(const std::function<void(int rank)>& fn);

 private:
  void worker_loop(int rank);
  void shutdown_threads() noexcept;

  std::vector<int> device_ids_;
  std::vector<std::thread> workers_;

  std::mutex call_mu_;
  std::mutex mu_;
  std::condition_variable cv_work_;
  std::condition_variable cv_done_;
  std::uint64_t generation_ = 0;
  std::size_t pending_ = 0;
  std::size_t ready_count_ = 0;
  bool stop_ = false;
  const std::function<void(int)>* current_fn_ = nullptr;
  std::exception_ptr startup_exception_ = nullptr;
  std::exception_ptr first_exception_ = nullptr;
};

/// Abstract single-node multi-GPU collective communication interface (`float` and `double`),
/// implemented by `CudaP2PComm` (zero-dependency CUDA P2P + pinned-host fallback) and ready for an
/// optional Phase-2 NCCL backend.
class DeviceComm {
 public:
  virtual ~DeviceComm() = default;

  virtual int rank_count() const noexcept = 0;
  virtual const std::vector<int>& device_ids() const noexcept = 0;
  virtual bool can_p2p(int src_rank, int dst_rank) const noexcept = 0;

  /// Deterministically accumulate `rank 0 -> G-1` into `dst_leader` on rank 0 (`dst_leader` may
  /// alias `srcs[0]`). When `weights` is non-empty (`weights.size() == G`), computes
  /// `sum_{g=0}^{G-1} weights[g] * srcs[g]` in deterministic rank order.
  template <typename T>
  void allreduce_sum_to_leader(const std::vector<CudaContext*>& ctxs,
                               const std::vector<const detail::type_identity_t<T>*>& srcs,
                               T* dst_leader,
                               std::size_t count,
                               const std::vector<double>& weights = {}) {
    static_assert(std::is_same_v<T, float> || std::is_same_v<T, double>,
                  "DeviceComm collectives support float and double");
    do_allreduce_sum_to_leader(ctxs, srcs, dst_leader, count, weights);
  }

  /// Broadcast `count` elements from `src_leader` (rank 0) to `dsts[g]` on every rank `g`
  /// (skipping `dsts[0]` when `dsts[0] == src_leader`).
  template <typename T>
  void broadcast_from_leader(const std::vector<CudaContext*>& ctxs,
                             const T* src_leader,
                             const std::vector<detail::type_identity_t<T>*>& dsts,
                             std::size_t count) {
    static_assert(std::is_same_v<T, float> || std::is_same_v<T, double>,
                  "DeviceComm collectives support float and double");
    do_broadcast_from_leader(ctxs, src_leader, dsts, count);
  }

  /// Concatenate per-rank `[row_counts[g], cols]` row slices into `[sum(row_counts), cols]` at
  /// `dst_leader` on rank 0 (`dst_leader` may alias `srcs[0]`).
  template <typename T>
  void gather_rows_to_leader(const std::vector<CudaContext*>& ctxs,
                             const std::vector<const detail::type_identity_t<T>*>& srcs,
                             const std::vector<std::size_t>& row_counts,
                             std::size_t cols,
                             T* dst_leader) {
    static_assert(std::is_same_v<T, float> || std::is_same_v<T, double>,
                  "DeviceComm collectives support float and double");
    do_gather_rows_to_leader(ctxs, srcs, row_counts, cols, dst_leader);
  }

  /// Scatter `[sum(row_counts), cols]` at `src_leader` (rank 0) into per-rank `[row_counts[g],
  /// cols]` buffers `dsts[g]` (`dsts[0]` may alias `src_leader`).
  template <typename T>
  void scatter_rows_from_leader(const std::vector<CudaContext*>& ctxs,
                                const T* src_leader,
                                const std::vector<std::size_t>& row_counts,
                                std::size_t cols,
                                const std::vector<detail::type_identity_t<T>*>& dsts) {
    static_assert(std::is_same_v<T, float> || std::is_same_v<T, double>,
                  "DeviceComm collectives support float and double");
    do_scatter_rows_from_leader(ctxs, src_leader, row_counts, cols, dsts);
  }

  /// Deterministically reduce (`rank 0 -> G-1`) every block's Kronecker (`d_A`, `d_G`) and
  /// diagonal (`d_diag`, `d_diag_sum`) buffers across `srcs` into `dst_leader` on rank 0
  /// (`&dst_leader` may alias `srcs[0]`). Optional `weights` (`weights.size() == G`) computes the
  /// exact weighted sum `sum_{g=0}^{G-1} weights[g] * (*srcs[g])` (e.g. `B_g / B`).
  template <typename T>
  void allreduce_kfac_stats_to_leader(
      const std::vector<CudaContext*>& ctxs,
      const std::vector<const DeviceKfacStats<detail::type_identity_t<T>>*>& srcs,
      DeviceKfacStats<T>& dst_leader,
      const std::vector<double>& weights = {}) {
    static_assert(std::is_same_v<T, float> || std::is_same_v<T, double>,
                  "DeviceComm collectives support float and double");
    do_allreduce_kfac_stats_to_leader(ctxs, srcs, dst_leader, weights);
  }

 protected:
  virtual void do_allreduce_sum_to_leader(const std::vector<CudaContext*>& ctxs,
                                          const std::vector<const float*>& srcs,
                                          float* dst_leader,
                                          std::size_t count,
                                          const std::vector<double>& weights) = 0;
  virtual void do_allreduce_sum_to_leader(const std::vector<CudaContext*>& ctxs,
                                          const std::vector<const double*>& srcs,
                                          double* dst_leader,
                                          std::size_t count,
                                          const std::vector<double>& weights) = 0;

  virtual void do_broadcast_from_leader(const std::vector<CudaContext*>& ctxs,
                                        const float* src_leader,
                                        const std::vector<float*>& dsts,
                                        std::size_t count) = 0;
  virtual void do_broadcast_from_leader(const std::vector<CudaContext*>& ctxs,
                                        const double* src_leader,
                                        const std::vector<double*>& dsts,
                                        std::size_t count) = 0;

  virtual void do_gather_rows_to_leader(const std::vector<CudaContext*>& ctxs,
                                        const std::vector<const float*>& srcs,
                                        const std::vector<std::size_t>& row_counts,
                                        std::size_t cols,
                                        float* dst_leader) = 0;
  virtual void do_gather_rows_to_leader(const std::vector<CudaContext*>& ctxs,
                                        const std::vector<const double*>& srcs,
                                        const std::vector<std::size_t>& row_counts,
                                        std::size_t cols,
                                        double* dst_leader) = 0;

  virtual void do_scatter_rows_from_leader(const std::vector<CudaContext*>& ctxs,
                                           const float* src_leader,
                                           const std::vector<std::size_t>& row_counts,
                                           std::size_t cols,
                                           const std::vector<float*>& dsts) = 0;
  virtual void do_scatter_rows_from_leader(const std::vector<CudaContext*>& ctxs,
                                           const double* src_leader,
                                           const std::vector<std::size_t>& row_counts,
                                           std::size_t cols,
                                           const std::vector<double*>& dsts) = 0;

  virtual void do_allreduce_kfac_stats_to_leader(const std::vector<CudaContext*>& ctxs,
                                                 const std::vector<const DeviceKfacStats<float>*>& srcs,
                                                 DeviceKfacStats<float>& dst_leader,
                                                 const std::vector<double>& weights) = 0;
  virtual void do_allreduce_kfac_stats_to_leader(const std::vector<CudaContext*>& ctxs,
                                                 const std::vector<const DeviceKfacStats<double>*>& srcs,
                                                 DeviceKfacStats<double>& dst_leader,
                                                 const std::vector<double>& weights) = 0;
};

/// Zero-dependency CUDA P2P (`cudaMemcpyPeerAsync`) collective communicator with automatic
/// pinned-host DMA fallback for non-P2P pairs and persistent scratch buffers (zero hot-step
/// `cudaMalloc` / `cudaMallocHost`).
class CudaP2PComm final : public DeviceComm {
 public:
  explicit CudaP2PComm(const std::vector<int>& device_ids, bool enable_p2p = true);
  ~CudaP2PComm() noexcept override;

  CudaP2PComm(const CudaP2PComm&) = delete;
  CudaP2PComm& operator=(const CudaP2PComm&) = delete;
  CudaP2PComm(CudaP2PComm&&) = delete;
  CudaP2PComm& operator=(CudaP2PComm&&) = delete;

  int rank_count() const noexcept override { return static_cast<int>(device_ids_.size()); }
  const std::vector<int>& device_ids() const noexcept override { return device_ids_; }
  bool can_p2p(int src_rank, int dst_rank) const noexcept override;

 protected:
  void do_allreduce_sum_to_leader(const std::vector<CudaContext*>& ctxs,
                                  const std::vector<const float*>& srcs,
                                  float* dst_leader,
                                  std::size_t count,
                                  const std::vector<double>& weights) override;
  void do_allreduce_sum_to_leader(const std::vector<CudaContext*>& ctxs,
                                  const std::vector<const double*>& srcs,
                                  double* dst_leader,
                                  std::size_t count,
                                  const std::vector<double>& weights) override;

  void do_broadcast_from_leader(const std::vector<CudaContext*>& ctxs,
                                const float* src_leader,
                                const std::vector<float*>& dsts,
                                std::size_t count) override;
  void do_broadcast_from_leader(const std::vector<CudaContext*>& ctxs,
                                const double* src_leader,
                                const std::vector<double*>& dsts,
                                std::size_t count) override;

  void do_gather_rows_to_leader(const std::vector<CudaContext*>& ctxs,
                                const std::vector<const float*>& srcs,
                                const std::vector<std::size_t>& row_counts,
                                std::size_t cols,
                                float* dst_leader) override;
  void do_gather_rows_to_leader(const std::vector<CudaContext*>& ctxs,
                                const std::vector<const double*>& srcs,
                                const std::vector<std::size_t>& row_counts,
                                std::size_t cols,
                                double* dst_leader) override;

  void do_scatter_rows_from_leader(const std::vector<CudaContext*>& ctxs,
                                   const float* src_leader,
                                   const std::vector<std::size_t>& row_counts,
                                   std::size_t cols,
                                   const std::vector<float*>& dsts) override;
  void do_scatter_rows_from_leader(const std::vector<CudaContext*>& ctxs,
                                   const double* src_leader,
                                   const std::vector<std::size_t>& row_counts,
                                   std::size_t cols,
                                   const std::vector<double*>& dsts) override;

  void do_allreduce_kfac_stats_to_leader(const std::vector<CudaContext*>& ctxs,
                                         const std::vector<const DeviceKfacStats<float>*>& srcs,
                                         DeviceKfacStats<float>& dst_leader,
                                         const std::vector<double>& weights) override;
  void do_allreduce_kfac_stats_to_leader(const std::vector<CudaContext*>& ctxs,
                                         const std::vector<const DeviceKfacStats<double>*>& srcs,
                                         DeviceKfacStats<double>& dst_leader,
                                         const std::vector<double>& weights) override;

 private:
  static constexpr std::size_t kInitialScratchBytes = 4ULL * 1024ULL * 1024ULL;
  static constexpr std::size_t kMaxStagingChunkBytes = 64ULL * 1024ULL * 1024ULL;

  void validate_contexts(const std::vector<CudaContext*>& ctxs, const char* op_name) const;
  void ensure_leader_scratch(CudaContext& leader_ctx, std::size_t bytes);
  void ensure_host_staging(std::size_t bytes);
  void wait_host_staging_idle_on(cudaStream_t stream) const;
  void sync_host_staging_dirty();

  template <typename T>
  void allreduce_sum_to_leader_typed(const std::vector<CudaContext*>& ctxs,
                                     const std::vector<const T*>& srcs,
                                     T* dst_leader,
                                     std::size_t count,
                                     const std::vector<double>& weights);

  template <typename T>
  void broadcast_from_leader_typed(const std::vector<CudaContext*>& ctxs,
                                   const T* src_leader,
                                   const std::vector<T*>& dsts,
                                   std::size_t count);

  template <typename T>
  void gather_rows_to_leader_typed(const std::vector<CudaContext*>& ctxs,
                                   const std::vector<const T*>& srcs,
                                   const std::vector<std::size_t>& row_counts,
                                   std::size_t cols,
                                   T* dst_leader);

  template <typename T>
  void scatter_rows_from_leader_typed(const std::vector<CudaContext*>& ctxs,
                                      const T* src_leader,
                                      const std::vector<std::size_t>& row_counts,
                                      std::size_t cols,
                                      const std::vector<T*>& dsts);

  template <typename T>
  void allreduce_kfac_stats_to_leader_typed(const std::vector<CudaContext*>& ctxs,
                                            const std::vector<const DeviceKfacStats<T>*>& srcs,
                                            DeviceKfacStats<T>& dst_leader,
                                            const std::vector<double>& weights);

  std::vector<int> device_ids_;
  std::vector<std::uint8_t> can_p2p_;  ///< Row-major `[G, G]`: `can_p2p_[src * G + dst]`

  DeviceBuffer<std::uint8_t> leader_scratch_;
  PinnedHostBuffer<std::uint8_t> host_staging_;

  CudaEventHandle leader_event_;
  std::vector<CudaEventHandle> rank_events_;
  std::vector<CudaEventHandle> leader_read_events_;
  std::vector<CudaEventHandle> host_staging_events_;
  std::vector<std::uint8_t> host_staging_dirty_;

  mutable std::mutex comm_mu_;
};

}  // namespace ferminet::cuda
