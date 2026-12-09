#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <memory>
#include <mutex>
#include <vector>

#ifdef FERMINET_HAS_OPENMP
#include <omp.h>
#endif

#include "ferminet/core/arena.hpp"
#include "ferminet/core/linalg.hpp"
#include "ferminet/core/rng.hpp"

namespace ferminet::core {

inline int max_threads() noexcept {
#ifdef FERMINET_HAS_OPENMP
  return omp_get_max_threads();
#else
  return 1;
#endif
}

inline int thread_id() noexcept {
#ifdef FERMINET_HAS_OPENMP
  return omp_get_thread_num();
#else
  return 0;
#endif
}

/// Persistent pool of per-thread 64-byte aligned Arenas so OpenMP walker threads never contend
/// on heap allocators and retain NUMA-local physical pages via first-touch initialization.
class ThreadArenaPool {
 public:
  explicit ThreadArenaPool(std::size_t per_thread_bytes = 8ULL * 1024ULL * 1024ULL,
                           int num_threads = 0) {
    ensure_capacity(num_threads > 0 ? num_threads : max_threads(), per_thread_bytes);
  }

  void ensure_capacity(int nthreads, std::size_t per_thread_bytes = 8ULL * 1024ULL * 1024ULL) {
    std::lock_guard<std::mutex> lk(mu_);
    const std::size_t n = static_cast<std::size_t>(nthreads > 0 ? nthreads : 1);
    if (arenas_.size() < n) {
      arenas_.resize(n);
      // First-touch initialize each thread's Arena slab on that OpenMP thread for NUMA locality!
#ifdef FERMINET_HAS_OPENMP
      if (!omp_in_parallel()) {
#pragma omp parallel num_threads(nthreads)
        {
          const int tid = omp_get_thread_num();
          if (static_cast<std::size_t>(tid) < n && !arenas_[static_cast<std::size_t>(tid)]) {
            arenas_[static_cast<std::size_t>(tid)] = std::make_unique<Arena>(per_thread_bytes);
            // Touch pages on the local NUMA socket:
            volatile auto* p =
                arenas_[static_cast<std::size_t>(tid)]->alloc_zero<std::uint8_t>(per_thread_bytes);
            (void)p;
            arenas_[static_cast<std::size_t>(tid)]->reset();
          }
        }
      }
#endif
      for (std::size_t i = 0; i < n; ++i) {
        if (!arenas_[i]) {
          arenas_[i] = std::make_unique<Arena>(per_thread_bytes);
        }
      }
    }
  }

  Arena& get(int tid = thread_id()) noexcept {
    return *arenas_[static_cast<std::size_t>(tid)];
  }

  void reset_all() noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    for (auto& a : arenas_) {
      if (a) a->reset();
    }
  }

  std::size_t size() const noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    return arenas_.size();
  }

 private:
  mutable std::mutex mu_;
  std::vector<std::unique_ptr<Arena>> arenas_;
};

/// Global default NUMA-local thread arena pool for walker execution.
inline ThreadArenaPool& global_arena_pool() {
  static ThreadArenaPool pool(8ULL * 1024ULL * 1024ULL);
  return pool;
}

namespace detail {
inline std::atomic<bool>& global_arena_pool_in_use() noexcept {
  static std::atomic<bool> flag{false};
  return flag;
}

inline ThreadArenaPool& thread_local_fallback_pool() {
  static thread_local ThreadArenaPool tls_pool(8ULL * 1024ULL * 1024ULL, 1);
  return tls_pool;
}

inline bool& thread_local_fallback_in_use() noexcept {
  static thread_local bool in_use = false;
  return in_use;
}
}  // namespace detail

enum class WalkerSchedule {
  kStatic,   ///< Best for uniform walker workloads (FermiNet/Psiformer forward & MCMC).
  kGuided,   ///< Best for variable-cost walker workloads (e.g. adaptive quadrature / rejections).
};

/// Execute `fn(walker_idx, arena, rng)` across `[0, num_walkers)` in parallel with:
///  1. Automatic single-threaded BLAS per OpenMP worker (zero nested MKL oversubscription),
///  2. Scoped O(1) Arena reset after every walker (`ArenaScope`),
///  3. Deterministic thread-count-independent `PCG64` seeded by `(base_seed, step, walker_idx)`,
///  4. Safe C++ exception capture and rethrow on the calling thread.
template <typename Func>
void parallel_for_walkers(std::size_t num_walkers,
                          std::uint64_t base_seed,
                          std::uint64_t step,
                          Func&& fn,
                          ThreadArenaPool& pool = global_arena_pool(),
                          int requested_threads = 0,
                          WalkerSchedule sched = WalkerSchedule::kStatic) {
  if (num_walkers == 0) return;

  int nthreads = requested_threads > 0 ? requested_threads : max_threads();
#ifdef FERMINET_HAS_OPENMP
  if (omp_in_parallel()) {
    nthreads = 1;  // Prevent nested OpenMP teams from aliasing worker Arena slots
  }
#endif

  // If multiple GIL-released Python threads (or nested callers) concurrently invoke
  // `parallel_for_walkers` with the default `global_arena_pool()`, transparently isolate
  // concurrent callers onto a private fallback pool so two threads never share an `Arena`.
  bool claimed_global = false;
  if (&pool == &global_arena_pool()) {
    bool expected = false;
    claimed_global = detail::global_arena_pool_in_use().compare_exchange_strong(
        expected, true, std::memory_order_acquire);
  }
  struct GlobalPoolClaimGuard {
    bool active;
    ~GlobalPoolClaimGuard() noexcept {
      if (active) {
        detail::global_arena_pool_in_use().store(false, std::memory_order_release);
      }
    }
  } claim_guard{claimed_global};

  bool claimed_tls_fallback = false;
  struct TlsPoolClaimGuard {
    bool active;
    ~TlsPoolClaimGuard() noexcept {
      if (active) {
        detail::thread_local_fallback_in_use() = false;
      }
    }
  } tls_claim_guard{false};

  std::unique_ptr<ThreadArenaPool> fallback_pool;
  ThreadArenaPool* active_pool = &pool;
  if (&pool == &global_arena_pool() && !claimed_global) {
    if (!detail::thread_local_fallback_in_use()) {
      detail::thread_local_fallback_in_use() = true;
      claimed_tls_fallback = true;
      tls_claim_guard.active = true;
      active_pool = &detail::thread_local_fallback_pool();
      active_pool->ensure_capacity(nthreads);
    } else {
      fallback_pool = std::make_unique<ThreadArenaPool>(1ULL * 1024ULL * 1024ULL, nthreads);
      active_pool = fallback_pool.get();
    }
  } else {
    active_pool->ensure_capacity(nthreads);
  }
  (void)claimed_tls_fallback;

  // Outer guard forces process-global BLAS backends (e.g. OpenBLAS) to 1 thread across the full sweep.
  linalg::ScopedBlasSingleThread outer_blas_guard;

  std::exception_ptr captured_exc = nullptr;
  std::mutex exc_mutex;

#ifdef FERMINET_HAS_OPENMP
  if (nthreads > 1 && num_walkers > 1) {
    if (sched == WalkerSchedule::kStatic) {
#pragma omp parallel num_threads(nthreads)
      {
        linalg::ScopedBlasSingleThread blas_guard;
        Arena& thread_arena = active_pool->get(omp_get_thread_num());
#pragma omp for schedule(static)
        for (std::size_t w = 0; w < num_walkers; ++w) {
          ArenaScope scope(thread_arena);
          PCG64 rng = PCG64::for_walker(base_seed, step, w);
          try {
            fn(w, thread_arena, rng);
          } catch (...) {
            std::lock_guard<std::mutex> lk(exc_mutex);
            if (!captured_exc) captured_exc = std::current_exception();
          }
        }
      }
    } else {
#pragma omp parallel num_threads(nthreads)
      {
        linalg::ScopedBlasSingleThread blas_guard;
        Arena& thread_arena = active_pool->get(omp_get_thread_num());
#pragma omp for schedule(guided)
        for (std::size_t w = 0; w < num_walkers; ++w) {
          ArenaScope scope(thread_arena);
          PCG64 rng = PCG64::for_walker(base_seed, step, w);
          try {
            fn(w, thread_arena, rng);
          } catch (...) {
            std::lock_guard<std::mutex> lk(exc_mutex);
            if (!captured_exc) captured_exc = std::current_exception();
          }
        }
      }
    }
  } else
#endif
  {
    linalg::ScopedBlasSingleThread blas_guard;
    Arena& thread_arena = active_pool->get(0);
    for (std::size_t w = 0; w < num_walkers; ++w) {
      ArenaScope scope(thread_arena);
      PCG64 rng = PCG64::for_walker(base_seed, step, w);
      fn(w, thread_arena, rng);
    }
  }

  if (captured_exc) {
    std::rethrow_exception(captured_exc);
  }
}

/// Deterministic ordered parallel reduction across walkers: evaluates `fn(w, arena, rng) -> Value`
/// in parallel, stores per-walker results, and reduces in strict `w = 0 .. num_walkers-1` order so
/// floating-point sums are bit-reproducible regardless of `OMP_NUM_THREADS`!
template <typename Value, typename MapFunc, typename ReduceFunc>
Value parallel_reduce_walkers(std::size_t num_walkers,
                              std::uint64_t base_seed,
                              std::uint64_t step,
                              Value init,
                              MapFunc&& map_fn,
                              ReduceFunc&& reduce_fn,
                              ThreadArenaPool& pool = global_arena_pool(),
                              int requested_threads = 0) {
  std::vector<Value> partial(num_walkers, init);
  parallel_for_walkers(
      num_walkers, base_seed, step,
      [&](std::size_t w, Arena& arena, PCG64& rng) {
        partial[w] = map_fn(w, arena, rng);
      },
      pool, requested_threads, WalkerSchedule::kStatic);

  Value acc = std::move(init);
  for (std::size_t w = 0; w < num_walkers; ++w) {
    acc = reduce_fn(std::move(acc), partial[w]);
  }
  return acc;
}

}  // namespace ferminet::core
