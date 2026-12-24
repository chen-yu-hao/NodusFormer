// Phase 1 single-node multi-GPU verification suite:
//   1. Unit tests (CPU/1-GPU safe): partition_walkers, derive_rank_seed, parse_gpu_device_ids,
//      DeviceWorkerPool (1-GPU inline & 2-GPU threaded + exception propagation)
//   2. CudaP2PComm collective tests (float & double, P2P & pinned-host fallback):
//      allreduce_sum_to_leader, broadcast_from_leader, gather_rows_to_leader,
//      scatter_rows_from_leader, allreduce_kfac_stats_to_leader
//   3. Exact 1-GPU vs 2-GPU mathematical parity (FP64 < 1e-10, FP32 < 1e-4) across
//      adam, kfac, spring, kspring, ekspring, res, lifecycle_ekspring (divisible & non-divisible B)
//   4. 1 <-> 2 GPU checkpoint save/restore interoperability (non-divisible B)
//   5. Multi-step stability & parameter cache invalidation (2-GPU NodusFormer + RES + CUDA Graphs)
//   6. Explicit std::invalid_argument rejection tests for unsupported Phase 1 modes
//   7. Opt-in throughput scaling benchmark (FERMINET_MGPU_BENCH=1) across 1/2/4 GPUs
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_set>
#include <vector>

#include "ferminet/cuda/buffer.hpp"
#include "ferminet/cuda/comm.hpp"
#include "ferminet/cuda/runtime.hpp"
#include "ferminet/cuda/trainer.hpp"
#include "ferminet/cuda/wavefunction.hpp"
#include "ferminet/train/trainer.hpp"

using namespace ferminet;

namespace {

int g_fail = 0;

#define CHECK(cond, ...)                                                       \
  do {                                                                         \
    if (!(cond)) {                                                             \
      std::fprintf(stderr, "  [FAIL] %s:%d: %s | ", __FILE__, __LINE__, #cond); \
      std::fprintf(stderr, __VA_ARGS__);                                       \
      std::fprintf(stderr, "\n");                                              \
      ++g_fail;                                                                \
    }                                                                          \
  } while (0)

template <typename Fn>
bool throws_invalid_arg(Fn&& fn) {
  try {
    fn();
  } catch (const std::invalid_argument&) {
    return true;
  } catch (...) {
    return false;
  }
  return false;
}

double max_abs_diff(const std::vector<double>& a, const std::vector<double>& b) {
  if (a.size() != b.size()) return std::numeric_limits<double>::infinity();
  double m = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    m = std::max(m, std::abs(a[i] - b[i]));
  }
  return m;
}

double max_abs_val(const std::vector<double>& a) {
  double m = 0.0;
  for (double v : a) m = std::max(m, std::abs(v));
  return m;
}

// =============================================================================
// 1. Host / 1-GPU Unit Tests: partition_walkers, derive_rank_seed, parse, pool
// =============================================================================

void test_partition_walkers_and_seeds() {
  std::printf("\n=== 1a. partition_walkers & derive_rank_seed ===\n");

  // Divisible case: B = 12, G = 4 -> {3, 3, 3, 3}, offsets {0, 3, 6, 9}
  {
    const auto p = cuda::partition_walkers(12, 4);
    CHECK(p.num_ranks() == 4 && p.total() == 12, "divisible partition metadata mismatch");
    const std::vector<std::size_t> exp_c = {3, 3, 3, 3};
    const std::vector<std::size_t> exp_o = {0, 3, 6, 9};
    CHECK(p.counts == exp_c && p.offsets == exp_o, "divisible partition {12, 4} mismatch");
  }

  // Non-divisible cases: B = 10, G = 3 -> {4, 3, 3}; B = 7, G = 4 -> {2, 2, 2, 1}
  {
    const auto p = cuda::partition_walkers(10, 3);
    const std::vector<std::size_t> exp_c = {4, 3, 3};
    const std::vector<std::size_t> exp_o = {0, 4, 7};
    CHECK(p.counts == exp_c && p.offsets == exp_o && p.total() == 10,
          "non-divisible partition {10, 3} mismatch");
  }
  {
    const auto p = cuda::partition_walkers(7, 4);
    const std::vector<std::size_t> exp_c = {2, 2, 2, 1};
    const std::vector<std::size_t> exp_o = {0, 2, 4, 6};
    CHECK(p.counts == exp_c && p.offsets == exp_o && p.total() == 7,
          "non-divisible partition {7, 4} mismatch");
  }

  // Edge cases: B < G, B == 0, G == 1, invalid G == 0
  {
    const auto p = cuda::partition_walkers(2, 4);
    const std::vector<std::size_t> exp_c = {1, 1, 0, 0};
    const std::vector<std::size_t> exp_o = {0, 1, 2, 2};
    CHECK(p.counts == exp_c && p.offsets == exp_o && p.total() == 2,
          "edge partition {2, 4} mismatch");
  }
  {
    const auto p = cuda::partition_walkers(0, 3);
    const std::vector<std::size_t> exp_c = {0, 0, 0};
    const std::vector<std::size_t> exp_o = {0, 0, 0};
    CHECK(p.counts == exp_c && p.offsets == exp_o && p.total() == 0,
          "zero-walker partition {0, 3} mismatch");
  }
  CHECK(throws_invalid_arg([] { (void)cuda::partition_walkers(8, 0); }),
        "partition_walkers(8, 0) must throw std::invalid_argument");

  // derive_rank_seed: rank 0 preserves seed, ranks 0..7 all distinct & deterministic
  constexpr std::uint64_t kSeed = 123456789ULL;
  CHECK(cuda::derive_rank_seed(kSeed, 0) == kSeed, "derive_rank_seed(seed, 0) must equal seed");
  std::unordered_set<std::uint64_t> seen;
  for (int r = 0; r < 8; ++r) {
    const std::uint64_t s1 = cuda::derive_rank_seed(kSeed, r);
    const std::uint64_t s2 = cuda::derive_rank_seed(kSeed, r);
    CHECK(s1 == s2, "derive_rank_seed must be deterministic for rank %d", r);
    CHECK(seen.insert(s1).second, "derive_rank_seed produced collision at rank %d", r);
  }
}

void test_parse_gpu_device_ids(int n_dev) {
  std::printf("\n=== 1b. parse_gpu_device_ids (visible GPUs = %d) ===\n", n_dev);

  // Syntax / empty / negative errors (independent of n_dev)
  for (const char* bad : {"", "   ", "abc", "-1", "0,", ",0", "0,,1", "0,abc", "1.5"}) {
    CHECK(throws_invalid_arg([&] { (void)cuda::parse_gpu_device_ids(bad); }),
          "parse_gpu_device_ids(\"%s\") must throw std::invalid_argument", bad);
  }
  CHECK(throws_invalid_arg([] { cuda::validate_gpu_device_ids({}); }),
        "validate_gpu_device_ids({}) must throw std::invalid_argument");

  if (n_dev <= 0) {
    CHECK(throws_invalid_arg([] { (void)cuda::parse_gpu_device_ids("all"); }),
          "parse_gpu_device_ids(\"all\") with 0 GPUs must throw std::invalid_argument");
    CHECK(throws_invalid_arg([] { (void)cuda::parse_gpu_device_ids("0"); }),
          "parse_gpu_device_ids(\"0\") with 0 GPUs must throw std::invalid_argument");
    return;
  }

  // Valid specs with n_dev >= 1
  {
    const auto ids0 = cuda::parse_gpu_device_ids("0");
    CHECK(ids0 == std::vector<int>({0}), "parse_gpu_device_ids(\"0\") failed");
    const auto ids0_ws = cuda::parse_gpu_device_ids(" 0 ");
    CHECK(ids0_ws == std::vector<int>({0}), "parse_gpu_device_ids(\" 0 \") failed");
    const auto ids_all = cuda::parse_gpu_device_ids("all");
    const auto ids_ALL = cuda::parse_gpu_device_ids("ALL");
    std::vector<int> expected(static_cast<std::size_t>(n_dev));
    std::iota(expected.begin(), expected.end(), 0);
    CHECK(ids_all == expected && ids_ALL == expected,
          "parse_gpu_device_ids(\"all\"/\"ALL\") mismatch (got %zu vs %d)",
          ids_all.size(), n_dev);
  }
  CHECK(throws_invalid_arg([] { (void)cuda::parse_gpu_device_ids("0,0"); }),
        "duplicate ordinal \"0,0\" must throw std::invalid_argument");
  CHECK(throws_invalid_arg([&] { (void)cuda::parse_gpu_device_ids(std::to_string(n_dev)); }),
        "out-of-range ordinal %d must throw std::invalid_argument", n_dev);

  if (n_dev >= 2) {
    const auto ids01 = cuda::parse_gpu_device_ids("0,1");
    const auto ids10 = cuda::parse_gpu_device_ids(" 1 , 0 ");
    CHECK(ids01 == std::vector<int>({0, 1}), "parse_gpu_device_ids(\"0,1\") failed");
    CHECK(ids10 == std::vector<int>({1, 0}), "parse_gpu_device_ids(\" 1 , 0 \") failed");
  }
}

void test_worker_pool_single_gpu() {
  std::printf("\n=== 1c. DeviceWorkerPool (1-GPU inline fast path) ===\n");
  cuda::DeviceWorkerPool pool({0});
  CHECK(pool.rank_count() == 1 && pool.size() == 1 && pool.device_ids() == std::vector<int>({0}),
        "1-GPU DeviceWorkerPool metadata mismatch");

  const std::thread::id caller_tid = std::this_thread::get_id();
  int seen_rank = -1;
  bool inline_exec = false;
  pool.parallel_for([&](int rank) {
    seen_rank = rank;
    inline_exec = (std::this_thread::get_id() == caller_tid);
  });
  CHECK(seen_rank == 0 && inline_exec, "1-GPU DeviceWorkerPool must execute inline on caller thread");

  bool caught = false;
  try {
    pool.parallel_for([](int) { throw std::runtime_error("inline test exception"); });
  } catch (const std::runtime_error&) {
    caught = true;
  }
  CHECK(caught, "1-GPU DeviceWorkerPool must propagate exception cleanly");
  CHECK(throws_invalid_arg([] { cuda::DeviceWorkerPool bad({0, 0}); }),
        "DeviceWorkerPool must reject duplicate device IDs");
}

void test_worker_pool_multi_gpu() {
  std::printf("\n=== 1d. DeviceWorkerPool (2-GPU concurrent threads & exception safety) ===\n");
  cuda::DeviceWorkerPool pool({0, 1});
  CHECK(pool.rank_count() == 2 && pool.device_ids() == std::vector<int>({0, 1}),
        "2-GPU DeviceWorkerPool metadata mismatch");

  std::vector<int> bound_devs(2, -1);
  std::vector<std::thread::id> tids(2);
  pool.parallel_for([&](int rank) {
    int dev = -1;
    FERMINET_CUDA_CHECK(cudaGetDevice(&dev));
    bound_devs[static_cast<std::size_t>(rank)] = dev;
    tids[static_cast<std::size_t>(rank)] = std::this_thread::get_id();
  });
  CHECK(bound_devs[0] == 0 && bound_devs[1] == 1,
        "Worker threads bound wrong CUDA devices (%d, %d)", bound_devs[0], bound_devs[1]);
  CHECK(tids[0] != tids[1], "2-GPU DeviceWorkerPool must run on distinct worker threads");

  // Exception in rank 1 must still wait for rank 0 and leave pool usable afterwards
  std::atomic<int> rank0_done{0};
  bool caught = false;
  try {
    pool.parallel_for([&](int rank) {
      if (rank == 1) {
        throw std::runtime_error("rank 1 synthetic failure");
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(5));
      rank0_done.store(1, std::memory_order_release);
    });
  } catch (const std::runtime_error&) {
    caught = true;
  }
  CHECK(caught && rank0_done.load(std::memory_order_acquire) == 1,
        "2-GPU DeviceWorkerPool failed exception wait/propagation");

  // Pool remains healthy after an exception
  std::atomic<int> sum{0};
  pool.parallel_for([&](int rank) { sum.fetch_add(rank + 1, std::memory_order_relaxed); });
  CHECK(sum.load() == 3, "2-GPU DeviceWorkerPool unusable after exception (sum=%d)", sum.load());
}

// =============================================================================
// 2. CudaP2PComm Collectives (float & double, P2P & pinned-host fallback)
// =============================================================================

template <typename T>
void run_comm_collectives_for_type(bool enable_p2p, const char* type_name) {
  const double tol = std::is_same_v<T, double> ? 1e-12 : 1e-5;

  cuda::CudaContext ctx0(0, 16ULL << 20);
  cuda::CudaContext ctx1(1, 16ULL << 20);
  std::vector<cuda::CudaContext*> ctxs = {&ctx0, &ctx1};
  cuda::CudaP2PComm comm({0, 1}, enable_p2p);

  CHECK(comm.rank_count() == 2 && comm.device_ids() == std::vector<int>({0, 1}),
        "CudaP2PComm metadata mismatch [%s, p2p=%d]", type_name, static_cast<int>(enable_p2p));
  if (!enable_p2p) {
    CHECK(!comm.can_p2p(0, 1) && !comm.can_p2p(1, 0),
          "CudaP2PComm(enable_p2p=false) must disable P2P");
  }

  std::mt19937_64 rng(20261224ULL + (enable_p2p ? 1ULL : 100ULL) + (std::is_same_v<T, double> ? 7ULL : 0ULL));
  std::uniform_real_distribution<double> ud(-2.0, 2.0);

  // 2a. allreduce_sum_to_leader (unweighted, aliased, and weighted)
  {
    constexpr std::size_t N = 257;
    std::vector<T> h0(N), h1(N), out(N);
    for (std::size_t i = 0; i < N; ++i) {
      h0[i] = static_cast<T>(ud(rng));
      h1[i] = static_cast<T>(ud(rng));
    }
    ctx0.bind_device();
    cuda::DeviceBuffer<T> d0(N), d_dst(N);
    d0.upload(h0.data(), N, ctx0.stream());
    ctx1.bind_device();
    cuda::DeviceBuffer<T> d1(N);
    d1.upload(h1.data(), N, ctx1.stream());

    // Unweighted separate dst
    comm.template allreduce_sum_to_leader<T>(ctxs, {d0.data(), d1.data()}, d_dst.data(), N);
    ctx0.bind_device();
    d_dst.download(out.data(), N, ctx0.stream());
    ctx0.synchronize();
    double err = 0.0;
    for (std::size_t i = 0; i < N; ++i) {
      err = std::max(err, std::abs(static_cast<double>(out[i]) -
                                   (static_cast<double>(h0[i]) + static_cast<double>(h1[i]))));
    }
    CHECK(err < tol, "allreduce_sum_to_leader unweighted [%s, p2p=%d] err=%.3e",
          type_name, static_cast<int>(enable_p2p), err);

    // Weighted + aliased (dst == srcs[0])
    const std::vector<double> w = {17.0 / 33.0, 16.0 / 33.0};
    comm.template allreduce_sum_to_leader<T>(ctxs, {d0.data(), d1.data()}, d0.data(), N, w);
    ctx0.bind_device();
    d0.download(out.data(), N, ctx0.stream());
    ctx0.synchronize();
    err = 0.0;
    for (std::size_t i = 0; i < N; ++i) {
      const double ref = w[0] * static_cast<double>(h0[i]) + w[1] * static_cast<double>(h1[i]);
      err = std::max(err, std::abs(static_cast<double>(out[i]) - ref));
    }
    CHECK(err < tol, "allreduce_sum_to_leader weighted+aliased [%s, p2p=%d] err=%.3e",
          type_name, static_cast<int>(enable_p2p), err);
  }

  // 2b. broadcast_from_leader (separate dst0 & aliased dst0 == src_leader)
  {
    constexpr std::size_t N = 311;
    std::vector<T> h_src(N), h_dst0(N), h_dst1(N);
    for (std::size_t i = 0; i < N; ++i) h_src[i] = static_cast<T>(ud(rng));
    ctx0.bind_device();
    cuda::DeviceBuffer<T> d_src(N), d_dst0(N);
    d_src.upload(h_src.data(), N, ctx0.stream());
    ctx1.bind_device();
    cuda::DeviceBuffer<T> d_dst1(N);

    comm.template broadcast_from_leader<T>(ctxs, d_src.data(), {d_dst0.data(), d_dst1.data()}, N);
    ctx0.bind_device();
    d_dst0.download(h_dst0.data(), N, ctx0.stream());
    ctx0.synchronize();
    ctx1.bind_device();
    d_dst1.download(h_dst1.data(), N, ctx1.stream());
    ctx1.synchronize();
    double err0 = 0.0, err1 = 0.0;
    for (std::size_t i = 0; i < N; ++i) {
      err0 = std::max(err0, std::abs(static_cast<double>(h_dst0[i]) - static_cast<double>(h_src[i])));
      err1 = std::max(err1, std::abs(static_cast<double>(h_dst1[i]) - static_cast<double>(h_src[i])));
    }
    CHECK(err0 == 0.0 && err1 == 0.0, "broadcast_from_leader [%s, p2p=%d] err=(%.3e, %.3e)",
          type_name, static_cast<int>(enable_p2p), err0, err1);

    // Aliased rank 0 (dsts[0] == src_leader)
    for (std::size_t i = 0; i < N; ++i) h_src[i] = static_cast<T>(ud(rng));
    ctx0.bind_device();
    d_src.upload(h_src.data(), N, ctx0.stream());
    comm.template broadcast_from_leader<T>(ctxs, d_src.data(), {d_src.data(), d_dst1.data()}, N);
    ctx1.bind_device();
    d_dst1.download(h_dst1.data(), N, ctx1.stream());
    ctx1.synchronize();
    err1 = 0.0;
    for (std::size_t i = 0; i < N; ++i) {
      err1 = std::max(err1, std::abs(static_cast<double>(h_dst1[i]) - static_cast<double>(h_src[i])));
    }
    CHECK(err1 == 0.0, "broadcast_from_leader aliased [%s, p2p=%d] err=%.3e",
          type_name, static_cast<int>(enable_p2p), err1);
  }

  // 2c. gather_rows_to_leader & scatter_rows_from_leader (non-divisible {17, 16} x 13)
  {
    const std::vector<std::size_t> row_counts = {17, 16};
    constexpr std::size_t cols = 13;
    const std::size_t total_rows = row_counts[0] + row_counts[1];
    std::vector<T> h_full(total_rows * cols), h_g0(row_counts[0] * cols),
        h_g1(row_counts[1] * cols), h_gathered(total_rows * cols);
    for (std::size_t i = 0; i < h_full.size(); ++i) h_full[i] = static_cast<T>(ud(rng));

    ctx0.bind_device();
    cuda::DeviceBuffer<T> d_full(total_rows * cols), d_s0(row_counts[0] * cols),
        d_out(total_rows * cols);
    d_full.upload(h_full.data(), h_full.size(), ctx0.stream());
    ctx1.bind_device();
    cuda::DeviceBuffer<T> d_s1(row_counts[1] * cols);

    comm.template scatter_rows_from_leader<T>(ctxs, d_full.data(), row_counts, cols,
                                              {d_s0.data(), d_s1.data()});
    ctx0.bind_device();
    d_s0.download(h_g0.data(), h_g0.size(), ctx0.stream());
    ctx0.synchronize();
    ctx1.bind_device();
    d_s1.download(h_g1.data(), h_g1.size(), ctx1.stream());
    ctx1.synchronize();
    CHECK(h_g0 == std::vector<T>(h_full.begin(), h_full.begin() + static_cast<std::ptrdiff_t>(h_g0.size())),
          "scatter_rows rank 0 mismatch [%s, p2p=%d]", type_name, static_cast<int>(enable_p2p));
    CHECK(h_g1 == std::vector<T>(h_full.begin() + static_cast<std::ptrdiff_t>(h_g0.size()), h_full.end()),
          "scatter_rows rank 1 mismatch [%s, p2p=%d]", type_name, static_cast<int>(enable_p2p));

    comm.template gather_rows_to_leader<T>(ctxs, {d_s0.data(), d_s1.data()}, row_counts, cols,
                                           d_out.data());
    ctx0.bind_device();
    d_out.download(h_gathered.data(), h_gathered.size(), ctx0.stream());
    ctx0.synchronize();
    CHECK(h_gathered == h_full, "gather_rows round-trip mismatch [%s, p2p=%d]",
          type_name, static_cast<int>(enable_p2p));

    // Aliased gather (dst_leader == srcs[0] prefix inside d_out)
    comm.template gather_rows_to_leader<T>(ctxs, {d_out.data(), d_s1.data()}, row_counts, cols,
                                           d_out.data());
    ctx0.bind_device();
    d_out.download(h_gathered.data(), h_gathered.size(), ctx0.stream());
    ctx0.synchronize();
    CHECK(h_gathered == h_full, "gather_rows aliased mismatch [%s, p2p=%d]",
          type_name, static_cast<int>(enable_p2p));
  }

  // 2d. allreduce_kfac_stats_to_leader (DenseKronecker + QmcBlockedDense + Diagonal)
  {
    std::vector<ParamBlockMeta> blocks;
    {
      ParamBlockMeta b{};
      b.name = "dense_bias";
      b.kfac_type = ParamBlockType::DenseKronecker;
      b.offset = 0;
      b.in_dim = 5;
      b.out_dim = 4;
      b.has_bias = true;
      b.bias_offset = 20;
      b.size = 24;
      b.shape = {5, 4};
      blocks.push_back(b);
    }
    {
      ParamBlockMeta b{};
      b.name = "qmc_blocked";
      b.kfac_type = ParamBlockType::QmcBlockedDense;
      b.offset = 24;
      b.in_dim = 3;
      b.out_dim = 6;
      b.repeat_count = 2;
      b.size = 36;
      b.shape = {3, 6, 2};
      blocks.push_back(b);
    }
    {
      ParamBlockMeta b{};
      b.name = "diag_block";
      b.kfac_type = ParamBlockType::Diagonal;
      b.offset = 60;
      b.in_dim = 11;
      b.out_dim = 1;
      b.size = 11;
      b.shape = {11};
      blocks.push_back(b);
    }

    ctx0.bind_device();
    cuda::DeviceKfacStats<T> st0(blocks), dst(blocks);
    ctx1.bind_device();
    cuda::DeviceKfacStats<T> st1(blocks);

    // Populate synthetic host arrays for every sub-buffer in st0 & st1
    struct SavedBuf {
      std::vector<T> h0;
      std::vector<T> h1;
    };
    std::vector<SavedBuf> saved;
    auto fill_pair = [&](cuda::DeviceBuffer<T>& b0, cuda::DeviceBuffer<T>& b1) {
      SavedBuf sb;
      sb.h0.resize(b0.size());
      sb.h1.resize(b1.size());
      for (std::size_t i = 0; i < b0.size(); ++i) {
        sb.h0[i] = static_cast<T>(ud(rng));
        sb.h1[i] = static_cast<T>(ud(rng));
      }
      ctx0.bind_device();
      b0.upload(sb.h0.data(), sb.h0.size(), ctx0.stream());
      ctx1.bind_device();
      b1.upload(sb.h1.data(), sb.h1.size(), ctx1.stream());
      saved.push_back(std::move(sb));
    };

    for (std::size_t bi = 0; bi < blocks.size(); ++bi) {
      for (std::size_t j = 0; j < st0[bi].kron.size(); ++j) {
        fill_pair(st0[bi].kron[j].d_A, st1[bi].kron[j].d_A);
        fill_pair(st0[bi].kron[j].d_G, st1[bi].kron[j].d_G);
      }
      if (st0[bi].has_diagonal()) {
        fill_pair(st0[bi].d_diag, st1[bi].d_diag);
        if (!st0[bi].d_diag_sum.empty()) {
          fill_pair(st0[bi].d_diag_sum, st1[bi].d_diag_sum);
        }
      }
    }

    const std::vector<double> w = {17.0 / 33.0, 16.0 / 33.0};
    comm.template allreduce_kfac_stats_to_leader<T>(ctxs, {&st0, &st1}, dst, w);

    ctx0.bind_device();
    std::size_t s_idx = 0;
    double max_err = 0.0;
    auto check_buf = [&](const cuda::DeviceBuffer<T>& bd) {
      std::vector<T> got(bd.size());
      bd.download(got.data(), got.size(), ctx0.stream());
      ctx0.synchronize();
      const auto& sb = saved[s_idx++];
      for (std::size_t i = 0; i < got.size(); ++i) {
        const double ref = w[0] * static_cast<double>(sb.h0[i]) + w[1] * static_cast<double>(sb.h1[i]);
        max_err = std::max(max_err, std::abs(static_cast<double>(got[i]) - ref));
      }
    };
    for (std::size_t bi = 0; bi < blocks.size(); ++bi) {
      for (std::size_t j = 0; j < dst[bi].kron.size(); ++j) {
        check_buf(dst[bi].kron[j].d_A);
        check_buf(dst[bi].kron[j].d_G);
      }
      if (dst[bi].has_diagonal()) {
        check_buf(dst[bi].d_diag);
        if (!dst[bi].d_diag_sum.empty()) {
          check_buf(dst[bi].d_diag_sum);
        }
      }
    }
    CHECK(max_err < tol, "allreduce_kfac_stats_to_leader weighted [%s, p2p=%d] max_err=%.3e",
          type_name, static_cast<int>(enable_p2p), max_err);
  }
}

void test_p2p_comm_collectives() {
  std::printf("\n=== 2. CudaP2PComm Collectives (float & double, P2P & pinned-host fallback) ===\n");
  for (bool enable_p2p : {true, false}) {
    run_comm_collectives_for_type<float>(enable_p2p, "float");
    run_comm_collectives_for_type<double>(enable_p2p, "double");
  }
  std::printf("  CudaP2PComm collectives checked (float/double x P2P/fallback)\n");
}

// =============================================================================
// Helper config builders for trainer tests
// =============================================================================

opt::FermiNetConfig make_compact_nodusformer_cfg(const std::string& preset,
                                                 std::size_t batch_size,
                                                 const std::string& optimizer) {
  opt::FermiNetConfig cfg = train::make_preset(preset);
  opt::presets::apply_nodusformer_preset(cfg);
  cfg.batch_size = batch_size;
  cfg.network.determinants = 2;
  cfg.network.nodusformer.num_layers = 2;
  cfg.network.nodusformer.embed_dim = 16;
  cfg.network.nodusformer.num_heads = 2;
  cfg.network.nodusformer.heads_dim = 8;
  cfg.network.nodusformer.qk_dim = 4;
  cfg.network.nodusformer.mlp_hidden_dims = {16};
  cfg.network.nodusformer.dense_steps = {1};
  cfg.network.nodusformer.lowrank_rank = 4;
  cfg.network.nodusformer.pair_jastrow_ctx_dim = 4;
  cfg.network.nodusformer.pair_jastrow_hidden_dim = 8;
  cfg.pretrain.method = "none";
  cfg.mcmc.kernel = "rwmh";
  cfg.mcmc.steps = 0;
  cfg.mcmc.burn_in = 0;
  cfg.mcmc.move_width = 0.25;
  cfg.optim.optimizer = optimizer;
  cfg.optim.iterations = 20;
  cfg.optim.lr = {0.01, 1.0, 1000.0};
  cfg.optim.clip_local_energy = 5.0;
  cfg.optim.clip_median = true;
  cfg.log.save_path.clear();
  cfg.log.restore_path.clear();

  if (optimizer == "kfac") {
    cfg.optim.kfac.damping = 1e-2;
    cfg.optim.kfac.norm_constraint = 1e-2;
    cfg.optim.kfac.cov_update_every = 1;
    cfg.optim.kfac.invert_every = 1;
  } else if (optimizer == "spring") {
    cfg.optim.spring.damping.damping = 1e-2;
    cfg.optim.spring.norm_constraint = 1e-2;
  } else if (optimizer == "kspring") {
    cfg.optim.kspring.subsample_size = std::max<std::size_t>(4, batch_size / 2);
    cfg.optim.kspring.damping.damping = 1e-2;
    cfg.optim.kspring.norm_constraint = 1e-2;
  } else if (optimizer == "ekspring") {
    cfg.optim.ekspring.subsample_size = std::max<std::size_t>(4, batch_size / 2);
    cfg.optim.ekspring.damping.damping = 1e-2;
    cfg.optim.ekspring.use_ekfac = true;
    cfg.optim.ekspring.use_oos_trust_region = true;
    cfg.optim.ekspring.oos_subsample_size = std::max<std::size_t>(4, batch_size / 4);
    cfg.optim.ekspring.use_geodesic = true;
    cfg.optim.ekspring.geodesic_warmup_steps = 0;
  } else if (optimizer == "res") {
    cfg.optim.res.subsample_size = std::max<std::size_t>(4, batch_size / 2);
    cfg.optim.res.damping.damping = 1e-2;
    cfg.optim.res.ring_slots = 2;
    cfg.optim.res.rnc_order = 2;
    cfg.optim.res.ck_ekfac = true;
    cfg.optim.res.use_oos_trust_region = true;
    cfg.optim.res.oos_subsample_size = std::max<std::size_t>(4, batch_size / 4);
    cfg.optim.res.geodesic_oos_guard = true;
    cfg.optim.res.geodesic_warmup_steps = 0;
  } else if (optimizer == "lifecycle_ekspring") {
    cfg.optim.ekspring.subsample_size = std::max<std::size_t>(4, batch_size / 2);
    cfg.optim.ekspring.damping.damping = 1e-2;
    cfg.optim.ekspring.use_oos_trust_region = true;
    cfg.optim.ekspring.oos_subsample_size = std::max<std::size_t>(4, batch_size / 4);
    cfg.optim.lifecycle.enabled = true;
    cfg.optim.lifecycle.probe_steps = 2;
    cfg.optim.lifecycle.homotopy_min_electrons = 99;  // skip homotopy in 1-step parity check
  }

  cfg.sync_subconfigs();
  if (optimizer == "kfac") cfg.optim.kfac.lr = cfg.optim.lr;
  if (optimizer == "spring") cfg.optim.spring.lr = cfg.optim.lr;
  return cfg;
}

cuda::GpuTrainerOptions make_trainer_opts(cuda::CudaPrecision prec,
                                          std::vector<int> device_ids,
                                          std::uint64_t seed = 42) {
  cuda::GpuTrainerOptions o;
  o.seed = seed;
  o.device_id = device_ids.empty() ? 0 : device_ids.front();
  o.device_ids = std::move(device_ids);
  o.precision = prec;
  o.verbose = false;
  o.print_every = 100;
  o.write_outputs = false;
  o.arena_bytes = 64ULL * 1024ULL * 1024ULL;
  return o;
}

// =============================================================================
// 3. Exact 1-GPU vs 2-GPU Mathematical Parity (FP64 < 1e-10, FP32 < 1e-4)
// =============================================================================

void check_single_parity_case(const std::string& optimizer,
                              std::size_t batch_size,
                              cuda::CudaPrecision prec,
                              double tol,
                              double dp_tol = -1.0,
                              bool res_ck_ekfac = true,
                              const char* label_override = nullptr) {
  if (dp_tol <= 0.0) dp_tol = tol;
  const char* label = (label_override != nullptr) ? label_override : optimizer.c_str();
  auto cfg = make_compact_nodusformer_cfg("be", batch_size, optimizer);
  if (optimizer == "res") {
    cfg.optim.res.ck_ekfac = res_ck_ekfac;
    cfg.optim.res.centered_marginal_kfac = res_ck_ekfac;
    cfg.sync_subconfigs();
  }

  cuda::CudaTrainerRunner tr1(cfg, make_trainer_opts(prec, {0}, 101));
  cuda::CudaTrainerRunner tr2(cfg, make_trainer_opts(prec, {0, 1}, 101));
  tr1.initialize();
  tr2.initialize();

  CHECK(tr1.num_devices() == 1 && tr1.device_ids() == std::vector<int>({0}),
        "1-GPU runner device metadata mismatch");
  CHECK(tr2.num_devices() == 2 && tr2.device_ids() == std::vector<int>({0, 1}),
        "2-GPU runner device metadata mismatch");

  // Upload identical initial walkers and params to both trainers
  const auto p0 = tr1.download_params();
  const auto w0 = tr1.download_walkers();
  tr2.upload_params(p0.data(), p0.size());
  tr2.upload_walkers(w0.data(), w0.size());

  // 1) evaluate_energy parity (mean & variance, relative-or-absolute scaled)
  const auto [e1, v1] = tr1.evaluate_energy();
  const auto [e2, v2] = tr2.evaluate_energy();
  const double eval_e_err = std::abs(e1 - e2);
  const double eval_v_err = std::abs(v1 - v2);
  const double eval_e_tol = tol * std::max(1.0, std::abs(e1));
  const double eval_v_tol = tol * std::max(1.0, std::abs(v1));
  CHECK(std::isfinite(e1) && std::isfinite(e2) && eval_e_err < eval_e_tol &&
            eval_v_err < eval_v_tol,
        "evaluate_energy parity [%s, B=%zu, %s]: |dE|=%.3e (tol=%.1e) |dVar|=%.3e (tol=%.1e)",
        label, batch_size, cuda::cuda_precision_name(prec), eval_e_err, eval_e_tol, eval_v_err,
        eval_v_tol);

  // 2) Single optimization step parity (mcmc.steps == 0 -> identical walkers!)
  const auto st1 = tr1.step();
  const auto st2 = tr2.step();
  CHECK(st1.finite && st2.finite,
        "step non-finite [%s, B=%zu, %s]", label, batch_size,
        cuda::cuda_precision_name(prec));

  const double step_e_err = std::abs(st1.energy - st2.energy);
  const double step_v_err = std::abs(st1.variance - st2.variance);
  const double step_e_tol = tol * std::max(1.0, std::abs(st1.energy));
  const double step_v_tol = tol * std::max(1.0, std::abs(st1.variance));

  const auto p1 = tr1.download_params();
  const auto p2 = tr2.download_params();
  std::vector<double> dp1(p0.size()), dp2(p0.size());
  for (std::size_t i = 0; i < p0.size(); ++i) {
    dp1[i] = p1[i] - p0[i];
    dp2[i] = p2[i] - p0[i];
  }
  const double dp_norm = max_abs_val(dp1);
  const double dp_err = max_abs_diff(dp1, dp2);

  std::printf("  [%-18s B=%2zu %-4s] eval_dE=%.2e step_dE=%.2e step_dV=%.2e |dp|=%.2e dp_err=%.2e\n",
              label, batch_size, cuda::cuda_precision_name(prec),
              eval_e_err, step_e_err, step_v_err, dp_norm, dp_err);

  CHECK(dp_norm > 1e-12, "parameters did not move [%s, B=%zu, %s] (|dp|=%.3e)",
        label, batch_size, cuda::cuda_precision_name(prec), dp_norm);
  CHECK(step_e_err < step_e_tol && step_v_err < step_v_tol && dp_err < dp_tol,
        "1-GPU vs 2-GPU step parity failed [%s, B=%zu, %s]: dE=%.3e (tol=%.1e) dV=%.3e (tol=%.1e) dp_err=%.3e (tol=%.1e)",
        label, batch_size, cuda::cuda_precision_name(prec),
        step_e_err, step_e_tol, step_v_err, step_v_tol, dp_err, dp_tol);
}

void test_trainer_1gpu_vs_2gpu_parity() {
  std::printf("\n=== 3. Exact 1-GPU vs 2-GPU Mathematical Parity (FP64 < 1e-10, FP32 < 1e-4) ===\n");
  const std::vector<std::string> opts = {
      "adam", "kfac", "spring", "kspring", "ekspring", "lifecycle_ekspring"};

  // Divisible B = 16 across all optimizers in FP64 and FP32
  for (const auto& opt : opts) {
    check_single_parity_case(opt, 16, cuda::CudaPrecision::kFp64, 1e-10);
    check_single_parity_case(opt, 16, cuda::CudaPrecision::kFp32, 1e-4);
  }

  // RES: strict < 1e-10 FP64 without rank-deficient CK-EKFAC nullspace, plus explicit CK-EKFAC check
  // (when r < embed_dim with zero-init residuals, 1-ULP syevd nullspace rotations give ~1e-9 in FP64)
  check_single_parity_case("res", 16, cuda::CudaPrecision::kFp64, 1e-10, 1e-10, false, "res(ck=0)");
  check_single_parity_case("res", 16, cuda::CudaPrecision::kFp32, 1e-4, 1e-4, false, "res(ck=0)");
  check_single_parity_case("res", 16, cuda::CudaPrecision::kFp64, 1e-10, 1e-8, true, "res(ck=1)");
  check_single_parity_case("res", 16, cuda::CudaPrecision::kFp32, 1e-4, 1e-4, true, "res(ck=1)");

  // Non-divisible B = 17 (9 + 8 walkers) across representative optimizers in FP64
  for (const char* opt : {"adam", "kfac", "ekspring"}) {
    check_single_parity_case(opt, 17, cuda::CudaPrecision::kFp64, 1e-10);
  }
  check_single_parity_case("res", 17, cuda::CudaPrecision::kFp64, 1e-10, 1e-10, false, "res(ck=0)");
  check_single_parity_case("res", 17, cuda::CudaPrecision::kFp64, 1e-10, 1e-8, true, "res(ck=1)");
}

// =============================================================================
// 4. 1 <-> 2 GPU Checkpoint Save/Restore Interoperability
// =============================================================================

void test_checkpoint_1_to_2_gpu_interop() {
  std::printf("\n=== 4. 1 <-> 2 GPU Checkpoint Save/Restore Interoperability (B=19) ===\n");
  const char* tmp_env = std::getenv("TMPDIR");
  const std::filesystem::path base_tmp =
      (tmp_env != nullptr && tmp_env[0] != '\0') ? std::filesystem::path(tmp_env)
                                                 : std::filesystem::temp_directory_path();
  const std::filesystem::path ckpt_dir = base_tmp / "ferminet_cuda_mgpu_ckpt_test";
  std::error_code ec;
  std::filesystem::remove_all(ckpt_dir, ec);
  std::filesystem::create_directories(ckpt_dir);

  auto cfg = make_compact_nodusformer_cfg("be", 19, "res");
  cfg.mcmc.steps = 2;
  cfg.mcmc.restore_burn_in = 0;
  cfg.optim.restore_warmup_steps = 0;
  cfg.sync_subconfigs();

  // Train 3 steps on 2 GPUs and save checkpoint
  cuda::CudaTrainerRunner tr2(cfg, make_trainer_opts(cuda::CudaPrecision::kFp64, {0, 1}, 202));
  tr2.initialize();
  const auto h2 = tr2.run(3);
  CHECK(h2.size() == 3 && h2.back().finite, "2-GPU pre-checkpoint steps failed");
  const auto [e2, v2] = tr2.evaluate_energy();
  const auto p2 = tr2.download_params();
  const auto w2 = tr2.download_walkers();
  const std::string ckpt_from_2 = tr2.save_checkpoint((ckpt_dir / "from_2gpu").string());
  CHECK(!ckpt_from_2.empty(), "2-GPU save_checkpoint returned empty path");

  // Restore into 1-GPU trainer and check exact continuity
  cuda::CudaTrainerRunner tr1(cfg, make_trainer_opts(cuda::CudaPrecision::kFp64, {0}, 999));
  tr1.initialize();
  CHECK(tr1.restore_checkpoint(ckpt_from_2), "1-GPU failed to restore 2-GPU checkpoint");
  CHECK(tr1.current_step() == tr2.current_step(), "1-GPU restored step mismatch (%lld vs %lld)",
        static_cast<long long>(tr1.current_step()), static_cast<long long>(tr2.current_step()));

  const auto p1_rest = tr1.download_params();
  const auto w1_rest = tr1.download_walkers();
  std::vector<double> w2_vec(w2.data(), w2.data() + w2.size());
  std::vector<double> w1_vec(w1_rest.data(), w1_rest.data() + w1_rest.size());
  const double p_diff_2to1 = max_abs_diff(p2, p1_rest);
  const double w_diff_2to1 = max_abs_diff(w2_vec, w1_vec);
  const auto [e1_rest, v1_rest] = tr1.evaluate_energy();
  CHECK(p_diff_2to1 < 1e-13 && w_diff_2to1 < 1e-13,
        "2->1 GPU restored param/walker mismatch (dp=%.3e, dw=%.3e)", p_diff_2to1, w_diff_2to1);
  CHECK(std::abs(e1_rest - e2) < 1e-11 && std::abs(v1_rest - v2) < 1e-11,
        "2->1 GPU restored energy mismatch (|dE|=%.3e, |dVar|=%.3e)",
        std::abs(e1_rest - e2), std::abs(v1_rest - v2));

  // Advance 2 steps on 1 GPU, save checkpoint, restore into fresh 2-GPU trainer
  const auto h1 = tr1.run(2);
  CHECK(h1.size() == 2 && h1.back().finite, "1-GPU continuation steps failed");
  const auto [e1, v1] = tr1.evaluate_energy();
  const auto p1 = tr1.download_params();
  const auto w1 = tr1.download_walkers();
  const std::string ckpt_from_1 = tr1.save_checkpoint((ckpt_dir / "from_1gpu").string());
  CHECK(!ckpt_from_1.empty(), "1-GPU save_checkpoint returned empty path");

  cuda::CudaTrainerRunner tr2_rest(cfg, make_trainer_opts(cuda::CudaPrecision::kFp64, {0, 1}, 777));
  tr2_rest.initialize();
  CHECK(tr2_rest.restore_checkpoint(ckpt_from_1), "2-GPU failed to restore 1-GPU checkpoint");
  CHECK(tr2_rest.current_step() == tr1.current_step(), "2-GPU restored step mismatch");

  const auto p2_rest = tr2_rest.download_params();
  const auto w2_rest = tr2_rest.download_walkers();
  std::vector<double> w1_after(w1.data(), w1.data() + w1.size());
  std::vector<double> w2_after(w2_rest.data(), w2_rest.data() + w2_rest.size());
  const double p_diff_1to2 = max_abs_diff(p1, p2_rest);
  const double w_diff_1to2 = max_abs_diff(w1_after, w2_after);
  const auto [e2_rest, v2_rest] = tr2_rest.evaluate_energy();
  CHECK(p_diff_1to2 < 1e-13 && w_diff_1to2 < 1e-13,
        "1->2 GPU restored param/walker mismatch (dp=%.3e, dw=%.3e)", p_diff_1to2, w_diff_1to2);
  CHECK(std::abs(e2_rest - e1) < 1e-11 && std::abs(v2_rest - v1) < 1e-11,
        "1->2 GPU restored energy mismatch (|dE|=%.3e, |dVar|=%.3e)",
        std::abs(e2_rest - e1), std::abs(v2_rest - v1));

  const auto h2_cont = tr2_rest.run(2);
  CHECK(h2_cont.size() == 2 && h2_cont.back().finite, "2-GPU post-restore continuation non-finite");
  std::printf("  2->1 dE=%.2e | 1->2 dE=%.2e | post-restore step E=%.6f Ha OK\n",
              std::abs(e1_rest - e2), std::abs(e2_rest - e1), h2_cont.back().energy);

  std::filesystem::remove_all(ckpt_dir, ec);
}

// =============================================================================
// 5. Multi-Step Stability & Parameter-Cache Invalidation (CUDA Graphs Active)
// =============================================================================

void test_multistep_stability_and_cache_invalidation() {
  std::printf("\n=== 5. Multi-Step Stability & Cache Invalidation (2-GPU NodusFormer + RES) ===\n");

  // 5a. Explicit upload_params cache-invalidation check (SE cache + CUDA Graphs)
  {
    auto cfg = make_compact_nodusformer_cfg("be", 24, "res");
    cfg.mcmc.kernel = "single_electron";
    cfg.mcmc.steps = 1;
    cfg.mcmc.single_electron_steps = 1;
    cfg.sync_subconfigs();

    cuda::CudaTrainerRunner tr1(cfg, make_trainer_opts(cuda::CudaPrecision::kFp64, {0}, 303));
    cuda::CudaTrainerRunner tr2(cfg, make_trainer_opts(cuda::CudaPrecision::kFp64, {0, 1}, 303));
    tr1.initialize();
    tr2.initialize();

    const auto w0 = tr1.download_walkers();
    auto p = tr1.download_params();
    tr2.upload_walkers(w0.data(), w0.size());
    tr2.upload_params(p.data(), p.size());

    // Populate CUDA graphs and caches with initial params
    const auto [e_init_1, v_init_1] = tr1.evaluate_energy();
    const auto [e_init_2, v_init_2] = tr2.evaluate_energy();
    CHECK(std::abs(e_init_1 - e_init_2) < 1e-10, "initial 2-GPU eval mismatch %.3e",
          std::abs(e_init_1 - e_init_2));

    // Perturb parameters significantly and upload -> replica caches MUST reflect new params!
    for (std::size_t i = 0; i < p.size(); ++i) {
      p[i] += 0.05 * std::sin(static_cast<double>(i + 1) * 0.37);
    }
    tr1.upload_params(p.data(), p.size());
    tr2.upload_params(p.data(), p.size());
    const auto [e_pert_1, v_pert_1] = tr1.evaluate_energy();
    const auto [e_pert_2, v_pert_2] = tr2.evaluate_energy();
    CHECK(std::abs(e_pert_1 - e_init_1) > 1e-4, "perturbed params did not change energy");
    CHECK(std::abs(e_pert_1 - e_pert_2) < 1e-10 && std::abs(v_pert_1 - v_pert_2) < 1e-10,
          "2-GPU cache invalidation after upload_params failed (|dE|=%.3e, |dVar|=%.3e)",
          std::abs(e_pert_1 - e_pert_2), std::abs(v_pert_1 - v_pert_2));
    std::printf("  Cache invalidation parity after upload_params: |dE|=%.2e |dVar|=%.2e OK\n",
                std::abs(e_pert_1 - e_pert_2), std::abs(v_pert_1 - v_pert_2));
  }

  // 5b. 12-step 2-GPU NodusFormer + RES stability (both RWMH & single_electron MCMC, EMA active)
  for (const char* kernel_cstr : {"rwmh", "single_electron"}) {
    const std::string kernel(kernel_cstr);
    auto cfg = make_compact_nodusformer_cfg("be", 32, "res");
    cfg.mcmc.kernel = kernel;
    cfg.mcmc.steps = (kernel == "single_electron") ? 1 : 4;
    cfg.mcmc.single_electron_steps = 1;
    cfg.mcmc.burn_in = 4;
    cfg.optim.ema_decay = 0.9;
    cfg.optim.lr = {0.02, 1.0, 1000.0};
    cfg.optim.res.subsample_size = 16;
    cfg.optim.res.oos_subsample_size = 8;
    cfg.sync_subconfigs();

    cuda::CudaTrainerRunner tr(cfg, make_trainer_opts(cuda::CudaPrecision::kFp32, {0, 1}, 404));
    tr.initialize();
    const auto p_before = tr.download_params();
    tr.burn_in(4);
    const auto hist = tr.run(12);
    CHECK(hist.size() == 12, "2-GPU stability [%s] did not complete 12 steps", kernel.c_str());
    bool all_fin = true;
    for (const auto& s : hist) {
      if (!s.finite || !std::isfinite(s.energy) || !std::isfinite(s.variance)) {
        all_fin = false;
        break;
      }
    }
    const auto p_after = tr.download_params();
    const double moved = max_abs_diff(p_before, p_after);
    const auto [e_ema, v_ema] = tr.evaluate_ema_energy();
    CHECK(all_fin, "2-GPU 12-step NodusFormer+RES [%s] hit non-finite step", kernel.c_str());
    CHECK(moved > 1e-6, "2-GPU 12-step NodusFormer+RES [%s] params did not move (%.3e)",
          kernel.c_str(), moved);
    CHECK(std::isfinite(e_ema) && std::isfinite(v_ema),
          "2-GPU evaluate_ema_energy [%s] returned non-finite (%.4f, %.4f)",
          kernel.c_str(), e_ema, v_ema);
    std::printf("  12-step NodusFormer+RES [%-15s fp32]: E_last=%.5f Ha, E_ema=%.5f Ha, |dp|=%.3e OK\n",
                kernel.c_str(), hist.back().energy, e_ema, moved);
  }
}

// =============================================================================
// 6. Explicit Rejection Tests (Unsupported Phase 1 Multi-GPU Modes)
// =============================================================================

void test_unsupported_mode_rejections(int n_dev) {
  std::printf("\n=== 6. Explicit std::invalid_argument Rejections (Phase 1 Multi-GPU) ===\n");
  const auto base_cfg = make_compact_nodusformer_cfg("he", 16, "adam");

  // Duplicate device IDs at construction
  CHECK(throws_invalid_arg([&] {
          cuda::CudaTrainerRunner tr(base_cfg,
                                     make_trainer_opts(cuda::CudaPrecision::kFp64, {0, 0}, 1));
          (void)tr;
        }),
        "Duplicate device_ids={0,0} must throw std::invalid_argument");

  // Out-of-range device ID at construction
  CHECK(throws_invalid_arg([&] {
          cuda::CudaTrainerRunner tr(
              base_cfg, make_trainer_opts(cuda::CudaPrecision::kFp64, {0, n_dev + 5}, 1));
          (void)tr;
        }),
        "Out-of-range device_ids must throw std::invalid_argument");

  auto check_init_rejects = [&](const char* label, opt::FermiNetConfig cfg,
                                cuda::GpuTrainerOptions opts) {
    cfg.sync_subconfigs();
    const bool ok = throws_invalid_arg([&] {
      cuda::CudaTrainerRunner tr(cfg, opts);
      tr.initialize();
    });
    CHECK(ok, "Multi-GPU initialize() must throw std::invalid_argument for %s", label);
  };

  const auto opts_2g = make_trainer_opts(cuda::CudaPrecision::kFp64, {0, 1}, 2);

  // batch_size < num_devices()
  {
    auto c = base_cfg;
    c.batch_size = 1;
    check_init_rejects("batch_size < num_devices()", c, opts_2g);
  }
  // spinor
  {
    auto c = base_cfg;
    c.network.spinor = true;
    check_init_rejects("network.spinor=true", c, opts_2g);
  }
  // multi-state (states > 0)
  {
    auto c = base_cfg;
    c.system.states = 2;
    check_init_rejects("system.states=2", c, opts_2g);
  }
  // SMC enabled
  {
    auto c = base_cfg;
    c.smc.enabled = true;
    check_init_rejects("smc.enabled=true", c, opts_2g);
  }
  // Parallel tempering
  {
    auto c = base_cfg;
    c.optim.round2.pt_rungs = 2;
    c.optim.round2.pt_anneal_frac = 0.5;
    check_init_rejects("round2.pt_rungs=2", c, opts_2g);
  }
  // Second-order controller
  {
    auto c = base_cfg;
    c.optim.second_order.cs_tr = true;
    check_init_rejects("optim.second_order.cs_tr=true", c, opts_2g);
  }
  // Off-policy multi-step landscape
  {
    auto c = base_cfg;
    c.optim.landscape.off_policy_steps = 2;
    check_init_rejects("optim.landscape.off_policy_steps=2", c, opts_2g);
  }
  // SPRING exceeding dense gather cap
  {
    auto c = make_compact_nodusformer_cfg("be", 16, "spring");
    auto o = opts_2g;
    o.spring_max_dense_bytes = 64;  // tiny cap -> guaranteed rejection
    check_init_rejects("spring exceeding spring_max_dense_bytes", c, o);
  }
  std::printf("  All 10 unsupported Phase 1 multi-GPU rejections verified\n");
}

// =============================================================================
// 7. Opt-In Throughput Smoke Benchmark (FERMINET_MGPU_BENCH=1)
// =============================================================================

void run_throughput_benchmark(int n_dev) {
  std::printf("\n=== 7. Throughput Smoke Benchmark (FERMINET_MGPU_BENCH=1, visible GPUs=%d) ===\n",
              n_dev);

  auto make_h2o_cfg = []() {
    opt::FermiNetConfig c;
    c.batch_size = 2048;
    c.system.electrons = {5, 5};
    c.system.molecule = {
        Atom("O", 8, {0.0, 0.0, 0.0}),
        Atom("H", 1, {0.0, 1.4304, 1.1072}),
        Atom("H", 1, {0.0, -1.4304, 1.1072}),
    };
    opt::presets::apply_nodusformer_s1_preset(c);
    c.pretrain.method = "none";
    c.mcmc.kernel = "rwmh";
    c.mcmc.steps = 10;
    c.mcmc.burn_in = 0;
    c.optim.optimizer = "res";
    c.optim.res.subsample_size = 512;
    c.optim.res.oos_subsample_size = 256;
    c.sync_subconfigs();
    return c;
  };

  auto make_c2h4_cfg = []() {
    opt::FermiNetConfig c;
    c.batch_size = 2048;
    c.system.electrons = {8, 8};
    c.system.molecule = {
        Atom("C", 6, {0.0, 0.0, -1.265}),
        Atom("C", 6, {0.0, 0.0, +1.265}),
        Atom("H", 1, {0.0, +1.745, -2.329}),
        Atom("H", 1, {0.0, -1.745, -2.329}),
        Atom("H", 1, {0.0, +1.745, +2.329}),
        Atom("H", 1, {0.0, -1.745, +2.329}),
    };
    opt::presets::apply_nodusformer_s1_preset(c);
    c.pretrain.method = "none";
    c.mcmc.kernel = "rwmh";
    c.mcmc.steps = 10;
    c.mcmc.burn_in = 0;
    c.optim.optimizer = "res";
    c.optim.res.subsample_size = 512;
    c.optim.res.oos_subsample_size = 256;
    c.sync_subconfigs();
    return c;
  };

  std::vector<int> gpu_counts = {1, 2};
  if (n_dev >= 4) gpu_counts.push_back(4);

  auto bench_system = [&](const char* label, const opt::FermiNetConfig& cfg) {
    std::printf("\n--- %s (B=%zu, NodusFormer-S1 + RES, fp32) ---\n", label, cfg.batch_size);
    std::printf("%-8s %12s %12s %12s %12s %10s\n",
                "GPUs", "step_ms", "mcmc_ms", "energy_ms", "opt_ms", "speedup");
    double base_ms = 0.0;
    for (int g : gpu_counts) {
      std::vector<int> ids(static_cast<std::size_t>(g));
      std::iota(ids.begin(), ids.end(), 0);
      auto o = make_trainer_opts(cuda::CudaPrecision::kFp32, ids, 707);
      o.arena_bytes = 256ULL * 1024ULL * 1024ULL;
      cuda::CudaTrainerRunner tr(cfg, o);
      tr.initialize();
      // Warmup 2 steps (populates CUDA graphs, arenas, P2P paths)
      for (int w = 0; w < 2; ++w) {
        const auto sw = tr.step();
        CHECK(sw.finite, "benchmark warmup step non-finite (%s, %d GPUs)", label, g);
      }
      constexpr int kIters = 5;
      double s_ms = 0.0, m_ms = 0.0, e_ms = 0.0, u_ms = 0.0;
      for (int it = 0; it < kIters; ++it) {
        const auto st = tr.step();
        CHECK(st.finite, "benchmark timed step non-finite (%s, %d GPUs)", label, g);
        s_ms += st.step_time_ms;
        m_ms += st.mcmc_time_ms;
        e_ms += st.energy_time_ms;
        u_ms += st.update_time_ms;
      }
      s_ms /= kIters;
      m_ms /= kIters;
      e_ms /= kIters;
      u_ms /= kIters;
      if (g == 1) base_ms = s_ms;
      const double speedup = (s_ms > 0.0 && base_ms > 0.0) ? (base_ms / s_ms) : 0.0;
      std::printf("%-8d %12.2f %12.2f %12.2f %12.2f %9.2fx\n",
                  g, s_ms, m_ms, e_ms, u_ms, speedup);
    }
  };

  bench_system("H2O (10e)", make_h2o_cfg());
  bench_system("C2H4 (16e)", make_c2h4_cfg());
}

}  // namespace

int main() {
  try {
    const int n_dev = cuda::device_count();

    // Always run host-only comm unit tests (even on 0-GPU login nodes)
    test_partition_walkers_and_seeds();
    test_parse_gpu_device_ids(n_dev);

    if (n_dev <= 0) {
      std::printf("\nSKIP: no CUDA GPUs visible (host comm unit tests completed, failures=%d)\n",
                  g_fail);
      return g_fail ? 1 : 0;
    }

    test_worker_pool_single_gpu();

    if (n_dev < 2) {
      std::printf("\nSKIP: only 1 CUDA GPU visible; skipping multi-GPU tests (failures=%d)\n",
                  g_fail);
      return g_fail ? 1 : 0;
    }

    test_worker_pool_multi_gpu();
    test_p2p_comm_collectives();
    test_trainer_1gpu_vs_2gpu_parity();
    test_checkpoint_1_to_2_gpu_interop();
    test_multistep_stability_and_cache_invalidation();
    test_unsupported_mode_rejections(n_dev);

    if (const char* bench_env = std::getenv("FERMINET_MGPU_BENCH");
        bench_env != nullptr && bench_env[0] != '\0' && std::string(bench_env) != "0") {
      run_throughput_benchmark(n_dev);
    }

    if (g_fail == 0) {
      std::printf("\n[PASS] All test_cuda_multi_gpu suites passed (0 failures)!\n");
      return 0;
    }
    std::fprintf(stderr, "\n[FAIL] %d checks failed in test_cuda_multi_gpu!\n", g_fail);
    return 1;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "Unhandled exception in test_cuda_multi_gpu: %s\n", e.what());
    return 1;
  }
}
