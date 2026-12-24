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
#include "ferminet/cuda/net.hpp"
#include "ferminet/cuda/opt.hpp"
#include "ferminet/cuda/runtime.hpp"
#include "ferminet/cuda/symmetry.hpp"
#include "ferminet/cuda/trainer.hpp"
#include "ferminet/cuda/wavefunction.hpp"
#include "ferminet/net/symmetry.hpp"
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

void test_phase2_config_defaults_and_roundtrip() {
  std::printf("\n=== 1a2. Config Defaults & JSON Round-Trip (Items 2 & 4, Host-Only) ===\n");

  // Item 4: ResConfig default subsample_mode is JitteredStratified
  const opt::ResConfig rc_default{};
  CHECK(rc_default.subsample_mode == opt::SubsampleMode::JitteredStratified,
        "ResConfig().subsample_mode must default to SubsampleMode::JitteredStratified");

  opt::FermiNetConfig cfg = train::make_preset("be");
  cfg.optim.optimizer = "res";
  cfg.sync_subconfigs();
  const opt::EkSpringConfig ec_res = cfg.optim.resolved_ekspring_config();
  CHECK(ec_res.subsample_mode == opt::SubsampleMode::JitteredStratified,
        "Resolved RES EkSpringConfig must default to JitteredStratified");

  // Item 2: optim.det_gauge_flush_threshold default = 0.05, CLI override, JSON round-trip, validation
  CHECK(std::abs(cfg.optim.det_gauge_flush_threshold - 0.05) < 1e-15,
        "optim.det_gauge_flush_threshold default must be 0.05 (got %.6g)",
        cfg.optim.det_gauge_flush_threshold);

  cfg.apply_cli_override("optim.det_gauge_flush_threshold=0.125");
  cfg.validate();
  CHECK(std::abs(cfg.optim.det_gauge_flush_threshold - 0.125) < 1e-15,
        "CLI override optim.det_gauge_flush_threshold=0.125 failed");

  const opt::FermiNetConfig rt = opt::FermiNetConfig::from_json(cfg.to_json());
  rt.validate();
  CHECK(std::abs(rt.optim.det_gauge_flush_threshold - 0.125) < 1e-15,
        "JSON round-trip for optim.det_gauge_flush_threshold failed (got %.6g)",
        rt.optim.det_gauge_flush_threshold);

  // Zero threshold is allowed (MinIncl 0.0); negative must fail validation
  {
    opt::FermiNetConfig c0 = cfg;
    c0.apply_cli_override("optim.det_gauge_flush_threshold=0.0");
    c0.validate();
    CHECK(c0.optim.det_gauge_flush_threshold == 0.0,
          "optim.det_gauge_flush_threshold=0.0 must be accepted");
  }
  CHECK(throws_invalid_arg([&] {
          opt::FermiNetConfig bad = cfg;
          bad.apply_cli_override("optim.det_gauge_flush_threshold=-0.01");
          bad.validate();
        }),
        "Negative optim.det_gauge_flush_threshold must throw std::invalid_argument");
  std::printf("  ResConfig::JitteredStratified & det_gauge_flush_threshold=0.05 round-trip OK\n");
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
  // core_hole, spin_energy, observables.s2, point-group dual symmetry remain rejected
  {
    auto c = make_compact_nodusformer_cfg("be", 16, "adam");
    c.optim.core_hole.enabled = true;
    c.optim.core_hole.basis = "sto-3g";
    check_init_rejects("optim.core_hole.enabled=true", c, opts_2g);
  }
  {
    auto c = make_compact_nodusformer_cfg("be", 16, "adam");
    c.optim.spin_energy = 0.5;
    check_init_rejects("optim.spin_energy!=0", c, opts_2g);
  }
  {
    auto c = make_compact_nodusformer_cfg("be", 16, "adam");
    c.observables.s2 = true;
    check_init_rejects("observables.s2=true", c, opts_2g);
  }
  {
    auto c = make_compact_nodusformer_cfg("be", 16, "adam");
    c.optim.symmetry.enabled = true;
    c.optim.symmetry.group = "c2v";
    c.optim.symmetry.irrep = "A1";
    check_init_rejects("point-group optim.symmetry (c2v)", c, opts_2g);
  }
  // Item 5: non-point-group optim.symmetry + observables.symmetry (inversion) MUST NOT throw!
  {
    auto c = make_compact_nodusformer_cfg("be", 16, "res");
    c.optim.symmetry.enabled = true;
    c.optim.symmetry.group = "inversion";
    c.optim.symmetry.target = 1.0;
    c.optim.symmetry.weight = 1.0;
    c.observables.symmetry.enabled = true;
    c.sync_subconfigs();
    bool threw = false;
    try {
      cuda::CudaTrainerRunner tr(c, opts_2g);
      tr.initialize();
    } catch (...) {
      threw = true;
    }
    CHECK(!threw, "Multi-GPU must accept optim.symmetry + observables.symmetry (inversion)");
  }
  std::printf("  All Phase 1 rejections + inversion symmetry acceptance verified\n");
}

// =============================================================================
// 6b. Multi-GPU Performance & Algorithmic Upgrade Verification (Items 1 - 5)
// =============================================================================

struct ScopedEnvVar {
  std::string name;
  bool had_prev = false;
  std::string prev_val;

  ScopedEnvVar(const char* key, const char* value) : name(key) {
    if (const char* cur = std::getenv(key); cur != nullptr) {
      had_prev = true;
      prev_val = cur;
    }
    if (value != nullptr) {
      ::setenv(name.c_str(), value, 1);
    } else {
      ::unsetenv(name.c_str());
    }
  }
  ~ScopedEnvVar() {
    if (had_prev) {
      ::setenv(name.c_str(), prev_val.c_str(), 1);
    } else {
      ::unsetenv(name.c_str());
    }
  }
};

// --- Item 5 (1-GPU): Inversion Symmetry Psi(-R) Cache Reuse & Uncached Reference ---
void test_item5_symmetry_cache_single_gpu() {
  std::printf("\n=== 6b-5a. Item 5: 1-GPU Inversion Symmetry Psi(-R) Cache Reuse ===\n");

  // (a) Direct GpuSymmetryEvalCache + GpuSymmetryPenalty + GpuSymmetryObservable + merge_shard_reports
  {
    auto cfg = make_compact_nodusformer_cfg("be", 17, "adam");
    cuda::GpuTrainer<double> tr(cfg, make_trainer_opts(cuda::CudaPrecision::kFp64, {0}, 501));
    tr.initialize();
    auto& ctx = tr.context();
    const auto& wf = tr.gpu_wavefunction();
    const std::size_t B = cfg.batch_size;
    const std::size_t D = 3 * tr.system().num_electrons();
    const auto h_w = tr.download_walkers();

    cuda::DeviceBuffer<double> d_R(B * D), d_base_s(B), d_base_l(B);
    d_R.upload(h_w.data(), B * D, ctx.stream());
    wf.eval_log_psi_batch(ctx, B, d_R.data(), d_base_s.data(), d_base_l.data());
    ctx.synchronize();

    const std::vector<net::SymmetryOp> ops = {net::make_inversion_op(+1.0, 2.0)};
    cuda::GpuSymmetryPenalty<double> pen(ops);
    cuda::GpuSymmetryObservable<double> obs(ops);

    // Uncached reference
    const double pen_ref = pen.eval_batch(ctx, wf, B, d_R.data(), d_base_s.data(), d_base_l.data(),
                                          11ULL, 0ULL, nullptr, nullptr, nullptr);
    const auto rep_ref =
        obs.eval_batch(ctx, wf, B, d_R.data(), d_base_s.data(), d_base_l.data(), 0.01, 0.01, nullptr);

    // Cached: penalty populates Psi(-R), observable reuses with ZERO additional misses
    cuda::GpuSymmetryEvalCache<double> cache;
    cache.begin_step(d_R.data(), B);
    const double pen_cached = pen.eval_batch(ctx, wf, B, d_R.data(), d_base_s.data(), d_base_l.data(),
                                             11ULL, 0ULL, nullptr, nullptr, &cache);
    const std::size_t misses_after_pen = cache.misses();
    const std::size_t hits_after_pen = cache.hits();
    const auto rep_cached =
        obs.eval_batch(ctx, wf, B, d_R.data(), d_base_s.data(), d_base_l.data(), 0.01, 0.01, &cache);

    CHECK(misses_after_pen == 1 && hits_after_pen == 0,
          "Expected 1 miss / 0 hits after penalty (got misses=%zu, hits=%zu)",
          misses_after_pen, hits_after_pen);
    CHECK(cache.misses() == misses_after_pen && cache.hits() == 1,
          "symm_obs must trigger 0 additional misses & 1 cache hit (misses=%zu, hits=%zu)",
          cache.misses(), cache.hits());
    CHECK(std::abs(pen_cached - pen_ref) < 1e-13 &&
              std::abs(rep_cached.max_err - rep_ref.max_err) < 1e-13 &&
              std::abs(rep_cached.max_var - rep_ref.max_var) < 1e-13,
          "Cached vs uncached symmetry mismatch: dPen=%.3e dErr=%.3e dVar=%.3e",
          std::abs(pen_cached - pen_ref), std::abs(rep_cached.max_err - rep_ref.max_err),
          std::abs(rep_cached.max_var - rep_ref.max_var));

    // Exact parallel variance merging across non-divisible {9, 8} shards vs full B=17
    const std::size_t n0 = 9;
    const std::size_t n1 = B - n0;
    const auto rep_s0 = obs.eval_batch(ctx, wf, n0, d_R.data(), d_base_s.data(), d_base_l.data());
    const auto rep_s1 = obs.eval_batch(ctx, wf, n1, d_R.data() + n0 * D, d_base_s.data() + n0,
                                       d_base_l.data() + n0);
    const auto rep_merged =
        cuda::GpuSymmetryObservable<double>::merge_shard_reports({rep_s0, rep_s1}, {n0, n1});
    CHECK(std::abs(rep_merged.max_err - rep_ref.max_err) < 1e-13 &&
              std::abs(rep_merged.max_var - rep_ref.max_var) < 1e-13,
          "merge_shard_reports mismatch on {9,8}: dErr=%.3e dVar=%.3e",
          std::abs(rep_merged.max_err - rep_ref.max_err),
          std::abs(rep_merged.max_var - rep_ref.max_var));
  }

  // (b) End-to-end 1-GPU GpuTrainer<double> with optim.symmetry + observables.symmetry (inversion)
  {
    auto cfg_both = make_compact_nodusformer_cfg("be", 16, "res");
    cfg_both.optim.res.ck_ekfac = false;
    cfg_both.optim.res.centered_marginal_kfac = false;
    cfg_both.optim.symmetry.enabled = true;
    cfg_both.optim.symmetry.group = "inversion";
    cfg_both.optim.symmetry.target = 1.0;
    cfg_both.optim.symmetry.weight = 1.5;
    cfg_both.observables.symmetry.enabled = true;
    cfg_both.sync_subconfigs();

    auto cfg_pen_only = cfg_both;
    cfg_pen_only.observables.symmetry.enabled = false;
    cfg_pen_only.sync_subconfigs();

    cuda::GpuTrainer<double> tr_both(cfg_both, make_trainer_opts(cuda::CudaPrecision::kFp64, {0}, 502));
    cuda::GpuTrainer<double> tr_ref(cfg_pen_only,
                                    make_trainer_opts(cuda::CudaPrecision::kFp64, {0}, 502));
    tr_both.initialize();
    tr_ref.initialize();

    const auto p0 = tr_both.download_params();
    const auto w0 = tr_both.download_walkers();
    tr_ref.upload_params(p0.data(), p0.size());
    tr_ref.upload_walkers(w0.data(), w0.size());

    // Direct uncached observable/penalty reference on initial (p0, w0)
    auto& ctx = tr_both.context();
    const std::size_t B = cfg_both.batch_size;
    const std::size_t D = 3 * tr_both.system().num_electrons();
    cuda::DeviceBuffer<double> d_R(B * D), d_bs(B), d_bl(B);
    d_R.upload(w0.data(), B * D, ctx.stream());
    tr_both.gpu_wavefunction().eval_log_psi_batch(ctx, B, d_R.data(), d_bs.data(), d_bl.data());
    ctx.synchronize();
    const std::vector<net::SymmetryOp> ops = {net::make_inversion_op(1.0, 1.5)};
    cuda::GpuSymmetryPenalty<double> pen_eval(ops);
    cuda::GpuSymmetryObservable<double> obs_eval(ops);
    const double uncached_pen = pen_eval.eval_batch(
        ctx, tr_both.gpu_wavefunction(), B, d_R.data(), d_bs.data(), d_bl.data(), 0ULL, 0ULL);
    const auto uncached_rep =
        obs_eval.eval_batch(ctx, tr_both.gpu_wavefunction(), B, d_R.data(), d_bs.data(), d_bl.data());

    const auto st_both = tr_both.step();
    const auto st_ref = tr_ref.step();
    CHECK(st_both.finite && st_ref.finite, "1-GPU symmetry step non-finite");
    CHECK(tr_both.symm_cache_hits() == 1 && tr_both.symm_cache_misses() == 1,
          "1-GPU trainer step 0 expected hits=1, misses=1 (got hits=%zu, misses=%zu)",
          tr_both.symm_cache_hits(), tr_both.symm_cache_misses());

    const auto p_both = tr_both.download_params();
    const auto p_ref = tr_ref.download_params();
    const double dp_err = max_abs_diff(p_both, p_ref);
    CHECK(std::abs(st_both.symm_penalty - uncached_pen) < 1e-12 &&
              std::abs(st_both.symm_penalty - st_ref.symm_penalty) < 1e-12 &&
              std::abs(st_both.symm_err - uncached_rep.max_err) < 1e-12 &&
              std::abs(st_both.symm_var - uncached_rep.max_var) < 1e-12 && dp_err < 1e-12,
          "1-GPU cached vs uncached symmetry parity failed: dPen=%.3e dErr=%.3e dVar=%.3e dp=%.3e",
          std::abs(st_both.symm_penalty - uncached_pen),
          std::abs(st_both.symm_err - uncached_rep.max_err),
          std::abs(st_both.symm_var - uncached_rep.max_var), dp_err);

    // Step 2: begin_step invalidates stale step-1 entry -> hits=2, misses=2 (0 extra obs misses!)
    const auto st_both2 = tr_both.step();
    CHECK(st_both2.finite && tr_both.symm_cache_hits() == 2 && tr_both.symm_cache_misses() == 2,
          "1-GPU trainer step 1 expected hits=2, misses=2 (got hits=%zu, misses=%zu)",
          tr_both.symm_cache_hits(), tr_both.symm_cache_misses());
    std::printf("  1-GPU inversion cache: hits=%zu misses=%zu | dPen=%.2e dErr=%.2e dVar=%.2e dp=%.2e OK\n",
                tr_both.symm_cache_hits(), tr_both.symm_cache_misses(),
                std::abs(st_both.symm_penalty - uncached_pen),
                std::abs(st_both.symm_err - uncached_rep.max_err),
                std::abs(st_both.symm_var - uncached_rep.max_var), dp_err);
  }
}

// --- Item 1 (Multi-GPU): Stratified Geodesic VJP + OOS across GPUs ---
void test_item1_stratified_geodesic_vjp_and_oos(int n_dev) {
  std::printf("\n=== 6b-1. Item 1: Stratified Geodesic VJP + OOS across GPUs (n_dev=%d) ===\n",
              n_dev);

  auto make_geo_cfg = [](std::size_t B, std::size_t b_geo, bool ck_ekfac, bool use_oos,
                         std::size_t r_sub = 0) {
    auto cfg = make_compact_nodusformer_cfg("be", B, "res");
    cfg.optim.res.rnc_order = 2;
    cfg.optim.res.use_geodesic = true;
    cfg.optim.res.geodesic_full_batch_vjp = true;
    cfg.optim.res.geodesic_vjp_batch_size = b_geo;
    cfg.optim.res.geodesic_warmup_steps = 0;
    cfg.optim.res.geodesic_self_curvature = true;
    cfg.optim.res.geodesic_compare_tangent = true;
    cfg.optim.res.use_oos_trust_region = use_oos;
    cfg.optim.res.geodesic_oos_guard = use_oos;
    cfg.optim.res.subsample_size = (r_sub > 0) ? r_sub : std::max<std::size_t>(4, B / 2);
    cfg.optim.res.oos_subsample_size = std::max<std::size_t>(4, B / 4);
    cfg.optim.res.ck_ekfac = ck_ekfac;
    cfg.optim.res.centered_marginal_kfac = ck_ekfac;
    cfg.sync_subconfigs();
    return cfg;
  };

  // 1a. Exact 1-GPU vs 2-GPU (and 4-GPU if available) FP64 parity when geodesic_vjp_batch_size == B
  std::vector<std::vector<int>> device_sets = {{0, 1}};
  if (n_dev >= 4) device_sets.push_back({0, 1, 2, 3});

  for (bool ck : {false, true}) {
    // Self-curvature 2-pt FD uses h=1e-4 (1/h^2 = 1e8), amplifying ~1e-15 cross-shard FP64
    // summation differences to ~1e-9..1e-8 on step 0 and ~1e-8..6e-8 after 2 coupled steps.
    const double dp_tol_s0 = 2e-8;
    const double dp_tol_s1 = ck ? 1e-6 : 1e-7;
    const auto cfg = make_geo_cfg(16, 16, ck, /*use_oos=*/true);
    cuda::GpuTrainer<double> tr1(cfg, make_trainer_opts(cuda::CudaPrecision::kFp64, {0}, 601));
    tr1.initialize();
    const auto p0 = tr1.download_params();
    const auto w0 = tr1.download_walkers();

    const auto s1_0 = tr1.step();
    const auto p1_0 = tr1.download_params();
    const auto s1_1 = tr1.step();
    const auto p1_1 = tr1.download_params();
    CHECK(s1_0.finite && s1_1.finite, "1-GPU geodesic reference non-finite (ck=%d)",
          static_cast<int>(ck));

    for (const auto& devs : device_sets) {
      cuda::GpuTrainer<double> trm(cfg, make_trainer_opts(cuda::CudaPrecision::kFp64, devs, 601));
      trm.initialize();
      trm.upload_params(p0.data(), p0.size());
      trm.upload_walkers(w0.data(), w0.size());

      const auto sm_0 = trm.step();
      const auto pm_0 = trm.download_params();
      const auto sm_1 = trm.step();
      const auto pm_1 = trm.download_params();
      const double dE0 = std::abs(s1_0.energy - sm_0.energy);
      const double dE1 = std::abs(s1_1.energy - sm_1.energy);
      const double dp_err0 = max_abs_diff(p1_0, pm_0);
      const double dp_err1 = max_abs_diff(p1_1, pm_1);
      CHECK(sm_0.finite && sm_1.finite &&
                dE0 < 1e-10 * std::max(1.0, std::abs(s1_0.energy)) &&
                dE1 < 1e-8 * std::max(1.0, std::abs(s1_1.energy)) &&
                dp_err0 < dp_tol_s0 && dp_err1 < dp_tol_s1,
            "Geodesic b_geo==B parity failed (%zu GPUs, ck=%d): "
            "step0(dE=%.3e dp=%.3e tol=%.1e) step1(dE=%.3e dp=%.3e tol=%.1e)",
            devs.size(), static_cast<int>(ck), dE0, dp_err0, dp_tol_s0, dE1, dp_err1, dp_tol_s1);
      std::printf("  [%zu-GPU b_geo==B=16 ck=%d] s0(dE=%.2e dp=%.2e) s1(dE=%.2e dp=%.2e) OK\n",
                  devs.size(), static_cast<int>(ck), dE0, dp_err0, dE1, dp_err1);
    }
  }

  // 1b. Exact proof of cross-shard stratification & d_log_abs_geo0 packing when b_geo = B/2 < B:
  //     2-GPU walkers [A(0..7), B(0..7)] take stratified [A(0..3), B(0..3)] for b_geo=8.
  //     Reordering 1-GPU walkers to [A(0..3), B(0..3), A(4..7), B(4..7)] with r=B=16, use_oos=false
  //     MUST match 2-GPU to < 1e-10 in FP64 (and swapping shards [B, A] on 2 GPUs MUST also match!).
  {
    const std::size_t B = 16;
    const std::size_t b_geo = B / 2;
    const auto cfg = make_geo_cfg(B, b_geo, /*ck_ekfac=*/false, /*use_oos=*/false, /*r_sub=*/B);

    cuda::GpuTrainer<double> tr2_ab(cfg, make_trainer_opts(cuda::CudaPrecision::kFp64, {0, 1}, 602));
    cuda::GpuTrainer<double> tr2_ba(cfg, make_trainer_opts(cuda::CudaPrecision::kFp64, {0, 1}, 602));
    cuda::GpuTrainer<double> tr1_ord(cfg, make_trainer_opts(cuda::CudaPrecision::kFp64, {0}, 602));
    tr2_ab.initialize();
    tr2_ba.initialize();
    tr1_ord.initialize();

    const auto p0 = tr2_ab.download_params();
    const auto w_ab = tr2_ab.download_walkers();
    const std::size_t D = w_ab.size() / B;

    // Build shard-swapped [B(0..7), A(0..7)] and 1-GPU stratified-prefix [A(0..3), B(0..3), A(4..7), B(4..7)]
    std::vector<double> w_ba(B * D), w_1g(B * D);
    auto copy_row = [&](std::vector<double>& dst, std::size_t dst_row, std::size_t src_row) {
      std::copy_n(w_ab.data() + src_row * D, D, dst.data() + dst_row * D);
    };
    for (std::size_t i = 0; i < 8; ++i) {
      copy_row(w_ba, i, 8 + i);
      copy_row(w_ba, 8 + i, i);
    }
    for (std::size_t i = 0; i < 4; ++i) {
      copy_row(w_1g, i, i);              // A[0..3]
      copy_row(w_1g, 4 + i, 8 + i);      // B[0..3]
      copy_row(w_1g, 8 + i, 4 + i);      // A[4..7]
      copy_row(w_1g, 12 + i, 12 + i);    // B[4..7]
    }

    tr2_ba.upload_params(p0.data(), p0.size());
    tr2_ba.upload_walkers(w_ba.data(), w_ba.size());
    tr1_ord.upload_params(p0.data(), p0.size());
    tr1_ord.upload_walkers(w_1g.data(), w_1g.size());

    const auto s_ab = tr2_ab.step();
    const auto s_ba = tr2_ba.step();
    const auto s_1g = tr1_ord.step();
    const auto p_ab = tr2_ab.download_params();
    const auto p_ba = tr2_ba.download_params();
    const auto p_1g = tr1_ord.download_params();

    const double err_vs_1g = max_abs_diff(p_ab, p_1g);
    const double err_swap = max_abs_diff(p_ab, p_ba);
    CHECK(s_ab.finite && s_ba.finite && s_1g.finite && err_vs_1g < 1e-9 && err_swap < 1e-9,
          "Stratified b_geo=B/2 alignment/unbiased check failed: vs_1g=%.3e swap=%.3e",
          err_vs_1g, err_swap);
    std::printf("  [Stratified b_geo=8/16 proof] 2-GPU vs reordered 1-GPU=%.2e | shard-swap=%.2e OK\n",
                err_vs_1g, err_swap);
  }

  // 1c. Multi-step finite execution with b_geo = B/2 + OOS + MCMC on 2 GPUs (B=16, B=17) & 4 GPUs (B=16)
  for (const auto& devs : device_sets) {
    const std::vector<std::pair<std::size_t, std::size_t>> cases =
        (devs.size() == 2) ? std::vector<std::pair<std::size_t, std::size_t>>{{16, 8}, {17, 9}}
                           : std::vector<std::pair<std::size_t, std::size_t>>{{16, 8}};
    for (const auto& [B, b_geo] : cases) {
      auto cfg = make_geo_cfg(B, b_geo, /*ck_ekfac=*/true, /*use_oos=*/true);
      cfg.mcmc.steps = 2;
      cfg.sync_subconfigs();
      cuda::GpuTrainer<double> tr(cfg, make_trainer_opts(cuda::CudaPrecision::kFp64, devs, 603));
      tr.initialize();
      const auto p_init = tr.download_params();
      const auto hist = tr.run(3);
      bool all_fin = (hist.size() == 3);
      for (const auto& st : hist) all_fin = all_fin && st.finite;
      const double moved = max_abs_diff(p_init, tr.download_params());
      CHECK(all_fin && moved > 1e-12,
            "Stratified geodesic+OOS multi-step failed (%zu GPUs, B=%zu, b_geo=%zu): fin=%d |dp|=%.3e",
            devs.size(), B, b_geo, static_cast<int>(all_fin), moved);
    }
  }
}

// --- Item 2 (Multi-GPU): Gauge Recenter Deadzone (`det_gauge_flush_threshold`) ---
void test_item2_gauge_recenter_deadzone() {
  std::printf("\n=== 6b-2. Item 2: Gauge Recenter Deadzone (det_gauge_flush_threshold) ===\n");

  auto make_gauge_cfg = [](double flush_thresh) {
    auto cfg = make_compact_nodusformer_cfg("be", 16, "res");
    cfg.network.determinants = 4;  // K=4 so scaling det 0 leaves median mbar unchanged!
    cfg.network.nodusformer.use_det_weights = true;
    cfg.network.nodusformer.lowrank_rank = 4;
    cfg.network.nodusformer.normalize_envelope_pi = false;
    cfg.network.nodusformer.normalize_lowrank_heads = false;
    cfg.optim.det_gauge_recenter_every = 1;
    cfg.optim.det_gauge_flush_threshold = flush_thresh;
    cfg.optim.det_log_weight_floor = 0.0;
    cfg.optim.det_log_weight_warmup_steps = 0;
    cfg.optim.lr = {1e-8, 0.0, 1000.0};
    cfg.optim.res.ring_slots = 8;
    cfg.optim.res.cov_update_every = 100;
    cfg.optim.res.eig_update_every = 100;
    cfg.optim.res.use_geodesic = false;
    cfg.optim.res.rnc_order = 1;
    cfg.optim.res.ck_ekfac = false;
    cfg.optim.res.centered_marginal_kfac = false;
    cfg.sync_subconfigs();
    return cfg;
  };

  // Scale determinant 0 across all 5 gauge factors (`env_1e`/`orbital_1e` by sqrt(scale0),
  // `env_lr`/`orbital_lr`/`lowrank_v` by cbrt(scale0)) so `A_0 -> scale0 * A_0` exactly ->
  // `log|det_0|` shifts by `+ne * target_log_s` while dets 1..3 keep median `mbar` fixed ->
  // `max_log_s == target_log_s`!
  auto inject_det0_scale = [](cuda::GpuTrainer<double>& tr, double target_log_s) {
    auto* nf = dynamic_cast<cuda::GpuNodusFormer<double>*>(&tr.gpu_wavefunction());
    CHECK(nf != nullptr, "Expected GpuNodusFormer<double> in gauge deadzone test");
    if (nf == nullptr) return;
    const auto& lay = nf->layout();
    const std::size_t K = nf->determinants();
    const std::size_t ne = tr.system().num_electrons();
    const std::size_t R = nf->config().lowrank_rank;
    const double scale0 = std::exp(target_log_s);
    const double s_sqrt = std::sqrt(scale0);
    const double s_cbrt = std::cbrt(scale0);
    auto p = tr.download_params();
    for (const auto& ec : lay.env_1e_spec.channels) {
      for (std::size_t a = 0; a < lay.env_1e_spec.natoms; ++a) {
        for (std::size_t m = 0; m < ne; ++m) {
          p[ec.off_pi + a * (K * ne) + m] *= s_sqrt;
        }
      }
    }
    for (const auto& o1 : lay.orbital_1e) {
      for (std::size_t row = 0; row < o1.in_dim; ++row) {
        for (std::size_t m = 0; m < ne; ++m) {
          p[o1.off_w + row * (K * ne) + m] *= s_sqrt;
        }
      }
      if (o1.has_bias) {
        for (std::size_t m = 0; m < ne; ++m) {
          p[o1.off_b + m] *= s_sqrt;
        }
      }
    }
    for (const auto& ec : lay.env_lr_spec.channels) {
      for (std::size_t a = 0; a < lay.env_lr_spec.natoms; ++a) {
        for (std::size_t m = 0; m < R; ++m) {
          p[ec.off_pi + a * (K * R) + m] *= s_cbrt;
        }
      }
    }
    for (const auto& olr : lay.orbital_lr) {
      for (std::size_t row = 0; row < olr.in_dim; ++row) {
        for (std::size_t m = 0; m < R; ++m) {
          p[olr.off_w + row * (K * R) + m] *= s_cbrt;
        }
      }
      if (olr.has_bias) {
        for (std::size_t m = 0; m < R; ++m) {
          p[olr.off_b + m] *= s_cbrt;
        }
      }
    }
    for (std::size_t j = 0; j < R * ne; ++j) {
      p[lay.off_lowrank_v + j] *= s_cbrt;
    }
    tr.upload_params(p.data(), p.size());
  };

  // (a) Default threshold 0.05: small drift (0.015 < 0.05) preserves Ring & eigenbases;
  //     large drift (0.15 > 0.05) flushes Ring & invalidates eigenbases!
  {
    const auto cfg = make_gauge_cfg(0.05);
    cuda::GpuTrainer<double> tr(cfg, make_trainer_opts(cuda::CudaPrecision::kFp64, {0, 1}, 611));
    tr.initialize();
    const auto* ek = tr.ekspring_optimizer();
    CHECK(ek != nullptr, "ekspring_optimizer() must be non-null");

    // Settle through cold-start eig refreshes (`t in {0,2,4,8}`) until `t >= 9` (`should_update_eig`
    // is false for `t in [9, 15]`) and det scales are equalized (`ring_count >= 1` & ready).
    for (int w = 0; w < 14; ++w) {
      CHECK(tr.step().finite, "Gauge test settle step %d failed", w);
      if (tr.current_step() >= 9 && ek->ring_count() >= 1 && ek->curvature().eigenbases_ready()) {
        break;
      }
    }
    const std::size_t ring_before = ek->ring_count();
    const std::size_t refreshes_before = ek->curvature().eigenbasis_stats().refreshes;
    CHECK(tr.current_step() >= 9 && tr.current_step() <= 14 && ring_before >= 1 &&
              ek->curvature().eigenbases_ready(),
          "Expected settled Ring & ready eigenbases at t=%lld before small drift (ring=%zu, ready=%d)",
          static_cast<long long>(tr.current_step()), ring_before,
          static_cast<int>(ek->curvature().eigenbases_ready()));

    // Inject small drift (max_log_s ~= 0.015 < 0.05)
    inject_det0_scale(tr, 0.015);
    CHECK(tr.step().finite, "Gauge test small-drift step failed");
    const std::size_t ring_after_small = ek->ring_count();
    const bool eig_ready_after_small = ek->curvature().eigenbases_ready();
    const std::size_t refreshes_after_small = ek->curvature().eigenbasis_stats().refreshes;
    CHECK(ring_after_small == ring_before + 1 && eig_ready_after_small &&
              refreshes_after_small == refreshes_before,
          "Small gauge drift (0.015 < 0.05) must NOT flush Ring or invalidate eigenbases "
          "(ring %zu->%zu, eig_ready=%d, refreshes %zu->%zu)",
          ring_before, ring_after_small, static_cast<int>(eig_ready_after_small),
          refreshes_before, refreshes_after_small);

    // Verify 2-GPU replicas received broadcast recentered params
    cuda::GpuTrainer<double> tr1_chk(cfg, make_trainer_opts(cuda::CudaPrecision::kFp64, {0}, 611));
    tr1_chk.initialize();
    const auto p_now = tr.download_params();
    const auto w_now = tr.download_walkers();
    tr1_chk.upload_params(p_now.data(), p_now.size());
    tr1_chk.upload_walkers(w_now.data(), w_now.size());
    const auto [e2, v2] = tr.evaluate_energy();
    const auto [e1, v1] = tr1_chk.evaluate_energy();
    CHECK(std::abs(e2 - e1) < 1e-10 && std::abs(v2 - v1) < 1e-10,
          "Replica param broadcast mismatch after small-drift recenter: dE=%.3e dV=%.3e",
          std::abs(e2 - e1), std::abs(v2 - v1));

    // Inject large drift (max_log_s ~= 0.15 > 0.05) -> MUST flush Ring & invalidate eigenbases!
    inject_det0_scale(tr, 0.15);
    CHECK(tr.step().finite, "Gauge test large-drift step failed");
    CHECK(ek->ring_count() == 0 && !ek->curvature().eigenbases_ready(),
          "Large gauge drift (0.15 > 0.05) must flush Ring & invalidate eigenbases "
          "(ring=%zu, eig_ready=%d)",
          ek->ring_count(), static_cast<int>(ek->curvature().eigenbases_ready()));
    std::printf("  [thresh=0.05] small(0.015): ring %zu->%zu eig_ready=1 | large(0.15): ring=0 eig_ready=0 OK\n",
                ring_before, ring_after_small);
  }

  // (b) Explicit low threshold 1e-6: same small drift (0.015 > 1e-6) MUST flush Ring & invalidate eigenbases!
  {
    const auto cfg = make_gauge_cfg(1e-6);
    cuda::GpuTrainer<double> tr(cfg, make_trainer_opts(cuda::CudaPrecision::kFp64, {0, 1}, 611));
    tr.initialize();
    const auto* ek = tr.ekspring_optimizer();
    for (int w = 0; w < 14; ++w) {
      CHECK(tr.step().finite, "Low-threshold gauge settle step %d failed", w);
      if (tr.current_step() >= 9 && ek->ring_count() >= 1 && ek->curvature().eigenbases_ready()) {
        break;
      }
    }
    CHECK(tr.current_step() >= 9 && tr.current_step() <= 14 && ek->ring_count() >= 1 &&
              ek->curvature().eigenbases_ready(),
          "Low-threshold trainer failed to settle at t=%lld before small-drift injection (ring=%zu, ready=%d)",
          static_cast<long long>(tr.current_step()), ek->ring_count(),
          static_cast<int>(ek->curvature().eigenbases_ready()));
    inject_det0_scale(tr, 0.015);
    CHECK(tr.step().finite, "Low-threshold gauge small-drift step failed");
    CHECK(ek->ring_count() == 0 && !ek->curvature().eigenbases_ready(),
          "det_gauge_flush_threshold=1e-6 must flush Ring & invalidate eigenbases on 0.015 drift "
          "(ring=%zu, eig_ready=%d)",
          ek->ring_count(), static_cast<int>(ek->curvature().eigenbases_ready()));
    std::printf("  [thresh=1e-6] small(0.015): ring=0 eig_ready=0 OK\n");
  }
}

// --- Item 3 (Multi-GPU): Block-Parallel FP64 EKFAC Dsyevd ---
void test_item3_multi_gpu_block_parallel_dsyevd(int n_dev) {
  std::printf("\n=== 6b-3. Item 3: Multi-GPU Block-Parallel EKFAC Dsyevd (n_dev=%d) ===\n", n_dev);

  // Build representative multi-block curvature layout (DenseKronecker, RepeatedDenseKronecker,
  // QmcBlockedDense, 1x1 edge case, and Diagonal)
  std::vector<ParamBlockMeta> blocks;
  std::size_t off = 0;
  auto add_dense = [&](const char* name, ParamBlockType tp, std::size_t in_d, std::size_t out_d,
                       bool has_bias, std::size_t rep = 1) {
    ParamBlockMeta b{};
    b.name = name;
    b.kfac_type = tp;
    b.offset = off;
    b.in_dim = in_d;
    b.out_dim = out_d;
    b.repeat_count = rep;
    b.has_bias = has_bias;
    b.bias_offset = has_bias ? (off + in_d * out_d) : 0;
    b.size = in_d * out_d + (has_bias ? out_d : 0);
    b.shape = {in_d, out_d};
    blocks.push_back(b);
    off += b.size;
  };
  add_dense("blk0_dense", ParamBlockType::DenseKronecker, 15, 12, true);
  add_dense("blk1_rep", ParamBlockType::RepeatedDenseKronecker, 23, 18, true, 4);
  add_dense("blk2_dense", ParamBlockType::DenseKronecker, 10, 20, false);
  {
    ParamBlockMeta b{};
    b.name = "blk3_qmc";
    b.kfac_type = ParamBlockType::QmcBlockedDense;
    b.offset = off;
    b.in_dim = 3;
    b.out_dim = 12;
    b.repeat_count = 3;
    b.size = 3 * 12 * 3;
    b.shape = {3, 12, 3};
    blocks.push_back(b);
    off += b.size;
  }
  add_dense("blk4_1x1", ParamBlockType::DenseKronecker, 1, 1, false);
  {
    ParamBlockMeta b{};
    b.name = "blk5_diag";
    b.kfac_type = ParamBlockType::Diagonal;
    b.offset = off;
    b.in_dim = 15;
    b.out_dim = 1;
    b.size = 15;
    b.shape = {15};
    blocks.push_back(b);
    off += b.size;
  }
  const std::size_t P = off;

  auto make_spd_matrix = [](std::size_t n, std::mt19937_64& rng) {
    std::normal_distribution<double> nd(0.0, 1.0);
    std::vector<double> M(n * n, 0.0);
    std::vector<double> R(n * n);
    for (double& x : R) x = nd(rng);
    for (std::size_t i = 0; i < n; ++i) {
      for (std::size_t j = 0; j < n; ++j) {
        double s = 0.0;
        for (std::size_t k = 0; k < n; ++k) s += R[k * n + i] * R[k * n + j];
        M[i * n + j] = s / static_cast<double>(n) + (i == j ? 0.1 : 0.0);
      }
    }
    return M;
  };

  auto check_spectral_parity = [&](const std::vector<double>& s1, const std::vector<double>& sm,
                                   const std::vector<double>& q1, const std::vector<double>& qm,
                                   const std::vector<double>& ema, const char* tag) {
    const std::size_t n = s1.size();
    CHECK(sm.size() == n && q1.size() == n * n && qm.size() == n * n && ema.size() == n * n,
          "Eigenbasis buffer size mismatch for %s", tag);
    const double s_err = max_abs_diff(s1, sm);
    // `blas::syevd_device` stores row-major `Q` (`[n, n]`) whose COLUMNS are eigenvectors:
    // `Q(i, k) = q[i * n + k]`, so `(Q diag(s) Q^T)_{ij} = sum_k q[i*n + k] * s[k] * q[j*n + k]`.
    double ortho_err = 0.0;
    double recon_err = 0.0;
    double ema_err = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
      for (std::size_t j = 0; j < n; ++j) {
        double dot_qq = 0.0;
        double a1 = 0.0;
        double am = 0.0;
        for (std::size_t k = 0; k < n; ++k) {
          dot_qq += qm[k * n + i] * qm[k * n + j];
          a1 += q1[i * n + k] * s1[k] * q1[j * n + k];
          am += qm[i * n + k] * sm[k] * qm[j * n + k];
        }
        ortho_err = std::max(ortho_err, std::abs(dot_qq - (i == j ? 1.0 : 0.0)));
        recon_err = std::max(recon_err, std::abs(a1 - am));
        ema_err = std::max(ema_err, std::abs(am - 0.5 * (ema[i * n + j] + ema[j * n + i])));
      }
    }
    CHECK(s_err < 1e-12 && ortho_err < 1e-12 && recon_err < 1e-12 && ema_err < 1e-12,
          "Direct Dsyevd parity failed [%s]: s_err=%.3e ortho=%.3e recon=%.3e ema=%.3e",
          tag, s_err, ortho_err, recon_err, ema_err);
  };

  // (a) Direct GpuKfacOptimizer<double>::update_eigenbases (1-GPU vs 2-GPU P2P, 2-GPU fallback, 4-GPU)
  {
    cuda::CudaContext ctx0(0, 64ULL << 20);
    ctx0.bind_device();
    cuda::DeviceKfacStats<double> stats(blocks);
    std::mt19937_64 rng(20261224ULL);
    std::uniform_real_distribution<double> ud(0.1, 2.0);
    std::normal_distribution<double> nd(0.0, 0.5);

    for (std::size_t bi = 0; bi < blocks.size(); ++bi) {
      for (std::size_t j = 0; j < stats[bi].kron.size(); ++j) {
        const auto d_a = stats[bi].kron[j].d_a;
        const auto d_g = stats[bi].kron[j].d_g;
        const auto hA = make_spd_matrix(d_a, rng);
        const auto hG = make_spd_matrix(d_g, rng);
        stats[bi].kron[j].d_A.upload(hA.data(), hA.size(), ctx0.stream());
        stats[bi].kron[j].d_G.upload(hG.data(), hG.size(), ctx0.stream());
      }
      if (stats[bi].has_diagonal()) {
        std::vector<double> hd(stats[bi].d_diag.size());
        for (double& x : hd) x = ud(rng);
        stats[bi].d_diag.upload(hd.data(), hd.size(), ctx0.stream());
      }
    }
    std::vector<double> h_params0(P), h_grad(P);
    for (std::size_t i = 0; i < P; ++i) {
      h_params0[i] = nd(rng);
      h_grad[i] = nd(rng);
    }
    cuda::DeviceBuffer<double> d_p1(P), d_pm(P), d_g(P), d_kdiag1(P), d_kdiagm(P), d_cross1(P),
        d_crossm(P);
    d_p1.upload(h_params0.data(), P, ctx0.stream());
    d_g.upload(h_grad.data(), P, ctx0.stream());
    ctx0.synchronize();

    // Build GpuKfacBlockInput views
    std::vector<cuda::opt::GpuKfacBlockInput<double>> inputs(blocks.size());
    for (std::size_t bi = 0; bi < blocks.size(); ++bi) {
      inputs[bi].batch_scale = 1.0;
      if (blocks[bi].kfac_type == ParamBlockType::QmcBlockedDense) {
        for (std::size_t j = 0; j < stats[bi].kron.size(); ++j) {
          inputs[bi].sub_A.push_back(stats[bi].d_A_ptr(j));
          inputs[bi].sub_G.push_back(stats[bi].d_G_ptr(j));
        }
      } else if (!stats[bi].kron.empty()) {
        inputs[bi].d_A = stats[bi].d_A_ptr(0);
        inputs[bi].d_G = stats[bi].d_G_ptr(0);
      }
      if (stats[bi].has_diagonal()) inputs[bi].d_diag = stats[bi].d_diag.data();
    }

    opt::KfacConfig kcfg;
    kcfg.damping = 1e-2;
    kcfg.norm_constraint = 1e-2;
    kcfg.cov_update_every = 1;
    kcfg.invert_every = 1;

    cuda::opt::GpuKfacOptimizer<double> kfac_1g(kcfg, blocks, P, &ctx0);
    kfac_1g.update_ema(ctx0, inputs, 0.95);
    kfac_1g.update_eigenbases(ctx0);
    CHECK(kfac_1g.eigenbasis_stats().multi_gpu_eig_dispatches == 0,
          "1-GPU KFAC must have 0 multi_gpu_eig_dispatches");
    kfac_1g.extract_kfac_diag(ctx0, d_kdiag1.data());
    kfac_1g.compute_pi_damping_cross(ctx0, d_kdiag1.data(), 1e-2, d_cross1.data());
    const auto means_1g = kfac_1g.download_kron_eig_means(ctx0);

    // Also capture 1-GPU eigenbasis-projected step via GpuEkSpringOptimizer or KFAC step + eigenbasis op
    kfac_1g.step(ctx0, d_p1.data(), d_g.data(), inputs, /*batch_walkers=*/16);
    std::vector<double> h_p1(P), h_kd1(P), h_cr1(P);
    d_p1.download(h_p1.data(), P, ctx0.stream());
    d_kdiag1.download(h_kd1.data(), P, ctx0.stream());
    d_cross1.download(h_cr1.data(), P, ctx0.stream());
    ctx0.synchronize();

    struct DirectCase {
      std::vector<int> devs;
      bool p2p;
      const char* label;
    };
    std::vector<DirectCase> cases = {
        {{0, 1}, true, "2-GPU P2P"},
        {{0, 1}, false, "2-GPU pinned-fallback"},
    };
    if (n_dev >= 4) cases.push_back({{0, 1, 2, 3}, true, "4-GPU P2P"});

    for (const auto& tc : cases) {
      std::vector<std::unique_ptr<cuda::CudaContext>> replica_ctxs;
      std::vector<cuda::CudaContext*> all_ctxs = {&ctx0};
      for (std::size_t r = 1; r < tc.devs.size(); ++r) {
        replica_ctxs.push_back(std::make_unique<cuda::CudaContext>(tc.devs[r], 64ULL << 20));
        all_ctxs.push_back(replica_ctxs.back().get());
      }
      cuda::DeviceWorkerPool pool(tc.devs);
      cuda::CudaP2PComm comm(tc.devs, tc.p2p);

      ctx0.bind_device();
      cuda::opt::GpuKfacOptimizer<double> kfac_mg(kcfg, blocks, P, &ctx0);
      kfac_mg.set_multi_gpu_exec(&pool, &all_ctxs, &comm);
      kfac_mg.update_ema(ctx0, inputs, 0.95);
      kfac_mg.update_eigenbases(ctx0);

      CHECK(kfac_mg.eigenbasis_stats().multi_gpu_eig_dispatches == 1,
            "[%s] Expected multi_gpu_eig_dispatches == 1 (got %zu)",
            tc.label, kfac_mg.eigenbasis_stats().multi_gpu_eig_dispatches);

      for (std::size_t bi = 0; bi < blocks.size(); ++bi) {
        for (std::size_t j = 0; j < stats[bi].kron.size(); ++j) {
          check_spectral_parity(kfac_1g.download_block_eig_s_a(ctx0, bi, j),
                                kfac_mg.download_block_eig_s_a(ctx0, bi, j),
                                kfac_1g.download_block_eig_q_a(ctx0, bi, j),
                                kfac_mg.download_block_eig_q_a(ctx0, bi, j),
                                kfac_1g.download_block_ema_a(ctx0, bi, j), tc.label);
          check_spectral_parity(kfac_1g.download_block_eig_s_g(ctx0, bi, j),
                                kfac_mg.download_block_eig_s_g(ctx0, bi, j),
                                kfac_1g.download_block_eig_q_g(ctx0, bi, j),
                                kfac_mg.download_block_eig_q_g(ctx0, bi, j),
                                kfac_1g.download_block_ema_g(ctx0, bi, j), tc.label);
        }
      }

      const auto means_mg = kfac_mg.download_kron_eig_means(ctx0);
      const double means_err = max_abs_diff(means_1g, means_mg);
      kfac_mg.extract_kfac_diag(ctx0, d_kdiagm.data());
      kfac_mg.compute_pi_damping_cross(ctx0, d_kdiagm.data(), 1e-2, d_crossm.data());
      d_pm.upload(h_params0.data(), P, ctx0.stream());
      kfac_mg.step(ctx0, d_pm.data(), d_g.data(), inputs, /*batch_walkers=*/16);

      std::vector<double> h_pm(P), h_kdm(P), h_crm(P);
      d_pm.download(h_pm.data(), P, ctx0.stream());
      d_kdiagm.download(h_kdm.data(), P, ctx0.stream());
      d_crossm.download(h_crm.data(), P, ctx0.stream());
      ctx0.synchronize();

      // Clear multi-GPU hook BEFORE pool/comm/replica_ctxs destroy!
      kfac_mg.set_multi_gpu_exec(nullptr, nullptr, nullptr);

      const double kdiag_err = max_abs_diff(h_kd1, h_kdm);
      const double cross_err = max_abs_diff(h_cr1, h_crm);
      const double step_err = max_abs_diff(h_p1, h_pm);
      CHECK(means_err < 1e-12 && kdiag_err < 1e-12 && cross_err < 1e-12 && step_err < 1e-12,
            "[%s] Dsyevd derived quantities mismatch: means=%.3e kdiag=%.3e cross=%.3e step=%.3e",
            tc.label, means_err, kdiag_err, cross_err, step_err);
      std::printf("  [Direct %-21s] dispatches=%zu means=%.2e kdiag=%.2e cross=%.2e step=%.2e OK\n",
                  tc.label, kfac_mg.eigenbasis_stats().multi_gpu_eig_dispatches,
                  means_err, kdiag_err, cross_err, step_err);
    }
  }

  // (b) End-to-end via GpuTrainer<double> (RES & EK-SPRING on 1 vs 2 GPUs, + 4 GPUs if available)
  std::vector<std::vector<int>> device_sets = {{0, 1}};
  if (n_dev >= 4) device_sets.push_back({0, 1, 2, 3});

  for (const char* opt_name : {"res", "ekspring"}) {
    auto cfg = make_compact_nodusformer_cfg("be", 16, opt_name);
    if (std::string(opt_name) == "res") {
      cfg.optim.res.ck_ekfac = false;
      cfg.optim.res.centered_marginal_kfac = false;
      cfg.sync_subconfigs();
    }
    cuda::GpuTrainer<double> tr1(cfg, make_trainer_opts(cuda::CudaPrecision::kFp64, {0}, 621));
    tr1.initialize();
    const auto p0 = tr1.download_params();
    const auto w0 = tr1.download_walkers();
    CHECK(tr1.step().finite, "1-GPU trainer Dsyevd ref failed (%s)", opt_name);
    const auto p1 = tr1.download_params();
    CHECK(tr1.ekspring_optimizer()->curvature().eigenbasis_stats().multi_gpu_eig_dispatches == 0,
          "1-GPU trainer (%s) must have 0 multi_gpu_eig_dispatches", opt_name);

    for (const auto& devs : device_sets) {
      cuda::GpuTrainer<double> trm(cfg, make_trainer_opts(cuda::CudaPrecision::kFp64, devs, 621));
      trm.initialize();
      trm.upload_params(p0.data(), p0.size());
      trm.upload_walkers(w0.data(), w0.size());
      CHECK(trm.step().finite, "%zu-GPU trainer Dsyevd step failed (%s)", devs.size(), opt_name);
      const std::size_t disp =
          trm.ekspring_optimizer()->curvature().eigenbasis_stats().multi_gpu_eig_dispatches;
      const double dp_err = max_abs_diff(p1, trm.download_params());
      CHECK(disp > 0 && dp_err < 1e-10,
            "%zu-GPU trainer (%s) Dsyevd failed: dispatches=%zu dp_err=%.3e",
            devs.size(), opt_name, disp, dp_err);
      std::printf("  [Trainer %-8s %zu-GPU] multi_gpu_eig_dispatches=%zu dp_err=%.2e OK\n",
                  opt_name, devs.size(), disp, dp_err);
    }
  }
}

// --- Item 4 (Multi-GPU): JitteredStratified & Contiguous Per-Shard Split-VJP Parity ---
void test_item4_split_vjp_and_subsample_modes() {
  std::printf("\n=== 6b-4. Item 4: JitteredStratified & Contiguous Per-Shard Split-VJP Parity ===\n");

  const std::vector<std::pair<opt::SubsampleMode, const char*>> modes = {
      {opt::SubsampleMode::JitteredStratified, "JitteredStratified"},
      {opt::SubsampleMode::Contiguous, "Contiguous"},
  };

  for (const auto& [mode, mode_name] : modes) {
    for (std::size_t B : {std::size_t(16), std::size_t(17)}) {
      const std::size_t r = B / 2;  // strictly r < B -> exercises split-VJP!
      struct SubCase {
        const char* opt_name;
        bool ck;
        bool use_ekfac;
        double dp_tol_s0;
        double dp_tol_s1;
        const char* label;
      };
      // Note: NodusFormer Kronecker factors have degenerate s=0 nullspaces where EKFAC's entrywise
      // diagonal `E[(Q_A^T O_t Q_G)^2]` shifts by O(1e-6) under 1e-15 ULP perturbations on step 1
      // when O_t changes subset. We check strict <1e-10/<1e-8 on step 0 for ALL cases, AND strict
      // <1e-10 across BOTH steps (incl. Contiguous rotating offset) with rotation-invariant
      // `ekspring(ekfac=0)`.
      const std::vector<SubCase> cases = {
          {"res", false, true, 1e-10, 1e-5, "res(ck=0)"},
          {"res", true, true, 1e-8, 1e-5, "res(ck=1)"},
          {"ekspring", false, true, 1e-10, 1e-5, "ekspring(ek=1)"},
          {"ekspring", false, false, 1e-10, 1e-10, "ekspring(ek=0)"},
      };
      for (const auto& sc : cases) {
        auto cfg = make_compact_nodusformer_cfg("be", B, sc.opt_name);
        if (std::string(sc.opt_name) == "res") {
          cfg.optim.res.subsample_size = r;
          cfg.optim.res.subsample_mode = mode;
          cfg.optim.res.rnc_order = 1;
          cfg.optim.res.use_geodesic = false;
          cfg.optim.res.ck_ekfac = sc.ck;
          cfg.optim.res.centered_marginal_kfac = sc.ck;
        } else {
          cfg.optim.ekspring.subsample_size = r;
          cfg.optim.ekspring.subsample_mode = mode;
          cfg.optim.ekspring.use_geodesic = false;
          cfg.optim.ekspring.use_ekfac = sc.use_ekfac;
        }
        cfg.sync_subconfigs();

        cuda::GpuTrainer<double> tr1(cfg, make_trainer_opts(cuda::CudaPrecision::kFp64, {0}, 631));
        cuda::GpuTrainer<double> tr2(cfg, make_trainer_opts(cuda::CudaPrecision::kFp64, {0, 1}, 631));
        tr1.initialize();
        tr2.initialize();

        const auto p0 = tr1.download_params();
        const auto w0 = tr1.download_walkers();
        tr2.upload_params(p0.data(), p0.size());
        tr2.upload_walkers(w0.data(), w0.size());

        // Step 0: exact split-VJP parity (< 1e-10 ck=0/ekspring, < 1e-8 ck=1)
        const auto s1a = tr1.step();
        const auto s2a = tr2.step();
        const double dE0 = std::abs(s1a.energy - s2a.energy);
        const double dp_err0 = max_abs_diff(tr1.download_params(), tr2.download_params());

        // Step 1: rotating Contiguous offset + Ring + split-VJP
        const auto s1b = tr1.step();
        const auto s2b = tr2.step();
        const double dE1 = std::abs(s1b.energy - s2b.energy);
        const double dp_err1 = max_abs_diff(tr1.download_params(), tr2.download_params());

        CHECK(s1a.finite && s2a.finite && s1b.finite && s2b.finite &&
                  dE0 < 1e-10 * std::max(1.0, std::abs(s1a.energy)) && dp_err0 < sc.dp_tol_s0 &&
                  dE1 < 1e-10 * std::max(1.0, std::abs(s1b.energy)) && dp_err1 < sc.dp_tol_s1,
              "Split-VJP parity failed [%s, %s, B=%zu, r=%zu]: "
              "s0(dE=%.3e dp=%.3e tol=%.1e) s1(dE=%.3e dp=%.3e tol=%.1e)",
              mode_name, sc.label, B, r, dE0, dp_err0, sc.dp_tol_s0, dE1, dp_err1, sc.dp_tol_s1);
        std::printf("  [%-18s %-14s B=%2zu r=%zu] s0(dE=%.2e dp=%.2e) s1(dE=%.2e dp=%.2e) OK\n",
                    mode_name, sc.label, B, r, dE0, dp_err0, dE1, dp_err1);
      }
    }
  }

  // Explicitly verify 2-GPU split-VJP (default ON) vs 2-pass VJP (FERMINET_TRAINER_SPLIT_VJP=0)
  {
    auto cfg = make_compact_nodusformer_cfg("be", 17, "res");
    cfg.optim.res.subsample_size = 8;
    cfg.optim.res.subsample_mode = opt::SubsampleMode::JitteredStratified;
    cfg.optim.res.ck_ekfac = false;
    cfg.optim.res.centered_marginal_kfac = false;
    cfg.sync_subconfigs();

    cuda::GpuTrainer<double> tr_split(cfg,
                                      make_trainer_opts(cuda::CudaPrecision::kFp64, {0, 1}, 632));
    cuda::GpuTrainer<double> tr_nosplit(cfg,
                                        make_trainer_opts(cuda::CudaPrecision::kFp64, {0, 1}, 632));
    tr_split.initialize();
    tr_nosplit.initialize();
    const auto p0 = tr_split.download_params();
    const auto w0 = tr_split.download_walkers();
    tr_nosplit.upload_params(p0.data(), p0.size());
    tr_nosplit.upload_walkers(w0.data(), w0.size());

    {
      ScopedEnvVar env_on("FERMINET_TRAINER_SPLIT_VJP", "1");
      CHECK(tr_split.step().finite, "2-GPU split-VJP step failed");
    }
    {
      ScopedEnvVar env_off("FERMINET_TRAINER_SPLIT_VJP", "0");
      CHECK(tr_nosplit.step().finite, "2-GPU non-split-VJP step failed");
    }
    const double dp_err = max_abs_diff(tr_split.download_params(), tr_nosplit.download_params());
    CHECK(dp_err < 1e-10, "2-GPU split-VJP vs 2-pass VJP parity failed: dp_err=%.3e", dp_err);
    std::printf("  [2-GPU split-VJP vs 2-pass VJP B=17 r=8] dp_err=%.2e OK\n", dp_err);
  }
}

// --- Item 5 (Multi-GPU): 1-GPU vs 2-GPU Inversion Symmetry Parity & Cross-Shard Cache Hits ---
void test_item5_multi_gpu_inversion_symmetry_parity() {
  std::printf("\n=== 6b-5b. Item 5: Multi-GPU Inversion Symmetry Parity & Cache Reuse ===\n");

  for (std::size_t B : {std::size_t(16), std::size_t(17)}) {
    auto cfg = make_compact_nodusformer_cfg("be", B, "res");
    cfg.optim.res.ck_ekfac = false;
    cfg.optim.res.centered_marginal_kfac = false;
    cfg.optim.symmetry.enabled = true;
    cfg.optim.symmetry.group = "inversion";
    cfg.optim.symmetry.target = 1.0;
    cfg.optim.symmetry.weight = 1.5;
    cfg.observables.symmetry.enabled = true;
    cfg.sync_subconfigs();

    cuda::GpuTrainer<double> tr1(cfg, make_trainer_opts(cuda::CudaPrecision::kFp64, {0}, 641));
    cuda::GpuTrainer<double> tr2(cfg, make_trainer_opts(cuda::CudaPrecision::kFp64, {0, 1}, 641));
    tr1.initialize();
    tr2.initialize();

    const auto p0 = tr1.download_params();
    const auto w0 = tr1.download_walkers();
    tr2.upload_params(p0.data(), p0.size());
    tr2.upload_walkers(w0.data(), w0.size());

    const auto st1 = tr1.step();
    const auto st2 = tr2.step();
    CHECK(st1.finite && st2.finite, "Symmetry parity step non-finite (B=%zu)", B);

    const double dE = std::abs(st1.energy - st2.energy);
    const double dV = std::abs(st1.variance - st2.variance);
    const double dPen = std::abs(st1.symm_penalty - st2.symm_penalty);
    const double dErr = std::abs(st1.symm_err - st2.symm_err);
    const double dSVar = std::abs(st1.symm_var - st2.symm_var);
    const double dp_err = max_abs_diff(tr1.download_params(), tr2.download_params());

    CHECK(tr1.symm_cache_hits() == 1 && tr1.symm_cache_misses() == 1,
          "1-GPU symm cache counters mismatch (B=%zu): hits=%zu misses=%zu",
          B, tr1.symm_cache_hits(), tr1.symm_cache_misses());
    CHECK(tr2.symm_cache_hits() == 2 && tr2.symm_cache_misses() == 2,
          "2-GPU symm cache counters mismatch across 2 shards (B=%zu): hits=%zu misses=%zu",
          B, tr2.symm_cache_hits(), tr2.symm_cache_misses());
    CHECK(dE < 1e-10 * std::max(1.0, std::abs(st1.energy)) &&
              dV < 1e-10 * std::max(1.0, std::abs(st1.variance)) &&
              dPen < 1e-10 * std::max(1.0, std::abs(st1.symm_penalty)) &&
              dErr < 1e-10 && dSVar < 1e-10 && dp_err < 1e-10,
          "1-GPU vs 2-GPU symmetry parity failed (B=%zu): dE=%.3e dV=%.3e dPen=%.3e dErr=%.3e dSVar=%.3e dp=%.3e",
          B, dE, dV, dPen, dErr, dSVar, dp_err);
    std::printf("  [Inversion B=%2zu] 2-GPU hits=%zu misses=%zu | dE=%.2e dPen=%.2e dErr=%.2e dSVar=%.2e dp=%.2e OK\n",
                B, tr2.symm_cache_hits(), tr2.symm_cache_misses(), dE, dPen, dErr, dSVar, dp_err);
  }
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
    c.optim.res.use_geodesic = true;
    c.optim.res.geodesic_full_batch_vjp = true;
    c.optim.res.geodesic_vjp_batch_size = 1024;
    c.optim.res.geodesic_warmup_steps = 0;
    c.optim.res.use_oos_trust_region = true;
    c.optim.res.geodesic_oos_guard = true;
    c.optim.symmetry.enabled = true;
    c.optim.symmetry.group = "inversion";
    c.optim.symmetry.target = 1.0;
    c.optim.symmetry.weight = 1.0;
    c.observables.symmetry.enabled = true;
    c.sync_subconfigs();
    return c;
  };

  std::vector<int> gpu_counts = {1, 2};
  if (n_dev >= 4) gpu_counts.push_back(4);

  auto bench_system = [&](const char* label, const opt::FermiNetConfig& cfg) {
    std::printf("\n--- %s (B=%zu, NodusFormer-S1 + RES, fp32) ---\n", label, cfg.batch_size);
    std::printf("%-8s %12s %12s %12s %12s %10s %10s\n",
                "GPUs", "step_ms", "mcmc_ms", "energy_ms", "opt_ms", "symm_hits", "speedup");
    double base_ms = 0.0;
    for (int g : gpu_counts) {
      std::vector<int> ids(static_cast<std::size_t>(g));
      std::iota(ids.begin(), ids.end(), 0);
      auto o = make_trainer_opts(cuda::CudaPrecision::kFp32, ids, 707);
      o.arena_bytes = 256ULL * 1024ULL * 1024ULL;
      cuda::GpuTrainer<float> tr(cfg, o);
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
      std::printf("%-8d %12.2f %12.2f %12.2f %12.2f %10zu %9.2fx\n",
                  g, s_ms, m_ms, e_ms, u_ms, tr.symm_cache_hits(), speedup);
    }
  };

  bench_system("H2O (10e)", make_h2o_cfg());
  bench_system("C2H4 (16e, Geodesic+OOS+InvSymm)", make_c2h4_cfg());

  // (b) Standalone multi-GPU block-parallel EKFAC update_eigenbases (Dsyevd) micro-benchmark
  {
    auto cfg_eig = make_c2h4_cfg();
    cfg_eig.batch_size = 32;
    cfg_eig.optim.res.subsample_size = 16;
    cfg_eig.optim.res.oos_subsample_size = 8;
    cfg_eig.optim.symmetry.enabled = false;
    cfg_eig.observables.symmetry.enabled = false;
    cfg_eig.sync_subconfigs();

    auto o0 = make_trainer_opts(cuda::CudaPrecision::kFp32, {0}, 708);
    o0.arena_bytes = 256ULL * 1024ULL * 1024ULL;
    cuda::GpuTrainer<float> tr_seed(cfg_eig, o0);
    tr_seed.initialize();
    tr_seed.warmup_curvature(1);

    auto& ctx0 = tr_seed.context();
    auto kfac_bench = tr_seed.ekspring_optimizer()->curvature().clone(ctx0);

    std::printf("\n--- NodusFormer-S1 C2H4 EKFAC update_eigenbases (FP64 Dsyevd) ---\n");
    std::printf("%-8s %12s %12s %10s\n", "GPUs", "dsyevd_ms", "dispatches", "speedup");
    double base_eig_ms = 0.0;
    for (int g : gpu_counts) {
      std::vector<int> ids(static_cast<std::size_t>(g));
      std::iota(ids.begin(), ids.end(), 0);
      std::vector<std::unique_ptr<cuda::CudaContext>> replica_ctxs;
      std::vector<cuda::CudaContext*> all_ctxs = {&ctx0};
      std::unique_ptr<cuda::DeviceWorkerPool> pool;
      std::unique_ptr<cuda::CudaP2PComm> comm;
      if (g > 1) {
        for (int r = 1; r < g; ++r) {
          replica_ctxs.push_back(std::make_unique<cuda::CudaContext>(ids[static_cast<std::size_t>(r)],
                                                                     128ULL << 20));
          all_ctxs.push_back(replica_ctxs.back().get());
        }
        pool = std::make_unique<cuda::DeviceWorkerPool>(ids);
        comm = std::make_unique<cuda::CudaP2PComm>(ids);
        kfac_bench.set_multi_gpu_exec(pool.get(), &all_ctxs, comm.get());
      } else {
        kfac_bench.set_multi_gpu_exec(nullptr, nullptr, nullptr);
      }

      ctx0.bind_device();
      kfac_bench.update_eigenbases(ctx0);
      ctx0.synchronize();
      const std::size_t disp_before = kfac_bench.eigenbasis_stats().multi_gpu_eig_dispatches;
      constexpr int kEigIters = 5;
      const auto t0 = std::chrono::steady_clock::now();
      for (int it = 0; it < kEigIters; ++it) {
        kfac_bench.update_eigenbases(ctx0);
        ctx0.synchronize();
      }
      const auto t1 = std::chrono::steady_clock::now();
      const std::size_t disp_delta =
          kfac_bench.eigenbasis_stats().multi_gpu_eig_dispatches - disp_before;
      const double eig_ms =
          std::chrono::duration<double, std::milli>(t1 - t0).count() / kEigIters;
      kfac_bench.set_multi_gpu_exec(nullptr, nullptr, nullptr);
      if (g == 1) base_eig_ms = eig_ms;
      const double speedup =
          (eig_ms > 0.0 && base_eig_ms > 0.0) ? (base_eig_ms / eig_ms) : 0.0;
      std::printf("%-8d %12.2f %12zu %9.2fx\n", g, eig_ms, disp_delta, speedup);
    }
  }
}

}  // namespace

int main() {
  try {
    const int n_dev = cuda::device_count();

    // Always run host-only comm & config unit tests (even on 0-GPU login nodes)
    test_partition_walkers_and_seeds();
    test_phase2_config_defaults_and_roundtrip();
    test_parse_gpu_device_ids(n_dev);

    if (n_dev <= 0) {
      std::printf("\nSKIP: no CUDA GPUs visible (host comm unit tests completed, failures=%d)\n",
                  g_fail);
      return g_fail ? 1 : 0;
    }

    test_worker_pool_single_gpu();
    test_item5_symmetry_cache_single_gpu();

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
    test_item1_stratified_geodesic_vjp_and_oos(n_dev);
    test_item2_gauge_recenter_deadzone();
    test_item3_multi_gpu_block_parallel_dsyevd(n_dev);
    test_item4_split_vjp_and_subsample_modes();
    test_item5_multi_gpu_inversion_symmetry_parity();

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
