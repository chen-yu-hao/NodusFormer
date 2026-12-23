// Comprehensive unit & integration tests for Round-2 CUDA Optimizer Breakthroughs (`optim.round2.*`):
//   #R1. Geodesic-Decayed Sliding-Window History-QGT + Rank-1 Mean-Score Gauge Lock (`History-EK-SPRING`)
//   #R2. Zero-Extra-Eval Multi-Rung Parallel Tempering + Inverse-Variance Stratified Born + Subsample Rank Fix
//   #R3. Two-Way Fast/Slow Dual-EMA Damping + Directional-SNR Adaptive Trust Region (`SNR-2Way-TR`)

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <numeric>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

#include "ferminet/cuda/buffer.hpp"
#include "ferminet/cuda/ham_vmc.hpp"
#include "ferminet/cuda/opt.hpp"
#include "ferminet/cuda/runtime.hpp"
#include "ferminet/cuda/trainer.hpp"
#include "ferminet/opt/config.hpp"

// Host declarations for landscape/PT CUDA primitives:
#include "../src/cuda/opt_landscape_sampling.cuh"

namespace {

using namespace ferminet;
using namespace ferminet::cuda;
using namespace ferminet::cuda::opt;
namespace fopt = ferminet::opt;

int g_fail = 0;

#define CHECK(cond, msg)                                                                   \
  do {                                                                                     \
    if (!(cond)) {                                                                         \
      std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg));               \
      ++g_fail;                                                                            \
    }                                                                                      \
  } while (0)

int pick_gpu_id() {
  if (const char* env = std::getenv("FERMINET_TEST_GPU")) {
    return std::atoi(env);
  }
  return 0;
}

// -----------------------------------------------------------------------------
// Test 1: Config round-trip & validation for all `optim.round2.*` flags
// -----------------------------------------------------------------------------
void test_round2_config_and_validation() {
  std::printf("[round2-1] Config CLI/JSON round-trip & validation...\n");

  // Default-off check:
  auto def_cfg = fopt::presets::make_atom("He");
  CHECK(!def_cfg.optim.round2.any_enabled(), "round2 must be strictly OFF by default");
  CHECK(!def_cfg.optim.round2.history_active(), "history must be OFF by default");
  CHECK(!def_cfg.optim.round2.pt_active(), "PT must be OFF by default");
  def_cfg.validate();

  // Full CLI dotted-key + JSON round-trip:
  auto cfg = fopt::presets::make_atom("He");
  cfg.batch_size = 64;
  cfg.optim.optimizer = "ekspring";
  cfg.optim.iterations = 100;
  cfg.apply_cli_override("optim.round2.history_len=5");
  cfg.apply_cli_override("optim.round2.history_gamma=0.75");
  cfg.apply_cli_override("optim.round2.history_sigma_fs=0.15");
  cfg.apply_cli_override("optim.round2.gauge_weight=0.8");
  cfg.apply_cli_override("optim.round2.pt_rungs=4");
  cfg.apply_cli_override("optim.round2.pt_gamma_init=0.88");
  cfg.apply_cli_override("optim.round2.pt_gamma_min=0.65");
  cfg.apply_cli_override("optim.round2.pt_target_swap=0.42");
  cfg.apply_cli_override("optim.round2.pt_ctrl_gain=0.06");
  cfg.apply_cli_override("optim.round2.pt_anneal_frac=0.80");
  cfg.apply_cli_override("optim.round2.pt_logw_clip=5.5");
  cfg.apply_cli_override("optim.round2.two_way_damping=true");
  cfg.apply_cli_override("optim.round2.damping_min=2e-4");
  cfg.apply_cli_override("optim.round2.damping_max=4e-2");
  cfg.apply_cli_override("optim.round2.snr_trust_region=true");
  cfg.apply_cli_override("optim.round2.nc_min=3e-4");
  cfg.apply_cli_override("optim.round2.nc_max=5e-3");
  cfg.apply_cli_override("optim.round2.snr_c_lo=0.08");
  cfg.apply_cli_override("optim.round2.snr_c_hi=0.65");
  cfg.apply_cli_override("optim.round2.snr_oos_cap=2.5");
  cfg.apply_cli_override("optim.round2.snr_polish_frac=0.25");
  cfg.apply_cli_override("optim.round2.snr_warmup_steps=7");
  cfg.sync_subconfigs();
  cfg.validate();

  const std::string json = cfg.to_json();
  auto rt = fopt::FermiNetConfig::from_json(json);
  rt.sync_subconfigs();
  rt.validate();

  CHECK(rt.optim.round2.history_len == 5, "history_len round-trip");
  CHECK(std::abs(rt.optim.round2.history_gamma - 0.75) < 1e-12, "history_gamma round-trip");
  CHECK(std::abs(rt.optim.round2.history_sigma_fs - 0.15) < 1e-12, "history_sigma_fs round-trip");
  CHECK(std::abs(rt.optim.round2.gauge_weight - 0.8) < 1e-12, "gauge_weight round-trip");
  CHECK(rt.optim.round2.pt_rungs == 4, "pt_rungs round-trip");
  CHECK(std::abs(rt.optim.round2.pt_gamma_init - 0.88) < 1e-12, "pt_gamma_init round-trip");
  CHECK(std::abs(rt.optim.round2.pt_gamma_min - 0.65) < 1e-12, "pt_gamma_min round-trip");
  CHECK(std::abs(rt.optim.round2.pt_target_swap - 0.42) < 1e-12, "pt_target_swap round-trip");
  CHECK(std::abs(rt.optim.round2.pt_ctrl_gain - 0.06) < 1e-12, "pt_ctrl_gain round-trip");
  CHECK(std::abs(rt.optim.round2.pt_anneal_frac - 0.80) < 1e-12, "pt_anneal_frac round-trip");
  CHECK(std::abs(rt.optim.round2.pt_logw_clip - 5.5) < 1e-12, "pt_logw_clip round-trip");
  CHECK(rt.optim.round2.two_way_damping == true, "two_way_damping round-trip");
  CHECK(std::abs(rt.optim.round2.damping_min - 2e-4) < 1e-12, "damping_min round-trip");
  CHECK(std::abs(rt.optim.round2.damping_max - 4e-2) < 1e-12, "damping_max round-trip");
  CHECK(rt.optim.round2.snr_trust_region == true, "snr_trust_region round-trip");
  CHECK(std::abs(rt.optim.round2.nc_min - 3e-4) < 1e-12, "nc_min round-trip");
  CHECK(std::abs(rt.optim.round2.nc_max - 5e-3) < 1e-12, "nc_max round-trip");
  CHECK(std::abs(rt.optim.round2.snr_c_lo - 0.08) < 1e-12, "snr_c_lo round-trip");
  CHECK(std::abs(rt.optim.round2.snr_c_hi - 0.65) < 1e-12, "snr_c_hi round-trip");
  CHECK(std::abs(rt.optim.round2.snr_oos_cap - 2.5) < 1e-12, "snr_oos_cap round-trip");
  CHECK(std::abs(rt.optim.round2.snr_polish_frac - 0.25) < 1e-12, "snr_polish_frac round-trip");
  CHECK(rt.optim.round2.snr_warmup_steps == 7, "snr_warmup_steps round-trip");
  CHECK(rt.optim.ekspring.round2.history_len == 5, "sync into ekspring.round2");
  CHECK(rt.optim.ekspring.round2.total_iterations == 100, "sync total_iterations into ekspring.round2");

  // Validation error checks:
  auto expect_throw = [](const fopt::FermiNetConfig& bad, const char* label) {
    bool threw = false;
    try {
      bad.validate();
    } catch (const std::invalid_argument&) {
      threw = true;
    }
    CHECK(threw, label);
  };

  {
    auto b = cfg;
    b.batch_size = 62;  // not divisible by 4
    expect_throw(b, "validate rejects batch_size % pt_rungs != 0");
  }
  {
    auto b = cfg;
    b.optim.landscape.tempered_mcmc = true;
    expect_throw(b, "validate rejects pt_rungs >= 2 with tempered_mcmc=true");
  }
  {
    auto b = def_cfg;
    b.optim.optimizer = "kfac";
    b.optim.round2.history_len = 4;
    expect_throw(b, "validate rejects history_len > 0 on kfac");
  }
  {
    auto b = def_cfg;
    b.optim.optimizer = "kfac";
    b.optim.round2.two_way_damping = true;
    expect_throw(b, "validate rejects two_way_damping on kfac");
  }
  {
    auto b = cfg;
    b.optim.round2.snr_c_lo = 0.7;
    b.optim.round2.snr_c_hi = 0.5;
    expect_throw(b, "validate rejects snr_c_lo >= snr_c_hi");
  }
}

// -----------------------------------------------------------------------------
// Test 2: #R1 History-EK-SPRING + Rank-1 Mean-Score Gauge Lock
// -----------------------------------------------------------------------------
void test_r1_history_and_gauge_lock(int gpu_id) {
  std::printf("[round2-2] #R1 History-EK-SPRING parity, geodesic decay, flush & gauge lock...\n");

  // 2a. Geodesic weights helper:
  {
    const double ages[4] = {0.0, 0.04, 0.12, 0.30};
    const auto w = compute_history_geodesic_weights_host(4, ages, 0.80, 0.12);
    CHECK(w.size() == 4, "geodesic weights length == 4");
    const double sum_w = std::accumulate(w.begin(), w.end(), 0.0);
    CHECK(std::abs(sum_w - 1.0) < 1e-13, "geodesic weights sum to 1.0");
    CHECK(w[0] > w[1] && w[1] > w[2] && w[2] > w[3], "geodesic weights strictly decay with age");

    // Large jump drops stale slots cleanly:
    const double jump_ages[3] = {0.0, 1.5, 2.5};
    const auto wj = compute_history_geodesic_weights_host(3, jump_ages, 0.80, 0.12);
    CHECK(wj[0] > 0.999999, "large geodesic jump drops stale history weight to ~0");

    // Single slot H=1 -> [1.0]:
    const double age1[1] = {0.0};
    const auto w1 = compute_history_geodesic_weights_host(1, age1, 0.80, 0.12);
    CHECK(w1.size() == 1 && std::abs(w1[0] - 1.0) < 1e-15, "H=1 weight == [1.0]");
  }

  // Synthetic 2-block parameter layout: one 6x4 Kronecker Dense block (24 weights + 4 bias) + 8 diag = 36 params
  CudaContext ctx(gpu_id, 64ULL << 20);
  std::vector<ParamBlockMeta> blocks;
  {
    ParamBlockMeta b0{};
    b0.name = "dense0";
    b0.kfac_type = ParamBlockType::DenseKronecker;
    b0.offset = 0;
    b0.size = 28;
    b0.in_dim = 6;
    b0.out_dim = 4;
    b0.has_bias = true;
    b0.bias_offset = 24;
    b0.shape = {6, 4};
    blocks.push_back(b0);

    ParamBlockMeta b1{};
    b1.name = "diag1";
    b1.kfac_type = ParamBlockType::Diagonal;
    b1.offset = 28;
    b1.size = 8;
    b1.in_dim = 8;
    b1.out_dim = 1;
    b1.shape = {8};
    blocks.push_back(b1);
  }
  constexpr std::size_t P = 36;
  constexpr std::size_t r = 16;
  constexpr std::size_t B_kfac = 32;

  std::mt19937_64 rng(20260401ULL);
  std::normal_distribution<double> nd(0.0, 1.0);

  auto make_step_data = [&](std::vector<double>& h_O, std::vector<double>& h_g,
                            std::vector<double>& h_A, std::vector<double>& h_G,
                            std::vector<double>& h_D) {
    h_O.resize(r * P);
    h_g.resize(P);
    for (double& x : h_O) x = nd(rng);
    for (double& x : h_g) x = 0.2 * nd(rng);
    // Symmetric SPD covariances `A [7, 7]` and `G [4, 4]` + positive diagonal `D [8]`:
    std::vector<double> rawA(B_kfac * 7), rawG(B_kfac * 4);
    for (double& x : rawA) x = nd(rng);
    for (double& x : rawG) x = nd(rng);
    h_A.assign(7 * 7, 0.0);
    h_G.assign(4 * 4, 0.0);
    for (std::size_t b = 0; b < B_kfac; ++b) {
      for (std::size_t i = 0; i < 7; ++i)
        for (std::size_t j = 0; j < 7; ++j)
          h_A[i * 7 + j] += rawA[b * 7 + i] * rawA[b * 7 + j] / static_cast<double>(B_kfac);
      for (std::size_t i = 0; i < 4; ++i)
        for (std::size_t j = 0; j < 4; ++j)
          h_G[i * 4 + j] += rawG[b * 4 + i] * rawG[b * 4 + j] / static_cast<double>(B_kfac);
    }
    for (std::size_t i = 0; i < 7; ++i) h_A[i * 7 + i] += 0.1;
    for (std::size_t i = 0; i < 4; ++i) h_G[i * 4 + i] += 0.1;
    h_D.assign(8, 0.0);
    for (std::size_t i = 0; i < 8; ++i) {
      const double v = nd(rng);
      h_D[i] = 0.1 + v * v;
    }
  };

  auto make_ek_cfg = [](int hist_len, double gauge_w, int eig_every = 10) {
    fopt::EkSpringConfig c{};
    c.lr.rate = 0.05;
    c.lr.decay = 0.0;
    c.damping.damping = 1.0e-3;
    c.alpha.alpha = 0.35;
    c.alpha.mode = fopt::AlphaScheduleMode::Fixed;
    c.momentum.mu = 0.7;
    c.momentum.mu_init = 0.7;
    c.momentum.warmup_steps = 0;
    c.norm_anneal.nc_init = 1.0e-2;
    c.norm_anneal.nc_min = 1.0e-2;
    c.norm_anneal.anneal_steps = 0;
    c.cov_update_every = 1;
    c.eig_update_every = eig_every;
    c.use_oos_trust_region = false;
    c.use_geodesic = false;
    c.round2.history_len = hist_len;
    c.round2.history_gamma = 0.80;
    c.round2.history_sigma_fs = 0.12;
    c.round2.gauge_weight = gauge_w;
    return c;
  };

  // 2b. Exact H=1, gauge=0 parity vs baseline (history_len=0, gauge=0):
  {
    std::vector<double> p0(P);
    for (double& x : p0) x = 0.3 * nd(rng);

    DeviceBuffer<double> d_p_base, d_p_h1, d_O, d_g, d_A, d_G, d_D;
    d_p_base.upload(p0.data(), P, ctx.stream());
    d_p_h1.upload(p0.data(), P, ctx.stream());

    GpuEkSpringOptimizer<double> opt_base(make_ek_cfg(0, 0.0, 10), blocks, P, &ctx, d_p_base.data());
    GpuEkSpringOptimizer<double> opt_h1(make_ek_cfg(1, 0.0, 10), blocks, P, &ctx, d_p_h1.data());

    for (int s = 0; s < 3; ++s) {
      std::vector<double> h_O, h_g, h_A, h_G, h_D;
      make_step_data(h_O, h_g, h_A, h_G, h_D);
      d_O.upload(h_O.data(), h_O.size(), ctx.stream());
      d_g.upload(h_g.data(), h_g.size(), ctx.stream());
      d_A.upload(h_A.data(), h_A.size(), ctx.stream());
      d_G.upload(h_G.data(), h_G.size(), ctx.stream());
      d_D.upload(h_D.data(), h_D.size(), ctx.stream());

      std::vector<GpuKfacBlockInput<double>> kin(2);
      kin[0].d_A = d_A.data();
      kin[0].d_G = d_G.data();
      kin[0].batch_scale = 1.0;
      kin[1].d_diag = d_D.data();
      kin[1].batch_scale = 1.0;

      const auto st0 = opt_base.step_from_subsample(ctx, d_p_base.data(), d_g.data(),
                                                    d_O.matrix_view(r, P), kin, B_kfac, -2.5, 0.1);
      const auto st1 = opt_h1.step_from_subsample(ctx, d_p_h1.data(), d_g.data(),
                                                  d_O.matrix_view(r, P), kin, B_kfac, -2.5, 0.1);
      CHECK(st1.r2_history_slots == 1, "H=1 reports r2_history_slots == 1");
      CHECK(std::abs(st0.step_norm - st1.step_norm) < 1e-11, "H=1 step_norm exact parity vs baseline");
    }

    std::vector<double> out_base(P), out_h1(P);
    d_p_base.download(out_base.data(), P, ctx.stream());
    d_p_h1.download(out_h1.data(), P, ctx.stream());
    ctx.synchronize();
    double max_diff = 0.0;
    for (std::size_t j = 0; j < P; ++j) max_diff = std::max(max_diff, std::abs(out_base[j] - out_h1[j]));
    CHECK(max_diff < 1e-11, "H=1, gauge=0 parameter parity vs baseline < 1e-11");
  }

  // 2c. Multi-step history growth + clean flush on eigenbasis refresh:
  {
    std::vector<double> p0(P, 0.1);
    DeviceBuffer<double> d_p, d_O, d_g, d_A, d_G, d_D;
    d_p.upload(p0.data(), P, ctx.stream());
    GpuEkSpringOptimizer<double> opt_h4(make_ek_cfg(4, 0.0, /*eig_every=*/3), blocks, P, &ctx, d_p.data());

    std::vector<int> seen_slots;
    for (int s = 0; s < 9; ++s) {
      std::vector<double> h_O, h_g, h_A, h_G, h_D;
      make_step_data(h_O, h_g, h_A, h_G, h_D);
      d_O.upload(h_O.data(), h_O.size(), ctx.stream());
      d_g.upload(h_g.data(), h_g.size(), ctx.stream());
      d_A.upload(h_A.data(), h_A.size(), ctx.stream());
      d_G.upload(h_G.data(), h_G.size(), ctx.stream());
      d_D.upload(h_D.data(), h_D.size(), ctx.stream());

      std::vector<GpuKfacBlockInput<double>> kin(2);
      kin[0].d_A = d_A.data(); kin[0].d_G = d_G.data(); kin[0].batch_scale = 1.0;
      kin[1].d_diag = d_D.data(); kin[1].batch_scale = 1.0;

      const auto st = opt_h4.step_from_subsample(ctx, d_p.data(), d_g.data(),
                                                 d_O.matrix_view(r, P), kin, B_kfac, -2.5, 0.1);
      CHECK(!st.nan_rolled_back && std::isfinite(st.step_norm), "H=4 step finite");
      seen_slots.push_back(st.r2_history_slots);
    }
    // `should_update_eig` refreshes at t=0, t=2 (cold-start), t=3, t=6 ->
    // slots = [1, 2, 1, 1, 2, 3, 1, 2, 3]!
    CHECK(seen_slots[0] == 1 && seen_slots[1] == 2 && seen_slots[2] == 1,
          "H=4 flushes on cold-start eigenbasis refresh at t=2");
    CHECK(seen_slots[3] == 1 && seen_slots[4] == 2 && seen_slots[5] == 3,
          "H=4 flushes on periodic eig_update_every=3 refresh and rebuilds 1->2->3");
    CHECK(seen_slots[6] == 1 && seen_slots[7] == 2 && seen_slots[8] == 3,
          "H=4 flushes again at t=6 and rebuilds 1->2->3");
  }

  // 2d. Rank-1 Mean-Score Gauge Lock strongly suppresses `<mu_O, delta_theta>`:
  {
    std::vector<double> h_O, h_g, h_A, h_G, h_D;
    make_step_data(h_O, h_g, h_A, h_G, h_D);
    // Add strong non-zero mean score `mu_true` to every row of `O` and align gradient along `mu_true`:
    std::vector<double> mu_true(P, 0.0);
    for (std::size_t j = 0; j < P; ++j) mu_true[j] = ((j % 2 == 0) ? 1.5 : -1.0);
    for (std::size_t i = 0; i < r; ++i) {
      for (std::size_t j = 0; j < P; ++j) {
        h_O[i * P + j] = 0.05 * h_O[i * P + j] + mu_true[j];
      }
    }
    // Compute exact subsample mean `mu_O`:
    std::vector<double> mu_O(P, 0.0);
    for (std::size_t i = 0; i < r; ++i)
      for (std::size_t j = 0; j < P; ++j) mu_O[j] += h_O[i * P + j] / static_cast<double>(r);
    // Gradient = `mu_O` + orthogonal perturbation:
    for (std::size_t j = 0; j < P; ++j) h_g[j] = mu_O[j] + 0.1 * h_g[j];

    std::vector<double> p0(P, 0.0);
    DeviceBuffer<double> d_p0, d_p1, d_O, d_g, d_A, d_G, d_D;
    d_p0.upload(p0.data(), P, ctx.stream());
    d_p1.upload(p0.data(), P, ctx.stream());
    d_O.upload(h_O.data(), h_O.size(), ctx.stream());
    d_g.upload(h_g.data(), h_g.size(), ctx.stream());
    d_A.upload(h_A.data(), h_A.size(), ctx.stream());
    d_G.upload(h_G.data(), h_G.size(), ctx.stream());
    d_D.upload(h_D.data(), h_D.size(), ctx.stream());

    std::vector<GpuKfacBlockInput<double>> kin(2);
    kin[0].d_A = d_A.data(); kin[0].d_G = d_G.data(); kin[0].batch_scale = 1.0;
    kin[1].d_diag = d_D.data(); kin[1].batch_scale = 1.0;

    auto c0 = make_ek_cfg(0, 0.0, 10);
    c0.norm_anneal.nc_init = 10.0;  // Disable trust-region clipping so raw gauge projection is clear
    c0.norm_anneal.nc_min = 10.0;
    auto c1 = c0;
    c1.round2.gauge_weight = 50.0;

    GpuEkSpringOptimizer<double> opt0(c0, blocks, P, &ctx, d_p0.data());
    GpuEkSpringOptimizer<double> opt1(c1, blocks, P, &ctx, d_p1.data());
    opt0.step_from_subsample(ctx, d_p0.data(), d_g.data(), d_O.matrix_view(r, P), kin, B_kfac, -2.5, 0.1);
    opt1.step_from_subsample(ctx, d_p1.data(), d_g.data(), d_O.matrix_view(r, P), kin, B_kfac, -2.5, 0.1);

    std::vector<double> out0(P), out1(P);
    d_p0.download(out0.data(), P, ctx.stream());
    d_p1.download(out1.data(), P, ctx.stream());
    ctx.synchronize();

    double dot0 = 0.0, dot1 = 0.0;
    for (std::size_t j = 0; j < P; ++j) {
      dot0 += mu_O[j] * out0[j];
      dot1 += mu_O[j] * out1[j];
    }
    CHECK(std::abs(dot0) > 1e-4, "unlocked step has non-trivial mean-score component");
    CHECK(std::abs(dot1) < 0.05 * std::abs(dot0),
          "rank-1 gauge lock suppresses |<mu_O, delta_theta>| by >20x");
  }

  // 2e. History + Gauge Lock + PS-Clip + Geodesic Guard compatibility:
  {
    std::vector<double> p0(P, 0.2);
    DeviceBuffer<double> d_p, d_O, d_g, d_A, d_G, d_D, d_el_sub;
    d_p.upload(p0.data(), P, ctx.stream());

    auto cg = make_ek_cfg(4, 1.0, 10);
    cg.robust.ps_clip = true;
    cg.robust.ps_clip_c_o = 3.0;
    cg.use_geodesic = true;
    cg.geodesic_warmup_steps = 1;
    cg.geodesic_guard.min_ess = 0.5;
    cg.geodesic_guard.max_defect = 2.0;

    GpuEkSpringOptimizer<double> opt_g(cg, blocks, P, &ctx, d_p.data());

    // Analytic linear+tiny-quadratic log-psi model: log|psi_i(theta)| = <O_i, theta> + 0.01 ||theta||^2
    std::vector<double> h_O_fixed(r * P), h_g, h_A, h_G, h_D;
    make_step_data(h_O_fixed, h_g, h_A, h_G, h_D);
    // Inject 1 huge outlier row into h_O_fixed[0]:
    for (std::size_t j = 0; j < P; ++j) h_O_fixed[j] *= 25.0;
    std::vector<double> h_el_sub(r, -2.5);
    h_el_sub[0] = -150.0;  // outlier energy

    d_O.upload(h_O_fixed.data(), h_O_fixed.size(), ctx.stream());
    d_g.upload(h_g.data(), h_g.size(), ctx.stream());
    d_A.upload(h_A.data(), h_A.size(), ctx.stream());
    d_G.upload(h_G.data(), h_G.size(), ctx.stream());
    d_D.upload(h_D.data(), h_D.size(), ctx.stream());
    d_el_sub.upload(h_el_sub.data(), r, ctx.stream());

    std::vector<GpuKfacBlockInput<double>> kin(2);
    kin[0].d_A = d_A.data(); kin[0].d_G = d_G.data(); kin[0].batch_scale = 1.0;
    kin[1].d_diag = d_D.data(); kin[1].batch_scale = 1.0;

    GpuLogPsiAtParamsFn<double> sub_lp_fn = [&](CudaContext& c, const double* d_par, double* d_lp_out) {
      std::vector<double> hp(P);
      FERMINET_CUDA_CHECK(cudaMemcpyAsync(hp.data(), d_par, P * sizeof(double),
                                          cudaMemcpyDeviceToHost, c.stream()));
      c.synchronize();
      double p2 = 0.0;
      for (double v : hp) p2 += v * v;
      std::vector<double> h_lp(r, 0.0);
      for (std::size_t i = 0; i < r; ++i) {
        double dot = 0.0;
        for (std::size_t j = 0; j < P; ++j) dot += h_O_fixed[i * P + j] * hp[j];
        h_lp[i] = dot + 0.005 * p2;
      }
      FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_lp_out, h_lp.data(), r * sizeof(double),
                                          cudaMemcpyHostToDevice, c.stream()));
    };

    EkSpringStepHooks<double> hooks{};
    hooks.d_sub_local_energy = d_el_sub.data();

    for (int s = 0; s < 3; ++s) {
      const auto st = opt_g.step_from_subsample(ctx, d_p.data(), d_g.data(), d_O.matrix_view(r, P),
                                                kin, B_kfac, -2.5, 0.1, false, {}, 0, {},
                                                sub_lp_fn, hooks);
      CHECK(!st.nan_rolled_back && std::isfinite(st.step_norm),
            "History+Gauge+PS-Clip+Geodesic step finite");
      CHECK(st.ps_clip_ess_ratio < 0.99, "PS-Clip downweights outlier row inside #R1 path");
      if (s >= 1) {
        CHECK(st.rnc.ess > 0.5 && std::isfinite(st.rnc.defect),
              "Geodesic guard ESS & defect finite and valid with #R1 history+gauge");
      }
    }
  }
}

// -----------------------------------------------------------------------------
// Test 3: #R2 PT-Tempering (Detailed Balance, Replica Exchange, ESS>=B/L, Rank Fix)
// -----------------------------------------------------------------------------
void test_r2_pt_tempering(int gpu_id) {
  std::printf("[round2-3] #R2 PT-Tempering detailed balance, swaps, ESS>=B/L & subsample rank fix...\n");
  CudaContext ctx(gpu_id, 64ULL << 20);

  // 3a. Exact detailed balance per rung on 3D isotropic Gaussian `log|psi(r)| = -0.5 * ||r||^2`:
  //     Target `|psi(r)|^{alpha_ell} = exp(-0.5 * alpha_ell * ||r||^2)` => exact `<||r||^2>_ell = 3 / alpha_ell`!
  {
    SystemSpec sys;
    sys.atoms = {Atom("H", 1.0, {0.0, 0.0, 0.0})};
    sys.nspins = {1, 0};  // 1 electron -> D = 3
    sys.ndim = 3;

    constexpr std::size_t B = 1024;
    constexpr int L = 4;
    constexpr std::size_t M = B / L;
    const double rung_alphas[L] = {2.0, 1.6, 1.28, 1.024};

    std::vector<double> h_alphas(B);
    for (int ell = 0; ell < L; ++ell) {
      std::fill(h_alphas.begin() + ell * M, h_alphas.begin() + (ell + 1) * M, rung_alphas[ell]);
    }
    DeviceBuffer<double> d_alphas;
    d_alphas.upload(h_alphas.data(), B, ctx.stream());

    auto lp_fn = [](CudaContext& c, std::size_t n, const double* d_R, double* d_s, double* d_la) {
      std::vector<double> h_R(n * 3);
      FERMINET_CUDA_CHECK(cudaMemcpyAsync(h_R.data(), d_R, n * 3 * sizeof(double),
                                          cudaMemcpyDeviceToHost, c.stream()));
      c.synchronize();
      std::vector<double> h_s(n, 1.0), h_la(n, 0.0);
      for (std::size_t b = 0; b < n; ++b) {
        const double x = h_R[3 * b + 0], y = h_R[3 * b + 1], z = h_R[3 * b + 2];
        h_la[b] = -0.5 * (x * x + y * y + z * z);
      }
      FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_s, h_s.data(), n * sizeof(double), cudaMemcpyHostToDevice, c.stream()));
      FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_la, h_la.data(), n * sizeof(double), cudaMemcpyHostToDevice, c.stream()));
    };

    auto vg_fn = [](CudaContext& c, std::size_t n, const double* d_R, double* d_s, double* d_la,
                    double* d_g) {
      std::vector<double> h_R(n * 3);
      FERMINET_CUDA_CHECK(cudaMemcpyAsync(h_R.data(), d_R, n * 3 * sizeof(double),
                                          cudaMemcpyDeviceToHost, c.stream()));
      c.synchronize();
      std::vector<double> h_s(n, 1.0), h_la(n, 0.0), h_g(n * 3, 0.0);
      for (std::size_t b = 0; b < n; ++b) {
        const double x = h_R[3 * b + 0], y = h_R[3 * b + 1], z = h_R[3 * b + 2];
        h_la[b] = -0.5 * (x * x + y * y + z * z);
        h_g[3 * b + 0] = -x;
        h_g[3 * b + 1] = -y;
        h_g[3 * b + 2] = -z;
      }
      FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_s, h_s.data(), n * sizeof(double), cudaMemcpyHostToDevice, c.stream()));
      FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_la, h_la.data(), n * sizeof(double), cudaMemcpyHostToDevice, c.stream()));
      FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_g, h_g.data(), n * 3 * sizeof(double), cudaMemcpyHostToDevice, c.stream()));
    };

    const std::vector<vmc::SamplerKernel> kernels = {
        vmc::SamplerKernel::kRwmh, vmc::SamplerKernel::kUnrMala, vmc::SamplerKernel::kUnrGhmc};
    for (vmc::SamplerKernel k : kernels) {
      vmc::SamplerConfig scfg{};
      scfg.kernel = k;
      scfg.steps = 10;
      scfg.adapt_mode = vmc::AdaptMode::kNone;
      scfg.scale.use_nuclear_scale = false;

      GpuSampler<double> sampler(sys, scfg);
      GpuSamplerState<double> st;
      st.init(B, 3, 0.6);

      std::mt19937_64 rng(4242ULL + static_cast<std::uint64_t>(k));
      std::normal_distribution<double> nd(0.0, 1.0);
      std::vector<double> h_R(B * 3);
      for (double& v : h_R) v = nd(rng);
      DeviceBuffer<double> d_R;
      d_R.upload(h_R.data(), B * 3, ctx.stream());

      // Equilibrate 25 sweeps + accumulate 15 sweeps:
      double r2_acc[L] = {0.0, 0.0, 0.0, 0.0};
      int n_acc = 0;
      for (int sw = 0; sw < 40; ++sw) {
        sampler.step(ctx, B, d_R.data(), st, lp_fn, {}, 777ULL, static_cast<std::uint64_t>(sw),
                     /*should_adapt=*/false, /*reuse_cached_psi=*/(sw > 0), vg_fn, {}, 2.0,
                     d_alphas.data());
        if (sw >= 25) {
          d_R.download(h_R.data(), B * 3, ctx.stream());
          ctx.synchronize();
          for (int ell = 0; ell < L; ++ell) {
            double s2 = 0.0;
            for (std::size_t m = 0; m < M; ++m) {
              const std::size_t b = ell * M + m;
              s2 += h_R[3 * b] * h_R[3 * b] + h_R[3 * b + 1] * h_R[3 * b + 1] +
                    h_R[3 * b + 2] * h_R[3 * b + 2];
            }
            r2_acc[ell] += s2 / static_cast<double>(M);
          }
          ++n_acc;
        }
      }
      for (int ell = 0; ell < L; ++ell) {
        const double emp = r2_acc[ell] / static_cast<double>(n_acc);
        const double exact = 3.0 / rung_alphas[ell];
        const double rel_err = std::abs(emp - exact) / exact;
        CHECK(rel_err < 0.08, "PT per-walker detailed balance <r^2>_ell matches exact 3/alpha_ell");
      }
    }
  }

  // 3b. Replica exchange symmetry, exact cache consistency & momentum resampling:
  {
    constexpr std::size_t B = 128;
    constexpr std::size_t D = 6;
    constexpr int L = 4;
    const double eq_alphas[L] = {2.0, 2.0, 2.0, 2.0};
    const double ladder_alphas[L] = {2.0, 1.7, 1.445, 1.22825};

    std::vector<double> h_R(B * D), h_s(B), h_la(B), h_g(B * D), h_lp(B), h_mom(B * D, 5.0);
    for (std::size_t b = 0; b < B; ++b) {
      h_s[b] = (b % 2 == 0) ? 1.0 : -1.0;
      // Encode walker identity uniquely in R, la, grad, lp; vary la within each rung so swaps span both signs!
      h_la[b] = -0.05 * static_cast<double>(b % 32) - 0.001 * static_cast<double>(b);
      h_lp[b] = h_la[b];
      for (std::size_t d = 0; d < D; ++d) {
        h_R[b * D + d] = static_cast<double>(b) + 0.01 * static_cast<double>(d);
        h_g[b * D + d] = -2.0 * h_R[b * D + d];
      }
    }
    DeviceBuffer<double> d_R, d_s, d_la, d_g, d_lp, d_mom;
    d_R.upload(h_R.data(), h_R.size(), ctx.stream());
    d_s.upload(h_s.data(), B, ctx.stream());
    d_la.upload(h_la.data(), B, ctx.stream());
    d_g.upload(h_g.data(), h_g.size(), ctx.stream());
    d_lp.upload(h_lp.data(), B, ctx.stream());
    d_mom.upload(h_mom.data(), h_mom.size(), ctx.stream());

    // Equal temperatures -> log_acc == 0 -> 100% acceptance!
    const auto sw_eq = detail::pt_replica_exchange_cuda<double>(
        ctx, B, D, L, eq_alphas, /*parity=*/0, /*shift_k=*/5, 12345ULL, 1ULL, d_R.data(), d_s.data(),
        d_la.data(), d_g.data(), d_lp.data(), d_mom.data());
    CHECK(sw_eq.attempted == 64 && sw_eq.accepted == 64,
          "equal-temperature PT replica exchange accepts 100% of pairs");

    // Ladder temperatures -> partial acceptance + strict 1-to-1 cache consistency:
    const auto sw_lad = detail::pt_replica_exchange_cuda<double>(
        ctx, B, D, L, ladder_alphas, /*parity=*/1, /*shift_k=*/7, 54321ULL, 2ULL, d_R.data(),
        d_s.data(), d_la.data(), d_g.data(), d_lp.data(), d_mom.data());
    CHECK(sw_lad.attempted == 32 && sw_lad.accepted > 5 && sw_lad.accepted < 32,
          "odd-parity ladder swaps achieve balanced partial acceptance");

    d_R.download(h_R.data(), h_R.size(), ctx.stream());
    d_s.download(h_s.data(), B, ctx.stream());
    d_la.download(h_la.data(), B, ctx.stream());
    d_g.download(h_g.data(), h_g.size(), ctx.stream());
    d_lp.download(h_lp.data(), B, ctx.stream());
    d_mom.download(h_mom.data(), h_mom.size(), ctx.stream());
    ctx.synchronize();

    bool cache_consistent = true;
    bool mom_finite = true;
    for (std::size_t b = 0; b < B; ++b) {
      const std::size_t orig_b = static_cast<std::size_t>(std::llround(h_R[b * D + 0]));
      const double exp_la = -0.05 * static_cast<double>(orig_b % 32) - 0.001 * static_cast<double>(orig_b);
      if (std::abs(h_la[b] - exp_la) > 1e-12) cache_consistent = false;
      if (std::abs(h_lp[b] - h_la[b]) > 1e-12) cache_consistent = false;
      if (std::abs(h_g[b * D + 0] - (-2.0 * h_R[b * D + 0])) > 1e-12) cache_consistent = false;
      for (std::size_t d = 0; d < D; ++d) {
        if (!std::isfinite(h_mom[b * D + d])) mom_finite = false;
      }
    }
    CHECK(cache_consistent, "PT replica exchange preserves exact (R, sign, log_abs, grad_r, log_psi_prev) consistency");
    CHECK(mom_finite, "PT replica exchange produces finite resampled GHMC momentum");
  }

  // 3c. Inverse-variance stratified Born weights strictly guarantee ESS >= B / L even under extreme hot collapse!
  {
    constexpr std::size_t B = 256;
    constexpr int L = 4;
    constexpr std::size_t M = B / L;  // 64
    const double rung_alphas[L] = {2.0, 1.7, 1.445, 1.22825};

    std::vector<double> h_la(B, -2.0), h_E(B, -2.90);
    // Extreme collapse in ALL 3 hot rungs: 1 walker has log_abs = +2000 (ESS_ell -> 1.0)!
    h_la[1 * M + 3] = 2000.0;
    h_la[2 * M + 7] = 2000.0;
    h_la[3 * M + 11] = 2000.0;
    // Also add variance in cold rung energies to verify unbiased mean:
    for (std::size_t k = 0; k < M; ++k) h_E[k] = -2.90 + 0.01 * (static_cast<double>(k) - 31.5);

    DeviceBuffer<double> d_la, d_E, d_w, d_wf64;
    d_la.upload(h_la.data(), B, ctx.stream());
    d_E.upload(h_E.data(), B, ctx.stream());
    d_w.resize(B, false, ctx.stream());
    d_wf64.resize(B, false, ctx.stream());

    const auto ws = detail::compute_pt_stratified_weights_cuda<double>(
        ctx, B, L, rung_alphas, d_la.data(), d_E.data(), /*pt_logw_clip=*/0.0, d_w.data(),
        d_wf64.data());

    std::vector<double> h_w(B);
    d_wf64.download(h_w.data(), B, ctx.stream());
    ctx.synchronize();

    const double sum_w = std::accumulate(h_w.begin(), h_w.end(), 0.0);
    CHECK(ws.finite, "PT stratified weights finite under extreme hot collapse");
    CHECK(std::abs(sum_w - 1.0) < 1e-13, "PT stratified weights sum to 1.0");
    // Exact total ESS = M + 1 + 1 + 1 = 67 => ess_norm = 67 / 256 > 0.25 STRICTLY!
    CHECK(ws.ess_norm >= 1.0 / static_cast<double>(L) - 1e-12,
          "PT stratified weights strictly guarantee ESS >= B / L");
    CHECK(std::abs(ws.ess_norm - 67.0 / 256.0) < 1e-9,
          "PT stratified ESS equals exact analytic (M + 3) / B = 67/256");
    // Cold rung gets 64/67 of total weight (uniform 1/67 per cold walker!):
    CHECK(std::abs(h_w[0] - 1.0 / 67.0) < 1e-12 && std::abs(h_w[M - 1] - 1.0 / 67.0) < 1e-12,
          "cold rung walkers carry exact uniform lambda_0 / M = 1 / (M + 3)");
    CHECK(std::abs(ws.energy_is - (-2.90)) < 1e-10, "stratified Born energy exact");

    // 3e. Subsample rank fix: duplicate-free cold rung + disjoint cold OOS!
    constexpr std::size_t r = 64;
    constexpr std::size_t r_oos = 32;
    DeviceBuffer<std::size_t> d_sub(r), d_oos(r_oos);
    detail::pt_stratified_subsample_indices_cuda(ctx, B, L, r, d_wf64.data(), 99999ULL,
                                                 d_sub.data(), r_oos, d_oos.data());
    std::vector<std::size_t> h_sub(r), h_oos(r_oos);
    d_sub.download(h_sub.data(), r, ctx.stream());
    d_oos.download(h_oos.data(), r_oos, ctx.stream());
    ctx.synchronize();

    // First r_cold = 32 indices MUST be strictly unique in [0, 64), next 32 in [64, 256):
    std::set<std::size_t> cold_set;
    bool hot_range_ok = true;
    for (std::size_t i = 0; i < 32; ++i) {
      CHECK(h_sub[i] < M, "cold subsample index lies in [0, M)");
      cold_set.insert(h_sub[i]);
    }
    for (std::size_t i = 32; i < r; ++i) {
      if (h_sub[i] < M || h_sub[i] >= B) hot_range_ok = false;
    }
    CHECK(cold_set.size() == 32, "cold-rung subsample indices are 100% duplicate-free (full rank!)");
    CHECK(hot_range_ok, "hot-rung subsample indices lie in [M, B)");

    // First 16 OOS indices MUST be unique in [0, M) AND 100% disjoint from cold_set!
    std::set<std::size_t> oos_cold_set;
    bool oos_disjoint = true;
    for (std::size_t i = 0; i < 16; ++i) {
      CHECK(h_oos[i] < M, "cold OOS index lies in [0, M)");
      if (cold_set.count(h_oos[i]) > 0) oos_disjoint = false;
      oos_cold_set.insert(h_oos[i]);
    }
    CHECK(oos_cold_set.size() == 16 && oos_disjoint,
          "cold-rung OOS indices are 100% unique & disjoint from training subsample");
  }

  // 3d. Unbiased Born energy on He atom with GpuTrainer (PT-Tempering vs exact Born):
  {
    auto cfg = fopt::presets::make_atom("He");
    cfg.batch_size = 256;
    cfg.network.network_type = "ferminet";
    cfg.network.determinants = 2;
    cfg.network.ferminet.hidden_dims = {{16, 4}};
    cfg.pretrain.iterations = 100;
    cfg.mcmc.burn_in = 20;
    cfg.mcmc.steps = 5;
    cfg.optim.optimizer = "ekspring";
    cfg.optim.iterations = 40;
    cfg.optim.ekspring.subsample_size = 64;
    cfg.optim.round2.pt_rungs = 4;
    cfg.optim.round2.pt_gamma_init = 0.85;
    cfg.optim.round2.pt_anneal_frac = 1.0;
    cfg.sync_subconfigs();
    cfg.validate();

    GpuTrainerOptions opts{};
    opts.device_id = gpu_id;
    opts.seed = 2026;
    opts.verbose = false;
    opts.write_outputs = false;

    GpuTrainer<double> tr(cfg, opts);
    tr.initialize();
    tr.pretrain(100);
    tr.burn_in(20);
    const auto hist = tr.run(35);
    CHECK(hist.size() == 35, "He PT-Tempering ran 35 steps");
    for (const auto& s : hist) {
      CHECK(s.finite && std::isfinite(s.energy), "He PT-Tempering step finite");
    }
    const auto& lt = tr.landscape_telemetry();
    CHECK(lt.pt_total_swaps_attempted > 0 && lt.pt_total_swaps_accepted > 0,
          "He PT-Tempering accepted replica swaps with zero extra log_psi");
    CHECK(lt.last_is_ess_norm >= 0.25 - 1e-6, "He PT-Tempering maintains ESS >= 1/L strictly");
    const auto [e_pt, v_pt] = tr.evaluate_energy();
    // Cross-check against exact unweighted Born (pt_rungs=0) on the EXACT SAME trained parameters:
    const auto trained_params = tr.download_params();
    auto cfg_ref = cfg;
    cfg_ref.optim.round2.pt_rungs = 0;
    cfg_ref.sync_subconfigs();
    GpuTrainer<double> tr_ref(cfg_ref, opts);
    tr_ref.initialize();
    tr_ref.upload_params(trained_params.data(), trained_params.size());
    tr_ref.burn_in(40);
    const auto [e_born, v_born] = tr_ref.evaluate_energy();
    std::printf("    He PT-Tempering e_pt = %.5f (var=%.4f, ess=%.3f, swaps=%lld/%lld) vs exact Born e_born = %.5f (var=%.4f)\n",
                e_pt, v_pt, lt.last_is_ess_norm, static_cast<long long>(lt.pt_total_swaps_accepted),
                static_cast<long long>(lt.pt_total_swaps_attempted), e_born, v_born);
    CHECK(std::isfinite(e_pt) && std::isfinite(v_pt) && e_pt < -2.3 && e_pt > -3.1,
          "He PT-Tempering evaluate_energy() returns valid physical Born energy");
    const double se_comb = std::sqrt(std::max(v_pt, 1e-6) / (256.0 * lt.last_is_ess_norm) +
                                     std::max(v_born, 1e-6) / 256.0);
    CHECK(std::abs(e_pt - e_born) < std::max(4.0 * se_comb, 0.15),
          "He PT-Tempering stratified Born energy matches exact unweighted Born within 4*SE");
  }
}

// -----------------------------------------------------------------------------
// Test 4: #R3 Two-Way Dual-EMA Damping + Directional-SNR Trust Region + Combined Smoke
// -----------------------------------------------------------------------------
void test_r3_two_way_damping_and_snr_tr(int gpu_id) {
  std::printf("[round2-4] #R3 Two-Way Damping, Directional-SNR TR & combined #R1+#R2+#R3 smoke...\n");

  // 4a. Two-way dual-EMA damping: spike-and-relax + 100x variance decay below lambda_0:
  {
    fopt::Round2OptConfig r2{};
    r2.two_way_damping = true;
    r2.damping_min = 1.0e-4;
    r2.damping_max = 5.0e-2;
    r2.snr_warmup_steps = 5;
    fopt::Round2AdaptiveState st{};

    const double lam0 = 1.0e-3;
    double lam_warm = lam0;
    for (int i = 0; i < 10; ++i) {
      lam_warm = eval_two_way_damping_host(lam0, 1.0, r2, st);
    }
    CHECK(std::abs(lam_warm - lam0) < 1e-6, "constant variance keeps two-way damping == lam0");

    // Transient 50x spike -> immediately brakes above lam0:
    const double lam_spike = eval_two_way_damping_host(lam0, 50.0, r2, st);
    CHECK(lam_spike > 2.5 * lam0 && st.last_r_spike > 3.0,
          "transient variance spike immediately increases two-way damping");

    // Relax back to Var = 1.0 over 100 steps -> damping relaxes back to ~lam0 (NO permanent ratchet!):
    double lam_relaxed = lam_spike;
    for (int i = 0; i < 120; ++i) {
      lam_relaxed = eval_two_way_damping_host(lam0, 1.0, r2, st);
    }
    CHECK(lam_relaxed < 1.3 * lam0, "two-way damping relaxes cleanly after transient spike");

    // 100x progress decay (Var = 0.01) -> unlocks sharper damping BELOW lam0!
    double lam_prog = lam_relaxed;
    for (int i = 0; i < 500; ++i) {
      lam_prog = eval_two_way_damping_host(lam0, 0.01, r2, st);
    }
    CHECK(lam_prog < 0.35 * lam0 && lam_prog >= r2.damping_min,
          "100x variance decay relaxes two-way damping cleanly below lam0");
  }

  // 4b. Directional-SNR trust region: aligned expansion, orthogonal/OOS/spike contraction & polish cap:
  {
    fopt::Round2OptConfig r2{};
    r2.snr_trust_region = true;
    r2.nc_min = 2.0e-4;
    r2.nc_max = 4.0e-3;
    r2.snr_c_lo = 0.05;
    r2.snr_c_hi = 0.60;
    r2.snr_oos_cap = 2.0;
    r2.snr_polish_frac = 0.20;
    r2.total_iterations = 100;
    fopt::Round2AdaptiveState st{};

    const double nc0 = eval_snr_trust_region_nc_host(0, 1.0e-3, r2, st);
    CHECK(std::abs(nc0 - 1.0e-3) < 1e-12, "initial SNR nc starts at base_nc");

    // Aligned coherent steps (cos = 0.8) -> expands smoothly toward nc_max:
    for (int s = 1; s <= 40; ++s) {
      update_snr_trust_region_host(0.80, 1.0, 1.0, r2, st);
    }
    const double nc_hi = eval_snr_trust_region_nc_host(40, 1.0e-3, r2, st);
    CHECK(nc_hi > 3.0e-3 && nc_hi <= r2.nc_max, "aligned steps expand nc_t toward nc_max");

    // High OOS distortion spike (kappa_oos = 3.0 > 2.0) -> immediate 0.85x contraction:
    update_snr_trust_region_host(0.80, 3.0, 1.0, r2, st);
    const double nc_oos = eval_snr_trust_region_nc_host(41, 1.0e-3, r2, st);
    CHECK(std::abs(nc_oos - 0.85 * nc_hi) < 1e-12,
          "OOS distortion spike contracts nc_t by exact 0.85x");

    // Variance spike (r_spike = 2.0 > 1.5) -> immediate 0.85x contraction:
    update_snr_trust_region_host(0.80, 1.0, 2.0, r2, st);
    const double nc_vsp = eval_snr_trust_region_nc_host(42, 1.0e-3, r2, st);
    CHECK(std::abs(nc_vsp - 0.85 * nc_oos) < 1e-12,
          "variance spike contracts nc_t by exact 0.85x");

    // Final polish window cosine cap -> caps smoothly down to nc_min at step == T:
    const double nc_pol_mid = eval_snr_trust_region_nc_host(90, 1.0e-3, r2, st);
    const double nc_pol_end = eval_snr_trust_region_nc_host(100, 1.0e-3, r2, st);
    CHECK(nc_pol_mid < nc_hi && std::abs(nc_pol_end - r2.nc_min) < 1e-12,
          "final snr_polish_frac cosine cap decays nc_t smoothly to nc_min");

    // Orthogonal noisy steps (cos = 0.0) -> contracts smoothly toward nc_min:
    for (int s = 0; s < 80; ++s) {
      update_snr_trust_region_host(0.0, 1.0, 1.0, r2, st);
    }
    const double nc_low = eval_snr_trust_region_nc_host(50, 1.0e-3, r2, st);
    CHECK(nc_low < 4.0e-4 && nc_low >= r2.nc_min, "orthogonal noisy steps contract nc_t toward nc_min");
  }

  // 4c. End-to-end combined #R1 + #R2 + #R3 + Homotopy + PS-Clip smoke on `ekspring` AND `adam_ekspring`:
  for (const std::string& opt_name : {std::string("ekspring"), std::string("adam_ekspring")}) {
    auto cfg = fopt::presets::make_atom("He");
    cfg.batch_size = 64;
    cfg.network.network_type = "ferminet";
    cfg.network.determinants = 2;
    cfg.network.ferminet.hidden_dims = {{16, 4}};
    cfg.pretrain.iterations = 0;
    cfg.mcmc.burn_in = 5;
    cfg.mcmc.steps = 3;
    cfg.mcmc.kernel = "unr_ghmc";
    cfg.optim.optimizer = opt_name;
    cfg.optim.iterations = 15;
    cfg.optim.lr.rate = 0.05;
    cfg.optim.ekspring.subsample_size = 32;
    cfg.optim.ekspring.use_oos_trust_region = true;
    cfg.optim.ekspring.oos_subsample_size = 16;
    cfg.optim.ekspring.use_geodesic = false;
    cfg.optim.landscape.homotopy = true;
    cfg.optim.landscape.homotopy_frac = 0.4;
    cfg.optim.landscape.vee_scale_init = 1.2;
    cfg.optim.landscape.vee_soft_eps_init = 0.2;
    if (opt_name == "ekspring") {
      cfg.optim.robust.ps_clip = true;
    }
    cfg.optim.round2.history_len = 4;
    cfg.optim.round2.history_gamma = 0.80;
    cfg.optim.round2.history_sigma_fs = 0.12;
    cfg.optim.round2.gauge_weight = 0.5;
    cfg.optim.round2.pt_rungs = 4;
    cfg.optim.round2.pt_gamma_init = 0.88;
    cfg.optim.round2.pt_anneal_frac = 0.80;
    cfg.optim.round2.two_way_damping = true;
    cfg.optim.round2.snr_trust_region = true;
    cfg.sync_subconfigs();
    cfg.validate();

    GpuTrainerOptions opts{};
    opts.device_id = gpu_id;
    opts.seed = 31415;
    opts.verbose = false;
    opts.write_outputs = false;

    GpuTrainer<float> tr(cfg, opts);
    tr.initialize();
    tr.burn_in(5);
    const auto hist = tr.run(15);
    CHECK(hist.size() == 15, "combined #R1+#R2+#R3 smoke ran 15 steps");
    int max_slots = 0;
    bool all_finite = true;
    for (const auto& s : hist) {
      if (!s.finite || !std::isfinite(s.energy) || !std::isfinite(s.opt.damping) ||
          !std::isfinite(s.opt.norm_constraint)) {
        all_finite = false;
      }
      max_slots = std::max(max_slots, s.opt.r2_history_slots);
    }
    CHECK(all_finite, "combined #R1+#R2+#R3+Homotopy all 15 steps finite");
    CHECK(max_slots >= 2, "combined smoke accumulated multi-slot history QGT");
    CHECK(tr.landscape_telemetry().pt_total_swaps_accepted > 0,
          "combined smoke accepted PT replica swaps");
    const auto [e_fin, v_fin] = tr.evaluate_energy();
    CHECK(std::isfinite(e_fin) && std::isfinite(v_fin), "combined smoke evaluate_energy() finite");
  }
}

// -----------------------------------------------------------------------------
// Test 5: Audit-Fix Regressions (Adaptive ratchet bypass, Horizon decoupling, commit_candidate flush)
// -----------------------------------------------------------------------------
void test_r2_audit_fixes(int gpu_id) {
  std::printf("[round2-5] Audit fixes: Adaptive ratchet bypass, horizon decoupling & commit_candidate flush...\n");
  CudaContext ctx(gpu_id, 64ULL << 20);

  std::vector<ParamBlockMeta> blocks;
  {
    ParamBlockMeta b0{};
    b0.name = "dense0";
    b0.kfac_type = ParamBlockType::DenseKronecker;
    b0.offset = 0;
    b0.size = 28;
    b0.in_dim = 6;
    b0.out_dim = 4;
    b0.has_bias = true;
    b0.bias_offset = 24;
    b0.shape = {6, 4};
    blocks.push_back(b0);

    ParamBlockMeta b1{};
    b1.name = "diag1";
    b1.kfac_type = ParamBlockType::Diagonal;
    b1.offset = 28;
    b1.size = 8;
    b1.in_dim = 8;
    b1.out_dim = 1;
    b1.shape = {8};
    blocks.push_back(b1);
  }
  constexpr std::size_t P = 36;
  constexpr std::size_t r = 16;
  constexpr std::size_t B_kfac = 32;

  std::mt19937_64 rng(987654ULL);
  std::normal_distribution<double> nd(0.0, 1.0);
  std::vector<double> h_O(r * P), h_g(P), h_A(49, 0.0), h_G(16, 0.0), h_D(8, 0.5), p0(P, 0.1);
  for (double& x : h_O) x = nd(rng);
  for (double& x : h_g) x = 0.05 * nd(rng);
  for (std::size_t i = 0; i < 7; ++i) h_A[i * 7 + i] = 1.0;
  for (std::size_t i = 0; i < 4; ++i) h_G[i * 4 + i] = 1.0;

  DeviceBuffer<double> d_p, d_O, d_g, d_A, d_G, d_D, d_delta;
  d_p.upload(p0.data(), P, ctx.stream());
  d_O.upload(h_O.data(), h_O.size(), ctx.stream());
  d_g.upload(h_g.data(), h_g.size(), ctx.stream());
  d_A.upload(h_A.data(), h_A.size(), ctx.stream());
  d_G.upload(h_G.data(), h_G.size(), ctx.stream());
  d_D.upload(h_D.data(), h_D.size(), ctx.stream());
  d_delta.resize(P, true, ctx.stream());

  std::vector<GpuKfacBlockInput<double>> kin(2);
  kin[0].d_A = d_A.data(); kin[0].d_G = d_G.data(); kin[0].batch_scale = 1.0;
  kin[1].d_diag = d_D.data(); kin[1].batch_scale = 1.0;

  // Fix 1: Default DampingMode::Adaptive + two_way_damping=true MUST bypass one-way ratchet!
  {
    fopt::EkSpringConfig c{};
    c.damping.mode = fopt::DampingMode::Adaptive;
    c.damping.damping = 1.0e-3;
    c.damping.damping_min = 5.0e-4;
    c.damping.damping_max = 1.0;
    c.damping.damping_decay = 0.0;
    c.cov_update_every = 1000;
    c.eig_update_every = 1000;
    c.use_oos_trust_region = false;
    c.use_geodesic = false;
    c.round2.two_way_damping = true;
    c.round2.damping_min = 1.0e-4;
    c.round2.damping_max = 5.0e-2;
    c.round2.snr_warmup_steps = 5;

    GpuEkSpringOptimizer<double> opt(c, blocks, P, &ctx, d_p.data());
    auto run_var = [&](double v) {
      return opt.step_from_subsample(ctx, d_p.data(), d_g.data(), d_O.matrix_view(r, P), kin,
                                     B_kfac, -2.5, v);
    };

    // Warmup at var=1.0:
    double lam_base = 0.0;
    for (int i = 0; i < 8; ++i) lam_base = run_var(1.0).damping;
    CHECK(std::abs(lam_base - 1.0e-3) < 1e-5,
          "Adaptive + two_way_damping baseline damping == 1e-3");

    // Dip to var=0.2 (would permanently trap old one-way ref_energy_var ratchet at 0.2!), then spike to 20.0:
    // Analytically: v_fast ~ 0.365 -> 2.33, v_slow ~ 0.888 -> 1.08 => r_spike ~ 2.16, lam_spike ~ 1.78e-3.
    // Old buggy double-counted Adaptive ratchet would blow up by sqrt(20/0.2)=10x to ~1.78e-2!
    for (int i = 0; i < 15; ++i) (void)run_var(0.2);
    const double lam_spike = run_var(20.0).damping;
    CHECK(lam_spike > 1.5e-3 && lam_spike < 3.0e-3,
          "Adaptive + two_way_damping brakes cleanly (~1.78e-3) without double-counting Adaptive ratchet");

    // Return to var=1.0 -> MUST relax back cleanly to ~1e-3 (old ratchet would stay >= sqrt(5)*1e-3 = 2.24e-3!):
    double lam_relaxed = lam_spike;
    for (int i = 0; i < 120; ++i) lam_relaxed = run_var(1.0).damping;
    CHECK(lam_relaxed < 1.25e-3,
          "Adaptive + two_way_damping relaxes cleanly back to ~1e-3 (zero permanent one-way ratchet!)");
    CHECK(opt.current_base_damping(1.0) < 1.25e-3,
          "current_base_damping() also bypasses Adaptive one-way ratchet");

    // Steady 100x decay (var=0.01) -> drops cleanly BELOW cfg.damping.damping_min (5e-4) toward 1e-4:
    double lam_prog = lam_relaxed;
    for (int i = 0; i < 350; ++i) lam_prog = run_var(0.01).damping;
    CHECK(lam_prog < 3.8e-4 && lam_prog >= 1.0e-4,
          "Adaptive + two_way_damping unlocks sharper damping below cfg.damping.damping_min toward round2.damping_min");
  }

  // Fix 2: Horizon decoupling between `robust.total_iterations` and `round2.total_iterations`:
  {
    fopt::EkSpringConfig c{};
    c.robust.total_iterations = 500;
    c.round2.total_iterations = 200;
    GpuEkSpringOptimizer<double> opt(c, blocks, P, &ctx, d_p.data());
    opt.set_total_iterations(900);
    CHECK(opt.config().robust.total_iterations == 900 &&
              opt.config().round2.total_iterations == 200,
          "set_total_iterations() does not clobber round2.total_iterations");
    opt.set_round2_total_iterations(350);
    CHECK(opt.config().robust.total_iterations == 900 &&
              opt.config().round2.total_iterations == 350,
          "set_round2_total_iterations() does not clobber robust.total_iterations");

    fopt::SpringConfig sc{};
    sc.robust.total_iterations = 500;
    sc.round2.total_iterations = 200;
    GpuSpringOptimizer<double> sopt(sc, blocks);
    sopt.set_total_iterations(900);
    CHECK(sopt.config().robust.total_iterations == 900 &&
              sopt.config().round2.total_iterations == 200,
          "GpuSpringOptimizer::set_total_iterations() preserves round2.total_iterations");
    sopt.set_round2_total_iterations(350);
    CHECK(sopt.config().robust.total_iterations == 900 &&
              sopt.config().round2.total_iterations == 350,
          "GpuSpringOptimizer::set_round2_total_iterations() preserves robust.total_iterations");
  }

  // Fix 3: `commit_candidate()` flushes history ring buffer & resets `cos_initialized` on velocity zero:
  {
    fopt::EkSpringConfig c{};
    c.cov_update_every = 100;
    c.eig_update_every = 100;
    c.use_oos_trust_region = false;
    c.use_geodesic = false;
    c.round2.history_len = 4;
    c.round2.snr_trust_region = true;

    GpuEkSpringOptimizer<double> opt(c, blocks, P, &ctx, d_p.data());
    d_p.upload(p0.data(), P, ctx.stream());
    opt.step_from_subsample(ctx, d_p.data(), d_g.data(), d_O.matrix_view(r, P), kin, B_kfac, -2.5, 0.1);
    opt.step_from_subsample(ctx, d_p.data(), d_g.data(), d_O.matrix_view(r, P), kin, B_kfac, -2.5, 0.1);
    CHECK(opt.history_slot_count() == 2, "2 committed steps populate 2 history slots before commit_candidate");
    CHECK(opt.round2_state().cos_initialized, "step 1 initializes directional-SNR cos_ema");

    opt.commit_candidate(ctx, d_p.data(), d_delta.data(), nullptr, /*velocity_damp_if_null=*/0.0, true);
    CHECK(opt.history_slot_count() == 0,
          "commit_candidate() flushes history ring buffer to avoid stale pre-CS/SLM rows");
    CHECK(!opt.round2_state().cos_initialized && opt.round2_state().cos_ema == 0.0,
          "commit_candidate() resets cos_initialized & cos_ema when velocity is zeroed");

    // Regression: stepping again immediately after flush_history() / commit_candidate() must NOT
    // access empty `hist_slot_fs_` out of bounds and must cleanly repopulate history slots
    // (note: step t=4 triggers cold-start eig refresh + flush_history(), then t=5,6 grow to 3 slots):
    const auto st_post1 = opt.step_from_subsample(
        ctx, d_p.data(), d_g.data(), d_O.matrix_view(r, P), kin, B_kfac, -2.5, 0.1);
    const auto st_post2 = opt.step_from_subsample(
        ctx, d_p.data(), d_g.data(), d_O.matrix_view(r, P), kin, B_kfac, -2.5, 0.1);
    const auto st_post3 = opt.step_from_subsample(
        ctx, d_p.data(), d_g.data(), d_O.matrix_view(r, P), kin, B_kfac, -2.5, 0.1);
    CHECK(std::isfinite(st_post1.step_norm) && std::isfinite(st_post2.step_norm) &&
              std::isfinite(st_post3.step_norm) && opt.history_slot_count() >= 2,
          "post-flush_history steps stay finite and repopulate history ring safely");
  }

  // Fix 4: Standalone negative/NaN round2 trigger fields must not bypass validate():
  {
    auto bad_h = fopt::presets::make_atom("He");
    bad_h.optim.round2.history_len = -2;
    bool threw_h = false;
    try { bad_h.validate(); } catch (const std::invalid_argument&) { threw_h = true; }
    CHECK(threw_h, "validate() rejects standalone negative optim.round2.history_len");

    auto bad_pt = fopt::presets::make_atom("He");
    bad_pt.optim.round2.pt_rungs = -1;
    bool threw_pt = false;
    try { bad_pt.validate(); } catch (const std::invalid_argument&) { threw_pt = true; }
    CHECK(threw_pt, "validate() rejects standalone negative optim.round2.pt_rungs");

    auto bad_gw = fopt::presets::make_atom("He");
    bad_gw.optim.round2.gauge_weight = std::numeric_limits<double>::quiet_NaN();
    bool threw_gw = false;
    try { bad_gw.validate(); } catch (const std::invalid_argument&) { threw_gw = true; }
    CHECK(threw_gw, "validate() rejects standalone NaN optim.round2.gauge_weight");

    // zora_so with network.spinor == false must still reject round2:
    auto bad_so = fopt::presets::make_atom("He");
    bad_so.system.relativistic.hamiltonian = "zora_so";
    bad_so.optim.optimizer = "spring";
    bad_so.optim.round2.two_way_damping = true;
    bool threw_so = false;
    try { bad_so.validate(); } catch (const std::invalid_argument&) { threw_so = true; }
    CHECK(threw_so, "validate() rejects optim.round2 under zora_so spinor Hamiltonian");
  }
}

}  // namespace

int main() {
  if (ferminet::cuda::device_count() <= 0) {
    std::puts("SKIP: no CUDA GPU");
    return 0;
  }
  const int gpu_id = pick_gpu_id();
  std::printf("=== Running Round-2 CUDA Optimizer Breakthrough Tests (GPU %d) ===\n", gpu_id);
  test_round2_config_and_validation();
  test_r1_history_and_gauge_lock(gpu_id);
  test_r2_pt_tempering(gpu_id);
  test_r3_two_way_damping_and_snr_tr(gpu_id);
  test_r2_audit_fixes(gpu_id);

  if (g_fail == 0) {
    std::printf("=== ALL ROUND-2 OPTIMIZER TESTS PASSED ===\n");
    return 0;
  }
  std::fprintf(stderr, "=== ROUND-2 OPTIMIZER TESTS FAILED (%d failures) ===\n", g_fail);
  return 1;
}
