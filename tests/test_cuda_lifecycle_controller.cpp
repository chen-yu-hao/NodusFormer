// Comprehensive unit & GPU integration tests for Full-Lifecycle Auto-Phase EK-SPRING
// (`optim.optimizer = "lifecycle_ekspring"` / `optim.lifecycle.enabled = true`).

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "ferminet/cuda/buffer.hpp"
#include "ferminet/cuda/opt.hpp"
#include "ferminet/cuda/runtime.hpp"
#include "ferminet/cuda/trainer.hpp"
#include "ferminet/opt/checkpoint.hpp"
#include "ferminet/opt/config.hpp"
#include "ferminet/opt/lifecycle_controller.hpp"

namespace {

using namespace ferminet;
using namespace ferminet::cuda;
using namespace ferminet::cuda::opt;
namespace fopt = ferminet::opt;
namespace fs = std::filesystem;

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
// Test 3: #R3 hold_rprog_unity & GpuEkSpringOptimizer runtime lifecycle overrides
// -----------------------------------------------------------------------------
void test_r3_safe_hold_and_optimizer_overrides(int gpu_id) {
  std::printf("[lifecycle-3] #R3 hold_rprog_unity & GpuEkSpringOptimizer runtime overrides...\n");

  // 3a. Pure host #R3 hold_rprog_unity (eliminates Phase 4B Homotopy+#R3 collapse bug!):
  {
    fopt::Round2OptConfig r2{};
    r2.two_way_damping = true;
    r2.damping_min = 1.5e-4;
    r2.damping_max = 5.0e-2;
    r2.snr_warmup_steps = 5;
    fopt::Round2AdaptiveState st{};

    const double base_lam = 1.0e-3;
    // Start at huge homotopy variance 1000 Ha^2, then fall 50x to 20 Ha^2:
    for (int i = 0; i < 10; ++i) {
      const double l = eval_two_way_damping_host(base_lam, 1000.0, r2, st, /*hold_rprog_unity=*/true);
      CHECK(l >= base_lam - 1e-15, "hold_rprog_unity never drops damping below base_damping");
    }
    for (int i = 0; i < 600; ++i) {
      const double l = eval_two_way_damping_host(base_lam, 20.0, r2, st, /*hold_rprog_unity=*/true);
      CHECK(std::abs(st.last_r_prog - 1.0) < 1e-15, "hold_rprog_unity forces r_prog == 1.0");
      CHECK(st.last_r_spike >= 1.0 - 1e-15, "hold_rprog_unity floors r_spike >= 1.0");
      CHECK(l >= base_lam - 1e-15 && l <= base_lam + 1e-12,
            "hold_rprog_unity prevents damping collapse across 50x homotopy variance drop");
    }
    // Inject a 20x variance spike once settled -> MUST still brake upward!
    const double l_spike = eval_two_way_damping_host(base_lam, 400.0, r2, st, /*hold_rprog_unity=*/true);
    CHECK(l_spike > 1.5 * base_lam, "hold_rprog_unity still brakes upward on variance spikes");
  }

  // 3b. GPU GpuEkSpringOptimizer dynamic overrides: flush on history toggle, alpha/nc/polish control:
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

  std::mt19937_64 rng(20261214ULL);
  std::normal_distribution<double> nd(0.0, 1.0);
  std::vector<double> h_O(r * P), h_g(P), h_A(49, 0.0), h_G(16, 0.0), h_D(8, 0.5), p0(P, 0.1);
  for (double& x : h_O) x = nd(rng);
  for (double& x : h_g) x = 0.05 * nd(rng);
  for (std::size_t i = 0; i < 7; ++i) h_A[i * 7 + i] = 1.0;
  for (std::size_t i = 0; i < 4; ++i) h_G[i * 4 + i] = 1.0;

  DeviceBuffer<double> d_p, d_O, d_g, d_A, d_G, d_D;
  d_p.upload(p0.data(), P, ctx.stream());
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

  fopt::EkSpringConfig c{};
  c.cov_update_every = 100;
  c.eig_update_every = 100;
  c.use_oos_trust_region = false;
  c.use_geodesic = false;
  c.damping.mode = fopt::DampingMode::Adaptive;
  c.damping.damping = 1.0e-3;
  c.norm_anneal = {1.0e-3, 1.0e-3, 0};

  GpuEkSpringOptimizer<double> opt(c, blocks, P, &ctx, d_p.data());

  // ESCAPE overrides: Path 2A, hold_rprog_unity=true, nc=1e-3
  opt.set_lifecycle_overrides(
      /*active=*/true, /*use_history=*/false, 0, 0.20, 0.0, true, true, true, 3e-4, false,
      1e-3, 1e-3, false, 0.0);
  const auto st_esc = opt.step_from_subsample(
      ctx, d_p.data(), d_g.data(), d_O.matrix_view(r, P), kin, 32, -2.0, 5.0);
  CHECK(st_esc.r2_history_slots == 0 && std::abs(st_esc.alpha - 0.20) < 1e-12 &&
            std::abs(st_esc.norm_constraint - 1e-3) < 1e-12 && st_esc.damping >= 1e-3 - 1e-12,
        "ESCAPE overrides enforce Path 2A, alpha=0.20, nc=1e-3, damping >= base");

  // Toggle use_history OFF -> ON (STEADY_HISTORY): builds history slots & ramps alpha!
  // Note: t=2 triggers cold-start logarithmic eigenbasis refresh (which flushes history);
  // t=3 accumulates slot 2 cleanly!
  opt.set_lifecycle_overrides(
      /*active=*/true, /*use_history=*/true, 4, 0.35, 1.0, true, true, false, 1.5e-4, true,
      2e-4, 2e-3, false, 0.0);
  CHECK(opt.history_slot_count() == 0, "history starts empty on off->on toggle");
  (void)opt.step_from_subsample(ctx, d_p.data(), d_g.data(), d_O.matrix_view(r, P), kin, 32, -2.0, 0.1);
  (void)opt.step_from_subsample(ctx, d_p.data(), d_g.data(), d_O.matrix_view(r, P), kin, 32, -2.0, 0.1);
  const auto st_std = opt.step_from_subsample(
      ctx, d_p.data(), d_g.data(), d_O.matrix_view(r, P), kin, 32, -2.0, 0.1);
  CHECK(st_std.r2_history_slots == 2 && std::abs(st_std.alpha - 0.35) < 1e-12,
        "STEADY overrides populate #R1 history slots and use ramped alpha_eff");

  // Toggle use_history ON -> OFF (downshift): MUST flush history immediately!
  opt.set_lifecycle_overrides(
      /*active=*/true, /*use_history=*/false, 0, 0.20, 0.0, true, true, false, 3e-4, true,
      2e-4, 2.5e-3, false, 0.0);
  CHECK(opt.history_slot_count() == 0, "on->off toggle immediately flushes #R1 history ring buffer");

  // POLISH end (polish_progress = 1.0): nc_t MUST be capped cleanly at nc_min = 2e-4!
  opt.set_lifecycle_overrides(
      /*active=*/true, /*use_history=*/true, 4, 0.45, 1.0, true, true, false, 1.5e-4, true,
      2e-4, 2e-3, /*in_polish=*/true, /*polish_progress=*/1.0, 5.0e-2, 0.80, 0.12, 8.0, 6.0,
      /*lr_mult=*/0.25);
  const auto st_pol = opt.step_from_subsample(
      ctx, d_p.data(), d_g.data(), d_O.matrix_view(r, P), kin, 32, -2.0, 0.05);
  CHECK(std::abs(st_pol.norm_constraint - 2e-4) < 1e-12,
        "POLISH at progress=1.0 caps nc_t cleanly to nc_min = 2e-4");

  // 3c. Real GPU test: POLISH lr_mult scales step_norm & actual parameter delta linearly
  //     when trust region nc_t is non-binding (small-gradient converged regime)!
  {
    std::vector<double> h_g_small(P);
    for (std::size_t i = 0; i < P; ++i) h_g_small[i] = 1.0e-4 * h_g[i];
    DeviceBuffer<double> d_g_small;
    d_g_small.upload(h_g_small.data(), P, ctx.stream());

    fopt::EkSpringConfig c_nb = c;
    c_nb.lr.rate = 0.01;
    c_nb.lr.delay = 1.0e9;
    c_nb.lr.decay = 0.0;
    c_nb.norm_anneal = {2.0e-4, 2.0e-4, 0};

    auto run_small_grad_step = [&](bool lc_active, double progress, double lr_mult,
                                   double& out_eff_lr_before, double& out_param_delta_norm) {
      DeviceBuffer<double> d_p_local;
      d_p_local.upload(p0.data(), P, ctx.stream());
      GpuEkSpringOptimizer<double> opt_local(c_nb, blocks, P, &ctx, d_p_local.data());
      if (lc_active) {
        opt_local.set_lifecycle_overrides(
            /*active=*/true, /*use_history=*/true, 4, 0.45, 1.0, false, true, false, 1.5e-4, true,
            2.0e-4, 2.0e-3, /*in_polish=*/true, progress, 5.0e-2, 0.80, 0.12, 8.0, 6.0, lr_mult);
      }
      out_eff_lr_before = opt_local.current_effective_lr();
      const auto st = opt_local.step_from_subsample(
          ctx, d_p_local.data(), d_g_small.data(), d_O.matrix_view(r, P), kin, 32, -2.0, 0.05);
      std::vector<double> p_after(P, 0.0);
      d_p_local.download(p_after.data(), P, ctx.stream());
      ctx.synchronize();
      double d2 = 0.0;
      for (std::size_t i = 0; i < P; ++i) {
        const double diff = p_after[i] - p0[i];
        d2 += diff * diff;
      }
      out_param_delta_norm = std::sqrt(d2);
      return st;
    };

    double lr_off = 0.0, dp_off = 0.0;
    double lr_100 = 0.0, dp_100 = 0.0;
    double lr_0625 = 0.0, dp_0625 = 0.0;
    double lr_025 = 0.0, dp_025 = 0.0;
    const auto st_off = run_small_grad_step(false, 0.0, 1.0, lr_off, dp_off);
    const auto st_100 = run_small_grad_step(true, 0.0, 1.0, lr_100, dp_100);
    const auto st_0625 = run_small_grad_step(true, 0.5, 0.625, lr_0625, dp_0625);
    const auto st_025 = run_small_grad_step(true, 1.0, 0.25, lr_025, dp_025);

    CHECK(std::abs(st_100.trust_scale - 1.0) < 1e-12 &&
              std::abs(st_0625.trust_scale - 1.0) < 1e-12 &&
              std::abs(st_025.trust_scale - 1.0) < 1e-12,
          "small-gradient POLISH test operates strictly in non-binding nc_t regime (trust_scale == 1.0)");
    CHECK(st_100.step_norm > 0.0 && dp_100 > 0.0,
          "non-binding small-gradient POLISH step is strictly nonzero");
    CHECK(std::abs(lr_off - 0.01) < 1e-12 && std::abs(st_off.learning_rate - 0.01) < 1e-12 &&
              std::abs(lr_100 - 0.01) < 1e-12 && std::abs(st_100.learning_rate - 0.01) < 1e-12 &&
              std::abs(lr_0625 - 0.00625) < 1e-12 &&
              std::abs(st_0625.learning_rate - 0.00625) < 1e-12 &&
              std::abs(lr_025 - 0.0025) < 1e-12 &&
              std::abs(st_025.learning_rate - 0.0025) < 1e-12,
          "POLISH lr_mult scales current_effective_lr() and OptimizerStepStats::learning_rate exactly");
    CHECK(std::abs((st_0625.step_norm / st_100.step_norm) - 0.625) < 1e-10 &&
              std::abs((st_025.step_norm / st_100.step_norm) - 0.25) < 1e-10,
          "non-binding step_from_subsample step_norm scales linearly by lr_mult (0.625 / 0.25)");
    CHECK(std::abs((dp_0625 / dp_100) - 0.625) < 1e-10 &&
              std::abs((dp_025 / dp_100) - 0.25) < 1e-10,
          "non-binding GPU parameter update norm ||dtheta||_2 scales linearly by lr_mult (0.625 / 0.25)");
  }
}

// -----------------------------------------------------------------------------
// Test 4: Real GPU GpuTrainer end-to-end integration tests
// -----------------------------------------------------------------------------
fopt::FermiNetConfig make_tiny_gpu_cfg(const std::string& atom_sym, int iters, int batch = 64) {
  auto cfg = fopt::presets::make_atom(atom_sym);
  cfg.batch_size = static_cast<std::size_t>(batch);
  cfg.network.network_type = "ferminet";
  cfg.network.determinants = 2;
  cfg.network.ferminet.hidden_dims = {{16, 4}};
  cfg.pretrain.method = "none";
  cfg.pretrain.iterations = 0;
  cfg.mcmc.burn_in = 5;
  cfg.mcmc.steps = 3;
  cfg.mcmc.kernel = "unr_ghmc";
  cfg.optim.iterations = iters;
  cfg.optim.lr.rate = 0.03;
  cfg.optim.ekspring.subsample_size = 32;
  cfg.optim.ekspring.use_oos_trust_region = true;
  cfg.optim.ekspring.oos_subsample_size = 16;
  cfg.optim.ekspring.use_geodesic = false;
  return cfg;
}

void test_gpu_e2e_lifecycle(int gpu_id) {
  std::printf("[lifecycle-4] Real GPU end-to-end tests (parity, RHF->ESC->DES->STD->POL, no-pretrain, converged ckpt, ckpt round-trip)...\n");

  GpuTrainerOptions opts{};
  opts.device_id = gpu_id;
  opts.seed = 4242;
  opts.verbose = false;
  opts.write_outputs = false;

  // 4a. Bit-for-bit default-off parity (`ekspring` with `lifecycle.enabled=false`):
  {
    auto cfg1 = make_tiny_gpu_cfg("He", 8);
    cfg1.optim.optimizer = "ekspring";
    cfg1.optim.lifecycle.enabled = false;
    cfg1.sync_subconfigs();

    auto cfg2 = make_tiny_gpu_cfg("He", 8);
    cfg2.optim.optimizer = "ekspring";
    cfg2.sync_subconfigs();

    GpuTrainer<float> t1(cfg1, opts), t2(cfg2, opts);
    t1.initialize(); t1.burn_in(5);
    t2.initialize(); t2.burn_in(5);
    const auto h1 = t1.run(8);
    const auto h2 = t2.run(8);
    const auto p1 = t1.download_params();
    const auto p2 = t2.download_params();
    double max_pdiff = 0.0;
    for (std::size_t i = 0; i < p1.size(); ++i) max_pdiff = std::max(max_pdiff, std::abs(p1[i] - p2[i]));
    CHECK(max_pdiff == 0.0 && h1.back().energy == h2.back().energy && h1.back().lifecycle_phase == -1,
          "default-off ekspring is 100% bit-for-bit unchanged");
  }

  // 4b. RHF-pretrained 6e Carbon atom -> PROBE -> ESCAPE -> DESCENT -> STEADY_HISTORY -> POLISH
  //     (uses untouched DEFAULT homotopy_max_vpe = 500.0!):
  {
    auto cfg = make_tiny_gpu_cfg("C", 60, 64);
    cfg.pretrain.method = "hf";
    cfg.pretrain.iterations = 30;
    cfg.optim.optimizer = "lifecycle_ekspring";
    // Scaled phase windows so all 5 phases execute inside a fast 60-step GPU test
    // (NOTE: intentionally NO override of homotopy_max_vpe — tests real 6e RHF under default 500.0!):
    cfg.optim.lifecycle.probe_steps = 4;
    cfg.optim.lifecycle.homotopy_min_electrons = 6;
    cfg.optim.lifecycle.escape_frac = 0.20;
    cfg.optim.lifecycle.escape_min_steps = 10;
    cfg.optim.lifecycle.escape_max_steps = 12;
    cfg.optim.lifecycle.min_descent_steps = 8;
    cfg.optim.lifecycle.steady_confirm_steps = 3;
    cfg.optim.lifecycle.steady_vpe_thresh = 50.0;
    cfg.optim.lifecycle.steady_fs_thresh = 0.5;
    cfg.optim.lifecycle.steady_vpe_ratio_min = 0.0;  // tiny 60-step test has rapid variance drop
    cfg.optim.lifecycle.probe_steady_fs_thresh = 1e-4;  // force probe not to skip to steady directly
    cfg.optim.lifecycle.steady_cos_max = 1.0;
    cfg.optim.lifecycle.steady_min_remaining_steps = 10;
    cfg.optim.lifecycle.alpha_ramp_steps = 10;
    cfg.optim.lifecycle.polish_frac = 0.15;
    cfg.optim.lifecycle.polish_min_steps = 8;
    cfg.sync_subconfigs();
    cfg.validate();

    GpuTrainer<float> tr(cfg, opts);
    tr.initialize();
    tr.pretrain(30);
    tr.burn_in(5);

    bool saw_probe = false, saw_escape = false, saw_descent = false, saw_steady = false, saw_polish = false;
    bool all_finite = true;
    bool exact_eval_ok = true;
    const fs::path esc_ckpt_dir = fs::temp_directory_path() / "ferminet_test_lifecycle_esc_ckpt";
    std::error_code esc_ec;
    fs::remove_all(esc_ckpt_dir, esc_ec);
    std::string esc_ckpt_path;
    double esc_vee_saved = 1.0;
    for (int s = 0; s < 60; ++s) {
      const auto st = tr.step();
      if (!st.finite || !std::isfinite(st.energy)) all_finite = false;
      if (st.lifecycle_phase == static_cast<int>(fopt::LifecyclePhase::Probe)) saw_probe = true;
      if (st.lifecycle_phase == static_cast<int>(fopt::LifecyclePhase::Escape)) {
        saw_escape = true;
        if (s == 6) {
          // Verify evaluate_energy() always evaluates exact Hamiltonian (1.0, 0.0) & restores cleanly:
          const auto [e_ex, v_ex] = tr.evaluate_energy();
          if (!std::isfinite(e_ex) || !std::isfinite(v_ex)) exact_eval_ok = false;
          // Also save mid-ESCAPE checkpoint to test restore syncing of ham_->vee_scale():
          esc_ckpt_path = tr.save_checkpoint(esc_ckpt_dir.string());
          esc_vee_saved = tr.lifecycle_controller().current_control().vee_scale;
        }
      }
      if (st.lifecycle_phase == static_cast<int>(fopt::LifecyclePhase::Descent)) saw_descent = true;
      if (st.lifecycle_phase == static_cast<int>(fopt::LifecyclePhase::SteadyHistory)) saw_steady = true;
      if (st.lifecycle_phase == static_cast<int>(fopt::LifecyclePhase::Polish)) saw_polish = true;
    }
    CHECK(all_finite && exact_eval_ok, "6e RHF lifecycle GPU run 100% finite + exact evaluate_energy()");
    CHECK(saw_probe && saw_escape && saw_descent && saw_steady && saw_polish,
          "6e RHF lifecycle traversed PROBE -> ESCAPE -> DESCENT -> STEADY_HISTORY -> POLISH (default homotopy_max_vpe)");
    CHECK(tr.lifecycle_phase_name() == "POLISH", "6e RHF lifecycle ends cleanly in POLISH");
    CHECK(std::abs(tr.gpu_hamiltonian().vee_scale() - 1.0) < 1e-12,
          "6e RHF lifecycle ends at exact V_ee == 1.0");
    if (!esc_ckpt_path.empty()) {
      GpuTrainer<float> tr_esc_rt(cfg, opts);
      tr_esc_rt.initialize();
      CHECK(tr_esc_rt.restore_checkpoint(esc_ckpt_path), "restored mid-ESCAPE checkpoint");
      CHECK(tr_esc_rt.lifecycle_phase_name() == "ESCAPE" &&
                std::abs(tr_esc_rt.gpu_hamiltonian().vee_scale() - esc_vee_saved) < 1e-12,
            "mid-ESCAPE restore syncs ham_->vee_scale() immediately");
    }
    fs::remove_all(esc_ckpt_dir, esc_ec);
  }

  // 4c. No-pretrain 4e Be -> skips ESCAPE -> PROBE -> DESCENT -> STEADY_HISTORY -> POLISH:
  {
    auto cfg = make_tiny_gpu_cfg("Be", 45, 64);
    cfg.optim.optimizer = "lifecycle_ekspring";
    cfg.optim.lifecycle.probe_steps = 4;
    cfg.optim.lifecycle.escape_min_steps = 6;
    cfg.optim.lifecycle.escape_max_steps = 8;
    cfg.optim.lifecycle.min_descent_steps = 8;
    cfg.optim.lifecycle.steady_confirm_steps = 3;
    cfg.optim.lifecycle.steady_vpe_thresh = 50.0;
    cfg.optim.lifecycle.steady_fs_thresh = 0.5;
    cfg.optim.lifecycle.steady_vpe_ratio_min = 0.0;  // tiny 45-step test has rapid variance drop
    cfg.optim.lifecycle.probe_steady_fs_thresh = 1e-4;
    cfg.optim.lifecycle.steady_cos_max = 1.0;
    cfg.optim.lifecycle.steady_min_remaining_steps = 8;
    cfg.optim.lifecycle.polish_min_steps = 6;
    cfg.sync_subconfigs();

    GpuTrainer<float> tr(cfg, opts);
    tr.initialize();
    tr.burn_in(5);
    const auto hist = tr.run(45);
    bool saw_escape = false, saw_descent = false, saw_steady = false, saw_polish = false;
    for (const auto& s : hist) {
      CHECK(s.finite, "4e no-pretrain step finite");
      if (s.lifecycle_phase == static_cast<int>(fopt::LifecyclePhase::Escape)) saw_escape = true;
      if (s.lifecycle_phase == static_cast<int>(fopt::LifecyclePhase::Descent)) saw_descent = true;
      if (s.lifecycle_phase == static_cast<int>(fopt::LifecyclePhase::SteadyHistory)) saw_steady = true;
      if (s.lifecycle_phase == static_cast<int>(fopt::LifecyclePhase::Polish)) saw_polish = true;
    }
    CHECK(!saw_escape && saw_descent && saw_steady && saw_polish,
          "4e no-pretrain skips ESCAPE and traverses PROBE -> DESCENT -> STEADY_HISTORY -> POLISH");
    CHECK(!tr.lifecycle_controller().current_control().use_ps_clip,
          "4e Be disables PS-Clip automatically (n_electrons=4 < ps_clip_min_electrons=6)");
  }

  // 4d. External converged ekspring checkpoint resume -> immediate STEADY -> PLATEAU_BREAK -> POLISH
  //     + mid-run lifecycle checkpoint round-trip + benchmark() zero-side-effect check!
  {
    const fs::path tmp_dir = fs::temp_directory_path() / "ferminet_test_lifecycle_ckpt";
    std::error_code ec;
    fs::remove_all(tmp_dir, ec);
    fs::create_directories(tmp_dir, ec);

    // Step 1: produce a small converged He `ekspring` checkpoint (NO lifecycle/state tensor):
    std::string ext_ckpt_path;
    {
      auto base_cfg = make_tiny_gpu_cfg("He", 20, 64);
      base_cfg.pretrain.method = "hf";
      base_cfg.pretrain.iterations = 40;
      base_cfg.optim.optimizer = "ekspring";
      base_cfg.sync_subconfigs();
      GpuTrainer<float> base_tr(base_cfg, opts);
      base_tr.initialize();
      base_tr.pretrain(40);
      base_tr.burn_in(10);
      base_tr.run(20);
      ext_ckpt_path = base_tr.save_checkpoint(tmp_dir.string());
    }

    // Step 2: restore into `lifecycle_ekspring` -> PROBE detects low VPE/FS -> immediate
    // STEADY_HISTORY -> PLATEAU_BREAK -> POLISH (never runs ESCAPE or DESCENT!):
    auto lc_cfg = make_tiny_gpu_cfg("He", 55, 64);
    lc_cfg.optim.optimizer = "lifecycle_ekspring";
    lc_cfg.optim.lifecycle.probe_steps = 4;
    lc_cfg.optim.lifecycle.steady_vpe_thresh = 2.0;        // generous for tiny 2-det He net
    lc_cfg.optim.lifecycle.probe_steady_fs_thresh = 0.20;
    lc_cfg.optim.lifecycle.min_steady_steps = 8;
    lc_cfg.optim.lifecycle.plateau_window = 5;
    lc_cfg.optim.lifecycle.plateau_z = 10.0;               // reliably triggers plateau in short test
    lc_cfg.optim.lifecycle.plateau_burst_min_steps = 12;
    lc_cfg.optim.lifecycle.plateau_burst_max_steps = 14;
    lc_cfg.optim.lifecycle.plateau_burst_frac = 0.22;
    lc_cfg.optim.lifecycle.alpha_ramp_steps = 8;
    lc_cfg.optim.lifecycle.polish_frac = 0.15;
    lc_cfg.optim.lifecycle.polish_min_steps = 8;
    lc_cfg.sync_subconfigs();

    GpuTrainer<float> tr(lc_cfg, opts);
    tr.initialize();
    CHECK(tr.restore_checkpoint(ext_ckpt_path), "restored external ekspring checkpoint into lifecycle_ekspring");
    CHECK(tr.lifecycle_phase_name() == "PROBE", "external checkpoint starts fresh in PROBE");

    // Verify benchmark() preserves lifecycle state identically:
    const std::int64_t step_before_bench = tr.current_step();
    const std::string phase_before_bench = tr.lifecycle_phase_name();
    (void)tr.benchmark(1);
    CHECK(tr.current_step() == step_before_bench && tr.lifecycle_phase_name() == phase_before_bench,
          "benchmark() preserves lifecycle_ekspring state with zero side effects");

    // Run first 22 steps -> enters STEADY_HISTORY and PLATEAU_BREAK, then save mid-run checkpoint!
    const auto h_part1 = tr.run(22);
    // Note: run(22) set horizon to 22; let's instead set explicit total_iterations=55 for split test!
    (void)h_part1;

    // Clean full split-run checkpoint round-trip test with explicit total_iterations=55:
    lc_cfg.optim.lifecycle.total_iterations = 55;
    lc_cfg.sync_subconfigs();
    GpuTrainer<float> tr_a(lc_cfg, opts);
    tr_a.initialize();
    tr_a.restore_checkpoint(ext_ckpt_path);

    bool saw_escape = false, saw_descent = false, saw_steady = false, saw_plateau = false, saw_polish = false;
    bool all_finite = true;
    for (int s = 0; s < 25; ++s) {
      const auto st = tr_a.step();
      if (!st.finite) all_finite = false;
      if (st.lifecycle_phase == static_cast<int>(fopt::LifecyclePhase::Escape)) saw_escape = true;
      if (st.lifecycle_phase == static_cast<int>(fopt::LifecyclePhase::Descent)) saw_descent = true;
      if (st.lifecycle_phase == static_cast<int>(fopt::LifecyclePhase::SteadyHistory)) saw_steady = true;
      if (st.lifecycle_phase == static_cast<int>(fopt::LifecyclePhase::PlateauBreak)) saw_plateau = true;
      if (st.lifecycle_phase == static_cast<int>(fopt::LifecyclePhase::Polish)) saw_polish = true;
    }

    const fs::path mid_dir = tmp_dir / "mid_lifecycle";
    const std::string mid_ckpt = tr_a.save_checkpoint(mid_dir.string());
    const std::string mid_phase = tr_a.lifecycle_phase_name();
    const std::int64_t mid_session_step = tr_a.lifecycle_controller().session_step();
    const std::size_t mid_n_trans = tr_a.lifecycle_transitions().size();
    const double mid_last_alpha = tr_a.landscape_telemetry().last_mcmc_alpha;

    // Restore mid-run lifecycle checkpoint into fresh trainer `tr_b` and finish remaining 30 steps!
    GpuTrainer<float> tr_b(lc_cfg, opts);
    tr_b.initialize();
    CHECK(tr_b.restore_checkpoint(mid_ckpt), "restored mid-run lifecycle_ekspring checkpoint");
    CHECK(tr_b.lifecycle_phase_name() == mid_phase, "restored exact lifecycle phase name");
    CHECK(tr_b.lifecycle_controller().session_step() == mid_session_step,
          "restored exact lifecycle session_step");
    CHECK(tr_b.lifecycle_transitions().size() == mid_n_trans,
          "restored exact lifecycle transition history count");
    CHECK(std::abs(tr_b.landscape_telemetry().last_mcmc_alpha - mid_last_alpha) < 1e-12,
          "restored exact last_mcmc_alpha for mid-PLATEAU_BREAK Born IS evaluation");
    {
      const auto [e_mid_a, v_mid_a] = tr_a.evaluate_energy();
      const auto [e_mid_b, v_mid_b] = tr_b.evaluate_energy();
      CHECK(std::isfinite(e_mid_a) && std::isfinite(e_mid_b) &&
                std::abs(e_mid_a - e_mid_b) < 1e-5,
            "mid-PLATEAU_BREAK evaluate_energy() matches immediately after checkpoint restore");
    }

    for (int s = 0; s < 30; ++s) {
      const auto st = tr_b.step();
      if (!st.finite) all_finite = false;
      if (st.lifecycle_phase == static_cast<int>(fopt::LifecyclePhase::Escape)) saw_escape = true;
      if (st.lifecycle_phase == static_cast<int>(fopt::LifecyclePhase::Descent)) saw_descent = true;
      if (st.lifecycle_phase == static_cast<int>(fopt::LifecyclePhase::SteadyHistory)) saw_steady = true;
      if (st.lifecycle_phase == static_cast<int>(fopt::LifecyclePhase::PlateauBreak)) saw_plateau = true;
      if (st.lifecycle_phase == static_cast<int>(fopt::LifecyclePhase::Polish)) saw_polish = true;
    }
    CHECK(all_finite, "converged-start split lifecycle run 100% finite");
    CHECK(!saw_escape && !saw_descent, "converged start NEVER entered ESCAPE or DESCENT");
    CHECK(saw_steady && saw_plateau && saw_polish,
          "converged start traversed STEADY_HISTORY -> PLATEAU_BREAK -> POLISH across checkpoint resume");
    CHECK(std::abs(tr_b.landscape_telemetry().last_mcmc_alpha - 2.0) < 1e-12,
          "converged run ends at exact Born alpha == 2.0 in POLISH");
    const auto [e_eval, v_eval] = tr_b.evaluate_energy();
    CHECK(std::isfinite(e_eval) && std::isfinite(v_eval), "final evaluate_energy() finite");

    fs::remove_all(tmp_dir, ec);
  }

  // 4e. Chunked `run(N)` with explicit `optim.iterations` must NOT shrink horizon and lock into POLISH:
  {
    auto cfg = make_tiny_gpu_cfg("He", 200, 64);
    cfg.optim.optimizer = "lifecycle_ekspring";
    cfg.optim.lifecycle.probe_steps = 4;
    cfg.optim.lifecycle.polish_frac = 0.15;
    cfg.optim.lifecycle.polish_min_steps = 10;
    cfg.sync_subconfigs();
    GpuTrainer<float> tr(cfg, opts);
    tr.initialize();
    tr.burn_in(3);
    (void)tr.run(10);
    CHECK(tr.lifecycle_controller().total_steps() == 200 && tr.lifecycle_phase_name() != "POLISH",
          "chunked run(10) preserves explicit optim.iterations=200 horizon without premature POLISH");
  }

  // 4f. End-to-end RES(H=4) + NodusFormer `recenter_det_gauge` (`<= 0.08` pure-gauge ring flush,
  //     `mode=1` EMA/anchor centering parity, `c_b^{-2}` curvature transport) & `det_mitosis`:
  {
    std::printf("[lifecycle-4f] RES + NodusFormer gauge(<=0.08 ring flush, mode=1, c_b^-2) & mitosis...\n");
    auto cfg = fopt::presets::make_atom("Li");
    cfg.batch_size = 32;
    cfg.pretrain.iterations = 0;
    cfg.mcmc.burn_in = 2;
    cfg.mcmc.steps = 2;
    cfg.network.network_type = "nodusformer";
    cfg.network.full_det = true;
    cfg.network.determinants = 4;
    auto& nf_cfg = cfg.network.nodusformer;
    nf_cfg.num_layers = 2;
    nf_cfg.embed_dim = 16;
    nf_cfg.num_heads = 2;
    nf_cfg.heads_dim = 8;
    nf_cfg.qk_dim = 8;
    nf_cfg.mlp_hidden_dims = {16};
    nf_cfg.dense_steps = std::vector<int>{1};
    nf_cfg.lowrank_rank = 4;
    nf_cfg.use_det_weights = true;

    fopt::presets::apply_res_preset(cfg, /*ring_slots=*/4, /*subsample_size=*/16, /*rnc_order=*/2,
                                    /*ck_ekfac=*/true);
    cfg.optim.res.damping.mode = fopt::DampingMode::Fixed;
    cfg.optim.res.weight_decay = 1.0e-4;
    cfg.optim.res.weight_decay_mode = fopt::WeightDecayMode::NullspaceAnchor;
    cfg.optim.ema_decay = 0.9;
    cfg.optim.ema_start_step = 0;
    cfg.optim.det_gauge_recenter_every = 4;  // Fires at step t_+1 == 4 (`t_ == 3`)
    cfg.optim.det_log_weight_floor = 0.0;
    cfg.optim.det_mitosis_every = 0;
    cfg.sync_subconfigs();
    cfg.validate();

    GpuTrainerOptions gopts;
    gopts.device_id = gpu_id;
    gopts.precision = CudaPrecision::kFp64;
    gopts.seed = 20261219ULL;
    gopts.verbose = false;
    gopts.write_outputs = false;

    GpuTrainer<double> tr(cfg, gopts);
    tr.initialize();
    tr.burn_in(2);

    // Run 3 steps (`t_ = 0, 1, 2`) so RES populates `ring_count() >= 2`, `ema_params`, and curvature:
    for (int s = 0; s < 3; ++s) {
      const auto st = tr.step();
      CHECK(st.finite, "pre-gauge RES step finite");
    }
    const auto* ek = tr.ekspring_optimizer();
    CHECK(ek != nullptr && ek->ring_count() >= 1 && ek->curvature().eigenbases_ready(),
          "RES ring populated (>=1 slot) and eigenbases ready before gauge step");

    // Gently shrink det 0 by 0.97x (`delta_0 < 0` => pure-gauge upward move `0 < log_s <= 0.08`,
    // strictly inside the old `<= 0.10` ring-flush deadzone!) before step 4 (`t_+1 == 4`):
    auto params = tr.download_params();
    const auto* gnf = dynamic_cast<const GpuNodusFormer<double>*>(&tr.gpu_wavefunction());
    CHECK(gnf != nullptr, "gpu_wavefunction is GpuNodusFormer<double>");
    if (gnf != nullptr) {
      const auto& lay = gnf->layout();
      const std::size_t K = 4;
      const std::size_t ne = tr.system().num_electrons();
      const std::size_t R = 4;
      for (const auto& ec : lay.env_1e_spec.channels) {
        for (std::size_t a = 0; a < lay.env_1e_spec.natoms; ++a) {
          for (std::size_t m = 0; m < ne; ++m) {
            params[ec.off_pi + a * (K * ne) + 0 * ne + m] *= std::sqrt(0.95);
          }
        }
      }
      for (const auto& o1 : lay.orbital_1e) {
        for (std::size_t r = 0; r < 16; ++r) {
          for (std::size_t m = 0; m < ne; ++m) {
            params[o1.off_w + r * (K * ne) + 0 * ne + m] *= std::sqrt(0.95);
          }
        }
      }
      for (const auto& ec : lay.env_lr_spec.channels) {
        for (std::size_t a = 0; a < lay.env_lr_spec.natoms; ++a) {
          for (std::size_t m = 0; m < R; ++m) {
            params[ec.off_pi + a * (K * R) + 0 * R + m] *= std::cbrt(0.95);
          }
        }
      }
      for (const auto& olr : lay.orbital_lr) {
        for (std::size_t r = 0; r < lay.many_body_dim; ++r) {
          for (std::size_t m = 0; m < R; ++m) {
            params[olr.off_w + r * (K * R) + 0 * R + m] *= std::cbrt(0.95);
          }
        }
      }
      for (std::size_t j = 0; j < R * ne; ++j) {
        params[lay.off_lowrank_v + 0 * (R * ne) + j] *= std::cbrt(0.95);
      }
      tr.upload_params(params.data(), params.size());
    }

    // Step 4 (`t_+1 == 4`) triggers `recenter_det_gauge` with `max_log_s <= 0.08`:
    const auto st4 = tr.step();
    CHECK(st4.finite, "gauge-recenter RES step 4 finite");
    CHECK(ek->ring_count() == 0,
          "RES ring flushed on pure-gauge move with 0 < max_log_s <= 0.08 (deadzone fixed)");
    CHECK(!ek->curvature().eigenbases_ready(),
          "Kronecker eigenbases invalidated on pure-gauge recenter for next-step refresh");

    if (gnf != nullptr) {
      const std::size_t off_a = gnf->layout().off_det_log_weights;
      const auto p_after = tr.download_params();
      const auto& ema_after = tr.ema_params();
      const auto ek_st = ek->download_state(tr.context());
      double mean_p_a = 0.0, mean_ema_a = 0.0, mean_anc_a = 0.0;
      for (std::size_t k = 0; k < 4; ++k) {
        mean_p_a += p_after[off_a + k];
        mean_ema_a += ema_after[off_a + k];
        mean_anc_a += ek_st.anchor_params[off_a + k];
      }
      CHECK(std::abs(mean_p_a / 4.0) < 1.0e-12 &&
            std::abs(mean_ema_a / 4.0) < 1.0e-12 &&
            std::abs(mean_anc_a / 4.0) < 1.0e-12,
            "d_params, d_ema_params, and d_anchor_params all stay zero-mean centered in pure gauge");
    }

    // Now test RES + `det_mitosis_every = 2` reviving a dead determinant (`alpha_3 = -50`):
    auto mcfg = cfg;
    mcfg.optim.det_gauge_recenter_every = 0;
    mcfg.optim.det_mitosis_every = 2;
    mcfg.optim.det_mitosis_min_prob = 0.005;
    mcfg.optim.det_mitosis_noise = 0.02;
    mcfg.sync_subconfigs();
    GpuTrainer<double> tr_m(mcfg, gopts);
    tr_m.initialize();
    tr_m.burn_in(2);
    auto mp = tr_m.download_params();
    const auto* gnf_m = dynamic_cast<const GpuNodusFormer<double>*>(&tr_m.gpu_wavefunction());
    if (gnf_m != nullptr) {
      const std::size_t off_a = gnf_m->layout().off_det_log_weights;
      mp[off_a + 0] = 0.3;
      mp[off_a + 1] = 0.1;
      mp[off_a + 2] = -0.1;
      mp[off_a + 3] = -50.0;
      tr_m.upload_params(mp.data(), mp.size());
    }
    const auto mst1 = tr_m.step();  // step 1: populates ring & curvature
    const auto mst2 = tr_m.step();  // step 2: triggers mitosis
    CHECK(mst1.finite && mst2.finite, "RES + mitosis steps 1-2 finite");
    CHECK(tr_m.ekspring_optimizer()->ring_count() == 0 &&
          !tr_m.ekspring_optimizer()->curvature().eigenbases_ready(),
          "Mitosis flushes RES ring and invalidates Kronecker eigenbases");
    const auto mst3 = tr_m.step();  // step 3: refreshes eigenbases & repopulates diagnostics
    CHECK(mst3.finite && tr_m.ekspring_optimizer()->curvature().eigenbases_ready(),
          "Post-mitosis RES step refreshes eigenbases and stays finite");
    const auto mdiag = tr_m.det_diagnostics();
    CHECK(mdiag.active_dets == 4, "Post-mitosis RES step keeps all 4/4 determinants active");
  }
}

}  // namespace

int main() {
  if (ferminet::cuda::device_count() <= 0) {
    std::puts("SKIP: no CUDA GPU");
    return 0;
  }
  const int gpu_id = pick_gpu_id();
  std::printf("=== Running Full-Lifecycle Auto-Phase EK-SPRING Tests (GPU %d) ===\n", gpu_id);
  test_r3_safe_hold_and_optimizer_overrides(gpu_id);
  test_gpu_e2e_lifecycle(gpu_id);

  if (g_fail == 0) {
    std::printf("=== ALL LIFECYCLE CONTROLLER TESTS PASSED ===\n");
    return 0;
  }
  std::fprintf(stderr, "=== LIFECYCLE CONTROLLER TESTS FAILED (%d failures) ===\n", g_fail);
  return 1;
}
