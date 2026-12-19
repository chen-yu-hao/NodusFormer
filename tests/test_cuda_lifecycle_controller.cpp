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
// Test 1: Config single-entry wiring, CLI/JSON round-trip & validation
// -----------------------------------------------------------------------------
void test_lifecycle_config_and_validation() {
  std::printf("[lifecycle-1] Config single-entry, CLI/JSON round-trip & validation...\n");

  // Default-off guarantee on standard ekspring:
  auto def_cfg = fopt::presets::make_atom("He");
  def_cfg.optim.optimizer = "ekspring";
  def_cfg.sync_subconfigs();
  def_cfg.validate();
  CHECK(!def_cfg.optim.lifecycle.enabled, "ekspring defaults lifecycle.enabled == false");

  // Single-entry `lifecycle_ekspring` automatically enables lifecycle:
  auto cfg = fopt::presets::make_atom("C");
  cfg.batch_size = 64;
  cfg.apply_cli_override("optim.optimizer=lifecycle_ekspring");
  cfg.sync_subconfigs();
  cfg.validate();
  CHECK(cfg.optim.optimizer == "lifecycle_ekspring", "optimizer set to lifecycle_ekspring");
  CHECK(cfg.optim.lifecycle.enabled, "lifecycle_ekspring auto-enables optim.lifecycle.enabled");
  CHECK(std::abs(cfg.optim.lifecycle.homotopy_max_vpe - 500.0) < 1e-12,
        "default homotopy_max_vpe == 500.0 (covers RHF >=6e C/N/O/F systems)");
  CHECK(cfg.optim.lifecycle.downshift_confirm_steps == 3,
        "default downshift_confirm_steps == 3");
  CHECK(std::abs(cfg.optim.lifecycle.steady_fs_thresh - 0.025) < 1e-12,
        "default steady_fs_thresh == 0.025");
  CHECK(std::abs(cfg.optim.lifecycle.steady_vpe_ratio_min - 0.90) < 1e-12,
        "default steady_vpe_ratio_min == 0.90");
  CHECK(cfg.optim.lifecycle.ps_clip_min_electrons == 6,
        "default ps_clip_min_electrons == 6");
  CHECK(std::abs(cfg.optim.lifecycle.plateau_burst_frac - 0.12) < 1e-12,
        "default plateau_burst_frac == 0.12");
  CHECK(std::abs(cfg.optim.lifecycle.polish_lr_min_ratio - 0.25) < 1e-12,
        "default polish_lr_min_ratio == 0.25");

  // Override all key `optim.lifecycle.*` knobs and verify JSON round-trip:
  cfg.apply_cli_override("optim.lifecycle.probe_steps=16");
  cfg.apply_cli_override("optim.lifecycle.steady_vpe_thresh=0.04");
  cfg.apply_cli_override("optim.lifecycle.steady_fs_thresh=0.02");
  cfg.apply_cli_override("optim.lifecycle.probe_steady_fs_thresh=0.03");
  cfg.apply_cli_override("optim.lifecycle.steady_vpe_ratio_min=0.88");
  cfg.apply_cli_override("optim.lifecycle.steady_cos_thresh=0.40");  // backward-compatible alias
  cfg.apply_cli_override("optim.lifecycle.allow_homotopy=true");
  cfg.apply_cli_override("optim.lifecycle.homotopy_min_electrons=8");
  cfg.apply_cli_override("optim.lifecycle.homotopy_max_vpe=400.0");
  cfg.apply_cli_override("optim.lifecycle.homotopy_vee_scale_init=1.45");
  cfg.apply_cli_override("optim.lifecycle.escape_frac=0.18");
  cfg.apply_cli_override("optim.lifecycle.escape_min_steps=200");
  cfg.apply_cli_override("optim.lifecycle.escape_max_steps=850");
  cfg.apply_cli_override("optim.lifecycle.min_descent_steps=220");
  cfg.apply_cli_override("optim.lifecycle.max_descent_dwell_steps=950");
  cfg.apply_cli_override("optim.lifecycle.steady_confirm_steps=40");
  cfg.apply_cli_override("optim.lifecycle.max_steady_dwell_steps=750");
  cfg.apply_cli_override("optim.lifecycle.downshift_confirm_steps=4");
  cfg.apply_cli_override("optim.lifecycle.ps_clip_min_electrons=8");
  cfg.apply_cli_override("optim.lifecycle.history_len=6");
  cfg.apply_cli_override("optim.lifecycle.history_vram_budget_gib=5.5");
  cfg.apply_cli_override("optim.lifecycle.history_alpha_target=0.42");
  cfg.apply_cli_override("optim.lifecycle.alpha_ramp_steps=80");
  cfg.apply_cli_override("optim.lifecycle.plateau_window=180");
  cfg.apply_cli_override("optim.lifecycle.plateau_z=0.6");
  cfg.apply_cli_override("optim.lifecycle.max_plateau_bursts=2");
  cfg.apply_cli_override("optim.lifecycle.temp_alpha_init=1.80");
  cfg.apply_cli_override("optim.lifecycle.temp_alpha_min=1.30");
  cfg.apply_cli_override("optim.lifecycle.polish_frac=0.12");
  cfg.apply_cli_override("optim.lifecycle.polish_min_steps=90");
  cfg.apply_cli_override("optim.lifecycle.polish_lr_min_ratio=0.35");
  cfg.apply_cli_override("optim.lifecycle.use_ps_clip=true");
  cfg.apply_cli_override("optim.lifecycle.ps_clip_c_o=7.5");
  cfg.apply_cli_override("optim.lifecycle.ps_clip_c_e=5.5");
  cfg.apply_cli_override("optim.lifecycle.total_iterations=5000");
  cfg.sync_subconfigs();
  cfg.validate();

  const std::string json = cfg.to_json();
  auto rt = fopt::FermiNetConfig::from_json(json);
  rt.validate();
  CHECK(rt.optim.optimizer == "lifecycle_ekspring", "JSON round-trip optimizer");
  CHECK(rt.optim.lifecycle.enabled, "JSON round-trip lifecycle.enabled");
  CHECK(rt.optim.lifecycle.probe_steps == 16, "JSON round-trip probe_steps");
  CHECK(std::abs(rt.optim.lifecycle.steady_vpe_thresh - 0.04) < 1e-12, "round-trip steady_vpe_thresh");
  CHECK(std::abs(rt.optim.lifecycle.steady_fs_thresh - 0.02) < 1e-12, "round-trip steady_fs_thresh");
  CHECK(std::abs(rt.optim.lifecycle.steady_vpe_ratio_min - 0.88) < 1e-12, "round-trip steady_vpe_ratio_min");
  CHECK(std::abs(rt.optim.lifecycle.steady_cos_max - 0.40) < 1e-12, "round-trip steady_cos_thresh alias");
  CHECK(rt.optim.lifecycle.max_descent_dwell_steps == 950 && rt.optim.lifecycle.max_steady_dwell_steps == 750,
        "round-trip max_{descent,steady}_dwell_steps");
  CHECK(rt.optim.lifecycle.ps_clip_min_electrons == 8, "round-trip ps_clip_min_electrons");
  CHECK(rt.optim.lifecycle.homotopy_min_electrons == 8, "round-trip homotopy_min_electrons");
  CHECK(std::abs(rt.optim.lifecycle.homotopy_max_vpe - 400.0) < 1e-12, "round-trip homotopy_max_vpe");
  CHECK(std::abs(rt.optim.lifecycle.homotopy_vee_scale_init - 1.45) < 1e-12, "round-trip vee_scale_init");
  CHECK(rt.optim.lifecycle.escape_min_steps == 200 && rt.optim.lifecycle.escape_max_steps == 850,
        "round-trip escape bounds");
  CHECK(rt.optim.lifecycle.downshift_confirm_steps == 4, "round-trip downshift_confirm_steps");
  CHECK(rt.optim.lifecycle.history_len == 6, "round-trip history_len");
  CHECK(std::abs(rt.optim.lifecycle.history_vram_budget_gib - 5.5) < 1e-12, "round-trip vram budget");
  CHECK(std::abs(rt.optim.lifecycle.history_alpha_target - 0.42) < 1e-12, "round-trip alpha target");
  CHECK(rt.optim.lifecycle.alpha_ramp_steps == 80, "round-trip alpha_ramp_steps");
  CHECK(rt.optim.lifecycle.plateau_window == 180, "round-trip plateau_window");
  CHECK(std::abs(rt.optim.lifecycle.plateau_z - 0.6) < 1e-12, "round-trip plateau_z");
  CHECK(rt.optim.lifecycle.max_plateau_bursts == 2, "round-trip max_plateau_bursts");
  CHECK(std::abs(rt.optim.lifecycle.temp_alpha_init - 1.80) < 1e-12, "round-trip temp_alpha_init");
  CHECK(std::abs(rt.optim.lifecycle.temp_alpha_min - 1.30) < 1e-12, "round-trip temp_alpha_min");
  CHECK(rt.optim.lifecycle.polish_min_steps == 90, "round-trip polish_min_steps");
  CHECK(std::abs(rt.optim.lifecycle.polish_lr_min_ratio - 0.35) < 1e-12,
        "round-trip polish_lr_min_ratio");
  CHECK(std::abs(rt.optim.lifecycle.ps_clip_c_o - 7.5) < 1e-12, "round-trip ps_clip_c_o");
  CHECK(std::abs(rt.optim.lifecycle.ps_clip_c_e - 5.5) < 1e-12, "round-trip ps_clip_c_e");
  CHECK(rt.optim.lifecycle.total_iterations == 5000, "round-trip total_iterations");

  // Validation error guards:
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
    b.optim.objective = "wqmc";
    expect_throw(b, "validate rejects lifecycle_ekspring with wqmc");
  }
  {
    auto b = cfg;
    b.network.spinor = true;
    expect_throw(b, "validate rejects lifecycle_ekspring with spinor");
  }
  {
    auto b = cfg;
    b.system.states = 2;
    expect_throw(b, "validate rejects lifecycle_ekspring with excited states >= 2");
  }
  {
    auto b = cfg;
    b.optim.round2.pt_rungs = 4;
    expect_throw(b, "validate rejects lifecycle_ekspring with pt_rungs >= 2");
  }
  {
    auto b = cfg;
    b.optim.second_order.cs_tr = true;
    expect_throw(b, "validate rejects lifecycle_ekspring with second_order.cs_tr");
  }
  {
    auto b = cfg;
    b.optim.second_order.slm = true;
    expect_throw(b, "validate rejects lifecycle_ekspring with second_order.slm");
  }
  {
    auto b = def_cfg;
    b.optim.optimizer = "ekspring";
    b.optim.lifecycle.enabled = true;
    b.optim.second_order.cs_tr = true;
    expect_throw(b, "validate rejects ekspring + lifecycle.enabled with second_order.cs_tr");
  }
  {
    auto b = cfg;
    b.optim.lifecycle.downshift_confirm_steps = 0;
    expect_throw(b, "validate rejects downshift_confirm_steps < 1");
  }
  {
    auto b = cfg;
    b.optim.lifecycle.steady_vpe_ratio_min = -0.1;
    expect_throw(b, "validate rejects steady_vpe_ratio_min < 0");
  }
  {
    auto b = cfg;
    b.optim.lifecycle.ps_clip_min_electrons = 0;
    expect_throw(b, "validate rejects ps_clip_min_electrons < 1");
  }
  {
    auto b = def_cfg;
    b.optim.optimizer = "kfac";
    b.optim.lifecycle.enabled = true;
    expect_throw(b, "validate rejects lifecycle.enabled on kfac");
  }
  {
    auto b = def_cfg;
    b.optim.optimizer = "adam_ekspring";
    b.optim.lifecycle.enabled = true;
    expect_throw(b, "validate rejects lifecycle.enabled on adam_ekspring");
  }
  {
    auto b = cfg;
    b.optim.lifecycle.probe_steps = 0;
    expect_throw(b, "validate rejects probe_steps == 0");
  }
  {
    auto b = cfg;
    b.optim.lifecycle.downshift_vpe_mult = 0.8;
    expect_throw(b, "validate rejects downshift_vpe_mult <= 1.0");
  }
  {
    auto b = cfg;
    b.optim.lifecycle.plateau_window = 1;
    expect_throw(b, "validate rejects plateau_window < 2");
  }
  {
    auto b = cfg;
    b.optim.lifecycle.temp_alpha_init = 1.1;
    b.optim.lifecycle.temp_alpha_min = 1.35;
    expect_throw(b, "validate rejects temp_alpha_init < temp_alpha_min");
  }
  {
    auto b = cfg;
    b.optim.lifecycle.polish_lr_min_ratio = 0.0;
    expect_throw(b, "validate rejects polish_lr_min_ratio == 0.0");
  }
  {
    auto b = cfg;
    b.optim.lifecycle.polish_lr_min_ratio = -0.25;
    expect_throw(b, "validate rejects polish_lr_min_ratio < 0.0");
  }
  {
    auto b = cfg;
    b.optim.lifecycle.polish_lr_min_ratio = 1.01;
    expect_throw(b, "validate rejects polish_lr_min_ratio > 1.0");
  }
  {
    auto b = cfg;
    b.optim.lifecycle.polish_lr_min_ratio = std::numeric_limits<double>::quiet_NaN();
    expect_throw(b, "validate rejects NaN polish_lr_min_ratio");
  }
  {
    auto ok = cfg;
    ok.optim.lifecycle.polish_lr_min_ratio = 1.0;
    ok.validate();
    CHECK(std::abs(ok.optim.lifecycle.polish_lr_min_ratio - 1.0) < 1e-12,
          "validate accepts polish_lr_min_ratio == 1.0");
  }
}

// -----------------------------------------------------------------------------
// Test 2: Pure C++ LifecycleController state-machine exhaustive verification
// -----------------------------------------------------------------------------
void test_lifecycle_state_machine() {
  std::printf("[lifecycle-2] Pure C++ LifecycleController state machine, hysteresis, plateau & VRAM cap...\n");

  // 2a. VRAM history cap helper:
  {
    // 1.27M params, r=128, FP64 (8B) -> slot = 1.211 GiB -> 6 GiB caps to 4!
    const int h_benz = fopt::LifecycleController::compute_capped_history_len(
        4, 128, 1270000, 8, 6.0, 140ULL << 30);
    CHECK(h_benz == 4, "VRAM cap keeps H=4 on 1.27M FP64 Benzene under 6 GiB budget");

    // 2.5M params, r=128, FP64 -> slot = 2.384 GiB -> caps to 2!
    const int h_big = fopt::LifecycleController::compute_capped_history_len(
        4, 128, 2500000, 8, 6.0, 140ULL << 30);
    CHECK(h_big == 2, "VRAM cap reduces H=4 -> 2 on 2.5M FP64 model");

    // 8M params, r=128, FP64 -> slot = 7.63 GiB > 6 GiB -> caps to 0 (stays Path 2A)!
    const int h_huge = fopt::LifecycleController::compute_capped_history_len(
        4, 128, 8000000, 8, 6.0, 140ULL << 30);
    CHECK(h_huge == 0, "VRAM cap disables history (H=0) when 1 slot exceeds 6 GiB budget");

    // Tight free VRAM (3 GiB free -> budget/3 = 1 GiB) caps 1.27M FP32 (0.606 GiB/slot) to 1:
    const int h_tight = fopt::LifecycleController::compute_capped_history_len(
        4, 128, 1270000, 4, 6.0, 3ULL << 30);
    CHECK(h_tight == 1, "VRAM cap honors free_vram/3 safeguard on constrained GPU");

    // Regression: huge budget/slot_bytes ratio (> 2^31) must NOT overflow signed 32-bit int!
    const int h_tiny_model = fopt::LifecycleController::compute_capped_history_len(
        4, 1, 1, 4, 16.0, 0);
    CHECK(h_tiny_model == 4, "VRAM cap avoids 32-bit int overflow on tiny model / huge budget");

    // Regression: polish_steps() must be monotonic across short budgets (no cliff at T=113):
    fopt::LifecycleOptConfig pcfg{};
    pcfg.enabled = true;
    std::int64_t prev_ps = 0;
    bool mono_ok = true;
    for (std::int64_t T = 20; T <= 300; ++T) {
      fopt::LifecycleController pc;
      pc.initialize(pcfg, 12, T, 0.20, 128, 100000, 4);
      const std::int64_t ps = pc.polish_steps();
      if (ps < prev_ps || ps > T / 2) mono_ok = false;
      prev_ps = ps;
    }
    CHECK(mono_ok, "polish_steps() is monotonic and bounded (<= 50%) across T=20..300");

    // Regression: all-NaN PROBE must NOT enter ESCAPE (must fall back to DESCENT),
    // and ESCAPE must abort to DESCENT on 3 consecutive non-finite steps:
    {
      fopt::LifecycleController c_nan;
      c_nan.initialize(pcfg, 12, 2000, 0.20, 128, 100000, 4);
      for (int t = 0; t < 12; ++t) {
        c_nan.observe_step({t, std::numeric_limits<double>::quiet_NaN(),
                            std::numeric_limits<double>::quiet_NaN(), 0.0, 0.0, 1.0, false, false});
      }
      CHECK(c_nan.phase() == fopt::LifecyclePhase::Descent,
            "all-NaN PROBE routes safely to DESCENT instead of deformed ESCAPE");

      fopt::LifecycleController c_esc;
      c_esc.initialize(pcfg, 12, 2000, 0.20, 128, 100000, 4);
      for (int t = 0; t < 12; ++t) {
        c_esc.observe_step({t, -75.0, 12.0 * 20.0, 0.05, 0.0, 1.0, true, true});
      }
      CHECK(c_esc.phase() == fopt::LifecyclePhase::Escape, "healthy 12e RHF PROBE enters ESCAPE");
      for (int t = 12; t < 15; ++t) {
        c_esc.observe_step({t, std::numeric_limits<double>::quiet_NaN(),
                            std::numeric_limits<double>::quiet_NaN(), 0.0, 0.0, 1.0, false, false});
      }
      CHECK(c_esc.phase() == fopt::LifecyclePhase::Descent,
            "ESCAPE aborts cleanly to DESCENT after 3 consecutive non-finite steps");
    }
  }

  // 2b. Long-horizon caps (20k steps -> escape=900, descent_dwell=1000, steady_dwell=800, burst=800, polish=3000)
  //     and electron-gated PS-Clip (N_e=4 -> OFF, N_e>=6 -> ON):
  {
    fopt::LifecycleOptConfig cfg{};
    cfg.enabled = true;
    fopt::LifecycleController ctrl20k, ctrl2k, ctrl4e, ctrl6e;
    ctrl20k.initialize(cfg, /*n_electrons=*/12, /*total_steps=*/20000, 0.20, 128, 800000, 4);
    ctrl2k.initialize(cfg, /*n_electrons=*/12, /*total_steps=*/2000, 0.20, 128, 800000, 4);
    ctrl4e.initialize(cfg, /*n_electrons=*/4, /*total_steps=*/15000, 0.20, 128, 270000, 4);
    ctrl6e.initialize(cfg, /*n_electrons=*/6, /*total_steps=*/15000, 0.20, 128, 270000, 4);
    CHECK(ctrl20k.escape_steps() == 900, "20k-step horizon caps escape_steps at 900");
    CHECK(ctrl20k.effective_min_descent_steps() == 1000, "20k-step horizon caps eff_min_descent at 1000");
    CHECK(ctrl20k.effective_min_steady_steps() == 800, "20k-step horizon caps eff_min_steady at 800");
    CHECK(ctrl20k.plateau_burst_steps() == 800, "20k-step horizon caps plateau_burst_steps at 800");
    CHECK(ctrl20k.polish_steps() == 3000, "20k-step horizon gives 15% = 3000 polish steps");
    CHECK(ctrl2k.effective_min_descent_steps() == 250 && ctrl2k.effective_min_steady_steps() == 250,
          "2k-step horizon uses base min_{descent,steady}_steps == 250");
    CHECK(!ctrl4e.current_control().use_ps_clip,
          "N_e=4 disables PS-Clip to preserve crisp nuclear cusps");
    CHECK(ctrl6e.current_control().use_ps_clip && ctrl20k.current_control().use_ps_clip,
          "N_e>=6 enables PS-Clip(8,6)");
  }

  // 2c. Probe classification — already-converged 42e Benzene checkpoint (with 1 outlier spike!):
  {
    fopt::LifecycleOptConfig cfg{};
    cfg.enabled = true;
    fopt::LifecycleController ctrl;
    ctrl.initialize(cfg, /*n_electrons=*/42, /*total_steps=*/1000, 0.20, 128, 1270000, 8);
    CHECK(ctrl.phase() == fopt::LifecyclePhase::Probe, "starts in PROBE");
    for (int t = 0; t < 12; ++t) {
      const auto c = ctrl.current_control();
      CHECK(c.phase == fopt::LifecyclePhase::Probe, "stays in PROBE for all 12 steps");
      CHECK(std::abs(c.vee_scale - 1.0) < 1e-15 && std::abs(c.mcmc_alpha - 2.0) < 1e-15,
            "PROBE uses exact H and exact Born");
      CHECK(!c.use_history && !c.use_two_way_damping && !c.use_snr_tr && c.use_ps_clip,
            "PROBE uses baseline ekspring + PS-Clip(8,6)");
      fopt::LifecycleStepObservation obs{};
      obs.step = t;
      obs.energy_mean = -232.226;
      // Inject 1 wild outlier spike at t=3 to verify robust median!
      obs.energy_var = (t == 3) ? 500.0 : 0.26;  // vpe = 0.0062 Ha^2/e
      obs.step_fs_norm = (t == 3) ? 1.5 : 0.015;
      obs.finite = true;
      const auto r = ctrl.observe_step(obs);
      if (t < 11) {
        CHECK(!r.transitioned, "no transition before probe_steps");
      } else {
        CHECK(r.transitioned && r.event.to_phase == fopt::LifecyclePhase::SteadyHistory,
              "converged 42e checkpoint skips ESCAPE & DESCENT directly into STEADY_HISTORY");
      }
    }
    const auto c0 = ctrl.current_control();
    CHECK(c0.phase == fopt::LifecyclePhase::SteadyHistory, "now in STEADY_HISTORY");
    CHECK(c0.use_history && c0.history_len == 4, "STEADY_HISTORY activates #R1 H=4");
    CHECK(std::abs(c0.alpha_eff - 0.20) < 1e-12, "alpha ramp starts smoothly at 0.20 (zero shock!)");
    CHECK(std::abs(c0.vee_scale - 1.0) < 1e-15, "converged checkpoint NEVER deforms V_ee");
  }

  // 2d. Probe classification — real RHF-pretrained C/N/O/F (vpe=25..170 Ha^2/e) enters ESCAPE,
  //     while extreme numerical explosions (>= 500 Ha^2/e) & tiny 4e skip ESCAPE into DESCENT:
  {
    fopt::LifecycleOptConfig cfg{};
    cfg.enabled = true;
    fopt::LifecycleController c_rhf_ch4, c_rhf_n2, c_explode, c_4e;
    c_rhf_ch4.initialize(cfg, /*n_electrons=*/10, /*total_steps=*/2000, 0.20);
    c_rhf_n2.initialize(cfg, /*n_electrons=*/14, /*total_steps=*/2000, 0.20);
    c_explode.initialize(cfg, /*n_electrons=*/12, /*total_steps=*/2000, 0.20);
    c_4e.initialize(cfg, /*n_electrons=*/4, /*total_steps=*/2000, 0.20);
    for (int t = 0; t < 12; ++t) {
      c_rhf_ch4.observe_step({t, -40.0, 10.0 * 25.0, 0.08, 0.2, 1.0, true, true});
      c_rhf_n2.observe_step({t, -108.0, 14.0 * 170.0, 0.08, 0.2, 1.0, true, true});
      c_explode.observe_step({t, -70.0, 12.0 * 600.0, 0.08, 0.2, 1.0, true, true});
      c_4e.observe_step({t, -2.0, 4.0 * 0.5, 0.06, 0.2, 1.0, true, true});
    }
    CHECK(c_rhf_ch4.phase() == fopt::LifecyclePhase::Escape,
          "10e RHF CH4 (vpe=25 Ha^2/e) enters ESCAPE under default homotopy_max_vpe=500");
    CHECK(c_rhf_n2.phase() == fopt::LifecyclePhase::Escape,
          "14e RHF N2 (vpe=170 Ha^2/e) enters ESCAPE under default homotopy_max_vpe=500");
    CHECK(c_explode.phase() == fopt::LifecyclePhase::Descent,
          "extreme numerical explosion (>= 500 Ha^2/e) skips ESCAPE into DESCENT");
    CHECK(c_4e.phase() == fopt::LifecyclePhase::Descent,
          "tiny 4e system (< 6e) skips ESCAPE into DESCENT");
  }

  // 2d-bis. False-downshift immunity on ultra-low-VPE converged runs + single Cauchy outlier spikes
  //         + consecutive downshift confirmation (downshift_confirm_steps == 3):
  {
    fopt::LifecycleOptConfig cfg{};
    cfg.enabled = true;
    cfg.allow_plateau_break = false;
    fopt::LifecycleController ctrl;
    // Ultra-low-VPE system (h4_sq4-like vpe=0.0006 Ha^2/e, Benzene-like spike=0.290):
    ctrl.initialize(cfg, /*n_electrons=*/42, /*total_steps=*/2000, 0.20, 128, 1270000, 8);
    for (int t = 0; t < 12; ++t) {
      ctrl.observe_step({t, -232.226, 42.0 * 0.006, 0.012, 0.0, 1.0, true, true});
    }
    CHECK(ctrl.phase() == fopt::LifecyclePhase::SteadyHistory, "converged 42e starts in STEADY_HISTORY");
    // Pass grace period (50 steps):
    int gstep = 12;
    for (int k = 0; k < 60; ++k) {
      ctrl.observe_step({gstep++, -232.226, 42.0 * 0.006, 0.010, 0.0, 1.0, true, true});
    }
    // Inject exact Benzene S4 single-batch Cauchy outlier (vpe=0.290 -> vpe_fast=0.0346):
    ctrl.observe_step({gstep++, -232.226, 42.0 * 0.290, 0.010, 0.0, 1.0, true, true});
    ctrl.observe_step({gstep++, -232.226, 42.0 * 0.0055, 0.010, 0.0, 1.0, true, true});
    CHECK(ctrl.phase() == fopt::LifecyclePhase::SteadyHistory && ctrl.downshift_confirm_count() == 0,
          "single Benzene S4 outlier spike (0.290) does NOT falsely downshift STEADY_HISTORY");

    // Inject 2 consecutive transient spikes that push vpe_fast just over 4 * 0.035 = 0.14,
    // followed by a calm step that pulls vpe_fast back below 0.14: MUST NOT downshift!
    // (starting from vpe_fast ~= 0.0315: 0.9*0.0315 + 0.1*1.20 = 0.1484 > 0.14;
    //  0.9*0.1484 + 0.1*0.08 = 0.1415 > 0.14; 0.9*0.1415 + 0.1*0.006 = 0.1280 < 0.14!)
    ctrl.observe_step({gstep++, -232.0, 42.0 * 1.20, 0.010, 0.0, 1.0, true, true});
    ctrl.observe_step({gstep++, -232.0, 42.0 * 0.08, 0.010, 0.0, 1.0, true, true});
    CHECK(ctrl.phase() == fopt::LifecyclePhase::SteadyHistory && ctrl.downshift_confirm_count() == 2,
          "2 consecutive blown steps wait for 3rd confirmation step");
    for (int k = 0; k < 20; ++k) {
      ctrl.observe_step({gstep++, -232.226, 42.0 * 0.006, 0.010, 0.0, 1.0, true, true});
    }
    CHECK(ctrl.phase() == fopt::LifecyclePhase::SteadyHistory && ctrl.downshift_confirm_count() == 0,
          "transient 2-step spike recovers without false downshift");

    // Now inject 3 consecutive genuinely blown steps -> MUST downshift cleanly!
    bool downshifted_3 = false;
    for (int k = 0; k < 3; ++k) {
      const auto r = ctrl.observe_step({gstep++, -231.0, 42.0 * 3.0, 0.010, 0.0, 1.0, true, true});
      if (r.transitioned && r.event.to_phase == fopt::LifecyclePhase::Descent) downshifted_3 = true;
    }
    CHECK(downshifted_3 && ctrl.phase() == fopt::LifecyclePhase::Descent,
          "3 consecutive blown steps reliably trigger emergency downshift");
  }

  // 2d-ter. Deserialize VRAM-cap downgrade (H200 -> constrained GPU) & NaN sanitization:
  {
    fopt::LifecycleOptConfig cfg{};
    cfg.enabled = true;
    fopt::LifecycleController h200;
    h200.initialize(cfg, /*n_electrons=*/42, /*total_steps=*/1000, 0.20, 128, 1270000, 4, 140ULL << 30);
    for (int t = 0; t < 12; ++t) {
      h200.observe_step({t, -232.226, 0.26, 0.012, 0.0, 1.0, true, true});
    }
    CHECK(h200.capped_history_len() == 4, "H200 has H=4");
    const core::Tensor<double> snap = h200.serialize();

    // Restore onto a constrained 3 GiB GPU (free/3 = 1 GiB -> 1 slot at 0.606 GiB/slot -> H=1):
    fopt::LifecycleController small_gpu;
    small_gpu.initialize(cfg, /*n_electrons=*/42, /*total_steps=*/1000, 0.20, 128, 1270000, 4, 3ULL << 30);
    CHECK(small_gpu.deserialize(snap), "deserialize onto constrained GPU succeeds");
    CHECK(small_gpu.capped_history_len() == 1 && small_gpu.current_control().history_len == 1,
          "deserialize caps restored H=4 down to local GPU limit H=1 (prevents cross-GPU OOM)");

    // Restore onto a tiny 1 GiB GPU (free/3 = 0.33 GiB < 0.606 GiB -> H=0 -> Path 2A):
    fopt::LifecycleController tiny_gpu;
    tiny_gpu.initialize(cfg, /*n_electrons=*/42, /*total_steps=*/1000, 0.20, 128, 1270000, 4, 1ULL << 30);
    CHECK(tiny_gpu.deserialize(snap), "deserialize onto tiny GPU succeeds");
    CHECK(tiny_gpu.capped_history_len() == 0 && !tiny_gpu.current_control().use_history,
          "deserialize disables history (H=0) when local GPU cannot fit 1 slot");

    // NaN corruption sanitization in deserialize():
    core::Tensor<double> corrupt = snap;
    corrupt[6] = std::numeric_limits<double>::quiet_NaN();   // base_alpha
    corrupt[15] = std::numeric_limits<double>::quiet_NaN();  // last_cos_ema
    corrupt[23] = std::numeric_limits<double>::quiet_NaN();  // temp_alpha
    corrupt[29] = std::numeric_limits<double>::infinity();   // prev_win.mean
    fopt::LifecycleController sanitized;
    sanitized.initialize(cfg, /*n_electrons=*/42, /*total_steps=*/1000, 0.20, 128, 1270000, 4, 140ULL << 30);
    CHECK(sanitized.deserialize(corrupt), "deserialize sanitizes corrupted NaN/Inf fields safely");
    CHECK(std::isfinite(sanitized.base_alpha()) && std::isfinite(sanitized.last_cos_ema()) &&
              std::isfinite(sanitized.current_temp_alpha()) &&
              std::isfinite(sanitized.current_control().alpha_eff),
          "all restored control floats remain strictly finite after NaN sanitization");
  }

  // 2e. Full from-scratch RHF lifecycle: PROBE -> ESCAPE -> DESCENT -> STEADY_HISTORY ->
  //     emergency downshift -> DESCENT -> STEADY_HISTORY -> PLATEAU_BREAK -> STEADY_HISTORY -> POLISH!
  {
    fopt::LifecycleOptConfig cfg{};
    cfg.enabled = true;
    fopt::LifecycleController ctrl;
    const int ne = 12;
    const std::int64_t T = 4000;
    ctrl.initialize(cfg, ne, T, 0.20, 128, 500000, 4);
    const std::int64_t esc_expected = ctrl.escape_steps();  // 0.20 * 4000 = 800
    CHECK(esc_expected == 800, "4000-step horizon gives escape_steps == 800");

    // PROBE (12 steps, RHF vpe = 0.8 Ha^2/e, fs = 0.06):
    for (int t = 0; t < 12; ++t) {
      ctrl.observe_step({t, -75.0, ne * 0.8, 0.06, 0.3, 1.0, true, true});
    }
    CHECK(ctrl.phase() == fopt::LifecyclePhase::Escape, "12e RHF enters ESCAPE");

    // ESCAPE (800 steps): check V_ee homotopy cosine 1.5 -> 1.0, #R3 held safe, exact Born!
    double prev_vee = 2.0;
    bool reanchored_on_exit = false;
    for (int k = 0; k < esc_expected; ++k) {
      const auto c = ctrl.current_control();
      CHECK(c.phase == fopt::LifecyclePhase::Escape, "stays in ESCAPE for escape_duration");
      CHECK(c.vee_scale <= prev_vee + 1e-12 && c.vee_scale >= 1.0 - 1e-12,
            "ESCAPE vee_scale monotonically decreases 1.5 -> 1.0");
      if (k == 0) CHECK(std::abs(c.vee_scale - 1.5) < 1e-12, "ESCAPE starts at s0 = 1.5");
      prev_vee = c.vee_scale;
      CHECK(!c.use_history && std::abs(c.alpha_eff - 0.20) < 1e-12, "ESCAPE keeps Path 2A alpha=0.20");
      CHECK(c.use_two_way_damping && c.hold_rprog_unity && !c.use_snr_tr,
            "ESCAPE holds #R3 r_prog=1 and disables snr_tr expansion");
      CHECK(std::abs(c.nc_max - 1.0e-3) < 1e-12, "ESCAPE holds nc at 1e-3");
      CHECK(!c.tempered_active && std::abs(c.mcmc_alpha - 2.0) < 1e-15, "ESCAPE uses exact Born");
      const auto res = ctrl.observe_step(
          {12 + k, -70.0 + 0.01 * k, ne * 0.5, 0.04, 0.6, 1.0, true, true});
      if (k == esc_expected - 1) {
        reanchored_on_exit = res.request_reanchor_r3;
      }
    }
    CHECK(ctrl.phase() == fopt::LifecyclePhase::Descent, "ESCAPE exits cleanly into DESCENT");
    CHECK(reanchored_on_exit, "ESCAPE -> DESCENT requests #R3 v_0 re-anchor");
    CHECK(std::abs(ctrl.current_control().vee_scale - 1.0) < 1e-15, "DESCENT has exact V_ee = 1.0");

    // DESCENT: verify eff_min_descent (400 on T=4000), variance-deceleration gate,
    // high-momentum cos_ema=0.96 compatibility, and hysteresis (49 quiet steps + 1 spike resets counter!):
    CHECK(ctrl.effective_min_descent_steps() == 400, "4000-step horizon gives eff_min_descent == 400");
    std::int64_t gstep = 12 + esc_expected;
    for (int k = 0; k < 400; ++k) {
      // Active-descent vpe (0.20 > 0.08) during first 400 steps with realistic momentum cos_ema=0.96:
      ctrl.observe_step({gstep++, -75.8, ne * 0.20, 0.030, 0.96, 1.0, true, true});
    }
    CHECK(ctrl.phase() == fopt::LifecyclePhase::Descent && ctrl.steady_confirm_count() == 0,
          "still in DESCENT during active descent");

    // Verify variance-deceleration holdback: while variance is plunging exponentially
    // (vpe_fast < 0.90 * vpe_slow), DESCENT MUST hold back even once vpe_slow <= 0.035 & fs_ema <= 0.025!
    bool observed_plunge_holdback = false;
    for (int k = 0; k < 200; ++k) {
      const double plunging_vpe = 0.030 * std::exp(-0.025 * static_cast<double>(k));
      ctrl.observe_step({gstep++, -75.85 - 1e-4 * k, ne * plunging_vpe, 0.008, 0.96, 1.0, true, true});
      if (ctrl.vpe_slow() <= 0.035 && ctrl.fs_ema() <= 0.025 &&
          ctrl.vpe_fast() < 0.90 * ctrl.vpe_slow()) {
        CHECK(ctrl.phase() == fopt::LifecyclePhase::Descent && ctrl.steady_confirm_count() == 0,
              "variance-deceleration gate holds DESCENT while vpe_fast < 0.90 * vpe_slow");
        observed_plunge_holdback = true;
      }
    }
    CHECK(observed_plunge_holdback, "exercised plunging-variance holdback regime");

    // Now settle at flat low variance with realistic momentum cos_ema = 0.96 (mu = 0.92..0.99)!
    // Must accumulate 49 consecutive confirm steps cleanly despite cos_ema = 0.96:
    int safety_iters = 0;
    while (ctrl.steady_confirm_count() < 49 && safety_iters < 400) {
      ctrl.observe_step({gstep++, -75.9, ne * 0.01, 0.010, 0.96, 1.0, true, true});
      ++safety_iters;
    }
    CHECK(ctrl.phase() == fopt::LifecyclePhase::Descent && ctrl.steady_confirm_count() == 49,
          "49 consecutive quiet steps accumulate cleanly even at cos_ema=0.96");
    // Inject a transient FS spike (fs_ema > 0.025) -> must reset confirmation counter to 0!
    ctrl.observe_step({gstep++, -75.9, ne * 0.01, 0.50, 0.96, 1.0, true, true});
    CHECK(ctrl.phase() == fopt::LifecyclePhase::Descent && ctrl.steady_confirm_count() == 0,
          "hysteresis resets steady_confirm_count to 0 on transient FS violation");
    // Let fs_ema relax back below 0.025 and feed 50 clean quiet steps at cos_ema = 0.96 -> STEADY_HISTORY!
    bool flushed_on_enter = false;
    for (int k = 0; k < 200 && ctrl.phase() == fopt::LifecyclePhase::Descent; ++k) {
      const auto r = ctrl.observe_step({gstep++, -75.9, ne * 0.01, 0.010, 0.96, 1.0, true, true});
      if (r.transitioned) flushed_on_enter = r.request_flush_history;
    }
    CHECK(ctrl.phase() == fopt::LifecyclePhase::SteadyHistory,
          "50 consecutive quiet steps transition DESCENT -> STEADY_HISTORY even at cos_ema=0.96");
    CHECK(flushed_on_enter, "DESCENT -> STEADY_HISTORY flushes history cleanly");

    // Check smooth alpha ramp 0.20 -> 0.45 over 100 steps in STEADY_HISTORY:
    CHECK(std::abs(ctrl.current_control().alpha_eff - 0.20) < 1e-12, "STEADY alpha starts at 0.20");
    for (int k = 0; k < 50; ++k) {
      ctrl.observe_step({gstep++, -75.90 - 0.001 * k, ne * 0.01, 0.010, 0.05, 1.0, true, true});
    }
    CHECK(std::abs(ctrl.current_control().alpha_eff - 0.325) < 1e-12, "STEADY alpha midpoint == 0.325");
    for (int k = 0; k < 50; ++k) {
      ctrl.observe_step({gstep++, -75.95 - 0.001 * k, ne * 0.01, 0.010, 0.05, 1.0, true, true});
    }
    CHECK(std::abs(ctrl.current_control().alpha_eff - 0.45) < 1e-12, "STEADY alpha reaches 0.45 at step 100");

    // Test emergency downshift STEADY_HISTORY -> DESCENT on VPE explosion (> 4x vpe_enter_steady):
    bool downshifted = false;
    bool flushed_on_down = false;
    for (int k = 0; k < 30 && !downshifted; ++k) {
      const auto r = ctrl.observe_step({gstep++, -75.5, ne * 0.50, 0.010, 0.05, 1.0, true, true});
      if (r.transitioned && r.event.to_phase == fopt::LifecyclePhase::Descent) {
        downshifted = true;
        flushed_on_down = r.request_flush_history;
      }
    }
    CHECK(downshifted && flushed_on_down,
          "STEADY_HISTORY emergency downshifts to DESCENT and flushes #R1 on >4x VPE explosion");
    CHECK(std::abs(ctrl.current_control().alpha_eff - 0.20) < 1e-12 &&
              !ctrl.current_control().use_history,
          "after downshift, alpha drops immediately to 0.20 and #R1 is OFF");
  }

  // 2f. Rolling plateau detector (declining -> no trigger; flat -> PLATEAU_BREAK -> smooth Born anneal -> POLISH)
  //     + bit-for-bit checkpoint serialization round-trip!
  {
    fopt::LifecycleOptConfig cfg{};
    cfg.enabled = true;
    cfg.probe_steps = 10;
    cfg.min_steady_steps = 40;
    cfg.plateau_window = 30;
    cfg.plateau_burst_min_steps = 40;
    cfg.plateau_burst_max_steps = 80;
    cfg.plateau_burst_frac = 0.15;
    cfg.polish_frac = 0.15;
    cfg.polish_min_steps = 40;

    fopt::LifecycleController ctrl;
    ctrl.initialize(cfg, /*n_electrons=*/42, /*total_steps=*/400, 0.20, 128, 1270000, 8);

    // PROBE (10 steps, converged) -> STEADY_HISTORY:
    for (int t = 0; t < 10; ++t) {
      ctrl.observe_step({t, -232.226, 0.26, 0.012, 0.0, 1.0, true, true});
    }
    CHECK(ctrl.phase() == fopt::LifecyclePhase::SteadyHistory, "converged start enters STEADY_HISTORY");

    // 60 steps of genuine steady energy descent (-0.001 Ha/step): plateau MUST NOT fire!
    for (int k = 0; k < 60; ++k) {
      ctrl.observe_step({10 + k, -232.226 - 0.001 * k, 0.25, 0.010, 0.0, 1.0, true, true});
    }
    CHECK(ctrl.phase() == fopt::LifecyclePhase::SteadyHistory && ctrl.plateau_bursts_used() == 0,
          "genuine energy progress does NOT falsely trigger PLATEAU_BREAK");

    // Serialize & deserialize mid-STEADY_HISTORY (with active prev_win), then continue BOTH in lockstep!
    const core::Tensor<double> snap = ctrl.serialize();
    const core::Tensor<double> snap_tr = ctrl.serialize_transitions();
    fopt::LifecycleController ctrl_rt;
    ctrl_rt.initialize(cfg, /*n_electrons=*/42, /*total_steps=*/400, 0.20, 128, 1270000, 8);
    CHECK(ctrl_rt.deserialize(snap), "LifecycleController::deserialize succeeds");
    ctrl_rt.deserialize_transitions(snap_tr);

    // Now feed flat plateau energies -> must trigger PLATEAU_BREAK, run tempered burst with smooth
    // final 25% cosine anneal back to exact Born 2.0, return to STEADY_HISTORY, then enter POLISH!
    bool saw_plateau_break = false;
    bool saw_tempered_below_2 = false;
    bool saw_exact_born_end_of_burst = false;
    bool saw_return_steady = false;
    bool saw_polish = false;
    bool rt_exact_match = true;

    for (int t = 70; t < 400; ++t) {
      const auto c1 = ctrl.current_control();
      const auto c2 = ctrl_rt.current_control();
      if (c1.phase != c2.phase || std::abs(c1.alpha_eff - c2.alpha_eff) > 1e-14 ||
          std::abs(c1.mcmc_alpha - c2.mcmc_alpha) > 1e-14 ||
          std::abs(c1.polish_progress - c2.polish_progress) > 1e-14 ||
          std::abs(c1.lr_mult - c2.lr_mult) > 1e-14) {
        rt_exact_match = false;
      }
      if (c1.phase == fopt::LifecyclePhase::PlateauBreak) {
        saw_plateau_break = true;
        if (c1.mcmc_alpha < 1.99) saw_tempered_below_2 = true;
        if (!c1.temp_in_ctrl_window && std::abs(c1.mcmc_alpha - 2.0) < 1e-12) {
          saw_exact_born_end_of_burst = true;
        }
        CHECK(c1.use_history && c1.history_len == 4, "PLATEAU_BREAK keeps #R1 history active");
      }
      if (c1.phase == fopt::LifecyclePhase::Polish) {
        saw_polish = true;
        CHECK(std::abs(c1.vee_scale - 1.0) < 1e-15 && std::abs(c1.vee_soft_eps) < 1e-15 &&
                  std::abs(c1.mcmc_alpha - 2.0) < 1e-15 && !c1.tempered_active,
              "POLISH strictly guarantees exact H and exact Born");
      }

      // Deterministic oscillating flat energy (zero net progress, nonzero variance):
      const double e_flat = -232.286 + 0.0005 * ((t % 2 == 0) ? 1.0 : -1.0);
      const double sim_ess = (c1.tempered_active) ? 0.65 : 1.0;
      fopt::LifecycleStepObservation obs{t, e_flat, 0.25, 0.010, 0.0, sim_ess, true, true};
      const auto r1 = ctrl.observe_step(obs);
      const auto r2 = ctrl_rt.observe_step(obs);
      if (r1.transitioned != r2.transitioned || r1.event.to_phase != r2.event.to_phase) {
        rt_exact_match = false;
      }
      if (r1.transitioned && r1.event.from_phase == fopt::LifecyclePhase::PlateauBreak &&
          r1.event.to_phase == fopt::LifecyclePhase::SteadyHistory) {
        saw_return_steady = true;
      }
    }
    CHECK(rt_exact_match, "serialize/deserialize produces bit-for-bit identical 330-step rollout");
    CHECK(saw_plateau_break && saw_tempered_below_2,
          "flat plateau triggers PLATEAU_BREAK with tempered alpha < 2.0");
    CHECK(saw_exact_born_end_of_burst, "last 25% of PLATEAU_BREAK anneals smoothly back to alpha == 2.0");
    CHECK(saw_return_steady, "PLATEAU_BREAK returns cleanly to STEADY_HISTORY on completion");
    CHECK(saw_polish, "final 15% enters POLISH cleanly");
  }

  // 2g. Full 20,000-step synthetic trajectory replay (ZERO overrides, realistic cos_ema=0.95, 12e RHF):
  //     walks ALL 6 phases: PROBE -> ESCAPE -> DESCENT -> STEADY_HISTORY -> PLATEAU_BREAK -> STEADY_HISTORY -> POLISH!
  {
    fopt::LifecycleOptConfig cfg{};
    cfg.enabled = true;
    fopt::LifecycleController ctrl;
    const int ne = 12;
    const std::int64_t T = 20000;
    ctrl.initialize(cfg, ne, T, 0.20, 128, 311000, 4);

    std::vector<fopt::LifecyclePhase> seq;
    seq.push_back(ctrl.phase());
    bool non_polish_lr_unity = true;
    bool polish_lr_monotonic = true;
    double prev_polish_lr = 1.0;
    double first_polish_lr = -1.0;
    double last_polish_lr = -1.0;
    for (std::int64_t t = 0; t < T; ++t) {
      const auto c = ctrl.current_control();
      CHECK(c.use_ps_clip, "12e 20k replay keeps PS-Clip ON");
      if (c.phase != fopt::LifecyclePhase::Polish) {
        if (std::abs(c.lr_mult - 1.0) > 1e-15) non_polish_lr_unity = false;
      } else {
        if (first_polish_lr < 0.0) first_polish_lr = c.lr_mult;
        if (c.lr_mult > prev_polish_lr + 1e-12) polish_lr_monotonic = false;
        prev_polish_lr = c.lr_mult;
        last_polish_lr = c.lr_mult;
      }
      double vpe = 0.010;
      double fs = 0.005;
      double e = -75.920 + 0.0005 * ((t % 2 == 0) ? 1.0 : -1.0);
      if (t < 12) {
        vpe = 30.0;  // realistic STO-3G HF C2 initial VPE
        fs = 0.068;
        e = -74.5;
      } else if (t < 912) {
        vpe = 30.0 * std::exp(-0.007 * static_cast<double>(t - 12));
        fs = 0.030;
        e = -75.0 - 0.0008 * static_cast<double>(t - 12);
      } else if (t < 2000) {
        vpe = 0.045 * std::exp(-0.002 * static_cast<double>(t - 912)) + 0.012;
        fs = 0.012;
        e = -75.85 - 0.00006 * static_cast<double>(t - 912);
      }
      const double sim_ess = c.tempered_active ? 0.68 : 1.0;
      const auto r = ctrl.observe_step({t, e, ne * vpe, fs, 0.95, sim_ess, true, true});
      if (r.transitioned) seq.push_back(r.event.to_phase);
    }
    CHECK(non_polish_lr_unity, "lr_mult == 1.0 across all non-POLISH phases (0..4)");
    CHECK(polish_lr_monotonic && std::abs(first_polish_lr - 1.0) < 1e-12 &&
              std::abs(last_polish_lr - 0.25) < 1e-12,
          "POLISH lr_mult monotonically tapers from 1.0 to 0.25 across 20k replay");
    CHECK(seq.size() >= 7, "20k-step replay traverses all 6 phases + return to steady");
    if (seq.size() >= 7) {
      CHECK(seq[0] == fopt::LifecyclePhase::Probe &&
                seq[1] == fopt::LifecyclePhase::Escape &&
                seq[2] == fopt::LifecyclePhase::Descent &&
                seq[3] == fopt::LifecyclePhase::SteadyHistory &&
                seq[4] == fopt::LifecyclePhase::PlateauBreak &&
                seq[5] == fopt::LifecyclePhase::SteadyHistory &&
                seq.back() == fopt::LifecyclePhase::Polish,
            "20k-step replay follows exact PROBE->ESCAPE->DESCENT->STEADY->PLATEAU->STEADY->POLISH sequence");
    }
    CHECK(ctrl.plateau_bursts_used() >= 2 && ctrl.plateau_bursts_used() <= 3,
          "20k-step stalled replay fires 2-3 spaced PLATEAU_BREAK bursts before POLISH");
  }

  // 2h. Exact POLISH cosine LR taper curve (1.0 -> 0.625 -> 0.25 at progress 0.0 / 0.5 / 1.0)
  //     and disabled taper when polish_lr_min_ratio == 1.0:
  {
    auto run_polish_curve = [](double r_min, double& lr_0, double& lr_mid, double& lr_1,
                               bool& all_pre_unity) {
      fopt::LifecycleOptConfig cfg{};
      cfg.enabled = true;
      cfg.allow_plateau_break = false;
      cfg.probe_steps = 10;
      cfg.polish_frac = 0.202;  // llround(0.202 * 500) = 101 -> denom = 100 -> exact 0.0 / 0.5 / 1.0
      cfg.polish_min_steps = 101;
      cfg.polish_lr_min_ratio = r_min;

      fopt::LifecycleController ctrl;
      ctrl.initialize(cfg, /*n_electrons=*/42, /*total_steps=*/500, 0.20, 128, 1270000, 8);
      all_pre_unity = true;
      lr_0 = lr_mid = lr_1 = -1.0;

      for (std::int64_t t = 0; t < 500; ++t) {
        const auto c = ctrl.current_control();
        if (c.phase != fopt::LifecyclePhase::Polish) {
          if (std::abs(c.lr_mult - 1.0) > 1e-15) all_pre_unity = false;
        } else {
          if (std::abs(c.polish_progress - 0.0) < 1e-15) lr_0 = c.lr_mult;
          if (std::abs(c.polish_progress - 0.5) < 1e-15) lr_mid = c.lr_mult;
          if (std::abs(c.polish_progress - 1.0) < 1e-15) lr_1 = c.lr_mult;
        }
        ctrl.observe_step({t, -232.226, 0.25, 0.010, 0.0, 1.0, true, true});
      }
    };

    double lr_0 = 0.0, lr_mid = 0.0, lr_1 = 0.0;
    bool pre_ok = false;
    run_polish_curve(0.25, lr_0, lr_mid, lr_1, pre_ok);
    CHECK(pre_ok, "polish_lr_min_ratio=0.25 keeps lr_mult == 1.0 before POLISH");
    CHECK(std::abs(lr_0 - 1.0) < 1e-12, "POLISH cosine lr_mult(0.0) == 1.0");
    CHECK(std::abs(lr_mid - 0.625) < 1e-12, "POLISH cosine lr_mult(0.5) == 0.625");
    CHECK(std::abs(lr_1 - 0.25) < 1e-12, "POLISH cosine lr_mult(1.0) == 0.25");

    double lr1_0 = 0.0, lr1_mid = 0.0, lr1_1 = 0.0;
    bool pre1_ok = false;
    run_polish_curve(1.0, lr1_0, lr1_mid, lr1_1, pre1_ok);
    CHECK(pre1_ok && std::abs(lr1_0 - 1.0) < 1e-12 && std::abs(lr1_mid - 1.0) < 1e-12 &&
              std::abs(lr1_1 - 1.0) < 1e-12,
          "polish_lr_min_ratio=1.0 keeps lr_mult == 1.0 throughout POLISH");
  }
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
  const int gpu_id = pick_gpu_id();
  std::printf("=== Running Full-Lifecycle Auto-Phase EK-SPRING Tests (GPU %d) ===\n", gpu_id);
  test_lifecycle_config_and_validation();
  test_lifecycle_state_machine();
  test_r3_safe_hold_and_optimizer_overrides(gpu_id);
  test_gpu_e2e_lifecycle(gpu_id);

  if (g_fail == 0) {
    std::printf("=== ALL LIFECYCLE CONTROLLER TESTS PASSED ===\n");
    return 0;
  }
  std::fprintf(stderr, "=== LIFECYCLE CONTROLLER TESTS FAILED (%d failures) ===\n", g_fail);
  return 1;
}
