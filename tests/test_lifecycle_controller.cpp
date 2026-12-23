// Pure-CPU unit tests for Full-Lifecycle Auto-Phase EK-SPRING config, validation,
// and LifecycleController state machine (`optim.optimizer = "lifecycle_ekspring"` / `optim.lifecycle.*`).

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "ferminet/core/tensor.hpp"
#include "ferminet/opt/config.hpp"
#include "ferminet/opt/lifecycle_controller.hpp"

namespace {

using namespace ferminet;
namespace fopt = ferminet::opt;

int g_fail = 0;

#define CHECK(cond, msg)                                                                   \
  do {                                                                                     \
    if (!(cond)) {                                                                         \
      std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg));               \
      ++g_fail;                                                                            \
    }                                                                                      \
  } while (0)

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
    const int h_benz = fopt::LifecycleController::compute_capped_history_len(
        4, 128, 1270000, 8, 6.0, 140ULL << 30);
    CHECK(h_benz == 4, "VRAM cap keeps H=4 on 1.27M FP64 Benzene under 6 GiB budget");

    const int h_big = fopt::LifecycleController::compute_capped_history_len(
        4, 128, 2500000, 8, 6.0, 140ULL << 30);
    CHECK(h_big == 2, "VRAM cap reduces H=4 -> 2 on 2.5M FP64 model");

    const int h_huge = fopt::LifecycleController::compute_capped_history_len(
        4, 128, 8000000, 8, 6.0, 140ULL << 30);
    CHECK(h_huge == 0, "VRAM cap disables history (H=0) when 1 slot exceeds 6 GiB budget");

    const int h_tight = fopt::LifecycleController::compute_capped_history_len(
        4, 128, 1270000, 4, 6.0, 3ULL << 30);
    CHECK(h_tight == 1, "VRAM cap honors free_vram/3 safeguard on constrained GPU");

    const int h_tiny_model = fopt::LifecycleController::compute_capped_history_len(
        4, 1, 1, 4, 16.0, 0);
    CHECK(h_tiny_model == 4, "VRAM cap avoids 32-bit int overflow on tiny model / huge budget");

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

  // 2b. Long-horizon caps & electron-gated PS-Clip:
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

  // 2c. Probe classification — converged 42e Benzene checkpoint (with 1 outlier spike):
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
      obs.energy_var = (t == 3) ? 500.0 : 0.26;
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

  // 2d. Probe classification — RHF vs extreme explosion vs tiny 4e:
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

  // 2d-bis. False-downshift immunity & consecutive confirmation:
  {
    fopt::LifecycleOptConfig cfg{};
    cfg.enabled = true;
    cfg.allow_plateau_break = false;
    fopt::LifecycleController ctrl;
    ctrl.initialize(cfg, /*n_electrons=*/42, /*total_steps=*/2000, 0.20, 128, 1270000, 8);
    for (int t = 0; t < 12; ++t) {
      ctrl.observe_step({t, -232.226, 42.0 * 0.006, 0.012, 0.0, 1.0, true, true});
    }
    CHECK(ctrl.phase() == fopt::LifecyclePhase::SteadyHistory, "converged 42e starts in STEADY_HISTORY");
    int gstep = 12;
    for (int k = 0; k < 60; ++k) {
      ctrl.observe_step({gstep++, -232.226, 42.0 * 0.006, 0.010, 0.0, 1.0, true, true});
    }
    ctrl.observe_step({gstep++, -232.226, 42.0 * 0.290, 0.010, 0.0, 1.0, true, true});
    ctrl.observe_step({gstep++, -232.226, 42.0 * 0.0055, 0.010, 0.0, 1.0, true, true});
    CHECK(ctrl.phase() == fopt::LifecyclePhase::SteadyHistory && ctrl.downshift_confirm_count() == 0,
          "single Benzene S4 outlier spike (0.290) does NOT falsely downshift STEADY_HISTORY");

    ctrl.observe_step({gstep++, -232.0, 42.0 * 1.20, 0.010, 0.0, 1.0, true, true});
    ctrl.observe_step({gstep++, -232.0, 42.0 * 0.08, 0.010, 0.0, 1.0, true, true});
    CHECK(ctrl.phase() == fopt::LifecyclePhase::SteadyHistory && ctrl.downshift_confirm_count() == 2,
          "2 consecutive blown steps wait for 3rd confirmation step");
    for (int k = 0; k < 20; ++k) {
      ctrl.observe_step({gstep++, -232.226, 42.0 * 0.006, 0.010, 0.0, 1.0, true, true});
    }
    CHECK(ctrl.phase() == fopt::LifecyclePhase::SteadyHistory && ctrl.downshift_confirm_count() == 0,
          "transient 2-step spike recovers without false downshift");

    bool downshifted_3 = false;
    for (int k = 0; k < 3; ++k) {
      const auto r = ctrl.observe_step({gstep++, -231.0, 42.0 * 3.0, 0.010, 0.0, 1.0, true, true});
      if (r.transitioned && r.event.to_phase == fopt::LifecyclePhase::Descent) downshifted_3 = true;
    }
    CHECK(downshifted_3 && ctrl.phase() == fopt::LifecyclePhase::Descent,
          "3 consecutive blown steps reliably trigger emergency downshift");
  }

  // 2d-ter. Deserialize VRAM-cap downgrade & NaN sanitization:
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

    fopt::LifecycleController small_gpu;
    small_gpu.initialize(cfg, /*n_electrons=*/42, /*total_steps=*/1000, 0.20, 128, 1270000, 4, 3ULL << 30);
    CHECK(small_gpu.deserialize(snap), "deserialize onto constrained GPU succeeds");
    CHECK(small_gpu.capped_history_len() == 1 && small_gpu.current_control().history_len == 1,
          "deserialize caps restored H=4 down to local GPU limit H=1 (prevents cross-GPU OOM)");

    fopt::LifecycleController tiny_gpu;
    tiny_gpu.initialize(cfg, /*n_electrons=*/42, /*total_steps=*/1000, 0.20, 128, 1270000, 4, 1ULL << 30);
    CHECK(tiny_gpu.deserialize(snap), "deserialize onto tiny GPU succeeds");
    CHECK(tiny_gpu.capped_history_len() == 0 && !tiny_gpu.current_control().use_history,
          "deserialize disables history (H=0) when local GPU cannot fit 1 slot");

    core::Tensor<double> corrupt = snap;
    corrupt[6] = std::numeric_limits<double>::quiet_NaN();
    corrupt[15] = std::numeric_limits<double>::quiet_NaN();
    corrupt[23] = std::numeric_limits<double>::quiet_NaN();
    corrupt[29] = std::numeric_limits<double>::infinity();
    fopt::LifecycleController sanitized;
    sanitized.initialize(cfg, /*n_electrons=*/42, /*total_steps=*/1000, 0.20, 128, 1270000, 4, 140ULL << 30);
    CHECK(sanitized.deserialize(corrupt), "deserialize sanitizes corrupted NaN/Inf fields safely");
    CHECK(std::isfinite(sanitized.base_alpha()) && std::isfinite(sanitized.last_cos_ema()) &&
              std::isfinite(sanitized.current_temp_alpha()) &&
              std::isfinite(sanitized.current_control().alpha_eff),
          "all restored control floats remain strictly finite after NaN sanitization");
  }

  // 2e. Full from-scratch RHF lifecycle:
  {
    fopt::LifecycleOptConfig cfg{};
    cfg.enabled = true;
    fopt::LifecycleController ctrl;
    const int ne = 12;
    const std::int64_t T = 4000;
    ctrl.initialize(cfg, ne, T, 0.20, 128, 500000, 4);
    const std::int64_t esc_expected = ctrl.escape_steps();
    CHECK(esc_expected == 800, "4000-step horizon gives escape_steps == 800");

    for (int t = 0; t < 12; ++t) {
      ctrl.observe_step({t, -75.0, ne * 0.8, 0.06, 0.3, 1.0, true, true});
    }
    CHECK(ctrl.phase() == fopt::LifecyclePhase::Escape, "12e RHF enters ESCAPE");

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

    CHECK(ctrl.effective_min_descent_steps() == 400, "4000-step horizon gives eff_min_descent == 400");
    std::int64_t gstep = 12 + esc_expected;
    for (int k = 0; k < 400; ++k) {
      ctrl.observe_step({gstep++, -75.8, ne * 0.20, 0.030, 0.96, 1.0, true, true});
    }
    CHECK(ctrl.phase() == fopt::LifecyclePhase::Descent && ctrl.steady_confirm_count() == 0,
          "still in DESCENT during active descent");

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

    int safety_iters = 0;
    while (ctrl.steady_confirm_count() < 49 && safety_iters < 400) {
      ctrl.observe_step({gstep++, -75.9, ne * 0.01, 0.010, 0.96, 1.0, true, true});
      ++safety_iters;
    }
    CHECK(ctrl.phase() == fopt::LifecyclePhase::Descent && ctrl.steady_confirm_count() == 49,
          "49 consecutive quiet steps accumulate cleanly even at cos_ema=0.96");
    ctrl.observe_step({gstep++, -75.9, ne * 0.01, 0.50, 0.96, 1.0, true, true});
    CHECK(ctrl.phase() == fopt::LifecyclePhase::Descent && ctrl.steady_confirm_count() == 0,
          "hysteresis resets steady_confirm_count to 0 on transient FS violation");
    bool flushed_on_enter = false;
    for (int k = 0; k < 200 && ctrl.phase() == fopt::LifecyclePhase::Descent; ++k) {
      const auto r = ctrl.observe_step({gstep++, -75.9, ne * 0.01, 0.010, 0.96, 1.0, true, true});
      if (r.transitioned) flushed_on_enter = r.request_flush_history;
    }
    CHECK(ctrl.phase() == fopt::LifecyclePhase::SteadyHistory,
          "50 consecutive quiet steps transition DESCENT -> STEADY_HISTORY even at cos_ema=0.96");
    CHECK(flushed_on_enter, "DESCENT -> STEADY_HISTORY flushes history cleanly");

    CHECK(std::abs(ctrl.current_control().alpha_eff - 0.20) < 1e-12, "STEADY alpha starts at 0.20");
    for (int k = 0; k < 50; ++k) {
      ctrl.observe_step({gstep++, -75.90 - 0.001 * k, ne * 0.01, 0.010, 0.05, 1.0, true, true});
    }
    CHECK(std::abs(ctrl.current_control().alpha_eff - 0.325) < 1e-12, "STEADY alpha midpoint == 0.325");
    for (int k = 0; k < 50; ++k) {
      ctrl.observe_step({gstep++, -75.95 - 0.001 * k, ne * 0.01, 0.010, 0.05, 1.0, true, true});
    }
    CHECK(std::abs(ctrl.current_control().alpha_eff - 0.45) < 1e-12, "STEADY alpha reaches 0.45 at step 100");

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

  // 2f. Rolling plateau detector + checkpoint serialization round-trip:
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

    for (int t = 0; t < 10; ++t) {
      ctrl.observe_step({t, -232.226, 0.26, 0.012, 0.0, 1.0, true, true});
    }
    CHECK(ctrl.phase() == fopt::LifecyclePhase::SteadyHistory, "converged start enters STEADY_HISTORY");

    for (int k = 0; k < 60; ++k) {
      ctrl.observe_step({10 + k, -232.226 - 0.001 * k, 0.25, 0.010, 0.0, 1.0, true, true});
    }
    CHECK(ctrl.phase() == fopt::LifecyclePhase::SteadyHistory && ctrl.plateau_bursts_used() == 0,
          "genuine energy progress does NOT falsely trigger PLATEAU_BREAK");

    const core::Tensor<double> snap = ctrl.serialize();
    const core::Tensor<double> snap_tr = ctrl.serialize_transitions();
    fopt::LifecycleController ctrl_rt;
    ctrl_rt.initialize(cfg, /*n_electrons=*/42, /*total_steps=*/400, 0.20, 128, 1270000, 8);
    CHECK(ctrl_rt.deserialize(snap), "LifecycleController::deserialize succeeds");
    ctrl_rt.deserialize_transitions(snap_tr);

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

  // 2g. Full 20,000-step synthetic trajectory replay:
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
        vpe = 30.0;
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

  // 2h. Exact POLISH cosine LR taper curve:
  {
    auto run_polish_curve = [](double r_min, double& lr_0, double& lr_mid, double& lr_1,
                               bool& all_pre_unity) {
      fopt::LifecycleOptConfig cfg{};
      cfg.enabled = true;
      cfg.allow_plateau_break = false;
      cfg.probe_steps = 10;
      cfg.polish_frac = 0.202;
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

}  // namespace

int main() {
  test_lifecycle_config_and_validation();
  test_lifecycle_state_machine();
  if (g_fail > 0) {
    std::fprintf(stderr, "FAILED %d checks in test_lifecycle_controller\n", g_fail);
    return 1;
  }
  std::printf("ALL test_lifecycle_controller checks PASSED\n");
  return 0;
}
