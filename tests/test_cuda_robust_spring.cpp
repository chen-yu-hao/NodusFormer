// =============================================================================
// tests/test_cuda_robust_spring.cpp
//
// Comprehensive unit & tiny end-to-end smoke tests for the 3 zero-extra-E_L-cost
// robust & adaptive SR breakthroughs on BOTH GpuSpringOptimizer & GpuEkSpringOptimizer:
//   #1. PS-Clip / Huber-IRLS Joint Score+Energy Robust Weighting (+ AdaptiveVarState)
//   #3. Multi-Shift LOO/GCV Spectral Filtering (MS-SR) + PRIME-SR Adaptive Momentum
//   #4. Fubini-Study Preconditioned Langevin (FS-SGLD) + Cyclical SGDR Best-Basin Restore
// =============================================================================

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "ferminet/core/rng.hpp"
#include "ferminet/cuda/opt.hpp"
#include "ferminet/cuda/trainer.hpp"
#include "ferminet/opt/config.hpp"
#include "ferminet/opt/optimizers.hpp"

namespace {

using namespace ferminet;
using namespace ferminet::opt;
using namespace ferminet::cuda;
using namespace ferminet::cuda::opt;

#define REQUIRE_TRUE(cond, msg)                                                          \
  do {                                                                                   \
    if (!(cond)) {                                                                       \
      std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, (msg));             \
      std::exit(1);                                                                      \
    }                                                                                    \
  } while (0)

double max_abs_diff(const double* a, const double* b, std::size_t n) {
  double m = 0.0;
  for (std::size_t i = 0; i < n; ++i) {
    const double d = std::abs(a[i] - b[i]);
    if (!std::isfinite(d)) return std::numeric_limits<double>::infinity();
    if (d > m) m = d;
  }
  return m;
}

template <typename T>
std::vector<double> download_as_f64(CudaContext& ctx, const DeviceBuffer<T>& buf) {
  std::vector<T> tmp(buf.size());
  buf.download(tmp.data(), buf.size(), ctx.stream());
  ctx.synchronize();
  std::vector<double> out(tmp.size());
  for (std::size_t i = 0; i < tmp.size(); ++i) out[i] = static_cast<double>(tmp[i]);
  return out;
}

template <typename T>
DeviceBuffer<T> upload_from_f64(CudaContext& ctx, const std::vector<double>& src) {
  std::vector<T> tmp(src.size());
  for (std::size_t i = 0; i < src.size(); ++i) tmp[i] = static_cast<T>(src[i]);
  DeviceBuffer<T> buf;
  buf.upload(tmp.data(), tmp.size(), ctx.stream());
  return buf;
}

/// Build synthetic disjoint DenseKronecker + Diagonal blocks + matching KFAC stats for EK-SPRING tests.
struct SyntheticEkProblem {
  std::size_t P = 0;
  std::vector<ParamBlockMeta> blocks;
  std::vector<double> init_p;
  std::vector<double> A0, G0, A1, G1, diag2;
};

SyntheticEkProblem make_synthetic_ek_problem(std::uint64_t seed) {
  SyntheticEkProblem prob;
  // Block 0: DenseKronecker 8x6 with bias (in=8 -> d_a=9, out=6 -> 54 params)
  ParamBlockMeta b0;
  b0.name = "layer0";
  b0.kfac_type = ParamBlockType::DenseKronecker;
  b0.offset = 0;
  b0.in_dim = 8;
  b0.out_dim = 6;
  b0.has_bias = true;
  b0.bias_offset = 48;
  b0.size = 54;
  // Block 1: DenseKronecker 6x4 no bias (24 params)
  ParamBlockMeta b1;
  b1.name = "layer1";
  b1.kfac_type = ParamBlockType::DenseKronecker;
  b1.offset = 54;
  b1.in_dim = 6;
  b1.out_dim = 4;
  b1.has_bias = false;
  b1.size = 24;
  // Block 2: Diagonal (18 params)
  ParamBlockMeta b2;
  b2.name = "jastrow";
  b2.kfac_type = ParamBlockType::Diagonal;
  b2.offset = 78;
  b2.size = 18;

  prob.blocks = {b0, b1, b2};
  prob.P = 96;

  core::PCG64 rng(seed);
  prob.init_p.resize(prob.P);
  for (double& x : prob.init_p) x = 0.2 * rng.normal();

  auto make_spd = [&](std::size_t n) {
    std::vector<double> M(n * n, 0.0);
    std::vector<double> R(n * n, 0.0);
    for (double& v : R) v = rng.normal();
    for (std::size_t i = 0; i < n; ++i) {
      for (std::size_t j = 0; j < n; ++j) {
        double s = (i == j) ? 0.5 : 0.0;
        for (std::size_t k = 0; k < n; ++k) s += R[i * n + k] * R[j * n + k] / static_cast<double>(n);
        M[i * n + j] = s;
      }
    }
    return M;
  };
  prob.A0 = make_spd(9);
  prob.G0 = make_spd(6);
  prob.A1 = make_spd(6);
  prob.G1 = make_spd(4);
  prob.diag2.resize(18);
  for (double& d : prob.diag2) d = 0.2 + std::abs(rng.normal());
  return prob;
}

template <typename T>
struct SyntheticKfacGpu {
  DeviceBuffer<T> dA0, dG0, dA1, dG1, dD2;
  std::vector<GpuKfacBlockInput<T>> inputs;
};

template <typename T>
SyntheticKfacGpu<T> upload_synthetic_kfac(CudaContext& ctx, const SyntheticEkProblem& prob) {
  SyntheticKfacGpu<T> out;
  out.dA0 = upload_from_f64<T>(ctx, prob.A0);
  out.dG0 = upload_from_f64<T>(ctx, prob.G0);
  out.dA1 = upload_from_f64<T>(ctx, prob.A1);
  out.dG1 = upload_from_f64<T>(ctx, prob.G1);
  out.dD2 = upload_from_f64<T>(ctx, prob.diag2);
  out.inputs.resize(3);
  out.inputs[0].d_A = out.dA0.data();
  out.inputs[0].d_G = out.dG0.data();
  out.inputs[1].d_A = out.dA1.data();
  out.inputs[1].d_G = out.dG1.data();
  out.inputs[2].d_diag = out.dD2.data();
  return out;
}

// =============================================================================
// Test 1: Config CLI Overrides, Validation, JSON Round-Trip & Default-Off Check
// =============================================================================

void test_config_and_schedule() {
  FermiNetConfig def_cfg;
  REQUIRE_TRUE(!def_cfg.optim.robust.any_enabled(),
               "Default RobustOptConfig must have all features disabled");
  def_cfg.sync_subconfigs();
  REQUIRE_TRUE(!def_cfg.optim.spring.robust.any_enabled(),
               "Default SpringConfig.robust must be disabled");
  REQUIRE_TRUE(!def_cfg.optim.ekspring.robust.any_enabled(),
               "Default EkSpringConfig.robust must be disabled");

  FermiNetConfig cfg = presets::make_atom("He");
  cfg.optim.optimizer = "spring";
  cfg.apply_cli_override("--config.optim.robust.ps_clip=true");
  cfg.apply_cli_override("--config.optim.robust.ps_clip_c_o=4.5");
  cfg.apply_cli_override("--config.optim.robust.ps_clip_c_e=5.5");
  cfg.apply_cli_override("--config.optim.robust.ps_clip_ess_min=0.88");
  cfg.apply_cli_override("--config.optim.robust.ms_sr=true");
  cfg.apply_cli_override("--config.optim.robust.ms_sr_k=5");
  cfg.apply_cli_override("--config.optim.robust.ms_sr_lambda_min=2e-6");
  cfg.apply_cli_override("--config.optim.robust.ms_sr_use_gcv=true");
  cfg.apply_cli_override("--config.optim.robust.prime_momentum=true");
  cfg.apply_cli_override("--config.optim.robust.prime_c0=0.3");
  cfg.apply_cli_override("--config.optim.robust.prime_mu_max=0.97");
  cfg.apply_cli_override("--config.optim.robust.prime_beta=0.25");
  cfg.apply_cli_override("--config.optim.robust.prime_restart_cos=-0.15");
  cfg.apply_cli_override("--config.optim.robust.prime_restart_factor=0.3");
  cfg.apply_cli_override("--config.optim.robust.fs_sgld=true");
  cfg.apply_cli_override("--config.optim.robust.fs_sgld_sigma0=0.4");
  cfg.apply_cli_override("--config.optim.robust.fs_sgld_max_radius=0.025");
  cfg.apply_cli_override("--config.optim.robust.fs_sgld_polish_frac=0.35");
  cfg.apply_cli_override("--config.optim.robust.sgdr_cycles=3");
  cfg.apply_cli_override("--config.optim.robust.sgdr_cycle_mult=1.5");
  cfg.apply_cli_override("--config.optim.robust.sgdr_lr_min_ratio=0.15");
  cfg.apply_cli_override("--config.optim.robust.sgdr_reset_velocity=true");
  cfg.apply_cli_override("--config.optim.robust.sgdr_best_restore=true");
  cfg.apply_cli_override("--config.optim.robust.sgdr_ema_alpha=0.12");
  cfg.apply_cli_override("--config.optim.robust.sgdr_eval_warmup=3");
  cfg.apply_cli_override("--config.optim.robust.total_iterations=120");
  cfg.sync_subconfigs();
  cfg.validate();

  const std::string js = cfg.to_json();
  const FermiNetConfig rt = FermiNetConfig::from_json(js);
  rt.validate();
  REQUIRE_TRUE(rt.optim.robust.ps_clip == true, "JSON round-trip ps_clip");
  REQUIRE_TRUE(std::abs(rt.optim.robust.ps_clip_c_o - 4.5) < 1e-12, "JSON round-trip c_o");
  REQUIRE_TRUE(std::abs(rt.optim.robust.ps_clip_c_e - 5.5) < 1e-12, "JSON round-trip c_e");
  REQUIRE_TRUE(rt.optim.robust.ms_sr == true && rt.optim.robust.ms_sr_k == 5, "JSON round-trip ms_sr");
  REQUIRE_TRUE(rt.optim.robust.ms_sr_use_gcv == true, "JSON round-trip ms_sr_use_gcv");
  REQUIRE_TRUE(rt.optim.robust.prime_momentum == true, "JSON round-trip prime_momentum");
  REQUIRE_TRUE(std::abs(rt.optim.robust.prime_c0 - 0.3) < 1e-12, "JSON round-trip prime_c0");
  REQUIRE_TRUE(rt.optim.robust.fs_sgld == true, "JSON round-trip fs_sgld");
  REQUIRE_TRUE(std::abs(rt.optim.robust.fs_sgld_sigma0 - 0.4) < 1e-12, "JSON round-trip sigma0");
  REQUIRE_TRUE(rt.optim.robust.sgdr_cycles == 3 && rt.optim.robust.sgdr_best_restore == true,
               "JSON round-trip sgdr");
  REQUIRE_TRUE(rt.optim.spring.robust.ps_clip && rt.optim.ekspring.robust.ms_sr,
               "sync_subconfigs must propagate robust config to spring & ekspring");

  // Validation error checks:
  auto expect_invalid = [](const FermiNetConfig& c, const char* msg) {
    bool threw = false;
    try {
      c.validate();
    } catch (const std::invalid_argument&) {
      threw = true;
    }
    REQUIRE_TRUE(threw, msg);
  };
  {
    FermiNetConfig bad = cfg;
    bad.optim.robust.ms_sr_k = 0;
    expect_invalid(bad, "validate() must reject ms_sr_k = 0");
  }
  {
    FermiNetConfig bad = cfg;
    bad.optim.optimizer = "adam_ekspring";
    expect_invalid(bad, "validate() must reject optim.robust.* with adam_ekspring");
  }
  {
    FermiNetConfig bad = cfg;
    bad.optim.optimizer = "kfac";
    expect_invalid(bad, "validate() must reject optim.robust.* with kfac");
  }
  {
    FermiNetConfig cpx = presets::make_atom("He");
    cpx.optim.optimizer = "spring";
    cpx.network.complex_output = true;
    cpx.optim.robust.ps_clip = true;
    cpx.sync_subconfigs();
    cpx.validate();  // ps_clip on complex SPRING is supported!
    cpx.optim.robust.ms_sr = true;
    expect_invalid(cpx, "validate() must reject ms_sr on complex wavefunctions");
  }

  // SGDR schedule check: 3 cycles over 90 steps, final polish cycle must have sigma_fs == 0!
  RobustOptConfig sc;
  sc.fs_sgld = true;
  sc.fs_sgld_sigma0 = 0.5;
  sc.sgdr_cycles = 3;
  sc.sgdr_cycle_mult = 1.5;
  sc.sgdr_lr_min_ratio = 0.1;
  sc.total_iterations = 90;
  int cycle_starts = 0;
  int polish_steps = 0;
  for (std::int64_t t = 0; t < 90; ++t) {
    const auto s = eval_sgdr_schedule(t, 90, sc);
    if (s.is_cycle_start) {
      ++cycle_starts;
      REQUIRE_TRUE(std::abs(s.lr_mult - 1.0) < 1e-12, "SGDR cycle start must restore lr_mult=1");
    }
    if (s.is_polish_cycle) {
      ++polish_steps;
      REQUIRE_TRUE(s.sigma_fs == 0.0, "Final SGDR polish cycle must have sigma_fs == 0");
    }
  }
  REQUIRE_TRUE(cycle_starts == 2, "3 SGDR cycles must have exactly 2 restarts");
  REQUIRE_TRUE(polish_steps > 20, "Final SGDR polish cycle must have significant length");
  std::printf("[PASS] 1. Config CLI/JSON round-trip, validation & SGDR schedule\n");
}

// =============================================================================
// Test 2: #1 PS-Clip Zero-Variance, Outlier Rejection, Exact Parity & AdaptiveVar
// =============================================================================

void test_ps_clip_and_adaptive_var(CudaContext& ctx) {
  const std::size_t B = 64;
  const std::size_t P = 96;
  core::PCG64 rng(202601);

  std::vector<double> p0(P), O_clean(B * P), E_clean(B);
  for (double& x : p0) x = 0.1 * rng.normal();
  for (double& x : O_clean) x = rng.normal();
  for (std::size_t b = 0; b < B; ++b) E_clean[b] = -2.9 + 0.1 * rng.normal();

  // 2a. Strict Zero-Variance Preservation at Eigenstates (`E_L == const` with 1000x score outlier!)
  std::vector<double> O_spike = O_clean;
  for (std::size_t j = 0; j < P; ++j) O_spike[0 * P + j] *= 1000.0;  // huge nodal 1/Psi spike!
  std::vector<double> E_const(B, -2.903724);

  for (double gauge_w : {0.0, 1.0}) {
    SpringConfig cfg;
    cfg.lr = {0.05, 0.0, 10000.0};
    cfg.momentum = {0.9, 0.9, 0};
    cfg.damping = {1.0e-3, DampingMode::Fixed, 1e-5, 1.0, 0.0, 10000.0, 1e-3, 0.95};
    cfg.gram.mean_score_weight = gauge_w;
    cfg.norm_constraint = 1.0e-3;
    cfg.robust.ps_clip = true;
    cfg.robust.ps_clip_c_o = 4.5;
    cfg.robust.ps_clip_c_e = 5.0;
    cfg.robust.ps_clip_ess_min = 0.85;

    GpuSpringOptimizer<double> opt(cfg);
    auto dp = upload_from_f64<double>(ctx, p0);
    auto dO = upload_from_f64<double>(ctx, O_spike);
    auto dE = upload_from_f64<double>(ctx, E_const);
    opt.init(ctx, P, dp.data());
    const auto st = opt.step_inplace(ctx, dp.data(), dO.matrix_view(B, P), dE.data());
    const auto p_out = download_as_f64(ctx, dp);
    const auto ost = opt.download_state(ctx);
    REQUIRE_TRUE(!st.nan_rolled_back && std::isfinite(st.step_norm), "PS-Clip eigenstate finite");
    REQUIRE_TRUE(max_abs_diff(p_out.data(), p0.data(), P) < 1e-13,
                 "PS-Clip SPRING must strictly preserve zero variance at eigenstates");
    double phi_max = 0.0;
    for (double v : ost.phi) phi_max = std::max(phi_max, std::abs(v));
    REQUIRE_TRUE(phi_max < 1e-13, "PS-Clip SPRING phi must be 0 at eigenstates");
    REQUIRE_TRUE(st.ps_clip_ess_ratio >= 0.85 - 1e-9,
                 "PS-Clip ESS safeguard must keep ESS/B >= 0.85");
  }

  // 2b. Exact Algebraic Equivalence: PS-Clip fast O(B^2) `(I - u u^T) Q` vs explicit weighted SPRING
  {
    std::vector<double> E_spike = E_clean;
    E_spike[1] = -2.9 + 500.0;  // huge energy outlier on walker 1!

    // Compute exact Huber-IRLS weights independently on host (with beta=0 so D_t = I):
    std::vector<double> mu_raw(P, 0.0);
    for (std::size_t b = 0; b < B; ++b)
      for (std::size_t j = 0; j < P; ++j) mu_raw[j] += O_spike[b * P + j] / static_cast<double>(B);
    std::vector<double> s_norm(B, 0.0);
    for (std::size_t b = 0; b < B; ++b) {
      double s2 = 0.0;
      for (std::size_t j = 0; j < P; ++j) {
        const double d = O_spike[b * P + j] - mu_raw[j];
        s2 += d * d;
      }
      s_norm[b] = std::sqrt(s2);
    }
    // Replicate Huber-IRLS thresholds:
    auto med = [](std::vector<double> v) {
      const std::size_t h = v.size() / 2;
      std::nth_element(v.begin(), v.begin() + static_cast<std::ptrdiff_t>(h), v.end());
      double m = v[h];
      if (v.size() % 2 == 0) m = 0.5 * (m + *std::max_element(v.begin(), v.begin() + static_cast<std::ptrdiff_t>(h)));
      return m;
    };
    const double med_e = med(E_spike);
    double tv_e = 0.0;
    for (double e : E_spike) tv_e += std::abs(e - med_e) / static_cast<double>(B);
    const double tau_e = 5.0 * tv_e;
    const double med_s = med(s_norm);
    std::vector<double> dev_s(B);
    for (std::size_t b = 0; b < B; ++b) dev_s[b] = std::abs(s_norm[b] - med_s);
    const double mad_s = std::max(med(dev_s), 1e-6 * med_s);
    const double tau_s = med_s + 5.0 * 1.4826 * mad_s;
    std::vector<double> p_tilde(B, 0.0);
    double wsum = 0.0;
    for (std::size_t b = 0; b < B; ++b) {
      const double wo = std::min(1.0, (tau_s * tau_s) / std::max(s_norm[b] * s_norm[b], 1e-30));
      const double de = E_spike[b] - med_e;
      const double we = std::min(1.0, (tau_e * tau_e) / std::max(de * de, 1e-30));
      p_tilde[b] = wo * we;
      wsum += p_tilde[b];
    }
    for (double& w : p_tilde) w /= wsum;

    for (double gauge_w : {0.0, 1.0}) {
      SpringConfig cfg_ps;
      cfg_ps.lr = {0.05, 0.0, 10000.0};
      cfg_ps.momentum = {0.0, 0.0, 0};
      cfg_ps.precond.beta = 0.0;  // D_t = I so explicit-weight SPRING uses identical D_t
      cfg_ps.damping = {1.0e-3, DampingMode::Fixed, 1e-5, 1.0, 0.0, 10000.0, 1e-3, 0.95};
      cfg_ps.gram.mean_score_weight = gauge_w;
      cfg_ps.norm_constraint = 1.0e-3;
      cfg_ps.clip_local_energy = 5.0;
      cfg_ps.clip_from_median = true;
      cfg_ps.robust.ps_clip = true;
      cfg_ps.robust.ps_clip_c_o = 5.0;
      cfg_ps.robust.ps_clip_c_e = 5.0;
      cfg_ps.robust.ps_clip_ess_min = 0.85;

      SpringConfig cfg_ref = cfg_ps;
      cfg_ref.robust.ps_clip = false;

      GpuSpringOptimizer<double> opt_ps(cfg_ps);
      GpuSpringOptimizer<double> opt_ref(cfg_ref);
      auto dp_ps = upload_from_f64<double>(ctx, p0);
      auto dp_ref = upload_from_f64<double>(ctx, p0);
      auto dO_ps = upload_from_f64<double>(ctx, O_spike);
      auto dO_ref = upload_from_f64<double>(ctx, O_spike);
      auto dE = upload_from_f64<double>(ctx, E_spike);
      auto dw_ref = upload_from_f64<double>(ctx, p_tilde);

      opt_ps.init(ctx, P, dp_ps.data());
      opt_ref.init(ctx, P, dp_ref.data());
      const auto st_ps = opt_ps.step_inplace(ctx, dp_ps.data(), dO_ps.matrix_view(B, P), dE.data());
      const auto st_ref =
          opt_ref.step_inplace(ctx, dp_ref.data(), dO_ref.matrix_view(B, P), dE.data(), dw_ref.data());
      const auto p_ps = download_as_f64(ctx, dp_ps);
      const auto p_ref = download_as_f64(ctx, dp_ref);
      const double err = max_abs_diff(p_ps.data(), p_ref.data(), P);
      REQUIRE_TRUE(!st_ps.nan_rolled_back && !st_ref.nan_rolled_back, "PS-Clip parity finite");
      REQUIRE_TRUE(err < 1.0e-10,
                   "PS-Clip fast O(B^2) algebraic re-centering must match explicit weighted SPRING to <1e-10");
      REQUIRE_TRUE(st_ps.ps_clip_ess_ratio >= 0.85, "PS-Clip ESS/B >= 0.85");
    }

    // Also test ESS safeguard: set aggressive c_o = 0.05 with moderately spread score norms
    // and verify safeguard automatically raises c_O so ESS/B >= 0.85!
    SpringConfig cfg_ess;
    cfg_ess.lr = {0.05, 0.0, 10000.0};
    cfg_ess.momentum = {0.0, 0.0, 0};
    cfg_ess.robust.ps_clip = true;
    cfg_ess.robust.ps_clip_c_o = 0.05;
    cfg_ess.robust.ps_clip_c_e = 5.0;
    cfg_ess.robust.ps_clip_ess_min = 0.85;
    GpuSpringOptimizer<double> opt_ess(cfg_ess);
    auto dp_e = upload_from_f64<double>(ctx, p0);
    auto dO_e = upload_from_f64<double>(ctx, O_spike);
    auto dE_e = upload_from_f64<double>(ctx, E_clean);
    opt_ess.init(ctx, P, dp_e.data());
    const auto st_ess = opt_ess.step_inplace(ctx, dp_e.data(), dO_e.matrix_view(B, P), dE_e.data());
    REQUIRE_TRUE(st_ess.ps_clip_ess_ratio >= 0.85 - 1e-6,
                 "PS-Clip ESS safeguard failed to raise c_O to maintain ESS/B >= 0.85");
  }

  // 2c. EK-SPRING PS-Clip zero-variance preservation + outlier protection (FP64 & FP32)
  {
    const auto prob = make_synthetic_ek_problem(77);
    const auto kfac_gpu = upload_synthetic_kfac<double>(ctx, prob);
    const std::size_t r = 32;
    std::vector<double> O_sub(r * prob.P);
    for (double& v : O_sub) v = rng.normal();
    for (std::size_t j = 0; j < prob.P; ++j) O_sub[0 * prob.P + j] *= 1000.0;  // outlier row!
    std::vector<double> g_zero(prob.P, 0.0);

    EkSpringConfig ecfg;
    ecfg.lr = {0.05, 0.0, 10000.0};
    ecfg.use_geodesic = false;
    ecfg.use_oos_trust_region = false;
    ecfg.robust.ps_clip = true;
    ecfg.robust.ps_clip_c_o = 4.5;
    ecfg.robust.ps_clip_c_e = 5.0;

    auto dp = upload_from_f64<double>(ctx, prob.init_p);
    auto dg = upload_from_f64<double>(ctx, g_zero);
    auto dO = upload_from_f64<double>(ctx, O_sub);
    auto dE = upload_from_f64<double>(ctx, std::vector<double>(r, -2.903724));
    GpuEkSpringOptimizer<double> ekopt(ecfg, prob.blocks, prob.P, &ctx, dp.data());
    ekopt.warmup_curvature(ctx, kfac_gpu.inputs, true);
    EkSpringStepHooks<double> hooks{};
    hooks.d_sub_local_energy = dE.data();
    const auto st = ekopt.step_from_subsample(
        ctx, dp.data(), dg.data(), dO.matrix_view(r, prob.P), kfac_gpu.inputs, B, -2.903724, 0.0,
        false, {}, 0, {}, {}, hooks);
    const auto p_out = download_as_f64(ctx, dp);
    REQUIRE_TRUE(!st.nan_rolled_back && max_abs_diff(p_out.data(), prob.init_p.data(), prob.P) == 0.0,
                 "PS-Clip EK-SPRING must strictly preserve zero variance at eigenstates");
    REQUIRE_TRUE(st.ps_clip_ess_ratio >= 0.85 - 1e-6, "EK-SPRING PS-Clip ESS/r >= 0.85");
  }

  // 2d. Persistent AdaptiveVarState in GpuSpringOptimizer
  {
    SpringConfig acfg;
    acfg.lr = {0.05, 0.0, 10000.0};
    acfg.momentum = {0.0, 0.0, 0};
    acfg.damping = {1.0e-3, DampingMode::Adaptive, 1e-5, 10.0, 0.0, 10000.0, 1e-3, 0.5};
    GpuSpringOptimizer<double> opt(acfg);
    auto dp = upload_from_f64<double>(ctx, p0);
    opt.init(ctx, P, dp.data());
    double lam_low = 0.0, lam_high = 0.0;
    for (int s = 0; s < 4; ++s) {
      auto dO = upload_from_f64<double>(ctx, O_clean);
      auto dE = upload_from_f64<double>(ctx, E_clean);
      const auto st = opt.step_inplace(ctx, dp.data(), dO.matrix_view(B, P), dE.data());
      lam_low = st.damping;
    }
    std::vector<double> E_noisy = E_clean;
    for (std::size_t b = 0; b < B; ++b) E_noisy[b] = -2.9 + 10.0 * rng.normal();
    for (int s = 0; s < 3; ++s) {
      auto dO = upload_from_f64<double>(ctx, O_clean);
      auto dE = upload_from_f64<double>(ctx, E_noisy);
      const auto st = opt.step_inplace(ctx, dp.data(), dO.matrix_view(B, P), dE.data());
      lam_high = st.damping;
    }
    REQUIRE_TRUE(lam_high > 5.0 * lam_low,
                 "GpuSpringOptimizer persistent AdaptiveVarState must raise damping on variance spike");
    const auto st_dl = opt.download_state(ctx);
    REQUIRE_TRUE(st_dl.adaptive_var.initialized &&
                     st_dl.adaptive_var.ema_energy_var > st_dl.adaptive_var.ref_energy_var,
                 "SpringState download must preserve AdaptiveVarState");
  }

  // 2e. Complex SPRING PS-Clip: zero-variance preservation + exact algebraic parity vs explicit
  //     weighted complex SPRING (both WITH and WITHOUT 2x2 complex gauge lock!)
  {
    std::vector<double> O_re(B * P), O_im(B * P), E_re(B), E_im(B);
    for (double& x : O_re) x = rng.normal();
    for (double& x : O_im) x = rng.normal();
    for (std::size_t j = 0; j < P; ++j) {
      O_re[0 * P + j] *= 800.0;
      O_im[0 * P + j] *= 800.0;
    }
    for (std::size_t b = 0; b < B; ++b) {
      E_re[b] = -3.0 + 0.15 * rng.normal();
      E_im[b] = 0.05 * rng.normal();
    }
    E_re[1] = -3.0 + 400.0;
    E_im[1] = -250.0;

    // 2e-i. Exact eigenstate zero-variance preservation (E_re = const, E_im = const -> phi == 0):
    {
      SpringConfig ccfg;
      ccfg.lr = {0.05, 0.0, 10000.0};
      ccfg.momentum = {0.0, 0.0, 0};
      ccfg.gram.mean_score_weight = 1.0;
      ccfg.robust.ps_clip = true;
      ccfg.robust.ps_clip_c_o = 5.0;
      ccfg.robust.ps_clip_c_e = 5.0;
      GpuSpringOptimizer<double> opt(ccfg);
      auto dp = upload_from_f64<double>(ctx, p0);
      auto dOr = upload_from_f64<double>(ctx, O_re);
      auto dOi = upload_from_f64<double>(ctx, O_im);
      auto dEr = upload_from_f64<double>(ctx, std::vector<double>(B, -2.903724));
      auto dEi = upload_from_f64<double>(ctx, std::vector<double>(B, 0.0));
      opt.init(ctx, P, dp.data());
      const auto st = opt.step_complex_inplace(ctx, dp.data(), dOr.matrix_view(B, P),
                                               dOi.matrix_view(B, P), dEr.data(), dEi.data());
      const auto p_out = download_as_f64(ctx, dp);
      REQUIRE_TRUE(!st.nan_rolled_back && max_abs_diff(p_out.data(), p0.data(), P) < 1e-13,
                   "Complex PS-Clip SPRING must strictly preserve zero variance at eigenstates");
      REQUIRE_TRUE(st.ps_clip_ess_ratio >= 0.85 - 1e-6, "Complex PS-Clip ESS/B >= 0.85");
    }

    // 2e-ii. Exact algebraic parity vs explicit weighted complex SPRING (gauge_w = 0 and 1):
    {
      std::vector<double> mu_r(P, 0.0), mu_i(P, 0.0);
      for (std::size_t b = 0; b < B; ++b) {
        for (std::size_t j = 0; j < P; ++j) {
          mu_r[j] += O_re[b * P + j] / static_cast<double>(B);
          mu_i[j] += O_im[b * P + j] / static_cast<double>(B);
        }
      }
      std::vector<double> s_norm(B, 0.0);
      for (std::size_t b = 0; b < B; ++b) {
        double s2 = 0.0;
        for (std::size_t j = 0; j < P; ++j) {
          const double dr = O_re[b * P + j] - mu_r[j];
          const double di = O_im[b * P + j] - mu_i[j];
          s2 += dr * dr + di * di;
        }
        s_norm[b] = std::sqrt(s2);
      }
      auto med = [](std::vector<double> v) {
        const std::size_t h = v.size() / 2;
        std::nth_element(v.begin(), v.begin() + static_cast<std::ptrdiff_t>(h), v.end());
        double m = v[h];
        if (v.size() % 2 == 0)
          m = 0.5 * (m + *std::max_element(v.begin(), v.begin() + static_cast<std::ptrdiff_t>(h)));
        return m;
      };
      const double med_er = med(E_re);
      const double med_ei = med(E_im);
      double tv = 0.0;
      for (std::size_t b = 0; b < B; ++b) tv += std::hypot(E_re[b] - med_er, E_im[b] - med_ei) / static_cast<double>(B);
      const double tau_e = 5.0 * tv;
      const double med_s = med(s_norm);
      std::vector<double> dev_s(B);
      for (std::size_t b = 0; b < B; ++b) dev_s[b] = std::abs(s_norm[b] - med_s);
      const double mad_s = std::max(med(dev_s), 1e-6 * med_s);
      const double tau_s = med_s + 5.0 * 1.4826 * mad_s;
      std::vector<double> p_tilde(B, 0.0);
      double wsum = 0.0;
      for (std::size_t b = 0; b < B; ++b) {
        const double wo = std::min(1.0, (tau_s * tau_s) / std::max(s_norm[b] * s_norm[b], 1e-30));
        const double r2 = (E_re[b] - med_er) * (E_re[b] - med_er) + (E_im[b] - med_ei) * (E_im[b] - med_ei);
        const double we = std::min(1.0, (tau_e * tau_e) / std::max(r2, 1e-30));
        p_tilde[b] = wo * we;
        wsum += p_tilde[b];
      }
      for (double& w : p_tilde) w /= wsum;

      for (double gauge_w : {0.0, 1.0}) {
        SpringConfig cfg_ps;
        cfg_ps.lr = {0.05, 0.0, 10000.0};
        cfg_ps.momentum = {0.0, 0.0, 0};
        cfg_ps.precond.beta = 0.0;
        cfg_ps.damping = {1.0e-3, DampingMode::Fixed, 1e-5, 1.0, 0.0, 10000.0, 1e-3, 0.95};
        cfg_ps.gram.mean_score_weight = gauge_w;
        cfg_ps.norm_constraint = 1.0e-3;
        cfg_ps.clip_local_energy = 5.0;
        cfg_ps.clip_from_median = true;
        cfg_ps.robust.ps_clip = true;
        cfg_ps.robust.ps_clip_c_o = 5.0;
        cfg_ps.robust.ps_clip_c_e = 5.0;
        cfg_ps.robust.ps_clip_ess_min = 0.85;

        SpringConfig cfg_ref = cfg_ps;
        cfg_ref.robust.ps_clip = false;

        GpuSpringOptimizer<double> opt_ps(cfg_ps), opt_ref(cfg_ref);
        auto dp_ps = upload_from_f64<double>(ctx, p0);
        auto dp_ref = upload_from_f64<double>(ctx, p0);
        auto dOr_ps = upload_from_f64<double>(ctx, O_re);
        auto dOi_ps = upload_from_f64<double>(ctx, O_im);
        auto dOr_ref = upload_from_f64<double>(ctx, O_re);
        auto dOi_ref = upload_from_f64<double>(ctx, O_im);
        auto dEr = upload_from_f64<double>(ctx, E_re);
        auto dEi = upload_from_f64<double>(ctx, E_im);
        auto dw_ref = upload_from_f64<double>(ctx, p_tilde);
        opt_ps.init(ctx, P, dp_ps.data());
        opt_ref.init(ctx, P, dp_ref.data());

        const auto st_ps = opt_ps.step_complex_inplace(ctx, dp_ps.data(), dOr_ps.matrix_view(B, P),
                                                       dOi_ps.matrix_view(B, P), dEr.data(), dEi.data());
        const auto st_ref = opt_ref.step_complex_inplace(ctx, dp_ref.data(), dOr_ref.matrix_view(B, P),
                                                         dOi_ref.matrix_view(B, P), dEr.data(), dEi.data(),
                                                         dw_ref.data());
        const auto p_ps = download_as_f64(ctx, dp_ps);
        const auto p_ref = download_as_f64(ctx, dp_ref);
        REQUIRE_TRUE(!st_ps.nan_rolled_back && !st_ref.nan_rolled_back, "Complex PS-Clip parity finite");
        REQUIRE_TRUE(max_abs_diff(p_ps.data(), p_ref.data(), P) < 1.0e-10,
                     "Complex PS-Clip O(B^2) re-centering must match explicit weighted complex SPRING < 1e-10");
      }
    }
  }

  // 2f. Non-uniform incoming walker weights p_b + MAD(s) == 0 edge case (no NaN, finite & exact)
  {
    // Construct scores with IDENTICAL norm on all walkers (orthogonal signed rows -> MAD(s) == 0):
    std::vector<double> O_unif_norm(B * P, 0.0);
    for (std::size_t b = 0; b < B; ++b) {
      O_unif_norm[b * P + (b % P)] = (b % 2 == 0) ? 1.0 : -1.0;
    }
    std::vector<double> w_nonunif(B, 1.0);
    for (std::size_t b = 0; b < B; ++b) w_nonunif[b] = 0.5 + 1.5 * static_cast<double>(b) / static_cast<double>(B);
    std::vector<double> E_nu = E_clean;
    E_nu[3] = -2.9 + 300.0;

    SpringConfig cfg_nu;
    cfg_nu.lr = {0.05, 0.0, 10000.0};
    cfg_nu.momentum = {0.0, 0.0, 0};
    cfg_nu.robust.ps_clip = true;
    cfg_nu.robust.ps_clip_c_o = 5.0;
    cfg_nu.robust.ps_clip_c_e = 5.0;
    GpuSpringOptimizer<double> opt_nu(cfg_nu);
    auto dp_nu = upload_from_f64<double>(ctx, p0);
    auto dO_nu = upload_from_f64<double>(ctx, O_unif_norm);
    auto dE_nu = upload_from_f64<double>(ctx, E_nu);
    auto dW_nu = upload_from_f64<double>(ctx, w_nonunif);
    opt_nu.init(ctx, P, dp_nu.data());
    const auto st_nu = opt_nu.step_inplace(ctx, dp_nu.data(), dO_nu.matrix_view(B, P),
                                           dE_nu.data(), dW_nu.data());
    REQUIRE_TRUE(!st_nu.nan_rolled_back && std::isfinite(st_nu.step_norm) && st_nu.ps_clip_ess_ratio > 0.0,
                 "PS-Clip with non-uniform incoming weights and MAD(s)==0 must be finite and safe");
  }

  // 2g. Sharded SPRING PS-Clip multi-step parity vs dense SPRING PS-Clip (with beta = 0.5 > 0!)
  {
    std::vector<double> E_sh = E_clean;
    E_sh[1] = -2.9 + 500.0;
    SpringConfig cfg_sh;
    cfg_sh.lr = {0.05, 0.0, 10000.0};
    cfg_sh.momentum = {0.8, 0.8, 0};
    cfg_sh.precond.beta = 0.5;
    cfg_sh.gram.mean_score_weight = 1.0;
    cfg_sh.robust.ps_clip = true;
    cfg_sh.robust.ps_clip_c_o = 5.0;
    cfg_sh.robust.ps_clip_c_e = 5.0;

    GpuSpringOptimizer<double> opt_dense(cfg_sh), opt_shard(cfg_sh);
    auto dp_d = upload_from_f64<double>(ctx, p0);
    auto dp_s = upload_from_f64<double>(ctx, p0);
    auto dE_sh = upload_from_f64<double>(ctx, E_sh);
    auto dO_full = upload_from_f64<double>(ctx, O_spike);
    opt_dense.init(ctx, P, dp_d.data());
    opt_shard.init(ctx, P, dp_s.data());

    GpuScoreColumnShardFn<double> shard_fn = [&](CudaContext& c, std::size_t col_off,
                                                 std::size_t num_cols,
                                                 DeviceMatrixView<double> dst) {
      FERMINET_CUDA_CHECK(cudaMemcpy2DAsync(dst.data(), dst.ld() * sizeof(double),
                                            dO_full.data() + col_off, P * sizeof(double),
                                            num_cols * sizeof(double), B,
                                            cudaMemcpyDeviceToDevice, c.stream()));
    };
    for (int s = 0; s < 2; ++s) {
      auto dO_d = upload_from_f64<double>(ctx, O_spike);
      opt_dense.step_inplace(ctx, dp_d.data(), dO_d.matrix_view(B, P), dE_sh.data());
      opt_shard.step_column_sharded(ctx, dp_s.data(), B, P, shard_fn, dE_sh.data(), nullptr, 32);
    }
    const auto pd = download_as_f64(ctx, dp_d);
    const auto ps_out = download_as_f64(ctx, dp_s);
    REQUIRE_TRUE(max_abs_diff(pd.data(), ps_out.data(), P) < 1.0e-10,
                 "Sharded SPRING PS-Clip must match dense SPRING PS-Clip to < 1e-10 across multi-step EMA");
  }

  std::printf("[PASS] 2. #1 PS-Clip (zero-variance, exact parity, complex, sharded, MAD=0, EK-SPRING) & SPRING AdaptiveVarState\n");
}

// =============================================================================
// Test 3: #3 MS-SR (LOO & GCV) & PRIME-SR Adaptive Momentum + Sign-Flip Restart
// =============================================================================

void test_ms_sr_and_prime_momentum(CudaContext& ctx) {
  const std::size_t B = 48;
  const std::size_t P = 96;
  core::PCG64 rng(202603);

  std::vector<double> p0(P), O(B * P), E(B);
  for (double& x : p0) x = 0.1 * rng.normal();
  for (double& x : O) x = rng.normal();
  for (std::size_t b = 0; b < B; ++b) E[b] = -3.0 + 0.3 * rng.normal();

  // 3a. SPRING MS-SR (both exact LOO QP and GCV fallback) + gauge lock + zero-variance
  for (bool use_gcv : {false, true}) {
    SpringConfig cfg;
    cfg.lr = {0.05, 0.0, 10000.0};
    cfg.momentum = {0.85, 0.85, 0};
    cfg.gram.mean_score_weight = 1.0;
    cfg.robust.ms_sr = true;
    cfg.robust.ms_sr_k = 5;
    cfg.robust.ms_sr_lambda_min = 1.0e-6;
    cfg.robust.ms_sr_use_gcv = use_gcv;
    cfg.robust.prime_momentum = true;
    cfg.robust.prime_c0 = 0.25;
    cfg.robust.prime_mu_max = 0.985;
    cfg.robust.prime_beta = 0.3;

    GpuSpringOptimizer<double> opt(cfg);
    auto dp = upload_from_f64<double>(ctx, p0);
    opt.init(ctx, P, dp.data());

    // Step 0 & 1: aligned energy residual -> positive cos_theta, finite ms_sr_lambda_bar & rho_range in [0, 1]
    OptimizerStepStats st0{}, st1{}, st2{};
    {
      auto dO = upload_from_f64<double>(ctx, O);
      auto dE = upload_from_f64<double>(ctx, E);
      st0 = opt.step_inplace(ctx, dp.data(), dO.matrix_view(B, P), dE.data());
    }
    {
      auto dO = upload_from_f64<double>(ctx, O);
      auto dE = upload_from_f64<double>(ctx, E);
      st1 = opt.step_inplace(ctx, dp.data(), dO.matrix_view(B, P), dE.data());
    }
    REQUIRE_TRUE(!st0.nan_rolled_back && !st1.nan_rolled_back, "SPRING MS-SR+PRIME steps finite");
    REQUIRE_TRUE(std::isfinite(st0.ms_sr_lambda_bar) && st0.ms_sr_lambda_bar >= cfg.robust.ms_sr_lambda_min,
                 "SPRING MS-SR lambda_bar must be finite and >= lambda_min");
    REQUIRE_TRUE(std::abs(st0.damping - st0.ms_sr_lambda_bar) < 1e-12,
                 "SPRING stats.damping must report MS-SR bar_lambda");
    REQUIRE_TRUE(st1.prime_rho_range >= 0.0 && st1.prime_rho_range <= 1.0 + 1e-12,
                 "PRIME-SR rho_range must be in [0, 1]");
    REQUIRE_TRUE(st1.prime_d_eff > 0.0 && st1.prime_d_eff <= static_cast<double>(B) + 1e-9,
                 "PRIME-SR d_eff must be in (0, B]");
    REQUIRE_TRUE(st1.prime_cos_theta > 0.3,
                 "PRIME-SR aligned step must have positive cos_theta");

    // Step 2: FLIP energy residual sign -> cos_theta < -0.1 -> immediate FS momentum restart!
    std::vector<double> E_flip(B);
    double e_mean = 0.0;
    for (double e : E) e_mean += e / static_cast<double>(B);
    for (std::size_t b = 0; b < B; ++b) E_flip[b] = e_mean - (E[b] - e_mean);
    {
      auto dO = upload_from_f64<double>(ctx, O);
      auto dE = upload_from_f64<double>(ctx, E_flip);
      st2 = opt.step_inplace(ctx, dp.data(), dO.matrix_view(B, P), dE.data());
    }
    REQUIRE_TRUE(!st2.nan_rolled_back && st2.prime_cos_theta < -0.1,
                 "PRIME-SR flipped residual must produce cos_theta < -0.1");
    REQUIRE_TRUE(std::abs(st2.momentum - 0.25 * st1.momentum) < 1e-10,
                 "PRIME-SR must trigger immediate 0.25*mu restart on cos_theta < -0.1");
  }

  // 3b. EK-SPRING MS-SR + PRIME-SR sign-flip restart (Path 2A & Path 2B, FP64)
  {
    const auto prob = make_synthetic_ek_problem(303);
    const auto kfac_gpu = upload_synthetic_kfac<double>(ctx, prob);
    const std::size_t r = 32;
    std::vector<double> O_sub(r * prob.P);
    for (double& v : O_sub) v = rng.normal();
    // Create gradient in range of O_sub so `A_r g_tilde` is strongly non-zero:
    std::vector<double> g_pos(prob.P, 0.0);
    for (std::size_t i = 0; i < r; ++i) {
      const double wi = (i % 2 == 0) ? 0.1 : -0.1;
      for (std::size_t j = 0; j < prob.P; ++j) g_pos[j] += wi * O_sub[i * prob.P + j];
    }
    std::vector<double> g_neg(prob.P);
    for (std::size_t j = 0; j < prob.P; ++j) g_neg[j] = -g_pos[j];

    EkSpringConfig ecfg;
    ecfg.lr = {0.05, 0.0, 10000.0};
    ecfg.momentum = {0.90, 0.90, 0};
    ecfg.use_geodesic = false;
    ecfg.use_oos_trust_region = false;
    ecfg.robust.ms_sr = true;
    ecfg.robust.ms_sr_k = 5;
    ecfg.robust.prime_momentum = true;
    ecfg.robust.prime_c0 = 0.25;
    ecfg.robust.prime_mu_max = 0.985;
    ecfg.robust.prime_beta = 0.25;

    auto dp = upload_from_f64<double>(ctx, prob.init_p);
    auto dg_pos = upload_from_f64<double>(ctx, g_pos);
    auto dg_neg = upload_from_f64<double>(ctx, g_neg);
    auto dO = upload_from_f64<double>(ctx, O_sub);
    GpuEkSpringOptimizer<double> ekopt(ecfg, prob.blocks, prob.P, &ctx, dp.data());
    ekopt.warmup_curvature(ctx, kfac_gpu.inputs, true);

    const auto st0 = ekopt.step_from_subsample(ctx, dp.data(), dg_pos.data(), dO.matrix_view(r, prob.P),
                                               kfac_gpu.inputs, B, -10.0, 0.1);
    const auto st1 = ekopt.step_from_subsample(ctx, dp.data(), dg_pos.data(), dO.matrix_view(r, prob.P),
                                               kfac_gpu.inputs, B, -10.1, 0.1);
    const auto st2 = ekopt.step_from_subsample(ctx, dp.data(), dg_neg.data(), dO.matrix_view(r, prob.P),
                                               kfac_gpu.inputs, B, -10.0, 0.1);

    REQUIRE_TRUE(!st0.nan_rolled_back && !st1.nan_rolled_back && !st2.nan_rolled_back,
                 "EK-SPRING MS-SR+PRIME steps finite");
    REQUIRE_TRUE(st0.ms_sr_lambda_bar >= ecfg.robust.ms_sr_lambda_min && std::isfinite(st0.ms_sr_lambda_bar),
                 "EK-SPRING MS-SR lambda_bar finite and >= lambda_min");
    REQUIRE_TRUE(st1.prime_rho_range >= 0.0 && st1.prime_rho_range <= 1.0 + 1e-12,
                 "EK-SPRING PRIME-SR rho_range in [0, 1]");
    REQUIRE_TRUE(st1.prime_cos_theta > 0.3, "EK-SPRING aligned step has positive cos_theta");
    REQUIRE_TRUE(st2.prime_cos_theta < -0.1, "EK-SPRING flipped step has cos_theta < -0.1");
    REQUIRE_TRUE(std::abs(st2.momentum - 0.25 * st1.momentum) < 1e-10,
                 "EK-SPRING PRIME-SR must trigger immediate 0.25*mu restart on sign flip");
  }

  // 3c. EK-SPRING geodesic guard exact `d_lin` under `ms_sr=true` AND `ps_clip=true`!
  //     For an exact linear log-psi model `log|Psi(theta)| = O_sub * theta`, the true linearization
  //     defect MUST be ~0 (< 1e-8) even when MS-SR shifts differ from rho_t and PS-Clip reweights!
  {
    const auto prob = make_synthetic_ek_problem(307);
    const auto kfac_gpu = upload_synthetic_kfac<double>(ctx, prob);
    const std::size_t r = 32;
    std::vector<double> O_sub(r * prob.P), g(prob.P);
    for (double& v : O_sub) v = rng.normal();
    for (std::size_t j = 0; j < prob.P; ++j) O_sub[0 * prob.P + j] *= 500.0;  // triggers PS-Clip!
    for (double& v : g) v = 0.05 * rng.normal();

    EkSpringConfig ecfg;
    ecfg.lr = {0.02, 0.0, 10000.0};
    ecfg.momentum = {0.8, 0.8, 0};
    ecfg.use_geodesic = true;
    ecfg.geodesic_warmup_steps = 1;
    ecfg.geodesic_guard.min_ess = 0.0;
    ecfg.geodesic_guard.max_defect = 0.5;
    ecfg.use_oos_trust_region = false;
    ecfg.robust.ps_clip = true;
    ecfg.robust.ms_sr = true;
    ecfg.robust.ms_sr_k = 5;

    auto dp = upload_from_f64<double>(ctx, prob.init_p);
    auto dg = upload_from_f64<double>(ctx, g);
    auto dO_const = upload_from_f64<double>(ctx, O_sub);
    GpuEkSpringOptimizer<double> ekopt(ecfg, prob.blocks, prob.P, &ctx, dp.data());
    ekopt.warmup_curvature(ctx, kfac_gpu.inputs, true);

    GpuLogPsiAtParamsFn<double> linear_log_psi = [&](CudaContext& c, const double* d_p_try,
                                                     double* d_lp_out) {
      blas::gemv<double>(c, blas::Transpose::kNoTrans, r, prob.P, 1.0, dO_const.data(), prob.P,
                         d_p_try, 0.0, d_lp_out);
    };
    // Step 0 seeds carried velocity; Step 1 executes the full cross-step geodesic + guard!
    auto dO0 = upload_from_f64<double>(ctx, O_sub);
    const auto st0 = ekopt.step_from_subsample(
        ctx, dp.data(), dg.data(), dO0.matrix_view(r, prob.P), kfac_gpu.inputs, B, -10.0, 0.1,
        false, {}, 0, linear_log_psi);
    auto dO1 = upload_from_f64<double>(ctx, O_sub);
    const auto st1 = ekopt.step_from_subsample(
        ctx, dp.data(), dg.data(), dO1.matrix_view(r, prob.P), kfac_gpu.inputs, B, -10.0, 0.1,
        false, {}, 0, linear_log_psi);
    REQUIRE_TRUE(!st0.nan_rolled_back && !st1.nan_rolled_back && std::isfinite(st1.rnc.defect),
                 "EK-SPRING geodesic guard with MS-SR + PS-Clip must stay finite");
    REQUIRE_TRUE(st1.rnc.backtracks == 0 && st1.rnc.defect < 1.0e-8,
                 "EK-SPRING geodesic guard defect on exact linear log-psi under MS-SR + PS-Clip must be < 1e-8");
  }

  std::printf("[PASS] 3. #3 MS-SR (LOO QP & GCV), PRIME-SR adaptive momentum + restart, & geodesic guard parity\n");
}

// =============================================================================
// Test 4: #4 FS-SGLD Exact Target FS Radius, Zero Momentum Leakage & Polish Phase
// =============================================================================

void test_fs_sgld_exact_radius_and_zero_leakage(CudaContext& ctx) {
  const std::size_t B = 48;
  const std::size_t P = 96;
  core::PCG64 rng(202604);

  std::vector<double> p0(P), O(B * P), E(B);
  for (double& x : p0) x = 0.1 * rng.normal();
  for (double& x : O) x = rng.normal();
  for (std::size_t b = 0; b < B; ++b) E[b] = -3.0 + 0.2 * rng.normal();

  // Compute exact centered O_bar on host for verifying `||O_bar * delta_noise||_2`:
  std::vector<double> mu(P, 0.0);
  for (std::size_t b = 0; b < B; ++b)
    for (std::size_t j = 0; j < P; ++j) mu[j] += O[b * P + j] / static_cast<double>(B);
  auto exact_fs_norm = [&](const std::vector<double>& dtheta) {
    double sq = 0.0;
    const double inv_sqrt_b = 1.0 / std::sqrt(static_cast<double>(B));
    for (std::size_t b = 0; b < B; ++b) {
      double dot = 0.0;
      for (std::size_t j = 0; j < P; ++j) dot += (O[b * P + j] - mu[j]) * dtheta[j];
      const double ob = inv_sqrt_b * dot;
      sq += ob * ob;
    }
    return std::sqrt(sq);
  };

  // 4a. SPRING FS-SGLD (both without and with gauge lock!):
  for (double gauge_w : {0.0, 1.0}) {
    SpringConfig cfg_det;
    cfg_det.lr = {0.05, 0.0, 10000.0};
    cfg_det.momentum = {0.9, 0.9, 0};
    cfg_det.damping = {1.0e-3, DampingMode::Fixed, 1e-5, 1.0, 0.0, 10000.0, 1e-3, 0.95};
    cfg_det.gram.mean_score_weight = gauge_w;
    cfg_det.norm_constraint = 1.0e-3;

    SpringConfig cfg_sgld = cfg_det;
    cfg_sgld.robust.fs_sgld = true;
    cfg_sgld.robust.fs_sgld_sigma0 = 0.4;
    cfg_sgld.robust.fs_sgld_max_radius = 0.03;
    cfg_sgld.robust.fs_sgld_polish_frac = 0.30;
    cfg_sgld.robust.total_iterations = 100;

    GpuSpringOptimizer<double> opt_det(cfg_det), opt_sgld(cfg_sgld);
    auto dp_det = upload_from_f64<double>(ctx, p0);
    auto dp_sgld = upload_from_f64<double>(ctx, p0);
    auto dO_det = upload_from_f64<double>(ctx, O);
    auto dO_sgld = upload_from_f64<double>(ctx, O);
    auto dE = upload_from_f64<double>(ctx, E);
    opt_det.init(ctx, P, dp_det.data());
    opt_sgld.init(ctx, P, dp_sgld.data());

    const auto st_det = opt_det.step_inplace(ctx, dp_det.data(), dO_det.matrix_view(B, P), dE.data());
    const auto st_sgld =
        opt_sgld.step_inplace(ctx, dp_sgld.data(), dO_sgld.matrix_view(B, P), dE.data());
    const auto p_det = download_as_f64(ctx, dp_det);
    const auto p_sgld = download_as_f64(ctx, dp_sgld);
    const auto s_det = opt_det.download_state(ctx);
    const auto s_sgld = opt_sgld.download_state(ctx);

    // 1) ZERO leakage into momentum buffer `phi`!
    REQUIRE_TRUE(max_abs_diff(s_sgld.phi.data(), s_det.phi.data(), P) < 1.0e-13,
                 "SPRING FS-SGLD MUST NOT leak noise into stored momentum buffer phi");
    // 2) Exact target FS norm `||O_bar * (theta_sgld - theta_det)||_2 == sigma0 * sqrt(nc_t)`!
    std::vector<double> d_noise(P);
    for (std::size_t j = 0; j < P; ++j) d_noise[j] = p_sgld[j] - p_det[j];
    const double expected_r = 0.4 * std::sqrt(1.0e-3);
    const double actual_fs_r = exact_fs_norm(d_noise);
    REQUIRE_TRUE(std::abs(st_sgld.fs_sgld_radius - expected_r) < 1e-12,
                 "SPRING FS-SGLD stats.fs_sgld_radius mismatch");
    REQUIRE_TRUE(std::abs(actual_fs_r - expected_r) < 1.0e-10,
                 "SPRING FS-SGLD noise must have EXACT target Fubini-Study norm");
    (void)st_det;

    // 3) Polish phase (`t = 80` of 100): noise must be identically 0!
    opt_det.set_step_count(80);
    opt_sgld.set_step_count(80);
    auto dO_det2 = upload_from_f64<double>(ctx, O);
    auto dO_sgld2 = upload_from_f64<double>(ctx, O);
    const auto st_p_det =
        opt_det.step_inplace(ctx, dp_det.data(), dO_det2.matrix_view(B, P), dE.data());
    const auto st_p_sgld =
        opt_sgld.step_inplace(ctx, dp_sgld.data(), dO_sgld2.matrix_view(B, P), dE.data());
    REQUIRE_TRUE(st_p_sgld.fs_sgld_radius == 0.0,
                 "SPRING FS-SGLD polish phase must have 0 noise radius");
    (void)st_p_det;
  }

  // 4b. EK-SPRING FS-SGLD (BOTH Path 2A packed slabs AND Path 2B dense matrix!):
  {
    const auto prob = make_synthetic_ek_problem(404);
    const auto kfac_gpu = upload_synthetic_kfac<double>(ctx, prob);
    const std::size_t r = 32;
    std::vector<double> O_sub(r * prob.P), g(prob.P);
    for (double& v : O_sub) v = rng.normal();
    for (double& v : g) v = 0.05 * rng.normal();

    for (bool force_path_2b : {false, true}) {
      EkSpringConfig ecfg_det;
      ecfg_det.lr = {0.05, 0.0, 10000.0};
      ecfg_det.norm_anneal = {1.0e-3, 1.0e-3, 100};
      ecfg_det.use_geodesic = false;
      ecfg_det.use_oos_trust_region = false;
      ecfg_det.trust_region_mode = TrustRegionMetric::HybridKl;

      EkSpringConfig ecfg_sgld = ecfg_det;
      ecfg_sgld.robust.fs_sgld = true;
      ecfg_sgld.robust.fs_sgld_sigma0 = 0.35;
      ecfg_sgld.robust.fs_sgld_max_radius = 0.03;
      ecfg_sgld.robust.sgdr_cycles = 3;
      ecfg_sgld.robust.total_iterations = 90;

      auto dp_det = upload_from_f64<double>(ctx, prob.init_p);
      auto dp_sgld = upload_from_f64<double>(ctx, prob.init_p);
      auto dg = upload_from_f64<double>(ctx, g);
      auto dO_det = upload_from_f64<double>(ctx, O_sub);
      auto dO_sgld = upload_from_f64<double>(ctx, O_sub);
      GpuEkSpringOptimizer<double> ek_det(ecfg_det, prob.blocks, prob.P, &ctx, dp_det.data());
      GpuEkSpringOptimizer<double> ek_sgld(ecfg_sgld, prob.blocks, prob.P, &ctx, dp_sgld.data());
      ek_det.warmup_curvature(ctx, kfac_gpu.inputs, true);
      ek_sgld.warmup_curvature(ctx, kfac_gpu.inputs, true);

      EkSpringStepHooks<double> h_det{}, h_sgld{};
      if (force_path_2b) {
        h_det.reusable_subsample_scores = dO_det.matrix_view(r, prob.P);
        h_sgld.reusable_subsample_scores = dO_sgld.matrix_view(r, prob.P);
      }

      ek_det.step_from_subsample(ctx, dp_det.data(), dg.data(), dO_det.matrix_view(r, prob.P),
                                 kfac_gpu.inputs, B, -10.0, 0.1, false, {}, 0, {}, {}, h_det);
      const auto st_sg = ek_sgld.step_from_subsample(
          ctx, dp_sgld.data(), dg.data(), dO_sgld.matrix_view(r, prob.P), kfac_gpu.inputs, B,
          -10.0, 0.1, false, {}, 0, {}, {}, h_sgld);

      const auto p_det = download_as_f64(ctx, dp_det);
      const auto p_sg = download_as_f64(ctx, dp_sgld);
      const auto s_det = ek_det.download_state(ctx);
      const auto s_sg = ek_sgld.download_state(ctx);

      // 1) ZERO leakage into momentum buffer `d_velocity_`!
      REQUIRE_TRUE(max_abs_diff(s_sg.velocity.data(), s_det.velocity.data(), prob.P) < 1e-13,
                   "EK-SPRING FS-SGLD MUST NOT leak noise into stored velocity buffer");
      // 2) Noise was actually applied with exact target radius:
      const double expected_r = 0.35 * std::sqrt(1.0e-3);
      REQUIRE_TRUE(std::abs(st_sg.fs_sgld_radius - expected_r) < 1e-12,
                   "EK-SPRING FS-SGLD stats.fs_sgld_radius mismatch");
      REQUIRE_TRUE(max_abs_diff(p_sg.data(), p_det.data(), prob.P) > 1e-6,
                   "EK-SPRING FS-SGLD must perturb parameters during active cycle");

      // 3) Final SGDR polish cycle (`t = 80` of 90): noise must be identically 0!
      EkSpringConfig ecfg_pol_det = ecfg_sgld;
      ecfg_pol_det.robust.fs_sgld = false;
      auto dp_pol1 = upload_from_f64<double>(ctx, prob.init_p);
      auto dp_pol2 = upload_from_f64<double>(ctx, prob.init_p);
      auto dO_p1 = upload_from_f64<double>(ctx, O_sub);
      auto dO_p2 = upload_from_f64<double>(ctx, O_sub);
      GpuEkSpringOptimizer<double> ek_pol_det(ecfg_pol_det, prob.blocks, prob.P, &ctx, dp_pol1.data());
      GpuEkSpringOptimizer<double> ek_pol_sgld(ecfg_sgld, prob.blocks, prob.P, &ctx, dp_pol2.data());
      ek_pol_det.warmup_curvature(ctx, kfac_gpu.inputs, true);
      ek_pol_sgld.warmup_curvature(ctx, kfac_gpu.inputs, true);
      ek_pol_det.set_step_count(80);
      ek_pol_sgld.set_step_count(80);
      ek_pol_det.step_from_subsample(ctx, dp_pol1.data(), dg.data(), dO_p1.matrix_view(r, prob.P),
                                     kfac_gpu.inputs, B, -10.0, 0.1);
      const auto st_pol = ek_pol_sgld.step_from_subsample(
          ctx, dp_pol2.data(), dg.data(), dO_p2.matrix_view(r, prob.P), kfac_gpu.inputs, B, -10.0,
          0.1);
      const auto p_pol1 = download_as_f64(ctx, dp_pol1);
      const auto p_pol2 = download_as_f64(ctx, dp_pol2);
      REQUIRE_TRUE(st_pol.fs_sgld_radius == 0.0,
                   "EK-SPRING FS-SGLD final SGDR polish cycle must have 0 noise");
      REQUIRE_TRUE(max_abs_diff(p_pol1.data(), p_pol2.data(), prob.P) < 1e-13,
                   "EK-SPRING FS-SGLD polish step must match deterministic SGDR step identically");
    }
  }

  std::printf("[PASS] 4. #4 FS-SGLD exact FS radius, zero momentum leakage & noiseless polish (SPRING & EK-SPRING)\n");
}

// =============================================================================
// Test 5: End-to-End GpuTrainer SGDR Best-Basin Restore + All-3-Combined Smoke
// =============================================================================

void test_trainer_sgdr_restore_and_combined_smoke() {
  // Tiny He atom (`B = 128`, 2-layer tiny NodusFormer, `<= 18` steps) to respect GPU safety!
  auto make_tiny_he_cfg = [](const std::string& opt_name) {
    FermiNetConfig cfg = presets::make_atom("He");
    cfg.batch_size = 128;
    cfg.network.network_type = "nodusformer";
    cfg.network.determinants = 4;
    cfg.network.nodusformer.num_layers = 2;
    cfg.network.nodusformer.embed_dim = 32;
    cfg.network.nodusformer.num_heads = 2;
    cfg.network.nodusformer.heads_dim = 16;
    cfg.network.nodusformer.qk_dim = 4;
    cfg.network.nodusformer.lowrank_rank = 4;
    cfg.network.nodusformer.mlp_hidden_dims = {32};
    cfg.network.nodusformer.use_neural_pair_jastrow = false;
    cfg.pretrain.method = "none";
    cfg.mcmc.burn_in = 10;
    cfg.mcmc.steps = 3;
    cfg.optim.optimizer = opt_name;
    cfg.optim.iterations = 18;
    cfg.optim.lr.rate = 0.03;
    cfg.optim.spring.norm_constraint = 1.0e-3;
    cfg.optim.ekspring.subsample_size = 32;
    cfg.optim.ekspring.use_geodesic = false;
    cfg.optim.ekspring.use_oos_trust_region = true;
    cfg.optim.ekspring.oos_subsample_size = 32;
    return cfg;
  };

  // 5a. Explicit SGDR Best-Basin Restore Test on GpuTrainer<float> (`spring`):
  {
    FermiNetConfig cfg = make_tiny_he_cfg("spring");
    cfg.optim.robust.sgdr_cycles = 3;
    cfg.optim.robust.sgdr_cycle_mult = 1.0;  // 3 equal cycles of 6 steps: [0..5], [6..11], [12..17]
    cfg.optim.robust.sgdr_eval_warmup = 2;
    cfg.optim.robust.sgdr_best_restore = true;
    cfg.optim.robust.sgdr_reset_velocity = true;
    cfg.optim.robust.fs_sgld = true;
    cfg.optim.robust.fs_sgld_sigma0 = 0.25;
    cfg.optim.robust.total_iterations = 18;
    cfg.sync_subconfigs();

    GpuTrainerOptions gopts;
    gopts.seed = 1234;
    gopts.device_id = 0;  // Respects CUDA_VISIBLE_DEVICES!
    gopts.precision = CudaPrecision::kFp32;
    gopts.verbose = false;
    gopts.write_outputs = false;
    gopts.workspace_bytes = 256ULL * 1024ULL * 1024ULL;

    GpuTrainer<float> trainer(cfg, gopts);
    trainer.initialize();
    trainer.burn_in(10);

    // Cycle 0 (steps 0..5): normal descent records a good best basin!
    for (int i = 0; i < 6; ++i) {
      const auto st = trainer.step();
      REQUIRE_TRUE(st.finite, "SGDR cycle 0 step must be finite");
    }
    const double best_after_c0 = trainer.sgdr_best_ema_energy();
    REQUIRE_TRUE(std::isfinite(best_after_c0), "SGDR best EMA energy must be recorded in cycle 0");

    // Start of Cycle 1 (step 6): intentionally sabotage parameters into a terrible high-energy basin!
    auto bad_params = trainer.download_params();
    for (std::size_t j = 0; j < bad_params.size(); ++j) {
      bad_params[j] += (j % 2 == 0 ? 3.5 : -3.5);
    }
    trainer.upload_params(bad_params.data(), bad_params.size());
    for (int i = 0; i < 6; ++i) {
      const auto st = trainer.step();
      REQUIRE_TRUE(std::isfinite(st.energy), "SGDR cycle 1 energy must stay finite");
    }
    // Transition into Cycle 2 (step 12, final polish cycle): MUST detect worse basin and restore!
    const auto st12 = trainer.step();
    REQUIRE_TRUE(st12.finite && st12.opt.fs_sgld_radius == 0.0,
                 "SGDR final polish step must be finite with 0 noise");
    REQUIRE_TRUE(trainer.sgdr_restores_count() >= 1,
                 "SGDR best-basin tracker MUST restore theta_best when cycle 1 landed in a worse basin");
  }

  // 5b. Combined All-3 Breakthroughs Smoke Test (`ps_clip + ms_sr + prime_momentum + fs_sgld + sgdr`)
  //     on BOTH `spring` AND `ekspring` + checkpoint save/restore round-trip!
  for (const std::string& opt_name : {std::string("spring"), std::string("ekspring")}) {
    FermiNetConfig cfg = make_tiny_he_cfg(opt_name);
    cfg.optim.iterations = 12;
    cfg.optim.robust.ps_clip = true;
    cfg.optim.robust.ms_sr = true;
    cfg.optim.robust.prime_momentum = true;
    cfg.optim.robust.fs_sgld = true;
    cfg.optim.robust.fs_sgld_sigma0 = 0.25;
    cfg.optim.robust.sgdr_cycles = 3;
    cfg.optim.robust.sgdr_cycle_mult = 1.0;
    cfg.optim.robust.sgdr_eval_warmup = 2;
    cfg.optim.robust.sgdr_best_restore = true;
    cfg.optim.robust.total_iterations = 12;
    cfg.sync_subconfigs();

    GpuTrainerOptions gopts;
    gopts.seed = 4242;
    gopts.device_id = 0;
    gopts.precision = CudaPrecision::kFp32;
    gopts.verbose = false;
    gopts.write_outputs = false;
    gopts.workspace_bytes = 256ULL * 1024ULL * 1024ULL;

    GpuTrainer<float> trainer(cfg, gopts);
    trainer.initialize();
    trainer.burn_in(10);
    const auto hist = trainer.run(12);
    REQUIRE_TRUE(hist.size() == 12, "Expected 12 training steps");
    for (const auto& s : hist) {
      REQUIRE_TRUE(s.finite && std::isfinite(s.opt.step_norm),
                   ("All-3 combined step non-finite for " + opt_name).c_str());
    }
    // Last step is in final polish cycle -> fs_sgld_radius must be 0:
    REQUIRE_TRUE(hist.back().opt.fs_sgld_radius == 0.0,
                 "Final polish cycle must have 0 FS-SGLD noise");

    // Verify checkpoint save/restore compatibility with robust_meta:
    const std::string tmp_dir =
        (std::filesystem::temp_directory_path() / ("nf_robust_ckpt_" + opt_name)).string();
    std::filesystem::create_directories(tmp_dir);
    const std::string ckpt_path = trainer.save_checkpoint(tmp_dir);
    GpuTrainer<float> trainer2(cfg, gopts);
    trainer2.initialize();
    REQUIRE_TRUE(trainer2.restore_checkpoint(ckpt_path),
                 "Checkpoint restore failed with robust_meta");
    const auto s_after = trainer2.step();
    REQUIRE_TRUE(s_after.finite, "Post-restore step must be finite");
    std::filesystem::remove_all(tmp_dir);
  }

  // 5c. Verify EK-SPRING `ps_clip=true` logs UNBIASED unweighted Born `st.energy` & `st.variance`
  //     (exact match to `ps_clip=false` on step 0 before parameters diverge!):
  {
    FermiNetConfig cfg_base = make_tiny_he_cfg("ekspring");
    cfg_base.optim.iterations = 4;
    cfg_base.optim.robust.ps_clip = false;
    cfg_base.sync_subconfigs();

    FermiNetConfig cfg_ps = cfg_base;
    cfg_ps.optim.robust.ps_clip = true;
    cfg_ps.optim.robust.ps_clip_c_e = 1.5;  // aggressive energy Huber weighting on VJP gradient!
    cfg_ps.sync_subconfigs();

    GpuTrainerOptions gopts;
    gopts.seed = 7777;
    gopts.device_id = 0;
    gopts.precision = CudaPrecision::kFp32;
    gopts.verbose = false;
    gopts.write_outputs = false;
    gopts.workspace_bytes = 256ULL * 1024ULL * 1024ULL;

    GpuTrainer<float> tr_base(cfg_base, gopts);
    GpuTrainer<float> tr_ps(cfg_ps, gopts);
    tr_base.initialize();
    tr_ps.initialize();
    tr_base.burn_in(10);
    tr_ps.burn_in(10);
    const auto s0_base = tr_base.step();
    const auto s0_ps = tr_ps.step();
    REQUIRE_TRUE(s0_base.finite && s0_ps.finite, "Step 0 finite for unbiased energy check");
    REQUIRE_TRUE(std::abs(s0_ps.energy - s0_base.energy) < 1.0e-5,
                 "EK-SPRING ps_clip=true MUST log unbiased unweighted Born energy");
    REQUIRE_TRUE(std::abs(s0_ps.variance - s0_base.variance) < 1.0e-4,
                 "EK-SPRING ps_clip=true MUST log unbiased unweighted Born variance");
  }

  std::printf("[PASS] 5. End-to-end GpuTrainer SGDR best-basin restore, unbiased EK-SPRING PS-Clip energy & all-3 smoke\n");
}

}  // namespace

int main() {
  if (device_count() <= 0) {
    std::fprintf(stderr, "No CUDA GPU visible!\n");
    return 1;
  }
  CudaContext ctx(0, 256ULL * 1024ULL * 1024ULL, MatmulPrecision::kPedanticFp32);
  std::printf("=== Running test_cuda_robust_spring on GPU %d: %s ===\n",
              ctx.device_id(), ctx.props().name.c_str());

  test_config_and_schedule();
  test_ps_clip_and_adaptive_var(ctx);
  test_ms_sr_and_prime_momentum(ctx);
  test_fs_sgld_exact_radius_and_zero_leakage(ctx);
  test_trainer_sgdr_restore_and_combined_smoke();

  std::printf("=== ALL test_cuda_robust_spring TESTS PASSED (100%%) ===\n");
  return 0;
}
