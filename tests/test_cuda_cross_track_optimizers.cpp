// Cross-track integration tests verifying all 5 interactions (A)-(E) across:
//   Track 1: optim.robust.* (PS-Clip, MS-SR, PRIME-SR, FS-SGLD, SGDR best-basin restore)
//   Track 2: optim.landscape.* (Tempered-Born MCMC, Homotopy-VMC, OP-NP off-policy, rejuv, EMA eval)
//   Track 3: optim.second_order.* (CS-LM-TR, SLM)

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <random>
#include <string>
#include <vector>

#include "ferminet/cuda/buffer.hpp"
#include "ferminet/cuda/opt.hpp"
#include "ferminet/cuda/opt_second_order.hpp"
#include "ferminet/cuda/runtime.hpp"
#include "ferminet/cuda/trainer.hpp"
#include "ferminet/opt/config.hpp"

namespace {

using namespace ferminet;
using namespace ferminet::cuda;
using namespace ferminet::cuda::opt;

int g_fail = 0;

#define CHECK(cond, msg)                                                     \
  do {                                                                       \
    if (!(cond)) {                                                           \
      std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg)); \
      ++g_fail;                                                              \
    }                                                                        \
  } while (0)

int pick_gpu_id() {
  if (const char* env = std::getenv("FERMINET_TEST_GPU")) {
    return std::atoi(env);
  }
  return 0;
}

ferminet::opt::FermiNetConfig make_tiny_he_cfg(const std::string& optimizer, std::size_t B = 64) {
  auto cfg = ferminet::opt::presets::make_atom("He");
  cfg.batch_size = B;
  cfg.network.network_type = "ferminet";
  cfg.network.determinants = 2;
  cfg.network.ferminet.hidden_dims = {{16, 4}};
  cfg.pretrain.iterations = 0;
  cfg.mcmc.burn_in = 5;
  cfg.mcmc.steps = 3;
  cfg.optim.optimizer = optimizer;
  cfg.optim.iterations = 20;
  cfg.optim.lr.rate = 0.05;
  cfg.optim.spring.norm_constraint = 1.0e-3;
  cfg.optim.spring.damping.damping = 1.0e-3;
  cfg.optim.spring.momentum.mu = 0.8;
  cfg.optim.spring.momentum.mu_init = 0.8;
  cfg.optim.spring.momentum.warmup_steps = 0;
  cfg.optim.ekspring.subsample_size = std::min<std::size_t>(B, 32);
  cfg.optim.ekspring.use_oos_trust_region = false;
  cfg.optim.ekspring.use_geodesic = false;
  cfg.optim.ekspring.momentum.mu = 0.8;
  cfg.optim.ekspring.momentum.mu_init = 0.8;
  cfg.optim.ekspring.momentum.warmup_steps = 0;
  cfg.optim.ekspring.damping.damping = 1.0e-3;
  return cfg;
}

// -----------------------------------------------------------------------------
// Test 1: Interaction (A) — Homotopy + SGDR best-basin restore deferral
// -----------------------------------------------------------------------------
void test_interaction_A_homotopy_sgdr_deferral(int gpu_id) {
  std::printf("[cross-track A] Homotopy + SGDR best-basin restore deferral...\n");
  auto cfg = make_tiny_he_cfg("spring", 64);
  cfg.optim.iterations = 20;
  cfg.optim.landscape.homotopy = true;
  cfg.optim.landscape.vee_scale_init = 1.0;
  cfg.optim.landscape.vee_soft_eps_init = 2.0;  // Softens V_ee -> artificially lower deformed energy!
  cfg.optim.landscape.homotopy_frac = 0.50;     // T_hom = 10 steps; exact H starts at t = 10
  cfg.optim.robust.sgdr_cycles = 2;
  cfg.optim.robust.sgdr_best_restore = true;
  cfg.optim.robust.sgdr_eval_warmup = 2;
  cfg.optim.robust.total_iterations = 20;
  cfg.validate();

  GpuTrainerOptions opts{};
  opts.seed = 123;
  opts.device_id = gpu_id;
  opts.precision = CudaPrecision::kFp64;
  opts.verbose = false;
  opts.write_outputs = false;
  opts.workspace_bytes = 256ULL << 20;

  GpuTrainer<double> trainer(cfg, opts);
  trainer.initialize();
  trainer.burn_in(5);

  double min_deformed_energy = std::numeric_limits<double>::infinity();
  for (int t = 0; t < 20; ++t) {
    const auto st = trainer.step();
    CHECK(st.finite, "Homotopy+SGDR step must stay finite");
    if (t < 10) {
      min_deformed_energy = std::min(min_deformed_energy, st.energy);
      CHECK(!trainer.sgdr_has_best(),
            "SGDR must NOT record a best-basin snapshot while homotopy is deformed (t < T_hom)");
      CHECK(trainer.sgdr_restores_count() == 0, "SGDR must NOT restore from a deformed snapshot while t < T_hom");
    } else if (t == 10) {
      CHECK(std::abs(trainer.landscape_telemetry().last_vee_scale - 1.0) < 1e-12 &&
                std::abs(trainer.landscape_telemetry().last_vee_soft_eps) < 1e-12,
            "Homotopy must reach exact (s=1, eps=0) at t == T_hom");
      CHECK(!trainer.sgdr_has_best(), "SGDR eval warmup (2 exact steps) must count fresh from t >= T_hom");
    } else if (t == 11) {
      CHECK(trainer.sgdr_has_best(), "SGDR must record exact-Hamiltonian best basin once t >= T_hom + warmup - 1");
    }
  }
  CHECK(trainer.sgdr_has_best() && std::isfinite(trainer.sgdr_best_ema_energy()),
        "SGDR best EMA energy must be finite after exact-Hamiltonian phase");
  std::printf("  -> min deformed E=%.4f Ha | exact SGDR best EMA E=%.4f Ha (deferred cleanly)\n", min_deformed_energy,
              trainer.sgdr_best_ema_energy());
}

// -----------------------------------------------------------------------------
// Test 2: Interaction (B) — Tempered/Off-Policy p_b + EK-SPRING PS-Clip composition
// -----------------------------------------------------------------------------
void test_interaction_B_is_weights_plus_ek_ps_clip(CudaContext& ctx, int gpu_id) {
  std::printf("[cross-track B] Tempered/OP weights + EK-SPRING PS-Clip composition...\n");
  constexpr std::size_t B = 32;
  std::vector<double> h_el(B, -2.90);
  std::vector<double> h_p(B, 0.0);
  double p_sum = 0.0;
  for (std::size_t b = 0; b < B; ++b) {
    h_el[b] = -2.90 + 0.05 * std::sin(static_cast<double>(b) * 0.7);
    h_p[b] = std::exp(-0.08 * static_cast<double>(b));
    p_sum += h_p[b];
  }
  for (double& pb : h_p)
    pb /= p_sum;
  h_el[0] = 50.0;  // Extreme energy outlier on highest-weight walker 0!

  double exact_mean = 0.0;
  for (std::size_t b = 0; b < B; ++b)
    exact_mean += h_p[b] * h_el[b];
  double exact_var = 0.0;
  for (std::size_t b = 0; b < B; ++b) {
    const double d = h_el[b] - exact_mean;
    exact_var += h_p[b] * d * d;
  }

  DeviceBuffer<double> d_el, d_p, d_w_out;
  d_el.upload(h_el.data(), B, ctx.stream());
  d_p.upload(h_p.data(), B, ctx.stream());
  d_w_out.resize(B, false, ctx.stream());

  double got_mean = 0.0, got_var = 0.0;
  const double ess = compute_ps_clip_energy_weights_gpu<double>(ctx, B, d_el.data(), /*c_e=*/3.0, d_w_out.data(),
                                                                &got_mean, &got_var, d_p.data());
  std::vector<double> h_w(B, 0.0);
  d_w_out.download(h_w.data(), B, ctx.stream());
  ctx.synchronize();

  CHECK(std::abs(got_mean - exact_mean) < 1e-12,
        "PS-Clip + IS weights must return exact unbiased p_b-weighted Born mean");
  CHECK(std::abs(got_var - exact_var) < 1e-11,
        "PS-Clip + IS weights must return exact unbiased p_b-weighted Born variance");
  CHECK(ess > 0.0 && ess <= 1.0 + 1e-12, "Composed ESS must lie in (0, 1]");
  double w_sum = 0.0;
  for (double w : h_w) {
    CHECK(std::isfinite(w) && w >= 0.0, "Composed weight must be finite non-negative");
    w_sum += w;
  }
  CHECK(std::abs(w_sum - 1.0) < 1e-12, "Composed weights must sum to 1");
  CHECK(h_w[0] < 0.15 * h_p[0], "Outlier walker 0 must be strongly downweighted relative to p_0");
  // Verify exact analytic composed formula `w_total_b = (p_b * w_b^E) / Z` to machine precision:
  {
    std::vector<double> sorted_e = h_el;
    std::sort(sorted_e.begin(), sorted_e.end());
    const double med = 0.5 * (sorted_e[B / 2 - 1] + sorted_e[B / 2]);
    double tv = 0.0;
    for (std::size_t b = 0; b < B; ++b)
      tv += h_p[b] * std::abs(h_el[b] - med);
    const double tau_sq = (3.0 * tv) * (3.0 * tv);
    std::vector<double> expected(B, 0.0);
    double z = 0.0;
    for (std::size_t b = 0; b < B; ++b) {
      const double r2 = (h_el[b] - med) * (h_el[b] - med);
      const double we = std::min(1.0, tau_sq / std::max(r2, 1.0e-30));
      expected[b] = h_p[b] * we;
      z += expected[b];
    }
    double max_comp_err = 0.0;
    for (std::size_t b = 0; b < B; ++b) {
      max_comp_err = std::max(max_comp_err, std::abs(h_w[b] - expected[b] / z));
    }
    CHECK(max_comp_err < 1e-13, "Composed weights must match exact analytic (p_b * w_b^E)/Z");
  }
  // Non-outlier walkers 5 and 10 both have w_E == 1.0 -> ratio w_total[5]/w_total[10] == p[5]/p[10]:
  const double r_got = h_w[5] / h_w[10];
  const double r_exp = h_p[5] / h_p[10];
  CHECK(std::abs(r_got - r_exp) < 1e-11, "Non-outlier composed weights must preserve exact p_b importance ratio");

  // Exact zero-variance eigenstate check (constant E_L under non-uniform p_b):
  std::vector<double> h_const(B, -2.9037);
  d_el.upload(h_const.data(), B, ctx.stream());
  compute_ps_clip_energy_weights_gpu<double>(ctx, B, d_el.data(), /*c_e=*/3.0, d_w_out.data(), &got_mean, &got_var,
                                             d_p.data());
  d_w_out.download(h_w.data(), B, ctx.stream());
  ctx.synchronize();
  double max_p_diff = 0.0;
  for (std::size_t b = 0; b < B; ++b)
    max_p_diff = std::max(max_p_diff, std::abs(h_w[b] - h_p[b]));
  CHECK(max_p_diff < 1e-13 && std::abs(got_var) < 1e-14,
        "Constant E_L must leave p_b weights exact (zero-variance preserved)");

  // Trainer smoke: EK-SPRING + tempered_mcmc + off_policy_steps=2 + ps_clip:
  auto cfg = make_tiny_he_cfg("ekspring", 64);
  cfg.optim.landscape.tempered_mcmc = true;
  cfg.optim.landscape.alpha_init = 1.6;
  cfg.optim.landscape.off_policy_steps = 2;
  cfg.optim.robust.ps_clip = true;
  cfg.validate();

  GpuTrainerOptions opts{};
  opts.seed = 77;
  opts.device_id = gpu_id;
  opts.precision = CudaPrecision::kFp64;
  opts.verbose = false;
  opts.write_outputs = false;
  opts.workspace_bytes = 256ULL << 20;

  GpuTrainer<double> trainer(cfg, opts);
  trainer.initialize();
  trainer.burn_in(5);
  const auto hist = trainer.run(6);
  for (const auto& st : hist) {
    CHECK(st.finite && std::isfinite(st.energy) && std::isfinite(st.variance),
          "EK-SPRING + tempered + OP-NP + PS-Clip must stay finite");
  }
  std::printf("  -> composed ratio err=%.2e | eigenstate err=%.2e | 6-step trainer OK\n", std::abs(r_got - r_exp),
              max_p_diff);
}

// -----------------------------------------------------------------------------
// Test 3: Interaction (C) — Tempered/Off-Policy + CS-LM-TR / SLM
// -----------------------------------------------------------------------------
void test_interaction_C_landscape_plus_second_order(int gpu_id) {
  std::printf("[cross-track C] Tempered/OP-NP + CS-LM-TR & SLM...\n");
  // C1: Stage-1 ESS check under tempered non-uniform p_base (`ESS_base < ess_min`):
  {
    constexpr std::size_t B = 64;
    std::vector<double> p_base(B, 0.0), lp0(B, 0.0), lp_small(B, 0.0), lp_huge(B, 0.0);
    double s = 0.0;
    for (std::size_t b = 0; b < B; ++b) {
      p_base[b] = std::exp(-0.12 * static_cast<double>(b));
      s += p_base[b];
      lp0[b] = -0.1 * static_cast<double>(b);
      lp_small[b] = lp0[b] + 0.01 * std::sin(static_cast<double>(b));
      lp_huge[b] = lp0[b] + 3.0 * std::cos(static_cast<double>(b));
    }
    double sum_p2 = 0.0;
    for (double& pb : p_base) {
      pb /= s;
      sum_p2 += pb * pb;
    }
    const double ess_base = 1.0 / (static_cast<double>(B) * sum_p2);
    CHECK(ess_base < 0.65, "Test fixture must have tempered ESS_base < 0.65");
    std::vector<double> w_out;
    double ess_small = 0.0, ess_huge = 0.0;
    const bool ok_small = compute_correlated_stage1_host(B, lp0.data(), lp_small.data(), p_base.data(),
                                                         /*ess_min=*/0.70, w_out, ess_small);
    const bool ok_huge =
        compute_correlated_stage1_host(B, lp0.data(), lp_huge.data(), p_base.data(), /*ess_min=*/0.70, w_out, ess_huge);
    CHECK(ok_small, "Small step under tempered p_base must survive Stage-1 relative ESS gate");
    CHECK(!ok_huge, "Huge step under tempered p_base must still be pruned in Stage 1");
    std::printf("  -> tempered ESS_base=%.3f: small step ESS=%.3f (pass), huge ESS=%.3f (pruned)\n", ess_base,
                ess_small, ess_huge);
  }

  // C2: Trainer integration on BOTH spring and ekspring with tempered + OP-NP + CS-LM-TR + SLM:
  for (const std::string opt_name : {"spring", "ekspring"}) {
    auto cfg = make_tiny_he_cfg(opt_name, 64);
    cfg.optim.iterations = 12;
    cfg.optim.landscape.tempered_mcmc = true;
    cfg.optim.landscape.alpha_init = 1.6;
    cfg.optim.landscape.off_policy_steps = 3;
    cfg.optim.second_order.cs_tr = true;
    cfg.optim.second_order.cs_every = 2;
    cfg.optim.second_order.cs_warmup_steps = 0;
    cfg.optim.second_order.slm = true;
    cfg.optim.second_order.slm_every = 4;
    cfg.optim.second_order.slm_warmup_steps = 0;
    cfg.optim.second_order.slm_dim = 4;
    cfg.validate();

    GpuTrainerOptions opts{};
    opts.seed = 2026;
    opts.device_id = gpu_id;
    opts.precision = CudaPrecision::kFp64;
    opts.verbose = false;
    opts.write_outputs = false;
    opts.workspace_bytes = 256ULL << 20;

    GpuTrainer<double> trainer(cfg, opts);
    trainer.initialize();
    trainer.burn_in(5);

    for (int t = 0; t < 8; ++t) {
      const auto st = trainer.step();
      CHECK(st.finite && std::isfinite(st.energy) && std::isfinite(st.variance),
            "Tempered+OP-NP+CS/SLM step must stay finite");
      const bool is_so_step = (t % 2 == 0);  // t=0,4 -> SLM; t=2,6 -> CS-LM-TR
      if (is_so_step) {
        CHECK(trainer.landscape_telemetry().last_off_policy_steps_executed == 1,
              "CS-LM-TR / SLM steps must execute cleanly on inner_m==0 without extra OP inner steps");
      }
    }
    const auto* so = trainer.second_order_state();
    CHECK(so != nullptr && so->cs_steps == 2 && so->slm_steps == 2,
          "Expected exact 2 CS-LM-TR + 2 SLM steps across 8 steps");
    std::printf("  -> %s + tempered + OP-NP(3) + CS(2) + SLM(2): PASS\n", opt_name.c_str());
  }
}

// -----------------------------------------------------------------------------
// Test 4: Interactions (D) & (E) — FS-SGLD + PS-Clip + PRIME-SR + SGDR + Candidates
// -----------------------------------------------------------------------------
void test_interactions_D_E_candidates_and_full_combo(CudaContext& ctx, int gpu_id) {
  std::printf("[cross-track D+E] Deterministic candidates + PS-Clip/PRIME-SR + full 3-track combo...\n");

  // D+E on GpuSpringOptimizer<double>:
  {
    constexpr std::size_t B = 24;
    constexpr std::size_t P = 48;
    std::mt19937_64 rng(9001);
    std::normal_distribution<double> nd(0.0, 1.0);

    std::vector<double> h_params(P), h_O(B * P), h_el(B), h_eps(B), h_w(B, 1.0 / B);
    for (double& x : h_params)
      x = 0.1 * nd(rng);
    for (double& x : h_O)
      x = nd(rng);
    for (double& x : h_el)
      x = -2.9 + 0.1 * nd(rng);
    // Inject extreme score & energy outlier on walker 0:
    for (std::size_t j = 0; j < P; ++j)
      h_O[j] *= 50.0;
    h_el[0] = 40.0;
    double mean_e = 0.0;
    for (double e : h_el)
      mean_e += e / static_cast<double>(B);
    for (std::size_t b = 0; b < B; ++b) {
      h_eps[b] = (h_el[b] - mean_e) / std::sqrt(static_cast<double>(B));
    }

    ferminet::opt::SpringConfig scfg{};
    scfg.lr.rate = 0.05;
    scfg.damping.damping = 1.0e-3;
    scfg.momentum.mu = 0.85;
    scfg.momentum.mu_init = 0.85;
    scfg.momentum.warmup_steps = 0;
    scfg.norm_constraint = 1.0e-3;
    scfg.robust.ps_clip = true;
    scfg.robust.prime_momentum = true;
    scfg.robust.fs_sgld = true;
    scfg.robust.fs_sgld_sigma0 = 0.35;
    scfg.robust.sgdr_cycles = 2;
    scfg.robust.total_iterations = 20;

    ParamBlockMeta blk;
    blk.name = "w0";
    blk.offset = 0;
    blk.size = P;
    blk.in_dim = 6;
    blk.out_dim = 8;
    blk.has_bias = false;
    blk.weight_decay = true;
    blk.kfac_type = ParamBlockType::DenseKronecker;
    blk.shape = {6, 8};
    std::vector<ParamBlockMeta> blocks = {blk};

    GpuSpringOptimizer<double> opt(scfg, blocks);
    DeviceBuffer<double> d_params, d_O, d_O_copy, d_el, d_eps, d_w;
    d_params.upload(h_params.data(), P, ctx.stream());
    d_O.upload(h_O.data(), B * P, ctx.stream());
    d_el.upload(h_el.data(), B, ctx.stream());
    d_eps.upload(h_eps.data(), B, ctx.stream());
    d_w.upload(h_w.data(), B, ctx.stream());
    opt.init(ctx, P, d_params.data());
    opt.set_rng_seed(42);

    // Run 1 regular step so `d_phi_` and `prime_mu_` are active:
    d_O_copy.upload(h_O.data(), B * P, ctx.stream());
    opt.step_from_centered_energy_inplace(ctx, d_params.data(), d_O_copy.matrix_view(B, P), d_eps.data(), mean_e, 1.0,
                                          d_w.data(), d_el.data());
    const double prime_mu_before = opt.download_state(ctx).prime_mu;

    const std::vector<SecondOrderCandidateSpec> specs = {
        {2.5e-4, 1.0e-3, 1.0, true, true},
        {1.0e-3, 1.0e-3, 1.0, true, true},
        {4.0e-3, 1.0e-3, 1.0, false, false},
    };
    DeviceBuffer<double> d_d1, d_d2, d_p1, d_p2;
    d_d1.resize(3 * P, false, ctx.stream());
    d_d2.resize(3 * P, false, ctx.stream());
    d_p1.resize(3 * P, false, ctx.stream());
    d_p2.resize(3 * P, false, ctx.stream());
    double* d1_ptrs[3] = {d_d1.data(), d_d1.data() + P, d_d1.data() + 2 * P};
    double* d2_ptrs[3] = {d_d2.data(), d_d2.data() + P, d_d2.data() + 2 * P};
    double* p1_ptrs[3] = {d_p1.data(), d_p1.data() + P, d_p1.data() + 2 * P};
    double* p2_ptrs[3] = {d_p2.data(), d_p2.data() + P, d_p2.data() + 2 * P};

    d_O_copy.upload(h_O.data(), B * P, ctx.stream());
    const auto c1 = opt.prepare_and_generate_candidates_inplace(ctx, d_params.data(), d_O_copy.matrix_view(B, P),
                                                                d_eps.data(), mean_e, 1.0, d_w.data(), specs, d1_ptrs,
                                                                p1_ptrs, nullptr, nullptr, d_el.data());
    // Reject must preserve `prime_mu` and EMA bit-for-bit:
    opt.reject_step(ctx, /*rollback_ema=*/true, /*advance_step=*/false);
    CHECK(opt.download_state(ctx).prime_mu == prime_mu_before, "SPRING reject_step must preserve prime_mu bit-for-bit");

    // Re-run with identical inputs: MUST be bit-for-bit deterministic (ZERO FS-SGLD noise!):
    d_O_copy.upload(h_O.data(), B * P, ctx.stream());
    const auto c2 = opt.prepare_and_generate_candidates_inplace(ctx, d_params.data(), d_O_copy.matrix_view(B, P),
                                                                d_eps.data(), mean_e, 1.0, d_w.data(), specs, d2_ptrs,
                                                                p2_ptrs, nullptr, nullptr, d_el.data());
    std::vector<double> h_d1(3 * P), h_d2(3 * P);
    d_d1.download(h_d1.data(), 3 * P, ctx.stream());
    d_d2.download(h_d2.data(), 3 * P, ctx.stream());
    ctx.synchronize();
    double max_diff = 0.0;
    for (std::size_t i = 0; i < 3 * P; ++i)
      max_diff = std::max(max_diff, std::abs(h_d1[i] - h_d2[i]));
    CHECK(max_diff == 0.0, "SPRING prepare_and_generate_candidates must be deterministic (zero FS-SGLD noise)");
    CHECK(c1[1].valid && c2[1].valid, "SPRING PS-Clip+PRIME-SR candidates must be valid");
    CHECK(c1[1].stats.ps_clip_ess_ratio < 0.999,
          "SPRING candidates must engage PS-Clip on extreme score/energy outlier");
    CHECK(c1[1].stats.prime_d_eff > 0.0, "SPRING candidates must compute PRIME-SR adaptive momentum");
    CHECK(c1[2].stats.momentum == 0.0, "Pure SLM basis candidate with include_momentum=false must keep mu=0");

    // Commit must update `prime_mu`:
    opt.commit_candidate(ctx, d_params.data(), d2_ptrs[1], p2_ptrs[1]);
    CHECK(std::abs(opt.download_state(ctx).prime_mu - c2[1].stats.momentum) < 1e-14,
          "SPRING commit_candidate must commit pending PRIME-SR momentum");
    std::printf("  -> SPRING candidates: det_diff=%.1e, ps_ess=%.3f, prime_mu=%.4f (PASS)\n", max_diff,
                c1[1].stats.ps_clip_ess_ratio, c2[1].stats.momentum);
  }

  // D+E on GpuEkSpringOptimizer<double>:
  {
    constexpr std::size_t r = 16;
    constexpr std::size_t P = 48;
    std::mt19937_64 rng(9002);
    std::normal_distribution<double> nd(0.0, 1.0);

    std::vector<double> h_params(P), h_grad(P), h_O_sub(r * P), h_el_sub(r);
    for (double& x : h_params)
      x = 0.1 * nd(rng);
    for (double& x : h_grad)
      x = 0.05 * nd(rng);
    for (double& x : h_O_sub)
      x = nd(rng);
    for (double& x : h_el_sub)
      x = -2.9 + 0.1 * nd(rng);
    // Inject extreme score & energy outlier on subsample row 0:
    for (std::size_t j = 0; j < P; ++j)
      h_O_sub[j] *= 60.0;
    h_el_sub[0] = 35.0;

    auto fcfg = make_tiny_he_cfg("ekspring", 64);
    fcfg.optim.ekspring.lr.rate = 0.05;
    fcfg.optim.ekspring.damping.damping = 1.0e-3;
    fcfg.optim.ekspring.momentum.mu = 0.85;
    fcfg.optim.ekspring.momentum.mu_init = 0.85;
    fcfg.optim.ekspring.momentum.warmup_steps = 0;
    fcfg.optim.robust.ps_clip = true;
    fcfg.optim.robust.prime_momentum = true;
    fcfg.optim.robust.fs_sgld = true;
    fcfg.optim.robust.fs_sgld_sigma0 = 0.35;
    fcfg.optim.robust.sgdr_cycles = 2;
    fcfg.optim.robust.total_iterations = 20;
    fcfg.optim.ekspring.robust = fcfg.optim.robust;

    ParamBlockMeta blk;
    blk.name = "w0";
    blk.offset = 0;
    blk.size = P;
    blk.in_dim = 6;
    blk.out_dim = 8;
    blk.has_bias = false;
    blk.weight_decay = true;
    blk.kfac_type = ParamBlockType::Diagonal;
    blk.shape = {6, 8};
    std::vector<ParamBlockMeta> blocks = {blk};

    DeviceBuffer<double> d_params, d_grad, d_O_sub, d_el_sub, d_diag;
    d_params.upload(h_params.data(), P, ctx.stream());
    d_grad.upload(h_grad.data(), P, ctx.stream());
    d_O_sub.upload(h_O_sub.data(), r * P, ctx.stream());
    d_el_sub.upload(h_el_sub.data(), r, ctx.stream());
    std::vector<double> h_diag(P, 1.0);
    d_diag.upload(h_diag.data(), P, ctx.stream());

    GpuKfacBlockInput<double> ki{};
    ki.d_diag = d_diag.data();
    std::vector<GpuKfacBlockInput<double>> kfac_in = {ki};

    GpuEkSpringOptimizer<double> ek_opt(fcfg, blocks, P, &ctx, d_params.data());
    ek_opt.set_rng_seed(99);

    // Run 1 regular step so velocity & prime_mu_ are initialized:
    EkSpringStepHooks<double> hooks{};
    hooks.d_sub_local_energy = d_el_sub.data();
    ek_opt.step_from_subsample(ctx, d_params.data(), d_grad.data(), d_O_sub.matrix_view(r, P), kfac_in, 64, -2.9, 1.0,
                               false, {}, 0, {}, {}, hooks);
    const double prime_mu_before = ek_opt.download_state(ctx).prime_mu;

    const std::vector<SecondOrderCandidateSpec> specs = {
        {2.5e-4, 1.0e-3, 1.0, true, true},
        {1.0e-3, 1.0e-3, 1.0, true, true},
        {4.0e-3, 1.0e-3, 1.0, false, false},
    };
    DeviceBuffer<double> d_d1, d_d2, d_v1, d_v2;
    d_d1.resize(3 * P, false, ctx.stream());
    d_d2.resize(3 * P, false, ctx.stream());
    d_v1.resize(3 * P, false, ctx.stream());
    d_v2.resize(3 * P, false, ctx.stream());
    double* d1_ptrs[3] = {d_d1.data(), d_d1.data() + P, d_d1.data() + 2 * P};
    double* d2_ptrs[3] = {d_d2.data(), d_d2.data() + P, d_d2.data() + 2 * P};
    double* v1_ptrs[3] = {d_v1.data(), d_v1.data() + P, d_v1.data() + 2 * P};
    double* v2_ptrs[3] = {d_v2.data(), d_v2.data() + P, d_v2.data() + 2 * P};

    const auto c1 =
        ek_opt.prepare_and_generate_candidates(ctx, d_params.data(), d_grad.data(), d_O_sub.matrix_view(r, P), {}, 64,
                                               -2.9, 1.0, specs, d1_ptrs, v1_ptrs, nullptr, d_el_sub.data());
    ek_opt.reject_step(ctx, /*advance_step=*/false);
    CHECK(ek_opt.download_state(ctx).prime_mu == prime_mu_before,
          "EK-SPRING reject_step must preserve prime_mu bit-for-bit");

    const auto c2 =
        ek_opt.prepare_and_generate_candidates(ctx, d_params.data(), d_grad.data(), d_O_sub.matrix_view(r, P), {}, 64,
                                               -2.9, 1.0, specs, d2_ptrs, v2_ptrs, nullptr, d_el_sub.data());
    std::vector<double> h_d1(3 * P), h_d2(3 * P);
    d_d1.download(h_d1.data(), 3 * P, ctx.stream());
    d_d2.download(h_d2.data(), 3 * P, ctx.stream());
    ctx.synchronize();
    double max_diff = 0.0;
    for (std::size_t i = 0; i < 3 * P; ++i)
      max_diff = std::max(max_diff, std::abs(h_d1[i] - h_d2[i]));
    CHECK(max_diff == 0.0, "EK-SPRING prepare_and_generate_candidates must be deterministic (zero FS-SGLD noise)");
    CHECK(c1[1].valid && c2[1].valid, "EK-SPRING PS-Clip+PRIME-SR candidates must be valid");
    CHECK(c1[1].stats.ps_clip_ess_ratio < 0.999,
          "EK-SPRING candidates must engage PS-Clip on extreme subsample outlier");
    CHECK(c1[1].stats.prime_d_eff > 0.0, "EK-SPRING candidates must compute PRIME-SR adaptive momentum");
    CHECK(c1[2].stats.momentum == 0.0, "EK-SPRING pure SLM basis candidate with include_momentum=false must keep mu=0");

    ek_opt.commit_candidate(ctx, d_params.data(), d2_ptrs[1], v2_ptrs[1]);
    CHECK(std::abs(ek_opt.download_state(ctx).prime_mu - c2[1].stats.momentum) < 1e-14,
          "EK-SPRING commit_candidate must commit pending PRIME-SR momentum");
    std::printf("  -> EK-SPRING candidates: det_diff=%.1e, ps_ess=%.3f, prime_mu=%.4f (PASS)\n", max_diff,
                c1[1].stats.ps_clip_ess_ratio, c2[1].stats.momentum);
  }

  // Full 3-track combined end-to-end trainer smoke on BOTH `spring` and `ekspring` (FP32):
  for (const std::string opt_name : {"spring", "ekspring"}) {
    auto cfg = make_tiny_he_cfg(opt_name, 64);
    cfg.optim.iterations = 12;
    cfg.optim.ema_decay = 0.9;
    // Track 1 (all features ON):
    cfg.optim.robust.ps_clip = true;
    cfg.optim.robust.ms_sr = true;
    cfg.optim.robust.prime_momentum = true;
    cfg.optim.robust.fs_sgld = true;
    cfg.optim.robust.sgdr_cycles = 2;
    cfg.optim.robust.sgdr_best_restore = true;
    cfg.optim.robust.sgdr_eval_warmup = 2;
    cfg.optim.robust.total_iterations = 12;
    // Track 2 (all features ON):
    cfg.optim.landscape.tempered_mcmc = true;
    cfg.optim.landscape.alpha_init = 1.6;
    cfg.optim.landscape.homotopy = true;
    cfg.optim.landscape.vee_soft_eps_init = 0.5;
    cfg.optim.landscape.homotopy_frac = 0.35;  // T_hom = 4.2 -> exact starts at step 5
    cfg.optim.landscape.off_policy_steps = 2;
    cfg.optim.landscape.adaptive_rejuv_fs_thresh = 0.02;
    cfg.optim.landscape.adaptive_rejuv_extra_steps = 1;
    cfg.optim.landscape.ema_eval_every = 4;
    // Track 3 (all features ON):
    cfg.optim.second_order.cs_tr = true;
    cfg.optim.second_order.cs_every = 3;
    cfg.optim.second_order.cs_warmup_steps = 0;
    cfg.optim.second_order.slm = true;
    cfg.optim.second_order.slm_every = 5;
    cfg.optim.second_order.slm_warmup_steps = 1;
    cfg.optim.second_order.slm_dim = 4;
    cfg.validate();

    // Verify full 3-track JSON round-trip!
    const auto cfg_rt = ferminet::opt::FermiNetConfig::from_json(cfg.to_json());
    cfg_rt.validate();
    CHECK(cfg_rt.optim.robust.ps_clip && cfg_rt.optim.landscape.homotopy && cfg_rt.optim.second_order.slm,
          "Combined 3-track JSON round-trip must preserve all flags");

    GpuTrainerOptions opts{};
    opts.seed = 314;
    opts.device_id = gpu_id;
    opts.precision = CudaPrecision::kFp32;
    opts.verbose = false;
    opts.write_outputs = false;
    opts.workspace_bytes = 256ULL << 20;

    GpuTrainer<float> trainer(cfg_rt, opts);
    trainer.initialize();
    trainer.burn_in(5);
    for (int t = 0; t < 12; ++t) {
      const auto st = trainer.step();
      CHECK(st.finite && std::isfinite(st.energy) && std::isfinite(st.variance),
            "Full 3-track combined step must remain finite");
      if (t <= 4) {
        CHECK(!trainer.sgdr_has_best(), "Full 3-track combo must defer SGDR best until t >= T_hom");
      }
    }
    const auto* so = trainer.second_order_state();
    CHECK(so != nullptr && so->cs_steps > 0 && so->slm_steps > 0,
          "Full 3-track combo must execute both CS-LM-TR and SLM");
    CHECK(trainer.sgdr_has_best(), "Full 3-track combo must track SGDR best basin once exact Hamiltonian resumes");
    std::printf("  -> Full 3-track FP32 combo on %s: cs=%lld slm=%lld sgdr_best=%.4f Ha (PASS)\n", opt_name.c_str(),
                static_cast<long long>(so->cs_steps), static_cast<long long>(so->slm_steps),
                trainer.sgdr_best_ema_energy());
  }
}

}  // namespace

int main() {
  if (ferminet::cuda::device_count() <= 0) {
    std::puts("SKIP: no CUDA GPU");
    return 0;
  }
  const int gpu_id = pick_gpu_id();
  CudaContext ctx(gpu_id, /*arena_bytes=*/64ULL << 20);
  std::printf("Running cross-track optimizer integration tests on GPU %d...\n", gpu_id);

  test_interaction_A_homotopy_sgdr_deferral(gpu_id);
  test_interaction_B_is_weights_plus_ek_ps_clip(ctx, gpu_id);
  test_interaction_C_landscape_plus_second_order(gpu_id);
  test_interactions_D_E_candidates_and_full_combo(ctx, gpu_id);

  if (g_fail == 0) {
    std::printf("ALL CROSS-TRACK OPTIMIZER TESTS PASSED!\n");
    return 0;
  }
  std::fprintf(stderr, "CROSS-TRACK OPTIMIZER TESTS FAILED: %d failure(s)\n", g_fail);
  return 1;
}
