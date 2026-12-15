// End-to-end training tests for ferminet_train (Trainer): convergence, checkpoint continuity,
// pseudopotentials, excited states, WQMC, and basis-anchor / max-min objectives.
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "ferminet/core/parallel.hpp"
#include "ferminet/train/trainer.hpp"

using namespace ferminet;

namespace {

int g_fail = 0;

#define CHECK(cond, ...)                                                 \
  do {                                                                   \
    if (!(cond)) {                                                       \
      std::printf("  [FAIL] %s:%d: %s | ", __FILE__, __LINE__, #cond);   \
      std::printf(__VA_ARGS__);                                          \
      std::printf("\n");                                                 \
      ++g_fail;                                                          \
    }                                                                    \
  } while (0)

double tail_mean(const std::vector<train::TrainStepStats>& h, std::size_t n) {
  n = std::min(n, h.size());
  double s = 0.0;
  for (std::size_t i = h.size() - n; i < h.size(); ++i) s += h[i].energy;
  return s / static_cast<double>(n);
}

/// Small production-shaped FermiNet config for fast tests.
opt::FermiNetConfig small_config(const std::string& preset, std::size_t batch, const std::string& optimizer) {
  opt::FermiNetConfig c = train::make_preset(preset);
  c.batch_size = batch;
  c.network.network_type = "ferminet";
  c.network.determinants = 4;
  c.network.ferminet.hidden_dims = {{64, 16}, {64, 16}, {64, 16}};
  c.network.envelope = "isotropic";
  c.pretrain.method = "none";
  c.mcmc.kernel = "legacy";
  c.mcmc.steps = 10;
  c.mcmc.burn_in = 200;
  c.mcmc.move_width = 0.2;
  c.optim.optimizer = optimizer;
  c.optim.clip_local_energy = 5.0;
  c.log.save_path.clear();
  c.log.restore_path.clear();
  c.sync_subconfigs();
  return c;
}

train::TrainerOptions quiet_opts(std::uint64_t seed = 7) {
  train::TrainerOptions o;
  o.seed = seed;
  o.verbose = true;
  o.print_every = 50;
  o.write_outputs = false;
  return o;
}

using Clock = std::chrono::steady_clock;
double secs(Clock::time_point t0) { return std::chrono::duration<double>(Clock::now() - t0).count(); }

// -----------------------------------------------------------------------------
void test_he_spring() {
  std::printf("=== 1. He (2e) P-SPRING convergence to -2.90372 Ha ===\n");
  auto c = small_config("he", 1024, "spring");
  c.optim.lr = {0.05, 1.0, 1000.0};
  c.optim.spring.damping.damping = 1e-3;
  c.optim.spring.norm_constraint = 0.02;
  c.sync_subconfigs();
  c.optim.spring.lr = c.optim.lr;
  const auto t0 = Clock::now();
  train::Trainer tr(c, quiet_opts());
  tr.burn_in();
  const auto h = tr.run(400);
  const double e = tail_mean(h, 100);
  const double err_mha = (e - (-2.903724)) * 1e3;
  std::printf("  He SPRING: <E>_last100 = %.6f Ha (err %.2f mHa) in %.1f s, %.1f ms/step\n", e, err_mha,
              secs(t0), 1e3 * secs(t0) / 400.0);
  CHECK(std::abs(err_mha) < 2.0, "He energy %.6f off by %.2f mHa", e, err_mha);
}

void test_he_kfac() {
  std::printf("=== 2. He (2e) native KFAC convergence ===\n");
  auto c = small_config("he", 512, "kfac");
  c.optim.lr = {0.05, 1.0, 1000.0};
  c.sync_subconfigs();
  const auto t0 = Clock::now();
  train::Trainer tr(c, quiet_opts(11));
  tr.burn_in();
  const auto h = tr.run(600);
  const double e = tail_mean(h, 100);
  const double err_mha = (e - (-2.903724)) * 1e3;
  std::printf("  He KFAC: <E>_last100 = %.6f Ha (err %.2f mHa) in %.1f s\n", e, err_mha, secs(t0));
  CHECK(std::abs(err_mha) < 2.0, "He KFAC energy %.6f off by %.2f mHa", e, err_mha);
}

void test_li_spring() {
  std::printf("=== 3. Li (3e) P-SPRING convergence ===\n");
  auto c = small_config("li", 1024, "spring");
  c.pretrain.method = "hf";  // C++ STO-3G ROHF + orbital-MSE pretraining
  c.pretrain.iterations = 500;
  c.optim.lr = {0.05, 1.0, 1000.0};
  c.optim.spring.norm_constraint = 0.02;
  c.sync_subconfigs();
  c.optim.spring.lr = c.optim.lr;
  const auto t0 = Clock::now();
  train::Trainer tr(c, quiet_opts(3));
  tr.pretrain();
  tr.burn_in();
  const auto h = tr.run(600);
  const double e = tail_mean(h, 100);
  const double err_mha = (e - (-7.47806)) * 1e3;
  std::printf("  Li SPRING: <E>_last100 = %.6f Ha (err %.2f mHa) in %.1f s\n", e, err_mha, secs(t0));
  CHECK(err_mha < 5.0 && err_mha > -2.0, "Li energy %.6f off by %.2f mHa", e, err_mha);
}

void test_c_ccecp() {
  std::printf("=== 4. C ccECP (4 valence e) training with nonlocal ECP ===\n");
  auto c = small_config("c_ccecp", 512, "spring");
  c.optim.lr = {0.05, 1.0, 1000.0};
  c.optim.spring.norm_constraint = 0.02;
  c.sync_subconfigs();
  c.optim.spring.lr = c.optim.lr;
  const auto t0 = Clock::now();
  train::Trainer tr(c, quiet_opts(5));
  tr.initialize();
  CHECK(tr.system().num_electrons() == 4, "valence electrons = %zu", tr.system().num_electrons());
  CHECK(tr.hamiltonian().has_nonlocal_ecp(), "nonlocal ECP inactive");
  tr.burn_in();
  const auto h = tr.run(800);
  const double e = tail_mean(h, 100);
  // ccECP carbon atom reference (triplet ground state): ~ -5.43 Ha.
  std::printf("  C ccECP: <E>_last100 = %.6f Ha in %.1f s\n", e, secs(t0));
  CHECK(std::isfinite(e) && e < -5.35 && e > -5.50, "C ccECP energy %.6f", e);
}

void test_checkpoint_continuity() {
  std::printf("=== 5. .npz checkpoint save/restore continuity (Adam) ===\n");
  const std::string dir = (std::filesystem::temp_directory_path() / "ferminet_e2e_ckpt").string();
  std::filesystem::remove_all(dir);
  auto c = small_config("he", 128, "adam");
  c.optim.lr = {0.01, 1.0, 1000.0};
  c.sync_subconfigs();
  train::Trainer a(c, quiet_opts(21));
  a.burn_in(20);
  a.run(5);
  const std::string path = a.save_checkpoint(dir);
  std::vector<double> pa(a.wavefunction().num_params());
  a.wavefunction().get_params(pa.data());
  // Reference continuation:
  const auto next_a = a.step();

  auto c2 = c;
  c2.log.restore_path = dir;
  train::Trainer b(c2, quiet_opts(21));
  b.initialize();
  std::vector<double> pb(b.wavefunction().num_params());
  b.wavefunction().get_params(pb.data());
  double max_dp = 0.0;
  for (std::size_t i = 0; i < pa.size(); ++i) max_dp = std::max(max_dp, std::abs(pa[i] - pb[i]));
  CHECK(max_dp == 0.0, "restored params differ by %.3e", max_dp);
  CHECK(b.current_step() == 5, "t_init = %lld (expected 5)", static_cast<long long>(b.current_step()));
  const auto next_b = b.step();
  std::printf("  %s | t_init=%lld | next-step E: original %.10f vs restored %.10f\n", path.c_str(),
              static_cast<long long>(b.current_step() - 1), next_a.energy, next_b.energy);
  CHECK(std::abs(next_a.energy - next_b.energy) < 1e-10, "continuation mismatch %.3e",
        std::abs(next_a.energy - next_b.energy));

  // Cross-sampler + cross-optimizer restore triggers automatic burn-in + curvature warmup:
  auto c3 = c;
  c3.log.restore_path = dir;
  c3.mcmc.kernel = "unr_ghmc";
  c3.mcmc.restore_burn_in = 3;
  c3.optim.optimizer = "ekspring";
  c3.optim.restore_warmup_steps = 2;
  c3.optim.ekspring.subsample_size = 32;
  c3.sync_subconfigs();
  train::Trainer cross(c3, quiet_opts(22));
  cross.initialize();
  const auto cross_e0 = cross.evaluate_energy();
  CHECK(std::isfinite(cross_e0.first), "cross-restore evaluate_energy non-finite");
  const auto cross_s = cross.step();
  CHECK(cross_s.finite && cross.current_step() == 6,
        "cross-restore warmup step failed (step=%lld, E=%.6f)",
        static_cast<long long>(cross.current_step()), cross_s.energy);

  // Same-optimizer EK-SPRING v3 checkpoint save/restore parity + legacy v2 backward compatibility:
  {
    const std::string v3_dir = (std::filesystem::temp_directory_path() / "ferminet_e2e_ckpt_ekv3").string();
    std::filesystem::remove_all(v3_dir);
    auto cv3 = small_config("he", 64, "ekspring");
    cv3.optim.lr = {0.02, 1.0, 1000.0};
    cv3.optim.ekspring.subsample_size = 16;
    cv3.optim.ekspring.use_geodesic = false;
    cv3.optim.ekspring.use_oos_trust_region = false;
    cv3.sync_subconfigs();

    train::Trainer eka(cv3, quiet_opts(31));
    eka.burn_in(10);
    eka.run(5);
    const std::string v3_path = eka.save_checkpoint(v3_dir);
    const auto v3_next_a = eka.step();

    auto cv3_r = cv3;
    cv3_r.log.restore_path = v3_dir;
    train::Trainer ekb(cv3_r, quiet_opts(31));
    ekb.initialize();
    const auto v3_next_b = ekb.step();
    CHECK(v3_next_b.finite && std::abs(v3_next_a.energy - v3_next_b.energy) < 1e-10,
          "EK-SPRING v3 save/restore energy mismatch: %.10f vs %.10f",
          v3_next_a.energy, v3_next_b.energy);

    // Strip v3 scalar keys to simulate legacy v2 checkpoint and confirm clean initialization:
    auto loaded = opt::load_checkpoint_npz(v3_path, 0, "ekspring");
    CHECK(loaded.payload.opt_tensors.count("ekspring_last_deff") == 1 &&
              loaded.payload.opt_tensors.count("ekspring_dof_damping") == 1 &&
              loaded.payload.opt_tensors.count("ekspring_adaptive_var") == 1,
          "EK-SPRING v3 checkpoint missing v3 state scalars");
    loaded.payload.opt_tensors.erase("ekspring_last_deff");
    loaded.payload.opt_tensors.erase("ekspring_dof_damping");
    loaded.payload.opt_tensors.erase("ekspring_adaptive_var");
    const std::string v2_dir = (std::filesystem::temp_directory_path() / "ferminet_e2e_ckpt_ekv2").string();
    std::filesystem::remove_all(v2_dir);
    opt::ensure_save_directory(v2_dir);
    opt::save_checkpoint_npz(opt::format_checkpoint_filename(v2_dir, loaded.payload.step), loaded.payload);
    auto cv2_r = cv3;
    cv2_r.log.restore_path = v2_dir;
    train::Trainer ekc(cv2_r, quiet_opts(31));
    ekc.initialize();
    const auto v2_next = ekc.step();
    CHECK(v2_next.finite && ekc.current_step() == 6, "Legacy v2 checkpoint restore into v3 failed");
    std::filesystem::remove_all(v3_dir);
    std::filesystem::remove_all(v2_dir);

    // Tier-0 Phase-2 V3 (Median + 1.182945*MAD clip breakdown point) + V1 (Active SWA + ema_start_step=0)
    // + P1b (GradEma ckpt save/restore parity):
    {
      std::vector<double> el(64, 0.0);
      for (std::size_t i = 0; i < 63; ++i) el[i] = -10.0 + 0.1 * (static_cast<double>(i) - 31.0) / 31.0;
      el[63] = 10000.0;  // Single catastrophic nodal outlier!
      double mean_e = 0.0;
      for (double v : el) mean_e += v;
      mean_e /= 64.0;
      std::vector<double> d_tv(64), c_tv(64), d_mad(64), c_mad(64);
      (void)vmc::clip_local_values(el.data(), 64, mean_e, 5.0, true, true, d_tv.data(), nullptr, false, c_tv.data(), false);
      (void)vmc::clip_local_values(el.data(), 64, mean_e, 5.0, true, true, d_mad.data(), nullptr, false, c_mad.data(), true);
      double sum_dmad = 0.0;
      for (double v : d_mad) sum_dmad += v;
      CHECK(c_tv[63] > 500.0 && c_mad[63] < -9.5 && std::abs(sum_dmad) < 1e-12,
            "V3 MAD clip must clamp 1e4 outlier (c_tv=%.2f, c_mad=%.4f, sum_d=%.2e)",
            c_tv[63], c_mad[63], sum_dmad);

      const std::string t0_dir = (std::filesystem::temp_directory_path() / "ferminet_e2e_ckpt_t0").string();
      std::filesystem::remove_all(t0_dir);
      auto ct0 = small_config("he", 64, "ekspring");
      ct0.optim.lr = {0.02, 1.0, 1000.0};
      ct0.optim.clip_median = true;
      ct0.optim.clip_use_mad = true;
      ct0.optim.ema_decay = 0.9;
      ct0.optim.ema_start_step = 0;
      ct0.optim.swa_reanchor_every = 4;
      ct0.optim.swa_vel_decay = 0.5;
      ct0.optim.ekspring.subsample_size = 16;
      ct0.optim.ekspring.ekfac_max_trace_ratio = 2.5;
      ct0.optim.ekspring.momentum_gain_mode = opt::MomentumGainMode::GradEma;
      ct0.optim.ekspring.ring_slots = 4;
      ct0.optim.ekspring.ring_decay = 0.90;
      ct0.optim.ekspring.cov_warmup_steps = 0;
      ct0.optim.ekspring.use_js_shrinkage = true;
      ct0.optim.ekspring.js_ema_decay = 0.95;
      ct0.optim.ekspring.js_min_weight = 0.15;
      ct0.optim.ekspring.use_geodesic = false;
      ct0.optim.ekspring.use_oos_trust_region = false;
      ct0.sync_subconfigs();

      train::Trainer t0a(ct0, quiet_opts(37));
      t0a.burn_in(8);
      t0a.run(4);  // Triggers SWA re-anchor on step 3 (flushing ring!) + immediate EMA at step 0!
      CHECK(!t0a.ema_params().empty(), "V1 ema_start_step=0 must populate ema_params immediately");
      const std::string t0_path = t0a.save_checkpoint(t0_dir);
      const auto t0_next_a = t0a.step();
      const auto t0_next2_a = t0a.step();
      auto t0_loaded = opt::load_checkpoint_npz(t0_path, 0, "ekspring");
      CHECK(t0_loaded.payload.opt_tensors.count("ekspring_grad_ema") == 1 &&
                t0_loaded.payload.opt_tensors.count("ekspring_grad_long_ema") == 1 &&
                t0_loaded.payload.opt_tensors.count("ekspring_js_var_factor") == 1 &&
                t0_loaded.payload.extra_tensors.count("ema_params") == 1,
            "Tier-0/1 checkpoint must save ekspring_grad_ema, ekspring_grad_long_ema, js_var_factor, and ema_params");

      auto ct0_r = ct0;
      ct0_r.log.restore_path = t0_dir;
      train::Trainer t0b(ct0_r, quiet_opts(37));
      t0b.initialize();
      const std::string t0_dir2 = (std::filesystem::temp_directory_path() / "ferminet_e2e_ckpt_t0b").string();
      std::filesystem::remove_all(t0_dir2);
      const std::string t0_path2 = t0b.save_checkpoint(t0_dir2);
      auto t0_re = opt::load_checkpoint_npz(t0_path2, 0, "ekspring");
      double ge_diff = 0.0, gl_diff = 0.0;
      const auto& ge1 = t0_loaded.payload.opt_tensors.at("ekspring_grad_ema");
      const auto& ge2 = t0_re.payload.opt_tensors.at("ekspring_grad_ema");
      const auto& gl1 = t0_loaded.payload.opt_tensors.at("ekspring_grad_long_ema");
      const auto& gl2 = t0_re.payload.opt_tensors.at("ekspring_grad_long_ema");
      for (std::size_t j = 0; j < ge1.size(); ++j) ge_diff = std::max(ge_diff, std::abs(ge1[j] - ge2[j]));
      for (std::size_t j = 0; j < gl1.size(); ++j) gl_diff = std::max(gl_diff, std::abs(gl1[j] - gl2[j]));
      const double jvf_diff = std::abs(t0_loaded.payload.opt_tensors.at("ekspring_js_var_factor")[0] -
                                       t0_re.payload.opt_tensors.at("ekspring_js_var_factor")[0]);
      CHECK(ge_diff < 1e-14 && gl_diff < 1e-14 && jvf_diff < 1e-14,
            "Restored fresh Trainer must preserve grad_ema/grad_long_ema/js_var_factor (%.3e, %.3e, %.3e)",
            ge_diff, gl_diff, jvf_diff);
      const auto t0_next_b = t0b.step();
      const auto t0_next2_b = t0b.step();
      CHECK(t0_next_b.finite && t0_next2_b.finite &&
                std::abs(t0_next_a.energy - t0_next_b.energy) < 1e-10,
            "Tier-0/1 GradEma+Ring+JS+ActiveSWA save/restore parity mismatch: %.10f vs %.10f",
            t0_next_a.energy, t0_next_b.energy);
      (void)t0_next2_a;
      std::filesystem::remove_all(t0_dir2);
      std::filesystem::remove_all(t0_dir);
    }
  }

  // Verify `reset_if_nan` refreshes healthy snapshots beyond step 0 (does not rewind to step 0!):
  auto c4 = small_config("he", 64, "ekspring");
  c4.optim.reset_if_nan = true;
  c4.optim.ekspring.subsample_size = 32;
  c4.sync_subconfigs();
  train::Trainer rb(c4, quiet_opts(23));
  rb.burn_in(10);
  std::vector<double> p_step0(rb.wavefunction().num_params());
  rb.wavefunction().get_params(p_step0.data());
  rb.run(12);
  std::vector<double> p_step12(rb.wavefunction().num_params());
  rb.wavefunction().get_params(p_step12.data());
  std::vector<double> p_nan = p_step12;
  p_nan[0] = std::numeric_limits<double>::quiet_NaN();
  rb.wavefunction().set_params(p_nan.data());
  (void)rb.step();
  std::vector<double> p_rec(rb.wavefunction().num_params());
  rb.wavefunction().get_params(p_rec.data());
  double diff_step0 = 0.0;
  bool all_fin = true;
  for (std::size_t i = 0; i < p_rec.size(); ++i) {
    if (!std::isfinite(p_rec[i])) all_fin = false;
    diff_step0 = std::max(diff_step0, std::abs(p_rec[i] - p_step0[i]));
  }
  CHECK(all_fin, "reset_if_nan failed to restore finite params");
  CHECK(diff_step0 > 1e-6, "reset_if_nan rewound all the way to step 0 (diff=%.3e)", diff_step0);
  std::filesystem::remove_all(dir);
}

void test_excited_ensemble() {
  std::printf("=== 6. Excited states: ensemble VMC (states=2) & vmc_overlap ===\n");
  {
    auto c = small_config("he", 256, "kfac");
    c.system.states = 2;
    c.optim.lr = {0.02, 1.0, 1000.0};
    c.sync_subconfigs();
    train::Trainer tr(c, quiet_opts(31));
    tr.burn_in(50);
    const auto h = tr.run(30);
    const double e = tail_mean(h, 10);
    std::printf("  ensemble (states=2) tr(E) = %.5f Ha (He: E0+E1 ~ -2.904 + -2.146)\n", e);
    CHECK(std::isfinite(e) && e < -4.0 && e > -6.0, "ensemble trace %.5f", e);
  }
  {
    auto c = small_config("he", 256, "adam");
    c.system.states = 2;
    c.optim.objective = "vmc_overlap";
    c.optim.lr = {0.005, 1.0, 1000.0};
    c.sync_subconfigs();
    train::Trainer tr(c, quiet_opts(33));
    tr.burn_in(50);
    const auto h = tr.run(20);
    CHECK(h.back().state_energies.size() == 2, "state energies missing");
    std::printf("  vmc_overlap: E0 = %.5f, E1 = %.5f, penalty = %.4f\n", h.back().state_energies[0],
                h.back().state_energies[1], h.back().penalty);
    CHECK(std::isfinite(h.back().state_energies[0]) && std::isfinite(h.back().state_energies[1]), "non-finite");
  }
}

void test_wqmc() {
  std::printf("=== 7. WQMC objective (Adam) ===\n");
  auto c = small_config("he", 128, "adam");
  c.optim.objective = "wqmc";
  c.optim.lr = {0.005, 1.0, 1000.0};
  c.sync_subconfigs();
  train::Trainer tr(c, quiet_opts(41));
  tr.burn_in(30);
  const auto h = tr.run(10);
  std::printf("  WQMC: E = %.5f\n", h.back().energy);
  CHECK(std::isfinite(h.back().energy) && h.back().energy < -2.0, "WQMC energy %.5f", h.back().energy);
}

void test_anchors() {
  std::printf("=== 8. Basis-anchor & Max-Min anchor excited-state objectives ===\n");
  // Reference states: a briefly trained He ground-state network and an independent network.
  auto cg = small_config("he", 256, "spring");
  cg.optim.lr = {0.05, 1.0, 1000.0};
  cg.optim.spring.norm_constraint = 0.02;
  cg.sync_subconfigs();
  cg.optim.spring.lr = cg.optim.lr;
  train::Trainer ground(cg, quiet_opts(51));
  ground.burn_in(100);
  ground.run(60);
  std::shared_ptr<const Wavefunction> ref0 = ground.wavefunction_ptr();
  train::Trainer other(cg, quiet_opts(52));
  other.initialize();
  std::shared_ptr<const Wavefunction> ref1 = other.wavefunction_ptr();

  {
    auto c = small_config("he", 256, "adam");
    c.optim.basis_anchor.enabled = true;
    c.optim.basis_anchor.penalty_weights = {5.0};
    c.optim.basis_anchor.anchor_batch_size = 512;
    c.optim.lr = {0.003, 1.0, 1000.0};
    c.sync_subconfigs();
    train::Trainer tr(c, quiet_opts(53));
    tr.set_anchor_references({ref0});
    tr.burn_in(50);
    const auto h = tr.run(15);
    std::printf("  basis_anchor: E = %.5f, penalty = %.5f\n", h.back().energy, h.back().penalty);
    CHECK(std::isfinite(h.back().energy) && std::isfinite(h.back().penalty), "basis anchor non-finite");
  }
  {
    auto c = small_config("he", 256, "adam");
    c.optim.maxmin_anchor.enabled = true;
    c.optim.maxmin_anchor.num_targets = 1;
    c.optim.maxmin_anchor.anchor_batch_size = 512;
    c.optim.maxmin_anchor.stiefel_steps = 2;
    c.optim.iterations = 20;
    c.optim.lr = {0.003, 1.0, 1000.0};
    c.sync_subconfigs();
    train::Trainer tr(c, quiet_opts(54));
    tr.set_anchor_references({ref0, ref1});
    tr.burn_in(50);
    const auto h = tr.run(20);
    std::printf("  maxmin_anchor: E = %.5f, penalty = %.5f\n", h.back().energy, h.back().penalty);
    CHECK(std::isfinite(h.back().energy) && std::isfinite(h.back().penalty), "maxmin non-finite");
  }
}

void test_psiformer_modern_sampler() {
  std::printf("=== 9. Psiformer + modern sampler (MALA) + LAMB smoke test ===\n");
  auto c = small_config("li", 128, "lamb");
  c.network.network_type = "psiformer";
  c.network.psiformer.num_layers = 2;
  c.network.psiformer.num_heads = 2;
  c.network.psiformer.heads_dim = 16;
  c.network.psiformer.mlp_hidden_dims = {32};
  c.network.jastrow = "default";
  c.mcmc.kernel = "unr_mala";
  c.optim.lr = {0.001, 1.0, 1000.0};
  c.sync_subconfigs();
  train::Trainer tr(c, quiet_opts(61));
  tr.burn_in(30);
  const auto h = tr.run(10);
  std::printf("  Psiformer/MALA/LAMB: E = %.5f, pmove = %.3f\n", h.back().energy, h.back().pmove);
  CHECK(std::isfinite(h.back().energy) && h.back().pmove > 0.1, "psiformer smoke");
}


void test_hf_pretrain() {
  std::printf("=== 10. C++ STO-3G Hartree-Fock + orbital-MSE pretraining (Li) ===\n");
  auto c = small_config("li", 512, "spring");
  c.pretrain.method = "hf";
  c.pretrain.iterations = 300;
  c.optim.lr = {0.05, 1.0, 1000.0};
  c.optim.spring.norm_constraint = 0.02;
  c.sync_subconfigs();
  train::Trainer tr(c, quiet_opts(71));
  tr.initialize();
  CHECK(tr.has_scf(), "no SCF reference (C++ Hartree-Fock missing)");
  const auto hist = tr.pretrain();
  CHECK(!hist.losses.empty() && hist.losses.back() < hist.losses.front(), "pretrain loss did not decrease");
  if (!hist.losses.empty()) {
    std::printf("  orbital MSE: %.4e -> %.4e\n", hist.losses.front(), hist.losses.back());
  }
  tr.burn_in(100);
  const auto e0 = tr.evaluate_energy();
  // Reference: identical network/seed without pretraining.
  auto c0 = c;
  c0.pretrain.method = "none";
  train::Trainer raw(c0, quiet_opts(71));
  raw.burn_in(100);
  const auto er = raw.evaluate_energy();
  std::printf("  E after pretrain (no VMC) = %.5f Ha (var %.3e) vs untrained %.5f Ha (var %.3e)\n",
              e0.first, e0.second, er.first, er.second);
  CHECK(e0.first < er.first - 0.5, "pretraining did not lower energy: %.5f vs %.5f", e0.first, er.first);
}

void test_nodusformer_e2e() {
  std::printf("=== 11. NodusFormer HF pretrain + KFAC + SPRING smoke test (Li) ===\n");
  auto c = small_config("li", 64, "kfac");
  opt::presets::apply_nodusformer_preset(c);
  c.network.determinants = 4;
  c.network.nodusformer.num_layers = 2;
  c.network.nodusformer.embed_dim = 32;
  c.network.nodusformer.num_heads = 2;
  c.network.nodusformer.heads_dim = 8;
  c.network.nodusformer.qk_dim = 4;
  c.network.nodusformer.mlp_hidden_dims = {32};
  c.network.nodusformer.dense_steps = {1};
  c.network.nodusformer.lowrank_rank = 4;
  c.network.nodusformer.pair_jastrow_ctx_dim = 8;
  c.network.nodusformer.pair_jastrow_hidden_dim = 16;
  c.pretrain.method = "hf";
  c.pretrain.iterations = 20;
  c.optim.lr = {0.02, 1.0, 1000.0};
  c.sync_subconfigs();

  // Verify JSON serialization round-trip preserves NodusFormer fields
  const auto c_rt = opt::FermiNetConfig::from_json(c.to_json());
  CHECK(c_rt.network.network_type == "nodusformer" &&
            c_rt.network.nodusformer.embed_dim == 32 &&
            c_rt.network.nodusformer.lowrank_rank == 4 &&
            c_rt.network.nodusformer.dense_steps == std::vector<int>{1},
        "NodusFormer JSON round-trip mismatch");

  train::Trainer tr(c_rt, quiet_opts(81));
  tr.initialize();
  const auto ph = tr.pretrain();
  CHECK(!ph.losses.empty() && ph.losses.back() < ph.losses.front(),
        "NodusFormer CPU pretrain loss did not decrease");
  tr.burn_in(20);
  const auto hk = tr.run(5);
  std::printf("  NodusFormer/KFAC: E = %.5f Ha, pmove = %.3f (pretrain %.3e -> %.3e)\n",
              hk.back().energy, hk.back().pmove, ph.losses.front(), ph.losses.back());
  CHECK(std::isfinite(hk.back().energy), "NodusFormer KFAC non-finite");

  auto cs = c_rt;
  cs.pretrain.method = "none";
  cs.optim.optimizer = "spring";
  cs.sync_subconfigs();
  train::Trainer trs(cs, quiet_opts(82));
  trs.burn_in(10);
  const auto hs = trs.run(5);
  std::printf("  NodusFormer/SPRING: E = %.5f Ha, pmove = %.3f\n", hs.back().energy, hs.back().pmove);
  CHECK(std::isfinite(hs.back().energy), "NodusFormer SPRING non-finite");
}

}  // namespace

int main(int argc, char** argv) {
  std::setvbuf(stdout, nullptr, _IOLBF, 0);
  std::printf("ferminet_cpp end-to-end training tests (threads = %d)\n", core::max_threads());
  const std::string only = (argc > 1) ? argv[1] : "";
  const std::vector<std::pair<std::string, std::function<void()>>> tests = {
      {"he_spring", test_he_spring}, {"he_kfac", test_he_kfac},       {"li", test_li_spring},
      {"c_ccecp", test_c_ccecp},     {"ckpt", test_checkpoint_continuity},
      {"excited", test_excited_ensemble}, {"wqmc", test_wqmc},       {"anchors", test_anchors},
      {"psiformer", test_psiformer_modern_sampler}, {"pretrain", test_hf_pretrain},
      {"nodusformer", test_nodusformer_e2e}};
  const auto t0 = Clock::now();
  for (const auto& [name, fn] : tests) {
    if (!only.empty() && only != name) continue;
    try {
      fn();
    } catch (const std::exception& e) {
      std::printf("  [FAIL] %s threw: %s\n", name.c_str(), e.what());
      ++g_fail;
    }
  }
  std::printf("==== %s (%d failures, %.1f s) ====\n", g_fail == 0 ? "ALL E2E TESTS PASSED" : "E2E FAILURES",
              g_fail, secs(t0));
  return g_fail == 0 ? 0 : 1;
}
