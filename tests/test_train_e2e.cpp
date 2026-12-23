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
#include "ferminet/core/rng.hpp"
#include "ferminet/opt/rnc.hpp"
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

  // RES optimizer (H=1 default & H=4 streaming ring + checkpoint continuity):
  auto cr1 = c_rt;
  cr1.pretrain.method = "none";
  opt::presets::apply_res_preset(cr1, /*ring_slots=*/1, /*subsample_size=*/16, /*rnc_order=*/2,
                                 /*ck_ekfac=*/true);
  cr1.optim.res.geodesic_warmup_steps = 1;
  cr1.log.save_path = "/tmp/test_res_e2e_ckpt";
  std::filesystem::remove_all(cr1.log.save_path);
  train::Trainer tr_r1(cr1, quiet_opts(83));
  tr_r1.burn_in(10);
  const auto hr1 = tr_r1.run(4);
  CHECK(std::isfinite(hr1.back().energy), "NodusFormer RES (H=1) non-finite");
  const std::string ckpt = tr_r1.save_checkpoint();

  auto cr4 = c_rt;
  cr4.pretrain.method = "none";
  opt::presets::apply_res_preset(cr4, /*ring_slots=*/4, /*subsample_size=*/16, /*rnc_order=*/2,
                                 /*ck_ekfac=*/true);
  cr4.optim.res.cov_warmup_steps = 0;
  cr4.optim.res.geodesic_warmup_steps = 1;
  cr4.log.restore_path = ckpt;
  train::Trainer tr_r4(cr4, quiet_opts(84));
  tr_r4.initialize();
  const auto hr4 = tr_r4.run(5);
  std::printf("  NodusFormer/RES: H=1 E = %.5f Ha | H=4 (restored) E = %.5f Ha\n",
              hr1.back().energy, hr4.back().energy);
  CHECK(std::isfinite(hr4.back().energy), "NodusFormer RES (H=4) non-finite");
  std::filesystem::remove_all(cr1.log.save_path);
}

void test_res_checkpoint_equivalence() {
  std::printf("=== 12. Real-Wavefunction VJP & RES Uninterrupted vs Checkpoint-Resumed Equivalence ===\n");

  // 12a. Direct `WavefunctionCurveEvaluator::eval_full_batch_d2_vjp` on real He FermiNet & Li NodusFormer:
  auto verify_real_wf_vjp = [](const char* label, opt::FermiNetConfig cfg, std::uint64_t seed) {
    train::TrainerOptions opts = quiet_opts(seed);
    opts.verbose = false;
    opts.num_threads = 2;
    train::Trainer tr(cfg, opts);
    tr.initialize();
    tr.burn_in(5);

    Wavefunction& wf = tr.wavefunction();
    const core::Tensor<double>& pos = tr.walkers();
    const std::size_t B = pos.dim(0);
    const std::size_t P = wf.num_params();
    const std::size_t ne = wf.system().num_electrons();
    const std::size_t nd = static_cast<std::size_t>(wf.system().ndim);

    std::vector<double> theta(P, 0.0), v1(P, 0.0), v2(P, 0.0);
    wf.get_params(theta.data());
    core::PCG64 rng(seed ^ 0xBEEFULL);
    rng.fill_normal(v1.data(), P, 0.0, 0.005);
    rng.fill_normal(v2.data(), P, 0.0, 0.005);

    core::Tensor<double> O_all({B, P}, false);
    core::Arena arena;
    for (std::size_t b = 0; b < B; ++b) {
      arena.reset();
      core::ConstMatrixView R_b(pos.matrix_view().row_ptr(b), ne, nd);
      wf.eval_param_grad(R_b, O_all.matrix_view().row_ptr(b), nullptr, arena, nullptr);
    }

    opt::WavefunctionCurveEvaluator eval(wf, pos.matrix_view(), 2);
    for (bool self_curv : {false, true}) {
      const double* d1 = self_curv ? v2.data() : v1.data();
      std::vector<double> g_vjp(P, 0.0);
      const bool ok = eval.eval_full_batch_d2_vjp(theta.data(), d1, v2.data(), 0.0, g_vjp.data());
      CHECK(ok, "%s (%s) eval_full_batch_d2_vjp returned false", label, self_curv ? "Self2pt" : "Polar4pt");

      std::vector<double> f2(B, 0.0);
      eval.eval_d2_log_psi(theta.data(), d1, v2.data(), f2.data(), nullptr);
      double f2_bar = 0.0;
      for (double v : f2) f2_bar += v / static_cast<double>(B);
      std::vector<double> g_ref(P, 0.0);
      for (std::size_t b = 0; b < B; ++b) {
        const double wb = (f2[b] - f2_bar) / static_cast<double>(B);
        const double* Ob = O_all.matrix_view().row_ptr(b);
        for (std::size_t j = 0; j < P; ++j) g_ref[j] += wb * Ob[j];
      }
      double max_err = 0.0, ref_inf = 0.0;
      for (std::size_t j = 0; j < P; ++j) {
        max_err = std::max(max_err, std::abs(g_vjp[j] - g_ref[j]));
        ref_inf = std::max(ref_inf, std::abs(g_ref[j]));
      }
      const double rel_err = max_err / std::max(ref_inf, 1.0e-12);
      std::printf("  [%s VJP %s] B=%zu P=%zu rel_err=%.2e\n",
                  label, self_curv ? "Self2pt" : "Polar4pt", B, P, rel_err);
      CHECK(ref_inf > 1.0e-8 && rel_err < 2.0e-4, "%s (%s) VJP mismatch rel_err=%.3e",
            label, self_curv ? "Self2pt" : "Polar4pt", rel_err);

      std::vector<double> theta_after(P, 0.0);
      wf.get_params(theta_after.data());
      double restore_err = 0.0;
      for (std::size_t j = 0; j < P; ++j) restore_err = std::max(restore_err, std::abs(theta_after[j] - theta[j]));
      CHECK(restore_err == 0.0, "%s eval_full_batch_d2_vjp altered wf params by %.3e", label, restore_err);
    }
  };

  {
    auto cf = small_config("he", 16, "res");
    cf.network.determinants = 2;
    cf.network.ferminet.hidden_dims = {{16, 8}, {16, 8}};
    cf.sync_subconfigs();
    verify_real_wf_vjp("He-FermiNet", cf, 901);
  }
  {
    auto cn = small_config("li", 16, "res");
    opt::presets::apply_nodusformer_preset(cn);
    cn.network.determinants = 2;
    cn.network.nodusformer.num_layers = 1;
    cn.network.nodusformer.embed_dim = 16;
    cn.network.nodusformer.num_heads = 2;
    cn.network.nodusformer.heads_dim = 8;
    cn.network.nodusformer.qk_dim = 4;
    cn.network.nodusformer.mlp_hidden_dims = {16};
    cn.network.nodusformer.dense_steps = std::vector<int>{};
    cn.network.nodusformer.lowrank_rank = 4;
    cn.network.nodusformer.pair_jastrow_ctx_dim = 4;
    cn.network.nodusformer.pair_jastrow_hidden_dim = 8;
    cn.sync_subconfigs();
    verify_real_wf_vjp("Li-NodusFormer", cn, 902);
  }

  // 12b. Strict uninterrupted vs checkpoint-resumed `Trainer` equivalence for RES (H=1 and H=4):
  auto run_res_ckpt_equiv = [](std::size_t ring_slots, std::int64_t n1, std::int64_t n2,
                               int eig_every, std::uint64_t seed) {
    const std::string dir =
        (std::filesystem::temp_directory_path() /
         ("ferminet_e2e_res_ckpt_H" + std::to_string(ring_slots)))
            .string();
    std::filesystem::remove_all(dir);

    auto c = small_config("he", 32, "res");
    c.network.determinants = 2;
    c.network.ferminet.hidden_dims = {{16, 8}, {16, 8}};
    c.mcmc.kernel = "legacy";
    c.mcmc.steps = 5;
    c.mcmc.adapt_frequency = 100;  // keep fixed move width during short equivalence window
    opt::presets::apply_res_preset(c, /*ring_slots=*/ring_slots, /*subsample_size=*/8,
                                   /*rnc_order=*/2, /*ck_ekfac=*/true);
    c.optim.res.cov_ema_decay = 1.0e-30;  // strictly in (0, 1] with 1 + 1e-30 == 1 in FP64 -> exact single-step marginal
    c.optim.res.cov_update_every = 1;
    c.optim.res.eig_update_every = eig_every;
    c.optim.res.cov_warmup_steps = 0;
    c.optim.res.damping.mode = opt::DampingMode::Fixed;
    c.optim.res.damping.damping = 1.0e-3;
    c.optim.res.geodesic_warmup_steps = 1;
    c.optim.res.geodesic_full_batch_vjp = true;
    c.optim.res.geodesic_oos_guard = true;
    c.optim.res.geodesic_compare_tangent = true;
    c.optim.res.adaptive_fs_tr = true;
    c.optim.res.use_oos_trust_region = true;
    c.sync_subconfigs();

    train::TrainerOptions opts = quiet_opts(seed);
    opts.verbose = false;
    opts.num_threads = 2;

    // Uninterrupted run: N1 + N2 steps
    train::Trainer tr_unint(c, opts);
    tr_unint.burn_in(10);
    const auto h_unint = tr_unint.run(n1 + n2);

    // Split run: N1 steps -> save checkpoint -> fresh Trainer loads checkpoint -> N2 steps
    train::Trainer tr_p1(c, opts);
    tr_p1.burn_in(10);
    (void)tr_p1.run(n1);
    std::vector<double> p_at_save(tr_p1.wavefunction().num_params());
    tr_p1.wavefunction().get_params(p_at_save.data());
    (void)tr_p1.save_checkpoint(dir);

    auto c_res = c;
    c_res.log.restore_path = dir;
    train::Trainer tr_p2(c_res, opts);
    tr_p2.initialize();
    CHECK(tr_p2.current_step() == n1, "RES H=%zu restored step=%lld (expected %lld)",
          ring_slots, static_cast<long long>(tr_p2.current_step()), static_cast<long long>(n1));
    std::vector<double> p_restored(tr_p2.wavefunction().num_params());
    tr_p2.wavefunction().get_params(p_restored.data());
    double max_restore_dp = 0.0;
    for (std::size_t j = 0; j < p_at_save.size(); ++j) {
      max_restore_dp = std::max(max_restore_dp, std::abs(p_at_save[j] - p_restored[j]));
    }
    CHECK(max_restore_dp == 0.0, "RES H=%zu restored params differ by %.3e", ring_slots, max_restore_dp);

    const auto h_p2 = tr_p2.run(n2);
    CHECK(tr_p2.current_step() == tr_unint.current_step() && tr_p2.current_step() == n1 + n2,
          "RES H=%zu final step mismatch: resumed=%lld vs uninterrupted=%lld",
          ring_slots, static_cast<long long>(tr_p2.current_step()),
          static_cast<long long>(tr_unint.current_step()));

    double max_e_diff = 0.0, max_sn_diff = 0.0, max_d2_diff = 0.0;
    for (std::int64_t k = 0; k < n2; ++k) {
      const auto& ref = h_unint[static_cast<std::size_t>(n1 + k)];
      const auto& res = h_p2[static_cast<std::size_t>(k)];
      CHECK(res.step == ref.step && res.finite, "RES H=%zu step=%lld mismatch or non-finite",
            ring_slots, static_cast<long long>(ref.step));
      max_e_diff = std::max(max_e_diff, std::abs(res.energy - ref.energy));
      max_sn_diff = std::max(max_sn_diff, std::abs(res.opt.step_norm - ref.opt.step_norm));
      max_d2_diff = std::max(max_d2_diff, std::abs(res.opt.rnc.d2_norm_sq - ref.opt.rnc.d2_norm_sq));
    }

    const std::size_t P = tr_unint.wavefunction().num_params();
    std::vector<double> p_unint(P), p_resumed(P);
    tr_unint.wavefunction().get_params(p_unint.data());
    tr_p2.wavefunction().get_params(p_resumed.data());
    double max_p_diff = 0.0;
    for (std::size_t j = 0; j < P; ++j) {
      max_p_diff = std::max(max_p_diff, std::abs(p_unint[j] - p_resumed[j]));
    }
    std::printf("  [Trainer RES H=%zu N1=%lld+N2=%lld] max_dP=%.2e | max_dE=%.2e | max_dStepNorm=%.2e | max_dD2=%.2e\n",
                ring_slots, static_cast<long long>(n1), static_cast<long long>(n2),
                max_p_diff, max_e_diff, max_sn_diff, max_d2_diff);
    CHECK(max_p_diff < 1.0e-10 && max_e_diff < 1.0e-10 && max_sn_diff < 1.0e-10 && max_d2_diff < 1.0e-10,
          "RES H=%zu uninterrupted vs resumed mismatch (dP=%.3e, dE=%.3e, dSN=%.3e, dD2=%.3e)",
          ring_slots, max_p_diff, max_e_diff, max_sn_diff, max_d2_diff);
    std::filesystem::remove_all(dir);
  };

  run_res_ckpt_equiv(/*ring_slots=*/1, /*n1=*/3, /*n2=*/3, /*eig_every=*/1, /*seed=*/911);
  run_res_ckpt_equiv(/*ring_slots=*/4, /*n1=*/4, /*n2=*/4, /*eig_every=*/8, /*seed=*/912);
}

void test_audit_remediation_e2e() {
  std::printf("[e2e] test_audit_remediation_e2e (P0.3 post-restore & P1.1e spinor/SMC)...\n");

  // 1. P0.3: Restore kfac, kspring, and ekspring at non-multiple invert_every / eig_update_every
  //    with restore_warmup_steps = 0 and step cleanly!
  for (const std::string opt_name : {"kfac", "kspring", "ekspring"}) {
    const std::string dir = "/tmp/nf_e2e_p03_" + opt_name;
    std::filesystem::remove_all(dir);
    std::filesystem::create_directories(dir);

    auto make_cfg = [&]() {
      auto cfg = opt::presets::make_atom("He");
      cfg.batch_size = 8;
      cfg.optim.optimizer = opt_name;
      cfg.optim.restore_warmup_steps = 0;  // critical: force cold-estimator post-restore step!
      cfg.optim.init_warmup_steps = 0;
      cfg.optim.kfac.invert_every = 5;
      cfg.optim.kfac.cov_update_every = 1;
      cfg.optim.kspring.invert_every = 5;
      cfg.optim.kspring.cov_update_every = 1;
      cfg.optim.kspring.subsample_size = 4;
      cfg.optim.ekspring.eig_update_every = 5;
      cfg.optim.ekspring.cov_update_every = 5;
      cfg.optim.ekspring.cov_warmup_steps = 0;
      cfg.optim.ekspring.subsample_size = 4;
      cfg.optim.ekspring.use_geodesic = false;
      cfg.optim.ekspring.use_oos_trust_region = false;
      cfg.network.network_type = "ferminet";
      cfg.network.determinants = 1;
      cfg.network.ferminet.hidden_dims = {{8, 4}};
      cfg.mcmc.burn_in = 1;
      cfg.mcmc.steps = 1;
      cfg.log.save_path = dir;
      cfg.sync_subconfigs();
      return cfg;
    };

    train::TrainerOptions opts;
    opts.seed = 4242ULL;
    opts.num_threads = 1;
    opts.verbose = false;
    opts.write_outputs = false;

    std::string ckpt;
    {
      train::Trainer tr1(make_cfg(), opts);
      tr1.initialize();
      tr1.burn_in(1);
      auto h1 = tr1.run(3);
      CHECK(h1.size() == 3 && tr1.current_step() == 3, "P0.3: phase-1 ran 3 steps");
      ckpt = tr1.save_checkpoint(dir);
    }

    auto cfg2 = make_cfg();
    cfg2.log.restore_path = ckpt;
    train::Trainer tr2(cfg2, opts);
    tr2.initialize();
    auto h2 = tr2.run(2);  // steps 3 and 4 (neither is a multiple of 5!)
    CHECK(h2.size() == 2 && h2[0].finite && h2[1].finite,
          "P0.3: %s post-restore at step=3 (invert_every=5) completed cleanly", opt_name.c_str());
    CHECK(std::isfinite(h2[0].opt.step_norm) && h2[0].opt.step_norm > 0.0,
          "P0.3: %s step 3 produced finite positive update", opt_name.c_str());

    std::filesystem::remove_all(dir);
  }

  // 2. P1.1e: Spinor wavefunction rejects unsupported 2nd-order optimizers & runs supported ones;
  //    Non-spinor SMC + kfac/ekspring runs cleanly:
  {
    auto make_spinor_cfg = [](const std::string& opt_name) {
      auto cfg = opt::presets::make_atom("He");
      cfg.batch_size = 8;
      cfg.system.relativistic.hamiltonian = "zora_so";
      cfg.network.spinor = true;
      cfg.network.complex_output = true;
      cfg.network.network_type = "psiformer";
      cfg.network.determinants = 1;
      cfg.network.psiformer.num_layers = 1;
      cfg.network.psiformer.num_heads = 2;
      cfg.network.psiformer.heads_dim = 4;
      cfg.network.psiformer.mlp_hidden_dims = {8};
      cfg.mcmc.burn_in = 1;
      cfg.mcmc.steps = 1;
      cfg.optim.optimizer = opt_name;
      cfg.sync_subconfigs();
      return cfg;
    };

    train::TrainerOptions opts;
    opts.seed = 1717ULL;
    opts.num_threads = 1;
    opts.verbose = false;
    opts.write_outputs = false;

    for (const std::string bad_opt : {"kspring", "ekspring", "res"}) {
      bool threw = false;
      try {
        train::Trainer tr(make_spinor_cfg(bad_opt), opts);
        tr.initialize();
      } catch (const std::invalid_argument&) {
        threw = true;
      }
      CHECK(threw, "P1.1e: spinor + %s throws std::invalid_argument", bad_opt.c_str());
    }

    {
      auto cfg_sp_rnc = make_spinor_cfg("spring");
      cfg_sp_rnc.optim.spring.rnc.order = 2;
      bool threw_sp = false;
      try {
        train::Trainer tr(cfg_sp_rnc, opts);
        tr.initialize();
      } catch (const std::invalid_argument&) {
        threw_sp = true;
      }
      CHECK(threw_sp, "P1.1e: spinor + spring(rnc_order=2) throws std::invalid_argument");
    }

    for (const std::string ok_opt : {"adam", "kfac", "spring"}) {
      train::Trainer tr(make_spinor_cfg(ok_opt), opts);
      tr.initialize();
      auto hist = tr.run(2);
      CHECK(hist.size() == 2 && hist[0].finite && hist[1].finite,
            "P1.1e: spinor + %s completes 2 finite steps", ok_opt.c_str());
    }

    // Non-spinor SMC + kfac & ekspring:
    for (const std::string smc_opt : {"kfac", "ekspring"}) {
      auto cfg = opt::presets::make_atom("He");
      cfg.batch_size = 8;
      cfg.optim.optimizer = smc_opt;
      cfg.optim.ekspring.subsample_size = 4;
      cfg.optim.ekspring.use_geodesic = false;
      cfg.optim.ekspring.use_oos_trust_region = false;
      cfg.network.network_type = "ferminet";
      cfg.network.determinants = 1;
      cfg.network.ferminet.hidden_dims = {{8, 4}};
      cfg.mcmc.kernel = "rwmh";
      cfg.mcmc.burn_in = 1;
      cfg.mcmc.steps = 1;
      cfg.smc.enabled = true;
      cfg.sync_subconfigs();
      train::Trainer tr(cfg, opts);
      tr.initialize();
      auto hist = tr.run(2);
      CHECK(hist.size() == 2 && hist[0].finite && hist[1].finite,
            "P1.1e: SMC + %s completes 2 finite steps", smc_opt.c_str());
    }
  }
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
      {"nodusformer", test_nodusformer_e2e}, {"res_ckpt", test_res_checkpoint_equivalence},
      {"audit_1b", test_audit_remediation_e2e}};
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
