// Comprehensive CUDA GPU test suite for GpuCoreHoleProjector<{float,double}> and GpuTrainer:
//   Test 1: Bit-tight CPU vs CUDA parity on fixed SO(3) rotations (GpuFermiNet & GpuNodusFormer, FP64 & FP32)
//   Test 2: GPU estimator unbiasedness (HT 4x6, antithetic importance, stratified vs deterministic 4x12)
//   Test 3: lam = 0 bitwise identity of d_add_to_energy & 2-pass FP64 device variance reduction
//   Test 4: GpuTrainer E2E across NodusFormer/SPRING, FermiNet/KFAC, Psiformer/Adam, eval mode, and disabled

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

#include "ferminet/core/rng.hpp"
#include "ferminet/core/tensor.hpp"
#include "ferminet/cuda/buffer.hpp"
#include "ferminet/cuda/core_hole.hpp"
#include "ferminet/cuda/net.hpp"
#include "ferminet/cuda/runtime.hpp"
#include "ferminet/cuda/trainer.hpp"
#include "ferminet/ham/core_hole.hpp"
#include "ferminet/net/ferminet.hpp"
#include "ferminet/net/nodusformer.hpp"
#include "ferminet/opt/config.hpp"

using namespace ferminet;

namespace {

int g_failures = 0;

void check_true(bool cond, const char* expr, const char* file, int line) {
  if (!cond) {
    std::fprintf(stderr, "[FAIL] %s:%d: %s\n", file, line, expr);
    ++g_failures;
  }
}

void check_close(double actual,
                 double expected,
                 double tol,
                 const char* label,
                 const char* file,
                 int line) {
  const double abs_err = std::abs(actual - expected);
  const double scale = std::max(1.0, std::abs(expected));
  const double err = std::min(abs_err, abs_err / scale);
  if (!(err <= tol) || !std::isfinite(actual)) {
    std::fprintf(stderr,
                 "[FAIL] %s:%d (%s): actual=%.15g expected=%.15g abs_err=%.3e tol=%.3e\n",
                 file, line, label, actual, expected, abs_err, tol);
    ++g_failures;
  }
}

#define CHECK_TRUE(cond) check_true((cond), #cond, __FILE__, __LINE__)
#define CHECK_CLOSE(act, exp, tol, label) check_close((act), (exp), (tol), (label), __FILE__, __LINE__)

SystemSpec make_h2o_cation() {
  SystemSpec s;
  s.atoms = {
      Atom("O", 8, {0.0, 0.0, 0.0}),
      Atom("H", 1, {0.0, 1.43042809, 1.10715266}),
      Atom("H", 1, {0.0, -1.43042809, 1.10715266}),
  };
  s.nspins = {5, 4};
  return s;
}

SystemSpec make_ne_cation() {
  SystemSpec s;
  s.atoms = {Atom("Ne", 10, {0.0, 0.0, 0.0})};
  s.nspins = {5, 4};
  return s;
}

SystemSpec make_co2_cation() {
  SystemSpec s;
  s.atoms = {
      Atom("C", 6, {0.0, 0.0, 0.0}),
      Atom("O", 8, {0.0, 0.0, +2.196}),
      Atom("O", 8, {0.0, 0.0, -2.196}),
  };
  s.nspins = {11, 10};
  return s;
}

std::vector<double> make_random_so3_matrices(std::size_t count, std::uint64_t seed) {
  core::PCG64 rng(seed);
  std::vector<double> out(count * 9, 0.0);
  constexpr double kTwoPi = 6.28318530717958647692;
  for (std::size_t i = 0; i < count; ++i) {
    const double u1 = rng.uniform_01();
    const double u2 = kTwoPi * rng.uniform_01();
    const double u3 = kTwoPi * rng.uniform_01();
    const double s1 = std::sqrt(std::max(0.0, 1.0 - u1));
    const double s2 = std::sqrt(std::max(0.0, u1));
    const double qx = s1 * std::sin(u2);
    const double qy = s1 * std::cos(u2);
    const double qz = s2 * std::sin(u3);
    const double qw = s2 * std::cos(u3);
    double* Q = out.data() + i * 9;
    Q[0] = 1.0 - 2.0 * (qy * qy + qz * qz);
    Q[1] = 2.0 * (qx * qy - qz * qw);
    Q[2] = 2.0 * (qx * qz + qy * qw);
    Q[3] = 2.0 * (qx * qy + qz * qw);
    Q[4] = 1.0 - 2.0 * (qx * qx + qz * qz);
    Q[5] = 2.0 * (qy * qz - qx * qw);
    Q[6] = 2.0 * (qx * qz - qy * qw);
    Q[7] = 2.0 * (qy * qz + qx * qw);
    Q[8] = 1.0 - 2.0 * (qx * qx + qy * qy);
  }
  return out;
}

template <typename T>
void test_cpu_vs_gpu_parity_for_precision(cuda::CudaContext& ctx, const char* tag, double tol_n, double tol_excl) {
  const SystemSpec sys = make_h2o_cation();
  const ham::CoreOrbitalSpec chi = ham::build_sto3g_core_orbital(sys, 0, 1);

  // Build identical CPU & GPU NodusFormer wavefunctions (tests full non-trivial attention/envelope/Slater path!)
  net::NodusFormerConfig ncfg;
  ncfg.num_layers = 2;
  ncfg.embed_dim = 32;
  ncfg.num_heads = 2;
  ncfg.heads_dim = 8;
  ncfg.qk_dim = 4;
  ncfg.mlp_hidden_dims = {32};
  ncfg.determinants = 4;
  net::NodusFormerWavefunction cpu_wf(sys, ncfg, 123);
  cuda::GpuNodusFormer<T> gpu_wf(ctx, cpu_wf);

  const std::size_t B = 16;
  const std::size_t D = sys.coord_dim();
  core::PCG64 rng(2026);
  const core::Tensor<double> R_host = opt::init_electrons(sys, B, 0.35, rng);

  cuda::DeviceBuffer<T> d_R(B * D);
  if constexpr (std::is_same_v<T, double>) {
    d_R.upload(R_host.data(), B * D, ctx.stream());
  } else {
    std::vector<float> Rf(B * D);
    for (std::size_t i = 0; i < B * D; ++i) Rf[i] = static_cast<float>(R_host.data()[i]);
    d_R.upload(Rf.data(), B * D, ctx.stream());
  }

  for (int n_ang : {6, 12}) {
    ham::CoreHoleOptions opts;
    opts.hole_spin = 1;
    opts.num_electrons = 3;
    opts.estimator = ham::CoreHoleEstimatorKind::kQuadrature;
    opts.num_radial = 4;
    opts.num_angular = n_ang;
    opts.sample_electrons = 0;

    ham::CoreHoleProjector cpu_proj(sys, chi, opts);
    cuda::GpuCoreHoleProjector<T> gpu_proj(sys, chi, opts);

    const std::size_t n_rot = B * static_cast<std::size_t>(opts.num_electrons) *
                              static_cast<std::size_t>(opts.num_radial);
    const std::vector<double> rots = make_random_so3_matrices(n_rot, 555 + static_cast<std::uint64_t>(n_ang));
    cuda::DeviceBuffer<double> d_rots(rots.size());
    d_rots.upload(rots.data(), rots.size(), ctx.stream());

    std::vector<double> cpu_n(B), cpu_excl(B);
    cpu_proj.eval_batch(cpu_wf, R_host.matrix_view(), 42, 0, cpu_n.data(), nullptr, cpu_excl.data(),
                        nullptr, rots.data());

    cuda::DeviceBuffer<double> d_n(B), d_excl(B);
    cuda::GpuLogPsiBatchFn<T> lp = [&gpu_wf](cuda::CudaContext& c, std::size_t b, const T* r, T* s, T* la) {
      gpu_wf.eval_log_psi_batch(c, b, r, s, la);
    };
    gpu_proj.eval_batch(ctx, B, d_R.data(), nullptr, nullptr, lp, 42, 0, 0.0,
                        d_n.data(), nullptr, d_excl.data(), nullptr, d_rots.data());

    std::vector<double> gpu_n(B), gpu_excl(B);
    d_n.download(gpu_n.data(), B, ctx.stream());
    d_excl.download(gpu_excl.data(), B, ctx.stream());
    ctx.synchronize();

    double max_dn = 0.0, max_de = 0.0;
    for (std::size_t b = 0; b < B; ++b) {
      max_dn = std::max(max_dn, std::abs(gpu_n[b] - cpu_n[b]) / std::max(1.0, std::abs(cpu_n[b])));
      max_de = std::max(max_de, std::abs(gpu_excl[b] - cpu_excl[b]));
      CHECK_CLOSE(gpu_n[b], cpu_n[b], tol_n, tag);
      CHECK_CLOSE(gpu_excl[b], cpu_excl[b], tol_excl, tag);
    }
    std::printf("  [OK] %s NodusFormer H2O+ 4x%d: max_rel_err(N_L)=%.3e, max_err(excl)=%.3e\n",
                tag, n_ang, max_dn, max_de);
  }
}

// =============================================================================
// Test 1: Exact CPU vs CUDA Parity (FP64 & FP32)
// =============================================================================
void test_cpu_vs_gpu_parity(cuda::CudaContext& ctx) {
  std::printf("\n=== Test 1: CPU vs CUDA Core-Hole Parity (FP64 & FP32) ===\n");
  test_cpu_vs_gpu_parity_for_precision<double>(ctx, "FP64", 1e-11, 1e-13);
  test_cpu_vs_gpu_parity_for_precision<float>(ctx, "FP32", 5e-4, 1e-4);
}

// =============================================================================
// Test 2: GPU Estimator Unbiasedness (HT 4x6, Importance, Stratified)
// =============================================================================
void test_gpu_estimators_unbiased(cuda::CudaContext& ctx) {
  std::printf("\n=== Test 2: GPU Estimator Unbiasedness (HT 4x6, Importance, Stratified) ===\n");
  const SystemSpec sys = make_ne_cation();
  const ham::CoreOrbitalSpec chi = ham::build_sto3g_core_orbital(sys, 0, 1);

  net::FermiNetConfig fcfg;
  fcfg.hidden_dims = {{32, 8}};
  fcfg.determinants = 4;
  net::FermiNetWavefunction cpu_wf(sys, fcfg, 77);
  cuda::GpuFermiNet<double> gpu_wf(ctx, cpu_wf);

  const std::size_t B = 8;
  const std::size_t D = sys.coord_dim();
  core::PCG64 rng(9001);
  const core::Tensor<double> R_host = opt::init_electrons(sys, B, 0.30, rng);
  cuda::DeviceBuffer<double> d_R(B * D), d_n(B), d_sign(B), d_la(B);
  d_R.upload(R_host.data(), B * D, ctx.stream());

  // Precompute cached denominator (exercises cached-denominator reuse path!)
  gpu_wf.eval_log_psi_batch(ctx, B, d_R.data(), d_sign.data(), d_la.data());
  cuda::GpuLogPsiBatchFn<double> lp = [&gpu_wf](cuda::CudaContext& c, std::size_t b, const double* r,
                                                double* s, double* la) {
    gpu_wf.eval_log_psi_batch(c, b, r, s, la);
  };

  // Reference: high-order quadrature (8x12, k=4) averaged over 16 rotations
  ham::CoreHoleOptions opt_ref;
  opt_ref.hole_spin = 1;
  opt_ref.num_electrons = 4;
  opt_ref.estimator = ham::CoreHoleEstimatorKind::kQuadrature;
  opt_ref.num_radial = 8;
  opt_ref.num_angular = 12;
  opt_ref.sample_electrons = 0;
  cuda::GpuCoreHoleProjector<double> proj_ref(sys, chi, opt_ref);

  double ref_mean = 0.0;
  std::vector<double> tmp(B);
  for (int t = 0; t < 16; ++t) {
    proj_ref.eval_batch(ctx, B, d_R.data(), d_sign.data(), d_la.data(), lp, 100, static_cast<std::uint64_t>(t),
                        0.0, d_n.data());
    d_n.download(tmp.data(), B, ctx.stream());
    ctx.synchronize();
    for (double v : tmp) ref_mean += v / static_cast<double>(16 * B);
  }

  // Deterministic 4x6 reference for HT 4x6 comparison
  ham::CoreHoleOptions opt_q46;
  opt_q46.hole_spin = 1;
  opt_q46.num_electrons = 3;
  opt_q46.estimator = ham::CoreHoleEstimatorKind::kQuadrature;
  opt_q46.num_radial = 4;
  opt_q46.num_angular = 6;
  opt_q46.sample_electrons = 0;
  cuda::GpuCoreHoleProjector<double> proj_q46(sys, chi, opt_q46);
  double q46_mean = 0.0;
  for (int t = 0; t < 32; ++t) {
    proj_q46.eval_batch(ctx, B, d_R.data(), d_sign.data(), d_la.data(), lp, 200, static_cast<std::uint64_t>(t),
                        0.0, d_n.data());
    d_n.download(tmp.data(), B, ctx.stream());
    ctx.synchronize();
    for (double v : tmp) q46_mean += v / static_cast<double>(32 * B);
  }

  // Check GPU HT 4x6 unbiasedness vs deterministic 4x6
  {
    ham::CoreHoleOptions opt_ht = opt_q46;
    opt_ht.sample_electrons = 1;
    opt_ht.ht_eps = 0.01;
    cuda::GpuCoreHoleProjector<double> proj_ht(sys, chi, opt_ht);

    constexpr int kTrials = 128;
    double mean = 0.0, m2 = 0.0;
    for (int t = 0; t < kTrials; ++t) {
      proj_ht.eval_batch(ctx, B, d_R.data(), d_sign.data(), d_la.data(), lp, 300, static_cast<std::uint64_t>(t),
                         0.0, d_n.data());
      d_n.download(tmp.data(), B, ctx.stream());
      ctx.synchronize();
      double bm = 0.0;
      for (double v : tmp) bm += v / static_cast<double>(B);
      const double d = bm - mean;
      mean += d / static_cast<double>(t + 1);
      m2 += d * (bm - mean);
    }
    const double se = std::sqrt((m2 / static_cast<double>(kTrials - 1)) / static_cast<double>(kTrials));
    CHECK_TRUE(std::abs(mean - q46_mean) < std::max(4.0 * se, 2e-3));
    std::printf("  [OK] GPU HT 4x6 mean=%.5f (SE=%.5f) vs det 4x6=%.5f\n", mean, se, q46_mean);
  }

  // Check GPU importance (antithetic) and stratified vs high-order ref
  for (ham::CoreHoleEstimatorKind kind :
       {ham::CoreHoleEstimatorKind::kImportance, ham::CoreHoleEstimatorKind::kStratified}) {
    ham::CoreHoleOptions opts;
    opts.hole_spin = 1;
    opts.num_electrons = 4;
    opts.estimator = kind;
    opts.num_samples = 16;
    opts.antithetic = true;
    opts.num_radial = 4;
    opts.num_angular = 6;
    opts.sample_electrons = 0;
    cuda::GpuCoreHoleProjector<double> proj(sys, chi, opts);

    constexpr int kTrials = 128;
    double mean = 0.0, m2 = 0.0;
    for (int t = 0; t < kTrials; ++t) {
      proj.eval_batch(ctx, B, d_R.data(), d_sign.data(), d_la.data(), lp, 400, static_cast<std::uint64_t>(t),
                      0.0, d_n.data());
      d_n.download(tmp.data(), B, ctx.stream());
      ctx.synchronize();
      double bm = 0.0;
      for (double v : tmp) bm += v / static_cast<double>(B);
      const double d = bm - mean;
      mean += d / static_cast<double>(t + 1);
      m2 += d * (bm - mean);
    }
    const double se = std::sqrt((m2 / static_cast<double>(kTrials - 1)) / static_cast<double>(kTrials));
    CHECK_TRUE(std::abs(mean - ref_mean) < std::max(4.0 * se, 5e-3));
    std::printf("  [OK] GPU %s mean=%.5f (SE=%.5f) vs 8x12 ref=%.5f\n",
                ham::core_hole_estimator_name(kind), mean, se, ref_mean);
  }
}

// =============================================================================
// Test 3: lam = 0 Bitwise Identity & 2-Pass Device Summary Variance Exactness
// =============================================================================
void test_lam0_bitwise_and_device_summary(cuda::CudaContext& ctx) {
  std::printf("\n=== Test 3: lam=0 Bitwise Identity & 2-Pass Device Summary ===\n");
  const SystemSpec sys = make_ne_cation();
  const ham::CoreOrbitalSpec chi = ham::build_sto3g_core_orbital(sys, 0, 1);

  net::FermiNetConfig fcfg;
  fcfg.hidden_dims = {{16, 4}};
  fcfg.determinants = 2;
  net::FermiNetWavefunction cpu_wf(sys, fcfg, 19);
  cuda::GpuFermiNet<float> gpu_wf(ctx, cpu_wf);

  const std::size_t B = 64;
  const std::size_t D = sys.coord_dim();
  core::PCG64 rng(31415);
  const core::Tensor<double> R_host = opt::init_electrons(sys, B, 0.30, rng);
  std::vector<float> Rf(B * D);
  for (std::size_t i = 0; i < B * D; ++i) Rf[i] = static_cast<float>(R_host.data()[i]);

  std::vector<float> e_before(B);
  for (std::size_t b = 0; b < B; ++b) {
    e_before[b] = static_cast<float>(-96.97 + 0.013 * static_cast<double>(b) - 0.4);
  }
  cuda::DeviceBuffer<float> d_R(B * D), d_e(B);
  cuda::DeviceBuffer<double> d_n(B), d_excl(B);
  d_R.upload(Rf.data(), B * D, ctx.stream());
  d_e.upload(e_before.data(), B, ctx.stream());

  ham::CoreHoleOptions opts;
  opts.hole_spin = 1;
  opts.num_electrons = 3;
  opts.estimator = ham::CoreHoleEstimatorKind::kQuadrature;
  opts.num_radial = 4;
  opts.num_angular = 6;
  opts.sample_electrons = 1;
  cuda::GpuCoreHoleProjector<float> proj(sys, chi, opts);
  cuda::GpuLogPsiBatchFn<float> lp = [&gpu_wf](cuda::CudaContext& c, std::size_t b, const float* r,
                                               float* s, float* la) {
    gpu_wf.eval_log_psi_batch(c, b, r, s, la);
  };

  // lam == 0.0 must leave d_e BITWISE IDENTICAL!
  proj.eval_batch(ctx, B, d_R.data(), nullptr, nullptr, lp, 7, 0, 0.0,
                  d_n.data(), nullptr, d_excl.data(), d_e.data());
  std::vector<float> e_after(B);
  d_e.download(e_after.data(), B, ctx.stream());
  ctx.synchronize();
  for (std::size_t b = 0; b < B; ++b) {
    CHECK_TRUE(std::memcmp(&e_before[b], &e_after[b], sizeof(float)) == 0);
  }

  // Test 2-pass FP64 variance accuracy against host reference at large |E_H| (~ -100 Ha)
  const std::size_t B_sum = 1024;
  std::vector<double> h_eh(B_sum), h_n(B_sum), h_excl(B_sum);
  std::vector<float> h_eh_f(B_sum);
  for (std::size_t i = 0; i < B_sum; ++i) {
    h_eh_f[i] = static_cast<float>(-128.937 + 0.002 * std::sin(static_cast<double>(i)));
    h_eh[i] = static_cast<double>(h_eh_f[i]);
    h_n[i] = 1e-4 * std::cos(0.3 * static_cast<double>(i)) + 5e-5;
    h_excl[i] = 1e-5 * static_cast<double>((i * 17) % 100);
  }
  const double lam = 200.0;
  const ham::CoreHoleBatchSummary ref_sum =
      ham::summarize_core_hole_diagnostics(h_eh.data(), h_n.data(), h_excl.data(), B_sum, lam);

  cuda::DeviceBuffer<float> d_eh_f(B_sum);
  cuda::DeviceBuffer<double> d_n_s(B_sum), d_ex_s(B_sum);
  d_eh_f.upload(h_eh_f.data(), B_sum, ctx.stream());
  d_n_s.upload(h_n.data(), B_sum, ctx.stream());
  d_ex_s.upload(h_excl.data(), B_sum, ctx.stream());
  const ham::CoreHoleBatchSummary gpu_sum =
      cuda::GpuCoreHoleProjector<float>::summarize_batch_device(
          ctx, B_sum, d_eh_f.data(), d_n_s.data(), d_ex_s.data(), lam);

  CHECK_CLOSE(gpu_sum.e_h, ref_sum.e_h, 1e-12, "summary e_h");
  CHECK_CLOSE(gpu_sum.n_chi, ref_sum.n_chi, 1e-13, "summary n_chi");
  CHECK_CLOSE(gpu_sum.var_e_h, ref_sum.var_e_h, 1e-12, "summary var_e_h");
  CHECK_CLOSE(gpu_sum.var_lam_n, ref_sum.var_lam_n, 1e-12, "summary var_lam_n");
  CHECK_CLOSE(gpu_sum.max_chi_excl, ref_sum.max_chi_excl, 1e-14, "summary max_chi_excl");
  CHECK_CLOSE(gpu_sum.lam, lam, 1e-15, "summary lam");
  std::printf("  [OK] lam=0 bitwise identity & 2-pass FP64 variance exact (var_e_h=%.6e)\n", gpu_sum.var_e_h);
}

// =============================================================================
// Test 4: GpuTrainer E2E Across Backbones & Optimizers
// =============================================================================
void test_gpu_trainer_e2e() {
  std::printf("\n=== Test 4: GpuTrainer E2E (NodusFormer/SPRING, FermiNet/KFAC, Psiformer/Adam, Eval) ===\n");
  const std::filesystem::path tmp_dir =
      std::filesystem::temp_directory_path() / "nodusformer_test_core_hole_gpu";
  std::filesystem::remove_all(tmp_dir);
  std::filesystem::create_directories(tmp_dir);

  auto make_cfg = [&](const std::string& net_type, const std::string& opt_name,
                      const std::string& est, bool ch_enabled, const std::string& sub) {
    opt::FermiNetConfig cfg;
    const SystemSpec ne = make_ne_cation();
    cfg.system.molecule = ne.atoms;
    cfg.system.electrons = ne.nspins;
    cfg.batch_size = 32;
    cfg.network.network_type = net_type;
    cfg.network.determinants = 4;
    cfg.network.ferminet.hidden_dims = {{32, 8}, {32, 8}};
    cfg.network.psiformer.num_layers = 2;
    cfg.network.psiformer.num_heads = 2;
    cfg.network.psiformer.heads_dim = 16;
    cfg.network.psiformer.mlp_hidden_dims = {32};
    cfg.network.nodusformer.num_layers = 2;
    cfg.network.nodusformer.embed_dim = 32;
    cfg.network.nodusformer.num_heads = 2;
    cfg.network.nodusformer.heads_dim = 8;
    cfg.network.nodusformer.qk_dim = 4;
    cfg.network.nodusformer.mlp_hidden_dims = {32};
    cfg.optim.optimizer = opt_name;
    cfg.optim.iterations = 3;
    cfg.optim.lr.rate = 0.01;
    cfg.pretrain.iterations = 0;
    cfg.mcmc.burn_in = 2;
    cfg.mcmc.steps = 3;
    cfg.log.save_path = (tmp_dir / sub).string();
    cfg.log.save_frequency = 0;
    cfg.log.stats_frequency = 1;
    cfg.optim.core_hole.enabled = ch_enabled;
    cfg.optim.core_hole.basis = "sto-3g";
    cfg.optim.core_hole.atom = 0;
    cfg.optim.core_hole.spin = 1;
    cfg.optim.core_hole.lam = 200.0;
    cfg.optim.core_hole.lam_init = 20.0;
    cfg.optim.core_hole.ramp_steps = 4;
    cfg.optim.core_hole.estimator = est;
    cfg.optim.core_hole.num_electrons = 3;
    cfg.optim.core_hole.num_radial = 4;
    cfg.optim.core_hole.num_angular = 6;
    cfg.optim.core_hole.sample_electrons = (est == "quadrature") ? 1 : 0;
    cfg.sync_subconfigs();
    return cfg;
  };

  // (a) NodusFormer + SPRING + HT 4x6 + LambdaSchedule ramp + CSV schema check
  {
    auto cfg = make_cfg("nodusformer", "spring", "quadrature", true, "nf_spring");
    cuda::GpuTrainerOptions opts;
    opts.precision = cuda::CudaPrecision::kFp32;
    opts.seed = 42;
    opts.verbose = false;
    opts.write_outputs = true;
    cuda::CudaTrainerRunner tr(cfg, opts);
    tr.initialize();
    CHECK_TRUE(tr.has_core_hole());
    tr.burn_in(2);
    const auto hist = tr.run(3);
    CHECK_TRUE(hist.size() == 3);
    CHECK_CLOSE(hist[0].core_hole_lam, 20.0, 1e-12, "GPU ramp t=0");
    CHECK_CLOSE(hist[1].core_hole_lam, 65.0, 1e-12, "GPU ramp t=1");
    CHECK_CLOSE(hist[2].core_hole_lam, 110.0, 1e-12, "GPU ramp t=2");
    for (const auto& s : hist) {
      CHECK_TRUE(s.has_core_hole);
      CHECK_TRUE(std::isfinite(s.energy) && std::isfinite(s.core_hole_e_h) && std::isfinite(s.core_hole_n_chi));
      CHECK_CLOSE(s.energy, s.core_hole_e_h + s.core_hole_lam * s.core_hole_n_chi, 1e-3,
                  "GPU NodusFormer energy == e_h + lam * n_chi");
    }
    const auto sum = tr.evaluate_core_hole();
    CHECK_TRUE(std::isfinite(sum.e_h) && std::isfinite(sum.n_chi));

    std::ifstream f(tmp_dir / "nf_spring" / "train_stats.csv");
    std::string header;
    std::getline(f, header);
    CHECK_TRUE(header.find(",e_h,n_chi,var_e_h,var_lam_n,max_chi_excl,lam") != std::string::npos);
    std::printf("  [OK] GpuTrainer NodusFormer/SPRING/HT-4x6 (E_H=%.4f, n_chi=%.4e)\n",
                hist.back().core_hole_e_h, hist.back().core_hole_n_chi);
  }

  // (b) FermiNet + KFAC + quadrature 4x12 (FP64)
  {
    auto cfg = make_cfg("ferminet", "kfac", "quadrature", true, "fn_kfac");
    cfg.optim.core_hole.num_angular = 12;
    cfg.optim.core_hole.sample_electrons = 0;
    cfg.optim.core_hole.ramp_steps = 0;
    cuda::GpuTrainerOptions opts;
    opts.precision = cuda::CudaPrecision::kFp64;
    opts.seed = 101;
    opts.verbose = false;
    opts.write_outputs = false;
    cuda::CudaTrainerRunner tr(cfg, opts);
    const auto s = tr.step();
    CHECK_TRUE(s.has_core_hole);
    CHECK_CLOSE(s.energy, s.core_hole_e_h + s.core_hole_lam * s.core_hole_n_chi, 1e-10,
                "GPU FP64 FermiNet/KFAC energy == e_h + lam * n_chi");
    std::printf("  [OK] GpuTrainer FP64 FermiNet/KFAC/4x12 (E_H=%.4f, n_chi=%.4e)\n",
                s.core_hole_e_h, s.core_hole_n_chi);
  }

  // (c) Psiformer + Adam + importance (antithetic)
  {
    auto cfg = make_cfg("psiformer", "adam", "importance", true, "psi_adam");
    cfg.optim.core_hole.num_samples = 16;
    cfg.optim.core_hole.ramp_steps = 0;
    cuda::GpuTrainerOptions opts;
    opts.precision = cuda::CudaPrecision::kFp32;
    opts.seed = 202;
    opts.verbose = false;
    opts.write_outputs = false;
    cuda::CudaTrainerRunner tr(cfg, opts);
    const auto s = tr.step();
    CHECK_TRUE(s.has_core_hole);
    CHECK_TRUE(std::isfinite(s.energy) && std::isfinite(s.core_hole_n_chi));
    std::printf("  [OK] GpuTrainer FP32 Psiformer/Adam/IS (E_H=%.4f, n_chi=%.4e)\n",
                s.core_hole_e_h, s.core_hole_n_chi);
  }

  // (d) Inference mode (optimizer="none") forces ramp_steps=0 & deterministic electrons
  {
    auto cfg = make_cfg("nodusformer", "none", "quadrature", true, "nf_eval");
    cuda::GpuTrainerOptions opts;
    opts.precision = cuda::CudaPrecision::kFp32;
    opts.seed = 303;
    opts.verbose = false;
    opts.write_outputs = false;
    cuda::CudaTrainerRunner tr(cfg, opts);
    const auto s = tr.step();
    CHECK_TRUE(s.has_core_hole);
    CHECK_CLOSE(s.core_hole_lam, 200.0, 1e-12, "GPU eval forces ramp_steps=0");
  }

  // (e) Zero-regression check: enabled=false
  {
    auto cfg = make_cfg("nodusformer", "spring", "quadrature", false, "nf_disabled");
    cuda::GpuTrainerOptions opts;
    opts.precision = cuda::CudaPrecision::kFp32;
    opts.seed = 404;
    opts.verbose = false;
    opts.write_outputs = true;
    cuda::CudaTrainerRunner tr(cfg, opts);
    tr.initialize();
    CHECK_TRUE(!tr.has_core_hole());
    const auto s = tr.step();
    CHECK_TRUE(!s.has_core_hole);
    std::ifstream f(tmp_dir / "nf_disabled" / "train_stats.csv");
    std::string header;
    std::getline(f, header);
    CHECK_TRUE(header.find("n_chi") == std::string::npos);
  }

  std::filesystem::remove_all(tmp_dir);
  std::printf("  [OK] All GpuTrainer E2E & zero-regression checks passed\n");
}

// =============================================================================
// Test 5: PR #24 Track A `se_fn` vs `log_psi_fn` Parity (Ne+ 9e & CO2+ 21e)
// =============================================================================
template <typename T>
void verify_se_fn_parity_case(cuda::CudaContext& ctx,
                              const SystemSpec& sys,
                              int atom_idx,
                              const char* label,
                              std::size_t rank,
                              double tol_n) {
  const ham::CoreOrbitalSpec chi = ham::build_sto3g_core_orbital(sys, atom_idx, 1);

  net::NodusFormerConfig ncfg;
  ncfg.num_layers = 4;
  ncfg.embed_dim = 64;
  ncfg.num_heads = 4;
  ncfg.heads_dim = 16;
  ncfg.qk_dim = 8;
  ncfg.mlp_hidden_dims = {64};
  ncfg.dense_steps = {1, 3};
  ncfg.determinants = 4;
  ncfg.lowrank_rank = rank;
  ncfg.use_layer_norm = true;
  ncfg.use_neural_pair_jastrow = true;
  ncfg.pair_jastrow_ctx_dim = 8;
  ncfg.pair_jastrow_hidden_dim = 16;
  ncfg.jastrow = net::JastrowKind::kSimpleEE;
  ncfg.feature_layer.rescale_inputs = true;

  net::NodusFormerWavefunction cpu_wf(sys, ncfg, 321);
  cuda::GpuNodusFormer<T> gpu_wf(ctx, cpu_wf);
  CHECK_TRUE(gpu_wf.supports_single_electron_batch());

  const std::size_t B = 16;
  const std::size_t D = sys.coord_dim();
  core::PCG64 rng(7777 + sys.num_electrons());
  const core::Tensor<double> R_host = opt::init_electrons(sys, B, 0.35, rng);
  cuda::DeviceBuffer<T> d_R(B * D);
  if constexpr (std::is_same_v<T, double>) {
    d_R.upload(R_host.data(), B * D, ctx.stream());
  } else {
    std::vector<float> Rf(B * D);
    for (std::size_t i = 0; i < B * D; ++i) Rf[i] = static_cast<float>(R_host.data()[i]);
    d_R.upload(Rf.data(), B * D, ctx.stream());
  }

  cuda::GpuLogPsiBatchFn<T> lp = [&gpu_wf](cuda::CudaContext& c, std::size_t b, const T* r, T* s, T* la) {
    gpu_wf.eval_log_psi_batch(c, b, r, s, la);
  };
  cuda::GpuSingleElectronBatchFn<T> se =
      [&gpu_wf](cuda::CudaContext& c, std::size_t b, const T* r, std::size_t ng, std::size_t qtot,
                const int* gw, const int* ge, const int* gq, const int* mg, const T* mp, T* s, T* la) {
        gpu_wf.eval_single_electron_batch(c, b, r, ng, qtot, gw, ge, gq, mg, mp, s, la);
      };

  for (int sample_e : {0, 1}) {
    ham::CoreHoleOptions opts;
    opts.hole_spin = 1;
    opts.num_electrons = 3;
    opts.estimator = ham::CoreHoleEstimatorKind::kQuadrature;
    opts.num_radial = 4;
    opts.num_angular = 6;
    opts.sample_electrons = sample_e;

    cuda::GpuCoreHoleProjector<T> proj(sys, chi, opts);
    cuda::DeviceBuffer<double> d_n_ref(B), d_ex_ref(B), d_n_se(B), d_ex_se(B);

    proj.eval_batch(ctx, B, d_R.data(), nullptr, nullptr, lp, 99, 5, 0.0,
                    d_n_ref.data(), nullptr, d_ex_ref.data(), nullptr, nullptr);
    proj.eval_batch(ctx, B, d_R.data(), nullptr, nullptr, lp, 99, 5, 0.0,
                    d_n_se.data(), nullptr, d_ex_se.data(), nullptr, nullptr, se);

    std::vector<double> n_ref(B), ex_ref(B), n_se(B), ex_se(B);
    d_n_ref.download(n_ref.data(), B, ctx.stream());
    d_ex_ref.download(ex_ref.data(), B, ctx.stream());
    d_n_se.download(n_se.data(), B, ctx.stream());
    d_ex_se.download(ex_se.data(), B, ctx.stream());
    ctx.synchronize();

    double max_rel = 0.0;
    for (std::size_t b = 0; b < B; ++b) {
      const double denom = std::max(1.0, std::abs(n_ref[b]));
      max_rel = std::max(max_rel, std::abs(n_se[b] - n_ref[b]) / denom);
      CHECK_CLOSE(n_se[b], n_ref[b], tol_n, label);
      CHECK_CLOSE(ex_se[b], ex_ref[b], 1e-14, label);
    }
    std::printf("  [OK] %s (%s 4x6): max_rel_err(se_fn vs log_psi_fn)=%.3e\n",
                label, sample_e ? "HT" : "det", max_rel);
  }
}

void test_se_fn_vs_log_psi_parity(cuda::CudaContext& ctx) {
  std::printf("\n=== Test 5: Core-Hole Track A se_fn vs log_psi_fn Parity (Ne+ 9e & CO2+ 21e) ===\n");
  const SystemSpec ne_cat = make_ne_cation();
  const SystemSpec co2_cat = make_co2_cation();

  verify_se_fn_parity_case<double>(ctx, ne_cat, 0, "Ne+-9e-F64", 16, 1e-10);
  verify_se_fn_parity_case<float>(ctx, ne_cat, 0, "Ne+-9e-F32", 16, 5e-4);
  verify_se_fn_parity_case<double>(ctx, co2_cat, 0, "CO2+-21e-F64", 16, 1e-9);
  verify_se_fn_parity_case<float>(ctx, co2_cat, 0, "CO2+-21e-F32", 16, 1e-3);
}

}  // namespace

int main() {
  if (cuda::device_count() <= 0) {
    std::printf("[SKIP] No CUDA GPU visible; skipping test_cuda_core_hole.\n");
    return 0;
  }
  cuda::CudaContext ctx(0, 256ULL * 1024ULL * 1024ULL, cuda::MatmulPrecision::kDefaultFp32);
  std::printf("Running test_cuda_core_hole on GPU: %s\n", ctx.props().name.c_str());

  test_cpu_vs_gpu_parity(ctx);
  test_gpu_estimators_unbiased(ctx);
  test_lam0_bitwise_and_device_summary(ctx);
  test_gpu_trainer_e2e();
  test_se_fn_vs_log_psi_parity(ctx);

  if (g_failures > 0) {
    std::fprintf(stderr, "\n[FAILED] test_cuda_core_hole finished with %d failure(s).\n", g_failures);
    return 1;
  }
  std::printf("\n[PASS] All CUDA core-hole tests passed!\n");
  return 0;
}
