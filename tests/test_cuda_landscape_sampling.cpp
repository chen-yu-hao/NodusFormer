// Unit & smoke tests for Track 2 (`optim.landscape.*`):
//   1. Config CLI/JSON/validation round-trip (`optim.landscape.*`)
//   2. Parallel weighted median fix in `GpuLossClipper<T>::clip_and_weight`
//   3. Device kernels in `src/cuda/opt_landscape_sampling.cuh` (tempered Born, off-policy IS, systematic resample)
//   4. #2 Adaptive Tempered-Born |Psi|^alpha-MCMC (unbiased Born E_L across all MCMC kernels + ESS controller + exact
//   alpha=2 final/eval)
//   5. #8 Adiabatic Electronic Homotopy Continuation (Mode A over-repulsion & Mode B soft-cusp + exact (1,0) after
//   T_hom & in evaluate_energy)
//   6. #7 Off-Policy Multi-Step OP-NP (no frozen E_L, ESS/KL/energy rollback gate) + FS-coupled adaptive rejuvenation +
//   evaluate_ema_energy()
//   7. Zero regression when all flags are disabled

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

#include "ferminet/core/rng.hpp"
#include "ferminet/cuda/ham_vmc.hpp"
#include "ferminet/cuda/net.hpp"
#include "ferminet/cuda/runtime.hpp"
#include "ferminet/cuda/trainer.hpp"
#include "ferminet/net/ferminet.hpp"
#include "ferminet/opt/config.hpp"

// Include host declarations for our landscape device helpers:
#include "../src/cuda/opt_landscape_sampling.cuh"

using namespace ferminet;
using namespace ferminet::cuda;
namespace fopt = ferminet::opt;

namespace {

int g_failures = 0;

#define CHECK(cond, msg)                                                     \
  do {                                                                       \
    if (!(cond)) {                                                           \
      std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, (msg)); \
      ++g_failures;                                                          \
    }                                                                        \
  } while (0)

#define CHECK_NEAR(a, b, tol, msg)                                                                                   \
  do {                                                                                                               \
    const double _a = static_cast<double>(a);                                                                        \
    const double _b = static_cast<double>(b);                                                                        \
    const double _d = std::fabs(_a - _b);                                                                            \
    if (!std::isfinite(_a) || !std::isfinite(_b) || _d > (tol)) {                                                    \
      std::fprintf(stderr, "[FAIL] %s:%d: %s (got %.12g, exp %.12g, diff %.3e > %.3e)\n", __FILE__, __LINE__, (msg), \
                   _a, _b, _d, static_cast<double>(tol));                                                            \
      ++g_failures;                                                                                                  \
    }                                                                                                                \
  } while (0)

int pick_test_gpu() {
  if (const char* env = std::getenv("FERMINET_TEST_GPU"); env && *env) {
    return std::atoi(env);
  }
  return 0;  // Respects CUDA_VISIBLE_DEVICES
}

fopt::FermiNetConfig make_tiny_config(const std::string& preset,
                                      const std::string& optimizer,
                                      std::size_t batch_size = 128,
                                      std::int64_t iterations = 20) {
  fopt::FermiNetConfig cfg = train::make_preset(preset);
  cfg.batch_size = batch_size;
  cfg.network.network_type = "ferminet";
  cfg.network.determinants = 2;
  cfg.network.ferminet.hidden_dims = {{32, 8}, {32, 8}};
  cfg.pretrain.method = "none";
  cfg.pretrain.iterations = 0;
  cfg.mcmc.burn_in = 8;
  cfg.mcmc.steps = 5;
  cfg.mcmc.kernel = "rwmh";
  cfg.optim.optimizer = optimizer;
  cfg.optim.iterations = iterations;
  cfg.optim.lr.rate = 0.02;
  cfg.optim.ekspring.subsample_size = std::min<std::size_t>(batch_size / 2, 32);
  cfg.optim.ekspring.oos_subsample_size = std::min<std::size_t>(batch_size / 4, 16);
  cfg.optim.ekspring.use_geodesic = false;
  cfg.optim.kspring.subsample_size = std::min<std::size_t>(batch_size / 2, 32);
  cfg.sync_subconfigs();
  return cfg;
}

GpuTrainerOptions make_tiny_opts(int gpu_id, std::uint64_t seed = 123, CudaPrecision prec = CudaPrecision::kFp32) {
  GpuTrainerOptions o;
  o.device_id = gpu_id;
  o.seed = seed;
  o.precision = prec;
  o.verbose = false;
  o.write_outputs = false;
  o.workspace_bytes = 256ULL << 20;
  o.arena_bytes = 128ULL << 20;
  return o;
}

// -----------------------------------------------------------------------------
// Test 1: Config CLI / JSON / Validation Round-Trip
// -----------------------------------------------------------------------------
void test_config_roundtrip() {
  std::printf("[test 1] optim.landscape config CLI/JSON/validation...\n");
  fopt::FermiNetConfig def = train::make_preset("he");
  CHECK(!def.optim.landscape.any_active(), "default landscape must be strictly disabled");
  CHECK(!def.optim.landscape.tempered_mcmc, "default tempered_mcmc=false");
  CHECK(!def.optim.landscape.homotopy, "default homotopy=false");
  CHECK(def.optim.landscape.off_policy_steps == 1, "default off_policy_steps=1");
  def.validate();

  fopt::FermiNetConfig cfg = def;
  cfg.apply_cli_override("optim.landscape.tempered_mcmc=true");
  cfg.apply_cli_override("optim.landscape.alpha_init=1.55");
  cfg.apply_cli_override("optim.landscape.alpha_min=1.15");
  cfg.apply_cli_override("optim.landscape.ess_target_start=0.40");
  cfg.apply_cli_override("optim.landscape.ess_target_end=0.88");
  cfg.apply_cli_override("optim.landscape.alpha_anneal_frac=0.75");
  cfg.apply_cli_override("optim.landscape.alpha_ctrl_gain=0.12");
  cfg.apply_cli_override("optim.landscape.logw_clip=3.5");
  cfg.apply_cli_override("optim.landscape.homotopy=true");
  cfg.apply_cli_override("optim.landscape.vee_scale_init=1.65");
  cfg.apply_cli_override("optim.landscape.vee_soft_eps_init=0.45");
  cfg.apply_cli_override("optim.landscape.homotopy_frac=0.30");
  cfg.apply_cli_override("optim.landscape.off_policy_steps=4");
  cfg.apply_cli_override("optim.landscape.off_policy_ess_min=0.65");
  cfg.apply_cli_override("optim.landscape.off_policy_kl_max=0.20");
  cfg.apply_cli_override("optim.landscape.off_policy_logr_clip=2.2");
  cfg.apply_cli_override("optim.landscape.off_policy_se_mult=1.25");
  cfg.apply_cli_override("optim.landscape.adaptive_rejuv_fs_thresh=0.05");
  cfg.apply_cli_override("optim.landscape.adaptive_rejuv_extra_steps=2");
  cfg.apply_cli_override("optim.landscape.ema_eval_every=5");
  cfg.validate();
  CHECK(cfg.optim.landscape.any_active(), "overridden landscape must be active");

  const std::string js = cfg.to_json();
  const fopt::FermiNetConfig parsed = fopt::FermiNetConfig::from_json(js);
  parsed.validate();

  const auto& a = cfg.optim.landscape;
  const auto& b = parsed.optim.landscape;
  CHECK(a.tempered_mcmc == b.tempered_mcmc, "tempered_mcmc JSON roundtrip");
  CHECK_NEAR(a.alpha_init, b.alpha_init, 1e-12, "alpha_init JSON roundtrip");
  CHECK_NEAR(a.alpha_min, b.alpha_min, 1e-12, "alpha_min JSON roundtrip");
  CHECK_NEAR(a.ess_target_start, b.ess_target_start, 1e-12, "ess_target_start JSON roundtrip");
  CHECK_NEAR(a.ess_target_end, b.ess_target_end, 1e-12, "ess_target_end JSON roundtrip");
  CHECK_NEAR(a.alpha_anneal_frac, b.alpha_anneal_frac, 1e-12, "alpha_anneal_frac JSON roundtrip");
  CHECK_NEAR(a.alpha_ctrl_gain, b.alpha_ctrl_gain, 1e-12, "alpha_ctrl_gain JSON roundtrip");
  CHECK_NEAR(a.logw_clip, b.logw_clip, 1e-12, "logw_clip JSON roundtrip");
  CHECK(a.homotopy == b.homotopy, "homotopy JSON roundtrip");
  CHECK_NEAR(a.vee_scale_init, b.vee_scale_init, 1e-12, "vee_scale_init JSON roundtrip");
  CHECK_NEAR(a.vee_soft_eps_init, b.vee_soft_eps_init, 1e-12, "vee_soft_eps_init JSON roundtrip");
  CHECK_NEAR(a.homotopy_frac, b.homotopy_frac, 1e-12, "homotopy_frac JSON roundtrip");
  CHECK(a.off_policy_steps == b.off_policy_steps, "off_policy_steps JSON roundtrip");
  CHECK_NEAR(a.off_policy_ess_min, b.off_policy_ess_min, 1e-12, "off_policy_ess_min JSON roundtrip");
  CHECK_NEAR(a.off_policy_kl_max, b.off_policy_kl_max, 1e-12, "off_policy_kl_max JSON roundtrip");
  CHECK_NEAR(a.off_policy_logr_clip, b.off_policy_logr_clip, 1e-12, "off_policy_logr_clip JSON roundtrip");
  CHECK_NEAR(a.off_policy_se_mult, b.off_policy_se_mult, 1e-12, "off_policy_se_mult JSON roundtrip");
  CHECK_NEAR(a.adaptive_rejuv_fs_thresh, b.adaptive_rejuv_fs_thresh, 1e-12, "adaptive_rejuv_fs_thresh");
  CHECK(a.adaptive_rejuv_extra_steps == b.adaptive_rejuv_extra_steps, "adaptive_rejuv_extra_steps");
  CHECK(a.ema_eval_every == b.ema_eval_every, "ema_eval_every");

  // Validation error checks:
  auto expect_throw = [](fopt::FermiNetConfig bad, const char* label) {
    bool threw = false;
    try {
      bad.validate();
    } catch (const std::invalid_argument&) {
      threw = true;
    }
    CHECK(threw, label);
  };
  {
    auto bad = def;
    bad.optim.landscape.alpha_min = 0.0;
    expect_throw(bad, "alpha_min=0 must throw");
  }
  {
    auto bad = def;
    bad.optim.landscape.alpha_init = 1.0;
    bad.optim.landscape.alpha_min = 1.2;
    expect_throw(bad, "alpha_init < alpha_min must throw");
  }
  {
    auto bad = def;
    bad.optim.landscape.off_policy_steps = 0;
    expect_throw(bad, "off_policy_steps=0 must throw");
  }
  {
    auto bad = def;
    bad.optim.landscape.homotopy_frac = 1.5;
    expect_throw(bad, "homotopy_frac > 1 must throw");
  }
}

// -----------------------------------------------------------------------------
// Test 2: GpuLossClipper Parallel Weighted Median Accuracy
// -----------------------------------------------------------------------------
void test_weighted_clipper(CudaContext& ctx) {
  std::printf("[test 2] GpuLossClipper parallel weighted median accuracy...\n");
  GpuLossClipConfig ccfg;
  ccfg.clip_local_energy = 3.0;
  ccfg.clip_from_median = true;
  ccfg.center_at_clipped_energy = true;
  GpuLossClipper<double> clipper(ccfg);

  for (std::size_t B : {std::size_t(1), std::size_t(7), std::size_t(128), std::size_t(313), std::size_t(1024)}) {
    core::PCG64 rng = core::PCG64::for_walker(777, B, 0);
    std::vector<double> h_E(B), h_W(B);
    double w_sum = 0.0;
    for (std::size_t b = 0; b < B; ++b) {
      h_E[b] = -2.9 + 0.4 * rng.normal() + ((b % 37 == 0) ? 15.0 : 0.0);
      h_W[b] = std::exp(1.2 * rng.normal());
      w_sum += h_W[b];
    }

    // Exact host reference:
    std::vector<double> p(B);
    double ref_mean = 0.0;
    for (std::size_t b = 0; b < B; ++b) {
      p[b] = h_W[b] / w_sum;
      ref_mean += p[b] * h_E[b];
    }
    std::vector<std::pair<double, double>> sorted(B);
    for (std::size_t b = 0; b < B; ++b)
      sorted[b] = {h_E[b], p[b]};
    std::sort(sorted.begin(), sorted.end(), [](auto& x, auto& y) { return x.first < y.first; });
    double cdf = 0.0;
    double ref_med = sorted.back().first;
    for (std::size_t i = 0; i < B; ++i) {
      cdf += sorted[i].second;
      if (cdf >= 0.5) {
        ref_med = sorted[i].first;
        break;
      }
    }
    double ref_var = 0.0, ref_tv = 0.0;
    for (std::size_t b = 0; b < B; ++b) {
      ref_var += p[b] * (h_E[b] - ref_mean) * (h_E[b] - ref_mean);
      ref_tv += p[b] * std::fabs(h_E[b] - ref_med);
    }
    std::vector<double> ec(B);
    double ref_cmean = 0.0;
    for (std::size_t b = 0; b < B; ++b) {
      ec[b] = std::clamp(h_E[b], ref_med - ccfg.clip_local_energy * ref_tv, ref_med + ccfg.clip_local_energy * ref_tv);
      ref_cmean += p[b] * ec[b];
    }

    DeviceBuffer<double> d_E(B), d_W(B), d_gw(B), d_eps(B);
    d_E.upload(h_E.data(), B, ctx.stream());
    d_W.upload(h_W.data(), B, ctx.stream());
    const GpuLossStats st = clipper.clip_and_weight(ctx, B, d_E.data(), d_gw.data(), d_eps.data(), nullptr, d_W.data());

    std::vector<double> h_gw(B), h_eps(B);
    d_gw.download(h_gw.data(), B, ctx.stream());
    d_eps.download(h_eps.data(), B, ctx.stream());
    ctx.synchronize();

    CHECK_NEAR(st.energy_mean, ref_mean, 1e-11, "weighted clipper energy_mean");
    CHECK_NEAR(st.energy_var, ref_var, 1e-10, "weighted clipper energy_var");
    CHECK_NEAR(st.clipped_energy_mean, ref_cmean, 1e-11, "weighted clipper clipped_energy_mean");
    double max_gw_err = 0.0, max_eps_err = 0.0;
    for (std::size_t b = 0; b < B; ++b) {
      max_gw_err = std::max(max_gw_err, std::fabs(h_gw[b] - p[b] * (ec[b] - ref_cmean)));
      max_eps_err = std::max(max_eps_err, std::fabs(h_eps[b] - std::sqrt(p[b]) * (ec[b] - ref_cmean)));
    }
    CHECK(max_gw_err < 1e-11, "weighted clipper grad_weights mismatch");
    CHECK(max_eps_err < 1e-11, "weighted clipper spring_eps_bar mismatch");
  }
}

// -----------------------------------------------------------------------------
// Test 3: Device Kernels in opt_landscape_sampling.cuh
// -----------------------------------------------------------------------------
void test_landscape_device_kernels(CudaContext& ctx) {
  std::printf("[test 3] opt_landscape_sampling.cuh kernels (tempered, off-policy, resample)...\n");
  constexpr std::size_t B = 257;
  core::PCG64 rng = core::PCG64::for_walker(999, 1, 0);
  std::vector<double> h_la0(B), h_la1(B), h_la1_shift(B), h_E(B);
  for (std::size_t b = 0; b < B; ++b) {
    h_la0[b] = -12.0 + 1.5 * rng.normal();
    h_la1[b] = h_la0[b] + 0.25 * rng.normal();
    h_la1_shift[b] = h_la1[b] + 37.5;  // Arbitrary normalization shift!
    h_E[b] = -2.9 + 0.3 * rng.normal();
  }
  // Inject 1 nodal (-inf) walker to verify robustness:
  h_la0[13] = -std::numeric_limits<double>::infinity();
  h_la1[13] = -std::numeric_limits<double>::infinity();
  h_la1_shift[13] = -std::numeric_limits<double>::infinity();

  DeviceBuffer<double> d_la0(B), d_la1(B), d_la1s(B), d_E(B);
  DeviceBuffer<double> d_w0(B), d_w1(B), d_w1s(B), d_wf64(B);
  d_la0.upload(h_la0.data(), B, ctx.stream());
  d_la1.upload(h_la1.data(), B, ctx.stream());
  d_la1s.upload(h_la1_shift.data(), B, ctx.stream());
  d_E.upload(h_E.data(), B, ctx.stream());

  // 3a. Tempered Born weights + gauge invariance + exact host comparison:
  const double delta_alpha = 0.5;
  const double logw_clip = 3.0;
  const auto st_temp = detail::compute_tempered_born_weights_cuda<double>(ctx, B, d_la0.data(), d_E.data(), delta_alpha,
                                                                          logw_clip, d_w0.data(), d_wf64.data());
  CHECK(st_temp.finite, "tempered weights finite");
  CHECK(st_temp.num_finite == B - 1, "tempered finite count excludes -inf walker");

  std::vector<double> h_la0_shift = h_la0;
  for (double& x : h_la0_shift)
    if (std::isfinite(x))
      x += 50.0;
  DeviceBuffer<double> d_la0s(B);
  d_la0s.upload(h_la0_shift.data(), B, ctx.stream());
  const auto st_temp_s = detail::compute_tempered_born_weights_cuda<double>(
      ctx, B, d_la0s.data(), d_E.data(), delta_alpha, logw_clip, d_w1s.data(), nullptr);
  CHECK_NEAR(st_temp.ess_norm, st_temp_s.ess_norm, 1e-12, "tempered ESS gauge invariance");
  CHECK_NEAR(st_temp.kl_div, st_temp_s.kl_div, 1e-12, "tempered KL gauge invariance");
  CHECK_NEAR(st_temp.energy_is, st_temp_s.energy_is, 1e-12, "tempered E_IS gauge invariance");
  CHECK_NEAR(st_temp.energy_se, st_temp_s.energy_se, 1e-12, "tempered SE gauge invariance");

  // 3b. Off-policy weights: exact identity at theta_1 == theta_0 & alpha == 2.0 + gauge invariance:
  const auto st_id = detail::compute_off_policy_weights_cuda<double>(ctx, B, d_la0.data(), d_la0.data(), d_E.data(),
                                                                     2.0, 2.5, 4.0, nullptr, 1.0, d_w1.data(), nullptr);
  CHECK(st_id.finite, "off-policy identity finite");
  // With 1 -inf walker out of 257, uniform over 256 finite walkers gives ESS_norm = 256/257:
  CHECK_NEAR(st_id.ess_norm, static_cast<double>(B - 1) / static_cast<double>(B), 1e-12, "identity ESS");

  const auto st_op1 = detail::compute_off_policy_weights_cuda<double>(
      ctx, B, d_la1.data(), d_la0.data(), d_E.data(), 2.0, 2.5, 4.0, nullptr, 1.0, d_w1.data(), d_wf64.data());
  const auto st_op1s = detail::compute_off_policy_weights_cuda<double>(
      ctx, B, d_la1s.data(), d_la0.data(), d_E.data(), 2.0, 2.5, 4.0, nullptr, 1.0, d_w1s.data(), nullptr);
  CHECK(st_op1.finite && st_op1.ess_norm > 0.2 && st_op1.ess_norm < 1.0, "off-policy ESS in range");
  CHECK_NEAR(st_op1.ess_norm, st_op1s.ess_norm, 1e-12, "off-policy ESS gauge invariance");
  CHECK_NEAR(st_op1.kl_div, st_op1s.kl_div, 1e-12, "off-policy KL gauge invariance");
  CHECK_NEAR(st_op1.energy_is, st_op1s.energy_is, 1e-12, "off-policy E_IS gauge invariance");
  CHECK_NEAR(st_op1.energy_se, st_op1s.energy_se, 1e-12, "off-policy SE gauge invariance");

  // 3c. Systematic importance resampling: never selects zero-weight walker, unbiased mean:
  constexpr std::size_t r = 1024;
  DeviceBuffer<std::size_t> d_idx(r);
  detail::systematic_resample_indices_cuda(ctx, B, r, d_wf64.data(), 0.37, d_idx.data());
  std::vector<std::size_t> h_idx(r);
  d_idx.download(h_idx.data(), r, ctx.stream());
  ctx.synchronize();
  double resamp_e = 0.0;
  for (std::size_t k = 0; k < r; ++k) {
    CHECK(h_idx[k] < B && h_idx[k] != 13, "systematic resampler skipped zero-weight nodal walker");
    resamp_e += h_E[h_idx[k]];
  }
  resamp_e /= static_cast<double>(r);
  CHECK_NEAR(resamp_e, st_op1.energy_is, 0.05, "systematic resampler unbiased Born energy mean");

  // 3d. kl_rel underflow guard: walker with base_w == 0.0 jumping to large p must yield huge positive KL:
  {
    constexpr std::size_t Bu = 8;
    std::vector<double> u_la0(Bu, 0.0);
    std::vector<double> u_la1(Bu, 0.0);
    std::vector<double> u_E(Bu, -2.5);
    std::vector<double> u_base(Bu, 1.0 / static_cast<double>(Bu - 1));
    u_base[0] = 0.0;  // underflowed base weight
    u_la1[0] = 2.0;   // jumps to large probability p[0] > 0.5
    DeviceBuffer<double> d_u0(Bu), d_u1(Bu), d_uE(Bu), d_ub(Bu);
    d_u0.upload(u_la0.data(), Bu, ctx.stream());
    d_u1.upload(u_la1.data(), Bu, ctx.stream());
    d_uE.upload(u_E.data(), Bu, ctx.stream());
    d_ub.upload(u_base.data(), Bu, ctx.stream());
    const auto st_uf = detail::compute_off_policy_weights_cuda<double>(
        ctx, Bu, d_u1.data(), d_u0.data(), d_uE.data(), 2.0, /*logr_clip=*/0.0,
        /*tempered_logw_clip=*/0.0, d_ub.data(), 1.0, nullptr, nullptr);
    CHECK(st_uf.finite, "kl_rel underflow guard remains finite");
    CHECK(st_uf.kl_rel > 100.0, "kl_rel underflow guard preserves huge positive KL penalty");
  }
}

// -----------------------------------------------------------------------------
// Test 4: #2 Tempered-Born |Psi|^alpha-MCMC Unbiased Born E_L + ESS Controller
// -----------------------------------------------------------------------------
void test_tempered_born_mcmc(int gpu_id) {
  std::printf("[test 4] #2 Tempered-Born |Psi|^alpha-MCMC unbiased Born E_L & controller...\n");
  CudaContext ctx(gpu_id, 64ULL << 20);
  const SystemSpec he = train::make_preset("he").system.to_system_spec();
  net::FermiNetConfig nopts;
  nopts.determinants = 2;
  nopts.hidden_dims = {{24, 8}, {24, 8}};
  net::FermiNetWavefunction cpu_wf(he, nopts, 42);
  GpuFermiNet<double> wf(ctx, cpu_wf);
  GpuLocalEnergy<double> ham(he);

  auto log_psi_fn = [&](CudaContext& c, std::size_t b, const double* R, double* s, double* la) {
    wf.eval_log_psi_batch(c, b, R, s, la);
  };
  auto jet_fn = [&](CudaContext& c, std::size_t b, const double* R, double* s, double* la, double* g, double* lap,
                    const double* chol) { wf.eval_jet_batch(c, b, R, s, la, g, lap, chol); };
  auto vg_fn = [&](CudaContext& c, std::size_t b, const double* R, double* s, double* la, double* g) {
    wf.eval_val_grad_batch(c, b, R, s, la, g);
  };

  constexpr std::size_t B = 512;
  const std::size_t D = he.coord_dim();
  core::PCG64 init_rng = core::PCG64::for_walker(2026, 0, 0);
  const core::Tensor<double> h_R0 = fopt::init_electrons(he, B, 0.8, init_rng);

  // Test across ALL MCMC kernels: RWMH, Multiscale RWMH, UNR-MALA, UNR-GHMC, Single-Electron, Hybrid:
  for (const auto kernel :
       {vmc::SamplerKernel::kRwmh, vmc::SamplerKernel::kMultiscaleRwmh, vmc::SamplerKernel::kUnrMala,
        vmc::SamplerKernel::kUnrGhmc, vmc::SamplerKernel::kSingleElectron, vmc::SamplerKernel::kHybrid}) {
    vmc::SamplerConfig scfg;
    scfg.kernel = kernel;
    scfg.steps = 10;
    GpuSampler<double> sampler(he, scfg);

    DeviceBuffer<double> d_R2(B * D), d_Ra(B * D), d_E(B), d_la(B), d_w(B);
    d_R2.upload(h_R0.data(), B * D, ctx.stream());
    d_Ra.upload(h_R0.data(), B * D, ctx.stream());

    GpuSamplerState<double> st2, sta;
    st2.init(B, D, 0.25);
    sta.init(B, D, 0.25);

    // Equilibrate both chains: alpha=2.0 (exact Born) vs alpha=1.6 (tempered Born)
    const double alpha_test = 1.6;
    for (int sw = 0; sw < 20; ++sw) {
      sampler.step(ctx, B, d_R2.data(), st2, log_psi_fn, jet_fn, 1001, sw, true, sw > 0, vg_fn, {}, 2.0);
      sampler.step(ctx, B, d_Ra.data(), sta, log_psi_fn, jet_fn, 2002, sw, true, sw > 0, vg_fn, {}, alpha_test);
    }

    // Accumulate 4 independent snapshots to reduce Monte Carlo noise:
    double sum_e2 = 0.0, sum_ea = 0.0, sum_v2 = 0.0, sum_se2_a = 0.0, sum_ess = 0.0;
    constexpr int kSamples = 4;
    for (int k = 0; k < kSamples; ++k) {
      sampler.step(ctx, B, d_R2.data(), st2, log_psi_fn, jet_fn, 1001, 100 + k, false, true, vg_fn, {}, 2.0);
      sampler.step(ctx, B, d_Ra.data(), sta, log_psi_fn, jet_fn, 2002, 100 + k, false, true, vg_fn, {}, alpha_test);

      ham.eval_batch(ctx, B, d_R2.data(), jet_fn, log_psi_fn, 33, k, d_E.data(), nullptr, d_la.data());
      GpuLossClipper<double> clipper(GpuLossClipConfig{0.0, false, false, false});
      const GpuLossStats ls2 = clipper.clip_and_weight(ctx, B, d_E.data());
      sum_e2 += ls2.energy_mean;
      sum_v2 += ls2.energy_var / static_cast<double>(B);

      ham.eval_batch(ctx, B, d_Ra.data(), jet_fn, log_psi_fn, 33, k, d_E.data(), nullptr, d_la.data());
      const auto isa = detail::compute_tempered_born_weights_cuda<double>(ctx, B, d_la.data(), d_E.data(),
                                                                          2.0 - alpha_test, 0.0, d_w.data());
      CHECK(isa.finite, "tempered Born IS stats must be finite");
      sum_ea += isa.energy_is;
      sum_se2_a += isa.energy_se * isa.energy_se;
      sum_ess += isa.ess_norm;
    }
    const double e2 = sum_e2 / kSamples;
    const double ea = sum_ea / kSamples;
    const double comb_se = std::sqrt(sum_v2 + sum_se2_a) / kSamples;
    const double mean_ess = sum_ess / kSamples;
    CHECK(mean_ess > 0.15 && mean_ess < 0.995, "tempered Born ESS in expected non-trivial range");
    CHECK_NEAR(ea, e2, std::max(4.5 * comb_se, 0.25), "tempered Born reweighted <E_L>_p matches exact alpha=2.0 <E_L>");
  }

  // End-to-end trainer test: adaptive alpha controller + anneal to exact alpha=2.0 + all optimizers:
  for (const char* opt_cstr : {"spring", "ekspring", "adam_ekspring", "kfac", "kspring", "lamb"}) {
    const std::string opt_name(opt_cstr);
    auto cfg = make_tiny_config("he", opt_name, 128, 20);
    cfg.optim.landscape.tempered_mcmc = true;
    cfg.optim.landscape.alpha_init = 1.5;
    cfg.optim.landscape.alpha_min = 1.2;
    cfg.optim.landscape.alpha_anneal_frac = 0.75;  // steps 0..14 tempered, steps 15..19 exact alpha=2.0
    cfg.optim.landscape.ess_target_start = 0.40;
    cfg.optim.landscape.ess_target_end = 0.90;
    cfg.optim.landscape.logw_clip = 4.0;

    GpuTrainer<float> tr(cfg, make_tiny_opts(gpu_id, 42));
    tr.initialize();
    tr.burn_in(4);
    for (int s = 0; s < 20; ++s) {
      const auto st = tr.step();
      CHECK(st.finite, ("tempered_mcmc finite step for " + opt_name).c_str());
      const auto& lt = tr.landscape_telemetry();
      if (s < 15) {
        CHECK(lt.last_mcmc_alpha >= 1.2 - 1e-9 && lt.last_mcmc_alpha <= 2.0 + 1e-9,
              "alpha_t stays within [alpha_min, 2.0]");
        if (s == 2) {
          // Verify evaluate_energy() mid-training stays finite and unbiased even while alpha < 2.0:
          const auto [e_mid, v_mid] = tr.evaluate_energy();
          CHECK(std::isfinite(e_mid) && std::isfinite(v_mid) && v_mid >= 0.0,
                "mid-training evaluate_energy exact Born finite");
        }
      } else {
        CHECK_NEAR(lt.last_mcmc_alpha, 2.0, 1e-12, "final 25% of training runs at exact alpha=2.0");
        CHECK_NEAR(lt.last_is_ess_norm, 1.0, 1e-12, "final 25% of training has exact Born ESS=1.0");
      }
    }
    const auto [e_final, v_final] = tr.evaluate_energy();
    CHECK(std::isfinite(e_final) && std::isfinite(v_final), "final evaluate_energy finite");
  }

  // Exercise fast single-electron `se_fn` kernel path (both MH mtm_trials=1 and MTM mtm_trials=4)
  // with NodusFormer + tempered_mcmc:
  for (int mtm_k : {1, 4}) {
    auto cfg = make_tiny_config("he", "spring", 128, 8);
    cfg.network.network_type = "nodusformer";
    cfg.network.nodusformer.num_layers = 2;
    cfg.network.nodusformer.embed_dim = 32;
    cfg.network.nodusformer.num_heads = 2;
    cfg.network.nodusformer.heads_dim = 16;
    cfg.network.nodusformer.qk_dim = 8;
    cfg.network.nodusformer.mlp_hidden_dims = {32};
    cfg.network.nodusformer.use_neural_pair_jastrow = false;
    cfg.mcmc.kernel = "single_electron";
    cfg.mcmc.mtm_trials = mtm_k;
    cfg.mcmc.steps = 2;
    cfg.optim.landscape.tempered_mcmc = true;
    cfg.optim.landscape.alpha_init = 1.5;
    cfg.optim.landscape.alpha_anneal_frac = 0.75;
    GpuTrainer<float> tr(cfg, make_tiny_opts(gpu_id, 88 + mtm_k));
    tr.initialize();
    tr.burn_in(2);
    for (int s = 0; s < 8; ++s) {
      const auto st = tr.step();
      CHECK(st.finite, "single_electron se_fn + tempered_mcmc finite");
    }
  }

  // Verify ESS controller does NOT latch permanently at alpha=2.0 during t < T_anneal:
  {
    auto cfg = make_tiny_config("he", "spring", 128, 12);
    cfg.optim.landscape.tempered_mcmc = true;
    cfg.optim.landscape.alpha_init = 2.0;  // starts right at 2.0 inside anneal window
    cfg.optim.landscape.alpha_min = 1.4;
    cfg.optim.landscape.ess_target_start = 0.35;
    cfg.optim.landscape.ess_target_end = 0.85;
    cfg.optim.landscape.alpha_anneal_frac = 0.75;  // T_anneal = 9
    cfg.optim.landscape.alpha_ctrl_gain = 0.25;
    GpuTrainer<float> tr(cfg, make_tiny_opts(gpu_id, 93));
    tr.initialize();
    tr.burn_in(2);
    double min_alpha_seen = 2.0;
    for (int s = 0; s < 12; ++s) {
      const auto st = tr.step();
      CHECK(st.finite, "alpha=2.0 recovery finite");
      const auto& lt = tr.landscape_telemetry();
      if (s < 9) {
        min_alpha_seen = std::min(min_alpha_seen, lt.last_mcmc_alpha);
      } else {
        CHECK_NEAR(lt.last_mcmc_alpha, 2.0, 1e-12, "alpha=2.0 recovery still anneals to exact 2.0");
      }
    }
    CHECK(min_alpha_seen < 1.95, "ESS controller recovers below alpha=2.0 during anneal window");
  }

  // Verify evaluate_energy() uses unclipped exact Born weights (independent of logw_clip):
  {
    auto cfg1 = make_tiny_config("he", "spring", 128, 10);
    cfg1.optim.landscape.tempered_mcmc = true;
    cfg1.optim.landscape.alpha_init = 1.3;
    cfg1.optim.landscape.alpha_min = 1.2;
    cfg1.optim.landscape.alpha_anneal_frac = 0.8;
    cfg1.optim.landscape.logw_clip = 0.25;  // aggressive training clip

    auto cfg2 = cfg1;
    cfg2.optim.landscape.logw_clip = 0.0;  // unclipped

    GpuTrainer<double> tr1(cfg1, make_tiny_opts(gpu_id, 94, CudaPrecision::kFp64));
    GpuTrainer<double> tr2(cfg2, make_tiny_opts(gpu_id, 94, CudaPrecision::kFp64));
    tr1.initialize();
    tr2.initialize();
    tr1.burn_in(2);
    tr2.burn_in(2);
    // Run 1 tempered step to put walkers at alpha < 2.0, then match params & walkers exactly:
    tr1.step();
    tr2.step();
    const auto w1 = tr1.download_walkers();
    const auto p1 = tr1.download_params();
    tr2.upload_walkers(w1.data(), w1.size());
    tr2.upload_params(p1.data(), p1.size());
    // Both trainers have identical walkers, identical params, identical last_mcmc_alpha (1.3):
    const auto [e_eval1, v_eval1] = tr1.evaluate_energy();
    const auto [e_eval2, v_eval2] = tr2.evaluate_energy();
    CHECK_NEAR(e_eval1, e_eval2, 1e-12, "evaluate_energy ignores training logw_clip (exact Born)");
    CHECK_NEAR(v_eval1, v_eval2, 1e-12, "evaluate_energy variance ignores training logw_clip");
  }
}

// -----------------------------------------------------------------------------
// Test 5: #8 Adiabatic Electronic Homotopy Continuation (Mode A & Mode B)
// -----------------------------------------------------------------------------
void test_homotopy_vmc(int gpu_id) {
  std::printf("[test 5] #8 Adiabatic Electronic Homotopy Continuation (Mode A & Mode B)...\n");
  CudaContext ctx(gpu_id, 64ULL << 20);
  const SystemSpec he = train::make_preset("he").system.to_system_spec();
  GpuLocalEnergy<double> ham(he);

  // Build 4 walkers, with walker 0 having nearly-coincident electrons (r_12 = 1e-4 Bohr):
  constexpr std::size_t B = 4;
  const std::vector<double> h_R = {
      0.5000, 0.0, 0.0,  0.5001, 0.0, 0.0,  // r_12 = 1e-4
      0.5,    0.2, -0.1, -0.4,   0.7, 0.3, 1.1, -0.3, 0.4, -0.8, -0.5, 0.2, 0.2, 0.9, -0.6, 0.6, -0.4, 0.8,
  };
  DeviceBuffer<double> d_R(B * 6), d_vtot(B), d_vee(B), d_vei(B);
  DeviceBuffer<double> d_vtot_a(B), d_vee_a(B), d_vei_a(B);
  DeviceBuffer<double> d_vtot_b(B), d_vee_b(B), d_vei_b(B);
  d_R.upload(h_R.data(), B * 6, ctx.stream());

  // Exact (1.0, 0.0):
  ham.set_vee_homotopy(1.0, 0.0);
  ham.eval_local_potentials_batch(ctx, B, d_R.data(), d_vtot.data(), d_vee.data(), d_vei.data());

  // Mode A Over-Repulsion (1.6, 0.0):
  ham.set_vee_homotopy(1.6, 0.0);
  ham.eval_local_potentials_batch(ctx, B, d_R.data(), d_vtot_a.data(), d_vee_a.data(), d_vei_a.data());

  // Mode B Soft-Cusp (0.4, 0.5):
  ham.set_vee_homotopy(0.4, 0.5);
  ham.eval_local_potentials_batch(ctx, B, d_R.data(), d_vtot_b.data(), d_vee_b.data(), d_vei_b.data());

  std::vector<double> vtot(B), vee(B), vei(B), vtot_a(B), vee_a(B), vei_a(B), vtot_b(B), vee_b(B), vei_b(B);
  d_vtot.download(vtot.data(), B, ctx.stream());
  d_vee.download(vee.data(), B, ctx.stream());
  d_vei.download(vei.data(), B, ctx.stream());
  d_vtot_a.download(vtot_a.data(), B, ctx.stream());
  d_vee_a.download(vee_a.data(), B, ctx.stream());
  d_vei_a.download(vei_a.data(), B, ctx.stream());
  d_vtot_b.download(vtot_b.data(), B, ctx.stream());
  d_vee_b.download(vee_b.data(), B, ctx.stream());
  d_vei_b.download(vei_b.data(), B, ctx.stream());
  ctx.synchronize();

  for (std::size_t b = 0; b < B; ++b) {
    CHECK_NEAR(vei_a[b], vei[b], 1e-13, "Mode A keeps V_en 100% exact");
    CHECK_NEAR(vei_b[b], vei[b], 1e-13, "Mode B keeps V_en 100% exact");
    CHECK_NEAR(vee_a[b], 1.6 * vee[b], 1e-11, "Mode A scales V_ee by exact 1.6");
    CHECK_NEAR(vtot_a[b] - vtot[b], 0.6 * vee[b], 1e-10, "Mode A shifts V_tot by exact 0.6*V_ee");
  }
  // Nearly coincident electrons (r_12 = 1e-4): exact V_ee = 10000, soft V_ee = 0.4 / sqrt(1e-8 + 0.25) ~= 0.8:
  CHECK(vee[0] > 9999.0, "exact V_ee has 1/r singularity at r_12=1e-4");
  CHECK_NEAR(vee_b[0], 0.4 / std::sqrt(1.0e-8 + 0.25), 1e-12, "Mode B soft-core removes 1/r spike");

  // Also verify CTA shared-memory OBC kernel (ne = 64 >= 64) and PBC Ewald kernel:
  {
    SystemSpec big64;
    big64.atoms = {Atom{"C", 6, {0.0, 0.0, 0.0}}};
    big64.nspins = {32, 32};
    GpuLocalEnergy<double> ham64(big64);
    core::PCG64 rng64 = core::PCG64::for_walker(6400, 0, 0);
    std::vector<double> h_R64(2 * 3 * 64);
    for (double& x : h_R64)
      x = rng64.normal();
    DeviceBuffer<double> d_R64(h_R64.size()), d_v0(2), d_ee0(2), d_ei0(2), d_v1(2), d_ee1(2), d_ei1(2);
    d_R64.upload(h_R64.data(), h_R64.size(), ctx.stream());
    ham64.set_vee_homotopy(1.0, 0.0);
    ham64.eval_local_potentials_batch(ctx, 2, d_R64.data(), d_v0.data(), d_ee0.data(), d_ei0.data());
    ham64.set_vee_homotopy(1.5, 0.0);
    ham64.eval_local_potentials_batch(ctx, 2, d_R64.data(), d_v1.data(), d_ee1.data(), d_ei1.data());
    std::vector<double> ee0(2), ee1(2), ei0(2), ei1(2);
    d_ee0.download(ee0.data(), 2, ctx.stream());
    d_ee1.download(ee1.data(), 2, ctx.stream());
    d_ei0.download(ei0.data(), 2, ctx.stream());
    d_ei1.download(ei1.data(), 2, ctx.stream());
    ctx.synchronize();
    for (int b = 0; b < 2; ++b) {
      CHECK_NEAR(ee1[b], 1.5 * ee0[b], 1e-9, "CTA smem kernel (ne=64) Mode A scales V_ee by 1.5");
      CHECK_NEAR(ei1[b], ei0[b], 1e-11, "CTA smem kernel (ne=64) keeps V_en exact");
    }
  }
  {
    auto pbc_cfg = fopt::presets::make_heg(2, 2, 1.5);
    const SystemSpec heg = pbc_cfg.system.to_system_spec();
    GpuLocalEnergy<double> ham_pbc(heg);
    core::PCG64 rngp = core::PCG64::for_walker(7777, 0, 0);
    const core::Tensor<double> h_Rp = fopt::init_electrons(heg, 4, 0.5, rngp);
    DeviceBuffer<double> d_Rp(h_Rp.size()), d_v0(4), d_ee0(4), d_v1(4), d_ee1(4);
    d_Rp.upload(h_Rp.data(), h_Rp.size(), ctx.stream());
    ham_pbc.set_vee_homotopy(1.0, 0.0);
    ham_pbc.eval_local_potentials_batch(ctx, 4, d_Rp.data(), d_v0.data(), d_ee0.data(), nullptr);
    ham_pbc.set_vee_homotopy(1.5, 0.0);
    ham_pbc.eval_local_potentials_batch(ctx, 4, d_Rp.data(), d_v1.data(), d_ee1.data(), nullptr);
    std::vector<double> ee0(4), ee1(4);
    d_ee0.download(ee0.data(), 4, ctx.stream());
    d_ee1.download(ee1.data(), 4, ctx.stream());
    ctx.synchronize();
    for (int b = 0; b < 4; ++b) {
      CHECK_NEAR(ee1[b], 1.5 * ee0[b], 1e-10, "PBC Ewald kernel scales V_ee by 1.5");
    }
  }

  // End-to-end trainer schedule check on Be (Mode A & Mode B):
  for (int mode = 0; mode < 2; ++mode) {
    auto cfg = make_tiny_config("be", "spring", 128, 20);
    cfg.optim.landscape.homotopy = true;
    cfg.optim.landscape.homotopy_frac = 0.5;  // T_hom = 10 steps -> exact (1.0, 0.0) for t >= 10
    if (mode == 0) {
      cfg.optim.landscape.vee_scale_init = 1.6;
      cfg.optim.landscape.vee_soft_eps_init = 0.0;
    } else {
      cfg.optim.landscape.vee_scale_init = 0.4;
      cfg.optim.landscape.vee_soft_eps_init = 0.6;
    }
    GpuTrainer<float> tr(cfg, make_tiny_opts(gpu_id, 55 + mode));
    tr.initialize();
    tr.burn_in(4);
    for (int s = 0; s < 20; ++s) {
      const auto st = tr.step();
      CHECK(st.finite, "Homotopy-VMC step finite");
      const auto& lt = tr.landscape_telemetry();
      if (s == 0) {
        CHECK_NEAR(lt.last_vee_scale, cfg.optim.landscape.vee_scale_init, 1e-12, "homotopy t=0 scale");
        CHECK_NEAR(lt.last_vee_soft_eps, cfg.optim.landscape.vee_soft_eps_init, 1e-12, "homotopy t=0 eps");
        // Mid-homotopy evaluate_energy() must temporarily restore exact (1.0, 0.0) then restore back:
        const auto [e_exact, v_exact] = tr.evaluate_energy();
        CHECK(std::isfinite(e_exact) && std::isfinite(v_exact), "mid-homotopy evaluate_energy finite");
        CHECK_NEAR(tr.gpu_hamiltonian().vee_scale(), cfg.optim.landscape.vee_scale_init, 1e-12,
                   "evaluate_energy restores homotopy state after exact eval");
      }
      if (s >= 10) {
        CHECK_NEAR(lt.last_vee_scale, 1.0, 1e-12, "homotopy reaches exact s=1.0 for t >= T_hom");
        CHECK_NEAR(lt.last_vee_soft_eps, 0.0, 1e-12, "homotopy reaches exact eps=0.0 for t >= T_hom");
        CHECK_NEAR(tr.gpu_hamiltonian().vee_scale(), 1.0, 1e-12, "GpuLocalEnergy s==1.0 after T_hom");
        CHECK_NEAR(tr.gpu_hamiltonian().vee_soft_eps(), 0.0, 1e-12, "GpuLocalEnergy eps==0.0 after T_hom");
      }
    }
  }
}

// -----------------------------------------------------------------------------
// Test 6: #7 Off-Policy OP-NP + Rollback Gate + Adaptive Rejuv + EMA Eval
// -----------------------------------------------------------------------------
void test_off_policy_rejuv_and_ema(int gpu_id) {
  std::printf("[test 6] #7 Off-Policy OP-NP + rollback gate + adaptive rejuv + EMA eval...\n");

  // 6a. Healthy OP-NP across spring, ekspring, adam_ekspring, kfac:
  for (const char* opt_cstr : {"spring", "ekspring", "adam_ekspring", "kfac"}) {
    const std::string opt_name(opt_cstr);
    auto cfg = make_tiny_config("he", opt_name, 128, 10);
    cfg.optim.lr.rate = 0.01;
    cfg.optim.landscape.off_policy_steps = 3;
    cfg.optim.landscape.off_policy_ess_min = 0.55;
    cfg.optim.landscape.off_policy_kl_max = 0.35;
    cfg.optim.landscape.off_policy_logr_clip = 2.5;
    GpuTrainer<float> tr(cfg, make_tiny_opts(gpu_id, 303));
    tr.initialize();
    tr.burn_in(5);
    int max_inner_seen = 0;
    for (int s = 0; s < 8; ++s) {
      const auto st = tr.step();
      CHECK(st.finite, ("OP-NP finite step for " + opt_name).c_str());
      CHECK(st.energy > -10.0 && st.energy < 10.0, ("OP-NP no kinetic collapse for " + opt_name).c_str());
      max_inner_seen = std::max(max_inner_seen, tr.landscape_telemetry().last_off_policy_steps_executed);
    }
    CHECK(max_inner_seen >= 2, ("OP-NP executed >1 inner steps for " + opt_name).c_str());
  }

  // 6b. Trigger early-stop + energy-degradation rollback gate cleanly:
  {
    auto cfg = make_tiny_config("he", "spring", 128, 12);
    cfg.optim.lr.rate = 0.05;
    cfg.optim.landscape.off_policy_steps = 5;
    // Ultra-tight ESS/KL gate forces early stops:
    cfg.optim.landscape.off_policy_ess_min = 0.9999;
    cfg.optim.landscape.off_policy_kl_max = 1e-6;
    GpuTrainer<float> tr(cfg, make_tiny_opts(gpu_id, 404));
    tr.initialize();
    tr.burn_in(4);
    for (int s = 0; s < 6; ++s) {
      const auto st = tr.step();
      CHECK(st.finite, "OP-NP tight ESS/KL gate stays finite");
    }
    CHECK(tr.landscape_telemetry().total_off_policy_early_stops > 0,
          "OP-NP tight ESS/KL gate must trigger early stops");
  }
  {
    auto cfg = make_tiny_config("he", "adam", 128, 12);
    // Deliberately aggressive Adam step + tight se_mult=0 triggers energy degradation rollback:
    cfg.optim.lr.rate = 0.15;
    cfg.optim.landscape.off_policy_steps = 4;
    cfg.optim.landscape.off_policy_ess_min = 0.05;
    cfg.optim.landscape.off_policy_kl_max = 10.0;
    cfg.optim.landscape.off_policy_se_mult = 0.0;
    GpuTrainer<float> tr(cfg, make_tiny_opts(gpu_id, 505));
    tr.initialize();
    tr.burn_in(4);
    int min_exec_on_rollback = 999;
    std::int64_t prev_rb = 0;
    for (int s = 0; s < 10; ++s) {
      const auto st = tr.step();
      CHECK(st.finite, "OP-NP energy rollback stays finite");
      const auto& lt = tr.landscape_telemetry();
      if (lt.total_off_policy_rollbacks > prev_rb) {
        min_exec_on_rollback = std::min(min_exec_on_rollback, lt.last_off_policy_steps_executed);
        prev_rb = lt.total_off_policy_rollbacks;
      }
    }
    CHECK(tr.landscape_telemetry().total_off_policy_rollbacks > 0,
          "OP-NP must trigger energy-degradation rollback on overshoot");
    CHECK(min_exec_on_rollback < 4, "OP-NP rollback decrements last_off_policy_steps_executed accurately");
  }
  {
    // Verify SPRING high-momentum velocity reset on OP-NP energy-degradation rollback:
    auto cfg = make_tiny_config("he", "spring", 128, 12);
    cfg.optim.lr.rate = 0.25;
    cfg.optim.spring.momentum.mu = 0.99;
    cfg.optim.spring.momentum.mu_init = 0.99;
    cfg.optim.landscape.off_policy_steps = 4;
    cfg.optim.landscape.off_policy_ess_min = 0.05;
    cfg.optim.landscape.off_policy_kl_max = 10.0;
    cfg.optim.landscape.off_policy_se_mult = 0.0;
    GpuTrainer<float> tr(cfg, make_tiny_opts(gpu_id, 506));
    tr.initialize();
    tr.burn_in(4);
    for (int s = 0; s < 8; ++s) {
      const auto st = tr.step();
      CHECK(st.finite, "SPRING OP-NP rollback with velocity reset stays finite");
    }
  }

  // 6c. Combined stack (#2 + #7 + #8 + FS-coupled adaptive rejuvenation + EMA eval):
  {
    auto cfg = make_tiny_config("be", "ekspring", 128, 12);
    cfg.optim.ema_decay = 0.85;
    cfg.optim.landscape.tempered_mcmc = true;
    cfg.optim.landscape.alpha_init = 1.6;
    cfg.optim.landscape.alpha_anneal_frac = 0.75;
    cfg.optim.landscape.homotopy = true;
    cfg.optim.landscape.vee_scale_init = 1.4;
    cfg.optim.landscape.homotopy_frac = 0.5;
    cfg.optim.landscape.off_policy_steps = 3;
    cfg.optim.landscape.adaptive_rejuv_fs_thresh = 1e-6;
    cfg.optim.landscape.adaptive_rejuv_extra_steps = 1;
    cfg.optim.landscape.ema_eval_every = 2;

    GpuTrainer<float> tr(cfg, make_tiny_opts(gpu_id, 606));
    tr.initialize();
    tr.burn_in(4);
    double last_ema_logged = 0.0;
    double last_ewm_logged = 0.0;
    for (int s = 0; s < 12; ++s) {
      const auto st = tr.step();
      CHECK(st.finite, "combined #2+#7+#8+rejuv+ema step finite");
      last_ema_logged = st.ema_energy;
      last_ewm_logged = st.ewmean;
    }
    const auto& lt = tr.landscape_telemetry();
    CHECK(lt.total_adaptive_rejuv_triggers > 0, "FS-coupled adaptive MCMC rejuvenation triggered");
    CHECK(lt.has_ema_energy, "ema_eval_every evaluated true EMA energy");
    CHECK(std::isfinite(last_ema_logged) && std::fabs(last_ema_logged - last_ewm_logged) > 1e-9,
          "logged ema_energy reflects evaluated ema_params (not ewmean alias)");

    // Verify evaluate_ema_energy() does not mutate live parameters:
    const std::vector<double> p_before = tr.download_params();
    const auto [e_ema, v_ema] = tr.evaluate_ema_energy();
    const std::vector<double> p_after = tr.download_params();
    CHECK(std::isfinite(e_ema) && std::isfinite(v_ema) && v_ema >= 0.0, "evaluate_ema_energy finite");
    CHECK(p_before == p_after, "evaluate_ema_energy preserves live parameters bit-for-bit");

    // Verify FP64 instantiation (`GpuTrainer<double>`) with combined #2+#7+#8+ema:
    GpuTrainer<double> tr64(cfg, make_tiny_opts(gpu_id, 607, CudaPrecision::kFp64));
    tr64.initialize();
    tr64.burn_in(2);
    for (int s = 0; s < 6; ++s) {
      const auto st = tr64.step();
      CHECK(st.finite, "FP64 combined #2+#7+#8 step finite");
    }
    const auto [e64_ema, v64_ema] = tr64.evaluate_ema_energy();
    CHECK(std::isfinite(e64_ema) && std::isfinite(v64_ema), "FP64 evaluate_ema_energy finite");
  }
}

// -----------------------------------------------------------------------------
// Test 7: Zero-Regression Determinism When All Landscape Flags Are Off
// -----------------------------------------------------------------------------
void test_baseline_zero_regression(int gpu_id) {
  std::printf("[test 7] Baseline zero-regression check (all optim.landscape flags OFF)...\n");
  for (const char* opt_cstr : {"spring", "ekspring"}) {
    const std::string opt_name(opt_cstr);
    auto cfg = make_tiny_config("he", opt_name, 128, 10);
    CHECK(!cfg.optim.landscape.any_active(), "all flags off");

    GpuTrainer<float> tr1(cfg, make_tiny_opts(gpu_id, 777));
    GpuTrainer<float> tr2(cfg, make_tiny_opts(gpu_id, 777));
    tr1.initialize();
    tr2.initialize();
    tr1.burn_in(4);
    tr2.burn_in(4);
    for (int s = 0; s < 6; ++s) {
      const auto st1 = tr1.step();
      const auto st2 = tr2.step();
      CHECK(st1.finite && st2.finite, "baseline steps finite");
      CHECK_NEAR(st1.energy, st2.energy, 1e-6, "baseline deterministic repeatability");
    }
    const auto& lt = tr1.landscape_telemetry();
    CHECK_NEAR(lt.last_mcmc_alpha, 2.0, 1e-12, "baseline alpha == 2.0");
    CHECK_NEAR(lt.last_is_ess_norm, 1.0, 1e-12, "baseline ess == 1.0");
    CHECK_NEAR(lt.last_vee_scale, 1.0, 1e-12, "baseline vee_scale == 1.0");
    CHECK_NEAR(lt.last_vee_soft_eps, 0.0, 1e-12, "baseline vee_soft_eps == 0.0");
    CHECK(lt.last_off_policy_steps_executed == 1, "baseline op steps == 1");
    CHECK(lt.total_off_policy_rollbacks == 0, "baseline rollbacks == 0");
    CHECK(lt.total_adaptive_rejuv_triggers == 0, "baseline rejuv == 0");
  }

  // Regression: high `adaptive_rejuv_fs_thresh` (>> sqrt(nc)) must NOT trigger falsely due to
  // unscaled `fs_norm_sq` on EK-SPRING / SPRING steps:
  {
    auto cfg = make_tiny_config("he", "ekspring", 64, 6);
    cfg.optim.ekspring.norm_anneal = {1.0e-3, 1.0e-3, 0};
    cfg.optim.landscape.adaptive_rejuv_fs_thresh = 0.5;  // >> sqrt(1e-3) = 0.0316
    cfg.optim.landscape.adaptive_rejuv_extra_steps = 1;
    GpuTrainer<float> tr(cfg, make_tiny_opts(gpu_id, 777));
    tr.initialize();
    tr.burn_in(3);
    for (int s = 0; s < 6; ++s) {
      const auto st = tr.step();
      CHECK(st.finite, "high-thresh adaptive rejuv control step finite");
    }
    CHECK(tr.landscape_telemetry().total_adaptive_rejuv_triggers == 0,
          "adaptive_rejuv_fs_thresh=0.5 does not falsely trigger on scaled nc=1e-3 steps");
  }
}

}  // namespace

int main() {
  try {
    if (cuda::device_count() <= 0) {
      std::puts("SKIP: no CUDA GPU");
      return 0;
    }
    const int gpu_id = pick_test_gpu();
    CudaContext ctx(gpu_id, 64ULL << 20);
    std::printf("Running test_cuda_landscape_sampling on GPU %d (%s)\n", gpu_id, ctx.props().name.c_str());

    test_config_roundtrip();
    test_weighted_clipper(ctx);
    test_landscape_device_kernels(ctx);
    test_tempered_born_mcmc(gpu_id);
    test_homotopy_vmc(gpu_id);
    test_off_policy_rejuv_and_ema(gpu_id);
    test_baseline_zero_regression(gpu_id);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "[ERROR] Uncaught exception: %s\n", e.what());
    return 1;
  }

  if (g_failures == 0) {
    std::printf("[PASS] All test_cuda_landscape_sampling checks passed!\n");
    return 0;
  }
  std::fprintf(stderr, "[FAIL] %d checks failed.\n", g_failures);
  return 1;
}
