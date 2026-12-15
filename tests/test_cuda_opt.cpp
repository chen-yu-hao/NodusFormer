#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <map>
#include <sstream>
#include <string>
#include <vector>

#include "ferminet/core/linalg.hpp"
#include "ferminet/core/rng.hpp"
#include "ferminet/core/tensor.hpp"
#include "ferminet/cuda/kernels.hpp"
#include "ferminet/cuda/opt.hpp"
#include "ferminet/opt/optimizers.hpp"

#ifndef FERMINET_GOLDEN_DIR
#define FERMINET_GOLDEN_DIR "../tests/golden/data"
#endif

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

double max_rel_or_abs_diff(const double* a, const double* b, std::size_t n) {
  double scale = 1.0;
  for (std::size_t i = 0; i < n; ++i) scale = std::max(scale, std::abs(b[i]));
  return max_abs_diff(a, b, n) / scale;
}

template <typename T>
std::vector<T> to_vec_T(const std::vector<double>& src) {
  std::vector<T> out(src.size());
  for (std::size_t i = 0; i < src.size(); ++i) out[i] = static_cast<T>(src[i]);
  return out;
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

struct GoldenSuite {
  std::map<std::string, core::Tensor<double>> tensors;

  static GoldenSuite load(const std::string& base_path_no_ext) {
    GoldenSuite gs;
    const std::string idx_path = base_path_no_ext + ".idx";
    const std::string bin_path = base_path_no_ext + ".bin";

    std::ifstream bfile(bin_path, std::ios::binary | std::ios::ate);
    REQUIRE_TRUE(bfile.good(), ("Cannot open golden bin: " + bin_path).c_str());
    const std::size_t total_bytes = static_cast<std::size_t>(bfile.tellg());
    bfile.seekg(0, std::ios::beg);
    std::vector<double> raw(total_bytes / sizeof(double), 0.0);
    bfile.read(reinterpret_cast<char*>(raw.data()), static_cast<std::streamsize>(total_bytes));

    std::ifstream ifile(idx_path);
    REQUIRE_TRUE(ifile.good(), ("Cannot open golden idx: " + idx_path).c_str());
    std::string line;
    while (std::getline(ifile, line)) {
      if (line.empty()) continue;
      std::istringstream iss(line);
      std::string name;
      std::size_t off = 0, count = 0, ndim = 0;
      iss >> name >> off >> count >> ndim;
      std::vector<std::size_t> shape(ndim);
      for (std::size_t d = 0; d < ndim; ++d) iss >> shape[d];
      if (shape.empty()) shape.push_back(count);
      core::Tensor<double> t(shape, false);
      REQUIRE_TRUE(t.size() == count && off + count <= raw.size(),
                   ("Invalid shape/offset in golden idx for " + name).c_str());
      std::memcpy(t.data(), raw.data() + off, count * sizeof(double));
      gs.tensors[name] = std::move(t);
    }
    return gs;
  }
};

// =============================================================================
// Test 1: JAX Float64 Golden `spring_step_update` Parity (GPU FP64 & FP32)
// =============================================================================

#ifndef FERMINET_GOLDEN_DIR
#define FERMINET_GOLDEN_DIR "../tests/golden/data"
#endif

void test_jax_golden_spring_gpu(CudaContext& ctx) {
  const std::string golden_base = std::string(FERMINET_GOLDEN_DIR) + "/spring_step_update";
  const GoldenSuite gs = GoldenSuite::load(golden_base);

  const auto& p0_flat = gs.tensors.at("param_init_flat");
  const auto& el0 = gs.tensors.at("step0_inputs/local_energy");
  const auto& O_raw0 = gs.tensors.at("step0_inputs/O_raw");
  const auto& O_bar0 = gs.tensors.at("step0_inputs/O_bar");

  const std::size_t B = el0.size();
  const std::size_t P = p0_flat.size();
  REQUIRE_TRUE(B == 8 && P == 2282, "Expected B=8, P=2282");

  // 1. Vanilla SPRING vs JAX `vanilla_f64`
  SpringConfig vcfg;
  vcfg.lr = {0.05, 0.0, 10000.0};
  vcfg.damping = {1.0e-3, DampingMode::Fixed, 1.0e-5, 1.0e-1, 0.0, 10000.0, 1.0e-3, 0.95};
  vcfg.momentum = {0.90, 0.90, 0};
  vcfg.precond.beta = 0.0;
  vcfg.gram.mode = GramMode::Dense;
  vcfg.gram.mean_score_weight = 0.0;
  vcfg.trust_region_metric = TrustRegionMetric::None;
  vcfg.clip_local_energy = 5.0;
  vcfg.clip_from_median = false;
  vcfg.center_at_clipped_energy = true;

  const auto& van_p1_ref = gs.tensors.at("vanilla_f64/step1_params_flat");
  const auto& van_phi_ref = gs.tensors.at("vanilla_f64/step1_phi");

  double van_err_f64 = 0.0, van_err_f32 = 0.0;
  {
    GpuSpringOptimizer<double> gopt(vcfg);
    DeviceBuffer<double> d_p, d_el, d_O;
    d_p.upload(p0_flat.data(), P, ctx.stream());
    d_el.upload(el0.data(), B, ctx.stream());
    d_O.upload(O_raw0.data(), B * P, ctx.stream());
    gopt.init(ctx, P, d_p.data());
    gopt.step_inplace(ctx, d_p.data(), d_O.matrix_view(B, P), d_el.data());
    const auto p_out = download_as_f64(ctx, d_p);
    const auto st = gopt.download_state(ctx);
    van_err_f64 = std::max(max_abs_diff(p_out.data(), van_p1_ref.data(), P),
                           max_abs_diff(st.phi.data(), van_phi_ref.data(), P) * 0.05);
  }
  {
    // Note: on unpretrained LiH golden (`cond(G_c + lam I) ~ 9e8`), our FP64-stabilized Gram solve
    // keeps even FP32 `O_raw` completely stable!
    GpuSpringOptimizer<float> gopt(vcfg);
    const std::vector<double> p0_v(p0_flat.data(), p0_flat.data() + P);
    const std::vector<double> el0_v(el0.data(), el0.data() + B);
    const std::vector<double> O0_v(O_raw0.data(), O_raw0.data() + B * P);
    const auto p0_f = to_vec_T<float>(p0_v);
    const auto el0_f = to_vec_T<float>(el0_v);
    const auto O0_f = to_vec_T<float>(O0_v);
    DeviceBuffer<float> d_p, d_el, d_O;
    d_p.upload(p0_f.data(), P, ctx.stream());
    d_el.upload(el0_f.data(), B, ctx.stream());
    d_O.upload(O0_f.data(), B * P, ctx.stream());
    gopt.init(ctx, P, d_p.data());
    gopt.step_inplace(ctx, d_p.data(), d_O.matrix_view(B, P), d_el.data());
    const auto p_out = download_as_f64(ctx, d_p);
    van_err_f32 = max_rel_or_abs_diff(p_out.data(), van_p1_ref.data(), P);
  }

  // 2. P-SPRING vs JAX `pspring_f64`
  double f_sum = 0.0;
  for (std::size_t i = 0; i < O_bar0.size(); ++i) f_sum += O_bar0[i] * O_bar0[i];
  const double f_mean0 = f_sum / static_cast<double>(P);

  SpringConfig pcfg;
  pcfg.lr = {0.05, 0.0, 10000.0};
  pcfg.damping = {1.0e-3, DampingMode::Fixed, 1.0e-5, 1.0e-1, 0.0, 10000.0, 1.0e-3, 0.95};
  pcfg.momentum = {0.99, 0.80, 200};
  pcfg.precond = {0.5, 0.95, 1.0e-4 / f_mean0, false, true};
  pcfg.gram.mode = GramMode::Dense;
  pcfg.gram.mean_score_weight = 1.0;
  pcfg.norm_constraint = 1.0e-3;
  pcfg.trust_region_metric = TrustRegionMetric::FubiniStudy;
  pcfg.clip_local_energy = 5.0;
  pcfg.clip_from_median = false;
  pcfg.center_at_clipped_energy = true;

  const auto& psp_p1_ref = gs.tensors.at("pspring_f64/step1_params_flat");

  double psp_err_f64 = 0.0, psp_err_f32 = 0.0;
  {
    GpuSpringOptimizer<double> gopt(pcfg);
    DeviceBuffer<double> d_p, d_el, d_O;
    d_p.upload(p0_flat.data(), P, ctx.stream());
    d_el.upload(el0.data(), B, ctx.stream());
    d_O.upload(O_raw0.data(), B * P, ctx.stream());
    gopt.init(ctx, P, d_p.data());
    gopt.step(ctx, d_p.data(), d_O.matrix_view(B, P), d_el.data());
    const auto p_out = download_as_f64(ctx, d_p);
    psp_err_f64 = max_abs_diff(p_out.data(), psp_p1_ref.data(), P);
  }
  {
    GpuSpringOptimizer<float> gopt(pcfg);
    const auto p0_f = to_vec_T<float>(std::vector<double>(p0_flat.data(), p0_flat.data() + P));
    const auto el0_f = to_vec_T<float>(std::vector<double>(el0.data(), el0.data() + B));
    const auto O0_f = to_vec_T<float>(std::vector<double>(O_raw0.data(), O_raw0.data() + B * P));
    DeviceBuffer<float> d_p, d_el, d_O;
    d_p.upload(p0_f.data(), P, ctx.stream());
    d_el.upload(el0_f.data(), B, ctx.stream());
    d_O.upload(O0_f.data(), B * P, ctx.stream());
    gopt.init(ctx, P, d_p.data());
    gopt.step(ctx, d_p.data(), d_O.matrix_view(B, P), d_el.data());
    const auto p_out = download_as_f64(ctx, d_p);
    psp_err_f32 = max_abs_diff(p_out.data(), psp_p1_ref.data(), P);
  }

  std::printf("  [JAX Golden GPU Parity] Vanilla FP64=%.3e | P-SPRING FP64=%.3e, FP32=%.3e (van_f32_rel=%.3e)\n",
              van_err_f64, psp_err_f64, psp_err_f32, van_err_f32);
  REQUIRE_TRUE(van_err_f64 < 1.0e-11, "GPU FP64 Vanilla SPRING golden error >= 1e-11");
  REQUIRE_TRUE(psp_err_f64 < 1.0e-11, "GPU FP64 P-SPRING golden error >= 1e-11");
  REQUIRE_TRUE(psp_err_f32 < 1.0e-5, "GPU FP32 P-SPRING golden error >= 1e-5");
}

// =============================================================================
// Test 2: Multi-Step GPU P-SPRING Parity vs CPU (All 4 WD Modes, Sharded, Eigh, Ill-Conditioned)
// =============================================================================

void test_spring_multistep_and_wd_modes(CudaContext& ctx) {
  const std::size_t B = 64;
  const std::size_t P = 4096;
  core::PCG64 rng(2026);

  std::vector<ParamBlockMeta> blocks(3);
  blocks[0].name = "stream/layer0";
  blocks[0].kfac_type = ParamBlockType::DenseKronecker;
  blocks[0].offset = 0;
  blocks[0].in_dim = 32;
  blocks[0].out_dim = 64;
  blocks[0].has_bias = true;
  blocks[0].bias_offset = 2048;
  blocks[0].size = 2048 + 64;
  blocks[0].weight_decay = true;
  blocks[0].shape = {32, 64};

  blocks[1].name = "envelope/sigma";
  blocks[1].kfac_type = ParamBlockType::Diagonal;
  blocks[1].offset = 2112;
  blocks[1].size = 128;
  blocks[1].weight_decay = true;  // Must be excluded by name!

  blocks[2].name = "orbital/linear";
  blocks[2].kfac_type = ParamBlockType::DenseKronecker;
  blocks[2].offset = 2240;
  blocks[2].in_dim = 58;
  blocks[2].out_dim = 32;
  blocks[2].has_bias = false;
  blocks[2].size = 1856;
  blocks[2].weight_decay = true;
  blocks[2].shape = {58, 32};

  std::vector<double> init_p(P);
  rng.fill_normal(init_p.data(), P, 0.0, 0.2);

  // Verify `<g_sph(W), W>_F == 0` on GPU directly:
  {
    DeviceBuffer<double> d_p, d_gsph;
    d_p.upload(init_p.data(), P, ctx.stream());
    d_gsph.resize(P, true, ctx.stream());
    build_spherical_isotropy_target_gpu<double>(ctx, d_p.data(), blocks, P, d_gsph.data());
    const auto gsph_gpu = download_as_f64(ctx, d_gsph);
    std::vector<double> gsph_cpu(P, 0.0);
    build_spherical_isotropy_target(init_p.data(), blocks, P, gsph_cpu.data());
    const double sph_err = max_abs_diff(gsph_gpu.data(), gsph_cpu.data(), P);
    const double dot0 = core::linalg::dot(2048, gsph_gpu.data(), init_p.data());
    REQUIRE_TRUE(sph_err < 1.0e-12 && std::abs(dot0) < 1.0e-12,
                 "GPU NullspaceSpherical target mismatch or non-orthogonal to W");
  }

  const WeightDecayMode wd_modes[4] = {
      WeightDecayMode::Decoupled,
      WeightDecayMode::Nullspace,
      WeightDecayMode::NullspaceAnchor,
      WeightDecayMode::NullspaceSpherical,
  };

  double max_f64_err = 0.0;
  double max_f32_err = 0.0;
  double max_sharded_err = 0.0;

  for (int m_idx = 0; m_idx < 4; ++m_idx) {
    SpringConfig cfg;
    cfg.lr = {0.03, 1.0, 1000.0};
    cfg.damping = {1.0e-3, DampingMode::Spectral, 1.0e-5, 1.0e-1, 0.0, 1000.0, 1.0e-3, 0.95};
    cfg.momentum = {0.95, 0.85, 10};
    cfg.precond = {0.25, 0.95, 1.0e-8, (m_idx == 1), true};
    cfg.gram.mean_score_weight = 1.0;
    cfg.gram.solver = (m_idx == 2) ? SolverType::Eigh : SolverType::Cholesky;
    cfg.norm_constraint = 2.0e-3;
    cfg.trust_region_metric = TrustRegionMetric::FubiniStudy;
    cfg.clip_local_energy = 5.0;
    cfg.clip_from_median = (m_idx == 3);
    cfg.weight_decay = 0.02;
    cfg.weight_decay_mode = wd_modes[m_idx];

    std::vector<double> p_cpu = init_p;
    SpringOptimizer cpu_opt(cfg, blocks);
    cpu_opt.init(P, p_cpu.data());

    DeviceBuffer<double> d_p64;
    d_p64.upload(init_p.data(), P, ctx.stream());
    GpuSpringOptimizer<double> gpu64(cfg, blocks);
    gpu64.init(ctx, P, d_p64.data());

    DeviceBuffer<double> d_p_sh;
    d_p_sh.upload(init_p.data(), P, ctx.stream());
    GpuSpringOptimizer<double> gpu_sh(cfg, blocks);
    gpu_sh.init(ctx, P, d_p_sh.data());

    const auto init_p_f32 = to_vec_T<float>(init_p);
    DeviceBuffer<float> d_p32;
    d_p32.upload(init_p_f32.data(), P, ctx.stream());
    GpuSpringOptimizer<float> gpu32(cfg, blocks);
    gpu32.init(ctx, P, d_p32.data());

    for (int s = 0; s < 4; ++s) {
      core::Tensor<double> O_step({B, P}, false);
      rng.fill_normal(O_step.data(), B * P, 0.0, 0.15);
      // Inject rank-correlated mode to stress FP64 Gram solve even when `T = float`:
      for (std::size_t b = 1; b < 8; ++b) {
        for (std::size_t j = 0; j < P; ++j) {
          O_step(b, j) = O_step(0, j) + 1.0e-4 * O_step(b, j);
        }
      }
      std::vector<double> el_step(B), w_step(B);
      for (std::size_t b = 0; b < B; ++b) {
        el_step[b] = -14.5 + 0.3 * rng.normal();
        w_step[b] = 0.5 + rng.uniform(0.0, 1.0);
      }

      MatrixScoreProvider prov(O_step.matrix_view());
      cpu_opt.step(p_cpu.data(), prov, el_step.data(), nullptr, w_step.data());

      DeviceBuffer<double> d_O64, d_el64, d_w64;
      d_O64.upload(O_step.data(), B * P, ctx.stream());
      d_el64.upload(el_step.data(), B, ctx.stream());
      d_w64.upload(w_step.data(), B, ctx.stream());
      gpu64.step(ctx, d_p64.data(), d_O64.matrix_view(B, P), d_el64.data(), d_w64.data());

      gpu_sh.step_column_sharded(
          ctx, d_p_sh.data(), B, P,
          [&](CudaContext& c, std::size_t c0, std::size_t nc, DeviceMatrixView<double> dst) {
            FERMINET_CUDA_CHECK(cudaMemcpy2DAsync(
                dst.data(), dst.ld() * sizeof(double), d_O64.data() + c0, P * sizeof(double),
                nc * sizeof(double), B, cudaMemcpyDeviceToDevice, c.stream()));
          },
          d_el64.data(), d_w64.data(), 700);

      const auto O_f32 = to_vec_T<float>(std::vector<double>(O_step.data(), O_step.data() + B * P));
      const auto el_f32 = to_vec_T<float>(el_step);
      const auto w_f32 = to_vec_T<float>(w_step);
      DeviceBuffer<float> d_O32, d_el32, d_w32;
      d_O32.upload(O_f32.data(), B * P, ctx.stream());
      d_el32.upload(el_f32.data(), B, ctx.stream());
      d_w32.upload(w_f32.data(), B, ctx.stream());
      gpu32.step_inplace(ctx, d_p32.data(), d_O32.matrix_view(B, P), d_el32.data(), d_w32.data());
    }

    const auto out64 = download_as_f64(ctx, d_p64);
    const auto out_sh = download_as_f64(ctx, d_p_sh);
    const auto out32 = download_as_f64(ctx, d_p32);
    max_f64_err = std::max(max_f64_err, max_abs_diff(out64.data(), p_cpu.data(), P));
    max_sharded_err = std::max(max_sharded_err, max_abs_diff(out_sh.data(), p_cpu.data(), P));
    max_f32_err = std::max(max_f32_err, max_abs_diff(out32.data(), p_cpu.data(), P));

    // Also test state download/upload roundtrip & NaN rollback on mode 0:
    if (m_idx == 0) {
      const SpringState saved = gpu64.download_state(ctx);
      GpuSpringOptimizer<double> restored(cfg, blocks);
      restored.upload_state(ctx, saved);
      REQUIRE_TRUE(restored.step_count() == gpu64.step_count(), "Spring state step mismatch");

      std::vector<double> nan_el(B, std::numeric_limits<double>::quiet_NaN());
      core::Tensor<double> O_ok({B, P}, true);
      DeviceBuffer<double> d_O_ok, d_nan_el;
      d_O_ok.upload(O_ok.data(), B * P, ctx.stream());
      d_nan_el.upload(nan_el.data(), B, ctx.stream());
      const auto st_nan =
          restored.step_inplace(ctx, d_p64.data(), d_O_ok.matrix_view(B, P), d_nan_el.data());
      REQUIRE_TRUE(st_nan.nan_rolled_back, "Expected NaN rollback on NaN local energies");
    }
  }

  std::printf("  [Multi-Step P-SPRING]   max_err vs CPU across 4 WD modes: FP64=%.3e | Sharded=%.3e | FP32=%.3e\n",
              max_f64_err, max_sharded_err, max_f32_err);
  REQUIRE_TRUE(max_f64_err < 1.0e-11, "GPU FP64 P-SPRING error >= 1e-11");
  REQUIRE_TRUE(max_sharded_err < 1.0e-11, "GPU Sharded P-SPRING error >= 1e-11");
  REQUIRE_TRUE(max_f32_err < 1.0e-5, "GPU FP32 P-SPRING error >= 1e-5");
}

// =============================================================================
// Test 3: Multi-Step GPU KFAC Parity vs CPU Across All 5 Block Types
// =============================================================================

void test_kfac_all_5_blocks_gpu(CudaContext& ctx) {
  std::vector<ParamBlockMeta> blocks(5);
  // 0: RepeatedDenseKronecker (M=2, in=6, out=8, bias=true) -> w[0..48), b[48..56)
  blocks[0] = {"rep_dense", 0, 56, 6, 8, 2, true, 48, true, ParamBlockType::RepeatedDenseKronecker, {6, 8}};
  // 1: ScaleShiftDiagonal (M=2, size=16) -> [56..72)
  blocks[1] = {"scale_shift", 56, 16, 16, 1, 2, false, 0, false, ParamBlockType::ScaleShiftDiagonal, {16}};
  // 2: DenseKronecker (M=1, in=12, out=8, bias=false) -> [72..168)
  blocks[2] = {"dense_nobias", 72, 96, 12, 8, 1, false, 0, true, ParamBlockType::DenseKronecker, {12, 8}};
  // 3: QmcBlockedDense (N_atom=2, in=3, out=3*4=12, size=72) -> [168..240)
  blocks[3] = {"qmc_env", 168, 72, 3, 12, 2, false, 0, false, ParamBlockType::QmcBlockedDense, {3, 3, 2, 4}};
  // 4: Diagonal (size=10) -> [240..250), leaving [250..256) uncovered!
  blocks[4] = {"jastrow_diag", 240, 10, 10, 1, 1, false, 0, false, ParamBlockType::Diagonal, {10}};
  const std::size_t P = 256;
  const std::size_t B = 32;

  core::PCG64 rng(777);
  std::vector<double> init_p(P);
  rng.fill_normal(init_p.data(), P, 0.0, 0.25);

  KfacConfig kcfg;
  kcfg.lr = {0.05, 1.0, 1000.0};
  kcfg.damping = 1.0e-3;
  kcfg.l2_reg = 1.0e-5;
  kcfg.momentum = 0.9;
  kcfg.norm_constraint = 1.0e-3;
  kcfg.cov_ema_decay = 0.95;
  kcfg.cov_update_every = 1;
  kcfg.invert_every = 1;

  std::vector<double> p_cpu = init_p;
  KfacOptimizer cpu_kfac(kcfg, blocks, P);

  DeviceBuffer<double> d_p64;
  d_p64.upload(init_p.data(), P, ctx.stream());
  GpuKfacOptimizer<double> gpu64(kcfg, blocks, P, &ctx);
  GpuKfacStats<double> stats64(ctx, blocks, P);

  const auto init_f32 = to_vec_T<float>(init_p);
  DeviceBuffer<float> d_p32;
  d_p32.upload(init_f32.data(), P, ctx.stream());
  GpuKfacOptimizer<float> gpu32(kcfg, blocks, P, &ctx);
  GpuKfacStats<float> stats32(ctx, blocks, P);

  for (int step = 0; step < 5; ++step) {
    cpu_kfac.estimator().begin_batch();
    stats64.zero_batch(ctx);
    stats32.zero_batch(ctx);

    // Generate synthetic walker activations & cotangents and feed BOTH CPU `KfacCurvatureEstimator`
    // AND GPU `cuda_linear_vjp_batched` / `GpuKfacStats`!
    core::Tensor<double> X0({B * 2, 6}, false), dY0({B * 2, 8}, false), W0({6, 8}, true);
    core::Tensor<double> X2({B, 12}, false), dY2({B, 8}, false), W2({12, 8}, true);
    core::Tensor<double> ae0({B * 2, 3}, false), du0({B * 2, 12}, false), Wq({3, 12}, true);
    core::Tensor<double> ae1({B * 2, 3}, false), du1({B * 2, 12}, false);
    core::Tensor<double> d_ss({B, 16}, false), d_jd({B, 10}, false);
    std::vector<double> grad_step(P);

    rng.fill_normal(X0.data(), X0.size(), 0.0, 0.5);
    rng.fill_normal(dY0.data(), dY0.size(), 0.0, 0.3);
    rng.fill_normal(X2.data(), X2.size(), 0.0, 0.5);
    rng.fill_normal(dY2.data(), dY2.size(), 0.0, 0.3);
    rng.fill_normal(ae0.data(), ae0.size(), 0.0, 0.6);
    rng.fill_normal(du0.data(), du0.size(), 0.0, 0.2);
    rng.fill_normal(ae1.data(), ae1.size(), 0.0, 0.6);
    rng.fill_normal(du1.data(), du1.size(), 0.0, 0.2);
    rng.fill_normal(d_ss.data(), d_ss.size(), 0.0, 0.25);
    rng.fill_normal(d_jd.data(), d_jd.size(), 0.0, 0.25);
    rng.fill_normal(grad_step.data(), P, 0.0, 0.1);

    for (std::size_t b = 0; b < B; ++b) {
      cpu_kfac.estimator().accumulate_dense(0, X0.matrix_view().row_slice(2 * b, 2), true,
                                            dY0.matrix_view().row_slice(2 * b, 2));
      cpu_kfac.estimator().accumulate_diagonal(1, d_ss.matrix_view().row_ptr(b), nullptr, 16);
      cpu_kfac.estimator().accumulate_dense(2, X2.matrix_view().row_slice(b, 1), false,
                                            dY2.matrix_view().row_slice(b, 1));
      cpu_kfac.estimator().accumulate_qmc_blocked_dense(3, 0, ae0.matrix_view().row_slice(2 * b, 2),
                                                        du0.matrix_view().row_slice(2 * b, 2));
      cpu_kfac.estimator().accumulate_qmc_blocked_dense(3, 1, ae1.matrix_view().row_slice(2 * b, 2),
                                                        du1.matrix_view().row_slice(2 * b, 2));
      cpu_kfac.estimator().accumulate_diagonal(4, d_jd.matrix_view().row_ptr(b), nullptr, 10);
    }
    cpu_kfac.step_from_grad(p_cpu.data(), grad_step.data(), B, -2.9, 0.05);

    auto run_gpu_step = [&](auto& gopt, auto& gstats, auto& d_p, auto tag) {
      using Scalar = decltype(tag);
      auto up = [&](const double* ptr, std::size_t sz) {
        DeviceBuffer<Scalar> buf;
        const auto v = to_vec_T<Scalar>(std::vector<double>(ptr, ptr + sz));
        buf.upload(v.data(), sz, ctx.stream());
        return buf;
      };
      auto dX0 = up(X0.data(), X0.size()), ddY0 = up(dY0.data(), dY0.size()), dW0 = up(W0.data(), W0.size());
      auto dX2 = up(X2.data(), X2.size()), ddY2 = up(dY2.data(), dY2.size()), dW2 = up(W2.data(), W2.size());
      auto dae0 = up(ae0.data(), ae0.size()), ddu0 = up(du0.data(), du0.size()), dWq = up(Wq.data(), Wq.size());
      auto dae1 = up(ae1.data(), ae1.size()), ddu1 = up(du1.data(), du1.size());
      auto ddss = up(d_ss.data(), d_ss.size()), ddjd = up(d_jd.data(), d_jd.size());
      auto dgrad = up(grad_step.data(), P);

      cuda_linear_vjp_batched<Scalar>(ctx, dX0.matrix_view(B * 2, 6), B, 2, dW0.matrix_view(6, 8),
                                      ddY0.matrix_view(B * 2, 8), {}, {}, nullptr, false, false,
                                      gstats.dense_A_view(0), gstats.dense_G_view(0), true);
      gstats.accumulate_diagonal_from_scores(ctx, 1, ddss.matrix_view(B, 16), true);
      cuda_linear_vjp_batched<Scalar>(ctx, dX2.matrix_view(B, 12), B, 1, dW2.matrix_view(12, 8),
                                      ddY2.matrix_view(B, 8), {}, {}, nullptr, false, false,
                                      gstats.dense_A_view(2), gstats.dense_G_view(2), false);
      cuda_linear_vjp_batched<Scalar>(ctx, dae0.matrix_view(B * 2, 3), B, 2, dWq.matrix_view(3, 12),
                                      ddu0.matrix_view(B * 2, 12), {}, {}, nullptr, false, false,
                                      gstats.qmc_atom_A_view(3, 0), gstats.qmc_atom_G_view(3, 0),
                                      false);
      cuda_linear_vjp_batched<Scalar>(ctx, dae1.matrix_view(B * 2, 3), B, 2, dWq.matrix_view(3, 12),
                                      ddu1.matrix_view(B * 2, 12), {}, {}, nullptr, false, false,
                                      gstats.qmc_atom_A_view(3, 1), gstats.qmc_atom_G_view(3, 1),
                                      false);
      gstats.accumulate_diagonal_from_scores(ctx, 4, ddjd.matrix_view(B, 10), true);
      const auto st = gopt.step(ctx, d_p.data(), dgrad.data(), gstats.views(1.0), B, -2.9, 0.05);
      const double scaled = st.precond_norm_sq * st.learning_rate * st.learning_rate;
      REQUIRE_TRUE(std::isfinite(scaled) && scaled > 0 && st.step_norm > 0, "KFAC norms");
      REQUIRE_TRUE(std::abs(st.trust_scale - std::min(1.0, std::sqrt(kcfg.norm_constraint / scaled)))
                       < 1.e-12, "KFAC clipping statistic");
    };

    run_gpu_step(gpu64, stats64, d_p64, double(0));
    run_gpu_step(gpu32, stats32, d_p32, float(0));
  }

  const auto out64 = download_as_f64(ctx, d_p64);
  const auto out32 = download_as_f64(ctx, d_p32);
  const double err64 = max_abs_diff(out64.data(), p_cpu.data(), P);
  const double err32 = max_abs_diff(out32.data(), p_cpu.data(), P);

  std::printf("  [Multi-Step KFAC 5-Blk] max_err vs CPU: FP64=%.3e | FP32=%.3e\n", err64, err32);
  REQUIRE_TRUE(err64 < 1.0e-11, "GPU FP64 KFAC error >= 1e-11");
  REQUIRE_TRUE(err32 < 1.0e-5, "GPU FP32 KFAC error >= 1e-5");
}

// =============================================================================
// Test 4: Multi-Step GPU Adam & LAMB Parity vs CPU (Optax Exact)
// =============================================================================

void test_adam_and_lamb_gpu(CudaContext& ctx) {
  const std::size_t P = 8192;
  core::PCG64 rng(99);
  std::vector<double> init_p(P);
  rng.fill_normal(init_p.data(), P, 0.0, 0.3);

  std::vector<ParamBlockMeta> blocks(2);
  blocks[0] = {"attn/qkv", 0, 4160, 64, 64, 1, true, 4096, true, ParamBlockType::DenseKronecker, {64, 64}};
  blocks[1] = {"mlp/fc1", 4160, 3840, 60, 64, 1, false, 0, true, ParamBlockType::DenseKronecker, {60, 64}};

  FermiNetConfig fcfg = presets::make_atom("He");
  fcfg.optim.lr = {1.0e-3, 1.0, 5000.0};
  fcfg.optim.adam.eps = 1.0e-8;
  fcfg.optim.lamb.global_grad_clip = 1.0;
  fcfg.sync_subconfigs();

  std::vector<double> p_adam_cpu = init_p, p_lamb_cpu = init_p;
  AdamOptimizer adam_cpu(fcfg.optim.adam);
  LambOptimizer lamb_cpu(fcfg.optim.lamb, blocks);

  DeviceBuffer<double> d_pa64, d_pl64;
  d_pa64.upload(init_p.data(), P, ctx.stream());
  d_pl64.upload(init_p.data(), P, ctx.stream());
  GpuAdamOptimizer<double> adam64(fcfg, P);
  GpuLambOptimizer<double> lamb64(fcfg, blocks, P);
  GpuAdamOptimizer<double> clipped(fcfg, P, 1.0);
  DeviceBuffer<double> d_clipped;
  d_clipped.upload(init_p.data(), P, ctx.stream());

  const auto init_f32 = to_vec_T<float>(init_p);
  DeviceBuffer<float> d_pa32, d_pl32;
  d_pa32.upload(init_f32.data(), P, ctx.stream());
  d_pl32.upload(init_f32.data(), P, ctx.stream());
  GpuAdamOptimizer<float> adam32(fcfg, P);
  GpuLambOptimizer<float> lamb32(fcfg, blocks, P);

  for (int s = 0; s < 10; ++s) {
    std::vector<double> g(P);
    rng.fill_normal(g.data(), P, 0.0, 0.05);
    adam_cpu.step(p_adam_cpu.data(), g.data(), P, -2.9, 0.1);
    lamb_cpu.step(p_lamb_cpu.data(), g.data(), P, -2.9, 0.1);

    DeviceBuffer<double> d_g64;
    d_g64.upload(g.data(), P, ctx.stream());
    const auto a = adam64.step(ctx, d_pa64.data(), d_g64.data(), P, -2.9, 0.1);
    const auto l = lamb64.step(ctx, d_pl64.data(), d_g64.data(), P, -2.9, 0.1);
    const auto c = clipped.step(ctx, d_clipped.data(), d_g64.data(), P, -2.9, 0.1);
    double sq = 0;
    for (double v : g) sq += v * v;
    const double scale = std::min(1.0, 1.0 / std::sqrt(sq));
    REQUIRE_TRUE(a.trust_scale == 1.0 && a.step_norm > 0.0, "Adam without clipping");
    REQUIRE_TRUE(std::abs(c.trust_scale - scale) < 1.e-12 && c.step_norm > 0.0, "Adam clip");
    REQUIRE_TRUE(std::abs(l.trust_scale - scale) < 1.e-12 && l.step_norm > 0.0, "LAMB clip");

    const auto g32 = to_vec_T<float>(g);
    DeviceBuffer<float> d_g32;
    d_g32.upload(g32.data(), P, ctx.stream());
    adam32.step(ctx, d_pa32.data(), d_g32.data(), P, -2.9, 0.1);
    lamb32.step(ctx, d_pl32.data(), d_g32.data(), P, -2.9, 0.1);
  }

  DeviceBuffer<double> zeros;
  zeros.resize(P, true, ctx.stream());
  REQUIRE_TRUE(clipped.step(ctx, d_clipped.data(), zeros.data(), P, 0, 0).trust_scale == 1.0,
               "zero gradient resets clip scale");
  const double adam_err64 = max_abs_diff(download_as_f64(ctx, d_pa64).data(), p_adam_cpu.data(), P);
  const double lamb_err64 = max_abs_diff(download_as_f64(ctx, d_pl64).data(), p_lamb_cpu.data(), P);
  const double adam_err32 = max_abs_diff(download_as_f64(ctx, d_pa32).data(), p_adam_cpu.data(), P);
  const double lamb_err32 = max_abs_diff(download_as_f64(ctx, d_pl32).data(), p_lamb_cpu.data(), P);

  std::printf("  [Multi-Step Adam/LAMB]  Adam(FP64=%.3e, FP32=%.3e) | LAMB(FP64=%.3e, FP32=%.3e)\n",
              adam_err64, adam_err32, lamb_err64, lamb_err32);
  REQUIRE_TRUE(adam_err64 < 1.0e-12 && lamb_err64 < 1.0e-12, "GPU FP64 Adam/LAMB error >= 1e-12");
  REQUIRE_TRUE(adam_err32 < 1.0e-5 && lamb_err32 < 1.0e-5, "GPU FP32 Adam/LAMB error >= 1e-5");
}

// =============================================================================
// Test 5: Multi-Step GPU K-SPRING & EK-SPRING v2 Parity vs CPU (All 5 Block Types)
//         + Exact GPU +/-1 Eigenvector Sign-Flip Invariance
// =============================================================================

void test_kspring_and_ekspring_v2_gpu(CudaContext& ctx) {
  std::vector<ParamBlockMeta> blocks(5);
  blocks[0] = {"rep_dense", 0, 56, 6, 8, 2, true, 48, true, ParamBlockType::RepeatedDenseKronecker, {6, 8}};
  blocks[1] = {"scale_shift", 56, 16, 16, 1, 2, false, 0, false, ParamBlockType::ScaleShiftDiagonal, {16}};
  blocks[2] = {"dense_nobias", 72, 96, 12, 8, 1, false, 0, true, ParamBlockType::DenseKronecker, {12, 8}};
  blocks[3] = {"qmc_env", 168, 72, 3, 12, 2, false, 0, false, ParamBlockType::QmcBlockedDense, {3, 3, 2, 4}};
  blocks[4] = {"jastrow_diag", 240, 10, 10, 1, 1, false, 0, false, ParamBlockType::Diagonal, {10}};
  const std::size_t P = 256;
  const std::size_t B = 32;
  const std::size_t r = 12;

  core::PCG64 rng(202607);
  std::vector<double> init_p(P);
  rng.fill_normal(init_p.data(), P, 0.0, 0.2);

  // 5a. K-SPRING GPU vs CPU (including mean_score_weight gauge lock)
  KSpringConfig kscfg;
  kscfg.lr = {0.04, 1.0, 1000.0};
  kscfg.subsample_size = r;
  kscfg.alpha = {0.65, AlphaScheduleMode::Fixed, 0.2, 1.0, 1000.0};
  kscfg.momentum = 0.85;
  kscfg.damping.damping = 1.0e-3;
  kscfg.norm_constraint = 2.0e-3;
  kscfg.mean_score_weight = 0.8;
  kscfg.cov_update_every = 1;
  kscfg.invert_every = 1;

  std::vector<double> p_ks_cpu = init_p;
  KSpringOptimizer ks_cpu(kscfg, blocks, P, p_ks_cpu.data());
  DeviceBuffer<double> d_pks64;
  d_pks64.upload(init_p.data(), P, ctx.stream());
  GpuKSpringOptimizer<double> ks_gpu64(kscfg, blocks, P, &ctx, d_pks64.data());
  GpuKfacStats<double> ks_stats64(ctx, blocks, P);

  const auto init_f32 = to_vec_T<float>(init_p);
  DeviceBuffer<float> d_pks32;
  d_pks32.upload(init_f32.data(), P, ctx.stream());
  GpuKSpringOptimizer<float> ks_gpu32(kscfg, blocks, P, &ctx, d_pks32.data());
  GpuKfacStats<float> ks_stats32(ctx, blocks, P);

  // 5b. EK-SPRING v2 GPU vs CPU (EK_tm + 1D pi-damping + OOS FS trust region)
  EkSpringConfig ekcfg;
  ekcfg.ring_slots = 1;
  ekcfg.ekfac_max_trace_ratio = 0.0;
  ekcfg.lr = {0.04, 1.0, 1000.0};
  ekcfg.subsample_size = r;
  ekcfg.alpha = {0.20, AlphaScheduleMode::Fixed, 0.05, 1.0, 1000.0};
  ekcfg.momentum = {0.90, 0.70, 5};
  ekcfg.damping.damping = 1.0e-3;
  ekcfg.damping.mode = DampingMode::Adaptive;
  ekcfg.damping.damping_min = 5.0e-4;
  ekcfg.cov_update_every = 1;
  ekcfg.eig_update_every = 25;
  ekcfg.use_ekfac = true;
  ekcfg.ekfac_mode = EkfacMode::TraceMatched;
  ekcfg.use_pi_damping = true;
  ekcfg.use_oos_trust_region = true;
  ekcfg.oos_fs_scale = 2.2;
  ekcfg.use_geodesic = false;

  std::vector<double> p_ek_cpu = init_p;
  EkSpringOptimizer ek_cpu(ekcfg, blocks, P, p_ek_cpu.data());
  DeviceBuffer<double> d_pek64, d_pek64_flip;
  d_pek64.upload(init_p.data(), P, ctx.stream());
  d_pek64_flip.upload(init_p.data(), P, ctx.stream());
  GpuEkSpringOptimizer<double> ek_gpu64(ekcfg, blocks, P, &ctx, d_pek64.data());
  GpuEkSpringOptimizer<double> ek_gpu64_flip(ekcfg, blocks, P, &ctx, d_pek64_flip.data());

  DeviceBuffer<float> d_pek32;
  d_pek32.upload(init_f32.data(), P, ctx.stream());
  GpuEkSpringOptimizer<float> ek_gpu32(ekcfg, blocks, P, &ctx, d_pek32.data());

  for (int step = 0; step < 4; ++step) {
    ks_cpu.estimator().begin_batch();
    ek_cpu.estimator().begin_batch();
    ks_stats64.zero_batch(ctx);
    ks_stats32.zero_batch(ctx);

    core::Tensor<double> X0({B * 2, 6}, false), dY0({B * 2, 8}, false), W0({6, 8}, true);
    core::Tensor<double> X2({B, 12}, false), dY2({B, 8}, false), W2({12, 8}, true);
    core::Tensor<double> ae0({B * 2, 3}, false), du0({B * 2, 12}, false), Wq({3, 12}, true);
    core::Tensor<double> ae1({B * 2, 3}, false), du1({B * 2, 12}, false);
    core::Tensor<double> d_ss({B, 16}, false), d_jd({B, 10}, false);
    core::Tensor<double> O_sub({r, P}, false), O_oos({r, P}, false);
    std::vector<double> grad_step(P);

    rng.fill_normal(X0.data(), X0.size(), 0.0, 0.5);
    rng.fill_normal(dY0.data(), dY0.size(), 0.0, 0.3);
    rng.fill_normal(X2.data(), X2.size(), 0.0, 0.5);
    rng.fill_normal(dY2.data(), dY2.size(), 0.0, 0.3);
    rng.fill_normal(ae0.data(), ae0.size(), 0.0, 0.6);
    rng.fill_normal(du0.data(), du0.size(), 0.0, 0.2);
    rng.fill_normal(ae1.data(), ae1.size(), 0.0, 0.6);
    rng.fill_normal(du1.data(), du1.size(), 0.0, 0.2);
    rng.fill_normal(d_ss.data(), d_ss.size(), 0.0, 0.25);
    rng.fill_normal(d_jd.data(), d_jd.size(), 0.0, 0.25);
    rng.fill_normal(O_sub.data(), O_sub.size(), 0.0, 0.2);
    rng.fill_normal(O_oos.data(), O_oos.size(), 0.0, 0.2);
    rng.fill_normal(grad_step.data(), P, 0.0, 0.08);

    for (std::size_t b = 0; b < B; ++b) {
      ks_cpu.estimator().accumulate_dense(0, X0.matrix_view().row_slice(2 * b, 2), true,
                                          dY0.matrix_view().row_slice(2 * b, 2));
      ks_cpu.estimator().accumulate_diagonal(1, d_ss.matrix_view().row_ptr(b), nullptr, 16);
      ks_cpu.estimator().accumulate_dense(2, X2.matrix_view().row_slice(b, 1), false,
                                          dY2.matrix_view().row_slice(b, 1));
      ks_cpu.estimator().accumulate_qmc_blocked_dense(3, 0, ae0.matrix_view().row_slice(2 * b, 2),
                                                      du0.matrix_view().row_slice(2 * b, 2));
      ks_cpu.estimator().accumulate_qmc_blocked_dense(3, 1, ae1.matrix_view().row_slice(2 * b, 2),
                                                      du1.matrix_view().row_slice(2 * b, 2));
      ks_cpu.estimator().accumulate_diagonal(4, d_jd.matrix_view().row_ptr(b), nullptr, 10);

      ek_cpu.estimator().accumulate_dense(0, X0.matrix_view().row_slice(2 * b, 2), true,
                                          dY0.matrix_view().row_slice(2 * b, 2));
      ek_cpu.estimator().accumulate_diagonal(1, d_ss.matrix_view().row_ptr(b), nullptr, 16);
      ek_cpu.estimator().accumulate_dense(2, X2.matrix_view().row_slice(b, 1), false,
                                          dY2.matrix_view().row_slice(b, 1));
      ek_cpu.estimator().accumulate_qmc_blocked_dense(3, 0, ae0.matrix_view().row_slice(2 * b, 2),
                                                      du0.matrix_view().row_slice(2 * b, 2));
      ek_cpu.estimator().accumulate_qmc_blocked_dense(3, 1, ae1.matrix_view().row_slice(2 * b, 2),
                                                      du1.matrix_view().row_slice(2 * b, 2));
      ek_cpu.estimator().accumulate_diagonal(4, d_jd.matrix_view().row_ptr(b), nullptr, 10);
    }

    ks_cpu.step_from_subsample(p_ks_cpu.data(), grad_step.data(), O_sub.matrix_view(), {}, B, true,
                               -2.9, 0.08);
    ek_cpu.step_from_subsample(p_ek_cpu.data(), grad_step.data(), O_sub.matrix_view(), {}, B, true,
                               -2.9, 0.08, nullptr, nullptr, nullptr, false, O_oos.matrix_view(),
                               {});

    auto feed_stats = [&](auto& gstats, auto tag) {
      using Scalar = decltype(tag);
      auto up = [&](const double* ptr, std::size_t sz) {
        DeviceBuffer<Scalar> buf;
        const auto v = to_vec_T<Scalar>(std::vector<double>(ptr, ptr + sz));
        buf.upload(v.data(), sz, ctx.stream());
        return buf;
      };
      auto dX0 = up(X0.data(), X0.size()), ddY0 = up(dY0.data(), dY0.size()), dW0 = up(W0.data(), W0.size());
      auto dX2 = up(X2.data(), X2.size()), ddY2 = up(dY2.data(), dY2.size()), dW2 = up(W2.data(), W2.size());
      auto dae0 = up(ae0.data(), ae0.size()), ddu0 = up(du0.data(), du0.size()), dWq = up(Wq.data(), Wq.size());
      auto dae1 = up(ae1.data(), ae1.size()), ddu1 = up(du1.data(), du1.size());
      auto ddss = up(d_ss.data(), d_ss.size()), ddjd = up(d_jd.data(), d_jd.size());
      cuda_linear_vjp_batched<Scalar>(ctx, dX0.matrix_view(B * 2, 6), B, 2, dW0.matrix_view(6, 8),
                                      ddY0.matrix_view(B * 2, 8), {}, {}, nullptr, false, false,
                                      gstats.dense_A_view(0), gstats.dense_G_view(0), true);
      gstats.accumulate_diagonal_from_scores(ctx, 1, ddss.matrix_view(B, 16), true);
      cuda_linear_vjp_batched<Scalar>(ctx, dX2.matrix_view(B, 12), B, 1, dW2.matrix_view(12, 8),
                                      ddY2.matrix_view(B, 8), {}, {}, nullptr, false, false,
                                      gstats.dense_A_view(2), gstats.dense_G_view(2), false);
      cuda_linear_vjp_batched<Scalar>(ctx, dae0.matrix_view(B * 2, 3), B, 2, dWq.matrix_view(3, 12),
                                      ddu0.matrix_view(B * 2, 12), {}, {}, nullptr, false, false,
                                      gstats.qmc_atom_A_view(3, 0), gstats.qmc_atom_G_view(3, 0),
                                      false);
      cuda_linear_vjp_batched<Scalar>(ctx, dae1.matrix_view(B * 2, 3), B, 2, dWq.matrix_view(3, 12),
                                      ddu1.matrix_view(B * 2, 12), {}, {}, nullptr, false, false,
                                      gstats.qmc_atom_A_view(3, 1), gstats.qmc_atom_G_view(3, 1),
                                      false);
      gstats.accumulate_diagonal_from_scores(ctx, 4, ddjd.matrix_view(B, 10), true);
    };
    feed_stats(ks_stats64, double(0));
    feed_stats(ks_stats32, float(0));

    DeviceBuffer<double> d_g64, d_Osub64, d_Ooos64;
    d_g64.upload(grad_step.data(), P, ctx.stream());
    d_Osub64.upload(O_sub.data(), r * P, ctx.stream());
    d_Ooos64.upload(O_oos.data(), r * P, ctx.stream());
    const auto v64 = ks_stats64.views(1.0);
    ks_gpu64.step_from_subsample(ctx, d_pks64.data(), d_g64.data(), d_Osub64.matrix_view(r, P),
                                 v64, B, -2.9, 0.08);
    ek_gpu64.step_from_subsample(ctx, d_pek64.data(), d_g64.data(), d_Osub64.matrix_view(r, P),
                                 v64, B, -2.9, 0.08, false, d_Ooos64.matrix_view(r, P));
    if (step == 1) {
      for (std::size_t bi = 0; bi < blocks.size(); ++bi) {
        ek_gpu64_flip.curvature().flip_eigenbasis_signs_for_test(ctx, bi, 0xFACEULL + bi);
      }
    }
    ek_gpu64_flip.step_from_subsample(ctx, d_pek64_flip.data(), d_g64.data(),
                                      d_Osub64.matrix_view(r, P), v64, B, -2.9, 0.08, false,
                                      d_Ooos64.matrix_view(r, P));

    if (step == 0) {
      // Exercise the same workspace opt-in used by the large FP64 trainer.
      auto check_workspace = [&](std::size_t ld, bool alias_oos) {
        std::vector<double> scores(r * ld, 42.0);
        for (std::size_t i = 0; i < r; ++i) {
          std::copy_n(O_sub.matrix_view().row_ptr(i), P, scores.data() + i * ld);
        }
        DeviceBuffer<double> params, storage;
        std::vector<double> reference;
        for (bool reuse : {false, true}) {
          params.upload(init_p.data(), P, ctx.stream());
          storage.upload(scores.data(), scores.size(), ctx.stream());
          GpuEkSpringOptimizer<double> optimizer(ekcfg, blocks, P, &ctx, params.data());
          DeviceMatrixView<double> input(storage.data(), r, P, ld);
          ConstDeviceMatrixView<double> oos;
          if (alias_oos) oos = input.row_slice(1, r - 1);
          if (reuse) {
            optimizer.step_from_subsample(ctx, params.data(), d_g64.data(), input, v64, B, -2.9,
                                          0.08, false, oos, 0, {}, {}, input);
          } else {
            optimizer.step_from_subsample(ctx, params.data(), d_g64.data(), input, v64, B, -2.9,
                                          0.08, false, oos);
          }
          if (reuse && ld == P && !alias_oos) {
            REQUIRE_TRUE(download_as_f64(ctx, storage) != scores, "Packed scratch was not reused");
          } else {
            REQUIRE_TRUE(download_as_f64(ctx, storage) == scores, "Immutable scores changed");
          }
          const auto updated = download_as_f64(ctx, params);
          if (reuse) {
            REQUIRE_TRUE(max_abs_diff(updated.data(), reference.data(), P) < 1e-13,
                         "EK-SPRING workspace changed the FP64 update");
          } else {
            reference = updated;
          }
        }
      };
      check_workspace(P, false);
      check_workspace(P + 1, false);
      check_workspace(P, true);
    }

    const auto g32 = to_vec_T<float>(grad_step);
    const auto Osub32 = to_vec_T<float>(std::vector<double>(O_sub.data(), O_sub.data() + r * P));
    const auto Ooos32 = to_vec_T<float>(std::vector<double>(O_oos.data(), O_oos.data() + r * P));
    DeviceBuffer<float> d_g32, d_Osub32, d_Ooos32;
    d_g32.upload(g32.data(), P, ctx.stream());
    d_Osub32.upload(Osub32.data(), r * P, ctx.stream());
    d_Ooos32.upload(Ooos32.data(), r * P, ctx.stream());
    const auto v32 = ks_stats32.views(1.0);
    ks_gpu32.step_from_subsample(ctx, d_pks32.data(), d_g32.data(), d_Osub32.matrix_view(r, P),
                                 v32, B, -2.9, 0.08);
    ek_gpu32.step_from_subsample(ctx, d_pek32.data(), d_g32.data(), d_Osub32.matrix_view(r, P),
                                 v32, B, -2.9, 0.08, false, d_Ooos32.matrix_view(r, P));
  }

  const auto out_ks64 = download_as_f64(ctx, d_pks64);
  const auto out_ks32 = download_as_f64(ctx, d_pks32);
  const auto out_ek64 = download_as_f64(ctx, d_pek64);
  const auto out_ek64_flip = download_as_f64(ctx, d_pek64_flip);
  const auto out_ek32 = download_as_f64(ctx, d_pek32);

  auto& curvature = ek_gpu32.curvature();
  const auto before = curvature.eigenbasis_stats();
  curvature.update_eigenbases(ctx);
  const auto after = curvature.eigenbasis_stats();
  REQUIRE_TRUE(before.plan_uploads == 1 && after.plan_uploads == before.plan_uploads &&
                   after.refreshes == before.refreshes + 1,
               "EKFAC refresh should reuse factor metadata");
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12060)
  REQUIRE_TRUE(after.batched_matrices == before.batched_matrices + 8 &&
                   after.status_downloads == before.status_downloads + 1 &&
                   after.fallback_matrices == before.fallback_matrices,
               "EKFAC should solve eight full-rank factors with a single batched status check");
#else
  REQUIRE_TRUE(after.batched_matrices == 0 && after.status_downloads == 0,
               "legacy CUDA must not report XsyevBatched execution");
#endif
  std::printf("  [EKFAC plan] uploads=%zu refreshes=%zu batched=%zu fallback=%zu status=%zu\n",
              after.plan_uploads, after.refreshes, after.batched_matrices, after.fallback_matrices,
              after.status_downloads);
  auto clone = curvature.clone(ctx);
  clone.update_eigenbases(ctx);
  REQUIRE_TRUE(clone.eigenbasis_stats().plan_uploads == 1 &&
                   clone.eigenbasis_stats().refreshes == 1,
               "Cloned EKFAC must bind the cloned factor storage");

  // Reinitialize with a smaller, rank-deficient block. The scalar A factor
  // bypasses cuSOLVER, while G has three zero eigenvalues.
  clone.init(ctx, {{"zero", 0, 3, 1, 3, 1, false, 0, true,
                    ParamBlockType::DenseKronecker, {1, 3}}}, 3);
  clone.update_eigenbases(ctx);
  DeviceBuffer<double> diag(3);
  clone.extract_kfac_diag(ctx, diag.data());
  REQUIRE_TRUE(download_as_f64(ctx, diag) == std::vector<double>(3, 0.0),
               "Reinitialized EKFAC should not use old eigenvalues");
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12060)
  REQUIRE_TRUE(clone.eigenbasis_stats().batched_matrices == 1 &&
                   clone.eigenbasis_stats().fallback_matrices == 1,
               "The degenerate 3x3 factor should fall back to FP64 syevd");
#endif

  const double ks_err64 = max_abs_diff(out_ks64.data(), p_ks_cpu.data(), P);
  const double ks_err32 = max_abs_diff(out_ks32.data(), p_ks_cpu.data(), P);
  const double ek_err64 = max_abs_diff(out_ek64.data(), p_ek_cpu.data(), P);
  const double ek_flip_err = max_abs_diff(out_ek64.data(), out_ek64_flip.data(), P);
  const double ek_err32 = max_abs_diff(out_ek32.data(), p_ek_cpu.data(), P);

  std::printf(
      "  [K-SPRING & EK-SPRING v2] K-SPRING(FP64=%.3e, FP32=%.3e) | EK-SPRING v2(FP64=%.3e, FP32=%.3e, sign_flip=%.3e)\n",
      ks_err64, ks_err32, ek_err64, ek_err32, ek_flip_err);
  REQUIRE_TRUE(ks_err64 < 1.0e-11, "GPU FP64 K-SPRING error >= 1e-11");
  REQUIRE_TRUE(ks_err32 < 1.0e-4, "GPU FP32 K-SPRING error >= 1e-4");
  REQUIRE_TRUE(ek_err64 < 1.0e-11, "GPU FP64 EK-SPRING v2 error >= 1e-11");
  REQUIRE_TRUE(ek_flip_err < 1.0e-13, "GPU EK-SPRING v2 +/-1 eigenvector sign-flip invariance violated");
  REQUIRE_TRUE(ek_err32 < 1.0e-4, "GPU FP32 EK-SPRING v2 error >= 1e-4");

  ek_gpu64.reset_velocity(ctx);
  const auto ek_st_reset = ek_gpu64.download_state(ctx);
  double max_vel_after_reset = 0.0;
  for (double v : ek_st_reset.velocity) max_vel_after_reset = std::max(max_vel_after_reset, std::abs(v));
  REQUIRE_TRUE(max_vel_after_reset == 0.0, "GPU EK-SPRING reset_velocity failed to zero velocity buffer");

  // 5c. GPU FP32 binary geodesic rejection must preserve exact delta1 & buffer_scale,
  //     and winsorized FD OOS trust region must resist single-walker nodal outliers.
  {
    EkSpringConfig gcfg = ekcfg;
    gcfg.use_geodesic = true;
    gcfg.geodesic_warmup_steps = 1;
    gcfg.geodesic_guard.max_defect = 1.0e-12;  // Guaranteed rejection
    gcfg.use_oos_trust_region = true;

    EkSpringConfig ncfg = gcfg;
    ncfg.use_geodesic = false;

    DeviceBuffer<float> d_p_rej, d_p_nogeo;
    d_p_rej.upload(init_f32.data(), P, ctx.stream());
    d_p_nogeo.upload(init_f32.data(), P, ctx.stream());
    GpuEkSpringOptimizer<float> opt_rej(gcfg, blocks, P, &ctx, d_p_rej.data());
    GpuEkSpringOptimizer<float> opt_nogeo(ncfg, blocks, P, &ctx, d_p_nogeo.data());

    std::vector<float> g_f(P, 0.05f), O_f(r * P, 0.0f);
    for (std::size_t i = 0; i < r * P; ++i) O_f[i] = static_cast<float>(0.15 * std::sin(0.13 * i));
    DeviceBuffer<float> d_gf, d_Of;
    d_gf.upload(g_f.data(), P, ctx.stream());
    d_Of.upload(O_f.data(), r * P, ctx.stream());
    const auto v32_final = ks_stats32.views(1.0);

    // Quadratic synthetic log_psi callback on GPU (with a 100x nodal spike on walker 0 in OOS):
    auto make_quad_cb = [&](std::size_t n_w, bool inject_outlier) {
      return [n_w, P, inject_outlier](CudaContext& c, const float* d_p, float* d_out) {
        std::vector<float> hp(P), ho(n_w, 0.0f);
        FERMINET_CUDA_CHECK(cudaMemcpyAsync(hp.data(), d_p, P * sizeof(float),
                                            cudaMemcpyDeviceToHost, c.stream()));
        c.synchronize();
        double s1 = 0.0, s2 = 0.0;
        for (std::size_t j = 0; j < P; ++j) {
          s1 += static_cast<double>(hp[j]) * (1.0 + 0.01 * static_cast<double>(j % 7));
          s2 += static_cast<double>(hp[j]) * static_cast<double>(hp[j]);
        }
        for (std::size_t i = 0; i < n_w; ++i) {
          const double w = 0.5 + 0.05 * static_cast<double>(i);
          ho[i] = static_cast<float>(-80.0 + w * s1 + 0.1 * w * s2);
        }
        if (inject_outlier && n_w > 0) ho[0] = static_cast<float>(-80.0 + 500.0 * s1);
        FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_out, ho.data(), n_w * sizeof(float),
                                            cudaMemcpyHostToDevice, c.stream()));
      };
    };
    auto oos_cb = make_quad_cb(32, true);
    auto sub_cb = make_quad_cb(r, false);

    // Step 0 + Step 1 (geodesic active & forced rejected on step 1):
    opt_rej.step_from_subsample(ctx, d_p_rej.data(), d_gf.data(), d_Of.matrix_view(r, P),
                                v32_final, B, -2.9, 0.08, false, {}, 32, oos_cb, sub_cb);
    opt_nogeo.step_from_subsample(ctx, d_p_nogeo.data(), d_gf.data(), d_Of.matrix_view(r, P),
                                  v32_final, B, -2.9, 0.08, false, {}, 32, oos_cb, {});
    const auto st_rej = opt_rej.step_from_subsample(
        ctx, d_p_rej.data(), d_gf.data(), d_Of.matrix_view(r, P),
        v32_final, B, -2.9, 0.08, false, {}, 32, oos_cb, sub_cb);
    const auto st_nogeo = opt_nogeo.step_from_subsample(
        ctx, d_p_nogeo.data(), d_gf.data(), d_Of.matrix_view(r, P),
        v32_final, B, -2.9, 0.08, false, {}, 32, oos_cb, {});

    REQUIRE_TRUE(std::isfinite(st_rej.oos_fs_norm), "GPU FP32 OOS FD norm must be finite");
    REQUIRE_TRUE(std::abs(st_rej.rnc.step_fraction - 1.0) < 1.0e-12,
                 "GPU binary geodesic rejection keeps step_fraction=1");
    REQUIRE_TRUE(std::abs(st_rej.rnc.accel_scale) < 1.0e-12,
                 "GPU binary geodesic rejection zeroes accel_scale");
    REQUIRE_TRUE(std::abs(st_rej.buffer_scale - st_nogeo.buffer_scale) < 1.0e-12,
                 "GPU binary geodesic rejection must not throttle buffer_scale");
    const auto out_rej = download_as_f64(ctx, d_p_rej);
    const auto out_nogeo = download_as_f64(ctx, d_p_nogeo);
    REQUIRE_TRUE(max_abs_diff(out_rej.data(), out_nogeo.data(), P) < 1.0e-6,
                 "GPU binary geodesic rejection must match exact first-order step delta1");

    // Robust (median + MAD) OOS FD variance: a 1000x single-walker spike must keep `oos_fs_norm`
    // within a bounded factor of the clean batch (mean + TV winsorization let it scale as O(M)).
    {
      DeviceBuffer<float> d_p_spk, d_p_cln;
      d_p_spk.upload(init_f32.data(), P, ctx.stream());
      d_p_cln.upload(init_f32.data(), P, ctx.stream());
      GpuEkSpringOptimizer<float> opt_spk(ncfg, blocks, P, &ctx, d_p_spk.data());
      GpuEkSpringOptimizer<float> opt_cln(ncfg, blocks, P, &ctx, d_p_cln.data());
      auto oos_cln = make_quad_cb(32, false);
      const auto st_spk = opt_spk.step_from_subsample(ctx, d_p_spk.data(), d_gf.data(), d_Of.matrix_view(r, P),
                                                      v32_final, B, -2.9, 0.08, false, {}, 32, oos_cb, {});
      const auto st_cln = opt_cln.step_from_subsample(ctx, d_p_cln.data(), d_gf.data(), d_Of.matrix_view(r, P),
                                                      v32_final, B, -2.9, 0.08, false, {}, 32, oos_cln, {});
      std::printf("  [EK-SPRING v2 OOS FD]  oos_fs_norm spike=%.4e clean=%.4e (ratio %.3f)\n",
                  st_spk.oos_fs_norm, st_cln.oos_fs_norm,
                  st_spk.oos_fs_norm / std::max(st_cln.oos_fs_norm, 1.0e-300));
      REQUIRE_TRUE(std::isfinite(st_spk.oos_fs_norm) && st_cln.oos_fs_norm > 0.0,
                   "GPU FP32 OOS FD norms must be finite and positive");
      REQUIRE_TRUE(st_spk.oos_fs_norm < 4.0 * st_cln.oos_fs_norm,
                   "Robust OOS FD winsorization must bound a 1000x single-walker spike");
    }
  }
}

// A few walkers with many parameters exercise the long dot products in the EK Gram matrix.
template <typename T>
std::vector<double> wide_score_update(CudaContext& ctx) {
  constexpr std::size_t P = 262146;
  constexpr std::size_t r = 16;
  constexpr std::size_t r_oos = 4;
  core::PCG64 rng(42);
  auto upload_samples = [&](std::size_t count, double low, double high) {
    std::vector<T> host(count);
    for (auto& value : host) value = static_cast<float>(rng.uniform(low, high));
    DeviceBuffer<T> result;
    result.upload(host.data(), count, ctx.stream());
    ctx.synchronize();
    return result;
  };

  auto scores = upload_samples((r + r_oos) * P, -1.0, 1.0);
  auto grad = upload_samples(P, -0.02, 0.02);
  auto diagonal = upload_samples(P, 0.1, 1.1);
  DeviceBuffer<T> params(P, true, ctx.stream());
  std::vector<ParamBlockMeta> blocks(1);
  blocks.front().size = P;
  blocks.front().kfac_type = ParamBlockType::Diagonal;
  std::vector<GpuKfacBlockInput<T>> stats(1);
  stats.front().d_diag = diagonal.data();

  EkSpringConfig cfg;
  cfg.ring_slots = 1;
  cfg.subsample_size = r;
  GpuEkSpringOptimizer<T> optimizer(cfg, blocks, P, &ctx, params.data());
  const auto all_scores = scores.matrix_view(r + r_oos, P);
  optimizer.step_from_subsample(ctx, params.data(), grad.data(), all_scores.row_slice(0, r),
                                stats, 4096, -2.0, 0.5, false, all_scores.row_slice(r, r_oos));
  return download_as_f64(ctx, params);
}

void test_wide_ekspring_update(CudaContext& ctx) {
  const auto reference = wide_score_update<double>(ctx);
  const auto actual = wide_score_update<float>(ctx);
  double diff_sq = 0.0, ref_sq = 0.0;
  for (std::size_t j = 0; j < actual.size(); ++j) {
    const double diff = actual[j] - reference[j];
    diff_sq += diff * diff;
    ref_sq += reference[j] * reference[j];
  }
  const double relative_error = std::sqrt(diff_sq / ref_sq);
  std::printf("  [Wide EK-SPRING score matrix] FP32 parameter update relative L2 = %.3e\n",
              relative_error);
  REQUIRE_TRUE(relative_error < 2e-7, "wide FP32 EK-SPRING update accuracy");
}

// =============================================================================
// 5d. EK-SPRING v2 Hooks (`EkSpringStepHooks`), Modes, NaN Rollback & TC Parity
// =============================================================================

void test_ekspring_v2_hooks_and_tc_parity(CudaContext& ctx) {
  // Part A: `EkSpringStepHooks` (`d_log_abs_sub0`, `oos_multi_fn`, `sub_multi_fn`),
  //         all EKFAC modes (`Raw`, `FloorKfac`, `TraceMatched`), `SolverType::Eigh`,
  //         and bit-exact ping-pong `NaN` EMA rollback!
  {
    const std::size_t P = 64 * 64 + 64 + 32;  // 1 DenseKronecker + bias + 1 Diagonal
    const std::size_t r = 16;
    std::vector<ParamBlockMeta> blocks(2);
    blocks[0].name = "dense_0";
    blocks[0].kfac_type = ParamBlockType::DenseKronecker;
    blocks[0].offset = 0;
    blocks[0].in_dim = 64;
    blocks[0].out_dim = 64;
    blocks[0].has_bias = true;
    blocks[0].bias_offset = 64 * 64;
    blocks[0].size = 64 * 64 + 64;
    blocks[0].weight_decay = true;

    blocks[1].name = "diag_1";
    blocks[1].kfac_type = ParamBlockType::Diagonal;
    blocks[1].offset = 64 * 64 + 64;
    blocks[1].size = 32;

    std::vector<double> h_init(P), h_grad(P), h_O(r * P);
    for (std::size_t j = 0; j < P; ++j) {
      h_init[j] = 0.08 * std::sin(0.037 * static_cast<double>(j + 1));
      h_grad[j] = 0.02 * std::cos(0.053 * static_cast<double>(j + 1));
    }
    for (std::size_t i = 0; i < r * P; ++i) {
      h_O[i] = 0.12 * std::sin(0.019 * static_cast<double>(i + 1) + 0.07 * static_cast<double>(i % 29));
    }

    GpuKfacStats<double> kstats(ctx, blocks, P);
    {
      auto vA = kstats.dense_A_view(0);
      auto vG = kstats.dense_G_view(0);
      DeviceBuffer<double> rA(64 * 65), rG(64 * 64);
      cuda_rng_normal<double>(ctx, rA.data(), rA.size(), 701, 0, 0, 0.0, 0.25);
      cuda_rng_normal<double>(ctx, rG.data(), rG.size(), 702, 0, 0, 0.0, 0.25);
      blas::syrk<double>(ctx, blas::Transpose::kTrans, 65, 64, 1.0 / 64.0, rA.data(), 65, 0.0,
                         vA.data(), vA.ld());
      blas::syrk<double>(ctx, blas::Transpose::kTrans, 64, 64, 1.0 / 64.0, rG.data(), 64, 0.0,
                         vG.data(), vG.ld());
      cuda_rng_uniform<double>(ctx, kstats.diag_ptr(1), 32, 703, 0);
    }
    const auto kv = kstats.views(1.0);

    DeviceBuffer<double> d_g, d_O;
    d_g.upload(h_grad.data(), P, ctx.stream());
    d_O.upload(h_O.data(), r * P, ctx.stream());

    // Exact quadratic synthetic log_psi evaluator:
    auto eval_quad = [P](CudaContext& c, const double* d_p, double* d_out, std::size_t nw) {
      std::vector<double> hp(P), ho(nw, 0.0);
      FERMINET_CUDA_CHECK(
          cudaMemcpyAsync(hp.data(), d_p, P * sizeof(double), cudaMemcpyDeviceToHost, c.stream()));
      c.synchronize();
      double s1 = 0.0, s2 = 0.0;
      for (std::size_t j = 0; j < P; ++j) {
        s1 += hp[j] * (1.0 + 0.015 * static_cast<double>(j % 11));
        s2 += hp[j] * hp[j];
      }
      for (std::size_t i = 0; i < nw; ++i) {
        const double w = 0.4 + 0.07 * static_cast<double>(i);
        ho[i] = -50.0 + w * s1 + 0.05 * w * s2;
      }
      FERMINET_CUDA_CHECK(
          cudaMemcpyAsync(d_out, ho.data(), nw * sizeof(double), cudaMemcpyHostToDevice, c.stream()));
      c.synchronize();
    };

    EkSpringConfig cfg;
    cfg.ring_slots = 1;
    cfg.lr = {0.03, 0.0, 1000.0};
    cfg.damping.damping = 1.0e-3;
    cfg.cov_update_every = 1;
    cfg.eig_update_every = 1;
    cfg.use_ekfac = true;
    cfg.ekfac_mode = EkfacMode::TraceMatched;
    cfg.use_pi_damping = true;
    cfg.use_oos_trust_region = true;
    cfg.use_geodesic = true;
    cfg.geodesic_warmup_steps = 1;
    cfg.geodesic_guard.max_defect = 1.0e6;  // allow geodesic acceptance!

    DeviceBuffer<double> d_p_ref, d_p_hook;
    d_p_ref.upload(h_init.data(), P, ctx.stream());
    d_p_hook.upload(h_init.data(), P, ctx.stream());
    GpuEkSpringOptimizer<double> opt_ref(cfg, blocks, P, &ctx, d_p_ref.data());
    GpuEkSpringOptimizer<double> opt_hook(cfg, blocks, P, &ctx, d_p_hook.data());

    const std::size_t nw_oos = 24;
    int sub_single_calls = 0;
    int oos_multi_calls = 0;
    int sub_multi_calls = 0;
    auto oos_single = [&](CudaContext& c, const double* dp, double* dout) { eval_quad(c, dp, dout, nw_oos); };
    auto sub_single = [&](CudaContext& c, const double* dp, double* dout) {
      ++sub_single_calls;
      eval_quad(c, dp, dout, r);
    };
    auto oos_multi = [&](CudaContext& c, std::size_t n_evals, const double* const* dps, double* const* douts) {
      ++oos_multi_calls;
      for (std::size_t e = 0; e < n_evals; ++e) eval_quad(c, dps[e], douts[e], nw_oos);
    };
    auto sub_multi = [&](CudaContext& c, std::size_t n_evals, const double* const* dps, double* const* douts) {
      ++sub_multi_calls;
      for (std::size_t e = 0; e < n_evals; ++e) eval_quad(c, dps[e], douts[e], r);
    };

    DeviceBuffer<double> d_lp0(r);
    for (int step = 0; step < 3; ++step) {
      opt_ref.step_from_subsample(ctx, d_p_ref.data(), d_g.data(), d_O.matrix_view(r, P), kv, 64,
                                  -10.0, 0.1, false, {}, nw_oos, oos_single,
                                  [&](CudaContext& c, const double* dp, double* dout) {
                                    eval_quad(c, dp, dout, r);
                                  });
      // Precompute baseline `log|psi(theta_0)|` once on `d_p_hook` and wire batched multi hooks:
      eval_quad(ctx, d_p_hook.data(), d_lp0.data(), r);
      EkSpringStepHooks<double> hooks;
      hooks.d_log_abs_sub0 = d_lp0.data();
      hooks.oos_multi_fn = oos_multi;
      hooks.sub_multi_fn = sub_multi;
      opt_hook.step_from_subsample(ctx, d_p_hook.data(), d_g.data(), d_O.matrix_view(r, P), kv, 64,
                                   -10.0, 0.1, false, {}, nw_oos, oos_single, sub_single, hooks);
    }
    const auto out_ref = download_as_f64(ctx, d_p_ref);
    const auto out_hook = download_as_f64(ctx, d_p_hook);
    const double hook_err = max_abs_diff(out_ref.data(), out_hook.data(), P);
    if (hook_err >= 1.0e-13) {
      std::printf("  [DEBUG] hook_err=%.3e\n", hook_err);
    }
    REQUIRE_TRUE(sub_single_calls == 0, "EkSpringStepHooks sub_multi_fn + d_log_abs_sub0 must skip single sub_cb");
    REQUIRE_TRUE(oos_multi_calls == 3, "EkSpringStepHooks oos_multi_fn must be called once per step");
    REQUIRE_TRUE(sub_multi_calls >= 2, "EkSpringStepHooks sub_multi_fn must handle geodesic 4-pt + guard");
    REQUIRE_TRUE(hook_err < 1.0e-13, "EkSpringStepHooks FP64 parity violated");

    // Verify NaN rollback restores ping-pong `d_ekfac_diag_ema_` bit-for-bit:
    EkSpringConfig rb_cfg = cfg;
    rb_cfg.use_geodesic = false;
    rb_cfg.use_oos_trust_region = false;
    rb_cfg.solver = SolverType::Eigh;
    DeviceBuffer<double> d_p_clean, d_p_nan;
    d_p_clean.upload(h_init.data(), P, ctx.stream());
    d_p_nan.upload(h_init.data(), P, ctx.stream());
    GpuEkSpringOptimizer<double> opt_clean(rb_cfg, blocks, P, &ctx, d_p_clean.data());
    GpuEkSpringOptimizer<double> opt_nan(rb_cfg, blocks, P, &ctx, d_p_nan.data());
    // Step 0 identical:
    opt_clean.step_from_subsample(ctx, d_p_clean.data(), d_g.data(), d_O.matrix_view(r, P), kv, 64, -10.0, 0.1);
    opt_nan.step_from_subsample(ctx, d_p_nan.data(), d_g.data(), d_O.matrix_view(r, P), kv, 64, -10.0, 0.1);
    // Inject NaN loss step on opt_nan -> must roll back params, velocity, AND ping-pong EMA!
    const auto st_nan = opt_nan.step_from_subsample(
        ctx, d_p_nan.data(), d_g.data(), d_O.matrix_view(r, P), kv, 64,
        std::numeric_limits<double>::quiet_NaN(), 0.1);
    REQUIRE_TRUE(st_nan.nan_rolled_back, "NaN loss must trigger rollback");
    // Reset step count to match opt_clean's schedule, then run next valid step on both:
    opt_nan.set_step_count(opt_clean.step_count());
    opt_clean.step_from_subsample(ctx, d_p_clean.data(), d_g.data(), d_O.matrix_view(r, P), kv, 64, -10.0, 0.1);
    opt_nan.step_from_subsample(ctx, d_p_nan.data(), d_g.data(), d_O.matrix_view(r, P), kv, 64, -10.0, 0.1);
    const auto pc = download_as_f64(ctx, d_p_clean);
    const auto pn = download_as_f64(ctx, d_p_nan);
    const double rb_err = max_abs_diff(pc.data(), pn.data(), P);
    REQUIRE_TRUE(rb_err < 1.0e-13, "Ping-pong EKFAC EMA rollback mismatch after NaN step");

    // Verify EkfacMode::Raw & FloorKfac + pi-damping off execute cleanly:
    for (EkfacMode em : {EkfacMode::Raw, EkfacMode::FloorKfac}) {
      EkSpringConfig mcfg = rb_cfg;
      mcfg.ekfac_mode = em;
      mcfg.use_pi_damping = false;
      mcfg.solver = SolverType::Cholesky;
      DeviceBuffer<double> d_pm;
      d_pm.upload(h_init.data(), P, ctx.stream());
      GpuEkSpringOptimizer<double> opt_m(mcfg, blocks, P, &ctx, d_pm.data());
      const auto st = opt_m.step_from_subsample(ctx, d_pm.data(), d_g.data(), d_O.matrix_view(r, P),
                                                kv, 64, -10.0, 0.1);
      REQUIRE_TRUE(!st.nan_rolled_back && std::isfinite(st.step_norm), "EKFAC Raw/FloorKfac finite");
    }

    std::printf("  [EK-SPRING v2 Hooks/RB] hook_err=%.3e (sub_calls=%d, oos_m=%d, sub_m=%d) | nan_rb_err=%.3e\n",
                hook_err, sub_single_calls, oos_multi_calls, sub_multi_calls, rb_err);
  }

  // Part B: Realistic NodusFormer-sized block (`d_a=257, d_g=256`, `r=128`, `P=131840`)
  //         verifying exact Tensor-Core parity (Ozaki-II INT8 / DMMA in FP64, 3x-FP16 + 2x-FP16 in FP32)
  //         against forced-cuBLAS reference (`FERMINET_OZAKI_FP64=0`, `FERMINET_FP16X3_KRON=0`, `FERMINET_FP16X2_GRAM=0`)!
  {
    const std::size_t P = 2 * (256 * 256 + 256) + 256;  // 131,840
    const std::size_t r = 128;
    std::vector<ParamBlockMeta> blocks(3);
    for (int bi = 0; bi < 2; ++bi) {
      blocks[bi].name = "nf_dense_" + std::to_string(bi);
      blocks[bi].kfac_type = ParamBlockType::DenseKronecker;
      blocks[bi].offset = static_cast<std::size_t>(bi) * (256 * 256 + 256);
      blocks[bi].in_dim = 256;
      blocks[bi].out_dim = 256;
      blocks[bi].has_bias = true;
      blocks[bi].bias_offset = blocks[bi].offset + 256 * 256;
      blocks[bi].size = 256 * 256 + 256;
      blocks[bi].weight_decay = true;
    }
    blocks[2].name = "nf_diag";
    blocks[2].kfac_type = ParamBlockType::Diagonal;
    blocks[2].offset = 2 * (256 * 256 + 256);
    blocks[2].size = 256;

    DeviceBuffer<double> d_init64(P), d_g64(P), d_O64(r * P);
    cuda_rng_normal<double>(ctx, d_init64.data(), P, 801, 0, 0, 0.0, 0.08);
    cuda_rng_normal<double>(ctx, d_g64.data(), P, 802, 0, 0, 0.0, 0.01);
    cuda_rng_normal<double>(ctx, d_O64.data(), r * P, 803, 0, 0, 0.0, 0.05);

    GpuKfacStats<double> ks64(ctx, blocks, P);
    GpuKfacStats<float> ks32(ctx, blocks, P);
    for (int bi = 0; bi < 2; ++bi) {
      DeviceBuffer<double> rA(512 * 257), rG(512 * 256);
      cuda_rng_normal<double>(ctx, rA.data(), rA.size(), 810 + bi, 0, 0, 0.0, 0.15);
      cuda_rng_normal<double>(ctx, rG.data(), rG.size(), 820 + bi, 0, 0, 0.0, 0.15);
      auto vA = ks64.dense_A_view(bi);
      auto vG = ks64.dense_G_view(bi);
      blas::syrk<double>(ctx, blas::Transpose::kTrans, 257, 512, 1.0 / 512.0, rA.data(), 257, 0.0,
                         vA.data(), vA.ld());
      blas::syrk<double>(ctx, blas::Transpose::kTrans, 256, 512, 1.0 / 512.0, rG.data(), 256, 0.0,
                         vG.data(), vG.ld());
      // Mirror exact same stats to FP32:
      std::vector<double> hA(257 * 257), hG(256 * 256);
      FERMINET_CUDA_CHECK(cudaMemcpyAsync(hA.data(), vA.data(), hA.size() * 8, cudaMemcpyDeviceToHost, ctx.stream()));
      FERMINET_CUDA_CHECK(cudaMemcpyAsync(hG.data(), vG.data(), hG.size() * 8, cudaMemcpyDeviceToHost, ctx.stream()));
      ctx.synchronize();
      const auto fA = to_vec_T<float>(hA), fG = to_vec_T<float>(hG);
      FERMINET_CUDA_CHECK(cudaMemcpyAsync(ks32.dense_A_view(bi).data(), fA.data(), fA.size() * 4, cudaMemcpyHostToDevice, ctx.stream()));
      FERMINET_CUDA_CHECK(cudaMemcpyAsync(ks32.dense_G_view(bi).data(), fG.data(), fG.size() * 4, cudaMemcpyHostToDevice, ctx.stream()));
    }
    cuda_rng_uniform<double>(ctx, ks64.diag_ptr(2), 256, 830, 0);
    {
      std::vector<double> hd(256);
      FERMINET_CUDA_CHECK(cudaMemcpyAsync(hd.data(), ks64.diag_ptr(2), 256 * 8, cudaMemcpyDeviceToHost, ctx.stream()));
      ctx.synchronize();
      const auto fd = to_vec_T<float>(hd);
      FERMINET_CUDA_CHECK(cudaMemcpyAsync(ks32.diag_ptr(2), fd.data(), 256 * 4, cudaMemcpyHostToDevice, ctx.stream()));
    }
    const auto kv64 = ks64.views(1.0);
    const auto kv32 = ks32.views(1.0);

    EkSpringConfig cfg;
    cfg.ring_slots = 1;
    cfg.lr = {0.05, 0.0, 1000.0};
    cfg.damping.damping = 1.0e-3;
    cfg.cov_update_every = 1;
    cfg.eig_update_every = 25;
    cfg.use_ekfac = true;
    cfg.ekfac_mode = EkfacMode::TraceMatched;
    cfg.use_pi_damping = true;
    cfg.use_oos_trust_region = false;
    cfg.use_geodesic = false;

    const auto h_init64 = download_as_f64(ctx, d_init64);
    const auto h_g64 = download_as_f64(ctx, d_g64);
    const auto h_O64 = download_as_f64(ctx, d_O64);

    // 1) Reference FP64 (cuBLAS Dgemm, Ozaki disabled):
    ::setenv("FERMINET_OZAKI_FP64", "0", 1);
    DeviceBuffer<double> d_p64_ref;
    d_p64_ref.upload(h_init64.data(), P, ctx.stream());
    GpuEkSpringOptimizer<double> opt64_ref(cfg, blocks, P, &ctx, d_p64_ref.data());
    for (int s = 0; s < 2; ++s) {
      opt64_ref.step_from_subsample(ctx, d_p64_ref.data(), d_g64.data(), d_O64.matrix_view(r, P),
                                    kv64, 512, -20.0, 0.2);
    }
    const auto out64_ref = download_as_f64(ctx, d_p64_ref);

    // 2) Accelerated FP64 (Ozaki-II INT8 TC on non-DMMA / DMMA on A100/H100):
    ::unsetenv("FERMINET_OZAKI_FP64");
    DeviceBuffer<double> d_p64_tc;
    d_p64_tc.upload(h_init64.data(), P, ctx.stream());
    GpuEkSpringOptimizer<double> opt64_tc(cfg, blocks, P, &ctx, d_p64_tc.data());
    for (int s = 0; s < 2; ++s) {
      opt64_tc.step_from_subsample(ctx, d_p64_tc.data(), d_g64.data(), d_O64.matrix_view(r, P),
                                   kv64, 512, -20.0, 0.2);
    }
    const auto out64_tc = download_as_f64(ctx, d_p64_tc);

    // 3) Reference FP32 (cuBLAS Sgemm, FP16 TC disabled) vs Accelerated FP32 (3x-FP16 + 2x-FP16 TC):
    const auto h_init32 = to_vec_T<float>(h_init64);
    const auto h_g32 = to_vec_T<float>(h_g64);
    const auto h_O32 = to_vec_T<float>(h_O64);
    DeviceBuffer<float> d_p32_ref, d_p32_tc, d_g32, d_O32;
    d_p32_ref.upload(h_init32.data(), P, ctx.stream());
    d_p32_tc.upload(h_init32.data(), P, ctx.stream());
    d_g32.upload(h_g32.data(), P, ctx.stream());
    d_O32.upload(h_O32.data(), r * P, ctx.stream());
    ::setenv("FERMINET_FP16X3_KRON", "0", 1);
    ::setenv("FERMINET_FP16X2_GRAM", "0", 1);
    GpuEkSpringOptimizer<float> opt32_ref(cfg, blocks, P, &ctx, d_p32_ref.data());
    for (int s = 0; s < 2; ++s) {
      opt32_ref.step_from_subsample(ctx, d_p32_ref.data(), d_g32.data(), d_O32.matrix_view(r, P),
                                    kv32, 512, -20.0, 0.2);
    }
    const auto out32_ref = download_as_f64(ctx, d_p32_ref);
    ::unsetenv("FERMINET_FP16X3_KRON");
    ::unsetenv("FERMINET_FP16X2_GRAM");
    GpuEkSpringOptimizer<float> opt32_tc(cfg, blocks, P, &ctx, d_p32_tc.data());
    for (int s = 0; s < 2; ++s) {
      opt32_tc.step_from_subsample(ctx, d_p32_tc.data(), d_g32.data(), d_O32.matrix_view(r, P),
                                   kv32, 512, -20.0, 0.2);
    }
    const auto out32_tc = download_as_f64(ctx, d_p32_tc);

    auto rel_l2_delta = [&](const std::vector<double>& a, const std::vector<double>& b) {
      double d2 = 0.0, r2 = 0.0;
      for (std::size_t j = 0; j < P; ++j) {
        const double da = a[j] - h_init64[j];
        const double db = b[j] - h_init64[j];
        const double diff = da - db;
        d2 += diff * diff;
        r2 += db * db;
      }
      return std::sqrt(d2 / std::max(r2, 1.0e-30));
    };
    const double fp64_tc_rel = rel_l2_delta(out64_tc, out64_ref);
    const double fp64_tc_abs = max_abs_diff(out64_tc.data(), out64_ref.data(), P);
    const double fp32_tc_vs_f32_rel = rel_l2_delta(out32_tc, out32_ref);
    const double fp32_tc_vs_f32_abs = max_abs_diff(out32_tc.data(), out32_ref.data(), P);
    const double fp32_tc_vs_f64_rel = rel_l2_delta(out32_tc, out64_ref);
    const double fp32_tc_vs_f64_abs = max_abs_diff(out32_tc.data(), out64_ref.data(), P);

    std::printf(
        "  [EK-SPRING v2 TC 257x256 r=128] FP64 TC(rel=%.3e, abs=%.3e) | FP32 TC vs F32(rel=%.3e, abs=%.3e) | vs F64(rel=%.3e, abs=%.3e)\n",
        fp64_tc_rel, fp64_tc_abs, fp32_tc_vs_f32_rel, fp32_tc_vs_f32_abs,
        fp32_tc_vs_f64_rel, fp32_tc_vs_f64_abs);
    REQUIRE_TRUE(fp64_tc_rel < 1.0e-12 && fp64_tc_abs < 1.0e-12,
                 "EK-SPRING v2 FP64 Tensor-Core parity >= 1e-12");
    REQUIRE_TRUE(fp32_tc_vs_f32_rel < 1.0e-5 && fp32_tc_vs_f32_abs < 1.0e-5,
                 "EK-SPRING v2 FP32 Tensor-Core parity vs FP32 cuBLAS >= 1e-5");
    REQUIRE_TRUE(fp32_tc_vs_f64_rel < 1.0e-4 && fp32_tc_vs_f64_abs < 1.0e-4,
                 "EK-SPRING v2 FP32 Tensor-Core parity vs FP64 >= 1e-4");
  }

  // Part C: Ill-conditioned KFAC/EK-SPRING v2 FP32 parity (`cond >= 1e9`, mimicking real NodusFormer
  //         KFAC blocks where FP32 `XsyevBatched` corrupts tail eigenvalues & rotates eigenbases!).
  //         With `CUDA_R_64F` batched `update_eigenbases`, FP32 `dtheta` must match FP64 to `< 1e-4`!
  {
    const std::size_t d_in = 128, d_out = 128, d_a = d_in + 1, d_g = d_out;
    const std::size_t P = d_in * d_out + d_out + 64;
    const std::size_t r = 64;
    std::vector<ParamBlockMeta> blocks(2);
    blocks[0].name = "illcond_dense";
    blocks[0].kfac_type = ParamBlockType::DenseKronecker;
    blocks[0].offset = 0;
    blocks[0].in_dim = d_in;
    blocks[0].out_dim = d_out;
    blocks[0].has_bias = true;
    blocks[0].bias_offset = d_in * d_out;
    blocks[0].size = d_in * d_out + d_out;
    blocks[0].weight_decay = true;

    blocks[1].name = "illcond_diag";
    blocks[1].kfac_type = ParamBlockType::Diagonal;
    blocks[1].offset = blocks[0].size;
    blocks[1].size = 64;

    // Build exact symmetric ill-conditioned `A` (`d_a x d_a`) & `G` (`d_g x d_g`) with `cond >= 1e9`
    // via multi-scale diagonal scaling `M = D * (Q diag(0.5..2.0) Q^T) * D` (`D_i = 10^(-4.5*i/n)`):
    // just like real NodusFormer KFAC blocks, every entry stays exact in FP32 while `cond(M) >= 1e9`,
    // so FP32 `XsyevBatched` swamps the `1e-9` modes whereas `CUDA_R_64F` resolves all of them!
    auto make_illcond_spd = [](std::size_t n, double log10_cond, std::uint64_t seed) {
      core::PCG64 rng(seed);
      std::vector<double> Q(n * n, 0.0);
      rng.fill_normal(Q.data(), Q.size(), 0.0, 1.0);
      for (std::size_t c = 0; c < n; ++c) {
        for (std::size_t prev = 0; prev < c; ++prev) {
          double dot = 0.0;
          for (std::size_t i = 0; i < n; ++i) dot += Q[i * n + prev] * Q[i * n + c];
          for (std::size_t i = 0; i < n; ++i) Q[i * n + c] -= dot * Q[i * n + prev];
        }
        double nrm = 0.0;
        for (std::size_t i = 0; i < n; ++i) nrm += Q[i * n + c] * Q[i * n + c];
        const double inv = 1.0 / std::sqrt(std::max(nrm, 1.0e-30));
        for (std::size_t i = 0; i < n; ++i) Q[i * n + c] *= inv;
      }
      std::vector<double> d_scale(n), eigs(n);
      for (std::size_t c = 0; c < n; ++c) {
        const double frac = (n > 1) ? static_cast<double>(c) / static_cast<double>(n - 1) : 0.0;
        d_scale[c] = std::pow(10.0, -0.5 * log10_cond * frac);
        eigs[c] = 0.5 + 1.5 * frac;
      }
      std::vector<double> M(n * n, 0.0);
      for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < n; ++j) {
          double s = 0.0;
          for (std::size_t c = 0; c < n; ++c) s += Q[i * n + c] * eigs[c] * Q[j * n + c];
          M[i * n + j] = d_scale[i] * s * d_scale[j];
        }
      }
      return M;
    };

    const auto hA64 = make_illcond_spd(d_a, 9.0, 901);
    const auto hG64 = make_illcond_spd(d_g, 9.0, 902);
    // Keep exact FP32-representable inputs so `d_ema` starts identically in FP32 and FP64:
    const auto hA32 = to_vec_T<float>(hA64);
    const auto hG32 = to_vec_T<float>(hG64);
    std::vector<double> hA64_eq(hA32.begin(), hA32.end());
    std::vector<double> hG64_eq(hG32.begin(), hG32.end());

    GpuKfacStats<double> ks64(ctx, blocks, P);
    GpuKfacStats<float> ks32(ctx, blocks, P);
    FERMINET_CUDA_CHECK(cudaMemcpyAsync(ks64.dense_A_view(0).data(), hA64_eq.data(),
                                        hA64_eq.size() * sizeof(double), cudaMemcpyHostToDevice,
                                        ctx.stream()));
    FERMINET_CUDA_CHECK(cudaMemcpyAsync(ks64.dense_G_view(0).data(), hG64_eq.data(),
                                        hG64_eq.size() * sizeof(double), cudaMemcpyHostToDevice,
                                        ctx.stream()));
    FERMINET_CUDA_CHECK(cudaMemcpyAsync(ks32.dense_A_view(0).data(), hA32.data(),
                                        hA32.size() * sizeof(float), cudaMemcpyHostToDevice,
                                        ctx.stream()));
    FERMINET_CUDA_CHECK(cudaMemcpyAsync(ks32.dense_G_view(0).data(), hG32.data(),
                                        hG32.size() * sizeof(float), cudaMemcpyHostToDevice,
                                        ctx.stream()));
    std::vector<float> hD32(64);
    for (std::size_t i = 0; i < 64; ++i) hD32[i] = static_cast<float>(std::pow(10.0, -9.0 * i / 63.0));
    std::vector<double> hD64(hD32.begin(), hD32.end());
    FERMINET_CUDA_CHECK(cudaMemcpyAsync(ks64.diag_ptr(1), hD64.data(), 64 * sizeof(double),
                                        cudaMemcpyHostToDevice, ctx.stream()));
    FERMINET_CUDA_CHECK(cudaMemcpyAsync(ks32.diag_ptr(1), hD32.data(), 64 * sizeof(float),
                                        cudaMemcpyHostToDevice, ctx.stream()));
    const auto kv64 = ks64.views(1.0);
    const auto kv32 = ks32.views(1.0);

    core::PCG64 rng(903);
    std::vector<double> h_init(P), h_grad(P), h_O(r * P);
    rng.fill_normal(h_init.data(), P, 0.0, 0.08);
    rng.fill_normal(h_grad.data(), P, 0.0, 0.02);
    rng.fill_normal(h_O.data(), r * P, 0.0, 0.05);
    const auto h_init32 = to_vec_T<float>(h_init);
    const auto h_grad32 = to_vec_T<float>(h_grad);
    const auto h_O32 = to_vec_T<float>(h_O);
    std::vector<double> h_init64_eq(h_init32.begin(), h_init32.end());
    std::vector<double> h_grad64_eq(h_grad32.begin(), h_grad32.end());
    std::vector<double> h_O64_eq(h_O32.begin(), h_O32.end());

    DeviceBuffer<double> d_p64, d_g64, d_O64;
    DeviceBuffer<float> d_p32, d_g32, d_O32;
    d_p64.upload(h_init64_eq.data(), P, ctx.stream());
    d_g64.upload(h_grad64_eq.data(), P, ctx.stream());
    d_O64.upload(h_O64_eq.data(), r * P, ctx.stream());
    d_p32.upload(h_init32.data(), P, ctx.stream());
    d_g32.upload(h_grad32.data(), P, ctx.stream());
    d_O32.upload(h_O32.data(), r * P, ctx.stream());

    EkSpringConfig cfg;
    cfg.ring_slots = 1;
    cfg.lr = {0.04, 0.0, 1000.0};
    cfg.damping.damping = 1.0e-5;  // small damping so tail eigenvalues matter!
    cfg.cov_update_every = 1;
    cfg.eig_update_every = 1;
    cfg.use_ekfac = true;
    cfg.ekfac_mode = EkfacMode::TraceMatched;
    cfg.use_pi_damping = true;
    cfg.use_oos_trust_region = false;
    cfg.use_geodesic = false;

    GpuEkSpringOptimizer<double> opt64(cfg, blocks, P, &ctx, d_p64.data());
    GpuEkSpringOptimizer<float> opt32(cfg, blocks, P, &ctx, d_p32.data());
    for (int s = 0; s < 2; ++s) {
      opt64.step_from_subsample(ctx, d_p64.data(), d_g64.data(), d_O64.matrix_view(r, P), kv64, 512,
                                -10.0, 0.1);
      opt32.step_from_subsample(ctx, d_p32.data(), d_g32.data(), d_O32.matrix_view(r, P), kv32, 512,
                                -10.0, 0.1);
    }
    const auto out64 = download_as_f64(ctx, d_p64);
    const auto out32 = download_as_f64(ctx, d_p32);
    const auto st64 = opt64.download_state(ctx);
    const auto st32 = opt32.download_state(ctx);

    double d2 = 0.0, r2 = 0.0, ed2 = 0.0, er2 = 0.0;
    for (std::size_t j = 0; j < P; ++j) {
      const double da = out32[j] - h_init64_eq[j];
      const double db = out64[j] - h_init64_eq[j];
      d2 += (da - db) * (da - db);
      r2 += db * db;
      const double ed = st32.ekfac_diag_ema[j] - st64.ekfac_diag_ema[j];
      ed2 += ed * ed;
      er2 += st64.ekfac_diag_ema[j] * st64.ekfac_diag_ema[j];
    }
    const double dtheta_rel = std::sqrt(d2 / std::max(r2, 1.0e-30));
    const double ema_rel = std::sqrt(ed2 / std::max(er2, 1.0e-30));
    std::printf("  [EK-SPRING v2 IllCond 1e9] FP32 vs FP64: dtheta_rel=%.3e | ema_rel=%.3e\n",
                dtheta_rel, ema_rel);
    REQUIRE_TRUE(dtheta_rel < 1.0e-4, "Ill-conditioned (cond=1e9) FP32 dtheta parity >= 1e-4");
    REQUIRE_TRUE(ema_rel < 1.0e-4, "Ill-conditioned (cond=1e9) FP32 ekfac_diag_ema parity >= 1e-4");
  }
}

// =============================================================================
// Benchmark Suite on RTX 4090 (`B = 256, 1024, 4096` x `P = 664k, 1.70M`)
// =============================================================================

std::vector<ParamBlockMeta> make_synthetic_blocks(std::size_t P_target) {
  std::vector<ParamBlockMeta> blocks;
  std::size_t off = 0;
  int idx = 0;
  while (off + 256 * 256 + 256 <= P_target) {
    ParamBlockMeta b;
    b.name = "layer_" + std::to_string(idx++);
    b.kfac_type = (idx % 2 == 0) ? ParamBlockType::RepeatedDenseKronecker : ParamBlockType::DenseKronecker;
    b.offset = off;
    b.in_dim = 256;
    b.out_dim = 256;
    b.repeat_count = (idx % 2 == 0) ? 10 : 1;
    b.has_bias = true;
    b.bias_offset = off + 256 * 256;
    b.size = 256 * 256 + 256;
    b.weight_decay = true;
    b.shape = {256, 256};
    blocks.push_back(b);
    off += b.size;
  }
  if (off < P_target) {
    ParamBlockMeta tail;
    tail.name = "tail_diag";
    tail.kfac_type = ParamBlockType::Diagonal;
    tail.offset = off;
    tail.size = P_target - off;
    blocks.push_back(tail);
  }
  return blocks;
}

void benchmark_rtx4090_optimizers(CudaContext& ctx) {
  std::printf("\n=== RTX 4090 VRAM-Resident Optimizer Benchmarks (%s) ===\n",
              ctx.props().name.c_str());

  const std::size_t Ps[2] = {663906ULL, 1700000ULL};
  const std::size_t Bs[3] = {256ULL, 1024ULL, 4096ULL};

  // 1. Adam, LAMB, and KFAC step latency (`FP32` with FP64 moments / FP64 Kronecker inverses):
  for (std::size_t P : Ps) {
    const auto blocks = make_synthetic_blocks(P);
    DeviceBuffer<float> d_p(P), d_g(P);
    cuda_rng_normal<float>(ctx, d_p.data(), P, 1, 0, 0, 0.0f, 0.1f);
    cuda_rng_normal<float>(ctx, d_g.data(), P, 2, 0, 0, 0.0f, 0.01f);

    GpuAdamOptimizer<float> adam(AdamConfig{}, P);
    adam.init(ctx, P);
    adam.step(ctx, d_p.data(), d_g.data(), P);

    GpuLambOptimizer<float> lamb(LambConfig{}, blocks, P);
    lamb.init(ctx, P);
    lamb.step(ctx, d_p.data(), d_g.data(), P);

    KfacConfig kcfg;
    kcfg.invert_every = 1;
    GpuKfacOptimizer<float> kfac(kcfg, blocks, P, &ctx);
    GpuKfacStats<float> kstats(ctx, blocks, P);
    // Seed SPD curvature blocks:
    for (std::size_t bi = 0; bi < blocks.size(); ++bi) {
      if (blocks[bi].kfac_type == ParamBlockType::Diagonal) {
        cuda_rng_uniform<float>(ctx, kstats.diag_ptr(bi), blocks[bi].size, 3, bi);
      } else {
        auto vA = kstats.dense_A_view(bi);
        auto vG = kstats.dense_G_view(bi);
        DeviceBuffer<float> rA(64 * vA.rows()), rG(64 * vG.rows());
        cuda_rng_normal<float>(ctx, rA.data(), rA.size(), 4, bi, 0, 0.0f, 0.2f);
        cuda_rng_normal<float>(ctx, rG.data(), rG.size(), 5, bi, 0, 0.0f, 0.2f);
        blas::syrk<float>(ctx, blas::Transpose::kTrans, vA.rows(), 64, 1.0f / 64.0f, rA.data(),
                          vA.rows(), 0.0f, vA.data(), vA.ld());
        blas::syrk<float>(ctx, blas::Transpose::kTrans, vG.rows(), 64, 2.0f / 64.0f, rG.data(),
                          vG.rows(), 0.0f, vG.data(), vG.ld());
      }
    }
    const auto kviews = kstats.views(1.0);
    kfac.step(ctx, d_p.data(), d_g.data(), kviews, 1024);
    ctx.synchronize();

    const int iters = 20;
    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i) adam.step(ctx, d_p.data(), d_g.data(), P);
    ctx.synchronize();
    const double adam_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() /
        iters;

    t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i) lamb.step(ctx, d_p.data(), d_g.data(), P);
    ctx.synchronize();
    const double lamb_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() /
        iters;

    // KFAC with FP64 factor inversion every step (`invert_every = 1`):
    t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < 10; ++i) kfac.step(ctx, d_p.data(), d_g.data(), kviews, 1024);
    ctx.synchronize();
    const double kfac_inv1_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() /
        10.0;

    // KFAC apply-only step (`invert_every = 5` steady step):
    KfacConfig kcfg5 = kcfg;
    kcfg5.invert_every = 100;
    GpuKfacOptimizer<float> kfac5(kcfg5, blocks, P, &ctx);
    kfac5.step(ctx, d_p.data(), d_g.data(), kviews, 1024);  // step 0 inverts
    ctx.synchronize();
    t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < 10; ++i) kfac5.step(ctx, d_p.data(), d_g.data(), kviews, 1024);
    ctx.synchronize();
    const double kfac_steady_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() /
        10.0;

    std::printf("  [P = %7zu] Adam: %5.2f ms | LAMB: %5.2f ms | KFAC (invert=1): %6.2f ms | KFAC (steady): %5.2f ms\n",
                P, adam_ms, lamb_ms, kfac_inv1_ms, kfac_steady_ms);
  }

  // 2. P-SPRING (`FP32` scores + FP64 EMA + FP64 `[B, B]` Cholesky + SMW gauge):
  ctx.set_matmul_precision(MatmulPrecision::kDefaultFp32);  // Strict IEEE FP32 cuBLAS assembly kernels
  for (std::size_t P : Ps) {
    const auto blocks = make_synthetic_blocks(P);
    for (std::size_t B : Bs) {
      SpringConfig scfg;
      GpuSpringOptimizer<float> sopt(scfg, blocks);

      DeviceBuffer<float> d_p(P), d_el(B);
      cuda_rng_normal<float>(ctx, d_p.data(), P, 10, 0, 0, 0.0f, 0.1f);
      cuda_rng_normal<float>(ctx, d_el.data(), B, 11, 0, 0, -75.0f, 0.2f);
      sopt.init(ctx, P, d_p.data());

      const std::size_t bp_bytes = B * P * sizeof(float);
      const auto [free_vram, tot_vram] = ctx.free_and_total_vram();
      (void)tot_vram;

      if (bp_bytes + (3ULL << 30) <= free_vram) {
        // Full single-matrix in-VRAM `step_inplace` (`0` extra `[B, P]` allocation!):
        DeviceBuffer<float> d_O(B * P);
        cuda_rng_normal<float>(ctx, d_O.data(), B * P, 12, 0, 0, 0.0f, 0.05f);
        sopt.step_inplace(ctx, d_p.data(), d_O.matrix_view(B, P), d_el.data());
        ctx.synchronize();

        const int iters = (B <= 1024) ? 5 : 3;
        double total_ms = 0.0;
        for (int it = 0; it < iters; ++it) {
          cuda_rng_normal<float>(ctx, d_O.data(), B * P, 12, static_cast<std::uint64_t>(it + 1), 0,
                                 0.0f, 0.05f);
          ctx.synchronize();
          const auto t0 = std::chrono::steady_clock::now();
          sopt.step_inplace(ctx, d_p.data(), d_O.matrix_view(B, P), d_el.data());
          ctx.synchronize();
          total_ms +=
              std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0)
                  .count();
        }
        const double avg_ms = total_ms / iters;
        const double gflops = (static_cast<double>(B) * static_cast<double>(B) *
                               static_cast<double>(P)) *
                              1.0e-9 / (avg_ms * 1.0e-3);
        std::printf("  [P-SPRING Dense  ] B=%4zu, P=%7zu (%5.2f GiB) | %7.2f ms/step (~%5.1f TFLOP/s syrk-eq)\n",
                    B, P, static_cast<double>(bp_bytes) / (1024.0 * 1024.0 * 1024.0), avg_ms,
                    gflops * 1.0e-3);
      } else {
        // `B * P * 4 > 24 GiB` (e.g. `B = 4096, P = 1.70M` = `25.94 GiB`): 2-shard VRAM slab!
        // Pre-populate one reusable `[B, shard_cols]` source buffer in VRAM (or fast D2D copy) so
        // we benchmark pure optimizer + `syrk` + FP64 Cholesky throughput rather than FP64 Box-Muller RNG!
        // Adaptive shard width so `2 * B * sc_adapt * 4` always fits inside currently free VRAM!
        const std::size_t max_sc_by_vram = std::max<std::size_t>(
            16384, (free_vram > (2ULL << 30) ? (free_vram - (2ULL << 30)) / 2 : (free_vram / 3)) /
                       std::max<std::size_t>(B * sizeof(float), 1));
        const std::size_t sc4 = std::min<std::size_t>((P + 3) / 4, max_sc_by_vram);
        DeviceBuffer<float> d_src_shard(B * sc4);
        cuda_rng_normal<float>(ctx, d_src_shard.data(), B * sc4, 99, 0, 0, 0.0f, 0.05f);
        ctx.synchronize();
        auto shard_gen = [&](CudaContext& c, std::size_t /*c0*/, std::size_t nc,
                             DeviceMatrixView<float> dst) {
          FERMINET_CUDA_CHECK(cudaMemcpyAsync(dst.data(), d_src_shard.data(), B * nc * sizeof(float),
                                              cudaMemcpyDeviceToDevice, c.stream()));
        };

        sopt.step_column_sharded(ctx, d_p.data(), B, P, shard_gen, d_el.data(), nullptr, sc4);
        ctx.synchronize();

        const auto t0 = std::chrono::steady_clock::now();
        sopt.step_column_sharded(ctx, d_p.data(), B, P, shard_gen, d_el.data(), nullptr, sc4);
        ctx.synchronize();
        const double ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        const double gflops = (static_cast<double>(B) * static_cast<double>(B) *
                               static_cast<double>(P)) *
                              1.0e-9 / (ms * 1.0e-3);
        std::printf("  [P-SPRING Sharded] B=%4zu, P=%7zu (%5.2f GiB > 24 GiB VRAM) | %7.2f ms/step (~%5.1f TFLOP/s syrk-eq)\n",
                    B, P, static_cast<double>(bp_bytes) / (1024.0 * 1024.0 * 1024.0), ms,
                    gflops * 1.0e-3);
      }
    }
  }
}

void test_progressive_adam_ekspring_gpu(CudaContext& ctx) {
  std::vector<ParamBlockMeta> blocks(2);
  blocks[0] = {"dense0", 0, 56, 6, 8, 1, true, 48, true, ParamBlockType::DenseKronecker, {6, 8}};
  blocks[1] = {"diag0", 56, 16, 16, 1, 1, false, 0, false, ParamBlockType::Diagonal, {16}};
  const std::size_t P = 72;
  const std::size_t B = 32;
  const std::size_t r = 12;

  core::PCG64 rng(777);
  std::vector<double> init_p(P), g_small(P), g_large(P), O_sub(r * P);
  rng.fill_normal(init_p.data(), P, 0.0, 0.2);
  rng.fill_normal(g_small.data(), P, 0.0, 0.002);
  for (std::size_t j = 0; j < P; ++j) {
    g_small[j] *= (j < 36 ? 1.0 : 0.05);
    g_large[j] = 500.0 * g_small[j];
  }
  rng.fill_normal(O_sub.data(), r * P, 0.0, 0.3);

  std::vector<double> X0(B * 6), dY0(B * 8), W0(6 * 8), dd1(B * 16);
  rng.fill_normal(X0.data(), X0.size(), 0.0, 0.5);
  rng.fill_normal(dY0.data(), dY0.size(), 0.0, 0.5);
  rng.fill_normal(W0.data(), W0.size(), 0.0, 0.3);
  rng.fill_normal(dd1.data(), dd1.size(), 0.0, 0.5);

  // Config JSON round-trip & CLI validation:
  {
    FermiNetConfig c = presets::make_atom("Be");
    c.apply_cli_override("optim.optimizer=adam_ekspring");
    c.apply_cli_override("optim.adam_ekspring.rho_0=0.15");
    c.apply_cli_override("optim.adam_ekspring.fs_scale=1.35");
    c.validate();
    const FermiNetConfig c2 = FermiNetConfig::from_json(c.to_json());
    c2.validate();
    REQUIRE_TRUE(c2.optim.optimizer == "adam_ekspring", "adam_ekspring JSON optimizer round-trip");
    REQUIRE_TRUE(std::abs(c2.optim.adam_ekspring.rho_0 - 0.15) < 1.0e-12, "rho_0 JSON round-trip");
    REQUIRE_TRUE(std::abs(c2.optim.adam_ekspring.fs_scale - 1.35) < 1.0e-12, "fs_scale JSON round-trip");
  }

  auto run_all = [&](auto tag) {
    using Scalar = decltype(tag);
    auto up = [&](const std::vector<double>& v) {
      DeviceBuffer<Scalar> buf;
      const auto vt = to_vec_T<Scalar>(v);
      buf.upload(vt.data(), vt.size(), ctx.stream());
      return buf;
    };

    auto dX0 = up(X0), ddY0 = up(dY0), dW0 = up(W0), ddd1 = up(dd1);
    auto dg_small = up(g_small);
    auto dg_large = up(g_large);
    auto dO = up(O_sub);

    GpuKfacStats<Scalar> kstats(ctx, blocks, P);
    cuda_linear_vjp_batched<Scalar>(ctx, dX0.matrix_view(B, 6), B, 1, dW0.matrix_view(6, 8),
                                    ddY0.matrix_view(B, 8), {}, {}, nullptr, false, false,
                                    kstats.dense_A_view(0), kstats.dense_G_view(0), true);
    kstats.accumulate_diagonal_from_scores(ctx, 1, ddd1.matrix_view(B, 16), true);
    const auto kinputs = kstats.views(1.0);

    FermiNetConfig fcfg = presets::make_atom("Be");
    fcfg.optim.optimizer = "adam_ekspring";
    fcfg.optim.lr = {0.05, 1.0, 100000.0};
    fcfg.optim.ekspring.subsample_size = r;
    fcfg.optim.ekspring.ring_slots = 1;
    fcfg.optim.ekspring.ekfac_max_trace_ratio = 0.0;
    fcfg.optim.ekspring.cov_update_every = 1;
    fcfg.optim.ekspring.eig_update_every = 1;
    fcfg.optim.ekspring.ekfac_mode = EkfacMode::TraceMatched;
    fcfg.optim.ekspring.use_pi_damping = true;
    fcfg.optim.ekspring.momentum_gain_mode = MomentumGainMode::UnitEma;
    fcfg.optim.ekspring.damping.mode = DampingMode::Adaptive;
    fcfg.optim.ekspring.damping.damping = 1.0e-3;
    fcfg.optim.ekspring.damping.damping_min = 5.0e-4;
    fcfg.optim.ekspring.damping.damping_decay = 0.0;
    fcfg.optim.ekspring.lr_damping_coscale = 0.0;
    fcfg.optim.ekspring.damping_noise_floor_scale = 0.0;
    fcfg.optim.ekspring.use_oos_trust_region = false;
    fcfg.optim.ekspring.norm_anneal = {1.0e-3, 1.0e-3, 10000};
    fcfg.sync_subconfigs();
    fcfg.validate();

    // 6a. Cold-start large gradient -> gate w_t stays low (< 0.15), step capped cleanly at sqrt(nc_max)
    auto dp_cold = up(init_p);
    GpuEkSpringOptimizer<Scalar> opt_cold(fcfg, blocks, P, &ctx, dp_cold.data());
    opt_cold.warmup_curvature(ctx, kinputs, true);
    OptimizerStepStats st_cold{};
    for (int s = 0; s < 30; ++s) {
      st_cold = opt_cold.step_progressive_adam(ctx, dp_cold.data(), dg_large.data(),
                                               dO.matrix_view(r, P), kinputs, B, -14.0, 50.0,
                                               fcfg.optim.adam_ekspring);
      REQUIRE_TRUE(!st_cold.nan_rolled_back && std::isfinite(st_cold.step_norm),
                   "adam_ekspring cold-start step non-finite");
      REQUIRE_TRUE(st_cold.step_norm <= std::sqrt(1.0e-3) * 1.001 + 1.0e-9,
                   "adam_ekspring cold-start exceeded sqrt(nc_max)");
    }
    REQUIRE_TRUE(st_cold.buffer_scale < 0.15,
                 "adam_ekspring progressive gate w_t should stay small in high-SNR cold start");

    // 6b. Late-stage small gradient -> gate w_t rises high (> 0.50), quadratic damping floor ramps
    //     smoothly from `damping_min` (5e-4) toward `adam_damping` (1e-3).
    FermiNetConfig late_fcfg = fcfg;
    late_fcfg.optim.ekspring.damping.damping = 5.0e-4;
    late_fcfg.optim.ekspring.damping.damping_min = 5.0e-4;
    auto dp_late = up(init_p);
    GpuEkSpringOptimizer<Scalar> opt_late(late_fcfg, blocks, P, &ctx, dp_late.data());
    opt_late.warmup_curvature(ctx, kinputs, true);
    OptimizerStepStats st_late{};
    for (int s = 0; s < 120; ++s) {
      st_late = opt_late.step_progressive_adam(ctx, dp_late.data(), dg_small.data(),
                                               dO.matrix_view(r, P), kinputs, B, -14.6, 0.05,
                                               late_fcfg.optim.adam_ekspring);
      REQUIRE_TRUE(!st_late.nan_rolled_back && std::isfinite(st_late.step_norm),
                   "adam_ekspring late-stage step non-finite");
    }
    REQUIRE_TRUE(st_late.buffer_scale > 0.50,
                 "adam_ekspring progressive gate w_t should activate in low-SNR late stage");
    REQUIRE_TRUE(st_late.damping > 6.5e-4 && st_late.damping <= 1.05e-3,
                 "adam_ekspring quadratic damping floor should ramp cleanly toward adam_damping");

    // 6c. State download/upload round-trip & NaN rollback guard
    const auto pst = opt_late.download_progressive_adam_state(ctx);
    REQUIRE_TRUE(pst.adam_step == 120 && pst.mu.size() == P && pst.nu.size() == P &&
                     pst.last_prog_w > 0.50 && pst.nat_fs_ratio_ema >= 0.0,
                 "adam_ekspring state download mismatch");
    const auto p_before_nan = download_as_f64(ctx, dp_late);
    std::vector<double> g_nan = g_small;
    g_nan[3] = std::numeric_limits<double>::quiet_NaN();
    auto dg_nan = up(g_nan);
    const auto st_nan = opt_late.step_progressive_adam(ctx, dp_late.data(), dg_nan.data(),
                                                       dO.matrix_view(r, P), kinputs, B, -14.6, 0.05,
                                                       fcfg.optim.adam_ekspring);
    REQUIRE_TRUE(st_nan.nan_rolled_back, "adam_ekspring failed to roll back NaN gradient");
    const auto p_after_nan = download_as_f64(ctx, dp_late);
    REQUIRE_TRUE(max_abs_diff(p_after_nan.data(), p_before_nan.data(), P) == 0.0,
                 "adam_ekspring modified params despite NaN rollback");

    // 6d. Exact multi-step parity with EK-SPRING v2 (`step_from_subsample`) when `q_max = 0`!
    FermiNetConfig ng_fcfg = fcfg;
    ng_fcfg.optim.ekspring.use_geodesic = false;
    AdamEkSpringConfig ng_cfg = fcfg.optim.adam_ekspring;
    ng_cfg.q_max = 0.0;
    ng_cfg.fs_scale = 1.0;
    ng_cfg.adam_damping = 0.0;
    auto dp_ng = up(init_p);
    auto dp_ek_ref = up(init_p);
    GpuEkSpringOptimizer<Scalar> opt_ng(ng_fcfg, blocks, P, &ctx, dp_ng.data());
    GpuEkSpringOptimizer<Scalar> opt_ek_ref(ng_fcfg, blocks, P, &ctx, dp_ek_ref.data());
    opt_ng.warmup_curvature(ctx, kinputs, true);
    opt_ek_ref.warmup_curvature(ctx, kinputs, true);
    for (int s = 0; s < 5; ++s) {
      const auto st_ng = opt_ng.step_progressive_adam(ctx, dp_ng.data(), dg_small.data(),
                                                      dO.matrix_view(r, P), kinputs, B, -14.6, 0.05,
                                                      ng_cfg);
      const auto st_ek = opt_ek_ref.step_from_subsample(ctx, dp_ek_ref.data(), dg_small.data(),
                                                        dO.matrix_view(r, P), kinputs, B, -14.6,
                                                        0.05);
      REQUIRE_TRUE(std::isfinite(st_ng.step_norm) && st_ng.buffer_scale == 0.0,
                   "adam_ekspring q_max=0 gate must remain 0");
      (void)st_ek;
    }
    const auto p_ng_out = download_as_f64(ctx, dp_ng);
    const auto p_ek_out = download_as_f64(ctx, dp_ek_ref);
    const double ng_tol = std::is_same_v<Scalar, double> ? 1.0e-12 : 1.0e-5;
    REQUIRE_TRUE(max_abs_diff(p_ng_out.data(), p_ek_out.data(), P) < ng_tol,
                 "adam_ekspring q_max=0 must match EK-SPRING v2 step_from_subsample exactly");

    // 6e. In-place `reusable_subsample_scores` bit-exact parity:
    {
      auto dp_copy = up(init_p);
      auto dp_reuse = up(init_p);
      auto dO_reuse = up(O_sub);
      GpuEkSpringOptimizer<Scalar> opt_copy(fcfg, blocks, P, &ctx, dp_copy.data());
      GpuEkSpringOptimizer<Scalar> opt_reuse(fcfg, blocks, P, &ctx, dp_reuse.data());
      opt_copy.warmup_curvature(ctx, kinputs, true);
      opt_reuse.warmup_curvature(ctx, kinputs, true);
      EkSpringStepHooks<Scalar> rhooks{};
      rhooks.reusable_subsample_scores = dO_reuse.matrix_view(r, P);
      opt_copy.step_progressive_adam(ctx, dp_copy.data(), dg_small.data(), dO.matrix_view(r, P),
                                     kinputs, B, -14.6, 0.05, fcfg.optim.adam_ekspring);
      opt_reuse.step_progressive_adam(ctx, dp_reuse.data(), dg_small.data(),
                                      dO_reuse.matrix_view(r, P), kinputs, B, -14.6, 0.05,
                                      fcfg.optim.adam_ekspring, false, 0, {}, rhooks);
      const auto p_c = download_as_f64(ctx, dp_copy);
      const auto p_r = download_as_f64(ctx, dp_reuse);
      REQUIRE_TRUE(max_abs_diff(p_c.data(), p_r.data(), P) == 0.0,
                   "adam_ekspring in-place reusable_subsample_scores must be bit-exact");
    }

    // 6f. Progressive geodesic acceleration (`hooks.sub_multi_fn`): activates cleanly at `w_t ~ 0`
    //     and populates `st.rnc.accel_scale > 0`.
    {
      FermiNetConfig geo_fcfg = fcfg;
      geo_fcfg.optim.ekspring.use_geodesic = true;
      geo_fcfg.optim.ekspring.geodesic_warmup_steps = 1;
      geo_fcfg.optim.ekspring.geodesic_guard.min_ess = 0.0;
      geo_fcfg.optim.ekspring.geodesic_guard.max_defect = 0.0;
      auto dp_geo = up(init_p);
      GpuEkSpringOptimizer<Scalar> opt_geo(geo_fcfg, blocks, P, &ctx, dp_geo.data());
      opt_geo.warmup_curvature(ctx, kinputs, true);
      // Simple quadratic log|psi(theta)|_i = 0.5 * c_i * ||theta||^2 so bilinear 2nd deriv != 0:
      EkSpringStepHooks<Scalar> ghooks{};
      ghooks.sub_multi_fn = [P, r](CudaContext& c, std::size_t npts,
                                   const Scalar* const* p_list, Scalar* const* lp_list) {
        std::vector<Scalar> hp(P), hlp(r);
        for (std::size_t k = 0; k < npts; ++k) {
          FERMINET_CUDA_CHECK(cudaMemcpyAsync(hp.data(), p_list[k], P * sizeof(Scalar),
                                              cudaMemcpyDeviceToHost, c.stream()));
          c.synchronize();
          double norm2 = 0.0;
          for (std::size_t j = 0; j < P; ++j) norm2 += static_cast<double>(hp[j]) * hp[j];
          for (std::size_t i = 0; i < r; ++i) {
            hlp[i] = static_cast<Scalar>(0.01 * static_cast<double>(i + 1) * norm2);
          }
          FERMINET_CUDA_CHECK(cudaMemcpyAsync(lp_list[k], hlp.data(), r * sizeof(Scalar),
                                              cudaMemcpyHostToDevice, c.stream()));
        }
      };
      // Step 0 seeds `d_velocity_`; step 1 runs geodesic acceleration at low `w_t` (`dg_large`):
      opt_geo.step_progressive_adam(ctx, dp_geo.data(), dg_large.data(), dO.matrix_view(r, P),
                                    kinputs, B, -14.0, 50.0, geo_fcfg.optim.adam_ekspring, false,
                                    0, {}, ghooks);
      const auto st_g1 = opt_geo.step_progressive_adam(
          ctx, dp_geo.data(), dg_large.data(), dO.matrix_view(r, P), kinputs, B, -14.0, 50.0,
          geo_fcfg.optim.adam_ekspring, false, 0, {}, ghooks);
      REQUIRE_TRUE(!st_g1.nan_rolled_back && std::isfinite(st_g1.step_norm),
                   "adam_ekspring geodesic step non-finite");
      REQUIRE_TRUE(st_g1.rnc.accel_scale > 0.5,
                   "adam_ekspring geodesic acceleration must activate cleanly when w_t is small");
    }
  };

  run_all(double(0));
  run_all(float(0));
  std::printf("  [Progressive Adam-EK-SPRING] cold/late auto-gating, damping ramp, FS matching, q_max=0 EK-SPRING v2 parity, state round-trip, NaN rollback (FP64 & FP32) OK\n");
}

// =============================================================================
// 7. Universal RNC-EK-SPRING v3 GPU Parity, Path 2A/2B, Eigh Fallback, Rollback & FP32 Stress
// =============================================================================

void test_ekspring_v3_gpu_parity(CudaContext& ctx) {
  std::vector<ParamBlockMeta> blocks(5);
  blocks[0] = {"rep_dense", 0, 56, 6, 8, 2, true, 48, true, ParamBlockType::RepeatedDenseKronecker, {6, 8}};
  blocks[1] = {"scale_shift", 56, 16, 16, 1, 2, false, 0, false, ParamBlockType::ScaleShiftDiagonal, {16}};
  blocks[2] = {"dense_nobias", 72, 96, 12, 8, 1, false, 0, true, ParamBlockType::DenseKronecker, {12, 8}};
  blocks[3] = {"qmc_env", 168, 72, 3, 12, 2, false, 0, false, ParamBlockType::QmcBlockedDense, {3, 3, 2, 4}};
  blocks[4] = {"jastrow_diag", 240, 10, 10, 1, 1, false, 0, false, ParamBlockType::Diagonal, {10}};
  const std::size_t P = 256;
  const std::size_t B = 64;
  const std::size_t r = 16;

  core::PCG64 rng(20261213);
  std::vector<double> init_p(P);
  rng.fill_normal(init_p.data(), P, 0.0, 0.12);
  const auto init_f32 = to_vec_T<float>(init_p);

  for (SolverType solver : {SolverType::Cholesky, SolverType::Eigh}) {
    EkSpringConfig cfg;  // Explicit Phase-1 v3 co-scaling single-step regression test
    cfg.ring_slots = 1;
    cfg.ekfac_max_trace_ratio = 0.0;
    cfg.damping.damping_min = 2.0e-5;
    cfg.damping.damping_delay = 10000.0;
    cfg.lr_damping_coscale = 0.60;
    if (solver == SolverType::Eigh) {
      // Also verify FloorKfac + pi + ResidualCompensated (d_ek = ek/mj) + DofBudget + Eigh CPU/GPU parity!
      cfg.ekfac_mode = EkfacMode::FloorKfac;
      cfg.use_pi_damping = true;
      cfg.momentum_gain_mode = MomentumGainMode::ResidualCompensated;
      cfg.damping.mode = DampingMode::DofBudget;
      cfg.lr_damping_coscale = 0.0;
    }
    cfg.lr = {0.05, 1.0, 100000.0};
    cfg.subsample_size = r;
    cfg.cov_update_every = 1;
    cfg.eig_update_every = 25;
    cfg.momentum = {0.92, 0.50, 3};
    cfg.solver = solver;
    cfg.use_oos_trust_region = true;
    cfg.use_geodesic = false;

    std::vector<double> p_cpu = init_p;
    EkSpringOptimizer opt_cpu(cfg, blocks, P, p_cpu.data());

    DeviceBuffer<double> d_p64_a, d_p64_b, d_p64_flip;
    d_p64_a.upload(init_p.data(), P, ctx.stream());
    d_p64_b.upload(init_p.data(), P, ctx.stream());
    d_p64_flip.upload(init_p.data(), P, ctx.stream());
    GpuEkSpringOptimizer<double> opt_gpu64_a(cfg, blocks, P, &ctx, d_p64_a.data());
    GpuEkSpringOptimizer<double> opt_gpu64_b(cfg, blocks, P, &ctx, d_p64_b.data());
    GpuEkSpringOptimizer<double> opt_gpu64_flip(cfg, blocks, P, &ctx, d_p64_flip.data());
    GpuKfacStats<double> stats64(ctx, blocks, P);

    DeviceBuffer<float> d_p32;
    d_p32.upload(init_f32.data(), P, ctx.stream());
    GpuEkSpringOptimizer<float> opt_gpu32(cfg, blocks, P, &ctx, d_p32.data());
    GpuKfacStats<float> stats32(ctx, blocks, P);

    // Jump Cholesky default co-scaling run into late-stage t=30000 (lam_base=6.25e-5, coscale=4^-0.9=0.287)
    // on steps 4..7, with 10x variance spike on steps 5..6!
    const double step_vars[8] = {0.23, 0.23, 0.23, 0.23, 0.23, 2.30, 2.30, 0.23};
    double lr_t30k_calm = 0.0;
    for (int step = 0; step < 8; ++step) {
      const bool late_o3_regime = (solver == SolverType::Cholesky && step >= 4);
      if (solver == SolverType::Cholesky && step == 4) {
        opt_cpu.state().step = 30000;
        opt_gpu64_a.set_step_count(30000);
        opt_gpu64_flip.set_step_count(30000);
        opt_gpu32.set_step_count(30000);
      }
      const std::size_t step_B = late_o3_regime ? 4096 : B;
      opt_cpu.estimator().begin_batch();
      stats64.zero_batch(ctx);
      stats32.zero_batch(ctx);

      core::Tensor<double> X0({B * 2, 6}, false), dY0({B * 2, 8}, false), W0({6, 8}, true);
      core::Tensor<double> X2({B, 12}, false), dY2({B, 8}, false), W2({12, 8}, true);
      core::Tensor<double> ae0({B * 2, 3}, false), du0({B * 2, 12}, false), Wq({3, 12}, true);
      core::Tensor<double> ae1({B * 2, 3}, false), du1({B * 2, 12}, false);
      core::Tensor<double> d_ss({B, 16}, false), d_jd({B, 10}, false);
      core::Tensor<double> O_sub({r, P}, false), O_oos({r, P}, false);
      std::vector<double> grad_step(P);

      rng.fill_normal(X0.data(), X0.size(), 0.0, 0.5);
      rng.fill_normal(dY0.data(), dY0.size(), 0.0, 0.3);
      rng.fill_normal(X2.data(), X2.size(), 0.0, 0.5);
      rng.fill_normal(dY2.data(), dY2.size(), 0.0, 0.3);
      rng.fill_normal(ae0.data(), ae0.size(), 0.0, 0.6);
      rng.fill_normal(du0.data(), du0.size(), 0.0, 0.2);
      rng.fill_normal(ae1.data(), ae1.size(), 0.0, 0.6);
      rng.fill_normal(du1.data(), du1.size(), 0.0, 0.2);
      rng.fill_normal(d_ss.data(), d_ss.size(), 0.0, 0.25);
      rng.fill_normal(d_jd.data(), d_jd.size(), 0.0, 0.25);
      rng.fill_normal(O_sub.data(), O_sub.size(), 0.0, 0.3);
      rng.fill_normal(O_oos.data(), O_oos.size(), 0.0, 0.3);
      rng.fill_normal(grad_step.data(), P, 0.0, (solver == SolverType::Cholesky && step == 6) ? 1.5 : 0.06);

      for (std::size_t b = 0; b < B; ++b) {
        opt_cpu.estimator().accumulate_dense(0, X0.matrix_view().row_slice(2 * b, 2), true,
                                             dY0.matrix_view().row_slice(2 * b, 2));
        opt_cpu.estimator().accumulate_diagonal(1, d_ss.matrix_view().row_ptr(b), nullptr, 16);
        opt_cpu.estimator().accumulate_dense(2, X2.matrix_view().row_slice(b, 1), false,
                                             dY2.matrix_view().row_slice(b, 1));
        opt_cpu.estimator().accumulate_qmc_blocked_dense(3, 0, ae0.matrix_view().row_slice(2 * b, 2),
                                                         du0.matrix_view().row_slice(2 * b, 2));
        opt_cpu.estimator().accumulate_qmc_blocked_dense(3, 1, ae1.matrix_view().row_slice(2 * b, 2),
                                                         du1.matrix_view().row_slice(2 * b, 2));
        opt_cpu.estimator().accumulate_diagonal(4, d_jd.matrix_view().row_ptr(b), nullptr, 10);
      }

      const auto st_cpu = opt_cpu.step_from_subsample(
          p_cpu.data(), grad_step.data(), O_sub.matrix_view(), {}, step_B, !late_o3_regime,
          -5.0, step_vars[step], nullptr, nullptr, nullptr, false, O_oos.matrix_view(), {});

      auto feed = [&](auto& gs, auto tag) {
        using S = decltype(tag);
        auto up = [&](const double* ptr, std::size_t sz) {
          DeviceBuffer<S> buf;
          const auto v = to_vec_T<S>(std::vector<double>(ptr, ptr + sz));
          buf.upload(v.data(), sz, ctx.stream());
          return buf;
        };
        auto dX0 = up(X0.data(), X0.size()), ddY0 = up(dY0.data(), dY0.size()), dW0 = up(W0.data(), W0.size());
        auto dX2 = up(X2.data(), X2.size()), ddY2 = up(dY2.data(), dY2.size()), dW2 = up(W2.data(), W2.size());
        auto dae0 = up(ae0.data(), ae0.size()), ddu0 = up(du0.data(), du0.size()), dWq = up(Wq.data(), Wq.size());
        auto dae1 = up(ae1.data(), ae1.size()), ddu1 = up(du1.data(), du1.size());
        auto ddss = up(d_ss.data(), d_ss.size()), ddjd = up(d_jd.data(), d_jd.size());
        cuda_linear_vjp_batched<S>(ctx, dX0.matrix_view(B * 2, 6), B, 2, dW0.matrix_view(6, 8),
                                   ddY0.matrix_view(B * 2, 8), {}, {}, nullptr, false, false,
                                   gs.dense_A_view(0), gs.dense_G_view(0), true);
        gs.accumulate_diagonal_from_scores(ctx, 1, ddss.matrix_view(B, 16), true);
        cuda_linear_vjp_batched<S>(ctx, dX2.matrix_view(B, 12), B, 1, dW2.matrix_view(12, 8),
                                   ddY2.matrix_view(B, 8), {}, {}, nullptr, false, false,
                                   gs.dense_A_view(2), gs.dense_G_view(2), false);
        cuda_linear_vjp_batched<S>(ctx, dae0.matrix_view(B * 2, 3), B, 2, dWq.matrix_view(3, 12),
                                   ddu0.matrix_view(B * 2, 12), {}, {}, nullptr, false, false,
                                   gs.qmc_atom_A_view(3, 0), gs.qmc_atom_G_view(3, 0), false);
        cuda_linear_vjp_batched<S>(ctx, dae1.matrix_view(B * 2, 3), B, 2, dWq.matrix_view(3, 12),
                                   ddu1.matrix_view(B * 2, 12), {}, {}, nullptr, false, false,
                                   gs.qmc_atom_A_view(3, 1), gs.qmc_atom_G_view(3, 1), false);
        gs.accumulate_diagonal_from_scores(ctx, 4, ddjd.matrix_view(B, 10), true);
      };
      feed(stats64, double(0));
      feed(stats32, float(0));

      DeviceBuffer<double> d_g64, d_Osub64, d_Osub64_b, d_Ooos64;
      d_g64.upload(grad_step.data(), P, ctx.stream());
      d_Osub64.upload(O_sub.data(), r * P, ctx.stream());
      d_Osub64_b.upload(O_sub.data(), r * P, ctx.stream());
      d_Ooos64.upload(O_oos.data(), r * P, ctx.stream());
      const std::vector<GpuKfacBlockInput<double>> empty_v64;
      const auto v64 = late_o3_regime ? empty_v64 : stats64.views(1.0);

      // Path 2A (packed slab):
      const auto st_a = opt_gpu64_a.step_from_subsample(
          ctx, d_p64_a.data(), d_g64.data(), d_Osub64.matrix_view(r, P), v64, step_B, -5.0,
          step_vars[step], false, d_Ooos64.matrix_view(r, P));

      // Path 2B (in-place reusable_subsample_scores -> exercises dense path, no explicit OOS):
      EkSpringConfig cfg_no_oos = cfg;
      cfg_no_oos.use_oos_trust_region = false;
      (void)cfg_no_oos;
      // Use Path 2B by passing empty OOS and reusable scores on a separate comparison below;
      // here also test sign-flip invariance on Path 2A at step 1!
      if (step == 1) {
        for (std::size_t bi = 0; bi < blocks.size(); ++bi) {
          opt_gpu64_flip.curvature().flip_eigenbasis_signs_for_test(ctx, bi, 0xF00DCAFEULL + bi);
        }
      }
      const auto st_flip = opt_gpu64_flip.step_from_subsample(
          ctx, d_p64_flip.data(), d_g64.data(), d_Osub64.matrix_view(r, P), v64, step_B, -5.0,
          step_vars[step], step == 1, d_Ooos64.matrix_view(r, P));

      // FP32 Path 2A:
      const auto g32 = to_vec_T<float>(grad_step);
      const auto Os32 = to_vec_T<float>(std::vector<double>(O_sub.data(), O_sub.data() + r * P));
      const auto Oo32 = to_vec_T<float>(std::vector<double>(O_oos.data(), O_oos.data() + r * P));
      DeviceBuffer<float> d_g32, d_Osub32, d_Ooos32;
      d_g32.upload(g32.data(), P, ctx.stream());
      d_Osub32.upload(Os32.data(), r * P, ctx.stream());
      d_Ooos32.upload(Oo32.data(), r * P, ctx.stream());
      const std::vector<GpuKfacBlockInput<float>> empty_v32;
      const auto v32 = late_o3_regime ? empty_v32 : stats32.views(1.0);
      const auto st_32 = opt_gpu32.step_from_subsample(
          ctx, d_p32.data(), d_g32.data(), d_Osub32.matrix_view(r, P), v32, step_B, -5.0,
          step_vars[step], false, d_Ooos32.matrix_view(r, P));

      if (solver == SolverType::Cholesky && step == 4) {
        const double expect_lam = 5.0e-4 * std::pow(4.0, -1.5);
        const double expect_lr = cfg.lr.eval(30000) * std::pow(4.0, -1.5 * 0.60);
        REQUIRE_TRUE(std::abs(st_cpu.damping - expect_lam) < 1.0e-12,
                     "v3 t=30k default damping exact (6.25e-5)");
        REQUIRE_TRUE(std::abs(st_cpu.learning_rate - expect_lr) < 1.0e-14,
                     "v3 t=30k default theta=0.60 co-scaled eff_lr exact");
        lr_t30k_calm = st_cpu.learning_rate;
      }
      if (solver == SolverType::Cholesky && step == 5) {
        const double expect_lam = 5.0e-4 * std::pow(1.0 + 30001.0 / 10000.0, -1.5);
        REQUIRE_TRUE(st_a.damping > 1.05 * expect_lam,
                     "v3 t=30k variance spike engages var_brake on GPU");
        REQUIRE_TRUE(st_a.learning_rate <= lr_t30k_calm,
                     "v3 t=30k variance spike must never raise co-scaled eff_lr on GPU");
      }
      if (solver == SolverType::Cholesky && step == 6) {
        const double cs_30002 = compute_lr_damping_coscale(cfg.damping, 30002, cfg.lr_damping_coscale);
        const double expect_nc = cfg.norm_anneal.eval(30002) * cs_30002 * cs_30002;
        REQUIRE_TRUE(st_cpu.trust_scale < 0.8 && st_a.trust_scale < 0.8,
                     "v3 t=30k outlier spike must trigger co-scaled trust-region clip on CPU & GPU");
        REQUIRE_TRUE(std::abs(st_a.norm_constraint - expect_nc) < 1.0e-15 &&
                         std::abs(st_a.trust_scale - st_cpu.trust_scale) < 1.0e-12 &&
                         std::abs(st_a.step_norm - std::sqrt(expect_nc)) < 1.0e-12,
                     "v3 t=30k co-scaled trust-region radius & CPU/GPU parity exact");
      }

      REQUIRE_TRUE(std::abs(st_a.damping - st_cpu.damping) < 1.0e-12, "v3 GPU/CPU damping parity");
      REQUIRE_TRUE(std::abs(st_a.learning_rate - st_cpu.learning_rate) < 1.0e-14,
                   "v3 GPU/CPU co-scaled eff_lr parity");
      REQUIRE_TRUE(std::abs(st_a.alpha - st_cpu.alpha) < 1.0e-12, "v3 GPU/CPU adaptive alpha parity");
      REQUIRE_TRUE(std::abs(st_a.step_norm - st_cpu.step_norm) < 1.0e-11, "v3 GPU/CPU step_norm parity");
      REQUIRE_TRUE(!st_32.nan_rolled_back && std::isfinite(st_32.step_norm), "v3 FP32 step finite");
      (void)st_flip;
    }

    const auto p64_a = download_as_f64(ctx, d_p64_a);
    const auto p64_flip = download_as_f64(ctx, d_p64_flip);
    const auto p32_out = download_as_f64(ctx, d_p32);
    const auto st64 = opt_gpu64_a.download_state(ctx);
    const double err_cpu_gpu64 = max_abs_diff(p_cpu.data(), p64_a.data(), P);
    const double err_flip = max_abs_diff(p64_a.data(), p64_flip.data(), P);
    const double err_fp32 = max_abs_diff(p_cpu.data(), p32_out.data(), P);
    const double err_deff = std::abs(st64.last_deff - opt_cpu.state().last_deff);
    const double err_dof = std::abs(st64.dof_damping - opt_cpu.state().dof_damping);
    std::printf("  [EK-SPRING v3 GPU (%s)] cpu_gpu64=%.3e | sign_flip=%.3e | fp32=%.3e | deff=%.3e | dof=%.3e\n",
                (solver == SolverType::Cholesky) ? "Chol" : "Eigh",
                err_cpu_gpu64, err_flip, err_fp32, err_deff, err_dof);
    REQUIRE_TRUE(err_cpu_gpu64 < 1.0e-11, "v3 GPU FP64 vs CPU param parity violated");
    REQUIRE_TRUE(err_flip < 1.0e-11, "v3 GPU sign-flip invariance violated");
    REQUIRE_TRUE(err_fp32 < 5.0e-4, "v3 GPU FP32 vs CPU param parity violated");
    REQUIRE_TRUE(err_deff < 1.0e-11 && err_dof < 1.0e-12, "v3 GPU/CPU last_deff & dof_damping parity");

    // Path 2A vs Path 2B (reusable_subsample_scores) exact parity & NaN rollback + state round-trip
    // (explicitly exercising FloorKfac + ResKacz + DofBudget so d_ek=ek/mj, dof_damping rollback
    // and legacy v2 init are all verified across Path 2A and Path 2B!):
    if (solver == SolverType::Cholesky) {
      EkSpringConfig c2 = cfg;
      c2.ekfac_mode = EkfacMode::FloorKfac;
      c2.use_pi_damping = true;
      c2.momentum_gain_mode = MomentumGainMode::ResidualCompensated;
      c2.damping.mode = DampingMode::DofBudget;
      c2.lr_damping_coscale = 0.0;
      c2.use_oos_trust_region = false;
      DeviceBuffer<double> d_pa, d_pb;
      d_pa.upload(init_p.data(), P, ctx.stream());
      d_pb.upload(init_p.data(), P, ctx.stream());
      GpuEkSpringOptimizer<double> oa(c2, blocks, P, &ctx, d_pa.data());
      GpuEkSpringOptimizer<double> ob(c2, blocks, P, &ctx, d_pb.data());
      core::Tensor<double> O_sub({r, P}, false);
      std::vector<double> grad_step(P);
      rng.fill_normal(O_sub.data(), O_sub.size(), 0.0, 0.25);
      rng.fill_normal(grad_step.data(), P, 0.0, 0.05);
      DeviceBuffer<double> d_g, d_O_a, d_O_b;
      d_g.upload(grad_step.data(), P, ctx.stream());
      const auto v64 = stats64.views(1.0);
      for (int s = 0; s < 3; ++s) {
        d_O_a.upload(O_sub.data(), r * P, ctx.stream());
        d_O_b.upload(O_sub.data(), r * P, ctx.stream());
        oa.step_from_subsample(ctx, d_pa.data(), d_g.data(), d_O_a.matrix_view(r, P), v64, B, -5.0, 1.0);
        EkSpringStepHooks<double> h2b;
        h2b.reusable_subsample_scores = d_O_b.matrix_view(r, P);
        ob.step_from_subsample(ctx, d_pb.data(), d_g.data(), d_O_b.matrix_view(r, P), v64, B, -5.0, 1.0,
                               false, {}, 0, {}, {}, h2b);
      }
      const auto pa_out = download_as_f64(ctx, d_pa);
      const auto pb_out = download_as_f64(ctx, d_pb);
      const auto sta = oa.download_state(ctx);
      const auto stb = ob.download_state(ctx);
      const double err_2a_2b = max_abs_diff(pa_out.data(), pb_out.data(), P);
      REQUIRE_TRUE(err_2a_2b < 1.0e-12 && std::abs(sta.last_deff - stb.last_deff) < 1.0e-12 &&
                       std::abs(sta.dof_damping - stb.dof_damping) < 1.0e-12,
                   "v3 Path 2A vs Path 2B parity violated");

      // NaN rollback restores last_deff_, dof_damping_, adaptive_var_, params bit-identically:
      const auto st_nan = oa.step_from_subsample(
          ctx, d_pa.data(), d_g.data(), d_O_a.matrix_view(r, P), v64, B,
          std::numeric_limits<double>::quiet_NaN(), 100.0);
      REQUIRE_TRUE(st_nan.nan_rolled_back, "v3 GPU NaN loss rollback must trigger");
      const auto sta_after = oa.download_state(ctx);
      REQUIRE_TRUE(sta_after.last_deff == sta.last_deff && sta_after.dof_damping == sta.dof_damping &&
                       sta_after.adaptive_var.ema_energy_var == sta.adaptive_var.ema_energy_var,
                   "v3 GPU NaN rollback must preserve last_deff, dof_damping, adaptive_var");

      // Upload/download round-trip (v3 state & legacy v2 state with -1.0 scalars):
      GpuEkSpringOptimizer<double> oc(c2, blocks, P, &ctx, d_pa.data());
      oc.upload_state(ctx, sta);
      const auto stc = oc.download_state(ctx);
      REQUIRE_TRUE(stc.last_deff == sta.last_deff && stc.dof_damping == sta.dof_damping,
                   "v3 GPU state upload/download round-trip mismatch");
      EkSpringState v2_like = sta;
      v2_like.last_deff = -1.0;
      v2_like.dof_damping = -1.0;
      oc.upload_state(ctx, v2_like);
      const auto st_res = oc.step_from_subsample(ctx, d_pa.data(), d_g.data(), d_O_a.matrix_view(r, P),
                                                 v64, B, -5.0, 1.0);
      REQUIRE_TRUE(!st_res.nan_rolled_back && std::isfinite(st_res.damping) &&
                       oc.download_state(ctx).dof_damping > 0.0,
                   "v3 GPU legacy v2 checkpoint restore must initialize cleanly");
    }
  }

  // FP32 extreme curvature stress (tiny 1e-14 and huge 1e4 scores -> finite, zero NaN):
  {
    EkSpringConfig c3;
    c3.subsample_size = r;
    c3.use_oos_trust_region = false;
    c3.use_geodesic = false;
    for (double scale : {1.0e-14, 1.0e4}) {
      DeviceBuffer<float> d_p, d_g, d_O;
      d_p.upload(init_f32.data(), P, ctx.stream());
      std::vector<float> hg(P, static_cast<float>(1.0e-3 * std::min(scale, 1.0)));
      std::vector<float> hO(r * P);
      for (std::size_t i = 0; i < r * P; ++i) {
        hO[i] = static_cast<float>(scale * std::sin(0.13 * static_cast<double>(i + 1)));
      }
      d_g.upload(hg.data(), P, ctx.stream());
      d_O.upload(hO.data(), r * P, ctx.stream());
      GpuEkSpringOptimizer<float> opt32(c3, blocks, P, &ctx, d_p.data());
      GpuKfacStats<float> st32(ctx, blocks, P);
      const auto kv32 = st32.views(1.0);
      for (int s = 0; s < 3; ++s) {
        const auto st = opt32.step_from_subsample(ctx, d_p.data(), d_g.data(), d_O.matrix_view(r, P),
                                                  kv32, B, -5.0, 1.0);
        REQUIRE_TRUE(!st.nan_rolled_back && std::isfinite(st.step_norm) && std::isfinite(st.damping),
                     "v3 FP32 extreme curvature stress must stay finite");
      }
    }
  }

  // Tier-0 Phase-2 GPU/CPU parity: P1a CappedTrace (incl. dim==1 jastrow_ee block!) + P1b GradEma +
  // scale_velocity + sign-flip + Path 2A vs Path 2B + FP32 safety:
  {
    std::vector<ParamBlockMeta> tblks = blocks;
    // Append a dim==1 Diagonal block mimicking `jastrow/ee_anti` (previously skipped by dim<=1 fallback!):
    ParamBlockMeta bj1;
    bj1.name = "jastrow/ee_anti";
    bj1.kfac_type = ParamBlockType::Diagonal;
    bj1.offset = P;
    bj1.size = 1;
    tblks.push_back(bj1);
    const std::size_t Pt = P + 1;

    EkSpringConfig tcfg;
    tcfg.ring_slots = 1;
    tcfg.subsample_size = r;
    tcfg.alpha = {0.50, AlphaScheduleMode::Fixed, 0.50, 0.0, 10000.0};
    tcfg.momentum = {0.90, 0.50, 2};
    tcfg.momentum_gain_mode = MomentumGainMode::GradEma;
    tcfg.ekfac_mode = EkfacMode::TraceMatched;
    tcfg.ekfac_max_trace_ratio = 2.5;
    tcfg.use_pi_damping = true;
    tcfg.damping = {1.0e-3, DampingMode::Adaptive, 1e-4, 100.0, 0.0, 10000.0, 1e-3, 0.95, 0.08};
    tcfg.lr_damping_coscale = 0.0;
    tcfg.cov_update_every = 1;
    tcfg.eig_update_every = 25;
    tcfg.use_geodesic = false;
    tcfg.use_oos_trust_region = false;
    tcfg.lr = {0.02, 0.0, 100000.0};

    std::vector<double> tp_init(Pt);
    rng.fill_normal(tp_init.data(), Pt, 0.0, 0.1);
    const auto tp_f32 = to_vec_T<float>(tp_init);

    std::vector<double> tp_cpu = tp_init;
    EkSpringOptimizer opt_c(tcfg, tblks, Pt, tp_cpu.data());
    DeviceBuffer<double> d_ta, d_tb, d_tf;
    d_ta.upload(tp_init.data(), Pt, ctx.stream());
    d_tb.upload(tp_init.data(), Pt, ctx.stream());
    d_tf.upload(tp_init.data(), Pt, ctx.stream());
    GpuEkSpringOptimizer<double> og_a(tcfg, tblks, Pt, &ctx, d_ta.data());
    GpuEkSpringOptimizer<double> og_b(tcfg, tblks, Pt, &ctx, d_tb.data());
    GpuEkSpringOptimizer<double> og_f(tcfg, tblks, Pt, &ctx, d_tf.data());
    DeviceBuffer<float> d_t32;
    d_t32.upload(tp_f32.data(), Pt, ctx.stream());
    GpuEkSpringOptimizer<float> og_32(tcfg, tblks, Pt, &ctx, d_t32.data());
    GpuKfacStats<double> ts64(ctx, tblks, Pt);
    GpuKfacStats<float> ts32(ctx, tblks, Pt);

    for (int s = 0; s < 5; ++s) {
      opt_c.estimator().begin_batch();
      ts64.zero_batch(ctx);
      ts32.zero_batch(ctx);
      core::Tensor<double> X0({B * 2, 6}, false), dY0({B * 2, 8}, false), W0({6, 8}, true);
      core::Tensor<double> X2({B, 12}, false), dY2({B, 8}, false), W2({12, 8}, true);
      core::Tensor<double> ae0({B * 2, 3}, false), du0({B * 2, 12}, false), Wq({3, 12}, true);
      core::Tensor<double> ae1({B * 2, 3}, false), du1({B * 2, 12}, false);
      core::Tensor<double> d_ss({B, 16}, false), d_jd({B, 10}, false), d_j1({B, 1}, false);
      core::Tensor<double> O_sub({r, Pt}, false);
      std::vector<double> g_s(Pt);
      rng.fill_normal(X0.data(), X0.size(), 0.0, 0.5);
      rng.fill_normal(dY0.data(), dY0.size(), 0.0, 0.3);
      rng.fill_normal(X2.data(), X2.size(), 0.0, 0.5);
      rng.fill_normal(dY2.data(), dY2.size(), 0.0, 0.3);
      rng.fill_normal(ae0.data(), ae0.size(), 0.0, 0.6);
      rng.fill_normal(du0.data(), du0.size(), 0.0, 0.2);
      rng.fill_normal(ae1.data(), ae1.size(), 0.0, 0.6);
      rng.fill_normal(du1.data(), du1.size(), 0.0, 0.2);
      rng.fill_normal(d_ss.data(), d_ss.size(), 0.0, 0.25);
      rng.fill_normal(d_jd.data(), d_jd.size(), 0.0, 0.25);
      // Huge uncentered score mean=25.0 on dim==1 jastrow block (kfac_diag ~ 625 vs centered ek ~ 0.04!):
      for (std::size_t b = 0; b < B; ++b) d_j1.data()[b] = 25.0 + 0.2 * rng.normal();
      rng.fill_normal(O_sub.data(), O_sub.size(), 0.0, 0.3);
      for (std::size_t i = 0; i < r; ++i) O_sub.matrix_view().row_ptr(i)[P] = 25.0 + 0.2 * rng.normal();
      rng.fill_normal(g_s.data(), Pt, 0.0, 0.05);

      for (std::size_t b = 0; b < B; ++b) {
        opt_c.estimator().accumulate_dense(0, X0.matrix_view().row_slice(2 * b, 2), true,
                                           dY0.matrix_view().row_slice(2 * b, 2));
        opt_c.estimator().accumulate_diagonal(1, d_ss.matrix_view().row_ptr(b), nullptr, 16);
        opt_c.estimator().accumulate_dense(2, X2.matrix_view().row_slice(b, 1), false,
                                           dY2.matrix_view().row_slice(b, 1));
        opt_c.estimator().accumulate_qmc_blocked_dense(3, 0, ae0.matrix_view().row_slice(2 * b, 2),
                                                       du0.matrix_view().row_slice(2 * b, 2));
        opt_c.estimator().accumulate_qmc_blocked_dense(3, 1, ae1.matrix_view().row_slice(2 * b, 2),
                                                       du1.matrix_view().row_slice(2 * b, 2));
        opt_c.estimator().accumulate_diagonal(4, d_jd.matrix_view().row_ptr(b), nullptr, 10);
        opt_c.estimator().accumulate_diagonal(5, d_j1.matrix_view().row_ptr(b), nullptr, 1);
      }

      auto feed_t = [&](auto& gs, auto tag) {
        using S = decltype(tag);
        auto up = [&](const double* ptr, std::size_t sz) {
          DeviceBuffer<S> buf;
          const auto v = to_vec_T<S>(std::vector<double>(ptr, ptr + sz));
          buf.upload(v.data(), sz, ctx.stream());
          return buf;
        };
        auto dX0 = up(X0.data(), X0.size()), ddY0 = up(dY0.data(), dY0.size()), dW0 = up(W0.data(), W0.size());
        auto dX2 = up(X2.data(), X2.size()), ddY2 = up(dY2.data(), dY2.size()), dW2 = up(W2.data(), W2.size());
        auto dae0 = up(ae0.data(), ae0.size()), ddu0 = up(du0.data(), du0.size()), dWq = up(Wq.data(), Wq.size());
        auto dae1 = up(ae1.data(), ae1.size()), ddu1 = up(du1.data(), du1.size());
        auto ddss = up(d_ss.data(), d_ss.size()), ddjd = up(d_jd.data(), d_jd.size()), ddj1 = up(d_j1.data(), d_j1.size());
        cuda_linear_vjp_batched<S>(ctx, dX0.matrix_view(B * 2, 6), B, 2, dW0.matrix_view(6, 8),
                                   ddY0.matrix_view(B * 2, 8), {}, {}, nullptr, false, false,
                                   gs.dense_A_view(0), gs.dense_G_view(0), true);
        gs.accumulate_diagonal_from_scores(ctx, 1, ddss.matrix_view(B, 16), true);
        cuda_linear_vjp_batched<S>(ctx, dX2.matrix_view(B, 12), B, 1, dW2.matrix_view(12, 8),
                                   ddY2.matrix_view(B, 8), {}, {}, nullptr, false, false,
                                   gs.dense_A_view(2), gs.dense_G_view(2), false);
        cuda_linear_vjp_batched<S>(ctx, dae0.matrix_view(B * 2, 3), B, 2, dWq.matrix_view(3, 12),
                                   ddu0.matrix_view(B * 2, 12), {}, {}, nullptr, false, false,
                                   gs.qmc_atom_A_view(3, 0), gs.qmc_atom_G_view(3, 0), false);
        cuda_linear_vjp_batched<S>(ctx, dae1.matrix_view(B * 2, 3), B, 2, dWq.matrix_view(3, 12),
                                   ddu1.matrix_view(B * 2, 12), {}, {}, nullptr, false, false,
                                   gs.qmc_atom_A_view(3, 1), gs.qmc_atom_G_view(3, 1), false);
        gs.accumulate_diagonal_from_scores(ctx, 4, ddjd.matrix_view(B, 10), true);
        gs.accumulate_diagonal_from_scores(ctx, 5, ddj1.matrix_view(B, 1), true);
      };
      feed_t(ts64, double(0));
      feed_t(ts32, float(0));

      if (s == 3) {
        opt_c.scale_velocity(0.5);
        og_a.scale_velocity(ctx, 0.5);
        og_b.scale_velocity(ctx, 0.5);
        og_f.scale_velocity(ctx, 0.5);
        og_32.scale_velocity(ctx, 0.5);
      }

      const auto sc_cpu = opt_c.step_from_subsample(tp_cpu.data(), g_s.data(), O_sub.matrix_view(),
                                                    {}, B, true, -5.0, 0.5);
      DeviceBuffer<double> dg64, dOa, dOb;
      dg64.upload(g_s.data(), Pt, ctx.stream());
      dOa.upload(O_sub.data(), r * Pt, ctx.stream());
      dOb.upload(O_sub.data(), r * Pt, ctx.stream());
      const auto tv64 = ts64.views(1.0);
      const auto sc_a = og_a.step_from_subsample(ctx, d_ta.data(), dg64.data(), dOa.matrix_view(r, Pt),
                                                 tv64, B, -5.0, 0.5);
      // Path 2B (reusable_subsample_scores -> exercises calibrate_ekfac_diag dim==1 path!):
      const auto sc_b = og_b.step_from_subsample(ctx, d_tb.data(), dg64.data(), dOb.matrix_view(r, Pt),
                                                 tv64, B, -5.0, 0.5, false, {}, 0, {}, {},
                                                 dOb.matrix_view(r, Pt));
      if (s == 1) {
        for (std::size_t bi = 0; bi < tblks.size(); ++bi) {
          og_f.curvature().flip_eigenbasis_signs_for_test(ctx, bi, 0x12345678ULL + bi);
        }
      }
      const auto sc_f = og_f.step_from_subsample(ctx, d_tf.data(), dg64.data(), dOa.matrix_view(r, Pt),
                                                 tv64, B, -5.0, 0.5, s == 1);

      const auto g32v = to_vec_T<float>(g_s);
      const auto O32v = to_vec_T<float>(std::vector<double>(O_sub.data(), O_sub.data() + r * Pt));
      DeviceBuffer<float> dg32, dO32;
      dg32.upload(g32v.data(), Pt, ctx.stream());
      dO32.upload(O32v.data(), r * Pt, ctx.stream());
      const auto sc_32 = og_32.step_from_subsample(ctx, d_t32.data(), dg32.data(), dO32.matrix_view(r, Pt),
                                                   ts32.views(1.0), B, -5.0, 0.5);
      REQUIRE_TRUE(std::abs(sc_a.step_norm - sc_cpu.step_norm) < 1e-11 &&
                       std::abs(sc_b.step_norm - sc_cpu.step_norm) < 1e-11 &&
                       !sc_32.nan_rolled_back && std::isfinite(sc_32.step_norm),
                   "Tier-0 CappedTrace(dim=1) + GradEma CPU/GPU Path 2A/2B step parity");
      (void)sc_f;
    }

    const auto ha = download_as_f64(ctx, d_ta);
    const auto hb = download_as_f64(ctx, d_tb);
    const auto hf = download_as_f64(ctx, d_tf);
    const auto h32 = download_as_f64(ctx, d_t32);
    const double e_2a = max_abs_diff(tp_cpu.data(), ha.data(), Pt);
    const double e_2b = max_abs_diff(tp_cpu.data(), hb.data(), Pt);
    const double e_fl = max_abs_diff(ha.data(), hf.data(), Pt);
    const double e_32 = max_abs_diff(tp_cpu.data(), h32.data(), Pt);
    const double j1_move = std::abs(ha[P] - tp_init[P]);
    std::printf("  [EK-SPRING Tier-0 GPU]  CappedTrace(dim1)+GradEma: 2A=%.3e | 2B=%.3e | flip=%.3e | fp32=%.3e | j1_move=%.3e\n",
                e_2a, e_2b, e_fl, e_32, j1_move);
    REQUIRE_TRUE(e_2a < 1e-11 && e_2b < 1e-11 && e_fl < 1e-13 && e_32 < 1e-4,
                 "Tier-0 CappedTrace + GradEma CPU/GPU/sign-flip/FP32 parity violated");
    REQUIRE_TRUE(j1_move > 1e-3, "CappedTrace dim==1 jastrow_ee parameter must move freely (not frozen!)");
    // Verify grad_ema round-trip upload/download:
    const auto st_dl = og_a.download_state(ctx);
    REQUIRE_TRUE(st_dl.grad_ema_initialized && st_dl.grad_ema.size() == Pt &&
                     max_abs_diff(st_dl.grad_ema.data(), opt_c.state().grad_ema.data(), Pt) < 1e-11,
                 "Tier-0 GPU/CPU grad_ema parity & download_state check");

    // -------------------------------------------------------------------------
    // Tier-1 GPU Parity: P1c BF16/FP64 Ring-EK-SPRING (K=4, wrap-around, non-mult-8 P=259)
    //                    + V2 Block Positive-Part James-Stein + Geodesic Guard
    // -------------------------------------------------------------------------
    EkSpringConfig r1_cfg = tcfg;
    r1_cfg.cov_warmup_steps = 0;
    r1_cfg.cov_update_every = 100;
    r1_cfg.eig_update_every = 100;
    r1_cfg.ring_slots = 4;
    r1_cfg.ring_decay = 0.85;
    r1_cfg.ring_reset_fs_norm = 10.0;
    r1_cfg.use_js_shrinkage = true;
    r1_cfg.js_ema_decay = 0.90;
    r1_cfg.js_min_weight = 0.15;
    r1_cfg.js_tau_int = 1.0;

    std::vector<double> rp_cpu = tp_init;
    DeviceBuffer<double> d_ra, d_rb, d_rf;
    d_ra.upload(tp_init.data(), Pt, ctx.stream());
    d_rb.upload(tp_init.data(), Pt, ctx.stream());
    d_rf.upload(tp_init.data(), Pt, ctx.stream());
    std::vector<float> rp_init32 = to_vec_T<float>(tp_init);
    DeviceBuffer<float> d_r32;
    d_r32.upload(rp_init32.data(), Pt, ctx.stream());

    EkSpringOptimizer rc_cpu(r1_cfg, tblks, Pt, rp_cpu.data());
    GpuEkSpringOptimizer<double> rg_a(r1_cfg, tblks, Pt, &ctx, d_ra.data());
    GpuEkSpringOptimizer<double> rg_b(r1_cfg, tblks, Pt, &ctx, d_rb.data());
    GpuEkSpringOptimizer<double> rg_f(r1_cfg, tblks, Pt, &ctx, d_rf.data());
    GpuEkSpringOptimizer<float> rg_32(r1_cfg, tblks, Pt, &ctx, d_r32.data());
    GpuKfacStats<double> rs64(ctx, tblks, Pt);
    GpuKfacStats<float> rs32(ctx, tblks, Pt);
    rs64.zero_batch(ctx);
    rs32.zero_batch(ctx);

    // Warm up curvature once so eigenbasis stays frozen across all 6 ring steps (tests L=1..4 & wrap!):
    {
      core::PCG64 rrng(20261216);
      core::Tensor<double> X0({B * 2, 6}, false), dY0({B * 2, 8}, false), W0({6, 8}, false);
      core::Tensor<double> X2({B, 12}, false), dY2({B, 8}, false), W2({12, 8}, false);
      core::Tensor<double> ae0({B * 2, 3}, false), du0({B * 2, 12}, false), Wq({3, 12}, false);
      core::Tensor<double> ae1({B * 2, 3}, false), du1({B * 2, 12}, false);
      core::Tensor<double> d_ss({B, 16}, false), d_jd({B, 10}, false), d_j1({B, 1}, false);
      rrng.fill_normal(X0.data(), X0.size(), 0.0, 0.5);
      rrng.fill_normal(dY0.data(), dY0.size(), 0.0, 0.3);
      rrng.fill_normal(W0.data(), W0.size(), 0.0, 0.2);
      rrng.fill_normal(X2.data(), X2.size(), 0.0, 0.5);
      rrng.fill_normal(dY2.data(), dY2.size(), 0.0, 0.3);
      rrng.fill_normal(W2.data(), W2.size(), 0.0, 0.2);
      rrng.fill_normal(ae0.data(), ae0.size(), 0.0, 0.4);
      rrng.fill_normal(du0.data(), du0.size(), 0.0, 0.3);
      rrng.fill_normal(ae1.data(), ae1.size(), 0.0, 0.4);
      rrng.fill_normal(du1.data(), du1.size(), 0.0, 0.3);
      rrng.fill_normal(Wq.data(), Wq.size(), 0.0, 0.2);
      rrng.fill_normal(d_ss.data(), d_ss.size(), 0.0, 0.4);
      rrng.fill_normal(d_jd.data(), d_jd.size(), 0.0, 0.4);
      for (std::size_t b = 0; b < B; ++b) d_j1(b, 0) = 15.0 + 0.05 * rrng.normal();

      rc_cpu.estimator().begin_batch();
      for (std::size_t b = 0; b < B; ++b) {
        rc_cpu.estimator().accumulate_dense(0, X0.matrix_view().row_slice(2 * b, 2), true,
                                            dY0.matrix_view().row_slice(2 * b, 2));
        rc_cpu.estimator().accumulate_diagonal(1, d_ss.matrix_view().row_ptr(b), nullptr, 16);
        rc_cpu.estimator().accumulate_dense(2, X2.matrix_view().row_slice(b, 1), false,
                                            dY2.matrix_view().row_slice(b, 1));
        rc_cpu.estimator().accumulate_qmc_blocked_dense(3, 0, ae0.matrix_view().row_slice(2 * b, 2),
                                                        du0.matrix_view().row_slice(2 * b, 2));
        rc_cpu.estimator().accumulate_qmc_blocked_dense(3, 1, ae1.matrix_view().row_slice(2 * b, 2),
                                                        du1.matrix_view().row_slice(2 * b, 2));
        rc_cpu.estimator().accumulate_diagonal(4, d_jd.matrix_view().row_ptr(b), nullptr, 10);
        rc_cpu.estimator().accumulate_diagonal(5, d_j1.matrix_view().row_ptr(b), nullptr, 1);
      }
      rc_cpu.warmup_curvature(B, true);

      auto feed_r = [&](auto& gs, auto tag) {
        using S = decltype(tag);
        auto up = [&](const double* ptr, std::size_t sz) {
          DeviceBuffer<S> buf;
          const auto v = to_vec_T<S>(std::vector<double>(ptr, ptr + sz));
          buf.upload(v.data(), sz, ctx.stream());
          return buf;
        };
        auto dX0 = up(X0.data(), X0.size()), ddY0 = up(dY0.data(), dY0.size()), dW0 = up(W0.data(), W0.size());
        auto dX2 = up(X2.data(), X2.size()), ddY2 = up(dY2.data(), dY2.size()), dW2 = up(W2.data(), W2.size());
        auto dae0 = up(ae0.data(), ae0.size()), ddu0 = up(du0.data(), du0.size()), dWq = up(Wq.data(), Wq.size());
        auto dae1 = up(ae1.data(), ae1.size()), ddu1 = up(du1.data(), du1.size());
        auto ddss = up(d_ss.data(), d_ss.size()), ddjd = up(d_jd.data(), d_jd.size()), ddj1 = up(d_j1.data(), d_j1.size());
        cuda_linear_vjp_batched<S>(ctx, dX0.matrix_view(B * 2, 6), B, 2, dW0.matrix_view(6, 8),
                                   ddY0.matrix_view(B * 2, 8), {}, {}, nullptr, false, false,
                                   gs.dense_A_view(0), gs.dense_G_view(0), true);
        gs.accumulate_diagonal_from_scores(ctx, 1, ddss.matrix_view(B, 16), true);
        cuda_linear_vjp_batched<S>(ctx, dX2.matrix_view(B, 12), B, 1, dW2.matrix_view(12, 8),
                                   ddY2.matrix_view(B, 8), {}, {}, nullptr, false, false,
                                   gs.dense_A_view(2), gs.dense_G_view(2), false);
        cuda_linear_vjp_batched<S>(ctx, dae0.matrix_view(B * 2, 3), B, 2, dWq.matrix_view(3, 12),
                                   ddu0.matrix_view(B * 2, 12), {}, {}, nullptr, false, false,
                                   gs.qmc_atom_A_view(3, 0), gs.qmc_atom_G_view(3, 0), false);
        cuda_linear_vjp_batched<S>(ctx, dae1.matrix_view(B * 2, 3), B, 2, dWq.matrix_view(3, 12),
                                   ddu1.matrix_view(B * 2, 12), {}, {}, nullptr, false, false,
                                   gs.qmc_atom_A_view(3, 1), gs.qmc_atom_G_view(3, 1), false);
        gs.accumulate_diagonal_from_scores(ctx, 4, ddjd.matrix_view(B, 10), true);
        gs.accumulate_diagonal_from_scores(ctx, 5, ddj1.matrix_view(B, 1), true);
      };
      feed_r(rs64, double(0));
      feed_r(rs32, float(0));
      const auto rv64 = rs64.views(1.0);
      const auto rv32 = rs32.views(1.0);
      rg_a.warmup_curvature(ctx, rv64, true);
      rg_b.warmup_curvature(ctx, rv64, true);
      rg_f.warmup_curvature(ctx, rv64, true);
      rg_32.warmup_curvature(ctx, rv32, true);
      for (std::size_t bi = 0; bi < tblks.size(); ++bi) {
        rg_f.curvature().flip_eigenbasis_signs_for_test(ctx, bi, 0xFACEB00CULL + bi);
      }

      // 6 steps wrapping K=4 (at step 4, ring overwrites slot 0!), plus SWA-style scale_velocity + flush at step 5:
      for (int s = 0; s < 6; ++s) {
        std::vector<double> g_s(Pt, 0.0);
        rrng.fill_normal(g_s.data(), Pt, 0.0, 0.12);
        // Inject coherent signal into block 2 to exercise mixed JS weights across blocks:
        for (std::size_t j = tblks[2].offset; j < tblks[2].offset + tblks[2].size; ++j) g_s[j] += 0.35;
        core::Tensor<double> O_sub({r, Pt}, false);
        rrng.fill_normal(O_sub.data(), O_sub.size(), 0.0, 0.35);

        if (s == 5) {
          rc_cpu.scale_velocity(0.5);
          rc_cpu.flush_ring();
          rg_a.scale_velocity(ctx, 0.5);
          rg_a.flush_ring();
          rg_b.scale_velocity(ctx, 0.5);
          rg_b.flush_ring();
          rg_f.scale_velocity(ctx, 0.5);
          rg_f.flush_ring();
          rg_32.scale_velocity(ctx, 0.5);
          rg_32.flush_ring();
        }

        const auto sr_cpu = rc_cpu.step_from_subsample(rp_cpu.data(), g_s.data(), O_sub.matrix_view(),
                                                       {}, B, false, -5.0, 0.8, nullptr, nullptr, nullptr, true);
        DeviceBuffer<double> dg64, dOa, dOb;
        dg64.upload(g_s.data(), Pt, ctx.stream());
        dOa.upload(O_sub.data(), r * Pt, ctx.stream());
        dOb.upload(O_sub.data(), r * Pt, ctx.stream());
        const auto sr_a = rg_a.step_from_subsample(ctx, d_ra.data(), dg64.data(), dOa.matrix_view(r, Pt),
                                                   {}, B, -5.0, 0.8, true);
        const auto sr_b = rg_b.step_from_subsample(ctx, d_rb.data(), dg64.data(), dOb.matrix_view(r, Pt),
                                                   {}, B, -5.0, 0.8, true, {}, 0, {}, {}, dOb.matrix_view(r, Pt));
        const auto sr_f = rg_f.step_from_subsample(ctx, d_rf.data(), dg64.data(), dOa.matrix_view(r, Pt),
                                                   {}, B, -5.0, 0.8, true);

        const auto g32v = to_vec_T<float>(g_s);
        const auto O32v = to_vec_T<float>(std::vector<double>(O_sub.data(), O_sub.data() + r * Pt));
        DeviceBuffer<float> dg32, dO32;
        dg32.upload(g32v.data(), Pt, ctx.stream());
        dO32.upload(O32v.data(), r * Pt, ctx.stream());
        const auto sr_32 = rg_32.step_from_subsample(ctx, d_r32.data(), dg32.data(), dO32.matrix_view(r, Pt),
                                                     {}, B, -5.0, 0.8, true);
        REQUIRE_TRUE(std::abs(sr_a.step_norm - sr_cpu.step_norm) < 1e-10 &&
                         std::abs(sr_b.step_norm - sr_cpu.step_norm) < 1e-10 &&
                         std::abs(sr_f.step_norm - sr_a.step_norm) < 1e-12 &&
                         !sr_32.nan_rolled_back && std::isfinite(sr_32.step_norm),
                     "Tier-1 P1c Ring(K=4)+V2 JS CPU/GPU Path 2A/2B/sign-flip/BF16 step parity");
      }

      const auto hra = download_as_f64(ctx, d_ra);
      const auto hrb = download_as_f64(ctx, d_rb);
      const auto hrf = download_as_f64(ctx, d_rf);
      const auto hr32 = download_as_f64(ctx, d_r32);
      const double re_2a = max_abs_diff(rp_cpu.data(), hra.data(), Pt);
      const double re_2b = max_abs_diff(rp_cpu.data(), hrb.data(), Pt);
      const double re_fl = max_abs_diff(hra.data(), hrf.data(), Pt);
      const double re_32 = max_abs_diff(rp_cpu.data(), hr32.data(), Pt);
      const double ref_move = max_abs_diff(rp_cpu.data(), tp_init.data(), Pt);
      const double rel_bf16 = re_32 / std::max(ref_move, 1e-12);
      std::printf("  [EK-SPRING Tier-1 GPU]  Ring(K=4,BF16)+JS(V2): 2A=%.3e | 2B=%.3e | flip=%.3e | bf16_rel=%.3e\n",
                  re_2a, re_2b, re_fl, rel_bf16);
      REQUIRE_TRUE(re_2a < 1e-10 && re_2b < 1e-10 && re_fl < 1e-12 && rel_bf16 < 2.0e-2,
                   "Tier-1 Ring(K=4,BF16)+JS(V2) CPU/GPU/sign-flip/BF16 parity violated");

      // Verify V2 grad_long_ema & js_var_factor download/upload round-trip:
      const auto rst_dl = rg_a.download_state(ctx);
      REQUIRE_TRUE(rst_dl.grad_long_ema.size() == Pt &&
                       std::abs(rst_dl.js_var_factor - rc_cpu.state().js_var_factor) < 1e-14 &&
                       max_abs_diff(rst_dl.grad_long_ema.data(), rc_cpu.state().grad_long_ema.data(), Pt) < 1e-11,
                   "Tier-1 GPU/CPU grad_long_ema & js_var_factor parity check");

      // Also verify P1c Ring(K=4) + Geodesic Guard executes cleanly in FP64 (Path 2A/2B) & FP32 BF16:
      EkSpringConfig rg_cfg = r1_cfg;
      rg_cfg.use_geodesic = true;
      rg_cfg.geodesic_warmup_steps = 2;
      rg_cfg.geodesic_guard.max_defect = 1.0e6;
      auto eval_quad_r = [&](CudaContext& c, const auto* d_p_in, auto* d_out) {
        using S = std::remove_const_t<std::remove_pointer_t<decltype(d_p_in)>>;
        std::vector<S> hp(Pt);
        FERMINET_CUDA_CHECK(cudaMemcpyAsync(hp.data(), d_p_in, Pt * sizeof(S),
                                            cudaMemcpyDeviceToHost, c.stream()));
        c.synchronize();
        double s1 = 0.0, s2 = 0.0;
        for (std::size_t j = 0; j < Pt; ++j) {
          const double x = static_cast<double>(hp[j]);
          s1 += (0.1 + 0.01 * static_cast<double>(j % 7)) * x;
          s2 += x * x;
        }
        std::vector<S> ho(r);
        for (std::size_t i = 0; i < r; ++i) {
          const double w = 0.4 + 0.05 * static_cast<double>(i);
          ho[i] = static_cast<S>(-50.0 + w * s1 + 0.03 * w * s2);
        }
        FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_out, ho.data(), r * sizeof(S),
                                            cudaMemcpyHostToDevice, c.stream()));
        c.synchronize();
      };
      DeviceBuffer<double> d_g64;
      d_g64.upload(tp_init.data(), Pt, ctx.stream());
      DeviceBuffer<float> d_g32;
      d_g32.upload(rp_init32.data(), Pt, ctx.stream());
      GpuEkSpringOptimizer<double> rgeo64(rg_cfg, tblks, Pt, &ctx, d_g64.data());
      GpuEkSpringOptimizer<float> rgeo32(rg_cfg, tblks, Pt, &ctx, d_g32.data());
      rgeo64.warmup_curvature(ctx, rv64, true);
      rgeo32.warmup_curvature(ctx, rv32, true);
      for (int s = 0; s < 4; ++s) {
        std::vector<double> g_s(Pt, 0.0);
        rrng.fill_normal(g_s.data(), Pt, 0.0, 0.1);
        core::Tensor<double> O_sub({r, Pt}, false);
        rrng.fill_normal(O_sub.data(), O_sub.size(), 0.0, 0.35);
        DeviceBuffer<double> dg64, dO64;
        dg64.upload(g_s.data(), Pt, ctx.stream());
        dO64.upload(O_sub.data(), r * Pt, ctx.stream());
        const auto s64 = rgeo64.step_from_subsample(
            ctx, d_g64.data(), dg64.data(), dO64.matrix_view(r, Pt), {}, B, -5.0, 0.8, true, {}, 0,
            {}, [&](CudaContext& c, const double* dp, double* dout) { eval_quad_r(c, dp, dout); });
        const auto g32v = to_vec_T<float>(g_s);
        const auto O32v = to_vec_T<float>(std::vector<double>(O_sub.data(), O_sub.data() + r * Pt));
        DeviceBuffer<float> dg32, dO32;
        dg32.upload(g32v.data(), Pt, ctx.stream());
        dO32.upload(O32v.data(), r * Pt, ctx.stream());
        const auto s32 = rgeo32.step_from_subsample(
            ctx, d_g32.data(), dg32.data(), dO32.matrix_view(r, Pt), {}, B, -5.0, 0.8, true, {}, 0,
            {}, [&](CudaContext& c, const float* dp, float* dout) { eval_quad_r(c, dp, dout); });
        REQUIRE_TRUE(!s64.nan_rolled_back && std::isfinite(s64.step_norm) &&
                         !s32.nan_rolled_back && std::isfinite(s32.step_norm),
                     "Tier-1 Ring(K=4) + Geodesic finite in FP64 and FP32 BF16");
      }
    }
  }
}

}  // namespace

int main() {
  if (device_count() <= 0) {
    std::fprintf(stderr, "No CUDA GPU visible!\n");
    return 1;
  }
  CudaContext ctx(0, 256ULL * 1024ULL * 1024ULL, MatmulPrecision::kPedanticFp32);
  std::printf("=== Running ferminet_cuda_opt test suite on GPU %d: %s (sm_%d%d, %.1f GiB) ===\n",
              ctx.device_id(), ctx.props().name.c_str(), ctx.props().major, ctx.props().minor,
              static_cast<double>(ctx.props().total_vram_bytes) / (1024.0 * 1024.0 * 1024.0));

  test_jax_golden_spring_gpu(ctx);
  std::printf("[PASS] 1. JAX float64 golden spring_step_update on GPU (FP64 < 1e-11, FP32 < 1e-5)\n");

  test_spring_multistep_and_wd_modes(ctx);
  std::printf("[PASS] 2. Multi-step GPU P-SPRING (all 4 WD modes, sharded, eigh, NaN rollback)\n");

  test_kfac_all_5_blocks_gpu(ctx);
  std::printf("[PASS] 3. Multi-step GPU KFAC across all 5 curvature block types (FP64 & FP32)\n");

  test_adam_and_lamb_gpu(ctx);
  std::printf("[PASS] 4. Multi-step GPU Adam & LAMB exact Optax parity (FP64 & FP32)\n");

  test_kspring_and_ekspring_v2_gpu(ctx);
  test_wide_ekspring_update(ctx);
  test_ekspring_v2_hooks_and_tc_parity(ctx);
  std::printf("[PASS] 5. Multi-step GPU K-SPRING & EK-SPRING v2 (EK_tm+pi+OOS+sign-flip+hooks+TC, FP64 & FP32)\n");

  test_progressive_adam_ekspring_gpu(ctx);
  std::printf("[PASS] 6. Universal Progressive FS-Matched Adam-EK-SPRING (auto-gating, damping ramp, EK-SPRING v2 parity, NaN rollback)\n");

  test_ekspring_v3_gpu_parity(ctx);
  std::printf("[PASS] 7. Universal RNC-EK-SPRING v3 GPU (CPU/GPU FP64 & FP32 parity, Path 2A/2B, Chol/Eigh, sign-flip, rollback, FP32 stress)\n");

  benchmark_rtx4090_optimizers(ctx);
  std::printf("=== ALL ferminet_cuda_opt TESTS PASSED (100%%) ===\n");
  return 0;
}
