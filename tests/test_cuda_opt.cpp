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
#include <stdexcept>
#include <string>
#include <thread>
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

#define REQUIRE_TRUE(cond, msg)                                              \
  do {                                                                       \
    if (!(cond)) {                                                           \
      std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, (msg)); \
      std::exit(1);                                                          \
    }                                                                        \
  } while (0)

double max_abs_diff(const double* a, const double* b, std::size_t n) {
  double m = 0.0;
  for (std::size_t i = 0; i < n; ++i) {
    const double d = std::abs(a[i] - b[i]);
    if (!std::isfinite(d))
      return std::numeric_limits<double>::infinity();
    if (d > m)
      m = d;
  }
  return m;
}

double max_rel_or_abs_diff(const double* a, const double* b, std::size_t n) {
  double scale = 1.0;
  for (std::size_t i = 0; i < n; ++i)
    scale = std::max(scale, std::abs(b[i]));
  return max_abs_diff(a, b, n) / scale;
}

template <typename T>
std::vector<T> to_vec_T(const std::vector<double>& src) {
  std::vector<T> out(src.size());
  for (std::size_t i = 0; i < src.size(); ++i)
    out[i] = static_cast<T>(src[i]);
  return out;
}

template <typename T>
std::vector<double> download_as_f64(CudaContext& ctx, const DeviceBuffer<T>& buf) {
  std::vector<T> tmp(buf.size());
  buf.download(tmp.data(), buf.size(), ctx.stream());
  ctx.synchronize();
  std::vector<double> out(tmp.size());
  for (std::size_t i = 0; i < tmp.size(); ++i)
    out[i] = static_cast<double>(tmp[i]);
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
      if (line.empty())
        continue;
      std::istringstream iss(line);
      std::string name;
      std::size_t off = 0, count = 0, ndim = 0;
      iss >> name >> off >> count >> ndim;
      std::vector<std::size_t> shape(ndim);
      for (std::size_t d = 0; d < ndim; ++d)
        iss >> shape[d];
      if (shape.empty())
        shape.push_back(count);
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
  for (std::size_t i = 0; i < O_bar0.size(); ++i)
    f_sum += O_bar0[i] * O_bar0[i];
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
            FERMINET_CUDA_CHECK(cudaMemcpy2DAsync(dst.data(), dst.ld() * sizeof(double), d_O64.data() + c0,
                                                  P * sizeof(double), nc * sizeof(double), B, cudaMemcpyDeviceToDevice,
                                                  c.stream()));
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
      const auto st_nan = restored.step_inplace(ctx, d_p64.data(), d_O_ok.matrix_view(B, P), d_nan_el.data());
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
                                      ddY0.matrix_view(B * 2, 8), {}, {}, nullptr, false, false, gstats.dense_A_view(0),
                                      gstats.dense_G_view(0), true);
      gstats.accumulate_diagonal_from_scores(ctx, 1, ddss.matrix_view(B, 16), true);
      cuda_linear_vjp_batched<Scalar>(ctx, dX2.matrix_view(B, 12), B, 1, dW2.matrix_view(12, 8), ddY2.matrix_view(B, 8),
                                      {}, {}, nullptr, false, false, gstats.dense_A_view(2), gstats.dense_G_view(2),
                                      false);
      cuda_linear_vjp_batched<Scalar>(ctx, dae0.matrix_view(B * 2, 3), B, 2, dWq.matrix_view(3, 12),
                                      ddu0.matrix_view(B * 2, 12), {}, {}, nullptr, false, false,
                                      gstats.qmc_atom_A_view(3, 0), gstats.qmc_atom_G_view(3, 0), false);
      cuda_linear_vjp_batched<Scalar>(ctx, dae1.matrix_view(B * 2, 3), B, 2, dWq.matrix_view(3, 12),
                                      ddu1.matrix_view(B * 2, 12), {}, {}, nullptr, false, false,
                                      gstats.qmc_atom_A_view(3, 1), gstats.qmc_atom_G_view(3, 1), false);
      gstats.accumulate_diagonal_from_scores(ctx, 4, ddjd.matrix_view(B, 10), true);
      const auto st = gopt.step(ctx, d_p.data(), dgrad.data(), gstats.views(1.0), B, -2.9, 0.05);
      const double scaled = st.precond_norm_sq * st.learning_rate * st.learning_rate;
      REQUIRE_TRUE(std::isfinite(scaled) && scaled > 0 && st.step_norm > 0, "KFAC norms");
      REQUIRE_TRUE(std::abs(st.trust_scale - std::min(1.0, std::sqrt(kcfg.norm_constraint / scaled))) < 1.e-12,
                   "KFAC clipping statistic");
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
    for (double v : g)
      sq += v * v;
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

  std::printf("  [Multi-Step Adam/LAMB]  Adam(FP64=%.3e, FP32=%.3e) | LAMB(FP64=%.3e, FP32=%.3e)\n", adam_err64,
              adam_err32, lamb_err64, lamb_err32);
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

    ks_cpu.step_from_subsample(p_ks_cpu.data(), grad_step.data(), O_sub.matrix_view(), {}, B, true, -2.9, 0.08);
    ek_cpu.step_from_subsample(p_ek_cpu.data(), grad_step.data(), O_sub.matrix_view(), {}, B, true, -2.9, 0.08, nullptr,
                               nullptr, nullptr, false, O_oos.matrix_view(), {});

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
                                      ddY0.matrix_view(B * 2, 8), {}, {}, nullptr, false, false, gstats.dense_A_view(0),
                                      gstats.dense_G_view(0), true);
      gstats.accumulate_diagonal_from_scores(ctx, 1, ddss.matrix_view(B, 16), true);
      cuda_linear_vjp_batched<Scalar>(ctx, dX2.matrix_view(B, 12), B, 1, dW2.matrix_view(12, 8), ddY2.matrix_view(B, 8),
                                      {}, {}, nullptr, false, false, gstats.dense_A_view(2), gstats.dense_G_view(2),
                                      false);
      cuda_linear_vjp_batched<Scalar>(ctx, dae0.matrix_view(B * 2, 3), B, 2, dWq.matrix_view(3, 12),
                                      ddu0.matrix_view(B * 2, 12), {}, {}, nullptr, false, false,
                                      gstats.qmc_atom_A_view(3, 0), gstats.qmc_atom_G_view(3, 0), false);
      cuda_linear_vjp_batched<Scalar>(ctx, dae1.matrix_view(B * 2, 3), B, 2, dWq.matrix_view(3, 12),
                                      ddu1.matrix_view(B * 2, 12), {}, {}, nullptr, false, false,
                                      gstats.qmc_atom_A_view(3, 1), gstats.qmc_atom_G_view(3, 1), false);
      gstats.accumulate_diagonal_from_scores(ctx, 4, ddjd.matrix_view(B, 10), true);
    };
    feed_stats(ks_stats64, double(0));
    feed_stats(ks_stats32, float(0));

    DeviceBuffer<double> d_g64, d_Osub64, d_Ooos64;
    d_g64.upload(grad_step.data(), P, ctx.stream());
    d_Osub64.upload(O_sub.data(), r * P, ctx.stream());
    d_Ooos64.upload(O_oos.data(), r * P, ctx.stream());
    const auto v64 = ks_stats64.views(1.0);
    ks_gpu64.step_from_subsample(ctx, d_pks64.data(), d_g64.data(), d_Osub64.matrix_view(r, P), v64, B, -2.9, 0.08);
    ek_gpu64.step_from_subsample(ctx, d_pek64.data(), d_g64.data(), d_Osub64.matrix_view(r, P), v64, B, -2.9, 0.08,
                                 false, d_Ooos64.matrix_view(r, P));
    if (step == 1) {
      for (std::size_t bi = 0; bi < blocks.size(); ++bi) {
        ek_gpu64_flip.curvature().flip_eigenbasis_signs_for_test(ctx, bi, 0xFACEULL + bi);
      }
    }
    ek_gpu64_flip.step_from_subsample(ctx, d_pek64_flip.data(), d_g64.data(), d_Osub64.matrix_view(r, P), v64, B, -2.9,
                                      0.08, false, d_Ooos64.matrix_view(r, P));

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
          if (alias_oos)
            oos = input.row_slice(1, r - 1);
          if (reuse) {
            optimizer.step_from_subsample(ctx, params.data(), d_g64.data(), input, v64, B, -2.9, 0.08, false, oos, 0,
                                          {}, {}, input);
          } else {
            optimizer.step_from_subsample(ctx, params.data(), d_g64.data(), input, v64, B, -2.9, 0.08, false, oos);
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
    ks_gpu32.step_from_subsample(ctx, d_pks32.data(), d_g32.data(), d_Osub32.matrix_view(r, P), v32, B, -2.9, 0.08);
    ek_gpu32.step_from_subsample(ctx, d_pek32.data(), d_g32.data(), d_Osub32.matrix_view(r, P), v32, B, -2.9, 0.08,
                                 false, d_Ooos32.matrix_view(r, P));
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
  REQUIRE_TRUE(
      before.plan_uploads == 1 && after.plan_uploads == before.plan_uploads && after.refreshes == before.refreshes + 1,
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
  std::printf("  [EKFAC plan] uploads=%zu refreshes=%zu batched=%zu fallback=%zu status=%zu\n", after.plan_uploads,
              after.refreshes, after.batched_matrices, after.fallback_matrices, after.status_downloads);
  auto clone = curvature.clone(ctx);
  clone.update_eigenbases(ctx);
  REQUIRE_TRUE(clone.eigenbasis_stats().plan_uploads == 1 && clone.eigenbasis_stats().refreshes == 1,
               "Cloned EKFAC must bind the cloned factor storage");

  // Reinitialize with a smaller, rank-deficient block. The scalar A factor
  // bypasses cuSOLVER, while G has three zero eigenvalues.
  clone.init(ctx, {{"zero", 0, 3, 1, 3, 1, false, 0, true, ParamBlockType::DenseKronecker, {1, 3}}}, 3);
  clone.update_eigenbases(ctx);
  DeviceBuffer<double> diag(3);
  clone.extract_kfac_diag(ctx, diag.data());
  REQUIRE_TRUE(download_as_f64(ctx, diag) == std::vector<double>(3, 0.0),
               "Reinitialized EKFAC should not use old eigenvalues");
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12060)
  REQUIRE_TRUE(clone.eigenbasis_stats().batched_matrices == 1 && clone.eigenbasis_stats().fallback_matrices == 1,
               "The degenerate 3x3 factor should fall back to FP64 syevd");
#endif

  const double ks_err64 = max_abs_diff(out_ks64.data(), p_ks_cpu.data(), P);
  const double ks_err32 = max_abs_diff(out_ks32.data(), p_ks_cpu.data(), P);
  const double ek_err64 = max_abs_diff(out_ek64.data(), p_ek_cpu.data(), P);
  const double ek_flip_err = max_abs_diff(out_ek64.data(), out_ek64_flip.data(), P);
  const double ek_err32 = max_abs_diff(out_ek32.data(), p_ek_cpu.data(), P);

  std::printf(
      "  [K-SPRING & EK-SPRING v2] K-SPRING(FP64=%.3e, FP32=%.3e) | EK-SPRING v2(FP64=%.3e, FP32=%.3e, "
      "sign_flip=%.3e)\n",
      ks_err64, ks_err32, ek_err64, ek_err32, ek_flip_err);
  REQUIRE_TRUE(ks_err64 < 1.0e-11, "GPU FP64 K-SPRING error >= 1e-11");
  REQUIRE_TRUE(ks_err32 < 1.0e-4, "GPU FP32 K-SPRING error >= 1e-4");
  REQUIRE_TRUE(ek_err64 < 1.0e-11, "GPU FP64 EK-SPRING v2 error >= 1e-11");
  REQUIRE_TRUE(ek_flip_err < 1.0e-13, "GPU EK-SPRING v2 +/-1 eigenvector sign-flip invariance violated");
  REQUIRE_TRUE(ek_err32 < 1.0e-4, "GPU FP32 EK-SPRING v2 error >= 1e-4");

  ek_gpu64.reset_velocity(ctx);
  const auto ek_st_reset = ek_gpu64.download_state(ctx);
  double max_vel_after_reset = 0.0;
  for (double v : ek_st_reset.velocity)
    max_vel_after_reset = std::max(max_vel_after_reset, std::abs(v));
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
    for (std::size_t i = 0; i < r * P; ++i)
      O_f[i] = static_cast<float>(0.15 * std::sin(0.13 * i));
    DeviceBuffer<float> d_gf, d_Of;
    d_gf.upload(g_f.data(), P, ctx.stream());
    d_Of.upload(O_f.data(), r * P, ctx.stream());
    const auto v32_final = ks_stats32.views(1.0);

    // Quadratic synthetic log_psi callback on GPU (with a 100x nodal spike on walker 0 in OOS):
    auto make_quad_cb = [&](std::size_t n_w, bool inject_outlier) {
      return [n_w, P, inject_outlier](CudaContext& c, const float* d_p, float* d_out) {
        std::vector<float> hp(P), ho(n_w, 0.0f);
        FERMINET_CUDA_CHECK(cudaMemcpyAsync(hp.data(), d_p, P * sizeof(float), cudaMemcpyDeviceToHost, c.stream()));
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
        if (inject_outlier && n_w > 0)
          ho[0] = static_cast<float>(-80.0 + 500.0 * s1);
        FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_out, ho.data(), n_w * sizeof(float), cudaMemcpyHostToDevice, c.stream()));
      };
    };
    auto oos_cb = make_quad_cb(32, true);
    auto sub_cb = make_quad_cb(r, false);

    // Step 0 + Step 1 (geodesic active & forced rejected on step 1):
    opt_rej.step_from_subsample(ctx, d_p_rej.data(), d_gf.data(), d_Of.matrix_view(r, P), v32_final, B, -2.9, 0.08,
                                false, {}, 32, oos_cb, sub_cb);
    opt_nogeo.step_from_subsample(ctx, d_p_nogeo.data(), d_gf.data(), d_Of.matrix_view(r, P), v32_final, B, -2.9, 0.08,
                                  false, {}, 32, oos_cb, {});
    const auto st_rej = opt_rej.step_from_subsample(ctx, d_p_rej.data(), d_gf.data(), d_Of.matrix_view(r, P), v32_final,
                                                    B, -2.9, 0.08, false, {}, 32, oos_cb, sub_cb);
    const auto st_nogeo = opt_nogeo.step_from_subsample(ctx, d_p_nogeo.data(), d_gf.data(), d_Of.matrix_view(r, P),
                                                        v32_final, B, -2.9, 0.08, false, {}, 32, oos_cb, {});

    REQUIRE_TRUE(std::isfinite(st_rej.oos_fs_norm), "GPU FP32 OOS FD norm must be finite");
    REQUIRE_TRUE(std::abs(st_rej.rnc.step_fraction - 1.0) < 1.0e-12,
                 "GPU binary geodesic rejection keeps step_fraction=1");
    REQUIRE_TRUE(std::abs(st_rej.rnc.accel_scale) < 1.0e-12, "GPU binary geodesic rejection zeroes accel_scale");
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
      std::printf("  [EK-SPRING v2 OOS FD]  oos_fs_norm spike=%.4e clean=%.4e (ratio %.3f)\n", st_spk.oos_fs_norm,
                  st_cln.oos_fs_norm, st_spk.oos_fs_norm / std::max(st_cln.oos_fs_norm, 1.0e-300));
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
    for (auto& value : host)
      value = static_cast<float>(rng.uniform(low, high));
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
  cfg.subsample_size = r;
  GpuEkSpringOptimizer<T> optimizer(cfg, blocks, P, &ctx, params.data());
  const auto all_scores = scores.matrix_view(r + r_oos, P);
  optimizer.step_from_subsample(ctx, params.data(), grad.data(), all_scores.row_slice(0, r), stats, 4096, -2.0, 0.5,
                                false, all_scores.row_slice(r, r_oos));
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
  std::printf("  [Wide EK-SPRING score matrix] FP32 parameter update relative L2 = %.3e\n", relative_error);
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
      blas::syrk<double>(ctx, blas::Transpose::kTrans, 65, 64, 1.0 / 64.0, rA.data(), 65, 0.0, vA.data(), vA.ld());
      blas::syrk<double>(ctx, blas::Transpose::kTrans, 64, 64, 1.0 / 64.0, rG.data(), 64, 0.0, vG.data(), vG.ld());
      cuda_rng_uniform<double>(ctx, kstats.diag_ptr(1), 32, 703, 0);
    }
    const auto kv = kstats.views(1.0);

    DeviceBuffer<double> d_g, d_O;
    d_g.upload(h_grad.data(), P, ctx.stream());
    d_O.upload(h_O.data(), r * P, ctx.stream());

    // Exact quadratic synthetic log_psi evaluator:
    auto eval_quad = [P](CudaContext& c, const double* d_p, double* d_out, std::size_t nw) {
      std::vector<double> hp(P), ho(nw, 0.0);
      FERMINET_CUDA_CHECK(cudaMemcpyAsync(hp.data(), d_p, P * sizeof(double), cudaMemcpyDeviceToHost, c.stream()));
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
      FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_out, ho.data(), nw * sizeof(double), cudaMemcpyHostToDevice, c.stream()));
      c.synchronize();
    };

    EkSpringConfig cfg;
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
      for (std::size_t e = 0; e < n_evals; ++e)
        eval_quad(c, dps[e], douts[e], nw_oos);
    };
    auto sub_multi = [&](CudaContext& c, std::size_t n_evals, const double* const* dps, double* const* douts) {
      ++sub_multi_calls;
      for (std::size_t e = 0; e < n_evals; ++e)
        eval_quad(c, dps[e], douts[e], r);
    };

    DeviceBuffer<double> d_lp0(r);
    for (int step = 0; step < 3; ++step) {
      opt_ref.step_from_subsample(ctx, d_p_ref.data(), d_g.data(), d_O.matrix_view(r, P), kv, 64, -10.0, 0.1, false, {},
                                  nw_oos, oos_single,
                                  [&](CudaContext& c, const double* dp, double* dout) { eval_quad(c, dp, dout, r); });
      // Precompute baseline `log|psi(theta_0)|` once on `d_p_hook` and wire batched multi hooks:
      eval_quad(ctx, d_p_hook.data(), d_lp0.data(), r);
      EkSpringStepHooks<double> hooks;
      hooks.d_log_abs_sub0 = d_lp0.data();
      hooks.oos_multi_fn = oos_multi;
      hooks.sub_multi_fn = sub_multi;
      opt_hook.step_from_subsample(ctx, d_p_hook.data(), d_g.data(), d_O.matrix_view(r, P), kv, 64, -10.0, 0.1, false,
                                   {}, nw_oos, oos_single, sub_single, hooks);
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
    const auto st_nan = opt_nan.step_from_subsample(ctx, d_p_nan.data(), d_g.data(), d_O.matrix_view(r, P), kv, 64,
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
      const auto st =
          opt_m.step_from_subsample(ctx, d_pm.data(), d_g.data(), d_O.matrix_view(r, P), kv, 64, -10.0, 0.1);
      REQUIRE_TRUE(!st.nan_rolled_back && std::isfinite(st.step_norm), "EKFAC Raw/FloorKfac finite");
    }

    std::printf("  [EK-SPRING v2 Hooks/RB] hook_err=%.3e (sub_calls=%d, oos_m=%d, sub_m=%d) | nan_rb_err=%.3e\n",
                hook_err, sub_single_calls, oos_multi_calls, sub_multi_calls, rb_err);
  }

  // Part B: Realistic NodusFormer-sized block (`d_a=257, d_g=256`, `r=128`, `P=131840`)
  //         verifying exact Tensor-Core parity (Ozaki-II INT8 / DMMA in FP64, 3x-FP16 + 2x-FP16 in FP32)
  //         against forced-cuBLAS reference (`FERMINET_OZAKI_FP64=0`, `FERMINET_FP16X3_KRON=0`,
  //         `FERMINET_FP16X2_GRAM=0`)!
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
      blas::syrk<double>(ctx, blas::Transpose::kTrans, 257, 512, 1.0 / 512.0, rA.data(), 257, 0.0, vA.data(), vA.ld());
      blas::syrk<double>(ctx, blas::Transpose::kTrans, 256, 512, 1.0 / 512.0, rG.data(), 256, 0.0, vG.data(), vG.ld());
      // Mirror exact same stats to FP32:
      std::vector<double> hA(257 * 257), hG(256 * 256);
      FERMINET_CUDA_CHECK(cudaMemcpyAsync(hA.data(), vA.data(), hA.size() * 8, cudaMemcpyDeviceToHost, ctx.stream()));
      FERMINET_CUDA_CHECK(cudaMemcpyAsync(hG.data(), vG.data(), hG.size() * 8, cudaMemcpyDeviceToHost, ctx.stream()));
      ctx.synchronize();
      const auto fA = to_vec_T<float>(hA), fG = to_vec_T<float>(hG);
      FERMINET_CUDA_CHECK(cudaMemcpyAsync(ks32.dense_A_view(bi).data(), fA.data(), fA.size() * 4,
                                          cudaMemcpyHostToDevice, ctx.stream()));
      FERMINET_CUDA_CHECK(cudaMemcpyAsync(ks32.dense_G_view(bi).data(), fG.data(), fG.size() * 4,
                                          cudaMemcpyHostToDevice, ctx.stream()));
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
      opt64_ref.step_from_subsample(ctx, d_p64_ref.data(), d_g64.data(), d_O64.matrix_view(r, P), kv64, 512, -20.0,
                                    0.2);
    }
    const auto out64_ref = download_as_f64(ctx, d_p64_ref);

    // 2) Accelerated FP64 (Ozaki-II INT8 TC on non-DMMA / DMMA on A100/H100):
    ::unsetenv("FERMINET_OZAKI_FP64");
    DeviceBuffer<double> d_p64_tc;
    d_p64_tc.upload(h_init64.data(), P, ctx.stream());
    GpuEkSpringOptimizer<double> opt64_tc(cfg, blocks, P, &ctx, d_p64_tc.data());
    for (int s = 0; s < 2; ++s) {
      opt64_tc.step_from_subsample(ctx, d_p64_tc.data(), d_g64.data(), d_O64.matrix_view(r, P), kv64, 512, -20.0, 0.2);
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
      opt32_ref.step_from_subsample(ctx, d_p32_ref.data(), d_g32.data(), d_O32.matrix_view(r, P), kv32, 512, -20.0,
                                    0.2);
    }
    const auto out32_ref = download_as_f64(ctx, d_p32_ref);
    ::unsetenv("FERMINET_FP16X3_KRON");
    ::unsetenv("FERMINET_FP16X2_GRAM");
    GpuEkSpringOptimizer<float> opt32_tc(cfg, blocks, P, &ctx, d_p32_tc.data());
    for (int s = 0; s < 2; ++s) {
      opt32_tc.step_from_subsample(ctx, d_p32_tc.data(), d_g32.data(), d_O32.matrix_view(r, P), kv32, 512, -20.0, 0.2);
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
        "  [EK-SPRING v2 TC 257x256 r=128] FP64 TC(rel=%.3e, abs=%.3e) | FP32 TC vs F32(rel=%.3e, abs=%.3e) | vs "
        "F64(rel=%.3e, abs=%.3e)\n",
        fp64_tc_rel, fp64_tc_abs, fp32_tc_vs_f32_rel, fp32_tc_vs_f32_abs, fp32_tc_vs_f64_rel, fp32_tc_vs_f64_abs);
    REQUIRE_TRUE(fp64_tc_rel < 1.0e-12 && fp64_tc_abs < 1.0e-12, "EK-SPRING v2 FP64 Tensor-Core parity >= 1e-12");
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
          for (std::size_t i = 0; i < n; ++i)
            dot += Q[i * n + prev] * Q[i * n + c];
          for (std::size_t i = 0; i < n; ++i)
            Q[i * n + c] -= dot * Q[i * n + prev];
        }
        double nrm = 0.0;
        for (std::size_t i = 0; i < n; ++i)
          nrm += Q[i * n + c] * Q[i * n + c];
        const double inv = 1.0 / std::sqrt(std::max(nrm, 1.0e-30));
        for (std::size_t i = 0; i < n; ++i)
          Q[i * n + c] *= inv;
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
          for (std::size_t c = 0; c < n; ++c)
            s += Q[i * n + c] * eigs[c] * Q[j * n + c];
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
    FERMINET_CUDA_CHECK(cudaMemcpyAsync(ks64.dense_A_view(0).data(), hA64_eq.data(), hA64_eq.size() * sizeof(double),
                                        cudaMemcpyHostToDevice, ctx.stream()));
    FERMINET_CUDA_CHECK(cudaMemcpyAsync(ks64.dense_G_view(0).data(), hG64_eq.data(), hG64_eq.size() * sizeof(double),
                                        cudaMemcpyHostToDevice, ctx.stream()));
    FERMINET_CUDA_CHECK(cudaMemcpyAsync(ks32.dense_A_view(0).data(), hA32.data(), hA32.size() * sizeof(float),
                                        cudaMemcpyHostToDevice, ctx.stream()));
    FERMINET_CUDA_CHECK(cudaMemcpyAsync(ks32.dense_G_view(0).data(), hG32.data(), hG32.size() * sizeof(float),
                                        cudaMemcpyHostToDevice, ctx.stream()));
    std::vector<float> hD32(64);
    for (std::size_t i = 0; i < 64; ++i)
      hD32[i] = static_cast<float>(std::pow(10.0, -9.0 * i / 63.0));
    std::vector<double> hD64(hD32.begin(), hD32.end());
    FERMINET_CUDA_CHECK(
        cudaMemcpyAsync(ks64.diag_ptr(1), hD64.data(), 64 * sizeof(double), cudaMemcpyHostToDevice, ctx.stream()));
    FERMINET_CUDA_CHECK(
        cudaMemcpyAsync(ks32.diag_ptr(1), hD32.data(), 64 * sizeof(float), cudaMemcpyHostToDevice, ctx.stream()));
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
      opt64.step_from_subsample(ctx, d_p64.data(), d_g64.data(), d_O64.matrix_view(r, P), kv64, 512, -10.0, 0.1);
      opt32.step_from_subsample(ctx, d_p32.data(), d_g32.data(), d_O32.matrix_view(r, P), kv32, 512, -10.0, 0.1);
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
    std::printf("  [EK-SPRING v2 IllCond 1e9] FP32 vs FP64: dtheta_rel=%.3e | ema_rel=%.3e\n", dtheta_rel, ema_rel);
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
  std::printf("\n=== RTX 4090 VRAM-Resident Optimizer Benchmarks (%s) ===\n", ctx.props().name.c_str());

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
        blas::syrk<float>(ctx, blas::Transpose::kTrans, vA.rows(), 64, 1.0f / 64.0f, rA.data(), vA.rows(), 0.0f,
                          vA.data(), vA.ld());
        blas::syrk<float>(ctx, blas::Transpose::kTrans, vG.rows(), 64, 2.0f / 64.0f, rG.data(), vG.rows(), 0.0f,
                          vG.data(), vG.ld());
      }
    }
    const auto kviews = kstats.views(1.0);
    kfac.step(ctx, d_p.data(), d_g.data(), kviews, 1024);
    ctx.synchronize();

    const int iters = 20;
    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i)
      adam.step(ctx, d_p.data(), d_g.data(), P);
    ctx.synchronize();
    const double adam_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / iters;

    t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i)
      lamb.step(ctx, d_p.data(), d_g.data(), P);
    ctx.synchronize();
    const double lamb_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / iters;

    // KFAC with FP64 factor inversion every step (`invert_every = 1`):
    t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < 10; ++i)
      kfac.step(ctx, d_p.data(), d_g.data(), kviews, 1024);
    ctx.synchronize();
    const double kfac_inv1_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / 10.0;

    // KFAC apply-only step (`invert_every = 5` steady step):
    KfacConfig kcfg5 = kcfg;
    kcfg5.invert_every = 100;
    GpuKfacOptimizer<float> kfac5(kcfg5, blocks, P, &ctx);
    kfac5.step(ctx, d_p.data(), d_g.data(), kviews, 1024);  // step 0 inverts
    ctx.synchronize();
    t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < 10; ++i)
      kfac5.step(ctx, d_p.data(), d_g.data(), kviews, 1024);
    ctx.synchronize();
    const double kfac_steady_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / 10.0;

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
          cuda_rng_normal<float>(ctx, d_O.data(), B * P, 12, static_cast<std::uint64_t>(it + 1), 0, 0.0f, 0.05f);
          ctx.synchronize();
          const auto t0 = std::chrono::steady_clock::now();
          sopt.step_inplace(ctx, d_p.data(), d_O.matrix_view(B, P), d_el.data());
          ctx.synchronize();
          total_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        }
        const double avg_ms = total_ms / iters;
        const double gflops =
            (static_cast<double>(B) * static_cast<double>(B) * static_cast<double>(P)) * 1.0e-9 / (avg_ms * 1.0e-3);
        std::printf("  [P-SPRING Dense  ] B=%4zu, P=%7zu (%5.2f GiB) | %7.2f ms/step (~%5.1f TFLOP/s syrk-eq)\n", B, P,
                    static_cast<double>(bp_bytes) / (1024.0 * 1024.0 * 1024.0), avg_ms, gflops * 1.0e-3);
      } else {
        // `B * P * 4 > 24 GiB` (e.g. `B = 4096, P = 1.70M` = `25.94 GiB`): 2-shard VRAM slab!
        // Pre-populate one reusable `[B, shard_cols]` source buffer in VRAM (or fast D2D copy) so
        // we benchmark pure optimizer + `syrk` + FP64 Cholesky throughput rather than FP64 Box-Muller RNG!
        // Adaptive shard width so `2 * B * sc_adapt * 4` always fits inside currently free VRAM!
        const std::size_t max_sc_by_vram =
            std::max<std::size_t>(16384, (free_vram > (2ULL << 30) ? (free_vram - (2ULL << 30)) / 2 : (free_vram / 3)) /
                                             std::max<std::size_t>(B * sizeof(float), 1));
        const std::size_t sc4 = std::min<std::size_t>((P + 3) / 4, max_sc_by_vram);
        DeviceBuffer<float> d_src_shard(B * sc4);
        cuda_rng_normal<float>(ctx, d_src_shard.data(), B * sc4, 99, 0, 0, 0.0f, 0.05f);
        ctx.synchronize();
        auto shard_gen = [&](CudaContext& c, std::size_t /*c0*/, std::size_t nc, DeviceMatrixView<float> dst) {
          FERMINET_CUDA_CHECK(cudaMemcpyAsync(dst.data(), d_src_shard.data(), B * nc * sizeof(float),
                                              cudaMemcpyDeviceToDevice, c.stream()));
        };

        sopt.step_column_sharded(ctx, d_p.data(), B, P, shard_gen, d_el.data(), nullptr, sc4);
        ctx.synchronize();

        const auto t0 = std::chrono::steady_clock::now();
        sopt.step_column_sharded(ctx, d_p.data(), B, P, shard_gen, d_el.data(), nullptr, sc4);
        ctx.synchronize();
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        const double gflops =
            (static_cast<double>(B) * static_cast<double>(B) * static_cast<double>(P)) * 1.0e-9 / (ms * 1.0e-3);
        std::printf(
            "  [P-SPRING Sharded] B=%4zu, P=%7zu (%5.2f GiB > 24 GiB VRAM) | %7.2f ms/step (~%5.1f TFLOP/s syrk-eq)\n",
            B, P, static_cast<double>(bp_bytes) / (1024.0 * 1024.0 * 1024.0), ms, gflops * 1.0e-3);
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
    cuda_linear_vjp_batched<Scalar>(ctx, dX0.matrix_view(B, 6), B, 1, dW0.matrix_view(6, 8), ddY0.matrix_view(B, 8), {},
                                    {}, nullptr, false, false, kstats.dense_A_view(0), kstats.dense_G_view(0), true);
    kstats.accumulate_diagonal_from_scores(ctx, 1, ddd1.matrix_view(B, 16), true);
    const auto kinputs = kstats.views(1.0);

    FermiNetConfig fcfg = presets::make_atom("Be");
    fcfg.optim.optimizer = "adam_ekspring";
    fcfg.optim.lr = {0.05, 1.0, 100000.0};
    fcfg.optim.ekspring.subsample_size = r;
    fcfg.optim.ekspring.cov_update_every = 1;
    fcfg.optim.ekspring.eig_update_every = 1;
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
      st_cold = opt_cold.step_progressive_adam(ctx, dp_cold.data(), dg_large.data(), dO.matrix_view(r, P), kinputs, B,
                                               -14.0, 50.0, fcfg.optim.adam_ekspring);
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
      st_late = opt_late.step_progressive_adam(ctx, dp_late.data(), dg_small.data(), dO.matrix_view(r, P), kinputs, B,
                                               -14.6, 0.05, late_fcfg.optim.adam_ekspring);
      REQUIRE_TRUE(!st_late.nan_rolled_back && std::isfinite(st_late.step_norm),
                   "adam_ekspring late-stage step non-finite");
    }
    REQUIRE_TRUE(st_late.buffer_scale > 0.50,
                 "adam_ekspring progressive gate w_t should activate in low-SNR late stage");
    REQUIRE_TRUE(st_late.damping > 6.5e-4 && st_late.damping <= 1.05e-3,
                 "adam_ekspring quadratic damping floor should ramp cleanly toward adam_damping");

    // 6c. State download/upload round-trip & NaN rollback guard
    const auto pst = opt_late.download_progressive_adam_state(ctx);
    REQUIRE_TRUE(pst.adam_step == 120 && pst.mu.size() == P && pst.nu.size() == P && pst.last_prog_w > 0.50 &&
                     pst.nat_fs_ratio_ema >= 0.0,
                 "adam_ekspring state download mismatch");
    const auto p_before_nan = download_as_f64(ctx, dp_late);
    std::vector<double> g_nan = g_small;
    g_nan[3] = std::numeric_limits<double>::quiet_NaN();
    auto dg_nan = up(g_nan);
    const auto st_nan = opt_late.step_progressive_adam(ctx, dp_late.data(), dg_nan.data(), dO.matrix_view(r, P),
                                                       kinputs, B, -14.6, 0.05, fcfg.optim.adam_ekspring);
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
      const auto st_ng = opt_ng.step_progressive_adam(ctx, dp_ng.data(), dg_small.data(), dO.matrix_view(r, P), kinputs,
                                                      B, -14.6, 0.05, ng_cfg);
      const auto st_ek = opt_ek_ref.step_from_subsample(ctx, dp_ek_ref.data(), dg_small.data(), dO.matrix_view(r, P),
                                                        kinputs, B, -14.6, 0.05);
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
      opt_copy.step_progressive_adam(ctx, dp_copy.data(), dg_small.data(), dO.matrix_view(r, P), kinputs, B, -14.6,
                                     0.05, fcfg.optim.adam_ekspring);
      opt_reuse.step_progressive_adam(ctx, dp_reuse.data(), dg_small.data(), dO_reuse.matrix_view(r, P), kinputs, B,
                                      -14.6, 0.05, fcfg.optim.adam_ekspring, false, 0, {}, rhooks);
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
      ghooks.sub_multi_fn = [P, r](CudaContext& c, std::size_t npts, const Scalar* const* p_list,
                                   Scalar* const* lp_list) {
        std::vector<Scalar> hp(P), hlp(r);
        for (std::size_t k = 0; k < npts; ++k) {
          FERMINET_CUDA_CHECK(
              cudaMemcpyAsync(hp.data(), p_list[k], P * sizeof(Scalar), cudaMemcpyDeviceToHost, c.stream()));
          c.synchronize();
          double norm2 = 0.0;
          for (std::size_t j = 0; j < P; ++j)
            norm2 += static_cast<double>(hp[j]) * hp[j];
          for (std::size_t i = 0; i < r; ++i) {
            hlp[i] = static_cast<Scalar>(0.01 * static_cast<double>(i + 1) * norm2);
          }
          FERMINET_CUDA_CHECK(
              cudaMemcpyAsync(lp_list[k], hlp.data(), r * sizeof(Scalar), cudaMemcpyHostToDevice, c.stream()));
        }
      };
      // Step 0 seeds `d_velocity_`; step 1 runs geodesic acceleration at low `w_t` (`dg_large`):
      opt_geo.step_progressive_adam(ctx, dp_geo.data(), dg_large.data(), dO.matrix_view(r, P), kinputs, B, -14.0, 50.0,
                                    geo_fcfg.optim.adam_ekspring, false, 0, {}, ghooks);
      const auto st_g1 =
          opt_geo.step_progressive_adam(ctx, dp_geo.data(), dg_large.data(), dO.matrix_view(r, P), kinputs, B, -14.0,
                                        50.0, geo_fcfg.optim.adam_ekspring, false, 0, {}, ghooks);
      REQUIRE_TRUE(!st_g1.nan_rolled_back && std::isfinite(st_g1.step_norm), "adam_ekspring geodesic step non-finite");
      REQUIRE_TRUE(st_g1.rnc.accel_scale > 0.5,
                   "adam_ekspring geodesic acceleration must activate cleanly when w_t is small");
    }
  };

  run_all(double(0));
  run_all(float(0));
  std::printf(
      "  [Progressive Adam-EK-SPRING] cold/late auto-gating, damping ramp, FS matching, q_max=0 EK-SPRING v2 parity, "
      "state round-trip, NaN rollback (FP64 & FP32) OK\n");
}

// =============================================================================
// Test 7: O1 (`center_diag`) & O2 (`EkfacMode::CenteredShrink`) GPU vs CPU Parity
//         across KFAC + EK-SPRING Path 2A (slab-fused) & Path 2B (OOS / non-slab)
// =============================================================================

void test_centered_diag_and_centered_shrink_gpu(CudaContext& ctx) {
  std::vector<ParamBlockMeta> blocks(5);
  blocks[0] = {"rep_dense", 0, 56, 6, 8, 2, true, 48, true, ParamBlockType::RepeatedDenseKronecker, {6, 8}};
  blocks[1] = {"scale_shift", 56, 16, 16, 1, 2, false, 0, false, ParamBlockType::ScaleShiftDiagonal, {16}};
  blocks[2] = {"dense_nobias", 72, 96, 12, 8, 1, false, 0, true, ParamBlockType::DenseKronecker, {12, 8}};
  blocks[3] = {"qmc_env", 168, 72, 3, 12, 2, false, 0, false, ParamBlockType::QmcBlockedDense, {3, 3, 2, 4}};
  blocks[4] = {"jastrow_diag", 240, 10, 10, 1, 1, false, 0, false, ParamBlockType::Diagonal, {10}};
  const std::size_t P = 256;
  const std::size_t B = 32;
  const std::size_t r = 12;

  core::PCG64 rng(20261215ULL);
  std::vector<double> init_p(P);
  rng.fill_normal(init_p.data(), P, 0.0, 0.2);

  // Pre-generate 3 multi-step batches with strongly non-zero-mean diagonal scores:
  struct BatchData {
    core::Tensor<double> X0, dY0, W0, X2, dY2, W2, ae0, du0, Wq, ae1, du1, d_ss, d_jd, O_sub, O_oos;
    std::vector<double> grad, ss_mean, jd_mean;
  };
  std::vector<BatchData> batches(3);
  for (int s = 0; s < 3; ++s) {
    auto& bd = batches[s];
    bd.X0.resize({B * 2, 6}, false);
    bd.dY0.resize({B * 2, 8}, false);
    bd.W0.resize({6, 8}, true);
    bd.X2.resize({B, 12}, false);
    bd.dY2.resize({B, 8}, false);
    bd.W2.resize({12, 8}, true);
    bd.ae0.resize({B * 2, 3}, false);
    bd.du0.resize({B * 2, 12}, false);
    bd.Wq.resize({3, 12}, true);
    bd.ae1.resize({B * 2, 3}, false);
    bd.du1.resize({B * 2, 12}, false);
    bd.d_ss.resize({B, 16}, false);
    bd.d_jd.resize({B, 10}, false);
    bd.O_sub.resize({r, P}, false);
    bd.O_oos.resize({r, P}, false);
    bd.grad.resize(P);
    rng.fill_normal(bd.X0.data(), bd.X0.size(), 0.2, 0.5);
    rng.fill_normal(bd.dY0.data(), bd.dY0.size(), 0.1, 0.3);
    rng.fill_normal(bd.X2.data(), bd.X2.size(), -0.1, 0.5);
    rng.fill_normal(bd.dY2.data(), bd.dY2.size(), 0.0, 0.3);
    rng.fill_normal(bd.ae0.data(), bd.ae0.size(), 0.0, 0.6);
    rng.fill_normal(bd.du0.data(), bd.du0.size(), 0.0, 0.2);
    rng.fill_normal(bd.ae1.data(), bd.ae1.size(), 0.0, 0.6);
    rng.fill_normal(bd.du1.data(), bd.du1.size(), 0.0, 0.2);
    rng.fill_normal(bd.d_ss.data(), bd.d_ss.size(), 2.5, 0.25);
    rng.fill_normal(bd.d_jd.data(), bd.d_jd.size(), -1.8, 0.20);
    rng.fill_normal(bd.O_sub.data(), bd.O_sub.size(), 0.4, 0.22);
    rng.fill_normal(bd.O_oos.data(), bd.O_oos.size(), -0.3, 0.22);
    rng.fill_normal(bd.grad.data(), P, 0.0, 0.1);
    bd.ss_mean.assign(16, 0.0);
    bd.jd_mean.assign(10, 0.0);
    for (std::size_t b = 0; b < B; ++b) {
      for (std::size_t i = 0; i < 16; ++i)
        bd.ss_mean[i] += bd.d_ss(b, i) / static_cast<double>(B);
      for (std::size_t i = 0; i < 10; ++i)
        bd.jd_mean[i] += bd.d_jd(b, i) / static_cast<double>(B);
    }
  }

  auto feed_cpu = [&](KfacCurvatureEstimator& est, const BatchData& bd) {
    est.begin_batch();
    for (std::size_t b = 0; b < B; ++b) {
      est.accumulate_dense(0, bd.X0.matrix_view().row_slice(2 * b, 2), true, bd.dY0.matrix_view().row_slice(2 * b, 2));
      est.accumulate_diagonal(1, bd.d_ss.matrix_view().row_ptr(b), nullptr, 16);
      est.accumulate_dense(2, bd.X2.matrix_view().row_slice(b, 1), false, bd.dY2.matrix_view().row_slice(b, 1));
      est.accumulate_qmc_blocked_dense(3, 0, bd.ae0.matrix_view().row_slice(2 * b, 2),
                                       bd.du0.matrix_view().row_slice(2 * b, 2));
      est.accumulate_qmc_blocked_dense(3, 1, bd.ae1.matrix_view().row_slice(2 * b, 2),
                                       bd.du1.matrix_view().row_slice(2 * b, 2));
      est.accumulate_diagonal(4, bd.d_jd.matrix_view().row_ptr(b), nullptr, 10);
    }
  };

  auto run_gpu_kfac_views = [&](auto& gstats, const BatchData& bd, auto& d_ss_mean, auto& d_jd_mean, auto tag) {
    using Scalar = decltype(tag);
    auto up = [&](const double* ptr, std::size_t sz) {
      DeviceBuffer<Scalar> buf;
      const auto v = to_vec_T<Scalar>(std::vector<double>(ptr, ptr + sz));
      buf.upload(v.data(), sz, ctx.stream());
      return buf;
    };
    gstats.zero_batch(ctx);
    auto dX0 = up(bd.X0.data(), bd.X0.size()), ddY0 = up(bd.dY0.data(), bd.dY0.size()),
         dW0 = up(bd.W0.data(), bd.W0.size());
    auto dX2 = up(bd.X2.data(), bd.X2.size()), ddY2 = up(bd.dY2.data(), bd.dY2.size()),
         dW2 = up(bd.W2.data(), bd.W2.size());
    auto dae0 = up(bd.ae0.data(), bd.ae0.size()), ddu0 = up(bd.du0.data(), bd.du0.size()),
         dWq = up(bd.Wq.data(), bd.Wq.size());
    auto dae1 = up(bd.ae1.data(), bd.ae1.size()), ddu1 = up(bd.du1.data(), bd.du1.size());
    auto ddss = up(bd.d_ss.data(), bd.d_ss.size()), ddjd = up(bd.d_jd.data(), bd.d_jd.size());
    cuda_linear_vjp_batched<Scalar>(ctx, dX0.matrix_view(B * 2, 6), B, 2, dW0.matrix_view(6, 8),
                                    ddY0.matrix_view(B * 2, 8), {}, {}, nullptr, false, false, gstats.dense_A_view(0),
                                    gstats.dense_G_view(0), true);
    gstats.accumulate_diagonal_from_scores(ctx, 1, ddss.matrix_view(B, 16), true);
    cuda_linear_vjp_batched<Scalar>(ctx, dX2.matrix_view(B, 12), B, 1, dW2.matrix_view(12, 8), ddY2.matrix_view(B, 8),
                                    {}, {}, nullptr, false, false, gstats.dense_A_view(2), gstats.dense_G_view(2),
                                    false);
    cuda_linear_vjp_batched<Scalar>(ctx, dae0.matrix_view(B * 2, 3), B, 2, dWq.matrix_view(3, 12),
                                    ddu0.matrix_view(B * 2, 12), {}, {}, nullptr, false, false,
                                    gstats.qmc_atom_A_view(3, 0), gstats.qmc_atom_G_view(3, 0), false);
    cuda_linear_vjp_batched<Scalar>(ctx, dae1.matrix_view(B * 2, 3), B, 2, dWq.matrix_view(3, 12),
                                    ddu1.matrix_view(B * 2, 12), {}, {}, nullptr, false, false,
                                    gstats.qmc_atom_A_view(3, 1), gstats.qmc_atom_G_view(3, 1), false);
    gstats.accumulate_diagonal_from_scores(ctx, 4, ddjd.matrix_view(B, 10), true);
    const auto vss = to_vec_T<Scalar>(bd.ss_mean);
    const auto vjd = to_vec_T<Scalar>(bd.jd_mean);
    d_ss_mean.upload(vss.data(), 16, ctx.stream());
    d_jd_mean.upload(vjd.data(), 10, ctx.stream());
    auto views = gstats.views(1.0);
    views[1].d_diag_sum = d_ss_mean.data();
    views[4].d_diag_sum = d_jd_mean.data();
    return views;
  };

  // 7a) KFAC center_diag=false vs center_diag=true CPU/GPU parity (FP64 & FP32)
  std::vector<double> kfac_out_unc, kfac_out_cen;
  for (bool center : {false, true}) {
    KfacConfig kcfg;
    kcfg.lr = {0.05, 1.0, 1000.0};
    kcfg.damping = 1.0e-3;
    kcfg.norm_constraint = 2.0e-3;
    kcfg.cov_ema_decay = 0.95;
    kcfg.cov_update_every = 1;
    kcfg.invert_every = 1;
    kcfg.center_diag = center;

    std::vector<double> p_cpu = init_p;
    KfacOptimizer cpu_kfac(kcfg, blocks, P);
    DeviceBuffer<double> d_p64, d_sm64, d_jm64, d_g64;
    d_p64.upload(init_p.data(), P, ctx.stream());
    GpuKfacOptimizer<double> gpu64(kcfg, blocks, P, &ctx);
    GpuKfacStats<double> st64(ctx, blocks, P);

    const auto init_f32 = to_vec_T<float>(init_p);
    DeviceBuffer<float> d_p32, d_sm32, d_jm32, d_g32;
    d_p32.upload(init_f32.data(), P, ctx.stream());
    GpuKfacOptimizer<float> gpu32(kcfg, blocks, P, &ctx);
    GpuKfacStats<float> st32(ctx, blocks, P);

    for (int s = 0; s < 3; ++s) {
      feed_cpu(cpu_kfac.estimator(), batches[s]);
      cpu_kfac.step_from_grad(p_cpu.data(), batches[s].grad.data(), B, -2.9, 0.05);

      const auto v64 = run_gpu_kfac_views(st64, batches[s], d_sm64, d_jm64, double(0));
      d_g64.upload(batches[s].grad.data(), P, ctx.stream());
      gpu64.step(ctx, d_p64.data(), d_g64.data(), v64, B, -2.9, 0.05);

      const auto v32 = run_gpu_kfac_views(st32, batches[s], d_sm32, d_jm32, float(0));
      const auto g32 = to_vec_T<float>(batches[s].grad);
      d_g32.upload(g32.data(), P, ctx.stream());
      gpu32.step(ctx, d_p32.data(), d_g32.data(), v32, B, -2.9, 0.05);
    }
    const auto o64 = download_as_f64(ctx, d_p64);
    const auto o32 = download_as_f64(ctx, d_p32);
    const double e64 = max_abs_diff(o64.data(), p_cpu.data(), P);
    const double e32 = max_abs_diff(o32.data(), p_cpu.data(), P);
    REQUIRE_TRUE(gpu64.has_centered_diag() == center && gpu32.has_centered_diag() == center,
                 "GpuKfacOptimizer::has_centered_diag flag mismatch");
    std::printf("  [O1 KFAC center_diag=%d] FP64=%.3e | FP32=%.3e\n", center ? 1 : 0, e64, e32);
    REQUIRE_TRUE(e64 < 1.0e-11, "GPU FP64 KFAC center_diag parity violated");
    REQUIRE_TRUE(e32 < 1.0e-5, "GPU FP32 KFAC center_diag parity violated");
    if (center)
      kfac_out_cen = o64;
    else
      kfac_out_unc = o64;
  }
  REQUIRE_TRUE(max_abs_diff(kfac_out_unc.data(), kfac_out_cen.data(), P) > 1.0e-4,
               "center_diag=true must change diagonal KFAC updates for non-zero-mean scores");

  // 7b) EK-SPRING CenteredShrink (tau=0.15) across {center_diag=false, true} x {Path 2A slab-fused, Path 2B OOS}
  for (bool center : {false, true}) {
    for (bool use_oos : {false, true}) {
      EkSpringConfig ekcfg;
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
      ekcfg.ekfac_mode = EkfacMode::CenteredShrink;
      ekcfg.centered_shrink_tau = 0.15;
      ekcfg.center_diag = center;
      ekcfg.use_pi_damping = true;
      ekcfg.use_oos_trust_region = use_oos;
      ekcfg.oos_fs_scale = 2.2;
      ekcfg.use_geodesic = false;

      std::vector<double> p_cpu = init_p;
      EkSpringOptimizer ek_cpu(ekcfg, blocks, P, p_cpu.data());
      DeviceBuffer<double> d_p64, d_p64_flip, d_sm64, d_jm64, d_g64, d_Os64, d_Oo64;
      d_p64.upload(init_p.data(), P, ctx.stream());
      d_p64_flip.upload(init_p.data(), P, ctx.stream());
      GpuEkSpringOptimizer<double> ek_gpu64(ekcfg, blocks, P, &ctx, d_p64.data());
      GpuEkSpringOptimizer<double> ek_gpu64_flip(ekcfg, blocks, P, &ctx, d_p64_flip.data());
      GpuKfacStats<double> st64(ctx, blocks, P);

      const auto init_f32 = to_vec_T<float>(init_p);
      DeviceBuffer<float> d_p32, d_sm32, d_jm32, d_g32, d_Os32, d_Oo32;
      d_p32.upload(init_f32.data(), P, ctx.stream());
      GpuEkSpringOptimizer<float> ek_gpu32(ekcfg, blocks, P, &ctx, d_p32.data());
      GpuKfacStats<float> st32(ctx, blocks, P);

      for (int s = 0; s < 3; ++s) {
        feed_cpu(ek_cpu.estimator(), batches[s]);
        ek_cpu.step_from_subsample(p_cpu.data(), batches[s].grad.data(), batches[s].O_sub.matrix_view(), {}, B, true,
                                   -2.9, 0.08, nullptr, nullptr, nullptr, false,
                                   use_oos ? batches[s].O_oos.matrix_view() : core::ConstMatrixView{}, {});

        const auto v64 = run_gpu_kfac_views(st64, batches[s], d_sm64, d_jm64, double(0));
        d_g64.upload(batches[s].grad.data(), P, ctx.stream());
        d_Os64.upload(batches[s].O_sub.data(), r * P, ctx.stream());
        d_Oo64.upload(batches[s].O_oos.data(), r * P, ctx.stream());
        const ConstDeviceMatrixView<double> oos64 =
            use_oos ? d_Oo64.matrix_view(r, P) : ConstDeviceMatrixView<double>{};
        ek_gpu64.step_from_subsample(ctx, d_p64.data(), d_g64.data(), d_Os64.matrix_view(r, P), v64, B, -2.9, 0.08,
                                     false, oos64);
        if (s == 1) {
          for (std::size_t bi = 0; bi < blocks.size(); ++bi) {
            ek_gpu64_flip.curvature().flip_eigenbasis_signs_for_test(ctx, bi, 0xCAFEULL + bi);
          }
        }
        ek_gpu64_flip.step_from_subsample(ctx, d_p64_flip.data(), d_g64.data(), d_Os64.matrix_view(r, P), v64, B, -2.9,
                                          0.08, false, oos64);

        const auto v32 = run_gpu_kfac_views(st32, batches[s], d_sm32, d_jm32, float(0));
        const auto g32 = to_vec_T<float>(batches[s].grad);
        const auto Os32 =
            to_vec_T<float>(std::vector<double>(batches[s].O_sub.data(), batches[s].O_sub.data() + r * P));
        const auto Oo32 =
            to_vec_T<float>(std::vector<double>(batches[s].O_oos.data(), batches[s].O_oos.data() + r * P));
        d_g32.upload(g32.data(), P, ctx.stream());
        d_Os32.upload(Os32.data(), r * P, ctx.stream());
        d_Oo32.upload(Oo32.data(), r * P, ctx.stream());
        const ConstDeviceMatrixView<float> oos32 = use_oos ? d_Oo32.matrix_view(r, P) : ConstDeviceMatrixView<float>{};
        ek_gpu32.step_from_subsample(ctx, d_p32.data(), d_g32.data(), d_Os32.matrix_view(r, P), v32, B, -2.9, 0.08,
                                     false, oos32);
      }

      const auto o64 = download_as_f64(ctx, d_p64);
      const auto o64_flip = download_as_f64(ctx, d_p64_flip);
      const auto o32 = download_as_f64(ctx, d_p32);
      const double e64 = max_abs_diff(o64.data(), p_cpu.data(), P);
      const double eflip = max_abs_diff(o64.data(), o64_flip.data(), P);
      const double e32 = max_abs_diff(o32.data(), p_cpu.data(), P);
      std::printf("  [O2 CenteredShrink cen=%d %s] FP64=%.3e | flip=%.3e | FP32=%.3e\n", center ? 1 : 0,
                  use_oos ? "Path2B-OOS" : "Path2A-Slab", e64, eflip, e32);
      REQUIRE_TRUE(e64 < 1.0e-11, "GPU FP64 CenteredShrink parity violated");
      REQUIRE_TRUE(eflip < 1.0e-12, "GPU FP64 CenteredShrink sign-flip invariance violated");
      REQUIRE_TRUE(e32 < 1.0e-5, "GPU FP32 CenteredShrink parity violated");
    }
  }
}

void test_ekspring_det_weights_controls_gpu(CudaContext& ctx) {
  std::vector<ParamBlockMeta> blocks = {
      {"layer0/w", 0, 16, 4, 4, 1, false, 0, true, ParamBlockType::DenseKronecker, {4, 4}},
      {"envelope_1e/pi", 16, 8, 0, 0, 1, false, 0, false, ParamBlockType::Diagonal, {8}},
      {"det_log_weights", 24, 6, 0, 0, 1, false, 0, false, ParamBlockType::Diagonal, {6}},
      {"lowrank_v", 30, 8, 0, 0, 1, false, 0, false, ParamBlockType::Diagonal, {8}},
  };
  const std::size_t P = 38, B = 12, r = 6;
  core::PCG64 rng(7331);
  std::vector<double> p0(P, 0.25);
  for (std::size_t k = 0; k < 6; ++k)
    p0[24 + k] = -1.5 * static_cast<double>(k);

  EkSpringConfig ekcfg;
  ekcfg.lr = {0.05, 0.0, 10000.0};
  ekcfg.subsample_size = r;
  ekcfg.alpha = {0.25, AlphaScheduleMode::Fixed, 0.25, 1.0, 10000.0};
  ekcfg.momentum = {0.85, 0.85, 1};
  ekcfg.damping.mode = DampingMode::Adaptive;
  ekcfg.damping.damping = 1.0e-3;
  ekcfg.damping.damping_min = 1.0e-4;
  ekcfg.cov_update_every = 1;
  ekcfg.eig_update_every = 1;
  ekcfg.use_ekfac = true;
  ekcfg.ekfac_mode = EkfacMode::TraceMatched;
  ekcfg.use_pi_damping = true;
  ekcfg.use_oos_trust_region = false;
  ekcfg.diag_raw_ekfac = true;
  ekcfg.envelope_pi_damping_mult = 10.0;
  ekcfg.det_weights_damping_mult = 50.0;
  ekcfg.lowrank_v_damping_mult = 10.0;
  ekcfg.det_weights_wd = 0.5;

  std::vector<double> p_cpu = p0;
  EkSpringOptimizer opt_cpu(ekcfg, blocks, P, p_cpu.data());

  DeviceBuffer<double> dp64;
  dp64.upload(p0.data(), P, ctx.stream());
  GpuEkSpringOptimizer<double> opt_g64(ekcfg, blocks, P, &ctx, dp64.data());
  GpuKfacStats<double> stats64(ctx, blocks, P);

  const auto p0_f32 = to_vec_T<float>(p0);
  DeviceBuffer<float> dp32;
  dp32.upload(p0_f32.data(), P, ctx.stream());
  GpuEkSpringOptimizer<float> opt_g32(ekcfg, blocks, P, &ctx, dp32.data());
  GpuKfacStats<float> stats32(ctx, blocks, P);

  for (int step = 0; step < 3; ++step) {
    opt_cpu.estimator().begin_batch();
    stats64.zero_batch(ctx);
    stats32.zero_batch(ctx);

    core::Tensor<double> X0({B, 4}, false), dY0({B, 4}, false), W0({4, 4}, true);
    core::Tensor<double> d_env({B, 8}, false), d_dw({B, 6}, false), d_lv({B, 8}, false), O_sub({r, P}, false);
    std::vector<double> grad(P);
    rng.fill_normal(X0.data(), X0.size(), 0.0, 0.5);
    rng.fill_normal(dY0.data(), dY0.size(), 0.0, 0.3);
    rng.fill_normal(d_env.data(), d_env.size(), 0.0, 0.25);
    rng.fill_normal(d_dw.data(), d_dw.size(), 0.0, 4.0e-3);
    rng.fill_normal(d_lv.data(), d_lv.size(), 0.0, 4.0e-3);
    rng.fill_normal(O_sub.data(), O_sub.size(), 0.0, 0.15);
    rng.fill_normal(grad.data(), P, 0.0, 0.06);

    for (std::size_t b = 0; b < B; ++b) {
      opt_cpu.estimator().accumulate_dense(0, X0.matrix_view().row_slice(b, 1), false,
                                           dY0.matrix_view().row_slice(b, 1));
      opt_cpu.estimator().accumulate_diagonal(1, d_env.matrix_view().row_ptr(b), nullptr, 8);
      opt_cpu.estimator().accumulate_diagonal(2, d_dw.matrix_view().row_ptr(b), nullptr, 6);
      opt_cpu.estimator().accumulate_diagonal(3, d_lv.matrix_view().row_ptr(b), nullptr, 8);
    }
    opt_cpu.step_from_subsample(p_cpu.data(), grad.data(), O_sub.matrix_view(), {}, B, true, -10.0, 0.3);

    auto feed = [&](auto& gstats, auto tag) {
      using S = decltype(tag);
      auto up = [&](const double* ptr, std::size_t sz) {
        DeviceBuffer<S> buf;
        const auto v = to_vec_T<S>(std::vector<double>(ptr, ptr + sz));
        buf.upload(v.data(), sz, ctx.stream());
        return buf;
      };
      auto dX = up(X0.data(), X0.size()), ddY = up(dY0.data(), dY0.size()), dW = up(W0.data(), W0.size()),
           dE = up(d_env.data(), d_env.size()), dD = up(d_dw.data(), d_dw.size()), dL = up(d_lv.data(), d_lv.size());
      cuda_linear_vjp_batched<S>(ctx, dX.matrix_view(B, 4), B, 1, dW.matrix_view(4, 4), ddY.matrix_view(B, 4), {}, {},
                                 nullptr, false, false, gstats.dense_A_view(0), gstats.dense_G_view(0), false);
      gstats.accumulate_diagonal_from_scores(ctx, 1, dE.matrix_view(B, 8), true);
      gstats.accumulate_diagonal_from_scores(ctx, 2, dD.matrix_view(B, 6), true);
      gstats.accumulate_diagonal_from_scores(ctx, 3, dL.matrix_view(B, 8), true);
    };
    feed(stats64, double(0));
    feed(stats32, float(0));

    DeviceBuffer<double> dg64, dO64;
    dg64.upload(grad.data(), P, ctx.stream());
    dO64.upload(O_sub.data(), r * P, ctx.stream());
    opt_g64.step_from_subsample(ctx, dp64.data(), dg64.data(), dO64.matrix_view(r, P), stats64.views(1.0), B, -10.0,
                                0.3);

    const auto g32 = to_vec_T<float>(grad);
    const auto O32 = to_vec_T<float>(std::vector<double>(O_sub.data(), O_sub.data() + r * P));
    DeviceBuffer<float> dg32, dO32;
    dg32.upload(g32.data(), P, ctx.stream());
    dO32.upload(O32.data(), r * P, ctx.stream());
    opt_g32.step_from_subsample(ctx, dp32.data(), dg32.data(), dO32.matrix_view(r, P), stats32.views(1.0), B, -10.0,
                                0.3);
  }

  const auto out64 = download_as_f64(ctx, dp64);
  const auto out32 = download_as_f64(ctx, dp32);
  const double err64 = max_abs_diff(out64.data(), p_cpu.data(), P);
  const double err32 = max_abs_diff(out32.data(), p_cpu.data(), P);
  REQUIRE_TRUE(err64 < 1.0e-12, "GPU FP64 vs CPU det_weights + lowrank_v damping/WD parity");
  REQUIRE_TRUE(err32 < 1.0e-5, "GPU FP32 vs CPU det_weights + lowrank_v damping/WD parity");

  // Also verify step_progressive_adam det_weights_wd exact shift on det_log_weights (FP64):
  {
    FermiNetConfig fcfg = presets::make_atom("Be");
    fcfg.optim.ekspring = ekcfg;
    fcfg.optim.ekspring.det_weights_wd = 0.0;
    fcfg.optim.adam_ekspring.q_max = 0.5;
    FermiNetConfig fcfg_wd = fcfg;
    fcfg_wd.optim.ekspring.det_weights_wd = 0.5;
    DeviceBuffer<double> dpa0, dpa1, dg, dO;
    dpa0.upload(p0.data(), P, ctx.stream());
    dpa1.upload(p0.data(), P, ctx.stream());
    std::vector<double> grad(P, 0.02), O_vec(r * P, 0.05);
    dg.upload(grad.data(), P, ctx.stream());
    dO.upload(O_vec.data(), r * P, ctx.stream());
    GpuEkSpringOptimizer<double> pa0(fcfg, blocks, P, &ctx, dpa0.data());
    GpuEkSpringOptimizer<double> pa1(fcfg_wd, blocks, P, &ctx, dpa1.data());
    const auto v64 = stats64.views(1.0);
    pa0.warmup_curvature(ctx, v64, true);
    pa1.warmup_curvature(ctx, v64, true);
    pa0.step_progressive_adam(ctx, dpa0.data(), dg.data(), dO.matrix_view(r, P), v64, B, -10.0, 0.3,
                              fcfg.optim.adam_ekspring);
    pa1.step_progressive_adam(ctx, dpa1.data(), dg.data(), dO.matrix_view(r, P), v64, B, -10.0, 0.3,
                              fcfg_wd.optim.adam_ekspring);
    const auto a0 = download_as_f64(ctx, dpa0);
    const auto a1 = download_as_f64(ctx, dpa1);
    REQUIRE_TRUE(
        max_abs_diff(a0.data(), a1.data(), 24) == 0.0 && max_abs_diff(a0.data() + 30, a1.data() + 30, 8) == 0.0,
        "adam_ekspring det_weights_wd must leave non-det_log_weights blocks (incl. lowrank_v) untouched");
    const double dw_coeff = 0.05 * 0.5;
    for (std::size_t j = 24; j < 30; ++j) {
      REQUIRE_TRUE(std::abs((a1[j] - a0[j]) - (-dw_coeff * p0[j])) < 1.0e-13,
                   "adam_ekspring det_weights_wd exact decoupled decay on det_log_weights");
    }
  }
  std::printf("  [EK-SPRING det_weights + lowrank_v controls GPU] FP64 err=%.2e, FP32 err=%.2e, prog_adam WD OK\n",
              err64, err32);
}

void test_ekspring_p1_centered_ring_gpu(CudaContext& ctx) {
  // Mixed block layout with P > 512 covering DenseKronecker (+bias), QmcBlockedDense,
  // ScaleShiftDiagonal, Diagonal, and uncovered params:
  std::vector<ParamBlockMeta> blocks;
  std::size_t off = 0;
  {
    ParamBlockMeta b;
    b.name = "dense_p1";
    b.kfac_type = ParamBlockType::DenseKronecker;
    b.offset = off;
    b.in_dim = 24;
    b.out_dim = 16;
    b.size = 400;
    b.has_bias = true;
    b.bias_offset = off + 384;
    b.shape = {24, 16};
    blocks.push_back(b);
    off += 400;
  }
  {
    ParamBlockMeta b;
    b.name = "qmc_p1";
    b.kfac_type = ParamBlockType::QmcBlockedDense;
    b.offset = off;
    b.in_dim = 3;
    b.out_dim = 12;  // 3 * n_orb (n_orb = 4)
    b.repeat_count = 2;
    b.size = 72;
    b.shape = {3, 3, 2, 4};
    blocks.push_back(b);
    off += 72;
  }
  {
    ParamBlockMeta b;
    b.name = "scale_p1";
    b.kfac_type = ParamBlockType::ScaleShiftDiagonal;
    b.offset = off;
    b.size = 24;
    blocks.push_back(b);
    off += 24;
  }
  {
    ParamBlockMeta b;
    b.name = "diag_p1";
    b.kfac_type = ParamBlockType::Diagonal;
    b.offset = off;
    b.size = 20;
    blocks.push_back(b);
    off += 20;
  }
  const std::size_t P = off + 12;  // 528 (> 512)
  const std::size_t r = 24;
  const std::size_t B = 96;
  const int n_steps = 14;

  EkSpringConfig cfg;
  cfg.centered_marginal_kfac = true;
  cfg.ekfac_mode = EkfacMode::Raw;
  cfg.use_pi_damping = true;
  cfg.cov_update_every = 2;
  cfg.eig_update_every = 8;
  cfg.cov_warmup_steps = 2;
  cfg.ring_slots = 4;
  cfg.ring_decay = 0.95;
  cfg.ring_geodesic_sigma_fs = 0.10;
  cfg.ring_vram_budget_gib = 6.0;
  cfg.momentum_gain_mode = MomentumGainMode::UnitEma;
  cfg.momentum = {0.92, 0.0, 6};
  cfg.alpha = {0.20, AlphaScheduleMode::Fixed, 0.20, 1.0, 10000.0};
  cfg.damping = {1.0e-4, DampingMode::Adaptive, 5.0e-5, 100.0, 1.5, 10000.0, 1.0e-3, 0.95};
  cfg.norm_anneal = {1.0e-3, 1.0e-3, 10000};
  cfg.lr = {0.012, 1.0, 100000.0};
  cfg.use_oos_trust_region = false;
  cfg.use_geodesic = false;

  core::PCG64 rng(777888999ULL);
  std::vector<double> init_p(P, 0.0);
  rng.fill_normal(init_p.data(), P, 0.0, 0.25);

  std::vector<core::Tensor<double>> Os(n_steps);
  std::vector<std::vector<double>> gs(n_steps, std::vector<double>(P, 0.0));
  for (int s = 0; s < n_steps; ++s) {
    Os[s] = core::Tensor<double>({r, P}, false);
    rng.fill_normal(Os[s].data(), Os[s].size(), 0.0, 0.35);
    // Inject large non-zero column mean to prove CK-EKFAC centering on GPU:
    for (std::size_t j = 0; j < P; ++j) {
      const double shift = 3.0 * std::sin(0.1 * static_cast<double>(j + s));
      for (std::size_t i = 0; i < r; ++i)
        Os[s](i, j) += shift;
    }
    rng.fill_normal(gs[s].data(), P, 0.0, 0.15);
  }

  // CPU FP64 reference:
  std::vector<double> p_cpu = init_p;
  EkSpringOptimizer cpu_opt(cfg, blocks, P, p_cpu.data());
  std::vector<OptimizerStepStats> cpu_stats(n_steps);
  for (int s = 0; s < n_steps; ++s) {
    cpu_stats[s] = cpu_opt.step_from_subsample(p_cpu.data(), gs[s].data(), Os[s].matrix_view(), {}, B, false, -10.0,
                                               0.8 + 0.03 * s);
    REQUIRE_TRUE(!cpu_stats[s].nan_rolled_back && std::isfinite(cpu_stats[s].step_norm), "CPU P-I step finite");
  }

  // GPU FP64 Path 2A (packed slabs) & Path 2B (reusable_subsample_scores) exact parity:
  auto run_gpu_f64 = [&](bool use_path2b) -> std::vector<double> {
    DeviceBuffer<double> d_p;
    d_p.upload(init_p.data(), P, ctx.stream());
    GpuEkSpringOptimizer<double> gpu_opt(cfg, blocks, P, &ctx, d_p.data());
    REQUIRE_TRUE(gpu_opt.effective_ring_slots() == 4, "GPU FP64 ring slots == 4");
    DeviceBuffer<double> d_g(P), d_O(r * P);
    for (int s = 0; s < n_steps; ++s) {
      d_g.upload(gs[s].data(), P, ctx.stream());
      d_O.upload(Os[s].data(), r * P, ctx.stream());
      EkSpringStepHooks<double> hooks{};
      if (use_path2b)
        hooks.reusable_subsample_scores = d_O.matrix_view(r, P);
      const auto st = gpu_opt.step_from_subsample(ctx, d_p.data(), d_g.data(), d_O.matrix_view(r, P), {}, B, -10.0,
                                                  0.8 + 0.03 * s, false, {}, 0, {}, {}, hooks);
      REQUIRE_TRUE(!st.nan_rolled_back && std::isfinite(st.step_norm), "GPU FP64 P-I step finite");
      REQUIRE_TRUE(std::abs(st.step_norm - cpu_stats[s].step_norm) < 1.0e-11, "GPU FP64 P-I step_norm parity < 1e-11");
    }
    return download_as_f64(ctx, d_p);
  };
  const auto p_gpu_2a = run_gpu_f64(false);
  const auto p_gpu_2b = run_gpu_f64(true);
  const double err_2a = max_abs_diff(p_gpu_2a.data(), p_cpu.data(), P);
  const double err_2b = max_abs_diff(p_gpu_2b.data(), p_cpu.data(), P);
  REQUIRE_TRUE(err_2a < 1.0e-11, "GPU FP64 Path 2A P-I param parity < 1e-11");
  REQUIRE_TRUE(err_2b < 1.0e-11, "GPU FP64 Path 2B P-I param parity < 1e-11");

  // GPU FP32 (BF16 Tensor Core Geodesic Ring) tracking + warmup_curvature_from_scores + NaN rollback:
  {
    const auto init_p_f = to_vec_T<float>(init_p);
    DeviceBuffer<float> d_p;
    d_p.upload(init_p_f.data(), P, ctx.stream());
    GpuEkSpringOptimizer<float> gpu_opt_f(cfg, blocks, P, &ctx, d_p.data());
    REQUIRE_TRUE(gpu_opt_f.effective_ring_slots() == 4, "GPU FP32 BF16 ring slots == 4");
    DeviceBuffer<float> d_g(P), d_O(r * P);
    for (int s = 0; s < n_steps; ++s) {
      const auto g_f = to_vec_T<float>(gs[s]);
      std::vector<float> o_f(r * P);
      for (std::size_t i = 0; i < r * P; ++i)
        o_f[i] = static_cast<float>(Os[s].data()[i]);
      d_g.upload(g_f.data(), P, ctx.stream());
      d_O.upload(o_f.data(), r * P, ctx.stream());
      const auto st = gpu_opt_f.step_from_subsample(ctx, d_p.data(), d_g.data(), d_O.matrix_view(r, P), {}, B, -10.0,
                                                    0.8 + 0.03 * s);
      REQUIRE_TRUE(!st.nan_rolled_back && std::isfinite(st.step_norm), "GPU FP32 BF16 ring step finite");
    }
    const auto p_gpu_f = download_as_f64(ctx, d_p);
    const double rel_f32 = max_rel_or_abs_diff(p_gpu_f.data(), p_cpu.data(), P);
    REQUIRE_TRUE(rel_f32 < 5.0e-3, "GPU FP32 BF16 ring tracks CPU FP64 within 5e-3");

    // NaN rollback leaves parameters unchanged and flushes ring safely:
    std::vector<float> g_nan(P, 0.0f);
    g_nan[0] = std::numeric_limits<float>::quiet_NaN();
    d_g.upload(g_nan.data(), P, ctx.stream());
    const auto st_nan =
        gpu_opt_f.step_from_subsample(ctx, d_p.data(), d_g.data(), d_O.matrix_view(r, P), {}, B, -10.0, 0.8);
    const auto p_after_nan = download_as_f64(ctx, d_p);
    REQUIRE_TRUE(st_nan.nan_rolled_back && max_abs_diff(p_after_nan.data(), p_gpu_f.data(), P) == 0.0,
                 "GPU FP32 P-I NaN rollback preserves params");

    // `warmup_curvature_from_scores` refreshes eigenbases cleanly without advancing step_count:
    const std::int64_t step_before = gpu_opt_f.step_count();
    gpu_opt_f.warmup_curvature_from_scores(ctx, d_O.matrix_view(r, P), true);
    REQUIRE_TRUE(gpu_opt_f.step_count() == step_before && gpu_opt_f.curvature().eigenbases_ready(),
                 "GPU warmup_curvature_from_scores updates eigenbases without advancing step");
    std::printf("  [EK-SPRING P-I CK-EKFAC + Ring] FP64 Path2A=%.2e Path2B=%.2e | FP32-BF16 rel=%.2e OK\n", err_2a,
                err_2b, rel_f32);
  }

  // GPU FP64 Path 2A geodesic acceleration + ring guard parity (`ring_place_geo_rhs_f64_kernel`,
  // `ekspring_ring_backproj_u2_kernel`, packed lift + nonkron scatter, `rho_over_sw * h_w1_ring`):
  {
    struct AnalyticQuadraticCurve final : public RncCurveEvaluator {
      std::size_t r_w;
      std::size_t P_w;
      AnalyticQuadraticCurve(std::size_t rr, std::size_t pp) : r_w(rr), P_w(pp) {}
      std::size_t num_walkers() const noexcept override { return r_w; }
      std::size_t num_params() const noexcept override { return P_w; }
      bool is_complex() const noexcept override { return false; }
      void eval_log_psi(const double* th, double* re_out, double*) const override {
        double n2 = 0.0;
        for (std::size_t j = 0; j < P_w; ++j)
          n2 += th[j] * th[j];
        for (std::size_t i = 0; i < r_w; ++i) {
          re_out[i] = 0.005 * static_cast<double>(i + 1) * n2;
        }
      }
      void eval_d2_log_psi(const double*, const double* v1, const double* v2, double* f2_re, double*) const override {
        double dot = 0.0;
        for (std::size_t j = 0; j < P_w; ++j)
          dot += v1[j] * v2[j];
        for (std::size_t i = 0; i < r_w; ++i) {
          f2_re[i] = 0.01 * static_cast<double>(i + 1) * dot;
        }
      }
      void eval_d3_curve_log_psi(const double*, const double*, const double*, double* f3_re, double*) const override {
        std::fill(f3_re, f3_re + r_w, 0.0);
      }
      void eval_weighted_hvp(const double*, const double*, const double*, const double*, double* out) const override {
        std::fill(out, out + P_w, 0.0);
      }
    };

    EkSpringConfig geo_cfg = cfg;
    geo_cfg.use_geodesic = true;
    geo_cfg.geodesic_warmup_steps = 1;
    geo_cfg.geodesic_guard.min_ess = 0.5;
    geo_cfg.geodesic_guard.max_defect = 50.0;  // evaluates defect & accepts geodesic accel

    AnalyticQuadraticCurve cpu_curve(r, P);
    std::vector<double> p_geo_cpu = init_p;
    EkSpringOptimizer cpu_geo(geo_cfg, blocks, P, p_geo_cpu.data());

    DeviceBuffer<double> d_p_geo;
    d_p_geo.upload(init_p.data(), P, ctx.stream());
    GpuEkSpringOptimizer<double> gpu_geo(geo_cfg, blocks, P, &ctx, d_p_geo.data());
    DeviceBuffer<double> d_g(P), d_O(r * P);

    EkSpringStepHooks<double> ghooks{};
    ghooks.sub_multi_fn = [P, r](CudaContext& c, std::size_t npts, const double* const* p_list,
                                 double* const* lp_list) {
      std::vector<double> hp(P), hlp(r);
      for (std::size_t k = 0; k < npts; ++k) {
        FERMINET_CUDA_CHECK(
            cudaMemcpyAsync(hp.data(), p_list[k], P * sizeof(double), cudaMemcpyDeviceToHost, c.stream()));
        c.synchronize();
        double n2 = 0.0;
        for (std::size_t j = 0; j < P; ++j)
          n2 += hp[j] * hp[j];
        for (std::size_t i = 0; i < r; ++i)
          hlp[i] = 0.005 * static_cast<double>(i + 1) * n2;
        FERMINET_CUDA_CHECK(
            cudaMemcpyAsync(lp_list[k], hlp.data(), r * sizeof(double), cudaMemcpyHostToDevice, c.stream()));
      }
    };

    double max_def_err = 0.0;
    int geo_accepted = 0;
    for (int s = 0; s < 8; ++s) {
      d_g.upload(gs[s].data(), P, ctx.stream());
      d_O.upload(Os[s].data(), r * P, ctx.stream());
      const auto st_c = cpu_geo.step_from_subsample(p_geo_cpu.data(), gs[s].data(), Os[s].matrix_view(), {}, B, false,
                                                    -10.0, 0.8 + 0.03 * s, nullptr, nullptr, &cpu_curve);
      const auto st_g = gpu_geo.step_from_subsample(ctx, d_p_geo.data(), d_g.data(), d_O.matrix_view(r, P), {}, B,
                                                    -10.0, 0.8 + 0.03 * s, false, {}, 0, {}, {}, ghooks);
      REQUIRE_TRUE(!st_g.nan_rolled_back && std::isfinite(st_g.step_norm), "GPU FP64 P-I geodesic+ring step finite");
      if (s >= 1) {
        REQUIRE_TRUE(st_g.rnc.accel_scale > 0.0 && st_g.rnc.backtracks == 0,
                     "GPU P-I geodesic+ring acceleration must activate & pass guard");
        max_def_err = std::max(max_def_err, std::abs(st_g.rnc.defect - st_c.rnc.defect));
        ++geo_accepted;
      }
    }
    const auto p_geo_gpu = download_as_f64(ctx, d_p_geo);
    const double geo_err = max_abs_diff(p_geo_gpu.data(), p_geo_cpu.data(), P);
    REQUIRE_TRUE(geo_accepted == 7 && geo_err < 1.0e-6 && max_def_err < 1.0e-6,
                 "GPU FP64 P-I geodesic+ring params & guard defect parity < 1e-6");
    std::printf("  [EK-SPRING P-I Geodesic+Ring] FP64 param_err=%.2e | defect_err=%.2e OK\n", geo_err, max_def_err);
  }
}

void test_res_optimizer_gpu(CudaContext& ctx) {
  std::vector<ParamBlockMeta> blocks;
  std::size_t off = 0;
  {
    ParamBlockMeta b;
    b.name = "dense0";
    b.kfac_type = ParamBlockType::DenseKronecker;
    b.offset = off;
    b.in_dim = 6;
    b.out_dim = 5;
    b.size = 35;
    b.has_bias = true;
    b.bias_offset = off + 30;
    b.shape = {6, 5};
    blocks.push_back(b);
    off += 35;
  }
  {
    ParamBlockMeta b;
    b.name = "scale0";
    b.kfac_type = ParamBlockType::ScaleShiftDiagonal;
    b.offset = off;
    b.size = 8;
    blocks.push_back(b);
    off += 8;
  }
  const std::size_t P = off;
  const std::size_t r = 10;
  const std::size_t H = 4;
  const std::size_t B = 64;

  // 1. Construct directly from `FermiNetConfig` via `apply_res_preset` (H=4, K=2, CK-EKFAC + CenteredShrink) & K=1:
  FermiNetConfig fcfg = presets::make_ch4();
  presets::apply_res_preset(fcfg, /*ring_slots=*/H, /*subsample_size=*/r, /*rnc_order=*/2,
                            /*ck_ekfac=*/true);
  fcfg.optim.res.use_oos_trust_region = false;
  fcfg.optim.res.cov_warmup_steps = 0;
  fcfg.optim.res.geodesic_warmup_steps = 7;
  fcfg.optim.res.geodesic_full_batch_vjp = false;
  fcfg.optim.res.geodesic_self_curvature = false;
  fcfg.optim.res.geodesic_compare_tangent = false;
  fcfg.optim.res.geodesic_oos_guard = false;
  fcfg.optim.res.geodesic_damping = 0.0;
  fcfg.optim.res.geodesic_max_ratio = 100.0;  // unclamped to verify exact GPU 1/sw_cur scaling!
  fcfg.optim.res.geodesic_guard.min_ess = 0.0;
  fcfg.optim.res.geodesic_guard.max_defect = 0.0;
  fcfg.optim.res.ring_geodesic_sigma_fs = 0.0;
  fcfg.optim.res.ring_decay = 0.85;
  fcfg.sync_subconfigs();
  fcfg.validate();

  FermiNetConfig fcfg_k1 = fcfg;
  fcfg_k1.apply_cli_override("optim.res.K=1");
  fcfg_k1.validate();

  struct QuadraticCurve final : public RncCurveEvaluator {
    std::size_t r_w, P_w;
    QuadraticCurve(std::size_t rr, std::size_t pp) : r_w(rr), P_w(pp) {}
    std::size_t num_walkers() const noexcept override { return r_w; }
    std::size_t num_params() const noexcept override { return P_w; }
    bool is_complex() const noexcept override { return false; }
    void eval_log_psi(const double* th, double* re_out, double*) const override {
      double n2 = 0.0;
      for (std::size_t j = 0; j < P_w; ++j)
        n2 += th[j] * th[j];
      for (std::size_t i = 0; i < r_w; ++i)
        re_out[i] = 0.02 * static_cast<double>(i + 1) * n2;
    }
    void eval_d2_log_psi(const double*, const double* v1, const double* v2, double* f2_re, double*) const override {
      double dot = 0.0;
      for (std::size_t j = 0; j < P_w; ++j)
        dot += v1[j] * v2[j];
      for (std::size_t i = 0; i < r_w; ++i)
        f2_re[i] = 0.04 * static_cast<double>(i + 1) * dot;
    }
    void eval_d3_curve_log_psi(const double*, const double*, const double*, double* f3_re, double*) const override {
      std::fill(f3_re, f3_re + r_w, 0.0);
    }
    void eval_weighted_hvp(const double*, const double*, const double*, const double*, double* out) const override {
      std::fill(out, out + P_w, 0.0);
    }
  };

  core::PCG64 rng(0x52455347ULL);
  std::vector<double> init_p(P);
  rng.fill_normal(init_p.data(), P, 0.0, 0.25);

  std::vector<double> p_cpu_k2 = init_p;
  EkSpringOptimizer cpu_k2(fcfg.optim.resolved_ekspring_config(), blocks, P, p_cpu_k2.data());
  QuadraticCurve cpu_curve(r, P);

  DeviceBuffer<double> d_p_k2, d_p_k1;
  d_p_k2.upload(init_p.data(), P, ctx.stream());
  d_p_k1.upload(init_p.data(), P, ctx.stream());
  GpuEkSpringOptimizer<double> gpu_k2(fcfg, blocks, P, &ctx, d_p_k2.data());
  GpuEkSpringOptimizer<double> gpu_k1(fcfg_k1, blocks, P, &ctx, d_p_k1.data());
  REQUIRE_TRUE(gpu_k2.config().centered_marginal_kfac && gpu_k2.config().ekfac_mode == EkfacMode::CenteredShrink &&
                   std::abs(gpu_k2.config().centered_shrink_tau - 0.15) < 1.0e-15 && gpu_k2.config().ring_slots == H &&
                   gpu_k2.config().eig_update_every == 500 && gpu_k2.config().use_geodesic,
               "GpuEkSpringOptimizer(FermiNetConfig) resolves RES H=4 K=2 CK-EKFAC + CenteredShrink config");
  REQUIRE_TRUE(!gpu_k1.config().use_geodesic, "GpuEkSpringOptimizer(FermiNetConfig) resolves RES K=1");

  EkSpringStepHooks<double> hooks{};
  hooks.sub_multi_fn = [P, r](CudaContext& c, std::size_t npts, const double* const* p_list, double* const* lp_list) {
    std::vector<double> hp(P), hlp(r);
    for (std::size_t k = 0; k < npts; ++k) {
      FERMINET_CUDA_CHECK(
          cudaMemcpyAsync(hp.data(), p_list[k], P * sizeof(double), cudaMemcpyDeviceToHost, c.stream()));
      c.synchronize();
      double n2 = 0.0;
      for (std::size_t j = 0; j < P; ++j)
        n2 += hp[j] * hp[j];
      for (std::size_t i = 0; i < r; ++i)
        hlp[i] = 0.02 * static_cast<double>(i + 1) * n2;
      FERMINET_CUDA_CHECK(
          cudaMemcpyAsync(lp_list[k], hlp.data(), r * sizeof(double), cudaMemcpyHostToDevice, c.stream()));
    }
  };

  DeviceBuffer<double> d_g(P), d_O(r * P);
  OptimizerStepStats last_k2_g{}, last_k1_g{};
  for (int s = 0; s < 8; ++s) {
    std::vector<double> g(P);
    core::Tensor<double> O({r, P}, false);
    rng.fill_normal(g.data(), P, 0.0, 0.2);
    rng.fill_normal(O.data(), O.size(), 0.0, 0.35);
    d_g.upload(g.data(), P, ctx.stream());
    d_O.upload(O.data(), r * P, ctx.stream());

    cpu_k2.step_from_subsample(p_cpu_k2.data(), g.data(), O.matrix_view(), {}, B, false, -10.0, 0.8 + 0.02 * s, nullptr,
                               nullptr, &cpu_curve);
    last_k2_g = gpu_k2.step_from_subsample(ctx, d_p_k2.data(), d_g.data(), d_O.matrix_view(r, P), {}, B, -10.0,
                                           0.8 + 0.02 * s, false, {}, 0, {}, {}, hooks);
    last_k1_g = gpu_k1.step_from_subsample(ctx, d_p_k1.data(), d_g.data(), d_O.matrix_view(r, P), {}, B, -10.0,
                                           0.8 + 0.02 * s, false, {}, 0, {}, {}, hooks);
  }
  const auto p_gpu_k2 = download_as_f64(ctx, d_p_k2);
  const auto p_gpu_k1 = download_as_f64(ctx, d_p_k1);
  const double err_cpu_gpu = max_abs_diff(p_gpu_k2.data(), p_cpu_k2.data(), P);
  const double diff_k2_k1 = max_abs_diff(p_gpu_k2.data(), p_gpu_k1.data(), P);
  REQUIRE_TRUE(last_k1_g.rnc.accel_scale == 0.0 && last_k1_g.rnc.d2_norm_sq == 0.0,
               "GPU RES K=1 produces zero geodesic accel");
  REQUIRE_TRUE(std::abs(last_k2_g.rnc.accel_scale - 1.0) < 1.0e-12, "GPU RES K=2 H=4 unclamped accel_scale == 1.0");
  REQUIRE_TRUE(diff_k2_k1 > 1.0e-6, "GPU RES K=2 differs non-trivially from K=1");
  REQUIRE_TRUE(err_cpu_gpu < 1.0e-6, "GPU RES H=4 K=2 matches CPU FP64 exact Ring RNC (< 1e-6)");
  std::printf("  [RES GPU H=4 K=2 CK-EKFAC] CPU/GPU err=%.2e | ||K2-K1||_inf=%.2e OK\n", err_cpu_gpu, diff_k2_k1);
}

void test_res_vjp_geodesic_and_adaptive_fs_gpu(CudaContext& ctx) {
  std::vector<ParamBlockMeta> blocks;
  std::size_t off = 0;
  {
    ParamBlockMeta b;
    b.name = "dense_vjp";
    b.kfac_type = ParamBlockType::DenseKronecker;
    b.offset = off;
    b.in_dim = 24;
    b.out_dim = 16;
    b.size = 400;
    b.has_bias = true;
    b.bias_offset = off + 384;
    b.shape = {24, 16};
    blocks.push_back(b);
    off += 400;
  }
  {
    ParamBlockMeta b;
    b.name = "qmc_vjp";
    b.kfac_type = ParamBlockType::QmcBlockedDense;
    b.offset = off;
    b.in_dim = 3;
    b.out_dim = 12;
    b.repeat_count = 2;
    b.size = 72;
    b.shape = {3, 3, 2, 4};
    blocks.push_back(b);
    off += 72;
  }
  {
    ParamBlockMeta b;
    b.name = "scale_vjp";
    b.kfac_type = ParamBlockType::ScaleShiftDiagonal;
    b.offset = off;
    b.size = 24;
    blocks.push_back(b);
    off += 24;
  }
  {
    ParamBlockMeta b;
    b.name = "diag_vjp";
    b.kfac_type = ParamBlockType::Diagonal;
    b.offset = off;
    b.size = 20;
    blocks.push_back(b);
    off += 20;
  }
  const std::size_t P = off + 12;  // 528
  const std::size_t r = 24;
  const std::size_t B_geo = 64;
  const int n_steps = 7;

  core::PCG64 rng(20261217ULL);
  std::vector<double> init_p(P, 0.0);
  rng.fill_normal(init_p.data(), P, 0.0, 0.25);

  std::vector<core::Tensor<double>> Os(n_steps);
  std::vector<std::vector<double>> gs(n_steps, std::vector<double>(P, 0.0));
  for (int s = 0; s < n_steps; ++s) {
    Os[s] = core::Tensor<double>({r, P}, false);
    rng.fill_normal(Os[s].data(), Os[s].size(), 0.0, 0.30);
    rng.fill_normal(gs[s].data(), P, 0.0, 0.12);
  }

  // Exact nonlinear quadratic model: `log|psi(R_b; th)| = c_b^T th + 0.5 * a_b * sum_j w_j th_j^2`.
  std::vector<double> c_mat(B_geo * P, 0.0);
  std::vector<double> a_vec(B_geo, 0.0);
  std::vector<double> w_diag(P, 0.0);
  rng.fill_normal(c_mat.data(), c_mat.size(), 0.0, 0.08);
  for (std::size_t b = 0; b < B_geo; ++b) {
    a_vec[b] = 1.5 * (static_cast<double>(b) - 0.5 * static_cast<double>(B_geo - 1)) / static_cast<double>(B_geo);
  }
  for (std::size_t j = 0; j < P; ++j) {
    w_diag[j] = 0.6 + 0.4 * std::sin(0.07 * static_cast<double>(j));
  }

  struct AnalyticVjpCurve final : public RncCurveEvaluator {
    std::size_t r_sub, B_g, P_w;
    const std::vector<double>& c_m;
    const std::vector<double>& a_v;
    const std::vector<double>& w_d;
    AnalyticVjpCurve(std::size_t rs,
                     std::size_t bg,
                     std::size_t pw,
                     const std::vector<double>& cm,
                     const std::vector<double>& av,
                     const std::vector<double>& wd)
        : r_sub(rs), B_g(bg), P_w(pw), c_m(cm), a_v(av), w_d(wd) {}
    std::size_t num_walkers() const noexcept override { return r_sub; }
    std::size_t num_params() const noexcept override { return P_w; }
    bool is_complex() const noexcept override { return false; }
    void eval_log_psi(const double* th, double* re_out, double*) const override {
      double q = 0.0;
      for (std::size_t j = 0; j < P_w; ++j)
        q += w_d[j] * th[j] * th[j];
      for (std::size_t b = 0; b < r_sub; ++b) {
        double lin = 0.0;
        const double* cb = c_m.data() + b * P_w;
        for (std::size_t j = 0; j < P_w; ++j)
          lin += cb[j] * th[j];
        re_out[b] = lin + 0.5 * a_v[b] * q;
      }
    }
    void eval_d2_log_psi(const double*, const double* v1, const double* v2, double* f2_re, double*) const override {
      double d = 0.0;
      for (std::size_t j = 0; j < P_w; ++j)
        d += w_d[j] * v1[j] * v2[j];
      for (std::size_t b = 0; b < r_sub; ++b)
        f2_re[b] = a_v[b] * d;
    }
    bool eval_full_batch_d2_vjp(const double* th,
                                const double* v1,
                                const double* v2,
                                double /*clip_mad*/,
                                double* g_geo_out) const override {
      double d = 0.0;
      for (std::size_t j = 0; j < P_w; ++j)
        d += w_d[j] * v1[j] * v2[j];
      double mean_f2 = 0.0;
      std::vector<double> f2(B_g, 0.0);
      for (std::size_t b = 0; b < B_g; ++b) {
        f2[b] = a_v[b] * d;
        mean_f2 += f2[b];
      }
      mean_f2 /= static_cast<double>(B_g);
      std::fill(g_geo_out, g_geo_out + P_w, 0.0);
      const double inv_b = 1.0 / static_cast<double>(B_g);
      for (std::size_t b = 0; b < B_g; ++b) {
        const double wb = (f2[b] - mean_f2) * inv_b;
        const double* cb = c_m.data() + b * P_w;
        const double ab = a_v[b];
        for (std::size_t j = 0; j < P_w; ++j) {
          g_geo_out[j] += wb * (cb[j] + ab * w_d[j] * th[j]);
        }
      }
      return true;
    }
    void eval_d3_curve_log_psi(const double*, const double*, const double*, double* f3_re, double*) const override {
      std::fill(f3_re, f3_re + r_sub, 0.0);
    }
    void eval_weighted_hvp(const double*, const double*, const double*, const double*, double* out) const override {
      std::fill(out, out + P_w, 0.0);
    }
  };

  auto make_cfg = [&](int rs, bool use_geo, bool self_curv, bool cmp_tan, bool adapt_fs) {
    EkSpringConfig c;
    c.centered_marginal_kfac = true;
    c.ekfac_mode = EkfacMode::Raw;
    c.use_pi_damping = true;
    c.cov_update_every = 2;
    c.eig_update_every = 8;
    c.cov_warmup_steps = 1;
    c.ring_slots = rs;
    c.ring_decay = 0.90;
    c.ring_geodesic_sigma_fs = 0.12;
    c.ring_vram_budget_gib = 6.0;
    c.momentum_gain_mode = MomentumGainMode::UnitEma;
    c.momentum = {0.85, 0.0, 4};
    c.alpha = {0.20, AlphaScheduleMode::Fixed, 0.20, 1.0, 10000.0};
    c.damping = {1.0e-3, DampingMode::Fixed, 1.0e-3, 100.0, 1.5, 10000.0, 1.0e-3, 0.95};
    c.norm_anneal = {5.0e-3, 5.0e-3, 10000};
    c.lr = {0.04, 1.0, 100000.0};
    c.use_oos_trust_region = false;
    c.use_geodesic = use_geo;
    c.geodesic_full_batch_vjp = true;
    c.geodesic_self_curvature = self_curv;
    c.geodesic_compare_tangent = cmp_tan;
    c.geodesic_clip_mad = 0.0;
    c.geodesic_min_fs_norm = 0.0;
    c.geodesic_warmup_steps = self_curv ? 0 : 1;
    c.geodesic_max_ratio = 100.0;
    c.geodesic_guard.min_ess = 0.2;
    c.geodesic_guard.max_defect = 50.0;
    c.adaptive_fs_tr = adapt_fs;
    c.adaptive_fs_nc_min = 5.0e-4;
    c.adaptive_fs_nc_max = 2.0e-2;
    c.adaptive_fs_target_defect = 0.25;
    c.adaptive_fs_min_ess = 0.80;
    c.adaptive_fs_grow = 1.25;
    c.adaptive_fs_shrink = 0.70;
    return c;
  };

  auto make_hooks_f64 = [&](const double* d_p_cur, bool use_path2b, DeviceMatrixView<double> d_O_reuse,
                            const double* d_lp0_geo_opt = nullptr) {
    EkSpringStepHooks<double> h{};
    if (use_path2b)
      h.reusable_subsample_scores = d_O_reuse;
    h.geo_vjp_walkers = B_geo;
    h.d_log_abs_geo0 = d_lp0_geo_opt;
    auto eval_lp = [&c_mat, &a_vec, &w_diag, P](CudaContext& c, std::size_t n_w, std::size_t npts,
                                                const double* const* p_list, double* const* lp_list) {
      std::vector<double> hp(P), hlp(n_w);
      for (std::size_t k = 0; k < npts; ++k) {
        FERMINET_CUDA_CHECK(
            cudaMemcpyAsync(hp.data(), p_list[k], P * sizeof(double), cudaMemcpyDeviceToHost, c.stream()));
        c.synchronize();
        double q = 0.0;
        for (std::size_t j = 0; j < P; ++j)
          q += w_diag[j] * hp[j] * hp[j];
        for (std::size_t b = 0; b < n_w; ++b) {
          double lin = 0.0;
          const double* cb = c_mat.data() + b * P;
          for (std::size_t j = 0; j < P; ++j)
            lin += cb[j] * hp[j];
          hlp[b] = lin + 0.5 * a_vec[b] * q;
        }
        FERMINET_CUDA_CHECK(
            cudaMemcpyAsync(lp_list[k], hlp.data(), n_w * sizeof(double), cudaMemcpyHostToDevice, c.stream()));
      }
    };
    h.sub_multi_fn = [eval_lp, r](CudaContext& c, std::size_t npts, const double* const* pl, double* const* lpl) {
      eval_lp(c, r, npts, pl, lpl);
    };
    h.geo_vjp_multi_fn = [eval_lp, B_geo](CudaContext& c, std::size_t npts, const double* const* pl,
                                          double* const* lpl) { eval_lp(c, B_geo, npts, pl, lpl); };
    h.geo_vjp_grad_fn = [&c_mat, &a_vec, &w_diag, P, B_geo, d_p_cur](CudaContext& c, const double* d_w,
                                                                     double* d_g_out) {
      std::vector<double> hp(P), hw(B_geo), hg(P, 0.0);
      FERMINET_CUDA_CHECK(cudaMemcpyAsync(hp.data(), d_p_cur, P * sizeof(double), cudaMemcpyDeviceToHost, c.stream()));
      FERMINET_CUDA_CHECK(cudaMemcpyAsync(hw.data(), d_w, B_geo * sizeof(double), cudaMemcpyDeviceToHost, c.stream()));
      c.synchronize();
      for (std::size_t b = 0; b < B_geo; ++b) {
        const double wb = hw[b];
        const double* cb = c_mat.data() + b * P;
        const double ab = a_vec[b];
        for (std::size_t j = 0; j < P; ++j) {
          hg[j] += wb * (cb[j] + ab * w_diag[j] * hp[j]);
        }
      }
      FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_g_out, hg.data(), P * sizeof(double), cudaMemcpyHostToDevice, c.stream()));
    };
    return h;
  };

  AnalyticVjpCurve cpu_curve(r, B_geo, P, c_mat, a_vec, w_diag);

  // Part A: Exact CPU vs GPU FP64 parity for BOTH `rs=4` & `rs=1`, BOTH Path 2A & 2B,
  //         AND BOTH `self_curvature=true` (2-pt FD reusing `d_log_abs_geo0`) & `polarized=false`!
  for (bool self_c : {false, true}) {
    for (int rs : {4, 1}) {
      const EkSpringConfig gcfg = make_cfg(rs, true, self_c, false, false);
      std::vector<double> p_cpu = init_p;
      EkSpringOptimizer cpu_opt(gcfg, blocks, P, p_cpu.data());
      std::vector<OptimizerStepStats> st_cpu(n_steps);
      for (int s = 0; s < n_steps; ++s) {
        st_cpu[s] = cpu_opt.step_from_subsample(p_cpu.data(), gs[s].data(), Os[s].matrix_view(), {}, B_geo, false,
                                                -10.0, 0.5 + 0.02 * s, nullptr, nullptr, &cpu_curve);
      }
      for (bool path2b : {false, true}) {
        DeviceBuffer<double> d_p, d_lp0_geo(B_geo);
        d_p.upload(init_p.data(), P, ctx.stream());
        GpuEkSpringOptimizer<double> gpu_opt(gcfg, blocks, P, &ctx, d_p.data());
        DeviceBuffer<double> d_g(P), d_O(r * P);
        double max_d2_rel = 0.0, max_def_err = 0.0;
        int n_acc = 0;
        for (int s = 0; s < n_steps; ++s) {
          d_g.upload(gs[s].data(), P, ctx.stream());
          d_O.upload(Os[s].data(), r * P, ctx.stream());
          // Populate cached `d_lp0_geo` when `self_c == true` to test zero-extra-pass reuse!
          if (self_c) {
            const auto hp_cur = download_as_f64(ctx, d_p);
            std::vector<double> hlp0(B_geo);
            double q = 0.0;
            for (std::size_t j = 0; j < P; ++j)
              q += w_diag[j] * hp_cur[j] * hp_cur[j];
            for (std::size_t b = 0; b < B_geo; ++b) {
              double lin = 0.0;
              const double* cb = c_mat.data() + b * P;
              for (std::size_t j = 0; j < P; ++j)
                lin += cb[j] * hp_cur[j];
              hlp0[b] = lin + 0.5 * a_vec[b] * q;
            }
            d_lp0_geo.upload(hlp0.data(), B_geo, ctx.stream());
          }
          auto hooks = make_hooks_f64(d_p.data(), path2b, d_O.matrix_view(r, P), self_c ? d_lp0_geo.data() : nullptr);
          const auto st_g = gpu_opt.step_from_subsample(ctx, d_p.data(), d_g.data(), d_O.matrix_view(r, P), {}, B_geo,
                                                        -10.0, 0.5 + 0.02 * s, false, {}, 0, {}, {}, hooks);
          REQUIRE_TRUE(!st_g.nan_rolled_back && std::isfinite(st_g.step_norm), "GPU FP64 VJP geodesic step finite");
          const bool expect_on = self_c ? (s >= 0) : (s >= 1);
          if (expect_on) {
            REQUIRE_TRUE(st_g.rnc.accel_scale > 0.0 && st_g.rnc.d2_norm_sq > 1.0e-12 && st_g.rnc.backtracks == 0,
                         "GPU FP64 VJP geodesic must activate cleanly");
            const double d2_rel =
                std::abs(st_g.rnc.d2_norm_sq - st_cpu[s].rnc.d2_norm_sq) / std::max(st_cpu[s].rnc.d2_norm_sq, 1.0e-30);
            max_d2_rel = std::max(max_d2_rel, d2_rel);
            max_def_err = std::max(max_def_err, std::abs(st_g.rnc.defect - st_cpu[s].rnc.defect));
            ++n_acc;
          }
        }
        const auto p_gpu = download_as_f64(ctx, d_p);
        const double perr = max_abs_diff(p_gpu.data(), p_cpu.data(), P);
        const int exp_acc = self_c ? n_steps : (n_steps - 1);
        std::printf("  [VJP %s rs=%d %s] param_err=%.2e | d2_rel=%.2e | def_err=%.2e OK\n",
                    self_c ? "Self2pt" : "Polar4pt", rs, path2b ? "Path2B" : "Path2A", perr, max_d2_rel, max_def_err);
        const double d2_tol = 5.0e-5;
        const double p_tol = 1.0e-6;
        REQUIRE_TRUE(n_acc == exp_acc && perr < p_tol && max_d2_rel < d2_tol && max_def_err < 5.0e-5,
                     "GPU FP64 VJP geodesic parity vs CPU");
      }
    }
  }

  // Part B: Unified Manifold-Defect Adaptive FS Trust Region + Comparative Tangent Guard
  //         Exact CPU vs GPU FP64 parity for BOTH `K = 1` and `K = 2`!
  for (bool use_geo : {false, true}) {
    const EkSpringConfig acfg = make_cfg(4, use_geo, /*self_curv=*/true,
                                         /*cmp_tan=*/use_geo, /*adapt_fs=*/true);
    std::vector<double> p_cpu = init_p;
    EkSpringOptimizer cpu_opt(acfg, blocks, P, p_cpu.data());
    DeviceBuffer<double> d_p;
    d_p.upload(init_p.data(), P, ctx.stream());
    GpuEkSpringOptimizer<double> gpu_opt(acfg, blocks, P, &ctx, d_p.data());
    DeviceBuffer<double> d_g(P), d_O(r * P);

    double max_nc_err = 0.0, max_def_err = 0.0;
    bool nc_changed = false;
    const double nc0 = acfg.norm_anneal.nc_init;
    for (int s = 0; s < n_steps; ++s) {
      d_g.upload(gs[s].data(), P, ctx.stream());
      d_O.upload(Os[s].data(), r * P, ctx.stream());
      auto hooks = make_hooks_f64(d_p.data(), false, d_O.matrix_view(r, P));
      const auto sc = cpu_opt.step_from_subsample(p_cpu.data(), gs[s].data(), Os[s].matrix_view(), {}, B_geo, false,
                                                  -10.0, 0.5 + 0.02 * s, nullptr, nullptr, &cpu_curve);
      const auto sg = gpu_opt.step_from_subsample(ctx, d_p.data(), d_g.data(), d_O.matrix_view(r, P), {}, B_geo, -10.0,
                                                  0.5 + 0.02 * s, false, {}, 0, {}, {}, hooks);
      max_nc_err = std::max(max_nc_err, std::abs(sg.norm_constraint - sc.norm_constraint));
      max_def_err = std::max(max_def_err, std::abs(sg.rnc.defect - sc.rnc.defect));
      if (std::abs(sg.norm_constraint - nc0) > 1.0e-12)
        nc_changed = true;
    }
    const auto p_gpu = download_as_f64(ctx, d_p);
    const double perr = max_abs_diff(p_gpu.data(), p_cpu.data(), P);
    const auto st_gpu = gpu_opt.download_state(ctx);
    REQUIRE_TRUE(std::abs(st_gpu.adaptive_nc - cpu_opt.state().adaptive_nc) < 1.0e-12,
                 "Adaptive FS TR state adaptive_nc CPU/GPU exact parity");
    REQUIRE_TRUE(nc_changed && perr < 1.0e-6 && max_nc_err < 1.0e-12 && max_def_err < 5.0e-5,
                 "Adaptive FS TR CPU/GPU parity & active nc adaptation");
    std::printf("  [Adaptive FS-TR K=%d] param_err=%.2e | nc_err=%.2e | nc_final=%.4e OK\n", use_geo ? 2 : 1, perr,
                max_nc_err, st_gpu.adaptive_nc);
  }

  // Part C: GPU FP32 BF16-Ring + 2-pt Self-Curvature + MAD Outlier Clip (1e5 spike) + Comparative Guard:
  {
    EkSpringConfig fcfg = make_cfg(4, true, true, true, true);
    fcfg.geodesic_clip_mad = 5.0;
    fcfg.geodesic_max_ratio = 0.5;
    const auto init_f = to_vec_T<float>(init_p);
    DeviceBuffer<float> d_p;
    d_p.upload(init_f.data(), P, ctx.stream());
    GpuEkSpringOptimizer<float> gpu_opt(fcfg, blocks, P, &ctx, d_p.data());
    DeviceBuffer<float> d_g(P), d_O(r * P);

    bool inject_now = false;
    EkSpringStepHooks<float> fh{};
    fh.geo_vjp_walkers = B_geo;
    auto eval_lp_f = [&c_mat, &a_vec, &w_diag, P](CudaContext& c, std::size_t n_w, std::size_t npts,
                                                  const float* const* pl, float* const* lpl, bool inject_outlier) {
      std::vector<float> hp(P), hlp(n_w);
      for (std::size_t k = 0; k < npts; ++k) {
        FERMINET_CUDA_CHECK(cudaMemcpyAsync(hp.data(), pl[k], P * sizeof(float), cudaMemcpyDeviceToHost, c.stream()));
        c.synchronize();
        double q = 0.0;
        for (std::size_t j = 0; j < P; ++j)
          q += w_diag[j] * hp[j] * hp[j];
        for (std::size_t b = 0; b < n_w; ++b) {
          double lin = 0.0;
          const double* cb = c_mat.data() + b * P;
          for (std::size_t j = 0; j < P; ++j)
            lin += cb[j] * hp[j];
          hlp[b] = static_cast<float>(lin + 0.5 * a_vec[b] * q);
        }
        if (inject_outlier && k == 1 && n_w == B_geo)
          hlp[0] += 1.0e5f;
        FERMINET_CUDA_CHECK(
            cudaMemcpyAsync(lpl[k], hlp.data(), n_w * sizeof(float), cudaMemcpyHostToDevice, c.stream()));
      }
    };
    fh.sub_multi_fn = [eval_lp_f, r](CudaContext& c, std::size_t npts, const float* const* pl, float* const* lpl) {
      eval_lp_f(c, r, npts, pl, lpl, false);
    };
    fh.geo_vjp_multi_fn = [eval_lp_f, B_geo, &inject_now](CudaContext& c, std::size_t npts, const float* const* pl,
                                                          float* const* lpl) {
      eval_lp_f(c, B_geo, npts, pl, lpl, inject_now);
    };
    fh.geo_vjp_grad_fn = [&c_mat, &a_vec, &w_diag, P, B_geo, &d_p](CudaContext& c, const float* d_w, float* d_g_out) {
      std::vector<float> hp(P), hw(B_geo), hg(P, 0.0f);
      FERMINET_CUDA_CHECK(
          cudaMemcpyAsync(hp.data(), d_p.data(), P * sizeof(float), cudaMemcpyDeviceToHost, c.stream()));
      FERMINET_CUDA_CHECK(cudaMemcpyAsync(hw.data(), d_w, B_geo * sizeof(float), cudaMemcpyDeviceToHost, c.stream()));
      c.synchronize();
      for (std::size_t b = 0; b < B_geo; ++b) {
        const double wb = hw[b];
        const double* cb = c_mat.data() + b * P;
        const double ab = a_vec[b];
        for (std::size_t j = 0; j < P; ++j) {
          hg[j] += static_cast<float>(wb * (cb[j] + ab * w_diag[j] * hp[j]));
        }
      }
      FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_g_out, hg.data(), P * sizeof(float), cudaMemcpyHostToDevice, c.stream()));
    };
    for (int s = 0; s < 6; ++s) {
      inject_now = (s == 5);
      const auto gf = to_vec_T<float>(gs[s]);
      std::vector<float> of(r * P);
      for (std::size_t i = 0; i < r * P; ++i)
        of[i] = static_cast<float>(Os[s].data()[i]);
      d_g.upload(gf.data(), P, ctx.stream());
      d_O.upload(of.data(), r * P, ctx.stream());
      const auto st = gpu_opt.step_from_subsample(ctx, d_p.data(), d_g.data(), d_O.matrix_view(r, P), {}, B_geo, -10.0,
                                                  0.5 + 0.02 * s, false, {}, 0, {}, {}, fh);
      REQUIRE_TRUE(!st.nan_rolled_back && std::isfinite(st.step_norm) && std::isfinite(st.rnc.d2_norm_sq),
                   "GPU FP32 BF16-ring Self2pt VJP + MAD clip + Adaptive FS-TR finite");
    }

    // Explicit MAD clipping norm comparison (`clip_mad = 5.0` vs `clip_mad = 0.0` vs clean baseline)
    // under an injected 1e5f outlier spike (unguarded + unclamped max_ratio so raw d2 norm is visible):
    auto run_fp32_outlier_probe = [&](double clip_mad, bool inject_spike) {
      EkSpringConfig mcfg = make_cfg(4, true, true, false, false);
      mcfg.geodesic_clip_mad = clip_mad;
      mcfg.geodesic_max_ratio = 1.0e6;
      mcfg.geodesic_guard.min_ess = 0.0;
      mcfg.geodesic_guard.max_defect = 0.0;
      DeviceBuffer<float> d_pm;
      d_pm.upload(init_f.data(), P, ctx.stream());
      GpuEkSpringOptimizer<float> mopt(mcfg, blocks, P, &ctx, d_pm.data());
      DeviceBuffer<float> d_gm(P), d_Om(r * P);
      bool spike_flag = false;
      EkSpringStepHooks<float> mh{};
      mh.geo_vjp_walkers = B_geo;
      mh.geo_vjp_multi_fn = [eval_lp_f, B_geo, &spike_flag](CudaContext& c, std::size_t npts, const float* const* pl,
                                                            float* const* lpl) {
        eval_lp_f(c, B_geo, npts, pl, lpl, spike_flag);
      };
      mh.geo_vjp_grad_fn = [&c_mat, &a_vec, &w_diag, P, B_geo, &d_pm](CudaContext& c, const float* d_w,
                                                                      float* d_g_out) {
        std::vector<float> hp(P), hw(B_geo), hg(P, 0.0f);
        FERMINET_CUDA_CHECK(
            cudaMemcpyAsync(hp.data(), d_pm.data(), P * sizeof(float), cudaMemcpyDeviceToHost, c.stream()));
        FERMINET_CUDA_CHECK(cudaMemcpyAsync(hw.data(), d_w, B_geo * sizeof(float), cudaMemcpyDeviceToHost, c.stream()));
        c.synchronize();
        for (std::size_t b = 0; b < B_geo; ++b) {
          const double wb = hw[b];
          const double* cb = c_mat.data() + b * P;
          const double ab = a_vec[b];
          for (std::size_t j = 0; j < P; ++j) {
            hg[j] += static_cast<float>(wb * (cb[j] + ab * w_diag[j] * hp[j]));
          }
        }
        FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_g_out, hg.data(), P * sizeof(float), cudaMemcpyHostToDevice, c.stream()));
      };
      OptimizerStepStats last_st{};
      for (int s = 0; s < 6; ++s) {
        spike_flag = (inject_spike && s == 5);
        const auto gf = to_vec_T<float>(gs[s]);
        std::vector<float> of(r * P);
        for (std::size_t i = 0; i < r * P; ++i)
          of[i] = static_cast<float>(Os[s].data()[i]);
        d_gm.upload(gf.data(), P, ctx.stream());
        d_Om.upload(of.data(), r * P, ctx.stream());
        last_st = mopt.step_from_subsample(ctx, d_pm.data(), d_gm.data(), d_Om.matrix_view(r, P), {}, B_geo, -10.0,
                                           0.5 + 0.02 * s, false, {}, 0, {}, {}, mh);
      }
      return last_st;
    };
    const auto st_clean = run_fp32_outlier_probe(5.0, false);
    const auto st_clip = run_fp32_outlier_probe(5.0, true);
    const auto st_unclip = run_fp32_outlier_probe(0.0, true);
    const double d2_clean = std::sqrt(std::max(st_clean.rnc.d2_norm_sq, 0.0));
    const double d2_clip = std::sqrt(std::max(st_clip.rnc.d2_norm_sq, 0.0));
    const double d2_unclip = std::sqrt(std::max(st_unclip.rnc.d2_norm_sq, 0.0));
    REQUIRE_TRUE(!st_clip.nan_rolled_back && std::isfinite(d2_clip) && std::isfinite(d2_unclip) && d2_clean > 1.0e-6 &&
                     d2_clip < 0.01 * d2_unclip && d2_clip < 5.0 * d2_clean,
                 "FP32 MAD clip_mad=5.0 must strictly bound geodesic norm under 1e5 outlier vs clip_mad=0.0");

    // Active comparative tangent guard rejection (`geodesic_compare_tangent = true` rejects worse geodesic):
    {
      EkSpringConfig c_tan = make_cfg(1, false, true, false, false);
      c_tan.geodesic_max_ratio = 0.5;
      DeviceBuffer<float> d_pt;
      d_pt.upload(init_f.data(), P, ctx.stream());
      GpuEkSpringOptimizer<float> opt_t(c_tan, blocks, P, &ctx, d_pt.data());
      const auto gf0 = to_vec_T<float>(gs[0]);
      std::vector<float> of0(r * P);
      for (std::size_t i = 0; i < r * P; ++i)
        of0[i] = static_cast<float>(Os[0].data()[i]);
      d_g.upload(gf0.data(), P, ctx.stream());
      d_O.upload(of0.data(), r * P, ctx.stream());
      opt_t.step_from_subsample(ctx, d_pt.data(), d_g.data(), d_O.matrix_view(r, P), {}, B_geo, -10.0, 0.5);
      const auto p_tan_f64 = download_as_f64(ctx, d_pt);

      std::vector<double> u1_f(P, 0.0);
      double a1_f = 0.0;
      for (std::size_t j = 0; j < P; ++j) {
        u1_f[j] = p_tan_f64[j] - static_cast<double>(init_f[j]);
        a1_f += u1_f[j] * u1_f[j];
      }
      a1_f = std::sqrt(a1_f);
      REQUIRE_TRUE(a1_f > 1.0e-6, "FP32 comparative guard needs non-zero tangent step");
      for (std::size_t j = 0; j < P; ++j)
        u1_f[j] /= a1_f;

      // Measure exact d2_perp_sq from an unguarded K=2 shadow run so penalty puts defect2 right in (1, 10):
      double d2_perp_sq_ref = 0.0;
      {
        EkSpringConfig c_ug = make_cfg(1, true, true, false, false);
        c_ug.geodesic_max_ratio = 0.5;
        c_ug.geodesic_clip_mad = 5.0;
        c_ug.geodesic_guard.min_ess = 0.0;
        c_ug.geodesic_guard.max_defect = 0.0;
        DeviceBuffer<float> d_pu;
        d_pu.upload(init_f.data(), P, ctx.stream());
        GpuEkSpringOptimizer<float> opt_u(c_ug, blocks, P, &ctx, d_pu.data());
        EkSpringStepHooks<float> uh{};
        uh.geo_vjp_walkers = B_geo;
        uh.geo_vjp_multi_fn = [eval_lp_f, B_geo](CudaContext& c, std::size_t npts, const float* const* pl,
                                                 float* const* lpl) { eval_lp_f(c, B_geo, npts, pl, lpl, false); };
        uh.geo_vjp_grad_fn = [&c_mat, &a_vec, &w_diag, P, B_geo, &d_pu](CudaContext& c, const float* d_w,
                                                                        float* d_g_out) {
          std::vector<float> hp(P), hw(B_geo), hg(P, 0.0f);
          FERMINET_CUDA_CHECK(
              cudaMemcpyAsync(hp.data(), d_pu.data(), P * sizeof(float), cudaMemcpyDeviceToHost, c.stream()));
          FERMINET_CUDA_CHECK(
              cudaMemcpyAsync(hw.data(), d_w, B_geo * sizeof(float), cudaMemcpyDeviceToHost, c.stream()));
          c.synchronize();
          for (std::size_t b = 0; b < B_geo; ++b) {
            const double wb = hw[b];
            const double* cb = c_mat.data() + b * P;
            const double ab = a_vec[b];
            for (std::size_t j = 0; j < P; ++j) {
              hg[j] += static_cast<float>(wb * (cb[j] + ab * w_diag[j] * hp[j]));
            }
          }
          FERMINET_CUDA_CHECK(
              cudaMemcpyAsync(d_g_out, hg.data(), P * sizeof(float), cudaMemcpyHostToDevice, c.stream()));
        };
        opt_u.step_from_subsample(ctx, d_pu.data(), d_g.data(), d_O.matrix_view(r, P), {}, B_geo, -10.0, 0.5, false, {},
                                  0, {}, {}, uh);
        const auto p_u_f64 = download_as_f64(ctx, d_pu);
        double d_par = 0.0, d_sq = 0.0;
        for (std::size_t j = 0; j < P; ++j) {
          const double dv = p_u_f64[j] - static_cast<double>(init_f[j]);
          d_par += dv * u1_f[j];
          d_sq += dv * dv;
        }
        d2_perp_sq_ref = std::max(d_sq - d_par * d_par, 0.0);
        REQUIRE_TRUE(d2_perp_sq_ref > 1.0e-12, "FP32 comparative guard needs non-collinear delta2");
      }
      const double perp_pen_coeff = 0.15 / d2_perp_sq_ref;

      // Guard callback: exact linear `O_sub * d` along `delta1` (defect1 ~ 0) + calibrated penalty off `u1` (defect2 ~
      // 3):
      auto run_cmp_case = [&](bool cmp_tan, std::vector<double>& p_out) {
        EkSpringConfig c_cmp = make_cfg(1, true, true, cmp_tan, false);
        c_cmp.geodesic_max_ratio = 0.5;
        c_cmp.geodesic_clip_mad = 5.0;
        c_cmp.geodesic_guard.min_ess = 0.1;
        c_cmp.geodesic_guard.max_defect = 50.0;
        DeviceBuffer<float> d_pc;
        d_pc.upload(init_f.data(), P, ctx.stream());
        GpuEkSpringOptimizer<float> opt_c(c_cmp, blocks, P, &ctx, d_pc.data());
        EkSpringStepHooks<float> ch{};
        ch.geo_vjp_walkers = B_geo;
        ch.geo_vjp_multi_fn = [eval_lp_f, B_geo](CudaContext& c, std::size_t npts, const float* const* pl,
                                                 float* const* lpl) { eval_lp_f(c, B_geo, npts, pl, lpl, false); };
        ch.geo_vjp_grad_fn = [&c_mat, &a_vec, &w_diag, P, B_geo, &d_pc](CudaContext& c, const float* d_w,
                                                                        float* d_g_out) {
          std::vector<float> hp(P), hw(B_geo), hg(P, 0.0f);
          FERMINET_CUDA_CHECK(
              cudaMemcpyAsync(hp.data(), d_pc.data(), P * sizeof(float), cudaMemcpyDeviceToHost, c.stream()));
          FERMINET_CUDA_CHECK(
              cudaMemcpyAsync(hw.data(), d_w, B_geo * sizeof(float), cudaMemcpyDeviceToHost, c.stream()));
          c.synchronize();
          for (std::size_t b = 0; b < B_geo; ++b) {
            const double wb = hw[b];
            const double* cb = c_mat.data() + b * P;
            const double ab = a_vec[b];
            for (std::size_t j = 0; j < P; ++j) {
              hg[j] += static_cast<float>(wb * (cb[j] + ab * w_diag[j] * hp[j]));
            }
          }
          FERMINET_CUDA_CHECK(
              cudaMemcpyAsync(d_g_out, hg.data(), P * sizeof(float), cudaMemcpyHostToDevice, c.stream()));
        };
        ch.sub_multi_fn = [&Os, &init_f, &u1_f, P, r, perp_pen_coeff](CudaContext& c, std::size_t npts,
                                                                      const float* const* pl, float* const* lpl) {
          std::vector<float> hp(P), hlp(r);
          for (std::size_t k = 0; k < npts; ++k) {
            FERMINET_CUDA_CHECK(
                cudaMemcpyAsync(hp.data(), pl[k], P * sizeof(float), cudaMemcpyDeviceToHost, c.stream()));
            c.synchronize();
            double d_par = 0.0, d_sq = 0.0;
            std::vector<double> dv(P);
            for (std::size_t j = 0; j < P; ++j) {
              dv[j] = static_cast<double>(hp[j]) - static_cast<double>(init_f[j]);
              d_par += dv[j] * u1_f[j];
              d_sq += dv[j] * dv[j];
            }
            const double d_perp_sq = std::max(d_sq - d_par * d_par, 0.0);
            for (std::size_t i = 0; i < r; ++i) {
              double lin = 0.0;
              const double* row = Os[0].matrix_view().row_ptr(i);
              for (std::size_t j = 0; j < P; ++j)
                lin += row[j] * dv[j];
              const double sgn = (i % 2 == 0) ? +1.0 : -1.0;
              hlp[i] = static_cast<float>(lin + sgn * perp_pen_coeff * d_perp_sq);
            }
            FERMINET_CUDA_CHECK(
                cudaMemcpyAsync(lpl[k], hlp.data(), r * sizeof(float), cudaMemcpyHostToDevice, c.stream()));
          }
        };
        const auto st = opt_c.step_from_subsample(ctx, d_pc.data(), d_g.data(), d_O.matrix_view(r, P), {}, B_geo, -10.0,
                                                  0.5, false, {}, 0, {}, {}, ch);
        p_out = download_as_f64(ctx, d_pc);
        return st;
      };
      std::vector<double> p_nocmp, p_cmp;
      const auto st_nocmp = run_cmp_case(false, p_nocmp);
      const auto st_cmp = run_cmp_case(true, p_cmp);
      REQUIRE_TRUE(st_nocmp.rnc.backtracks == 0 && st_nocmp.rnc.accel_scale > 0.0,
                   "FP32 loose guard without compare_tangent accepts geodesic");
      REQUIRE_TRUE(st_cmp.rnc.backtracks == 1 && st_cmp.rnc.accel_scale == 0.0 &&
                       max_abs_diff(p_cmp.data(), p_tan_f64.data(), P) < 1.0e-5,
                   "FP32 geodesic_compare_tangent=true must actively reject worse geodesic and fall back to tangent");
    }
    std::printf("  [VJP Self2pt FP32 BF16-Ring + MAD clip (%.2e vs %.2e, clean=%.2e) + Comparative Rejection] OK\n",
                d2_clip, d2_unclip, d2_clean);
  }

  // Part D: Lazy `geodesic_min_fs_norm` skip gate parity on CPU & GPU:
  {
    EkSpringConfig c_gated = make_cfg(4, true, true, false, false);
    c_gated.geodesic_min_fs_norm = 10.0;
    EkSpringConfig c_off = make_cfg(4, false, false, false, false);
    std::vector<double> p_off = init_p, p_cpu_g = init_p;
    EkSpringOptimizer opt_off(c_off, blocks, P, p_off.data());
    EkSpringOptimizer opt_cpu_g(c_gated, blocks, P, p_cpu_g.data());
    DeviceBuffer<double> d_p_g;
    d_p_g.upload(init_p.data(), P, ctx.stream());
    GpuEkSpringOptimizer<double> opt_gpu_g(c_gated, blocks, P, &ctx, d_p_g.data());
    DeviceBuffer<double> d_g(P), d_O(r * P);
    for (int s = 0; s < 4; ++s) {
      d_g.upload(gs[s].data(), P, ctx.stream());
      d_O.upload(Os[s].data(), r * P, ctx.stream());
      auto hooks = make_hooks_f64(d_p_g.data(), false, d_O.matrix_view(r, P));
      opt_off.step_from_subsample(p_off.data(), gs[s].data(), Os[s].matrix_view(), {}, B_geo, false, -10.0,
                                  0.5 + 0.02 * s);
      const auto sc = opt_cpu_g.step_from_subsample(p_cpu_g.data(), gs[s].data(), Os[s].matrix_view(), {}, B_geo, false,
                                                    -10.0, 0.5 + 0.02 * s, nullptr, nullptr, &cpu_curve);
      const auto sg = opt_gpu_g.step_from_subsample(ctx, d_p_g.data(), d_g.data(), d_O.matrix_view(r, P), {}, B_geo,
                                                    -10.0, 0.5 + 0.02 * s, false, {}, 0, {}, {}, hooks);
      REQUIRE_TRUE(sc.rnc.accel_scale == 0.0 && sg.rnc.accel_scale == 0.0,
                   "Lazy geodesic_min_fs_norm gate skips RNC identically on CPU & GPU");
    }
    const auto p_gpu_g = download_as_f64(ctx, d_p_g);
    REQUIRE_TRUE(
        max_abs_diff(p_cpu_g.data(), p_off.data(), P) == 0.0 && max_abs_diff(p_gpu_g.data(), p_off.data(), P) < 1.0e-11,
        "Lazy-gated RNC matches use_geodesic=false identically");
    std::printf("  [VJP Geodesic Lazy FS-Norm Gate CPU/GPU] OK\n");
  }
}

// =============================================================================
// Test 9: Independent Analytical Fubini-Study Metric & Christoffel Geodesic (CUDA FP64)
// =============================================================================

void test_analytical_fubini_study_and_christoffel_geodesic_gpu(CudaContext& ctx) {
  // Exact 16-point equal-weight Gaussian quadrature matching E[z^m] for m=1..5 to 1e-15:
  const double v2[6] = {0.05, 0.15, 0.25, 0.40, 0.60, 0.85};
  double s1 = 0.0, s2 = 0.0;
  for (double u2 : v2) {
    s1 += u2;
    s2 += u2 * u2;
  }
  const double rem1 = 8.0 - s1;
  const double rem2 = 24.0 - s2;
  const double prod = 0.5 * (rem1 * rem1 - rem2);
  const double disc = std::sqrt(rem1 * rem1 - 4.0 * prod);
  const double pos_u[8] = {std::sqrt(v2[0]),
                           std::sqrt(v2[1]),
                           std::sqrt(v2[2]),
                           std::sqrt(v2[3]),
                           std::sqrt(v2[4]),
                           std::sqrt(v2[5]),
                           std::sqrt(0.5 * (rem1 - disc)),
                           std::sqrt(0.5 * (rem1 + disc))};
  std::vector<double> zs;
  zs.reserve(16);
  for (int i = 0; i < 8; ++i) {
    zs.push_back(-pos_u[i]);
    zs.push_back(+pos_u[i]);
  }
  const std::size_t B = zs.size();
  const std::size_t P = 2;
  const double inv_b = 1.0 / static_cast<double>(B);

  const double th0_star = 0.3;
  const double th1_star = -0.4;
  const double alpha_star = std::exp(th0_star + 0.5 * th1_star);
  const double mu_star = th1_star + 0.5 * th0_star * th0_star;
  const double sigma = 1.0 / std::sqrt(2.0 * alpha_star);
  const double omega = 1.5;
  const double eta = 0.05;

  const double a[2] = {1.0, 0.5};
  const double m[2] = {th0_star, 1.0};
  double g_mat[2][2]{};
  for (int i = 0; i < 2; ++i) {
    for (int j = 0; j < 2; ++j) {
      g_mat[i][j] = 0.125 * a[i] * a[j] + 0.5 * alpha_star * m[i] * m[j];
    }
  }
  const double det_g = g_mat[0][0] * g_mat[1][1] - g_mat[0][1] * g_mat[1][0];
  double g_inv[2][2]{
      {g_mat[1][1] / det_g, -g_mat[0][1] / det_g},
      {-g_mat[1][0] / det_g, g_mat[0][0] / det_g},
  };

  std::vector<double> grad_exact(2, 0.0);
  for (int i = 0; i < 2; ++i) {
    grad_exact[i] =
        0.5 * ((0.25 * alpha_star - 0.25 * omega * omega / alpha_star) * a[i] + omega * omega * mu_star * m[i]);
  }
  double delta1_exact[2]{
      -eta * (g_inv[0][0] * grad_exact[0] + g_inv[0][1] * grad_exact[1]),
      -eta * (g_inv[1][0] * grad_exact[0] + g_inv[1][1] * grad_exact[1]),
  };
  const double d1_ref_norm = std::hypot(delta1_exact[0], delta1_exact[1]);

  std::vector<double> xs(B, 0.0);
  for (std::size_t b = 0; b < B; ++b)
    xs[b] = mu_star + sigma * zs[b];

  std::vector<ParamBlockMeta> blocks = {
      ParamBlockMeta{"gaussian/params", 0, 2, 0, 0, 1, false, 0, false, ParamBlockType::Diagonal, {2}}};

  for (double kappa : {0.0, 1.5}) {
    auto eval_lp_host = [&xs, th0_star, mu_star, kappa, B](const double* th, double* lp_out) {
      const double alpha = std::exp(th[0] + 0.5 * th[1]);
      const double mu = th[1] + 0.5 * th[0] * th[0];
      const double dt0 = th[0] - th0_star;
      for (std::size_t b = 0; b < B; ++b) {
        const double d = xs[b] - mu;
        const double ds = xs[b] - mu_star;
        lp_out[b] = -0.5 * alpha * d * d + (kappa / 6.0) * dt0 * dt0 * ds * ds * ds;
      }
    };
    auto eval_score_host = [&xs, th0_star, mu_star, kappa, B](const double* th, double* O_out) {
      const double alpha = std::exp(th[0] + 0.5 * th[1]);
      const double mu = th[1] + 0.5 * th[0] * th[0];
      const double dt0 = th[0] - th0_star;
      for (std::size_t b = 0; b < B; ++b) {
        const double d = xs[b] - mu;
        const double ds = xs[b] - mu_star;
        O_out[2 * b + 0] = -0.5 * alpha * d * d + alpha * d * th[0] + (kappa / 3.0) * dt0 * ds * ds * ds;
        O_out[2 * b + 1] = -0.25 * alpha * d * d + alpha * d;
      }
    };

    const std::vector<double> th_star = {th0_star, th1_star};
    std::vector<double> O_host(B * P, 0.0);
    eval_score_host(th_star.data(), O_host.data());

    // Closed-form Christoffel acceleration Delta_2^k = -Gamma^k_{ij} Delta_1^i Delta_1^j:
    double gamma_lower[2][2][2]{};
    for (int k = 0; k < 2; ++k) {
      for (int i = 0; i < 2; ++i) {
        for (int j = 0; j < 2; ++j) {
          const double d00 = (i == 0 && j == 0) ? 1.0 : 0.0;
          gamma_lower[k][i][j] = 0.125 * a[k] * a[i] * a[j] +
                                 0.5 * alpha_star * m[k] * (a[i] * m[j] + a[j] * m[i] + d00) +
                                 (kappa / (4.0 * alpha_star)) * m[k] * d00;
        }
      }
    }
    double delta2_exact[2] = {0.0, 0.0};
    for (int k = 0; k < 2; ++k) {
      for (int i = 0; i < 2; ++i) {
        for (int j = 0; j < 2; ++j) {
          const double gk = g_inv[k][0] * gamma_lower[0][i][j] + g_inv[k][1] * gamma_lower[1][i][j];
          delta2_exact[k] -= gk * delta1_exact[i] * delta1_exact[j];
        }
      }
    }
    const double d2_ref_norm = std::hypot(delta2_exact[0], delta2_exact[1]);

    EkSpringConfig base_cfg;
    base_cfg.subsample_size = B;
    base_cfg.centered_marginal_kfac = false;
    base_cfg.alpha = {1.0, AlphaScheduleMode::Fixed, 1.0, 1.0, 10000.0};
    base_cfg.damping = {1.0e-2, DampingMode::Fixed, 1.0e-2, 100.0, 0.0, 10000.0, 1.0e-3, 0.95};
    base_cfg.use_ekfac = false;
    base_cfg.use_pi_damping = false;
    base_cfg.momentum = {0.0, 0.0, 0};
    base_cfg.momentum_gain_mode = MomentumGainMode::Calibrated;
    base_cfg.trust_region_mode = TrustRegionMetric::None;
    base_cfg.use_oos_trust_region = false;
    base_cfg.lr = {eta, 0.0, 10000.0};
    base_cfg.ring_slots = 1;
    base_cfg.geodesic_clip_mad = 0.0;
    base_cfg.geodesic_damping = 0.0;
    base_cfg.geodesic_self_curvature = true;
    base_cfg.geodesic_warmup_steps = 0;
    base_cfg.geodesic_max_ratio = 100.0;
    base_cfg.geodesic_guard.min_ess = 0.0;
    base_cfg.geodesic_guard.max_defect = 0.0;

    DeviceBuffer<double> d_g, d_O;
    d_g.upload(grad_exact.data(), P, ctx.stream());
    d_O.upload(O_host.data(), B * P, ctx.stream());

    // 1. Natural gradient step (K=1) on CUDA FP64:
    EkSpringConfig cfg_k1 = base_cfg;
    cfg_k1.use_geodesic = false;
    DeviceBuffer<double> d_p1;
    d_p1.upload(th_star.data(), P, ctx.stream());
    GpuEkSpringOptimizer<double> gpu_k1(cfg_k1, blocks, P, &ctx, d_p1.data());
    gpu_k1.step_from_subsample(ctx, d_p1.data(), d_g.data(), d_O.matrix_view(B, P), {}, B, 0.0, 0.1);
    const auto p_k1 = download_as_f64(ctx, d_p1);
    const double d1_meas[2] = {p_k1[0] - th0_star, p_k1[1] - th1_star};
    const double d1_rel_err = std::hypot(d1_meas[0] - delta1_exact[0], d1_meas[1] - delta1_exact[1]) / d1_ref_norm;
    REQUIRE_TRUE(d1_rel_err < 1.0e-5,
                 "CUDA GpuEkSpringOptimizer<double> natural gradient must match -eta * g^{-1} grad");

    // 2. 2nd-order RNC geodesic acceleration (K=2) on BOTH VJP and Subsample paths:
    for (bool use_vjp : {false, true}) {
      EkSpringConfig cfg_k2 = base_cfg;
      cfg_k2.use_geodesic = true;
      cfg_k2.geodesic_full_batch_vjp = use_vjp;
      DeviceBuffer<double> d_p2;
      d_p2.upload(th_star.data(), P, ctx.stream());
      GpuEkSpringOptimizer<double> gpu_k2(cfg_k2, blocks, P, &ctx, d_p2.data());

      EkSpringStepHooks<double> gh{};
      auto multi_eval = [eval_lp_host, B, P](CudaContext& c, std::size_t npts, const double* const* pl,
                                             double* const* lpl) {
        std::vector<double> hp(P), hlp(B);
        for (std::size_t k = 0; k < npts; ++k) {
          FERMINET_CUDA_CHECK(
              cudaMemcpyAsync(hp.data(), pl[k], P * sizeof(double), cudaMemcpyDeviceToHost, c.stream()));
          c.synchronize();
          eval_lp_host(hp.data(), hlp.data());
          FERMINET_CUDA_CHECK(
              cudaMemcpyAsync(lpl[k], hlp.data(), B * sizeof(double), cudaMemcpyHostToDevice, c.stream()));
        }
      };
      gh.sub_multi_fn = multi_eval;
      if (use_vjp) {
        gh.geo_vjp_walkers = B;
        gh.geo_vjp_multi_fn = multi_eval;
        gh.geo_vjp_grad_fn = [&O_host, B, P](CudaContext& c, const double* d_w, double* d_out) {
          std::vector<double> hw(B), hg(P, 0.0);
          FERMINET_CUDA_CHECK(cudaMemcpyAsync(hw.data(), d_w, B * sizeof(double), cudaMemcpyDeviceToHost, c.stream()));
          c.synchronize();
          for (std::size_t b = 0; b < B; ++b) {
            hg[0] += hw[b] * O_host[2 * b + 0];
            hg[1] += hw[b] * O_host[2 * b + 1];
          }
          FERMINET_CUDA_CHECK(
              cudaMemcpyAsync(d_out, hg.data(), P * sizeof(double), cudaMemcpyHostToDevice, c.stream()));
        };
      }
      const auto st_k2 = gpu_k2.step_from_subsample(ctx, d_p2.data(), d_g.data(), d_O.matrix_view(B, P), {}, B, 0.0,
                                                    0.1, false, {}, 0, {}, {}, gh);
      const auto p_k2 = download_as_f64(ctx, d_p2);
      const double d2_meas[2] = {2.0 * (p_k2[0] - p_k1[0]), 2.0 * (p_k2[1] - p_k1[1])};
      const double d2_rel_err = std::hypot(d2_meas[0] - delta2_exact[0], d2_meas[1] - delta2_exact[1]) / d2_ref_norm;
      std::printf("  [Analytical FS+Christoffel CUDA kappa=%.1f %s] d1_rel=%.2e | d2_rel=%.2e\n", kappa,
                  use_vjp ? "VJP" : "Sub", d1_rel_err, d2_rel_err);
      REQUIRE_TRUE(std::abs(st_k2.rnc.accel_scale - 1.0) < 1.0e-12 && d2_rel_err < 5.0e-5,
                   "CUDA GpuEkSpringOptimizer<double> geodesic Delta_2 must match exact -Gamma^k_{ij} d1^i d1^j");
    }
    (void)inv_b;
  }
}

// =============================================================================
// Test 10: CUDA Disjoint OOS Guard + Adaptive FS-TR + Non-Finite OOS Protection
// =============================================================================

void test_cuda_oos_guard_and_nonfinite_oos(CudaContext& ctx) {
  const std::size_t P = 16;
  const std::size_t r = 8;
  const std::size_t r_oos = 16;
  std::vector<ParamBlockMeta> blocks = {
      ParamBlockMeta{"diag_oos_gpu", 0, P, 0, 0, 1, false, 0, false, ParamBlockType::Diagonal, {P}}};

  core::PCG64 rng(202610ULL);
  core::Tensor<double> O_sub({r, P}, false), O_oos({r_oos, P}, false);
  rng.fill_normal(O_sub.data(), O_sub.size(), 0.0, 0.25);
  rng.fill_normal(O_oos.data(), O_oos.size(), 0.0, 0.25);
  std::vector<double> g_all(P, 0.0), p0(P, 0.0);
  rng.fill_normal(g_all.data(), P, 0.0, 0.15);
  rng.fill_normal(p0.data(), P, 0.0, 0.2);

  DeviceBuffer<double> d_g, d_O_sub, d_O_oos;
  d_g.upload(g_all.data(), P, ctx.stream());
  d_O_sub.upload(O_sub.data(), r * P, ctx.stream());
  d_O_oos.upload(O_oos.data(), r_oos * P, ctx.stream());

  EkSpringConfig cfg;
  cfg.subsample_size = r;
  cfg.centered_marginal_kfac = true;
  cfg.ekfac_mode = EkfacMode::Raw;
  cfg.use_pi_damping = false;
  cfg.alpha = {0.25, AlphaScheduleMode::Fixed, 0.25, 1.0, 10000.0};
  cfg.damping = {1.0e-2, DampingMode::Fixed, 1.0e-2, 100.0, 0.0, 10000.0, 1.0e-3, 0.95};
  cfg.momentum = {0.0, 0.0, 0};
  cfg.momentum_gain_mode = MomentumGainMode::UnitEma;
  cfg.norm_anneal = {1.0e-3, 1.0e-3, 100};
  cfg.lr = {0.20, 0.0, 10000.0};
  cfg.use_oos_trust_region = true;
  cfg.oos_fs_scale = 2.2;
  cfg.use_geodesic = true;
  cfg.geodesic_self_curvature = true;
  cfg.geodesic_full_batch_vjp = true;
  cfg.geodesic_clip_mad = 0.0;
  cfg.geodesic_warmup_steps = 0;
  cfg.geodesic_max_ratio = 0.25;
  cfg.geodesic_compare_tangent = true;
  cfg.geodesic_guard.min_ess = 0.85;
  cfg.geodesic_guard.max_defect = 0.50;
  cfg.adaptive_fs_tr = true;
  cfg.adaptive_fs_nc_min = 2.0e-4;
  cfg.adaptive_fs_nc_max = 1.0e-2;
  cfg.adaptive_fs_target_defect = 0.25;
  cfg.adaptive_fs_min_ess = 0.80;
  cfg.adaptive_fs_grow = 1.25;
  cfg.adaptive_fs_shrink = 0.70;

  // Fixed VJP curvature model producing a clean non-collinear delta2:
  std::vector<double> w_curv(P, 0.0);
  for (std::size_t j = 0; j < P; ++j)
    w_curv[j] = 1.0 + 0.5 * std::sin(0.7 * static_cast<double>(j));
  std::vector<double> a_geo(r, 0.0);
  for (std::size_t i = 0; i < r; ++i)
    a_geo[i] = 20.0 * ((i % 2 == 0) ? +1.0 : -1.0);

  auto make_vjp_fns = [&](EkSpringStepHooks<double>& h) {
    h.geo_vjp_walkers = r;
    h.geo_vjp_multi_fn = [&O_sub, &p0, &w_curv, &a_geo, P, r](CudaContext& c, std::size_t npts, const double* const* pl,
                                                              double* const* lpl) {
      std::vector<double> hp(P), hlp(r);
      for (std::size_t k = 0; k < npts; ++k) {
        FERMINET_CUDA_CHECK(cudaMemcpyAsync(hp.data(), pl[k], P * sizeof(double), cudaMemcpyDeviceToHost, c.stream()));
        c.synchronize();
        double q = 0.0;
        std::vector<double> dv(P);
        for (std::size_t j = 0; j < P; ++j) {
          dv[j] = hp[j] - p0[j];
          q += w_curv[j] * dv[j] * dv[j];
        }
        for (std::size_t i = 0; i < r; ++i) {
          double lin = 0.0;
          const double* row = O_sub.matrix_view().row_ptr(i);
          for (std::size_t j = 0; j < P; ++j)
            lin += row[j] * dv[j];
          hlp[i] = lin + 0.5 * a_geo[i] * q;
        }
        FERMINET_CUDA_CHECK(
            cudaMemcpyAsync(lpl[k], hlp.data(), r * sizeof(double), cudaMemcpyHostToDevice, c.stream()));
      }
    };
    h.geo_vjp_grad_fn = [&O_sub, P, r](CudaContext& c, const double* d_w, double* d_out) {
      std::vector<double> hw(r), hg(P, 0.0);
      FERMINET_CUDA_CHECK(cudaMemcpyAsync(hw.data(), d_w, r * sizeof(double), cudaMemcpyDeviceToHost, c.stream()));
      c.synchronize();
      for (std::size_t i = 0; i < r; ++i) {
        const double* row = O_sub.matrix_view().row_ptr(i);
        for (std::size_t j = 0; j < P; ++j)
          hg[j] += hw[i] * row[j];
      }
      FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_out, hg.data(), P * sizeof(double), cudaMemcpyHostToDevice, c.stream()));
    };
  };

  // Shadow K=1 and unguarded K=2 runs (with disjoint OOS FD callback!) to extract (delta1, delta2):
  auto make_linear_multi = [&p0, P](const core::Tensor<double>& Om) {
    const std::size_t n = Om.dim(0);
    return [&Om, &p0, P, n](CudaContext& c, std::size_t npts, const double* const* pl, double* const* lpl) {
      std::vector<double> hp(P), hlp(n);
      for (std::size_t k = 0; k < npts; ++k) {
        FERMINET_CUDA_CHECK(cudaMemcpyAsync(hp.data(), pl[k], P * sizeof(double), cudaMemcpyDeviceToHost, c.stream()));
        c.synchronize();
        for (std::size_t i = 0; i < n; ++i) {
          double lin = 0.0;
          const double* row = Om.matrix_view().row_ptr(i);
          for (std::size_t j = 0; j < P; ++j)
            lin += row[j] * (hp[j] - p0[j]);
          hlp[i] = lin;
        }
        FERMINET_CUDA_CHECK(
            cudaMemcpyAsync(lpl[k], hlp.data(), n * sizeof(double), cudaMemcpyHostToDevice, c.stream()));
      }
    };
  };

  std::vector<double> p_k1, p_k2_raw;
  {
    EkSpringConfig c1 = cfg;
    c1.use_geodesic = false;
    c1.adaptive_fs_tr = false;
    DeviceBuffer<double> dp;
    dp.upload(p0.data(), P, ctx.stream());
    GpuEkSpringOptimizer<double> o1(c1, blocks, P, &ctx, dp.data());
    EkSpringStepHooks<double> h{};
    h.oos_multi_fn = make_linear_multi(O_oos);
    o1.step_from_subsample(ctx, dp.data(), d_g.data(), d_O_sub.matrix_view(r, P), {}, 32, -5.0, 0.5, false, {}, r_oos,
                           {}, {}, h);
    p_k1 = download_as_f64(ctx, dp);
  }
  {
    EkSpringConfig c2 = cfg;
    c2.geodesic_compare_tangent = false;
    c2.adaptive_fs_tr = false;
    c2.geodesic_guard.min_ess = 0.0;
    c2.geodesic_guard.max_defect = 0.0;
    DeviceBuffer<double> dp;
    dp.upload(p0.data(), P, ctx.stream());
    GpuEkSpringOptimizer<double> o2(c2, blocks, P, &ctx, dp.data());
    EkSpringStepHooks<double> h{};
    h.oos_multi_fn = make_linear_multi(O_oos);
    make_vjp_fns(h);
    o2.step_from_subsample(ctx, dp.data(), d_g.data(), d_O_sub.matrix_view(r, P), {}, 32, -5.0, 0.5, false, {}, r_oos,
                           {}, {}, h);
    p_k2_raw = download_as_f64(ctx, dp);
  }

  std::vector<double> d1(P), d2(P), u1(P), u_perp(P);
  double a1 = 0.0;
  for (std::size_t j = 0; j < P; ++j) {
    d1[j] = p_k1[j] - p0[j];
    d2[j] = 2.0 * (p_k2_raw[j] - p_k1[j]);
    a1 += d1[j] * d1[j];
  }
  a1 = std::sqrt(a1);
  for (std::size_t j = 0; j < P; ++j)
    u1[j] = d1[j] / a1;
  double d2_par = 0.0;
  for (std::size_t j = 0; j < P; ++j)
    d2_par += d2[j] * u1[j];
  double d2_perp_norm = 0.0;
  for (std::size_t j = 0; j < P; ++j) {
    u_perp[j] = d2[j] - d2_par * u1[j];
    d2_perp_norm += u_perp[j] * u_perp[j];
  }
  d2_perp_norm = std::sqrt(d2_perp_norm);
  REQUIRE_TRUE(a1 > 1.0e-5 && d2_perp_norm > 1.0e-5, "CUDA OOS guard test needs non-collinear d1/d2");
  for (std::size_t j = 0; j < P; ++j)
    u_perp[j] /= d2_perp_norm;
  const double b2 = 0.5 * d2_par;
  const double c2 = 0.5 * d2_perp_norm;

  // Homogeneous quadratic callback: exact 2-pt centered FD `j_oos == O_oos * v` + controllable defect1/defect2:
  auto make_ctrl_multi = [&](const core::Tensor<double>& Om, double bad_geo, double bad_tan,
                             double both_bad) -> GpuLogPsiMultiParamsFn<double> {
    const std::size_t n = Om.dim(0);
    const double ratio = (std::abs(a1 + b2) > 1.0e-15) ? (c2 / (a1 + b2)) : 0.0;
    return [&Om, &p0, &u1, &u_perp, P, n, ratio, bad_geo, bad_tan, both_bad](
               CudaContext& c, std::size_t npts, const double* const* pl, double* const* lpl) {
      std::vector<double> hp(P), hlp(n), dv(P);
      for (std::size_t k = 0; k < npts; ++k) {
        FERMINET_CUDA_CHECK(cudaMemcpyAsync(hp.data(), pl[k], P * sizeof(double), cudaMemcpyDeviceToHost, c.stream()));
        c.synchronize();
        double d_par = 0.0, d_perp = 0.0;
        for (std::size_t j = 0; j < P; ++j) {
          dv[j] = hp[j] - p0[j];
          d_par += dv[j] * u1[j];
          d_perp += dv[j] * u_perp[j];
        }
        const double tan_err = ratio * d_par - d_perp;
        const double quad = bad_geo * (d_perp * d_perp) + bad_tan * (tan_err * tan_err) + both_bad * (d_par * d_par);
        for (std::size_t i = 0; i < n; ++i) {
          double lin = 0.0;
          const double* row = Om.matrix_view().row_ptr(i);
          for (std::size_t j = 0; j < P; ++j)
            lin += row[j] * dv[j];
          const double sgn = (i % 2 == 0) ? +1.0 : -1.0;
          hlp[i] = lin + sgn * quad;
        }
        FERMINET_CUDA_CHECK(
            cudaMemcpyAsync(lpl[k], hlp.data(), n * sizeof(double), cudaMemcpyHostToDevice, c.stream()));
      }
    };
  };

  const double amp_bad_geo = 0.25 / (c2 * c2);
  const double tan_scale = (c2 * a1) / std::max(std::abs(a1 + b2), 1.0e-12);
  const double amp_bad_tan = 0.05 / (tan_scale * tan_scale);

  // Case 1: Subsample favors geodesic, disjoint OOS callback penalizes geodesic:
  {
    auto sub_fn = make_ctrl_multi(O_sub, 0.0, amp_bad_tan, 0.0);
    auto oos_fn = make_ctrl_multi(O_oos, amp_bad_geo, 0.0, 0.0);

    EkSpringConfig c_sub = cfg;
    c_sub.geodesic_oos_guard = false;
    DeviceBuffer<double> d_ps;
    d_ps.upload(p0.data(), P, ctx.stream());
    GpuEkSpringOptimizer<double> opt_sub(c_sub, blocks, P, &ctx, d_ps.data());
    EkSpringStepHooks<double> hs{};
    hs.sub_multi_fn = sub_fn;
    hs.oos_multi_fn = oos_fn;
    make_vjp_fns(hs);
    const auto st_sub = opt_sub.step_from_subsample(ctx, d_ps.data(), d_g.data(), d_O_sub.matrix_view(r, P), {}, 32,
                                                    -5.0, 0.5, false, {}, r_oos, {}, {}, hs);

    EkSpringConfig c_oos = cfg;
    c_oos.geodesic_oos_guard = true;
    DeviceBuffer<double> d_po;
    d_po.upload(p0.data(), P, ctx.stream());
    GpuEkSpringOptimizer<double> opt_oos(c_oos, blocks, P, &ctx, d_po.data());
    EkSpringStepHooks<double> ho{};
    ho.sub_multi_fn = sub_fn;
    ho.oos_multi_fn = oos_fn;
    make_vjp_fns(ho);
    const auto st_oos = opt_oos.step_from_subsample(ctx, d_po.data(), d_g.data(), d_O_sub.matrix_view(r, P), {}, 32,
                                                    -5.0, 0.5, false, {}, r_oos, {}, {}, ho);
    const auto p_oos_out = download_as_f64(ctx, d_po);

    REQUIRE_TRUE(st_sub.rnc.backtracks == 0 && st_sub.rnc.accel_scale > 0.0,
                 "CUDA geodesic_oos_guard=false accepts on clean subsample");
    REQUIRE_TRUE(st_oos.rnc.backtracks == 1 && st_oos.rnc.accel_scale == 0.0 && st_oos.oos_fs_norm > 0.0 &&
                     max_abs_diff(p_oos_out.data(), p_k1.data(), P) < 1.0e-11,
                 "CUDA geodesic_oos_guard=true must reject strictly from disjoint OOS callback");
  }

  // Case 2 (vice versa): Subsample penalizes geodesic, disjoint OOS callback favors geodesic:
  {
    auto sub_fn = make_ctrl_multi(O_sub, amp_bad_geo, 0.0, 0.0);
    auto oos_fn = make_ctrl_multi(O_oos, 0.0, amp_bad_tan, 0.0);

    EkSpringConfig c_sub = cfg;
    c_sub.geodesic_oos_guard = false;
    DeviceBuffer<double> d_ps;
    d_ps.upload(p0.data(), P, ctx.stream());
    GpuEkSpringOptimizer<double> opt_sub(c_sub, blocks, P, &ctx, d_ps.data());
    EkSpringStepHooks<double> hs{};
    hs.sub_multi_fn = sub_fn;
    hs.oos_multi_fn = oos_fn;
    make_vjp_fns(hs);
    const auto st_sub = opt_sub.step_from_subsample(ctx, d_ps.data(), d_g.data(), d_O_sub.matrix_view(r, P), {}, 32,
                                                    -5.0, 0.5, false, {}, r_oos, {}, {}, hs);

    EkSpringConfig c_oos = cfg;
    c_oos.geodesic_oos_guard = true;
    DeviceBuffer<double> d_po;
    d_po.upload(p0.data(), P, ctx.stream());
    GpuEkSpringOptimizer<double> opt_oos(c_oos, blocks, P, &ctx, d_po.data());
    EkSpringStepHooks<double> ho{};
    ho.sub_multi_fn = sub_fn;
    ho.oos_multi_fn = oos_fn;
    make_vjp_fns(ho);
    const auto st_oos = opt_oos.step_from_subsample(ctx, d_po.data(), d_g.data(), d_O_sub.matrix_view(r, P), {}, 32,
                                                    -5.0, 0.5, false, {}, r_oos, {}, {}, ho);
    const auto p_oos_out = download_as_f64(ctx, d_po);

    REQUIRE_TRUE(st_sub.rnc.backtracks == 1 && st_sub.rnc.accel_scale == 0.0,
                 "CUDA geodesic_oos_guard=false rejects on bad subsample");
    REQUIRE_TRUE(st_oos.rnc.backtracks == 0 && st_oos.rnc.accel_scale > 0.0 &&
                     max_abs_diff(p_oos_out.data(), p_k2_raw.data(), P) < 1.0e-11,
                 "CUDA geodesic_oos_guard=true accepts when disjoint OOS callback favors geodesic");
  }

  // Case 3: K=1 Adaptive FS-TR reacts strictly to disjoint OOS callback (not subsample):
  {
    const double amp_both = 0.25 / (a1 * a1);
    auto sub_clean = make_ctrl_multi(O_sub, 0.0, 0.0, 0.0);
    auto oos_bad = make_ctrl_multi(O_oos, 0.0, 0.0, amp_both);

    EkSpringConfig c_s = cfg;
    c_s.use_geodesic = false;
    c_s.geodesic_oos_guard = false;
    EkSpringConfig c_o = c_s;
    c_o.geodesic_oos_guard = true;

    DeviceBuffer<double> d_ps, d_po;
    d_ps.upload(p0.data(), P, ctx.stream());
    d_po.upload(p0.data(), P, ctx.stream());
    GpuEkSpringOptimizer<double> opt_s(c_s, blocks, P, &ctx, d_ps.data());
    GpuEkSpringOptimizer<double> opt_o(c_o, blocks, P, &ctx, d_po.data());
    EkSpringStepHooks<double> h{};
    h.sub_multi_fn = sub_clean;
    h.oos_multi_fn = oos_bad;
    opt_s.step_from_subsample(ctx, d_ps.data(), d_g.data(), d_O_sub.matrix_view(r, P), {}, 32, -5.0, 0.5, false, {},
                              r_oos, {}, {}, h);
    opt_o.step_from_subsample(ctx, d_po.data(), d_g.data(), d_O_sub.matrix_view(r, P), {}, 32, -5.0, 0.5, false, {},
                              r_oos, {}, {}, h);
    REQUIRE_TRUE(opt_s.download_state(ctx).adaptive_nc > cfg.norm_anneal.nc_init,
                 "CUDA Adaptive FS-TR grows nc on clean subsample when oos_guard=false");
    REQUIRE_TRUE(opt_o.download_state(ctx).adaptive_nc < cfg.norm_anneal.nc_init,
                 "CUDA Adaptive FS-TR shrinks nc on high-defect disjoint OOS when oos_guard=true");
  }

  // Case 4: Non-finite OOS values (BOTH FD callback AND explicit d_O_oos, BOTH NaN & +Inf):
  for (bool use_explicit : {false, true}) {
    for (double bad_val : {std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::infinity()}) {
      EkSpringConfig c_nf = cfg;
      c_nf.ring_slots = 4;
      c_nf.cov_warmup_steps = 0;
      c_nf.eig_update_every = 100;
      c_nf.use_geodesic = true;
      c_nf.geodesic_oos_guard = true;
      c_nf.adaptive_fs_tr = true;
      c_nf.norm_anneal = {2.0e-3, 2.0e-3, 100};

      DeviceBuffer<double> dp;
      dp.upload(p0.data(), P, ctx.stream());
      GpuEkSpringOptimizer<double> opt(c_nf, blocks, P, &ctx, dp.data());

      bool inject_bad = false;
      EkSpringStepHooks<double> h{};
      make_vjp_fns(h);
      h.oos_multi_fn = [&O_oos, &p0, &inject_bad, bad_val, P, r_oos](CudaContext& c, std::size_t npts,
                                                                     const double* const* pl, double* const* lpl) {
        std::vector<double> hp(P), hlp(r_oos);
        for (std::size_t k = 0; k < npts; ++k) {
          FERMINET_CUDA_CHECK(
              cudaMemcpyAsync(hp.data(), pl[k], P * sizeof(double), cudaMemcpyDeviceToHost, c.stream()));
          c.synchronize();
          for (std::size_t i = 0; i < r_oos; ++i) {
            double lin = 0.0;
            const double* row = O_oos.matrix_view().row_ptr(i);
            for (std::size_t j = 0; j < P; ++j)
              lin += row[j] * (hp[j] - p0[j]);
            hlp[i] = lin;
          }
          if (inject_bad && k == 0)
            hlp[2] = bad_val;
          FERMINET_CUDA_CHECK(
              cudaMemcpyAsync(lpl[k], hlp.data(), r_oos * sizeof(double), cudaMemcpyHostToDevice, c.stream()));
        }
      };

      // 2 clean steps to populate ring & adaptive_nc:
      for (int s = 0; s < 2; ++s) {
        opt.step_from_subsample(
            ctx, dp.data(), d_g.data(), d_O_sub.matrix_view(r, P), {}, 32, -5.0, 0.5, /*skip_eigen_refresh=*/(s > 0),
            use_explicit ? d_O_oos.matrix_view(r_oos, P) : ConstDeviceMatrixView<double>{}, r_oos, {}, {}, h);
      }
      REQUIRE_TRUE(opt.ring_count() == 2, "CUDA ring populated before non-finite OOS step");
      const auto p_before = download_as_f64(ctx, dp);
      const auto st_before = opt.download_state(ctx);

      core::Tensor<double> O_oos_bad = O_oos;
      O_oos_bad(2, 0) = bad_val;
      DeviceBuffer<double> d_O_bad;
      d_O_bad.upload(O_oos_bad.data(), r_oos * P, ctx.stream());
      inject_bad = !use_explicit;

      const auto st_bad = opt.step_from_subsample(
          ctx, dp.data(), d_g.data(), d_O_sub.matrix_view(r, P), {}, 32, -5.0, 0.5,
          /*skip_eigen_refresh=*/true, use_explicit ? d_O_bad.matrix_view(r_oos, P) : ConstDeviceMatrixView<double>{},
          r_oos, {}, {}, h);
      const auto p_after_bad = download_as_f64(ctx, dp);
      const auto st_after_bad = opt.download_state(ctx);

      REQUIRE_TRUE(st_bad.nan_rolled_back, "CUDA non-finite OOS must trigger safe nan_rolled_back=true");
      REQUIRE_TRUE(st_bad.trust_scale == 0.0 && st_bad.buffer_scale == 0.0 && st_bad.oos_fs_norm == 0.0 &&
                       st_bad.step_norm == 0.0 && st_bad.rnc.accel_scale == 0.0,
                   "CUDA non-finite OOS must zero step/trust/buffer scales and skip geodesic");
      REQUIRE_TRUE(max_abs_diff(p_after_bad.data(), p_before.data(), P) == 0.0,
                   "CUDA non-finite OOS must leave parameters completely untouched");
      REQUIRE_TRUE(opt.ring_count() == 0, "CUDA non-finite OOS must flush ring");
      REQUIRE_TRUE(st_after_bad.adaptive_nc < st_before.adaptive_nc,
                   "CUDA non-finite OOS must shrink adaptive_nc safely");

      // Next clean step must recover:
      inject_bad = false;
      const auto st_rec = opt.step_from_subsample(
          ctx, dp.data(), d_g.data(), d_O_sub.matrix_view(r, P), {}, 32, -5.0, 0.5,
          /*skip_eigen_refresh=*/true, use_explicit ? d_O_oos.matrix_view(r_oos, P) : ConstDeviceMatrixView<double>{},
          r_oos, {}, {}, h);
      const auto p_rec = download_as_f64(ctx, dp);
      REQUIRE_TRUE(!st_rec.nan_rolled_back && std::isfinite(st_rec.step_norm) &&
                       max_abs_diff(p_rec.data(), p_before.data(), P) > 1.0e-8,
                   "CUDA GpuEkSpringOptimizer must recover cleanly after non-finite OOS");
    }
  }

  // Case 5: Unified 10-MAD finite outlier parity between CPU & CUDA on explicit O_oos:
  {
    core::Tensor<double> O_oos_out = O_oos;
    for (std::size_t j = 0; j < P; ++j)
      O_oos_out(0, j) *= 1.0e5;
    DeviceBuffer<double> d_O_out;
    d_O_out.upload(O_oos_out.data(), r_oos * P, ctx.stream());

    EkSpringConfig c_par = cfg;
    c_par.use_geodesic = false;
    c_par.adaptive_fs_tr = false;
    std::vector<double> p_cpu = p0;
    EkSpringOptimizer opt_cpu(c_par, blocks, P, p_cpu.data());
    DeviceBuffer<double> d_pg;
    d_pg.upload(p0.data(), P, ctx.stream());
    GpuEkSpringOptimizer<double> opt_gpu(c_par, blocks, P, &ctx, d_pg.data());

    const auto sc = opt_cpu.step_from_subsample(p_cpu.data(), g_all.data(), O_sub.matrix_view(), {}, 32, false, -5.0,
                                                0.5, nullptr, nullptr, nullptr, false, O_oos_out.matrix_view(), {});
    const auto sg = opt_gpu.step_from_subsample(ctx, d_pg.data(), d_g.data(), d_O_sub.matrix_view(r, P), {}, 32, -5.0,
                                                0.5, false, d_O_out.matrix_view(r_oos, P));
    const auto p_gpu = download_as_f64(ctx, d_pg);
    REQUIRE_TRUE(!sg.nan_rolled_back && std::abs(sg.oos_fs_norm - sc.oos_fs_norm) < 1.0e-10 &&
                     max_abs_diff(p_gpu.data(), p_cpu.data(), P) < 1.0e-11,
                 "CUDA & CPU explicit O_oos 10-MAD winsorized variance must match (< 1e-10)");
  }
  std::printf("  [CUDA Disjoint OOS Guard + Adaptive FS-TR + Non-Finite OOS + 10-MAD Parity] OK\n");
}

// =============================================================================
// Test 11: CUDA Ring Incompatible->Compatible Re-Enable & m_diag Drift Auto-Flush
// =============================================================================

template <typename T>
void run_cuda_ring_reenable_and_drift_typed(CudaContext& ctx, const char* label) {
  const std::size_t P = 24;
  const std::size_t r = 8;
  std::vector<ParamBlockMeta> blocks = {
      ParamBlockMeta{"diag_ring_reg", 0, P, 0, 0, 1, false, 0, false, ParamBlockType::Diagonal, {P}}};
  core::PCG64 rng(202611ULL);
  std::vector<double> p0(P, 0.0), g0(P, 0.0);
  rng.fill_normal(p0.data(), P, 0.0, 0.2);
  rng.fill_normal(g0.data(), P, 0.0, 0.1);

  EkSpringConfig cfg;
  cfg.subsample_size = r;
  cfg.centered_marginal_kfac = true;
  cfg.ekfac_mode = EkfacMode::Raw;
  cfg.use_pi_damping = false;
  cfg.ring_slots = 4;
  cfg.cov_warmup_steps = 0;
  cfg.eig_update_every = 100;
  cfg.cov_update_every = 100;
  cfg.ekfac_ema_decay = 0.20;
  cfg.damping = {1.0e-3, DampingMode::Fixed, 1.0e-3, 100.0, 0.0, 10000.0, 1.0e-3, 0.95};
  cfg.ring_geodesic_sigma_fs = 0.0;
  cfg.ring_reset_fs_norm = 0.0;
  cfg.use_oos_trust_region = false;
  cfg.use_geodesic = false;

  core::Tensor<double> O_base({r, P}, false);
  rng.fill_normal(O_base.data(), O_base.size(), 0.0, 0.3);
  auto make_O = [&](double mult) {
    core::Tensor<double> O_s({r, P}, false);
    for (std::size_t idx = 0; idx < O_s.size(); ++idx) {
      O_s.data()[idx] = mult * (O_base.data()[idx] + 0.01 * rng.normal());
    }
    return O_s;
  };

  // Part A: Ring incompatible -> compatible re-enable regression with UNCHANGED (r, P):
  {
    const auto p_t = to_vec_T<T>(p0);
    const auto g_t = to_vec_T<T>(g0);
    DeviceBuffer<T> d_p, d_g, d_O(r * P);
    d_p.upload(p_t.data(), P, ctx.stream());
    d_g.upload(g_t.data(), P, ctx.stream());
    GpuEkSpringOptimizer<T> opt(cfg, blocks, P, &ctx, d_p.data());

    auto step_with_mult = [&](double mult, bool skip_eig) {
      const auto O_s = make_O(mult);
      std::vector<double> o_f64(O_s.data(), O_s.data() + r * P);
      const auto o_t = to_vec_T<T>(o_f64);
      d_O.upload(o_t.data(), r * P, ctx.stream());
      return opt.step_from_subsample(ctx, d_p.data(), d_g.data(), d_O.matrix_view(r, P), {}, 32, -5.0, 0.5, skip_eig);
    };

    step_with_mult(1.0, false);
    step_with_mult(1.0, true);
    REQUIRE_TRUE(opt.effective_ring_slots() == 4 && opt.ring_count() == 2,
                 "CUDA Ring active and accumulating before incompatible toggle");

    // Temporarily force !ring_compatible via ps_clip lifecycle override with identical (r, P):
    opt.set_lifecycle_overrides(/*active=*/true, /*use_history=*/false, /*history_len=*/0,
                                /*alpha_eff=*/0.20, /*gauge_weight=*/0.0, /*use_ps_clip=*/true,
                                /*use_two_way_damping=*/false, /*hold_rprog_unity=*/false,
                                /*damping_min=*/1.0e-3, /*use_snr_tr=*/false, /*nc_min=*/1.0e-3,
                                /*nc_max=*/1.0e-3, /*in_polish=*/false, /*polish_progress=*/0.0);
    step_with_mult(1.0, true);
    REQUIRE_TRUE(opt.effective_ring_slots() == 1 && opt.ring_count() == 0,
                 "CUDA Ring drops to eff_ring_slots=1 and flushes when !ring_compatible");

    // Restore compatibility with UNCHANGED (r, P) -> must re-enable to eff_ring_slots=4!
    opt.clear_lifecycle_overrides();
    step_with_mult(1.0, true);
    REQUIRE_TRUE(opt.effective_ring_slots() == 4 && opt.ring_count() == 1,
                 "CUDA Ring must genuinely re-enable (eff_ring_slots=4, ring_count=1) on restored compatibility");
    step_with_mult(1.0, true);
    REQUIRE_TRUE(opt.effective_ring_slots() == 4 && opt.ring_count() == 2,
                 "CUDA Ring continues accumulating slot 2 after re-enable");
    step_with_mult(1.0, true);
    REQUIRE_TRUE(opt.effective_ring_slots() == 4 && opt.ring_count() == 3,
                 "CUDA Ring continues accumulating slot 3 after re-enable");
  }

  // Part B: Ring m_diag drift auto-flush (rms_log_drift > 0.35) + CPU/GPU FP64 parity:
  {
    const auto p_t = to_vec_T<T>(p0);
    const auto g_t = to_vec_T<T>(g0);
    DeviceBuffer<T> d_p, d_g, d_O(r * P);
    d_p.upload(p_t.data(), P, ctx.stream());
    d_g.upload(g_t.data(), P, ctx.stream());
    GpuEkSpringOptimizer<T> opt_gpu(cfg, blocks, P, &ctx, d_p.data());

    std::vector<double> p_cpu = p0;
    EkSpringOptimizer opt_cpu(cfg, blocks, P, p_cpu.data());

    const double mults[6] = {1.0, 1.0, 1.0, 5.0, 5.0, 5.0};
    const std::size_t expected_counts[6] = {1, 2, 3, 1, 2, 3};
    for (int s = 0; s < 6; ++s) {
      const auto O_s = make_O(mults[s]);
      std::vector<double> o_vec(O_s.data(), O_s.data() + r * P);
      const auto o_t = to_vec_T<T>(o_vec);
      d_O.upload(o_t.data(), r * P, ctx.stream());

      opt_gpu.step_from_subsample(ctx, d_p.data(), d_g.data(), d_O.matrix_view(r, P), {}, 32, -5.0, 0.5,
                                  /*skip_eigen_refresh=*/(s > 0));
      opt_cpu.step_from_subsample(p_cpu.data(), g0.data(), O_s.matrix_view(), {}, 32, false, -5.0, 0.5, nullptr,
                                  nullptr, nullptr,
                                  /*skip_eigen_refresh=*/(s > 0));
      REQUIRE_TRUE(opt_gpu.ring_count() == expected_counts[s],
                   "CUDA Ring m_diag drift flush must reset ring_count to 1 on drift and re-accumulate");
      REQUIRE_TRUE(opt_cpu.ring_count() == expected_counts[s], "CPU Ring m_diag drift flush matches CUDA ring_count");
    }
    if constexpr (std::is_same_v<T, double>) {
      const auto p_gpu = download_as_f64(ctx, d_p);
      REQUIRE_TRUE(max_abs_diff(p_gpu.data(), p_cpu.data(), P) < 1.0e-10,
                   "CUDA FP64 & CPU Ring m_diag drift auto-flush parameter parity (< 1e-10)");
    }
  }
  std::printf("  [CUDA Ring Re-Enable (4->1->4) & m_diag Drift Auto-Flush (%s)] OK\n", label);
}

void test_cuda_ring_reenable_and_md_drift_flush(CudaContext& ctx) {
  run_cuda_ring_reenable_and_drift_typed<double>(ctx, "FP64");
  run_cuda_ring_reenable_and_drift_typed<float>(ctx, "FP32");
}

template <typename T>
void run_cuda_pr50_audit_regressions_typed(CudaContext& ctx, const char* label) {
  const bool is_f64 = std::is_same_v<T, double>;
  const double tol = is_f64 ? 1.0e-11 : 2.0e-4;

  // Mixed block layout including DenseKronecker (+bias), QmcBlockedDense, ScaleShiftDiagonal,
  // det_log_weights (Diagonal), and uncovered params:
  std::vector<ParamBlockMeta> blocks;
  std::size_t off = 0;
  {
    ParamBlockMeta b;
    b.name = "dense_ck";
    b.kfac_type = ParamBlockType::DenseKronecker;
    b.offset = off;
    b.in_dim = 8;
    b.out_dim = 6;
    b.size = 54;
    b.has_bias = true;
    b.bias_offset = off + 48;
    b.shape = {8, 6};
    blocks.push_back(b);
    off += 54;
  }
  {
    ParamBlockMeta b;
    b.name = "qmc_ck";
    b.kfac_type = ParamBlockType::QmcBlockedDense;
    b.offset = off;
    b.in_dim = 3;
    b.out_dim = 6;
    b.repeat_count = 2;
    b.size = 36;
    b.shape = {3, 3, 2, 2};
    blocks.push_back(b);
    off += 36;
  }
  {
    ParamBlockMeta b;
    b.name = "scale_ck";
    b.kfac_type = ParamBlockType::ScaleShiftDiagonal;
    b.offset = off;
    b.size = 8;
    blocks.push_back(b);
    off += 8;
  }
  const std::size_t off_det = off;
  {
    ParamBlockMeta b;
    b.name = "det_log_weights";
    b.kfac_type = ParamBlockType::Diagonal;
    b.offset = off;
    b.size = 6;
    blocks.push_back(b);
    off += 6;
  }
  const std::size_t P = off + 4;  // 108
  const std::size_t r = 16;
  const std::size_t B = 48;

  core::PCG64 rng(20261218ULL);
  std::vector<double> p0(P, 0.0), g0(P, 0.0), O0(r * P, 0.0), shift(P, 0.0);
  rng.fill_normal(p0.data(), P, 0.0, 0.25);
  for (std::size_t k = 0; k < 6; ++k)
    p0[off_det + k] = -1.2 * static_cast<double>(k + 1);
  rng.fill_normal(g0.data(), P, 0.0, 0.1);
  rng.fill_normal(O0.data(), r * P, 0.0, 0.35);
  for (std::size_t j = 0; j < P; ++j)
    shift[j] = 7.5 * rng.normal();
  std::vector<double> O0_shift(r * P, 0.0);
  for (std::size_t i = 0; i < r; ++i) {
    for (std::size_t j = 0; j < P; ++j)
      O0_shift[i * P + j] = O0[i * P + j] + shift[j];
  }

  auto to_t = [](const std::vector<double>& v) {
    std::vector<T> out(v.size());
    for (std::size_t i = 0; i < v.size(); ++i)
      out[i] = static_cast<T>(v[i]);
    return out;
  };
  const auto p0_t = to_t(p0), g0_t = to_t(g0), O0_t = to_t(O0), O0s_t = to_t(O0_shift);

  // (A) CK-EKFAC in prepare_and_generate_candidates (empty kfac_inputs, shift invariance, parity vs
  // step_from_subsample):
  {
    EkSpringConfig cfg;
    cfg.centered_marginal_kfac = true;
    cfg.ekfac_mode = EkfacMode::Raw;
    cfg.use_pi_damping = true;
    cfg.cov_update_every = 1;
    cfg.eig_update_every = 1;
    cfg.cov_warmup_steps = 2;
    cfg.ring_slots = 1;
    cfg.subsample_size = r;
    cfg.lr = {0.04, 0.0, 10000.0};
    cfg.alpha = {0.25, AlphaScheduleMode::Fixed, 0.25, 1.0, 10000.0};
    cfg.momentum = {0.80, 0.80, 1};
    cfg.momentum_gain_mode = MomentumGainMode::UnitEma;
    cfg.damping = {1.0e-3, DampingMode::Fixed, 1.0e-3, 1.0, 0.0, 10000.0, 1.0e-3, 0.95};
    cfg.norm_anneal = {1.0e-2, 1.0e-2, 10000};
    cfg.use_oos_trust_region = false;
    cfg.use_geodesic = false;

    DeviceBuffer<T> dp_ref, dp_cand, dp_shift, dg, dO, dOs, d_del0, d_vel0, d_del1, d_vel1;
    dp_ref.upload(p0_t.data(), P, ctx.stream());
    dp_cand.upload(p0_t.data(), P, ctx.stream());
    dp_shift.upload(p0_t.data(), P, ctx.stream());
    dg.upload(g0_t.data(), P, ctx.stream());
    dO.upload(O0_t.data(), r * P, ctx.stream());
    dOs.upload(O0s_t.data(), r * P, ctx.stream());
    d_del0.resize(P, true, ctx.stream());
    d_vel0.resize(P, true, ctx.stream());
    d_del1.resize(P, true, ctx.stream());
    d_vel1.resize(P, true, ctx.stream());

    GpuEkSpringOptimizer<T> opt_ref(cfg, blocks, P, &ctx, dp_ref.data());
    GpuEkSpringOptimizer<T> opt_cand(cfg, blocks, P, &ctx, dp_cand.data());
    GpuEkSpringOptimizer<T> opt_shift(cfg, blocks, P, &ctx, dp_shift.data());

    const std::vector<GpuKfacBlockInput<T>> empty_kfac;
    SecondOrderCandidateSpec spec{};
    spec.damping = 1.0e-3;
    spec.nc = 1.0e-2;
    spec.scale_mult = 1.0;
    spec.include_momentum = true;
    spec.apply_wd = true;
    std::vector<SecondOrderCandidateSpec> specs = {spec};

    for (int s = 0; s < 3; ++s) {
      opt_ref.step_from_subsample(ctx, dp_ref.data(), dg.data(), dO.matrix_view(r, P), empty_kfac, B, -5.0, 0.25);
      T* del_ptr0[1] = {d_del0.data()};
      T* vel_ptr0[1] = {d_vel0.data()};
      const auto c0 = opt_cand.prepare_and_generate_candidates(ctx, dp_cand.data(), dg.data(), dO.matrix_view(r, P),
                                                               empty_kfac, B, -5.0, 0.25, specs, del_ptr0, vel_ptr0);
      REQUIRE_TRUE(c0.size() == 1 && c0[0].valid,
                   "CK-EKFAC prepare_and_generate_candidates must produce valid candidate with empty kfac_inputs");
      opt_cand.commit_candidate(ctx, dp_cand.data(), d_del0.data(), d_vel0.data());

      T* del_ptr1[1] = {d_del1.data()};
      T* vel_ptr1[1] = {d_vel1.data()};
      const auto c1 = opt_shift.prepare_and_generate_candidates(ctx, dp_shift.data(), dg.data(), dOs.matrix_view(r, P),
                                                                empty_kfac, B, -5.0, 0.25, specs, del_ptr1, vel_ptr1);
      REQUIRE_TRUE(c1.size() == 1 && c1[0].valid,
                   "CK-EKFAC prepare_and_generate_candidates (shifted) must produce valid candidate");
      opt_shift.commit_candidate(ctx, dp_shift.data(), d_del1.data(), d_vel1.data());
    }

    const auto st_cand = opt_cand.download_state(ctx);
    double kfac_diag_sum = 0.0;
    for (double v : st_cand.kfac_diag)
      kfac_diag_sum += v;
    REQUIRE_TRUE(opt_cand.curvature().eigenbases_ready() && kfac_diag_sum > 1.0e-6,
                 "CK-EKFAC prepare_and_generate_candidates must populate non-zero Kronecker kfac_diag");

    const auto h_ref = download_as_f64(ctx, dp_ref);
    const auto h_cand = download_as_f64(ctx, dp_cand);
    const auto h_shift = download_as_f64(ctx, dp_shift);
    const double err_ref = max_abs_diff(h_ref.data(), h_cand.data(), P);
    const double err_shift = max_abs_diff(h_cand.data(), h_shift.data(), P);
    REQUIRE_TRUE(err_ref < tol, "CK-EKFAC prepare_and_generate_candidates must match step_from_subsample");
    REQUIRE_TRUE(err_shift < tol, "CK-EKFAC prepare_and_generate_candidates must be shift-invariant (O -> O + c)");
    std::printf("  [CK-EKFAC second_order candidates (%s)] kdiag_sum=%.3e | ref_err=%.2e | shift_err=%.2e OK\n", label,
                kfac_diag_sum, err_ref, err_shift);
  }

  // (B) CK-EKFAC in step_progressive_adam (empty kfac_inputs, shift invariance, q_max=0 parity):
  {
    EkSpringConfig cfg;
    cfg.centered_marginal_kfac = true;
    cfg.ekfac_mode = EkfacMode::Raw;
    cfg.use_pi_damping = true;
    cfg.cov_update_every = 1;
    cfg.eig_update_every = 1;
    cfg.cov_warmup_steps = 2;
    cfg.ring_slots = 1;
    cfg.subsample_size = r;
    cfg.lr = {0.04, 0.0, 10000.0};
    cfg.alpha = {0.25, AlphaScheduleMode::Fixed, 0.25, 1.0, 10000.0};
    cfg.momentum = {0.80, 0.80, 1};
    cfg.momentum_gain_mode = MomentumGainMode::UnitEma;
    cfg.damping = {1.0e-3, DampingMode::Fixed, 1.0e-3, 1.0, 0.0, 10000.0, 1.0e-3, 0.95};
    cfg.norm_anneal = {1.0e-2, 1.0e-2, 10000};
    cfg.use_oos_trust_region = false;
    cfg.use_geodesic = false;

    AdamEkSpringConfig pa_cfg{};
    pa_cfg.q_max = 0.0;  // pure EK-SPRING gate -> exact match with step_from_subsample!
    pa_cfg.fs_scale = 1.0;
    pa_cfg.adam_damping = 0.0;

    DeviceBuffer<T> dp_ref, dp_pa, dp_shift, dg, dO, dOs;
    dp_ref.upload(p0_t.data(), P, ctx.stream());
    dp_pa.upload(p0_t.data(), P, ctx.stream());
    dp_shift.upload(p0_t.data(), P, ctx.stream());
    dg.upload(g0_t.data(), P, ctx.stream());
    dO.upload(O0_t.data(), r * P, ctx.stream());
    dOs.upload(O0s_t.data(), r * P, ctx.stream());

    GpuEkSpringOptimizer<T> opt_ref(cfg, blocks, P, &ctx, dp_ref.data());
    GpuEkSpringOptimizer<T> opt_pa(cfg, blocks, P, &ctx, dp_pa.data());
    GpuEkSpringOptimizer<T> opt_shift(cfg, blocks, P, &ctx, dp_shift.data());

    const std::vector<GpuKfacBlockInput<T>> empty_kfac;
    for (int s = 0; s < 3; ++s) {
      opt_ref.step_from_subsample(ctx, dp_ref.data(), dg.data(), dO.matrix_view(r, P), empty_kfac, B, -5.0, 0.25);
      opt_pa.step_progressive_adam(ctx, dp_pa.data(), dg.data(), dO.matrix_view(r, P), empty_kfac, B, -5.0, 0.25,
                                   pa_cfg);
      opt_shift.step_progressive_adam(ctx, dp_shift.data(), dg.data(), dOs.matrix_view(r, P), empty_kfac, B, -5.0, 0.25,
                                      pa_cfg);
    }

    const auto st_pa = opt_pa.download_state(ctx);
    double kfac_diag_sum = 0.0;
    for (double v : st_pa.kfac_diag)
      kfac_diag_sum += v;
    REQUIRE_TRUE(opt_pa.curvature().eigenbases_ready() && kfac_diag_sum > 1.0e-6,
                 "CK-EKFAC step_progressive_adam must populate non-zero Kronecker kfac_diag");

    const auto h_ref = download_as_f64(ctx, dp_ref);
    const auto h_pa = download_as_f64(ctx, dp_pa);
    const auto h_shift = download_as_f64(ctx, dp_shift);
    const double err_ref = max_abs_diff(h_ref.data(), h_pa.data(), P);
    const double err_shift = max_abs_diff(h_pa.data(), h_shift.data(), P);
    REQUIRE_TRUE(err_ref < tol, "CK-EKFAC step_progressive_adam (q_max=0) must match step_from_subsample");
    REQUIRE_TRUE(err_shift < tol, "CK-EKFAC step_progressive_adam must be shift-invariant (O -> O + c)");
    std::printf("  [CK-EKFAC step_progressive_adam (%s)] kdiag_sum=%.3e | q0_err=%.2e | shift_err=%.2e OK\n", label,
                kfac_diag_sum, err_ref, err_shift);
  }

  // (C) !oos_invalid gating of det_weights_wd in step_from_subsample & step_progressive_adam:
  {
    FermiNetConfig fcfg = presets::make_atom("Be");
    fcfg.optim.ekspring.centered_marginal_kfac = true;
    fcfg.optim.ekspring.ekfac_mode = EkfacMode::Raw;
    fcfg.optim.ekspring.use_pi_damping = true;
    fcfg.optim.ekspring.subsample_size = r;
    fcfg.optim.ekspring.lr = {0.05, 0.0, 10000.0};
    fcfg.optim.ekspring.alpha = {0.25, AlphaScheduleMode::Fixed, 0.25, 1.0, 10000.0};
    fcfg.optim.ekspring.momentum = {0.85, 0.85, 1};
    fcfg.optim.ekspring.damping = {1.0e-3, DampingMode::Fixed, 1.0e-3, 1.0, 0.0, 10000.0, 1.0e-3, 0.95};
    fcfg.optim.ekspring.norm_anneal = {1.0e-2, 1.0e-2, 10000};
    fcfg.optim.ekspring.use_oos_trust_region = true;
    fcfg.optim.ekspring.use_geodesic = false;
    fcfg.optim.ekspring.det_weights_wd = 0.5;
    fcfg.optim.adam_ekspring.q_max = 0.5;

    std::vector<double> O_oos_bad(r * P, 0.0);
    rng.fill_normal(O_oos_bad.data(), r * P, 0.0, 0.35);
    const auto O_oos_good_t = to_t(O_oos_bad);
    O_oos_bad[0] = std::numeric_limits<double>::quiet_NaN();
    const auto O_oos_bad_t = to_t(O_oos_bad);

    DeviceBuffer<T> dp_ek, dp_pa, dg, dO, dO_oos_good, dO_oos_bad;
    dp_ek.upload(p0_t.data(), P, ctx.stream());
    dp_pa.upload(p0_t.data(), P, ctx.stream());
    dg.upload(g0_t.data(), P, ctx.stream());
    dO.upload(O0_t.data(), r * P, ctx.stream());
    dO_oos_good.upload(O_oos_good_t.data(), r * P, ctx.stream());
    dO_oos_bad.upload(O_oos_bad_t.data(), r * P, ctx.stream());

    GpuEkSpringOptimizer<T> opt_ek(fcfg.optim.ekspring, blocks, P, &ctx, dp_ek.data());
    GpuEkSpringOptimizer<T> opt_pa(fcfg, blocks, P, &ctx, dp_pa.data());
    const std::vector<GpuKfacBlockInput<T>> empty_kfac;

    // Step 0: valid OOS -> succeeds:
    const auto st_ek0 = opt_ek.step_from_subsample(ctx, dp_ek.data(), dg.data(), dO.matrix_view(r, P), empty_kfac, B,
                                                   -5.0, 0.25, false, dO_oos_good.matrix_view(r, P));
    REQUIRE_TRUE(!st_ek0.nan_rolled_back, "CUDA valid OOS step_from_subsample must succeed");
    const auto p_ek_before = download_as_f64(ctx, dp_ek);

    // Step 1: NaN OOS -> oos_invalid rollback must leave det_log_weights bit-exact:
    const auto st_ek1 = opt_ek.step_from_subsample(ctx, dp_ek.data(), dg.data(), dO.matrix_view(r, P), empty_kfac, B,
                                                   -5.0, 0.25, false, dO_oos_bad.matrix_view(r, P));
    REQUIRE_TRUE(st_ek1.nan_rolled_back, "CUDA NaN OOS step_from_subsample must roll back");
    const auto p_ek_after = download_as_f64(ctx, dp_ek);
    REQUIRE_TRUE(max_abs_diff(p_ek_before.data(), p_ek_after.data(), P) == 0.0,
                 "CUDA invalid OOS rollback in step_from_subsample must skip det_weights_wd completely");

    // Same for step_progressive_adam with NaN OOS log_psi callback:
    const auto p_pa_before = download_as_f64(ctx, dp_pa);
    GpuLogPsiAtParamsFn<T> nan_oos_cb = [r](CudaContext& c, const T*, T* d_out) {
      std::vector<T> h_nan(r, static_cast<T>(std::numeric_limits<double>::quiet_NaN()));
      FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_out, h_nan.data(), r * sizeof(T), cudaMemcpyHostToDevice, c.stream()));
    };
    const auto st_pa1 = opt_pa.step_progressive_adam(ctx, dp_pa.data(), dg.data(), dO.matrix_view(r, P), empty_kfac, B,
                                                     -5.0, 0.25, fcfg.optim.adam_ekspring, false, r, nan_oos_cb);
    REQUIRE_TRUE(st_pa1.nan_rolled_back, "CUDA NaN OOS step_progressive_adam must roll back");
    const auto p_pa_after = download_as_f64(ctx, dp_pa);
    REQUIRE_TRUE(max_abs_diff(p_pa_before.data(), p_pa_after.data(), P) == 0.0,
                 "CUDA invalid OOS rollback in step_progressive_adam must skip det_weights_wd completely");
    std::printf("  [CUDA !oos_invalid det_weights_wd Gating (%s)] step_from_subsample & prog_adam bit-exact OK\n",
                label);
  }
}

void test_pr50_audit_regressions_gpu(CudaContext& ctx) {
  run_cuda_pr50_audit_regressions_typed<double>(ctx, "FP64");
  run_cuda_pr50_audit_regressions_typed<float>(ctx, "FP32");

  // (D) CUDA robust_clip_center_scale_f2_host non-finite overflow guards & clip_mad_mult <= 0 no-clamp:
  {
    std::vector<double> w_out;
    // 1. Overflow in half_w = clip_mad_mult * 1.4826 * mad:
    const std::vector<double> f2_huge_spread = {1.0e308, -1.0e308, 1.0e308, -1.0e308};
    const bool ok_spread = robust_clip_center_scale_f2_host<double>(f2_huge_spread, 5.0, w_out);
    REQUIRE_TRUE(!ok_spread, "robust_clip_center_scale_f2_host must return false on half_w overflow");
    for (double w : w_out)
      REQUIRE_TRUE(w == 0.0 && std::isfinite(w), "Overflow must zero h_w_out");

    // 2. Overflow in sum / mean when clip_mad_mult == 0:
    const std::vector<double> f2_sum_ovf = {1.0e308, 1.0e308, 1.0e308, 0.0};
    const bool ok_sum = robust_clip_center_scale_f2_host<double>(f2_sum_ovf, 0.0, w_out);
    REQUIRE_TRUE(!ok_sum, "robust_clip_center_scale_f2_host must return false on sum overflow");
    for (double w : w_out)
      REQUIRE_TRUE(w == 0.0 && std::isfinite(w), "Sum overflow must zero h_w_out");

    // 3. Overflow in hi = med + half_w (both med and half_w finite, sum overflows):
    const std::vector<double> f2_hi_ovf = {1.2e308, 1.4e308, 1.6e308, 1.6e308};
    const bool ok_hi = robust_clip_center_scale_f2_host<double>(f2_hi_ovf, 5.0, w_out);
    REQUIRE_TRUE(!ok_hi, "robust_clip_center_scale_f2_host must return false on med + half_w overflow");

    // 4. clip_mad_mult <= 0 must NOT clamp values above 1e300:
    const std::vector<double> f2_large_ok = {1.0e305, 3.0e305, 5.0e305, 7.0e305};
    const bool ok_noclip = robust_clip_center_scale_f2_host<double>(f2_large_ok, 0.0, w_out);
    REQUIRE_TRUE(ok_noclip, "clip_mad_mult=0 must accept finite values > 1e300 without overflow");
    REQUIRE_TRUE(std::abs(w_out[0] - (-3.0e305 / 4.0)) < 1.0e292 && std::abs(w_out[3] - (+3.0e305 / 4.0)) < 1.0e292,
                 "clip_mad_mult <= 0 must not clamp inputs to [-1e300, 1e300]");

    // 5. End-to-end GpuEkSpringOptimizer VJP geodesic handles extreme f2 overflow without NaN VJP weights:
    const std::size_t P = 16, r = 8, B = 16;
    std::vector<ParamBlockMeta> blks = {
        {"w0", 0, 16, 4, 4, 1, false, 0, true, ParamBlockType::DenseKronecker, {4, 4}},
    };
    EkSpringConfig gcfg;
    gcfg.centered_marginal_kfac = true;
    gcfg.ekfac_mode = EkfacMode::Raw;
    gcfg.subsample_size = r;
    gcfg.lr = {0.02, 0.0, 10000.0};
    gcfg.damping = {1.0e-2, DampingMode::Fixed, 1.0e-2, 1.0, 0.0, 10000.0, 1.0e-3, 0.95};
    gcfg.norm_anneal = {1.0e-2, 1.0e-2, 10000};
    gcfg.use_oos_trust_region = false;
    gcfg.use_geodesic = true;
    gcfg.geodesic_full_batch_vjp = true;
    gcfg.geodesic_self_curvature = true;
    gcfg.geodesic_warmup_steps = 0;
    gcfg.geodesic_clip_mad = 5.0;

    core::PCG64 rng_ovf(5150);
    std::vector<double> p_ovf(P, 0.1), g_ovf(P, 0.0), O_ovf(r * P, 0.0);
    rng_ovf.fill_normal(g_ovf.data(), P, 0.0, 0.2);
    rng_ovf.fill_normal(O_ovf.data(), r * P, 0.0, 0.4);
    DeviceBuffer<double> dp, dg, dO;
    dp.upload(p_ovf.data(), P, ctx.stream());
    dg.upload(g_ovf.data(), P, ctx.stream());
    dO.upload(O_ovf.data(), r * P, ctx.stream());
    GpuEkSpringOptimizer<double> opt_ovf(gcfg, blks, P, &ctx, dp.data());

    bool vjp_grad_called = false;
    EkSpringStepHooks<double> hooks{};
    hooks.geo_vjp_walkers = 4;
    hooks.geo_vjp_multi_fn = [](CudaContext& c, std::size_t n_pts, const double* const*, double* const* d_out_list) {
      // Return huge alternating log_psi values so finite-diff f2 overflows +/-1e308:
      std::vector<double> h_zero(4, 0.0);
      std::vector<double> h_huge = {1.0e305, -1.0e305, 1.0e305, -1.0e305};
      for (std::size_t k = 0; k < n_pts; ++k) {
        const auto& src = (k == 0) ? h_zero : h_huge;
        FERMINET_CUDA_CHECK(
            cudaMemcpyAsync(d_out_list[k], src.data(), 4 * sizeof(double), cudaMemcpyHostToDevice, c.stream()));
      }
    };
    hooks.geo_vjp_grad_fn = [&vjp_grad_called](CudaContext&, const double*, double*) { vjp_grad_called = true; };
    const std::vector<GpuKfacBlockInput<double>> empty_kfac;
    const auto st_ovf = opt_ovf.step_from_subsample(ctx, dp.data(), dg.data(), dO.matrix_view(r, P), empty_kfac, B,
                                                    -3.0, 0.1, false, {}, 0, {}, {}, hooks);
    REQUIRE_TRUE(!vjp_grad_called, "Overflowed f2 must short-circuit before calling geo_vjp_grad_fn with NaN weights");
    REQUIRE_TRUE(!st_ovf.nan_rolled_back && st_ovf.rnc.accel_scale == 0.0,
                 "Overflowed f2 must safely skip geodesic acceleration and finish clean 1st-order step");
    const auto p_after = download_as_f64(ctx, dp);
    for (double v : p_after)
      REQUIRE_TRUE(std::isfinite(v), "Parameters must stay finite after f2 overflow");
    std::printf("  [CUDA robust_clip_center_scale_f2_host Overflow & No-Clamp Guards] OK\n");
  }
}

void test_p0_1d_optimizer_mismatch_throws(CudaContext& ctx) {
  auto expect_invalid_arg = [](auto&& fn, const char* msg) {
    bool threw = false;
    try {
      fn();
    } catch (const std::invalid_argument&) {
      threw = true;
    }
    REQUIRE_TRUE(threw, msg);
  };

  std::vector<ParamBlockMeta> blocks_a(1);
  blocks_a[0].name = "diag_a";
  blocks_a[0].kfac_type = ParamBlockType::Diagonal;
  blocks_a[0].offset = 0;
  blocks_a[0].size = 6;

  std::vector<ParamBlockMeta> blocks_b(2);
  blocks_b[0].name = "diag_b0";
  blocks_b[0].kfac_type = ParamBlockType::Diagonal;
  blocks_b[0].offset = 0;
  blocks_b[0].size = 2;
  blocks_b[1].name = "diag_b1";
  blocks_b[1].kfac_type = ParamBlockType::Diagonal;
  blocks_b[1].offset = 2;
  blocks_b[1].size = 4;

  std::vector<ParamBlockMeta> blocks_oob(1);
  blocks_oob[0].name = "diag_oob";
  blocks_oob[0].kfac_type = ParamBlockType::Diagonal;
  blocks_oob[0].offset = 2;
  blocks_oob[0].size = 6;  // exceeds P=6

  // 1. GpuKfacOptimizer mismatch checks
  {
    GpuKfacOptimizer<double> kfac(KfacConfig{}, blocks_a, 6, &ctx);
    DeviceBuffer<double> d_g(6);
    std::vector<double> hg(6, 0.25);
    d_g.upload(hg.data(), 6, ctx.stream());
    GpuKfacBlockInput<double> inp{};
    inp.d_diag = d_g.data();
    kfac.update_ema(ctx, {inp}, 0.9);
    const auto ema_before = kfac.download_block_ema_diag(ctx, 0);

    expect_invalid_arg([&] { kfac.init(ctx, blocks_oob, 6); }, "GpuKfacOptimizer::init throws on out-of-bounds blocks");
    expect_invalid_arg([&] { kfac.update_ema(ctx, {inp, inp}, 0.9); },
                       "GpuKfacOptimizer::update_ema throws on block_inputs size mismatch");
    DeviceBuffer<double> d_p6(6);
    expect_invalid_arg([&] { kfac.step(ctx, d_p6.data(), d_g.data(), {inp, inp}, 4); },
                       "GpuKfacOptimizer::step throws on block_inputs size mismatch");
    DeviceBuffer<double> d_scores_bad(4 * 5);
    expect_invalid_arg(
        [&] {
          kfac.update_ema_from_centered_scores(ctx, ConstDeviceMatrixView<double>(d_scores_bad.data(), 4, 5, 5), 0.9);
        },
        "GpuKfacOptimizer::update_ema_from_centered_scores throws on cols mismatch");

    REQUIRE_TRUE(kfac.num_params() == 6 && kfac.blocks().size() == 1,
                 "GpuKfacOptimizer preserves original num_params & blocks after failed init");
    const auto ema_after = kfac.download_block_ema_diag(ctx, 0);
    REQUIRE_TRUE(max_abs_diff(ema_before.data(), ema_after.data(), 6) < 1e-14,
                 "GpuKfacOptimizer preserves EMA state when invalid init throws");

    // Also test explicit constructor rejection on invalid blocks
    expect_invalid_arg([&] { GpuKfacOptimizer<double> bad(KfacConfig{}, blocks_oob, 6, &ctx); },
                       "GpuKfacOptimizer ctor throws on out-of-bounds blocks");
  }

  // 1b. GpuAdamOptimizer & GpuLambOptimizer mismatch checks (throw instead of silent re-init)
  {
    DeviceBuffer<double> d_p6(6), d_g6(6), d_p8(8), d_g8(8);
    std::vector<double> ones6(6, 1.0), g6(6, 0.1), ones8(8, 1.0), g8(8, 0.1);
    d_p6.upload(ones6.data(), 6, ctx.stream());
    d_g6.upload(g6.data(), 6, ctx.stream());
    d_p8.upload(ones8.data(), 8, ctx.stream());
    d_g8.upload(g8.data(), 8, ctx.stream());
    ctx.synchronize();

    GpuAdamOptimizer<double> adam(AdamConfig{}, 0);
    adam.step(ctx, d_p6.data(), d_g6.data(), 6);
    const auto adam_st_before = adam.download_state(ctx);
    expect_invalid_arg([&] { adam.step(ctx, d_p8.data(), d_g8.data(), 8); },
                       "GpuAdamOptimizer::step throws on num_params mismatch");
    const auto adam_st_after = adam.download_state(ctx);
    REQUIRE_TRUE(adam.step_count() == 1 && adam_st_after.mu.size() == 6,
                 "GpuAdamOptimizer preserves num_params & step_count after mismatch throw");
    REQUIRE_TRUE(max_abs_diff(adam_st_before.mu.data(), adam_st_after.mu.data(), 6) < 1e-14,
                 "GpuAdamOptimizer preserves state when step throws on mismatch");

    GpuLambOptimizer<double> lamb(LambConfig{}, blocks_b, 0);
    lamb.step(ctx, d_p6.data(), d_g6.data(), 6);
    const auto lamb_st_before = lamb.download_state(ctx);
    expect_invalid_arg([&] { lamb.step(ctx, d_p8.data(), d_g8.data(), 8); },
                       "GpuLambOptimizer::step throws on num_params mismatch");
    const auto lamb_st_after = lamb.download_state(ctx);
    REQUIRE_TRUE(lamb.step_count() == 1 && lamb_st_after.mu.size() == 6,
                 "GpuLambOptimizer preserves num_params & step_count after mismatch throw");
    REQUIRE_TRUE(max_abs_diff(lamb_st_before.mu.data(), lamb_st_after.mu.data(), 6) < 1e-14,
                 "GpuLambOptimizer preserves state when step throws on mismatch");
  }

  // 2. GpuSpringOptimizer mismatch checks
  {
    FermiNetConfig cfg;
    cfg.optim.optimizer = "spring";
    cfg.sync_subconfigs();
    GpuSpringOptimizer<double> sp(cfg, blocks_a);
    sp.init(ctx, 6);
    expect_invalid_arg([&] { sp.init(ctx, 8); }, "GpuSpringOptimizer::init throws on num_params mismatch");
    REQUIRE_TRUE(sp.num_params() == 6, "GpuSpringOptimizer preserves num_params after throw");

    GpuSpringOptimizer<double> sp_bad(cfg, blocks_oob);
    expect_invalid_arg([&] { sp_bad.init(ctx, 6); }, "GpuSpringOptimizer::init throws on out-of-bounds blocks");
  }

  // 3. GpuKSpringOptimizer mismatch checks
  {
    KSpringConfig kcfg;
    GpuKSpringOptimizer<double> ks(kcfg, blocks_a, 6, &ctx);
    expect_invalid_arg([&] { ks.init(ctx, 8); }, "GpuKSpringOptimizer::init throws on num_params mismatch");
    REQUIRE_TRUE(ks.num_params() == 6, "GpuKSpringOptimizer preserves num_params after throw");

    expect_invalid_arg([&] { GpuKSpringOptimizer<double> bad(kcfg, blocks_oob, 6, &ctx); },
                       "GpuKSpringOptimizer ctor throws on out-of-bounds blocks");
  }

  // 4. GpuEkSpringOptimizer mismatch checks
  {
    EkSpringConfig ecfg;
    GpuEkSpringOptimizer<double> ek(ecfg, blocks_a, 6, &ctx);
    expect_invalid_arg([&] { ek.init(ctx, 8); }, "GpuEkSpringOptimizer::init throws on num_params mismatch");
    REQUIRE_TRUE(ek.num_params() == 6, "GpuEkSpringOptimizer preserves num_params after throw");

    expect_invalid_arg([&] { GpuEkSpringOptimizer<double> bad(ecfg, blocks_oob, 6, &ctx); },
                       "GpuEkSpringOptimizer ctor throws on out-of-bounds blocks");
  }
}

void test_p1_2a_concurrent_ozaki_fp64_accuracy(CudaContext& ctx) {
  const int maj = ctx.props().major;
  const int min = ctx.props().minor;
  if (!((maj == 7 && min >= 5) || (maj >= 8))) {
    std::printf("[SKIP] Ozaki FP64 concurrent test requires sm_75+\n");
    return;
  }

  constexpr std::size_t B = 64;
  constexpr std::size_t P = 1024;  // B * B * P = 2^22 -> triggers ozaki_fp64_gram_aat when enabled

  core::PCG64 rng(202501ULL, 1ULL);
  std::vector<double> h_O(B * P), h_E(B), h_p0(P);
  for (double& v : h_O)
    v = rng.normal();
  for (double& v : h_E)
    v = rng.normal();
  for (double& v : h_p0)
    v = 0.05 * rng.normal();

  FermiNetConfig cfg;
  cfg.optim.optimizer = "spring";
  cfg.optim.lr = {0.1, 0.0, 1.0};
  cfg.optim.spring.damping.damping = 1.0e-2;
  cfg.optim.spring.norm_constraint = 100.0;
  cfg.optim.spring.momentum = {0.0, 0.0, 1};
  cfg.optim.spring.clip_local_energy = 0.0;
  cfg.sync_subconfigs();
  cfg.optim.spring.lr = cfg.optim.lr;

  const char* prev_oz = std::getenv("FERMINET_OZAKI_FP64");
  const std::string saved_oz = prev_oz ? std::string(prev_oz) : std::string();
  const bool had_oz = (prev_oz != nullptr);

  // Reference IEEE FP64 cuBLAS path (Ozaki explicitly disabled)
  setenv("FERMINET_OZAKI_FP64", "0", 1);
  std::vector<double> ref_params(P);
  {
    GpuSpringOptimizer<double> sp_ref(cfg);
    sp_ref.init(ctx, P);
    DeviceBuffer<double> d_p(P), d_O(B * P), d_E(B);
    d_p.upload(h_p0.data(), P, ctx.stream());
    d_O.upload(h_O.data(), B * P, ctx.stream());
    d_E.upload(h_E.data(), B, ctx.stream());
    sp_ref.step(ctx, d_p.data(), ConstDeviceMatrixView<double>(d_O.data(), B, P, P), d_E.data());
    ref_params = download_as_f64(ctx, d_p);
  }

  // Concurrent 4-thread Ozaki INT8-TC FP64 execution (validates race-free __device__ constexpr CRT)
  setenv("FERMINET_OZAKI_FP64", "1", 1);
  constexpr int kThreads = 4;
  std::vector<std::vector<double>> thread_params(kThreads);
  std::vector<std::string> thread_errs(kThreads);
  std::vector<std::thread> workers;
  workers.reserve(kThreads);
  for (int tid = 0; tid < kThreads; ++tid) {
    workers.emplace_back([&, tid]() {
      try {
        CudaContext tctx(0, 64ULL * 1024ULL * 1024ULL, MatmulPrecision::kPedanticFp32);
        GpuSpringOptimizer<double> sp(cfg);
        sp.init(tctx, P);
        DeviceBuffer<double> d_p(P), d_O(B * P), d_E(B);
        d_p.upload(h_p0.data(), P, tctx.stream());
        d_O.upload(h_O.data(), B * P, tctx.stream());
        d_E.upload(h_E.data(), B, tctx.stream());
        sp.step(tctx, d_p.data(), ConstDeviceMatrixView<double>(d_O.data(), B, P, P), d_E.data());
        thread_params[tid] = download_as_f64(tctx, d_p);
      } catch (const std::exception& e) {
        thread_errs[tid] = e.what();
      }
    });
  }
  for (auto& th : workers)
    th.join();

  if (had_oz)
    setenv("FERMINET_OZAKI_FP64", saved_oz.c_str(), 1);
  else
    unsetenv("FERMINET_OZAKI_FP64");

  double max_err = 0.0;
  for (int tid = 0; tid < kThreads; ++tid) {
    REQUIRE_TRUE(thread_errs[tid].empty(), thread_errs[tid].c_str());
    const double d = max_rel_or_abs_diff(thread_params[tid].data(), ref_params.data(), P);
    max_err = std::max(max_err, d);
    REQUIRE_TRUE(d < 1.0e-12, "Concurrent Ozaki FP64 Gram diff must be < 1e-12 vs IEEE FP64");
  }
  std::printf("[PASS] P1.2a Concurrent 4-thread Ozaki FP64 Gram accuracy (max rel/abs diff = %.3e < 1e-12)\n", max_err);
}

void test_det_mitosis_curvature_transport_gpu(CudaContext& ctx) {
  // Layout with K=3 determinants, M=2 cols/det (D_out = 6):
  //   blk 0: Diagonal `det_log_weights` `[3]` (off 0, sz 3)
  //   blk 1: Diagonal `env_pi` `[2, 6]` (off 3, sz 12)
  //   blk 2: QmcBlockedDense `env_full_sigma` `[3, 3, 2, 6]` (`n_atoms=2`, `d_a=3`, `d_g=18`, off 15, sz 108)
  //   blk 3: RepeatedDenseKronecker `backbone_mlp` `[4, 3]` (unaffected backbone, off 123, sz 12)
  //   blk 4: RepeatedDenseKronecker `orbital_1e` `[4, 6]` WITH non-adjacent folded bias (bias_off 135, w_off 141, sz
  //   30) blk 5..7: 3 per-det RepeatedDenseKronecker `lowrank_v/{0,1,2}` `[3, 2]` (off 165, 171, 177, sz 6 each)
  constexpr std::size_t K = 3;
  constexpr std::size_t M = 2;
  constexpr std::size_t kp = 0;
  constexpr std::size_t kd = 2;

  std::vector<ParamBlockMeta> blks(8);
  blks[0].name = "det_log_weights";
  blks[0].offset = 0;
  blks[0].size = 3;
  blks[0].kfac_type = ParamBlockType::Diagonal;
  blks[0].shape = {3};

  blks[1].name = "env_pi";
  blks[1].offset = 3;
  blks[1].size = 12;
  blks[1].kfac_type = ParamBlockType::Diagonal;
  blks[1].shape = {2, 6};

  blks[2].name = "env_full_sigma";
  blks[2].offset = 15;
  blks[2].size = 108;
  blks[2].in_dim = 3;
  blks[2].out_dim = 18;
  blks[2].repeat_count = 2;  // n_atoms = 2
  blks[2].kfac_type = ParamBlockType::QmcBlockedDense;
  blks[2].shape = {3, 3, 2, 6};

  blks[3].name = "backbone_mlp";
  blks[3].offset = 123;
  blks[3].size = 12;
  blks[3].in_dim = 4;
  blks[3].out_dim = 3;
  blks[3].repeat_count = 2;
  blks[3].kfac_type = ParamBlockType::RepeatedDenseKronecker;
  blks[3].shape = {4, 3};

  blks[4].name = "orbital_1e/0";
  blks[4].bias_offset = 135;
  blks[4].offset = 141;
  blks[4].size = 30;
  blks[4].in_dim = 4;
  blks[4].out_dim = 6;
  blks[4].repeat_count = 2;
  blks[4].has_bias = true;
  blks[4].kfac_type = ParamBlockType::RepeatedDenseKronecker;
  blks[4].shape = {4, 6};

  for (std::size_t k = 0; k < K; ++k) {
    blks[5 + k].name = "lowrank_v/" + std::to_string(k);
    blks[5 + k].offset = 165 + k * 6;
    blks[5 + k].size = 6;
    blks[5 + k].in_dim = 3;
    blks[5 + k].out_dim = 2;
    blks[5 + k].repeat_count = 2;
    blks[5 + k].kfac_type = ParamBlockType::RepeatedDenseKronecker;
    blks[5 + k].shape = {3, 2};
  }
  constexpr std::size_t P = 183;
  constexpr std::size_t r = 12;

  core::PCG64 rng(20261225ULL);
  std::vector<double> h_params(P), h_grad(P), h_O(r * P);
  rng.fill_normal(h_params.data(), P, 0.0, 0.2);
  rng.fill_normal(h_grad.data(), P, 0.0, 0.05);
  rng.fill_normal(h_O.data(), r * P, 0.0, 0.3);
  // Make child det `kd = 2` initially near-dead (tiny scores) so parent->child transport is non-trivial:
  for (std::size_t row = 0; row < r; ++row) {
    h_O[row * P + kd] *= 1.0e-4;
    for (std::size_t m = 0; m < M; ++m) {
      h_O[row * P + 3 + kd * M + m] *= 1.0e-4;
      h_O[row * P + 3 + 6 + kd * M + m] *= 1.0e-4;
      h_O[row * P + 135 + kd * M + m] *= 1.0e-4;
      for (std::size_t a = 0; a < 4; ++a) {
        h_O[row * P + 141 + a * 6 + kd * M + m] *= 1.0e-4;
      }
    }
    for (std::size_t j = 0; j < 6; ++j) {
      h_O[row * P + 165 + kd * 6 + j] *= 1.0e-4;
    }
  }

  DeviceBuffer<double> d_params, d_grad, d_O;
  d_params.upload(h_params.data(), P, ctx.stream());
  d_grad.upload(h_grad.data(), P, ctx.stream());
  d_O.upload(h_O.data(), r * P, ctx.stream());
  const ConstDeviceMatrixView<double> O_view(d_O.data(), r, P);

  EkSpringConfig ek_cfg{};
  ek_cfg.centered_marginal_kfac = true;
  ek_cfg.ekfac_ema_decay = 0.99;
  ek_cfg.cov_ema_decay = 0.95;
  ek_cfg.eig_update_every = 25;
  ek_cfg.cov_update_every = 1;
  ek_cfg.subsample_size = r;

  GpuEkSpringOptimizer<double> ek_opt(ek_cfg, blks, P, &ctx, d_params.data());

  // 1) Cold `ekfac_step == 0` check (warmup_curvature accumulates cov without advancing `ekfac_step_`):
  ek_opt.warmup_curvature_from_scores(ctx, O_view, /*refresh_eigenbases=*/true);
  REQUIRE_TRUE(ek_opt.ekfac_step_count() == 0 && ek_opt.curvature().has_curvature(),
               "warmup_curvature sets has_curvature() with ekfac_step == 0");
  ek_opt.refresh_eigenbases_and_reset_kron_blocks(ctx, {2, 4, 5 + kd});
  {
    const auto st0 = ek_opt.download_state(ctx);
    for (std::size_t j = 135; j < 165; ++j) {
      REQUIRE_TRUE(st0.ekfac_diag_ema[j] == 0.0, "ekfac_step == 0 reset seeds exact 0.0 on orbital_1e (bias + weight)");
    }
  }

  // 2) Run 4 live EK-SPRING steps (`ekfac_step_ == 4`) so `d_ekfac_diag_ema_` accumulates non-trivial values:
  double ref_step_norm = 0.0;
  for (int s = 0; s < 4; ++s) {
    const auto st = ek_opt.step_from_subsample(ctx, d_params.data(), d_grad.data(), O_view, {}, r, -1.0, 0.1);
    REQUIRE_TRUE(!st.nan_rolled_back && std::isfinite(st.step_norm) && st.step_norm > 0.0,
                 "pre-mitosis EkSpring step finite");
    ref_step_norm = st.step_norm;
  }
  REQUIRE_TRUE(ek_opt.ekfac_step_count() == 4, "ekfac_step_ == 4 after 4 steps");

  auto& curv = ek_opt.curvature();
  const auto dw_before = curv.download_block_ema_diag(ctx, 0);
  const auto pi_before = curv.download_block_ema_diag(ctx, 1);
  const auto qmc_g0_before = curv.download_block_ema_g(ctx, 2, 0);
  const auto qmc_g1_before = curv.download_block_ema_g(ctx, 2, 1);
  const auto bb_a_before = curv.download_block_ema_a(ctx, 3);
  const auto bb_g_before = curv.download_block_ema_g(ctx, 3);
  const auto o1_g_before = curv.download_block_ema_g(ctx, 4);
  const auto lv0_a_before = curv.download_block_ema_a(ctx, 5 + kp);
  const auto lv0_g_before = curv.download_block_ema_g(ctx, 5 + kp);
  const auto lv1_a_before = curv.download_block_ema_a(ctx, 6);
  const auto lv1_g_before = curv.download_block_ema_g(ctx, 6);
  const auto ek_state_before = ek_opt.download_state(ctx);

  // Execute full 3-part `det_mitosis` curvature transport (`kp = 0 -> kd = 2`):
  curv.copy_diag_block_det_cols(ctx, 0, /*rows=*/1, K, /*cols_per_det=*/1, kp, kd);
  curv.copy_diag_block_det_cols(ctx, 1, /*rows=*/2, K, M, kp, kd);
  curv.copy_kron_g_det_cols(ctx, 2, K, M, kp, kd);
  curv.copy_kron_g_det_cols(ctx, 4, K, M, kp, kd);
  curv.copy_kron_block_factors(ctx, 5 + kp, 5 + kd);
  REQUIRE_TRUE(!curv.eigenbases_ready() && !curv.inverses_ready(),
               "mitosis factor copies invalidate cached eigenbases & inverses");

  const std::vector<std::size_t> affected_kron = {2, 4, 5 + kd};
  ek_opt.refresh_eigenbases_and_reset_kron_blocks(ctx, affected_kron);
  REQUIRE_TRUE(curv.eigenbases_ready(), "refresh_eigenbases_and_reset_kron_blocks restores eigenbases_ready()");

  // Verify (a): Diagonal blocks copied `kd <- kp` and preserved `k != kd`:
  const auto dw_after = curv.download_block_ema_diag(ctx, 0);
  const auto pi_after = curv.download_block_ema_diag(ctx, 1);
  REQUIRE_TRUE(dw_after[kd] == dw_before[kp] && dw_after[0] == dw_before[0] && dw_after[1] == dw_before[1],
               "det_log_weights d_ema_diag[kd] <- d_ema_diag[kp]");
  for (std::size_t row = 0; row < 2; ++row) {
    for (std::size_t k = 0; k < K; ++k) {
      const std::size_t src_k = (k == kd) ? kp : k;
      for (std::size_t m = 0; m < M; ++m) {
        REQUIRE_TRUE(pi_after[row * 6 + k * M + m] == pi_before[row * 6 + src_k * M + m],
                     "env_pi d_ema_diag[kd] <- d_ema_diag[kp]");
      }
    }
  }

  // Verify (b): Congruent `G' = T G T^T` + symmetry + PSD eigenvalues >= -1e-12 on orbital_1e & QmcBlockedDense:
  auto check_congruent_psd = [&](const std::vector<double>& g_prev, const std::vector<double>& g_new, std::size_t dg) {
    const std::size_t stride = K * M;
    for (std::size_t i = 0; i < dg; ++i) {
      const std::size_t gi = i / stride, ri = i % stride, di = ri / M;
      const std::size_t si = (di == kd) ? (gi * stride + kp * M + (ri % M)) : i;
      for (std::size_t j = 0; j < dg; ++j) {
        const std::size_t gj = j / stride, rj = j % stride, dj = rj / M;
        const std::size_t sj = (dj == kd) ? (gj * stride + kp * M + (rj % M)) : j;
        REQUIRE_TRUE(std::abs(g_new[i * dg + j] - g_prev[si * dg + sj]) <= 1.0e-15,
                     "congruent G' = T G T^T entry match");
        REQUIRE_TRUE(std::abs(g_new[i * dg + j] - g_new[j * dg + i]) <= 1.0e-14, "G' symmetry");
      }
    }
    std::vector<double> eig_vecs(dg * dg, 0.0);
    std::vector<double> w(dg, 0.0);
    REQUIRE_TRUE(core::linalg::eigh_symmetric(core::ConstMatrixView(g_new.data(), dg, dg), w.data(),
                                              core::MatrixView<double>(eig_vecs.data(), dg, dg)) == 0,
                 "eigh_symmetric succeeds on congruent G'");
    for (double ev : w) {
      REQUIRE_TRUE(std::isfinite(ev) && ev >= -1.0e-12, "congruent G' preserves PSD");
    }
  };
  check_congruent_psd(o1_g_before, curv.download_block_ema_g(ctx, 4), 6);
  check_congruent_psd(qmc_g0_before, curv.download_block_ema_g(ctx, 2, 0), 18);
  check_congruent_psd(qmc_g1_before, curv.download_block_ema_g(ctx, 2, 1), 18);

  // Per-det lowrank_v_kron[kd] copied from [kp]; [1] and backbone untouched:
  REQUIRE_TRUE(max_abs_diff(curv.download_block_ema_a(ctx, 5 + kd).data(), lv0_a_before.data(), 9) == 0.0,
               "lowrank_v_kron[kd] d_ema_a copied from [kp]");
  REQUIRE_TRUE(max_abs_diff(curv.download_block_ema_g(ctx, 5 + kd).data(), lv0_g_before.data(), 4) == 0.0,
               "lowrank_v_kron[kd] d_ema_g copied from [kp]");
  REQUIRE_TRUE(max_abs_diff(curv.download_block_ema_a(ctx, 6).data(), lv1_a_before.data(), 9) == 0.0 &&
                   max_abs_diff(curv.download_block_ema_g(ctx, 6).data(), lv1_g_before.data(), 4) == 0.0,
               "unaffected lowrank_v_kron[1] preserved");
  REQUIRE_TRUE(max_abs_diff(curv.download_block_ema_a(ctx, 3).data(), bb_a_before.data(), 16) == 0.0 &&
                   max_abs_diff(curv.download_block_ema_g(ctx, 3).data(), bb_g_before.data(), 9) == 0.0,
               "unaffected backbone Kronecker factors preserved");

  // Verify (c): Affected Kronecker blocks' `d_ekfac_diag_ema` seeded to `(1 - beta^ek_steps) * d_kfac_diag`,
  // while unaffected backbone & Diagonal blocks retain their exact pre-mitosis `d_ekfac_diag_ema`:
  const auto ek_state_after = ek_opt.download_state(ctx);
  const double want_seed = 1.0 - std::pow(ek_cfg.ekfac_ema_decay, static_cast<double>(ek_opt.ekfac_step_count()));
  std::vector<bool> is_affected_param(P, false);
  for (std::size_t j = 15; j < 123; ++j)
    is_affected_param[j] = true;  // blk 2 (QmcBlockedDense)
  for (std::size_t j = 135; j < 165; ++j)
    is_affected_param[j] = true;  // blk 4 (folded bias 135..141 + weight 141..165)
  for (std::size_t j = 165 + kd * 6; j < 165 + (kd + 1) * 6; ++j)
    is_affected_param[j] = true;  // blk 5 + kd

  for (std::size_t j = 0; j < P; ++j) {
    if (is_affected_param[j]) {
      const double want = want_seed * ek_state_after.kfac_diag[j];
      REQUIRE_TRUE(std::abs(ek_state_after.ekfac_diag_ema[j] - want) <= 1.0e-14,
                   "affected Kronecker d_ekfac_diag_ema seeded with bias-scaled refreshed d_kfac_diag");
    } else {
      REQUIRE_TRUE(ek_state_after.ekfac_diag_ema[j] == ek_state_before.ekfac_diag_ema[j],
                   "unaffected block d_ekfac_diag_ema preserved across mitosis");
    }
  }

  // Post-mitosis EkSpring step must be finite without any 100x un-bias-corrected step spike:
  const auto post_st = ek_opt.step_from_subsample(ctx, d_params.data(), d_grad.data(), O_view, {}, r, -1.0, 0.1);
  REQUIRE_TRUE(!post_st.nan_rolled_back && std::isfinite(post_st.step_norm) && post_st.step_norm > 0.0 &&
                   post_st.step_norm < 5.0 * ref_step_norm,
               "post-mitosis EkSpring step finite and free of bias-reset spike");

  // Also verify KSpring & KFAC synchronous `update_inverses` after mitosis curvature transport:
  KSpringConfig ks_cfg{};
  ks_cfg.subsample_size = r;
  GpuKSpringOptimizer<double> ks_opt(ks_cfg, blks, P, &ctx, d_params.data());
  ks_opt.curvature().set_centered_marginal_mode(ctx, true);
  ks_opt.curvature().update_ema_from_centered_scores(ctx, O_view, 0.95);
  (void)ks_opt.step_from_subsample(ctx, d_params.data(), d_grad.data(), O_view, {}, r, -1.0, 0.1);
  ks_opt.curvature().copy_diag_block_det_cols(ctx, 1, 2, K, M, kp, kd);
  ks_opt.curvature().copy_kron_g_det_cols(ctx, 4, K, M, kp, kd);
  ks_opt.curvature().copy_kron_block_factors(ctx, 5 + kp, 5 + kd);
  ks_opt.curvature().update_inverses(ctx, ks_opt.curvature().last_identity_weight());
  REQUIRE_TRUE(ks_opt.curvature().inverses_ready(), "KSpring curvature inverses synchronously refreshed");
  const auto ks_post = ks_opt.step_from_subsample(ctx, d_params.data(), d_grad.data(), O_view, {}, r, -1.0, 0.1);
  REQUIRE_TRUE(!ks_post.nan_rolled_back && std::isfinite(ks_post.step_norm), "post-mitosis KSpring step finite");

  KfacConfig kf_cfg{};
  GpuKfacOptimizer<double> kf_opt(kf_cfg, blks, P, &ctx);
  kf_opt.set_centered_marginal_mode(ctx, true);
  kf_opt.update_ema_from_centered_scores(ctx, O_view, 0.95);
  (void)kf_opt.step(ctx, d_params.data(), d_grad.data(), {}, r, -1.0, 0.1);
  kf_opt.copy_diag_block_det_cols(ctx, 0, 1, K, 1, kp, kd);
  kf_opt.copy_kron_g_det_cols(ctx, 4, K, M, kp, kd);
  kf_opt.update_inverses(ctx, kf_opt.last_identity_weight());
  REQUIRE_TRUE(kf_opt.inverses_ready(), "KFAC inverses synchronously refreshed");
  const auto kf_post = kf_opt.step(ctx, d_params.data(), d_grad.data(), {}, r, -1.0, 0.1);
  REQUIRE_TRUE(std::isfinite(kf_post.step_norm), "post-mitosis KFAC step finite");
}

}  // namespace

int main() {
  if (device_count() <= 0) {
    std::puts("SKIP: no CUDA GPU");
    return 0;
  }
  CudaContext ctx(0, 256ULL * 1024ULL * 1024ULL, MatmulPrecision::kPedanticFp32);
  std::printf("=== Running ferminet_cuda_opt test suite on GPU %d: %s (sm_%d%d, %.1f GiB) ===\n", ctx.device_id(),
              ctx.props().name.c_str(), ctx.props().major, ctx.props().minor,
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
  test_ekspring_det_weights_controls_gpu(ctx);
  std::printf("[PASS] 6. Universal Progressive FS-Matched Adam-EK-SPRING & det_weights damping/WD controls\n");

  test_centered_diag_and_centered_shrink_gpu(ctx);
  std::printf(
      "[PASS] 7. O1 center_diag & O2 CenteredShrink CPU/GPU parity (KFAC + EK-SPRING Path 2A & 2B, FP64 & FP32)\n");

  test_ekspring_p1_centered_ring_gpu(ctx);
  test_res_optimizer_gpu(ctx);
  std::printf("[PASS] 7. EK-SPRING P-I & RES (CK-EKFAC + BF16/FP64 Geodesic Ring + exact Ring RNC)\n");

  test_res_vjp_geodesic_and_adaptive_fs_gpu(ctx);
  std::printf(
      "[PASS] 8. RES Full-Batch VJP Geodesic (Self2pt/Polar4pt, Path2A/2B, rs=1/4) + MAD Clip + Comparative Rejection "
      "+ Adaptive FS-TR\n");

  test_analytical_fubini_study_and_christoffel_geodesic_gpu(ctx);
  std::printf(
      "[PASS] 9. Analytical Fubini-Study metric & Christoffel geodesic verification on CUDA FP64 (kappa=0,1.5)\n");

  test_cuda_oos_guard_and_nonfinite_oos(ctx);
  std::printf("[PASS] 10. CUDA Disjoint OOS Guard, Adaptive FS-TR, Non-Finite OOS Protection & 10-MAD Parity\n");

  test_cuda_ring_reenable_and_md_drift_flush(ctx);
  std::printf("[PASS] 11. CUDA Ring Re-Enable Regression (FP64/FP32) & m_diag Drift Auto-Flush\n");

  test_pr50_audit_regressions_gpu(ctx);
  std::printf(
      "[PASS] 12. PR #50 Audit Regressions (CK-EKFAC second_order/prog_adam, !oos_invalid det_weights_wd, f2 overflow "
      "guards)\n");

  // 13. GpuKfacOptimizer determinant-gauge curvature rescaling (`c_b^{-2}` diagonal & `D_R^{-1} G D_R^{-1}`):
  {
    std::vector<ParamBlockMeta> blks(3);
    // Block 0: Diagonal `[2, 3*2]` (`rows=2, K=3, M=2`, size=12)
    blks[0].name = "env_pi";
    blks[0].offset = 0;
    blks[0].size = 12;
    blks[0].kfac_type = ParamBlockType::Diagonal;
    blks[0].shape = {2, 6};
    // Block 1: RepeatedDenseKronecker `[4, 6]` (`K=3, M=2`)
    blks[1].name = "orb_1e";
    blks[1].offset = 12;
    blks[1].size = 24;
    blks[1].in_dim = 4;
    blks[1].out_dim = 6;
    blks[1].repeat_count = 2;
    blks[1].kfac_type = ParamBlockType::RepeatedDenseKronecker;
    blks[1].shape = {4, 6};
    // Block 2: Per-det Kronecker `[3, 2]`
    blks[2].name = "lv_0";
    blks[2].offset = 36;
    blks[2].size = 6;
    blks[2].in_dim = 3;
    blks[2].out_dim = 2;
    blks[2].repeat_count = 2;
    blks[2].kfac_type = ParamBlockType::RepeatedDenseKronecker;
    blks[2].shape = {3, 2};

    const std::size_t P = 42;
    const std::size_t r = 8;
    KfacConfig kcfg{};
    GpuKfacOptimizer<double> curv(kcfg, blks, P);
    curv.init(ctx, blks, P);
    curv.set_centered_marginal_mode(ctx, true);

    std::vector<double> h_O(r * P);
    for (std::size_t i = 0; i < r * P; ++i) {
      h_O[i] = 0.1 * std::sin(0.37 * static_cast<double>(i + 1));
    }
    DeviceBuffer<double> d_O;
    d_O.upload(h_O.data(), h_O.size(), ctx.stream());
    curv.update_ema_from_centered_scores(ctx, ConstDeviceMatrixView<double>(d_O.data(), r, P), 0.95);
    curv.update_eigenbases(ctx);
    if (!curv.eigenbases_ready()) {
      std::fprintf(stderr, "FAIL: curv.eigenbases_ready() must be true after update_eigenbases\n");
      return 1;
    }

    const auto diag0 = curv.download_block_ema_diag(ctx, 0);
    const auto g0 = curv.download_block_ema_g(ctx, 1);
    const auto a2_0 = curv.download_block_ema_a(ctx, 2);
    const auto g2_0 = curv.download_block_ema_g(ctx, 2);

    const double inv_c[3] = {2.0, 0.8, 1.25};
    const double inv_c2[3] = {4.0, 0.64, 1.5625};
    curv.rescale_diag_block_det_cols(ctx, 0, /*rows=*/2, /*K=*/3, /*cols_per_det=*/2, inv_c2);
    const double rho = curv.rescale_kron_g_det_cols(ctx, 1, /*K=*/3, /*cols_per_det=*/2, inv_c);
    curv.rescale_kron_block_scalars(ctx, 2, /*scale_a=*/1.44, /*scale_g=*/0.25);

    if (curv.eigenbases_ready() || curv.inverses_ready()) {
      std::fprintf(stderr, "FAIL: rescale_kron_g_det_cols must invalidate eigenbases & inverses\n");
      return 1;
    }

    const auto diag1 = curv.download_block_ema_diag(ctx, 0);
    const auto g1 = curv.download_block_ema_g(ctx, 1);
    const auto a2_1 = curv.download_block_ema_a(ctx, 2);
    const auto g2_1 = curv.download_block_ema_g(ctx, 2);

    for (std::size_t row = 0; row < 2; ++row) {
      for (std::size_t col = 0; col < 6; ++col) {
        const double want = diag0[row * 6 + col] * inv_c2[col / 2];
        if (std::abs(diag1[row * 6 + col] - want) > 1.0e-13) {
          std::fprintf(stderr, "FAIL: rescale_diag_block_det_cols mismatch\n");
          return 1;
        }
      }
    }
    double tr0 = 0.0, tr1 = 0.0;
    for (std::size_t i = 0; i < 6; ++i) {
      tr0 += g0[i * 6 + i];
      tr1 += g1[i * 6 + i];
      for (std::size_t j = 0; j < 6; ++j) {
        const double want = g0[i * 6 + j] * inv_c[i / 2] * inv_c[j / 2];
        if (std::abs(g1[i * 6 + j] - want) > 1.0e-13) {
          std::fprintf(stderr, "FAIL: rescale_kron_g_det_cols congruent entry mismatch\n");
          return 1;
        }
      }
    }
    if (std::abs(rho - (tr1 / tr0)) > 1.0e-12) {
      std::fprintf(stderr, "FAIL: rescale_kron_g_det_cols trace ratio mismatch\n");
      return 1;
    }
    for (std::size_t i = 0; i < a2_0.size(); ++i) {
      if (std::abs(a2_1[i] - 1.44 * a2_0[i]) > 1.0e-13) {
        std::fprintf(stderr, "FAIL: rescale_kron_block_scalars A mismatch\n");
        return 1;
      }
    }
    for (std::size_t i = 0; i < g2_0.size(); ++i) {
      if (std::abs(g2_1[i] - 0.25 * g2_0[i]) > 1.0e-13) {
        std::fprintf(stderr, "FAIL: rescale_kron_block_scalars G mismatch\n");
        return 1;
      }
    }
    std::printf("[PASS] 13. GpuKfacOptimizer determinant-gauge curvature transport (c_b^{-2} & D_R^{-1} G D_R^{-1})\n");
  }

  test_p0_1d_optimizer_mismatch_throws(ctx);
  std::printf("[PASS] 14. P0.1d Optimizer num_params & blocks_ mismatch throws std::invalid_argument\n");

  test_det_mitosis_curvature_transport_gpu(ctx);
  std::printf(
      "[PASS] 15. Determinant mitosis curvature transport (diag copy, PSD G' = T G T^T, bias-aware EKFAC reset)\n");

  test_p1_2a_concurrent_ozaki_fp64_accuracy(ctx);

  benchmark_rtx4090_optimizers(ctx);
  std::printf("=== ALL ferminet_cuda_opt TESTS PASSED (100%%) ===\n");
  return 0;
}
