// End-to-end CUDA GPU training verification (`GpuTrainer<T>` & `CudaTrainerRunner`):
//   1. He (2e) FP32 & FP64 GPU P-SPRING convergence (< 1 mHa of -2.903724 Ha)
//   2. Li (3e) On-GPU STO-3G HF orbital-MSE pretraining + GPU P-SPRING (< 1 mHa of -7.478060 Ha)
//   3. Be (4e) On-GPU HF pretraining + GPU Native KFAC convergence
//   4. C_ccecp (4 valence e) GPU Batched Nonlocal ccECP + GPU P-SPRING convergence
//   5. Bidirectional CPU <-> GPU (.npz) checkpoint save/restore continuity
//   6. Large-scale CH4 (10e) & C2H4 (16e Psiformer, column-sharded SPRING) at B = 4096 in FP32
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "ferminet/cuda/runtime.hpp"
#include "ferminet/cuda/trainer.hpp"
#include "ferminet/train/trainer.hpp"

using namespace ferminet;

namespace {

int g_fail = 0;

#define CHECK(cond, ...)                                               \
  do {                                                                 \
    if (!(cond)) {                                                     \
      std::fprintf(stderr, "  [FAIL] %s:%d: %s | ", __FILE__, __LINE__, #cond); \
      std::fprintf(stderr, __VA_ARGS__);                               \
      std::fprintf(stderr, "\n");                                      \
      ++g_fail;                                                        \
    }                                                                  \
  } while (0)

using Clock = std::chrono::steady_clock;
double secs_since(Clock::time_point t0) {
  return std::chrono::duration<double>(Clock::now() - t0).count();
}

double tail_mean_energy(const std::vector<train::TrainStepStats>& h, std::size_t tail_n) {
  tail_n = std::min(tail_n, h.size());
  if (tail_n == 0) return 0.0;
  double s = 0.0;
  for (std::size_t i = h.size() - tail_n; i < h.size(); ++i) s += h[i].energy;
  return s / static_cast<double>(tail_n);
}

opt::FermiNetConfig make_test_cfg(const std::string& preset,
                                  std::size_t batch,
                                  const std::string& optimizer) {
  opt::FermiNetConfig c = train::make_preset(preset);
  c.batch_size = batch;
  c.network.network_type = "ferminet";
  c.network.determinants = 8;
  c.network.ferminet.hidden_dims = {{64, 16}, {64, 16}, {64, 16}};
  c.network.envelope = "isotropic";
  c.pretrain.method = "none";
  c.mcmc.kernel = "rwmh";
  c.mcmc.steps = 10;
  c.mcmc.burn_in = 200;
  c.mcmc.move_width = 0.25;
  c.optim.optimizer = optimizer;
  c.optim.clip_local_energy = 5.0;
  c.optim.clip_median = true;
  c.log.save_path.clear();
  c.log.restore_path.clear();
  c.sync_subconfigs();
  return c;
}

cuda::GpuTrainerOptions make_gpu_opts(cuda::CudaPrecision prec, std::uint64_t seed = 7) {
  cuda::GpuTrainerOptions o;
  o.seed = seed;
  o.device_id = 0;
  o.precision = prec;
  o.verbose = true;
  o.print_every = 150;
  o.write_outputs = false;
  return o;
}

// -----------------------------------------------------------------------------
// 1. He (2e) GPU P-SPRING in BOTH FP32 and FP64 (< 1 mHa of -2.903724 Ha)
// -----------------------------------------------------------------------------
void test_he_spring_fp32_and_fp64() {
  for (auto prec : {cuda::CudaPrecision::kFp32, cuda::CudaPrecision::kFp64}) {
    std::printf("\n=== 1. He (2e) GPU P-SPRING [%s] -> exact -2.903724 Ha ===\n",
                cuda::cuda_precision_name(prec));
    auto c = make_test_cfg("he", 1024, "spring");
    c.optim.lr = {0.05, 1.0, 1000.0};
    c.optim.spring.damping.damping = 1e-3;
    c.optim.spring.norm_constraint = 0.015;
    c.sync_subconfigs();
    c.optim.spring.lr = c.optim.lr;

    const auto t0 = Clock::now();
    cuda::CudaTrainerRunner tr(c, make_gpu_opts(prec, 7));
    tr.burn_in(200);
    const auto h = tr.run(450);
    const double e = tail_mean_energy(h, 120);
    const double err_mha = (e - (-2.903724)) * 1e3;
    std::printf("  He [%s] <E>_last120 = %.6f Ha (err %+.3f mHa) in %.2f s (%.2f ms/step)\n",
                cuda::cuda_precision_name(prec), e, err_mha, secs_since(t0),
                1e3 * secs_since(t0) / 450.0);
    CHECK(std::isfinite(e) && std::abs(err_mha) < 1.0,
          "He [%s] energy %.6f Ha exceeded 1.0 mHa tolerance (err = %+.3f mHa)",
          cuda::cuda_precision_name(prec), e, err_mha);
  }
}

// -----------------------------------------------------------------------------
// 2. Li (3e) On-GPU STO-3G HF Pretrain + GPU P-SPRING (< 1 mHa of -7.478060 Ha)
// -----------------------------------------------------------------------------
void test_li_hf_pretrain_and_spring() {
  std::printf("\n=== 2. Li (3e) On-GPU HF Pretrain + GPU P-SPRING [fp32] -> -7.478060 Ha ===\n");
  auto c = make_test_cfg("li", 1024, "spring");
  c.pretrain.method = "hf";
  c.pretrain.iterations = 400;
  c.optim.lr = {0.05, 1.0, 1000.0};
  c.optim.spring.damping.damping = 1e-3;
  c.optim.spring.norm_constraint = 0.015;
  c.sync_subconfigs();
  c.optim.spring.lr = c.optim.lr;

  const auto t0 = Clock::now();
  cuda::CudaTrainerRunner tr(c, make_gpu_opts(cuda::CudaPrecision::kFp32, 13));
  const auto pre_hist = tr.pretrain();
  CHECK(pre_hist.losses.size() == 400 &&
            pre_hist.losses.back() < 0.25 * pre_hist.losses.front(),
        "Li GPU HF pretrain orbital MSE did not drop >= 4x (%.4e -> %.4e)",
        pre_hist.losses.empty() ? -1.0 : pre_hist.losses.front(),
        pre_hist.losses.empty() ? -1.0 : pre_hist.losses.back());

  tr.burn_in(200);
  const auto h = tr.run(650);
  const double e = tail_mean_energy(h, 150);
  const double err_mha = (e - (-7.478060)) * 1e3;
  std::printf("  Li [fp32] <E>_last150 = %.6f Ha (err %+.3f mHa) in %.2f s\n", e, err_mha,
              secs_since(t0));
  CHECK(std::isfinite(e) && std::abs(err_mha) < 1.0,
        "Li [fp32] energy %.6f Ha exceeded 1.0 mHa tolerance (err = %+.3f mHa)", e, err_mha);
}

// -----------------------------------------------------------------------------
// 3. Be (4e) On-GPU HF Pretrain + Native GPU KFAC Convergence
// -----------------------------------------------------------------------------
void test_be_kfac() {
  std::printf("\n=== 3. Be (4e) On-GPU HF Pretrain + GPU KFAC [fp32] -> -14.66736 Ha ===\n");
  auto c = make_test_cfg("be", 1024, "kfac");
  c.network.jastrow = "simple_ee";
  c.pretrain.method = "hf";
  c.pretrain.iterations = 300;
  c.optim.lr = {0.05, 1.0, 1000.0};
  c.optim.kfac.damping = 1e-3;
  c.optim.kfac.norm_constraint = 1e-3;
  c.sync_subconfigs();
  c.optim.kfac.lr = c.optim.lr;

  const auto t0 = Clock::now();
  cuda::CudaTrainerRunner tr(c, make_gpu_opts(cuda::CudaPrecision::kFp32, 19));
  tr.pretrain();
  tr.burn_in(200);
  const auto h = tr.run(650);
  const double e = tail_mean_energy(h, 150);
  const double err_mha = (e - (-14.66736)) * 1e3;
  std::printf("  Be KFAC [fp32] <E>_last120 = %.6f Ha (err %+.2f mHa) in %.2f s\n", e, err_mha,
              secs_since(t0));
  CHECK(std::isfinite(e) && std::abs(err_mha) < 7.5,
        "Be KFAC [fp32] energy %.6f Ha off by %+.2f mHa", e, err_mha);
}

// -----------------------------------------------------------------------------
// 4. C_ccecp (4 valence e) GPU Batched Nonlocal ccECP Convergence
// -----------------------------------------------------------------------------
void test_carbon_ccecp_gpu() {
  std::printf("\n=== 4. C_ccecp (4 valence e) GPU Nonlocal ECP + P-SPRING [fp32] -> -5.41751 Ha ===\n");
  auto c = make_test_cfg("c_ccecp", 1024, "spring");
  c.optim.lr = {0.05, 1.0, 1000.0};
  c.optim.spring.damping.damping = 1e-3;
  c.optim.spring.norm_constraint = 0.02;
  c.sync_subconfigs();
  c.optim.spring.lr = c.optim.lr;

  const auto t0 = Clock::now();
  cuda::CudaTrainerRunner tr(c, make_gpu_opts(cuda::CudaPrecision::kFp32, 23));
  tr.initialize();
  CHECK(tr.system().num_electrons() == 4, "Expected 4 valence electrons for C_ccecp, got %zu",
        tr.system().num_electrons());
  tr.burn_in(200);
  const auto h = tr.run(750);
  const double e = tail_mean_energy(h, 120);
  // Exact Carbon ^3P ccECP CCSD(T)/FCI energy (Bennett et al., JCP 147, 244108, 2017): -5.41751 Ha
  const double err_mha = (e - (-5.41751)) * 1e3;
  std::printf("  C_ccecp [fp32] <E>_last120 = %.6f Ha (err %+.2f mHa vs -5.41751) in %.2f s\n", e,
              err_mha, secs_since(t0));
  CHECK(std::isfinite(e) && std::abs(err_mha) < 8.0,
        "C_ccecp [fp32] energy %.6f Ha off by %+.2f mHa", e, err_mha);
}

// -----------------------------------------------------------------------------
// 5. Bidirectional CPU <-> GPU `.npz` Checkpoint Interchangeability
// -----------------------------------------------------------------------------
void test_checkpoint_interchangeability() {
  std::printf("\n=== 5. CPU <-> GPU (.npz) Checkpoint Save/Restore Interchangeability ===\n");
  const char* tmp_env = std::getenv("TMPDIR");
  const std::filesystem::path base_tmp =
      (tmp_env != nullptr && tmp_env[0] != '\0') ? std::filesystem::path(tmp_env)
                                                 : std::filesystem::temp_directory_path();
  const std::filesystem::path ckpt_dir = base_tmp / "ferminet_cuda_ckpt_test";
  std::filesystem::remove_all(ckpt_dir);
  std::filesystem::create_directories(ckpt_dir);

  auto c = make_test_cfg("he", 128, "spring");
  c.mcmc.burn_in = 20;
  c.sync_subconfigs();

  auto gopts = make_gpu_opts(cuda::CudaPrecision::kFp32, 31);
  gopts.verbose = false;
  cuda::CudaTrainerRunner gpu_f32(c, gopts);
  gpu_f32.burn_in(20);
  gpu_f32.run(5);
  const auto [e_gpu32, v_gpu32] = gpu_f32.evaluate_energy();
  const std::string npz_gpu = gpu_f32.save_checkpoint(ckpt_dir.string());

  // Restore GPU FP32 checkpoint into CPU Trainer AND GPU FP64 Trainer:
  train::TrainerOptions copts;
  copts.seed = 31;
  copts.verbose = false;
  copts.write_outputs = false;
  train::Trainer cpu_tr(c, copts);
  cpu_tr.initialize();
  CHECK(cpu_tr.restore_checkpoint(npz_gpu), "CPU Trainer failed to restore GPU .npz checkpoint");
  const auto [e_cpu, v_cpu] = cpu_tr.evaluate_energy();

  auto gopts64 = make_gpu_opts(cuda::CudaPrecision::kFp64, 31);
  gopts64.verbose = false;
  cuda::CudaTrainerRunner gpu_f64(c, gopts64);
  gpu_f64.initialize();
  CHECK(gpu_f64.restore_checkpoint(npz_gpu), "GPU FP64 failed to restore GPU FP32 .npz checkpoint");
  const auto [e_gpu64, v_gpu64] = gpu_f64.evaluate_energy();

  std::printf("  GPU-FP32 E = %.8f | CPU-restored E = %.8f | GPU-FP64-restored E = %.8f\n",
              e_gpu32, e_cpu, e_gpu64);
  CHECK(std::abs(e_cpu - e_gpu64) < 1e-11, "CPU vs GPU-FP64 restored energy mismatch %.3e",
        std::abs(e_cpu - e_gpu64));
  CHECK(std::abs(e_gpu32 - e_cpu) < 5e-5, "GPU-FP32 vs CPU restored energy mismatch %.3e",
        std::abs(e_gpu32 - e_cpu));

  // Advance CPU Trainer 3 steps, save CPU `.npz`, restore back into GPU FP32:
  cpu_tr.run(3);
  const std::string npz_cpu = cpu_tr.save_checkpoint((ckpt_dir / "cpu_out").string());
  CHECK(gpu_f32.restore_checkpoint(npz_cpu) && gpu_f32.current_step() == cpu_tr.current_step(),
        "GPU FP32 failed to restore CPU .npz checkpoint");
  const auto s_cont = gpu_f32.step();
  CHECK(s_cont.finite, "GPU continuation step after CPU checkpoint restore was non-finite");

  std::filesystem::remove_all(ckpt_dir);
}

// -----------------------------------------------------------------------------
// 6. Production Scale CH4 (10e) & C2H4 (16e Psiformer, B = 4096 FP32!)
// -----------------------------------------------------------------------------
void test_ch4_and_c2h4_b4096_fp32() {
  std::printf("\n=== 6. Production Scale CH4 (10e) & C2H4 (16e Psiformer) at B = 4096 [fp32] ===\n");

  // 6a. CH4 (10e) FermiNet (256, 32)x4, 16 dets, B = 4096, GPU P-SPRING (dense in-VRAM d_spring_O_)
  {
    opt::FermiNetConfig ch4 = train::make_preset("ch4");
    ch4.batch_size = 4096;
    ch4.network.network_type = "ferminet";
    ch4.network.determinants = 16;
    ch4.pretrain.method = "none";
    ch4.mcmc.kernel = "rwmh";
    ch4.mcmc.steps = 10;
    ch4.mcmc.burn_in = 5;
    ch4.optim.optimizer = "spring";
    ch4.sync_subconfigs();

    auto gopts = make_gpu_opts(cuda::CudaPrecision::kFp32, 42);
    gopts.print_every = 1;
    cuda::CudaTrainerRunner tr(ch4, gopts);
    tr.burn_in(2);
    const auto st = tr.step();
    std::printf("  CH4 (10e, FermiNet P=%zu, B=4096) P-SPRING step: E=%.4f Ha | %.1f ms (mcmc %.1f, E_L %.1f, opt %.1f)\n",
                tr.num_params(), st.energy, st.step_time_ms, st.mcmc_time_ms, st.energy_time_ms,
                st.update_time_ms);
    CHECK(st.finite, "CH4 B=4096 FP32 P-SPRING step produced non-finite stats");
  }

  // 6b. C2H4 (16e: 2 C + 4 H) Psiformer (4L, 4x64, MLP 256, 16 dets, P ~ 1.71M) at B = 4096!
  //     Note: 4096 * 1.71M * 4 bytes = 28.0 GB > 24 GB VRAM -> automatically exercises
  //     `GpuSpringOptimizer::step_column_sharded` inside `GpuTrainer` with zero OOM!
  {
    opt::FermiNetConfig c2h4;
    c2h4.batch_size = 4096;
    c2h4.system.electrons = {8, 8};
    c2h4.system.molecule = {
        Atom("C", 6, {0.0, 0.0, -1.265}),
        Atom("C", 6, {0.0, 0.0, +1.265}),
        Atom("H", 1, {0.0, +1.745, -2.329}),
        Atom("H", 1, {0.0, -1.745, -2.329}),
        Atom("H", 1, {0.0, +1.745, +2.329}),
        Atom("H", 1, {0.0, -1.745, +2.329}),
    };
    c2h4.network.network_type = "psiformer";
    c2h4.network.determinants = 16;
    c2h4.network.jastrow = "simple_ee";
    c2h4.pretrain.method = "none";
    c2h4.mcmc.kernel = "rwmh";
    c2h4.mcmc.steps = 10;
    c2h4.mcmc.burn_in = 2;
    c2h4.optim.optimizer = "spring";
    c2h4.sync_subconfigs();

    auto gopts = make_gpu_opts(cuda::CudaPrecision::kFp32, 43);
    gopts.print_every = 1;
    cuda::CudaTrainerRunner tr(c2h4, gopts);
    tr.burn_in(1);
    const auto st = tr.step();
    std::printf("  C2H4 (16e, Psiformer P=%zu, B=4096) Sharded P-SPRING step: E=%.4f Ha | %.1f ms (mcmc %.1f, E_L %.1f, opt %.1f)\n",
                tr.num_params(), st.energy, st.step_time_ms, st.mcmc_time_ms, st.energy_time_ms,
                st.update_time_ms);
    CHECK(st.finite, "C2H4 B=4096 FP32 Psiformer Sharded P-SPRING step produced non-finite stats");
  }
}

// -----------------------------------------------------------------------------
// 7. He (2e) GPU EK-SPRING v2 + UNR-GHMC (FP32 & FP64) + K-SPRING (FP32) + Ckpt
// -----------------------------------------------------------------------------
void test_he_ekspring_kspring_and_ghmc() {
  for (auto prec : {cuda::CudaPrecision::kFp32, cuda::CudaPrecision::kFp64}) {
    std::printf("\n=== 7a. He (2e) GPU EK-SPRING v2 + UNR-GHMC [%s] -> exact -2.903724 Ha ===\n",
                cuda::cuda_precision_name(prec));
    auto c = make_test_cfg("he", 512, "ekspring");
    c.mcmc.kernel = "unr_ghmc";
    c.mcmc.steps = 5;
    c.mcmc.momentum_persistence = 0.65;
    c.mcmc.metric_drift = true;
    c.optim.lr = {0.05, 1.0, 1000.0};
    c.optim.ekspring.subsample_size = 128;
    c.optim.ekspring.use_ekfac = true;
    c.optim.ekspring.ekfac_mode = opt::EkfacMode::TraceMatched;
    c.optim.ekspring.use_pi_damping = true;
    c.optim.ekspring.use_oos_trust_region = true;
    c.optim.ekspring.use_geodesic = true;
    c.optim.ekspring.geodesic_warmup_steps = 50;
    c.sync_subconfigs();

    const auto t0 = Clock::now();
    cuda::CudaTrainerRunner tr(c, make_gpu_opts(prec, 11));
    tr.burn_in(100);
    // The subsampled EK-SPRING trajectory is still settling at 350 steps on H200.
    // Average three 100-step windows after the first 500 optimization steps.
    const auto h = tr.run(800);
    const double e = tail_mean_energy(h, 300);
    const double err_mha = (e - (-2.903724)) * 1e3;
    std::printf("  He EK-SPRING v2 + UNR-GHMC [%s] <E>_last300 = %.6f Ha (err %+.3f mHa) in %.2f s\n",
                cuda::cuda_precision_name(prec), e, err_mha, secs_since(t0));
    CHECK(std::isfinite(e) && std::abs(err_mha) < 2.0,
          "He EK-SPRING v2 [%s] energy %.6f Ha exceeded 2.0 mHa tolerance (err = %+.3f mHa)",
          cuda::cuda_precision_name(prec), e, err_mha);
  }

  std::printf("\n=== 7b. He (2e) GPU K-SPRING + UNR-MALA(metric_drift) [fp32] ===\n");
  {
    auto c = make_test_cfg("he", 512, "kspring");
    c.mcmc.kernel = "unr_mala";
    c.mcmc.steps = 5;
    c.mcmc.metric_drift = true;
    c.optim.lr = {0.05, 1.0, 1000.0};
    c.optim.kspring.subsample_size = 128;
    c.sync_subconfigs();

    cuda::CudaTrainerRunner tr(c, make_gpu_opts(cuda::CudaPrecision::kFp32, 17));
    tr.burn_in(100);
    const auto h = tr.run(300);
    const double e = tail_mean_energy(h, 100);
    const double err_mha = (e - (-2.903724)) * 1e3;
    std::printf("  He K-SPRING [fp32] <E>_last100 = %.6f Ha (err %+.3f mHa)\n", e, err_mha);
    CHECK(std::isfinite(e) && std::abs(err_mha) < 2.5,
          "He K-SPRING [fp32] energy %.6f Ha exceeded 2.5 mHa tolerance (err = %+.3f mHa)",
          e, err_mha);
  }
}

void test_nodusformer_gpu_kfac_and_spring() {
  std::printf("\n[8] NodusFormer GPU HF Pretrain + KFAC (Li) & C2H4 (16e, B=4096) FP32 KFAC\n");
  {
    opt::FermiNetConfig li = opt::presets::make_atom("Li");
    opt::presets::apply_nodusformer_preset(li);
    li.batch_size = 256;
    li.network.determinants = 4;
    li.network.nodusformer.num_layers = 4;
    li.network.nodusformer.embed_dim = 64;
    li.network.nodusformer.num_heads = 4;
    li.network.nodusformer.heads_dim = 8;
    li.network.nodusformer.qk_dim = 4;
    li.network.nodusformer.mlp_hidden_dims = {64};
    li.network.nodusformer.dense_steps = {1, 3};
    li.network.nodusformer.lowrank_rank = 6;
    li.network.nodusformer.pair_jastrow_ctx_dim = 8;
    li.network.nodusformer.pair_jastrow_hidden_dim = 16;
    li.pretrain.method = "hf";
    li.pretrain.iterations = 30;
    li.mcmc.kernel = "rwmh";
    li.mcmc.steps = 10;
    li.mcmc.burn_in = 10;
    li.optim.optimizer = "kfac";
    li.optim.lr = {0.03, 1.0, 1000.0};
    li.sync_subconfigs();

    auto gopts = make_gpu_opts(cuda::CudaPrecision::kFp32, 91);
    cuda::CudaTrainerRunner tr(li, gopts);
    const auto ph = tr.pretrain();
    CHECK(!ph.losses.empty() && ph.losses.back() < ph.losses.front(),
          "NodusFormer GPU HF pretrain loss did not decrease");
    tr.burn_in(10);
    const auto hist = tr.run(10);
    std::printf("  Li (3e, NodusFormer P=%zu, B=256) GPU KFAC: pretrain %.3e->%.3e | E=%.5f Ha (%.1f ms/step)\n",
                tr.num_params(), ph.losses.front(), ph.losses.back(), hist.back().energy,
                hist.back().step_time_ms);
    CHECK(hist.back().finite, "NodusFormer Li GPU KFAC step non-finite");
  }

  {
    opt::FermiNetConfig c2h4;
    c2h4.batch_size = 4096;
    c2h4.system.electrons = {8, 8};
    c2h4.system.molecule = {
        Atom("C", 6, {0.0, 0.0, -1.265}),
        Atom("C", 6, {0.0, 0.0, +1.265}),
        Atom("H", 1, {0.0, +1.745, -2.329}),
        Atom("H", 1, {0.0, -1.745, -2.329}),
        Atom("H", 1, {0.0, +1.745, +2.329}),
        Atom("H", 1, {0.0, -1.745, +2.329}),
    };
    opt::presets::apply_nodusformer_preset(c2h4);
    c2h4.pretrain.method = "none";
    c2h4.mcmc.kernel = "rwmh";
    c2h4.mcmc.steps = 10;
    c2h4.mcmc.burn_in = 1;
    c2h4.optim.optimizer = "kfac";
    c2h4.sync_subconfigs();

    auto gopts = make_gpu_opts(cuda::CudaPrecision::kFp32, 92);
    gopts.print_every = 1;
    cuda::CudaTrainerRunner tr(c2h4, gopts);
    tr.burn_in(1);
    const auto st = tr.step();
    std::printf("  C2H4 (16e, NodusFormer P=%zu, B=4096) GPU KFAC step: E=%.4f Ha | %.1f ms (mcmc %.1f, E_L %.1f, opt %.1f)\n",
                tr.num_params(), st.energy, st.step_time_ms, st.mcmc_time_ms, st.energy_time_ms,
                st.update_time_ms);
    CHECK(st.finite, "C2H4 B=4096 FP32 NodusFormer KFAC step produced non-finite stats");
  }
}

void test_nodusformer_ekspring_semh_and_ema() {
  std::printf("\n[9] NodusFormer GPU EK-SPRING v2 (r<B & r==B) + SE-MH + UNR-GHMC + GPU EMA\n");
  for (auto prec : {cuda::CudaPrecision::kFp32, cuda::CudaPrecision::kFp64}) {
    for (int variant = 0; variant < 2; ++variant) {
      // variant 0: r < B (B=64, r=32) + UNR-GHMC + OOS + Geodesic + GPU EMA
      // variant 1: r == B (B=32, r=32) + SE-MH (fast GPU single-electron) + Geodesic + GPU EMA
      opt::FermiNetConfig c = opt::presets::make_atom("Be");
      opt::presets::apply_nodusformer_preset(c);
      c.batch_size = (variant == 0) ? 64 : 32;
      c.network.determinants = 4;
      c.network.nodusformer.num_layers = 2;
      c.network.nodusformer.embed_dim = 64;
      c.network.nodusformer.num_heads = 4;
      c.network.nodusformer.heads_dim = 16;
      c.network.nodusformer.qk_dim = 8;
      c.network.nodusformer.mlp_hidden_dims = {64};
      c.network.nodusformer.dense_steps = {1};
      c.network.nodusformer.lowrank_rank = 8;
      c.network.nodusformer.pair_jastrow_ctx_dim = 8;
      c.network.nodusformer.pair_jastrow_hidden_dim = 16;
      c.pretrain.method = "none";
      c.mcmc.kernel = (variant == 0) ? "unr_ghmc" : "single_electron";
      c.mcmc.steps = (variant == 0) ? 5 : 1;
      c.mcmc.single_electron_steps = 1;
      c.mcmc.mtm_trials = 1;
      c.mcmc.burn_in = 0;
      c.optim.optimizer = "ekspring";
      c.optim.iterations = 6;
      c.optim.ema_decay = 0.9;
      c.optim.lr = {0.02, 1.0, 1000.0};
      c.optim.ekspring.subsample_size = 32;
      c.optim.ekspring.use_ekfac = true;
      c.optim.ekspring.ekfac_mode = opt::EkfacMode::TraceMatched;
      c.optim.ekspring.use_pi_damping = true;
      c.optim.ekspring.use_oos_trust_region = true;
      c.optim.ekspring.use_geodesic = true;
      c.optim.ekspring.geodesic_warmup_steps = 1;
      c.optim.ekspring.eig_update_every = 3;
      c.sync_subconfigs();

      cuda::CudaTrainerRunner tr(c, make_gpu_opts(prec, 101 + variant));
      const auto hist = tr.run(6);
      CHECK(hist.size() == 6 && hist.back().finite,
            "NodusFormer EK-SPRING v2 variant=%d [%s] produced non-finite stats",
            variant, cuda::cuda_precision_name(prec));
      const auto& ema = tr.ema_params();
      CHECK(ema.size() == tr.num_params(),
            "GPU EMA param size mismatch (%zu vs %zu)", ema.size(), tr.num_params());
      bool ema_fin = true;
      for (double v : ema) {
        if (!std::isfinite(v)) {
          ema_fin = false;
          break;
        }
      }
      CHECK(ema_fin, "GPU EMA params contain non-finite entries");
      std::printf("  Be NodusFormer EK-SPRING v2 (%s, %s) [%s]: E=%.5f Ha, pmove=%.3f, ema=%zu\n",
                  (variant == 0) ? "r<B UNR-GHMC" : "r==B SE-MH",
                  (variant == 0) ? "B=64,r=32" : "B=32,r=32",
                  cuda::cuda_precision_name(prec), hist.back().energy, hist.back().pmove,
                  ema.size());
    }
  }
}

void test_fir_nodusformer_ekspring_and_rollback_ema() {
  std::printf("\n[10] FiR-NodusFormer + EK-SPRING v2 (r<B split-VJP & r==B single-pass) + GPU EMA + NaN rollback\n");
  for (auto prec : {cuda::CudaPrecision::kFp32, cuda::CudaPrecision::kFp64}) {
    for (int variant = 0; variant < 2; ++variant) {
      opt::FermiNetConfig c = opt::presets::make_atom("Be");
      opt::presets::apply_fir_nodusformer_preset(c);
      c.batch_size = (variant == 0) ? 64 : 32;
      c.network.determinants = 4;
      c.network.fir_nodusformer.num_layers = 2;
      c.network.fir_nodusformer.embed_dim = 64;
      c.network.fir_nodusformer.num_heads = 2;
      c.network.fir_nodusformer.heads_dim = 32;
      c.network.fir_nodusformer.qk_dim = 8;
      c.network.fir_nodusformer.mlp_hidden_dims = {64};
      c.network.fir_nodusformer.dense_steps = std::vector<int>{1};
      c.network.fir_nodusformer.lowrank_rank = 8;
      c.network.fir_nodusformer.ee_cutoff = 4.0;
      c.network.fir_nodusformer.en_cutoff = 5.0;
      c.pretrain.method = "none";
      c.mcmc.kernel = "unr_ghmc";
      c.mcmc.steps = 3;
      c.mcmc.burn_in = 0;
      c.optim.optimizer = "ekspring";
      c.optim.iterations = 6;
      c.optim.ema_decay = 0.9;
      c.optim.reset_if_nan = true;
      c.optim.lr = {0.02, 1.0, 1000.0};
      c.optim.ekspring.subsample_size = 32;
      c.optim.ekspring.use_ekfac = true;
      c.optim.ekspring.ekfac_mode = opt::EkfacMode::TraceMatched;
      c.optim.ekspring.use_pi_damping = true;
      c.optim.ekspring.use_oos_trust_region = true;
      c.optim.ekspring.use_geodesic = true;
      c.optim.ekspring.geodesic_warmup_steps = 1;
      c.optim.ekspring.eig_update_every = 3;
      c.sync_subconfigs();

      cuda::CudaTrainerRunner tr(c, make_gpu_opts(prec, 201 + variant));
      const auto hist = tr.run(6);
      CHECK(hist.size() == 6 && hist.back().finite,
            "FiR-NodusFormer EK-SPRING v2 variant=%d [%s] non-finite",
            variant, cuda::cuda_precision_name(prec));
      const auto& ema = tr.ema_params();
      CHECK(ema.size() == tr.num_params(), "FiR GPU EMA param size mismatch");
      bool ema_fin = true;
      for (double v : ema) {
        if (!std::isfinite(v)) {
          ema_fin = false;
          break;
        }
      }
      CHECK(ema_fin, "FiR GPU EMA params contain non-finite entries");
      std::printf("  Be FiR-NodusFormer EK-SPRING v2 (%s) [%s]: E=%.5f Ha, pmove=%.3f, ema=%zu\n",
                  (variant == 0) ? "r<B split-VJP" : "r==B single-pass",
                  cuda::cuda_precision_name(prec), hist.back().energy, hist.back().pmove,
                  ema.size());
    }
  }

  // Verify rollback_to_good_snapshot protects GPU EMA and recovers UNR-GHMC after NaN injection
  {
    opt::FermiNetConfig c = opt::presets::make_atom("Be");
    opt::presets::apply_nodusformer_preset(c);
    c.batch_size = 32;
    c.network.determinants = 4;
    c.network.nodusformer.num_layers = 2;
    c.network.nodusformer.embed_dim = 64;
    c.network.nodusformer.num_heads = 2;
    c.network.nodusformer.heads_dim = 16;
    c.network.nodusformer.qk_dim = 8;
    c.network.nodusformer.mlp_hidden_dims = {64};
    c.network.nodusformer.dense_steps = {1};
    c.network.nodusformer.lowrank_rank = 4;
    c.pretrain.method = "none";
    c.mcmc.kernel = "unr_ghmc";
    c.mcmc.steps = 3;
    c.mcmc.burn_in = 0;
    c.optim.optimizer = "ekspring";
    c.optim.iterations = 4;
    c.optim.ema_decay = 0.9;
    c.optim.reset_if_nan = true;
    c.optim.ekspring.subsample_size = 16;
    c.sync_subconfigs();

    cuda::GpuTrainer<double> tr(c, make_gpu_opts(cuda::CudaPrecision::kFp64, 303));
    tr.initialize();
    for (int i = 0; i < 3; ++i) {
      const auto s = tr.step();
      CHECK(s.finite, "pre-NaN step %d not finite", i);
    }
    const auto ema_good = tr.ema_params();
    CHECK(ema_good.size() == tr.num_params(), "pre-NaN EMA missing");

    // Inject NaN into walkers to force energy_bad -> rollback_to_good_snapshot
    std::vector<double> bad_R(c.batch_size * tr.system().coord_dim(),
                              std::numeric_limits<double>::quiet_NaN());
    tr.upload_walkers(bad_R.data(), bad_R.size());
    const auto s_rb = tr.step();
    CHECK(!s_rb.finite, "NaN-injected rollback step must report finite=false");
    const auto s_rec = tr.step();
    CHECK(s_rec.finite, "post-rollback UNR-GHMC recovery step must be finite (E=%.5f)",
          s_rec.energy);
    const auto ema_after = tr.ema_params();
    bool ema_after_fin = (ema_after.size() == tr.num_params());
    for (double v : ema_after) {
      if (!std::isfinite(v)) {
        ema_after_fin = false;
        break;
      }
    }
    CHECK(ema_after_fin, "GPU EMA must remain finite after NaN rollback and recovery");
    std::printf("  Rollback EMA + GHMC recovery [fp64]: rb_finite=%d, rec_finite=%d, E=%.5f Ha\n",
                static_cast<int>(s_rb.finite), static_cast<int>(s_rec.finite), s_rec.energy);
  }
}

void test_multiref_benchmark_restore() {
  auto cfg = make_test_cfg("ch4", 16, "adam_ekspring");
  opt::presets::apply_nodusformer_preset(cfg);
  cfg.network.determinants = 4;
  auto& n = cfg.network.nodusformer;
  n.num_layers = 3;
  n.embed_dim = 32;
  n.num_heads = 2;
  n.heads_dim = 16;
  n.mlp_hidden_dims = {32};
  n.lowrank_rank = 4;
  n.attn_mode = "hybrid";
  n.use_attn_out_proj = n.use_det_weights = true;
  n.envelope_sigma_min = 0.05;
  cfg.mcmc.kernel = "single_electron";
  cfg.mcmc.steps = cfg.mcmc.mtm_trials = 1;
  cfg.mcmc.burn_in = 0;
  cfg.optim.ekspring.subsample_size = cfg.batch_size;
  cfg.sync_subconfigs();
  const auto opts = make_gpu_opts(cuda::CudaPrecision::kFp64, 91);
  cuda::CudaTrainerRunner control(cfg, opts), measured(cfg, opts);
  control.initialize();
  measured.initialize();
  setenv("FERMINET_SE_FULL_FORWARD", "1", 1);
  const auto first = control.step();
  setenv("FERMINET_SE_FULL_FORWARD", "0", 1);
  CHECK(first.finite && measured.step().finite, "first progressive update");
  measured.benchmark(1);
  CHECK(control.current_step() == measured.current_step(), "benchmark advanced step");
  const auto b = measured.step();
  setenv("FERMINET_SE_FULL_FORWARD", "1", 1);
  const auto a = control.step();
  unsetenv("FERMINET_SE_FULL_FORWARD");
  const auto x = control.download_walkers(), y = measured.download_walkers();
  CHECK(a.finite && b.finite && a.pmove > 0.0 && a.pmove < 1.0 && a.pmove == b.pmove,
        "unexpected accepted/rejected transitions: %.6f/%.6f", a.pmove, b.pmove);
  CHECK(std::equal(x.data(), x.data() + x.size(), y.data()), "benchmark changed walkers");
  const auto p = control.download_params(), q = measured.download_params();
  double err = 0;
  for (std::size_t i = 0; i < p.size(); ++i) err = std::max(err, std::abs(p[i] - q[i]));
  CHECK(err < 1e-9, "benchmark changed progressive update: %.3e", err);
  std::printf("[multiref restore] pmove=%.6f max_param_error=%.3e\n", a.pmove, err);
}

void test_gpu_trainer_res_geodesic_oos_guard_without_oos_tr() {
  // Regression for Finding #1: GpuTrainer must allocate & sample disjoint OOS walkers (r_oos > 0)
  // whenever `geodesic_oos_guard=true` even when `use_oos_trust_region=false` (otherwise r_oos==0
  // silently falls back to an in-sample guard identical to `geodesic_oos_guard=false`).
  auto make_cfg = [](bool oos_guard) {
    auto cfg = make_test_cfg("he", 32, "res");
    opt::presets::apply_nodusformer_preset(cfg);
    cfg.network.determinants = 4;
    cfg.network.nodusformer.num_layers = 2;
    cfg.network.nodusformer.embed_dim = 32;
    cfg.network.nodusformer.num_heads = 2;
    cfg.network.nodusformer.heads_dim = 16;
    cfg.network.nodusformer.mlp_hidden_dims = {32};
    cfg.network.nodusformer.lowrank_rank = 4;
    cfg.mcmc.burn_in = 5;
    cfg.mcmc.steps = 2;
    cfg.optim.res.subsample_size = 8;
    cfg.optim.res.ring_slots = 1;
    cfg.optim.res.rnc_order = 2;
    cfg.optim.res.ck_ekfac = true;
    cfg.optim.res.use_oos_trust_region = false;
    cfg.optim.res.oos_subsample_size = 8;
    cfg.optim.res.geodesic_oos_guard = oos_guard;
    cfg.optim.res.geodesic_self_curvature = true;
    cfg.optim.res.geodesic_compare_tangent = true;
    cfg.optim.res.geodesic_warmup_steps = 0;
    cfg.optim.res.adaptive_fs_tr = true;
    cfg.optim.lr.rate = 0.05;
    cfg.sync_subconfigs();
    return cfg;
  };

  const auto opts = make_gpu_opts(cuda::CudaPrecision::kFp64, 31415);
  cuda::GpuTrainer<double> tr_insample(make_cfg(false), opts);
  cuda::GpuTrainer<double> tr_oosguard(make_cfg(true), opts);
  tr_insample.initialize();
  tr_oosguard.initialize();
  tr_insample.burn_in(5);
  tr_oosguard.burn_in(5);

  const auto h_in = tr_insample.run(4);
  const auto h_oos = tr_oosguard.run(4);
  CHECK(h_in.size() == 4 && h_oos.size() == 4, "Expected 4 steps in both runs");
  bool all_fin = true;
  double max_guard_diff = 0.0;
  for (std::size_t i = 0; i < 4; ++i) {
    if (!h_in[i].finite || !h_oos[i].finite || !std::isfinite(h_in[i].energy) ||
        !std::isfinite(h_oos[i].energy)) {
      all_fin = false;
    }
    max_guard_diff = std::max(max_guard_diff,
                              std::abs(h_in[i].opt.rnc.ess - h_oos[i].opt.rnc.ess) +
                                  std::abs(h_in[i].opt.rnc.defect - h_oos[i].opt.rnc.defect));
  }
  CHECK(all_fin, "GpuTrainer RES with use_oos_trust_region=false, geodesic_oos_guard=true must be finite");
  CHECK(max_guard_diff > 1.0e-9,
        "geodesic_oos_guard=true with use_oos_trust_region=false must evaluate disjoint OOS guard (diff=%.3e)",
        max_guard_diff);
  std::printf("[RES geodesic_oos_guard w/o OOS-TR] E_in=%.5f E_oos=%.5f guard_diff=%.3e OK\n",
              h_in.back().energy, h_oos.back().energy, max_guard_diff);
}

void test_gpu_smc_sampler_and_trainer_e2e() {
  std::printf("\n=== 12. P0.6c GPU SMC Sampler Resampling & GpuTrainer E2E Validation ===\n");

  // 1. Fail-fast checks on incompatible GpuTrainer combinations with smc.enabled = true:
  {
    auto c_leg = make_test_cfg("he", 32, "adam");
    c_leg.mcmc.kernel = "legacy";
    c_leg.smc.enabled = true;
    cuda::GpuTrainer<double> tr_leg(c_leg, make_gpu_opts(cuda::CudaPrecision::kFp64, 11));
    bool threw_leg = false;
    try {
      tr_leg.initialize();
    } catch (const std::invalid_argument&) {
      threw_leg = true;
    }
    CHECK(threw_leg, "GpuTrainer::initialize rejects smc.enabled with mcmc.kernel=legacy");

    auto c_pt = make_test_cfg("he", 32, "adam");
    c_pt.smc.enabled = true;
    c_pt.optim.round2.pt_rungs = 2;
    c_pt.optim.round2.pt_anneal_frac = 0.5;
    c_pt.sync_subconfigs();
    cuda::GpuTrainer<double> tr_pt(c_pt, make_gpu_opts(cuda::CudaPrecision::kFp64, 12));
    bool threw_pt = false;
    try {
      tr_pt.initialize();
    } catch (const std::invalid_argument&) {
      threw_pt = true;
    }
    CHECK(threw_pt, "GpuTrainer::initialize rejects smc.enabled with pt_rungs >= 2");

    auto c_sp = make_test_cfg("he", 32, "adam");
    c_sp.system.relativistic.hamiltonian = "zora_so";
    c_sp.system.relativistic.spin_orbit = true;
    c_sp.smc.enabled = true;
    c_sp.sync_subconfigs();
    cuda::GpuTrainer<double> tr_sp(c_sp, make_gpu_opts(cuda::CudaPrecision::kFp64, 13));
    bool threw_sp = false;
    try {
      tr_sp.initialize();
    } catch (const std::invalid_argument&) {
      threw_sp = true;
    }
    CHECK(threw_sp, "GpuTrainer::initialize rejects smc.enabled with spinor wavefunction");
  }

  // 2. Direct GpuSampler<double> SMC resampling verification (low ESS triggers systematic resampling):
  {
    cuda::CudaContext ctx(0, 32ULL << 20);
    SystemSpec sys;
    sys.ndim = 3;
    sys.nspins = {1, 0};
    sys.atoms = {Atom{"H", 1, {0.0, 0.0, 0.0}}};

    cuda::GpuSamplerOptions sopts;
    sopts.sampler.kernel = vmc::SamplerKernel::kRwmh;
    sopts.sampler.steps = 0;  // isolate pure SMC weight + resampling step on step 1
    sopts.sampler.smc_enabled = true;
    sopts.sampler.smc_ess_threshold = 0.5;
    sopts.sampler.smc_adaptive_steps = false;
    sopts.sampler.smc_log_weight_clip = 10.0;

    constexpr std::size_t B = 64;
    cuda::GpuSampler<double> sampler(sys, sopts);
    cuda::GpuSamplerState<double> state;
    state.init(B, 3, 0.25, 0.0, 0.5);

    std::vector<double> h_R(B * 3);
    for (std::size_t w = 0; w < B; ++w) {
      h_R[w * 3 + 0] = -1.5 + 3.0 * static_cast<double>(w) / static_cast<double>(B - 1);
      h_R[w * 3 + 1] = 0.1 * static_cast<double>(w % 5);
      h_R[w * 3 + 2] = 0.0;
    }
    cuda::DeviceBuffer<double> d_R(B * 3);
    d_R.upload(h_R.data(), B * 3, ctx.stream());

    double alpha_scale = 0.5;  // log_psi(R) = -alpha_scale * ||R||^2
    cuda::GpuLogPsiBatchFn<double> lp_fn =
        [&alpha_scale](cuda::CudaContext& c, std::size_t nw, const double* d_pos, double* d_s,
                       double* d_la) {
          std::vector<double> pos(nw * 3);
          FERMINET_CUDA_CHECK(cudaMemcpyAsync(pos.data(), d_pos, nw * 3 * sizeof(double),
                                              cudaMemcpyDeviceToHost, c.stream()));
          c.synchronize();
          std::vector<double> signs(nw, 1.0), logs(nw, 0.0);
          for (std::size_t i = 0; i < nw; ++i) {
            const double r2 = pos[3 * i] * pos[3 * i] + pos[3 * i + 1] * pos[3 * i + 1] +
                              pos[3 * i + 2] * pos[3 * i + 2];
            logs[i] = -alpha_scale * r2;
          }
          FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_s, signs.data(), nw * sizeof(double),
                                              cudaMemcpyHostToDevice, c.stream()));
          FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_la, logs.data(), nw * sizeof(double),
                                              cudaMemcpyHostToDevice, c.stream()));
          c.synchronize();
        };

    const auto d0 = sampler.step(ctx, B, d_R.data(), state, lp_fn, {}, 42ULL, 0ULL, false, false);
    CHECK(state.has_prev_log_psi && std::abs(d0.ess_ratio - 1.0) < 1e-12,
          "SMC step 0 initializes has_prev_log_psi with ess_ratio=1.0 (got %.4f)", d0.ess_ratio);

    // Large wavefunction shift forces low ESS (< 0.5) and systematic resampling:
    // Parameters changed (`alpha_scale = 5.0`), so do not reuse cached `log|psi|` from step 0.
    alpha_scale = 5.0;
    const auto d1 = sampler.step(ctx, B, d_R.data(), state, lp_fn, {}, 42ULL, 1ULL, false, false);
    CHECK(d1.ess_ratio < 0.5, "Large log_psi change drops SMC ESS below 0.5 (got %.4f)", d1.ess_ratio);
    CHECK(d1.smc_resampled > 0.5, "Low ESS triggers systematic SMC resampling on GPU");

    std::vector<double> h_R_after(B * 3);
    d_R.download(h_R_after.data(), B * 3, ctx.stream());
    ctx.synchronize();
    bool all_fin = true;
    for (double v : h_R_after) all_fin = all_fin && std::isfinite(v);
    CHECK(all_fin, "Resampled GPU SMC walkers remain finite");
  }

  // 3. End-to-end GpuTrainer<double> SMC run + train_stats.csv schema verification:
  {
    const auto tmp_dir =
        std::filesystem::temp_directory_path() / "ferminet_test_gpu_smc_e2e";
    std::error_code ec;
    std::filesystem::remove_all(tmp_dir, ec);

    auto cfg = make_test_cfg("he", 128, "spring");
    cfg.optim.lr = {0.03, 1.0, 100.0};
    cfg.optim.spring.damping.damping = 1e-3;
    cfg.optim.spring.norm_constraint = 0.02;
    cfg.smc.enabled = true;
    cfg.smc.ess_threshold = 0.5;
    cfg.smc.adaptive_steps = true;
    cfg.smc.min_steps = 2;
    cfg.smc.max_steps = 6;
    cfg.smc.log_weight_clip = 2.0;
    cfg.log.save_path = tmp_dir.string();
    cfg.log.stats_frequency = 1;
    cfg.sync_subconfigs();
    cfg.optim.spring.lr = cfg.optim.lr;

    auto opts = make_gpu_opts(cuda::CudaPrecision::kFp64, 17);
    opts.verbose = false;
    opts.write_outputs = true;

    cuda::CudaTrainerRunner tr(cfg, opts);
    tr.burn_in(20);
    const auto hist = tr.run(10);
    CHECK(hist.size() == 10, "GpuTrainer SMC completed 10 steps");
    bool all_fin = true;
    for (const auto& s : hist) all_fin = all_fin && s.finite && std::isfinite(s.energy);
    CHECK(all_fin, "All 10 GpuTrainer SMC steps are finite (final E=%.5f)", hist.back().energy);

    std::ifstream ifs(tmp_dir / "train_stats.csv");
    std::string hdr;
    std::getline(ifs, hdr);
    CHECK(hdr.find("smc_ess") != std::string::npos,
          "train_stats.csv header includes smc_ess when smc.enabled=true (hdr=%s)", hdr.c_str());
    std::filesystem::remove_all(tmp_dir, ec);
  }
}

}  // namespace

int main(int argc, char** argv) {
  try {
    if (cuda::device_count() <= 0) {
      std::puts("SKIP: no CUDA GPU");
      return 0;
    }

    test_multiref_benchmark_restore();
    if (argc == 2 && std::string(argv[1]) == "--multiref-only") return g_fail ? 1 : 0;
    test_he_spring_fp32_and_fp64();
    test_li_hf_pretrain_and_spring();
    test_be_kfac();
    test_carbon_ccecp_gpu();
    test_checkpoint_interchangeability();
    test_ch4_and_c2h4_b4096_fp32();
    test_he_ekspring_kspring_and_ghmc();
    test_nodusformer_gpu_kfac_and_spring();
    test_nodusformer_ekspring_semh_and_ema();
    test_fir_nodusformer_ekspring_and_rollback_ema();
    test_gpu_trainer_res_geodesic_oos_guard_without_oos_tr();
    test_gpu_smc_sampler_and_trainer_e2e();

    if (g_fail == 0) {
      std::printf("\n[PASS] All test_cuda_train_e2e suites passed (0 failures)!\n");
      return 0;
    } else {
      std::fprintf(stderr, "\n[FAIL] %d checks failed in test_cuda_train_e2e!\n", g_fail);
      return 1;
    }
  } catch (const std::exception& e) {
    std::fprintf(stderr, "Unhandled exception in test_cuda_train_e2e: %s\n", e.what());
    return 1;
  }
}
