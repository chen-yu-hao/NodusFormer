// Comprehensive GPU C++/CUDA Excited-State VMC Verification (`include/ferminet/cuda/excited.hpp`):
//   1. `GpuRefWavefunction<T>` (FP64 & FP32) vs CPU `BasisAnchorWavefunction` (`s, p, d` GTO + multi-det CI)
//   2. 2-Stage GPU Pretraining (`pretrain_orbitals_from_ref_cuda` + `pretrain_to_reference_wf_cuda` + Jastrow clamp)
//   3. `GpuBasisAnchoredEvaluator` (`+220` log-shift invariance, CPU vs GPU loss & custom-JVP gradient parity, `<S^2>`)
//   4. `GpuSymmetryProjectedWavefunction` vs CPU `SymmetryProjectedWavefunction` (primal, Forward-Laplacian Jet, VJP)
//   5. `GpuMaxMinEvaluator` vs CPU `MaxMinLossEvaluator` + `MaxMinAnchorOptimizer` on `St(P, k)`
//   6. Multi-State GPU `NES-VMC` (`GpuTotalAnsatzWavefunction` + `eval_multistate_local_energy_cuda`) & `GpuEnergyOverlapEvaluator`
//   7. End-to-End `CudaTrainerRunner` He `1s2p ^1P` excited-state VMC + Stage-3 `fp32 -> fp64` Guiding/Rydberg/`<S^2>` diagnostics
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <random>
#include <vector>

#include "ferminet/core/linalg.hpp"
#include "ferminet/cuda/excited.hpp"
#include "ferminet/cuda/trainer.hpp"
#include "ferminet/ham/hf.hpp"
#include "ferminet/ham/observables.hpp"
#include "ferminet/net/ferminet.hpp"
#include "ferminet/net/nodusformer.hpp"
#include "ferminet/net/psiformer.hpp"
#include "ferminet/net/symmetry.hpp"
#include "ferminet/train/trainer.hpp"
#include "ferminet/vmc/anchors.hpp"

using namespace ferminet;

namespace {

int g_fail = 0;

#define CHECK(cond, ...)                                                           \
  do {                                                                             \
    if (!(cond)) {                                                                 \
      std::fprintf(stderr, "  [FAIL] %s:%d: %s | ", __FILE__, __LINE__, #cond);    \
      std::fprintf(stderr, __VA_ARGS__);                                           \
      std::fprintf(stderr, "\n");                                                  \
      ++g_fail;                                                                    \
    }                                                                              \
  } while (0)

SystemSpec make_he_singlet() {
  SystemSpec sys;
  sys.atoms = {Atom("He", 2, {0.0, 0.0, 0.0}, 2.0)};
  sys.nspins = {1, 1};
  sys.ndim = 3;
  return sys;
}

/// Build analytic He ground (`1s^2 ^1S`) and open-shell singlet excited (`1s 2p_z ^1P`) GTO reference WFs:
///   AO 0: tight `1s` (`zeta = 2.0`, `alpha ~ 2.0`),
///   AO 1: diffuse `1s'` (`alpha = 0.25`),
///   AO 2..4: diffuse Rydberg `2p` (`p_x, p_y, p_z`, `alpha = 0.125`, `AO 4 = p_z` in PySCF spherical `[+1,-1,0]`),
///   AO 5..9: polarization `3d` (`alpha = 0.30`).
std::pair<std::shared_ptr<vmc::BasisAnchorWavefunction>,
          std::shared_ptr<vmc::BasisAnchorWavefunction>>
make_he_ground_and_1p_refs(const SystemSpec& sys) {
  std::vector<vmc::BasisShellSpec> shells = {
      vmc::BasisShellSpec::single_primitive(0, 0, 1.80),
      vmc::BasisShellSpec::single_primitive(0, 0, 0.28),
      vmc::BasisShellSpec::single_primitive(0, 1, 0.125),
      vmc::BasisShellSpec::single_primitive(0, 2, 0.35),
  };
  const vmc::AOBasisParams ao = vmc::build_ao_params(sys, shells, /*is_cart=*/false);
  // Identity MO matrix (`nao == 10`: 0=1s, 1=2s, 2=px, 3=py, 4=pz, 5..9=d)
  core::Tensor<double> mo({ao.nao, ao.nao}, true);
  for (std::size_t i = 0; i < ao.nao; ++i) mo(i, i) = 1.0;
  // Mix slight `d_z^2` polarization into orbital 4 (`2p_z`) so `l = 2` spherical harmonics are exercised too:
  mo(7, 4) = 0.05;

  // Ground `1s^2` + correlation `2s^2` (2-det singlet)
  const auto det_gs = vmc::canonicalize_determinants(
      {0.98, -0.15}, {{0}, {1}}, {{0}, {1}}, 1, 1);
  auto ref_gs = std::make_shared<vmc::BasisAnchorWavefunction>(
      sys, vmc::build_ref_params(ao, mo.matrix_view(), mo.matrix_view(), det_gs));

  // Open-shell singlet `1s 2p_z ^1P`: `(|1s alpha, 2p_z beta> + |2p_z alpha, 1s beta>) / sqrt(2)`
  const auto det_1p = vmc::canonicalize_determinants(
      {1.0 / std::sqrt(2.0), 1.0 / std::sqrt(2.0)}, {{0}, {4}}, {{4}, {0}}, 1, 1);
  auto ref_1p = std::make_shared<vmc::BasisAnchorWavefunction>(
      sys, vmc::build_ref_params(ao, mo.matrix_view(), mo.matrix_view(), det_1p));

  return {ref_gs, ref_1p};
}

// -----------------------------------------------------------------------------
// 1. `GpuRefWavefunction<double/float>` vs CPU `BasisAnchorWavefunction`
// -----------------------------------------------------------------------------
void test_gpu_ref_wavefunction_and_cache(cuda::CudaContext& ctx) {
  std::printf("\n=== 1. GpuRefWavefunction<FP64/FP32> vs CPU BasisAnchorWavefunction ===\n");
  const SystemSpec sys = make_he_singlet();
  auto [ref_gs, ref_1p] = make_he_ground_and_1p_refs(sys);

  constexpr std::size_t B = 64;
  const std::size_t D = sys.coord_dim();
  core::Tensor<double> walkers({B, D}, false);
  core::PCG64 rng(101ULL, 202ULL);
  rng.fill_normal(walkers.data(), walkers.size(), 0.0, 1.1);

  std::vector<double> cpu_s(B), cpu_la(B);
  core::Arena arena(1 << 20);
  for (std::size_t b = 0; b < B; ++b) {
    core::ArenaScope sc(arena);
    const PsiVal pv = ref_1p->eval_log_psi(core::ConstMatrixView(walkers.data() + b * D, 2, 3), arena);
    cpu_s[b] = pv.sign_or_phase;
    cpu_la[b] = pv.log_abs;
  }

  // FP64 check (< 1e-12)
  {
    cuda::GpuRefWavefunction<double> gref64(sys, ref_1p->ref_params());
    cuda::DeviceBuffer<double> d_R(B * D), d_s(B), d_la(B), d_ta(B), d_tb(B);
    d_R.upload(walkers.data(), B * D, ctx.stream());
    gref64.eval_log_psi_batch(ctx, B, d_R.data(), d_s.data(), d_la.data());
    gref64.eval_dominant_det_orbitals_batch(ctx, B, d_R.data(), d_ta.data(), d_tb.data());

    std::vector<double> gs(B), gla(B), gta(B), gtb(B);
    d_s.download(gs.data(), B, ctx.stream());
    d_la.download(gla.data(), B, ctx.stream());
    d_ta.download(gta.data(), B, ctx.stream());
    d_tb.download(gtb.data(), B, ctx.stream());
    ctx.synchronize();

    double max_la_err = 0.0;
    int sign_mismatches = 0;
    for (std::size_t b = 0; b < B; ++b) {
      if (gs[b] != cpu_s[b]) ++sign_mismatches;
      max_la_err = std::max(max_la_err, std::abs(gla[b] - cpu_la[b]));
      CHECK(std::isfinite(gta[b]) && std::isfinite(gtb[b]), "dominant det orbital finite");
    }
    std::printf("  FP64 max |ln|Phi|_gpu - ln|Phi|_cpu| = %.3e (sign mismatches = %d)\n",
                max_la_err, sign_mismatches);
    CHECK(sign_mismatches == 0 && max_la_err < 1.0e-12,
          "GpuRefWavefunction<double> mismatch: err=%.3e, signs=%d", max_la_err, sign_mismatches);
  }

  // FP32 check (< 1e-5) + GPU harmonic-scale anchor cache sampling
  {
    cuda::GpuRefWavefunction<float> gref32(sys, ref_1p->ref_params());
    std::vector<float> wf32(B * D);
    for (std::size_t i = 0; i < B * D; ++i) wf32[i] = static_cast<float>(walkers.data()[i]);
    cuda::DeviceBuffer<float> d_R(B * D), d_s(B), d_la(B);
    d_R.upload(wf32.data(), B * D, ctx.stream());
    gref32.eval_log_psi_batch(ctx, B, d_R.data(), d_s.data(), d_la.data());

    std::vector<float> gs(B), gla(B);
    d_s.download(gs.data(), B, ctx.stream());
    d_la.download(gla.data(), B, ctx.stream());
    ctx.synchronize();

    double max_la_err = 0.0;
    for (std::size_t b = 0; b < B; ++b) {
      max_la_err = std::max(max_la_err, std::abs(static_cast<double>(gla[b]) - cpu_la[b]));
    }
    CHECK(max_la_err < 1.0e-5, "GpuRefWavefunction<float> err=%.3e", max_la_err);

    const auto gcache = cuda::sample_gpu_anchor_cache<float>(
        ctx, sys, gref32.make_log_psi_fn(), 256, 777ULL, 64, 100, 4, 0.4, true, "test_cache");
    std::printf("  GPU AnchorCache n=%zu, acceptance_rate=%.3f\n", gcache.n_cache, gcache.acceptance_rate);
    CHECK(gcache.n_cache == 256 && gcache.acceptance_rate > 0.15 && gcache.acceptance_rate < 0.90,
          "GPU anchor cache acceptance rate out of range: %.3f", gcache.acceptance_rate);
  }
}

// -----------------------------------------------------------------------------
// 2. Stage-1 Two-Stage GPU Pretraining & Jastrow Positivity Clamp
// -----------------------------------------------------------------------------
void test_gpu_two_stage_pretraining(cuda::CudaContext& ctx) {
  std::printf("\n=== 2. Stage-1 Two-Stage GPU Pretraining & Jastrow Clamp ===\n");
  const SystemSpec sys = make_he_singlet();
  auto [ref_gs, ref_1p] = make_he_ground_and_1p_refs(sys);
  cuda::GpuRefWavefunction<float> gref(sys, ref_1p->ref_params());

  net::PsiformerConfig pcfg;
  pcfg.determinants = 4;
  pcfg.num_layers = 2;
  pcfg.num_heads = 2;
  pcfg.heads_dim = 16;
  pcfg.mlp_hidden_dims = {32};
  pcfg.jastrow = net::JastrowKind::kSimpleEE;
  cuda::GpuPsiformer<float> gpsi(ctx, sys, pcfg, 42ULL);

  // Force Jastrow alpha negative and verify `clamp_jastrow_params_cuda` clamps to >= 1e-2
  std::vector<double> th(gpsi.num_params());
  gpsi.download_params(ctx, th.data());
  std::size_t jas_off = 0;
  bool found_jas = false;
  for (const auto& blk : gpsi.param_blocks()) {
    if (blk.name.find("jastrow") != std::string::npos && blk.size > 0) {
      jas_off = blk.offset;
      th[jas_off] = -0.5;
      found_jas = true;
    }
  }
  CHECK(found_jas, "Psiformer SimpleEE jastrow block present");
  gpsi.upload_params(ctx, th.data());
  cuda::clamp_jastrow_params_cuda<float>(ctx, gpsi, 1.0e-2);
  gpsi.download_params(ctx, th.data());
  CHECK(th[jas_off] >= 0.999e-2, "Jastrow alpha clamped >= 1e-2 (got %.4e)", th[jas_off]);

  const auto cache = cuda::sample_gpu_anchor_cache<float>(
      ctx, sys, gref.make_log_psi_fn(), 256, 303ULL, 64, 100, 4, 0.4, true);
  const double mse = cuda::pretrain_orbitals_from_ref_cuda<float>(
      ctx, gpsi, gref, cache, 304ULL, 60, 128, 2.0e-3, 10.0);
  const double fid = cuda::pretrain_to_reference_wf_cuda<float>(
      ctx, gpsi, cache, 305ULL, 200, 128, 2.0e-3, 10.0);
  std::printf("  Stage-1a MSE = %.4e | Stage-1b Cauchy-Schwarz fidelity = %.5f\n", mse, fid);
  CHECK(std::isfinite(mse) && std::isfinite(fid) && fid > 0.85,
        "Two-stage GPU pretraining fidelity too low: %.5f", fid);

  // Verify exact `z == 0.0` tie branch (`z <= 0.0`) in `pretrain_ref_wf_pass3_kernel`
  {
    const std::size_t D = sys.coord_dim();
    cuda::GpuAnchorCache<float> tie_cache;
    tie_cache.n_cache = 2;
    tie_cache.coord_dim = D;
    tie_cache.d_positions.resize(2 * D);
    tie_cache.d_signs.resize(2);
    tie_cache.d_log_abs_phi.resize(2);
    FERMINET_CUDA_CHECK(cudaMemcpyAsync(tie_cache.d_positions.data(), cache.d_positions.data(),
                                        2 * D * sizeof(float), cudaMemcpyDeviceToDevice,
                                        ctx.stream()));
    cuda::DeviceBuffer<float> d_s_tmp(2), d_la_tmp(2);
    gpsi.eval_log_psi_batch(ctx, 2, tie_cache.d_positions.data(), d_s_tmp.data(), d_la_tmp.data());
    std::vector<float> h_s_tmp(2), h_la_tmp(2);
    d_s_tmp.download(h_s_tmp.data(), 2, ctx.stream());
    d_la_tmp.download(h_la_tmp.data(), 2, ctx.stream());
    ctx.synchronize();
    h_la_tmp[1] += 2.0f;  // walker 0 has max diff (`z == 0.0`), walker 1 has `z == -2.0`
    tie_cache.d_signs.upload(h_s_tmp.data(), 2, ctx.stream());
    tie_cache.d_log_abs_phi.upload(h_la_tmp.data(), 2, ctx.stream());
    ctx.synchronize();
    const double tie_fid = cuda::pretrain_to_reference_wf_cuda<float>(
        ctx, gpsi, tie_cache, 405ULL, 10, 2, 2.0e-3, 10.0);
    std::printf("  Stage-1b z==0.0 tie check fidelity = %.5f\n", tie_fid);
    CHECK(std::isfinite(tie_fid) && tie_fid > 0.65,
          "Stage-1b exact z==0.0 tie fidelity failed to improve: %.5f", tie_fid);
  }
}

// -----------------------------------------------------------------------------
// 3. `GpuBasisAnchoredEvaluator`: CPU vs GPU Parity, `+220` Shift Invariance & `<S^2>`
// -----------------------------------------------------------------------------
void test_gpu_basis_anchored_and_symmetry_parity(cuda::CudaContext& ctx) {
  std::printf("\n=== 3. GpuBasisAnchoredEvaluator + Symmetry + <S^2> Parity ===\n");
  const SystemSpec sys = make_he_singlet();
  auto [ref_gs, ref_1p] = make_he_ground_and_1p_refs(sys);
  (void)ref_1p;

  net::PsiformerConfig pcfg;
  pcfg.determinants = 4;
  pcfg.num_layers = 2;
  pcfg.num_heads = 2;
  pcfg.heads_dim = 16;
  pcfg.mlp_hidden_dims = {32};
  pcfg.jastrow = net::JastrowKind::kSimpleEE;
  auto cpu_wf = std::make_shared<net::PsiformerWavefunction>(sys, pcfg, 99ULL);
  cuda::GpuPsiformer<double> gpu_wf(ctx, *cpu_wf);

  // Shifted wavefunction (`ln|psi| -> ln|psi| + 220`)
  net::PsiformerConfig pcfg_sh = pcfg;
  pcfg_sh.state_scale = {220.0};
  net::PsiformerWavefunction cpu_wf_sh(sys, pcfg_sh, 99ULL);
  std::vector<double> th(cpu_wf->num_params());
  cpu_wf->get_params(th.data());
  cpu_wf_sh.set_params(th.data());
  cuda::GpuPsiformer<double> gpu_wf_sh(ctx, cpu_wf_sh);

  ham::LocalEnergyEvaluator cpu_ham(sys);
  cuda::GpuLocalEnergy<double> gpu_ham(cpu_ham);

  constexpr std::size_t B = 48;
  const std::size_t D = sys.coord_dim();
  const std::size_t P = cpu_wf->num_params();
  core::Tensor<double> walkers({B, D}, false);
  core::PCG64 rng(555ULL, 666ULL);
  rng.fill_normal(walkers.data(), walkers.size(), 0.0, 0.9);
  cuda::DeviceBuffer<double> d_R(B * D);
  d_R.upload(walkers.data(), B * D, ctx.stream());

  // Build identical offline cache (`m = 64` so `anchor_batch_size = 64` uses full cache deterministically)
  const vmc::AnchorCache host_cache = vmc::sample_anchor_cache(
      sys, ref_gs->ref_params(), 64, 888ULL, "mcmc", 32, 80, 4, 0.4);
  auto gref_gs = std::make_shared<cuda::GpuRefWavefunction<double>>(sys, ref_gs->ref_params());
  auto gpu_cache = cuda::GpuAnchorCache<double>::from_host(ctx, host_cache);

  vmc::PointGroupSymmetryConfig symm;
  symm.origin = {0.0, 0.0, 0.0};
  symm.omega_symm = 3.0;
  symm.omega_symm_var = 2.0;
  symm.equalize_residuals = true;
  symm.ops = {
      vmc::PointGroupOpSpec::mirror(2, -1.0, "sigma_xy"),
      vmc::PointGroupOpSpec::inversion(-1.0, "inversion"),
  };

  // CPU evaluator
  vmc::AnchorSpec c_anc;
  c_anc.name = "He_gs";
  c_anc.penalty_lambda = 12.0;
  c_anc.phi_wf = ref_gs.get();
  c_anc.cache = host_cache;

  vmc::BasisAnchoredLossConfig c_cfg;
  c_cfg.anchor_batch_size = 64;
  c_cfg.clip_local_energy = 5.0;
  c_cfg.clip_overlap = 5.0;
  c_cfg.symmetry_config = symm;

  auto cpu_el_fn = [&](core::ConstMatrixView R, core::PCG64& r, core::Arena& a) {
    return cpu_ham.eval_walker(*cpu_wf, R, r, a).total_re;
  };
  vmc::BasisAnchorEvaluator cpu_eval(cpu_el_fn, {c_anc}, c_cfg);
  std::vector<double> cpu_grad(P, 0.0);
  const auto cpu_aux = cpu_eval.evaluate(*cpu_wf, walkers.matrix_view(), 1234ULL, 0ULL, cpu_grad.data());

  // GPU evaluator (unshifted & +220 shifted)
  std::vector<cuda::GpuAnchorSpec<double>> g_ancs;
  g_ancs.push_back(cuda::GpuAnchorSpec<double>::from_ref_wf(ctx, gref_gs, 12.0, std::move(gpu_cache), "He_gs"));
  cuda::GpuBasisAnchoredLossConfig g_cfg;
  g_cfg.anchor_batch_size = 64;
  g_cfg.clip_local_energy = 5.0;
  g_cfg.clip_overlap = 5.0;
  g_cfg.symmetry_config = symm;
  cuda::GpuBasisAnchoredEvaluator<double> gpu_eval(std::move(g_ancs), g_cfg);

  cuda::DeviceBuffer<double> d_g0(P), d_g220(P);
  cuda::DeviceKfacStats<double> kstats(gpu_wf.param_blocks());
  const auto g_aux0 = gpu_eval.evaluate(ctx, gpu_wf, gpu_ham, B, d_R.data(), 1234ULL, 0ULL,
                                        nullptr, d_g0.data(), &kstats);
  const auto g_aux220 = gpu_eval.evaluate(ctx, gpu_wf_sh, gpu_ham, B, d_R.data(), 1234ULL, 0ULL,
                                          nullptr, d_g220.data(), nullptr);

  std::vector<double> h_g0(P), h_g220(P);
  d_g0.download(h_g0.data(), P, ctx.stream());
  d_g220.download(h_g220.data(), P, ctx.stream());
  ctx.synchronize();

  double max_grad_diff_cpu = 0.0;
  double max_grad_diff_220 = 0.0;
  for (std::size_t i = 0; i < P; ++i) {
    max_grad_diff_cpu = std::max(max_grad_diff_cpu, std::abs(h_g0[i] - cpu_grad[i]));
    max_grad_diff_220 = std::max(max_grad_diff_220, std::abs(h_g0[i] - h_g220[i]));
  }
  std::printf("  CPU vs GPU: |dE|=%.2e |dPen|=%.2e |dSymm|=%.2e max|dGrad|=%.2e | +220 shift max|dGrad|=%.2e\n",
              std::abs(g_aux0.energy - cpu_aux.energy),
              std::abs(g_aux0.penalty_loss - cpu_aux.penalty_loss),
              std::abs(g_aux0.symm_loss - cpu_aux.symm_loss),
              max_grad_diff_cpu, max_grad_diff_220);

  CHECK(std::abs(g_aux0.energy - cpu_aux.energy) < 1.0e-10, "CPU vs GPU energy parity");
  CHECK(std::abs(g_aux0.penalty_loss - cpu_aux.penalty_loss) < 1.0e-10, "CPU vs GPU anchor penalty parity");
  CHECK(std::abs(g_aux0.symm_loss - cpu_aux.symm_loss) < 1.0e-10, "CPU vs GPU symmetry loss parity");
  CHECK(max_grad_diff_cpu < 1.0e-9, "CPU vs GPU combined custom-JVP gradient parity (got %.3e)", max_grad_diff_cpu);
  CHECK(std::abs(g_aux0.loss - g_aux220.loss) < 1.0e-11 && max_grad_diff_220 < 1.0e-10,
        "GPU +220 log-shift invariance");

  // Also check `<S^2>` GPU batch vs CPU `ham::eval_s2_local`
  const double gpu_s2 = cuda::eval_s2_local_batch_cuda<double>(
      ctx, sys,
      [&](cuda::CudaContext& c, std::size_t bc, const double* dr, double* ds, double* dla) {
        gpu_wf.eval_log_psi_batch(c, bc, dr, ds, dla);
      },
      B, d_R.data(), nullptr, nullptr, nullptr, 0.0);
  double cpu_s2 = 0.0;
  core::Arena arena(1 << 20);
  for (std::size_t b = 0; b < B; ++b) {
    core::ArenaScope sc(arena);
    cpu_s2 += ham::eval_s2_local(*cpu_wf, core::ConstMatrixView(walkers.data() + b * D, 2, 3), arena);
  }
  cpu_s2 /= static_cast<double>(B);
  CHECK(std::abs(gpu_s2 - cpu_s2) < 1.0e-11, "GPU vs CPU <S^2> parity (%.6f vs %.6f)", gpu_s2, cpu_s2);
}

// -----------------------------------------------------------------------------
// 4. `GpuSymmetryProjectedWavefunction` vs CPU `SymmetryProjectedWavefunction`
// -----------------------------------------------------------------------------
void test_gpu_symmetry_projector(cuda::CudaContext& ctx) {
  std::printf("\n=== 4. GpuSymmetryProjectedWavefunction vs CPU SymmetryProjectedWavefunction ===\n");
  const SystemSpec sys = make_he_singlet();
  net::FermiNetConfig fcfg;
  fcfg.determinants = 4;
  fcfg.hidden_dims = {{32, 16}, {32, 16}};
  auto cpu_inner = std::make_shared<net::FermiNetWavefunction>(sys, fcfg, 77ULL);
  auto gpu_inner = std::make_shared<cuda::GpuFermiNet<double>>(ctx, *cpu_inner);

  const auto terms = net::involution_projection_terms(net::mirror_matrix(2), -1.0);  // odd under z -> -z
  net::SymmetryProjectedWavefunction cpu_proj(cpu_inner, terms);
  cuda::GpuSymmetryProjectedWavefunction<double> gpu_proj(gpu_inner, terms);

  constexpr std::size_t B = 32;
  const std::size_t D = sys.coord_dim();
  const std::size_t P = cpu_proj.num_params();
  core::Tensor<double> walkers({B, D}, false);
  core::PCG64 rng(444ULL, 333ULL);
  rng.fill_normal(walkers.data(), walkers.size(), 0.0, 0.85);

  cuda::DeviceBuffer<double> d_R(B * D), d_s(B), d_la(B), d_g(B * D), d_lap(B), d_pg(P);
  d_R.upload(walkers.data(), B * D, ctx.stream());
  gpu_proj.eval_jet_batch(ctx, B, d_R.data(), d_s.data(), d_la.data(), d_g.data(), d_lap.data());

  std::vector<double> w_unif(B, 1.0 / static_cast<double>(B));
  cuda::DeviceBuffer<double> d_w(B);
  d_w.upload(w_unif.data(), B, ctx.stream());
  gpu_proj.eval_param_grad_batch(ctx, B, d_R.data(), d_w.data(), d_pg.data());

  std::vector<double> gs(B), gla(B), ggrad(B * D), glap(B), gpg(P);
  d_s.download(gs.data(), B, ctx.stream());
  d_la.download(gla.data(), B, ctx.stream());
  d_g.download(ggrad.data(), B * D, ctx.stream());
  d_lap.download(glap.data(), B, ctx.stream());
  d_pg.download(gpg.data(), P, ctx.stream());
  ctx.synchronize();

  core::Arena arena(1 << 20);
  std::vector<double> cpg_sum(P, 0.0), cpg_b(P);
  double max_la = 0.0, max_gr = 0.0, max_lp = 0.0;
  for (std::size_t b = 0; b < B; ++b) {
    core::ArenaScope sc(arena);
    double gr[6]{};
    const core::ConstMatrixView rb(walkers.data() + b * D, 2, 3);
    const auto cj = cpu_proj.eval_jet(rb, gr, nullptr, arena);
    max_la = std::max(max_la, std::abs(gla[b] - cj.psi.log_abs));
    max_lp = std::max(max_lp, std::abs(glap[b] - cj.lap_log_abs));
    for (std::size_t d = 0; d < D; ++d) max_gr = std::max(max_gr, std::abs(ggrad[b * D + d] - gr[d]));

    cpu_proj.eval_param_grad(rb, cpg_b.data(), nullptr, arena);
    for (std::size_t p = 0; p < P; ++p) cpg_sum[p] += w_unif[b] * cpg_b[p];
  }
  double max_pg = 0.0;
  for (std::size_t p = 0; p < P; ++p) max_pg = std::max(max_pg, std::abs(gpg[p] - cpg_sum[p]));
  std::printf("  SymmetryProjector max errors: log|psi|=%.2e, grad_r=%.2e, lap_r=%.2e, param_grad=%.2e\n",
              max_la, max_gr, max_lp, max_pg);
  CHECK(max_la < 1.0e-11 && max_gr < 1.0e-10 && max_lp < 5.0e-8 && max_pg < 1.0e-10,
        "GpuSymmetryProjectedWavefunction parity failed");
}

// -----------------------------------------------------------------------------
// 5. `GpuMaxMinEvaluator` vs CPU `MaxMinLossEvaluator`
// -----------------------------------------------------------------------------
void test_gpu_maxmin_evaluator(cuda::CudaContext& ctx) {
  std::printf("\n=== 5. GpuMaxMinEvaluator vs CPU MaxMinLossEvaluator ===\n");
  const SystemSpec sys = make_he_singlet();
  auto [ref_gs, ref_1p] = make_he_ground_and_1p_refs(sys);

  net::FermiNetConfig fcfg;
  fcfg.determinants = 4;
  fcfg.hidden_dims = {{32, 16}, {32, 16}};
  auto cpu_wf = std::make_shared<net::FermiNetWavefunction>(sys, fcfg, 123ULL);
  cuda::GpuFermiNet<double> gpu_wf(ctx, *cpu_wf);
  ham::LocalEnergyEvaluator cpu_ham(sys);
  cuda::GpuLocalEnergy<double> gpu_ham(cpu_ham);

  constexpr std::size_t B = 40;
  const std::size_t D = sys.coord_dim();
  const std::size_t P = cpu_wf->num_params();
  core::Tensor<double> walkers({B, D}, false);
  core::PCG64 rng(909ULL, 808ULL);
  rng.fill_normal(walkers.data(), walkers.size(), 0.0, 0.9);
  cuda::DeviceBuffer<double> d_R(B * D);
  d_R.upload(walkers.data(), B * D, ctx.stream());

  const auto c0 = vmc::sample_anchor_cache(sys, ref_gs->ref_params(), 64, 1ULL, "mcmc", 32, 60, 3, 0.4);
  const auto c1 = vmc::sample_anchor_cache(sys, ref_1p->ref_params(), 64, 2ULL, "mcmc", 32, 60, 3, 0.4);

  vmc::ReferenceSubspace sub;
  sub.names = {"r0", "r1"};
  sub.phi_wfs = {ref_gs.get(), ref_1p.get()};
  sub.caches = {c0, c1};
  sub.ref_energies = {std::nullopt, std::nullopt};
  sub.anchor_fidelity_priors = {1.0, 1.0};

  vmc::MaxMinLossConfig mcfg;
  mcfg.anchor_batch_size = 64;
  mcfg.clip_local_energy = 5.0;
  mcfg.clip_overlap = 5.0;

  vmc::MaxMinLossEvaluator cpu_mm(
      [&](core::ConstMatrixView R, core::PCG64& r, core::Arena& a) {
        return cpu_ham.eval_walker(*cpu_wf, R, r, a).total_re;
      },
      sub, {8.0}, mcfg);

  auto g0 = std::make_shared<cuda::GpuRefWavefunction<double>>(sys, ref_gs->ref_params());
  auto g1 = std::make_shared<cuda::GpuRefWavefunction<double>>(sys, ref_1p->ref_params());
  std::vector<cuda::GpuAnchorSpec<double>> grefs;
  grefs.push_back(cuda::GpuAnchorSpec<double>::from_ref_wf(
      ctx, g0, 8.0, cuda::GpuAnchorCache<double>::from_host(ctx, c0)));
  grefs.push_back(cuda::GpuAnchorSpec<double>::from_ref_wf(
      ctx, g1, 8.0, cuda::GpuAnchorCache<double>::from_host(ctx, c1)));
  cuda::GpuMaxMinEvaluator<double> gpu_mm(std::move(grefs), {8.0}, mcfg);

  core::Tensor<double> U({2, 1}, false);
  U(0, 0) = 0.8;
  U(1, 0) = 0.6;

  std::vector<double> cg(P, 0.0), gg(P, 0.0);
  cuda::DeviceBuffer<double> d_gg(P);
  const auto c_aux = cpu_mm.evaluate(*cpu_wf, walkers.matrix_view(), U.matrix_view(), 55ULL, 0ULL, cg.data());
  const auto g_aux = gpu_mm.evaluate(ctx, gpu_wf, gpu_ham, B, d_R.data(), U.matrix_view(), 55ULL, 0ULL,
                                     nullptr, d_gg.data());
  d_gg.download(gg.data(), P, ctx.stream());
  ctx.synchronize();

  double max_g = 0.0;
  for (std::size_t i = 0; i < P; ++i) max_g = std::max(max_g, std::abs(cg[i] - gg[i]));
  CHECK(std::abs(c_aux.loss - g_aux.loss) < 1.0e-10 && max_g < 1.0e-9,
        "GpuMaxMinEvaluator CPU vs GPU parity (dLoss=%.2e, dGrad=%.2e)",
        std::abs(c_aux.loss - g_aux.loss), max_g);
}

// -----------------------------------------------------------------------------
// 6. Multi-State GPU `NES-VMC` & `GpuEnergyOverlapEvaluator` (`states = 2`)
// -----------------------------------------------------------------------------
void test_gpu_multistate_nes_and_overlap(cuda::CudaContext& ctx) {
  std::printf("\n=== 6. Multi-State GPU NES-VMC & vmc_overlap vs CPU (states = 2) ===\n");
  const SystemSpec sys = make_he_singlet();
  net::PsiformerConfig pcfg;
  pcfg.determinants = 4;
  pcfg.states = 2;
  pcfg.num_layers = 2;
  pcfg.num_heads = 2;
  pcfg.heads_dim = 16;
  pcfg.mlp_hidden_dims = {32};
  auto cpu_base = std::make_shared<net::PsiformerWavefunction>(sys, pcfg, 321ULL);
  auto gpu_base = std::make_shared<cuda::GpuPsiformer<double>>(ctx, *cpu_base);

  net::TotalAnsatzWavefunction cpu_tot(cpu_base);
  cuda::GpuTotalAnsatzWavefunction<double> gpu_tot(gpu_base);

  ham::LocalEnergyEvaluator cpu_ham(sys);
  ham::HamiltonianOptions ss_opts;
  ss_opts.state_specific = true;
  ham::LocalEnergyEvaluator cpu_ham_ss(sys, ss_opts);
  cuda::GpuLocalEnergy<double> gpu_ham(cpu_ham);

  constexpr std::size_t B = 24;
  const std::size_t SD = 2 * sys.coord_dim();
  const std::size_t P = cpu_base->num_params();
  core::Tensor<double> walkers({B, SD}, false);
  core::PCG64 rng(717ULL, 818ULL);
  rng.fill_normal(walkers.data(), walkers.size(), 0.0, 0.9);
  cuda::DeviceBuffer<double> d_R(B * SD), d_s(B), d_la(B), d_g(B * SD), d_lap(B), d_tr(B);
  d_R.upload(walkers.data(), B * SD, ctx.stream());

  // 6a. `GpuTotalAnsatzWavefunction::eval_jet_batch` + `eval_multistate_local_energy_cuda`
  gpu_tot.eval_jet_batch(ctx, B, d_R.data(), d_s.data(), d_la.data(), d_g.data(), d_lap.data());
  const auto g_ms = cuda::eval_multistate_local_energy_cuda<double>(
      ctx, *gpu_base, gpu_ham, B, d_R.data(), 99ULL, 0ULL, d_tr.data());

  std::vector<double> gla(B), glap(B), gtr(B);
  d_la.download(gla.data(), B, ctx.stream());
  d_lap.download(glap.data(), B, ctx.stream());
  d_tr.download(gtr.data(), B, ctx.stream());
  ctx.synchronize();

  core::Arena arena(1 << 20);
  double max_la = 0.0, max_lp = 0.0, max_tr = 0.0;
  for (std::size_t b = 0; b < B; ++b) {
    core::ArenaScope sc(arena);
    double gr[12]{};
    const core::ConstMatrixView xb(walkers.data() + b * SD, 4, 3);
    const auto cj = cpu_tot.eval_jet(xb, gr, nullptr, arena);
    max_la = std::max(max_la, std::abs(gla[b] - cj.psi.log_abs));
    max_lp = std::max(max_lp, std::abs(glap[b] - cj.lap_log_abs));

    core::PCG64 r_dummy(1ULL);
    ham::MultiStateEnergyResult mres;
    cpu_ham.eval_walker_multistate(*cpu_base, xb, r_dummy, arena, mres);
    max_tr = std::max(max_tr, std::abs(gtr[b] - mres.trace_re));
  }
  std::printf("  NES-VMC max errors: log|Psi_det|=%.2e, lap=%.2e, Tr(Psi^{-1} H Psi)=%.2e\n",
              max_la, max_lp, max_tr);
  CHECK(max_la < 1.0e-10 && max_lp < 1.0e-8 && max_tr < 1.0e-9 && g_ms.state_energies.size() == 2,
        "NES-VMC multi-state parity failed");

  // 6b. `GpuEnergyOverlapEvaluator` vs CPU `EnergyOverlapLossEvaluator`
  vmc::EnergyOverlapLossConfig ov_cfg;
  ov_cfg.clip_local_energy = 5.0;
  ov_cfg.overlap_penalty = 2.5;
  vmc::EnergyOverlapLossEvaluator cpu_ov(
      [&](core::ConstMatrixView X, core::PCG64& r, core::Arena& a, double* e_out) {
        ham::MultiStateEnergyResult res;
        cpu_ham_ss.eval_walker_multistate(*cpu_base, X, r, a, res);
        std::copy(res.E_re.data(), res.E_re.data() + res.E_re.size(), e_out);
      },
      ov_cfg);
  cuda::GpuEnergyOverlapEvaluator<double> gpu_ov(ov_cfg);

  std::vector<double> cog(P, 0.0), gog(P, 0.0);
  cuda::DeviceBuffer<double> d_gog(P);
  const auto c_ov = cpu_ov.evaluate(*cpu_base, walkers.matrix_view(), 55ULL, 0ULL, cog.data());
  const auto g_ov = gpu_ov.evaluate(ctx, *gpu_base, gpu_ham, B, d_R.data(), 55ULL, 0ULL,
                                    nullptr, d_gog.data());
  d_gog.download(gog.data(), P, ctx.stream());
  ctx.synchronize();

  double max_og = 0.0;
  for (std::size_t i = 0; i < P; ++i) max_og = std::max(max_og, std::abs(cog[i] - gog[i]));
  CHECK(std::abs(c_ov.loss - g_ov.loss) < 1.0e-10 && max_og < 1.0e-9,
        "GpuEnergyOverlapEvaluator parity failed (dLoss=%.2e, dGrad=%.2e)",
        std::abs(c_ov.loss - g_ov.loss), max_og);
}

// -----------------------------------------------------------------------------
// 7. End-to-End `CudaTrainerRunner` He `1s2p ^1P` Convergence + Stage-3 FP64 Diagnostics
// -----------------------------------------------------------------------------
void test_e2e_gpu_trainer_he_excited() {
  std::printf("\n=== 7. End-to-End CudaTrainerRunner He 1s2p ^1P [fp32 -> fp64 diag] ===\n");
  opt::FermiNetConfig cfg = train::make_preset("he");
  cfg.batch_size = 1024;
  cfg.network.network_type = "ferminet";
  cfg.network.determinants = 8;
  cfg.network.ferminet.hidden_dims = {{64, 16}, {64, 16}, {64, 16}};
  cfg.network.envelope = "isotropic";
  cfg.network.jastrow = "simple_ee";
  cfg.mcmc.kernel = "rwmh";
  cfg.mcmc.steps = 10;
  cfg.mcmc.burn_in = 150;
  cfg.mcmc.move_width = 0.45;
  cfg.mcmc.scale_mode = "harmonic";

  cfg.optim.optimizer = "kfac";
  cfg.optim.lr = {0.05, 1.0, 1000.0};
  cfg.optim.kfac.damping = 1.0e-3;
  cfg.optim.kfac.norm_constraint = 1.0e-3;
  cfg.optim.clip_local_energy = 5.0;
  cfg.optim.clip_median = true;
  cfg.optim.reset_if_nan = true;

  // Enable Gaussian anchors (`1s^2 ^1S_g` + `1s2p ^3P_u`) AND odd parity (`1P_u`)!
  cfg.optim.basis_anchor.enabled = true;
  cfg.optim.basis_anchor.penalty_weights = {5.0, 3.0};
  cfg.optim.basis_anchor.anchor_batch_size = 1024;
  cfg.optim.basis_anchor.pretrain_orbital_iterations = 0;
  cfg.optim.basis_anchor.pretrain_iterations = 300;
  cfg.optim.basis_anchor.pretrain_wf_lr = 2.0e-3;
  cfg.sync_subconfigs();
  cfg.optim.kfac.lr = cfg.optim.lr;

  const SystemSpec sys = cfg.system.to_system_spec();
  // Physically realistic uncontracted 4s2p basis for He `1s^2` + `1s 2p` Rydberg states:
  //   AO 0..3: `s` primitives (38.4, 5.77, 1.24, 0.298)
  //   AO 4..6: `p` shell (`alpha = 0.18`, AO 6 = `p_z`)
  //   AO 7..9: diffuse `p` shell (`alpha = 0.045`, AO 9 = `p_z'`)
  std::vector<vmc::BasisShellSpec> he_shells = {
      vmc::BasisShellSpec::single_primitive(0, 0, 38.42),
      vmc::BasisShellSpec::single_primitive(0, 0, 5.77),
      vmc::BasisShellSpec::single_primitive(0, 0, 1.24),
      vmc::BasisShellSpec::single_primitive(0, 0, 0.298),
      vmc::BasisShellSpec::single_primitive(0, 1, 0.180),
      vmc::BasisShellSpec::single_primitive(0, 1, 0.045),
  };
  const vmc::AOBasisParams he_ao = vmc::build_ao_params(sys, he_shells, /*is_cart=*/false);
  core::Tensor<double> he_mo({he_ao.nao, 3}, true);
  // MO 0: He `1s` HF-like core orbital (`Z_eff ~ 2.0` for excited core, `~ 1.69` for GS)
  he_mo(0, 0) = 0.025;
  he_mo(1, 0) = 0.165;
  he_mo(2, 0) = 0.540;
  he_mo(3, 0) = 0.430;
  // MO 1: tighter He+ `1s` core (`Z = 2`) for `1s 2p`
  he_mo(0, 1) = 0.035;
  he_mo(1, 1) = 0.220;
  he_mo(2, 1) = 0.620;
  he_mo(3, 1) = 0.270;
  // MO 2: diffuse `2p_z` Rydberg orbital (`AO 6` and `AO 9` are `m = 0` in PySCF spherical `[+1,-1,0]`)
  he_mo(6, 2) = 0.38;
  he_mo(9, 2) = 0.75;

  const auto det_gs = vmc::canonicalize_determinants({1.0}, {{0}}, {{0}}, 1, 1);
  auto ref_gs = std::make_shared<vmc::BasisAnchorWavefunction>(
      sys, vmc::build_ref_params(he_ao, he_mo.matrix_view(), he_mo.matrix_view(), det_gs));

  // `1s 2p_z ^3P_u (M_S = 0)`: `(|1s alpha, 2p_z beta> - |2p_z alpha, 1s beta>) / sqrt(2)`
  const auto det_3p = vmc::canonicalize_determinants(
      {1.0 / std::sqrt(2.0), -1.0 / std::sqrt(2.0)}, {{1}, {2}}, {{2}, {1}}, 1, 1);
  auto ref_3p = std::make_shared<vmc::BasisAnchorWavefunction>(
      sys, vmc::build_ref_params(he_ao, he_mo.matrix_view(), he_mo.matrix_view(), det_3p));

  // `1s 2p_z ^1P_u (M_S = 0)`: `(|1s alpha, 2p_z beta> + |2p_z alpha, 1s beta>) / sqrt(2)`
  const auto det_1p = vmc::canonicalize_determinants(
      {1.0 / std::sqrt(2.0), 1.0 / std::sqrt(2.0)}, {{1}, {2}}, {{2}, {1}}, 1, 1);
  auto ref_1p = std::make_shared<vmc::BasisAnchorWavefunction>(
      sys, vmc::build_ref_params(he_ao, he_mo.matrix_view(), he_mo.matrix_view(), det_1p));

  vmc::PointGroupSymmetryConfig symm;
  symm.origin = {0.0, 0.0, 0.0};
  symm.point_group = "D_inf_h";
  symm.irrep = "1P_u";
  symm.omega_symm = 2.0;
  symm.omega_symm_var = 2.0;
  symm.ops = {
      vmc::PointGroupOpSpec::mirror(2, -1.0, "sigma_xy"),
      vmc::PointGroupOpSpec::inversion(-1.0, "inversion"),
  };

  cuda::GpuTrainerOptions gopts;
  gopts.seed = 2026ULL;
  gopts.device_id = 0;
  gopts.precision = cuda::CudaPrecision::kFp32;
  gopts.verbose = true;
  gopts.print_every = 100;
  gopts.write_outputs = false;

  cuda::CudaTrainerRunner runner(cfg, gopts);
  runner.set_anchor_references({ref_gs, ref_3p}, ref_1p);
  runner.set_point_group_symmetry(symm);
  runner.initialize();
  runner.pretrain(300);
  runner.burn_in(150);
  const auto hist = runner.run(500);

  double tail_e = 0.0;
  for (std::size_t i = hist.size() - 80; i < hist.size(); ++i) tail_e += hist[i].energy;
  tail_e /= 80.0;

  // Stage-3 `fp32 -> fp64` post-convergence diagnostics on GPU
  const auto diag = runner.evaluate_excited_diagnostics(8192, 2048, /*promote_fp64=*/true);
  std::printf("  He 1s2p ^1P: E_tail(fp32)=%.5f Ha | E_diag(fp64)=%.5f +/- %.5f Ha (exact -2.12384 Ha)\n",
              tail_e, diag.report.final_energy.value, diag.report.final_energy.std_err);
  std::printf("  <S^2>=%.4f | <sum r^2>=%.2f a0^2 | P95(r_max)=%.2f a0 | F_gs=%.3e | F_3p=%.3e | symm_err=%.4f\n",
              diag.s2_mean, diag.report.rydberg_extent.mean_sum_r2,
              diag.report.rydberg_extent.p95_r_max,
              diag.report.anchor_diagnostics.size() > 0
                  ? diag.report.anchor_diagnostics[0].overlap.fidelity.value
                  : -1.0,
              diag.report.anchor_diagnostics.size() > 1
                  ? diag.report.anchor_diagnostics[1].overlap.fidelity.value
                  : -1.0,
              diag.report.symmetry_report.has_value()
                  ? diag.report.symmetry_report->max_abs_err
                  : -1.0);

  // Must stay on the excited `1s2p ^1P` root (~ -2.124 Ha, NEVER collapsing toward -2.904 Ha!)
  CHECK(std::isfinite(diag.report.final_energy.value) &&
            diag.report.final_energy.value > -2.16 &&
            diag.report.final_energy.value < -2.10,
        "He 1s2p ^1P excited energy out of expected window: %.6f Ha",
        diag.report.final_energy.value);
  CHECK(std::abs(diag.s2_mean) < 0.08, "He 1s2p ^1P singlet <S^2> ~ 0 (got %.4f)", diag.s2_mean);
  CHECK(diag.report.rydberg_extent.mean_sum_r2 > 15.0,
        "He 1s2p ^1P diffuse Rydberg <sum r^2> > 15 a0^2 (got %.2f)",
        diag.report.rydberg_extent.mean_sum_r2);
  CHECK(diag.report.anchor_diagnostics.size() == 2 &&
            diag.report.anchor_diagnostics[0].overlap.fidelity.value < 5.0e-3 &&
            diag.report.anchor_diagnostics[1].overlap.fidelity.value < 2.0e-2,
        "He 1s2p ^1P orthogonality to 1s^2 and 1s2p ^3P failed");
  CHECK(diag.report.symmetry_report.has_value() &&
            diag.report.symmetry_report->max_abs_err < 0.08,
        "He 1s2p ^1P odd parity preserved");
}

// -----------------------------------------------------------------------------
// 8. Multi-State CISD/SCF Pretraining & Full S x S Energy Matrix Diagonalization
// -----------------------------------------------------------------------------
void test_multistate_cisd_pretrain_and_energy_matrix(cuda::CudaContext& ctx) {
  std::printf("\n=== 8. Multi-State CISD Pretraining & Full SxS Energy Matrix Diagonalization ===\n");

  // 8a. `core::linalg::eig_real` non-symmetric real eigensolver (real + complex pairs)
  {
    // Non-symmetric 3x3 matrix `M = P * diag(-2.5, -1.0, 0.75) * P^{-1}` with non-orthogonal `P`:
    core::Tensor<double> A({3, 3}, false);
    // P = [[1, 1, 0], [0, 1, 1], [1, 0, 2]], det(P) = 3
    // Verify directly via residual ||A v - lambda v||!
    const double P_arr[9] = {1.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0, 2.0};
    const double Pinv[9] = {
         2.0 / 3.0, -2.0 / 3.0,  1.0 / 3.0,
         1.0 / 3.0,  2.0 / 3.0, -1.0 / 3.0,
        -1.0 / 3.0,  1.0 / 3.0,  1.0 / 3.0};
    const double D_arr[3] = {-2.5, -1.0, 0.75};
    for (std::size_t r = 0; r < 3; ++r) {
      for (std::size_t c = 0; c < 3; ++c) {
        double v = 0.0;
        for (std::size_t k = 0; k < 3; ++k) v += P_arr[r * 3 + k] * D_arr[k] * Pinv[k * 3 + c];
        A(r, c) = v;
      }
    }
    const auto eig = core::linalg::eig_real(A.matrix_view());
    CHECK(eig.info == 0, "eig_real failed with info=%d", eig.info);
    double max_ev_err = 0.0, max_res = 0.0;
    for (std::size_t k = 0; k < 3; ++k) {
      max_ev_err = std::max(max_ev_err, std::abs(eig.eigvals_re[k] - D_arr[k]));
      CHECK(std::abs(eig.eigvals_im[k]) < 1.0e-12, "Expected real eigenvalue");
      for (std::size_t r = 0; r < 3; ++r) {
        double av = 0.0;
        for (std::size_t c = 0; c < 3; ++c) av += A(r, c) * eig.eigvecs_re(c, k);
        max_res = std::max(max_res, std::abs(av - eig.eigvals_re[k] * eig.eigvecs_re(r, k)));
      }
    }
    CHECK(max_ev_err < 1.0e-12 && max_res < 1.0e-12,
          "eig_real non-symmetric accuracy failed: ev=%.2e res=%.2e", max_ev_err, max_res);
  }

  // 8b. Built-in C++ CISD on H2 (R = 1.4 bohr, STO-3G: 4 dets = exact FCI!) + GpuScfTarget multi-state parity
  SystemSpec h2;
  h2.ndim = 3;
  h2.nspins = {1, 1};
  h2.atoms.push_back(Atom{"H", 1, {0.0, 0.0, -0.7}});
  h2.atoms.push_back(Atom{"H", 1, {0.0, 0.0, 0.7}});
  const ham::AOBasis h2_basis = ham::AOBasis::sto3g(h2, false);
  const ham::CisdResult cisd = ham::run_cisd(h2, h2_basis, /*num_states=*/3);
  CHECK(cisd.converged && cisd.spec.num_states == 3 && cisd.spec.num_dets >= 3,
        "H2 STO-3G CISD failed: conv=%d S=%zu K=%zu",
        static_cast<int>(cisd.converged), cisd.spec.num_states, cisd.spec.num_dets);
  CHECK(cisd.state_energies[0] < cisd.hf_energy - 1.0e-2 &&
            cisd.state_energies[0] < cisd.state_energies[1] &&
            cisd.state_energies[1] < cisd.state_energies[2],
        "H2 STO-3G CISD ordering invalid: HF=%.6f, E=[%.6f, %.6f, %.6f]",
        cisd.hf_energy, cisd.state_energies[0], cisd.state_energies[1], cisd.state_energies[2]);
  std::printf("  H2 STO-3G CISD (S=%zu, K=%zu): HF=%.6f, E0=%.6f, E1=%.6f, E2=%.6f Ha\n",
              cisd.spec.num_states, cisd.spec.num_dets, cisd.hf_energy,
              cisd.state_energies[0], cisd.state_energies[1], cisd.state_energies[2]);

  // Verify GpuScfTarget::eval_total_ansatz_log_psi_batch matches CPU EnsembleWavefunction(ScfWavefunction)
  {
    ham::ScfWavefunction cpu_scf(cisd.spec);
    vmc::EnsembleWavefunction cpu_ens(cpu_scf);
    cuda::GpuScfTarget<double> gpu_scf(cisd.spec);
    constexpr std::size_t B = 16;
    const std::size_t SD = 3 * h2.coord_dim();
    core::Tensor<double> X({B, SD}, false);
    core::PCG64 rng(2026ULL, 99ULL);
    rng.fill_normal(X.data(), X.size(), 0.0, 1.0);
    cuda::DeviceBuffer<double> d_X(B * SD), d_s(B), d_la(B);
    d_X.upload(X.data(), B * SD, ctx.stream());
    gpu_scf.eval_total_ansatz_log_psi_batch(ctx, B, 3, d_X.data(), d_s.data(), d_la.data());
    std::vector<double> hs(B), hla(B);
    d_s.download(hs.data(), B, ctx.stream());
    d_la.download(hla.data(), B, ctx.stream());
    ctx.synchronize();
    core::Arena arena(1 << 20);
    double max_err = 0.0;
    for (std::size_t b = 0; b < B; ++b) {
      core::ArenaScope sc(arena);
      const PsiVal pv = cpu_ens.eval_log_psi(core::ConstMatrixView(X.data() + b * SD, 6, 3), arena);
      max_err = std::max(max_err, std::abs(hla[b] - pv.log_abs));
    }
    std::printf("  GpuScfTarget total-ansatz (S=3 CISD) max |d log|Psi|| = %.2e\n", max_err);
    CHECK(max_err < 1.0e-11, "GpuScfTarget total-ansatz parity failed: %.2e", max_err);
  }

  // 8c. End-to-End Multi-State CISD Pretraining + NodusFormer v2 + RES + GPU/CPU Energy Matrix Parity
  opt::FermiNetConfig cfg = opt::presets::make_diatomic("H", "H", 1.4, "bohr");
  cfg.system.states = 3;
  cfg.batch_size = 64;
  cfg.network.network_type = "nodusformer";
  cfg.network.determinants = 4;
  cfg.network.nodusformer.num_layers = 2;
  cfg.network.nodusformer.embed_dim = 16;
  cfg.network.nodusformer.num_heads = 2;
  cfg.network.nodusformer.heads_dim = 8;
  cfg.network.nodusformer.qk_dim = 8;
  cfg.network.nodusformer.lowrank_rank = 4;
  cfg.network.nodusformer.mlp_hidden_dims = {16};
  cfg.network.nodusformer.use_mb_jastrow = true;
  cfg.network.nodusformer.use_en_jastrow = true;
  cfg.network.nodusformer.use_det_weights = true;
  cfg.pretrain.method = "cisd";
  cfg.pretrain.iterations = 35;
  cfg.pretrain.lr = 3.0e-3;
  cfg.pretrain.scf_fraction = 0.5;
  cfg.optim.objective = "vmc";
  cfg.optim.optimizer = "res";
  cfg.optim.iterations = 6;
  cfg.optim.ema_decay = 0.9;
  cfg.optim.ema_start_step = 0;
  cfg.mcmc.kernel = "rwmh";
  cfg.mcmc.steps = 5;
  cfg.mcmc.burn_in = 10;

  // FP64 GPU Trainer: auto-CISD pretrain -> burn_in -> RES steps -> GPU/CPU energy matrix parity
  cuda::GpuTrainerOptions gopts;
  gopts.precision = cuda::CudaPrecision::kFp64;
  gopts.seed = 2026ULL;
  gopts.verbose = false;
  gopts.write_outputs = false;
  cuda::CudaTrainerRunner gpu_runner(cfg, gopts);
  gpu_runner.initialize();
  const auto pre_hist = gpu_runner.pretrain();
  CHECK(pre_hist.losses.size() == 35 &&
            std::isfinite(pre_hist.losses.front()) && std::isfinite(pre_hist.losses.back()) &&
            pre_hist.losses.back() < 0.25 * pre_hist.losses.front(),
        "GPU multi-state CISD pretrain failed to converge: %.4e -> %.4e",
        pre_hist.losses.empty() ? -1.0 : pre_hist.losses.front(),
        pre_hist.losses.empty() ? -1.0 : pre_hist.losses.back());
  if (!pre_hist.losses.empty()) {
    std::printf("  GPU NodusFormer v2 (S=3) CISD pretrain MSE: %.4e -> %.4e\n",
                pre_hist.losses.front(), pre_hist.losses.back());
  }

  gpu_runner.burn_in(10);
  const auto steps = gpu_runner.run(4);
  CHECK(steps.size() == 4 && steps.back().finite && steps.back().state_energies.size() == 3,
        "GPU NodusFormer v2 + RES NES-VMC steps failed");

  const std::vector<double> params_before = gpu_runner.download_params();
  const core::Tensor<double> walkers_before = gpu_runner.download_walkers();

  const auto gpu_rep_1 = gpu_runner.evaluate_energy_matrix(/*num_sweeps=*/1);
  const auto gpu_rep_multi = gpu_runner.evaluate_energy_matrix(/*num_sweeps=*/4, /*mcmc_steps=*/3);
  const auto gpu_rep_ema = gpu_runner.evaluate_energy_matrix(/*num_sweeps=*/1, -1, /*use_ema=*/true);

  const std::vector<double> params_after = gpu_runner.download_params();
  const core::Tensor<double> walkers_after = gpu_runner.download_walkers();
  double max_p_drift = 0.0, max_w_drift = 0.0;
  for (std::size_t i = 0; i < params_before.size(); ++i) {
    max_p_drift = std::max(max_p_drift, std::abs(params_before[i] - params_after[i]));
  }
  for (std::size_t i = 0; i < walkers_before.size(); ++i) {
    max_w_drift = std::max(max_w_drift, std::abs(walkers_before.data()[i] - walkers_after.data()[i]));
  }
  CHECK(max_p_drift == 0.0 && max_w_drift == 0.0,
        "evaluate_energy_matrix mutated trainer state! dp=%.2e dw=%.2e", max_p_drift, max_w_drift);

  CHECK(gpu_rep_1.eig_info == 0 && gpu_rep_1.num_states == 3 &&
            gpu_rep_1.num_valid_samples == 64 && gpu_rep_1.eigenvalues_re.size() == 3,
        "GPU evaluate_energy_matrix(1 sweep) invalid");
  const double eig_sum = gpu_rep_1.eigenvalues_re[0] + gpu_rep_1.eigenvalues_re[1] + gpu_rep_1.eigenvalues_re[2];
  CHECK(std::abs(eig_sum - gpu_rep_1.trace_energy) < 1.0e-10,
        "sum(eigvals) != Tr(E_mat): %.12f vs %.12f", eig_sum, gpu_rep_1.trace_energy);
  CHECK(gpu_rep_multi.eig_info == 0 && gpu_rep_multi.num_sweeps == 4 &&
            gpu_rep_multi.num_valid_samples == 256 && gpu_rep_multi.mean_pmove > 0.0,
        "GPU evaluate_energy_matrix(4 sweeps) invalid");
  CHECK(gpu_rep_ema.eig_info == 0 && gpu_rep_ema.used_ema_params,
        "GPU evaluate_energy_matrix(use_ema=true) invalid");

  // Exact GPU vs CPU Trainer parity on identical params & walkers!
  train::TrainerOptions copts;
  copts.seed = 2026ULL;
  copts.verbose = false;
  copts.write_outputs = false;
  train::Trainer cpu_trainer(cfg, copts);
  cpu_trainer.initialize();
  const auto cpu_pre = cpu_trainer.pretrain(5);
  CHECK(cpu_pre.losses.size() == 5 && std::isfinite(cpu_pre.losses.back()),
        "CPU multi-state CISD pretrain failed");
  cpu_trainer.wavefunction().set_params(params_before.data());
  std::copy(walkers_before.data(), walkers_before.data() + walkers_before.size(),
            cpu_trainer.walkers().data());
  const auto cpu_rep_1 = cpu_trainer.evaluate_energy_matrix(/*num_sweeps=*/1);
  double max_mat_diff = 0.0, max_eig_diff = 0.0;
  for (std::size_t idx = 0; idx < 9; ++idx) {
    max_mat_diff = std::max(max_mat_diff,
                            std::abs(gpu_rep_1.energy_matrix.data()[idx] -
                                     cpu_rep_1.energy_matrix.data()[idx]));
  }
  for (std::size_t s = 0; s < 3; ++s) {
    max_eig_diff = std::max(max_eig_diff,
                            std::abs(gpu_rep_1.eigenvalues_re[s] - cpu_rep_1.eigenvalues_re[s]));
  }
  std::printf("  GPU vs CPU E_mat parity: max|dE_mat|=%.2e, max|dEig|=%.2e | "
              "Eigs=[%.4f, %.4f, %.4f] +/- [%.4f, %.4f, %.4f]\n",
              max_mat_diff, max_eig_diff,
              gpu_rep_multi.eigenvalues_re[0], gpu_rep_multi.eigenvalues_re[1], gpu_rep_multi.eigenvalues_re[2],
              gpu_rep_multi.eigenvalues_se[0], gpu_rep_multi.eigenvalues_se[1], gpu_rep_multi.eigenvalues_se[2]);
  CHECK(max_mat_diff < 1.0e-9 && max_eig_diff < 1.0e-9,
        "GPU vs CPU evaluate_energy_matrix parity failed: mat=%.2e eig=%.2e",
        max_mat_diff, max_eig_diff);

  // 8d. FP32 -> FP64 promotion on `evaluate_energy_matrix(..., promote_fp64=true)`
  cuda::GpuTrainerOptions f32_opts = gopts;
  f32_opts.precision = cuda::CudaPrecision::kFp32;
  cuda::CudaTrainerRunner f32_runner(cfg, f32_opts);
  f32_runner.initialize();
  f32_runner.upload_params(params_before.data(), params_before.size());
  f32_runner.upload_walkers(walkers_before.data(), walkers_before.size());
  const auto f64_prom = f32_runner.evaluate_energy_matrix(1, -1, false, /*promote_fp64=*/true);
  double prom_diff = 0.0;
  for (std::size_t s = 0; s < 3; ++s) {
    prom_diff = std::max(prom_diff, std::abs(f64_prom.eigenvalues_re[s] - gpu_rep_1.eigenvalues_re[s]));
  }
  CHECK(f64_prom.promoted_fp64 && f64_prom.eig_info == 0 && prom_diff < 1.0e-4,
        "FP32->FP64 promote evaluate_energy_matrix failed: diff=%.2e", prom_diff);
}

void test_nodusformer_shared_backbone_multistate_parity(cuda::CudaContext& ctx) {
  std::printf("\n=== 9. GpuNodusFormer Shared-Backbone Multi-State Parity (Forward, Jet+Graph, VJP 4-Mode) ===\n");
  SystemSpec sys;
  sys.atoms = {
      Atom("Li", 3, {0.0, 0.0, 0.0}, 3.0),
      Atom("H", 1, {0.0, 0.0, 3.015}, 1.0),
  };
  sys.nspins = {2, 2};
  sys.ndim = 3;

  net::NodusFormerConfig ncfg;
  ncfg.states = 4;
  ncfg.determinants = 4;
  ncfg.num_layers = 2;
  ncfg.embed_dim = 16;
  ncfg.num_heads = 2;
  ncfg.heads_dim = 8;
  ncfg.qk_dim = 8;
  ncfg.dense_steps = {1};
  ncfg.lowrank_rank = 8;
  ncfg.attn_mode = "dense_v";
  ncfg.use_attn_out_proj = true;
  ncfg.pair_rbf_profile = "core_resolved";
  ncfg.use_l0_residual = true;
  ncfg.use_neural_pair_jastrow = true;
  ncfg.pair_jastrow_hidden_dim = 16;
  ncfg.pair_jastrow_scale = 0.5;
  ncfg.use_mb_jastrow = true;
  ncfg.mb_jastrow_hidden_dim = 16;
  ncfg.use_en_jastrow = true;
  ncfg.en_jastrow_init_cusp_frac = 0.25;
  ncfg.use_det_weights = true;
  ncfg.jastrow = net::JastrowKind::kSimpleEE;
  ncfg.envelope.kind = net::EnvelopeKind::kIsotropic;
  ncfg.envelope_sigma_min = 0.05;
  ncfg.state_scale = {0.15, -0.25, 0.35, -0.05};

  auto gpu_wf = std::make_shared<cuda::GpuNodusFormer<double>>(ctx, sys, ncfg, 12345ULL);
  const std::size_t S = gpu_wf->num_states();
  const std::size_t D = sys.coord_dim();
  const std::size_t P = gpu_wf->num_params();
  const std::size_t B = 12;
  CHECK(S == 4 && gpu_wf->supports_states_param_grad(), "GpuNodusFormer multi-state setup failed");

  // Perturb det_log_weights and en_jastrow non-trivially so all terms are active!
  std::vector<double> h_params(P);
  gpu_wf->download_params(ctx, h_params.data());
  std::mt19937_64 rng(9911ULL);
  std::normal_distribution<double> norm01(0.0, 1.0);
  auto randn = [&]() { return norm01(rng); };
  for (std::size_t p = 0; p < P; ++p) {
    if (std::abs(h_params[p]) < 1.0e-12) h_params[p] = 0.1 * randn();
  }
  gpu_wf->upload_params(ctx, h_params.data());

  std::vector<double> h_R(B * D);
  for (double& x : h_R) x = 0.8 * randn();
  cuda::DeviceBuffer<double> d_R;
  d_R.upload(h_R.data(), h_R.size(), ctx.stream());

  // 9a. `eval_states_log_psi_batch` vs naive `for s: eval_log_psi_batch`
  cuda::DeviceBuffer<double> d_s_fast(S * B), d_l_fast(S * B);
  gpu_wf->eval_states_log_psi_batch(ctx, B, d_R.data(), d_s_fast.data(), d_l_fast.data());
  std::vector<double> h_s_fast(S * B), h_l_fast(S * B);
  d_s_fast.download(h_s_fast.data(), S * B, ctx.stream());
  d_l_fast.download(h_l_fast.data(), S * B, ctx.stream());
  ctx.synchronize();

  double max_lp_err = 0.0;
  int sign_mism = 0;
  cuda::DeviceBuffer<double> d_s1(B), d_l1(B);
  std::vector<double> h_s1(B), h_l1(B);
  for (std::size_t s = 0; s < S; ++s) {
    cuda::GpuWavefunction<double>::ScopedActiveState guard(*gpu_wf, s);
    gpu_wf->eval_log_psi_batch(ctx, B, d_R.data(), d_s1.data(), d_l1.data());
    d_s1.download(h_s1.data(), B, ctx.stream());
    d_l1.download(h_l1.data(), B, ctx.stream());
    ctx.synchronize();
    for (std::size_t b = 0; b < B; ++b) {
      if (h_s_fast[s * B + b] != h_s1[b]) ++sign_mism;
      max_lp_err = std::max(max_lp_err, std::abs(h_l_fast[s * B + b] - h_l1[b]));
    }
  }
  CHECK(sign_mism == 0 && max_lp_err < 1.0e-12,
        "eval_states_log_psi_batch parity failed: sign_mism=%d max_err=%.2e", sign_mism, max_lp_err);

  // 9b. `eval_states_jet_batch` (4 calls to exercise eager + warm + graph capture + graph replay!)
  cuda::DeviceBuffer<double> d_sj(S * B), d_lj(S * B), d_gj(S * B * D), d_lapj(S * B);
  for (int rep = 0; rep < 4; ++rep) {
    gpu_wf->eval_states_jet_batch(ctx, B, d_R.data(), d_sj.data(), d_lj.data(), d_gj.data(),
                                  d_lapj.data());
  }
  std::vector<double> h_sj(S * B), h_lj(S * B), h_gj(S * B * D), h_lapj(S * B);
  d_sj.download(h_sj.data(), S * B, ctx.stream());
  d_lj.download(h_lj.data(), S * B, ctx.stream());
  d_gj.download(h_gj.data(), S * B * D, ctx.stream());
  d_lapj.download(h_lapj.data(), S * B, ctx.stream());
  ctx.synchronize();

  double max_jl_err = 0.0, max_jg_err = 0.0, max_jlap_err = 0.0;
  cuda::DeviceBuffer<double> d_g1(B * D), d_lap1(B);
  std::vector<double> h_g1(B * D), h_lap1(B);
  for (std::size_t s = 0; s < S; ++s) {
    cuda::GpuWavefunction<double>::ScopedActiveState guard(*gpu_wf, s);
    gpu_wf->eval_jet_batch(ctx, B, d_R.data(), d_s1.data(), d_l1.data(), d_g1.data(), d_lap1.data());
    d_l1.download(h_l1.data(), B, ctx.stream());
    d_g1.download(h_g1.data(), B * D, ctx.stream());
    d_lap1.download(h_lap1.data(), B, ctx.stream());
    ctx.synchronize();
    for (std::size_t b = 0; b < B; ++b) {
      max_jl_err = std::max(max_jl_err, std::abs(h_lj[s * B + b] - h_l1[b]));
      max_jlap_err = std::max(max_jlap_err, std::abs(h_lapj[s * B + b] - h_lap1[b]));
      for (std::size_t d = 0; d < D; ++d) {
        max_jg_err = std::max(max_jg_err, std::abs(h_gj[(s * B + b) * D + d] - h_g1[b * D + d]));
      }
    }
  }
  CHECK(max_jl_err < 1.0e-12 && max_jg_err < 1.0e-11 && max_jlap_err < 1.0e-10,
        "eval_states_jet_batch parity failed: lp=%.2e g=%.2e lap=%.2e",
        max_jl_err, max_jg_err, max_jlap_err);

  // 9c. `eval_states_param_grad_batch_view` in ALL 4 modes with non-unit sum state coeffs!
  std::vector<double> h_sc(S * B), h_w(B);
  for (double& x : h_sc) x = randn();
  for (double& x : h_w) x = 0.5 + randn();
  cuda::DeviceBuffer<double> d_sc, d_w;
  d_sc.upload(h_sc.data(), h_sc.size(), ctx.stream());
  d_w.upload(h_w.data(), h_w.size(), ctx.stream());

  // Compute exact naive reference `ref_O[B, P]` and `ref_g[P]` by looping `s = 0..S-1`.
  std::vector<double> ref_O(B * P, 0.0), ref_g(P, 0.0);
  cuda::DeviceBuffer<double> d_O1(B * P);
  std::vector<double> h_O1(B * P);
  for (std::size_t s = 0; s < S; ++s) {
    cuda::GpuWavefunction<double>::ScopedActiveState guard(*gpu_wf, s);
    gpu_wf->eval_param_grad_batch_view(ctx, B, d_R.data(), nullptr, nullptr,
                                       d_O1.matrix_view(B, P));
    d_O1.download(h_O1.data(), B * P, ctx.stream());
    ctx.synchronize();
    for (std::size_t b = 0; b < B; ++b) {
      const double csb = h_sc[s * B + b];
      for (std::size_t p = 0; p < P; ++p) {
        ref_O[b * P + p] += csb * h_O1[b * P + p];
      }
    }
  }
  for (std::size_t b = 0; b < B; ++b) {
    for (std::size_t p = 0; p < P; ++p) ref_g[p] += h_w[b] * ref_O[b * P + p];
  }

  cuda::DeviceBuffer<double> d_g_out(P), d_O_out(B * P);
  std::vector<double> h_g_out(P), h_O_out(B * P);
  cuda::DeviceKfacStats<double> kstats;
  kstats.init(gpu_wf->param_blocks());

  auto max_diff = [](const std::vector<double>& a, const std::vector<double>& b) {
    double m = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) m = std::max(m, std::abs(a[i] - b[i]));
    return m;
  };

  // Mode A: pure grad (no spring, no kfac)
  gpu_wf->eval_states_param_grad_batch_view(ctx, B, d_R.data(), d_sc.data(), d_w.data(),
                                            d_g_out.data(), {}, nullptr);
  d_g_out.download(h_g_out.data(), P, ctx.stream());
  ctx.synchronize();
  const double err_mode_a = max_diff(h_g_out, ref_g);

  // Mode B: kfac + grad (no spring)
  gpu_wf->eval_states_param_grad_batch_view(ctx, B, d_R.data(), d_sc.data(), d_w.data(),
                                            d_g_out.data(), {}, &kstats);
  d_g_out.download(h_g_out.data(), P, ctx.stream());
  ctx.synchronize();
  const double err_mode_b = max_diff(h_g_out, ref_g);

  // Mode C: spring only (w = null, grad = null)
  gpu_wf->eval_states_param_grad_batch_view(ctx, B, d_R.data(), d_sc.data(), nullptr,
                                            nullptr, d_O_out.matrix_view(B, P), nullptr);
  d_O_out.download(h_O_out.data(), B * P, ctx.stream());
  ctx.synchronize();
  const double err_mode_c = max_diff(h_O_out, ref_O);

  // Mode D: spring + grad + kfac (w != null)
  gpu_wf->eval_states_param_grad_batch_view(ctx, B, d_R.data(), d_sc.data(), d_w.data(),
                                            d_g_out.data(), d_O_out.matrix_view(B, P), &kstats);
  d_g_out.download(h_g_out.data(), P, ctx.stream());
  d_O_out.download(h_O_out.data(), B * P, ctx.stream());
  ctx.synchronize();
  const double err_mode_d_g = max_diff(h_g_out, ref_g);
  const double err_mode_d_o = max_diff(h_O_out, ref_O);

  // 9d. GpuTotalAnsatzWavefunction<double> wrapping GpuNodusFormer vs CPU TotalAnsatzWavefunction
  auto cpu_base = std::make_shared<net::NodusFormerWavefunction>(sys, ncfg, 12345ULL);
  cpu_base->set_params(h_params.data());
  net::TotalAnsatzWavefunction cpu_meta(cpu_base);
  cuda::GpuTotalAnsatzWavefunction<double> gpu_meta(gpu_wf);
  const std::size_t B_meta = 4;
  std::vector<double> h_R_meta(B_meta * S * D);
  for (double& x : h_R_meta) x = 0.8 * randn();
  std::vector<double> h_w_meta = {1.2, -0.7, 0.4, 0.9};
  cuda::DeviceBuffer<double> d_Rm, d_wm, d_gm(P), d_Om(B_meta * P);
  d_Rm.upload(h_R_meta.data(), h_R_meta.size(), ctx.stream());
  d_wm.upload(h_w_meta.data(), h_w_meta.size(), ctx.stream());
  gpu_meta.eval_param_grad_batch_view(ctx, B_meta, d_Rm.data(), d_wm.data(), d_gm.data(),
                                      d_Om.matrix_view(B_meta, P));
  std::vector<double> h_gm(P), h_Om(B_meta * P);
  d_gm.download(h_gm.data(), P, ctx.stream());
  d_Om.download(h_Om.data(), B_meta * P, ctx.stream());
  ctx.synchronize();

  std::vector<double> cpu_gm(P, 0.0), cpu_Om(B_meta * P, 0.0);
  core::Tensor<double> tmp_g({P}, true);
  core::Arena cpu_arena;
  for (std::size_t b = 0; b < B_meta; ++b) {
    cpu_arena.reset();
    cpu_meta.eval_param_grad(
        core::ConstMatrixView(h_R_meta.data() + b * S * D, S * sys.num_electrons(), 3),
        tmp_g.data(), nullptr, cpu_arena);
    for (std::size_t p = 0; p < P; ++p) {
      cpu_Om[b * P + p] = tmp_g.data()[p];
      cpu_gm[p] += h_w_meta[b] * tmp_g.data()[p];
    }
  }
  const double err_meta_g = max_diff(h_gm, cpu_gm);
  const double err_meta_o = max_diff(h_Om, cpu_Om);

  std::printf("  log_psi=%.2e | jet(lp=%.2e, g=%.2e, lap=%.2e)\n",
              max_lp_err, max_jl_err, max_jg_err, max_jlap_err);
  std::printf("  VJP modes: A=%.2e B=%.2e C=%.2e D=(g:%.2e, O:%.2e) | TotalAnsatz vs CPU: g=%.2e O=%.2e\n",
              err_mode_a, err_mode_b, err_mode_c, err_mode_d_g, err_mode_d_o, err_meta_g, err_meta_o);
  CHECK(err_mode_a < 1.0e-11 && err_mode_b < 1.0e-11 && err_mode_c < 1.0e-11 &&
            err_mode_d_g < 1.0e-11 && err_mode_d_o < 1.0e-11,
        "eval_states_param_grad_batch_view 4-mode parity failed");
  CHECK(err_meta_g < 1.0e-10 && err_meta_o < 1.0e-10,
        "GpuTotalAnsatzWavefunction<NodusFormer> vs CPU VJP parity failed: g=%.2e O=%.2e",
        err_meta_g, err_meta_o);
}

}  // namespace

int main() {
  if (cuda::device_count() <= 0) {
    std::printf("[SKIP] No CUDA GPU visible; skipping test_cuda_excited.\n");
    return 0;
  }
  cuda::CudaContext ctx(0, 128ULL * 1024ULL * 1024ULL, cuda::MatmulPrecision::kPedanticFp32);
  std::printf("[test_cuda_excited] Running on GPU 0: %s\n", ctx.props().name.c_str());

  test_gpu_ref_wavefunction_and_cache(ctx);
  test_gpu_two_stage_pretraining(ctx);
  test_gpu_basis_anchored_and_symmetry_parity(ctx);
  test_gpu_symmetry_projector(ctx);
  test_gpu_maxmin_evaluator(ctx);
  test_gpu_multistate_nes_and_overlap(ctx);
  test_e2e_gpu_trainer_he_excited();
  test_multistate_cisd_pretrain_and_energy_matrix(ctx);
  test_nodusformer_shared_backbone_multistate_parity(ctx);

  if (g_fail > 0) {
    std::fprintf(stderr, "\n[FAILED] %d checks failed in test_cuda_excited!\n", g_fail);
    return 1;
  }
  std::printf("\n[PASS] All 9 GPU C++/CUDA excited-state test suites passed!\n");
  return 0;
}
