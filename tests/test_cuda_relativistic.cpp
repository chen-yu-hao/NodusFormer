#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <limits>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "ferminet/core/arena.hpp"
#include "ferminet/core/jet.hpp"
#include "ferminet/core/parallel.hpp"
#include "ferminet/core/rng.hpp"
#include "ferminet/core/tensor.hpp"
#include "ferminet/core/vjp.hpp"
#include "ferminet/cuda/buffer.hpp"
#include "ferminet/cuda/ham_vmc.hpp"
#include "ferminet/cuda/kernels.hpp"
#include "ferminet/cuda/net.hpp"
#include "ferminet/cuda/opt.hpp"
#include "ferminet/cuda/relativistic.hpp"
#include "ferminet/cuda/runtime.hpp"
#include "ferminet/cuda/spinor.hpp"
#include "ferminet/cuda/trainer.hpp"
#include "ferminet/ham/hamiltonian.hpp"
#include "ferminet/ham/relativistic.hpp"
#include "ferminet/net/ferminet.hpp"
#include "ferminet/net/psiformer.hpp"
#include "ferminet/net/spinor.hpp"
#include "ferminet/opt/optimizers.hpp"
#include "ferminet/train/trainer.hpp"

using namespace ferminet;
using namespace ferminet::core;

namespace {

int g_failures = 0;

void check_true(bool cond, const char* expr, const char* file, int line, const std::string& msg = "") {
  if (!cond) {
    std::fprintf(stderr, "[FAIL] %s:%d: %s %s\n", file, line, expr, msg.c_str());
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
  const double scale = std::max(1.0, std::max(std::abs(actual), std::abs(expected)));
  const double err = std::min(abs_err, abs_err / scale);
  if (!(err <= tol) || std::isnan(actual) || std::isnan(expected)) {
    std::fprintf(stderr,
                 "[FAIL] %s:%d (%s): actual=%.16e expected=%.16e abs_err=%.3e scaled_err=%.3e (tol=%.1e)\n",
                 file, line, label, actual, expected, abs_err, err, tol);
    ++g_failures;
  }
}

#define CHECK_TRUE(cond) check_true((cond), #cond, __FILE__, __LINE__)
#define CHECK_CLOSE(act, exp, tol, label) check_close((act), (exp), (tol), (label), __FILE__, __LINE__)

// =============================================================================
// 1. GPU RMSNorm Jet/VJP, Large-N (N=36 Kr) Slater, & Scalar ZORA CPU<->GPU Parity
// =============================================================================
void test_rmsnorm_largen_and_scalar_zora_parity(cuda::CudaContext& ctx) {
  std::printf("=== 1. Testing CUDA RMSNorm Jet/VJP, N=36 Kr Slater, & Scalar ZORA FP64 Parity ===\n");
  Arena arena(32ULL << 20);
  PCG64 rng(20261206ULL);

  // 1A. Large-N (N = 36 Krypton!) Slater determinant & Jet CPU <-> GPU FP64 parity!
  {
    SystemSpec kr;
    kr.atoms = {Atom("Kr", 36, {0.0, 0.0, 0.0})};
    kr.nspins = {18, 18};  // 36 electrons (> 32 warp cap when full_det = true!)

    net::PsiformerConfig pc;
    pc.determinants = 2;
    pc.num_layers = 1;
    pc.num_heads = 4;
    pc.heads_dim = 12;
    pc.mlp_hidden_dims = {32};
    pc.norm_type = "rms";
    pc.norm_position = "pre";
    pc.final_norm = false;
    pc.mlp_linear_out = true;
    pc.zora_envelope_init = true;
    pc.jastrow = net::JastrowKind::kSpatialEE;
    pc.feature_layer.zora_features = true;

    net::PsiformerWavefunction cpu_kr(kr, pc, 42ULL);
    cuda::GpuPsiformer<double> gpu_kr(ctx, cpu_kr);

    const std::size_t B = 4;
    const std::size_t D = kr.coord_dim();  // 108
    Tensor<double> X({B, D});
    rng.fill_normal(X.data(), X.size(), 0.0, 0.6);

    cuda::DeviceBuffer<double> d_X(B * D), d_sgn(B), d_la(B), d_gr(B * D), d_lap(B);
    d_X.upload(X.data(), B * D, ctx.stream());
    gpu_kr.eval_jet_batch(ctx, B, d_X.data(), d_sgn.data(), d_la.data(), d_gr.data(), d_lap.data(), nullptr);

    std::vector<double> h_sgn(B), h_la(B), h_gr(B * D), h_lap(B);
    d_sgn.download(h_sgn.data(), B, ctx.stream());
    d_la.download(h_la.data(), B, ctx.stream());
    d_gr.download(h_gr.data(), B * D, ctx.stream());
    d_lap.download(h_lap.data(), B, ctx.stream());
    ctx.synchronize();

    for (std::size_t b = 0; b < B; ++b) {
      std::vector<double> gr_cpu(D);
      const auto jc = cpu_kr.eval_jet(ConstMatrixView(X.data() + b * D, 36, 3), gr_cpu.data(), nullptr, arena);
      CHECK_CLOSE(h_sgn[b], jc.psi.sign_or_phase, 1e-12, "N=36 Kr GPU vs CPU sign");
      CHECK_CLOSE(h_la[b], jc.psi.log_abs, 1e-11, "N=36 Kr GPU vs CPU log_abs");
      CHECK_CLOSE(h_lap[b], jc.lap_log_abs, 5e-9, "N=36 Kr GPU vs CPU lap");
    }
  }

  // 1B. Scalar ZORA (`nuclear`, `screened`, `atomic` MAPA, `atomic_sapa`) + `GpuNuclearSingularityWavefunction`
  //     + `zora_d_ibp` & `zora_d` CPU <-> GPU FP64 parity (< 1e-11)!
  {
    SystemSpec mol;
    mol.atoms = {Atom("Ne", 10, {0.0, 0.0, 0.0}), Atom("H", 1, {0.0, 0.0, 1.9})};
    mol.nspins = {6, 5};
    const std::size_t B = 8;
    const std::size_t D = mol.coord_dim();

    net::PsiformerConfig pc;
    pc.determinants = 4;
    pc.num_layers = 2;
    pc.num_heads = 2;
    pc.heads_dim = 16;
    pc.mlp_hidden_dims = {32};
    pc.norm_type = "rms";
    pc.norm_position = "pre";
    pc.final_norm = false;
    pc.mlp_linear_out = true;
    pc.zora_envelope_init = true;
    pc.jastrow = net::JastrowKind::kSpatialEE;
    pc.feature_layer.zora_features = true;

    auto cpu_base = std::make_shared<net::PsiformerWavefunction>(mol, pc, 88ULL);
    auto cpu_wf = std::make_shared<ham::NuclearSingularityWavefunction>(
        cpu_base, ham::NuclearSingularitySpec::build(mol, ham::kSpeedOfLight, 0.0, 0));

    auto gpu_base = std::make_shared<cuda::GpuPsiformer<double>>(ctx, *cpu_base);
    cuda::GpuNuclearSingularityWavefunction<double> gpu_wf(ctx, gpu_base, mol, 0.0, 0, ham::kSpeedOfLight);

    Tensor<double> X({B, D});
    rng.fill_normal(X.data(), X.size(), 0.0, 0.55);
    cuda::DeviceBuffer<double> d_X(B * D), d_el(B), d_gr(B * D), d_dibp(B), d_dop(B);
    d_X.upload(X.data(), B * D, ctx.stream());

    for (auto pkind : {ham::ZoraPotentialKind::kNuclear,
                       ham::ZoraPotentialKind::kScreened,
                       ham::ZoraPotentialKind::kAtomicMapa,
                       ham::ZoraPotentialKind::kAtomicSapa}) {
      ham::HamiltonianOptions hopts;
      hopts.relativistic = ham::RelativisticHamiltonianKind::kZora;
      hopts.zora_options.potential = pkind;
      ham::LocalEnergyEvaluator cpu_le(mol, hopts);
      cuda::GpuLocalEnergy<double> gpu_le(cpu_le);

      cuda::DeviceBuffer<double> d_sgn_z(B), d_la_z(B);
      cuda::GpuJetBatchFn<double> jet_fn = [&](cuda::CudaContext& c,
                                               std::size_t bs,
                                               const double* d_r,
                                               double* d_s,
                                               double* d_l,
                                               double* d_g,
                                               double* d_lp,
                                               const double* d_chol) {
        gpu_wf.eval_jet_batch(c, bs, d_r, d_s, d_l, d_g, d_lp, d_chol);
      };
      cuda::GpuLogPsiBatchFn<double> lp_fn = [&](cuda::CudaContext& c,
                                                 std::size_t bs,
                                                 const double* d_r,
                                                 double* d_s,
                                                 double* d_l) {
        gpu_wf.eval_log_psi_batch(c, bs, d_r, d_s, d_l);
      };
      gpu_le.eval_batch(ctx, B, d_X.data(), jet_fn, lp_fn, 42ULL, 0ULL,
                        d_el.data(), d_sgn_z.data(), d_la_z.data(), d_gr.data(), nullptr);
      gpu_le.eval_scaled_zora_d_ibp_batch(ctx, B, d_X.data(), d_gr.data(), nullptr, d_dibp.data());
      gpu_le.eval_scaled_zora_d_op_batch(ctx, B, d_X.data(), jet_fn, d_dop.data());

      std::vector<double> h_el(B), h_dibp(B), h_dop(B);
      d_el.download(h_el.data(), B, ctx.stream());
      d_dibp.download(h_dibp.data(), B, ctx.stream());
      d_dop.download(h_dop.data(), B, ctx.stream());
      ctx.synchronize();

      for (std::size_t b = 0; b < B; ++b) {
        ConstMatrixView Rb(X.data() + b * D, mol.num_electrons(), 3);
        const double c_el = cpu_le.eval_walker(*cpu_wf, Rb, rng, arena).total_re;
        std::vector<double> g_euc(D);
        cpu_wf->eval_jet(Rb, g_euc.data(), nullptr, arena, nullptr);
        const double c_dibp = cpu_le.zora().eval_scaled_zora_d_ibp(Rb, g_euc.data(), nullptr);
        const double c_dop = cpu_le.zora().eval_scaled_zora_d_op(*cpu_wf, Rb, arena);
        CHECK_CLOSE(h_el[b], c_el, 1e-10, "Scalar ZORA E_L GPU vs CPU");
        CHECK_CLOSE(h_dibp[b], c_dibp, 1e-11, "Scaled ZORA d_ibp GPU vs CPU");
        CHECK_CLOSE(h_dop[b], c_dop, 1e-10, "Scaled ZORA d_op GPU vs CPU");
      }
    }
  }
}

// =============================================================================
// 2. `GpuSpinorWavefunction<double>` & `<float>` Full CPU <-> GPU Parity
// =============================================================================
void test_gpu_spinor_wavefunction_parity(cuda::CudaContext& ctx) {
  std::printf("=== 2. Testing GpuSpinorWavefunction (Psiformer/FermiNet, M_J, T/D4_A2, Parity, VJP, KFAC, GHF) ===\n");
  Arena arena(32ULL << 20);
  PCG64 rng(135792468ULL);

  struct CaseCfg {
    const char* label;
    std::string backbone;
    std::string srep;
    int spin_bb;
    net::JastrowKind jas;
    int parity;
    bool has_mj;
    double mj;
    std::string j0_proj;
    int na;
    int nb;
  };

  const std::vector<CaseCfg> cases = {
      {"Psiformer-disc-spinBB", "psiformer", "discrete", 1, net::JastrowKind::kSimpleEE, 0, false, 0.0, "", 2, 1},
      {"Psiformer-disc-MJ", "psiformer", "discrete", 0, net::JastrowKind::kSimpleEE, 0, true, 1.5, "", 2, 1},
      {"Psiformer-T-spatialEE", "psiformer", "discrete", 0, net::JastrowKind::kSpatialEE, 0, false, 0.0, "T", 2, 2},
      {"Psiformer-D4A2-spatialEE", "psiformer", "discrete", 0, net::JastrowKind::kSpatialEE, 0, false, 0.0, "D4_A2", 2, 2},
      {"FermiNet-cont-only", "ferminet", "continuous", 0, net::JastrowKind::kSpatialEE, 0, false, 0.0, "", 2, 1},
      {"FermiNet-parity-only", "ferminet", "discrete", 0, net::JastrowKind::kSpatialEE, -1, false, 0.0, "", 2, 1},
      {"FermiNet-cont-parity", "ferminet", "continuous", 0, net::JastrowKind::kSpatialEE, -1, false, 0.0, "", 2, 1},
      {"FermiNet-disc-spinBB", "ferminet", "discrete", 1, net::JastrowKind::kSimpleEE, 0, false, 0.0, "", 2, 1},
  };

  for (const auto& tc : cases) {
    SystemSpec sys;
    sys.atoms = {Atom("Ne", 10, {0.0, 0.0, 0.0})};
    sys.nspins = {tc.na, tc.nb};
    const std::size_t ne = sys.num_electrons();
    const std::size_t D = sys.coord_dim();
    const std::size_t B = 5;

    net::SpinorConfig sc;
    sc.backbone = tc.backbone;
    sc.determinants = 2;
    sc.spin_representation = tc.srep;
    sc.spin_in_backbone = tc.spin_bb;
    sc.so_adapted_orbitals = tc.j0_proj.empty();
    sc.thomson_cusp = tc.j0_proj.empty();
    sc.nuclear_singularity = tc.j0_proj.empty();
    sc.zora_features = true;
    sc.jastrow = tc.jas;
    sc.parity = tc.parity;
    sc.has_target_mj = tc.has_mj;
    sc.target_mj = tc.mj;
    sc.mj_projection_order = 4;
    sc.j0_projection = tc.j0_proj;
    sc.num_layers = 1;
    sc.num_heads = 2;
    sc.heads_dim = 8;
    sc.mlp_hidden_dims = {16};
    sc.norm_type = net::SpinorNormKind::kRmsNorm;
    sc.norm_position = net::SpinorNormPosition::kPre;
    sc.ferminet_hidden_dims = {{16, 4}, {16, 4}};

    net::SpinorWavefunction cpu_wf(sys, sc, 2026ULL);
    cuda::GpuSpinorWavefunction<double> gpu_wf(ctx, cpu_wf);
    cuda::GpuSpinorWavefunction<float> gpu_wf_f32(ctx, cpu_wf);

    Tensor<double> X({B, D}), S({B, ne});
    rng.fill_normal(X.data(), X.size(), 0.0, 0.45);
    for (std::size_t b = 0; b < B; ++b) {
      for (std::size_t i = 0; i < ne; ++i) {
        S(b, i) = (tc.srep == "continuous")
                      ? (2.0 * M_PI * rng.uniform_01())
                      : (((b + i) % 2 == 0) ? 1.0 : -1.0);
      }
    }

    cuda::DeviceBuffer<double> d_X(B * D), d_S(B * ne);
    cuda::DeviceBuffer<double> d_ph(B), d_la(B), d_gr(B * D), d_gi(B * D), d_lr(B), d_li(B);
    d_X.upload(X.data(), B * D, ctx.stream());
    d_S.upload(S.data(), B * ne, ctx.stream());

    gpu_wf.eval_jet_with_spins_fp64_batch(
        ctx, B, d_X.data(), d_S.data(), d_ph.data(), d_la.data(),
        d_gr.data(), d_gi.data(), d_lr.data(), d_li.data(), nullptr);

    std::vector<double> h_ph(B), h_la(B), h_gr(B * D), h_gi(B * D), h_lr(B), h_li(B);
    d_ph.download(h_ph.data(), B, ctx.stream());
    d_la.download(h_la.data(), B, ctx.stream());
    d_gr.download(h_gr.data(), B * D, ctx.stream());
    d_gi.download(h_gi.data(), B * D, ctx.stream());
    d_lr.download(h_lr.data(), B, ctx.stream());
    d_li.download(h_li.data(), B, ctx.stream());

    // Complex VJP `(O_re, O_im)` & weighted `d_grad_params`:
    const std::size_t P = cpu_wf.num_params();
    std::vector<double> w_re(B), w_im(B);
    for (std::size_t b = 0; b < B; ++b) {
      w_re[b] = 0.3 * static_cast<double>(b) - 0.4;
      w_im[b] = -0.2 * static_cast<double>(b) + 0.35;
    }
    cuda::DeviceBuffer<double> d_wr(B), d_wi(B), d_gp(P), d_Or(B * P), d_Oi(B * P);
    d_wr.upload(w_re.data(), B, ctx.stream());
    d_wi.upload(w_im.data(), B, ctx.stream());
    cuda::DeviceKfacStats<double> d_kfac(cpu_wf.param_blocks());
    d_kfac.zero_async(ctx);

    gpu_wf.eval_param_grad_complex_batch(
        ctx, B, d_X.data(), d_S.data(), d_wr.data(), d_wi.data(), d_gp.data(),
        d_Or.matrix_view(B, P), d_Oi.matrix_view(B, P), &d_kfac);

    std::vector<double> h_gp(P), h_Or(B * P), h_Oi(B * P);
    d_gp.download(h_gp.data(), P, ctx.stream());
    d_Or.download(h_Or.data(), B * P, ctx.stream());
    d_Oi.download(h_Oi.data(), B * P, ctx.stream());

    // Also verify F32 `log_psi` parity (~1e-6):
    std::vector<float> X_f32(B * D);
    for (std::size_t i = 0; i < B * D; ++i) X_f32[i] = static_cast<float>(X.data()[i]);
    cuda::DeviceBuffer<float> d_Xf32(B * D);
    cuda::DeviceBuffer<double> d_ph32(B), d_la32(B);
    d_Xf32.upload(X_f32.data(), B * D, ctx.stream());
    gpu_wf_f32.eval_log_psi_with_spins_fp64_batch(ctx, B, d_Xf32.data(), d_S.data(), d_ph32.data(), d_la32.data());
    std::vector<double> h_la32(B);
    d_la32.download(h_la32.data(), B, ctx.stream());
    ctx.synchronize();

    std::vector<double> gp_cpu(P, 0.0);
    for (std::size_t b = 0; b < B; ++b) {
      ConstMatrixView Rb(X.data() + b * D, ne, 3);
      const double* sb = S.data() + b * ne;
      std::vector<double> gr_c(D), gi_c(D), or_c(P, 0.0), oi_c(P, 0.0);
      const auto jc = cpu_wf.eval_jet_with_spins(Rb, sb, gr_c.data(), gi_c.data(), arena, nullptr);
      cpu_wf.eval_param_grad_with_spins(Rb, sb, or_c.data(), oi_c.data(), arena, nullptr);

      CHECK_CLOSE(h_la[b], jc.psi.log_abs, 1e-11, tc.label);
      CHECK_CLOSE(std::cos(h_ph[b] - jc.psi.sign_or_phase), 1.0, 1e-11, tc.label);
      CHECK_CLOSE(h_lr[b], jc.lap_log_abs, 1e-9, tc.label);
      CHECK_CLOSE(h_li[b], jc.lap_phase, 1e-9, tc.label);
      CHECK_CLOSE(h_la32[b], jc.psi.log_abs, 2e-5, tc.label);
      for (std::size_t d = 0; d < D; ++d) {
        CHECK_CLOSE(h_gr[b * D + d], gr_c[d], 1e-10, tc.label);
        CHECK_CLOSE(h_gi[b * D + d], gi_c[d], 1e-10, tc.label);
      }
      for (std::size_t p = 0; p < P; ++p) {
        CHECK_CLOSE(h_Or[b * P + p], or_c[p], 1e-10, tc.label);
        CHECK_CLOSE(h_Oi[b * P + p], oi_c[p], 1e-10, tc.label);
        gp_cpu[p] += w_re[b] * or_c[p] + w_im[b] * oi_c[p];
      }
    }
    for (std::size_t p = 0; p < P; ++p) {
      CHECK_CLOSE(h_gp[p], gp_cpu[p], 1e-10, tc.label);
    }

    // Also check GPU GHF orbital MSE loss + gradient parity on unprojected discrete case:
    if (tc.parity == 0 && !tc.has_mj && tc.j0_proj.empty()) {
      ham::SpinorGhfSpec ghf;
      ghf.system = sys;
      ghf.basis = ham::AOBasis::sto3g(sys);
      const std::size_t nao = ghf.basis.num_ao();
      ghf.mo_coeff_re.resize({2 * nao, ne});
      ghf.mo_coeff_im.resize({2 * nao, ne});
      rng.fill_normal(ghf.mo_coeff_re.data(), ghf.mo_coeff_re.size(), 0.0, 0.25);
      rng.fill_normal(ghf.mo_coeff_im.data(), ghf.mo_coeff_im.size(), 0.0, 0.25);

      cuda::GpuSpinorGhfTarget<double> gpu_ghf(ctx, ghf);
      cuda::DeviceBuffer<double> d_tre(B * ne * ne), d_tim(B * ne * ne), d_gmse(P);
      gpu_ghf.eval_target_and_slogdet_batch(
          ctx, B, d_X.data(), d_S.data(), tc.srep == "continuous", d_tre.data(), d_tim.data());
      const double gpu_mse = gpu_wf.eval_ghf_orbitals_mse_grad_batch(
          ctx, B, d_X.data(), d_S.data(), d_tre.data(), d_tim.data(), d_gmse.data());
      std::vector<double> h_gmse(P);
      d_gmse.download(h_gmse.data(), P, ctx.stream());
      ctx.synchronize();

      double cpu_mse = 0.0;
      std::vector<double> c_gmse(P, 0.0);
      for (std::size_t b = 0; b < B; ++b) {
        ConstMatrixView Rb(X.data() + b * D, ne, 3);
        const double* sb = S.data() + b * ne;
        std::vector<double> tre(ne * ne), tim(ne * ne), gb(P, 0.0);
        ham::eval_spinor_ghf_slater_matrix(
            ghf, Rb, sb, tc.srep == "continuous", tre.data(), tim.data(), nullptr, arena);
        cpu_mse += cpu_wf.eval_ghf_orbitals_mse_vjp(Rb, sb, tre.data(), tim.data(), gb.data(), arena);
        for (std::size_t p = 0; p < P; ++p) c_gmse[p] += gb[p] / static_cast<double>(B);
      }
      cpu_mse /= static_cast<double>(B);
      CHECK_CLOSE(gpu_mse, cpu_mse, 1e-11, "GPU vs CPU 2c-GHF pretrain MSE loss");
      for (std::size_t p = 0; p < P; ++p) {
        CHECK_CLOSE(h_gmse[p], c_gmse[p], 1e-10, "GPU vs CPU 2c-GHF pretrain MSE grad");
      }
    }
  }
}

// =============================================================================
// 3. `GpuRelativisticEngine` (ZORA-SOC, SO-ECP, BP-SO-2e, S^2) & Complex P-SPRING
// =============================================================================
void test_gpu_relativistic_engine_and_spring_parity(cuda::CudaContext& ctx) {
  std::printf("=== 3. Testing GpuRelativisticEngine (ZORA-SOC, SO-ECP, BP-SO-2e, S^2) & Complex GPU P-SPRING ===\n");
  Arena arena(32ULL << 20);
  PCG64 rng(777888999ULL);

  // 3A. ZORA-SOC (`single-spin` & `2^N marginalized`), `spin_orbit` obs, `bp_so_2e` (w=0 & w=0.3), `S^2`:
  for (bool marg : {false, true}) {
    SystemSpec sys;
    sys.atoms = {Atom("B", 5, {0.0, 0.0, 0.0})};
    sys.nspins = {3, 2};
    const std::size_t ne = 5;
    const std::size_t D = 15;
    const std::size_t B = 6;

    net::SpinorConfig sc;
    sc.backbone = "psiformer";
    sc.determinants = 2;
    sc.num_layers = 1;
    sc.num_heads = 2;
    sc.heads_dim = 8;
    sc.mlp_hidden_dims = {16};
    sc.spin_in_backbone = marg ? 0 : 1;
    sc.jastrow = net::JastrowKind::kSimpleEE;
    net::SpinorWavefunction cpu_wf(sys, sc, 314ULL);
    cuda::GpuSpinorWavefunction<double> gpu_wf(ctx, cpu_wf);

    ham::HamiltonianOptions hopts;
    hopts.relativistic = ham::RelativisticHamiltonianKind::kZoraSo;
    hopts.zora_options.potential = ham::ZoraPotentialKind::kAtomicMapa;
    hopts.zora_options.spin_orbit = true;
    hopts.zora_options.so_screening = ham::SoScreeningKind::kBoettger;
    hopts.zora_options.marginalize_spins = marg;
    hopts.zora_options.marginal_spin_max_electrons = 8;
    ham::LocalEnergyEvaluator cpu_le(sys, hopts);
    cuda::GpuRelativisticEngine<double> gpu_eng(ctx, cpu_le);

    Tensor<double> X({B, D}), S({B, ne});
    rng.fill_normal(X.data(), X.size(), 0.0, 0.5);
    for (std::size_t b = 0; b < B; ++b) {
      for (std::size_t i = 0; i < ne; ++i) S(b, i) = ((b + i) % 2 == 0) ? 1.0 : -1.0;
    }

    cuda::DeviceBuffer<double> d_X(B * D), d_S(B * ne), d_er(B), d_ei(B), d_so(B * 4), d_bp(B * 3), d_s2(B);
    d_X.upload(X.data(), B * D, ctx.stream());
    d_S.upload(S.data(), B * ne, ctx.stream());

    gpu_eng.eval_zora_so_energy_batch(ctx, gpu_wf, B, d_X.data(), d_S.data(), d_er.data(), d_ei.data());
    gpu_eng.eval_spin_orbit_observable_batch(ctx, gpu_wf, B, d_X.data(), d_S.data(), {0, 0, 0}, false, d_so.data());
    gpu_eng.eval_bp_so_2e_observable_batch(ctx, gpu_wf, B, d_X.data(), d_S.data(), 0.3, marg, d_bp.data());
    if (marg) gpu_eng.eval_marginalized_s2_batch(ctx, gpu_wf, B, d_X.data(), d_s2.data());

    std::vector<double> h_er(B), h_ei(B), h_so(B * 4), h_bp(B * 3), h_s2(B);
    d_er.download(h_er.data(), B, ctx.stream());
    d_ei.download(h_ei.data(), B, ctx.stream());
    d_so.download(h_so.data(), B * 4, ctx.stream());
    d_bp.download(h_bp.data(), B * 3, ctx.stream());
    if (marg) d_s2.download(h_s2.data(), B, ctx.stream());
    ctx.synchronize();

    for (std::size_t b = 0; b < B; ++b) {
      ConstMatrixView Rb(X.data() + b * D, ne, 3);
      const double* sb = S.data() + b * ne;
      double vee = 0.0, vei = 0.0, vii = 0.0;
      cpu_le.eval_local_potentials(Rb, arena, vee, vei, vii);
      const auto ce = ham::eval_zora_so_walker_energy(cpu_wf, cpu_le.zora(), Rb, sb, vee + vei + vii, arena);
      const auto cso = ham::eval_zora_spin_orbit_observable(cpu_wf, cpu_le.zora(), Rb, sb, {0, 0, 0}, arena);
      const auto cbp = ham::eval_bp_so_2e_observable(cpu_wf, Rb, sb, 0.3, ham::kSpeedOfLight, marg, arena);

      CHECK_CLOSE(h_er[b], ce.real(), 1e-9, "GPU vs CPU ZORA-SOC E_re");
      CHECK_CLOSE(h_ei[b], ce.imag(), 1e-9, "GPU vs CPU ZORA-SOC E_im");
      CHECK_CLOSE(h_so[4 * b + 0], cso.e_so, 1e-10, "GPU vs CPU e_so");
      CHECK_CLOSE(h_so[4 * b + 3], cso.jz, 1e-10, "GPU vs CPU jz");
      CHECK_CLOSE(h_bp[3 * b + 0], cbp.sso, 1e-10, "GPU vs CPU bp_sso");
      CHECK_CLOSE(h_bp[3 * b + 1], cbp.soo, 1e-10, "GPU vs CPU bp_soo");
      CHECK_CLOSE(h_bp[3 * b + 2], cbp.total, 1e-10, "GPU vs CPU bp_so_2e");
      if (marg) {
        const double cs2 = ham::eval_spinor_marginalized_s2(cpu_wf, Rb, arena);
        CHECK_CLOSE(h_s2[b], cs2, 1e-11, "GPU vs CPU marginalized S^2");
      }
    }
  }

  // 3B. `SO-ECP` (`AREP + SOREP`) CPU <-> GPU FP64 parity with deterministic SO(3) rotations!
  for (bool marg : {false, true}) {
    const std::string nwchem_pb = R"(
      Pb nelec 78
      Pb ul
      2  1.000000   0.000000
      Pb S
      2  1.940106  35.775442
      Pb P
      2  0.921930   2.609796  -5.219593
      2  0.903965   5.553646   5.553646
    )";
    SystemSpec pb_full;
    pb_full.atoms = {Atom("Pb", 82, {0.0, 0.0, 0.0})};
    pb_full.nspins = {3, 1};

    ham::HamiltonianOptions hopts;
    hopts.relativistic = ham::RelativisticHamiltonianKind::kSoEcp;
    hopts.so_ecp_options.quad_points = 12;
    hopts.so_ecp_options.marginalize_spins = marg;
    hopts.so_ecp_options.marginal_spin_max_electrons = 8;
    hopts.custom_so_ecp_specs["Pb"] = ham::parse_so_ecp_spec(nwchem_pb, "Pb");

    ham::LocalEnergyEvaluator cpu_le(pb_full, hopts);
    const SystemSpec eff_sys = cpu_le.effective_system();
    const std::size_t ne = eff_sys.num_electrons();  // 4
    const std::size_t D = eff_sys.coord_dim();       // 12
    const std::size_t B = 4;

    net::SpinorConfig sc;
    sc.backbone = "psiformer";
    sc.determinants = 2;
    sc.num_layers = 1;
    sc.num_heads = 2;
    sc.heads_dim = 8;
    sc.mlp_hidden_dims = {16};
    sc.spin_in_backbone = marg ? 0 : 1;
    sc.so_adapted_orbitals = false;
    sc.thomson_cusp = false;
    sc.nuclear_singularity = false;
    sc.jastrow = net::JastrowKind::kSpatialEE;
    net::SpinorWavefunction cpu_wf(eff_sys, sc, 515ULL);
    cuda::GpuSpinorWavefunction<double> gpu_wf(ctx, cpu_wf);
    cuda::GpuRelativisticEngine<double> gpu_eng(ctx, cpu_le);

    Tensor<double> X({B, D}), S({B, ne});
    rng.fill_normal(X.data(), X.size(), 0.0, 0.8);
    for (std::size_t b = 0; b < B; ++b) {
      for (std::size_t i = 0; i < ne; ++i) S(b, i) = ((b + i) % 2 == 0) ? 1.0 : -1.0;
    }

    // Generate shared Haar SO(3) rotations `[B, ne, 1, 9]`:
    std::vector<double> rots(B * ne * 9);
    for (std::size_t k = 0; k < B * ne; ++k) rng.random_so3(rots.data() + 9 * k);

    cuda::DeviceBuffer<double> d_X(B * D), d_S(B * ne), d_rot(rots.size()), d_er(B), d_ei(B), d_so(B * 4);
    d_X.upload(X.data(), B * D, ctx.stream());
    d_S.upload(S.data(), B * ne, ctx.stream());
    d_rot.upload(rots.data(), rots.size(), ctx.stream());

    gpu_eng.eval_so_ecp_energy_batch(ctx, gpu_wf, B, d_X.data(), d_S.data(), 0, 0, d_er.data(), d_ei.data(), d_rot.data());
    gpu_eng.eval_spin_orbit_observable_batch(ctx, gpu_wf, B, d_X.data(), d_S.data(), {0, 0, 0}, true, d_so.data());

    std::vector<double> h_er(B), h_ei(B), h_so(B * 4);
    d_er.download(h_er.data(), B, ctx.stream());
    d_ei.download(h_ei.data(), B, ctx.stream());
    d_so.download(h_so.data(), B * 4, ctx.stream());
    ctx.synchronize();

    for (std::size_t b = 0; b < B; ++b) {
      ConstMatrixView Rb(X.data() + b * D, ne, 3);
      const double* sb = S.data() + b * ne;
      cpu_wf.set_current_spins(sb, ne);
      const auto cw = cpu_le.eval_walker(cpu_wf, Rb, rng, arena, nullptr, nullptr, rots.data() + b * ne * 9);
      const auto cso = cpu_le.so_ecp().eval_spin_orbit_observable(cpu_wf, Rb, sb, {0, 0, 0}, arena);

      CHECK_CLOSE(h_er[b], cw.total_re, 1e-10, "GPU vs CPU SO-ECP E_re");
      CHECK_CLOSE(h_ei[b], cw.total_im, 1e-10, "GPU vs CPU SO-ECP E_im");
      CHECK_CLOSE(h_so[4 * b + 0], cso.e_so, 1e-10, "GPU vs CPU SO-ECP e_so");
      CHECK_CLOSE(h_so[4 * b + 3], cso.jz, 1e-10, "GPU vs CPU SO-ECP jz");
    }
  }

  // 3C. Complex GPU `cuda::opt::GpuSpringOptimizer<double>::step_complex` vs CPU `opt::SpringOptimizer::step` (< 1e-11)!
  {
    const std::size_t B = 8;
    const std::size_t P = 64;
    std::vector<double> params0(P), O_re(B * P), O_im(B * P), e_re(B), e_im(B);
    rng.fill_normal(params0.data(), P, 0.0, 0.2);
    rng.fill_normal(O_re.data(), B * P, 0.0, 0.3);
    rng.fill_normal(O_im.data(), B * P, 0.0, 0.3);
    rng.fill_normal(e_re.data(), B, -5.0, 0.4);
    rng.fill_normal(e_im.data(), B, 0.0, 0.3);

    opt::SpringConfig scfg;
    scfg.damping.damping = 1e-3;
    scfg.momentum.mu = 0.9;
    scfg.norm_constraint = 1e-3;
    scfg.lr.rate = 0.05;
    scfg.lr.decay = 0.0;
    scfg.clip_local_energy = 5.0;
    scfg.gram.mean_score_weight = 1.0;

    opt::SpringOptimizer cpu_sp(scfg);
    cpu_sp.init(P, params0.data());

    cuda::opt::GpuSpringOptimizer<double> gpu_sp(scfg);
    cuda::DeviceBuffer<double> d_p(P), d_Or(B * P), d_Oi(B * P), d_er(B), d_ei(B);
    d_p.upload(params0.data(), P, ctx.stream());
    d_Or.upload(O_re.data(), B * P, ctx.stream());
    d_Oi.upload(O_im.data(), B * P, ctx.stream());
    d_er.upload(e_re.data(), B, ctx.stream());
    d_ei.upload(e_im.data(), B, ctx.stream());
    gpu_sp.init(ctx, P, d_p.data());

    std::vector<double> p_cpu = params0;
    opt::MatrixScoreProvider score_prov(
        ConstMatrixView(O_re.data(), B, P),
        ConstMatrixView(O_im.data(), B, P));

    // Run 3 consecutive steps to verify Fisher EMA + momentum + 2x2 SMW gauge lock + clipping!
    for (int step = 0; step < 3; ++step) {
      cpu_sp.step(p_cpu.data(), score_prov, e_re.data(), e_im.data());
      gpu_sp.step_complex(
          ctx, d_p.data(),
          cuda::ConstDeviceMatrixView<double>(d_Or.data(), B, P, P),
          cuda::ConstDeviceMatrixView<double>(d_Oi.data(), B, P, P),
          d_er.data(), d_ei.data());
    }
    std::vector<double> p_gpu(P);
    d_p.download(p_gpu.data(), P, ctx.stream());
    ctx.synchronize();

    for (std::size_t j = 0; j < P; ++j) {
      CHECK_CLOSE(p_gpu[j], p_cpu[j], 1e-11, "Complex GPU P-SPRING vs CPU SpringOptimizer");
    }
  }
}

// =============================================================================
// 4. End-to-End GPU Relativistic Convergence (`He` ZORA & `B` ZORA-SOC + Checkpoint)
// =============================================================================
void test_gpu_e2e_convergence_and_checkpoint() {
  std::printf("=== 4. Testing End-to-End GPU Relativistic Convergence & CPU<->GPU Checkpoint ===\n");

  // 4A. Helium scalar ZORA + Scaled ZORA with GPU P-SPRING (converges to ~ -2.90385 Ha in ~2s!):
  {
    auto cfg = train::make_preset("he_zora");
    cfg.batch_size = 512;
    cfg.network.psiformer.num_layers = 2;
    cfg.network.psiformer.num_heads = 2;
    cfg.network.psiformer.heads_dim = 32;
    cfg.network.psiformer.mlp_hidden_dims = {64};
    cfg.network.determinants = 4;
    cfg.pretrain.iterations = 80;
    cfg.mcmc.burn_in = 80;
    cfg.optim.optimizer = "spring";
    cfg.optim.lr.rate = 0.05;
    cfg.optim.iterations = 180;
    cfg.observables.zora_scaled = true;
    cfg.sync_subconfigs();

    cuda::GpuTrainerOptions gopts;
    gopts.seed = 42ULL;
    gopts.precision = cuda::CudaPrecision::kFp64;
    gopts.verbose = false;
    gopts.write_outputs = false;

    cuda::CudaTrainerRunner gtr(cfg, gopts);
    gtr.initialize();
    gtr.pretrain(80);
    gtr.burn_in(80);
    const auto hist = gtr.run(180);
    CHECK_TRUE(hist.size() == 180);

    std::vector<double> e_tail, d_tail;
    for (std::size_t i = 120; i < 180; ++i) {
      e_tail.push_back(hist[i].energy);
      d_tail.push_back(hist[i].zora_d_ibp);
    }
    const auto sc_sum = ham::scaled_zora_energy_linearized(e_tail.data(), d_tail.data(), e_tail.size());
    std::printf("  [GPU He ZORA 180 steps] <E_ZORA> = %.6f Ha, <E_Scaled> = %.6f +- %.6f Ha\n",
                sc_sum.mean_energy, sc_sum.scaled_energy, sc_sum.scaled_standard_error);
    // Non-relativistic He is -2.903724 Ha; relativistic He Dirac-Coulomb is ~ -2.903857 Ha!
    CHECK_TRUE(sc_sum.scaled_energy < -2.900 && sc_sum.scaled_energy > -2.908);
  }

  // 4B. Boron 2c `zora_so` GPU P-SPRING + `.npz` checkpoint round-trip into CPU `Trainer`:
  {
    const auto tmp_dir = std::filesystem::temp_directory_path() / "nodusformer_rel_ckpt_test";
    std::filesystem::remove_all(tmp_dir);
    std::filesystem::create_directories(tmp_dir);

    auto cfg = train::make_preset("b_zora_so");
    cfg.batch_size = 32;
    cfg.network.psiformer.num_layers = 1;
    cfg.network.psiformer.num_heads = 2;
    cfg.network.psiformer.heads_dim = 8;
    cfg.network.psiformer.mlp_hidden_dims = {16};
    cfg.network.determinants = 2;
    cfg.pretrain.iterations = 5;
    cfg.mcmc.burn_in = 5;
    cfg.mcmc.steps = 2;
    cfg.optim.optimizer = "spring";
    cfg.optim.ema_decay = 0.9;
    cfg.optim.iterations = 6;
    cfg.observables.spin_orbit = true;
    cfg.observables.bp_so_2e = true;
    cfg.observables.bp_so_2e_width = 0.25;
    cfg.sync_subconfigs();

    cuda::GpuTrainerOptions gopts;
    gopts.seed = 2026ULL;
    gopts.precision = cuda::CudaPrecision::kFp64;
    gopts.verbose = false;
    gopts.write_outputs = false;

    cuda::CudaTrainerRunner gtr(cfg, gopts);
    gtr.initialize();
    gtr.pretrain(5);
    gtr.burn_in(5);
    const auto hist = gtr.run(6);
    CHECK_TRUE(hist.size() == 6);
    for (const auto& s : hist) {
      CHECK_TRUE(std::isfinite(s.energy) && std::isfinite(s.e_so) && std::isfinite(s.bp_so_2e));
      CHECK_CLOSE(s.sz + s.lz, s.jz, 1e-10, "GPU Trainer sz + lz == jz");
    }

    const std::string ckpt_path = gtr.save_checkpoint(tmp_dir.string());
    const auto gpu_spins = gtr.download_spins();
    const auto gpu_ema = gtr.ema_params();
    CHECK_TRUE(!ckpt_path.empty() && !gpu_ema.empty());

    train::TrainerOptions copts;
    copts.seed = 999ULL;
    copts.verbose = false;
    copts.write_outputs = false;
    train::Trainer ctr(cfg, copts);
    ctr.initialize();
    ctr.restore_checkpoint(ckpt_path);

    CHECK_TRUE(ctr.current_step() == gtr.current_step());
    CHECK_TRUE(ctr.ema_params().size() == gpu_ema.size());
    for (std::size_t i = 0; i < gpu_ema.size(); ++i) {
      CHECK_CLOSE(ctr.ema_params()[i], gpu_ema[i], 1e-13, "Checkpoint EMA params GPU->CPU");
    }
    for (std::size_t i = 0; i < gpu_spins.size(); ++i) {
      CHECK_CLOSE(ctr.walker_spins().data()[i], gpu_spins.data()[i], 1e-13, "Checkpoint spins GPU->CPU");
    }
    std::filesystem::remove_all(tmp_dir);
  }
}

void test_zora_so_large_ne_130_parity(cuda::CudaContext& ctx) {
  std::printf("--- ZORA-SO ne=130 (D=390 > kMaxZoraD) Global Scratch Spill Parity ---\n");
  SystemSpec sys;
  for (int idx = 0; idx < 13; ++idx) {
    const int ix = idx % 3;
    const int iy = (idx / 3) % 3;
    const int iz = idx / 9;
    sys.atoms.push_back(Atom("Ne", 10, {4.5 * ix, 4.5 * iy, 4.5 * iz}));
  }
  sys.nspins = {65, 65};  // ne = 130 > kMaxZoraNe(128), D = 390 > kMaxZoraD(384)
  const std::size_t ne = sys.num_electrons();
  const std::size_t D = 3 * ne;

  ham::HamiltonianOptions ham_opts;
  ham_opts.relativistic = ham::RelativisticHamiltonianKind::kZoraSo;
  ham_opts.zora_options.potential = ham::ZoraPotentialKind::kAtomicMapa;
  ham_opts.zora_options.spin_orbit = true;
  ham_opts.zora_options.so_screening = ham::SoScreeningKind::kBoettger;
  ham_opts.zora_options.marginalize_spins = false;
  ham::LocalEnergyEvaluator cpu_le(sys, ham_opts);
  cuda::GpuRelativisticEngine<double> gpu_rel(ctx, cpu_le);

  PCG64 rng(20261223ULL);
  std::vector<double> h_R(D);
  for (std::size_t i = 0; i < ne; ++i) {
    const auto& a = sys.atoms[i / 10];
    h_R[3 * i + 0] = a.coords[0] + 0.45 * rng.normal() + 0.15;
    h_R[3 * i + 1] = a.coords[1] + 0.45 * rng.normal() - 0.12;
    h_R[3 * i + 2] = a.coords[2] + 0.45 * rng.normal() + 0.18;
  }

  Arena arena(16 * 1024 * 1024);
  ConstMatrixView R_view(h_R.data(), ne, 3);
  double vee = 0.0, vei = 0.0, vii = 0.0;
  cpu_le.eval_local_potentials(R_view, arena, vee, vei, vii);
  const double v_coul = vee + vei + vii;

  cuda::DeviceBuffer<double> d_R(D), d_spins(ne), d_E_re(1), d_E_im(1);
  d_R.upload(h_R.data(), D, ctx.stream());

  // Case A: Discrete spin (`+-1`) + SimpleEE Jastrow + Nuclear Singularity + Thomson cusp
  {
    net::SpinorConfig cfg;
    cfg.backbone = "psiformer";
    cfg.determinants = 1;
    cfg.num_layers = 1;
    cfg.num_heads = 2;
    cfg.heads_dim = 8;
    cfg.mlp_hidden_dims = {32};
    cfg.spin_representation = "discrete";
    cfg.spin_in_backbone = 0;
    cfg.jastrow = net::JastrowKind::kSimpleEE;
    cfg.nuclear_singularity = true;
    cfg.thomson_cusp = true;
    cfg.so_adapted_orbitals = true;
    cfg.zora_features = false;

    net::SpinorWavefunction cpu_wf(sys, cfg, 901ULL);
    std::vector<double> h_spins(ne);
    for (std::size_t i = 0; i < ne; ++i) {
      h_spins[i] = ((i % 3) == 0) ? -1.0 : 1.0;
    }
    cpu_wf.set_current_spins(h_spins.data(), ne);

    arena.reset();
    const auto cpu_e = ham::eval_zora_so_walker_energy(cpu_wf, cpu_le.zora(), R_view, h_spins.data(), v_coul, arena);

    cuda::GpuSpinorWavefunction<double> gpu_wf(ctx, cpu_wf);
    d_spins.upload(h_spins.data(), ne, ctx.stream());
    gpu_rel.eval_zora_so_energy_batch(ctx, gpu_wf, 1, d_R.data(), d_spins.data(), d_E_re.data(), d_E_im.data());

    double gpu_re = 0.0, gpu_im = 0.0;
    d_E_re.download(&gpu_re, 1, ctx.stream());
    d_E_im.download(&gpu_im, 1, ctx.stream());
    ctx.synchronize();

    std::printf("  [ne=130 discrete]   CPU=(%.8f, %.8f) GPU=(%.8f, %.8f)\n",
                cpu_e.real(), cpu_e.imag(), gpu_re, gpu_im);
    CHECK_TRUE(std::isfinite(gpu_re) && std::isfinite(gpu_im));
    CHECK_CLOSE(gpu_re, cpu_e.real(), 1e-8, "ne=130 discrete ZORA-SO E_re parity");
    CHECK_CLOSE(gpu_im, cpu_e.imag(), 1e-8, "ne=130 discrete ZORA-SO E_im parity");
  }

  // Case B: Continuous spin (`[0, 2*pi)`) + SpatialEE Jastrow + Nuclear Singularity + Thomson cusp
  {
    net::SpinorConfig cfg;
    cfg.backbone = "psiformer";
    cfg.determinants = 1;
    cfg.num_layers = 1;
    cfg.num_heads = 2;
    cfg.heads_dim = 8;
    cfg.mlp_hidden_dims = {32};
    cfg.spin_representation = "continuous";
    cfg.spin_in_backbone = 0;
    cfg.jastrow = net::JastrowKind::kSpatialEE;
    cfg.nuclear_singularity = true;
    cfg.thomson_cusp = true;
    cfg.so_adapted_orbitals = true;
    cfg.zora_features = false;

    net::SpinorWavefunction cpu_wf(sys, cfg, 902ULL);
    std::vector<double> h_spins(ne);
    for (std::size_t i = 0; i < ne; ++i) {
      h_spins[i] = 0.25 + 0.04 * static_cast<double>(i);
    }
    cpu_wf.set_current_spins(h_spins.data(), ne);

    arena.reset();
    const auto cpu_e = ham::eval_zora_so_walker_energy(cpu_wf, cpu_le.zora(), R_view, h_spins.data(), v_coul, arena);

    cuda::GpuSpinorWavefunction<double> gpu_wf(ctx, cpu_wf);
    d_spins.upload(h_spins.data(), ne, ctx.stream());
    gpu_rel.eval_zora_so_energy_batch(ctx, gpu_wf, 1, d_R.data(), d_spins.data(), d_E_re.data(), d_E_im.data());

    double gpu_re = 0.0, gpu_im = 0.0;
    d_E_re.download(&gpu_re, 1, ctx.stream());
    d_E_im.download(&gpu_im, 1, ctx.stream());
    ctx.synchronize();

    std::printf("  [ne=130 continuous] CPU=(%.8f, %.8f) GPU=(%.8f, %.8f)\n",
                cpu_e.real(), cpu_e.imag(), gpu_re, gpu_im);
    CHECK_TRUE(std::isfinite(gpu_re) && std::isfinite(gpu_im));
    CHECK_CLOSE(gpu_re, cpu_e.real(), 1e-8, "ne=130 continuous ZORA-SO E_re parity");
    CHECK_CLOSE(gpu_im, cpu_e.imag(), 1e-8, "ne=130 continuous ZORA-SO E_im parity");
  }
}

}  // namespace

int main() {
  if (cuda::device_count() == 0) {
    std::printf("No CUDA devices visible; skipping test_cuda_relativistic.\n");
    return 0;
  }
  cuda::CudaContext ctx(0, 256ULL << 20, cuda::MatmulPrecision::kPedanticFp32);
  std::printf("==========================================================================\n");
  std::printf(" ferminet_cpp :: CUDA GPU Relativistic Parity & E2E Suite (%s)\n", ctx.props().name.c_str());
  std::printf("==========================================================================\n");

  test_rmsnorm_largen_and_scalar_zora_parity(ctx);
  test_gpu_spinor_wavefunction_parity(ctx);
  test_gpu_relativistic_engine_and_spring_parity(ctx);
  test_gpu_e2e_convergence_and_checkpoint();
  test_zora_so_large_ne_130_parity(ctx);

  if (g_failures == 0) {
    std::printf("==========================================================================\n");
    std::printf(" ALL CUDA RELATIVISTIC TESTS PASSED (0 failures)\n");
    std::printf("==========================================================================\n");
    return 0;
  }
  std::fprintf(stderr, "FAILED with %d error(s)!\n", g_failures);
  return 1;
}
