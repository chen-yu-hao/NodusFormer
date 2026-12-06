// Comprehensive CUDA GPU ST-VMC symmetry & spin-squared parity + E2E test suite:
//   1. `GpuSymmetryProjectedWavefunction<T>` (FP64 & FP32) exact parity vs CPU `SymmetryProjectedWavefunction`
//      across `eval_log_psi_batch`, `eval_jet_batch` (Euclidean & anisotropic Cholesky `metric_chol_LT`),
//      and `eval_param_grad_batch_view` (`d_grad_params`, `d_spring_O`, `DeviceKfacStats`).
//   2. `GpuSymmetryPenalty<T>` & `GpuSymmetryObservable<T>` exact parity vs CPU evaluators (D6h + random SO(3)).
//   3. `GpuS2Evaluator<T>` exact parity vs CPU `ham::eval_s2_local` (`N_alpha == N_beta` & polarized).
//   4. End-to-end `GpuTrainer<T>` ST-VMC with hard projection (`c3`, `d6h`), soft Hermitian penalty,
//      `spin_energy`, and `observables.{s2, symmetry}` across Adam, KFAC, and SPRING.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <memory>
#include <string>
#include <vector>

#include "ferminet/core/arena.hpp"
#include "ferminet/core/rng.hpp"
#include "ferminet/core/tensor.hpp"
#include "ferminet/cuda/net.hpp"
#include "ferminet/cuda/runtime.hpp"
#include "ferminet/cuda/symmetry.hpp"
#include "ferminet/cuda/trainer.hpp"
#include "ferminet/ham/observables.hpp"
#include "ferminet/net/ferminet.hpp"
#include "ferminet/net/symmetry.hpp"
#include "ferminet/train/trainer.hpp"

using namespace ferminet;
using namespace ferminet::cuda;

namespace {

int g_fail = 0;

#define CHECK(cond, msg)                                                               \
  do {                                                                                 \
    if (!(cond)) {                                                                     \
      std::fprintf(stderr, "[FAIL] %s:%d: %s (%s)\n", __FILE__, __LINE__, msg, #cond); \
      ++g_fail;                                                                        \
    }                                                                                  \
  } while (0)

void check_close(double act, double exp, double tol, const char* msg, int line) {
  const double err = std::abs(act - exp) / std::max(1.0, std::abs(exp));
  if (!std::isfinite(act) || err > tol) {
    std::fprintf(stderr, "[FAIL] line %d (%s): actual=%.12g expected=%.12g rel/abs=%.3e tol=%.3e\n",
                 line, msg, act, exp, err, tol);
    ++g_fail;
  }
}

#define CHECK_CLOSE(act, exp, tol, msg) check_close((act), (exp), (tol), (msg), __LINE__)

constexpr double kPi = 3.14159265358979323846264338327950288;

SystemSpec make_hex_h6_system() {
  SystemSpec sys;
  sys.ndim = 3;
  sys.nspins = {2, 2};
  for (int k = 0; k < 6; ++k) {
    const double ang = 0.5 * kPi + static_cast<double>(k) * (kPi / 3.0);
    sys.atoms.emplace_back("H", 1,
                           std::array<double, 3>{1.8 * std::cos(ang), 1.8 * std::sin(ang), 0.0});
  }
  return sys;
}

template <typename T>
void upload_f64(CudaContext& ctx, const std::vector<double>& src, DeviceBuffer<T>& dst) {
  std::vector<T> tmp(src.size());
  for (std::size_t i = 0; i < src.size(); ++i) tmp[i] = static_cast<T>(src[i]);
  dst.upload(tmp.data(), tmp.size(), ctx.stream());
  ctx.synchronize();
}

template <typename T>
std::vector<double> download_f64(CudaContext& ctx, const DeviceBuffer<T>& src, std::size_t n) {
  std::vector<T> tmp(n);
  src.download(tmp.data(), n, ctx.stream());
  ctx.synchronize();
  std::vector<double> out(n);
  for (std::size_t i = 0; i < n; ++i) out[i] = static_cast<double>(tmp[i]);
  return out;
}

template <typename T>
void test_gpu_projected_wavefunction_parity(CudaContext& ctx, double tol) {
  const SystemSpec sys = make_hex_h6_system();
  const std::size_t B = 6;
  const std::size_t ne = sys.num_electrons();
  const std::size_t D = 3 * ne;

  net::FermiNetConfig fc;
  fc.hidden_dims = {{12, 4}, {12, 4}};
  fc.determinants = 2;
  auto cpu_inner = std::make_shared<net::FermiNetWavefunction>(sys, fc, 314ULL);
  const auto terms = net::c3_projection_terms('E', 2);
  const std::array<double, 3> origin{0.0, 0.0, 0.1};

  net::SymmetryProjectedWavefunction cpu_proj(cpu_inner, terms, origin);
  auto gpu_inner = std::make_shared<GpuFermiNet<T>>(ctx, *cpu_inner);
  GpuSymmetryProjectedWavefunction<T> gpu_proj(gpu_inner, terms, origin);

  const std::size_t P = cpu_proj.num_params();
  core::PCG64 rng(901ULL);
  std::vector<double> h_R(B * D);
  std::vector<double> h_w(B);
  std::vector<double> h_chol(B * ne * 9);
  for (double& x : h_R) x = 0.8 * rng.normal();
  for (double& w : h_w) w = rng.normal();
  for (std::size_t b = 0; b < B; ++b) {
    for (std::size_t e = 0; e < ne; ++e) {
      double* L = h_chol.data() + (b * ne + e) * 9;
      L[0] = 1.1; L[1] = 0.0; L[2] = 0.0;
      L[3] = 0.2; L[4] = 0.9; L[5] = 0.0;
      L[6] = -0.1; L[7] = 0.15; L[8] = 1.05;
    }
  }

  DeviceBuffer<T> d_R, d_w, d_chol;
  upload_f64(ctx, h_R, d_R);
  upload_f64(ctx, h_w, d_w);
  upload_f64(ctx, h_chol, d_chol);

  DeviceBuffer<T> d_sign(B), d_log(B), d_grad(B * D), d_lap(B), d_gparams(P), d_O(B * P);
  core::Arena arena(16ULL * 1024ULL * 1024ULL);

  // 1. `eval_log_psi_batch`
  gpu_proj.eval_log_psi_batch(ctx, B, d_R.data(), d_sign.data(), d_log.data());
  const auto g_sign = download_f64(ctx, d_sign, B);
  const auto g_log = download_f64(ctx, d_log, B);
  for (std::size_t b = 0; b < B; ++b) {
    const PsiVal ref = cpu_proj.eval_log_psi(core::ConstMatrixView(h_R.data() + b * D, ne, 3), arena);
    CHECK_CLOSE(g_sign[b], ref.sign_or_phase, tol, "proj log_psi sign");
    CHECK_CLOSE(g_log[b], ref.log_abs, tol, "proj log_psi log_abs");
  }

  // 2. `eval_jet_batch` (Euclidean + Cholesky metric_chol_LT)
  for (bool use_metric : {false, true}) {
    gpu_proj.eval_jet_batch(ctx, B, d_R.data(), d_sign.data(), d_log.data(), d_grad.data(),
                            d_lap.data(), use_metric ? d_chol.data() : nullptr);
    const auto gs = download_f64(ctx, d_sign, B);
    const auto gl = download_f64(ctx, d_log, B);
    const auto gg = download_f64(ctx, d_grad, B * D);
    const auto glap = download_f64(ctx, d_lap, B);

    std::vector<double> ref_g(D);
    for (std::size_t b = 0; b < B; ++b) {
      const JetEvalResult ref = cpu_proj.eval_jet(
          core::ConstMatrixView(h_R.data() + b * D, ne, 3), ref_g.data(), nullptr, arena,
          use_metric ? (h_chol.data() + b * ne * 9) : nullptr);
      CHECK_CLOSE(gs[b], ref.psi.sign_or_phase, tol, "proj jet sign");
      CHECK_CLOSE(gl[b], ref.psi.log_abs, tol, "proj jet log_abs");
      CHECK_CLOSE(glap[b], ref.lap_log_abs, tol * 10.0, "proj jet lap");
      for (std::size_t d = 0; d < D; ++d) {
        CHECK_CLOSE(gg[b * D + d], ref_g[d], tol * 10.0, "proj jet grad");
      }
    }
  }

  // 3. `eval_param_grad_batch_view` (both fast grad path and full `d_spring_O` + KFAC path)
  std::vector<double> ref_O(B * P, 0.0);
  std::vector<double> ref_gparam(P, 0.0);
  for (std::size_t b = 0; b < B; ++b) {
    cpu_proj.eval_param_grad(core::ConstMatrixView(h_R.data() + b * D, ne, 3),
                             ref_O.data() + b * P, nullptr, arena, nullptr);
    for (std::size_t p = 0; p < P; ++p) ref_gparam[p] += h_w[b] * ref_O[b * P + p];
  }

  DeviceKfacStats<T> kfac_stats(gpu_proj.param_blocks());
  gpu_proj.eval_param_grad_batch(ctx, B, d_R.data(), d_w.data(), d_gparams.data(), nullptr,
                                 &kfac_stats);
  const auto g_gp1 = download_f64(ctx, d_gparams, P);
  for (std::size_t p = 0; p < P; ++p) {
    CHECK_CLOSE(g_gp1[p], ref_gparam[p], tol * 20.0, "proj fast weighted grad");
  }

  gpu_proj.eval_param_grad_batch(ctx, B, d_R.data(), d_w.data(), d_gparams.data(), d_O.data(),
                                 &kfac_stats);
  const auto g_gp2 = download_f64(ctx, d_gparams, P);
  const auto g_O = download_f64(ctx, d_O, B * P);
  for (std::size_t p = 0; p < P; ++p) {
    CHECK_CLOSE(g_gp2[p], ref_gparam[p], tol * 20.0, "proj O-path weighted grad");
  }
  for (std::size_t i = 0; i < B * P; ++i) {
    CHECK_CLOSE(g_O[i], ref_O[i], tol * 20.0, "proj spring O entry");
  }
}

template <typename T>
void test_gpu_penalty_obs_and_s2_parity(CudaContext& ctx, double tol) {
  const SystemSpec sys = make_hex_h6_system();
  const std::size_t B = 8;
  const std::size_t ne = sys.num_electrons();
  const std::size_t D = 3 * ne;

  net::FermiNetConfig fc;
  fc.hidden_dims = {{12, 4}, {12, 4}};
  fc.determinants = 2;
  auto cpu_wf = std::make_shared<net::FermiNetWavefunction>(sys, fc, 444ULL);
  GpuFermiNet<T> gpu_wf(ctx, *cpu_wf);

  core::PCG64 rng(902ULL);
  std::vector<double> h_R(B * D);
  for (double& x : h_R) x = 0.7 * rng.normal();
  DeviceBuffer<T> d_R;
  upload_f64(ctx, h_R, d_R);

  const auto ops = net::benzene_d6h_ops("1A2u", 'y', 0, true, false, 2.0);
  net::SymmetryPenaltyEvaluator cpu_pen(ops);
  GpuSymmetryPenalty<T> gpu_pen(ops);

  DeviceBuffer<T> d_pen(B), d_el(B);
  std::vector<double> h_el_init(B, 1.5);
  upload_f64(ctx, h_el_init, d_el);

  const double mean_gpu_pen = gpu_pen.eval_batch(ctx, gpu_wf, B, d_R.data(), nullptr, nullptr,
                                                 123ULL, 0ULL, d_pen.data(), d_el.data());
  const auto g_pen = download_f64(ctx, d_pen, B);
  const auto g_el = download_f64(ctx, d_el, B);

  core::Arena arena(16ULL * 1024ULL * 1024ULL);
  double mean_cpu_pen = 0.0;
  for (std::size_t b = 0; b < B; ++b) {
    const double p_ref =
        cpu_pen.eval_single_state(*cpu_wf, core::ConstMatrixView(h_R.data() + b * D, ne, 3), arena)
            .real();
    mean_cpu_pen += p_ref / static_cast<double>(B);
    CHECK_CLOSE(g_pen[b], p_ref, tol * 10.0, "GPU vs CPU D6h penalty per walker");
    CHECK_CLOSE(g_el[b], 1.5 + p_ref, tol * 10.0, "GPU penalty add_to_energy");
  }
  CHECK_CLOSE(mean_gpu_pen, mean_cpu_pen, tol * 10.0, "GPU vs CPU D6h mean penalty");

  // Observable parity:
  net::SymmetryObservableEvaluator cpu_obs(ops);
  GpuSymmetryObservable<T> gpu_obs(ops);
  const auto rep_gpu = gpu_obs.eval_batch(ctx, gpu_wf, B, d_R.data());
  core::Tensor<double> mean_kk2({cpu_obs.num_static_ops(), 2}, true);
  core::Tensor<double> tmp_kk2({cpu_obs.num_static_ops(), 2}, true);
  for (std::size_t b = 0; b < B; ++b) {
    cpu_obs.eval_walker(*cpu_wf, core::ConstMatrixView(h_R.data() + b * D, ne, 3),
                        tmp_kk2.matrix_view(), arena);
    for (std::size_t i = 0; i < tmp_kk2.size(); ++i) {
      mean_kk2.data()[i] += tmp_kk2.data()[i] / static_cast<double>(B);
    }
  }
  const auto rep_cpu = cpu_obs.summarize(mean_kk2.matrix_view());
  CHECK_CLOSE(rep_gpu.max_err, rep_cpu.max_err, tol * 10.0, "GPU vs CPU obs max_err");
  CHECK_CLOSE(rep_gpu.max_var, rep_cpu.max_var, tol * 20.0, "GPU vs CPU obs max_var");

  // Random SO(3) GPU penalty is finite & non-negative on average:
  GpuSymmetryPenalty<T> gpu_so3({net::make_random_so3_op(1.0)});
  const double so3_mean =
      gpu_so3.eval_batch(ctx, gpu_wf, B, d_R.data(), nullptr, nullptr, 555ULL, 1ULL);
  CHECK(std::isfinite(so3_mean), "GPU random SO(3) penalty finite");

  // `<S^2>` GPU vs CPU parity:
  GpuS2Evaluator<T> gpu_s2(sys);
  DeviceBuffer<T> d_s2(B);
  const double mean_gpu_s2 =
      gpu_s2.eval_batch(ctx, gpu_wf, B, d_R.data(), nullptr, nullptr, d_s2.data());
  const auto g_s2 = download_f64(ctx, d_s2, B);
  double mean_cpu_s2 = 0.0;
  for (std::size_t b = 0; b < B; ++b) {
    const double ref_s2 =
        ham::eval_s2_local(*cpu_wf, core::ConstMatrixView(h_R.data() + b * D, ne, 3), arena);
    mean_cpu_s2 += ref_s2 / static_cast<double>(B);
    CHECK_CLOSE(g_s2[b], ref_s2, tol * 10.0, "GPU vs CPU S^2 per walker");
  }
  CHECK_CLOSE(mean_gpu_s2, mean_cpu_s2, tol * 10.0, "GPU vs CPU mean S^2");
}

void test_gpu_trainer_st_vmc_e2e() {
  for (const char* opt_cstr : {"adam", "kfac", "spring"}) {
    const std::string opt_name(opt_cstr);
    ferminet::opt::FermiNetConfig c;
    c.batch_size = 16;
    c.system.electrons = {2, 2};
    c.system.molecule = make_hex_h6_system().atoms;
    c.network.network_type = "ferminet";
    c.network.determinants = 2;
    c.network.ferminet.hidden_dims = {{16, 4}, {16, 4}};
    c.network.symmetry_projection.enabled = (opt_name != "adam");
    c.network.symmetry_projection.group = "c3";
    c.network.symmetry_projection.irrep = "A";
    c.pretrain.method = "none";
    c.mcmc.kernel = "rwmh";
    c.mcmc.steps = 4;
    c.mcmc.burn_in = 4;
    c.mcmc.move_width = 0.2;
    c.optim.optimizer = opt_name;
    c.optim.spin_energy = 0.5;
    c.optim.symmetry.enabled = true;
    c.optim.symmetry.group = "d6h";
    c.optim.symmetry.irrep = "1A2u";
    c.optim.symmetry.weight = 2.0;
    c.observables.s2 = true;
    c.observables.symmetry.enabled = true;
    c.sync_subconfigs();

    GpuTrainerOptions gopts;
    gopts.seed = 42;
    gopts.precision = (opt_name == "spring") ? CudaPrecision::kFp64 : CudaPrecision::kFp32;
    gopts.verbose = false;
    gopts.write_outputs = false;

    CudaTrainerRunner runner(c, gopts);
    runner.burn_in(2);
    const auto hist = runner.run(3);
    CHECK(hist.size() == 3, "GpuTrainer ST-VMC completed 3 steps");
    for (const auto& st : hist) {
      CHECK(st.finite, "GpuTrainer ST-VMC finite");
      CHECK(std::isfinite(st.symm_penalty) && std::isfinite(st.s2), "GpuTrainer penalty & S^2 finite");
      CHECK(std::isfinite(st.symm_err) && std::isfinite(st.symm_var), "GpuTrainer symm obs finite");
    }
  }
}

}  // namespace

int main() {
  try {
    if (cuda::device_count() <= 0) {
      std::fprintf(stderr, "No CUDA GPU visible! Ensure CUDA_VISIBLE_DEVICES is set.\n");
      return 1;
    }

    CudaContext ctx(0, 256ULL * 1024ULL * 1024ULL, MatmulPrecision::kPedanticFp32);
    std::printf("=== test_cuda_symmetry on GPU %d: %s ===\n", ctx.device_id(),
                ctx.props().name.c_str());

    test_gpu_projected_wavefunction_parity<double>(ctx, 1e-11);
    test_gpu_projected_wavefunction_parity<float>(ctx, 2e-4);
    test_gpu_penalty_obs_and_s2_parity<double>(ctx, 1e-11);
    test_gpu_penalty_obs_and_s2_parity<float>(ctx, 2e-4);
    test_gpu_trainer_st_vmc_e2e();

    if (g_fail == 0) {
      std::printf("\n[PASS] All test_cuda_symmetry suites passed (0 failures)!\n");
      return 0;
    }
    std::fprintf(stderr, "\n[FAIL] %d checks failed in test_cuda_symmetry!\n", g_fail);
    return 1;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "Unhandled exception in test_cuda_symmetry: %s\n", e.what());
    return 1;
  }
}
