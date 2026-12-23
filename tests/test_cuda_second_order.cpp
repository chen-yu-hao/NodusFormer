// Unit & smoke tests for #6 CS-LM-TR and #5 Subspace-Projected Linear Method (SLM)
// across both `GpuSpringOptimizer` and `GpuEkSpringOptimizer`.

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "ferminet/cuda/buffer.hpp"
#include "ferminet/cuda/opt.hpp"
#include "ferminet/cuda/opt_second_order.hpp"
#include "ferminet/cuda/runtime.hpp"
#include "ferminet/cuda/trainer.hpp"
#include "ferminet/opt/checkpoint.hpp"
#include "ferminet/opt/config.hpp"

namespace {

using namespace ferminet;
using namespace ferminet::cuda;
using namespace ferminet::cuda::opt;

int g_fail = 0;

#define CHECK(cond, msg)                                                                   \
  do {                                                                                     \
    if (!(cond)) {                                                                         \
      std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg));               \
      ++g_fail;                                                                            \
    }                                                                                      \
  } while (0)

int pick_gpu_id() {
  if (const char* env = std::getenv("FERMINET_TEST_GPU")) {
    return std::atoi(env);
  }
  return 0;
}

// -----------------------------------------------------------------------------
// Test 1: Config defaults, CLI overrides, JSON round-trip & validation
// -----------------------------------------------------------------------------
void test_config_roundtrip_and_validation() {
  std::printf("[test 1] config defaults, JSON round-trip & validation...\n");
  ferminet::opt::FermiNetConfig cfg = ferminet::opt::presets::make_atom("He");
  CHECK(!cfg.optim.second_order.cs_tr, "cs_tr default must be false");
  CHECK(!cfg.optim.second_order.slm, "slm default must be false");
  CHECK(!cfg.optim.second_order.any_enabled(), "second_order disabled by default");

  cfg.optim.optimizer = "spring";
  cfg.apply_cli_override("optim.second_order.cs_tr=true");
  cfg.apply_cli_override("optim.second_order.cs_every=3");
  cfg.apply_cli_override("optim.second_order.cs_ess_min=0.72");
  cfg.apply_cli_override("optim.second_order.cs_ucb_kappa=0.6");
  cfg.apply_cli_override("optim.second_order.cs_nc_min=2e-4");
  cfg.apply_cli_override("optim.second_order.cs_nc_max=3e-2");
  cfg.apply_cli_override("optim.second_order.slm=true");
  cfg.apply_cli_override("optim.second_order.slm_every=6");
  cfg.apply_cli_override("optim.second_order.slm_dim=6");
  cfg.apply_cli_override("optim.second_order.slm_fd_eps=3e-3");
  cfg.apply_cli_override("optim.second_order.slm_diag_shift=0.2");
  cfg.apply_cli_override("optim.second_order.slm_xi=0.45");
  cfg.apply_cli_override("optim.second_order.slm_max_radius=0.18");
  cfg.apply_cli_override("optim.second_order.slm_ess_min=0.75");
  cfg.apply_cli_override("optim.second_order.slm_warmup_steps=5");
  cfg.validate();

  const std::string j = cfg.to_json();
  const auto cfg2 = ferminet::opt::FermiNetConfig::from_json(j);
  const auto& s1 = cfg.optim.second_order;
  const auto& s2 = cfg2.optim.second_order;
  CHECK(s1.cs_tr == s2.cs_tr && s2.cs_tr, "cs_tr round-trip");
  CHECK(s1.cs_every == s2.cs_every && s2.cs_every == 3, "cs_every round-trip");
  CHECK(std::abs(s1.cs_ess_min - s2.cs_ess_min) < 1e-12, "cs_ess_min round-trip");
  CHECK(std::abs(s1.cs_ucb_kappa - s2.cs_ucb_kappa) < 1e-12, "cs_ucb_kappa round-trip");
  CHECK(std::abs(s1.cs_nc_min - s2.cs_nc_min) < 1e-12, "cs_nc_min round-trip");
  CHECK(std::abs(s1.cs_nc_max - s2.cs_nc_max) < 1e-12, "cs_nc_max round-trip");
  CHECK(s1.slm == s2.slm && s2.slm, "slm round-trip");
  CHECK(s1.slm_every == s2.slm_every && s2.slm_every == 6, "slm_every round-trip");
  CHECK(s1.slm_dim == s2.slm_dim && s2.slm_dim == 6, "slm_dim round-trip");
  CHECK(std::abs(s1.slm_fd_eps - s2.slm_fd_eps) < 1e-12, "slm_fd_eps round-trip");
  CHECK(std::abs(s1.slm_diag_shift - s2.slm_diag_shift) < 1e-12, "slm_diag_shift round-trip");
  CHECK(std::abs(s1.slm_xi - s2.slm_xi) < 1e-12, "slm_xi round-trip");
  CHECK(std::abs(s1.slm_max_radius - s2.slm_max_radius) < 1e-12, "slm_max_radius round-trip");
  CHECK(std::abs(s1.slm_ess_min - s2.slm_ess_min) < 1e-12, "slm_ess_min round-trip");
  CHECK(s1.slm_warmup_steps == s2.slm_warmup_steps && s2.slm_warmup_steps == 5,
        "slm_warmup_steps round-trip");

  bool threw = false;
  try {
    auto bad = cfg;
    bad.optim.optimizer = "adam";
    bad.validate();
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  CHECK(threw, "second_order with adam should fail validation");
}

// -----------------------------------------------------------------------------
// Test 2: CS-LM-TR paired dE identity, Stage-1 ESS pruning, rejection & nc/lambda adaptation
// -----------------------------------------------------------------------------
void test_cs_lm_tr_math_and_adaptation(CudaContext& ctx) {
  std::printf("[test 2] CS-LM-TR paired dE, Stage-1 ESS pruning, rejection & adaptation...\n");
  constexpr std::size_t B = 128;
  constexpr std::size_t P = 16;

  std::mt19937_64 rng(12345);
  std::normal_distribution<double> nd(0.0, 1.0);

  std::vector<double> Phi(B * P), e_noise(B), theta0(P), target(P), curv(P);
  for (double& x : Phi) x = 0.25 * nd(rng);
  for (double& x : e_noise) x = 0.05 * nd(rng);
  for (std::size_t p = 0; p < P; ++p) {
    theta0[p] = 0.3 * nd(rng);
    target[p] = 0.0;
    curv[p] = 1.0 + 0.5 * static_cast<double>(p);
  }

  auto eval_lp_host = [&](const std::vector<double>& th) {
    std::vector<double> out(B, 0.0);
    for (std::size_t b = 0; b < B; ++b) {
      double s = 0.0;
      for (std::size_t p = 0; p < P; ++p) s += Phi[b * P + p] * th[p];
      out[b] = s;
    }
    return out;
  };
  auto eval_e_host = [&](const std::vector<double>& th) {
    double q = 0.0;
    for (std::size_t p = 0; p < P; ++p) {
      const double d = th[p] - target[p];
      q += 0.5 * curv[p] * d * d;
    }
    std::vector<double> out(B, 0.0);
    for (std::size_t b = 0; b < B; ++b) out[b] = -100.0 + e_noise[b] + q;
    return out;
  };

  auto lp_multi_fn = [&](CudaContext& c, std::size_t n_pts, const double* const* d_p_list,
                         double* const* d_lp_list) {
    for (std::size_t k = 0; k < n_pts; ++k) {
      std::vector<double> h_th(P);
      FERMINET_CUDA_CHECK(cudaMemcpyAsync(h_th.data(), d_p_list[k], P * sizeof(double),
                                          cudaMemcpyDeviceToHost, c.stream()));
      c.synchronize();
      const auto lp = eval_lp_host(h_th);
      FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_lp_list[k], lp.data(), B * sizeof(double),
                                          cudaMemcpyHostToDevice, c.stream()));
    }
  };
  auto en_multi_fn = [&](CudaContext& c, std::size_t n_pts, const double* const* d_p_list,
                         double* const* d_e_list) {
    for (std::size_t k = 0; k < n_pts; ++k) {
      std::vector<double> h_th(P);
      FERMINET_CUDA_CHECK(cudaMemcpyAsync(h_th.data(), d_p_list[k], P * sizeof(double),
                                          cudaMemcpyDeviceToHost, c.stream()));
      c.synchronize();
      const auto el = eval_e_host(h_th);
      FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_e_list[k], el.data(), B * sizeof(double),
                                          cudaMemcpyHostToDevice, c.stream()));
    }
  };

  const auto lp0 = eval_lp_host(theta0);
  const auto e0 = eval_e_host(theta0);

  DeviceBuffer<double> d_th0, d_lp0, d_e0;
  d_th0.upload(theta0.data(), P, ctx.stream());
  d_lp0.upload(lp0.data(), B, ctx.stream());
  d_e0.upload(e0.data(), B, ctx.stream());

  // 2A. Exact paired dE == direct reweighted dE, zero step -> SE = 0, and Stage-1 pruning:
  std::vector<double> d_huge(P), d_good(P), d_zero(P, 0.0);
  for (std::size_t p = 0; p < P; ++p) {
    d_huge[p] = -10.0 * theta0[p];
    d_good[p] = -0.15 * theta0[p];
  }
  DeviceBuffer<double> db0, db1, db2;
  db0.upload(d_huge.data(), P, ctx.stream());
  db1.upload(d_good.data(), P, ctx.stream());
  db2.upload(d_zero.data(), P, ctx.stream());
  const double* d_ptrs[3] = {db0.data(), db1.data(), db2.data()};
  double pred[3] = {-1.0, -0.1, 0.0};
  std::uint8_t mask[3] = {1, 1, 1};

  const auto summ = evaluate_correlated_candidates_gpu<double>(
      ctx, B, P, d_th0.data(), d_lp0.data(), d_e0.data(), nullptr, 3, d_ptrs, pred, mask,
      0.70, 0.5, lp_multi_fn, en_multi_fn);

  CHECK(summ.log_psi_evals == 3, "Stage 1 must evaluate log_psi for all 3 candidates");
  CHECK(!summ.evals[0].survived_stage1, "Oversized candidate 0 must be pruned in Stage 1");
  CHECK(summ.energy_evals == 2, "Stage 2 must evaluate E_L ONLY for the 2 Stage-1 survivors");
  CHECK(summ.evals[1].survived_stage1 && summ.evals[1].valid_stage2, "Good candidate survived Stage 2");
  CHECK(std::abs(summ.evals[1].delta_E - summ.evals[1].direct_reweighted_dE) < 1e-11,
        "Paired dE must match direct reweighted energy difference to 1e-11");
  CHECK(summ.evals[1].delta_E < 0.0, "Good descent candidate must lower correlated energy");
  CHECK(std::abs(summ.evals[2].ess - 1.0) < 1e-12, "Zero step must have ESS == 1");
  CHECK(std::abs(summ.evals[2].delta_E) < 1e-14 && std::abs(summ.evals[2].se) < 1e-14,
        "Zero step must have exact zero dE and SE");

  // 2B. Rejection on all-uphill candidates -> tighten nc & lambda:
  ferminet::opt::SecondOrderConfig socfg;
  socfg.cs_tr = true;
  socfg.cs_ess_min = 0.70;
  socfg.cs_ucb_kappa = 0.5;
  socfg.cs_nc_min = 5.0e-4;
  socfg.cs_nc_max = 2.0e-2;
  socfg.cs_damping_min = 1.0e-6;
  socfg.cs_damping_max = 1.0;

  GpuSecondOrderController<double> ctrl(socfg);
  ctrl.initialize(2.0e-3, 1.0e-2);

  std::vector<double> d_up0(P), d_up1(P), d_up2(P);
  for (std::size_t p = 0; p < P; ++p) {
    d_up0[p] = +0.20 * theta0[p];
    d_up1[p] = +0.10 * theta0[p];
    d_up2[p] = +0.05 * theta0[p];
  }
  DeviceBuffer<double> du0, du1, du2;
  du0.upload(d_up0.data(), P, ctx.stream());
  du1.upload(d_up1.data(), P, ctx.stream());
  du2.upload(d_up2.data(), P, ctx.stream());
  const double* u_ptrs[3] = {du0.data(), du1.data(), du2.data()};
  std::vector<SecondOrderCandidateOut> c_up(3);
  for (int m = 0; m < 3; ++m) {
    c_up[m].valid = true;
    c_up[m].grad_dot_delta_1x = -0.05;
    c_up[m].stats.damping = 1.0e-2;
    c_up[m].stats.norm_constraint = 2.0e-3;
  }

  const auto dec_rej = ctrl.evaluate_and_decide_cs_tr(
      ctx, B, P, d_th0.data(), d_lp0.data(), d_e0.data(), nullptr, u_ptrs, c_up, lp_multi_fn,
      en_multi_fn);
  CHECK(!dec_rej.accepted && dec_rej.winner_idx == -1, "All-uphill candidates must be rejected");
  CHECK(std::abs(dec_rej.new_nc - 1.0e-3) < 1e-12, "Reject must halve nc_dyn");
  CHECK(std::abs(dec_rej.new_lambda - 4.0e-2) < 1e-12, "Reject must quadruple lambda_dyn");

  // 2C. Expansion when aggressive candidate 0 wins with high ESS (>0.85) & high rho (>0.75):
  std::vector<double> d_a0(P), d_a1(P), d_a2(P);
  double gd0 = 0.0, gd1 = 0.0, gd2 = 0.0;
  for (std::size_t p = 0; p < P; ++p) {
    const double g1x = 0.5 * curv[p] * (theta0[p] - target[p]);
    d_a0[p] = -0.02 * (theta0[p] - target[p]);
    d_a1[p] = -0.01 * (theta0[p] - target[p]);
    d_a2[p] = -0.005 * (theta0[p] - target[p]);
    gd0 += g1x * d_a0[p];
    gd1 += g1x * d_a1[p];
    gd2 += g1x * d_a2[p];
  }
  DeviceBuffer<double> da0, da1, da2;
  da0.upload(d_a0.data(), P, ctx.stream());
  da1.upload(d_a1.data(), P, ctx.stream());
  da2.upload(d_a2.data(), P, ctx.stream());
  const double* a_ptrs[3] = {da0.data(), da1.data(), da2.data()};
  std::vector<SecondOrderCandidateOut> c_acc(3);
  const double gds[3] = {gd0, gd1, gd2};
  for (int m = 0; m < 3; ++m) {
    c_acc[m].valid = true;
    c_acc[m].grad_dot_delta_1x = gds[m];
    c_acc[m].stats.damping = dec_rej.new_lambda;
    c_acc[m].stats.norm_constraint = dec_rej.new_nc;
  }

  const auto dec_exp = ctrl.evaluate_and_decide_cs_tr(
      ctx, B, P, d_th0.data(), d_lp0.data(), d_e0.data(), nullptr, a_ptrs, c_acc, lp_multi_fn,
      en_multi_fn);
  CHECK(dec_exp.accepted && dec_exp.winner_idx == 0,
        "Aggressive clean descent candidate 0 should win");
  CHECK(dec_exp.new_nc > dec_rej.new_nc, "Winning aggressive step with rho>0.75 & ESS>0.85 must expand nc");
  CHECK(dec_exp.new_lambda < dec_rej.new_lambda,
        "Winning aggressive step with rho>0.75 & ESS>0.85 must relax lambda");
}

// -----------------------------------------------------------------------------
// Test 3: SLM S_sub = I orthonormalization, strong-ZV exact eigenstate recovery,
//         complex-eigenvalue symmetrized fallback, and GPU low-ESS safe fallback
// -----------------------------------------------------------------------------
void test_slm_math_and_gpu_step(CudaContext& ctx) {
  std::printf("[test 3] SLM S_sub=I orthonormalization, strong-ZV dH, sym fallback & GPU step...\n");
  constexpr std::size_t B = 64;
  constexpr std::size_t k_in = 5;

  std::mt19937_64 rng(777);
  std::normal_distribution<double> nd(0.0, 1.0);

  // 3A. Orthonormalization of rank-deficient Y [B, 5]:
  std::vector<double> Y(B * k_in, 0.0);
  std::vector<double> p(B, 1.0 / static_cast<double>(B));
  for (std::size_t i = 0; i < B; ++i) {
    Y[i * k_in + 0] = nd(rng) + 2.0;
    Y[i * k_in + 1] = nd(rng) - 1.0;
    Y[i * k_in + 2] = nd(rng) + 0.5;
    Y[i * k_in + 3] = 2.0 * Y[i * k_in + 0] - 0.5 * Y[i * k_in + 1];
    Y[i * k_in + 4] = 1.0e-8 * nd(rng);
  }

  const auto orth = orthonormalize_tangent_basis_svd(B, k_in, Y.data(), p.data(), 1.0e-5);
  CHECK(orth.k_eff == 3, "SVD orthonormalization must drop duplicate and 1e-8 noise columns (k_eff==3)");
  CHECK(orth.max_orth_err < 1.0e-12, "S_sub must equal I_{k'+1} to < 1e-12");

  std::vector<double> Y_c = Y;
  for (std::size_t c = 0; c < k_in; ++c) {
    double proj = 0.0;
    for (std::size_t i = 0; i < B; ++i) proj += std::sqrt(p[i]) * Y_c[i * k_in + c];
    for (std::size_t i = 0; i < B; ++i) Y_c[i * k_in + c] -= proj * std::sqrt(p[i]);
  }
  double max_rec_err = 0.0;
  for (std::size_t i = 0; i < B; ++i) {
    for (std::size_t a = 0; a < orth.k_eff; ++a) {
      double s = 0.0;
      for (std::size_t c = 0; c < k_in; ++c) s += Y_c[i * k_in + c] * orth.T_orth[c * orth.k_eff + a];
      max_rec_err = std::max(max_rec_err, std::abs(s - orth.Y_hat[i * orth.k_eff + a]));
    }
  }
  CHECK(max_rec_err < 1.0e-12, "Y_centered * T_orth must match Y_hat to < 1e-12");

  // 3B. Exact Strong-Zero-Variance Theorem test (only B=24 walkers!):
  constexpr std::size_t B_zv = 24;
  std::vector<double> p_zv(B_zv, 1.0 / static_cast<double>(B_zv));
  std::vector<double> Y_raw(B_zv * 2);
  for (double& x : Y_raw) x = nd(rng);
  const auto o_zv = orthonormalize_tangent_basis_svd(B_zv, 2, Y_raw.data(), p_zv.data(), 1.0e-6);
  CHECK(o_zv.k_eff == 2, "Strong-ZV test basis must have rank 2");

  const double alpha_star[2] = {0.25, -0.35};
  const double dE_star = -0.80;
  const double E0_ref = -1.70;
  std::vector<double> E0_zv(B_zv), e_dot_zv(2 * B_zv);
  double mean_dE = 0.0;
  std::vector<double> dE_raw(B_zv);
  for (std::size_t i = 0; i < B_zv; ++i) {
    dE_raw[i] = 1.5 * nd(rng);
    mean_dE += p_zv[i] * dE_raw[i];
  }
  for (std::size_t i = 0; i < B_zv; ++i) {
    const double dEi = dE_raw[i] - mean_dE;
    E0_zv[i] = E0_ref + dEi;
    const double O1 = o_zv.Y_hat[i * 2 + 0] / std::sqrt(p_zv[i]);
    const double O2 = o_zv.Y_hat[i * 2 + 1] / std::sqrt(p_zv[i]);
    const double ed1 = 0.7 * nd(rng);
    const double rhs = dE_star * (1.0 + alpha_star[0] * O1 + alpha_star[1] * O2);
    const double lhs_wo_ed2 = dEi + alpha_star[0] * (O1 * dEi + ed1) + alpha_star[1] * (O2 * dEi);
    const double ed2 = (rhs - lhs_wo_ed2) / alpha_star[1];
    e_dot_zv[0 * B_zv + i] = ed1;
    e_dot_zv[1 * B_zv + i] = ed2;
  }

  const auto dH0 = assemble_slm_hamiltonian_host(
      B_zv, 2, p_zv.data(), o_zv.Y_hat.data(), E0_zv.data(), e_dot_zv.data(), /*mad_clip=*/0.0);
  const auto sol_zv = solve_slm_eigenproblem_host(2, dH0.data(), /*a_diag=*/0.0, /*xi=*/0.0, /*r_max=*/10.0);
  CHECK(sol_zv.valid && !sol_zv.used_sym_fallback, "Strong-ZV eigenproblem must solve cleanly");
  CHECK(std::abs(sol_zv.delta_eig - dE_star) < 1.0e-11,
        "Strong-ZV SLM must recover exact eigenvalue dE* with ZERO variance");
  CHECK(std::abs(sol_zv.alpha_eff[0] - alpha_star[0]) < 1.0e-11 &&
            std::abs(sol_zv.alpha_eff[1] - alpha_star[1]) < 1.0e-11,
        "Strong-ZV SLM must recover exact eigenstate alpha* with ZERO variance");

  // 3C. Complex-eigenvalue symmetrized fallback + Toulouse-Umrigar radius cap:
  std::vector<double> dH_cplx = {
      0.0, -2.0,  0.0,  0.0,
      2.0,  0.0,  0.0,  0.0,
      0.0,  0.0,  0.0, -3.0,
      0.0,  0.0,  3.0,  0.0,
  };
  const auto sol_sym = solve_slm_eigenproblem_host(3, dH_cplx.data(), 0.0, 0.5, 0.15);
  CHECK(sol_sym.valid && sol_sym.used_sym_fallback,
        "Complex non-symmetric eigenproblem must fall back to symmetrized dsyevd_");
  CHECK(sol_sym.eff_alpha_norm <= 0.15 + 1.0e-12,
        "SLM step radius must obey r_max cap");

  // 3C-ii. Almost-defective 2x2 Jordan block with tiny conjugate imaginary part (`wi = 1e-11 <= im_tol`):
  //   Q * [[-1, 1], [-1e-22, -1]] * Q^T has true eigenvector Re(v) = Q[:,0] = (0.3, s) (`alpha = s/0.3 > 0`),
  //   whereas Im(v) ~ Q[:,1] = (s, -0.3) has larger |c0| = s > 0.3 but residual 1.0 (NOT an eigenvector!).
  //   Verify `dgeev_` skips `vr[:, j+1] = Im(v)` and selects the true eigenvector `Re(v)`!
  {
    const double c = 0.3;
    const double s = std::sqrt(1.0 - c * c);
    // J = [[-1, 1], [-1e-22, -1]]; A = Q * J * Q^T where Q = [[c, s], [s, -c]] (orthogonal symmetric)
    const double j00 = -1.0, j01 = 1.0, j10 = -1.0e-22, j11 = -1.0;
    const double qj00 = c * j00 + s * j10, qj01 = c * j01 + s * j11;
    const double qj10 = s * j00 - c * j10, qj11 = s * j01 - c * j11;
    std::vector<double> dH_jordan = {
        qj00 * c + qj01 * s, qj00 * s - qj01 * c,
        qj10 * c + qj11 * s, qj10 * s - qj11 * c,
    };
    const auto sol_j = solve_slm_eigenproblem_host(1, dH_jordan.data(), 0.0, 0.0, 100.0);
    CHECK(sol_j.valid && !sol_j.used_sym_fallback, "Near-real Jordan pair must solve via dgeev_");
    const double expected_alpha = s / c;
    CHECK(std::abs(sol_j.alpha_eff[0] - expected_alpha) < 1.0e-6,
          "dgeev_ must select Re(v) and NEVER misinterpret Im(v) as an eigenvector");
  }

  // 3D. GPU `run_slm_step` on a genuine 1D Hermitian quantum harmonic oscillator:
  //     H = -0.5 d^2/dx^2 + 0.5 x^2,  log|Psi(theta; x)| = -0.5*th0*x^2 - th1*x - 0.1*th2*x^4
  //     Exact ground state: (1.0, 0.0, 0.0), E0 = 0.5 Ha!
  constexpr std::size_t B_ho = 256;
  constexpr std::size_t P_ho = 3;
  std::vector<double> th0 = {1.35, 0.30, 0.05};
  std::vector<double> xs(B_ho);
  const double x_mean = -th0[1] / th0[0];
  const double x_std = 1.0 / std::sqrt(2.0 * th0[0]);
  for (std::size_t i = 0; i < B_ho; ++i) xs[i] = x_mean + x_std * nd(rng);

  auto lp_fn = [&](CudaContext& c, std::size_t n_pts, const double* const* d_p, double* const* d_l) {
    for (std::size_t q = 0; q < n_pts; ++q) {
      std::vector<double> th(P_ho);
      FERMINET_CUDA_CHECK(cudaMemcpyAsync(th.data(), d_p[q], P_ho * sizeof(double), cudaMemcpyDeviceToHost, c.stream()));
      c.synchronize();
      std::vector<double> lp(B_ho, 0.0);
      for (std::size_t i = 0; i < B_ho; ++i) {
        const double x = xs[i];
        const double x2 = x * x;
        lp[i] = -0.5 * th[0] * x2 - th[1] * x - 0.1 * th[2] * x2 * x2;
      }
      FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_l[q], lp.data(), B_ho * sizeof(double), cudaMemcpyHostToDevice, c.stream()));
    }
  };
  auto en_fn = [&](CudaContext& c, std::size_t n_pts, const double* const* d_p, double* const* d_e) {
    for (std::size_t q = 0; q < n_pts; ++q) {
      std::vector<double> th(P_ho);
      FERMINET_CUDA_CHECK(cudaMemcpyAsync(th.data(), d_p[q], P_ho * sizeof(double), cudaMemcpyDeviceToHost, c.stream()));
      c.synchronize();
      std::vector<double> el(B_ho, 0.0);
      for (std::size_t i = 0; i < B_ho; ++i) {
        const double x = xs[i];
        const double x2 = x * x;
        const double fp = -th[0] * x - th[1] - 0.4 * th[2] * x2 * x;
        const double fpp = -th[0] - 1.2 * th[2] * x2;
        el[i] = -0.5 * (fpp + fp * fp) + 0.5 * x2;
      }
      FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_e[q], el.data(), B_ho * sizeof(double), cudaMemcpyHostToDevice, c.stream()));
    }
  };

  DeviceBuffer<double> d_th0, d_lp0, d_e0, d_b0, d_b1, d_b2, d_slm_delta;
  d_th0.upload(th0.data(), P_ho, ctx.stream());
  d_lp0.resize(B_ho, false, ctx.stream());
  d_e0.resize(B_ho, false, ctx.stream());
  d_slm_delta.resize(P_ho, true, ctx.stream());
  const double* p0_arr[1] = {d_th0.data()};
  double* lp0_arr[1] = {d_lp0.data()};
  double* e0_arr[1] = {d_e0.data()};
  lp_fn(ctx, 1, p0_arr, lp0_arr);
  en_fn(ctx, 1, p0_arr, e0_arr);

  std::vector<double> b0 = {1.0, 0.0, 0.0};
  std::vector<double> b1 = {0.0, 1.0, 0.0};
  std::vector<double> b2 = {0.0, 0.0, 1.0};
  d_b0.upload(b0.data(), P_ho, ctx.stream());
  d_b1.upload(b1.data(), P_ho, ctx.stream());
  d_b2.upload(b2.data(), P_ho, ctx.stream());

  ferminet::opt::SecondOrderConfig sc;
  sc.slm = true;
  sc.slm_dim = 3;
  sc.slm_ess_min = 0.70;
  sc.slm_diag_shift = 0.1;
  GpuSecondOrderController<double> slm_ctrl(sc);
  slm_ctrl.initialize(1e-3, 1e-3);

  const auto slm_ok = slm_ctrl.run_slm_step(
      ctx, B_ho, P_ho, d_th0.data(), d_lp0.data(), d_e0.data(), nullptr,
      {d_b0.data(), d_b1.data(), d_b2.data()}, lp_fn, en_fn, {}, d_slm_delta.data());
  CHECK(slm_ok.k_eff == 3 && slm_ok.max_orth_err < 1e-10,
        "GPU SLM FD path must orthonormalize 3D HO basis accurately");
  CHECK(slm_ok.accepted, "GPU SLM must accept energy-lowering step on 1D quantum HO");
  if (slm_ok.accepted && slm_ok.winner_idx >= 0) {
    CHECK(slm_ok.cs.evals[static_cast<std::size_t>(slm_ok.winner_idx)].delta_E < -1e-3,
          "Accepted GPU SLM step must strictly lower correlated energy on 1D quantum HO");
  }

  sc.slm_ess_min = 0.99999999;
  GpuSecondOrderController<double> slm_strict(sc);
  slm_strict.initialize(1e-3, 1e-3);
  const auto slm_fb = slm_strict.run_slm_step(
      ctx, B_ho, P_ho, d_th0.data(), d_lp0.data(), d_e0.data(), nullptr,
      {d_b0.data(), d_b1.data(), d_b2.data()}, lp_fn, en_fn, {}, d_slm_delta.data());
  CHECK(!slm_fb.accepted && slm_fb.winner_idx == -1,
        "SLM must safely fall back when ESS < slm_ess_min");
  CHECK(slm_fb.new_a_diag > sc.slm_diag_shift,
        "SLM fallback must increase diagonal shift a_diag");
}

// -----------------------------------------------------------------------------
// Test 4: Exact velocity consistency on accept/reject & SPRING single-candidate parity
// -----------------------------------------------------------------------------
void test_velocity_consistency_and_parity(CudaContext& ctx) {
  std::printf("[test 4] SPRING velocity consistency on accept/reject + single-cand parity...\n");
  constexpr std::size_t B = 32;
  constexpr std::size_t P = 24;

  std::mt19937_64 rng(2026);
  std::normal_distribution<double> nd(0.0, 1.0);

  std::vector<double> h_params(P), h_O(B * P), h_eps(B);
  for (double& x : h_params) x = 0.2 * nd(rng);
  for (double& x : h_O) x = 0.5 * nd(rng);
  double eps_mean = 0.0;
  for (double& x : h_eps) { x = 0.3 * nd(rng); eps_mean += x; }
  eps_mean /= static_cast<double>(B);
  for (double& x : h_eps) x = (x - eps_mean) / std::sqrt(static_cast<double>(B));

  ferminet::opt::SpringConfig scfg;
  scfg.lr.rate = 0.05;
  scfg.damping.damping = 1.0e-2;
  scfg.norm_constraint = 1.0e-3;
  scfg.momentum.mu = 0.9;
  scfg.gram.mean_score_weight = 1.0;

  DeviceBuffer<double> d_p_ref, d_O_ref, d_eps;
  d_p_ref.upload(h_params.data(), P, ctx.stream());
  d_O_ref.upload(h_O.data(), B * P, ctx.stream());
  d_eps.upload(h_eps.data(), B, ctx.stream());

  GpuSpringOptimizer<double> opt_ref(scfg);
  opt_ref.init(ctx, P, d_p_ref.data());
  opt_ref.step_from_centered_energy_inplace(ctx, d_p_ref.data(), d_O_ref.matrix_view(B, P),
                                            d_eps.data(), -2.0, 0.1, nullptr);
  d_O_ref.upload(h_O.data(), B * P, ctx.stream());
  opt_ref.step_from_centered_energy_inplace(ctx, d_p_ref.data(), d_O_ref.matrix_view(B, P),
                                            d_eps.data(), -2.0, 0.1, nullptr);
  std::vector<double> p_ref_out(P);
  d_p_ref.download(p_ref_out.data(), P, ctx.stream());
  ctx.synchronize();
  const auto st_ref = opt_ref.download_state(ctx);

  DeviceBuffer<double> d_p_cand, d_O_cand, d_delta0, d_phi0;
  d_p_cand.upload(h_params.data(), P, ctx.stream());
  d_O_cand.upload(h_O.data(), B * P, ctx.stream());
  d_delta0.resize(P, false, ctx.stream());
  d_phi0.resize(P, false, ctx.stream());

  GpuSpringOptimizer<double> opt_cand(scfg);
  opt_cand.init(ctx, P, d_p_cand.data());
  opt_cand.step_from_centered_energy_inplace(ctx, d_p_cand.data(), d_O_cand.matrix_view(B, P),
                                             d_eps.data(), -2.0, 0.1, nullptr);
  const auto st_before_rej = opt_cand.download_state(ctx);
  std::vector<double> p_before_rej(P);
  d_p_cand.download(p_before_rej.data(), P, ctx.stream());
  ctx.synchronize();

  // Prepare candidate, then REJECT -> params, phi, and diag_fisher_ema must be unchanged!
  d_O_cand.upload(h_O.data(), B * P, ctx.stream());
  std::vector<SecondOrderCandidateSpec> specs = {
      SecondOrderCandidateSpec{scfg.damping.damping, scfg.norm_constraint, 1.0, true, true}};
  double* d_d_arr[1] = {d_delta0.data()};
  double* d_ph_arr[1] = {d_phi0.data()};
  opt_cand.prepare_and_generate_candidates_inplace(
      ctx, d_p_cand.data(), d_O_cand.matrix_view(B, P), d_eps.data(), -2.0, 0.1, nullptr,
      specs, d_d_arr, d_ph_arr);
  opt_cand.reject_step(ctx, /*rollback_ema=*/true, /*advance_step=*/false);

  const auto st_after_rej = opt_cand.download_state(ctx);
  std::vector<double> p_after_rej(P);
  d_p_cand.download(p_after_rej.data(), P, ctx.stream());
  ctx.synchronize();
  double max_rej_p_err = 0.0, max_rej_phi_err = 0.0, max_rej_ema_err = 0.0;
  for (std::size_t j = 0; j < P; ++j) {
    max_rej_p_err = std::max(max_rej_p_err, std::abs(p_after_rej[j] - p_before_rej[j]));
    max_rej_phi_err = std::max(max_rej_phi_err, std::abs(st_after_rej.phi[j] - st_before_rej.phi[j]));
    max_rej_ema_err = std::max(
        max_rej_ema_err,
        std::abs(st_after_rej.diag_fisher_ema[j] - st_before_rej.diag_fisher_ema[j]));
  }
  CHECK(max_rej_p_err == 0.0 && max_rej_phi_err == 0.0 && max_rej_ema_err == 0.0,
        "SPRING reject_step must preserve params, velocity phi, and EMA bit-for-bit");

  // Prepare & COMMIT matching candidate -> must match `step_from_centered_energy_inplace` to < 1e-11!
  d_O_cand.upload(h_O.data(), B * P, ctx.stream());
  opt_cand.prepare_and_generate_candidates_inplace(
      ctx, d_p_cand.data(), d_O_cand.matrix_view(B, P), d_eps.data(), -2.0, 0.1, nullptr,
      specs, d_d_arr, d_ph_arr);
  opt_cand.commit_candidate(ctx, d_p_cand.data(), d_delta0.data(), d_phi0.data());

  const auto st_after_acc = opt_cand.download_state(ctx);
  std::vector<double> p_after_acc(P);
  d_p_cand.download(p_after_acc.data(), P, ctx.stream());
  ctx.synchronize();
  double max_par_p = 0.0, max_par_phi = 0.0;
  for (std::size_t j = 0; j < P; ++j) {
    max_par_p = std::max(max_par_p, std::abs(p_after_acc[j] - p_ref_out[j]));
    max_par_phi = std::max(max_par_phi, std::abs(st_after_acc.phi[j] - st_ref.phi[j]));
  }
  CHECK(max_par_p < 1e-11 && max_par_phi < 1e-11,
        "SPRING candidate commit must match step_from_centered_energy_inplace to < 1e-11");

  // 4B. SPRING Nullspace Weight Decay (`weight_decay > 0`, exercises `d_vt_qwd_f64` arena lifetime
  //     across multiple candidates!) + velocity-cap check for `scale_mult = 2.0`:
  {
    ferminet::opt::SpringConfig wd_cfg = scfg;
    wd_cfg.weight_decay = 0.05;
    wd_cfg.weight_decay_mode = ferminet::opt::WeightDecayMode::Nullspace;
    ParamBlockMeta blk;
    blk.name = "mlp/0";
    blk.offset = 0;
    blk.size = P;
    blk.in_dim = 4;
    blk.out_dim = 6;
    blk.has_bias = false;
    blk.weight_decay = true;
    blk.kfac_type = ParamBlockType::DenseKronecker;
    blk.shape = {4, 6};
    std::vector<ParamBlockMeta> blocks = {blk};

    DeviceBuffer<double> dp_ref, dO_ref, dp_cand, dO_cand;
    dp_ref.upload(h_params.data(), P, ctx.stream());
    dO_ref.upload(h_O.data(), B * P, ctx.stream());
    dp_cand.upload(h_params.data(), P, ctx.stream());
    dO_cand.upload(h_O.data(), B * P, ctx.stream());

    GpuSpringOptimizer<double> wd_ref(wd_cfg, blocks);
    wd_ref.init(ctx, P, dp_ref.data());
    wd_ref.step_from_centered_energy_inplace(ctx, dp_ref.data(), dO_ref.matrix_view(B, P),
                                             d_eps.data(), -2.0, 0.1, nullptr);
    std::vector<double> p_wd_ref(P);
    dp_ref.download(p_wd_ref.data(), P, ctx.stream());
    ctx.synchronize();

    GpuSpringOptimizer<double> wd_cand(wd_cfg, blocks);
    wd_cand.init(ctx, P, dp_cand.data());
    DeviceBuffer<double> d_d0, d_d1, d_d2, d_ph0, d_ph1, d_ph2;
    d_d0.resize(P, false, ctx.stream());
    d_d1.resize(P, false, ctx.stream());
    d_d2.resize(P, false, ctx.stream());
    d_ph0.resize(P, false, ctx.stream());
    d_ph1.resize(P, false, ctx.stream());
    d_ph2.resize(P, false, ctx.stream());
    double* dd_arr[3] = {d_d0.data(), d_d1.data(), d_d2.data()};
    double* dp_arr[3] = {d_ph0.data(), d_ph1.data(), d_ph2.data()};
    // 3 candidates (index 1 matches exact ref; index 0 tests `scale_mult = 2.0` velocity cap!):
    std::vector<SecondOrderCandidateSpec> wd_specs = {
        SecondOrderCandidateSpec{wd_cfg.damping.damping, wd_cfg.norm_constraint, 2.0, true, true},
        SecondOrderCandidateSpec{wd_cfg.damping.damping, wd_cfg.norm_constraint, 1.0, true, true},
        SecondOrderCandidateSpec{wd_cfg.damping.damping * 4.0, wd_cfg.norm_constraint, 1.0, true, true},
    };
    const auto wd_out = wd_cand.prepare_and_generate_candidates_inplace(
        ctx, dp_cand.data(), dO_cand.matrix_view(B, P), d_eps.data(), -2.0, 0.1, nullptr,
        wd_specs, dd_arr, dp_arr);
    CHECK(wd_out[0].valid && wd_out[1].valid && wd_out[2].valid,
          "All 3 Nullspace WD SPRING candidates must be valid");
    wd_cand.commit_candidate(ctx, dp_cand.data(), d_d1.data(), d_ph1.data());

    std::vector<double> p_wd_cand(P), phi0_h(P), phi1_h(P);
    dp_cand.download(p_wd_cand.data(), P, ctx.stream());
    d_ph0.download(phi0_h.data(), P, ctx.stream());
    d_ph1.download(phi1_h.data(), P, ctx.stream());
    ctx.synchronize();

    double max_wd_err = 0.0;
    double n0_sq = 0.0, n1_sq = 0.0;
    for (std::size_t j = 0; j < P; ++j) {
      max_wd_err = std::max(max_wd_err, std::abs(p_wd_cand[j] - p_wd_ref[j]));
      n0_sq += phi0_h[j] * phi0_h[j];
      n1_sq += phi1_h[j] * phi1_h[j];
    }
    CHECK(max_wd_err < 1e-11,
          "SPRING Nullspace WD multi-candidate commit must match step_from_centered_energy_inplace to < 1e-11");
    // Velocity norm for scale_mult=2.0 must never exceed unscaled ||phi_new|| (bounded by phi_norm_sq):
    CHECK(n0_sq <= wd_out[0].stats.phi_norm_sq * (1.0 + 1e-12),
          "scale_mult=2.0 stored velocity must be capped at <= 1.0 * ||phi_new||");
    (void)n1_sq;
  }
}

// -----------------------------------------------------------------------------
// Test 5: End-to-end `GpuTrainer` smoke tests (SPRING + EK-SPRING, He / Be / H4)
// -----------------------------------------------------------------------------
ferminet::opt::FermiNetConfig make_tiny_smoke_cfg(const std::string& preset,
                                                  const std::string& opt_name,
                                                  std::size_t B) {
  auto cfg = (preset == "he") ? ferminet::opt::presets::make_atom("He")
           : (preset == "be") ? ferminet::opt::presets::make_atom("Be")
           : (preset == "h4") ? ferminet::opt::presets::make_h4()
                              : ferminet::opt::presets::make_by_name(preset);
  cfg.batch_size = B;
  cfg.network.network_type = "nodusformer";
  cfg.network.determinants = 4;
  cfg.network.nodusformer.num_layers = 2;
  cfg.network.nodusformer.embed_dim = 32;
  cfg.network.nodusformer.num_heads = 2;
  cfg.network.nodusformer.heads_dim = 16;
  cfg.network.nodusformer.qk_dim = 8;
  cfg.network.nodusformer.mlp_hidden_dims = {32};
  cfg.network.nodusformer.lowrank_rank = 8;
  cfg.network.nodusformer.use_neural_pair_jastrow = false;
  cfg.network.jastrow = "simple_ee";
  cfg.pretrain.method = "none";
  cfg.pretrain.iterations = 0;
  cfg.mcmc.burn_in = 10;
  cfg.mcmc.steps = 5;
  cfg.optim.optimizer = opt_name;
  cfg.optim.lr.rate = 0.05;
  cfg.optim.reset_if_nan = false;
  if (opt_name == "ekspring") {
    cfg.optim.ekspring.subsample_size = std::min<std::size_t>(B, 64);
    cfg.optim.ekspring.use_geodesic = false;
    cfg.optim.ekspring.cov_warmup_steps = 4;
    cfg.optim.ekspring.eig_update_every = 5;
  }
  cfg.sync_subconfigs();
  return cfg;
}

template <typename T>
void run_trainer_smoke(const char* label,
                       const ferminet::opt::FermiNetConfig& cfg,
                       int gpu_id,
                       int steps,
                       bool expect_cs,
                       bool expect_slm) {
  std::printf("[test 5] %s...\n", label);
  GpuTrainerOptions opts;
  opts.seed = 42;
  opts.device_id = gpu_id;
  opts.precision = std::is_same_v<T, double> ? CudaPrecision::kFp64 : CudaPrecision::kFp32;
  opts.verbose = false;
  opts.write_outputs = false;
  opts.workspace_bytes = 512ULL << 20;

  GpuTrainer<T> trainer(cfg, opts);
  trainer.initialize();
  trainer.burn_in(10);
  const auto hist = trainer.run(steps);

  CHECK(static_cast<int>(hist.size()) == steps, "Expected exact step count");
  bool all_finite = true;
  for (const auto& st : hist) {
    if (!st.finite || !std::isfinite(st.energy) || !std::isfinite(st.variance)) {
      all_finite = false;
      break;
    }
  }
  CHECK(all_finite, "All training steps must produce finite energy and variance");

  const double e_start = hist.front().energy;
  const double e_end = hist.back().energy;
  const auto* so = trainer.second_order_state();
  if (!expect_cs && !expect_slm) {
    CHECK(so == nullptr, "Disabled second_order must leave controller null (zero overhead)");
    std::printf("  -> E: %.5f -> %.5f Ha (baseline OK)\n", e_start, e_end);
  } else {
    CHECK(so != nullptr, "Enabled second_order must create controller");
    if (so != nullptr) {
      if (expect_cs) {
        CHECK(so->cs_steps > 0, "CS-LM-TR must execute on scheduled cadence");
        CHECK(std::isfinite(so->nc_dyn) && so->nc_dyn >= cfg.optim.second_order.cs_nc_min - 1e-12 &&
                  so->nc_dyn <= cfg.optim.second_order.cs_nc_max + 1e-12,
              "CS-LM-TR nc_dyn must stay in [cs_nc_min, cs_nc_max]");
        CHECK(std::isfinite(so->lambda_dyn) &&
                  so->lambda_dyn >= cfg.optim.second_order.cs_damping_min - 1e-12 &&
                  so->lambda_dyn <= cfg.optim.second_order.cs_damping_max + 1e-12,
              "CS-LM-TR lambda_dyn must stay in [cs_damping_min, cs_damping_max]");
      }
      if (expect_slm) {
        CHECK(so->slm_steps > 0, "SLM must execute on scheduled cadence");
        CHECK(std::isfinite(so->slm_a_diag) && so->slm_a_diag > 0.0,
              "SLM diagonal shift a_diag must remain finite positive");
      }
      std::printf("  -> E: %.5f -> %.5f Ha | cs=%lld (acc=%lld, rej=%lld, nc=%.2e, lam=%.2e) | "
                  "slm=%lld (acc=%lld, fb=%lld, a=%.2e, keff=%d)\n",
                  e_start, e_end,
                  static_cast<long long>(so->cs_steps), static_cast<long long>(so->cs_accepts),
                  static_cast<long long>(so->cs_rejects), so->nc_dyn, so->lambda_dyn,
                  static_cast<long long>(so->slm_steps), static_cast<long long>(so->slm_accepts),
                  static_cast<long long>(so->slm_fallbacks), so->slm_a_diag, so->last_slm_eff_dim);
    }
  }
}

void test_end_to_end_gpu_trainer(int gpu_id) {
  // 5A. Zero-regression disabled baseline:
  {
    auto cfg = make_tiny_smoke_cfg("he", "spring", 128);
    run_trainer_smoke<float>("He SPRING baseline (disabled)", cfg, gpu_id, 6, false, false);
  }
  // 5B. He SPRING + CS-LM-TR (FP32):
  {
    auto cfg = make_tiny_smoke_cfg("he", "spring", 128);
    cfg.optim.second_order.cs_tr = true;
    cfg.optim.second_order.cs_every = 2;
    cfg.optim.second_order.cs_ess_min = 0.70;
    run_trainer_smoke<float>("He SPRING + CS-LM-TR (FP32)", cfg, gpu_id, 10, true, false);
  }
  // 5C. He EK-SPRING + CS-LM-TR (FP32):
  {
    auto cfg = make_tiny_smoke_cfg("he", "ekspring", 128);
    cfg.optim.second_order.cs_tr = true;
    cfg.optim.second_order.cs_every = 2;
    cfg.optim.second_order.cs_ess_min = 0.70;
    run_trainer_smoke<float>("He EK-SPRING + CS-LM-TR (FP32)", cfg, gpu_id, 10, true, false);
  }
  // 5D. Be SPRING + SLM exact O_bar*V (FP64):
  {
    auto cfg = make_tiny_smoke_cfg("be", "spring", 128);
    cfg.optim.second_order.slm = true;
    cfg.optim.second_order.slm_every = 3;
    cfg.optim.second_order.slm_warmup_steps = 2;
    cfg.optim.second_order.slm_dim = 5;
    run_trainer_smoke<double>("Be SPRING + SLM exact O_bar (FP64)", cfg, gpu_id, 11, false, true);
  }
  // 5E. H4 EK-SPRING + combined CS-LM-TR + zero-VRAM FD SLM (FP32):
  {
    auto cfg = make_tiny_smoke_cfg("h4", "ekspring", 128);
    cfg.optim.second_order.cs_tr = true;
    cfg.optim.second_order.cs_every = 2;
    cfg.optim.second_order.slm = true;
    cfg.optim.second_order.slm_every = 4;
    cfg.optim.second_order.slm_warmup_steps = 2;
    cfg.optim.second_order.slm_dim = 5;
    run_trainer_smoke<float>("H4 EK-SPRING + CS-LM-TR + FD SLM (FP32)", cfg, gpu_id, 12, true,
                             true);
  }
  // 5F. Pretrained He 20-step convergence check (SPRING + CS-LM-TR + SLM, FP64):
  {
    auto cfg = make_tiny_smoke_cfg("he", "spring", 128);
    cfg.network.nodusformer.embed_dim = 64;
    cfg.network.nodusformer.mlp_hidden_dims = {64};
    cfg.pretrain.method = "hf";
    cfg.pretrain.iterations = 100;
    cfg.mcmc.burn_in = 50;
    cfg.optim.second_order.cs_tr = true;
    cfg.optim.second_order.cs_every = 3;
    cfg.optim.second_order.slm = true;
    cfg.optim.second_order.slm_every = 5;
    cfg.optim.second_order.slm_warmup_steps = 3;
    std::printf("[test 5] He pretrained SPRING + CS-LM-TR + SLM (FP64, 20 steps)...\n");
    GpuTrainerOptions opts;
    opts.seed = 42;
    opts.device_id = gpu_id;
    opts.precision = CudaPrecision::kFp64;
    opts.verbose = false;
    opts.write_outputs = false;
    opts.workspace_bytes = 512ULL << 20;
    GpuTrainer<double> tr(cfg, opts);
    tr.initialize();
    tr.pretrain(100);
    tr.burn_in(50);
    const auto hist = tr.run(20);
    const double e_first3 = (hist[0].energy + hist[1].energy + hist[2].energy) / 3.0;
    const double e_last3 = (hist[17].energy + hist[18].energy + hist[19].energy) / 3.0;
    const auto* so = tr.second_order_state();
    CHECK(so != nullptr && so->cs_steps > 0 && so->slm_steps > 0,
          "Pretrained He run must execute both CS-LM-TR and SLM steps");
    CHECK(e_last3 < -2.75 && e_last3 < e_first3 + 0.05,
          "Pretrained He SPRING + CS-LM-TR + SLM must reach low bound energy (< -2.75 Ha)");
    std::printf("  -> E(first3)=%.5f -> E(last3)=%.5f Ha | cs_acc=%lld/%lld slm_acc=%lld/%lld\n",
                e_first3, e_last3, static_cast<long long>(so->cs_accepts),
                static_cast<long long>(so->cs_steps), static_cast<long long>(so->slm_accepts),
                static_cast<long long>(so->slm_steps));
  }
  // 5G. He RES (CK-EKFAC) + combined CS-LM-TR + FD SLM (FP32) — verifies CK-EKFAC populates
  // non-zero Kronecker curvature inside prepare_and_generate_candidates even with skipped kfac_stats_:
  {
    auto cfg = make_tiny_smoke_cfg("he", "res", 128);
    cfg.optim.res.ck_ekfac = true;
    cfg.optim.res.subsample_size = 32;
    cfg.optim.res.ring_slots = 1;
    cfg.optim.res.rnc_order = 1;
    cfg.optim.res.cov_warmup_steps = 4;
    cfg.optim.res.eig_update_every = 3;
    cfg.optim.second_order.cs_tr = true;
    cfg.optim.second_order.cs_every = 1;
    cfg.optim.second_order.cs_ess_min = 0.70;
    cfg.optim.second_order.slm = true;
    cfg.optim.second_order.slm_every = 3;
    cfg.optim.second_order.slm_warmup_steps = 1;
    cfg.optim.second_order.slm_dim = 5;
    cfg.sync_subconfigs();
    std::printf("[test 5] He RES (CK-EKFAC) + CS-LM-TR + FD SLM (FP32)...\n");
    GpuTrainerOptions opts;
    opts.seed = 42;
    opts.device_id = gpu_id;
    opts.precision = CudaPrecision::kFp32;
    opts.verbose = false;
    opts.write_outputs = false;
    opts.workspace_bytes = 512ULL << 20;
    GpuTrainer<float> tr(cfg, opts);
    tr.initialize();
    tr.burn_in(10);
    const auto hist = tr.run(8);
    bool all_fin = (hist.size() == 8);
    for (const auto& s : hist) {
      if (!s.finite || !std::isfinite(s.energy) || !std::isfinite(s.variance)) all_fin = false;
    }
    const auto* so = tr.second_order_state();
    CHECK(all_fin, "RES (CK-EKFAC) + CS-LM-TR + SLM steps must all be finite");
    CHECK(so != nullptr && so->cs_steps > 0 && so->slm_steps > 0,
          "RES (CK-EKFAC) must execute both CS-LM-TR and SLM steps");
    const std::string tmp_dir = "/tmp/ferminet_test_res_so_ck";
    const std::string ckpt_path = tr.save_checkpoint(tmp_dir);
    const auto restored = ferminet::opt::load_checkpoint_npz(ckpt_path);
    const auto& payload = restored.payload;
    std::remove(ckpt_path.c_str());
    const auto it_kd = payload.opt_tensors.find("ekspring_kfac_diag");
    const auto it_ck = payload.opt_tensors.find("ekspring_ck_mode");
    double kd_sum = 0.0;
    if (it_kd != payload.opt_tensors.end()) {
      for (std::size_t i = 0; i < it_kd->second.size(); ++i) kd_sum += it_kd->second[i];
    }
    CHECK(it_ck != payload.opt_tensors.end() && it_ck->second.size() == 1 && it_ck->second[0] > 0.5,
          "RES + second_order checkpoint must persist ekspring_ck_mode == 1");
    CHECK(kd_sum > 1.0e-6,
          "RES + second_order (CK-EKFAC) must populate non-zero ekspring_kfac_diag");
    std::printf("  -> E: %.5f -> %.5f Ha | cs=%lld slm=%lld | kfac_diag_sum=%.3e OK\n",
                hist.front().energy, hist.back().energy,
                so ? static_cast<long long>(so->cs_steps) : 0LL,
                so ? static_cast<long long>(so->slm_steps) : 0LL, kd_sum);
  }

  // Regression: zero-weight walkers with non-finite energies must NOT trigger 0.0 * NaN poisoning
  // in `compute_correlated_stage2_host`, and NaN / zora_so configs must fail `validate()`.
  {
    const std::vector<double> E0 = {-2.9, -2.8, std::numeric_limits<double>::quiet_NaN(), -3.0};
    const std::vector<double> E1 = {-2.95, std::numeric_limits<double>::infinity(), -2.7, -3.05};
    const std::vector<double> p_base = {0.5, 0.25, 0.0, 0.25};
    const std::vector<double> w_cand = {0.5, 0.0, 0.25, 0.25};
    CorrelatedCandidateEval ev{};
    const bool ok = compute_correlated_stage2_host(
        4, E0.data(), E1.data(), p_base.data(), w_cand.data(), -0.05, 0.5, ev);
    CHECK(ok && ev.valid_stage2 && std::isfinite(ev.delta_E) && std::isfinite(ev.se),
          "compute_correlated_stage2_host avoids 0.0 * NaN/Inf poisoning on zero-weight walkers");

    auto bad_nan = ferminet::opt::presets::make_atom("He");
    bad_nan.optim.optimizer = "spring";
    bad_nan.optim.second_order.cs_tr = true;
    bad_nan.optim.second_order.cs_ucb_kappa = std::numeric_limits<double>::quiet_NaN();
    bool threw_nan = false;
    try { bad_nan.validate(); } catch (const std::invalid_argument&) { threw_nan = true; }
    CHECK(threw_nan, "validate() rejects NaN in optim.second_order");

    auto bad_zora_so = ferminet::opt::presets::make_atom("He");
    bad_zora_so.optim.optimizer = "spring";
    bad_zora_so.system.relativistic.hamiltonian = "zora_so";
    bad_zora_so.optim.second_order.cs_tr = true;
    bool threw_zso = false;
    try { bad_zora_so.validate(); } catch (const std::invalid_argument&) { threw_zso = true; }
    CHECK(threw_zso, "validate() rejects optim.second_order under zora_so spinor Hamiltonian");
  }
}

}  // namespace

int main() {
  try {
    if (ferminet::cuda::device_count() <= 0) {
      std::puts("SKIP: no CUDA GPU");
      return 0;
    }
    const int gpu_id = pick_gpu_id();
    test_config_roundtrip_and_validation();

    CudaContext ctx(gpu_id, 128ULL << 20);
    test_cs_lm_tr_math_and_adaptation(ctx);
    test_slm_math_and_gpu_step(ctx);
    test_velocity_consistency_and_parity(ctx);
    test_end_to_end_gpu_trainer(gpu_id);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "UNCAUGHT EXCEPTION: %s\n", e.what());
    return 1;
  }

  if (g_fail > 0) {
    std::fprintf(stderr, "test_cuda_second_order FAILED (%d errors)\n", g_fail);
    return 1;
  }
  std::printf("test_cuda_second_order PASSED\n");
  return 0;
}
