// Comprehensive CPU C++17 unit and end-to-end test suite for the Core-Hole Projector module:
//   Test 1: Analytical AO overlap matrix S (symmetry, normalization, numerical quadrature parity)
//   Test 2: Generalized Gauss-Laguerre quadrature (alpha = 2) polynomial moment exactness
//   Test 3: Octahedral (6-pt, l <= 3) and Icosahedral (12-pt, l <= 5) spherical design exactness
//   Test 4: LambdaSchedule (ramp, lam=0 clamp) and Horvitz-Thompson probs/weights (eps=0, 0.01, 1, Z=0)
//   Test 5: FermiNetConfig JSON/CLI round-trip, validation errors, and charged multi-atom init_electrons
//   Test 6: Analytic single-determinant exact N_L(R) & unbiasedness of quadrature/HT/importance/stratified
//   Test 7: CPU Trainer end-to-end (KFAC, SPRING, eval mode deterministic override, CSV schema, zero regression)

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

#include "ferminet/core/arena.hpp"
#include "ferminet/core/rng.hpp"
#include "ferminet/core/tensor.hpp"
#include "ferminet/ham/core_hole.hpp"
#include "ferminet/ham/gto.hpp"
#include "ferminet/ham/hf.hpp"
#include "ferminet/ham/scf.hpp"
#include "ferminet/net/ferminet.hpp"
#include "ferminet/opt/config.hpp"
#include "ferminet/train/trainer.hpp"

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

SystemSpec make_ne_cation() {
  SystemSpec s;
  s.atoms = {Atom("Ne", 10, {0.0, 0.0, 0.0})};
  s.nspins = {5, 4};
  return s;
}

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

SystemSpec make_n2_cation() {
  SystemSpec s;
  s.atoms = {
      Atom("N", 7, {0.0, 0.0, -1.037}),
      Atom("N", 7, {0.0, 0.0, 1.037}),
  };
  s.nspins = {7, 6};
  return s;
}

// =============================================================================
// Test 1: Analytical AO Overlap Matrix S & Orbital Norm
// =============================================================================
void test_ao_overlap() {
  std::printf("\n=== Test 1: Analytical AO Overlap Matrix S ===\n");
  const SystemSpec h2o = make_h2o_cation();
  const ham::AOBasis basis = ham::AOBasis::sto3g(h2o);
  const std::size_t nao = basis.num_ao();
  CHECK_TRUE(nao == 7);  // O: 1s, 2s, 2p(3); H: 1s, 1s

  const core::Tensor<double> S = ham::compute_ao_overlap(basis);
  CHECK_TRUE(S.dim(0) == nao && S.dim(1) == nao);

  // Symmetry and unit diagonal for normalized STO-3G AOs.
  double max_sym_err = 0.0;
  double max_diag_err = 0.0;
  for (std::size_t i = 0; i < nao; ++i) {
    max_diag_err = std::max(max_diag_err, std::abs(S(i, i) - 1.0));
    for (std::size_t j = 0; j < nao; ++j) {
      max_sym_err = std::max(max_sym_err, std::abs(S(i, j) - S(j, i)));
    }
  }
  CHECK_CLOSE(max_sym_err, 0.0, 1e-14, "S symmetry");
  CHECK_CLOSE(max_diag_err, 0.0, 1e-12, "S unit diagonal");

  // Orthogonal p orbitals on the same center have S(px, py) = 0, S(s, p) = 0.
  CHECK_CLOSE(S(0, 2), 0.0, 1e-14, "O 1s-2p overlap");
  CHECK_CLOSE(S(2, 3), 0.0, 1e-14, "O 2px-2py overlap");
  CHECK_CLOSE(S(2, 4), 0.0, 1e-14, "O 2px-2pz overlap");
  // Symmetry of two H atoms: S(O_1s, H1_1s) == S(O_1s, H2_1s).
  CHECK_CLOSE(S(0, 5), S(0, 6), 1e-14, "O-H1 vs O-H2 symmetry");
  CHECK_TRUE(S(1, 5) > 0.3 && S(1, 5) < 0.7);

  // Built-in STO-3G core orbital is normalized to 1 under S.
  const ham::CoreOrbitalSpec chi_ne = ham::build_sto3g_core_orbital(make_ne_cation(), 0, 1);
  const double norm_ne = ham::compute_orbital_norm(chi_ne.basis, chi_ne.coeff);
  CHECK_CLOSE(norm_ne, 1.0, 1e-12, "Ne STO-3G chi norm");
  const auto [mr, mr2] = chi_ne.compute_radial_moments();
  CHECK_TRUE(mr > 0.10 && mr < 0.22);  // ~ 1.5 / Z_eff ~ 0.155 Bohr for Ne 1s
  CHECK_TRUE(mr2 > mr * mr);

  const ham::CoreOrbitalSpec chi_h2o = ham::build_sto3g_core_orbital(h2o, 0, 1);
  CHECK_CLOSE(ham::compute_orbital_norm(chi_h2o.basis, chi_h2o.coeff), 1.0, 1e-12, "H2O O1s chi norm");

  std::printf("  [OK] H2O S(1s,1s)=%.12f, Ne <r>_1s=%.5f Bohr, norm=%.12f\n", S(0, 0), mr, norm_ne);
}

// =============================================================================
// Test 2: Generalized Gauss-Laguerre Quadrature (alpha = 2)
// =============================================================================
void test_gauss_laguerre() {
  std::printf("\n=== Test 2: Generalized Gauss-Laguerre Quadrature (alpha = 2) ===\n");
  for (int n : {1, 4, 8}) {
    std::vector<double> x, w;
    ham::gauss_laguerre_roots(n, 2.0, x, w);
    CHECK_TRUE(static_cast<int>(x.size()) == n && static_cast<int>(w.size()) == n);
    for (int i = 0; i < n; ++i) {
      CHECK_TRUE(x[static_cast<std::size_t>(i)] > 0.0);
      CHECK_TRUE(w[static_cast<std::size_t>(i)] > 0.0);
      if (i > 0) CHECK_TRUE(x[static_cast<std::size_t>(i)] > x[static_cast<std::size_t>(i - 1)]);
    }
    // Exact for polynomials of degree m <= 2n - 1: \int_0^\infty x^{2+m} e^{-x} dx = (m + 2)!
    double fact = 2.0;  // 2! for m = 0
    for (int m = 0; m <= 2 * n - 1; ++m) {
      if (m > 0) fact *= static_cast<double>(m + 2);
      double sum = 0.0;
      for (int i = 0; i < n; ++i) {
        sum += w[static_cast<std::size_t>(i)] * std::pow(x[static_cast<std::size_t>(i)], m);
      }
      CHECK_CLOSE(sum, fact, 1e-11, "Gauss-Laguerre moment");
    }
  }
  std::printf("  [OK] Gauss-Laguerre (alpha=2) exact through degree 2n-1 for n=1,4,8\n");
}

// =============================================================================
// Test 3: Spherical Design Exactness (6-pt Octahedral & 12-pt Icosahedral)
// =============================================================================
void test_spherical_designs() {
  std::printf("\n=== Test 3: Spherical Designs (6-pt & 12-pt) ===\n");
  auto eval_avg = [](const std::vector<double>& pts, auto fn) {
    const std::size_t n = pts.size() / 3;
    double acc = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
      acc += fn(pts[3 * i + 0], pts[3 * i + 1], pts[3 * i + 2]);
    }
    return acc / static_cast<double>(n);
  };

  std::vector<double> p6, p12;
  ham::spherical_design_points(6, p6);
  ham::spherical_design_points(12, p12);
  CHECK_TRUE(p6.size() == 18 && p12.size() == 36);

  // Unit sphere norm check
  for (std::size_t i = 0; i < 6; ++i) {
    const double r2 = p6[3 * i] * p6[3 * i] + p6[3 * i + 1] * p6[3 * i + 1] + p6[3 * i + 2] * p6[3 * i + 2];
    CHECK_CLOSE(r2, 1.0, 1e-14, "6-pt unit norm");
  }
  for (std::size_t i = 0; i < 12; ++i) {
    const double r2 = p12[3 * i] * p12[3 * i] + p12[3 * i + 1] * p12[3 * i + 1] + p12[3 * i + 2] * p12[3 * i + 2];
    CHECK_CLOSE(r2, 1.0, 1e-14, "12-pt unit norm");
  }

  // Exact sphere averages: <x^2>=1/3, <x^3>=0, <xy>=0, <x^4>=1/5, <x^2 y^2>=1/15, <x^5>=0
  CHECK_CLOSE(eval_avg(p6, [](double x, double, double) { return x * x; }), 1.0 / 3.0, 1e-14, "6-pt <x^2>");
  CHECK_CLOSE(eval_avg(p6, [](double x, double y, double z) { return x * y * z; }), 0.0, 1e-14, "6-pt <xyz>");
  CHECK_CLOSE(eval_avg(p6, [](double x, double, double) { return x * x * x; }), 0.0, 1e-14, "6-pt <x^3>");

  CHECK_CLOSE(eval_avg(p12, [](double x, double, double) { return x * x; }), 1.0 / 3.0, 1e-14, "12-pt <x^2>");
  CHECK_CLOSE(eval_avg(p12, [](double x, double, double) { return x * x * x * x; }), 1.0 / 5.0, 1e-14, "12-pt <x^4>");
  CHECK_CLOSE(eval_avg(p12, [](double x, double y, double) { return x * x * y * y; }), 1.0 / 15.0, 1e-14,
              "12-pt <x^2 y^2>");
  CHECK_CLOSE(eval_avg(p12, [](double x, double, double) { return std::pow(x, 5); }), 0.0, 1e-14, "12-pt <x^5>");
  std::printf("  [OK] 6-pt 3-design & 12-pt 5-design exact to < 1e-14\n");
}

// =============================================================================
// Test 4: LambdaSchedule & Horvitz-Thompson Probabilities / Weights
// =============================================================================
void test_schedule_and_ht() {
  std::printf("\n=== Test 4: LambdaSchedule & Horvitz-Thompson Weights ===\n");
  // Constant schedule
  ham::LambdaSchedule s_const(200.0, 0, 50.0);
  CHECK_TRUE(!s_const.dynamic());
  CHECK_CLOSE(s_const.value(0), 200.0, 1e-14, "const lam t=0");
  CHECK_CLOSE(s_const.value(500), 200.0, 1e-14, "const lam t=500");

  // Linear ramp
  ham::LambdaSchedule s_ramp(200.0, 100, 20.0);
  CHECK_TRUE(s_ramp.dynamic());
  CHECK_CLOSE(s_ramp.value(-5), 20.0, 1e-14, "ramp t<0");
  CHECK_CLOSE(s_ramp.value(0), 20.0, 1e-14, "ramp t=0");
  CHECK_CLOSE(s_ramp.value(50), 110.0, 1e-14, "ramp t=50");
  CHECK_CLOSE(s_ramp.value(100), 200.0, 1e-14, "ramp t=100");
  CHECK_CLOSE(s_ramp.value(999), 200.0, 1e-14, "ramp t>ramp_steps");

  // Zero-lambda clamp: collapse control run with lam=0 must stay strictly 0 even if lam_init>0!
  ham::LambdaSchedule s_zero(0.0, 500, 50.0);
  CHECK_CLOSE(s_zero.value(0), 0.0, 1e-15, "zero-lam clamp t=0");
  CHECK_CLOSE(s_zero.value(250), 0.0, 1e-15, "zero-lam clamp t=250");

  // Horvitz-Thompson exact expectation identity: sum_j p_j * w_j * I_j == sum_j chi_j * I_j
  const double chi[3] = {-2.5, 0.4, 0.0};
  const double I_val[3] = {1.3, -0.7, 4.2};
  const double exact_sum = chi[0] * I_val[0] + chi[1] * I_val[1] + chi[2] * I_val[2];
  for (double eps : {0.0, 0.01, 0.25, 1.0}) {
    double p[3] = {0.0, 0.0, 0.0};
    double z = 0.0;
    ham::ht_electron_probs(chi, 3, eps, p, z);
    CHECK_CLOSE(p[0] + p[1] + p[2], 1.0, 1e-14, "HT probs sum to 1");
    double exp_est = 0.0;
    for (int j = 0; j < 3; ++j) {
      const double w = ham::ht_electron_weight(chi, p, z, j, eps);
      exp_est += p[j] * w * I_val[j];
    }
    CHECK_CLOSE(exp_est, exact_sum, 1e-13, "HT unbiasedness identity");
  }
  // Z == 0 uniform fallback
  const double chi_zero[3] = {0.0, 0.0, 0.0};
  double p_z[3] = {0.0, 0.0, 0.0};
  double z0 = -1.0;
  ham::ht_electron_probs(chi_zero, 3, 0.0, p_z, z0);
  CHECK_CLOSE(z0, 0.0, 1e-15, "Z==0 sum");
  for (int j = 0; j < 3; ++j) {
    CHECK_CLOSE(p_z[j], 1.0 / 3.0, 1e-14, "Z==0 uniform prob");
    CHECK_CLOSE(ham::ht_electron_weight(chi_zero, p_z, z0, j, 0.0), 0.0, 1e-15, "Z==0 weight");
  }
  std::printf("  [OK] LambdaSchedule & HT probabilities/weights exact\n");
}

// =============================================================================
// Test 5: Config JSON/CLI Round-Trip, Validation, & Charged Multi-Atom init_electrons
// =============================================================================
void test_config_and_init_electrons() {
  std::printf("\n=== Test 5: Config JSON/CLI Round-Trip & Charged init_electrons ===\n");
  opt::FermiNetConfig cfg;
  const SystemSpec h2o = make_h2o_cation();
  cfg.system.molecule = h2o.atoms;
  cfg.system.electrons = h2o.nspins;
  cfg.apply_cli_override("optim.core_hole.enabled=true");
  cfg.apply_cli_override("optim.core_hole.atom=0");
  cfg.apply_cli_override("optim.core_hole.spin=1");
  cfg.apply_cli_override("optim.core_hole.lam=200.0");
  cfg.apply_cli_override("optim.core_hole.lam_init=20.0");
  cfg.apply_cli_override("optim.core_hole.ramp_steps=500");
  cfg.apply_cli_override("optim.core_hole.estimator=quadrature");
  cfg.apply_cli_override("optim.core_hole.num_electrons=3");
  cfg.apply_cli_override("optim.core_hole.num_radial=4");
  cfg.apply_cli_override("optim.core_hole.num_angular=6");
  cfg.apply_cli_override("optim.core_hole.sample_electrons=1");
  cfg.apply_cli_override("optim.core_hole.ht_eps=0.01");
  cfg.validate();

  const std::string json_str = cfg.to_json();
  const opt::FermiNetConfig cfg2 = opt::FermiNetConfig::from_json(json_str);
  cfg2.validate();
  CHECK_TRUE(cfg2.optim.core_hole.enabled == true);
  CHECK_TRUE(cfg2.optim.core_hole.atom == 0);
  CHECK_TRUE(cfg2.optim.core_hole.spin == 1);
  CHECK_CLOSE(cfg2.optim.core_hole.lam, 200.0, 1e-14, "JSON lam");
  CHECK_CLOSE(cfg2.optim.core_hole.lam_init, 20.0, 1e-14, "JSON lam_init");
  CHECK_TRUE(cfg2.optim.core_hole.ramp_steps == 500);
  CHECK_TRUE(cfg2.optim.core_hole.estimator == "quadrature");
  CHECK_TRUE(cfg2.optim.core_hole.num_angular == 6);
  CHECK_TRUE(cfg2.optim.core_hole.sample_electrons == 1);
  CHECK_CLOSE(cfg2.optim.core_hole.ht_eps, 0.01, 1e-14, "JSON ht_eps");

  // Invalid config rejections
  auto expect_invalid = [](opt::FermiNetConfig bad, const char* label) {
    bool threw = false;
    try {
      bad.validate();
    } catch (const std::exception&) {
      threw = true;
    }
    if (!threw) {
      std::fprintf(stderr, "[FAIL] Expected validate() to throw for: %s\n", label);
      ++g_failures;
    }
  };
  {
    auto b = cfg;
    b.optim.core_hole.num_angular = 8;
    expect_invalid(b, "num_angular=8");
  }
  {
    auto b = cfg;
    b.optim.core_hole.sample_electrons = 2;
    expect_invalid(b, "sample_electrons=2");
  }
  {
    auto b = cfg;
    b.optim.core_hole.ht_eps = -0.1;
    expect_invalid(b, "ht_eps=-0.1");
  }
  {
    auto b = cfg;
    b.optim.core_hole.lam = -5.0;
    expect_invalid(b, "lam=-5");
  }
  {
    auto b = cfg;
    b.system.states = 2;
    expect_invalid(b, "states=2 with core_hole");
  }

  // Charged multi-atom init_electrons: N2+ (nuclei at z = +-1.037) should place electrons around +-1.037,
  // NOT around the origin (0, 0, 0).
  const SystemSpec n2p = make_n2_cation();
  core::PCG64 rng(12345);
  const core::Tensor<double> pos = opt::init_electrons(n2p, 64, 0.1, rng);
  double mean_abs_z = 0.0;
  for (std::size_t b = 0; b < 64; ++b) {
    for (std::size_t e = 0; e < n2p.num_electrons(); ++e) {
      mean_abs_z += std::abs(pos(b, 3 * e + 2));
    }
  }
  mean_abs_z /= static_cast<double>(64 * n2p.num_electrons());
  CHECK_TRUE(mean_abs_z > 0.85 && mean_abs_z < 1.25);
  std::printf("  [OK] Config JSON/CLI round-trip, validation, and N2+ init_electrons (mean|z|=%.3f Bohr)\n", mean_abs_z);
}

// =============================================================================
// Test 6: T1 Analytic Single-Determinant Exact N_L & T2 Estimator Unbiasedness
// =============================================================================
void test_analytic_determinant_and_estimators() {
  std::printf("\n=== Test 6: Single-Determinant Exact N_L & Estimator Unbiasedness ===\n");
  // Build Ne neutral STO-3G UHF orbitals (5 alpha, 5 beta -> 5 MOs on 5 AOs: 1s, 2s, 2px, 2py, 2pz).
  SystemSpec ne_neutral;
  ne_neutral.atoms = {Atom("Ne", 10, {0.0, 0.0, 0.0})};
  ne_neutral.nspins = {5, 5};
  const ham::AOBasis basis = ham::AOBasis::sto3g(ne_neutral);
  ham::HartreeFockOptions hf_opts;
  hf_opts.restricted = false;
  const ham::HartreeFockResult hf = ham::run_hartree_fock_sto3g(ne_neutral, hf_opts);
  CHECK_TRUE(hf.converged);
  const std::size_t nao = basis.num_ao();
  CHECK_TRUE(nao == 5);

  // Target chi = 1s orbital (column 0 of beta MOs).
  ham::CoreOrbitalSpec chi;
  chi.basis = basis;
  chi.atom_index = 0;
  chi.center = {0.0, 0.0, 0.0};
  chi.coeff.resize(nao);
  for (std::size_t mu = 0; mu < nao; ++mu) chi.coeff[mu] = hf.spec.mo_coeff_beta(mu, 0);
  CHECK_CLOSE(ham::compute_orbital_norm(basis, chi.coeff), 1.0, 1e-12, "chi norm");

  // Construct three 9-electron Ne+ determinants (5 alpha, 4 beta):
  //   (a) det_occ:  beta occupies [1s, 2s, 2px, 2py] -> <N_chi> == 1.0 identically at EVERY R!
  //   (b) det_hole: beta occupies [2s, 2px, 2py, 2pz] -> <N_chi> == 0.0 identically at EVERY R!
  //   (c) det_mix:  beta occupies [c*1s + s*2pz, 2s, 2px, 2py] (theta=0.7) -> nontrivial exact N_L(R)!
  const SystemSpec ne_cat = make_ne_cation();
  auto make_det_scf = [&](const std::vector<std::vector<double>>& beta_cols) {
    ham::ScfSpec spec;
    spec.system = ne_cat;
    spec.basis = basis;
    spec.restricted = false;
    spec.mo_coeff_alpha = hf.spec.mo_coeff_alpha;  // 5x5, first 5 occupied
    spec.mo_coeff_beta.resize({nao, 4}, true);
    for (std::size_t col = 0; col < 4; ++col) {
      for (std::size_t mu = 0; mu < nao; ++mu) {
        spec.mo_coeff_beta(mu, col) = beta_cols[col][mu];
      }
    }
    return spec;
  };
  auto get_col = [&](std::size_t col) {
    std::vector<double> v(nao);
    for (std::size_t mu = 0; mu < nao; ++mu) v[mu] = hf.spec.mo_coeff_beta(mu, col);
    return v;
  };

  const auto c0 = get_col(0);  // 1s
  const auto c1 = get_col(1);  // 2s
  const auto c2 = get_col(2);  // 2px
  const auto c3 = get_col(3);  // 2py
  const auto c4 = get_col(4);  // 2pz
  std::vector<double> c_mix(nao);
  const double cs = std::cos(0.7), sn = std::sin(0.7);
  for (std::size_t mu = 0; mu < nao; ++mu) c_mix[mu] = cs * c0[mu] + sn * c4[mu];

  const ham::ScfWavefunction wf_occ(make_det_scf({c0, c1, c2, c3}));
  const ham::ScfWavefunction wf_hole(make_det_scf({c1, c2, c3, c4}));
  const ham::ScfWavefunction wf_mix(make_det_scf({c_mix, c1, c2, c3}));

  // Draw 8 test walkers (spread across core + valence distances)
  core::PCG64 rng(777);
  const std::size_t B = 8;
  const core::Tensor<double> R_batch = opt::init_electrons(ne_cat, B, 0.35, rng);

  // T1: Exact analytical N_L(R)
  std::vector<double> exact_mix(B, 0.0);
  for (std::size_t b = 0; b < B; ++b) {
    const core::ConstMatrixView R(R_batch.data() + b * ne_cat.coord_dim(), ne_cat.num_electrons(), 3);
    CHECK_CLOSE(ham::eval_determinant_exact_n_local(wf_occ.spec(), chi, R, 1), 1.0, 1e-11, "det_occ exact N_L == 1");
    CHECK_CLOSE(ham::eval_determinant_exact_n_local(wf_hole.spec(), chi, R, 1), 0.0, 1e-11, "det_hole exact N_L == 0");
    exact_mix[b] = ham::eval_determinant_exact_n_local(wf_mix.spec(), chi, R, 1);
    CHECK_TRUE(std::isfinite(exact_mix[b]));
  }

  // T2: Quadrature (4x12, k=4 all beta electrons) matches exact N_L closely (small radial discretization only)
  {
    ham::CoreHoleOptions opts;
    opts.hole_spin = 1;
    opts.num_electrons = 4;
    opts.estimator = ham::CoreHoleEstimatorKind::kQuadrature;
    opts.num_radial = 8;
    opts.num_angular = 12;
    opts.sample_electrons = 0;
    ham::CoreHoleProjector proj(ne_cat, chi, opts);

    std::vector<double> n_occ(B), n_hole(B), n_mix(B);
    proj.eval_batch(wf_occ, R_batch.matrix_view(), 11, 0, n_occ.data());
    proj.eval_batch(wf_hole, R_batch.matrix_view(), 11, 0, n_hole.data());
    proj.eval_batch(wf_mix, R_batch.matrix_view(), 11, 0, n_mix.data());
    for (std::size_t b = 0; b < B; ++b) {
      CHECK_CLOSE(n_occ[b], 1.0, 2e-2, "quad 8x12 det_occ");
      CHECK_CLOSE(n_hole[b], 0.0, 2e-2, "quad 8x12 det_hole");
      CHECK_CLOSE(n_mix[b], exact_mix[b], 3e-2, "quad 8x12 det_mix");
    }
  }

  // T2b: Unbiasedness of HT 4x6, importance (antithetic), and stratified vs exact N_L(R) on a single walker!
  // Average over M_trials independent seeds and check |mean - exact| < 4 * SE.
  const core::ConstMatrixView R0(R_batch.data(), ne_cat.num_electrons(), 3);
  const double target_n = exact_mix[0];
  core::Arena arena(1 << 20);

  // HT 4x6 (k=4, sample_electrons=1) vs deterministic 4x6 (k=4, sample_electrons=0) averaged over 256 seeds:
  {
    ham::CoreHoleOptions opt_det;
    opt_det.hole_spin = 1;
    opt_det.num_electrons = 4;
    opt_det.estimator = ham::CoreHoleEstimatorKind::kQuadrature;
    opt_det.num_radial = 4;
    opt_det.num_angular = 6;
    opt_det.sample_electrons = 0;

    ham::CoreHoleOptions opt_ht = opt_det;
    opt_ht.sample_electrons = 1;
    opt_ht.ht_eps = 0.01;

    ham::CoreHoleProjector p_det(ne_cat, chi, opt_det);
    ham::CoreHoleProjector p_ht(ne_cat, chi, opt_ht);

    constexpr int kTrials = 256;
    double mean_det = 0.0, mean_ht = 0.0, m2_ht = 0.0;
    for (int t = 0; t < kTrials; ++t) {
      core::PCG64 r1(1000 + static_cast<std::uint64_t>(t));
      core::PCG64 r2(2000 + static_cast<std::uint64_t>(t));
      mean_det += p_det.eval_walker(wf_mix, R0, r1, arena).n_local.real();
      const double v = p_ht.eval_walker(wf_mix, R0, r2, arena).n_local.real();
      const double d = v - mean_ht;
      mean_ht += d / static_cast<double>(t + 1);
      m2_ht += d * (v - mean_ht);
    }
    mean_det /= static_cast<double>(kTrials);
    const double se_ht = std::sqrt((m2_ht / static_cast<double>(kTrials - 1)) / static_cast<double>(kTrials));
    CHECK_TRUE(std::abs(mean_ht - mean_det) < std::max(4.0 * se_ht, 1e-3));
    std::printf("  [OK] HT 4x6 mean=%.5f (SE=%.5f) vs det 4x6=%.5f (exact=%.5f)\n",
                mean_ht, se_ht, mean_det, target_n);
  }

  // Importance (antithetic, M=16) and Stratified (4x6) are strictly unbiased for exact N_L(R)!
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
    ham::CoreHoleProjector proj(ne_cat, chi, opts);

    constexpr int kTrials = 256;
    double mean = 0.0, m2 = 0.0;
    for (int t = 0; t < kTrials; ++t) {
      core::PCG64 r(5000 + static_cast<std::uint64_t>(t));
      const double v = proj.eval_walker(wf_mix, R0, r, arena).n_local.real();
      const double d = v - mean;
      mean += d / static_cast<double>(t + 1);
      m2 += d * (v - mean);
    }
    const double se = std::sqrt((m2 / static_cast<double>(kTrials - 1)) / static_cast<double>(kTrials));
    CHECK_TRUE(std::abs(mean - target_n) < std::max(4.0 * se, 1e-3));
    std::printf("  [OK] %s unbiased mean=%.5f (SE=%.5f) vs exact=%.5f\n",
                ham::core_hole_estimator_name(kind), mean, se, target_n);
  }
}

// =============================================================================
// Test 7: CPU Trainer End-to-End & Zero-Regression Check
// =============================================================================
void test_cpu_trainer_e2e() {
  std::printf("\n=== Test 7: CPU Trainer E2E & Zero-Regression Check ===\n");
  const std::filesystem::path tmp_dir =
      std::filesystem::temp_directory_path() / "nodusformer_test_core_hole_cpu";
  std::filesystem::remove_all(tmp_dir);
  std::filesystem::create_directories(tmp_dir);

  auto make_base_cfg = [&](const std::string& opt_name, bool ch_enabled, const std::string& sub) {
    opt::FermiNetConfig cfg;
    const SystemSpec ne = make_ne_cation();
    cfg.system.molecule = ne.atoms;
    cfg.system.electrons = ne.nspins;
    cfg.batch_size = 8;
    cfg.network.network_type = "ferminet";
    cfg.network.determinants = 2;
    cfg.network.ferminet.hidden_dims = {{16, 4}};
    cfg.optim.optimizer = opt_name;
    cfg.optim.iterations = 3;
    cfg.optim.lr.rate = 0.01;
    cfg.pretrain.iterations = 0;
    cfg.mcmc.burn_in = 1;
    cfg.mcmc.steps = 2;
    cfg.log.save_path = (tmp_dir / sub).string();
    cfg.log.save_frequency = 0;
    cfg.log.stats_frequency = 1;
    cfg.optim.core_hole.enabled = ch_enabled;
    cfg.optim.core_hole.basis = "sto-3g";
    cfg.optim.core_hole.atom = 0;
    cfg.optim.core_hole.spin = 1;
    cfg.optim.core_hole.lam = 50.0;
    cfg.optim.core_hole.lam_init = 10.0;
    cfg.optim.core_hole.ramp_steps = 4;
    cfg.optim.core_hole.estimator = "quadrature";
    cfg.optim.core_hole.num_electrons = 3;
    cfg.optim.core_hole.num_radial = 4;
    cfg.optim.core_hole.num_angular = 6;
    cfg.optim.core_hole.sample_electrons = 1;
    cfg.sync_subconfigs();
    return cfg;
  };

  // (a) Core-hole enabled with SPRING (fused_spring_update path!) + standalone STO-3G auto-build
  {
    auto cfg = make_base_cfg("spring", true, "spring_ch");
    train::TrainerOptions topts;
    topts.seed = 42;
    topts.verbose = false;
    topts.write_outputs = true;
    train::Trainer tr(cfg, topts);
    tr.initialize();
    CHECK_TRUE(tr.has_core_hole());
    tr.burn_in(1);
    const auto hist = tr.run(3);
    CHECK_TRUE(hist.size() == 3);
    // Check ramp schedule: t=0 -> 10, t=1 -> 20, t=2 -> 30
    CHECK_CLOSE(hist[0].core_hole_lam, 10.0, 1e-12, "SPRING ramp t=0");
    CHECK_CLOSE(hist[1].core_hole_lam, 20.0, 1e-12, "SPRING ramp t=1");
    CHECK_CLOSE(hist[2].core_hole_lam, 30.0, 1e-12, "SPRING ramp t=2");
    for (const auto& s : hist) {
      CHECK_TRUE(s.has_core_hole);
      CHECK_TRUE(std::isfinite(s.energy) && std::isfinite(s.core_hole_e_h) && std::isfinite(s.core_hole_n_chi));
      CHECK_CLOSE(s.energy, s.core_hole_e_h + s.core_hole_lam * s.core_hole_n_chi, 1e-10,
                  "SPRING energy == e_h + lam * n_chi");
    }
    const auto eval_sum = tr.evaluate_core_hole();
    CHECK_TRUE(std::isfinite(eval_sum.e_h) && std::isfinite(eval_sum.n_chi));

    // Verify CSV header contains core-hole columns
    std::ifstream f(tmp_dir / "spring_ch" / "train_stats.csv");
    std::string header;
    std::getline(f, header);
    CHECK_TRUE(header.find(",e_h,n_chi,var_e_h,var_lam_n,max_chi_excl,lam") != std::string::npos);
  }

  // (b) Core-hole enabled with KFAC
  {
    auto cfg = make_base_cfg("kfac", true, "kfac_ch");
    train::TrainerOptions topts;
    topts.seed = 99;
    topts.verbose = false;
    topts.write_outputs = false;
    train::Trainer tr(cfg, topts);
    const auto s = tr.step();
    CHECK_TRUE(s.has_core_hole);
    CHECK_CLOSE(s.energy, s.core_hole_e_h + s.core_hole_lam * s.core_hole_n_chi, 1e-10,
                "KFAC energy == e_h + lam * n_chi");
  }

  // (c) Inference mode (optimizer="none"): ramp_steps auto-forced to 0 -> lam == final lam (50.0) at t=0
  {
    auto cfg = make_base_cfg("none", true, "eval_ch");
    train::TrainerOptions topts;
    topts.seed = 7;
    topts.verbose = false;
    topts.write_outputs = false;
    train::Trainer tr(cfg, topts);
    const auto s = tr.step();
    CHECK_TRUE(s.has_core_hole);
    CHECK_CLOSE(s.core_hole_lam, 50.0, 1e-12, "eval mode forces ramp_steps=0");
  }

  // (d) Zero-regression check: enabled=false -> no core-hole columns in CSV
  {
    auto cfg = make_base_cfg("adam", false, "disabled_ch");
    train::TrainerOptions topts;
    topts.seed = 11;
    topts.verbose = false;
    topts.write_outputs = true;
    train::Trainer tr(cfg, topts);
    tr.initialize();
    CHECK_TRUE(!tr.has_core_hole());
    const auto s = tr.step();
    CHECK_TRUE(!s.has_core_hole);
    std::ifstream f(tmp_dir / "disabled_ch" / "train_stats.csv");
    std::string header;
    std::getline(f, header);
    CHECK_TRUE(header.find("n_chi") == std::string::npos);
  }

  std::filesystem::remove_all(tmp_dir);
  std::printf("  [OK] CPU Trainer SPRING/KFAC/eval/disabled all passed\n");
}

}  // namespace

int main() {
  test_ao_overlap();
  test_gauss_laguerre();
  test_spherical_designs();
  test_schedule_and_ht();
  test_config_and_init_electrons();
  test_analytic_determinant_and_estimators();
  test_cpu_trainer_e2e();

  if (g_failures > 0) {
    std::fprintf(stderr, "\n[FAILED] test_core_hole finished with %d failure(s).\n", g_failures);
    return 1;
  }
  std::printf("\n[PASS] All CPU core-hole tests passed!\n");
  return 0;
}
