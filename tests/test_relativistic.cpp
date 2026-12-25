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
#include <stdexcept>
#include <string>
#include <utility>
#include <unordered_map>
#include <vector>

#include "ferminet/core/arena.hpp"
#include "ferminet/core/parallel.hpp"
#include "ferminet/core/rng.hpp"
#include "ferminet/core/tensor.hpp"
#include "ferminet/ham/hamiltonian.hpp"
#include "ferminet/ham/relativistic.hpp"
#include "ferminet/net/ferminet.hpp"
#include "ferminet/net/jastrow.hpp"
#include "ferminet/net/psiformer.hpp"
#include "ferminet/net/spinor.hpp"
#include "ferminet/opt/config.hpp"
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

// Analytic 1e hydrogenic 2p_z wavefunction for scalar l=1 singularity cancellation check:
class AnalyticHydrogenic2p final : public Wavefunction {
 public:
  explicit AnalyticHydrogenic2p(const SystemSpec& sys, double z) : sys_(sys), beta_(0.5 * z) {}
  const SystemSpec& system() const noexcept override { return sys_; }
  std::size_t num_params() const noexcept override { return 0; }
  const std::vector<ParamBlockMeta>& param_blocks() const noexcept override { return empty_; }
  void get_params(double*) const override {}
  void set_params(const double*) override {}

  PsiVal eval_log_psi(ConstMatrixView R, Arena&) const override {
    const double x = R(0, 0), y = R(0, 1), z = R(0, 2);
    const double r = std::sqrt(x * x + y * y + z * z);
    if (z == 0.0) return PsiVal{0.0, -std::numeric_limits<double>::infinity(), false};
    return PsiVal{z > 0.0 ? 1.0 : -1.0, std::log(std::abs(z)) - beta_ * r, false};
  }

  JetEvalResult eval_jet(ConstMatrixView R,
                         double* grad_out,
                         double*,
                         Arena& a,
                         const double* metric_chol_LT = nullptr) const override {
    const double x = R(0, 0), y = R(0, 1), z = R(0, 2);
    const double r2 = std::max(x * x + y * y + z * z, 1e-300);
    const double r = std::sqrt(r2);
    const PsiVal pv = eval_log_psi(R, a);
    // f = ln|z| - beta * r:
    // grad f = (0, 0, 1/z) - beta * (x, y, z) / r
    const double gx = -beta_ * x / r;
    const double gy = -beta_ * y / r;
    const double gz = 1.0 / z - beta_ * z / r;
    // Hessian of f: H_ab = -delta_{a,2} delta_{b,2} / z^2 - beta * (delta_ab / r - r_a r_b / r^3)
    double H[9]{};
    const double rv[3] = {x, y, z};
    for (int i = 0; i < 3; ++i) {
      for (int j = 0; j < 3; ++j) {
        H[3 * i + j] = -beta_ * (((i == j) ? 1.0 : 0.0) / r - rv[i] * rv[j] / (r2 * r));
      }
    }
    H[8] -= 1.0 / (z * z);

    double lap = 0.0;
    if (metric_chol_LT == nullptr) {
      if (grad_out) {
        grad_out[0] = gx;
        grad_out[1] = gy;
        grad_out[2] = gz;
      }
      lap = H[0] + H[4] + H[8];
    } else {
      const double* L = metric_chol_LT;
      if (grad_out) {
        grad_out[0] = L[0] * gx + L[3] * gy + L[6] * gz;
        grad_out[1] = L[1] * gx + L[4] * gy + L[7] * gz;
        grad_out[2] = L[2] * gx + L[5] * gy + L[8] * gz;
      }
      for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
          const double mij = L[3 * i + 0] * L[3 * j + 0] +
                             L[3 * i + 1] * L[3 * j + 1] +
                             L[3 * i + 2] * L[3 * j + 2];
          lap += mij * H[3 * i + j];
        }
      }
    }
    return JetEvalResult{pv, lap, 0.0};
  }

  PsiVal eval_param_grad(ConstMatrixView R, double*, double*, Arena& a, KfacBlockAccumulator*) const override {
    return eval_log_psi(R, a);
  }

 private:
  SystemSpec sys_;
  double beta_ = 1.0;
  std::vector<ParamBlockMeta> empty_;
};

// =============================================================================
// 1. Analytic Dirac/ZORA Energies, 92-Element Yukawa Table, & Scaled ZORA
// =============================================================================
void test_analytic_and_zora_potentials() {
  std::printf("=== 1. Testing Analytic Dirac/ZORA Energies, Yukawa Table & ZoraEvaluator ===\n");
  constexpr double c = ham::kSpeedOfLight;

  for (double z : {1.0, 10.0, 50.0, 80.0}) {
    for (auto [n, kap] : std::vector<std::pair<int, int>>{{1, -1}, {2, -1}, {2, 1}, {2, -2}}) {
      const double e_dirac = ham::exact_dirac_1e_energy(z, n, kap, c);
      const double e_zora = ham::exact_zora_1e_energy(z, n, kap, c);
      CHECK_TRUE(e_dirac < 0.0 && e_zora < e_dirac);
      // Exact 1e Scaled ZORA identity: E_Dirac == E_ZORA / (1 - E_ZORA / (2 c^2))?
      // Recall E_ZORA = E_Dirac / (1 + E_Dirac / (2 c^2)), and for exact ZORA 1e eigenstate,
      // 1 + <D> = 1 / (1 + E_Dirac / (2 c^2)), so E_ZORA / (1 + <D>) == E_Dirac!
      const double one_plus_d = 1.0 / (1.0 + e_dirac / (2.0 * c * c));
      CHECK_CLOSE(e_zora / one_plus_d, e_dirac, 1e-13, "Exact 1e Scaled-ZORA == Dirac");
    }
    // 2p_{1/2} (kap = +1) vs 2p_{3/2} (kap = -2): fine-structure splitting > 0!
    const double e_2p12 = ham::exact_zora_1e_energy(z, 2, 1, c);
    const double e_2p32 = ham::exact_zora_1e_energy(z, 2, -2, c);
    CHECK_TRUE(e_2p12 < e_2p32);
  }

  // Verify all Z = 1..92 Salvat 3-Yukawa entries + Moliere fallback Z = 95:
  for (int z = 1; z <= 95; ++z) {
    const auto y = ham::lookup_atomic_yukawa_params(static_cast<double>(z));
    const double sum_a = y.amps[0] + y.amps[1] + y.amps[2];
    CHECK_CLOSE(sum_a, 1.0, 1e-6, "Yukawa amplitude normalization");
    CHECK_TRUE(y.alphas[0] >= 0.0 && y.alphas[1] >= 0.0 && y.alphas[2] >= 0.0);
  }

  // MAPA core gauge invariance: distant Ar atom at 30 Bohr leaves He core K(r) invariant (< 1e-12)!
  {
    SystemSpec he_alone;
    he_alone.atoms = {Atom("He", 2, {0.0, 0.0, 0.0})};
    he_alone.nspins = {1, 0};

    SystemSpec he_ar = he_alone;
    he_ar.atoms.push_back(Atom("Ar", 18, {0.0, 0.0, 30.0}));

    ham::ZoraOptions opts_mapa;
    opts_mapa.potential = ham::ZoraPotentialKind::kAtomicMapa;
    ham::ZoraEvaluator z_he(he_alone, opts_mapa);
    ham::ZoraEvaluator z_hear(he_ar, opts_mapa);

    ham::ZoraOptions opts_nuc;
    opts_nuc.potential = ham::ZoraPotentialKind::kNuclear;
    ham::ZoraEvaluator z_he_nuc(he_alone, opts_nuc);
    ham::ZoraEvaluator z_hear_nuc(he_ar, opts_nuc);

    const double pt[3] = {0.05, -0.03, 0.04};
    ConstMatrixView R(pt, 1, 3);
    double k_he = 0.0, k_hear = 0.0, gk_he[3]{}, gk_hear[3]{};
    z_he.eval_k_and_grad(R, &k_he, gk_he);
    z_hear.eval_k_and_grad(R, &k_hear, gk_hear);
    CHECK_CLOSE(k_hear, k_he, 1e-12, "MAPA core K(r) gauge invariance with distant Ar");

    double k_he_n = 0.0, k_hear_n = 0.0;
    z_he_nuc.eval_k_and_grad(R, &k_he_n, nullptr);
    z_hear_nuc.eval_k_and_grad(R, &k_hear_n, nullptr);
    CHECK_TRUE(std::abs(k_hear_n - k_he_n) > 1e-6);  // bare Coulomb leaks!
  }

  // Finite-difference gradient check on `eval_k_and_grad` across all 4 ZORA potentials + SNSO check:
  {
    SystemSpec mol;
    mol.atoms = {Atom("Ne", 10, {0.0, 0.0, 0.0}), Atom("F", 9, {0.4, -0.3, 2.2})};
    mol.nspins = {2, 1};
    const double pts[9] = {0.18, -0.22, 0.31, -0.45, 0.52, 1.85, 0.70, 0.15, -0.40};
    ConstMatrixView R(pts, 3, 3);

    for (auto pkind : {ham::ZoraPotentialKind::kNuclear,
                       ham::ZoraPotentialKind::kScreened,
                       ham::ZoraPotentialKind::kAtomicMapa,
                       ham::ZoraPotentialKind::kAtomicSapa}) {
      ham::ZoraOptions zo;
      zo.potential = pkind;
      ham::ZoraEvaluator ze(mol, zo);
      double k0[3]{}, gk[9]{};
      ze.eval_k_and_grad(R, k0, gk);
      constexpr double h = 1e-6;
      for (int c = 0; c < 9; ++c) {
        double rp[9], rm[9], kp[3], km[3];
        std::memcpy(rp, pts, sizeof(pts));
        std::memcpy(rm, pts, sizeof(pts));
        rp[c] += h;
        rm[c] -= h;
        ze.eval_k_and_grad(ConstMatrixView(rp, 3, 3), kp, nullptr);
        ze.eval_k_and_grad(ConstMatrixView(rm, 3, 3), km, nullptr);
        const double fd = (kp[c / 3] - km[c / 3]) / (2.0 * h);
        CHECK_CLOSE(gk[c], fd, 1e-8, "ZoraEvaluator grad K vs FD");
      }
    }

    // Boettger SNSO: r -> 0 preserves exact Thomson limit, outer r scales by (1 - 2.34/18) on Ar:
    SystemSpec ar;
    ar.atoms = {Atom("Ar", 18, {0.0, 0.0, 0.0})};
    ar.nspins = {1, 0};
    ham::ZoraOptions zo_none, zo_snso;
    zo_none.spin_orbit = true;
    zo_snso.spin_orbit = true;
    zo_snso.so_screening = ham::SoScreeningKind::kBoettger;
    ham::ZoraEvaluator z_none(ar, zo_none), z_snso(ar, zo_snso);

    const double r_near[3] = {1e-6, 0.0, 0.0};
    const double r_far[3] = {0.35, 0.0, 0.0};
    double wn[3]{}, ws[3]{};
    z_none.eval_spin_orbit_field(ConstMatrixView(r_near, 1, 3), wn);
    z_snso.eval_spin_orbit_field(ConstMatrixView(r_near, 1, 3), ws);
    CHECK_CLOSE(ws[0], wn[0], 1e-4, "Boettger SNSO r->0 Thomson limit");

    z_none.eval_spin_orbit_field(ConstMatrixView(r_far, 1, 3), wn);
    z_snso.eval_spin_orbit_field(ConstMatrixView(r_far, 1, 3), ws);
    CHECK_CLOSE(ws[0], (1.0 - 2.34 / 18.0) * wn[0], 1e-4, "Boettger SNSO outer valence screening");
  }
}

// =============================================================================
// 2. Scalar ZORA 1-Pass Metric Kinetic, Singularity Wrapper & Scaled ZORA `D`
// =============================================================================
void test_scalar_zora_singularity_and_jastrow() {
  std::printf("=== 2. Testing Scalar ZORA 1-Pass Metric, Singularity & SPATIAL_EE Jastrow ===\n");
  Arena arena(16ULL << 20);
  PCG64 rng(20261206ULL);

  // Verify 1-pass Cholesky metric scalar ZORA kinetic == explicit Euclidean `-K(lap + g^2) - grad K . g`
  SystemSpec li;
  li.atoms = {Atom("Li", 3, {0.0, 0.0, 0.0})};
  li.nspins = {2, 1};

  net::PsiformerConfig pcfg;
  pcfg.determinants = 4;
  pcfg.num_layers = 2;
  pcfg.num_heads = 2;
  pcfg.heads_dim = 16;
  pcfg.mlp_hidden_dims = {32};
  pcfg.norm_type = "rms";
  pcfg.norm_position = "pre";
  pcfg.final_norm = false;
  pcfg.mlp_linear_out = true;
  pcfg.residual_init_scale = 0.5;
  pcfg.zora_envelope_init = true;
  pcfg.jastrow = net::JastrowKind::kSpatialEE;
  pcfg.feature_layer.zora_features = true;

  auto base_psi = std::make_shared<net::PsiformerWavefunction>(li, pcfg, 77ULL);
  auto sing_wf = std::make_shared<ham::NuclearSingularityWavefunction>(
      base_psi, ham::NuclearSingularitySpec::build(li, ham::kSpeedOfLight, 0.0, 0));

  ham::HamiltonianOptions hopts;
  hopts.relativistic = ham::RelativisticHamiltonianKind::kZora;
  hopts.zora_options.potential = ham::ZoraPotentialKind::kAtomicMapa;
  ham::LocalEnergyEvaluator le_zora(li, hopts);

  Tensor<double> R({3, 3});
  rng.fill_normal(R.data(), R.size(), 0.0, 0.5);
  const auto brk = le_zora.eval_walker(*sing_wf, R.matrix_view(), rng, arena);

  // Compute explicit Euclidean ZORA kinetic via `eval_k_and_grad` + Euclidean `eval_jet`?
  // Wait: Euclidean `eval_jet` gives `lap_e = sum_i Delta_i ln|Psi|` and `grad_e = nabla_i ln|Psi|`,
  // and isotropic ZORA kinetic is `-sum_i K_i * (Delta_i ln|Psi| + |nabla_i ln|Psi||^2) - sum_i nabla_i K_i . nabla_i ln|Psi|`!
  // Note `eval_jet(nullptr)` sums `Delta_i` over ALL electrons, so to compare per-electron `K_i * Delta_i`
  // we compute per-electron finite-difference Laplacian!
  // Compute explicit Euclidean ZORA kinetic via `eval_k_and_grad` + 1st-derivative FD of analytical `eval_jet`
  // gradient (avoids O(eps_mach / h^2) ~ 1e-4 second-difference cancellation!):
  double explicit_t_zora = 0.0;
  double k_i[3]{}, gk_i[9]{}, ge[9]{};
  le_zora.zora().eval_k_and_grad(R.matrix_view(), k_i, gk_i);
  sing_wf->eval_jet(R.matrix_view(), ge, nullptr, arena, nullptr);
  constexpr double eps = 1e-4;
  for (std::size_t i = 0; i < 3; ++i) {
    double lap_i = 0.0;
    for (int d = 0; d < 3; ++d) {
      Tensor<double> Rm2 = R, Rm1 = R, Rp1 = R, Rp2 = R;
      Rm2(i, d) -= 2.0 * eps;
      Rm1(i, d) -= eps;
      Rp1(i, d) += eps;
      Rp2(i, d) += 2.0 * eps;
      double gm2[9]{}, gm1[9]{}, gp1[9]{}, gp2[9]{};
      sing_wf->eval_jet(Rm2.matrix_view(), gm2, nullptr, arena, nullptr);
      sing_wf->eval_jet(Rm1.matrix_view(), gm1, nullptr, arena, nullptr);
      sing_wf->eval_jet(Rp1.matrix_view(), gp1, nullptr, arena, nullptr);
      sing_wf->eval_jet(Rp2.matrix_view(), gp2, nullptr, arena, nullptr);
      lap_i += (-gp2[3 * i + d] + 8.0 * gp1[3 * i + d] - 8.0 * gm1[3 * i + d] + gm2[3 * i + d]) /
               (12.0 * eps);
    }
    const double g2_i = ge[3 * i + 0] * ge[3 * i + 0] +
                        ge[3 * i + 1] * ge[3 * i + 1] +
                        ge[3 * i + 2] * ge[3 * i + 2];
    const double gk_dot_g = gk_i[3 * i + 0] * ge[3 * i + 0] +
                            gk_i[3 * i + 1] * ge[3 * i + 1] +
                            gk_i[3 * i + 2] * ge[3 * i + 2];
    explicit_t_zora += -k_i[i] * (lap_i + g2_i) - gk_dot_g;
  }
  CHECK_CLOSE(brk.kinetic_re, explicit_t_zora, 1e-8, "1-pass Cholesky metric ZORA kinetic vs per-electron FD");

  // Scaled ZORA `d_ibp >= 0` and finite `d_op`:
  const double d_ibp = le_zora.zora().eval_scaled_zora_d_ibp(R.matrix_view(), ge, nullptr);
  const double d_op = le_zora.zora().eval_scaled_zora_d_op(*sing_wf, R.matrix_view(), arena);
  CHECK_TRUE(d_ibp > 0.0 && std::isfinite(d_op));

  // Verify `l = 1` scalar singularity cancels Hg79+ (`Z = 80`) `2p` nuclear divergence!
  {
    SystemSpec hg1;
    hg1.atoms = {Atom("Hg", 80, {0.0, 0.0, 0.0})};
    hg1.nspins = {1, 0};
    auto raw_2p = std::make_shared<AnalyticHydrogenic2p>(hg1, 80.0);
    auto sing_2p = std::make_shared<ham::NuclearSingularityWavefunction>(
        raw_2p, ham::NuclearSingularitySpec::build(hg1, ham::kSpeedOfLight, 0.0, 1));

    ham::HamiltonianOptions ho_hg;
    ho_hg.relativistic = ham::RelativisticHamiltonianKind::kZora;
    ham::LocalEnergyEvaluator le_hg(hg1, ho_hg);

    const double dir[3] = {0.36, -0.48, 0.80};
    double e_plain[2]{}, e_sing[2]{};
    const double rs[2] = {1e-11, 1e-9};
    for (int m = 0; m < 2; ++m) {
      const double pt[3] = {rs[m] * dir[0], rs[m] * dir[1], rs[m] * dir[2]};
      e_plain[m] = le_hg.eval_walker(*raw_2p, ConstMatrixView(pt, 1, 3), rng, arena).total_re;
      e_sing[m] = le_hg.eval_walker(*sing_2p, ConstMatrixView(pt, 1, 3), rng, arena).total_re;
    }
    CHECK_TRUE(std::abs(e_plain[0] - e_plain[1]) > 1e11);
    CHECK_TRUE(std::abs(e_sing[0] - e_sing[1]) < 1.0);
  }
}

// =============================================================================
// 3. SpinorWavefunction Forward-Laplacian, Complex VJP, & Symmetry Projectors
// =============================================================================
void test_spinor_jet_vjp_and_symmetries() {
  std::printf("=== 3. Testing SpinorWavefunction Jet, Complex VJP & Exact M_J / J / Parity Projectors ===\n");
  Arena arena(32ULL << 20);
  PCG64 rng(987654321ULL);

  // Test both `psiformer` and `ferminet` SpinorWavefunction Jet & VJP vs central finite differences!
  for (const std::string bb : {"psiformer", "ferminet"}) {
    for (const std::string srep : {"discrete", "continuous"}) {
      SystemSpec sys;
      sys.atoms = {Atom("B", 5, {0.0, 0.0, 0.0})};
      sys.nspins = {2, 1};  // 3e for fast exhaustive FD across all parameters!

      net::SpinorConfig sc;
      sc.backbone = bb;
      sc.determinants = 2;
      sc.spin_representation = srep;
      sc.spin_in_backbone = (srep == "discrete") ? 1 : 0;
      sc.so_adapted_orbitals = true;
      sc.thomson_cusp = true;
      sc.nuclear_singularity = true;
      sc.zora_features = true;
      sc.jastrow = (srep == "discrete") ? net::JastrowKind::kSimpleEE : net::JastrowKind::kSpatialEE;
      sc.num_layers = 1;
      sc.num_heads = 2;
      sc.heads_dim = 8;
      sc.mlp_hidden_dims = {16};
      sc.norm_type = net::SpinorNormKind::kRmsNorm;
      sc.norm_position = net::SpinorNormPosition::kPre;
      sc.ferminet_hidden_dims = {{16, 4}, {16, 4}};

      net::SpinorWavefunction wf(sys, sc, 123ULL);
      Tensor<double> R({3, 3});
      rng.fill_normal(R.data(), R.size(), 0.0, 0.45);
      double spins[3] = {1.0, -1.0, 1.0};
      if (srep == "continuous") {
        spins[0] = 0.7;
        spins[1] = 2.1;
        spins[2] = 4.3;
      }

      double gr[9]{}, gi[9]{};
      const auto jr = wf.eval_jet_with_spins(R.matrix_view(), spins, gr, gi, arena, nullptr);
      const auto p0 = wf.eval_log_psi_with_spins(R.matrix_view(), spins, arena);
      CHECK_CLOSE(jr.psi.log_abs, p0.log_abs, 1e-12, "Spinor Jet vs primal log_abs");
      CHECK_CLOSE(std::cos(jr.psi.sign_or_phase - p0.sign_or_phase), 1.0, 1e-12, "Spinor Jet vs primal phase");

      constexpr double hx = 1e-4;
      double fd_lap_re = 0.0, fd_lap_im = 0.0;
      for (int c = 0; c < 9; ++c) {
        Tensor<double> R_m2 = R, R_m1 = R, R_p1 = R, R_p2 = R;
        R_m2.data()[c] -= 2.0 * hx;
        R_m1.data()[c] -= hx;
        R_p1.data()[c] += hx;
        R_p2.data()[c] += 2.0 * hx;
        double grm2[9]{}, gim2[9]{}, grm1[9]{}, gim1[9]{}, grp1[9]{}, gip1[9]{}, grp2[9]{}, gip2[9]{};
        const auto pm2 = wf.eval_jet_with_spins(R_m2.matrix_view(), spins, grm2, gim2, arena, nullptr);
        const auto pm1 = wf.eval_jet_with_spins(R_m1.matrix_view(), spins, grm1, gim1, arena, nullptr);
        const auto pp1 = wf.eval_jet_with_spins(R_p1.matrix_view(), spins, grp1, gip1, arena, nullptr);
        const auto pp2 = wf.eval_jet_with_spins(R_p2.matrix_view(), spins, grp2, gip2, arena, nullptr);
        const double d_la =
            (-pp2.psi.log_abs + 8.0 * pp1.psi.log_abs - 8.0 * pm1.psi.log_abs + pm2.psi.log_abs) /
            (12.0 * hx);
        const double dph_1 = std::remainder(pp1.psi.sign_or_phase - pm1.psi.sign_or_phase, 2.0 * M_PI);
        const double dph_2 = std::remainder(pp2.psi.sign_or_phase - pm2.psi.sign_or_phase, 2.0 * M_PI);
        const double d_ph = (8.0 * dph_1 - dph_2) / (12.0 * hx);
        CHECK_CLOSE(gr[c], d_la, 1e-7, ("Spinor grad_re FD (" + bb + "," + srep + ")").c_str());
        CHECK_CLOSE(gi[c], d_ph, 1e-7, ("Spinor grad_im FD (" + bb + "," + srep + ")").c_str());
        fd_lap_re += (-grp2[c] + 8.0 * grp1[c] - 8.0 * grm1[c] + grm2[c]) / (12.0 * hx);
        fd_lap_im += (-gip2[c] + 8.0 * gip1[c] - 8.0 * gim1[c] + gim2[c]) / (12.0 * hx);
      }
      CHECK_CLOSE(jr.lap_log_abs, fd_lap_re, 1e-7, ("Spinor lap_re FD (" + bb + "," + srep + ")").c_str());
      CHECK_CLOSE(jr.lap_phase, fd_lap_im, 1e-7, ("Spinor lap_im FD (" + bb + "," + srep + ")").c_str());

      // Complex Wirtinger VJP check across 40 strided parameter indices covering all blocks!
      const std::size_t P = wf.num_params();
      std::vector<double> ore(P, 0.0), oim(P, 0.0), theta0(P);
      wf.get_params(theta0.data());
      wf.eval_param_grad_with_spins(R.matrix_view(), spins, ore.data(), oim.data(), arena, nullptr);
      const std::size_t stride = std::max<std::size_t>(1, P / 40);
      constexpr double hp = 1e-6;
      std::vector<std::size_t> check_indices;
      for (std::size_t idx = 0; idx < P; idx += stride) check_indices.push_back(idx);
      const std::size_t env_len = sys.num_atoms() * wf.env_meta().n_orb;
      for (std::size_t k = 0; k < env_len; ++k) {
        check_indices.push_back(wf.env_meta().off_pi + k);
        check_indices.push_back(wf.env_meta().off_sigma + k);
      }
      for (std::size_t idx : check_indices) {
        std::vector<double> tp = theta0, tm = theta0;
        tp[idx] += hp;
        tm[idx] -= hp;
        wf.set_params(tp.data());
        const auto pp = wf.eval_log_psi_with_spins(R.matrix_view(), spins, arena);
        wf.set_params(tm.data());
        const auto pm = wf.eval_log_psi_with_spins(R.matrix_view(), spins, arena);
        const double fd_re = (pp.log_abs - pm.log_abs) / (2.0 * hp);
        const double fd_im = std::remainder(pp.sign_or_phase - pm.sign_or_phase, 2.0 * M_PI) / (2.0 * hp);
        CHECK_CLOSE(ore[idx], fd_re, 5e-7, ("Spinor VJP d_re FD (" + bb + ")").c_str());
        CHECK_CLOSE(oim[idx], fd_im, 5e-7, ("Spinor VJP d_im FD (" + bb + ")").c_str());
      }
      wf.set_params(theta0.data());
    }
  }

  // Exact C_4 M_J = +1.5 projection equivariance & <J_z> == 1.5!
  {
    SystemSpec sys;
    sys.atoms = {Atom("Ne", 10, {0.0, 0.0, 0.0})};
    sys.nspins = {2, 1};
    net::SpinorConfig sc;
    sc.backbone = "psiformer";
    sc.determinants = 2;
    sc.num_layers = 1;
    sc.num_heads = 2;
    sc.heads_dim = 8;
    sc.mlp_hidden_dims = {16};
    sc.spin_in_backbone = 0;
    sc.has_target_mj = true;
    sc.target_mj = 1.5;
    sc.mj_projection_order = 4;
    net::SpinorWavefunction wf_mj(sys, sc, 55ULL);

    Tensor<double> R({3, 3});
    rng.fill_normal(R.data(), R.size(), 0.0, 0.4);
    const double spins[3] = {1.0, -1.0, 1.0};
    const double phi = 0.5 * M_PI;  // 2*pi / 4
    Tensor<double> R_rot({3, 3});
    for (int i = 0; i < 3; ++i) {
      // R_z(-phi) * r = (x cos phi + y sin phi, -x sin phi + y cos phi, z)
      R_rot(i, 0) = R(i, 0) * std::cos(phi) + R(i, 1) * std::sin(phi);
      R_rot(i, 1) = -R(i, 0) * std::sin(phi) + R(i, 1) * std::cos(phi);
      R_rot(i, 2) = R(i, 2);
    }
    const auto p0 = wf_mj.eval_log_psi_with_spins(R.matrix_view(), spins, arena);
    const auto p1 = wf_mj.eval_log_psi_with_spins(R_rot.matrix_view(), spins, arena);
    const std::complex<double> psi0 = std::polar(std::exp(p0.log_abs), p0.sign_or_phase);
    const double sz = 0.5 * (spins[0] + spins[1] + spins[2]);
    const std::complex<double> lhs = std::polar(1.0, -phi * sz) * std::polar(std::exp(p1.log_abs), p1.sign_or_phase);
    const std::complex<double> rhs = std::polar(1.0, -phi * 1.5) * psi0;
    CHECK_CLOSE(lhs.real(), rhs.real(), 1e-12, "C_4 M_J=+3/2 real equivariance");
    CHECK_CLOSE(lhs.imag(), rhs.imag(), 1e-12, "C_4 M_J=+3/2 imag equivariance");
  }

  // Exact T, O, and D4_A2 J-projection + SPATIAL_EE equivariance & <J_z> == 0!
  for (const std::string grp : {"T", "O", "D4_A2"}) {
    SystemSpec pb;
    pb.atoms = {Atom("Pb", 82, {0.0, 0.0, 0.0}, 4.0, 78)};
    pb.nspins = {2, 2};
    net::SpinorConfig sc;
    sc.backbone = "psiformer";
    sc.determinants = 2;
    sc.num_layers = 1;
    sc.num_heads = 2;
    sc.heads_dim = 8;
    sc.mlp_hidden_dims = {16};
    sc.spin_in_backbone = 0;
    sc.so_adapted_orbitals = false;
    sc.thomson_cusp = false;
    sc.nuclear_singularity = false;
    sc.jastrow = net::JastrowKind::kSpatialEE;
    sc.j0_projection = grp;
    net::SpinorWavefunction wf_j(pb, sc, 91ULL);
    CHECK_TRUE(wf_j.has_spin_free_components());

    Tensor<double> R({4, 3});
    rng.fill_normal(R.data(), R.size(), 0.0, 0.7);
    const double spins[4] = {1.0, -1.0, 1.0, -1.0};

    // 1) Exact simultaneous SO(3) x SU(2) character equivariance `(D(g) Psi)(R, S) == chi(g) Psi(R, S)`
    //    across all `2^4 = 16` spin configurations and every group element `g in G`!
    std::array<std::complex<double>, 16> psi0{};
    for (int m = 0; m < 16; ++m) {
      double sv[4];
      for (int i = 0; i < 4; ++i) sv[i] = ((m >> i) & 1) ? -1.0 : 1.0;
      const auto pv = wf_j.eval_log_psi_with_spins(R.matrix_view(), sv, arena);
      psi0[m] = std::isfinite(pv.log_abs) ? std::polar(std::exp(pv.log_abs), pv.sign_or_phase)
                                          : std::complex<double>(0.0, 0.0);
    }

    const auto& ge = wf_j.group_elements();
    const double g_scale = static_cast<double>(ge.size());  // undo `|G|^{-1/N}` per-row scaling (`^4 == 1/|G|`)
    ham::ZoraOptions zo_m;
    zo_m.marginalize_spins = true;
    ham::ZoraEvaluator ze_m(pb, zo_m);
    double orbit_jz_sum = 0.0;

    for (std::size_t g_idx = 0; g_idx < ge.size(); ++g_idx) {
      const auto& g = ge[g_idx];
      // Unscale 2x2 SU(2) matrix: `u_raw^4` recovers `chi(g) * U_su2^{\otimes 4}`!
      const std::complex<double> U[2][2] = {{g.u00, g.u01}, {g.u10, g.u11}};
      Tensor<double> R_back({4, 3});
      for (int i = 0; i < 4; ++i) {
        for (int a = 0; a < 3; ++a) {
          R_back(i, a) = g.R_T[3 * a + 0] * R(i, 0) +
                         g.R_T[3 * a + 1] * R(i, 1) +
                         g.R_T[3 * a + 2] * R(i, 2);
        }
      }
      std::array<std::complex<double>, 16> psi_back{};
      for (int mp = 0; mp < 16; ++mp) {
        double sv[4];
        for (int i = 0; i < 4; ++i) sv[i] = ((mp >> i) & 1) ? -1.0 : 1.0;
        const auto pv = wf_j.eval_log_psi_with_spins(R_back.matrix_view(), sv, arena);
        psi_back[mp] = std::isfinite(pv.log_abs) ? std::polar(std::exp(pv.log_abs), pv.sign_or_phase)
                                                 : std::complex<double>(0.0, 0.0);
      }
      for (int m = 0; m < 16; ++m) {
        std::complex<double> d_psi{0.0, 0.0};
        for (int mp = 0; mp < 16; ++mp) {
          std::complex<double> prod{g_scale, 0.0};
          for (int i = 0; i < 4; ++i) {
            const int si = (m >> i) & 1;
            const int sp = (mp >> i) & 1;
            prod *= U[si][sp];
          }
          d_psi += prod * psi_back[mp];
        }
        // Notice `u` already absorbed `row_phase = exp(i pi / N)` when `chi(g) = -1`, so `prod` includes `chi(g)`!
        CHECK_CLOSE(d_psi.real(), psi0[m].real(), 1e-11, ("SO(3)xSU(2) equivariance re (" + grp + ")").c_str());
        CHECK_CLOSE(d_psi.imag(), psi0[m].imag(), 1e-11, ("SO(3)xSU(2) equivariance im (" + grp + ")").c_str());
      }
      const auto obs_g = ham::eval_zora_spin_orbit_observable(
          wf_j, ze_m, R_back.matrix_view(), spins, {0.0, 0.0, 0.0}, arena);
      orbit_jz_sum += obs_g.jz;
    }
    CHECK_CLOSE(orbit_jz_sum / g_scale, 0.0, 1e-11, ("Exact orbit-averaged <J_z> == 0 under " + grp).c_str());
  }

  // Parity projection `parity = -1`: Psi(-R, S) == -Psi(R, S) and nodal plane finiteness!
  {
    SystemSpec sn;
    sn.atoms = {Atom("Sn", 50, {0.0, 0.0, 0.0})};
    sn.nspins = {1, 0};
    net::SpinorConfig sc;
    sc.backbone = "ferminet";
    sc.determinants = 2;
    sc.ferminet_hidden_dims = {{16, 4}, {16, 4}};
    sc.parity = -1;
    net::SpinorWavefunction wf_p(sn, sc, 33ULL);

    const double r_pos[3] = {0.25, -0.35, 0.45};
    const double r_neg[3] = {-0.25, 0.35, -0.45};
    const double sp[1] = {1.0};
    const auto pp = wf_p.eval_log_psi_with_spins(ConstMatrixView(r_pos, 1, 3), sp, arena);
    const auto pm = wf_p.eval_log_psi_with_spins(ConstMatrixView(r_neg, 1, 3), sp, arena);
    const std::complex<double> vp = std::polar(std::exp(pp.log_abs), pp.sign_or_phase);
    const std::complex<double> vm = std::polar(std::exp(pm.log_abs), pm.sign_or_phase);
    CHECK_CLOSE((vp + vm).real(), 0.0, 1e-12, "Odd parity real antisymmetry");
    CHECK_CLOSE((vp + vm).imag(), 0.0, 1e-12, "Odd parity imag antisymmetry");
  }
}

// =============================================================================
// 4. ZORA-SOC, BP-SO-2e (`SSO + SOO`), `SO-ECP`, Marginalization & CPU Trainer
// =============================================================================
void test_zora_so_bp_so_2e_so_ecp_and_trainer() {
  std::printf("=== 4. Testing ZORA-SOC, BP-SO-2e, SO-ECP, 2^N Marginalization & CPU Trainer ===\n");
  Arena arena(32ULL << 20);
  PCG64 rng(424242ULL);

  // Verify exact `2^N` spin marginalization == brute-force `2^N` weighted sum for ZORA-SOC, SO obs, BP-SO-2e, and S^2!
  {
    SystemSpec sys;
    sys.atoms = {Atom("Ne", 10, {0.0, 0.0, 0.0})};
    sys.nspins = {2, 1};
    net::SpinorConfig sc;
    sc.backbone = "psiformer";
    sc.determinants = 2;
    sc.num_layers = 1;
    sc.num_heads = 2;
    sc.heads_dim = 8;
    sc.mlp_hidden_dims = {16};
    sc.spin_in_backbone = 0;  // spin-free components!
    sc.jastrow = net::JastrowKind::kSimpleEE;
    net::SpinorWavefunction wf(sys, sc, 71ULL);

    Tensor<double> R({3, 3});
    rng.fill_normal(R.data(), R.size(), 0.0, 0.4);
    const double dummy_sp[3] = {1.0, -1.0, 1.0};

    ham::ZoraOptions zo_marg, zo_single;
    zo_marg.spin_orbit = true;
    zo_marg.marginalize_spins = true;
    zo_single.spin_orbit = true;
    zo_single.marginalize_spins = false;
    ham::ZoraEvaluator z_marg(sys, zo_marg), z_single(sys, zo_single);

    const auto el_marg = ham::eval_zora_so_walker_energy(wf, z_marg, R.matrix_view(), dummy_sp, -12.5, arena);
    const auto so_marg = ham::eval_zora_spin_orbit_observable(wf, z_marg, R.matrix_view(), dummy_sp, {0, 0, 0}, arena);
    const auto bp_marg = ham::eval_bp_so_2e_observable(wf, R.matrix_view(), dummy_sp, 0.25, ham::kSpeedOfLight, true, arena);
    CHECK_CLOSE(bp_marg.sso + bp_marg.soo, bp_marg.total, 1e-14, "bp_sso + bp_soo == bp_so_2e");

    double w_sum = 0.0;
    std::complex<double> el_ref{0.0, 0.0};
    double e_so_ref = 0.0, jz_ref = 0.0, bp_tot_ref = 0.0;
    double lps[8]{};
    double max_lp = -1e300;
    for (int m = 0; m < 8; ++m) {
      const double sv[3] = {(m & 1) ? -1.0 : 1.0, (m & 2) ? -1.0 : 1.0, (m & 4) ? -1.0 : 1.0};
      lps[m] = 2.0 * wf.eval_log_psi_with_spins(R.matrix_view(), sv, arena).log_abs;
      max_lp = std::max(max_lp, lps[m]);
    }
    for (int m = 0; m < 8; ++m) {
      const double sv[3] = {(m & 1) ? -1.0 : 1.0, (m & 2) ? -1.0 : 1.0, (m & 4) ? -1.0 : 1.0};
      const double wt = std::exp(lps[m] - max_lp);
      w_sum += wt;
      el_ref += wt * ham::eval_zora_so_walker_energy(wf, z_single, R.matrix_view(), sv, -12.5, arena);
      const auto so1 = ham::eval_zora_spin_orbit_observable(wf, z_single, R.matrix_view(), sv, {0, 0, 0}, arena);
      e_so_ref += wt * so1.e_so;
      jz_ref += wt * so1.jz;
      const auto bp1 = ham::eval_bp_so_2e_observable(wf, R.matrix_view(), sv, 0.25, ham::kSpeedOfLight, false, arena);
      bp_tot_ref += wt * bp1.total;
    }
    el_ref /= w_sum;
    e_so_ref /= w_sum;
    jz_ref /= w_sum;
    bp_tot_ref /= w_sum;

    CHECK_CLOSE(el_marg.real(), el_ref.real(), 1e-11, "Marginalized ZORA-SOC E_re == 2^N sum");
    CHECK_CLOSE(el_marg.imag(), el_ref.imag(), 1e-11, "Marginalized ZORA-SOC E_im == 2^N sum");
    CHECK_CLOSE(so_marg.e_so, e_so_ref, 1e-11, "Marginalized e_so == 2^N sum");
    CHECK_CLOSE(so_marg.jz, jz_ref, 1e-11, "Marginalized jz == 2^N sum");
    CHECK_CLOSE(bp_marg.total, bp_tot_ref, 1e-11, "Marginalized bp_so_2e == 2^N sum");
  }

  // NWChem `SO-ECP` parser & evaluator check on Pb (4 valence electrons):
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
  const auto pb_spec = ham::parse_so_ecp_spec(nwchem_pb, "Pb");
  CHECK_TRUE(pb_spec.core_electrons == 78 && pb_spec.l_max == 1 && !pb_spec.terms.empty());

  // End-to-end CPU `Trainer` smoke tests: `he_zora` (SPRING + Scaled ZORA) & `b_zora_so` (KFAC + EMA):
  {
    auto cfg_he = train::make_preset("he_zora");
    cfg_he.batch_size = 16;
    cfg_he.network.psiformer.num_layers = 1;
    cfg_he.network.psiformer.num_heads = 2;
    cfg_he.network.psiformer.heads_dim = 8;
    cfg_he.network.psiformer.mlp_hidden_dims = {16};
    cfg_he.network.determinants = 2;
    cfg_he.pretrain.iterations = 3;
    cfg_he.mcmc.burn_in = 3;
    cfg_he.mcmc.steps = 2;
    cfg_he.optim.optimizer = "spring";
    cfg_he.optim.iterations = 4;
    cfg_he.observables.zora_scaled = true;
    cfg_he.sync_subconfigs();

    train::TrainerOptions topts;
    topts.seed = 101ULL;
    topts.verbose = false;
    topts.write_outputs = false;
    train::Trainer tr_he(cfg_he, topts);
    tr_he.initialize();
    tr_he.pretrain(3);
    tr_he.burn_in(3);
    const auto hist_he = tr_he.run(4);
    CHECK_TRUE(hist_he.size() == 4);
    for (const auto& s : hist_he) {
      CHECK_TRUE(std::isfinite(s.energy) && s.zora_d_ibp >= 0.0 && std::isfinite(s.zora_d));
    }

    auto cfg_b = train::make_preset("b_zora_so");
    cfg_b.batch_size = 8;
    cfg_b.network.psiformer.num_layers = 1;
    cfg_b.network.psiformer.num_heads = 2;
    cfg_b.network.psiformer.heads_dim = 8;
    cfg_b.network.psiformer.mlp_hidden_dims = {16};
    cfg_b.network.determinants = 2;
    cfg_b.pretrain.iterations = 2;
    cfg_b.mcmc.burn_in = 2;
    cfg_b.mcmc.steps = 2;
    cfg_b.optim.optimizer = "kfac";
    cfg_b.optim.ema_decay = 0.9;
    cfg_b.optim.iterations = 4;
    cfg_b.observables.spin_orbit = true;
    cfg_b.observables.bp_so_2e = true;
    cfg_b.sync_subconfigs();

    train::Trainer tr_b(cfg_b, topts);
    tr_b.initialize();
    tr_b.pretrain(2);
    tr_b.burn_in(2);
    const auto hist_b = tr_b.run(4);
    CHECK_TRUE(hist_b.size() == 4 && !tr_b.ema_params().empty());
    for (const auto& s : hist_b) {
      CHECK_TRUE(std::isfinite(s.energy) && std::isfinite(s.e_so) && std::isfinite(s.bp_so_2e));
      CHECK_CLOSE(s.sz + s.lz, s.jz, 1e-10, "CPU Trainer sz + lz == jz");
    }
  }
}

void test_p05b_and_noexcept_guards() {
  std::printf("=== 5. Testing P0.5b Relativistic Bounds/Casts & P1.2c noexcept Contracts ===\n");
  Arena arena(16ULL << 20);

  // P1.2c: ZoraEvaluator 5 allocating methods must not be noexcept
  static_assert(!noexcept(std::declval<const ham::ZoraEvaluator&>().eval_model_potential_and_grad(
                    ConstMatrixView{}, nullptr, nullptr)),
                "ZoraEvaluator::eval_model_potential_and_grad must not be noexcept");
  static_assert(!noexcept(std::declval<const ham::ZoraEvaluator&>().eval_k_and_grad(
                    ConstMatrixView{}, nullptr, nullptr)),
                "ZoraEvaluator::eval_k_and_grad must not be noexcept");
  static_assert(!noexcept(std::declval<const ham::ZoraEvaluator&>().eval_metric_chol_and_u(
                    ConstMatrixView{}, nullptr, nullptr)),
                "ZoraEvaluator::eval_metric_chol_and_u must not be noexcept");
  static_assert(!noexcept(std::declval<const ham::ZoraEvaluator&>().eval_spin_orbit_field(
                    ConstMatrixView{}, nullptr)),
                "ZoraEvaluator::eval_spin_orbit_field must not be noexcept");
  static_assert(!noexcept(std::declval<const ham::ZoraEvaluator&>().eval_scaled_zora_d_ibp(
                    ConstMatrixView{}, nullptr, nullptr)),
                "ZoraEvaluator::eval_scaled_zora_d_ibp must not be noexcept");

  // P0.5b (1): SOECPEvaluator l_max >= kMaxSoEcpL (16) must throw std::invalid_argument,
  // while l_max = 15 succeeds cleanly.
  {
    SystemSpec sys;
    sys.atoms = {Atom("H", 1.0, {0.0, 0.0, 0.0})};
    sys.nspins = {1, 0};

    ham::SOECPAtomSpec bad_ecp;
    bad_ecp.symbol = "H";
    bad_ecp.l_max = ham::kMaxSoEcpL;
    bad_ecp.terms.push_back(ham::SOECPPrimitive{ham::kMaxSoEcpL, false, 2, 1.0, 0.5});

    bool threw_lmax = false;
    try {
      ham::SOECPEvaluator ev(sys, {&bad_ecp});
    } catch (const std::invalid_argument&) {
      threw_lmax = true;
    }
    CHECK_TRUE(threw_lmax);

    ham::SOECPAtomSpec ok_ecp;
    ok_ecp.symbol = "H";
    ok_ecp.l_max = ham::kMaxSoEcpL - 1;
    ok_ecp.terms.push_back(ham::SOECPPrimitive{ham::kMaxSoEcpL - 1, false, 2, 1.0, 0.5});
    ham::SOECPEvaluator ev_ok(sys, {&ok_ecp});
    CHECK_TRUE(ev_ok.active());
  }

  // P0.5b (2): NuclearSingularityWavefunction rejects wrong SingleElectronState subclass
  {
    SystemSpec he_sys;
    he_sys.atoms = {Atom("He", 2.0, {0.0, 0.0, 0.0})};
    he_sys.nspins = {1, 1};
    net::FermiNetConfig fcfg;
    fcfg.hidden_dims = {{8, 4}};
    fcfg.determinants = 1;
    auto base_wf = std::make_shared<net::FermiNetWavefunction>(he_sys, fcfg, 11ULL);
    auto sing_spec = ham::NuclearSingularitySpec::build(he_sys);
    ham::NuclearSingularityWavefunction sing_wf(base_wf, sing_spec);

    class ForeignSingleElectronState final : public SingleElectronState {};
    ForeignSingleElectronState bad_state;
    const double pos[3] = {0.1, 0.2, 0.3};
    bool threw_ratio = false;
    try {
      (void)sing_wf.ratio_single_electron(bad_state, 0, pos, arena);
    } catch (const std::invalid_argument&) {
      threw_ratio = true;
    }
    bool threw_accept = false;
    try {
      sing_wf.accept_single_electron(bad_state, 0, pos, arena);
    } catch (const std::invalid_argument&) {
      threw_accept = true;
    }
    CHECK_TRUE(threw_ratio && threw_accept);

    // Also verify init_single_electron throws std::logic_error if base returns nullptr:
    struct NullSeWavefunction final : Wavefunction {
      SystemSpec sys;
      std::vector<ParamBlockMeta> blks;
      explicit NullSeWavefunction(SystemSpec s) : sys(std::move(s)) {}
      const SystemSpec& system() const noexcept override { return sys; }
      std::size_t num_params() const noexcept override { return 0; }
      const std::vector<ParamBlockMeta>& param_blocks() const noexcept override { return blks; }
      void get_params(double*) const override {}
      void set_params(const double*) override {}
      PsiVal eval_log_psi(core::ConstMatrixView, core::Arena&) const override { return {1.0, 0.0, false}; }
      JetEvalResult eval_jet(core::ConstMatrixView, double*, double*, core::Arena&, const double*) const override {
        return {};
      }
      PsiVal eval_param_grad(core::ConstMatrixView, double*, double*, core::Arena&, KfacBlockAccumulator*) const override {
        return {1.0, 0.0, false};
      }
      std::unique_ptr<SingleElectronState> init_single_electron(core::ConstMatrixView, core::Arena&) const override {
        return nullptr;
      }
    };
    auto null_se_base = std::make_shared<NullSeWavefunction>(he_sys);
    ham::NuclearSingularityWavefunction null_se_sing(null_se_base, sing_spec);
    Tensor<double> R_he({2, 3}, true);
    bool threw_null_init = false;
    try {
      (void)null_se_sing.init_single_electron(R_he.matrix_view(), arena);
    } catch (const std::logic_error&) {
      threw_null_init = true;
    }
    CHECK_TRUE(threw_null_init);
  }

  // P0.5b (3): marginal_spin_max_electrons > 20 throws in ZoraEvaluator and SOECPEvaluator
  {
    SystemSpec sys;
    sys.atoms = {Atom("He", 2.0, {0.0, 0.0, 0.0})};
    sys.nspins = {1, 1};
    ham::ZoraOptions zopts;
    zopts.marginalize_spins = true;
    zopts.marginal_spin_max_electrons = ham::kMaxMarginalSpinElectrons + 1;
    bool threw_zora = false;
    try {
      ham::ZoraEvaluator ze(sys, zopts);
    } catch (const std::invalid_argument&) {
      threw_zora = true;
    }
    ham::SOECPOptions sopts;
    sopts.marginalize_spins = true;
    sopts.marginal_spin_max_electrons = ham::kMaxMarginalSpinElectrons + 1;
    bool threw_soecp = false;
    try {
      ham::SOECPEvaluator se(sys, {}, sopts);
    } catch (const std::invalid_argument&) {
      threw_soecp = true;
    }
    CHECK_TRUE(threw_zora && threw_soecp);
  }

  // P0.5b (4): ne > 32 (ne == 34) ZORA-SO & SO-ECP run cleanly without stack OOB under ASan/UBSan
  {
    SystemSpec big_sys;
    big_sys.atoms = {Atom("Ar", 18.0, {-2.0, 0.0, 0.0}), Atom("S", 16.0, {2.0, 0.0, 0.0})};
    big_sys.nspins = {17, 17};
    const std::size_t ne = big_sys.num_electrons();

    net::SpinorConfig scfg;
    scfg.backbone = "psiformer";
    scfg.determinants = 1;
    scfg.num_layers = 1;
    scfg.num_heads = 1;
    scfg.heads_dim = 4;
    scfg.mlp_hidden_dims = {8};
    scfg.jastrow = net::JastrowKind::kSimpleEE;
    net::SpinorWavefunction wf(big_sys, scfg, 77ULL);

    Tensor<double> R({ne, 3});
    PCG64 rng(99ULL);
    rng.fill_normal(R.data(), R.size(), 0.0, 1.0);

    ham::ZoraOptions zopts;
    zopts.potential = ham::ZoraPotentialKind::kNuclear;
    zopts.spin_orbit = true;
    zopts.marginalize_spins = false;
    ham::ZoraEvaluator zora(big_sys, zopts);
    const auto ez = ham::eval_zora_so_walker_energy(wf, zora, R.matrix_view(), nullptr, 0.0, arena);
    CHECK_TRUE(std::isfinite(ez.real()) && std::isfinite(ez.imag()));

    ham::SOECPAtomSpec ecp;
    ecp.symbol = "Ar";
    ecp.l_max = 1;
    ecp.terms = {ham::SOECPPrimitive{0, false, 2, 1.0, 0.2},
                 ham::SOECPPrimitive{1, true, 2, 1.0, 0.1}};
    ham::SOECPOptions sopts;
    sopts.quad_points = 6;
    sopts.random_rotation = false;
    sopts.marginalize_spins = false;
    ham::SOECPEvaluator soecp(big_sys, {&ecp, nullptr}, sopts);
    const auto ev_nl = soecp.eval_nonlocal(wf, R.matrix_view(), nullptr, rng, arena);
    CHECK_TRUE(std::isfinite(ev_nl.real()) && std::isfinite(ev_nl.imag()));
  }

  std::printf("  [PASS] Relativistic P0.5b bounds/casts & P1.2c contracts\n");
}

}  // namespace

int main() {
  std::printf("==========================================================================\n");
  std::printf(" ferminet_cpp :: Relativistic ZORA / Spinor / ZORA-SOC / BP-SO-2e / SO-ECP\n");
  std::printf("==========================================================================\n");

  test_analytic_and_zora_potentials();
  test_scalar_zora_singularity_and_jastrow();
  test_spinor_jet_vjp_and_symmetries();
  test_zora_so_bp_so_2e_so_ecp_and_trainer();
  test_p05b_and_noexcept_guards();

  if (g_failures == 0) {
    std::printf("==========================================================================\n");
    std::printf(" ALL CPU RELATIVISTIC TESTS PASSED (0 failures)\n");
    std::printf("==========================================================================\n");
    return 0;
  }
  std::fprintf(stderr, "FAILED with %d error(s)!\n", g_failures);
  return 1;
}
