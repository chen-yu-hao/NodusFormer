#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

#include "ferminet/core/arena.hpp"
#include "ferminet/core/tensor.hpp"
#include "ferminet/net/nodusformer.hpp"
#include "ferminet/ham/ecp.hpp"

using namespace ferminet;
using namespace ferminet::net;

namespace {

struct GoldenBlob {
  std::vector<double> data;
  struct Entry {
    std::size_t offset = 0;
    std::size_t count = 0;
    std::vector<std::size_t> shape;
  };
  std::unordered_map<std::string, Entry> index;

  static GoldenBlob load(const std::string& base) {
    GoldenBlob g;
    std::ifstream bin(base + ".bin", std::ios::binary | std::ios::ate);
    if (!bin) throw std::runtime_error("Cannot open " + base + ".bin");
    const std::size_t nbytes = static_cast<std::size_t>(bin.tellg());
    bin.seekg(0);
    g.data.resize(nbytes / sizeof(double));
    bin.read(reinterpret_cast<char*>(g.data.data()), static_cast<std::streamsize>(nbytes));

    std::ifstream idx(base + ".idx");
    if (!idx) throw std::runtime_error("Cannot open " + base + ".idx");
    std::string line;
    while (std::getline(idx, line)) {
      if (line.empty()) continue;
      std::istringstream iss(line);
      std::string name;
      Entry e;
      std::size_t ndim = 0;
      iss >> name >> e.offset >> e.count >> ndim;
      e.shape.resize(ndim);
      for (std::size_t i = 0; i < ndim; ++i) iss >> e.shape[i];
      g.index[name] = e;
    }
    return g;
  }

  const double* ptr(const std::string& name) const {
    return data.data() + index.at(name).offset;
  }
  const Entry& meta(const std::string& name) const { return index.at(name); }
};

double max_rel_err(const double* a, const double* b, std::size_t n) {
  double mx = 0.0;
  for (std::size_t i = 0; i < n; ++i) {
    const double denom = std::max(1.0, std::max(std::abs(a[i]), std::abs(b[i])));
    mx = std::max(mx, std::abs(a[i] - b[i]) / denom);
  }
  return mx;
}

struct DummyKfac final : public KfacBlockAccumulator {
  std::vector<int> dense_hits;
  std::vector<int> diag_hits;
  explicit DummyKfac(std::size_t n_blocks) : dense_hits(n_blocks, 0), diag_hits(n_blocks, 0) {}
  void accumulate_dense(std::size_t b, core::ConstMatrixView, bool,
                        core::ConstMatrixView, core::ConstMatrixView) override {
    dense_hits[b]++;
  }
  void accumulate_diagonal(std::size_t b, const double*, const double*, std::size_t) override {
    diag_hits[b]++;
  }
};

void check_signed_value(PsiVal got, PsiVal expected) {
  if (got.sign_or_phase != expected.sign_or_phase ||
      !(got.log_abs == expected.log_abs || std::abs(got.log_abs - expected.log_abs) < 1e-10)) {
    throw std::runtime_error("single-electron sign or log amplitude differs from full forward");
  }
}

void check_electron_moves(const NodusFormerWavefunction& wf, core::ConstMatrixView initial,
                          core::Arena& arena) {
  const auto ne = wf.system().num_electrons();
  std::vector<double> coordinates(initial.data(), initial.data() + initial.size());
  core::MatrixView<double> full(coordinates.data(), ne, 3);
  auto state = wf.init_single_electron(initial, arena);
  for (std::size_t move = 0; move < 4 * ne; ++move) {
    const auto e = (move / 4 + move % 4) % ne;
    const auto denominator = wf.eval_log_psi(full, arena);
    check_signed_value(state->current_psi, denominator);
    double original[3];
    std::copy_n(full.row_ptr(e), 3, original);
    double proposals[6];
    for (int c = 0; c < 3; ++c) {
      proposals[c] = full(e, c) + 0.11 * (1 + c);
      proposals[3 + c] = full(e, c) - 0.17 * (1 + c);
    }
    PsiVal ratios[2];
    wf.ratios_single_electron_batch(*state, e, {proposals, 2, 3}, ratios, arena);
    if (!std::equal(coordinates.begin(), coordinates.end(), state->positions.data())) {
      throw std::runtime_error("trial mutated accepted coordinates");
    }
    check_signed_value(state->current_psi, denominator);
    for (int q = 0; q < 2; ++q) {
      std::copy_n(proposals + 3 * q, 3, full.row_ptr(e));
      check_signed_value(ratios[q], PsiVal::ratio(wf.eval_log_psi(full, arena), denominator));
    }
    // Two rejections followed by two acceptances, choosing both candidate slots.
    if (move % 4 < 2) {
      std::copy_n(original, 3, full.row_ptr(e));
    } else {
      const double* chosen = proposals + 3 * (move % 2);
      std::copy_n(chosen, 3, full.row_ptr(e));
      wf.accept_single_electron(*state, e, chosen, arena);
    }
    check_signed_value(state->current_psi, wf.eval_log_psi(full, arena));
  }
}

void check_carbon_ecp() {
  SystemSpec sys;
  sys.atoms = {Atom{"C", 6, {0., 0., 0.}}};
  sys.nspins = {2, 2};
  auto spec = ham::load_ecp_spec("ccecp", "C");
  ham::PPOptions opts;
  opts.quad_rule = "icosahedron-12";
  opts.cutoff_tol = 0;
  ham::NonlocalECPTable table(sys, {&spec}, opts);
  const auto rule = ham::get_quadrature_rule(opts.quad_rule);
  NodusFormerConfig cfg;
  cfg.embed_dim = 32;
  cfg.mlp_hidden_dims = {32};
  NodusFormerWavefunction wf(sys, cfg, 173);
  if (!wf.supports_single_electron()) throw std::runtime_error("ccECP incremental path disabled");
  double positions[] = {.3, -.5, .2, -.6, .4, .1, .7, -.2, .4, -.3, -.8, .4};
  core::MatrixView<double> full(positions, 4, 3);
  core::Arena arena(64ULL << 20);
  auto state = wf.init_single_electron(full, arena);
  auto denom = wf.eval_log_psi(full, arena);
  double reference = 0;
  double rotations[36] = {};
  for (int e = 0; e < 4; ++e) {
    rotations[e*9] = rotations[e*9+4] = rotations[e*9+8] = 1;
    double original[3];
    std::copy_n(full.row_ptr(e), 3, original);
    const double r = std::hypot(original[0], original[1], original[2]);
    std::vector<double> channels(table.atoms().at(0).n_channels);
    table.eval_radial_channels(0, r, r*r, channels.data());
    for (std::size_t q = 0; q < rule.num_points(); ++q) {
      double cosine = 0;
      for (int c = 0; c < 3; ++c) {
        const double direction = rule.points.data()[3*q+c];
        cosine += original[c] * direction / r;
        full(e, c) = r * direction;
      }
      double weight;
      ham::eval_legendre_fused_kernel(&cosine, 1, channels.data(), channels.size(),
                                      &rule.weights[q], &weight);
      auto ratio = PsiVal::ratio(wf.eval_log_psi(full, arena), denom);
      check_signed_value(wf.ratio_single_electron(*state, e, full.row_ptr(e), arena), ratio);
      reference += weight * ratio.sign_or_phase * std::exp(ratio.log_abs);
    }
    std::copy_n(original, 3, full.row_ptr(e));
  }
  core::PCG64 rng(83);
  auto energy = table.eval_walker(wf, full, rng, arena, &denom, nullptr, rotations);
  if (!(std::abs(energy - reference) < 1e-10)) throw std::runtime_error("carbon ccECP mismatch");
  std::printf("[PASS] carbon ccECP | 48 signed ratios, quadrature error %.3e Ha\n",
              std::abs(energy - reference));
}

void check_golden_case(const std::string& name,
                       const SystemSpec& sys,
                       const NodusFormerConfig& cfg,
                       double tol = 1e-10) {
  const std::string base = std::string(FERMINET_GOLDEN_DATA_DIR) + "/" + name;
  GoldenBlob g = GoldenBlob::load(base);

  NodusFormerWavefunction wf(sys, cfg, /*init_seed=*/42ULL);
  const auto& pm = g.meta("flat_params");
  if (wf.num_params() != pm.count) {
    std::cerr << "[FAIL] " << name << ": param count mismatch C++=" << wf.num_params()
              << " vs JAX=" << pm.count << "\n";
    std::exit(1);
  }
  wf.set_params(g.ptr("flat_params"));

  const std::size_t n_walkers = g.meta("R").shape[0];
  const std::size_t D = g.meta("R").shape[1];
  const std::size_t P = wf.num_params();
  core::Arena arena(64ULL * 1024ULL * 1024ULL);

  double err_orb = 0.0, err_log = 0.0, err_grad = 0.0, err_lap = 0.0, err_dp = 0.0;
  std::vector<double> grad_r(D), dp(P);

  for (std::size_t w = 0; w < n_walkers; ++w) {
    core::ConstMatrixView Rw(g.ptr("R") + w * D, 1, D);

    if (w == 0) check_electron_moves(wf, Rw, arena);

    // 1. Orbitals
    auto orbs = wf.eval_orbitals(Rw, arena);
    const std::size_t orb_sz = orbs[0].size();
    err_orb = std::max(err_orb, max_rel_err(orbs[0].data(), g.ptr("orbitals") + w * orb_sz, orb_sz));

    // 2. Primal log_psi
    PsiVal pv = wf.eval_log_psi(Rw, arena);
    if (pv.sign_or_phase != g.ptr("sign")[w]) {
      std::cerr << "[FAIL] " << name << " w=" << w << ": sign mismatch "
                << pv.sign_or_phase << " vs " << g.ptr("sign")[w] << "\n";
      std::exit(1);
    }
    err_log = std::max(err_log, std::abs(pv.log_abs - g.ptr("log_abs")[w]) /
                                    std::max(1.0, std::abs(g.ptr("log_abs")[w])));

    // 3. Forward-Laplacian Jet
    JetEvalResult jr = wf.eval_jet(Rw, grad_r.data(), nullptr, arena);
    err_log = std::max(err_log, std::abs(jr.psi.log_abs - g.ptr("log_abs")[w]) /
                                    std::max(1.0, std::abs(g.ptr("log_abs")[w])));
    const double eg_w = max_rel_err(grad_r.data(), g.ptr("grad_r") + w * D, D);
    err_grad = std::max(err_grad, eg_w);
    if (eg_w > tol) {
      std::printf("  w=%zu eg_w=%.3e\n", w, eg_w);
      for (std::size_t q = 0; q < D; ++q) {
        std::printf("    grad[%zu]: cpp=%.10f jax=%.10f diff=%.3e\n",
                    q, grad_r[q], g.ptr("grad_r")[w * D + q], grad_r[q] - g.ptr("grad_r")[w * D + q]);
      }
    }
    err_lap = std::max(err_lap, std::abs(jr.lap_log_abs - g.ptr("lap_r")[w]) /
                                    std::max(1.0, std::abs(g.ptr("lap_r")[w])));

    // 4. Reverse-mode VJP + KFAC coverage
    DummyKfac kfac(wf.param_blocks().size());
    PsiVal pvg = wf.eval_param_grad(Rw, dp.data(), nullptr, arena, &kfac);
    err_log = std::max(err_log, std::abs(pvg.log_abs - g.ptr("log_abs")[w]) /
                                    std::max(1.0, std::abs(g.ptr("log_abs")[w])));
    err_dp = std::max(err_dp, max_rel_err(dp.data(), g.ptr("dtheta_log_abs") + w * P, P));

    if (w == 0) {
      for (std::size_t b = 0; b < wf.param_blocks().size(); ++b) {
        const auto& bm = wf.param_blocks()[b];
        const int hits = (bm.kfac_type == ParamBlockType::RepeatedDenseKronecker ||
                          bm.kfac_type == ParamBlockType::DenseKronecker)
                             ? kfac.dense_hits[b]
                             : kfac.diag_hits[b];
        if (hits == 0) {
          std::cerr << "[FAIL] " << name << ": KFAC block never hit: " << bm.name << "\n";
          std::exit(1);
        }
      }
    }
  }

  // 5. Orbital MSE VJP on walker 0
  {
    core::ConstMatrixView R0(g.ptr("R"), 1, D);
    const double* target = g.ptr("orb_mse_target0");
    std::vector<core::Tensor<double>> orbs_out;
    std::vector<double> dtheta_orb(P, 0.0);
    double mse_val = 0.0;
    wf.eval_orbitals_vjp(
        R0, orbs_out,
        [&](const std::vector<core::Tensor<double>>& orbs,
            std::vector<core::Tensor<double>>& cot) {
          const std::size_t n = orbs[0].size();
          double s = 0.0;
          const double inv_n = 1.0 / static_cast<double>(n);
          for (std::size_t i = 0; i < n; ++i) {
            const double diff = orbs[0].data()[i] - target[i];
            s += diff * diff;
            cot[0].data()[i] = 2.0 * diff * inv_n;
          }
          mse_val = s * inv_n;
        },
        dtheta_orb.data(), arena);
    const double err_mse_val = std::abs(mse_val - g.ptr("orb_mse_val0")[0]) /
                               std::max(1.0, std::abs(g.ptr("orb_mse_val0")[0]));
    const double err_mse_dp = max_rel_err(dtheta_orb.data(), g.ptr("orb_mse_grad0"), P);
    if (err_mse_val > tol || err_mse_dp > tol) {
      std::cerr << "[FAIL] " << name << ": orb_mse err_val=" << err_mse_val
                << " err_dp=" << err_mse_dp << "\n";
      std::exit(1);
    }
    err_dp = std::max(err_dp, err_mse_dp);
  }

  // 6. Antisymmetry under same-spin swap (if n_alpha >= 2)
  if (sys.n_alpha() >= 2) {
    std::vector<double> r_swap(g.ptr("R"), g.ptr("R") + D);
    for (int c = 0; c < 3; ++c) std::swap(r_swap[c], r_swap[3 + c]);
    PsiVal p0 = wf.eval_log_psi(core::ConstMatrixView(g.ptr("R"), 1, D), arena);
    PsiVal p1 = wf.eval_log_psi(core::ConstMatrixView(r_swap.data(), 1, D), arena);
    if (std::abs(p0.sign_or_phase + p1.sign_or_phase) > 1e-12 ||
        std::abs(p0.log_abs - p1.log_abs) > 1e-11) {
      std::cerr << "[FAIL] " << name << ": antisymmetry failed\n";
      std::exit(1);
    }
  }

  std::printf(
      "[PASS] %-24s | P=%7zu | orb=%.2e log=%.2e grad=%.2e lap=%.2e dp=%.2e\n",
      name.c_str(), P, err_orb, err_log, err_grad, err_lap, err_dp);
  if (err_orb > tol || err_log > tol || err_grad > tol || err_lap > tol || err_dp > tol) {
    std::cerr << "[FAIL] " << name << ": exceeded tolerance " << tol << "\n";
    std::exit(1);
  }
}

void test_metric_chol_fd() {
  SystemSpec sys;
  sys.atoms = {Atom{"Li", 3, {0.0, 0.0, 0.0}}};
  sys.nspins = {2, 1};
  NodusFormerConfig cfg;
  cfg.determinants = 2;
  cfg.num_layers = 4;
  cfg.embed_dim = 16;
  cfg.num_heads = 2;
  cfg.heads_dim = 4;
  cfg.qk_dim = 4;
  cfg.mlp_hidden_dims = {16};
  cfg.dense_steps = {1, 3};
  cfg.lowrank_rank = 3;
  cfg.pair_jastrow_ctx_dim = 4;
  cfg.pair_jastrow_hidden_dim = 8;
  NodusFormerWavefunction wf(sys, cfg, 777ULL);

  const std::size_t N = 3, D = 9;
  double R[9] = {0.4, -0.3, 0.5, -0.6, 0.2, -0.4, 0.2, 0.7, -0.1};
  // Non-trivial anisotropic per-electron Cholesky metric L_e^T
  double LT[27] = {
      1.2, 0.1, -0.05, 0.0, 0.9, 0.08, 0.0, 0.0, 1.1,
      0.8, -0.1, 0.04, 0.0, 1.15, -0.06, 0.0, 0.0, 0.95,
      1.05, 0.05, 0.02, 0.0, 0.85, 0.1, 0.0, 0.0, 1.25,
  };
  core::Arena arena(16ULL * 1024ULL * 1024ULL);
  double grad_m[9] = {};
  JetEvalResult jr = wf.eval_jet(core::ConstMatrixView(R, 1, D), grad_m, nullptr, arena, LT);

  // Central finite differences in transformed coordinates r_e(eps) = r_e + eps * col_c(L_e)
  const double eps_g = 1e-6;
  const double eps_l = 1e-4;
  double fd_grad[9] = {};
  double fd_lap = 0.0;
  for (std::size_t e = 0; e < N; ++e) {
    for (int c = 0; c < 3; ++c) {
      double Rp[9], Rm[9], Rp2[9], Rm2[9];
      std::memcpy(Rp, R, sizeof(R));
      std::memcpy(Rm, R, sizeof(R));
      std::memcpy(Rp2, R, sizeof(R));
      std::memcpy(Rm2, R, sizeof(R));
      for (int a = 0; a < 3; ++a) {
        const double dir = LT[e * 9 + a * 3 + c];
        Rp[e * 3 + a] += eps_g * dir;
        Rm[e * 3 + a] -= eps_g * dir;
        Rp2[e * 3 + a] += eps_l * dir;
        Rm2[e * 3 + a] -= eps_l * dir;
      }
      const double lp = wf.eval_log_psi(core::ConstMatrixView(Rp, 1, D), arena).log_abs;
      const double lm = wf.eval_log_psi(core::ConstMatrixView(Rm, 1, D), arena).log_abs;
      fd_grad[e * 3 + c] = (lp - lm) / (2.0 * eps_g);
      const double lp2 = wf.eval_log_psi(core::ConstMatrixView(Rp2, 1, D), arena).log_abs;
      const double lm2 = wf.eval_log_psi(core::ConstMatrixView(Rm2, 1, D), arena).log_abs;
      fd_lap += (lp2 - 2.0 * jr.psi.log_abs + lm2) / (eps_l * eps_l);
    }
  }
  const double g_err = max_rel_err(grad_m, fd_grad, D);
  const double l_err = std::abs(jr.lap_log_abs - fd_lap) / std::max(1.0, std::abs(fd_lap));
  std::printf("[PASS] metric_chol_LT FD        | grad_err=%.2e lap_err=%.2e\n", g_err, l_err);
  if (g_err > 1e-7 || l_err > 1e-5) {
    std::cerr << "[FAIL] metric_chol_LT FD mismatch\n";
    std::exit(1);
  }
}

}  // namespace

int main() {
  // 1. Li (3e open-shell)
  {
    SystemSpec sys;
    sys.atoms = {Atom{"Li", 3, {0.0, 0.0, 0.0}}};
    sys.nspins = {2, 1};
    NodusFormerConfig cfg;
    cfg.determinants = 4;
    cfg.num_layers = 4;
    cfg.embed_dim = 32;
    cfg.num_heads = 4;
    cfg.heads_dim = 8;
    cfg.qk_dim = 4;
    cfg.mlp_hidden_dims = {32};
    cfg.dense_steps = {1, 3};
    cfg.use_layer_norm = true;
    cfg.lowrank_rank = 4;
    cfg.use_neural_pair_jastrow = true;
    cfg.pair_jastrow_ctx_dim = 8;
    cfg.pair_jastrow_hidden_dim = 16;
    cfg.jastrow = JastrowKind::kSimpleEE;
    cfg.feature_layer.rescale_inputs = true;
    check_golden_case("nodusformer_li", sys, cfg);
  }

  // 2. Be (4e closed-shell, no LN, no neural pair Jastrow, bias_orbitals=true)
  {
    SystemSpec sys;
    sys.atoms = {Atom{"Be", 4, {0.0, 0.0, 0.0}}};
    sys.nspins = {2, 2};
    NodusFormerConfig cfg;
    cfg.determinants = 4;
    cfg.num_layers = 3;
    cfg.embed_dim = 24;
    cfg.num_heads = 2;
    cfg.heads_dim = 8;
    cfg.qk_dim = 4;
    cfg.mlp_hidden_dims = {24};
    cfg.dense_steps = {1, 2};
    cfg.use_layer_norm = false;
    cfg.lowrank_rank = 3;
    cfg.use_neural_pair_jastrow = false;
    cfg.jastrow = JastrowKind::kNone;
    cfg.bias_orbitals = true;
    cfg.feature_layer.rescale_inputs = false;
    check_golden_case("nodusformer_be_noln_nonj", sys, cfg);
  }

  // 3. CH4 (10e closed-shell)
  {
    SystemSpec sys;
    sys.atoms = {
        Atom{"C", 6, {0.0, 0.0, 0.0}},
        Atom{"H", 1, {1.18886, 1.18886, 1.18886}},
        Atom{"H", 1, {-1.18886, -1.18886, 1.18886}},
        Atom{"H", 1, {1.18886, -1.18886, -1.18886}},
        Atom{"H", 1, {-1.18886, 1.18886, -1.18886}},
    };
    sys.nspins = {5, 5};
    NodusFormerConfig cfg;
    cfg.determinants = 4;
    cfg.num_layers = 4;
    cfg.embed_dim = 48;
    cfg.num_heads = 4;
    cfg.heads_dim = 8;
    cfg.qk_dim = 4;
    cfg.mlp_hidden_dims = {48};
    cfg.dense_steps = {1, 3};
    cfg.use_layer_norm = true;
    cfg.lowrank_rank = 6;
    cfg.use_neural_pair_jastrow = true;
    cfg.pair_jastrow_ctx_dim = 8;
    cfg.pair_jastrow_hidden_dim = 24;
    cfg.jastrow = JastrowKind::kSimpleEE;
    cfg.feature_layer.rescale_inputs = true;
    check_golden_case("nodusformer_ch4", sys, cfg);
  }

  // 4. H2O (10e, compact hd=16 / dense_steps={1,3} golden, embed=64, K=8, R=8)
  {
    SystemSpec sys;
    sys.atoms = {
        Atom{"O", 8, {0.0, 0.0, 0.0}},
        Atom{"H", 1, {0.0, 1.43042809, 1.10715266}},
        Atom{"H", 1, {0.0, -1.43042809, 1.10715266}},
    };
    sys.nspins = {5, 5};
    NodusFormerConfig cfg;
    cfg.determinants = 8;
    cfg.embed_dim = 64;
    cfg.heads_dim = 16;
    cfg.mlp_hidden_dims = {64};
    cfg.dense_steps = {1, 3};
    cfg.lowrank_rank = 8;
    check_golden_case("nodusformer_h2o_prod", sys, cfg);
  }

  // 5. Anisotropic Cholesky metric_chol_LT finite-difference test
  test_metric_chol_fd();
  {
    SystemSpec hydrogen;
    hydrogen.atoms = {Atom{"H", 1, {0., 0., 0.}}};
    hydrogen.nspins = {1, 0};
    NodusFormerConfig cfg;
    cfg.embed_dim = 16;
    cfg.mlp_hidden_dims = {16};
    NodusFormerWavefunction wf(hydrogen, cfg, 42);
    double position[] = {.3, -.5, .2};
    core::Arena arena(1ULL << 20);
    check_electron_moves(wf, {position, 1, 3}, arena);
  }
  check_carbon_ecp();

  // 6. Hardened ElectronState checks: dynamic_cast fallback & parameter-version invalidation
  {
    SystemSpec li;
    li.atoms = {Atom{"Li", 3, {0., 0., 0.}}};
    li.nspins = {2, 1};
    NodusFormerConfig cfg;
    cfg.embed_dim = 16;
    cfg.mlp_hidden_dims = {16};
    cfg.use_neural_pair_jastrow = true;
    cfg.pair_jastrow_ctx_dim = 4;
    cfg.pair_jastrow_hidden_dim = 8;
    NodusFormerWavefunction wf(li, cfg, 91);
    double coords[9] = {0.2, -0.4, 0.1, -0.5, 0.3, 0.2, 0.6, 0.1, -0.3};
    core::MatrixView<double> R(coords, 3, 3);
    core::Arena arena(8ULL << 20);

    // Base SingleElectronState (non-ElectronState) must fall back cleanly via dynamic_cast.
    SingleElectronState base_state;
    base_state.positions.resize({3, 3}, false);
    std::copy_n(coords, 9, base_state.positions.data());
    base_state.current_psi = wf.eval_log_psi(R, arena);
    const double moved[3] = {0.35, -0.25, 0.25};
    double coords_moved[9];
    std::copy_n(coords, 9, coords_moved);
    std::copy_n(moved, 3, coords_moved);
    const PsiVal ref_ratio = PsiVal::ratio(
        wf.eval_log_psi(core::ConstMatrixView(coords_moved, 3, 3), arena), base_state.current_psi);
    check_signed_value(wf.ratio_single_electron(base_state, 0, moved, arena), ref_ratio);
    wf.accept_single_electron(base_state, 0, moved, arena);
    check_signed_value(base_state.current_psi,
                       wf.eval_log_psi(core::ConstMatrixView(coords_moved, 3, 3), arena));

    // Parameter mutation after init_single_electron must invalidate cached ElectronState cleanly.
    auto st = wf.init_single_electron(R, arena);
    std::vector<double> params(wf.num_params());
    wf.get_params(params.data());
    params[wf.layout().embed.off_w] += 0.35;
    wf.set_params(params.data());
    const PsiVal new_den = wf.eval_log_psi(R, arena);
    const PsiVal new_num = wf.eval_log_psi(core::ConstMatrixView(coords_moved, 3, 3), arena);
    check_signed_value(wf.ratio_single_electron(*st, 0, moved, arena), PsiVal::ratio(new_num, new_den));
    wf.accept_single_electron(*st, 0, moved, arena);
    check_signed_value(st->current_psi, new_num);
    // Subsequent incremental move after cache rebuild must remain exact.
    const double moved2[3] = {-0.2, 0.55, -0.15};
    std::copy_n(moved2, 3, coords_moved + 3);
    const PsiVal new_num2 = wf.eval_log_psi(core::ConstMatrixView(coords_moved, 3, 3), arena);
    check_signed_value(wf.ratio_single_electron(*st, 1, moved2, arena), PsiVal::ratio(new_num2, new_num));
  }

  // 7. Default NodusFormer architecture check: heads_dim=64, dense_steps={1, 2, 3}
  {
    SystemSpec he;
    he.atoms = {Atom{"He", 2, {0., 0., 0.}}};
    he.nspins = {1, 1};
    NodusFormerWavefunction wf(he, NodusFormerConfig{}, 42);
    const std::vector<std::size_t> expected_dense{1, 2, 3};
    if (wf.config().heads_dim != 64 || wf.layout().many_body_dim != 256 ||
        wf.layout().dense_steps != expected_dense) {
      std::cerr << "[FAIL] default NodusFormer config mismatch\n";
      return 1;
    }
  }

  std::printf("ALL CPU NODUSFORMER PARITY & METRIC TESTS PASSED!\n");
  return 0;
}
