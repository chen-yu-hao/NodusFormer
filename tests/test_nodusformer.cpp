#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include "ferminet/core/arena.hpp"
#include "ferminet/core/linalg.hpp"
#include "ferminet/core/tensor.hpp"
#include "ferminet/net/nodusformer.hpp"
#include "ferminet/net/pair_damping.hpp"
#include "ferminet/net/pair_rbf.hpp"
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
  std::vector<std::vector<double>> diag_last;
  explicit DummyKfac(std::size_t n_blocks)
      : dense_hits(n_blocks, 0), diag_hits(n_blocks, 0), diag_last(n_blocks) {}
  void accumulate_dense(std::size_t b, core::ConstMatrixView, bool,
                        core::ConstMatrixView, core::ConstMatrixView) override {
    dense_hits[b]++;
  }
  void accumulate_diagonal(std::size_t b, const double* g_re, const double*, std::size_t n) override {
    diag_hits[b]++;
    if (g_re) diag_last[b].assign(g_re, g_re + n);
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

// 4th-order Richardson central finite difference: f'(x) accurate to < 1e-11 in FP64!
template <typename Fn>
double fd4_first(Fn&& fn, double h) {
  const double fm2 = fn(-2.0 * h);
  const double fm1 = fn(-h);
  const double fp1 = fn(+h);
  const double fp2 = fn(+2.0 * h);
  return (-fp2 + 8.0 * fp1 - 8.0 * fm1 + fm2) / (12.0 * h);
}

void verify_multiref_variant(const std::string& label,
                             const SystemSpec& sys,
                             const NodusFormerConfig& cfg,
                             const std::vector<double>& R_init,
                             bool mutate_det_and_sigma,
                             bool check_metric,
                             bool check_se,
                             double h_fd = 5e-4,
                             std::uint64_t seed = 1337ULL) {
  NodusFormerWavefunction wf(sys, cfg, seed);
  const std::size_t N = sys.num_electrons();
  const std::size_t D = 3 * N;
  const std::size_t P = wf.num_params();
  const std::size_t S = wf.num_states();
  core::Arena arena(64ULL << 20);

  std::vector<double> params(P);
  wf.get_params(params.data());
  if (mutate_det_and_sigma) {
    if (wf.layout().has_det_weights) {
      for (std::size_t k = 0; k < wf.layout().k_tot; ++k) {
        params[wf.layout().off_det_log_weights + k] =
            0.35 * std::sin(1.3 * static_cast<double>(k) + 0.4) - 0.15;
      }
    }
    if (cfg.envelope_sigma_min > 0.0 &&
        (cfg.envelope.kind == EnvelopeKind::kIsotropic ||
         cfg.envelope.kind == EnvelopeKind::kBottleneck)) {
      auto mix_sigma = [&](const EnvelopeSpec& espec) {
        for (const auto& cm : espec.channels) {
          const std::size_t sz = wf.param_blocks()[cm.blk_sigma].size;
          for (std::size_t idx = 0; idx < sz; ++idx) {
            const std::size_t m = idx % 3;
            params[cm.off_sigma + idx] =
                (m == 0) ? -1.25 : ((m == 1) ? cfg.envelope_sigma_min : 1.35);
          }
        }
      };
      mix_sigma(wf.layout().env_1e_spec);
      mix_sigma(wf.layout().env_lr_spec);
    }
    if (wf.layout().mbj.enabled) {
      const std::size_t d_h = cfg.mb_jastrow_hidden_dim;
      for (std::size_t c = 0; c < d_h; ++c) {
        params[wf.layout().mbj.off_b1 + c] = 0.25 * std::sin(0.73 * static_cast<double>(c + 1));
      }
    }
    if (cfg.normalize_lowrank_heads && cfg.lowrank_rank > 0) {
      const std::size_t k_tot = wf.layout().k_tot;
      const std::size_t rank = cfg.lowrank_rank;
      const std::size_t d_a = wf.layout().many_body_dim;
      const std::size_t mr = k_tot * rank;
      for (std::size_t ch = 0; ch < wf.layout().orbital_lr.size(); ++ch) {
        const auto& olr = wf.layout().orbital_lr[ch];
        for (std::size_t k = 0; k < k_tot; ++k) {
          const double sc = 0.75 + 0.65 * static_cast<double>(k % 5) + 0.15 * static_cast<double>(ch);
          for (std::size_t i = 0; i < d_a; ++i) {
            for (std::size_t r = 0; r < rank; ++r) {
              params[olr.off_w + i * mr + k * rank + r] *= sc;
            }
          }
        }
      }
      for (std::size_t k = 0; k < k_tot; ++k) {
        const double sc = 0.75 + 0.65 * static_cast<double>((k + 2) % 4);
        for (std::size_t j = 0; j < rank * N; ++j) {
          params[wf.layout().off_lowrank_v + k * rank * N + j] *= sc;
        }
      }
    }
    wf.set_params(params.data());
  }

  // 1. Primal & Forward-Laplacian Jet (and optional anisotropic metric_chol_LT)
  std::vector<double> LT;
  const double* metric_ptr = nullptr;
  if (check_metric) {
    LT.resize(9 * N);
    for (std::size_t e = 0; e < N; ++e) {
      const double f = 0.85 + 0.07 * static_cast<double>(e % 4);
      LT[e * 9 + 0] = f;
      LT[e * 9 + 1] = 0.06 * ((e % 2) ? 1.0 : -1.0);
      LT[e * 9 + 2] = -0.04;
      LT[e * 9 + 3] = 0.0;
      LT[e * 9 + 4] = 1.12 - 0.04 * static_cast<double>(e % 3);
      LT[e * 9 + 5] = 0.05;
      LT[e * 9 + 6] = 0.0;
      LT[e * 9 + 7] = 0.0;
      LT[e * 9 + 8] = 0.94 + 0.05 * static_cast<double>(e % 3);
    }
    metric_ptr = LT.data();
  }

  std::vector<PsiVal> primal(S);
  wf.eval_states_log_psi(core::ConstMatrixView(R_init.data(), 1, D), primal.data(), arena);
  std::vector<JetEvalResult> jets(S);
  std::vector<double> grad_s(S * D, 0.0);
  wf.eval_states_jet(core::ConstMatrixView(R_init.data(), 1, D), jets.data(),
                     core::MatrixView<double>(grad_s.data(), S, D),
                     core::MatrixView<double>{}, arena, metric_ptr);

  double err_primal = 0.0, err_grad = 0.0, err_lap = 0.0;
  for (std::size_t s = 0; s < S; ++s) {
    if (jets[s].psi.sign_or_phase != primal[s].sign_or_phase) {
      std::cerr << "[FAIL] " << label << " state " << s << " sign mismatch\n";
      std::exit(1);
    }
    err_primal = std::max(
        err_primal, std::abs(jets[s].psi.log_abs - primal[s].log_abs) /
                        std::max(1.0, std::abs(primal[s].log_abs)));
  }

  std::vector<double> fd_grad(S * D, 0.0);
  std::vector<double> fd_lap(S, 0.0);
  const double h_g = (cfg.use_en_jastrow || cfg.feature_layer.zora_features)
                         ? std::min(h_fd, 2e-4) : h_fd;
  std::vector<double> R_tmp(D);
  std::vector<PsiVal> pv_tmp(S);
  std::vector<JetEvalResult> j_tmp(S);
  std::vector<double> g_tmp(S * D, 0.0);
  for (std::size_t e = 0; e < N; ++e) {
    for (int c = 0; c < 3; ++c) {
      const std::size_t ec = e * 3 + static_cast<std::size_t>(c);
      auto shift_R = [&](double eps) {
        std::memcpy(R_tmp.data(), R_init.data(), D * sizeof(double));
        if (!metric_ptr) {
          R_tmp[ec] += eps;
        } else {
          for (int a = 0; a < 3; ++a) {
            R_tmp[e * 3 + static_cast<std::size_t>(a)] += eps * metric_ptr[e * 9 + a * 3 + c];
          }
        }
      };
      // 4-point stencil once per coordinate evaluates BOTH grad (from log_psi) AND lap (from div grad) to < 1e-11!
      const double steps[4] = {-2.0 * h_g, -h_g, h_g, 2.0 * h_g};
      const double coeffs[4] = {1.0, -8.0, 8.0, -1.0};
      for (int st = 0; st < 4; ++st) {
        shift_R(steps[st]);
        wf.eval_states_jet(core::ConstMatrixView(R_tmp.data(), 1, D), j_tmp.data(),
                           core::MatrixView<double>(g_tmp.data(), S, D),
                           core::MatrixView<double>{}, arena, metric_ptr);
        for (std::size_t s = 0; s < S; ++s) {
          fd_grad[s * D + ec] += coeffs[st] * j_tmp[s].psi.log_abs / (12.0 * h_g);
          fd_lap[s] += coeffs[st] * g_tmp[s * D + ec] / (12.0 * h_g);
        }
      }
    }
  }
  for (std::size_t s = 0; s < S; ++s) {
    err_grad = std::max(err_grad, max_rel_err(grad_s.data() + s * D, fd_grad.data() + s * D, D));
    err_lap = std::max(err_lap, std::abs(jets[s].lap_log_abs - fd_lap[s]) /
                                    std::max(1.0, std::abs(fd_lap[s])));
  }

  // 2. Reverse-mode VJP + KFAC coverage + exact sigma-floor diagonal check
  std::vector<double> dp_s(S * P, 0.0);
  std::vector<PsiVal> pvg(S);
  DummyKfac kfac(wf.param_blocks().size());
  wf.eval_states_param_grad(core::ConstMatrixView(R_init.data(), 1, D), pvg.data(),
                            core::MatrixView<double>(dp_s.data(), S, P),
                            core::MatrixView<double>{}, arena, &kfac);

  for (std::size_t b = 0; b < wf.param_blocks().size(); ++b) {
    const auto& bm = wf.param_blocks()[b];
    const int hits = (bm.kfac_type == ParamBlockType::RepeatedDenseKronecker ||
                      bm.kfac_type == ParamBlockType::DenseKronecker)
                         ? kfac.dense_hits[b]
                         : kfac.diag_hits[b];
    if (hits == 0 && !(N < 2 && bm.name.rfind("jastrow/", 0) == 0)) {
      std::cerr << "[FAIL] " << label << ": KFAC block never hit: " << bm.name << "\n";
      std::exit(1);
    }
  }

  // Verify exact KFAC diagonal values match dp_s for sigma & det_log_weights (state S-1 is diag_last)!
  if (S >= 1) {
    const double* dp_last = dp_s.data() + (S - 1) * P;
    auto check_diag_block = [&](std::size_t blk, std::size_t off) {
      const std::size_t sz = wf.param_blocks()[blk].size;
      if (kfac.diag_last[blk].size() != sz) {
        std::cerr << "[FAIL] " << label << ": KFAC diag size mismatch on " << wf.param_blocks()[blk].name << "\n";
        std::exit(1);
      }
      const double derr = max_rel_err(kfac.diag_last[blk].data(), dp_last + off, sz);
      if (derr > 1e-13) {
        std::cerr << "[FAIL] " << label << ": KFAC diag mismatch on " << wf.param_blocks()[blk].name
                  << " err=" << derr << "\n";
        std::exit(1);
      }
    };
    if (wf.layout().has_det_weights) {
      check_diag_block(wf.layout().blk_det_log_weights, wf.layout().off_det_log_weights);
    }
    if (cfg.envelope.kind == EnvelopeKind::kIsotropic || cfg.envelope.kind == EnvelopeKind::kBottleneck) {
      for (const auto& cm : wf.layout().env_1e_spec.channels) check_diag_block(cm.blk_sigma, cm.off_sigma);
      for (const auto& cm : wf.layout().env_lr_spec.channels) check_diag_block(cm.blk_sigma, cm.off_sigma);
    }
  }

  // Sample parameters from EVERY block and check 4th-order FD < 1e-11!
  double err_dp = 0.0;
  std::vector<double> p_work = params;
  const double h_p = cfg.normalize_lowrank_heads ? std::min(h_fd, 2e-4) : std::min(h_fd, 5e-4);
  for (const auto& bm : wf.param_blocks()) {
    std::vector<std::size_t> idxs;
    const std::size_t n_w = (bm.kfac_type == ParamBlockType::RepeatedDenseKronecker ||
                             bm.kfac_type == ParamBlockType::DenseKronecker)
                                ? (bm.in_dim * bm.out_dim)
                                : bm.size;
    if (n_w > 0) {
      idxs.push_back(bm.offset);
      if (n_w > 1) idxs.push_back(bm.offset + n_w / 3);
      if (n_w > 2) idxs.push_back(bm.offset + (2 * n_w) / 3);
      if (n_w > 3) idxs.push_back(bm.offset + n_w - 1);
    }
    if (bm.has_bias && bm.out_dim > 0) idxs.push_back(bm.bias_offset);
    for (std::size_t pidx : idxs) {
      const double orig = p_work[pidx];
      for (std::size_t s = 0; s < S; ++s) {
        const double fd = fd4_first(
            [&](double eps) {
              p_work[pidx] = orig + eps;
              wf.set_params(p_work.data());
              wf.eval_states_log_psi(core::ConstMatrixView(R_init.data(), 1, D), pv_tmp.data(), arena);
              return pv_tmp[s].log_abs;
            },
            h_p);
        const double got = dp_s[s * P + pidx];
        const double rel = std::abs(got - fd) / std::max(1.0, std::abs(fd));
        if (rel > err_dp) err_dp = rel;
      }
      p_work[pidx] = orig;
    }
  }
  wf.set_params(params.data());

  // 3. Gauge invariance & zero-sum gradient for det_log_weights
  if (wf.layout().has_det_weights) {
    const std::size_t K = cfg.determinants;
    for (std::size_t s = 0; s < S; ++s) {
      double gsum = 0.0;
      for (std::size_t k = 0; k < K; ++k) gsum += dp_s[s * P + wf.layout().off_det_log_weights + s * K + k];
      if (std::abs(gsum) > 1e-13) {
        std::cerr << "[FAIL] " << label << ": det_log_weights grad not zero-sum: " << gsum << "\n";
        std::exit(1);
      }
      if (K == 1 && std::abs(dp_s[s * P + wf.layout().off_det_log_weights + s]) > 1e-14) {
        std::cerr << "[FAIL] " << label << ": K=1 det_log_weights grad must be 0\n";
        std::exit(1);
      }
    }
    std::vector<double> p_shift = params;
    for (std::size_t s = 0; s < S; ++s) {
      const double shift = 2.75 + 0.5 * static_cast<double>(s);
      for (std::size_t k = 0; k < K; ++k) {
        p_shift[wf.layout().off_det_log_weights + s * K + k] += shift;
      }
    }
    wf.set_params(p_shift.data());
    std::vector<PsiVal> pv_sh(S);
    wf.eval_states_log_psi(core::ConstMatrixView(R_init.data(), 1, D), pv_sh.data(), arena);
    for (std::size_t s = 0; s < S; ++s) {
      const double diff = std::abs(pv_sh[s].log_abs - primal[s].log_abs);
      if (pv_sh[s].sign_or_phase != primal[s].sign_or_phase || diff > 1e-12) {
        std::cerr << "[FAIL] " << label << ": det_log_weights shift broke gauge invariance: " << diff << "\n";
        std::exit(1);
      }
    }
    wf.set_params(params.data());
  }

  // 3b. Per-det scale invariance & radial orthogonality for normalize_lowrank_heads
  if (cfg.normalize_lowrank_heads && cfg.lowrank_rank > 0) {
    const std::size_t k_tot = wf.layout().k_tot;
    const std::size_t rank = cfg.lowrank_rank;
    const std::size_t d_a = wf.layout().many_body_dim;
    const std::size_t mr = k_tot * rank;

    // (i) Radial orthogonality: |<W_k, dW_k>| / (||W_k|| ||dW_k||) = O(eps / ms_k) < 1e-7
    double max_cos_olr = 0.0, max_cos_lv = 0.0;
    for (std::size_t s = 0; s < S; ++s) {
      for (const auto& olr : wf.layout().orbital_lr) {
        for (std::size_t k = 0; k < k_tot; ++k) {
          double dot = 0.0, nw2 = 0.0, ng2 = 0.0;
          for (std::size_t i = 0; i < d_a; ++i) {
            for (std::size_t r = 0; r < rank; ++r) {
              const std::size_t idx = olr.off_w + i * mr + k * rank + r;
              const double w = params[idx];
              const double g = dp_s[s * P + idx];
              dot += w * g;
              nw2 += w * w;
              ng2 += g * g;
            }
          }
          if (nw2 > 0.0 && ng2 > 1e-24) {
            max_cos_olr = std::max(max_cos_olr, std::abs(dot) / std::sqrt(nw2 * ng2));
          }
        }
      }
      for (std::size_t k = 0; k < k_tot; ++k) {
        double dot = 0.0, nv2 = 0.0, ng2 = 0.0;
        for (std::size_t j = 0; j < rank * N; ++j) {
          const std::size_t idx = wf.layout().off_lowrank_v + k * rank * N + j;
          const double v = params[idx];
          const double g = dp_s[s * P + idx];
          dot += v * g;
          nv2 += v * v;
          ng2 += g * g;
        }
        if (nv2 > 0.0 && ng2 > 1e-24) {
          max_cos_lv = std::max(max_cos_lv, std::abs(dot) / std::sqrt(nv2 * ng2));
        }
      }
    }
    if (max_cos_olr > 1e-7 || max_cos_lv > 1e-7) {
      std::cerr << "[FAIL] " << label << ": normalize_lowrank_heads radial orthogonality failed: "
                << "cos_olr=" << max_cos_olr << " cos_lv=" << max_cos_lv << "\n";
      std::exit(1);
    }

    // (ii) Per-det positive scale invariance on log|psi|, grad, lap (scaling up keeps eps/ms tiny)
    std::vector<double> p_scaled = params;
    for (std::size_t ch = 0; ch < wf.layout().orbital_lr.size(); ++ch) {
      const auto& olr = wf.layout().orbital_lr[ch];
      for (std::size_t k = 0; k < k_tot; ++k) {
        const double ak = 1.7 + 0.9 * static_cast<double>(k % 4) + 0.3 * static_cast<double>(ch);
        for (std::size_t i = 0; i < d_a; ++i) {
          for (std::size_t r = 0; r < rank; ++r) {
            p_scaled[olr.off_w + i * mr + k * rank + r] *= ak;
          }
        }
      }
    }
    for (std::size_t k = 0; k < k_tot; ++k) {
      const double bk = 2.1 + 0.8 * static_cast<double>((k + 1) % 3);
      for (std::size_t j = 0; j < rank * N; ++j) {
        p_scaled[wf.layout().off_lowrank_v + k * rank * N + j] *= bk;
      }
    }
    wf.set_params(p_scaled.data());
    std::vector<JetEvalResult> j_sc(S);
    std::vector<double> g_sc(S * D, 0.0);
    wf.eval_states_jet(core::ConstMatrixView(R_init.data(), 1, D), j_sc.data(),
                       core::MatrixView<double>(g_sc.data(), S, D),
                       core::MatrixView<double>{}, arena, metric_ptr);
    for (std::size_t s = 0; s < S; ++s) {
      const double dl = std::abs(j_sc[s].psi.log_abs - jets[s].psi.log_abs);
      const double dg = max_rel_err(g_sc.data() + s * D, grad_s.data() + s * D, D);
      const double dlap = std::abs(j_sc[s].lap_log_abs - jets[s].lap_log_abs) /
                          std::max(1.0, std::abs(jets[s].lap_log_abs));
      if (j_sc[s].psi.sign_or_phase != jets[s].psi.sign_or_phase ||
          dl > 1e-6 || dg > 1e-6 || dlap > 1e-6) {
        std::cerr << "[FAIL] " << label << ": normalize_lowrank_heads scale invariance failed: "
                  << "dl=" << dl << " dg=" << dg << " dlap=" << dlap << "\n";
        std::exit(1);
      }
    }
    wf.set_params(params.data());
  }

  // 4. Orbital MSE VJP (with non-zero pre-filled dtheta_acc to guard delta scaling on sigma!)
  double err_orb_dp = 0.0;
  {
    auto orbs0 = wf.eval_orbitals(core::ConstMatrixView(R_init.data(), 1, D), arena);
    const std::size_t n_orb = orbs0[0].size();
    std::vector<double> target(n_orb);
    for (std::size_t i = 0; i < n_orb; ++i) {
      target[i] = 0.3 * std::cos(0.7 * static_cast<double>(i) + 0.2);
    }
    std::vector<double> init_acc(P);
    for (std::size_t i = 0; i < P; ++i) init_acc[i] = 0.17 * std::sin(0.3 * static_cast<double>(i));
    std::vector<double> dtheta_orb = init_acc;
    std::vector<core::Tensor<double>> orbs_out;
    wf.eval_orbitals_vjp(
        core::ConstMatrixView(R_init.data(), 1, D), orbs_out,
        [&](const std::vector<core::Tensor<double>>& orbs,
            std::vector<core::Tensor<double>>& cot) {
          const double inv_n = 1.0 / static_cast<double>(n_orb);
          for (std::size_t i = 0; i < n_orb; ++i) {
            cot[0].data()[i] = 2.0 * (orbs[0].data()[i] - target[i]) * inv_n;
          }
        },
        dtheta_orb.data(), arena);
    auto eval_mse = [&]() {
      auto o = wf.eval_orbitals(core::ConstMatrixView(R_init.data(), 1, D), arena);
      double acc = 0.0;
      for (std::size_t i = 0; i < n_orb; ++i) {
        const double d = o[0].data()[i] - target[i];
        acc += d * d;
      }
      return acc / static_cast<double>(n_orb);
    };
    p_work = params;
    for (const auto& bm : wf.param_blocks()) {
      const std::size_t pidx = bm.offset;
      const double orig = p_work[pidx];
      const double fd = fd4_first(
          [&](double eps) {
            p_work[pidx] = orig + eps;
            wf.set_params(p_work.data());
            return eval_mse();
          },
          h_p);
      p_work[pidx] = orig;
      const double got = dtheta_orb[pidx] - init_acc[pidx];
      const double rel = std::abs(got - fd) / std::max(1.0, std::abs(fd));
      if (rel > err_orb_dp) err_orb_dp = rel;
    }
    wf.set_params(params.data());
  }

  // 5. Antisymmetry under same-spin swap (if n_alpha >= 2)
  if (sys.n_alpha() >= 2) {
    std::vector<double> R_sw = R_init;
    for (int c = 0; c < 3; ++c) std::swap(R_sw[c], R_sw[3 + c]);
    std::vector<PsiVal> pv_sw(S);
    wf.eval_states_log_psi(core::ConstMatrixView(R_sw.data(), 1, D), pv_sw.data(), arena);
    for (std::size_t s = 0; s < S; ++s) {
      if (std::abs(primal[s].sign_or_phase + pv_sw[s].sign_or_phase) > 1e-12 ||
          std::abs(primal[s].log_abs - pv_sw[s].log_abs) > 1e-11) {
        std::cerr << "[FAIL] " << label << ": antisymmetry failed\n";
        std::exit(1);
      }
    }
  }

  // 6. Single-electron MCMC incremental state check (ground state)
  if (check_se && S == 1) {
    check_electron_moves(wf, core::ConstMatrixView(R_init.data(), N, 3), arena);
  }

  std::printf(
      "[PASS] %-28s | P=%6zu | log=%.2e grad=%.2e lap=%.2e dp=%.2e orb_dp=%.2e\n",
      label.c_str(), P, err_primal, err_grad, err_lap, err_dp, err_orb_dp);
  const double fd_tol = cfg.use_en_jastrow ? 1e-10 : 2e-11;
  if (err_primal > 1e-12 || err_grad > fd_tol || err_lap > fd_tol || err_dp > fd_tol || err_orb_dp > 2e-11) {
    std::cerr << "[FAIL] " << label << ": FD tolerance exceeded!\n";
    std::exit(1);
  }
}

void test_multiref_upgrades() {
  // Open-shell Li (3e)
  SystemSpec li;
  li.atoms = {Atom{"Li", 3, {0.0, 0.0, 0.0}}};
  li.nspins = {2, 1};
  const std::vector<double> r_li = {0.42, -0.31, 0.53, -0.61, 0.24, -0.44, 0.19, 0.72, -0.15};

  // Closed-shell Be (4e)
  SystemSpec be;
  be.atoms = {Atom{"Be", 4, {0.0, 0.0, 0.0}}};
  be.nspins = {2, 2};
  const std::vector<double> r_be = {
      0.35, -0.42, 0.28, -0.58, 0.19, -0.37, 0.22, 0.65, -0.18, -0.25, -0.51, 0.49};

  auto base_cfg = []() {
    NodusFormerConfig c;
    c.determinants = 4;
    c.num_layers = 4;
    c.embed_dim = 16;
    c.num_heads = 2;
    c.heads_dim = 6;
    c.qk_dim = 4;
    c.mlp_hidden_dims = {16};
    c.dense_steps = {1, 2, 3};
    c.use_layer_norm = true;
    c.lowrank_rank = 3;
    c.use_neural_pair_jastrow = true;
    c.pair_jastrow_ctx_dim = 4;
    c.pair_jastrow_hidden_dim = 8;
    return c;
  };

  // (a) dense_v without W_o (open-shell)
  {
    auto c = base_cfg();
    c.attn_mode = "dense_v";
    verify_multiref_variant("dense_v_li", li, c, r_li, false, false, true);
  }

  // (b) dense_v + W_o + det_log_weights + envelope_sigma_min=0.05 (closed-shell, metric_chol_LT, negative sigma!)
  {
    auto c = base_cfg();
    c.attn_mode = "dense_v";
    c.use_attn_out_proj = true;
    c.use_det_weights = true;
    c.envelope_sigma_min = 0.05;
    verify_multiref_variant("dense_v_wo_detw_smin_be", be, c, r_be, true, true, true);
    c.pair_jastrow_cutoff = 2.0;
    verify_multiref_variant("local_dense_v_be", be, c, r_be, true, true, true);
  }

  // (c) hybrid (d=0,1 dense_v; d=2 dense_q) + W_o + det_log_weights + sigma_min + no LN + no NJ!
  {
    auto c = base_cfg();
    c.attn_mode = "hybrid";
    c.use_attn_out_proj = true;
    c.use_det_weights = true;
    c.envelope_sigma_min = 0.05;
    c.use_layer_norm = false;
    c.use_neural_pair_jastrow = false;
    NodusFormerWavefunction check_wf(be, c, 99);
    if (check_wf.layout().dense_attn.size() != 3 ||
        !check_wf.layout().dense_attn[0].is_dense_v ||
        !check_wf.layout().dense_attn[1].is_dense_v ||
        check_wf.layout().dense_attn[2].is_dense_v) {
      std::cerr << "[FAIL] hybrid dense_steps={1,2,3} mode schedule wrong\n";
      std::exit(1);
    }
    verify_multiref_variant("hybrid_wo_noln_nonj_be", be, c, r_be, true, false, true);
  }

  // (d) dense_steps = {} (0 dense steps) + dense_v + W_o + det_weights + sigma_min
  {
    auto c = base_cfg();
    c.dense_steps = std::vector<std::size_t>{};
    c.attn_mode = "dense_v";
    c.use_attn_out_proj = true;
    c.use_det_weights = true;
    c.envelope_sigma_min = 0.05;
    verify_multiref_variant("dense0_wo_detw_smin_li", li, c, r_li, true, false, true);
  }

  // (e) hybrid with single dense step {1} -> must use dense_v on d=0
  {
    auto c = base_cfg();
    c.num_layers = 2;
    c.dense_steps = {1};
    c.attn_mode = "hybrid";
    c.use_attn_out_proj = false;
    NodusFormerWavefunction check_wf(li, c, 55);
    if (check_wf.layout().dense_attn.size() != 1 || !check_wf.layout().dense_attn[0].is_dense_v) {
      std::cerr << "[FAIL] hybrid single dense step must use dense_v\n";
      std::exit(1);
    }
    verify_multiref_variant("hybrid_1step_li", li, c, r_li, false, false, true);
  }

  // (f) Excited states (states=2, K=3) + dense_v + W_o + det_weights + sigma_min
  {
    auto c = base_cfg();
    c.determinants = 3;
    c.states = 2;
    c.attn_mode = "dense_v";
    c.use_attn_out_proj = true;
    c.use_det_weights = true;
    c.envelope_sigma_min = 0.05;
    verify_multiref_variant("excited_s2_dense_v_li", li, c, r_li, true, false, false);
  }

  // (g) K=1 + use_det_weights=true + N=1 Hydrogen + dense_v + W_o + sigma_min
  {
    SystemSpec h;
    h.atoms = {Atom{"H", 1, {0.0, 0.0, 0.0}}};
    h.nspins = {1, 0};
    auto c = base_cfg();
    c.determinants = 1;
    c.lowrank_rank = 2;
    c.attn_mode = "dense_v";
    c.use_attn_out_proj = true;
    c.use_det_weights = true;
    c.envelope_sigma_min = 0.05;
    verify_multiref_variant("h1_k1_dense_v_wo_detw", h, c, {0.31, -0.47, 0.23}, true, false, true);
  }

  // (h) Non-isotropic envelope (kDiagonal) with envelope_sigma_min > 0 (clean no-op)
  {
    auto c = base_cfg();
    c.attn_mode = "dense_v";
    c.envelope.kind = EnvelopeKind::kDiagonal;
    c.envelope_sigma_min = 0.05;
    verify_multiref_variant("diag_env_dense_v_li", li, c, r_li, false, false, true);
  }

  // (i) Invalid config rejection (attn_mode, negative/NaN envelope_sigma_min, determinants=0)
  {
    bool threw_mode = false;
    try {
      NodusFormerConfig bad = base_cfg();
      bad.attn_mode = "bogus";
      NodusFormerWavefunction wbad(li, bad, 1);
    } catch (const std::invalid_argument&) {
      threw_mode = true;
    }
    bool threw_sigma = false;
    try {
      NodusFormerConfig bad = base_cfg();
      bad.envelope_sigma_min = -0.1;
      NodusFormerWavefunction wbad(li, bad, 1);
    } catch (const std::invalid_argument&) {
      threw_sigma = true;
    }
    bool threw_det = false;
    try {
      NodusFormerConfig bad = base_cfg();
      bad.determinants = 0;
      NodusFormerWavefunction wbad(li, bad, 1);
    } catch (const std::invalid_argument&) {
      threw_det = true;
    }
    if (!threw_mode || !threw_sigma || !threw_det) {
      std::cerr << "[FAIL] Invalid attn_mode, envelope_sigma_min, or determinants did not throw\n";
      std::exit(1);
    }
    std::printf("[PASS] config_validation        | invalid attn_mode / sigma_min / determinants rejected\n");
  }

  // (j) Scale-locked bilinear backflow (`normalize_lowrank_heads=true`):
  //     FD parity on log/grad/lap/dp/orb_dp + radial orthogonality (<W_k,dW_k>=0, <V_k,dV_k>=0) +
  //     per-det scale invariance + Diag & Kronecker lowrank_v KFAC + excited state!
  {
    auto c = base_cfg();
    c.attn_mode = "dense_v";
    c.use_attn_out_proj = true;
    c.use_det_weights = true;
    c.envelope_sigma_min = 0.05;
    c.normalize_envelope_pi = true;
    c.use_en_jastrow = true;
    c.en_jastrow_init_cusp_frac = 0.5;
    c.feature_layer.zora_features = true;
    c.normalize_lowrank_heads = true;
    c.lowrank_v_kfac_kronecker = false;
    verify_multiref_variant("lrnorm_p0_be", be, c, r_be, true, true, true);

    c.lowrank_v_kfac_kronecker = true;
    verify_multiref_variant("lrnorm_p0_kron_li", li, c, r_li, true, false, true);

    c.determinants = 3;
    c.states = 2;
    verify_multiref_variant("lrnorm_p0_s2_li", li, c, r_li, true, false, false);
  }
}

void test_nodusformer_v2_switches() {
  // Direct 1st & 2nd derivative FD check on `eval_rbf_single_hd` for both profiles down to r=0.05 bohr:
  {
    auto check_profile = [&](auto core_tag, const char* name) {
      constexpr bool kCore = decltype(core_tag)::value;
      double max_d1 = 0.0, max_d2 = 0.0;
      const double h = 1e-5;
      for (double u : {0.0025, 0.0144, 0.04, 0.25, 1.5, 12.0}) {
        for (int k = 0; k < static_cast<int>(kNfNumRbfPerSpin); ++k) {
          double v = 0.0, d1 = 0.0, d2 = 0.0;
          eval_rbf_single_hd<double, kCore>(k, u, v, &d1, &d2);
          const double fd1 = fd4_first([&](double eps) {
            double vt = 0.0;
            eval_rbf_single_hd<double, kCore>(k, u + eps, vt, nullptr, nullptr);
            return vt;
          }, h);
          const double fd2 = fd4_first([&](double eps) {
            double vt = 0.0, d1t = 0.0;
            eval_rbf_single_hd<double, kCore>(k, u + eps, vt, &d1t, nullptr);
            return d1t;
          }, h);
          max_d1 = std::max(max_d1, std::abs(d1 - fd1) / std::max(1.0, std::abs(fd1)));
          max_d2 = std::max(max_d2, std::abs(d2 - fd2) / std::max(1.0, std::abs(fd2)));
        }
      }
      std::printf("[PASS] rbf_profile_%-13s| d1_err=%.2e d2_err=%.2e\n", name, max_d1, max_d2);
      if (max_d1 > 1e-10 || max_d2 > 1e-10) {
        std::cerr << "[FAIL] RBF analytic derivative mismatch for " << name << "\n";
        std::exit(1);
      }
    };
    check_profile(std::false_type{}, "legacy");
    check_profile(std::true_type{}, "core_resolved");
  }

  SystemSpec li;
  li.atoms = {Atom{"Li", 3, {0.0, 0.0, 0.0}}};
  li.nspins = {2, 1};
  const std::vector<double> r_li = {0.42, -0.31, 0.53, -0.61, 0.24, -0.44, 0.19, 0.72, -0.15};

  SystemSpec be;
  be.atoms = {Atom{"Be", 4, {0.0, 0.0, 0.0}}};
  be.nspins = {2, 2};
  // Standard well-conditioned Be coordinates (r_ee ~ 0.57..1.17 bohr) for 4th-order FD < 1e-11.
  const std::vector<double> r_be = {
      0.35, -0.42, 0.28, -0.58, 0.19, -0.37, 0.22, 0.65, -0.18, -0.25, -0.51, 0.49};

  auto base_cfg = []() {
    NodusFormerConfig c;
    c.determinants = 4;
    c.num_layers = 4;
    c.embed_dim = 16;
    c.num_heads = 2;
    c.heads_dim = 6;  // d_a = 12 != d_g = 16 by default
    c.qk_dim = 4;
    c.mlp_hidden_dims = {16};
    c.dense_steps = {1, 2, 3};
    c.use_layer_norm = true;
    c.lowrank_rank = 3;
    c.use_neural_pair_jastrow = true;
    c.pair_jastrow_ctx_dim = 4;
    c.pair_jastrow_hidden_dim = 8;
    return c;
  };

  // (a) A1: pair_rbf_profile = "core_resolved" vs "legacy"
  {
    auto c_leg = base_cfg();
    auto c_core = base_cfg();
    c_core.pair_rbf_profile = "core_resolved";
    NodusFormerWavefunction wf_leg(be, c_leg, 137);
    NodusFormerWavefunction wf_core(be, c_core, 137);
    if (wf_leg.num_params() != wf_core.num_params()) {
      std::cerr << "[FAIL] core_resolved changed parameter count\n";
      std::exit(1);
    }
    wf_core.set_params(wf_leg.params_data());
    core::Arena arena(8ULL << 20);
    const PsiVal p_leg = wf_leg.eval_log_psi(core::ConstMatrixView(r_be.data(), 4, 3), arena);
    const PsiVal p_core = wf_core.eval_log_psi(core::ConstMatrixView(r_be.data(), 4, 3), arena);
    if (std::abs(p_leg.log_abs - p_core.log_abs) < 1e-4) {
      std::cerr << "[FAIL] core_resolved produced nearly identical log_psi to legacy\n";
      std::exit(1);
    }
    verify_multiref_variant("v2_a1_core_rbf_be", be, c_core, r_be, true, false, true, 3e-4);
  }

  // (b) A2: use_l0_residual = true with d_g == d_a (identity skip, zero extra params)
  {
    auto c_base = base_cfg();
    c_base.embed_dim = 12;
    c_base.mlp_hidden_dims = {12};
    c_base.num_heads = 2;
    c_base.heads_dim = 6;  // d_g == d_a == 12
    auto c_id = c_base;
    c_id.use_l0_residual = true;
    NodusFormerWavefunction wf_base(li, c_base, 137);
    NodusFormerWavefunction wf_id(li, c_id, 137);
    if (wf_id.layout().attn_l0.has_res_proj || wf_id.num_params() != wf_base.num_params()) {
      std::cerr << "[FAIL] use_l0_residual (d_g == d_a) must use identity skip with 0 extra params\n";
      std::exit(1);
    }
    wf_id.set_params(wf_base.params_data());
    core::Arena arena(8ULL << 20);
    const PsiVal p_base = wf_base.eval_log_psi(core::ConstMatrixView(r_li.data(), 3, 3), arena);
    const PsiVal p_id = wf_id.eval_log_psi(core::ConstMatrixView(r_li.data(), 3, 3), arena);
    if (std::abs(p_base.log_abs - p_id.log_abs) < 1e-4) {
      std::cerr << "[FAIL] use_l0_residual (d_g == d_a) had no effect\n";
      std::exit(1);
    }
    verify_multiref_variant("v2_a2_l0res_id_li", li, c_id, r_li, true, false, true);
  }

  // (c) A2: use_l0_residual = true with d_g != d_a (learned res_w projection, +d_g*d_a params)
  {
    auto c_base = base_cfg();
    c_base.use_attn_out_proj = true;
    auto c_proj = c_base;
    c_proj.use_l0_residual = true;
    NodusFormerWavefunction wf_base(be, c_base, 137);
    NodusFormerWavefunction wf_proj(be, c_proj, 137);
    if (!wf_proj.layout().attn_l0.has_res_proj ||
        wf_proj.num_params() != wf_base.num_params() + 16 * 12) {
      std::cerr << "[FAIL] use_l0_residual (d_g != d_a) res_w layout/count mismatch\n";
      std::exit(1);
    }
    verify_multiref_variant("v2_a2_l0res_proj_be", be, c_proj, r_be, true, false, true, 5e-4, 42ULL);
    auto c_proj_noln = c_proj;
    c_proj_noln.use_layer_norm = false;
    verify_multiref_variant("v2_a2_l0res_proj_noln", be, c_proj_noln, r_be, false, false, true);
  }

  // (d) A3: use_mb_jastrow = true (mb_jastrow_hidden_dim = 48)
  {
    auto c_base = base_cfg();
    auto c_mbj = c_base;
    c_mbj.use_mb_jastrow = true;
    c_mbj.mb_jastrow_hidden_dim = 48;
    NodusFormerWavefunction wf_base(be, c_base, 137);
    NodusFormerWavefunction wf_mbj(be, c_mbj, 137);
    const std::size_t d_a = c_mbj.num_heads * c_mbj.heads_dim;
    const std::size_t mbj_params = d_a * 48 + 48 + 48;
    if (!wf_mbj.layout().mbj.enabled || wf_mbj.num_params() != wf_base.num_params() + mbj_params) {
      std::cerr << "[FAIL] use_mb_jastrow param layout/count mismatch\n";
      std::exit(1);
    }
    verify_multiref_variant("v2_a3_mbj48_be", be, c_mbj, r_be, true, false, true);
    // Verify mb_jastrow parameters have exact zero orbital-VJP gradient (post-determinant Jastrow).
    core::Arena arena(8ULL << 20);
    std::vector<core::Tensor<double>> orbs;
    std::vector<double> dp_orb(wf_mbj.num_params(), 0.0);
    wf_mbj.eval_orbitals_vjp(
        core::ConstMatrixView(r_be.data(), 4, 3), orbs,
        [](const std::vector<core::Tensor<double>>& o, std::vector<core::Tensor<double>>& cot) {
          cot.resize(o.size());
          for (std::size_t i = 0; i < o.size(); ++i) {
            cot[i].resize(o[i].shape().data(), o[i].rank(), false);
            for (std::size_t k = 0; k < o[i].size(); ++k) cot[i].data()[k] = 1.0;
          }
        },
        dp_orb.data(), arena);
    const auto& mbj = wf_mbj.layout().mbj;
    double max_mbj_orb_g = 0.0;
    for (std::size_t i = 0; i < d_a * 48; ++i) max_mbj_orb_g = std::max(max_mbj_orb_g, std::abs(dp_orb[mbj.w1.off_w + i]));
    for (std::size_t i = 0; i < 48; ++i) max_mbj_orb_g = std::max(max_mbj_orb_g, std::abs(dp_orb[mbj.off_b1 + i]));
    for (std::size_t i = 0; i < 48; ++i) max_mbj_orb_g = std::max(max_mbj_orb_g, std::abs(dp_orb[mbj.w2.off_w + i]));
    if (max_mbj_orb_g != 0.0) {
      std::cerr << "[FAIL] mb_jastrow orbital VJP must be identically 0, got " << max_mbj_orb_g << "\n";
      std::exit(1);
    }
  }

  // (e) Combined NodusFormer v2 (dense_q + A1 core_resolved + A2 use_l0_residual + A3 mb_jastrow(48))
  {
    auto c_v2 = base_cfg();
    c_v2.attn_mode = "dense_q";
    c_v2.embed_dim = 12;
    c_v2.mlp_hidden_dims = {12};
    c_v2.bias_orbitals = true;
    c_v2.envelope_sigma_min = 0.05;
    c_v2.pair_rbf_profile = "core_resolved";
    c_v2.use_l0_residual = true;
    c_v2.use_mb_jastrow = true;
    c_v2.mb_jastrow_hidden_dim = 48;
    verify_multiref_variant("v2_combined_be", be, c_v2, r_be, true, true, true, 3e-4, 42ULL);
  }

  // (f) Invalid v2 config rejection
  {
    bool threw_rbf = false;
    try {
      auto bad = base_cfg();
      bad.pair_rbf_profile = "unknown_profile";
      NodusFormerWavefunction wbad(li, bad, 1);
    } catch (const std::invalid_argument&) {
      threw_rbf = true;
    }
    bool threw_mbj = false;
    try {
      auto bad = base_cfg();
      bad.mb_jastrow_hidden_dim = 0;
      NodusFormerWavefunction wbad(li, bad, 1);
    } catch (const std::invalid_argument&) {
      threw_mbj = true;
    }
    if (!threw_rbf || !threw_mbj) {
      std::cerr << "[FAIL] Invalid pair_rbf_profile or mb_jastrow_hidden_dim did not throw\n";
      std::exit(1);
    }
    std::printf("[PASS] v2_config_validation     | invalid pair_rbf_profile / mb_jastrow_hidden_dim rejected\n");
  }
}

void test_singular_determinants_and_nodal_stability() {
  SystemSpec li;
  li.atoms = {Atom{"Li", 3, {0.0, 0.0, 0.0}}};
  li.nspins = {2, 1};
  const std::size_t N = li.num_electrons();
  const std::size_t D = 3 * N;
  const std::vector<double> r_li = {0.42, -0.31, 0.53, -0.61, 0.24, -0.44, 0.19, 0.72, -0.15};
  core::ConstMatrixView R(r_li.data(), N, 3);
  core::Arena arena(16ULL << 20);

  auto make_small_cfg = [](std::size_t K, std::size_t states = 0) {
    NodusFormerConfig c;
    c.determinants = K;
    c.states = states;
    c.num_layers = 2;
    c.embed_dim = 8;
    c.num_heads = 2;
    c.heads_dim = 4;
    c.qk_dim = 4;
    c.mlp_hidden_dims = {8};
    c.dense_steps = {1};
    c.use_layer_norm = true;
    c.lowrank_rank = 2;
    c.use_neural_pair_jastrow = true;
    c.pair_jastrow_ctx_dim = 4;
    c.pair_jastrow_hidden_dim = 6;
    c.jastrow = JastrowKind::kSimpleEE;
    c.bias_orbitals = true;
    c.attn_mode = "dense_q";
    c.use_det_weights = true;
    return c;
  };

  auto zero_det = [&](std::vector<double>& params, const NodusFormerWavefunction& wf, std::size_t k) {
    const auto& lay = wf.layout();
    const std::size_t k_tot = lay.k_tot;
    const std::size_t rank = wf.config().lowrank_rank;
    for (std::size_t ch = 0; ch < lay.orbital_1e.size(); ++ch) {
      const auto& o1 = lay.orbital_1e[ch];
      for (std::size_t row = 0; row < o1.in_dim; ++row) {
        for (std::size_t j = 0; j < N; ++j) {
          params[o1.off_w + row * (k_tot * N) + k * N + j] = 0.0;
        }
      }
      if (o1.has_bias) {
        for (std::size_t j = 0; j < N; ++j) params[o1.off_b + k * N + j] = 0.0;
      }
      const auto& olr = lay.orbital_lr[ch];
      for (std::size_t row = 0; row < olr.in_dim; ++row) {
        for (std::size_t r = 0; r < rank; ++r) {
          params[olr.off_w + row * (k_tot * rank) + k * rank + r] = 0.0;
        }
      }
    }
    for (std::size_t idx = 0; idx < rank * N; ++idx) {
      params[lay.off_lowrank_v + k * rank * N + idx] = 0.0;
    }
  };

  auto zero_det_col = [&](std::vector<double>& params, const NodusFormerWavefunction& wf,
                          std::size_t k, std::size_t col) {
    const auto& lay = wf.layout();
    const std::size_t k_tot = lay.k_tot;
    const std::size_t rank = wf.config().lowrank_rank;
    for (std::size_t ch = 0; ch < lay.orbital_1e.size(); ++ch) {
      const auto& o1 = lay.orbital_1e[ch];
      for (std::size_t row = 0; row < o1.in_dim; ++row) {
        params[o1.off_w + row * (k_tot * N) + k * N + col] = 0.0;
      }
      if (o1.has_bias) params[o1.off_b + k * N + col] = 0.0;
    }
    for (std::size_t r = 0; r < rank; ++r) {
      params[lay.off_lowrank_v + k * rank * N + r * N + col] = 0.0;
    }
  };

  auto all_finite = [](const double* p, std::size_t n) {
    for (std::size_t i = 0; i < n; ++i) {
      if (!std::isfinite(p[i])) return false;
    }
    return true;
  };

  // (a) Partial-singular (rank-0 det 0 == 0, K=3, use_det_weights=true):
  //     Exact primal, Jet FD, VJP FD, shift-invariant det_log_weights (-1/K), and KFAC parity.
  {
    const std::size_t K = 3;
    NodusFormerWavefunction wf(li, make_small_cfg(K), 101);
    std::vector<double> params(wf.num_params());
    wf.get_params(params.data());
    const auto& lay = wf.layout();
    params[lay.off_det_log_weights + 0] = 0.35;
    params[lay.off_det_log_weights + 1] = -0.25;
    params[lay.off_det_log_weights + 2] = 0.15;
    zero_det(params, wf, 0);
    wf.set_params(params.data());

    const auto orbs = wf.eval_orbitals(R, arena);
    const auto sd0 = core::linalg::slogdet(core::ConstMatrixView(orbs[0].data(), N, N), &arena);
    const auto sd1 = core::linalg::slogdet(core::ConstMatrixView(orbs[0].data() + N * N, N, N), &arena);
    const auto sd2 = core::linalg::slogdet(core::ConstMatrixView(orbs[0].data() + 2 * N * N, N, N), &arena);
    if (sd0.sign != 0.0 || sd1.sign == 0.0 || sd2.sign == 0.0 ||
        !std::isfinite(sd1.logabsdet) || !std::isfinite(sd2.logabsdet)) {
      std::cerr << "[FAIL] partial-singular setup did not produce 1 singular + 2 active dets\n";
      std::exit(1);
    }

    const PsiVal psi_p = wf.eval_log_psi(R, arena);
    std::vector<double> grad(D, 0.0);
    const JetEvalResult jet = wf.eval_jet(R, grad.data(), nullptr, arena);
    std::vector<double> dp(wf.num_params(), 0.0);
    DummyKfac kfac(wf.param_blocks().size());
    const PsiVal psi_g = wf.eval_param_grad(R, dp.data(), nullptr, arena, &kfac);

    if (psi_p.sign_or_phase == 0.0 || !std::isfinite(psi_p.log_abs) ||
        jet.psi.sign_or_phase != psi_p.sign_or_phase ||
        psi_g.sign_or_phase != psi_p.sign_or_phase ||
        std::abs(jet.psi.log_abs - psi_p.log_abs) > 1e-13 ||
        std::abs(psi_g.log_abs - psi_p.log_abs) > 1e-13 ||
        !all_finite(grad.data(), D) || !std::isfinite(jet.lap_log_abs) ||
        !all_finite(dp.data(), dp.size())) {
      std::cerr << "[FAIL] partial-singular (rank-0) primal/jet/vjp mismatch or non-finite\n";
      std::exit(1);
    }

    // Shift-invariant det_log_weights gradient: singular det 0 must have exact grad = -1/K!
    const double dw0 = dp[lay.off_det_log_weights + 0];
    const double dw1 = dp[lay.off_det_log_weights + 1];
    const double dw2 = dp[lay.off_det_log_weights + 2];
    const double inv_k = 1.0 / static_cast<double>(K);
    if (std::abs(dw0 - (-inv_k)) > 1e-13 || std::abs(dw0 + dw1 + dw2) > 1e-13) {
      std::cerr << "[FAIL] partial-singular det_log_weights gradient violated shift invariance: "
                << dw0 << ", " << dw1 << ", " << dw2 << "\n";
      std::exit(1);
    }
    if (kfac.diag_hits[lay.blk_det_log_weights] != 1 ||
        kfac.diag_last[lay.blk_det_log_weights].size() != K ||
        std::abs(kfac.diag_last[lay.blk_det_log_weights][0] - dw0) > 1e-13 ||
        std::abs(kfac.diag_last[lay.blk_det_log_weights][1] - dw1) > 1e-13 ||
        std::abs(kfac.diag_last[lay.blk_det_log_weights][2] - dw2) > 1e-13) {
      std::cerr << "[FAIL] partial-singular KFAC det_log_weights diagonal mismatch\n";
      std::exit(1);
    }

    // Coordinate FD for Jet grad & Laplacian
    const double h_r = 1e-5;
    double fd_lap = 0.0;
    double max_grad_err = 0.0;
    for (std::size_t d = 0; d < D; ++d) {
      auto rp = r_li;
      auto rm = r_li;
      rp[d] += h_r;
      rm[d] -= h_r;
      const double lp = wf.eval_log_psi(core::ConstMatrixView(rp.data(), N, 3), arena).log_abs;
      const double lm = wf.eval_log_psi(core::ConstMatrixView(rm.data(), N, 3), arena).log_abs;
      const double fd_g = (lp - lm) / (2.0 * h_r);
      fd_lap += (lp - 2.0 * psi_p.log_abs + lm) / (h_r * h_r);
      max_grad_err = std::max(max_grad_err, std::abs(grad[d] - fd_g) / std::max(1.0, std::abs(fd_g)));
    }
    const double lap_err = std::abs(jet.lap_log_abs - fd_lap) / std::max(1.0, std::abs(fd_lap));
    if (max_grad_err > 1e-6 || lap_err > 1e-5) {
      std::cerr << "[FAIL] partial-singular Jet FD mismatch: grad=" << max_grad_err
                << " lap=" << lap_err << "\n";
      std::exit(1);
    }

    // Parameter FD across all det_log_weights + representative weights in every branch (incl. det 0)
    const std::size_t rank = wf.config().lowrank_rank;
    std::vector<std::size_t> probe = {
        lay.off_det_log_weights + 0,
        lay.off_det_log_weights + 1,
        lay.off_det_log_weights + 2,
        lay.embed.off_w,
        lay.mlp[0][0].off_w,
        lay.attn_l0.q_w.off_w,
        lay.dense_attn[0].k_w.off_w,
        lay.orbital_1e[0].off_w + 0,                // singular det 0
        lay.orbital_1e[0].off_w + N,                // active det 1
        lay.orbital_1e[0].off_b + 0,                // singular det 0 bias
        lay.orbital_1e[0].off_b + N,                // active det 1 bias
        lay.orbital_lr[0].off_w + 0,                // singular det 0
        lay.orbital_lr[0].off_w + rank,             // active det 1
        lay.off_lowrank_v + 0,                      // singular det 0
        lay.off_lowrank_v + rank * N,               // active det 1
        lay.nj.w1.off_w,
        lay.jas_spec.off_ee_par,
        lay.jas_spec.off_ee_anti,
    };
    const double h_p = 1e-6;
    double max_dp_err = 0.0;
    for (std::size_t idx : probe) {
      std::vector<double> pp = params;
      std::vector<double> pm = params;
      pp[idx] += h_p;
      pm[idx] -= h_p;
      wf.set_params(pp.data());
      const double lp = wf.eval_log_psi(R, arena).log_abs;
      wf.set_params(pm.data());
      const double lm = wf.eval_log_psi(R, arena).log_abs;
      const double fd = (lp - lm) / (2.0 * h_p);
      max_dp_err = std::max(max_dp_err, std::abs(dp[idx] - fd) / std::max(1.0, std::abs(fd)));
    }
    wf.set_params(params.data());
    if (max_dp_err > 1e-6) {
      std::cerr << "[FAIL] partial-singular VJP FD mismatch: max_dp_err=" << max_dp_err << "\n";
      std::exit(1);
    }
    std::printf("[PASS] singular_partial_rank0   | grad=%.2e lap=%.2e dp=%.2e dw0=%.6f\n",
                max_grad_err, lap_err, max_dp_err, dw0);
  }

  // (b) Partial-singular (rank N-1: single zero column in det 0 -> non-zero singular LU):
  //     Verify LU partial inverse does not leak NaNs into Jet or VJP and det_log_weights stay exact.
  {
    const std::size_t K = 3;
    NodusFormerWavefunction wf(li, make_small_cfg(K), 107);
    std::vector<double> params(wf.num_params());
    wf.get_params(params.data());
    const auto& lay = wf.layout();
    params[lay.off_det_log_weights + 0] = -0.4;
    params[lay.off_det_log_weights + 1] = 0.2;
    params[lay.off_det_log_weights + 2] = 0.2;
    zero_det_col(params, wf, 0, 0);
    wf.set_params(params.data());

    const auto orbs = wf.eval_orbitals(R, arena);
    double max_nonzero_a0 = 0.0;
    for (std::size_t i = 0; i < N * N; ++i) {
      max_nonzero_a0 = std::max(max_nonzero_a0, std::abs(orbs[0].data()[i]));
    }
    const auto sd0 = core::linalg::slogdet(core::ConstMatrixView(orbs[0].data(), N, N), &arena);
    if (max_nonzero_a0 < 1e-6 || sd0.sign != 0.0) {
      std::cerr << "[FAIL] rank-(N-1) singular setup failed\n";
      std::exit(1);
    }

    const PsiVal psi_p = wf.eval_log_psi(R, arena);
    std::vector<double> grad(D, 0.0);
    const JetEvalResult jet = wf.eval_jet(R, grad.data(), nullptr, arena);
    std::vector<double> dp(wf.num_params(), 0.0);
    const PsiVal psi_g = wf.eval_param_grad(R, dp.data(), nullptr, arena);
    if (psi_p.sign_or_phase == 0.0 || !std::isfinite(psi_p.log_abs) ||
        std::abs(jet.psi.log_abs - psi_p.log_abs) > 1e-13 ||
        std::abs(psi_g.log_abs - psi_p.log_abs) > 1e-13 ||
        !all_finite(grad.data(), D) || !std::isfinite(jet.lap_log_abs) ||
        !all_finite(dp.data(), dp.size())) {
      std::cerr << "[FAIL] rank-(N-1) partial-singular produced NaN/Inf or primal mismatch\n";
      std::exit(1);
    }

    const double dw0 = dp[lay.off_det_log_weights + 0];
    const double dw1 = dp[lay.off_det_log_weights + 1];
    const double dw2 = dp[lay.off_det_log_weights + 2];
    if (std::abs(dw0 - (-1.0 / 3.0)) > 1e-13 || std::abs(dw0 + dw1 + dw2) > 1e-13) {
      std::cerr << "[FAIL] rank-(N-1) det_log_weights gradient mismatch: "
                << dw0 << ", " << dw1 << ", " << dw2 << "\n";
      std::exit(1);
    }
    const double h_p = 1e-6;
    for (std::size_t k = 0; k < K; ++k) {
      auto pp = params;
      auto pm = params;
      pp[lay.off_det_log_weights + k] += h_p;
      pm[lay.off_det_log_weights + k] -= h_p;
      wf.set_params(pp.data());
      const double lp = wf.eval_log_psi(R, arena).log_abs;
      wf.set_params(pm.data());
      const double lm = wf.eval_log_psi(R, arena).log_abs;
      const double fd = (lp - lm) / (2.0 * h_p);
      if (std::abs(dp[lay.off_det_log_weights + k] - fd) > 1e-7) {
        std::cerr << "[FAIL] rank-(N-1) det_log_weights FD mismatch at k=" << k << "\n";
        std::exit(1);
      }
    }
    std::printf("[PASS] singular_partial_rankNm1 | NaN-free Jet/VJP & exact dw0=%.6f\n", dw0);
  }

  // (c) Multi-state (states=2, K=3, use_det_weights=true):
  //     State 0 partial-singular + State 1 all-singular across eval_states_{log_psi,jet,param_grad}.
  {
    const std::size_t S = 2;
    const std::size_t K = 3;
    NodusFormerWavefunction wf(li, make_small_cfg(K, S), 113);
    std::vector<double> params(wf.num_params());
    wf.get_params(params.data());
    const auto& lay = wf.layout();
    for (std::size_t i = 0; i < S * K; ++i) {
      params[lay.off_det_log_weights + i] = 0.1 * static_cast<double>(i) - 0.25;
    }
    zero_det(params, wf, 0);          // state 0: det 0 singular, dets 1..2 active
    zero_det(params, wf, K + 0);      // state 1: all 3 dets singular
    zero_det(params, wf, K + 1);
    zero_det(params, wf, K + 2);
    wf.set_params(params.data());

    std::vector<PsiVal> states_p(S);
    wf.eval_states_log_psi(R, states_p.data(), arena);

    std::vector<JetEvalResult> jets(S);
    core::Tensor<double> grads({S, D});
    wf.eval_states_jet(R, jets.data(), grads.matrix_view(), core::MatrixView<double>{}, arena);

    std::vector<PsiVal> states_g(S);
    core::Tensor<double> dps({S, wf.num_params()});
    DummyKfac kfac(wf.param_blocks().size());
    wf.eval_states_param_grad(R, states_g.data(), dps.matrix_view(), core::MatrixView<double>{},
                              arena, &kfac);

    // State 0: partial-singular finite + exact -1/K weight grad
    if (states_p[0].sign_or_phase == 0.0 || !std::isfinite(states_p[0].log_abs) ||
        std::abs(jets[0].psi.log_abs - states_p[0].log_abs) > 1e-13 ||
        std::abs(states_g[0].log_abs - states_p[0].log_abs) > 1e-13 ||
        !all_finite(grads.matrix_view().row_ptr(0), D) || !std::isfinite(jets[0].lap_log_abs) ||
        !all_finite(dps.matrix_view().row_ptr(0), wf.num_params())) {
      std::cerr << "[FAIL] multi-state state 0 (partial-singular) mismatch or non-finite\n";
      std::exit(1);
    }
    const double s0_dw0 = dps(0, lay.off_det_log_weights + 0);
    const double s0_dw1 = dps(0, lay.off_det_log_weights + 1);
    const double s0_dw2 = dps(0, lay.off_det_log_weights + 2);
    if (std::abs(s0_dw0 - (-1.0 / 3.0)) > 1e-13 || std::abs(s0_dw0 + s0_dw1 + s0_dw2) > 1e-13) {
      std::cerr << "[FAIL] multi-state state 0 det_log_weights grad mismatch\n";
      std::exit(1);
    }

    // State 1: all-singular -> sign == 0, log_abs == -inf, finite grad/lap/dtheta, 0 weight grads
    auto is_neg_inf = [](double x) { return std::isinf(x) && x < 0.0; };
    if (states_p[1].sign_or_phase != 0.0 || !is_neg_inf(states_p[1].log_abs) ||
        jets[1].psi.sign_or_phase != 0.0 || !is_neg_inf(jets[1].psi.log_abs) ||
        states_g[1].sign_or_phase != 0.0 || !is_neg_inf(states_g[1].log_abs) ||
        !all_finite(grads.matrix_view().row_ptr(1), D) || !std::isfinite(jets[1].lap_log_abs) ||
        !all_finite(dps.matrix_view().row_ptr(1), wf.num_params()) ||
        dps(1, lay.off_det_log_weights + K + 0) != 0.0 ||
        dps(1, lay.off_det_log_weights + K + 1) != 0.0 ||
        dps(1, lay.off_det_log_weights + K + 2) != 0.0) {
      std::cerr << "[FAIL] multi-state state 1 (all-singular) violated zero-psi/finite contract\n";
      std::exit(1);
    }
    std::printf("[PASS] singular_multistate      | state0 partial (-1/3) & state1 all-singular (-inf, NaN-free)\n");
  }

  // (d) Exact nodal cancellation (K=2, non-singular det(A_1) == -det(A_0), sum == 0):
  //     Verify primal, Jet, and VJP emit sign=0, log_abs=-inf, and finite derivatives.
  {
    const std::size_t K = 2;
    auto cfg = make_small_cfg(K);
    cfg.envelope.kind = EnvelopeKind::kNull;
    NodusFormerWavefunction wf(li, cfg, 127);
    std::vector<double> params(wf.num_params());
    wf.get_params(params.data());
    const auto& lay = wf.layout();
    const std::size_t rank = wf.config().lowrank_rank;

    // Equal det_log_weights and A_1 == A_0 with column 0 negated => det(A_1) == -det(A_0).
    params[lay.off_det_log_weights + 0] = 0.2;
    params[lay.off_det_log_weights + 1] = 0.2;
    for (std::size_t ch = 0; ch < lay.orbital_1e.size(); ++ch) {
      const auto& o1 = lay.orbital_1e[ch];
      for (std::size_t row = 0; row < o1.in_dim; ++row) {
        for (std::size_t j = 0; j < N; ++j) {
          const double v = params[o1.off_w + row * (K * N) + 0 * N + j];
          params[o1.off_w + row * (K * N) + 1 * N + j] = (j == 0) ? -v : v;
        }
      }
      if (o1.has_bias) {
        for (std::size_t j = 0; j < N; ++j) {
          const double v = params[o1.off_b + 0 * N + j];
          params[o1.off_b + 1 * N + j] = (j == 0) ? -v : v;
        }
      }
      const auto& olr = lay.orbital_lr[ch];
      for (std::size_t row = 0; row < olr.in_dim; ++row) {
        for (std::size_t r = 0; r < rank; ++r) {
          params[olr.off_w + row * (K * rank) + 1 * rank + r] =
              params[olr.off_w + row * (K * rank) + 0 * rank + r];
        }
      }
    }
    for (std::size_t r = 0; r < rank; ++r) {
      for (std::size_t j = 0; j < N; ++j) {
        const double v = params[lay.off_lowrank_v + 0 * rank * N + r * N + j];
        params[lay.off_lowrank_v + 1 * rank * N + r * N + j] = (j == 0) ? -v : v;
      }
    }
    wf.set_params(params.data());

    const auto orbs = wf.eval_orbitals(R, arena);
    const auto sd0 = core::linalg::slogdet(core::ConstMatrixView(orbs[0].data(), N, N), &arena);
    const auto sd1 = core::linalg::slogdet(core::ConstMatrixView(orbs[0].data() + N * N, N, N), &arena);
    if (sd0.sign == 0.0 || sd1.sign != -sd0.sign ||
        std::abs(sd0.logabsdet - sd1.logabsdet) > 1e-13) {
      std::cerr << "[FAIL] nodal cancellation setup did not yield opposite-sign equal-mag dets\n";
      std::exit(1);
    }

    const PsiVal psi_p = wf.eval_log_psi(R, arena);
    std::vector<double> grad(D, 0.0);
    const JetEvalResult jet = wf.eval_jet(R, grad.data(), nullptr, arena);
    std::vector<double> dp(wf.num_params(), 0.0);
    const PsiVal psi_g = wf.eval_param_grad(R, dp.data(), nullptr, arena);

    auto is_neg_inf = [](double x) { return std::isinf(x) && x < 0.0; };
    if (psi_p.sign_or_phase != 0.0 || !is_neg_inf(psi_p.log_abs) ||
        jet.psi.sign_or_phase != 0.0 || !is_neg_inf(jet.psi.log_abs) ||
        psi_g.sign_or_phase != 0.0 || !is_neg_inf(psi_g.log_abs) ||
        !all_finite(grad.data(), D) || !std::isfinite(jet.lap_log_abs) ||
        !all_finite(dp.data(), dp.size()) ||
        dp[lay.off_det_log_weights + 0] != 0.0 || dp[lay.off_det_log_weights + 1] != 0.0) {
      std::cerr << "[FAIL] exact nodal cancellation violated zero-psi/finite contract\n";
      std::exit(1);
    }
    std::printf("[PASS] singular_nodal_cancel    | non-singular det(A0)+det(A1)==0 -> -inf, NaN-free\n");
  }
}

void test_constructor_validation_guards() {
  SystemSpec he;
  he.atoms = {Atom{"He", 2, {0.0, 0.0, 0.0}}};
  he.nspins = {1, 1};

  auto valid_cfg = []() {
    NodusFormerConfig c;
    c.determinants = 2;
    c.num_layers = 2;
    c.embed_dim = 8;
    c.num_heads = 2;
    c.heads_dim = 4;
    c.qk_dim = 4;
    c.mlp_hidden_dims = {8};
    c.dense_steps = {1};
    c.lowrank_rank = 2;
    c.use_neural_pair_jastrow = true;
    c.pair_jastrow_ctx_dim = 4;
    c.pair_jastrow_hidden_dim = 6;
    return c;
  };

  auto expect_throws = [&](const SystemSpec& sys, const NodusFormerConfig& cfg, const char* label) {
    bool threw = false;
    try {
      NodusFormerWavefunction wf(sys, cfg, 7);
      (void)wf;
    } catch (const std::invalid_argument&) {
      threw = true;
    }
    if (!threw) {
      std::cerr << "[FAIL] NodusFormerWavefunction ctor did not throw for: " << label << "\n";
      std::exit(1);
    }
  };

  // PBC system rejected
  {
    SystemSpec pbc = he;
    pbc.pbc.enabled = true;
    expect_throws(pbc, valid_cfg(), "pbc.enabled=true");
  }
  // Non-standard feature layer rejected
  {
    auto c = valid_cfg();
    c.feature_layer.kind = FeatureLayerKind::kPbc;
    expect_throws(he, c, "FeatureLayerKind::kPbc");
  }
  // Zero architectural dimensions rejected
  { auto c = valid_cfg(); c.embed_dim = 0; expect_throws(he, c, "embed_dim=0"); }
  { auto c = valid_cfg(); c.num_heads = 0; expect_throws(he, c, "num_heads=0"); }
  { auto c = valid_cfg(); c.heads_dim = 0; expect_throws(he, c, "heads_dim=0"); }
  { auto c = valid_cfg(); c.qk_dim = 0; expect_throws(he, c, "qk_dim=0"); }
  { auto c = valid_cfg(); c.mlp_hidden_dims = {8, 0}; expect_throws(he, c, "mlp_hidden_dims has 0"); }
  // Neural pair Jastrow dims required when enabled
  { auto c = valid_cfg(); c.pair_jastrow_ctx_dim = 0; expect_throws(he, c, "pair_jastrow_ctx_dim=0"); }
  { auto c = valid_cfg(); c.pair_jastrow_hidden_dim = 0; expect_throws(he, c, "pair_jastrow_hidden_dim=0"); }
  // Non-finite pair Jastrow scale / non-finite or non-positive r0 rejected
  { auto c = valid_cfg(); c.pair_jastrow_scale = std::numeric_limits<double>::quiet_NaN(); expect_throws(he, c, "pair_jastrow_scale=NaN"); }
  { auto c = valid_cfg(); c.pair_jastrow_scale = std::numeric_limits<double>::infinity(); expect_throws(he, c, "pair_jastrow_scale=+inf"); }
  { auto c = valid_cfg(); c.pair_jastrow_r0 = std::numeric_limits<double>::quiet_NaN(); expect_throws(he, c, "pair_jastrow_r0=NaN"); }
  { auto c = valid_cfg(); c.pair_jastrow_r0 = std::numeric_limits<double>::infinity(); expect_throws(he, c, "pair_jastrow_r0=+inf"); }
  { auto c = valid_cfg(); c.pair_jastrow_r0 = 0.0; expect_throws(he, c, "pair_jastrow_r0=0"); }
  { auto c = valid_cfg(); c.pair_jastrow_r0 = -1.0; expect_throws(he, c, "pair_jastrow_r0<0"); }
  // Unsupported Jastrow and envelope kinds rejected
  { auto c = valid_cfg(); c.jastrow = JastrowKind::kSpatialEE; expect_throws(he, c, "JastrowKind::kSpatialEE"); }
  { auto c = valid_cfg(); c.envelope.kind = EnvelopeKind::kPbcMultiwave; expect_throws(he, c, "EnvelopeKind::kPbcMultiwave"); }
  { auto c = valid_cfg(); c.envelope.kind = EnvelopeKind::kSto; expect_throws(he, c, "EnvelopeKind::kSto (PRE_ORBITAL)"); }
  { auto c = valid_cfg(); c.envelope.kind = EnvelopeKind::kStoPoly; expect_throws(he, c, "EnvelopeKind::kStoPoly (PRE_ORBITAL)"); }

  // Positive control: pair Jastrow dims ignored when neural pair Jastrow is disabled.
  {
    auto c = valid_cfg();
    c.use_neural_pair_jastrow = false;
    c.pair_jastrow_ctx_dim = 0;
    c.pair_jastrow_hidden_dim = 0;
    NodusFormerWavefunction wf(he, c, 7);
    if (wf.layout().nj.enabled) {
      std::cerr << "[FAIL] neural pair Jastrow should be disabled\n";
      std::exit(1);
    }
  }
  std::printf("[PASS] ctor_validation_guards   | all invalid Feature/Jastrow/Envelope/dim/NaN configs rejected\n");
}

}  // namespace

int main() {
  const PairDamping<double> radial(3.5, 2.0);
  for (double u : {0.01, 1.0, 3.9}) {
    const double h = 1e-5;
    const auto r = radial.eval(0.2, u);
    const auto left = radial.eval(0.2, u - h);
    const auto right = radial.eval(0.2, u + h);
    if (std::abs((right.value - left.value) / (2 * h) - r.first) > 1e-8 ||
        std::abs((right.first - left.first) / (2 * h) - r.second) > 1e-7) return 1;
  }
  for (double u : {4.0, 4.1}) {
    const auto r = radial.eval(0.2, u);
    if (r.value != 0.0 || r.first != 0.0 || r.second != 0.0) return 1;
  }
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
    cfg.attn_mode = "dense_q";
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
    cfg.attn_mode = "dense_q";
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
    cfg.attn_mode = "dense_q";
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
    cfg.attn_mode = "dense_q";
    cfg.qk_dim = 8;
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

  // 7. Check the resolved architecture, including the automatic dense schedule.
  {
    SystemSpec he;
    he.atoms = {Atom{"He", 2, {0., 0., 0.}}};
    he.nspins = {1, 1};
    NodusFormerWavefunction wf(he, NodusFormerConfig{}, 42);
    const std::vector<std::size_t> expected_dense{1, 2, 3};
    if (wf.config().embed_dim != 256 || wf.config().num_layers != 4 || wf.config().num_heads != 4 ||
        wf.config().heads_dim != 64 || wf.config().qk_dim != 64 || wf.config().lowrank_rank != 32 ||
        wf.layout().many_body_dim != 256 ||
        wf.layout().dense_steps != expected_dense ||
        wf.config().attn_mode != "dense_v" ||
        !std::all_of(wf.layout().dense_attn.begin(), wf.layout().dense_attn.end(),
                     [](const auto& a) { return a.is_dense_v; }) ||
        wf.config().use_attn_out_proj ||
        wf.config().use_det_weights ||
        wf.config().envelope_sigma_min != 0.0 ||
        wf.config().pair_rbf_profile != "legacy" ||
        wf.config().use_core_rbf() ||
        wf.config().use_l0_residual ||
        wf.config().use_mb_jastrow ||
        wf.config().mb_jastrow_hidden_dim != 48) {
      std::cerr << "[FAIL] default NodusFormer config mismatch\n";
      return 1;
    }
  }

  // 8. Multi-reference sparse-Laplacian upgrade tests (dense_v, hybrid, W_o, det_log_weights, sigma_min)
  test_multiref_upgrades();

  // 9. NodusFormer v2 switches (A1 core_resolved, A2 use_l0_residual, A3 use_mb_jastrow)
  test_nodusformer_v2_switches();

  // 10. Singular determinant / nodal stability (primal, Jet, VJP w/ det_log_weights) & ctor guards
  test_singular_determinants_and_nodal_stability();
  test_constructor_validation_guards();

  // 11. Antithetic determinant mitosis: per-column orthogonality, sphere norm preservation,
  //     symmetric mode=2 velocity copy, and mode=3 Kronecker eigenbasis non-corruption:
  {
    SystemSpec li;
    li.atoms = {Atom{"Li", 3, {0.0, 0.0, 0.0}}, Atom{"H", 1, {0.0, 0.0, 3.0}}};
    li.nspins = {2, 2};
    for (bool lr_kron : {false, true}) {
      for (bool norm_lr : {false, true}) {
        NodusFormerConfig cfg;
        cfg.num_layers = 2;
        cfg.embed_dim = 12;
        cfg.num_heads = 2;
        cfg.heads_dim = 6;
        cfg.qk_dim = 6;
        cfg.mlp_hidden_dims = {12};
        cfg.dense_steps = {1};
        cfg.lowrank_rank = 4;
        cfg.determinants = 4;
        cfg.bias_orbitals = true;
        cfg.use_det_weights = true;
        cfg.lowrank_v_kfac_kronecker = lr_kron;
        cfg.normalize_lowrank_heads = norm_lr;

        NodusFormerWavefunction wf(li, cfg, 2026);
        const std::size_t P = wf.num_params();
        const auto& lay = wf.layout();
        const auto& blks = wf.param_blocks();
        const std::size_t K = cfg.determinants;
        const std::size_t R = cfg.lowrank_rank;
        const std::size_t ne = li.num_electrons();
        const std::size_t d_a = lay.many_body_dim;
        const std::size_t d_g = cfg.embed_dim;

        std::vector<double> p0(P);
        wf.get_params(p0.data());
        // Inject 10,000x column scale disparity across columns of parent det 0 `orbital_lr/0`
        // to verify per-column orthogonalization & RMS scaling:
        const std::size_t olr0_off = lay.orbital_lr[0].off_w;
        for (std::size_t r = 0; r < d_a; ++r) {
          p0[olr0_off + r * (K * R) + 0 * R + 0] *= 100.0;
          p0[olr0_off + r * (K * R) + 0 * R + 1] *= 0.01;
        }
        p0[lay.off_det_log_weights + 0] = 0.5;
        p0[lay.off_det_log_weights + 1] = 0.1;
        p0[lay.off_det_log_weights + 2] = -0.1;
        p0[lay.off_det_log_weights + 3] = -50.0;
        wf.set_params(p0.data());

        const auto plan = NodusFormerWavefunction::plan_det_mitosis(
            {0.60, 0.25, 0.1499, 0.0001}, 2.0e-3, 0.05, 2, 98765ULL);
        if (!plan.applied || plan.parents.size() != 1 || plan.parents[0] != 0 ||
            plan.children[0] != 3) {
          std::cerr << "[FAIL] plan_det_mitosis parent/child pairing mismatch\n";
          return 1;
        }

        // (a) Mode 0: verify per-column `<w_d - w_p, w_0> == 0`, equal col norms, and sphere norm
        // preservation when `normalize_lowrank_heads == true`:
        std::vector<double> p_split = p0;
        NodusFormerWavefunction::apply_det_mitosis_f64(li, cfg, lay, blks, p_split.data(), plan, 0);
        for (std::size_t ch = 0; ch < lay.orbital_lr.size(); ++ch) {
          const std::size_t off = lay.orbital_lr[ch].off_w;
          for (std::size_t m = 0; m < R; ++m) {
            double n0_2 = 0.0, np_2 = 0.0, nd_2 = 0.0, dz_2 = 0.0, dot = 0.0;
            for (std::size_t r = 0; r < d_a; ++r) {
              const double w0 = p0[off + r * (K * R) + 0 * R + m];
              const double wp = p_split[off + r * (K * R) + 0 * R + m];
              const double wd = p_split[off + r * (K * R) + 3 * R + m];
              const double dz = 0.5 * (wd - wp);
              n0_2 += w0 * w0;
              np_2 += wp * wp;
              nd_2 += wd * wd;
              dz_2 += dz * dz;
              dot += dz * w0;
            }
            if (std::abs(dot) > 1.0e-12 * n0_2) {
              std::cerr << "[FAIL] per-column orthogonality violated on col " << m << "\n";
              return 1;
            }
            if (std::abs(np_2 - nd_2) > 1.0e-12 * np_2) {
              std::cerr << "[FAIL] parent/child column norm symmetry violated\n";
              return 1;
            }
            const double expected_rel =
                norm_lr ? (0.05 / std::sqrt(1.0 + 0.05 * 0.05)) : 0.05;
            const double actual_rel = std::sqrt(dz_2 / n0_2);
            if (std::abs(actual_rel - expected_rel) > 1.0e-12) {
              std::cerr << "[FAIL] per-column relative perturbation mismatch: " << actual_rel
                        << " vs " << expected_rel << "\n";
              return 1;
            }
            if (norm_lr && std::abs(np_2 - n0_2) > 1.0e-12 * n0_2) {
              std::cerr << "[FAIL] sphere rotation failed to preserve column norm\n";
              return 1;
            }
          }
        }

        // (b) Mode 2 (velocity): symmetric copy `v_d == v_p` on orbital/LR/env + zeroed `alpha[0,3]`:
        std::vector<double> vel(P);
        for (std::size_t i = 0; i < P; ++i) vel[i] = 0.01 * static_cast<double>(i + 1);
        const std::vector<double> vel_orig = vel;
        NodusFormerWavefunction::apply_det_mitosis_f64(li, cfg, lay, blks, vel.data(), plan, 2);
        if (vel[lay.off_det_log_weights + 0] != 0.0 || vel[lay.off_det_log_weights + 3] != 0.0 ||
            vel[lay.off_det_log_weights + 1] != vel_orig[lay.off_det_log_weights + 1]) {
          std::cerr << "[FAIL] mode=2 alpha velocity handling mismatch\n";
          return 1;
        }
        for (std::size_t r = 0; r < d_a; ++r) {
          for (std::size_t m = 0; m < R; ++m) {
            const double vp = vel[olr0_off + r * (K * R) + 0 * R + m];
            const double vd = vel[olr0_off + r * (K * R) + 3 * R + m];
            const double v0 = vel_orig[olr0_off + r * (K * R) + 0 * R + m];
            if (vp != v0 || vd != v0) {
              std::cerr << "[FAIL] mode=2 failed symmetric parent->child velocity copy\n";
              return 1;
            }
          }
        }

        // (c) Mode 3 (`ekfac_diag_ema`): must NEVER touch Kronecker blocks (`orbital_1e` w & b,
        // `orbital_lr`, and Kronecker `lowrank_v`), while copying `Diagonal` blocks (`env_1e.pi`,
        // `det_log_weights`, and non-Kronecker `lowrank_v`):
        std::vector<double> ek_diag(P);
        for (std::size_t i = 0; i < P; ++i) ek_diag[i] = 1.0 + static_cast<double>(i);
        const std::vector<double> ek_orig = ek_diag;
        NodusFormerWavefunction::apply_det_mitosis_f64(li, cfg, lay, blks, ek_diag.data(), plan, 3);
        for (const auto& o1 : lay.orbital_1e) {
          for (std::size_t i = 0; i < d_g * K * ne; ++i) {
            if (ek_diag[o1.off_w + i] != ek_orig[o1.off_w + i]) {
              std::cerr << "[FAIL] mode=3 corrupted orbital_1e weight Kronecker eigenbasis\n";
              return 1;
            }
          }
          for (std::size_t i = 0; i < K * ne; ++i) {
            if (ek_diag[o1.off_b + i] != ek_orig[o1.off_b + i]) {
              std::cerr << "[FAIL] mode=3 corrupted orbital_1e bias Kronecker eigenbasis\n";
              return 1;
            }
          }
        }
        for (const auto& olr : lay.orbital_lr) {
          for (std::size_t i = 0; i < d_a * K * R; ++i) {
            if (ek_diag[olr.off_w + i] != ek_orig[olr.off_w + i]) {
              std::cerr << "[FAIL] mode=3 corrupted orbital_lr Kronecker eigenbasis\n";
              return 1;
            }
          }
        }
        for (std::size_t j = 0; j < R * ne; ++j) {
          const double got = ek_diag[lay.off_lowrank_v + 3 * (R * ne) + j];
          const double want = lr_kron ? ek_orig[lay.off_lowrank_v + 3 * (R * ne) + j]
                                      : ek_orig[lay.off_lowrank_v + 0 * (R * ne) + j];
          if (got != want) {
            std::cerr << "[FAIL] mode=3 lowrank_v Kronecker/Diagonal handling mismatch\n";
            return 1;
          }
        }
        if (ek_diag[lay.off_det_log_weights + 3] != ek_orig[lay.off_det_log_weights + 0]) {
          std::cerr << "[FAIL] mode=3 failed to copy Diagonal det_log_weights curvature\n";
          return 1;
        }
      }
    }
  }

  // 12. Stage 3.2c layer_primitives.hpp regression check: RMSNorm + RBF + Jet/VJP FD parity
  {
    SystemSpec he;
    he.atoms = {Atom{"He", 2, {0.0, 0.0, 0.0}}};
    he.nspins = {1, 1};
    NodusFormerConfig cfg;
    cfg.num_layers = 2;
    cfg.embed_dim = 8;
    cfg.num_heads = 2;
    cfg.heads_dim = 4;
    cfg.qk_dim = 4;
    cfg.mlp_hidden_dims = {8};
    cfg.dense_steps = {1};
    cfg.use_layer_norm = true;
    cfg.lowrank_rank = 2;
    cfg.determinants = 2;
    cfg.pair_rbf_profile = "core_resolved";

    NodusFormerWavefunction wf(he, cfg, 31415ULL);
    core::Arena arena(8ULL << 20);
    const double r_he[6] = {0.35, -0.22, 0.41, -0.28, 0.49, -0.19};
    core::ConstMatrixView R(r_he, 2, 3);
    std::vector<double> grad(6, 0.0), dp(wf.num_params(), 0.0);
    const auto jr = wf.eval_jet(R, grad.data(), nullptr, arena);
    const auto pv = wf.eval_param_grad(R, dp.data(), nullptr, arena);
    if (!std::isfinite(jr.lap_log_abs) || std::abs(jr.psi.log_abs - pv.log_abs) > 1e-13) {
      std::cerr << "[FAIL] Stage 3.2c NodusFormer layer_primitives parity mismatch\n";
      return 1;
    }
    std::vector<double> params(wf.num_params());
    wf.get_params(params.data());
    const double h_p = 1e-6;
    for (std::size_t idx : {wf.layout().norm_a0.off, wf.layout().norm_g[0].off,
                            wf.layout().attn_l0.pair_w.off_w}) {
      auto pp = params, pm = params;
      pp[idx] += h_p;
      pm[idx] -= h_p;
      wf.set_params(pp.data());
      const double lp = wf.eval_log_psi(R, arena).log_abs;
      wf.set_params(pm.data());
      const double lm = wf.eval_log_psi(R, arena).log_abs;
      const double fd = (lp - lm) / (2.0 * h_p);
      if (std::abs(dp[idx] - fd) > 1e-6) {
        std::cerr << "[FAIL] Stage 3.2c NodusFormer VJP FD mismatch at param " << idx << "\n";
        return 1;
      }
    }
    std::printf("[PASS] Stage 3.2c layer_primitives parity (NodusFormer)\n");
  }

  std::printf("ALL CPU NODUSFORMER PARITY & METRIC TESTS PASSED!\n");
  return 0;
}
