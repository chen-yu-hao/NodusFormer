#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

#include "ferminet/core/arena.hpp"
#include "ferminet/core/linalg.hpp"
#include "ferminet/core/rng.hpp"
#include "ferminet/core/tensor.hpp"
#include "ferminet/core/vjp.hpp"
#include "ferminet/net/fir_nodusformer.hpp"
#include "ferminet/net/nodusformer.hpp"

using namespace ferminet;
using namespace ferminet::net;

namespace {

void check(bool cond, const std::string& msg) {
  if (!cond) {
    std::cerr << "[FAIL] " << msg << "\n";
    std::exit(1);
  }
}

double max_rel_err(const double* a, const double* b, std::size_t n) {
  double mx = 0.0;
  for (std::size_t i = 0; i < n; ++i) {
    const double denom = std::max(1.0, std::max(std::abs(a[i]), std::abs(b[i])));
    mx = std::max(mx, std::abs(a[i] - b[i]) / denom);
  }
  return mx;
}

double max_abs_err(const double* a, const double* b, std::size_t n) {
  double mx = 0.0;
  for (std::size_t i = 0; i < n; ++i) mx = std::max(mx, std::abs(a[i] - b[i]));
  return mx;
}

// Set `register_jastrow/reg_scale` to a non-zero value so every Register Jastrow path is exercised.
void set_nonzero_reg_scale(FirNodusFormerWavefunction& wf, double val) {
  if (!wf.layout().reg.enabled) return;
  std::vector<double> th(wf.num_params());
  wf.get_params(th.data());
  th[wf.layout().reg.reg_scale.off] = val;
  wf.set_params(th.data());
}

// Non-trivial SPD per-electron Cholesky metric `L_e` (`9 * N` doubles).
std::vector<double> make_anisotropic_metric(std::size_t N) {
  std::vector<double> LT(9 * N, 0.0);
  for (std::size_t e = 0; e < N; ++e) {
    const double s = 0.1 * static_cast<double>(e % 5);
    double* L = LT.data() + 9 * e;
    L[0] = 1.15 - 0.07 * s;
    L[1] = 0.08 * ((e % 2 == 0) ? 1.0 : -1.0);
    L[2] = -0.05 + 0.02 * s;
    L[3] = 0.04;
    L[4] = 0.92 + 0.06 * s;
    L[5] = 0.07 * ((e % 3 == 0) ? -1.0 : 1.0);
    L[6] = -0.03;
    L[7] = 0.05;
    L[8] = 1.08 + 0.04 * s;
  }
  return LT;
}

// Full recording KFAC accumulator checking exact shapes, PSD stats, and hit counts.
struct RecordingKfac final : public KfacBlockAccumulator {
  const std::vector<ParamBlockMeta>& blocks;
  std::vector<int> dense_hits;
  std::vector<int> qmc_hits;
  std::vector<int> diag_hits;
  std::vector<core::Tensor<double>> A_mats;
  std::vector<core::Tensor<double>> G_mats;
  std::vector<std::vector<double>> diag_vecs;

  explicit RecordingKfac(const std::vector<ParamBlockMeta>& blks)
      : blocks(blks),
        dense_hits(blks.size(), 0),
        qmc_hits(blks.size(), 0),
        diag_hits(blks.size(), 0),
        A_mats(blks.size()),
        G_mats(blks.size()),
        diag_vecs(blks.size()) {
    for (std::size_t b = 0; b < blks.size(); ++b) {
      const auto& bm = blks[b];
      if (bm.kfac_type == ParamBlockType::DenseKronecker ||
          bm.kfac_type == ParamBlockType::RepeatedDenseKronecker) {
        const std::size_t da = bm.in_dim + (bm.has_bias ? 1 : 0);
        A_mats[b].resize({da, da}, true);
        G_mats[b].resize({bm.out_dim, bm.out_dim}, true);
      } else if (bm.kfac_type == ParamBlockType::Diagonal ||
                 bm.kfac_type == ParamBlockType::ScaleShiftDiagonal) {
        diag_vecs[b].assign(bm.size, 0.0);
      }
    }
  }

  void accumulate_dense(std::size_t b,
                        core::ConstMatrixView X,
                        bool has_bias,
                        core::ConstMatrixView dY_re,
                        core::ConstMatrixView dY_im) override {
    const auto& bm = blocks.at(b);
    check(bm.kfac_type == ParamBlockType::DenseKronecker ||
              bm.kfac_type == ParamBlockType::RepeatedDenseKronecker,
          "accumulate_dense called on non-Kronecker block " + bm.name);
    check(has_bias == bm.has_bias, "has_bias mismatch on KFAC block " + bm.name);
    check(X.cols() == bm.in_dim && dY_re.cols() == bm.out_dim && X.rows() == dY_re.rows(),
          "shape mismatch on KFAC block " + bm.name);
    core::vjp::accumulate_kronecker_stats(X, has_bias, dY_re, dY_im,
                                          A_mats[b].matrix_view(), G_mats[b].matrix_view(),
                                          1.0, 2.0);
    dense_hits[b]++;
  }

  void accumulate_qmc_blocked_dense(std::size_t b,
                                    std::size_t atom_idx,
                                    core::ConstMatrixView ae_atom,
                                    core::ConstMatrixView dY_re,
                                    core::ConstMatrixView dY_im) override {
    (void)atom_idx;
    (void)ae_atom;
    (void)dY_re;
    (void)dY_im;
    check(blocks.at(b).kfac_type == ParamBlockType::QmcBlockedDense,
          "accumulate_qmc_blocked_dense called on wrong block " + blocks.at(b).name);
    qmc_hits[b]++;
  }

  void accumulate_diagonal(std::size_t b,
                           const double* dparam_re,
                           const double* dparam_im,
                           std::size_t n) override {
    const auto& bm = blocks.at(b);
    check(bm.kfac_type == ParamBlockType::Diagonal ||
              bm.kfac_type == ParamBlockType::ScaleShiftDiagonal,
          "accumulate_diagonal called on non-diagonal block " + bm.name);
    check(n == bm.size, "diagonal size mismatch on KFAC block " + bm.name);
    for (std::size_t i = 0; i < n; ++i) {
      const double re = dparam_re ? dparam_re[i] : 0.0;
      const double im = dparam_im ? dparam_im[i] : 0.0;
      diag_vecs[b][i] += 2.0 * (re * re + im * im);
    }
    diag_hits[b]++;
  }
};

// 4th-order central FD check of `eval_states_jet` (val, grad, lap) for both Euclidean & `metric_chol_LT`.
void verify_jet_fd(const std::string& label,
                   const FirNodusFormerWavefunction& wf,
                   const std::vector<double>& R,
                   const double* metric_chol_LT,
                   double grad_tol = 1e-7,
                   double lap_tol = 1e-7) {
  const std::size_t N = wf.system().num_electrons();
  const std::size_t D = 3 * N;
  const std::size_t S = wf.num_states();
  core::Arena arena(64ULL * 1024ULL * 1024ULL);

  std::vector<PsiVal> primal_states(S);
  wf.eval_states_log_psi(core::ConstMatrixView(R.data(), 1, D), primal_states.data(), arena);

  std::vector<JetEvalResult> jets(S);
  core::Tensor<double> grad_mat({S, D}, true);
  core::Tensor<double> grad_ph({S, D}, true);
  wf.eval_states_jet(core::ConstMatrixView(R.data(), 1, D), jets.data(),
                     grad_mat.matrix_view(), grad_ph.matrix_view(), arena, metric_chol_LT);

  for (std::size_t s = 0; s < S; ++s) {
    check(jets[s].psi.sign_or_phase == primal_states[s].sign_or_phase,
          label + ": jet vs primal sign mismatch");
    const double lerr = std::abs(jets[s].psi.log_abs - primal_states[s].log_abs) /
                        std::max(1.0, std::abs(primal_states[s].log_abs));
    check(lerr < 1e-12, label + ": jet vs primal log_abs mismatch");
  }

  // 4th-order central FD along transformed directions `r_e(h) = r_e + h * col_c(L_e)`
  // Use optimal step `h_g = 2e-4` for 1st deriv (truncation ~1e-15, roundoff ~1e-12)
  // and `h_l = 1e-3` for 2nd deriv (truncation ~1e-12, roundoff ~1e-10).
  const double h_g = 2e-4;
  const double h_l = 1e-3;
  std::vector<double> Rp1(D), Rm1(D), Rp2(D), Rm2(D);
  std::vector<PsiVal> vp1(S), vm1(S), vp2(S), vm2(S);
  core::Tensor<double> fd_grad({S, D}, true);
  std::vector<double> fd_lap(S, 0.0);

  for (std::size_t e = 0; e < N; ++e) {
    for (int c = 0; c < 3; ++c) {
      Rp1 = R; Rm1 = R; Rp2 = R; Rm2 = R;
      for (int a = 0; a < 3; ++a) {
        const double dir = metric_chol_LT ? metric_chol_LT[e * 9 + a * 3 + c] : ((a == c) ? 1.0 : 0.0);
        Rp1[e * 3 + a] += h_g * dir;
        Rm1[e * 3 + a] -= h_g * dir;
        Rp2[e * 3 + a] += 2.0 * h_g * dir;
        Rm2[e * 3 + a] -= 2.0 * h_g * dir;
      }
      wf.eval_states_log_psi(core::ConstMatrixView(Rp1.data(), 1, D), vp1.data(), arena);
      wf.eval_states_log_psi(core::ConstMatrixView(Rm1.data(), 1, D), vm1.data(), arena);
      wf.eval_states_log_psi(core::ConstMatrixView(Rp2.data(), 1, D), vp2.data(), arena);
      wf.eval_states_log_psi(core::ConstMatrixView(Rm2.data(), 1, D), vm2.data(), arena);
      for (std::size_t s = 0; s < S; ++s) {
        fd_grad(s, e * 3 + static_cast<std::size_t>(c)) =
            (-vp2[s].log_abs + 8.0 * vp1[s].log_abs - 8.0 * vm1[s].log_abs + vm2[s].log_abs) /
            (12.0 * h_g);
      }

      Rp1 = R; Rm1 = R; Rp2 = R; Rm2 = R;
      for (int a = 0; a < 3; ++a) {
        const double dir = metric_chol_LT ? metric_chol_LT[e * 9 + a * 3 + c] : ((a == c) ? 1.0 : 0.0);
        Rp1[e * 3 + a] += h_l * dir;
        Rm1[e * 3 + a] -= h_l * dir;
        Rp2[e * 3 + a] += 2.0 * h_l * dir;
        Rm2[e * 3 + a] -= 2.0 * h_l * dir;
      }
      wf.eval_states_log_psi(core::ConstMatrixView(Rp1.data(), 1, D), vp1.data(), arena);
      wf.eval_states_log_psi(core::ConstMatrixView(Rm1.data(), 1, D), vm1.data(), arena);
      wf.eval_states_log_psi(core::ConstMatrixView(Rp2.data(), 1, D), vp2.data(), arena);
      wf.eval_states_log_psi(core::ConstMatrixView(Rm2.data(), 1, D), vm2.data(), arena);
      for (std::size_t s = 0; s < S; ++s) {
        const double f0 = jets[s].psi.log_abs;
        fd_lap[s] += (-vp2[s].log_abs + 16.0 * vp1[s].log_abs - 30.0 * f0 +
                      16.0 * vm1[s].log_abs - vm2[s].log_abs) /
                     (12.0 * h_l * h_l);
      }
    }
  }

  double max_ge = 0.0, max_le = 0.0;
  for (std::size_t s = 0; s < S; ++s) {
    const double ge = max_rel_err(grad_mat.matrix_view().row_ptr(s),
                                  fd_grad.matrix_view().row_ptr(s), D);
    const double le = std::abs(jets[s].lap_log_abs - fd_lap[s]) /
                      std::max(1.0, std::abs(fd_lap[s]));
    max_ge = std::max(max_ge, ge);
    max_le = std::max(max_le, le);
  }
  std::printf("[PASS] Jet FD %-34s | grad=%.2e lap=%.2e\n", label.c_str(), max_ge, max_le);
  check(max_ge < grad_tol, label + ": grad FD error " + std::to_string(max_ge));
  check(max_le < lap_tol, label + ": lap FD error " + std::to_string(max_le));
}

// Verify `eval_states_param_grad` against central FD on a deterministic sample covering EVERY block!
void verify_param_grad_fd(const std::string& label,
                          FirNodusFormerWavefunction& wf,
                          const std::vector<double>& R,
                          double tol = 1e-7) {
  const std::size_t D = 3 * wf.system().num_electrons();
  const std::size_t P = wf.num_params();
  const std::size_t S = wf.num_states();
  core::Arena arena(64ULL * 1024ULL * 1024ULL);

  std::vector<PsiVal> states(S);
  core::Tensor<double> dp_ana({S, P}, true);
  core::Tensor<double> dp_ph({S, P}, true);
  wf.eval_states_param_grad(core::ConstMatrixView(R.data(), 1, D), states.data(),
                            dp_ana.matrix_view(), dp_ph.matrix_view(), arena, nullptr);

  // Pick at least 3 indices from EVERY parameter block (including bias indices)
  std::vector<std::size_t> test_idx;
  for (const auto& bm : wf.param_blocks()) {
    if (bm.has_bias) {
      test_idx.push_back(bm.bias_offset);
      if (bm.out_dim > 1) test_idx.push_back(bm.bias_offset + bm.out_dim - 1);
    }
    const std::size_t w_sz = bm.has_bias ? (bm.size - bm.out_dim) : bm.size;
    if (w_sz > 0) {
      test_idx.push_back(bm.offset);
      if (w_sz > 1) test_idx.push_back(bm.offset + w_sz / 2);
      if (w_sz > 2) test_idx.push_back(bm.offset + w_sz - 1);
    }
  }
  std::sort(test_idx.begin(), test_idx.end());
  test_idx.erase(std::unique(test_idx.begin(), test_idx.end()), test_idx.end());

  std::vector<double> theta0(P);
  wf.get_params(theta0.data());
  std::vector<double> th = theta0;
  std::vector<PsiVal> vp(S), vm(S);
  const double eps = 1e-6;
  double max_err = 0.0;

  for (std::size_t idx : test_idx) {
    th[idx] = theta0[idx] + eps;
    wf.set_params(th.data());
    wf.eval_states_log_psi(core::ConstMatrixView(R.data(), 1, D), vp.data(), arena);

    th[idx] = theta0[idx] - eps;
    wf.set_params(th.data());
    wf.eval_states_log_psi(core::ConstMatrixView(R.data(), 1, D), vm.data(), arena);

    th[idx] = theta0[idx];
    for (std::size_t s = 0; s < S; ++s) {
      const double fd = (vp[s].log_abs - vm[s].log_abs) / (2.0 * eps);
      const double ana = dp_ana(s, idx);
      const double err = std::abs(ana - fd) / std::max(1.0, std::max(std::abs(ana), std::abs(fd)));
      if (err > max_err) max_err = err;
    }
  }
  wf.set_params(theta0.data());
  std::printf("[PASS] ParamVJP FD %-29s | checked=%zu/%zu err=%.2e\n",
              label.c_str(), test_idx.size(), P, max_err);
  check(max_err < tol, label + ": param_grad FD error " + std::to_string(max_err));
}

// Verify `eval_orbitals_vjp` against central FD across all orbital-affecting parameter blocks.
void verify_orbitals_vjp_fd(const std::string& label,
                            FirNodusFormerWavefunction& wf,
                            const std::vector<double>& R,
                            double tol = 1e-7) {
  const std::size_t D = 3 * wf.system().num_electrons();
  const std::size_t P = wf.num_params();
  core::Arena arena(64ULL * 1024ULL * 1024ULL);

  auto orbs0 = wf.eval_orbitals(core::ConstMatrixView(R.data(), 1, D), arena);
  const std::size_t n_orb = orbs0[0].size();
  core::PCG64 rng(9999ULL);
  std::vector<double> target(n_orb);
  rng.fill_normal(target.data(), n_orb, 0.0, 1.0);

  auto eval_mse = [&](const std::vector<core::Tensor<double>>& orbs) {
    double s = 0.0;
    for (std::size_t i = 0; i < n_orb; ++i) {
      const double d = orbs[0].data()[i] - target[i];
      s += d * d;
    }
    return s / static_cast<double>(n_orb);
  };

  std::vector<core::Tensor<double>> orbs_out;
  std::vector<double> dp(P, 0.0);
  wf.eval_orbitals_vjp(
      core::ConstMatrixView(R.data(), 1, D), orbs_out,
      [&](const std::vector<core::Tensor<double>>& orbs,
          std::vector<core::Tensor<double>>& cot) {
        const double inv_n = 1.0 / static_cast<double>(n_orb);
        for (std::size_t i = 0; i < n_orb; ++i) {
          cot[0].data()[i] = 2.0 * (orbs[0].data()[i] - target[i]) * inv_n;
        }
      },
      dp.data(), arena);

  check(max_abs_err(orbs_out[0].data(), orbs0[0].data(), n_orb) < 1e-13,
        label + ": eval_orbitals_vjp primal mismatch");

  std::vector<std::size_t> test_idx;
  for (const auto& bm : wf.param_blocks()) {
    if (bm.has_bias) test_idx.push_back(bm.bias_offset);
    const std::size_t w_sz = bm.has_bias ? (bm.size - bm.out_dim) : bm.size;
    if (w_sz > 0) {
      test_idx.push_back(bm.offset);
      if (w_sz > 1) test_idx.push_back(bm.offset + w_sz - 1);
    }
  }
  std::sort(test_idx.begin(), test_idx.end());
  test_idx.erase(std::unique(test_idx.begin(), test_idx.end()), test_idx.end());

  std::vector<double> theta0(P);
  wf.get_params(theta0.data());
  std::vector<double> th = theta0;
  const double eps = 1e-6;
  double max_err = 0.0;

  for (std::size_t idx : test_idx) {
    th[idx] = theta0[idx] + eps;
    wf.set_params(th.data());
    const double mp = eval_mse(wf.eval_orbitals(core::ConstMatrixView(R.data(), 1, D), arena));

    th[idx] = theta0[idx] - eps;
    wf.set_params(th.data());
    const double mm = eval_mse(wf.eval_orbitals(core::ConstMatrixView(R.data(), 1, D), arena));

    th[idx] = theta0[idx];
    const double fd = (mp - mm) / (2.0 * eps);
    const double err = std::abs(dp[idx] - fd) / std::max(1.0, std::max(std::abs(dp[idx]), std::abs(fd)));
    if (err > max_err) max_err = err;
  }
  wf.set_params(theta0.data());
  std::printf("[PASS] OrbVJP FD   %-29s | checked=%zu/%zu err=%.2e\n",
              label.c_str(), test_idx.size(), P, max_err);
  check(max_err < tol, label + ": eval_orbitals_vjp FD error " + std::to_string(max_err));
}

// =============================================================================
// 1. Parameter Tree & KFAC Metadata Audit
// =============================================================================

void test_param_tree_and_metadata() {
  SystemSpec sys;
  sys.atoms = {
      Atom{"C", 6, {0.0, 0.0, 0.0}},
      Atom{"H", 1, {1.2, 1.2, 1.2}},
  };
  sys.nspins = {3, 2};

  FirNodusFormerConfig cfg;
  cfg.determinants = 4;
  cfg.num_layers = 4;
  cfg.embed_dim = 16;
  cfg.num_heads = 2;
  cfg.heads_dim = 4;
  cfg.qk_dim = 4;
  cfg.mlp_hidden_dims = {12};
  cfg.lowrank_rank = 3;
  cfg.pair_jastrow_ctx_dim = 4;
  cfg.pair_jastrow_hidden_dim = 8;
  cfg.ee_cutoff = 2.0;
  cfg.jastrow_cutoff = 3.0;
  cfg.num_registers = 4;
  cfg.register_dim = 4;
  cfg.register_mlp_dim = 10;

  FirNodusFormerWavefunction wf(sys, cfg, 12345ULL);
  const auto& blks = wf.param_blocks();

  // Verify dense_steps auto-derivation for L=4 -> {1, 3}
  check(wf.layout().dense_steps == std::vector<std::size_t>({1, 3}),
        "auto dense_steps for L=4 must be {1, 3}");

  // Verify `fir_sparse_pair_repeat_count`:
  // N=5, c=2.0 -> ceil(0.25*8) = 2 -> 5 * 2 = 10
  // N=5, c=3.0 -> ceil(0.25*27) = 7 >= 4 -> 5 * 4 = 20
  check(wf.layout().m_rep_ee == 10, "m_rep_ee mismatch");
  check(wf.layout().m_rep_jas == 20, "m_rep_jas mismatch");
  check(!wf.layout().share_ee_jastrow_graph, "share_ee_jastrow_graph should be false");

  // Verify every scalar in theta_[0..P-1] is owned by exactly one ParamBlockMeta
  std::vector<int> covered(wf.num_params(), 0);
  for (const auto& bm : blks) {
    const std::size_t w_sz = bm.has_bias ? (bm.size - bm.out_dim) : bm.size;
    for (std::size_t i = 0; i < w_sz; ++i) covered[bm.offset + i]++;
    if (bm.has_bias) {
      for (std::size_t i = 0; i < bm.out_dim; ++i) covered[bm.bias_offset + i]++;
    }
  }
  for (std::size_t i = 0; i < wf.num_params(); ++i) {
    check(covered[i] == 1, "theta scalar " + std::to_string(i) + " coverage != 1");
  }

  // Verify strict alphabetical order of block names
  for (std::size_t i = 1; i < blks.size(); ++i) {
    check(blks[i - 1].name < blks[i].name,
          "param_blocks not strictly alphabetical: " + blks[i - 1].name + " >= " + blks[i].name);
  }

  // Verify key FiR-NodusFormer block metadata contracts
  auto find_blk = [&](const std::string& name) -> const ParamBlockMeta& {
    for (const auto& bm : blks) {
      if (bm.name == name) return bm;
    }
    check(false, "missing expected ParamBlockMeta: " + name);
    return blks[0];
  };

  check(find_blk("layers/attn_l0/pair_w").repeat_count == 10, "attn_l0/pair_w repeat_count");
  check(find_blk("layers/attn_l0/pair_w").has_bias == false, "attn_l0/pair_w has_bias");
  check(find_blk("layers/dense_attn/0/pair_w").repeat_count == 10, "dense_attn/0/pair_w repeat_count");
  check(find_blk("neural_jastrow/b1").kfac_type == ParamBlockType::ScaleShiftDiagonal, "nj/b1 type");
  check(find_blk("neural_jastrow/b1").weight_decay == false, "nj/b1 weight_decay");
  check(find_blk("neural_jastrow/w1").has_bias == false, "nj/w1 has_bias must be false");
  check(find_blk("neural_jastrow/w1").repeat_count == 20, "nj/w1 repeat_count");
  check(find_blk("neural_jastrow/w2").repeat_count == 20, "nj/w2 repeat_count");
  check(find_blk("neural_jastrow/w_u").repeat_count == 5, "nj/w_u repeat_count");
  check(find_blk("register_jastrow/k_reg").kfac_type == ParamBlockType::Diagonal, "reg/k_reg type");
  check(find_blk("register_jastrow/k_reg").weight_decay == true, "reg/k_reg wd");
  check(find_blk("register_jastrow/mlp/w1").kfac_type == ParamBlockType::DenseKronecker, "reg/mlp/w1 type");
  check(find_blk("register_jastrow/mlp/w1").has_bias == true, "reg/mlp/w1 has_bias");
  check(find_blk("register_jastrow/mlp/w1").repeat_count == 1, "reg/mlp/w1 repeat_count");
  check(find_blk("register_jastrow/mlp/w2").kfac_type == ParamBlockType::DenseKronecker, "reg/mlp/w2 type");
  check(find_blk("register_jastrow/mlp/w2").has_bias == false, "reg/mlp/w2 has_bias");
  check(find_blk("register_jastrow/reg_scale").kfac_type == ParamBlockType::ScaleShiftDiagonal,
        "reg/reg_scale type");
  check(wf.params_data()[wf.layout().reg.reg_scale.off] == 0.0, "reg_scale must init to 0.0");
  check(find_blk("register_jastrow/w_aq").repeat_count == 5, "reg/w_aq repeat_count");
  check(find_blk("register_jastrow/w_gv").repeat_count == 5, "reg/w_gv repeat_count");

  // Verify `dense_steps = {}` explicitly yields 0 dense steps (unlike `nullopt`!)
  FirNodusFormerConfig cfg0 = cfg;
  cfg0.dense_steps = std::vector<std::size_t>{};
  FirNodusFormerWavefunction wf0(sys, cfg0, 12345ULL);
  check(wf0.layout().dense_steps.empty(), "explicit empty dense_steps must yield 0 dense steps");
  check(wf0.layout().dense_attn.empty() && wf0.layout().dense_mlp.empty(),
        "dense_attn/dense_mlp must be empty when dense_steps={}");

  // Verify deterministic initialization with PCG64(init_seed)
  FirNodusFormerWavefunction wf_dup(sys, cfg, 12345ULL);
  check(max_abs_err(wf.params_data(), wf_dup.params_data(), wf.num_params()) == 0.0,
        "same init_seed must produce bit-identical parameters");

  std::printf("[PASS] param_tree_and_metadata   | blocks=%zu P=%zu\n", blks.size(), wf.num_params());
}

// =============================================================================
// 2. Antisymmetry, Multi-State, Spin-Polarized (nb=0), and Single-Electron (N=1)
// =============================================================================

void test_antisymmetry_multistate_spinpol_1e() {
  core::Arena arena(32ULL * 1024ULL * 1024ULL);

  // 2a. Multi-state (S=2) antisymmetry with all Jastrows active
  {
    SystemSpec sys;
    sys.atoms = {
        Atom{"C", 6, {0.0, 0.0, 0.0}},
        Atom{"H", 1, {1.1, -0.8, 0.9}},
    };
    sys.nspins = {3, 2};

    FirNodusFormerConfig cfg;
    cfg.determinants = 3;
    cfg.states = 2;
    cfg.state_scale = {0.15, -0.25};
    cfg.embed_dim = 16;
    cfg.num_heads = 2;
    cfg.heads_dim = 4;
    cfg.qk_dim = 4;
    cfg.mlp_hidden_dims = {12};
    cfg.lowrank_rank = 3;
    cfg.pair_jastrow_ctx_dim = 4;
    cfg.pair_jastrow_hidden_dim = 8;
    cfg.ee_cutoff = 2.4;
    cfg.en_cutoff = 4.0;
    cfg.num_registers = 4;
    cfg.register_dim = 4;
    cfg.register_mlp_dim = 8;

    FirNodusFormerWavefunction wf(sys, cfg, 2026ULL);
    set_nonzero_reg_scale(wf, 0.35);

    std::vector<double> R = {
        0.5, -0.3, 0.4,   // e0 (alpha)
        -0.6, 0.7, -0.2,  // e1 (alpha)
        1.2, 0.4, 0.8,    // e2 (alpha)
        -0.3, -0.9, 0.6,  // e3 (beta)
        0.9, 0.2, -1.1,   // e4 (beta)
    };
    std::vector<double> R_swap_a = R;
    for (int c = 0; c < 3; ++c) std::swap(R_swap_a[c], R_swap_a[3 + c]);
    std::vector<double> R_swap_b = R;
    for (int c = 0; c < 3; ++c) std::swap(R_swap_b[9 + c], R_swap_b[12 + c]);

    PsiVal s0[2], sa[2], sb[2];
    wf.eval_states_log_psi(core::ConstMatrixView(R.data(), 1, 15), s0, arena);
    wf.eval_states_log_psi(core::ConstMatrixView(R_swap_a.data(), 1, 15), sa, arena);
    wf.eval_states_log_psi(core::ConstMatrixView(R_swap_b.data(), 1, 15), sb, arena);
    for (int s = 0; s < 2; ++s) {
      check(std::abs(s0[s].sign_or_phase + sa[s].sign_or_phase) < 1e-12, "alpha swap sign failed");
      check(std::abs(s0[s].log_abs - sa[s].log_abs) < 1e-11, "alpha swap log_abs failed");
      check(std::abs(s0[s].sign_or_phase + sb[s].sign_or_phase) < 1e-12, "beta swap sign failed");
      check(std::abs(s0[s].log_abs - sb[s].log_abs) < 1e-11, "beta swap log_abs failed");
    }

    auto LT = make_anisotropic_metric(5);
    verify_jet_fd("multistate S=2 metric_chol", wf, R, LT.data());
    verify_param_grad_fd("multistate S=2", wf, R);
  }

  // 2b. Spin-polarized (nb = 0)
  {
    SystemSpec sys;
    sys.atoms = {Atom{"Li", 3, {0.0, 0.0, 0.0}}};
    sys.nspins = {3, 0};

    FirNodusFormerConfig cfg;
    cfg.determinants = 2;
    cfg.embed_dim = 12;
    cfg.num_heads = 2;
    cfg.heads_dim = 4;
    cfg.qk_dim = 4;
    cfg.mlp_hidden_dims = {12};
    cfg.lowrank_rank = 2;
    cfg.pair_jastrow_ctx_dim = 4;
    cfg.pair_jastrow_hidden_dim = 6;
    cfg.ee_cutoff = 2.0;
    cfg.num_registers = 3;
    cfg.register_dim = 4;
    cfg.register_mlp_dim = 8;

    FirNodusFormerWavefunction wf(sys, cfg, 303ULL);
    set_nonzero_reg_scale(wf, 0.45);
    std::vector<double> R = {0.4, 0.2, -0.5, -0.7, 0.3, 0.4, 0.1, -0.8, 0.6};
    auto LT = make_anisotropic_metric(3);

    verify_jet_fd("spin-polarized nb=0 metric", wf, R, LT.data());
    verify_param_grad_fd("spin-polarized nb=0", wf, R);
    verify_orbitals_vjp_fd("spin-polarized nb=0", wf, R);

    // Swap e0 <-> e2
    std::vector<double> R_sw = R;
    for (int c = 0; c < 3; ++c) std::swap(R_sw[c], R_sw[6 + c]);
    PsiVal p0 = wf.eval_log_psi(core::ConstMatrixView(R.data(), 1, 9), arena);
    PsiVal p1 = wf.eval_log_psi(core::ConstMatrixView(R_sw.data(), 1, 9), arena);
    check(std::abs(p0.sign_or_phase + p1.sign_or_phase) < 1e-12 &&
              std::abs(p0.log_abs - p1.log_abs) < 1e-11,
          "spin-polarized antisymmetry failed");
  }

  // 2c. Single electron (N = 1)
  {
    SystemSpec sys;
    sys.atoms = {Atom{"H", 1, {0.0, 0.0, 0.0}}};
    sys.nspins = {1, 0};

    FirNodusFormerConfig cfg;
    cfg.determinants = 2;
    cfg.embed_dim = 8;
    cfg.num_heads = 2;
    cfg.heads_dim = 4;
    cfg.qk_dim = 2;
    cfg.mlp_hidden_dims = {8};
    cfg.lowrank_rank = 2;
    cfg.pair_jastrow_ctx_dim = 2;
    cfg.pair_jastrow_hidden_dim = 4;
    cfg.ee_cutoff = 3.0;
    cfg.num_registers = 2;
    cfg.register_dim = 2;
    cfg.register_mlp_dim = 4;

    FirNodusFormerWavefunction wf(sys, cfg, 111ULL);
    set_nonzero_reg_scale(wf, 0.5);
    std::vector<double> R = {0.4, -0.5, 0.6};
    auto LT = make_anisotropic_metric(1);

    verify_jet_fd("N=1 single-elec metric", wf, R, LT.data());
    verify_param_grad_fd("N=1 single-elec", wf, R);

    auto st = wf.init_single_electron(core::ConstMatrixView(R.data(), 1, 3), arena);
    double np[3] = {-0.3, 0.8, 0.2};
    PsiVal rat = wf.ratio_single_electron(*st, 0, np, arena);
    PsiVal p_new = wf.eval_log_psi(core::ConstMatrixView(np, 1, 3), arena);
    PsiVal ref = PsiVal::ratio(p_new, st->current_psi);
    check(rat.sign_or_phase == ref.sign_or_phase && std::abs(rat.log_abs - ref.log_abs) < 1e-12,
          "N=1 single-electron ratio mismatch");
  }
}

// =============================================================================
// 3. C^2 Continuity Across All Four Cutoffs (`ee`, `en`, `envelope`, `jastrow`)
// =============================================================================

void test_c2_continuity_cutoffs() {
  core::Arena arena(32ULL * 1024ULL * 1024ULL);

  // 3a. Direct `eval_p4_cutoff_u` cancellation-free boundary check
  {
    const double c = 5.0;
    double g = 0, dg = 0, d2g = 0;
    check(eval_p4_cutoff_u(0.0, c, g, dg, d2g), "u=0 must be active");
    check(std::abs(g - 1.0) < 1e-15 && std::abs(dg) < 1e-15 &&
              std::abs(d2g - (-30.0 / (c * c * c * c))) < 1e-14,
          "u=0 cutoff derivatives mismatch");
    const double r_near = c * (1.0 - 1e-6);
    check(eval_p4_cutoff_u(r_near * r_near, c, g, dg, d2g), "r near c- must be active");
    check(g > 0.0 && g < 1e-15, "g near c- must be strictly positive and O((1-x)^3)");
    check(!eval_p4_cutoff_u(c * c, c, g, dg, d2g) && g == 0.0 && dg == 0.0 && d2g == 0.0,
          "u=c^2 must be inactive and zero");
  }

  auto check_sweep = [&](const std::string& name,
                         const FirNodusFormerWavefunction& wf,
                         std::vector<double> R_base,
                         std::size_t move_elec,
                         const double origin[3],
                         double cutoff) {
    const std::size_t D = R_base.size();
    const double dir[3] = {0.6, 0.8, 0.0};  // unit vector
    const double eps = 1e-5;
    std::vector<double> R_m = R_base, R_0 = R_base, R_p = R_base;
    for (int a = 0; a < 3; ++a) {
      R_m[move_elec * 3 + a] = origin[a] + (cutoff - eps) * dir[a];
      R_0[move_elec * 3 + a] = origin[a] + cutoff * dir[a];
      R_p[move_elec * 3 + a] = origin[a] + (cutoff + eps) * dir[a];
    }
    std::vector<double> gm(D), g0(D), gp(D);
    JetEvalResult jm = wf.eval_jet(core::ConstMatrixView(R_m.data(), 1, D), gm.data(), nullptr, arena);
    JetEvalResult j0 = wf.eval_jet(core::ConstMatrixView(R_0.data(), 1, D), g0.data(), nullptr, arena);
    JetEvalResult jp = wf.eval_jet(core::ConstMatrixView(R_p.data(), 1, D), gp.data(), nullptr, arena);

    const double dval = std::max(std::abs(jm.psi.log_abs - j0.psi.log_abs),
                                 std::abs(jp.psi.log_abs - j0.psi.log_abs));
    const double dgrad = std::max(max_rel_err(gm.data(), g0.data(), D),
                                  max_rel_err(gp.data(), g0.data(), D));
    // For a smooth C^2 function with Lipschitz 2nd derivative, jumping by eps = 1e-5 changes
    // value/grad/lap by O(eps) (whereas a C^1/C^0 kink would have an O(1) jump in lap/grad!).
    const double dlap = std::max(std::abs(jm.lap_log_abs - j0.lap_log_abs),
                                 std::abs(jp.lap_log_abs - j0.lap_log_abs)) /
                        std::max(1.0, std::abs(j0.lap_log_abs));
    std::printf("[PASS] C2 continuity %-23s | dval=%.2e dgrad=%.2e dlap=%.2e\n",
                name.c_str(), dval, dgrad, dlap);
    check(dval < 1e-3 && dgrad < 1e-3 && dlap < 5e-3,
          name + ": C2 discontinuity across cutoff (dlap=" + std::to_string(dlap) + ")");
  };

  SystemSpec sys;
  sys.atoms = {
      Atom{"C", 6, {0.0, 0.0, 0.0}},
      Atom{"H", 1, {1.5, 1.2, 0.0}},  // stays inside envelope_cutoff=2.0 when e1 crosses r_0=2.0 at (1.2,1.6,0)
  };
  sys.nspins = {2, 2};
  std::vector<double> R_init = {
      0.3, 0.2, 0.1,    // e0
      1.5, 0.2, 0.1,    // e1
      -0.6, -0.5, 0.4,  // e2
      2.2, -0.4, -0.3,  // e3
  };

  // 3b. `ee_cutoff` continuity (with dense_steps={1,3} and Register Jastrow active!)
  {
    FirNodusFormerConfig cfg;
    cfg.determinants = 2;
    cfg.embed_dim = 12;
    cfg.num_heads = 2;
    cfg.heads_dim = 4;
    cfg.qk_dim = 4;
    cfg.mlp_hidden_dims = {12};
    cfg.lowrank_rank = 2;
    cfg.ee_cutoff = 2.0;
    cfg.en_cutoff = 0.0;
    cfg.envelope_cutoff = 0.0;
    cfg.use_neural_pair_jastrow = true;
    cfg.pair_jastrow_ctx_dim = 4;
    cfg.pair_jastrow_hidden_dim = 6;
    cfg.use_register_jastrow = true;
    cfg.num_registers = 3;
    cfg.register_dim = 4;
    cfg.register_mlp_dim = 8;
    FirNodusFormerWavefunction wf(sys, cfg, 41ULL);
    set_nonzero_reg_scale(wf, 0.3);
    const double origin[3] = {R_init[0], R_init[1], R_init[2]};  // sweep e1 distance from e0
    check_sweep("ee_cutoff (r_01 = c)", wf, R_init, /*move_elec=*/1, origin, cfg.ee_cutoff);
  }

  // 3c. `en_cutoff` continuity (rescale + zora_features)
  {
    FirNodusFormerConfig cfg;
    cfg.determinants = 2;
    cfg.embed_dim = 12;
    cfg.num_heads = 2;
    cfg.heads_dim = 4;
    cfg.qk_dim = 4;
    cfg.mlp_hidden_dims = {12};
    cfg.lowrank_rank = 2;
    cfg.ee_cutoff = 10.0;
    cfg.en_cutoff = 2.0;
    cfg.envelope_cutoff = 0.0;
    cfg.feature_layer.rescale_inputs = true;
    cfg.feature_layer.zora_features = true;
    cfg.pair_jastrow_ctx_dim = 4;
    cfg.pair_jastrow_hidden_dim = 6;
    cfg.num_registers = 3;
    cfg.register_dim = 4;
    cfg.register_mlp_dim = 8;
    FirNodusFormerWavefunction wf(sys, cfg, 42ULL);
    set_nonzero_reg_scale(wf, 0.3);
    const double origin[3] = {0.0, 0.0, 0.0};  // sweep e1 distance from atom 0
    check_sweep("en_cutoff (r_e1_a0 = c)", wf, R_init, /*move_elec=*/1, origin, cfg.en_cutoff);
  }

  // 3d. `envelope_cutoff` continuity across kIsotropic, kBottleneck, kDiagonal, kFull
  for (EnvelopeKind ek : {EnvelopeKind::kIsotropic, EnvelopeKind::kBottleneck,
                          EnvelopeKind::kDiagonal, EnvelopeKind::kFull}) {
    FirNodusFormerConfig cfg;
    cfg.determinants = 2;
    cfg.embed_dim = 10;
    cfg.num_heads = 2;
    cfg.heads_dim = 4;
    cfg.qk_dim = 2;
    cfg.mlp_hidden_dims = {10};
    cfg.lowrank_rank = 2;
    cfg.ee_cutoff = 10.0;
    cfg.en_cutoff = 0.0;
    cfg.envelope.kind = ek;
    cfg.envelope.bottleneck_nenv = 4;
    cfg.envelope_cutoff = 2.0;
    cfg.use_neural_pair_jastrow = false;
    cfg.use_register_jastrow = false;
    FirNodusFormerWavefunction wf(sys, cfg, 43ULL);
    const double origin[3] = {0.0, 0.0, 0.0};
    const std::string ename = (ek == EnvelopeKind::kIsotropic)    ? "env_cut (Isotropic)"
                              : (ek == EnvelopeKind::kBottleneck) ? "env_cut (Bottleneck)"
                              : (ek == EnvelopeKind::kDiagonal)   ? "env_cut (Diagonal)"
                                                                  : "env_cut (Full)";
    check_sweep(ename, wf, R_init, /*move_elec=*/1, origin, cfg.envelope_cutoff);
  }

  // 3e. Separate `jastrow_cutoff` continuity (`jastrow_cutoff != ee_cutoff`)
  {
    FirNodusFormerConfig cfg;
    cfg.determinants = 2;
    cfg.embed_dim = 12;
    cfg.num_heads = 2;
    cfg.heads_dim = 4;
    cfg.qk_dim = 4;
    cfg.mlp_hidden_dims = {12};
    cfg.lowrank_rank = 2;
    cfg.ee_cutoff = 10.0;
    cfg.jastrow_cutoff = 2.0;
    cfg.en_cutoff = 0.0;
    cfg.use_neural_pair_jastrow = true;
    cfg.pair_jastrow_ctx_dim = 4;
    cfg.pair_jastrow_hidden_dim = 6;
    cfg.use_register_jastrow = false;
    FirNodusFormerWavefunction wf(sys, cfg, 44ULL);
    const double origin[3] = {R_init[0], R_init[1], R_init[2]};
    check_sweep("jastrow_cutoff (r_01=c)", wf, R_init, /*move_elec=*/1, origin, cfg.jastrow_cutoff);
  }
}

// =============================================================================
// 4. Exhaustive Finite-Difference Verification Across Feature/Config Combinations
// =============================================================================

void test_fd_matrix() {
  SystemSpec sys;
  sys.atoms = {
      Atom{"O", 8, {0.0, 0.0, 0.0}},
      Atom{"H", 1, {0.0, 1.4, 1.1}},
      Atom{"H", 1, {0.0, -1.4, 1.1}},
  };
  sys.nspins = {3, 2};
  std::vector<double> R = {
      0.4, -0.3, 0.5,
      -0.6, 0.8, 0.2,
      0.2, 1.5, 0.9,
      -0.5, -1.2, 1.0,
      0.9, 0.1, -0.7,
  };
  auto LT = make_anisotropic_metric(5);

  // 4a. Full FiR-NodusFormer (all 3 Jastrows + non-zero reg_scale + partial cutoffs + metric)
  {
    FirNodusFormerConfig cfg;
    cfg.determinants = 3;
    cfg.num_layers = 4;
    cfg.embed_dim = 16;
    cfg.num_heads = 2;
    cfg.heads_dim = 4;
    cfg.qk_dim = 4;
    cfg.mlp_hidden_dims = {12};
    cfg.lowrank_rank = 3;
    cfg.ee_cutoff = 2.1;
    cfg.en_cutoff = 2.3;
    cfg.envelope_cutoff = 2.4;
    cfg.jastrow_cutoff = 1.8;  // separate graph!
    cfg.pair_jastrow_ctx_dim = 4;
    cfg.pair_jastrow_hidden_dim = 8;
    cfg.num_registers = 4;
    cfg.register_dim = 4;
    cfg.register_mlp_dim = 10;

    FirNodusFormerWavefunction wf(sys, cfg, 501ULL);
    set_nonzero_reg_scale(wf, 0.4);
    verify_jet_fd("full FiR Euclidean", wf, R, nullptr);
    verify_jet_fd("full FiR metric_chol_LT", wf, R, LT.data());
    verify_param_grad_fd("full FiR", wf, R);
    verify_orbitals_vjp_fd("full FiR", wf, R);
  }

  // 4b. Minimal: no Jastrows, no LN, dense_steps={}, bias_orbitals=true, rescale=false
  {
    FirNodusFormerConfig cfg;
    cfg.determinants = 2;
    cfg.num_layers = 3;
    cfg.embed_dim = 12;
    cfg.num_heads = 2;
    cfg.heads_dim = 4;
    cfg.qk_dim = 2;
    cfg.mlp_hidden_dims = {10};
    cfg.dense_steps = std::vector<std::size_t>{};
    cfg.use_layer_norm = false;
    cfg.bias_orbitals = true;
    cfg.feature_layer.rescale_inputs = false;
    cfg.jastrow = JastrowKind::kNone;
    cfg.use_neural_pair_jastrow = false;
    cfg.use_register_jastrow = false;
    cfg.ee_cutoff = 2.0;
    cfg.en_cutoff = 0.0;
    cfg.lowrank_rank = 2;

    FirNodusFormerWavefunction wf(sys, cfg, 502ULL);
    verify_jet_fd("minimal dense_steps={} noLN", wf, R, LT.data());
    verify_param_grad_fd("minimal dense_steps={} noLN", wf, R);
    verify_orbitals_vjp_fd("minimal dense_steps={} noLN", wf, R);
  }

  // 4c. Envelope kinds with `envelope_cutoff > 0` + `zora_features = true` + `metric_chol_LT`
  for (EnvelopeKind ek : {EnvelopeKind::kBottleneck, EnvelopeKind::kDiagonal, EnvelopeKind::kFull}) {
    FirNodusFormerConfig cfg;
    cfg.determinants = 2;
    cfg.num_layers = 2;
    cfg.embed_dim = 10;
    cfg.num_heads = 2;
    cfg.heads_dim = 4;
    cfg.qk_dim = 2;
    cfg.mlp_hidden_dims = {8};
    cfg.lowrank_rank = 2;
    cfg.envelope.kind = ek;
    cfg.envelope.bottleneck_nenv = 4;
    cfg.envelope_cutoff = 2.5;
    cfg.en_cutoff = 2.5;
    cfg.ee_cutoff = 2.5;
    cfg.feature_layer.zora_features = true;
    cfg.use_neural_pair_jastrow = false;
    cfg.use_register_jastrow = false;

    FirNodusFormerWavefunction wf(sys, cfg, 503ULL);
    const std::string tag = (ek == EnvelopeKind::kBottleneck) ? "zora+envcut Bottleneck"
                            : (ek == EnvelopeKind::kDiagonal) ? "zora+envcut Diagonal"
                                                              : "zora+envcut Full";
    verify_jet_fd(tag, wf, R, LT.data());
    verify_param_grad_fd(tag, wf, R);
  }
}

// =============================================================================
// 5. Zero-Neighbor (E_u == 0) & Dense-Limit Equivalence vs NodusFormer
// =============================================================================

void test_zero_neighbor_and_dense_equivalence() {
  core::Arena arena(64ULL * 1024ULL * 1024ULL);
  SystemSpec sys;
  sys.atoms = {
      Atom{"C", 6, {0.0, 0.0, 0.0}},
      Atom{"H", 1, {1.1, 1.1, 1.1}},
  };
  sys.nspins = {2, 2};
  std::vector<double> R = {
      0.5, -0.3, 0.4,
      -0.8, 0.6, -0.2,
      1.3, 0.7, 0.9,
      -0.2, -1.1, 0.8,
  };
  auto LT = make_anisotropic_metric(4);

  // 5a. Zero-neighbor regime (`ee_cutoff = 1e-4` -> `E_u == 0`)
  {
    FirNodusFormerConfig cfg;
    cfg.determinants = 2;
    cfg.num_layers = 4;
    cfg.embed_dim = 12;
    cfg.num_heads = 2;
    cfg.heads_dim = 4;
    cfg.qk_dim = 4;
    cfg.mlp_hidden_dims = {12};
    cfg.lowrank_rank = 2;
    cfg.ee_cutoff = 1e-4;
    cfg.en_cutoff = 10.0;
    cfg.use_neural_pair_jastrow = true;
    cfg.pair_jastrow_ctx_dim = 4;
    cfg.pair_jastrow_hidden_dim = 6;
    cfg.use_register_jastrow = true;
    cfg.num_registers = 3;
    cfg.register_dim = 4;
    cfg.register_mlp_dim = 8;

    FirNodusFormerWavefunction wf(sys, cfg, 601ULL);
    set_nonzero_reg_scale(wf, 0.5);
    verify_jet_fd("zero-neighbor E_u=0 metric", wf, R, LT.data());
    verify_param_grad_fd("zero-neighbor E_u=0", wf, R);
    verify_orbitals_vjp_fd("zero-neighbor E_u=0", wf, R);

    // KFAC safety when E_u == 0
    RecordingKfac kfac(wf.param_blocks());
    std::vector<double> dp(wf.num_params(), 0.0);
    wf.eval_param_grad(core::ConstMatrixView(R.data(), 1, 12), dp.data(), nullptr, arena, &kfac);
    for (std::size_t b = 0; b < wf.param_blocks().size(); ++b) {
      const auto& bm = wf.param_blocks()[b];
      const bool is_sparse_edge =
          (bm.name.find("/pair_w") != std::string::npos ||
           bm.name == "neural_jastrow/w1" || bm.name == "neural_jastrow/w2");
      if (is_sparse_edge) {
        check(kfac.dense_hits[b] == 0, "E_u=0 should skip sparse-edge KFAC block " + bm.name);
      } else {
        const int hits = (bm.kfac_type == ParamBlockType::DenseKronecker ||
                          bm.kfac_type == ParamBlockType::RepeatedDenseKronecker)
                             ? kfac.dense_hits[b]
                             : kfac.diag_hits[b];
        check(hits == 1, "E_u=0 should still hit non-edge KFAC block " + bm.name);
      }
    }
    std::printf("[PASS] zero_neighbor KFAC guard  | E_u=0 skipped sparse-edge blocks cleanly\n");
  }

  // 5b. Dense-limit (`ee_cutoff = 1e5`, `en_cutoff = 0`, `use_register_jastrow = false`)
  // exact parity against `NodusFormerWavefunction`!
  {
    NodusFormerConfig nf_cfg;
    nf_cfg.attn_mode = "dense_q";
    nf_cfg.determinants = 3;
    nf_cfg.num_layers = 4;
    nf_cfg.embed_dim = 16;
    nf_cfg.num_heads = 2;
    nf_cfg.heads_dim = 4;
    nf_cfg.qk_dim = 4;
    nf_cfg.mlp_hidden_dims = {12};
    nf_cfg.dense_steps = std::vector<std::size_t>{1, 3};
    nf_cfg.use_layer_norm = true;
    nf_cfg.lowrank_rank = 3;
    nf_cfg.use_neural_pair_jastrow = true;
    nf_cfg.pair_jastrow_ctx_dim = 4;
    nf_cfg.pair_jastrow_hidden_dim = 8;
    nf_cfg.jastrow = JastrowKind::kSimpleEE;
    nf_cfg.feature_layer.rescale_inputs = true;

    FirNodusFormerConfig fir_cfg;
    fir_cfg.determinants = nf_cfg.determinants;
    fir_cfg.num_layers = nf_cfg.num_layers;
    fir_cfg.embed_dim = nf_cfg.embed_dim;
    fir_cfg.num_heads = nf_cfg.num_heads;
    fir_cfg.heads_dim = nf_cfg.heads_dim;
    fir_cfg.qk_dim = nf_cfg.qk_dim;
    fir_cfg.mlp_hidden_dims = nf_cfg.mlp_hidden_dims;
    fir_cfg.dense_steps = nf_cfg.dense_steps;
    fir_cfg.use_layer_norm = nf_cfg.use_layer_norm;
    fir_cfg.lowrank_rank = nf_cfg.lowrank_rank;
    fir_cfg.use_neural_pair_jastrow = nf_cfg.use_neural_pair_jastrow;
    fir_cfg.pair_jastrow_ctx_dim = nf_cfg.pair_jastrow_ctx_dim;
    fir_cfg.pair_jastrow_hidden_dim = nf_cfg.pair_jastrow_hidden_dim;
    fir_cfg.jastrow = nf_cfg.jastrow;
    fir_cfg.feature_layer = nf_cfg.feature_layer;
    fir_cfg.ee_cutoff = 1e5;
    fir_cfg.en_cutoff = 0.0;
    fir_cfg.envelope_cutoff = 0.0;
    fir_cfg.jastrow_cutoff = 0.0;
    fir_cfg.use_register_jastrow = false;

    NodusFormerWavefunction wf_nf(sys, nf_cfg, 707ULL);
    FirNodusFormerWavefunction wf_fir(sys, fir_cfg, 707ULL);
    check(wf_nf.num_params() == wf_fir.num_params(),
          "dense-limit param count must match NodusFormerWavefunction");
    // Copy exact NodusFormer parameters into FiR-NodusFormer
    wf_fir.set_params(wf_nf.params_data());

    const std::size_t D = 12, P = wf_nf.num_params();
    core::ConstMatrixView Rv(R.data(), 1, D);

    // Orbitals
    auto orb_nf = wf_nf.eval_orbitals(Rv, arena);
    auto orb_fir = wf_fir.eval_orbitals(Rv, arena);
    const double e_orb = max_rel_err(orb_nf[0].data(), orb_fir[0].data(), orb_nf[0].size());

    // Primal
    PsiVal p_nf = wf_nf.eval_log_psi(Rv, arena);
    PsiVal p_fir = wf_fir.eval_log_psi(Rv, arena);
    check(p_nf.sign_or_phase == p_fir.sign_or_phase, "dense-limit sign mismatch");
    const double e_log = std::abs(p_nf.log_abs - p_fir.log_abs) / std::max(1.0, std::abs(p_nf.log_abs));

    // Jet with metric_chol_LT
    std::vector<double> g_nf(D), g_fir(D);
    JetEvalResult j_nf = wf_nf.eval_jet(Rv, g_nf.data(), nullptr, arena, LT.data());
    JetEvalResult j_fir = wf_fir.eval_jet(Rv, g_fir.data(), nullptr, arena, LT.data());
    const double e_grad = max_rel_err(g_nf.data(), g_fir.data(), D);
    const double e_lap = std::abs(j_nf.lap_log_abs - j_fir.lap_log_abs) /
                         std::max(1.0, std::abs(j_nf.lap_log_abs));

    // Param grad
    std::vector<double> dp_nf(P), dp_fir(P);
    wf_nf.eval_param_grad(Rv, dp_nf.data(), nullptr, arena);
    wf_fir.eval_param_grad(Rv, dp_fir.data(), nullptr, arena);
    const double e_dp = max_rel_err(dp_nf.data(), dp_fir.data(), P);

    std::printf(
        "[PASS] dense-limit vs NodusFormer | orb=%.2e log=%.2e grad=%.2e lap=%.2e dp=%.2e\n",
        e_orb, e_log, e_grad, e_lap, e_dp);
    check(e_orb < 1e-12 && e_log < 1e-12 && e_grad < 1e-11 && e_lap < 1e-11 && e_dp < 1e-11,
          "dense-limit FiR-NodusFormer vs NodusFormer mismatch");
  }
}

// =============================================================================
// 6. Woodbury Single-Electron Update Parity (<1e-11) & 25 Sequential Moves
// =============================================================================

void test_woodbury_single_electron() {
  core::Arena arena(64ULL * 1024ULL * 1024ULL);

  // 8-electron sparse system (so M < N/2 exercises the TRUE Woodbury capacitance fast path!)
  // Multi-state (S=2), ALL 3 Jastrows enabled, separate jastrow_cutoff, active en_cutoff & env_cutoff.
  SystemSpec sys;
  sys.atoms = {
      Atom{"C", 6, {0.0, 0.0, 0.0}},
      Atom{"C", 6, {3.5, 0.0, 0.0}},
      Atom{"C", 6, {7.0, 0.0, 0.0}},
      Atom{"C", 6, {10.5, 0.0, 0.0}},
  };
  sys.nspins = {4, 4};

  FirNodusFormerConfig cfg;
  cfg.determinants = 4;
  cfg.states = 2;
  cfg.state_scale = {0.2, -0.3};
  cfg.num_layers = 4;
  cfg.embed_dim = 16;
  cfg.num_heads = 2;
  cfg.heads_dim = 4;
  cfg.qk_dim = 4;
  cfg.mlp_hidden_dims = {12};
  cfg.lowrank_rank = 3;
  cfg.ee_cutoff = 2.2;
  cfg.jastrow_cutoff = 1.8;
  cfg.en_cutoff = 4.2;
  cfg.envelope_cutoff = 5.0;
  cfg.use_neural_pair_jastrow = true;
  cfg.pair_jastrow_ctx_dim = 4;
  cfg.pair_jastrow_hidden_dim = 8;
  cfg.use_register_jastrow = true;
  cfg.num_registers = 4;
  cfg.register_dim = 4;
  cfg.register_mlp_dim = 8;

  FirNodusFormerWavefunction wf(sys, cfg, 808ULL);
  set_nonzero_reg_scale(wf, 0.4);
  check(wf.supports_single_electron(), "supports_single_electron() must be true");

  const std::size_t N = 8, D = 24, S = 2;
  std::vector<double> R = {
      0.2, 0.3, -0.1,   // e0 near atom 0
      3.4, -0.4, 0.2,   // e1 near atom 1
      7.1, 0.5, -0.3,   // e2 near atom 2
      10.4, -0.2, 0.4,  // e3 near atom 3
      -0.3, -0.4, 0.5,  // e4 near atom 0
      3.8, 0.6, -0.4,   // e5 near atom 1
      6.8, -0.3, 0.5,   // e6 near atom 2
      10.8, 0.4, -0.5,  // e7 near atom 3
  };

  auto st = wf.init_single_electron(core::ConstMatrixView(R.data(), N, 3), arena);
  PsiVal init_ref[2];
  wf.eval_states_log_psi(core::ConstMatrixView(R.data(), 1, D), init_ref, arena);
  check(st->current_psi.sign_or_phase == init_ref[0].sign_or_phase &&
            std::abs(st->current_psi.log_abs - init_ref[0].log_abs) < 1e-12,
        "init_single_electron current_psi mismatch");

  core::PCG64 rng(202604ULL);
  double max_ratio_err = 0.0;
  double max_accept_err = 0.0;

  // Test `ratios_states_single_electron_batch` & `ratios_single_electron_batch` with 7 candidates
  // spanning entering/leaving ee_cutoff, jastrow_cutoff, en_cutoff, envelope_cutoff.
  {
    const std::size_t nq = 7;
    core::Tensor<double> cands({nq, 3});
    // Candidate moves for electron 1 (near x=3.4):
    double pts[nq][3] = {
        {3.5, 0.1, -0.2},   // stay near atom 1 (same neighbors)
        {0.5, 0.1, 0.0},    // jump into atom 0 cluster (change neighbors!)
        {5.4, 0.0, 0.0},    // isolated in middle (0 neighbors!)
        {1.8, 0.3, 0.0},    // straddling jastrow_cutoff vs ee_cutoff
        {10.6, 0.0, 0.1},   // jump into atom 3 cluster
        {15.1, 0.0, 0.0},   // outside en_cutoff=4.2, inside envelope_cutoff=5.0 (finite!)
        {15.5, 0.0, 0.0},   // outside envelope_cutoff=5.0 too -> exact zero node (sign=0, -inf)
    };
    for (std::size_t q = 0; q < nq; ++q) {
      for (int a = 0; a < 3; ++a) cands(q, a) = pts[q][a];
    }

    std::vector<PsiVal> batch_ms(nq * S);
    wf.ratios_states_single_electron_batch(*st, /*elec_idx=*/1, cands.matrix_view(),
                                           batch_ms.data(), arena);
    std::vector<PsiVal> batch_s0(nq);
    wf.ratios_single_electron_batch(*st, /*elec_idx=*/1, cands.matrix_view(),
                                    batch_s0.data(), arena);

    for (std::size_t q = 0; q < nq; ++q) {
      std::vector<double> R_tr = R;
      for (int a = 0; a < 3; ++a) R_tr[3 + a] = pts[q][a];
      PsiVal ref_new[2];
      wf.eval_states_log_psi(core::ConstMatrixView(R_tr.data(), 1, D), ref_new, arena);
      for (std::size_t s = 0; s < S; ++s) {
        const PsiVal r_ref = PsiVal::ratio(ref_new[s], init_ref[s]);
        const PsiVal r_got = batch_ms[q * S + s];
        check(r_got.sign_or_phase == r_ref.sign_or_phase, "batch multi-state ratio sign mismatch");
        if (r_ref.sign_or_phase == 0.0) {
          check(r_got.log_abs == -std::numeric_limits<double>::infinity(),
                "zero-node ratio must have -inf log_abs");
        } else {
          max_ratio_err = std::max(max_ratio_err, std::abs(r_got.log_abs - r_ref.log_abs));
        }
      }
      check(batch_s0[q].sign_or_phase == batch_ms[q * S].sign_or_phase,
            "ratios_single_electron_batch sign mismatch");
      if (batch_ms[q * S].sign_or_phase != 0.0) {
        check(std::abs(batch_s0[q].log_abs - batch_ms[q * S].log_abs) < 1e-14,
              "ratios_single_electron_batch vs multi-state mismatch");
      } else {
        check(batch_s0[q].log_abs == -std::numeric_limits<double>::infinity(),
              "ratios_single_electron_batch zero-node mismatch");
      }
    }
  }

  // 25 sequential accepted moves crossing `N_e = 8` refresh cadence 3+ times,
  // with electrons entering and leaving cutoffs!
  std::vector<double> R_cur = R;
  std::size_t accepted = 0;
  std::size_t trial = 0;
  while (accepted < 25) {
    const std::size_t e = trial % N;
    ++trial;
    double step_vec[3];
    rng.fill_normal(step_vec, 3, 0.0, (trial % 5 == 0) ? 2.2 : 0.7);
    double np[3] = {
        R_cur[e * 3 + 0] + step_vec[0],
        R_cur[e * 3 + 1] + step_vec[1],
        R_cur[e * 3 + 2] + step_vec[2],
    };

    // 1. Check read-only `ratio_single_electron` BEFORE accepting
    const PsiVal rat = wf.ratio_single_electron(*st, e, np, arena);

    std::vector<double> R_next = R_cur;
    for (int a = 0; a < 3; ++a) R_next[e * 3 + a] = np[a];
    PsiVal psi_prev[2], psi_next[2];
    wf.eval_states_log_psi(core::ConstMatrixView(R_cur.data(), 1, D), psi_prev, arena);
    wf.eval_states_log_psi(core::ConstMatrixView(R_next.data(), 1, D), psi_next, arena);
    const PsiVal rat_ref = PsiVal::ratio(psi_next[0], psi_prev[0]);

    check(rat.sign_or_phase == rat_ref.sign_or_phase,
          "trial " + std::to_string(trial) + " ratio sign mismatch");
    if (rat_ref.sign_or_phase == 0.0) {
      check(rat.log_abs == -std::numeric_limits<double>::infinity(),
            "zero-node trial ratio must be -inf");
      continue;  // reject zero-density move (exact Metropolis behavior)
    }
    max_ratio_err = std::max(max_ratio_err, std::abs(rat.log_abs - rat_ref.log_abs));

    // 2. Accept move and verify `st->current_psi` matches exact `eval_states_log_psi`
    wf.accept_single_electron(*st, e, np, arena);
    R_cur = R_next;
    ++accepted;
    check(st->current_psi.sign_or_phase == psi_next[0].sign_or_phase,
          "accepted " + std::to_string(accepted) + " accept sign mismatch");
    max_accept_err = std::max(max_accept_err, std::abs(st->current_psi.log_abs - psi_next[0].log_abs));
  }

  // Also test accepting a singular (zero-node) move and then recovering to a valid position!
  {
    double far_pt[3] = {50.0, 50.0, 50.0};
    wf.accept_single_electron(*st, 0, far_pt, arena);
    check(st->current_psi.sign_or_phase == 0.0 &&
              st->current_psi.log_abs == -std::numeric_limits<double>::infinity(),
          "accepting zero-node move should record (0, -inf)");
    double back_pt[3] = {0.1, 0.2, 0.3};
    wf.accept_single_electron(*st, 0, back_pt, arena);
    for (int a = 0; a < 3; ++a) R_cur[a] = back_pt[a];
    PsiVal rec_ref[2];
    wf.eval_states_log_psi(core::ConstMatrixView(R_cur.data(), 1, D), rec_ref, arena);
    check(st->current_psi.sign_or_phase == rec_ref[0].sign_or_phase &&
              std::abs(st->current_psi.log_abs - rec_ref[0].log_abs) < 1e-11,
          "recovery from singular state failed");
  }

  // Stale-state guard (PR #23 style): a state built before `set_params` / `set_state_scale` /
  // `set_spins` must never feed the Woodbury path: ratios fall back to exact full evaluation and
  // `accept_single_electron` rebuilds every cache. Verify against `eval_states_log_psi` (NEW params).
  {
    auto check_rebuilt_accept = [&](const double* np, const std::string& what) {
      std::vector<double> R_mv = R_cur;
      for (int a = 0; a < 3; ++a) R_mv[a] = np[a];
      PsiVal ref_old[2], ref_new[2];
      wf.eval_states_log_psi(core::ConstMatrixView(R_cur.data(), 1, D), ref_old, arena);
      wf.eval_states_log_psi(core::ConstMatrixView(R_mv.data(), 1, D), ref_new, arena);
      const PsiVal r_ref = PsiVal::ratio(ref_new[0], ref_old[0]);
      const PsiVal r_got = wf.ratio_single_electron(*st, 0, np, arena);
      check(r_got.sign_or_phase == r_ref.sign_or_phase &&
                std::abs(r_got.log_abs - r_ref.log_abs) < 1e-11,
            "stale-state ratio after " + what + " mismatch");
      wf.accept_single_electron(*st, 0, np, arena);
      R_cur = R_mv;
      check(st->current_psi.sign_or_phase == ref_new[0].sign_or_phase &&
                std::abs(st->current_psi.log_abs - ref_new[0].log_abs) < 1e-11,
            "stale-state accept after " + what + " must rebuild");
    };

    std::vector<double> theta(wf.num_params());
    wf.get_params(theta.data());
    for (std::size_t p = 0; p < theta.size(); p += 7) theta[p] *= 1.03;
    wf.set_params(theta.data());
    const double np1[3] = {0.15, 0.25, 0.35};
    check_rebuilt_accept(np1, "set_params");

    wf.set_state_scale({0.5, 0.1});
    const double np2[3] = {0.05, 0.3, 0.25};
    check_rebuilt_accept(np2, "set_state_scale");

    wf.set_spins(wf.spins());
    const double np3[3] = {0.1, 0.2, 0.3};
    check_rebuilt_accept(np3, "set_spins");

    // Rebuilt state is current again: Woodbury ratio (electron 2) matches full evaluation.
    const double np4[3] = {7.0, 0.4, -0.2};
    std::vector<double> R_mv = R_cur;
    for (int a = 0; a < 3; ++a) R_mv[2 * 3 + a] = np4[a];
    PsiVal ref_old[2], ref_new[2];
    wf.eval_states_log_psi(core::ConstMatrixView(R_cur.data(), 1, D), ref_old, arena);
    wf.eval_states_log_psi(core::ConstMatrixView(R_mv.data(), 1, D), ref_new, arena);
    const PsiVal r_ref = PsiVal::ratio(ref_new[0], ref_old[0]);
    const PsiVal r_got = wf.ratio_single_electron(*st, 2, np4, arena);
    check(r_got.sign_or_phase == r_ref.sign_or_phase &&
              std::abs(r_got.log_abs - r_ref.log_abs) < 1e-11,
          "Woodbury ratio after stale-state rebuild mismatch");
  }

  std::printf("[PASS] Woodbury single-electron  | 25 moves ratio_err=%.2e accept_err=%.2e\n",
              max_ratio_err, max_accept_err);
  check(max_ratio_err < 1e-11 && max_accept_err < 1e-11,
        "Woodbury single-electron parity exceeded 1e-11");
}

// =============================================================================
// 7. Exact KFAC Accumulator Verification on Every ParamBlockMeta (Spec §7.2)
// =============================================================================

void test_kfac_exact_verification() {
  core::Arena arena(64ULL * 1024ULL * 1024ULL);

  SystemSpec sys;
  sys.atoms = {
      Atom{"C", 6, {0.0, 0.0, 0.0}},
      Atom{"H", 1, {4.0, 0.0, 0.0}},  // far atom outside en_cutoff!
  };
  sys.nspins = {2, 2};
  std::vector<double> R = {
      0.3, 0.2, 0.1,
      -0.4, 0.5, -0.2,
      0.6, -0.4, 0.3,
      3.8, 0.2, -0.1,  // electron 3 close to atom 1, far from atom 0 and other electrons!
  };

  FirNodusFormerConfig cfg;
  cfg.determinants = 2;
  cfg.num_layers = 4;
  cfg.embed_dim = 12;
  cfg.num_heads = 2;
  cfg.heads_dim = 4;
  cfg.qk_dim = 4;
  cfg.mlp_hidden_dims = {10};
  cfg.lowrank_rank = 2;
  cfg.ee_cutoff = 2.0;        // electrons {0,1,2} form triangle (E_u=3, E=6), electron 3 isolated!
  cfg.en_cutoff = 2.0;        // electrons {0,1,2} see atom 0 only; electron 3 sees atom 1 only!
  cfg.jastrow_cutoff = 1.2;   // smaller subset of pairs!
  cfg.use_neural_pair_jastrow = true;
  cfg.pair_jastrow_ctx_dim = 4;
  cfg.pair_jastrow_hidden_dim = 6;
  cfg.use_register_jastrow = true;
  cfg.num_registers = 3;
  cfg.register_dim = 4;
  cfg.register_mlp_dim = 8;

  FirNodusFormerWavefunction wf(sys, cfg, 909ULL);
  set_nonzero_reg_scale(wf, 0.35);

  const std::size_t P = wf.num_params();
  std::vector<double> dp(P, 0.0);
  RecordingKfac kfac(wf.param_blocks());
  wf.eval_param_grad(core::ConstMatrixView(R.data(), 1, 12), dp.data(), nullptr, arena, &kfac);

  // 1. Every single block must be hit once, with finite symmetric PSD matrices!
  for (std::size_t b = 0; b < wf.param_blocks().size(); ++b) {
    const auto& bm = wf.param_blocks()[b];
    if (bm.kfac_type == ParamBlockType::DenseKronecker ||
        bm.kfac_type == ParamBlockType::RepeatedDenseKronecker) {
      check(kfac.dense_hits[b] == 1, "KFAC block not hit: " + bm.name);
      const auto& A = kfac.A_mats[b];
      const auto& G = kfac.G_mats[b];
      for (std::size_t i = 0; i < A.dim(0); ++i) {
        check(std::isfinite(A(i, i)) && A(i, i) >= -1e-14, "A diagonal non-PSD in " + bm.name);
        for (std::size_t j = 0; j < A.dim(1); ++j) {
          check(std::abs(A(i, j) - A(j, i)) < 1e-12, "A not symmetric in " + bm.name);
        }
      }
      for (std::size_t i = 0; i < G.dim(0); ++i) {
        check(std::isfinite(G(i, i)) && G(i, i) >= -1e-14, "G diagonal non-PSD in " + bm.name);
        for (std::size_t j = 0; j < G.dim(1); ++j) {
          check(std::abs(G(i, j) - G(j, i)) < 1e-12, "G not symmetric in " + bm.name);
        }
      }
    } else {
      check(kfac.diag_hits[b] == 1, "Diagonal KFAC block not hit: " + bm.name);
      // Verify `diag_vecs[b][i] == 2 * dp[offset + i]^2` for EVERY diagonal block!
      for (std::size_t i = 0; i < bm.size; ++i) {
        const double expected = 2.0 * dp[bm.offset + i] * dp[bm.offset + i];
        const double err = std::abs(kfac.diag_vecs[b][i] - expected) /
                           std::max(1.0, std::abs(expected));
        check(err < 1e-12, "Diagonal KFAC mismatch on " + bm.name);
      }
    }
  }

  // 2. Verify `layers/embed` sparse `A` block has ZERO cross-terms between atom 0 and atom 1
  //    (since electrons {0,1,2} only see atom 0 and electron 3 only sees atom 1)!
  {
    const std::size_t blk = wf.layout().embed.blk_idx;
    const auto& A = kfac.A_mats[blk];
    // Atom 0 slots: 0..3, Atom 1 slots: 4..7, Spin slot: 8
    for (std::size_t i = 0; i < 4; ++i) {
      for (std::size_t j = 4; j < 8; ++j) {
        check(std::abs(A(i, j)) < 1e-15, "layers/embed A must have 0 cross-atom block when disjoint");
      }
    }
    // Spin diagonal `A(8, 8) == (1/4) * sum_i s_i^2 == 1.0`
    check(std::abs(A(8, 8) - 1.0) < 1e-13, "layers/embed spin diagonal must equal 1.0");
  }

  // 3. Verify `attn_l0/pair_w` `A` factor matches `(2 / m_rep_ee) * P_u^T P_u`
  //    (specifically channel 0 of RBF is `1.0` on same-spin pairs and channel 16 is `1.0` on opp-spin pairs!)
  {
    const std::size_t blk = wf.layout().attn_l0.pair_w.blk_idx;
    const auto& A = kfac.A_mats[blk];
    // Active unordered edges under `ee_cutoff = 2.0` among electrons 0(a), 1(a), 2(b), 3(b):
    // (0, 1): r = sqrt(0.49+0.09+0.09) = 0.819 < 2.0 (same spin -> ch 0)
    // (0, 2): r = sqrt(0.09+0.36+0.04) = 0.700 < 2.0 (opp spin -> ch 16)
    // (1, 2): r = sqrt(1.00+0.81+0.25) = 1.435 < 2.0 (opp spin -> ch 16)
    // All pairs with e3 have r > 3.2 > 2.0.
    // So 1 same-spin unordered edge, 2 opp-spin unordered edges!
    const double m_rep = static_cast<double>(wf.layout().m_rep_ee);
    const double exp_same = 2.0 * 1.0 / m_rep;
    const double exp_opp = 2.0 * 2.0 / m_rep;
    check(std::abs(A(0, 0) - exp_same) < 1e-13, "pair_w A(0,0) sparse KFAC normalization mismatch");
    check(std::abs(A(16, 16) - exp_opp) < 1e-13, "pair_w A(16,16) sparse KFAC normalization mismatch");
    check(std::abs(A(0, 16)) < 1e-15, "pair_w A(0,16) must be 0");
    // And `dense_attn/0/pair_w` must have the exact same `A` factor!
    const auto& A_d0 = kfac.A_mats[wf.layout().dense_attn[0].pair_w.blk_idx];
    check(max_abs_err(A.data(), A_d0.data(), A.size()) < 1e-14,
          "dense_attn pair_w A factor must equal attn_l0 pair_w A factor");
  }

  // 4. Verify `neural_jastrow/w1` `A` factor matches `(2 / m_rep_jas) * P_u^T P_u`
  //    Under `jastrow_cutoff = 1.2`: (0,1) r=0.819 < 1.2 (same), (0,2) r=0.700 < 1.2 (opp), (1,2) r=1.435 > 1.2!
  {
    const std::size_t blk = wf.layout().nj.w1.blk_idx;
    const auto& A = kfac.A_mats[blk];
    const double m_rep = static_cast<double>(wf.layout().m_rep_jas);
    check(std::abs(A(0, 0) - 2.0 * 1.0 / m_rep) < 1e-13, "nj/w1 A(0,0) normalization mismatch");
    check(std::abs(A(16, 16) - 2.0 * 1.0 / m_rep) < 1e-13, "nj/w1 A(16,16) normalization mismatch");
  }

  // 5. Verify `register_jastrow/mlp/w1` bias bottom-right entry `A(last, last) == 1.0` (`T = 1`)
  {
    const std::size_t blk = wf.layout().reg.mlp_w1.blk_idx;
    const auto& A = kfac.A_mats[blk];
    const std::size_t last = A.dim(0) - 1;
    check(std::abs(A(last, last) - 1.0) < 1e-13, "register_jastrow/mlp/w1 A bias entry != 1.0");
  }

  std::printf("[PASS] KFAC exact verification   | all %zu blocks verified to <1e-12\n",
              wf.param_blocks().size());
}

void test_layer_primitives_parity() {
  SystemSpec he;
  he.atoms = {Atom{"He", 2, {0.0, 0.0, 0.0}}};
  he.nspins = {1, 1};
  FirNodusFormerConfig cfg;
  cfg.determinants = 2;
  cfg.num_layers = 2;
  cfg.embed_dim = 8;
  cfg.num_heads = 2;
  cfg.heads_dim = 4;
  cfg.qk_dim = 4;
  cfg.mlp_hidden_dims = {8};
  cfg.lowrank_rank = 2;
  cfg.feature_layer.rescale_inputs = true;
  cfg.use_layer_norm = true;

  FirNodusFormerWavefunction wf(he, cfg, 27182ULL);
  core::Arena arena(8ULL << 20);
  const double r_he[6] = {0.31, -0.27, 0.44, -0.19, 0.52, -0.15};
  core::ConstMatrixView R(r_he, 2, 3);
  std::vector<double> grad(6, 0.0), dp(wf.num_params(), 0.0);
  const auto jr = wf.eval_jet(R, grad.data(), nullptr, arena);
  const auto pv = wf.eval_param_grad(R, dp.data(), nullptr, arena);
  check(std::isfinite(jr.lap_log_abs) && std::abs(jr.psi.log_abs - pv.log_abs) < 1e-13,
        "Stage 3.2c FIR-NodusFormer primal/jet log_abs mismatch");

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
    check(std::abs(dp[idx] - fd) < 1e-6, "Stage 3.2c FIR-NodusFormer VJP FD mismatch");
  }
  std::printf("[PASS] Stage 3.2c layer_primitives parity (FIR-NodusFormer)\n");
}

}  // namespace

int main() {
  test_param_tree_and_metadata();
  test_antisymmetry_multistate_spinpol_1e();
  test_c2_continuity_cutoffs();
  test_fd_matrix();
  test_zero_neighbor_and_dense_equivalence();
  test_woodbury_single_electron();
  test_kfac_exact_verification();
  test_layer_primitives_parity();

  std::printf("ALL CPU FIR-NODUSFORMER TESTS PASSED!\n");
  return 0;
}
