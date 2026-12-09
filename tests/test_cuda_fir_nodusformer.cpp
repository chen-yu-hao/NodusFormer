#include "ferminet/cuda/blas.hpp"
#include "ferminet/cuda/net.hpp"
#include "ferminet/net/fir_nodusformer.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

#include "ferminet/core/arena.hpp"
#include "ferminet/core/linalg.hpp"
#include "ferminet/core/rng.hpp"
#include "ferminet/core/vjp.hpp"

namespace {

using namespace ferminet;
using namespace ferminet::net;
using namespace ferminet::cuda;

int g_failures = 0;

#define CHECK_COND(cond, msg)                                                           \
  do {                                                                                  \
    if (!(cond)) {                                                                      \
      std::cerr << "[FAIL] " << __FILE__ << ":" << __LINE__ << " — " << (msg) << "\n"; \
      ++g_failures;                                                                     \
    }                                                                                   \
  } while (0)

double max_rel_or_abs_diff(const double* got, const double* ref, std::size_t n) {
  double scale = 1.0;
  double max_abs = 0.0;
  for (std::size_t i = 0; i < n; ++i) {
    if (!std::isfinite(got[i]) || !std::isfinite(ref[i])) return 1.0e300;
    scale = std::max(scale, std::abs(ref[i]));
    max_abs = std::max(max_abs, std::abs(got[i] - ref[i]));
  }
  return max_abs / scale;
}

double max_log_psi_diff(const double* got_s,
                        const double* got_l,
                        const double* ref_s,
                        const double* ref_l,
                        std::size_t n) {
  double scale = 1.0;
  double max_abs = 0.0;
  for (std::size_t i = 0; i < n; ++i) {
    const bool both_zero_node =
        (got_s[i] == 0.0 && ref_s[i] == 0.0 && std::isinf(got_l[i]) && got_l[i] < 0.0 &&
         std::isinf(ref_l[i]) && ref_l[i] < 0.0);
    if (both_zero_node) continue;
    if (!std::isfinite(got_l[i]) || !std::isfinite(ref_l[i])) return 1.0e300;
    scale = std::max(scale, std::abs(ref_l[i]));
    max_abs = std::max(max_abs, std::abs(got_l[i] - ref_l[i]));
  }
  return max_abs / scale;
}

void quantize_to_fp32(std::vector<double>& v) {
  for (double& x : v) x = static_cast<double>(static_cast<float>(x));
}

template <typename T>
std::vector<T> cast_vec(const std::vector<double>& src) {
  std::vector<T> out(src.size());
  for (std::size_t i = 0; i < src.size(); ++i) out[i] = static_cast<T>(src[i]);
  return out;
}

template <typename T>
std::vector<double> download_as_double(CudaContext& ctx, const DeviceBuffer<T>& buf) {
  std::vector<T> h(buf.size());
  if (!buf.empty()) {
    buf.download(h.data(), buf.size(), ctx.stream());
    ctx.synchronize();
  }
  std::vector<double> out(h.size());
  for (std::size_t i = 0; i < h.size(); ++i) out[i] = static_cast<double>(h[i]);
  return out;
}

class CpuRefKfacAccumulator final : public KfacBlockAccumulator {
 public:
  struct SubKron {
    core::Tensor<double> A;
    core::Tensor<double> G;
  };
  struct BlockAcc {
    ParamBlockMeta meta;
    std::vector<SubKron> kron;
    std::vector<double> diag_sq;
    std::vector<double> diag_sum;
  };

  explicit CpuRefKfacAccumulator(const std::vector<ParamBlockMeta>& blocks) : blocks_(blocks.size()) {
    for (std::size_t bi = 0; bi < blocks.size(); ++bi) {
      const auto& m = blocks[bi];
      blocks_[bi].meta = m;
      if (m.kfac_type == ParamBlockType::DenseKronecker ||
          m.kfac_type == ParamBlockType::RepeatedDenseKronecker) {
        const std::size_t d_a = m.in_dim + (m.has_bias ? 1 : 0);
        const std::size_t d_g = m.out_dim;
        blocks_[bi].kron.resize(1);
        blocks_[bi].kron[0].A.resize({d_a, d_a}, true);
        blocks_[bi].kron[0].G.resize({d_g, d_g}, true);
      } else if (m.kfac_type == ParamBlockType::QmcBlockedDense) {
        const std::size_t n_sub =
            (m.shape.size() >= 3) ? m.shape[2] : std::max<std::size_t>(m.repeat_count, 1);
        blocks_[bi].kron.resize(n_sub);
        for (std::size_t s = 0; s < n_sub; ++s) {
          blocks_[bi].kron[s].A.resize({3, 3}, true);
          blocks_[bi].kron[s].G.resize({m.out_dim, m.out_dim}, true);
        }
      } else {
        blocks_[bi].diag_sq.assign(m.size, 0.0);
        blocks_[bi].diag_sum.assign(m.size, 0.0);
      }
    }
  }

  void accumulate_dense(std::size_t bi,
                        core::ConstMatrixView X,
                        bool has_bias,
                        core::ConstMatrixView dY_re,
                        core::ConstMatrixView dY_im) override {
    auto& sk = blocks_[bi].kron[0];
    core::vjp::accumulate_kronecker_stats(X, has_bias && blocks_[bi].meta.has_bias, dY_re, dY_im,
                                          sk.A.matrix_view(), sk.G.matrix_view(), 1.0, 2.0);
  }

  void accumulate_qmc_blocked_dense(std::size_t bi,
                                    std::size_t atom_idx,
                                    core::ConstMatrixView ae_atom,
                                    core::ConstMatrixView dY_re,
                                    core::ConstMatrixView dY_im) override {
    auto& sk = blocks_[bi].kron[atom_idx];
    core::vjp::accumulate_kronecker_stats(ae_atom, false, dY_re, dY_im, sk.A.matrix_view(),
                                          sk.G.matrix_view(), 1.0, 2.0);
  }

  void accumulate_diagonal(std::size_t bi,
                           const double* dparam_re,
                           const double*,
                           std::size_t n) override {
    auto& b = blocks_[bi];
    for (std::size_t i = 0; i < n; ++i) {
      const double g = dparam_re[i];
      b.diag_sq[i] += 2.0 * g * g;
      b.diag_sum[i] += g;
    }
  }

  void scale_by_inv_b(std::size_t B) {
    const double inv_b = 1.0 / static_cast<double>(B);
    for (auto& b : blocks_) {
      for (auto& sk : b.kron) {
        core::linalg::scal(sk.A.size(), inv_b, sk.A.data());
        core::linalg::scal(sk.G.size(), inv_b, sk.G.data());
      }
      for (double& v : b.diag_sq) v *= inv_b;
      for (double& v : b.diag_sum) v *= inv_b;
    }
  }

  const std::vector<BlockAcc>& blocks() const noexcept { return blocks_; }

 private:
  std::vector<BlockAcc> blocks_;
};

std::vector<double> make_walkers(const SystemSpec& sys,
                                 std::size_t B,
                                 std::uint64_t seed,
                                 double spread = 1.1) {
  const std::size_t ne = sys.num_electrons();
  const std::size_t na = sys.num_atoms();
  const std::size_t D = 3 * ne;
  core::PCG64 rng(seed);
  std::vector<double> R(B * D, 0.0);
  for (std::size_t b = 0; b < B; ++b) {
    for (std::size_t i = 0; i < ne; ++i) {
      const auto& at = sys.atoms[i % na];
      double g[3];
      rng.fill_normal(g, 3, 0.0, spread);
      const int sx = static_cast<int>(i % 3) - 1;
      const int sy = static_cast<int>((i / 3) % 3) - 1;
      R[b * D + 3 * i + 0] = at.coords[0] + g[0] + 0.25 * static_cast<double>(sx);
      R[b * D + 3 * i + 1] = at.coords[1] + g[1] + 0.25 * static_cast<double>(sy);
      R[b * D + 3 * i + 2] = at.coords[2] + g[2];
    }
  }
  return R;
}

std::vector<double> make_metric_blocks(std::size_t B, std::size_t N) {
  std::vector<double> M(B * N * 9, 0.0);
  for (std::size_t b = 0; b < B; ++b) {
    for (std::size_t i = 0; i < N; ++i) {
      double* L = M.data() + (b * N + i) * 9;
      const double t = 0.05 * static_cast<double>(b + i + 1);
      L[0] = 1.04 + 0.01 * t;
      L[3] = 0.07;
      L[4] = 0.93;
      L[6] = -0.06;
      L[7] = 0.05;
      L[8] = 1.09;
    }
  }
  return M;
}

SystemSpec make_ch4_system() {
  SystemSpec sys;
  sys.ndim = 3;
  sys.atoms = {
      Atom("C", 6, {0.0, 0.0, 0.0}),
      Atom("H", 1, {1.18886, 1.18886, 1.18886}),
      Atom("H", 1, {-1.18886, -1.18886, 1.18886}),
      Atom("H", 1, {1.18886, -1.18886, -1.18886}),
      Atom("H", 1, {-1.18886, 1.18886, -1.18886}),
  };
  sys.nspins = {5, 5};
  return sys;
}

SystemSpec make_h2o_system() {
  SystemSpec sys;
  sys.ndim = 3;
  sys.atoms = {
      Atom("O", 8, {0.0, 0.0, 0.0}),
      Atom("H", 1, {0.0, 1.43042809, 1.10715266}),
      Atom("H", 1, {0.0, -1.43042809, 1.10715266}),
  };
  sys.nspins = {5, 5};
  return sys;
}

SystemSpec make_be_system() {
  SystemSpec sys;
  sys.ndim = 3;
  sys.atoms = {Atom("Be", 4, {0.0, 0.0, 0.0})};
  sys.nspins = {2, 2};
  return sys;
}

SystemSpec make_li_system(bool polarized = false) {
  SystemSpec sys;
  sys.ndim = 3;
  sys.atoms = {Atom("Li", 3, {0.0, 0.0, 0.0})};
  sys.nspins = polarized ? std::array<int, 2>{3, 0} : std::array<int, 2>{2, 1};
  return sys;
}

FirNodusFormerConfig make_small_fir_cfg() {
  FirNodusFormerConfig cfg;
  cfg.determinants = 4;
  cfg.num_layers = 4;
  cfg.embed_dim = 32;
  cfg.num_heads = 4;
  cfg.heads_dim = 8;
  cfg.qk_dim = 4;
  cfg.mlp_hidden_dims = {32};
  cfg.dense_steps = std::vector<std::size_t>{1, 3};
  cfg.use_layer_norm = true;
  cfg.lowrank_rank = 4;
  cfg.use_neural_pair_jastrow = true;
  cfg.pair_jastrow_ctx_dim = 8;
  cfg.pair_jastrow_hidden_dim = 16;
  cfg.pair_jastrow_scale = 0.25;
  cfg.pair_jastrow_r0 = 2.5;
  cfg.ee_cutoff = 2.6;
  cfg.en_cutoff = 3.0;
  cfg.envelope_cutoff = 0.0;
  cfg.jastrow_cutoff = 0.0;
  cfg.max_ee_neighbors = 64;
  cfg.max_en_neighbors = 64;
  cfg.use_register_jastrow = true;
  cfg.num_registers = 4;
  cfg.register_dim = 8;
  cfg.register_mlp_dim = 16;
  cfg.jastrow = JastrowKind::kSimpleEE;
  cfg.feature_layer.rescale_inputs = true;
  return cfg;
}

template <typename T>
double compare_kfac_stats(CudaContext& ctx,
                          const CpuRefKfacAccumulator& cpu_kfac,
                          const DeviceKfacStats<T>& gpu_kfac,
                          const std::string& label) {
  double max_err = 0.0;
  CHECK_COND(gpu_kfac.num_blocks() == cpu_kfac.blocks().size(), label + " KFAC block count");
  for (std::size_t bi = 0; bi < cpu_kfac.blocks().size(); ++bi) {
    const auto& cb = cpu_kfac.blocks()[bi];
    const auto& gb = gpu_kfac[bi];
    CHECK_COND(gb.kron.size() == cb.kron.size(),
               label + " kron sub-block count for " + cb.meta.name);
    for (std::size_t sub = 0; sub < cb.kron.size(); ++sub) {
      const auto gA = download_as_double(ctx, gb.kron[sub].d_A);
      const auto gG = download_as_double(ctx, gb.kron[sub].d_G);
      const double eA = max_rel_or_abs_diff(gA.data(), cb.kron[sub].A.data(), gA.size());
      const double eG = max_rel_or_abs_diff(gG.data(), cb.kron[sub].G.data(), gG.size());
      max_err = std::max({max_err, eA, eG});
    }
    if (!cb.diag_sq.empty()) {
      const auto gd = download_as_double(ctx, gb.d_diag);
      const auto gs = download_as_double(ctx, gb.d_diag_sum);
      const double ed = max_rel_or_abs_diff(gd.data(), cb.diag_sq.data(), gd.size());
      const double es = max_rel_or_abs_diff(gs.data(), cb.diag_sum.data(), gs.size());
      max_err = std::max({max_err, ed, es});
    }
  }
  return max_err;
}

template <typename T>
void verify_full_parity(CudaContext& ctx,
                        const SystemSpec& sys,
                        const FirNodusFormerConfig& cfg,
                        std::size_t B,
                        double tol,
                        const std::string& label,
                        double reg_scale_val = 0.37,
                        bool test_all_7_vjp_combos = true,
                        std::vector<double> custom_R = {},
                        bool perturb_env_sigma = false,
                        double log_tol_override = 0.0) {
  const double lp_tol = (log_tol_override > 0.0) ? log_tol_override : tol;
  FirNodusFormerWavefunction cpu_wf(sys, cfg, 42);
  const std::size_t P = cpu_wf.num_params();
  std::vector<double> params(cpu_wf.params_data(), cpu_wf.params_data() + P);
  if (cpu_wf.layout().reg.enabled) {
    params[cpu_wf.layout().reg.reg_scale.off] = reg_scale_val;
  }
  if (perturb_env_sigma) {
    for (const auto& blk : cpu_wf.param_blocks()) {
      if (blk.name.find("envelope") != std::string::npos &&
          blk.name.find("sigma") != std::string::npos) {
        for (std::size_t i = 0; i < blk.size; ++i) {
          params[blk.offset + i] = 0.55 + 0.06 * static_cast<double>((i * 13 + 5) % 17);
        }
      }
    }
  }
  if constexpr (std::is_same_v<T, float>) {
    quantize_to_fp32(params);
  }
  cpu_wf.set_params(params.data());

  GpuFirNodusFormer<T> gpu_wf(ctx, cpu_wf);
  // Uneven chunk sizes to test multi-chunk accumulation invariance:
  gpu_wf.set_chunk_sizes(5, 3, 4, 3);

  const std::size_t N = sys.num_electrons();
  const std::size_t D = 3 * N;
  const std::size_t S = cpu_wf.num_states();

  std::vector<double> h_R = custom_R.empty() ? make_walkers(sys, B, 2026) : std::move(custom_R);
  std::vector<double> h_w(B);
  for (std::size_t b = 0; b < B; ++b) {
    h_w[b] = 0.4 * std::sin(0.37 * static_cast<double>(b) + 0.25) + 0.6;
  }
  std::vector<double> h_M = make_metric_blocks(B, N);
  if constexpr (std::is_same_v<T, float>) {
    quantize_to_fp32(h_R);
    quantize_to_fp32(h_w);
    quantize_to_fp32(h_M);
  }

  const auto h_R_T = cast_vec<T>(h_R);
  const auto h_w_T = cast_vec<T>(h_w);
  const auto h_M_T = cast_vec<T>(h_M);
  DeviceBuffer<T> d_R(B * D), d_w(B), d_M(h_M_T.size());
  d_R.upload(h_R_T.data(), B * D, ctx.stream());
  d_w.upload(h_w_T.data(), B, ctx.stream());
  d_M.upload(h_M_T.data(), h_M_T.size(), ctx.stream());

  core::Arena arena(64 * 1024 * 1024);

  // Test every active state `s in [0, S)`
  for (std::size_t s = 0; s < S; ++s) {
    typename GpuWavefunction<T>::ScopedActiveState state_guard(gpu_wf, s);
    const std::string slabel = (S > 1) ? (label + "[s=" + std::to_string(s) + "]") : label;

    // CPU references for state `s`
    std::vector<double> cpu_sign(B), cpu_log(B), cpu_grad(B * D), cpu_lap(B);
    std::vector<double> cpu_mgrad(B * D), cpu_mlap(B);
    std::vector<double> cpu_O(B * P, 0.0), cpu_grad_w(P, 0.0), cpu_grad_u(P, 0.0);
    CpuRefKfacAccumulator cpu_kfac(cpu_wf.param_blocks());

    std::vector<PsiVal> st_psi(S);
    std::vector<JetEvalResult> st_jet(S);
    std::vector<double> st_grad(S * D), st_mgrad(S * D), st_dp(S * P);

    for (std::size_t b = 0; b < B; ++b) {
      core::ConstMatrixView Rb(h_R.data() + b * D, N, 3);
      if (S == 1) {
        const JetEvalResult jr = cpu_wf.eval_jet(Rb, cpu_grad.data() + b * D, nullptr, arena);
        cpu_sign[b] = jr.psi.sign_or_phase;
        cpu_log[b] = jr.psi.log_abs;
        cpu_lap[b] = jr.lap_log_abs;

        const JetEvalResult jrm =
            cpu_wf.eval_jet(Rb, cpu_mgrad.data() + b * D, nullptr, arena, h_M.data() + b * N * 9);
        cpu_mlap[b] = jrm.lap_log_abs;

        double* row_b = cpu_O.data() + b * P;
        cpu_wf.eval_param_grad(Rb, row_b, nullptr, arena, &cpu_kfac);
        core::linalg::axpy(P, h_w[b], row_b, cpu_grad_w.data());
        core::linalg::axpy(P, 1.0, row_b, cpu_grad_u.data());
      } else {
        cpu_wf.eval_states_jet(Rb, st_jet.data(), core::MatrixView<double>(st_grad.data(), S, D),
                               core::MatrixView<double>{}, arena);
        cpu_sign[b] = st_jet[s].psi.sign_or_phase;
        cpu_log[b] = st_jet[s].psi.log_abs;
        cpu_lap[b] = st_jet[s].lap_log_abs;
        std::memcpy(cpu_grad.data() + b * D, st_grad.data() + s * D, D * sizeof(double));

        cpu_wf.eval_states_jet(Rb, st_jet.data(), core::MatrixView<double>(st_mgrad.data(), S, D),
                               core::MatrixView<double>{}, arena, h_M.data() + b * N * 9);
        cpu_mlap[b] = st_jet[s].lap_log_abs;
        std::memcpy(cpu_mgrad.data() + b * D, st_mgrad.data() + s * D, D * sizeof(double));

        cpu_wf.eval_states_param_grad(Rb, st_psi.data(),
                                      core::MatrixView<double>(st_dp.data(), S, P),
                                      core::MatrixView<double>{}, arena,
                                      (s == 0) ? &cpu_kfac : nullptr);
        double* row_b = cpu_O.data() + b * P;
        std::memcpy(row_b, st_dp.data() + s * P, P * sizeof(double));
        core::linalg::axpy(P, h_w[b], row_b, cpu_grad_w.data());
        core::linalg::axpy(P, 1.0, row_b, cpu_grad_u.data());
      }
    }
    cpu_kfac.scale_by_inv_b(B);

    // 1. eval_log_psi_batch (twice to verify warm-up + graph capture/replay)
    DeviceBuffer<T> d_sign_lp(B), d_log_lp(B);
    gpu_wf.eval_log_psi_batch(ctx, B, d_R.data(), d_sign_lp.data(), d_log_lp.data());
    gpu_wf.eval_log_psi_batch(ctx, B, d_R.data(), d_sign_lp.data(), d_log_lp.data());
    const auto gpu_sign_lp = download_as_double(ctx, d_sign_lp);
    const auto gpu_log_lp = download_as_double(ctx, d_log_lp);
    const double e_lp =
        max_log_psi_diff(gpu_sign_lp.data(), gpu_log_lp.data(), cpu_sign.data(), cpu_log.data(), B);
    for (std::size_t b = 0; b < B; ++b) {
      CHECK_COND(gpu_sign_lp[b] == cpu_sign[b], slabel + " log_psi sign mismatch");
    }
    CHECK_COND(e_lp < lp_tol, slabel + " log_psi mismatch");

    // 2. eval_val_grad_batch (Euclidean, optional-null, and metric)
    DeviceBuffer<T> d_svg(B), d_lvg(B), d_gvg(B * D), d_gvg_m(B * D);
    gpu_wf.eval_val_grad_batch(ctx, B, d_R.data(), d_svg.data(), d_lvg.data(), d_gvg.data());
    gpu_wf.eval_val_grad_batch(ctx, B, d_R.data(), d_svg.data(), d_lvg.data(), d_gvg.data());
    const auto gpu_svg = download_as_double(ctx, d_svg);
    const auto gpu_lvg = download_as_double(ctx, d_lvg);
    const auto gpu_gvg = download_as_double(ctx, d_gvg);
    d_gvg.zero(ctx.stream());
    gpu_wf.eval_val_grad_batch(ctx, B, d_R.data(), nullptr, nullptr, d_gvg.data());
    const auto gpu_gvg_null = download_as_double(ctx, d_gvg);
    gpu_wf.eval_val_grad_batch(ctx, B, d_R.data(), d_svg.data(), d_lvg.data(), d_gvg_m.data(),
                               d_M.data());
    const auto gpu_gvg_m = download_as_double(ctx, d_gvg_m);

    const double e_vg_l =
        max_log_psi_diff(gpu_svg.data(), gpu_lvg.data(), cpu_sign.data(), cpu_log.data(), B);
    const double e_vg_g = max_rel_or_abs_diff(gpu_gvg.data(), cpu_grad.data(), B * D);
    const double e_vg_null = max_rel_or_abs_diff(gpu_gvg_null.data(), cpu_grad.data(), B * D);
    const double e_vg_m = max_rel_or_abs_diff(gpu_gvg_m.data(), cpu_mgrad.data(), B * D);
    CHECK_COND(e_vg_l < lp_tol, slabel + " val_grad log");
    CHECK_COND(e_vg_g < tol, slabel + " val_grad Euclidean grad");
    CHECK_COND(e_vg_null < tol, slabel + " val_grad null sign/log");
    CHECK_COND(e_vg_m < tol, slabel + " val_grad metric grad");

    // 3. eval_jet_batch (Euclidean, metric, and d_lap == nullptr redirect)
    DeviceBuffer<T> d_sj(B), d_lj(B), d_gj(B * D), d_lapj(B);
    gpu_wf.eval_jet_batch(ctx, B, d_R.data(), d_sj.data(), d_lj.data(), d_gj.data(), d_lapj.data());
    const auto gpu_sj = download_as_double(ctx, d_sj);
    const auto gpu_lj = download_as_double(ctx, d_lj);
    const auto gpu_gj = download_as_double(ctx, d_gj);
    const auto gpu_lapj = download_as_double(ctx, d_lapj);

    gpu_wf.eval_jet_batch(ctx, B, d_R.data(), d_sj.data(), d_lj.data(), d_gj.data(), d_lapj.data(),
                          d_M.data());
    const auto gpu_gm = download_as_double(ctx, d_gj);
    const auto gpu_lapm = download_as_double(ctx, d_lapj);

    d_gj.zero(ctx.stream());
    gpu_wf.eval_jet_batch(ctx, B, d_R.data(), d_sj.data(), d_lj.data(), d_gj.data(), nullptr);
    const auto gpu_gj_nolap = download_as_double(ctx, d_gj);

    const double e_jl =
        max_log_psi_diff(gpu_sj.data(), gpu_lj.data(), cpu_sign.data(), cpu_log.data(), B);
    const double e_jg = max_rel_or_abs_diff(gpu_gj.data(), cpu_grad.data(), B * D);
    const double e_jlap = max_rel_or_abs_diff(gpu_lapj.data(), cpu_lap.data(), B);
    const double e_mg = max_rel_or_abs_diff(gpu_gm.data(), cpu_mgrad.data(), B * D);
    const double e_mlap = max_rel_or_abs_diff(gpu_lapm.data(), cpu_mlap.data(), B);
    const double e_jnolap = max_rel_or_abs_diff(gpu_gj_nolap.data(), cpu_grad.data(), B * D);
    CHECK_COND(e_jl < lp_tol, slabel + " jet log");
    CHECK_COND(e_jg < tol, slabel + " jet grad");
    CHECK_COND(e_jlap < tol, slabel + " jet lap");
    CHECK_COND(e_mg < tol, slabel + " jet metric grad");
    CHECK_COND(e_mlap < tol, slabel + " jet metric lap");
    CHECK_COND(e_jnolap < tol, slabel + " jet nullptr lap redirect");

    // 4. eval_param_grad_batch_view: test ALL 7 non-empty combinations (modes 1..7) + strided O!
    const std::size_t ld_O = P + 7;
    const T kSentinel = static_cast<T>(123.5);
    std::vector<T> h_O_init(B * ld_O, kSentinel);
    DeviceBuffer<T> d_O_buf(B * ld_O), d_pgrad(P), d_sv(B), d_lv(B);

    double max_e_grad = 0.0, max_e_O = 0.0, max_e_kfac = 0.0;
    const std::vector<unsigned> modes =
        test_all_7_vjp_combos ? std::vector<unsigned>{1, 2, 3, 4, 5, 6, 7}
                              : std::vector<unsigned>{3, 5, 7};
    for (unsigned m : modes) {
      const bool want_g = (m & 1u) != 0;
      const bool want_o = (m & 2u) != 0;
      const bool want_k = (m & 4u) != 0 && (S == 1);  // CPU multi-state KFAC only accumulated for s==0
      if ((m & 4u) != 0 && S > 1) continue;

      if (want_o) d_O_buf.upload(h_O_init.data(), h_O_init.size(), ctx.stream());
      DeviceMatrixView<T> o_view =
          want_o ? DeviceMatrixView<T>(d_O_buf.data(), B, P, ld_O) : DeviceMatrixView<T>{};
      DeviceKfacStats<T> d_kfac;

      gpu_wf.eval_param_grad_batch_view(ctx, B, d_R.data(), d_w.data(),
                                        want_g ? d_pgrad.data() : nullptr, o_view,
                                        want_k ? &d_kfac : nullptr, d_sv.data(), d_lv.data());
      if (want_g) {
        const auto gg = download_as_double(ctx, d_pgrad);
        max_e_grad = std::max(max_e_grad, max_rel_or_abs_diff(gg.data(), cpu_grad_w.data(), P));
      }
      if (want_o) {
        const auto go_raw = download_as_double(ctx, d_O_buf);
        std::vector<double> go_packed(B * P);
        bool pad_ok = true;
        for (std::size_t b = 0; b < B; ++b) {
          std::memcpy(go_packed.data() + b * P, go_raw.data() + b * ld_O, P * sizeof(double));
          for (std::size_t p = P; p < ld_O; ++p) {
            if (go_raw[b * ld_O + p] != static_cast<double>(kSentinel)) pad_ok = false;
          }
        }
        CHECK_COND(pad_ok, slabel + " strided spring_O padding corrupted (mode " + std::to_string(m) + ")");
        max_e_O = std::max(max_e_O, max_rel_or_abs_diff(go_packed.data(), cpu_O.data(), B * P));
      }
      if (want_k) {
        max_e_kfac = std::max(max_e_kfac, compare_kfac_stats(ctx, cpu_kfac, d_kfac,
                                                             slabel + " mode=" + std::to_string(m)));
      }
    }

    // Also verify unweighted `d_walker_weights == nullptr` grad
    gpu_wf.eval_param_grad_batch_view(ctx, B, d_R.data(), nullptr, d_pgrad.data(),
                                      DeviceMatrixView<T>{}, nullptr);
    const auto gg_u = download_as_double(ctx, d_pgrad);
    max_e_grad = std::max(max_e_grad, max_rel_or_abs_diff(gg_u.data(), cpu_grad_u.data(), P));

    std::printf(
        "[GPU %-24s] P=%6zu | lp=%.2e vg=%.2e vgm=%.2e jg=%.2e jl=%.2e ml=%.2e | O=%.2e g=%.2e kfac=%.2e\n",
        slabel.c_str(), P, e_lp, e_vg_g, e_vg_m, e_jg, e_jlap, e_mlap, max_e_O, max_e_grad,
        max_e_kfac);
    CHECK_COND(max_e_grad < tol, slabel + " param_grad mismatch");
    CHECK_COND(max_e_O < tol, slabel + " spring_O mismatch");
    CHECK_COND(max_e_kfac < tol, slabel + " KFAC mismatch");
  }

  // 5. HF Orbital-MSE Pretraining Loss & Gradient (all `S` states!)
  {
    const std::size_t na = sys.n_alpha();
    const std::size_t nb = sys.n_beta();
    std::vector<double> h_ta(B * S * na * na, 0.0), h_tb(B * S * nb * nb, 0.0);
    core::PCG64 trng(999);
    if (!h_ta.empty()) trng.fill_normal(h_ta.data(), h_ta.size(), 0.0, 0.5);
    if (!h_tb.empty()) trng.fill_normal(h_tb.data(), h_tb.size(), 0.0, 0.5);
    if constexpr (std::is_same_v<T, float>) {
      quantize_to_fp32(h_ta);
      quantize_to_fp32(h_tb);
    }
    const auto h_ta_T = cast_vec<T>(h_ta);
    const auto h_tb_T = cast_vec<T>(h_tb);
    DeviceBuffer<T> d_ta(h_ta_T.size()), d_tb(h_tb_T.size()), d_pre_grad(P);
    if (!h_ta_T.empty()) d_ta.upload(h_ta_T.data(), h_ta_T.size(), ctx.stream());
    if (!h_tb_T.empty()) d_tb.upload(h_tb_T.data(), h_tb_T.size(), ctx.stream());
    const double gpu_mse = gpu_wf.eval_orbitals_mse_grad_batch(
        ctx, B, d_R.data(), na > 0 ? d_ta.data() : nullptr, nb > 0 ? d_tb.data() : nullptr,
        d_pre_grad.data());
    const auto gpu_pre_grad = download_as_double(ctx, d_pre_grad);

    std::vector<double> cpu_pre_grad(P, 0.0);
    double cpu_mse = 0.0;
    const std::size_t k_tot = cpu_wf.layout().k_tot;
    const std::size_t K_det = cfg.determinants;
    const double inv_scale = 1.0 / static_cast<double>(B * k_tot * N * N);
    for (std::size_t b = 0; b < B; ++b) {
      core::ConstMatrixView Rb(h_R.data() + b * D, N, 3);
      std::vector<core::Tensor<double>> orbs_out;
      std::vector<double> dp(P, 0.0);
      cpu_wf.eval_orbitals_vjp(
          Rb, orbs_out,
          [&](const std::vector<core::Tensor<double>>& orbs,
              std::vector<core::Tensor<double>>& d_orbs) {
            d_orbs.resize(1);
            d_orbs[0].resize({k_tot, N, N}, true);
            const double* o_ptr = orbs[0].data();
            double* do_ptr = d_orbs[0].data();
            for (std::size_t sk = 0; sk < k_tot; ++sk) {
              const std::size_t st = sk / K_det;
              for (std::size_t i = 0; i < N; ++i) {
                for (std::size_t j = 0; j < N; ++j) {
                  double tgt = 0.0;
                  if (i < na && j < na) {
                    tgt = h_ta[((b * S + st) * na + i) * na + j];
                  } else if (i >= na && j >= na && nb > 0) {
                    tgt = h_tb[((b * S + st) * nb + (i - na)) * nb + (j - na)];
                  }
                  const std::size_t idx = (sk * N + i) * N + j;
                  const double diff = o_ptr[idx] - tgt;
                  cpu_mse += diff * diff * inv_scale;
                  do_ptr[idx] = 2.0 * diff * inv_scale;
                }
              }
            }
          },
          dp.data(), arena);
      core::linalg::axpy(P, 1.0, dp.data(), cpu_pre_grad.data());
    }
    const double e_mse = std::abs(gpu_mse - cpu_mse) / std::max(1.0, std::abs(cpu_mse));
    const double e_pre = max_rel_or_abs_diff(gpu_pre_grad.data(), cpu_pre_grad.data(), P);
    CHECK_COND(e_mse < tol, label + " pretrain MSE mismatch");
    CHECK_COND(e_pre < tol, label + " pretrain grad mismatch");
  }
}

void test_zero_neighbor_regime(CudaContext& ctx) {
  auto sys = make_be_system();
  auto cfg = make_small_fir_cfg();
  cfg.ee_cutoff = 0.5;
  cfg.en_cutoff = 0.5;
  cfg.jastrow_cutoff = 0.5;
  cfg.envelope_cutoff = 0.0;  // global envelope so determinants remain well-conditioned!

  const std::size_t B = 6;
  const std::size_t N = sys.num_electrons();
  const std::size_t D = 3 * N;
  const double tet[4][3] = {
      {1.0, 1.0, 1.0},
      {1.0, -1.0, -1.0},
      {-1.0, 1.0, -1.0},
      {-1.0, -1.0, 1.0},
  };
  std::vector<double> R(B * D, 0.0);
  for (std::size_t b = 0; b < B; ++b) {
    const double th = 0.23 * static_cast<double>(b);
    const double ct = std::cos(th), st = std::sin(th);
    for (std::size_t i = 0; i < N; ++i) {
      // Distinct radii >= 1.8 Bohr along tetrahedral axes -> E_u = 0, E_en = 0 AND full-rank A!
      const double rad = (1.8 + 0.55 * static_cast<double>(i) + 0.11 * static_cast<double>(b)) /
                         std::sqrt(3.0);
      const double x0 = tet[i][0] * rad;
      const double y0 = tet[i][1] * rad;
      const double z0 = tet[i][2] * rad;
      R[b * D + 3 * i + 0] = ct * x0 - st * y0;
      R[b * D + 3 * i + 1] = st * x0 + ct * y0;
      R[b * D + 3 * i + 2] = z0;
    }
  }
  // Perturb `envelope/*/sigma` from uniform 1.0 so same-spin rows at E_en=0, E_u=0 are linearly independent!
  verify_full_parity<double>(ctx, sys, cfg, B, 1e-10, "zero_nbr_F64", 0.5, true, R, true);
}

// Fill the next `bytes` of `ctx.arena()` with 0xFF so recycled scratch never looks zero-initialized
// (a fresh zero arena hid unwritten `ee_upair_ab` holes, which then unpacked to i=0, j=0).
void poison_ctx_arena(CudaContext& ctx, std::size_t bytes) {
  DeviceArenaScope poison_scope(ctx.arena());
  void* p = ctx.arena().allocate_bytes(bytes);
  CHECK_COND(cudaMemsetAsync(p, 0xFF, bytes, ctx.stream()) == cudaSuccess, "poison arena memset");
  ctx.synchronize();
}

void test_forced_overflow_fallback(CudaContext& ctx) {
  auto sys = make_ch4_system();
  auto cfg = make_small_fir_cfg();
  cfg.ee_cutoff = 5.0;
  cfg.en_cutoff = 5.0;
  cfg.max_ee_neighbors = 1;  // GUARANTEED overflow on 10e CH4!
  cfg.max_en_neighbors = 1;  // GUARANTEED e-n overflow on 5-atom CH4!

  FirNodusFormerWavefunction cpu_wf(sys, cfg, 77);
  std::vector<double> params(cpu_wf.params_data(), cpu_wf.params_data() + cpu_wf.num_params());
  params[cpu_wf.layout().reg.reg_scale.off] = 0.31;
  cpu_wf.set_params(params.data());

  GpuFirNodusFormer<double> gpu_wf(ctx, cpu_wf);
  CHECK_COND(gpu_wf.ee_neighbor_cap() == 1, "forced overflow ee_neighbor_cap");
  CHECK_COND(gpu_wf.en_neighbor_cap() == 1, "forced overflow en_neighbor_cap");
  CHECK_COND(gpu_wf.overflow_fallback_count() == 0, "initial overflow count");

  const std::size_t B = 6;
  const std::size_t N = sys.num_electrons();
  const std::size_t D = 3 * N;
  const std::vector<double> h_R = make_walkers(sys, B, 314, 0.7);
  const std::vector<double> h_M = make_metric_blocks(B, N);

  DeviceBuffer<double> d_R(B * D), d_M(h_M.size()), d_s(B), d_l(B), d_g(B * D), d_gm(B * D);
  d_R.upload(h_R.data(), B * D, ctx.stream());
  d_M.upload(h_M.data(), h_M.size(), ctx.stream());

  core::Arena arena(64 * 1024 * 1024);
  std::vector<double> cpu_s(B), cpu_l(B), cpu_g(B * D), cpu_gm(B * D);
  for (std::size_t b = 0; b < B; ++b) {
    core::ConstMatrixView Rb(h_R.data() + b * D, N, 3);
    const JetEvalResult jr = cpu_wf.eval_jet(Rb, cpu_g.data() + b * D, nullptr, arena);
    cpu_s[b] = jr.psi.sign_or_phase;
    cpu_l[b] = jr.psi.log_abs;
    cpu_wf.eval_jet(Rb, cpu_gm.data() + b * D, nullptr, arena, h_M.data() + b * N * 9);
  }

  // Call `eval_log_psi_batch` 4x (calibration + bucket warm-up + graph capture + graph replay)
  poison_ctx_arena(ctx, 32ULL << 20);
  for (int rep = 0; rep < 4; ++rep) {
    gpu_wf.eval_log_psi_batch(ctx, B, d_R.data(), d_s.data(), d_l.data());
  }
  const std::uint64_t lp_fb = gpu_wf.overflow_fallback_count();
  const auto glp = download_as_double(ctx, d_l);
  const double e_lp = max_rel_or_abs_diff(glp.data(), cpu_l.data(), B);
  CHECK_COND(gpu_wf.last_chunk_sizes()[0] == B,
             "overflow fallback eval_log_psi_batch calibrates to full chunk B");
  CHECK_COND(lp_fb >= 4, "expected overflow fallback on eval_log_psi_batch");
  CHECK_COND(e_lp < 1e-10, "overflow fallback eval_log_psi parity");

  gpu_wf.reset_overflow_fallback_count();
  CHECK_COND(gpu_wf.overflow_fallback_count() == 0, "reset_overflow_fallback_count");

  // Call `eval_val_grad_batch` 4x (calibration + warm-up + graph capture + replay) + metric
  poison_ctx_arena(ctx, 32ULL << 20);
  for (int rep = 0; rep < 4; ++rep) {
    gpu_wf.eval_val_grad_batch(ctx, B, d_R.data(), d_s.data(), d_l.data(), d_g.data());
  }
  CHECK_COND(gpu_wf.last_chunk_sizes()[1] == B,
             "overflow fallback eval_val_grad_batch calibrates to full chunk B");
  gpu_wf.eval_val_grad_batch(ctx, B, d_R.data(), d_s.data(), d_l.data(), d_gm.data(), d_M.data());
  const std::uint64_t vg_fb = gpu_wf.overflow_fallback_count();
  const auto gg = download_as_double(ctx, d_g);
  const auto ggm = download_as_double(ctx, d_gm);
  const double e_vg = max_rel_or_abs_diff(gg.data(), cpu_g.data(), B * D);
  const double e_vgm = max_rel_or_abs_diff(ggm.data(), cpu_gm.data(), B * D);
  std::printf("[OVERFLOW FALLBACK] lp_fb=%llu (e=%.2e) | vg_fb=%llu (e=%.2e, m=%.2e)\n",
              static_cast<unsigned long long>(lp_fb), e_lp,
              static_cast<unsigned long long>(vg_fb), e_vg, e_vgm);
  CHECK_COND(vg_fb >= 5, "expected overflow fallback on eval_val_grad_batch");
  CHECK_COND(e_vg < 1e-10, "overflow fallback eval_val_grad parity");
  CHECK_COND(e_vgm < 1e-10, "overflow fallback eval_val_grad metric parity");
}

void test_graph_replay_upload_and_spins(CudaContext& ctx) {
  auto sys = make_ch4_system();
  auto cfg = make_small_fir_cfg();
  FirNodusFormerWavefunction cpu_wf(sys, cfg, 101);
  std::vector<double> params(cpu_wf.params_data(), cpu_wf.params_data() + cpu_wf.num_params());
  params[cpu_wf.layout().reg.reg_scale.off] = 0.2;
  cpu_wf.set_params(params.data());

  GpuFirNodusFormer<double> gpu_wf(ctx, cpu_wf);
  const std::size_t B = 4;
  const std::size_t N = sys.num_electrons();
  const std::size_t D = 3 * N;
  const std::vector<double> h_R = make_walkers(sys, B, 555);
  core::Arena arena(64 * 1024 * 1024);

  // Create 22 distinct output buffers: i=0 calibrates `walker_bytes_`, i=1 warms the graph arena,
  // i=2..18 fill all 17 direct slots, and i=19..21 exercise the staging slot!
  DeviceBuffer<double> d_R(B * D);
  d_R.upload(h_R.data(), B * D, ctx.stream());
  std::vector<DeviceBuffer<double>> signs(22), logs(22), grads(22);
  for (int i = 0; i < 22; ++i) {
    signs[i].resize(B, false, ctx.stream());
    logs[i].resize(B, false, ctx.stream());
    grads[i].resize(B * D, false, ctx.stream());
    gpu_wf.eval_log_psi_batch(ctx, B, d_R.data(), signs[i].data(), logs[i].data());
    gpu_wf.eval_val_grad_batch(ctx, B, d_R.data(), signs[i].data(), logs[i].data(),
                               grads[i].data());
  }
  CHECK_COND(gpu_wf.last_chunk_sizes()[0] == B,
             "eval_log_psi_batch calibrates walker_bytes_ to full chunk B");
  CHECK_COND(gpu_wf.last_chunk_sizes()[1] == B,
             "eval_val_grad_batch calibrates walker_bytes_ to full chunk B");
  const auto log_0 = download_as_double(ctx, logs[0]);
  const auto log_21 = download_as_double(ctx, logs[21]);
  const auto grad_0 = download_as_double(ctx, grads[0]);
  const auto grad_21 = download_as_double(ctx, grads[21]);
  CHECK_COND(max_rel_or_abs_diff(log_21.data(), log_0.data(), B) < 1e-13,
             "graph staging vs direct log_psi");
  CHECK_COND(max_rel_or_abs_diff(grad_21.data(), grad_0.data(), B * D) < 1e-13,
             "graph staging vs direct val_grad");

  // Mutate `params` (including `reg_scale`, `embed`, `pair_w`) and replay captured graph slot `i=2`!
  params[cpu_wf.layout().reg.reg_scale.off] = -0.75;
  params[cpu_wf.layout().embed.off_w] += 0.3;
  params[cpu_wf.layout().attn_l0.pair_w.off_w] -= 0.25;
  cpu_wf.set_params(params.data());
  gpu_wf.upload_params(ctx, params.data());

  gpu_wf.eval_log_psi_batch(ctx, B, d_R.data(), signs[2].data(), logs[2].data());
  gpu_wf.eval_val_grad_batch(ctx, B, d_R.data(), signs[2].data(), logs[2].data(), grads[2].data());
  const auto log_upd = download_as_double(ctx, logs[2]);
  const auto grad_upd = download_as_double(ctx, grads[2]);

  std::vector<double> cpu_l_upd(B), cpu_g_upd(B * D);
  for (std::size_t b = 0; b < B; ++b) {
    core::ConstMatrixView Rb(h_R.data() + b * D, N, 3);
    const JetEvalResult jr = cpu_wf.eval_jet(Rb, cpu_g_upd.data() + b * D, nullptr, arena);
    cpu_l_upd[b] = jr.psi.log_abs;
  }
  CHECK_COND(max_rel_or_abs_diff(log_upd.data(), log_0.data(), B) > 1e-4,
             "upload_params must change graph replay output");
  CHECK_COND(max_rel_or_abs_diff(log_upd.data(), cpu_l_upd.data(), B) < 1e-10,
             "upload_params graph replay log parity");
  CHECK_COND(max_rel_or_abs_diff(grad_upd.data(), cpu_g_upd.data(), B * D) < 1e-10,
             "upload_params graph replay val_grad parity");

  // Mutate spins via `set_spins` (must invalidate captured graphs!)
  std::vector<double> flipped = cpu_wf.spins();
  for (double& sp : flipped) sp = -sp;
  cpu_wf.set_spins(flipped);
  gpu_wf.set_spins(ctx, flipped);

  gpu_wf.eval_log_psi_batch(ctx, B, d_R.data(), signs[2].data(), logs[2].data());
  gpu_wf.eval_val_grad_batch(ctx, B, d_R.data(), signs[2].data(), logs[2].data(), grads[2].data());
  const auto log_sp = download_as_double(ctx, logs[2]);
  const auto grad_sp = download_as_double(ctx, grads[2]);

  std::vector<double> cpu_l_sp(B), cpu_g_sp(B * D);
  for (std::size_t b = 0; b < B; ++b) {
    core::ConstMatrixView Rb(h_R.data() + b * D, N, 3);
    const JetEvalResult jr = cpu_wf.eval_jet(Rb, cpu_g_sp.data() + b * D, nullptr, arena);
    cpu_l_sp[b] = jr.psi.log_abs;
  }
  CHECK_COND(max_rel_or_abs_diff(log_sp.data(), cpu_l_sp.data(), B) < 1e-10,
             "set_spins invalidation log parity");
  CHECK_COND(max_rel_or_abs_diff(grad_sp.data(), cpu_g_sp.data(), B * D) < 1e-10,
             "set_spins invalidation val_grad parity");
  std::printf("[GRAPH REPLAY + UPLOAD + SPINS] OK\n");
}

void test_chunk_invariance(CudaContext& ctx) {
  auto sys = make_ch4_system();
  auto cfg = make_small_fir_cfg();
  FirNodusFormerWavefunction cpu_wf(sys, cfg, 202);
  std::vector<double> params(cpu_wf.params_data(), cpu_wf.params_data() + cpu_wf.num_params());
  params[cpu_wf.layout().reg.reg_scale.off] = 0.42;
  // Break uniform-init `sigma=1.0, pi=1.0` degeneracy so two same-spin electrons that both land
  // outside `en_cutoff` and `ee_cutoff` still receive distinct orbital envelopes (non-singular Slater).
  for (const auto& blk : cpu_wf.param_blocks()) {
    if (blk.name.find("envelope") != std::string::npos &&
        blk.name.find("sigma") != std::string::npos) {
      for (std::size_t i = 0; i < blk.size; ++i) {
        params[blk.offset + i] = 0.55 + 0.06 * static_cast<double>((i * 13 + 5) % 17);
      }
    }
  }
  cpu_wf.set_params(params.data());

  GpuFirNodusFormer<double> wf_full(ctx, cpu_wf);
  GpuFirNodusFormer<double> wf_c1(ctx, cpu_wf);
  wf_full.set_chunk_sizes(16, 16, 16, 16);
  wf_c1.set_chunk_sizes(1, 1, 1, 1);

  const std::size_t B = 7;
  const std::size_t D = sys.coord_dim();
  const std::size_t P = cpu_wf.num_params();
  const std::vector<double> h_R = make_walkers(sys, B, 777);
  std::vector<double> h_w(B);
  for (std::size_t b = 0; b < B; ++b) h_w[b] = 0.5 + 0.1 * static_cast<double>(b);

  DeviceBuffer<double> d_R(B * D), d_w(B);
  d_R.upload(h_R.data(), B * D, ctx.stream());
  d_w.upload(h_w.data(), B, ctx.stream());

  DeviceBuffer<double> s1(B), l1(B), g1(B * D), lap1(B), pg1(P), O1(B * P);
  DeviceBuffer<double> s2(B), l2(B), g2(B * D), lap2(B), pg2(P), O2(B * P);
  DeviceKfacStats<double> k1, k2;

  // Verify `eval_log_psi_batch` & `eval_val_grad_batch` calibrate past `B_c=1` and match `c=1`.
  wf_full.eval_log_psi_batch(ctx, B, d_R.data(), s1.data(), l1.data());
  wf_full.eval_log_psi_batch(ctx, B, d_R.data(), s1.data(), l1.data());
  wf_c1.eval_log_psi_batch(ctx, B, d_R.data(), s2.data(), l2.data());
  CHECK_COND(wf_full.last_chunk_sizes()[0] == B, "full log_psi calibrates to chunk B");
  CHECK_COND(wf_c1.last_chunk_sizes()[0] == 1, "chunk=1 log_psi budget respected");
  const double e_lp = max_rel_or_abs_diff(download_as_double(ctx, l1).data(),
                                          download_as_double(ctx, l2).data(), B);

  wf_full.eval_val_grad_batch(ctx, B, d_R.data(), s1.data(), l1.data(), g1.data());
  wf_full.eval_val_grad_batch(ctx, B, d_R.data(), s1.data(), l1.data(), g1.data());
  wf_c1.eval_val_grad_batch(ctx, B, d_R.data(), s2.data(), l2.data(), g2.data());
  CHECK_COND(wf_full.last_chunk_sizes()[1] == B, "full val_grad calibrates to chunk B");
  CHECK_COND(wf_c1.last_chunk_sizes()[1] == 1, "chunk=1 val_grad budget respected");
  const double e_vg = max_rel_or_abs_diff(download_as_double(ctx, g1).data(),
                                          download_as_double(ctx, g2).data(), B * D);

  wf_full.eval_jet_batch(ctx, B, d_R.data(), s1.data(), l1.data(), g1.data(), lap1.data());
  wf_c1.eval_jet_batch(ctx, B, d_R.data(), s2.data(), l2.data(), g2.data(), lap2.data());

  wf_full.eval_param_grad_batch(ctx, B, d_R.data(), d_w.data(), pg1.data(), O1.data(), &k1);
  wf_c1.eval_param_grad_batch(ctx, B, d_R.data(), d_w.data(), pg2.data(), O2.data(), &k2);

  CHECK_COND(wf_full.last_chunk_sizes()[1] > 1, "full Jet calibrates past chunk=1");
  CHECK_COND(wf_full.last_chunk_sizes()[2] > 1, "full VJP calibrates past chunk=1");
  CHECK_COND(wf_c1.last_chunk_sizes()[1] == 1, "chunk=1 Jet budget respected");
  CHECK_COND(wf_c1.last_chunk_sizes()[2] == 1, "chunk=1 VJP budget respected");

  const auto hO1 = download_as_double(ctx, O1);
  const auto hO2 = download_as_double(ctx, O2);
  const double e_l = max_rel_or_abs_diff(download_as_double(ctx, l1).data(),
                                         download_as_double(ctx, l2).data(), B);
  const double e_g = max_rel_or_abs_diff(download_as_double(ctx, g1).data(),
                                         download_as_double(ctx, g2).data(), B * D);
  const double e_lap = max_rel_or_abs_diff(download_as_double(ctx, lap1).data(),
                                           download_as_double(ctx, lap2).data(), B);
  const double e_pg = max_rel_or_abs_diff(download_as_double(ctx, pg1).data(),
                                          download_as_double(ctx, pg2).data(), P);
  const double e_O = max_rel_or_abs_diff(hO1.data(), hO2.data(), B * P);
  core::Arena cpu_arena(64 * 1024 * 1024);
  CpuRefKfacAccumulator cpu_kfac(cpu_wf.param_blocks());
  std::vector<double> cpu_O(B * P, 0.0);
  for (std::size_t b = 0; b < B; ++b) {
    core::ConstMatrixView Rb(h_R.data() + b * D, sys.num_electrons(), 3);
    cpu_wf.eval_param_grad(Rb, cpu_O.data() + b * P, nullptr, cpu_arena, &cpu_kfac);
  }
  cpu_kfac.scale_by_inv_b(B);
  const double e_O_cpu = max_rel_or_abs_diff(hO1.data(), cpu_O.data(), B * P);

  double e_k = 0.0;
  std::string worst_blk;
  double worst_k1_cpu = 0.0, worst_k2_cpu = 0.0;
  for (std::size_t bi = 0; bi < k1.num_blocks(); ++bi) {
    const auto& cb = cpu_kfac.blocks()[bi];
    for (std::size_t sub = 0; sub < k1[bi].kron.size(); ++sub) {
      const auto a1 = download_as_double(ctx, k1[bi].kron[sub].d_A);
      const auto a2 = download_as_double(ctx, k2[bi].kron[sub].d_A);
      const double dA = max_rel_or_abs_diff(a1.data(), a2.data(), a1.size());
      if (dA > e_k) {
        e_k = dA;
        worst_blk = k1[bi].meta.name + ".A";
        worst_k1_cpu = max_rel_or_abs_diff(a1.data(), cb.kron[sub].A.data(), a1.size());
        worst_k2_cpu = max_rel_or_abs_diff(a2.data(), cb.kron[sub].A.data(), a2.size());
      }
      const auto g1v = download_as_double(ctx, k1[bi].kron[sub].d_G);
      const auto g2v = download_as_double(ctx, k2[bi].kron[sub].d_G);
      const double dG = max_rel_or_abs_diff(g1v.data(), g2v.data(), g1v.size());
      if (dG > e_k) {
        e_k = dG;
        worst_blk = k1[bi].meta.name + ".G";
        worst_k1_cpu = max_rel_or_abs_diff(g1v.data(), cb.kron[sub].G.data(), g1v.size());
        worst_k2_cpu = max_rel_or_abs_diff(g2v.data(), cb.kron[sub].G.data(), g2v.size());
      }
    }
    if (k1[bi].has_diagonal()) {
      const auto d1v = download_as_double(ctx, k1[bi].d_diag);
      const auto d2v = download_as_double(ctx, k2[bi].d_diag);
      const double dd = max_rel_or_abs_diff(d1v.data(), d2v.data(), d1v.size());
      if (dd > e_k) {
        e_k = dd;
        worst_blk = k1[bi].meta.name + ".diag";
        worst_k1_cpu = max_rel_or_abs_diff(d1v.data(), cb.diag_sq.data(), d1v.size());
        worst_k2_cpu = max_rel_or_abs_diff(d2v.data(), cb.diag_sq.data(), d2v.size());
      }
    }
  }
  const double e_k1_cpu = compare_kfac_stats(ctx, cpu_kfac, k1, "chunk_inv k1 vs cpu");
  const double e_k2_cpu = compare_kfac_stats(ctx, cpu_kfac, k2, "chunk_inv k2 vs cpu");
  std::printf(
      "[CHUNK INVARIANCE c=1 vs full] lp=%.2e vg=%.2e l=%.2e g=%.2e lap=%.2e pg=%.2e O=%.2e "
      "O_cpu=%.2e kfac=%.2e k1_cpu=%.2e k2_cpu=%.2e (worst=%s %.2e/%.2e)\n",
      e_lp, e_vg, e_l, e_g, e_lap, e_pg, e_O, e_O_cpu, e_k, e_k1_cpu, e_k2_cpu, worst_blk.c_str(),
      worst_k1_cpu, worst_k2_cpu);
  CHECK_COND(e_lp < 1e-12 && e_vg < 1e-12, "log_psi/val_grad chunk invariance");
  CHECK_COND(e_l < 1e-12 && e_g < 1e-12 && e_lap < 1e-12, "Jet chunk invariance");
  CHECK_COND(e_pg < 1e-12 && e_O < 1e-12 && e_O_cpu < 1e-10 && e_k < 1e-12 && e_k1_cpu < 1e-10 &&
                 e_k2_cpu < 1e-10,
             "VJP/KFAC chunk invariance");
}

void test_singular_and_near_singular_slater(CudaContext& ctx) {
  auto check_singular = [&](std::size_t n_up, std::size_t n_dn, const std::string& tag) {
    SystemSpec sys;
    sys.ndim = 3;
    sys.nspins = {static_cast<int>(n_up), static_cast<int>(n_dn)};
    const std::size_t n_at = std::max<std::size_t>(1, (n_up + n_dn) / 4);
    for (std::size_t i = 0; i < n_at; ++i) {
      sys.atoms.emplace_back("Be", 4, std::array<double, 3>{2.5 * static_cast<double>(i), 0.0, 0.0});
    }
    FirNodusFormerConfig cfg = make_small_fir_cfg();
    cfg.determinants = 1;
    cfg.num_layers = 2;
    cfg.embed_dim = 16;
    cfg.num_heads = 2;
    cfg.heads_dim = 4;
    cfg.qk_dim = 4;
    cfg.mlp_hidden_dims = {16};
    cfg.dense_steps = std::vector<std::size_t>{1};
    cfg.lowrank_rank = 4;
    cfg.jastrow = JastrowKind::kNone;
    cfg.use_neural_pair_jastrow = false;
    cfg.use_register_jastrow = false;

    FirNodusFormerWavefunction cpu_wf(sys, cfg, 43);
    std::vector<double> zero_params(cpu_wf.num_params(), 0.0);
    cpu_wf.set_params(zero_params.data());
    GpuFirNodusFormer<double> gpu_wf(ctx, cpu_wf);

    const std::size_t D = sys.coord_dim();
    std::vector<double> coords(D);
    for (std::size_t i = 0; i < D; ++i) coords[i] = 0.07 * static_cast<double>(i + 1);
    DeviceBuffer<double> d_R(D), d_s(1), d_l(1), d_g(D), d_lap(1);
    d_R.upload(coords.data(), D, ctx.stream());

    gpu_wf.eval_log_psi_batch(ctx, 1, d_R.data(), d_s.data(), d_l.data());
    CHECK_COND(download_as_double(ctx, d_s)[0] == 0.0, tag + " singular log_psi sign");
    CHECK_COND(download_as_double(ctx, d_l)[0] == -INFINITY, tag + " singular log_psi log");

    gpu_wf.eval_val_grad_batch(ctx, 1, d_R.data(), d_s.data(), d_l.data(), d_g.data());
    CHECK_COND(download_as_double(ctx, d_s)[0] == 0.0, tag + " singular val_grad sign");
    CHECK_COND(download_as_double(ctx, d_g) == std::vector<double>(D, 0.0),
               tag + " singular val_grad grad");

    gpu_wf.eval_jet_batch(ctx, 1, d_R.data(), d_s.data(), d_l.data(), d_g.data(), d_lap.data());
    CHECK_COND(download_as_double(ctx, d_s)[0] == 0.0, tag + " singular jet sign");
    CHECK_COND(download_as_double(ctx, d_g) == std::vector<double>(D, 0.0),
               tag + " singular jet grad");
    CHECK_COND(download_as_double(ctx, d_lap)[0] == 0.0, tag + " singular jet lap");
  };

  // Both small (<=32 warp FP64 LU) and large (>32 nf_slater FP64 rescue)!
  check_singular(3, 3, "small_6e");
  check_singular(20, 20, "large_40e");

  // Near-singular two-same-spin-electrons close together (FP32 + FP64 stability check)
  {
    auto sys = make_ch4_system();
    auto cfg = make_small_fir_cfg();
    FirNodusFormerWavefunction cpu_wf(sys, cfg, 88);
    std::vector<double> params(cpu_wf.params_data(), cpu_wf.params_data() + cpu_wf.num_params());
    params[cpu_wf.layout().reg.reg_scale.off] = 0.2;
    cpu_wf.set_params(params.data());
    GpuFirNodusFormer<double> gpu64(ctx, cpu_wf);
    GpuFirNodusFormer<float> gpu32(ctx, cpu_wf);

    const std::size_t D = sys.coord_dim();
    std::vector<double> h_R = make_walkers(sys, 2, 919);
    // Bring electron 1 very close to same-spin electron 0 on walker 0:
    h_R[3] = h_R[0] + 1e-4;
    h_R[4] = h_R[1] - 1e-4;
    h_R[5] = h_R[2] + 1e-4;

    DeviceBuffer<double> d_R64(2 * D), d_s64(2), d_l64(2), d_g64(2 * D), d_lap64(2);
    d_R64.upload(h_R.data(), 2 * D, ctx.stream());
    gpu64.eval_jet_batch(ctx, 2, d_R64.data(), d_s64.data(), d_l64.data(), d_g64.data(),
                         d_lap64.data());

    const auto h_R32 = cast_vec<float>(h_R);
    DeviceBuffer<float> d_R32(2 * D), d_s32(2), d_l32(2), d_g32(2 * D), d_lap32(2);
    d_R32.upload(h_R32.data(), 2 * D, ctx.stream());
    gpu32.eval_jet_batch(ctx, 2, d_R32.data(), d_s32.data(), d_l32.data(), d_g32.data(),
                         d_lap32.data());

    const auto g64_l = download_as_double(ctx, d_l64);
    const auto g64_g = download_as_double(ctx, d_g64);
    const auto g64_lap = download_as_double(ctx, d_lap64);
    const auto g32_l = download_as_double(ctx, d_l32);
    const auto g32_lap = download_as_double(ctx, d_lap32);

    core::Arena arena(64 * 1024 * 1024);
    std::vector<double> cpu_l(2), cpu_g(2 * D), cpu_lap(2);
    for (std::size_t b = 0; b < 2; ++b) {
      const JetEvalResult jr =
          cpu_wf.eval_jet(core::ConstMatrixView(h_R.data() + b * D, sys.num_electrons(), 3),
                          cpu_g.data() + b * D, nullptr, arena);
      cpu_l[b] = jr.psi.log_abs;
      cpu_lap[b] = jr.lap_log_abs;
    }
    CHECK_COND(max_rel_or_abs_diff(g64_l.data(), cpu_l.data(), 2) < 1e-9, "near-singular F64 log");
    CHECK_COND(max_rel_or_abs_diff(g64_g.data(), cpu_g.data(), 2 * D) < 1e-8,
               "near-singular F64 grad");
    CHECK_COND(max_rel_or_abs_diff(g64_lap.data(), cpu_lap.data(), 2) < 1e-8,
               "near-singular F64 lap");
    CHECK_COND(std::isfinite(g32_l[0]) && std::isfinite(g32_lap[0]), "near-singular F32 finite");
  }
  std::printf("[SINGULAR & NEAR-SINGULAR SLATER] OK\n");
}

void test_iso_env_4atom_vjp_parity(CudaContext& ctx) {
  // Exercises L2-tiled 4-atom-per-thread isotropic envelope VJP+KFAC (`use_4atom_wave == true`)
  // with ALL boundary tails simultaneously:
  //   - `na = 65` (`65 % 4 == 1`, `n_act = 1` tail block)
  //   - `ne = 63` (`K = 16 -> D_out = 1008`, `1008 % 32 == 16`, `m < D_out` tail lanes)
  //   - `B = 10` (`8 + 2` multi-wave walker tail)
  //   - Both `envelope_cutoff = 0.0` (`HasCutoff = false`) and `envelope_cutoff = 6.0` (`true`)!
  SystemSpec sys;
  sys.ndim = 3;
  sys.nspins = {32, 31};
  for (std::size_t a = 0; a < 65; ++a) {
    sys.atoms.emplace_back("H", 1, std::array<double, 3>{2.0 * static_cast<double>(a), 0.0, 0.0});
  }

  for (double env_cut : {0.0, 6.0}) {
    FirNodusFormerConfig cfg = make_small_fir_cfg();
    cfg.num_layers = 1;
    cfg.embed_dim = 16;
    cfg.num_heads = 2;
    cfg.heads_dim = 4;
    cfg.qk_dim = 4;
    cfg.mlp_hidden_dims = {16};
    cfg.dense_steps = std::vector<std::size_t>{};
    cfg.determinants = 16;
    cfg.lowrank_rank = 2;
    cfg.ee_cutoff = 4.0;
    cfg.en_cutoff = 6.0;
    cfg.envelope_cutoff = env_cut;
    cfg.envelope.kind = EnvelopeKind::kIsotropic;
    cfg.use_neural_pair_jastrow = false;
    cfg.use_register_jastrow = false;
    cfg.jastrow = JastrowKind::kNone;

    FirNodusFormerWavefunction cpu_wf(sys, cfg, env_cut > 0.0 ? 311 : 307);
    std::vector<double> params(cpu_wf.params_data(), cpu_wf.params_data() + cpu_wf.num_params());
    for (const auto& blk : cpu_wf.param_blocks()) {
      if (blk.name.find("envelope") != std::string::npos &&
          blk.name.find("sigma") != std::string::npos) {
        for (std::size_t i = 0; i < blk.size; ++i) {
          params[blk.offset + i] = 0.55 + 0.05 * static_cast<double>((i * 11 + 3) % 19);
        }
      }
    }
    cpu_wf.set_params(params.data());
    GpuFirNodusFormer<double> gpu_wf(ctx, cpu_wf);

    const std::size_t B = 10;
    const std::size_t D = sys.coord_dim();
    const std::size_t P = cpu_wf.num_params();
    const std::vector<double> h_R = make_walkers(sys, B, 909);
    std::vector<double> h_w(B);
    for (std::size_t b = 0; b < B; ++b) h_w[b] = 0.4 + 0.13 * static_cast<double>(b);

    core::Arena cpu_arena(128 * 1024 * 1024);
    CpuRefKfacAccumulator cpu_kfac(cpu_wf.param_blocks());
    std::vector<double> cpu_grad(P, 0.0), tmp_g(P, 0.0);
    for (std::size_t b = 0; b < B; ++b) {
      std::fill(tmp_g.begin(), tmp_g.end(), 0.0);
      cpu_wf.eval_param_grad(core::ConstMatrixView(h_R.data() + b * D, sys.num_electrons(), 3),
                             tmp_g.data(), nullptr, cpu_arena, &cpu_kfac);
      for (std::size_t p = 0; p < P; ++p) cpu_grad[p] += h_w[b] * tmp_g[p];
    }
    cpu_kfac.scale_by_inv_b(B);

    DeviceBuffer<double> d_R(B * D), d_w(B), d_pg(P);
    d_R.upload(h_R.data(), B * D, ctx.stream());
    d_w.upload(h_w.data(), B, ctx.stream());
    DeviceKfacStats<double> gpu_kfac;
    gpu_wf.eval_param_grad_batch(ctx, B, d_R.data(), d_w.data(), d_pg.data(), nullptr, &gpu_kfac);

    const auto gpu_grad = download_as_double(ctx, d_pg);
    const double e_pg = max_rel_or_abs_diff(gpu_grad.data(), cpu_grad.data(), P);
    const double e_kf = compare_kfac_stats(ctx, cpu_kfac, gpu_kfac, "iso_4atom_vjp");
    std::printf("[ISO ENV 4-ATOM VJP cut=%.1f] grad=%.2e kfac=%.2e\n", env_cut, e_pg, e_kf);
    CHECK_COND(e_pg < 1e-10, "iso_4atom_vjp grad parity");
    CHECK_COND(e_kf < 1e-10, "iso_4atom_vjp kfac parity");
  }
}

}  // namespace

int main() {
  CudaContext ctx;

  // 1. Primary CH4 full FiR-NodusFormer (all features ON, non-zero reg_scale): FP64, FP32, TF32!
  {
    const auto sys = make_ch4_system();
    const auto cfg = make_small_fir_cfg();
    verify_full_parity<double>(ctx, sys, cfg, 8, 1e-10, "ch4_full_F64", 0.37, true);
    verify_full_parity<float>(ctx, sys, cfg, 8, 5e-4, "ch4_full_F32", 0.37, true);
    {
      ScopedMatmulPrecision tf32_guard(ctx, MatmulPrecision::kTensorTf32);
      verify_full_parity<float>(ctx, sys, cfg, 8, 8e-2, "ch4_full_TF32", 0.37, false, {}, false,
                                5e-3);
    }
  }

  // 2. Separate `jastrow_cutoff != ee_cutoff`, `envelope_cutoff > 0`, `Diagonal` env, `bias_orbitals`, `zora_features`
  {
    const auto sys = make_h2o_system();
    auto cfg = make_small_fir_cfg();
    cfg.ee_cutoff = 2.2;
    cfg.jastrow_cutoff = 3.6;
    cfg.en_cutoff = 3.2;
    cfg.envelope_cutoff = 4.6;
    cfg.envelope.kind = EnvelopeKind::kDiagonal;
    cfg.bias_orbitals = true;
    cfg.feature_layer.zora_features = true;
    verify_full_parity<double>(ctx, sys, cfg, 6, 1e-10, "h2o_sepjas_diagenv_F64", -0.25, true);
  }

  // 3. `use_register_jastrow=false`, `use_neural_pair_jastrow=false`, `en_cutoff=0`, `use_layer_norm=false`,
  //    `dense_steps={}`, `JastrowKind::kNone`, `Full` envelope with `envelope_cutoff > 0`
  {
    const auto sys = make_be_system();
    auto cfg = make_small_fir_cfg();
    cfg.num_layers = 3;
    cfg.dense_steps = std::vector<std::size_t>{};
    cfg.use_layer_norm = false;
    cfg.use_neural_pair_jastrow = false;
    cfg.use_register_jastrow = false;
    cfg.jastrow = JastrowKind::kNone;
    cfg.en_cutoff = 0.0;
    cfg.envelope_cutoff = 4.0;
    cfg.envelope.kind = EnvelopeKind::kFull;
    cfg.feature_layer.rescale_inputs = false;
    verify_full_parity<double>(ctx, sys, cfg, 6, 1e-10, "be_nodense_fullenv_F64", 0.0, true);
  }

  // 4. Multi-state (`states = 2`) with non-zero `state_scale`
  {
    const auto sys = make_li_system(false);
    auto cfg = make_small_fir_cfg();
    cfg.states = 2;
    cfg.state_scale = {0.15, -0.4};
    verify_full_parity<double>(ctx, sys, cfg, 6, 1e-10, "li_states2_F64", 0.29, false);
  }

  // 5. Spin-polarized (`nb = 0`) exercising zero-spin Register Jastrow slice & single-channel orbital_lr
  {
    const auto sys = make_li_system(true);
    auto cfg = make_small_fir_cfg();
    verify_full_parity<double>(ctx, sys, cfg, 6, 1e-10, "li_polarized_F64", 0.41, true);
  }

  // 6. Zero-neighbor regime (`E_u = 0`, `E_en = 0`)
  test_zero_neighbor_regime(ctx);

  // 7. Forced neighbor overflow + exact-CSR fallback verification
  test_forced_overflow_fallback(ctx);

  // 8. CUDA Graph repeated-call + `upload_params` + `set_spins` invalidation
  test_graph_replay_upload_and_spins(ctx);

  // 9. Multi-chunk invariance (`chunk = 1` vs full batch)
  test_chunk_invariance(ctx);

  // 10. Singular & near-singular Slater stability (`ne <= 32` and `ne > 32`)
  test_singular_and_near_singular_slater(ctx);

  // 11. L2-tiled 4-atom-per-thread isotropic envelope VJP + KFAC parity (`na=65, ne=63, B=10`)
  test_iso_env_4atom_vjp_parity(ctx);

  if (g_failures > 0) {
    std::cerr << "\n[SUMMARY] " << g_failures << " failure(s) in test_cuda_fir_nodusformer!\n";
    return 1;
  }
  std::cout << "\n[PASS] All test_cuda_fir_nodusformer checks passed!\n";
  return 0;
}
