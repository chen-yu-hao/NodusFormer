#include "ferminet/cuda/blas.hpp"
#include "ferminet/cuda/net.hpp"
#include "ferminet/cuda/spinor.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

#include "ferminet/core/arena.hpp"
#include "ferminet/core/linalg.hpp"
#include "ferminet/core/parallel.hpp"
#include "ferminet/core/rng.hpp"
#include "ferminet/core/vjp.hpp"

namespace {

using namespace ferminet;
using namespace ferminet::cuda;

double rel_err(double got, double ref) {
  if (!std::isfinite(got) || !std::isfinite(ref)) return 1.0e300;
  return std::abs(got - ref) / std::max(1.0, std::abs(ref));
}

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

int g_failures = 0;

#define CHECK_COND(cond, msg)                                                           \
  do {                                                                                  \
    if (!(cond)) {                                                                      \
      std::cerr << "[FAIL] " << __FILE__ << ":" << __LINE__ << " — " << (msg) << "\n"; \
      ++g_failures;                                                                     \
    }                                                                                   \
  } while (0)

SystemSpec make_test_system(const std::string& name) {
  SystemSpec s;
  s.ndim = 3;
  if (name == "He") {
    s.atoms = {Atom("He", 2, {0.0, 0.0, 0.0})};
    s.nspins = {1, 1};
  } else if (name == "Be") {
    s.atoms = {Atom("Be", 4, {0.0, 0.0, 0.0})};
    s.nspins = {2, 2};
  } else if (name == "C") {
    s.atoms = {Atom("C", 6, {0.0, 0.0, 0.0})};
    s.nspins = {4, 2};
  } else if (name == "CH4") {
    const double d = 1.188;
    s.atoms = {
        Atom("C", 6, {0.0, 0.0, 0.0}),
        Atom("H", 1, {+d, +d, +d}),
        Atom("H", 1, {+d, -d, -d}),
        Atom("H", 1, {-d, +d, -d}),
        Atom("H", 1, {-d, -d, +d}),
    };
    s.nspins = {5, 5};
  } else if (name == "N2") {
    s.atoms = {
        Atom("N", 7, {0.0, 0.0, -1.037}),
        Atom("N", 7, {0.0, 0.0, +1.037}),
    };
    s.nspins = {7, 7};
  } else if (name == "LiH_PBC") {
    s.atoms = {
        Atom("Li", 3, {0.1, 0.2, 0.1}),
        Atom("H", 1, {1.8, 1.6, 1.9}),
    };
    s.nspins = {2, 2};
    // Non-orthogonal triclinic 3D cell:
    const double lat[9] = {
        4.2, 0.3, 0.1,
        0.2, 4.4, 0.25,
        0.15, 0.2, 4.5,
    };
    s.pbc = LatticeSpec::from_lattice(lat);
  } else {
    throw std::invalid_argument("Unknown test system: " + name);
  }
  return s;
}

/// Generate well-separated physical walker configurations around nuclei (`[B, 3 * N_e]`).
std::vector<double> make_walkers(const SystemSpec& sys, std::size_t B, std::uint64_t seed) {
  const std::size_t ne = sys.num_electrons();
  const std::size_t na = sys.num_atoms();
  const std::size_t D = 3 * ne;
  core::PCG64 rng(seed);
  std::vector<double> R(B * D, 0.0);
  for (std::size_t b = 0; b < B; ++b) {
    for (std::size_t i = 0; i < ne; ++i) {
      const auto& at = sys.atoms[i % na];
      double g[3];
      rng.fill_normal(g, 3, 0.0, 0.65);
      const int sx = static_cast<int>(i % 3) - 1;
      const int sy = static_cast<int>((i / 3) % 3) - 1;
      R[b * D + 3 * i + 0] = at.coords[0] + g[0] + 0.15 * static_cast<double>(sx);
      R[b * D + 3 * i + 1] = at.coords[1] + g[1] + 0.15 * static_cast<double>(sy);
      R[b * D + 3 * i + 2] = at.coords[2] + g[2];
    }
  }
  return R;
}

/// Equilibrate walkers via Metropolis-Hastings under `|Psi(R)|^2` on GPU so walkers sample the
/// physical VMC distribution rather than sitting on unphysical nodal singularities (`Psi ~ 0`).
template <typename GpuWf>
void equilibrate_walkers_mcmc(CudaContext& ctx,
                              const GpuWf& gpu_wf,
                              std::vector<double>& h_R,
                              std::size_t B,
                              int n_steps = 12,
                              double step_sigma = 0.25,
                              std::uint64_t seed = 2026ULL) {
  using T = typename std::remove_const_t<std::remove_pointer_t<decltype(gpu_wf.d_params())>>;
  const std::size_t ne = gpu_wf.system().num_electrons();
  const std::size_t D = 3 * ne;
  const double eff_sigma =
      step_sigma / std::sqrt(static_cast<double>(std::max<std::size_t>(1, ne / 2)));
  core::PCG64 rng(seed);

  DeviceBuffer<T> d_R_cur(B * D), d_R_prop(B * D);
  DeviceBuffer<T> d_s_cur(B), d_l_cur(B), d_s_prop(B), d_l_prop(B);

  auto upload_r = [&](const std::vector<double>& src, DeviceBuffer<T>& dst) {
    std::vector<T> tmp(src.size());
    for (std::size_t i = 0; i < src.size(); ++i) tmp[i] = static_cast<T>(src[i]);
    dst.upload(tmp.data(), tmp.size(), ctx.stream());
  };

  upload_r(h_R, d_R_cur);
  gpu_wf.eval_log_psi_batch(ctx, B, d_R_cur.data(), d_s_cur.data(), d_l_cur.data());
  std::vector<T> l_cur_t(B), l_prop_t(B), s_prop_t(B);
  d_l_cur.download(l_cur_t.data(), B, ctx.stream());
  ctx.synchronize();

  std::vector<double> R_prop(B * D);
  for (int step = 0; step < n_steps; ++step) {
    for (std::size_t i = 0; i < B * D; ++i) {
      double z = 0.0;
      rng.fill_normal(&z, 1, 0.0, eff_sigma);
      R_prop[i] = h_R[i] + z;
    }
    upload_r(R_prop, d_R_prop);
    gpu_wf.eval_log_psi_batch(ctx, B, d_R_prop.data(), d_s_prop.data(), d_l_prop.data());
    d_l_prop.download(l_prop_t.data(), B, ctx.stream());
    d_s_prop.download(s_prop_t.data(), B, ctx.stream());
    ctx.synchronize();

    for (std::size_t b = 0; b < B; ++b) {
      if (static_cast<double>(s_prop_t[b]) == 0.0) continue;
      const double log_acc =
          2.0 * (static_cast<double>(l_prop_t[b]) - static_cast<double>(l_cur_t[b]));
      double u = 0.5;
      rng.fill_uniform(&u, 1);
      if (log_acc >= 0.0 || std::log(std::max(u, 1e-300)) < log_acc) {
        std::memcpy(h_R.data() + b * D, R_prop.data() + b * D, D * sizeof(double));
        l_cur_t[b] = l_prop_t[b];
      }
    }
  }
}

/// Quantize `double` vector through `float` so CPU FP64 reference evaluates at the exact same
/// IEEE-754 FP32 inputs (`theta`, `R`, `metric`, `weights`) uploaded to `GpuWavefunction<float>`.
inline void quantize_to_fp32_grid(std::vector<double>& v) {
  for (double& x : v) x = static_cast<double>(static_cast<float>(x));
}

template <typename CpuWf>
CpuWf make_fp32_quantized_cpu_wf(const CpuWf& src) {
  CpuWf cpy = src;
  std::vector<double> th(cpy.num_params());
  cpy.get_params(th.data());
  quantize_to_fp32_grid(th);
  cpy.set_params(th.data());
  return cpy;
}
/// Exact CPU KFAC curvature accumulator matching `KfacCurvatureEstimator` (`(1, 2)` variance = 0.5).
class CpuRefKfacAccumulator final : public KfacBlockAccumulator {
 public:
  struct SubKron {
    std::size_t d_a = 0, d_g = 0;
    core::Tensor<double> A, G;
  };
  struct BlockAcc {
    ParamBlockMeta meta;
    std::vector<SubKron> kron;
    std::vector<double> diag_sq;
    std::vector<double> diag_sum;
  };

  explicit CpuRefKfacAccumulator(const std::vector<ParamBlockMeta>& blocks) {
    blocks_.resize(blocks.size());
    for (std::size_t bi = 0; bi < blocks.size(); ++bi) {
      const auto& m = blocks[bi];
      blocks_[bi].meta = m;
      if (m.kfac_type == ParamBlockType::DenseKronecker ||
          m.kfac_type == ParamBlockType::RepeatedDenseKronecker) {
        const std::size_t d_a = m.in_dim + (m.has_bias ? 1 : 0);
        const std::size_t d_g = m.out_dim;
        blocks_[bi].kron.resize(1);
        blocks_[bi].kron[0].d_a = d_a;
        blocks_[bi].kron[0].d_g = d_g;
        blocks_[bi].kron[0].A.resize({d_a, d_a}, true);
        blocks_[bi].kron[0].G.resize({d_g, d_g}, true);
      } else if (m.kfac_type == ParamBlockType::QmcBlockedDense) {
        const std::size_t na = (m.shape.size() >= 3) ? m.shape[2] : m.repeat_count;
        blocks_[bi].kron.resize(na);
        for (std::size_t j = 0; j < na; ++j) {
          blocks_[bi].kron[j].d_a = 3;
          blocks_[bi].kron[j].d_g = m.out_dim;
          blocks_[bi].kron[j].A.resize({3, 3}, true);
          blocks_[bi].kron[j].G.resize({m.out_dim, m.out_dim}, true);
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

struct ParityErrors {
  std::size_t sign_mismatches = 0;
  double max_log_err = 0.0;
  double max_grad_err = 0.0;
  double max_lap_err = 0.0;
  double max_pgrad_err = 0.0;
};

template <typename T>
std::vector<T> cast_vec(const std::vector<double>& src) {
  std::vector<T> out(src.size());
  for (std::size_t i = 0; i < src.size(); ++i) out[i] = static_cast<T>(src[i]);
  return out;
}

template <typename T>
std::vector<double> download_as_double(CudaContext& ctx, const DeviceBuffer<T>& buf) {
  std::vector<T> h(buf.size());
  buf.download(h.data(), buf.size(), ctx.stream());
  ctx.synchronize();
  std::vector<double> out(h.size());
  for (std::size_t i = 0; i < h.size(); ++i) out[i] = static_cast<double>(h[i]);
  return out;
}

/// Compare `GpuWavefunction<T>` against `cpu_wf` on `check_indices` walkers out of `B`!
template <typename T>
ParityErrors verify_gpu_vs_cpu_subset(CudaContext& ctx,
                                      const Wavefunction& cpu_wf,
                                      const GpuWavefunction<T>& gpu_wf,
                                      const std::vector<double>& h_R,
                                      std::size_t B,
                                      const std::vector<std::size_t>& check_indices,
                                      const double* h_metric_chol_LT = nullptr) {
  const std::size_t ne = cpu_wf.system().num_electrons();
  const std::size_t D = 3 * ne;
  const std::size_t P = cpu_wf.num_params();

  std::vector<double> h_R_eval = h_R;
  if constexpr (std::is_same_v<T, float>) {
    quantize_to_fp32_grid(h_R_eval);
  }
  const auto h_R_T = cast_vec<T>(h_R_eval);
  DeviceBuffer<T> d_R(B * D);
  d_R.upload(h_R_T.data(), B * D, ctx.stream());

  std::vector<double> h_metric_eval;
  DeviceBuffer<T> d_metric;
  if (h_metric_chol_LT != nullptr) {
    h_metric_eval.assign(h_metric_chol_LT, h_metric_chol_LT + B * ne * 9);
    if constexpr (std::is_same_v<T, float>) {
      quantize_to_fp32_grid(h_metric_eval);
    }
    std::vector<T> m_T = cast_vec<T>(h_metric_eval);
    d_metric.resize(m_T.size());
    d_metric.upload(m_T.data(), m_T.size(), ctx.stream());
  }

  DeviceBuffer<T> d_sign_lp(B), d_log_lp(B);
  gpu_wf.eval_log_psi_batch(ctx, B, d_R.data(), d_sign_lp.data(), d_log_lp.data());

  DeviceBuffer<T> d_sign_j(B), d_log_j(B), d_grad_r(B * D), d_lap_r(B);
  gpu_wf.eval_jet_batch(ctx, B, d_R.data(), d_sign_j.data(), d_log_j.data(), d_grad_r.data(),
                        d_lap_r.data(), h_metric_chol_LT != nullptr ? d_metric.data() : nullptr);

  const auto sign_lp = download_as_double(ctx, d_sign_lp);
  const auto log_lp = download_as_double(ctx, d_log_lp);
  const auto sign_j = download_as_double(ctx, d_sign_j);
  const auto log_j = download_as_double(ctx, d_log_j);
  const auto grad_r = download_as_double(ctx, d_grad_r);
  const auto lap_r = download_as_double(ctx, d_lap_r);

  // Also test `eval_param_grad_batch` with non-uniform weights supported on `check_indices`:
  std::vector<double> h_w(B, 0.0);
  for (std::size_t k = 0; k < check_indices.size(); ++k) {
    const std::size_t b = check_indices[k];
    h_w[b] = 0.35 * std::cos(0.7 * static_cast<double>(k) + 0.2) + 0.55;
  }
  if constexpr (std::is_same_v<T, float>) {
    quantize_to_fp32_grid(h_w);
  }
  const auto h_w_T = cast_vec<T>(h_w);
  DeviceBuffer<T> d_w(B), d_pgrad(P), d_sign_v(B), d_log_v(B);
  d_w.upload(h_w_T.data(), B, ctx.stream());
  gpu_wf.eval_param_grad_batch(ctx, B, d_R.data(), d_w.data(), d_pgrad.data(), nullptr, nullptr,
                               d_sign_v.data(), d_log_v.data());
  const auto gpu_pgrad = download_as_double(ctx, d_pgrad);
  const auto sign_v = download_as_double(ctx, d_sign_v);
  const auto log_v = download_as_double(ctx, d_log_v);

  core::Arena arena(64 * 1024 * 1024);
  std::vector<double> cpu_grad(D), cpu_dp(P), cpu_pgrad_ref(P, 0.0);
  const std::size_t M = check_indices.size();
  std::vector<double> g_log_lp, g_log_v, g_log_j(M), c_log(M);
  std::vector<double> g_lap(M), c_lap(M);
  std::vector<double> g_grad(M * D), c_grad(M * D);
  if (h_metric_chol_LT == nullptr) {
    g_log_lp.resize(M);
    g_log_v.resize(M);
  }
  ParityErrors err{};

  for (std::size_t idx = 0; idx < M; ++idx) {
    const std::size_t b = check_indices[idx];
    core::ConstMatrixView Rb(h_R_eval.data() + b * D, ne, 3);
    const double* mb =
        (h_metric_chol_LT != nullptr) ? (h_metric_eval.data() + b * ne * 9) : nullptr;

    if (h_metric_chol_LT == nullptr) {
      const PsiVal pv = cpu_wf.eval_log_psi(Rb, arena);
      if (sign_lp[b] != pv.sign_or_phase || sign_v[b] != pv.sign_or_phase) ++err.sign_mismatches;
      g_log_lp[idx] = log_lp[b];
      g_log_v[idx] = log_v[b];
    }

    const JetEvalResult jr = cpu_wf.eval_jet(Rb, cpu_grad.data(), nullptr, arena, mb);
    CHECK_COND(jr.psi.sign_or_phase != 0.0 && std::isfinite(jr.psi.log_abs),
               "Singular wavefunction encountered in test walker");
    if (sign_j[b] != jr.psi.sign_or_phase) ++err.sign_mismatches;
    g_log_j[idx] = log_j[b];
    c_log[idx] = jr.psi.log_abs;
    g_lap[idx] = lap_r[b];
    c_lap[idx] = jr.lap_log_abs;
    for (std::size_t d = 0; d < D; ++d) {
      g_grad[idx * D + d] = grad_r[b * D + d];
      c_grad[idx * D + d] = cpu_grad[d];
    }

    std::fill(cpu_dp.begin(), cpu_dp.end(), 0.0);
    cpu_wf.eval_param_grad(Rb, cpu_dp.data(), nullptr, arena, nullptr);
    core::linalg::axpy(P, h_w[b], cpu_dp.data(), cpu_pgrad_ref.data());
  }

  err.max_log_err = max_rel_or_abs_diff(g_log_j.data(), c_log.data(), M);
  if (h_metric_chol_LT == nullptr) {
    err.max_log_err = std::max(err.max_log_err, max_rel_or_abs_diff(g_log_lp.data(), c_log.data(), M));
    err.max_log_err = std::max(err.max_log_err, max_rel_or_abs_diff(g_log_v.data(), c_log.data(), M));
  }
  err.max_grad_err = max_rel_or_abs_diff(g_grad.data(), c_grad.data(), M * D);
  err.max_lap_err = max_rel_or_abs_diff(g_lap.data(), c_lap.data(), M);
  err.max_pgrad_err = max_rel_or_abs_diff(gpu_pgrad.data(), cpu_pgrad_ref.data(), P);
  return err;
}

template <typename T>
void verify_spring_O_and_kfac(CudaContext& ctx,
                              const Wavefunction& cpu_wf,
                              GpuWavefunction<T>& gpu_wf,
                              const std::vector<double>& h_R,
                              std::size_t B,
                              double tol,
                              const std::string& label) {
  const std::size_t ne = cpu_wf.system().num_electrons();
  const std::size_t D = 3 * ne;
  const std::size_t P = cpu_wf.num_params();

  // Force uneven multi-chunk boundary (`chunk = 19` on `B = 48`)!
  gpu_wf.set_chunk_sizes(23, 17, 19);

  std::vector<double> h_R_eval = h_R;
  if constexpr (std::is_same_v<T, float>) {
    quantize_to_fp32_grid(h_R_eval);
  }
  const auto h_R_T = cast_vec<T>(h_R_eval);
  std::vector<double> h_w(B);
  for (std::size_t b = 0; b < B; ++b) {
    h_w[b] = 0.3 * std::sin(0.31 * static_cast<double>(b) + 0.4) + 0.5;
  }
  if constexpr (std::is_same_v<T, float>) {
    quantize_to_fp32_grid(h_w);
  }
  const auto h_w_T = cast_vec<T>(h_w);

  DeviceBuffer<T> d_R(B * D), d_w(B), d_grad(P);
  d_R.upload(h_R_T.data(), B * D, ctx.stream());
  d_w.upload(h_w_T.data(), B, ctx.stream());

  // Use padded row stride `ld = P + 7` to test strided `DeviceMatrixView<T>` too!
  const std::size_t ld_O = P + 7;
  DeviceBuffer<T> d_O_buf(B * ld_O);
  d_O_buf.zero(ctx.stream());
  DeviceMatrixView<T> d_O_view(d_O_buf.data(), B, P, ld_O);

  DeviceKfacStats<T> d_kfac;
  gpu_wf.eval_param_grad_batch(ctx, B, d_R.data(), d_w.data(), d_grad.data(), d_O_view, &d_kfac);

  // Also test KFAC-only path (`d_spring_O = nullptr`)!
  DeviceBuffer<T> d_grad2(P);
  DeviceKfacStats<T> d_kfac2;
  gpu_wf.eval_param_grad_batch(ctx, B, d_R.data(), d_w.data(), d_grad2.data(), nullptr, &d_kfac2);

  const auto gpu_grad = download_as_double(ctx, d_grad);
  const auto gpu_grad2 = download_as_double(ctx, d_grad2);
  const auto gpu_O_raw = download_as_double(ctx, d_O_buf);

  core::Arena arena(64 * 1024 * 1024);
  CpuRefKfacAccumulator cpu_kfac(cpu_wf.param_blocks());
  std::vector<double> cpu_O(B * P, 0.0);
  std::vector<double> cpu_grad(P, 0.0);

  for (std::size_t b = 0; b < B; ++b) {
    core::ConstMatrixView Rb(h_R_eval.data() + b * D, ne, 3);
    double* row_b = cpu_O.data() + b * P;
    cpu_wf.eval_param_grad(Rb, row_b, nullptr, arena, &cpu_kfac);
    core::linalg::axpy(P, h_w[b], row_b, cpu_grad.data());
  }
  cpu_kfac.scale_by_inv_b(B);

  std::vector<double> gpu_O_packed(B * P);
  for (std::size_t b = 0; b < B; ++b) {
    std::memcpy(gpu_O_packed.data() + b * P, gpu_O_raw.data() + b * ld_O, P * sizeof(double));
  }
  const double max_g_err = std::max(max_rel_or_abs_diff(gpu_grad.data(), cpu_grad.data(), P),
                                    max_rel_or_abs_diff(gpu_grad2.data(), cpu_grad.data(), P));
  const double max_o_err = max_rel_or_abs_diff(gpu_O_packed.data(), cpu_O.data(), B * P);
  double max_kfac_err = 0.0;

  for (std::size_t bi = 0; bi < cpu_kfac.blocks().size(); ++bi) {
    const auto& cb = cpu_kfac.blocks()[bi];
    const auto& gb1 = d_kfac[bi];
    const auto& gb2 = d_kfac2[bi];
    CHECK_COND(gb1.kron.size() == cb.kron.size(), label + " kron sub-block count");
    for (std::size_t sub = 0; sub < cb.kron.size(); ++sub) {
      const auto gA1 = download_as_double(ctx, gb1.kron[sub].d_A);
      const auto gG1 = download_as_double(ctx, gb1.kron[sub].d_G);
      const auto gA2 = download_as_double(ctx, gb2.kron[sub].d_A);
      const auto gG2 = download_as_double(ctx, gb2.kron[sub].d_G);
      max_kfac_err = std::max(
          max_kfac_err, max_rel_or_abs_diff(gA1.data(), cb.kron[sub].A.data(), gA1.size()));
      max_kfac_err = std::max(
          max_kfac_err, max_rel_or_abs_diff(gA2.data(), cb.kron[sub].A.data(), gA2.size()));
      max_kfac_err = std::max(
          max_kfac_err, max_rel_or_abs_diff(gG1.data(), cb.kron[sub].G.data(), gG1.size()));
      max_kfac_err = std::max(
          max_kfac_err, max_rel_or_abs_diff(gG2.data(), cb.kron[sub].G.data(), gG2.size()));
    }
    if (!cb.diag_sq.empty()) {
      const auto gd1 = download_as_double(ctx, gb1.d_diag);
      const auto gs1 = download_as_double(ctx, gb1.d_diag_sum);
      const auto gd2 = download_as_double(ctx, gb2.d_diag);
      max_kfac_err =
          std::max(max_kfac_err, max_rel_or_abs_diff(gd1.data(), cb.diag_sq.data(), gd1.size()));
      max_kfac_err =
          std::max(max_kfac_err, max_rel_or_abs_diff(gd2.data(), cb.diag_sq.data(), gd2.size()));
      max_kfac_err =
          std::max(max_kfac_err, max_rel_or_abs_diff(gs1.data(), cb.diag_sum.data(), gs1.size()));
    }
  }

  gpu_wf.set_chunk_sizes(4096, 256, 256);

  std::printf("  [SPRING+KFAC] %-34s | O_err=%.2e | grad_err=%.2e | kfac_err=%.2e\n",
              label.c_str(), max_o_err, max_g_err, max_kfac_err);
  CHECK_COND(max_o_err < tol, label + " spring_O error exceeded tol");
  CHECK_COND(max_g_err < tol, label + " weighted grad error exceeded tol");
  CHECK_COND(max_kfac_err < tol, label + " KFAC stats error exceeded tol");
}

template <typename CpuWf, typename GpuWf, typename T>
void verify_orbital_mse_pretrain(CudaContext& ctx,
                                 const CpuWf& cpu_wf,
                                 GpuWf& gpu_wf,
                                 const std::vector<double>& h_R,
                                 std::size_t B,
                                 bool is_full_det,
                                 double tol,
                                 const std::string& label) {
  const std::size_t ne = cpu_wf.system().num_electrons();
  const std::size_t na = cpu_wf.system().n_alpha();
  const std::size_t nb = cpu_wf.system().n_beta();
  const std::size_t D = 3 * ne;
  const std::size_t P = cpu_wf.num_params();

  gpu_wf.set_chunk_sizes(4096, 256, 17);  // test uneven chunking!

  // Deterministic synthetic SCF target matrices `[B, 1, na, na]` & `[B, 1, nb, nb]`:
  core::PCG64 rng(777ULL);
  std::vector<double> h_ta(B * na * na, 0.0), h_tb(B * nb * nb, 0.0);
  if (!h_ta.empty()) rng.fill_normal(h_ta.data(), h_ta.size(), 0.0, 0.5);
  if (!h_tb.empty()) rng.fill_normal(h_tb.data(), h_tb.size(), 0.0, 0.5);

  const CpuWf cpu_ref =
      std::is_same_v<T, float> ? make_fp32_quantized_cpu_wf(cpu_wf) : cpu_wf;

  std::vector<double> h_R_eval = h_R;
  std::vector<double> h_ta_eval = h_ta;
  std::vector<double> h_tb_eval = h_tb;
  if constexpr (std::is_same_v<T, float>) {
    quantize_to_fp32_grid(h_R_eval);
    quantize_to_fp32_grid(h_ta_eval);
    quantize_to_fp32_grid(h_tb_eval);
  }
  const auto h_R_T = cast_vec<T>(h_R_eval);
  const auto h_ta_T = cast_vec<T>(h_ta_eval);
  const auto h_tb_T = cast_vec<T>(h_tb_eval);

  DeviceBuffer<T> d_R(B * D), d_ta(h_ta.size()), d_tb(h_tb.size()), d_grad(P);
  d_R.upload(h_R_T.data(), B * D, ctx.stream());
  if (!h_ta.empty()) d_ta.upload(h_ta_T.data(), h_ta.size(), ctx.stream());
  if (!h_tb.empty()) d_tb.upload(h_tb_T.data(), h_tb.size(), ctx.stream());

  const double gpu_loss = gpu_wf.eval_orbitals_mse_grad_batch(
      ctx, B, d_R.data(), h_ta.empty() ? nullptr : d_ta.data(),
      h_tb.empty() ? nullptr : d_tb.data(), d_grad.data());
  const auto gpu_grad = download_as_double(ctx, d_grad);

  // Reference CPU MSE & gradient via `cpu_ref.eval_orbitals_vjp`:
  core::Arena arena(64 * 1024 * 1024);
  std::vector<double> cpu_grad(P, 0.0);
  double cpu_loss = 0.0;

  for (std::size_t b = 0; b < B; ++b) {
    core::ConstMatrixView Rb(h_R_eval.data() + b * D, ne, 3);
    std::vector<core::Tensor<double>> orbs;
    cpu_ref.eval_orbitals_vjp(
        Rb, orbs,
        [&](const std::vector<core::Tensor<double>>& o, std::vector<core::Tensor<double>>& cot) {
          const std::size_t K_det = cpu_ref.config().determinants;
          if (is_full_det) {
            const double inv_n = 1.0 / static_cast<double>(B * K_det * ne * ne);
            for (std::size_t k = 0; k < K_det; ++k) {
              for (std::size_t i = 0; i < ne; ++i) {
                for (std::size_t j = 0; j < ne; ++j) {
                  double tv = 0.0;
                  if (i < na && j < na) tv = h_ta_eval[b * na * na + i * na + j];
                  else if (i >= na && j >= na) tv = h_tb_eval[b * nb * nb + (i - na) * nb + (j - na)];
                  const double d = o[0](k, i, j) - tv;
                  cpu_loss += d * d * inv_n;
                  cot[0](k, i, j) = 2.0 * d * inv_n;
                }
              }
            }
          } else {
            std::size_t ch = 0;
            if (na > 0) {
              const double inv_na = 1.0 / static_cast<double>(B * K_det * na * na);
              for (std::size_t k = 0; k < K_det; ++k) {
                for (std::size_t i = 0; i < na; ++i) {
                  for (std::size_t j = 0; j < na; ++j) {
                    const double d = o[ch](k, i, j) - h_ta_eval[b * na * na + i * na + j];
                    cpu_loss += d * d * inv_na;
                    cot[ch](k, i, j) = 2.0 * d * inv_na;
                  }
                }
              }
              ++ch;
            }
            if (nb > 0) {
              const double inv_nb = 1.0 / static_cast<double>(B * K_det * nb * nb);
              for (std::size_t k = 0; k < K_det; ++k) {
                for (std::size_t i = 0; i < nb; ++i) {
                  for (std::size_t j = 0; j < nb; ++j) {
                    const double d = o[ch](k, i, j) - h_tb_eval[b * nb * nb + i * nb + j];
                    cpu_loss += d * d * inv_nb;
                    cot[ch](k, i, j) = 2.0 * d * inv_nb;
                  }
                }
              }
            }
          }
        },
        cpu_grad.data(), arena);
  }

  gpu_wf.set_chunk_sizes(4096, 256, 256);

  const double loss_err = rel_err(gpu_loss, cpu_loss);
  const double max_g_err = max_rel_or_abs_diff(gpu_grad.data(), cpu_grad.data(), P);
  std::printf("  [MSE-Pretrain] %-31s | loss_err=%.2e | grad_err=%.2e\n",
              label.c_str(), loss_err, max_g_err);
  CHECK_COND(loss_err < tol, label + " MSE loss error exceeded tol");
  CHECK_COND(max_g_err < tol, label + " MSE grad error exceeded tol");
}

// =============================================================================
// Suite 1: Systems (`He, Be, C, CH4, N2`) & Batch Sizes (`64, 256, 1024, 4096, 16384`)
// =============================================================================
void run_systems_and_batches_suite(CudaContext& ctx) {
  std::printf("\n=== Suite 1: Multi-System & Multi-Batch FP64/FP32 Parity (He, Be, C, CH4, N2) ===\n");
  const std::vector<std::string> systems = {"He", "Be", "C", "CH4", "N2"};

  for (const auto& sname : systems) {
    const SystemSpec sys = make_test_system(sname);
    net::FermiNetConfig fcfg;
    fcfg.determinants = 8;
    fcfg.hidden_dims = {{64, 16}, {64, 16}, {64, 16}};
    fcfg.jastrow = net::JastrowKind::kSimpleEE;
    net::FermiNetWavefunction cpu_fn(sys, fcfg, 101ULL);

    net::PsiformerConfig pcfg;
    pcfg.determinants = 8;
    pcfg.num_layers = 2;
    pcfg.num_heads = 4;
    pcfg.heads_dim = 16;
    pcfg.mlp_hidden_dims = {64};
    pcfg.use_layer_norm = true;
    pcfg.jastrow = net::JastrowKind::kSimpleEE;
    net::PsiformerWavefunction cpu_pf(sys, pcfg, 202ULL);

    GpuFermiNet<double> fn64(ctx, cpu_fn);
    GpuFermiNet<float> fn32(ctx, cpu_fn);
    GpuPsiformer<double> pf64(ctx, cpu_pf);
    GpuPsiformer<float> pf32(ctx, cpu_pf);
    const auto cpu_fn32 = make_fp32_quantized_cpu_wf(cpu_fn);
    const auto cpu_pf32 = make_fp32_quantized_cpu_wf(cpu_pf);

    // Equilibrate 64 walkers under `|Psi(R)|^2` via MCMC on GPU (`B = 64`):
    auto R64_fn = make_walkers(sys, 64, 303ULL);
    auto R64_pf = make_walkers(sys, 64, 304ULL);
    equilibrate_walkers_mcmc(ctx, fn32, R64_fn, 64, 128, 0.35, 1303ULL);
    equilibrate_walkers_mcmc(ctx, pf32, R64_pf, 64, 128, 0.35, 1304ULL);
    std::vector<std::size_t> all64(64);
    for (std::size_t i = 0; i < 64; ++i) all64[i] = i;

    const auto e_fn64 = verify_gpu_vs_cpu_subset(ctx, cpu_fn, fn64, R64_fn, 64, all64);
    const auto e_fn32 = verify_gpu_vs_cpu_subset(ctx, cpu_fn32, fn32, R64_fn, 64, all64);
    const auto e_pf64 = verify_gpu_vs_cpu_subset(ctx, cpu_pf, pf64, R64_pf, 64, all64);
    const auto e_pf32 = verify_gpu_vs_cpu_subset(ctx, cpu_pf32, pf32, R64_pf, 64, all64);

    std::printf(
        "  %-3s B=64   FermiNet  FP64: sign=%zu log=%.2e grad=%.2e lap=%.2e pgrad=%.2e\n",
        sname.c_str(), e_fn64.sign_mismatches, e_fn64.max_log_err, e_fn64.max_grad_err,
        e_fn64.max_lap_err, e_fn64.max_pgrad_err);
    std::printf(
        "  %-3s B=64   FermiNet  FP32: sign=%zu log=%.2e grad=%.2e lap=%.2e pgrad=%.2e\n",
        sname.c_str(), e_fn32.sign_mismatches, e_fn32.max_log_err, e_fn32.max_grad_err,
        e_fn32.max_lap_err, e_fn32.max_pgrad_err);
    std::printf(
        "  %-3s B=64   Psiformer FP64: sign=%zu log=%.2e grad=%.2e lap=%.2e pgrad=%.2e\n",
        sname.c_str(), e_pf64.sign_mismatches, e_pf64.max_log_err, e_pf64.max_grad_err,
        e_pf64.max_lap_err, e_pf64.max_pgrad_err);
    std::printf(
        "  %-3s B=64   Psiformer FP32: sign=%zu log=%.2e grad=%.2e lap=%.2e pgrad=%.2e\n",
        sname.c_str(), e_pf32.sign_mismatches, e_pf32.max_log_err, e_pf32.max_grad_err,
        e_pf32.max_lap_err, e_pf32.max_pgrad_err);

    for (const auto& e : {e_fn64, e_pf64}) {
      CHECK_COND(e.sign_mismatches == 0, sname + " FP64 sign mismatch");
      CHECK_COND(e.max_log_err < 1e-11 && e.max_grad_err < 1e-11 && e.max_lap_err < 1e-11 &&
                     e.max_pgrad_err < 1e-11,
                 sname + " FP64 parity exceeded 1e-11");
    }
    for (const auto& e : {e_fn32, e_pf32}) {
      CHECK_COND(e.sign_mismatches == 0, sname + " FP32 sign mismatch");
      CHECK_COND(e.max_log_err < 8e-5 && e.max_grad_err < 8e-5 && e.max_lap_err < 8e-5 &&
                     e.max_pgrad_err < 8e-5,
                 sname + " FP32 parity exceeded 8e-5");
    }

    // Multi-chunk batch sizes `B = 256, 1024, 4096` (checking walkers across every chunk boundary!):
    for (std::size_t B_big : {std::size_t(256), std::size_t(1024), std::size_t(4096)}) {
      auto R_big_fn = make_walkers(sys, B_big, 404ULL + B_big);
      auto R_big_pf = make_walkers(sys, B_big, 504ULL + B_big);
      equilibrate_walkers_mcmc(ctx, fn32, R_big_fn, B_big, 48, 0.35, 1404ULL + B_big);
      equilibrate_walkers_mcmc(ctx, pf32, R_big_pf, B_big, 48, 0.35, 1504ULL + B_big);
      std::vector<std::size_t> probe = {0, 1, 127, 255};
      if (B_big >= 1024) {
        probe.insert(probe.end(), {256, 257, 511, 512, 768, 1023});
      }
      if (B_big >= 4096) {
        probe.insert(probe.end(), {1536, 2047, 2048, 3072, 3840, 4095});
      }
      const auto eb_fn32 = verify_gpu_vs_cpu_subset(ctx, cpu_fn32, fn32, R_big_fn, B_big, probe);
      const auto eb_pf32 = verify_gpu_vs_cpu_subset(ctx, cpu_pf32, pf32, R_big_pf, B_big, probe);
      CHECK_COND(eb_fn32.sign_mismatches == 0 && eb_pf32.sign_mismatches == 0,
                 sname + " large-B sign mismatch");
      CHECK_COND(eb_fn32.max_lap_err < 5e-5 && eb_fn32.max_pgrad_err < 5e-5 &&
                     eb_pf32.max_lap_err < 5e-5 && eb_pf32.max_pgrad_err < 5e-5,
                 sname + " large-B FP32 parity exceeded 5e-5");
    }

    if (sname == "CH4") {
      // Huge `B = 16384` nonlocal-ECP quadrature `eval_log_psi_batch` test:
      const std::size_t B_ecp = 16384;
      const std::size_t D = 3 * sys.num_electrons();
      auto R_ecp = make_walkers(sys, B_ecp, 999ULL);
      quantize_to_fp32_grid(R_ecp);
      const auto R_ecp_f = cast_vec<float>(R_ecp);
      DeviceBuffer<float> d_R_ecp(B_ecp * D), d_s_ecp(B_ecp), d_l_ecp(B_ecp);
      d_R_ecp.upload(R_ecp_f.data(), R_ecp_f.size(), ctx.stream());
      fn32.eval_log_psi_batch(ctx, B_ecp, d_R_ecp.data(), d_s_ecp.data(), d_l_ecp.data());
      const auto s_ecp = download_as_double(ctx, d_s_ecp);
      const auto l_ecp = download_as_double(ctx, d_l_ecp);
      core::Arena arena(16 * 1024 * 1024);
      for (std::size_t b : {std::size_t(0), std::size_t(4095), std::size_t(4096),
                            std::size_t(12288), std::size_t(16383)}) {
        const PsiVal pv =
            cpu_fn32.eval_log_psi(core::ConstMatrixView(R_ecp.data() + b * D, 10, 3), arena);
        CHECK_COND(s_ecp[b] == pv.sign_or_phase && rel_err(l_ecp[b], pv.log_abs) < 5e-5,
                   "CH4 B=16384 eval_log_psi_batch mismatch");
      }
      std::printf("  CH4 B=16384 large-batch ECP eval_log_psi_batch verified!\n");
    }
  }
}

// =============================================================================
// Suite 2: All Envelopes, Architecture Variants, PBC & Anisotropic Metric `L_i`
// =============================================================================
void run_envelopes_pbc_metric_suite(CudaContext& ctx) {
  std::printf("\n=== Suite 2: Envelopes, Spin-Block Slater, SchNet, PBC & Metric Cholesky ===\n");
  const SystemSpec sys_be = make_test_system("Be");
  const auto R_be = make_walkers(sys_be, 24, 505ULL);
  std::vector<std::size_t> idx24(24);
  for (std::size_t i = 0; i < 24; ++i) idx24[i] = i;

  auto test_fn_variant = [&](const std::string& vname,
                             const SystemSpec& sys,
                             net::FermiNetConfig cfg,
                             bool randomize_zero_params = false) {
    net::FermiNetWavefunction cpu_wf(sys, cfg, 606ULL);
    if (randomize_zero_params) {
      // Populate non-zero `pi` for STO / STOPoly envelopes:
      std::vector<double> th(cpu_wf.num_params());
      cpu_wf.get_params(th.data());
      core::PCG64 prng(707ULL);
      for (const auto& blk : cpu_wf.param_blocks()) {
        if (blk.name == "envelope/pi") {
          prng.fill_normal(th.data() + blk.offset, blk.size, 0.0, 0.4);
        } else if (blk.name == "envelope/n") {
          for (std::size_t i = 0; i < blk.size; ++i) th[blk.offset + i] = -0.5;
        }
      }
      cpu_wf.set_params(th.data());
    }
    GpuFermiNet<double> g64(ctx, cpu_wf);
    GpuFermiNet<float> g32(ctx, cpu_wf);
    const auto cpu_wf32 = make_fp32_quantized_cpu_wf(cpu_wf);
    auto R = make_walkers(sys, 24, 808ULL);
    equilibrate_walkers_mcmc(ctx, g32, R, 24, 24, 0.30, 1808ULL);
    const auto e64 = verify_gpu_vs_cpu_subset(ctx, cpu_wf, g64, R, 24, idx24);
    const auto e32 = verify_gpu_vs_cpu_subset(ctx, cpu_wf32, g32, R, 24, idx24);
    std::printf("  %-34s | FP64 max=%.2e | FP32 max=%.2e\n", vname.c_str(),
                std::max({e64.max_log_err, e64.max_grad_err, e64.max_lap_err, e64.max_pgrad_err}),
                std::max({e32.max_log_err, e32.max_grad_err, e32.max_lap_err, e32.max_pgrad_err}));
    CHECK_COND(e64.sign_mismatches == 0 && e32.sign_mismatches == 0, vname + " sign mismatch");
    CHECK_COND(e64.max_lap_err < 1e-11 && e64.max_pgrad_err < 1e-11, vname + " FP64 > 1e-11");
    CHECK_COND(e32.max_lap_err < 5e-5 && e32.max_pgrad_err < 5e-5, vname + " FP32 > 5e-5");
  };

  {
    net::FermiNetConfig c;
    c.determinants = 4;
    c.hidden_dims = {{32, 8}, {32, 8}};
    c.feature_layer.rescale_inputs = true;
    c.bias_orbitals = true;
    c.jastrow = net::JastrowKind::kSimpleEE;
    c.state_scale = {0.42};
    c.envelope.kind = net::EnvelopeKind::kIsotropic;
    test_fn_variant("Iso + rescale + bias_orb + scale", sys_be, c);
  }
  {
    net::FermiNetConfig c;
    c.determinants = 4;
    c.hidden_dims = {{32, 8}, {32, 8}};
    c.full_det = false;
    c.envelope.kind = net::EnvelopeKind::kDiagonal;
    c.jastrow = net::JastrowKind::kSimpleEE;
    test_fn_variant("Diagonal + full_det=false", sys_be, c);
  }
  {
    net::FermiNetConfig c;
    c.determinants = 4;
    c.hidden_dims = {{32, 8}, {32, 8}};
    c.separate_spin_channels = true;
    c.use_last_layer = true;
    c.envelope.kind = net::EnvelopeKind::kFull;
    c.jastrow = net::JastrowKind::kSimpleEE;
    test_fn_variant("Full + sep_spin + use_last_layer", make_test_system("C"), c);
  }
  {
    net::FermiNetConfig c;
    c.determinants = 4;
    c.hidden_dims = {{32, 8}, {32, 8}};
    c.envelope.kind = net::EnvelopeKind::kBottleneck;
    c.envelope.bottleneck_nenv = 6;
    test_fn_variant("Bottleneck (nenv=6)", sys_be, c);
  }
  {
    net::FermiNetConfig c;
    c.determinants = 4;
    c.hidden_dims = {{32, 8}, {32, 8}};
    c.envelope.kind = net::EnvelopeKind::kNull;
    test_fn_variant("Null envelope", sys_be, c);
  }
  {
    net::FermiNetConfig c;
    c.determinants = 4;
    c.hidden_dims = {{32, 8}, {32, 8}};
    c.envelope.kind = net::EnvelopeKind::kSto;
    test_fn_variant("STO (PRE_ORBITAL)", sys_be, c, true);
  }
  {
    net::FermiNetConfig c;
    c.determinants = 4;
    c.hidden_dims = {{32, 8}, {32, 8}};
    c.envelope.kind = net::EnvelopeKind::kStoPoly;
    test_fn_variant("STOPoly (PRE_ORBITAL)", sys_be, c, true);
  }
  {
    const SystemSpec sys_pbc = make_test_system("LiH_PBC");
    net::FermiNetConfig c;
    c.determinants = 4;
    c.hidden_dims = {{32, 8}, {32, 8}};
    c.feature_layer.kind = net::FeatureLayerKind::kPbc;
    c.feature_layer.rescale_inputs = true;
    c.envelope.kind = net::EnvelopeKind::kPbcMultiwave;
    c.jastrow = net::JastrowKind::kSimpleEE;
    test_fn_variant("PBC Triclinic + Multiwave + Jas", sys_pbc, c);
  }
  {
    const SystemSpec sys_ch4 = make_test_system("CH4");
    net::FermiNetConfig c;
    c.determinants = 4;
    c.hidden_dims = {{32, 8}, {32, 8}};
    c.use_last_layer = true;
    c.separate_spin_channels = true;
    c.schnet_electron_electron_convolutions = {12, 12, 12};
    c.nuclear_embedding_dim = 8;
    c.electron_nuclear_aux_dims = {8, 8};
    c.schnet_electron_nuclear_convolutions = {10, 10, 10};
    c.envelope.kind = net::EnvelopeKind::kIsotropic;
    test_fn_variant("SchNet e-e + e-nuc (CH4)", sys_ch4, c);
  }

  // Anisotropic Cholesky metric `d_metric_chol_LT` (`[B, N_e, 9]`) test on FermiNet & Psiformer:
  {
    const SystemSpec sys_pbc = make_test_system("LiH_PBC");
    const std::size_t B = 20;
    const std::size_t ne = sys_pbc.num_electrons();
    const auto R = make_walkers(sys_pbc, B, 909ULL);
    std::vector<std::size_t> idx20(B);
    for (std::size_t i = 0; i < B; ++i) idx20[i] = i;

    core::PCG64 mrng(1234ULL);
    std::vector<double> h_metric(B * ne * 9, 0.0);
    for (std::size_t bi = 0; bi < B * ne; ++bi) {
      double g[9];
      mrng.fill_normal(g, 9, 0.0, 0.15);
      for (int a = 0; a < 3; ++a) {
        for (int b = 0; b < 3; ++b) {
          h_metric[bi * 9 + 3 * a + b] = ((a == b) ? 1.0 : 0.0) + g[3 * a + b];
        }
      }
    }

    net::FermiNetConfig fc;
    fc.determinants = 4;
    fc.hidden_dims = {{32, 8}, {32, 8}};
    fc.feature_layer.kind = net::FeatureLayerKind::kPbc;
    fc.envelope.kind = net::EnvelopeKind::kFull;
    fc.jastrow = net::JastrowKind::kSimpleEE;
    net::FermiNetWavefunction cpu_fn(sys_pbc, fc, 1111ULL);
    GpuFermiNet<double> gfn64(ctx, cpu_fn);
    GpuFermiNet<float> gfn32(ctx, cpu_fn);
    const auto cpu_fn32 = make_fp32_quantized_cpu_wf(cpu_fn);

    net::PsiformerConfig pc;
    pc.determinants = 4;
    pc.num_layers = 2;
    pc.num_heads = 2;
    pc.heads_dim = 16;
    pc.mlp_hidden_dims = {32};
    pc.use_layer_norm = false;
    pc.feature_layer.kind = net::FeatureLayerKind::kPbc;
    pc.envelope.kind = net::EnvelopeKind::kFull;
    pc.jastrow = net::JastrowKind::kSimpleEE;
    net::PsiformerWavefunction cpu_pf(sys_pbc, pc, 2222ULL);
    GpuPsiformer<double> gpf64(ctx, cpu_pf);
    GpuPsiformer<float> gpf32(ctx, cpu_pf);
    const auto cpu_pf32 = make_fp32_quantized_cpu_wf(cpu_pf);

    auto R_fn = R, R_pf = R;
    equilibrate_walkers_mcmc(ctx, gfn32, R_fn, B, 24, 0.30, 1909ULL);
    equilibrate_walkers_mcmc(ctx, gpf32, R_pf, B, 24, 0.30, 1910ULL);

    const auto m_fn64 = verify_gpu_vs_cpu_subset(ctx, cpu_fn, gfn64, R_fn, B, idx20, h_metric.data());
    const auto m_fn32 = verify_gpu_vs_cpu_subset(ctx, cpu_fn32, gfn32, R_fn, B, idx20, h_metric.data());
    const auto m_pf64 = verify_gpu_vs_cpu_subset(ctx, cpu_pf, gpf64, R_pf, B, idx20, h_metric.data());
    const auto m_pf32 = verify_gpu_vs_cpu_subset(ctx, cpu_pf32, gpf32, R_pf, B, idx20, h_metric.data());

    std::printf("  %-34s | FP64 lap=%.2e | FP32 lap=%.2e\n", "FermiNet PBC + metric_chol_LT",
                m_fn64.max_lap_err, m_fn32.max_lap_err);
    std::printf("  %-34s | FP64 lap=%.2e | FP32 lap=%.2e\n", "Psiformer NoLN PBC + metric_chol",
                m_pf64.max_lap_err, m_pf32.max_lap_err);
    CHECK_COND(m_fn64.max_lap_err < 1e-11 && m_pf64.max_lap_err < 1e-11, "metric_chol FP64 > 1e-11");
    CHECK_COND(m_fn32.max_lap_err < 5e-5 && m_pf32.max_lap_err < 5e-5, "metric_chol FP32 > 5e-5");
  }
}

// =============================================================================
// Suite 3: SPRING `d_spring_O_out [B, P]`, `DeviceKfacStats<T>`, & Orbital-MSE Pretraining
// =============================================================================
void run_spring_kfac_and_pretrain_suite(CudaContext& ctx) {
  std::printf("\n=== Suite 3: SPRING [B, P] O-Matrix, Native GPU KFAC Stats & Orbital-MSE ===\n");
  const SystemSpec sys = make_test_system("CH4");
  const std::size_t B = 48;
  const auto R = make_walkers(sys, B, 3333ULL);

  // 1. FermiNet with Full envelope (`QmcBlockedDense` + `RepeatedDenseKronecker` + `Diagonal`) + spin-factored:
  {
    net::FermiNetConfig fc;
    fc.determinants = 4;
    fc.full_det = false;
    fc.hidden_dims = {{32, 8}, {32, 8}};
    fc.separate_spin_channels = true;
    fc.envelope.kind = net::EnvelopeKind::kFull;
    fc.jastrow = net::JastrowKind::kSimpleEE;
    net::FermiNetWavefunction cpu_fn(sys, fc, 4444ULL);
    GpuFermiNet<double> gfn64(ctx, cpu_fn);
    GpuFermiNet<float> gfn32(ctx, cpu_fn);
    const auto cpu_fn32 = make_fp32_quantized_cpu_wf(cpu_fn);
    auto R_fn = R;
    equilibrate_walkers_mcmc(ctx, gfn32, R_fn, B, 24, 0.30, 3444ULL);

    verify_spring_O_and_kfac(ctx, cpu_fn, gfn64, R_fn, B, 1e-11, "FermiNet FullEnv+SpinBlk FP64");
    verify_spring_O_and_kfac(ctx, cpu_fn32, gfn32, R_fn, B, 5e-5, "FermiNet FullEnv+SpinBlk FP32");
    verify_orbital_mse_pretrain<net::FermiNetWavefunction, GpuFermiNet<double>, double>(
        ctx, cpu_fn, gfn64, R_fn, B, false, 1e-11, "FermiNet SpinBlk FP64");
    verify_orbital_mse_pretrain<net::FermiNetWavefunction, GpuFermiNet<float>, float>(
        ctx, cpu_fn32, gfn32, R_fn, B, false, 5e-5, "FermiNet SpinBlk FP32");
  }

  // 2. FermiNet with Bottleneck envelope + full_det:
  {
    net::FermiNetConfig fc;
    fc.determinants = 4;
    fc.full_det = true;
    fc.bias_orbitals = true;
    fc.hidden_dims = {{32, 8}, {32, 8}};
    fc.envelope.kind = net::EnvelopeKind::kBottleneck;
    fc.envelope.bottleneck_nenv = 6;
    fc.jastrow = net::JastrowKind::kSimpleEE;
    net::FermiNetWavefunction cpu_fn(sys, fc, 5555ULL);
    GpuFermiNet<double> gfn64(ctx, cpu_fn);
    verify_spring_O_and_kfac(ctx, cpu_fn, gfn64, R, B, 1e-11, "FermiNet Bottleneck+Bias FP64");
    verify_orbital_mse_pretrain<net::FermiNetWavefunction, GpuFermiNet<double>, double>(
        ctx, cpu_fn, gfn64, R, B, true, 1e-11, "FermiNet FullDet FP64");
  }

  // 3. Psiformer with LayerNorm + Full envelope + Jastrow:
  {
    net::PsiformerConfig pc;
    pc.determinants = 4;
    pc.num_layers = 2;
    pc.num_heads = 2;
    pc.heads_dim = 16;
    pc.mlp_hidden_dims = {32};
    pc.use_layer_norm = true;
    pc.envelope.kind = net::EnvelopeKind::kFull;
    pc.jastrow = net::JastrowKind::kSimpleEE;
    net::PsiformerWavefunction cpu_pf(sys, pc, 6666ULL);
    GpuPsiformer<double> gpf64(ctx, cpu_pf);
    GpuPsiformer<float> gpf32(ctx, cpu_pf);
    const auto cpu_pf32 = make_fp32_quantized_cpu_wf(cpu_pf);
    auto R_pf = R;
    equilibrate_walkers_mcmc(ctx, gpf32, R_pf, B, 24, 0.30, 3666ULL);

    verify_spring_O_and_kfac(ctx, cpu_pf, gpf64, R_pf, B, 1e-11, "Psiformer PostLN+FullEnv FP64");
    verify_spring_O_and_kfac(ctx, cpu_pf32, gpf32, R_pf, B, 5e-5, "Psiformer PostLN+FullEnv FP32");
    verify_orbital_mse_pretrain<net::PsiformerWavefunction, GpuPsiformer<double>, double>(
        ctx, cpu_pf, gpf64, R_pf, B, true, 1e-11, "Psiformer PostLN FP64");
    verify_orbital_mse_pretrain<net::PsiformerWavefunction, GpuPsiformer<float>, float>(
        ctx, cpu_pf32, gpf32, R_pf, B, true, 5e-5, "Psiformer PostLN FP32");

    // Verify upload/download & direct VRAM parameter mutation:
    std::vector<double> p_orig(cpu_pf.num_params()), p_dl(cpu_pf.num_params());
    gpf64.download_params(ctx, p_orig.data());
    blas::scal<double>(ctx, gpf64.num_params(), 1.05, gpf64.d_params());
    gpf64.download_params(ctx, p_dl.data());
    for (std::size_t i = 0; i < p_orig.size(); ++i) {
      CHECK_COND(rel_err(p_dl[i], 1.05 * p_orig[i]) < 1e-14, "VRAM d_params mutation mismatch");
    }
  }
}

// =============================================================================
// Suite 4: RTX 4090 Production Throughput Benchmark (`FP32` & `FP64`)
// =============================================================================
template <typename T>
void bench_wf_row(CudaContext& ctx,
                  const std::string& arch_prec,
                  const std::string& sys_name,
                  std::size_t B,
                  GpuWavefunction<T>& wf) {
  const std::size_t D = 3 * wf.system().num_electrons();
  const std::size_t P = wf.num_params();
  const auto h_R = cast_vec<T>(make_walkers(wf.system(), B, 8888ULL));
  std::vector<T> h_w(B, T(1.0 / static_cast<double>(B)));

  DeviceBuffer<T> d_R(B * D), d_s(B), d_l(B), d_gr(B * D), d_lap(B), d_w(B), d_pg(P);
  d_R.upload(h_R.data(), h_R.size(), ctx.stream());
  d_w.upload(h_w.data(), h_w.size(), ctx.stream());

  cudaEvent_t ev0 = nullptr, ev1 = nullptr;
  FERMINET_CUDA_CHECK(cudaEventCreate(&ev0));
  FERMINET_CUDA_CHECK(cudaEventCreate(&ev1));

  auto measure_ms = [&](int warmup, int reps, auto&& fn) {
    for (int i = 0; i < warmup; ++i) fn();
    ctx.synchronize();
    FERMINET_CUDA_CHECK(cudaEventRecord(ev0, ctx.stream()));
    for (int i = 0; i < reps; ++i) fn();
    FERMINET_CUDA_CHECK(cudaEventRecord(ev1, ctx.stream()));
    FERMINET_CUDA_CHECK(cudaEventSynchronize(ev1));
    float ms = 0.0f;
    FERMINET_CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
    return static_cast<double>(ms) / static_cast<double>(reps);
  };

  const int reps = (sizeof(T) == 8 && B >= 4096) ? 2 : 5;
  const double ms_lp = measure_ms(2, reps, [&]() {
    wf.eval_log_psi_batch(ctx, B, d_R.data(), d_s.data(), d_l.data());
  });
  const double ms_jet = measure_ms(1, reps, [&]() {
    wf.eval_jet_batch(ctx, B, d_R.data(), d_s.data(), d_l.data(), d_gr.data(), d_lap.data());
  });
  const double ms_vjp = measure_ms(1, reps, [&]() {
    wf.eval_param_grad_batch(ctx, B, d_R.data(), d_w.data(), d_pg.data());
  });

  FERMINET_CUDA_CHECK(cudaEventDestroy(ev0));
  FERMINET_CUDA_CHECK(cudaEventDestroy(ev1));

  std::printf("  %-18s | %-3s | B=%4zu | P=%7zu | log_psi=%7.2f ms | jet=%8.2f ms | vjp=%7.2f ms\n",
              arch_prec.c_str(), sys_name.c_str(), B, P, ms_lp, ms_jet, ms_vjp);
}

void run_rtx4090_benchmarks(CudaContext& ctx) {
  std::printf("\n=== Suite 4: RTX 4090 Production Wavefunction Throughput ===\n");
  for (const char* sname_c : {"He", "Be", "C", "CH4", "N2"}) {
    const std::string sname(sname_c);
    const SystemSpec sys = make_test_system(sname);

    // Production FermiNet `(256, 32) x 4`, `16` dets:
    net::FermiNetConfig fc;
    fc.determinants = 16;
    fc.hidden_dims = {{256, 32}, {256, 32}, {256, 32}, {256, 32}};
    fc.jastrow = net::JastrowKind::kSimpleEE;
    net::FermiNetWavefunction cpu_fn(sys, fc, 42ULL);

    GpuFermiNet<float> fn32(ctx, cpu_fn);
    bench_wf_row(ctx, "FermiNet  FP32", sname, 4096, fn32);

    if (sname == "CH4" || sname == "N2") {
      GpuFermiNet<double> fn64(ctx, cpu_fn);
      bench_wf_row(ctx, "FermiNet  FP64", sname, 1024, fn64);
    }

    // Production Psiformer `4` layers, `4x64=256`, `MLP {256}`, `Post-LN`, `16` dets:
    net::PsiformerConfig pc;
    pc.determinants = 16;
    pc.num_layers = 4;
    pc.num_heads = 4;
    pc.heads_dim = 64;
    pc.mlp_hidden_dims = {256};
    pc.use_layer_norm = true;
    pc.jastrow = net::JastrowKind::kSimpleEE;
    net::PsiformerWavefunction cpu_pf(sys, pc, 42ULL);

    GpuPsiformer<float> pf32(ctx, cpu_pf);
    bench_wf_row(ctx, "Psiformer FP32", sname, 4096, pf32);

    if (sname == "CH4" || sname == "N2") {
      GpuPsiformer<double> pf64(ctx, cpu_pf);
      bench_wf_row(ctx, "Psiformer FP64", sname, 1024, pf64);
    }
  }
}

void run_zora_70_atom_parity_test(CudaContext& ctx) {
  std::printf("\n=== Suite 5: 70-Atom ZORA Feature Parity (atoms >= 64) ===\n");
  SystemSpec sys;
  sys.ndim = 3;
  for (int a = 0; a < 70; ++a) {
    const double ang = 0.23 * static_cast<double>(a);
    const double rad = 1.8 + 0.08 * static_cast<double>(a);
    const double charge = (a >= 64) ? (6.0 + static_cast<double>(a - 64)) : 1.0;
    const std::string sym = (a >= 64) ? "C" : "H";
    sys.atoms.push_back(Atom(sym, static_cast<int>(charge),
                             {rad * std::cos(ang), rad * std::sin(ang), 0.15 * ((a & 1) ? 1.0 : -1.0)},
                             charge));
  }
  sys.nspins = {2, 2};

  const std::size_t B = 4;
  const std::size_t ne = sys.num_electrons();
  const std::size_t D = 3 * ne;
  core::PCG64 rng(7070ULL);
  std::vector<double> R(B * D);
  for (std::size_t b = 0; b < B; ++b) {
    for (std::size_t i = 0; i < ne; ++i) {
      // Place electrons near atoms 65..68 so `I >= 64` ZORA features strongly dominate!
      const auto& at = sys.atoms[65 + (i % 4)];
      double g[3];
      rng.fill_normal(g, 3, 0.0, 0.35);
      R[b * D + 3 * i + 0] = at.coords[0] + g[0];
      R[b * D + 3 * i + 1] = at.coords[1] + g[1];
      R[b * D + 3 * i + 2] = at.coords[2] + g[2];
    }
  }
  std::vector<std::size_t> all_idx(B);
  for (std::size_t i = 0; i < B; ++i) all_idx[i] = i;

  // 1. FermiNet 70-atom ZORA
  {
    net::FermiNetConfig fc;
    fc.determinants = 2;
    fc.hidden_dims = {{16, 4}};
    fc.feature_layer.zora_features = true;
    fc.jastrow = net::JastrowKind::kSimpleEE;
    net::FermiNetWavefunction cpu_fn(sys, fc, 7101ULL);
    GpuFermiNet<double> gpu_fn(ctx, cpu_fn);
    const auto err = verify_gpu_vs_cpu_subset(ctx, cpu_fn, gpu_fn, R, B, all_idx);
    std::printf("  70-atom ZORA FermiNet  FP64: sign=%zu log=%.2e grad=%.2e lap=%.2e pgrad=%.2e\n",
                err.sign_mismatches, err.max_log_err, err.max_grad_err, err.max_lap_err,
                err.max_pgrad_err);
    CHECK_COND(err.sign_mismatches == 0 && err.max_log_err < 1e-11 && err.max_grad_err < 1e-11 &&
                   err.max_lap_err < 1e-10 && err.max_pgrad_err < 1e-11,
               "70-atom ZORA FermiNet parity failed");
  }

  // 2. Psiformer 70-atom ZORA
  {
    net::PsiformerConfig pc;
    pc.determinants = 2;
    pc.num_layers = 1;
    pc.num_heads = 2;
    pc.heads_dim = 8;
    pc.mlp_hidden_dims = {16};
    pc.feature_layer.zora_features = true;
    pc.jastrow = net::JastrowKind::kSimpleEE;
    net::PsiformerWavefunction cpu_pf(sys, pc, 7102ULL);
    GpuPsiformer<double> gpu_pf(ctx, cpu_pf);
    const auto err = verify_gpu_vs_cpu_subset(ctx, cpu_pf, gpu_pf, R, B, all_idx);
    std::printf("  70-atom ZORA Psiformer FP64: sign=%zu log=%.2e grad=%.2e lap=%.2e pgrad=%.2e\n",
                err.sign_mismatches, err.max_log_err, err.max_grad_err, err.max_lap_err,
                err.max_pgrad_err);
    CHECK_COND(err.sign_mismatches == 0 && err.max_log_err < 1e-11 && err.max_grad_err < 1e-11 &&
                   err.max_lap_err < 1e-10 && err.max_pgrad_err < 1e-11,
               "70-atom ZORA Psiformer parity failed");
  }

  // 3. LapNet 70-atom (ensures >64 atoms don't overflow fixed-size atom arrays)
  {
    net::LapNetConfig lc;
    lc.determinants = 2;
    lc.num_layers = 1;
    lc.num_heads = 2;
    lc.heads_dim = 8;
    lc.jastrow = net::JastrowKind::kSimpleEE;
    net::LapNetWavefunction cpu_ln(sys, lc, 7103ULL);
    GpuLapNet<double> gpu_ln(ctx, cpu_ln);
    const auto err = verify_gpu_vs_cpu_subset(ctx, cpu_ln, gpu_ln, R, B, all_idx);
    std::printf("  70-atom LapNet         FP64: sign=%zu log=%.2e grad=%.2e lap=%.2e pgrad=%.2e\n",
                err.sign_mismatches, err.max_log_err, err.max_grad_err, err.max_lap_err,
                err.max_pgrad_err);
    CHECK_COND(err.sign_mismatches == 0 && err.max_log_err < 1e-11 && err.max_grad_err < 1e-11 &&
                   err.max_lap_err < 1e-10 && err.max_pgrad_err < 1e-11,
               "70-atom LapNet parity failed");
  }

  // 4. Spinor 70-atom ZORA
  {
    net::SpinorConfig sc;
    sc.determinants = 2;
    sc.num_layers = 1;
    sc.num_heads = 2;
    sc.heads_dim = 8;
    sc.mlp_hidden_dims = {16};
    sc.zora_features = true;
    sc.jastrow = net::JastrowKind::kSimpleEE;
    sc.thomson_cusp = false;
    net::SpinorWavefunction cpu_sp(sys, sc, 7104ULL);
    GpuSpinorWavefunction<double> gpu_sp(ctx, cpu_sp);
    DeviceBuffer<double> d_R(B * D), d_ph(B), d_la(B), d_gla(B * D), d_gph(B * D), d_lla(B),
        d_lph(B);
    d_R.upload(R.data(), B * D, ctx.stream());
    gpu_sp.ensure_default_spins(ctx, B);
    gpu_sp.eval_jet_with_spins_fp64_batch(ctx, B, d_R.data(), gpu_sp.d_spins(), d_ph.data(),
                                          d_la.data(), d_gla.data(), d_gph.data(), d_lla.data(),
                                          d_lph.data());
    const auto g_la = download_as_double(ctx, d_la);
    const auto g_lla = download_as_double(ctx, d_lla);
    core::Arena arena(16 * 1024 * 1024);
    const auto spins = sys.canonical_spins();
    std::vector<double> c_la(B), c_lla(B), cg_la(D), cg_ph(D);
    for (std::size_t b = 0; b < B; ++b) {
      const auto jr = cpu_sp.eval_jet_with_spins(
          core::ConstMatrixView(R.data() + b * D, ne, 3), spins.data(), cg_la.data(), cg_ph.data(),
          arena);
      c_la[b] = jr.psi.log_abs;
      c_lla[b] = jr.lap_log_abs;
    }
    const double e_la = max_rel_or_abs_diff(g_la.data(), c_la.data(), B);
    const double e_lla = max_rel_or_abs_diff(g_lla.data(), c_lla.data(), B);
    std::printf("  70-atom ZORA Spinor    FP64: log=%.2e lap=%.2e\n", e_la, e_lla);
    CHECK_COND(e_la < 1e-11 && e_lla < 1e-10, "70-atom ZORA Spinor parity failed");
  }
}

}  // namespace

int main() {
  const int ndev = ferminet::cuda::device_count();
  std::printf("Visible CUDA devices: %d\n", ndev);
  if (ndev <= 0) {
    std::puts("SKIP: no CUDA GPU");
    return 0;
  }

  CudaContext ctx(0, 512ULL * 1024ULL * 1024ULL);
  const auto& info = ctx.props();
  std::printf("Using GPU [%d]: %s (sm_%d%d, %d SMs, %.2f GiB VRAM)\n",
              info.device_id, info.name.c_str(), info.major, info.minor,
              info.sm_count,
              static_cast<double>(info.total_vram_bytes) / (1024.0 * 1024.0 * 1024.0));

  run_systems_and_batches_suite(ctx);
  run_envelopes_pbc_metric_suite(ctx);
  run_spring_kfac_and_pretrain_suite(ctx);
  run_rtx4090_benchmarks(ctx);
  run_zora_70_atom_parity_test(ctx);

  if (g_failures > 0) {
    std::cerr << "\n[SUMMARY] " << g_failures << " check(s) failed!\n";
    return 1;
  }
  std::printf("\n[PASS] All ferminet_cuda_net parity & throughput suites succeeded!\n");
  return 0;
}
