#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include "ferminet/core/arena.hpp"
#include "ferminet/core/parallel.hpp"
#include "ferminet/core/rng.hpp"
#include "ferminet/core/tensor.hpp"
#include "ferminet/opt/preconditioners.hpp"
#include "ferminet/opt/schedules.hpp"
#include "ferminet/wavefunction.hpp"

namespace ferminet::opt {

enum class GramMode {
  Auto,
  Dense,
  Sharded,
  Streaming,
  Nystrom,
};

enum class NystromDiagReg {
  TailMean,   ///< `lam_perp = lam + max(tr(G) - sum(lam_k), 0) / max(M - n_zero - r_kept, 1)` (default)
  Woodbury,   ///< `lam_perp = lam`
  Projected,  ///< In-subspace projection `c_perp = 0`
};

struct GramConfig {
  GramMode mode = GramMode::Auto;
  std::size_t jacobian_chunk_size = 0;            ///< `0` -> full batch in Dense/Sharded; auto-chunk in Streaming
  std::size_t streaming_max_bytes = 1500000000ULL;///< `1.5 GB` threshold for `GramMode::Auto`
  std::size_t sharded_num_shards = 4;             ///< Column shards / tiles for `GramMode::Sharded`
  std::size_t sharded_tile_bytes = 536870912ULL;  ///< `512 MiB` column tile cap
  std::size_t nystrom_rank = 256;
  NystromDiagReg nystrom_diagonal_reg = NystromDiagReg::TailMean;
  SolverType solver = SolverType::Cholesky;
  double mean_score_weight = 1.0;
};

/// Resolve `GramMode::Auto` based on `(num_walkers, is_complex, num_params, streaming_max_bytes)`.
GramMode resolve_gram_mode(GramMode requested,
                           std::size_t num_walkers,
                           bool is_complex,
                           std::size_t num_params,
                           std::size_t streaming_max_bytes = 1500000000ULL,
                           std::size_t num_devices = 1) noexcept;

/// Abstract oracle providing per-walker uncentered score rows `O_re[w]` (`nabla_theta Re ln Psi(x_w)`)
/// and optional `O_im[w]` (`nabla_theta Im ln Psi(x_w)`) for walker slice `[w_start, w_start + count)`.
class WalkerScoreProvider {
 public:
  virtual ~WalkerScoreProvider() = default;

  virtual std::size_t num_walkers() const noexcept = 0;
  virtual std::size_t num_params() const noexcept = 0;
  virtual bool is_complex() const noexcept = 0;

  /// Optional zero-copy direct view when backed by a contiguous in-memory `[B, P]` matrix.
  virtual core::ConstMatrixView direct_re_view() const noexcept { return {}; }
  virtual core::ConstMatrixView direct_im_view() const noexcept { return {}; }

  /// Materialize uncentered per-walker gradients for walkers `[w_start, w_start + count)`
  /// into `O_re_out` (`[count, P]`) and (if `is_complex()`) `O_im_out` (`[count, P]`).
  virtual void eval_chunk(std::size_t w_start,
                          std::size_t count,
                          core::MatrixView<double> O_re_out,
                          core::MatrixView<double> O_im_out) const = 0;

  /// Evaluate uncentered gradients for an arbitrary subset of walker indices `walker_indices[0..k-1]`.
  virtual void eval_indexed(const std::size_t* walker_indices,
                            std::size_t k,
                            core::MatrixView<double> O_re_out,
                            core::MatrixView<double> O_im_out) const {
    for (std::size_t idx = 0; idx < k; ++idx) {
      core::MatrixView<double> r_re = O_re_out.row_slice(idx, 1);
      core::MatrixView<double> r_im = is_complex() ? O_im_out.row_slice(idx, 1) : core::MatrixView<double>{};
      eval_chunk(walker_indices[idx], 1, r_re, r_im);
    }
  }

  /// Weighted VJP back-projection `out[j] = sum_{w=0}^{B-1} (alpha_re[w] * O_re(w,j) + alpha_im[w] * O_im(w,j))`
  /// in `O(chunk * P)` memory without materializing `[B, P]`!
  virtual void weighted_backproject(const double* alpha_re,
                                    const double* alpha_im,
                                    double* param_out,
                                    std::size_t chunk_size) const;
};

/// Zero-overhead `WalkerScoreProvider` backed by pre-computed `[B, P]` Jacobian matrices.
class MatrixScoreProvider final : public WalkerScoreProvider {
 public:
  MatrixScoreProvider(core::ConstMatrixView O_re,
                      core::ConstMatrixView O_im = {}) noexcept
      : O_re_(O_re),
        O_im_(O_im),
        complex_(!O_im.empty()) {}

  std::size_t num_walkers() const noexcept override { return O_re_.rows(); }
  std::size_t num_params() const noexcept override { return O_re_.cols(); }
  bool is_complex() const noexcept override { return complex_; }

  core::ConstMatrixView direct_re_view() const noexcept override { return O_re_; }
  core::ConstMatrixView direct_im_view() const noexcept override { return O_im_; }

  void eval_chunk(std::size_t w_start,
                  std::size_t count,
                  core::MatrixView<double> O_re_out,
                  core::MatrixView<double> O_im_out) const override;

  void weighted_backproject(const double* alpha_re,
                            const double* alpha_im,
                            double* param_out,
                            std::size_t chunk_size) const override;

 private:
  core::ConstMatrixView O_re_;
  core::ConstMatrixView O_im_;
  bool complex_ = false;
};

/// Live OpenMP-parallel `WalkerScoreProvider` evaluating `Wavefunction::eval_param_grad` on walker chunks!
class WavefunctionScoreProvider final : public WalkerScoreProvider {
 public:
  WavefunctionScoreProvider(const Wavefunction& wf,
                            core::ConstMatrixView positions,
                            std::uint64_t seed = 0,
                            std::uint64_t step = 0,
                            int num_threads = 0) noexcept
      : wf_(wf),
        positions_(positions),
        seed_(seed),
        step_(step),
        num_threads_(num_threads) {}

  std::size_t num_walkers() const noexcept override { return positions_.rows(); }
  std::size_t num_params() const noexcept override { return wf_.num_params(); }
  bool is_complex() const noexcept override { return wf_.is_complex(); }

  void eval_chunk(std::size_t w_start,
                  std::size_t count,
                  core::MatrixView<double> O_re_out,
                  core::MatrixView<double> O_im_out) const override;

 private:
  const Wavefunction& wf_;
  core::ConstMatrixView positions_;
  std::uint64_t seed_ = 0;
  std::uint64_t step_ = 0;
  int num_threads_ = 0;
};

/// Weighted parallel Chan online mean & variance accumulator (`gram.py:553-620`).
struct ChanAccumulator {
  double weight_sum = 0.0;
  std::vector<double> mean;
  std::vector<double> m2;

  explicit ChanAccumulator(std::size_t dim = 0) : mean(dim, 0.0), m2(dim, 0.0) {}

  void update_batch(core::ConstMatrixView X, const double* weights);
  void merge(const ChanAccumulator& other);
};

/// Persistent workspace produced by Step 1 of `GramEngine::solve_kaczmarz` so that:
///   1. Higher-order RNC solves (`Delta_2`, `Delta_3`, `k3_tangent_rotation` row projection), and
///   2. Nullspace weight-decay solves (`(O_bar^T O_bar + gamma M M^T + lam D)^{-1} (lam D w_wd)`)
/// reuse the ALREADY-FACTORED `(G_c + lam I)` / Nyström SVD and `GaugeLockCache` with zero re-factorization!
struct GramWorkspace {
  GramMode resolved_mode = GramMode::Dense;
  bool is_complex = false;
  std::size_t num_walkers = 0;  ///< `B`
  std::size_t m_total = 0;      ///< `B` (real) or `2*B` (complex)
  std::size_t num_params = 0;   ///< `P`
  std::size_t chunk_size = 0;
  double damping = 1.0e-3;
  double gram_trace = 0.0;
  double gram_trace_mean = 0.0;

  std::vector<double> weights;      ///< `[B]` normalized walker probabilities `p_i`
  std::vector<double> mu_re;        ///< `[P]` weighted mean score `sum_i p_i O_re[i]`
  std::vector<double> mu_im;        ///< `[P]` (complex only)
  std::vector<double> batch_diag;   ///< `[P]` `diag(O_bar^T O_bar)`
  DiagPrecondVectors precond;       ///< `D_t`, `D_t^{-1}`, `D_t^{-1/2}`

  core::Tensor<double> O_tilde;     ///< `[M, P]` cached only in `Dense` / `Sharded` modes
  core::Tensor<double> G_c;         ///< `[M, M]` centered dual Gram (`Dense` / `Sharded` / `Streaming`)
  SpdFactor spd_factor;             ///< Factored `G_c + lam I` (`Dense` / `Sharded` / `Streaming`)
  GaugeLockCache gauge_cache;       ///< Rank-1/2 SMW gauge lock cache

  // Nyström state (`resolved_mode == GramMode::Nystrom`):
  core::Tensor<double> nys_C;       ///< `[M, R_tot]` cross-Gram
  core::Tensor<double> nys_U;       ///< `[M, r_kept]` orthonormal approximate eigenvectors
  std::vector<double> nys_eigs;     ///< `[r_kept]` `s_k^2`
  double nys_lam_perp = 1.0e-3;
  NystromDiagReg nys_reg = NystromDiagReg::TailMean;

  // Outputs of primary Kaczmarz velocity solve:
  std::vector<double> dual_c;       ///< `[M]` dual coefficients `c`
  std::vector<double> phi;          ///< `[P]` new Kaczmarz velocity `phi_t`
  std::vector<double> o_bar_phi;    ///< `[M]` exact `O_bar * phi_t`
  double fs_norm_sq = 0.0;          ///< `||O_bar * phi_t||_2^2`
  double precond_norm_sq = 0.0;     ///< `phi_t^T D_t phi_t`
  double phi_norm_sq = 0.0;         ///< `||phi_t||_2^2`
  double gauge_alpha_norm_sq = 0.0;

  const WalkerScoreProvider* provider = nullptr;

  // Persistent scratch buffers (zero per-step `[P]` / `[M]` heap allocations when `GramWorkspace` is cached):
  std::vector<double> o_prev_buf;
  std::vector<double> rhs_buf;
  std::vector<double> ot_c_buf;
  std::vector<double> d_sqrt_prev_buf;
  std::vector<double> m_tilde_re_buf;
  std::vector<double> m_tilde_im_buf;
  std::vector<double> h_re_buf;
  std::vector<double> h_im_buf;
  std::vector<double> u_re_buf;
  std::vector<double> u_im_buf;
  std::vector<double> ot_u_re_buf;
  std::vector<double> ot_u_im_buf;

  /// Compute `out_m = O_bar * v` (`[M]`) across any mode.
  void multiply_o_bar(const double* v, double* out_m) const;

  /// Compute `out_p = O_tilde^T * c` (`[P]`) across any mode (`Single-VJP` in Streaming/Nyström).
  void multiply_o_tilde_transpose(const double* c_m, double* out_p) const;

  /// Solve `(G_c + lam I) u = rhs_m` (`[M]`) using `spd_factor` or Nyström SVD + 1-step IR.
  void solve_dual(const double* rhs_m, double* u_out) const;

  /// Solve `(O_bar^T O_bar + gamma M M^T + lam D_t) x = -O_bar^T F_bar - gamma M f_mean`
  /// (used by RNC orders `K = 2, 3`), writing `x_out[0..P-1]` and optional `o_bar_x_out[0..M-1]`.
  GaugeLockResult solve_rnc_rhs(const double* F_bar_m,
                                double f_mean_re,
                                double f_mean_im,
                                double* x_out,
                                double* o_bar_x_out = nullptr) const;

  /// Project `w_wd[0..P-1]` onto the instantaneous QGT nullspace:
  /// `v_null = (O_bar^T O_bar + gamma M M^T + lam D_t)^{-1} (lam D_t w_wd)`!
  void project_nullspace(const double* w_wd, double* v_null_out) const;

  /// Project parameter vector `w_p[0..P-1]` strictly onto `Row([O_bar; sqrt(gamma) M^T])` in metric `D_t`
  /// and apply `(O_bar^T O_bar + gamma M M^T + lam D_t)^{-1}` (used by `rnc_k3_tangent_rotation`).
  void solve_row_projected(const double* rhs_p, double* delta_out) const;
};

/// Execute full preconditioned Kaczmarz velocity solve into reusable `ws` (`ws.O_tilde` & `ws.G_c`
/// retain mapped capacity across steps to avoid `[M, P]` OS `mmap`/`munmap` page-fault overhead!).
void solve_spring_gram_into(const WalkerScoreProvider& provider,
                            const double* eps_bar,
                            const double* walker_weights,
                            const double* phi_prev,
                            double* diag_fisher_ema_inout,
                            std::int64_t step,
                            double mu_t,
                            const DiagPrecondConfig& precond_cfg,
                            const DampingConfig& damping_cfg,
                            double energy_variance,
                            const GramConfig& gram_cfg,
                            GramWorkspace& ws,
                            const std::vector<ParamBlockMeta>* blocks = nullptr,
                            core::PCG64* rng = nullptr,
                            core::Arena* scratch = nullptr,
                            AdaptiveVarState* adaptive_state = nullptr);

/// Value-returning convenience wrapper around `solve_spring_gram_into`.
GramWorkspace solve_spring_gram(const WalkerScoreProvider& provider,
                                const double* eps_bar,
                                const double* walker_weights,
                                const double* phi_prev,
                                double* diag_fisher_ema_inout,
                                std::int64_t step,
                                double mu_t,
                                const DiagPrecondConfig& precond_cfg,
                                const DampingConfig& damping_cfg,
                                double energy_variance,
                                const GramConfig& gram_cfg,
                                const std::vector<ParamBlockMeta>* blocks = nullptr,
                                core::PCG64* rng = nullptr,
                                core::Arena* scratch = nullptr,
                                AdaptiveVarState* adaptive_state = nullptr);

}  // namespace ferminet::opt
