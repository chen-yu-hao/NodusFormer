#pragma once

#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "ferminet/core/arena.hpp"
#include "ferminet/core/tensor.hpp"
#include "ferminet/core/vjp.hpp"
#include "ferminet/system.hpp"

namespace ferminet {

/// Curvature approximation block categories matching `ferminet/curvature_tags_and_blocks.py`
/// and `docs/spec_opt_train.md` §4.3.
enum class ParamBlockType {
  DenseKronecker,          ///< `(B, d_in) -> (B, d_out)`, `fixed_scale = 1`
  RepeatedDenseKronecker,  ///< `(B, M_rep, d_in) -> (B, M_rep, d_out)`, `fixed_scale = repeat_count`
  QmcBlockedDense,         ///< Full-envelope `sigma`: per-atom `(3 x 3) (x) (3N_orb x 3N_orb)`, `fixed_scale = 3`
  ScaleShiftDiagonal,      ///< LayerNorm / broadcast affine `scale` & `offset`
  Diagonal,                ///< Generic untagged parameters (Jastrow, isotropic/diagonal envelopes)
  Unfactored,              ///< Unfactored leaf / custom handling
};

/// Metadata descriptor for one parameter block / leaf inside the flat contiguous parameter vector
/// `theta[0 .. num_params() - 1]`.
struct ParamBlockMeta {
  std::string name;                                         ///< Canonical path (e.g. `"mlp/0"` or `"orbital/0/w"`)
  std::size_t offset = 0;                                   ///< Start index of `W` (or leaf) in flat `theta`
  std::size_t size = 0;                                     ///< Total scalar count owned by this block
  std::size_t in_dim = 0;                                   ///< Input channel dim `d_in` (for Kronecker blocks)
  std::size_t out_dim = 0;                                  ///< Output channel dim `d_out` (for Kronecker blocks)
  std::size_t repeat_count = 1;                             ///< `M_rep` (`N_e`, `N_e^2`, `N_spin`, or `N_atom`)
  bool has_bias = false;                                    ///< True if block pairs `[W; b^T]` in KFAC `A` factor
  std::size_t bias_offset = 0;                              ///< Offset of `b[0..out_dim-1]` in `theta` if `has_bias`
  bool weight_decay = false;                                ///< Structural WD mask (`ndim>=2`, non-envelope/jastrow)
  ParamBlockType kfac_type = ParamBlockType::Diagonal;       ///< Curvature block kind for KFAC / K-SPRING / EK-SPRING
  std::vector<std::size_t> shape;                           ///< Original tensor shape (for checkpoints & spherical WD)

  /// Block `fixed_scale` `s` used in pi-adjusted Kronecker damping (`tilde_gamma = gamma / s`).
  constexpr double fixed_scale() const noexcept {
    switch (kfac_type) {
      case ParamBlockType::RepeatedDenseKronecker:
        return repeat_count > 0 ? static_cast<double>(repeat_count) : 1.0;
      case ParamBlockType::QmcBlockedDense:
        return 3.0;
      default:
        return 1.0;
    }
  }
};

/// Single-walker Kronecker & diagonal Fisher curvature accumulator (`variance = 0.5` predictive
/// Fisher convention from `docs/spec_opt_train.md` §4.1–4.3: **factor 1 on `A`, factor 2 on `G`**).
/// Inherits `core::vjp::LinearKfacSink` so real-valued networks can pass `kfac_acc` directly into
/// `core::vjp::linear_vjp` and `core::vjp::attention_vjp` during `eval_param_grad`!
class KfacBlockAccumulator : public core::vjp::LinearKfacSink {
 public:
  ~KfacBlockAccumulator() override = default;

  /// Accumulate single-walker Kronecker statistics for `DenseKronecker` or `RepeatedDenseKronecker`:
  ///   - `X`: `[M_rep, in_dim]` forward input activations (augmented with `1` internally if `has_bias`)
  ///   - `dY_re`: `[M_rep, out_dim]` unit-seed `d(Re ln Psi) / dY`
  ///   - `dY_im`: optional `[M_rep, out_dim]` unit-seed `d(Im ln Psi) / dY` (empty in real mode)
  /// Accumulator adds `(1 / M_rep) * X_tilde^T * X_tilde` to `A` and
  /// `(2 / M_rep) * (dY_re^T * dY_re + dY_im^T * dY_im)` to `G`.
  virtual void accumulate_dense(std::size_t block_idx,
                                core::ConstMatrixView X,
                                bool has_bias,
                                core::ConstMatrixView dY_re,
                                core::ConstMatrixView dY_im = {}) = 0;

  /// Accumulate per-atom `QmcBlockedDense` full-envelope `sigma` statistics (`atom_idx in [0, N_atom)`):
  ///   - `ae_atom`: `[N_spin, 3]` atom-electron displacement vectors
  ///   - `dY_re`: `[N_spin, 3 * N_orb]`, optional `dY_im`: `[N_spin, 3 * N_orb]`
  virtual void accumulate_qmc_blocked_dense(std::size_t block_idx,
                                            std::size_t atom_idx,
                                            core::ConstMatrixView ae_atom,
                                            core::ConstMatrixView dY_re,
                                            core::ConstMatrixView dY_im = {}) {
    (void)block_idx;
    (void)atom_idx;
    (void)ae_atom;
    (void)dY_re;
    (void)dY_im;
  }

  /// Accumulate single-walker diagonal Fisher statistics for `ScaleShiftDiagonal` or `Diagonal`:
  /// `dparam_re[0..n-1] = d(Re ln Psi)/dw`, optional `dparam_im[0..n-1] = d(Im ln Psi)/dw`
  /// (factor of 2 under `variance = 0.5`: `2 * (dparam_re^2 + dparam_im^2)`).
  virtual void accumulate_diagonal(std::size_t block_idx,
                                   const double* dparam_re,
                                   const double* dparam_im,
                                   std::size_t n) = 0;

  /// `LinearKfacSink` adapter for real-valued linear layers (`dY_im` empty).
  void on_linear_layer(std::size_t block_idx,
                       core::ConstMatrixView X,
                       core::ConstMatrixView dY,
                       bool has_bias) override {
    accumulate_dense(block_idx, X, has_bias, dY, core::ConstMatrixView{});
  }
};

/// Log-domain wavefunction value (`Psi = s * exp(log_abs)` if real; `Psi = exp(log_abs + i * phase)` if complex).
struct PsiVal {
  double sign_or_phase = 1.0;  ///< Real: sign in `{-1, 0, +1}`; Complex: phase `arg(Psi)` in radians
  double log_abs = -std::numeric_limits<double>::infinity();  ///< `ln|Psi|`
  bool is_complex = false;

  /// Compute log-domain ratio `num / den` (`sign_num * sign_den` or `phase_num - phase_den`, `log_num - log_den`).
  static constexpr PsiVal ratio(const PsiVal& num, const PsiVal& den) noexcept {
    assert(num.is_complex == den.is_complex);
    if (!num.is_complex) {
      if (num.sign_or_phase == 0.0 || den.sign_or_phase == 0.0) {
        return PsiVal{0.0, -std::numeric_limits<double>::infinity(), false};
      }
      return PsiVal{num.sign_or_phase * den.sign_or_phase, num.log_abs - den.log_abs, false};
    }
    return PsiVal{num.sign_or_phase - den.sign_or_phase, num.log_abs - den.log_abs, true};
  }
};

/// Output of single-pass Forward-Laplacian wavefunction evaluation (`eval_jet`).
struct JetEvalResult {
  PsiVal psi{};
  double lap_log_abs = 0.0;  ///< `Delta_R ln|Psi|` (or `sum_i Tr(M_i H_{r,i})` if `metric_chol_LT != nullptr`)
  double lap_phase = 0.0;    ///< `Delta_R arg(Psi)` (`0.0` when `!psi.is_complex`)
};

/// Polymorphic base state for incremental single-electron moves (single-electron MCMC & nonlocal ECP).
/// Stores current walker positions `[N_e, ndim]` and `psi` so generic fallback works automatically,
/// while concrete subclasses (`FermiNetSingleElectronState`, `PsiformerSingleElectronState`, `ScfState`)
/// append cached stream intermediates and Slater cofactor/inverse matrices.
class SingleElectronState {
 public:
  virtual ~SingleElectronState() = default;

  core::Tensor<double> positions;  ///< `[N_e, ndim]` current walker coordinates
  PsiVal current_psi{};            ///< Cached `eval_log_psi(positions)` at current state
};

/// Abstract Wavefunction interface unifying FermiNet, Psiformer, STO/SCF anchors, and Symmetry/State wrappers.
class Wavefunction {
 public:
  virtual ~Wavefunction() = default;

  // ---------------------------------------------------------------------------
  // System & Parameter Introspection
  // ---------------------------------------------------------------------------
  virtual const SystemSpec& system() const noexcept = 0;
  virtual std::size_t num_states() const noexcept { return 1; }
  virtual bool is_complex() const noexcept { return false; }
  virtual std::size_t num_params() const noexcept = 0;
  virtual const std::vector<ParamBlockMeta>& param_blocks() const noexcept = 0;

  virtual void get_params(double* out) const = 0;
  virtual void set_params(const double* in) = 0;

  // ---------------------------------------------------------------------------
  // Single-State Evaluation (`R` has shape `[N_e, ndim]` or `[1, D]` with `size == D`)
  // ---------------------------------------------------------------------------

  /// Primal log-wavefunction evaluation `(sign_or_phase, ln|Psi|)` (used in MCMC & ECP ratios).
  virtual PsiVal eval_log_psi(core::ConstMatrixView R, core::Arena& arena) const = 0;

  /// Fused Analytical Forward-Laplacian evaluation:
  ///   - Writes `grad_log_abs_out[0..D-1]` (`nabla_R ln|Psi|`, if non-null) and returns `lap_log_abs`.
  ///   - In complex mode, also writes `grad_phase_out[0..D-1]` (if non-null) and returns `lap_phase`.
  ///   - `metric_chol_LT`: optional pointer to `N_e` contiguous row-major `3 x 3` Cholesky factors `L_i`
  ///     (`9 * N_e` doubles, `M_i = L_i * L_i^T`, shifted map `r_i + L_i * y_i` per `spec_hamiltonian.md` §4.2).
  ///     When non-null, `grad_log_abs_out[3*i..3*i+2] = L_i^T * nabla_{r_i} ln|Psi|` and
  ///     `lap_log_abs = sum_i Tr(M_i H_{r,i})` in a single pass!
  virtual JetEvalResult eval_jet(core::ConstMatrixView R,
                                 double* grad_log_abs_out,
                                 double* grad_phase_out,
                                 core::Arena& arena,
                                 const double* metric_chol_LT = nullptr) const = 0;

  /// Reverse-mode parameter sensitivity (unit-seed VJP):
  ///   - Writes `dtheta_log_abs_out[0..num_params()-1] = nabla_theta ln|Psi(R)|` (if non-null).
  ///   - In complex mode, writes `dtheta_phase_out[0..num_params()-1] = nabla_theta arg Psi(R)` (if non-null).
  ///   - If `kfac_acc != nullptr`, accumulates single-walker KFAC statistics `(A, G, diag)` in the same pass!
  virtual PsiVal eval_param_grad(core::ConstMatrixView R,
                                 double* dtheta_log_abs_out,
                                 double* dtheta_phase_out,
                                 core::Arena& arena,
                                 KfacBlockAccumulator* kfac_acc = nullptr) const = 0;

  // ---------------------------------------------------------------------------
  // Multi-State Evaluation (`S = num_states()`; defaults delegate cleanly when `S == 1`)
  // ---------------------------------------------------------------------------

  virtual void eval_states_log_psi(core::ConstMatrixView R,
                                   PsiVal* states_out,
                                   core::Arena& arena) const {
    if (num_states() != 1) {
      throw std::logic_error("Wavefunction::eval_states_log_psi must be overridden when num_states() > 1");
    }
    states_out[0] = eval_log_psi(R, arena);
  }

  virtual void eval_states_jet(core::ConstMatrixView R,
                               JetEvalResult* jets_out,
                               core::MatrixView<double> grad_log_abs_s_x_d,
                               core::MatrixView<double> grad_phase_s_x_d,
                               core::Arena& arena,
                               const double* metric_chol_LT = nullptr) const {
    if (num_states() != 1) {
      throw std::logic_error("Wavefunction::eval_states_jet must be overridden when num_states() > 1");
    }
    double* g_re = grad_log_abs_s_x_d.empty() ? nullptr : grad_log_abs_s_x_d.row_ptr(0);
    double* g_im = grad_phase_s_x_d.empty() ? nullptr : grad_phase_s_x_d.row_ptr(0);
    jets_out[0] = eval_jet(R, g_re, g_im, arena, metric_chol_LT);
  }

  virtual void eval_states_param_grad(core::ConstMatrixView R,
                                      PsiVal* states_out,
                                      core::MatrixView<double> dtheta_log_abs_s_x_p,
                                      core::MatrixView<double> dtheta_phase_s_x_p,
                                      core::Arena& arena,
                                      KfacBlockAccumulator* kfac_acc = nullptr) const {
    if (num_states() != 1) {
      throw std::logic_error("Wavefunction::eval_states_param_grad must be overridden when num_states() > 1");
    }
    double* dp_re = dtheta_log_abs_s_x_p.empty() ? nullptr : dtheta_log_abs_s_x_p.row_ptr(0);
    double* dp_im = dtheta_phase_s_x_p.empty() ? nullptr : dtheta_phase_s_x_p.row_ptr(0);
    states_out[0] = eval_param_grad(R, dp_re, dp_im, arena, kfac_acc);
  }

  // ---------------------------------------------------------------------------
  // Single-Electron Incremental Move & Quadrature Hooks (with exact full-eval fallback)
  // ---------------------------------------------------------------------------

  virtual bool supports_single_electron() const noexcept { return false; }

  virtual std::unique_ptr<SingleElectronState> init_single_electron(core::ConstMatrixView R,
                                                                    core::Arena& arena) const {
    const std::size_t ne = system().num_electrons();
    const std::size_t nd = static_cast<std::size_t>(system().ndim);
    assert(R.size() == ne * nd);
    auto st = std::make_unique<SingleElectronState>();
    st->positions.resize({ne, nd}, false);
    if (R.is_contiguous()) {
      std::memcpy(st->positions.data(), R.data(), ne * nd * sizeof(double));
    } else {
      for (std::size_t i = 0; i < R.rows(); ++i) {
        std::memcpy(st->positions.data() + i * R.cols(), R.row_ptr(i), R.cols() * sizeof(double));
      }
    }
    st->current_psi = eval_log_psi(st->positions.matrix_view(), arena);
    return st;
  }

  /// Evaluate log-domain ratio `Psi(R with r_{elec_idx} := new_pos) / Psi(R)` without mutating `state`.
  virtual PsiVal ratio_single_electron(const SingleElectronState& state,
                                       std::size_t elec_idx,
                                       const double* new_pos,
                                       core::Arena& arena) const {
    const std::size_t ne = system().num_electrons();
    const std::size_t nd = static_cast<std::size_t>(system().ndim);
    assert(elec_idx < ne);
    core::ArenaScope scope(arena);
    core::MatrixView<double> r_trial = core::make_arena_matrix<double>(arena, ne, nd, false);
    std::memcpy(r_trial.data(), state.positions.data(), ne * nd * sizeof(double));
    std::memcpy(r_trial.row_ptr(elec_idx), new_pos, nd * sizeof(double));
    const PsiVal num = eval_log_psi(r_trial, arena);
    return PsiVal::ratio(num, state.current_psi);
  }

  /// Batched single-electron ratios across `N_q = new_positions.rows()` candidate positions `[N_q, ndim]`
  /// (used by nonlocal ECP spherical quadrature and Multiple-Try Metropolis).
  virtual void ratios_single_electron_batch(const SingleElectronState& state,
                                            std::size_t elec_idx,
                                            core::ConstMatrixView new_positions,
                                            PsiVal* ratios_out,
                                            core::Arena& arena) const {
    const std::size_t nq = new_positions.rows();
    for (std::size_t q = 0; q < nq; ++q) {
      ratios_out[q] = ratio_single_electron(state, elec_idx, new_positions.row_ptr(q), arena);
    }
  }

  /// Commit accepted single-electron move `r_{elec_idx} <- new_pos` in-place inside `state`.
  virtual void accept_single_electron(SingleElectronState& state,
                                      std::size_t elec_idx,
                                      const double* new_pos,
                                      core::Arena& arena) const {
    const std::size_t nd = static_cast<std::size_t>(system().ndim);
    assert(elec_idx < system().num_electrons());
    std::memcpy(state.positions.matrix_view().row_ptr(elec_idx), new_pos, nd * sizeof(double));
    state.current_psi = eval_log_psi(state.positions.matrix_view(), arena);
  }
};

/// Polymorphic interface for two-component relativistic complex spinor wavefunctions
/// (`SpinorWavefunction` and symmetry/singularity wrappers), exposing spin-parameterized
/// evaluation and `_spinor_spec` spin-free orbital component tensors (`[4, K_eff, N_e, N_e]`:
/// `[Re u, Im u, Re d, Im d]`) for `O(K N^3)` Sherman-Morrison ZORA-SOC / BP-SO-2e,
/// 1-pass `SO-ECP` quadrature, `2x2` Woodbury spin MCMC, and exact `2^N` spin marginalization.
class SpinorCapableWavefunction : public Wavefunction {
 public:
  ~SpinorCapableWavefunction() override = default;

  virtual bool is_spinor() const noexcept { return true; }
  virtual bool is_continuous_spin() const noexcept = 0;
  virtual bool has_spin_free_components() const noexcept = 0;
  virtual std::size_t effective_determinants() const noexcept = 0;

  virtual const std::vector<double>& current_spins() const noexcept = 0;
  virtual void set_current_spins(const double* spins, std::size_t n) = 0;

  virtual PsiVal eval_log_psi_with_spins(core::ConstMatrixView R,
                                         const double* spins,
                                         core::Arena& arena) const = 0;

  virtual JetEvalResult eval_jet_with_spins(core::ConstMatrixView R,
                                            const double* spins,
                                            double* grad_log_abs_out,
                                            double* grad_phase_out,
                                            core::Arena& arena,
                                            const double* metric_chol_LT = nullptr) const = 0;

  virtual PsiVal eval_param_grad_with_spins(core::ConstMatrixView R,
                                            const double* spins,
                                            double* dtheta_log_abs_out,
                                            double* dtheta_phase_out,
                                            core::Arena& arena,
                                            KfacBlockAccumulator* kfac_acc = nullptr) const = 0;

  /// Evaluate `[4, K_eff, N_e, N_e]` (`Re u, Im u, Re d, Im d`) when `has_spin_free_components()`.
  virtual void eval_spinor_components_primal(core::ConstMatrixView R,
                                             double* comp_4_k_n_n_out,
                                             core::Arena& arena) const = 0;

  /// Evaluate `[4, K_eff, N_e, N_e]` primal + `[D, 4, K_eff, N_e, N_e]` directional grads +
  /// `[4, K_eff, N_e, N_e]` Laplacian (`D = 3 * N_e`, respecting `metric_chol_LT` if non-null).
  virtual void eval_spinor_components_jet(core::ConstMatrixView R,
                                          const double* metric_chol_LT,
                                          double* comp_4_k_n_n_out,
                                          double* jac_d_4_k_n_n_out,
                                          double* lap_4_k_n_n_out,
                                          core::Arena& arena) const = 0;

  /// Evaluate spin-dependent or spin-free scalar Jastrow + optional `(grad, lap)` wrt `metric_chol_LT`.
  virtual double eval_spinor_jastrow(core::ConstMatrixView R,
                                     const double* spins,
                                     const double* metric_chol_LT,
                                     double* grad_j_3n_out,
                                     double* lap_j_out,
                                     core::Arena& arena) const = 0;

  /// Fast `J(R, s with s_i -> -s_i) - J(R, s)` and its Euclidean spatial gradient `[N_e, 3 * N_e]`
  /// for discrete-spin Sherman-Morrison ZORA-SOC / BP-SO-2e (`0` when Jastrow is `none`/`spatial_ee`).
  virtual void eval_spin_flip_jastrow_deltas(core::ConstMatrixView R,
                                             const double* spins,
                                             double* delta_j_ne_out,
                                             double* grad_delta_j_ne_x_3n_out) const = 0;

  /// Evaluate nuclear singularity log-factor + optional `(grad, lap)` wrt `metric_chol_LT`.
  virtual double eval_spinor_singularity(core::ConstMatrixView R,
                                         const double* metric_chol_LT,
                                         double* grad_s_3n_out,
                                         double* lap_s_out) const = 0;
};

}  // namespace ferminet
