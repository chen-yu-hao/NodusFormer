#pragma once

#include <array>
#include <cstddef>
#include <vector>

#include "ferminet/core/arena.hpp"
#include "ferminet/core/jet.hpp"
#include "ferminet/core/tensor.hpp"
#include "ferminet/system.hpp"
#include "ferminet/wavefunction.hpp"

namespace ferminet::net {

inline constexpr std::size_t kStoMaxPolyOrder = 5;

enum class EnvelopeApplyStage {
  kPreOrbital,      ///< Applied before spin split & orbital projection (`STO`, `STOPoly`)
  kPreDeterminant,  ///< Applied per active spin channel after orbital projection
};

enum class EnvelopeKind {
  kIsotropic,     ///< `envelopes.make_isotropic_envelope`
  kBottleneck,    ///< `envelopes.make_bottleneck_envelope(nenv)`
  kDiagonal,      ///< `envelopes.make_diagonal_envelope`
  kFull,          ///< `envelopes.make_full_envelope` (3x3 anisotropic covariance)
  kNull,          ///< `envelopes.make_null_envelope` (multiplicative identity `1.0`)
  kSto,           ///< `envelopes.make_sto_envelope` (`PRE_ORBITAL`)
  kStoPoly,       ///< `envelopes.make_sto_poly_envelope` (`PRE_ORBITAL`)
  kPbcMultiwave,  ///< `pbc/envelopes.py::make_multiwave_envelope`
};

struct EnvelopeConfig {
  EnvelopeKind kind = EnvelopeKind::kIsotropic;
  std::size_t bottleneck_nenv = 16;   ///< Used only for `kBottleneck`
  std::size_t pbc_min_kpoints = 0;    ///< `0` -> `sum(spins)` in `make_kpoints`
  core::Tensor<double> custom_kpoints;///< Optional explicit `[N_k, 3]` kpoints for `kPbcMultiwave`
};

/// Generate sorted closed-shell reciprocal lattice vectors `[N_k, 3]` matching
/// `ferminet/pbc/envelopes.py::make_kpoints(lattice, spins, min_kpoints, ndim=3)`.
core::Tensor<double> make_pbc_kpoints(const double lattice_col_vecs[9],
                                      std::array<int, 2> nspins,
                                      std::size_t min_kpoints = 0);

struct EnvelopeChannelMeta {
  std::size_t n_elec_ch = 0;   ///< `n_spin` for `PRE_DETERMINANT`, `N_e` for `PRE_ORBITAL`
  std::size_t out_dim = 0;     ///< `D_c` (`M_orb_c` or `d_orb_in`)
  std::size_t off_n = 0;       ///< `STO`: `[N_a, D]`
  std::size_t off_pi = 0;      ///< `Isotropic/Diag/Full/STO`: `[N_a, D]`; `Bottleneck`: `[N_a, nenv]`; `STOPoly`: `[N_a, D, 5]`
  std::size_t off_sigma = 0;   ///< `Iso`: `[N_a, D]`; `BN`: `[N_a, nenv]`; `Diag`: `[N_a, 3, D]`; `Full/STO/STOPoly`: `[3, 3, N_a, D]`; `Multiwave`: `[2*N_k, D]`
  std::size_t off_w = 0;       ///< `Bottleneck`: `[nenv, D]`

  std::size_t blk_n = 0;
  std::size_t blk_pi = 0;
  std::size_t blk_sigma = 0;
  std::size_t blk_w = 0;
};

struct EnvelopeSpec {
  EnvelopeConfig cfg{};
  EnvelopeApplyStage stage = EnvelopeApplyStage::kPreDeterminant;
  std::size_t natoms = 0;
  std::size_t ndim = 3;
  core::Tensor<double> kpoints;  ///< `[N_k, 3]` for `kPbcMultiwave`
  std::vector<EnvelopeChannelMeta> channels;

  static constexpr EnvelopeApplyStage stage_for(EnvelopeKind kind) noexcept {
    return (kind == EnvelopeKind::kSto || kind == EnvelopeKind::kStoPoly)
               ? EnvelopeApplyStage::kPreOrbital
               : EnvelopeApplyStage::kPreDeterminant;
  }

  static EnvelopeSpec build(const SystemSpec& sys,
                            const EnvelopeConfig& cfg,
                            std::size_t pre_orbital_dim,
                            const std::vector<std::size_t>& spin_elec_counts,
                            const std::vector<std::size_t>& spin_orb_dims,
                            std::size_t& cur_offset,
                            std::vector<ParamBlockMeta>& blocks,
                            std::vector<double>& init_theta);
};

/// Evaluate primal envelope matrix `[N_ch_elec, out_dim]` for channel `ch_idx` (`0` for `PRE_ORBITAL`).
/// `ae_ch` has shape `[N_ch_elec, N_a, 3]`, `r_ae_ch` has shape `[N_ch_elec, N_a]`.
void eval_envelope_channel_primal(const EnvelopeSpec& spec,
                                  std::size_t ch_idx,
                                  const double* theta,
                                  core::ConstTensorView ae_ch,
                                  core::ConstMatrixView r_ae_ch,
                                  core::MatrixView<double> env_out,
                                  core::Arena& arena);

/// Evaluate primal envelope row `[out_dim]` for a SINGLE electron (`ae_e`: `[N_a, 3]`, `r_ae_e`: `[N_a]`).
void eval_envelope_single_electron_row(const EnvelopeSpec& spec,
                                       std::size_t ch_idx,
                                       const double* theta,
                                       core::ConstMatrixView ae_e,
                                       const double* r_ae_e,
                                       double* env_row_out,
                                       core::Arena& arena);

/// `O(N_e)` Sparse Local 5-Plane Envelope Jet Fusion!
/// Evaluates electron `i_local`'s envelope in a **5-plane (`coord_dim = 3`)** local Jet from
/// `ae_loc` (`[N_a, 3]`) and `rae_loc` (`[N_a, 1]`), and multiplies it in-place into token `i_local`
/// of `(D + 2)`-plane `target_jet` (`D = 3 * N_e`, electron's global coordinate offset = `3 * i_global`).
/// If `complex_interleaved == true`, `target_jet` has `2 * out_dim` channels (`[Re_0, Im_0, ...]`)
/// and each real envelope scalar `E_m` scales both `2*m` and `2*m + 1`!
void fuse_envelope_electron_jet_sparse(const EnvelopeSpec& spec,
                                       std::size_t ch_idx,
                                       const double* theta,
                                       std::size_t i_local,
                                       std::size_t i_global,
                                       core::jet::ConstJetView ae_loc_5p,
                                       core::jet::ConstJetView rae_loc_5p,
                                       bool complex_interleaved,
                                       core::jet::JetView<double> target_jet,
                                       core::Arena& arena);

/// Reverse-mode VJP of `Y = X * env` (`X` is pre-envelope `[N_ch, C_x]`, `dY_re` and optional `dY_im`
/// are `[N_ch, C_x]` where `C_x = 2 * out_dim` if `complex_interleaved` else `out_dim`):
///   1. Writes pre-envelope input sensitivities `dX_re = dY_re * env` (and `dX_im = dY_im * env` if complex).
///   2. Accumulates envelope parameter gradients into `dtheta_re` (and `dtheta_im` if complex & non-null).
///   3. If `kfac_acc != nullptr`, accumulates exact `QmcBlockedDense` (`Full`/`STO`/`STOPoly` `sigma`)
///      and `Diagonal` / `RepeatedDenseKronecker` (`Bottleneck` `w`) curvature stats in the same pass!
void eval_envelope_channel_vjp(const EnvelopeSpec& spec,
                               std::size_t ch_idx,
                               const double* theta,
                               core::ConstTensorView ae_ch,
                               core::ConstMatrixView r_ae_ch,
                               core::ConstMatrixView X_pre_env,
                               core::ConstMatrixView dY_re,
                               core::ConstMatrixView dY_im,
                               bool complex_interleaved,
                               core::MatrixView<double> dX_re_out,
                               core::MatrixView<double> dX_im_out,
                               double* dtheta_re,
                               double* dtheta_im,
                               KfacBlockAccumulator* kfac_acc,
                               core::Arena& arena);

}  // namespace ferminet::net
