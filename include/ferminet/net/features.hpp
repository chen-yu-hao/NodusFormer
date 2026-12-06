#pragma once

#include <array>
#include <cstddef>
#include <vector>

#include "ferminet/core/arena.hpp"
#include "ferminet/core/jet.hpp"
#include "ferminet/core/tensor.hpp"
#include "ferminet/system.hpp"

namespace ferminet::net {

enum class FeatureLayerKind {
  kStandard,  ///< `make_ferminet_features` (OBC molecular features)
  kPbc,       ///< `pbc/feature_layer.py::make_pbc_feature_layer` (periodic torus features)
};

struct FeatureLayerConfig {
  FeatureLayerKind kind = FeatureLayerKind::kStandard;
  bool rescale_inputs = false;  ///< `log(1 + r)` rescaling (`r_ae` & `r_ee` in OBC; `r_ae` only in PBC)
  bool include_r_ae = true;     ///< PBC only: set false for homogeneous electron gas / ghost atoms
  bool zora_features = false;   ///< Append `[log(1 + Z_A r_ae), Z_A ae / (1 + Z_A r_ae)]` (`make_zora_features`)
};

/// Precomputed constants and dimension metadata for OBC / PBC / ZORA input feature construction.
struct FeatureLayerSpec {
  FeatureLayerConfig cfg{};
  std::size_t natoms = 0;
  std::size_t nelec = 0;
  std::size_t ndim = 3;
  std::size_t d1_in = 0;  ///< 1-electron feature dim per electron
  std::size_t d2_in = 0;  ///< 2-electron feature dim per pair `(i, j)`
  std::vector<double> z_scale;  ///< `[natoms]` `max(charge_A, 1.0)` for `zora_features`

  // PBC precomputed matrices (row-major 3x3):
  std::array<double, 9> lattice{1, 0, 0, 0, 1, 0, 0, 0, 1};       ///< `L` (cols = lattice vectors)
  std::array<double, 9> inv_lattice{1, 0, 0, 0, 1, 0, 0, 0, 1};   ///< `B = L^{-1}` (2*pi omitted)
  std::array<double, 9> metric{1, 0, 0, 0, 1, 0, 0, 0, 1};        ///< `M = L^T * L`

  static FeatureLayerSpec from_system(const SystemSpec& sys, const FeatureLayerConfig& cfg);
};

/// Raw coordinate differences & Euclidean distances (`networks.construct_input_features`):
///   - `ae`: `[N_e, N_a, 3]` with `ae(i, I, a) = R(i, a) - atoms(I, a)`
///   - `r_ae`: `[N_e, N_a]` with `r_ae(i, I) = ||ae(i, I)||_2`
///   - `ee`: `[N_e, N_e, 3]` with `ee(i, j, a) = R(j, a) - R(i, a)`  (NOTE: `R[j] - R[i]`!)
///   - `r_ee`: `[N_e, N_e]` with `r_ee(i, j) = ||ee(i, j)||_2` (`0` on `i == j`)
struct RawCoordFeatures {
  core::TensorView<double> ae;
  core::MatrixView<double> r_ae;
  core::TensorView<double> ee;
  core::MatrixView<double> r_ee;
};

RawCoordFeatures construct_raw_coord_features(core::ConstMatrixView R_ne3,
                                              core::ConstMatrixView atoms_na3,
                                              core::Arena& arena);

/// Cassella orthonormal-projection periodic norm on fractional vector `s[3]` with `M = L^T * L`.
double pbc_periodic_norm_3d(const double metric[9], const double s[3]) noexcept;

/// Evaluate primal 1e (`[N_e, d1_in]`) and 2e (`[N_e, N_e, d2_in]`, optional if `ee_feat_out.empty()`)
/// features from raw coordinates.
void eval_input_features_primal(const FeatureLayerSpec& spec,
                                const RawCoordFeatures& raw,
                                core::MatrixView<double> ae_feat_out,
                                core::TensorView<double> ee_feat_out);

/// Single-electron incremental feature evaluation (`FeatureLayer.apply_single_electron`) in `O(N_e + N_a)`:
///   - `ae_e_out`: `[N_a, 3]` (`r_e_new - atoms[I]`)
///   - `r_ae_e_out`: `[N_a]` Euclidean `||ae_e||_2` (used directly by envelopes)
///   - `ae_feat_e_out`: `[d1_in]` 1e feature vector for electron `elec_idx`
///   - `ee_row_out`: optional `[N_e, d2_in]` (`ee[e, j] = R[j] - r_e_new`, `0` or `[0,0,0,0,1,1,1]` on `j==e`)
///   - `ee_col_out`: optional `[N_e, d2_in]` (`ee[j, e] = r_e_new - R[j]`)
void eval_input_features_single_electron(const FeatureLayerSpec& spec,
                                         const double* r_e_new,
                                         core::ConstMatrixView R_base_ne3,
                                         core::ConstMatrixView atoms_na3,
                                         std::size_t elec_idx,
                                         core::MatrixView<double> ae_e_out,
                                         double* r_ae_e_out,
                                         double* ae_feat_e_out,
                                         core::MatrixView<double> ee_row_out,
                                         core::MatrixView<double> ee_col_out);

// -----------------------------------------------------------------------------
// Analytical Forward-Laplacian Jet Builders (Euclidean & Cholesky Metric `L_i`)
// -----------------------------------------------------------------------------

/// Build full `(D + 2)`-plane 1e feature Jet `[N_e, d1_in]` (`D = 3 * N_e`), plus per-electron
/// 5-plane (`coord_dim = 3`) local `ae` Jets `ae_local_jets_out[i]` (`[N_a, 3]`) and `r_ae_local_jets_out[i]`
/// (`[N_a, 1]`) for `O(N_e)` sparse envelope evaluation!
/// Supports both `metric_chol_LT == nullptr` (Euclidean) and `metric_chol_LT != nullptr` (`N_e` 3x3 blocks).
void build_one_electron_feature_jet(const FeatureLayerSpec& spec,
                                    core::ConstMatrixView R_ne3,
                                    core::ConstMatrixView atoms_na3,
                                    const double* metric_chol_LT,
                                    core::jet::JetView<double> ae_feat_jet_out,
                                    core::jet::JetView<double>* ae_local_jets_out,
                                    core::jet::JetView<double>* r_ae_local_jets_out,
                                    core::Arena& arena);

/// Metadata per electron pair `(i, j)` needed to scatter a 5-plane (`coord_dim = 3`) relative `ee` Jet
/// back into the full `(D + 2)`-plane coordinate space (`D = 3 * N_e`).
struct PairRelMetricMap {
  bool custom_metric = false;
  bool fallback_zero = false;
  double C_inv_T[9]{1, 0, 0, 0, 1, 0, 0, 0, 1};  ///< Maps `grad_z` -> `grad_d = C_{ij}^{-T} * grad_z`
  double Li_T[9]{1, 0, 0, 0, 1, 0, 0, 0, 1};     ///< `L_i^T`
  double Lj_T[9]{1, 0, 0, 0, 1, 0, 0, 0, 1};     ///< `L_j^T`
};

/// Build **5-plane (`coord_dim = 3`)** relative 2-electron feature Jet `[N_e * N_e, d2_in]`!
/// Each pair `p = i * N_e + j` (`i != j`) is seeded wrt `d_ij = R[j] - R[i]` (using `C_{ij} C_{ij}^T = M_i + M_j`
/// when `metric_chol_LT != nullptr`, or `I_3` when Euclidean), cutting 2e stream Jet cost from `O(N_e^3)`
/// to `O(N_e^2)` (`5` planes instead of `3 * N_e + 2` planes!).
void build_two_electron_rel_feature_jet(const FeatureLayerSpec& spec,
                                        core::ConstMatrixView R_ne3,
                                        const double* metric_chol_LT,
                                        core::jet::JetView<double> ee_rel_jet_out,
                                        PairRelMetricMap* pair_maps_out,
                                        core::Arena& arena);

/// Build full `(D + 2)`-plane 2-electron feature Jet `[N_e * N_e, d2_in]` (used only in SchNet e-e mode
/// where `h_one` and `h_two` multiply before averaging).
void build_two_electron_full_feature_jet(const FeatureLayerSpec& spec,
                                         core::ConstMatrixView R_ne3,
                                         const double* metric_chol_LT,
                                         core::jet::JetView<double> ee_full_jet_out,
                                         core::Arena& arena);

/// Average a 5-plane (`coord_dim = 3`) relative 2e stream Jet `h2_rel` (`[N_e * N_e, C]`) over row spin
/// range `i in [row_begin, row_end)` and scatter directly into a full `(D + 2)`-plane Jet `g2_full_out`
/// (`[N_e, C]`, `D = 3 * N_e`)!
///   `g2_full_out[j, c] = (1 / (row_end - row_begin)) * sum_{i = row_begin}^{row_end - 1} h2[i, j, c]`.
void reduce_and_scatter_rel_h2_jet(core::jet::ConstJetView h2_rel,
                                   const PairRelMetricMap* pair_maps,
                                   bool has_custom_metric,
                                   std::size_t nelec,
                                   std::size_t row_begin,
                                   std::size_t row_end,
                                   core::jet::JetView<double> g2_full_out) noexcept;

}  // namespace ferminet::net
