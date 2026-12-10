#pragma once

#include <array>
#include <cstddef>
#include <vector>

#include "ferminet/core/tensor.hpp"
#include "ferminet/system.hpp"

namespace ferminet::ham {

/// Exact 3D cardinal cubic B-spline tridiagonal prefilter on `[Nx, Ny, Nz]` (`Nx, Ny, Nz >= 4`).
/// Produces `coeffs_3d` (`Nx * Ny * Nz`, C-contiguous `indexing="ij"`) such that 64-tap cubic
/// B-spline evaluation reproduces grid values at all interior nodes `[1..Nx-2, 1..Ny-2, 1..Nz-2]`
/// with global `C^2` continuity and reproduces arbitrary 3D cubic polynomials to machine precision.
std::vector<double> prefilter_cubic_bspline_3d(const double* values_3d,
                                               std::array<int, 3> grid_shape);

/// Unified Frozen Density Embedding (FDE) & Polarizable Embedding specification supporting:
///   1. Legacy Mode (`!smooth_enabled`):
///      - 3D Cartesian grid `v_emb_3d` (`[Nx, Ny, Nz]`, `Nx, Ny, Nz >= 3`) with trilinear
///        interpolation on `[1, N_d - 2]` and far-field `-sum_B q_eff_B / max(|r - R_B|, 1e-6)`.
///      - Optional spin-polarized `v_emb_beta_3d` (`[Nx, Ny, Nz]`) for beta electrons (`i >= n_alpha`).
///   2. Tier 1-B Smooth Singular/Core-Split + 64-Tap `C^2` Cubic B-Spline + `O(1)` Macro-Grid Mode
///      (`smooth_enabled == true`):
///      - Prefiltered 3D cubic B-spline residual `bspline_coeffs_3d` (and optional spin-beta
///        `bspline_coeffs_beta_3d`) multiplied by `C^2` quintic box taper `w_box(r)` (`taper_margin_bohr`).
///      - Near-box B atoms (`near_r_B`, `near_Z_B`, `near_q_cons`, optional `near_mu_cons`, `omega_split`)
///        plus compact uniform 1D radial core splines `u_sr_table[N_species, N_knots]` on `[0, R_core]`.
///      - Outer `O(1)` far-environment macro-grid (`macro_v_3d`, `macro_origin`, `macro_spacings`, e.g. `16^3`).
///   3. Tier 2-B Mutual Thole Polarizable Embedding + Casimir-Polder Fluctuation Term:
///      - Optional polarizable sites (`pol_coords`, `pol_alpha`, `pol_mu_induced_mean`, `pol_E_mean`,
///        `pol_thole_a`, `pol_cp_factor`, `pol_self_energy`), composable with Legacy or Smooth FDE.
struct FDEPotentialSpec {
  // --- 1. Legacy & Common Grid Fields ---
  std::array<int, 3> grid_shape{0, 0, 0};          ///< `(Nx, Ny, Nz)` (`>= 3` legacy, `>= 4` B-spline)
  std::vector<double> v_emb_3d;                    ///< Legacy alpha/spinless 3D grid (`Nx * Ny * Nz`)
  std::vector<double> v_emb_beta_3d;               ///< Optional legacy beta 3D grid (`Nx * Ny * Nz`)
  std::array<double, 3> box_origin{0.0, 0.0, 0.0}; ///< `(x0, y0, z0)` in Bohr
  std::array<double, 3> spacings{1.0, 1.0, 1.0};   ///< `(dx, dy, dz)` in Bohr (`> 0`)
  std::vector<double> r_atoms_B;                   ///< Legacy far-field `N_B * 3` coords in Bohr
  std::vector<double> q_eff_B;                     ///< Legacy far-field `N_B` asymptotic charges in a.u.
  double const_energy = 0.0;                       ///< Subsystem-independent energy offset in Ha
  int n_alpha = -1;                                ///< Alpha electron count (`< 0` -> from SystemSpec or `ne/2`)

  // --- 2. Tier 1-B: Smooth Singular/Core-Split + 64-Tap Cubic B-Spline + Far Macro-Grid ---
  bool smooth_enabled = false;
  std::vector<double> bspline_coeffs_3d;           ///< Prefiltered 3D cubic B-spline coeffs (`Nx * Ny * Nz`)
  std::vector<double> bspline_coeffs_beta_3d;      ///< Optional beta 3D cubic B-spline coeffs (`Nx * Ny * Nz`)
  double taper_margin_bohr = 0.85;                 ///< `C^2` quintic taper width in Bohr (`<= 0` -> `[1, N-2]` box)
  double omega_split = 1.2;                        ///< Range-separation `omega` (Bohr^-1) for `erf/erfc` & dipole

  std::vector<double> near_r_B;                    ///< `N_near * 3` near-atom coordinates in Bohr
  std::vector<double> near_Z_B;                    ///< `N_near` near-atom nuclear charges `Z_b`
  std::vector<double> near_q_cons;                 ///< `N_near` conserved net charges `q_b^cons`
  std::vector<double> near_mu_cons;                ///< Optional `N_near * 3` conserved atomic dipoles `mu_b^cons`
  std::vector<int> near_species_idx;               ///< Optional `N_near` species index into `u_sr_table` (`-1` = none)

  int u_sr_n_species = 0;
  int u_sr_n_knots = 0;
  std::vector<double> u_sr_r_cut;                  ///< `N_species` core spline cutoff radii `R_core` in Bohr
  std::vector<double> u_sr_table;                  ///< `N_species * N_knots` uniform knot values on `[0, R_core]`
  std::vector<double> u_sr_table_beta;             ///< Optional `N_species * N_knots` beta core spline table

  std::array<int, 3> macro_grid_shape{0, 0, 0};    ///< `(Mx, My, Mz)` outer macro-grid shape (`0` = disabled)
  std::array<double, 3> macro_origin{0.0, 0.0, 0.0};
  std::array<double, 3> macro_spacings{1.0, 1.0, 1.0};
  std::vector<double> macro_v_3d;                  ///< `Mx * My * Mz` outer far-environment grid

  // --- 3. Tier 2-B: Mutual Thole Polarizable Embedding + Casimir-Polder Fluctuation ---
  std::vector<double> pol_coords;                  ///< `N_pol * 3` polarizable site coords in Bohr
  std::vector<double> pol_alpha;                   ///< `N_pol` isotropic polarizabilities `alpha_b` (Bohr^3)
  std::vector<double> pol_mu_induced_mean;         ///< `N_pol * 3` pre-solved mutual Thole induced dipoles
  std::vector<double> pol_E_mean;                  ///< `N_pol * 3` mean active electric field `<E_A(R_b)>`
  std::vector<double> pol_r_atoms_A;               ///< Optional `N_atoms_A * 3` active nuclear coords in Bohr
  std::vector<double> pol_z_atoms_A;               ///< Optional `N_atoms_A` active nuclear charges `Z_a`
  double pol_thole_a = 2.10;                       ///< Tang-Toennies `n=2` short-range field damping width (Bohr^-1)
  double pol_cp_factor = 0.0;                      ///< Casimir-Polder factor `eta_AB = Omega_B / (Omega_A + Omega_B)`
  double pol_self_energy = 0.0;                    ///< Polarization self-energy `+1/2 dE_mean^T mu_ind` (+ ref offset)

  bool enabled() const noexcept {
    return smooth_enabled || !v_emb_3d.empty() || !bspline_coeffs_3d.empty() ||
           grid_shape[0] > 0 || grid_shape[1] > 0 || grid_shape[2] > 0 ||
           !pol_alpha.empty();
  }

  bool has_spin_potential() const noexcept {
    return !v_emb_beta_3d.empty() || !bspline_coeffs_beta_3d.empty() || !u_sr_table_beta.empty();
  }

  bool has_polarizable() const noexcept { return !pol_alpha.empty(); }

  bool has_macro_grid() const noexcept { return !macro_v_3d.empty(); }

  std::size_t num_atoms_B() const noexcept { return q_eff_B.size(); }
  std::size_t num_near_atoms_B() const noexcept { return near_Z_B.size(); }
  std::size_t num_pol_sites() const noexcept { return pol_alpha.size(); }

  void validate() const;
};

/// Evaluate Tang-Toennies `n=2` damped electric-field kernel `d * f_damp(a * |d|) / |d|^3`
/// where `f_damp(u) = 1 - exp(-u) * (1 + u + 0.5 * u^2)`, smooth to machine precision as `|d| -> 0`.
void eval_damped_field_kernel(const double d[3], double a_damp, double f_out[3]) noexcept;

/// CPU C++17 evaluator for Legacy, Smooth (`erf+Dip+u_sr` + 64-tap `C^2` B-spline + Macro-Grid),
/// Spin-Polarized (`alpha, beta`), and Mutual Polarizable + Casimir-Polder FDE potentials.
class FDEEvaluator {
 public:
  FDEEvaluator() = default;
  explicit FDEEvaluator(FDEPotentialSpec spec);
  FDEEvaluator(FDEPotentialSpec spec, const SystemSpec& sys_A);

  bool active() const noexcept { return active_; }
  const FDEPotentialSpec& spec() const noexcept { return spec_; }
  double const_energy() const noexcept { return active_ ? spec_.const_energy : 0.0; }
  const std::array<double, 3>& inv_spacings() const noexcept { return inv_spacings_; }
  const std::array<double, 3>& upper_idx() const noexcept { return upper_idx_; }
  std::size_t stride_x() const noexcept { return stride_x_; }
  std::size_t stride_y() const noexcept { return stride_y_; }
  const std::vector<double>& pol_E_nuc() const noexcept { return pol_E_nuc_; }
  const std::vector<double>& u_sr_padded_alpha() const noexcept { return u_sr_padded_alpha_; }
  const std::vector<double>& u_sr_padded_beta() const noexcept { return u_sr_padded_beta_; }
  const std::vector<double>& u_sr_inv_dr() const noexcept { return u_sr_inv_dr_; }
  const std::vector<int>& resolved_species_idx() const noexcept { return resolved_species_idx_; }

  /// Evaluate single-electron local embedding potential `v_emb^sigma(r)` at `r[0..2]`
  /// (`spin_channel == 0` for alpha, `spin_channel == 1` for beta; excludes `const_energy` & polarizable).
  double eval_point(const double r[3], int spin_channel = 0) const noexcept;

  /// Evaluate walker-level Mutual Polarizable + Casimir-Polder energy contribution (`0.0` if `!has_polarizable()`).
  double eval_polarizable_walker(core::ConstMatrixView R) const noexcept;

  /// Evaluate `sum_{i=1}^{N_A} v_emb^{sigma_i}(r_i) + V_pol_CP(R)` WITHOUT `const_energy`.
  double eval_electrons_only(core::ConstMatrixView R, int n_alpha_override = -1) const noexcept;

  /// Evaluate `sum_{i=1}^{N_A} v_emb^{sigma_i}(r_i) + V_pol_CP(R) + const_energy` for `LocalEnergyEvaluator`.
  double eval_total(core::ConstMatrixView R, int n_alpha_override = -1) const noexcept {
    if (!active_) return 0.0;
    return eval_electrons_only(R, n_alpha_override) + spec_.const_energy;
  }

  /// Batch evaluation over `B = positions_b_x_d.rows()` walkers (`cols == 3 * N_A`).
  void eval_batch(core::ConstMatrixView positions_b_x_d,
                  double* v_out,
                  bool include_const_energy = false,
                  int num_threads = 0,
                  int n_alpha_override = -1) const;

 private:
  void init_internal(const SystemSpec* sys_A);
  double eval_point_smooth(const double r[3], int spin_channel) const noexcept;

  FDEPotentialSpec spec_{};
  bool active_ = false;
  bool has_grid_ = false;
  int default_n_alpha_ = -1;

  std::array<double, 3> inv_spacings_{1.0, 1.0, 1.0};
  std::array<double, 3> upper_idx_{0.0, 0.0, 0.0};
  std::array<double, 3> inv_taper_cells_{0.0, 0.0, 0.0};
  std::size_t stride_x_ = 0;
  std::size_t stride_y_ = 0;

  // Pre-padded Catmull-Rom radial core splines `[u_sr_n_species, u_sr_n_knots + 3]`:
  int u_sr_pad_cols_ = 0;
  std::vector<double> u_sr_inv_dr_;
  std::vector<double> u_sr_padded_alpha_;
  std::vector<double> u_sr_padded_beta_;
  std::vector<int> resolved_species_idx_;

  // Macro-grid strides & inverse spacings:
  std::array<double, 3> macro_inv_spacings_{1.0, 1.0, 1.0};
  std::size_t macro_stride_x_ = 0;
  std::size_t macro_stride_y_ = 0;

  // Precomputed nuclear electric field `E_nuc(R_b)` (`[N_pol * 3]`):
  std::vector<double> pol_E_nuc_;
};

}  // namespace ferminet::ham
