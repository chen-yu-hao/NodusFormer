#pragma once

#include <array>
#include <complex>
#include <cstddef>
#include <string>
#include <vector>

#include "ferminet/core/arena.hpp"
#include "ferminet/core/tensor.hpp"
#include "ferminet/ham/ewald.hpp"
#include "ferminet/system.hpp"
#include "ferminet/wavefunction.hpp"

namespace ferminet::ham {

/// Decoded radial curve data for one Ne-core (`N_core = 10`) Pseudo-Hamiltonian element
/// (`Cl, Co, Cr, Cu, Fe, Mn, Ni, P, S, Zn`, `dr = 0.001` Bohr, matching `ferminet/pseudo_hamiltonian.py`).
struct PHElementData {
  std::string symbol;
  int z_val = 0;
  int core_electrons = 10;
  double dr = 0.001;
  double r_cut_loc = 0.0;
  double r_cut_l2 = 0.0;
  std::vector<double> v_loc;  ///< `[nk]` smooth `tilde_v_loc(r)` (includes `-z_val / r`, finite at `r=0`)
  std::vector<double> v_l2;   ///< `[nk]` smooth `v_{L^2}(r)` (finite even function at `r=0`)
};

/// Return true if `symbol` is one of the 10 supported Ne-core PH elements.
bool is_supported_ph_element(const std::string& symbol) noexcept;

/// Decode and return cached `PHElementData` for `symbol`. Throws `std::invalid_argument` if unsupported.
const PHElementData& load_ph_element_data(const std::string& symbol);

/// Exact `3 x 3` lower-triangular Cholesky factorization `M = L * L^T` (`L` row-major `[9]`)
/// plus forward substitution `L * u = b` (`u` `[3]`).
void cholesky_3x3_and_solve(const double M[9],
                            const double b[3],
                            double L_out[9],
                            double u_out[3]) noexcept;

/// Recover Euclidean gradient `g = L^{-T} * g_tilde` (`[N_e * 3]`) from Cholesky-transformed
/// `g_tilde = L^T * g` returned by `Wavefunction::eval_jet(..., metric_chol_LT)`.
void recover_euclidean_grad_from_chol(std::size_t n_elec,
                                      const double* metric_chol_LT,
                                      const double* g_tilde_in,
                                      double* g_euclid_out) noexcept;

/// Compute single-pass position-dependent-mass kinetic energy `(-nabla . (M nabla Psi)) / Psi`
/// from `JetEvalResult` + `g_tilde_re`, optional `g_tilde_im`, and `u_vec` (`L_i u_i = b_i`).
std::complex<double> compute_metric_kinetic_from_jet(std::size_t n_elec,
                                                     const JetEvalResult& jet_res,
                                                     const double* g_tilde_re,
                                                     const double* g_tilde_im,
                                                     const double* u_vec) noexcept;

/// Tabulated Ne-core Pseudo-Hamiltonian (`PHTable`) evaluator with `O(1)` Catmull-Rom cubic splines,
/// supporting both OBC and LLL Box-QP PBC (mass tensor, divergence drift, and fused Ewald local potential).
class PHTable {
 public:
  PHTable() = default;

  /// Construct `PHTable` for the subset of atoms `ph_atom_indices` in `sys`.
  PHTable(const SystemSpec& sys, const std::vector<std::size_t>& ph_atom_indices);

  bool active() const noexcept { return !atom_indices_.empty(); }
  double dr() const noexcept { return dr_; }
  std::size_t n_grid() const noexcept { return n_grid_; }
  double r_cut_loc_max() const noexcept { return r_cut_loc_max_; }
  double r_cut_l2_max() const noexcept { return r_cut_l2_max_; }
  const std::vector<std::size_t>& atom_indices() const noexcept { return atom_indices_; }

  /// Evaluate smooth `tilde_v_loc(r)` for local PH atom index `ph_i` (`0 .. atom_indices().size()-1`).
  double eval_v_loc_single(std::size_t ph_i, double r) const noexcept;

  /// Evaluate smooth `v_{L^2}(r)` for local PH atom index `ph_i` (`0` for `r >= r_cut_l2`).
  double eval_v_l2_single(std::size_t ph_i, double r) const noexcept;

  /// Evaluate OBC local PH energy `sum_{e, a in PH} tilde_v_loc(r_{ea})` (replaces `-Z_a / r_{ea}`).
  double eval_local_obc(core::ConstMatrixView R) const noexcept;

  /// Accumulate PH angular mass perturbation `Delta M_i` (`[N_e, 9]` row-major) and divergence drift
  /// `b_i = -div(M_i)` (`[N_e, 3]`) ON TOP OF existing `mass_ne_x_9` and `drift_ne_x_3`!
  void accumulate_mass_and_drift(core::ConstMatrixView R,
                                 double* mass_ne_x_9,
                                 double* drift_ne_x_3) const noexcept;

  /// Build `CoreLocalEwaldHook` for cancellation-free PBC Ewald + PH local fusion!
  CoreLocalEwaldHook make_ewald_hook() const;

 private:
  SystemSpec sys_{};
  std::vector<std::size_t> atom_indices_;
  std::vector<std::size_t> species_ids_;
  std::vector<double> z_val_per_atom_;
  std::vector<double> r_cut_loc_per_atom_;
  std::vector<double> r_cut_l2_per_atom_;

  double dr_ = 0.001;
  std::size_t n_grid_ = 1;
  double r_cut_loc_max_ = 0.0;
  double r_cut_l2_max_ = 0.0;
  core::Tensor<double> v_loc_padded_;  ///< `[N_sp, n_grid_ + 3]` with even ghost at `[0]`
  core::Tensor<double> v_l2_padded_;   ///< `[N_sp, n_grid_ + 3]` with even ghost at `[0]`

  bool pbc_enabled_ = false;
  std::array<double, 9> A_lll_{};
  std::array<double, 9> inv_A_lll_{};
  std::vector<std::array<double, 3>> pbc_shifts_l2_;
};

}  // namespace ferminet::ham
