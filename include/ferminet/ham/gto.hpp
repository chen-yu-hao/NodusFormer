#pragma once

#include <array>
#include <cstddef>
#include <string>
#include <vector>

#include "ferminet/core/arena.hpp"
#include "ferminet/core/tensor.hpp"
#include "ferminet/system.hpp"

namespace ferminet::ham {

/// Contracted Gaussian-Type Orbital (cGTO) shell on a single atomic center.
/// Supports general contractions (`n_prim` primitives -> `n_ctr` contracted radial functions)
/// up to angular momentum `l <= 6` (s, p, d, f, g, h, i) in either spherical (`2l + 1`) or
/// Cartesian (`(l + 1)(l + 2)/2`) basis, matching `pyscf.gto` and `ferminet/utils/gto.py` to 1e-15!
struct GTOShell {
  std::size_t atom_idx = 0;
  std::array<double, 3> center{0.0, 0.0, 0.0};
  int l = 0;
  std::size_t n_prim = 0;
  std::size_t n_ctr = 0;
  std::vector<double> exponents;     ///< `[n_prim]` Gaussian exponents `alpha_p > 0`
  std::vector<double> norm_coeffs;   ///< `[n_prim * n_ctr]` row-major FULLY normalized coefficients
};

/// Exact PySCF radial Gaussian integral `\int_0^\infty r^n \exp(-\alpha r^2) dr`.
double gaussian_radial_integral(int n, double alpha) noexcept;

/// Exact PySCF primitive normalization factor `gto_norm(l, alpha)`.
double gto_primitive_norm(int l, double alpha) noexcept;

/// Normalize raw unnormalized contraction coefficients `raw_coeffs` (`[n_prim, n_ctr]` row-major)
/// identically to `pyscf.gto.mole.make_bas_env` + libcint angular `s,p` prefactor.
std::vector<double> normalize_gto_contraction(int l,
                                              const std::vector<double>& exponents,
                                              const std::vector<double>& raw_coeffs,
                                              std::size_t n_ctr);

/// Atomic Orbital (AO) basis set evaluator with analytical 1st and full 2nd derivatives (Hessian).
/// Completely free of spherical polar coordinate singularities at `r = 0` or `x = y = 0`.
class AOBasis {
 public:
  explicit AOBasis(bool cartesian = false);

  AOBasis(std::vector<GTOShell> shells,
          bool cartesian = false,
          const LatticeSpec& pbc = LatticeSpec{});

  /// Build built-in STO-3G basis for any molecule/crystal composed of `Z = 1 .. 36` (`H .. Kr`).
  static AOBasis sto3g(const SystemSpec& sys, bool cartesian = false);

  /// Add a shell from raw unnormalized `(exponents, raw_coeffs)` (applies `normalize_gto_contraction`).
  static GTOShell make_shell_from_raw(std::size_t atom_idx,
                                      const std::array<double, 3>& center,
                                      int l,
                                      const std::vector<double>& exponents,
                                      const std::vector<double>& raw_coeffs,
                                      std::size_t n_ctr = 1);

  /// Add a shell whose coefficients were already normalized via `pyscf.gto.mole.make_bas_env`
  /// (`ferminet.utils.gto.normalize_primitive_weights` output: needs only s/p angular `1/sqrt(4pi)`).
  static GTOShell make_shell_from_bas_env(std::size_t atom_idx,
                                          const std::array<double, 3>& center,
                                          int l,
                                          const std::vector<double>& exponents,
                                          const std::vector<double>& bas_env_coeffs,
                                          std::size_t n_ctr = 1);

  /// Append a PySCF GTO shell in-place.
  /// `coeff_mode`:
  ///   - `"bas_env"` (default): `coeffs` (`[n_prim, n_ctr]` row-major) comes from PySCF
  ///     `mol._env[ptr_coeff : ptr_coeff + nprim * nctr].reshape(nctr, nprim).T`
  ///     (already scaled by `gto_norm` and contraction self-overlap; C++ multiplies by
  ///     `1/sqrt(4*pi)` for `l=0`, `sqrt(3/(4*pi))` for `l=1`, `1.0` for `l>=2`).
  ///   - `"raw"`: `coeffs` comes from `mol.bas_ctr_coeff(ib)` or unnormalized raw basis weights
  ///     (C++ applies `normalize_gto_contraction`).
  ///   - `"norm"`: `coeffs` is already fully normalized (`bas_env * angular_sp_prefactor(l)`).
  void add_pyscf_shell(const std::array<double, 3>& center_bohr,
                       int l,
                       const std::vector<double>& exponents,
                       const std::vector<double>& coeffs,
                       std::size_t n_ctr = 1,
                       bool cartesian = false,
                       const std::string& coeff_mode = "bas_env",
                       std::size_t atom_idx = 0);

  std::size_t num_ao() const noexcept { return num_ao_; }
  std::size_t num_shells() const noexcept { return shells_.size(); }
  bool is_cartesian() const noexcept { return cartesian_; }
  const std::vector<GTOShell>& shells() const noexcept { return shells_; }

  /// Evaluate `[num_ao()]` AO values at a single 3D point `r[0..2]`.
  void eval_ao(const double r[3], double* ao_out) const noexcept;

  /// Evaluate `[N_pts, num_ao()]` AO values across `N_pts = R.rows()` 3D points (`R.cols() == 3`).
  void eval_ao_batch(core::ConstMatrixView R, core::MatrixView<double> ao_out) const noexcept;

  /// Evaluate AO value `[num_ao]`, gradient `[3, num_ao]`, and all 6 symmetric Hessian components
  /// `[6, num_ao]` ordered `(xx, xy, xz, yy, yz, zz)` at a single 3D point `r[0..2]`.
  /// Enables both Euclidean Laplacian (`xx + yy + zz`) and general 3x3 metric `Tr(M H)` in one pass!
  void eval_ao_hess(const double r[3],
                    double* ao_val_out,
                    core::MatrixView<double> ao_grad_3_x_nao,
                    core::MatrixView<double> ao_hess_6_x_nao) const noexcept;

 private:
  std::vector<GTOShell> shells_;
  std::vector<std::size_t> shell_ao_offsets_;
  std::size_t num_ao_ = 0;
  bool cartesian_ = false;
  LatticeSpec pbc_{};
  std::vector<std::array<double, 3>> pbc_shifts_;
};

}  // namespace ferminet::ham
