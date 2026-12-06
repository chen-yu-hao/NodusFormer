#pragma once

#include <array>
#include <cmath>
#include <cstddef>
#include <string>
#include <vector>

#include "ferminet/core/tensor.hpp"

namespace ferminet {

/// Single atomic center in Hartree atomic units (coordinates in Bohr).
struct Atom {
  std::string symbol;
  int atomic_number = 0;                       ///< Full nuclear atomic number `Z`
  double charge = 0.0;                         ///< Effective valence nuclear charge `Z_eff = Z - N_core`
  std::array<double, 3> coords{0.0, 0.0, 0.0}; ///< Cartesian coordinates in Bohr
  int core_electrons = 0;                      ///< Stripped ECP / PH core electrons (`0` for all-electron)

  Atom() = default;

  Atom(std::string sym,
       int z,
       std::array<double, 3> pos_bohr,
       double z_eff = -1.0,
       int n_core = 0)
      : symbol(std::move(sym)),
        atomic_number(z),
        charge(z_eff >= 0.0 ? z_eff : static_cast<double>(z - n_core)),
        coords(pos_bohr),
        core_electrons(n_core) {}
};

/// Periodic Boundary Condition (PBC) simulation cell specification (3D Hartree atomic units).
/// Convention (matching `ferminet/pbc/ewald.py`):
///   - `lattice` (`A`, row-major 3x3): columns `a_0, a_1, a_2` are primitive real-space lattice vectors,
///     so real-space shift for integer `n` is `L_n = A * n`.
///   - `inv_lattice` (`A^{-1}`, row-major 3x3): maps Cartesian `x` to fractional `s = A^{-1} * x`.
///   - `rec_lattice` (`B = 2 * pi * A^{-1}`, row-major 3x3): rows are reciprocal lattice vectors,
///     so reciprocal vector for integer `m` is `G_m = B^T * m`.
struct LatticeSpec {
  bool enabled = false;
  std::array<double, 9> lattice{1.0, 0.0, 0.0,
                                0.0, 1.0, 0.0,
                                0.0, 0.0, 1.0};
  std::array<double, 9> rec_lattice{0.0, 0.0, 0.0,
                                    0.0, 0.0, 0.0,
                                    0.0, 0.0, 0.0};
  std::array<double, 9> inv_lattice{1.0, 0.0, 0.0,
                                    0.0, 1.0, 0.0,
                                    0.0, 0.0, 1.0};
  double volume = 0.0;

  /// Populate `lattice`, `inv_lattice`, `rec_lattice = 2*pi*A^{-1}`, and `volume = |det(A)|`
  /// from a row-major 3x3 lattice matrix `A`.
  static LatticeSpec from_lattice(const double A[9]) noexcept {
    constexpr double kTwoPi = 6.283185307179586476925286766559;
    LatticeSpec spec;
    spec.enabled = true;
    for (int i = 0; i < 9; ++i) {
      spec.lattice[i] = A[i];
    }

    const double c00 =  (A[4] * A[8] - A[5] * A[7]);
    const double c01 = -(A[3] * A[8] - A[5] * A[6]);
    const double c02 =  (A[3] * A[7] - A[4] * A[6]);
    const double c10 = -(A[1] * A[8] - A[2] * A[7]);
    const double c11 =  (A[0] * A[8] - A[2] * A[6]);
    const double c12 = -(A[0] * A[7] - A[1] * A[6]);
    const double c20 =  (A[1] * A[5] - A[2] * A[4]);
    const double c21 = -(A[0] * A[5] - A[2] * A[3]);
    const double c22 =  (A[0] * A[4] - A[1] * A[3]);

    const double det = A[0] * c00 + A[1] * c01 + A[2] * c02;
    spec.volume = std::abs(det);
    if (spec.volume > 0.0) {
      const double inv_det = 1.0 / det;
      // Transpose of cofactor matrix * (1 / det):
      spec.inv_lattice = {
          c00 * inv_det, c10 * inv_det, c20 * inv_det,
          c01 * inv_det, c11 * inv_det, c21 * inv_det,
          c02 * inv_det, c12 * inv_det, c22 * inv_det};
      for (int i = 0; i < 9; ++i) {
        spec.rec_lattice[i] = kTwoPi * spec.inv_lattice[i];
      }
    }
    return spec;
  }
};

/// Physical system specification shared across Wavefunction, Hamiltonian, Samplers, and Optimizers.
struct SystemSpec {
  std::vector<Atom> atoms;
  std::array<int, 2> nspins{0, 0};  ///< `{n_alpha, n_beta}`
  LatticeSpec pbc{};
  int ndim = 3;

  std::size_t n_alpha() const noexcept { return static_cast<std::size_t>(nspins[0]); }
  std::size_t n_beta() const noexcept { return static_cast<std::size_t>(nspins[1]); }

  std::size_t num_electrons() const noexcept {
    return static_cast<std::size_t>(nspins[0] + nspins[1]);
  }

  std::size_t coord_dim() const noexcept {
    return static_cast<std::size_t>(ndim) * num_electrons();
  }

  std::size_t num_atoms() const noexcept {
    return atoms.size();
  }

  /// Active spin channels (`1` if `n_beta == 0` or `n_alpha == 0`, `2` if both `> 0`).
  std::size_t num_active_spin_channels() const noexcept {
    return static_cast<std::size_t>((nspins[0] > 0 ? 1 : 0) + (nspins[1] > 0 ? 1 : 0));
  }

  /// Canonical spin vector (`+1` for `0 .. n_alpha-1`, `-1` for `n_alpha .. N_e-1`).
  std::vector<double> canonical_spins() const {
    std::vector<double> s(num_electrons(), 1.0);
    for (std::size_t i = n_alpha(); i < s.size(); ++i) {
      s[i] = -1.0;
    }
    return s;
  }

  /// Contiguous `[num_atoms(), 3]` matrix of nuclear coordinates in Bohr.
  core::Tensor<double> atom_coords_tensor() const {
    core::Tensor<double> out({atoms.size(), 3}, true);
    for (std::size_t a = 0; a < atoms.size(); ++a) {
      out(a, 0) = atoms[a].coords[0];
      out(a, 1) = atoms[a].coords[1];
      out(a, 2) = atoms[a].coords[2];
    }
    return out;
  }

  /// Vector of effective nuclear charges `Z_eff` (`length == num_atoms()`).
  std::vector<double> atom_charges() const {
    std::vector<double> q(atoms.size(), 0.0);
    for (std::size_t a = 0; a < atoms.size(); ++a) {
      q[a] = atoms[a].charge;
    }
    return q;
  }
};

}  // namespace ferminet
