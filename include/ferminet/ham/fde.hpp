#pragma once

#include <array>
#include <cstddef>
#include <vector>

#include "ferminet/core/tensor.hpp"

namespace ferminet::ham {

/// Frozen Density Embedding (FDE) potential specification (`ferminet/fde_jax.py`).
/// Stores a 3D uniform Cartesian grid `v_emb_3d` with `indexing="ij"` layout (`[Nx, Ny, Nz]`,
/// row-major stride `(Ny * Nz, Nz, 1)`), grid origin and spacings in Bohr, environment
/// subsystem-B nuclear positions and effective asymptotic charges, and an optional scalar
/// constant energy offset `const_energy` in Hartree.
struct FDEPotentialSpec {
  std::array<int, 3> grid_shape{0, 0, 0};          ///< `(Nx, Ny, Nz)`, each `>= 3` when enabled
  std::vector<double> v_emb_3d;                    ///< Flattened C-contiguous `Nx * Ny * Nz` (`indexing="ij"`)
  std::array<double, 3> box_origin{0.0, 0.0, 0.0}; ///< `(x0, y0, z0)` in Bohr
  std::array<double, 3> spacings{1.0, 1.0, 1.0};   ///< `(dx, dy, dz)` in Bohr (`> 0`)
  std::vector<double> r_atoms_B;                   ///< `N_B * 3` row-major environment coords in Bohr
  std::vector<double> q_eff_B;                     ///< `N_B` effective far-field charges in a.u.
  double const_energy = 0.0;                       ///< Subsystem-independent energy offset in Ha

  bool enabled() const noexcept {
    return !v_emb_3d.empty() || grid_shape[0] > 0 || grid_shape[1] > 0 || grid_shape[2] > 0;
  }

  std::size_t num_atoms_B() const noexcept { return q_eff_B.size(); }

  void validate() const;
};

/// CPU C++17 evaluator for the Frozen Density Embedding potential (`eval_v_emb_jax` parity).
/// Inside the interior grid box `[1, N_d - 2]` along all 3 axes, evaluates exact 8-corner
/// trilinear interpolation (`order=1`); outside, smoothly falls back to the multipole/point-charge
/// far-field asymptote `-sum_B q_eff_B / max(sqrt(|r - R_B|^2 + 1e-16), 1e-6)`.
class FDEEvaluator {
 public:
  FDEEvaluator() = default;
  explicit FDEEvaluator(FDEPotentialSpec spec);

  bool active() const noexcept { return active_; }
  const FDEPotentialSpec& spec() const noexcept { return spec_; }
  double const_energy() const noexcept { return active_ ? spec_.const_energy : 0.0; }
  const std::array<double, 3>& inv_spacings() const noexcept { return inv_spacings_; }
  const std::array<double, 3>& upper_idx() const noexcept { return upper_idx_; }
  std::size_t stride_x() const noexcept { return stride_x_; }
  std::size_t stride_y() const noexcept { return stride_y_; }

  /// Evaluate single-electron embedding potential `v_emb(r)` at `r[0..2]` (without `const_energy`).
  double eval_point(const double r[3]) const noexcept;

  /// Evaluate `sum_{i=1}^{N_A} v_emb(r_i)` for walker `R` (`[N_A, 3]` or flat `3 * N_A`)
  /// WITHOUT `const_energy` (exact parity with `ferminet/fde_jax.py:eval_v_emb_jax`).
  double eval_electrons_only(core::ConstMatrixView R) const noexcept;

  /// Evaluate `sum_{i=1}^{N_A} v_emb(r_i) + const_energy` for `LocalEnergyEvaluator`.
  double eval_total(core::ConstMatrixView R) const noexcept {
    if (!active_) return 0.0;
    return eval_electrons_only(R) + spec_.const_energy;
  }

  /// Batch evaluation over `B = positions_b_x_d.rows()` walkers (`cols == 3 * N_A`).
  void eval_batch(core::ConstMatrixView positions_b_x_d,
                  double* v_out,
                  bool include_const_energy = false,
                  int num_threads = 0) const;

 private:
  FDEPotentialSpec spec_{};
  bool active_ = false;
  std::array<double, 3> inv_spacings_{1.0, 1.0, 1.0};
  std::array<double, 3> upper_idx_{0.0, 0.0, 0.0};
  std::size_t stride_x_ = 0;
  std::size_t stride_y_ = 0;
};

}  // namespace ferminet::ham
