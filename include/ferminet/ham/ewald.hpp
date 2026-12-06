#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <vector>

#include "ferminet/core/arena.hpp"
#include "ferminet/core/tensor.hpp"
#include "ferminet/system.hpp"

namespace ferminet::ham {

/// Exact 3D Lenstra-Lenstra-Lovasz (LLL) lattice basis reduction (`delta in (0.25, 1.0)`).
/// `A` is row-major `3 x 3` whose COLUMNS are primitive lattice vectors `a_0, a_1, a_2`.
/// Outputs `A_lll = A * U` with unimodular integer `U in SL(3, Z)` (`det(U) == +1`).
/// Also computes `inv_A_lll = A_lll^{-1}` (`3 x 3` row-major) if non-null.
void lll_reduce_basis(const double A[9],
                      double A_lll[9],
                      std::int64_t U_out[9] = nullptr,
                      double inv_A_lll[9] = nullptr,
                      double delta = 0.75);

/// Exact 2D Lagrange/Gauss-LLL basis reduction (`A` row-major `2 x 2`, columns = lattice vectors).
void lll_reduce_basis_2d(const double A[4],
                         double A_lll[4],
                         std::int64_t U_out[4] = nullptr,
                         double delta = 0.75);

/// Wrap a 3D displacement vector `d` into the centered LLL fundamental cell `[-0.5, 0.5)^3`:
/// `s = inv_A_lll * d`, `n_i = std::nearbyint(s_i)` (ties-to-even matching `jnp.rint`),
/// `d_wrapped = d - A_lll * n`.
inline std::array<double, 3> reduce_to_centered_cell(const double d[3],
                                                     const double A_lll[9],
                                                     const double inv_A_lll[9]) noexcept {
  const double s0 = inv_A_lll[0] * d[0] + inv_A_lll[1] * d[1] + inv_A_lll[2] * d[2];
  const double s1 = inv_A_lll[3] * d[0] + inv_A_lll[4] * d[1] + inv_A_lll[5] * d[2];
  const double s2 = inv_A_lll[6] * d[0] + inv_A_lll[7] * d[1] + inv_A_lll[8] * d[2];
  const double n0 = std::nearbyint(s0);
  const double n1 = std::nearbyint(s1);
  const double n2 = std::nearbyint(s2);
  return {
      d[0] - (A_lll[0] * n0 + A_lll[1] * n1 + A_lll[2] * n2),
      d[1] - (A_lll[3] * n0 + A_lll[4] * n1 + A_lll[5] * n2),
      d[2] - (A_lll[6] * n0 + A_lll[7] * n1 + A_lll[8] * n2),
  };
}

/// Enumerate all Bravais lattice shift vectors `T = A_lll * n` whose shifted fundamental cell
/// `T + A_lll * [-0.5, 0.5]^3` intersects the ball of radius `r_cut` (exact closed-form 3D Box-QP
/// distance lower bound, zero missed images even for arbitrary triclinic shear!).
/// Returned shifts are sorted by ascending `||T||_2`.
std::vector<std::array<double, 3>> compute_pbc_lattice_shifts(const double A[9],
                                                              double r_cut,
                                                              bool include_origin = true);

/// Enumerate canonical nonzero reciprocal lattice vectors `G = B^T * m` (`||G||_2 <= g_cut`),
/// where `B = 2 * pi * A^{-1}`. When `half_space == true`, keeps strictly one vector from each
/// `{+G, -G}` antipodal pair (`m_0 > 0`, or `m_0 == 0 && m_1 > 0`, or `m_0 == 0 && m_1 == 0 && m_2 > 0`).
std::vector<std::array<double, 3>> compute_pbc_reciprocal_vectors(const double A[9],
                                                                  double g_cut,
                                                                  bool half_space = true);

struct EwaldOptions {
  double rec_cut_factor = 14.0;   ///< Reciprocal cutoff `g_cut = rec_cut_factor * gamma`
  double real_cut_factor = 6.0;   ///< Real-space cutoff `r_cut = real_cut_factor / gamma`
  double gamma_override = 0.0;    ///< If `> 0`, overrides N-aware optimal `gamma`
  bool include_background = true; ///< Include `-pi / (2 * Omega * gamma^2) * Q^2` neutralizing background
};

struct EwaldBreakdown {
  double v_ii = 0.0;
  double v_ei = 0.0;
  double v_ee = 0.0;
  double v_total = 0.0;
};

/// Callback hook allowing cancellation-free PBC Ewald fusion with short-range core potentials
/// (`LocalECPTable`, `PHTable`, `GenErfLocalTable`) on atom subset `atom_indices`:
///   - `eval_common(atom_local_idx, r, r2, gamma)` replaces `-Z_I * erfc(gamma * r) / r` on shifts in `S_ew cap S_loc`
///   - `eval_local_only(atom_local_idx, r, r2)` evaluates residual short-range potential on shifts in `S_loc \ S_ew`
struct CoreLocalEwaldHook {
  std::vector<std::size_t> atom_indices;
  double r_cut_max = 0.0;
  std::function<double(std::size_t, double, double, double)> eval_common;
  std::function<double(std::size_t, double, double)> eval_local_only;
};

/// High-performance 3D PBC Ewald Coulomb evaluator (`O(N_e * M_half)` structure factor via MKL GEMM + sincos).
class EwaldEvaluator {
 public:
  EwaldEvaluator() = default;

  EwaldEvaluator(const SystemSpec& sys,
                 const EwaldOptions& opts = {},
                 std::vector<CoreLocalEwaldHook> core_hooks = {});

  bool enabled() const noexcept { return enabled_; }
  double gamma() const noexcept { return gamma_; }
  double volume() const noexcept { return volume_; }
  double constant_offset() const noexcept { return const_total_; }
  double v_ii() const noexcept { return v_ii_; }
  std::size_t num_real_shifts() const noexcept { return ew_shifts_.size(); }
  std::size_t num_half_g() const noexcept { return num_g_; }

  const double* lll_lattice() const noexcept { return A_lll_.data(); }
  const double* inv_lll_lattice() const noexcept { return inv_A_lll_.data(); }

  /// Evaluate total Ewald potential (and `v_ii, v_ei, v_ee` breakdown) for walker `[N_e, 3]`.
  EwaldBreakdown eval(core::ConstMatrixView R, core::Arena& arena) const;

 private:
  struct DisjointHookPlan {
    CoreLocalEwaldHook hook;
    std::vector<std::array<double, 3>> common_shifts;
    std::vector<std::array<double, 3>> ew_only_shifts;
    std::vector<std::array<double, 3>> loc_only_shifts;
  };

  bool enabled_ = false;
  SystemSpec sys_{};
  EwaldOptions opts_{};
  double volume_ = 0.0;
  double gamma_ = 0.0;
  double r_cut_ = 0.0;
  double g_cut_ = 0.0;

  std::array<double, 9> A_lll_{};
  std::array<double, 9> inv_A_lll_{};

  std::vector<std::array<double, 3>> ew_shifts_;          ///< Full `S_ew` including `(0,0,0)` at index 0
  std::vector<std::array<double, 3>> ew_nonzero_shifts_;  ///< `S_ew \ {0}` for self-image pairs

  std::size_t num_g_ = 0;
  core::Tensor<double> g_vecs_;      ///< `[num_g_, 3]` half-space reciprocal vectors
  std::vector<double> g_weights_;    ///< `[num_g_]` `8*pi / (Omega * G^2) * exp(-G^2 / (4*gamma^2))`
  std::vector<double> s_ion_re_;     ///< `[num_g_]` `sum_I Z_I cos(G . R_I)`
  std::vector<double> s_ion_im_;     ///< `[num_g_]` `sum_I Z_I sin(G . R_I)`

  std::vector<bool> atom_handled_by_hook_;
  std::vector<DisjointHookPlan> hook_plans_;

  double v_ii_ = 0.0;
  double v_ei_const_ = 0.0;
  double v_ee_const_ = 0.0;
  double const_total_ = 0.0;
};

}  // namespace ferminet::ham
