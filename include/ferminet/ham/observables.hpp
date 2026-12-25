#pragma once

#include <array>
#include <cstddef>

#include "ferminet/core/arena.hpp"
#include "ferminet/core/tensor.hpp"
#include "ferminet/system.hpp"
#include "ferminet/wavefunction.hpp"

namespace ferminet::ham {

/// Evaluate single-walker spin-squared `<S^2>` local estimator (Wang et al., JCP 102, 3477 (1995)):
///   `S^2_loc(R) = M_s * (M_s + 1) + N_beta - sum_{i in alpha} sum_{j in beta} Psi(R_{i <-> j}) / Psi(R)`
/// where `N_alpha >= N_beta` (`M_s = (N_alpha - N_beta) / 2`).
double eval_s2_local(const Wavefunction& wf,
                     core::ConstMatrixView R,
                     core::Arena& arena,
                     const PsiVal* denom_psi = nullptr);

/// Evaluate multi-state `S x S` `<S^2>` matrix `S2_mat = Psi_mat^{-1} * (S^2 Psi)_mat`
/// matching `ferminet/observables.py::make_s2(..., states=S)`.
/// Writes the real part into `s2_s_x_s_out` and, when non-null, the imaginary part into `imag_out`.
void eval_s2_matrix(const Wavefunction& wf,
                    core::ConstMatrixView R_states,
                    core::Arena& arena,
                    core::Tensor<double>& s2_s_x_s_out,
                    core::Tensor<double>* imag_out = nullptr);

/// Evaluate raw electronic position sum `sum_{i=0}^{N_e-1} r_i` (`ferminet/observables.py::make_dipole`).
std::array<double, 3> eval_electronic_position_sum(core::ConstMatrixView R) noexcept;

/// Evaluate physical molecular electric dipole moment `sum_I Z_I R_I - sum_i r_i` (in atomic units `e * a_0`).
std::array<double, 3> eval_molecular_dipole(const SystemSpec& sys, core::ConstMatrixView R) noexcept;

/// Evaluate multi-state `S x S x 3` electronic dipole matrix `Psi_mat^{-1} * D_d * Psi_mat`
/// matching `ferminet/observables.py::make_dipole(..., states=S)`.
/// Writes the real part into `dipole_s_x_s_x_3_out` and, when non-null, the imaginary part into `imag_out`.
void eval_dipole_matrix(const Wavefunction& wf,
                        core::ConstMatrixView R_states,
                        core::Arena& arena,
                        core::Tensor<double>& dipole_s_x_s_x_3_out,
                        core::Tensor<double>* imag_out = nullptr);

/// Evaluate bare OBC Hellmann-Feynman nuclear forces `F_I = -dV/dR_I` (`[N_atoms, 3]`) for walker `R`.
void eval_hellmann_feynman_forces_obc(const SystemSpec& sys,
                                      core::ConstMatrixView R,
                                      core::MatrixView<double> forces_na_x_3_out) noexcept;

/// Virial ratio `-<V> / <T>` (`== 2.0` at exact stationary all-electron equilibrium).
inline double eval_virial_ratio(double mean_kinetic, double mean_potential) noexcept {
  return (mean_kinetic != 0.0) ? (-mean_potential / mean_kinetic) : 0.0;
}

}  // namespace ferminet::ham
