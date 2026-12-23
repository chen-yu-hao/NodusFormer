#include "ferminet/ham/observables.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <complex>
#include <cstring>
#include <limits>

#include "ferminet/core/linalg.hpp"

namespace ferminet::ham {

namespace {

bool invert_complex_matrix(std::size_t n,
                           std::complex<double>* a_in_place,
                           std::complex<double>* inv_out) noexcept {
  for (std::size_t i = 0; i < n; ++i) {
    for (std::size_t j = 0; j < n; ++j) {
      inv_out[i * n + j] = (i == j) ? std::complex<double>(1.0, 0.0)
                                    : std::complex<double>(0.0, 0.0);
    }
  }
  for (std::size_t col = 0; col < n; ++col) {
    std::size_t piv = col;
    double best = std::abs(a_in_place[col * n + col]);
    for (std::size_t r = col + 1; r < n; ++r) {
      const double mag = std::abs(a_in_place[r * n + col]);
      if (mag > best) {
        best = mag;
        piv = r;
      }
    }
    if (!(best > 0.0) || !std::isfinite(best)) {
      return false;
    }
    if (piv != col) {
      for (std::size_t k = 0; k < n; ++k) {
        std::swap(a_in_place[col * n + k], a_in_place[piv * n + k]);
        std::swap(inv_out[col * n + k], inv_out[piv * n + k]);
      }
    }
    const std::complex<double> inv_diag =
        std::complex<double>(1.0, 0.0) / a_in_place[col * n + col];
    for (std::size_t k = 0; k < n; ++k) {
      a_in_place[col * n + k] *= inv_diag;
      inv_out[col * n + k] *= inv_diag;
    }
    for (std::size_t r = 0; r < n; ++r) {
      if (r == col) continue;
      const std::complex<double> fac = a_in_place[r * n + col];
      if (fac == std::complex<double>(0.0, 0.0)) continue;
      for (std::size_t k = 0; k < n; ++k) {
        a_in_place[r * n + k] -= fac * a_in_place[col * n + k];
        inv_out[r * n + k] -= fac * inv_out[col * n + k];
      }
    }
  }
  return true;
}

}  // namespace

double eval_s2_local(const Wavefunction& wf,
                     core::ConstMatrixView R,
                     core::Arena& arena,
                     const PsiVal* denom_psi) {
  const auto& sys = wf.system();
  const std::size_t n_up = static_cast<std::size_t>(sys.nspins[0]);
  const std::size_t n_dn = static_cast<std::size_t>(sys.nspins[1]);
  const std::size_t ne = n_up + n_dn;
  if (ne == 0) return 0.0;
  if (ne == 1) return 0.75;
  assert(R.size() == ne * 3);
  const core::ConstMatrixView R3(R.data(), ne, 3);

  const double na = static_cast<double>(std::max(n_up, n_dn));
  const double nb = static_cast<double>(std::min(n_up, n_dn));
  const double ms = 0.5 * (na - nb);
  double s2 = ms * (ms + 1.0) + nb;
  if (n_up == 0 || n_dn == 0) {
    return s2;  // Fully spin-polarized state has zero alpha-beta exchange pairs!
  }

  core::ArenaScope scope(arena);
  const PsiVal denom = (denom_psi != nullptr) ? *denom_psi : wf.eval_log_psi(R3, arena);
  const bool valid = wf.is_complex()
                         ? std::isfinite(denom.log_abs)
                         : (std::isfinite(denom.log_abs) && denom.sign_or_phase != 0.0);
  if (!valid) return s2;

  core::MatrixView<double> r_swap = core::make_arena_matrix<double>(arena, ne, 3, false);
  std::memcpy(r_swap.data(), R3.data(), ne * 3 * sizeof(double));

  for (std::size_t ia = 0; ia < n_up; ++ia) {
    for (std::size_t ib = n_up; ib < ne; ++ib) {
      std::memcpy(r_swap.row_ptr(ia), R3.row_ptr(ib), 3 * sizeof(double));
      std::memcpy(r_swap.row_ptr(ib), R3.row_ptr(ia), 3 * sizeof(double));

      const PsiVal num = wf.eval_log_psi(r_swap, arena);
      const PsiVal rat = PsiVal::ratio(num, denom);
      if (!wf.is_complex()) {
        if (rat.sign_or_phase != 0.0 && std::isfinite(rat.log_abs)) {
          s2 -= rat.sign_or_phase * std::exp(rat.log_abs);
        }
      } else if (std::isfinite(rat.log_abs)) {
        s2 -= std::exp(rat.log_abs) * std::cos(rat.sign_or_phase);
      }

      std::memcpy(r_swap.row_ptr(ib), R3.row_ptr(ib), 3 * sizeof(double));
    }
    std::memcpy(r_swap.row_ptr(ia), R3.row_ptr(ia), 3 * sizeof(double));
  }
  return s2;
}

void eval_s2_matrix(const Wavefunction& wf,
                    core::ConstMatrixView R_states,
                    core::Arena& arena,
                    core::Tensor<double>& s2_s_x_s_out,
                    core::Tensor<double>* imag_out) {
  const std::size_t S = wf.num_states();
  const auto& sys = wf.system();
  const std::size_t n_up = static_cast<std::size_t>(sys.nspins[0]);
  const std::size_t n_dn = static_cast<std::size_t>(sys.nspins[1]);
  const std::size_t ne = n_up + n_dn;
  const std::size_t D = 3 * ne;
  assert(R_states.size() == S * D);

  s2_s_x_s_out.resize({S, S}, true);
  if (imag_out != nullptr) {
    imag_out->resize({S, S}, true);
  }
  if (S == 0) return;
  if (ne == 1) {
    for (std::size_t s = 0; s < S; ++s) s2_s_x_s_out(s, s) = 0.75;
    return;
  }

  const double na = static_cast<double>(std::max(n_up, n_dn));
  const double nb = static_cast<double>(std::min(n_up, n_dn));
  const double ms = 0.5 * (na - nb);
  const double s2_diag = ms * (ms + 1.0) + nb;

  core::ArenaScope scope(arena);
  core::MatrixView<double> log_mat = core::make_arena_matrix<double>(arena, S, S, false);
  core::MatrixView<double> sgn_mat = core::make_arena_matrix<double>(arena, S, S, false);
  PsiVal* st_vals = arena.alloc<PsiVal>(S);

  double l_max = -std::numeric_limits<double>::infinity();
  for (std::size_t j = 0; j < S; ++j) {
    wf.eval_states_log_psi(core::ConstMatrixView(R_states.data() + j * D, ne, 3), st_vals, arena);
    for (std::size_t i = 0; i < S; ++i) {
      sgn_mat(j, i) = st_vals[i].sign_or_phase;
      log_mat(j, i) = st_vals[i].log_abs;
      if (std::isfinite(st_vals[i].log_abs) && st_vals[i].log_abs > l_max) {
        l_max = st_vals[i].log_abs;
      }
    }
  }
  if (!std::isfinite(l_max)) l_max = 0.0;

  if (wf.is_complex()) {
    using cdouble = std::complex<double>;
    cdouble* Psi_mat = arena.alloc<cdouble>(S * S);
    cdouble* OPsi_mat = arena.alloc<cdouble>(S * S);
    cdouble* Psi_inv = arena.alloc<cdouble>(S * S);
    for (std::size_t j = 0; j < S; ++j) {
      for (std::size_t i = 0; i < S; ++i) {
        const cdouble p = std::isfinite(log_mat(j, i))
                              ? std::polar(std::exp(log_mat(j, i) - l_max), sgn_mat(j, i))
                              : cdouble(0.0, 0.0);
        Psi_mat[j * S + i] = p;
        OPsi_mat[j * S + i] = s2_diag * p;
      }
    }

    core::MatrixView<double> r_swap = core::make_arena_matrix<double>(arena, ne, 3, false);
    for (std::size_t j = 0; j < S; ++j) {
      const core::ConstMatrixView Rj(R_states.data() + j * D, ne, 3);
      std::memcpy(r_swap.data(), Rj.data(), D * sizeof(double));
      for (std::size_t ia = 0; ia < n_up; ++ia) {
        for (std::size_t ib = n_up; ib < ne; ++ib) {
          std::memcpy(r_swap.row_ptr(ia), Rj.row_ptr(ib), 3 * sizeof(double));
          std::memcpy(r_swap.row_ptr(ib), Rj.row_ptr(ia), 3 * sizeof(double));
          wf.eval_states_log_psi(r_swap, st_vals, arena);
          for (std::size_t i = 0; i < S; ++i) {
            if (std::isfinite(st_vals[i].log_abs)) {
              OPsi_mat[j * S + i] -=
                  std::polar(std::exp(st_vals[i].log_abs - l_max), st_vals[i].sign_or_phase);
            }
          }
          std::memcpy(r_swap.row_ptr(ib), Rj.row_ptr(ib), 3 * sizeof(double));
        }
        std::memcpy(r_swap.row_ptr(ia), Rj.row_ptr(ia), 3 * sizeof(double));
      }
    }

    if (invert_complex_matrix(S, Psi_mat, Psi_inv)) {
      for (std::size_t r = 0; r < S; ++r) {
        for (std::size_t c = 0; c < S; ++c) {
          cdouble acc{0.0, 0.0};
          for (std::size_t k = 0; k < S; ++k) {
            acc += Psi_inv[r * S + k] * OPsi_mat[k * S + c];
          }
          s2_s_x_s_out(r, c) = acc.real();
          if (imag_out != nullptr) {
            (*imag_out)(r, c) = acc.imag();
          }
        }
      }
    }
    return;
  }

  core::MatrixView<double> Psi_mat = core::make_arena_matrix<double>(arena, S, S, false);
  core::MatrixView<double> OPsi_mat = core::make_arena_matrix<double>(arena, S, S, false);
  for (std::size_t j = 0; j < S; ++j) {
    for (std::size_t i = 0; i < S; ++i) {
      const double p = (sgn_mat(j, i) == 0.0 || !std::isfinite(log_mat(j, i)))
                           ? 0.0
                           : sgn_mat(j, i) * std::exp(log_mat(j, i) - l_max);
      Psi_mat(j, i) = p;
      OPsi_mat(j, i) = s2_diag * p;
    }
  }

  core::MatrixView<double> r_swap = core::make_arena_matrix<double>(arena, ne, 3, false);
  for (std::size_t j = 0; j < S; ++j) {
    const core::ConstMatrixView Rj(R_states.data() + j * D, ne, 3);
    std::memcpy(r_swap.data(), Rj.data(), D * sizeof(double));
    for (std::size_t ia = 0; ia < n_up; ++ia) {
      for (std::size_t ib = n_up; ib < ne; ++ib) {
        std::memcpy(r_swap.row_ptr(ia), Rj.row_ptr(ib), 3 * sizeof(double));
        std::memcpy(r_swap.row_ptr(ib), Rj.row_ptr(ia), 3 * sizeof(double));
        wf.eval_states_log_psi(r_swap, st_vals, arena);
        for (std::size_t i = 0; i < S; ++i) {
          if (st_vals[i].sign_or_phase != 0.0 && std::isfinite(st_vals[i].log_abs)) {
            OPsi_mat(j, i) -= st_vals[i].sign_or_phase * std::exp(st_vals[i].log_abs - l_max);
          }
        }
        std::memcpy(r_swap.row_ptr(ib), Rj.row_ptr(ib), 3 * sizeof(double));
      }
      std::memcpy(r_swap.row_ptr(ia), Rj.row_ptr(ia), 3 * sizeof(double));
    }
  }

  core::MatrixView<double> Psi_inv = core::make_arena_matrix<double>(arena, S, S, false);
  const auto inv_res = core::linalg::slogdet_and_inv(Psi_mat, Psi_inv, &arena);
  if (inv_res.info == 0 && inv_res.sign != 0.0) {
    core::linalg::gemm(Psi_inv, OPsi_mat, s2_s_x_s_out.matrix_view(), 1.0, 0.0);
  }
}

std::array<double, 3> eval_electronic_position_sum(core::ConstMatrixView R) noexcept {
  const std::size_t ne = R.size() / 3;
  const core::ConstMatrixView R3(R.data(), ne, 3);
  std::array<double, 3> sum{0.0, 0.0, 0.0};
  for (std::size_t i = 0; i < ne; ++i) {
    const double* ri = R3.row_ptr(i);
    sum[0] += ri[0];
    sum[1] += ri[1];
    sum[2] += ri[2];
  }
  return sum;
}

std::array<double, 3> eval_molecular_dipole(const SystemSpec& sys, core::ConstMatrixView R) noexcept {
  const auto esum = eval_electronic_position_sum(R);
  std::array<double, 3> dip{-esum[0], -esum[1], -esum[2]};
  for (const auto& atom : sys.atoms) {
    dip[0] += atom.charge * atom.coords[0];
    dip[1] += atom.charge * atom.coords[1];
    dip[2] += atom.charge * atom.coords[2];
  }
  return dip;
}

void eval_dipole_matrix(const Wavefunction& wf,
                        core::ConstMatrixView R_states,
                        core::Arena& arena,
                        core::Tensor<double>& dipole_s_x_s_x_3_out,
                        core::Tensor<double>* imag_out) {
  const std::size_t S = wf.num_states();
  const std::size_t ne = wf.system().num_electrons();
  const std::size_t D = 3 * ne;
  assert(R_states.size() == S * D);

  dipole_s_x_s_x_3_out.resize({S, S, 3}, true);
  if (imag_out != nullptr) {
    imag_out->resize({S, S, 3}, true);
  }
  if (S == 0) return;

  core::ArenaScope scope(arena);
  core::MatrixView<double> log_mat = core::make_arena_matrix<double>(arena, S, S, false);
  core::MatrixView<double> sgn_mat = core::make_arena_matrix<double>(arena, S, S, false);
  core::MatrixView<double> mean_pos = core::make_arena_matrix<double>(arena, S, 3, false);
  PsiVal* st_vals = arena.alloc<PsiVal>(S);

  double l_max = -std::numeric_limits<double>::infinity();
  for (std::size_t j = 0; j < S; ++j) {
    const core::ConstMatrixView Rj(R_states.data() + j * D, ne, 3);
    const auto es = eval_electronic_position_sum(Rj);
    mean_pos(j, 0) = es[0];
    mean_pos(j, 1) = es[1];
    mean_pos(j, 2) = es[2];
    wf.eval_states_log_psi(Rj, st_vals, arena);
    for (std::size_t i = 0; i < S; ++i) {
      sgn_mat(j, i) = st_vals[i].sign_or_phase;
      log_mat(j, i) = st_vals[i].log_abs;
      if (std::isfinite(st_vals[i].log_abs) && st_vals[i].log_abs > l_max) {
        l_max = st_vals[i].log_abs;
      }
    }
  }
  if (!std::isfinite(l_max)) l_max = 0.0;

  if (wf.is_complex()) {
    using cdouble = std::complex<double>;
    cdouble* Psi_mat = arena.alloc<cdouble>(S * S);
    cdouble* Psi_work = arena.alloc<cdouble>(S * S);
    cdouble* Psi_inv = arena.alloc<cdouble>(S * S);
    for (std::size_t j = 0; j < S; ++j) {
      for (std::size_t i = 0; i < S; ++i) {
        const cdouble p = std::isfinite(log_mat(j, i))
                              ? std::polar(std::exp(log_mat(j, i) - l_max), sgn_mat(j, i))
                              : cdouble(0.0, 0.0);
        Psi_mat[j * S + i] = p;
        Psi_work[j * S + i] = p;
      }
    }
    if (!invert_complex_matrix(S, Psi_work, Psi_inv)) return;

    cdouble* rhs = arena.alloc<cdouble>(S * S);
    for (std::size_t dir = 0; dir < 3; ++dir) {
      for (std::size_t j = 0; j < S; ++j) {
        for (std::size_t i = 0; i < S; ++i) {
          rhs[j * S + i] = mean_pos(j, dir) * Psi_mat[j * S + i];
        }
      }
      for (std::size_t r = 0; r < S; ++r) {
        for (std::size_t c = 0; c < S; ++c) {
          cdouble acc{0.0, 0.0};
          for (std::size_t k = 0; k < S; ++k) {
            acc += Psi_inv[r * S + k] * rhs[k * S + c];
          }
          dipole_s_x_s_x_3_out(r, c, dir) = acc.real();
          if (imag_out != nullptr) {
            (*imag_out)(r, c, dir) = acc.imag();
          }
        }
      }
    }
    return;
  }

  core::MatrixView<double> Psi_mat = core::make_arena_matrix<double>(arena, S, S, false);
  core::MatrixView<double> Psi_inv = core::make_arena_matrix<double>(arena, S, S, false);
  for (std::size_t j = 0; j < S; ++j) {
    for (std::size_t i = 0; i < S; ++i) {
      Psi_mat(j, i) = (sgn_mat(j, i) == 0.0 || !std::isfinite(log_mat(j, i)))
                          ? 0.0
                          : sgn_mat(j, i) * std::exp(log_mat(j, i) - l_max);
    }
  }
  const auto inv_res = core::linalg::slogdet_and_inv(Psi_mat, Psi_inv, &arena);
  if (inv_res.info != 0 || inv_res.sign == 0.0) return;

  core::MatrixView<double> rhs = core::make_arena_matrix<double>(arena, S, S, false);
  core::MatrixView<double> sol = core::make_arena_matrix<double>(arena, S, S, false);
  for (std::size_t dir = 0; dir < 3; ++dir) {
    for (std::size_t j = 0; j < S; ++j) {
      for (std::size_t i = 0; i < S; ++i) {
        rhs(j, i) = mean_pos(j, dir) * Psi_mat(j, i);
      }
    }
    core::linalg::gemm(Psi_inv, rhs, sol, 1.0, 0.0);
    for (std::size_t r = 0; r < S; ++r) {
      for (std::size_t c = 0; c < S; ++c) {
        dipole_s_x_s_x_3_out(r, c, dir) = sol(r, c);
      }
    }
  }
}

void eval_hellmann_feynman_forces_obc(const SystemSpec& sys,
                                      core::ConstMatrixView R,
                                      core::MatrixView<double> forces_na_x_3_out) noexcept {
  const std::size_t na = sys.atoms.size();
  const std::size_t ne = sys.num_electrons();
  assert(forces_na_x_3_out.rows() == na && forces_na_x_3_out.cols() == 3);
  forces_na_x_3_out.set_zero();
  if (na == 0) return;

  const core::ConstMatrixView R3(R.data(), ne, 3);

  // Nuclear-nuclear repulsion: -d/dR_I (Z_I Z_J / ||R_I - R_J||) = +Z_I Z_J (R_I - R_J) / r^3
  for (std::size_t i = 0; i < na; ++i) {
    for (std::size_t j = i + 1; j < na; ++j) {
      const double dx = sys.atoms[i].coords[0] - sys.atoms[j].coords[0];
      const double dy = sys.atoms[i].coords[1] - sys.atoms[j].coords[1];
      const double dz = sys.atoms[i].coords[2] - sys.atoms[j].coords[2];
      const double r2 = std::max(1e-24, dx * dx + dy * dy + dz * dz);
      const double inv_r3 = 1.0 / (r2 * std::sqrt(r2));
      const double fac = sys.atoms[i].charge * sys.atoms[j].charge * inv_r3;
      forces_na_x_3_out(i, 0) += fac * dx;
      forces_na_x_3_out(i, 1) += fac * dy;
      forces_na_x_3_out(i, 2) += fac * dz;
      forces_na_x_3_out(j, 0) -= fac * dx;
      forces_na_x_3_out(j, 1) -= fac * dy;
      forces_na_x_3_out(j, 2) -= fac * dz;
    }
  }

  // Electron-nuclear attraction: -d/dR_I (-Z_I / ||r_e - R_I||) = +Z_I (r_e - R_I) / r^3
  for (std::size_t ia = 0; ia < na; ++ia) {
    const double z_i = sys.atoms[ia].charge;
    if (z_i == 0.0) continue;
    const auto& ac = sys.atoms[ia].coords;
    for (std::size_t ie = 0; ie < ne; ++ie) {
      const double* re = R3.row_ptr(ie);
      const double dx = re[0] - ac[0];
      const double dy = re[1] - ac[1];
      const double dz = re[2] - ac[2];
      const double r2 = std::max(1e-24, dx * dx + dy * dy + dz * dz);
      const double fac = z_i / (r2 * std::sqrt(r2));
      forces_na_x_3_out(ia, 0) += fac * dx;
      forces_na_x_3_out(ia, 1) += fac * dy;
      forces_na_x_3_out(ia, 2) += fac * dz;
    }
  }
}

}  // namespace ferminet::ham
