#include "ferminet/ham/pseudo_hamiltonian.hpp"
#include "ferminet/ham/ecp.hpp"
#include "ferminet/ham/units.hpp"
#include "tables_internal.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <unordered_map>

namespace ferminet::ham {

namespace {

constexpr double kQuantScale = 1.0e12;

std::vector<double> reconstruct_4th_diff_curve(const detail::RawPHCurveCompressed& c,
                                               std::size_t nk) {
  assert(nk >= 4 && c.n_d4 == nk - 4);
  std::vector<std::int64_t> q(nk);
  for (int k = 0; k < 4; ++k) q[k] = c.hdr[k];

  std::int64_t d1 = c.hdr[3] - c.hdr[2];
  std::int64_t d2 = (c.hdr[3] - 2 * c.hdr[2] + c.hdr[1]);
  std::int64_t d3 = (c.hdr[3] - 3 * c.hdr[2] + 3 * c.hdr[1] - c.hdr[0]);

  for (std::size_t k = 0; k < c.n_d4; ++k) {
    d3 += static_cast<std::int64_t>(c.d4[k]);
    d2 += d3;
    d1 += d2;
    q[4 + k] = q[3 + k] + d1;
  }

  std::vector<double> out(nk);
  for (std::size_t i = 0; i < nk; ++i) {
    out[i] = static_cast<double>(q[i]) / kQuantScale;
  }
  return out;
}

const std::unordered_map<std::string, PHElementData>& decoded_ph_map() {
  static const std::unordered_map<std::string, PHElementData> kMap = []() {
    std::unordered_map<std::string, PHElementData> m;
    std::size_t count = 0;
    const detail::RawPHElementCompressed* raw = detail::raw_ph_elements(count);
    for (std::size_t idx = 0; idx < count; ++idx) {
      const auto& re = raw[idx];
      const std::size_t nk = re.nk;
      const double dr = 0.001;
      const auto loc_res = reconstruct_4th_diff_curve(re.loc_res, nk);
      const auto l2_rv = reconstruct_4th_diff_curve(re.l2_rv, nk);

      PHElementData d;
      d.symbol = re.symbol;
      d.z_val = re.z_val;
      d.core_electrons = 10;
      d.dr = dr;
      d.r_cut_loc = re.r_cut_loc;
      d.r_cut_l2 = re.r_cut_l2;
      d.v_loc.resize(nk);
      d.v_l2.resize(nk);

      for (std::size_t k = 1; k < nk; ++k) {
        const double rk = static_cast<double>(k) * dr;
        d.v_loc[k] = (loc_res[k] - static_cast<double>(re.z_val)) / rk;
        d.v_l2[k] = l2_rv[k] / rk;
      }
      // Exact quadratic even-symmetry limit at r = 0: v(0) = (4 v_1 - v_2) / 3
      d.v_loc[0] = (4.0 * d.v_loc[1] - d.v_loc[2]) / 3.0;
      d.v_l2[0] = (4.0 * d.v_l2[1] - d.v_l2[2]) / 3.0;
      m.emplace(d.symbol, std::move(d));
    }
    return m;
  }();
  return kMap;
}

inline double catmull_rom_eval_1d(const double* pad_row,
                                  double r,
                                  double inv_dr,
                                  std::size_t n_grid) noexcept {
  const double max_u = static_cast<double>(n_grid - 1) - 1e-6;
  const double u = std::clamp(r * inv_dr, 0.0, max_u);
  const double i_f = std::floor(u);
  const auto i = static_cast<std::size_t>(i_f);
  const double t = u - i_f;

  const double p0 = pad_row[i];
  const double p1 = pad_row[i + 1];
  const double p2 = pad_row[i + 2];
  const double p3 = pad_row[i + 3];

  const double c0 = p1;
  const double c1 = 0.5 * (p2 - p0);
  const double c2 = p0 - 2.5 * p1 + 2.0 * p2 - 0.5 * p3;
  const double c3 = 0.5 * (p3 - p0) + 1.5 * (p1 - p2);
  return std::fma(std::fma(std::fma(c3, t, c2), t, c1), t, c0);
}

}  // namespace

bool is_supported_ph_element(const std::string& symbol) noexcept {
  try {
    const std::string canon = canonical_element_symbol(symbol);
    const auto& m = decoded_ph_map();
    return m.find(canon) != m.end();
  } catch (...) {
    return false;
  }
}

const PHElementData& load_ph_element_data(const std::string& symbol) {
  const std::string canon = canonical_element_symbol(symbol);
  const auto& m = decoded_ph_map();
  auto it = m.find(canon);
  if (it == m.end()) {
    throw std::invalid_argument("Unsupported Pseudo-Hamiltonian element: " + symbol);
  }
  return it->second;
}

void cholesky_3x3_and_solve(const double M[9],
                            const double b[3],
                            double L_out[9],
                            double u_out[3]) noexcept {
  constexpr double kMinDiag = 1e-12;
  const double l00 = std::sqrt(std::max(M[0], kMinDiag));
  const double l10 = M[3] / l00;
  const double l20 = M[6] / l00;
  const double l11 = std::sqrt(std::max(M[4] - l10 * l10, kMinDiag));
  const double l21 = (M[7] - l20 * l10) / l11;
  const double l22 = std::sqrt(std::max(M[8] - l20 * l20 - l21 * l21, kMinDiag));

  L_out[0] = l00; L_out[1] = 0.0; L_out[2] = 0.0;
  L_out[3] = l10; L_out[4] = l11; L_out[5] = 0.0;
  L_out[6] = l20; L_out[7] = l21; L_out[8] = l22;

  const double u0 = b[0] / l00;
  const double u1 = (b[1] - l10 * u0) / l11;
  const double u2 = (b[2] - l20 * u0 - l21 * u1) / l22;
  u_out[0] = u0;
  u_out[1] = u1;
  u_out[2] = u2;
}

void recover_euclidean_grad_from_chol(std::size_t n_elec,
                                      const double* metric_chol_LT,
                                      const double* g_tilde_in,
                                      double* g_euclid_out) noexcept {
  for (std::size_t i = 0; i < n_elec; ++i) {
    const double* L = metric_chol_LT + 9 * i;
    const double gt0 = g_tilde_in[3 * i + 0];
    const double gt1 = g_tilde_in[3 * i + 1];
    const double gt2 = g_tilde_in[3 * i + 2];
    // Solve L^T * g = g_tilde via backward substitution:
    const double g2 = gt2 / L[8];
    const double g1 = (gt1 - L[7] * g2) / L[4];
    const double g0 = (gt0 - L[3] * g1 - L[6] * g2) / L[0];
    g_euclid_out[3 * i + 0] = g0;
    g_euclid_out[3 * i + 1] = g1;
    g_euclid_out[3 * i + 2] = g2;
  }
}

std::complex<double> compute_metric_kinetic_from_jet(std::size_t n_elec,
                                                     const JetEvalResult& jet_res,
                                                     const double* g_tilde_re,
                                                     const double* g_tilde_im,
                                                     const double* u_vec) noexcept {
  const std::size_t D = 3 * n_elec;
  double g_re_sq = 0.0;
  double u_dot_re = 0.0;
  for (std::size_t d = 0; d < D; ++d) {
    const double gr = g_tilde_re[d];
    g_re_sq = std::fma(gr, gr, g_re_sq);
    u_dot_re = std::fma(u_vec[d], gr, u_dot_re);
  }
  if (!jet_res.psi.is_complex || g_tilde_im == nullptr) {
    return {-(jet_res.lap_log_abs + g_re_sq) + u_dot_re, 0.0};
  }

  double g_im_sq = 0.0;
  double g_re_im = 0.0;
  double u_dot_im = 0.0;
  for (std::size_t d = 0; d < D; ++d) {
    const double gr = g_tilde_re[d];
    const double gi = g_tilde_im[d];
    g_im_sq = std::fma(gi, gi, g_im_sq);
    g_re_im = std::fma(gr, gi, g_re_im);
    u_dot_im = std::fma(u_vec[d], gi, u_dot_im);
  }
  const double t_re = -jet_res.lap_log_abs - g_re_sq + g_im_sq + u_dot_re;
  const double t_im = -jet_res.lap_phase - 2.0 * g_re_im + u_dot_im;
  return {t_re, t_im};
}

// =============================================================================
// PHTable
// =============================================================================

PHTable::PHTable(const SystemSpec& sys, const std::vector<std::size_t>& ph_atom_indices)
    : sys_(sys), atom_indices_(ph_atom_indices) {
  if (atom_indices_.empty()) return;

  std::vector<const PHElementData*> unique_data;
  std::unordered_map<std::string, std::size_t> sym_to_sp;
  species_ids_.resize(atom_indices_.size());
  z_val_per_atom_.resize(atom_indices_.size());
  r_cut_loc_per_atom_.resize(atom_indices_.size());
  r_cut_l2_per_atom_.resize(atom_indices_.size());

  n_grid_ = 1;
  for (std::size_t k = 0; k < atom_indices_.size(); ++k) {
    const std::size_t ia = atom_indices_[k];
    if (ia >= sys_.atoms.size()) {
      throw std::out_of_range("PHTable atom index out of range");
    }
    const PHElementData& d = load_ph_element_data(sys_.atoms[ia].symbol);
    std::size_t sp_id = 0;
    auto it = sym_to_sp.find(d.symbol);
    if (it == sym_to_sp.end()) {
      sp_id = unique_data.size();
      sym_to_sp.emplace(d.symbol, sp_id);
      unique_data.push_back(&d);
      n_grid_ = std::max(n_grid_, d.v_loc.size());
    } else {
      sp_id = it->second;
    }
    species_ids_[k] = sp_id;
    z_val_per_atom_[k] = sys_.atoms[ia].charge;
    r_cut_loc_per_atom_[k] = d.r_cut_loc;
    r_cut_l2_per_atom_[k] = d.r_cut_l2;
    r_cut_loc_max_ = std::max(r_cut_loc_max_, d.r_cut_loc);
    r_cut_l2_max_ = std::max(r_cut_l2_max_, d.r_cut_l2);
  }

  const std::size_t n_sp = unique_data.size();
  const std::size_t pad_cols = n_grid_ + 3;
  v_loc_padded_.resize({n_sp, pad_cols}, true);
  v_l2_padded_.resize({n_sp, pad_cols}, true);

  for (std::size_t sp = 0; sp < n_sp; ++sp) {
    const PHElementData& d = *unique_data[sp];
    const std::size_t nk = d.v_loc.size();
    double* ploc = v_loc_padded_.matrix_view().row_ptr(sp);
    double* pl2 = v_l2_padded_.matrix_view().row_ptr(sp);
    ploc[0] = d.v_loc[1];  // Ghost point r = -dr == +dr (exact even symmetry at r = 0!)
    std::memcpy(ploc + 1, d.v_loc.data(), nk * sizeof(double));
    for (std::size_t j = nk; j < n_grid_ + 2; ++j) {
      const double r_ext = static_cast<double>(j) * dr_;
      ploc[1 + j] = -static_cast<double>(d.z_val) / r_ext;
    }
    pl2[0] = d.v_l2[1];
    std::memcpy(pl2 + 1, d.v_l2.data(), nk * sizeof(double));
  }

  pbc_enabled_ = sys_.pbc.enabled;
  if (pbc_enabled_) {
    lll_reduce_basis(sys_.pbc.lattice.data(), A_lll_.data(), nullptr, inv_A_lll_.data(), 0.75);
    pbc_shifts_l2_ = compute_pbc_lattice_shifts(A_lll_.data(), r_cut_l2_max_, true);
  } else {
    pbc_shifts_l2_.push_back({0.0, 0.0, 0.0});
  }
}

double PHTable::eval_v_loc_single(std::size_t ph_i, double r) const noexcept {
  const double rc = r_cut_loc_per_atom_[ph_i];
  if (r >= rc) {
    return -z_val_per_atom_[ph_i] / std::max(r, 1e-12);
  }
  const std::size_t sp = species_ids_[ph_i];
  const double* row = v_loc_padded_.matrix_view().row_ptr(sp);
  return catmull_rom_eval_1d(row, r, 1.0 / dr_, n_grid_);
}

double PHTable::eval_v_l2_single(std::size_t ph_i, double r) const noexcept {
  const double rc = r_cut_l2_per_atom_[ph_i];
  if (r >= rc) {
    return 0.0;
  }
  const std::size_t sp = species_ids_[ph_i];
  const double* row = v_l2_padded_.matrix_view().row_ptr(sp);
  return catmull_rom_eval_1d(row, r, 1.0 / dr_, n_grid_);
}

double PHTable::eval_local_obc(core::ConstMatrixView R) const noexcept {
  if (!active()) return 0.0;
  const std::size_t ne = sys_.num_electrons();
  assert(R.size() == ne * 3);
  const core::ConstMatrixView R_ne_x_3(R.data(), ne, 3);

  double total = 0.0;
  for (std::size_t ph_i = 0; ph_i < atom_indices_.size(); ++ph_i) {
    const auto& ac = sys_.atoms[atom_indices_[ph_i]].coords;
    for (std::size_t ie = 0; ie < ne; ++ie) {
      const double* re = R_ne_x_3.row_ptr(ie);
      const double dx = re[0] - ac[0];
      const double dy = re[1] - ac[1];
      const double dz = re[2] - ac[2];
      const double r = std::sqrt(dx * dx + dy * dy + dz * dz);
      total += eval_v_loc_single(ph_i, r);
    }
  }
  return total;
}

void PHTable::accumulate_mass_and_drift(core::ConstMatrixView R,
                                        double* mass_ne_x_9,
                                        double* drift_ne_x_3) const noexcept {
  if (!active()) return;
  const std::size_t ne = sys_.num_electrons();
  assert(R.size() == ne * 3);
  const core::ConstMatrixView R_ne_x_3(R.data(), ne, 3);

  for (std::size_t ie = 0; ie < ne; ++ie) {
    const double* re = R_ne_x_3.row_ptr(ie);
    double* Mi = mass_ne_x_9 + 9 * ie;
    double* bi = drift_ne_x_3 + 3 * ie;

    for (std::size_t ph_i = 0; ph_i < atom_indices_.size(); ++ph_i) {
      const auto& ac = sys_.atoms[atom_indices_[ph_i]].coords;
      const double rc2 = r_cut_l2_per_atom_[ph_i] * r_cut_l2_per_atom_[ph_i];
      double dx0 = re[0] - ac[0];
      double dy0 = re[1] - ac[1];
      double dz0 = re[2] - ac[2];
      if (pbc_enabled_) {
        const double d_in[3] = {dx0, dy0, dz0};
        const auto dw = reduce_to_centered_cell(d_in, A_lll_.data(), inv_A_lll_.data());
        dx0 = dw[0];
        dy0 = dw[1];
        dz0 = dw[2];
      }

      for (const auto& sh : pbc_shifts_l2_) {
        const double dx = dx0 + sh[0];
        const double dy = dy0 + sh[1];
        const double dz = dz0 + sh[2];
        const double r2 = dx * dx + dy * dy + dz * dz;
        if (r2 >= rc2) continue;
        const double r = std::sqrt(r2);
        const double vl2 = eval_v_l2_single(ph_i, r);
        if (vl2 == 0.0) continue;

        // M_i += vl2 * (r^2 * I_3 - d * d^T)
        Mi[0] += vl2 * (r2 - dx * dx);
        Mi[1] -= vl2 * (dx * dy);
        Mi[2] -= vl2 * (dx * dz);
        Mi[3] -= vl2 * (dy * dx);
        Mi[4] += vl2 * (r2 - dy * dy);
        Mi[5] -= vl2 * (dy * dz);
        Mi[6] -= vl2 * (dz * dx);
        Mi[7] -= vl2 * (dz * dy);
        Mi[8] += vl2 * (r2 - dz * dz);

        // b_i = -div(M_i) += 2 * vl2 * d
        bi[0] += 2.0 * vl2 * dx;
        bi[1] += 2.0 * vl2 * dy;
        bi[2] += 2.0 * vl2 * dz;
      }
    }
  }
}

CoreLocalEwaldHook PHTable::make_ewald_hook() const {
  CoreLocalEwaldHook hk;
  if (!active()) return hk;
  hk.atom_indices = atom_indices_;
  hk.r_cut_max = r_cut_loc_max_;
  PHTable copy_self = *this;
  hk.eval_common = [copy_self](std::size_t ph_i, double r, double r2, double gamma) -> double {
    // tilde_v_loc(r) + Z_val * erf(gamma * r) / r  (completely C^1 smooth at r = 0!)
    const double z_val = copy_self.z_val_per_atom_[ph_i];
    return copy_self.eval_v_loc_single(ph_i, r) + z_val * erf_over_r_exact(r, r2, gamma);
  };
  hk.eval_local_only = [copy_self](std::size_t ph_i, double r, double /*r2*/) -> double {
    // Short-range residual tilde_v_loc(r) + Z_val / r
    const double z_val = copy_self.z_val_per_atom_[ph_i];
    return copy_self.eval_v_loc_single(ph_i, r) + z_val / std::max(r, 1e-12);
  };
  return hk;
}

}  // namespace ferminet::ham
