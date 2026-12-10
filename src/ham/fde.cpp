#include "ferminet/ham/fde.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

#include "ferminet/core/parallel.hpp"

namespace ferminet::ham {

namespace {

constexpr double kInvSqrtPi = 0.564189583547756286948079451560772586;

inline double quintic_smoothstep(double s) noexcept {
  const double sc = std::clamp(s, 0.0, 1.0);
  return (sc * sc * sc) * std::fma(sc, std::fma(sc, 6.0, -15.0), 10.0);
}

inline double erf_over_r_smooth(double r, double r2, double omega) noexcept {
  const double u = (omega * omega) * r2;
  if (u < 0.25) {
    constexpr double c[12] = {
        1.0,
        -1.0 / 3.0,
        1.0 / 10.0,
        -1.0 / 42.0,
        1.0 / 216.0,
        -1.0 / 1320.0,
        1.0 / 9360.0,
        -1.0 / 75600.0,
        1.0 / 685440.0,
        -1.0 / 6894720.0,
        1.0 / 76204800.0,
        -1.0 / 918086400.0,
    };
    double poly = c[11];
    for (int k = 10; k >= 0; --k) {
      poly = std::fma(poly, u, c[k]);
    }
    return (2.0 * omega * kInvSqrtPi) * poly;
  }
  return std::erf(omega * r) / r;
}

inline double damped_dipole_kernel(double r, double r2, double omega) noexcept {
  const double x = omega * r;
  const double u = x * x;
  if (u < 0.36) {
    // (4 * omega^3 / sqrt(pi)) * sum_{k=0}^{10} (-1)^k u^k / (k! * (2k + 3))
    constexpr double c[11] = {
        1.0 / 3.0,
        -1.0 / 5.0,
        1.0 / 14.0,
        -1.0 / 54.0,
        1.0 / 264.0,
        -1.0 / 1560.0,
        1.0 / 10800.0,
        -1.0 / 85680.0,
        1.0 / 766080.0,
        -1.0 / 7620480.0,
        1.0 / 83160000.0,
    };
    double poly = c[10];
    for (int k = 9; k >= 0; --k) {
      poly = std::fma(poly, u, c[k]);
    }
    return (4.0 * omega * omega * omega * kInvSqrtPi) * poly;
  }
  return (std::erf(x) - 2.0 * kInvSqrtPi * x * std::exp(-u)) / (r * r2);
}

void solve_bspline_prefilter_1d(const double* f, int n, int stride, double* c, std::vector<double>& scratch) {
  // Exact 4-point endpoint cubic second derivative -> c_0 = f_0 - f''(0)/6, c_{n-1} = f_{n-1} - f''(n-1)/6:
  const double f0 = f[0 * stride];
  const double f1 = f[1 * stride];
  const double f2 = f[2 * stride];
  const double f3 = f[3 * stride];
  const double c_first = (2.0 / 3.0) * f0 + (5.0 / 6.0) * f1 - (2.0 / 3.0) * f2 + (1.0 / 6.0) * f3;

  const double fn0 = f[(n - 1) * stride];
  const double fn1 = f[(n - 2) * stride];
  const double fn2 = f[(n - 3) * stride];
  const double fn3 = f[(n - 4) * stride];
  const double c_last = (2.0 / 3.0) * fn0 + (5.0 / 6.0) * fn1 - (2.0 / 3.0) * fn2 + (1.0 / 6.0) * fn3;

  c[0 * stride] = c_first;
  c[(n - 1) * stride] = c_last;
  const int m = n - 2;
  if (m <= 0) return;
  if (m == 1) {
    c[1 * stride] = 1.5 * f[1 * stride] - 0.25 * (c_first + c_last);
    return;
  }

  // Solve (1/6) c_{k-1} + (4/6) c_k + (1/6) c_{k+1} = f_k <=> c_{k-1} + 4 c_k + c_{k+1} = 6 f_k for k = 1..n-2:
  scratch.resize(static_cast<std::size_t>(2 * m));
  double* cp = scratch.data();
  double* dp = scratch.data() + m;

  cp[0] = 0.25;
  dp[0] = (6.0 * f[1 * stride] - c_first) * 0.25;
  for (int i = 1; i < m; ++i) {
    double rhs = 6.0 * f[(i + 1) * stride];
    if (i == m - 1) rhs -= c_last;
    const double denom = 4.0 - cp[i - 1];
    const double inv_den = 1.0 / denom;
    cp[i] = (i < m - 1) ? inv_den : 0.0;
    dp[i] = (rhs - dp[i - 1]) * inv_den;
  }

  double x_prev = dp[m - 1];
  c[m * stride] = x_prev;
  for (int i = m - 2; i >= 0; --i) {
    x_prev = dp[i] - cp[i] * x_prev;
    c[(i + 1) * stride] = x_prev;
  }
}

}  // namespace

std::vector<double> prefilter_cubic_bspline_3d(const double* values_3d,
                                               std::array<int, 3> grid_shape) {
  if (values_3d == nullptr) {
    throw std::invalid_argument("prefilter_cubic_bspline_3d: values_3d is null");
  }
  for (int d = 0; d < 3; ++d) {
    if (grid_shape[d] < 4) {
      throw std::invalid_argument(
          "prefilter_cubic_bspline_3d: grid_shape[" + std::to_string(d) + "] must be >= 4");
    }
  }
  const int nx = grid_shape[0];
  const int ny = grid_shape[1];
  const int nz = grid_shape[2];
  const std::size_t total =
      static_cast<std::size_t>(nx) * static_cast<std::size_t>(ny) * static_cast<std::size_t>(nz);

  std::vector<double> coeffs(values_3d, values_3d + total);
  std::vector<double> scratch;
  const int sy = nz;
  const int sx = ny * nz;

  // Pass 1: Z axis (stride 1)
  for (int i = 0; i < nx; ++i) {
    for (int j = 0; j < ny; ++j) {
      double* line = coeffs.data() + static_cast<std::size_t>(i * sx + j * sy);
      solve_bspline_prefilter_1d(line, nz, 1, line, scratch);
    }
  }
  // Pass 2: Y axis (stride nz)
  for (int i = 0; i < nx; ++i) {
    for (int k = 0; k < nz; ++k) {
      double* line = coeffs.data() + static_cast<std::size_t>(i * sx + k);
      solve_bspline_prefilter_1d(line, ny, sy, line, scratch);
    }
  }
  // Pass 3: X axis (stride ny * nz)
  for (int j = 0; j < ny; ++j) {
    for (int k = 0; k < nz; ++k) {
      double* line = coeffs.data() + static_cast<std::size_t>(j * sy + k);
      solve_bspline_prefilter_1d(line, nx, sx, line, scratch);
    }
  }
  return coeffs;
}

void eval_damped_field_kernel(const double d[3], double a_damp, double f_out[3]) noexcept {
  const double r2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
  if (a_damp <= 0.0) {
    const double r = std::max(std::sqrt(r2), 1e-4);
    const double inv_r3 = 1.0 / (r * r * r);
    f_out[0] = d[0] * inv_r3;
    f_out[1] = d[1] * inv_r3;
    f_out[2] = d[2] * inv_r3;
    return;
  }
  const double r = std::sqrt(r2);
  const double u = a_damp * r;
  double scale = 0.0;
  if (u < 0.5) {
    // (1 - exp(-u)*(1 + u + 0.5*u^2)) / r^3 = a^3 * sum_{k=0}^{12} (-1)^k u^k / (2 * k! * (k + 3))
    constexpr double c[13] = {
        1.0 / 6.0,
        -1.0 / 8.0,
        1.0 / 20.0,
        -1.0 / 72.0,
        1.0 / 336.0,
        -1.0 / 1920.0,
        1.0 / 12960.0,
        -1.0 / 100800.0,
        1.0 / 887040.0,
        -1.0 / 8709120.0,
        1.0 / 94348800.0,
        -1.0 / 1117670400.0,
        1.0 / 14370048000.0,
    };
    double poly = c[12];
    for (int k = 11; k >= 0; --k) {
      poly = std::fma(poly, u, c[k]);
    }
    scale = (a_damp * a_damp * a_damp) * poly;
  } else {
    const double fd = 1.0 - std::exp(-u) * (1.0 + u + 0.5 * u * u);
    scale = fd / (r * r2);
  }
  f_out[0] = d[0] * scale;
  f_out[1] = d[1] * scale;
  f_out[2] = d[2] * scale;
}

void FDEPotentialSpec::validate() const {
  if (!enabled()) {
    if (!r_atoms_B.empty() || !q_eff_B.empty()) {
      throw std::invalid_argument(
          "FDEPotentialSpec: r_atoms_B/q_eff_B provided while v_emb_3d/grid_shape is empty");
    }
    return;
  }

  if (!std::isfinite(const_energy)) {
    throw std::invalid_argument("FDEPotentialSpec: const_energy must be finite");
  }

  if (smooth_enabled) {
    if (!(omega_split > 0.0) || !std::isfinite(omega_split)) {
      throw std::invalid_argument("FDEPotentialSpec: smooth omega_split must be finite and > 0");
    }
    if (!std::isfinite(taper_margin_bohr)) {
      throw std::invalid_argument("FDEPotentialSpec: taper_margin_bohr must be finite");
    }

    const bool has_bs = !bspline_coeffs_3d.empty() ||
                        grid_shape[0] > 0 || grid_shape[1] > 0 || grid_shape[2] > 0;
    if (has_bs) {
      for (int d = 0; d < 3; ++d) {
        if (grid_shape[d] < 4) {
          throw std::invalid_argument(
              "FDEPotentialSpec: smooth grid_shape[" + std::to_string(d) +
              "] must be >= 4 for 64-tap cubic B-spline interpolation, got " +
              std::to_string(grid_shape[d]));
        }
        if (!(spacings[d] > 0.0) || !std::isfinite(spacings[d])) {
          throw std::invalid_argument("FDEPotentialSpec: spacings must be finite and > 0");
        }
        if (!std::isfinite(box_origin[d])) {
          throw std::invalid_argument("FDEPotentialSpec: box_origin must be finite");
        }
      }
      const std::size_t expected =
          static_cast<std::size_t>(grid_shape[0]) *
          static_cast<std::size_t>(grid_shape[1]) *
          static_cast<std::size_t>(grid_shape[2]);
      if (bspline_coeffs_3d.size() != expected) {
        throw std::invalid_argument(
            "FDEPotentialSpec: bspline_coeffs_3d size (" + std::to_string(bspline_coeffs_3d.size()) +
            ") does not match Nx * Ny * Nz (" + std::to_string(expected) + ")");
      }
      if (!bspline_coeffs_beta_3d.empty() && bspline_coeffs_beta_3d.size() != expected) {
        throw std::invalid_argument(
            "FDEPotentialSpec: bspline_coeffs_beta_3d size must match bspline_coeffs_3d");
      }
    } else if (!bspline_coeffs_beta_3d.empty()) {
      throw std::invalid_argument(
          "FDEPotentialSpec: bspline_coeffs_beta_3d provided without bspline_coeffs_3d");
    }

    const std::size_t n_near = near_Z_B.size();
    if (near_r_B.size() != 3 * n_near) {
      throw std::invalid_argument("FDEPotentialSpec: near_r_B size must equal 3 * near_Z_B.size()");
    }
    if (near_q_cons.size() != n_near) {
      throw std::invalid_argument("FDEPotentialSpec: near_q_cons size must equal near_Z_B.size()");
    }
    if (!near_mu_cons.empty() && near_mu_cons.size() != 3 * n_near) {
      throw std::invalid_argument(
          "FDEPotentialSpec: near_mu_cons must be empty or have size 3 * near_Z_B.size()");
    }
    if (!near_species_idx.empty() && near_species_idx.size() != n_near) {
      throw std::invalid_argument(
          "FDEPotentialSpec: near_species_idx must be empty or have size near_Z_B.size()");
    }

    if (u_sr_n_species > 0 || !u_sr_table.empty()) {
      if (u_sr_n_species <= 0 || u_sr_n_knots < 2) {
        throw std::invalid_argument(
            "FDEPotentialSpec: u_sr_table requires u_sr_n_species > 0 and u_sr_n_knots >= 2");
      }
      const std::size_t u_exp =
          static_cast<std::size_t>(u_sr_n_species) * static_cast<std::size_t>(u_sr_n_knots);
      if (u_sr_table.size() != u_exp) {
        throw std::invalid_argument("FDEPotentialSpec: u_sr_table size mismatch");
      }
      if (!u_sr_table_beta.empty() && u_sr_table_beta.size() != u_exp) {
        throw std::invalid_argument("FDEPotentialSpec: u_sr_table_beta size mismatch");
      }
      if (u_sr_r_cut.size() != static_cast<std::size_t>(u_sr_n_species)) {
        throw std::invalid_argument("FDEPotentialSpec: u_sr_r_cut size must equal u_sr_n_species");
      }
      for (int idx : near_species_idx) {
        if (idx >= u_sr_n_species) {
          throw std::invalid_argument("FDEPotentialSpec: near_species_idx out of range");
        }
      }
    }

    const bool has_macro = !macro_v_3d.empty() ||
                           macro_grid_shape[0] > 0 || macro_grid_shape[1] > 0 || macro_grid_shape[2] > 0;
    if (has_macro) {
      for (int d = 0; d < 3; ++d) {
        if (macro_grid_shape[d] < 2) {
          throw std::invalid_argument("FDEPotentialSpec: macro_grid_shape[d] must be >= 2");
        }
        if (!(macro_spacings[d] > 0.0) || !std::isfinite(macro_spacings[d])) {
          throw std::invalid_argument("FDEPotentialSpec: macro_spacings must be finite and > 0");
        }
        if (!std::isfinite(macro_origin[d])) {
          throw std::invalid_argument("FDEPotentialSpec: macro_origin must be finite");
        }
      }
      const std::size_t m_exp =
          static_cast<std::size_t>(macro_grid_shape[0]) *
          static_cast<std::size_t>(macro_grid_shape[1]) *
          static_cast<std::size_t>(macro_grid_shape[2]);
      if (macro_v_3d.size() != m_exp) {
        throw std::invalid_argument("FDEPotentialSpec: macro_v_3d size mismatch");
      }
    }
  } else if (!v_emb_3d.empty() || grid_shape[0] > 0 || grid_shape[1] > 0 || grid_shape[2] > 0) {
    for (int d = 0; d < 3; ++d) {
      if (grid_shape[d] < 3) {
        throw std::invalid_argument(
            "FDEPotentialSpec: grid_shape[" + std::to_string(d) +
            "] must be >= 3 for interior [1, N_d - 2] trilinear interpolation, got " +
            std::to_string(grid_shape[d]));
      }
      if (!(spacings[d] > 0.0) || !std::isfinite(spacings[d])) {
        throw std::invalid_argument("FDEPotentialSpec: spacings must be finite and strictly positive");
      }
      if (!std::isfinite(box_origin[d])) {
        throw std::invalid_argument("FDEPotentialSpec: box_origin must be finite");
      }
    }
    const std::size_t expected_size =
        static_cast<std::size_t>(grid_shape[0]) *
        static_cast<std::size_t>(grid_shape[1]) *
        static_cast<std::size_t>(grid_shape[2]);
    if (v_emb_3d.size() != expected_size) {
      throw std::invalid_argument(
          "FDEPotentialSpec: v_emb_3d size (" + std::to_string(v_emb_3d.size()) +
          ") does not match Nx * Ny * Nz (" + std::to_string(expected_size) + ")");
    }
    if (!v_emb_beta_3d.empty() && v_emb_beta_3d.size() != expected_size) {
      throw std::invalid_argument(
          "FDEPotentialSpec: v_emb_beta_3d size must match Nx * Ny * Nz");
    }
    if (r_atoms_B.size() != 3 * q_eff_B.size()) {
      throw std::invalid_argument(
          "FDEPotentialSpec: r_atoms_B size (" + std::to_string(r_atoms_B.size()) +
          ") must equal 3 * q_eff_B.size() (" + std::to_string(3 * q_eff_B.size()) + ")");
    }
  } else if (!r_atoms_B.empty() || !q_eff_B.empty()) {
    if (r_atoms_B.size() != 3 * q_eff_B.size()) {
      throw std::invalid_argument("FDEPotentialSpec: r_atoms_B size must equal 3 * q_eff_B.size()");
    }
  }

  // Validate optional Polarizable Embedding fields:
  if (!pol_alpha.empty() || !pol_coords.empty() || !pol_mu_induced_mean.empty()) {
    const std::size_t n_pol = pol_alpha.size();
    if (n_pol == 0) {
      throw std::invalid_argument("FDEPotentialSpec: pol_alpha cannot be empty when pol_coords is set");
    }
    if (pol_coords.size() != 3 * n_pol) {
      throw std::invalid_argument("FDEPotentialSpec: pol_coords size must equal 3 * pol_alpha.size()");
    }
    if (pol_mu_induced_mean.size() != 3 * n_pol) {
      throw std::invalid_argument(
          "FDEPotentialSpec: pol_mu_induced_mean size must equal 3 * pol_alpha.size()");
    }
    if (!pol_E_mean.empty() && pol_E_mean.size() != 3 * n_pol) {
      throw std::invalid_argument(
          "FDEPotentialSpec: pol_E_mean must be empty or have size 3 * pol_alpha.size()");
    }
    if (pol_r_atoms_A.size() != 3 * pol_z_atoms_A.size()) {
      throw std::invalid_argument(
          "FDEPotentialSpec: pol_r_atoms_A size must equal 3 * pol_z_atoms_A.size()");
    }
    if (!std::isfinite(pol_thole_a) || !std::isfinite(pol_cp_factor) || !std::isfinite(pol_self_energy)) {
      throw std::invalid_argument("FDEPotentialSpec: polarizable scalar parameters must be finite");
    }
  }
}

FDEEvaluator::FDEEvaluator(FDEPotentialSpec spec) : spec_(std::move(spec)) {
  init_internal(nullptr);
}

FDEEvaluator::FDEEvaluator(FDEPotentialSpec spec, const SystemSpec& sys_A) : spec_(std::move(spec)) {
  init_internal(&sys_A);
}

void FDEEvaluator::init_internal(const SystemSpec* sys_A) {
  spec_.validate();
  active_ = spec_.enabled();
  if (!active_) return;

  default_n_alpha_ = spec_.n_alpha;
  if (default_n_alpha_ < 0 && sys_A != nullptr) {
    default_n_alpha_ = sys_A->nspins[0];
  }

  has_grid_ = spec_.smooth_enabled ? !spec_.bspline_coeffs_3d.empty() : !spec_.v_emb_3d.empty();
  if (has_grid_) {
    for (int d = 0; d < 3; ++d) {
      inv_spacings_[d] = 1.0 / spec_.spacings[d];
      upper_idx_[d] = static_cast<double>(spec_.grid_shape[d] - 2);
      inv_taper_cells_[d] =
          (spec_.taper_margin_bohr > 0.0) ? (spec_.spacings[d] / spec_.taper_margin_bohr) : 0.0;
    }
    stride_y_ = static_cast<std::size_t>(spec_.grid_shape[2]);
    stride_x_ = static_cast<std::size_t>(spec_.grid_shape[1]) * stride_y_;
  }

  if (spec_.smooth_enabled) {
    const std::size_t n_near = spec_.near_Z_B.size();
    resolved_species_idx_.assign(n_near, -1);
    if (spec_.u_sr_n_species > 0 && !spec_.u_sr_table.empty()) {
      if (!spec_.near_species_idx.empty()) {
        resolved_species_idx_ = spec_.near_species_idx;
      } else if (static_cast<std::size_t>(spec_.u_sr_n_species) == n_near) {
        for (std::size_t b = 0; b < n_near; ++b) {
          resolved_species_idx_[b] = static_cast<int>(b);
        }
      }

      const int K = spec_.u_sr_n_knots;
      u_sr_pad_cols_ = K + 3;
      u_sr_inv_dr_.assign(static_cast<std::size_t>(spec_.u_sr_n_species), 0.0);
      u_sr_padded_alpha_.assign(
          static_cast<std::size_t>(spec_.u_sr_n_species * u_sr_pad_cols_), 0.0);

      for (int s = 0; s < spec_.u_sr_n_species; ++s) {
        const double rc = spec_.u_sr_r_cut[static_cast<std::size_t>(s)];
        if (rc > 0.0) {
          u_sr_inv_dr_[static_cast<std::size_t>(s)] = static_cast<double>(K - 1) / rc;
        }
        const double* src = spec_.u_sr_table.data() + static_cast<std::size_t>(s * K);
        double* dst = u_sr_padded_alpha_.data() + static_cast<std::size_t>(s * u_sr_pad_cols_);
        dst[0] = src[1];  // Even reflection u(-dr) = u(+dr) -> u'(0) == 0
        std::copy(src, src + K, dst + 1);
        dst[K + 1] = 0.0;
        dst[K + 2] = 0.0;
      }

      if (!spec_.u_sr_table_beta.empty()) {
        u_sr_padded_beta_.assign(
            static_cast<std::size_t>(spec_.u_sr_n_species * u_sr_pad_cols_), 0.0);
        for (int s = 0; s < spec_.u_sr_n_species; ++s) {
          const double* src = spec_.u_sr_table_beta.data() + static_cast<std::size_t>(s * K);
          double* dst = u_sr_padded_beta_.data() + static_cast<std::size_t>(s * u_sr_pad_cols_);
          dst[0] = src[1];
          std::copy(src, src + K, dst + 1);
          dst[K + 1] = 0.0;
          dst[K + 2] = 0.0;
        }
      }
    }

    if (spec_.has_macro_grid()) {
      for (int d = 0; d < 3; ++d) {
        macro_inv_spacings_[d] = 1.0 / spec_.macro_spacings[d];
      }
      macro_stride_y_ = static_cast<std::size_t>(spec_.macro_grid_shape[2]);
      macro_stride_x_ = static_cast<std::size_t>(spec_.macro_grid_shape[1]) * macro_stride_y_;
    }
  }

  // Precompute nuclear damped field E_nuc(R_b) = sum_{a in A} Z_a f_damp(R_b - R_a):
  if (spec_.has_polarizable()) {
    const std::size_t n_pol = spec_.pol_alpha.size();
    pol_E_nuc_.assign(3 * n_pol, 0.0);
    if (!spec_.pol_z_atoms_A.empty()) {
      const std::size_t na = spec_.pol_z_atoms_A.size();
      for (std::size_t b = 0; b < n_pol; ++b) {
        const double* rb = spec_.pol_coords.data() + 3 * b;
        double ex = 0.0, ey = 0.0, ez = 0.0;
        for (std::size_t a = 0; a < na; ++a) {
          const double z_a = spec_.pol_z_atoms_A[a];
          if (z_a == 0.0) continue;
          const double d[3] = {
              rb[0] - spec_.pol_r_atoms_A[3 * a + 0],
              rb[1] - spec_.pol_r_atoms_A[3 * a + 1],
              rb[2] - spec_.pol_r_atoms_A[3 * a + 2],
          };
          double fk[3];
          eval_damped_field_kernel(d, spec_.pol_thole_a, fk);
          ex += z_a * fk[0];
          ey += z_a * fk[1];
          ez += z_a * fk[2];
        }
        pol_E_nuc_[3 * b + 0] = ex;
        pol_E_nuc_[3 * b + 1] = ey;
        pol_E_nuc_[3 * b + 2] = ez;
      }
    } else if (sys_A != nullptr) {
      for (std::size_t b = 0; b < n_pol; ++b) {
        const double* rb = spec_.pol_coords.data() + 3 * b;
        double ex = 0.0, ey = 0.0, ez = 0.0;
        for (const Atom& atom : sys_A->atoms) {
          if (atom.charge == 0.0) continue;
          const double d[3] = {
              rb[0] - atom.coords[0],
              rb[1] - atom.coords[1],
              rb[2] - atom.coords[2],
          };
          double fk[3];
          eval_damped_field_kernel(d, spec_.pol_thole_a, fk);
          ex += atom.charge * fk[0];
          ey += atom.charge * fk[1];
          ez += atom.charge * fk[2];
        }
        pol_E_nuc_[3 * b + 0] = ex;
        pol_E_nuc_[3 * b + 1] = ey;
        pol_E_nuc_[3 * b + 2] = ez;
      }
    }
  }
}

double FDEEvaluator::eval_point_smooth(const double r[3], int spin_channel) const noexcept {
  double acc = 0.0;
  const double omega = spec_.omega_split;
  const std::size_t n_near = spec_.near_Z_B.size();
  const bool has_dip = !spec_.near_mu_cons.empty();
  const bool has_usr = (u_sr_pad_cols_ > 0 && !u_sr_padded_alpha_.empty());
  const double* usr_base =
      (spin_channel == 1 && !u_sr_padded_beta_.empty())
          ? u_sr_padded_beta_.data()
          : u_sr_padded_alpha_.data();

  // 1. Near-box analytical singular + conserved dipole + 1D radial core spline:
  for (std::size_t b = 0; b < n_near; ++b) {
    const double dx = r[0] - spec_.near_r_B[3 * b + 0];
    const double dy = r[1] - spec_.near_r_B[3 * b + 1];
    const double dz = r[2] - spec_.near_r_B[3 * b + 2];
    const double r2 = dx * dx + dy * dy + dz * dz;
    const double dist = std::sqrt(r2);
    const double z_b = spec_.near_Z_B[b];
    const double q_b = spec_.near_q_cons[b];
    const double x = omega * dist;

    if (x >= 0.05) {
      acc -= (q_b + (z_b - q_b) * std::erfc(x)) / dist;
    } else {
      if (z_b != 0.0) {
        acc -= z_b / std::max(dist, 1e-12);
      }
      acc += (z_b - q_b) * erf_over_r_smooth(dist, r2, omega);
    }

    if (has_dip) {
      const double* mu = spec_.near_mu_cons.data() + 3 * b;
      const double dot = dx * mu[0] + dy * mu[1] + dz * mu[2];
      if (dot != 0.0) {
        acc -= dot * damped_dipole_kernel(dist, r2, omega);
      }
    }

    if (has_usr) {
      const int sp = resolved_species_idx_[b];
      if (sp >= 0) {
        const double rc = spec_.u_sr_r_cut[static_cast<std::size_t>(sp)];
        if (dist < rc) {
          const double max_u = static_cast<double>(spec_.u_sr_n_knots - 1) - 1e-9;
          const double u = std::clamp(dist * u_sr_inv_dr_[static_cast<std::size_t>(sp)], 0.0, max_u);
          const int ir = static_cast<int>(std::floor(u));
          const double t = u - static_cast<double>(ir);
          const double* row =
              usr_base + static_cast<std::size_t>(sp * u_sr_pad_cols_ + ir);
          const double p0 = row[0], p1 = row[1], p2 = row[2], p3 = row[3];
          const double c1 = 0.5 * (p2 - p0);
          const double c2 = p0 - 2.5 * p1 + 2.0 * p2 - 0.5 * p3;
          const double c3 = 0.5 * (p3 - p0) + 1.5 * (p1 - p2);
          acc += std::fma(std::fma(std::fma(c3, t, c2), t, c1), t, p1);
        }
      }
    }
  }

  // 2. Outer O(1) far-environment macro-grid (trilinear on [0, M_d - 1]):
  if (spec_.has_macro_grid()) {
    const int mx = spec_.macro_grid_shape[0];
    const int my = spec_.macro_grid_shape[1];
    const int mz = spec_.macro_grid_shape[2];
    const double ux = std::clamp((r[0] - spec_.macro_origin[0]) * macro_inv_spacings_[0],
                                 0.0, static_cast<double>(mx - 1));
    const double uy = std::clamp((r[1] - spec_.macro_origin[1]) * macro_inv_spacings_[1],
                                 0.0, static_cast<double>(my - 1));
    const double uz = std::clamp((r[2] - spec_.macro_origin[2]) * macro_inv_spacings_[2],
                                 0.0, static_cast<double>(mz - 1));
    const int i0 = std::clamp(static_cast<int>(std::floor(ux)), 0, mx - 2);
    const int j0 = std::clamp(static_cast<int>(std::floor(uy)), 0, my - 2);
    const int k0 = std::clamp(static_cast<int>(std::floor(uz)), 0, mz - 2);
    const double tx = ux - static_cast<double>(i0);
    const double ty = uy - static_cast<double>(j0);
    const double tz = uz - static_cast<double>(k0);

    const double* mv = spec_.macro_v_3d.data();
    const std::size_t off00 = static_cast<std::size_t>(i0) * macro_stride_x_ +
                              static_cast<std::size_t>(j0) * macro_stride_y_ +
                              static_cast<std::size_t>(k0);
    const std::size_t off01 = off00 + macro_stride_y_;
    const std::size_t off10 = off00 + macro_stride_x_;
    const std::size_t off11 = off10 + macro_stride_y_;

    const double c00 = (1.0 - tz) * mv[off00] + tz * mv[off00 + 1];
    const double c01 = (1.0 - tz) * mv[off01] + tz * mv[off01 + 1];
    const double c10 = (1.0 - tz) * mv[off10] + tz * mv[off10 + 1];
    const double c11 = (1.0 - tz) * mv[off11] + tz * mv[off11 + 1];
    acc += (1.0 - tx) * ((1.0 - ty) * c00 + ty * c01) +
           tx * ((1.0 - ty) * c10 + ty * c11);
  }

  // 3. C^2 quintic box taper * 64-tap Tricubic B-spline residual:
  if (has_grid_) {
    const double ux = (r[0] - spec_.box_origin[0]) * inv_spacings_[0];
    const double uy = (r[1] - spec_.box_origin[1]) * inv_spacings_[1];
    const double uz = (r[2] - spec_.box_origin[2]) * inv_spacings_[2];

    double w_box = 0.0;
    if (spec_.taper_margin_bohr > 0.0) {
      const double wx = quintic_smoothstep(std::min(ux - 1.0, upper_idx_[0] - ux) * inv_taper_cells_[0]);
      const double wy = quintic_smoothstep(std::min(uy - 1.0, upper_idx_[1] - uy) * inv_taper_cells_[1]);
      const double wz = quintic_smoothstep(std::min(uz - 1.0, upper_idx_[2] - uz) * inv_taper_cells_[2]);
      w_box = wx * wy * wz;
    } else if (ux >= 1.0 && ux <= upper_idx_[0] &&
               uy >= 1.0 && uy <= upper_idx_[1] &&
               uz >= 1.0 && uz <= upper_idx_[2]) {
      w_box = 1.0;
    }

    if (w_box > 0.0) {
      const int nx = spec_.grid_shape[0];
      const int ny = spec_.grid_shape[1];
      const int nz = spec_.grid_shape[2];
      const int ix = std::clamp(static_cast<int>(std::floor(ux)), 1, nx - 3);
      const int iy = std::clamp(static_cast<int>(std::floor(uy)), 1, ny - 3);
      const int iz = std::clamp(static_cast<int>(std::floor(uz)), 1, nz - 3);

      auto bspline_weights = [](double t, double w[4]) noexcept {
        t = std::clamp(t, 0.0, 1.0);
        const double om = 1.0 - t;
        const double t2 = t * t;
        const double t3 = t2 * t;
        w[0] = (om * om * om) * (1.0 / 6.0);
        w[1] = (3.0 * t3 - 6.0 * t2 + 4.0) * (1.0 / 6.0);
        w[2] = (-3.0 * t3 + 3.0 * t2 + 3.0 * t + 1.0) * (1.0 / 6.0);
        w[3] = t3 * (1.0 / 6.0);
      };

      double bx[4], by[4], bz[4];
      bspline_weights(ux - static_cast<double>(ix), bx);
      bspline_weights(uy - static_cast<double>(iy), by);
      bspline_weights(uz - static_cast<double>(iz), bz);

      const double* coeffs =
          (spin_channel == 1 && !spec_.bspline_coeffs_beta_3d.empty())
              ? spec_.bspline_coeffs_beta_3d.data()
              : spec_.bspline_coeffs_3d.data();

      double dv = 0.0;
      for (int a = 0; a < 4; ++a) {
        const std::size_t base_x = static_cast<std::size_t>(ix - 1 + a) * stride_x_;
        double acc_y = 0.0;
        for (int b = 0; b < 4; ++b) {
          const double* p =
              coeffs + base_x + static_cast<std::size_t>(iy - 1 + b) * stride_y_ +
              static_cast<std::size_t>(iz - 1);
          const double acc_z = bz[0] * p[0] + bz[1] * p[1] + bz[2] * p[2] + bz[3] * p[3];
          acc_y = std::fma(by[b], acc_z, acc_y);
        }
        dv = std::fma(bx[a], acc_y, dv);
      }
      acc = std::fma(w_box, dv, acc);
    }
  }

  return acc;
}

double FDEEvaluator::eval_point(const double r[3], int spin_channel) const noexcept {
  if (!active_) return 0.0;
  if (spec_.smooth_enabled) {
    return eval_point_smooth(r, spin_channel);
  }
  if (!has_grid_) return 0.0;

  const double idx_x = (r[0] - spec_.box_origin[0]) / spec_.spacings[0];
  const double idx_y = (r[1] - spec_.box_origin[1]) / spec_.spacings[1];
  const double idx_z = (r[2] - spec_.box_origin[2]) / spec_.spacings[2];

  const bool in_box = (idx_x >= 1.0 && idx_x <= upper_idx_[0]) &&
                      (idx_y >= 1.0 && idx_y <= upper_idx_[1]) &&
                      (idx_z >= 1.0 && idx_z <= upper_idx_[2]);

  if (in_box) {
    const int i0 = std::clamp(static_cast<int>(std::floor(idx_x)), 0, spec_.grid_shape[0] - 2);
    const int j0 = std::clamp(static_cast<int>(std::floor(idx_y)), 0, spec_.grid_shape[1] - 2);
    const int k0 = std::clamp(static_cast<int>(std::floor(idx_z)), 0, spec_.grid_shape[2] - 2);

    const double tx = idx_x - static_cast<double>(i0);
    const double ty = idx_y - static_cast<double>(j0);
    const double tz = idx_z - static_cast<double>(k0);

    const double* v =
        (spin_channel == 1 && !spec_.v_emb_beta_3d.empty())
            ? spec_.v_emb_beta_3d.data()
            : spec_.v_emb_3d.data();
    const std::size_t off00 = static_cast<std::size_t>(i0) * stride_x_ +
                              static_cast<std::size_t>(j0) * stride_y_ +
                              static_cast<std::size_t>(k0);
    const std::size_t off01 = off00 + stride_y_;
    const std::size_t off10 = off00 + stride_x_;
    const std::size_t off11 = off10 + stride_y_;

    const double c00 = (1.0 - tz) * v[off00] + tz * v[off00 + 1];
    const double c01 = (1.0 - tz) * v[off01] + tz * v[off01 + 1];
    const double c10 = (1.0 - tz) * v[off10] + tz * v[off10 + 1];
    const double c11 = (1.0 - tz) * v[off11] + tz * v[off11 + 1];

    const double y0 = (1.0 - ty) * c00 + ty * c01;
    const double y1 = (1.0 - ty) * c10 + ty * c11;
    return (1.0 - tx) * y0 + tx * y1;
  }

  const std::size_t n_b = spec_.q_eff_B.size();
  if (n_b == 0) return 0.0;

  const double* rb = spec_.r_atoms_B.data();
  const double* qb = spec_.q_eff_B.data();
  double v_far = 0.0;
  for (std::size_t b = 0; b < n_b; ++b) {
    const double dx = r[0] - rb[3 * b + 0];
    const double dy = r[1] - rb[3 * b + 1];
    const double dz = r[2] - rb[3 * b + 2];
    const double dist = std::max(std::sqrt(dx * dx + dy * dy + dz * dz + 1e-16), 1e-6);
    v_far -= qb[b] / dist;
  }
  return v_far;
}

double FDEEvaluator::eval_polarizable_walker(core::ConstMatrixView R) const noexcept {
  if (!active_ || !spec_.has_polarizable()) return 0.0;
  const std::size_t ne = R.size() / 3;
  const std::size_t n_pol = spec_.pol_alpha.size();
  const bool has_cp = (spec_.pol_cp_factor != 0.0);
  const bool has_e_mean = !spec_.pol_E_mean.empty();
  const bool contig = R.is_contiguous();

  double v_pol = spec_.pol_self_energy;
  for (std::size_t b = 0; b < n_pol; ++b) {
    const double* rb = spec_.pol_coords.data() + 3 * b;
    double ex = pol_E_nuc_[3 * b + 0];
    double ey = pol_E_nuc_[3 * b + 1];
    double ez = pol_E_nuc_[3 * b + 2];

    if (contig) {
      const double* ptr = R.data();
      for (std::size_t ie = 0; ie < ne; ++ie) {
        const double d[3] = {
            rb[0] - ptr[3 * ie + 0],
            rb[1] - ptr[3 * ie + 1],
            rb[2] - ptr[3 * ie + 2],
        };
        double fk[3];
        eval_damped_field_kernel(d, spec_.pol_thole_a, fk);
        ex -= fk[0];
        ey -= fk[1];
        ez -= fk[2];
      }
    } else {
      for (std::size_t r = 0; r < R.rows(); ++r) {
        const double* row = R.row_ptr(r);
        for (std::size_t c = 0; c + 2 < R.cols(); c += 3) {
          const double d[3] = {rb[0] - row[c + 0], rb[1] - row[c + 1], rb[2] - row[c + 2]};
          double fk[3];
          eval_damped_field_kernel(d, spec_.pol_thole_a, fk);
          ex -= fk[0];
          ey -= fk[1];
          ez -= fk[2];
        }
      }
    }

    const double* mu = spec_.pol_mu_induced_mean.data() + 3 * b;
    v_pol -= (mu[0] * ex + mu[1] * ey + mu[2] * ez);

    if (has_cp) {
      const double emx = has_e_mean ? spec_.pol_E_mean[3 * b + 0] : 0.0;
      const double emy = has_e_mean ? spec_.pol_E_mean[3 * b + 1] : 0.0;
      const double emz = has_e_mean ? spec_.pol_E_mean[3 * b + 2] : 0.0;
      const double dex = ex - emx;
      const double dey = ey - emy;
      const double dez = ez - emz;
      v_pol -= 0.5 * spec_.pol_cp_factor * spec_.pol_alpha[b] *
               (dex * dex + dey * dey + dez * dez);
    }
  }
  return v_pol;
}

double FDEEvaluator::eval_electrons_only(core::ConstMatrixView R, int n_alpha_override) const noexcept {
  if (!active_) return 0.0;
  const std::size_t ne = R.size() / 3;
  const bool spin_pol = spec_.has_spin_potential();
  int na_eff = static_cast<int>(ne);
  if (spin_pol) {
    if (n_alpha_override >= 0) {
      na_eff = n_alpha_override;
    } else if (default_n_alpha_ >= 0) {
      na_eff = default_n_alpha_;
    } else {
      na_eff = static_cast<int>(ne / 2);
    }
  }

  double sum = 0.0;
  if (ne > 0 && (spec_.smooth_enabled || has_grid_ || !spec_.q_eff_B.empty())) {
    if (R.is_contiguous()) {
      const double* ptr = R.data();
      for (std::size_t i = 0; i < ne; ++i) {
        const int sp_ch = (spin_pol && static_cast<int>(i) >= na_eff) ? 1 : 0;
        sum += eval_point(ptr + 3 * i, sp_ch);
      }
    } else {
      std::size_t e_idx = 0;
      for (std::size_t r = 0; r < R.rows(); ++r) {
        const double* row = R.row_ptr(r);
        for (std::size_t c = 0; c + 2 < R.cols(); c += 3, ++e_idx) {
          const int sp_ch = (spin_pol && static_cast<int>(e_idx) >= na_eff) ? 1 : 0;
          sum += eval_point(row + c, sp_ch);
        }
      }
    }
  }
  if (spec_.has_polarizable()) {
    sum += eval_polarizable_walker(R);
  }
  return sum;
}

void FDEEvaluator::eval_batch(core::ConstMatrixView positions_b_x_d,
                              double* v_out,
                              bool include_const_energy,
                              int num_threads,
                              int n_alpha_override) const {
  const std::size_t B = positions_b_x_d.rows();
  if (B == 0) return;
  if (positions_b_x_d.cols() % 3 != 0) {
    throw std::invalid_argument("FDEEvaluator::eval_batch: cols must be divisible by 3");
  }
  const std::size_t ne = positions_b_x_d.cols() / 3;
  const double e_const = (active_ && include_const_energy) ? spec_.const_energy : 0.0;

  if (!active_) {
    std::fill(v_out, v_out + B, 0.0);
    return;
  }

  core::parallel_for_walkers(
      B, 0ULL, 0ULL,
      [&](std::size_t w, core::Arena&, core::PCG64&) {
        const core::ConstMatrixView R_w(positions_b_x_d.row_ptr(w), ne, 3);
        v_out[w] = eval_electrons_only(R_w, n_alpha_override) + e_const;
      },
      core::global_arena_pool(), num_threads, core::WalkerSchedule::kStatic);
}

}  // namespace ferminet::ham
