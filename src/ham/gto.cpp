#include "ferminet/ham/gto.hpp"
#include "ferminet/ham/elements.hpp"
#include "ferminet/ham/ewald.hpp"
#include "ferminet/ham/units.hpp"
#include "tables_internal.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>

namespace ferminet::ham {

namespace {

constexpr double kPi = 3.141592653589793238462643383279502884;
constexpr int kMaxSupportedL = 6;
constexpr std::size_t kMaxCart = (kMaxSupportedL + 1) * (kMaxSupportedL + 2) / 2;  // 28

inline std::size_t shell_func_count(int l, bool cartesian) noexcept {
  return cartesian ? static_cast<std::size_t>((l + 1) * (l + 2) / 2)
                   : static_cast<std::size_t>(2 * l + 1);
}

inline double angular_sp_prefactor(int l) noexcept {
  if (l == 0) {
    return 1.0 / std::sqrt(4.0 * kPi);
  }
  if (l == 1) {
    return std::sqrt(3.0 / (4.0 * kPi));
  }
  return 1.0;
}

/// Evaluate Cartesian monomials `P`, `dP/d{x,y,z}`, and `d^2P/d{xx,xy,xz,yy,yz,zz}` at `(x, y, z)`
/// in PySCF lexicographic descending order (`for lx = l..0, for ly = l-lx..0, lz = l-lx-ly`).
inline void eval_cartesian_poly_val(int l,
                                    double x,
                                    double y,
                                    double z,
                                    double* poly_out) noexcept {
  double px[kMaxSupportedL + 1];
  double py[kMaxSupportedL + 1];
  double pz[kMaxSupportedL + 1];
  px[0] = 1.0;
  py[0] = 1.0;
  pz[0] = 1.0;
  for (int k = 1; k <= l; ++k) {
    px[k] = px[k - 1] * x;
    py[k] = py[k - 1] * y;
    pz[k] = pz[k - 1] * z;
  }
  std::size_t idx = 0;
  for (int lx = l; lx >= 0; --lx) {
    for (int ly = l - lx; ly >= 0; --ly) {
      const int lz = l - lx - ly;
      poly_out[idx++] = px[lx] * py[ly] * pz[lz];
    }
  }
}

inline void eval_cartesian_poly_hess(int l,
                                     double x,
                                     double y,
                                     double z,
                                     double* P,
                                     double* Px,
                                     double* Py,
                                     double* Pz,
                                     double* Pxx,
                                     double* Pxy,
                                     double* Pxz,
                                     double* Pyy,
                                     double* Pyz,
                                     double* Pzz) noexcept {
  double px[kMaxSupportedL + 1], dpx[kMaxSupportedL + 1], ddpx[kMaxSupportedL + 1];
  double py[kMaxSupportedL + 1], dpy[kMaxSupportedL + 1], ddpy[kMaxSupportedL + 1];
  double pz[kMaxSupportedL + 1], dpz[kMaxSupportedL + 1], ddpz[kMaxSupportedL + 1];

  px[0] = 1.0; dpx[0] = 0.0; ddpx[0] = 0.0;
  py[0] = 1.0; dpy[0] = 0.0; ddpy[0] = 0.0;
  pz[0] = 1.0; dpz[0] = 0.0; ddpz[0] = 0.0;

  for (int k = 1; k <= l; ++k) {
    px[k] = px[k - 1] * x;
    py[k] = py[k - 1] * y;
    pz[k] = pz[k - 1] * z;
    dpx[k] = static_cast<double>(k) * px[k - 1];
    dpy[k] = static_cast<double>(k) * py[k - 1];
    dpz[k] = static_cast<double>(k) * pz[k - 1];
    ddpx[k] = (k >= 2) ? static_cast<double>(k * (k - 1)) * px[k - 2] : 0.0;
    ddpy[k] = (k >= 2) ? static_cast<double>(k * (k - 1)) * py[k - 2] : 0.0;
    ddpz[k] = (k >= 2) ? static_cast<double>(k * (k - 1)) * pz[k - 2] : 0.0;
  }

  std::size_t idx = 0;
  for (int lx = l; lx >= 0; --lx) {
    for (int ly = l - lx; ly >= 0; --ly) {
      const int lz = l - lx - ly;
      P[idx]   = px[lx] * py[ly] * pz[lz];
      Px[idx]  = dpx[lx] * py[ly] * pz[lz];
      Py[idx]  = px[lx] * dpy[ly] * pz[lz];
      Pz[idx]  = px[lx] * py[ly] * dpz[lz];
      Pxx[idx] = ddpx[lx] * py[ly] * pz[lz];
      Pxy[idx] = dpx[lx] * dpy[ly] * pz[lz];
      Pxz[idx] = dpx[lx] * py[ly] * dpz[lz];
      Pyy[idx] = px[lx] * ddpy[ly] * pz[lz];
      Pyz[idx] = px[lx] * dpy[ly] * dpz[lz];
      Pzz[idx] = px[lx] * py[ly] * ddpz[lz];
      ++idx;
    }
  }
}

}  // namespace

double gaussian_radial_integral(int n, double alpha) noexcept {
  const double n1 = 0.5 * static_cast<double>(n + 1);
  return std::tgamma(n1) / (2.0 * std::pow(alpha, n1));
}

double gto_primitive_norm(int l, double alpha) noexcept {
  return 1.0 / std::sqrt(gaussian_radial_integral(2 * l + 2, 2.0 * alpha));
}

std::vector<double> normalize_gto_contraction(int l,
                                              const std::vector<double>& exponents,
                                              const std::vector<double>& raw_coeffs,
                                              std::size_t n_ctr) {
  if (l < 0 || l > kMaxSupportedL) {
    throw std::invalid_argument("Unsupported GTO angular momentum l=" + std::to_string(l));
  }
  const std::size_t n_prim = exponents.size();
  if (n_prim == 0 || n_ctr == 0 || raw_coeffs.size() != n_prim * n_ctr) {
    throw std::invalid_argument("Invalid GTO contraction dimensions");
  }

  std::vector<double> cs1(n_prim * n_ctr, 0.0);
  for (std::size_t p = 0; p < n_prim; ++p) {
    if (exponents[p] <= 0.0) {
      throw std::invalid_argument("GTO exponent must be strictly positive");
    }
    const double gnorm = gto_primitive_norm(l, exponents[p]);
    for (std::size_t ic = 0; ic < n_ctr; ++ic) {
      cs1[p * n_ctr + ic] = raw_coeffs[p * n_ctr + ic] * gnorm;
    }
  }

  const double ang_fac = angular_sp_prefactor(l);
  std::vector<double> out(n_prim * n_ctr, 0.0);
  for (std::size_t ic = 0; ic < n_ctr; ++ic) {
    double self_ovlp = 0.0;
    for (std::size_t p = 0; p < n_prim; ++p) {
      for (std::size_t q = 0; q < n_prim; ++q) {
        const double spq = gaussian_radial_integral(2 * l + 2, exponents[p] + exponents[q]);
        self_ovlp += cs1[p * n_ctr + ic] * spq * cs1[q * n_ctr + ic];
      }
    }
    const double scale = (self_ovlp > 0.0) ? (ang_fac / std::sqrt(self_ovlp)) : ang_fac;
    for (std::size_t p = 0; p < n_prim; ++p) {
      out[p * n_ctr + ic] = cs1[p * n_ctr + ic] * scale;
    }
  }
  return out;
}

GTOShell AOBasis::make_shell_from_raw(std::size_t atom_idx,
                                      const std::array<double, 3>& center,
                                      int l,
                                      const std::vector<double>& exponents,
                                      const std::vector<double>& raw_coeffs,
                                      std::size_t n_ctr) {
  GTOShell sh;
  sh.atom_idx = atom_idx;
  sh.center = center;
  sh.l = l;
  sh.n_prim = exponents.size();
  sh.n_ctr = n_ctr;
  sh.exponents = exponents;
  sh.norm_coeffs = normalize_gto_contraction(l, exponents, raw_coeffs, n_ctr);
  return sh;
}

GTOShell AOBasis::make_shell_from_bas_env(std::size_t atom_idx,
                                          const std::array<double, 3>& center,
                                          int l,
                                          const std::vector<double>& exponents,
                                          const std::vector<double>& bas_env_coeffs,
                                          std::size_t n_ctr) {
  if (l < 0 || l > kMaxSupportedL) {
    throw std::invalid_argument("Unsupported GTO angular momentum l=" + std::to_string(l));
  }
  if (exponents.size() * n_ctr != bas_env_coeffs.size()) {
    throw std::invalid_argument("bas_env_coeffs size mismatch");
  }
  GTOShell sh;
  sh.atom_idx = atom_idx;
  sh.center = center;
  sh.l = l;
  sh.n_prim = exponents.size();
  sh.n_ctr = n_ctr;
  sh.exponents = exponents;
  sh.norm_coeffs.resize(bas_env_coeffs.size());
  const double fac = angular_sp_prefactor(l);
  for (std::size_t i = 0; i < bas_env_coeffs.size(); ++i) {
    sh.norm_coeffs[i] = bas_env_coeffs[i] * fac;
  }
  return sh;
}

AOBasis::AOBasis(bool cartesian) : cartesian_(cartesian) {
  pbc_shifts_.push_back({0.0, 0.0, 0.0});
}

AOBasis::AOBasis(std::vector<GTOShell> shells, bool cartesian, const LatticeSpec& pbc)
    : shells_(std::move(shells)), cartesian_(cartesian), pbc_(pbc) {
  shell_ao_offsets_.resize(shells_.size());
  std::size_t off = 0;
  double min_alpha = std::numeric_limits<double>::infinity();
  for (std::size_t s = 0; s < shells_.size(); ++s) {
    const GTOShell& sh = shells_[s];
    if (sh.l < 0 || sh.l > kMaxSupportedL) {
      throw std::invalid_argument("Unsupported shell angular momentum l");
    }
    shell_ao_offsets_[s] = off;
    off += sh.n_ctr * shell_func_count(sh.l, cartesian_);
    for (double a : sh.exponents) {
      min_alpha = std::min(min_alpha, a);
    }
  }
  num_ao_ = off;

  if (pbc_.enabled && !shells_.empty() && std::isfinite(min_alpha) && min_alpha > 0.0) {
    const double r_cut = std::sqrt(40.0 / min_alpha);
    pbc_shifts_ = compute_pbc_lattice_shifts(pbc_.lattice.data(), r_cut, true);
  } else {
    pbc_shifts_.push_back({0.0, 0.0, 0.0});
  }
}

void AOBasis::add_pyscf_shell(const std::array<double, 3>& center_bohr,
                              int l,
                              const std::vector<double>& exponents,
                              const std::vector<double>& coeffs,
                              std::size_t n_ctr,
                              bool cartesian,
                              const std::string& coeff_mode,
                              std::size_t atom_idx) {
  if (shells_.empty()) {
    cartesian_ = cartesian;
  } else if (cartesian_ != cartesian) {
    throw std::invalid_argument(
        "AOBasis::add_pyscf_shell: cannot mix spherical and Cartesian shells in the same AOBasis");
  }
  if (exponents.empty() || n_ctr == 0 || coeffs.size() != exponents.size() * n_ctr) {
    throw std::invalid_argument(
        "AOBasis::add_pyscf_shell: coeffs size must equal exponents.size() * n_ctr");
  }

  GTOShell sh;
  if (coeff_mode == "bas_env") {
    sh = make_shell_from_bas_env(atom_idx, center_bohr, l, exponents, coeffs, n_ctr);
  } else if (coeff_mode == "raw") {
    sh = make_shell_from_raw(atom_idx, center_bohr, l, exponents, coeffs, n_ctr);
  } else if (coeff_mode == "norm") {
    if (l < 0 || l > kMaxSupportedL) {
      throw std::invalid_argument("Unsupported GTO angular momentum l=" + std::to_string(l));
    }
    sh.atom_idx = atom_idx;
    sh.center = center_bohr;
    sh.l = l;
    sh.n_prim = exponents.size();
    sh.n_ctr = n_ctr;
    sh.exponents = exponents;
    sh.norm_coeffs = coeffs;
  } else {
    throw std::invalid_argument(
        "AOBasis::add_pyscf_shell: unknown coeff_mode '" + coeff_mode +
        "' (expected 'bas_env', 'raw', or 'norm')");
  }

  shell_ao_offsets_.push_back(num_ao_);
  num_ao_ += sh.n_ctr * shell_func_count(sh.l, cartesian_);
  shells_.push_back(std::move(sh));

  if (pbc_.enabled) {
    double min_alpha = std::numeric_limits<double>::infinity();
    for (const auto& s : shells_) {
      for (double a : s.exponents) min_alpha = std::min(min_alpha, a);
    }
    if (std::isfinite(min_alpha) && min_alpha > 0.0) {
      const double r_cut = std::sqrt(40.0 / min_alpha);
      pbc_shifts_ = compute_pbc_lattice_shifts(pbc_.lattice.data(), r_cut, true);
    }
  } else if (pbc_shifts_.empty()) {
    pbc_shifts_.push_back({0.0, 0.0, 0.0});
  }
}

AOBasis AOBasis::sto3g(const SystemSpec& sys, bool cartesian) {
  std::size_t n_elem = 0;
  const detail::RawSTO3GShell* shells_pool = nullptr;
  const double* exps_pool = nullptr;
  const double* coeffs_pool = nullptr;
  const detail::RawSTO3GElement* elems =
      detail::raw_sto3g_elements(n_elem, shells_pool, exps_pool, coeffs_pool);

  std::vector<GTOShell> shells;
  for (std::size_t ia = 0; ia < sys.atoms.size(); ++ia) {
    const Atom& atom = sys.atoms[ia];
    const int z = atom.atomic_number > 0
                      ? atom.atomic_number
                      : element_by_symbol(atom.symbol).atomic_number;
    const detail::RawSTO3GElement* found = nullptr;
    for (std::size_t e = 0; e < n_elem; ++e) {
      if (elems[e].atomic_number == z) {
        found = &elems[e];
        break;
      }
    }
    if (!found) {
      throw std::invalid_argument("Built-in STO-3G not available for Z=" + std::to_string(z));
    }
    for (std::size_t k = 0; k < found->shell_count; ++k) {
      const detail::RawSTO3GShell& rs = shells_pool[found->shell_offset + k];
      std::vector<double> exps(exps_pool + rs.exp_offset,
                               exps_pool + rs.exp_offset + rs.n_prim);
      std::vector<double> raw_c(coeffs_pool + rs.coeff_offset,
                                coeffs_pool + rs.coeff_offset + rs.n_prim * rs.n_ctr);
      shells.push_back(make_shell_from_raw(ia, atom.coords, rs.l, exps, raw_c, rs.n_ctr));
    }
  }
  return AOBasis(std::move(shells), cartesian, sys.pbc);
}

void AOBasis::eval_ao(const double r[3], double* ao_out) const noexcept {
  if (num_ao_ == 0) return;
  std::memset(ao_out, 0, num_ao_ * sizeof(double));

  double poly[kMaxCart];
  for (std::size_t s = 0; s < shells_.size(); ++s) {
    const GTOShell& sh = shells_[s];
    const int l = sh.l;
    const std::size_t n_prim = sh.n_prim;
    const std::size_t n_ctr = sh.n_ctr;
    std::size_t n_cart = 0, n_sph = 0;
    const double* c2s = cartesian_ ? nullptr : detail::raw_cart2sph_sp(l, n_cart, n_sph);
    if (cartesian_) {
      n_cart = static_cast<std::size_t>((l + 1) * (l + 2) / 2);
    }
    const std::size_t n_ang = cartesian_ ? n_cart : n_sph;
    double* dst_base = ao_out + shell_ao_offsets_[s];

    double dx0 = r[0] - sh.center[0];
    double dy0 = r[1] - sh.center[1];
    double dz0 = r[2] - sh.center[2];
    if (pbc_.enabled) {
      const double d_in[3] = {dx0, dy0, dz0};
      const auto wrapped = reduce_to_centered_cell(d_in, pbc_.lattice.data(), pbc_.inv_lattice.data());
      dx0 = wrapped[0];
      dy0 = wrapped[1];
      dz0 = wrapped[2];
    }

    for (const auto& shift : pbc_shifts_) {
      const double x = dx0 + shift[0];
      const double y = dy0 + shift[1];
      const double z = dz0 + shift[2];
      const double r2 = x * x + y * y + z * z;
      eval_cartesian_poly_val(l, x, y, z, poly);

      // Transform polynomial vector [n_cart] -> angular vector [n_ang] ONCE per shift!
      double ang[kMaxCart];
      if (cartesian_) {
        std::memcpy(ang, poly, n_cart * sizeof(double));
      } else {
        for (std::size_t m = 0; m < n_sph; ++m) {
          double sum = 0.0;
          for (std::size_t c = 0; c < n_cart; ++c) {
            sum += poly[c] * c2s[c * n_sph + m];
          }
          ang[m] = sum;
        }
      }

      for (std::size_t p = 0; p < n_prim; ++p) {
        const double e = std::exp(-sh.exponents[p] * r2);
        const double* cp = sh.norm_coeffs.data() + p * n_ctr;
        for (std::size_t ic = 0; ic < n_ctr; ++ic) {
          const double rad = cp[ic] * e;
          double* dst = dst_base + ic * n_ang;
          for (std::size_t m = 0; m < n_ang; ++m) {
            dst[m] += rad * ang[m];
          }
        }
      }
    }
  }
}

void AOBasis::eval_ao_batch(core::ConstMatrixView R, core::MatrixView<double> ao_out) const noexcept {
  assert(R.cols() == 3 && ao_out.rows() == R.rows() && ao_out.cols() == num_ao_);
  for (std::size_t i = 0; i < R.rows(); ++i) {
    eval_ao(R.row_ptr(i), ao_out.row_ptr(i));
  }
}

void AOBasis::eval_ao_hess(const double r[3],
                           double* ao_val_out,
                           core::MatrixView<double> ao_grad_3_x_nao,
                           core::MatrixView<double> ao_hess_6_x_nao) const noexcept {
  if (num_ao_ == 0) return;
  assert(ao_grad_3_x_nao.rows() == 3 && ao_grad_3_x_nao.cols() == num_ao_);
  assert(ao_hess_6_x_nao.rows() == 6 && ao_hess_6_x_nao.cols() == num_ao_);

  std::memset(ao_val_out, 0, num_ao_ * sizeof(double));
  ao_grad_3_x_nao.set_zero();
  ao_hess_6_x_nao.set_zero();

  double P[kMaxCart], Px[kMaxCart], Py[kMaxCart], Pz[kMaxCart];
  double Pxx[kMaxCart], Pxy[kMaxCart], Pxz[kMaxCart], Pyy[kMaxCart], Pyz[kMaxCart], Pzz[kMaxCart];
  double A0[kMaxCart], Ax[kMaxCart], Ay[kMaxCart], Az[kMaxCart];
  double Axx[kMaxCart], Axy[kMaxCart], Axz[kMaxCart], Ayy[kMaxCart], Ayz[kMaxCart], Azz[kMaxCart];

  double* gx_out = ao_grad_3_x_nao.row_ptr(0);
  double* gy_out = ao_grad_3_x_nao.row_ptr(1);
  double* gz_out = ao_grad_3_x_nao.row_ptr(2);
  double* hxx_out = ao_hess_6_x_nao.row_ptr(0);
  double* hxy_out = ao_hess_6_x_nao.row_ptr(1);
  double* hxz_out = ao_hess_6_x_nao.row_ptr(2);
  double* hyy_out = ao_hess_6_x_nao.row_ptr(3);
  double* hyz_out = ao_hess_6_x_nao.row_ptr(4);
  double* hzz_out = ao_hess_6_x_nao.row_ptr(5);

  for (std::size_t s = 0; s < shells_.size(); ++s) {
    const GTOShell& sh = shells_[s];
    const int l = sh.l;
    const std::size_t n_prim = sh.n_prim;
    const std::size_t n_ctr = sh.n_ctr;
    std::size_t n_cart = 0, n_sph = 0;
    const double* c2s = cartesian_ ? nullptr : detail::raw_cart2sph_sp(l, n_cart, n_sph);
    if (cartesian_) {
      n_cart = static_cast<std::size_t>((l + 1) * (l + 2) / 2);
    }
    const std::size_t n_ang = cartesian_ ? n_cart : n_sph;
    const std::size_t base_off = shell_ao_offsets_[s];

    double dx0 = r[0] - sh.center[0];
    double dy0 = r[1] - sh.center[1];
    double dz0 = r[2] - sh.center[2];
    if (pbc_.enabled) {
      const double d_in[3] = {dx0, dy0, dz0};
      const auto wrapped = reduce_to_centered_cell(d_in, pbc_.lattice.data(), pbc_.inv_lattice.data());
      dx0 = wrapped[0];
      dy0 = wrapped[1];
      dz0 = wrapped[2];
    }

    for (const auto& shift : pbc_shifts_) {
      const double x = dx0 + shift[0];
      const double y = dy0 + shift[1];
      const double z = dz0 + shift[2];
      const double r2 = x * x + y * y + z * z;

      eval_cartesian_poly_hess(l, x, y, z, P, Px, Py, Pz, Pxx, Pxy, Pxz, Pyy, Pyz, Pzz);

      if (cartesian_) {
        std::memcpy(A0, P, n_cart * sizeof(double));
        std::memcpy(Ax, Px, n_cart * sizeof(double));
        std::memcpy(Ay, Py, n_cart * sizeof(double));
        std::memcpy(Az, Pz, n_cart * sizeof(double));
        std::memcpy(Axx, Pxx, n_cart * sizeof(double));
        std::memcpy(Axy, Pxy, n_cart * sizeof(double));
        std::memcpy(Axz, Pxz, n_cart * sizeof(double));
        std::memcpy(Ayy, Pyy, n_cart * sizeof(double));
        std::memcpy(Ayz, Pyz, n_cart * sizeof(double));
        std::memcpy(Azz, Pzz, n_cart * sizeof(double));
      } else {
        for (std::size_t m = 0; m < n_sph; ++m) {
          double s0 = 0.0, sx = 0.0, sy = 0.0, sz = 0.0;
          double sxx = 0.0, sxy = 0.0, sxz = 0.0, syy = 0.0, syz = 0.0, szz = 0.0;
          for (std::size_t c = 0; c < n_cart; ++c) {
            const double t = c2s[c * n_sph + m];
            s0  += P[c] * t;
            sx  += Px[c] * t;
            sy  += Py[c] * t;
            sz  += Pz[c] * t;
            sxx += Pxx[c] * t;
            sxy += Pxy[c] * t;
            sxz += Pxz[c] * t;
            syy += Pyy[c] * t;
            syz += Pyz[c] * t;
            szz += Pzz[c] * t;
          }
          A0[m]  = s0;  Ax[m]  = sx;  Ay[m]  = sy;  Az[m]  = sz;
          Axx[m] = sxx; Axy[m] = sxy; Axz[m] = sxz; Ayy[m] = syy; Ayz[m] = syz; Azz[m] = szz;
        }
      }

      for (std::size_t ic = 0; ic < n_ctr; ++ic) {
        double R0 = 0.0, R1 = 0.0, R2 = 0.0;
        for (std::size_t p = 0; p < n_prim; ++p) {
          const double alpha = sh.exponents[p];
          const double ce = sh.norm_coeffs[p * n_ctr + ic] * std::exp(-alpha * r2);
          R0 += ce;
          R1 -= 2.0 * alpha * ce;
          R2 += 4.0 * alpha * alpha * ce;
        }

        const double xR1 = x * R1;
        const double yR1 = y * R1;
        const double zR1 = z * R1;
        const double R1_xxR2 = R1 + x * x * R2;
        const double R1_yyR2 = R1 + y * y * R2;
        const double R1_zzR2 = R1 + z * z * R2;
        const double xyR2 = x * y * R2;
        const double xzR2 = x * z * R2;
        const double yzR2 = y * z * R2;

        const std::size_t off = base_off + ic * n_ang;
        for (std::size_t m = 0; m < n_ang; ++m) {
          const double a0 = A0[m];
          const double ax = Ax[m];
          const double ay = Ay[m];
          const double az = Az[m];
          ao_val_out[off + m] += R0 * a0;
          gx_out[off + m]     += R0 * ax + xR1 * a0;
          gy_out[off + m]     += R0 * ay + yR1 * a0;
          gz_out[off + m]     += R0 * az + zR1 * a0;
          hxx_out[off + m]    += R0 * Axx[m] + 2.0 * xR1 * ax + R1_xxR2 * a0;
          hxy_out[off + m]    += R0 * Axy[m] + xR1 * ay + yR1 * ax + xyR2 * a0;
          hxz_out[off + m]    += R0 * Axz[m] + xR1 * az + zR1 * ax + xzR2 * a0;
          hyy_out[off + m]    += R0 * Ayy[m] + 2.0 * yR1 * ay + R1_yyR2 * a0;
          hyz_out[off + m]    += R0 * Ayz[m] + yR1 * az + zR1 * ay + yzR2 * a0;
          hzz_out[off + m]    += R0 * Azz[m] + 2.0 * zR1 * az + R1_zzR2 * a0;
        }
      }
    }
  }
}

}  // namespace ferminet::ham
