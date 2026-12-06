#include "ferminet/net/features.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstring>

namespace ferminet::net {

namespace {

constexpr double kTwoPi = 6.283185307179586476925286766559;

/// Smooth `s(r) = log(1 + r) / r` along with `s'(r)` and `s''(r)` (cancellation-free at `r -> 0`).
inline void rescale_scale_and_derivs(double r, double& s, double& ds, double& d2s) noexcept {
  if (r < 1e-4) {
    // s(r) = 1 - r/2 + r^2/3 - r^3/4 + r^4/5 - r^5/6 + r^6/7 - r^7/8
    const double r2 = r * r;
    const double r3 = r2 * r;
    const double r4 = r2 * r2;
    const double r5 = r4 * r;
    const double r6 = r3 * r3;
    s = 1.0 - 0.5 * r + (1.0 / 3.0) * r2 - 0.25 * r3 + 0.2 * r4 - (1.0 / 6.0) * r5 + (1.0 / 7.0) * r6;
    ds = -0.5 + (2.0 / 3.0) * r - 0.75 * r2 + 0.8 * r3 - (5.0 / 6.0) * r4 + (6.0 / 7.0) * r5;
    d2s = (2.0 / 3.0) - 1.5 * r + 2.4 * r2 - (10.0 / 3.0) * r3 + (30.0 / 7.0) * r4;
  } else {
    const double lp = std::log1p(r);
    const double inv_r = 1.0 / r;
    const double inv_1pr = 1.0 / (1.0 + r);
    s = lp * inv_r;
    ds = (inv_1pr - s) * inv_r;
    d2s = (2.0 * lp * inv_r - (2.0 + 3.0 * r) * inv_1pr * inv_1pr) * inv_r * inv_r;
  }
}

/// Apply OBC feature mapping `(r, u[3]) -> feat[4]` on a 5-plane (`coord_dim = 3`) local/relative Jet!
/// `u_jet` has shape `(3, 1, 3)` (1 token, 3 channels); `r_jet` has shape `(3, 1, 1)`;
/// `feat_out` has shape `(3, 1, 4)` (`[r_or_log1pr, u_or_scaled[0..2]]`).
inline void eval_obc_pair_5plane_jet(core::jet::ConstJetView u_jet,
                                     core::jet::ConstJetView r_jet,
                                     bool rescale_inputs,
                                     core::jet::JetView<double> feat_out) noexcept {
  const double ux = u_jet.val_ptr()[0];
  const double uy = u_jet.val_ptr()[1];
  const double uz = u_jet.val_ptr()[2];
  const double r = r_jet.val_ptr()[0];

  if (!rescale_inputs) {
    feat_out.val_ptr()[0] = r;
    feat_out.val_ptr()[1] = ux;
    feat_out.val_ptr()[2] = uy;
    feat_out.val_ptr()[3] = uz;
    for (std::size_t d = 0; d < 3; ++d) {
      double* gf = feat_out.grad_ptr(d);
      const double* gu = u_jet.grad_ptr(d);
      gf[0] = r_jet.grad_ptr(d)[0];
      gf[1] = gu[0];
      gf[2] = gu[1];
      gf[3] = gu[2];
    }
    feat_out.lap_ptr()[0] = r_jet.lap_ptr()[0];
    feat_out.lap_ptr()[1] = u_jet.lap_ptr()[0];
    feat_out.lap_ptr()[2] = u_jet.lap_ptr()[1];
    feat_out.lap_ptr()[3] = u_jet.lap_ptr()[2];
    return;
  }

  // Rescaled: feat[0] = log(1 + r), feat[1..3] = u * (log(1 + r) / r) = u * s(r)
  const double inv_1pr = 1.0 / (1.0 + r);
  const double inv_1pr2 = inv_1pr * inv_1pr;
  double s = 0.0, ds = 0.0, d2s = 0.0;
  rescale_scale_and_derivs(r, s, ds, d2s);

  const double gr0 = r_jet.grad_ptr(0)[0];
  const double gr1 = r_jet.grad_ptr(1)[0];
  const double gr2 = r_jet.grad_ptr(2)[0];
  const double gr_norm2 = gr0 * gr0 + gr1 * gr1 + gr2 * gr2;
  const double lap_r = r_jet.lap_ptr()[0];

  // Jet of log(1 + r): f'(r) = 1/(1+r), f''(r) = -1/(1+r)^2
  feat_out.val_ptr()[0] = std::log1p(r);
  feat_out.grad_ptr(0)[0] = inv_1pr * gr0;
  feat_out.grad_ptr(1)[0] = inv_1pr * gr1;
  feat_out.grad_ptr(2)[0] = inv_1pr * gr2;
  feat_out.lap_ptr()[0] = inv_1pr * lap_r - inv_1pr2 * gr_norm2;

  // Jet of s(r):
  const double gs0 = ds * gr0;
  const double gs1 = ds * gr1;
  const double gs2 = ds * gr2;
  const double lap_s = ds * lap_r + d2s * gr_norm2;

  const double u_vals[3] = {ux, uy, uz};
  for (int a = 0; a < 3; ++a) {
    feat_out.val_ptr()[1 + a] = u_vals[a] * s;
    const double gu0 = u_jet.grad_ptr(0)[a];
    const double gu1 = u_jet.grad_ptr(1)[a];
    const double gu2 = u_jet.grad_ptr(2)[a];
    feat_out.grad_ptr(0)[1 + a] = gu0 * s + u_vals[a] * gs0;
    feat_out.grad_ptr(1)[1 + a] = gu1 * s + u_vals[a] * gs1;
    feat_out.grad_ptr(2)[1 + a] = gu2 * s + u_vals[a] * gs2;
    const double dot_gu_gs = gu0 * gs0 + gu1 * gs1 + gu2 * gs2;
    feat_out.lap_ptr()[1 + a] = u_jet.lap_ptr()[a] * s + u_vals[a] * lap_s + 2.0 * dot_gu_gs;
  }
}

/// Apply ZORA core feature mapping `(r, u[3], z_scale) -> core_feat[4]` on a 5-plane local Jet:
/// `core_feat = [log(1 + z*r), z * u[0..2] / (1 + z*r)]`.
inline void eval_zora_core_5plane_jet(core::jet::ConstJetView u_jet,
                                      core::jet::ConstJetView r_jet,
                                      double z_scale,
                                      core::jet::JetView<double> feat_out) noexcept {
  const double ux = u_jet.val_ptr()[0];
  const double uy = u_jet.val_ptr()[1];
  const double uz = u_jet.val_ptr()[2];
  const double r = r_jet.val_ptr()[0];

  const double zr = z_scale * r;
  const double g = z_scale / (1.0 + zr);
  const double dg = -g * g;
  const double d2g = 2.0 * g * g * g;

  const double gr0 = r_jet.grad_ptr(0)[0];
  const double gr1 = r_jet.grad_ptr(1)[0];
  const double gr2 = r_jet.grad_ptr(2)[0];
  const double gr_norm2 = gr0 * gr0 + gr1 * gr1 + gr2 * gr2;
  const double lap_r = r_jet.lap_ptr()[0];

  feat_out.val_ptr()[0] = std::log1p(zr);
  feat_out.grad_ptr(0)[0] = g * gr0;
  feat_out.grad_ptr(1)[0] = g * gr1;
  feat_out.grad_ptr(2)[0] = g * gr2;
  feat_out.lap_ptr()[0] = g * lap_r + dg * gr_norm2;

  const double gg0 = dg * gr0;
  const double gg1 = dg * gr1;
  const double gg2 = dg * gr2;
  const double lap_g = dg * lap_r + d2g * gr_norm2;

  const double u_vals[3] = {ux, uy, uz};
  for (int a = 0; a < 3; ++a) {
    feat_out.val_ptr()[1 + a] = u_vals[a] * g;
    const double gu0 = u_jet.grad_ptr(0)[a];
    const double gu1 = u_jet.grad_ptr(1)[a];
    const double gu2 = u_jet.grad_ptr(2)[a];
    feat_out.grad_ptr(0)[1 + a] = gu0 * g + u_vals[a] * gg0;
    feat_out.grad_ptr(1)[1 + a] = gu1 * g + u_vals[a] * gg1;
    feat_out.grad_ptr(2)[1 + a] = gu2 * g + u_vals[a] * gg2;
    const double dot_gu_gg = gu0 * gg0 + gu1 * gg1 + gu2 * gg2;
    feat_out.lap_ptr()[1 + a] = u_jet.lap_ptr()[a] * g + u_vals[a] * lap_g + 2.0 * dot_gu_gg;
  }
}

/// Apply PBC feature mapping `u_jet (3, 1, 3)` -> `feat_out (3, 1, C_out)` (`7` if `include_dist` else `6`):
///   `([r_per_or_log1p], sin(2*pi*s_0..2), cos(2*pi*s_0..2))` where `s = B * u`.
inline void eval_pbc_pair_5plane_jet(const FeatureLayerSpec& spec,
                                     core::jet::ConstJetView u_jet,
                                     bool include_dist,
                                     bool rescale_dist,
                                     bool zero_dist_self,
                                     core::jet::JetView<double> feat_out) noexcept {
  // 1. Fractional coordinate 5-plane jet `s_m = sum_l B(m, l) * u_l`
  double s_val[3]{0.0, 0.0, 0.0};
  double s_grad[3][3]{};  // [d][m]
  double s_lap[3]{0.0, 0.0, 0.0};

  for (int m = 0; m < 3; ++m) {
    const double b0 = spec.inv_lattice[3 * m + 0];
    const double b1 = spec.inv_lattice[3 * m + 1];
    const double b2 = spec.inv_lattice[3 * m + 2];
    s_val[m] = b0 * u_jet.val_ptr()[0] + b1 * u_jet.val_ptr()[1] + b2 * u_jet.val_ptr()[2];
    for (int d = 0; d < 3; ++d) {
      const double* gu = u_jet.grad_ptr(d);
      s_grad[d][m] = b0 * gu[0] + b1 * gu[1] + b2 * gu[2];
    }
    s_lap[m] = b0 * u_jet.lap_ptr()[0] + b1 * u_jet.lap_ptr()[1] + b2 * u_jet.lap_ptr()[2];
  }

  double sin_v[3], cos_v[3];
  for (int m = 0; m < 3; ++m) {
    sin_v[m] = std::sin(kTwoPi * s_val[m]);
    cos_v[m] = std::cos(kTwoPi * s_val[m]);
  }

  const std::size_t off = include_dist ? 1 : 0;

  // 2. Periodized vector features `[sin(2*pi*s), cos(2*pi*s)]`:
  for (int m = 0; m < 3; ++m) {
    const double sg0 = s_grad[0][m], sg1 = s_grad[1][m], sg2 = s_grad[2][m];
    const double sg_norm2 = sg0 * sg0 + sg1 * sg1 + sg2 * sg2;
    const double k2 = kTwoPi * kTwoPi;

    // sin(2*pi*s_m):
    feat_out.val_ptr()[off + m] = sin_v[m];
    feat_out.grad_ptr(0)[off + m] = kTwoPi * cos_v[m] * sg0;
    feat_out.grad_ptr(1)[off + m] = kTwoPi * cos_v[m] * sg1;
    feat_out.grad_ptr(2)[off + m] = kTwoPi * cos_v[m] * sg2;
    feat_out.lap_ptr()[off + m] = kTwoPi * cos_v[m] * s_lap[m] - k2 * sin_v[m] * sg_norm2;

    // cos(2*pi*s_m):
    feat_out.val_ptr()[off + 3 + m] = cos_v[m];
    feat_out.grad_ptr(0)[off + 3 + m] = -kTwoPi * sin_v[m] * sg0;
    feat_out.grad_ptr(1)[off + 3 + m] = -kTwoPi * sin_v[m] * sg1;
    feat_out.grad_ptr(2)[off + 3 + m] = -kTwoPi * sin_v[m] * sg2;
    feat_out.lap_ptr()[off + 3 + m] = -kTwoPi * sin_v[m] * s_lap[m] - k2 * cos_v[m] * sg_norm2;
  }

  if (!include_dist) return;

  if (zero_dist_self) {
    feat_out.val_ptr()[0] = 0.0;
    feat_out.grad_ptr(0)[0] = 0.0;
    feat_out.grad_ptr(1)[0] = 0.0;
    feat_out.grad_ptr(2)[0] = 0.0;
    feat_out.lap_ptr()[0] = 0.0;
    return;
  }

  // 3. Periodic norm jet: `rho = (1 / (2*pi)) * sqrt(Q)`, where `Q = a^T M a + b^T M b`,
  //    `a_m = 1 - cos(2*pi*s_m)` (`grad = -grad(cos)`), `b_m = sin(2*pi*s_m)`.
  double a_val[3], b_val[3], a_grad[3][3], b_grad[3][3], a_lap[3], b_lap[3];
  for (int m = 0; m < 3; ++m) {
    a_val[m] = 1.0 - cos_v[m];
    b_val[m] = sin_v[m];
    for (int d = 0; d < 3; ++d) {
      b_grad[d][m] = feat_out.grad_ptr(d)[off + m];
      a_grad[d][m] = -feat_out.grad_ptr(d)[off + 3 + m];
    }
    b_lap[m] = feat_out.lap_ptr()[off + m];
    a_lap[m] = -feat_out.lap_ptr()[off + 3 + m];
  }

  // Since `M` is symmetric 3x3:
  //   Q = sum_{m,n} M_{mn} (a_m a_n + b_m b_n)
  //   d_d Q = 2 * sum_{m,n} M_{mn} (a_m d_d a_n + b_m d_d b_n)
  //   lap Q = 2 * sum_{m,n} M_{mn} (a_m lap a_n + b_m lap b_n + sum_d (d_d a_m d_d a_n + d_d b_m d_d b_n))
  double Q_val = 0.0;
  double Q_grad[3]{0.0, 0.0, 0.0};
  double Q_lap = 0.0;
  for (int m = 0; m < 3; ++m) {
    for (int n = 0; n < 3; ++n) {
      const double Mmn = spec.metric[3 * m + n];
      Q_val += Mmn * (a_val[m] * a_val[n] + b_val[m] * b_val[n]);
      double grad_dot = 0.0;
      for (int d = 0; d < 3; ++d) {
        Q_grad[d] += 2.0 * Mmn * (a_val[m] * a_grad[d][n] + b_val[m] * b_grad[d][n]);
        grad_dot += a_grad[d][m] * a_grad[d][n] + b_grad[d][m] * b_grad[d][n];
      }
      Q_lap += 2.0 * Mmn * (a_val[m] * a_lap[n] + b_val[m] * b_lap[n] + grad_dot);
    }
  }

  const double sqrt_Q = std::sqrt(std::max(Q_val, 0.0));
  const double inv_2pi = 1.0 / kTwoPi;
  const double rho = inv_2pi * sqrt_Q;
  double rho_grad[3]{0.0, 0.0, 0.0};
  double rho_lap = 0.0;
  if (sqrt_Q > 1e-30) {
    const double inv_2sqrtQ = 0.5 / sqrt_Q;
    for (int d = 0; d < 3; ++d) {
      rho_grad[d] = inv_2pi * inv_2sqrtQ * Q_grad[d];
    }
    const double qg_norm2 = Q_grad[0] * Q_grad[0] + Q_grad[1] * Q_grad[1] + Q_grad[2] * Q_grad[2];
    rho_lap = inv_2pi * (inv_2sqrtQ * Q_lap - (0.25 / (Q_val * sqrt_Q)) * qg_norm2);
  }

  if (!rescale_dist) {
    feat_out.val_ptr()[0] = rho;
    feat_out.grad_ptr(0)[0] = rho_grad[0];
    feat_out.grad_ptr(1)[0] = rho_grad[1];
    feat_out.grad_ptr(2)[0] = rho_grad[2];
    feat_out.lap_ptr()[0] = rho_lap;
  } else {
    const double inv_1pr = 1.0 / (1.0 + rho);
    const double rg_norm2 =
        rho_grad[0] * rho_grad[0] + rho_grad[1] * rho_grad[1] + rho_grad[2] * rho_grad[2];
    feat_out.val_ptr()[0] = std::log1p(rho);
    feat_out.grad_ptr(0)[0] = inv_1pr * rho_grad[0];
    feat_out.grad_ptr(1)[0] = inv_1pr * rho_grad[1];
    feat_out.grad_ptr(2)[0] = inv_1pr * rho_grad[2];
    feat_out.lap_ptr()[0] = inv_1pr * rho_lap - (inv_1pr * inv_1pr) * rg_norm2;
  }
}

/// Cholesky factorization `M = C * C^T` of symmetric positive-definite 3x3 matrix `M`,
/// also filling `C_inv_T = C^{-T}` (upper-triangular!). Returns false if not strictly SPD.
inline bool chol3x3_and_inv_t(const double M[9], double C[9], double C_inv_T[9]) noexcept {
  std::memset(C, 0, 9 * sizeof(double));
  std::memset(C_inv_T, 0, 9 * sizeof(double));

  if (M[0] <= 1e-28) return false;
  const double l00 = std::sqrt(M[0]);
  const double l10 = M[3] / l00;
  const double l20 = M[6] / l00;

  const double d1 = M[4] - l10 * l10;
  if (d1 <= 1e-28) return false;
  const double l11 = std::sqrt(d1);
  const double l21 = (M[7] - l20 * l10) / l11;

  const double d2 = M[8] - l20 * l20 - l21 * l21;
  if (d2 <= 1e-28) return false;
  const double l22 = std::sqrt(d2);

  C[0] = l00;
  C[3] = l10; C[4] = l11;
  C[6] = l20; C[7] = l21; C[8] = l22;

  // Lower-triangular inverse `Linv = C^{-1}`:
  const double i00 = 1.0 / l00;
  const double i11 = 1.0 / l11;
  const double i22 = 1.0 / l22;
  const double i10 = -l10 * i00 * i11;
  const double i21 = -l21 * i11 * i22;
  const double i20 = -(l20 * i00 + l21 * i10) * i22;

  // `C_inv_T = (C^{-1})^T`:
  C_inv_T[0] = i00; C_inv_T[1] = i10; C_inv_T[2] = i20;
  C_inv_T[3] = 0.0; C_inv_T[4] = i11; C_inv_T[5] = i21;
  C_inv_T[6] = 0.0; C_inv_T[7] = 0.0; C_inv_T[8] = i22;
  return true;
}

}  // namespace

FeatureLayerSpec FeatureLayerSpec::from_system(const SystemSpec& sys,
                                               const FeatureLayerConfig& cfg) {
  FeatureLayerSpec spec;
  spec.cfg = cfg;
  spec.natoms = sys.num_atoms();
  spec.nelec = sys.num_electrons();
  spec.ndim = static_cast<std::size_t>(sys.ndim);
  assert(spec.ndim == 3 && "ferminet_cpp FeatureLayer requires ndim == 3");

  spec.z_scale.resize(spec.natoms, 1.0);
  for (std::size_t I = 0; I < spec.natoms; ++I) {
    spec.z_scale[I] = std::max(sys.atoms[I].charge, 1.0);
  }

  if (cfg.kind == FeatureLayerKind::kStandard) {
    spec.d1_in = (cfg.zora_features ? 2 : 1) * spec.natoms * (spec.ndim + 1);
    spec.d2_in = spec.ndim + 1;
  } else {
    spec.d1_in = spec.natoms * (cfg.include_r_ae ? (2 * spec.ndim + 1) : (2 * spec.ndim));
    spec.d2_in = 2 * spec.ndim + 1;
    if (sys.pbc.enabled) {
      spec.lattice = sys.pbc.lattice;
      spec.inv_lattice = sys.pbc.inv_lattice;
    } else {
      const double eye[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
      const LatticeSpec ls = LatticeSpec::from_lattice(eye);
      spec.lattice = ls.lattice;
      spec.inv_lattice = ls.inv_lattice;
    }
    // `M = L^T * L`:
    for (int m = 0; m < 3; ++m) {
      for (int n = 0; n < 3; ++n) {
        double sum = 0.0;
        for (int k = 0; k < 3; ++k) {
          sum += spec.lattice[3 * k + m] * spec.lattice[3 * k + n];
        }
        spec.metric[3 * m + n] = sum;
      }
    }
  }
  return spec;
}

double pbc_periodic_norm_3d(const double metric[9], const double s[3]) noexcept {
  double a[3], b[3];
  for (int m = 0; m < 3; ++m) {
    a[m] = 1.0 - std::cos(kTwoPi * s[m]);
    b[m] = std::sin(kTwoPi * s[m]);
  }
  double q = 0.0;
  for (int m = 0; m < 3; ++m) {
    for (int n = 0; n < 3; ++n) {
      q += metric[3 * m + n] * (a[m] * a[n] + b[m] * b[n]);
    }
  }
  return (1.0 / kTwoPi) * std::sqrt(std::max(q, 0.0));
}

RawCoordFeatures construct_raw_coord_features(core::ConstMatrixView R_ne3,
                                              core::ConstMatrixView atoms_na3,
                                              core::Arena& arena) {
  const std::size_t ne = R_ne3.rows();
  const std::size_t na = atoms_na3.rows();
  assert(R_ne3.cols() == 3 && (na == 0 || atoms_na3.cols() == 3));

  RawCoordFeatures out;
  out.ae = core::make_arena_tensor<double>(arena, {ne, na, 3}, false);
  out.r_ae = core::make_arena_matrix<double>(arena, ne, na, false);
  out.ee = core::make_arena_tensor<double>(arena, {ne, ne, 3}, false);
  out.r_ee = core::make_arena_matrix<double>(arena, ne, ne, false);

  for (std::size_t i = 0; i < ne; ++i) {
    const double rx = R_ne3(i, 0), ry = R_ne3(i, 1), rz = R_ne3(i, 2);
    for (std::size_t I = 0; I < na; ++I) {
      const double dx = rx - atoms_na3(I, 0);
      const double dy = ry - atoms_na3(I, 1);
      const double dz = rz - atoms_na3(I, 2);
      out.ae(i, I, 0) = dx;
      out.ae(i, I, 1) = dy;
      out.ae(i, I, 2) = dz;
      out.r_ae(i, I) = std::sqrt(dx * dx + dy * dy + dz * dz);
    }

    out.ee(i, i, 0) = 0.0;
    out.ee(i, i, 1) = 0.0;
    out.ee(i, i, 2) = 0.0;
    out.r_ee(i, i) = 0.0;

    for (std::size_t j = i + 1; j < ne; ++j) {
      // CRITICAL JAX convention (`networks.py:509`): `ee[i, j] = R[j] - R[i]`!
      const double vx = R_ne3(j, 0) - rx;
      const double vy = R_ne3(j, 1) - ry;
      const double vz = R_ne3(j, 2) - rz;
      const double r = std::sqrt(vx * vx + vy * vy + vz * vz);
      out.ee(i, j, 0) = vx;
      out.ee(i, j, 1) = vy;
      out.ee(i, j, 2) = vz;
      out.r_ee(i, j) = r;

      out.ee(j, i, 0) = -vx;
      out.ee(j, i, 1) = -vy;
      out.ee(j, i, 2) = -vz;
      out.r_ee(j, i) = r;
    }
  }
  return out;
}

void eval_input_features_primal(const FeatureLayerSpec& spec,
                                const RawCoordFeatures& raw,
                                core::MatrixView<double> ae_feat_out,
                                core::TensorView<double> ee_feat_out) {
  const std::size_t ne = spec.nelec;
  const std::size_t na = spec.natoms;
  assert(ae_feat_out.rows() == ne && ae_feat_out.cols() == spec.d1_in);

  if (spec.cfg.kind == FeatureLayerKind::kStandard) {
    const std::size_t stride_i = spec.cfg.zora_features ? 8 : 4;
    for (std::size_t i = 0; i < ne; ++i) {
      double* row = ae_feat_out.row_ptr(i);
      for (std::size_t I = 0; I < na; ++I) {
        const double r = raw.r_ae(i, I);
        const double ux = raw.ae(i, I, 0);
        const double uy = raw.ae(i, I, 1);
        const double uz = raw.ae(i, I, 2);
        double* dst = row + stride_i * I;
        if (!spec.cfg.rescale_inputs) {
          dst[0] = r;
          dst[1] = ux;
          dst[2] = uy;
          dst[3] = uz;
        } else {
          double s = 0.0, ds = 0.0, d2s = 0.0;
          rescale_scale_and_derivs(r, s, ds, d2s);
          dst[0] = std::log1p(r);
          dst[1] = ux * s;
          dst[2] = uy * s;
          dst[3] = uz * s;
        }
        if (spec.cfg.zora_features) {
          const double z = (I < spec.z_scale.size()) ? spec.z_scale[I] : 1.0;
          const double zr = z * r;
          const double g = z / (1.0 + zr);
          dst[4] = std::log1p(zr);
          dst[5] = ux * g;
          dst[6] = uy * g;
          dst[7] = uz * g;
        }
      }
    }
    if (!ee_feat_out.empty()) {
      assert(ee_feat_out.dim(0) == ne && ee_feat_out.dim(1) == ne && ee_feat_out.dim(2) == 4);
      for (std::size_t i = 0; i < ne; ++i) {
        for (std::size_t j = 0; j < ne; ++j) {
          if (i == j) {
            ee_feat_out(i, j, 0) = 0.0;
            ee_feat_out(i, j, 1) = 0.0;
            ee_feat_out(i, j, 2) = 0.0;
            ee_feat_out(i, j, 3) = 0.0;
            continue;
          }
          const double r = raw.r_ee(i, j);
          const double vx = raw.ee(i, j, 0);
          const double vy = raw.ee(i, j, 1);
          const double vz = raw.ee(i, j, 2);
          if (!spec.cfg.rescale_inputs) {
            ee_feat_out(i, j, 0) = r;
            ee_feat_out(i, j, 1) = vx;
            ee_feat_out(i, j, 2) = vy;
            ee_feat_out(i, j, 3) = vz;
          } else {
            double s = 0.0, ds = 0.0, d2s = 0.0;
            rescale_scale_and_derivs(r, s, ds, d2s);
            ee_feat_out(i, j, 0) = std::log1p(r);
            ee_feat_out(i, j, 1) = vx * s;
            ee_feat_out(i, j, 2) = vy * s;
            ee_feat_out(i, j, 3) = vz * s;
          }
        }
      }
    }
    return;
  }

  // PBC feature layer:
  const std::size_t stride_a = spec.cfg.include_r_ae ? 7 : 6;
  for (std::size_t i = 0; i < ne; ++i) {
    double* row = ae_feat_out.row_ptr(i);
    for (std::size_t I = 0; I < na; ++I) {
      const double ux = raw.ae(i, I, 0), uy = raw.ae(i, I, 1), uz = raw.ae(i, I, 2);
      double s[3];
      for (int m = 0; m < 3; ++m) {
        s[m] = spec.inv_lattice[3 * m + 0] * ux +
               spec.inv_lattice[3 * m + 1] * uy +
               spec.inv_lattice[3 * m + 2] * uz;
      }
      std::size_t idx = I * stride_a;
      if (spec.cfg.include_r_ae) {
        double r_per = pbc_periodic_norm_3d(spec.metric.data(), s);
        if (spec.cfg.rescale_inputs) r_per = std::log1p(r_per);
        row[idx++] = r_per;
      }
      for (int m = 0; m < 3; ++m) row[idx + m] = std::sin(kTwoPi * s[m]);
      for (int m = 0; m < 3; ++m) row[idx + 3 + m] = std::cos(kTwoPi * s[m]);
    }
  }

  if (!ee_feat_out.empty()) {
    assert(ee_feat_out.dim(0) == ne && ee_feat_out.dim(1) == ne && ee_feat_out.dim(2) == 7);
    for (std::size_t i = 0; i < ne; ++i) {
      for (std::size_t j = 0; j < ne; ++j) {
        if (i == j) {
          ee_feat_out(i, i, 0) = 0.0;
          ee_feat_out(i, i, 1) = 0.0;
          ee_feat_out(i, i, 2) = 0.0;
          ee_feat_out(i, i, 3) = 0.0;
          ee_feat_out(i, i, 4) = 1.0;
          ee_feat_out(i, i, 5) = 1.0;
          ee_feat_out(i, i, 6) = 1.0;
          continue;
        }
        const double vx = raw.ee(i, j, 0), vy = raw.ee(i, j, 1), vz = raw.ee(i, j, 2);
        double s[3];
        for (int m = 0; m < 3; ++m) {
          s[m] = spec.inv_lattice[3 * m + 0] * vx +
                 spec.inv_lattice[3 * m + 1] * vy +
                 spec.inv_lattice[3 * m + 2] * vz;
        }
        ee_feat_out(i, j, 0) = pbc_periodic_norm_3d(spec.metric.data(), s);
        for (int m = 0; m < 3; ++m) ee_feat_out(i, j, 1 + m) = std::sin(kTwoPi * s[m]);
        for (int m = 0; m < 3; ++m) ee_feat_out(i, j, 4 + m) = std::cos(kTwoPi * s[m]);
      }
    }
  }
}

void eval_input_features_single_electron(const FeatureLayerSpec& spec,
                                         const double* r_e_new,
                                         core::ConstMatrixView R_base_ne3,
                                         core::ConstMatrixView atoms_na3,
                                         std::size_t elec_idx,
                                         core::MatrixView<double> ae_e_out,
                                         double* r_ae_e_out,
                                         double* ae_feat_e_out,
                                         core::MatrixView<double> ee_row_out,
                                         core::MatrixView<double> ee_col_out) {
  const std::size_t ne = spec.nelec;
  const std::size_t na = spec.natoms;
  const double rx = r_e_new[0], ry = r_e_new[1], rz = r_e_new[2];

  if (spec.cfg.kind == FeatureLayerKind::kStandard) {
    const std::size_t stride_i = spec.cfg.zora_features ? 8 : 4;
    for (std::size_t I = 0; I < na; ++I) {
      const double ux = rx - atoms_na3(I, 0);
      const double uy = ry - atoms_na3(I, 1);
      const double uz = rz - atoms_na3(I, 2);
      const double r = std::sqrt(ux * ux + uy * uy + uz * uz);
      ae_e_out(I, 0) = ux;
      ae_e_out(I, 1) = uy;
      ae_e_out(I, 2) = uz;
      r_ae_e_out[I] = r;
      double* dst = ae_feat_e_out + stride_i * I;
      if (!spec.cfg.rescale_inputs) {
        dst[0] = r;
        dst[1] = ux;
        dst[2] = uy;
        dst[3] = uz;
      } else {
        double s = 0.0, ds = 0.0, d2s = 0.0;
        rescale_scale_and_derivs(r, s, ds, d2s);
        dst[0] = std::log1p(r);
        dst[1] = ux * s;
        dst[2] = uy * s;
        dst[3] = uz * s;
      }
      if (spec.cfg.zora_features) {
        const double z = (I < spec.z_scale.size()) ? spec.z_scale[I] : 1.0;
        const double zr = z * r;
        const double g = z / (1.0 + zr);
        dst[4] = std::log1p(zr);
        dst[5] = ux * g;
        dst[6] = uy * g;
        dst[7] = uz * g;
      }
    }

    if (!ee_row_out.empty()) {
      for (std::size_t j = 0; j < ne; ++j) {
        if (j == elec_idx) {
          for (int k = 0; k < 4; ++k) {
            ee_row_out(j, k) = 0.0;
            ee_col_out(j, k) = 0.0;
          }
          continue;
        }
        // Row `e`: `ee[e, j] = R[j] - r_e_new`; Col `e`: `ee[j, e] = r_e_new - R[j] = -ee[e, j]`
        const double vx = R_base_ne3(j, 0) - rx;
        const double vy = R_base_ne3(j, 1) - ry;
        const double vz = R_base_ne3(j, 2) - rz;
        const double r = std::sqrt(vx * vx + vy * vy + vz * vz);
        if (!spec.cfg.rescale_inputs) {
          ee_row_out(j, 0) = r;
          ee_row_out(j, 1) = vx;
          ee_row_out(j, 2) = vy;
          ee_row_out(j, 3) = vz;

          ee_col_out(j, 0) = r;
          ee_col_out(j, 1) = -vx;
          ee_col_out(j, 2) = -vy;
          ee_col_out(j, 3) = -vz;
        } else {
          double s = 0.0, ds = 0.0, d2s = 0.0;
          rescale_scale_and_derivs(r, s, ds, d2s);
          const double lr = std::log1p(r);
          ee_row_out(j, 0) = lr;
          ee_row_out(j, 1) = vx * s;
          ee_row_out(j, 2) = vy * s;
          ee_row_out(j, 3) = vz * s;

          ee_col_out(j, 0) = lr;
          ee_col_out(j, 1) = -vx * s;
          ee_col_out(j, 2) = -vy * s;
          ee_col_out(j, 3) = -vz * s;
        }
      }
    }
    return;
  }

  // PBC single-electron features:
  const std::size_t stride_a = spec.cfg.include_r_ae ? 7 : 6;
  for (std::size_t I = 0; I < na; ++I) {
    const double ux = rx - atoms_na3(I, 0);
    const double uy = ry - atoms_na3(I, 1);
    const double uz = rz - atoms_na3(I, 2);
    ae_e_out(I, 0) = ux;
    ae_e_out(I, 1) = uy;
    ae_e_out(I, 2) = uz;
    r_ae_e_out[I] = std::sqrt(ux * ux + uy * uy + uz * uz);
    double s[3];
    for (int m = 0; m < 3; ++m) {
      s[m] = spec.inv_lattice[3 * m + 0] * ux +
             spec.inv_lattice[3 * m + 1] * uy +
             spec.inv_lattice[3 * m + 2] * uz;
    }
    std::size_t idx = I * stride_a;
    if (spec.cfg.include_r_ae) {
      double r_per = pbc_periodic_norm_3d(spec.metric.data(), s);
      if (spec.cfg.rescale_inputs) r_per = std::log1p(r_per);
      ae_feat_e_out[idx++] = r_per;
    }
    for (int m = 0; m < 3; ++m) ae_feat_e_out[idx + m] = std::sin(kTwoPi * s[m]);
    for (int m = 0; m < 3; ++m) ae_feat_e_out[idx + 3 + m] = std::cos(kTwoPi * s[m]);
  }

  if (!ee_row_out.empty()) {
    for (std::size_t j = 0; j < ne; ++j) {
      if (j == elec_idx) {
        ee_row_out(j, 0) = 0.0;
        ee_col_out(j, 0) = 0.0;
        for (int m = 0; m < 3; ++m) {
          ee_row_out(j, 1 + m) = 0.0;
          ee_col_out(j, 1 + m) = 0.0;
          ee_row_out(j, 4 + m) = 1.0;
          ee_col_out(j, 4 + m) = 1.0;
        }
        continue;
      }
      const double vx = R_base_ne3(j, 0) - rx;
      const double vy = R_base_ne3(j, 1) - ry;
      const double vz = R_base_ne3(j, 2) - rz;
      double s[3];
      for (int m = 0; m < 3; ++m) {
        s[m] = spec.inv_lattice[3 * m + 0] * vx +
               spec.inv_lattice[3 * m + 1] * vy +
               spec.inv_lattice[3 * m + 2] * vz;
      }
      const double r_per = pbc_periodic_norm_3d(spec.metric.data(), s);
      ee_row_out(j, 0) = r_per;
      ee_col_out(j, 0) = r_per;
      for (int m = 0; m < 3; ++m) {
        const double sn = std::sin(kTwoPi * s[m]);
        const double cs = std::cos(kTwoPi * s[m]);
        ee_row_out(j, 1 + m) = sn;
        ee_col_out(j, 1 + m) = -sn;
        ee_row_out(j, 4 + m) = cs;
        ee_col_out(j, 4 + m) = cs;
      }
    }
  }
}

void build_one_electron_feature_jet(const FeatureLayerSpec& spec,
                                    core::ConstMatrixView R_ne3,
                                    core::ConstMatrixView atoms_na3,
                                    const double* metric_chol_LT,
                                    core::jet::JetView<double> ae_feat_jet_out,
                                    core::jet::JetView<double>* ae_local_jets_out,
                                    core::jet::JetView<double>* r_ae_local_jets_out,
                                    core::Arena& arena) {
  const std::size_t ne = spec.nelec;
  const std::size_t na = spec.natoms;
  const std::size_t D = 3 * ne;
  assert(ae_feat_jet_out.coord_dim() == D);
  (void)D;
  assert(ae_feat_jet_out.num_tokens() == ne && ae_feat_jet_out.channels() == spec.d1_in);

  ae_feat_jet_out.set_zero();

  const std::size_t atom_feat_dim =
      (spec.cfg.kind == FeatureLayerKind::kStandard)
          ? (spec.cfg.zora_features ? 8 : 4)
          : (spec.cfg.include_r_ae ? 7 : 6);

  core::ArenaScope scratch_scope(arena);
  core::jet::JetView<double> feat_5p = core::jet::make_arena_jet(arena, 3, 1, atom_feat_dim, false);
  core::jet::JetView<double> base_4p = core::jet::make_arena_jet(arena, 3, 1, 4, false);
  core::jet::JetView<double> core_4p = core::jet::make_arena_jet(arena, 3, 1, 4, false);

  for (std::size_t i = 0; i < ne; ++i) {
    // Allocate/populate 5-plane (`coord_dim = 3`) local `ae` and `r_ae` jets for electron `i`:
    core::jet::JetView<double> ae_loc = ae_local_jets_out[i];
    core::jet::JetView<double> rae_loc = r_ae_local_jets_out[i];
    ae_loc.set_zero();
    rae_loc.set_zero();

    const double* Li = (metric_chol_LT != nullptr) ? (metric_chol_LT + 9 * i) : nullptr;
    for (std::size_t I = 0; I < na; ++I) {
      for (int a = 0; a < 3; ++a) {
        ae_loc.val_matrix()(I, a) = R_ne3(i, a) - atoms_na3(I, a);
        if (Li == nullptr) {
          ae_loc.grad_matrix(a)(I, a) = 1.0;
        } else {
          for (int b = 0; b < 3; ++b) {
            ae_loc.grad_matrix(b)(I, a) = Li[3 * a + b];
          }
        }
      }
    }
    if (na > 0) {
      core::jet::l2_norm_3d_jet(ae_loc, rae_loc);
    }

    // Evaluate 5-plane feature jet per atom `I` and scatter into `ae_feat_jet_out` token `i`
    // (only the 3 coordinates `3*i + 0..2` of electron `i` have nonzero gradients!):
    for (std::size_t I = 0; I < na; ++I) {
      core::jet::JetView<double> u_I(nullptr, 3, 1, 3);
      double u_buf[5 * 3];
      core::jet::JetView<double> u_tmp(u_buf, 3, 1, 3);
      double r_buf[5];
      core::jet::JetView<double> r_tmp(r_buf, 3, 1, 1);

      for (int a = 0; a < 3; ++a) u_tmp.val_ptr()[a] = ae_loc.val_matrix()(I, a);
      r_tmp.val_ptr()[0] = rae_loc.val_matrix()(I, 0);
      for (int d = 0; d < 3; ++d) {
        for (int a = 0; a < 3; ++a) u_tmp.grad_ptr(d)[a] = ae_loc.grad_matrix(d)(I, a);
        r_tmp.grad_ptr(d)[0] = rae_loc.grad_matrix(d)(I, 0);
      }
      for (int a = 0; a < 3; ++a) u_tmp.lap_ptr()[a] = ae_loc.lap_matrix()(I, a);
      r_tmp.lap_ptr()[0] = rae_loc.lap_matrix()(I, 0);

      if (spec.cfg.kind == FeatureLayerKind::kStandard) {
        if (!spec.cfg.zora_features) {
          eval_obc_pair_5plane_jet(u_tmp, r_tmp, spec.cfg.rescale_inputs, feat_5p);
        } else {
          eval_obc_pair_5plane_jet(u_tmp, r_tmp, spec.cfg.rescale_inputs, base_4p);
          const double z = (I < spec.z_scale.size()) ? spec.z_scale[I] : 1.0;
          eval_zora_core_5plane_jet(u_tmp, r_tmp, z, core_4p);
          for (int p = 0; p < 5; ++p) {
            double* dst = feat_5p.data() + p * 8;
            const double* b4 = base_4p.data() + p * 4;
            const double* c4 = core_4p.data() + p * 4;
            for (int k = 0; k < 4; ++k) {
              dst[k] = b4[k];
              dst[4 + k] = c4[k];
            }
          }
        }
      } else {
        eval_pbc_pair_5plane_jet(spec, u_tmp, spec.cfg.include_r_ae, spec.cfg.rescale_inputs,
                                 false, feat_5p);
      }

      const std::size_t c0 = I * atom_feat_dim;
      for (std::size_t c = 0; c < atom_feat_dim; ++c) {
        ae_feat_jet_out.val_matrix()(i, c0 + c) = feat_5p.val_ptr()[c];
        ae_feat_jet_out.grad_matrix(3 * i + 0)(i, c0 + c) = feat_5p.grad_ptr(0)[c];
        ae_feat_jet_out.grad_matrix(3 * i + 1)(i, c0 + c) = feat_5p.grad_ptr(1)[c];
        ae_feat_jet_out.grad_matrix(3 * i + 2)(i, c0 + c) = feat_5p.grad_ptr(2)[c];
        ae_feat_jet_out.lap_matrix()(i, c0 + c) = feat_5p.lap_ptr()[c];
      }
    }
  }
}

void build_two_electron_rel_feature_jet(const FeatureLayerSpec& spec,
                                        core::ConstMatrixView R_ne3,
                                        const double* metric_chol_LT,
                                        core::jet::JetView<double> ee_rel_jet_out,
                                        PairRelMetricMap* pair_maps_out,
                                        core::Arena& arena) {
  const std::size_t ne = spec.nelec;
  const std::size_t npairs = ne * ne;
  assert(ee_rel_jet_out.coord_dim() == 3);
  assert(ee_rel_jet_out.num_tokens() == npairs && ee_rel_jet_out.channels() == spec.d2_in);
  (void)npairs;
  (void)arena;

  ee_rel_jet_out.set_zero();

  double u_buf[5 * 3];
  core::jet::JetView<double> u_tmp(u_buf, 3, 1, 3);
  double r_buf[5];
  core::jet::JetView<double> r_tmp(r_buf, 3, 1, 1);
  double feat_buf[5 * 7];
  core::jet::JetView<double> feat_tmp(feat_buf, 3, 1, spec.d2_in);

  for (std::size_t i = 0; i < ne; ++i) {
    for (std::size_t j = 0; j < ne; ++j) {
      const std::size_t p = i * ne + j;
      PairRelMetricMap& pm = pair_maps_out[p];
      pm = PairRelMetricMap{};

      if (i == j) {
        if (spec.cfg.kind == FeatureLayerKind::kPbc) {
          // On diagonal `i == j`, `s_ee = 0` -> `sin = 0`, `cos = 1`, `r_per = 0`, grads & lap = 0.
          ee_rel_jet_out.val_matrix()(p, 4) = 1.0;
          ee_rel_jet_out.val_matrix()(p, 5) = 1.0;
          ee_rel_jet_out.val_matrix()(p, 6) = 1.0;
        }
        continue;
      }

      // `d_ij = R[j] - R[i]`
      u_tmp.set_zero();
      u_tmp.val_ptr()[0] = R_ne3(j, 0) - R_ne3(i, 0);
      u_tmp.val_ptr()[1] = R_ne3(j, 1) - R_ne3(i, 1);
      u_tmp.val_ptr()[2] = R_ne3(j, 2) - R_ne3(i, 2);

      if (metric_chol_LT == nullptr) {
        pm.custom_metric = false;
        u_tmp.grad_ptr(0)[0] = 1.0;
        u_tmp.grad_ptr(1)[1] = 1.0;
        u_tmp.grad_ptr(2)[2] = 1.0;
      } else {
        pm.custom_metric = true;
        const double* Li = metric_chol_LT + 9 * i;
        const double* Lj = metric_chol_LT + 9 * j;
        for (int a = 0; a < 3; ++a) {
          for (int b = 0; b < 3; ++b) {
            pm.Li_T[3 * b + a] = Li[3 * a + b];
            pm.Lj_T[3 * b + a] = Lj[3 * a + b];
          }
        }
        // Combined pair metric `M_{ij} = L_i L_i^T + L_j L_j^T`:
        double Mij[9]{};
        for (int a = 0; a < 3; ++a) {
          for (int b = 0; b < 3; ++b) {
            double s = 0.0;
            for (int k = 0; k < 3; ++k) {
              s += Li[3 * a + k] * Li[3 * b + k] + Lj[3 * a + k] * Lj[3 * b + k];
            }
            Mij[3 * a + b] = s;
          }
        }
        double Cij[9]{};
        if (chol3x3_and_inv_t(Mij, Cij, pm.C_inv_T)) {
          for (int a = 0; a < 3; ++a) {
            for (int b = 0; b < 3; ++b) {
              u_tmp.grad_ptr(b)[a] = Cij[3 * a + b];
            }
          }
        } else {
          pm.fallback_zero = true;
        }
      }

      if (spec.cfg.kind == FeatureLayerKind::kStandard) {
        core::jet::l2_norm_3d_jet(u_tmp, r_tmp);
        eval_obc_pair_5plane_jet(u_tmp, r_tmp, spec.cfg.rescale_inputs, feat_tmp);
      } else {
        eval_pbc_pair_5plane_jet(spec, u_tmp, true, false, false, feat_tmp);
      }

      for (std::size_t c = 0; c < spec.d2_in; ++c) {
        ee_rel_jet_out.val_matrix()(p, c) = feat_tmp.val_ptr()[c];
        ee_rel_jet_out.grad_matrix(0)(p, c) = feat_tmp.grad_ptr(0)[c];
        ee_rel_jet_out.grad_matrix(1)(p, c) = feat_tmp.grad_ptr(1)[c];
        ee_rel_jet_out.grad_matrix(2)(p, c) = feat_tmp.grad_ptr(2)[c];
        ee_rel_jet_out.lap_matrix()(p, c) = feat_tmp.lap_ptr()[c];
      }
    }
  }
}

void build_two_electron_full_feature_jet(const FeatureLayerSpec& spec,
                                         core::ConstMatrixView R_ne3,
                                         const double* metric_chol_LT,
                                         core::jet::JetView<double> ee_full_jet_out,
                                         core::Arena& arena) {
  const std::size_t ne = spec.nelec;
  const std::size_t npairs = ne * ne;
  const std::size_t D = 3 * ne;
  assert(ee_full_jet_out.coord_dim() == D);
  (void)D;
  assert(ee_full_jet_out.num_tokens() == npairs && ee_full_jet_out.channels() == spec.d2_in);

  core::ArenaScope scope(arena);
  core::jet::JetView<double> ee_rel = core::jet::make_arena_jet(arena, 3, npairs, spec.d2_in, false);
  PairRelMetricMap* pmaps = arena.alloc<PairRelMetricMap>(npairs);
  for (std::size_t p = 0; p < npairs; ++p) pmaps[p] = PairRelMetricMap{};
  build_two_electron_rel_feature_jet(spec, R_ne3, metric_chol_LT, ee_rel, pmaps, arena);

  ee_full_jet_out.set_zero();
  for (std::size_t i = 0; i < ne; ++i) {
    for (std::size_t j = 0; j < ne; ++j) {
      const std::size_t p = i * ne + j;
      for (std::size_t c = 0; c < spec.d2_in; ++c) {
        ee_full_jet_out.val_matrix()(p, c) = ee_rel.val_matrix()(p, c);
      }
      if (i == j) continue;
      const PairRelMetricMap& pm = pmaps[p];
      if (!pm.custom_metric) {
        for (std::size_t c = 0; c < spec.d2_in; ++c) {
          const double g0 = ee_rel.grad_matrix(0)(p, c);
          const double g1 = ee_rel.grad_matrix(1)(p, c);
          const double g2 = ee_rel.grad_matrix(2)(p, c);
          ee_full_jet_out.grad_matrix(3 * j + 0)(p, c) = +g0;
          ee_full_jet_out.grad_matrix(3 * j + 1)(p, c) = +g1;
          ee_full_jet_out.grad_matrix(3 * j + 2)(p, c) = +g2;
          ee_full_jet_out.grad_matrix(3 * i + 0)(p, c) = -g0;
          ee_full_jet_out.grad_matrix(3 * i + 1)(p, c) = -g1;
          ee_full_jet_out.grad_matrix(3 * i + 2)(p, c) = -g2;
          ee_full_jet_out.lap_matrix()(p, c) = 2.0 * ee_rel.lap_matrix()(p, c);
        }
      } else if (!pm.fallback_zero) {
        for (std::size_t c = 0; c < spec.d2_in; ++c) {
          const double gz0 = ee_rel.grad_matrix(0)(p, c);
          const double gz1 = ee_rel.grad_matrix(1)(p, c);
          const double gz2 = ee_rel.grad_matrix(2)(p, c);
          const double gd0 = pm.C_inv_T[0] * gz0 + pm.C_inv_T[1] * gz1 + pm.C_inv_T[2] * gz2;
          const double gd1 = pm.C_inv_T[4] * gz1 + pm.C_inv_T[5] * gz2;
          const double gd2 = pm.C_inv_T[8] * gz2;
          for (int b = 0; b < 3; ++b) {
            ee_full_jet_out.grad_matrix(3 * j + b)(p, c) =
                +(pm.Lj_T[3 * b + 0] * gd0 + pm.Lj_T[3 * b + 1] * gd1 + pm.Lj_T[3 * b + 2] * gd2);
            ee_full_jet_out.grad_matrix(3 * i + b)(p, c) =
                -(pm.Li_T[3 * b + 0] * gd0 + pm.Li_T[3 * b + 1] * gd1 + pm.Li_T[3 * b + 2] * gd2);
          }
          ee_full_jet_out.lap_matrix()(p, c) = ee_rel.lap_matrix()(p, c);
        }
      }
    }
  }
}

void reduce_and_scatter_rel_h2_jet(core::jet::ConstJetView h2_rel,
                                   const PairRelMetricMap* pair_maps,
                                   bool has_custom_metric,
                                   std::size_t nelec,
                                   std::size_t row_begin,
                                   std::size_t row_end,
                                   core::jet::JetView<double> g2_full_out) noexcept {
  assert(h2_rel.coord_dim() == 3 && h2_rel.num_tokens() == nelec * nelec);
  assert(g2_full_out.coord_dim() == 3 * nelec && g2_full_out.num_tokens() == nelec);
  assert(row_end > row_begin && row_end <= nelec);

  const std::size_t C = h2_rel.channels();
  assert(g2_full_out.channels() == C);
  const double inv_n = 1.0 / static_cast<double>(row_end - row_begin);

  g2_full_out.set_zero();

  if (!has_custom_metric) {
    // Fast Euclidean path: zero 3x3 matrix arithmetic!
    // For target col `j` and source row `i != j`:
    //   - `d_{3*j + b} h2[i, j] = +grad_z[b]`
    //   - `d_{3*i + b} h2[i, j] = -grad_z[b]`
    //   - `lap_R h2[i, j]       = 2.0 * lap_z`
    for (std::size_t i = row_begin; i < row_end; ++i) {
      for (std::size_t j = 0; j < nelec; ++j) {
        const std::size_t p = i * nelec + j;
        const double* v_ptr = h2_rel.val_matrix().row_ptr(p);
        double* gv_ptr = g2_full_out.val_matrix().row_ptr(j);
        for (std::size_t c = 0; c < C; ++c) {
          gv_ptr[c] += inv_n * v_ptr[c];
        }
        if (i == j) continue;

        const double* g0 = h2_rel.grad_matrix(0).row_ptr(p);
        const double* g1 = h2_rel.grad_matrix(1).row_ptr(p);
        const double* g2 = h2_rel.grad_matrix(2).row_ptr(p);
        const double* lp = h2_rel.lap_matrix().row_ptr(p);

        double* out_gj0 = g2_full_out.grad_matrix(3 * j + 0).row_ptr(j);
        double* out_gj1 = g2_full_out.grad_matrix(3 * j + 1).row_ptr(j);
        double* out_gj2 = g2_full_out.grad_matrix(3 * j + 2).row_ptr(j);
        double* out_gi0 = g2_full_out.grad_matrix(3 * i + 0).row_ptr(j);
        double* out_gi1 = g2_full_out.grad_matrix(3 * i + 1).row_ptr(j);
        double* out_gi2 = g2_full_out.grad_matrix(3 * i + 2).row_ptr(j);
        double* out_lap = g2_full_out.lap_matrix().row_ptr(j);

        const double lap_scale = 2.0 * inv_n;
        for (std::size_t c = 0; c < C; ++c) {
          const double d0 = inv_n * g0[c];
          const double d1 = inv_n * g1[c];
          const double d2 = inv_n * g2[c];
          out_gj0[c] += d0;
          out_gj1[c] += d1;
          out_gj2[c] += d2;
          out_gi0[c] -= d0;
          out_gi1[c] -= d1;
          out_gi2[c] -= d2;
          out_lap[c] += lap_scale * lp[c];
        }
      }
    }
    return;
  }

  // General anisotropic Cholesky metric (`metric_chol_LT != nullptr`) path:
  for (std::size_t i = row_begin; i < row_end; ++i) {
    for (std::size_t j = 0; j < nelec; ++j) {
      const std::size_t p = i * nelec + j;
      const double* v_ptr = h2_rel.val_matrix().row_ptr(p);
      double* gv_ptr = g2_full_out.val_matrix().row_ptr(j);
      for (std::size_t c = 0; c < C; ++c) {
        gv_ptr[c] += inv_n * v_ptr[c];
      }
      if (i == j) continue;
      const PairRelMetricMap& pm = pair_maps[p];
      if (pm.fallback_zero) continue;

      const double* gz0 = h2_rel.grad_matrix(0).row_ptr(p);
      const double* gz1 = h2_rel.grad_matrix(1).row_ptr(p);
      const double* gz2 = h2_rel.grad_matrix(2).row_ptr(p);
      const double* lp = h2_rel.lap_matrix().row_ptr(p);
      double* out_lap = g2_full_out.lap_matrix().row_ptr(j);

      for (std::size_t c = 0; c < C; ++c) {
        const double gd0 = inv_n * (pm.C_inv_T[0] * gz0[c] + pm.C_inv_T[1] * gz1[c] + pm.C_inv_T[2] * gz2[c]);
        const double gd1 = inv_n * (pm.C_inv_T[4] * gz1[c] + pm.C_inv_T[5] * gz2[c]);
        const double gd2 = inv_n * (pm.C_inv_T[8] * gz2[c]);
        for (int b = 0; b < 3; ++b) {
          g2_full_out.grad_matrix(3 * j + b)(j, c) +=
              pm.Lj_T[3 * b + 0] * gd0 + pm.Lj_T[3 * b + 1] * gd1 + pm.Lj_T[3 * b + 2] * gd2;
          g2_full_out.grad_matrix(3 * i + b)(j, c) -=
              pm.Li_T[3 * b + 0] * gd0 + pm.Li_T[3 * b + 1] * gd1 + pm.Li_T[3 * b + 2] * gd2;
        }
        out_lap[c] += inv_n * lp[c];
      }
    }
  }
}

}  // namespace ferminet::net
