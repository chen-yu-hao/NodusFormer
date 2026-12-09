#include "ferminet/net/fir_nodusformer.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

#include "ferminet/core/jet.hpp"
#include "ferminet/core/linalg.hpp"
#include "ferminet/core/rng.hpp"
#include "ferminet/core/vjp.hpp"

namespace ferminet::net {

namespace {

constexpr double kRmsNormEps = 1e-5;
constexpr double kRbfCoreC = 0.3;
constexpr std::size_t kNumRbfShells = 12;
constexpr std::size_t kNumRbfInvPow = 3;
constexpr std::size_t kNumRbfPerSpin = 1 + kNumRbfShells + kNumRbfInvPow;  // 16
constexpr std::size_t kPairFeatDim = 2 * kNumRbfPerSpin;                   // 32

constexpr double kRbfShellMus[kNumRbfShells] = {
    0.30, 0.50, 0.75, 1.05, 1.40, 1.80, 2.30, 2.90, 3.60, 4.40, 5.40, 6.60};
constexpr double kRbfShellSigmas[kNumRbfShells] = {
    0.25, 0.28, 0.32, 0.38, 0.45, 0.52, 0.62, 0.72, 0.85, 1.00, 1.15, 1.35};
constexpr double kRbfInvPowAs[kNumRbfInvPow] = {0.30, 0.50, 1.00};
constexpr double kRbfInvPowPs[kNumRbfInvPow] = {0.50, 1.00, 0.50};

inline double stable_sigmoid(double x) noexcept {
  if (x >= 0.0) {
    const double e = std::exp(-x);
    return 1.0 / (1.0 + e);
  }
  const double e = std::exp(x);
  return e / (1.0 + e);
}

inline double eval_silu(double x) noexcept {
  return x * stable_sigmoid(x);
}

// Smooth `s(r) = log(1 + r) / r` and derivatives wrt `r` (matches `src/net/features.cpp`).
inline void rescale_scale_and_derivs(double r, double& s, double& ds, double& d2s) noexcept {
  if (r < 1e-4) {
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

// Evaluate radial p=4 C^2 cutoff `f_cut(r/c)` and radial derivatives `f_r`, `f_rr`.
// Returns true iff `(u < c^2 && r/c < 1.0)` strictly.
inline bool eval_p4_cutoff_r(double u,
                             double r,
                             double cutoff,
                             double& f,
                             double& f_r,
                             double& f_rr) noexcept {
  const double c2 = cutoff * cutoff;
  if (!(u < c2)) {
    f = 0.0;
    f_r = 0.0;
    f_rr = 0.0;
    return false;
  }
  const double inv_c = 1.0 / cutoff;
  const double x = r * inv_c;
  if (!(x < 1.0)) {
    f = 0.0;
    f_r = 0.0;
    f_rr = 0.0;
    return false;
  }
  const double t = 1.0 - x;
  const double t2 = t * t;
  const double x2 = x * x;
  const double inv_c2 = inv_c * inv_c;
  f = (t2 * t) * (1.0 + x * (3.0 + x * (6.0 + 10.0 * x)));
  f_r = (-60.0 * inv_c) * (x2 * x) * t2;
  f_rr = (-60.0 * inv_c2) * x2 * t * (3.0 - 5.0 * x);
  return true;
}

// Evaluate 16 smooth C^infinity RBF values (and optionally d1, d2 wrt u = r^2).
inline void eval_rbf_16(double u, double* vals, double* d1 = nullptr, double* d2 = nullptr) noexcept {
  vals[0] = 1.0;
  if (d1) d1[0] = 0.0;
  if (d2) d2[0] = 0.0;

  const double s = std::sqrt(u + kRbfCoreC * kRbfCoreC);
  const double inv_s = 1.0 / s;
  const double s_prime = 0.5 * inv_s;
  const double s_dprime = -0.25 * (inv_s * inv_s * inv_s);

  for (std::size_t m = 0; m < kNumRbfShells; ++m) {
    const double inv_sig2 = 1.0 / (kRbfShellSigmas[m] * kRbfShellSigmas[m]);
    const double ds = s - kRbfShellMus[m];
    const double g = std::exp(-0.5 * inv_sig2 * ds * ds);
    vals[1 + m] = g;
    if (d1 || d2) {
      const double f_s = -inv_sig2 * ds * g;
      if (d1) d1[1 + m] = f_s * s_prime;
      if (d2) {
        const double f_ss = inv_sig2 * (inv_sig2 * ds * ds - 1.0) * g;
        d2[1 + m] = f_ss * (s_prime * s_prime) + f_s * s_dprime;
      }
    }
  }

  for (std::size_t m = 0; m < kNumRbfInvPow; ++m) {
    const double a = kRbfInvPowAs[m];
    const double p = kRbfInvPowPs[m];
    const double w = 1.0 / (u + a * a);
    const double ip = std::pow(w, p);
    vals[1 + kNumRbfShells + m] = ip;
    if (d1) d1[1 + kNumRbfShells + m] = -p * ip * w;
    if (d2) d2[1 + kNumRbfShells + m] = p * (p + 1.0) * ip * (w * w);
  }
}

// Pair metric Jacobians for `v = R[j] - R[i]`:
// `Ji[c][a] = d v_a / d r~_{i, c} = -(L_i)_{a, c}`, `Jj[c][a] = d v_a / d r~_{j, c} = +(L_j)_{a, c}`.
inline void get_pair_jacobians(std::size_t i,
                               std::size_t j,
                               const double* metric_chol_LT,
                               double Ji[3][3],
                               double Jj[3][3]) noexcept {
  if (!metric_chol_LT) {
    for (int c = 0; c < 3; ++c) {
      for (int a = 0; a < 3; ++a) {
        Ji[c][a] = (c == a) ? -1.0 : 0.0;
        Jj[c][a] = (c == a) ? 1.0 : 0.0;
      }
    }
  } else {
    const double* Li = metric_chol_LT + i * 9;
    const double* Lj = metric_chol_LT + j * 9;
    for (int c = 0; c < 3; ++c) {
      for (int a = 0; a < 3; ++a) {
        Ji[c][a] = -Li[a * 3 + c];
        Jj[c][a] = Lj[a * 3 + c];
      }
    }
  }
}

// Compute 5-plane scalar cutoff jet `(w, wg[0..2], w_lap)` for 1e displacement `v = r_i - R_m`, `u = ||v||^2`.
inline void eval_1e_cutoff_5plane(const double v[3],
                                  double u,
                                  double g,
                                  double dg_du,
                                  double d2g_du2,
                                  const double* Li,
                                  double& w_val,
                                  double w_grad[3],
                                  double& w_lap) noexcept {
  w_val = g;
  double du_g[3] = {0.0, 0.0, 0.0};
  double du_lap = 0.0;
  double du_sq = 0.0;
  if (!Li) {
    du_g[0] = 2.0 * v[0];
    du_g[1] = 2.0 * v[1];
    du_g[2] = 2.0 * v[2];
    du_lap = 6.0;
    du_sq = 4.0 * u;
  } else {
    for (int c = 0; c < 3; ++c) {
      double acc = 0.0;
      for (int a = 0; a < 3; ++a) {
        const double lac = Li[a * 3 + c];
        acc += v[a] * lac;
        du_lap += 2.0 * lac * lac;
      }
      du_g[c] = 2.0 * acc;
      du_sq += du_g[c] * du_g[c];
    }
  }
  w_grad[0] = dg_du * du_g[0];
  w_grad[1] = dg_du * du_g[1];
  w_grad[2] = dg_du * du_g[2];
  w_lap = dg_du * du_lap + d2g_du2 * du_sq;
}

// Compute 5-plane scalar distance jet `(r, rg[0..2], r_lap)` for 1e displacement `v = r_i - R_m`
// matching `core::jet::l2_norm_3d_jet` bit-for-bit.
inline void eval_1e_norm_5plane(const double v[3],
                                double u,
                                const double* Li,
                                double& r_val,
                                double r_grad[3],
                                double& r_lap) noexcept {
  r_val = std::sqrt(u);
  const double inv_r = (r_val > 0.0) ? (1.0 / r_val) : 0.0;
  if (!Li) {
    r_grad[0] = v[0] * inv_r;
    r_grad[1] = v[1] * inv_r;
    r_grad[2] = v[2] * inv_r;
    r_lap = (r_val > 0.0) ? (2.0 * inv_r) : 0.0;
  } else {
    double acc_num = 0.0;
    for (int c = 0; c < 3; ++c) {
      const double g0 = Li[0 * 3 + c];
      const double g1 = Li[1 * 3 + c];
      const double g2 = Li[2 * 3 + c];
      const double dr = (v[0] * g0 + v[1] * g1 + v[2] * g2) * inv_r;
      r_grad[c] = dr;
      acc_num += (g0 * g0 + g1 * g1 + g2 * g2) - dr * dr;
    }
    r_lap = acc_num * inv_r;
  }
}

// Evaluate raw OBC 1e features for one `(electron i, atom m)` pair: `d_atom = 8` if zora else `4`.
inline void eval_atom_1e_raw_primal(const double v[3],
                                    double r,
                                    bool rescale_inputs,
                                    bool zora_features,
                                    double z_scale,
                                    double* dst) noexcept {
  if (!rescale_inputs) {
    dst[0] = r;
    dst[1] = v[0];
    dst[2] = v[1];
    dst[3] = v[2];
  } else {
    double s = 0.0, ds = 0.0, d2s = 0.0;
    rescale_scale_and_derivs(r, s, ds, d2s);
    dst[0] = std::log1p(r);
    dst[1] = v[0] * s;
    dst[2] = v[1] * s;
    dst[3] = v[2] * s;
  }
  if (zora_features) {
    const double zr = z_scale * r;
    const double gz = z_scale / (1.0 + zr);
    dst[4] = std::log1p(zr);
    dst[5] = v[0] * gz;
    dst[6] = v[1] * gz;
    dst[7] = v[2] * gz;
  }
}

// Evaluate 5-plane (`[5, d_atom]`) raw OBC 1e feature jet for one `(electron i, atom m)` pair.
inline void eval_atom_1e_raw_5plane(const double v[3],
                                    double u,
                                    const double* Li,
                                    bool rescale_inputs,
                                    bool zora_features,
                                    double z_scale,
                                    double f_val[8],
                                    double f_grad[3][8],
                                    double f_lap[8]) noexcept {
  double r = 0.0;
  double rg[3] = {0.0, 0.0, 0.0};
  double r_lap = 0.0;
  eval_1e_norm_5plane(v, u, Li, r, rg, r_lap);

  double ug[3][3];
  if (!Li) {
    for (int c = 0; c < 3; ++c) {
      for (int a = 0; a < 3; ++a) ug[c][a] = (a == c) ? 1.0 : 0.0;
    }
  } else {
    for (int c = 0; c < 3; ++c) {
      for (int a = 0; a < 3; ++a) ug[c][a] = Li[a * 3 + c];
    }
  }

  const double gr2 = rg[0] * rg[0] + rg[1] * rg[1] + rg[2] * rg[2];

  if (!rescale_inputs) {
    f_val[0] = r;
    f_val[1] = v[0];
    f_val[2] = v[1];
    f_val[3] = v[2];
    for (int c = 0; c < 3; ++c) {
      f_grad[c][0] = rg[c];
      f_grad[c][1] = ug[c][0];
      f_grad[c][2] = ug[c][1];
      f_grad[c][3] = ug[c][2];
    }
    f_lap[0] = r_lap;
    f_lap[1] = 0.0;
    f_lap[2] = 0.0;
    f_lap[3] = 0.0;
  } else {
    const double inv_1pr = 1.0 / (1.0 + r);
    const double inv_1pr2 = inv_1pr * inv_1pr;
    double s = 0.0, ds = 0.0, d2s = 0.0;
    rescale_scale_and_derivs(r, s, ds, d2s);

    f_val[0] = std::log1p(r);
    for (int c = 0; c < 3; ++c) f_grad[c][0] = inv_1pr * rg[c];
    f_lap[0] = inv_1pr * r_lap - inv_1pr2 * gr2;

    const double gs[3] = {ds * rg[0], ds * rg[1], ds * rg[2]};
    const double lap_s = ds * r_lap + d2s * gr2;
    for (int a = 0; a < 3; ++a) {
      f_val[1 + a] = v[a] * s;
      double dot_gu_gs = 0.0;
      for (int c = 0; c < 3; ++c) {
        f_grad[c][1 + a] = ug[c][a] * s + v[a] * gs[c];
        dot_gu_gs += ug[c][a] * gs[c];
      }
      f_lap[1 + a] = v[a] * lap_s + 2.0 * dot_gu_gs;
    }
  }

  if (zora_features) {
    const double zr = z_scale * r;
    const double gz = z_scale / (1.0 + zr);
    const double dgz = -gz * gz;
    const double d2gz = 2.0 * gz * gz * gz;

    f_val[4] = std::log1p(zr);
    for (int c = 0; c < 3; ++c) f_grad[c][4] = gz * rg[c];
    f_lap[4] = gz * r_lap + dgz * gr2;

    const double ggz[3] = {dgz * rg[0], dgz * rg[1], dgz * rg[2]};
    const double lap_gz = dgz * r_lap + d2gz * gr2;
    for (int a = 0; a < 3; ++a) {
      f_val[5 + a] = v[a] * gz;
      double dot_gu_gg = 0.0;
      for (int c = 0; c < 3; ++c) {
        f_grad[c][5 + a] = ug[c][a] * gz + v[a] * ggz[c];
        dot_gu_gg += ug[c][a] * ggz[c];
      }
      f_lap[5 + a] = v[a] * lap_gz + 2.0 * dot_gu_gg;
    }
  }
}

// Primal RMSNorm: `y = scale * x * rsqrt(mean(x^2) + eps)` (`X` and `Y` may alias).
void apply_rmsnorm_primal(core::ConstMatrixView X,
                          const double* scale,
                          core::MatrixView<double> Y) noexcept {
  const std::size_t T = X.rows();
  const std::size_t C = X.cols();
  const double inv_c = 1.0 / static_cast<double>(C);
  for (std::size_t t = 0; t < T; ++t) {
    const double* xr = X.row_ptr(t);
    double* yr = Y.row_ptr(t);
    double ms = 0.0;
    for (std::size_t c = 0; c < C; ++c) ms += xr[c] * xr[c];
    const double s = 1.0 / std::sqrt(ms * inv_c + kRmsNormEps);
    for (std::size_t c = 0; c < C; ++c) yr[c] = scale[c] * xr[c] * s;
  }
}

// Single-row RMSNorm in-place: `x = scale * x * rsqrt(mean(x^2) + eps)`.
inline void apply_rmsnorm_row_inplace(double* x, const double* scale, std::size_t C) noexcept {
  const double inv_c = 1.0 / static_cast<double>(C);
  double ms = 0.0;
  for (std::size_t c = 0; c < C; ++c) ms += x[c] * x[c];
  const double s = 1.0 / std::sqrt(ms * inv_c + kRmsNormEps);
  for (std::size_t c = 0; c < C; ++c) x[c] = scale[c] * x[c] * s;
}

// Exact Forward-Laplacian RMSNorm for 5-plane JetView.
void apply_rmsnorm_jet(core::jet::ConstJetView X,
                       const double* scale,
                       core::jet::JetView<double> Y,
                       core::Arena& arena) noexcept {
  core::ArenaScope scope(arena);
  const std::size_t D = X.coord_dim();
  const std::size_t T = X.num_tokens();
  const std::size_t C = X.channels();
  const double inv_c = 1.0 / static_cast<double>(C);

  double* y_unit = arena.alloc<double>(C);
  double* sum_ag = arena.alloc<double>(C);

  for (std::size_t t = 0; t < T; ++t) {
    const double* x = X.val_matrix().row_ptr(t);
    const double* lx = X.lap_matrix().row_ptr(t);
    double* y_out = Y.val_matrix().row_ptr(t);
    double* ly_out = Y.lap_matrix().row_ptr(t);

    double ms = 0.0;
    for (std::size_t c = 0; c < C; ++c) ms += x[c] * x[c];
    const double s = 1.0 / std::sqrt(ms * inv_c + kRmsNormEps);

    double beta = 0.0;
    for (std::size_t c = 0; c < C; ++c) {
      const double yu = x[c] * s;
      y_unit[c] = yu;
      y_out[c] = scale[c] * yu;
      beta += yu * lx[c];
      sum_ag[c] = 0.0;
    }
    beta *= inv_c;

    double sum_quad = 0.0;
    for (std::size_t k = 0; k < D; ++k) {
      const double* gk = X.grad_matrix(k).row_ptr(t);
      double a = 0.0;
      double g2 = 0.0;
      for (std::size_t c = 0; c < C; ++c) {
        a += y_unit[c] * gk[c];
        g2 += gk[c] * gk[c];
      }
      a *= inv_c;
      g2 *= inv_c;
      sum_quad += 3.0 * a * a - g2;

      double* dyk = Y.grad_matrix(k).row_ptr(t);
      for (std::size_t c = 0; c < C; ++c) {
        dyk[c] = scale[c] * s * (gk[c] - y_unit[c] * a);
        sum_ag[c] += a * gk[c];
      }
    }

    const double s2 = s * s;
    for (std::size_t c = 0; c < C; ++c) {
      const double lu =
          s * (lx[c] - y_unit[c] * beta) + s2 * (y_unit[c] * sum_quad - 2.0 * sum_ag[c]);
      ly_out[c] = scale[c] * lu;
    }
  }
}

// Reverse-mode VJP of RMSNorm.
void apply_rmsnorm_vjp(core::ConstMatrixView X,
                       const double* scale,
                       core::ConstMatrixView dY,
                       core::MatrixView<double> dX,
                       double* dscale,
                       bool accumulate_dx,
                       KfacBlockAccumulator* kfac_acc,
                       std::size_t blk_scale,
                       core::Arena& arena) noexcept {
  core::ArenaScope scope(arena);
  const std::size_t T = X.rows();
  const std::size_t C = X.cols();
  const double inv_c = 1.0 / static_cast<double>(C);
  double* ds_local = kfac_acc ? arena.alloc_zero<double>(C) : nullptr;

  for (std::size_t t = 0; t < T; ++t) {
    const double* xr = X.row_ptr(t);
    const double* dyr = dY.row_ptr(t);
    double* dxr = dX.row_ptr(t);

    double ms = 0.0;
    for (std::size_t c = 0; c < C; ++c) ms += xr[c] * xr[c];
    const double s = 1.0 / std::sqrt(ms * inv_c + kRmsNormEps);

    double dot = 0.0;
    for (std::size_t c = 0; c < C; ++c) {
      const double yu = xr[c] * s;
      const double ds = dyr[c] * yu;
      if (dscale) dscale[c] += ds;
      if (ds_local) ds_local[c] += ds;
      dot += (dyr[c] * scale[c]) * yu;
    }
    const double coeff = dot * inv_c;
    for (std::size_t c = 0; c < C; ++c) {
      const double yu = xr[c] * s;
      const double val = s * (dyr[c] * scale[c] - yu * coeff);
      dxr[c] = accumulate_dx ? (dxr[c] + val) : val;
    }
  }
  if (kfac_acc) {
    kfac_acc->accumulate_diagonal(blk_scale, ds_local, nullptr, C);
  }
}

// =============================================================================
// Cutoff-Aware Envelope Evaluation (Primal, 5-Plane Jet, VJP)
// =============================================================================

inline void accum_radial_5plane(double f,
                                double df,
                                double d2f,
                                double r_g0,
                                double r_g1,
                                double r_g2,
                                double r_lap,
                                std::size_t m,
                                core::jet::JetView<double> out_5p) noexcept {
  const double gr2 = r_g0 * r_g0 + r_g1 * r_g1 + r_g2 * r_g2;
  out_5p.val_ptr()[m] += f;
  out_5p.grad_ptr(0)[m] += df * r_g0;
  out_5p.grad_ptr(1)[m] += df * r_g1;
  out_5p.grad_ptr(2)[m] += df * r_g2;
  out_5p.lap_ptr()[m] += df * r_lap + d2f * gr2;
}

// Single-electron primal envelope row `[out_dim]` with optional `envelope_cutoff`.
void eval_envelope_single_electron_fir(const EnvelopeSpec& spec,
                                       std::size_t ch_idx,
                                       const double* theta,
                                       const double* r_i,
                                       core::ConstMatrixView atoms_na3,
                                       double envelope_cutoff,
                                       double* env_row_out,
                                       core::Arena& arena) {
  const EnvelopeChannelMeta& cm = spec.channels[ch_idx];
  const std::size_t na = spec.natoms;
  const std::size_t D_out = cm.out_dim;

  if (spec.cfg.kind == EnvelopeKind::kNull) {
    std::fill(env_row_out, env_row_out + D_out, 1.0);
    return;
  }
  std::memset(env_row_out, 0, D_out * sizeof(double));
  if (na == 0) return;

  const bool use_cut = (envelope_cutoff > 0.0);

  if (spec.cfg.kind == EnvelopeKind::kIsotropic) {
    const double* pi = theta + cm.off_pi;
    const double* sigma = theta + cm.off_sigma;
    for (std::size_t I = 0; I < na; ++I) {
      const double ux = r_i[0] - atoms_na3(I, 0);
      const double uy = r_i[1] - atoms_na3(I, 1);
      const double uz = r_i[2] - atoms_na3(I, 2);
      const double u = ux * ux + uy * uy + uz * uz;
      double g_cut = 1.0, dg = 0.0, d2g = 0.0;
      if (use_cut && !eval_p4_cutoff_u(u, envelope_cutoff, g_cut, dg, d2g)) continue;
      const double r = std::sqrt(u);
      const double* pi_I = pi + I * D_out;
      const double* sig_I = sigma + I * D_out;
      for (std::size_t m = 0; m < D_out; ++m) {
        env_row_out[m] += (pi_I[m] * g_cut) * std::exp(-sig_I[m] * r);
      }
    }
    return;
  }

  if (spec.cfg.kind == EnvelopeKind::kBottleneck) {
    const std::size_t nenv = spec.cfg.bottleneck_nenv;
    const double* pi = theta + cm.off_pi;
    const double* sigma = theta + cm.off_sigma;
    const double* w = theta + cm.off_w;
    core::ArenaScope scope(arena);
    double* bn = arena.alloc_zero<double>(nenv);
    for (std::size_t I = 0; I < na; ++I) {
      const double ux = r_i[0] - atoms_na3(I, 0);
      const double uy = r_i[1] - atoms_na3(I, 1);
      const double uz = r_i[2] - atoms_na3(I, 2);
      const double u = ux * ux + uy * uy + uz * uz;
      double g_cut = 1.0, dg = 0.0, d2g = 0.0;
      if (use_cut && !eval_p4_cutoff_u(u, envelope_cutoff, g_cut, dg, d2g)) continue;
      const double r = std::sqrt(u);
      for (std::size_t b = 0; b < nenv; ++b) {
        bn[b] += (pi[I * nenv + b] * g_cut) * std::exp(-sigma[I * nenv + b] * r);
      }
    }
    core::linalg::gemv(core::linalg::Transpose::kTrans, nenv, D_out, 1.0, w, D_out, bn, 0.0, env_row_out);
    return;
  }

  if (spec.cfg.kind == EnvelopeKind::kDiagonal) {
    const double* pi = theta + cm.off_pi;
    const double* sigma = theta + cm.off_sigma;
    for (std::size_t I = 0; I < na; ++I) {
      const double ux = r_i[0] - atoms_na3(I, 0);
      const double uy = r_i[1] - atoms_na3(I, 1);
      const double uz = r_i[2] - atoms_na3(I, 2);
      const double u = ux * ux + uy * uy + uz * uz;
      double g_cut = 1.0, dg = 0.0, d2g = 0.0;
      if (use_cut && !eval_p4_cutoff_u(u, envelope_cutoff, g_cut, dg, d2g)) continue;
      const double* s0 = sigma + (I * 3 + 0) * D_out;
      const double* s1 = sigma + (I * 3 + 1) * D_out;
      const double* s2 = sigma + (I * 3 + 2) * D_out;
      const double* pi_I = pi + I * D_out;
      for (std::size_t m = 0; m < D_out; ++m) {
        const double vx = ux * s0[m], vy = uy * s1[m], vz = uz * s2[m];
        const double r = std::sqrt(vx * vx + vy * vy + vz * vz);
        env_row_out[m] += (pi_I[m] * g_cut) * std::exp(-r);
      }
    }
    return;
  }

  if (spec.cfg.kind == EnvelopeKind::kFull) {
    const double* pi = theta + cm.off_pi;
    const double* sigma = theta + cm.off_sigma;
    core::ArenaScope scope(arena);
    double* u0 = arena.alloc<double>(D_out);
    double* u1 = arena.alloc<double>(D_out);
    double* u2 = arena.alloc<double>(D_out);
    for (std::size_t I = 0; I < na; ++I) {
      const double ux = r_i[0] - atoms_na3(I, 0);
      const double uy = r_i[1] - atoms_na3(I, 1);
      const double uz = r_i[2] - atoms_na3(I, 2);
      const double u = ux * ux + uy * uy + uz * uz;
      double g_cut = 1.0, dg = 0.0, d2g = 0.0;
      if (use_cut && !eval_p4_cutoff_u(u, envelope_cutoff, g_cut, dg, d2g)) continue;
      const double* s00 = sigma + ((0 * 3 + 0) * na + I) * D_out;
      const double* s10 = sigma + ((1 * 3 + 0) * na + I) * D_out;
      const double* s20 = sigma + ((2 * 3 + 0) * na + I) * D_out;
      const double* s01 = sigma + ((0 * 3 + 1) * na + I) * D_out;
      const double* s11 = sigma + ((1 * 3 + 1) * na + I) * D_out;
      const double* s21 = sigma + ((2 * 3 + 1) * na + I) * D_out;
      const double* s02 = sigma + ((0 * 3 + 2) * na + I) * D_out;
      const double* s12 = sigma + ((1 * 3 + 2) * na + I) * D_out;
      const double* s22 = sigma + ((2 * 3 + 2) * na + I) * D_out;
      for (std::size_t m = 0; m < D_out; ++m) {
        u0[m] = ux * s00[m] + uy * s10[m] + uz * s20[m];
        u1[m] = ux * s01[m] + uy * s11[m] + uz * s21[m];
        u2[m] = ux * s02[m] + uy * s12[m] + uz * s22[m];
      }
      const double* pi_I = pi + I * D_out;
      for (std::size_t m = 0; m < D_out; ++m) {
        const double r = std::sqrt(u0[m] * u0[m] + u1[m] * u1[m] + u2[m] * u2[m]);
        env_row_out[m] += (pi_I[m] * g_cut) * std::exp(-r);
      }
    }
    return;
  }

  throw std::invalid_argument("FirNodusFormerWavefunction: unsupported envelope kind");
}

// Evaluate 5-plane (`coord_dim = 3`, `num_tokens = 1`, `channels = D_out`) envelope jet for one electron
// with optional `envelope_cutoff` and optional `Li` (`metric_chol_LT + 9*i`).
void eval_envelope_5plane_fir(const EnvelopeSpec& spec,
                              std::size_t ch_idx,
                              const double* theta,
                              const double* r_i,
                              core::ConstMatrixView atoms_na3,
                              const double* Li,
                              double envelope_cutoff,
                              core::jet::JetView<double> env_5p_out,
                              core::Arena& arena) {
  const EnvelopeChannelMeta& cm = spec.channels[ch_idx];
  const std::size_t na = spec.natoms;
  const std::size_t D_out = cm.out_dim;

  env_5p_out.set_zero();
  if (spec.cfg.kind == EnvelopeKind::kNull) {
    for (std::size_t m = 0; m < D_out; ++m) env_5p_out.val_ptr()[m] = 1.0;
    return;
  }
  if (na == 0) return;

  const bool use_cut = (envelope_cutoff > 0.0);

  if (spec.cfg.kind == EnvelopeKind::kIsotropic) {
    const double* pi = theta + cm.off_pi;
    const double* sigma = theta + cm.off_sigma;
    for (std::size_t I = 0; I < na; ++I) {
      const double v[3] = {r_i[0] - atoms_na3(I, 0),
                           r_i[1] - atoms_na3(I, 1),
                           r_i[2] - atoms_na3(I, 2)};
      const double u = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
      double r = 0.0, rg[3] = {0.0, 0.0, 0.0}, r_lap = 0.0;
      double f_c = 1.0, f_r = 0.0, f_rr = 0.0;
      if (use_cut) {
        if (!(u < envelope_cutoff * envelope_cutoff)) continue;
        eval_1e_norm_5plane(v, u, Li, r, rg, r_lap);
        if (!eval_p4_cutoff_r(u, r, envelope_cutoff, f_c, f_r, f_rr)) continue;
      } else {
        eval_1e_norm_5plane(v, u, Li, r, rg, r_lap);
      }
      const double* pi_I = pi + I * D_out;
      const double* sig_I = sigma + I * D_out;
      for (std::size_t m = 0; m < D_out; ++m) {
        const double s = sig_I[m];
        const double e = pi_I[m] * std::exp(-s * r);
        const double h0 = e * f_c;
        const double h1 = e * (-s * f_c + f_r);
        const double h2 = e * (s * s * f_c - 2.0 * s * f_r + f_rr);
        accum_radial_5plane(h0, h1, h2, rg[0], rg[1], rg[2], r_lap, m, env_5p_out);
      }
    }
    return;
  }

  if (spec.cfg.kind == EnvelopeKind::kBottleneck) {
    const std::size_t nenv = spec.cfg.bottleneck_nenv;
    const double* pi = theta + cm.off_pi;
    const double* sigma = theta + cm.off_sigma;
    const double* w = theta + cm.off_w;
    core::ArenaScope scope(arena);
    core::jet::JetView<double> bn_5p = core::jet::make_arena_jet(arena, 3, 1, nenv, true);
    for (std::size_t I = 0; I < na; ++I) {
      const double v[3] = {r_i[0] - atoms_na3(I, 0),
                           r_i[1] - atoms_na3(I, 1),
                           r_i[2] - atoms_na3(I, 2)};
      const double u = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
      double r = 0.0, rg[3] = {0.0, 0.0, 0.0}, r_lap = 0.0;
      double f_c = 1.0, f_r = 0.0, f_rr = 0.0;
      if (use_cut) {
        if (!(u < envelope_cutoff * envelope_cutoff)) continue;
        eval_1e_norm_5plane(v, u, Li, r, rg, r_lap);
        if (!eval_p4_cutoff_r(u, r, envelope_cutoff, f_c, f_r, f_rr)) continue;
      } else {
        eval_1e_norm_5plane(v, u, Li, r, rg, r_lap);
      }
      for (std::size_t b = 0; b < nenv; ++b) {
        const double s = sigma[I * nenv + b];
        const double e = pi[I * nenv + b] * std::exp(-s * r);
        const double h0 = e * f_c;
        const double h1 = e * (-s * f_c + f_r);
        const double h2 = e * (s * s * f_c - 2.0 * s * f_r + f_rr);
        accum_radial_5plane(h0, h1, h2, rg[0], rg[1], rg[2], r_lap, b, bn_5p);
      }
    }
    core::jet::linear_jet(bn_5p, core::ConstMatrixView(w, nenv, D_out), nullptr, env_5p_out);
    return;
  }

  if (spec.cfg.kind == EnvelopeKind::kDiagonal || spec.cfg.kind == EnvelopeKind::kFull) {
    const double* pi = theta + cm.off_pi;
    const double* sigma = theta + cm.off_sigma;
    core::ArenaScope scope(arena);
    core::jet::JetView<double> u_5p = core::jet::make_arena_jet(arena, 3, D_out, 3, false);
    core::jet::JetView<double> r_5p = core::jet::make_arena_jet(arena, 3, D_out, 1, false);
    core::jet::JetView<double> atom_5p =
        use_cut ? core::jet::make_arena_jet(arena, 3, 1, D_out, false) : core::jet::JetView<double>{};

    double ug[3][3];
    if (!Li) {
      for (int c = 0; c < 3; ++c) {
        for (int a = 0; a < 3; ++a) ug[c][a] = (a == c) ? 1.0 : 0.0;
      }
    } else {
      for (int c = 0; c < 3; ++c) {
        for (int a = 0; a < 3; ++a) ug[c][a] = Li[a * 3 + c];
      }
    }

    for (std::size_t I = 0; I < na; ++I) {
      const double v[3] = {r_i[0] - atoms_na3(I, 0),
                           r_i[1] - atoms_na3(I, 1),
                           r_i[2] - atoms_na3(I, 2)};
      const double u = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
      double wc = 1.0, dw_du = 0.0, d2w_du2 = 0.0;
      double w_val = 1.0, w_grad[3] = {0.0, 0.0, 0.0}, w_lap = 0.0;
      if (use_cut) {
        if (!eval_p4_cutoff_u(u, envelope_cutoff, wc, dw_du, d2w_du2)) continue;
        eval_1e_cutoff_5plane(v, u, wc, dw_du, d2w_du2, Li, w_val, w_grad, w_lap);
      }

      u_5p.set_zero();
      if (spec.cfg.kind == EnvelopeKind::kDiagonal) {
        const double* sig_I = sigma + I * 3 * D_out;
        for (int a = 0; a < 3; ++a) {
          const double* sa = sig_I + a * D_out;
          for (std::size_t m = 0; m < D_out; ++m) {
            const double sm = sa[m];
            u_5p.val_matrix()(m, a) = v[a] * sm;
            u_5p.grad_matrix(0)(m, a) = ug[0][a] * sm;
            u_5p.grad_matrix(1)(m, a) = ug[1][a] * sm;
            u_5p.grad_matrix(2)(m, a) = ug[2][a] * sm;
          }
        }
      } else {
        for (int alpha = 0; alpha < 3; ++alpha) {
          for (int beta = 0; beta < 3; ++beta) {
            const double* sig_ab = sigma + ((alpha * 3 + beta) * na + I) * D_out;
            for (std::size_t m = 0; m < D_out; ++m) {
              const double s = sig_ab[m];
              u_5p.val_matrix()(m, beta) += v[alpha] * s;
              u_5p.grad_matrix(0)(m, beta) += ug[0][alpha] * s;
              u_5p.grad_matrix(1)(m, beta) += ug[1][alpha] * s;
              u_5p.grad_matrix(2)(m, beta) += ug[2][alpha] * s;
            }
          }
        }
      }
      core::jet::l2_norm_3d_jet(u_5p, r_5p);

      const double* pi_I = pi + I * D_out;
      if (!use_cut) {
        for (std::size_t m = 0; m < D_out; ++m) {
          const double r = r_5p.val_matrix()(m, 0);
          const double e = pi_I[m] * std::exp(-r);
          accum_radial_5plane(e, -e, e,
                              r_5p.grad_matrix(0)(m, 0),
                              r_5p.grad_matrix(1)(m, 0),
                              r_5p.grad_matrix(2)(m, 0),
                              r_5p.lap_matrix()(m, 0),
                              m, env_5p_out);
        }
      } else {
        atom_5p.set_zero();
        for (std::size_t m = 0; m < D_out; ++m) {
          const double r = r_5p.val_matrix()(m, 0);
          const double e = pi_I[m] * std::exp(-r);
          accum_radial_5plane(e, -e, e,
                              r_5p.grad_matrix(0)(m, 0),
                              r_5p.grad_matrix(1)(m, 0),
                              r_5p.grad_matrix(2)(m, 0),
                              r_5p.lap_matrix()(m, 0),
                              m, atom_5p);
        }
        const double* av = atom_5p.val_ptr();
        const double* ag0 = atom_5p.grad_ptr(0);
        const double* ag1 = atom_5p.grad_ptr(1);
        const double* ag2 = atom_5p.grad_ptr(2);
        const double* al = atom_5p.lap_ptr();
        for (std::size_t m = 0; m < D_out; ++m) {
          env_5p_out.val_ptr()[m] += w_val * av[m];
          env_5p_out.grad_ptr(0)[m] += w_grad[0] * av[m] + w_val * ag0[m];
          env_5p_out.grad_ptr(1)[m] += w_grad[1] * av[m] + w_val * ag1[m];
          env_5p_out.grad_ptr(2)[m] += w_grad[2] * av[m] + w_val * ag2[m];
          env_5p_out.lap_ptr()[m] +=
              w_lap * av[m] + w_val * al[m] +
              2.0 * (w_grad[0] * ag0[m] + w_grad[1] * ag1[m] + w_grad[2] * ag2[m]);
        }
      }
    }
    return;
  }

  throw std::invalid_argument("FirNodusFormerWavefunction: unsupported envelope kind");
}

// Cutoff-aware channel envelope VJP (`Y = X * env`, real mode).
void eval_envelope_channel_vjp_fir(const EnvelopeSpec& spec,
                                   std::size_t ch_idx,
                                   const double* theta,
                                   core::ConstMatrixView R_ch_ns3,
                                   core::ConstMatrixView atoms_na3,
                                   double envelope_cutoff,
                                   core::ConstMatrixView env_mat,
                                   core::ConstMatrixView X_pre_env,
                                   core::ConstMatrixView dY,
                                   core::MatrixView<double> dX_out,
                                   double* dtheta,
                                   KfacBlockAccumulator* kfac_acc,
                                   core::Arena& arena) {
  const EnvelopeChannelMeta& cm = spec.channels[ch_idx];
  const std::size_t n_el = X_pre_env.rows();
  const std::size_t D_out = cm.out_dim;
  const std::size_t na = spec.natoms;

  if (spec.cfg.kind == EnvelopeKind::kNull) {
    for (std::size_t i = 0; i < n_el; ++i) {
      std::memcpy(dX_out.row_ptr(i), dY.row_ptr(i), D_out * sizeof(double));
    }
    return;
  }

  core::ArenaScope scope(arena);
  core::MatrixView<double> dEnv = core::make_arena_matrix<double>(arena, n_el, D_out, false);
  for (std::size_t i = 0; i < n_el; ++i) {
    const double* er = env_mat.row_ptr(i);
    const double* xr = X_pre_env.row_ptr(i);
    const double* dyr = dY.row_ptr(i);
    double* dxr = dX_out.row_ptr(i);
    double* der = dEnv.row_ptr(i);
    for (std::size_t m = 0; m < D_out; ++m) {
      dxr[m] = dyr[m] * er[m];
      der[m] = dyr[m] * xr[m];
    }
  }

  auto commit_diag = [&](std::size_t off, std::size_t blk, const double* g_re, std::size_t sz) {
    if (dtheta != nullptr) core::linalg::axpy(sz, 1.0, g_re, dtheta + off);
    if (kfac_acc != nullptr) kfac_acc->accumulate_diagonal(blk, g_re, nullptr, sz);
  };

  const bool use_cut = (envelope_cutoff > 0.0);

  if (spec.cfg.kind == EnvelopeKind::kIsotropic) {
    const double* pi = theta + cm.off_pi;
    const double* sigma = theta + cm.off_sigma;
    const std::size_t sz = na * D_out;
    double* dpi = arena.alloc_zero<double>(sz);
    double* dsig = arena.alloc_zero<double>(sz);

    for (std::size_t i = 0; i < n_el; ++i) {
      const double rx = R_ch_ns3(i, 0), ry = R_ch_ns3(i, 1), rz = R_ch_ns3(i, 2);
      const double* der = dEnv.row_ptr(i);
      for (std::size_t I = 0; I < na; ++I) {
        const double ux = rx - atoms_na3(I, 0);
        const double uy = ry - atoms_na3(I, 1);
        const double uz = rz - atoms_na3(I, 2);
        const double u = ux * ux + uy * uy + uz * uz;
        double g_cut = 1.0, dg = 0.0, d2g = 0.0;
        if (use_cut && !eval_p4_cutoff_u(u, envelope_cutoff, g_cut, dg, d2g)) continue;
        const double r = std::sqrt(u);
        for (std::size_t m = 0; m < D_out; ++m) {
          const std::size_t idx = I * D_out + m;
          const double ex = std::exp(-sigma[idx] * r) * g_cut;
          const double dr = der[m];
          dpi[idx] += dr * ex;
          dsig[idx] += -dr * pi[idx] * r * ex;
        }
      }
    }
    commit_diag(cm.off_pi, cm.blk_pi, dpi, sz);
    commit_diag(cm.off_sigma, cm.blk_sigma, dsig, sz);
    return;
  }

  if (spec.cfg.kind == EnvelopeKind::kBottleneck) {
    const std::size_t nenv = spec.cfg.bottleneck_nenv;
    const double* pi = theta + cm.off_pi;
    const double* sigma = theta + cm.off_sigma;
    const double* w = theta + cm.off_w;

    core::MatrixView<double> bn_mat = core::make_arena_matrix<double>(arena, n_el, nenv, true);
    for (std::size_t i = 0; i < n_el; ++i) {
      const double rx = R_ch_ns3(i, 0), ry = R_ch_ns3(i, 1), rz = R_ch_ns3(i, 2);
      for (std::size_t I = 0; I < na; ++I) {
        const double ux = rx - atoms_na3(I, 0);
        const double uy = ry - atoms_na3(I, 1);
        const double uz = rz - atoms_na3(I, 2);
        const double u = ux * ux + uy * uy + uz * uz;
        double g_cut = 1.0, dg = 0.0, d2g = 0.0;
        if (use_cut && !eval_p4_cutoff_u(u, envelope_cutoff, g_cut, dg, d2g)) continue;
        const double r = std::sqrt(u);
        for (std::size_t b = 0; b < nenv; ++b) {
          bn_mat(i, b) += (pi[I * nenv + b] * g_cut) * std::exp(-sigma[I * nenv + b] * r);
        }
      }
    }

    core::MatrixView<double> dBn = core::make_arena_matrix<double>(arena, n_el, nenv, false);
    core::MatrixView<double> dW =
        (dtheta != nullptr) ? core::MatrixView<double>(dtheta + cm.off_w, nenv, D_out)
                            : core::MatrixView<double>{};
    core::vjp::linear_vjp(bn_mat, core::ConstMatrixView(w, nenv, D_out), dEnv, dBn, dW, nullptr, true, false);
    if (kfac_acc != nullptr) {
      kfac_acc->accumulate_dense(cm.blk_w, bn_mat, false, dEnv, core::ConstMatrixView{});
    }

    const std::size_t sz = na * nenv;
    double* dpi = arena.alloc_zero<double>(sz);
    double* dsig = arena.alloc_zero<double>(sz);
    for (std::size_t i = 0; i < n_el; ++i) {
      const double rx = R_ch_ns3(i, 0), ry = R_ch_ns3(i, 1), rz = R_ch_ns3(i, 2);
      for (std::size_t I = 0; I < na; ++I) {
        const double ux = rx - atoms_na3(I, 0);
        const double uy = ry - atoms_na3(I, 1);
        const double uz = rz - atoms_na3(I, 2);
        const double u = ux * ux + uy * uy + uz * uz;
        double g_cut = 1.0, dg = 0.0, d2g = 0.0;
        if (use_cut && !eval_p4_cutoff_u(u, envelope_cutoff, g_cut, dg, d2g)) continue;
        const double r = std::sqrt(u);
        for (std::size_t b = 0; b < nenv; ++b) {
          const std::size_t idx = I * nenv + b;
          const double ex = std::exp(-sigma[idx] * r) * g_cut;
          dpi[idx] += dBn(i, b) * ex;
          dsig[idx] += -dBn(i, b) * pi[idx] * r * ex;
        }
      }
    }
    commit_diag(cm.off_pi, cm.blk_pi, dpi, sz);
    commit_diag(cm.off_sigma, cm.blk_sigma, dsig, sz);
    return;
  }

  if (spec.cfg.kind == EnvelopeKind::kDiagonal) {
    const double* pi = theta + cm.off_pi;
    const double* sigma = theta + cm.off_sigma;
    const std::size_t sz_pi = na * D_out;
    const std::size_t sz_sig = na * 3 * D_out;
    double* dpi = arena.alloc_zero<double>(sz_pi);
    double* dsig = arena.alloc_zero<double>(sz_sig);

    for (std::size_t i = 0; i < n_el; ++i) {
      const double rx = R_ch_ns3(i, 0), ry = R_ch_ns3(i, 1), rz = R_ch_ns3(i, 2);
      const double* der = dEnv.row_ptr(i);
      for (std::size_t I = 0; I < na; ++I) {
        const double ux = rx - atoms_na3(I, 0);
        const double uy = ry - atoms_na3(I, 1);
        const double uz = rz - atoms_na3(I, 2);
        const double u = ux * ux + uy * uy + uz * uz;
        double g_cut = 1.0, dg = 0.0, d2g = 0.0;
        if (use_cut && !eval_p4_cutoff_u(u, envelope_cutoff, g_cut, dg, d2g)) continue;
        const double* s0 = sigma + (I * 3 + 0) * D_out;
        const double* s1 = sigma + (I * 3 + 1) * D_out;
        const double* s2 = sigma + (I * 3 + 2) * D_out;
        for (std::size_t m = 0; m < D_out; ++m) {
          const double vx = ux * s0[m], vy = uy * s1[m], vz = uz * s2[m];
          const double r = std::sqrt(vx * vx + vy * vy + vz * vz);
          const double ex = std::exp(-r) * g_cut;
          const double inv_r = (r > 1e-30) ? (1.0 / r) : 0.0;
          const std::size_t ipi = I * D_out + m;
          const double dr = der[m];
          dpi[ipi] += dr * ex;
          const double coeff = -dr * pi[ipi] * ex * inv_r;
          dsig[(I * 3 + 0) * D_out + m] += coeff * vx * ux;
          dsig[(I * 3 + 1) * D_out + m] += coeff * vy * uy;
          dsig[(I * 3 + 2) * D_out + m] += coeff * vz * uz;
        }
      }
    }
    commit_diag(cm.off_pi, cm.blk_pi, dpi, sz_pi);
    commit_diag(cm.off_sigma, cm.blk_sigma, dsig, sz_sig);
    return;
  }

  if (spec.cfg.kind == EnvelopeKind::kFull) {
    const double* pi = theta + cm.off_pi;
    const double* sigma = theta + cm.off_sigma;
    const std::size_t sz_pi = na * D_out;
    const std::size_t sz_sig = 3 * 3 * na * D_out;
    double* dpi = arena.alloc_zero<double>(sz_pi);
    double* dsig = arena.alloc_zero<double>(sz_sig);
    double* u0 = arena.alloc<double>(D_out);
    double* u1 = arena.alloc<double>(D_out);
    double* u2 = arena.alloc<double>(D_out);

    for (std::size_t I = 0; I < na; ++I) {
      core::MatrixView<double> ae_atom =
          (kfac_acc != nullptr) ? core::make_arena_matrix<double>(arena, n_el, 3, true)
                                : core::MatrixView<double>{};
      core::MatrixView<double> dU =
          (kfac_acc != nullptr) ? core::make_arena_matrix<double>(arena, n_el, 3 * D_out, true)
                                : core::MatrixView<double>{};

      const double* s00 = sigma + ((0 * 3 + 0) * na + I) * D_out;
      const double* s10 = sigma + ((1 * 3 + 0) * na + I) * D_out;
      const double* s20 = sigma + ((2 * 3 + 0) * na + I) * D_out;
      const double* s01 = sigma + ((0 * 3 + 1) * na + I) * D_out;
      const double* s11 = sigma + ((1 * 3 + 1) * na + I) * D_out;
      const double* s21 = sigma + ((2 * 3 + 1) * na + I) * D_out;
      const double* s02 = sigma + ((0 * 3 + 2) * na + I) * D_out;
      const double* s12 = sigma + ((1 * 3 + 2) * na + I) * D_out;
      const double* s22 = sigma + ((2 * 3 + 2) * na + I) * D_out;

      for (std::size_t i = 0; i < n_el; ++i) {
        const double ux = R_ch_ns3(i, 0) - atoms_na3(I, 0);
        const double uy = R_ch_ns3(i, 1) - atoms_na3(I, 1);
        const double uz = R_ch_ns3(i, 2) - atoms_na3(I, 2);
        const double u_sq = ux * ux + uy * uy + uz * uz;
        double g_cut = 1.0, dg = 0.0, d2g = 0.0;
        if (use_cut && !eval_p4_cutoff_u(u_sq, envelope_cutoff, g_cut, dg, d2g)) continue;

        const double u_vec[3] = {ux, uy, uz};
        if (kfac_acc != nullptr) {
          ae_atom(i, 0) = ux;
          ae_atom(i, 1) = uy;
          ae_atom(i, 2) = uz;
        }
        for (std::size_t m = 0; m < D_out; ++m) {
          u0[m] = ux * s00[m] + uy * s10[m] + uz * s20[m];
          u1[m] = ux * s01[m] + uy * s11[m] + uz * s21[m];
          u2[m] = ux * s02[m] + uy * s12[m] + uz * s22[m];
        }
        for (std::size_t m = 0; m < D_out; ++m) {
          const double r = std::sqrt(u0[m] * u0[m] + u1[m] * u1[m] + u2[m] * u2[m]);
          const double inv_r = (r > 1e-30) ? (1.0 / r) : 0.0;
          const std::size_t ipi = I * D_out + m;
          const double ex = std::exp(-r) * g_cut;
          const double dr_in = dEnv(i, m);
          dpi[ipi] += dr_in * ex;
          const double scale_r = dr_in * (-pi[ipi] * ex) * inv_r;
          const double um[3] = {u0[m], u1[m], u2[m]};
          for (int beta = 0; beta < 3; ++beta) {
            const double du_r = scale_r * um[beta];
            if (kfac_acc != nullptr) dU(i, beta * D_out + m) = du_r;
            for (int alpha = 0; alpha < 3; ++alpha) {
              dsig[((alpha * 3 + beta) * na + I) * D_out + m] += u_vec[alpha] * du_r;
            }
          }
        }
      }
      if (kfac_acc != nullptr) {
        kfac_acc->accumulate_qmc_blocked_dense(cm.blk_sigma, I, ae_atom, dU, core::ConstMatrixView{});
      }
    }
    commit_diag(cm.off_pi, cm.blk_pi, dpi, sz_pi);
    if (dtheta != nullptr) core::linalg::axpy(sz_sig, 1.0, dsig, dtheta + cm.off_sigma);
    return;
  }

  throw std::invalid_argument("FirNodusFormerWavefunction: unsupported envelope kind");
}

// =============================================================================
// 1-Hop e-e CSR Neighbor Graph & Sparse-Jacobian Jet (`N_e + E` Slots)
// =============================================================================

struct SparseEEGraph {
  std::size_t N = 0;
  std::size_t E_u = 0;  // Unordered active edges (a < b)
  std::size_t E = 0;    // Directed active edges (2 * E_u)
  std::size_t* row_ptr = nullptr;        // [N + 1]
  std::size_t* col_idx = nullptr;        // [E]
  std::size_t* edge_to_upair = nullptr;  // [E] -> [0, E_u)
  std::size_t* rev_edge = nullptr;       // [E] -> reverse directed edge index
  std::size_t* upair_i = nullptr;        // [E_u] (a < b)
  std::size_t* upair_j = nullptr;        // [E_u]
  double* upair_u_sq = nullptr;          // [E_u]
  double* upair_c = nullptr;             // [E_u] g(u)
  double* upair_dc = nullptr;            // [E_u] g'(u)
  double* upair_d2c = nullptr;           // [E_u] g''(u)
};

SparseEEGraph build_sparse_ee_graph(core::ConstMatrixView R_ne3,
                                    double cutoff,
                                    core::Arena& arena) noexcept {
  SparseEEGraph g;
  const std::size_t N = R_ne3.rows();
  g.N = N;
  g.row_ptr = arena.alloc_zero<std::size_t>(N + 1);
  if (N <= 1) return g;

  std::size_t* deg = arena.alloc_zero<std::size_t>(N);
  std::size_t eu = 0;
  for (std::size_t a = 0; a < N; ++a) {
    const double ax = R_ne3(a, 0), ay = R_ne3(a, 1), az = R_ne3(a, 2);
    for (std::size_t b = a + 1; b < N; ++b) {
      const double vx = R_ne3(b, 0) - ax;
      const double vy = R_ne3(b, 1) - ay;
      const double vz = R_ne3(b, 2) - az;
      const double u_sq = vx * vx + vy * vy + vz * vz;
      double gc = 0.0, dg = 0.0, d2g = 0.0;
      if (eval_p4_cutoff_u(u_sq, cutoff, gc, dg, d2g)) {
        ++eu;
        ++deg[a];
        ++deg[b];
      }
    }
  }

  g.E_u = eu;
  g.E = 2 * eu;
  for (std::size_t i = 0; i < N; ++i) g.row_ptr[i + 1] = g.row_ptr[i] + deg[i];
  if (eu == 0) return g;

  g.col_idx = arena.alloc<std::size_t>(g.E);
  g.edge_to_upair = arena.alloc<std::size_t>(g.E);
  g.rev_edge = arena.alloc<std::size_t>(g.E);
  g.upair_i = arena.alloc<std::size_t>(eu);
  g.upair_j = arena.alloc<std::size_t>(eu);
  g.upair_u_sq = arena.alloc<double>(eu);
  g.upair_c = arena.alloc<double>(eu);
  g.upair_dc = arena.alloc<double>(eu);
  g.upair_d2c = arena.alloc<double>(eu);

  std::size_t* cur = arena.alloc<std::size_t>(N);
  std::memcpy(cur, g.row_ptr, N * sizeof(std::size_t));

  std::size_t u_idx = 0;
  for (std::size_t a = 0; a < N; ++a) {
    const double ax = R_ne3(a, 0), ay = R_ne3(a, 1), az = R_ne3(a, 2);
    for (std::size_t b = a + 1; b < N; ++b) {
      const double vx = R_ne3(b, 0) - ax;
      const double vy = R_ne3(b, 1) - ay;
      const double vz = R_ne3(b, 2) - az;
      const double u_sq = vx * vx + vy * vy + vz * vz;
      double gc = 0.0, dg = 0.0, d2g = 0.0;
      if (eval_p4_cutoff_u(u_sq, cutoff, gc, dg, d2g)) {
        g.upair_i[u_idx] = a;
        g.upair_j[u_idx] = b;
        g.upair_u_sq[u_idx] = u_sq;
        g.upair_c[u_idx] = gc;
        g.upair_dc[u_idx] = dg;
        g.upair_d2c[u_idx] = d2g;

        const std::size_t p_ab = cur[a]++;
        const std::size_t p_ba = cur[b]++;
        g.col_idx[p_ab] = b;
        g.edge_to_upair[p_ab] = u_idx;
        g.rev_edge[p_ab] = p_ba;

        g.col_idx[p_ba] = a;
        g.edge_to_upair[p_ba] = u_idx;
        g.rev_edge[p_ba] = p_ab;
        ++u_idx;
      }
    }
  }
  return g;
}

// Contiguous 1-hop sparse-Jacobian Jet stored as `[5 * N + 3 * E, C]`:
// - rows `[0 .. N-1]`:          `val [N, C]`
// - rows `[N .. 2N-1]`:         `lap [N, C]`
// - rows `[2N .. 5N+3E-1]`:     `jac [N + E, 3, C]` (`self` slots `0..N-1`, `nbr` slots `N..N+E-1`)
struct Sparse1HopJet {
  std::size_t N = 0;
  std::size_t E = 0;
  std::size_t C = 0;
  double* data = nullptr;

  std::size_t total_rows() const noexcept { return 5 * N + 3 * E; }
  std::size_t total_size() const noexcept { return total_rows() * C; }

  double* val_row(std::size_t i) const noexcept { return data + i * C; }
  double* lap_row(std::size_t i) const noexcept { return data + (N + i) * C; }
  double* jac_row(std::size_t slot, std::size_t gamma) const noexcept {
    return data + (2 * N + slot * 3 + gamma) * C;
  }

  core::MatrixView<double> stacked_matrix() const noexcept {
    return core::MatrixView<double>(data, total_rows(), C);
  }
  core::MatrixView<double> val_matrix() const noexcept {
    return core::MatrixView<double>(data, N, C);
  }
  core::MatrixView<double> lap_matrix() const noexcept {
    return core::MatrixView<double>(data + N * C, N, C);
  }

  void set_zero() const noexcept {
    if (total_size() > 0) std::memset(data, 0, total_size() * sizeof(double));
  }
};

Sparse1HopJet make_sparse_1hop_jet(core::Arena& arena,
                                   std::size_t N,
                                   std::size_t E,
                                   std::size_t C,
                                   bool zero_init = false) {
  Sparse1HopJet j;
  j.N = N;
  j.E = E;
  j.C = C;
  const std::size_t sz = j.total_size();
  j.data = zero_init ? arena.alloc_zero<double>(sz) : arena.alloc<double>(sz);
  return j;
}

inline void sparse_copy_jet(const Sparse1HopJet& src, Sparse1HopJet& dst) noexcept {
  assert(src.N == dst.N && src.E == dst.E && src.C == dst.C);
  std::memcpy(dst.data, src.data, src.total_size() * sizeof(double));
}

inline void sparse_axpy_jet(double alpha, const Sparse1HopJet& x, Sparse1HopJet& y) noexcept {
  assert(x.N == y.N && x.E == y.E && x.C == y.C);
  core::linalg::axpy(x.total_size(), alpha, x.data, y.data);
}

inline void sparse_scale_jet(double alpha, Sparse1HopJet& x) noexcept {
  core::linalg::scal(x.total_size(), alpha, x.data);
}

inline void sparse_linear_jet(const Sparse1HopJet& in,
                              core::ConstMatrixView W,
                              const double* bias,
                              Sparse1HopJet& out) noexcept {
  assert(in.N == out.N && in.E == out.E && in.C == W.rows() && out.C == W.cols());
  core::linalg::gemm(in.stacked_matrix(), W, out.stacked_matrix(), 1.0, 0.0);
  if (bias != nullptr) {
    for (std::size_t i = 0; i < out.N; ++i) {
      double* vr = out.val_row(i);
      for (std::size_t c = 0; c < out.C; ++c) vr[c] += bias[c];
    }
  }
}

inline void sparse_add_5plane_inplace(Sparse1HopJet& dst, core::jet::ConstJetView src_5p) noexcept {
  const std::size_t N = dst.N;
  const std::size_t C = dst.C;
  for (std::size_t i = 0; i < N; ++i) {
    double* dv = dst.val_row(i);
    double* dl = dst.lap_row(i);
    const double* sv = src_5p.val_matrix().row_ptr(i);
    const double* sl = src_5p.lap_matrix().row_ptr(i);
    for (std::size_t c = 0; c < C; ++c) {
      dv[c] += sv[c];
      dl[c] += sl[c];
    }
    for (std::size_t gamma = 0; gamma < 3; ++gamma) {
      double* dg = dst.jac_row(i, gamma);
      const double* sg = src_5p.grad_matrix(gamma).row_ptr(i);
      for (std::size_t c = 0; c < C; ++c) dg[c] += sg[c];
    }
  }
}

void sparse_tanh_jet_inplace(Sparse1HopJet& x, const SparseEEGraph& g) noexcept {
  const std::size_t N = x.N;
  const std::size_t C = x.C;
  for (std::size_t i = 0; i < N; ++i) {
    const std::size_t p0 = g.row_ptr[i];
    const std::size_t p1 = g.row_ptr[i + 1];
    double* xv = x.val_row(i);
    double* xl = x.lap_row(i);
    for (std::size_t c = 0; c < C; ++c) {
      const double t = std::tanh(xv[c]);
      const double d1 = 1.0 - t * t;
      const double d2 = -2.0 * t * d1;
      double g2 = 0.0;
      for (std::size_t gamma = 0; gamma < 3; ++gamma) {
        double& gx = x.jac_row(i, gamma)[c];
        g2 += gx * gx;
        gx *= d1;
      }
      for (std::size_t p = p0; p < p1; ++p) {
        const std::size_t slot = N + p;
        for (std::size_t gamma = 0; gamma < 3; ++gamma) {
          double& gx = x.jac_row(slot, gamma)[c];
          g2 += gx * gx;
          gx *= d1;
        }
      }
      xv[c] = t;
      xl[c] = d1 * xl[c] + d2 * g2;
    }
  }
}

void sparse_rmsnorm_jet(const Sparse1HopJet& X,
                        const double* scale,
                        const SparseEEGraph& g,
                        Sparse1HopJet& Y,
                        core::Arena& arena) noexcept {
  core::ArenaScope scope(arena);
  const std::size_t N = X.N;
  const std::size_t C = X.C;
  const double inv_c = 1.0 / static_cast<double>(C);
  double* y_unit = arena.alloc<double>(C);
  double* sum_ag = arena.alloc<double>(C);

  for (std::size_t i = 0; i < N; ++i) {
    const double* xv = X.val_row(i);
    const double* xl = X.lap_row(i);
    double* yv = Y.val_row(i);
    double* yl = Y.lap_row(i);

    double ms = 0.0;
    for (std::size_t c = 0; c < C; ++c) ms += xv[c] * xv[c];
    const double s = 1.0 / std::sqrt(ms * inv_c + kRmsNormEps);

    double beta = 0.0;
    for (std::size_t c = 0; c < C; ++c) {
      const double yu = xv[c] * s;
      y_unit[c] = yu;
      yv[c] = scale[c] * yu;
      beta += yu * xl[c];
      sum_ag[c] = 0.0;
    }
    beta *= inv_c;

    double sum_quad = 0.0;
    const std::size_t p0 = g.row_ptr[i];
    const std::size_t p1 = g.row_ptr[i + 1];
    const std::size_t n_slots = 1 + (p1 - p0);
    for (std::size_t k = 0; k < n_slots; ++k) {
      const std::size_t slot = (k == 0) ? i : (N + p0 + k - 1);
      for (std::size_t gamma = 0; gamma < 3; ++gamma) {
        const double* gk = X.jac_row(slot, gamma);
        double a = 0.0, g2 = 0.0;
        for (std::size_t c = 0; c < C; ++c) {
          a += y_unit[c] * gk[c];
          g2 += gk[c] * gk[c];
        }
        a *= inv_c;
        g2 *= inv_c;
        sum_quad += 3.0 * a * a - g2;

        double* dyk = Y.jac_row(slot, gamma);
        for (std::size_t c = 0; c < C; ++c) {
          dyk[c] = scale[c] * s * (gk[c] - y_unit[c] * a);
          sum_ag[c] += a * gk[c];
        }
      }
    }

    const double s2 = s * s;
    for (std::size_t c = 0; c < C; ++c) {
      const double lu =
          s * (xl[c] - y_unit[c] * beta) + s2 * (y_unit[c] * sum_quad - 2.0 * sum_ag[c]);
      yl[c] = scale[c] * lu;
    }
  }
}

// Build 8-plane (`coord_dim = 6`: `0..2` = electron `a`, `3..5` = electron `b`, `a < b`)
// smooth RBFs `[E_u, 32]` and cutoff scalar `[E_u, 1]` on active unordered edges.
void build_active_pair_rbf_and_cut_8plane(core::ConstMatrixView R_ne3,
                                          const std::vector<double>& spins,
                                          const SparseEEGraph& g,
                                          const double* metric_chol_LT,
                                          core::jet::JetView<double> pair_rbf_8p_u,
                                          core::jet::JetView<double> c_8p_u) noexcept {
  if (g.E_u == 0) return;
  pair_rbf_8p_u.set_zero();
  c_8p_u.set_zero();

  double vals[kNumRbfPerSpin], d1[kNumRbfPerSpin], d2[kNumRbfPerSpin];
  double Ja[3][3], Jb[3][3];

  for (std::size_t u = 0; u < g.E_u; ++u) {
    const std::size_t a = g.upair_i[u];
    const std::size_t b = g.upair_j[u];
    const double v[3] = {R_ne3(b, 0) - R_ne3(a, 0),
                         R_ne3(b, 1) - R_ne3(a, 1),
                         R_ne3(b, 2) - R_ne3(a, 2)};
    const double u_sq = g.upair_u_sq[u];
    eval_rbf_16(u_sq, vals, d1, d2);

    get_pair_jacobians(a, b, metric_chol_LT, Ja, Jb);
    double du_a[3] = {0.0, 0.0, 0.0};
    double du_b[3] = {0.0, 0.0, 0.0};
    double du_lap = 0.0;
    double du_sq = 0.0;
    for (int c = 0; c < 3; ++c) {
      double ga = 0.0, gb = 0.0;
      for (int k = 0; k < 3; ++k) {
        ga += v[k] * Ja[c][k];
        gb += v[k] * Jb[c][k];
        du_lap += 2.0 * (Ja[c][k] * Ja[c][k] + Jb[c][k] * Jb[c][k]);
      }
      du_a[c] = 2.0 * ga;
      du_b[c] = 2.0 * gb;
      du_sq += du_a[c] * du_a[c] + du_b[c] * du_b[c];
    }

    // Cutoff scalar 8-plane Jet `c_8p_u`:
    const double gc = g.upair_c[u];
    const double dgc = g.upair_dc[u];
    const double d2gc = g.upair_d2c[u];
    c_8p_u.val_matrix()(u, 0) = gc;
    c_8p_u.lap_matrix()(u, 0) = dgc * du_lap + d2gc * du_sq;
    for (int c = 0; c < 3; ++c) {
      c_8p_u.grad_matrix(static_cast<std::size_t>(c))(u, 0) = dgc * du_a[c];
      c_8p_u.grad_matrix(static_cast<std::size_t>(3 + c))(u, 0) = dgc * du_b[c];
    }

    // RBF 8-plane Jet `pair_rbf_8p_u`:
    const std::size_t ch_off = (spins[a] * spins[b] > 0.0) ? 0 : kNumRbfPerSpin;
    double* vp = pair_rbf_8p_u.val_matrix().row_ptr(u) + ch_off;
    double* lp = pair_rbf_8p_u.lap_matrix().row_ptr(u) + ch_off;
    for (std::size_t m = 0; m < kNumRbfPerSpin; ++m) {
      vp[m] = vals[m];
      lp[m] = d1[m] * du_lap + d2[m] * du_sq;
    }
    for (int c = 0; c < 3; ++c) {
      double* gap = pair_rbf_8p_u.grad_matrix(static_cast<std::size_t>(c)).row_ptr(u) + ch_off;
      double* gbp = pair_rbf_8p_u.grad_matrix(static_cast<std::size_t>(3 + c)).row_ptr(u) + ch_off;
      for (std::size_t m = 0; m < kNumRbfPerSpin; ++m) {
        gap[m] = d1[m] * du_a[c];
        gbp[m] = d1[m] * du_b[c];
      }
    }
  }
}

// =============================================================================
// Self-Anchored Cutoff-Weighted Sparse Attention (Primal, Jet, VJP)
// =============================================================================

void eval_sparse_attention_primal(core::ConstMatrixView Q,
                                  core::ConstMatrixView K,
                                  core::ConstMatrixView V,
                                  core::ConstMatrixView b_u,
                                  const SparseEEGraph& g,
                                  std::size_t H,
                                  std::size_t qk_dim,
                                  std::size_t v_dim,
                                  core::MatrixView<double> out,
                                  bool accum_out,
                                  double* alpha_self_h_n,
                                  double* alpha_edge_h_e,
                                  core::Arena& arena) noexcept {
  core::ArenaScope scope(arena);
  const std::size_t N = Q.rows();
  const std::size_t d_v = H * v_dim;
  if (!accum_out) {
    for (std::size_t i = 0; i < N; ++i) std::memset(out.row_ptr(i), 0, d_v * sizeof(double));
  }

  std::size_t max_deg = 0;
  for (std::size_t i = 0; i < N; ++i) {
    max_deg = std::max(max_deg, g.row_ptr[i + 1] - g.row_ptr[i]);
  }
  double* ell = arena.alloc<double>(1 + max_deg);

  for (std::size_t h = 0; h < H; ++h) {
    const std::size_t qh0 = h * qk_dim;
    const std::size_t vh0 = h * v_dim;
    for (std::size_t i = 0; i < N; ++i) {
      const double* qi = Q.row_ptr(i) + qh0;
      const std::size_t p0 = g.row_ptr[i];
      const std::size_t p1 = g.row_ptr[i + 1];
      const std::size_t deg = p1 - p0;

      // Self logit (`b_ii = 0`, `c_ii = 1`)
      const double* ki = K.row_ptr(i) + qh0;
      double l0 = 0.0;
      for (std::size_t m = 0; m < qk_dim; ++m) l0 += qi[m] * ki[m];
      ell[0] = l0;
      double max_l = l0;

      for (std::size_t loc = 0; loc < deg; ++loc) {
        const std::size_t p = p0 + loc;
        const std::size_t j = g.col_idx[p];
        const std::size_t u = g.edge_to_upair[p];
        const double* kj = K.row_ptr(j) + qh0;
        double lj = b_u(u, h);
        for (std::size_t m = 0; m < qk_dim; ++m) lj += qi[m] * kj[m];
        ell[1 + loc] = lj;
        if (lj > max_l) max_l = lj;
      }

      double w0 = std::exp(ell[0] - max_l);
      double sum_w = w0;
      ell[0] = w0;
      for (std::size_t loc = 0; loc < deg; ++loc) {
        const std::size_t p = p0 + loc;
        const std::size_t u = g.edge_to_upair[p];
        const double w = g.upair_c[u] * std::exp(ell[1 + loc] - max_l);
        ell[1 + loc] = w;
        sum_w += w;
      }
      const double inv_Z = 1.0 / sum_w;

      double* oi = out.row_ptr(i) + vh0;
      const double a0 = ell[0] * inv_Z;
      if (alpha_self_h_n) alpha_self_h_n[h * N + i] = a0;
      const double* vi = V.row_ptr(i) + vh0;
      for (std::size_t d = 0; d < v_dim; ++d) oi[d] += a0 * vi[d];

      for (std::size_t loc = 0; loc < deg; ++loc) {
        const std::size_t p = p0 + loc;
        const std::size_t j = g.col_idx[p];
        const double a = ell[1 + loc] * inv_Z;
        if (alpha_edge_h_e) alpha_edge_h_e[h * g.E + p] = a;
        const double* vj = V.row_ptr(j) + vh0;
        for (std::size_t d = 0; d < v_dim; ++d) oi[d] += a * vj[d];
      }
    }
  }
}

void eval_sparse_attention_vjp(core::ConstMatrixView Q,
                               core::ConstMatrixView K,
                               core::ConstMatrixView V,
                               const double* alpha_self_h_n,
                               const double* alpha_edge_h_e,
                               const SparseEEGraph& g,
                               core::ConstMatrixView dOut,
                               std::size_t H,
                               std::size_t qk_dim,
                               std::size_t v_dim,
                               core::MatrixView<double> dQ,
                               core::MatrixView<double> dK,
                               core::MatrixView<double> dV,
                               core::MatrixView<double> dB_dir,
                               core::Arena& arena) noexcept {
  core::ArenaScope scope(arena);
  const std::size_t N = Q.rows();
  std::size_t max_deg = 0;
  for (std::size_t i = 0; i < N; ++i) {
    max_deg = std::max(max_deg, g.row_ptr[i + 1] - g.row_ptr[i]);
  }
  double* da_nb = (max_deg > 0) ? arena.alloc<double>(max_deg) : nullptr;

  for (std::size_t h = 0; h < H; ++h) {
    const std::size_t qh0 = h * qk_dim;
    const std::size_t vh0 = h * v_dim;
    for (std::size_t i = 0; i < N; ++i) {
      const std::size_t p0 = g.row_ptr[i];
      const std::size_t p1 = g.row_ptr[i + 1];
      const std::size_t deg = p1 - p0;
      const double* doi = dOut.row_ptr(i) + vh0;

      const double a0 = alpha_self_h_n[h * N + i];
      const double* vi = V.row_ptr(i) + vh0;
      double* dvi = dV.row_ptr(i) + vh0;
      double da0 = 0.0;
      for (std::size_t d = 0; d < v_dim; ++d) {
        da0 += doi[d] * vi[d];
        dvi[d] += a0 * doi[d];
      }
      double mu = a0 * da0;

      for (std::size_t loc = 0; loc < deg; ++loc) {
        const std::size_t p = p0 + loc;
        const std::size_t j = g.col_idx[p];
        const double a = alpha_edge_h_e[h * g.E + p];
        const double* vj = V.row_ptr(j) + vh0;
        double* dvj = dV.row_ptr(j) + vh0;
        double da = 0.0;
        for (std::size_t d = 0; d < v_dim; ++d) {
          da += doi[d] * vj[d];
          dvj[d] += a * doi[d];
        }
        da_nb[loc] = da;
        mu += a * da;
      }

      const double* qi = Q.row_ptr(i) + qh0;
      double* dqi = dQ.row_ptr(i) + qh0;

      // Self edge (`b_ii == 0`, does NOT write to `dB_dir`)
      {
        const double dl0 = a0 * (da0 - mu);
        const double* ki = K.row_ptr(i) + qh0;
        double* dki = dK.row_ptr(i) + qh0;
        for (std::size_t m = 0; m < qk_dim; ++m) {
          dqi[m] += dl0 * ki[m];
          dki[m] += dl0 * qi[m];
        }
      }

      // Active neighbor directed edges
      for (std::size_t loc = 0; loc < deg; ++loc) {
        const std::size_t p = p0 + loc;
        const std::size_t j = g.col_idx[p];
        const double a = alpha_edge_h_e[h * g.E + p];
        const double dl = a * (da_nb[loc] - mu);
        dB_dir(p, h) += dl;
        const double* kj = K.row_ptr(j) + qh0;
        double* dkj = dK.row_ptr(j) + qh0;
        for (std::size_t m = 0; m < qk_dim; ++m) {
          dqi[m] += dl * kj[m];
          dkj[m] += dl * qi[m];
        }
      }
    }
  }
}

// Specialization 1 (§3.4): `attn_l0` 1-hop cutoff-sparse Forward-Laplacian (overwrites `out`).
void sparse_attn_l0_jet(core::jet::ConstJetView q_5p,
                        core::jet::ConstJetView k_5p,
                        core::jet::ConstJetView v_5p,
                        core::jet::ConstJetView b_8p_u,
                        core::jet::ConstJetView c_8p_u,
                        const SparseEEGraph& g,
                        std::size_t H,
                        std::size_t qk_dim,
                        std::size_t v_dim,
                        Sparse1HopJet& out,
                        core::Arena& arena) noexcept {
  core::ArenaScope scope(arena);
  const std::size_t N = g.N;
  out.set_zero();

  std::size_t max_deg = 0;
  for (std::size_t i = 0; i < N; ++i) {
    max_deg = std::max(max_deg, g.row_ptr[i + 1] - g.row_ptr[i]);
  }
  const std::size_t max_nb = 1 + max_deg;
  double* e_arr = arena.alloc<double>(max_nb);
  double* w_arr = arena.alloc<double>(max_nb);
  double* alpha_arr = arena.alloc<double>(max_nb);
  double* o_row = arena.alloc<double>(v_dim);
  double* L_N = arena.alloc<double>(v_dim);
  double* lap_sub = arena.alloc<double>(v_dim);
  double* do_self = arena.alloc<double>(3 * v_dim);

  for (std::size_t h = 0; h < H; ++h) {
    const std::size_t qh0 = h * qk_dim;
    const std::size_t vh0 = h * v_dim;

    for (std::size_t i = 0; i < N; ++i) {
      const std::size_t p0 = g.row_ptr[i];
      const std::size_t p1 = g.row_ptr[i + 1];
      const std::size_t deg = p1 - p0;
      const std::size_t n_nb = 1 + deg;

      const double* qix = q_5p.val_matrix().row_ptr(i) + qh0;
      const double* qil = q_5p.lap_matrix().row_ptr(i) + qh0;
      const double* qig[3] = {
          q_5p.grad_matrix(0).row_ptr(i) + qh0,
          q_5p.grad_matrix(1).row_ptr(i) + qh0,
          q_5p.grad_matrix(2).row_ptr(i) + qh0,
      };

      // 1. Logits, max-shift, cutoff-weighted probabilities, primal output
      double max_l = -1e300;
      for (std::size_t idx = 0; idx < n_nb; ++idx) {
        const std::size_t j = (idx == 0) ? i : g.col_idx[p0 + idx - 1];
        const double* kjx = k_5p.val_matrix().row_ptr(j) + qh0;
        double l = (idx == 0) ? 0.0 : b_8p_u.val_matrix()(g.edge_to_upair[p0 + idx - 1], h);
        for (std::size_t m = 0; m < qk_dim; ++m) l += qix[m] * kjx[m];
        e_arr[idx] = l;
        if (l > max_l) max_l = l;
      }

      double Z_i = 0.0;
      for (std::size_t idx = 0; idx < n_nb; ++idx) {
        const double ev = std::exp(e_arr[idx] - max_l);
        const double cij = (idx == 0) ? 1.0 : c_8p_u.val_matrix()(g.edge_to_upair[p0 + idx - 1], 0);
        e_arr[idx] = ev;
        w_arr[idx] = cij * ev;
        Z_i += w_arr[idx];
      }
      const double inv_Z = 1.0 / Z_i;
      std::memset(o_row, 0, v_dim * sizeof(double));
      for (std::size_t idx = 0; idx < n_nb; ++idx) {
        const double a = w_arr[idx] * inv_Z;
        alpha_arr[idx] = a;
        const std::size_t j = (idx == 0) ? i : g.col_idx[p0 + idx - 1];
        const double* vjx = v_5p.val_matrix().row_ptr(j) + vh0;
        for (std::size_t d = 0; d < v_dim; ++d) o_row[d] += a * vjx[d];
      }
      std::memcpy(out.val_row(i) + vh0, o_row, v_dim * sizeof(double));

      // 2. Singularity-free quotient-rule gradients & Laplacian
      double L_Z = 0.0;
      double g_Z_i[3] = {0.0, 0.0, 0.0};
      std::memset(L_N, 0, v_dim * sizeof(double));
      std::memset(lap_sub, 0, v_dim * sizeof(double));
      std::memset(do_self, 0, 3 * v_dim * sizeof(double));

      for (std::size_t idx = 0; idx < n_nb; ++idx) {
        const std::size_t j = (idx == 0) ? i : g.col_idx[p0 + idx - 1];
        const double* kjx = k_5p.val_matrix().row_ptr(j) + qh0;
        const double* kjl = k_5p.lap_matrix().row_ptr(j) + qh0;
        const double* vjx = v_5p.val_matrix().row_ptr(j) + vh0;
        const double* vjl = v_5p.lap_matrix().row_ptr(j) + vh0;
        const double* kjg[3] = {
            k_5p.grad_matrix(0).row_ptr(j) + qh0,
            k_5p.grad_matrix(1).row_ptr(j) + qh0,
            k_5p.grad_matrix(2).row_ptr(j) + qh0,
        };
        const double* vjg[3] = {
            v_5p.grad_matrix(0).row_ptr(j) + vh0,
            v_5p.grad_matrix(1).row_ptr(j) + vh0,
            v_5p.grad_matrix(2).row_ptr(j) + vh0,
        };

        if (idx == 0) {
          // Self edge j == i: c_ii = 1, b_ii = 0
          double lap_l = 0.0;
          for (std::size_t m = 0; m < qk_dim; ++m) lap_l += qil[m] * kjx[m] + qix[m] * kjl[m];
          double grad_l2 = 0.0;
          double dw_i[3];
          for (int gamma = 0; gamma < 3; ++gamma) {
            double dq = 0.0, dk = 0.0, cross = 0.0;
            for (std::size_t m = 0; m < qk_dim; ++m) {
              dq += qig[gamma][m] * kjx[m];
              dk += qix[m] * kjg[gamma][m];
              cross += qig[gamma][m] * kjg[gamma][m];
            }
            lap_l += 2.0 * cross;
            const double dl = dq + dk;
            grad_l2 += dl * dl;
            dw_i[gamma] = w_arr[0] * dl;

            const double gz = dw_i[gamma] * inv_Z;
            g_Z_i[gamma] += gz;
            double* ds_g = do_self + static_cast<std::size_t>(gamma) * v_dim;
            for (std::size_t d = 0; d < v_dim; ++d) {
              ds_g[d] += gz * (vjx[d] - o_row[d]) + alpha_arr[0] * vjg[gamma][d];
            }
          }
          const double lap_w = w_arr[0] * (lap_l + grad_l2);
          L_Z += lap_w * inv_Z;
          for (std::size_t d = 0; d < v_dim; ++d) {
            double dv_cross = 0.0;
            for (int gamma = 0; gamma < 3; ++gamma) dv_cross += dw_i[gamma] * vjg[gamma][d];
            L_N[d] += (lap_w * vjx[d] + 2.0 * dv_cross) * inv_Z + alpha_arr[0] * vjl[d];
          }
        } else {
          // Active neighbor edge p = (i -> j), u = edge_to_upair[p]
          const std::size_t p = p0 + idx - 1;
          const std::size_t u = g.edge_to_upair[p];
          const std::size_t pi_off = (i < j) ? 0 : 3;
          const std::size_t pj_off = (i < j) ? 3 : 0;

          double lap_l = b_8p_u.lap_matrix()(u, h);
          for (std::size_t m = 0; m < qk_dim; ++m) lap_l += qil[m] * kjx[m] + qix[m] * kjl[m];

          double grad_l2 = 0.0;
          double cross_cl = 0.0;
          double dw_j[3];
          for (int gamma = 0; gamma < 3; ++gamma) {
            const std::size_t gi_pl = pi_off + static_cast<std::size_t>(gamma);
            const std::size_t gj_pl = pj_off + static_cast<std::size_t>(gamma);
            const double dbi = b_8p_u.grad_matrix(gi_pl)(u, h);
            const double dbj = b_8p_u.grad_matrix(gj_pl)(u, h);
            const double dci = c_8p_u.grad_matrix(gi_pl)(u, 0);
            const double dcj = c_8p_u.grad_matrix(gj_pl)(u, 0);

            double dq = dbi, dk = dbj;
            for (std::size_t m = 0; m < qk_dim; ++m) {
              dq += qig[gamma][m] * kjx[m];
              dk += qix[m] * kjg[gamma][m];
            }
            grad_l2 += dq * dq + dk * dk;
            cross_cl += dci * dq + dcj * dk;

            const double dw_i_g = dci * e_arr[idx] + w_arr[idx] * dq;
            dw_j[gamma] = dcj * e_arr[idx] + w_arr[idx] * dk;

            // Self slot accumulation
            const double gz_i_part = dw_i_g * inv_Z;
            g_Z_i[gamma] += gz_i_part;
            double* ds_g = do_self + static_cast<std::size_t>(gamma) * v_dim;
            for (std::size_t d = 0; d < v_dim; ++d) {
              ds_g[d] += gz_i_part * (vjx[d] - o_row[d]);
            }

            // Neighbor slot `s = N + p` (`e = j`)
            const double gz_e = dw_j[gamma] * inv_Z;
            double* dst_e = out.jac_row(N + p, static_cast<std::size_t>(gamma)) + vh0;
            for (std::size_t d = 0; d < v_dim; ++d) {
              const double do_ed = gz_e * (vjx[d] - o_row[d]) + alpha_arr[idx] * vjg[gamma][d];
              dst_e[d] = do_ed;
              lap_sub[d] -= 2.0 * gz_e * do_ed;
            }
          }

          const double lap_w = c_8p_u.lap_matrix()(u, 0) * e_arr[idx] +
                               2.0 * e_arr[idx] * cross_cl +
                               w_arr[idx] * (lap_l + grad_l2);
          L_Z += lap_w * inv_Z;
          for (std::size_t d = 0; d < v_dim; ++d) {
            double dv_cross = 0.0;
            for (int gamma = 0; gamma < 3; ++gamma) dv_cross += dw_j[gamma] * vjg[gamma][d];
            L_N[d] += (lap_w * vjx[d] + 2.0 * dv_cross) * inv_Z + alpha_arr[idx] * vjl[d];
          }
        }
      }

      // Commit self-slot `s = i` and final quotient-rule Laplacian
      for (int gamma = 0; gamma < 3; ++gamma) {
        const double* ds_g = do_self + static_cast<std::size_t>(gamma) * v_dim;
        std::memcpy(out.jac_row(i, static_cast<std::size_t>(gamma)) + vh0, ds_g, v_dim * sizeof(double));
        for (std::size_t d = 0; d < v_dim; ++d) {
          lap_sub[d] -= 2.0 * g_Z_i[gamma] * ds_g[d];
        }
      }
      double* l_dst = out.lap_row(i) + vh0;
      for (std::size_t d = 0; d < v_dim; ++d) {
        l_dst[d] = L_N[d] - L_Z * o_row[d] + lap_sub[d];
      }
    }
  }
}

// Specialization 2 (§3.4): Factored `dense_step` 1-hop cutoff-sparse Forward-Laplacian
// (O(H (N + E)(d_qk^2 + d_qk d_v)), zero O(n_nb^2) loops, accumulates into `out`).
void sparse_dense_q_attn_jet_accum(const Sparse1HopJet& q_sp,
                                   core::jet::ConstJetView k_5p,
                                   core::jet::ConstJetView v_5p,
                                   core::jet::ConstJetView b_8p_u,
                                   core::jet::ConstJetView c_8p_u,
                                   const SparseEEGraph& g,
                                   std::size_t H,
                                   std::size_t qk_dim,
                                   std::size_t v_dim,
                                   Sparse1HopJet& out,
                                   core::Arena& arena) noexcept {
  core::ArenaScope scope(arena);
  const std::size_t N = g.N;

  std::size_t max_deg = 0;
  for (std::size_t i = 0; i < N; ++i) {
    max_deg = std::max(max_deg, g.row_ptr[i + 1] - g.row_ptr[i]);
  }
  const std::size_t max_nb = 1 + max_deg;

  double* e_arr = arena.alloc<double>(max_nb);
  double* w_arr = arena.alloc<double>(max_nb);
  double* alpha_arr = arena.alloc<double>(max_nb);
  double* b_kv = arena.alloc<double>(max_nb * 3);
  double* o_row = arena.alloc<double>(v_dim);
  double* k_bar = arena.alloc<double>(qk_dim);
  double* m_cov = arena.alloc<double>(qk_dim * v_dim);
  double* g_cov = arena.alloc<double>(qk_dim * qk_dim);
  double* L_N = arena.alloc<double>(v_dim);
  double* lap_sub = arena.alloc<double>(v_dim);
  double* do_tmp = arena.alloc<double>(v_dim);

  for (std::size_t h = 0; h < H; ++h) {
    const std::size_t qh0 = h * qk_dim;
    const std::size_t vh0 = h * v_dim;

    for (std::size_t i = 0; i < N; ++i) {
      const std::size_t p0 = g.row_ptr[i];
      const std::size_t p1 = g.row_ptr[i + 1];
      const std::size_t deg = p1 - p0;
      const std::size_t n_nb = 1 + deg;

      const double* qix = q_sp.val_row(i) + qh0;
      const double* qil = q_sp.lap_row(i) + qh0;

      // 1. Logits, max-shift, cutoff-weighted probabilities, primal output `o_i`
      double max_l = -1e300;
      for (std::size_t idx = 0; idx < n_nb; ++idx) {
        const std::size_t j = (idx == 0) ? i : g.col_idx[p0 + idx - 1];
        const double* kjx = k_5p.val_matrix().row_ptr(j) + qh0;
        double l = (idx == 0) ? 0.0 : b_8p_u.val_matrix()(g.edge_to_upair[p0 + idx - 1], h);
        for (std::size_t m = 0; m < qk_dim; ++m) l += qix[m] * kjx[m];
        e_arr[idx] = l;
        if (l > max_l) max_l = l;
      }

      double Z_i = 0.0;
      for (std::size_t idx = 0; idx < n_nb; ++idx) {
        const double ev = std::exp(e_arr[idx] - max_l);
        const double cij = (idx == 0) ? 1.0 : c_8p_u.val_matrix()(g.edge_to_upair[p0 + idx - 1], 0);
        e_arr[idx] = ev;
        w_arr[idx] = cij * ev;
        Z_i += w_arr[idx];
      }
      const double inv_Z = 1.0 / Z_i;

      std::memset(o_row, 0, v_dim * sizeof(double));
      std::memset(k_bar, 0, qk_dim * sizeof(double));
      for (std::size_t idx = 0; idx < n_nb; ++idx) {
        const double a = w_arr[idx] * inv_Z;
        alpha_arr[idx] = a;
        const std::size_t j = (idx == 0) ? i : g.col_idx[p0 + idx - 1];
        const double* kjx = k_5p.val_matrix().row_ptr(j) + qh0;
        const double* vjx = v_5p.val_matrix().row_ptr(j) + vh0;
        for (std::size_t d = 0; d < v_dim; ++d) o_row[d] += a * vjx[d];
        for (std::size_t m = 0; m < qk_dim; ++m) k_bar[m] += a * kjx[m];
      }
      double* out_v = out.val_row(i) + vh0;
      for (std::size_t d = 0; d < v_dim; ++d) out_v[d] += o_row[d];

      // 2. Local covariances `M_cov` [qk_dim, v_dim] and `G_cov` [qk_dim, qk_dim]
      std::memset(m_cov, 0, qk_dim * v_dim * sizeof(double));
      std::memset(g_cov, 0, qk_dim * qk_dim * sizeof(double));
      for (std::size_t idx = 0; idx < n_nb; ++idx) {
        const double a = alpha_arr[idx];
        const std::size_t j = (idx == 0) ? i : g.col_idx[p0 + idx - 1];
        const std::size_t slot = (idx == 0) ? i : (N + p0 + idx - 1);
        const double* kjx = k_5p.val_matrix().row_ptr(j) + qh0;
        const double* vjx = v_5p.val_matrix().row_ptr(j) + vh0;
        for (std::size_t m = 0; m < qk_dim; ++m) {
          const double dk = a * (kjx[m] - k_bar[m]);
          double* mc_m = m_cov + m * v_dim;
          for (std::size_t d = 0; d < v_dim; ++d) mc_m[d] += dk * (vjx[d] - o_row[d]);
        }
        for (std::size_t gamma = 0; gamma < 3; ++gamma) {
          const double* dqe = q_sp.jac_row(slot, gamma) + qh0;
          for (std::size_t m = 0; m < qk_dim; ++m) {
            const double qm = dqe[m];
            double* gc_m = g_cov + m * qk_dim;
            for (std::size_t n = 0; n < qk_dim; ++n) gc_m[n] += qm * dqe[n];
          }
        }
      }

      // 3. Per-neighbor local kv-bias terms `b_kv[idx, gamma]`
      for (std::size_t idx = 0; idx < n_nb; ++idx) {
        const std::size_t j = (idx == 0) ? i : g.col_idx[p0 + idx - 1];
        const std::size_t pj_off = (idx == 0) ? 0 : ((i < j) ? 3 : 0);
        const std::size_t u = (idx == 0) ? 0 : g.edge_to_upair[p0 + idx - 1];
        for (int gamma = 0; gamma < 3; ++gamma) {
          const double* kjg = k_5p.grad_matrix(static_cast<std::size_t>(gamma)).row_ptr(j) + qh0;
          double val = (idx == 0)
                           ? 0.0
                           : b_8p_u.grad_matrix(pj_off + static_cast<std::size_t>(gamma))(u, h);
          for (std::size_t m = 0; m < qk_dim; ++m) val += qix[m] * kjg[m];
          b_kv[idx * 3 + static_cast<std::size_t>(gamma)] = val;
        }
      }

      std::memset(lap_sub, 0, v_dim * sizeof(double));

      // 4. Neighbor slots (`idx = 1..n_nb-1`, `slot = N + p`, `e = j`)
      for (std::size_t idx = 1; idx < n_nb; ++idx) {
        const std::size_t p = p0 + idx - 1;
        const std::size_t j = g.col_idx[p];
        const std::size_t u = g.edge_to_upair[p];
        const std::size_t pj_off = (i < j) ? 3 : 0;
        const std::size_t slot = N + p;
        const double* vjx = v_5p.val_matrix().row_ptr(j) + vh0;

        for (int gamma = 0; gamma < 3; ++gamma) {
          const double dcj = c_8p_u.grad_matrix(pj_off + static_cast<std::size_t>(gamma))(u, 0);
          const double r_loc =
              dcj * e_arr[idx] * inv_Z + alpha_arr[idx] * b_kv[idx * 3 + static_cast<std::size_t>(gamma)];
          const double* dqe = q_sp.jac_row(slot, static_cast<std::size_t>(gamma)) + qh0;
          const double* vjg = v_5p.grad_matrix(static_cast<std::size_t>(gamma)).row_ptr(j) + vh0;

          double g_Z_e = r_loc;
          for (std::size_t m = 0; m < qk_dim; ++m) g_Z_e += dqe[m] * k_bar[m];

          double* dst_e = out.jac_row(slot, static_cast<std::size_t>(gamma)) + vh0;
          for (std::size_t d = 0; d < v_dim; ++d) {
            double qM = 0.0;
            for (std::size_t m = 0; m < qk_dim; ++m) qM += dqe[m] * m_cov[m * v_dim + d];
            const double do_ed = qM + r_loc * (vjx[d] - o_row[d]) + alpha_arr[idx] * vjg[d];
            dst_e[d] += do_ed;
            lap_sub[d] -= 2.0 * g_Z_e * do_ed;
          }
        }
      }

      // 5. Self-slot (`slot = i`, `e = i`)
      {
        const double* vix = v_5p.val_matrix().row_ptr(i) + vh0;
        for (int gamma = 0; gamma < 3; ++gamma) {
          const double* dqi = q_sp.jac_row(i, static_cast<std::size_t>(gamma)) + qh0;
          const double* vig = v_5p.grad_matrix(static_cast<std::size_t>(gamma)).row_ptr(i) + vh0;
          const double rho_self = alpha_arr[0] * b_kv[static_cast<std::size_t>(gamma)];

          double g_Z_i = rho_self;
          for (std::size_t m = 0; m < qk_dim; ++m) g_Z_i += dqi[m] * k_bar[m];

          for (std::size_t d = 0; d < v_dim; ++d) {
            double qM = 0.0;
            for (std::size_t m = 0; m < qk_dim; ++m) qM += dqi[m] * m_cov[m * v_dim + d];
            do_tmp[d] = qM + rho_self * (vix[d] - o_row[d]) + alpha_arr[0] * vig[d];
          }

          for (std::size_t idx = 1; idx < n_nb; ++idx) {
            const std::size_t p = p0 + idx - 1;
            const std::size_t j = g.col_idx[p];
            const std::size_t u = g.edge_to_upair[p];
            const std::size_t pi_off = (i < j) ? 0 : 3;
            const double dci = c_8p_u.grad_matrix(pi_off + static_cast<std::size_t>(gamma))(u, 0);
            const double dbi = b_8p_u.grad_matrix(pi_off + static_cast<std::size_t>(gamma))(u, h);
            const double rho_j = dci * e_arr[idx] * inv_Z + alpha_arr[idx] * dbi;
            g_Z_i += rho_j;
            const double* vjx = v_5p.val_matrix().row_ptr(j) + vh0;
            for (std::size_t d = 0; d < v_dim; ++d) {
              do_tmp[d] += rho_j * (vjx[d] - o_row[d]);
            }
          }

          double* dst_i = out.jac_row(i, static_cast<std::size_t>(gamma)) + vh0;
          for (std::size_t d = 0; d < v_dim; ++d) {
            dst_i[d] += do_tmp[d];
            lap_sub[d] -= 2.0 * g_Z_i * do_tmp[d];
          }
        }
      }

      // 6. Exact `L_Z`, `L_N` and Laplacian update
      double L_Z = 0.0;
      std::memset(L_N, 0, v_dim * sizeof(double));
      for (std::size_t idx = 0; idx < n_nb; ++idx) {
        const std::size_t j = (idx == 0) ? i : g.col_idx[p0 + idx - 1];
        const std::size_t slot_j = (idx == 0) ? i : (N + p0 + idx - 1);
        const double* kjx = k_5p.val_matrix().row_ptr(j) + qh0;
        const double* kjl = k_5p.lap_matrix().row_ptr(j) + qh0;
        const double* vjx = v_5p.val_matrix().row_ptr(j) + vh0;
        const double* vjl = v_5p.lap_matrix().row_ptr(j) + vh0;

        double kGk = 0.0;
        double lap_l = (idx == 0) ? 0.0 : b_8p_u.lap_matrix()(g.edge_to_upair[p0 + idx - 1], h);
        for (std::size_t m = 0; m < qk_dim; ++m) {
          lap_l += qil[m] * kjx[m] + qix[m] * kjl[m];
          double gm = 0.0;
          for (std::size_t n = 0; n < qk_dim; ++n) gm += g_cov[m * qk_dim + n] * kjx[n];
          kGk += kjx[m] * gm;
        }

        double grad_l2 = kGk;
        double dw_j[3];
        if (idx == 0) {
          for (int gamma = 0; gamma < 3; ++gamma) {
            const double* dq_j = q_sp.jac_row(i, static_cast<std::size_t>(gamma)) + qh0;
            const double* kjg = k_5p.grad_matrix(static_cast<std::size_t>(gamma)).row_ptr(i) + qh0;
            double dqj_k = 0.0, cross_qk = 0.0;
            for (std::size_t m = 0; m < qk_dim; ++m) {
              dqj_k += dq_j[m] * kjx[m];
              cross_qk += dq_j[m] * kjg[m];
            }
            lap_l += 2.0 * cross_qk;
            const double bkv = b_kv[static_cast<std::size_t>(gamma)];
            grad_l2 += bkv * bkv + 2.0 * dqj_k * bkv;
            dw_j[gamma] = w_arr[0] * (dqj_k + bkv);
          }
          const double lap_w = w_arr[0] * (lap_l + grad_l2);
          L_Z += lap_w * inv_Z;
          for (std::size_t d = 0; d < v_dim; ++d) {
            double dv_cross = 0.0;
            for (int gamma = 0; gamma < 3; ++gamma) {
              dv_cross += dw_j[gamma] * v_5p.grad_matrix(static_cast<std::size_t>(gamma))(i, vh0 + d);
            }
            L_N[d] += (lap_w * vjx[d] + 2.0 * dv_cross) * inv_Z + alpha_arr[0] * vjl[d];
          }
        } else {
          const std::size_t p = p0 + idx - 1;
          const std::size_t u = g.edge_to_upair[p];
          const std::size_t pi_off = (i < j) ? 0 : 3;
          const std::size_t pj_off = (i < j) ? 3 : 0;

          double cross_cl = 0.0;
          for (int gamma = 0; gamma < 3; ++gamma) {
            const double* dq_i = q_sp.jac_row(i, static_cast<std::size_t>(gamma)) + qh0;
            const double* dq_j = q_sp.jac_row(slot_j, static_cast<std::size_t>(gamma)) + qh0;
            const double* kjg = k_5p.grad_matrix(static_cast<std::size_t>(gamma)).row_ptr(j) + qh0;
            double dqi_k = 0.0, dqj_k = 0.0, cross_qk = 0.0;
            for (std::size_t m = 0; m < qk_dim; ++m) {
              dqi_k += dq_i[m] * kjx[m];
              dqj_k += dq_j[m] * kjx[m];
              cross_qk += dq_j[m] * kjg[m];
            }
            lap_l += 2.0 * cross_qk;

            const double bkv = b_kv[idx * 3 + static_cast<std::size_t>(gamma)];
            const double dbi = b_8p_u.grad_matrix(pi_off + static_cast<std::size_t>(gamma))(u, h);
            const double dci = c_8p_u.grad_matrix(pi_off + static_cast<std::size_t>(gamma))(u, 0);
            const double dcj = c_8p_u.grad_matrix(pj_off + static_cast<std::size_t>(gamma))(u, 0);

            grad_l2 += bkv * bkv + 2.0 * dqj_k * bkv + dbi * dbi + 2.0 * dqi_k * dbi;
            const double dl_i = dqi_k + dbi;
            const double dl_j = dqj_k + bkv;
            cross_cl += dci * dl_i + dcj * dl_j;
            dw_j[gamma] = dcj * e_arr[idx] + w_arr[idx] * dl_j;
          }
          const double lap_w = c_8p_u.lap_matrix()(u, 0) * e_arr[idx] +
                               2.0 * e_arr[idx] * cross_cl +
                               w_arr[idx] * (lap_l + grad_l2);
          L_Z += lap_w * inv_Z;
          for (std::size_t d = 0; d < v_dim; ++d) {
            double dv_cross = 0.0;
            for (int gamma = 0; gamma < 3; ++gamma) {
              dv_cross += dw_j[gamma] * v_5p.grad_matrix(static_cast<std::size_t>(gamma))(j, vh0 + d);
            }
            L_N[d] += (lap_w * vjx[d] + 2.0 * dv_cross) * inv_Z + alpha_arr[idx] * vjl[d];
          }
        }
      }

      double* l_dst = out.lap_row(i) + vh0;
      for (std::size_t d = 0; d < v_dim; ++d) {
        l_dst[d] += L_N[d] - L_Z * o_row[d] + lap_sub[d];
      }
    }
  }
}

// =============================================================================
// Single-Electron Woodbury Low-Rank State (`FirNodusFormerSingleElectronState`)
// =============================================================================

struct FirNodusFormerSingleElectronState final : public SingleElectronState {
  std::vector<PsiVal> current_states_psi;

  // 1e cached projections (ONLY row `iota` changes on move of electron `iota`)
  core::Tensor<double> q_g_l0;                 // [N, d_qk] (pre-scaled by 1/sqrt(qk_dim))
  core::Tensor<double> k_l0;                   // [N, d_qk]
  core::Tensor<double> v_l0;                   // [N, d_a]
  std::vector<core::Tensor<double>> q_g_da;    // [n_dense][N, d_qk] (unscaled g @ q_w)
  std::vector<core::Tensor<double>> k_da;      // [n_dense][N, d_qk]
  std::vector<core::Tensor<double>> v_da;      // [n_dense][N, d_a]
  std::vector<core::Tensor<double>> ga_dm;     // [n_dense][N, d_a] (g @ w_ga + b_a)
  core::Tensor<double> env_lr;                 // [N, k_tot * R]
  core::Tensor<double> a1e;                    // [k_tot, N, N]
  core::Tensor<double> nj_u;                   // [N, d_u] (if nj.enabled)
  core::Tensor<double> reg_qg;                 // [N, D_reg] (if reg.enabled)
  core::Tensor<double> reg_vg;                 // [N, D_reg] (if reg.enabled)

  // 1-hop cached state (ONLY rows `i in U` change)
  core::Tensor<double> a_final;                // [N, d_a]
  core::Tensor<double> plr;                    // [k_tot, N, R]
  std::vector<std::vector<std::size_t>> ee_nbrs;
  std::vector<std::vector<std::size_t>> jas_nbrs;

  // Slater determinant cache
  core::Tensor<double> A_full;                 // [k_tot, N, N]
  core::Tensor<double> A_inv;                  // [k_tot, N, N]
  std::vector<double> signs_k;                 // [k_tot]
  std::vector<double> logdets_k;               // [k_tot]
  std::size_t accept_count = 0;

  // Jastrow cache
  double j_simple_ee = 0.0;
  double j_neural_total = 0.0;
  double j_reg_total = 0.0;

  // Register Jastrow incremental cache (if reg.enabled)
  std::size_t spin_counts[2]{0, 0};
  std::vector<double> reg_s;      // [N * N_reg]
  std::vector<double> reg_v;      // [N * D_reg]
  std::vector<double> reg_m_ref;  // [2 * N_reg]
  std::vector<double> reg_w_ref;  // [N * N_reg]
  std::vector<double> reg_z_ref;  // [N * D_reg]
  std::vector<double> reg_Z_ref;  // [2 * N_reg]
  std::vector<double> reg_N_ref;  // [2 * D_reg]

  // Stale-state guard (matches PR #23 NodusFormer hardening): owning wavefunction and its
  // `state_version_` at `init_single_electron`. A mismatch means `set_params` / `set_spins` /
  // `set_state_scale` ran since (cached projections, Slater inverses, Jastrow sums are stale).
  const FirNodusFormerWavefunction* owner = nullptr;
  std::uint64_t wf_state_version = 0;
};

inline bool fir_se_state_is_current(const FirNodusFormerSingleElectronState& st,
                                    const FirNodusFormerWavefunction* wf,
                                    std::uint64_t wf_version) noexcept {
  return st.owner == wf && st.wf_state_version == wf_version;
}

// Helper: combine K determinants per state via signed logsumexp + Jastrow + state_scale.
inline void combine_states_logsumexp(const double* signs_k,
                                     const double* logdets_k,
                                     std::size_t num_states,
                                     std::size_t K,
                                     double j_total,
                                     const std::vector<double>& state_scale,
                                     PsiVal* states_out) noexcept {
  for (std::size_t s = 0; s < num_states; ++s) {
    const std::size_t k0 = s * K;
    double max_ld = -std::numeric_limits<double>::infinity();
    for (std::size_t k = 0; k < K; ++k) {
      if (signs_k[k0 + k] == 0.0) continue;  // zero dets carry no weight (matches GPU)
      if (logdets_k[k0 + k] > max_ld) max_ld = logdets_k[k0 + k];
    }
    double sum = 0.0;
    if (std::isfinite(max_ld)) {
      for (std::size_t k = 0; k < K; ++k) {
        if (signs_k[k0 + k] == 0.0) continue;
        sum += signs_k[k0 + k] * std::exp(logdets_k[k0 + k] - max_ld);
      }
    }
    if (!std::isfinite(sum)) sum = 0.0;  // NaN/inf guard -> zero-psi convention below
    const double sign = (sum > 0.0) ? 1.0 : ((sum < 0.0) ? -1.0 : 0.0);
    double log_out = (sum == 0.0) ? -std::numeric_limits<double>::infinity()
                                  : (std::log(std::abs(sum)) + max_ld);
    log_out += j_total;
    if (s < state_scale.size()) log_out += state_scale[s];
    states_out[s] = PsiVal{sign, log_out, false};
  }
}

// Helper: evaluate analytic `simple_ee` Jastrow directly from `R_ne3` without full `RawCoordFeatures`.
inline double eval_simple_ee_direct(const JastrowSpec& spec,
                                    const double* theta,
                                    core::ConstMatrixView R_ne3) noexcept {
  if (spec.kind != JastrowKind::kSimpleEE || spec.nelec < 2) return 0.0;
  constexpr double kCuspPar3D = 0.25;
  constexpr double kCuspAnti3D = 0.50;
  const double a_anti = std::abs(theta[spec.off_ee_anti]);
  const double a_par = std::abs(theta[spec.off_ee_par]);
  const double num_par = -kCuspPar3D * a_par * a_par;
  const double num_anti = -kCuspAnti3D * a_anti * a_anti;
  double j_sum = 0.0;
  for (std::size_t i = 0; i < spec.nelec; ++i) {
    const bool i_up = (i < spec.n_alpha);
    const double ix = R_ne3(i, 0), iy = R_ne3(i, 1), iz = R_ne3(i, 2);
    for (std::size_t j = i + 1; j < spec.nelec; ++j) {
      const double vx = R_ne3(j, 0) - ix;
      const double vy = R_ne3(j, 1) - iy;
      const double vz = R_ne3(j, 2) - iz;
      const double r = std::sqrt(vx * vx + vy * vy + vz * vz);
      if ((j < spec.n_alpha) == i_up) {
        j_sum += num_par / (a_par + r);
      } else {
        j_sum += num_anti / (a_anti + r);
      }
    }
  }
  return j_sum;
}

// Helper: evaluate `simple_ee` VJP directly from `R_ne3`.
inline void eval_simple_ee_vjp_direct(const JastrowSpec& spec,
                                      const double* theta,
                                      core::ConstMatrixView R_ne3,
                                      double d_log_abs,
                                      double* dtheta,
                                      KfacBlockAccumulator* kfac_acc) noexcept {
  if (spec.kind != JastrowKind::kSimpleEE || spec.nelec < 2) return;
  constexpr double kCuspPar3D = 0.25;
  constexpr double kCuspAnti3D = 0.50;
  auto sgn_abs = [](double x) noexcept -> double {
    return (x > 0.0) ? 1.0 : ((x < 0.0) ? -1.0 : 0.0);
  };
  const double raw_anti = theta[spec.off_ee_anti];
  const double raw_par = theta[spec.off_ee_par];
  const double a_anti = std::abs(raw_anti);
  const double a_par = std::abs(raw_par);
  const double s_anti = sgn_abs(raw_anti);
  const double s_par = sgn_abs(raw_par);

  double dj_anti = 0.0;
  double dj_par = 0.0;
  for (std::size_t i = 0; i < spec.nelec; ++i) {
    const bool i_up = (i < spec.n_alpha);
    const double ix = R_ne3(i, 0), iy = R_ne3(i, 1), iz = R_ne3(i, 2);
    for (std::size_t j = i + 1; j < spec.nelec; ++j) {
      const double vx = R_ne3(j, 0) - ix;
      const double vy = R_ne3(j, 1) - iy;
      const double vz = R_ne3(j, 2) - iz;
      const double r = std::sqrt(vx * vx + vy * vy + vz * vz);
      if ((j < spec.n_alpha) == i_up) {
        const double inv = 1.0 / (a_par + r);
        dj_par += -kCuspPar3D * s_par * a_par * (a_par + 2.0 * r) * inv * inv;
      } else {
        const double inv = 1.0 / (a_anti + r);
        dj_anti += -kCuspAnti3D * s_anti * a_anti * (a_anti + 2.0 * r) * inv * inv;
      }
    }
  }
  if (dtheta != nullptr) {
    dtheta[spec.off_ee_anti] += d_log_abs * dj_anti;
    dtheta[spec.off_ee_par] += d_log_abs * dj_par;
  }
  if (kfac_acc != nullptr) {
    kfac_acc->accumulate_diagonal(spec.block_idx_ee_anti, &dj_anti, nullptr, 1);
    kfac_acc->accumulate_diagonal(spec.block_idx_ee_par, &dj_par, nullptr, 1);
  }
}

// Helper: sparse 1e input features + sparse `layers/embed` (primal, O(N_e k_en d_g)).
void eval_1e_embed_sparse_primal(const FeatureLayerSpec& feat_spec,
                                 const std::vector<double>& spins,
                                 core::ConstMatrixView R_ne3,
                                 core::ConstMatrixView atoms_na3,
                                 double en_cutoff,
                                 const double* W_emb,
                                 std::size_t d_g,
                                 core::MatrixView<double> g0_out,
                                 core::MatrixView<double>* feat_dense_opt = nullptr) noexcept {
  const std::size_t N = R_ne3.rows();
  const std::size_t na = atoms_na3.rows();
  const bool zora = feat_spec.cfg.zora_features;
  const bool rescale = feat_spec.cfg.rescale_inputs;
  const std::size_t d_atom = zora ? 8 : 4;
  const std::size_t d1_in = feat_spec.d1_in;
  const bool use_cut = (en_cutoff > 0.0);

  if (feat_dense_opt != nullptr) feat_dense_opt->set_zero();

  const double* w_spin = W_emb + d1_in * d_g;
  double f_im[8];
  for (std::size_t i = 0; i < N; ++i) {
    const double si = spins[i];
    double* gr = g0_out.row_ptr(i);
    for (std::size_t c = 0; c < d_g; ++c) gr[c] = si * w_spin[c];
    if (feat_dense_opt != nullptr) (*feat_dense_opt)(i, d1_in) = si;

    const double rx = R_ne3(i, 0), ry = R_ne3(i, 1), rz = R_ne3(i, 2);
    for (std::size_t m = 0; m < na; ++m) {
      const double v[3] = {rx - atoms_na3(m, 0), ry - atoms_na3(m, 1), rz - atoms_na3(m, 2)};
      const double u = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
      double w_cut = 1.0, dw = 0.0, d2w = 0.0;
      if (use_cut && !eval_p4_cutoff_u(u, en_cutoff, w_cut, dw, d2w)) continue;
      const double r = std::sqrt(u);
      const double z_sc = (m < feat_spec.z_scale.size()) ? feat_spec.z_scale[m] : 1.0;
      eval_atom_1e_raw_primal(v, r, rescale, zora, z_sc, f_im);
      if (use_cut) {
        for (std::size_t a = 0; a < d_atom; ++a) f_im[a] *= w_cut;
      }
      if (feat_dense_opt != nullptr) {
        std::memcpy(feat_dense_opt->row_ptr(i) + m * d_atom, f_im, d_atom * sizeof(double));
      }
      const double* W_m = W_emb + (m * d_atom) * d_g;
      for (std::size_t a = 0; a < d_atom; ++a) {
        const double fa = f_im[a];
        const double* wa = W_m + a * d_g;
        for (std::size_t c = 0; c < d_g; ++c) gr[c] += fa * wa[c];
      }
    }
  }
}

// Helper: sparse 1e input features + sparse `layers/embed` (5-plane Jet, O(N_e k_en d_g)).
void eval_1e_embed_sparse_5plane(const FeatureLayerSpec& feat_spec,
                                 const std::vector<double>& spins,
                                 core::ConstMatrixView R_ne3,
                                 core::ConstMatrixView atoms_na3,
                                 double en_cutoff,
                                 const double* metric_chol_LT,
                                 const double* W_emb,
                                 std::size_t d_g,
                                 core::jet::JetView<double> g0_5p_out) noexcept {
  const std::size_t N = R_ne3.rows();
  const std::size_t na = atoms_na3.rows();
  const bool zora = feat_spec.cfg.zora_features;
  const bool rescale = feat_spec.cfg.rescale_inputs;
  const std::size_t d_atom = zora ? 8 : 4;
  const std::size_t d1_in = feat_spec.d1_in;
  const bool use_cut = (en_cutoff > 0.0);

  g0_5p_out.set_zero();
  const double* w_spin = W_emb + d1_in * d_g;

  double f_val[8], f_grad[3][8], f_lap[8];
  for (std::size_t i = 0; i < N; ++i) {
    const double si = spins[i];
    double* gv = g0_5p_out.val_matrix().row_ptr(i);
    double* gl = g0_5p_out.lap_matrix().row_ptr(i);
    double* gg[3] = {
        g0_5p_out.grad_matrix(0).row_ptr(i),
        g0_5p_out.grad_matrix(1).row_ptr(i),
        g0_5p_out.grad_matrix(2).row_ptr(i),
    };
    for (std::size_t c = 0; c < d_g; ++c) gv[c] = si * w_spin[c];

    const double* Li = metric_chol_LT ? (metric_chol_LT + 9 * i) : nullptr;
    const double rx = R_ne3(i, 0), ry = R_ne3(i, 1), rz = R_ne3(i, 2);

    for (std::size_t m = 0; m < na; ++m) {
      const double v[3] = {rx - atoms_na3(m, 0), ry - atoms_na3(m, 1), rz - atoms_na3(m, 2)};
      const double u = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
      double wc = 1.0, dw_du = 0.0, d2w_du2 = 0.0;
      if (use_cut && !eval_p4_cutoff_u(u, en_cutoff, wc, dw_du, d2w_du2)) continue;

      const double z_sc = (m < feat_spec.z_scale.size()) ? feat_spec.z_scale[m] : 1.0;
      eval_atom_1e_raw_5plane(v, u, Li, rescale, zora, z_sc, f_val, f_grad, f_lap);

      if (use_cut) {
        double w_val = 1.0, w_grad[3] = {0.0, 0.0, 0.0}, w_lap = 0.0;
        eval_1e_cutoff_5plane(v, u, wc, dw_du, d2w_du2, Li, w_val, w_grad, w_lap);
        for (std::size_t a = 0; a < d_atom; ++a) {
          const double fv = f_val[a];
          const double fl = f_lap[a];
          const double fg0 = f_grad[0][a], fg1 = f_grad[1][a], fg2 = f_grad[2][a];
          f_val[a] = w_val * fv;
          f_grad[0][a] = w_grad[0] * fv + w_val * fg0;
          f_grad[1][a] = w_grad[1] * fv + w_val * fg1;
          f_grad[2][a] = w_grad[2] * fv + w_val * fg2;
          f_lap[a] = w_lap * fv + w_val * fl +
                     2.0 * (w_grad[0] * fg0 + w_grad[1] * fg1 + w_grad[2] * fg2);
        }
      }

      const double* W_m = W_emb + (m * d_atom) * d_g;
      for (std::size_t a = 0; a < d_atom; ++a) {
        const double* wa = W_m + a * d_g;
        const double fv = f_val[a], fl = f_lap[a];
        const double fg0 = f_grad[0][a], fg1 = f_grad[1][a], fg2 = f_grad[2][a];
        for (std::size_t c = 0; c < d_g; ++c) {
          const double wac = wa[c];
          gv[c] += fv * wac;
          gg[0][c] += fg0 * wac;
          gg[1][c] += fg1 * wac;
          gg[2][c] += fg2 * wac;
          gl[c] += fl * wac;
        }
      }
    }
  }
}

// Helper: evaluate 2-layer SiLU MLP + `reg_scale` for Register Jastrow primal.
inline double eval_reg_mlp_primal(const FirNodusFormerWavefunction::RegisterJastrowRef& reg,
                                  const double* theta,
                                  const double* V_pool_flat,
                                  double* h_pre_out,
                                  double* h_act_out,
                                  double* y_reg_out,
                                  core::Arena& arena) noexcept {
  core::ArenaScope scope(arena);
  const std::size_t D_pool = 2 * reg.num_registers * reg.register_dim;
  const std::size_t d_mlp = reg.mlp_dim;
  double* h_pre = h_pre_out ? h_pre_out : arena.alloc<double>(d_mlp);
  double* h_act = h_act_out ? h_act_out : arena.alloc<double>(d_mlp);

  core::linalg::gemv(core::linalg::Transpose::kTrans, D_pool, d_mlp, 1.0,
                     theta + reg.mlp_w1.off_w, d_mlp, V_pool_flat, 0.0, h_pre);
  const double* b1 = theta + reg.mlp_w1.off_b;
  for (std::size_t c = 0; c < d_mlp; ++c) {
    h_pre[c] += b1[c];
    h_act[c] = eval_silu(h_pre[c]);
  }
  const double* w2 = theta + reg.mlp_w2.off_w;
  double y_reg = 0.0;
  for (std::size_t c = 0; c < d_mlp; ++c) y_reg += h_act[c] * w2[c];
  if (y_reg_out) *y_reg_out = y_reg;
  return theta[reg.reg_scale.off] * y_reg;
}

}  // namespace

// =============================================================================
// Constructor: Exact Parameter Tree & KFAC Block Metadata (Spec §7.2)
// =============================================================================

FirNodusFormerWavefunction::FirNodusFormerWavefunction(SystemSpec sys,
                                                       FirNodusFormerConfig cfg,
                                                       std::uint64_t init_seed)
    : sys_(std::move(sys)), cfg_(std::move(cfg)) {
  if (sys_.num_electrons() == 0) {
    throw std::invalid_argument("FirNodusFormerWavefunction: System has zero electrons");
  }
  if (sys_.ndim != 3) {
    throw std::invalid_argument("FirNodusFormerWavefunction: Only ndim == 3 is supported");
  }
  if (sys_.pbc.enabled) {
    throw std::invalid_argument("FirNodusFormerWavefunction: PBC (lattice) is not supported");
  }
  if (cfg_.feature_layer.kind != FeatureLayerKind::kStandard) {
    throw std::invalid_argument("FirNodusFormerWavefunction: Only kStandard OBC features are supported");
  }
  if (cfg_.determinants < 1) {
    throw std::invalid_argument("FirNodusFormerWavefunction: determinants must be >= 1");
  }
  if (cfg_.num_layers < 1 || cfg_.embed_dim < 1 || cfg_.num_heads < 1 ||
      cfg_.heads_dim < 1 || cfg_.qk_dim < 1) {
    throw std::invalid_argument("FirNodusFormerWavefunction: layer/head dimensions must be >= 1");
  }
  for (std::size_t h : cfg_.mlp_hidden_dims) {
    if (h < 1) {
      throw std::invalid_argument("FirNodusFormerWavefunction: mlp_hidden_dims entries must be >= 1");
    }
  }
  if (cfg_.lowrank_rank < 1) {
    throw std::invalid_argument("FirNodusFormerWavefunction: lowrank_rank must be >= 1");
  }
  if (!std::isfinite(cfg_.pair_jastrow_scale) ||
      !(cfg_.pair_jastrow_r0 > 0.0) || !std::isfinite(cfg_.pair_jastrow_r0)) {
    throw std::invalid_argument("FirNodusFormerWavefunction: invalid pair_jastrow_scale/r0");
  }
  if (cfg_.use_neural_pair_jastrow &&
      (cfg_.pair_jastrow_ctx_dim < 1 || cfg_.pair_jastrow_hidden_dim < 1)) {
    throw std::invalid_argument("FirNodusFormerWavefunction: pair_jastrow dims must be >= 1");
  }
  if (!(cfg_.ee_cutoff > 0.0) || !std::isfinite(cfg_.ee_cutoff)) {
    throw std::invalid_argument("FirNodusFormerWavefunction: ee_cutoff must be > 0 and finite");
  }
  if (!std::isfinite(cfg_.en_cutoff) || !std::isfinite(cfg_.envelope_cutoff) ||
      !std::isfinite(cfg_.jastrow_cutoff)) {
    throw std::invalid_argument("FirNodusFormerWavefunction: cutoffs must be finite");
  }
  if (cfg_.use_register_jastrow &&
      (cfg_.num_registers < 1 || cfg_.register_dim < 1 || cfg_.register_mlp_dim < 1)) {
    throw std::invalid_argument("FirNodusFormerWavefunction: register_jastrow dims must be >= 1");
  }
  if (cfg_.jastrow == JastrowKind::kSpatialEE) {
    throw std::invalid_argument("FirNodusFormerWavefunction: spatial_ee Jastrow is not supported");
  }
  if (EnvelopeSpec::stage_for(cfg_.envelope.kind) != EnvelopeApplyStage::kPreDeterminant ||
      cfg_.envelope.kind == EnvelopeKind::kPbcMultiwave) {
    throw std::invalid_argument("FirNodusFormerWavefunction: requires OBC PRE_DETERMINANT envelope");
  }

  atoms_tensor_ = sys_.atom_coords_tensor();
  spins_ = sys_.canonical_spins();
  num_states_ = (cfg_.states > 0) ? cfg_.states : 1;

  const std::size_t ne = sys_.num_electrons();
  const std::size_t k_tot = cfg_.determinants * num_states_;
  const std::size_t R = cfg_.lowrank_rank;
  const std::size_t d_g = cfg_.embed_dim;
  const std::size_t d_a = cfg_.num_heads * cfg_.heads_dim;
  const std::size_t d_qk = cfg_.num_heads * cfg_.qk_dim;

  lay_.num_states = num_states_;
  lay_.k_tot = k_tot;
  lay_.many_body_dim = d_a;
  lay_.feat_spec = FeatureLayerSpec::from_system(sys_, cfg_.feature_layer);
  lay_.effective_jastrow_cutoff = (cfg_.jastrow_cutoff > 0.0) ? cfg_.jastrow_cutoff : cfg_.ee_cutoff;
  lay_.share_ee_jastrow_graph =
      (cfg_.jastrow_cutoff <= 0.0 || cfg_.jastrow_cutoff == cfg_.ee_cutoff);
  lay_.m_rep_ee = fir_sparse_pair_repeat_count(ne, cfg_.ee_cutoff);
  lay_.m_rep_jas = fir_sparse_pair_repeat_count(ne, lay_.effective_jastrow_cutoff);

  // Active spin channels
  std::size_t off_s = 0;
  for (int sc : sys_.nspins) {
    if (sc > 0) {
      lay_.active_spin_counts.push_back(static_cast<std::size_t>(sc));
      lay_.active_spin_offsets.push_back(off_s);
      off_s += static_cast<std::size_t>(sc);
    }
  }

  // Resolve dense_steps: nullopt -> auto ({mid, L-1} for L > 1); {} -> 0 dense steps
  auto raw_dense = cfg_.dense_steps.value_or(std::vector<std::size_t>{});
  if (!cfg_.dense_steps && cfg_.num_layers > 1) {
    const std::size_t mid = (cfg_.num_layers / 2 > 1) ? (cfg_.num_layers / 2 - 1) : 1;
    raw_dense.push_back(mid);
    raw_dense.push_back(cfg_.num_layers - 1);
  }
  std::unordered_set<std::size_t> seen_ds;
  for (std::size_t s : raw_dense) {
    if (s == 0 || s >= cfg_.num_layers) {
      throw std::invalid_argument(
          "FirNodusFormerWavefunction: dense_steps must satisfy 0 < s < num_layers");
    }
    if (seen_ds.insert(s).second) lay_.dense_steps.push_back(s);
  }
  std::sort(lay_.dense_steps.begin(), lay_.dense_steps.end());
  cfg_.dense_steps = lay_.dense_steps;

  core::PCG64 rng(init_seed);
  std::size_t cur_offset = 0;

  auto alloc_linear = [&](const std::string& name,
                          std::size_t in_d,
                          std::size_t out_d,
                          std::size_t repeat_cnt,
                          bool bias,
                          double w_scale,
                          double b_std,
                          ParamBlockType kfac_type,
                          LinearRef& ref) {
    ref.in_dim = in_d;
    ref.out_dim = out_d;
    ref.has_bias = bias;
    const std::size_t sz_b = bias ? out_d : 0;
    const std::size_t sz_w = in_d * out_d;
    if (bias) {
      ref.off_b = cur_offset;
      const std::size_t b0 = theta_.size();
      theta_.resize(b0 + sz_b, 0.0);
      if (b_std > 0.0) rng.fill_normal(theta_.data() + b0, sz_b, 0.0, b_std);
      cur_offset += sz_b;
    }
    ref.off_w = cur_offset;
    const std::size_t w0 = theta_.size();
    theta_.resize(w0 + sz_w);
    rng.fill_normal(theta_.data() + w0, sz_w, 0.0,
                    w_scale / std::sqrt(static_cast<double>(in_d)));
    cur_offset += sz_w;

    ref.blk_idx = blocks_.size();
    ParamBlockMeta b;
    b.name = name;
    b.offset = ref.off_w;
    b.size = sz_w + sz_b;
    b.in_dim = in_d;
    b.out_dim = out_d;
    b.repeat_count = repeat_cnt;
    b.has_bias = bias;
    b.bias_offset = ref.off_b;
    b.weight_decay = true;
    b.kfac_type = kfac_type;
    b.shape = {in_d, out_d};
    blocks_.push_back(std::move(b));
  };

  auto alloc_scale = [&](const std::string& name, std::size_t dim, double init_val, ScaleRef& ref) {
    ref.dim = dim;
    ref.off = cur_offset;
    ref.blk_idx = blocks_.size();
    ParamBlockMeta b;
    b.name = name;
    b.offset = cur_offset;
    b.size = dim;
    b.repeat_count = 1;
    b.weight_decay = false;
    b.kfac_type = ParamBlockType::ScaleShiftDiagonal;
    b.shape = {dim};
    blocks_.push_back(std::move(b));
    theta_.insert(theta_.end(), dim, init_val);
    cur_offset += dim;
  };

  // =========================================================================
  // STRICT ALPHABETICAL PARAMETER TREE ORDER (Spec §7.2)
  // =========================================================================
  const std::size_t n_ch = lay_.active_spin_counts.size();

  // 1. `envelope_1e`
  {
    const std::size_t blk_start = blocks_.size();
    std::vector<std::size_t> dims_1e(n_ch, k_tot * ne);
    lay_.env_1e_spec = EnvelopeSpec::build(
        sys_, cfg_.envelope, d_g, lay_.active_spin_counts, dims_1e,
        cur_offset, blocks_, theta_);
    for (std::size_t i = blk_start; i < blocks_.size(); ++i) {
      if (blocks_[i].name.rfind("envelope/", 0) == 0) {
        blocks_[i].name.replace(0, 9, "envelope_1e/");
      }
    }
  }

  // 2. `envelope_lr`
  {
    const std::size_t blk_start = blocks_.size();
    std::vector<std::size_t> dims_lr(n_ch, k_tot * R);
    lay_.env_lr_spec = EnvelopeSpec::build(
        sys_, cfg_.envelope, d_a, lay_.active_spin_counts, dims_lr,
        cur_offset, blocks_, theta_);
    for (std::size_t i = blk_start; i < blocks_.size(); ++i) {
      if (blocks_[i].name.rfind("envelope/", 0) == 0) {
        blocks_[i].name.replace(0, 9, "envelope_lr/");
      }
    }
  }

  // 3. `jastrow`
  lay_.jas_spec = JastrowSpec::build(sys_, cfg_.jastrow, cur_offset, blocks_, theta_);

  // 4. `layers/attn_l0/{k_w, pair_w, q_w, v_w}`
  alloc_linear("layers/attn_l0/k_w", d_g, d_qk, ne, false, 1.0, 0.0,
               ParamBlockType::RepeatedDenseKronecker, lay_.attn_l0.k_w);
  alloc_linear("layers/attn_l0/pair_w", kPairFeatDim, cfg_.num_heads, lay_.m_rep_ee, false, 0.1, 0.0,
               ParamBlockType::RepeatedDenseKronecker, lay_.attn_l0.pair_w);
  alloc_linear("layers/attn_l0/q_w", d_g, d_qk, ne, false, 1.0, 0.0,
               ParamBlockType::RepeatedDenseKronecker, lay_.attn_l0.q_w);
  alloc_linear("layers/attn_l0/v_w", d_g, d_a, ne, false, 1.0, 0.0,
               ParamBlockType::RepeatedDenseKronecker, lay_.attn_l0.v_w);

  // 5. `layers/dense_attn/{d}/{k_w, pair_w, q_w, q_w_a, v_w}`
  const std::size_t n_dense = lay_.dense_steps.size();
  lay_.dense_attn.resize(n_dense);
  for (std::size_t d = 0; d < n_dense; ++d) {
    const std::string pfx = "layers/dense_attn/" + std::to_string(d) + "/";
    alloc_linear(pfx + "k_w", d_g, d_qk, ne, false, 1.0, 0.0,
                 ParamBlockType::RepeatedDenseKronecker, lay_.dense_attn[d].k_w);
    alloc_linear(pfx + "pair_w", kPairFeatDim, cfg_.num_heads, lay_.m_rep_ee, false, 0.1, 0.0,
                 ParamBlockType::RepeatedDenseKronecker, lay_.dense_attn[d].pair_w);
    alloc_linear(pfx + "q_w", d_g, d_qk, ne, false, 1.0, 0.0,
                 ParamBlockType::RepeatedDenseKronecker, lay_.dense_attn[d].q_w);
    alloc_linear(pfx + "q_w_a", d_a, d_qk, ne, false, 1.0, 0.0,
                 ParamBlockType::RepeatedDenseKronecker, lay_.dense_attn[d].q_w_a);
    alloc_linear(pfx + "v_w", d_g, d_a, ne, false, 1.0, 0.0,
                 ParamBlockType::RepeatedDenseKronecker, lay_.dense_attn[d].v_w);
  }

  // 6. `layers/dense_mlp/{d}/{b_a, w_aa, w_ga}`
  const double sc = 1.0 / std::sqrt(2.0);
  lay_.dense_mlp.resize(n_dense);
  for (std::size_t d = 0; d < n_dense; ++d) {
    const std::string pfx = "layers/dense_mlp/" + std::to_string(d) + "/";
    const std::size_t off_ba = cur_offset;
    lay_.dense_mlp[d].off_b_a = off_ba;
    theta_.insert(theta_.end(), d_a, 0.0);
    cur_offset += d_a;

    alloc_linear(pfx + "w_aa", d_a, d_a, ne, false, sc, 0.0,
                 ParamBlockType::RepeatedDenseKronecker, lay_.dense_mlp[d].w_aa);

    LinearRef& wga = lay_.dense_mlp[d].w_ga;
    wga.in_dim = d_g;
    wga.out_dim = d_a;
    wga.has_bias = true;
    wga.off_b = off_ba;
    wga.off_w = cur_offset;
    const std::size_t sz_w = d_g * d_a;
    const std::size_t w0 = theta_.size();
    theta_.resize(w0 + sz_w);
    rng.fill_normal(theta_.data() + w0, sz_w, 0.0, sc / std::sqrt(static_cast<double>(d_g)));
    cur_offset += sz_w;
    wga.blk_idx = blocks_.size();
    {
      ParamBlockMeta b;
      b.name = pfx + "w_ga";
      b.offset = wga.off_w;
      b.size = sz_w + d_a;
      b.in_dim = d_g;
      b.out_dim = d_a;
      b.repeat_count = ne;
      b.has_bias = true;
      b.bias_offset = off_ba;
      b.weight_decay = true;
      b.kfac_type = ParamBlockType::RepeatedDenseKronecker;
      b.shape = {d_g, d_a};
      blocks_.push_back(std::move(b));
    }
  }

  // 7. `layers/dense_norm_a/{d}/scale`
  if (cfg_.use_layer_norm && n_dense > 0) {
    lay_.dense_norm_a.resize(n_dense);
    for (std::size_t d = 0; d < n_dense; ++d) {
      alloc_scale("layers/dense_norm_a/" + std::to_string(d) + "/scale",
                  d_a, 1.0, lay_.dense_norm_a[d]);
    }
  }

  // 8. `layers/embed`
  alloc_linear("layers/embed", lay_.feat_spec.d1_in + 1, d_g, ne, false, 1.0, 0.0,
               ParamBlockType::RepeatedDenseKronecker, lay_.embed);

  // 9. `layers/g0_scale/{t-1}`
  if (cfg_.num_layers > 1) {
    lay_.g0_scale.resize(cfg_.num_layers - 1);
    for (std::size_t t = 1; t < cfg_.num_layers; ++t) {
      alloc_scale("layers/g0_scale/" + std::to_string(t - 1), d_g, 0.1, lay_.g0_scale[t - 1]);
    }
  }

  // 10. `layers/mlp/{t}/{p}`
  lay_.mlp.resize(cfg_.num_layers);
  for (std::size_t t = 0; t < cfg_.num_layers; ++t) {
    const std::size_t n_mlp = cfg_.mlp_hidden_dims.size() + 1;
    lay_.mlp[t].resize(n_mlp);
    for (std::size_t p = 0; p < n_mlp; ++p) {
      const std::size_t din = (p == 0) ? d_g : cfg_.mlp_hidden_dims[p - 1];
      const std::size_t dout = (p < cfg_.mlp_hidden_dims.size()) ? cfg_.mlp_hidden_dims[p] : d_g;
      alloc_linear("layers/mlp/" + std::to_string(t) + "/" + std::to_string(p),
                   din, dout, ne, true, 1.0, 1.0,
                   ParamBlockType::RepeatedDenseKronecker, lay_.mlp[t][p]);
    }
  }

  // 11. `layers/norm_a0/scale` & `layers/norm_g/{t}/scale`
  if (cfg_.use_layer_norm) {
    alloc_scale("layers/norm_a0/scale", d_a, 1.0, lay_.norm_a0);
    lay_.norm_g.resize(cfg_.num_layers);
    for (std::size_t t = 0; t < cfg_.num_layers; ++t) {
      alloc_scale("layers/norm_g/" + std::to_string(t) + "/scale", d_g, 1.0, lay_.norm_g[t]);
    }
  }

  // 12. `lowrank_v`
  {
    const std::size_t sz_v = k_tot * R * ne;
    lay_.off_lowrank_v = cur_offset;
    lay_.blk_lowrank_v = blocks_.size();
    const std::size_t v0 = theta_.size();
    theta_.resize(v0 + sz_v);
    rng.fill_normal(theta_.data() + v0, sz_v, 0.0, 1.0 / std::sqrt(static_cast<double>(R)));
    cur_offset += sz_v;
    ParamBlockMeta b;
    b.name = "lowrank_v";
    b.offset = lay_.off_lowrank_v;
    b.size = sz_v;
    b.repeat_count = 1;
    b.weight_decay = true;
    b.kfac_type = ParamBlockType::Diagonal;
    b.shape = {k_tot, R, ne};
    blocks_.push_back(std::move(b));
  }

  // 13. `neural_jastrow/{b1, w1, w2, w_u}` (separate `b1` ScaleShiftDiagonal block!)
  lay_.nj.enabled = cfg_.use_neural_pair_jastrow;
  if (cfg_.use_neural_pair_jastrow) {
    const std::size_t d_u = cfg_.pair_jastrow_ctx_dim;
    const std::size_t d_h = cfg_.pair_jastrow_hidden_dim;
    const std::size_t pair_in = kPairFeatDim + 2 * d_u;

    alloc_scale("neural_jastrow/b1", d_h, 0.0, lay_.nj.b1);
    alloc_linear("neural_jastrow/w1", pair_in, d_h, lay_.m_rep_jas, false, 1.0, 0.0,
                 ParamBlockType::RepeatedDenseKronecker, lay_.nj.w1);
    alloc_linear("neural_jastrow/w2", d_h, 1, lay_.m_rep_jas, false, 0.05, 0.0,
                 ParamBlockType::RepeatedDenseKronecker, lay_.nj.w2);
    alloc_linear("neural_jastrow/w_u", d_g, d_u, ne, false, 1.0, 0.0,
                 ParamBlockType::RepeatedDenseKronecker, lay_.nj.w_u);
  }

  // 14. `orbital_1e/{c}`
  lay_.orbital_1e.resize(n_ch);
  for (std::size_t c = 0; c < n_ch; ++c) {
    alloc_linear("orbital_1e/" + std::to_string(c), d_g, k_tot * ne,
                 lay_.active_spin_counts[c], cfg_.bias_orbitals, 1.0, 1.0,
                 ParamBlockType::RepeatedDenseKronecker, lay_.orbital_1e[c]);
  }

  // 15. `orbital_lr/{c}`
  lay_.orbital_lr.resize(n_ch);
  for (std::size_t c = 0; c < n_ch; ++c) {
    alloc_linear("orbital_lr/" + std::to_string(c), d_a, k_tot * R,
                 lay_.active_spin_counts[c], false, 0.2, 0.0,
                 ParamBlockType::RepeatedDenseKronecker, lay_.orbital_lr[c]);
  }

  // 16. `register_jastrow/*`
  lay_.reg.enabled = cfg_.use_register_jastrow;
  if (cfg_.use_register_jastrow) {
    const std::size_t N_reg = cfg_.num_registers;
    const std::size_t d_reg = cfg_.register_dim;
    const std::size_t D_reg = N_reg * d_reg;
    const std::size_t d_mlp = cfg_.register_mlp_dim;

    lay_.reg.num_registers = N_reg;
    lay_.reg.register_dim = d_reg;
    lay_.reg.mlp_dim = d_mlp;

    // 16a. `register_jastrow/k_reg` (`[N_reg, d_reg]`, N(0, 1.0), Diagonal, WD=true)
    {
      lay_.reg.off_k_reg = cur_offset;
      lay_.reg.blk_k_reg = blocks_.size();
      const std::size_t k0 = theta_.size();
      theta_.resize(k0 + D_reg);
      rng.fill_normal(theta_.data() + k0, D_reg, 0.0, 1.0);
      cur_offset += D_reg;
      ParamBlockMeta b;
      b.name = "register_jastrow/k_reg";
      b.offset = lay_.reg.off_k_reg;
      b.size = D_reg;
      b.repeat_count = 1;
      b.weight_decay = true;
      b.kfac_type = ParamBlockType::Diagonal;
      b.shape = {N_reg, d_reg};
      blocks_.push_back(std::move(b));
    }

    // 16b. `register_jastrow/mlp/w1` (`b1 [d_mlp]` zeros then `w1 [2*D_reg, d_mlp]`, DenseKronecker)
    alloc_linear("register_jastrow/mlp/w1", 2 * D_reg, d_mlp, 1, true, 1.0, 0.0,
                 ParamBlockType::DenseKronecker, lay_.reg.mlp_w1);
    // 16c. `register_jastrow/mlp/w2` (`[d_mlp, 1]`, DenseKronecker)
    alloc_linear("register_jastrow/mlp/w2", d_mlp, 1, 1, false, 1.0, 0.0,
                 ParamBlockType::DenseKronecker, lay_.reg.mlp_w2);
    // 16d. `register_jastrow/reg_scale` (`[1]`, init 0.0, ScaleShiftDiagonal)
    alloc_scale("register_jastrow/reg_scale", 1, 0.0, lay_.reg.reg_scale);
    // 16e-16h. `w_aq`, `w_av`, `w_gq`, `w_gv` (`RepeatedDenseKronecker`, `repeat_count = N_e`)
    alloc_linear("register_jastrow/w_aq", d_a, D_reg, ne, false, 1.0, 0.0,
                 ParamBlockType::RepeatedDenseKronecker, lay_.reg.w_aq);
    alloc_linear("register_jastrow/w_av", d_a, D_reg, ne, false, 1.0, 0.0,
                 ParamBlockType::RepeatedDenseKronecker, lay_.reg.w_av);
    alloc_linear("register_jastrow/w_gq", d_g, D_reg, ne, false, 1.0, 0.0,
                 ParamBlockType::RepeatedDenseKronecker, lay_.reg.w_gq);
    alloc_linear("register_jastrow/w_gv", d_g, D_reg, ne, false, 1.0, 0.0,
                 ParamBlockType::RepeatedDenseKronecker, lay_.reg.w_gv);
  }

  assert(cur_offset == theta_.size());
#ifndef NDEBUG
  std::size_t sum_blk = 0;
  for (const auto& bm : blocks_) sum_blk += bm.size;
  assert(sum_blk == theta_.size());
#endif
}

void FirNodusFormerWavefunction::set_spins(std::vector<double> spins) {
  if (spins.size() != sys_.num_electrons()) {
    throw std::invalid_argument("FirNodusFormerWavefunction::set_spins: length mismatch");
  }
  spins_ = std::move(spins);
  ++state_version_;
}

void FirNodusFormerWavefunction::get_params(double* out) const {
  std::memcpy(out, theta_.data(), theta_.size() * sizeof(double));
}

void FirNodusFormerWavefunction::set_params(const double* in) {
  std::memcpy(theta_.data(), in, theta_.size() * sizeof(double));
  ++state_version_;
}

// =============================================================================
// Primal Evaluation (`eval_orbitals`, `eval_log_psi`, `eval_states_log_psi`)
// =============================================================================

std::vector<core::Tensor<double>> FirNodusFormerWavefunction::eval_orbitals(
    core::ConstMatrixView R, core::Arena& arena) const {
  std::vector<core::Tensor<double>> orbs;
  run_vjp_impl(R, /*orbitals_mode=*/true, &orbs, {},
               nullptr, core::MatrixView<double>{}, nullptr, nullptr, arena);
  return orbs;
}

void FirNodusFormerWavefunction::eval_states_log_psi(core::ConstMatrixView R,
                                                     PsiVal* states_out,
                                                     core::Arena& arena) const {
  core::ArenaScope scope(arena);
  const std::size_t N = sys_.num_electrons();
  const std::size_t k_tot = lay_.k_tot;
  const std::size_t rank = cfg_.lowrank_rank;
  const std::size_t d_g = cfg_.embed_dim;
  const std::size_t d_a = lay_.many_body_dim;
  const std::size_t d_qk = cfg_.num_heads * cfg_.qk_dim;
  const double inv_sqrt_qk = 1.0 / std::sqrt(static_cast<double>(cfg_.qk_dim));
  core::ConstMatrixView R_ne3(R.data(), N, 3);
  core::ConstMatrixView atoms = atoms_tensor_.matrix_view();

  // 1. Sparse e-n 1e embed -> g0
  core::MatrixView<double> g0 = core::make_arena_matrix<double>(arena, N, d_g, false);
  eval_1e_embed_sparse_primal(lay_.feat_spec, spins_, R_ne3, atoms, cfg_.en_cutoff,
                              theta_.data() + lay_.embed.off_w, d_g, g0);
  core::MatrixView<double> g_cur = core::make_arena_matrix<double>(arena, N, d_g, false);
  std::memcpy(g_cur.data(), g0.data(), N * d_g * sizeof(double));

  // 2. Sparse e-e CSR graph + active unordered-edge 32-RBFs
  const SparseEEGraph ee_g = build_sparse_ee_graph(R_ne3, cfg_.ee_cutoff, arena);
  core::MatrixView<double> pair_f_u =
      (ee_g.E_u > 0) ? core::make_arena_matrix<double>(arena, ee_g.E_u, kPairFeatDim, true)
                     : core::MatrixView<double>{};
  double rbf16[kNumRbfPerSpin];
  for (std::size_t u = 0; u < ee_g.E_u; ++u) {
    eval_rbf_16(ee_g.upair_u_sq[u], rbf16);
    const std::size_t ch_off =
        (spins_[ee_g.upair_i[u]] * spins_[ee_g.upair_j[u]] > 0.0) ? 0 : kNumRbfPerSpin;
    std::memcpy(pair_f_u.row_ptr(u) + ch_off, rbf16, kNumRbfPerSpin * sizeof(double));
  }

  // 3. Fast-1e / 1-hop cutoff-sparse attention loop
  core::MatrixView<double> a_cur = core::make_arena_matrix<double>(arena, N, d_a, false);
  core::MatrixView<double> q_buf = core::make_arena_matrix<double>(arena, N, d_qk, false);
  core::MatrixView<double> k_buf = core::make_arena_matrix<double>(arena, N, d_qk, false);
  core::MatrixView<double> v_buf = core::make_arena_matrix<double>(arena, N, d_a, false);
  core::MatrixView<double> b_u =
      (ee_g.E_u > 0) ? core::make_arena_matrix<double>(arena, ee_g.E_u, cfg_.num_heads, false)
                     : core::MatrixView<double>{};
  core::MatrixView<double> tmp_a = core::make_arena_matrix<double>(arena, N, d_a, false);

  std::size_t d_idx = 0;
  for (std::size_t t = 0; t < cfg_.num_layers; ++t) {
    core::MatrixView<double> z = g_cur;
    for (const LinearRef& mr : lay_.mlp[t]) {
      core::MatrixView<double> zn = core::make_arena_matrix<double>(arena, N, mr.out_dim, false);
      core::linalg::gemm(z, core::ConstMatrixView(theta_.data() + mr.off_w, mr.in_dim, mr.out_dim), zn);
      const double* bv = theta_.data() + mr.off_b;
      for (std::size_t i = 0; i < N; ++i) {
        double* row = zn.row_ptr(i);
        for (std::size_t c = 0; c < mr.out_dim; ++c) row[c] = std::tanh(row[c] + bv[c]);
      }
      z = zn;
    }
    if (t == 0) {
      for (std::size_t i = 0; i < N * d_g; ++i) g_cur.data()[i] += z.data()[i];
    } else {
      const double* gs = theta_.data() + lay_.g0_scale[t - 1].off;
      for (std::size_t i = 0; i < N; ++i) {
        double* gr = g_cur.row_ptr(i);
        const double* zr = z.row_ptr(i);
        const double* g0r = g0.row_ptr(i);
        for (std::size_t c = 0; c < d_g; ++c) gr[c] += zr[c] + gs[c] * g0r[c];
      }
    }
    if (cfg_.use_layer_norm) {
      apply_rmsnorm_primal(g_cur, theta_.data() + lay_.norm_g[t].off, g_cur);
    }

    if (t == 0) {
      const AttnL0Ref& a0 = lay_.attn_l0;
      core::linalg::gemm(g_cur, core::ConstMatrixView(theta_.data() + a0.q_w.off_w, d_g, d_qk), q_buf);
      core::linalg::scal(N * d_qk, inv_sqrt_qk, q_buf.data());
      core::linalg::gemm(g_cur, core::ConstMatrixView(theta_.data() + a0.k_w.off_w, d_g, d_qk), k_buf);
      core::linalg::gemm(g_cur, core::ConstMatrixView(theta_.data() + a0.v_w.off_w, d_g, d_a), v_buf);
      if (ee_g.E_u > 0) {
        core::linalg::gemm(pair_f_u,
                           core::ConstMatrixView(theta_.data() + a0.pair_w.off_w, kPairFeatDim, cfg_.num_heads),
                           b_u);
      }
      eval_sparse_attention_primal(q_buf, k_buf, v_buf, b_u, ee_g,
                                   cfg_.num_heads, cfg_.qk_dim, cfg_.heads_dim,
                                   a_cur, /*accum_out=*/false, nullptr, nullptr, arena);
      if (cfg_.use_layer_norm) {
        apply_rmsnorm_primal(a_cur, theta_.data() + lay_.norm_a0.off, a_cur);
      }
    } else if (d_idx < lay_.dense_steps.size() && lay_.dense_steps[d_idx] == t) {
      const DenseAttnRef& da = lay_.dense_attn[d_idx];
      core::linalg::gemm(g_cur, core::ConstMatrixView(theta_.data() + da.q_w.off_w, d_g, d_qk), q_buf);
      core::linalg::gemm(core::linalg::Transpose::kNoTrans, core::linalg::Transpose::kNoTrans,
                         N, d_qk, d_a, 1.0, a_cur.data(), d_a, theta_.data() + da.q_w_a.off_w, d_qk,
                         1.0, q_buf.data(), d_qk);
      core::linalg::scal(N * d_qk, inv_sqrt_qk, q_buf.data());
      core::linalg::gemm(g_cur, core::ConstMatrixView(theta_.data() + da.k_w.off_w, d_g, d_qk), k_buf);
      core::linalg::gemm(g_cur, core::ConstMatrixView(theta_.data() + da.v_w.off_w, d_g, d_a), v_buf);
      if (ee_g.E_u > 0) {
        core::linalg::gemm(pair_f_u,
                           core::ConstMatrixView(theta_.data() + da.pair_w.off_w, kPairFeatDim, cfg_.num_heads),
                           b_u);
      }
      eval_sparse_attention_primal(q_buf, k_buf, v_buf, b_u, ee_g,
                                   cfg_.num_heads, cfg_.qk_dim, cfg_.heads_dim,
                                   a_cur, /*accum_out=*/true, nullptr, nullptr, arena);

      const DenseMlpRef& dm = lay_.dense_mlp[d_idx];
      core::linalg::gemm(g_cur, core::ConstMatrixView(theta_.data() + dm.w_ga.off_w, d_g, d_a), tmp_a);
      core::linalg::gemm(core::linalg::Transpose::kNoTrans, core::linalg::Transpose::kNoTrans,
                         N, d_a, d_a, 1.0, a_cur.data(), d_a, theta_.data() + dm.w_aa.off_w, d_a,
                         1.0, tmp_a.data(), d_a);
      const double* ba = theta_.data() + dm.off_b_a;
      for (std::size_t i = 0; i < N; ++i) {
        double* ar = a_cur.row_ptr(i);
        const double* tr = tmp_a.row_ptr(i);
        for (std::size_t c = 0; c < d_a; ++c) ar[c] += std::tanh(tr[c] + ba[c]);
      }
      if (cfg_.use_layer_norm) {
        apply_rmsnorm_primal(a_cur, theta_.data() + lay_.dense_norm_a[d_idx].off, a_cur);
      }
      ++d_idx;
    }
  }

  // 4. Orbital factors A_1e and P_lr + Slater determinants
  core::TensorView<double> a1e(arena.alloc<double>(k_tot * N * N), {k_tot, N, N});
  core::TensorView<double> plr(arena.alloc<double>(k_tot * N * rank), {k_tot, N, rank});
  const std::size_t m1 = k_tot * N;
  const std::size_t mr = k_tot * rank;
  double* env_row = arena.alloc<double>(std::max(m1, mr));

  for (std::size_t ch = 0; ch < lay_.active_spin_counts.size(); ++ch) {
    const std::size_t ns = lay_.active_spin_counts[ch];
    const std::size_t s0 = lay_.active_spin_offsets[ch];

    const LinearRef& o1 = lay_.orbital_1e[ch];
    core::MatrixView<double> o1_mat = core::make_arena_matrix<double>(arena, ns, m1, false);
    core::linalg::gemm(core::ConstMatrixView(g_cur.row_ptr(s0), ns, d_g),
                       core::ConstMatrixView(theta_.data() + o1.off_w, d_g, m1), o1_mat);
    const double* b1 = o1.has_bias ? (theta_.data() + o1.off_b) : nullptr;
    for (std::size_t il = 0; il < ns; ++il) {
      eval_envelope_single_electron_fir(lay_.env_1e_spec, ch, theta_.data(),
                                        R_ne3.row_ptr(s0 + il), atoms, cfg_.envelope_cutoff,
                                        env_row, arena);
      for (std::size_t k = 0; k < k_tot; ++k) {
        for (std::size_t j = 0; j < N; ++j) {
          const std::size_t col = k * N + j;
          const double lin = o1_mat(il, col) + (b1 ? b1[col] : 0.0);
          a1e(k, s0 + il, j) = lin * env_row[col];
        }
      }
    }

    const LinearRef& olr = lay_.orbital_lr[ch];
    core::MatrixView<double> olr_mat = core::make_arena_matrix<double>(arena, ns, mr, false);
    core::linalg::gemm(core::ConstMatrixView(a_cur.row_ptr(s0), ns, d_a),
                       core::ConstMatrixView(theta_.data() + olr.off_w, d_a, mr), olr_mat);
    for (std::size_t il = 0; il < ns; ++il) {
      eval_envelope_single_electron_fir(lay_.env_lr_spec, ch, theta_.data(),
                                        R_ne3.row_ptr(s0 + il), atoms, cfg_.envelope_cutoff,
                                        env_row, arena);
      for (std::size_t k = 0; k < k_tot; ++k) {
        for (std::size_t r = 0; r < rank; ++r) {
          const std::size_t col = k * rank + r;
          plr(k, s0 + il, r) = olr_mat(il, col) * env_row[col];
        }
      }
    }
  }

  const double* v_ptr = theta_.data() + lay_.off_lowrank_v;
  core::MatrixView<double> mat_k = core::make_arena_matrix<double>(arena, N, N, false);
  double* signs_k = arena.alloc<double>(k_tot);
  double* logdets_k = arena.alloc<double>(k_tot);
  for (std::size_t k = 0; k < k_tot; ++k) {
    std::memcpy(mat_k.data(), a1e.data() + k * N * N, N * N * sizeof(double));
    core::linalg::gemm(core::linalg::Transpose::kNoTrans, core::linalg::Transpose::kNoTrans,
                       N, N, rank, 1.0,
                       plr.data() + k * N * rank, rank,
                       v_ptr + k * rank * N, N,
                       1.0, mat_k.data(), N);
    const auto sd = core::linalg::slogdet(mat_k, &arena);
    signs_k[k] = sd.sign;
    logdets_k[k] = sd.logabsdet;
  }

  // 5. Three-term Jastrow
  double j_total = 0.0;
  if (lay_.jas_spec.kind == JastrowKind::kSimpleEE) {
    j_total += eval_simple_ee_direct(lay_.jas_spec, theta_.data(), R_ne3);
  }
  if (lay_.nj.enabled) {
    const SparseEEGraph jas_g =
        lay_.share_ee_jastrow_graph
            ? ee_g
            : build_sparse_ee_graph(R_ne3, lay_.effective_jastrow_cutoff, arena);
    if (jas_g.E_u > 0) {
      const std::size_t d_u = cfg_.pair_jastrow_ctx_dim;
      const std::size_t d_h = cfg_.pair_jastrow_hidden_dim;
      const std::size_t pair_in = kPairFeatDim + 2 * d_u;
      const double alpha = 1.0 / (cfg_.pair_jastrow_r0 * cfg_.pair_jastrow_r0);

      core::MatrixView<double> u_ctx = core::make_arena_matrix<double>(arena, N, d_u, false);
      core::linalg::gemm(g_cur, core::ConstMatrixView(theta_.data() + lay_.nj.w_u.off_w, d_g, d_u), u_ctx);

      core::MatrixView<double> pctx = core::make_arena_matrix<double>(arena, jas_g.E_u, pair_in, true);
      for (std::size_t e = 0; e < jas_g.E_u; ++e) {
        const std::size_t i = jas_g.upair_i[e];
        const std::size_t j = jas_g.upair_j[e];
        double* dst = pctx.row_ptr(e);
        if (lay_.share_ee_jastrow_graph) {
          std::memcpy(dst, pair_f_u.row_ptr(e), kPairFeatDim * sizeof(double));
        } else {
          eval_rbf_16(jas_g.upair_u_sq[e], rbf16);
          const std::size_t ch_off = (spins_[i] * spins_[j] > 0.0) ? 0 : kNumRbfPerSpin;
          std::memcpy(dst + ch_off, rbf16, kNumRbfPerSpin * sizeof(double));
        }
        const double* ui = u_ctx.row_ptr(i);
        const double* uj = u_ctx.row_ptr(j);
        for (std::size_t c = 0; c < d_u; ++c) {
          dst[kPairFeatDim + c] = 0.5 * (ui[c] + uj[c]);
          const double diff = ui[c] - uj[c];
          dst[kPairFeatDim + d_u + c] = 0.5 * diff * diff;
        }
      }

      core::MatrixView<double> h_mat = core::make_arena_matrix<double>(arena, jas_g.E_u, d_h, false);
      core::linalg::gemm(pctx, core::ConstMatrixView(theta_.data() + lay_.nj.w1.off_w, pair_in, d_h), h_mat);
      const double* b1 = theta_.data() + lay_.nj.b1.off;
      for (std::size_t e = 0; e < jas_g.E_u; ++e) {
        double* hr = h_mat.row_ptr(e);
        for (std::size_t c = 0; c < d_h; ++c) hr[c] = std::tanh(hr[c] + b1[c]);
      }
      core::MatrixView<double> z_mat = core::make_arena_matrix<double>(arena, jas_g.E_u, 1, false);
      core::linalg::gemm(h_mat, core::ConstMatrixView(theta_.data() + lay_.nj.w2.off_w, d_h, 1), z_mat);
      for (std::size_t e = 0; e < jas_g.E_u; ++e) {
        const double d_u_val =
            (cfg_.pair_jastrow_scale / (1.0 + alpha * jas_g.upair_u_sq[e])) * jas_g.upair_c[e];
        j_total += d_u_val * std::tanh(z_mat(e, 0));
      }
    }
  }
  if (lay_.reg.enabled) {
    const std::size_t N_reg = lay_.reg.num_registers;
    const std::size_t d_reg = lay_.reg.register_dim;
    const std::size_t D_reg = N_reg * d_reg;
    const double inv_sqrt_dreg = 1.0 / std::sqrt(static_cast<double>(d_reg));

    core::MatrixView<double> q_reg = core::make_arena_matrix<double>(arena, N, D_reg, false);
    core::MatrixView<double> v_reg = core::make_arena_matrix<double>(arena, N, D_reg, false);
    core::linalg::gemm(g_cur, core::ConstMatrixView(theta_.data() + lay_.reg.w_gq.off_w, d_g, D_reg), q_reg);
    core::linalg::gemm(a_cur, core::ConstMatrixView(theta_.data() + lay_.reg.w_aq.off_w, d_a, D_reg),
                       q_reg, 1.0, 1.0);
    core::linalg::gemm(g_cur, core::ConstMatrixView(theta_.data() + lay_.reg.w_gv.off_w, d_g, D_reg), v_reg);
    core::linalg::gemm(a_cur, core::ConstMatrixView(theta_.data() + lay_.reg.w_av.off_w, d_a, D_reg),
                       v_reg, 1.0, 1.0);

    const double* k_reg = theta_.data() + lay_.reg.off_k_reg;
    double* s_mat = arena.alloc<double>(N * N_reg);
    std::size_t n_sig[2] = {0, 0};
    double* m_sr = arena.alloc<double>(2 * N_reg);
    for (std::size_t i = 0; i < 2 * N_reg; ++i) m_sr[i] = -std::numeric_limits<double>::infinity();

    for (std::size_t i = 0; i < N; ++i) {
      const std::size_t sig = (spins_[i] > 0.0) ? 0 : 1;
      ++n_sig[sig];
      const double* qi = q_reg.row_ptr(i);
      for (std::size_t r = 0; r < N_reg; ++r) {
        const double* qr = qi + r * d_reg;
        const double* kr = k_reg + r * d_reg;
        double dot = 0.0;
        for (std::size_t d = 0; d < d_reg; ++d) dot += qr[d] * kr[d];
        const double sv = -dot * inv_sqrt_dreg;
        s_mat[i * N_reg + r] = sv;
        if (sv > m_sr[sig * N_reg + r]) m_sr[sig * N_reg + r] = sv;
      }
    }

    double* V_pool = arena.alloc_zero<double>(2 * D_reg);
    double* Z_sr = arena.alloc_zero<double>(2 * N_reg);
    for (std::size_t i = 0; i < N; ++i) {
      const std::size_t sig = (spins_[i] > 0.0) ? 0 : 1;
      const double* vi = v_reg.row_ptr(i);
      for (std::size_t r = 0; r < N_reg; ++r) {
        const double w = std::exp(s_mat[i * N_reg + r] - m_sr[sig * N_reg + r]);
        Z_sr[sig * N_reg + r] += w;
        double* dst = V_pool + (sig * N_reg + r) * d_reg;
        const double* vr = vi + r * d_reg;
        for (std::size_t d = 0; d < d_reg; ++d) dst[d] += w * vr[d];
      }
    }
    for (std::size_t sig = 0; sig < 2; ++sig) {
      if (n_sig[sig] == 0) continue;
      for (std::size_t r = 0; r < N_reg; ++r) {
        const double inv_Z = 1.0 / Z_sr[sig * N_reg + r];
        double* dst = V_pool + (sig * N_reg + r) * d_reg;
        for (std::size_t d = 0; d < d_reg; ++d) dst[d] *= inv_Z;
      }
    }
    j_total += eval_reg_mlp_primal(lay_.reg, theta_.data(), V_pool, nullptr, nullptr, nullptr, arena);
  }

  combine_states_logsumexp(signs_k, logdets_k, num_states_, cfg_.determinants,
                           j_total, cfg_.state_scale, states_out);
}

PsiVal FirNodusFormerWavefunction::eval_log_psi(core::ConstMatrixView R, core::Arena& arena) const {
  if (num_states_ == 1) {
    PsiVal out;
    eval_states_log_psi(R, &out, arena);
    return out;
  }
  core::ArenaScope scope(arena);
  PsiVal* st = arena.alloc<PsiVal>(num_states_);
  eval_states_log_psi(R, st, arena);
  return st[0];
}

// =============================================================================
// Analytical Forward-Laplacian (`eval_states_jet`, `eval_jet`)
// =============================================================================

void FirNodusFormerWavefunction::eval_states_jet(core::ConstMatrixView R,
                                                 JetEvalResult* jets_out,
                                                 core::MatrixView<double> grad_log_abs_s_x_d,
                                                 core::MatrixView<double> grad_phase_s_x_d,
                                                 core::Arena& arena,
                                                 const double* metric_chol_LT) const {
  if (!grad_phase_s_x_d.empty()) grad_phase_s_x_d.set_zero();
  core::ArenaScope scope(arena);

  const std::size_t N = sys_.num_electrons();
  const std::size_t D = 3 * N;
  const std::size_t d_g = cfg_.embed_dim;
  const std::size_t d_a = lay_.many_body_dim;
  const std::size_t d_qk = cfg_.num_heads * cfg_.qk_dim;
  const std::size_t k_tot = lay_.k_tot;
  const std::size_t rank = cfg_.lowrank_rank;
  const double inv_sqrt_qk = 1.0 / std::sqrt(static_cast<double>(cfg_.qk_dim));
  core::ConstMatrixView R_ne3(R.data(), N, 3);
  core::ConstMatrixView atoms = atoms_tensor_.matrix_view();

  // 1. Sparse e-n 1e input features & sparse `layers/embed` in 5-plane Jet
  core::jet::JetView<double> g0_5p = core::jet::make_arena_jet(arena, 3, N, d_g, false);
  eval_1e_embed_sparse_5plane(lay_.feat_spec, spins_, R_ne3, atoms, cfg_.en_cutoff,
                              metric_chol_LT, theta_.data() + lay_.embed.off_w, d_g, g0_5p);
  core::jet::JetView<double> g_5p = core::jet::make_arena_jet(arena, 3, N, d_g, false);
  core::jet::copy_jet(g0_5p, g_5p);

  // 2. 1-hop e-e CSR graph + active unordered-edge 8-plane RBF & cutoff Jets
  const SparseEEGraph ee_g = build_sparse_ee_graph(R_ne3, cfg_.ee_cutoff, arena);
  core::jet::JetView<double> pair_rbf_8p_u =
      (ee_g.E_u > 0) ? core::jet::make_arena_jet(arena, 6, ee_g.E_u, kPairFeatDim, false)
                     : core::jet::JetView<double>{};
  core::jet::JetView<double> c_8p_u =
      (ee_g.E_u > 0) ? core::jet::make_arena_jet(arena, 6, ee_g.E_u, 1, false)
                     : core::jet::JetView<double>{};
  if (ee_g.E_u > 0) {
    build_active_pair_rbf_and_cut_8plane(R_ne3, spins_, ee_g, metric_chol_LT, pair_rbf_8p_u, c_8p_u);
  }

  // 3. Fast-1e (5-plane) / Slow-many-body (1-hop sparse `(N + E)` slots) Loop Transformer
  Sparse1HopJet a_sp = make_sparse_1hop_jet(arena, N, ee_g.E, d_a, true);
  Sparse1HopJet a_tmp = make_sparse_1hop_jet(arena, N, ee_g.E, d_a, false);
  Sparse1HopJet q_sp =
      lay_.dense_steps.empty() ? Sparse1HopJet{} : make_sparse_1hop_jet(arena, N, ee_g.E, d_qk, false);
  Sparse1HopJet ha_sp =
      lay_.dense_steps.empty() ? Sparse1HopJet{} : make_sparse_1hop_jet(arena, N, ee_g.E, d_a, false);

  core::jet::JetView<double> q_5p = core::jet::make_arena_jet(arena, 3, N, d_qk, false);
  core::jet::JetView<double> k_5p = core::jet::make_arena_jet(arena, 3, N, d_qk, false);
  core::jet::JetView<double> v_5p = core::jet::make_arena_jet(arena, 3, N, d_a, false);
  core::jet::JetView<double> b_8p_u =
      (ee_g.E_u > 0) ? core::jet::make_arena_jet(arena, 6, ee_g.E_u, cfg_.num_heads, false)
                     : core::jet::JetView<double>{};
  core::jet::JetView<double> hg_5p = core::jet::make_arena_jet(arena, 3, N, d_a, false);
  core::jet::JetView<double> g_tmp = core::jet::make_arena_jet(arena, 3, N, d_g, false);

  std::size_t d_idx = 0;
  for (std::size_t t = 0; t < cfg_.num_layers; ++t) {
    // 1e MLP residual in 5 planes
    core::jet::JetView<double> z_5p = g_5p;
    for (const LinearRef& mr : lay_.mlp[t]) {
      core::jet::JetView<double> zn = core::jet::make_arena_jet(arena, 3, N, mr.out_dim, false);
      core::jet::linear_jet(z_5p,
                            core::ConstMatrixView(theta_.data() + mr.off_w, mr.in_dim, mr.out_dim),
                            theta_.data() + mr.off_b, zn);
      core::jet::tanh_jet(zn, zn);
      z_5p = zn;
    }
    core::jet::axpy_jet(1.0, z_5p, g_5p);
    if (t > 0) {
      const double* gs = theta_.data() + lay_.g0_scale[t - 1].off;
      for (std::size_t pl = 0; pl < 5; ++pl) {
        double* dst = g_5p.data() + pl * g_5p.flat_dim();
        const double* src = g0_5p.data() + pl * g0_5p.flat_dim();
        for (std::size_t i = 0; i < N; ++i) {
          for (std::size_t c = 0; c < d_g; ++c) dst[i * d_g + c] += gs[c] * src[i * d_g + c];
        }
      }
    }
    if (cfg_.use_layer_norm) {
      apply_rmsnorm_jet(g_5p, theta_.data() + lay_.norm_g[t].off, g_tmp, arena);
      core::jet::copy_jet(g_tmp, g_5p);
    }

    if (t == 0) {
      const AttnL0Ref& a0 = lay_.attn_l0;
      core::jet::linear_jet(g_5p, core::ConstMatrixView(theta_.data() + a0.q_w.off_w, d_g, d_qk), nullptr, q_5p);
      core::jet::scale_jet(inv_sqrt_qk, q_5p);
      core::jet::linear_jet(g_5p, core::ConstMatrixView(theta_.data() + a0.k_w.off_w, d_g, d_qk), nullptr, k_5p);
      core::jet::linear_jet(g_5p, core::ConstMatrixView(theta_.data() + a0.v_w.off_w, d_g, d_a), nullptr, v_5p);
      if (ee_g.E_u > 0) {
        core::jet::linear_jet(pair_rbf_8p_u,
                              core::ConstMatrixView(theta_.data() + a0.pair_w.off_w, kPairFeatDim, cfg_.num_heads),
                              nullptr, b_8p_u);
      }
      sparse_attn_l0_jet(q_5p, k_5p, v_5p, b_8p_u, c_8p_u, ee_g,
                         cfg_.num_heads, cfg_.qk_dim, cfg_.heads_dim, a_sp, arena);
      if (cfg_.use_layer_norm) {
        sparse_rmsnorm_jet(a_sp, theta_.data() + lay_.norm_a0.off, ee_g, a_tmp, arena);
        sparse_copy_jet(a_tmp, a_sp);
      }
    } else if (d_idx < lay_.dense_steps.size() && lay_.dense_steps[d_idx] == t) {
      const DenseAttnRef& da = lay_.dense_attn[d_idx];
      core::jet::linear_jet(g_5p, core::ConstMatrixView(theta_.data() + da.q_w.off_w, d_g, d_qk), nullptr, q_5p);
      sparse_linear_jet(a_sp, core::ConstMatrixView(theta_.data() + da.q_w_a.off_w, d_a, d_qk), nullptr, q_sp);
      sparse_add_5plane_inplace(q_sp, q_5p);
      sparse_scale_jet(inv_sqrt_qk, q_sp);

      core::jet::linear_jet(g_5p, core::ConstMatrixView(theta_.data() + da.k_w.off_w, d_g, d_qk), nullptr, k_5p);
      core::jet::linear_jet(g_5p, core::ConstMatrixView(theta_.data() + da.v_w.off_w, d_g, d_a), nullptr, v_5p);
      if (ee_g.E_u > 0) {
        core::jet::linear_jet(pair_rbf_8p_u,
                              core::ConstMatrixView(theta_.data() + da.pair_w.off_w, kPairFeatDim, cfg_.num_heads),
                              nullptr, b_8p_u);
      }
      sparse_dense_q_attn_jet_accum(q_sp, k_5p, v_5p, b_8p_u, c_8p_u, ee_g,
                                    cfg_.num_heads, cfg_.qk_dim, cfg_.heads_dim, a_sp, arena);

      // Fused dense MLP: a += tanh(g @ w_ga + b_a + a @ w_aa) in 1-hop sparse slots
      const DenseMlpRef& dm = lay_.dense_mlp[d_idx];
      core::jet::linear_jet(g_5p, core::ConstMatrixView(theta_.data() + dm.w_ga.off_w, d_g, d_a),
                            theta_.data() + dm.off_b_a, hg_5p);
      sparse_linear_jet(a_sp, core::ConstMatrixView(theta_.data() + dm.w_aa.off_w, d_a, d_a),
                        nullptr, ha_sp);
      sparse_add_5plane_inplace(ha_sp, hg_5p);
      sparse_tanh_jet_inplace(ha_sp, ee_g);
      sparse_axpy_jet(1.0, ha_sp, a_sp);
      if (cfg_.use_layer_norm) {
        sparse_rmsnorm_jet(a_sp, theta_.data() + lay_.dense_norm_a[d_idx].off, ee_g, a_tmp, arena);
        sparse_copy_jet(a_tmp, a_sp);
      }
      ++d_idx;
    }
  }

  // 4. Orbital factors: A_1e (5-plane [k_tot, N, N]) and P_lr (1-hop sparse [N + E, k_tot * R])
  double* a1e_val = arena.alloc<double>(k_tot * N * N);
  double* a1e_grad = arena.alloc<double>(3 * k_tot * N * N);  // [c, k, i, j]
  double* a1e_lap = arena.alloc<double>(k_tot * N * N);

  const std::size_t m1 = k_tot * N;
  const std::size_t mr = k_tot * rank;
  Sparse1HopJet plr_sp = make_sparse_1hop_jet(arena, N, ee_g.E, mr, false);

  core::jet::JetView<double> env_5p_1e = core::jet::make_arena_jet(arena, 3, 1, m1, false);
  core::jet::JetView<double> env_5p_lr = core::jet::make_arena_jet(arena, 3, 1, mr, false);

  for (std::size_t ch = 0; ch < lay_.active_spin_counts.size(); ++ch) {
    const std::size_t ns = lay_.active_spin_counts[ch];
    const std::size_t s0 = lay_.active_spin_offsets[ch];

    // 4a. 5-plane `orbital_1e` x `envelope_1e`
    core::jet::JetView<double> g_ch = core::jet::make_arena_jet(arena, 3, ns, d_g, false);
    for (std::size_t pl = 0; pl < 5; ++pl) {
      std::memcpy(g_ch.data() + pl * g_ch.flat_dim(),
                  g_5p.data() + pl * g_5p.flat_dim() + s0 * d_g, ns * d_g * sizeof(double));
    }
    const LinearRef& o1 = lay_.orbital_1e[ch];
    core::jet::JetView<double> o1_5p = core::jet::make_arena_jet(arena, 3, ns, m1, false);
    core::jet::linear_jet(g_ch, core::ConstMatrixView(theta_.data() + o1.off_w, d_g, m1),
                          o1.has_bias ? (theta_.data() + o1.off_b) : nullptr, o1_5p);

    for (std::size_t il = 0; il < ns; ++il) {
      const std::size_t i = s0 + il;
      const double* Li = metric_chol_LT ? (metric_chol_LT + 9 * i) : nullptr;
      eval_envelope_5plane_fir(lay_.env_1e_spec, ch, theta_.data(), R_ne3.row_ptr(i), atoms, Li,
                               cfg_.envelope_cutoff, env_5p_1e, arena);
      double* ox = o1_5p.val_matrix().row_ptr(il);
      double* ol = o1_5p.lap_matrix().row_ptr(il);
      double* og[3] = {
          o1_5p.grad_matrix(0).row_ptr(il),
          o1_5p.grad_matrix(1).row_ptr(il),
          o1_5p.grad_matrix(2).row_ptr(il),
      };
      const double* ex = env_5p_1e.val_ptr();
      const double* el = env_5p_1e.lap_ptr();
      const double* eg[3] = {env_5p_1e.grad_ptr(0), env_5p_1e.grad_ptr(1), env_5p_1e.grad_ptr(2)};
      for (std::size_t m = 0; m < m1; ++m) {
        const double a = ox[m], b = ex[m];
        double gdot = 0.0;
        for (int c = 0; c < 3; ++c) {
          gdot += og[c][m] * eg[c][m];
          og[c][m] = og[c][m] * b + a * eg[c][m];
        }
        ox[m] = a * b;
        ol[m] = ol[m] * b + a * el[m] + 2.0 * gdot;
      }
      for (std::size_t k = 0; k < k_tot; ++k) {
        const std::size_t dst_off = (k * N + i) * N;
        std::memcpy(a1e_val + dst_off, ox + k * N, N * sizeof(double));
        std::memcpy(a1e_lap + dst_off, ol + k * N, N * sizeof(double));
        for (int c = 0; c < 3; ++c) {
          std::memcpy(a1e_grad + (static_cast<std::size_t>(c) * k_tot + k) * N * N + i * N,
                      og[c] + k * N, N * sizeof(double));
        }
      }
    }

    // 4b. 1-hop sparse `orbital_lr` x `envelope_lr` (zero-copy contiguous spin channel blocks!)
    const LinearRef& olr = lay_.orbital_lr[ch];
    const core::ConstMatrixView W_olr(theta_.data() + olr.off_w, d_a, mr);
    // val & lap
    core::linalg::gemm(core::ConstMatrixView(a_sp.val_row(s0), ns, d_a), W_olr,
                       core::MatrixView<double>(plr_sp.val_row(s0), ns, mr));
    core::linalg::gemm(core::ConstMatrixView(a_sp.lap_row(s0), ns, d_a), W_olr,
                       core::MatrixView<double>(plr_sp.lap_row(s0), ns, mr));
    // self-slot jac [3 * ns, d_a]
    core::linalg::gemm(core::ConstMatrixView(a_sp.jac_row(s0, 0), 3 * ns, d_a), W_olr,
                       core::MatrixView<double>(plr_sp.jac_row(s0, 0), 3 * ns, mr));
    // neighbor-slot jac [3 * E_ch, d_a]
    const std::size_t p_base = ee_g.row_ptr[s0];
    const std::size_t E_ch = ee_g.row_ptr[s0 + ns] - p_base;
    if (E_ch > 0) {
      core::linalg::gemm(core::ConstMatrixView(a_sp.jac_row(N + p_base, 0), 3 * E_ch, d_a), W_olr,
                         core::MatrixView<double>(plr_sp.jac_row(N + p_base, 0), 3 * E_ch, mr));
    }

    // Multiply by 5-plane `envelope_lr` (product rule on self-slot `i`, scalar scale on nbr slots)
    for (std::size_t il = 0; il < ns; ++il) {
      const std::size_t i = s0 + il;
      const double* Li = metric_chol_LT ? (metric_chol_LT + 9 * i) : nullptr;
      eval_envelope_5plane_fir(lay_.env_lr_spec, ch, theta_.data(), R_ne3.row_ptr(i), atoms, Li,
                               cfg_.envelope_cutoff, env_5p_lr, arena);
      const double* ex = env_5p_lr.val_ptr();
      const double* el = env_5p_lr.lap_ptr();
      const double* eg[3] = {env_5p_lr.grad_ptr(0), env_5p_lr.grad_ptr(1), env_5p_lr.grad_ptr(2)};

      double* pv = plr_sp.val_row(i);
      double* pl = plr_sp.lap_row(i);
      double* pg[3] = {plr_sp.jac_row(i, 0), plr_sp.jac_row(i, 1), plr_sp.jac_row(i, 2)};
      for (std::size_t m = 0; m < mr; ++m) {
        const double a = pv[m], b = ex[m];
        double gdot = 0.0;
        for (int c = 0; c < 3; ++c) {
          gdot += pg[c][m] * eg[c][m];
          pg[c][m] = pg[c][m] * b + a * eg[c][m];
        }
        pv[m] = a * b;
        pl[m] = pl[m] * b + a * el[m] + 2.0 * gdot;
      }
      const std::size_t p0 = ee_g.row_ptr[i];
      const std::size_t p1 = ee_g.row_ptr[i + 1];
      for (std::size_t p = p0; p < p1; ++p) {
        for (std::size_t gamma = 0; gamma < 3; ++gamma) {
          double* ngr = plr_sp.jac_row(N + p, gamma);
          for (std::size_t m = 0; m < mr; ++m) ngr[m] *= ex[m];
        }
      }
    }
  }

  // 5. Sparse-Row Low-Rank Slater Determinant Forward-Laplacian (§4)
  const double* v_ptr = theta_.data() + lay_.off_lowrank_v;
  double* signs_k = arena.alloc<double>(k_tot);
  double* logdets_k = arena.alloc<double>(k_tot);
  double* dlog_k = arena.alloc_zero<double>(k_tot * D);
  double* llog_k = arena.alloc_zero<double>(k_tot);

  core::MatrixView<double> mat_k = core::make_arena_matrix<double>(arena, N, N, false);
  core::MatrixView<double> minv_k = core::make_arena_matrix<double>(arena, N, N, false);
  core::MatrixView<double> pk_buf = core::make_arena_matrix<double>(arena, N, rank, false);
  core::MatrixView<double> bmat_k = core::make_arena_matrix<double>(arena, rank, N, false);
  core::MatrixView<double> cmat = core::make_arena_matrix<double>(arena, rank, rank, false);

  std::size_t max_deg = 0;
  for (std::size_t e = 0; e < N; ++e) max_deg = std::max(max_deg, ee_g.row_ptr[e + 1] - ee_g.row_ptr[e]);
  const std::size_t max_me = 1 + max_deg;
  std::size_t* u_rows = arena.alloc<std::size_t>(max_me);
  std::size_t* u_slots = arena.alloc<std::size_t>(max_me);
  double* b_sub = arena.alloc<double>(rank * max_me);
  double* dp_sub = arena.alloc<double>(max_me * rank);

  for (std::size_t k = 0; k < k_tot; ++k) {
    const double* a0_k = a1e_val + k * N * N;
    const double* l0_k = a1e_lap + k * N * N;
    const double* v_k = v_ptr + k * rank * N;

    for (std::size_t i = 0; i < N; ++i) {
      std::memcpy(pk_buf.row_ptr(i), plr_sp.val_row(i) + k * rank, rank * sizeof(double));
    }
    std::memcpy(mat_k.data(), a0_k, N * N * sizeof(double));
    core::linalg::gemm(core::linalg::Transpose::kNoTrans, core::linalg::Transpose::kNoTrans,
                       N, N, rank, 1.0, pk_buf.data(), rank, v_k, N, 1.0, mat_k.data(), N);

    const auto sd = core::linalg::slogdet_and_inv(mat_k, minv_k, &arena);
    signs_k[k] = sd.sign;
    logdets_k[k] = sd.logabsdet;
    if (sd.sign == 0.0 || !std::isfinite(sd.logabsdet)) {
      std::memset(dlog_k + k * D, 0, D * sizeof(double));
      llog_k[k] = 0.0;
      continue;
    }

    // B = V @ A^{-1} : [R, N]
    core::linalg::gemm(core::ConstMatrixView(v_k, rank, N), minv_k, bmat_k);

    // Tr(M @ lap(A))
    double tr_lap = 0.0;
    for (std::size_t i = 0; i < N; ++i) {
      for (std::size_t j = 0; j < N; ++j) tr_lap += minv_k(j, i) * l0_k[i * N + j];
      const double* lpi = plr_sp.lap_row(i) + k * rank;
      for (std::size_t r = 0; r < rank; ++r) tr_lap += bmat_k(r, i) * lpi[r];
    }

    double q11 = 0.0, q22 = 0.0, q12 = 0.0;
    for (std::size_t e = 0; e < N; ++e) {
      // Affected rows i in N_bar(e) via symmetric reverse-edge CSR
      const std::size_t q0 = ee_g.row_ptr[e];
      const std::size_t q1 = ee_g.row_ptr[e + 1];
      const std::size_t M_e = 1 + (q1 - q0);
      u_rows[0] = e;
      u_slots[0] = e;
      for (std::size_t loc = 0; loc < q1 - q0; ++loc) {
        const std::size_t q = q0 + loc;
        u_rows[1 + loc] = ee_g.col_idx[q];
        u_slots[1 + loc] = N + ee_g.rev_edge[q];
      }
      // Pack B_sub[r, m] = B(r, u_rows[m])
      for (std::size_t r = 0; r < rank; ++r) {
        double* br = b_sub + r * M_e;
        for (std::size_t m = 0; m < M_e; ++m) br[m] = bmat_k(r, u_rows[m]);
      }

      for (int gamma = 0; gamma < 3; ++gamma) {
        const std::size_t ec = e * 3 + static_cast<std::size_t>(gamma);
        const double* g_ec = a1e_grad + (static_cast<std::size_t>(gamma) * k_tot + k) * N * N + e * N;

        // 1e term: t1 = sum_j M[j, e] * g_ec[j]
        double t1 = 0.0;
        for (std::size_t j = 0; j < N; ++j) t1 += minv_k(j, e) * g_ec[j];
        q11 += t1 * t1;

        // Low-rank term: C = B_sub @ dP_sub : [R, R]
        for (std::size_t m = 0; m < M_e; ++m) {
          std::memcpy(dp_sub + m * rank,
                      plr_sp.jac_row(u_slots[m], static_cast<std::size_t>(gamma)) + k * rank,
                      rank * sizeof(double));
        }
        core::linalg::gemm(core::linalg::Transpose::kNoTrans, core::linalg::Transpose::kNoTrans,
                           rank, rank, M_e, 1.0, b_sub, M_e, dp_sub, rank, 0.0, cmat.data(), rank);
        double t2 = 0.0;
        for (std::size_t r = 0; r < rank; ++r) {
          t2 += cmat(r, r);
          for (std::size_t s = 0; s < rank; ++s) q22 += cmat(r, s) * cmat(s, r);
        }
        dlog_k[k * D + ec] = t1 + t2;

        // Sparse cross term: ONLY i in N_bar(e), reusing h_e = t1
        double cross = 0.0;
        for (std::size_t m = 0; m < M_e; ++m) {
          const std::size_t row_i = u_rows[m];
          double h_i = t1;
          if (m > 0) {
            h_i = 0.0;
            for (std::size_t j = 0; j < N; ++j) h_i += g_ec[j] * minv_k(j, row_i);
          }
          const double* dpm = dp_sub + m * rank;
          double dp_b = 0.0;
          for (std::size_t r = 0; r < rank; ++r) dp_b += dpm[r] * bmat_k(r, e);
          cross += h_i * dp_b;
        }
        q12 += 2.0 * cross;
      }
    }
    llog_k[k] = tr_lap - (q11 + q22 + q12);
  }

  // 6. Three-Term Post-Determinant Jastrows Forward-Laplacian (§5)
  double j_val = 0.0;
  double j_lap = 0.0;
  double* j_grad = arena.alloc_zero<double>(D);

  // 6a. Analytic `simple_ee`
  if (lay_.jas_spec.kind == JastrowKind::kSimpleEE) {
    const auto [jv, jl] = eval_jastrow_jet_accum(
        lay_.jas_spec, theta_.data(), R_ne3, metric_chol_LT, j_grad, arena);
    j_val += jv;
    j_lap += jl;
  }

  // 6b. Cutoff-Sparse 8-Plane Neural Pair Jastrow (§5.2)
  if (lay_.nj.enabled) {
    const SparseEEGraph jas_g =
        lay_.share_ee_jastrow_graph
            ? ee_g
            : build_sparse_ee_graph(R_ne3, lay_.effective_jastrow_cutoff, arena);
    if (jas_g.E_u > 0) {
      const std::size_t d_u = cfg_.pair_jastrow_ctx_dim;
      const std::size_t d_h = cfg_.pair_jastrow_hidden_dim;
      const std::size_t pair_in = kPairFeatDim + 2 * d_u;
      const double alpha = 1.0 / (cfg_.pair_jastrow_r0 * cfg_.pair_jastrow_r0);

      core::jet::JetView<double> jas_rbf_8p = pair_rbf_8p_u;
      if (!lay_.share_ee_jastrow_graph) {
        jas_rbf_8p = core::jet::make_arena_jet(arena, 6, jas_g.E_u, kPairFeatDim, false);
        core::jet::JetView<double> dummy_c = core::jet::make_arena_jet(arena, 6, jas_g.E_u, 1, false);
        build_active_pair_rbf_and_cut_8plane(R_ne3, spins_, jas_g, metric_chol_LT, jas_rbf_8p, dummy_c);
      }

      core::jet::JetView<double> u_5p = core::jet::make_arena_jet(arena, 3, N, d_u, false);
      core::jet::linear_jet(g_5p, core::ConstMatrixView(theta_.data() + lay_.nj.w_u.off_w, d_g, d_u),
                            nullptr, u_5p);

      core::jet::JetView<double> pctx_8p = core::jet::make_arena_jet(arena, 6, jas_g.E_u, pair_in, true);
      for (std::size_t e = 0; e < jas_g.E_u; ++e) {
        const std::size_t i = jas_g.upair_i[e];
        const std::size_t j = jas_g.upair_j[e];
        for (std::size_t pl = 0; pl < 8; ++pl) {
          std::memcpy(pctx_8p.data() + pl * pctx_8p.flat_dim() + e * pair_in,
                      jas_rbf_8p.data() + pl * jas_rbf_8p.flat_dim() + e * kPairFeatDim,
                      kPairFeatDim * sizeof(double));
        }
        const double* uix = u_5p.val_matrix().row_ptr(i);
        const double* uil = u_5p.lap_matrix().row_ptr(i);
        const double* uig[3] = {u_5p.grad_matrix(0).row_ptr(i),
                                u_5p.grad_matrix(1).row_ptr(i),
                                u_5p.grad_matrix(2).row_ptr(i)};
        const double* ujx = u_5p.val_matrix().row_ptr(j);
        const double* ujl = u_5p.lap_matrix().row_ptr(j);
        const double* ujg[3] = {u_5p.grad_matrix(0).row_ptr(j),
                                u_5p.grad_matrix(1).row_ptr(j),
                                u_5p.grad_matrix(2).row_ptr(j)};
        double* vp = pctx_8p.val_matrix().row_ptr(e) + kPairFeatDim;
        double* lp = pctx_8p.lap_matrix().row_ptr(e) + kPairFeatDim;
        for (std::size_t c = 0; c < d_u; ++c) {
          const double diff = uix[c] - ujx[c];
          vp[c] = 0.5 * (uix[c] + ujx[c]);
          vp[d_u + c] = 0.5 * diff * diff;
          double uig2 = 0.0, ujg2 = 0.0;
          for (int a = 0; a < 3; ++a) {
            uig2 += uig[a][c] * uig[a][c];
            ujg2 += ujg[a][c] * ujg[a][c];
            pctx_8p.grad_matrix(static_cast<std::size_t>(a))(e, kPairFeatDim + c) = 0.5 * uig[a][c];
            pctx_8p.grad_matrix(static_cast<std::size_t>(3 + a))(e, kPairFeatDim + c) = 0.5 * ujg[a][c];
            pctx_8p.grad_matrix(static_cast<std::size_t>(a))(e, kPairFeatDim + d_u + c) = diff * uig[a][c];
            pctx_8p.grad_matrix(static_cast<std::size_t>(3 + a))(e, kPairFeatDim + d_u + c) = -diff * ujg[a][c];
          }
          lp[c] = 0.5 * (uil[c] + ujl[c]);
          lp[d_u + c] = diff * (uil[c] - ujl[c]) + uig2 + ujg2;
        }
      }

      core::jet::JetView<double> h_8p = core::jet::make_arena_jet(arena, 6, jas_g.E_u, d_h, false);
      core::jet::linear_jet(pctx_8p, core::ConstMatrixView(theta_.data() + lay_.nj.w1.off_w, pair_in, d_h),
                            theta_.data() + lay_.nj.b1.off, h_8p);
      core::jet::tanh_jet(h_8p, h_8p);

      core::jet::JetView<double> z_8p = core::jet::make_arena_jet(arena, 6, jas_g.E_u, 1, false);
      core::jet::linear_jet(h_8p, core::ConstMatrixView(theta_.data() + lay_.nj.w2.off_w, d_h, 1),
                            nullptr, z_8p);

      double Ji[3][3], Jj[3][3];
      for (std::size_t e = 0; e < jas_g.E_u; ++e) {
        const std::size_t i = jas_g.upair_i[e];
        const std::size_t j = jas_g.upair_j[e];
        const double v[3] = {R_ne3(j, 0) - R_ne3(i, 0),
                             R_ne3(j, 1) - R_ne3(i, 1),
                             R_ne3(j, 2) - R_ne3(i, 2)};
        const double u_sq = jas_g.upair_u_sq[e];
        const double q = 1.0 / (1.0 + alpha * u_sq);
        const double r0 = cfg_.pair_jastrow_scale * q;
        const double r1 = -cfg_.pair_jastrow_scale * alpha * q * q;
        const double r2 = 2.0 * cfg_.pair_jastrow_scale * alpha * alpha * q * q * q;

        const double gc = jas_g.upair_c[e];
        const double gc1 = jas_g.upair_dc[e];
        const double gc2 = jas_g.upair_d2c[e];

        const double d0 = r0 * gc;
        const double d1 = r1 * gc + r0 * gc1;
        const double d2 = r2 * gc + 2.0 * r1 * gc1 + r0 * gc2;

        get_pair_jacobians(i, j, metric_chol_LT, Ji, Jj);
        double du_i[3] = {0.0, 0.0, 0.0}, du_j[3] = {0.0, 0.0, 0.0};
        double du_lap = 0.0, du_sq = 0.0;
        for (int c = 0; c < 3; ++c) {
          double gi = 0.0, gj = 0.0;
          for (int a = 0; a < 3; ++a) {
            gi += v[a] * Ji[c][a];
            gj += v[a] * Jj[c][a];
            du_lap += 2.0 * (Ji[c][a] * Ji[c][a] + Jj[c][a] * Jj[c][a]);
          }
          du_i[c] = 2.0 * gi;
          du_j[c] = 2.0 * gj;
          du_sq += du_i[c] * du_i[c] + du_j[c] * du_j[c];
        }
        const double d_lap = d1 * du_lap + d2 * du_sq;

        const double tv = std::tanh(z_8p.val_matrix()(e, 0));
        const double t1 = 1.0 - tv * tv;
        const double t2 = -2.0 * tv * t1;
        double z_g2 = 0.0;
        double d_t_dot = 0.0;
        for (int c = 0; c < 3; ++c) {
          const double dji = d1 * du_i[c];
          const double djj = d1 * du_j[c];
          const double zji = z_8p.grad_matrix(static_cast<std::size_t>(c))(e, 0);
          const double zjj = z_8p.grad_matrix(static_cast<std::size_t>(3 + c))(e, 0);
          const double tji = t1 * zji;
          const double tjj = t1 * zjj;
          z_g2 += zji * zji + zjj * zjj;
          d_t_dot += dji * tji + djj * tjj;
          j_grad[i * 3 + static_cast<std::size_t>(c)] += dji * tv + d0 * tji;
          j_grad[j * 3 + static_cast<std::size_t>(c)] += djj * tv + d0 * tjj;
        }
        const double t_lap = t1 * z_8p.lap_matrix()(e, 0) + t2 * z_g2;
        j_val += d0 * tv;
        j_lap += d_lap * tv + d0 * t_lap + 2.0 * d_t_dot;
      }
    }
  }

  // 6c. FiRE O(N) Spin-Separated Global Register Cross-Attention Jastrow (§5.3)
  if (lay_.reg.enabled) {
    const std::size_t N_reg = lay_.reg.num_registers;
    const std::size_t d_reg = lay_.reg.register_dim;
    const std::size_t D_reg = N_reg * d_reg;
    const std::size_t d_mlp = lay_.reg.mlp_dim;
    const double inv_sqrt_dreg = 1.0 / std::sqrt(static_cast<double>(d_reg));

    core::jet::JetView<double> qg_5p = core::jet::make_arena_jet(arena, 3, N, D_reg, false);
    core::jet::JetView<double> vg_5p = core::jet::make_arena_jet(arena, 3, N, D_reg, false);
    core::jet::linear_jet(g_5p, core::ConstMatrixView(theta_.data() + lay_.reg.w_gq.off_w, d_g, D_reg),
                          nullptr, qg_5p);
    core::jet::linear_jet(g_5p, core::ConstMatrixView(theta_.data() + lay_.reg.w_gv.off_w, d_g, D_reg),
                          nullptr, vg_5p);

    Sparse1HopJet q_reg_sp = make_sparse_1hop_jet(arena, N, ee_g.E, D_reg, false);
    Sparse1HopJet v_reg_sp = make_sparse_1hop_jet(arena, N, ee_g.E, D_reg, false);
    sparse_linear_jet(a_sp, core::ConstMatrixView(theta_.data() + lay_.reg.w_aq.off_w, d_a, D_reg),
                      nullptr, q_reg_sp);
    sparse_add_5plane_inplace(q_reg_sp, qg_5p);
    sparse_linear_jet(a_sp, core::ConstMatrixView(theta_.data() + lay_.reg.w_av.off_w, d_a, D_reg),
                      nullptr, v_reg_sp);
    sparse_add_5plane_inplace(v_reg_sp, vg_5p);

    const double* k_reg = theta_.data() + lay_.reg.off_k_reg;
    double* s_mat = arena.alloc<double>(N * N_reg);
    std::size_t n_sig[2] = {0, 0};
    double* m_sr = arena.alloc<double>(2 * N_reg);
    for (std::size_t idx = 0; idx < 2 * N_reg; ++idx) m_sr[idx] = -std::numeric_limits<double>::infinity();

    for (std::size_t i = 0; i < N; ++i) {
      const std::size_t sig = (spins_[i] > 0.0) ? 0 : 1;
      ++n_sig[sig];
      const double* qi = q_reg_sp.val_row(i);
      for (std::size_t r = 0; r < N_reg; ++r) {
        double dot = 0.0;
        const double* qr = qi + r * d_reg;
        const double* kr = k_reg + r * d_reg;
        for (std::size_t d = 0; d < d_reg; ++d) dot += qr[d] * kr[d];
        const double sv = -dot * inv_sqrt_dreg;
        s_mat[i * N_reg + r] = sv;
        if (sv > m_sr[sig * N_reg + r]) m_sr[sig * N_reg + r] = sv;
      }
    }

    // Compact Global Single-Token Jets: Z [3N+2, 1, 2*N_reg], N [3N+2, 1, 2*D_reg], V [3N+2, 1, 2*D_reg]
    core::jet::JetView<double> Z_jet = core::jet::make_arena_jet(arena, D, 1, 2 * N_reg, true);
    core::jet::JetView<double> N_jet = core::jet::make_arena_jet(arena, D, 1, 2 * D_reg, true);
    core::jet::JetView<double> V_jet = core::jet::make_arena_jet(arena, D, 1, 2 * D_reg, true);
    double* cross_wv = arena.alloc<double>(d_reg);

    for (std::size_t i = 0; i < N; ++i) {
      const std::size_t sig = (spins_[i] > 0.0) ? 0 : 1;
      const std::size_t p0 = ee_g.row_ptr[i];
      const std::size_t p1 = ee_g.row_ptr[i + 1];
      const std::size_t n_slots = 1 + (p1 - p0);
      const double* qlap_i = q_reg_sp.lap_row(i);
      const double* vval_i = v_reg_sp.val_row(i);
      const double* vlap_i = v_reg_sp.lap_row(i);

      for (std::size_t r = 0; r < N_reg; ++r) {
        const double w_ir = std::exp(s_mat[i * N_reg + r] - m_sr[sig * N_reg + r]);
        const double* kr = k_reg + r * d_reg;
        const double* vr = vval_i + r * d_reg;
        const double* vlr = vlap_i + r * d_reg;

        double lap_s = 0.0;
        const double* qlr = qlap_i + r * d_reg;
        for (std::size_t d = 0; d < d_reg; ++d) lap_s += qlr[d] * kr[d];
        lap_s *= -inv_sqrt_dreg;

        double ds_sq = 0.0;
        std::memset(cross_wv, 0, d_reg * sizeof(double));
        const std::size_t z_col = sig * N_reg + r;
        const std::size_t n_col0 = (sig * N_reg + r) * d_reg;

        for (std::size_t k = 0; k < n_slots; ++k) {
          const std::size_t slot = (k == 0) ? i : (N + p0 + k - 1);
          const std::size_t e = (k == 0) ? i : ee_g.col_idx[p0 + k - 1];
          for (std::size_t gamma = 0; gamma < 3; ++gamma) {
            const double* dq = q_reg_sp.jac_row(slot, gamma) + r * d_reg;
            const double* dv = v_reg_sp.jac_row(slot, gamma) + r * d_reg;
            double dot = 0.0;
            for (std::size_t d = 0; d < d_reg; ++d) dot += dq[d] * kr[d];
            const double ds = -dot * inv_sqrt_dreg;
            ds_sq += ds * ds;
            const double dw = w_ir * ds;

            const std::size_t ec = 3 * e + gamma;
            Z_jet.grad_ptr(ec)[z_col] += dw;
            double* n_grad = N_jet.grad_ptr(ec) + n_col0;
            for (std::size_t d = 0; d < d_reg; ++d) {
              n_grad[d] += dw * vr[d] + w_ir * dv[d];
              cross_wv[d] += dw * dv[d];
            }
          }
        }

        const double lap_w = w_ir * (lap_s + ds_sq);
        Z_jet.val_ptr()[z_col] += w_ir;
        Z_jet.lap_ptr()[z_col] += lap_w;
        double* n_val = N_jet.val_ptr() + n_col0;
        double* n_lap = N_jet.lap_ptr() + n_col0;
        for (std::size_t d = 0; d < d_reg; ++d) {
          n_val[d] += w_ir * vr[d];
          n_lap[d] += lap_w * vr[d] + w_ir * vlr[d] + 2.0 * cross_wv[d];
        }
      }
    }

    // Compact global quotient rule: V = N / Z
    for (std::size_t sig = 0; sig < 2; ++sig) {
      if (n_sig[sig] == 0) continue;
      for (std::size_t r = 0; r < N_reg; ++r) {
        const std::size_t z_col = sig * N_reg + r;
        const std::size_t n_col0 = (sig * N_reg + r) * d_reg;
        const double inv_Z = 1.0 / Z_jet.val_ptr()[z_col];
        const double L_Z = inv_Z * Z_jet.lap_ptr()[z_col];
        double* v_val = V_jet.val_ptr() + n_col0;
        double* v_lap = V_jet.lap_ptr() + n_col0;
        const double* n_val = N_jet.val_ptr() + n_col0;
        const double* n_lap = N_jet.lap_ptr() + n_col0;
        for (std::size_t d = 0; d < d_reg; ++d) {
          const double vv = inv_Z * n_val[d];
          v_val[d] = vv;
          v_lap[d] = inv_Z * n_lap[d] - L_Z * vv;
        }
        for (std::size_t ec = 0; ec < D; ++ec) {
          const double g_Z = inv_Z * Z_jet.grad_ptr(ec)[z_col];
          const double* n_grad = N_jet.grad_ptr(ec) + n_col0;
          double* v_grad = V_jet.grad_ptr(ec) + n_col0;
          for (std::size_t d = 0; d < d_reg; ++d) {
            const double dv = inv_Z * n_grad[d] - g_Z * v_val[d];
            v_grad[d] = dv;
            v_lap[d] -= 2.0 * g_Z * dv;
          }
        }
      }
    }

    // Global single-token 2-layer SiLU MLP + `reg_scale`
    core::jet::JetView<double> h_jet = core::jet::make_arena_jet(arena, D, 1, d_mlp, false);
    core::jet::linear_jet(V_jet,
                          core::ConstMatrixView(theta_.data() + lay_.reg.mlp_w1.off_w, 2 * D_reg, d_mlp),
                          theta_.data() + lay_.reg.mlp_w1.off_b, h_jet);
    core::jet::silu_jet(h_jet, h_jet);

    core::jet::JetView<double> y_jet = core::jet::make_arena_jet(arena, D, 1, 1, false);
    core::jet::linear_jet(h_jet,
                          core::ConstMatrixView(theta_.data() + lay_.reg.mlp_w2.off_w, d_mlp, 1),
                          nullptr, y_jet);

    const double gamma_reg = theta_[lay_.reg.reg_scale.off];
    j_val += gamma_reg * y_jet.val_ptr()[0];
    j_lap += gamma_reg * y_jet.lap_ptr()[0];
    for (std::size_t ec = 0; ec < D; ++ec) {
      j_grad[ec] += gamma_reg * y_jet.grad_ptr(ec)[0];
    }
  }

  // 7. Combine K determinants per state via exact signed logsumexp Forward-Laplacian
  const std::size_t K = cfg_.determinants;
  double* w_k = arena.alloc<double>(K);
  double* g_tmp_state = grad_log_abs_s_x_d.empty() ? arena.alloc<double>(D) : nullptr;
  for (std::size_t s = 0; s < num_states_; ++s) {
    const std::size_t k0 = s * K;
    double max_ld = -std::numeric_limits<double>::infinity();
    for (std::size_t k = 0; k < K; ++k) {
      if (signs_k[k0 + k] == 0.0) continue;  // zero dets carry no weight (matches GPU)
      if (logdets_k[k0 + k] > max_ld) max_ld = logdets_k[k0 + k];
    }
    double sum_s = 0.0;
    if (std::isfinite(max_ld)) {
      for (std::size_t k = 0; k < K; ++k) {
        if (signs_k[k0 + k] == 0.0) continue;
        sum_s += signs_k[k0 + k] * std::exp(logdets_k[k0 + k] - max_ld);
      }
    }
    if (!std::isfinite(sum_s)) sum_s = 0.0;  // NaN/inf guard -> zero-psi convention below
    const double sign = (sum_s > 0.0) ? 1.0 : ((sum_s < 0.0) ? -1.0 : 0.0);
    double log_out = (sum_s == 0.0) ? -std::numeric_limits<double>::infinity()
                                    : (std::log(std::abs(sum_s)) + max_ld);
    double* g_out = grad_log_abs_s_x_d.empty() ? g_tmp_state : grad_log_abs_s_x_d.row_ptr(s);
    std::memset(g_out, 0, D * sizeof(double));
    double lap_det = 0.0;

    if (sum_s != 0.0 && std::isfinite(max_ld)) {
      const double inv_sum = 1.0 / sum_s;
      for (std::size_t k = 0; k < K; ++k) {
        w_k[k] = (signs_k[k0 + k] == 0.0)
                     ? 0.0
                     : signs_k[k0 + k] * std::exp(logdets_k[k0 + k] - max_ld) * inv_sum;
      }
      double sum_w_g2 = 0.0;
      for (std::size_t k = 0; k < K; ++k) {
        if (signs_k[k0 + k] == 0.0) continue;  // singular det: dlog/llog may be non-finite
        const double wk = w_k[k];
        const double* dk = dlog_k + (k0 + k) * D;
        double gk2 = 0.0;
        for (std::size_t ec = 0; ec < D; ++ec) {
          g_out[ec] += wk * dk[ec];
          gk2 += dk[ec] * dk[ec];
        }
        lap_det += wk * llog_k[k0 + k];
        sum_w_g2 += wk * gk2;
      }
      double g_tot2 = 0.0;
      for (std::size_t ec = 0; ec < D; ++ec) g_tot2 += g_out[ec] * g_out[ec];
      lap_det += sum_w_g2 - g_tot2;
    }

    log_out += j_val;
    if (s < cfg_.state_scale.size()) log_out += cfg_.state_scale[s];
    for (std::size_t ec = 0; ec < D; ++ec) g_out[ec] += j_grad[ec];

    jets_out[s].psi = PsiVal{sign, log_out, false};
    jets_out[s].lap_log_abs = lap_det + j_lap;
    jets_out[s].lap_phase = 0.0;
  }
}

JetEvalResult FirNodusFormerWavefunction::eval_jet(core::ConstMatrixView R,
                                                   double* grad_log_abs_out,
                                                   double* grad_phase_out,
                                                   core::Arena& arena,
                                                   const double* metric_chol_LT) const {
  const std::size_t D = 3 * sys_.num_electrons();
  if (num_states_ == 1) {
    JetEvalResult res;
    core::MatrixView<double> g_mat =
        grad_log_abs_out ? core::MatrixView<double>(grad_log_abs_out, 1, D)
                         : core::MatrixView<double>{};
    core::MatrixView<double> gp_mat =
        grad_phase_out ? core::MatrixView<double>(grad_phase_out, 1, D)
                       : core::MatrixView<double>{};
    eval_states_jet(R, &res, g_mat, gp_mat, arena, metric_chol_LT);
    return res;
  }
  core::ArenaScope scope(arena);
  JetEvalResult* res = arena.alloc<JetEvalResult>(num_states_);
  core::MatrixView<double> g_mat = core::make_arena_matrix<double>(arena, num_states_, D, false);
  core::MatrixView<double> gp_mat =
      grad_phase_out ? core::make_arena_matrix<double>(arena, num_states_, D, true)
                     : core::MatrixView<double>{};
  eval_states_jet(R, res, g_mat, gp_mat, arena, metric_chol_LT);
  if (grad_log_abs_out) std::memcpy(grad_log_abs_out, g_mat.row_ptr(0), D * sizeof(double));
  if (grad_phase_out) std::memset(grad_phase_out, 0, D * sizeof(double));
  return res[0];
}

// =============================================================================
// Single-Pass Reverse-Mode VJP + Exact Sparse KFAC Statistics (§7.2)
// =============================================================================

void FirNodusFormerWavefunction::run_vjp_impl(
    core::ConstMatrixView R,
    bool orbitals_mode,
    std::vector<core::Tensor<double>>* orbitals_out,
    const std::function<void(const std::vector<core::Tensor<double>>&,
                             std::vector<core::Tensor<double>>&)>& make_orb_cot,
    PsiVal* states_out,
    core::MatrixView<double> dtheta_s_x_p,
    double* dtheta_orb_acc,
    KfacBlockAccumulator* kfac_acc,
    core::Arena& arena) const {
  core::ArenaScope scope(arena);
  const std::size_t N = sys_.num_electrons();
  const std::size_t na = sys_.num_atoms();
  const std::size_t d_g = cfg_.embed_dim;
  const std::size_t d_a = lay_.many_body_dim;
  const std::size_t d_qk = cfg_.num_heads * cfg_.qk_dim;
  const std::size_t k_tot = lay_.k_tot;
  const std::size_t rank = cfg_.lowrank_rank;
  const std::size_t n_dense = lay_.dense_steps.size();
  const double inv_sqrt_qk = 1.0 / std::sqrt(static_cast<double>(cfg_.qk_dim));
  const std::size_t d_in = lay_.feat_spec.d1_in + 1;
  const bool zora = cfg_.feature_layer.zora_features;
  const bool rescale = cfg_.feature_layer.rescale_inputs;
  const std::size_t d_atom = zora ? 8 : 4;

  core::ConstMatrixView R_ne3(R.data(), N, 3);
  core::ConstMatrixView atoms = atoms_tensor_.matrix_view();

  // ---------------- FORWARD PASS WITH ACTIVATION TAPE ----------------
  core::MatrixView<double> g0 = core::make_arena_matrix<double>(arena, N, d_g, false);
  // Materialize zero-filled sparse input matrix `[N, d1_in + 1]` only if KFAC is active
  core::MatrixView<double> feat_dense_kfac =
      (kfac_acc != nullptr) ? core::make_arena_matrix<double>(arena, N, d_in, true)
                            : core::MatrixView<double>{};
  eval_1e_embed_sparse_primal(lay_.feat_spec, spins_, R_ne3, atoms, cfg_.en_cutoff,
                              theta_.data() + lay_.embed.off_w, d_g, g0,
                              (kfac_acc != nullptr) ? &feat_dense_kfac : nullptr);

  // Sparse e-e graph + active unordered-edge 32-RBFs
  const SparseEEGraph ee_g = build_sparse_ee_graph(R_ne3, cfg_.ee_cutoff, arena);
  core::MatrixView<double> pair_f_u =
      (ee_g.E_u > 0) ? core::make_arena_matrix<double>(arena, ee_g.E_u, kPairFeatDim, true)
                     : core::MatrixView<double>{};
  double rbf16[kNumRbfPerSpin];
  for (std::size_t u = 0; u < ee_g.E_u; ++u) {
    eval_rbf_16(ee_g.upair_u_sq[u], rbf16);
    const std::size_t ch_off =
        (spins_[ee_g.upair_i[u]] * spins_[ee_g.upair_j[u]] > 0.0) ? 0 : kNumRbfPerSpin;
    std::memcpy(pair_f_u.row_ptr(u) + ch_off, rbf16, kNumRbfPerSpin * sizeof(double));
  }

  // Saved tapes per layer
  std::vector<core::MatrixView<double>> g_in_t(cfg_.num_layers);
  std::vector<std::vector<core::MatrixView<double>>> mlp_x(cfg_.num_layers);
  std::vector<std::vector<core::MatrixView<double>>> mlp_y(cfg_.num_layers);
  std::vector<core::MatrixView<double>> g_prenorm(cfg_.num_layers);
  std::vector<core::MatrixView<double>> g_post(cfg_.num_layers);

  // L0 attention tape
  core::MatrixView<double> q0 = core::make_arena_matrix<double>(arena, N, d_qk, false);
  core::MatrixView<double> k0 = core::make_arena_matrix<double>(arena, N, d_qk, false);
  core::MatrixView<double> v0 = core::make_arena_matrix<double>(arena, N, d_a, false);
  core::MatrixView<double> b0_u =
      (ee_g.E_u > 0) ? core::make_arena_matrix<double>(arena, ee_g.E_u, cfg_.num_heads, false)
                     : core::MatrixView<double>{};
  double* p0_self = arena.alloc<double>(cfg_.num_heads * N);
  double* p0_edge = (ee_g.E > 0) ? arena.alloc<double>(cfg_.num_heads * ee_g.E) : nullptr;
  core::MatrixView<double> a0_prenorm = core::make_arena_matrix<double>(arena, N, d_a, false);
  core::MatrixView<double> a_cur = core::make_arena_matrix<double>(arena, N, d_a, false);

  // Dense step tapes
  std::vector<core::MatrixView<double>> da_in(n_dense);
  std::vector<core::MatrixView<double>> dq_mat(n_dense), dk_mat(n_dense), dv_mat(n_dense);
  std::vector<double*> dp_self(n_dense, nullptr), dp_edge(n_dense, nullptr);
  std::vector<core::MatrixView<double>> da_after_attn(n_dense);
  std::vector<core::MatrixView<double>> dm_tanh(n_dense);
  std::vector<core::MatrixView<double>> da_prenorm(n_dense);

  core::MatrixView<double> g_cur = g0;
  std::size_t d_idx = 0;
  for (std::size_t t = 0; t < cfg_.num_layers; ++t) {
    g_in_t[t] = g_cur;
    const std::size_t n_mlp = lay_.mlp[t].size();
    mlp_x[t].resize(n_mlp);
    mlp_y[t].resize(n_mlp);
    core::MatrixView<double> z = g_cur;
    for (std::size_t p = 0; p < n_mlp; ++p) {
      mlp_x[t][p] = z;
      const LinearRef& mr = lay_.mlp[t][p];
      core::MatrixView<double> zn = core::make_arena_matrix<double>(arena, N, mr.out_dim, false);
      core::linalg::gemm(z, core::ConstMatrixView(theta_.data() + mr.off_w, mr.in_dim, mr.out_dim), zn);
      const double* bv = theta_.data() + mr.off_b;
      for (std::size_t i = 0; i < N; ++i) {
        double* r = zn.row_ptr(i);
        for (std::size_t c = 0; c < mr.out_dim; ++c) r[c] = std::tanh(r[c] + bv[c]);
      }
      mlp_y[t][p] = zn;
      z = zn;
    }

    g_prenorm[t] = core::make_arena_matrix<double>(arena, N, d_g, false);
    if (t == 0) {
      for (std::size_t i = 0; i < N * d_g; ++i) g_prenorm[t].data()[i] = g_cur.data()[i] + z.data()[i];
    } else {
      const double* gs = theta_.data() + lay_.g0_scale[t - 1].off;
      for (std::size_t i = 0; i < N; ++i) {
        for (std::size_t c = 0; c < d_g; ++c) {
          g_prenorm[t](i, c) = g_cur(i, c) + z(i, c) + gs[c] * g0(i, c);
        }
      }
    }
    if (cfg_.use_layer_norm) {
      g_post[t] = core::make_arena_matrix<double>(arena, N, d_g, false);
      apply_rmsnorm_primal(g_prenorm[t], theta_.data() + lay_.norm_g[t].off, g_post[t]);
    } else {
      g_post[t] = g_prenorm[t];
    }
    g_cur = g_post[t];

    if (t == 0) {
      const AttnL0Ref& a0 = lay_.attn_l0;
      core::linalg::gemm(g_cur, core::ConstMatrixView(theta_.data() + a0.q_w.off_w, d_g, d_qk), q0);
      core::linalg::scal(N * d_qk, inv_sqrt_qk, q0.data());
      core::linalg::gemm(g_cur, core::ConstMatrixView(theta_.data() + a0.k_w.off_w, d_g, d_qk), k0);
      core::linalg::gemm(g_cur, core::ConstMatrixView(theta_.data() + a0.v_w.off_w, d_g, d_a), v0);
      if (ee_g.E_u > 0) {
        core::linalg::gemm(pair_f_u,
                           core::ConstMatrixView(theta_.data() + a0.pair_w.off_w, kPairFeatDim, cfg_.num_heads),
                           b0_u);
      }
      eval_sparse_attention_primal(q0, k0, v0, b0_u, ee_g,
                                   cfg_.num_heads, cfg_.qk_dim, cfg_.heads_dim,
                                   a0_prenorm, /*accum_out=*/false, p0_self, p0_edge, arena);
      if (cfg_.use_layer_norm) {
        apply_rmsnorm_primal(a0_prenorm, theta_.data() + lay_.norm_a0.off, a_cur);
      } else {
        std::memcpy(a_cur.data(), a0_prenorm.data(), N * d_a * sizeof(double));
      }
    } else if (d_idx < n_dense && lay_.dense_steps[d_idx] == t) {
      da_in[d_idx] = core::make_arena_matrix<double>(arena, N, d_a, false);
      std::memcpy(da_in[d_idx].data(), a_cur.data(), N * d_a * sizeof(double));

      const DenseAttnRef& da = lay_.dense_attn[d_idx];
      dq_mat[d_idx] = core::make_arena_matrix<double>(arena, N, d_qk, false);
      dk_mat[d_idx] = core::make_arena_matrix<double>(arena, N, d_qk, false);
      dv_mat[d_idx] = core::make_arena_matrix<double>(arena, N, d_a, false);
      dp_self[d_idx] = arena.alloc<double>(cfg_.num_heads * N);
      dp_edge[d_idx] = (ee_g.E > 0) ? arena.alloc<double>(cfg_.num_heads * ee_g.E) : nullptr;

      core::linalg::gemm(g_cur, core::ConstMatrixView(theta_.data() + da.q_w.off_w, d_g, d_qk), dq_mat[d_idx]);
      core::linalg::gemm(core::linalg::Transpose::kNoTrans, core::linalg::Transpose::kNoTrans,
                         N, d_qk, d_a, 1.0, da_in[d_idx].data(), d_a, theta_.data() + da.q_w_a.off_w, d_qk,
                         1.0, dq_mat[d_idx].data(), d_qk);
      core::linalg::scal(N * d_qk, inv_sqrt_qk, dq_mat[d_idx].data());
      core::linalg::gemm(g_cur, core::ConstMatrixView(theta_.data() + da.k_w.off_w, d_g, d_qk), dk_mat[d_idx]);
      core::linalg::gemm(g_cur, core::ConstMatrixView(theta_.data() + da.v_w.off_w, d_g, d_a), dv_mat[d_idx]);
      if (ee_g.E_u > 0) {
        core::linalg::gemm(pair_f_u,
                           core::ConstMatrixView(theta_.data() + da.pair_w.off_w, kPairFeatDim, cfg_.num_heads),
                           b0_u);
      }

      da_after_attn[d_idx] = core::make_arena_matrix<double>(arena, N, d_a, false);
      std::memcpy(da_after_attn[d_idx].data(), da_in[d_idx].data(), N * d_a * sizeof(double));
      eval_sparse_attention_primal(dq_mat[d_idx], dk_mat[d_idx], dv_mat[d_idx], b0_u, ee_g,
                                   cfg_.num_heads, cfg_.qk_dim, cfg_.heads_dim,
                                   da_after_attn[d_idx], /*accum_out=*/true,
                                   dp_self[d_idx], dp_edge[d_idx], arena);

      const DenseMlpRef& dm = lay_.dense_mlp[d_idx];
      dm_tanh[d_idx] = core::make_arena_matrix<double>(arena, N, d_a, false);
      core::linalg::gemm(g_cur, core::ConstMatrixView(theta_.data() + dm.w_ga.off_w, d_g, d_a), dm_tanh[d_idx]);
      core::linalg::gemm(core::linalg::Transpose::kNoTrans, core::linalg::Transpose::kNoTrans,
                         N, d_a, d_a, 1.0, da_after_attn[d_idx].data(), d_a, theta_.data() + dm.w_aa.off_w, d_a,
                         1.0, dm_tanh[d_idx].data(), d_a);
      const double* ba = theta_.data() + dm.off_b_a;
      da_prenorm[d_idx] = core::make_arena_matrix<double>(arena, N, d_a, false);
      for (std::size_t i = 0; i < N; ++i) {
        for (std::size_t c = 0; c < d_a; ++c) {
          const double tv = std::tanh(dm_tanh[d_idx](i, c) + ba[c]);
          dm_tanh[d_idx](i, c) = tv;
          da_prenorm[d_idx](i, c) = da_after_attn[d_idx](i, c) + tv;
        }
      }
      if (cfg_.use_layer_norm) {
        apply_rmsnorm_primal(da_prenorm[d_idx], theta_.data() + lay_.dense_norm_a[d_idx].off, a_cur);
      } else {
        std::memcpy(a_cur.data(), da_prenorm[d_idx].data(), N * d_a * sizeof(double));
      }
      ++d_idx;
    }
  }

  // Orbital heads forward + cache pre-envelope linear outputs & envelopes
  const std::size_t n_ch = lay_.active_spin_counts.size();
  std::vector<core::MatrixView<double>> o1_lin(n_ch), env1_ch(n_ch), olr_lin(n_ch), envr_ch(n_ch);
  core::TensorView<double> a1e(arena.alloc<double>(k_tot * N * N), {k_tot, N, N});
  core::TensorView<double> plr(arena.alloc<double>(k_tot * N * rank), {k_tot, N, rank});

  for (std::size_t ch = 0; ch < n_ch; ++ch) {
    const std::size_t ns = lay_.active_spin_counts[ch];
    const std::size_t s0 = lay_.active_spin_offsets[ch];
    const std::size_t m1 = k_tot * N;
    const std::size_t mr = k_tot * rank;

    env1_ch[ch] = core::make_arena_matrix<double>(arena, ns, m1, false);
    for (std::size_t il = 0; il < ns; ++il) {
      eval_envelope_single_electron_fir(lay_.env_1e_spec, ch, theta_.data(),
                                        R_ne3.row_ptr(s0 + il), atoms, cfg_.envelope_cutoff,
                                        env1_ch[ch].row_ptr(il), arena);
    }
    o1_lin[ch] = core::make_arena_matrix<double>(arena, ns, m1, false);
    const LinearRef& o1 = lay_.orbital_1e[ch];
    core::linalg::gemm(core::ConstMatrixView(g_cur.row_ptr(s0), ns, d_g),
                       core::ConstMatrixView(theta_.data() + o1.off_w, d_g, m1), o1_lin[ch]);
    const double* b1 = o1.has_bias ? (theta_.data() + o1.off_b) : nullptr;
    for (std::size_t il = 0; il < ns; ++il) {
      for (std::size_t k = 0; k < k_tot; ++k) {
        for (std::size_t j = 0; j < N; ++j) {
          const std::size_t col = k * N + j;
          if (b1) o1_lin[ch](il, col) += b1[col];
          a1e(k, s0 + il, j) = o1_lin[ch](il, col) * env1_ch[ch](il, col);
        }
      }
    }

    envr_ch[ch] = core::make_arena_matrix<double>(arena, ns, mr, false);
    for (std::size_t il = 0; il < ns; ++il) {
      eval_envelope_single_electron_fir(lay_.env_lr_spec, ch, theta_.data(),
                                        R_ne3.row_ptr(s0 + il), atoms, cfg_.envelope_cutoff,
                                        envr_ch[ch].row_ptr(il), arena);
    }
    olr_lin[ch] = core::make_arena_matrix<double>(arena, ns, mr, false);
    const LinearRef& olr = lay_.orbital_lr[ch];
    core::linalg::gemm(core::ConstMatrixView(a_cur.row_ptr(s0), ns, d_a),
                       core::ConstMatrixView(theta_.data() + olr.off_w, d_a, mr), olr_lin[ch]);
    for (std::size_t il = 0; il < ns; ++il) {
      for (std::size_t k = 0; k < k_tot; ++k) {
        for (std::size_t r = 0; r < rank; ++r) {
          const std::size_t col = k * rank + r;
          plr(k, s0 + il, r) = olr_lin[ch](il, col) * envr_ch[ch](il, col);
        }
      }
    }
  }

  // Full matrices A = A_1e + P @ V
  const double* v_ptr = theta_.data() + lay_.off_lowrank_v;
  core::Tensor<double> full_orb({k_tot, N, N});
  std::memcpy(full_orb.data(), a1e.data(), k_tot * N * N * sizeof(double));
  for (std::size_t k = 0; k < k_tot; ++k) {
    core::linalg::gemm(core::linalg::Transpose::kNoTrans, core::linalg::Transpose::kNoTrans,
                       N, N, rank, 1.0, plr.data() + k * N * rank, rank,
                       v_ptr + k * rank * N, N, 1.0, full_orb.data() + k * N * N, N);
  }

  // Neural Pair Jastrow forward tape (log_psi mode only)
  SparseEEGraph jas_g;
  core::MatrixView<double> nj_u, nj_pctx, nj_h, nj_z;
  double nj_val = 0.0;
  if (!orbitals_mode && lay_.nj.enabled) {
    jas_g = lay_.share_ee_jastrow_graph
                ? ee_g
                : build_sparse_ee_graph(R_ne3, lay_.effective_jastrow_cutoff, arena);
    const std::size_t d_u = cfg_.pair_jastrow_ctx_dim;
    const std::size_t d_h = cfg_.pair_jastrow_hidden_dim;
    const std::size_t pair_in = kPairFeatDim + 2 * d_u;
    const double alpha = 1.0 / (cfg_.pair_jastrow_r0 * cfg_.pair_jastrow_r0);

    nj_u = core::make_arena_matrix<double>(arena, N, d_u, false);
    core::linalg::gemm(g_cur, core::ConstMatrixView(theta_.data() + lay_.nj.w_u.off_w, d_g, d_u), nj_u);

    if (jas_g.E_u > 0) {
      nj_pctx = core::make_arena_matrix<double>(arena, jas_g.E_u, pair_in, true);
      for (std::size_t e = 0; e < jas_g.E_u; ++e) {
        const std::size_t i = jas_g.upair_i[e];
        const std::size_t j = jas_g.upair_j[e];
        double* dst = nj_pctx.row_ptr(e);
        if (lay_.share_ee_jastrow_graph) {
          std::memcpy(dst, pair_f_u.row_ptr(e), kPairFeatDim * sizeof(double));
        } else {
          eval_rbf_16(jas_g.upair_u_sq[e], rbf16);
          const std::size_t ch_off = (spins_[i] * spins_[j] > 0.0) ? 0 : kNumRbfPerSpin;
          std::memcpy(dst + ch_off, rbf16, kNumRbfPerSpin * sizeof(double));
        }
        for (std::size_t c = 0; c < d_u; ++c) {
          dst[kPairFeatDim + c] = 0.5 * (nj_u(i, c) + nj_u(j, c));
          const double diff = nj_u(i, c) - nj_u(j, c);
          dst[kPairFeatDim + d_u + c] = 0.5 * diff * diff;
        }
      }
      nj_h = core::make_arena_matrix<double>(arena, jas_g.E_u, d_h, false);
      core::linalg::gemm(nj_pctx, core::ConstMatrixView(theta_.data() + lay_.nj.w1.off_w, pair_in, d_h), nj_h);
      const double* b1 = theta_.data() + lay_.nj.b1.off;
      for (std::size_t e = 0; e < jas_g.E_u; ++e) {
        for (std::size_t c = 0; c < d_h; ++c) nj_h(e, c) = std::tanh(nj_h(e, c) + b1[c]);
      }
      nj_z = core::make_arena_matrix<double>(arena, jas_g.E_u, 1, false);
      core::linalg::gemm(nj_h, core::ConstMatrixView(theta_.data() + lay_.nj.w2.off_w, d_h, 1), nj_z);
      for (std::size_t e = 0; e < jas_g.E_u; ++e) {
        const double d_u_val =
            (cfg_.pair_jastrow_scale / (1.0 + alpha * jas_g.upair_u_sq[e])) * jas_g.upair_c[e];
        nj_val += d_u_val * std::tanh(nj_z(e, 0));
      }
    }
  }

  // Register Jastrow forward tape (log_psi mode only)
  core::MatrixView<double> reg_q, reg_v;
  double* reg_w = nullptr;
  double* reg_Z = nullptr;
  double* reg_V_pool = nullptr;
  double* reg_h_pre = nullptr;
  double* reg_h_act = nullptr;
  std::size_t reg_n_sig[2] = {0, 0};
  double reg_y = 0.0;
  double reg_val = 0.0;
  if (!orbitals_mode && lay_.reg.enabled) {
    const std::size_t N_reg = lay_.reg.num_registers;
    const std::size_t d_reg = lay_.reg.register_dim;
    const std::size_t D_reg = N_reg * d_reg;
    const std::size_t d_mlp = lay_.reg.mlp_dim;
    const double inv_sqrt_dreg = 1.0 / std::sqrt(static_cast<double>(d_reg));

    reg_q = core::make_arena_matrix<double>(arena, N, D_reg, false);
    reg_v = core::make_arena_matrix<double>(arena, N, D_reg, false);
    core::linalg::gemm(g_cur, core::ConstMatrixView(theta_.data() + lay_.reg.w_gq.off_w, d_g, D_reg), reg_q);
    core::linalg::gemm(a_cur, core::ConstMatrixView(theta_.data() + lay_.reg.w_aq.off_w, d_a, D_reg),
                       reg_q, 1.0, 1.0);
    core::linalg::gemm(g_cur, core::ConstMatrixView(theta_.data() + lay_.reg.w_gv.off_w, d_g, D_reg), reg_v);
    core::linalg::gemm(a_cur, core::ConstMatrixView(theta_.data() + lay_.reg.w_av.off_w, d_a, D_reg),
                       reg_v, 1.0, 1.0);

    const double* k_reg = theta_.data() + lay_.reg.off_k_reg;
    double* s_mat = arena.alloc<double>(N * N_reg);
    double* m_sr = arena.alloc<double>(2 * N_reg);
    for (std::size_t i = 0; i < 2 * N_reg; ++i) m_sr[i] = -std::numeric_limits<double>::infinity();

    for (std::size_t i = 0; i < N; ++i) {
      const std::size_t sig = (spins_[i] > 0.0) ? 0 : 1;
      ++reg_n_sig[sig];
      const double* qi = reg_q.row_ptr(i);
      for (std::size_t r = 0; r < N_reg; ++r) {
        double dot = 0.0;
        for (std::size_t d = 0; d < d_reg; ++d) dot += qi[r * d_reg + d] * k_reg[r * d_reg + d];
        const double sv = -dot * inv_sqrt_dreg;
        s_mat[i * N_reg + r] = sv;
        if (sv > m_sr[sig * N_reg + r]) m_sr[sig * N_reg + r] = sv;
      }
    }

    reg_w = arena.alloc<double>(N * N_reg);
    reg_Z = arena.alloc_zero<double>(2 * N_reg);
    reg_V_pool = arena.alloc_zero<double>(2 * D_reg);
    for (std::size_t i = 0; i < N; ++i) {
      const std::size_t sig = (spins_[i] > 0.0) ? 0 : 1;
      const double* vi = reg_v.row_ptr(i);
      for (std::size_t r = 0; r < N_reg; ++r) {
        const double w = std::exp(s_mat[i * N_reg + r] - m_sr[sig * N_reg + r]);
        reg_w[i * N_reg + r] = w;
        reg_Z[sig * N_reg + r] += w;
        double* dst = reg_V_pool + (sig * N_reg + r) * d_reg;
        for (std::size_t d = 0; d < d_reg; ++d) dst[d] += w * vi[r * d_reg + d];
      }
    }
    for (std::size_t sig = 0; sig < 2; ++sig) {
      if (reg_n_sig[sig] == 0) continue;
      for (std::size_t r = 0; r < N_reg; ++r) {
        const double inv_Z = 1.0 / reg_Z[sig * N_reg + r];
        double* dst = reg_V_pool + (sig * N_reg + r) * d_reg;
        for (std::size_t d = 0; d < d_reg; ++d) dst[d] *= inv_Z;
      }
    }
    reg_h_pre = arena.alloc<double>(d_mlp);
    reg_h_act = arena.alloc<double>(d_mlp);
    reg_val = eval_reg_mlp_primal(lay_.reg, theta_.data(), reg_V_pool,
                                  reg_h_pre, reg_h_act, &reg_y, arena);
  }

  // Helper: safe `linear_vjp` wrapper that handles `dp == nullptr` and passes exact `has_bias` to KFAC
  auto call_linear_vjp = [&](core::ConstMatrixView X,
                             const LinearRef& lr,
                             core::ConstMatrixView dY,
                             core::MatrixView<double> dX,
                             double* dp,
                             bool accum_dx,
                             KfacBlockAccumulator* kfac_s) {
    core::ConstMatrixView W(theta_.data() + lr.off_w, lr.in_dim, lr.out_dim);
    core::MatrixView<double> dW =
        dp ? core::MatrixView<double>(dp + lr.off_w, lr.in_dim, lr.out_dim) : core::MatrixView<double>{};
    double* db = (dp && lr.has_bias) ? (dp + lr.off_b) : nullptr;
    core::vjp::linear_vjp(X, W, dY, dX, dW, db, /*accumulate_params=*/true, accum_dx);
    if (kfac_s != nullptr) {
      kfac_s->accumulate_dense(lr.blk_idx, X, lr.has_bias, dY, core::ConstMatrixView{});
    }
  };

  // ---------------- BACKWARD PASS HELPER ----------------
  auto run_backward = [&](const double* dA_k_n_n,
                          bool include_jastrows,
                          double* dp,
                          KfacBlockAccumulator* kfac_s) {
    core::ArenaScope bscope(arena);
    core::MatrixView<double> dg_cur = core::make_arena_matrix<double>(arena, N, d_g, true);
    core::MatrixView<double> da_cur = core::make_arena_matrix<double>(arena, N, d_a, true);

    // 1. Post-determinant Jastrows backward
    if (include_jastrows) {
      // 1a. Analytic `simple_ee`
      if (lay_.jas_spec.kind == JastrowKind::kSimpleEE) {
        eval_simple_ee_vjp_direct(lay_.jas_spec, theta_.data(), R_ne3, 1.0, dp, kfac_s);
      }

      // 1b. Cutoff-Sparse Neural Pair Jastrow (§5.2 & §7.2)
      if (lay_.nj.enabled) {
        const std::size_t d_u = cfg_.pair_jastrow_ctx_dim;
        const std::size_t d_h = cfg_.pair_jastrow_hidden_dim;
        const std::size_t pair_in = kPairFeatDim + 2 * d_u;
        const double alpha = 1.0 / (cfg_.pair_jastrow_r0 * cfg_.pair_jastrow_r0);

        core::MatrixView<double> du = core::make_arena_matrix<double>(arena, N, d_u, true);
        double* db1_local = arena.alloc_zero<double>(d_h);

        if (jas_g.E_u > 0) {
          core::MatrixView<double> dz_u = core::make_arena_matrix<double>(arena, jas_g.E_u, 1, false);
          for (std::size_t e = 0; e < jas_g.E_u; ++e) {
            const double d0 =
                (cfg_.pair_jastrow_scale / (1.0 + alpha * jas_g.upair_u_sq[e])) * jas_g.upair_c[e];
            const double tv = std::tanh(nj_z(e, 0));
            dz_u(e, 0) = d0 * (1.0 - tv * tv);
          }

          // w2 VJP (no KFAC inside linear_vjp; apply exact sparse KFAC scaling per §7.2)
          core::MatrixView<double> dh_u = core::make_arena_matrix<double>(arena, jas_g.E_u, d_h, false);
          core::MatrixView<double> dW2 =
              dp ? core::MatrixView<double>(dp + lay_.nj.w2.off_w, d_h, 1) : core::MatrixView<double>{};
          core::vjp::linear_vjp(nj_h, core::ConstMatrixView(theta_.data() + lay_.nj.w2.off_w, d_h, 1),
                                dz_u, dh_u, dW2, nullptr, true, false);

          const double sc_x =
              std::sqrt(2.0 * static_cast<double>(jas_g.E_u) / static_cast<double>(lay_.m_rep_jas));
          const double sc_dy =
              std::sqrt(static_cast<double>(jas_g.E_u) / (2.0 * static_cast<double>(lay_.m_rep_jas)));

          if (kfac_s != nullptr) {
            core::MatrixView<double> h_s = core::make_arena_matrix<double>(arena, jas_g.E_u, d_h, false);
            core::MatrixView<double> dz_s = core::make_arena_matrix<double>(arena, jas_g.E_u, 1, false);
            for (std::size_t idx = 0; idx < jas_g.E_u * d_h; ++idx) h_s.data()[idx] = sc_x * nj_h.data()[idx];
            for (std::size_t idx = 0; idx < jas_g.E_u; ++idx) dz_s.data()[idx] = sc_dy * dz_u.data()[idx];
            kfac_s->accumulate_dense(lay_.nj.w2.blk_idx, h_s, false, dz_s, core::ConstMatrixView{});
          }

          // tanh VJP
          core::vjp::tanh_vjp_from_output(nj_h.data(), dh_u.data(), dh_u.data(), jas_g.E_u * d_h, false);

          // Separate `neural_jastrow/b1` gradient & diagonal KFAC
          for (std::size_t e = 0; e < jas_g.E_u; ++e) {
            const double* dhr = dh_u.row_ptr(e);
            for (std::size_t c = 0; c < d_h; ++c) db1_local[c] += dhr[c];
          }
          if (dp != nullptr) core::linalg::axpy(d_h, 1.0, db1_local, dp + lay_.nj.b1.off);

          // w1 VJP (`has_bias = false`!) + exact sparse KFAC scaling per §7.2
          core::MatrixView<double> dpctx_u =
              core::make_arena_matrix<double>(arena, jas_g.E_u, pair_in, false);
          core::MatrixView<double> dW1 =
              dp ? core::MatrixView<double>(dp + lay_.nj.w1.off_w, pair_in, d_h)
                 : core::MatrixView<double>{};
          core::vjp::linear_vjp(nj_pctx,
                                core::ConstMatrixView(theta_.data() + lay_.nj.w1.off_w, pair_in, d_h),
                                dh_u, dpctx_u, dW1, nullptr, true, false);
          if (kfac_s != nullptr) {
            core::MatrixView<double> p_s =
                core::make_arena_matrix<double>(arena, jas_g.E_u, pair_in, false);
            core::MatrixView<double> dh_s =
                core::make_arena_matrix<double>(arena, jas_g.E_u, d_h, false);
            for (std::size_t idx = 0; idx < jas_g.E_u * pair_in; ++idx) {
              p_s.data()[idx] = sc_x * nj_pctx.data()[idx];
            }
            for (std::size_t idx = 0; idx < jas_g.E_u * d_h; ++idx) {
              dh_s.data()[idx] = sc_dy * dh_u.data()[idx];
            }
            kfac_s->accumulate_dense(lay_.nj.w1.blk_idx, p_s, false, dh_s, core::ConstMatrixView{});
          }

          // Scatter `dpctx_u` into `du [N, d_u]`
          for (std::size_t e = 0; e < jas_g.E_u; ++e) {
            const std::size_t i = jas_g.upair_i[e];
            const std::size_t j = jas_g.upair_j[e];
            for (std::size_t c = 0; c < d_u; ++c) {
              const double ds = dpctx_u(e, kPairFeatDim + c);
              const double dq = dpctx_u(e, kPairFeatDim + d_u + c);
              const double diff = nj_u(i, c) - nj_u(j, c);
              du(i, c) += 0.5 * ds + dq * diff;
              du(j, c) += 0.5 * ds - dq * diff;
            }
          }
        }
        // Always report `b1` diagonal (zero vector when `E_u == 0`) & run `w_u` 1e VJP (populates A even if `E_u == 0`)
        if (kfac_s != nullptr) {
          kfac_s->accumulate_diagonal(lay_.nj.b1.blk_idx, db1_local, nullptr, d_h);
        }
        call_linear_vjp(g_cur, lay_.nj.w_u, du, dg_cur, dp, /*accum_dx=*/true, kfac_s);
      }

      // 1c. FiRE O(N) Spin-Separated Global Register Cross-Attention Jastrow VJP (§5.3)
      if (lay_.reg.enabled) {
        const std::size_t N_reg = lay_.reg.num_registers;
        const std::size_t d_reg = lay_.reg.register_dim;
        const std::size_t D_reg = N_reg * d_reg;
        const std::size_t d_mlp = lay_.reg.mlp_dim;
        const double inv_sqrt_dreg = 1.0 / std::sqrt(static_cast<double>(d_reg));

        // 1. reg_scale
        const double d_reg_scale = reg_y;
        if (dp != nullptr) dp[lay_.reg.reg_scale.off] += d_reg_scale;
        if (kfac_s != nullptr) {
          kfac_s->accumulate_diagonal(lay_.reg.reg_scale.blk_idx, &d_reg_scale, nullptr, 1);
        }

        // 2. mlp_w2 (`DenseKronecker`, `repeat_count = 1`, `has_bias = false`)
        double dy_val = theta_[lay_.reg.reg_scale.off];
        core::ConstMatrixView dy_mat(&dy_val, 1, 1);
        core::ConstMatrixView h_act_mat(reg_h_act, 1, d_mlp);
        core::MatrixView<double> dh = core::make_arena_matrix<double>(arena, 1, d_mlp, false);
        call_linear_vjp(h_act_mat, lay_.reg.mlp_w2, dy_mat, dh, dp, /*accum_dx=*/false, kfac_s);

        // 3. SiLU VJP
        core::MatrixView<double> dh_pre = core::make_arena_matrix<double>(arena, 1, d_mlp, false);
        core::vjp::silu_vjp(reg_h_pre, dh.data(), dh_pre.data(), d_mlp, false);

        // 4. mlp_w1 (`DenseKronecker`, `repeat_count = 1`, `has_bias = true`)
        core::ConstMatrixView V_flat_mat(reg_V_pool, 1, 2 * D_reg);
        core::MatrixView<double> dV_flat = core::make_arena_matrix<double>(arena, 1, 2 * D_reg, false);
        call_linear_vjp(V_flat_mat, lay_.reg.mlp_w1, dh_pre, dV_flat, dp, /*accum_dx=*/false, kfac_s);

        // 5. Pooling VJP
        core::MatrixView<double> dq_reg = core::make_arena_matrix<double>(arena, N, D_reg, true);
        core::MatrixView<double> dv_reg = core::make_arena_matrix<double>(arena, N, D_reg, true);
        double* dk_reg_local = arena.alloc_zero<double>(D_reg);
        const double* k_reg = theta_.data() + lay_.reg.off_k_reg;

        double* mu_sr = arena.alloc_zero<double>(2 * N_reg);
        for (std::size_t sig = 0; sig < 2; ++sig) {
          if (reg_n_sig[sig] == 0) continue;
          for (std::size_t r = 0; r < N_reg; ++r) {
            const double* dV_sr = dV_flat.data() + (sig * N_reg + r) * d_reg;
            const double* V_sr = reg_V_pool + (sig * N_reg + r) * d_reg;
            double mu = 0.0;
            for (std::size_t d = 0; d < d_reg; ++d) mu += dV_sr[d] * V_sr[d];
            mu_sr[sig * N_reg + r] = mu;
          }
        }

        for (std::size_t i = 0; i < N; ++i) {
          const std::size_t sig = (spins_[i] > 0.0) ? 0 : 1;
          if (reg_n_sig[sig] == 0) continue;
          const double* qi = reg_q.row_ptr(i);
          const double* vi = reg_v.row_ptr(i);
          double* dqi = dq_reg.row_ptr(i);
          double* dvi = dv_reg.row_ptr(i);
          for (std::size_t r = 0; r < N_reg; ++r) {
            const double beta = reg_w[i * N_reg + r] / reg_Z[sig * N_reg + r];
            const double* dV_sr = dV_flat.data() + (sig * N_reg + r) * d_reg;
            const double* vr = vi + r * d_reg;
            const double* qr = qi + r * d_reg;
            const double* kr = k_reg + r * d_reg;
            double dot_dv = 0.0;
            for (std::size_t d = 0; d < d_reg; ++d) {
              dvi[r * d_reg + d] = beta * dV_sr[d];
              dot_dv += dV_sr[d] * vr[d];
            }
            const double ds = beta * (dot_dv - mu_sr[sig * N_reg + r]);
            const double coeff = -ds * inv_sqrt_dreg;
            for (std::size_t d = 0; d < d_reg; ++d) {
              dqi[r * d_reg + d] = coeff * kr[d];
              dk_reg_local[r * d_reg + d] += coeff * qr[d];
            }
          }
        }

        if (dp != nullptr) core::linalg::axpy(D_reg, 1.0, dk_reg_local, dp + lay_.reg.off_k_reg);
        if (kfac_s != nullptr) {
          kfac_s->accumulate_diagonal(lay_.reg.blk_k_reg, dk_reg_local, nullptr, D_reg);
        }

        // 6. Input projections (`w_gq`, `w_gv`, `w_aq`, `w_av`)
        call_linear_vjp(g_cur, lay_.reg.w_gq, dq_reg, dg_cur, dp, /*accum_dx=*/true, kfac_s);
        call_linear_vjp(g_cur, lay_.reg.w_gv, dv_reg, dg_cur, dp, /*accum_dx=*/true, kfac_s);
        call_linear_vjp(a_cur, lay_.reg.w_aq, dq_reg, da_cur, dp, /*accum_dx=*/true, kfac_s);
        call_linear_vjp(a_cur, lay_.reg.w_av, dv_reg, da_cur, dp, /*accum_dx=*/true, kfac_s);
      }
    }

    // 2. Low-rank orbital head backward: A = A_1e + P @ V
    double* dP_k_n_r = arena.alloc<double>(k_tot * N * rank);
    double* dV_local = kfac_s ? arena.alloc_zero<double>(k_tot * rank * N) : nullptr;
    for (std::size_t k = 0; k < k_tot; ++k) {
      const double* dAk = dA_k_n_n + k * N * N;
      const double* Pk = plr.data() + k * N * rank;
      const double* Vk = v_ptr + k * rank * N;
      core::linalg::gemm(core::linalg::Transpose::kNoTrans, core::linalg::Transpose::kTrans,
                         N, rank, N, 1.0, dAk, N, Vk, N, 0.0, dP_k_n_r + k * N * rank, rank);
      if (dV_local) {
        core::linalg::gemm(core::linalg::Transpose::kTrans, core::linalg::Transpose::kNoTrans,
                           rank, N, N, 1.0, Pk, rank, dAk, N, 0.0, dV_local + k * rank * N, N);
        if (dp) {
          core::linalg::axpy(rank * N, 1.0, dV_local + k * rank * N,
                             dp + lay_.off_lowrank_v + k * rank * N);
        }
      } else if (dp) {
        core::linalg::gemm(core::linalg::Transpose::kTrans, core::linalg::Transpose::kNoTrans,
                           rank, N, N, 1.0, Pk, rank, dAk, N, 1.0,
                           dp + lay_.off_lowrank_v + k * rank * N, N);
      }
    }
    if (kfac_s) {
      kfac_s->accumulate_diagonal(lay_.blk_lowrank_v, dV_local, nullptr, k_tot * rank * N);
    }

    // Per-channel envelope + orbital_1e / orbital_lr VJP
    for (std::size_t ch = 0; ch < n_ch; ++ch) {
      const std::size_t ns = lay_.active_spin_counts[ch];
      const std::size_t s0 = lay_.active_spin_offsets[ch];
      const std::size_t m1 = k_tot * N;
      const std::size_t mr = k_tot * rank;
      core::ConstMatrixView R_ch(R_ne3.row_ptr(s0), ns, 3);

      // 1e channel
      core::MatrixView<double> dY1 = core::make_arena_matrix<double>(arena, ns, m1, false);
      for (std::size_t il = 0; il < ns; ++il) {
        for (std::size_t k = 0; k < k_tot; ++k) {
          std::memcpy(dY1.row_ptr(il) + k * N, dA_k_n_n + (k * N + (s0 + il)) * N, N * sizeof(double));
        }
      }
      core::MatrixView<double> dX1 = core::make_arena_matrix<double>(arena, ns, m1, false);
      eval_envelope_channel_vjp_fir(lay_.env_1e_spec, ch, theta_.data(), R_ch, atoms,
                                    cfg_.envelope_cutoff, env1_ch[ch], o1_lin[ch], dY1,
                                    dX1, dp, kfac_s, arena);
      call_linear_vjp(core::ConstMatrixView(g_cur.row_ptr(s0), ns, d_g), lay_.orbital_1e[ch],
                      dX1, core::MatrixView<double>(dg_cur.row_ptr(s0), ns, d_g),
                      dp, /*accum_dx=*/true, kfac_s);

      // lr channel
      core::MatrixView<double> dYr = core::make_arena_matrix<double>(arena, ns, mr, false);
      for (std::size_t il = 0; il < ns; ++il) {
        for (std::size_t k = 0; k < k_tot; ++k) {
          std::memcpy(dYr.row_ptr(il) + k * rank, dP_k_n_r + (k * N + (s0 + il)) * rank,
                      rank * sizeof(double));
        }
      }
      core::MatrixView<double> dXr = core::make_arena_matrix<double>(arena, ns, mr, false);
      eval_envelope_channel_vjp_fir(lay_.env_lr_spec, ch, theta_.data(), R_ch, atoms,
                                    cfg_.envelope_cutoff, envr_ch[ch], olr_lin[ch], dYr,
                                    dXr, dp, kfac_s, arena);
      call_linear_vjp(core::ConstMatrixView(a_cur.row_ptr(s0), ns, d_a), lay_.orbital_lr[ch],
                      dXr, core::MatrixView<double>(da_cur.row_ptr(s0), ns, d_a),
                      dp, /*accum_dx=*/true, kfac_s);
    }

    // Precompute scaled directed-edge pair RBFs ONCE for `pair_w` KFAC (`E > 0`)
    core::MatrixView<double> P_dir_s;
    double pair_kfac_scale = 0.0;
    if (kfac_s != nullptr && ee_g.E > 0) {
      pair_kfac_scale =
          std::sqrt(static_cast<double>(ee_g.E) / static_cast<double>(lay_.m_rep_ee));
      P_dir_s = core::make_arena_matrix<double>(arena, ee_g.E, kPairFeatDim, false);
      for (std::size_t p = 0; p < ee_g.E; ++p) {
        const double* src = pair_f_u.row_ptr(ee_g.edge_to_upair[p]);
        double* dst = P_dir_s.row_ptr(p);
        for (std::size_t c = 0; c < kPairFeatDim; ++c) dst[c] = pair_kfac_scale * src[c];
      }
    }

    auto accum_pair_w_vjp = [&](const LinearRef& pw_ref, core::ConstMatrixView dB_dir) {
      if (ee_g.E == 0) return;
      if (dp != nullptr) {
        core::MatrixView<double> dB_u =
            core::make_arena_matrix<double>(arena, ee_g.E_u, cfg_.num_heads, true);
        for (std::size_t p = 0; p < ee_g.E; ++p) {
          const std::size_t u = ee_g.edge_to_upair[p];
          const double* src = dB_dir.row_ptr(p);
          double* dst = dB_u.row_ptr(u);
          for (std::size_t h = 0; h < cfg_.num_heads; ++h) dst[h] += src[h];
        }
        core::MatrixView<double> dW(dp + pw_ref.off_w, kPairFeatDim, cfg_.num_heads);
        core::linalg::gemm(pair_f_u, dB_u, dW, 1.0, 1.0,
                           core::linalg::Transpose::kTrans, core::linalg::Transpose::kNoTrans);
      }
      if (kfac_s != nullptr) {
        core::MatrixView<double> dB_dir_s =
            core::make_arena_matrix<double>(arena, ee_g.E, cfg_.num_heads, false);
        for (std::size_t idx = 0; idx < ee_g.E * cfg_.num_heads; ++idx) {
          dB_dir_s.data()[idx] = pair_kfac_scale * dB_dir.data()[idx];
        }
        kfac_s->accumulate_dense(pw_ref.blk_idx, P_dir_s, false, dB_dir_s, core::ConstMatrixView{});
      }
    };

    // 3. Backbone backward (t = num_layers - 1 .. 0)
    core::MatrixView<double> dg0_acc = core::make_arena_matrix<double>(arena, N, d_g, true);
    core::MatrixView<double> dQ = core::make_arena_matrix<double>(arena, N, d_qk, false);
    core::MatrixView<double> dK = core::make_arena_matrix<double>(arena, N, d_qk, false);
    core::MatrixView<double> dV = core::make_arena_matrix<double>(arena, N, d_a, false);
    core::MatrixView<double> dB_dir =
        (ee_g.E > 0) ? core::make_arena_matrix<double>(arena, ee_g.E, cfg_.num_heads, false)
                     : core::MatrixView<double>{};
    core::MatrixView<double> d_tmp_a = core::make_arena_matrix<double>(arena, N, d_a, false);
    core::MatrixView<double> d_tmp_g = core::make_arena_matrix<double>(arena, N, d_g, false);

    std::size_t rev_d = n_dense;
    for (std::size_t ti = cfg_.num_layers; ti-- > 0;) {
      if (rev_d > 0 && lay_.dense_steps[rev_d - 1] == ti) {
        const std::size_t d = --rev_d;
        if (cfg_.use_layer_norm) {
          apply_rmsnorm_vjp(da_prenorm[d], theta_.data() + lay_.dense_norm_a[d].off,
                            da_cur, d_tmp_a, dp ? (dp + lay_.dense_norm_a[d].off) : nullptr,
                            false, kfac_s, lay_.dense_norm_a[d].blk_idx, arena);
          std::memcpy(da_cur.data(), d_tmp_a.data(), N * d_a * sizeof(double));
        }

        core::vjp::tanh_vjp_from_output(dm_tanh[d].data(), da_cur.data(), d_tmp_a.data(), N * d_a, false);
        const DenseMlpRef& dm = lay_.dense_mlp[d];
        call_linear_vjp(g_post[ti], dm.w_ga, d_tmp_a, dg_cur, dp, /*accum_dx=*/true, kfac_s);
        call_linear_vjp(da_after_attn[d], dm.w_aa, d_tmp_a, da_cur, dp, /*accum_dx=*/true, kfac_s);

        std::memset(dQ.data(), 0, N * d_qk * sizeof(double));
        std::memset(dK.data(), 0, N * d_qk * sizeof(double));
        std::memset(dV.data(), 0, N * d_a * sizeof(double));
        if (ee_g.E > 0) std::memset(dB_dir.data(), 0, ee_g.E * cfg_.num_heads * sizeof(double));
        eval_sparse_attention_vjp(dq_mat[d], dk_mat[d], dv_mat[d], dp_self[d], dp_edge[d], ee_g,
                                  da_cur, cfg_.num_heads, cfg_.qk_dim, cfg_.heads_dim,
                                  dQ, dK, dV, dB_dir, arena);
        core::linalg::scal(N * d_qk, inv_sqrt_qk, dQ.data());
        const DenseAttnRef& da = lay_.dense_attn[d];
        call_linear_vjp(g_post[ti], da.q_w, dQ, dg_cur, dp, /*accum_dx=*/true, kfac_s);
        call_linear_vjp(da_in[d], da.q_w_a, dQ, da_cur, dp, /*accum_dx=*/true, kfac_s);
        call_linear_vjp(g_post[ti], da.k_w, dK, dg_cur, dp, /*accum_dx=*/true, kfac_s);
        call_linear_vjp(g_post[ti], da.v_w, dV, dg_cur, dp, /*accum_dx=*/true, kfac_s);
        accum_pair_w_vjp(da.pair_w, dB_dir);
      } else if (ti == 0) {
        if (cfg_.use_layer_norm) {
          apply_rmsnorm_vjp(a0_prenorm, theta_.data() + lay_.norm_a0.off,
                            da_cur, d_tmp_a, dp ? (dp + lay_.norm_a0.off) : nullptr,
                            false, kfac_s, lay_.norm_a0.blk_idx, arena);
          std::memcpy(da_cur.data(), d_tmp_a.data(), N * d_a * sizeof(double));
        }
        std::memset(dQ.data(), 0, N * d_qk * sizeof(double));
        std::memset(dK.data(), 0, N * d_qk * sizeof(double));
        std::memset(dV.data(), 0, N * d_a * sizeof(double));
        if (ee_g.E > 0) std::memset(dB_dir.data(), 0, ee_g.E * cfg_.num_heads * sizeof(double));
        eval_sparse_attention_vjp(q0, k0, v0, p0_self, p0_edge, ee_g,
                                  da_cur, cfg_.num_heads, cfg_.qk_dim, cfg_.heads_dim,
                                  dQ, dK, dV, dB_dir, arena);
        core::linalg::scal(N * d_qk, inv_sqrt_qk, dQ.data());
        const AttnL0Ref& a0 = lay_.attn_l0;
        call_linear_vjp(g_post[0], a0.q_w, dQ, dg_cur, dp, /*accum_dx=*/true, kfac_s);
        call_linear_vjp(g_post[0], a0.k_w, dK, dg_cur, dp, /*accum_dx=*/true, kfac_s);
        call_linear_vjp(g_post[0], a0.v_w, dV, dg_cur, dp, /*accum_dx=*/true, kfac_s);
        accum_pair_w_vjp(a0.pair_w, dB_dir);
      }

      if (cfg_.use_layer_norm) {
        apply_rmsnorm_vjp(g_prenorm[ti], theta_.data() + lay_.norm_g[ti].off,
                          dg_cur, d_tmp_g, dp ? (dp + lay_.norm_g[ti].off) : nullptr,
                          false, kfac_s, lay_.norm_g[ti].blk_idx, arena);
        std::memcpy(dg_cur.data(), d_tmp_g.data(), N * d_g * sizeof(double));
      }

      if (ti > 0) {
        const ScaleRef& gsr = lay_.g0_scale[ti - 1];
        const double* gs = theta_.data() + gsr.off;
        double* dgs_local = kfac_s ? arena.alloc_zero<double>(d_g) : nullptr;
        for (std::size_t i = 0; i < N; ++i) {
          for (std::size_t c = 0; c < d_g; ++c) {
            const double dg_ic = dg_cur(i, c);
            const double ds = dg_ic * g0(i, c);
            if (dp) dp[gsr.off + c] += ds;
            if (dgs_local) dgs_local[c] += ds;
            dg0_acc(i, c) += dg_ic * gs[c];
          }
        }
        if (kfac_s) kfac_s->accumulate_diagonal(gsr.blk_idx, dgs_local, nullptr, d_g);
      }

      core::MatrixView<double> dz = core::make_arena_matrix<double>(arena, N, d_g, false);
      std::memcpy(dz.data(), dg_cur.data(), N * d_g * sizeof(double));
      for (std::size_t pi = lay_.mlp[ti].size(); pi-- > 0;) {
        const LinearRef& mr = lay_.mlp[ti][pi];
        core::vjp::tanh_vjp_from_output(mlp_y[ti][pi].data(), dz.data(), dz.data(), N * mr.out_dim, false);
        core::MatrixView<double> dz_prev =
            (pi == 0) ? dg_cur : core::make_arena_matrix<double>(arena, N, mr.in_dim, false);
        call_linear_vjp(mlp_x[ti][pi], mr, dz, dz_prev, dp, /*accum_dx=*/(pi == 0), kfac_s);
        dz = dz_prev;
      }
    }

    // 4. Add accumulated g0 gradient & sparse `layers/embed` backward
    for (std::size_t i = 0; i < N * d_g; ++i) dg_cur.data()[i] += dg0_acc.data()[i];
    if (dp != nullptr) {
      double* dW_emb = dp + lay_.embed.off_w;
      double* dW_spin = dW_emb + lay_.feat_spec.d1_in * d_g;
      const bool use_en_cut = (cfg_.en_cutoff > 0.0);
      double f_im[8];
      for (std::size_t i = 0; i < N; ++i) {
        const double* dgr = dg_cur.row_ptr(i);
        const double si = spins_[i];
        for (std::size_t c = 0; c < d_g; ++c) dW_spin[c] += si * dgr[c];
        const double rx = R_ne3(i, 0), ry = R_ne3(i, 1), rz = R_ne3(i, 2);
        for (std::size_t m = 0; m < na; ++m) {
          const double v[3] = {rx - atoms(m, 0), ry - atoms(m, 1), rz - atoms(m, 2)};
          const double u = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
          double w_cut = 1.0, dw = 0.0, d2w = 0.0;
          if (use_en_cut && !eval_p4_cutoff_u(u, cfg_.en_cutoff, w_cut, dw, d2w)) continue;
          const double r = std::sqrt(u);
          const double z_sc = (m < lay_.feat_spec.z_scale.size()) ? lay_.feat_spec.z_scale[m] : 1.0;
          eval_atom_1e_raw_primal(v, r, rescale, zora, z_sc, f_im);
          if (use_en_cut) {
            for (std::size_t a = 0; a < d_atom; ++a) f_im[a] *= w_cut;
          }
          double* dW_m = dW_emb + (m * d_atom) * d_g;
          for (std::size_t a = 0; a < d_atom; ++a) {
            const double fa = f_im[a];
            double* dwa = dW_m + a * d_g;
            for (std::size_t c = 0; c < d_g; ++c) dwa[c] += fa * dgr[c];
          }
        }
      }
    }
    if (kfac_s != nullptr) {
      kfac_s->accumulate_dense(lay_.embed.blk_idx, feat_dense_kfac, false, dg_cur,
                               core::ConstMatrixView{});
    }
  };

  if (orbitals_mode) {
    orbitals_out->clear();
    orbitals_out->push_back(std::move(full_orb));
    if (!make_orb_cot || dtheta_orb_acc == nullptr) return;
    std::vector<core::Tensor<double>> cot;
    cot.emplace_back(std::vector<std::size_t>{k_tot, N, N});
    make_orb_cot(*orbitals_out, cot);
    run_backward(cot[0].data(), /*include_jastrows=*/false, dtheta_orb_acc, nullptr);
    return;
  }

  // Log-psi mode: slogdet + A^{-1} for all k_tot matrices
  double* signs_k = arena.alloc<double>(k_tot);
  double* logdets_k = arena.alloc<double>(k_tot);
  double* ainv_k = arena.alloc<double>(k_tot * N * N);
  for (std::size_t k = 0; k < k_tot; ++k) {
    core::ConstMatrixView Ak(full_orb.data() + k * N * N, N, N);
    core::MatrixView<double> Invk(ainv_k + k * N * N, N, N);
    const auto sd = core::linalg::slogdet_and_inv(Ak, Invk, &arena);
    signs_k[k] = sd.sign;
    logdets_k[k] = sd.logabsdet;
  }

  double j_total = nj_val + reg_val;
  if (lay_.jas_spec.kind == JastrowKind::kSimpleEE) {
    j_total += eval_simple_ee_direct(lay_.jas_spec, theta_.data(), R_ne3);
  }

  const std::size_t K = cfg_.determinants;
  const std::size_t P = theta_.size();
  double* dA_buf = arena.alloc<double>(k_tot * N * N);

  for (std::size_t s = 0; s < num_states_; ++s) {
    const std::size_t k0 = s * K;
    double max_ld = -std::numeric_limits<double>::infinity();
    for (std::size_t k = 0; k < K; ++k) {
      if (signs_k[k0 + k] == 0.0) continue;  // zero dets carry no weight (matches GPU)
      if (logdets_k[k0 + k] > max_ld) max_ld = logdets_k[k0 + k];
    }
    double sum = 0.0;
    if (std::isfinite(max_ld)) {
      for (std::size_t k = 0; k < K; ++k) {
        if (signs_k[k0 + k] == 0.0) continue;
        sum += signs_k[k0 + k] * std::exp(logdets_k[k0 + k] - max_ld);
      }
    }
    if (!std::isfinite(sum)) sum = 0.0;  // NaN/inf guard -> zero-psi convention below
    const double sign = (sum > 0.0) ? 1.0 : ((sum < 0.0) ? -1.0 : 0.0);
    double log_out = (sum == 0.0) ? -std::numeric_limits<double>::infinity()
                                  : (std::log(std::abs(sum)) + max_ld);
    log_out += j_total;
    if (s < cfg_.state_scale.size()) log_out += cfg_.state_scale[s];
    states_out[s] = PsiVal{sign, log_out, false};

    double* dp_s = dtheta_s_x_p.empty() ? nullptr : dtheta_s_x_p.row_ptr(s);
    if (dp_s != nullptr) std::memset(dp_s, 0, P * sizeof(double));
    std::memset(dA_buf, 0, k_tot * N * N * sizeof(double));

    if (sum != 0.0 && std::isfinite(max_ld)) {
      const double inv_sum = 1.0 / sum;
      for (std::size_t k = 0; k < K; ++k) {
        if (signs_k[k0 + k] == 0.0) continue;  // dA_k stays zero (memset above)
        const double wk = signs_k[k0 + k] * std::exp(logdets_k[k0 + k] - max_ld) * inv_sum;
        const double* inv_mat = ainv_k + (k0 + k) * N * N;
        double* dA_k = dA_buf + (k0 + k) * N * N;
        for (std::size_t i = 0; i < N; ++i) {
          for (std::size_t j = 0; j < N; ++j) dA_k[i * N + j] = wk * inv_mat[j * N + i];
        }
      }
    }
    KfacBlockAccumulator* kfac_s = (s == 0) ? kfac_acc : nullptr;
    run_backward(dA_buf, /*include_jastrows=*/true, dp_s, kfac_s);
  }
}

void FirNodusFormerWavefunction::eval_orbitals_vjp(
    core::ConstMatrixView R,
    std::vector<core::Tensor<double>>& orbitals_out,
    const std::function<void(const std::vector<core::Tensor<double>>&,
                             std::vector<core::Tensor<double>>&)>& make_cotangent,
    double* dtheta_acc,
    core::Arena& arena) const {
  run_vjp_impl(R, /*orbitals_mode=*/true, &orbitals_out, make_cotangent,
               nullptr, core::MatrixView<double>{}, dtheta_acc, nullptr, arena);
}

void FirNodusFormerWavefunction::eval_states_param_grad(core::ConstMatrixView R,
                                                         PsiVal* states_out,
                                                         core::MatrixView<double> dtheta_log_abs_s_x_p,
                                                         core::MatrixView<double> dtheta_phase_s_x_p,
                                                         core::Arena& arena,
                                                         KfacBlockAccumulator* kfac_acc) const {
  if (!dtheta_phase_s_x_p.empty()) dtheta_phase_s_x_p.set_zero();
  run_vjp_impl(R, /*orbitals_mode=*/false, nullptr, {},
               states_out, dtheta_log_abs_s_x_p, nullptr, kfac_acc, arena);
}

PsiVal FirNodusFormerWavefunction::eval_param_grad(core::ConstMatrixView R,
                                                   double* dtheta_log_abs_out,
                                                   double* dtheta_phase_out,
                                                   core::Arena& arena,
                                                   KfacBlockAccumulator* kfac_acc) const {
  const std::size_t P = theta_.size();
  if (dtheta_phase_out != nullptr) std::memset(dtheta_phase_out, 0, P * sizeof(double));
  if (num_states_ == 1) {
    PsiVal out;
    core::MatrixView<double> d_mat =
        dtheta_log_abs_out ? core::MatrixView<double>(dtheta_log_abs_out, 1, P)
                           : core::MatrixView<double>{};
    eval_states_param_grad(R, &out, d_mat, core::MatrixView<double>{}, arena, kfac_acc);
    return out;
  }
  core::ArenaScope scope(arena);
  PsiVal* states = arena.alloc<PsiVal>(num_states_);
  core::MatrixView<double> d_mat =
      dtheta_log_abs_out ? core::make_arena_matrix<double>(arena, num_states_, P, true)
                         : core::MatrixView<double>{};
  eval_states_param_grad(R, states, d_mat, core::MatrixView<double>{}, arena, kfac_acc);
  if (dtheta_log_abs_out != nullptr) {
    std::memcpy(dtheta_log_abs_out, d_mat.row_ptr(0), P * sizeof(double));
  }
  return states[0];
}

// =============================================================================
// Exact CPU Single-Electron Woodbury Low-Rank Updates (§6.2)
// =============================================================================

namespace {

// Find spin channel `ch` such that `active_spin_offsets[ch] <= i < offset + count`.
inline std::size_t find_spin_channel(const FirNodusFormerWavefunction::Layout& lay,
                                     std::size_t i) noexcept {
  for (std::size_t ch = 0; ch < lay.active_spin_counts.size(); ++ch) {
    const std::size_t s0 = lay.active_spin_offsets[ch];
    if (i >= s0 && i < s0 + lay.active_spin_counts[ch]) return ch;
  }
  return 0;
}

// Refresh register Jastrow reference shift `m_ref`, `w_ref`, `z_ref`, `Z_ref`, `N_ref` for spin `sig`.
inline void refresh_reg_spin_cache(FirNodusFormerSingleElectronState& st,
                                   const std::vector<double>& spins,
                                   std::size_t sig,
                                   std::size_t N_reg,
                                   std::size_t d_reg) noexcept {
  const std::size_t N = spins.size();
  const std::size_t D_reg = N_reg * d_reg;
  if (st.spin_counts[sig] == 0) {
    for (std::size_t r = 0; r < N_reg; ++r) {
      st.reg_m_ref[sig * N_reg + r] = 0.0;
      st.reg_Z_ref[sig * N_reg + r] = 0.0;
    }
    std::memset(st.reg_N_ref.data() + sig * D_reg, 0, D_reg * sizeof(double));
    return;
  }
  for (std::size_t r = 0; r < N_reg; ++r) {
    st.reg_m_ref[sig * N_reg + r] = -std::numeric_limits<double>::infinity();
    st.reg_Z_ref[sig * N_reg + r] = 0.0;
  }
  std::memset(st.reg_N_ref.data() + sig * D_reg, 0, D_reg * sizeof(double));

  for (std::size_t i = 0; i < N; ++i) {
    if (((spins[i] > 0.0) ? 0u : 1u) != sig) continue;
    for (std::size_t r = 0; r < N_reg; ++r) {
      const double sv = st.reg_s[i * N_reg + r];
      if (sv > st.reg_m_ref[sig * N_reg + r]) st.reg_m_ref[sig * N_reg + r] = sv;
    }
  }
  for (std::size_t i = 0; i < N; ++i) {
    if (((spins[i] > 0.0) ? 0u : 1u) != sig) continue;
    for (std::size_t r = 0; r < N_reg; ++r) {
      const double w = std::exp(st.reg_s[i * N_reg + r] - st.reg_m_ref[sig * N_reg + r]);
      st.reg_w_ref[i * N_reg + r] = w;
      st.reg_Z_ref[sig * N_reg + r] += w;
      const double* vr = st.reg_v.data() + i * D_reg + r * d_reg;
      double* zr = st.reg_z_ref.data() + i * D_reg + r * d_reg;
      double* nr = st.reg_N_ref.data() + (sig * N_reg + r) * d_reg;
      for (std::size_t d = 0; d < d_reg; ++d) {
        const double z = w * vr[d];
        zr[d] = z;
        nr[d] += z;
      }
    }
  }
}

// Evaluate neural pair Jastrow sum over a list of pairs `(iota, j)` for `j in nbrs`.
double eval_neural_pairs_for_electron(const FirNodusFormerConfig& cfg,
                                      const FirNodusFormerWavefunction::Layout& lay,
                                      const double* theta,
                                      const std::vector<double>& spins,
                                      const double* pos_iota,
                                      core::ConstMatrixView R_base,
                                      std::size_t iota,
                                      const double* u_iota,
                                      core::ConstMatrixView u_base,
                                      const std::vector<std::size_t>& nbrs,
                                      core::Arena& arena) noexcept {
  const std::size_t n_p = nbrs.size();
  if (n_p == 0) return 0.0;
  core::ArenaScope scope(arena);

  const std::size_t d_u = cfg.pair_jastrow_ctx_dim;
  const std::size_t d_h = cfg.pair_jastrow_hidden_dim;
  const std::size_t pair_in = kPairFeatDim + 2 * d_u;
  const double alpha = 1.0 / (cfg.pair_jastrow_r0 * cfg.pair_jastrow_r0);
  const double cutoff = lay.effective_jastrow_cutoff;

  core::MatrixView<double> pctx = core::make_arena_matrix<double>(arena, n_p, pair_in, true);
  double* d_damp = arena.alloc<double>(n_p);
  double rbf16[kNumRbfPerSpin];

  for (std::size_t idx = 0; idx < n_p; ++idx) {
    const std::size_t j = nbrs[idx];
    const double vx = R_base(j, 0) - pos_iota[0];
    const double vy = R_base(j, 1) - pos_iota[1];
    const double vz = R_base(j, 2) - pos_iota[2];
    const double u_sq = vx * vx + vy * vy + vz * vz;
    double gc = 0.0, dg = 0.0, d2g = 0.0;
    eval_p4_cutoff_u(u_sq, cutoff, gc, dg, d2g);
    d_damp[idx] = (cfg.pair_jastrow_scale / (1.0 + alpha * u_sq)) * gc;

    eval_rbf_16(u_sq, rbf16);
    double* dst = pctx.row_ptr(idx);
    const std::size_t ch_off = (spins[iota] * spins[j] > 0.0) ? 0 : kNumRbfPerSpin;
    std::memcpy(dst + ch_off, rbf16, kNumRbfPerSpin * sizeof(double));
    const double* uj = u_base.row_ptr(j);
    for (std::size_t c = 0; c < d_u; ++c) {
      dst[kPairFeatDim + c] = 0.5 * (u_iota[c] + uj[c]);
      const double diff = u_iota[c] - uj[c];
      dst[kPairFeatDim + d_u + c] = 0.5 * diff * diff;
    }
  }

  core::MatrixView<double> h_mat = core::make_arena_matrix<double>(arena, n_p, d_h, false);
  core::linalg::gemm(pctx, core::ConstMatrixView(theta + lay.nj.w1.off_w, pair_in, d_h), h_mat);
  const double* b1 = theta + lay.nj.b1.off;
  for (std::size_t idx = 0; idx < n_p; ++idx) {
    double* hr = h_mat.row_ptr(idx);
    for (std::size_t c = 0; c < d_h; ++c) hr[c] = std::tanh(hr[c] + b1[c]);
  }
  core::MatrixView<double> z_mat = core::make_arena_matrix<double>(arena, n_p, 1, false);
  core::linalg::gemm(h_mat, core::ConstMatrixView(theta + lay.nj.w2.off_w, d_h, 1), z_mat);

  double sum = 0.0;
  for (std::size_t idx = 0; idx < n_p; ++idx) sum += d_damp[idx] * std::tanh(z_mat(idx, 0));
  return sum;
}

// Compute incremental single-electron move for `elec_idx` -> `new_pos`.
// If `commit == false`: writes state ratios into `ratios_s_out[0..S-1]` without mutating `st`.
// If `commit == true`: updates `st` in-place (Woodbury inverse update + periodic refresh).
void run_single_electron_woodbury(const SystemSpec& sys,
                                  const FirNodusFormerConfig& cfg,
                                  const FirNodusFormerWavefunction::Layout& lay,
                                  const std::vector<double>& theta,
                                  const std::vector<double>& spins,
                                  core::ConstMatrixView atoms,
                                  FirNodusFormerSingleElectronState& st,
                                  std::size_t iota,
                                  const double* new_pos,
                                  bool commit,
                                  PsiVal* ratios_s_out,
                                  core::Arena& arena) {
  core::ArenaScope scope(arena);
  const std::size_t N = sys.num_electrons();
  const std::size_t d_g = cfg.embed_dim;
  const std::size_t d_a = lay.many_body_dim;
  const std::size_t d_qk = cfg.num_heads * cfg.qk_dim;
  const std::size_t H = cfg.num_heads;
  const std::size_t qk_dim = cfg.qk_dim;
  const std::size_t v_dim = cfg.heads_dim;
  const std::size_t k_tot = lay.k_tot;
  const std::size_t rank = cfg.lowrank_rank;
  const std::size_t n_dense = lay.dense_steps.size();
  const double inv_sqrt_qk = 1.0 / std::sqrt(static_cast<double>(qk_dim));
  core::ConstMatrixView R_base = st.positions.matrix_view();

  // 1. Find new e-e neighbors of `iota` and build affected row set `U = {iota} U N_old(iota) U N_new(iota)`
  std::vector<std::size_t> nbrs_iota_new;
  nbrs_iota_new.reserve(st.ee_nbrs[iota].size() + 8);
  std::uint8_t* is_new_nbr = arena.alloc_zero<std::uint8_t>(N);
  for (std::size_t j = 0; j < N; ++j) {
    if (j == iota) continue;
    const double vx = R_base(j, 0) - new_pos[0];
    const double vy = R_base(j, 1) - new_pos[1];
    const double vz = R_base(j, 2) - new_pos[2];
    const double u_sq = vx * vx + vy * vy + vz * vz;
    double gc = 0.0, dg = 0.0, d2g = 0.0;
    if (eval_p4_cutoff_u(u_sq, cfg.ee_cutoff, gc, dg, d2g)) {
      nbrs_iota_new.push_back(j);
      is_new_nbr[j] = 1;
    }
  }

  std::vector<std::size_t> u_list;
  u_list.reserve(1 + st.ee_nbrs[iota].size() + nbrs_iota_new.size());
  std::uint8_t* in_U = arena.alloc_zero<std::uint8_t>(N);
  std::size_t* u_pos_map = arena.alloc<std::size_t>(N);
  for (std::size_t i = 0; i < N; ++i) u_pos_map[i] = N;

  auto add_u = [&](std::size_t idx) {
    if (!in_U[idx]) {
      in_U[idx] = 1;
      u_pos_map[idx] = u_list.size();
      u_list.push_back(idx);
    }
  };
  add_u(iota);
  for (std::size_t j : st.ee_nbrs[iota]) add_u(j);
  for (std::size_t j : nbrs_iota_new) add_u(j);
  const std::size_t M = u_list.size();

  // 2. Recompute 1e backbone & 1e projections for electron `iota` ONLY (1 token!)
  core::ConstMatrixView r_iota_1x3(new_pos, 1, 3);
  std::vector<double> spin_iota(1, spins[iota]);
  core::MatrixView<double> g0_iota = core::make_arena_matrix<double>(arena, 1, d_g, false);
  eval_1e_embed_sparse_primal(lay.feat_spec, spin_iota, r_iota_1x3, atoms, cfg.en_cutoff,
                              theta.data() + lay.embed.off_w, d_g, g0_iota);
  core::MatrixView<double> g_iota = core::make_arena_matrix<double>(arena, 1, d_g, false);
  std::memcpy(g_iota.data(), g0_iota.data(), d_g * sizeof(double));

  double* q_g_l0_new = arena.alloc<double>(d_qk);
  double* k_l0_new = arena.alloc<double>(d_qk);
  double* v_l0_new = arena.alloc<double>(d_a);
  std::vector<double*> q_g_da_new(n_dense, nullptr);
  std::vector<double*> k_da_new(n_dense, nullptr);
  std::vector<double*> v_da_new(n_dense, nullptr);
  std::vector<double*> ga_dm_new(n_dense, nullptr);
  for (std::size_t d = 0; d < n_dense; ++d) {
    q_g_da_new[d] = arena.alloc<double>(d_qk);
    k_da_new[d] = arena.alloc<double>(d_qk);
    v_da_new[d] = arena.alloc<double>(d_a);
    ga_dm_new[d] = arena.alloc<double>(d_a);
  }

  std::size_t d_idx = 0;
  for (std::size_t t = 0; t < cfg.num_layers; ++t) {
    core::MatrixView<double> z = g_iota;
    for (const auto& mr : lay.mlp[t]) {
      core::MatrixView<double> zn = core::make_arena_matrix<double>(arena, 1, mr.out_dim, false);
      core::linalg::gemv(core::linalg::Transpose::kTrans, mr.in_dim, mr.out_dim, 1.0,
                         theta.data() + mr.off_w, mr.out_dim, z.data(), 0.0, zn.data());
      const double* bv = theta.data() + mr.off_b;
      for (std::size_t c = 0; c < mr.out_dim; ++c) zn.data()[c] = std::tanh(zn.data()[c] + bv[c]);
      z = zn;
    }
    if (t == 0) {
      for (std::size_t c = 0; c < d_g; ++c) g_iota.data()[c] += z.data()[c];
    } else {
      const double* gs = theta.data() + lay.g0_scale[t - 1].off;
      for (std::size_t c = 0; c < d_g; ++c) {
        g_iota.data()[c] += z.data()[c] + gs[c] * g0_iota.data()[c];
      }
    }
    if (cfg.use_layer_norm) {
      apply_rmsnorm_row_inplace(g_iota.data(), theta.data() + lay.norm_g[t].off, d_g);
    }

    if (t == 0) {
      const auto& a0 = lay.attn_l0;
      core::linalg::gemv(core::linalg::Transpose::kTrans, d_g, d_qk, inv_sqrt_qk,
                         theta.data() + a0.q_w.off_w, d_qk, g_iota.data(), 0.0, q_g_l0_new);
      core::linalg::gemv(core::linalg::Transpose::kTrans, d_g, d_qk, 1.0,
                         theta.data() + a0.k_w.off_w, d_qk, g_iota.data(), 0.0, k_l0_new);
      core::linalg::gemv(core::linalg::Transpose::kTrans, d_g, d_a, 1.0,
                         theta.data() + a0.v_w.off_w, d_a, g_iota.data(), 0.0, v_l0_new);
    } else if (d_idx < n_dense && lay.dense_steps[d_idx] == t) {
      const auto& da = lay.dense_attn[d_idx];
      core::linalg::gemv(core::linalg::Transpose::kTrans, d_g, d_qk, 1.0,
                         theta.data() + da.q_w.off_w, d_qk, g_iota.data(), 0.0, q_g_da_new[d_idx]);
      core::linalg::gemv(core::linalg::Transpose::kTrans, d_g, d_qk, 1.0,
                         theta.data() + da.k_w.off_w, d_qk, g_iota.data(), 0.0, k_da_new[d_idx]);
      core::linalg::gemv(core::linalg::Transpose::kTrans, d_g, d_a, 1.0,
                         theta.data() + da.v_w.off_w, d_a, g_iota.data(), 0.0, v_da_new[d_idx]);
      const auto& dm = lay.dense_mlp[d_idx];
      core::linalg::gemv(core::linalg::Transpose::kTrans, d_g, d_a, 1.0,
                         theta.data() + dm.w_ga.off_w, d_a, g_iota.data(), 0.0, ga_dm_new[d_idx]);
      const double* ba = theta.data() + dm.off_b_a;
      for (std::size_t c = 0; c < d_a; ++c) ga_dm_new[d_idx][c] += ba[c];
      ++d_idx;
    }
  }

  // Electron `iota` 1e orbitals, lr envelope, nj_u, reg_qg/vg
  const std::size_t ch_iota = find_spin_channel(lay, iota);
  const std::size_t m1 = k_tot * N;
  const std::size_t mr = k_tot * rank;
  double* env1_iota = arena.alloc<double>(m1);
  double* a1e_iota_new = arena.alloc<double>(m1);
  eval_envelope_single_electron_fir(lay.env_1e_spec, ch_iota, theta.data(), new_pos, atoms,
                                    cfg.envelope_cutoff, env1_iota, arena);
  {
    const auto& o1 = lay.orbital_1e[ch_iota];
    core::linalg::gemv(core::linalg::Transpose::kTrans, d_g, m1, 1.0,
                       theta.data() + o1.off_w, m1, g_iota.data(), 0.0, a1e_iota_new);
    const double* b1 = o1.has_bias ? (theta.data() + o1.off_b) : nullptr;
    for (std::size_t col = 0; col < m1; ++col) {
      a1e_iota_new[col] = (a1e_iota_new[col] + (b1 ? b1[col] : 0.0)) * env1_iota[col];
    }
  }
  double* env_lr_iota_new = arena.alloc<double>(mr);
  eval_envelope_single_electron_fir(lay.env_lr_spec, ch_iota, theta.data(), new_pos, atoms,
                                    cfg.envelope_cutoff, env_lr_iota_new, arena);

  double* nj_u_iota_new = nullptr;
  if (lay.nj.enabled) {
    const std::size_t d_u = cfg.pair_jastrow_ctx_dim;
    nj_u_iota_new = arena.alloc<double>(d_u);
    core::linalg::gemv(core::linalg::Transpose::kTrans, d_g, d_u, 1.0,
                       theta.data() + lay.nj.w_u.off_w, d_u, g_iota.data(), 0.0, nj_u_iota_new);
  }

  double* reg_qg_iota_new = nullptr;
  double* reg_vg_iota_new = nullptr;
  if (lay.reg.enabled) {
    const std::size_t D_reg = lay.reg.num_registers * lay.reg.register_dim;
    reg_qg_iota_new = arena.alloc<double>(D_reg);
    reg_vg_iota_new = arena.alloc<double>(D_reg);
    core::linalg::gemv(core::linalg::Transpose::kTrans, d_g, D_reg, 1.0,
                       theta.data() + lay.reg.w_gq.off_w, D_reg, g_iota.data(), 0.0, reg_qg_iota_new);
    core::linalg::gemv(core::linalg::Transpose::kTrans, d_g, D_reg, 1.0,
                       theta.data() + lay.reg.w_gv.off_w, D_reg, g_iota.data(), 0.0, reg_vg_iota_new);
  }

  // 3. Recompute 1-hop `attn_l0` -> `dense_steps` -> `orbital_lr * env_lr` for rows `i in U` ONLY!
  // Precompute per-row neighbor lists + cutoff weights + RBFs for `m = 0..M-1`
  std::vector<std::vector<std::size_t>> u_nbrs(M);
  std::vector<std::vector<double>> u_cuts(M);
  std::vector<std::vector<double>> u_rbfs(M);  // flat [deg * 16]
  std::vector<std::vector<std::uint8_t>> u_same_spin(M);
  std::size_t max_u_deg = 0;

  auto get_pos = [&](std::size_t idx) noexcept -> const double* {
    return (idx == iota) ? new_pos : R_base.row_ptr(idx);
  };

  for (std::size_t m = 0; m < M; ++m) {
    const std::size_t i = u_list[m];
    if (i == iota) {
      u_nbrs[m] = nbrs_iota_new;
    } else {
      u_nbrs[m].reserve(st.ee_nbrs[i].size() + 1);
      bool has_iota = false;
      for (std::size_t j : st.ee_nbrs[i]) {
        if (j == iota) {
          if (is_new_nbr[i]) {
            u_nbrs[m].push_back(iota);
            has_iota = true;
          }
        } else {
          u_nbrs[m].push_back(j);
        }
      }
      if (is_new_nbr[i] && !has_iota) u_nbrs[m].push_back(iota);
    }
    const std::size_t deg = u_nbrs[m].size();
    max_u_deg = std::max(max_u_deg, deg);
    u_cuts[m].resize(deg);
    u_rbfs[m].resize(deg * kNumRbfPerSpin);
    u_same_spin[m].resize(deg);
    const double* pi = get_pos(i);
    for (std::size_t loc = 0; loc < deg; ++loc) {
      const std::size_t j = u_nbrs[m][loc];
      const double* pj = get_pos(j);
      const double vx = pj[0] - pi[0], vy = pj[1] - pi[1], vz = pj[2] - pi[2];
      const double u_sq = vx * vx + vy * vy + vz * vz;
      double gc = 0.0, dg = 0.0, d2g = 0.0;
      eval_p4_cutoff_u(u_sq, cfg.ee_cutoff, gc, dg, d2g);
      u_cuts[m][loc] = gc;
      eval_rbf_16(u_sq, u_rbfs[m].data() + loc * kNumRbfPerSpin);
      u_same_spin[m][loc] = (spins[i] * spins[j] > 0.0) ? 1 : 0;
    }
  }

  core::MatrixView<double> a_u = core::make_arena_matrix<double>(arena, M, d_a, true);
  double* ell_buf = arena.alloc<double>(1 + max_u_deg);

  // 3a. `attn_l0` on rows `m = 0..M-1`
  {
    const double* pw = theta.data() + lay.attn_l0.pair_w.off_w;  // [32, H]
    auto get_q = [&](std::size_t idx) noexcept -> const double* {
      return (idx == iota) ? q_g_l0_new : st.q_g_l0.matrix_view().row_ptr(idx);
    };
    auto get_k = [&](std::size_t idx) noexcept -> const double* {
      return (idx == iota) ? k_l0_new : st.k_l0.matrix_view().row_ptr(idx);
    };
    auto get_v = [&](std::size_t idx) noexcept -> const double* {
      return (idx == iota) ? v_l0_new : st.v_l0.matrix_view().row_ptr(idx);
    };
    for (std::size_t m = 0; m < M; ++m) {
      const std::size_t i = u_list[m];
      const std::size_t deg = u_nbrs[m].size();
      const double* qi_all = get_q(i);
      const double* ki_all = get_k(i);
      const double* vi_all = get_v(i);
      double* oi_all = a_u.row_ptr(m);
      for (std::size_t h = 0; h < H; ++h) {
        const std::size_t qh0 = h * qk_dim;
        const std::size_t vh0 = h * v_dim;
        const double* qi = qi_all + qh0;
        const double* ki = ki_all + qh0;
        double l0 = 0.0;
        for (std::size_t qm = 0; qm < qk_dim; ++qm) l0 += qi[qm] * ki[qm];
        ell_buf[0] = l0;
        double max_l = l0;
        for (std::size_t loc = 0; loc < deg; ++loc) {
          const std::size_t j = u_nbrs[m][loc];
          const double* kj = get_k(j) + qh0;
          const std::size_t r_off = u_same_spin[m][loc] ? 0 : kNumRbfPerSpin;
          const double* rbf = u_rbfs[m].data() + loc * kNumRbfPerSpin;
          double lj = 0.0;
          for (std::size_t f = 0; f < kNumRbfPerSpin; ++f) lj += rbf[f] * pw[(r_off + f) * H + h];
          for (std::size_t qm = 0; qm < qk_dim; ++qm) lj += qi[qm] * kj[qm];
          ell_buf[1 + loc] = lj;
          if (lj > max_l) max_l = lj;
        }
        double sum_w = std::exp(ell_buf[0] - max_l);
        ell_buf[0] = sum_w;
        for (std::size_t loc = 0; loc < deg; ++loc) {
          const double w = u_cuts[m][loc] * std::exp(ell_buf[1 + loc] - max_l);
          ell_buf[1 + loc] = w;
          sum_w += w;
        }
        const double inv_Z = 1.0 / sum_w;
        double* oi = oi_all + vh0;
        const double a0 = ell_buf[0] * inv_Z;
        const double* vi = vi_all + vh0;
        for (std::size_t d = 0; d < v_dim; ++d) oi[d] = a0 * vi[d];
        for (std::size_t loc = 0; loc < deg; ++loc) {
          const double a = ell_buf[1 + loc] * inv_Z;
          const double* vj = get_v(u_nbrs[m][loc]) + vh0;
          for (std::size_t d = 0; d < v_dim; ++d) oi[d] += a * vj[d];
        }
      }
    }
    if (cfg.use_layer_norm) {
      apply_rmsnorm_primal(a_u, theta.data() + lay.norm_a0.off, a_u);
    }
  }

  // 3b. `dense_steps` on rows `m = 0..M-1`
  core::MatrixView<double> q_u =
      (n_dense > 0) ? core::make_arena_matrix<double>(arena, M, d_qk, false)
                    : core::MatrixView<double>{};
  core::MatrixView<double> tmp_a_u =
      (n_dense > 0) ? core::make_arena_matrix<double>(arena, M, d_a, false)
                    : core::MatrixView<double>{};

  for (std::size_t d = 0; d < n_dense; ++d) {
    const auto& da = lay.dense_attn[d];
    core::linalg::gemm(a_u, core::ConstMatrixView(theta.data() + da.q_w_a.off_w, d_a, d_qk), q_u);
    for (std::size_t m = 0; m < M; ++m) {
      const std::size_t i = u_list[m];
      const double* qg = (i == iota) ? q_g_da_new[d] : st.q_g_da[d].matrix_view().row_ptr(i);
      double* qr = q_u.row_ptr(m);
      for (std::size_t c = 0; c < d_qk; ++c) qr[c] = (qr[c] + qg[c]) * inv_sqrt_qk;
    }

    const double* pw = theta.data() + da.pair_w.off_w;
    auto get_k = [&](std::size_t idx) noexcept -> const double* {
      return (idx == iota) ? k_da_new[d] : st.k_da[d].matrix_view().row_ptr(idx);
    };
    auto get_v = [&](std::size_t idx) noexcept -> const double* {
      return (idx == iota) ? v_da_new[d] : st.v_da[d].matrix_view().row_ptr(idx);
    };

    for (std::size_t m = 0; m < M; ++m) {
      const std::size_t i = u_list[m];
      const std::size_t deg = u_nbrs[m].size();
      const double* qi_all = q_u.row_ptr(m);
      const double* ki_all = get_k(i);
      const double* vi_all = get_v(i);
      double* oi_all = a_u.row_ptr(m);
      for (std::size_t h = 0; h < H; ++h) {
        const std::size_t qh0 = h * qk_dim;
        const std::size_t vh0 = h * v_dim;
        const double* qi = qi_all + qh0;
        const double* ki = ki_all + qh0;
        double l0 = 0.0;
        for (std::size_t qm = 0; qm < qk_dim; ++qm) l0 += qi[qm] * ki[qm];
        ell_buf[0] = l0;
        double max_l = l0;
        for (std::size_t loc = 0; loc < deg; ++loc) {
          const std::size_t j = u_nbrs[m][loc];
          const double* kj = get_k(j) + qh0;
          const std::size_t r_off = u_same_spin[m][loc] ? 0 : kNumRbfPerSpin;
          const double* rbf = u_rbfs[m].data() + loc * kNumRbfPerSpin;
          double lj = 0.0;
          for (std::size_t f = 0; f < kNumRbfPerSpin; ++f) lj += rbf[f] * pw[(r_off + f) * H + h];
          for (std::size_t qm = 0; qm < qk_dim; ++qm) lj += qi[qm] * kj[qm];
          ell_buf[1 + loc] = lj;
          if (lj > max_l) max_l = lj;
        }
        double sum_w = std::exp(ell_buf[0] - max_l);
        ell_buf[0] = sum_w;
        for (std::size_t loc = 0; loc < deg; ++loc) {
          const double w = u_cuts[m][loc] * std::exp(ell_buf[1 + loc] - max_l);
          ell_buf[1 + loc] = w;
          sum_w += w;
        }
        const double inv_Z = 1.0 / sum_w;
        double* oi = oi_all + vh0;
        const double a0 = ell_buf[0] * inv_Z;
        const double* vi = vi_all + vh0;
        for (std::size_t c = 0; c < v_dim; ++c) oi[c] += a0 * vi[c];
        for (std::size_t loc = 0; loc < deg; ++loc) {
          const double a = ell_buf[1 + loc] * inv_Z;
          const double* vj = get_v(u_nbrs[m][loc]) + vh0;
          for (std::size_t c = 0; c < v_dim; ++c) oi[c] += a * vj[c];
        }
      }
    }

    // Fused dense MLP: a_u += tanh(ga_dm[d][i] + a_u @ w_aa)
    const auto& dm = lay.dense_mlp[d];
    core::linalg::gemm(a_u, core::ConstMatrixView(theta.data() + dm.w_aa.off_w, d_a, d_a), tmp_a_u);
    for (std::size_t m = 0; m < M; ++m) {
      const std::size_t i = u_list[m];
      const double* ga = (i == iota) ? ga_dm_new[d] : st.ga_dm[d].matrix_view().row_ptr(i);
      double* ar = a_u.row_ptr(m);
      const double* tr = tmp_a_u.row_ptr(m);
      for (std::size_t c = 0; c < d_a; ++c) ar[c] += std::tanh(tr[c] + ga[c]);
    }
    if (cfg.use_layer_norm) {
      apply_rmsnorm_primal(a_u, theta.data() + lay.dense_norm_a[d].off, a_u);
    }
  }

  // 3c. Compute `plr_u_new [M, k_tot * R]` for `m = 0..M-1`
  core::MatrixView<double> plr_u_new = core::make_arena_matrix<double>(arena, M, mr, false);
  for (std::size_t m = 0; m < M; ++m) {
    const std::size_t i = u_list[m];
    const std::size_t ch = find_spin_channel(lay, i);
    const auto& olr = lay.orbital_lr[ch];
    double* dst = plr_u_new.row_ptr(m);
    core::linalg::gemv(core::linalg::Transpose::kTrans, d_a, mr, 1.0,
                       theta.data() + olr.off_w, mr, a_u.row_ptr(m), 0.0, dst);
    const double* er = (i == iota) ? env_lr_iota_new : st.env_lr.matrix_view().row_ptr(i);
    for (std::size_t col = 0; col < mr; ++col) dst[col] *= er[col];
  }

  // 4. Woodbury Low-Rank Determinant Ratio / Update (§6.2 steps 3, 4, 6)
  // Using exact multi-row replacement identity `C = I_M + (A_new_U - U^T A_old) A_old^{-1} U
  // = A_new_U @ Y` (zero catastrophic cancellation when rows approach zero near `envelope_cutoff`!)
  // and `W = A_new_U @ A_old^{-1} - U^T`.
  const double* v_ptr = theta.data() + lay.off_lowrank_v;
  double* new_signs_k = arena.alloc<double>(k_tot);
  double* new_logdets_k = arena.alloc<double>(k_tot);
  core::MatrixView<double> P_new_k = core::make_arena_matrix<double>(arena, M, rank, false);
  core::MatrixView<double> A_new_rows = core::make_arena_matrix<double>(arena, M, N, false);
  core::MatrixView<double> Y_k = core::make_arena_matrix<double>(arena, N, M, false);
  core::MatrixView<double> C_k = core::make_arena_matrix<double>(arena, M, M, false);
  core::MatrixView<double> C_inv =
      commit ? core::make_arena_matrix<double>(arena, M, M, false) : core::MatrixView<double>{};
  core::MatrixView<double> W_k =
      commit ? core::make_arena_matrix<double>(arena, M, N, false) : core::MatrixView<double>{};
  core::MatrixView<double> CW_k =
      commit ? core::make_arena_matrix<double>(arena, M, N, false) : core::MatrixView<double>{};
  core::MatrixView<double> A_trial = core::make_arena_matrix<double>(arena, N, N, false);

  const bool force_refresh = commit && (((st.accept_count + 1) % N) == 0);
  const double log_min_det_c = std::log(1e-10);

  for (std::size_t k = 0; k < k_tot; ++k) {
    // Compute exact new rows `A_new_rows[m, :] = a1e_new[u_m, :] + P_new[u_m, :] @ V^{(k)}`
    for (std::size_t m = 0; m < M; ++m) {
      std::memcpy(P_new_k.row_ptr(m), plr_u_new.row_ptr(m) + k * rank, rank * sizeof(double));
    }
    core::linalg::gemm(P_new_k, core::ConstMatrixView(v_ptr + k * rank * N, rank, N), A_new_rows);
    for (std::size_t m = 0; m < M; ++m) {
      const std::size_t i = u_list[m];
      const double* a1_row = (i == iota) ? (a1e_iota_new + k * N) : (st.a1e.data() + (k * N + i) * N);
      double* dst = A_new_rows.row_ptr(m);
      for (std::size_t j = 0; j < N; ++j) dst[j] += a1_row[j];
    }

    double* A_full_k = st.A_full.data() + k * N * N;
    double* A_inv_k = st.A_inv.data() + k * N * N;

    if (commit) {
      for (std::size_t m = 0; m < M; ++m) {
        std::memcpy(A_full_k + u_list[m] * N, A_new_rows.row_ptr(m), N * sizeof(double));
      }
    }

    const bool use_full = force_refresh || (st.signs_k[k] == 0.0) ||
                          !std::isfinite(st.logdets_k[k]) || (M * 2 >= N);
    bool fell_back = use_full;

    if (!use_full) {
      // Gather Y_k[:, m] = A_inv_k[:, u_m]
      for (std::size_t row = 0; row < N; ++row) {
        const double* inv_row = A_inv_k + row * N;
        double* y_row = Y_k.row_ptr(row);
        for (std::size_t m = 0; m < M; ++m) y_row[m] = inv_row[u_list[m]];
      }
      // Cancellation-free capacitance matrix: `C_k = A_new_rows @ Y_k`
      core::linalg::gemm(A_new_rows, Y_k, C_k);

      if (!commit) {
        const auto sd_c = core::linalg::slogdet(C_k, &arena);
        if (sd_c.sign == 0.0 || !std::isfinite(sd_c.logabsdet) || sd_c.logabsdet < log_min_det_c) {
          fell_back = true;
        } else {
          new_signs_k[k] = st.signs_k[k] * sd_c.sign;
          new_logdets_k[k] = st.logdets_k[k] + sd_c.logabsdet;
        }
      } else {
        const auto sd_c = core::linalg::slogdet_and_inv(C_k, C_inv, &arena);
        // `slogdet` alone misses ill-conditioned `C_k` with balanced singular values (e.g. 1e12, 1e-12):
        // also require finite `C_inv` and `||C_k||_inf * ||C_inv||_inf <= 1e12` before the rank-M
        // update of `A_inv_k`; otherwise take the full-recompute fallback.
        bool c_inv_ok = !(sd_c.sign == 0.0 || !std::isfinite(sd_c.logabsdet) ||
                          sd_c.logabsdet < log_min_det_c);
        if (c_inv_ok) {
          constexpr double kMaxCondC = 1e12;
          double norm_c = 0.0;
          double norm_c_inv = 0.0;
          for (std::size_t m = 0; m < M && c_inv_ok; ++m) {
            const double* c_row = C_k.row_ptr(m);
            const double* ci_row = C_inv.row_ptr(m);
            double rs_c = 0.0;
            double rs_ci = 0.0;
            for (std::size_t c = 0; c < M; ++c) {
              if (!std::isfinite(ci_row[c])) {
                c_inv_ok = false;
                break;
              }
              rs_c += std::abs(c_row[c]);
              rs_ci += std::abs(ci_row[c]);
            }
            norm_c = std::max(norm_c, rs_c);
            norm_c_inv = std::max(norm_c_inv, rs_ci);
          }
          if (c_inv_ok && !(norm_c * norm_c_inv <= kMaxCondC)) c_inv_ok = false;
        }
        if (!c_inv_ok) {
          fell_back = true;
        } else {
          // `W_k = A_new_rows @ A_inv - U^T`; `CW_k = C_inv @ W_k`; `A_inv -= Y_k @ CW_k`
          core::linalg::gemm(A_new_rows, core::ConstMatrixView(A_inv_k, N, N), W_k);
          for (std::size_t m = 0; m < M; ++m) W_k(m, u_list[m]) -= 1.0;
          core::linalg::gemm(C_inv, W_k, CW_k);
          core::linalg::gemm(Y_k, CW_k, core::MatrixView<double>(A_inv_k, N, N), -1.0, 1.0);
          new_signs_k[k] = st.signs_k[k] * sd_c.sign;
          new_logdets_k[k] = st.logdets_k[k] + sd_c.logabsdet;
        }
      }
    }

    if (fell_back) {
      if (!commit) {
        std::memcpy(A_trial.data(), A_full_k, N * N * sizeof(double));
        for (std::size_t m = 0; m < M; ++m) {
          std::memcpy(A_trial.row_ptr(u_list[m]), A_new_rows.row_ptr(m), N * sizeof(double));
        }
        const auto sd = core::linalg::slogdet(A_trial, &arena);
        new_signs_k[k] = sd.sign;
        new_logdets_k[k] = sd.logabsdet;
      } else {
        const auto sd = core::linalg::slogdet_and_inv(
            core::ConstMatrixView(A_full_k, N, N), core::MatrixView<double>(A_inv_k, N, N), &arena);
        new_signs_k[k] = sd.sign;
        new_logdets_k[k] = sd.logabsdet;
      }
    }
  }

  // 5. Incremental Jastrows (§6.2 step 5)
  double j_simple_new = st.j_simple_ee;
  if (lay.jas_spec.kind == JastrowKind::kSimpleEE) {
    const double dj = eval_jastrow_single_electron_delta(
        lay.jas_spec, theta.data(), new_pos, R_base.row_ptr(iota), R_base, iota);
    j_simple_new += dj;
  }

  double j_neural_new = st.j_neural_total;
  std::vector<std::size_t> jas_nbrs_iota_new;
  if (lay.nj.enabled) {
    const std::vector<std::size_t>& old_jas_nbrs =
        lay.share_ee_jastrow_graph ? st.ee_nbrs[iota] : st.jas_nbrs[iota];
    if (lay.share_ee_jastrow_graph) {
      jas_nbrs_iota_new = nbrs_iota_new;
    } else {
      for (std::size_t j = 0; j < N; ++j) {
        if (j == iota) continue;
        const double vx = R_base(j, 0) - new_pos[0];
        const double vy = R_base(j, 1) - new_pos[1];
        const double vz = R_base(j, 2) - new_pos[2];
        const double u_sq = vx * vx + vy * vy + vz * vz;
        double gc = 0.0, dg = 0.0, d2g = 0.0;
        if (eval_p4_cutoff_u(u_sq, lay.effective_jastrow_cutoff, gc, dg, d2g)) {
          jas_nbrs_iota_new.push_back(j);
        }
      }
    }
    const double old_sum = eval_neural_pairs_for_electron(
        cfg, lay, theta.data(), spins, R_base.row_ptr(iota), R_base, iota,
        st.nj_u.matrix_view().row_ptr(iota), st.nj_u.matrix_view(), old_jas_nbrs, arena);
    const double new_sum = eval_neural_pairs_for_electron(
        cfg, lay, theta.data(), spins, new_pos, R_base, iota,
        nj_u_iota_new, st.nj_u.matrix_view(), jas_nbrs_iota_new, arena);
    j_neural_new = st.j_neural_total - old_sum + new_sum;
  }

  double j_reg_new = st.j_reg_total;
  core::MatrixView<double> reg_s_u, reg_v_u;
  double* Z_tmp = nullptr;
  double* N_tmp = nullptr;
  bool need_fresh[2] = {false, false};
  if (lay.reg.enabled) {
    const std::size_t N_reg = lay.reg.num_registers;
    const std::size_t d_reg = lay.reg.register_dim;
    const std::size_t D_reg = N_reg * d_reg;
    const double inv_sqrt_dreg = 1.0 / std::sqrt(static_cast<double>(d_reg));

    core::MatrixView<double> reg_q_u = core::make_arena_matrix<double>(arena, M, D_reg, false);
    reg_v_u = core::make_arena_matrix<double>(arena, M, D_reg, false);
    core::linalg::gemm(a_u, core::ConstMatrixView(theta.data() + lay.reg.w_aq.off_w, d_a, D_reg), reg_q_u);
    core::linalg::gemm(a_u, core::ConstMatrixView(theta.data() + lay.reg.w_av.off_w, d_a, D_reg), reg_v_u);
    for (std::size_t m = 0; m < M; ++m) {
      const std::size_t i = u_list[m];
      const double* qg = (i == iota) ? reg_qg_iota_new : st.reg_qg.matrix_view().row_ptr(i);
      const double* vg = (i == iota) ? reg_vg_iota_new : st.reg_vg.matrix_view().row_ptr(i);
      double* qr = reg_q_u.row_ptr(m);
      double* vr = reg_v_u.row_ptr(m);
      for (std::size_t c = 0; c < D_reg; ++c) {
        qr[c] += qg[c];
        vr[c] += vg[c];
      }
    }

    reg_s_u = core::make_arena_matrix<double>(arena, M, N_reg, false);
    const double* k_reg = theta.data() + lay.reg.off_k_reg;
    for (std::size_t m = 0; m < M; ++m) {
      const double* qr = reg_q_u.row_ptr(m);
      for (std::size_t r = 0; r < N_reg; ++r) {
        double dot = 0.0;
        for (std::size_t d = 0; d < d_reg; ++d) dot += qr[r * d_reg + d] * k_reg[r * d_reg + d];
        reg_s_u(m, r) = -dot * inv_sqrt_dreg;
      }
    }

    Z_tmp = arena.alloc<double>(2 * N_reg);
    N_tmp = arena.alloc<double>(2 * D_reg);
    std::memcpy(Z_tmp, st.reg_Z_ref.data(), 2 * N_reg * sizeof(double));
    std::memcpy(N_tmp, st.reg_N_ref.data(), 2 * D_reg * sizeof(double));

    for (std::size_t m = 0; m < M; ++m) {
      const std::size_t i = u_list[m];
      const std::size_t sig = (spins[i] > 0.0) ? 0 : 1;
      for (std::size_t r = 0; r < N_reg; ++r) {
        const double diff = reg_s_u(m, r) - st.reg_m_ref[sig * N_reg + r];
        if (diff > 50.0 || !std::isfinite(diff)) {
          need_fresh[sig] = true;
          continue;
        }
        const double w_new = std::exp(diff);
        Z_tmp[sig * N_reg + r] += w_new - st.reg_w_ref[i * N_reg + r];
        const double* vr = reg_v_u.row_ptr(m) + r * d_reg;
        const double* z_old = st.reg_z_ref.data() + i * D_reg + r * d_reg;
        double* n_dst = N_tmp + (sig * N_reg + r) * d_reg;
        for (std::size_t d = 0; d < d_reg; ++d) n_dst[d] += w_new * vr[d] - z_old[d];
      }
    }

    for (std::size_t sig = 0; sig < 2; ++sig) {
      if (st.spin_counts[sig] == 0) continue;
      for (std::size_t r = 0; r < N_reg; ++r) {
        const double zv = Z_tmp[sig * N_reg + r];
        if (!(zv > 1e-12) || !std::isfinite(zv)) need_fresh[sig] = true;
      }
    }

    double* V_pool = arena.alloc_zero<double>(2 * D_reg);
    for (std::size_t sig = 0; sig < 2; ++sig) {
      if (st.spin_counts[sig] == 0) continue;
      if (!need_fresh[sig]) {
        for (std::size_t r = 0; r < N_reg; ++r) {
          const double inv_Z = 1.0 / Z_tmp[sig * N_reg + r];
          const double* n_src = N_tmp + (sig * N_reg + r) * d_reg;
          double* v_dst = V_pool + (sig * N_reg + r) * d_reg;
          for (std::size_t d = 0; d < d_reg; ++d) v_dst[d] = n_src[d] * inv_Z;
        }
      } else {
        double* m_fresh = arena.alloc<double>(N_reg);
        double* z_fresh = arena.alloc_zero<double>(N_reg);
        for (std::size_t r = 0; r < N_reg; ++r) m_fresh[r] = -std::numeric_limits<double>::infinity();
        for (std::size_t i = 0; i < N; ++i) {
          if (((spins[i] > 0.0) ? 0u : 1u) != sig) continue;
          const std::size_t m_idx = u_pos_map[i];
          for (std::size_t r = 0; r < N_reg; ++r) {
            const double sv = (m_idx < M) ? reg_s_u(m_idx, r) : st.reg_s[i * N_reg + r];
            if (sv > m_fresh[r]) m_fresh[r] = sv;
          }
        }
        for (std::size_t i = 0; i < N; ++i) {
          if (((spins[i] > 0.0) ? 0u : 1u) != sig) continue;
          const std::size_t m_idx = u_pos_map[i];
          const double* vi = (m_idx < M) ? reg_v_u.row_ptr(m_idx) : (st.reg_v.data() + i * D_reg);
          for (std::size_t r = 0; r < N_reg; ++r) {
            const double sv = (m_idx < M) ? reg_s_u(m_idx, r) : st.reg_s[i * N_reg + r];
            const double w = std::exp(sv - m_fresh[r]);
            z_fresh[r] += w;
            double* v_dst = V_pool + (sig * N_reg + r) * d_reg;
            for (std::size_t d = 0; d < d_reg; ++d) v_dst[d] += w * vi[r * d_reg + d];
          }
        }
        for (std::size_t r = 0; r < N_reg; ++r) {
          const double inv_Z = 1.0 / z_fresh[r];
          double* v_dst = V_pool + (sig * N_reg + r) * d_reg;
          for (std::size_t d = 0; d < d_reg; ++d) v_dst[d] *= inv_Z;
        }
      }
    }

    j_reg_new = eval_reg_mlp_primal(lay.reg, theta.data(), V_pool, nullptr, nullptr, nullptr, arena);
  }

  // 6. Combine states
  const double j_total_new = j_simple_new + j_neural_new + j_reg_new;
  PsiVal* new_states = arena.alloc<PsiVal>(lay.num_states);
  combine_states_logsumexp(new_signs_k, new_logdets_k, lay.num_states, cfg.determinants,
                           j_total_new, cfg.state_scale, new_states);

  if (!commit) {
    for (std::size_t s = 0; s < lay.num_states; ++s) {
      ratios_s_out[s] = PsiVal::ratio(new_states[s], st.current_states_psi[s]);
    }
    return;
  }

  // 7. Commit all updated caches into `st`
  std::memcpy(st.positions.matrix_view().row_ptr(iota), new_pos, 3 * sizeof(double));
  std::memcpy(st.q_g_l0.matrix_view().row_ptr(iota), q_g_l0_new, d_qk * sizeof(double));
  std::memcpy(st.k_l0.matrix_view().row_ptr(iota), k_l0_new, d_qk * sizeof(double));
  std::memcpy(st.v_l0.matrix_view().row_ptr(iota), v_l0_new, d_a * sizeof(double));
  for (std::size_t d = 0; d < n_dense; ++d) {
    std::memcpy(st.q_g_da[d].matrix_view().row_ptr(iota), q_g_da_new[d], d_qk * sizeof(double));
    std::memcpy(st.k_da[d].matrix_view().row_ptr(iota), k_da_new[d], d_qk * sizeof(double));
    std::memcpy(st.v_da[d].matrix_view().row_ptr(iota), v_da_new[d], d_a * sizeof(double));
    std::memcpy(st.ga_dm[d].matrix_view().row_ptr(iota), ga_dm_new[d], d_a * sizeof(double));
  }
  std::memcpy(st.env_lr.matrix_view().row_ptr(iota), env_lr_iota_new, mr * sizeof(double));
  for (std::size_t k = 0; k < k_tot; ++k) {
    std::memcpy(st.a1e.data() + (k * N + iota) * N, a1e_iota_new + k * N, N * sizeof(double));
  }
  if (lay.nj.enabled) {
    std::memcpy(st.nj_u.matrix_view().row_ptr(iota), nj_u_iota_new,
                cfg.pair_jastrow_ctx_dim * sizeof(double));
  }
  if (lay.reg.enabled) {
    const std::size_t D_reg = lay.reg.num_registers * lay.reg.register_dim;
    std::memcpy(st.reg_qg.matrix_view().row_ptr(iota), reg_qg_iota_new, D_reg * sizeof(double));
    std::memcpy(st.reg_vg.matrix_view().row_ptr(iota), reg_vg_iota_new, D_reg * sizeof(double));
  }

  for (std::size_t m = 0; m < M; ++m) {
    const std::size_t i = u_list[m];
    std::memcpy(st.a_final.matrix_view().row_ptr(i), a_u.row_ptr(m), d_a * sizeof(double));
    for (std::size_t k = 0; k < k_tot; ++k) {
      std::memcpy(st.plr.data() + (k * N + i) * rank, plr_u_new.row_ptr(m) + k * rank,
                  rank * sizeof(double));
    }
  }

  // Symmetric neighbor list updates for `ee_nbrs`
  for (std::size_t j : st.ee_nbrs[iota]) {
    auto& nb = st.ee_nbrs[j];
    nb.erase(std::remove(nb.begin(), nb.end(), iota), nb.end());
  }
  st.ee_nbrs[iota] = std::move(nbrs_iota_new);
  for (std::size_t j : st.ee_nbrs[iota]) {
    auto& nb = st.ee_nbrs[j];
    nb.insert(std::lower_bound(nb.begin(), nb.end(), iota), iota);
  }

  // Symmetric neighbor list updates for separate `jas_nbrs`
  if (lay.nj.enabled && !lay.share_ee_jastrow_graph) {
    for (std::size_t j : st.jas_nbrs[iota]) {
      auto& nb = st.jas_nbrs[j];
      nb.erase(std::remove(nb.begin(), nb.end(), iota), nb.end());
    }
    st.jas_nbrs[iota] = std::move(jas_nbrs_iota_new);
    for (std::size_t j : st.jas_nbrs[iota]) {
      auto& nb = st.jas_nbrs[j];
      nb.insert(std::lower_bound(nb.begin(), nb.end(), iota), iota);
    }
  }

  // Commit Slater determinants
  for (std::size_t k = 0; k < k_tot; ++k) {
    st.signs_k[k] = new_signs_k[k];
    st.logdets_k[k] = new_logdets_k[k];
  }

  // Commit Jastrows (and refresh on cadence to eliminate cumulative floating-point drift)
  ++st.accept_count;
  if (force_refresh) {
    st.j_simple_ee = (lay.jas_spec.kind == JastrowKind::kSimpleEE)
                         ? eval_simple_ee_direct(lay.jas_spec, theta.data(), st.positions.matrix_view())
                         : 0.0;
    if (lay.nj.enabled) {
      double jn = 0.0;
      const auto& nbr_src = lay.share_ee_jastrow_graph ? st.ee_nbrs : st.jas_nbrs;
      for (std::size_t i = 0; i < N; ++i) {
        std::vector<std::size_t> upper;
        for (std::size_t j : nbr_src[i]) {
          if (j > i) upper.push_back(j);
        }
        jn += eval_neural_pairs_for_electron(
            cfg, lay, theta.data(), spins, st.positions.matrix_view().row_ptr(i),
            st.positions.matrix_view(), i, st.nj_u.matrix_view().row_ptr(i),
            st.nj_u.matrix_view(), upper, arena);
      }
      st.j_neural_total = jn;
    } else {
      st.j_neural_total = 0.0;
    }
  } else {
    st.j_simple_ee = j_simple_new;
    st.j_neural_total = j_neural_new;
  }

  if (lay.reg.enabled) {
    const std::size_t N_reg = lay.reg.num_registers;
    const std::size_t d_reg = lay.reg.register_dim;
    const std::size_t D_reg = N_reg * d_reg;
    for (std::size_t m = 0; m < M; ++m) {
      const std::size_t i = u_list[m];
      std::memcpy(st.reg_s.data() + i * N_reg, reg_s_u.row_ptr(m), N_reg * sizeof(double));
      std::memcpy(st.reg_v.data() + i * D_reg, reg_v_u.row_ptr(m), D_reg * sizeof(double));
    }
    for (std::size_t sig = 0; sig < 2; ++sig) {
      if (force_refresh || need_fresh[sig]) {
        refresh_reg_spin_cache(st, spins, sig, N_reg, d_reg);
      } else if (st.spin_counts[sig] > 0) {
        std::memcpy(st.reg_Z_ref.data() + sig * N_reg, Z_tmp + sig * N_reg, N_reg * sizeof(double));
        std::memcpy(st.reg_N_ref.data() + sig * D_reg, N_tmp + sig * D_reg, D_reg * sizeof(double));
        for (std::size_t m = 0; m < M; ++m) {
          const std::size_t i = u_list[m];
          if (((spins[i] > 0.0) ? 0u : 1u) != sig) continue;
          for (std::size_t r = 0; r < N_reg; ++r) {
            const double w = std::exp(st.reg_s[i * N_reg + r] - st.reg_m_ref[sig * N_reg + r]);
            st.reg_w_ref[i * N_reg + r] = w;
            const double* vr = st.reg_v.data() + i * D_reg + r * d_reg;
            double* zr = st.reg_z_ref.data() + i * D_reg + r * d_reg;
            for (std::size_t d = 0; d < d_reg; ++d) zr[d] = w * vr[d];
          }
        }
      }
    }
    if (force_refresh) {
      double* V_pool = arena.alloc_zero<double>(2 * D_reg);
      for (std::size_t sig = 0; sig < 2; ++sig) {
        if (st.spin_counts[sig] == 0) continue;
        for (std::size_t r = 0; r < N_reg; ++r) {
          const double inv_Z = 1.0 / st.reg_Z_ref[sig * N_reg + r];
          const double* ns = st.reg_N_ref.data() + (sig * N_reg + r) * d_reg;
          double* vd = V_pool + (sig * N_reg + r) * d_reg;
          for (std::size_t d = 0; d < d_reg; ++d) vd[d] = ns[d] * inv_Z;
        }
      }
      st.j_reg_total = eval_reg_mlp_primal(lay.reg, theta.data(), V_pool,
                                           nullptr, nullptr, nullptr, arena);
    } else {
      st.j_reg_total = j_reg_new;
    }
  }

  const double j_commit_tot = st.j_simple_ee + st.j_neural_total + st.j_reg_total;
  combine_states_logsumexp(st.signs_k.data(), st.logdets_k.data(), lay.num_states, cfg.determinants,
                           j_commit_tot, cfg.state_scale, st.current_states_psi.data());
  st.current_psi = st.current_states_psi[0];
}

}  // namespace

std::unique_ptr<SingleElectronState> FirNodusFormerWavefunction::init_single_electron(
    core::ConstMatrixView R, core::Arena& arena) const {
  core::ArenaScope scope(arena);
  const std::size_t N = sys_.num_electrons();
  const std::size_t d_g = cfg_.embed_dim;
  const std::size_t d_a = lay_.many_body_dim;
  const std::size_t d_qk = cfg_.num_heads * cfg_.qk_dim;
  const std::size_t k_tot = lay_.k_tot;
  const std::size_t rank = cfg_.lowrank_rank;
  const std::size_t n_dense = lay_.dense_steps.size();
  const double inv_sqrt_qk = 1.0 / std::sqrt(static_cast<double>(cfg_.qk_dim));
  assert(R.size() == 3 * N);

  auto st = std::make_unique<FirNodusFormerSingleElectronState>();
  st->owner = this;
  st->wf_state_version = state_version_;
  st->positions.resize({N, 3}, false);
  if (R.is_contiguous()) {
    std::memcpy(st->positions.data(), R.data(), 3 * N * sizeof(double));
  } else {
    for (std::size_t i = 0; i < R.rows(); ++i) {
      std::memcpy(st->positions.data() + i * R.cols(), R.row_ptr(i), R.cols() * sizeof(double));
    }
  }
  core::ConstMatrixView R_ne3 = st->positions.matrix_view();
  core::ConstMatrixView atoms = atoms_tensor_.matrix_view();

  st->current_states_psi.resize(num_states_);
  st->q_g_l0.resize({N, d_qk}, false);
  st->k_l0.resize({N, d_qk}, false);
  st->v_l0.resize({N, d_a}, false);
  st->q_g_da.resize(n_dense);
  st->k_da.resize(n_dense);
  st->v_da.resize(n_dense);
  st->ga_dm.resize(n_dense);
  for (std::size_t d = 0; d < n_dense; ++d) {
    st->q_g_da[d].resize({N, d_qk}, false);
    st->k_da[d].resize({N, d_qk}, false);
    st->v_da[d].resize({N, d_a}, false);
    st->ga_dm[d].resize({N, d_a}, false);
  }
  st->env_lr.resize({N, k_tot * rank}, false);
  st->a1e.resize({k_tot, N, N}, false);
  st->a_final.resize({N, d_a}, false);
  st->plr.resize({k_tot, N, rank}, false);
  st->A_full.resize({k_tot, N, N}, false);
  st->A_inv.resize({k_tot, N, N}, false);
  st->signs_k.resize(k_tot, 0.0);
  st->logdets_k.resize(k_tot, -std::numeric_limits<double>::infinity());

  // 1. Sparse 1e embed & e-e CSR graph
  core::MatrixView<double> g0 = core::make_arena_matrix<double>(arena, N, d_g, false);
  eval_1e_embed_sparse_primal(lay_.feat_spec, spins_, R_ne3, atoms, cfg_.en_cutoff,
                              theta_.data() + lay_.embed.off_w, d_g, g0);
  core::MatrixView<double> g_cur = core::make_arena_matrix<double>(arena, N, d_g, false);
  std::memcpy(g_cur.data(), g0.data(), N * d_g * sizeof(double));

  const SparseEEGraph ee_g = build_sparse_ee_graph(R_ne3, cfg_.ee_cutoff, arena);
  st->ee_nbrs.resize(N);
  for (std::size_t i = 0; i < N; ++i) {
    const std::size_t p0 = ee_g.row_ptr[i], p1 = ee_g.row_ptr[i + 1];
    st->ee_nbrs[i].assign(ee_g.col_idx + p0, ee_g.col_idx + p1);
  }

  core::MatrixView<double> pair_f_u =
      (ee_g.E_u > 0) ? core::make_arena_matrix<double>(arena, ee_g.E_u, kPairFeatDim, true)
                     : core::MatrixView<double>{};
  double rbf16[kNumRbfPerSpin];
  for (std::size_t u = 0; u < ee_g.E_u; ++u) {
    eval_rbf_16(ee_g.upair_u_sq[u], rbf16);
    const std::size_t ch_off =
        (spins_[ee_g.upair_i[u]] * spins_[ee_g.upair_j[u]] > 0.0) ? 0 : kNumRbfPerSpin;
    std::memcpy(pair_f_u.row_ptr(u) + ch_off, rbf16, kNumRbfPerSpin * sizeof(double));
  }

  core::MatrixView<double> b_u =
      (ee_g.E_u > 0) ? core::make_arena_matrix<double>(arena, ee_g.E_u, cfg_.num_heads, false)
                     : core::MatrixView<double>{};
  core::MatrixView<double> q_buf = core::make_arena_matrix<double>(arena, N, d_qk, false);
  core::MatrixView<double> tmp_a = core::make_arena_matrix<double>(arena, N, d_a, false);

  std::size_t d_idx = 0;
  for (std::size_t t = 0; t < cfg_.num_layers; ++t) {
    core::MatrixView<double> z = g_cur;
    for (const LinearRef& mr : lay_.mlp[t]) {
      core::MatrixView<double> zn = core::make_arena_matrix<double>(arena, N, mr.out_dim, false);
      core::linalg::gemm(z, core::ConstMatrixView(theta_.data() + mr.off_w, mr.in_dim, mr.out_dim), zn);
      const double* bv = theta_.data() + mr.off_b;
      for (std::size_t i = 0; i < N; ++i) {
        double* row = zn.row_ptr(i);
        for (std::size_t c = 0; c < mr.out_dim; ++c) row[c] = std::tanh(row[c] + bv[c]);
      }
      z = zn;
    }
    if (t == 0) {
      for (std::size_t i = 0; i < N * d_g; ++i) g_cur.data()[i] += z.data()[i];
    } else {
      const double* gs = theta_.data() + lay_.g0_scale[t - 1].off;
      for (std::size_t i = 0; i < N; ++i) {
        for (std::size_t c = 0; c < d_g; ++c) g_cur(i, c) += z(i, c) + gs[c] * g0(i, c);
      }
    }
    if (cfg_.use_layer_norm) {
      apply_rmsnorm_primal(g_cur, theta_.data() + lay_.norm_g[t].off, g_cur);
    }

    if (t == 0) {
      const AttnL0Ref& a0 = lay_.attn_l0;
      core::linalg::gemm(g_cur, core::ConstMatrixView(theta_.data() + a0.q_w.off_w, d_g, d_qk),
                         st->q_g_l0.matrix_view());
      core::linalg::scal(N * d_qk, inv_sqrt_qk, st->q_g_l0.data());
      core::linalg::gemm(g_cur, core::ConstMatrixView(theta_.data() + a0.k_w.off_w, d_g, d_qk),
                         st->k_l0.matrix_view());
      core::linalg::gemm(g_cur, core::ConstMatrixView(theta_.data() + a0.v_w.off_w, d_g, d_a),
                         st->v_l0.matrix_view());
      if (ee_g.E_u > 0) {
        core::linalg::gemm(pair_f_u,
                           core::ConstMatrixView(theta_.data() + a0.pair_w.off_w, kPairFeatDim, cfg_.num_heads),
                           b_u);
      }
      eval_sparse_attention_primal(st->q_g_l0.matrix_view(), st->k_l0.matrix_view(), st->v_l0.matrix_view(),
                                   b_u, ee_g, cfg_.num_heads, cfg_.qk_dim, cfg_.heads_dim,
                                   st->a_final.matrix_view(), /*accum_out=*/false, nullptr, nullptr, arena);
      if (cfg_.use_layer_norm) {
        apply_rmsnorm_primal(st->a_final.matrix_view(), theta_.data() + lay_.norm_a0.off,
                             st->a_final.matrix_view());
      }
    } else if (d_idx < n_dense && lay_.dense_steps[d_idx] == t) {
      const DenseAttnRef& da = lay_.dense_attn[d_idx];
      core::linalg::gemm(g_cur, core::ConstMatrixView(theta_.data() + da.q_w.off_w, d_g, d_qk),
                         st->q_g_da[d_idx].matrix_view());
      std::memcpy(q_buf.data(), st->q_g_da[d_idx].data(), N * d_qk * sizeof(double));
      core::linalg::gemm(core::linalg::Transpose::kNoTrans, core::linalg::Transpose::kNoTrans,
                         N, d_qk, d_a, 1.0, st->a_final.data(), d_a,
                         theta_.data() + da.q_w_a.off_w, d_qk, 1.0, q_buf.data(), d_qk);
      core::linalg::scal(N * d_qk, inv_sqrt_qk, q_buf.data());
      core::linalg::gemm(g_cur, core::ConstMatrixView(theta_.data() + da.k_w.off_w, d_g, d_qk),
                         st->k_da[d_idx].matrix_view());
      core::linalg::gemm(g_cur, core::ConstMatrixView(theta_.data() + da.v_w.off_w, d_g, d_a),
                         st->v_da[d_idx].matrix_view());
      if (ee_g.E_u > 0) {
        core::linalg::gemm(pair_f_u,
                           core::ConstMatrixView(theta_.data() + da.pair_w.off_w, kPairFeatDim, cfg_.num_heads),
                           b_u);
      }
      eval_sparse_attention_primal(q_buf, st->k_da[d_idx].matrix_view(), st->v_da[d_idx].matrix_view(),
                                   b_u, ee_g, cfg_.num_heads, cfg_.qk_dim, cfg_.heads_dim,
                                   st->a_final.matrix_view(), /*accum_out=*/true, nullptr, nullptr, arena);

      const DenseMlpRef& dm = lay_.dense_mlp[d_idx];
      core::linalg::gemm(g_cur, core::ConstMatrixView(theta_.data() + dm.w_ga.off_w, d_g, d_a),
                         st->ga_dm[d_idx].matrix_view());
      const double* ba = theta_.data() + dm.off_b_a;
      for (std::size_t i = 0; i < N; ++i) {
        double* gar = st->ga_dm[d_idx].matrix_view().row_ptr(i);
        for (std::size_t c = 0; c < d_a; ++c) gar[c] += ba[c];
      }
      core::linalg::gemm(st->a_final.matrix_view(),
                         core::ConstMatrixView(theta_.data() + dm.w_aa.off_w, d_a, d_a), tmp_a);
      for (std::size_t i = 0; i < N; ++i) {
        double* ar = st->a_final.matrix_view().row_ptr(i);
        const double* gar = st->ga_dm[d_idx].matrix_view().row_ptr(i);
        const double* tr = tmp_a.row_ptr(i);
        for (std::size_t c = 0; c < d_a; ++c) ar[c] += std::tanh(tr[c] + gar[c]);
      }
      if (cfg_.use_layer_norm) {
        apply_rmsnorm_primal(st->a_final.matrix_view(), theta_.data() + lay_.dense_norm_a[d_idx].off,
                             st->a_final.matrix_view());
      }
      ++d_idx;
    }
  }

  // Orbitals + Slater inverses
  const std::size_t m1 = k_tot * N;
  const std::size_t mr = k_tot * rank;
  double* env1_row = arena.alloc<double>(m1);
  for (std::size_t ch = 0; ch < lay_.active_spin_counts.size(); ++ch) {
    const std::size_t ns = lay_.active_spin_counts[ch];
    const std::size_t s0 = lay_.active_spin_offsets[ch];

    const LinearRef& o1 = lay_.orbital_1e[ch];
    core::MatrixView<double> o1_mat = core::make_arena_matrix<double>(arena, ns, m1, false);
    core::linalg::gemm(core::ConstMatrixView(g_cur.row_ptr(s0), ns, d_g),
                       core::ConstMatrixView(theta_.data() + o1.off_w, d_g, m1), o1_mat);
    const double* b1 = o1.has_bias ? (theta_.data() + o1.off_b) : nullptr;
    for (std::size_t il = 0; il < ns; ++il) {
      eval_envelope_single_electron_fir(lay_.env_1e_spec, ch, theta_.data(),
                                        R_ne3.row_ptr(s0 + il), atoms, cfg_.envelope_cutoff,
                                        env1_row, arena);
      for (std::size_t k = 0; k < k_tot; ++k) {
        for (std::size_t j = 0; j < N; ++j) {
          const std::size_t col = k * N + j;
          st->a1e(k, s0 + il, j) = (o1_mat(il, col) + (b1 ? b1[col] : 0.0)) * env1_row[col];
        }
      }
    }

    const LinearRef& olr = lay_.orbital_lr[ch];
    core::MatrixView<double> olr_mat = core::make_arena_matrix<double>(arena, ns, mr, false);
    core::linalg::gemm(core::ConstMatrixView(st->a_final.matrix_view().row_ptr(s0), ns, d_a),
                       core::ConstMatrixView(theta_.data() + olr.off_w, d_a, mr), olr_mat);
    for (std::size_t il = 0; il < ns; ++il) {
      double* er = st->env_lr.matrix_view().row_ptr(s0 + il);
      eval_envelope_single_electron_fir(lay_.env_lr_spec, ch, theta_.data(),
                                        R_ne3.row_ptr(s0 + il), atoms, cfg_.envelope_cutoff,
                                        er, arena);
      for (std::size_t k = 0; k < k_tot; ++k) {
        for (std::size_t r = 0; r < rank; ++r) {
          const std::size_t col = k * rank + r;
          st->plr(k, s0 + il, r) = olr_mat(il, col) * er[col];
        }
      }
    }
  }

  const double* v_ptr = theta_.data() + lay_.off_lowrank_v;
  std::memcpy(st->A_full.data(), st->a1e.data(), k_tot * N * N * sizeof(double));
  for (std::size_t k = 0; k < k_tot; ++k) {
    double* Ak = st->A_full.data() + k * N * N;
    double* Invk = st->A_inv.data() + k * N * N;
    core::linalg::gemm(core::linalg::Transpose::kNoTrans, core::linalg::Transpose::kNoTrans,
                       N, N, rank, 1.0, st->plr.data() + k * N * rank, rank,
                       v_ptr + k * rank * N, N, 1.0, Ak, N);
    const auto sd = core::linalg::slogdet_and_inv(
        core::ConstMatrixView(Ak, N, N), core::MatrixView<double>(Invk, N, N), &arena);
    st->signs_k[k] = sd.sign;
    st->logdets_k[k] = sd.logabsdet;
  }

  // Jastrow caches
  st->j_simple_ee = (lay_.jas_spec.kind == JastrowKind::kSimpleEE)
                        ? eval_simple_ee_direct(lay_.jas_spec, theta_.data(), R_ne3)
                        : 0.0;

  st->j_neural_total = 0.0;
  if (lay_.nj.enabled) {
    const std::size_t d_u = cfg_.pair_jastrow_ctx_dim;
    st->nj_u.resize({N, d_u}, false);
    core::linalg::gemm(g_cur, core::ConstMatrixView(theta_.data() + lay_.nj.w_u.off_w, d_g, d_u),
                       st->nj_u.matrix_view());
    if (!lay_.share_ee_jastrow_graph) {
      const SparseEEGraph jas_g = build_sparse_ee_graph(R_ne3, lay_.effective_jastrow_cutoff, arena);
      st->jas_nbrs.resize(N);
      for (std::size_t i = 0; i < N; ++i) {
        st->jas_nbrs[i].assign(jas_g.col_idx + jas_g.row_ptr[i],
                               jas_g.col_idx + jas_g.row_ptr[i + 1]);
      }
    }
    const auto& nbr_src = lay_.share_ee_jastrow_graph ? st->ee_nbrs : st->jas_nbrs;
    for (std::size_t i = 0; i < N; ++i) {
      std::vector<std::size_t> upper;
      for (std::size_t j : nbr_src[i]) {
        if (j > i) upper.push_back(j);
      }
      st->j_neural_total += eval_neural_pairs_for_electron(
          cfg_, lay_, theta_.data(), spins_, R_ne3.row_ptr(i), R_ne3, i,
          st->nj_u.matrix_view().row_ptr(i), st->nj_u.matrix_view(), upper, arena);
    }
  }

  st->j_reg_total = 0.0;
  if (lay_.reg.enabled) {
    const std::size_t N_reg = lay_.reg.num_registers;
    const std::size_t d_reg = lay_.reg.register_dim;
    const std::size_t D_reg = N_reg * d_reg;
    const double inv_sqrt_dreg = 1.0 / std::sqrt(static_cast<double>(d_reg));

    st->reg_qg.resize({N, D_reg}, false);
    st->reg_vg.resize({N, D_reg}, false);
    core::linalg::gemm(g_cur, core::ConstMatrixView(theta_.data() + lay_.reg.w_gq.off_w, d_g, D_reg),
                       st->reg_qg.matrix_view());
    core::linalg::gemm(g_cur, core::ConstMatrixView(theta_.data() + lay_.reg.w_gv.off_w, d_g, D_reg),
                       st->reg_vg.matrix_view());

    core::MatrixView<double> q_reg = core::make_arena_matrix<double>(arena, N, D_reg, false);
    std::memcpy(q_reg.data(), st->reg_qg.data(), N * D_reg * sizeof(double));
    core::linalg::gemm(st->a_final.matrix_view(),
                       core::ConstMatrixView(theta_.data() + lay_.reg.w_aq.off_w, d_a, D_reg),
                       q_reg, 1.0, 1.0);

    st->reg_v.resize(N * D_reg);
    std::memcpy(st->reg_v.data(), st->reg_vg.data(), N * D_reg * sizeof(double));
    core::linalg::gemm(st->a_final.matrix_view(),
                       core::ConstMatrixView(theta_.data() + lay_.reg.w_av.off_w, d_a, D_reg),
                       core::MatrixView<double>(st->reg_v.data(), N, D_reg), 1.0, 1.0);

    st->reg_s.resize(N * N_reg);
    st->reg_m_ref.assign(2 * N_reg, 0.0);
    st->reg_w_ref.assign(N * N_reg, 0.0);
    st->reg_z_ref.assign(N * D_reg, 0.0);
    st->reg_Z_ref.assign(2 * N_reg, 0.0);
    st->reg_N_ref.assign(2 * D_reg, 0.0);
    st->spin_counts[0] = 0;
    st->spin_counts[1] = 0;

    const double* k_reg = theta_.data() + lay_.reg.off_k_reg;
    for (std::size_t i = 0; i < N; ++i) {
      const std::size_t sig = (spins_[i] > 0.0) ? 0 : 1;
      ++st->spin_counts[sig];
      const double* qi = q_reg.row_ptr(i);
      for (std::size_t r = 0; r < N_reg; ++r) {
        double dot = 0.0;
        for (std::size_t d = 0; d < d_reg; ++d) dot += qi[r * d_reg + d] * k_reg[r * d_reg + d];
        st->reg_s[i * N_reg + r] = -dot * inv_sqrt_dreg;
      }
    }
    refresh_reg_spin_cache(*st, spins_, 0, N_reg, d_reg);
    refresh_reg_spin_cache(*st, spins_, 1, N_reg, d_reg);

    double* V_pool = arena.alloc_zero<double>(2 * D_reg);
    for (std::size_t sig = 0; sig < 2; ++sig) {
      if (st->spin_counts[sig] == 0) continue;
      for (std::size_t r = 0; r < N_reg; ++r) {
        const double inv_Z = 1.0 / st->reg_Z_ref[sig * N_reg + r];
        const double* ns = st->reg_N_ref.data() + (sig * N_reg + r) * d_reg;
        double* vd = V_pool + (sig * N_reg + r) * d_reg;
        for (std::size_t d = 0; d < d_reg; ++d) vd[d] = ns[d] * inv_Z;
      }
    }
    st->j_reg_total = eval_reg_mlp_primal(lay_.reg, theta_.data(), V_pool,
                                          nullptr, nullptr, nullptr, arena);
  }

  const double j_total = st->j_simple_ee + st->j_neural_total + st->j_reg_total;
  combine_states_logsumexp(st->signs_k.data(), st->logdets_k.data(), num_states_, cfg_.determinants,
                           j_total, cfg_.state_scale, st->current_states_psi.data());
  st->current_psi = st->current_states_psi[0];
  return st;
}

void FirNodusFormerWavefunction::ratios_states_single_electron_batch(
    const SingleElectronState& base_state,
    std::size_t elec_idx,
    core::ConstMatrixView new_positions,
    PsiVal* ratios_nq_x_s_out,
    core::Arena& arena) const {
  const std::size_t nq = new_positions.rows();
  if (nq == 0) return;

  const auto* st = dynamic_cast<const FirNodusFormerSingleElectronState*>(&base_state);
  // Foreign or stale state (params/spins/state_scale changed since `init_single_electron`):
  // exact full re-evaluation from the cached positions.
  if (st == nullptr || !fir_se_state_is_current(*st, this, state_version_)) {
    const std::size_t N = sys_.num_electrons();
    core::ArenaScope scope(arena);
    core::MatrixView<double> r_trial = core::make_arena_matrix<double>(arena, N, 3, false);
    PsiVal* base_states = arena.alloc<PsiVal>(num_states_);
    PsiVal* new_states = arena.alloc<PsiVal>(num_states_);
    eval_states_log_psi(base_state.positions.matrix_view(), base_states, arena);
    for (std::size_t q = 0; q < nq; ++q) {
      std::memcpy(r_trial.data(), base_state.positions.data(), 3 * N * sizeof(double));
      std::memcpy(r_trial.row_ptr(elec_idx), new_positions.row_ptr(q), 3 * sizeof(double));
      eval_states_log_psi(r_trial, new_states, arena);
      for (std::size_t s = 0; s < num_states_; ++s) {
        ratios_nq_x_s_out[q * num_states_ + s] = PsiVal::ratio(new_states[s], base_states[s]);
      }
    }
    return;
  }

  // `commit = false` never mutates `st`
  auto& st_ref = const_cast<FirNodusFormerSingleElectronState&>(*st);
  for (std::size_t q = 0; q < nq; ++q) {
    run_single_electron_woodbury(sys_, cfg_, lay_, theta_, spins_, atoms_tensor_.matrix_view(),
                                 st_ref, elec_idx, new_positions.row_ptr(q),
                                 /*commit=*/false, ratios_nq_x_s_out + q * num_states_, arena);
  }
}

PsiVal FirNodusFormerWavefunction::ratio_single_electron(const SingleElectronState& state,
                                                         std::size_t elec_idx,
                                                         const double* new_pos,
                                                         core::Arena& arena) const {
  core::ArenaScope scope(arena);
  PsiVal* out = arena.alloc<PsiVal>(num_states_);
  ratios_states_single_electron_batch(
      state, elec_idx, core::ConstMatrixView(new_pos, 1, 3), out, arena);
  return out[0];
}

void FirNodusFormerWavefunction::ratios_single_electron_batch(const SingleElectronState& state,
                                                               std::size_t elec_idx,
                                                               core::ConstMatrixView new_positions,
                                                               PsiVal* ratios_out,
                                                               core::Arena& arena) const {
  const std::size_t nq = new_positions.rows();
  if (num_states_ == 1) {
    ratios_states_single_electron_batch(state, elec_idx, new_positions, ratios_out, arena);
    return;
  }
  core::ArenaScope scope(arena);
  PsiVal* all = arena.alloc<PsiVal>(nq * num_states_);
  ratios_states_single_electron_batch(state, elec_idx, new_positions, all, arena);
  for (std::size_t q = 0; q < nq; ++q) ratios_out[q] = all[q * num_states_];
}

void FirNodusFormerWavefunction::accept_single_electron(SingleElectronState& base_state,
                                                         std::size_t elec_idx,
                                                         const double* new_pos,
                                                         core::Arena& arena) const {
  auto* st = dynamic_cast<FirNodusFormerSingleElectronState*>(&base_state);
  if (st == nullptr) {
    Wavefunction::accept_single_electron(base_state, elec_idx, new_pos, arena);
    return;
  }
  if (!fir_se_state_is_current(*st, this, state_version_)) {
    // Stale state: apply the move to the cached positions and rebuild every cache from scratch.
    std::memcpy(st->positions.data() + elec_idx * 3, new_pos, 3 * sizeof(double));
    auto fresh = init_single_electron(st->positions.matrix_view(), arena);
    *st = std::move(*static_cast<FirNodusFormerSingleElectronState*>(fresh.get()));
    return;
  }
  run_single_electron_woodbury(sys_, cfg_, lay_, theta_, spins_, atoms_tensor_.matrix_view(),
                               *st, elec_idx, new_pos, /*commit=*/true, nullptr, arena);
}

}  // namespace ferminet::net
