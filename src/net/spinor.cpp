#include "ferminet/net/spinor.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <complex>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>

#include "ferminet/core/linalg.hpp"
#include "ferminet/core/parallel.hpp"
#include "ferminet/core/vjp.hpp"
#include "layer_primitives.hpp"

namespace ferminet::net {

namespace {

using cdbl = std::complex<double>;
constexpr double kPi = 3.141592653589793238462643383279502884;
constexpr double kTwoPi = 6.283185307179586476925286766559005768;
constexpr double kInvSqrt2 = 0.70710678118654752440084436210485;
constexpr double kNormEps = 1e-5;

std::string to_lower_str(std::string s) {
  for (char& c : s) {
    if (c >= 'A' && c <= 'Z')
      c = static_cast<char>(c - 'A' + 'a');
  }
  return s;
}

std::string to_upper_str(std::string s) {
  for (char& c : s) {
    if (c >= 'a' && c <= 'z')
      c = static_cast<char>(c - 'a' + 'A');
  }
  return s;
}

struct ComplexSlogdetRes {
  cdbl phase{1.0, 0.0};
  double logabsdet = -std::numeric_limits<double>::infinity();
  bool singular = false;
};

ComplexSlogdetRes complex_slogdet_and_inv_local(const cdbl* A, std::size_t N, cdbl* A_inv_out, core::Arena& arena) {
  ComplexSlogdetRes res;
  if (N == 0) {
    res.phase = cdbl(1.0, 0.0);
    res.logabsdet = 0.0;
    return res;
  }
  if (N == 1) {
    const cdbl v = A[0];
    const double mag = std::abs(v);
    if (!(mag > 0.0) || !std::isfinite(mag)) {
      res.phase = cdbl(0.0, 0.0);
      res.singular = true;
      if (A_inv_out != nullptr)
        A_inv_out[0] = cdbl(0.0, 0.0);
      return res;
    }
    res.phase = v / mag;
    res.logabsdet = std::log(mag);
    if (A_inv_out != nullptr)
      A_inv_out[0] = cdbl(1.0, 0.0) / v;
    return res;
  }

  core::ArenaScope scope(arena);
  cdbl* lu = arena.alloc<cdbl>(N * N);
  std::memcpy(lu, A, N * N * sizeof(cdbl));
  std::size_t* piv = arena.alloc<std::size_t>(N);
  for (std::size_t i = 0; i < N; ++i)
    piv[i] = i;

  int sign_perm = 1;
  for (std::size_t k = 0; k < N; ++k) {
    std::size_t p_max = k;
    double max_abs = std::abs(lu[k * N + k]);
    for (std::size_t i = k + 1; i < N; ++i) {
      const double a = std::abs(lu[i * N + k]);
      if (a > max_abs) {
        max_abs = a;
        p_max = i;
      }
    }
    if (!(max_abs > 0.0) || !std::isfinite(max_abs)) {
      res.phase = cdbl(0.0, 0.0);
      res.singular = true;
      if (A_inv_out != nullptr)
        std::fill(A_inv_out, A_inv_out + N * N, cdbl(0.0, 0.0));
      return res;
    }
    if (p_max != k) {
      std::swap(piv[k], piv[p_max]);
      for (std::size_t j = 0; j < N; ++j)
        std::swap(lu[k * N + j], lu[p_max * N + j]);
      sign_perm = -sign_perm;
    }
    const cdbl inv_diag = cdbl(1.0, 0.0) / lu[k * N + k];
    for (std::size_t i = k + 1; i < N; ++i) {
      const cdbl lik = lu[i * N + k] * inv_diag;
      lu[i * N + k] = lik;
      for (std::size_t j = k + 1; j < N; ++j) {
        lu[i * N + j] -= lik * lu[k * N + j];
      }
    }
  }

  cdbl ph(static_cast<double>(sign_perm), 0.0);
  double logabs = 0.0;
  for (std::size_t k = 0; k < N; ++k) {
    const cdbl d = lu[k * N + k];
    const double mag = std::abs(d);
    ph *= (d / mag);
    logabs += std::log(mag);
  }
  res.phase = ph / std::abs(ph);
  res.logabsdet = logabs;

  if (A_inv_out != nullptr) {
    cdbl* x = arena.alloc<cdbl>(N);
    for (std::size_t col = 0; col < N; ++col) {
      for (std::size_t i = 0; i < N; ++i) {
        x[i] = (piv[i] == col) ? cdbl(1.0, 0.0) : cdbl(0.0, 0.0);
      }
      for (std::size_t i = 0; i < N; ++i) {
        cdbl sum = x[i];
        for (std::size_t j = 0; j < i; ++j)
          sum -= lu[i * N + j] * x[j];
        x[i] = sum;
      }
      for (std::size_t ii = N; ii > 0; --ii) {
        const std::size_t i = ii - 1;
        cdbl sum = x[i];
        for (std::size_t j = i + 1; j < N; ++j)
          sum -= lu[i * N + j] * x[j];
        x[i] = sum / lu[i * N + i];
      }
      for (std::size_t i = 0; i < N; ++i)
        A_inv_out[i * N + col] = x[i];
    }
  }
  return res;
}

void apply_norm_primal_inplace(SpinorNormKind kind,
                               core::MatrixView<double> X,
                               const double* scale,
                               const double* offset) noexcept {
  if (kind == SpinorNormKind::kNone)
    return;
  const std::size_t T = X.rows();
  const std::size_t C = X.cols();
  if (T == 0 || C == 0)
    return;
  const double inv_c = 1.0 / static_cast<double>(C);

  if (kind == SpinorNormKind::kLayerNorm) {
    for (std::size_t t = 0; t < T; ++t) {
      double* row = X.row_ptr(t);
      double mean = 0.0;
      for (std::size_t c = 0; c < C; ++c)
        mean += row[c];
      mean *= inv_c;
      double var = 0.0;
      for (std::size_t c = 0; c < C; ++c) {
        const double u = row[c] - mean;
        var += u * u;
      }
      var *= inv_c;
      const double inv_std = 1.0 / std::sqrt(var + kNormEps);
      for (std::size_t c = 0; c < C; ++c) {
        row[c] = scale[c] * (row[c] - mean) * inv_std + offset[c];
      }
    }
  } else {
    detail::apply_rmsnorm_primal(X, scale, X, kNormEps);
  }
}

void apply_norm_jet(SpinorNormKind kind,
                    core::jet::ConstJetView in,
                    const double* scale,
                    const double* offset,
                    core::jet::JetView<double> out) {
  if (kind == SpinorNormKind::kLayerNorm) {
    core::jet::layernorm_jet(in, scale, offset, kNormEps, out);
  } else if (kind == SpinorNormKind::kRmsNorm) {
    core::jet::rmsnorm_jet(in, scale, kNormEps, out);
  } else {
    core::jet::copy_jet(in, out);
  }
}

void eval_self_attention_primal_local(core::ConstMatrixView X,
                                      core::ConstMatrixView W_q,
                                      core::ConstMatrixView W_k,
                                      core::ConstMatrixView W_v,
                                      core::ConstMatrixView W_out,
                                      std::size_t num_heads,
                                      std::size_t head_dim,
                                      core::MatrixView<double> out,
                                      core::Arena& arena) {
  core::ArenaScope scope(arena);
  const std::size_t T = X.rows();
  const std::size_t d_attn = num_heads * head_dim;
  const double scale = 1.0 / std::sqrt(static_cast<double>(head_dim));

  core::MatrixView<double> Q = core::make_arena_matrix<double>(arena, T, d_attn, false);
  core::MatrixView<double> K = core::make_arena_matrix<double>(arena, T, d_attn, false);
  core::MatrixView<double> V = core::make_arena_matrix<double>(arena, T, d_attn, false);
  core::MatrixView<double> attn_cat = core::make_arena_matrix<double>(arena, T, d_attn, true);

  core::linalg::gemm(X, W_q, Q);
  core::linalg::gemm(X, W_k, K);
  core::linalg::gemm(X, W_v, V);

  double* logits = arena.alloc<double>(T);
  for (std::size_t h = 0; h < num_heads; ++h) {
    const std::size_t h0 = h * head_dim;
    for (std::size_t t = 0; t < T; ++t) {
      const double* qt = Q.row_ptr(t) + h0;
      double max_s = -1e300;
      for (std::size_t s = 0; s < T; ++s) {
        const double* ks = K.row_ptr(s) + h0;
        double dot = 0.0;
        for (std::size_t d = 0; d < head_dim; ++d)
          dot += qt[d] * ks[d];
        logits[s] = dot * scale;
        if (logits[s] > max_s)
          max_s = logits[s];
      }
      double sum_e = 0.0;
      for (std::size_t s = 0; s < T; ++s) {
        logits[s] = std::exp(logits[s] - max_s);
        sum_e += logits[s];
      }
      const double inv_sum = 1.0 / sum_e;
      double* out_th = attn_cat.row_ptr(t) + h0;
      for (std::size_t s = 0; s < T; ++s) {
        const double w = logits[s] * inv_sum;
        const double* vs = V.row_ptr(s) + h0;
        for (std::size_t d = 0; d < head_dim; ++d)
          out_th[d] += w * vs[d];
      }
    }
  }
  core::linalg::gemm(attn_cat, W_out, out);
}

/// Evaluate 1-electron OBC feature 5-plane local Jet from arbitrary `(u_5p, r_5p)` pair
/// (supports both exact `r` and hyperboloid-smoothed `r_smooth`!).
void eval_1e_atom_feat_5plane(core::jet::ConstJetView u_jet,
                              core::jet::ConstJetView r_jet,
                              bool rescale_inputs,
                              bool zora_features,
                              double z_scale,
                              core::jet::JetView<double> feat_out) noexcept {
  const double ux = u_jet.val_ptr()[0];
  const double uy = u_jet.val_ptr()[1];
  const double uz = u_jet.val_ptr()[2];
  const double r = r_jet.val_ptr()[0];

  const double gr0 = r_jet.grad_ptr(0)[0];
  const double gr1 = r_jet.grad_ptr(1)[0];
  const double gr2 = r_jet.grad_ptr(2)[0];
  const double gr_norm2 = gr0 * gr0 + gr1 * gr1 + gr2 * gr2;
  const double lap_r = r_jet.lap_ptr()[0];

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
    feat_out.lap_ptr()[0] = lap_r;
    feat_out.lap_ptr()[1] = u_jet.lap_ptr()[0];
    feat_out.lap_ptr()[2] = u_jet.lap_ptr()[1];
    feat_out.lap_ptr()[3] = u_jet.lap_ptr()[2];
  } else {
    const double inv_1pr = 1.0 / (1.0 + r);
    const double inv_1pr2 = inv_1pr * inv_1pr;
    double s = 0.0, ds = 0.0, d2s = 0.0;
    detail::rescale_scale_and_derivs(r, s, ds, d2s);

    feat_out.val_ptr()[0] = std::log1p(r);
    feat_out.grad_ptr(0)[0] = inv_1pr * gr0;
    feat_out.grad_ptr(1)[0] = inv_1pr * gr1;
    feat_out.grad_ptr(2)[0] = inv_1pr * gr2;
    feat_out.lap_ptr()[0] = inv_1pr * lap_r - inv_1pr2 * gr_norm2;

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
      feat_out.lap_ptr()[1 + a] =
          u_jet.lap_ptr()[a] * s + u_vals[a] * lap_s + 2.0 * (gu0 * gs0 + gu1 * gs1 + gu2 * gs2);
    }
  }

  if (zora_features) {
    const double zr = z_scale * r;
    const double g = z_scale / (1.0 + zr);
    const double dg = -g * g;
    const double d2g = 2.0 * g * g * g;

    feat_out.val_ptr()[4] = std::log1p(zr);
    feat_out.grad_ptr(0)[4] = g * gr0;
    feat_out.grad_ptr(1)[4] = g * gr1;
    feat_out.grad_ptr(2)[4] = g * gr2;
    feat_out.lap_ptr()[4] = g * lap_r + dg * gr_norm2;

    const double gg0 = dg * gr0;
    const double gg1 = dg * gr1;
    const double gg2 = dg * gr2;
    const double lap_g = dg * lap_r + d2g * gr_norm2;
    const double u_vals[3] = {ux, uy, uz};
    for (int a = 0; a < 3; ++a) {
      feat_out.val_ptr()[5 + a] = u_vals[a] * g;
      const double gu0 = u_jet.grad_ptr(0)[a];
      const double gu1 = u_jet.grad_ptr(1)[a];
      const double gu2 = u_jet.grad_ptr(2)[a];
      feat_out.grad_ptr(0)[5 + a] = gu0 * g + u_vals[a] * gg0;
      feat_out.grad_ptr(1)[5 + a] = gu1 * g + u_vals[a] * gg1;
      feat_out.grad_ptr(2)[5 + a] = gu2 * g + u_vals[a] * gg2;
      feat_out.lap_ptr()[5 + a] =
          u_jet.lap_ptr()[a] * g + u_vals[a] * lap_g + 2.0 * (gu0 * gg0 + gu1 * gg1 + gu2 * gg2);
    }
  }
}

/// Accumulate `dst_i += f_5p * src_i` for token `i` of `(D+2)`-plane Jets `[N_e, M]` where `f_5p`
/// only depends on electron `i`'s 3 coordinates (`3*i + 0..2`).
inline void accum_local_5p_mul_token_jet(std::size_t i,
                                         std::size_t ne,
                                         std::size_t M,
                                         const double f_5p[5],
                                         core::jet::ConstJetView src,
                                         core::jet::JetView<double> dst) noexcept {
  const std::size_t D = 3 * ne;
  const double fv = f_5p[0];
  const double fg0 = f_5p[1];
  const double fg1 = f_5p[2];
  const double fg2 = f_5p[3];
  const double flap = f_5p[4];

  const double* sv = src.val_matrix().row_ptr(i);
  double* dv = dst.val_matrix().row_ptr(i);
  for (std::size_t m = 0; m < M; ++m)
    dv[m] += fv * sv[m];

  for (std::size_t d = 0; d < D; ++d) {
    const double* sg = src.grad_matrix(d).row_ptr(i);
    double* dg = dst.grad_matrix(d).row_ptr(i);
    if (d == 3 * i + 0) {
      for (std::size_t m = 0; m < M; ++m)
        dg[m] += fv * sg[m] + fg0 * sv[m];
    } else if (d == 3 * i + 1) {
      for (std::size_t m = 0; m < M; ++m)
        dg[m] += fv * sg[m] + fg1 * sv[m];
    } else if (d == 3 * i + 2) {
      for (std::size_t m = 0; m < M; ++m)
        dg[m] += fv * sg[m] + fg2 * sv[m];
    } else {
      for (std::size_t m = 0; m < M; ++m)
        dg[m] += fv * sg[m];
    }
  }

  const double* sg0 = src.grad_matrix(3 * i + 0).row_ptr(i);
  const double* sg1 = src.grad_matrix(3 * i + 1).row_ptr(i);
  const double* sg2 = src.grad_matrix(3 * i + 2).row_ptr(i);
  const double* slap = src.lap_matrix().row_ptr(i);
  double* dlap = dst.lap_matrix().row_ptr(i);
  for (std::size_t m = 0; m < M; ++m) {
    const double cross = fg0 * sg0[m] + fg1 * sg1[m] + fg2 * sg2[m];
    dlap[m] += fv * slap[m] + flap * sv[m] + 2.0 * cross;
  }
}

void build_spinor_sym_features_primal(core::ConstMatrixView h1,
                                      core::ConstTensorView h2,
                                      const double* spins,
                                      core::MatrixView<double> out) noexcept {
  const std::size_t ne = h1.rows();
  const std::size_t d1 = h1.cols();
  const std::size_t d2 = h2.dim(2);
  const double inv_ne = 1.0 / static_cast<double>(ne);
  out.set_zero();

  for (std::size_t i = 0; i < ne; ++i) {
    std::memcpy(out.row_ptr(i), h1.row_ptr(i), d1 * sizeof(double));
  }

  double* g1_up0 = out.row_ptr(0) + d1;
  double* g1_dn0 = out.row_ptr(0) + 2 * d1;
  for (std::size_t j = 0; j < ne; ++j) {
    const double s_j = (spins != nullptr) ? spins[j] : 0.0;
    const double w_up = 0.5 * (1.0 + s_j) * inv_ne;
    const double w_dn = 0.5 * (1.0 - s_j) * inv_ne;
    const double* hj = h1.row_ptr(j);
    for (std::size_t m = 0; m < d1; ++m) {
      g1_up0[m] += w_up * hj[m];
      g1_dn0[m] += w_dn * hj[m];
    }
    for (std::size_t i = 0; i < ne; ++i) {
      const double* h2_ji = &h2(j, i, 0);
      double* g2_up = out.row_ptr(i) + 3 * d1;
      double* g2_dn = out.row_ptr(i) + 3 * d1 + d2;
      for (std::size_t m = 0; m < d2; ++m) {
        g2_up[m] += w_up * h2_ji[m];
        g2_dn[m] += w_dn * h2_ji[m];
      }
    }
  }
  for (std::size_t i = 1; i < ne; ++i) {
    std::memcpy(out.row_ptr(i) + d1, g1_up0, d1 * sizeof(double));
    std::memcpy(out.row_ptr(i) + 2 * d1, g1_dn0, d1 * sizeof(double));
  }
}

void build_spinor_sym_features_vjp(core::ConstMatrixView df,
                                   const double* spins,
                                   std::size_t d1,
                                   std::size_t d2,
                                   core::MatrixView<double> dh1_out,
                                   core::TensorView<double> dh2_out) noexcept {
  const std::size_t ne = df.rows();
  const double inv_ne = 1.0 / static_cast<double>(ne);
  dh1_out.set_zero();
  dh2_out.set_zero();

  for (std::size_t i = 0; i < ne; ++i) {
    const double* dfr = df.row_ptr(i);
    double* dh1r = dh1_out.row_ptr(i);
    for (std::size_t m = 0; m < d1; ++m)
      dh1r[m] += dfr[m];
  }

  for (std::size_t j = 0; j < ne; ++j) {
    const double s_j = (spins != nullptr) ? spins[j] : 0.0;
    const double w_up = 0.5 * (1.0 + s_j) * inv_ne;
    const double w_dn = 0.5 * (1.0 - s_j) * inv_ne;
    double* dh1j = dh1_out.row_ptr(j);
    for (std::size_t i = 0; i < ne; ++i) {
      const double* dg1_up = df.row_ptr(i) + d1;
      const double* dg1_dn = df.row_ptr(i) + 2 * d1;
      for (std::size_t m = 0; m < d1; ++m) {
        dh1j[m] += w_up * dg1_up[m] + w_dn * dg1_dn[m];
      }
      const double* dg2_up = df.row_ptr(i) + 3 * d1;
      const double* dg2_dn = df.row_ptr(i) + 3 * d1 + d2;
      double* dh2_ji = &dh2_out(j, i, 0);
      for (std::size_t m = 0; m < d2; ++m) {
        dh2_ji[m] += w_up * dg2_up[m] + w_dn * dg2_dn[m];
      }
    }
  }
}

void build_spinor_sym_features_jet(core::jet::ConstJetView h1_jet,
                                   core::jet::ConstJetView h2_jet,
                                   const double* spins,
                                   core::jet::JetView<double> out_jet) noexcept {
  const std::size_t ne = h1_jet.num_tokens();
  const std::size_t d1 = h1_jet.channels();
  const std::size_t d2 = h2_jet.channels();
  const std::size_t cols_out = 3 * d1 + 2 * d2;
  const std::size_t planes = h1_jet.num_planes();

  for (std::size_t p = 0; p < planes; ++p) {
    core::ConstMatrixView h1_p(h1_jet.data() + p * ne * d1, ne, d1);
    core::ConstTensorView h2_p(h2_jet.data() + p * ne * ne * d2, {ne, ne, d2});
    core::MatrixView<double> out_p(out_jet.data() + p * ne * cols_out, ne, cols_out);
    build_spinor_sym_features_primal(h1_p, h2_p, spins, out_p);
  }
}

void quats_to_group_elements(const std::vector<std::array<double, 4>>& quats,
                             const std::vector<double>& chars,
                             std::size_t ne,
                             std::vector<SpinorGroupElement>& elems_out) {
  const std::size_t G = quats.size();
  elems_out.resize(G);
  const double inv_g_scale = std::pow(static_cast<double>(G), -1.0 / static_cast<double>(ne));
  const cdbl neg_phase = std::exp(cdbl(0.0, kPi / static_cast<double>(ne)));

  for (std::size_t g = 0; g < G; ++g) {
    const double w = quats[g][0];
    const double x = quats[g][1];
    const double y = quats[g][2];
    const double z = quats[g][3];
    // R_so3:
    const double r00 = 1.0 - 2.0 * (y * y + z * z);
    const double r01 = 2.0 * (x * y - w * z);
    const double r02 = 2.0 * (x * z + w * y);
    const double r10 = 2.0 * (x * y + w * z);
    const double r11 = 1.0 - 2.0 * (x * x + z * z);
    const double r12 = 2.0 * (y * z - w * x);
    const double r20 = 2.0 * (x * z - w * y);
    const double r21 = 2.0 * (y * z + w * x);
    const double r22 = 1.0 - 2.0 * (x * x + y * y);
    // Store R_g^T row-major:
    elems_out[g].R_T = {r00, r10, r20, r01, r11, r21, r02, r12, r22};
    const cdbl row_scale = inv_g_scale * ((chars[g] < 0.0) ? neg_phase : cdbl(1.0, 0.0));
    elems_out[g].u00 = cdbl(w, -z) * row_scale;
    elems_out[g].u01 = cdbl(-y, -x) * row_scale;
    elems_out[g].u10 = cdbl(+y, -x) * row_scale;
    elems_out[g].u11 = cdbl(w, +z) * row_scale;
  }
}

std::vector<std::array<double, 4>> tetrahedral_quats() {
  std::vector<std::array<double, 4>> q = {
      {1.0, 0.0, 0.0, 0.0},
      {0.0, 1.0, 0.0, 0.0},
      {0.0, 0.0, 1.0, 0.0},
      {0.0, 0.0, 0.0, 1.0},
  };
  for (double sx : {-1.0, 1.0}) {
    for (double sy : {-1.0, 1.0}) {
      for (double sz : {-1.0, 1.0}) {
        q.push_back({0.5, 0.5 * sx, 0.5 * sy, 0.5 * sz});
      }
    }
  }
  return q;
}

std::vector<std::array<double, 4>> octahedral_quats() {
  auto q = tetrahedral_quats();
  for (int axis = 0; axis < 3; ++axis) {
    for (double sgn : {-1.0, 1.0}) {
      std::array<double, 4> u{kInvSqrt2, 0.0, 0.0, 0.0};
      u[static_cast<std::size_t>(1 + axis)] = sgn * kInvSqrt2;
      q.push_back(u);
    }
  }
  const int pairs[3][2] = {{0, 1}, {0, 2}, {1, 2}};
  for (const auto& pr : pairs) {
    for (double sgn : {-1.0, 1.0}) {
      std::array<double, 4> u{0.0, 0.0, 0.0, 0.0};
      u[static_cast<std::size_t>(1 + pr[0])] = kInvSqrt2;
      u[static_cast<std::size_t>(1 + pr[1])] = sgn * kInvSqrt2;
      q.push_back(u);
    }
  }
  return q;
}

void rotate_coords_group(core::ConstMatrixView R_ne3,
                         const SpinorGroupElement& g,
                         const std::array<double, 3>& center,
                         core::MatrixView<double> R_out) noexcept {
  const std::size_t ne = R_ne3.rows();
  for (std::size_t i = 0; i < ne; ++i) {
    const double dx = R_ne3(i, 0) - center[0];
    const double dy = R_ne3(i, 1) - center[1];
    const double dz = R_ne3(i, 2) - center[2];
    R_out(i, 0) = g.R_T[0] * dx + g.R_T[1] * dy + g.R_T[2] * dz + center[0];
    R_out(i, 1) = g.R_T[3] * dx + g.R_T[4] * dy + g.R_T[5] * dz + center[1];
    R_out(i, 2) = g.R_T[6] * dx + g.R_T[7] * dy + g.R_T[8] * dz + center[2];
  }
}

void rotate_metric_chol_group(const SpinorGroupElement& g,
                              const double* metric_chol_LT,
                              std::size_t ne,
                              double* L_rot_out) noexcept {
  for (std::size_t i = 0; i < ne; ++i) {
    double* dst = L_rot_out + 9 * i;
    if (metric_chol_LT == nullptr) {
      std::memcpy(dst, g.R_T.data(), 9 * sizeof(double));
    } else {
      const double* Li = metric_chol_LT + 9 * i;
      for (int a = 0; a < 3; ++a) {
        for (int b = 0; b < 3; ++b) {
          dst[3 * a + b] =
              g.R_T[3 * a + 0] * Li[0 * 3 + b] + g.R_T[3 * a + 1] * Li[1 * 3 + b] + g.R_T[3 * a + 2] * Li[2 * 3 + b];
        }
      }
    }
  }
}

/// Assemble `[K_eff, N, N]` complex Slater matrices from `[4, K_eff, N, N]` real components.
void assemble_slater_matrices(const double* comp_4_k_n_n,
                              std::size_t K_eff,
                              std::size_t ne,
                              const double* spins,
                              bool continuous_spin,
                              cdbl* mats_k_n_n_out) noexcept {
  const std::size_t plane_sz = K_eff * ne * ne;
  const double* u_re = comp_4_k_n_n + 0 * plane_sz;
  const double* u_im = comp_4_k_n_n + 1 * plane_sz;
  const double* d_re = comp_4_k_n_n + 2 * plane_sz;
  const double* d_im = comp_4_k_n_n + 3 * plane_sz;

  if (continuous_spin) {
    for (std::size_t i = 0; i < ne; ++i) {
      const double ang = spins[i];
      const cdbl cup(std::cos(ang), std::sin(ang));
      const cdbl cdn(std::cos(ang), -std::sin(ang));
      for (std::size_t k = 0; k < K_eff; ++k) {
        const std::size_t base = (k * ne + i) * ne;
        for (std::size_t j = 0; j < ne; ++j) {
          const cdbl u(u_re[base + j], u_im[base + j]);
          const cdbl d(d_re[base + j], d_im[base + j]);
          mats_k_n_n_out[base + j] = cup * u + cdn * d;
        }
      }
    }
  } else {
    for (std::size_t i = 0; i < ne; ++i) {
      const double cup = 0.5 * (1.0 + spins[i]);
      const double cdn = 0.5 * (1.0 - spins[i]);
      for (std::size_t k = 0; k < K_eff; ++k) {
        const std::size_t base = (k * ne + i) * ne;
        for (std::size_t j = 0; j < ne; ++j) {
          mats_k_n_n_out[base + j] =
              cdbl(cup * u_re[base + j] + cdn * d_re[base + j], cup * u_im[base + j] + cdn * d_im[base + j]);
        }
      }
    }
  }
}

PsiVal logdet_sum_complex(const cdbl* mats_k_n_n, std::size_t K_eff, std::size_t ne, core::Arena& arena) {
  core::ArenaScope scope(arena);
  cdbl* phases = arena.alloc<cdbl>(K_eff);
  double* logdets = arena.alloc<double>(K_eff);
  bool* sing = arena.alloc<bool>(K_eff);
  double max_ld = -std::numeric_limits<double>::infinity();

  for (std::size_t k = 0; k < K_eff; ++k) {
    const auto sd = complex_slogdet_and_inv_local(mats_k_n_n + k * ne * ne, ne, nullptr, arena);
    phases[k] = sd.phase;
    logdets[k] = sd.logabsdet;
    sing[k] = sd.singular;
    if (!sd.singular && sd.logabsdet > max_ld)
      max_ld = sd.logabsdet;
  }

  if (!std::isfinite(max_ld)) {
    return PsiVal{0.0, -std::numeric_limits<double>::infinity(), true};
  }
  cdbl Z(0.0, 0.0);
  for (std::size_t k = 0; k < K_eff; ++k) {
    if (!sing[k])
      Z += phases[k] * std::exp(logdets[k] - max_ld);
  }
  const double mag = std::abs(Z);
  if (!(mag > 0.0)) {
    return PsiVal{0.0, -std::numeric_limits<double>::infinity(), true};
  }
  return PsiVal{std::arg(Z), std::log(mag) + max_ld, true};
}

}  // namespace

SpinorWavefunction::SpinorWavefunction(SystemSpec sys, SpinorConfig cfg, std::uint64_t init_seed)
    : sys_(std::move(sys)), cfg_(std::move(cfg)) {
  const std::size_t ne = sys_.num_electrons();
  const std::size_t na = sys_.num_atoms();
  if (ne == 0) {
    throw std::invalid_argument("SpinorWavefunction: System has zero electrons");
  }
  if (sys_.ndim != 3) {
    throw std::invalid_argument("SpinorWavefunction: Only ndim == 3 is supported");
  }
  if (cfg_.determinants == 0) {
    throw std::invalid_argument("SpinorWavefunction: determinants must be >= 1");
  }
  if (cfg_.parity != 0 && cfg_.parity != 1 && cfg_.parity != -1) {
    throw std::invalid_argument("SpinorWavefunction: parity must be 0, +1, or -1");
  }
  if (cfg_.residual_init_scale < 0.0) {
    throw std::invalid_argument("SpinorWavefunction: residual_init_scale must be >= 0");
  }

  const std::string bb = to_lower_str(cfg_.backbone);
  if (bb == "psiformer") {
    is_psiformer_ = true;
  } else if (bb == "ferminet") {
    is_psiformer_ = false;
    if (cfg_.ferminet_hidden_dims.empty()) {
      throw std::invalid_argument("SpinorWavefunction: ferminet_hidden_dims must be non-empty");
    }
  } else {
    throw std::invalid_argument("SpinorWavefunction: unknown backbone '" + cfg_.backbone + "'");
  }

  const std::string sr = to_lower_str(cfg_.spin_representation);
  if (sr == "discrete") {
    continuous_spin_ = false;
  } else if (sr == "continuous") {
    continuous_spin_ = true;
  } else {
    throw std::invalid_argument("SpinorWavefunction: unknown spin_representation '" + cfg_.spin_representation + "'");
  }

  if (continuous_spin_) {
    eff_spin_in_backbone_ = false;
  } else if (!cfg_.j0_projection.empty()) {
    // Finite SO(3) x SU(2) group projection requires spin-free `_spinor_spec`:
    if (cfg_.spin_in_backbone > 0) {
      throw std::invalid_argument("SpinorWavefunction: j0_projection requires spin_in_backbone=false");
    }
    eff_spin_in_backbone_ = false;
  } else if (cfg_.spin_in_backbone < 0) {
    eff_spin_in_backbone_ = !(cfg_.so_adapted_orbitals && cfg_.thomson_cusp);
  } else {
    eff_spin_in_backbone_ = (cfg_.spin_in_backbone != 0) && !(cfg_.so_adapted_orbitals && cfg_.thomson_cusp);
  }

  atoms_tensor_ = sys_.atom_coords_tensor();
  spins_ = sys_.canonical_spins();
  if (continuous_spin_) {
    // Map canonical `+-1` spins to `[0, pi)` angles (`+1 -> 0`, `-1 -> pi/2` orthogonal or `0.0`):
    for (std::size_t i = 0; i < ne; ++i) {
      spins_[i] = (spins_[i] > 0.0) ? 0.25 * kPi : 1.25 * kPi;
    }
  }

  use_thomson_ = cfg_.thomson_cusp && (na > 0);
  use_singularity_ = cfg_.nuclear_singularity && (na > 0);
  so_atoms_ = cfg_.so_adapted_orbitals ? na : 0;
  n_channels_ = 2 + 2 * so_atoms_;

  // Precompute nuclear singularity & ZORA-Thomson sub-core cusp parameters:
  sing_atoms_.resize(na);
  thomson_atoms_.resize(na);
  const double c = cfg_.speed_of_light;
  const double c2 = c * c;
  for (std::size_t a = 0; a < na; ++a) {
    const double z_raw = sys_.atoms[a].charge;
    if (z_raw <= 0.0) {
      sing_atoms_[a] = SingAtom{0.0, (cfg_.singularity_radius > 0.0) ? cfg_.singularity_radius : 0.5};
      thomson_atoms_[a] = ThomsonAtom{};
      continue;
    }
    if (z_raw >= c) {
      throw std::invalid_argument("SpinorWavefunction: nuclear charge Z must satisfy Z < c");
    }
    const double z = std::max(z_raw, 1.0);
    const double rho = (cfg_.singularity_radius > 0.0) ? cfg_.singularity_radius : std::max(0.5, 1.0 / z);
    const int ell = std::max(cfg_.singularity_ell, 0);
    const double s_ell = std::sqrt(static_cast<double>(ell * (ell + 1)) + 1.0 - (z_raw / c) * (z_raw / c)) -
                         static_cast<double>(ell + 1);
    sing_atoms_[a] = SingAtom{s_ell, rho};

    const double s0 = std::sqrt(1.0 - (z / c) * (z / c)) - 1.0;
    const double eps = 1.0 / z;
    const double r_th = z / (2.0 * c2);
    const double gam2 = (z * z) / c2;
    const double e0_s = -0.5 * z * z;
    const double beta1_s = (s0 * (s0 + 3.0) / r_th - z * e0_s / c2) / (2.0 * s0 + 3.0);
    const double t1_s = beta1_s + s0 / rho;

    const double e0_p = -0.125 * z * z;
    const double e_sc = 2.0 * r_th * r_th * e0_p;
    const double q0 = s0 + 2.0;
    const double lhs1 = (2.0 * s0 + 3.0) / (s0 + 1.0);
    const double c1 = (q0 - e_sc / (s0 + 1.0)) / lhs1;
    const double q1 = (-gam2 * c1 - e_sc) / (s0 + 1.0);
    const double c2_coeff = 0.25 * (q1 - e_sc * c1 / (s0 + 2.0));
    const double beta1_p = c1 / r_th;
    const double beta2_p = c2_coeff / (r_th * r_th);

    const double a1 = -s0 / rho;
    const double a2 = 0.5 * s0 * (s0 + 1.0) / (rho * rho);
    const double f2 = -(0.5 * z) / (2.0 * eps);
    const double t1_p = beta1_p - a1;
    const double t2_p = beta2_p - a2 - f2 - a1 * t1_p;
    const double d1_p = std::max(z, -1.5 * t2_p / std::max(t1_p, 1e-12));
    const double b1_p = t1_p + d1_p;
    const double b2_p = t2_p + d1_p * t1_p;
    const double scale_p = z * d1_p / b2_p;
    const double r_sat_p = std::max(4.0, 20.0 / z);

    ThomsonAtom ta;
    ta.z_scale = z;
    ta.eps_cusp = eps;
    ta.t1_s = t1_s;
    ta.b1_p = b1_p;
    ta.b2_p = b2_p;
    ta.d1_p = d1_p;
    ta.scale_p = scale_p;
    ta.r_sat_p = r_sat_p;
    thomson_atoms_[a] = ta;
  }

  // Construct group elements (`1` identity, `C_K` for `target_mj`, or `T`/`O`/`D4_A2` for `j0_projection`):
  const std::string j0_grp = to_upper_str(cfg_.j0_projection);
  if (!j0_grp.empty() && cfg_.has_target_mj) {
    throw std::invalid_argument("SpinorWavefunction: cannot combine j0_projection with target_mj");
  }
  if (!j0_grp.empty()) {
    if (continuous_spin_) {
      throw std::invalid_argument("SpinorWavefunction: j0_projection requires discrete spins");
    }
    if (ne % 2 != 0) {
      throw std::invalid_argument("SpinorWavefunction: j0_projection requires an even electron count");
    }
    if (cfg_.jastrow != JastrowKind::kNone && cfg_.jastrow != JastrowKind::kSpatialEE) {
      throw std::invalid_argument("SpinorWavefunction: j0_projection requires jastrow in ('none', 'spatial_ee')");
    }
    if (cfg_.parity != 0) {
      throw std::invalid_argument("SpinorWavefunction: j0_projection requires parity == 0");
    }
    if (j0_grp == "T") {
      auto quats = tetrahedral_quats();
      std::vector<double> chars(quats.size(), 1.0);
      quats_to_group_elements(quats, chars, ne, group_elems_);
    } else if (j0_grp == "O") {
      auto quats = octahedral_quats();
      std::vector<double> chars(quats.size(), 1.0);
      quats_to_group_elements(quats, chars, ne, group_elems_);
    } else if (j0_grp == "D4_A2") {
      std::vector<std::array<double, 4>> quats = {
          {1.0, 0.0, 0.0, 0.0},
          {kInvSqrt2, 0.0, 0.0, +kInvSqrt2},
          {0.0, 0.0, 0.0, 1.0},
          {kInvSqrt2, 0.0, 0.0, -kInvSqrt2},
          {0.0, 1.0, 0.0, 0.0},
          {0.0, 0.0, 1.0, 0.0},
          {0.0, kInvSqrt2, +kInvSqrt2, 0.0},
          {0.0, kInvSqrt2, -kInvSqrt2, 0.0},
      };
      std::vector<double> chars = {+1.0, +1.0, +1.0, +1.0, -1.0, -1.0, -1.0, -1.0};
      quats_to_group_elements(quats, chars, ne, group_elems_);
    } else {
      throw std::invalid_argument("SpinorWavefunction: unknown j0_projection '" + cfg_.j0_projection +
                                  "' (expected 'T', 'O', or 'D4_A2')");
    }
  } else if (cfg_.has_target_mj) {
    const double two_mj_f = 2.0 * cfg_.target_mj;
    const long long two_mj = static_cast<long long>(std::llround(two_mj_f));
    if (std::abs(two_mj_f - static_cast<double>(two_mj)) > 1e-8) {
      throw std::invalid_argument("SpinorWavefunction: target_mj must be integer or half-integer");
    }
    if (((two_mj - static_cast<long long>(ne)) & 1LL) != 0LL) {
      throw std::invalid_argument("SpinorWavefunction: 2 * target_mj must have the same parity as nelec");
    }
    if (cfg_.mj_projection_order < 2) {
      throw std::invalid_argument("SpinorWavefunction: mj_projection_order must be >= 2");
    }
    const double mj = 0.5 * static_cast<double>(two_mj);
    const std::size_t K_ord = static_cast<std::size_t>(cfg_.mj_projection_order);
    const double inv_k_scale = std::pow(static_cast<double>(K_ord), -1.0 / static_cast<double>(ne));
    group_elems_.resize(K_ord);
    for (std::size_t q = 0; q < K_ord; ++q) {
      const double phi = kTwoPi * static_cast<double>(q) / static_cast<double>(K_ord);
      const double cp = std::cos(phi);
      const double sp = std::sin(phi);
      group_elems_[q].R_T = {cp, +sp, 0.0, -sp, cp, 0.0, 0.0, 0.0, 1.0};
      const double ang_up = phi * (mj / static_cast<double>(ne) - 0.5);
      const double ang_dn = phi * (mj / static_cast<double>(ne) + 0.5);
      group_elems_[q].u00 = inv_k_scale * cdbl(std::cos(ang_up), std::sin(ang_up));
      group_elems_[q].u01 = cdbl(0.0, 0.0);
      group_elems_[q].u10 = cdbl(0.0, 0.0);
      group_elems_[q].u11 = inv_k_scale * cdbl(std::cos(ang_dn), std::sin(ang_dn));
    }
  } else {
    group_elems_.resize(1);
  }

  // Feature layer spec:
  FeatureLayerConfig fl_cfg;
  fl_cfg.kind = FeatureLayerKind::kStandard;
  fl_cfg.rescale_inputs = cfg_.rescale_inputs;
  fl_cfg.zora_features = cfg_.zora_features;
  feat_spec_ = FeatureLayerSpec::from_system(sys_, fl_cfg);

  // Allocate flat `theta_` and `blocks_` in deterministic order:
  //   1. `envelope` (`pi`, `sigma`)
  //   2. `jastrow`
  //   3. `layers/...`
  //   4. `orbital`
  core::PCG64 rng(init_seed);
  std::size_t cur_offset = 0;
  const std::size_t G_rep = group_elems_.size();

  // 1. `envelope` (`[N_atom, n_channels * K_base * N_e]`):
  const std::size_t n_orb = n_channels_ * cfg_.determinants * ne;
  env_meta_.n_orb = n_orb;
  env_meta_.off_pi = cur_offset;
  env_meta_.blk_pi = blocks_.size();
  if (na > 0) {
    ParamBlockMeta b;
    b.name = "envelope/0/pi";
    b.offset = cur_offset;
    b.size = na * n_orb;
    b.weight_decay = false;
    b.kfac_type = ParamBlockType::Diagonal;
    b.shape = {na, n_orb};
    blocks_.push_back(std::move(b));
    theta_.insert(theta_.end(), na * n_orb, 1.0);
    cur_offset += na * n_orb;
  }
  env_meta_.off_sigma = cur_offset;
  env_meta_.blk_sigma = blocks_.size();
  if (na > 0) {
    ParamBlockMeta b;
    b.name = "envelope/0/sigma";
    b.offset = cur_offset;
    b.size = na * n_orb;
    b.weight_decay = false;
    b.kfac_type = ParamBlockType::Diagonal;
    b.shape = {na, n_orb};
    blocks_.push_back(std::move(b));
    theta_.insert(theta_.end(), na * n_orb, 1.0);
    cur_offset += na * n_orb;
  }

  if (cfg_.zora_envelope_init && na > 0) {
    const double n_shell_max = (ne <= 2) ? 1.0 : ((ne <= 10) ? 2.0 : ((ne <= 28) ? 3.0 : 4.0));
    const double inv_sqrt_na = 1.0 / std::sqrt(static_cast<double>(na));
    for (std::size_t a = 0; a < na; ++a) {
      const double z_a = std::max(sys_.atoms[a].charge, 1.0);
      const double sigma_outer = std::max((z_a - static_cast<double>(ne) + 1.0) / n_shell_max, 1.0);
      double* sig_row = theta_.data() + env_meta_.off_sigma + a * n_orb;
      if (ne == 1) {
        if (cfg_.determinants > 1) {
          for (std::size_t k = 0; k < cfg_.determinants; ++k) {
            const double t = static_cast<double>(k) / static_cast<double>(cfg_.determinants - 1);
            const double s_k = z_a * (0.35 * std::pow(1.2 / 0.35, t));
            for (std::size_t ch = 0; ch < n_channels_; ++ch) {
              sig_row[ch * cfg_.determinants + k] = s_k;
            }
          }
        } else {
          std::fill(sig_row, sig_row + n_orb, z_a);
        }
      } else {
        for (std::size_t m = 0; m < n_orb; ++m) {
          const std::size_t orb_idx = m % ne;
          const double t = static_cast<double>(orb_idx) / static_cast<double>(ne - 1);
          sig_row[m] = z_a * std::pow(sigma_outer / z_a, t);
        }
      }
      if (is_psiformer_ && !use_thomson_ && ne > 1) {
        double* pi_row = theta_.data() + env_meta_.off_pi + a * n_orb;
        for (std::size_t m = 0; m < n_orb; ++m) {
          pi_row[m] = std::pow(sig_row[m], 1.5) * inv_sqrt_na;
        }
      }
    }
  }

  // 2. `jastrow`:
  if (cfg_.jastrow == JastrowKind::kSimpleEE && !continuous_spin_) {
    jas_meta_.kind = JastrowKind::kSimpleEE;
    jas_meta_.off_ee_anti = cur_offset;
    jas_meta_.blk_ee_anti = blocks_.size();
    {
      ParamBlockMeta b;
      b.name = "jastrow/ee_anti";
      b.offset = cur_offset;
      b.size = 1;
      b.weight_decay = false;
      b.kfac_type = ParamBlockType::Diagonal;
      b.shape = {1};
      blocks_.push_back(std::move(b));
      theta_.push_back(1.0);
      cur_offset += 1;
    }
    jas_meta_.off_ee_par = cur_offset;
    jas_meta_.blk_ee_par = blocks_.size();
    {
      ParamBlockMeta b;
      b.name = "jastrow/ee_par";
      b.offset = cur_offset;
      b.size = 1;
      b.weight_decay = false;
      b.kfac_type = ParamBlockType::Diagonal;
      b.shape = {1};
      blocks_.push_back(std::move(b));
      theta_.push_back(1.0);
      cur_offset += 1;
    }
  } else if ((cfg_.jastrow == JastrowKind::kSimpleEE && continuous_spin_) || cfg_.jastrow == JastrowKind::kSpatialEE) {
    jas_meta_.kind = JastrowKind::kSpatialEE;
    jas_meta_.spatial_cusp = (cfg_.jastrow == JastrowKind::kSpatialEE) ? 0.5 : 0.375;
    jas_meta_.off_ee_iso = cur_offset;
    jas_meta_.blk_ee_iso = blocks_.size();
    {
      ParamBlockMeta b;
      b.name = "jastrow/ee_iso";
      b.offset = cur_offset;
      b.size = 1;
      b.weight_decay = false;
      b.kfac_type = ParamBlockType::Diagonal;
      b.shape = {1};
      blocks_.push_back(std::move(b));
      theta_.push_back(1.0);
      cur_offset += 1;
    }
  } else {
    jas_meta_.kind = JastrowKind::kNone;
  }

  auto alloc_linear = [&](const std::string& name, std::size_t in_d, std::size_t out_d, bool bias,
                          std::size_t rep_count, LinearMeta& lm, double w_scale_post = 1.0, bool zero_bias = false) {
    lm.in_dim = in_d;
    lm.out_dim = out_d;
    lm.has_bias = bias;
    const std::size_t sz_b = bias ? out_d : 0;
    const std::size_t sz_w = in_d * out_d;
    if (bias) {
      lm.off_b = cur_offset;
      const std::size_t b0 = theta_.size();
      theta_.resize(b0 + sz_b, 0.0);
      if (!zero_bias) {
        rng.fill_normal(theta_.data() + b0, sz_b, 0.0, 1.0);
      }
      cur_offset += sz_b;
    }
    lm.off_w = cur_offset;
    const std::size_t w0 = theta_.size();
    theta_.resize(w0 + sz_w);
    const double std_w = w_scale_post / std::sqrt(static_cast<double>(in_d));
    rng.fill_normal(theta_.data() + w0, sz_w, 0.0, std_w);
    cur_offset += sz_w;

    lm.blk_idx = blocks_.size();
    ParamBlockMeta b;
    b.name = name;
    b.offset = lm.off_w;
    b.size = sz_w + sz_b;
    b.in_dim = in_d;
    b.out_dim = out_d;
    b.repeat_count = rep_count;
    b.has_bias = bias;
    b.bias_offset = lm.off_b;
    b.weight_decay = true;
    b.kfac_type = ParamBlockType::RepeatedDenseKronecker;
    b.shape = {in_d, out_d};
    blocks_.push_back(std::move(b));
  };

  auto alloc_norm = [&](const std::string& pfx, std::size_t dim, NormMeta& nm) {
    nm.has_offset = (cfg_.norm_type == SpinorNormKind::kLayerNorm);
    if (nm.has_offset) {
      nm.off_offset = cur_offset;
      nm.blk_offset = blocks_.size();
      ParamBlockMeta b;
      b.name = pfx + "offset";
      b.offset = cur_offset;
      b.size = dim;
      b.weight_decay = false;
      b.kfac_type = ParamBlockType::ScaleShiftDiagonal;
      b.shape = {dim};
      blocks_.push_back(std::move(b));
      theta_.insert(theta_.end(), dim, 0.0);
      cur_offset += dim;
    }
    nm.off_scale = cur_offset;
    nm.blk_scale = blocks_.size();
    {
      ParamBlockMeta b;
      b.name = pfx + "scale";
      b.offset = cur_offset;
      b.size = dim;
      b.weight_decay = false;
      b.kfac_type = ParamBlockType::ScaleShiftDiagonal;
      b.shape = {dim};
      blocks_.push_back(std::move(b));
      theta_.insert(theta_.end(), dim, 1.0);
      cur_offset += dim;
    }
  };

  // 3. Backbone layers:
  if (is_psiformer_) {
    const std::size_t d_attn = cfg_.num_heads * cfg_.heads_dim;
    d_orb_in_ = d_attn;
    const std::size_t d_embed = feat_spec_.d1_in + (eff_spin_in_backbone_ ? 1 : 0);
    const bool res_scaled = (cfg_.residual_init_scale != 1.0);

    attn_metas_.resize(cfg_.num_layers);
    for (std::size_t l = 0; l < cfg_.num_layers; ++l) {
      const std::string pfx = "layers/attention/" + std::to_string(l) + "/";
      alloc_linear(pfx + "attn_output", d_attn, d_attn, false, G_rep * ne, attn_metas_[l].attn_output,
                   cfg_.residual_init_scale, false);
      alloc_linear(pfx + "k_w", d_attn, d_attn, false, G_rep * ne, attn_metas_[l].k_w);
      alloc_linear(pfx + "q_w", d_attn, d_attn, false, G_rep * ne, attn_metas_[l].q_w);
      alloc_linear(pfx + "v_w", d_attn, d_attn, false, G_rep * ne, attn_metas_[l].v_w);
    }

    alloc_linear("layers/embed", d_embed, d_attn, false, G_rep * ne, embed_meta_);

    if (cfg_.norm_type != SpinorNormKind::kNone) {
      if (cfg_.final_norm) {
        alloc_norm("layers/final_ln/", d_attn, final_norm_meta_);
      }
      norm_metas_.resize(cfg_.num_layers);
      for (std::size_t l = 0; l < cfg_.num_layers; ++l) {
        alloc_norm("layers/ln/" + std::to_string(l) + "/0/", d_attn, norm_metas_[l].first);
        alloc_norm("layers/ln/" + std::to_string(l) + "/1/", d_attn, norm_metas_[l].second);
      }
    }

    mlp_metas_.resize(cfg_.num_layers);
    for (std::size_t l = 0; l < cfg_.num_layers; ++l) {
      const std::size_t n_mlp = cfg_.mlp_hidden_dims.size() + 1;
      mlp_metas_[l].resize(n_mlp);
      for (std::size_t p = 0; p < n_mlp; ++p) {
        const std::size_t din = (p == 0) ? d_attn : cfg_.mlp_hidden_dims[p - 1];
        const std::size_t dout = (p < cfg_.mlp_hidden_dims.size()) ? cfg_.mlp_hidden_dims[p] : d_attn;
        const bool is_last = (p + 1 == n_mlp);
        const std::string name = "layers/mlp/" + std::to_string(l) + "/" + std::to_string(p);
        alloc_linear(name, din, dout, true, G_rep * ne, mlp_metas_[l][p], is_last ? cfg_.residual_init_scale : 1.0,
                     is_last && res_scaled);
      }
    }
  } else {
    const std::size_t L = cfg_.ferminet_hidden_dims.size();
    fermi_metas_.resize(L);
    std::size_t d1_cur = feat_spec_.d1_in + 1;
    std::size_t d2_cur = feat_spec_.d2_in + 1;
    for (std::size_t l = 0; l < L; ++l) {
      FermiStreamMeta& fm = fermi_metas_[l];
      fm.has_single = true;
      fm.has_double = (l + 1 < L);
      fm.d1_in = d1_cur;
      fm.d2_in = d2_cur;
      fm.d1_sym_in = 3 * d1_cur + 2 * d2_cur;
      fm.d1_out = cfg_.ferminet_hidden_dims[l].first;
      fm.d2_out = cfg_.ferminet_hidden_dims[l].second;
      const std::string pfx = "layers/streams/" + std::to_string(l) + "/";
      if (fm.has_double) {
        alloc_linear(pfx + "double", fm.d2_in, fm.d2_out, true, G_rep * ne * ne, fm.doubles);
      }
      alloc_linear(pfx + "single", fm.d1_sym_in, fm.d1_out, true, G_rep * ne, fm.single);
      d1_cur = fm.d1_out;
      d2_cur = fm.d2_out;
    }
    d_orb_in_ = d1_cur;
  }

  // 4. Fused complex `orbital/0` linear head (`[d_orb_in_, 2 * n_orb]`):
  alloc_linear(cfg_.bias_orbitals ? "orbital/0" : "orbital/0/w", d_orb_in_, 2 * n_orb, cfg_.bias_orbitals, G_rep * ne,
               orbital_meta_);
  assert(cur_offset == theta_.size());
}

void SpinorWavefunction::get_params(double* out) const {
  if (!theta_.empty()) {
    std::memcpy(out, theta_.data(), theta_.size() * sizeof(double));
  }
}

void SpinorWavefunction::set_params(const double* in) {
  if (!theta_.empty()) {
    std::memcpy(theta_.data(), in, theta_.size() * sizeof(double));
  }
}

void SpinorWavefunction::set_current_spins(const double* spins, std::size_t n) {
  if (n != sys_.num_electrons()) {
    throw std::invalid_argument("SpinorWavefunction::set_current_spins: length mismatch");
  }
  std::memcpy(spins_.data(), spins, n * sizeof(double));
}

// =============================================================================
// Jastrow & Nuclear Singularity Helpers
// =============================================================================

double SpinorWavefunction::eval_spinor_jastrow(core::ConstMatrixView R,
                                               const double* spins,
                                               const double* metric_chol_LT,
                                               double* grad_j_3n_out,
                                               double* lap_j_out,
                                               core::Arena& arena) const {
  const std::size_t ne = sys_.num_electrons();
  const std::size_t D = 3 * ne;
  if (grad_j_3n_out != nullptr)
    std::memset(grad_j_3n_out, 0, D * sizeof(double));
  if (lap_j_out != nullptr)
    *lap_j_out = 0.0;
  if (jas_meta_.kind == JastrowKind::kNone || ne <= 1)
    return 0.0;

  core::ConstMatrixView R_ne3(R.data(), ne, 3);
  if (jas_meta_.kind == JastrowKind::kSpatialEE) {
    JastrowSpec js;
    js.kind = JastrowKind::kSpatialEE;
    js.nelec = ne;
    js.spatial_cusp = jas_meta_.spatial_cusp;
    js.off_ee_iso = jas_meta_.off_ee_iso;
    js.block_idx_ee_iso = jas_meta_.blk_ee_iso;
    if (grad_j_3n_out == nullptr && lap_j_out == nullptr) {
      core::ArenaScope scope(arena);
      const RawCoordFeatures raw = construct_raw_coord_features(R_ne3, atoms_tensor_.matrix_view(), arena);
      return eval_jastrow_primal(js, theta_.data(), raw);
    }
    core::ArenaScope scope(arena);
    double* g_tmp = (grad_j_3n_out != nullptr) ? grad_j_3n_out : arena.alloc_zero<double>(D);
    const auto [j_val, j_lap] = eval_jastrow_jet_accum(js, theta_.data(), R_ne3, metric_chol_LT, g_tmp, arena);
    if (lap_j_out != nullptr)
      *lap_j_out = j_lap;
    return j_val;
  }

  // Dynamical-spin `SimpleEE`:
  const double a_par = std::abs(theta_[jas_meta_.off_ee_par]);
  const double a_anti = std::abs(theta_[jas_meta_.off_ee_anti]);
  const double c_par_a2 = 0.25 * a_par * a_par;
  const double c_anti_a2 = 0.5 * a_anti * a_anti;

  double j_val = 0.0;
  double j_lap = 0.0;
  for (std::size_t i = 0; i < ne; ++i) {
    for (std::size_t j = i + 1; j < ne; ++j) {
      const double dx = R_ne3(i, 0) - R_ne3(j, 0);
      const double dy = R_ne3(i, 1) - R_ne3(j, 1);
      const double dz = R_ne3(i, 2) - R_ne3(j, 2);
      const double r2 = dx * dx + dy * dy + dz * dz;
      const double r = std::sqrt(r2);
      const double sp = spins[i] * spins[j];
      const double w_par = 0.5 * (1.0 + sp);
      const double w_anti = 0.5 * (1.0 - sp);
      const double inv_par = 1.0 / (a_par + r);
      const double inv_anti = 1.0 / (a_anti + r);
      j_val += -w_par * c_par_a2 * inv_par - w_anti * c_anti_a2 * inv_anti;

      if ((grad_j_3n_out != nullptr || lap_j_out != nullptr) && r > 1e-30) {
        const double u1 = w_par * c_par_a2 * inv_par * inv_par + w_anti * c_anti_a2 * inv_anti * inv_anti;
        const double u2 = -2.0 * (w_par * c_par_a2 * inv_par * inv_par * inv_par +
                                  w_anti * c_anti_a2 * inv_anti * inv_anti * inv_anti);
        const double inv_r = 1.0 / r;
        const double rx = dx * inv_r;
        const double ry = dy * inv_r;
        const double rz = dz * inv_r;
        const double g_euc[3] = {u1 * rx, u1 * ry, u1 * rz};

        if (metric_chol_LT == nullptr) {
          if (grad_j_3n_out != nullptr) {
            for (int c = 0; c < 3; ++c) {
              grad_j_3n_out[3 * i + c] += g_euc[c];
              grad_j_3n_out[3 * j + c] -= g_euc[c];
            }
          }
          j_lap += 2.0 * (u2 + 2.0 * u1 * inv_r);
        } else {
          const double* Li = metric_chol_LT + 9 * i;
          const double* Lj = metric_chol_LT + 9 * j;
          if (grad_j_3n_out != nullptr) {
            for (int b = 0; b < 3; ++b) {
              grad_j_3n_out[3 * i + b] +=
                  Li[0 * 3 + b] * g_euc[0] + Li[1 * 3 + b] * g_euc[1] + Li[2 * 3 + b] * g_euc[2];
              grad_j_3n_out[3 * j + b] -=
                  Lj[0 * 3 + b] * g_euc[0] + Lj[1 * 3 + b] * g_euc[1] + Lj[2 * 3 + b] * g_euc[2];
            }
          }
          const double rr[3] = {rx, ry, rz};
          double tr_m = 0.0;
          double rhat_m_rhat = 0.0;
          for (int a = 0; a < 3; ++a) {
            for (int b = 0; b < 3; ++b) {
              double mab = 0.0;
              for (int k = 0; k < 3; ++k) {
                mab += Li[3 * a + k] * Li[3 * b + k] + Lj[3 * a + k] * Lj[3 * b + k];
              }
              if (a == b)
                tr_m += mab;
              rhat_m_rhat += rr[a] * mab * rr[b];
            }
          }
          j_lap += u2 * rhat_m_rhat + (u1 * inv_r) * (tr_m - rhat_m_rhat);
        }
      }
    }
  }
  if (lap_j_out != nullptr)
    *lap_j_out = j_lap;
  return j_val;
}

void SpinorWavefunction::eval_spin_flip_jastrow_deltas(core::ConstMatrixView R,
                                                       const double* spins,
                                                       double* delta_j_ne_out,
                                                       double* grad_delta_j_ne_x_3n_out) const {
  const std::size_t ne = sys_.num_electrons();
  const std::size_t D = 3 * ne;
  if (delta_j_ne_out != nullptr)
    std::memset(delta_j_ne_out, 0, ne * sizeof(double));
  if (grad_delta_j_ne_x_3n_out != nullptr) {
    std::memset(grad_delta_j_ne_x_3n_out, 0, ne * D * sizeof(double));
  }
  if (continuous_spin_ || jas_meta_.kind != JastrowKind::kSimpleEE || ne <= 1)
    return;

  core::ConstMatrixView R_ne3(R.data(), ne, 3);
  const double a_par = std::abs(theta_[jas_meta_.off_ee_par]);
  const double a_anti = std::abs(theta_[jas_meta_.off_ee_anti]);
  const double c_par_a2 = 0.25 * a_par * a_par;
  const double c_anti_a2 = 0.5 * a_anti * a_anti;

  for (std::size_t i = 0; i < ne; ++i) {
    double dj_i = 0.0;
    for (std::size_t j = 0; j < ne; ++j) {
      if (j == i)
        continue;
      const double dx = R_ne3(i, 0) - R_ne3(j, 0);
      const double dy = R_ne3(i, 1) - R_ne3(j, 1);
      const double dz = R_ne3(i, 2) - R_ne3(j, 2);
      const double r = std::sqrt(dx * dx + dy * dy + dz * dz);
      const double inv_par = 1.0 / (a_par + r);
      const double inv_anti = 1.0 / (a_anti + r);
      const double u_diff = (-c_par_a2 * inv_par) - (-c_anti_a2 * inv_anti);
      const double coeff = -spins[i] * spins[j];
      dj_i += coeff * u_diff;
      if (grad_delta_j_ne_x_3n_out != nullptr && r > 1e-30) {
        const double du_diff = c_par_a2 * inv_par * inv_par - c_anti_a2 * inv_anti * inv_anti;
        const double g_scale = (coeff * du_diff) / r;
        const double gx = g_scale * dx;
        const double gy = g_scale * dy;
        const double gz = g_scale * dz;
        double* g_row = grad_delta_j_ne_x_3n_out + i * D;
        g_row[3 * i + 0] += gx;
        g_row[3 * i + 1] += gy;
        g_row[3 * i + 2] += gz;
        g_row[3 * j + 0] -= gx;
        g_row[3 * j + 1] -= gy;
        g_row[3 * j + 2] -= gz;
      }
    }
    if (delta_j_ne_out != nullptr)
      delta_j_ne_out[i] = dj_i;
  }
}

double SpinorWavefunction::eval_spinor_singularity(core::ConstMatrixView R,
                                                   const double* metric_chol_LT,
                                                   double* grad_s_3n_out,
                                                   double* lap_s_out) const {
  const std::size_t ne = sys_.num_electrons();
  const std::size_t na = sys_.num_atoms();
  const std::size_t D = 3 * ne;
  if (grad_s_3n_out != nullptr)
    std::memset(grad_s_3n_out, 0, D * sizeof(double));
  if (lap_s_out != nullptr)
    *lap_s_out = 0.0;
  if (!use_singularity_ || na == 0)
    return 0.0;

  core::ConstMatrixView R_ne3(R.data(), ne, 3);
  double val_tot = 0.0;
  double lap_tot = 0.0;

  for (std::size_t i = 0; i < ne; ++i) {
    double gi_euc[3]{0.0, 0.0, 0.0};
    const double* Li = (metric_chol_LT != nullptr) ? (metric_chol_LT + 9 * i) : nullptr;
    double M_i[9]{};
    double tr_M = 3.0;
    if (Li != nullptr) {
      tr_M = 0.0;
      for (int a = 0; a < 3; ++a) {
        for (int b = 0; b < 3; ++b) {
          M_i[3 * a + b] =
              Li[3 * a + 0] * Li[3 * b + 0] + Li[3 * a + 1] * Li[3 * b + 1] + Li[3 * a + 2] * Li[3 * b + 2];
        }
        tr_M += M_i[3 * a + a];
      }
    }

    for (std::size_t a = 0; a < na; ++a) {
      const double s = sing_atoms_[a].s;
      if (s == 0.0)
        continue;
      const double rho = sing_atoms_[a].rho;
      const double dx = R_ne3(i, 0) - atoms_tensor_(a, 0);
      const double dy = R_ne3(i, 1) - atoms_tensor_(a, 1);
      const double dz = R_ne3(i, 2) - atoms_tensor_(a, 2);
      const double r2 = dx * dx + dy * dy + dz * dz;
      const double r = std::sqrt(r2);
      const double r_safe = std::max(r, 1e-300);
      const double inv_rp = 1.0 / (r + rho);
      val_tot += s * (std::log(r_safe) - std::log(r + rho));

      if ((grad_s_3n_out != nullptr || lap_s_out != nullptr) && r > 1e-300) {
        const double inv_r2 = 1.0 / r2;
        const double c_grad = s * rho * inv_r2 * inv_rp;
        gi_euc[0] += c_grad * dx;
        gi_euc[1] += c_grad * dy;
        gi_euc[2] += c_grad * dz;

        if (Li == nullptr) {
          lap_tot += s * rho * (rho * inv_r2) * inv_rp * inv_rp;
        } else {
          const double d_vec[3] = {dx, dy, dz};
          double d_M_d = 0.0;
          for (int p = 0; p < 3; ++p) {
            for (int q = 0; q < 3; ++q)
              d_M_d += d_vec[p] * M_i[3 * p + q] * d_vec[q];
          }
          const double rhat_M_rhat = d_M_d * inv_r2;
          const double f_p_over_r = s * rho * inv_r2 * inv_rp;
          const double f_pp = -s * rho * (2.0 * r + rho) * inv_r2 * inv_rp * inv_rp;
          lap_tot += f_p_over_r * tr_M + (f_pp - f_p_over_r) * rhat_M_rhat;
        }
      }
    }

    if (grad_s_3n_out != nullptr) {
      if (Li == nullptr) {
        grad_s_3n_out[3 * i + 0] = gi_euc[0];
        grad_s_3n_out[3 * i + 1] = gi_euc[1];
        grad_s_3n_out[3 * i + 2] = gi_euc[2];
      } else {
        for (int b = 0; b < 3; ++b) {
          grad_s_3n_out[3 * i + b] = Li[0 * 3 + b] * gi_euc[0] + Li[1 * 3 + b] * gi_euc[1] + Li[2 * 3 + b] * gi_euc[2];
        }
      }
    }
  }

  if (lap_s_out != nullptr)
    *lap_s_out = lap_tot;
  return val_tot;
}

// =============================================================================
// Single-Geometry Spinor Orbital Component Evaluators (`Primal`, `Jet`, `VJP`)
// =============================================================================

void SpinorWavefunction::eval_single_geom_components_primal(core::ConstMatrixView R_ne3,
                                                            const double* spins_bb,
                                                            double* comp_4_kb_n_n_out,
                                                            core::Arena& arena) const {
  core::ArenaScope scope(arena);
  const std::size_t ne = sys_.num_electrons();
  const std::size_t na = sys_.num_atoms();
  const std::size_t Kb = cfg_.determinants;
  const std::size_t M_det = Kb * ne;  // per-channel complex orbital count per electron

  RawCoordFeatures raw = construct_raw_coord_features(R_ne3, atoms_tensor_.matrix_view(), arena);

  // Save exact `r_ae` and compute Thomson radial factors if enabled:
  double* r_exact = arena.alloc<double>(std::max<std::size_t>(ne * na, 1));
  if (na > 0)
    std::memcpy(r_exact, raw.r_ae.data(), ne * na * sizeof(double));

  double* c_s_tot = nullptr;
  double* c_p_atoms = nullptr;
  if (use_thomson_ && na > 0) {
    c_s_tot = arena.alloc<double>(ne);
    c_p_atoms = arena.alloc<double>(ne * na);
    double* log_cs_atom = arena.alloc<double>(na);
    for (std::size_t i = 0; i < ne; ++i) {
      double log_tot = 0.0;
      for (std::size_t a = 0; a < na; ++a) {
        const ThomsonAtom& ta = thomson_atoms_[a];
        const double r = r_exact[i * na + a];
        const double S = std::sqrt(r * r + ta.eps_cusp * ta.eps_cusp);
        const double r_sm = (r * r) / (S + ta.eps_cusp);
        raw.r_ae(i, a) = r_sm;
        const double r_cusp = (ta.eps_cusp * (r + r_sm)) / (S + r);
        log_cs_atom[a] = ta.t1_s * r_cusp;
        log_tot += log_cs_atom[a];
      }
      c_s_tot[i] = std::exp(log_tot);
      for (std::size_t a = 0; a < na; ++a) {
        const ThomsonAtom& ta = thomson_atoms_[a];
        const double r = r_exact[i * na + a];
        const double num_p = 1.0 + ta.b1_p * r + ta.b2_p * r * r;
        const double den_p = (1.0 + ta.d1_p * r) * std::sqrt(1.0 + (r / ta.r_sat_p) * (r / ta.r_sat_p));
        c_p_atoms[i * na + a] = ta.scale_p * (num_p / den_p) * std::exp(log_tot - log_cs_atom[a]);
      }
    }
  }

  // Backbone -> `h_to_orb [ne, d_orb_in_]`:
  core::MatrixView<double> h_to_orb = core::make_arena_matrix<double>(arena, ne, d_orb_in_, false);
  if (is_psiformer_) {
    const std::size_t d_attn = d_orb_in_;
    const std::size_t d_emb = embed_meta_.in_dim;
    core::MatrixView<double> ae_feat = core::make_arena_matrix<double>(arena, ne, feat_spec_.d1_in, false);
    eval_input_features_primal(feat_spec_, raw, ae_feat, core::TensorView<double>{});

    core::MatrixView<double> feat = core::make_arena_matrix<double>(arena, ne, d_emb, false);
    for (std::size_t i = 0; i < ne; ++i) {
      std::memcpy(feat.row_ptr(i), ae_feat.row_ptr(i), feat_spec_.d1_in * sizeof(double));
      if (eff_spin_in_backbone_) {
        feat(i, feat_spec_.d1_in) = (spins_bb != nullptr) ? spins_bb[i] : 0.0;
      }
    }
    core::linalg::gemm(feat, core::ConstMatrixView(theta_.data() + embed_meta_.off_w, d_emb, d_attn), h_to_orb);

    const bool pre_norm = (cfg_.norm_type != SpinorNormKind::kNone) && (cfg_.norm_position == SpinorNormPosition::kPre);
    const bool post_norm =
        (cfg_.norm_type != SpinorNormKind::kNone) && (cfg_.norm_position == SpinorNormPosition::kPost);
    core::MatrixView<double> attn_out = core::make_arena_matrix<double>(arena, ne, d_attn, false);
    core::MatrixView<double> h_sub = core::make_arena_matrix<double>(arena, ne, d_attn, false);

    for (std::size_t l = 0; l < cfg_.num_layers; ++l) {
      core::MatrixView<double> attn_in = h_to_orb;
      if (pre_norm) {
        std::memcpy(h_sub.data(), h_to_orb.data(), ne * d_attn * sizeof(double));
        const NormMeta& nm0 = norm_metas_[l].first;
        apply_norm_primal_inplace(cfg_.norm_type, h_sub, theta_.data() + nm0.off_scale,
                                  nm0.has_offset ? (theta_.data() + nm0.off_offset) : nullptr);
        attn_in = h_sub;
      }
      const AttentionMeta& am = attn_metas_[l];
      eval_self_attention_primal_local(attn_in, core::ConstMatrixView(theta_.data() + am.q_w.off_w, d_attn, d_attn),
                                       core::ConstMatrixView(theta_.data() + am.k_w.off_w, d_attn, d_attn),
                                       core::ConstMatrixView(theta_.data() + am.v_w.off_w, d_attn, d_attn),
                                       core::ConstMatrixView(theta_.data() + am.attn_output.off_w, d_attn, d_attn),
                                       cfg_.num_heads, cfg_.heads_dim, attn_out, arena);
      core::linalg::axpy(ne * d_attn, 1.0, attn_out.data(), h_to_orb.data());
      if (post_norm) {
        const NormMeta& nm0 = norm_metas_[l].first;
        apply_norm_primal_inplace(cfg_.norm_type, h_to_orb, theta_.data() + nm0.off_scale,
                                  nm0.has_offset ? (theta_.data() + nm0.off_offset) : nullptr);
      }

      core::MatrixView<double> z = h_to_orb;
      if (pre_norm) {
        std::memcpy(h_sub.data(), h_to_orb.data(), ne * d_attn * sizeof(double));
        const NormMeta& nm1 = norm_metas_[l].second;
        apply_norm_primal_inplace(cfg_.norm_type, h_sub, theta_.data() + nm1.off_scale,
                                  nm1.has_offset ? (theta_.data() + nm1.off_offset) : nullptr);
        z = h_sub;
      }
      const std::size_t n_mlp = mlp_metas_[l].size();
      for (std::size_t p = 0; p < n_mlp; ++p) {
        const LinearMeta& mm = mlp_metas_[l][p];
        core::MatrixView<double> z_nxt = core::make_arena_matrix<double>(arena, ne, mm.out_dim, false);
        core::linalg::gemm(z, core::ConstMatrixView(theta_.data() + mm.off_w, mm.in_dim, mm.out_dim), z_nxt);
        const double* b = theta_.data() + mm.off_b;
        const bool omit_tanh = cfg_.mlp_linear_out && (p + 1 == n_mlp);
        for (std::size_t i = 0; i < ne; ++i) {
          double* row = z_nxt.row_ptr(i);
          if (omit_tanh) {
            for (std::size_t m = 0; m < mm.out_dim; ++m)
              row[m] += b[m];
          } else {
            for (std::size_t m = 0; m < mm.out_dim; ++m)
              row[m] = std::tanh(row[m] + b[m]);
          }
        }
        z = z_nxt;
      }
      core::linalg::axpy(ne * d_attn, 1.0, z.data(), h_to_orb.data());
      if (post_norm) {
        const NormMeta& nm1 = norm_metas_[l].second;
        apply_norm_primal_inplace(cfg_.norm_type, h_to_orb, theta_.data() + nm1.off_scale,
                                  nm1.has_offset ? (theta_.data() + nm1.off_offset) : nullptr);
      }
    }

    if (cfg_.norm_type != SpinorNormKind::kNone && cfg_.final_norm) {
      apply_norm_primal_inplace(cfg_.norm_type, h_to_orb, theta_.data() + final_norm_meta_.off_scale,
                                final_norm_meta_.has_offset ? (theta_.data() + final_norm_meta_.off_offset) : nullptr);
    }
  } else {
    // Spinor-FermiNet 1e + 2e streams:
    core::MatrixView<double> ae_feat = core::make_arena_matrix<double>(arena, ne, feat_spec_.d1_in, false);
    core::TensorView<double> ee_feat = core::make_arena_tensor<double>(arena, {ne, ne, feat_spec_.d2_in}, false);
    eval_input_features_primal(feat_spec_, raw, ae_feat, ee_feat);

    core::MatrixView<double> h1 = core::make_arena_matrix<double>(arena, ne, feat_spec_.d1_in + 1, false);
    core::TensorView<double> h2 = core::make_arena_tensor<double>(arena, {ne, ne, feat_spec_.d2_in + 1}, false);
    for (std::size_t i = 0; i < ne; ++i) {
      std::memcpy(h1.row_ptr(i), ae_feat.row_ptr(i), feat_spec_.d1_in * sizeof(double));
      const double si = (eff_spin_in_backbone_ && spins_bb != nullptr) ? spins_bb[i] : 0.0;
      h1(i, feat_spec_.d1_in) = si;
      for (std::size_t j = 0; j < ne; ++j) {
        std::memcpy(&h2(i, j, 0), &ee_feat(i, j, 0), feat_spec_.d2_in * sizeof(double));
        const double sj = (eff_spin_in_backbone_ && spins_bb != nullptr) ? spins_bb[j] : 0.0;
        h2(i, j, feat_spec_.d2_in) = (i == j) ? 0.0 : (si * sj);
      }
    }

    const double* sp_sym = eff_spin_in_backbone_ ? spins_bb : nullptr;
    for (std::size_t l = 0; l < fermi_metas_.size(); ++l) {
      const FermiStreamMeta& fm = fermi_metas_[l];
      core::MatrixView<double> sym = core::make_arena_matrix<double>(arena, ne, fm.d1_sym_in, false);
      build_spinor_sym_features_primal(h1, h2, sp_sym, sym);

      core::MatrixView<double> h1_nxt =
          (l + 1 == fermi_metas_.size()) ? h_to_orb : core::make_arena_matrix<double>(arena, ne, fm.d1_out, false);
      core::linalg::gemm(sym, core::ConstMatrixView(theta_.data() + fm.single.off_w, fm.d1_sym_in, fm.d1_out), h1_nxt);
      const double* b1 = theta_.data() + fm.single.off_b;
      for (std::size_t i = 0; i < ne; ++i) {
        double* r1 = h1_nxt.row_ptr(i);
        for (std::size_t m = 0; m < fm.d1_out; ++m)
          r1[m] = std::tanh(r1[m] + b1[m]);
        if (fm.d1_in == fm.d1_out) {
          const double* prev = h1.row_ptr(i);
          for (std::size_t m = 0; m < fm.d1_out; ++m)
            r1[m] = (prev[m] + r1[m]) * kInvSqrt2;
        }
      }
      h1 = h1_nxt;

      if (fm.has_double) {
        core::TensorView<double> h2_nxt = core::make_arena_tensor<double>(arena, {ne, ne, fm.d2_out}, false);
        core::ConstMatrixView h2_mat(h2.data(), ne * ne, fm.d2_in);
        core::MatrixView<double> h2_nxt_mat(h2_nxt.data(), ne * ne, fm.d2_out);
        core::linalg::gemm(h2_mat, core::ConstMatrixView(theta_.data() + fm.doubles.off_w, fm.d2_in, fm.d2_out),
                           h2_nxt_mat);
        const double* b2 = theta_.data() + fm.doubles.off_b;
        for (std::size_t p = 0; p < ne * ne; ++p) {
          double* r2 = h2_nxt_mat.row_ptr(p);
          for (std::size_t m = 0; m < fm.d2_out; ++m)
            r2[m] = std::tanh(r2[m] + b2[m]);
          if (fm.d2_in == fm.d2_out) {
            const double* prev = h2_mat.row_ptr(p);
            for (std::size_t m = 0; m < fm.d2_out; ++m)
              r2[m] = (prev[m] + r2[m]) * kInvSqrt2;
          }
        }
        h2 = h2_nxt;
      }
    }
  }

  // Linear orbital projection `[ne, d_orb_in_] * [d_orb_in_, 2 * n_orb]`:
  const std::size_t n_orb = env_meta_.n_orb;
  core::MatrixView<double> raw_orb = core::make_arena_matrix<double>(arena, ne, 2 * n_orb, false);
  core::linalg::gemm(h_to_orb, core::ConstMatrixView(theta_.data() + orbital_meta_.off_w, d_orb_in_, 2 * n_orb),
                     raw_orb);
  if (orbital_meta_.has_bias) {
    const double* bo = theta_.data() + orbital_meta_.off_b;
    for (std::size_t i = 0; i < ne; ++i) {
      double* r = raw_orb.row_ptr(i);
      for (std::size_t m = 0; m < 2 * n_orb; ++m)
        r[m] += bo[m];
    }
  }

  // Pre-determinant isotropic envelope (`norm_scale = (max(sigma, 0.5)^1.5)/sqrt(na)` if `use_thomson_ && ne > 1`):
  core::MatrixView<double> env = core::make_arena_matrix<double>(arena, ne, n_orb, true);
  if (na > 0) {
    const bool norm_env = use_thomson_ && (ne > 1);
    const double inv_sqrt_na = 1.0 / std::sqrt(static_cast<double>(na));
    for (std::size_t a = 0; a < na; ++a) {
      const double* pi_a = theta_.data() + env_meta_.off_pi + a * n_orb;
      const double* sig_a = theta_.data() + env_meta_.off_sigma + a * n_orb;
      for (std::size_t i = 0; i < ne; ++i) {
        const double r_in = raw.r_ae(i, a);
        double* env_i = env.row_ptr(i);
        if (norm_env) {
          for (std::size_t m = 0; m < n_orb; ++m) {
            const double sg = sig_a[m];
            const double sc = std::pow(std::max(sg, 0.5), 1.5) * inv_sqrt_na;
            env_i[m] += std::exp(-r_in * sg) * sc * pi_a[m];
          }
        } else {
          for (std::size_t m = 0; m < n_orb; ++m) {
            env_i[m] += std::exp(-r_in * sig_a[m]) * pi_a[m];
          }
        }
      }
    }
  } else {
    std::fill(env.data(), env.data() + ne * n_orb, 1.0);
  }

  // Assemble `(up_re, up_im, dn_re, dn_im)` and transpose `(ne, Kb, ne) -> (Kb, ne, ne)`:
  const std::size_t plane_sz = Kb * ne * ne;
  double* out_ur = comp_4_kb_n_n_out + 0 * plane_sz;
  double* out_ui = comp_4_kb_n_n_out + 1 * plane_sz;
  double* out_dr = comp_4_kb_n_n_out + 2 * plane_sz;
  double* out_di = comp_4_kb_n_n_out + 3 * plane_sz;

  double* u_re_i = arena.alloc<double>(M_det);
  double* u_im_i = arena.alloc<double>(M_det);
  double* d_re_i = arena.alloc<double>(M_det);
  double* d_im_i = arena.alloc<double>(M_det);

  for (std::size_t i = 0; i < ne; ++i) {
    const double* ro = raw_orb.row_ptr(i);
    const double* ev = env.row_ptr(i);
    const double cs = (c_s_tot != nullptr) ? c_s_tot[i] : 1.0;

    const std::size_t ch0 = 0 * M_det;
    const std::size_t ch1 = 1 * M_det;
    for (std::size_t m = 0; m < M_det; ++m) {
      u_re_i[m] = cs * ro[2 * (ch0 + m) + 0] * ev[ch0 + m];
      u_im_i[m] = cs * ro[2 * (ch0 + m) + 1] * ev[ch0 + m];
      d_re_i[m] = cs * ro[2 * (ch1 + m) + 0] * ev[ch1 + m];
      d_im_i[m] = cs * ro[2 * (ch1 + m) + 1] * ev[ch1 + m];
    }

    for (std::size_t a = 0; a < so_atoms_; ++a) {
      const double inv_r = 1.0 / std::max(r_exact[i * na + a], 1e-30);
      const double rx = raw.ae(i, a, 0) * inv_r;
      const double ry = raw.ae(i, a, 1) * inv_r;
      const double rz = raw.ae(i, a, 2) * inv_r;
      const double cp = (c_p_atoms != nullptr) ? c_p_atoms[i * na + a] : 1.0;

      const std::size_t chu = (2 + 2 * a) * M_det;
      const std::size_t chd = (3 + 2 * a) * M_det;
      for (std::size_t m = 0; m < M_det; ++m) {
        const double bur = cp * ro[2 * (chu + m) + 0] * ev[chu + m];
        const double bui = cp * ro[2 * (chu + m) + 1] * ev[chu + m];
        const double bdr = cp * ro[2 * (chd + m) + 0] * ev[chd + m];
        const double bdi = cp * ro[2 * (chd + m) + 1] * ev[chd + m];

        u_re_i[m] += rz * bur + rx * bdr + ry * bdi;
        u_im_i[m] += rz * bui + rx * bdi - ry * bdr;
        d_re_i[m] += rx * bur - ry * bui - rz * bdr;
        d_im_i[m] += rx * bui + ry * bur - rz * bdi;
      }
    }

    for (std::size_t k = 0; k < Kb; ++k) {
      const std::size_t dst_off = (k * ne + i) * ne;
      const std::size_t src_off = k * ne;
      std::memcpy(out_ur + dst_off, u_re_i + src_off, ne * sizeof(double));
      std::memcpy(out_ui + dst_off, u_im_i + src_off, ne * sizeof(double));
      std::memcpy(out_dr + dst_off, d_re_i + src_off, ne * sizeof(double));
      std::memcpy(out_di + dst_off, d_im_i + src_off, ne * sizeof(double));
    }
  }
}

void SpinorWavefunction::eval_single_geom_components_jet(core::ConstMatrixView R_ne3,
                                                         const double* spins_bb,
                                                         const double* metric_chol_LT,
                                                         double* comp_4_kb_n_n_out,
                                                         double* jac_d_4_kb_n_n_out,
                                                         double* lap_4_kb_n_n_out,
                                                         core::Arena& arena) const {
  core::ArenaScope scope(arena);
  const std::size_t ne = sys_.num_electrons();
  const std::size_t na = sys_.num_atoms();
  const std::size_t D = 3 * ne;
  const std::size_t Kb = cfg_.determinants;
  const std::size_t M_det = Kb * ne;
  const std::size_t n_orb = env_meta_.n_orb;

  // 1. Build 5-plane (`coord_dim = 3`) local `ae`, exact `r_ae`, and (if `use_thomson_`)
  //    hyperboloid `r_ae_smooth`, `c_s_tot`, and `c_p_atoms * rhat` 5-plane local Jets!
  std::vector<core::jet::JetView<double>> ae_locs(ne);
  std::vector<core::jet::JetView<double>> rae_in_locs(ne);
  for (std::size_t i = 0; i < ne; ++i) {
    ae_locs[i] = core::jet::make_arena_jet(arena, 3, std::max<std::size_t>(na, 1), 3, true);
    rae_in_locs[i] = core::jet::make_arena_jet(arena, 3, std::max<std::size_t>(na, 1), 1, true);
  }

  // Local 5-plane radial/vector cusp factors per electron:
  double* cs_5p_all = arena.alloc<double>(ne * 5);
  double* wx_5p_all = (so_atoms_ > 0) ? arena.alloc<double>(ne * so_atoms_ * 5) : nullptr;
  double* wy_5p_all = (so_atoms_ > 0) ? arena.alloc<double>(ne * so_atoms_ * 5) : nullptr;
  double* wz_5p_all = (so_atoms_ > 0) ? arena.alloc<double>(ne * so_atoms_ * 5) : nullptr;

  core::jet::JetView<double> ae_feat_jet = core::jet::make_arena_jet(arena, D, ne, feat_spec_.d1_in, true);
  const std::size_t atom_feat_dim = cfg_.zora_features ? 8 : 4;
  double feat_5p_buf[5 * 8];
  core::jet::JetView<double> feat_5p(feat_5p_buf, 3, 1, atom_feat_dim);

  for (std::size_t i = 0; i < ne; ++i) {
    const double* Li = (metric_chol_LT != nullptr) ? (metric_chol_LT + 9 * i) : nullptr;
    for (std::size_t a = 0; a < na; ++a) {
      for (int c = 0; c < 3; ++c) {
        ae_locs[i].val_matrix()(a, c) = R_ne3(i, c) - atoms_tensor_(a, c);
        if (Li == nullptr) {
          ae_locs[i].grad_matrix(c)(a, c) = 1.0;
        } else {
          for (int b = 0; b < 3; ++b) {
            ae_locs[i].grad_matrix(b)(a, c) = Li[3 * c + b];
          }
        }
      }
    }

    // Default `c_s = 1`:
    double* cs_5p = cs_5p_all + 5 * i;
    cs_5p[0] = 1.0;
    cs_5p[1] = cs_5p[2] = cs_5p[3] = cs_5p[4] = 0.0;

    double* log_cs_atom_5p = (use_thomson_ && na > 0) ? arena.alloc_zero<double>(na * 5) : nullptr;
    double log_cs_tot_5p[5]{0.0, 0.0, 0.0, 0.0, 0.0};

    for (std::size_t a = 0; a < na; ++a) {
      const double ux = ae_locs[i].val_matrix()(a, 0);
      const double uy = ae_locs[i].val_matrix()(a, 1);
      const double uz = ae_locs[i].val_matrix()(a, 2);
      const double r2 = ux * ux + uy * uy + uz * uz;
      const double r = std::sqrt(r2);

      double g_vec[3][3];
      double g_norm2[3];
      double u_dot_g[3];
      for (int b = 0; b < 3; ++b) {
        g_vec[b][0] = ae_locs[i].grad_matrix(b)(a, 0);
        g_vec[b][1] = ae_locs[i].grad_matrix(b)(a, 1);
        g_vec[b][2] = ae_locs[i].grad_matrix(b)(a, 2);
        g_norm2[b] = g_vec[b][0] * g_vec[b][0] + g_vec[b][1] * g_vec[b][1] + g_vec[b][2] * g_vec[b][2];
        u_dot_g[b] = ux * g_vec[b][0] + uy * g_vec[b][1] + uz * g_vec[b][2];
      }

      if (!use_thomson_) {
        rae_in_locs[i].val_matrix()(a, 0) = r;
        if (r > 1e-30) {
          const double inv_r = 1.0 / r;
          double lap_acc = 0.0;
          for (int b = 0; b < 3; ++b) {
            const double dr = u_dot_g[b] * inv_r;
            rae_in_locs[i].grad_matrix(b)(a, 0) = dr;
            lap_acc += g_norm2[b] - dr * dr;
          }
          rae_in_locs[i].lap_matrix()(a, 0) = lap_acc * inv_r;
        }
      } else {
        const ThomsonAtom& ta = thomson_atoms_[a];
        const double eps = ta.eps_cusp;
        const double S = std::sqrt(r2 + eps * eps);
        const double inv_S = 1.0 / S;
        const double inv_S3 = inv_S * inv_S * inv_S;
        const double r_sm = r2 / (S + eps);
        rae_in_locs[i].val_matrix()(a, 0) = r_sm;
        double lap_sm = 0.0;
        for (int b = 0; b < 3; ++b) {
          rae_in_locs[i].grad_matrix(b)(a, 0) = u_dot_g[b] * inv_S;
          lap_sm += g_norm2[b] * inv_S - (u_dot_g[b] * u_dot_g[b]) * inv_S3;
        }
        rae_in_locs[i].lap_matrix()(a, 0) = lap_sm;

        // `log_cs_atom = t1_s * r_cusp`, where `r_cusp'(r) = eps^2 / (S * (S + r))`,
        // `r_cusp''(r) = -eps^2 / S^3`:
        const double r_cusp = (eps * (r + r_sm)) / (S + r);
        double* lca = log_cs_atom_5p + 5 * a;
        lca[0] = ta.t1_s * r_cusp;
        if (r > 1e-30) {
          const double inv_r = 1.0 / r;
          const double fp = ta.t1_s * (eps * eps) / (S * (S + r));
          const double fpp = -ta.t1_s * (eps * eps) * inv_S3;
          double lap_lca = 0.0;
          for (int b = 0; b < 3; ++b) {
            const double rhat_gb = u_dot_g[b] * inv_r;
            lca[1 + b] = fp * rhat_gb;
            lap_lca += fpp * (rhat_gb * rhat_gb) + (fp * inv_r) * (g_norm2[b] - rhat_gb * rhat_gb);
          }
          lca[4] = lap_lca;
        }
        for (int p = 0; p < 5; ++p)
          log_cs_tot_5p[p] += lca[p];
      }

      // Scatter 1e features for `(i, a)` into `ae_feat_jet`:
      double u_buf[5 * 3], r_buf[5];
      core::jet::JetView<double> u_tmp(u_buf, 3, 1, 3);
      core::jet::JetView<double> r_tmp(r_buf, 3, 1, 1);
      for (int c = 0; c < 3; ++c)
        u_tmp.val_ptr()[c] = ae_locs[i].val_matrix()(a, c);
      r_tmp.val_ptr()[0] = rae_in_locs[i].val_matrix()(a, 0);
      for (int b = 0; b < 3; ++b) {
        for (int c = 0; c < 3; ++c)
          u_tmp.grad_ptr(b)[c] = ae_locs[i].grad_matrix(b)(a, c);
        r_tmp.grad_ptr(b)[0] = rae_in_locs[i].grad_matrix(b)(a, 0);
      }
      u_tmp.lap_ptr()[0] = u_tmp.lap_ptr()[1] = u_tmp.lap_ptr()[2] = 0.0;
      r_tmp.lap_ptr()[0] = rae_in_locs[i].lap_matrix()(a, 0);

      const double z_sc = (a < feat_spec_.z_scale.size()) ? feat_spec_.z_scale[a] : 1.0;
      eval_1e_atom_feat_5plane(u_tmp, r_tmp, cfg_.rescale_inputs, cfg_.zora_features, z_sc, feat_5p);

      const std::size_t c0 = a * atom_feat_dim;
      for (std::size_t c = 0; c < atom_feat_dim; ++c) {
        ae_feat_jet.val_matrix()(i, c0 + c) = feat_5p.val_ptr()[c];
        ae_feat_jet.grad_matrix(3 * i + 0)(i, c0 + c) = feat_5p.grad_ptr(0)[c];
        ae_feat_jet.grad_matrix(3 * i + 1)(i, c0 + c) = feat_5p.grad_ptr(1)[c];
        ae_feat_jet.grad_matrix(3 * i + 2)(i, c0 + c) = feat_5p.grad_ptr(2)[c];
        ae_feat_jet.lap_matrix()(i, c0 + c) = feat_5p.lap_ptr()[c];
      }
    }

    if (use_thomson_ && na > 0) {
      const double ev = std::exp(log_cs_tot_5p[0]);
      const double g0 = log_cs_tot_5p[1];
      const double g1 = log_cs_tot_5p[2];
      const double g2 = log_cs_tot_5p[3];
      cs_5p[0] = ev;
      cs_5p[1] = ev * g0;
      cs_5p[2] = ev * g1;
      cs_5p[3] = ev * g2;
      cs_5p[4] = ev * (log_cs_tot_5p[4] + g0 * g0 + g1 * g1 + g2 * g2);
    }

    // Build `w_{i, a, alpha} = C_{p, a}(r_{ia}) * rhat_{ia, alpha}` 5-plane local Jets:
    for (std::size_t a = 0; a < so_atoms_; ++a) {
      double* wx = wx_5p_all + (i * so_atoms_ + a) * 5;
      double* wy = wy_5p_all + (i * so_atoms_ + a) * 5;
      double* wz = wz_5p_all + (i * so_atoms_ + a) * 5;

      const double ux = ae_locs[i].val_matrix()(a, 0);
      const double uy = ae_locs[i].val_matrix()(a, 1);
      const double uz = ae_locs[i].val_matrix()(a, 2);
      const double r2 = ux * ux + uy * uy + uz * uz;
      const double r = std::sqrt(r2);
      const double r_safe = std::max(r, 1e-30);
      const double inv_r = 1.0 / r_safe;
      const double rh[3] = {ux * inv_r, uy * inv_r, uz * inv_r};

      // 5-plane Jet of `rhat`:
      double rh_5p[3][5]{};
      for (int c = 0; c < 3; ++c)
        rh_5p[c][0] = rh[c];
      if (r > 1e-30) {
        const double inv_r2 = inv_r * inv_r;
        for (int b = 0; b < 3; ++b) {
          const double gx = ae_locs[i].grad_matrix(b)(a, 0);
          const double gy = ae_locs[i].grad_matrix(b)(a, 1);
          const double gz = ae_locs[i].grad_matrix(b)(a, 2);
          const double gn2 = gx * gx + gy * gy + gz * gz;
          const double dot = rh[0] * gx + rh[1] * gy + rh[2] * gz;
          const double g_arr[3] = {gx, gy, gz};
          for (int c = 0; c < 3; ++c) {
            rh_5p[c][1 + b] = (g_arr[c] - rh[c] * dot) * inv_r;
            rh_5p[c][4] += (-2.0 * g_arr[c] * dot - rh[c] * gn2 + 3.0 * rh[c] * dot * dot) * inv_r2;
          }
        }
      }

      if (!use_thomson_) {
        std::memcpy(wx, rh_5p[0], 5 * sizeof(double));
        std::memcpy(wy, rh_5p[1], 5 * sizeof(double));
        std::memcpy(wz, rh_5p[2], 5 * sizeof(double));
      } else {
        const ThomsonAtom& ta = thomson_atoms_[a];
        // 5-plane Jet of `F_p(r) = scale_p * N(r) * U(r) * V(r)`:
        const double Nv = 1.0 + ta.b1_p * r + ta.b2_p * r2;
        const double Np = ta.b1_p + 2.0 * ta.b2_p * r;
        const double Npp = 2.0 * ta.b2_p;

        const double Uv = 1.0 / (1.0 + ta.d1_p * r);
        const double Up = -ta.d1_p * Uv * Uv;
        const double Upp = 2.0 * ta.d1_p * ta.d1_p * Uv * Uv * Uv;

        const double inv_rsat2 = 1.0 / (ta.r_sat_p * ta.r_sat_p);
        const double Qv = 1.0 + r2 * inv_rsat2;
        const double Vv = 1.0 / std::sqrt(Qv);
        const double V3 = Vv * Vv * Vv;
        const double Vp = -(r * inv_rsat2) * V3;
        const double Vpp = -inv_rsat2 * V3 + 3.0 * (r2 * inv_rsat2 * inv_rsat2) * V3 * Vv * Vv;

        const double Fv = ta.scale_p * Nv * Uv * Vv;
        const double Fp = ta.scale_p * (Np * Uv * Vv + Nv * Up * Vv + Nv * Uv * Vp);
        const double Fpp = ta.scale_p * (Npp * Uv * Vv + Nv * Upp * Vv + Nv * Uv * Vpp +
                                         2.0 * (Np * Up * Vv + Np * Uv * Vp + Nv * Up * Vp));

        double fp_5p[5]{Fv, 0.0, 0.0, 0.0, 0.0};
        if (r > 1e-30) {
          for (int b = 0; b < 3; ++b) {
            const double gx = ae_locs[i].grad_matrix(b)(a, 0);
            const double gy = ae_locs[i].grad_matrix(b)(a, 1);
            const double gz = ae_locs[i].grad_matrix(b)(a, 2);
            const double gn2 = gx * gx + gy * gy + gz * gz;
            const double dot = rh[0] * gx + rh[1] * gy + rh[2] * gz;
            fp_5p[1 + b] = Fp * dot;
            fp_5p[4] += Fpp * dot * dot + (Fp * inv_r) * (gn2 - dot * dot);
          }
        }

        // `other_cs = exp(log_cs_tot - log_cs_atom[a])`:
        const double* lca = log_cs_atom_5p + 5 * a;
        const double lo0 = log_cs_tot_5p[0] - lca[0];
        const double lo1 = log_cs_tot_5p[1] - lca[1];
        const double lo2 = log_cs_tot_5p[2] - lca[2];
        const double lo3 = log_cs_tot_5p[3] - lca[3];
        const double lo4 = log_cs_tot_5p[4] - lca[4];
        const double eo = std::exp(lo0);
        const double oc_5p[5] = {eo, eo * lo1, eo * lo2, eo * lo3, eo * (lo4 + lo1 * lo1 + lo2 * lo2 + lo3 * lo3)};

        // `cp_5p = fp_5p * oc_5p`:
        double cp_5p[5];
        cp_5p[0] = fp_5p[0] * oc_5p[0];
        cp_5p[1] = fp_5p[1] * oc_5p[0] + fp_5p[0] * oc_5p[1];
        cp_5p[2] = fp_5p[2] * oc_5p[0] + fp_5p[0] * oc_5p[2];
        cp_5p[3] = fp_5p[3] * oc_5p[0] + fp_5p[0] * oc_5p[3];
        cp_5p[4] = fp_5p[4] * oc_5p[0] + fp_5p[0] * oc_5p[4] +
                   2.0 * (fp_5p[1] * oc_5p[1] + fp_5p[2] * oc_5p[2] + fp_5p[3] * oc_5p[3]);

        // `w_{c} = cp_5p * rh_5p[c]`:
        double* dsts[3] = {wx, wy, wz};
        for (int c = 0; c < 3; ++c) {
          dsts[c][0] = cp_5p[0] * rh_5p[c][0];
          dsts[c][1] = cp_5p[1] * rh_5p[c][0] + cp_5p[0] * rh_5p[c][1];
          dsts[c][2] = cp_5p[2] * rh_5p[c][0] + cp_5p[0] * rh_5p[c][2];
          dsts[c][3] = cp_5p[3] * rh_5p[c][0] + cp_5p[0] * rh_5p[c][3];
          dsts[c][4] = cp_5p[4] * rh_5p[c][0] + cp_5p[0] * rh_5p[c][4] +
                       2.0 * (cp_5p[1] * rh_5p[c][1] + cp_5p[2] * rh_5p[c][2] + cp_5p[3] * rh_5p[c][3]);
        }
      }
    }
  }

  // 2. Backbone Forward-Laplacian Jet -> `h_to_orb_jet [(D+2), ne, d_orb_in_]`:
  core::jet::JetView<double> h_to_orb_jet = core::jet::make_arena_jet(arena, D, ne, d_orb_in_, false);

  if (is_psiformer_) {
    const std::size_t d_attn = d_orb_in_;
    core::jet::JetView<double> feat_jet = ae_feat_jet;
    if (eff_spin_in_backbone_) {
      core::jet::JetView<double> sp_jet = core::jet::make_arena_jet(arena, D, ne, 1, true);
      for (std::size_t i = 0; i < ne; ++i) {
        sp_jet.val_matrix()(i, 0) = (spins_bb != nullptr) ? spins_bb[i] : 0.0;
      }
      core::jet::ConstJetView parts[2] = {ae_feat_jet, sp_jet};
      feat_jet = core::jet::make_arena_jet(arena, D, ne, feat_spec_.d1_in + 1, false);
      core::jet::concat_channels_jet(parts, 2, feat_jet);
    }

    core::jet::linear_jet(feat_jet,
                          core::ConstMatrixView(theta_.data() + embed_meta_.off_w, embed_meta_.in_dim, d_attn), nullptr,
                          h_to_orb_jet);

    const bool pre_norm = (cfg_.norm_type != SpinorNormKind::kNone) && (cfg_.norm_position == SpinorNormPosition::kPre);
    const bool post_norm =
        (cfg_.norm_type != SpinorNormKind::kNone) && (cfg_.norm_position == SpinorNormPosition::kPost);

    core::jet::JetView<double> attn_jet = core::jet::make_arena_jet(arena, D, ne, d_attn, false);
    core::jet::JetView<double> norm_tmp = (cfg_.norm_type != SpinorNormKind::kNone)
                                              ? core::jet::make_arena_jet(arena, D, ne, d_attn, false)
                                              : core::jet::JetView<double>{};

    for (std::size_t l = 0; l < cfg_.num_layers; ++l) {
      core::jet::JetView<double> attn_in = h_to_orb_jet;
      if (pre_norm) {
        const NormMeta& nm0 = norm_metas_[l].first;
        apply_norm_jet(cfg_.norm_type, h_to_orb_jet, theta_.data() + nm0.off_scale,
                       nm0.has_offset ? (theta_.data() + nm0.off_offset) : nullptr, norm_tmp);
        attn_in = norm_tmp;
      }

      const AttentionMeta& am = attn_metas_[l];
      core::jet::attention_jet(attn_in, attn_in, attn_in,
                               core::ConstMatrixView(theta_.data() + am.q_w.off_w, d_attn, d_attn),
                               core::ConstMatrixView(theta_.data() + am.k_w.off_w, d_attn, d_attn),
                               core::ConstMatrixView(theta_.data() + am.v_w.off_w, d_attn, d_attn),
                               core::ConstMatrixView(theta_.data() + am.attn_output.off_w, d_attn, d_attn),
                               cfg_.num_heads, cfg_.heads_dim, attn_jet, &arena);

      core::jet::axpy_jet(1.0, attn_jet, h_to_orb_jet);
      if (post_norm) {
        const NormMeta& nm0 = norm_metas_[l].first;
        apply_norm_jet(cfg_.norm_type, h_to_orb_jet, theta_.data() + nm0.off_scale,
                       nm0.has_offset ? (theta_.data() + nm0.off_offset) : nullptr, norm_tmp);
        core::jet::copy_jet(norm_tmp, h_to_orb_jet);
      }

      core::jet::JetView<double> z_jet = h_to_orb_jet;
      if (pre_norm) {
        const NormMeta& nm1 = norm_metas_[l].second;
        apply_norm_jet(cfg_.norm_type, h_to_orb_jet, theta_.data() + nm1.off_scale,
                       nm1.has_offset ? (theta_.data() + nm1.off_offset) : nullptr, norm_tmp);
        z_jet = norm_tmp;
      }

      const std::size_t n_mlp = mlp_metas_[l].size();
      for (std::size_t p = 0; p < n_mlp; ++p) {
        const LinearMeta& mm = mlp_metas_[l][p];
        core::jet::JetView<double> z_nxt = core::jet::make_arena_jet(arena, D, ne, mm.out_dim, false);
        core::jet::linear_jet(z_jet, core::ConstMatrixView(theta_.data() + mm.off_w, mm.in_dim, mm.out_dim),
                              theta_.data() + mm.off_b, z_nxt);
        if (!(cfg_.mlp_linear_out && (p + 1 == n_mlp))) {
          core::jet::tanh_jet(z_nxt, z_nxt);
        }
        z_jet = z_nxt;
      }

      core::jet::axpy_jet(1.0, z_jet, h_to_orb_jet);
      if (post_norm) {
        const NormMeta& nm1 = norm_metas_[l].second;
        apply_norm_jet(cfg_.norm_type, h_to_orb_jet, theta_.data() + nm1.off_scale,
                       nm1.has_offset ? (theta_.data() + nm1.off_offset) : nullptr, norm_tmp);
        core::jet::copy_jet(norm_tmp, h_to_orb_jet);
      }
    }

    if (cfg_.norm_type != SpinorNormKind::kNone && cfg_.final_norm) {
      apply_norm_jet(cfg_.norm_type, h_to_orb_jet, theta_.data() + final_norm_meta_.off_scale,
                     final_norm_meta_.has_offset ? (theta_.data() + final_norm_meta_.off_offset) : nullptr, norm_tmp);
      core::jet::copy_jet(norm_tmp, h_to_orb_jet);
    }
  } else {
    // Spinor-FermiNet Jet:
    core::jet::JetView<double> sp1_jet = core::jet::make_arena_jet(arena, D, ne, 1, true);
    for (std::size_t i = 0; i < ne; ++i) {
      sp1_jet.val_matrix()(i, 0) = (eff_spin_in_backbone_ && spins_bb != nullptr) ? spins_bb[i] : 0.0;
    }
    core::jet::ConstJetView p1[2] = {ae_feat_jet, sp1_jet};
    core::jet::JetView<double> h1_jet = core::jet::make_arena_jet(arena, D, ne, feat_spec_.d1_in + 1, false);
    core::jet::concat_channels_jet(p1, 2, h1_jet);

    core::jet::JetView<double> ee_full_jet = core::jet::make_arena_jet(arena, D, ne * ne, feat_spec_.d2_in, false);
    build_two_electron_full_feature_jet(feat_spec_, R_ne3, metric_chol_LT, ee_full_jet, arena);
    core::jet::JetView<double> sp2_jet = core::jet::make_arena_jet(arena, D, ne * ne, 1, true);
    if (eff_spin_in_backbone_ && spins_bb != nullptr) {
      for (std::size_t i = 0; i < ne; ++i) {
        for (std::size_t j = 0; j < ne; ++j) {
          sp2_jet.val_matrix()(i * ne + j, 0) = (i == j) ? 0.0 : (spins_bb[i] * spins_bb[j]);
        }
      }
    }
    core::jet::ConstJetView p2[2] = {ee_full_jet, sp2_jet};
    core::jet::JetView<double> h2_jet = core::jet::make_arena_jet(arena, D, ne * ne, feat_spec_.d2_in + 1, false);
    core::jet::concat_channels_jet(p2, 2, h2_jet);

    const double* sp_sym = eff_spin_in_backbone_ ? spins_bb : nullptr;
    for (std::size_t l = 0; l < fermi_metas_.size(); ++l) {
      const FermiStreamMeta& fm = fermi_metas_[l];
      core::jet::JetView<double> sym_jet = core::jet::make_arena_jet(arena, D, ne, fm.d1_sym_in, false);
      build_spinor_sym_features_jet(h1_jet, h2_jet, sp_sym, sym_jet);

      core::jet::JetView<double> h1_nxt =
          (l + 1 == fermi_metas_.size()) ? h_to_orb_jet : core::jet::make_arena_jet(arena, D, ne, fm.d1_out, false);
      core::jet::linear_jet(sym_jet, core::ConstMatrixView(theta_.data() + fm.single.off_w, fm.d1_sym_in, fm.d1_out),
                            theta_.data() + fm.single.off_b, h1_nxt);
      core::jet::tanh_jet(h1_nxt, h1_nxt);
      if (fm.d1_in == fm.d1_out) {
        core::jet::axpy_jet(1.0, h1_jet, h1_nxt);
        core::jet::scale_jet(kInvSqrt2, h1_nxt);
      }
      h1_jet = h1_nxt;

      if (fm.has_double) {
        core::jet::JetView<double> h2_nxt = core::jet::make_arena_jet(arena, D, ne * ne, fm.d2_out, false);
        core::jet::linear_jet(h2_jet, core::ConstMatrixView(theta_.data() + fm.doubles.off_w, fm.d2_in, fm.d2_out),
                              theta_.data() + fm.doubles.off_b, h2_nxt);
        core::jet::tanh_jet(h2_nxt, h2_nxt);
        if (fm.d2_in == fm.d2_out) {
          core::jet::axpy_jet(1.0, h2_jet, h2_nxt);
          core::jet::scale_jet(kInvSqrt2, h2_nxt);
        }
        h2_jet = h2_nxt;
      }
    }
  }

  // 3. Linear orbital Jet `raw_orb_jet [(D+2), ne, 2 * n_orb]`:
  core::jet::JetView<double> raw_orb_jet = core::jet::make_arena_jet(arena, D, ne, 2 * n_orb, false);
  core::jet::linear_jet(h_to_orb_jet, core::ConstMatrixView(theta_.data() + orbital_meta_.off_w, d_orb_in_, 2 * n_orb),
                        orbital_meta_.has_bias ? (theta_.data() + orbital_meta_.off_b) : nullptr, raw_orb_jet);

  // 4. Sparse 5-plane local isotropic envelope Jet `env_5p [ne, 5, n_orb]` multiplied into `raw_orb_jet`!
  double* env_5p = arena.alloc_zero<double>(ne * 5 * n_orb);
  if (na > 0) {
    const bool norm_env = use_thomson_ && (ne > 1);
    const double inv_sqrt_na = 1.0 / std::sqrt(static_cast<double>(na));
    for (std::size_t i = 0; i < ne; ++i) {
      double* env_i = env_5p + i * 5 * n_orb;
      for (std::size_t a = 0; a < na; ++a) {
        const double r = rae_in_locs[i].val_matrix()(a, 0);
        const double gr0 = rae_in_locs[i].grad_matrix(0)(a, 0);
        const double gr1 = rae_in_locs[i].grad_matrix(1)(a, 0);
        const double gr2 = rae_in_locs[i].grad_matrix(2)(a, 0);
        const double gr2_norm = gr0 * gr0 + gr1 * gr1 + gr2 * gr2;
        const double lap_r = rae_in_locs[i].lap_matrix()(a, 0);
        const double* pi_a = theta_.data() + env_meta_.off_pi + a * n_orb;
        const double* sig_a = theta_.data() + env_meta_.off_sigma + a * n_orb;

        for (std::size_t m = 0; m < n_orb; ++m) {
          const double sg = sig_a[m];
          const double pi_eff = norm_env ? (pi_a[m] * std::pow(std::max(sg, 0.5), 1.5) * inv_sqrt_na) : pi_a[m];
          const double ex = std::exp(-r * sg) * pi_eff;
          const double d1 = -sg * ex;
          const double d2 = sg * sg * ex;
          env_i[0 * n_orb + m] += ex;
          env_i[1 * n_orb + m] += d1 * gr0;
          env_i[2 * n_orb + m] += d1 * gr1;
          env_i[3 * n_orb + m] += d1 * gr2;
          env_i[4 * n_orb + m] += d1 * lap_r + d2 * gr2_norm;
        }
      }
    }
  } else {
    for (std::size_t i = 0; i < ne; ++i) {
      double* env_i = env_5p + i * 5 * n_orb;
      std::fill(env_i, env_i + n_orb, 1.0);
    }
  }

  // Unpack `raw_orb_jet * env_5p` into per-channel `[(D+2), ne, M_det]` Jets:
  std::vector<core::jet::JetView<double>> ch_re(n_channels_);
  std::vector<core::jet::JetView<double>> ch_im(n_channels_);
  for (std::size_t ch = 0; ch < n_channels_; ++ch) {
    ch_re[ch] = core::jet::make_arena_jet(arena, D, ne, M_det, false);
    ch_im[ch] = core::jet::make_arena_jet(arena, D, ne, M_det, false);
  }

  for (std::size_t i = 0; i < ne; ++i) {
    const double* env_i = env_5p + i * 5 * n_orb;
    const double* rv = raw_orb_jet.val_matrix().row_ptr(i);
    const double* rg_loc0 = raw_orb_jet.grad_matrix(3 * i + 0).row_ptr(i);
    const double* rg_loc1 = raw_orb_jet.grad_matrix(3 * i + 1).row_ptr(i);
    const double* rg_loc2 = raw_orb_jet.grad_matrix(3 * i + 2).row_ptr(i);
    const double* rlap = raw_orb_jet.lap_matrix().row_ptr(i);

    for (std::size_t ch = 0; ch < n_channels_; ++ch) {
      const std::size_t m0 = ch * M_det;
      double* ur_v = ch_re[ch].val_matrix().row_ptr(i);
      double* ui_v = ch_im[ch].val_matrix().row_ptr(i);
      double* ur_l = ch_re[ch].lap_matrix().row_ptr(i);
      double* ui_l = ch_im[ch].lap_matrix().row_ptr(i);

      for (std::size_t m = 0; m < M_det; ++m) {
        const std::size_t idx = m0 + m;
        const double ev = env_i[0 * n_orb + idx];
        const double eg0 = env_i[1 * n_orb + idx];
        const double eg1 = env_i[2 * n_orb + idx];
        const double eg2 = env_i[3 * n_orb + idx];
        const double elap = env_i[4 * n_orb + idx];

        const double vr = rv[2 * idx + 0];
        const double vi = rv[2 * idx + 1];
        ur_v[m] = vr * ev;
        ui_v[m] = vi * ev;

        const double cr_r = eg0 * rg_loc0[2 * idx + 0] + eg1 * rg_loc1[2 * idx + 0] + eg2 * rg_loc2[2 * idx + 0];
        const double cr_i = eg0 * rg_loc0[2 * idx + 1] + eg1 * rg_loc1[2 * idx + 1] + eg2 * rg_loc2[2 * idx + 1];
        ur_l[m] = rlap[2 * idx + 0] * ev + vr * elap + 2.0 * cr_r;
        ui_l[m] = rlap[2 * idx + 1] * ev + vi * elap + 2.0 * cr_i;
      }

      for (std::size_t d = 0; d < D; ++d) {
        const double* rg_d = raw_orb_jet.grad_matrix(d).row_ptr(i);
        double* ur_g = ch_re[ch].grad_matrix(d).row_ptr(i);
        double* ui_g = ch_im[ch].grad_matrix(d).row_ptr(i);
        if (d == 3 * i + 0 || d == 3 * i + 1 || d == 3 * i + 2) {
          const std::size_t b = d - 3 * i;
          for (std::size_t m = 0; m < M_det; ++m) {
            const std::size_t idx = m0 + m;
            const double ev = env_i[0 * n_orb + idx];
            const double eg = env_i[(1 + b) * n_orb + idx];
            ur_g[m] = rg_d[2 * idx + 0] * ev + rv[2 * idx + 0] * eg;
            ui_g[m] = rg_d[2 * idx + 1] * ev + rv[2 * idx + 1] * eg;
          }
        } else {
          for (std::size_t m = 0; m < M_det; ++m) {
            const std::size_t idx = m0 + m;
            const double ev = env_i[0 * n_orb + idx];
            ur_g[m] = rg_d[2 * idx + 0] * ev;
            ui_g[m] = rg_d[2 * idx + 1] * ev;
          }
        }
      }
    }
  }

  // 5. Combine `c_s * A` + `sum_a (sigma . w_a) B_a` into `(up_re, up_im, dn_re, dn_im)` Jets:
  core::jet::JetView<double> up_re_jet = core::jet::make_arena_jet(arena, D, ne, M_det, true);
  core::jet::JetView<double> up_im_jet = core::jet::make_arena_jet(arena, D, ne, M_det, true);
  core::jet::JetView<double> dn_re_jet = core::jet::make_arena_jet(arena, D, ne, M_det, true);
  core::jet::JetView<double> dn_im_jet = core::jet::make_arena_jet(arena, D, ne, M_det, true);

  for (std::size_t i = 0; i < ne; ++i) {
    const double* cs_5p = cs_5p_all + 5 * i;
    accum_local_5p_mul_token_jet(i, ne, M_det, cs_5p, ch_re[0], up_re_jet);
    accum_local_5p_mul_token_jet(i, ne, M_det, cs_5p, ch_im[0], up_im_jet);
    accum_local_5p_mul_token_jet(i, ne, M_det, cs_5p, ch_re[1], dn_re_jet);
    accum_local_5p_mul_token_jet(i, ne, M_det, cs_5p, ch_im[1], dn_im_jet);

    for (std::size_t a = 0; a < so_atoms_; ++a) {
      const double* wx = wx_5p_all + (i * so_atoms_ + a) * 5;
      const double* wy = wy_5p_all + (i * so_atoms_ + a) * 5;
      const double* wz = wz_5p_all + (i * so_atoms_ + a) * 5;
      double nwy[5], nwz[5];
      for (int p = 0; p < 5; ++p) {
        nwy[p] = -wy[p];
        nwz[p] = -wz[p];
      }
      const std::size_t chu = 2 + 2 * a;
      const std::size_t chd = 3 + 2 * a;

      // up_re += wz * bu_re + wx * bd_re + wy * bd_im
      accum_local_5p_mul_token_jet(i, ne, M_det, wz, ch_re[chu], up_re_jet);
      accum_local_5p_mul_token_jet(i, ne, M_det, wx, ch_re[chd], up_re_jet);
      accum_local_5p_mul_token_jet(i, ne, M_det, wy, ch_im[chd], up_re_jet);

      // up_im += wz * bu_im + wx * bd_im - wy * bd_re
      accum_local_5p_mul_token_jet(i, ne, M_det, wz, ch_im[chu], up_im_jet);
      accum_local_5p_mul_token_jet(i, ne, M_det, wx, ch_im[chd], up_im_jet);
      accum_local_5p_mul_token_jet(i, ne, M_det, nwy, ch_re[chd], up_im_jet);

      // dn_re += wx * bu_re - wy * bu_im - wz * bd_re
      accum_local_5p_mul_token_jet(i, ne, M_det, wx, ch_re[chu], dn_re_jet);
      accum_local_5p_mul_token_jet(i, ne, M_det, nwy, ch_im[chu], dn_re_jet);
      accum_local_5p_mul_token_jet(i, ne, M_det, nwz, ch_re[chd], dn_re_jet);

      // dn_im += wx * bu_im + wy * bu_re - wz * bd_im
      accum_local_5p_mul_token_jet(i, ne, M_det, wx, ch_im[chu], dn_im_jet);
      accum_local_5p_mul_token_jet(i, ne, M_det, wy, ch_re[chu], dn_im_jet);
      accum_local_5p_mul_token_jet(i, ne, M_det, nwz, ch_im[chd], dn_im_jet);
    }
  }

  // 6. Transpose `(ne, Kb, ne) -> (Kb, ne, ne)` into `(comp, jac, lap)` outputs:
  const core::jet::ConstJetView jets4[4] = {up_re_jet, up_im_jet, dn_re_jet, dn_im_jet};
  const std::size_t plane_sz = Kb * ne * ne;
  for (std::size_t c = 0; c < 4; ++c) {
    for (std::size_t i = 0; i < ne; ++i) {
      const double* sv = jets4[c].val_matrix().row_ptr(i);
      const double* sl = jets4[c].lap_matrix().row_ptr(i);
      for (std::size_t k = 0; k < Kb; ++k) {
        const std::size_t dst_off = c * plane_sz + (k * ne + i) * ne;
        std::memcpy(comp_4_kb_n_n_out + dst_off, sv + k * ne, ne * sizeof(double));
        if (lap_4_kb_n_n_out != nullptr) {
          std::memcpy(lap_4_kb_n_n_out + dst_off, sl + k * ne, ne * sizeof(double));
        }
      }
    }
    if (jac_d_4_kb_n_n_out != nullptr) {
      for (std::size_t d = 0; d < D; ++d) {
        double* jac_d = jac_d_4_kb_n_n_out + (d * 4 + c) * plane_sz;
        for (std::size_t i = 0; i < ne; ++i) {
          const double* sg = jets4[c].grad_matrix(d).row_ptr(i);
          for (std::size_t k = 0; k < Kb; ++k) {
            std::memcpy(jac_d + (k * ne + i) * ne, sg + k * ne, ne * sizeof(double));
          }
        }
      }
    }
  }
}

void SpinorWavefunction::eval_single_geom_components_vjp(core::ConstMatrixView R_ne3,
                                                         const double* spins_bb,
                                                         const double* cot_re_4_kb_n_n,
                                                         const double* cot_im_4_kb_n_n,
                                                         bool has_im_seed,
                                                         double* dtheta_re,
                                                         double* dtheta_im,
                                                         KfacBlockAccumulator* kfac_acc,
                                                         double kfac_scale,
                                                         core::Arena& arena) const {
  core::ArenaScope scope(arena);
  const std::size_t ne = sys_.num_electrons();
  const std::size_t na = sys_.num_atoms();
  const std::size_t Kb = cfg_.determinants;
  const std::size_t M_det = Kb * ne;
  const std::size_t n_orb = env_meta_.n_orb;

  RawCoordFeatures raw = construct_raw_coord_features(R_ne3, atoms_tensor_.matrix_view(), arena);
  double* r_exact = arena.alloc<double>(std::max<std::size_t>(ne * na, 1));
  if (na > 0)
    std::memcpy(r_exact, raw.r_ae.data(), ne * na * sizeof(double));

  double* c_s_tot = nullptr;
  double* c_p_atoms = nullptr;
  if (use_thomson_ && na > 0) {
    c_s_tot = arena.alloc<double>(ne);
    c_p_atoms = arena.alloc<double>(ne * na);
    double* log_cs_atom = arena.alloc<double>(na);
    for (std::size_t i = 0; i < ne; ++i) {
      double log_tot = 0.0;
      for (std::size_t a = 0; a < na; ++a) {
        const ThomsonAtom& ta = thomson_atoms_[a];
        const double r = r_exact[i * na + a];
        const double S = std::sqrt(r * r + ta.eps_cusp * ta.eps_cusp);
        const double r_sm = (r * r) / (S + ta.eps_cusp);
        raw.r_ae(i, a) = r_sm;
        const double r_cusp = (ta.eps_cusp * (r + r_sm)) / (S + r);
        log_cs_atom[a] = ta.t1_s * r_cusp;
        log_tot += log_cs_atom[a];
      }
      c_s_tot[i] = std::exp(log_tot);
      for (std::size_t a = 0; a < na; ++a) {
        const ThomsonAtom& ta = thomson_atoms_[a];
        const double r = r_exact[i * na + a];
        const double num_p = 1.0 + ta.b1_p * r + ta.b2_p * r * r;
        const double den_p = (1.0 + ta.d1_p * r) * std::sqrt(1.0 + (r / ta.r_sat_p) * (r / ta.r_sat_p));
        c_p_atoms[i * na + a] = ta.scale_p * (num_p / den_p) * std::exp(log_tot - log_cs_atom[a]);
      }
    }
  }

  // Forward pass caching activations:
  struct PsiformerLayerCache {
    core::MatrixView<double> x_before_attn;
    core::MatrixView<double> attn_in;
    core::MatrixView<double> post_attn_res;
    core::MatrixView<double> x_before_mlp;
    core::MatrixView<double> mlp_in;
    std::vector<core::MatrixView<double>> mlp_outs;
    core::MatrixView<double> post_mlp_res;
  };
  struct FermiLayerCache {
    core::MatrixView<double> h1_in;
    core::TensorView<double> h2_in;
    core::MatrixView<double> sym_in;
    core::MatrixView<double> h1_tanh;
    core::TensorView<double> h2_tanh;
  };

  core::MatrixView<double> pf_feat{};
  core::MatrixView<double> pf_pre_final_norm{};
  std::vector<PsiformerLayerCache> pf_caches;
  std::vector<FermiLayerCache> fm_caches;
  core::MatrixView<double> h_to_orb = core::make_arena_matrix<double>(arena, ne, d_orb_in_, false);

  const bool pre_norm = (cfg_.norm_type != SpinorNormKind::kNone) && (cfg_.norm_position == SpinorNormPosition::kPre);
  const bool post_norm = (cfg_.norm_type != SpinorNormKind::kNone) && (cfg_.norm_position == SpinorNormPosition::kPost);

  if (is_psiformer_) {
    const std::size_t d_attn = d_orb_in_;
    const std::size_t d_emb = embed_meta_.in_dim;
    core::MatrixView<double> ae_feat = core::make_arena_matrix<double>(arena, ne, feat_spec_.d1_in, false);
    eval_input_features_primal(feat_spec_, raw, ae_feat, core::TensorView<double>{});

    pf_feat = core::make_arena_matrix<double>(arena, ne, d_emb, false);
    for (std::size_t i = 0; i < ne; ++i) {
      std::memcpy(pf_feat.row_ptr(i), ae_feat.row_ptr(i), feat_spec_.d1_in * sizeof(double));
      if (eff_spin_in_backbone_) {
        pf_feat(i, feat_spec_.d1_in) = (spins_bb != nullptr) ? spins_bb[i] : 0.0;
      }
    }

    core::MatrixView<double> x = core::make_arena_matrix<double>(arena, ne, d_attn, false);
    core::linalg::gemm(pf_feat, core::ConstMatrixView(theta_.data() + embed_meta_.off_w, d_emb, d_attn), x);

    pf_caches.resize(cfg_.num_layers);
    for (std::size_t l = 0; l < cfg_.num_layers; ++l) {
      PsiformerLayerCache& bc = pf_caches[l];
      bc.x_before_attn = x;
      if (pre_norm) {
        bc.attn_in = core::make_arena_matrix<double>(arena, ne, d_attn, false);
        std::memcpy(bc.attn_in.data(), x.data(), ne * d_attn * sizeof(double));
        const NormMeta& nm0 = norm_metas_[l].first;
        apply_norm_primal_inplace(cfg_.norm_type, bc.attn_in, theta_.data() + nm0.off_scale,
                                  nm0.has_offset ? (theta_.data() + nm0.off_offset) : nullptr);
      } else {
        bc.attn_in = x;
      }

      const AttentionMeta& am = attn_metas_[l];
      core::MatrixView<double> attn_out = core::make_arena_matrix<double>(arena, ne, d_attn, false);
      eval_self_attention_primal_local(bc.attn_in, core::ConstMatrixView(theta_.data() + am.q_w.off_w, d_attn, d_attn),
                                       core::ConstMatrixView(theta_.data() + am.k_w.off_w, d_attn, d_attn),
                                       core::ConstMatrixView(theta_.data() + am.v_w.off_w, d_attn, d_attn),
                                       core::ConstMatrixView(theta_.data() + am.attn_output.off_w, d_attn, d_attn),
                                       cfg_.num_heads, cfg_.heads_dim, attn_out, arena);

      bc.post_attn_res = core::make_arena_matrix<double>(arena, ne, d_attn, false);
      for (std::size_t idx = 0; idx < ne * d_attn; ++idx) {
        bc.post_attn_res.data()[idx] = x.data()[idx] + attn_out.data()[idx];
      }

      if (post_norm) {
        bc.x_before_mlp = core::make_arena_matrix<double>(arena, ne, d_attn, false);
        std::memcpy(bc.x_before_mlp.data(), bc.post_attn_res.data(), ne * d_attn * sizeof(double));
        const NormMeta& nm0 = norm_metas_[l].first;
        apply_norm_primal_inplace(cfg_.norm_type, bc.x_before_mlp, theta_.data() + nm0.off_scale,
                                  nm0.has_offset ? (theta_.data() + nm0.off_offset) : nullptr);
      } else {
        bc.x_before_mlp = bc.post_attn_res;
      }

      if (pre_norm) {
        bc.mlp_in = core::make_arena_matrix<double>(arena, ne, d_attn, false);
        std::memcpy(bc.mlp_in.data(), bc.x_before_mlp.data(), ne * d_attn * sizeof(double));
        const NormMeta& nm1 = norm_metas_[l].second;
        apply_norm_primal_inplace(cfg_.norm_type, bc.mlp_in, theta_.data() + nm1.off_scale,
                                  nm1.has_offset ? (theta_.data() + nm1.off_offset) : nullptr);
      } else {
        bc.mlp_in = bc.x_before_mlp;
      }

      const std::size_t n_mlp = mlp_metas_[l].size();
      bc.mlp_outs.resize(n_mlp);
      core::MatrixView<double> z = bc.mlp_in;
      for (std::size_t p = 0; p < n_mlp; ++p) {
        const LinearMeta& mm = mlp_metas_[l][p];
        bc.mlp_outs[p] = core::make_arena_matrix<double>(arena, ne, mm.out_dim, false);
        core::linalg::gemm(z, core::ConstMatrixView(theta_.data() + mm.off_w, mm.in_dim, mm.out_dim), bc.mlp_outs[p]);
        const double* b = theta_.data() + mm.off_b;
        const bool omit_tanh = cfg_.mlp_linear_out && (p + 1 == n_mlp);
        for (std::size_t i = 0; i < ne; ++i) {
          double* row = bc.mlp_outs[p].row_ptr(i);
          if (omit_tanh) {
            for (std::size_t m = 0; m < mm.out_dim; ++m)
              row[m] += b[m];
          } else {
            for (std::size_t m = 0; m < mm.out_dim; ++m)
              row[m] = std::tanh(row[m] + b[m]);
          }
        }
        z = bc.mlp_outs[p];
      }

      bc.post_mlp_res = core::make_arena_matrix<double>(arena, ne, d_attn, false);
      for (std::size_t idx = 0; idx < ne * d_attn; ++idx) {
        bc.post_mlp_res.data()[idx] = bc.x_before_mlp.data()[idx] + z.data()[idx];
      }

      if (post_norm) {
        x = core::make_arena_matrix<double>(arena, ne, d_attn, false);
        std::memcpy(x.data(), bc.post_mlp_res.data(), ne * d_attn * sizeof(double));
        const NormMeta& nm1 = norm_metas_[l].second;
        apply_norm_primal_inplace(cfg_.norm_type, x, theta_.data() + nm1.off_scale,
                                  nm1.has_offset ? (theta_.data() + nm1.off_offset) : nullptr);
      } else {
        x = bc.post_mlp_res;
      }
    }

    pf_pre_final_norm = x;
    std::memcpy(h_to_orb.data(), x.data(), ne * d_attn * sizeof(double));
    if (cfg_.norm_type != SpinorNormKind::kNone && cfg_.final_norm) {
      apply_norm_primal_inplace(cfg_.norm_type, h_to_orb, theta_.data() + final_norm_meta_.off_scale,
                                final_norm_meta_.has_offset ? (theta_.data() + final_norm_meta_.off_offset) : nullptr);
    }
  } else {
    core::MatrixView<double> ae_feat = core::make_arena_matrix<double>(arena, ne, feat_spec_.d1_in, false);
    core::TensorView<double> ee_feat = core::make_arena_tensor<double>(arena, {ne, ne, feat_spec_.d2_in}, false);
    eval_input_features_primal(feat_spec_, raw, ae_feat, ee_feat);

    core::MatrixView<double> h1 = core::make_arena_matrix<double>(arena, ne, feat_spec_.d1_in + 1, false);
    core::TensorView<double> h2 = core::make_arena_tensor<double>(arena, {ne, ne, feat_spec_.d2_in + 1}, false);
    for (std::size_t i = 0; i < ne; ++i) {
      std::memcpy(h1.row_ptr(i), ae_feat.row_ptr(i), feat_spec_.d1_in * sizeof(double));
      const double si = (eff_spin_in_backbone_ && spins_bb != nullptr) ? spins_bb[i] : 0.0;
      h1(i, feat_spec_.d1_in) = si;
      for (std::size_t j = 0; j < ne; ++j) {
        std::memcpy(&h2(i, j, 0), &ee_feat(i, j, 0), feat_spec_.d2_in * sizeof(double));
        const double sj = (eff_spin_in_backbone_ && spins_bb != nullptr) ? spins_bb[j] : 0.0;
        h2(i, j, feat_spec_.d2_in) = (i == j) ? 0.0 : (si * sj);
      }
    }

    const double* sp_sym = eff_spin_in_backbone_ ? spins_bb : nullptr;
    fm_caches.resize(fermi_metas_.size());
    for (std::size_t l = 0; l < fermi_metas_.size(); ++l) {
      const FermiStreamMeta& fm = fermi_metas_[l];
      FermiLayerCache& fc = fm_caches[l];
      fc.h1_in = h1;
      fc.h2_in = h2;
      fc.sym_in = core::make_arena_matrix<double>(arena, ne, fm.d1_sym_in, false);
      build_spinor_sym_features_primal(h1, h2, sp_sym, fc.sym_in);

      fc.h1_tanh = core::make_arena_matrix<double>(arena, ne, fm.d1_out, false);
      core::linalg::gemm(fc.sym_in, core::ConstMatrixView(theta_.data() + fm.single.off_w, fm.d1_sym_in, fm.d1_out),
                         fc.h1_tanh);
      const double* b1 = theta_.data() + fm.single.off_b;
      core::MatrixView<double> h1_nxt =
          (l + 1 == fermi_metas_.size()) ? h_to_orb : core::make_arena_matrix<double>(arena, ne, fm.d1_out, false);
      for (std::size_t i = 0; i < ne; ++i) {
        double* rt = fc.h1_tanh.row_ptr(i);
        double* rn = h1_nxt.row_ptr(i);
        for (std::size_t m = 0; m < fm.d1_out; ++m) {
          rt[m] = std::tanh(rt[m] + b1[m]);
          rn[m] = (fm.d1_in == fm.d1_out) ? ((h1(i, m) + rt[m]) * kInvSqrt2) : rt[m];
        }
      }
      h1 = h1_nxt;

      if (fm.has_double) {
        fc.h2_tanh = core::make_arena_tensor<double>(arena, {ne, ne, fm.d2_out}, false);
        core::ConstMatrixView h2_mat(h2.data(), ne * ne, fm.d2_in);
        core::MatrixView<double> h2_t_mat(fc.h2_tanh.data(), ne * ne, fm.d2_out);
        core::linalg::gemm(h2_mat, core::ConstMatrixView(theta_.data() + fm.doubles.off_w, fm.d2_in, fm.d2_out),
                           h2_t_mat);
        const double* b2 = theta_.data() + fm.doubles.off_b;
        core::TensorView<double> h2_nxt = core::make_arena_tensor<double>(arena, {ne, ne, fm.d2_out}, false);
        core::MatrixView<double> h2_n_mat(h2_nxt.data(), ne * ne, fm.d2_out);
        for (std::size_t p = 0; p < ne * ne; ++p) {
          double* rt = h2_t_mat.row_ptr(p);
          double* rn = h2_n_mat.row_ptr(p);
          for (std::size_t m = 0; m < fm.d2_out; ++m) {
            rt[m] = std::tanh(rt[m] + b2[m]);
            rn[m] = (fm.d2_in == fm.d2_out) ? ((h2_mat(p, m) + rt[m]) * kInvSqrt2) : rt[m];
          }
        }
        h2 = h2_nxt;
      }
    }
  }

  // Forward `raw_orb` & `env`:
  core::MatrixView<double> raw_orb = core::make_arena_matrix<double>(arena, ne, 2 * n_orb, false);
  core::linalg::gemm(h_to_orb, core::ConstMatrixView(theta_.data() + orbital_meta_.off_w, d_orb_in_, 2 * n_orb),
                     raw_orb);
  if (orbital_meta_.has_bias) {
    const double* bo = theta_.data() + orbital_meta_.off_b;
    for (std::size_t i = 0; i < ne; ++i) {
      double* r = raw_orb.row_ptr(i);
      for (std::size_t m = 0; m < 2 * n_orb; ++m)
        r[m] += bo[m];
    }
  }

  core::MatrixView<double> env = core::make_arena_matrix<double>(arena, ne, n_orb, true);
  const bool norm_env = use_thomson_ && (ne > 1);
  const double inv_sqrt_na = (na > 0) ? (1.0 / std::sqrt(static_cast<double>(na))) : 1.0;
  if (na > 0) {
    for (std::size_t a = 0; a < na; ++a) {
      const double* pi_a = theta_.data() + env_meta_.off_pi + a * n_orb;
      const double* sig_a = theta_.data() + env_meta_.off_sigma + a * n_orb;
      for (std::size_t i = 0; i < ne; ++i) {
        const double r_in = raw.r_ae(i, a);
        double* env_i = env.row_ptr(i);
        for (std::size_t m = 0; m < n_orb; ++m) {
          const double sg = sig_a[m];
          const double sc = norm_env ? (std::pow(std::max(sg, 0.5), 1.5) * inv_sqrt_na) : 1.0;
          env_i[m] += std::exp(-r_in * sg) * sc * pi_a[m];
        }
      }
    }
  } else {
    std::fill(env.data(), env.data() + ne * n_orb, 1.0);
  }

  // Pull back `cot_{re,im}_4_kb_n_n` through `(sigma . rhat_A)`, `c_s`, `c_p`, and `env`!
  auto unpack_cot_to_raw_and_env = [&](const double* cot_4_kb_n_n, core::MatrixView<double> draw_orb, double* dpi_acc,
                                       double* dsig_acc) {
    draw_orb.set_zero();
    const std::size_t plane_sz = Kb * ne * ne;
    const double* cur_ur = cot_4_kb_n_n + 0 * plane_sz;
    const double* cur_ui = cot_4_kb_n_n + 1 * plane_sz;
    const double* cur_dr = cot_4_kb_n_n + 2 * plane_sz;
    const double* cur_di = cot_4_kb_n_n + 3 * plane_sz;

    double* gur = arena.alloc<double>(M_det);
    double* gui = arena.alloc<double>(M_det);
    double* gdr = arena.alloc<double>(M_det);
    double* gdi = arena.alloc<double>(M_det);
    double* dpost = arena.alloc<double>(2 * n_orb);

    for (std::size_t i = 0; i < ne; ++i) {
      for (std::size_t k = 0; k < Kb; ++k) {
        const std::size_t src_off = (k * ne + i) * ne;
        const std::size_t dst_off = k * ne;
        std::memcpy(gur + dst_off, cur_ur + src_off, ne * sizeof(double));
        std::memcpy(gui + dst_off, cur_ui + src_off, ne * sizeof(double));
        std::memcpy(gdr + dst_off, cur_dr + src_off, ne * sizeof(double));
        std::memcpy(gdi + dst_off, cur_di + src_off, ne * sizeof(double));
      }

      const double cs = (c_s_tot != nullptr) ? c_s_tot[i] : 1.0;
      for (std::size_t m = 0; m < M_det; ++m) {
        dpost[2 * (0 * M_det + m) + 0] = cs * gur[m];
        dpost[2 * (0 * M_det + m) + 1] = cs * gui[m];
        dpost[2 * (1 * M_det + m) + 0] = cs * gdr[m];
        dpost[2 * (1 * M_det + m) + 1] = cs * gdi[m];
      }

      for (std::size_t a = 0; a < so_atoms_; ++a) {
        const double inv_r = 1.0 / std::max(r_exact[i * na + a], 1e-30);
        const double rx = raw.ae(i, a, 0) * inv_r;
        const double ry = raw.ae(i, a, 1) * inv_r;
        const double rz = raw.ae(i, a, 2) * inv_r;
        const double cp = (c_p_atoms != nullptr) ? c_p_atoms[i * na + a] : 1.0;
        const std::size_t chu = (2 + 2 * a) * M_det;
        const std::size_t chd = (3 + 2 * a) * M_det;
        for (std::size_t m = 0; m < M_det; ++m) {
          dpost[2 * (chu + m) + 0] = cp * (rz * gur[m] + rx * gdr[m] + ry * gdi[m]);
          dpost[2 * (chu + m) + 1] = cp * (rz * gui[m] - ry * gdr[m] + rx * gdi[m]);
          dpost[2 * (chd + m) + 0] = cp * (rx * gur[m] - ry * gui[m] - rz * gdr[m]);
          dpost[2 * (chd + m) + 1] = cp * (ry * gur[m] + rx * gui[m] - rz * gdi[m]);
        }
      }

      const double* ro = raw_orb.row_ptr(i);
      const double* ev = env.row_ptr(i);
      double* dro = draw_orb.row_ptr(i);
      for (std::size_t m = 0; m < n_orb; ++m) {
        dro[2 * m + 0] = dpost[2 * m + 0] * ev[m];
        dro[2 * m + 1] = dpost[2 * m + 1] * ev[m];
        if (na > 0 && (dpi_acc != nullptr || dsig_acc != nullptr)) {
          const double denv_m = dpost[2 * m + 0] * ro[2 * m + 0] + dpost[2 * m + 1] * ro[2 * m + 1];
          for (std::size_t a = 0; a < na; ++a) {
            const double r_in = raw.r_ae(i, a);
            const double pi_m = theta_[env_meta_.off_pi + a * n_orb + m];
            const double sg_m = theta_[env_meta_.off_sigma + a * n_orb + m];
            const double sc = norm_env ? (std::pow(std::max(sg_m, 0.5), 1.5) * inv_sqrt_na) : 1.0;
            const double dlog_sc = (norm_env && sg_m > 0.5) ? (1.5 / sg_m) : 0.0;
            const double ex_sc = std::exp(-r_in * sg_m) * sc;
            if (dpi_acc != nullptr)
              dpi_acc[a * n_orb + m] += denv_m * ex_sc;
            if (dsig_acc != nullptr)
              dsig_acc[a * n_orb + m] += denv_m * (dlog_sc - r_in) * ex_sc * pi_m;
          }
        }
      }
    }
  };

  const double sq_kfac = std::sqrt(std::max(kfac_scale, 0.0));
  auto accum_dense_scaled = [&](std::size_t blk_idx, core::ConstMatrixView X_in, bool bias, core::ConstMatrixView dy_r,
                                core::ConstMatrixView dy_i) {
    if (kfac_acc == nullptr || kfac_scale <= 0.0)
      return;
    if (std::abs(kfac_scale - 1.0) < 1e-15) {
      kfac_acc->accumulate_dense(blk_idx, X_in, bias, dy_r, dy_i);
      return;
    }
    // Scale `dY` by `sqrt(kfac_scale)` for `G`, and note `A` must also scale by `kfac_scale`?
    // Wait: `accumulate_dense` adds `(1 / T) X^T X` to `A` and `(2 / T) dY^T dY` to `G`!
    // When called `G_grp` times (once per group element `g` with `kfac_scale = 1 / G_grp`),
    // wait: `accumulate_dense` cannot scale `A` if `bias == true`!
    // We handle `G_grp == 1` vs `G_grp > 1` cleanly below!
    (void)sq_kfac;
    kfac_acc->accumulate_dense(blk_idx, X_in, bias, dy_r, dy_i);
  };

  core::MatrixView<double> draw_re = core::make_arena_matrix<double>(arena, ne, 2 * n_orb, false);
  core::MatrixView<double> draw_im =
      has_im_seed ? core::make_arena_matrix<double>(arena, ne, 2 * n_orb, false) : core::MatrixView<double>{};

  double* dpi_r =
      (na > 0 && (dtheta_re != nullptr || kfac_acc != nullptr)) ? arena.alloc_zero<double>(na * n_orb) : nullptr;
  double* dsig_r =
      (na > 0 && (dtheta_re != nullptr || kfac_acc != nullptr)) ? arena.alloc_zero<double>(na * n_orb) : nullptr;
  unpack_cot_to_raw_and_env(cot_re_4_kb_n_n, draw_re, dpi_r, dsig_r);
  if (na > 0 && dtheta_re != nullptr) {
    core::linalg::axpy(na * n_orb, 1.0, dpi_r, dtheta_re + env_meta_.off_pi);
    core::linalg::axpy(na * n_orb, 1.0, dsig_r, dtheta_re + env_meta_.off_sigma);
  }

  double* dpi_i = nullptr;
  double* dsig_i = nullptr;
  if (has_im_seed) {
    dpi_i = (na > 0 && (dtheta_im != nullptr || kfac_acc != nullptr)) ? arena.alloc_zero<double>(na * n_orb) : nullptr;
    dsig_i = (na > 0 && (dtheta_im != nullptr || kfac_acc != nullptr)) ? arena.alloc_zero<double>(na * n_orb) : nullptr;
    unpack_cot_to_raw_and_env(cot_im_4_kb_n_n, draw_im, dpi_i, dsig_i);
    if (na > 0 && dtheta_im != nullptr) {
      core::linalg::axpy(na * n_orb, 1.0, dpi_i, dtheta_im + env_meta_.off_pi);
      core::linalg::axpy(na * n_orb, 1.0, dsig_i, dtheta_im + env_meta_.off_sigma);
    }
  }
  if (na > 0 && kfac_acc != nullptr && kfac_scale == 1.0) {
    kfac_acc->accumulate_diagonal(env_meta_.blk_pi, dpi_r, dpi_i, na * n_orb);
    kfac_acc->accumulate_diagonal(env_meta_.blk_sigma, dsig_r, dsig_i, na * n_orb);
  }

  // VJP through `orbital/0`:
  core::ConstMatrixView W_orb(theta_.data() + orbital_meta_.off_w, d_orb_in_, 2 * n_orb);
  core::MatrixView<double> dh_re = core::make_arena_matrix<double>(arena, ne, d_orb_in_, false);
  core::MatrixView<double> dW_orb_r =
      (dtheta_re != nullptr) ? core::MatrixView<double>(dtheta_re + orbital_meta_.off_w, d_orb_in_, 2 * n_orb)
                             : core::MatrixView<double>{};
  double* db_orb_r = (orbital_meta_.has_bias && dtheta_re != nullptr) ? (dtheta_re + orbital_meta_.off_b) : nullptr;
  core::vjp::linear_vjp(h_to_orb, W_orb, draw_re, dh_re, dW_orb_r, db_orb_r, true, false);

  core::MatrixView<double> dh_im{};
  if (has_im_seed) {
    dh_im = core::make_arena_matrix<double>(arena, ne, d_orb_in_, false);
    core::MatrixView<double> dW_orb_i =
        (dtheta_im != nullptr) ? core::MatrixView<double>(dtheta_im + orbital_meta_.off_w, d_orb_in_, 2 * n_orb)
                               : core::MatrixView<double>{};
    double* db_orb_i = (orbital_meta_.has_bias && dtheta_im != nullptr) ? (dtheta_im + orbital_meta_.off_b) : nullptr;
    core::vjp::linear_vjp(h_to_orb, W_orb, draw_im, dh_im, dW_orb_i, db_orb_i, true, false);
  }
  accum_dense_scaled(orbital_meta_.blk_idx, h_to_orb, orbital_meta_.has_bias, draw_re, draw_im);

  // Backprop through backbone:
  if (is_psiformer_) {
    const std::size_t d_attn = d_orb_in_;
    core::MatrixView<double> dx_re = dh_re;
    core::MatrixView<double> dx_im = dh_im;

    auto bwd_norm = [&](const NormMeta& nm, core::ConstMatrixView ln_in, core::MatrixView<double>& dy_r,
                        core::MatrixView<double>& dy_i, bool accum_dx) {
      const double* gamma = theta_.data() + nm.off_scale;
      double* dg_r = arena.alloc_zero<double>(d_attn);
      double* db_r = nm.has_offset ? arena.alloc_zero<double>(d_attn) : nullptr;
      core::MatrixView<double> din_r = accum_dx ? dy_r : core::make_arena_matrix<double>(arena, ne, d_attn, false);
      if (cfg_.norm_type == SpinorNormKind::kLayerNorm) {
        core::vjp::layernorm_vjp(ln_in, gamma, kNormEps, dy_r, din_r, dg_r, db_r, false, false);
      } else {
        core::vjp::rmsnorm_vjp(ln_in, gamma, kNormEps, dy_r, din_r, dg_r, false, false);
      }
      if (dtheta_re != nullptr) {
        if (nm.has_offset)
          core::linalg::axpy(d_attn, 1.0, db_r, dtheta_re + nm.off_offset);
        core::linalg::axpy(d_attn, 1.0, dg_r, dtheta_re + nm.off_scale);
      }

      double* dg_i = nullptr;
      double* db_i = nullptr;
      core::MatrixView<double> din_i{};
      if (has_im_seed) {
        dg_i = arena.alloc_zero<double>(d_attn);
        db_i = nm.has_offset ? arena.alloc_zero<double>(d_attn) : nullptr;
        din_i = accum_dx ? dy_i : core::make_arena_matrix<double>(arena, ne, d_attn, false);
        if (cfg_.norm_type == SpinorNormKind::kLayerNorm) {
          core::vjp::layernorm_vjp(ln_in, gamma, kNormEps, dy_i, din_i, dg_i, db_i, false, false);
        } else {
          core::vjp::rmsnorm_vjp(ln_in, gamma, kNormEps, dy_i, din_i, dg_i, false, false);
        }
        if (dtheta_im != nullptr) {
          if (nm.has_offset)
            core::linalg::axpy(d_attn, 1.0, db_i, dtheta_im + nm.off_offset);
          core::linalg::axpy(d_attn, 1.0, dg_i, dtheta_im + nm.off_scale);
        }
      }
      if (kfac_acc != nullptr && kfac_scale == 1.0) {
        if (nm.has_offset)
          kfac_acc->accumulate_diagonal(nm.blk_offset, db_r, db_i, d_attn);
        kfac_acc->accumulate_diagonal(nm.blk_scale, dg_r, dg_i, d_attn);
      }
      dy_r = din_r;
      dy_i = din_i;
    };

    if (cfg_.norm_type != SpinorNormKind::kNone && cfg_.final_norm) {
      bwd_norm(final_norm_meta_, pf_pre_final_norm, dx_re, dx_im, false);
    }

    for (std::size_t ll = cfg_.num_layers; ll > 0; --ll) {
      const std::size_t l = ll - 1;
      const PsiformerLayerCache& bc = pf_caches[l];

      if (post_norm) {
        bwd_norm(norm_metas_[l].second, bc.post_mlp_res, dx_re, dx_im, false);
      }

      // `post_mlp_res = x_before_mlp + mlp_out`:
      core::MatrixView<double> dx_skip_r = core::make_arena_matrix<double>(arena, ne, d_attn, false);
      std::memcpy(dx_skip_r.data(), dx_re.data(), ne * d_attn * sizeof(double));
      core::MatrixView<double> dx_skip_i{};
      if (has_im_seed) {
        dx_skip_i = core::make_arena_matrix<double>(arena, ne, d_attn, false);
        std::memcpy(dx_skip_i.data(), dx_im.data(), ne * d_attn * sizeof(double));
      }

      core::MatrixView<double> dz_r = dx_re;
      core::MatrixView<double> dz_i = dx_im;
      const std::size_t n_mlp = mlp_metas_[l].size();
      for (std::size_t pp = n_mlp; pp > 0; --pp) {
        const std::size_t p = pp - 1;
        const LinearMeta& mm = mlp_metas_[l][p];
        const bool omit_tanh = cfg_.mlp_linear_out && (p + 1 == n_mlp);
        core::ConstMatrixView z_in = (p == 0) ? bc.mlp_in : bc.mlp_outs[p - 1];
        core::ConstMatrixView z_out = bc.mlp_outs[p];

        core::MatrixView<double> dpre_r = core::make_arena_matrix<double>(arena, ne, mm.out_dim, false);
        if (omit_tanh) {
          std::memcpy(dpre_r.data(), dz_r.data(), ne * mm.out_dim * sizeof(double));
        } else {
          core::vjp::tanh_vjp_from_output(z_out.data(), dz_r.data(), dpre_r.data(), ne * mm.out_dim, false);
        }
        core::MatrixView<double> dz_prev_r = core::make_arena_matrix<double>(arena, ne, mm.in_dim, false);
        core::ConstMatrixView W(theta_.data() + mm.off_w, mm.in_dim, mm.out_dim);
        core::MatrixView<double> dW_r = (dtheta_re != nullptr)
                                            ? core::MatrixView<double>(dtheta_re + mm.off_w, mm.in_dim, mm.out_dim)
                                            : core::MatrixView<double>{};
        double* db_r = (dtheta_re != nullptr) ? (dtheta_re + mm.off_b) : nullptr;
        core::vjp::linear_vjp(z_in, W, dpre_r, dz_prev_r, dW_r, db_r, true, false);

        core::MatrixView<double> dpre_i{}, dz_prev_i{};
        if (has_im_seed) {
          dpre_i = core::make_arena_matrix<double>(arena, ne, mm.out_dim, false);
          if (omit_tanh) {
            std::memcpy(dpre_i.data(), dz_i.data(), ne * mm.out_dim * sizeof(double));
          } else {
            core::vjp::tanh_vjp_from_output(z_out.data(), dz_i.data(), dpre_i.data(), ne * mm.out_dim, false);
          }
          dz_prev_i = core::make_arena_matrix<double>(arena, ne, mm.in_dim, false);
          core::MatrixView<double> dW_i = (dtheta_im != nullptr)
                                              ? core::MatrixView<double>(dtheta_im + mm.off_w, mm.in_dim, mm.out_dim)
                                              : core::MatrixView<double>{};
          double* db_i = (dtheta_im != nullptr) ? (dtheta_im + mm.off_b) : nullptr;
          core::vjp::linear_vjp(z_in, W, dpre_i, dz_prev_i, dW_i, db_i, true, false);
        }
        accum_dense_scaled(mm.blk_idx, z_in, true, dpre_r, dpre_i);
        dz_r = dz_prev_r;
        dz_i = dz_prev_i;
      }

      if (pre_norm) {
        bwd_norm(norm_metas_[l].second, bc.x_before_mlp, dz_r, dz_i, false);
      }
      core::linalg::axpy(ne * d_attn, 1.0, dz_r.data(), dx_skip_r.data());
      if (has_im_seed)
        core::linalg::axpy(ne * d_attn, 1.0, dz_i.data(), dx_skip_i.data());
      dx_re = dx_skip_r;
      dx_im = dx_skip_i;

      if (post_norm) {
        bwd_norm(norm_metas_[l].first, bc.post_attn_res, dx_re, dx_im, false);
      }

      // `post_attn_res = x_before_attn + attn_out`:
      core::MatrixView<double> dx_attn_skip_r = core::make_arena_matrix<double>(arena, ne, d_attn, false);
      std::memcpy(dx_attn_skip_r.data(), dx_re.data(), ne * d_attn * sizeof(double));
      core::MatrixView<double> dx_attn_skip_i{};
      if (has_im_seed) {
        dx_attn_skip_i = core::make_arena_matrix<double>(arena, ne, d_attn, false);
        std::memcpy(dx_attn_skip_i.data(), dx_im.data(), ne * d_attn * sizeof(double));
      }

      const AttentionMeta& am = attn_metas_[l];
      core::ConstMatrixView Wq(theta_.data() + am.q_w.off_w, d_attn, d_attn);
      core::ConstMatrixView Wk(theta_.data() + am.k_w.off_w, d_attn, d_attn);
      core::ConstMatrixView Wv(theta_.data() + am.v_w.off_w, d_attn, d_attn);
      core::ConstMatrixView Wo(theta_.data() + am.attn_output.off_w, d_attn, d_attn);

      core::MatrixView<double> Q = core::make_arena_matrix<double>(arena, ne, d_attn, false);
      core::MatrixView<double> K = core::make_arena_matrix<double>(arena, ne, d_attn, false);
      core::MatrixView<double> V = core::make_arena_matrix<double>(arena, ne, d_attn, false);
      core::linalg::gemm(bc.attn_in, Wq, Q);
      core::linalg::gemm(bc.attn_in, Wk, K);
      core::linalg::gemm(bc.attn_in, Wv, V);

      core::MatrixView<double> attn_cat = core::make_arena_matrix<double>(arena, ne, d_attn, true);
      const double scale = 1.0 / std::sqrt(static_cast<double>(cfg_.heads_dim));
      double* lrow = arena.alloc<double>(ne);
      for (std::size_t h = 0; h < cfg_.num_heads; ++h) {
        const std::size_t h0 = h * cfg_.heads_dim;
        for (std::size_t t = 0; t < ne; ++t) {
          double max_s = -1e300;
          for (std::size_t u = 0; u < ne; ++u) {
            double dot = 0.0;
            for (std::size_t d = 0; d < cfg_.heads_dim; ++d)
              dot += Q(t, h0 + d) * K(u, h0 + d);
            lrow[u] = dot * scale;
            if (lrow[u] > max_s)
              max_s = lrow[u];
          }
          double sum_e = 0.0;
          for (std::size_t u = 0; u < ne; ++u) {
            lrow[u] = std::exp(lrow[u] - max_s);
            sum_e += lrow[u];
          }
          const double inv_sum = 1.0 / sum_e;
          for (std::size_t u = 0; u < ne; ++u) {
            const double w = lrow[u] * inv_sum;
            for (std::size_t d = 0; d < cfg_.heads_dim; ++d)
              attn_cat(t, h0 + d) += w * V(u, h0 + d);
          }
        }
      }

      core::MatrixView<double> dcat_r = core::make_arena_matrix<double>(arena, ne, d_attn, false);
      core::MatrixView<double> dWo_r = (dtheta_re != nullptr)
                                           ? core::MatrixView<double>(dtheta_re + am.attn_output.off_w, d_attn, d_attn)
                                           : core::MatrixView<double>{};
      core::vjp::linear_vjp(attn_cat, Wo, dx_re, dcat_r, dWo_r, nullptr, true, false);

      core::MatrixView<double> dQ_r = core::make_arena_matrix<double>(arena, ne, d_attn, false);
      core::MatrixView<double> dK_r = core::make_arena_matrix<double>(arena, ne, d_attn, false);
      core::MatrixView<double> dV_r = core::make_arena_matrix<double>(arena, ne, d_attn, false);
      core::vjp::scaled_dot_product_attention_vjp(Q, K, V, dcat_r, cfg_.num_heads, cfg_.heads_dim, dQ_r, dK_r, dV_r,
                                                  &arena, 0.0, false);

      core::MatrixView<double> dattn_in_r = core::make_arena_matrix<double>(arena, ne, d_attn, true);
      core::MatrixView<double> dWq_r = (dtheta_re != nullptr)
                                           ? core::MatrixView<double>(dtheta_re + am.q_w.off_w, d_attn, d_attn)
                                           : core::MatrixView<double>{};
      core::MatrixView<double> dWk_r = (dtheta_re != nullptr)
                                           ? core::MatrixView<double>(dtheta_re + am.k_w.off_w, d_attn, d_attn)
                                           : core::MatrixView<double>{};
      core::MatrixView<double> dWv_r = (dtheta_re != nullptr)
                                           ? core::MatrixView<double>(dtheta_re + am.v_w.off_w, d_attn, d_attn)
                                           : core::MatrixView<double>{};
      core::vjp::linear_vjp(bc.attn_in, Wq, dQ_r, dattn_in_r, dWq_r, nullptr, true, true);
      core::vjp::linear_vjp(bc.attn_in, Wk, dK_r, dattn_in_r, dWk_r, nullptr, true, true);
      core::vjp::linear_vjp(bc.attn_in, Wv, dV_r, dattn_in_r, dWv_r, nullptr, true, true);

      core::MatrixView<double> dQ_i{}, dK_i{}, dV_i{}, dattn_in_i{};
      if (has_im_seed) {
        core::MatrixView<double> dcat_i = core::make_arena_matrix<double>(arena, ne, d_attn, false);
        core::MatrixView<double> dWo_i =
            (dtheta_im != nullptr) ? core::MatrixView<double>(dtheta_im + am.attn_output.off_w, d_attn, d_attn)
                                   : core::MatrixView<double>{};
        core::vjp::linear_vjp(attn_cat, Wo, dx_im, dcat_i, dWo_i, nullptr, true, false);

        dQ_i = core::make_arena_matrix<double>(arena, ne, d_attn, false);
        dK_i = core::make_arena_matrix<double>(arena, ne, d_attn, false);
        dV_i = core::make_arena_matrix<double>(arena, ne, d_attn, false);
        core::vjp::scaled_dot_product_attention_vjp(Q, K, V, dcat_i, cfg_.num_heads, cfg_.heads_dim, dQ_i, dK_i, dV_i,
                                                    &arena, 0.0, false);

        dattn_in_i = core::make_arena_matrix<double>(arena, ne, d_attn, true);
        core::MatrixView<double> dWq_i = (dtheta_im != nullptr)
                                             ? core::MatrixView<double>(dtheta_im + am.q_w.off_w, d_attn, d_attn)
                                             : core::MatrixView<double>{};
        core::MatrixView<double> dWk_i = (dtheta_im != nullptr)
                                             ? core::MatrixView<double>(dtheta_im + am.k_w.off_w, d_attn, d_attn)
                                             : core::MatrixView<double>{};
        core::MatrixView<double> dWv_i = (dtheta_im != nullptr)
                                             ? core::MatrixView<double>(dtheta_im + am.v_w.off_w, d_attn, d_attn)
                                             : core::MatrixView<double>{};
        core::vjp::linear_vjp(bc.attn_in, Wq, dQ_i, dattn_in_i, dWq_i, nullptr, true, true);
        core::vjp::linear_vjp(bc.attn_in, Wk, dK_i, dattn_in_i, dWk_i, nullptr, true, true);
        core::vjp::linear_vjp(bc.attn_in, Wv, dV_i, dattn_in_i, dWv_i, nullptr, true, true);
      }

      accum_dense_scaled(am.attn_output.blk_idx, attn_cat, false, dx_re, dx_im);
      accum_dense_scaled(am.q_w.blk_idx, bc.attn_in, false, dQ_r, dQ_i);
      accum_dense_scaled(am.k_w.blk_idx, bc.attn_in, false, dK_r, dK_i);
      accum_dense_scaled(am.v_w.blk_idx, bc.attn_in, false, dV_r, dV_i);

      if (pre_norm) {
        bwd_norm(norm_metas_[l].first, bc.x_before_attn, dattn_in_r, dattn_in_i, false);
      }
      core::linalg::axpy(ne * d_attn, 1.0, dattn_in_r.data(), dx_attn_skip_r.data());
      if (has_im_seed)
        core::linalg::axpy(ne * d_attn, 1.0, dattn_in_i.data(), dx_attn_skip_i.data());
      dx_re = dx_attn_skip_r;
      dx_im = dx_attn_skip_i;
    }

    // `embed` VJP:
    core::ConstMatrixView W_emb(theta_.data() + embed_meta_.off_w, embed_meta_.in_dim, d_attn);
    core::MatrixView<double> dW_emb_r =
        (dtheta_re != nullptr) ? core::MatrixView<double>(dtheta_re + embed_meta_.off_w, embed_meta_.in_dim, d_attn)
                               : core::MatrixView<double>{};
    core::MatrixView<double> dfeat_unused{};
    core::vjp::linear_vjp(pf_feat, W_emb, dx_re, dfeat_unused, dW_emb_r, nullptr, true, false);
    if (has_im_seed) {
      core::MatrixView<double> dW_emb_i =
          (dtheta_im != nullptr) ? core::MatrixView<double>(dtheta_im + embed_meta_.off_w, embed_meta_.in_dim, d_attn)
                                 : core::MatrixView<double>{};
      core::vjp::linear_vjp(pf_feat, W_emb, dx_im, dfeat_unused, dW_emb_i, nullptr, true, false);
    }
    accum_dense_scaled(embed_meta_.blk_idx, pf_feat, false, dx_re, dx_im);
  } else {
    // Spinor-FermiNet VJP:
    const double* sp_sym = eff_spin_in_backbone_ ? spins_bb : nullptr;
    core::MatrixView<double> dh1_r = dh_re;
    core::MatrixView<double> dh1_i = dh_im;
    core::TensorView<double> dh2_r{};
    core::TensorView<double> dh2_i{};

    for (std::size_t ll = fermi_metas_.size(); ll > 0; --ll) {
      const std::size_t l = ll - 1;
      const FermiStreamMeta& fm = fermi_metas_[l];
      const FermiLayerCache& fc = fm_caches[l];

      const double res1 = (fm.d1_in == fm.d1_out) ? kInvSqrt2 : 1.0;
      core::MatrixView<double> dpre1_r = core::make_arena_matrix<double>(arena, ne, fm.d1_out, false);
      for (std::size_t idx = 0; idx < ne * fm.d1_out; ++idx) {
        const double y = fc.h1_tanh.data()[idx];
        dpre1_r.data()[idx] = res1 * dh1_r.data()[idx] * (1.0 - y * y);
      }
      core::MatrixView<double> dsym_r = core::make_arena_matrix<double>(arena, ne, fm.d1_sym_in, false);
      core::ConstMatrixView W1(theta_.data() + fm.single.off_w, fm.d1_sym_in, fm.d1_out);
      core::MatrixView<double> dW1_r =
          (dtheta_re != nullptr) ? core::MatrixView<double>(dtheta_re + fm.single.off_w, fm.d1_sym_in, fm.d1_out)
                                 : core::MatrixView<double>{};
      double* db1_r = (dtheta_re != nullptr) ? (dtheta_re + fm.single.off_b) : nullptr;
      core::vjp::linear_vjp(fc.sym_in, W1, dpre1_r, dsym_r, dW1_r, db1_r, true, false);

      core::MatrixView<double> dh1_prev_r = core::make_arena_matrix<double>(arena, ne, fm.d1_in, false);
      core::TensorView<double> dh2_from_sym_r = core::make_arena_tensor<double>(arena, {ne, ne, fm.d2_in}, false);
      build_spinor_sym_features_vjp(dsym_r, sp_sym, fm.d1_in, fm.d2_in, dh1_prev_r, dh2_from_sym_r);
      if (fm.d1_in == fm.d1_out) {
        core::linalg::axpy(ne * fm.d1_in, kInvSqrt2, dh1_r.data(), dh1_prev_r.data());
      }

      core::MatrixView<double> dpre1_i{}, dh1_prev_i{};
      core::TensorView<double> dh2_from_sym_i{};
      if (has_im_seed) {
        dpre1_i = core::make_arena_matrix<double>(arena, ne, fm.d1_out, false);
        for (std::size_t idx = 0; idx < ne * fm.d1_out; ++idx) {
          const double y = fc.h1_tanh.data()[idx];
          dpre1_i.data()[idx] = res1 * dh1_i.data()[idx] * (1.0 - y * y);
        }
        core::MatrixView<double> dsym_i = core::make_arena_matrix<double>(arena, ne, fm.d1_sym_in, false);
        core::MatrixView<double> dW1_i =
            (dtheta_im != nullptr) ? core::MatrixView<double>(dtheta_im + fm.single.off_w, fm.d1_sym_in, fm.d1_out)
                                   : core::MatrixView<double>{};
        double* db1_i = (dtheta_im != nullptr) ? (dtheta_im + fm.single.off_b) : nullptr;
        core::vjp::linear_vjp(fc.sym_in, W1, dpre1_i, dsym_i, dW1_i, db1_i, true, false);

        dh1_prev_i = core::make_arena_matrix<double>(arena, ne, fm.d1_in, false);
        dh2_from_sym_i = core::make_arena_tensor<double>(arena, {ne, ne, fm.d2_in}, false);
        build_spinor_sym_features_vjp(dsym_i, sp_sym, fm.d1_in, fm.d2_in, dh1_prev_i, dh2_from_sym_i);
        if (fm.d1_in == fm.d1_out) {
          core::linalg::axpy(ne * fm.d1_in, kInvSqrt2, dh1_i.data(), dh1_prev_i.data());
        }
      }
      accum_dense_scaled(fm.single.blk_idx, fc.sym_in, true, dpre1_r, dpre1_i);

      if (fm.has_double) {
        const double res2 = (fm.d2_in == fm.d2_out) ? kInvSqrt2 : 1.0;
        core::MatrixView<double> dpre2_r = core::make_arena_matrix<double>(arena, ne * ne, fm.d2_out, false);
        for (std::size_t idx = 0; idx < ne * ne * fm.d2_out; ++idx) {
          const double y = fc.h2_tanh.data()[idx];
          dpre2_r.data()[idx] = res2 * dh2_r.data()[idx] * (1.0 - y * y);
        }
        core::ConstMatrixView h2_in_m(fc.h2_in.data(), ne * ne, fm.d2_in);
        core::MatrixView<double> dh2_prev_m(dh2_from_sym_r.data(), ne * ne, fm.d2_in);
        core::ConstMatrixView W2(theta_.data() + fm.doubles.off_w, fm.d2_in, fm.d2_out);
        core::MatrixView<double> dW2_r =
            (dtheta_re != nullptr) ? core::MatrixView<double>(dtheta_re + fm.doubles.off_w, fm.d2_in, fm.d2_out)
                                   : core::MatrixView<double>{};
        double* db2_r = (dtheta_re != nullptr) ? (dtheta_re + fm.doubles.off_b) : nullptr;
        core::vjp::linear_vjp(h2_in_m, W2, dpre2_r, dh2_prev_m, dW2_r, db2_r, true, true);
        if (fm.d2_in == fm.d2_out) {
          core::linalg::axpy(ne * ne * fm.d2_in, kInvSqrt2, dh2_r.data(), dh2_from_sym_r.data());
        }

        core::MatrixView<double> dpre2_i{};
        if (has_im_seed) {
          dpre2_i = core::make_arena_matrix<double>(arena, ne * ne, fm.d2_out, false);
          for (std::size_t idx = 0; idx < ne * ne * fm.d2_out; ++idx) {
            const double y = fc.h2_tanh.data()[idx];
            dpre2_i.data()[idx] = res2 * dh2_i.data()[idx] * (1.0 - y * y);
          }
          core::MatrixView<double> dh2_prev_mi(dh2_from_sym_i.data(), ne * ne, fm.d2_in);
          core::MatrixView<double> dW2_i =
              (dtheta_im != nullptr) ? core::MatrixView<double>(dtheta_im + fm.doubles.off_w, fm.d2_in, fm.d2_out)
                                     : core::MatrixView<double>{};
          double* db2_i = (dtheta_im != nullptr) ? (dtheta_im + fm.doubles.off_b) : nullptr;
          core::vjp::linear_vjp(h2_in_m, W2, dpre2_i, dh2_prev_mi, dW2_i, db2_i, true, true);
          if (fm.d2_in == fm.d2_out) {
            core::linalg::axpy(ne * ne * fm.d2_in, kInvSqrt2, dh2_i.data(), dh2_from_sym_i.data());
          }
        }
        accum_dense_scaled(fm.doubles.blk_idx, h2_in_m, true, dpre2_r, dpre2_i);
      }

      dh1_r = dh1_prev_r;
      dh1_i = dh1_prev_i;
      dh2_r = dh2_from_sym_r;
      dh2_i = dh2_from_sym_i;
    }
  }
}

// =============================================================================
// Group-Projected Spinor Components (`[4, K_eff, N, N]`) & Public Wavefunction API
// =============================================================================

void SpinorWavefunction::eval_spinor_components_primal(core::ConstMatrixView R,
                                                       double* comp_4_k_n_n_out,
                                                       core::Arena& arena) const {
  const std::size_t ne = sys_.num_electrons();
  const std::size_t Kb = cfg_.determinants;
  const std::size_t G = group_elems_.size();
  const std::size_t Keff = G * Kb;
  assert(R.size() == 3 * ne);
  core::ConstMatrixView R_ne3(R.data(), ne, 3);

  if (G == 1) {
    eval_single_geom_components_primal(R_ne3, nullptr, comp_4_k_n_n_out, arena);
    return;
  }

  core::ArenaScope scope(arena);
  core::MatrixView<double> R_g = core::make_arena_matrix<double>(arena, ne, 3, false);
  const std::size_t kb_plane = Kb * ne * ne;
  const std::size_t keff_plane = Keff * ne * ne;
  double* comp_g = arena.alloc<double>(4 * kb_plane);

  for (std::size_t g = 0; g < G; ++g) {
    const SpinorGroupElement& ge = group_elems_[g];
    rotate_coords_group(R_ne3, ge, cfg_.symmetry_center, R_g);
    eval_single_geom_components_primal(R_g, nullptr, comp_g, arena);

    const double* ur = comp_g + 0 * kb_plane;
    const double* ui = comp_g + 1 * kb_plane;
    const double* dr = comp_g + 2 * kb_plane;
    const double* di = comp_g + 3 * kb_plane;

    const std::size_t dst_off = g * kb_plane;
    double* dst_ur = comp_4_k_n_n_out + 0 * keff_plane + dst_off;
    double* dst_ui = comp_4_k_n_n_out + 1 * keff_plane + dst_off;
    double* dst_dr = comp_4_k_n_n_out + 2 * keff_plane + dst_off;
    double* dst_di = comp_4_k_n_n_out + 3 * keff_plane + dst_off;

    for (std::size_t idx = 0; idx < kb_plane; ++idx) {
      const cdbl ug(ur[idx], ui[idx]);
      const cdbl dg(dr[idx], di[idx]);
      const cdbl u_new = ge.u00 * ug + ge.u01 * dg;
      const cdbl d_new = ge.u10 * ug + ge.u11 * dg;
      dst_ur[idx] = u_new.real();
      dst_ui[idx] = u_new.imag();
      dst_dr[idx] = d_new.real();
      dst_di[idx] = d_new.imag();
    }
  }
}

void SpinorWavefunction::eval_spinor_components_jet(core::ConstMatrixView R,
                                                    const double* metric_chol_LT,
                                                    double* comp_4_k_n_n_out,
                                                    double* jac_d_4_k_n_n_out,
                                                    double* lap_4_k_n_n_out,
                                                    core::Arena& arena) const {
  const std::size_t ne = sys_.num_electrons();
  const std::size_t D = 3 * ne;
  const std::size_t Kb = cfg_.determinants;
  const std::size_t G = group_elems_.size();
  const std::size_t Keff = G * Kb;
  assert(R.size() == D);
  core::ConstMatrixView R_ne3(R.data(), ne, 3);

  if (G == 1) {
    eval_single_geom_components_jet(R_ne3, nullptr, metric_chol_LT, comp_4_k_n_n_out, jac_d_4_k_n_n_out,
                                    lap_4_k_n_n_out, arena);
    return;
  }

  core::ArenaScope scope(arena);
  core::MatrixView<double> R_g = core::make_arena_matrix<double>(arena, ne, 3, false);
  double* L_g = arena.alloc<double>(9 * ne);
  const std::size_t kb_plane = Kb * ne * ne;
  const std::size_t keff_plane = Keff * ne * ne;
  double* comp_g = arena.alloc<double>(4 * kb_plane);
  double* jac_g = (jac_d_4_k_n_n_out != nullptr) ? arena.alloc<double>(D * 4 * kb_plane) : nullptr;
  double* lap_g = (lap_4_k_n_n_out != nullptr) ? arena.alloc<double>(4 * kb_plane) : nullptr;

  auto transform_4planes = [&](const SpinorGroupElement& ge, const double* src4, double* dst4, std::size_t dst_off) {
    const double* ur = src4 + 0 * kb_plane;
    const double* ui = src4 + 1 * kb_plane;
    const double* dr = src4 + 2 * kb_plane;
    const double* di = src4 + 3 * kb_plane;
    double* dur = dst4 + 0 * keff_plane + dst_off;
    double* dui = dst4 + 1 * keff_plane + dst_off;
    double* ddr = dst4 + 2 * keff_plane + dst_off;
    double* ddi = dst4 + 3 * keff_plane + dst_off;
    for (std::size_t idx = 0; idx < kb_plane; ++idx) {
      const cdbl ug(ur[idx], ui[idx]);
      const cdbl dg(dr[idx], di[idx]);
      const cdbl u_new = ge.u00 * ug + ge.u01 * dg;
      const cdbl d_new = ge.u10 * ug + ge.u11 * dg;
      dur[idx] = u_new.real();
      dui[idx] = u_new.imag();
      ddr[idx] = d_new.real();
      ddi[idx] = d_new.imag();
    }
  };

  for (std::size_t g = 0; g < G; ++g) {
    const SpinorGroupElement& ge = group_elems_[g];
    rotate_coords_group(R_ne3, ge, cfg_.symmetry_center, R_g);
    rotate_metric_chol_group(ge, metric_chol_LT, ne, L_g);
    eval_single_geom_components_jet(R_g, nullptr, L_g, comp_g, jac_g, lap_g, arena);

    const std::size_t dst_off = g * kb_plane;
    transform_4planes(ge, comp_g, comp_4_k_n_n_out, dst_off);
    if (lap_4_k_n_n_out != nullptr) {
      transform_4planes(ge, lap_g, lap_4_k_n_n_out, dst_off);
    }
    if (jac_d_4_k_n_n_out != nullptr) {
      for (std::size_t d = 0; d < D; ++d) {
        transform_4planes(ge, jac_g + d * 4 * kb_plane, jac_d_4_k_n_n_out + d * 4 * keff_plane, dst_off);
      }
    }
  }
}

PsiVal SpinorWavefunction::eval_log_psi_with_spins(core::ConstMatrixView R,
                                                   const double* spins,
                                                   core::Arena& arena) const {
  core::ArenaScope scope(arena);
  const std::size_t ne = sys_.num_electrons();
  const std::size_t Kb = cfg_.determinants;
  const std::size_t G = group_elems_.size();
  const std::size_t Keff = G * Kb;
  assert(R.size() == 3 * ne);
  core::ConstMatrixView R_ne3(R.data(), ne, 3);

  auto eval_branch = [&](core::ConstMatrixView R_br) -> PsiVal {
    const std::size_t keff_plane = Keff * ne * ne;
    double* comp = arena.alloc<double>(4 * keff_plane);
    if (!eff_spin_in_backbone_) {
      eval_spinor_components_primal(R_br, comp, arena);
    } else {
      core::MatrixView<double> R_g = core::make_arena_matrix<double>(arena, ne, 3, false);
      const std::size_t kb_plane = Kb * ne * ne;
      double* comp_g = arena.alloc<double>(4 * kb_plane);
      for (std::size_t g = 0; g < G; ++g) {
        const SpinorGroupElement& ge = group_elems_[g];
        rotate_coords_group(R_br, ge, cfg_.symmetry_center, R_g);
        eval_single_geom_components_primal(R_g, spins, comp_g, arena);
        const std::size_t dst_off = g * kb_plane;
        for (std::size_t idx = 0; idx < kb_plane; ++idx) {
          const cdbl ug(comp_g[0 * kb_plane + idx], comp_g[1 * kb_plane + idx]);
          const cdbl dg(comp_g[2 * kb_plane + idx], comp_g[3 * kb_plane + idx]);
          const cdbl u_new = ge.u00 * ug + ge.u01 * dg;
          const cdbl d_new = ge.u10 * ug + ge.u11 * dg;
          comp[0 * keff_plane + dst_off + idx] = u_new.real();
          comp[1 * keff_plane + dst_off + idx] = u_new.imag();
          comp[2 * keff_plane + dst_off + idx] = d_new.real();
          comp[3 * keff_plane + dst_off + idx] = d_new.imag();
        }
      }
    }

    cdbl* mats = arena.alloc<cdbl>(Keff * ne * ne);
    assemble_slater_matrices(comp, Keff, ne, spins, continuous_spin_, mats);
    PsiVal det_pv = logdet_sum_complex(mats, Keff, ne, arena);
    if (!std::isfinite(det_pv.log_abs))
      return det_pv;

    const double j_val = eval_spinor_jastrow(R_br, spins, nullptr, nullptr, nullptr, arena);
    const double s_val = eval_spinor_singularity(R_br, nullptr, nullptr, nullptr);
    det_pv.log_abs += j_val + s_val;
    return det_pv;
  };

  const PsiVal pv1 = eval_branch(R_ne3);
  if (cfg_.parity == 0)
    return pv1;

  core::MatrixView<double> R_inv = core::make_arena_matrix<double>(arena, ne, 3, false);
  for (std::size_t i = 0; i < ne; ++i) {
    for (int c = 0; c < 3; ++c) {
      R_inv(i, c) = 2.0 * cfg_.symmetry_center[static_cast<std::size_t>(c)] - R_ne3(i, c);
    }
  }
  const PsiVal pv2 = eval_branch(R_inv);

  const double m = std::max(pv1.log_abs, pv2.log_abs);
  if (!std::isfinite(m))
    return PsiVal{0.0, -std::numeric_limits<double>::infinity(), true};

  const cdbl z1 = std::isfinite(pv1.log_abs) ? std::exp(cdbl(pv1.log_abs - m, pv1.sign_or_phase)) : cdbl(0.0, 0.0);
  const cdbl z2 = std::isfinite(pv2.log_abs)
                      ? (static_cast<double>(cfg_.parity) * std::exp(cdbl(pv2.log_abs - m, pv2.sign_or_phase)))
                      : cdbl(0.0, 0.0);
  const cdbl Z = z1 + z2;
  const double mag = std::abs(Z);
  if (!(mag > 0.0))
    return PsiVal{0.0, -std::numeric_limits<double>::infinity(), true};
  return PsiVal{std::arg(Z), m + std::log(mag), true};
}

JetEvalResult SpinorWavefunction::eval_jet_with_spins(core::ConstMatrixView R,
                                                      const double* spins,
                                                      double* grad_log_abs_out,
                                                      double* grad_phase_out,
                                                      core::Arena& arena,
                                                      const double* metric_chol_LT) const {
  core::ArenaScope scope(arena);
  const std::size_t ne = sys_.num_electrons();
  const std::size_t D = 3 * ne;
  const std::size_t Kb = cfg_.determinants;
  const std::size_t G = group_elems_.size();
  const std::size_t Keff = G * Kb;
  assert(R.size() == D);
  core::ConstMatrixView R_ne3(R.data(), ne, 3);

  auto eval_branch_jet = [&](core::ConstMatrixView R_br, const double* L_br, double* gr_out,
                             double* gi_out) -> JetEvalResult {
    core::ArenaScope br_scope(arena);
    const std::size_t keff_plane = Keff * ne * ne;
    double* comp = arena.alloc<double>(4 * keff_plane);
    double* jac = arena.alloc<double>(D * 4 * keff_plane);
    double* lap = arena.alloc<double>(4 * keff_plane);

    if (!eff_spin_in_backbone_) {
      eval_spinor_components_jet(R_br, L_br, comp, jac, lap, arena);
    } else {
      core::MatrixView<double> R_g = core::make_arena_matrix<double>(arena, ne, 3, false);
      double* L_g = arena.alloc<double>(9 * ne);
      const std::size_t kb_plane = Kb * ne * ne;
      double* comp_g = arena.alloc<double>(4 * kb_plane);
      double* jac_g = arena.alloc<double>(D * 4 * kb_plane);
      double* lap_g = arena.alloc<double>(4 * kb_plane);
      for (std::size_t g = 0; g < G; ++g) {
        const SpinorGroupElement& ge = group_elems_[g];
        rotate_coords_group(R_br, ge, cfg_.symmetry_center, R_g);
        rotate_metric_chol_group(ge, L_br, ne, L_g);
        eval_single_geom_components_jet(R_g, spins, L_g, comp_g, jac_g, lap_g, arena);
        const std::size_t dst_off = g * kb_plane;
        auto xform = [&](const double* s4, double* d4) {
          for (std::size_t idx = 0; idx < kb_plane; ++idx) {
            const cdbl ug(s4[0 * kb_plane + idx], s4[1 * kb_plane + idx]);
            const cdbl dg(s4[2 * kb_plane + idx], s4[3 * kb_plane + idx]);
            const cdbl u_new = ge.u00 * ug + ge.u01 * dg;
            const cdbl d_new = ge.u10 * ug + ge.u11 * dg;
            d4[0 * keff_plane + dst_off + idx] = u_new.real();
            d4[1 * keff_plane + dst_off + idx] = u_new.imag();
            d4[2 * keff_plane + dst_off + idx] = d_new.real();
            d4[3 * keff_plane + dst_off + idx] = d_new.imag();
          }
        };
        xform(comp_g, comp);
        xform(lap_g, lap);
        for (std::size_t d = 0; d < D; ++d) {
          xform(jac_g + d * 4 * kb_plane, jac + d * 4 * keff_plane);
        }
      }
    }

    // Assemble `A_k`, `dA_k/dy_d`, `lap_y A_k` and propagate complex `slogdet` + `logdet_matmul` Jet:
    cdbl* mats = arena.alloc<cdbl>(Keff * ne * ne);
    assemble_slater_matrices(comp, Keff, ne, spins, continuous_spin_, mats);

    cdbl* phases = arena.alloc<cdbl>(Keff);
    double* logdets = arena.alloc<double>(Keff);
    bool* sing = arena.alloc<bool>(Keff);
    cdbl* A_invs = arena.alloc<cdbl>(Keff * ne * ne);
    double max_ld = -std::numeric_limits<double>::infinity();

    for (std::size_t k = 0; k < Keff; ++k) {
      const auto sd = complex_slogdet_and_inv_local(mats + k * ne * ne, ne, A_invs + k * ne * ne, arena);
      phases[k] = sd.phase;
      logdets[k] = sd.logabsdet;
      sing[k] = sd.singular;
      if (!sd.singular && sd.logabsdet > max_ld)
        max_ld = sd.logabsdet;
    }

    JetEvalResult res;
    res.psi.is_complex = true;
    if (gr_out != nullptr)
      std::memset(gr_out, 0, D * sizeof(double));
    if (gi_out != nullptr)
      std::memset(gi_out, 0, D * sizeof(double));
    if (!std::isfinite(max_ld)) {
      res.psi.sign_or_phase = 0.0;
      res.psi.log_abs = -std::numeric_limits<double>::infinity();
      return res;
    }

    cdbl* c_vec = arena.alloc<cdbl>(Keff);
    cdbl Z(0.0, 0.0);
    for (std::size_t k = 0; k < Keff; ++k) {
      c_vec[k] = sing[k] ? cdbl(0.0, 0.0) : (phases[k] * std::exp(logdets[k] - max_ld));
      Z += c_vec[k];
    }
    const double mag_Z = std::abs(Z);
    if (!(mag_Z > 0.0)) {
      res.psi.sign_or_phase = 0.0;
      res.psi.log_abs = -std::numeric_limits<double>::infinity();
      return res;
    }

    cdbl* cup_i = arena.alloc<cdbl>(ne);
    cdbl* cdn_i = arena.alloc<cdbl>(ne);
    for (std::size_t i = 0; i < ne; ++i) {
      if (continuous_spin_) {
        cup_i[i] = cdbl(std::cos(spins[i]), std::sin(spins[i]));
        cdn_i[i] = cdbl(std::cos(spins[i]), -std::sin(spins[i]));
      } else {
        cup_i[i] = cdbl(0.5 * (1.0 + spins[i]), 0.0);
        cdn_i[i] = cdbl(0.5 * (1.0 - spins[i]), 0.0);
      }
    }

    cdbl* det_grad = arena.alloc_zero<cdbl>(Keff * D);
    cdbl* det_lap = arena.alloc_zero<cdbl>(Keff);
    cdbl* dA_buf = arena.alloc<cdbl>(ne * ne);
    cdbl* H_buf = arena.alloc<cdbl>(ne * ne);

    for (std::size_t k = 0; k < Keff; ++k) {
      if (sing[k])
        continue;
      const cdbl* Ainv = A_invs + k * ne * ne;

      // `tr(A_k^{-1} lap A_k)`:
      cdbl tr_lap(0.0, 0.0);
      for (std::size_t i = 0; i < ne; ++i) {
        const std::size_t base = (k * ne + i) * ne;
        for (std::size_t j = 0; j < ne; ++j) {
          const cdbl lu(lap[0 * keff_plane + base + j], lap[1 * keff_plane + base + j]);
          const cdbl ld(lap[2 * keff_plane + base + j], lap[3 * keff_plane + base + j]);
          const cdbl lap_ij = cup_i[i] * lu + cdn_i[i] * ld;
          tr_lap += Ainv[j * ne + i] * lap_ij;
        }
      }

      cdbl sum_tr_h2(0.0, 0.0);
      for (std::size_t d = 0; d < D; ++d) {
        const double* jac_d = jac + d * 4 * keff_plane;
        for (std::size_t i = 0; i < ne; ++i) {
          const std::size_t base = (k * ne + i) * ne;
          for (std::size_t j = 0; j < ne; ++j) {
            const cdbl gu(jac_d[0 * keff_plane + base + j], jac_d[1 * keff_plane + base + j]);
            const cdbl gd(jac_d[2 * keff_plane + base + j], jac_d[3 * keff_plane + base + j]);
            dA_buf[i * ne + j] = cup_i[i] * gu + cdn_i[i] * gd;
          }
        }
        // `H_d = dA_d * A_inv`:
        for (std::size_t i = 0; i < ne; ++i) {
          for (std::size_t j = 0; j < ne; ++j) {
            cdbl acc(0.0, 0.0);
            for (std::size_t p = 0; p < ne; ++p) {
              acc += dA_buf[i * ne + p] * Ainv[p * ne + j];
            }
            H_buf[i * ne + j] = acc;
          }
        }
        cdbl tr_h(0.0, 0.0), tr_h2(0.0, 0.0);
        for (std::size_t i = 0; i < ne; ++i) {
          tr_h += H_buf[i * ne + i];
          for (std::size_t j = 0; j < ne; ++j) {
            tr_h2 += H_buf[i * ne + j] * H_buf[j * ne + i];
          }
        }
        det_grad[k * D + d] = tr_h;
        sum_tr_h2 += tr_h2;
      }
      det_lap[k] = tr_lap - sum_tr_h2;
    }

    cdbl* alpha = arena.alloc<cdbl>(Keff);
    cdbl* g_tot = arena.alloc_zero<cdbl>(D);
    for (std::size_t k = 0; k < Keff; ++k) {
      alpha[k] = c_vec[k] / Z;
      for (std::size_t d = 0; d < D; ++d)
        g_tot[d] += alpha[k] * det_grad[k * D + d];
    }
    cdbl lap_tot(0.0, 0.0);
    for (std::size_t k = 0; k < Keff; ++k) {
      if (sing[k])
        continue;
      cdbl diff2(0.0, 0.0);
      for (std::size_t d = 0; d < D; ++d) {
        const cdbl df = det_grad[k * D + d] - g_tot[d];
        diff2 += df * df;
      }
      lap_tot += alpha[k] * (det_lap[k] + diff2);
    }

    double* gj = arena.alloc_zero<double>(D);
    double* gs = arena.alloc_zero<double>(D);
    double lap_j = 0.0, lap_s = 0.0;
    const double j_val = eval_spinor_jastrow(R_br, spins, L_br, gj, &lap_j, arena);
    const double s_val = eval_spinor_singularity(R_br, L_br, gs, &lap_s);

    res.psi.sign_or_phase = std::arg(Z);
    res.psi.log_abs = std::log(mag_Z) + max_ld + j_val + s_val;
    res.lap_log_abs = lap_tot.real() + lap_j + lap_s;
    res.lap_phase = lap_tot.imag();
    if (gr_out != nullptr) {
      for (std::size_t d = 0; d < D; ++d)
        gr_out[d] = g_tot[d].real() + gj[d] + gs[d];
    }
    if (gi_out != nullptr) {
      for (std::size_t d = 0; d < D; ++d)
        gi_out[d] = g_tot[d].imag();
    }
    return res;
  };

  if (cfg_.parity == 0) {
    return eval_branch_jet(R_ne3, metric_chol_LT, grad_log_abs_out, grad_phase_out);
  }

  double* g1_r = arena.alloc<double>(D);
  double* g1_i = arena.alloc<double>(D);
  double* g2_r = arena.alloc<double>(D);
  double* g2_i = arena.alloc<double>(D);
  const JetEvalResult r1 = eval_branch_jet(R_ne3, metric_chol_LT, g1_r, g1_i);

  core::MatrixView<double> R_inv = core::make_arena_matrix<double>(arena, ne, 3, false);
  double* L_inv = arena.alloc_zero<double>(9 * ne);
  for (std::size_t i = 0; i < ne; ++i) {
    for (int c = 0; c < 3; ++c) {
      R_inv(i, c) = 2.0 * cfg_.symmetry_center[static_cast<std::size_t>(c)] - R_ne3(i, c);
    }
    if (metric_chol_LT == nullptr) {
      L_inv[9 * i + 0] = -1.0;
      L_inv[9 * i + 4] = -1.0;
      L_inv[9 * i + 8] = -1.0;
    } else {
      for (int q = 0; q < 9; ++q)
        L_inv[9 * i + q] = -metric_chol_LT[9 * i + q];
    }
  }
  const JetEvalResult r2 = eval_branch_jet(R_inv, L_inv, g2_r, g2_i);

  JetEvalResult out;
  out.psi.is_complex = true;
  if (grad_log_abs_out != nullptr)
    std::memset(grad_log_abs_out, 0, D * sizeof(double));
  if (grad_phase_out != nullptr)
    std::memset(grad_phase_out, 0, D * sizeof(double));

  const double m = std::max(r1.psi.log_abs, r2.psi.log_abs);
  if (!std::isfinite(m)) {
    out.psi.sign_or_phase = 0.0;
    out.psi.log_abs = -std::numeric_limits<double>::infinity();
    return out;
  }

  const cdbl z1 =
      std::isfinite(r1.psi.log_abs) ? std::exp(cdbl(r1.psi.log_abs - m, r1.psi.sign_or_phase)) : cdbl(0.0, 0.0);
  const cdbl z2 = std::isfinite(r2.psi.log_abs)
                      ? (static_cast<double>(cfg_.parity) * std::exp(cdbl(r2.psi.log_abs - m, r2.psi.sign_or_phase)))
                      : cdbl(0.0, 0.0);
  const cdbl Z = z1 + z2;
  const double mag = std::abs(Z);
  if (!(mag > 0.0)) {
    out.psi.sign_or_phase = 0.0;
    out.psi.log_abs = -std::numeric_limits<double>::infinity();
    return out;
  }

  const cdbl w1 = z1 / Z;
  const cdbl w2 = z2 / Z;
  cdbl* g_tot = arena.alloc<cdbl>(D);
  for (std::size_t d = 0; d < D; ++d) {
    g_tot[d] = w1 * cdbl(g1_r[d], g1_i[d]) + w2 * cdbl(g2_r[d], g2_i[d]);
    if (grad_log_abs_out != nullptr)
      grad_log_abs_out[d] = g_tot[d].real();
    if (grad_phase_out != nullptr)
      grad_phase_out[d] = g_tot[d].imag();
  }

  cdbl diff1_sq(0.0, 0.0), diff2_sq(0.0, 0.0);
  for (std::size_t d = 0; d < D; ++d) {
    const cdbl df1 = cdbl(g1_r[d], g1_i[d]) - g_tot[d];
    const cdbl df2 = cdbl(g2_r[d], g2_i[d]) - g_tot[d];
    diff1_sq += df1 * df1;
    diff2_sq += df2 * df2;
  }
  const cdbl lap_tot =
      w1 * (cdbl(r1.lap_log_abs, r1.lap_phase) + diff1_sq) + w2 * (cdbl(r2.lap_log_abs, r2.lap_phase) + diff2_sq);

  out.psi.sign_or_phase = std::arg(Z);
  out.psi.log_abs = m + std::log(mag);
  out.lap_log_abs = lap_tot.real();
  out.lap_phase = lap_tot.imag();
  return out;
}

namespace {

/// Adapter accumulating `G_grp` repeated geometries of a single walker into `KfacBlockAccumulator`
/// so `A` and `G` are averaged over all `G_grp * M_rep` token instances (`has_bias` safe!).
class GroupStackedKfacSink final : public KfacBlockAccumulator {
 public:
  GroupStackedKfacSink(KfacBlockAccumulator* inner, const std::vector<ParamBlockMeta>& blocks, std::size_t num_geoms)
      : inner_(inner), num_geoms_(num_geoms), entries_(blocks.size()) {}

  void set_geom_idx(std::size_t g) noexcept { cur_g_ = g; }

  void accumulate_dense(std::size_t block_idx,
                        core::ConstMatrixView X,
                        bool has_bias,
                        core::ConstMatrixView dY_re,
                        core::ConstMatrixView dY_im) override {
    if (inner_ == nullptr || block_idx >= entries_.size())
      return;
    if (num_geoms_ == 1) {
      inner_->accumulate_dense(block_idx, X, has_bias, dY_re, dY_im);
      return;
    }
    Entry& e = entries_[block_idx];
    const std::size_t M = X.rows();
    const std::size_t din = X.cols();
    const std::size_t dout = dY_re.cols();
    const bool cplx = !dY_im.empty();
    if (!e.allocated) {
      e.allocated = true;
      e.has_bias = has_bias;
      e.cplx = cplx;
      e.X_all.resize({num_geoms_ * M, din}, true);
      e.dY_re_all.resize({num_geoms_ * M, dout}, true);
      if (cplx)
        e.dY_im_all.resize({num_geoms_ * M, dout}, true);
    }
    const std::size_t r0 = cur_g_ * M;
    for (std::size_t r = 0; r < M; ++r) {
      std::memcpy(e.X_all.matrix_view().row_ptr(r0 + r), X.row_ptr(r), din * sizeof(double));
      std::memcpy(e.dY_re_all.matrix_view().row_ptr(r0 + r), dY_re.row_ptr(r), dout * sizeof(double));
      if (cplx) {
        std::memcpy(e.dY_im_all.matrix_view().row_ptr(r0 + r), dY_im.row_ptr(r), dout * sizeof(double));
      }
    }
  }

  void accumulate_diagonal(std::size_t block_idx,
                           const double* dparam_re,
                           const double* dparam_im,
                           std::size_t n) override {
    if (inner_ == nullptr)
      return;
    inner_->accumulate_diagonal(block_idx, dparam_re, dparam_im, n);
  }

  void flush_dense() {
    if (inner_ == nullptr || num_geoms_ <= 1)
      return;
    for (std::size_t bi = 0; bi < entries_.size(); ++bi) {
      Entry& e = entries_[bi];
      if (!e.allocated)
        continue;
      inner_->accumulate_dense(bi, e.X_all.matrix_view(), e.has_bias, e.dY_re_all.matrix_view(),
                               e.cplx ? core::ConstMatrixView(e.dY_im_all.matrix_view()) : core::ConstMatrixView{});
    }
  }

 private:
  struct Entry {
    bool allocated = false;
    bool has_bias = false;
    bool cplx = false;
    core::Tensor<double> X_all;
    core::Tensor<double> dY_re_all;
    core::Tensor<double> dY_im_all;
  };

  KfacBlockAccumulator* inner_ = nullptr;
  std::size_t num_geoms_ = 1;
  std::size_t cur_g_ = 0;
  std::vector<Entry> entries_;
};

}  // namespace

PsiVal SpinorWavefunction::eval_unprojected_parity_branch_vjp(core::ConstMatrixView R_ne3,
                                                              const double* spins,
                                                              double branch_weight_re,
                                                              double branch_weight_im,
                                                              bool need_vjp,
                                                              double* dtheta_re,
                                                              double* dtheta_im,
                                                              KfacBlockAccumulator* kfac_acc,
                                                              core::Arena& arena) const {
  core::ArenaScope scope(arena);
  const std::size_t ne = sys_.num_electrons();
  const std::size_t Kb = cfg_.determinants;
  const std::size_t G = group_elems_.size();
  const std::size_t Keff = G * Kb;
  const std::size_t kb_plane = Kb * ne * ne;
  const std::size_t keff_plane = Keff * ne * ne;

  double* comp = arena.alloc<double>(4 * keff_plane);
  core::MatrixView<double> R_g = core::make_arena_matrix<double>(arena, ne, 3, false);
  double* comp_g = arena.alloc<double>(4 * kb_plane);

  for (std::size_t g = 0; g < G; ++g) {
    const SpinorGroupElement& ge = group_elems_[g];
    if (G == 1) {
      eval_single_geom_components_primal(R_ne3, eff_spin_in_backbone_ ? spins : nullptr, comp, arena);
    } else {
      rotate_coords_group(R_ne3, ge, cfg_.symmetry_center, R_g);
      eval_single_geom_components_primal(R_g, eff_spin_in_backbone_ ? spins : nullptr, comp_g, arena);
      const std::size_t dst_off = g * kb_plane;
      for (std::size_t idx = 0; idx < kb_plane; ++idx) {
        const cdbl ug(comp_g[0 * kb_plane + idx], comp_g[1 * kb_plane + idx]);
        const cdbl dg(comp_g[2 * kb_plane + idx], comp_g[3 * kb_plane + idx]);
        const cdbl u_new = ge.u00 * ug + ge.u01 * dg;
        const cdbl d_new = ge.u10 * ug + ge.u11 * dg;
        comp[0 * keff_plane + dst_off + idx] = u_new.real();
        comp[1 * keff_plane + dst_off + idx] = u_new.imag();
        comp[2 * keff_plane + dst_off + idx] = d_new.real();
        comp[3 * keff_plane + dst_off + idx] = d_new.imag();
      }
    }
  }

  cdbl* mats = arena.alloc<cdbl>(Keff * ne * ne);
  assemble_slater_matrices(comp, Keff, ne, spins, continuous_spin_, mats);

  cdbl* phases = arena.alloc<cdbl>(Keff);
  double* logdets = arena.alloc<double>(Keff);
  bool* sing = arena.alloc<bool>(Keff);
  cdbl* A_invs = need_vjp ? arena.alloc<cdbl>(Keff * ne * ne) : nullptr;
  double max_ld = -std::numeric_limits<double>::infinity();

  for (std::size_t k = 0; k < Keff; ++k) {
    const auto sd =
        complex_slogdet_and_inv_local(mats + k * ne * ne, ne, need_vjp ? (A_invs + k * ne * ne) : nullptr, arena);
    phases[k] = sd.phase;
    logdets[k] = sd.logabsdet;
    sing[k] = sd.singular;
    if (!sd.singular && sd.logabsdet > max_ld)
      max_ld = sd.logabsdet;
  }

  const double j_val = eval_spinor_jastrow(R_ne3, spins, nullptr, nullptr, nullptr, arena);
  const double s_val = eval_spinor_singularity(R_ne3, nullptr, nullptr, nullptr);

  PsiVal out_psi{0.0, -std::numeric_limits<double>::infinity(), true};
  if (std::isfinite(max_ld)) {
    cdbl Z(0.0, 0.0);
    for (std::size_t k = 0; k < Keff; ++k) {
      if (!sing[k])
        Z += phases[k] * std::exp(logdets[k] - max_ld);
    }
    const double mag_Z = std::abs(Z);
    if (mag_Z > 0.0) {
      out_psi.sign_or_phase = std::arg(Z);
      out_psi.log_abs = std::log(mag_Z) + max_ld + j_val + s_val;
    }
  }
  if (!need_vjp)
    return out_psi;

  const std::size_t P = theta_.size();
  double* dp_loc_re = arena.alloc_zero<double>(P);
  double* dp_loc_im = arena.alloc_zero<double>(P);

  // Jastrow VJP (`J` is real: `d(ln|Psi|)/dJ = +1`, `d(phase)/dJ = 0`):
  if (jas_meta_.kind != JastrowKind::kNone && ne > 1) {
    if (jas_meta_.kind == JastrowKind::kSpatialEE) {
      JastrowSpec js;
      js.kind = JastrowKind::kSpatialEE;
      js.nelec = ne;
      js.spatial_cusp = jas_meta_.spatial_cusp;
      js.off_ee_iso = jas_meta_.off_ee_iso;
      js.block_idx_ee_iso = jas_meta_.blk_ee_iso;
      const RawCoordFeatures raw = construct_raw_coord_features(R_ne3, atoms_tensor_.matrix_view(), arena);
      eval_jastrow_vjp(js, theta_.data(), raw, 1.0, dp_loc_re, nullptr);
      if (kfac_acc != nullptr) {
        const double diso_r = dp_loc_re[jas_meta_.off_ee_iso];
        const double diso_i = 0.0;
        kfac_acc->accumulate_diagonal(jas_meta_.blk_ee_iso, &diso_r, &diso_i, 1);
      }
    } else {
      const double raw_par = theta_[jas_meta_.off_ee_par];
      const double raw_anti = theta_[jas_meta_.off_ee_anti];
      const double sgn_par = (raw_par >= 0.0) ? 1.0 : -1.0;
      const double sgn_anti = (raw_anti >= 0.0) ? 1.0 : -1.0;
      const double a_par = std::abs(raw_par);
      const double a_anti = std::abs(raw_anti);
      double dj_dpar = 0.0;
      double dj_danti = 0.0;
      for (std::size_t i = 0; i < ne; ++i) {
        for (std::size_t j = i + 1; j < ne; ++j) {
          const double dx = R_ne3(i, 0) - R_ne3(j, 0);
          const double dy = R_ne3(i, 1) - R_ne3(j, 1);
          const double dz = R_ne3(i, 2) - R_ne3(j, 2);
          const double r = std::sqrt(dx * dx + dy * dy + dz * dz);
          const double sp = spins[i] * spins[j];
          const double w_par = 0.5 * (1.0 + sp);
          const double w_anti = 0.5 * (1.0 - sp);
          const double sp_sum = a_par + r;
          const double sa_sum = a_anti + r;
          dj_dpar += w_par * (-0.25 * a_par * (a_par + 2.0 * r) / (sp_sum * sp_sum)) * sgn_par;
          dj_danti += w_anti * (-0.5 * a_anti * (a_anti + 2.0 * r) / (sa_sum * sa_sum)) * sgn_anti;
        }
      }
      dp_loc_re[jas_meta_.off_ee_par] += dj_dpar;
      dp_loc_re[jas_meta_.off_ee_anti] += dj_danti;
      if (kfac_acc != nullptr) {
        const double z_im = 0.0;
        kfac_acc->accumulate_diagonal(jas_meta_.blk_ee_anti, &dj_danti, &z_im, 1);
        kfac_acc->accumulate_diagonal(jas_meta_.blk_ee_par, &dj_dpar, &z_im, 1);
      }
    }
  }

  // Determinant Wirtinger cotangents -> `cot_re [4, Keff, ne, ne]` and `cot_im [4, Keff, ne, ne]`:
  double* cot_re = arena.alloc_zero<double>(4 * keff_plane);
  double* cot_im = arena.alloc_zero<double>(4 * keff_plane);

  if (std::isfinite(out_psi.log_abs) && std::isfinite(max_ld)) {
    cdbl Z(0.0, 0.0);
    cdbl* c_vec = arena.alloc<cdbl>(Keff);
    for (std::size_t k = 0; k < Keff; ++k) {
      c_vec[k] = sing[k] ? cdbl(0.0, 0.0) : (phases[k] * std::exp(logdets[k] - max_ld));
      Z += c_vec[k];
    }
    if (std::abs(Z) > 0.0) {
      for (std::size_t k = 0; k < Keff; ++k) {
        if (sing[k])
          continue;
        const cdbl ak = c_vec[k] / Z;
        const cdbl* Ainv = A_invs + k * ne * ne;
        for (std::size_t i = 0; i < ne; ++i) {
          const cdbl cup =
              continuous_spin_ ? cdbl(std::cos(spins[i]), std::sin(spins[i])) : cdbl(0.5 * (1.0 + spins[i]), 0.0);
          const cdbl cdn =
              continuous_spin_ ? cdbl(std::cos(spins[i]), -std::sin(spins[i])) : cdbl(0.5 * (1.0 - spins[i]), 0.0);
          const std::size_t base = (k * ne + i) * ne;
          for (std::size_t j = 0; j < ne; ++j) {
            const cdbl w_grad = ak * Ainv[j * ne + i];
            const cdbl wu = w_grad * cup;
            const cdbl wd = w_grad * cdn;
            cot_re[0 * keff_plane + base + j] = +wu.real();
            cot_re[1 * keff_plane + base + j] = -wu.imag();
            cot_re[2 * keff_plane + base + j] = +wd.real();
            cot_re[3 * keff_plane + base + j] = -wd.imag();

            cot_im[0 * keff_plane + base + j] = +wu.imag();
            cot_im[1 * keff_plane + base + j] = +wu.real();
            cot_im[2 * keff_plane + base + j] = +wd.imag();
            cot_im[3 * keff_plane + base + j] = +wd.real();
          }
        }
      }
    }
  }

  // Backprop across `G` group elements:
  if (G == 1) {
    eval_single_geom_components_vjp(R_ne3, eff_spin_in_backbone_ ? spins : nullptr, cot_re, cot_im, true, dp_loc_re,
                                    dp_loc_im, kfac_acc, 1.0, arena);
  } else {
    GroupStackedKfacSink grp_sink(kfac_acc, blocks_, G);
    double* cot_g_re = arena.alloc<double>(4 * kb_plane);
    double* cot_g_im = arena.alloc<double>(4 * kb_plane);

    auto pull_group = [&](const SpinorGroupElement& ge, std::size_t g_idx, const double* src_4keff, double* dst_4kb) {
      const std::size_t src_off = g_idx * kb_plane;
      const cdbl u00c = std::conj(ge.u00);
      const cdbl u01c = std::conj(ge.u01);
      const cdbl u10c = std::conj(ge.u10);
      const cdbl u11c = std::conj(ge.u11);
      for (std::size_t idx = 0; idx < kb_plane; ++idx) {
        const cdbl gu(src_4keff[0 * keff_plane + src_off + idx], src_4keff[1 * keff_plane + src_off + idx]);
        const cdbl gd(src_4keff[2 * keff_plane + src_off + idx], src_4keff[3 * keff_plane + src_off + idx]);
        const cdbl gu_in = u00c * gu + u10c * gd;
        const cdbl gd_in = u01c * gu + u11c * gd;
        dst_4kb[0 * kb_plane + idx] = gu_in.real();
        dst_4kb[1 * kb_plane + idx] = gu_in.imag();
        dst_4kb[2 * kb_plane + idx] = gd_in.real();
        dst_4kb[3 * kb_plane + idx] = gd_in.imag();
      }
    };

    for (std::size_t g = 0; g < G; ++g) {
      const SpinorGroupElement& ge = group_elems_[g];
      rotate_coords_group(R_ne3, ge, cfg_.symmetry_center, R_g);
      pull_group(ge, g, cot_re, cot_g_re);
      pull_group(ge, g, cot_im, cot_g_im);
      grp_sink.set_geom_idx(g);
      // Pass `kfac_scale = 2.0` (!= 1.0) so per-geom diagonal KFAC is deferred until `dp_loc` is summed!
      eval_single_geom_components_vjp(R_g, eff_spin_in_backbone_ ? spins : nullptr, cot_g_re, cot_g_im, true, dp_loc_re,
                                      dp_loc_im, (kfac_acc != nullptr) ? &grp_sink : nullptr, 2.0, arena);
    }

    if (kfac_acc != nullptr) {
      grp_sink.flush_dense();
      const std::size_t na = sys_.num_atoms();
      const std::size_t n_orb = env_meta_.n_orb;
      if (na > 0) {
        kfac_acc->accumulate_diagonal(env_meta_.blk_pi, dp_loc_re + env_meta_.off_pi, dp_loc_im + env_meta_.off_pi,
                                      na * n_orb);
        kfac_acc->accumulate_diagonal(env_meta_.blk_sigma, dp_loc_re + env_meta_.off_sigma,
                                      dp_loc_im + env_meta_.off_sigma, na * n_orb);
      }
      if (is_psiformer_ && cfg_.norm_type != SpinorNormKind::kNone) {
        const std::size_t d_attn = d_orb_in_;
        auto acc_nm = [&](const NormMeta& nm) {
          if (nm.has_offset) {
            kfac_acc->accumulate_diagonal(nm.blk_offset, dp_loc_re + nm.off_offset, dp_loc_im + nm.off_offset, d_attn);
          }
          kfac_acc->accumulate_diagonal(nm.blk_scale, dp_loc_re + nm.off_scale, dp_loc_im + nm.off_scale, d_attn);
        };
        if (cfg_.final_norm)
          acc_nm(final_norm_meta_);
        for (std::size_t l = 0; l < cfg_.num_layers; ++l) {
          acc_nm(norm_metas_[l].first);
          acc_nm(norm_metas_[l].second);
        }
      }
    }
  }

  // Accumulate complex branch weight `(branch_weight_re + i * branch_weight_im) * (dp_loc_re + i * dp_loc_im)`:
  if (dtheta_re != nullptr) {
    for (std::size_t p = 0; p < P; ++p) {
      dtheta_re[p] += branch_weight_re * dp_loc_re[p] - branch_weight_im * dp_loc_im[p];
    }
  }
  if (dtheta_im != nullptr) {
    for (std::size_t p = 0; p < P; ++p) {
      dtheta_im[p] += branch_weight_re * dp_loc_im[p] + branch_weight_im * dp_loc_re[p];
    }
  }
  return out_psi;
}

PsiVal SpinorWavefunction::eval_param_grad_with_spins(core::ConstMatrixView R,
                                                      const double* spins,
                                                      double* dtheta_log_abs_out,
                                                      double* dtheta_phase_out,
                                                      core::Arena& arena,
                                                      KfacBlockAccumulator* kfac_acc) const {
  core::ArenaScope scope(arena);
  const std::size_t ne = sys_.num_electrons();
  const std::size_t P = theta_.size();
  assert(R.size() == 3 * ne);
  core::ConstMatrixView R_ne3(R.data(), ne, 3);

  if (dtheta_log_abs_out != nullptr)
    std::memset(dtheta_log_abs_out, 0, P * sizeof(double));
  if (dtheta_phase_out != nullptr)
    std::memset(dtheta_phase_out, 0, P * sizeof(double));

  if (cfg_.parity == 0) {
    return eval_unprojected_parity_branch_vjp(
        R_ne3, spins, 1.0, 0.0, (dtheta_log_abs_out != nullptr || dtheta_phase_out != nullptr || kfac_acc != nullptr),
        dtheta_log_abs_out, dtheta_phase_out, kfac_acc, arena);
  }

  core::MatrixView<double> R_inv = core::make_arena_matrix<double>(arena, ne, 3, false);
  for (std::size_t i = 0; i < ne; ++i) {
    for (int c = 0; c < 3; ++c) {
      R_inv(i, c) = 2.0 * cfg_.symmetry_center[static_cast<std::size_t>(c)] - R_ne3(i, c);
    }
  }

  const PsiVal pv1 =
      eval_unprojected_parity_branch_vjp(R_ne3, spins, 0.0, 0.0, false, nullptr, nullptr, nullptr, arena);
  const PsiVal pv2 =
      eval_unprojected_parity_branch_vjp(R_inv, spins, 0.0, 0.0, false, nullptr, nullptr, nullptr, arena);

  const double m = std::max(pv1.log_abs, pv2.log_abs);
  if (!std::isfinite(m))
    return PsiVal{0.0, -std::numeric_limits<double>::infinity(), true};

  const cdbl z1 = std::isfinite(pv1.log_abs) ? std::exp(cdbl(pv1.log_abs - m, pv1.sign_or_phase)) : cdbl(0.0, 0.0);
  const cdbl z2 = std::isfinite(pv2.log_abs)
                      ? (static_cast<double>(cfg_.parity) * std::exp(cdbl(pv2.log_abs - m, pv2.sign_or_phase)))
                      : cdbl(0.0, 0.0);
  const cdbl Z = z1 + z2;
  const double mag = std::abs(Z);
  if (!(mag > 0.0))
    return PsiVal{0.0, -std::numeric_limits<double>::infinity(), true};

  const cdbl w1 = z1 / Z;
  const cdbl w2 = z2 / Z;
  if (dtheta_log_abs_out != nullptr || dtheta_phase_out != nullptr || kfac_acc != nullptr) {
    eval_unprojected_parity_branch_vjp(R_ne3, spins, w1.real(), w1.imag(), true, dtheta_log_abs_out, dtheta_phase_out,
                                       kfac_acc, arena);
    eval_unprojected_parity_branch_vjp(R_inv, spins, w2.real(), w2.imag(), true, dtheta_log_abs_out, dtheta_phase_out,
                                       nullptr, arena);
  }
  return PsiVal{std::arg(Z), m + std::log(mag), true};
}

PsiVal SpinorWavefunction::eval_log_psi(core::ConstMatrixView R, core::Arena& arena) const {
  return eval_log_psi_with_spins(R, spins_.data(), arena);
}

JetEvalResult SpinorWavefunction::eval_jet(core::ConstMatrixView R,
                                           double* grad_log_abs_out,
                                           double* grad_phase_out,
                                           core::Arena& arena,
                                           const double* metric_chol_LT) const {
  return eval_jet_with_spins(R, spins_.data(), grad_log_abs_out, grad_phase_out, arena, metric_chol_LT);
}

PsiVal SpinorWavefunction::eval_param_grad(core::ConstMatrixView R,
                                           double* dtheta_log_abs_out,
                                           double* dtheta_phase_out,
                                           core::Arena& arena,
                                           KfacBlockAccumulator* kfac_acc) const {
  return eval_param_grad_with_spins(R, spins_.data(), dtheta_log_abs_out, dtheta_phase_out, arena, kfac_acc);
}

// =============================================================================
// Complex 2c-GHF Orbital-MSE Pretraining Loss + VJP
// =============================================================================

double SpinorWavefunction::eval_ghf_orbitals_mse_vjp(core::ConstMatrixView R,
                                                     const double* spins,
                                                     const double* target_ghf_re_n_x_n,
                                                     const double* target_ghf_im_n_x_n,
                                                     double* dtheta_acc,
                                                     core::Arena& arena) const {
  core::ArenaScope scope(arena);
  const std::size_t ne = sys_.num_electrons();
  const std::size_t Kb = cfg_.determinants;
  const std::size_t G = group_elems_.size();
  const std::size_t Keff = G * Kb;
  const std::size_t kb_plane = Kb * ne * ne;
  const std::size_t keff_plane = Keff * ne * ne;
  assert(R.size() == 3 * ne);
  core::ConstMatrixView R_ne3(R.data(), ne, 3);

  double* comp = arena.alloc<double>(4 * keff_plane);
  core::MatrixView<double> R_g = core::make_arena_matrix<double>(arena, ne, 3, false);
  double* comp_g = arena.alloc<double>(4 * kb_plane);

  for (std::size_t g = 0; g < G; ++g) {
    const SpinorGroupElement& ge = group_elems_[g];
    if (G == 1) {
      eval_single_geom_components_primal(R_ne3, eff_spin_in_backbone_ ? spins : nullptr, comp, arena);
    } else {
      rotate_coords_group(R_ne3, ge, cfg_.symmetry_center, R_g);
      eval_single_geom_components_primal(R_g, eff_spin_in_backbone_ ? spins : nullptr, comp_g, arena);
      const std::size_t dst_off = g * kb_plane;
      for (std::size_t idx = 0; idx < kb_plane; ++idx) {
        const cdbl ug(comp_g[0 * kb_plane + idx], comp_g[1 * kb_plane + idx]);
        const cdbl dg(comp_g[2 * kb_plane + idx], comp_g[3 * kb_plane + idx]);
        const cdbl u_new = ge.u00 * ug + ge.u01 * dg;
        const cdbl d_new = ge.u10 * ug + ge.u11 * dg;
        comp[0 * keff_plane + dst_off + idx] = u_new.real();
        comp[1 * keff_plane + dst_off + idx] = u_new.imag();
        comp[2 * keff_plane + dst_off + idx] = d_new.real();
        comp[3 * keff_plane + dst_off + idx] = d_new.imag();
      }
    }
  }

  cdbl* mats_unscaled = arena.alloc<cdbl>(keff_plane);
  assemble_slater_matrices(comp, Keff, ne, spins, continuous_spin_, mats_unscaled);

  const double j_val = eval_spinor_jastrow(R_ne3, spins, nullptr, nullptr, nullptr, arena);
  const double j_scale = (jas_meta_.kind != JastrowKind::kNone) ? std::exp(j_val / static_cast<double>(ne)) : 1.0;

  const double inv_elem = 1.0 / static_cast<double>(keff_plane);
  double loss = 0.0;
  double dot_cot_orb = 0.0;

  double* cot_comp = (dtheta_acc != nullptr) ? arena.alloc_zero<double>(4 * keff_plane) : nullptr;
  for (std::size_t k = 0; k < Keff; ++k) {
    for (std::size_t i = 0; i < ne; ++i) {
      const cdbl cup =
          continuous_spin_ ? cdbl(std::cos(spins[i]), std::sin(spins[i])) : cdbl(0.5 * (1.0 + spins[i]), 0.0);
      const cdbl cdn =
          continuous_spin_ ? cdbl(std::cos(spins[i]), -std::sin(spins[i])) : cdbl(0.5 * (1.0 - spins[i]), 0.0);
      const cdbl cup_conj = std::conj(cup);
      const cdbl cdn_conj = std::conj(cdn);
      const std::size_t base = (k * ne + i) * ne;

      for (std::size_t j = 0; j < ne; ++j) {
        const cdbl orb_nn = mats_unscaled[base + j] * j_scale;
        const double dr = orb_nn.real() - target_ghf_re_n_x_n[i * ne + j];
        const double di = orb_nn.imag() - target_ghf_im_n_x_n[i * ne + j];
        loss += (dr * dr + di * di) * inv_elem;

        if (cot_comp != nullptr) {
          const double cr = 2.0 * dr * inv_elem;
          const double ci = 2.0 * di * inv_elem;
          dot_cot_orb += cr * orb_nn.real() + ci * orb_nn.imag();

          // `orb_nn = j_scale * (cup * u + cdn * d)`:
          // Wirtinger conjugate cotangent `Gamma_A = j_scale * (cr + i * ci)`:
          const cdbl gamma_A(j_scale * cr, j_scale * ci);
          const cdbl gamma_u = cup_conj * gamma_A;
          const cdbl gamma_d = cdn_conj * gamma_A;
          cot_comp[0 * keff_plane + base + j] = gamma_u.real();
          cot_comp[1 * keff_plane + base + j] = gamma_u.imag();
          cot_comp[2 * keff_plane + base + j] = gamma_d.real();
          cot_comp[3 * keff_plane + base + j] = gamma_d.imag();
        }
      }
    }
  }

  if (dtheta_acc == nullptr)
    return loss;

  // Jastrow MSE gradient (`dL / dJ = dot_cot_orb / ne`):
  if (jas_meta_.kind != JastrowKind::kNone && ne > 1) {
    const double dL_dJ = dot_cot_orb / static_cast<double>(ne);
    if (jas_meta_.kind == JastrowKind::kSpatialEE) {
      JastrowSpec js;
      js.kind = JastrowKind::kSpatialEE;
      js.nelec = ne;
      js.spatial_cusp = jas_meta_.spatial_cusp;
      js.off_ee_iso = jas_meta_.off_ee_iso;
      js.block_idx_ee_iso = jas_meta_.blk_ee_iso;
      const RawCoordFeatures raw = construct_raw_coord_features(R_ne3, atoms_tensor_.matrix_view(), arena);
      eval_jastrow_vjp(js, theta_.data(), raw, dL_dJ, dtheta_acc, nullptr);
    } else {
      const double raw_par = theta_[jas_meta_.off_ee_par];
      const double raw_anti = theta_[jas_meta_.off_ee_anti];
      const double sgn_par = (raw_par >= 0.0) ? 1.0 : -1.0;
      const double sgn_anti = (raw_anti >= 0.0) ? 1.0 : -1.0;
      const double a_par = std::abs(raw_par);
      const double a_anti = std::abs(raw_anti);
      double dj_dpar = 0.0, dj_danti = 0.0;
      for (std::size_t i = 0; i < ne; ++i) {
        for (std::size_t j = i + 1; j < ne; ++j) {
          const double dx = R_ne3(i, 0) - R_ne3(j, 0);
          const double dy = R_ne3(i, 1) - R_ne3(j, 1);
          const double dz = R_ne3(i, 2) - R_ne3(j, 2);
          const double r = std::sqrt(dx * dx + dy * dy + dz * dz);
          const double sp = spins[i] * spins[j];
          const double w_par = 0.5 * (1.0 + sp);
          const double w_anti = 0.5 * (1.0 - sp);
          const double sp_sum = a_par + r;
          const double sa_sum = a_anti + r;
          dj_dpar += w_par * (-0.25 * a_par * (a_par + 2.0 * r) / (sp_sum * sp_sum)) * sgn_par;
          dj_danti += w_anti * (-0.5 * a_anti * (a_anti + 2.0 * r) / (sa_sum * sa_sum)) * sgn_anti;
        }
      }
      dtheta_acc[jas_meta_.off_ee_par] += dL_dJ * dj_dpar;
      dtheta_acc[jas_meta_.off_ee_anti] += dL_dJ * dj_danti;
    }
  }

  if (G == 1) {
    eval_single_geom_components_vjp(R_ne3, eff_spin_in_backbone_ ? spins : nullptr, cot_comp, nullptr, false,
                                    dtheta_acc, nullptr, nullptr, 0.0, arena);
  } else {
    double* cot_g = arena.alloc<double>(4 * kb_plane);
    for (std::size_t g = 0; g < G; ++g) {
      const SpinorGroupElement& ge = group_elems_[g];
      rotate_coords_group(R_ne3, ge, cfg_.symmetry_center, R_g);
      const std::size_t src_off = g * kb_plane;
      const cdbl u00c = std::conj(ge.u00);
      const cdbl u01c = std::conj(ge.u01);
      const cdbl u10c = std::conj(ge.u10);
      const cdbl u11c = std::conj(ge.u11);
      for (std::size_t idx = 0; idx < kb_plane; ++idx) {
        const cdbl gu(cot_comp[0 * keff_plane + src_off + idx], cot_comp[1 * keff_plane + src_off + idx]);
        const cdbl gd(cot_comp[2 * keff_plane + src_off + idx], cot_comp[3 * keff_plane + src_off + idx]);
        const cdbl gu_in = u00c * gu + u10c * gd;
        const cdbl gd_in = u01c * gu + u11c * gd;
        cot_g[0 * kb_plane + idx] = gu_in.real();
        cot_g[1 * kb_plane + idx] = gu_in.imag();
        cot_g[2 * kb_plane + idx] = gd_in.real();
        cot_g[3 * kb_plane + idx] = gd_in.imag();
      }
      eval_single_geom_components_vjp(R_g, eff_spin_in_backbone_ ? spins : nullptr, cot_g, nullptr, false, dtheta_acc,
                                      nullptr, nullptr, 0.0, arena);
    }
  }
  return loss;
}

// =============================================================================
// CPU Spinor MCMC Samplers: `2 x 2` Woodbury Spin Moves & `2^N` Marginalization
// =============================================================================

namespace {

void compute_harmonic_means(core::ConstMatrixView R_ne3, core::ConstMatrixView atoms_na3, double* hmean_out) noexcept {
  const std::size_t ne = R_ne3.rows();
  const std::size_t na = atoms_na3.rows();
  if (na == 0) {
    std::fill(hmean_out, hmean_out + ne, 1.0);
    return;
  }
  for (std::size_t i = 0; i < ne; ++i) {
    double sum_inv_r = 0.0;
    for (std::size_t a = 0; a < na; ++a) {
      const double dx = R_ne3(i, 0) - atoms_na3(a, 0);
      const double dy = R_ne3(i, 1) - atoms_na3(a, 1);
      const double dz = R_ne3(i, 2) - atoms_na3(a, 2);
      const double r = std::max(std::sqrt(dx * dx + dy * dy + dz * dz), 1e-30);
      sum_inv_r += 1.0 / r;
    }
    hmean_out[i] = static_cast<double>(na) / sum_inv_r;
  }
}

double log_prob_diag_gaussian(core::ConstMatrixView x,
                              core::ConstMatrixView mu,
                              double stddev,
                              const double* hmean) noexcept {
  const std::size_t ne = x.rows();
  double numer = 0.0;
  double denom = 0.0;
  for (std::size_t i = 0; i < ne; ++i) {
    const double sig = std::max(stddev * hmean[i], 1e-30);
    const double inv_s2 = 1.0 / (sig * sig);
    const double dx = x(i, 0) - mu(i, 0);
    const double dy = x(i, 1) - mu(i, 1);
    const double dz = x(i, 2) - mu(i, 2);
    numer += -0.5 * (dx * dx + dy * dy + dz * dz) * inv_s2;
    denom += 3.0 * std::log(sig);
  }
  return numer - denom;
}

double combine_signed_logdets_local(const cdbl* phases,
                                    const double* logdets,
                                    const bool* sing,
                                    std::size_t K_eff) noexcept {
  double max_ld = -std::numeric_limits<double>::infinity();
  for (std::size_t k = 0; k < K_eff; ++k) {
    if (!sing[k] && logdets[k] > max_ld)
      max_ld = logdets[k];
  }
  if (!std::isfinite(max_ld))
    return -std::numeric_limits<double>::infinity();
  cdbl tot(0.0, 0.0);
  for (std::size_t k = 0; k < K_eff; ++k) {
    if (!sing[k])
      tot += phases[k] * std::exp(logdets[k] - max_ld);
  }
  const double mag = std::abs(tot);
  return (mag > 0.0) ? (std::log(mag) + max_ld) : -std::numeric_limits<double>::infinity();
}

}  // namespace

SpinorMcmcStats run_spinor_mcmc_batch(const SpinorCapableWavefunction& wf,
                                      core::MatrixView<double> walkers_b_x_d,
                                      core::MatrixView<double> spins_b_x_ne,
                                      const SpinorMcmcConfig& cfg,
                                      std::uint64_t base_seed,
                                      std::uint64_t step_idx,
                                      core::ThreadArenaPool& pool,
                                      int num_threads) {
  const std::size_t B = walkers_b_x_d.rows();
  const SystemSpec& sys = wf.system();
  const std::size_t ne = sys.num_electrons();
  const std::size_t D = 3 * ne;
  if (B == 0 || cfg.steps <= 0)
    return SpinorMcmcStats{};
  assert(walkers_b_x_d.cols() == D && spins_b_x_ne.rows() == B && spins_b_x_ne.cols() == ne);

  if (cfg.marginalize_spins && cfg.marginal_spin_max_electrons > kMaxMarginalSpinElectrons) {
    throw std::invalid_argument(
        "run_spinor_mcmc_batch: marginal_spin_max_electrons exceeds kMaxMarginalSpinElectrons (20)");
  }

  const core::Tensor<double> atoms_t = sys.atom_coords_tensor();
  const bool scale_nuc = cfg.scale_by_nuclear_distance && (sys.num_atoms() > 0);
  const bool continuous = wf.is_continuous_spin();
  const bool has_spec = wf.has_spin_free_components();
  const std::size_t Keff = wf.effective_determinants();
  const bool do_marg = cfg.marginalize_spins && has_spec && !continuous && (ne >= 1) &&
                       (static_cast<int>(ne) <= cfg.marginal_spin_max_electrons) &&
                       (ne <= static_cast<std::size_t>(kMaxMarginalSpinElectrons));
  const int n_flips = cfg.spin_sampling ? ((cfg.spin_flips > 0) ? cfg.spin_flips : 1) : 0;

  std::vector<std::size_t> spatial_accepts(B, 0);
  std::vector<std::size_t> spin_accepts(B, 0);

  core::parallel_for_walkers(
      B, base_seed, step_idx,
      [&](std::size_t b, core::Arena& arena, core::PCG64& rng) {
        core::MatrixView<double> x_cur(walkers_b_x_d.row_ptr(b), ne, 3);
        double* sp_cur = spins_b_x_ne.row_ptr(b);

        core::MatrixView<double> x_prop = core::make_arena_matrix<double>(arena, ne, 3, false);
        double* hm1 = scale_nuc ? arena.alloc<double>(ne) : nullptr;
        double* hm2 = scale_nuc ? arena.alloc<double>(ne) : nullptr;

        if (do_marg) {
          const std::uint64_t n_cfg_u64 = (std::uint64_t{1} << ne);
          const std::size_t n_cfg = static_cast<std::size_t>(n_cfg_u64);
          const std::size_t keff_plane = Keff * ne * ne;
          double* comp_cur = arena.alloc<double>(4 * keff_plane);
          double* comp_prop = arena.alloc<double>(4 * keff_plane);
          double* lp_all_cur = arena.alloc<double>(n_cfg);
          double* lp_all_prop = arena.alloc<double>(n_cfg);
          double* s_vec = arena.alloc<double>(ne);
          cdbl* mats = arena.alloc<cdbl>(keff_plane);

          auto eval_marg = [&](core::ConstMatrixView R_in, double* comp_buf, double* lp_all_out) -> double {
            wf.eval_spinor_components_primal(R_in, comp_buf, arena);
            const double s_nuc = wf.eval_spinor_singularity(R_in, nullptr, nullptr, nullptr);
            double max_lp = -std::numeric_limits<double>::infinity();
            for (std::size_t m = 0; m < n_cfg; ++m) {
              for (std::size_t i = 0; i < ne; ++i) {
                s_vec[i] = (((m >> i) & std::size_t{1}) != 0) ? -1.0 : +1.0;
              }
              assemble_slater_matrices(comp_buf, Keff, ne, s_vec, false, mats);
              const PsiVal pv = logdet_sum_complex(mats, Keff, ne, arena);
              const double j_s = wf.eval_spinor_jastrow(R_in, s_vec, nullptr, nullptr, nullptr, arena);
              const double lp = std::isfinite(pv.log_abs) ? (2.0 * (pv.log_abs + j_s + s_nuc))
                                                          : -std::numeric_limits<double>::infinity();
              lp_all_out[m] = lp;
              if (std::isfinite(lp) && lp > max_lp)
                max_lp = lp;
            }
            if (!std::isfinite(max_lp))
              return -std::numeric_limits<double>::infinity();
            double sum_e = 0.0;
            for (std::size_t m = 0; m < n_cfg; ++m) {
              if (std::isfinite(lp_all_out[m]))
                sum_e += std::exp(lp_all_out[m] - max_lp);
            }
            return (sum_e > 0.0) ? (max_lp + std::log(sum_e)) : -std::numeric_limits<double>::infinity();
          };

          double lp_m_cur = eval_marg(x_cur, comp_cur, lp_all_cur);
          for (int st = 0; st < cfg.steps; ++st) {
            if (scale_nuc)
              compute_harmonic_means(x_cur, atoms_t.matrix_view(), hm1);
            for (std::size_t i = 0; i < ne; ++i) {
              const double sig = scale_nuc ? (cfg.move_width * hm1[i]) : cfg.move_width;
              for (int c = 0; c < 3; ++c)
                x_prop(i, c) = x_cur(i, c) + sig * rng.normal();
            }
            const double lp_m_prop = eval_marg(x_prop, comp_prop, lp_all_prop);
            double ratio = lp_m_prop - lp_m_cur;
            if (scale_nuc) {
              compute_harmonic_means(x_prop, atoms_t.matrix_view(), hm2);
              const double lq1 = log_prob_diag_gaussian(x_cur, x_prop, cfg.move_width, hm1);
              const double lq2 = log_prob_diag_gaussian(x_prop, x_cur, cfg.move_width, hm2);
              ratio = lp_m_prop + lq2 - lp_m_cur - lq1;
            }
            if (!std::isfinite(lp_m_cur)) {
              ratio = std::isfinite(lp_m_prop) ? std::numeric_limits<double>::infinity()
                                               : -std::numeric_limits<double>::infinity();
            }
            const double u = std::max(rng.uniform_01(), 1e-300);
            if (ratio > std::log(u)) {
              std::memcpy(x_cur.data(), x_prop.data(), D * sizeof(double));
              lp_m_cur = lp_m_prop;
              std::memcpy(lp_all_cur, lp_all_prop, n_cfg * sizeof(double));
              spatial_accepts[b] += 1;
            }
          }

          // Exact categorical Block-Gibbs spin sample `S ~ |Psi(R, S)|^2 / P(R)`:
          double max_lp = -std::numeric_limits<double>::infinity();
          for (std::size_t m = 0; m < n_cfg; ++m) {
            if (std::isfinite(lp_all_cur[m]) && lp_all_cur[m] > max_lp)
              max_lp = lp_all_cur[m];
          }
          std::size_t chosen = 0;
          if (std::isfinite(max_lp)) {
            double sum_w = 0.0;
            for (std::size_t m = 0; m < n_cfg; ++m) {
              sum_w += std::isfinite(lp_all_cur[m]) ? std::exp(lp_all_cur[m] - max_lp) : 0.0;
            }
            const double target = rng.uniform_01() * sum_w;
            double cdf = 0.0;
            chosen = n_cfg - 1;
            for (std::size_t m = 0; m < n_cfg; ++m) {
              cdf += std::isfinite(lp_all_cur[m]) ? std::exp(lp_all_cur[m] - max_lp) : 0.0;
              if (target <= cdf) {
                chosen = m;
                break;
              }
            }
          } else {
            chosen = static_cast<std::size_t>(rng.next_u64() % n_cfg);
          }
          for (std::size_t i = 0; i < ne; ++i) {
            sp_cur[i] = (((chosen >> i) & std::size_t{1}) != 0) ? -1.0 : +1.0;
          }
          spin_accepts[b] += 1;
          return;
        }

        if (has_spec) {
          // Fast cached `_spinor_spec` spatial RWMH + `O(K N^2)` `2 x 2` Woodbury spin moves!
          const std::size_t keff_plane = Keff * ne * ne;
          double* comp_cur = arena.alloc<double>(4 * keff_plane);
          double* comp_prop = arena.alloc<double>(4 * keff_plane);
          cdbl* mats = arena.alloc<cdbl>(keff_plane);
          double* sp_prop = arena.alloc<double>(ne);

          wf.eval_spinor_components_primal(x_cur, comp_cur, arena);
          double snuc_cur = wf.eval_spinor_singularity(x_cur, nullptr, nullptr, nullptr);
          assemble_slater_matrices(comp_cur, Keff, ne, sp_cur, continuous, mats);
          PsiVal pv_cur = logdet_sum_complex(mats, Keff, ne, arena);
          double j_cur = wf.eval_spinor_jastrow(x_cur, sp_cur, nullptr, nullptr, nullptr, arena);
          double lp_cur = std::isfinite(pv_cur.log_abs) ? (2.0 * (pv_cur.log_abs + j_cur + snuc_cur))
                                                        : -std::numeric_limits<double>::infinity();

          cdbl* phases_k = (n_flips > 2) ? arena.alloc<cdbl>(Keff) : nullptr;
          double* logdets_k = (n_flips > 2) ? arena.alloc<double>(Keff) : nullptr;
          bool* sing_k = (n_flips > 2) ? arena.alloc<bool>(Keff) : nullptr;
          cdbl* inv_a = (n_flips > 2) ? arena.alloc<cdbl>(keff_plane) : nullptr;
          cdbl* phases_new = (n_flips > 2) ? arena.alloc<cdbl>(Keff) : nullptr;
          double* logdets_new = (n_flips > 2) ? arena.alloc<double>(Keff) : nullptr;
          bool* sing_new = (n_flips > 2) ? arena.alloc<bool>(Keff) : nullptr;
          cdbl* inv_new = (n_flips > 2) ? arena.alloc<cdbl>(keff_plane) : nullptr;

          for (int st = 0; st < cfg.steps; ++st) {
            if (scale_nuc)
              compute_harmonic_means(x_cur, atoms_t.matrix_view(), hm1);
            for (std::size_t i = 0; i < ne; ++i) {
              const double sig = scale_nuc ? (cfg.move_width * hm1[i]) : cfg.move_width;
              for (int c = 0; c < 3; ++c)
                x_prop(i, c) = x_cur(i, c) + sig * rng.normal();
            }
            wf.eval_spinor_components_primal(x_prop, comp_prop, arena);
            const double snuc_prop = wf.eval_spinor_singularity(x_prop, nullptr, nullptr, nullptr);
            assemble_slater_matrices(comp_prop, Keff, ne, sp_cur, continuous, mats);
            const PsiVal pv_prop = logdet_sum_complex(mats, Keff, ne, arena);
            const double j_prop = wf.eval_spinor_jastrow(x_prop, sp_cur, nullptr, nullptr, nullptr, arena);
            const double lp_prop = std::isfinite(pv_prop.log_abs) ? (2.0 * (pv_prop.log_abs + j_prop + snuc_prop))
                                                                  : -std::numeric_limits<double>::infinity();

            double ratio = lp_prop - lp_cur;
            if (scale_nuc) {
              compute_harmonic_means(x_prop, atoms_t.matrix_view(), hm2);
              const double lq1 = log_prob_diag_gaussian(x_cur, x_prop, cfg.move_width, hm1);
              const double lq2 = log_prob_diag_gaussian(x_prop, x_cur, cfg.move_width, hm2);
              ratio = lp_prop + lq2 - lp_cur - lq1;
            }
            if (!std::isfinite(lp_cur)) {
              ratio = std::isfinite(lp_prop) ? std::numeric_limits<double>::infinity()
                                             : -std::numeric_limits<double>::infinity();
            }
            const double u_sp = std::max(rng.uniform_01(), 1e-300);
            if (ratio > std::log(u_sp)) {
              std::memcpy(x_cur.data(), x_prop.data(), D * sizeof(double));
              std::memcpy(comp_cur, comp_prop, 4 * keff_plane * sizeof(double));
              snuc_cur = snuc_prop;
              lp_cur = lp_prop;
              spatial_accepts[b] += 1;
            }

            if (n_flips <= 0)
              continue;

            if (n_flips <= 2) {
              for (int fl = 0; fl < n_flips; ++fl) {
                std::memcpy(sp_prop, sp_cur, ne * sizeof(double));
                const std::size_t idx_i = static_cast<std::size_t>(rng.next_u64() % ne);
                if (continuous) {
                  sp_prop[idx_i] = kTwoPi * rng.uniform_01();
                } else if (ne == 1 || (rng.next_u64() & 1ULL) != 0ULL) {
                  sp_prop[idx_i] = -sp_cur[idx_i];
                } else {
                  const std::size_t off = 1 + static_cast<std::size_t>(rng.next_u64() % (ne - 1));
                  const std::size_t idx_j = (idx_i + off) % ne;
                  std::swap(sp_prop[idx_i], sp_prop[idx_j]);
                }
                assemble_slater_matrices(comp_cur, Keff, ne, sp_prop, continuous, mats);
                const PsiVal pv2 = logdet_sum_complex(mats, Keff, ne, arena);
                const double j2 = wf.eval_spinor_jastrow(x_cur, sp_prop, nullptr, nullptr, nullptr, arena);
                const double lp2 = std::isfinite(pv2.log_abs) ? (2.0 * (pv2.log_abs + j2 + snuc_cur))
                                                              : -std::numeric_limits<double>::infinity();
                const double diff = std::isfinite(lp_cur)
                                        ? (lp2 - lp_cur)
                                        : (std::isfinite(lp2) ? std::numeric_limits<double>::infinity()
                                                              : -std::numeric_limits<double>::infinity());
                const double u_acc = std::max(rng.uniform_01(), 1e-300);
                const bool accept = continuous ? (std::log(u_acc) < diff)
                                               : (u_acc < (1.0 / (1.0 + std::exp(-std::clamp(diff, -500.0, 500.0)))));
                if (accept) {
                  std::memcpy(sp_cur, sp_prop, ne * sizeof(double));
                  lp_cur = lp2;
                  spin_accepts[b] += 1;
                }
              }
            } else {
              // Initialize inverse cache for `n_flips > 2` `O(K N^2)` Woodbury loop:
              assemble_slater_matrices(comp_cur, Keff, ne, sp_cur, continuous, mats);
              for (std::size_t k = 0; k < Keff; ++k) {
                const auto sd = complex_slogdet_and_inv_local(mats + k * ne * ne, ne, inv_a + k * ne * ne, arena);
                phases_k[k] = sd.phase;
                logdets_k[k] = sd.logabsdet;
                sing_k[k] = sd.singular;
              }

              const double* u_re = comp_cur + 0 * keff_plane;
              const double* u_im = comp_cur + 1 * keff_plane;
              const double* d_re = comp_cur + 2 * keff_plane;
              const double* d_im = comp_cur + 3 * keff_plane;
              cdbl* q0 = arena.alloc<cdbl>(ne);
              cdbl* q1 = arena.alloc<cdbl>(ne);

              for (int fl = 0; fl < n_flips; ++fl) {
                std::memcpy(sp_prop, sp_cur, ne * sizeof(double));
                const std::size_t idx_i = static_cast<std::size_t>(rng.next_u64() % ne);
                std::size_t idx_j = idx_i;
                bool two_row = false;
                if (continuous) {
                  sp_prop[idx_i] = kTwoPi * rng.uniform_01();
                } else if (ne == 1 || (rng.next_u64() & 1ULL) != 0ULL) {
                  sp_prop[idx_i] = -sp_cur[idx_i];
                } else {
                  const std::size_t off = 1 + static_cast<std::size_t>(rng.next_u64() % (ne - 1));
                  idx_j = (idx_i + off) % ne;
                  std::swap(sp_prop[idx_i], sp_prop[idx_j]);
                  two_row = true;
                }

                bool need_recompute = false;
                for (std::size_t k = 0; k < Keff; ++k) {
                  if (sing_k[k]) {
                    need_recompute = true;
                    break;
                  }
                  const cdbl* Ainv = inv_a + k * ne * ne;
                  cdbl* Ainv_out = inv_new + k * ne * ne;
                  if (!two_row) {
                    const cdbl co_u = continuous ? cdbl(std::cos(sp_cur[idx_i]), std::sin(sp_cur[idx_i]))
                                                 : cdbl(0.5 * (1.0 + sp_cur[idx_i]), 0.0);
                    const cdbl co_d = continuous ? cdbl(std::cos(sp_cur[idx_i]), -std::sin(sp_cur[idx_i]))
                                                 : cdbl(0.5 * (1.0 - sp_cur[idx_i]), 0.0);
                    const cdbl cn_u = continuous ? cdbl(std::cos(sp_prop[idx_i]), std::sin(sp_prop[idx_i]))
                                                 : cdbl(0.5 * (1.0 + sp_prop[idx_i]), 0.0);
                    const cdbl cn_d = continuous ? cdbl(std::cos(sp_prop[idx_i]), -std::sin(sp_prop[idx_i]))
                                                 : cdbl(0.5 * (1.0 - sp_prop[idx_i]), 0.0);
                    const std::size_t base = (k * ne + idx_i) * ne;
                    cdbl r_k(0.0, 0.0);
                    for (std::size_t m = 0; m < ne; ++m) {
                      const cdbl u_m(u_re[base + m], u_im[base + m]);
                      const cdbl d_m(d_re[base + m], d_im[base + m]);
                      const cdbl r_new_m = cn_u * u_m + cn_d * d_m;
                      r_k += r_new_m * Ainv[m * ne + idx_i];
                    }
                    const double mag_r = std::abs(r_k);
                    if (!(mag_r > 1e-10) || !std::isfinite(mag_r)) {
                      need_recompute = true;
                      break;
                    }
                    phases_new[k] = phases_k[k] * (r_k / mag_r);
                    logdets_new[k] = logdets_k[k] + std::log(mag_r);
                    sing_new[k] = false;

                    for (std::size_t l = 0; l < ne; ++l)
                      q0[l] = cdbl(0.0, 0.0);
                    for (std::size_t m = 0; m < ne; ++m) {
                      const cdbl u_m(u_re[base + m], u_im[base + m]);
                      const cdbl d_m(d_re[base + m], d_im[base + m]);
                      const cdbl dr_m = (cn_u - co_u) * u_m + (cn_d - co_d) * d_m;
                      const cdbl* a_row = Ainv + m * ne;
                      for (std::size_t l = 0; l < ne; ++l)
                        q0[l] += dr_m * a_row[l];
                    }
                    const cdbl inv_rk = cdbl(1.0, 0.0) / r_k;
                    for (std::size_t m = 0; m < ne; ++m) {
                      const cdbl c_m = Ainv[m * ne + idx_i] * inv_rk;
                      for (std::size_t l = 0; l < ne; ++l) {
                        Ainv_out[m * ne + l] = Ainv[m * ne + l] - c_m * q0[l];
                      }
                    }
                  } else {
                    const std::size_t rows[2] = {idx_i, idx_j};
                    cdbl M[2][2]{{0.0, 0.0}, {0.0, 0.0}};
                    for (std::size_t l = 0; l < ne; ++l) {
                      q0[l] = cdbl(0.0, 0.0);
                      q1[l] = cdbl(0.0, 0.0);
                    }
                    for (int r_idx = 0; r_idx < 2; ++r_idx) {
                      const std::size_t ri = rows[r_idx];
                      const double co_u = 0.5 * (1.0 + sp_cur[ri]);
                      const double co_d = 0.5 * (1.0 - sp_cur[ri]);
                      const double cn_u = 0.5 * (1.0 + sp_prop[ri]);
                      const double cn_d = 0.5 * (1.0 - sp_prop[ri]);
                      const std::size_t base = (k * ne + ri) * ne;
                      cdbl* q_dst = (r_idx == 0) ? q0 : q1;
                      for (std::size_t m = 0; m < ne; ++m) {
                        const cdbl u_m(u_re[base + m], u_im[base + m]);
                        const cdbl d_m(d_re[base + m], d_im[base + m]);
                        const cdbl rn_m = cn_u * u_m + cn_d * d_m;
                        const cdbl dr_m = (cn_u - co_u) * u_m + (cn_d - co_d) * d_m;
                        M[r_idx][0] += rn_m * Ainv[m * ne + rows[0]];
                        M[r_idx][1] += rn_m * Ainv[m * ne + rows[1]];
                        const cdbl* a_row = Ainv + m * ne;
                        for (std::size_t l = 0; l < ne; ++l)
                          q_dst[l] += dr_m * a_row[l];
                      }
                    }
                    const cdbl det_m = M[0][0] * M[1][1] - M[0][1] * M[1][0];
                    const double mag_m = std::abs(det_m);
                    if (!(mag_m > 1e-10) || !std::isfinite(mag_m)) {
                      need_recompute = true;
                      break;
                    }
                    phases_new[k] = phases_k[k] * (det_m / mag_m);
                    logdets_new[k] = logdets_k[k] + std::log(mag_m);
                    sing_new[k] = false;

                    const cdbl inv_det = cdbl(1.0, 0.0) / det_m;
                    const cdbl Minv00 = M[1][1] * inv_det;
                    const cdbl Minv01 = -M[0][1] * inv_det;
                    const cdbl Minv10 = -M[1][0] * inv_det;
                    const cdbl Minv11 = M[0][0] * inv_det;
                    for (std::size_t m = 0; m < ne; ++m) {
                      const cdbl c0 = Ainv[m * ne + rows[0]];
                      const cdbl c1 = Ainv[m * ne + rows[1]];
                      const cdbl w0 = c0 * Minv00 + c1 * Minv10;
                      const cdbl w1 = c0 * Minv01 + c1 * Minv11;
                      for (std::size_t l = 0; l < ne; ++l) {
                        Ainv_out[m * ne + l] = Ainv[m * ne + l] - (w0 * q0[l] + w1 * q1[l]);
                      }
                    }
                  }
                }

                double ld2 = 0.0;
                if (need_recompute) {
                  assemble_slater_matrices(comp_cur, Keff, ne, sp_prop, continuous, mats);
                  for (std::size_t k = 0; k < Keff; ++k) {
                    const auto sd = complex_slogdet_and_inv_local(mats + k * ne * ne, ne, inv_new + k * ne * ne, arena);
                    phases_new[k] = sd.phase;
                    logdets_new[k] = sd.logabsdet;
                    sing_new[k] = sd.singular;
                  }
                }
                ld2 = combine_signed_logdets_local(phases_new, logdets_new, sing_new, Keff);
                const double j2 = wf.eval_spinor_jastrow(x_cur, sp_prop, nullptr, nullptr, nullptr, arena);
                const double lp2 =
                    std::isfinite(ld2) ? (2.0 * (ld2 + j2 + snuc_cur)) : -std::numeric_limits<double>::infinity();
                const double diff = std::isfinite(lp_cur)
                                        ? (lp2 - lp_cur)
                                        : (std::isfinite(lp2) ? std::numeric_limits<double>::infinity()
                                                              : -std::numeric_limits<double>::infinity());
                const double u_acc = std::max(rng.uniform_01(), 1e-300);
                const bool accept = continuous ? (std::log(u_acc) < diff)
                                               : (u_acc < (1.0 / (1.0 + std::exp(-std::clamp(diff, -500.0, 500.0)))));
                if (accept) {
                  std::memcpy(sp_cur, sp_prop, ne * sizeof(double));
                  std::memcpy(phases_k, phases_new, Keff * sizeof(cdbl));
                  std::memcpy(logdets_k, logdets_new, Keff * sizeof(double));
                  std::memcpy(sing_k, sing_new, Keff * sizeof(bool));
                  std::memcpy(inv_a, inv_new, keff_plane * sizeof(cdbl));
                  lp_cur = lp2;
                  spin_accepts[b] += 1;
                }
              }
            }
          }
          return;
        }

        // Generic fallback when `!wf.has_spin_free_components()` (e.g. `parity != 0` or `eff_spin_in_backbone_`):
        double* sp_prop = arena.alloc<double>(ne);
        PsiVal pv_cur = wf.eval_log_psi_with_spins(x_cur, sp_cur, arena);
        double lp_cur =
            std::isfinite(pv_cur.log_abs) ? (2.0 * pv_cur.log_abs) : -std::numeric_limits<double>::infinity();

        for (int st = 0; st < cfg.steps; ++st) {
          if (scale_nuc)
            compute_harmonic_means(x_cur, atoms_t.matrix_view(), hm1);
          for (std::size_t i = 0; i < ne; ++i) {
            const double sig = scale_nuc ? (cfg.move_width * hm1[i]) : cfg.move_width;
            for (int c = 0; c < 3; ++c)
              x_prop(i, c) = x_cur(i, c) + sig * rng.normal();
          }
          const PsiVal pv_prop = wf.eval_log_psi_with_spins(x_prop, sp_cur, arena);
          const double lp_prop =
              std::isfinite(pv_prop.log_abs) ? (2.0 * pv_prop.log_abs) : -std::numeric_limits<double>::infinity();
          double ratio = lp_prop - lp_cur;
          if (scale_nuc) {
            compute_harmonic_means(x_prop, atoms_t.matrix_view(), hm2);
            const double lq1 = log_prob_diag_gaussian(x_cur, x_prop, cfg.move_width, hm1);
            const double lq2 = log_prob_diag_gaussian(x_prop, x_cur, cfg.move_width, hm2);
            ratio = lp_prop + lq2 - lp_cur - lq1;
          }
          if (!std::isfinite(lp_cur)) {
            ratio = std::isfinite(lp_prop) ? std::numeric_limits<double>::infinity()
                                           : -std::numeric_limits<double>::infinity();
          }
          if (ratio > std::log(std::max(rng.uniform_01(), 1e-300))) {
            std::memcpy(x_cur.data(), x_prop.data(), D * sizeof(double));
            lp_cur = lp_prop;
            spatial_accepts[b] += 1;
          }

          for (int fl = 0; fl < n_flips; ++fl) {
            std::memcpy(sp_prop, sp_cur, ne * sizeof(double));
            const std::size_t idx_i = static_cast<std::size_t>(rng.next_u64() % ne);
            if (continuous) {
              sp_prop[idx_i] = kTwoPi * rng.uniform_01();
            } else if (ne == 1 || (rng.next_u64() & 1ULL) != 0ULL) {
              sp_prop[idx_i] = -sp_cur[idx_i];
            } else {
              const std::size_t off = 1 + static_cast<std::size_t>(rng.next_u64() % (ne - 1));
              const std::size_t idx_j = (idx_i + off) % ne;
              std::swap(sp_prop[idx_i], sp_prop[idx_j]);
            }
            const PsiVal pv2 = wf.eval_log_psi_with_spins(x_cur, sp_prop, arena);
            const double lp2 =
                std::isfinite(pv2.log_abs) ? (2.0 * pv2.log_abs) : -std::numeric_limits<double>::infinity();
            const double diff = std::isfinite(lp_cur) ? (lp2 - lp_cur)
                                                      : (std::isfinite(lp2) ? std::numeric_limits<double>::infinity()
                                                                            : -std::numeric_limits<double>::infinity());
            if (std::log(std::max(rng.uniform_01(), 1e-300)) < diff) {
              std::memcpy(sp_cur, sp_prop, ne * sizeof(double));
              lp_cur = lp2;
              spin_accepts[b] += 1;
            }
          }
        }
      },
      pool, num_threads);

  std::size_t tot_sp = 0, tot_spin = 0;
  for (std::size_t b = 0; b < B; ++b) {
    tot_sp += spatial_accepts[b];
    tot_spin += spin_accepts[b];
  }
  SpinorMcmcStats stats;
  stats.pmove = static_cast<double>(tot_sp) / static_cast<double>(B * static_cast<std::size_t>(cfg.steps));
  if (do_marg) {
    stats.spin_pmove = 1.0;
  } else if (n_flips > 0) {
    stats.spin_pmove =
        static_cast<double>(tot_spin) / static_cast<double>(B * static_cast<std::size_t>(cfg.steps * n_flips));
  }
  return stats;
}

}  // namespace ferminet::net
