#include "ferminet/net/orbital_det.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <complex>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>

#include "ferminet/core/linalg.hpp"
#include "ferminet/core/vjp.hpp"

namespace ferminet::net {

namespace {

using cdbl = std::complex<double>;

struct ComplexSlogdetResult {
  cdbl phase{1.0, 0.0};  ///< Unit-modulus complex phase `det(A) / |det(A)|` (or `0` if singular)
  double logabsdet = -std::numeric_limits<double>::infinity();
  bool singular = false;
};

/// Self-contained partial-pivoting LU `slogdet` + optional `A_inv` for `N x N` complex matrix `A`.
ComplexSlogdetResult complex_slogdet_and_inv(const cdbl* A,
                                             std::size_t N,
                                             cdbl* A_inv_out,
                                             core::Arena& arena) {
  ComplexSlogdetResult res;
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
      if (A_inv_out != nullptr) A_inv_out[0] = cdbl(0.0, 0.0);
      return res;
    }
    res.phase = v / mag;
    res.logabsdet = std::log(mag);
    if (A_inv_out != nullptr) A_inv_out[0] = cdbl(1.0, 0.0) / v;
    return res;
  }

  core::ArenaScope scope(arena);
  cdbl* lu = arena.alloc<cdbl>(N * N);
  std::memcpy(lu, A, N * N * sizeof(cdbl));
  std::size_t* piv = arena.alloc<std::size_t>(N);
  for (std::size_t i = 0; i < N; ++i) piv[i] = i;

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
      if (A_inv_out != nullptr) std::fill(A_inv_out, A_inv_out + N * N, cdbl(0.0, 0.0));
      return res;
    }
    if (p_max != k) {
      std::swap(piv[k], piv[p_max]);
      for (std::size_t j = 0; j < N; ++j) {
        std::swap(lu[k * N + j], lu[p_max * N + j]);
      }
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
    // Solve `L * U * X = P * I` column by column:
    for (std::size_t col = 0; col < N; ++col) {
      cdbl* x = arena.alloc<cdbl>(N);
      for (std::size_t i = 0; i < N; ++i) {
        x[i] = (piv[i] == col) ? cdbl(1.0, 0.0) : cdbl(0.0, 0.0);
      }
      for (std::size_t i = 0; i < N; ++i) {
        cdbl sum = x[i];
        for (std::size_t j = 0; j < i; ++j) {
          sum -= lu[i * N + j] * x[j];
        }
        x[i] = sum;
      }
      for (std::size_t ii = N; ii > 0; --ii) {
        const std::size_t i = ii - 1;
        cdbl sum = x[i];
        for (std::size_t j = i + 1; j < N; ++j) {
          sum -= lu[i * N + j] * x[j];
        }
        x[i] = sum / lu[i * N + i];
      }
      for (std::size_t i = 0; i < N; ++i) {
        A_inv_out[i * N + col] = x[i];
      }
    }
  }
  return res;
}

/// Evaluate `logdet_matmul` in primal real mode matching `network_blocks.py:132-177` (including `1x1` `det1d`).
PsiVal logdet_matmul_real_blocks(const std::vector<core::ConstTensorView>& blocks,
                                 std::size_t s_idx,
                                 std::size_t k_dets,
                                 core::Arena& arena) {
  core::ArenaScope scope(arena);
  double* det1d = arena.alloc<double>(k_dets);
  double* sign_in = arena.alloc<double>(k_dets);
  double* logdet = arena.alloc<double>(k_dets);
  std::fill(det1d, det1d + k_dets, 1.0);
  std::fill(sign_in, sign_in + k_dets, 1.0);
  std::fill(logdet, logdet + k_dets, 0.0);

  bool any_gt1 = false;
  for (const auto& blk : blocks) {
    const std::size_t n = blk.dim(1);
    if (n == 1) {
      for (std::size_t k = 0; k < k_dets; ++k) {
        det1d[k] *= blk(s_idx * k_dets + k, 0, 0);
      }
    } else {
      any_gt1 = true;
      for (std::size_t k = 0; k < k_dets; ++k) {
        core::ConstMatrixView Ak(blk.data() + (s_idx * k_dets + k) * n * n, n, n);
        const auto sd = core::linalg::slogdet(Ak, &arena);
        sign_in[k] *= sd.sign;
        logdet[k] += sd.logabsdet;
      }
    }
  }

  double maxlogdet = 0.0;
  if (any_gt1) {
    maxlogdet = -std::numeric_limits<double>::infinity();
    for (std::size_t k = 0; k < k_dets; ++k) {
      if (logdet[k] > maxlogdet) maxlogdet = logdet[k];
    }
    if (!std::isfinite(maxlogdet)) {
      return PsiVal{0.0, -std::numeric_limits<double>::infinity(), false};
    }
  }

  double result = 0.0;
  for (std::size_t k = 0; k < k_dets; ++k) {
    const double e = any_gt1 ? std::exp(logdet[k] - maxlogdet) : 1.0;
    result += sign_in[k] * det1d[k] * e;
  }
  const double sign_out = (result > 0.0) ? 1.0 : ((result < 0.0) ? -1.0 : 0.0);
  const double log_out = (result == 0.0) ? -std::numeric_limits<double>::infinity()
                                         : (std::log(std::abs(result)) + maxlogdet);
  return PsiVal{sign_out, log_out, false};
}

/// Evaluate `logdet_matmul` in primal complex mode matching `network_blocks.py:132-177`
/// (`phase_out = std::arg(result)` in `(-pi, pi]`).
PsiVal logdet_matmul_complex_blocks(const std::vector<core::ConstTensorView>& blocks,
                                    std::size_t s_idx,
                                    std::size_t k_dets,
                                    core::Arena& arena) {
  core::ArenaScope scope(arena);
  cdbl* det1d = arena.alloc<cdbl>(k_dets);
  cdbl* phase_in = arena.alloc<cdbl>(k_dets);
  double* logdet = arena.alloc<double>(k_dets);
  std::fill(det1d, det1d + k_dets, cdbl(1.0, 0.0));
  std::fill(phase_in, phase_in + k_dets, cdbl(1.0, 0.0));
  std::fill(logdet, logdet + k_dets, 0.0);

  bool any_gt1 = false;
  for (const auto& blk : blocks) {
    const std::size_t n = blk.dim(1);
    if (n == 1) {
      for (std::size_t k = 0; k < k_dets; ++k) {
        const std::size_t idx = (s_idx * k_dets + k) * 2;
        det1d[k] *= cdbl(blk.data()[idx], blk.data()[idx + 1]);
      }
    } else {
      any_gt1 = true;
      cdbl* Ak = arena.alloc<cdbl>(n * n);
      for (std::size_t k = 0; k < k_dets; ++k) {
        const double* src = blk.data() + (s_idx * k_dets + k) * n * n * 2;
        for (std::size_t m = 0; m < n * n; ++m) {
          Ak[m] = cdbl(src[2 * m], src[2 * m + 1]);
        }
        const auto sd = complex_slogdet_and_inv(Ak, n, nullptr, arena);
        phase_in[k] *= sd.phase;
        logdet[k] += sd.logabsdet;
      }
    }
  }

  double maxlogdet = 0.0;
  if (any_gt1) {
    maxlogdet = -std::numeric_limits<double>::infinity();
    for (std::size_t k = 0; k < k_dets; ++k) {
      if (logdet[k] > maxlogdet) maxlogdet = logdet[k];
    }
    if (!std::isfinite(maxlogdet)) {
      return PsiVal{0.0, -std::numeric_limits<double>::infinity(), true};
    }
  }

  cdbl result(0.0, 0.0);
  for (std::size_t k = 0; k < k_dets; ++k) {
    const double e = any_gt1 ? std::exp(logdet[k] - maxlogdet) : 1.0;
    result += phase_in[k] * det1d[k] * e;
  }
  const double mag = std::abs(result);
  if (!(mag > 0.0)) {
    return PsiVal{0.0, -std::numeric_limits<double>::infinity(), true};
  }
  return PsiVal{std::arg(result), std::log(mag) + maxlogdet, true};
}

}  // namespace

OrbitalDetSpec make_orbital_det_spec(const SystemSpec& sys,
                                     std::size_t d_orb_in,
                                     std::size_t determinants,
                                     std::size_t states,
                                     bool full_det,
                                     bool bias_orbitals,
                                     bool complex_output) {
  if (sys.num_electrons() == 0) {
    throw std::invalid_argument("OrbitalDetSpec: System has zero electrons");
  }
  OrbitalDetSpec spec;
  spec.nelec = sys.num_electrons();
  spec.n_alpha = sys.n_alpha();
  spec.n_beta = sys.n_beta();
  spec.determinants = determinants;
  spec.num_states = (states > 0) ? states : 1;
  spec.k_tot = spec.num_states * spec.determinants;
  spec.d_orb_in = d_orb_in;
  spec.full_det = full_det;
  spec.bias_orbitals = bias_orbitals;
  spec.complex_output = complex_output;

  std::size_t cur_row = 0;
  for (int spin_count : sys.nspins) {
    if (spin_count > 0) {
      const auto n_c = static_cast<std::size_t>(spin_count);
      spec.active_spin_counts.push_back(n_c);
      spec.active_spin_offsets.push_back(cur_row);

      LinearHeadMeta hm;
      hm.n_elec_ch = n_c;
      hm.row_offset = cur_row;
      hm.in_dim = d_orb_in;
      hm.n_col = full_det ? spec.nelec : n_c;
      hm.m_orb = spec.k_tot * hm.n_col;
      hm.out_dim = complex_output ? (2 * hm.m_orb) : hm.m_orb;
      hm.has_bias = bias_orbitals;
      spec.heads.push_back(hm);

      cur_row += n_c;
    }
  }
  return spec;
}

void OrbitalDetSpec::append_orbital_params(std::size_t& cur_offset,
                                           std::vector<ParamBlockMeta>& blocks,
                                           std::vector<double>& init_theta,
                                           core::PCG64& rng) {
  for (std::size_t c = 0; c < heads.size(); ++c) {
    LinearHeadMeta& hm = heads[c];
    const std::size_t sz_w = hm.in_dim * hm.out_dim;
    const std::size_t sz_b = hm.has_bias ? hm.out_dim : 0;

    // JAX alphabetical order inside `params['orbital'][c]`: `'b'` (if `bias_orbitals`) BEFORE `'w'`!
    if (hm.has_bias) {
      hm.off_b = cur_offset;
      const std::size_t b_start = init_theta.size();
      init_theta.resize(b_start + sz_b);
      rng.fill_normal(init_theta.data() + b_start, sz_b, 0.0, 1.0);
      cur_offset += sz_b;
    }

    hm.off_w = cur_offset;
    const std::size_t w_start = init_theta.size();
    init_theta.resize(w_start + sz_w);
    const double std_w = 1.0 / std::sqrt(static_cast<double>(hm.in_dim));
    rng.fill_normal(init_theta.data() + w_start, sz_w, 0.0, std_w);
    cur_offset += sz_w;

    hm.blk_idx = blocks.size();
    ParamBlockMeta b;
    b.name = hm.has_bias ? ("orbital/" + std::to_string(c)) : ("orbital/" + std::to_string(c) + "/w");
    b.offset = hm.off_w;
    b.size = sz_w + sz_b;
    b.in_dim = hm.in_dim;
    b.out_dim = hm.out_dim;
    b.repeat_count = hm.n_elec_ch;
    b.has_bias = hm.has_bias;
    b.bias_offset = hm.off_b;
    b.weight_decay = true;
    b.kfac_type = ParamBlockType::RepeatedDenseKronecker;
    b.shape = {hm.in_dim, hm.out_dim};
    blocks.push_back(std::move(b));
  }
}

namespace {

/// Build unscaled determinant block views in `arena` (`[K_tot, N_e, N_e]` or `[K_tot, n_c, n_c]`,
/// trailing `* 2` if `complex_output`).
std::vector<core::TensorView<double>> project_and_shape_orbitals_no_jastrow(
    const OrbitalDetSpec& orb_spec,
    const EnvelopeSpec& env_spec,
    const double* theta,
    core::ConstMatrixView h_to_orb,
    const RawCoordFeatures* raw_opt,
    const std::vector<core::Tensor<double>>* env_base_opt,
    core::Arena& arena) {
  const std::size_t ne = orb_spec.nelec;
  const std::size_t d_in = orb_spec.d_orb_in;
  const std::size_t nch = orb_spec.heads.size();
  const std::size_t cplx = orb_spec.complex_output ? 2 : 1;

  core::MatrixView<double> h_in = core::make_arena_matrix<double>(arena, ne, d_in, false);
  for (std::size_t i = 0; i < ne; ++i) {
    std::memcpy(h_in.row_ptr(i), h_to_orb.row_ptr(i), d_in * sizeof(double));
  }

  if (env_spec.stage == EnvelopeApplyStage::kPreOrbital) {
    core::MatrixView<double> env_pre = core::make_arena_matrix<double>(arena, ne, d_in, false);
    if (env_base_opt != nullptr) {
      std::memcpy(env_pre.data(), (*env_base_opt)[0].data(), ne * d_in * sizeof(double));
    } else {
      eval_envelope_channel_primal(env_spec, 0, theta, raw_opt->ae, raw_opt->r_ae, env_pre, arena);
    }
    for (std::size_t idx = 0; idx < ne * d_in; ++idx) {
      h_in.data()[idx] *= env_pre.data()[idx];
    }
  }

  std::vector<core::MatrixView<double>> ch_orbs(nch);
  for (std::size_t c = 0; c < nch; ++c) {
    const LinearHeadMeta& hm = orb_spec.heads[c];
    core::ConstMatrixView h_ch = h_in.row_slice(hm.row_offset, hm.n_elec_ch);
    core::ConstMatrixView W(theta + hm.off_w, hm.in_dim, hm.out_dim);
    core::MatrixView<double> phi = core::make_arena_matrix<double>(arena, hm.n_elec_ch, hm.out_dim, false);
    core::linalg::gemm(h_ch, W, phi);
    if (hm.has_bias) {
      const double* b = theta + hm.off_b;
      for (std::size_t i = 0; i < hm.n_elec_ch; ++i) {
        double* row = phi.row_ptr(i);
        for (std::size_t m = 0; m < hm.out_dim; ++m) row[m] += b[m];
      }
    }

    if (env_spec.stage == EnvelopeApplyStage::kPreDeterminant && env_spec.cfg.kind != EnvelopeKind::kNull) {
      core::MatrixView<double> env_c = core::make_arena_matrix<double>(arena, hm.n_elec_ch, hm.m_orb, false);
      if (env_base_opt != nullptr) {
        std::memcpy(env_c.data(), (*env_base_opt)[c].data(), hm.n_elec_ch * hm.m_orb * sizeof(double));
      } else {
        core::ConstTensorView ae_c(
            raw_opt->ae.data() + hm.row_offset * env_spec.natoms * 3,
            {hm.n_elec_ch, env_spec.natoms, 3});
        core::ConstMatrixView rae_c = raw_opt->r_ae.row_slice(hm.row_offset, hm.n_elec_ch);
        eval_envelope_channel_primal(env_spec, c, theta, ae_c, rae_c, env_c, arena);
      }
      for (std::size_t i = 0; i < hm.n_elec_ch; ++i) {
        const double* e_row = env_c.row_ptr(i);
        double* p_row = phi.row_ptr(i);
        if (!orb_spec.complex_output) {
          for (std::size_t m = 0; m < hm.m_orb; ++m) p_row[m] *= e_row[m];
        } else {
          for (std::size_t m = 0; m < hm.m_orb; ++m) {
            p_row[2 * m + 0] *= e_row[m];
            p_row[2 * m + 1] *= e_row[m];
          }
        }
      }
    }
    ch_orbs[c] = phi;
  }

  // Reshape `(n_c, k_tot, n_col [, 2])` and transpose `(1, 0, 2 [, 3])` -> `(k_tot, n_c, n_col [, 2])`:
  std::vector<core::TensorView<double>> out;
  if (orb_spec.full_det) {
    core::TensorView<double> A =
        orb_spec.complex_output
            ? core::make_arena_tensor<double>(arena, {orb_spec.k_tot, ne, ne, 2}, false)
            : core::make_arena_tensor<double>(arena, {orb_spec.k_tot, ne, ne}, false);
    for (std::size_t c = 0; c < nch; ++c) {
      const LinearHeadMeta& hm = orb_spec.heads[c];
      for (std::size_t i = 0; i < hm.n_elec_ch; ++i) {
        const double* p_row = ch_orbs[c].row_ptr(i);
        for (std::size_t k = 0; k < orb_spec.k_tot; ++k) {
          double* dst = A.data() + ((k * ne + (hm.row_offset + i)) * ne) * cplx;
          std::memcpy(dst, p_row + k * ne * cplx, ne * cplx * sizeof(double));
        }
      }
    }
    out.push_back(A);
  } else {
    out.reserve(nch);
    for (std::size_t c = 0; c < nch; ++c) {
      const LinearHeadMeta& hm = orb_spec.heads[c];
      const std::size_t nc = hm.n_elec_ch;
      core::TensorView<double> Ac =
          orb_spec.complex_output
              ? core::make_arena_tensor<double>(arena, {orb_spec.k_tot, nc, nc, 2}, false)
              : core::make_arena_tensor<double>(arena, {orb_spec.k_tot, nc, nc}, false);
      for (std::size_t i = 0; i < nc; ++i) {
        const double* p_row = ch_orbs[c].row_ptr(i);
        for (std::size_t k = 0; k < orb_spec.k_tot; ++k) {
          double* dst = Ac.data() + ((k * nc + i) * nc) * cplx;
          std::memcpy(dst, p_row + k * nc * cplx, nc * cplx * sizeof(double));
        }
      }
      out.push_back(Ac);
    }
  }
  return out;
}

}  // namespace

std::vector<core::Tensor<double>> eval_orbital_matrices(const OrbitalDetSpec& orb_spec,
                                                        const EnvelopeSpec& env_spec,
                                                        const JastrowSpec& jas_spec,
                                                        const double* theta,
                                                        core::ConstMatrixView h_to_orb,
                                                        const RawCoordFeatures& raw,
                                                        core::Arena& arena) {
  core::ArenaScope scope(arena);
  auto views = project_and_shape_orbitals_no_jastrow(
      orb_spec, env_spec, theta, h_to_orb, &raw, nullptr, arena);
  const double j_val = eval_jastrow_primal(jas_spec, theta, raw);
  const double j_scale = (jas_spec.kind != JastrowKind::kNone)
                             ? std::exp(j_val / static_cast<double>(orb_spec.nelec))
                             : 1.0;

  std::vector<core::Tensor<double>> res(views.size());
  for (std::size_t b = 0; b < views.size(); ++b) {
    res[b].resize(views[b].shape().data(), views[b].rank(), false);
    for (std::size_t idx = 0; idx < views[b].size(); ++idx) {
      res[b].data()[idx] = views[b].data()[idx] * j_scale;
    }
  }
  return res;
}

void eval_orbital_matrices_vjp(
    const OrbitalDetSpec& orb_spec,
    const EnvelopeSpec& env_spec,
    const JastrowSpec& jas_spec,
    const double* theta,
    core::ConstMatrixView h_to_orb,
    const RawCoordFeatures& raw,
    std::vector<core::Tensor<double>>& orbitals_out,
    const std::function<void(const std::vector<core::Tensor<double>>&,
                             std::vector<core::Tensor<double>>&)>& make_cotangent,
    core::MatrixView<double> dh_to_orb_out,
    double* dtheta_acc,
    core::Arena& arena) {
  core::ArenaScope scope(arena);
  const std::size_t ne = orb_spec.nelec;
  const std::size_t d_in = orb_spec.d_orb_in;
  const std::size_t nch = orb_spec.heads.size();
  const bool cplx = orb_spec.complex_output;
  const std::size_t cplx_stride = cplx ? 2 : 1;

  // 1. Forward pass caching pre-envelope linear head outputs:
  core::MatrixView<double> h_post_pre = core::make_arena_matrix<double>(arena, ne, d_in, false);
  for (std::size_t i = 0; i < ne; ++i) {
    std::memcpy(h_post_pre.row_ptr(i), h_to_orb.row_ptr(i), d_in * sizeof(double));
  }
  if (env_spec.stage == EnvelopeApplyStage::kPreOrbital) {
    core::MatrixView<double> env_pre = core::make_arena_matrix<double>(arena, ne, d_in, false);
    eval_envelope_channel_primal(env_spec, 0, theta, raw.ae, raw.r_ae, env_pre, arena);
    for (std::size_t idx = 0; idx < ne * d_in; ++idx) {
      h_post_pre.data()[idx] *= env_pre.data()[idx];
    }
  }

  std::vector<core::MatrixView<double>> phi_pre_env(nch);
  std::vector<core::MatrixView<double>> phi_post_env(nch);
  for (std::size_t c = 0; c < nch; ++c) {
    const LinearHeadMeta& hm = orb_spec.heads[c];
    core::ConstMatrixView h_ch = h_post_pre.row_slice(hm.row_offset, hm.n_elec_ch);
    core::ConstMatrixView W(theta + hm.off_w, hm.in_dim, hm.out_dim);
    phi_pre_env[c] = core::make_arena_matrix<double>(arena, hm.n_elec_ch, hm.out_dim, false);
    core::linalg::gemm(h_ch, W, phi_pre_env[c]);
    if (hm.has_bias) {
      const double* b = theta + hm.off_b;
      for (std::size_t i = 0; i < hm.n_elec_ch; ++i) {
        double* row = phi_pre_env[c].row_ptr(i);
        for (std::size_t m = 0; m < hm.out_dim; ++m) row[m] += b[m];
      }
    }

    phi_post_env[c] = core::make_arena_matrix<double>(arena, hm.n_elec_ch, hm.out_dim, false);
    std::memcpy(phi_post_env[c].data(), phi_pre_env[c].data(),
                hm.n_elec_ch * hm.out_dim * sizeof(double));
    if (env_spec.stage == EnvelopeApplyStage::kPreDeterminant &&
        env_spec.cfg.kind != EnvelopeKind::kNull) {
      core::MatrixView<double> env_c =
          core::make_arena_matrix<double>(arena, hm.n_elec_ch, hm.m_orb, false);
      core::ConstTensorView ae_c(
          raw.ae.data() + hm.row_offset * env_spec.natoms * 3,
          {hm.n_elec_ch, env_spec.natoms, 3});
      core::ConstMatrixView rae_c = raw.r_ae.row_slice(hm.row_offset, hm.n_elec_ch);
      eval_envelope_channel_primal(env_spec, c, theta, ae_c, rae_c, env_c, arena);
      for (std::size_t i = 0; i < hm.n_elec_ch; ++i) {
        const double* er = env_c.row_ptr(i);
        double* pr = phi_post_env[c].row_ptr(i);
        if (!cplx) {
          for (std::size_t m = 0; m < hm.m_orb; ++m) pr[m] *= er[m];
        } else {
          for (std::size_t m = 0; m < hm.m_orb; ++m) {
            pr[2 * m + 0] *= er[m];
            pr[2 * m + 1] *= er[m];
          }
        }
      }
    }
  }

  const double j_val = eval_jastrow_primal(jas_spec, theta, raw);
  const double j_scale = (jas_spec.kind != JastrowKind::kNone)
                             ? std::exp(j_val / static_cast<double>(ne))
                             : 1.0;

  if (orb_spec.full_det) {
    orbitals_out.resize(1);
    if (cplx) {
      orbitals_out[0].resize({orb_spec.k_tot, ne, ne, 2}, false);
    } else {
      orbitals_out[0].resize({orb_spec.k_tot, ne, ne}, false);
    }
    for (std::size_t c = 0; c < nch; ++c) {
      const LinearHeadMeta& hm = orb_spec.heads[c];
      for (std::size_t i = 0; i < hm.n_elec_ch; ++i) {
        const double* p_row = phi_post_env[c].row_ptr(i);
        for (std::size_t k = 0; k < orb_spec.k_tot; ++k) {
          double* dst = orbitals_out[0].data() + ((k * ne + (hm.row_offset + i)) * ne) * cplx_stride;
          const double* src = p_row + k * ne * cplx_stride;
          for (std::size_t m = 0; m < ne * cplx_stride; ++m) {
            dst[m] = src[m] * j_scale;
          }
        }
      }
    }
  } else {
    orbitals_out.resize(nch);
    for (std::size_t c = 0; c < nch; ++c) {
      const LinearHeadMeta& hm = orb_spec.heads[c];
      const std::size_t nc = hm.n_elec_ch;
      if (cplx) {
        orbitals_out[c].resize({orb_spec.k_tot, nc, nc, 2}, false);
      } else {
        orbitals_out[c].resize({orb_spec.k_tot, nc, nc}, false);
      }
      for (std::size_t i = 0; i < nc; ++i) {
        const double* p_row = phi_post_env[c].row_ptr(i);
        for (std::size_t k = 0; k < orb_spec.k_tot; ++k) {
          double* dst = orbitals_out[c].data() + ((k * nc + i) * nc) * cplx_stride;
          const double* src = p_row + k * nc * cplx_stride;
          for (std::size_t m = 0; m < nc * cplx_stride; ++m) {
            dst[m] = src[m] * j_scale;
          }
        }
      }
    }
  }

  if (dtheta_acc == nullptr || !make_cotangent) {
    if (!dh_to_orb_out.empty()) dh_to_orb_out.set_zero();
    return;
  }

  // 2. Obtain upstream orbital cotangents `cot = dL / d(orbitals_out)`:
  std::vector<core::Tensor<double>> cot(orbitals_out.size());
  for (std::size_t b = 0; b < orbitals_out.size(); ++b) {
    cot[b].resize(orbitals_out[b].shape().data(), orbitals_out[b].rank(), true);
  }
  make_cotangent(orbitals_out, cot);
  assert(cot.size() == orbitals_out.size());

  // 3. Jastrow VJP (`O = exp(J / ne) * U => dL / dJ = (1 / ne) * sum <cot, O>`):
  if (jas_spec.kind != JastrowKind::kNone) {
    double dot_cot_orb = 0.0;
    for (std::size_t b = 0; b < orbitals_out.size(); ++b) {
      assert(cot[b].size() == orbitals_out[b].size());
      dot_cot_orb += core::linalg::dot(orbitals_out[b].size(), cot[b].data(), orbitals_out[b].data());
    }
    const double dL_dJ = dot_cot_orb / static_cast<double>(ne);
    eval_jastrow_vjp(jas_spec, theta, raw, dL_dJ, dtheta_acc, nullptr);
  }

  // 4. Unpack & scale `cot * j_scale` into `dPhi_post[c]`:
  std::vector<core::MatrixView<double>> dPhi_post(nch);
  for (std::size_t c = 0; c < nch; ++c) {
    const LinearHeadMeta& hm = orb_spec.heads[c];
    dPhi_post[c] = core::make_arena_matrix<double>(arena, hm.n_elec_ch, hm.out_dim, true);
  }
  if (orb_spec.full_det) {
    for (std::size_t c = 0; c < nch; ++c) {
      const LinearHeadMeta& hm = orb_spec.heads[c];
      for (std::size_t i = 0; i < hm.n_elec_ch; ++i) {
        double* dst_row = dPhi_post[c].row_ptr(i);
        for (std::size_t k = 0; k < orb_spec.k_tot; ++k) {
          const double* src = cot[0].data() + ((k * ne + (hm.row_offset + i)) * ne) * cplx_stride;
          double* dst = dst_row + k * ne * cplx_stride;
          for (std::size_t m = 0; m < ne * cplx_stride; ++m) {
            dst[m] = src[m] * j_scale;
          }
        }
      }
    }
  } else {
    for (std::size_t c = 0; c < nch; ++c) {
      const LinearHeadMeta& hm = orb_spec.heads[c];
      const std::size_t nc = hm.n_elec_ch;
      for (std::size_t i = 0; i < nc; ++i) {
        double* dst_row = dPhi_post[c].row_ptr(i);
        for (std::size_t k = 0; k < orb_spec.k_tot; ++k) {
          const double* src = cot[c].data() + ((k * nc + i) * nc) * cplx_stride;
          double* dst = dst_row + k * nc * cplx_stride;
          for (std::size_t m = 0; m < nc * cplx_stride; ++m) {
            dst[m] = src[m] * j_scale;
          }
        }
      }
    }
  }

  // 5. Backprop through `PRE_DETERMINANT` envelope, `orbital/{c}` linear head, and `PRE_ORBITAL` envelope:
  core::MatrixView<double> dh_post_pre = core::make_arena_matrix<double>(arena, ne, d_in, true);
  core::MatrixView<double> empty_im{};

  for (std::size_t c = 0; c < nch; ++c) {
    const LinearHeadMeta& hm = orb_spec.heads[c];
    core::MatrixView<double> dPhi_pre =
        core::make_arena_matrix<double>(arena, hm.n_elec_ch, hm.out_dim, false);

    if (env_spec.stage == EnvelopeApplyStage::kPreDeterminant) {
      core::ConstTensorView ae_c(
          raw.ae.data() + hm.row_offset * env_spec.natoms * 3,
          {hm.n_elec_ch, env_spec.natoms, 3});
      core::ConstMatrixView rae_c = raw.r_ae.row_slice(hm.row_offset, hm.n_elec_ch);
      eval_envelope_channel_vjp(
          env_spec, c, theta, ae_c, rae_c,
          phi_pre_env[c], dPhi_post[c], core::ConstMatrixView{}, cplx,
          dPhi_pre, empty_im, dtheta_acc, nullptr, nullptr, arena);
    } else {
      std::memcpy(dPhi_pre.data(), dPhi_post[c].data(), hm.n_elec_ch * hm.out_dim * sizeof(double));
    }

    core::ConstMatrixView h_ch = h_post_pre.row_slice(hm.row_offset, hm.n_elec_ch);
    core::ConstMatrixView W(theta + hm.off_w, hm.in_dim, hm.out_dim);
    core::MatrixView<double> dh_ch = dh_post_pre.row_slice(hm.row_offset, hm.n_elec_ch);
    core::MatrixView<double> dW(dtheta_acc + hm.off_w, hm.in_dim, hm.out_dim);
    double* db = hm.has_bias ? (dtheta_acc + hm.off_b) : nullptr;
    core::vjp::linear_vjp(h_ch, W, dPhi_pre, dh_ch, dW, db, /*accum_dw=*/true, /*accum_dx=*/false);
  }

  if (env_spec.stage == EnvelopeApplyStage::kPreOrbital) {
    eval_envelope_channel_vjp(
        env_spec, 0, theta, raw.ae, raw.r_ae,
        h_to_orb, dh_post_pre, core::ConstMatrixView{}, false,
        dh_to_orb_out, empty_im, dtheta_acc, nullptr, nullptr, arena);
  } else {
    for (std::size_t i = 0; i < ne; ++i) {
      std::memcpy(dh_to_orb_out.row_ptr(i), dh_post_pre.row_ptr(i), d_in * sizeof(double));
    }
  }
}

void eval_states_from_features_primal(const OrbitalDetSpec& orb_spec,
                                      const EnvelopeSpec& env_spec,
                                      const JastrowSpec& jas_spec,
                                      const double* theta,
                                      const double* state_scale,
                                      core::ConstMatrixView h_to_orb,
                                      const RawCoordFeatures& raw,
                                      PsiVal* states_out,
                                      core::Arena& arena) {
  core::ArenaScope scope(arena);
  auto blocks = project_and_shape_orbitals_no_jastrow(
      orb_spec, env_spec, theta, h_to_orb, &raw, nullptr, arena);
  std::vector<core::ConstTensorView> cblocks(blocks.begin(), blocks.end());

  const double j_val = eval_jastrow_primal(jas_spec, theta, raw);
  for (std::size_t s = 0; s < orb_spec.num_states; ++s) {
    PsiVal pv = orb_spec.complex_output
                    ? logdet_matmul_complex_blocks(cblocks, s, orb_spec.determinants, arena)
                    : logdet_matmul_real_blocks(cblocks, s, orb_spec.determinants, arena);
    pv.log_abs += j_val + ((state_scale != nullptr) ? state_scale[s] : 0.0);
    states_out[s] = pv;
  }
}

void eval_base_denom_from_features(const OrbitalDetSpec& orb_spec,
                                   const EnvelopeSpec& env_spec,
                                   const double* theta,
                                   core::ConstMatrixView h_to_orb,
                                   const std::vector<core::Tensor<double>>& env_base,
                                   PsiVal* denom_states_out,
                                   core::Arena& arena) {
  core::ArenaScope scope(arena);
  auto blocks = project_and_shape_orbitals_no_jastrow(
      orb_spec, env_spec, theta, h_to_orb, nullptr, &env_base, arena);
  std::vector<core::ConstTensorView> cblocks(blocks.begin(), blocks.end());
  for (std::size_t s = 0; s < orb_spec.num_states; ++s) {
    denom_states_out[s] = orb_spec.complex_output
                              ? logdet_matmul_complex_blocks(cblocks, s, orb_spec.determinants, arena)
                              : logdet_matmul_real_blocks(cblocks, s, orb_spec.determinants, arena);
  }
}

void eval_single_electron_ratios_from_features(const OrbitalDetSpec& orb_spec,
                                               const EnvelopeSpec& env_spec,
                                               const JastrowSpec& jas_spec,
                                               const double* theta,
                                               core::ConstMatrixView h_to_orb_new,
                                               const std::vector<core::Tensor<double>>& env_base,
                                               std::size_t elec_idx,
                                               core::ConstMatrixView ae_e_new,
                                               const double* r_ae_e_new,
                                               const double* r_e_new,
                                               const double* r_e_old,
                                               core::ConstMatrixView R_base_ne3,
                                               const PsiVal* denom_states_base,
                                               PsiVal* state_ratios_out,
                                               core::Arena& arena) {
  core::ArenaScope scope(arena);
  const std::size_t ne = orb_spec.nelec;
  const std::size_t d_in = orb_spec.d_orb_in;
  const std::size_t nch = orb_spec.heads.size();
  const std::size_t cplx = orb_spec.complex_output ? 2 : 1;

  core::MatrixView<double> h_in = core::make_arena_matrix<double>(arena, ne, d_in, false);
  for (std::size_t i = 0; i < ne; ++i) {
    std::memcpy(h_in.row_ptr(i), h_to_orb_new.row_ptr(i), d_in * sizeof(double));
  }

  // Zero-copy `O(1)` envelope application (only moved row `elec_idx` recomputes envelope!):
  if (env_spec.stage == EnvelopeApplyStage::kPreOrbital) {
    double* env_row_e = arena.alloc<double>(d_in);
    eval_envelope_single_electron_row(env_spec, 0, theta, ae_e_new, r_ae_e_new, env_row_e, arena);
    for (std::size_t i = 0; i < ne; ++i) {
      const double* er = (i == elec_idx) ? env_row_e : env_base[0].matrix_view().row_ptr(i);
      double* hr = h_in.row_ptr(i);
      for (std::size_t m = 0; m < d_in; ++m) hr[m] *= er[m];
    }
  }

  std::vector<core::MatrixView<double>> ch_orbs(nch);
  for (std::size_t c = 0; c < nch; ++c) {
    const LinearHeadMeta& hm = orb_spec.heads[c];
    core::ConstMatrixView h_ch = h_in.row_slice(hm.row_offset, hm.n_elec_ch);
    core::ConstMatrixView W(theta + hm.off_w, hm.in_dim, hm.out_dim);
    core::MatrixView<double> phi = core::make_arena_matrix<double>(arena, hm.n_elec_ch, hm.out_dim, false);
    core::linalg::gemm(h_ch, W, phi);
    if (hm.has_bias) {
      const double* b = theta + hm.off_b;
      for (std::size_t i = 0; i < hm.n_elec_ch; ++i) {
        double* row = phi.row_ptr(i);
        for (std::size_t m = 0; m < hm.out_dim; ++m) row[m] += b[m];
      }
    }

    if (env_spec.stage == EnvelopeApplyStage::kPreDeterminant && env_spec.cfg.kind != EnvelopeKind::kNull) {
      const bool moved_in_ch = (elec_idx >= hm.row_offset && elec_idx < hm.row_offset + hm.n_elec_ch);
      const std::size_t e_local = moved_in_ch ? (elec_idx - hm.row_offset) : 0;
      double* env_row_e = moved_in_ch ? arena.alloc<double>(hm.m_orb) : nullptr;
      if (moved_in_ch) {
        eval_envelope_single_electron_row(env_spec, c, theta, ae_e_new, r_ae_e_new, env_row_e, arena);
      }
      for (std::size_t i = 0; i < hm.n_elec_ch; ++i) {
        const double* er = (moved_in_ch && i == e_local) ? env_row_e : env_base[c].matrix_view().row_ptr(i);
        double* p_row = phi.row_ptr(i);
        if (!orb_spec.complex_output) {
          for (std::size_t m = 0; m < hm.m_orb; ++m) p_row[m] *= er[m];
        } else {
          for (std::size_t m = 0; m < hm.m_orb; ++m) {
            p_row[2 * m + 0] *= er[m];
            p_row[2 * m + 1] *= er[m];
          }
        }
      }
    }
    ch_orbs[c] = phi;
  }

  std::vector<core::ConstTensorView> cblocks;
  if (orb_spec.full_det) {
    core::TensorView<double> A =
        orb_spec.complex_output
            ? core::make_arena_tensor<double>(arena, {orb_spec.k_tot, ne, ne, 2}, false)
            : core::make_arena_tensor<double>(arena, {orb_spec.k_tot, ne, ne}, false);
    for (std::size_t c = 0; c < nch; ++c) {
      const LinearHeadMeta& hm = orb_spec.heads[c];
      for (std::size_t i = 0; i < hm.n_elec_ch; ++i) {
        const double* p_row = ch_orbs[c].row_ptr(i);
        for (std::size_t k = 0; k < orb_spec.k_tot; ++k) {
          double* dst = A.data() + ((k * ne + (hm.row_offset + i)) * ne) * cplx;
          std::memcpy(dst, p_row + k * ne * cplx, ne * cplx * sizeof(double));
        }
      }
    }
    cblocks.push_back(A);
  } else {
    cblocks.reserve(nch);
    for (std::size_t c = 0; c < nch; ++c) {
      const LinearHeadMeta& hm = orb_spec.heads[c];
      const std::size_t nc = hm.n_elec_ch;
      core::TensorView<double> Ac =
          orb_spec.complex_output
              ? core::make_arena_tensor<double>(arena, {orb_spec.k_tot, nc, nc, 2}, false)
              : core::make_arena_tensor<double>(arena, {orb_spec.k_tot, nc, nc}, false);
      for (std::size_t i = 0; i < nc; ++i) {
        const double* p_row = ch_orbs[c].row_ptr(i);
        for (std::size_t k = 0; k < orb_spec.k_tot; ++k) {
          double* dst = Ac.data() + ((k * nc + i) * nc) * cplx;
          std::memcpy(dst, p_row + k * nc * cplx, nc * cplx * sizeof(double));
        }
      }
      cblocks.push_back(Ac);
    }
  }

  const double delta_j = eval_jastrow_single_electron_delta(
      jas_spec, theta, r_e_new, r_e_old, R_base_ne3, elec_idx);

  for (std::size_t s = 0; s < orb_spec.num_states; ++s) {
    const PsiVal num = orb_spec.complex_output
                           ? logdet_matmul_complex_blocks(cblocks, s, orb_spec.determinants, arena)
                           : logdet_matmul_real_blocks(cblocks, s, orb_spec.determinants, arena);
    PsiVal rat = PsiVal::ratio(num, denom_states_base[s]);
    if (std::isfinite(rat.log_abs)) {
      rat.log_abs += delta_j;
    }
    state_ratios_out[s] = rat;
  }
}

void eval_states_from_features_jet(const OrbitalDetSpec& orb_spec,
                                   const EnvelopeSpec& env_spec,
                                   const JastrowSpec& jas_spec,
                                   const double* theta,
                                   const double* state_scale,
                                   core::jet::JetView<double> h_to_orb_jet,
                                   const core::jet::JetView<double>* ae_local_jets_5p,
                                   const core::jet::JetView<double>* rae_local_jets_5p,
                                   core::ConstMatrixView R_ne3,
                                   const double* metric_chol_LT,
                                   JetEvalResult* jets_out,
                                   core::MatrixView<double> grad_log_abs_s_x_d,
                                   core::MatrixView<double> grad_phase_s_x_d,
                                   core::Arena& arena) {
  core::ArenaScope scope(arena);
  const std::size_t ne = orb_spec.nelec;
  const std::size_t D = 3 * ne;
  const std::size_t nch = orb_spec.heads.size();
  const std::size_t planes = D + 2;

  // 1. Optional `PRE_ORBITAL` envelope (`STO` / `STOPoly`):
  if (env_spec.stage == EnvelopeApplyStage::kPreOrbital) {
    for (std::size_t i = 0; i < ne; ++i) {
      fuse_envelope_electron_jet_sparse(
          env_spec, 0, theta, i, i, ae_local_jets_5p[i], rae_local_jets_5p[i],
          false, h_to_orb_jet, arena);
    }
  }

  // 2. Per-spin-channel linear orbital projection + `PRE_DETERMINANT` sparse 5-plane envelope:
  std::vector<core::jet::JetView<double>> ch_orb_jets(nch);
  for (std::size_t c = 0; c < nch; ++c) {
    const LinearHeadMeta& hm = orb_spec.heads[c];
    core::jet::JetView<double> h_ch_jet =
        (nch == 1) ? h_to_orb_jet : core::jet::make_arena_jet(arena, D, hm.n_elec_ch, hm.in_dim, false);
    if (nch > 1) {
      for (std::size_t p = 0; p < planes; ++p) {
        const double* sp = h_to_orb_jet.data() + (p * ne + hm.row_offset) * hm.in_dim;
        double* dp = h_ch_jet.data() + p * hm.n_elec_ch * hm.in_dim;
        std::memcpy(dp, sp, hm.n_elec_ch * hm.in_dim * sizeof(double));
      }
    }

    core::jet::JetView<double> phi_jet = core::jet::make_arena_jet(arena, D, hm.n_elec_ch, hm.out_dim, false);
    core::ConstMatrixView W(theta + hm.off_w, hm.in_dim, hm.out_dim);
    const double* b = hm.has_bias ? (theta + hm.off_b) : nullptr;
    core::jet::linear_jet(h_ch_jet, W, b, phi_jet);

    if (env_spec.stage == EnvelopeApplyStage::kPreDeterminant && env_spec.cfg.kind != EnvelopeKind::kNull) {
      for (std::size_t i_loc = 0; i_loc < hm.n_elec_ch; ++i_loc) {
        const std::size_t i_glob = hm.row_offset + i_loc;
        fuse_envelope_electron_jet_sparse(
            env_spec, c, theta, i_loc, i_glob,
            ae_local_jets_5p[i_glob], rae_local_jets_5p[i_glob],
            orb_spec.complex_output, phi_jet, arena);
      }
    }
    ch_orb_jets[c] = phi_jet;
  }

  // 3. Evaluate Jastrow Jet once (shared across all excited states):
  double* grad_j = arena.alloc_zero<double>(D);
  const auto [j_val, j_lap] =
      eval_jastrow_jet_accum(jas_spec, theta, R_ne3, metric_chol_LT, grad_j, arena);

  // 4. Determinant `slogdet` + `logdet_matmul` Jet per state `s`:
  const std::size_t k_dets = orb_spec.determinants;
  if (!orb_spec.complex_output) {
    for (std::size_t s = 0; s < orb_spec.num_states; ++s) {
      std::vector<core::jet::SlaterSlogdetJetOutput> det_outs(k_dets);
      for (std::size_t k = 0; k < k_dets; ++k) {
        const std::size_t det_global = s * k_dets + k;
        det_outs[k].sign = 1.0;
        det_outs[k].logabsdet = 0.0;
        det_outs[k].lap = 0.0;
        det_outs[k].grad.resize({D}, true);

        if (orb_spec.full_det) {
          core::jet::JetView<double> Ak_jet = core::jet::make_arena_jet(arena, D, 1, ne * ne, false);
          for (std::size_t c = 0; c < nch; ++c) {
            const LinearHeadMeta& hm = orb_spec.heads[c];
            for (std::size_t p = 0; p < planes; ++p) {
              const double* src_p = ch_orb_jets[c].data() + p * hm.n_elec_ch * hm.out_dim;
              double* dst_p = Ak_jet.data() + p * ne * ne;
              for (std::size_t i = 0; i < hm.n_elec_ch; ++i) {
                std::memcpy(dst_p + (hm.row_offset + i) * ne,
                            src_p + i * hm.out_dim + det_global * ne,
                            ne * sizeof(double));
              }
            }
          }
          core::jet::slater_slogdet_jet(Ak_jet, ne, det_outs[k], &arena);
        } else {
          // Spin-factored block-diagonal determinants: product of spin blocks!
          for (std::size_t c = 0; c < nch; ++c) {
            const LinearHeadMeta& hm = orb_spec.heads[c];
            const std::size_t nc = hm.n_elec_ch;
            core::jet::JetView<double> Ac_jet = core::jet::make_arena_jet(arena, D, 1, nc * nc, false);
            for (std::size_t p = 0; p < planes; ++p) {
              const double* src_p = ch_orb_jets[c].data() + p * nc * hm.out_dim;
              double* dst_p = Ac_jet.data() + p * nc * nc;
              for (std::size_t i = 0; i < nc; ++i) {
                std::memcpy(dst_p + i * nc,
                            src_p + i * hm.out_dim + det_global * nc,
                            nc * sizeof(double));
              }
            }
            core::jet::SlaterSlogdetJetOutput sub_sd;
            core::jet::slater_slogdet_jet(Ac_jet, nc, sub_sd, &arena);
            det_outs[k].sign *= sub_sd.sign;
            det_outs[k].logabsdet += sub_sd.logabsdet;
            det_outs[k].lap += sub_sd.lap;
            for (std::size_t d = 0; d < D; ++d) {
              det_outs[k].grad[d] += sub_sd.grad[d];
            }
          }
        }
      }

      core::jet::SlaterSlogdetJetOutput combined;
      core::jet::logdet_matmul_jet(det_outs.data(), k_dets, nullptr, combined);

      JetEvalResult res;
      res.psi.is_complex = false;
      res.psi.sign_or_phase = combined.sign;
      res.psi.log_abs =
          combined.logabsdet + j_val + ((state_scale != nullptr) ? state_scale[s] : 0.0);
      res.lap_log_abs = combined.lap + j_lap;
      res.lap_phase = 0.0;
      jets_out[s] = res;

      if (!grad_log_abs_s_x_d.empty()) {
        double* g_row = grad_log_abs_s_x_d.row_ptr(s);
        for (std::size_t d = 0; d < D; ++d) {
          g_row[d] = combined.grad[d] + grad_j[d];
        }
      }
    }
    return;
  }

  // Complex output Forward-Laplacian Jet (`ln Psi = ln|Psi| + i * phase`):
  for (std::size_t s = 0; s < orb_spec.num_states; ++s) {
    std::vector<cdbl> det_phase(k_dets, cdbl(1.0, 0.0));
    std::vector<double> det_logabs(k_dets, 0.0);
    std::vector<std::vector<cdbl>> det_grad(k_dets, std::vector<cdbl>(D, cdbl(0.0, 0.0)));
    std::vector<cdbl> det_lap(k_dets, cdbl(0.0, 0.0));

    auto accum_complex_block_jet = [&](std::size_t k, const core::jet::JetView<double>& A2_jet, std::size_t n) {
      core::ArenaScope blk_scope(arena);
      cdbl* A_val = arena.alloc<cdbl>(n * n);
      cdbl* A_inv = arena.alloc<cdbl>(n * n);
      cdbl* A_lap = arena.alloc<cdbl>(n * n);
      for (std::size_t m = 0; m < n * n; ++m) {
        A_val[m] = cdbl(A2_jet.val_ptr()[2 * m], A2_jet.val_ptr()[2 * m + 1]);
        A_lap[m] = cdbl(A2_jet.lap_ptr()[2 * m], A2_jet.lap_ptr()[2 * m + 1]);
      }
      const auto sd = complex_slogdet_and_inv(A_val, n, A_inv, arena);
      det_phase[k] *= sd.phase;
      det_logabs[k] += sd.logabsdet;
      if (sd.singular) return;

      cdbl tr_lap(0.0, 0.0);
      for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < n; ++j) {
          tr_lap += A_inv[j * n + i] * A_lap[i * n + j];
        }
      }
      cdbl* Hd = arena.alloc<cdbl>(n * n);
      cdbl sum_tr_h2(0.0, 0.0);
      for (std::size_t d = 0; d < D; ++d) {
        const double* gd = A2_jet.grad_ptr(d);
        for (std::size_t i = 0; i < n; ++i) {
          for (std::size_t j = 0; j < n; ++j) {
            cdbl acc(0.0, 0.0);
            for (std::size_t p = 0; p < n; ++p) {
              const cdbl dA_ip(gd[2 * (i * n + p)], gd[2 * (i * n + p) + 1]);
              acc += dA_ip * A_inv[p * n + j];
            }
            Hd[i * n + j] = acc;
          }
        }
        cdbl tr_h(0.0, 0.0), tr_h2(0.0, 0.0);
        for (std::size_t i = 0; i < n; ++i) {
          tr_h += Hd[i * n + i];
          for (std::size_t j = 0; j < n; ++j) {
            tr_h2 += Hd[i * n + j] * Hd[j * n + i];
          }
        }
        det_grad[k][d] += tr_h;
        sum_tr_h2 += tr_h2;
      }
      det_lap[k] += (tr_lap - sum_tr_h2);
    };

    for (std::size_t k = 0; k < k_dets; ++k) {
      const std::size_t det_global = s * k_dets + k;
      if (orb_spec.full_det) {
        core::jet::JetView<double> Ak2_jet = core::jet::make_arena_jet(arena, D, 1, 2 * ne * ne, false);
        for (std::size_t c = 0; c < nch; ++c) {
          const LinearHeadMeta& hm = orb_spec.heads[c];
          for (std::size_t p = 0; p < planes; ++p) {
            const double* src_p = ch_orb_jets[c].data() + p * hm.n_elec_ch * hm.out_dim;
            double* dst_p = Ak2_jet.data() + p * 2 * ne * ne;
            for (std::size_t i = 0; i < hm.n_elec_ch; ++i) {
              std::memcpy(dst_p + (hm.row_offset + i) * 2 * ne,
                          src_p + i * hm.out_dim + det_global * 2 * ne,
                          2 * ne * sizeof(double));
            }
          }
        }
        accum_complex_block_jet(k, Ak2_jet, ne);
      } else {
        for (std::size_t c = 0; c < nch; ++c) {
          const LinearHeadMeta& hm = orb_spec.heads[c];
          const std::size_t nc = hm.n_elec_ch;
          core::jet::JetView<double> Ac2_jet = core::jet::make_arena_jet(arena, D, 1, 2 * nc * nc, false);
          for (std::size_t p = 0; p < planes; ++p) {
            const double* src_p = ch_orb_jets[c].data() + p * nc * hm.out_dim;
            double* dst_p = Ac2_jet.data() + p * 2 * nc * nc;
            for (std::size_t i = 0; i < nc; ++i) {
              std::memcpy(dst_p + i * 2 * nc,
                          src_p + i * hm.out_dim + det_global * 2 * nc,
                          2 * nc * sizeof(double));
            }
          }
          accum_complex_block_jet(k, Ac2_jet, nc);
        }
      }
    }

    double max_log = -std::numeric_limits<double>::infinity();
    for (std::size_t k = 0; k < k_dets; ++k) {
      if (std::abs(det_phase[k]) > 0.0 && det_logabs[k] > max_log) max_log = det_logabs[k];
    }

    JetEvalResult res;
    res.psi.is_complex = true;
    if (!std::isfinite(max_log)) {
      res.psi.sign_or_phase = 0.0;
      res.psi.log_abs = -std::numeric_limits<double>::infinity();
      jets_out[s] = res;
      continue;
    }

    std::vector<cdbl> c_vec(k_dets);
    cdbl Z(0.0, 0.0);
    for (std::size_t k = 0; k < k_dets; ++k) {
      c_vec[k] = det_phase[k] * std::exp(det_logabs[k] - max_log);
      Z += c_vec[k];
    }
    const double mag_Z = std::abs(Z);
    if (!(mag_Z > 0.0)) {
      res.psi.sign_or_phase = 0.0;
      res.psi.log_abs = -std::numeric_limits<double>::infinity();
      jets_out[s] = res;
      continue;
    }

    std::vector<cdbl> alpha(k_dets);
    for (std::size_t k = 0; k < k_dets; ++k) alpha[k] = c_vec[k] / Z;

    std::vector<cdbl> g_tot(D, cdbl(0.0, 0.0));
    for (std::size_t k = 0; k < k_dets; ++k) {
      for (std::size_t d = 0; d < D; ++d) g_tot[d] += alpha[k] * det_grad[k][d];
    }

    cdbl lap_tot(0.0, 0.0);
    for (std::size_t k = 0; k < k_dets; ++k) {
      cdbl diff2_sum(0.0, 0.0);
      for (std::size_t d = 0; d < D; ++d) {
        const cdbl diff = det_grad[k][d] - g_tot[d];
        diff2_sum += diff * diff;
      }
      lap_tot += alpha[k] * (det_lap[k] + diff2_sum);
    }

    res.psi.sign_or_phase = std::arg(Z);
    res.psi.log_abs = std::log(mag_Z) + max_log + j_val + ((state_scale != nullptr) ? state_scale[s] : 0.0);
    res.lap_log_abs = lap_tot.real() + j_lap;
    res.lap_phase = lap_tot.imag();
    jets_out[s] = res;

    if (!grad_log_abs_s_x_d.empty()) {
      double* gr = grad_log_abs_s_x_d.row_ptr(s);
      for (std::size_t d = 0; d < D; ++d) gr[d] = g_tot[d].real() + grad_j[d];
    }
    if (!grad_phase_s_x_d.empty()) {
      double* gi = grad_phase_s_x_d.row_ptr(s);
      for (std::size_t d = 0; d < D; ++d) gi[d] = g_tot[d].imag();
    }
  }
}

PsiVal eval_state_from_features_vjp(const OrbitalDetSpec& orb_spec,
                                    const EnvelopeSpec& env_spec,
                                    const JastrowSpec& jas_spec,
                                    std::size_t state_idx,
                                    const double* theta,
                                    const double* state_scale,
                                    core::ConstMatrixView h_to_orb,
                                    const RawCoordFeatures& raw,
                                    core::MatrixView<double> dh_to_orb_re_out,
                                    core::MatrixView<double> dh_to_orb_im_out,
                                    double* dtheta_re,
                                    double* dtheta_im,
                                    KfacBlockAccumulator* kfac_acc,
                                    core::Arena& arena) {
  core::ArenaScope scope(arena);
  const std::size_t ne = orb_spec.nelec;
  const std::size_t d_in = orb_spec.d_orb_in;
  const std::size_t nch = orb_spec.heads.size();
  const std::size_t k_dets = orb_spec.determinants;
  const bool cplx = orb_spec.complex_output;

  // 1. Forward pass up to orbitals, caching `h_post_pre_env` and `phi_pre_det_env`:
  core::MatrixView<double> h_post_pre = core::make_arena_matrix<double>(arena, ne, d_in, false);
  if (env_spec.stage == EnvelopeApplyStage::kPreOrbital) {
    core::MatrixView<double> env_pre = core::make_arena_matrix<double>(arena, ne, d_in, false);
    eval_envelope_channel_primal(env_spec, 0, theta, raw.ae, raw.r_ae, env_pre, arena);
    for (std::size_t idx = 0; idx < ne * d_in; ++idx) {
      h_post_pre.data()[idx] = h_to_orb.data()[idx] * env_pre.data()[idx];
    }
  } else {
    for (std::size_t i = 0; i < ne; ++i) {
      std::memcpy(h_post_pre.row_ptr(i), h_to_orb.row_ptr(i), d_in * sizeof(double));
    }
  }

  std::vector<core::MatrixView<double>> phi_pre_env(nch);
  std::vector<core::MatrixView<double>> phi_post_env(nch);
  for (std::size_t c = 0; c < nch; ++c) {
    const LinearHeadMeta& hm = orb_spec.heads[c];
    core::ConstMatrixView h_ch = h_post_pre.row_slice(hm.row_offset, hm.n_elec_ch);
    core::ConstMatrixView W(theta + hm.off_w, hm.in_dim, hm.out_dim);
    phi_pre_env[c] = core::make_arena_matrix<double>(arena, hm.n_elec_ch, hm.out_dim, false);
    core::linalg::gemm(h_ch, W, phi_pre_env[c]);
    if (hm.has_bias) {
      const double* b = theta + hm.off_b;
      for (std::size_t i = 0; i < hm.n_elec_ch; ++i) {
        double* row = phi_pre_env[c].row_ptr(i);
        for (std::size_t m = 0; m < hm.out_dim; ++m) row[m] += b[m];
      }
    }

    phi_post_env[c] = core::make_arena_matrix<double>(arena, hm.n_elec_ch, hm.out_dim, false);
    std::memcpy(phi_post_env[c].data(), phi_pre_env[c].data(), hm.n_elec_ch * hm.out_dim * sizeof(double));
    if (env_spec.stage == EnvelopeApplyStage::kPreDeterminant && env_spec.cfg.kind != EnvelopeKind::kNull) {
      core::MatrixView<double> env_c = core::make_arena_matrix<double>(arena, hm.n_elec_ch, hm.m_orb, false);
      core::ConstTensorView ae_c(
          raw.ae.data() + hm.row_offset * env_spec.natoms * 3,
          {hm.n_elec_ch, env_spec.natoms, 3});
      core::ConstMatrixView rae_c = raw.r_ae.row_slice(hm.row_offset, hm.n_elec_ch);
      eval_envelope_channel_primal(env_spec, c, theta, ae_c, rae_c, env_c, arena);
      for (std::size_t i = 0; i < hm.n_elec_ch; ++i) {
        const double* er = env_c.row_ptr(i);
        double* pr = phi_post_env[c].row_ptr(i);
        if (!cplx) {
          for (std::size_t m = 0; m < hm.m_orb; ++m) pr[m] *= er[m];
        } else {
          for (std::size_t m = 0; m < hm.m_orb; ++m) {
            pr[2 * m + 0] *= er[m];
            pr[2 * m + 1] *= er[m];
          }
        }
      }
    }
  }

  // 2. Jastrow primal + VJP (`J(R)` contributes `+1` to `ln|Psi|` and `0` to `phase`):
  const double j_val = eval_jastrow_primal(jas_spec, theta, raw);
  eval_jastrow_vjp(jas_spec, theta, raw, 1.0, dtheta_re, kfac_acc);

  // 3. Determinant + `logdet_matmul` VJP into `dPhi_post_re` (and `dPhi_post_im` if complex):
  std::vector<core::MatrixView<double>> dPhi_post_re(nch);
  std::vector<core::MatrixView<double>> dPhi_post_im(nch);
  for (std::size_t c = 0; c < nch; ++c) {
    const LinearHeadMeta& hm = orb_spec.heads[c];
    dPhi_post_re[c] = core::make_arena_matrix<double>(arena, hm.n_elec_ch, hm.out_dim, true);
    if (cplx) {
      dPhi_post_im[c] = core::make_arena_matrix<double>(arena, hm.n_elec_ch, hm.out_dim, true);
    }
  }

  PsiVal out_psi;
  out_psi.is_complex = cplx;

  if (!cplx) {
    std::vector<double> signs(k_dets, 1.0);
    std::vector<double> logdets(k_dets, 0.0);

    // Compute signs & logdets + cache `A_inv` per `(k, block)`:
    std::vector<std::vector<core::MatrixView<double>>> A_invs(k_dets, std::vector<core::MatrixView<double>>(orb_spec.full_det ? 1 : nch));
    for (std::size_t k = 0; k < k_dets; ++k) {
      const std::size_t det_global = state_idx * k_dets + k;
      if (orb_spec.full_det) {
        core::MatrixView<double> Ak = core::make_arena_matrix<double>(arena, ne, ne, false);
        for (std::size_t c = 0; c < nch; ++c) {
          const LinearHeadMeta& hm = orb_spec.heads[c];
          for (std::size_t i = 0; i < hm.n_elec_ch; ++i) {
            std::memcpy(Ak.row_ptr(hm.row_offset + i),
                        phi_post_env[c].row_ptr(i) + det_global * ne,
                        ne * sizeof(double));
          }
        }
        A_invs[k][0] = core::make_arena_matrix<double>(arena, ne, ne, false);
        const auto sd = core::linalg::slogdet_and_inv(Ak, A_invs[k][0], &arena);
        signs[k] = sd.sign;
        logdets[k] = sd.logabsdet;
      } else {
        for (std::size_t c = 0; c < nch; ++c) {
          const LinearHeadMeta& hm = orb_spec.heads[c];
          const std::size_t nc = hm.n_elec_ch;
          core::MatrixView<double> Ac = core::make_arena_matrix<double>(arena, nc, nc, false);
          for (std::size_t i = 0; i < nc; ++i) {
            std::memcpy(Ac.row_ptr(i),
                        phi_post_env[c].row_ptr(i) + det_global * nc,
                        nc * sizeof(double));
          }
          A_invs[k][c] = core::make_arena_matrix<double>(arena, nc, nc, false);
          const auto sd = core::linalg::slogdet_and_inv(Ac, A_invs[k][c], &arena);
          signs[k] *= sd.sign;
          logdets[k] += sd.logabsdet;
        }
      }
    }

    std::vector<double> alpha(k_dets, 0.0);
    const auto ldm = core::vjp::logdet_matmul_vjp(
        signs.data(), logdets.data(), k_dets, nullptr, 1.0, alpha.data(), nullptr, false);
    out_psi.sign_or_phase = ldm.sign;
    out_psi.log_abs = ldm.logabsdet + j_val + ((state_scale != nullptr) ? state_scale[state_idx] : 0.0);

    for (std::size_t k = 0; k < k_dets; ++k) {
      if (signs[k] == 0.0 || alpha[k] == 0.0) continue;
      const double ak = alpha[k];
      const std::size_t det_global = state_idx * k_dets + k;
      if (orb_spec.full_det) {
        const auto& Ainv = A_invs[k][0];
        for (std::size_t c = 0; c < nch; ++c) {
          const LinearHeadMeta& hm = orb_spec.heads[c];
          for (std::size_t i = 0; i < hm.n_elec_ch; ++i) {
            const std::size_t row = hm.row_offset + i;
            double* dst = dPhi_post_re[c].row_ptr(i) + det_global * ne;
            for (std::size_t j = 0; j < ne; ++j) {
              dst[j] += ak * Ainv(j, row);
            }
          }
        }
      } else {
        for (std::size_t c = 0; c < nch; ++c) {
          const LinearHeadMeta& hm = orb_spec.heads[c];
          const std::size_t nc = hm.n_elec_ch;
          const auto& Ainv = A_invs[k][c];
          for (std::size_t i = 0; i < nc; ++i) {
            double* dst = dPhi_post_re[c].row_ptr(i) + det_global * nc;
            for (std::size_t j = 0; j < nc; ++j) {
              dst[j] += ak * Ainv(j, i);
            }
          }
        }
      }
    }
  } else {
    // Complex mode Wirtinger VJP: `d(ln Psi)/dA_{ij} = alpha_k * (A_k^{-1})_{j, i} = U + i * V`:
    //   `d(Re ln Psi)/d(Re A) = +U`, `d(Re ln Psi)/d(Im A) = -V`
    //   `d(Im ln Psi)/d(Re A) = +V`, `d(Im ln Psi)/d(Im A) = +U`
    const std::size_t nblk = orb_spec.full_det ? 1 : nch;
    std::vector<cdbl> phases(k_dets, cdbl(1.0, 0.0));
    std::vector<double> logdets(k_dets, 0.0);
    std::vector<bool> singular(k_dets, false);
    std::vector<std::vector<cdbl*>> A_invs(k_dets, std::vector<cdbl*>(nblk, nullptr));

    for (std::size_t k = 0; k < k_dets; ++k) {
      const std::size_t det_global = state_idx * k_dets + k;
      if (orb_spec.full_det) {
        cdbl* Ak = arena.alloc<cdbl>(ne * ne);
        for (std::size_t c = 0; c < nch; ++c) {
          const LinearHeadMeta& hm = orb_spec.heads[c];
          for (std::size_t i = 0; i < hm.n_elec_ch; ++i) {
            const double* src = phi_post_env[c].row_ptr(i) + det_global * 2 * ne;
            cdbl* dst = Ak + (hm.row_offset + i) * ne;
            for (std::size_t j = 0; j < ne; ++j) dst[j] = cdbl(src[2 * j], src[2 * j + 1]);
          }
        }
        A_invs[k][0] = arena.alloc<cdbl>(ne * ne);
        const auto sd = complex_slogdet_and_inv(Ak, ne, A_invs[k][0], arena);
        phases[k] = sd.phase;
        logdets[k] = sd.logabsdet;
        singular[k] = sd.singular;
      } else {
        for (std::size_t c = 0; c < nch; ++c) {
          const LinearHeadMeta& hm = orb_spec.heads[c];
          const std::size_t nc = hm.n_elec_ch;
          cdbl* Ac = arena.alloc<cdbl>(nc * nc);
          for (std::size_t i = 0; i < nc; ++i) {
            const double* src = phi_post_env[c].row_ptr(i) + det_global * 2 * nc;
            for (std::size_t j = 0; j < nc; ++j) Ac[i * nc + j] = cdbl(src[2 * j], src[2 * j + 1]);
          }
          A_invs[k][c] = arena.alloc<cdbl>(nc * nc);
          const auto sd = complex_slogdet_and_inv(Ac, nc, A_invs[k][c], arena);
          phases[k] *= sd.phase;
          logdets[k] += sd.logabsdet;
          singular[k] = singular[k] || sd.singular;
        }
      }
    }

    double max_log = -std::numeric_limits<double>::infinity();
    for (std::size_t k = 0; k < k_dets; ++k) {
      if (!singular[k] && logdets[k] > max_log) max_log = logdets[k];
    }
    if (std::isfinite(max_log)) {
      std::vector<cdbl> c_vec(k_dets);
      cdbl Z(0.0, 0.0);
      for (std::size_t k = 0; k < k_dets; ++k) {
        c_vec[k] = singular[k] ? cdbl(0.0, 0.0) : (phases[k] * std::exp(logdets[k] - max_log));
        Z += c_vec[k];
      }
      const double mag_Z = std::abs(Z);
      if (mag_Z > 0.0) {
        out_psi.sign_or_phase = std::arg(Z);
        out_psi.log_abs =
            std::log(mag_Z) + max_log + j_val + ((state_scale != nullptr) ? state_scale[state_idx] : 0.0);
        for (std::size_t k = 0; k < k_dets; ++k) {
          if (singular[k]) continue;
          const cdbl ak = c_vec[k] / Z;
          const std::size_t det_global = state_idx * k_dets + k;
          if (orb_spec.full_det) {
            const cdbl* Ainv = A_invs[k][0];
            for (std::size_t c = 0; c < nch; ++c) {
              const LinearHeadMeta& hm = orb_spec.heads[c];
              for (std::size_t i = 0; i < hm.n_elec_ch; ++i) {
                const std::size_t row = hm.row_offset + i;
                double* dst_r = dPhi_post_re[c].row_ptr(i) + det_global * 2 * ne;
                double* dst_i = dPhi_post_im[c].row_ptr(i) + det_global * 2 * ne;
                for (std::size_t j = 0; j < ne; ++j) {
                  const cdbl w_grad = ak * Ainv[j * ne + row];
                  dst_r[2 * j + 0] += +w_grad.real();
                  dst_r[2 * j + 1] += -w_grad.imag();
                  dst_i[2 * j + 0] += +w_grad.imag();
                  dst_i[2 * j + 1] += +w_grad.real();
                }
              }
            }
          } else {
            for (std::size_t c = 0; c < nch; ++c) {
              const LinearHeadMeta& hm = orb_spec.heads[c];
              const std::size_t nc = hm.n_elec_ch;
              const cdbl* Ainv = A_invs[k][c];
              for (std::size_t i = 0; i < nc; ++i) {
                double* dst_r = dPhi_post_re[c].row_ptr(i) + det_global * 2 * nc;
                double* dst_i = dPhi_post_im[c].row_ptr(i) + det_global * 2 * nc;
                for (std::size_t j = 0; j < nc; ++j) {
                  const cdbl w_grad = ak * Ainv[j * nc + i];
                  dst_r[2 * j + 0] += +w_grad.real();
                  dst_r[2 * j + 1] += -w_grad.imag();
                  dst_i[2 * j + 0] += +w_grad.imag();
                  dst_i[2 * j + 1] += +w_grad.real();
                }
              }
            }
          }
        }
      }
    }
  }

  // 4. Backprop through `PRE_DETERMINANT` envelope & `orbital/{c}` linear head:
  core::MatrixView<double> dh_post_pre_re = core::make_arena_matrix<double>(arena, ne, d_in, true);
  core::MatrixView<double> dh_post_pre_im =
      cplx ? core::make_arena_matrix<double>(arena, ne, d_in, true) : core::MatrixView<double>{};

  for (std::size_t c = 0; c < nch; ++c) {
    const LinearHeadMeta& hm = orb_spec.heads[c];
    core::MatrixView<double> dPhi_pre_re = core::make_arena_matrix<double>(arena, hm.n_elec_ch, hm.out_dim, false);
    core::MatrixView<double> dPhi_pre_im =
        cplx ? core::make_arena_matrix<double>(arena, hm.n_elec_ch, hm.out_dim, false)
             : core::MatrixView<double>{};

    if (env_spec.stage == EnvelopeApplyStage::kPreDeterminant) {
      core::ConstTensorView ae_c(
          raw.ae.data() + hm.row_offset * env_spec.natoms * 3,
          {hm.n_elec_ch, env_spec.natoms, 3});
      core::ConstMatrixView rae_c = raw.r_ae.row_slice(hm.row_offset, hm.n_elec_ch);
      eval_envelope_channel_vjp(
          env_spec, c, theta, ae_c, rae_c,
          phi_pre_env[c], dPhi_post_re[c], dPhi_post_im[c], cplx,
          dPhi_pre_re, dPhi_pre_im, dtheta_re, dtheta_im, kfac_acc, arena);
    } else {
      std::memcpy(dPhi_pre_re.data(), dPhi_post_re[c].data(), hm.n_elec_ch * hm.out_dim * sizeof(double));
      if (cplx) {
        std::memcpy(dPhi_pre_im.data(), dPhi_post_im[c].data(), hm.n_elec_ch * hm.out_dim * sizeof(double));
      }
    }

    core::ConstMatrixView h_ch = h_post_pre.row_slice(hm.row_offset, hm.n_elec_ch);
    core::ConstMatrixView W(theta + hm.off_w, hm.in_dim, hm.out_dim);
    core::MatrixView<double> dh_ch_re = dh_post_pre_re.row_slice(hm.row_offset, hm.n_elec_ch);
    core::MatrixView<double> dW_re =
        (dtheta_re != nullptr) ? core::MatrixView<double>(dtheta_re + hm.off_w, hm.in_dim, hm.out_dim)
                               : core::MatrixView<double>{};
    double* db_re = (hm.has_bias && dtheta_re != nullptr) ? (dtheta_re + hm.off_b) : nullptr;
    core::vjp::linear_vjp(h_ch, W, dPhi_pre_re, dh_ch_re, dW_re, db_re, true, false);

    if (cplx) {
      core::MatrixView<double> dh_ch_im = dh_post_pre_im.row_slice(hm.row_offset, hm.n_elec_ch);
      core::MatrixView<double> dW_im =
          (dtheta_im != nullptr) ? core::MatrixView<double>(dtheta_im + hm.off_w, hm.in_dim, hm.out_dim)
                                 : core::MatrixView<double>{};
      double* db_im = (hm.has_bias && dtheta_im != nullptr) ? (dtheta_im + hm.off_b) : nullptr;
      core::vjp::linear_vjp(h_ch, W, dPhi_pre_im, dh_ch_im, dW_im, db_im, true, false);
    }

    if (kfac_acc != nullptr) {
      kfac_acc->accumulate_dense(hm.blk_idx, h_ch, hm.has_bias, dPhi_pre_re, dPhi_pre_im);
    }
  }

  // 5. Optional `PRE_ORBITAL` envelope VJP:
  if (env_spec.stage == EnvelopeApplyStage::kPreOrbital) {
    eval_envelope_channel_vjp(
        env_spec, 0, theta, raw.ae, raw.r_ae,
        h_to_orb, dh_post_pre_re, dh_post_pre_im, false,
        dh_to_orb_re_out, dh_to_orb_im_out, dtheta_re, dtheta_im, kfac_acc, arena);
  } else {
    for (std::size_t i = 0; i < ne; ++i) {
      std::memcpy(dh_to_orb_re_out.row_ptr(i), dh_post_pre_re.row_ptr(i), d_in * sizeof(double));
      if (cplx && !dh_to_orb_im_out.empty()) {
        std::memcpy(dh_to_orb_im_out.row_ptr(i), dh_post_pre_im.row_ptr(i), d_in * sizeof(double));
      }
    }
  }

  return out_psi;
}

}  // namespace ferminet::net
