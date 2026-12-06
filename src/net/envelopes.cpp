#include "ferminet/net/envelopes.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstring>
#include <string>

#include "ferminet/core/linalg.hpp"
#include "ferminet/core/vjp.hpp"

namespace ferminet::net {

namespace {

/// Apply scalar radial function `(f, df, d2f)` to a 5-plane (`coord_dim = 3`) scalar distance `[r, g0, g1, g2, lap]`
/// and accumulate `weight * f(r)` into 5-plane output channel `m` of `out_5p` (`[1, D_out]`).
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

/// Evaluate 5-plane (`coord_dim = 3`) envelope `[1, out_dim]` for a single electron from its 5-plane
/// `ae_loc` (`[N_a, 3]`) and `rae_loc` (`[N_a, 1]`).
void eval_envelope_5plane_jet(const EnvelopeSpec& spec,
                              std::size_t ch_idx,
                              const double* theta,
                              core::jet::ConstJetView ae_loc_5p,
                              core::jet::ConstJetView rae_loc_5p,
                              core::jet::JetView<double> env_5p_out,
                              core::Arena& arena) {
  const EnvelopeChannelMeta& cm = spec.channels[ch_idx];
  const std::size_t na = spec.natoms;
  const std::size_t D_out = cm.out_dim;
  assert(env_5p_out.coord_dim() == 3 && env_5p_out.num_tokens() == 1 && env_5p_out.channels() == D_out);

  if (spec.cfg.kind == EnvelopeKind::kNull) {
    env_5p_out.set_zero();
    for (std::size_t m = 0; m < D_out; ++m) env_5p_out.val_ptr()[m] = 1.0;
    return;
  }

  env_5p_out.set_zero();

  if (spec.cfg.kind == EnvelopeKind::kIsotropic) {
    const double* pi = theta + cm.off_pi;
    const double* sigma = theta + cm.off_sigma;
    for (std::size_t I = 0; I < na; ++I) {
      const double r = rae_loc_5p.val_matrix()(I, 0);
      const double g0 = rae_loc_5p.grad_matrix(0)(I, 0);
      const double g1 = rae_loc_5p.grad_matrix(1)(I, 0);
      const double g2 = rae_loc_5p.grad_matrix(2)(I, 0);
      const double lr = rae_loc_5p.lap_matrix()(I, 0);
      const double* pi_I = pi + I * D_out;
      const double* sig_I = sigma + I * D_out;
      for (std::size_t m = 0; m < D_out; ++m) {
        const double s = sig_I[m];
        const double e = pi_I[m] * std::exp(-s * r);
        accum_radial_5plane(e, -s * e, s * s * e, g0, g1, g2, lr, m, env_5p_out);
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
      const double r = rae_loc_5p.val_matrix()(I, 0);
      const double g0 = rae_loc_5p.grad_matrix(0)(I, 0);
      const double g1 = rae_loc_5p.grad_matrix(1)(I, 0);
      const double g2 = rae_loc_5p.grad_matrix(2)(I, 0);
      const double lr = rae_loc_5p.lap_matrix()(I, 0);
      for (std::size_t b = 0; b < nenv; ++b) {
        const double s = sigma[I * nenv + b];
        const double e = pi[I * nenv + b] * std::exp(-s * r);
        accum_radial_5plane(e, -s * e, s * s * e, g0, g1, g2, lr, b, bn_5p);
      }
    }
    core::jet::linear_jet(bn_5p, core::ConstMatrixView(w, nenv, D_out), nullptr, env_5p_out);
    return;
  }

  if (spec.cfg.kind == EnvelopeKind::kDiagonal) {
    const double* pi = theta + cm.off_pi;
    const double* sigma = theta + cm.off_sigma;  // [N_a, 3, D_out]
    core::ArenaScope scope(arena);
    core::jet::JetView<double> u_5p = core::jet::make_arena_jet(arena, 3, D_out, 3, false);
    core::jet::JetView<double> r_5p = core::jet::make_arena_jet(arena, 3, D_out, 1, false);
    for (std::size_t I = 0; I < na; ++I) {
      u_5p.set_zero();
      const double* sig_I = sigma + I * 3 * D_out;
      for (int a = 0; a < 3; ++a) {
        const double u_val = ae_loc_5p.val_matrix()(I, a);
        const double ug0 = ae_loc_5p.grad_matrix(0)(I, a);
        const double ug1 = ae_loc_5p.grad_matrix(1)(I, a);
        const double ug2 = ae_loc_5p.grad_matrix(2)(I, a);
        const double ulap = ae_loc_5p.lap_matrix()(I, a);
        const double* sa = sig_I + a * D_out;
        for (std::size_t m = 0; m < D_out; ++m) {
          const double sm = sa[m];
          u_5p.val_matrix()(m, a) = u_val * sm;
          u_5p.grad_matrix(0)(m, a) = ug0 * sm;
          u_5p.grad_matrix(1)(m, a) = ug1 * sm;
          u_5p.grad_matrix(2)(m, a) = ug2 * sm;
          u_5p.lap_matrix()(m, a) = ulap * sm;
        }
      }
      core::jet::l2_norm_3d_jet(u_5p, r_5p);
      const double* pi_I = pi + I * D_out;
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
    }
    return;
  }

  if (spec.cfg.kind == EnvelopeKind::kFull ||
      spec.cfg.kind == EnvelopeKind::kSto ||
      spec.cfg.kind == EnvelopeKind::kStoPoly) {
    const double* pi = theta + cm.off_pi;
    const double* sigma = theta + cm.off_sigma;  // [3, 3, N_a, D_out]
    const double* n_param = (spec.cfg.kind == EnvelopeKind::kSto) ? (theta + cm.off_n) : nullptr;
    core::ArenaScope scope(arena);
    core::jet::JetView<double> u_5p = core::jet::make_arena_jet(arena, 3, D_out, 3, false);
    core::jet::JetView<double> r_5p = core::jet::make_arena_jet(arena, 3, D_out, 1, false);

    for (std::size_t I = 0; I < na; ++I) {
      u_5p.set_zero();
      // `u_{m, beta} = sum_{alpha=0..2} ae_loc(I, alpha) * Sigma(alpha, beta, I, m)`
      for (int alpha = 0; alpha < 3; ++alpha) {
        const double u_val = ae_loc_5p.val_matrix()(I, alpha);
        const double ug0 = ae_loc_5p.grad_matrix(0)(I, alpha);
        const double ug1 = ae_loc_5p.grad_matrix(1)(I, alpha);
        const double ug2 = ae_loc_5p.grad_matrix(2)(I, alpha);
        const double ulap = ae_loc_5p.lap_matrix()(I, alpha);
        for (int beta = 0; beta < 3; ++beta) {
          const double* sig_ab = sigma + ((alpha * 3 + beta) * na + I) * D_out;
          for (std::size_t m = 0; m < D_out; ++m) {
            const double s = sig_ab[m];
            u_5p.val_matrix()(m, beta) += u_val * s;
            u_5p.grad_matrix(0)(m, beta) += ug0 * s;
            u_5p.grad_matrix(1)(m, beta) += ug1 * s;
            u_5p.grad_matrix(2)(m, beta) += ug2 * s;
            u_5p.lap_matrix()(m, beta) += ulap * s;
          }
        }
      }
      core::jet::l2_norm_3d_jet(u_5p, r_5p);

      if (spec.cfg.kind == EnvelopeKind::kFull) {
        const double* pi_I = pi + I * D_out;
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
      } else if (spec.cfg.kind == EnvelopeKind::kSto) {
        const double* pi_I = pi + I * D_out;
        const double* n_I = n_param + I * D_out;
        for (std::size_t m = 0; m < D_out; ++m) {
          const double p_val = pi_I[m];
          if (p_val == 0.0) continue;
          const double r = std::max(r_5p.val_matrix()(m, 0), 1e-30);
          const double nu = std::exp(n_I[m]);
          const double e = p_val * std::exp(-r + nu * std::log(r));
          const double inv_r = 1.0 / r;
          const double g1 = -1.0 + nu * inv_r;
          const double df = e * g1;
          const double d2f = e * (g1 * g1 - nu * inv_r * inv_r);
          accum_radial_5plane(e, df, d2f,
                              r_5p.grad_matrix(0)(m, 0),
                              r_5p.grad_matrix(1)(m, 0),
                              r_5p.grad_matrix(2)(m, 0),
                              r_5p.lap_matrix()(m, 0),
                              m, env_5p_out);
        }
      } else {
        // `kStoPoly`: `exp(-r) * sum_{p=0}^4 pi[I, m, p] * r^p`
        const double* pi_I = pi + I * D_out * kStoMaxPolyOrder;
        for (std::size_t m = 0; m < D_out; ++m) {
          const double r = r_5p.val_matrix()(m, 0);
          const double* c = pi_I + m * kStoMaxPolyOrder;
          // Polynomial `P(r)`, `P'(r)`, `P''(r)` via Horner:
          const double P = (((c[4] * r + c[3]) * r + c[2]) * r + c[1]) * r + c[0];
          const double dP = ((4.0 * c[4] * r + 3.0 * c[3]) * r + 2.0 * c[2]) * r + c[1];
          const double d2P = (12.0 * c[4] * r + 6.0 * c[3]) * r + 2.0 * c[2];
          const double ex = std::exp(-r);
          const double f = ex * P;
          const double df = ex * (dP - P);
          const double d2f = ex * (d2P - 2.0 * dP + P);
          accum_radial_5plane(f, df, d2f,
                              r_5p.grad_matrix(0)(m, 0),
                              r_5p.grad_matrix(1)(m, 0),
                              r_5p.grad_matrix(2)(m, 0),
                              r_5p.lap_matrix()(m, 0),
                              m, env_5p_out);
        }
      }
    }
    return;
  }

  if (spec.cfg.kind == EnvelopeKind::kPbcMultiwave) {
    const std::size_t nk = spec.kpoints.dim(0);
    const double* sigma = theta + cm.off_sigma;  // [2 * nk, D_out]
    core::ArenaScope scope(arena);
    core::jet::JetView<double> waves_sum = core::jet::make_arena_jet(arena, 3, 1, 2 * nk, true);
    core::MatrixView<double> sigma_sq = core::make_arena_matrix<double>(arena, 2 * nk, D_out, false);
    for (std::size_t r = 0; r < 2 * nk * D_out; ++r) {
      sigma_sq.data()[r] = sigma[r] * sigma[r];
    }

    for (std::size_t I = 0; I < na; ++I) {
      const double ux = ae_loc_5p.val_matrix()(I, 0);
      const double uy = ae_loc_5p.val_matrix()(I, 1);
      const double uz = ae_loc_5p.val_matrix()(I, 2);
      for (std::size_t q = 0; q < nk; ++q) {
        const double kx = spec.kpoints(q, 0);
        const double ky = spec.kpoints(q, 1);
        const double kz = spec.kpoints(q, 2);
        const double ph = kx * ux + ky * uy + kz * uz;
        double ph_g[3];
        for (int d = 0; d < 3; ++d) {
          ph_g[d] = kx * ae_loc_5p.grad_matrix(d)(I, 0) +
                    ky * ae_loc_5p.grad_matrix(d)(I, 1) +
                    kz * ae_loc_5p.grad_matrix(d)(I, 2);
        }
        const double ph_lap = kx * ae_loc_5p.lap_matrix()(I, 0) +
                              ky * ae_loc_5p.lap_matrix()(I, 1) +
                              kz * ae_loc_5p.lap_matrix()(I, 2);
        const double g2 = ph_g[0] * ph_g[0] + ph_g[1] * ph_g[1] + ph_g[2] * ph_g[2];
        const double cs = std::cos(ph);
        const double sn = std::sin(ph);

        // `cos` block `[0 .. nk-1]`:
        waves_sum.val_ptr()[q] += cs;
        waves_sum.grad_ptr(0)[q] += -sn * ph_g[0];
        waves_sum.grad_ptr(1)[q] += -sn * ph_g[1];
        waves_sum.grad_ptr(2)[q] += -sn * ph_g[2];
        waves_sum.lap_ptr()[q] += -sn * ph_lap - cs * g2;

        // `sin` block `[nk .. 2*nk-1]`:
        waves_sum.val_ptr()[nk + q] += sn;
        waves_sum.grad_ptr(0)[nk + q] += cs * ph_g[0];
        waves_sum.grad_ptr(1)[nk + q] += cs * ph_g[1];
        waves_sum.grad_ptr(2)[nk + q] += cs * ph_g[2];
        waves_sum.lap_ptr()[nk + q] += cs * ph_lap - sn * g2;
      }
    }
    core::jet::linear_jet(waves_sum, sigma_sq, nullptr, env_5p_out);
  }
}

}  // namespace

core::Tensor<double> make_pbc_kpoints(const double lattice_col_vecs[9],
                                      std::array<int, 2> nspins,
                                      std::size_t min_kpoints) {
  const std::size_t ne = static_cast<std::size_t>(nspins[0] + nspins[1]);
  if (min_kpoints == 0) {
    min_kpoints = ne;
  } else if (min_kpoints < ne) {
    throw std::invalid_argument("make_pbc_kpoints: min_kpoints must be >= num_electrons");
  }

  const LatticeSpec ls = LatticeSpec::from_lattice(lattice_col_vecs);
  constexpr double dk = 1.0 + 1e-5;
  const int max_k = static_cast<int>(std::pow(std::ceil(static_cast<double>(min_kpoints) * dk), 1.0 / 3.0));

  // Match Python `sorted(range(-max_k, max_k + 1), key=abs)`: `0, -1, 1, -2, 2, ...`
  std::vector<int> ord_1d;
  ord_1d.reserve(static_cast<std::size_t>(2 * max_k + 1));
  ord_1d.push_back(0);
  for (int k = 1; k <= max_k; ++k) {
    ord_1d.push_back(-k);
    ord_1d.push_back(+k);
  }

  struct KVec {
    double k[3];
    double norm;
    std::size_t orig_idx;
  };
  std::vector<KVec> candidates;
  candidates.reserve(ord_1d.size() * ord_1d.size() * ord_1d.size());

  // `kpoints = ordinals @ rec_lattice.T` where `rec_lattice = 2*pi*inv(lattice)`:
  std::size_t idx = 0;
  for (int nx : ord_1d) {
    for (int ny : ord_1d) {
      for (int nz : ord_1d) {
        const double n0 = static_cast<double>(nx);
        const double n1 = static_cast<double>(ny);
        const double n2 = static_cast<double>(nz);
        KVec kv{};
        for (int a = 0; a < 3; ++a) {
          kv.k[a] = n0 * ls.rec_lattice[3 * a + 0] +
                    n1 * ls.rec_lattice[3 * a + 1] +
                    n2 * ls.rec_lattice[3 * a + 2];
        }
        kv.norm = std::sqrt(kv.k[0] * kv.k[0] + kv.k[1] * kv.k[1] + kv.k[2] * kv.k[2]);
        kv.orig_idx = idx++;
        candidates.push_back(kv);
      }
    }
  }

  std::stable_sort(candidates.begin(), candidates.end(), [](const KVec& a, const KVec& b) {
    return a.norm < b.norm;
  });

  const double cutoff = candidates[min_kpoints - 1].norm * dk;
  std::size_t keep = 0;
  while (keep < candidates.size() && candidates[keep].norm <= cutoff) {
    ++keep;
  }

  core::Tensor<double> out({keep, 3}, false);
  for (std::size_t q = 0; q < keep; ++q) {
    out(q, 0) = candidates[q].k[0];
    out(q, 1) = candidates[q].k[1];
    out(q, 2) = candidates[q].k[2];
  }
  return out;
}

EnvelopeSpec EnvelopeSpec::build(const SystemSpec& sys,
                                 const EnvelopeConfig& cfg,
                                 std::size_t pre_orbital_dim,
                                 const std::vector<std::size_t>& spin_elec_counts,
                                 const std::vector<std::size_t>& spin_orb_dims,
                                 std::size_t& cur_offset,
                                 std::vector<ParamBlockMeta>& blocks,
                                 std::vector<double>& init_theta) {
  EnvelopeSpec spec;
  spec.cfg = cfg;
  spec.stage = stage_for(cfg.kind);
  spec.natoms = sys.num_atoms();
  spec.ndim = static_cast<std::size_t>(sys.ndim);
  const std::size_t na = spec.natoms;

  if (cfg.kind == EnvelopeKind::kPbcMultiwave) {
    if (!cfg.custom_kpoints.empty()) {
      spec.kpoints = cfg.custom_kpoints;
    } else {
      spec.kpoints = make_pbc_kpoints(sys.pbc.lattice.data(), sys.nspins, cfg.pbc_min_kpoints);
    }
  }

  auto add_diag_block = [&](const std::string& name,
                            std::vector<std::size_t> shape,
                            double fill_val,
                            std::size_t& out_off,
                            std::size_t& out_blk) {
    std::size_t sz = 1;
    for (std::size_t d : shape) sz *= d;
    out_off = cur_offset;
    out_blk = blocks.size();
    ParamBlockMeta b;
    b.name = name;
    b.offset = cur_offset;
    b.size = sz;
    b.weight_decay = false;
    b.kfac_type = ParamBlockType::Diagonal;
    b.shape = std::move(shape);
    blocks.push_back(std::move(b));
    init_theta.insert(init_theta.end(), sz, fill_val);
    cur_offset += sz;
  };

  auto add_full_sigma_block = [&](const std::string& name,
                                  std::size_t n_rep,
                                  std::size_t D_out,
                                  std::size_t& out_off,
                                  std::size_t& out_blk) {
    const std::size_t sz = 3 * 3 * na * D_out;
    out_off = cur_offset;
    out_blk = blocks.size();
    ParamBlockMeta b;
    b.name = name;
    b.offset = cur_offset;
    b.size = sz;
    b.in_dim = 3;
    b.out_dim = 3 * D_out;
    b.repeat_count = n_rep;
    b.weight_decay = false;
    b.kfac_type = ParamBlockType::QmcBlockedDense;
    b.shape = {3, 3, na, D_out};
    blocks.push_back(std::move(b));
    // Init: `tile(eye(3)[..., None, None], [1, 1, na, D_out])`
    for (int alpha = 0; alpha < 3; ++alpha) {
      for (int beta = 0; beta < 3; ++beta) {
        const double v = (alpha == beta) ? 1.0 : 0.0;
        init_theta.insert(init_theta.end(), na * D_out, v);
      }
    }
    cur_offset += sz;
  };

  if (spec.stage == EnvelopeApplyStage::kPreOrbital) {
    // Single dict `params['envelope']` across all `N_e` electrons:
    EnvelopeChannelMeta cm;
    cm.n_elec_ch = sys.num_electrons();
    cm.out_dim = pre_orbital_dim;
    if (cfg.kind == EnvelopeKind::kSto) {
      // JAX alphabetical order: `n`, `pi`, `sigma`
      add_diag_block("envelope/n", {na, pre_orbital_dim}, -50.0, cm.off_n, cm.blk_n);
      add_diag_block("envelope/pi", {na, pre_orbital_dim}, 0.0, cm.off_pi, cm.blk_pi);
      add_full_sigma_block("envelope/sigma", cm.n_elec_ch, pre_orbital_dim, cm.off_sigma, cm.blk_sigma);
    } else {
      // `kStoPoly`: `pi`, `sigma`
      add_diag_block("envelope/pi", {na, pre_orbital_dim, kStoMaxPolyOrder}, 0.0, cm.off_pi, cm.blk_pi);
      add_full_sigma_block("envelope/sigma", cm.n_elec_ch, pre_orbital_dim, cm.off_sigma, cm.blk_sigma);
    }
    spec.channels.push_back(cm);
    return spec;
  }

  // `PRE_DETERMINANT`: list of dicts over active spin channels `c = 0 .. C_spin - 1`
  const std::size_t nch = spin_orb_dims.size();
  spec.channels.resize(nch);
  for (std::size_t c = 0; c < nch; ++c) {
    EnvelopeChannelMeta& cm = spec.channels[c];
    cm.n_elec_ch = spin_elec_counts[c];
    cm.out_dim = spin_orb_dims[c];
    const std::string prefix = "envelope/" + std::to_string(c) + "/";

    switch (cfg.kind) {
      case EnvelopeKind::kNull:
        break;
      case EnvelopeKind::kIsotropic:
        add_diag_block(prefix + "pi", {na, cm.out_dim}, 1.0, cm.off_pi, cm.blk_pi);
        add_diag_block(prefix + "sigma", {na, cm.out_dim}, 1.0, cm.off_sigma, cm.blk_sigma);
        break;
      case EnvelopeKind::kBottleneck: {
        const std::size_t nenv = cfg.bottleneck_nenv;
        // Alphabetical: `pi`, `sigma`, `w`
        add_diag_block(prefix + "pi", {na, nenv}, 1.0, cm.off_pi, cm.blk_pi);
        add_diag_block(prefix + "sigma", {na, nenv}, 1.0, cm.off_sigma, cm.blk_sigma);
        cm.off_w = cur_offset;
        cm.blk_w = blocks.size();
        ParamBlockMeta bw;
        bw.name = prefix + "w";
        bw.offset = cur_offset;
        bw.size = nenv * cm.out_dim;
        bw.in_dim = nenv;
        bw.out_dim = cm.out_dim;
        bw.repeat_count = cm.n_elec_ch;
        bw.has_bias = false;
        bw.weight_decay = false;  // Envelope excluded from structural WD!
        bw.kfac_type = ParamBlockType::RepeatedDenseKronecker;
        bw.shape = {nenv, cm.out_dim};
        blocks.push_back(std::move(bw));
        init_theta.insert(init_theta.end(), nenv * cm.out_dim, 1.0 / static_cast<double>(nenv));
        cur_offset += nenv * cm.out_dim;
        break;
      }
      case EnvelopeKind::kDiagonal:
        add_diag_block(prefix + "pi", {na, cm.out_dim}, 1.0, cm.off_pi, cm.blk_pi);
        add_diag_block(prefix + "sigma", {na, 3, cm.out_dim}, 1.0, cm.off_sigma, cm.blk_sigma);
        break;
      case EnvelopeKind::kFull:
        add_diag_block(prefix + "pi", {na, cm.out_dim}, 1.0, cm.off_pi, cm.blk_pi);
        add_full_sigma_block(prefix + "sigma", cm.n_elec_ch, cm.out_dim, cm.off_sigma, cm.blk_sigma);
        break;
      case EnvelopeKind::kPbcMultiwave: {
        const std::size_t nk = spec.kpoints.dim(0);
        add_diag_block(prefix + "sigma", {2 * nk, cm.out_dim}, 0.0, cm.off_sigma, cm.blk_sigma);
        // Row `0` initialized to `1.0`:
        for (std::size_t m = 0; m < cm.out_dim; ++m) {
          init_theta[cm.off_sigma + m] = 1.0;
        }
        break;
      }
      default:
        break;
    }
  }
  return spec;
}

void eval_envelope_single_electron_row(const EnvelopeSpec& spec,
                                       std::size_t ch_idx,
                                       const double* theta,
                                       core::ConstMatrixView ae_e,
                                       const double* r_ae_e,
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

  if (spec.cfg.kind == EnvelopeKind::kIsotropic) {
    const double* pi = theta + cm.off_pi;
    const double* sigma = theta + cm.off_sigma;
    for (std::size_t I = 0; I < na; ++I) {
      const double r = r_ae_e[I];
      const double* pi_I = pi + I * D_out;
      const double* sig_I = sigma + I * D_out;
      for (std::size_t m = 0; m < D_out; ++m) {
        env_row_out[m] += pi_I[m] * std::exp(-sig_I[m] * r);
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
      const double r = r_ae_e[I];
      for (std::size_t b = 0; b < nenv; ++b) {
        bn[b] += pi[I * nenv + b] * std::exp(-sigma[I * nenv + b] * r);
      }
    }
    core::linalg::gemv(core::linalg::Transpose::kTrans, nenv, D_out, 1.0, w, D_out, bn, 0.0, env_row_out);
    return;
  }

  if (spec.cfg.kind == EnvelopeKind::kDiagonal) {
    const double* pi = theta + cm.off_pi;
    const double* sigma = theta + cm.off_sigma;
    for (std::size_t I = 0; I < na; ++I) {
      const double ux = ae_e(I, 0), uy = ae_e(I, 1), uz = ae_e(I, 2);
      const double* s0 = sigma + (I * 3 + 0) * D_out;
      const double* s1 = sigma + (I * 3 + 1) * D_out;
      const double* s2 = sigma + (I * 3 + 2) * D_out;
      const double* pi_I = pi + I * D_out;
      for (std::size_t m = 0; m < D_out; ++m) {
        const double vx = ux * s0[m], vy = uy * s1[m], vz = uz * s2[m];
        const double r = std::sqrt(vx * vx + vy * vy + vz * vz);
        env_row_out[m] += pi_I[m] * std::exp(-r);
      }
    }
    return;
  }

  if (spec.cfg.kind == EnvelopeKind::kFull ||
      spec.cfg.kind == EnvelopeKind::kSto ||
      spec.cfg.kind == EnvelopeKind::kStoPoly) {
    const double* pi = theta + cm.off_pi;
    const double* sigma = theta + cm.off_sigma;
    const double* n_param = (spec.cfg.kind == EnvelopeKind::kSto) ? (theta + cm.off_n) : nullptr;
    core::ArenaScope scope(arena);
    double* u0 = arena.alloc<double>(D_out);
    double* u1 = arena.alloc<double>(D_out);
    double* u2 = arena.alloc<double>(D_out);

    for (std::size_t I = 0; I < na; ++I) {
      const double ux = ae_e(I, 0), uy = ae_e(I, 1), uz = ae_e(I, 2);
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
      if (spec.cfg.kind == EnvelopeKind::kFull) {
        const double* pi_I = pi + I * D_out;
        for (std::size_t m = 0; m < D_out; ++m) {
          const double r = std::sqrt(u0[m] * u0[m] + u1[m] * u1[m] + u2[m] * u2[m]);
          env_row_out[m] += pi_I[m] * std::exp(-r);
        }
      } else if (spec.cfg.kind == EnvelopeKind::kSto) {
        const double* pi_I = pi + I * D_out;
        const double* n_I = n_param + I * D_out;
        for (std::size_t m = 0; m < D_out; ++m) {
          if (pi_I[m] == 0.0) continue;
          const double r = std::max(std::sqrt(u0[m] * u0[m] + u1[m] * u1[m] + u2[m] * u2[m]), 1e-30);
          env_row_out[m] += pi_I[m] * std::exp(-r + std::exp(n_I[m]) * std::log(r));
        }
      } else {
        const double* pi_I = pi + I * D_out * kStoMaxPolyOrder;
        for (std::size_t m = 0; m < D_out; ++m) {
          const double r = std::sqrt(u0[m] * u0[m] + u1[m] * u1[m] + u2[m] * u2[m]);
          const double* c = pi_I + m * kStoMaxPolyOrder;
          const double P = (((c[4] * r + c[3]) * r + c[2]) * r + c[1]) * r + c[0];
          env_row_out[m] += std::exp(-r) * P;
        }
      }
    }
    return;
  }

  if (spec.cfg.kind == EnvelopeKind::kPbcMultiwave) {
    const std::size_t nk = spec.kpoints.dim(0);
    const double* sigma = theta + cm.off_sigma;
    core::ArenaScope scope(arena);
    double* waves = arena.alloc_zero<double>(2 * nk);
    for (std::size_t I = 0; I < na; ++I) {
      const double ux = ae_e(I, 0), uy = ae_e(I, 1), uz = ae_e(I, 2);
      for (std::size_t q = 0; q < nk; ++q) {
        const double ph = spec.kpoints(q, 0) * ux + spec.kpoints(q, 1) * uy + spec.kpoints(q, 2) * uz;
        waves[q] += std::cos(ph);
        waves[nk + q] += std::sin(ph);
      }
    }
    for (std::size_t q = 0; q < 2 * nk; ++q) {
      const double wq = waves[q];
      const double* sq = sigma + q * D_out;
      for (std::size_t m = 0; m < D_out; ++m) {
        env_row_out[m] += wq * (sq[m] * sq[m]);
      }
    }
  }
}

void eval_envelope_channel_primal(const EnvelopeSpec& spec,
                                  std::size_t ch_idx,
                                  const double* theta,
                                  core::ConstTensorView ae_ch,
                                  core::ConstMatrixView r_ae_ch,
                                  core::MatrixView<double> env_out,
                                  core::Arena& arena) {
  const EnvelopeChannelMeta& cm = spec.channels[ch_idx];
  const std::size_t n_el = env_out.rows();
  assert(env_out.cols() == cm.out_dim);
  (void)cm;
  for (std::size_t i = 0; i < n_el; ++i) {
    core::ConstMatrixView ae_i(ae_ch.data() + i * spec.natoms * 3, spec.natoms, 3);
    eval_envelope_single_electron_row(
        spec, ch_idx, theta, ae_i, r_ae_ch.row_ptr(i), env_out.row_ptr(i), arena);
  }
}

void fuse_envelope_electron_jet_sparse(const EnvelopeSpec& spec,
                                       std::size_t ch_idx,
                                       const double* theta,
                                       std::size_t i_local,
                                       std::size_t i_global,
                                       core::jet::ConstJetView ae_loc_5p,
                                       core::jet::ConstJetView rae_loc_5p,
                                       bool complex_interleaved,
                                       core::jet::JetView<double> target_jet,
                                       core::Arena& arena) {
  if (spec.cfg.kind == EnvelopeKind::kNull) return;

  const EnvelopeChannelMeta& cm = spec.channels[ch_idx];
  const std::size_t D_out = cm.out_dim;
  const std::size_t D_coord = target_jet.coord_dim();
  const std::size_t d_self = 3 * i_global;
  assert(d_self + 3 <= D_coord);
  assert(target_jet.channels() == (complex_interleaved ? 2 * D_out : D_out));

  core::ArenaScope scope(arena);
  core::jet::JetView<double> env_5p = core::jet::make_arena_jet(arena, 3, 1, D_out, false);
  eval_envelope_5plane_jet(spec, ch_idx, theta, ae_loc_5p, rae_loc_5p, env_5p, arena);

  const double* E = env_5p.val_ptr();
  const double* Eg0 = env_5p.grad_ptr(0);
  const double* Eg1 = env_5p.grad_ptr(1);
  const double* Eg2 = env_5p.grad_ptr(2);
  const double* Elap = env_5p.lap_ptr();

  double* phi_val = target_jet.val_matrix().row_ptr(i_local);
  double* phi_lap = target_jet.lap_matrix().row_ptr(i_local);
  double* phi_gs0 = target_jet.grad_matrix(d_self + 0).row_ptr(i_local);
  double* phi_gs1 = target_jet.grad_matrix(d_self + 1).row_ptr(i_local);
  double* phi_gs2 = target_jet.grad_matrix(d_self + 2).row_ptr(i_local);

  if (!complex_interleaved) {
    // 1. Laplacian + self-coordinate gradients (uses unscaled `phi_val` and `phi_gs*`):
    for (std::size_t m = 0; m < D_out; ++m) {
      const double pv = phi_val[m];
      const double pg0 = phi_gs0[m], pg1 = phi_gs1[m], pg2 = phi_gs2[m];
      const double em = E[m];
      phi_lap[m] = phi_lap[m] * em + pv * Elap[m] + 2.0 * (pg0 * Eg0[m] + pg1 * Eg1[m] + pg2 * Eg2[m]);
      phi_gs0[m] = pg0 * em + pv * Eg0[m];
      phi_gs1[m] = pg1 * em + pv * Eg1[m];
      phi_gs2[m] = pg2 * em + pv * Eg2[m];
      phi_val[m] = pv * em;
    }
    // 2. All other coordinate gradients `d != d_self .. d_self+2`: pure scalar scale by `E[m]`!
    for (std::size_t d = 0; d < D_coord; ++d) {
      if (d >= d_self && d < d_self + 3) continue;
      double* gd = target_jet.grad_matrix(d).row_ptr(i_local);
      for (std::size_t m = 0; m < D_out; ++m) {
        gd[m] *= E[m];
      }
    }
  } else {
    for (std::size_t m = 0; m < D_out; ++m) {
      const double em = E[m], eg0 = Eg0[m], eg1 = Eg1[m], eg2 = Eg2[m], el = Elap[m];
      for (std::size_t ri = 0; ri < 2; ++ri) {
        const std::size_t c = 2 * m + ri;
        const double pv = phi_val[c];
        const double pg0 = phi_gs0[c], pg1 = phi_gs1[c], pg2 = phi_gs2[c];
        phi_lap[c] = phi_lap[c] * em + pv * el + 2.0 * (pg0 * eg0 + pg1 * eg1 + pg2 * eg2);
        phi_gs0[c] = pg0 * em + pv * eg0;
        phi_gs1[c] = pg1 * em + pv * eg1;
        phi_gs2[c] = pg2 * em + pv * eg2;
        phi_val[c] = pv * em;
      }
    }
    for (std::size_t d = 0; d < D_coord; ++d) {
      if (d >= d_self && d < d_self + 3) continue;
      double* gd = target_jet.grad_matrix(d).row_ptr(i_local);
      for (std::size_t m = 0; m < D_out; ++m) {
        const double em = E[m];
        gd[2 * m + 0] *= em;
        gd[2 * m + 1] *= em;
      }
    }
  }
}

void eval_envelope_channel_vjp(const EnvelopeSpec& spec,
                               std::size_t ch_idx,
                               const double* theta,
                               core::ConstTensorView ae_ch,
                               core::ConstMatrixView r_ae_ch,
                               core::ConstMatrixView X_pre_env,
                               core::ConstMatrixView dY_re,
                               core::ConstMatrixView dY_im,
                               bool complex_interleaved,
                               core::MatrixView<double> dX_re_out,
                               core::MatrixView<double> dX_im_out,
                               double* dtheta_re,
                               double* dtheta_im,
                               KfacBlockAccumulator* kfac_acc,
                               core::Arena& arena) {
  const EnvelopeChannelMeta& cm = spec.channels[ch_idx];
  const std::size_t n_el = X_pre_env.rows();
  const std::size_t D_out = cm.out_dim;
  const std::size_t na = spec.natoms;
  const bool has_im = !dY_im.empty();

  if (spec.cfg.kind == EnvelopeKind::kNull) {
    for (std::size_t i = 0; i < n_el; ++i) {
      std::memcpy(dX_re_out.row_ptr(i), dY_re.row_ptr(i), X_pre_env.cols() * sizeof(double));
      if (has_im && !dX_im_out.empty()) {
        std::memcpy(dX_im_out.row_ptr(i), dY_im.row_ptr(i), X_pre_env.cols() * sizeof(double));
      }
    }
    return;
  }

  core::ArenaScope scope(arena);
  core::MatrixView<double> env_mat = core::make_arena_matrix<double>(arena, n_el, D_out, false);
  eval_envelope_channel_primal(spec, ch_idx, theta, ae_ch, r_ae_ch, env_mat, arena);

  // `dEnv_re` (and `dEnv_im`): `[n_el, D_out]` sensitivity `dL / d(env[i, m])`
  core::MatrixView<double> dEnv_re = core::make_arena_matrix<double>(arena, n_el, D_out, true);
  core::MatrixView<double> dEnv_im =
      has_im ? core::make_arena_matrix<double>(arena, n_el, D_out, true) : core::MatrixView<double>{};

  for (std::size_t i = 0; i < n_el; ++i) {
    const double* e_row = env_mat.row_ptr(i);
    const double* x_row = X_pre_env.row_ptr(i);
    const double* dy_r = dY_re.row_ptr(i);
    double* dx_r = dX_re_out.row_ptr(i);
    if (!complex_interleaved) {
      for (std::size_t m = 0; m < D_out; ++m) {
        dx_r[m] = dy_r[m] * e_row[m];
        dEnv_re(i, m) = dy_r[m] * x_row[m];
      }
      if (has_im) {
        const double* dy_i = dY_im.row_ptr(i);
        double* dx_i = dX_im_out.row_ptr(i);
        for (std::size_t m = 0; m < D_out; ++m) {
          dx_i[m] = dy_i[m] * e_row[m];
          dEnv_im(i, m) = dy_i[m] * x_row[m];
        }
      }
    } else {
      for (std::size_t m = 0; m < D_out; ++m) {
        const double em = e_row[m];
        dx_r[2 * m + 0] = dy_r[2 * m + 0] * em;
        dx_r[2 * m + 1] = dy_r[2 * m + 1] * em;
        dEnv_re(i, m) = dy_r[2 * m + 0] * x_row[2 * m + 0] + dy_r[2 * m + 1] * x_row[2 * m + 1];
      }
      if (has_im) {
        const double* dy_i = dY_im.row_ptr(i);
        double* dx_i = dX_im_out.row_ptr(i);
        for (std::size_t m = 0; m < D_out; ++m) {
          const double em = e_row[m];
          dx_i[2 * m + 0] = dy_i[2 * m + 0] * em;
          dx_i[2 * m + 1] = dy_i[2 * m + 1] * em;
          dEnv_im(i, m) = dy_i[2 * m + 0] * x_row[2 * m + 0] + dy_i[2 * m + 1] * x_row[2 * m + 1];
        }
      }
    }
  }

  auto commit_diag = [&](std::size_t off, std::size_t blk, const double* g_re, const double* g_im, std::size_t sz) {
    if (dtheta_re != nullptr) core::linalg::axpy(sz, 1.0, g_re, dtheta_re + off);
    if (has_im && dtheta_im != nullptr && g_im != nullptr) core::linalg::axpy(sz, 1.0, g_im, dtheta_im + off);
    if (kfac_acc != nullptr) kfac_acc->accumulate_diagonal(blk, g_re, has_im ? g_im : nullptr, sz);
  };

  if (spec.cfg.kind == EnvelopeKind::kIsotropic) {
    const double* pi = theta + cm.off_pi;
    const double* sigma = theta + cm.off_sigma;
    const std::size_t sz = na * D_out;
    double* dpi_r = arena.alloc_zero<double>(sz);
    double* dsig_r = arena.alloc_zero<double>(sz);
    double* dpi_i = has_im ? arena.alloc_zero<double>(sz) : nullptr;
    double* dsig_i = has_im ? arena.alloc_zero<double>(sz) : nullptr;

    for (std::size_t i = 0; i < n_el; ++i) {
      for (std::size_t I = 0; I < na; ++I) {
        const double r = r_ae_ch(i, I);
        for (std::size_t m = 0; m < D_out; ++m) {
          const std::size_t idx = I * D_out + m;
          const double ex = std::exp(-sigma[idx] * r);
          const double dr = dEnv_re(i, m);
          dpi_r[idx] += dr * ex;
          dsig_r[idx] += -dr * pi[idx] * r * ex;
          if (has_im) {
            const double di = dEnv_im(i, m);
            dpi_i[idx] += di * ex;
            dsig_i[idx] += -di * pi[idx] * r * ex;
          }
        }
      }
    }
    commit_diag(cm.off_pi, cm.blk_pi, dpi_r, dpi_i, sz);
    commit_diag(cm.off_sigma, cm.blk_sigma, dsig_r, dsig_i, sz);
    return;
  }

  if (spec.cfg.kind == EnvelopeKind::kBottleneck) {
    const std::size_t nenv = spec.cfg.bottleneck_nenv;
    const double* pi = theta + cm.off_pi;
    const double* sigma = theta + cm.off_sigma;
    const double* w = theta + cm.off_w;

    core::MatrixView<double> bn_mat = core::make_arena_matrix<double>(arena, n_el, nenv, true);
    for (std::size_t i = 0; i < n_el; ++i) {
      for (std::size_t I = 0; I < na; ++I) {
        const double r = r_ae_ch(i, I);
        for (std::size_t b = 0; b < nenv; ++b) {
          bn_mat(i, b) += pi[I * nenv + b] * std::exp(-sigma[I * nenv + b] * r);
        }
      }
    }

    core::MatrixView<double> dBn_re = core::make_arena_matrix<double>(arena, n_el, nenv, false);
    core::MatrixView<double> dW_re =
        (dtheta_re != nullptr) ? core::MatrixView<double>(dtheta_re + cm.off_w, nenv, D_out)
                               : core::MatrixView<double>{};
    core::vjp::linear_vjp(bn_mat, core::ConstMatrixView(w, nenv, D_out), dEnv_re, dBn_re, dW_re, nullptr, true, false);

    core::MatrixView<double> dBn_im{};
    if (has_im) {
      dBn_im = core::make_arena_matrix<double>(arena, n_el, nenv, false);
      core::MatrixView<double> dW_im =
          (dtheta_im != nullptr) ? core::MatrixView<double>(dtheta_im + cm.off_w, nenv, D_out)
                                 : core::MatrixView<double>{};
      core::vjp::linear_vjp(bn_mat, core::ConstMatrixView(w, nenv, D_out), dEnv_im, dBn_im, dW_im, nullptr, true, false);
    }
    if (kfac_acc != nullptr) {
      kfac_acc->accumulate_dense(cm.blk_w, bn_mat, false, dEnv_re, dEnv_im);
    }

    const std::size_t sz = na * nenv;
    double* dpi_r = arena.alloc_zero<double>(sz);
    double* dsig_r = arena.alloc_zero<double>(sz);
    double* dpi_i = has_im ? arena.alloc_zero<double>(sz) : nullptr;
    double* dsig_i = has_im ? arena.alloc_zero<double>(sz) : nullptr;
    for (std::size_t i = 0; i < n_el; ++i) {
      for (std::size_t I = 0; I < na; ++I) {
        const double r = r_ae_ch(i, I);
        for (std::size_t b = 0; b < nenv; ++b) {
          const std::size_t idx = I * nenv + b;
          const double ex = std::exp(-sigma[idx] * r);
          dpi_r[idx] += dBn_re(i, b) * ex;
          dsig_r[idx] += -dBn_re(i, b) * pi[idx] * r * ex;
          if (has_im) {
            dpi_i[idx] += dBn_im(i, b) * ex;
            dsig_i[idx] += -dBn_im(i, b) * pi[idx] * r * ex;
          }
        }
      }
    }
    commit_diag(cm.off_pi, cm.blk_pi, dpi_r, dpi_i, sz);
    commit_diag(cm.off_sigma, cm.blk_sigma, dsig_r, dsig_i, sz);
    return;
  }

  if (spec.cfg.kind == EnvelopeKind::kDiagonal) {
    const double* pi = theta + cm.off_pi;
    const double* sigma = theta + cm.off_sigma;
    const std::size_t sz_pi = na * D_out;
    const std::size_t sz_sig = na * 3 * D_out;
    double* dpi_r = arena.alloc_zero<double>(sz_pi);
    double* dsig_r = arena.alloc_zero<double>(sz_sig);
    double* dpi_i = has_im ? arena.alloc_zero<double>(sz_pi) : nullptr;
    double* dsig_i = has_im ? arena.alloc_zero<double>(sz_sig) : nullptr;

    for (std::size_t i = 0; i < n_el; ++i) {
      for (std::size_t I = 0; I < na; ++I) {
        const double ux = ae_ch(i, I, 0), uy = ae_ch(i, I, 1), uz = ae_ch(i, I, 2);
        const double* s0 = sigma + (I * 3 + 0) * D_out;
        const double* s1 = sigma + (I * 3 + 1) * D_out;
        const double* s2 = sigma + (I * 3 + 2) * D_out;
        for (std::size_t m = 0; m < D_out; ++m) {
          const double vx = ux * s0[m], vy = uy * s1[m], vz = uz * s2[m];
          const double r = std::sqrt(vx * vx + vy * vy + vz * vz);
          const double ex = std::exp(-r);
          const double inv_r = (r > 1e-30) ? (1.0 / r) : 0.0;
          const std::size_t ipi = I * D_out + m;
          const double dr = dEnv_re(i, m);
          dpi_r[ipi] += dr * ex;
          const double coeff_r = -dr * pi[ipi] * ex * inv_r;
          dsig_r[(I * 3 + 0) * D_out + m] += coeff_r * vx * ux;
          dsig_r[(I * 3 + 1) * D_out + m] += coeff_r * vy * uy;
          dsig_r[(I * 3 + 2) * D_out + m] += coeff_r * vz * uz;
          if (has_im) {
            const double di = dEnv_im(i, m);
            dpi_i[ipi] += di * ex;
            const double coeff_i = -di * pi[ipi] * ex * inv_r;
            dsig_i[(I * 3 + 0) * D_out + m] += coeff_i * vx * ux;
            dsig_i[(I * 3 + 1) * D_out + m] += coeff_i * vy * uy;
            dsig_i[(I * 3 + 2) * D_out + m] += coeff_i * vz * uz;
          }
        }
      }
    }
    commit_diag(cm.off_pi, cm.blk_pi, dpi_r, dpi_i, sz_pi);
    commit_diag(cm.off_sigma, cm.blk_sigma, dsig_r, dsig_i, sz_sig);
    return;
  }

  if (spec.cfg.kind == EnvelopeKind::kFull ||
      spec.cfg.kind == EnvelopeKind::kSto ||
      spec.cfg.kind == EnvelopeKind::kStoPoly) {
    const double* pi = theta + cm.off_pi;
    const double* sigma = theta + cm.off_sigma;
    const double* n_param = (spec.cfg.kind == EnvelopeKind::kSto) ? (theta + cm.off_n) : nullptr;

    const std::size_t sz_pi =
        (spec.cfg.kind == EnvelopeKind::kStoPoly) ? (na * D_out * kStoMaxPolyOrder) : (na * D_out);
    const std::size_t sz_sig = 3 * 3 * na * D_out;
    const std::size_t sz_n = (spec.cfg.kind == EnvelopeKind::kSto) ? (na * D_out) : 0;

    double* dpi_r = arena.alloc_zero<double>(sz_pi);
    double* dsig_r = arena.alloc_zero<double>(sz_sig);
    double* dn_r = (sz_n > 0) ? arena.alloc_zero<double>(sz_n) : nullptr;
    double* dpi_i = has_im ? arena.alloc_zero<double>(sz_pi) : nullptr;
    double* dsig_i = has_im ? arena.alloc_zero<double>(sz_sig) : nullptr;
    double* dn_i = (has_im && sz_n > 0) ? arena.alloc_zero<double>(sz_n) : nullptr;

    double* u0 = arena.alloc<double>(D_out);
    double* u1 = arena.alloc<double>(D_out);
    double* u2 = arena.alloc<double>(D_out);

    for (std::size_t I = 0; I < na; ++I) {
      // Optional `QmcBlockedDense` KFAC cotangent buffer `[n_el, 3 * D_out]` for atom `I`:
      core::MatrixView<double> ae_atom =
          (kfac_acc != nullptr) ? core::make_arena_matrix<double>(arena, n_el, 3, false)
                                : core::MatrixView<double>{};
      core::MatrixView<double> dU_re =
          (kfac_acc != nullptr) ? core::make_arena_matrix<double>(arena, n_el, 3 * D_out, true)
                                : core::MatrixView<double>{};
      core::MatrixView<double> dU_im =
          (kfac_acc != nullptr && has_im) ? core::make_arena_matrix<double>(arena, n_el, 3 * D_out, true)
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
        const double ux = ae_ch(i, I, 0), uy = ae_ch(i, I, 1), uz = ae_ch(i, I, 2);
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
          double df_dr = 0.0;
          const double dr_in = dEnv_re(i, m);
          const double di_in = has_im ? dEnv_im(i, m) : 0.0;

          if (spec.cfg.kind == EnvelopeKind::kFull) {
            const std::size_t ipi = I * D_out + m;
            const double ex = std::exp(-r);
            dpi_r[ipi] += dr_in * ex;
            if (has_im) dpi_i[ipi] += di_in * ex;
            df_dr = -pi[ipi] * ex;
          } else if (spec.cfg.kind == EnvelopeKind::kSto) {
            const std::size_t ipi = I * D_out + m;
            const double r_safe = std::max(r, 1e-30);
            const double nu = std::exp(n_param[ipi]);
            const double lnr = std::log(r_safe);
            const double ex = std::exp(-r_safe + nu * lnr);
            dpi_r[ipi] += dr_in * ex;
            dn_r[ipi] += dr_in * pi[ipi] * ex * nu * lnr;
            if (has_im) {
              dpi_i[ipi] += di_in * ex;
              dn_i[ipi] += di_in * pi[ipi] * ex * nu * lnr;
            }
            df_dr = pi[ipi] * ex * (-1.0 + nu / r_safe);
          } else {
            const std::size_t c_off = (I * D_out + m) * kStoMaxPolyOrder;
            const double* c = pi + c_off;
            const double ex = std::exp(-r);
            double rp = 1.0;
            for (std::size_t p = 0; p < kStoMaxPolyOrder; ++p) {
              dpi_r[c_off + p] += dr_in * ex * rp;
              if (has_im) dpi_i[c_off + p] += di_in * ex * rp;
              rp *= r;
            }
            const double P = (((c[4] * r + c[3]) * r + c[2]) * r + c[1]) * r + c[0];
            const double dP = ((4.0 * c[4] * r + 3.0 * c[3]) * r + 2.0 * c[2]) * r + c[1];
            df_dr = ex * (dP - P);
          }

          const double um[3] = {u0[m], u1[m], u2[m]};
          const double scale_r = dr_in * df_dr * inv_r;
          const double scale_i = di_in * df_dr * inv_r;
          for (int beta = 0; beta < 3; ++beta) {
            const double du_r = scale_r * um[beta];
            const double du_i = scale_i * um[beta];
            if (kfac_acc != nullptr) {
              dU_re(i, beta * D_out + m) = du_r;
              if (has_im) dU_im(i, beta * D_out + m) = du_i;
            }
            for (int alpha = 0; alpha < 3; ++alpha) {
              const std::size_t isig = ((alpha * 3 + beta) * na + I) * D_out + m;
              dsig_r[isig] += u_vec[alpha] * du_r;
              if (has_im) dsig_i[isig] += u_vec[alpha] * du_i;
            }
          }
        }
      }

      if (kfac_acc != nullptr) {
        kfac_acc->accumulate_qmc_blocked_dense(cm.blk_sigma, I, ae_atom, dU_re, dU_im);
      }
    }

    if (sz_n > 0) commit_diag(cm.off_n, cm.blk_n, dn_r, dn_i, sz_n);
    commit_diag(cm.off_pi, cm.blk_pi, dpi_r, dpi_i, sz_pi);
    if (dtheta_re != nullptr) core::linalg::axpy(sz_sig, 1.0, dsig_r, dtheta_re + cm.off_sigma);
    if (has_im && dtheta_im != nullptr) core::linalg::axpy(sz_sig, 1.0, dsig_i, dtheta_im + cm.off_sigma);
    return;
  }

  if (spec.cfg.kind == EnvelopeKind::kPbcMultiwave) {
    const std::size_t nk = spec.kpoints.dim(0);
    const double* sigma = theta + cm.off_sigma;
    const std::size_t sz = 2 * nk * D_out;
    double* dsig_r = arena.alloc_zero<double>(sz);
    double* dsig_i = has_im ? arena.alloc_zero<double>(sz) : nullptr;
    double* waves = arena.alloc<double>(2 * nk);

    for (std::size_t i = 0; i < n_el; ++i) {
      std::memset(waves, 0, 2 * nk * sizeof(double));
      for (std::size_t I = 0; I < na; ++I) {
        const double ux = ae_ch(i, I, 0), uy = ae_ch(i, I, 1), uz = ae_ch(i, I, 2);
        for (std::size_t q = 0; q < nk; ++q) {
          const double ph = spec.kpoints(q, 0) * ux + spec.kpoints(q, 1) * uy + spec.kpoints(q, 2) * uz;
          waves[q] += std::cos(ph);
          waves[nk + q] += std::sin(ph);
        }
      }
      // `env = waves @ (sigma ** 2.0)` -> `d/dsigma = 2 * sigma * (waves^T @ dEnv)`
      for (std::size_t q = 0; q < 2 * nk; ++q) {
        const double wq = 2.0 * waves[q];
        for (std::size_t m = 0; m < D_out; ++m) {
          const std::size_t idx = q * D_out + m;
          dsig_r[idx] += wq * sigma[idx] * dEnv_re(i, m);
          if (has_im) dsig_i[idx] += wq * sigma[idx] * dEnv_im(i, m);
        }
      }
    }
    commit_diag(cm.off_sigma, cm.blk_sigma, dsig_r, dsig_i, sz);
  }
}

}  // namespace ferminet::net
