#include "ferminet/net/jastrow.hpp"

#include <cmath>

namespace ferminet::net {

namespace {

constexpr double kTwoPi = 6.283185307179586476925286766559;
constexpr double kCuspPar3D = 0.25;  // 1 / (ndim + 1) for ndim = 3
constexpr double kCuspAnti3D = 0.50; // 1 / (ndim - 1) for ndim = 3

inline double pair_dist(const JastrowSpec& spec,
                        double vx,
                        double vy,
                        double vz) noexcept {
  if (!spec.pbc_enabled) {
    return std::sqrt(vx * vx + vy * vy + vz * vz);
  }
  double s[3];
  for (int m = 0; m < 3; ++m) {
    s[m] = spec.inv_lattice[3 * m + 0] * vx +
           spec.inv_lattice[3 * m + 1] * vy +
           spec.inv_lattice[3 * m + 2] * vz;
  }
  return pbc_periodic_norm_3d(spec.metric.data(), s);
}

}  // namespace

JastrowSpec JastrowSpec::build(const SystemSpec& sys,
                               JastrowKind kind,
                               std::size_t& cur_offset,
                               std::vector<ParamBlockMeta>& blocks,
                               std::vector<double>& init_theta,
                               double spatial_cusp) {
  JastrowSpec spec;
  spec.kind = kind;
  spec.n_alpha = sys.n_alpha();
  spec.n_beta = sys.n_beta();
  spec.nelec = sys.num_electrons();
  spec.pbc_enabled = sys.pbc.enabled;
  spec.spatial_cusp = spatial_cusp;
  if (sys.pbc.enabled) {
    spec.inv_lattice = sys.pbc.inv_lattice;
    for (int m = 0; m < 3; ++m) {
      for (int n = 0; n < 3; ++n) {
        double sum = 0.0;
        for (int k = 0; k < 3; ++k) {
          sum += sys.pbc.lattice[3 * k + m] * sys.pbc.lattice[3 * k + n];
        }
        spec.metric[3 * m + n] = sum;
      }
    }
  }
  if (kind == JastrowKind::kNone) {
    return spec;
  }

  if (kind == JastrowKind::kSpatialEE) {
    spec.off_ee_iso = cur_offset;
    spec.block_idx_ee_iso = blocks.size();
    ParamBlockMeta b;
    b.name = "jastrow/ee_iso";
    b.offset = cur_offset;
    b.size = 1;
    b.weight_decay = false;
    b.kfac_type = ParamBlockType::Diagonal;
    b.shape = {1};
    blocks.push_back(std::move(b));
    init_theta.push_back(1.0);
    cur_offset += 1;
    return spec;
  }

  // JAX alphabetical leaf order inside `params['jastrow']`: `ee_anti` then `ee_par`!
  spec.off_ee_anti = cur_offset;
  spec.block_idx_ee_anti = blocks.size();
  {
    ParamBlockMeta b;
    b.name = "jastrow/ee_anti";
    b.offset = cur_offset;
    b.size = 1;
    b.weight_decay = false;
    b.kfac_type = ParamBlockType::Diagonal;
    b.shape = {1};
    blocks.push_back(std::move(b));
    init_theta.push_back(1.0);
    cur_offset += 1;
  }

  spec.off_ee_par = cur_offset;
  spec.block_idx_ee_par = blocks.size();
  {
    ParamBlockMeta b;
    b.name = "jastrow/ee_par";
    b.offset = cur_offset;
    b.size = 1;
    b.weight_decay = false;
    b.kfac_type = ParamBlockType::Diagonal;
    b.shape = {1};
    blocks.push_back(std::move(b));
    init_theta.push_back(1.0);
    cur_offset += 1;
  }

  return spec;
}

double eval_jastrow_primal(const JastrowSpec& spec,
                           const double* theta,
                           const RawCoordFeatures& raw) noexcept {
  if (spec.kind == JastrowKind::kNone || spec.nelec < 2) {
    return 0.0;
  }
  if (spec.kind == JastrowKind::kSpatialEE) {
    const double a = std::abs(theta[spec.off_ee_iso]);
    const double num = -spec.spatial_cusp * a * a;
    double j_iso = 0.0;
    for (std::size_t i = 0; i < spec.nelec; ++i) {
      for (std::size_t j = i + 1; j < spec.nelec; ++j) {
        const double r = spec.pbc_enabled
                             ? pair_dist(spec, raw.ee(i, j, 0), raw.ee(i, j, 1), raw.ee(i, j, 2))
                             : raw.r_ee(i, j);
        j_iso += num / (a + r);
      }
    }
    return j_iso;
  }
  const double a_anti = std::abs(theta[spec.off_ee_anti]);
  const double a_par = std::abs(theta[spec.off_ee_par]);
  const double num_par = -kCuspPar3D * a_par * a_par;
  const double num_anti = -kCuspAnti3D * a_anti * a_anti;

  double j_par = 0.0;
  double j_anti = 0.0;
  for (std::size_t i = 0; i < spec.nelec; ++i) {
    const bool i_up = (i < spec.n_alpha);
    for (std::size_t j = i + 1; j < spec.nelec; ++j) {
      const bool j_up = (j < spec.n_alpha);
      const double r = spec.pbc_enabled
                           ? pair_dist(spec, raw.ee(i, j, 0), raw.ee(i, j, 1), raw.ee(i, j, 2))
                           : raw.r_ee(i, j);
      if (i_up == j_up) {
        j_par += num_par / (a_par + r);
      } else {
        j_anti += num_anti / (a_anti + r);
      }
    }
  }
  return j_anti + j_par;
}

double eval_jastrow_single_electron_delta(const JastrowSpec& spec,
                                          const double* theta,
                                          const double* r_e_new,
                                          const double* r_e_old,
                                          core::ConstMatrixView R_base_ne3,
                                          std::size_t elec_idx) noexcept {
  if (spec.kind == JastrowKind::kNone || spec.nelec < 2) {
    return 0.0;
  }
  if (spec.kind == JastrowKind::kSpatialEE) {
    const double a = std::abs(theta[spec.off_ee_iso]);
    const double num = -spec.spatial_cusp * a * a;
    double delta = 0.0;
    for (std::size_t j = 0; j < spec.nelec; ++j) {
      if (j == elec_idx) continue;
      const double r_new = pair_dist(
          spec, R_base_ne3(j, 0) - r_e_new[0], R_base_ne3(j, 1) - r_e_new[1], R_base_ne3(j, 2) - r_e_new[2]);
      const double r_old = pair_dist(
          spec, R_base_ne3(j, 0) - r_e_old[0], R_base_ne3(j, 1) - r_e_old[1], R_base_ne3(j, 2) - r_e_old[2]);
      delta += (num / (a + r_new)) - (num / (a + r_old));
    }
    return delta;
  }
  const double a_anti = std::abs(theta[spec.off_ee_anti]);
  const double a_par = std::abs(theta[spec.off_ee_par]);
  const bool e_up = (elec_idx < spec.n_alpha);

  double delta = 0.0;
  for (std::size_t j = 0; j < spec.nelec; ++j) {
    if (j == elec_idx) continue;
    const bool same_spin = ((j < spec.n_alpha) == e_up);
    const double alpha = same_spin ? a_par : a_anti;
    const double cusp = same_spin ? kCuspPar3D : kCuspAnti3D;
    const double num = -cusp * alpha * alpha;

    const double r_new = pair_dist(
        spec, R_base_ne3(j, 0) - r_e_new[0], R_base_ne3(j, 1) - r_e_new[1], R_base_ne3(j, 2) - r_e_new[2]);
    const double r_old = pair_dist(
        spec, R_base_ne3(j, 0) - r_e_old[0], R_base_ne3(j, 1) - r_e_old[1], R_base_ne3(j, 2) - r_e_old[2]);

    delta += (num / (alpha + r_new)) - (num / (alpha + r_old));
  }
  return delta;
}

std::pair<double, double> eval_jastrow_jet_accum(const JastrowSpec& spec,
                                                 const double* theta,
                                                 core::ConstMatrixView R_ne3,
                                                 const double* metric_chol_LT,
                                                 double* grad_accum_out,
                                                 core::Arena& arena) {
  if (spec.kind == JastrowKind::kNone || spec.nelec < 2) {
    return {0.0, 0.0};
  }
  const std::size_t ne = spec.nelec;
  const bool is_spatial = (spec.kind == JastrowKind::kSpatialEE);
  const double a_iso = is_spatial ? std::abs(theta[spec.off_ee_iso]) : 0.0;
  const double a_anti = is_spatial ? a_iso : std::abs(theta[spec.off_ee_anti]);
  const double a_par = is_spatial ? a_iso : std::abs(theta[spec.off_ee_par]);

  // Reuse the exact 5-plane relative pair distance jet from `FeatureLayerSpec` (`d_ij = R[j] - R[i]`):
  FeatureLayerSpec fl_spec;
  fl_spec.cfg.kind = spec.pbc_enabled ? FeatureLayerKind::kPbc : FeatureLayerKind::kStandard;
  fl_spec.cfg.rescale_inputs = false;
  fl_spec.cfg.include_r_ae = false;
  fl_spec.natoms = 0;
  fl_spec.nelec = ne;
  fl_spec.ndim = 3;
  fl_spec.d1_in = 0;
  fl_spec.d2_in = spec.pbc_enabled ? 7 : 4;
  fl_spec.inv_lattice = spec.inv_lattice;
  fl_spec.metric = spec.metric;

  core::ArenaScope scope(arena);
  const std::size_t npairs = ne * ne;
  core::jet::JetView<double> ee_rel = core::jet::make_arena_jet(arena, 3, npairs, fl_spec.d2_in, false);
  PairRelMetricMap* pmaps = arena.alloc<PairRelMetricMap>(npairs);
  for (std::size_t p = 0; p < npairs; ++p) pmaps[p] = PairRelMetricMap{};
  build_two_electron_rel_feature_jet(fl_spec, R_ne3, metric_chol_LT, ee_rel, pmaps, arena);

  double j_val = 0.0;
  double j_lap = 0.0;

  for (std::size_t i = 0; i < ne; ++i) {
    const bool i_up = (i < spec.n_alpha);
    for (std::size_t j = i + 1; j < ne; ++j) {
      const std::size_t p = i * ne + j;
      const bool same_spin = ((j < spec.n_alpha) == i_up);
      const double alpha = is_spatial ? a_iso : (same_spin ? a_par : a_anti);
      const double cusp = is_spatial ? spec.spatial_cusp : (same_spin ? kCuspPar3D : kCuspAnti3D);

      // Channel 0 of `ee_rel` is the exact distance `r_ij` (Euclidean in OBC, periodic norm in PBC)!
      const double r = ee_rel.val_matrix()(p, 0);
      const double gr0 = ee_rel.grad_matrix(0)(p, 0);
      const double gr1 = ee_rel.grad_matrix(1)(p, 0);
      const double gr2 = ee_rel.grad_matrix(2)(p, 0);
      const double lap_r = ee_rel.lap_matrix()(p, 0);

      const double inv_apr = 1.0 / (alpha + r);
      const double inv_apr2 = inv_apr * inv_apr;
      const double ca2 = cusp * alpha * alpha;
      const double f_val = -ca2 * inv_apr;
      const double df = ca2 * inv_apr2;
      const double d2f = -2.0 * ca2 * inv_apr2 * inv_apr;

      j_val += f_val;

      const double gz0 = df * gr0;
      const double gz1 = df * gr1;
      const double gz2 = df * gr2;
      const double gr_norm2 = gr0 * gr0 + gr1 * gr1 + gr2 * gr2;
      const double lap_z = df * lap_r + d2f * gr_norm2;

      const PairRelMetricMap& pm = pmaps[p];
      if (!pm.custom_metric) {
        if (grad_accum_out != nullptr) {
          grad_accum_out[3 * j + 0] += gz0;
          grad_accum_out[3 * j + 1] += gz1;
          grad_accum_out[3 * j + 2] += gz2;
          grad_accum_out[3 * i + 0] -= gz0;
          grad_accum_out[3 * i + 1] -= gz1;
          grad_accum_out[3 * i + 2] -= gz2;
        }
        j_lap += 2.0 * lap_z;
      } else if (!pm.fallback_zero) {
        if (grad_accum_out != nullptr) {
          const double gd0 = pm.C_inv_T[0] * gz0 + pm.C_inv_T[1] * gz1 + pm.C_inv_T[2] * gz2;
          const double gd1 = pm.C_inv_T[4] * gz1 + pm.C_inv_T[5] * gz2;
          const double gd2 = pm.C_inv_T[8] * gz2;
          for (int b = 0; b < 3; ++b) {
            grad_accum_out[3 * j + b] +=
                pm.Lj_T[3 * b + 0] * gd0 + pm.Lj_T[3 * b + 1] * gd1 + pm.Lj_T[3 * b + 2] * gd2;
            grad_accum_out[3 * i + b] -=
                pm.Li_T[3 * b + 0] * gd0 + pm.Li_T[3 * b + 1] * gd1 + pm.Li_T[3 * b + 2] * gd2;
          }
        }
        j_lap += lap_z;
      }
    }
  }
  return {j_val, j_lap};
}

void eval_jastrow_vjp(const JastrowSpec& spec,
                      const double* theta,
                      const RawCoordFeatures& raw,
                      double d_log_abs,
                      double* dtheta_re,
                      KfacBlockAccumulator* kfac_acc) noexcept {
  if (spec.kind == JastrowKind::kNone || spec.nelec < 2) {
    return;
  }
  auto sgn_abs = [](double x) noexcept -> double {
    return (x > 0.0) ? 1.0 : ((x < 0.0) ? -1.0 : 0.0);
  };
  if (spec.kind == JastrowKind::kSpatialEE) {
    const double raw_iso = theta[spec.off_ee_iso];
    const double a_iso = std::abs(raw_iso);
    const double s_iso = sgn_abs(raw_iso);
    double dj_iso = 0.0;
    for (std::size_t i = 0; i < spec.nelec; ++i) {
      for (std::size_t j = i + 1; j < spec.nelec; ++j) {
        const double r = spec.pbc_enabled
                             ? pair_dist(spec, raw.ee(i, j, 0), raw.ee(i, j, 1), raw.ee(i, j, 2))
                             : raw.r_ee(i, j);
        const double inv = 1.0 / (a_iso + r);
        dj_iso += -spec.spatial_cusp * s_iso * a_iso * (a_iso + 2.0 * r) * inv * inv;
      }
    }
    if (dtheta_re != nullptr) {
      dtheta_re[spec.off_ee_iso] += d_log_abs * dj_iso;
    }
    if (kfac_acc != nullptr) {
      kfac_acc->accumulate_diagonal(spec.block_idx_ee_iso, &dj_iso, nullptr, 1);
    }
    return;
  }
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
    for (std::size_t j = i + 1; j < spec.nelec; ++j) {
      const bool same_spin = ((j < spec.n_alpha) == i_up);
      const double r = spec.pbc_enabled
                           ? pair_dist(spec, raw.ee(i, j, 0), raw.ee(i, j, 1), raw.ee(i, j, 2))
                           : raw.r_ee(i, j);
      if (same_spin) {
        const double inv = 1.0 / (a_par + r);
        dj_par += -kCuspPar3D * s_par * a_par * (a_par + 2.0 * r) * inv * inv;
      } else {
        const double inv = 1.0 / (a_anti + r);
        dj_anti += -kCuspAnti3D * s_anti * a_anti * (a_anti + 2.0 * r) * inv * inv;
      }
    }
  }

  if (dtheta_re != nullptr) {
    dtheta_re[spec.off_ee_anti] += d_log_abs * dj_anti;
    dtheta_re[spec.off_ee_par] += d_log_abs * dj_par;
  }
  if (kfac_acc != nullptr) {
    kfac_acc->accumulate_diagonal(spec.block_idx_ee_anti, &dj_anti, nullptr, 1);
    kfac_acc->accumulate_diagonal(spec.block_idx_ee_par, &dj_par, nullptr, 1);
  }
}

}  // namespace ferminet::net
