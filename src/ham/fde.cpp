#include "ferminet/ham/fde.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

#include "ferminet/core/parallel.hpp"

namespace ferminet::ham {

void FDEPotentialSpec::validate() const {
  if (!enabled()) {
    if (!r_atoms_B.empty() || !q_eff_B.empty()) {
      throw std::invalid_argument(
          "FDEPotentialSpec: r_atoms_B/q_eff_B provided while v_emb_3d/grid_shape is empty");
    }
    return;
  }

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

  const std::size_t nx = static_cast<std::size_t>(grid_shape[0]);
  const std::size_t ny = static_cast<std::size_t>(grid_shape[1]);
  const std::size_t nz = static_cast<std::size_t>(grid_shape[2]);
  const std::size_t expected_size = nx * ny * nz;
  if (v_emb_3d.size() != expected_size) {
    throw std::invalid_argument(
        "FDEPotentialSpec: v_emb_3d size (" + std::to_string(v_emb_3d.size()) +
        ") does not match Nx * Ny * Nz (" + std::to_string(expected_size) + ")");
  }

  if (r_atoms_B.size() != 3 * q_eff_B.size()) {
    throw std::invalid_argument(
        "FDEPotentialSpec: r_atoms_B size (" + std::to_string(r_atoms_B.size()) +
        ") must equal 3 * q_eff_B.size() (" + std::to_string(3 * q_eff_B.size()) + ")");
  }

  if (!std::isfinite(const_energy)) {
    throw std::invalid_argument("FDEPotentialSpec: const_energy must be finite");
  }
}

FDEEvaluator::FDEEvaluator(FDEPotentialSpec spec) : spec_(std::move(spec)) {
  spec_.validate();
  active_ = spec_.enabled();
  if (!active_) return;

  for (int d = 0; d < 3; ++d) {
    inv_spacings_[d] = 1.0 / spec_.spacings[d];
    upper_idx_[d] = static_cast<double>(spec_.grid_shape[d] - 2);
  }
  stride_y_ = static_cast<std::size_t>(spec_.grid_shape[2]);
  stride_x_ = static_cast<std::size_t>(spec_.grid_shape[1]) * stride_y_;
}

double FDEEvaluator::eval_point(const double r[3]) const noexcept {
  if (!active_) return 0.0;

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

    const double* v = spec_.v_emb_3d.data();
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

double FDEEvaluator::eval_electrons_only(core::ConstMatrixView R) const noexcept {
  if (!active_ || R.size() == 0) return 0.0;
  const std::size_t ne = R.size() / 3;
  double sum = 0.0;
  if (R.is_contiguous()) {
    const double* ptr = R.data();
    for (std::size_t i = 0; i < ne; ++i) {
      sum += eval_point(ptr + 3 * i);
    }
  } else {
    for (std::size_t r = 0; r < R.rows(); ++r) {
      const double* row = R.row_ptr(r);
      for (std::size_t c = 0; c + 2 < R.cols(); c += 3) {
        sum += eval_point(row + c);
      }
    }
  }
  return sum;
}

void FDEEvaluator::eval_batch(core::ConstMatrixView positions_b_x_d,
                              double* v_out,
                              bool include_const_energy,
                              int num_threads) const {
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
        v_out[w] = eval_electrons_only(R_w) + e_const;
      },
      core::global_arena_pool(), num_threads, core::WalkerSchedule::kStatic);
}

}  // namespace ferminet::ham
