#include "ferminet/net/symmetry.hpp"

#include <algorithm>
#include <cassert>
#include <cctype>
#include <cmath>
#include <complex>
#include <cstring>
#include <iomanip>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <unordered_map>

#include "ferminet/core/linalg.hpp"

namespace ferminet::net {

namespace {

constexpr double kPi = 3.14159265358979323846264338327950288;

inline Mat3 mat3_mul(const Mat3& A, const Mat3& B) noexcept {
  Mat3 C{};
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) {
      C[3 * i + j] =
          A[3 * i + 0] * B[0 + j] + A[3 * i + 1] * B[3 + j] + A[3 * i + 2] * B[6 + j];
    }
  }
  return C;
}

inline Mat3 mat3_transpose(const Mat3& A) noexcept {
  return Mat3{A[0], A[3], A[6],
              A[1], A[4], A[7],
              A[2], A[5], A[8]};
}

inline bool mat3_allclose(const Mat3& A, const Mat3& B, double atol) noexcept {
  for (int i = 0; i < 9; ++i) {
    if (std::abs(A[i] - B[i]) > atol) return false;
  }
  return true;
}

inline core::ConstMatrixView as_n3_view(core::ConstMatrixView R,
                                        std::size_t n_rows,
                                        core::Arena& arena) {
  assert(R.size() == 3 * n_rows);
  if (R.rows() == n_rows && R.cols() == 3) {
    return R;
  }
  if (R.is_contiguous()) {
    return core::ConstMatrixView(R.data(), n_rows, 3, 3);
  }
  core::MatrixView<double> copy = core::make_arena_matrix<double>(arena, n_rows, 3, false);
  std::size_t flat = 0;
  for (std::size_t i = 0; i < R.rows(); ++i) {
    const double* row = R.row_ptr(i);
    for (std::size_t j = 0; j < R.cols(); ++j) {
      copy.data()[flat++] = row[j];
    }
  }
  return copy;
}

std::pair<double, std::vector<SymmetryTerm>> deduplicate_terms(
    const std::vector<SymmetryTerm>& raw_terms,
    double tol = 1e-6) {
  const Mat3 eye = identity_matrix_3x3();
  double c0 = 0.0;
  std::vector<Mat3> unique_mats;
  std::vector<double> unique_coeffs;

  for (const auto& t : raw_terms) {
    if (std::abs(t.coeff) < 1e-12) continue;
    if (mat3_allclose(t.matrix, eye, tol)) {
      c0 += t.coeff;
      continue;
    }
    bool matched = false;
    for (std::size_t idx = 0; idx < unique_mats.size(); ++idx) {
      if (mat3_allclose(t.matrix, unique_mats[idx], tol)) {
        unique_coeffs[idx] += t.coeff;
        matched = true;
        break;
      }
    }
    if (!matched) {
      unique_mats.push_back(t.matrix);
      unique_coeffs.push_back(t.coeff);
    }
  }

  std::vector<SymmetryTerm> filtered;
  filtered.reserve(unique_mats.size());
  for (std::size_t i = 0; i < unique_mats.size(); ++i) {
    if (std::abs(unique_coeffs[i]) > 1e-12) {
      filtered.push_back(SymmetryTerm{unique_mats[i], unique_coeffs[i]});
    }
  }
  return {c0, std::move(filtered)};
}

struct D6hIrrepRow {
  int dim;
  double chi_c6;
  double chi_c3;
  double chi_c2;
  double chi_sv;
  double chi_sd;
  double p_inv;
};

const D6hIrrepRow& lookup_d6h_irrep(const std::string& raw_irrep, std::string& clean_key_out) {
  std::size_t start = 0;
  while (start < raw_irrep.size() && std::isspace(static_cast<unsigned char>(raw_irrep[start]))) {
    ++start;
  }
  std::size_t end = raw_irrep.size();
  while (end > start && std::isspace(static_cast<unsigned char>(raw_irrep[end - 1]))) {
    --end;
  }
  while (start < end && std::isdigit(static_cast<unsigned char>(raw_irrep[start]))) {
    ++start;
  }
  clean_key_out = raw_irrep.substr(start, end - start);

  static const std::unordered_map<std::string, D6hIrrepRow> kTable = {
      {"A1g", {1,  1.0,  1.0,  1.0,  1.0,  1.0,  1.0}},
      {"A2g", {1,  1.0,  1.0,  1.0, -1.0, -1.0,  1.0}},
      {"B1g", {1, -1.0,  1.0, -1.0, -1.0,  1.0,  1.0}},
      {"B2g", {1, -1.0,  1.0, -1.0,  1.0, -1.0,  1.0}},
      {"E1g", {2,  1.0, -1.0, -2.0,  0.0,  0.0,  1.0}},
      {"E2g", {2, -1.0, -1.0,  2.0,  0.0,  0.0,  1.0}},
      {"A1u", {1,  1.0,  1.0,  1.0, -1.0, -1.0, -1.0}},
      {"A2u", {1,  1.0,  1.0,  1.0,  1.0,  1.0, -1.0}},
      {"B1u", {1, -1.0,  1.0, -1.0,  1.0, -1.0, -1.0}},
      {"B2u", {1, -1.0,  1.0, -1.0, -1.0,  1.0, -1.0}},
      {"E1u", {2,  1.0, -1.0, -2.0,  0.0,  0.0, -1.0}},
      {"E2u", {2, -1.0, -1.0,  2.0,  0.0,  0.0, -1.0}},
  };

  auto it = kTable.find(clean_key_out);
  if (it == kTable.end()) {
    throw std::invalid_argument("Unknown D6h irrep: " + raw_irrep);
  }
  return it->second;
}

std::pair<double, double> lookup_d6h_e_component(const std::string& key, int component) {
  if (component != 0 && component != 1) {
    throw std::invalid_argument("D6h E-irrep component must be 0 or 1");
  }
  if (key == "E1g" || key == "E1u") {
    return (component == 0) ? std::make_pair(-1.0, 1.0) : std::make_pair(1.0, -1.0);
  }
  if (key == "E2g") {
    return (component == 0) ? std::make_pair(1.0, 1.0) : std::make_pair(-1.0, -1.0);
  }
  if (key == "E2u") {
    return (component == 0) ? std::make_pair(-1.0, -1.0) : std::make_pair(1.0, 1.0);
  }
  throw std::invalid_argument("Not a 2D E irrep: " + key);
}

inline std::complex<double> wavefunction_ratio_clipped(const PsiVal& psi_0,
                                                       const PsiVal& psi_g,
                                                       bool is_complex,
                                                       double log_ratio_clip) noexcept {
  double dlog = psi_g.log_abs - psi_0.log_abs;
  if (log_ratio_clip > 0.0) {
    dlog = std::clamp(dlog, -log_ratio_clip, log_ratio_clip);
  }
  if (is_complex) {
    const double dphi = psi_g.sign_or_phase - psi_0.sign_or_phase;
    const double mag = std::exp(dlog);
    return std::complex<double>(mag * std::cos(dphi), mag * std::sin(dphi));
  }
  return std::complex<double>(psi_0.sign_or_phase * psi_g.sign_or_phase * std::exp(dlog), 0.0);
}

/// Partial-pivoting complex LU `slogdet` and inverse (`A` `[N, N]` -> `A_inv` `[N, N]`, row-major).
bool complex_slogdet_and_inv(const std::complex<double>* A,
                             std::size_t n,
                             std::complex<double>* A_inv,
                             double& phase_out,
                             double& logabsdet_out,
                             core::Arena& arena) {
  if (n == 0) {
    phase_out = 0.0;
    logabsdet_out = 0.0;
    return true;
  }
  if (n == 1) {
    const std::complex<double> z = A[0];
    const double mag = std::abs(z);
    if (mag == 0.0 || !std::isfinite(mag)) {
      phase_out = 0.0;
      logabsdet_out = -std::numeric_limits<double>::infinity();
      if (A_inv != nullptr) A_inv[0] = std::complex<double>(0.0, 0.0);
      return false;
    }
    phase_out = std::atan2(z.imag(), z.real());
    logabsdet_out = std::log(mag);
    if (A_inv != nullptr) A_inv[0] = std::complex<double>(1.0, 0.0) / z;
    return true;
  }

  core::ArenaScope scope(arena);
  auto* lu = arena.alloc<std::complex<double>>(n * n);
  std::memcpy(lu, A, n * n * sizeof(std::complex<double>));
  auto* piv = arena.alloc<std::size_t>(n);
  for (std::size_t i = 0; i < n; ++i) piv[i] = i;

  int sign_perm = 1;
  std::complex<double> unit_prod(1.0, 0.0);
  double log_abs_sum = 0.0;

  for (std::size_t k = 0; k < n; ++k) {
    std::size_t p_max = k;
    double best = std::abs(lu[k * n + k]);
    for (std::size_t i = k + 1; i < n; ++i) {
      const double v = std::abs(lu[i * n + k]);
      if (v > best) {
        best = v;
        p_max = i;
      }
    }
    if (best <= 0.0 || !std::isfinite(best)) {
      phase_out = 0.0;
      logabsdet_out = -std::numeric_limits<double>::infinity();
      if (A_inv != nullptr) {
        for (std::size_t idx = 0; idx < n * n; ++idx) A_inv[idx] = {0.0, 0.0};
      }
      return false;
    }
    if (p_max != k) {
      sign_perm = -sign_perm;
      std::swap(piv[k], piv[p_max]);
      for (std::size_t j = 0; j < n; ++j) {
        std::swap(lu[k * n + j], lu[p_max * n + j]);
      }
    }

    const std::complex<double> diag = lu[k * n + k];
    log_abs_sum += std::log(best);
    unit_prod *= (diag / best);
    const std::complex<double> inv_diag = std::complex<double>(1.0, 0.0) / diag;

    for (std::size_t i = k + 1; i < n; ++i) {
      lu[i * n + k] *= inv_diag;
      const std::complex<double> lik = lu[i * n + k];
      for (std::size_t j = k + 1; j < n; ++j) {
        lu[i * n + j] -= lik * lu[k * n + j];
      }
    }
  }

  unit_prod *= static_cast<double>(sign_perm);
  phase_out = std::atan2(unit_prod.imag(), unit_prod.real());
  logabsdet_out = log_abs_sum;

  if (A_inv != nullptr) {
    for (std::size_t idx = 0; idx < n * n; ++idx) A_inv[idx] = {0.0, 0.0};
    for (std::size_t i = 0; i < n; ++i) {
      A_inv[i * n + piv[i]] = {1.0, 0.0};
    }
    // Forward substitution L * Y = P * I:
    for (std::size_t i = 0; i < n; ++i) {
      for (std::size_t k = 0; k < i; ++k) {
        const std::complex<double> lik = lu[i * n + k];
        for (std::size_t col = 0; col < n; ++col) {
          A_inv[i * n + col] -= lik * A_inv[k * n + col];
        }
      }
    }
    // Back substitution U * X = Y:
    for (std::size_t ii = 0; ii < n; ++ii) {
      const std::size_t i = n - 1 - ii;
      const std::complex<double> inv_u = std::complex<double>(1.0, 0.0) / lu[i * n + i];
      for (std::size_t k = i + 1; k < n; ++k) {
        const std::complex<double> uik = lu[i * n + k];
        for (std::size_t col = 0; col < n; ++col) {
          A_inv[i * n + col] -= uik * A_inv[k * n + col];
        }
      }
      for (std::size_t col = 0; col < n; ++col) {
        A_inv[i * n + col] *= inv_u;
      }
    }
  }
  return true;
}

SystemSpec make_meta_system_spec(const SystemSpec& base, std::size_t n_states) {
  SystemSpec meta = base;
  meta.nspins[0] = static_cast<int>(n_states) * base.nspins[0];
  meta.nspins[1] = static_cast<int>(n_states) * base.nspins[1];
  return meta;
}

}  // namespace

// -----------------------------------------------------------------------------
// 3x3 Orthogonal Group Builders & Frame Verification
// -----------------------------------------------------------------------------

Mat3 identity_matrix_3x3() noexcept {
  return Mat3{1.0, 0.0, 0.0,
              0.0, 1.0, 0.0,
              0.0, 0.0, 1.0};
}

Mat3 mirror_matrix(int axis) {
  if (axis < 0 || axis > 2) {
    throw std::invalid_argument("Mirror axis must be 0, 1, or 2");
  }
  Mat3 m = identity_matrix_3x3();
  m[static_cast<std::size_t>(4 * axis)] = -1.0;
  return m;
}

Mat3 inversion_matrix() noexcept {
  return Mat3{-1.0,  0.0,  0.0,
               0.0, -1.0,  0.0,
               0.0,  0.0, -1.0};
}

Mat3 rotation_matrix(int axis, double angle) {
  if (axis < 0 || axis > 2) {
    throw std::invalid_argument("Rotation axis must be 0, 1, or 2");
  }
  std::array<double, 3> u{0.0, 0.0, 0.0};
  u[static_cast<std::size_t>(axis)] = 1.0;
  return rotation_matrix_vec(u, angle);
}

Mat3 rotation_matrix_vec(const std::array<double, 3>& axis_vec, double angle) {
  const double norm = std::sqrt(axis_vec[0] * axis_vec[0] +
                                axis_vec[1] * axis_vec[1] +
                                axis_vec[2] * axis_vec[2]);
  if (norm == 0.0) {
    throw std::invalid_argument("Rotation axis vector must be non-zero");
  }
  const double x = axis_vec[0] / norm;
  const double y = axis_vec[1] / norm;
  const double z = axis_vec[2] / norm;
  const double c = std::cos(angle);
  const double s = std::sin(angle);
  const double omc = 1.0 - c;
  return Mat3{
      c + x * x * omc,     x * y * omc - z * s, x * z * omc + y * s,
      y * x * omc + z * s, c + y * y * omc,     y * z * omc - x * s,
      z * x * omc - y * s, z * y * omc + x * s, c + z * z * omc};
}

Mat3 random_so3_matrix(core::PCG64& rng) noexcept {
  double q[4]{rng.normal(), rng.normal(), rng.normal(), rng.normal()};
  const double norm = std::max(
      std::sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]), 1e-12);
  const double w = q[0] / norm;
  const double x = q[1] / norm;
  const double y = q[2] / norm;
  const double z = q[3] / norm;
  return Mat3{
      1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w),       2.0 * (x * z + y * w),
      2.0 * (x * y + z * w),       1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w),
      2.0 * (x * z - y * w),       2.0 * (y * z + x * w),       1.0 - 2.0 * (x * x + y * y)};
}

SymmetryOp make_mirror_op(int axis, double target, double weight, std::string name) {
  const Mat3 m = mirror_matrix(axis);
  if (name.empty()) {
    static const char* kNames[3] = {"sigma_x", "sigma_y", "sigma_z"};
    name = kNames[axis];
  }
  return SymmetryOp{std::move(name), SymmetryOpKind::kInvolution, target, weight, {m}};
}

SymmetryOp make_inversion_op(double target, double weight, std::string name) {
  return SymmetryOp{std::move(name), SymmetryOpKind::kInvolution, target, weight, {inversion_matrix()}};
}

SymmetryOp make_rotation_op_vec(const std::array<double, 3>& axis_vec,
                                double angle,
                                double target,
                                double weight,
                                std::string name) {
  if (name.empty()) {
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(3) << "rot_" << angle;
    name = oss.str();
  }
  if (std::abs(std::sin(angle)) < 1e-6) {
    return SymmetryOp{std::move(name),
                      SymmetryOpKind::kInvolution,
                      target,
                      weight,
                      {rotation_matrix_vec(axis_vec, angle)}};
  }
  return SymmetryOp{std::move(name),
                    SymmetryOpKind::kRotation,
                    target,
                    weight,
                    {rotation_matrix_vec(axis_vec, angle), rotation_matrix_vec(axis_vec, -angle)}};
}

SymmetryOp make_rotation_op(int axis, double angle, double target, double weight, std::string name) {
  if (axis < 0 || axis > 2) {
    throw std::invalid_argument("Rotation axis must be 0, 1, or 2");
  }
  std::array<double, 3> u{0.0, 0.0, 0.0};
  u[static_cast<std::size_t>(axis)] = 1.0;
  return make_rotation_op_vec(u, angle, target, weight, std::move(name));
}

SymmetryOp make_class_sum_op(const std::vector<Mat3>& matrices,
                             double target,
                             double weight,
                             std::string name) {
  if (matrices.empty()) {
    throw std::invalid_argument("class_sum operator requires at least one matrix");
  }
  for (const auto& m : matrices) {
    const Mat3 mt = mat3_transpose(m);
    bool found_inv = false;
    for (const auto& other : matrices) {
      if (mat3_allclose(mt, other, 1e-6)) {
        found_inv = true;
        break;
      }
    }
    if (!found_inv) {
      throw std::invalid_argument("Class-sum operator '" + name + "' is not self-inverse (non-Hermitian)");
    }
  }
  return SymmetryOp{std::move(name), SymmetryOpKind::kClassSum, target, weight, matrices};
}

SymmetryOp make_random_so3_op(double weight, std::string name) {
  return SymmetryOp{std::move(name), SymmetryOpKind::kRandomSO3, 1.0, weight, {}};
}

std::pair<double, std::vector<SymmetryTerm>> expand_squared_class_op(const SymmetryOp& op,
                                                                     double tol) {
  if (op.kind == SymmetryOpKind::kRandomSO3) {
    throw std::invalid_argument("random_so3 cannot be expanded statically");
  }
  if (op.matrices.empty()) {
    throw std::invalid_argument("SymmetryOp has empty matrices");
  }
  const double lam = op.target;
  const double n = static_cast<double>(op.matrices.size());
  const double inv_n2 = 1.0 / (n * n);

  std::vector<SymmetryTerm> raw;
  raw.reserve(1 + op.matrices.size() + op.matrices.size() * op.matrices.size());
  raw.push_back(SymmetryTerm{identity_matrix_3x3(), lam * lam});
  for (const auto& g : op.matrices) {
    raw.push_back(SymmetryTerm{g, -2.0 * lam / n});
  }
  for (const auto& g : op.matrices) {
    for (const auto& h : op.matrices) {
      raw.push_back(SymmetryTerm{mat3_mul(g, h), inv_n2});
    }
  }
  return deduplicate_terms(raw, tol);
}

std::vector<SymmetryOp> benzene_d6h_ops(const std::string& irrep,
                                        char primary_axis,
                                        int component,
                                        bool include_inversion,
                                        bool use_c3_only,
                                        double weight) {
  if (primary_axis != 'x' && primary_axis != 'y') {
    throw std::invalid_argument("primary_axis must be 'x' or 'y'");
  }
  std::string key;
  const D6hIrrepRow& row = lookup_d6h_irrep(irrep, key);

  double sv = row.chi_sv;
  double sd = row.chi_sd;
  if (row.dim == 2) {
    std::tie(sv, sd) = lookup_d6h_e_component(key, component);
  }
  const double c2_val = row.chi_c2 / static_cast<double>(row.dim);
  const double sh = row.p_inv * c2_val;
  const double sx = (primary_axis == 'y') ? sv : sd;
  const double sy = (primary_axis == 'y') ? sd : sv;

  std::vector<SymmetryOp> ops;
  ops.push_back(make_mirror_op(0, sx, weight, "sigma_x"));
  ops.push_back(make_mirror_op(1, sy, weight, "sigma_y"));
  ops.push_back(make_mirror_op(2, sh, weight, "sigma_z"));
  if (include_inversion) {
    ops.push_back(make_inversion_op(row.p_inv, weight, "inv"));
  }
  if (use_c3_only) {
    ops.push_back(make_rotation_op(2, 2.0 * kPi / 3.0,
                                   row.chi_c3 / static_cast<double>(row.dim),
                                   weight, "K_C3"));
  } else {
    ops.push_back(make_rotation_op(2, kPi / 3.0,
                                   row.chi_c6 / static_cast<double>(row.dim),
                                   weight, "K_C6"));
  }
  return ops;
}

std::vector<SymmetryTerm> c3_projection_terms(char sector, int axis) {
  const char sec = static_cast<char>(std::toupper(static_cast<unsigned char>(sector)));
  const Mat3 eye = identity_matrix_3x3();
  const Mat3 c3p = rotation_matrix(axis, 2.0 * kPi / 3.0);
  const Mat3 c3m = rotation_matrix(axis, -2.0 * kPi / 3.0);
  if (sec == 'A') {
    return {{eye, 1.0 / 3.0}, {c3p, 1.0 / 3.0}, {c3m, 1.0 / 3.0}};
  }
  if (sec == 'E') {
    return {{eye, 2.0 / 3.0}, {c3p, -1.0 / 3.0}, {c3m, -1.0 / 3.0}};
  }
  throw std::invalid_argument("C3 sector must be 'A' or 'E'");
}

std::vector<SymmetryTerm> involution_projection_terms(const Mat3& matrix, double target) {
  if (std::abs(target - 1.0) > 1e-12 && std::abs(target + 1.0) > 1e-12) {
    throw std::invalid_argument("Involution target must be +1 or -1");
  }
  return {{identity_matrix_3x3(), 0.5}, {matrix, 0.5 * target}};
}

std::vector<SymmetryTerm> d6h_projection_terms(const std::string& irrep, char primary_axis) {
  if (primary_axis != 'x' && primary_axis != 'y') {
    throw std::invalid_argument("primary_axis must be 'x' or 'y'");
  }
  std::string key;
  const D6hIrrepRow& row = lookup_d6h_irrep(irrep, key);
  const double rot_chis[6] = {
      static_cast<double>(row.dim), row.chi_c6, row.chi_c3, row.chi_c2, row.chi_c3, row.chi_c6};
  const Mat3 sv_mat = mirror_matrix(primary_axis == 'y' ? 0 : 1);
  const Mat3 inv_mat = inversion_matrix();
  const double pref = static_cast<double>(row.dim) / 24.0;

  std::vector<SymmetryTerm> out;
  out.reserve(24);
  auto push_nonzero = [&](const Mat3& m, double c) {
    if (std::abs(c) > 1e-12) out.push_back(SymmetryTerm{m, c});
  };

  for (int k = 0; k < 6; ++k) {
    const Mat3 rk = rotation_matrix(2, static_cast<double>(k) * kPi / 3.0);
    push_nonzero(rk, pref * rot_chis[k]);
    push_nonzero(mat3_mul(inv_mat, rk), pref * row.p_inv * rot_chis[k]);

    const double chi_ref = (k % 2 == 0) ? row.chi_sv : row.chi_sd;
    const Mat3 mk = mat3_mul(sv_mat, rk);
    push_nonzero(mk, pref * chi_ref);
    push_nonzero(mat3_mul(inv_mat, mk), pref * row.p_inv * chi_ref);
  }
  return out;
}

bool verify_nuclear_symmetry(const SystemSpec& sys,
                             const Mat3& matrix,
                             const std::array<double, 3>& origin,
                             double tol) {
  const std::size_t na = sys.num_atoms();
  for (std::size_t i = 0; i < na; ++i) {
    const double dx = sys.atoms[i].coords[0] - origin[0];
    const double dy = sys.atoms[i].coords[1] - origin[1];
    const double dz = sys.atoms[i].coords[2] - origin[2];
    const double tx = origin[0] + matrix[0] * dx + matrix[1] * dy + matrix[2] * dz;
    const double ty = origin[1] + matrix[3] * dx + matrix[4] * dy + matrix[5] * dz;
    const double tz = origin[2] + matrix[6] * dx + matrix[7] * dy + matrix[8] * dz;
    const double qi = sys.atoms[i].charge;

    bool matched = false;
    for (std::size_t j = 0; j < na; ++j) {
      const double ux = sys.atoms[j].coords[0] - tx;
      const double uy = sys.atoms[j].coords[1] - ty;
      const double uz = sys.atoms[j].coords[2] - tz;
      const double dist = std::sqrt(ux * ux + uy * uy + uz * uz);
      if (dist <= tol && std::abs(sys.atoms[j].charge - qi) <= tol) {
        matched = true;
        break;
      }
    }
    if (!matched) return false;
  }
  return true;
}

void transform_positions_3d(core::ConstMatrixView R_in,
                            const Mat3& matrix,
                            const std::array<double, 3>& origin,
                            core::MatrixView<double> R_out) noexcept {
  assert(R_in.rows() == R_out.rows() && R_in.cols() == 3 && R_out.cols() == 3);
  const std::size_t n = R_in.rows();
  for (std::size_t e = 0; e < n; ++e) {
    const double* r = R_in.row_ptr(e);
    double* out = R_out.row_ptr(e);
    const double dx = r[0] - origin[0];
    const double dy = r[1] - origin[1];
    const double dz = r[2] - origin[2];
    out[0] = origin[0] + matrix[0] * dx + matrix[1] * dy + matrix[2] * dz;
    out[1] = origin[1] + matrix[3] * dx + matrix[4] * dy + matrix[5] * dz;
    out[2] = origin[2] + matrix[6] * dx + matrix[7] * dy + matrix[8] * dz;
  }
}

// -----------------------------------------------------------------------------
// Hard Linear Symmetry Projector (`SymmetryProjectedWavefunction`)
// -----------------------------------------------------------------------------

SymmetryProjectedWavefunction::SymmetryProjectedWavefunction(std::shared_ptr<Wavefunction> inner,
                                                             std::vector<SymmetryTerm> terms,
                                                             std::array<double, 3> origin)
    : inner_(std::move(inner)), terms_(std::move(terms)), origin_(origin) {
  if (!inner_) {
    throw std::invalid_argument("SymmetryProjectedWavefunction requires non-null inner wavefunction");
  }
  if (inner_->system().ndim != 3) {
    throw std::invalid_argument("SymmetryProjectedWavefunction requires 3D system");
  }
  if (terms_.empty()) {
    throw std::invalid_argument("SymmetryProjectedWavefunction requires non-empty projection terms");
  }
  const Mat3 eye = identity_matrix_3x3();
  is_identity_.resize(terms_.size(), false);
  for (std::size_t m = 0; m < terms_.size(); ++m) {
    is_identity_[m] = mat3_allclose(terms_[m].matrix, eye, 1e-12);
  }
}

PsiVal SymmetryProjectedWavefunction::eval_log_psi(core::ConstMatrixView R,
                                                   core::Arena& arena) const {
  if (num_states() == 1) {
    PsiVal out{};
    eval_states_log_psi(R, &out, arena);
    return out;
  }
  core::ArenaScope scope(arena);
  auto* states = arena.alloc<PsiVal>(num_states());
  eval_states_log_psi(R, states, arena);
  return states[0];
}

void SymmetryProjectedWavefunction::eval_states_log_psi(core::ConstMatrixView R,
                                                        PsiVal* states_out,
                                                        core::Arena& arena) const {
  const std::size_t ne = system().num_electrons();
  const std::size_t ns = num_states();
  const std::size_t nt = terms_.size();
  const bool cplx = is_complex();

  core::ArenaScope scope(arena);
  const core::ConstMatrixView R_ne3 = as_n3_view(R, ne, arena);
  core::MatrixView<double> R_rot = core::make_arena_matrix<double>(arena, ne, 3, false);

  auto* all_vals = arena.alloc<PsiVal>(nt * ns);
  for (std::size_t m = 0; m < nt; ++m) {
    core::ConstMatrixView R_m = R_ne3;
    if (!is_identity_[m]) {
      transform_positions_3d(R_ne3, terms_[m].matrix, origin_, R_rot);
      R_m = R_rot;
    }
    inner_->eval_states_log_psi(R_m, all_vals + m * ns, arena);
  }

  for (std::size_t s = 0; s < ns; ++s) {
    double shift = -1e30;
    bool any_valid = false;
    for (std::size_t m = 0; m < nt; ++m) {
      const double cm = terms_[m].coeff;
      const double lm = all_vals[m * ns + s].log_abs;
      if (cm != 0.0 && std::isfinite(lm)) {
        shift = any_valid ? std::max(shift, lm) : lm;
        any_valid = true;
      }
    }
    if (!any_valid) {
      states_out[s] = PsiVal{cplx ? 0.0 : 1.0, -std::numeric_limits<double>::infinity(), cplx};
      continue;
    }

    if (!cplx) {
      double signed_sum = 0.0;
      for (std::size_t m = 0; m < nt; ++m) {
        const double cm = terms_[m].coeff;
        const PsiVal& pm = all_vals[m * ns + s];
        if (cm != 0.0 && std::isfinite(pm.log_abs) && pm.sign_or_phase != 0.0) {
          signed_sum += cm * pm.sign_or_phase * std::exp(pm.log_abs - shift);
        }
      }
      const double abs_sum = std::abs(signed_sum);
      states_out[s].is_complex = false;
      states_out[s].sign_or_phase = (signed_sum < 0.0) ? -1.0 : 1.0;
      states_out[s].log_abs =
          (abs_sum > 0.0) ? (shift + std::log(abs_sum)) : -std::numeric_limits<double>::infinity();
    } else {
      std::complex<double> z_sum(0.0, 0.0);
      for (std::size_t m = 0; m < nt; ++m) {
        const double cm = terms_[m].coeff;
        const PsiVal& pm = all_vals[m * ns + s];
        if (cm != 0.0 && std::isfinite(pm.log_abs)) {
          const double mag = cm * std::exp(pm.log_abs - shift);
          z_sum += std::complex<double>(mag * std::cos(pm.sign_or_phase),
                                        mag * std::sin(pm.sign_or_phase));
        }
      }
      const double mag = std::abs(z_sum);
      states_out[s].is_complex = true;
      states_out[s].sign_or_phase = std::atan2(z_sum.imag(), z_sum.real());
      states_out[s].log_abs =
          (mag > 0.0) ? (shift + std::log(mag)) : -std::numeric_limits<double>::infinity();
    }
  }
}

JetEvalResult SymmetryProjectedWavefunction::eval_jet(core::ConstMatrixView R,
                                                      double* grad_log_abs_out,
                                                      double* grad_phase_out,
                                                      core::Arena& arena,
                                                      const double* metric_chol_LT) const {
  const std::size_t D = system().coord_dim();
  if (num_states() == 1) {
    JetEvalResult out{};
    core::MatrixView<double> g_re =
        (grad_log_abs_out != nullptr) ? core::MatrixView<double>(grad_log_abs_out, 1, D, D)
                                      : core::MatrixView<double>{};
    core::MatrixView<double> g_im =
        (grad_phase_out != nullptr) ? core::MatrixView<double>(grad_phase_out, 1, D, D)
                                    : core::MatrixView<double>{};
    eval_states_jet(R, &out, g_re, g_im, arena, metric_chol_LT);
    return out;
  }

  core::ArenaScope scope(arena);
  const std::size_t ns = num_states();
  auto* jets = arena.alloc<JetEvalResult>(ns);
  core::MatrixView<double> g_re = core::make_arena_matrix<double>(arena, ns, D, true);
  core::MatrixView<double> g_im =
      is_complex() ? core::make_arena_matrix<double>(arena, ns, D, true)
                   : core::MatrixView<double>{};
  eval_states_jet(R, jets, g_re, g_im, arena, metric_chol_LT);
  if (grad_log_abs_out != nullptr) {
    std::memcpy(grad_log_abs_out, g_re.row_ptr(0), D * sizeof(double));
  }
  if (grad_phase_out != nullptr) {
    if (is_complex()) {
      std::memcpy(grad_phase_out, g_im.row_ptr(0), D * sizeof(double));
    } else {
      std::memset(grad_phase_out, 0, D * sizeof(double));
    }
  }
  return jets[0];
}

void SymmetryProjectedWavefunction::eval_states_jet(core::ConstMatrixView R,
                                                    JetEvalResult* jets_out,
                                                    core::MatrixView<double> grad_log_abs_s_x_d,
                                                    core::MatrixView<double> grad_phase_s_x_d,
                                                    core::Arena& arena,
                                                    const double* metric_chol_LT) const {
  const std::size_t ne = system().num_electrons();
  const std::size_t D = 3 * ne;
  const std::size_t ns = num_states();
  const std::size_t nt = terms_.size();
  const bool cplx = is_complex();

  core::ArenaScope scope(arena);
  const core::ConstMatrixView R_ne3 = as_n3_view(R, ne, arena);
  core::MatrixView<double> R_rot = core::make_arena_matrix<double>(arena, ne, 3, false);

  auto* all_jets = arena.alloc<JetEvalResult>(nt * ns);
  core::MatrixView<double> all_gre = core::make_arena_matrix<double>(arena, nt * ns, D, true);
  core::MatrixView<double> all_gim =
      cplx ? core::make_arena_matrix<double>(arena, nt * ns, D, true)
           : core::MatrixView<double>{};

  double* L_rot = (metric_chol_LT != nullptr) ? arena.alloc<double>(9 * ne) : nullptr;

  for (std::size_t m = 0; m < nt; ++m) {
    const Mat3& M = terms_[m].matrix;
    core::ConstMatrixView R_m = R_ne3;
    const double* L_m = metric_chol_LT;

    if (!is_identity_[m]) {
      transform_positions_3d(R_ne3, M, origin_, R_rot);
      R_m = R_rot;
      if (metric_chol_LT != nullptr) {
        // Under R'_e = o + M (R_e + L_e y_e - o) = R'_e0 + (M L_e) y_e:
        for (std::size_t e = 0; e < ne; ++e) {
          const double* Le = metric_chol_LT + 9 * e;
          double* Lpe = L_rot + 9 * e;
          for (int a = 0; a < 3; ++a) {
            for (int b = 0; b < 3; ++b) {
              Lpe[3 * a + b] = M[3 * a + 0] * Le[0 + b] +
                               M[3 * a + 1] * Le[3 + b] +
                               M[3 * a + 2] * Le[6 + b];
            }
          }
        }
        L_m = L_rot;
      }
    }

    core::MatrixView<double> gre_m(all_gre.row_ptr(m * ns), ns, D, all_gre.ld());
    core::MatrixView<double> gim_m =
        cplx ? core::MatrixView<double>(all_gim.row_ptr(m * ns), ns, D, all_gim.ld())
             : core::MatrixView<double>{};
    inner_->eval_states_jet(R_m, all_jets + m * ns, gre_m, gim_m, arena, L_m);

    // When Euclidean (`metric_chol_LT == nullptr`), rotate inner gradients back to original R
    // via `grad_{R_e} = M^T * grad_{R'_e}` (`lap` is strictly invariant under M in O(3)!).
    if (!is_identity_[m] && metric_chol_LT == nullptr) {
      for (std::size_t s = 0; s < ns; ++s) {
        double* gr = gre_m.row_ptr(s);
        for (std::size_t e = 0; e < ne; ++e) {
          const double gx = gr[3 * e + 0];
          const double gy = gr[3 * e + 1];
          const double gz = gr[3 * e + 2];
          gr[3 * e + 0] = M[0] * gx + M[3] * gy + M[6] * gz;
          gr[3 * e + 1] = M[1] * gx + M[4] * gy + M[7] * gz;
          gr[3 * e + 2] = M[2] * gx + M[5] * gy + M[8] * gz;
        }
        if (cplx) {
          double* gi = gim_m.row_ptr(s);
          for (std::size_t e = 0; e < ne; ++e) {
            const double gx = gi[3 * e + 0];
            const double gy = gi[3 * e + 1];
            const double gz = gi[3 * e + 2];
            gi[3 * e + 0] = M[0] * gx + M[3] * gy + M[6] * gz;
            gi[3 * e + 1] = M[1] * gx + M[4] * gy + M[7] * gz;
            gi[3 * e + 2] = M[2] * gx + M[5] * gy + M[8] * gz;
          }
        }
      }
    }
  }

  auto* gbar_re = arena.alloc<double>(D);
  auto* gbar_im = cplx ? arena.alloc<double>(D) : nullptr;

  for (std::size_t s = 0; s < ns; ++s) {
    double shift = -1e30;
    bool any_valid = false;
    for (std::size_t m = 0; m < nt; ++m) {
      const double cm = terms_[m].coeff;
      const double lm = all_jets[m * ns + s].psi.log_abs;
      if (cm != 0.0 && std::isfinite(lm)) {
        shift = any_valid ? std::max(shift, lm) : lm;
        any_valid = true;
      }
    }

    if (!any_valid) {
      jets_out[s] = JetEvalResult{
          PsiVal{cplx ? 0.0 : 1.0, -std::numeric_limits<double>::infinity(), cplx}, 0.0, 0.0};
      if (!grad_log_abs_s_x_d.empty()) std::memset(grad_log_abs_s_x_d.row_ptr(s), 0, D * sizeof(double));
      if (!grad_phase_s_x_d.empty()) std::memset(grad_phase_s_x_d.row_ptr(s), 0, D * sizeof(double));
      continue;
    }

    if (!cplx) {
      auto* w = arena.alloc<double>(nt);
      double w_sum = 0.0;
      for (std::size_t m = 0; m < nt; ++m) {
        const double cm = terms_[m].coeff;
        const PsiVal& pm = all_jets[m * ns + s].psi;
        if (cm != 0.0 && std::isfinite(pm.log_abs) && pm.sign_or_phase != 0.0) {
          w[m] = cm * pm.sign_or_phase * std::exp(pm.log_abs - shift);
        } else {
          w[m] = 0.0;
        }
        w_sum += w[m];
      }

      const double abs_sum = std::abs(w_sum);
      jets_out[s].psi.is_complex = false;
      jets_out[s].psi.sign_or_phase = (w_sum < 0.0) ? -1.0 : 1.0;
      jets_out[s].psi.log_abs =
          (abs_sum > 0.0) ? (shift + std::log(abs_sum)) : -std::numeric_limits<double>::infinity();
      jets_out[s].lap_phase = 0.0;
      if (!grad_phase_s_x_d.empty()) {
        std::memset(grad_phase_s_x_d.row_ptr(s), 0, D * sizeof(double));
      }

      if (abs_sum == 0.0) {
        jets_out[s].lap_log_abs = 0.0;
        if (!grad_log_abs_s_x_d.empty()) {
          std::memset(grad_log_abs_s_x_d.row_ptr(s), 0, D * sizeof(double));
        }
        continue;
      }

      std::memset(gbar_re, 0, D * sizeof(double));
      for (std::size_t m = 0; m < nt; ++m) {
        const double alpha_m = w[m] / w_sum;
        if (alpha_m == 0.0) continue;
        const double* gm = all_gre.row_ptr(m * ns + s);
        for (std::size_t d = 0; d < D; ++d) {
          gbar_re[d] += alpha_m * gm[d];
        }
      }

      double lap_re = 0.0;
      for (std::size_t m = 0; m < nt; ++m) {
        const double alpha_m = w[m] / w_sum;
        if (alpha_m == 0.0) continue;
        const double* gm = all_gre.row_ptr(m * ns + s);
        double diff_norm2 = 0.0;
        for (std::size_t d = 0; d < D; ++d) {
          const double diff = gm[d] - gbar_re[d];
          diff_norm2 += diff * diff;
        }
        lap_re += alpha_m * (all_jets[m * ns + s].lap_log_abs + diff_norm2);
      }

      jets_out[s].lap_log_abs = lap_re;
      if (!grad_log_abs_s_x_d.empty()) {
        std::memcpy(grad_log_abs_s_x_d.row_ptr(s), gbar_re, D * sizeof(double));
      }
    } else {
      auto* z = arena.alloc<std::complex<double>>(nt);
      std::complex<double> z_sum(0.0, 0.0);
      for (std::size_t m = 0; m < nt; ++m) {
        const double cm = terms_[m].coeff;
        const PsiVal& pm = all_jets[m * ns + s].psi;
        if (cm != 0.0 && std::isfinite(pm.log_abs)) {
          const double mag = cm * std::exp(pm.log_abs - shift);
          z[m] = std::complex<double>(mag * std::cos(pm.sign_or_phase),
                                      mag * std::sin(pm.sign_or_phase));
        } else {
          z[m] = {0.0, 0.0};
        }
        z_sum += z[m];
      }

      const double mag = std::abs(z_sum);
      jets_out[s].psi.is_complex = true;
      jets_out[s].psi.sign_or_phase = std::atan2(z_sum.imag(), z_sum.real());
      jets_out[s].psi.log_abs =
          (mag > 0.0) ? (shift + std::log(mag)) : -std::numeric_limits<double>::infinity();

      if (mag == 0.0) {
        jets_out[s].lap_log_abs = 0.0;
        jets_out[s].lap_phase = 0.0;
        if (!grad_log_abs_s_x_d.empty()) std::memset(grad_log_abs_s_x_d.row_ptr(s), 0, D * sizeof(double));
        if (!grad_phase_s_x_d.empty()) std::memset(grad_phase_s_x_d.row_ptr(s), 0, D * sizeof(double));
        continue;
      }

      std::memset(gbar_re, 0, D * sizeof(double));
      std::memset(gbar_im, 0, D * sizeof(double));
      for (std::size_t m = 0; m < nt; ++m) {
        const std::complex<double> alpha_m = z[m] / z_sum;
        if (alpha_m.real() == 0.0 && alpha_m.imag() == 0.0) continue;
        const double* gm_re = all_gre.row_ptr(m * ns + s);
        const double* gm_im = all_gim.row_ptr(m * ns + s);
        for (std::size_t d = 0; d < D; ++d) {
          gbar_re[d] += alpha_m.real() * gm_re[d] - alpha_m.imag() * gm_im[d];
          gbar_im[d] += alpha_m.real() * gm_im[d] + alpha_m.imag() * gm_re[d];
        }
      }

      std::complex<double> lap_c(0.0, 0.0);
      for (std::size_t m = 0; m < nt; ++m) {
        const std::complex<double> alpha_m = z[m] / z_sum;
        if (alpha_m.real() == 0.0 && alpha_m.imag() == 0.0) continue;
        const double* gm_re = all_gre.row_ptr(m * ns + s);
        const double* gm_im = all_gim.row_ptr(m * ns + s);
        std::complex<double> diff_sq(0.0, 0.0);
        for (std::size_t d = 0; d < D; ++d) {
          const double dr = gm_re[d] - gbar_re[d];
          const double di = gm_im[d] - gbar_im[d];
          diff_sq += std::complex<double>(dr * dr - di * di, 2.0 * dr * di);
        }
        const std::complex<double> lm_c(all_jets[m * ns + s].lap_log_abs,
                                        all_jets[m * ns + s].lap_phase);
        lap_c += alpha_m * (lm_c + diff_sq);
      }

      jets_out[s].lap_log_abs = lap_c.real();
      jets_out[s].lap_phase = lap_c.imag();
      if (!grad_log_abs_s_x_d.empty()) {
        std::memcpy(grad_log_abs_s_x_d.row_ptr(s), gbar_re, D * sizeof(double));
      }
      if (!grad_phase_s_x_d.empty()) {
        std::memcpy(grad_phase_s_x_d.row_ptr(s), gbar_im, D * sizeof(double));
      }
    }
  }
}

PsiVal SymmetryProjectedWavefunction::eval_param_grad(core::ConstMatrixView R,
                                                      double* dtheta_log_abs_out,
                                                      double* dtheta_phase_out,
                                                      core::Arena& arena,
                                                      KfacBlockAccumulator* kfac_acc) const {
  const std::size_t P = num_params();
  if (num_states() == 1) {
    PsiVal out{};
    core::MatrixView<double> dp_re =
        (dtheta_log_abs_out != nullptr && P > 0) ? core::MatrixView<double>(dtheta_log_abs_out, 1, P, P)
                                                 : core::MatrixView<double>{};
    core::MatrixView<double> dp_im =
        (dtheta_phase_out != nullptr && P > 0) ? core::MatrixView<double>(dtheta_phase_out, 1, P, P)
                                               : core::MatrixView<double>{};
    eval_states_param_grad(R, &out, dp_re, dp_im, arena, kfac_acc);
    return out;
  }

  core::ArenaScope scope(arena);
  const std::size_t ns = num_states();
  auto* states = arena.alloc<PsiVal>(ns);
  core::MatrixView<double> dp_re =
      (P > 0) ? core::make_arena_matrix<double>(arena, ns, P, true) : core::MatrixView<double>{};
  core::MatrixView<double> dp_im =
      (is_complex() && P > 0) ? core::make_arena_matrix<double>(arena, ns, P, true)
                              : core::MatrixView<double>{};
  eval_states_param_grad(R, states, dp_re, dp_im, arena, kfac_acc);
  if (dtheta_log_abs_out != nullptr && P > 0) {
    std::memcpy(dtheta_log_abs_out, dp_re.row_ptr(0), P * sizeof(double));
  }
  if (dtheta_phase_out != nullptr && P > 0) {
    if (is_complex()) {
      std::memcpy(dtheta_phase_out, dp_im.row_ptr(0), P * sizeof(double));
    } else {
      std::memset(dtheta_phase_out, 0, P * sizeof(double));
    }
  }
  return states[0];
}

void SymmetryProjectedWavefunction::eval_states_param_grad(
    core::ConstMatrixView R,
    PsiVal* states_out,
    core::MatrixView<double> dtheta_log_abs_s_x_p,
    core::MatrixView<double> dtheta_phase_s_x_p,
    core::Arena& arena,
    KfacBlockAccumulator* kfac_acc) const {
  const std::size_t ne = system().num_electrons();
  const std::size_t ns = num_states();
  const std::size_t nt = terms_.size();
  const std::size_t P = num_params();
  const bool cplx = is_complex();

  if (!dtheta_log_abs_s_x_p.empty() && P > 0) dtheta_log_abs_s_x_p.fill(0.0);
  if (!dtheta_phase_s_x_p.empty() && P > 0) dtheta_phase_s_x_p.fill(0.0);

  if (P == 0) {
    eval_states_log_psi(R, states_out, arena);
    return;
  }

  core::ArenaScope scope(arena);
  const core::ConstMatrixView R_ne3 = as_n3_view(R, ne, arena);
  core::MatrixView<double> R_rot = core::make_arena_matrix<double>(arena, ne, 3, false);

  auto* all_vals = arena.alloc<PsiVal>(nt * ns);
  core::MatrixView<double> all_dre = core::make_arena_matrix<double>(arena, nt * ns, P, true);
  core::MatrixView<double> all_dim =
      cplx ? core::make_arena_matrix<double>(arena, nt * ns, P, true)
           : core::MatrixView<double>{};

  for (std::size_t m = 0; m < nt; ++m) {
    core::ConstMatrixView R_m = R_ne3;
    if (!is_identity_[m]) {
      transform_positions_3d(R_ne3, terms_[m].matrix, origin_, R_rot);
      R_m = R_rot;
    }
    core::MatrixView<double> dre_m(all_dre.row_ptr(m * ns), ns, P, all_dre.ld());
    core::MatrixView<double> dim_m =
        cplx ? core::MatrixView<double>(all_dim.row_ptr(m * ns), ns, P, all_dim.ld())
             : core::MatrixView<double>{};
    inner_->eval_states_param_grad(
        R_m, all_vals + m * ns, dre_m, dim_m, arena, (m == 0) ? kfac_acc : nullptr);
  }

  for (std::size_t s = 0; s < ns; ++s) {
    double shift = -1e30;
    bool any_valid = false;
    for (std::size_t m = 0; m < nt; ++m) {
      const double cm = terms_[m].coeff;
      const double lm = all_vals[m * ns + s].log_abs;
      if (cm != 0.0 && std::isfinite(lm)) {
        shift = any_valid ? std::max(shift, lm) : lm;
        any_valid = true;
      }
    }
    if (!any_valid) {
      states_out[s] = PsiVal{cplx ? 0.0 : 1.0, -std::numeric_limits<double>::infinity(), cplx};
      continue;
    }

    if (!cplx) {
      auto* w = arena.alloc<double>(nt);
      double w_sum = 0.0;
      for (std::size_t m = 0; m < nt; ++m) {
        const double cm = terms_[m].coeff;
        const PsiVal& pm = all_vals[m * ns + s];
        w[m] = (cm != 0.0 && std::isfinite(pm.log_abs) && pm.sign_or_phase != 0.0)
                   ? (cm * pm.sign_or_phase * std::exp(pm.log_abs - shift))
                   : 0.0;
        w_sum += w[m];
      }
      const double abs_sum = std::abs(w_sum);
      states_out[s] = PsiVal{(w_sum < 0.0) ? -1.0 : 1.0,
                             (abs_sum > 0.0) ? (shift + std::log(abs_sum))
                                             : -std::numeric_limits<double>::infinity(),
                             false};
      if (abs_sum > 0.0 && !dtheta_log_abs_s_x_p.empty()) {
        double* out_re = dtheta_log_abs_s_x_p.row_ptr(s);
        for (std::size_t m = 0; m < nt; ++m) {
          const double alpha_m = w[m] / w_sum;
          if (alpha_m == 0.0) continue;
          core::linalg::axpy(P, alpha_m, all_dre.row_ptr(m * ns + s), out_re);
        }
      }
    } else {
      auto* z = arena.alloc<std::complex<double>>(nt);
      std::complex<double> z_sum(0.0, 0.0);
      for (std::size_t m = 0; m < nt; ++m) {
        const double cm = terms_[m].coeff;
        const PsiVal& pm = all_vals[m * ns + s];
        if (cm != 0.0 && std::isfinite(pm.log_abs)) {
          const double mag = cm * std::exp(pm.log_abs - shift);
          z[m] = {mag * std::cos(pm.sign_or_phase), mag * std::sin(pm.sign_or_phase)};
        } else {
          z[m] = {0.0, 0.0};
        }
        z_sum += z[m];
      }
      const double mag = std::abs(z_sum);
      states_out[s] = PsiVal{std::atan2(z_sum.imag(), z_sum.real()),
                             (mag > 0.0) ? (shift + std::log(mag))
                                         : -std::numeric_limits<double>::infinity(),
                             true};
      if (mag > 0.0) {
        double* out_re = dtheta_log_abs_s_x_p.empty() ? nullptr : dtheta_log_abs_s_x_p.row_ptr(s);
        double* out_im = dtheta_phase_s_x_p.empty() ? nullptr : dtheta_phase_s_x_p.row_ptr(s);
        for (std::size_t m = 0; m < nt; ++m) {
          const std::complex<double> alpha_m = z[m] / z_sum;
          if (alpha_m.real() == 0.0 && alpha_m.imag() == 0.0) continue;
          const double* dm_re = all_dre.row_ptr(m * ns + s);
          const double* dm_im = all_dim.row_ptr(m * ns + s);
          if (out_re != nullptr) {
            for (std::size_t p = 0; p < P; ++p) {
              out_re[p] += alpha_m.real() * dm_re[p] - alpha_m.imag() * dm_im[p];
            }
          }
          if (out_im != nullptr) {
            for (std::size_t p = 0; p < P; ++p) {
              out_im[p] += alpha_m.real() * dm_im[p] + alpha_m.imag() * dm_re[p];
            }
          }
        }
      }
    }
  }
}

// -----------------------------------------------------------------------------
// Hermitian PSD Symmetry Penalty & Zero-Variance Diagnostics
// -----------------------------------------------------------------------------

SymmetryPenaltyEvaluator::SymmetryPenaltyEvaluator(std::vector<SymmetryOp> ops,
                                                   std::array<double, 3> origin,
                                                   double log_ratio_clip)
    : origin_(origin), log_ratio_clip_(log_ratio_clip) {
  std::vector<SymmetryTerm> static_terms;
  const Mat3 eye = identity_matrix_3x3();
  for (const auto& op : ops) {
    if (op.weight == 0.0) continue;
    if (op.kind == SymmetryOpKind::kRandomSO3) {
      so3_weight_ += op.weight;
    } else {
      auto [c0_i, terms_i] = expand_squared_class_op(op);
      static_terms.push_back(SymmetryTerm{eye, op.weight * c0_i});
      for (const auto& t : terms_i) {
        static_terms.push_back(SymmetryTerm{t.matrix, op.weight * t.coeff});
      }
    }
  }
  std::tie(c0_total_, unique_terms_) = deduplicate_terms(static_terms);
}

std::complex<double> SymmetryPenaltyEvaluator::eval_single_state(const Wavefunction& wf,
                                                                 core::ConstMatrixView R,
                                                                 core::Arena& arena,
                                                                 core::PCG64* rng) const {
  const std::size_t ne = wf.system().num_electrons();
  const bool cplx = wf.is_complex();

  core::ArenaScope scope(arena);
  const core::ConstMatrixView R_ne3 = as_n3_view(R, ne, arena);
  core::MatrixView<double> R_g = core::make_arena_matrix<double>(arena, ne, 3, false);

  const PsiVal psi_0 = wf.eval_log_psi(R_ne3, arena);
  std::complex<double> acc(c0_total_, 0.0);

  for (const auto& t : unique_terms_) {
    transform_positions_3d(R_ne3, t.matrix, origin_, R_g);
    const PsiVal psi_g = wf.eval_log_psi(R_g, arena);
    acc += t.coeff * wavefunction_ratio_clipped(psi_0, psi_g, cplx, log_ratio_clip_);
  }

  if (so3_weight_ > 0.0) {
    if (rng == nullptr) {
      throw std::invalid_argument("SymmetryPenaltyEvaluator with random_so3 requires non-null PCG64");
    }
    const Mat3 Q = random_so3_matrix(*rng);
    const Mat3 QT = mat3_transpose(Q);
    transform_positions_3d(R_ne3, Q, origin_, R_g);
    const PsiVal psi_p = wf.eval_log_psi(R_g, arena);
    transform_positions_3d(R_ne3, QT, origin_, R_g);
    const PsiVal psi_m = wf.eval_log_psi(R_g, arena);
    const std::complex<double> rp = wavefunction_ratio_clipped(psi_0, psi_p, cplx, log_ratio_clip_);
    const std::complex<double> rm = wavefunction_ratio_clipped(psi_0, psi_m, cplx, log_ratio_clip_);
    acc += so3_weight_ * (std::complex<double>(2.0, 0.0) - rp - rm);
  }
  return acc;
}

void SymmetryPenaltyEvaluator::eval_multi_state(const Wavefunction& wf,
                                                core::ConstMatrixView R_concat,
                                                core::MatrixView<double> out_re_s_x_s,
                                                core::MatrixView<double> out_im_s_x_s,
                                                core::Arena& arena,
                                                core::PCG64* rng) const {
  const std::size_t S = wf.num_states();
  const std::size_t ne = wf.system().num_electrons();
  const std::size_t total_rows = S * ne;
  const bool cplx = wf.is_complex();
  assert(out_re_s_x_s.rows() == S && out_re_s_x_s.cols() == S);

  core::ArenaScope scope(arena);
  const core::ConstMatrixView R_all = as_n3_view(R_concat, total_rows, arena);
  core::MatrixView<double> R_g = core::make_arena_matrix<double>(arena, total_rows, 3, false);

  core::MatrixView<double> s0 = core::make_arena_matrix<double>(arena, S, S, false);
  core::MatrixView<double> l0 = core::make_arena_matrix<double>(arena, S, S, false);
  core::MatrixView<double> sg = core::make_arena_matrix<double>(arena, S, S, false);
  core::MatrixView<double> lg = core::make_arena_matrix<double>(arena, S, S, false);

  eval_state_matrix(wf, R_all, s0, l0, arena);
  double log_max = -std::numeric_limits<double>::infinity();
  for (std::size_t j = 0; j < S; ++j) {
    for (std::size_t i = 0; i < S; ++i) {
      log_max = std::max(log_max, l0(j, i));
    }
  }

  auto* psi_0 = arena.alloc<std::complex<double>>(S * S);
  auto* acc = arena.alloc<std::complex<double>>(S * S);
  for (std::size_t j = 0; j < S; ++j) {
    for (std::size_t i = 0; i < S; ++i) {
      const double mag = std::exp(l0(j, i) - log_max);
      const std::complex<double> val =
          cplx ? std::complex<double>(mag * std::cos(s0(j, i)), mag * std::sin(s0(j, i)))
               : std::complex<double>(s0(j, i) * mag, 0.0);
      psi_0[j * S + i] = val;
      acc[j * S + i] = c0_total_ * val;
    }
  }

  auto accum_rot = [&](const Mat3& M, double coeff) {
    transform_positions_3d(R_all, M, origin_, R_g);
    eval_state_matrix(wf, R_g, sg, lg, arena);
    for (std::size_t j = 0; j < S; ++j) {
      for (std::size_t i = 0; i < S; ++i) {
        double dlog = lg(j, i) - log_max;
        if (log_ratio_clip_ > 0.0) {
          dlog = std::clamp(dlog, -log_ratio_clip_, log_ratio_clip_);
        }
        const double mag = std::exp(dlog);
        const std::complex<double> pg =
            cplx ? std::complex<double>(mag * std::cos(sg(j, i)), mag * std::sin(sg(j, i)))
                 : std::complex<double>(sg(j, i) * mag, 0.0);
        acc[j * S + i] += coeff * pg;
      }
    }
  };

  for (const auto& t : unique_terms_) {
    accum_rot(t.matrix, t.coeff);
  }
  if (so3_weight_ > 0.0) {
    if (rng == nullptr) {
      throw std::invalid_argument("SymmetryPenaltyEvaluator with random_so3 requires non-null PCG64");
    }
    for (std::size_t idx = 0; idx < S * S; ++idx) {
      acc[idx] += (2.0 * so3_weight_) * psi_0[idx];
    }
    const Mat3 Q = random_so3_matrix(*rng);
    accum_rot(Q, -so3_weight_);
    accum_rot(mat3_transpose(Q), -so3_weight_);
  }

  auto* psi_0_inv = arena.alloc<std::complex<double>>(S * S);
  double ph_unused = 0.0, log_unused = 0.0;
  complex_slogdet_and_inv(psi_0, S, psi_0_inv, ph_unused, log_unused, arena);

  for (std::size_t i = 0; i < S; ++i) {
    for (std::size_t k = 0; k < S; ++k) {
      std::complex<double> sum(0.0, 0.0);
      for (std::size_t j = 0; j < S; ++j) {
        sum += psi_0_inv[i * S + j] * acc[j * S + k];
      }
      out_re_s_x_s(i, k) = sum.real();
      if (!out_im_s_x_s.empty()) {
        out_im_s_x_s(i, k) = sum.imag();
      }
    }
  }
}

SymmetryObservableEvaluator::SymmetryObservableEvaluator(std::vector<SymmetryOp> ops,
                                                         std::array<double, 3> origin,
                                                         double log_ratio_clip)
    : origin_(origin), log_ratio_clip_(log_ratio_clip) {
  for (const auto& op : ops) {
    if (op.kind != SymmetryOpKind::kRandomSO3) {
      static_ops_.push_back(op);
    }
  }
  op_mat_indices_.resize(static_ops_.size());
  for (std::size_t i = 0; i < static_ops_.size(); ++i) {
    for (const auto& m : static_ops_[i].matrices) {
      std::size_t found = unique_mats_.size();
      for (std::size_t j = 0; j < unique_mats_.size(); ++j) {
        if (mat3_allclose(m, unique_mats_[j], 1e-6)) {
          found = j;
          break;
        }
      }
      if (found == unique_mats_.size()) {
        unique_mats_.push_back(m);
      }
      op_mat_indices_[i].push_back(found);
    }
  }
}

void SymmetryObservableEvaluator::eval_walker(const Wavefunction& wf,
                                              core::ConstMatrixView R,
                                              core::MatrixView<double> k_and_k2_out,
                                              core::Arena& arena) const {
  const std::size_t n_ops = static_ops_.size();
  if (n_ops == 0) return;
  assert(k_and_k2_out.rows() == n_ops && k_and_k2_out.cols() == 2);

  const std::size_t ne = wf.system().num_electrons();
  const bool cplx = wf.is_complex();

  core::ArenaScope scope(arena);
  const core::ConstMatrixView R_ne3 = as_n3_view(R, ne, arena);
  core::MatrixView<double> R_g = core::make_arena_matrix<double>(arena, ne, 3, false);

  const PsiVal psi_0 = wf.eval_log_psi(R_ne3, arena);
  auto* ratios = arena.alloc<std::complex<double>>(unique_mats_.size());
  for (std::size_t j = 0; j < unique_mats_.size(); ++j) {
    transform_positions_3d(R_ne3, unique_mats_[j], origin_, R_g);
    const PsiVal psi_g = wf.eval_log_psi(R_g, arena);
    ratios[j] = wavefunction_ratio_clipped(psi_0, psi_g, cplx, log_ratio_clip_);
  }

  for (std::size_t i = 0; i < n_ops; ++i) {
    std::complex<double> k_sum(0.0, 0.0);
    for (std::size_t idx : op_mat_indices_[i]) {
      k_sum += ratios[idx];
    }
    const std::complex<double> k_val = k_sum / static_cast<double>(op_mat_indices_[i].size());
    k_and_k2_out(i, 0) = k_val.real();
    k_and_k2_out(i, 1) = std::norm(k_val);
  }
}

SymmetryStatsReport SymmetryObservableEvaluator::summarize(core::ConstMatrixView mean_k_and_k2,
                                                           double err_tol,
                                                           double var_tol) const {
  assert(mean_k_and_k2.rows() == static_ops_.size() && mean_k_and_k2.cols() == 2);
  SymmetryStatsReport rep;
  rep.ops.reserve(static_ops_.size());
  for (std::size_t i = 0; i < static_ops_.size(); ++i) {
    const double mean_k = mean_k_and_k2(i, 0);
    const double var_k = std::max(0.0, mean_k_and_k2(i, 1) - mean_k * mean_k);
    const double err_k = std::abs(mean_k - static_ops_[i].target);
    rep.ops.push_back(SymmetryOpSummary{
        static_ops_[i].name, mean_k, static_ops_[i].target, err_k, var_k});
    rep.max_err = std::max(rep.max_err, err_k);
    rep.max_var = std::max(rep.max_var, var_k);
  }
  rep.passed = (rep.max_err < err_tol) && (rep.max_var < var_tol);
  return rep;
}

// -----------------------------------------------------------------------------
// Excited-State Multi-State Wrappers (`eval_state_matrix`, `StateTraceWavefunction`,
// `TotalAnsatzWavefunction`)
// -----------------------------------------------------------------------------

void eval_state_matrix(const Wavefunction& inner,
                       core::ConstMatrixView R_concat,
                       core::MatrixView<double> sign_or_phase_s_x_s,
                       core::MatrixView<double> log_abs_s_x_s,
                       core::Arena& arena) {
  const std::size_t S = inner.num_states();
  const std::size_t ne = inner.system().num_electrons();
  const std::size_t nd = static_cast<std::size_t>(inner.system().ndim);
  assert(R_concat.size() == S * ne * nd);
  assert(sign_or_phase_s_x_s.rows() == S && sign_or_phase_s_x_s.cols() == S);
  assert(log_abs_s_x_s.rows() == S && log_abs_s_x_s.cols() == S);

  core::ArenaScope scope(arena);
  core::MatrixView<double> R_contig;
  const double* base_ptr = nullptr;
  if (R_concat.is_contiguous()) {
    base_ptr = R_concat.data();
  } else {
    R_contig = core::make_arena_matrix<double>(arena, S * ne, nd, false);
    std::size_t flat = 0;
    for (std::size_t r = 0; r < R_concat.rows(); ++r) {
      for (std::size_t c = 0; c < R_concat.cols(); ++c) {
        R_contig.data()[flat++] = R_concat(r, c);
      }
    }
    base_ptr = R_contig.data();
  }

  auto* row_states = arena.alloc<PsiVal>(S);
  for (std::size_t j = 0; j < S; ++j) {
    core::ConstMatrixView R_j(base_ptr + j * ne * nd, ne, nd, nd);
    inner.eval_states_log_psi(R_j, row_states, arena);
    for (std::size_t i = 0; i < S; ++i) {
      sign_or_phase_s_x_s(j, i) = row_states[i].sign_or_phase;
      log_abs_s_x_s(j, i) = row_states[i].log_abs;
    }
  }
}

StateTraceWavefunction::StateTraceWavefunction(std::shared_ptr<Wavefunction> inner)
    : inner_(std::move(inner)),
      n_states_(inner_ ? inner_->num_states() : 0),
      meta_sys_(inner_ ? make_meta_system_spec(inner_->system(), inner_->num_states())
                       : SystemSpec{}) {
  if (!inner_ || n_states_ == 0) {
    throw std::invalid_argument("StateTraceWavefunction requires valid inner wavefunction");
  }
}

PsiVal StateTraceWavefunction::eval_log_psi(core::ConstMatrixView R_concat,
                                            core::Arena& arena) const {
  core::ArenaScope scope(arena);
  core::MatrixView<double> s_mat = core::make_arena_matrix<double>(arena, n_states_, n_states_, false);
  core::MatrixView<double> l_mat = core::make_arena_matrix<double>(arena, n_states_, n_states_, false);
  eval_state_matrix(*inner_, R_concat, s_mat, l_mat, arena);

  const bool cplx = is_complex();
  double sign_or_phase = cplx ? 0.0 : 1.0;
  double log_sum = 0.0;
  for (std::size_t j = 0; j < n_states_; ++j) {
    log_sum += l_mat(j, j);
    if (cplx) {
      sign_or_phase += s_mat(j, j);
    } else {
      sign_or_phase *= s_mat(j, j);
    }
  }
  if (cplx) {
    sign_or_phase = std::atan2(std::sin(sign_or_phase), std::cos(sign_or_phase));
  }
  return PsiVal{sign_or_phase, log_sum, cplx};
}

JetEvalResult StateTraceWavefunction::eval_jet(core::ConstMatrixView R_concat,
                                               double* grad_log_abs_out,
                                               double* grad_phase_out,
                                               core::Arena& arena,
                                               const double* metric_chol_LT) const {
  const std::size_t ne = inner_->system().num_electrons();
  const std::size_t nd = static_cast<std::size_t>(inner_->system().ndim);
  const std::size_t D1 = ne * nd;
  const bool cplx = is_complex();
  assert(R_concat.size() == n_states_ * D1);

  core::ArenaScope scope(arena);
  const core::ConstMatrixView R_all = as_n3_view(R_concat, n_states_ * ne, arena);

  auto* jets_j = arena.alloc<JetEvalResult>(n_states_);
  core::MatrixView<double> gre_j = core::make_arena_matrix<double>(arena, n_states_, D1, true);
  core::MatrixView<double> gim_j =
      cplx ? core::make_arena_matrix<double>(arena, n_states_, D1, true)
           : core::MatrixView<double>{};

  double sign_or_phase = cplx ? 0.0 : 1.0;
  double log_sum = 0.0;
  double lap_re = 0.0;
  double lap_im = 0.0;

  if (!cplx && grad_phase_out != nullptr) {
    std::memset(grad_phase_out, 0, n_states_ * D1 * sizeof(double));
  }

  for (std::size_t j = 0; j < n_states_; ++j) {
    core::ConstMatrixView R_j(R_all.row_ptr(j * ne), ne, nd, R_all.ld());
    const double* L_j = (metric_chol_LT != nullptr) ? (metric_chol_LT + 9 * j * ne) : nullptr;
    inner_->eval_states_jet(R_j, jets_j, gre_j, gim_j, arena, L_j);

    log_sum += jets_j[j].psi.log_abs;
    lap_re += jets_j[j].lap_log_abs;
    if (cplx) {
      sign_or_phase += jets_j[j].psi.sign_or_phase;
      lap_im += jets_j[j].lap_phase;
    } else {
      sign_or_phase *= jets_j[j].psi.sign_or_phase;
    }

    if (grad_log_abs_out != nullptr) {
      std::memcpy(grad_log_abs_out + j * D1, gre_j.row_ptr(j), D1 * sizeof(double));
    }
    if (cplx && grad_phase_out != nullptr) {
      std::memcpy(grad_phase_out + j * D1, gim_j.row_ptr(j), D1 * sizeof(double));
    }
  }

  if (cplx) {
    sign_or_phase = std::atan2(std::sin(sign_or_phase), std::cos(sign_or_phase));
  }
  return JetEvalResult{PsiVal{sign_or_phase, log_sum, cplx}, lap_re, lap_im};
}

PsiVal StateTraceWavefunction::eval_param_grad(core::ConstMatrixView R_concat,
                                               double* dtheta_log_abs_out,
                                               double* dtheta_phase_out,
                                               core::Arena& arena,
                                               KfacBlockAccumulator* kfac_acc) const {
  const std::size_t ne = inner_->system().num_electrons();
  const std::size_t nd = static_cast<std::size_t>(inner_->system().ndim);
  const std::size_t P = num_params();
  const bool cplx = is_complex();

  if (dtheta_log_abs_out != nullptr && P > 0) std::memset(dtheta_log_abs_out, 0, P * sizeof(double));
  if (dtheta_phase_out != nullptr && P > 0) std::memset(dtheta_phase_out, 0, P * sizeof(double));
  if (P == 0) return eval_log_psi(R_concat, arena);

  core::ArenaScope scope(arena);
  const core::ConstMatrixView R_all = as_n3_view(R_concat, n_states_ * ne, arena);
  auto* states_j = arena.alloc<PsiVal>(n_states_);
  core::MatrixView<double> dre_j = core::make_arena_matrix<double>(arena, n_states_, P, true);
  core::MatrixView<double> dim_j =
      cplx ? core::make_arena_matrix<double>(arena, n_states_, P, true)
           : core::MatrixView<double>{};

  double sign_or_phase = cplx ? 0.0 : 1.0;
  double log_sum = 0.0;
  for (std::size_t j = 0; j < n_states_; ++j) {
    core::ConstMatrixView R_j(R_all.row_ptr(j * ne), ne, nd, R_all.ld());
    inner_->eval_states_param_grad(R_j, states_j, dre_j, dim_j, arena, (j == 0) ? kfac_acc : nullptr);
    log_sum += states_j[j].log_abs;
    if (cplx) {
      sign_or_phase += states_j[j].sign_or_phase;
    } else {
      sign_or_phase *= states_j[j].sign_or_phase;
    }
    if (dtheta_log_abs_out != nullptr) {
      core::linalg::axpy(P, 1.0, dre_j.row_ptr(j), dtheta_log_abs_out);
    }
    if (cplx && dtheta_phase_out != nullptr) {
      core::linalg::axpy(P, 1.0, dim_j.row_ptr(j), dtheta_phase_out);
    }
  }
  if (cplx) {
    sign_or_phase = std::atan2(std::sin(sign_or_phase), std::cos(sign_or_phase));
  }
  return PsiVal{sign_or_phase, log_sum, cplx};
}

TotalAnsatzWavefunction::TotalAnsatzWavefunction(std::shared_ptr<Wavefunction> inner)
    : inner_(std::move(inner)),
      n_states_(inner_ ? inner_->num_states() : 0),
      meta_sys_(inner_ ? make_meta_system_spec(inner_->system(), inner_->num_states())
                       : SystemSpec{}) {
  if (!inner_ || n_states_ == 0) {
    throw std::invalid_argument("TotalAnsatzWavefunction requires valid inner wavefunction");
  }
}

PsiVal TotalAnsatzWavefunction::eval_log_psi(core::ConstMatrixView R_concat,
                                             core::Arena& arena) const {
  const std::size_t S = n_states_;
  const bool cplx = is_complex();

  core::ArenaScope scope(arena);
  core::MatrixView<double> s_mat = core::make_arena_matrix<double>(arena, S, S, false);
  core::MatrixView<double> l_mat = core::make_arena_matrix<double>(arena, S, S, false);
  eval_state_matrix(*inner_, R_concat, s_mat, l_mat, arena);

  double log_max = -std::numeric_limits<double>::infinity();
  for (std::size_t j = 0; j < S; ++j) {
    for (std::size_t i = 0; i < S; ++i) {
      log_max = std::max(log_max, l_mat(j, i));
    }
  }
  if (!std::isfinite(log_max)) {
    return PsiVal{0.0, -std::numeric_limits<double>::infinity(), cplx};
  }

  if (!cplx) {
    core::MatrixView<double> M = core::make_arena_matrix<double>(arena, S, S, false);
    for (std::size_t j = 0; j < S; ++j) {
      for (std::size_t i = 0; i < S; ++i) {
        M(j, i) = s_mat(j, i) * std::exp(l_mat(j, i) - log_max);
      }
    }
    const auto sd = core::linalg::slogdet(M, &arena);
    if (sd.sign == 0.0 || !std::isfinite(sd.logabsdet)) {
      return PsiVal{0.0, -std::numeric_limits<double>::infinity(), false};
    }
    return PsiVal{sd.sign, sd.logabsdet + static_cast<double>(S) * log_max, false};
  }

  auto* M_c = arena.alloc<std::complex<double>>(S * S);
  for (std::size_t j = 0; j < S; ++j) {
    for (std::size_t i = 0; i < S; ++i) {
      const double mag = std::exp(l_mat(j, i) - log_max);
      M_c[j * S + i] = {mag * std::cos(s_mat(j, i)), mag * std::sin(s_mat(j, i))};
    }
  }
  double phase_out = 0.0, logabsdet = 0.0;
  if (!complex_slogdet_and_inv(M_c, S, nullptr, phase_out, logabsdet, arena)) {
    return PsiVal{0.0, -std::numeric_limits<double>::infinity(), true};
  }
  return PsiVal{phase_out, logabsdet + static_cast<double>(S) * log_max, true};
}

JetEvalResult TotalAnsatzWavefunction::eval_jet(core::ConstMatrixView R_concat,
                                                double* grad_log_abs_out,
                                                double* grad_phase_out,
                                                core::Arena& arena,
                                                const double* metric_chol_LT) const {
  const std::size_t S = n_states_;
  const std::size_t ne = inner_->system().num_electrons();
  const std::size_t nd = static_cast<std::size_t>(inner_->system().ndim);
  const std::size_t D1 = ne * nd;
  const bool cplx = is_complex();
  assert(R_concat.size() == S * D1);

  if (!cplx && grad_phase_out != nullptr) {
    std::memset(grad_phase_out, 0, S * D1 * sizeof(double));
  }

  core::ArenaScope scope(arena);
  const core::ConstMatrixView R_all = as_n3_view(R_concat, S * ne, arena);

  auto* all_jets = arena.alloc<JetEvalResult>(S * S);
  core::MatrixView<double> all_gre = core::make_arena_matrix<double>(arena, S * S, D1, true);
  core::MatrixView<double> all_gim =
      cplx ? core::make_arena_matrix<double>(arena, S * S, D1, true)
           : core::MatrixView<double>{};

  double log_max = -std::numeric_limits<double>::infinity();
  for (std::size_t j = 0; j < S; ++j) {
    core::ConstMatrixView R_j(R_all.row_ptr(j * ne), ne, nd, R_all.ld());
    const double* L_j = (metric_chol_LT != nullptr) ? (metric_chol_LT + 9 * j * ne) : nullptr;
    core::MatrixView<double> gre_j(all_gre.row_ptr(j * S), S, D1, all_gre.ld());
    core::MatrixView<double> gim_j =
        cplx ? core::MatrixView<double>(all_gim.row_ptr(j * S), S, D1, all_gim.ld())
             : core::MatrixView<double>{};
    inner_->eval_states_jet(R_j, all_jets + j * S, gre_j, gim_j, arena, L_j);
    for (std::size_t i = 0; i < S; ++i) {
      log_max = std::max(log_max, all_jets[j * S + i].psi.log_abs);
    }
  }

  if (!std::isfinite(log_max)) {
    if (grad_log_abs_out != nullptr) std::memset(grad_log_abs_out, 0, S * D1 * sizeof(double));
    if (grad_phase_out != nullptr) std::memset(grad_phase_out, 0, S * D1 * sizeof(double));
    return JetEvalResult{PsiVal{0.0, -std::numeric_limits<double>::infinity(), cplx}, 0.0, 0.0};
  }

  if (!cplx) {
    core::MatrixView<double> M = core::make_arena_matrix<double>(arena, S, S, false);
    core::MatrixView<double> M_inv = core::make_arena_matrix<double>(arena, S, S, false);
    for (std::size_t j = 0; j < S; ++j) {
      for (std::size_t i = 0; i < S; ++i) {
        const PsiVal& pji = all_jets[j * S + i].psi;
        M(j, i) = std::isfinite(pji.log_abs) ? (pji.sign_or_phase * std::exp(pji.log_abs - log_max))
                                             : 0.0;
      }
    }
    const auto sd = core::linalg::slogdet_and_inv(M, M_inv, &arena);
    if (sd.sign == 0.0 || !std::isfinite(sd.logabsdet)) {
      if (grad_log_abs_out != nullptr) std::memset(grad_log_abs_out, 0, S * D1 * sizeof(double));
      return JetEvalResult{PsiVal{0.0, -std::numeric_limits<double>::infinity(), false}, 0.0, 0.0};
    }

    auto* gbar_j = arena.alloc<double>(D1);
    double total_lap = 0.0;
    for (std::size_t j = 0; j < S; ++j) {
      std::memset(gbar_j, 0, D1 * sizeof(double));
      for (std::size_t i = 0; i < S; ++i) {
        const double w_ji = M_inv(i, j) * M(j, i);
        if (w_ji == 0.0) continue;
        const double* g_ji = all_gre.row_ptr(j * S + i);
        for (std::size_t d = 0; d < D1; ++d) {
          gbar_j[d] += w_ji * g_ji[d];
        }
      }
      double lap_j = 0.0;
      for (std::size_t i = 0; i < S; ++i) {
        const double w_ji = M_inv(i, j) * M(j, i);
        if (w_ji == 0.0) continue;
        const double* g_ji = all_gre.row_ptr(j * S + i);
        double diff_norm2 = 0.0;
        for (std::size_t d = 0; d < D1; ++d) {
          const double diff = g_ji[d] - gbar_j[d];
          diff_norm2 += diff * diff;
        }
        lap_j += w_ji * (all_jets[j * S + i].lap_log_abs + diff_norm2);
      }
      total_lap += lap_j;
      if (grad_log_abs_out != nullptr) {
        std::memcpy(grad_log_abs_out + j * D1, gbar_j, D1 * sizeof(double));
      }
    }

    return JetEvalResult{
        PsiVal{sd.sign, sd.logabsdet + static_cast<double>(S) * log_max, false}, total_lap, 0.0};
  }

  // Complex meta-Slater determinant:
  auto* M_c = arena.alloc<std::complex<double>>(S * S);
  auto* M_inv_c = arena.alloc<std::complex<double>>(S * S);
  for (std::size_t j = 0; j < S; ++j) {
    for (std::size_t i = 0; i < S; ++i) {
      const PsiVal& pji = all_jets[j * S + i].psi;
      if (std::isfinite(pji.log_abs)) {
        const double mag = std::exp(pji.log_abs - log_max);
        M_c[j * S + i] = {mag * std::cos(pji.sign_or_phase), mag * std::sin(pji.sign_or_phase)};
      } else {
        M_c[j * S + i] = {0.0, 0.0};
      }
    }
  }
  double phase_out = 0.0, logabsdet = 0.0;
  if (!complex_slogdet_and_inv(M_c, S, M_inv_c, phase_out, logabsdet, arena)) {
    if (grad_log_abs_out != nullptr) std::memset(grad_log_abs_out, 0, S * D1 * sizeof(double));
    if (grad_phase_out != nullptr) std::memset(grad_phase_out, 0, S * D1 * sizeof(double));
    return JetEvalResult{PsiVal{0.0, -std::numeric_limits<double>::infinity(), true}, 0.0, 0.0};
  }

  auto* gbar_re = arena.alloc<double>(D1);
  auto* gbar_im = arena.alloc<double>(D1);
  std::complex<double> total_lap_c(0.0, 0.0);

  for (std::size_t j = 0; j < S; ++j) {
    std::memset(gbar_re, 0, D1 * sizeof(double));
    std::memset(gbar_im, 0, D1 * sizeof(double));
    for (std::size_t i = 0; i < S; ++i) {
      const std::complex<double> w_ji = M_inv_c[i * S + j] * M_c[j * S + i];
      const double* gr = all_gre.row_ptr(j * S + i);
      const double* gi = all_gim.row_ptr(j * S + i);
      for (std::size_t d = 0; d < D1; ++d) {
        gbar_re[d] += w_ji.real() * gr[d] - w_ji.imag() * gi[d];
        gbar_im[d] += w_ji.real() * gi[d] + w_ji.imag() * gr[d];
      }
    }
    for (std::size_t i = 0; i < S; ++i) {
      const std::complex<double> w_ji = M_inv_c[i * S + j] * M_c[j * S + i];
      const double* gr = all_gre.row_ptr(j * S + i);
      const double* gi = all_gim.row_ptr(j * S + i);
      std::complex<double> diff_sq(0.0, 0.0);
      for (std::size_t d = 0; d < D1; ++d) {
        const double dr = gr[d] - gbar_re[d];
        const double di = gi[d] - gbar_im[d];
        diff_sq += std::complex<double>(dr * dr - di * di, 2.0 * dr * di);
      }
      const std::complex<double> l_ji(all_jets[j * S + i].lap_log_abs,
                                      all_jets[j * S + i].lap_phase);
      total_lap_c += w_ji * (l_ji + diff_sq);
    }
    if (grad_log_abs_out != nullptr) {
      std::memcpy(grad_log_abs_out + j * D1, gbar_re, D1 * sizeof(double));
    }
    if (grad_phase_out != nullptr) {
      std::memcpy(grad_phase_out + j * D1, gbar_im, D1 * sizeof(double));
    }
  }

  return JetEvalResult{PsiVal{phase_out, logabsdet + static_cast<double>(S) * log_max, true},
                       total_lap_c.real(),
                       total_lap_c.imag()};
}

PsiVal TotalAnsatzWavefunction::eval_param_grad(core::ConstMatrixView R_concat,
                                                double* dtheta_log_abs_out,
                                                double* dtheta_phase_out,
                                                core::Arena& arena,
                                                KfacBlockAccumulator* kfac_acc) const {
  const std::size_t S = n_states_;
  const std::size_t ne = inner_->system().num_electrons();
  const std::size_t nd = static_cast<std::size_t>(inner_->system().ndim);
  const std::size_t P = num_params();
  const bool cplx = is_complex();

  if (dtheta_log_abs_out != nullptr && P > 0) std::memset(dtheta_log_abs_out, 0, P * sizeof(double));
  if (dtheta_phase_out != nullptr && P > 0) std::memset(dtheta_phase_out, 0, P * sizeof(double));
  if (P == 0) return eval_log_psi(R_concat, arena);

  core::ArenaScope scope(arena);
  const core::ConstMatrixView R_all = as_n3_view(R_concat, S * ne, arena);

  auto* all_vals = arena.alloc<PsiVal>(S * S);
  core::MatrixView<double> all_dre = core::make_arena_matrix<double>(arena, S * S, P, true);
  core::MatrixView<double> all_dim =
      cplx ? core::make_arena_matrix<double>(arena, S * S, P, true)
           : core::MatrixView<double>{};

  double log_max = -std::numeric_limits<double>::infinity();
  for (std::size_t j = 0; j < S; ++j) {
    core::ConstMatrixView R_j(R_all.row_ptr(j * ne), ne, nd, R_all.ld());
    core::MatrixView<double> dre_j(all_dre.row_ptr(j * S), S, P, all_dre.ld());
    core::MatrixView<double> dim_j =
        cplx ? core::MatrixView<double>(all_dim.row_ptr(j * S), S, P, all_dim.ld())
             : core::MatrixView<double>{};
    inner_->eval_states_param_grad(
        R_j, all_vals + j * S, dre_j, dim_j, arena, (j == 0) ? kfac_acc : nullptr);
    for (std::size_t i = 0; i < S; ++i) {
      log_max = std::max(log_max, all_vals[j * S + i].log_abs);
    }
  }
  if (!std::isfinite(log_max)) {
    return PsiVal{0.0, -std::numeric_limits<double>::infinity(), cplx};
  }

  if (!cplx) {
    core::MatrixView<double> M = core::make_arena_matrix<double>(arena, S, S, false);
    core::MatrixView<double> M_inv = core::make_arena_matrix<double>(arena, S, S, false);
    for (std::size_t j = 0; j < S; ++j) {
      for (std::size_t i = 0; i < S; ++i) {
        const PsiVal& pji = all_vals[j * S + i];
        M(j, i) = std::isfinite(pji.log_abs) ? (pji.sign_or_phase * std::exp(pji.log_abs - log_max))
                                             : 0.0;
      }
    }
    const auto sd = core::linalg::slogdet_and_inv(M, M_inv, &arena);
    if (sd.sign == 0.0 || !std::isfinite(sd.logabsdet)) {
      return PsiVal{0.0, -std::numeric_limits<double>::infinity(), false};
    }
    if (dtheta_log_abs_out != nullptr) {
      for (std::size_t j = 0; j < S; ++j) {
        for (std::size_t i = 0; i < S; ++i) {
          const double w_ji = M_inv(i, j) * M(j, i);
          if (w_ji == 0.0) continue;
          core::linalg::axpy(P, w_ji, all_dre.row_ptr(j * S + i), dtheta_log_abs_out);
        }
      }
    }
    return PsiVal{sd.sign, sd.logabsdet + static_cast<double>(S) * log_max, false};
  }

  auto* M_c = arena.alloc<std::complex<double>>(S * S);
  auto* M_inv_c = arena.alloc<std::complex<double>>(S * S);
  for (std::size_t j = 0; j < S; ++j) {
    for (std::size_t i = 0; i < S; ++i) {
      const PsiVal& pji = all_vals[j * S + i];
      if (std::isfinite(pji.log_abs)) {
        const double mag = std::exp(pji.log_abs - log_max);
        M_c[j * S + i] = {mag * std::cos(pji.sign_or_phase), mag * std::sin(pji.sign_or_phase)};
      } else {
        M_c[j * S + i] = {0.0, 0.0};
      }
    }
  }
  double phase_out = 0.0, logabsdet = 0.0;
  if (!complex_slogdet_and_inv(M_c, S, M_inv_c, phase_out, logabsdet, arena)) {
    return PsiVal{0.0, -std::numeric_limits<double>::infinity(), true};
  }
  for (std::size_t j = 0; j < S; ++j) {
    for (std::size_t i = 0; i < S; ++i) {
      const std::complex<double> w_ji = M_inv_c[i * S + j] * M_c[j * S + i];
      const double* dr = all_dre.row_ptr(j * S + i);
      const double* di = all_dim.row_ptr(j * S + i);
      if (dtheta_log_abs_out != nullptr) {
        for (std::size_t p = 0; p < P; ++p) {
          dtheta_log_abs_out[p] += w_ji.real() * dr[p] - w_ji.imag() * di[p];
        }
      }
      if (dtheta_phase_out != nullptr) {
        for (std::size_t p = 0; p < P; ++p) {
          dtheta_phase_out[p] += w_ji.real() * di[p] + w_ji.imag() * dr[p];
        }
      }
    }
  }
  return PsiVal{phase_out, logabsdet + static_cast<double>(S) * log_max, true};
}

}  // namespace ferminet::net
