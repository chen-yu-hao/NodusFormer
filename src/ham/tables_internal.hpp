#pragma once

#include <cstddef>
#include <cstdint>

namespace ferminet::ham::detail {

struct RawPHCurveCompressed {
  std::int64_t hdr[4];
  const std::int32_t* d4;
  std::size_t n_d4;
};

struct RawPHElementCompressed {
  const char* symbol;
  int z_val;
  std::size_t nk;
  double r_cut_loc;
  double r_cut_l2;
  RawPHCurveCompressed loc_res;
  RawPHCurveCompressed l2_rv;
};

struct RawQuadRuleEntry {
  const char* name;
  int degree;
  bool antipodal;
  bool all_positive;
  std::size_t n_points;
  const double* points_xyz;
  const double* weights;
};

struct RawECPGaussianTerm {
  int l;       // -1 for local channel, >= 0 for semi-local angular channel
  int n;       // PySCF power index: radial factor r^(n - 2) * exp(-alpha * r^2)
  double alpha;
  double coeff;
};

struct RawECPElementEntry {
  const char* symbol;
  int atomic_number;
  int core_electrons;
  std::size_t term_offset;
  std::size_t term_count;
};

struct RawGenPolyTerm {
  int power;
  double alpha;
  double coeff;
};

struct RawGenECPEntry {
  const char* symbol;
  int core_electrons;
  double z_eff;
  bool has_erf_alpha;
  double erf_alpha;
  const RawGenPolyTerm* a_terms;
  std::size_t n_a_terms;
  const RawGenPolyTerm* g_terms;
  std::size_t n_g_terms;
  const RawECPGaussianTerm* local_terms;
  std::size_t n_local_terms;
  const RawECPGaussianTerm* nl_terms;
  std::size_t n_nl_terms;
};

struct RawSTO3GShell {
  int l;
  std::size_t n_prim;
  std::size_t n_ctr;
  std::size_t exp_offset;
  std::size_t coeff_offset;  // row-major [n_prim, n_ctr]
};

struct RawSTO3GElement {
  const char* symbol;
  int atomic_number;
  std::size_t shell_offset;
  std::size_t shell_count;
};

const RawPHElementCompressed* raw_ph_elements(std::size_t& count) noexcept;
const RawQuadRuleEntry* raw_quadrature_rules(std::size_t& count) noexcept;

const RawECPElementEntry* raw_ccecp_elements(std::size_t& count, const RawECPGaussianTerm*& terms_pool) noexcept;
const RawECPElementEntry* raw_bfd_elements(std::size_t& count, const RawECPGaussianTerm*& terms_pool) noexcept;

const RawGenECPEntry* raw_gen_ecp_registry(std::size_t& count) noexcept;
const RawGenECPEntry* raw_gen_ecp_sf6_registry(std::size_t& count) noexcept;
const RawGenECPEntry* raw_gen_ecp_sf6_pure_registry(std::size_t& count) noexcept;

const double* raw_cart2sph_sp(int l, std::size_t& n_cart, std::size_t& n_sph) noexcept;
const RawSTO3GElement* raw_sto3g_elements(std::size_t& count,
                                          const RawSTO3GShell*& shells_pool,
                                          const double*& exps_pool,
                                          const double*& coeffs_pool) noexcept;

}  // namespace ferminet::ham::detail
