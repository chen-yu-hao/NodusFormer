#pragma once

#include <array>
#include <memory>
#include <string>
#include <type_traits>
#include <vector>

#include "ferminet/core/rng.hpp"
#include "ferminet/ham/ecp.hpp"
#include "ferminet/ham/fde.hpp"
#include "ferminet/system.hpp"

namespace ferminet::ham {
struct HamiltonianOptions;
class LocalEnergyEvaluator;
}  // namespace ferminet::ham

namespace ferminet::cuda::detail {

inline constexpr int kMaxEcpChannels = 8;

struct DevExpGroup {
  double alpha;
  double c0;
  double c1;
  double c2;
  double c3;
  int higher_offset;
  int higher_count;
};

struct DevHigherPower {
  int n_power;
  double coeff;
};

struct DevLocalECPAtom {
  int atom_idx;
  double z_eff;
  double z_res;
  double delta_lin;
  double r_cut;
  int group_offset;
  int group_count;
};

struct DevPHAtom {
  int atom_idx;
  int species_id;
  double z_val;
  double r_cut_loc;
  double r_cut_l2;
};

struct DevGenSharedExp {
  double alpha;
  int a_offset;
  int a_count;
  int g_offset;
  int g_count;
};

struct DevGenMassAtom {
  int atom_idx;
  double r_cut_mass;
  int group_offset;
  int group_count;
};

struct DevGenErfTerm {
  int n_power;
  double alpha;
  double coeff;
};

struct DevGenErfAtom {
  int atom_idx;
  double z_eff;
  double erf_alpha;
  double r_cut;
  int term_offset;
  int term_count;
};

enum class DevHookKind : int {
  kNone = 0,
  kLocalEcp = 1,
  kPh = 2,
  kGenErf = 3,
};

struct DevEwaldAtomHook {
  int hook_kind;        // DevHookKind
  int local_entry_idx;  // index in DevLocalECPAtom / DevPHAtom / DevGenErfAtom
  int common_offset;
  int common_count;
  int ew_only_offset;
  int ew_only_count;
  int loc_only_offset;
  int loc_only_count;
};

struct DevNlGaussianTerm {
  int n_power;
  double alpha;
  double coeff;
};

struct DevNlAtom {
  int atom_idx;
  int l_max;
  int n_channels;
  double r_cut;
  int core_rule_idx;
  int ch_term_offset[kMaxEcpChannels];
  int ch_term_count[kMaxEcpChannels];
};

struct DevQuadRule {
  int n_points;
  int degree;
  int pts_offset;      // offset in double [3 * total_pts]
  int weights_offset;  // offset in double [total_pts]
};

static_assert(std::is_trivially_copyable_v<DevExpGroup>);
static_assert(std::is_trivially_copyable_v<DevHigherPower>);
static_assert(std::is_trivially_copyable_v<DevLocalECPAtom>);
static_assert(std::is_trivially_copyable_v<DevPHAtom>);
static_assert(std::is_trivially_copyable_v<DevGenSharedExp>);
static_assert(std::is_trivially_copyable_v<DevGenMassAtom>);
static_assert(std::is_trivially_copyable_v<DevGenErfTerm>);
static_assert(std::is_trivially_copyable_v<DevGenErfAtom>);
static_assert(std::is_trivially_copyable_v<DevEwaldAtomHook>);
static_assert(std::is_trivially_copyable_v<DevNlGaussianTerm>);
static_assert(std::is_trivially_copyable_v<DevNlAtom>);
static_assert(std::is_trivially_copyable_v<DevQuadRule>);

struct ExtractedHamTables {
  std::shared_ptr<void> cpu_eval_erased;
  SystemSpec eff_sys{};
  ham::PPOptions nl_pp_opts{};
  bool has_metric_mass = false;
  bool has_nonlocal_ecp = false;
  bool pbc_enabled = false;
  double v_ii_obc = 0.0;

  std::vector<double> atom_coords;
  std::vector<double> atom_charges;
  std::vector<int> atom_replaces_coulomb;
  std::vector<int> atom_to_local_ecp;

  std::vector<DevLocalECPAtom> loc_ecp_atoms;
  std::vector<DevExpGroup> loc_ecp_groups;
  std::vector<DevHigherPower> loc_ecp_higher;

  int n_ph_atoms = 0;
  int ph_pad_cols = 0;
  int ph_n_grid = 1;
  double ph_inv_dr = 1000.0;
  int n_ph_shifts = 0;
  std::vector<DevPHAtom> ph_atoms;
  std::vector<double> ph_v_loc_padded;
  std::vector<double> ph_v_l2_padded;
  std::vector<double> ph_shifts;

  int n_gen_mass_atoms = 0;
  int n_gen_shifts = 0;
  std::vector<DevGenMassAtom> gen_mass_atoms;
  std::vector<DevGenSharedExp> gen_groups;
  std::vector<double> gen_poly_coeffs;
  std::vector<double> gen_shifts;

  int n_gen_erf_atoms = 0;
  std::vector<DevGenErfAtom> gen_erf_atoms;
  std::vector<DevGenErfTerm> gen_erf_terms;

  double ew_gamma = 0.0;
  double ew_v_ii = 0.0;
  double ew_v_ei_const = 0.0;
  double ew_v_ee_const = 0.0;
  int n_ew_shifts = 0;
  int num_g = 0;
  std::array<double, 9> A_lll{};
  std::array<double, 9> inv_A_lll{};
  std::vector<double> ew_shifts;
  std::vector<double> g_vecs;
  std::vector<double> g_weights;
  std::vector<double> s_ion_re;
  std::vector<double> s_ion_im;
  std::vector<DevEwaldAtomHook> ewald_atom_hooks;
  std::vector<double> ewald_hook_shifts;

  int n_nl_atoms = 0;
  int n_nl_img = 1;
  int outer_rule_idx = 0;
  int max_rule_nq = 1;
  std::vector<DevNlAtom> nl_atoms;
  std::vector<DevNlGaussianTerm> nl_terms;
  std::vector<DevQuadRule> quad_rules;
  std::vector<double> quad_pts;
  std::vector<double> quad_weights;
  std::vector<double> nl_shifts;

  bool fde_enabled = false;
  ham::FDEPotentialSpec fde_spec{};

  bool zora_active = false;
  int zora_potential_kind = 0;
  int zora_so_screening = 0;
  double zora_c = 137.035999084;
  double zora_mapa_p = 8.0;
  std::vector<double> zora_yukawa_amps;
  std::vector<double> zora_yukawa_alphas;
};

ExtractedHamTables* make_extracted_from_sys(const SystemSpec& sys);
ExtractedHamTables* make_extracted_from_opts(const SystemSpec& sys,
                                             const ham::HamiltonianOptions& opts);
ExtractedHamTables* make_extracted_from_pp(const SystemSpec& sys,
                                           const ham::PPOptions& pp_opts,
                                           const std::string& pp_type,
                                           const std::vector<std::string>& pp_symbols);
ExtractedHamTables* make_extracted_from_eval(const ham::LocalEnergyEvaluator& cpu_eval);
void free_extracted_tables(ExtractedHamTables* p) noexcept;
void update_erased_cpu_eval_fde(std::shared_ptr<void>& cpu_eval_erased,
                                const ham::FDEPotentialSpec& spec);

}  // namespace ferminet::cuda::detail
