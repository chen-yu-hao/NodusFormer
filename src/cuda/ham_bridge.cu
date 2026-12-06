#include "ferminet/cuda/ham_vmc.hpp"
#include "ferminet/ham/elements.hpp"
#include "ferminet/ham/gen_ecp.hpp"
#include "ferminet/ham/hamiltonian.hpp"
#include "ferminet/ham/pseudo_hamiltonian.hpp"

#include <algorithm>
#include <array>
#include <cassert>
#include <cctype>
#include <cmath>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace ferminet::cuda::detail {

constexpr int kBridgeMaxEcpChannels = 8;

struct BridgeExpGroup {
  double alpha;
  double c0;
  double c1;
  double c2;
  double c3;
  int higher_offset;
  int higher_count;
};

struct BridgeHigherPower {
  int n_power;
  double coeff;
};

struct BridgeLocalECPAtom {
  int atom_idx;
  double z_eff;
  double z_res;
  double delta_lin;
  double r_cut;
  int group_offset;
  int group_count;
};

struct BridgePHAtom {
  int atom_idx;
  int species_id;
  double z_val;
  double r_cut_loc;
  double r_cut_l2;
};

struct BridgeGenSharedExp {
  double alpha;
  int a_offset;
  int a_count;
  int g_offset;
  int g_count;
};

struct BridgeGenMassAtom {
  int atom_idx;
  double r_cut_mass;
  int group_offset;
  int group_count;
};

struct BridgeGenErfTerm {
  int n_power;
  double alpha;
  double coeff;
};

struct BridgeGenErfAtom {
  int atom_idx;
  double z_eff;
  double erf_alpha;
  double r_cut;
  int term_offset;
  int term_count;
};

struct BridgeEwaldAtomHook {
  int hook_kind;
  int local_entry_idx;
  int common_offset;
  int common_count;
  int ew_only_offset;
  int ew_only_count;
  int loc_only_offset;
  int loc_only_count;
};

struct BridgeNlGaussianTerm {
  int n_power;
  double alpha;
  double coeff;
};

struct BridgeNlAtom {
  int atom_idx;
  int l_max;
  int n_channels;
  double r_cut;
  int core_rule_idx;
  int ch_term_offset[kBridgeMaxEcpChannels];
  int ch_term_count[kBridgeMaxEcpChannels];
};

struct BridgeQuadRule {
  int n_points;
  int degree;
  int pts_offset;
  int weights_offset;
};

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

  std::vector<BridgeLocalECPAtom> loc_ecp_atoms;
  std::vector<BridgeExpGroup> loc_ecp_groups;
  std::vector<BridgeHigherPower> loc_ecp_higher;

  int n_ph_atoms = 0;
  int ph_pad_cols = 0;
  int ph_n_grid = 1;
  double ph_inv_dr = 1000.0;
  int n_ph_shifts = 0;
  std::vector<BridgePHAtom> ph_atoms;
  std::vector<double> ph_v_loc_padded;
  std::vector<double> ph_v_l2_padded;
  std::vector<double> ph_shifts;

  int n_gen_mass_atoms = 0;
  int n_gen_shifts = 0;
  std::vector<BridgeGenMassAtom> gen_mass_atoms;
  std::vector<BridgeGenSharedExp> gen_groups;
  std::vector<double> gen_poly_coeffs;
  std::vector<double> gen_shifts;

  int n_gen_erf_atoms = 0;
  std::vector<BridgeGenErfAtom> gen_erf_atoms;
  std::vector<BridgeGenErfTerm> gen_erf_terms;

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
  std::vector<BridgeEwaldAtomHook> ewald_atom_hooks;
  std::vector<double> ewald_hook_shifts;

  int n_nl_atoms = 0;
  int n_nl_img = 1;
  int outer_rule_idx = 0;
  int max_rule_nq = 1;
  std::vector<BridgeNlAtom> nl_atoms;
  std::vector<BridgeNlGaussianTerm> nl_terms;
  std::vector<BridgeQuadRule> quad_rules;
  std::vector<double> quad_pts;
  std::vector<double> quad_weights;
  std::vector<double> nl_shifts;

  bool fde_enabled = false;
  std::array<int, 3> fde_grid_shape{0, 0, 0};
  std::array<double, 3> fde_box_origin{0, 0, 0};
  std::array<double, 3> fde_spacings{1.0, 1.0, 1.0};
  double fde_const_energy = 0.0;
  std::vector<double> fde_v_emb_3d;
  std::vector<double> fde_r_atoms_B;
  std::vector<double> fde_q_eff_B;

  bool zora_active = false;
  int zora_potential_kind = 0;
  int zora_so_screening = 0;
  double zora_c = 137.035999084;
  double zora_mapa_p = 8.0;
  std::vector<double> zora_yukawa_amps;
  std::vector<double> zora_yukawa_alphas;
};

namespace {

constexpr double kPi = 3.141592653589793238462643383279502884;
constexpr double kInvSqrtPi = 0.564189583547756286948079451560772586;

std::string lower_trim_b(const std::string& s) {
  std::string out;
  for (unsigned char c : s) {
    if (!std::isspace(c)) out.push_back(static_cast<char>(std::tolower(c)));
  }
  return out;
}

double solve_ewald_real_cutoff_b(double gamma, double tol) noexcept {
  if (gamma <= 0.0 || tol <= 0.0) return 0.0;
  double lo = 1e-12;
  double hi = std::max(6.0 / gamma, 1.0);
  while (std::erfc(gamma * hi) / hi > tol && hi <= 1e6) {
    hi *= 2.0;
  }
  for (int it = 0; it < 60; ++it) {
    const double mid = 0.5 * (lo + hi);
    if (std::erfc(gamma * mid) / mid > tol) {
      lo = mid;
    } else {
      hi = mid;
    }
  }
  return hi;
}

std::array<int, 3> shift_ordinal_b(const std::array<double, 3>& sh, const double inv_A_lll[9]) {
  const double s0 = inv_A_lll[0] * sh[0] + inv_A_lll[1] * sh[1] + inv_A_lll[2] * sh[2];
  const double s1 = inv_A_lll[3] * sh[0] + inv_A_lll[4] * sh[1] + inv_A_lll[5] * sh[2];
  const double s2 = inv_A_lll[6] * sh[0] + inv_A_lll[7] * sh[1] + inv_A_lll[8] * sh[2];
  return {
      static_cast<int>(std::llround(s0)),
      static_cast<int>(std::llround(s1)),
      static_cast<int>(std::llround(s2)),
  };
}

ExtractedHamTables* build_extracted_tables(std::shared_ptr<ham::LocalEnergyEvaluator> holder) {
  auto out_ptr = std::make_unique<ExtractedHamTables>();
  ExtractedHamTables& out = *out_ptr;
  const auto& cpu_eval = *holder;
  out.cpu_eval_erased = std::move(holder);
  const SystemSpec& eff = cpu_eval.effective_system();
  const ham::HamiltonianOptions& opts = cpu_eval.options();

  out.eff_sys = eff;
  out.nl_pp_opts = cpu_eval.nonlocal_ecp().options();
  out.has_metric_mass = cpu_eval.has_metric_mass();
  out.has_nonlocal_ecp = cpu_eval.has_nonlocal_ecp();
  out.pbc_enabled = eff.pbc.enabled;
  out.v_ii_obc = cpu_eval.nuclear_repulsion();

  const int ne = static_cast<int>(eff.num_electrons());
  const int na = static_cast<int>(eff.atoms.size());

  out.atom_coords.assign(static_cast<std::size_t>(3 * na), 0.0);
  out.atom_charges.assign(static_cast<std::size_t>(na), 0.0);
  for (int ia = 0; ia < na; ++ia) {
    out.atom_coords[3 * ia + 0] = eff.atoms[ia].coords[0];
    out.atom_coords[3 * ia + 1] = eff.atoms[ia].coords[1];
    out.atom_coords[3 * ia + 2] = eff.atoms[ia].coords[2];
    out.atom_charges[ia] = eff.atoms[ia].charge;
  }

  if (out.pbc_enabled) {
    ham::lll_reduce_basis(eff.pbc.lattice.data(), out.A_lll.data(), nullptr, out.inv_A_lll.data(), 0.75);
  }

  // 1. LocalECP
  out.atom_to_local_ecp.assign(static_cast<std::size_t>(na), -1);
  {
    const auto& le_entries = cpu_eval.local_ecp().entries();
    for (std::size_t k = 0; k < le_entries.size(); ++k) {
      const auto& ae = le_entries[k];
      out.atom_to_local_ecp[ae.atom_idx] = static_cast<int>(k);
      BridgeLocalECPAtom da{};
      da.atom_idx = static_cast<int>(ae.atom_idx);
      da.z_eff = ae.z_eff;
      da.z_res = ae.z_res;
      da.delta_lin = ae.delta_lin;
      da.r_cut = ae.r_cut;
      da.group_offset = static_cast<int>(out.loc_ecp_groups.size());
      da.group_count = static_cast<int>(ae.exp_groups.size());
      for (const auto& g : ae.exp_groups) {
        BridgeExpGroup dg{};
        dg.alpha = g.alpha;
        dg.c0 = g.c0;
        dg.c1 = g.c1;
        dg.c2 = g.c2;
        dg.c3 = g.c3;
        dg.higher_offset = static_cast<int>(out.loc_ecp_higher.size());
        dg.higher_count = static_cast<int>(g.higher_n.size());
        for (const auto& [np, cn] : g.higher_n) {
          out.loc_ecp_higher.push_back(BridgeHigherPower{np, cn});
        }
        out.loc_ecp_groups.push_back(dg);
      }
      out.loc_ecp_atoms.push_back(da);
    }
  }

  // 2. PHTable
  out.atom_replaces_coulomb.assign(static_cast<std::size_t>(na), 0);
  std::vector<int> h_atom_to_ph(static_cast<std::size_t>(na), -1);
  if (cpu_eval.ph_table().active()) {
    const auto& ph_idx = cpu_eval.ph_table().atom_indices();
    out.n_ph_atoms = static_cast<int>(ph_idx.size());
    out.ph_n_grid = static_cast<int>(cpu_eval.ph_table().n_grid());
    out.ph_pad_cols = out.ph_n_grid + 3;
    out.ph_inv_dr = 1.0 / cpu_eval.ph_table().dr();

    std::vector<const ham::PHElementData*> unique_ph;
    std::unordered_map<std::string, int> sym_to_sp;

    for (std::size_t k = 0; k < ph_idx.size(); ++k) {
      const std::size_t ia = ph_idx[k];
      out.atom_replaces_coulomb[ia] = 1;
      h_atom_to_ph[ia] = static_cast<int>(k);
      const auto& d = ham::load_ph_element_data(eff.atoms[ia].symbol);
      int sp_id = 0;
      auto it = sym_to_sp.find(d.symbol);
      if (it == sym_to_sp.end()) {
        sp_id = static_cast<int>(unique_ph.size());
        sym_to_sp.emplace(d.symbol, sp_id);
        unique_ph.push_back(&d);
      } else {
        sp_id = it->second;
      }
      out.ph_atoms.push_back(BridgePHAtom{
          static_cast<int>(ia), sp_id, eff.atoms[ia].charge, d.r_cut_loc, d.r_cut_l2});
    }

    const int n_sp = static_cast<int>(unique_ph.size());
    out.ph_v_loc_padded.assign(static_cast<std::size_t>(n_sp * out.ph_pad_cols), 0.0);
    out.ph_v_l2_padded.assign(static_cast<std::size_t>(n_sp * out.ph_pad_cols), 0.0);
    const double dr = cpu_eval.ph_table().dr();
    for (int sp = 0; sp < n_sp; ++sp) {
      const auto& d = *unique_ph[sp];
      double* ploc = out.ph_v_loc_padded.data() + sp * out.ph_pad_cols;
      double* pl2 = out.ph_v_l2_padded.data() + sp * out.ph_pad_cols;
      ploc[0] = d.v_loc[1];
      std::memcpy(ploc + 1, d.v_loc.data(), d.v_loc.size() * sizeof(double));
      for (std::size_t j = d.v_loc.size(); j < static_cast<std::size_t>(out.ph_n_grid + 2); ++j) {
        ploc[1 + j] = -static_cast<double>(d.z_val) / (static_cast<double>(j) * dr);
      }
      pl2[0] = d.v_l2[1];
      std::memcpy(pl2 + 1, d.v_l2.data(), d.v_l2.size() * sizeof(double));
    }

    std::vector<std::array<double, 3>> ph_sh;
    if (out.pbc_enabled) {
      ph_sh = ham::compute_pbc_lattice_shifts(out.A_lll.data(), cpu_eval.ph_table().r_cut_l2_max(), true);
    } else {
      ph_sh.push_back({0.0, 0.0, 0.0});
    }
    out.n_ph_shifts = static_cast<int>(ph_sh.size());
    out.ph_shifts.resize(ph_sh.size() * 3);
    for (std::size_t i = 0; i < ph_sh.size(); ++i) {
      out.ph_shifts[3 * i + 0] = ph_sh[i][0];
      out.ph_shifts[3 * i + 1] = ph_sh[i][1];
      out.ph_shifts[3 * i + 2] = ph_sh[i][2];
    }
  }

  // 3. GenECP Mass & GenErf Local
  std::vector<ham::GenECPElementSpec> owned_gen(static_cast<std::size_t>(na));
  std::vector<const ham::GenECPElementSpec*> gen_ptrs(static_cast<std::size_t>(na), nullptr);
  auto symbol_selected = [&](const std::string& atom_sym) -> bool {
    if (opts.pp_symbols.empty()) return true;
    const std::string canon_a = ham::element_by_symbol(atom_sym).symbol;
    for (const auto& s : opts.pp_symbols) {
      if (s == atom_sym || ham::element_by_symbol(s).symbol == canon_a) return true;
    }
    return false;
  };
  for (int ia = 0; ia < na; ++ia) {
    const Atom& atom = eff.atoms[ia];
    const std::string canon = ham::element_by_symbol(atom.symbol).symbol;
    auto it_cg = opts.custom_gen_ecp_specs.find(atom.symbol);
    if (it_cg == opts.custom_gen_ecp_specs.end()) it_cg = opts.custom_gen_ecp_specs.find(canon);
    if (it_cg != opts.custom_gen_ecp_specs.end() && symbol_selected(atom.symbol)) {
      owned_gen[ia] = it_cg->second;
      gen_ptrs[ia] = &owned_gen[ia];
      continue;
    }
    if (opts.custom_ecp_specs.count(atom.symbol) || opts.custom_ecp_specs.count(canon)) continue;

    std::string spec_str;
    auto it_pe = opts.pp_per_element.find(atom.symbol);
    if (it_pe == opts.pp_per_element.end()) it_pe = opts.pp_per_element.find(canon);
    if (it_pe != opts.pp_per_element.end()) {
      spec_str = it_pe->second;
    } else if (!opts.pp_type.empty() && symbol_selected(atom.symbol)) {
      spec_str = opts.pp_type;
    }
    if (ham::is_builtin_gen_ecp_preset(spec_str) || spec_str.find(".json") != std::string::npos ||
        spec_str.find('{') != std::string::npos) {
      owned_gen[ia] = ham::is_builtin_gen_ecp_preset(spec_str)
                          ? ham::load_builtin_gen_ecp_preset(spec_str, canon)
                          : ham::parse_gen_ecp_json(spec_str, canon);
      gen_ptrs[ia] = &owned_gen[ia];
    }
  }

  if (cpu_eval.gen_mass_table().active()) {
    for (int ia = 0; ia < na; ++ia) {
      const auto* sp = gen_ptrs[ia];
      if (!sp || !sp->has_mass_perturbation()) continue;

      struct HostGrp {
        double alpha;
        std::vector<double> a_c;
        std::vector<double> g_c;
      };
      std::vector<HostGrp> grps;
      auto get_grp = [&](double alpha) -> HostGrp& {
        for (auto& g : grps) {
          if (std::abs(g.alpha - alpha) <= 1e-14 * std::max(1.0, std::abs(g.alpha))) return g;
        }
        grps.push_back(HostGrp{alpha, {}, {}});
        return grps.back();
      };
      for (const auto& t : sp->a_terms) {
        if (t.coeff == 0.0) continue;
        auto& g = get_grp(t.alpha);
        if (g.a_c.size() <= static_cast<std::size_t>(t.power)) {
          g.a_c.resize(static_cast<std::size_t>(t.power) + 1, 0.0);
        }
        g.a_c[static_cast<std::size_t>(t.power)] += t.coeff;
      }
      for (const auto& t : sp->g_terms) {
        if (t.coeff == 0.0) continue;
        auto& g = get_grp(t.alpha);
        if (g.g_c.size() <= static_cast<std::size_t>(t.power)) {
          g.g_c.resize(static_cast<std::size_t>(t.power) + 1, 0.0);
        }
        g.g_c[static_cast<std::size_t>(t.power)] += t.coeff;
      }

      double r_cut_m = 0.0;
      for (int i = 4000; i >= 0; --i) {
        const double r = 20.0 * static_cast<double>(i) / 4000.0;
        const double s = r * r;
        double a = 0.0, ap = 0.0, gv = 0.0, gp = 0.0;
        for (const auto& t : sp->a_terms) {
          if (t.coeff == 0.0) continue;
          const double e = std::exp(-t.alpha * s);
          const double spw = (t.power == 0) ? 1.0 : std::pow(s, t.power);
          a += t.coeff * spw * e;
          ap += (t.power == 0)
                    ? (-t.alpha * t.coeff * e)
                    : (t.coeff * (t.power * std::pow(s, t.power - 1) - t.alpha * spw) * e);
        }
        for (const auto& t : sp->g_terms) {
          if (t.coeff == 0.0) continue;
          const double e = std::exp(-t.alpha * s);
          const double spw = (t.power == 0) ? 1.0 : std::pow(s, t.power);
          gv += t.coeff * spw * e;
          gp += (t.power == 0)
                    ? (-t.alpha * t.coeff * e)
                    : (t.coeff * (t.power * std::pow(s, t.power - 1) - t.alpha * spw) * e);
        }
        const double dm = std::max(std::abs(a), std::abs(a + s * gv));
        const double b_mag = std::abs(2.0 * ap + 4.0 * gv + 2.0 * s * gp) * r;
        if (std::max(dm, b_mag) > 1e-12) {
          r_cut_m = std::min(20.0, r + (20.0 / 4000.0) * 2.0);
          break;
        }
      }

      BridgeGenMassAtom dma{};
      dma.atom_idx = ia;
      dma.r_cut_mass = r_cut_m;
      dma.group_offset = static_cast<int>(out.gen_groups.size());
      dma.group_count = static_cast<int>(grps.size());
      for (const auto& g : grps) {
        BridgeGenSharedExp dse{};
        dse.alpha = g.alpha;
        dse.a_offset = static_cast<int>(out.gen_poly_coeffs.size());
        dse.a_count = static_cast<int>(g.a_c.size());
        out.gen_poly_coeffs.insert(out.gen_poly_coeffs.end(), g.a_c.begin(), g.a_c.end());
        dse.g_offset = static_cast<int>(out.gen_poly_coeffs.size());
        dse.g_count = static_cast<int>(g.g_c.size());
        out.gen_poly_coeffs.insert(out.gen_poly_coeffs.end(), g.g_c.begin(), g.g_c.end());
        out.gen_groups.push_back(dse);
      }
      out.gen_mass_atoms.push_back(dma);
    }
    out.n_gen_mass_atoms = static_cast<int>(out.gen_mass_atoms.size());

    std::vector<std::array<double, 3>> gm_sh;
    if (out.pbc_enabled) {
      gm_sh = ham::compute_pbc_lattice_shifts(
          out.A_lll.data(), cpu_eval.gen_mass_table().r_cut_max(), true);
    } else {
      gm_sh.push_back({0.0, 0.0, 0.0});
    }
    out.n_gen_shifts = static_cast<int>(gm_sh.size());
    out.gen_shifts.resize(gm_sh.size() * 3);
    for (std::size_t i = 0; i < gm_sh.size(); ++i) {
      out.gen_shifts[3 * i + 0] = gm_sh[i][0];
      out.gen_shifts[3 * i + 1] = gm_sh[i][1];
      out.gen_shifts[3 * i + 2] = gm_sh[i][2];
    }
  }

  ham::GenErfLocalTable host_gen_erf(eff, gen_ptrs, opts.pp_options.local_cutoff_tol);
  std::vector<int> h_atom_to_generf(static_cast<std::size_t>(na), -1);
  double gen_erf_rcut_max = 0.0;
  if (host_gen_erf.active()) {
    const auto& ge_entries = host_gen_erf.entries();
    out.n_gen_erf_atoms = static_cast<int>(ge_entries.size());
    for (std::size_t k = 0; k < ge_entries.size(); ++k) {
      const auto& ae = ge_entries[k];
      out.atom_replaces_coulomb[ae.atom_idx] = 1;
      h_atom_to_generf[ae.atom_idx] = static_cast<int>(k);
      gen_erf_rcut_max = std::max(gen_erf_rcut_max, ae.r_cut);
      BridgeGenErfAtom dge{};
      dge.atom_idx = static_cast<int>(ae.atom_idx);
      dge.z_eff = ae.z_eff;
      dge.erf_alpha = ae.erf_alpha;
      dge.r_cut = ae.r_cut;
      dge.term_offset = static_cast<int>(out.gen_erf_terms.size());
      dge.term_count = static_cast<int>(ae.local_ecp.size());
      for (const auto& t : ae.local_ecp) {
        out.gen_erf_terms.push_back(BridgeGenErfTerm{t.n, t.alpha, t.coeff});
      }
      out.gen_erf_atoms.push_back(dge);
    }
  }

  // 4. PBC Ewald
  if (out.pbc_enabled) {
    const auto& ew = cpu_eval.ewald();
    out.ew_gamma = ew.gamma();
    out.ew_v_ii = ew.v_ii();
    const double volume = ew.volume();
    const std::size_t n_tot = static_cast<std::size_t>(ne + na);
    const double tol_eff =
        std::max(1e-15, 1e-13 / static_cast<double>(std::max<std::size_t>(1, n_tot)));
    double r_cut = (opts.ewald_options.real_cut_factor > 0.0)
                       ? solve_ewald_real_cutoff_b(out.ew_gamma, tol_eff)
                       : (6.0 / out.ew_gamma);
    r_cut = std::max(r_cut, opts.ewald_options.real_cut_factor / out.ew_gamma);
    const double g_cut = std::max(opts.ewald_options.rec_cut_factor * out.ew_gamma,
                                  2.0 * out.ew_gamma * std::sqrt(-std::log(tol_eff)));

    const auto ew_sh = ham::compute_pbc_lattice_shifts(out.A_lll.data(), r_cut, true);
    const auto g_list = ham::compute_pbc_reciprocal_vectors(out.A_lll.data(), g_cut, true);
    assert(ew_sh.size() == ew.num_real_shifts());
    assert(g_list.size() == ew.num_half_g());

    out.n_ew_shifts = static_cast<int>(ew_sh.size());
    out.num_g = static_cast<int>(g_list.size());
    out.ew_shifts.resize(ew_sh.size() * 3);
    double madelung_real = -2.0 * out.ew_gamma * kInvSqrtPi;
    std::vector<std::array<int, 3>> ew_ords(ew_sh.size());
    for (std::size_t i = 0; i < ew_sh.size(); ++i) {
      out.ew_shifts[3 * i + 0] = ew_sh[i][0];
      out.ew_shifts[3 * i + 1] = ew_sh[i][1];
      out.ew_shifts[3 * i + 2] = ew_sh[i][2];
      ew_ords[i] = shift_ordinal_b(ew_sh[i], out.inv_A_lll.data());
      if (!(ew_ords[i][0] == 0 && ew_ords[i][1] == 0 && ew_ords[i][2] == 0)) {
        const double rn = std::sqrt(ew_sh[i][0] * ew_sh[i][0] +
                                    ew_sh[i][1] * ew_sh[i][1] +
                                    ew_sh[i][2] * ew_sh[i][2]);
        madelung_real += std::erfc(out.ew_gamma * rn) / rn;
      }
    }

    double z_sum = 0.0;
    for (const auto& atom : eff.atoms) z_sum += atom.charge;
    const double g0_term =
        opts.ewald_options.include_background ? (kPi / (volume * out.ew_gamma * out.ew_gamma)) : 0.0;
    out.ew_v_ei_const = g0_term * z_sum * static_cast<double>(ne);
    out.ew_v_ee_const = 0.5 * static_cast<double>(ne) * madelung_real -
                        0.5 * g0_term * static_cast<double>(ne) * static_cast<double>(ne);

    out.g_vecs.resize(g_list.size() * 3);
    out.g_weights.resize(g_list.size());
    out.s_ion_re.resize(g_list.size());
    out.s_ion_im.resize(g_list.size());
    const double inv_4g2 = 1.0 / (4.0 * out.ew_gamma * out.ew_gamma);
    for (std::size_t m = 0; m < g_list.size(); ++m) {
      const double gx = g_list[m][0], gy = g_list[m][1], gz = g_list[m][2];
      out.g_vecs[3 * m + 0] = gx;
      out.g_vecs[3 * m + 1] = gy;
      out.g_vecs[3 * m + 2] = gz;
      const double g2 = gx * gx + gy * gy + gz * gz;
      out.g_weights[m] = (4.0 * kPi / (volume * g2)) * std::exp(-g2 * inv_4g2);
      double sre = 0.0, sim = 0.0;
      for (const auto& atom : eff.atoms) {
        const double ph = gx * atom.coords[0] + gy * atom.coords[1] + gz * atom.coords[2];
        sre += atom.charge * std::cos(ph);
        sim += atom.charge * std::sin(ph);
      }
      out.s_ion_re[m] = sre;
      out.s_ion_im[m] = sim;
    }

    out.ewald_atom_hooks.assign(
        static_cast<std::size_t>(na), BridgeEwaldAtomHook{0, -1, 0, 0, 0, 0, 0, 0});

    auto register_hook_type = [&](int kind, double hk_rcut_max, const std::vector<int>& map_ia) {
      bool any = false;
      for (int idx : map_ia) {
        if (idx >= 0) any = true;
      }
      if (!any) return;

      const auto loc_shifts = ham::compute_pbc_lattice_shifts(out.A_lll.data(), hk_rcut_max, true);
      std::vector<std::array<int, 3>> loc_ords(loc_shifts.size());
      for (std::size_t i = 0; i < loc_shifts.size(); ++i) {
        loc_ords[i] = shift_ordinal_b(loc_shifts[i], out.inv_A_lll.data());
      }
      auto contains_ord = [](const std::vector<std::array<int, 3>>& vec, const std::array<int, 3>& o) {
        for (const auto& x : vec) {
          if (x == o) return true;
        }
        return false;
      };

      const int common_off = static_cast<int>(out.ewald_hook_shifts.size() / 3);
      int common_cnt = 0;
      for (std::size_t i = 0; i < ew_sh.size(); ++i) {
        if (contains_ord(loc_ords, ew_ords[i])) {
          out.ewald_hook_shifts.insert(out.ewald_hook_shifts.end(), ew_sh[i].begin(), ew_sh[i].end());
          ++common_cnt;
        }
      }
      const int ew_only_off = static_cast<int>(out.ewald_hook_shifts.size() / 3);
      int ew_only_cnt = 0;
      for (std::size_t i = 0; i < ew_sh.size(); ++i) {
        if (!contains_ord(loc_ords, ew_ords[i])) {
          out.ewald_hook_shifts.insert(out.ewald_hook_shifts.end(), ew_sh[i].begin(), ew_sh[i].end());
          ++ew_only_cnt;
        }
      }
      const int loc_only_off = static_cast<int>(out.ewald_hook_shifts.size() / 3);
      int loc_only_cnt = 0;
      for (std::size_t i = 0; i < loc_shifts.size(); ++i) {
        if (!contains_ord(ew_ords, loc_ords[i])) {
          out.ewald_hook_shifts.insert(out.ewald_hook_shifts.end(), loc_shifts[i].begin(), loc_shifts[i].end());
          ++loc_only_cnt;
        }
      }

      for (int ia = 0; ia < na; ++ia) {
        if (map_ia[ia] >= 0) {
          out.ewald_atom_hooks[ia] = BridgeEwaldAtomHook{
              kind, map_ia[ia], common_off, common_cnt, ew_only_off, ew_only_cnt, loc_only_off, loc_only_cnt};
        }
      }
    };

    if (cpu_eval.local_ecp().active()) {
      register_hook_type(1, cpu_eval.local_ecp().r_cut_max(), out.atom_to_local_ecp);
    }
    if (cpu_eval.ph_table().active()) {
      register_hook_type(2, cpu_eval.ph_table().r_cut_loc_max(), h_atom_to_ph);
    }
    if (host_gen_erf.active()) {
      register_hook_type(3, gen_erf_rcut_max, h_atom_to_generf);
    }
  }

  // 5. Nonlocal ECP
  if (cpu_eval.nonlocal_ecp().active()) {
    const auto& nl_at = cpu_eval.nonlocal_ecp().atoms();
    const auto& pp_opts = cpu_eval.nonlocal_ecp().options();
    out.n_nl_atoms = static_cast<int>(nl_at.size());

    const bool is_auto = (lower_trim_b(pp_opts.quad_rule) == "auto");
    std::vector<ham::QuadratureRule> host_rules;
    auto get_or_add_rule = [&](const std::string& nm) -> int {
      ham::QuadratureRule r = ham::get_quadrature_rule(nm);
      for (std::size_t i = 0; i < host_rules.size(); ++i) {
        if (host_rules[i].name == r.name) return static_cast<int>(i);
      }
      host_rules.push_back(std::move(r));
      return static_cast<int>(host_rules.size() - 1);
    };

    double max_rc = 0.0;
    for (const auto& ace : nl_at) {
      if (ace.n_channels > kBridgeMaxEcpChannels) {
        throw std::invalid_argument("GpuLocalEnergy: nonlocal ECP l_max exceeds kMaxEcpChannels");
      }
      BridgeNlAtom dna{};
      dna.atom_idx = static_cast<int>(ace.atom_idx);
      dna.l_max = ace.l_max;
      dna.n_channels = ace.n_channels;
      dna.r_cut = ace.r_cut;
      max_rc = std::max(max_rc, ace.r_cut);
      const std::string rname = is_auto ? ham::select_core_quad_rule_name(ace.l_max) : pp_opts.quad_rule;
      dna.core_rule_idx = get_or_add_rule(rname);
      for (int l = 0; l < kBridgeMaxEcpChannels; ++l) {
        dna.ch_term_offset[l] = static_cast<int>(out.nl_terms.size());
        dna.ch_term_count[l] = 0;
        if (l < ace.n_channels) {
          const auto& terms = ace.channel_terms[static_cast<std::size_t>(l)];
          dna.ch_term_count[l] = static_cast<int>(terms.size());
          for (const auto& t : terms) {
            out.nl_terms.push_back(BridgeNlGaussianTerm{t.n, t.alpha, t.coeff});
          }
        }
      }
      out.nl_atoms.push_back(dna);
    }
    if (pp_opts.adaptive_quad) {
      out.outer_rule_idx = get_or_add_rule(pp_opts.outer_quad_rule);
    }

    out.max_rule_nq = 1;
    for (const auto& rl : host_rules) {
      const int nq = static_cast<int>(rl.num_points());
      out.max_rule_nq = std::max(out.max_rule_nq, nq);
      BridgeQuadRule dr{};
      dr.n_points = nq;
      dr.degree = rl.degree;
      dr.pts_offset = static_cast<int>(out.quad_pts.size());
      dr.weights_offset = static_cast<int>(out.quad_weights.size());
      out.quad_pts.insert(out.quad_pts.end(), rl.points.data(), rl.points.data() + static_cast<std::size_t>(3 * nq));
      out.quad_weights.insert(out.quad_weights.end(), rl.weights.begin(), rl.weights.end());
      out.quad_rules.push_back(dr);
    }

    std::vector<std::array<double, 3>> nl_sh;
    if (out.pbc_enabled) {
      nl_sh = ham::compute_pbc_lattice_shifts(out.A_lll.data(), max_rc, true);
    } else {
      nl_sh.push_back({0.0, 0.0, 0.0});
    }
    out.n_nl_img = static_cast<int>(nl_sh.size());
    out.nl_shifts.resize(nl_sh.size() * 3);
    for (std::size_t i = 0; i < nl_sh.size(); ++i) {
      out.nl_shifts[3 * i + 0] = nl_sh[i][0];
      out.nl_shifts[3 * i + 1] = nl_sh[i][1];
      out.nl_shifts[3 * i + 2] = nl_sh[i][2];
    }
  }

  // 6. Frozen Density Embedding (FDE)
  if (cpu_eval.has_fde()) {
    const auto& fs = cpu_eval.fde().spec();
    out.fde_enabled = true;
    out.fde_grid_shape = fs.grid_shape;
    out.fde_box_origin = fs.box_origin;
    out.fde_spacings = fs.spacings;
    out.fde_const_energy = fs.const_energy;
    out.fde_v_emb_3d = fs.v_emb_3d;
    out.fde_r_atoms_B = fs.r_atoms_B;
    out.fde_q_eff_B = fs.q_eff_B;
  }

  // 7. Relativistic ZORA tables
  if (cpu_eval.zora().active()) {
    const auto& zo = cpu_eval.zora().options();
    out.zora_active = true;
    out.zora_potential_kind = static_cast<int>(zo.potential);
    out.zora_so_screening = static_cast<int>(zo.so_screening);
    out.zora_c = zo.speed_of_light;
    out.zora_mapa_p = zo.mapa_smooth_p;
    const auto& yk = cpu_eval.zora().yukawa_params();
    out.zora_yukawa_amps.resize(yk.size() * 3);
    out.zora_yukawa_alphas.resize(yk.size() * 3);
    for (std::size_t a = 0; a < yk.size(); ++a) {
      for (int k = 0; k < 3; ++k) {
        out.zora_yukawa_amps[3 * a + k] = yk[a].amps[k];
        out.zora_yukawa_alphas[3 * a + k] = yk[a].alphas[k];
      }
    }
  }

  return out_ptr.release();
}

}  // namespace

ExtractedHamTables* make_extracted_from_sys(const SystemSpec& sys) {
  return build_extracted_tables(std::make_shared<ham::LocalEnergyEvaluator>(sys));
}

ExtractedHamTables* make_extracted_from_opts(const SystemSpec& sys,
                                             const ham::HamiltonianOptions& opts) {
  return build_extracted_tables(std::make_shared<ham::LocalEnergyEvaluator>(sys, opts));
}

ExtractedHamTables* make_extracted_from_pp(const SystemSpec& sys,
                                           const ham::PPOptions& pp_opts,
                                           const std::string& pp_type,
                                           const std::vector<std::string>& pp_symbols) {
  ham::HamiltonianOptions ho;
  ho.pp_type = pp_type;
  ho.pp_symbols = pp_symbols;
  ho.pp_options = pp_opts;
  return build_extracted_tables(std::make_shared<ham::LocalEnergyEvaluator>(sys, ho));
}

ExtractedHamTables* make_extracted_from_eval(const ham::LocalEnergyEvaluator& cpu_eval) {
  return build_extracted_tables(std::make_shared<ham::LocalEnergyEvaluator>(cpu_eval));
}

void free_extracted_tables(ExtractedHamTables* p) noexcept {
  delete p;
}

}  // namespace ferminet::cuda::detail
