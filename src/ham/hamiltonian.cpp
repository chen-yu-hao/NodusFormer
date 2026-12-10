#include "ferminet/ham/hamiltonian.hpp"
#include "ferminet/ham/elements.hpp"
#include "ferminet/ham/units.hpp"

#include <algorithm>
#include <cassert>
#include <cctype>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>

#include "ferminet/core/linalg.hpp"

namespace ferminet::ham {

namespace {

std::string lower_trim(const std::string& s) {
  std::string out;
  for (unsigned char c : s) {
    if (!std::isspace(c)) out.push_back(static_cast<char>(std::tolower(c)));
  }
  return out;
}

bool is_ph_alias(const std::string& spec) {
  return lower_trim(spec) == "ph";
}

}  // namespace

std::complex<double> compute_euclidean_kinetic_from_jet(std::size_t coord_dim,
                                                        const JetEvalResult& jet_res,
                                                        const double* grad_log_abs,
                                                        const double* grad_phase) noexcept {
  double g_re_sq = 0.0;
  for (std::size_t d = 0; d < coord_dim; ++d) {
    g_re_sq = std::fma(grad_log_abs[d], grad_log_abs[d], g_re_sq);
  }
  if (!jet_res.psi.is_complex || grad_phase == nullptr) {
    return {-0.5 * (jet_res.lap_log_abs + g_re_sq), 0.0};
  }
  double g_im_sq = 0.0;
  double g_re_im = 0.0;
  for (std::size_t d = 0; d < coord_dim; ++d) {
    g_im_sq = std::fma(grad_phase[d], grad_phase[d], g_im_sq);
    g_re_im = std::fma(grad_log_abs[d], grad_phase[d], g_re_im);
  }
  const double t_re = -0.5 * (jet_res.lap_log_abs + g_re_sq - g_im_sq);
  const double t_im = -0.5 * jet_res.lap_phase - g_re_im;
  return {t_re, t_im};
}

double potential_electron_electron_obc(core::ConstMatrixView R) noexcept {
  const std::size_t ne = R.size() / 3;
  if (ne <= 1) return 0.0;
  const core::ConstMatrixView R3(R.data(), ne, 3);
  double v = 0.0;
  for (std::size_t i = 0; i < ne; ++i) {
    const double* ri = R3.row_ptr(i);
    for (std::size_t j = i + 1; j < ne; ++j) {
      const double* rj = R3.row_ptr(j);
      const double dx = ri[0] - rj[0];
      const double dy = ri[1] - rj[1];
      const double dz = ri[2] - rj[2];
      const double r = std::max(1e-12, std::sqrt(dx * dx + dy * dy + dz * dz));
      v += 1.0 / r;
    }
  }
  return v;
}

double potential_electron_nuclear_obc(const SystemSpec& sys, core::ConstMatrixView R) noexcept {
  const std::size_t ne = sys.num_electrons();
  const std::size_t na = sys.atoms.size();
  if (ne == 0 || na == 0) return 0.0;
  const core::ConstMatrixView R3(R.data(), ne, 3);
  double v = 0.0;
  for (std::size_t ia = 0; ia < na; ++ia) {
    const double z_i = sys.atoms[ia].charge;
    if (z_i == 0.0) continue;
    const auto& ac = sys.atoms[ia].coords;
    for (std::size_t ie = 0; ie < ne; ++ie) {
      const double* re = R3.row_ptr(ie);
      const double dx = re[0] - ac[0];
      const double dy = re[1] - ac[1];
      const double dz = re[2] - ac[2];
      const double r = std::max(1e-12, std::sqrt(dx * dx + dy * dy + dz * dz));
      v -= z_i / r;
    }
  }
  return v;
}

double potential_nuclear_nuclear_obc(const SystemSpec& sys) noexcept {
  const std::size_t na = sys.atoms.size();
  if (na <= 1) return 0.0;
  double v = 0.0;
  for (std::size_t i = 0; i < na; ++i) {
    for (std::size_t j = i + 1; j < na; ++j) {
      const double dx = sys.atoms[i].coords[0] - sys.atoms[j].coords[0];
      const double dy = sys.atoms[i].coords[1] - sys.atoms[j].coords[1];
      const double dz = sys.atoms[i].coords[2] - sys.atoms[j].coords[2];
      const double r = std::max(1e-12, std::sqrt(dx * dx + dy * dy + dz * dz));
      v += (sys.atoms[i].charge * sys.atoms[j].charge) / r;
    }
  }
  return v;
}

LocalEnergyEvaluator::LocalEnergyEvaluator(const SystemSpec& sys, const HamiltonianOptions& opts)
    : eff_sys_(sys), opts_(opts) {
  const std::size_t na = eff_sys_.atoms.size();
  atom_replaces_obc_coulomb_.assign(na, false);

  auto symbol_selected = [&](const std::string& atom_sym) -> bool {
    if (opts_.pp_symbols.empty()) return true;
    const std::string canon_a = canonical_element_symbol(atom_sym);
    for (const auto& s : opts_.pp_symbols) {
      if (s == atom_sym || canonical_element_symbol(s) == canon_a) return true;
    }
    return false;
  };

  auto apply_core_reduction = [&](Atom& atom, int n_core) {
    if (n_core <= 0) return;
    if (atom.atomic_number == 0 && !atom.symbol.empty()) {
      atom.atomic_number = element_by_symbol(atom.symbol).atomic_number;
    }
    if (atom.core_electrons == 0 &&
        std::abs(atom.charge - static_cast<double>(atom.atomic_number)) < 1e-9) {
      atom.core_electrons = n_core;
      atom.charge = static_cast<double>(atom.atomic_number - n_core);
    }
  };

  owned_ecp_specs_.resize(na);
  owned_gen_specs_.resize(na);
  owned_so_ecp_specs_.resize(na);
  std::vector<const ECPAtomSpec*> ecp_ptrs(na, nullptr);
  std::vector<const GenECPElementSpec*> gen_ptrs(na, nullptr);
  std::vector<const SOECPAtomSpec*> so_ecp_ptrs(na, nullptr);
  std::vector<std::size_t> ph_indices;

  if (opts_.relativistic == RelativisticHamiltonianKind::kSoEcp) {
    for (std::size_t ia = 0; ia < na; ++ia) {
      Atom& atom = eff_sys_.atoms[ia];
      if (atom.symbol.empty() && atom.atomic_number > 0) {
        atom.symbol = element_by_atomic_number(atom.atomic_number).symbol;
      }
      const std::string canon = canonical_element_symbol(atom.symbol);
      auto it_so = opts_.custom_so_ecp_specs.find(atom.symbol);
      if (it_so == opts_.custom_so_ecp_specs.end()) {
        it_so = opts_.custom_so_ecp_specs.find(canon);
      }
      if (it_so != opts_.custom_so_ecp_specs.end() && symbol_selected(atom.symbol)) {
        owned_so_ecp_specs_[ia] = it_so->second;
      } else if (!opts_.so_ecp_spec.empty() && symbol_selected(atom.symbol)) {
        owned_so_ecp_specs_[ia] = parse_so_ecp_spec(opts_.so_ecp_spec, canon);
      } else {
        continue;
      }
      apply_core_reduction(atom, owned_so_ecp_specs_[ia].core_electrons);
      so_ecp_ptrs[ia] = &owned_so_ecp_specs_[ia];
      // Route ONLY local channel (`l == -1`) into `LocalECPTable`; AREP + SOREP go to `SOECPEvaluator`!
      ECPAtomSpec loc_only;
      loc_only.symbol = owned_so_ecp_specs_[ia].symbol;
      loc_only.core_electrons = owned_so_ecp_specs_[ia].core_electrons;
      for (const auto& t : owned_so_ecp_specs_[ia].terms) {
        if (!t.is_so && t.l < 0) {
          loc_only.terms.push_back(ECPGaussianTerm{t.l, t.n, t.alpha, t.coeff});
        }
      }
      owned_ecp_specs_[ia] = std::move(loc_only);
      ecp_ptrs[ia] = &owned_ecp_specs_[ia];
    }
  }

  for (std::size_t ia = 0; ia < na; ++ia) {
    if (so_ecp_ptrs[ia] != nullptr) continue;
    Atom& atom = eff_sys_.atoms[ia];
    if (atom.symbol.empty() && atom.atomic_number > 0) {
      atom.symbol = element_by_atomic_number(atom.atomic_number).symbol;
    }
    const std::string canon = canonical_element_symbol(atom.symbol);

    // 1. Check custom GenECP map first
    auto it_cgen = opts_.custom_gen_ecp_specs.find(atom.symbol);
    if (it_cgen == opts_.custom_gen_ecp_specs.end()) {
      it_cgen = opts_.custom_gen_ecp_specs.find(canon);
    }
    if (it_cgen != opts_.custom_gen_ecp_specs.end() && symbol_selected(atom.symbol)) {
      owned_gen_specs_[ia] = it_cgen->second;
      gen_ptrs[ia] = &owned_gen_specs_[ia];
      apply_core_reduction(atom, owned_gen_specs_[ia].core_electrons);
      continue;
    }

    // 2. Check custom ECP map
    auto it_cecp = opts_.custom_ecp_specs.find(atom.symbol);
    if (it_cecp == opts_.custom_ecp_specs.end()) {
      it_cecp = opts_.custom_ecp_specs.find(canon);
    }
    if (it_cecp != opts_.custom_ecp_specs.end() && symbol_selected(atom.symbol)) {
      owned_ecp_specs_[ia] = it_cecp->second;
      ecp_ptrs[ia] = &owned_ecp_specs_[ia];
      apply_core_reduction(atom, owned_ecp_specs_[ia].core_electrons);
      continue;
    }

    // 3. Determine per-atom string spec from `pp_per_element` or global `pp_type`
    std::string spec_str;
    auto it_pe = opts_.pp_per_element.find(atom.symbol);
    if (it_pe == opts_.pp_per_element.end()) {
      it_pe = opts_.pp_per_element.find(canon);
    }
    if (it_pe != opts_.pp_per_element.end()) {
      spec_str = it_pe->second;
    } else if (!opts_.pp_type.empty() && symbol_selected(atom.symbol)) {
      spec_str = opts_.pp_type;
    }

    if (spec_str.empty() || lower_trim(spec_str) == "none") {
      continue;
    }

    if (is_ph_alias(spec_str)) {
      const auto& ph_d = load_ph_element_data(canon);
      apply_core_reduction(atom, ph_d.core_electrons);
      ph_indices.push_back(ia);
      atom_replaces_obc_coulomb_[ia] = true;
    } else if (is_builtin_gen_ecp_preset(spec_str) || spec_str.find(".json") != std::string::npos ||
               spec_str.find('{') != std::string::npos) {
      owned_gen_specs_[ia] = is_builtin_gen_ecp_preset(spec_str)
                                 ? load_builtin_gen_ecp_preset(spec_str, canon)
                                 : parse_gen_ecp_json(spec_str, canon);
      gen_ptrs[ia] = &owned_gen_specs_[ia];
      apply_core_reduction(atom, owned_gen_specs_[ia].core_electrons);
    } else {
      owned_ecp_specs_[ia] = load_ecp_spec(spec_str, canon);
      ecp_ptrs[ia] = &owned_ecp_specs_[ia];
      apply_core_reduction(atom, owned_ecp_specs_[ia].core_electrons);
    }
  }

  // Route non-erf GenECP `local_ecp` and `delta_nl_ecp` seamlessly into `ecp_ptrs`!
  for (std::size_t ia = 0; ia < na; ++ia) {
    const GenECPElementSpec* gp = gen_ptrs[ia];
    if (!gp) continue;
    if (gp->erf_alpha.has_value()) {
      atom_replaces_obc_coulomb_[ia] = true;
      if (!gp->delta_nl_ecp.empty()) {
        owned_ecp_specs_[ia].symbol = gp->symbol;
        owned_ecp_specs_[ia].core_electrons = gp->core_electrons;
        owned_ecp_specs_[ia].terms = gp->delta_nl_ecp;
        ecp_ptrs[ia] = &owned_ecp_specs_[ia];
      }
    } else {
      owned_ecp_specs_[ia].symbol = gp->symbol;
      owned_ecp_specs_[ia].core_electrons = gp->core_electrons;
      owned_ecp_specs_[ia].terms = gp->local_ecp;
      owned_ecp_specs_[ia].terms.insert(owned_ecp_specs_[ia].terms.end(),
                                        gp->delta_nl_ecp.begin(), gp->delta_nl_ecp.end());
      ecp_ptrs[ia] = &owned_ecp_specs_[ia];
    }
  }

  local_ecp_ = LocalECPTable(eff_sys_, ecp_ptrs, opts_.pp_options.local_cutoff_tol);
  nonlocal_ecp_ = NonlocalECPTable(eff_sys_, ecp_ptrs, opts_.pp_options);
  ph_table_ = PHTable(eff_sys_, ph_indices);
  gen_mass_table_ = GenMassTable(eff_sys_, gen_ptrs, 1e-12);
  gen_erf_table_ = GenErfLocalTable(eff_sys_, gen_ptrs, opts_.pp_options.local_cutoff_tol);

  if (opts_.fde.has_value()) {
    if (eff_sys_.pbc.enabled && opts_.fde->enabled()) {
      throw std::invalid_argument(
          "LocalEnergyEvaluator: FDE embedding potential is only supported for OBC (!pbc.enabled)");
    }
    fde_eval_ = FDEEvaluator(*opts_.fde, eff_sys_);
  }

  if (opts_.relativistic == RelativisticHamiltonianKind::kZora ||
      opts_.relativistic == RelativisticHamiltonianKind::kZoraSo) {
    if (eff_sys_.ndim != 3) {
      throw std::invalid_argument("ZORA Hamiltonian requires ndim == 3");
    }
    if (local_ecp_.active() || nonlocal_ecp_.active() || ph_table_.active() ||
        gen_mass_table_.active() || gen_erf_table_.active()) {
      throw std::invalid_argument(
          "ZORA is an all-electron Hamiltonian and cannot be combined with pseudopotentials.");
    }
    ZoraOptions zo = opts_.zora_options;
    if (opts_.relativistic == RelativisticHamiltonianKind::kZoraSo) {
      zo.spin_orbit = true;
    }
    zora_ = ZoraEvaluator(eff_sys_, zo);
  } else if (opts_.relativistic == RelativisticHamiltonianKind::kSoEcp) {
    so_ecp_ = SOECPEvaluator(eff_sys_, so_ecp_ptrs, opts_.so_ecp_options);
  }

  if (eff_sys_.pbc.enabled) {
    std::vector<CoreLocalEwaldHook> hooks;
    if (local_ecp_.active()) hooks.push_back(local_ecp_.make_ewald_hook());
    if (ph_table_.active()) hooks.push_back(ph_table_.make_ewald_hook());
    if (gen_erf_table_.active()) hooks.push_back(gen_erf_table_.make_ewald_hook());
    ewald_ = EwaldEvaluator(eff_sys_, opts_.ewald_options, std::move(hooks));
    v_ii_obc_ = ewald_.v_ii();
  } else {
    v_ii_obc_ = potential_nuclear_nuclear_obc(eff_sys_);
  }
}

void LocalEnergyEvaluator::update_fde(const FDEPotentialSpec& spec) {
  if (eff_sys_.pbc.enabled && spec.enabled()) {
    throw std::invalid_argument(
        "LocalEnergyEvaluator::update_fde: FDE embedding potential is only supported for OBC (!pbc.enabled)");
  }
  spec.validate();
  opts_.fde = spec;
  fde_eval_ = FDEEvaluator(spec, eff_sys_);
}

void LocalEnergyEvaluator::eval_local_potentials(core::ConstMatrixView R,
                                                 core::Arena& arena,
                                                 double& v_ee_out,
                                                 double& v_ei_or_local_out,
                                                 double& v_ii_out) const {
  if (eff_sys_.pbc.enabled) {
    const EwaldBreakdown eb = ewald_.eval(R, arena);
    v_ee_out = eb.v_ee;
    v_ei_or_local_out = eb.v_ei;
    v_ii_out = eb.v_ii;
    return;
  }

  v_ee_out = potential_electron_electron_obc(R);
  v_ii_out = v_ii_obc_;

  if (!ph_table_.active() && !gen_erf_table_.active()) {
    if (local_ecp_.active()) {
      v_ei_or_local_out = local_ecp_.eval_obc_total_with_coulomb(eff_sys_, R);
    } else {
      v_ei_or_local_out = potential_electron_nuclear_obc(eff_sys_, R);
    }
    if (fde_eval_.active()) {
      v_ei_or_local_out += fde_eval_.eval_total(R);
    }
    return;
  }

  // Mixed OBC system containing PH and/or GenErf atoms alongside ECP/all-electron atoms:
  SystemSpec rem_sys = eff_sys_;
  for (std::size_t ia = 0; ia < rem_sys.atoms.size(); ++ia) {
    if (atom_replaces_obc_coulomb_[ia]) {
      rem_sys.atoms[ia].charge = 0.0;
    }
  }
  double v_loc = local_ecp_.active() ? local_ecp_.eval_obc_total_with_coulomb(rem_sys, R)
                                     : potential_electron_nuclear_obc(rem_sys, R);
  if (ph_table_.active()) v_loc += ph_table_.eval_local_obc(R);
  if (gen_erf_table_.active()) v_loc += gen_erf_table_.eval_local_obc(R);
  if (fde_eval_.active()) v_loc += fde_eval_.eval_total(R);
  v_ei_or_local_out = v_loc;
}

void LocalEnergyEvaluator::eval_metric_chol_and_u(core::ConstMatrixView R,
                                                  double* metric_chol_LT_out,
                                                  double* u_vec_out,
                                                  core::Arena& arena) const {
  if (zora_.active()) {
    zora_.eval_metric_chol_and_u(R, metric_chol_LT_out, u_vec_out);
    return;
  }
  const std::size_t ne = eff_sys_.num_electrons();
  core::ArenaScope scope(arena);
  double* M_all = arena.alloc_zero<double>(9 * ne);
  double* b_all = arena.alloc_zero<double>(3 * ne);
  for (std::size_t i = 0; i < ne; ++i) {
    M_all[9 * i + 0] = 0.5;
    M_all[9 * i + 4] = 0.5;
    M_all[9 * i + 8] = 0.5;
  }
  if (gen_mass_table_.active()) {
    gen_mass_table_.accumulate_mass_and_drift(R, M_all, b_all);
  }
  if (ph_table_.active()) {
    ph_table_.accumulate_mass_and_drift(R, M_all, b_all);
  }
  for (std::size_t i = 0; i < ne; ++i) {
    cholesky_3x3_and_solve(
        M_all + 9 * i, b_all + 3 * i, metric_chol_LT_out + 9 * i, u_vec_out + 3 * i);
  }
}

LocalEnergyBreakdown LocalEnergyEvaluator::eval_walker(const Wavefunction& wf,
                                                       core::ConstMatrixView R,
                                                       core::PCG64& rng,
                                                       core::Arena& arena,
                                                       double* grad_log_abs_out,
                                                       double* grad_phase_out,
                                                       const double* fixed_so3_rotations,
                                                       double* grad_r_el_out) const {
  const std::size_t ne = eff_sys_.num_electrons();
  const std::size_t D = 3 * ne;
  assert(R.size() == D);
  const core::ConstMatrixView R3(R.data(), ne, 3);
  const bool is_complex = wf.is_complex();

  LocalEnergyBreakdown out{};
  core::ArenaScope scope(arena);

  // Relativistic two-component ZORA + Spin-Orbit (`zora_so`) fast path:
  if (opts_.relativistic == RelativisticHamiltonianKind::kZoraSo) {
    const auto* swf = dynamic_cast<const SpinorCapableWavefunction*>(&wf);
    if (swf == nullptr) {
      throw std::invalid_argument(
          "LocalEnergyEvaluator (zora_so): requires a SpinorCapableWavefunction");
    }
    eval_local_potentials(R3, arena, out.v_ee, out.v_ei_or_local, out.v_ii);
    const double v_coul = out.v_ee + out.v_ei_or_local + out.v_ii;
    const auto e_tot = eval_zora_so_walker_energy(
        *swf, zora_, R3, nullptr, v_coul, arena, grad_log_abs_out, grad_phase_out, &out.psi);
    out.kinetic_re = e_tot.real() - v_coul;
    out.kinetic_im = e_tot.imag();
    out.total_re = e_tot.real();
    out.total_im = e_tot.imag();
    return out;
  }

  // 1. Kinetic energy + primal Psi + grad_log_abs (+ grad_phase) in ONE SINGLE `eval_jet` pass!
  double* g_re_buf = (grad_log_abs_out != nullptr) ? grad_log_abs_out : arena.alloc<double>(D);
  double* g_im_buf = (grad_phase_out != nullptr)
                         ? grad_phase_out
                         : (is_complex ? arena.alloc<double>(D) : nullptr);

  if (has_metric_mass()) {
    double* chol_LT = arena.alloc<double>(9 * ne);
    double* u_vec = arena.alloc<double>(D);
    eval_metric_chol_and_u(R3, chol_LT, u_vec, arena);

    double* gt_re = arena.alloc<double>(D);
    double* gt_im = is_complex ? arena.alloc<double>(D) : nullptr;
    const JetEvalResult jres = wf.eval_jet(R3, gt_re, gt_im, arena, chol_LT);
    out.psi = jres.psi;

    const auto t_c = compute_metric_kinetic_from_jet(ne, jres, gt_re, gt_im, u_vec);
    out.kinetic_re = t_c.real();
    out.kinetic_im = t_c.imag();

    if (grad_log_abs_out != nullptr) {
      recover_euclidean_grad_from_chol(ne, chol_LT, gt_re, grad_log_abs_out);
    }
    if (g_im_buf != nullptr && gt_im != nullptr) {
      recover_euclidean_grad_from_chol(ne, chol_LT, gt_im, g_im_buf);
    }
  } else {
    const auto* swf_marg =
        so_ecp_.active() ? dynamic_cast<const SpinorCapableWavefunction*>(&wf) : nullptr;
    const bool do_so_ecp_marg_kin =
        (swf_marg != nullptr) && so_ecp_.options().marginalize_spins &&
        swf_marg->has_spin_free_components() && !swf_marg->is_continuous_spin() &&
        (ne >= 1) && (static_cast<int>(ne) <= so_ecp_.options().marginal_spin_max_electrons) &&
        (ne <= 10);
    const JetEvalResult jres = wf.eval_jet(R3, g_re_buf, g_im_buf, arena, nullptr);
    out.psi = jres.psi;
    if (!do_so_ecp_marg_kin) {
      const auto t_c = compute_euclidean_kinetic_from_jet(D, jres, g_re_buf, g_im_buf);
      out.kinetic_re = t_c.real();
      out.kinetic_im = t_c.imag();
    } else {
      const std::size_t n_cfg = (std::size_t{1} << ne);
      double* lp_all = arena.alloc<double>(n_cfg);
      std::complex<double>* t_all = arena.alloc<std::complex<double>>(n_cfg);
      double* gr_m = arena.alloc<double>(D);
      double* gi_m = arena.alloc<double>(D);
      double sp_m[16]{};
      double max_lp = -std::numeric_limits<double>::infinity();
      for (std::size_t m = 0; m < n_cfg; ++m) {
        for (std::size_t i = 0; i < ne; ++i) {
          sp_m[i] = (((m >> (ne - 1 - i)) & 1U) != 0U) ? -1.0 : 1.0;
        }
        const JetEvalResult jm = swf_marg->eval_jet_with_spins(R3, sp_m, gr_m, gi_m, arena, nullptr);
        t_all[m] = compute_euclidean_kinetic_from_jet(D, jm, gr_m, gi_m);
        lp_all[m] = std::isfinite(jm.psi.log_abs)
                        ? (2.0 * jm.psi.log_abs)
                        : -std::numeric_limits<double>::infinity();
        if (std::isfinite(lp_all[m]) && lp_all[m] > max_lp) max_lp = lp_all[m];
      }
      if (!std::isfinite(max_lp)) {
        out.kinetic_re = 0.0;
        out.kinetic_im = 0.0;
      } else {
        double denom = 0.0;
        std::complex<double> num{0.0, 0.0};
        for (std::size_t m = 0; m < n_cfg; ++m) {
          if (std::isfinite(lp_all[m])) {
            const double wm = std::exp(lp_all[m] - max_lp);
            denom += wm;
            num += wm * t_all[m];
          }
        }
        const auto t_marg = (denom > 0.0) ? (num / denom) : std::complex<double>{0.0, 0.0};
        out.kinetic_re = t_marg.real();
        out.kinetic_im = t_marg.imag();
      }
    }
  }

  // 2. Local potentials (OBC Coulomb + Local ECP/PH/GenErf or PBC Ewald):
  eval_local_potentials(R3, arena, out.v_ee, out.v_ei_or_local, out.v_ii);

  // 3. Nonlocal ECP / 2c SO-ECP (reusing `out.psi` and `g_im_buf` from `eval_jet`!):
  if (so_ecp_.active()) {
    const auto* swf = dynamic_cast<const SpinorCapableWavefunction*>(&wf);
    if (swf == nullptr) {
      throw std::invalid_argument(
          "LocalEnergyEvaluator (so_ecp): requires a SpinorCapableWavefunction");
    }
    const auto vnl = so_ecp_.eval_nonlocal(
        *swf, R3, nullptr, rng, arena, /*sorep_only=*/false, /*use_obs_grid=*/false,
        fixed_so3_rotations);
    out.v_nonlocal_re = vnl.real();
    out.v_nonlocal_im = vnl.imag();
  } else if (nonlocal_ecp_.active()) {
    const auto vnl = nonlocal_ecp_.eval_walker(
        wf, R3, rng, arena, &out.psi, g_im_buf, fixed_so3_rotations);
    out.v_nonlocal_re = vnl.real();
    out.v_nonlocal_im = vnl.imag();
  }

  out.total_re = out.kinetic_re + out.v_ee + out.v_ei_or_local + out.v_ii + out.v_nonlocal_re;
  out.total_im = out.kinetic_im + out.v_nonlocal_im;

  // 4. Optional central finite-difference `nabla_R E_L` for WQMC (with common random numbers!)
  if (grad_r_el_out != nullptr) {
    const double h = opts_.energy_grad_fd_step;
    const double inv_2h = 0.5 / h;
    core::MatrixView<double> r_pert = core::make_arena_matrix<double>(arena, ne, 3, false);
    std::memcpy(r_pert.data(), R3.data(), D * sizeof(double));
    const core::PCG64 rng_snapshot = rng;
    for (std::size_t d = 0; d < D; ++d) {
      const double orig = r_pert.data()[d];
      r_pert.data()[d] = orig + h;
      core::PCG64 r_plus = rng_snapshot;
      const auto ep = eval_walker(wf, r_pert, r_plus, arena, nullptr, nullptr, fixed_so3_rotations, nullptr);

      r_pert.data()[d] = orig - h;
      core::PCG64 r_minus = rng_snapshot;
      const auto em = eval_walker(wf, r_pert, r_minus, arena, nullptr, nullptr, fixed_so3_rotations, nullptr);

      r_pert.data()[d] = orig;
      grad_r_el_out[d] = (ep.total_re - em.total_re) * inv_2h;
    }
  }

  return out;
}

void LocalEnergyEvaluator::eval_walker_multistate(const Wavefunction& wf,
                                                  core::ConstMatrixView R_states,
                                                  core::PCG64& rng,
                                                  core::Arena& arena,
                                                  MultiStateEnergyResult& out) const {
  const std::size_t S = wf.num_states();
  const std::size_t ne = eff_sys_.num_electrons();
  const std::size_t D = 3 * ne;
  assert(R_states.size() == S * D);
  const bool is_complex = wf.is_complex();

  if (opts_.state_specific) {
    out.E_re.resize({S}, true);
    out.E_im.resize({S}, true);
    out.trace_re = 0.0;
    out.trace_im = 0.0;

    core::ArenaScope scope(arena);
    JetEvalResult* jets = arena.alloc<JetEvalResult>(S);
    core::MatrixView<double> g_re = core::make_arena_matrix<double>(arena, S, D, false);
    core::MatrixView<double> g_im =
        is_complex ? core::make_arena_matrix<double>(arena, S, D, false) : core::MatrixView<double>{};
    std::complex<double>* vnl_s = arena.alloc<std::complex<double>>(S);
    PsiVal* denoms = arena.alloc<PsiVal>(S);

    for (std::size_t j = 0; j < S; ++j) {
      const core::ConstMatrixView R_j(R_states.data() + j * D, ne, 3);
      double v_ee = 0.0, v_ei = 0.0, v_ii = 0.0;
      eval_local_potentials(R_j, arena, v_ee, v_ei, v_ii);
      const double v_diag = v_ee + v_ei + v_ii;

      std::complex<double> t_jj(0.0, 0.0);
      if (has_metric_mass()) {
        double* chol_LT = arena.alloc<double>(9 * ne);
        double* u_vec = arena.alloc<double>(D);
        eval_metric_chol_and_u(R_j, chol_LT, u_vec, arena);
        wf.eval_states_jet(R_j, jets, g_re, g_im, arena, chol_LT);
        t_jj = compute_metric_kinetic_from_jet(
            ne, jets[j], g_re.row_ptr(j), is_complex ? g_im.row_ptr(j) : nullptr, u_vec);
        if (is_complex && nonlocal_ecp_.active()) {
          for (std::size_t s = 0; s < S; ++s) {
            recover_euclidean_grad_from_chol(ne, chol_LT, g_im.row_ptr(s), g_im.row_ptr(s));
          }
        }
      } else {
        wf.eval_states_jet(R_j, jets, g_re, g_im, arena, nullptr);
        t_jj = compute_euclidean_kinetic_from_jet(
            D, jets[j], g_re.row_ptr(j), is_complex ? g_im.row_ptr(j) : nullptr);
      }

      for (std::size_t s = 0; s < S; ++s) denoms[s] = jets[s].psi;
      if (nonlocal_ecp_.active()) {
        nonlocal_ecp_.eval_walker_states(wf, R_j, rng, arena, denoms, g_im, vnl_s);
      } else {
        vnl_s[j] = {0.0, 0.0};
      }

      out.E_re(j) = t_jj.real() + v_diag + vnl_s[j].real();
      out.E_im(j) = t_jj.imag() + vnl_s[j].imag();
      out.trace_re += out.E_re(j);
      out.trace_im += out.E_im(j);
    }
    return;
  }

  // Full S x S local energy matrix:
  //   Psi_mat(j, i)  = psi_i(R_j) * exp(-L_max)
  //   HPsi_mat(j, i) = (H psi_i)(R_j) * exp(-L_max) = E_loc_i(R_j) * Psi_mat(j, i)
  //   E_mat          = Psi_mat^{-1} * HPsi_mat
  out.E_re.resize({S, S}, true);
  out.E_im.resize({S, S}, true);

  core::ArenaScope scope(arena);
  core::MatrixView<double> logabs_mat = core::make_arena_matrix<double>(arena, S, S, false);
  core::MatrixView<double> sp_mat = core::make_arena_matrix<double>(arena, S, S, false);
  core::MatrixView<double> eloc_re = core::make_arena_matrix<double>(arena, S, S, false);
  core::MatrixView<double> eloc_im = core::make_arena_matrix<double>(arena, S, S, true);

  JetEvalResult* jets = arena.alloc<JetEvalResult>(S);
  core::MatrixView<double> g_re = core::make_arena_matrix<double>(arena, S, D, false);
  core::MatrixView<double> g_im =
      is_complex ? core::make_arena_matrix<double>(arena, S, D, false) : core::MatrixView<double>{};
  std::complex<double>* vnl_s = arena.alloc<std::complex<double>>(S);
  PsiVal* denoms = arena.alloc<PsiVal>(S);

  double l_max = -std::numeric_limits<double>::infinity();
  for (std::size_t j = 0; j < S; ++j) {
    const core::ConstMatrixView R_j(R_states.data() + j * D, ne, 3);
    double v_ee = 0.0, v_ei = 0.0, v_ii = 0.0;
    eval_local_potentials(R_j, arena, v_ee, v_ei, v_ii);
    const double v_diag = v_ee + v_ei + v_ii;

    if (has_metric_mass()) {
      double* chol_LT = arena.alloc<double>(9 * ne);
      double* u_vec = arena.alloc<double>(D);
      eval_metric_chol_and_u(R_j, chol_LT, u_vec, arena);
      wf.eval_states_jet(R_j, jets, g_re, g_im, arena, chol_LT);
      for (std::size_t i = 0; i < S; ++i) {
        const auto ti = compute_metric_kinetic_from_jet(
            ne, jets[i], g_re.row_ptr(i), is_complex ? g_im.row_ptr(i) : nullptr, u_vec);
        eloc_re(j, i) = ti.real() + v_diag;
        eloc_im(j, i) = ti.imag();
      }
      if (is_complex && nonlocal_ecp_.active()) {
        for (std::size_t i = 0; i < S; ++i) {
          recover_euclidean_grad_from_chol(ne, chol_LT, g_im.row_ptr(i), g_im.row_ptr(i));
        }
      }
    } else {
      wf.eval_states_jet(R_j, jets, g_re, g_im, arena, nullptr);
      for (std::size_t i = 0; i < S; ++i) {
        const auto ti = compute_euclidean_kinetic_from_jet(
            D, jets[i], g_re.row_ptr(i), is_complex ? g_im.row_ptr(i) : nullptr);
        eloc_re(j, i) = ti.real() + v_diag;
        eloc_im(j, i) = ti.imag();
      }
    }

    for (std::size_t i = 0; i < S; ++i) {
      denoms[i] = jets[i].psi;
      sp_mat(j, i) = jets[i].psi.sign_or_phase;
      logabs_mat(j, i) = jets[i].psi.log_abs;
      if (std::isfinite(jets[i].psi.log_abs) && jets[i].psi.log_abs > l_max) {
        l_max = jets[i].psi.log_abs;
      }
    }

    if (nonlocal_ecp_.active()) {
      nonlocal_ecp_.eval_walker_states(wf, R_j, rng, arena, denoms, g_im, vnl_s);
      for (std::size_t i = 0; i < S; ++i) {
        eloc_re(j, i) += vnl_s[i].real();
        eloc_im(j, i) += vnl_s[i].imag();
      }
    }
  }

  if (!std::isfinite(l_max)) l_max = 0.0;

  if (!is_complex) {
    core::MatrixView<double> Psi_mat = core::make_arena_matrix<double>(arena, S, S, false);
    core::MatrixView<double> HPsi_mat = core::make_arena_matrix<double>(arena, S, S, false);
    core::MatrixView<double> Psi_inv = core::make_arena_matrix<double>(arena, S, S, false);
    for (std::size_t j = 0; j < S; ++j) {
      for (std::size_t i = 0; i < S; ++i) {
        const double p = (sp_mat(j, i) == 0.0 || !std::isfinite(logabs_mat(j, i)))
                             ? 0.0
                             : sp_mat(j, i) * std::exp(logabs_mat(j, i) - l_max);
        Psi_mat(j, i) = p;
        HPsi_mat(j, i) = eloc_re(j, i) * p;
      }
    }
    const auto inv_res = core::linalg::slogdet_and_inv(Psi_mat, Psi_inv, &arena);
    if (inv_res.info == 0 && inv_res.sign != 0.0) {
      core::linalg::gemm(Psi_inv, HPsi_mat, out.E_re.matrix_view(), 1.0, 0.0);
    }
  } else {
    // Embed S x S complex linear system `[A -B; B A] * [X_re; X_im] = [R_re; R_im]` into real 2S x 2S!
    const std::size_t S2 = 2 * S;
    core::MatrixView<double> A2 = core::make_arena_matrix<double>(arena, S2, S2, true);
    core::MatrixView<double> B2 = core::make_arena_matrix<double>(arena, S2, S, true);
    core::MatrixView<double> A2_inv = core::make_arena_matrix<double>(arena, S2, S2, false);
    core::MatrixView<double> X2 = core::make_arena_matrix<double>(arena, S2, S, false);

    for (std::size_t j = 0; j < S; ++j) {
      for (std::size_t i = 0; i < S; ++i) {
        const double mag = std::isfinite(logabs_mat(j, i)) ? std::exp(logabs_mat(j, i) - l_max) : 0.0;
        const double pre = mag * std::cos(sp_mat(j, i));
        const double pim = mag * std::sin(sp_mat(j, i));
        A2(j, i) = pre;
        A2(j, S + i) = -pim;
        A2(S + j, i) = pim;
        A2(S + j, S + i) = pre;

        B2(j, i) = eloc_re(j, i) * pre - eloc_im(j, i) * pim;
        B2(S + j, i) = eloc_re(j, i) * pim + eloc_im(j, i) * pre;
      }
    }
    const auto inv_res = core::linalg::slogdet_and_inv(A2, A2_inv, &arena);
    if (inv_res.info == 0 && inv_res.sign != 0.0) {
      core::linalg::gemm(A2_inv, B2, X2, 1.0, 0.0);
      for (std::size_t r = 0; r < S; ++r) {
        for (std::size_t c = 0; c < S; ++c) {
          out.E_re(r, c) = X2(r, c);
          out.E_im(r, c) = X2(S + r, c);
        }
      }
    }
  }

  out.trace_re = 0.0;
  out.trace_im = 0.0;
  for (std::size_t s = 0; s < S; ++s) {
    out.trace_re += out.E_re(s, s);
    out.trace_im += out.E_im(s, s);
  }
}

void LocalEnergyEvaluator::eval_batch(const Wavefunction& wf,
                                      core::ConstMatrixView positions_b_x_d,
                                      std::uint64_t base_seed,
                                      std::uint64_t step,
                                      double* el_re_out,
                                      double* el_im_out,
                                      PsiVal* psi_out,
                                      core::MatrixView<double> grad_log_abs_b_x_d,
                                      core::MatrixView<double> grad_r_el_b_x_d,
                                      core::ThreadArenaPool& pool,
                                      int num_threads) const {
  const std::size_t B = positions_b_x_d.rows();
  if (B == 0) return;
  const std::size_t ne = eff_sys_.num_electrons();
  assert(positions_b_x_d.cols() == 3 * ne);

  const bool want_grad_log = !grad_log_abs_b_x_d.empty();
  const bool want_grad_el = !grad_r_el_b_x_d.empty() || opts_.compute_energy_grad_r;
  const auto sched = nonlocal_ecp_.active() ? core::WalkerSchedule::kGuided
                                            : core::WalkerSchedule::kStatic;

  core::parallel_for_walkers(
      B, base_seed, step,
      [&](std::size_t w, core::Arena& arena, core::PCG64& rng) {
        const core::ConstMatrixView R_w(positions_b_x_d.row_ptr(w), ne, 3);
        double* g_re_w = want_grad_log ? grad_log_abs_b_x_d.row_ptr(w) : nullptr;
        double* g_el_w =
            (!grad_r_el_b_x_d.empty() && want_grad_el) ? grad_r_el_b_x_d.row_ptr(w) : nullptr;
        const LocalEnergyBreakdown br =
            eval_walker(wf, R_w, rng, arena, g_re_w, nullptr, nullptr, g_el_w);
        el_re_out[w] = br.total_re;
        if (el_im_out != nullptr) el_im_out[w] = br.total_im;
        if (psi_out != nullptr) psi_out[w] = br.psi;
      },
      pool, num_threads, sched);
}

}  // namespace ferminet::ham
