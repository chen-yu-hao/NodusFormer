#include "ferminet/opt/config.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string_view>

namespace ferminet::opt {

// =============================================================================
// Periodic Table (`ferminet/utils/elements.py`, Z = 0 .. 118)
// =============================================================================

namespace {

bool is_lapnet(const std::string& type) {
  constexpr std::string_view name = "lapnet";
  return std::equal(type.begin(), type.end(), name.begin(), name.end(),
                    [](unsigned char c, char expected) { return std::tolower(c) == expected; });
}

bool eq_ci(const std::string& s, std::string_view expected) {
  return std::equal(s.begin(), s.end(), expected.begin(), expected.end(),
                    [](unsigned char c, char e) { return std::tolower(c) == e; });
}

bool is_fir_nodusformer(const std::string& type) {
  return eq_ci(type, "fir_nodusformer") || eq_ci(type, "fire_nodusformer");
}

constexpr ElementInfo kElements[119] = {
    {"X", 0, 0, 0},
    {"H", 1, 1, -1},   {"He", 2, 1, -1},
    {"Li", 3, 2, -1},  {"Be", 4, 2, -1},  {"B", 5, 2, -1},   {"C", 6, 2, -1},
    {"N", 7, 2, -1},   {"O", 8, 2, -1},   {"F", 9, 2, -1},   {"Ne", 10, 2, -1},
    {"Na", 11, 3, -1}, {"Mg", 12, 3, -1}, {"Al", 13, 3, -1}, {"Si", 14, 3, -1},
    {"P", 15, 3, -1},  {"S", 16, 3, -1},  {"Cl", 17, 3, -1}, {"Ar", 18, 3, -1},
    {"K", 19, 4, -1},  {"Ca", 20, 4, -1},
    {"Sc", 21, 4, 1},  {"Ti", 22, 4, 2},  {"V", 23, 4, 3},   {"Cr", 24, 4, 6},
    {"Mn", 25, 4, 5},  {"Fe", 26, 4, 4},  {"Co", 27, 4, 3},  {"Ni", 28, 4, 2},
    {"Cu", 29, 4, 1},  {"Zn", 30, 4, 0},
    {"Ga", 31, 4, -1}, {"Ge", 32, 4, -1}, {"As", 33, 4, -1}, {"Se", 34, 4, -1},
    {"Br", 35, 4, -1}, {"Kr", 36, 4, -1},
    {"Rb", 37, 5, -1}, {"Sr", 38, 5, -1},
    {"Y", 39, 5, 1},   {"Zr", 40, 5, 2},  {"Nb", 41, 5, 5},  {"Mo", 42, 5, 6},
    {"Tc", 43, 5, 5},  {"Ru", 44, 5, 4},  {"Rh", 45, 5, 3},  {"Pd", 46, 5, 0},
    {"Ag", 47, 5, 1},  {"Cd", 48, 5, 0},
    {"In", 49, 5, -1}, {"Sn", 50, 5, -1}, {"Sb", 51, 5, -1}, {"Te", 52, 5, -1},
    {"I", 53, 5, -1},  {"Xe", 54, 5, -1},
    {"Cs", 55, 6, -1}, {"Ba", 56, 6, -1}, {"La", 57, 6, 1},
    {"Ce", 58, 6, 0},  {"Pr", 59, 6, 3},  {"Nd", 60, 6, 4},  {"Pm", 61, 6, 5},
    {"Sm", 62, 6, 6},  {"Eu", 63, 6, 7},  {"Gd", 64, 6, 8},  {"Tb", 65, 6, 5},
    {"Dy", 66, 6, 4},  {"Ho", 67, 6, 3},  {"Er", 68, 6, 2},  {"Tm", 69, 6, 1},
    {"Yb", 70, 6, 0},  {"Lu", 71, 6, 1},
    {"Hf", 72, 6, 2},  {"Ta", 73, 6, 3},  {"W", 74, 6, 4},   {"Re", 75, 6, 5},
    {"Os", 76, 6, 4},  {"Ir", 77, 6, 3},  {"Pt", 78, 6, 2},  {"Au", 79, 6, 1},
    {"Hg", 80, 6, 0},
    {"Tl", 81, 6, -1}, {"Pb", 82, 6, -1}, {"Bi", 83, 6, -1}, {"Po", 84, 6, -1},
    {"At", 85, 6, -1}, {"Rn", 86, 6, -1},
    {"Fr", 87, 7, -1}, {"Ra", 88, 7, -1}, {"Ac", 89, 7, 1},
    {"Th", 90, 7, 2},  {"Pa", 91, 7, 3},  {"U", 92, 7, 4},   {"Np", 93, 7, 5},
    {"Pu", 94, 7, 6},  {"Am", 95, 7, 7},  {"Cm", 96, 7, 8},  {"Bk", 97, 7, 5},
    {"Cf", 98, 7, 4},  {"Es", 99, 7, 3},  {"Fm", 100, 7, 2}, {"Md", 101, 7, 1},
    {"No", 102, 7, 0}, {"Lr", 103, 7, 1},
    {"Rf", 104, 7, 2}, {"Db", 105, 7, 3}, {"Sg", 106, 7, 4}, {"Bh", 107, 7, 5},
    {"Hs", 108, 7, 4}, {"Mt", 109, 7, 3}, {"Ds", 110, 7, 2}, {"Rg", 111, 7, 1},
    {"Cn", 112, 7, 0}, {"Nh", 113, 7, -1},{"Fl", 114, 7, -1},{"Mc", 115, 7, -1},
    {"Lv", 116, 7, -1},{"Ts", 117, 7, -1},{"Og", 118, 7, -1},
};

}  // namespace

int ElementInfo::group() const noexcept {
  if (atomic_number <= 0) return 0;
  if ((58 <= atomic_number && atomic_number <= 71) ||
      (90 <= atomic_number && atomic_number <= 103)) {
    return -1;
  }
  if (atomic_number == 2) return 18;
  constexpr int kPeriodStarts[7] = {1, 3, 11, 19, 37, 55, 87};
  int g = atomic_number - kPeriodStarts[period - 1] + 1;
  if (period < 4 && g > 2) g += 10;
  if (period >= 6 && g > 3) g -= 14;
  return g;
}

int ElementInfo::spin_config() const {
  if (explicit_spin >= 0) return explicit_spin;
  switch (group()) {
    case 1: return 1;
    case 2: return 0;
    case 13: return 1;
    case 14: return 2;
    case 15: return 3;
    case 16: return 2;
    case 17: return 1;
    case 18: return 0;
    default:
      throw std::invalid_argument(std::string("Spin configuration not set for element ") + symbol);
  }
}

const ElementInfo& element_by_z(int z) {
  if (z < 0 || z > 118) {
    throw std::out_of_range("Atomic number out of [0, 118]");
  }
  return kElements[z];
}

const ElementInfo& element_by_symbol(const std::string& symbol) {
  std::string canon;
  canon.reserve(symbol.size());
  for (unsigned char ch : symbol) {
    if (std::isalpha(ch)) {
      canon.push_back(static_cast<char>(ch));
    } else if (!canon.empty()) {
      break;
    }
  }
  if (!canon.empty()) {
    canon[0] = static_cast<char>(std::toupper(static_cast<unsigned char>(canon[0])));
    for (std::size_t i = 1; i < canon.size(); ++i) {
      canon[i] = static_cast<char>(std::tolower(static_cast<unsigned char>(canon[i])));
    }
  } else {
    canon = symbol;
  }
  for (const auto& el : kElements) {
    if (canon == el.symbol) return el;
  }
  throw std::invalid_argument("Unknown chemical element symbol: " + symbol);
}

// =============================================================================
// Exact `init_electrons` (`train.py:85-239`)
// =============================================================================

core::Tensor<double> init_electrons(const SystemSpec& sys,
                                    std::size_t batch_size,
                                    double init_width,
                                    core::PCG64& rng,
                                    std::size_t max_iter) {
  const std::size_t ne = sys.num_electrons();
  const std::size_t nd = static_cast<std::size_t>(sys.ndim);
  const std::size_t D = ne * nd;
  core::Tensor<double> pos({batch_size, D}, true);
  if (batch_size == 0 || D == 0) {
    return pos;
  }

  auto wrap_pbc_if_needed = [&]() {
    if (!sys.pbc.enabled || nd != 3) return;
    const auto& A = sys.pbc.lattice;
    const auto& invA = sys.pbc.inv_lattice;
    for (std::size_t w = 0; w < batch_size; ++w) {
      double* row = pos.matrix_view().row_ptr(w);
      for (std::size_t e = 0; e < ne; ++e) {
        double* r = row + 3 * e;
        double s[3];
        for (int k = 0; k < 3; ++k) {
          s[k] = invA[3 * k + 0] * r[0] + invA[3 * k + 1] * r[1] + invA[3 * k + 2] * r[2];
          s[k] -= std::floor(s[k]);
        }
        for (int k = 0; k < 3; ++k) {
          r[k] = A[3 * k + 0] * s[0] + A[3 * k + 1] * s[1] + A[3 * k + 2] * s[2];
        }
      }
    }
  };

  const std::size_t n_atoms = sys.atoms.size();
  if (n_atoms == 0) {
    rng.fill_normal(pos.data(), pos.size(), 0.0, init_width);
    wrap_pbc_if_needed();
    return pos;
  }

  int total_val_z = 0;
  for (const auto& atom : sys.atoms) {
    total_val_z += static_cast<int>(std::llround(atom.charge));
  }

  std::vector<std::pair<int, int>> atom_spins;
  bool matched = false;

  if (total_val_z != static_cast<int>(ne)) {
    if (n_atoms == 1) {
      atom_spins.push_back({sys.nspins[0], sys.nspins[1]});
      matched = true;
    } else {
      // Charged multi-atom molecule (e.g. core-ionized cations H2O+, CH4+, CO+, N2+):
      // start from neutral atom Hund's-rule valence counts and remove/add electrons
      // round-robin in descending nuclear-charge order (`ferminet/train.py`).
      atom_spins.reserve(n_atoms);
      for (const auto& atom : sys.atoms) {
        const ElementInfo& el = atom.atomic_number > 0
                                    ? element_by_z(atom.atomic_number)
                                    : element_by_symbol(atom.symbol);
        const int core_half = atom.core_electrons / 2;
        atom_spins.push_back({std::max(0, el.nalpha() - core_half),
                              std::max(0, el.nbeta() - core_half)});
      }
      std::vector<std::size_t> order(n_atoms);
      for (std::size_t i = 0; i < n_atoms; ++i) order[i] = i;
      std::stable_sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
        return sys.atoms[a].charge > sys.atoms[b].charge;
      });
      auto adjust_channel = [&](int target, bool is_beta) {
        auto cur_sum = [&]() {
          int s = 0;
          for (const auto& p : atom_spins) s += is_beta ? p.second : p.first;
          return s;
        };
        std::size_t idx = 0;
        std::size_t guard = 0;
        while (cur_sum() > target && guard < 10000) {
          auto& cnt = is_beta ? atom_spins[order[idx % n_atoms]].second
                              : atom_spins[order[idx % n_atoms]].first;
          if (cnt > 0) --cnt;
          ++idx;
          ++guard;
        }
        idx = 0;
        while (cur_sum() < target && guard < 20000) {
          auto& cnt = is_beta ? atom_spins[order[idx % n_atoms]].second
                              : atom_spins[order[idx % n_atoms]].first;
          ++cnt;
          ++idx;
          ++guard;
        }
      };
      adjust_channel(sys.nspins[0], false);
      adjust_channel(sys.nspins[1], true);
      int sum_a = 0, sum_b = 0;
      for (const auto& p : atom_spins) {
        sum_a += p.first;
        sum_b += p.second;
      }
      matched = (sum_a == sys.nspins[0] && sum_b == sys.nspins[1]);
    }
  } else {
    atom_spins.reserve(n_atoms);
    for (const auto& atom : sys.atoms) {
      const ElementInfo& el = atom.atomic_number > 0
                                  ? element_by_z(atom.atomic_number)
                                  : element_by_symbol(atom.symbol);
      const int val_z = static_cast<int>(std::llround(atom.charge));
      int na_a = el.nalpha() - (atom.core_electrons / 2);
      int nb_a = el.nbeta() - (atom.core_electrons - atom.core_electrons / 2);
      if (na_a < 0 || nb_a < 0 || (na_a + nb_a) != val_z) {
        na_a = (val_z + 1) / 2;
        nb_a = val_z - na_a;
      }
      atom_spins.push_back({na_a, nb_a});
    }

    auto sum_spins = [&]() {
      int sa = 0, sb = 0;
      for (const auto& p : atom_spins) {
        sa += p.first;
        sb += p.second;
      }
      return std::make_pair(sa, sb);
    };

    auto cur = sum_spins();
    if (cur.first == sys.nspins[0] && cur.second == sys.nspins[1]) {
      matched = true;
    } else if (cur.first == sys.nspins[1] && cur.second == sys.nspins[0]) {
      for (auto& p : atom_spins) std::swap(p.first, p.second);
      matched = true;
    } else {
      for (std::size_t it = 0; it < max_iter; ++it) {
        const std::size_t ia = static_cast<std::size_t>(rng.bounded_u64(n_atoms));
        std::swap(atom_spins[ia].first, atom_spins[ia].second);
        cur = sum_spins();
        if (cur.first == sys.nspins[0] && cur.second == sys.nspins[1]) {
          matched = true;
          break;
        }
        if (cur.first == sys.nspins[1] && cur.second == sys.nspins[0]) {
          for (auto& p : atom_spins) std::swap(p.first, p.second);
          matched = true;
          break;
        }
      }
    }
  }

  if (!matched) {
    rng.fill_normal(pos.data(), pos.size(), 0.0, init_width);
    wrap_pbc_if_needed();
    return pos;
  }

  // Order all `n_alpha` centers first, then all `n_beta` centers (`train.py:210-228`):
  std::vector<double> centers;
  centers.reserve(D);
  for (std::size_t a = 0; a < n_atoms; ++a) {
    for (int c = 0; c < atom_spins[a].first; ++c) {
      for (std::size_t d = 0; d < nd; ++d) {
        centers.push_back(d < 3 ? sys.atoms[a].coords[d] : 0.0);
      }
    }
  }
  for (std::size_t a = 0; a < n_atoms; ++a) {
    for (int c = 0; c < atom_spins[a].second; ++c) {
      for (std::size_t d = 0; d < nd; ++d) {
        centers.push_back(d < 3 ? sys.atoms[a].coords[d] : 0.0);
      }
    }
  }

  for (std::size_t w = 0; w < batch_size; ++w) {
    double* row = pos.matrix_view().row_ptr(w);
    for (std::size_t j = 0; j < D; ++j) {
      row[j] = centers[j] + init_width * rng.normal();
    }
  }
  wrap_pbc_if_needed();
  return pos;
}

// =============================================================================
// SystemConfig::to_system_spec & FermiNetConfig Validation
// =============================================================================

SystemSpec SystemConfig::to_system_spec() const {
  SystemSpec spec;
  spec.ndim = ndim;
  spec.nspins = electrons;
  spec.pbc = pbc_lattice;
  const double unit_scale = (units == "angstrom") ? kAngstromToBohr : 1.0;
  spec.atoms = molecule;
  if (unit_scale != 1.0) {
    for (auto& a : spec.atoms) {
      a.coords[0] *= unit_scale;
      a.coords[1] *= unit_scale;
      a.coords[2] *= unit_scale;
    }
  }
  return spec;
}

void FermiNetConfig::sync_subconfigs() noexcept {
  optim.adam.lr = optim.lr;
  optim.lamb.lr = optim.lr;
  optim.kfac.lr = optim.lr;
  optim.spring.lr = optim.lr;
  optim.spring.clip_local_energy = optim.clip_local_energy;
  optim.spring.clip_from_median = optim.clip_median;
  optim.spring.center_at_clipped_energy = optim.center_at_clip;
  optim.kspring.lr = optim.lr;
  optim.kspring.clip_local_energy = optim.clip_local_energy;
  optim.kspring.clip_from_median = optim.clip_median;
  optim.kspring.center_at_clipped_energy = optim.center_at_clip;
  optim.ekspring.lr = optim.lr;
  optim.ekspring.clip_local_energy = optim.clip_local_energy;
  optim.ekspring.clip_from_median = optim.clip_median;
  optim.ekspring.center_at_clipped_energy = optim.center_at_clip;
  optim.res.lr = optim.lr;
  optim.res.clip_local_energy = optim.clip_local_energy;
  optim.res.clip_from_median = optim.clip_median;
  optim.res.center_at_clipped_energy = optim.center_at_clip;
  RobustOptConfig r_synced = optim.robust;
  if (r_synced.total_iterations <= 0) r_synced.total_iterations = optim.iterations;
  optim.spring.robust = r_synced;
  optim.ekspring.robust = r_synced;
  optim.res.robust = r_synced;
  Round2OptConfig r2_synced = optim.round2;
  if (r2_synced.total_iterations <= 0) r2_synced.total_iterations = optim.iterations;
  optim.spring.round2 = r2_synced;
  optim.ekspring.round2 = r2_synced;
  optim.res.round2 = r2_synced;
  if (optim.optimizer == "lifecycle_ekspring") {
    optim.lifecycle.enabled = true;
  }
}

void FermiNetConfig::validate(std::size_t num_ranks) const {
  if (is_lapnet(network.network_type)) {
    const auto& l = network.lapnet;
    if (system.pbc_lattice.enabled || system.states || network.spinor || network.complex_output || system.relativistic.hamiltonian != "none" || !network.full_det ||
        (network.envelope != "isotropic" && network.envelope != "diagonal" && network.envelope != "null") ||
        (network.jastrow != "default" && network.jastrow != "simple_ee" && network.jastrow != "none"))
      throw std::invalid_argument("LapNet requires molecular real ground-state full determinants and a supported molecular envelope and Jastrow");
    if (l.num_layers < 1 || l.num_heads < 1 || l.heads_dim < 1 || network.determinants < 1 || l.num_local_updates < 0)
      throw std::invalid_argument("Invalid LapNet dimensions");
  }

  if (batch_size == 0 || (num_ranks > 0 && (batch_size % num_ranks) != 0)) {
    throw std::invalid_argument("batch_size must be positive and divisible by num_ranks");
  }
  if (mcmc.kernel == "legacy" && smc.enabled) {
    throw std::invalid_argument("smc.enabled=true requires a modern mcmc.kernel (!= 'legacy')");
  }
  if (mcmc.kernel != "legacy" && mcmc.blocks != 1) {
    throw std::invalid_argument("mcmc.blocks > 1 is only supported when mcmc.kernel == 'legacy'");
  }
  if (optim.objective != "vmc" && optim.objective != "wqmc" && optim.objective != "vmc_overlap") {
    throw std::invalid_argument("Unrecognized optim.objective: " + optim.objective);
  }
  if (optim.objective == "wqmc" &&
      (optim.optimizer == "spring" || optim.optimizer == "kspring" ||
       optim.optimizer == "ekspring" || optim.optimizer == "res" ||
       optim.optimizer == "proximal_ekspring" ||
       optim.optimizer == "adam_ekspring" || optim.optimizer == "lifecycle_ekspring")) {
    throw std::invalid_argument("SPRING/RES family optimizers cannot be combined with objective='wqmc'");
  }
  if (optim.optimizer != "none" && optim.optimizer != "adam" && optim.optimizer != "lamb" &&
      optim.optimizer != "kfac" && optim.optimizer != "spring" && optim.optimizer != "kspring" &&
      optim.optimizer != "ekspring" && optim.optimizer != "res" &&
      optim.optimizer != "proximal_ekspring" &&
      optim.optimizer != "adam_ekspring" && optim.optimizer != "lifecycle_ekspring") {
    throw std::invalid_argument("Unrecognized optim.optimizer: " + optim.optimizer);
  }
  if (optim.optimizer == "adam_ekspring") {
    const auto& ac = optim.adam_ekspring;
    if (ac.b1 < 0.0 || ac.b1 >= 1.0 || ac.b2 < 0.0 || ac.b2 >= 1.0) {
      throw std::invalid_argument("optim.adam_ekspring.{b1,b2} must be in [0, 1)");
    }
    if (ac.q_max < 0.0 || ac.q_max > 0.5) {
      throw std::invalid_argument("optim.adam_ekspring.q_max must be in [0, 0.5]");
    }
    if (ac.eps_rel <= 0.0 || ac.fs_scale <= 0.0) {
      throw std::invalid_argument("optim.adam_ekspring.{eps_rel,fs_scale} must be > 0");
    }
  }
  if (optim.spring.gram.mode == GramMode::Nystrom && optim.spring.rnc.order > 1) {
    throw std::invalid_argument("spring.gram.mode='nystrom' cannot be combined with rnc.order > 1");
  }

  // Relativistic & two-component spinor cross-field validation (`ferminet/train.py::_check_relativistic_config`):
  const auto& rc = system.relativistic;
  const std::string& rh = rc.hamiltonian;
  if (rh != "none" && rh != "zora" && rh != "zora_so" && rh != "so_ecp") {
    throw std::invalid_argument("Unknown system.relativistic.hamiltonian: " + rh);
  }
  if (rc.zora_potential != "nuclear" && rc.zora_potential != "screened" &&
      rc.zora_potential != "atomic" && rc.zora_potential != "atomic_sapa") {
    throw std::invalid_argument("Unknown system.relativistic.zora_potential: " + rc.zora_potential);
  }
  if (rc.so_screening != "none" && rc.so_screening != "boettger") {
    throw std::invalid_argument("Unknown system.relativistic.so_screening: " + rc.so_screening);
  }
  if (system.parity != 0 && system.parity != 1 && system.parity != -1) {
    throw std::invalid_argument("system.parity must be 0, +1, or -1");
  }
  if (!rc.spin_representation.empty() && rc.spin_representation != "discrete" &&
      rc.spin_representation != "continuous") {
    throw std::invalid_argument("Unknown system.relativistic.spin_representation: " + rc.spin_representation);
  }
  const bool is_zora_so = (rh == "zora_so");
  const bool is_so_ecp = (rh == "so_ecp");
  const bool use_so = is_zora_so || rc.spin_orbit;
  const bool use_spinor = is_zora_so || is_so_ecp || use_so || network.spinor;
  const bool use_complex = is_zora_so || is_so_ecp || use_so || network.spinor || network.complex_output;
  if (optim.second_order.any_enabled()) {
    const auto& so = optim.second_order;
    if (optim.optimizer != "spring" && optim.optimizer != "ekspring" &&
        optim.optimizer != "res" &&
        optim.optimizer != "proximal_ekspring" && optim.optimizer != "adam_ekspring") {
      throw std::invalid_argument(
          "optim.second_order.{cs_tr,slm} requires optim.optimizer in {spring, ekspring, res, proximal_ekspring, adam_ekspring}");
    }
    if (optim.objective != "vmc" || system.states >= 2 || use_complex || use_spinor ||
        optim.basis_anchor.enabled || optim.maxmin_anchor.enabled) {
      throw std::invalid_argument(
          "optim.second_order.{cs_tr,slm} requires real single-state VMC (states <= 1, no spinor/complex/anchor)");
    }
    if (so.cs_every < 1 || so.cs_every > 100 || so.cs_warmup_steps < 0) {
      throw std::invalid_argument("optim.second_order.cs_every must be in [1, 100] and cs_warmup_steps >= 0");
    }
    if (!std::isfinite(so.cs_ess_min) || so.cs_ess_min <= 0.0 || so.cs_ess_min > 1.0) {
      throw std::invalid_argument("optim.second_order.cs_ess_min must be finite and in (0, 1]");
    }
    if (!std::isfinite(so.cs_ucb_kappa) || so.cs_ucb_kappa < 0.0) {
      throw std::invalid_argument("optim.second_order.cs_ucb_kappa must be finite and >= 0");
    }
    if (!std::isfinite(so.cs_nc_min) || !std::isfinite(so.cs_nc_max) ||
        so.cs_nc_min <= 0.0 || so.cs_nc_max < so.cs_nc_min) {
      throw std::invalid_argument("optim.second_order.cs_nc_{min,max} must be finite and satisfy 0 < min <= max");
    }
    if (!std::isfinite(so.cs_damping_min) || !std::isfinite(so.cs_damping_max) ||
        !std::isfinite(so.cs_damping_factor) || so.cs_damping_min <= 0.0 ||
        so.cs_damping_max < so.cs_damping_min || so.cs_damping_factor <= 1.0) {
      throw std::invalid_argument("optim.second_order.cs_damping_{min,max,factor} invalid");
    }
    if (so.slm_every < 1 || so.slm_warmup_steps < 0) {
      throw std::invalid_argument("optim.second_order.slm_every must be >= 1 and slm_warmup_steps >= 0");
    }
    if (so.slm_dim < 1 || so.slm_dim > 8) {
      throw std::invalid_argument("optim.second_order.slm_dim must be in [1, 8]");
    }
    if (!std::isfinite(so.slm_fd_eps) || so.slm_fd_eps < 0.0 ||
        !std::isfinite(so.slm_log_psi_fd_eps) || so.slm_log_psi_fd_eps < 0.0) {
      throw std::invalid_argument("optim.second_order.slm_*_fd_eps must be finite and >= 0");
    }
    if (!std::isfinite(so.slm_diag_shift) || !std::isfinite(so.slm_shift_min) ||
        !std::isfinite(so.slm_shift_max) || so.slm_diag_shift <= 0.0 ||
        so.slm_shift_min <= 0.0 || so.slm_shift_max < so.slm_shift_min) {
      throw std::invalid_argument("optim.second_order.slm_diag_shift / shift_{min,max} must be finite and > 0");
    }
    if (!std::isfinite(so.slm_xi) || so.slm_xi < 0.0 || so.slm_xi > 1.0) {
      throw std::invalid_argument("optim.second_order.slm_xi must be finite and in [0, 1]");
    }
    if (!std::isfinite(so.slm_max_radius) || so.slm_max_radius <= 0.0) {
      throw std::invalid_argument("optim.second_order.slm_max_radius must be finite and > 0");
    }
    if (!std::isfinite(so.slm_ess_min) || so.slm_ess_min <= 0.0 || so.slm_ess_min > 1.0 ||
        !std::isfinite(so.slm_ucb_kappa) || so.slm_ucb_kappa < 0.0) {
      throw std::invalid_argument("optim.second_order.slm_{ess_min,ucb_kappa} invalid");
    }
    if (!std::isfinite(so.slm_svd_tol) || so.slm_svd_tol <= 0.0 || so.slm_svd_tol >= 1.0) {
      throw std::invalid_argument("optim.second_order.slm_svd_tol must be finite and in (0, 1)");
    }
    if (!std::isfinite(so.slm_mad_clip) || so.slm_mad_clip < 0.0) {
      throw std::invalid_argument("optim.second_order.slm_mad_clip must be finite and >= 0");
    }
  }
  const bool net_full_det = is_zora_so || is_so_ecp || use_so || network.spinor || network.full_det;
  std::string spin_rep = rc.spin_representation;
  if (spin_rep.empty()) {
    if (is_so_ecp || mcmc.spin_sampling || (is_zora_so && network.network_type == "psiformer")) {
      spin_rep = "discrete";
    } else {
      spin_rep = is_zora_so ? "continuous" : "discrete";
    }
  }
  const bool continuous_spin = use_spinor && (spin_rep == "continuous");
  const bool use_spin_sampling = is_zora_so || is_so_ecp || use_so || mcmc.spin_sampling ||
                                 (use_spinor && rc.spin_representation == "continuous");

  if (use_spinor && !net_full_det) {
    throw std::invalid_argument("Two-component spinor wavefunctions require network.full_det=true");
  }
  if (use_spinor && system.states > 0) {
    throw std::invalid_argument("Two-component spinor wavefunctions require system.states == 0");
  }
  if (mcmc.spin_sampling && !use_spinor) {
    throw std::invalid_argument("mcmc.spin_sampling=true requires a two-component spinor wavefunction");
  }
  if (continuous_spin && (observables.s2 || optim.spin_energy > 0.0)) {
    throw std::invalid_argument("observables.s2 and spin_energy require discrete spin representation");
  }
  if (is_so_ecp && continuous_spin) {
    throw std::invalid_argument("hamiltonian='so_ecp' requires discrete spin coordinates");
  }
  if ((is_so_ecp || use_so) && optim.objective != "vmc") {
    throw std::invalid_argument("Spin-orbit / SO-ECP calculations only support optim.objective='vmc'");
  }
  if (observables.spin_orbit && !(use_spinor && use_complex)) {
    throw std::invalid_argument("observables.spin_orbit=true requires a complex spinor wavefunction");
  }
  if (observables.bp_so_2e && (!use_spinor || continuous_spin)) {
    throw std::invalid_argument("observables.bp_so_2e=true requires a discrete complex spinor wavefunction");
  }
  if (observables.breit_pauli && (use_spinor || use_spin_sampling || rh != "none")) {
    throw std::invalid_argument(
        "observables.breit_pauli=true requires non-relativistic fixed-spin Hamiltonian (hamiltonian='none')");
  }
  if (rc.has_target_mj) {
    if (!(use_spinor && use_complex)) {
      throw std::invalid_argument("system.relativistic.target_mj requires a complex spinor wavefunction");
    }
    if (system.ndim != 3 || system.pbc_lattice.enabled || system.states > 0) {
      throw std::invalid_argument("target_mj requires 3D open-boundary ground-state system");
    }
    if (rc.mj_projection_order < 2) {
      throw std::invalid_argument("mj_projection_order must be >= 2");
    }
    const int ne = system.electrons[0] + system.electrons[1];
    if (ne > 0) {
      const double two_mj = 2.0 * rc.target_mj;
      const long long tmj_i = std::llround(two_mj);
      if (std::abs(two_mj - static_cast<double>(tmj_i)) > 1e-9 ||
          ((std::abs(tmj_i) % 2) != (ne % 2))) {
        throw std::invalid_argument("target_mj parity incompatible with electron count N_e");
      }
    }
    if (system.molecule.size() > 1) {
      for (const auto& a : system.molecule) {
        if (std::abs(a.coords[0]) > 1e-7 || std::abs(a.coords[1]) > 1e-7) {
          throw std::invalid_argument("target_mj requires all nuclei to lie along the z-axis");
        }
      }
    }
  }
  if (!rc.j0_projection.empty()) {
    if (rc.j0_projection != "T" && rc.j0_projection != "O" && rc.j0_projection != "D4_A2") {
      throw std::invalid_argument("j0_projection must be '', 'T', 'O', or 'D4_A2'");
    }
    const int ne = system.electrons[0] + system.electrons[1];
    if (ne > 0 && (ne % 2) != 0) {
      throw std::invalid_argument("j0_projection requires an even number of electrons");
    }
    if (rc.has_target_mj) {
      throw std::invalid_argument("j0_projection cannot be combined with target_mj");
    }
    if (network.jastrow != "none" && network.jastrow != "spatial_ee") {
      throw std::invalid_argument("j0_projection requires network.jastrow in {'none', 'spatial_ee'}");
    }
  }
  if (rh != "none" || observables.breit_pauli || observables.spin_orbit ||
      observables.zora_scaled || observables.bp_so_2e) {
    if (system.states > 0 || system.pbc_lattice.enabled || system.ndim != 3) {
      throw std::invalid_argument("Relativistic Hamiltonians/observables require 3D OBC ground states");
    }
    if ((rh == "zora" || rh == "zora_so" || observables.breit_pauli) &&
        (!system.ecp.empty() || system.gen_ecp.enabled || system.pseudo_hamiltonian.enabled)) {
      throw std::invalid_argument("All-electron ZORA / Breit-Pauli cannot be combined with pseudopotentials");
    }
  }
  const bool use_spinor_cfg =
      (rh == "zora_so") || (rh == "so_ecp") || rc.spin_orbit || network.spinor;
  const bool is_nodusformer_cfg =
      (network.network_type == "nodusformer" || network.network_type == "fast_psiformer_lowrank");
  const bool is_fir_nodusformer_cfg = is_fir_nodusformer(network.network_type);
  if (use_spinor_cfg && is_nodusformer_cfg) {
    throw std::invalid_argument(
        "2-component spinor wavefunctions support 'psiformer' or 'ferminet' backbones, not 'nodusformer'");
  }
  if (is_nodusformer_cfg && network.jastrow == "spatial_ee") {
    throw std::invalid_argument(
        "network.jastrow='spatial_ee' is not supported with NodusFormer; use 'simple_ee' or 'none'");
  }
  if (is_nodusformer_cfg) {
    const auto& nf = network.nodusformer;
    if (system.ndim != 3 || system.pbc_lattice.enabled) {
      throw std::invalid_argument(
          "NodusFormer requires a 3D open-boundary system (ndim == 3 and PBC disabled)");
    }
    if (network.determinants < 1) {
      throw std::invalid_argument("NodusFormer requires network.determinants >= 1");
    }
    if (nf.num_layers < 1 || nf.embed_dim < 1 || nf.num_heads < 1 || nf.heads_dim < 1 ||
        nf.qk_dim < 1 || nf.lowrank_rank < 1) {
      throw std::invalid_argument(
          "Invalid NodusFormer dimensions: num_layers, embed_dim, num_heads, heads_dim, "
          "qk_dim, and lowrank_rank must all be >= 1");
    }
    for (int d : nf.mlp_hidden_dims) {
      if (d < 1) {
        throw std::invalid_argument(
            "network.nodusformer.mlp_hidden_dims entries must all be >= 1");
      }
    }
    if (nf.dense_steps) {
      for (int s : *nf.dense_steps) {
        if (s <= 0 || s >= nf.num_layers) {
          throw std::invalid_argument(
              "network.nodusformer.dense_steps entries must satisfy 0 < s < num_layers");
        }
      }
    }
    if (nf.use_neural_pair_jastrow &&
        (nf.pair_jastrow_ctx_dim < 1 || nf.pair_jastrow_hidden_dim < 1)) {
      throw std::invalid_argument(
          "network.nodusformer.pair_jastrow_ctx_dim and pair_jastrow_hidden_dim must be >= 1 "
          "when use_neural_pair_jastrow=true");
    }
    if (!std::isfinite(nf.pair_jastrow_scale)) {
      throw std::invalid_argument("network.nodusformer.pair_jastrow_scale must be finite");
    }
    if (!std::isfinite(nf.pair_jastrow_r0) || !(nf.pair_jastrow_r0 > 0.0)) {
      throw std::invalid_argument(
          "network.nodusformer.pair_jastrow_r0 must be finite and > 0");
    }
    if (!std::isfinite(nf.pair_jastrow_cutoff) || nf.pair_jastrow_cutoff < 0.0) {
      throw std::invalid_argument("network.nodusformer.pair_jastrow_cutoff must be finite and >= 0");
    }
    if (!eq_ci(nf.attn_mode, "dense_q") && !eq_ci(nf.attn_mode, "dense_v") &&
        !eq_ci(nf.attn_mode, "hybrid")) {
      throw std::invalid_argument(
          "network.nodusformer.attn_mode must be 'dense_q', 'dense_v', or 'hybrid'; got '" +
          nf.attn_mode + "'");
    }
    if (!std::isfinite(nf.envelope_sigma_min) || nf.envelope_sigma_min < 0.0) {
      throw std::invalid_argument(
          "network.nodusformer.envelope_sigma_min must be finite and >= 0");
    }
    if (!eq_ci(nf.pair_rbf_profile, "legacy") && !eq_ci(nf.pair_rbf_profile, "core_resolved")) {
      throw std::invalid_argument(
          "network.nodusformer.pair_rbf_profile must be 'legacy' or 'core_resolved'; got '" +
          nf.pair_rbf_profile + "'");
    }
    if (nf.mb_jastrow_hidden_dim < 1) {
      throw std::invalid_argument("network.nodusformer.mb_jastrow_hidden_dim must be >= 1");
    }
    if (!std::isfinite(nf.en_jastrow_init_cusp_frac) || nf.en_jastrow_init_cusp_frac < 0.0) {
      throw std::invalid_argument(
          "network.nodusformer.en_jastrow_init_cusp_frac must be finite and >= 0");
    }
  }
  if (is_fir_nodusformer_cfg) {
    if (system.ndim != 3 || system.pbc_lattice.enabled) {
      throw std::invalid_argument(
          "FiR-NodusFormer requires a 3D open-boundary system (ndim == 3 and PBC disabled)");
    }
    if (use_spinor_cfg) {
      throw std::invalid_argument(
          "2-component spinor wavefunctions support 'psiformer' or 'ferminet' backbones, not 'fir_nodusformer'");
    }
    if (network.complex_output) {
      throw std::invalid_argument(
          "FiR-NodusFormer does not support network.complex_output=true");
    }
    if (!network.full_det) {
      throw std::invalid_argument(
          "FiR-NodusFormer requires network.full_det=true");
    }
    if (network.determinants < 1) {
      throw std::invalid_argument(
          "FiR-NodusFormer requires network.determinants >= 1");
    }
    if (eq_ci(network.jastrow, "spatial_ee") ||
        (!eq_ci(network.jastrow, "default") && !eq_ci(network.jastrow, "simple_ee") &&
         !eq_ci(network.jastrow, "none"))) {
      throw std::invalid_argument(
          "network.jastrow='" + network.jastrow +
          "' is not supported with FiR-NodusFormer; use 'default', 'simple_ee', or 'none'");
    }
    if (!network.envelope.empty() && !eq_ci(network.envelope, "isotropic") &&
        !eq_ci(network.envelope, "diagonal") && !eq_ci(network.envelope, "full") &&
        !eq_ci(network.envelope, "bottleneck") && !eq_ci(network.envelope, "null")) {
      throw std::invalid_argument(
          "FiR-NodusFormer requires a pre-determinant molecular envelope "
          "('isotropic', 'diagonal', 'full', 'bottleneck', or 'null'); got '" +
          network.envelope + "'");
    }
    const auto& f = network.fir_nodusformer;
    if (f.num_layers < 1 || f.embed_dim < 1 || f.num_heads < 1 || f.heads_dim < 1 ||
        f.qk_dim < 1 || f.lowrank_rank < 1) {
      throw std::invalid_argument(
          "Invalid FiR-NodusFormer dimensions: num_layers, embed_dim, num_heads, heads_dim, "
          "qk_dim, and lowrank_rank must all be >= 1");
    }
    for (int d : f.mlp_hidden_dims) {
      if (d < 1) {
        throw std::invalid_argument(
            "network.fir_nodusformer.mlp_hidden_dims entries must all be >= 1");
      }
    }
    if (f.dense_steps) {
      for (int s : *f.dense_steps) {
        if (s <= 0 || s >= f.num_layers) {
          throw std::invalid_argument(
              "network.fir_nodusformer.dense_steps entries must satisfy 0 < s < num_layers");
        }
      }
    }
    if (f.use_neural_pair_jastrow &&
        (f.pair_jastrow_ctx_dim < 1 || f.pair_jastrow_hidden_dim < 1)) {
      throw std::invalid_argument(
          "network.fir_nodusformer.pair_jastrow_ctx_dim and pair_jastrow_hidden_dim must be >= 1 "
          "when use_neural_pair_jastrow=true");
    }
    if (!std::isfinite(f.pair_jastrow_scale)) {
      throw std::invalid_argument("network.fir_nodusformer.pair_jastrow_scale must be finite");
    }
    if (!std::isfinite(f.pair_jastrow_r0) || !(f.pair_jastrow_r0 > 0.0)) {
      throw std::invalid_argument(
          "network.fir_nodusformer.pair_jastrow_r0 must be finite and > 0");
    }
    if (!std::isfinite(f.ee_cutoff) || !(f.ee_cutoff > 0.0)) {
      throw std::invalid_argument("network.fir_nodusformer.ee_cutoff must be finite and > 0");
    }
    if (!std::isfinite(f.en_cutoff)) {
      throw std::invalid_argument("network.fir_nodusformer.en_cutoff must be finite");
    }
    if (!std::isfinite(f.envelope_cutoff)) {
      throw std::invalid_argument("network.fir_nodusformer.envelope_cutoff must be finite");
    }
    if (!std::isfinite(f.jastrow_cutoff)) {
      throw std::invalid_argument("network.fir_nodusformer.jastrow_cutoff must be finite");
    }
    if (f.max_ee_neighbors < 0 || f.max_en_neighbors < 0) {
      throw std::invalid_argument(
          "network.fir_nodusformer.max_ee_neighbors and max_en_neighbors must be >= 0");
    }
    if (f.use_register_jastrow &&
        (f.num_registers < 1 || f.register_dim < 1 || f.register_mlp_dim < 1)) {
      throw std::invalid_argument(
          "network.fir_nodusformer.num_registers, register_dim, and register_mlp_dim must be >= 1 "
          "when use_register_jastrow=true");
    }
  }
  if (use_spinor_cfg &&
      (optim.optimizer == "kspring" || optim.optimizer == "ekspring" ||
       optim.optimizer == "res" ||
       optim.optimizer == "proximal_ekspring" || optim.optimizer == "adam_ekspring" ||
       optim.optimizer == "lifecycle_ekspring")) {
    throw std::invalid_argument(
        "2-component complex spinor wavefunctions support optim.optimizer in {'kfac', 'spring', 'adam', 'lamb', 'none'}");
  }
  if (optim.ema_decay < 0.0 || optim.ema_decay >= 1.0) {
    throw std::invalid_argument("optim.ema_decay must be in [0.0, 1.0)");
  }
  if (!std::isfinite(optim.ekspring.centered_shrink_tau) ||
      optim.ekspring.centered_shrink_tau < 0.0 || optim.ekspring.centered_shrink_tau > 1.0) {
    throw std::invalid_argument("optim.ekspring.centered_shrink_tau must be finite and in [0.0, 1.0]");
  }
  if (!eq_ci(pretrain.optimizer, "adam") && !eq_ci(pretrain.optimizer, "lamb")) {
    throw std::invalid_argument(
        "pretrain.optimizer must be 'adam' or 'lamb'; got '" + pretrain.optimizer + "'");
  }
  if (!std::isfinite(pretrain.lr) || pretrain.lr <= 0.0) {
    throw std::invalid_argument("pretrain.lr must be finite and > 0");
  }
  if (!std::isfinite(optim.clip_local_energy_late) || optim.clip_local_energy_late < 0.0) {
    throw std::invalid_argument("optim.clip_local_energy_late must be finite and >= 0.0");
  }
  if (optim.clip_ramp_start < 0) {
    throw std::invalid_argument("optim.clip_ramp_start must be >= 0");
  }
  if (optim.init_warmup_steps < 0 || optim.det_gauge_recenter_every < 0 ||
      optim.det_log_weight_warmup_steps < 0) {
    throw std::invalid_argument(
        "optim.{init_warmup_steps,det_gauge_recenter_every,det_log_weight_warmup_steps} must be >= 0");
  }
  if (optim.det_gauge_recenter_every > 0 && is_nodusformer_cfg &&
      !network.nodusformer.use_det_weights) {
    throw std::invalid_argument(
        "optim.det_gauge_recenter_every > 0 requires network.nodusformer.use_det_weights=true");
  }
  if (!std::isfinite(optim.det_log_weight_floor) || optim.det_log_weight_floor > 0.0) {
    throw std::invalid_argument("optim.det_log_weight_floor must be finite and <= 0.0");
  }
  if (!std::isfinite(optim.det_log_weight_pull) || optim.det_log_weight_pull < 0.0 ||
      optim.det_log_weight_pull > 1.0) {
    throw std::invalid_argument("optim.det_log_weight_pull must be in [0.0, 1.0]");
  }
  if (!std::isfinite(optim.det_homeostat_floor) || optim.det_homeostat_floor > 0.0) {
    throw std::invalid_argument("optim.det_homeostat_floor must be finite and <= 0.0");
  }
  if (!std::isfinite(optim.det_homeostat_rate) || optim.det_homeostat_rate <= 0.0) {
    throw std::invalid_argument("optim.det_homeostat_rate must be finite and > 0.0");
  }
  if (!std::isfinite(optim.det_homeostat_max_step) || optim.det_homeostat_max_step <= 0.0) {
    throw std::invalid_argument("optim.det_homeostat_max_step must be finite and > 0.0");
  }
  if (optim.det_homeostat_stop_step < 0) {
    throw std::invalid_argument("optim.det_homeostat_stop_step must be >= 0");
  }
  if (optim.det_homeostat_floor < 0.0 && is_nodusformer_cfg &&
      !network.nodusformer.use_det_weights) {
    throw std::invalid_argument(
        "optim.det_homeostat_floor < 0 requires network.nodusformer.use_det_weights=true");
  }
  if (optim.det_mitosis_every < 0) {
    throw std::invalid_argument("optim.det_mitosis_every must be >= 0");
  }
  if (!std::isfinite(optim.det_mitosis_min_prob) || optim.det_mitosis_min_prob <= 0.0 ||
      optim.det_mitosis_min_prob >= 1.0) {
    throw std::invalid_argument("optim.det_mitosis_min_prob must be finite and in (0.0, 1.0)");
  }
  if (!std::isfinite(optim.det_mitosis_noise) || optim.det_mitosis_noise < 0.0) {
    throw std::invalid_argument("optim.det_mitosis_noise must be finite and >= 0.0");
  }
  if (optim.det_mitosis_max_per_event < 1) {
    throw std::invalid_argument("optim.det_mitosis_max_per_event must be >= 1");
  }
  if (optim.det_mitosis_stop_step < 0) {
    throw std::invalid_argument("optim.det_mitosis_stop_step must be >= 0");
  }
  if (optim.det_mitosis_every > 0 && is_nodusformer_cfg &&
      !network.nodusformer.use_det_weights) {
    throw std::invalid_argument(
        "optim.det_mitosis_every > 0 requires network.nodusformer.use_det_weights=true");
  }
  {
    const auto& ek = optim.ekspring;
    if (!std::isfinite(ek.damping.damping_max) || ek.damping.damping_max <= 0.0 ||
        ek.damping.damping_max < ek.damping.damping_min) {
      throw std::invalid_argument(
          "optim.ekspring.max_damping must be finite, > 0, and >= min_damping");
    }
    if (!std::isfinite(ek.damping.damping_decay) || ek.damping.damping_decay < 0.0) {
      throw std::invalid_argument("optim.ekspring.damping_decay must be finite and >= 0.0");
    }
    if (!std::isfinite(ek.damping.damping_delay) || ek.damping.damping_delay < 0.0) {
      throw std::invalid_argument("optim.ekspring.damping_delay must be finite and >= 0.0");
    }
    if (!std::isfinite(ek.lr_damping_coscale) || ek.lr_damping_coscale < 0.0) {
      throw std::invalid_argument("optim.ekspring.lr_damping_coscale must be finite and >= 0.0");
    }
    if (!std::isfinite(ek.damping_noise_floor_scale) || ek.damping_noise_floor_scale < 0.0) {
      throw std::invalid_argument(
          "optim.ekspring.damping_noise_floor_scale must be finite and >= 0.0");
    }
    if (!std::isfinite(ek.envelope_pi_damping_mult) || ek.envelope_pi_damping_mult <= 0.0) {
      throw std::invalid_argument(
          "optim.ekspring.envelope_pi_damping_mult must be finite and > 0.0");
    }
    if (!std::isfinite(ek.envelope_sigma_damping_mult) || ek.envelope_sigma_damping_mult <= 0.0) {
      throw std::invalid_argument(
          "optim.ekspring.envelope_sigma_damping_mult must be finite and > 0.0");
    }
    if (!std::isfinite(ek.det_weights_damping_mult) || ek.det_weights_damping_mult <= 0.0) {
      throw std::invalid_argument(
          "optim.ekspring.det_weights_damping_mult must be finite and > 0.0");
    }
    if (!std::isfinite(ek.lowrank_v_damping_mult) || ek.lowrank_v_damping_mult <= 0.0) {
      throw std::invalid_argument(
          "optim.ekspring.lowrank_v_damping_mult must be finite and > 0.0");
    }
    if (!std::isfinite(ek.det_weights_wd) || ek.det_weights_wd < 0.0) {
      throw std::invalid_argument("optim.ekspring.det_weights_wd must be finite and >= 0.0");
    }
  }
  {
    const auto& ec = optim.ekspring;
    if (!std::isfinite(ec.damping.damping_decay) || ec.damping.damping_decay < 0.0) {
      throw std::invalid_argument("optim.ekspring.damping_decay must be finite and >= 0");
    }
    if (!std::isfinite(ec.damping.damping_delay) || ec.damping.damping_delay <= 0.0) {
      throw std::invalid_argument("optim.ekspring.damping_delay must be finite and > 0");
    }
    if (ec.ring_slots < 1 || ec.ring_slots > 64) {
      throw std::invalid_argument("optim.ekspring.ring_slots must be in [1, 64]");
    }
    if (!std::isfinite(ec.ring_decay) || ec.ring_decay <= 0.0 || ec.ring_decay > 1.0) {
      throw std::invalid_argument("optim.ekspring.ring_decay must be in (0, 1]");
    }
    if (!std::isfinite(ec.ring_geodesic_sigma_fs) || ec.ring_geodesic_sigma_fs < 0.0) {
      throw std::invalid_argument("optim.ekspring.ring_geodesic_sigma_fs must be finite and >= 0");
    }
    if (!std::isfinite(ec.ring_reset_fs_norm) || ec.ring_reset_fs_norm < 0.0) {
      throw std::invalid_argument("optim.ekspring.ring_reset_fs_norm must be finite and >= 0");
    }
    if (!std::isfinite(ec.ring_vram_budget_gib) || ec.ring_vram_budget_gib < 0.0) {
      throw std::invalid_argument("optim.ekspring.ring_vram_budget_gib must be finite and >= 0");
    }
    if (!std::isfinite(ec.geodesic_max_ratio) || ec.geodesic_max_ratio < 0.0) {
      throw std::invalid_argument("optim.ekspring.geodesic_max_ratio must be finite and >= 0");
    }
    if (!std::isfinite(ec.geodesic_min_fs_norm) || ec.geodesic_min_fs_norm < 0.0) {
      throw std::invalid_argument("optim.ekspring.geodesic_min_fs_norm must be finite and >= 0");
    }
    if (!std::isfinite(ec.geodesic_clip_mad) || ec.geodesic_clip_mad < 0.0) {
      throw std::invalid_argument("optim.ekspring.geodesic_clip_mad must be finite and >= 0");
    }
    if (!std::isfinite(ec.geodesic_damping) || ec.geodesic_damping < 0.0) {
      throw std::invalid_argument("optim.ekspring.geodesic_damping must be finite and >= 0");
    }
    if (!std::isfinite(ec.adaptive_fs_nc_min) || ec.adaptive_fs_nc_min <= 0.0 ||
        !std::isfinite(ec.adaptive_fs_nc_max) || ec.adaptive_fs_nc_max < ec.adaptive_fs_nc_min) {
      throw std::invalid_argument(
          "optim.ekspring.adaptive_fs_nc_{min,max} must be finite with 0 < min <= max");
    }
    if (!std::isfinite(ec.adaptive_fs_target_defect) || ec.adaptive_fs_target_defect <= 0.0 ||
        !std::isfinite(ec.adaptive_fs_min_ess) || ec.adaptive_fs_min_ess < 0.0 ||
        ec.adaptive_fs_min_ess > 1.0 || !std::isfinite(ec.adaptive_fs_grow) ||
        ec.adaptive_fs_grow < 1.0 || !std::isfinite(ec.adaptive_fs_shrink) ||
        ec.adaptive_fs_shrink <= 0.0 || ec.adaptive_fs_shrink > 1.0) {
      throw std::invalid_argument("Invalid optim.ekspring.adaptive_fs_* parameters");
    }
    if (ec.ring_slots > 1 && optim.round2.history_len > 0) {
      throw std::invalid_argument(
          "optim.ekspring.ring_slots > 1 cannot be combined with optim.round2.history_len > 0");
    }
  }
  {
    const auto& rc = optim.res;
    if (rc.rnc_order != 1 && rc.rnc_order != 2) {
      throw std::invalid_argument("optim.res.k (rnc_order) must be 1 or 2");
    }
    if (rc.subsample_size < 1) {
      throw std::invalid_argument("optim.res.r (subsample_size) must be >= 1");
    }
    if (rc.ring_slots < 1 || rc.ring_slots > 64) {
      throw std::invalid_argument("optim.res.h (ring_slots) must be in [1, 64]");
    }
    if (!std::isfinite(rc.alpha.alpha) || rc.alpha.alpha <= 0.0 || rc.alpha.alpha > 1.0) {
      throw std::invalid_argument("optim.res.alpha must be finite and in (0, 1]");
    }
    if (!std::isfinite(rc.damping.damping) || rc.damping.damping <= 0.0) {
      throw std::invalid_argument("optim.res.damping must be finite and > 0");
    }
    if (!std::isfinite(rc.damping.damping_min) || rc.damping.damping_min < 0.0) {
      throw std::invalid_argument("optim.res.min_damping must be finite and >= 0");
    }
    if (!std::isfinite(rc.damping.damping_decay) || rc.damping.damping_decay < 0.0) {
      throw std::invalid_argument("optim.res.damping_decay must be finite and >= 0");
    }
    if (!std::isfinite(rc.damping.damping_delay) || rc.damping.damping_delay <= 0.0) {
      throw std::invalid_argument("optim.res.damping_delay must be finite and > 0");
    }
    if (rc.cov_update_every < 1) {
      throw std::invalid_argument("optim.res.cov_update_every must be >= 1");
    }
    if (rc.eig_update_every < 0) {
      throw std::invalid_argument("optim.res.eig_update_every must be >= 0 (0 = auto)");
    }
    if (rc.cov_warmup_steps < 0) {
      throw std::invalid_argument("optim.res.cov_warmup_steps must be >= 0");
    }
    if (!std::isfinite(rc.cov_ema_decay) || rc.cov_ema_decay <= 0.0 || rc.cov_ema_decay > 1.0) {
      throw std::invalid_argument("optim.res.cov_ema_decay must be in (0, 1]");
    }
    if (!std::isfinite(rc.ekfac_ema_decay) || rc.ekfac_ema_decay <= 0.0 || rc.ekfac_ema_decay > 1.0) {
      throw std::invalid_argument("optim.res.ekfac_ema_decay must be in (0, 1]");
    }
    if (!std::isfinite(rc.centered_shrink_tau) || rc.centered_shrink_tau < 0.0 ||
        rc.centered_shrink_tau > 1.0) {
      throw std::invalid_argument("optim.res.centered_shrink_tau must be finite and in [0.0, 1.0]");
    }
    if (!std::isfinite(rc.oos_fs_scale) || rc.oos_fs_scale <= 0.0) {
      throw std::invalid_argument("optim.res.oos_fs_scale must be finite and > 0");
    }
    if (!std::isfinite(rc.geodesic_max_ratio) || rc.geodesic_max_ratio < 0.0) {
      throw std::invalid_argument("optim.res.geodesic_max_ratio must be finite and >= 0");
    }
    if (rc.geodesic_warmup_steps < 0) {
      throw std::invalid_argument("optim.res.geodesic_warmup_steps must be >= 0");
    }
    if (!std::isfinite(rc.geodesic_min_fs_norm) || rc.geodesic_min_fs_norm < 0.0) {
      throw std::invalid_argument("optim.res.geodesic_min_fs_norm must be finite and >= 0");
    }
    if (!std::isfinite(rc.geodesic_clip_mad) || rc.geodesic_clip_mad < 0.0) {
      throw std::invalid_argument("optim.res.geodesic_clip_mad must be finite and >= 0");
    }
    if (!std::isfinite(rc.geodesic_damping) || rc.geodesic_damping < 0.0) {
      throw std::invalid_argument("optim.res.geodesic_damping must be finite and >= 0");
    }
    if (!std::isfinite(rc.adaptive_fs_nc_min) || rc.adaptive_fs_nc_min <= 0.0 ||
        !std::isfinite(rc.adaptive_fs_nc_max) || rc.adaptive_fs_nc_max < rc.adaptive_fs_nc_min) {
      throw std::invalid_argument(
          "optim.res.adaptive_fs_nc_{min,max} must be finite with 0 < min <= max");
    }
    if (!std::isfinite(rc.adaptive_fs_target_defect) || rc.adaptive_fs_target_defect <= 0.0 ||
        !std::isfinite(rc.adaptive_fs_min_ess) || rc.adaptive_fs_min_ess < 0.0 ||
        rc.adaptive_fs_min_ess > 1.0 || !std::isfinite(rc.adaptive_fs_grow) ||
        rc.adaptive_fs_grow < 1.0 || !std::isfinite(rc.adaptive_fs_shrink) ||
        rc.adaptive_fs_shrink <= 0.0 || rc.adaptive_fs_shrink > 1.0) {
      throw std::invalid_argument("Invalid optim.res.adaptive_fs_* parameters");
    }
    if (!std::isfinite(rc.ring_decay) || rc.ring_decay <= 0.0 || rc.ring_decay > 1.0) {
      throw std::invalid_argument("optim.res.ring_decay must be in (0, 1]");
    }
    if (!std::isfinite(rc.ring_geodesic_sigma_fs) || rc.ring_geodesic_sigma_fs < 0.0) {
      throw std::invalid_argument("optim.res.ring_geodesic_sigma_fs must be finite and >= 0");
    }
    if (!std::isfinite(rc.ring_reset_fs_norm) || rc.ring_reset_fs_norm < 0.0) {
      throw std::invalid_argument("optim.res.ring_reset_fs_norm must be finite and >= 0");
    }
    if (!std::isfinite(rc.ring_vram_budget_gib) || rc.ring_vram_budget_gib < 0.0) {
      throw std::invalid_argument("optim.res.ring_vram_budget_gib must be finite and >= 0");
    }
    if (!std::isfinite(rc.envelope_pi_damping_mult) || rc.envelope_pi_damping_mult <= 0.0) {
      throw std::invalid_argument("optim.res.envelope_pi_damping_mult must be finite and > 0");
    }
    if (!std::isfinite(rc.envelope_sigma_damping_mult) || rc.envelope_sigma_damping_mult <= 0.0) {
      throw std::invalid_argument("optim.res.envelope_sigma_damping_mult must be finite and > 0");
    }
    if (!std::isfinite(rc.det_weights_damping_mult) || rc.det_weights_damping_mult <= 0.0) {
      throw std::invalid_argument("optim.res.det_weights_damping_mult must be finite and > 0");
    }
    if (!std::isfinite(rc.lowrank_v_damping_mult) || rc.lowrank_v_damping_mult <= 0.0) {
      throw std::invalid_argument("optim.res.lowrank_v_damping_mult must be finite and > 0");
    }
    if (!std::isfinite(rc.det_weights_wd) || rc.det_weights_wd < 0.0) {
      throw std::invalid_argument("optim.res.det_weights_wd must be finite and >= 0");
    }
    if (optim.optimizer == "res" && rc.ring_slots > 1 && optim.round2.history_len > 0) {
      throw std::invalid_argument(
          "optim.res.h (ring_slots) > 1 cannot be combined with optim.round2.history_len > 0");
    }
  }
  {
    const auto& rb = optim.robust;
    if (!std::isfinite(rb.ps_clip_c_o) || rb.ps_clip_c_o < 0.0 ||
        !std::isfinite(rb.ps_clip_c_e) || rb.ps_clip_c_e < 0.0) {
      throw std::invalid_argument("optim.robust.ps_clip_{c_o,c_e} must be finite and >= 0");
    }
    if (!std::isfinite(rb.ps_clip_ess_min) || rb.ps_clip_ess_min <= 0.0 || rb.ps_clip_ess_min > 1.0) {
      throw std::invalid_argument("optim.robust.ps_clip_ess_min must be in (0, 1]");
    }
    if (rb.ms_sr_k < 1 || rb.ms_sr_k > 16) {
      throw std::invalid_argument("optim.robust.ms_sr_k must be in [1, 16]");
    }
    if (!std::isfinite(rb.ms_sr_lambda_min) || rb.ms_sr_lambda_min <= 0.0) {
      throw std::invalid_argument("optim.robust.ms_sr_lambda_min must be finite and > 0");
    }
    if (!std::isfinite(rb.prime_c0) || rb.prime_c0 <= 0.0) {
      throw std::invalid_argument("optim.robust.prime_c0 must be finite and > 0");
    }
    if (!std::isfinite(rb.prime_mu_max) || rb.prime_mu_max < 0.0 || rb.prime_mu_max >= 1.0) {
      throw std::invalid_argument("optim.robust.prime_mu_max must be in [0, 1)");
    }
    if (!std::isfinite(rb.prime_beta) || rb.prime_beta <= 0.0 || rb.prime_beta > 1.0) {
      throw std::invalid_argument("optim.robust.prime_beta must be in (0, 1]");
    }
    if (!std::isfinite(rb.prime_restart_cos) || rb.prime_restart_cos < -1.0 ||
        rb.prime_restart_cos > 1.0) {
      throw std::invalid_argument("optim.robust.prime_restart_cos must be finite and in [-1, 1]");
    }
    if (!std::isfinite(rb.prime_restart_factor) || rb.prime_restart_factor < 0.0 ||
        rb.prime_restart_factor > 1.0) {
      throw std::invalid_argument("optim.robust.prime_restart_factor must be in [0, 1]");
    }
    if (!std::isfinite(rb.fs_sgld_sigma0) || rb.fs_sgld_sigma0 < 0.0 ||
        !std::isfinite(rb.fs_sgld_max_radius) || rb.fs_sgld_max_radius < 0.0) {
      throw std::invalid_argument("optim.robust.fs_sgld_{sigma0,max_radius} must be finite and >= 0");
    }
    if (!std::isfinite(rb.fs_sgld_polish_frac) || rb.fs_sgld_polish_frac < 0.0 ||
        rb.fs_sgld_polish_frac > 1.0) {
      throw std::invalid_argument("optim.robust.fs_sgld_polish_frac must be in [0, 1]");
    }
    if (rb.sgdr_cycles < 0 || rb.sgdr_cycles > 64 || !std::isfinite(rb.sgdr_cycle_mult) ||
        rb.sgdr_cycle_mult < 1.0 || rb.sgdr_cycle_mult > 10.0) {
      throw std::invalid_argument(
          "optim.robust.sgdr_cycles must be in [0, 64] and sgdr_cycle_mult in [1.0, 10.0]");
    }
    if (!std::isfinite(rb.sgdr_lr_min_ratio) || rb.sgdr_lr_min_ratio < 0.0 ||
        rb.sgdr_lr_min_ratio > 1.0) {
      throw std::invalid_argument("optim.robust.sgdr_lr_min_ratio must be in [0, 1]");
    }
    if (!std::isfinite(rb.sgdr_ema_alpha) || rb.sgdr_ema_alpha <= 0.0 || rb.sgdr_ema_alpha > 1.0) {
      throw std::invalid_argument("optim.robust.sgdr_ema_alpha must be in (0, 1]");
    }
    if (rb.sgdr_eval_warmup < 1) {
      throw std::invalid_argument("optim.robust.sgdr_eval_warmup must be >= 1");
    }
    if (rb.any_enabled() && optim.optimizer != "spring" && optim.optimizer != "ekspring" &&
        optim.optimizer != "res" &&
        optim.optimizer != "proximal_ekspring" && optim.optimizer != "lifecycle_ekspring") {
      throw std::invalid_argument(
          "optim.robust.* is only supported with optim.optimizer in {'spring', 'ekspring', 'res', 'proximal_ekspring', 'lifecycle_ekspring'}");
    }
    if (use_complex && (rb.ms_sr || rb.prime_momentum || rb.fs_sgld || rb.sgdr_cycles >= 2)) {
      throw std::invalid_argument(
          "Complex wavefunctions currently support optim.robust.ps_clip only (ms_sr/prime_momentum/fs_sgld/sgdr require real wavefunctions)");
    }
  }

  // Core-hole projector validation (`optim.core_hole`):
  if (optim.core_hole.enabled) {
    const auto& ch = optim.core_hole;
    if (system.states > 0) {
      throw std::invalid_argument("optim.core_hole requires single-state mode (system.states == 0)");
    }
    if (use_spinor_cfg) {
      throw std::invalid_argument("optim.core_hole is incompatible with two-component spinor wavefunctions");
    }
    if (optim.basis_anchor.enabled || optim.maxmin_anchor.enabled) {
      throw std::invalid_argument(
          "optim.core_hole is incompatible with optim.basis_anchor / optim.maxmin_anchor");
    }
    if (optim.objective != "vmc") {
      throw std::invalid_argument("optim.core_hole only supports optim.objective == 'vmc'");
    }
    if (system.pbc_lattice.enabled || system.ndim != 3) {
      throw std::invalid_argument("optim.core_hole requires 3D open-boundary molecules");
    }
    if (!system.ecp.empty() || system.gen_ecp.enabled || system.pseudo_hamiltonian.enabled) {
      throw std::invalid_argument("optim.core_hole requires all-electron atoms (no pseudopotentials)");
    }
    if (ch.spin != 0 && ch.spin != 1) {
      throw std::invalid_argument("optim.core_hole.spin must be 0 or 1");
    }
    if (ch.num_electrons < 1) {
      throw std::invalid_argument("optim.core_hole.num_electrons must be >= 1");
    }
    if (ch.sample_electrons != 0 && ch.sample_electrons != 1) {
      throw std::invalid_argument("optim.core_hole.sample_electrons must be 0 or 1");
    }
    if (!std::isfinite(ch.ht_eps) || ch.ht_eps < 0.0 || ch.ht_eps > 1.0) {
      throw std::invalid_argument("optim.core_hole.ht_eps must be in [0, 1]");
    }
    if (!std::isfinite(ch.lam) || ch.lam < 0.0 ||
        !std::isfinite(ch.lam_init) || ch.lam_init < 0.0 || ch.ramp_steps < 0) {
      throw std::invalid_argument("optim.core_hole.lam, lam_init, and ramp_steps must be finite and non-negative");
    }
    if (ch.estimator != "quadrature" && ch.estimator != "importance" && ch.estimator != "stratified") {
      throw std::invalid_argument("Unknown optim.core_hole.estimator: " + ch.estimator);
    }
    if (ch.estimator == "importance") {
      if (ch.num_samples < 1) {
        throw std::invalid_argument("optim.core_hole.num_samples must be >= 1");
      }
      if (ch.antithetic && (ch.num_samples % 2 != 0)) {
        throw std::invalid_argument("optim.core_hole antithetic importance sampling requires even num_samples");
      }
    } else {
      if (ch.num_radial < 1) {
        throw std::invalid_argument("optim.core_hole.num_radial must be >= 1");
      }
      if (ch.num_angular != 6 && ch.num_angular != 12) {
        throw std::invalid_argument("optim.core_hole.num_angular must be 6 or 12");
      }
      if (ch.estimator == "quadrature" && (!std::isfinite(ch.quadrature_scale) || ch.quadrature_scale <= 0.0)) {
        throw std::invalid_argument("optim.core_hole.quadrature_scale must be > 0");
      }
    }
    if (ch.chi_source != "delta_scf" && ch.chi_source != "neutral_hf" && ch.chi_source != "file") {
      throw std::invalid_argument("Unknown optim.core_hole.chi_source: " + ch.chi_source);
    }
    if (!system.molecule.empty() &&
        (ch.atom < 0 || static_cast<std::size_t>(ch.atom) >= system.molecule.size())) {
      throw std::invalid_argument("optim.core_hole.atom index out of range for system.molecule");
    }
    if ((system.electrons[0] + system.electrons[1] > 0) &&
        system.electrons[static_cast<std::size_t>(ch.spin)] < 1) {
      throw std::invalid_argument("optim.core_hole: no electrons in the hole spin channel");
    }
  }

  // Landscape-deforming & distribution-escaping methods (`optim.landscape`):
  {
    const auto& lc = optim.landscape;
    if (!std::isfinite(lc.alpha_min) || lc.alpha_min <= 0.0 || lc.alpha_min > 2.0) {
      throw std::invalid_argument("optim.landscape.alpha_min must be in (0.0, 2.0]");
    }
    if (!std::isfinite(lc.alpha_init) || lc.alpha_init < lc.alpha_min || lc.alpha_init > 2.0) {
      throw std::invalid_argument("optim.landscape.alpha_init must be in [alpha_min, 2.0]");
    }
    if (!std::isfinite(lc.ess_target_start) || lc.ess_target_start <= 0.0 || lc.ess_target_start > 1.0 ||
        !std::isfinite(lc.ess_target_end) || lc.ess_target_end <= 0.0 || lc.ess_target_end > 1.0) {
      throw std::invalid_argument("optim.landscape.{ess_target_start,ess_target_end} must be in (0.0, 1.0]");
    }
    if (!std::isfinite(lc.alpha_anneal_frac) || lc.alpha_anneal_frac <= 0.0 || lc.alpha_anneal_frac > 1.0) {
      throw std::invalid_argument("optim.landscape.alpha_anneal_frac must be in (0.0, 1.0]");
    }
    if (!std::isfinite(lc.alpha_ctrl_gain) || lc.alpha_ctrl_gain < 0.0) {
      throw std::invalid_argument("optim.landscape.alpha_ctrl_gain must be >= 0");
    }
    if (!std::isfinite(lc.logw_clip) || lc.logw_clip < 0.0) {
      throw std::invalid_argument("optim.landscape.logw_clip must be >= 0");
    }
    if (!std::isfinite(lc.vee_scale_init) || lc.vee_scale_init < 0.0) {
      throw std::invalid_argument("optim.landscape.vee_scale_init must be finite and >= 0");
    }
    if (!std::isfinite(lc.vee_soft_eps_init) || lc.vee_soft_eps_init < 0.0) {
      throw std::invalid_argument("optim.landscape.vee_soft_eps_init must be finite and >= 0");
    }
    if (!std::isfinite(lc.homotopy_frac) || lc.homotopy_frac < 0.0 || lc.homotopy_frac > 1.0) {
      throw std::invalid_argument("optim.landscape.homotopy_frac must be in [0.0, 1.0]");
    }
    if (lc.off_policy_steps < 1 || lc.off_policy_steps > 16) {
      throw std::invalid_argument("optim.landscape.off_policy_steps must be in [1, 16]");
    }
    if (!std::isfinite(lc.off_policy_ess_min) || lc.off_policy_ess_min < 0.0 || lc.off_policy_ess_min > 1.0) {
      throw std::invalid_argument("optim.landscape.off_policy_ess_min must be in [0.0, 1.0]");
    }
    if (!std::isfinite(lc.off_policy_kl_max) || lc.off_policy_kl_max < 0.0) {
      throw std::invalid_argument("optim.landscape.off_policy_kl_max must be >= 0");
    }
    if (!std::isfinite(lc.off_policy_logr_clip) || lc.off_policy_logr_clip < 0.0) {
      throw std::invalid_argument("optim.landscape.off_policy_logr_clip must be >= 0");
    }
    if (!std::isfinite(lc.off_policy_se_mult) || lc.off_policy_se_mult < 0.0) {
      throw std::invalid_argument("optim.landscape.off_policy_se_mult must be >= 0");
    }
    if (!std::isfinite(lc.adaptive_rejuv_fs_thresh) || lc.adaptive_rejuv_fs_thresh < 0.0 ||
        lc.adaptive_rejuv_extra_steps < 0) {
      throw std::invalid_argument(
          "optim.landscape.{adaptive_rejuv_fs_thresh,adaptive_rejuv_extra_steps} must be >= 0");
    }
    if (lc.ema_eval_every < 0) {
      throw std::invalid_argument("optim.landscape.ema_eval_every must be >= 0");
    }
    if (lc.any_active() &&
        (use_spinor || use_complex || system.states >= 2 || optim.objective != "vmc" ||
         optim.basis_anchor.enabled || optim.maxmin_anchor.enabled)) {
      throw std::invalid_argument(
          "optim.landscape.* requires real single-state VMC (states <= 1, no spinor/complex/anchor)");
    }
  }

  // Round-2 breakthroughs (`optim.round2`):
  // Always validate trigger fields outside `any_enabled()` so negative/NaN standalone inputs cannot bypass validation.
  {
    const auto& r2 = optim.round2;
    if (r2.history_len < 0 || r2.history_len > 16) {
      throw std::invalid_argument("optim.round2.history_len must be in [0, 16]");
    }
    if (!std::isfinite(r2.gauge_weight) || r2.gauge_weight < 0.0) {
      throw std::invalid_argument("optim.round2.gauge_weight must be finite and >= 0");
    }
    if (r2.pt_rungs < 0 || r2.pt_rungs > 16) {
      throw std::invalid_argument("optim.round2.pt_rungs must be in [0, 16]");
    }
  }
  if (optim.round2.any_enabled()) {
    const auto& r2 = optim.round2;
    if (!std::isfinite(r2.history_gamma) || r2.history_gamma <= 0.0 || r2.history_gamma > 1.0) {
      throw std::invalid_argument("optim.round2.history_gamma must be in (0, 1]");
    }
    if (!std::isfinite(r2.history_sigma_fs) || r2.history_sigma_fs <= 0.0) {
      throw std::invalid_argument("optim.round2.history_sigma_fs must be finite and > 0");
    }
    if (r2.pt_rungs >= 2) {
      if (optim.objective != "vmc" || optim.basis_anchor.enabled || optim.maxmin_anchor.enabled) {
        throw std::invalid_argument(
            "optim.round2.pt_rungs >= 2 requires optim.objective == 'vmc' without anchors");
      }
      if ((batch_size % static_cast<std::size_t>(r2.pt_rungs)) != 0) {
        throw std::invalid_argument("batch_size must be divisible by optim.round2.pt_rungs");
      }
      if (optim.landscape.tempered_mcmc) {
        throw std::invalid_argument(
            "optim.round2.pt_rungs >= 2 cannot be combined with optim.landscape.tempered_mcmc=true");
      }
      if (!std::isfinite(r2.pt_gamma_min) || r2.pt_gamma_min <= 0.0 || r2.pt_gamma_min >= 1.0) {
        throw std::invalid_argument("optim.round2.pt_gamma_min must be in (0, 1)");
      }
      if (!std::isfinite(r2.pt_gamma_init) || r2.pt_gamma_init < r2.pt_gamma_min ||
          r2.pt_gamma_init > 0.995) {
        throw std::invalid_argument("optim.round2.pt_gamma_init must be in [pt_gamma_min, 0.995]");
      }
      if (!std::isfinite(r2.pt_target_swap) || r2.pt_target_swap <= 0.0 ||
          r2.pt_target_swap >= 1.0) {
        throw std::invalid_argument("optim.round2.pt_target_swap must be in (0, 1)");
      }
      if (!std::isfinite(r2.pt_ctrl_gain) || r2.pt_ctrl_gain < 0.0) {
        throw std::invalid_argument("optim.round2.pt_ctrl_gain must be finite and >= 0");
      }
      if (!std::isfinite(r2.pt_anneal_frac) || r2.pt_anneal_frac <= 0.0 ||
          r2.pt_anneal_frac > 1.0) {
        throw std::invalid_argument("optim.round2.pt_anneal_frac must be in (0, 1]");
      }
      if (!std::isfinite(r2.pt_logw_clip) || r2.pt_logw_clip < 0.0) {
        throw std::invalid_argument("optim.round2.pt_logw_clip must be finite and >= 0");
      }
    }
    if (!std::isfinite(r2.damping_min) || !std::isfinite(r2.damping_max) ||
        r2.damping_min <= 0.0 || r2.damping_min > r2.damping_max) {
      throw std::invalid_argument("optim.round2.damping_{min,max} must satisfy 0 < min <= max");
    }
    if (!std::isfinite(r2.nc_min) || !std::isfinite(r2.nc_max) || r2.nc_min <= 0.0 ||
        r2.nc_min > r2.nc_max) {
      throw std::invalid_argument("optim.round2.nc_{min,max} must satisfy 0 < min <= max");
    }
    if (!std::isfinite(r2.snr_c_lo) || !std::isfinite(r2.snr_c_hi) ||
        r2.snr_c_lo >= r2.snr_c_hi || r2.snr_c_lo < -1.0 || r2.snr_c_hi > 1.0) {
      throw std::invalid_argument("optim.round2.snr_c_{lo,hi} must satisfy -1 <= lo < hi <= 1");
    }
    if (!std::isfinite(r2.snr_oos_cap) || r2.snr_oos_cap <= 0.0) {
      throw std::invalid_argument("optim.round2.snr_oos_cap must be finite and > 0");
    }
    if (!std::isfinite(r2.snr_polish_frac) || r2.snr_polish_frac < 0.0 ||
        r2.snr_polish_frac > 1.0) {
      throw std::invalid_argument("optim.round2.snr_polish_frac must be in [0, 1]");
    }
    if (r2.snr_warmup_steps < 1) {
      throw std::invalid_argument("optim.round2.snr_warmup_steps must be >= 1");
    }
    const bool is_ek_opt = (optim.optimizer == "ekspring" ||
                            optim.optimizer == "res" ||
                            optim.optimizer == "proximal_ekspring" ||
                            optim.optimizer == "adam_ekspring" ||
                            optim.optimizer == "lifecycle_ekspring");
    if ((r2.history_active() || r2.snr_trust_region) && !is_ek_opt) {
      throw std::invalid_argument(
          "optim.round2.{history_len,gauge_weight,snr_trust_region} require optim.optimizer in "
          "{ekspring, res, proximal_ekspring, adam_ekspring, lifecycle_ekspring}");
    }
    if (r2.two_way_damping && !is_ek_opt && optim.optimizer != "spring") {
      throw std::invalid_argument(
          "optim.round2.two_way_damping requires optim.optimizer in "
          "{spring, ekspring, res, proximal_ekspring, adam_ekspring, lifecycle_ekspring}");
    }
    if ((r2.history_active() || r2.pt_active() || r2.two_way_damping || r2.snr_trust_region) &&
        (use_spinor || use_complex || system.states >= 2)) {
      throw std::invalid_argument(
          "optim.round2.* requires real single-state scalar wavefunctions");
    }
  }

  // Full-Lifecycle Auto-Phase EK-SPRING (`optim.lifecycle.*` or `optimizer == "lifecycle_ekspring"`):
  if (optim.lifecycle.enabled || optim.optimizer == "lifecycle_ekspring") {
    const auto& lf = optim.lifecycle;
    if (optim.optimizer != "ekspring" && optim.optimizer != "res" &&
        optim.optimizer != "proximal_ekspring" &&
        optim.optimizer != "lifecycle_ekspring") {
      throw std::invalid_argument(
          "optim.lifecycle.enabled=true requires optim.optimizer in "
          "{ekspring, res, proximal_ekspring, lifecycle_ekspring}");
    }
    if (optim.objective != "vmc" || use_spinor || use_complex ||
        system.states >= 2 || optim.basis_anchor.enabled || optim.maxmin_anchor.enabled) {
      throw std::invalid_argument(
          "optim.lifecycle / lifecycle_ekspring requires real single-state scalar VMC "
          "(states <= 1, no spinor/complex/anchor)");
    }
    if (optim.round2.pt_active()) {
      throw std::invalid_argument(
          "optim.lifecycle / lifecycle_ekspring cannot be combined with optim.round2.pt_rungs >= 2");
    }
    if (optim.second_order.any_enabled()) {
      throw std::invalid_argument(
          "optim.lifecycle / lifecycle_ekspring cannot be combined with optim.second_order.{cs_tr,slm}");
    }
    if (optim.landscape.tempered_mcmc || optim.landscape.homotopy ||
        optim.landscape.off_policy_steps > 1) {
      throw std::invalid_argument(
          "optim.lifecycle / lifecycle_ekspring manages homotopy and tempering automatically "
          "and cannot be combined with manual optim.landscape.{tempered_mcmc,homotopy,off_policy_steps>1}");
    }
    if (optim.robust.sgdr_cycles >= 2 || optim.robust.fs_sgld) {
      throw std::invalid_argument(
          "optim.lifecycle / lifecycle_ekspring cannot be combined with optim.robust.{sgdr_cycles>=2,fs_sgld}");
    }
    if (lf.probe_steps < 1) {
      throw std::invalid_argument("optim.lifecycle.probe_steps must be >= 1");
    }
    if (!std::isfinite(lf.steady_vpe_thresh) || lf.steady_vpe_thresh <= 0.0 ||
        !std::isfinite(lf.steady_fs_thresh) || lf.steady_fs_thresh <= 0.0 ||
        !std::isfinite(lf.probe_steady_fs_thresh) || lf.probe_steady_fs_thresh <= 0.0 ||
        !std::isfinite(lf.descent_rel_vpe_thresh) || lf.descent_rel_vpe_thresh <= 0.0 ||
        !std::isfinite(lf.descent_rel_vpe_ratio) || lf.descent_rel_vpe_ratio <= 0.0 ||
        !std::isfinite(lf.steady_vpe_ratio_min) || lf.steady_vpe_ratio_min < 0.0 ||
        lf.steady_vpe_ratio_min > 2.0 ||
        !std::isfinite(lf.steady_cos_max) || lf.steady_cos_max <= 0.0) {
      throw std::invalid_argument("optim.lifecycle threshold parameters must be finite and valid");
    }
    if (lf.homotopy_min_electrons < 1 || !std::isfinite(lf.homotopy_max_vpe) ||
        lf.homotopy_max_vpe <= 0.0 || !std::isfinite(lf.homotopy_vee_scale_init) ||
        lf.homotopy_vee_scale_init < 0.0) {
      throw std::invalid_argument("optim.lifecycle homotopy parameters invalid");
    }
    if (!std::isfinite(lf.escape_frac) || lf.escape_frac < 0.0 || lf.escape_frac > 1.0 ||
        lf.escape_min_steps < 1 || lf.escape_max_steps < lf.escape_min_steps) {
      throw std::invalid_argument("optim.lifecycle escape schedule parameters invalid");
    }
    if (lf.min_descent_steps < 0 || lf.max_descent_dwell_steps < lf.min_descent_steps ||
        lf.steady_confirm_steps < 1 || lf.steady_min_remaining_steps < 0 ||
        lf.min_steady_steps < 0 || lf.max_steady_dwell_steps < lf.min_steady_steps ||
        lf.downshift_grace_steps < 0 || lf.downshift_confirm_steps < 1) {
      throw std::invalid_argument("optim.lifecycle phase step counts invalid");
    }
    if (!std::isfinite(lf.descent_damping_min) || !std::isfinite(lf.descent_damping_max) ||
        lf.descent_damping_min <= 0.0 || lf.descent_damping_min > lf.descent_damping_max ||
        !std::isfinite(lf.steady_damping_min) || !std::isfinite(lf.steady_damping_max) ||
        lf.steady_damping_min <= 0.0 || lf.steady_damping_min > lf.steady_damping_max) {
      throw std::invalid_argument("optim.lifecycle damping_{min,max} must satisfy 0 < min <= max");
    }
    if (!std::isfinite(lf.descent_nc_min) || !std::isfinite(lf.descent_nc_max) ||
        lf.descent_nc_min <= 0.0 || lf.descent_nc_min > lf.descent_nc_max ||
        !std::isfinite(lf.steady_nc_min) || !std::isfinite(lf.steady_nc_max) ||
        lf.steady_nc_min <= 0.0 || lf.steady_nc_min > lf.steady_nc_max) {
      throw std::invalid_argument("optim.lifecycle nc_{min,max} must satisfy 0 < min <= max");
    }
    if (lf.history_len < 0 || lf.history_len > 16 ||
        !std::isfinite(lf.history_vram_budget_gib) || lf.history_vram_budget_gib <= 0.0 ||
        !std::isfinite(lf.history_gamma) || lf.history_gamma <= 0.0 || lf.history_gamma > 1.0 ||
        !std::isfinite(lf.history_sigma_fs) || lf.history_sigma_fs <= 0.0 ||
        !std::isfinite(lf.history_gauge_weight) || lf.history_gauge_weight < 0.0 ||
        !std::isfinite(lf.history_alpha_target) || lf.history_alpha_target <= 0.0 ||
        lf.history_alpha_target >= 1.0 || lf.alpha_ramp_steps < 0) {
      throw std::invalid_argument("optim.lifecycle history parameters invalid");
    }
    if (!std::isfinite(lf.downshift_vpe_mult) || lf.downshift_vpe_mult <= 1.0 ||
        !std::isfinite(lf.downshift_fs_mult) || lf.downshift_fs_mult <= 1.0 ||
        !std::isfinite(lf.plateau_downshift_vpe_mult) || lf.plateau_downshift_vpe_mult <= 1.0) {
      throw std::invalid_argument("optim.lifecycle downshift multipliers must be > 1.0");
    }
    if (lf.plateau_window < 2 || !std::isfinite(lf.plateau_z) || lf.plateau_z < 0.0 ||
        lf.max_plateau_bursts < 0 || !std::isfinite(lf.plateau_burst_frac) ||
        lf.plateau_burst_frac < 0.0 || lf.plateau_burst_frac > 1.0 ||
        lf.plateau_burst_min_steps < 1 ||
        lf.plateau_burst_max_steps < lf.plateau_burst_min_steps) {
      throw std::invalid_argument("optim.lifecycle plateau_break parameters invalid");
    }
    if (!std::isfinite(lf.temp_alpha_min) || lf.temp_alpha_min <= 0.0 || lf.temp_alpha_min > 2.0 ||
        !std::isfinite(lf.temp_alpha_init) || lf.temp_alpha_init < lf.temp_alpha_min ||
        lf.temp_alpha_init > 2.0 || !std::isfinite(lf.temp_ess_start) ||
        lf.temp_ess_start <= 0.0 || lf.temp_ess_start > 1.0 ||
        !std::isfinite(lf.temp_ess_end) || lf.temp_ess_end <= 0.0 || lf.temp_ess_end > 1.0 ||
        !std::isfinite(lf.temp_anneal_frac) || lf.temp_anneal_frac <= 0.0 ||
        lf.temp_anneal_frac > 1.0 || !std::isfinite(lf.temp_ctrl_gain) ||
        lf.temp_ctrl_gain < 0.0 || !std::isfinite(lf.temp_logw_clip) || lf.temp_logw_clip < 0.0) {
      throw std::invalid_argument("optim.lifecycle tempering parameters invalid");
    }
    if (!std::isfinite(lf.polish_frac) || lf.polish_frac < 0.0 || lf.polish_frac > 1.0 ||
        lf.polish_min_steps < 0 || !std::isfinite(lf.polish_hist_vpe_max) ||
        lf.polish_hist_vpe_max <= 0.0 || !std::isfinite(lf.polish_hist_fs_max) ||
        lf.polish_hist_fs_max <= 0.0 || !std::isfinite(lf.polish_lr_min_ratio) ||
        lf.polish_lr_min_ratio <= 0.0 || lf.polish_lr_min_ratio > 1.0) {
      throw std::invalid_argument("optim.lifecycle polish parameters invalid");
    }
    if (lf.ps_clip_min_electrons < 1 ||
        !std::isfinite(lf.ps_clip_c_o) || lf.ps_clip_c_o < 0.0 ||
        !std::isfinite(lf.ps_clip_c_e) || lf.ps_clip_c_e < 0.0) {
      throw std::invalid_argument("optim.lifecycle ps_clip parameters invalid");
    }
  }
}

// =============================================================================
// Lightweight Recursive-Descent JSON Parser & Dotted-Key Mapper
// =============================================================================

namespace {

struct JsonVal {
  enum Type { kNull, kBool, kNum, kStr, kArr, kObj } type = kNull;
  bool b = false;
  double num = 0.0;
  std::string str;
  std::vector<JsonVal> arr;
  std::map<std::string, JsonVal> obj;
};

class JsonParser {
 public:
  explicit JsonParser(const std::string& src) : s_(src) {}

  JsonVal parse() {
    skip_ws();
    JsonVal v = parse_value();
    skip_ws();
    if (pos_ != s_.size()) {
      throw std::invalid_argument("Unexpected trailing characters in JSON");
    }
    return v;
  }

 private:
  void skip_ws() {
    while (pos_ < s_.size() && std::isspace(static_cast<unsigned char>(s_[pos_]))) ++pos_;
  }

  char peek() const { return pos_ < s_.size() ? s_[pos_] : '\0'; }
  char get() { return pos_ < s_.size() ? s_[pos_++] : '\0'; }

  std::uint32_t parse_hex4() {
    if (pos_ + 4 > s_.size()) {
      throw std::invalid_argument("Truncated \\uXXXX escape in JSON string");
    }
    std::uint32_t code = 0;
    for (int i = 0; i < 4; ++i) {
      const char ch = s_[pos_++];
      code <<= 4U;
      if (ch >= '0' && ch <= '9') code |= static_cast<std::uint32_t>(ch - '0');
      else if (ch >= 'a' && ch <= 'f') code |= static_cast<std::uint32_t>(10 + (ch - 'a'));
      else if (ch >= 'A' && ch <= 'F') code |= static_cast<std::uint32_t>(10 + (ch - 'A'));
      else throw std::invalid_argument("Invalid hex digit in \\uXXXX JSON escape");
    }
    return code;
  }

  static void append_utf8(std::string& out, std::uint32_t cp) {
    if (cp <= 0x7FU) {
      out.push_back(static_cast<char>(cp));
    } else if (cp <= 0x7FFU) {
      out.push_back(static_cast<char>(0xC0U | (cp >> 6U)));
      out.push_back(static_cast<char>(0x80U | (cp & 0x3FU)));
    } else if (cp <= 0xFFFFU) {
      out.push_back(static_cast<char>(0xE0U | (cp >> 12U)));
      out.push_back(static_cast<char>(0x80U | ((cp >> 6U) & 0x3FU)));
      out.push_back(static_cast<char>(0x80U | (cp & 0x3FU)));
    } else if (cp <= 0x10FFFFU) {
      out.push_back(static_cast<char>(0xF0U | (cp >> 18U)));
      out.push_back(static_cast<char>(0x80U | ((cp >> 12U) & 0x3FU)));
      out.push_back(static_cast<char>(0x80U | ((cp >> 6U) & 0x3FU)));
      out.push_back(static_cast<char>(0x80U | (cp & 0x3FU)));
    } else {
      throw std::invalid_argument("Unicode codepoint out of range in JSON escape");
    }
  }

  JsonVal parse_value() {
    skip_ws();
    const char c = peek();
    if (c == '{') return parse_obj();
    if (c == '[') return parse_arr();
    if (c == '"') {
      JsonVal v;
      v.type = JsonVal::kStr;
      v.str = parse_string();
      return v;
    }
    if (c == 't' || c == 'f') return parse_bool();
    if (c == 'n') return parse_null();
    return parse_number();
  }

  std::string parse_string() {
    if (get() != '"') throw std::invalid_argument("Expected '\"' in JSON");
    std::string out;
    while (pos_ < s_.size()) {
      const char c = get();
      if (c == '"') return out;
      if (c == '\\') {
        if (pos_ >= s_.size()) throw std::invalid_argument("Unterminated escape in JSON string");
        const char esc = get();
        switch (esc) {
          case '"': out.push_back('"'); break;
          case '\\': out.push_back('\\'); break;
          case '/': out.push_back('/'); break;
          case 'b': out.push_back('\b'); break;
          case 'f': out.push_back('\f'); break;
          case 'n': out.push_back('\n'); break;
          case 'r': out.push_back('\r'); break;
          case 't': out.push_back('\t'); break;
          case 'u': {
            std::uint32_t cp = parse_hex4();
            if (cp >= 0xD800U && cp <= 0xDBFFU) {
              if (pos_ + 6 <= s_.size() && s_[pos_] == '\\' && s_[pos_ + 1] == 'u') {
                pos_ += 2;
                const std::uint32_t low = parse_hex4();
                if (low < 0xDC00U || low > 0xDFFFU) {
                  throw std::invalid_argument("Invalid UTF-16 low surrogate in JSON \\u escape");
                }
                cp = 0x10000U + (((cp - 0xD800U) << 10U) | (low - 0xDC00U));
              } else {
                throw std::invalid_argument("Unpaired UTF-16 high surrogate in JSON \\u escape");
              }
            } else if (cp >= 0xDC00U && cp <= 0xDFFFU) {
              throw std::invalid_argument("Unpaired UTF-16 low surrogate in JSON \\u escape");
            }
            append_utf8(out, cp);
            break;
          }
          default:
            throw std::invalid_argument(std::string("Invalid JSON string escape \\") + esc);
        }
      } else {
        out.push_back(c);
      }
    }
    throw std::invalid_argument("Unterminated string in JSON");
  }

  JsonVal parse_bool() {
    JsonVal v;
    v.type = JsonVal::kBool;
    if (s_.compare(pos_, 4, "true") == 0) {
      pos_ += 4;
      v.b = true;
      return v;
    }
    if (s_.compare(pos_, 5, "false") == 0) {
      pos_ += 5;
      v.b = false;
      return v;
    }
    throw std::invalid_argument("Invalid boolean token in JSON");
  }

  JsonVal parse_null() {
    if (s_.compare(pos_, 4, "null") == 0) {
      pos_ += 4;
      return JsonVal{};
    }
    throw std::invalid_argument("Invalid null token in JSON");
  }

  JsonVal parse_number() {
    const std::size_t start = pos_;
    if (peek() == '-' || peek() == '+') ++pos_;
    while (pos_ < s_.size() && (std::isdigit(static_cast<unsigned char>(s_[pos_])) ||
                                s_[pos_] == '.' || s_[pos_] == 'e' || s_[pos_] == 'E' ||
                                s_[pos_] == '+' || s_[pos_] == '-')) {
      ++pos_;
    }
    if (pos_ == start) throw std::invalid_argument("Expected number in JSON");
    JsonVal v;
    v.type = JsonVal::kNum;
    v.num = std::stod(s_.substr(start, pos_ - start));
    return v;
  }

  JsonVal parse_arr() {
    get();  // '['
    JsonVal v;
    v.type = JsonVal::kArr;
    skip_ws();
    if (peek() == ']') {
      get();
      return v;
    }
    while (true) {
      v.arr.push_back(parse_value());
      skip_ws();
      const char c = get();
      if (c == ']') break;
      if (c != ',') throw std::invalid_argument("Expected ',' or ']' in JSON array");
    }
    return v;
  }

  JsonVal parse_obj() {
    get();  // '{'
    JsonVal v;
    v.type = JsonVal::kObj;
    skip_ws();
    if (peek() == '}') {
      get();
      return v;
    }
    while (true) {
      skip_ws();
      const std::string k = parse_string();
      skip_ws();
      if (get() != ':') throw std::invalid_argument("Expected ':' after JSON key");
      v.obj[k] = parse_value();
      skip_ws();
      const char c = get();
      if (c == '}') break;
      if (c != ',') throw std::invalid_argument("Expected ',' or '}' in JSON object");
    }
    return v;
  }

  const std::string& s_;
  std::size_t pos_ = 0;
};

std::string json_escape(const std::string& s) {
  std::string out = "\"";
  for (unsigned char uc : s) {
    switch (uc) {
      case '"': out += "\\\""; break;
      case '\\': out += "\\\\"; break;
      case '\b': out += "\\b"; break;
      case '\f': out += "\\f"; break;
      case '\n': out += "\\n"; break;
      case '\r': out += "\\r"; break;
      case '\t': out += "\\t"; break;
      default:
        if (uc < 0x20U) {
          char hex_buf[8];
          std::snprintf(hex_buf, sizeof(hex_buf), "\\u%04x", static_cast<unsigned int>(uc));
          out += hex_buf;
        } else {
          out.push_back(static_cast<char>(uc));
        }
        break;
    }
  }
  out.push_back('"');
  return out;
}

DampingMode parse_damping_mode(const std::string& s) {
  if (s == "fixed") return DampingMode::Fixed;
  if (s == "decay") return DampingMode::Decay;
  if (s == "spectral") return DampingMode::Spectral;
  if (s == "variance") return DampingMode::Variance;
  if (s == "adaptive") return DampingMode::Adaptive;
  throw std::invalid_argument("Unknown damping_mode: " + s);
}

std::string damping_mode_str(DampingMode m) {
  switch (m) {
    case DampingMode::Fixed: return "fixed";
    case DampingMode::Decay: return "decay";
    case DampingMode::Spectral: return "spectral";
    case DampingMode::Variance: return "variance";
    case DampingMode::Adaptive: return "adaptive";
  }
  return "fixed";
}

GramMode parse_gram_mode(const std::string& s) {
  if (s == "auto") return GramMode::Auto;
  if (s == "dense") return GramMode::Dense;
  if (s == "sharded") return GramMode::Sharded;
  if (s == "streaming") return GramMode::Streaming;
  if (s == "nystrom") return GramMode::Nystrom;
  throw std::invalid_argument("Unknown gram_mode: " + s);
}

std::string gram_mode_str(GramMode m) {
  switch (m) {
    case GramMode::Auto: return "auto";
    case GramMode::Dense: return "dense";
    case GramMode::Sharded: return "sharded";
    case GramMode::Streaming: return "streaming";
    case GramMode::Nystrom: return "nystrom";
  }
  return "auto";
}

WeightDecayMode parse_wd_mode(const std::string& s) {
  if (s == "none") return WeightDecayMode::None;
  if (s == "decoupled") return WeightDecayMode::Decoupled;
  if (s == "nullspace") return WeightDecayMode::Nullspace;
  if (s == "nullspace_anchor") return WeightDecayMode::NullspaceAnchor;
  if (s == "nullspace_spherical") return WeightDecayMode::NullspaceSpherical;
  throw std::invalid_argument("Unknown weight_decay_mode: " + s);
}

std::string wd_mode_str(WeightDecayMode m) {
  switch (m) {
    case WeightDecayMode::None: return "none";
    case WeightDecayMode::Decoupled: return "decoupled";
    case WeightDecayMode::Nullspace: return "nullspace";
    case WeightDecayMode::NullspaceAnchor: return "nullspace_anchor";
    case WeightDecayMode::NullspaceSpherical: return "nullspace_spherical";
  }
  return "nullspace";
}

EkfacMode parse_ekfac_mode(const std::string& s) {
  if (s == "trace_matched") return EkfacMode::TraceMatched;
  if (s == "floor_kfac") return EkfacMode::FloorKfac;
  if (s == "raw") return EkfacMode::Raw;
  if (s == "centered_shrink" || s == "centered") return EkfacMode::CenteredShrink;
  throw std::invalid_argument("Unknown ekfac_mode: " + s);
}

std::string ekfac_mode_str(EkfacMode m) {
  switch (m) {
    case EkfacMode::TraceMatched: return "trace_matched";
    case EkfacMode::FloorKfac: return "floor_kfac";
    case EkfacMode::Raw: return "raw";
    case EkfacMode::CenteredShrink: return "centered_shrink";
  }
  return "trace_matched";
}

void apply_symmetry_subconfig_path(SymmetrySubConfig& sc,
                                   const std::string& field,
                                   const std::string& raw_val) {
  auto as_bool = [&]() { return raw_val == "true" || raw_val == "True" || raw_val == "1"; };
  auto as_int = [&]() { return std::stoi(raw_val); };
  auto as_dbl = [&]() { return std::stod(raw_val); };

  if (field == "enabled") sc.enabled = as_bool();
  else if (field == "weight") sc.weight = as_dbl();
  else if (field == "omega_symm_var") sc.omega_symm_var = as_dbl();
  else if (field == "equalize_residuals") sc.equalize_residuals = as_bool();
  else if (field == "clip_log_ratio") sc.clip_log_ratio = as_dbl();
  else if (field == "clip_symm_ratio") sc.clip_symm_ratio = as_dbl();
  else if (field == "rollback_threshold") sc.rollback_threshold = as_dbl();
  else if (field == "rollback_interval") sc.rollback_interval = as_int();
  else if (field == "group") sc.group = raw_val;
  else if (field == "irrep") sc.irrep = raw_val;
  else if (field == "spin_flip") sc.spin_flip = as_bool();
  else if (field == "spin_parity") sc.spin_parity = as_int();
  else if (field == "primary_axis") sc.primary_axis = raw_val;
  else if (field == "component") sc.component = as_int();
  else if (field == "include_inversion") sc.include_inversion = as_bool();
  else if (field == "use_c3_only") sc.use_c3_only = as_bool();
  else if (field == "random_so3_weight") sc.random_so3_weight = as_dbl();
  else if (field == "log_ratio_clip") sc.log_ratio_clip = as_dbl();
  else if (field == "axis") sc.axis = as_int();
  else if (field == "target") sc.target = as_dbl();
  else if (field == "angle") sc.angle = as_dbl();
  else if (field == "origin.0" || field == "origin_x") sc.origin[0] = as_dbl();
  else if (field == "origin.1" || field == "origin_y") sc.origin[1] = as_dbl();
  else if (field == "origin.2" || field == "origin_z") sc.origin[2] = as_dbl();
  else throw std::invalid_argument("Unknown SymmetrySubConfig key: " + field);
}

void write_symmetry_subconfig_json(std::ostringstream& o, const SymmetrySubConfig& sc) {
  o << "{\"enabled\": " << (sc.enabled ? "true" : "false")
    << ", \"weight\": " << sc.weight
    << ", \"omega_symm_var\": " << sc.omega_symm_var
    << ", \"equalize_residuals\": " << (sc.equalize_residuals ? "true" : "false")
    << ", \"clip_log_ratio\": " << sc.clip_log_ratio
    << ", \"clip_symm_ratio\": " << sc.clip_symm_ratio
    << ", \"rollback_threshold\": " << sc.rollback_threshold
    << ", \"rollback_interval\": " << sc.rollback_interval
    << ", \"group\": " << json_escape(sc.group)
    << ", \"irrep\": " << json_escape(sc.irrep)
    << ", \"spin_flip\": " << (sc.spin_flip ? "true" : "false")
    << ", \"spin_parity\": " << sc.spin_parity
    << ", \"primary_axis\": " << json_escape(sc.primary_axis)
    << ", \"component\": " << sc.component
    << ", \"include_inversion\": " << (sc.include_inversion ? "true" : "false")
    << ", \"use_c3_only\": " << (sc.use_c3_only ? "true" : "false")
    << ", \"random_so3_weight\": " << sc.random_so3_weight
    << ", \"log_ratio_clip\": " << sc.log_ratio_clip
    << ", \"axis\": " << sc.axis
    << ", \"target\": " << sc.target
    << ", \"angle\": " << sc.angle
    << ", \"origin\": [" << sc.origin[0] << ", " << sc.origin[1] << ", " << sc.origin[2] << "]}";
}

void apply_scalar_path(FermiNetConfig& cfg, const std::string& key, const std::string& raw_val) {
  auto as_bool = [&]() {
    return raw_val == "true" || raw_val == "True" || raw_val == "1";
  };
  auto as_int = [&]() { return std::stoi(raw_val); };
  auto as_i64 = [&]() { return static_cast<std::int64_t>(std::stoll(raw_val)); };
  auto as_u64 = [&]() { return static_cast<std::size_t>(std::stoull(raw_val)); };
  auto as_dbl = [&]() { return std::stod(raw_val); };
  auto as_dbl_vec = [&]() {
    std::vector<double> out;
    std::string cur;
    for (char ch : raw_val) {
      if (ch == '[' || ch == ']' || ch == '(' || ch == ')' || ch == ' ' || ch == '\t') continue;
      if (ch == ',') {
        if (!cur.empty()) {
          out.push_back(std::stod(cur));
          cur.clear();
        }
      } else {
        cur.push_back(ch);
      }
    }
    if (!cur.empty()) out.push_back(std::stod(cur));
    return out;
  };

  if (key == "batch_size") cfg.batch_size = as_u64();
  else if (key == "use_x64") cfg.use_x64 = as_bool();
  else if (key == "config_module") cfg.config_module = raw_val;
  // System:
  else if (key == "system.ndim") cfg.system.ndim = as_int();
  else if (key == "system.parity") cfg.system.parity = as_int();
  else if (key == "system.charge") cfg.system.charge = as_int();
  else if (key == "system.spin") cfg.system.spin = as_int();
  else if (key == "system.units") cfg.system.units = raw_val;
  else if (key == "system.states") cfg.system.states = as_int();
  else if (key == "system.ecp") cfg.system.ecp = raw_val;
  else if (key == "system.ecp_quadrature_id") cfg.system.ecp_quadrature_id = raw_val;
  else if (key == "system.relativistic.hamiltonian") cfg.system.relativistic.hamiltonian = raw_val;
  else if (key == "system.relativistic.speed_of_light") cfg.system.relativistic.speed_of_light = as_dbl();
  else if (key == "system.relativistic.zora_potential") cfg.system.relativistic.zora_potential = raw_val;
  else if (key == "system.relativistic.spin_orbit") cfg.system.relativistic.spin_orbit = as_bool();
  else if (key == "system.relativistic.nuclear_singularity") cfg.system.relativistic.nuclear_singularity = as_bool();
  else if (key == "system.relativistic.singularity_radius") cfg.system.relativistic.singularity_radius = as_dbl();
  else if (key == "system.relativistic.spin_representation") cfg.system.relativistic.spin_representation = raw_val;
  else if (key == "system.relativistic.spin_backbone_max_electrons") cfg.system.relativistic.spin_backbone_max_electrons = as_int();
  else if (key == "system.relativistic.so_adapted_orbitals") cfg.system.relativistic.so_adapted_orbitals = as_bool();
  else if (key == "system.relativistic.thomson_cusp") cfg.system.relativistic.thomson_cusp = as_bool();
  else if (key == "system.relativistic.marginal_spin_max_electrons") cfg.system.relativistic.marginal_spin_max_electrons = as_int();
  else if (key == "system.relativistic.so_screening") cfg.system.relativistic.so_screening = raw_val;
  else if (key == "system.relativistic.has_target_mj") cfg.system.relativistic.has_target_mj = as_bool();
  else if (key == "system.relativistic.target_mj") {
    if (raw_val == "none" || raw_val == "None" || raw_val == "null" || raw_val.empty()) {
      cfg.system.relativistic.has_target_mj = false;
      cfg.system.relativistic.target_mj = 0.0;
    } else {
      cfg.system.relativistic.has_target_mj = true;
      cfg.system.relativistic.target_mj = as_dbl();
    }
  }
  else if (key == "system.relativistic.mj_projection_order") cfg.system.relativistic.mj_projection_order = as_int();
  else if (key == "system.relativistic.so_ecp_quad_points") cfg.system.relativistic.so_ecp_quad_points = as_int();
  else if (key == "system.relativistic.so_ecp") cfg.system.relativistic.so_ecp = raw_val;
  else if (key == "system.relativistic.j0_projection") cfg.system.relativistic.j0_projection = raw_val;
  // MCMC & SMC:
  else if (key == "mcmc.burn_in") cfg.mcmc.burn_in = as_int();
  else if (key == "mcmc.restore_burn_in") cfg.mcmc.restore_burn_in = as_int();
  else if (key == "mcmc.steps") cfg.mcmc.steps = as_int();
  else if (key == "mcmc.init_width") cfg.mcmc.init_width = as_dbl();
  else if (key == "mcmc.move_width") cfg.mcmc.move_width = as_dbl();
  else if (key == "mcmc.adapt_frequency") cfg.mcmc.adapt_frequency = as_int();
  else if (key == "mcmc.blocks") cfg.mcmc.blocks = as_int();
  else if (key == "mcmc.scale_by_nuclear_distance") cfg.mcmc.scale_by_nuclear_distance = as_bool();
  else if (key == "mcmc.spin_sampling") cfg.mcmc.spin_sampling = as_bool();
  else if (key == "mcmc.spin_flips") cfg.mcmc.spin_flips = as_int();
  else if (key == "mcmc.kernel") cfg.mcmc.kernel = raw_val;
  else if (key == "mcmc.adapt_mode") cfg.mcmc.adapt_mode = raw_val;
  else if (key == "mcmc.target_acceptance") cfg.mcmc.target_acceptance = as_dbl();
  else if (key == "mcmc.scale_mode") cfg.mcmc.scale_mode = raw_val;
  else if (key == "mcmc.core_scale") cfg.mcmc.core_scale = as_dbl();
  else if (key == "mcmc.drift_damping") cfg.mcmc.drift_damping = raw_val;
  else if (key == "mcmc.max_drift_norm" || key == "mcmc.unr_max_global_drift_norm") cfg.mcmc.max_drift_norm = as_dbl();
  else if (key == "mcmc.momentum_persistence" || key == "mcmc.unr_momentum_persistence") cfg.mcmc.momentum_persistence = as_dbl();
  else if (key == "mcmc.metric_drift" || key == "mcmc.unr_metric_drift") {
    if (raw_val == "null" || raw_val == "None" || raw_val == "auto") cfg.mcmc.metric_drift.reset();
    else cfg.mcmc.metric_drift = as_bool();
  }
  else if (key == "mcmc.single_electron_steps") cfg.mcmc.single_electron_steps = as_int();
  else if (key == "mcmc.mtm_trials") cfg.mcmc.mtm_trials = as_int();
  else if (key == "smc.enabled") cfg.smc.enabled = as_bool();
  else if (key == "smc.ess_threshold") cfg.smc.ess_threshold = as_dbl();
  else if (key == "smc.resampling") cfg.smc.resampling = raw_val;
  else if (key == "smc.log_weight_clip") cfg.smc.log_weight_clip = as_dbl();
  else if (key == "smc.adaptive_steps") cfg.smc.adaptive_steps = as_bool();
  // Network:
  else if (key == "network.network_type") cfg.network.network_type = raw_val;
  else if (key == "network.complex") cfg.network.complex_output = as_bool();
  else if (key == "network.spinor") cfg.network.spinor = as_bool();
  else if (key == "network.determinants") cfg.network.determinants = as_int();
  else if (key == "network.full_det") cfg.network.full_det = as_bool();
  else if (key == "network.bias_orbitals") cfg.network.bias_orbitals = as_bool();
  else if (key == "network.rescale_inputs") {
    cfg.network.rescale_inputs = as_bool();
    cfg.network.lapnet.rescale_inputs = as_bool();
  }
  else if (key == "network.zora_features") cfg.network.zora_features = as_bool();
  else if (key == "network.make_feature_layer_fn") {
    cfg.network.make_feature_layer_fn = raw_val;
    if (raw_val == "ferminet.relativistic.make_zora_features") cfg.network.zora_features = true;
  }
  else if (key == "network.jastrow") cfg.network.jastrow = raw_val;
  else if (key == "network.envelope") cfg.network.envelope = raw_val;
  else if (key == "network.lapnet.num_layers") cfg.network.lapnet.num_layers = as_int();
  else if (key == "network.lapnet.num_heads") cfg.network.lapnet.num_heads = as_int();
  else if (key == "network.lapnet.heads_dim") cfg.network.lapnet.heads_dim = as_int();
  else if (key == "network.lapnet.num_local_updates") cfg.network.lapnet.num_local_updates = as_int();
  else if (key == "network.lapnet.use_layer_norm") cfg.network.lapnet.use_layer_norm = as_bool();
  else if (key == "network.lapnet.use_input_bias") cfg.network.lapnet.use_input_bias = as_bool();
  else if (key == "network.lapnet.use_backbone_bias") cfg.network.lapnet.use_backbone_bias = as_bool();
  else if (key == "network.lapnet.jastrow_alpha_init") cfg.network.lapnet.jastrow_alpha_init = as_dbl();
  else if (key == "network.lapnet.abs_isotropic") cfg.network.lapnet.abs_isotropic = as_bool();
  else if (key == "network.psiformer.num_layers") cfg.network.psiformer.num_layers = as_int();
  else if (key == "network.psiformer.num_heads") cfg.network.psiformer.num_heads = as_int();
  else if (key == "network.psiformer.heads_dim") cfg.network.psiformer.heads_dim = as_int();
  else if (key == "network.psiformer.mlp_hidden_dims") {
    cfg.network.psiformer.mlp_hidden_dims.clear();
    std::string cleaned;
    for (char c : raw_val) {
      if (c != '[' && c != ']' && c != '(' && c != ')') cleaned.push_back(c == ',' ? ' ' : c);
    }
    std::istringstream iss(cleaned);
    int v = 0;
    while (iss >> v) cfg.network.psiformer.mlp_hidden_dims.push_back(v);
  }
  else if (key == "network.psiformer.use_layer_norm") cfg.network.psiformer.use_layer_norm = as_bool();
  else if (key == "network.psiformer.norm_type") cfg.network.psiformer.norm_type = raw_val;
  else if (key == "network.psiformer.norm_position") cfg.network.psiformer.norm_position = raw_val;
  else if (key == "network.psiformer.final_norm") cfg.network.psiformer.final_norm = as_bool();
  else if (key == "network.psiformer.mlp_linear_out") cfg.network.psiformer.mlp_linear_out = as_bool();
  else if (key == "network.psiformer.residual_init_scale") cfg.network.psiformer.residual_init_scale = as_dbl();
  else if (key == "network.psiformer.spin_in_backbone") {
    if (raw_val == "auto" || raw_val == "none" || raw_val == "None" || raw_val == "null" || raw_val == "-1") {
      cfg.network.psiformer.spin_in_backbone = -1;
    } else {
      cfg.network.psiformer.spin_in_backbone = as_bool() ? 1 : 0;
    }
  }
  else if (key == "network.nodusformer.num_layers") cfg.network.nodusformer.num_layers = as_int();
  else if (key == "network.nodusformer.embed_dim") cfg.network.nodusformer.embed_dim = as_int();
  else if (key == "network.nodusformer.num_heads") cfg.network.nodusformer.num_heads = as_int();
  else if (key == "network.nodusformer.heads_dim") cfg.network.nodusformer.heads_dim = as_int();
  else if (key == "network.nodusformer.qk_dim") cfg.network.nodusformer.qk_dim = as_int();
  else if (key == "network.nodusformer.use_layer_norm") cfg.network.nodusformer.use_layer_norm = as_bool();
  else if (key == "network.nodusformer.lowrank_rank") cfg.network.nodusformer.lowrank_rank = as_int();
  else if (key == "network.nodusformer.use_neural_pair_jastrow") cfg.network.nodusformer.use_neural_pair_jastrow = as_bool();
  else if (key == "network.nodusformer.pair_jastrow_ctx_dim") cfg.network.nodusformer.pair_jastrow_ctx_dim = as_int();
  else if (key == "network.nodusformer.pair_jastrow_hidden_dim") cfg.network.nodusformer.pair_jastrow_hidden_dim = as_int();
  else if (key == "network.nodusformer.pair_jastrow_scale") cfg.network.nodusformer.pair_jastrow_scale = as_dbl();
  else if (key == "network.nodusformer.pair_jastrow_r0") cfg.network.nodusformer.pair_jastrow_r0 = as_dbl();
  else if (key == "network.nodusformer.pair_jastrow_cutoff") cfg.network.nodusformer.pair_jastrow_cutoff = as_dbl();
  else if (key == "network.nodusformer.attn_mode") {
    std::string mode = raw_val;
    std::transform(mode.begin(), mode.end(), mode.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    cfg.network.nodusformer.attn_mode = std::move(mode);
  }
  else if (key == "network.nodusformer.use_attn_out_proj") cfg.network.nodusformer.use_attn_out_proj = as_bool();
  else if (key == "network.nodusformer.use_det_weights") cfg.network.nodusformer.use_det_weights = as_bool();
  else if (key == "network.nodusformer.envelope_sigma_min") cfg.network.nodusformer.envelope_sigma_min = as_dbl();
  else if (key == "network.nodusformer.pair_rbf_profile") {
    std::string prof = raw_val;
    std::transform(prof.begin(), prof.end(), prof.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    cfg.network.nodusformer.pair_rbf_profile = std::move(prof);
  }
  else if (key == "network.nodusformer.use_l0_residual") cfg.network.nodusformer.use_l0_residual = as_bool();
  else if (key == "network.nodusformer.use_mb_jastrow") cfg.network.nodusformer.use_mb_jastrow = as_bool();
  else if (key == "network.nodusformer.mb_jastrow_hidden_dim") cfg.network.nodusformer.mb_jastrow_hidden_dim = as_int();
  else if (key == "network.nodusformer.use_en_jastrow") cfg.network.nodusformer.use_en_jastrow = as_bool();
  else if (key == "network.nodusformer.en_jastrow_init_cusp_frac") cfg.network.nodusformer.en_jastrow_init_cusp_frac = as_dbl();
  else if (key == "network.nodusformer.normalize_envelope_pi") cfg.network.nodusformer.normalize_envelope_pi = as_bool();
  else if (key == "network.nodusformer.normalize_lowrank_heads") cfg.network.nodusformer.normalize_lowrank_heads = as_bool();
  else if (key == "network.nodusformer.zora_envelope_init") cfg.network.nodusformer.zora_envelope_init = as_bool();
  else if (key == "network.nodusformer.lowrank_v_kfac_kronecker") cfg.network.nodusformer.lowrank_v_kfac_kronecker = as_bool();
  else if (key == "network.nodusformer.dense_steps" || key == "network.nodusformer.mlp_hidden_dims") {
    if (key == "network.nodusformer.dense_steps" && raw_val == "null") {
      cfg.network.nodusformer.dense_steps.reset();
      return;
    }
    std::vector<int> dst;
    std::string cur;
    for (char ch : raw_val) {
      if (ch == '[' || ch == ']' || ch == '(' || ch == ')' || ch == ' ') continue;
      if (ch == ',') {
        if (!cur.empty()) {
          dst.push_back(std::stoi(cur));
          cur.clear();
        }
      } else {
        cur.push_back(ch);
      }
    }
    if (!cur.empty()) dst.push_back(std::stoi(cur));
    if (key == "network.nodusformer.dense_steps") cfg.network.nodusformer.dense_steps = std::move(dst);
    else cfg.network.nodusformer.mlp_hidden_dims = std::move(dst);
  }
  else if (key == "network.fir_nodusformer.num_layers") cfg.network.fir_nodusformer.num_layers = as_int();
  else if (key == "network.fir_nodusformer.embed_dim") cfg.network.fir_nodusformer.embed_dim = as_int();
  else if (key == "network.fir_nodusformer.num_heads") cfg.network.fir_nodusformer.num_heads = as_int();
  else if (key == "network.fir_nodusformer.heads_dim") cfg.network.fir_nodusformer.heads_dim = as_int();
  else if (key == "network.fir_nodusformer.qk_dim") cfg.network.fir_nodusformer.qk_dim = as_int();
  else if (key == "network.fir_nodusformer.use_layer_norm") cfg.network.fir_nodusformer.use_layer_norm = as_bool();
  else if (key == "network.fir_nodusformer.lowrank_rank") cfg.network.fir_nodusformer.lowrank_rank = as_int();
  else if (key == "network.fir_nodusformer.use_neural_pair_jastrow") cfg.network.fir_nodusformer.use_neural_pair_jastrow = as_bool();
  else if (key == "network.fir_nodusformer.pair_jastrow_ctx_dim") cfg.network.fir_nodusformer.pair_jastrow_ctx_dim = as_int();
  else if (key == "network.fir_nodusformer.pair_jastrow_hidden_dim") cfg.network.fir_nodusformer.pair_jastrow_hidden_dim = as_int();
  else if (key == "network.fir_nodusformer.pair_jastrow_scale") cfg.network.fir_nodusformer.pair_jastrow_scale = as_dbl();
  else if (key == "network.fir_nodusformer.pair_jastrow_r0") cfg.network.fir_nodusformer.pair_jastrow_r0 = as_dbl();
  else if (key == "network.fir_nodusformer.ee_cutoff") cfg.network.fir_nodusformer.ee_cutoff = as_dbl();
  else if (key == "network.fir_nodusformer.en_cutoff") cfg.network.fir_nodusformer.en_cutoff = as_dbl();
  else if (key == "network.fir_nodusformer.envelope_cutoff") cfg.network.fir_nodusformer.envelope_cutoff = as_dbl();
  else if (key == "network.fir_nodusformer.jastrow_cutoff") cfg.network.fir_nodusformer.jastrow_cutoff = as_dbl();
  else if (key == "network.fir_nodusformer.max_ee_neighbors") cfg.network.fir_nodusformer.max_ee_neighbors = as_int();
  else if (key == "network.fir_nodusformer.max_en_neighbors") cfg.network.fir_nodusformer.max_en_neighbors = as_int();
  else if (key == "network.fir_nodusformer.use_register_jastrow") cfg.network.fir_nodusformer.use_register_jastrow = as_bool();
  else if (key == "network.fir_nodusformer.num_registers") cfg.network.fir_nodusformer.num_registers = as_int();
  else if (key == "network.fir_nodusformer.register_dim") cfg.network.fir_nodusformer.register_dim = as_int();
  else if (key == "network.fir_nodusformer.register_mlp_dim") cfg.network.fir_nodusformer.register_mlp_dim = as_int();
  else if (key == "network.fir_nodusformer.dense_steps" || key == "network.fir_nodusformer.mlp_hidden_dims") {
    if (key == "network.fir_nodusformer.dense_steps" && (raw_val == "null" || raw_val == "None")) {
      cfg.network.fir_nodusformer.dense_steps.reset();
      return;
    }
    std::vector<int> dst;
    std::string cur;
    for (char ch : raw_val) {
      if (ch == '[' || ch == ']' || ch == '(' || ch == ')' || ch == ' ') continue;
      if (ch == ',') {
        if (!cur.empty()) {
          dst.push_back(std::stoi(cur));
          cur.clear();
        }
      } else {
        cur.push_back(ch);
      }
    }
    if (!cur.empty()) dst.push_back(std::stoi(cur));
    if (key == "network.fir_nodusformer.dense_steps") cfg.network.fir_nodusformer.dense_steps = std::move(dst);
    else cfg.network.fir_nodusformer.mlp_hidden_dims = std::move(dst);
  }
  else if (key.rfind("network.symmetry_projection.", 0) == 0) {
    apply_symmetry_subconfig_path(cfg.network.symmetry_projection, key.substr(28), raw_val);
  }
  // Optim:
  else if (key == "optim.objective") cfg.optim.objective = raw_val;
  else if (key == "optim.iterations") cfg.optim.iterations = as_i64();
  else if (key == "optim.optimizer") cfg.optim.optimizer = raw_val;
  else if (key == "optim.clip_local_energy") cfg.optim.clip_local_energy = as_dbl();
  else if (key == "optim.clip_local_energy_late") cfg.optim.clip_local_energy_late = as_dbl();
  else if (key == "optim.clip_ramp_start") cfg.optim.clip_ramp_start = as_i64();
  else if (key == "optim.clip_median") cfg.optim.clip_median = as_bool();
  else if (key == "optim.center_at_clip") cfg.optim.center_at_clip = as_bool();
  else if (key == "optim.reset_if_nan") cfg.optim.reset_if_nan = as_bool();
  else if (key == "optim.ema_decay") cfg.optim.ema_decay = as_dbl();
  else if (key == "optim.ema_start_step") cfg.optim.ema_start_step = as_i64();
  else if (key == "optim.spin_energy") cfg.optim.spin_energy = as_dbl();
  else if (key == "optim.restore_warmup_steps") cfg.optim.restore_warmup_steps = as_int();
  else if (key == "optim.init_warmup_steps") cfg.optim.init_warmup_steps = as_int();
  else if (key == "optim.det_gauge_recenter_every") cfg.optim.det_gauge_recenter_every = as_int();
  else if (key == "optim.det_log_weight_floor") cfg.optim.det_log_weight_floor = as_dbl();
  else if (key == "optim.det_log_weight_pull") cfg.optim.det_log_weight_pull = as_dbl();
  else if (key == "optim.det_log_weight_warmup_steps") cfg.optim.det_log_weight_warmup_steps = as_i64();
  else if (key == "optim.det_homeostat_floor") cfg.optim.det_homeostat_floor = as_dbl();
  else if (key == "optim.det_homeostat_rate") cfg.optim.det_homeostat_rate = as_dbl();
  else if (key == "optim.det_homeostat_max_step") cfg.optim.det_homeostat_max_step = as_dbl();
  else if (key == "optim.det_homeostat_stop_step") cfg.optim.det_homeostat_stop_step = as_i64();
  else if (key == "optim.det_mitosis_every") cfg.optim.det_mitosis_every = as_int();
  else if (key == "optim.det_mitosis_min_prob") cfg.optim.det_mitosis_min_prob = as_dbl();
  else if (key == "optim.det_mitosis_noise") cfg.optim.det_mitosis_noise = as_dbl();
  else if (key == "optim.det_mitosis_max_per_event") cfg.optim.det_mitosis_max_per_event = as_int();
  else if (key == "optim.det_mitosis_stop_step") cfg.optim.det_mitosis_stop_step = as_i64();
  else if (key == "optim.lr.rate") cfg.optim.lr.rate = as_dbl();
  else if (key == "optim.lr.decay") cfg.optim.lr.decay = as_dbl();
  else if (key == "optim.lr.delay") cfg.optim.lr.delay = as_dbl();
  else if (key == "optim.adam.b1") cfg.optim.adam.b1 = as_dbl();
  else if (key == "optim.adam.b2") cfg.optim.adam.b2 = as_dbl();
  else if (key == "optim.adam.eps") cfg.optim.adam.eps = as_dbl();
  else if (key == "optim.kfac.damping") cfg.optim.kfac.damping = as_dbl();
  else if (key == "optim.kfac.l2_reg") cfg.optim.kfac.l2_reg = as_dbl();
  else if (key == "optim.kfac.momentum") cfg.optim.kfac.momentum = as_dbl();
  else if (key == "optim.kfac.norm_constraint") cfg.optim.kfac.norm_constraint = as_dbl();
  else if (key == "optim.kfac.cov_ema_decay") cfg.optim.kfac.cov_ema_decay = as_dbl();
  else if (key == "optim.kfac.invert_every") cfg.optim.kfac.invert_every = as_int();
  else if (key == "optim.kfac.center_diag") cfg.optim.kfac.center_diag = as_bool();
  else if (key == "optim.spring.mu") cfg.optim.spring.momentum.mu = as_dbl();
  else if (key == "optim.spring.mu_init") cfg.optim.spring.momentum.mu_init = as_dbl();
  else if (key == "optim.spring.mu_warmup_steps") cfg.optim.spring.momentum.warmup_steps = as_i64();
  else if (key == "optim.spring.damping") cfg.optim.spring.damping.damping = as_dbl();
  else if (key == "optim.spring.damping_mode") cfg.optim.spring.damping.mode = parse_damping_mode(raw_val);
  else if (key == "optim.spring.precond_power") cfg.optim.spring.precond.beta = as_dbl();
  else if (key == "optim.spring.precond_ema_decay") cfg.optim.spring.precond.ema_decay = as_dbl();
  else if (key == "optim.spring.precond_eps") cfg.optim.spring.precond.eps = as_dbl();
  else if (key == "optim.spring.norm_constraint") cfg.optim.spring.norm_constraint = as_dbl();
  else if (key == "optim.spring.gram_mode") cfg.optim.spring.gram.mode = parse_gram_mode(raw_val);
  else if (key == "optim.spring.nystrom_rank") cfg.optim.spring.gram.nystrom_rank = as_u64();
  else if (key == "optim.spring.mean_score_weight") cfg.optim.spring.gram.mean_score_weight = as_dbl();
  else if (key == "optim.spring.weight_decay") cfg.optim.spring.weight_decay = as_dbl();
  else if (key == "optim.spring.weight_decay_mode") cfg.optim.spring.weight_decay_mode = parse_wd_mode(raw_val);
  else if (key == "optim.spring.rnc_order") cfg.optim.spring.rnc.order = as_int();
  else if (key == "optim.spring.rnc_k3_tangent_rotation") cfg.optim.spring.rnc.k3_tangent_rotation = as_bool();
  else if (key == "optim.kspring.subsample_size") cfg.optim.kspring.subsample_size = as_u64();
  else if (key == "optim.kspring.alpha") cfg.optim.kspring.alpha.alpha = as_dbl();
  else if (key == "optim.kspring.damping") cfg.optim.kspring.damping.damping = as_dbl();
  else if (key == "optim.kspring.disjoint_grad") cfg.optim.kspring.disjoint_grad = as_bool();
  else if (key == "optim.kspring.rnc_order") cfg.optim.kspring.rnc.order = as_int();
  else if (key == "optim.ekspring.subsample_size") cfg.optim.ekspring.subsample_size = as_u64();
  else if (key == "optim.ekspring.subsample_mode") {
    std::string m = raw_val;
    std::transform(m.begin(), m.end(), m.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    if (m == "jittered_stratified" || m == "stratified") cfg.optim.ekspring.subsample_mode = SubsampleMode::JitteredStratified;
    else if (m == "contiguous" || m == "rotating") cfg.optim.ekspring.subsample_mode = SubsampleMode::Contiguous;
    else throw std::invalid_argument("Unknown optim.ekspring.subsample_mode: " + raw_val);
  }
  else if (key == "optim.ekspring.alpha") cfg.optim.ekspring.alpha.alpha = as_dbl();
  else if (key == "optim.ekspring.damping") cfg.optim.ekspring.damping.damping = as_dbl();
  else if (key == "optim.ekspring.min_damping") cfg.optim.ekspring.damping.damping_min = as_dbl();
  else if (key == "optim.ekspring.max_damping") cfg.optim.ekspring.damping.damping_max = as_dbl();
  else if (key == "optim.ekspring.damping_mode") cfg.optim.ekspring.damping.mode = parse_damping_mode(raw_val);
  else if (key == "optim.ekspring.damping_decay") cfg.optim.ekspring.damping.damping_decay = as_dbl();
  else if (key == "optim.ekspring.damping_delay") cfg.optim.ekspring.damping.damping_delay = as_dbl();
  else if (key == "optim.ekspring.lr_damping_coscale") cfg.optim.ekspring.lr_damping_coscale = as_dbl();
  else if (key == "optim.ekspring.damping_noise_floor_scale") cfg.optim.ekspring.damping_noise_floor_scale = as_dbl();
  else if (key == "optim.ekspring.cov_update_every") cfg.optim.ekspring.cov_update_every = as_int();
  else if (key == "optim.ekspring.eig_update_every") cfg.optim.ekspring.eig_update_every = as_int();
  else if (key == "optim.ekspring.cov_warmup_steps") cfg.optim.ekspring.cov_warmup_steps = as_int();
  else if (key == "optim.ekspring.use_ekfac") cfg.optim.ekspring.use_ekfac = as_bool();
  else if (key == "optim.ekspring.ekfac_mode") cfg.optim.ekspring.ekfac_mode = parse_ekfac_mode(raw_val);
  else if (key == "optim.ekspring.centered_shrink_tau") cfg.optim.ekspring.centered_shrink_tau = as_dbl();
  else if (key == "optim.ekspring.center_diag") cfg.optim.ekspring.center_diag = as_bool();
  else if (key == "optim.ekspring.use_pi_damping") cfg.optim.ekspring.use_pi_damping = as_bool();
  else if (key == "optim.ekspring.diag_raw_ekfac") cfg.optim.ekspring.diag_raw_ekfac = as_bool();
  else if (key == "optim.ekspring.envelope_pi_damping_mult") cfg.optim.ekspring.envelope_pi_damping_mult = as_dbl();
  else if (key == "optim.ekspring.envelope_sigma_damping_mult") cfg.optim.ekspring.envelope_sigma_damping_mult = as_dbl();
  else if (key == "optim.ekspring.det_weights_damping_mult") cfg.optim.ekspring.det_weights_damping_mult = as_dbl();
  else if (key == "optim.ekspring.lowrank_v_damping_mult") cfg.optim.ekspring.lowrank_v_damping_mult = as_dbl();
  else if (key == "optim.ekspring.det_weights_wd") cfg.optim.ekspring.det_weights_wd = as_dbl();
  else if (key == "optim.ekspring.use_oos_trust_region") cfg.optim.ekspring.use_oos_trust_region = as_bool();
  else if (key == "optim.ekspring.oos_subsample_size") cfg.optim.ekspring.oos_subsample_size = as_u64();
  else if (key == "optim.ekspring.oos_fs_scale") cfg.optim.ekspring.oos_fs_scale = as_dbl();
  else if (key == "optim.ekspring.momentum") cfg.optim.ekspring.momentum.mu = as_dbl();
  else if (key == "optim.ekspring.momentum_init") cfg.optim.ekspring.momentum.mu_init = as_dbl();
  else if (key == "optim.ekspring.momentum_warmup") cfg.optim.ekspring.momentum.warmup_steps = as_i64();
  else if (key == "optim.ekspring.norm_constraint") cfg.optim.ekspring.norm_anneal.nc_init = as_dbl();
  else if (key == "optim.ekspring.norm_constraint_min") cfg.optim.ekspring.norm_anneal.nc_min = as_dbl();
  else if (key == "optim.ekspring.norm_constraint_anneal_steps") cfg.optim.ekspring.norm_anneal.anneal_steps = as_i64();
  else if (key == "optim.ekspring.anti_windup_factor") cfg.optim.ekspring.anti_windup_factor = as_dbl();
  else if (key == "optim.ekspring.momentum_gain_mode") {
    std::string m = raw_val;
    std::transform(m.begin(), m.end(), m.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    if (m == "unit_ema" || m == "unitema") cfg.optim.ekspring.momentum_gain_mode = MomentumGainMode::UnitEma;
    else if (m == "calibrated") cfg.optim.ekspring.momentum_gain_mode = MomentumGainMode::Calibrated;
    else if (m == "ema") cfg.optim.ekspring.momentum_gain_mode = MomentumGainMode::Ema;
    else throw std::invalid_argument("Unknown optim.ekspring.momentum_gain_mode: " + raw_val);
  }
  else if (key == "optim.ekspring.use_geodesic") cfg.optim.ekspring.use_geodesic = as_bool();
  else if (key == "optim.ekspring.geodesic_max_ratio") cfg.optim.ekspring.geodesic_max_ratio = as_dbl();
  else if (key == "optim.ekspring.geodesic_warmup_steps") cfg.optim.ekspring.geodesic_warmup_steps = as_i64();
  else if (key == "optim.ekspring.geodesic_full_batch_vjp") cfg.optim.ekspring.geodesic_full_batch_vjp = as_bool();
  else if (key == "optim.ekspring.geodesic_vjp_batch_size") cfg.optim.ekspring.geodesic_vjp_batch_size = as_u64();
  else if (key == "optim.ekspring.geodesic_self_curvature") cfg.optim.ekspring.geodesic_self_curvature = as_bool();
  else if (key == "optim.ekspring.geodesic_compare_tangent") cfg.optim.ekspring.geodesic_compare_tangent = as_bool();
  else if (key == "optim.ekspring.geodesic_min_fs_norm") cfg.optim.ekspring.geodesic_min_fs_norm = as_dbl();
  else if (key == "optim.ekspring.geodesic_clip_mad") cfg.optim.ekspring.geodesic_clip_mad = as_dbl();
  else if (key == "optim.ekspring.geodesic_damping") cfg.optim.ekspring.geodesic_damping = as_dbl();
  else if (key == "optim.ekspring.geodesic_oos_guard") cfg.optim.ekspring.geodesic_oos_guard = as_bool();
  else if (key == "optim.ekspring.adaptive_fs_tr") cfg.optim.ekspring.adaptive_fs_tr = as_bool();
  else if (key == "optim.ekspring.adaptive_fs_nc_min") cfg.optim.ekspring.adaptive_fs_nc_min = as_dbl();
  else if (key == "optim.ekspring.adaptive_fs_nc_max") cfg.optim.ekspring.adaptive_fs_nc_max = as_dbl();
  else if (key == "optim.ekspring.adaptive_fs_target_defect") cfg.optim.ekspring.adaptive_fs_target_defect = as_dbl();
  else if (key == "optim.ekspring.adaptive_fs_min_ess") cfg.optim.ekspring.adaptive_fs_min_ess = as_dbl();
  else if (key == "optim.ekspring.adaptive_fs_grow") cfg.optim.ekspring.adaptive_fs_grow = as_dbl();
  else if (key == "optim.ekspring.adaptive_fs_shrink") cfg.optim.ekspring.adaptive_fs_shrink = as_dbl();
  else if (key == "optim.ekspring.geodesic_guard") {
    const bool en = as_bool();
    cfg.optim.ekspring.geodesic_guard.min_ess = en ? 0.85 : 0.0;
    cfg.optim.ekspring.geodesic_guard.max_defect = en ? 0.5 : 0.0;
  }
  else if (key == "optim.ekspring.centered_marginal_kfac") cfg.optim.ekspring.centered_marginal_kfac = as_bool();
  else if (key == "optim.ekspring.ring_slots") cfg.optim.ekspring.ring_slots = as_u64();
  else if (key == "optim.ekspring.ring_decay") cfg.optim.ekspring.ring_decay = as_dbl();
  else if (key == "optim.ekspring.ring_geodesic_sigma_fs") cfg.optim.ekspring.ring_geodesic_sigma_fs = as_dbl();
  else if (key == "optim.ekspring.ring_reset_fs_norm") cfg.optim.ekspring.ring_reset_fs_norm = as_dbl();
  else if (key == "optim.ekspring.ring_vram_budget_gib") cfg.optim.ekspring.ring_vram_budget_gib = as_dbl();
  else if (key == "optim.res.k" || key == "optim.res.K" || key == "optim.res.rnc_order") cfg.optim.res.rnc_order = as_int();
  else if (key == "optim.res.r" || key == "optim.res.subsample_size") cfg.optim.res.subsample_size = as_u64();
  else if (key == "optim.res.h" || key == "optim.res.H" || key == "optim.res.ring_slots") cfg.optim.res.ring_slots = as_u64();
  else if (key == "optim.res.ck_ekfac" || key == "optim.res.centered_marginal_kfac") cfg.optim.res.ck_ekfac = as_bool();
  else if (key == "optim.res.subsample_mode") {
    std::string m = raw_val;
    std::transform(m.begin(), m.end(), m.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    if (m == "jittered_stratified" || m == "stratified") cfg.optim.res.subsample_mode = SubsampleMode::JitteredStratified;
    else if (m == "contiguous" || m == "rotating") cfg.optim.res.subsample_mode = SubsampleMode::Contiguous;
    else throw std::invalid_argument("Unknown optim.res.subsample_mode: " + raw_val);
  }
  else if (key == "optim.res.alpha") cfg.optim.res.alpha.alpha = as_dbl();
  else if (key == "optim.res.damping") cfg.optim.res.damping.damping = as_dbl();
  else if (key == "optim.res.min_damping") cfg.optim.res.damping.damping_min = as_dbl();
  else if (key == "optim.res.damping_mode") cfg.optim.res.damping.mode = parse_damping_mode(raw_val);
  else if (key == "optim.res.damping_decay") cfg.optim.res.damping.damping_decay = as_dbl();
  else if (key == "optim.res.damping_delay") cfg.optim.res.damping.damping_delay = as_dbl();
  else if (key == "optim.res.l2_reg") cfg.optim.res.l2_reg = as_dbl();
  else if (key == "optim.res.cov_ema_decay") cfg.optim.res.cov_ema_decay = as_dbl();
  else if (key == "optim.res.cov_update_every") cfg.optim.res.cov_update_every = as_int();
  else if (key == "optim.res.eig_update_every") cfg.optim.res.eig_update_every = as_int();
  else if (key == "optim.res.cov_warmup_steps") cfg.optim.res.cov_warmup_steps = as_int();
  else if (key == "optim.res.use_ekfac") cfg.optim.res.use_ekfac = as_bool();
  else if (key == "optim.res.ekfac_mode") cfg.optim.res.ekfac_mode = parse_ekfac_mode(raw_val);
  else if (key == "optim.res.centered_shrink_tau") cfg.optim.res.centered_shrink_tau = as_dbl();
  else if (key == "optim.res.use_pi_damping") cfg.optim.res.use_pi_damping = as_bool();
  else if (key == "optim.res.ekfac_ema_decay") cfg.optim.res.ekfac_ema_decay = as_dbl();
  else if (key == "optim.res.use_oos_trust_region") cfg.optim.res.use_oos_trust_region = as_bool();
  else if (key == "optim.res.oos_subsample_size") cfg.optim.res.oos_subsample_size = as_u64();
  else if (key == "optim.res.oos_fs_scale") cfg.optim.res.oos_fs_scale = as_dbl();
  else if (key == "optim.res.constrain_momentum") cfg.optim.res.constrain_momentum = as_bool();
  else if (key == "optim.res.disjoint_grad") cfg.optim.res.disjoint_grad = as_bool();
  else if (key == "optim.res.momentum") cfg.optim.res.momentum.mu = as_dbl();
  else if (key == "optim.res.momentum_init") cfg.optim.res.momentum.mu_init = as_dbl();
  else if (key == "optim.res.momentum_warmup") cfg.optim.res.momentum.warmup_steps = as_i64();
  else if (key == "optim.res.norm_constraint") cfg.optim.res.norm_anneal.nc_init = as_dbl();
  else if (key == "optim.res.norm_constraint_min") cfg.optim.res.norm_anneal.nc_min = as_dbl();
  else if (key == "optim.res.norm_constraint_anneal_steps" || key == "optim.res.norm_anneal_steps") {
    cfg.optim.res.norm_anneal.anneal_steps = as_i64();
  }
  else if (key == "optim.res.anti_windup_factor") cfg.optim.res.anti_windup_factor = as_dbl();
  else if (key == "optim.res.momentum_gain_mode") {
    std::string m = raw_val;
    std::transform(m.begin(), m.end(), m.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    if (m == "unit_ema" || m == "unitema") cfg.optim.res.momentum_gain_mode = MomentumGainMode::UnitEma;
    else if (m == "calibrated") cfg.optim.res.momentum_gain_mode = MomentumGainMode::Calibrated;
    else if (m == "ema") cfg.optim.res.momentum_gain_mode = MomentumGainMode::Ema;
    else throw std::invalid_argument("Unknown optim.res.momentum_gain_mode: " + raw_val);
  }
  else if (key == "optim.res.weight_decay") cfg.optim.res.weight_decay = as_dbl();
  else if (key == "optim.res.weight_decay_mode") cfg.optim.res.weight_decay_mode = parse_wd_mode(raw_val);
  else if (key == "optim.res.mean_score_weight") cfg.optim.res.mean_score_weight = as_dbl();
  else if (key == "optim.res.use_geodesic") cfg.optim.res.rnc_order = as_bool() ? 2 : 1;
  else if (key == "optim.res.geodesic_max_ratio") cfg.optim.res.geodesic_max_ratio = as_dbl();
  else if (key == "optim.res.geodesic_warmup_steps") cfg.optim.res.geodesic_warmup_steps = as_i64();
  else if (key == "optim.res.geodesic_full_batch_vjp") cfg.optim.res.geodesic_full_batch_vjp = as_bool();
  else if (key == "optim.res.geodesic_vjp_batch_size") cfg.optim.res.geodesic_vjp_batch_size = as_u64();
  else if (key == "optim.res.geodesic_self_curvature") cfg.optim.res.geodesic_self_curvature = as_bool();
  else if (key == "optim.res.geodesic_compare_tangent") cfg.optim.res.geodesic_compare_tangent = as_bool();
  else if (key == "optim.res.geodesic_min_fs_norm") cfg.optim.res.geodesic_min_fs_norm = as_dbl();
  else if (key == "optim.res.geodesic_clip_mad") cfg.optim.res.geodesic_clip_mad = as_dbl();
  else if (key == "optim.res.geodesic_damping") cfg.optim.res.geodesic_damping = as_dbl();
  else if (key == "optim.res.geodesic_oos_guard") cfg.optim.res.geodesic_oos_guard = as_bool();
  else if (key == "optim.res.adaptive_fs_tr") cfg.optim.res.adaptive_fs_tr = as_bool();
  else if (key == "optim.res.adaptive_fs_nc_min") cfg.optim.res.adaptive_fs_nc_min = as_dbl();
  else if (key == "optim.res.adaptive_fs_nc_max") cfg.optim.res.adaptive_fs_nc_max = as_dbl();
  else if (key == "optim.res.adaptive_fs_target_defect") cfg.optim.res.adaptive_fs_target_defect = as_dbl();
  else if (key == "optim.res.adaptive_fs_min_ess") cfg.optim.res.adaptive_fs_min_ess = as_dbl();
  else if (key == "optim.res.adaptive_fs_grow") cfg.optim.res.adaptive_fs_grow = as_dbl();
  else if (key == "optim.res.adaptive_fs_shrink") cfg.optim.res.adaptive_fs_shrink = as_dbl();
  else if (key == "optim.res.geodesic_guard") {
    const bool en = as_bool();
    cfg.optim.res.geodesic_guard.min_ess = en ? 0.85 : 0.0;
    cfg.optim.res.geodesic_guard.max_defect = en ? 0.5 : 0.0;
  }
  else if (key == "optim.res.ring_decay") cfg.optim.res.ring_decay = as_dbl();
  else if (key == "optim.res.ring_geodesic_sigma_fs") cfg.optim.res.ring_geodesic_sigma_fs = as_dbl();
  else if (key == "optim.res.ring_reset_fs_norm") cfg.optim.res.ring_reset_fs_norm = as_dbl();
  else if (key == "optim.res.ring_vram_budget_gib") cfg.optim.res.ring_vram_budget_gib = as_dbl();
  else if (key == "optim.res.diag_raw_ekfac") cfg.optim.res.diag_raw_ekfac = as_bool();
  else if (key == "optim.res.envelope_pi_damping_mult") cfg.optim.res.envelope_pi_damping_mult = as_dbl();
  else if (key == "optim.res.envelope_sigma_damping_mult") cfg.optim.res.envelope_sigma_damping_mult = as_dbl();
  else if (key == "optim.res.det_weights_damping_mult") cfg.optim.res.det_weights_damping_mult = as_dbl();
  else if (key == "optim.res.lowrank_v_damping_mult") cfg.optim.res.lowrank_v_damping_mult = as_dbl();
  else if (key == "optim.res.det_weights_wd") cfg.optim.res.det_weights_wd = as_dbl();
  else if (key == "optim.adam_ekspring.b1") cfg.optim.adam_ekspring.b1 = as_dbl();
  else if (key == "optim.adam_ekspring.b2") cfg.optim.adam_ekspring.b2 = as_dbl();
  else if (key == "optim.adam_ekspring.eps_rel") cfg.optim.adam_ekspring.eps_rel = as_dbl();
  else if (key == "optim.adam_ekspring.q_max") cfg.optim.adam_ekspring.q_max = as_dbl();
  else if (key == "optim.adam_ekspring.rho_0") cfg.optim.adam_ekspring.rho_0 = as_dbl();
  else if (key == "optim.adam_ekspring.rho_ema_decay") cfg.optim.adam_ekspring.rho_ema_decay = as_dbl();
  else if (key == "optim.adam_ekspring.adam_damping") cfg.optim.adam_ekspring.adam_damping = as_dbl();
  else if (key == "optim.adam_ekspring.fs_scale") cfg.optim.adam_ekspring.fs_scale = as_dbl();
  else if (key == "optim.adam_ekspring.oos_fs_scale_adam") cfg.optim.adam_ekspring.oos_fs_scale_adam = as_dbl();
  else if (key == "optim.adam_ekspring.progressive") cfg.optim.adam_ekspring.progressive = as_bool();
  else if (key == "optim.robust.ps_clip") cfg.optim.robust.ps_clip = as_bool();
  else if (key == "optim.robust.ps_clip_c_o") cfg.optim.robust.ps_clip_c_o = as_dbl();
  else if (key == "optim.robust.ps_clip_c_e") cfg.optim.robust.ps_clip_c_e = as_dbl();
  else if (key == "optim.robust.ps_clip_ess_min") cfg.optim.robust.ps_clip_ess_min = as_dbl();
  else if (key == "optim.robust.ms_sr") cfg.optim.robust.ms_sr = as_bool();
  else if (key == "optim.robust.ms_sr_k") cfg.optim.robust.ms_sr_k = as_int();
  else if (key == "optim.robust.ms_sr_lambda_min") cfg.optim.robust.ms_sr_lambda_min = as_dbl();
  else if (key == "optim.robust.ms_sr_use_gcv") cfg.optim.robust.ms_sr_use_gcv = as_bool();
  else if (key == "optim.robust.prime_momentum") cfg.optim.robust.prime_momentum = as_bool();
  else if (key == "optim.robust.prime_c0") cfg.optim.robust.prime_c0 = as_dbl();
  else if (key == "optim.robust.prime_mu_max") cfg.optim.robust.prime_mu_max = as_dbl();
  else if (key == "optim.robust.prime_beta") cfg.optim.robust.prime_beta = as_dbl();
  else if (key == "optim.robust.prime_restart_cos") cfg.optim.robust.prime_restart_cos = as_dbl();
  else if (key == "optim.robust.prime_restart_factor") cfg.optim.robust.prime_restart_factor = as_dbl();
  else if (key == "optim.robust.fs_sgld") cfg.optim.robust.fs_sgld = as_bool();
  else if (key == "optim.robust.fs_sgld_sigma0") cfg.optim.robust.fs_sgld_sigma0 = as_dbl();
  else if (key == "optim.robust.fs_sgld_max_radius") cfg.optim.robust.fs_sgld_max_radius = as_dbl();
  else if (key == "optim.robust.fs_sgld_polish_frac") cfg.optim.robust.fs_sgld_polish_frac = as_dbl();
  else if (key == "optim.robust.fs_sgld_seed") cfg.optim.robust.fs_sgld_seed = as_u64();
  else if (key == "optim.robust.sgdr_cycles") cfg.optim.robust.sgdr_cycles = as_int();
  else if (key == "optim.robust.sgdr_cycle_mult") cfg.optim.robust.sgdr_cycle_mult = as_dbl();
  else if (key == "optim.robust.sgdr_lr_min_ratio") cfg.optim.robust.sgdr_lr_min_ratio = as_dbl();
  else if (key == "optim.robust.sgdr_reset_velocity") cfg.optim.robust.sgdr_reset_velocity = as_bool();
  else if (key == "optim.robust.sgdr_best_restore") cfg.optim.robust.sgdr_best_restore = as_bool();
  else if (key == "optim.robust.sgdr_ema_alpha") cfg.optim.robust.sgdr_ema_alpha = as_dbl();
  else if (key == "optim.robust.sgdr_eval_warmup") cfg.optim.robust.sgdr_eval_warmup = as_int();
  else if (key == "optim.robust.total_iterations") cfg.optim.robust.total_iterations = as_i64();
  else if (key == "optim.second_order.cs_tr") cfg.optim.second_order.cs_tr = as_bool();
  else if (key == "optim.second_order.cs_every") cfg.optim.second_order.cs_every = as_int();
  else if (key == "optim.second_order.cs_warmup_steps") cfg.optim.second_order.cs_warmup_steps = as_int();
  else if (key == "optim.second_order.cs_ess_min") cfg.optim.second_order.cs_ess_min = as_dbl();
  else if (key == "optim.second_order.cs_ucb_kappa") cfg.optim.second_order.cs_ucb_kappa = as_dbl();
  else if (key == "optim.second_order.cs_nc_min") cfg.optim.second_order.cs_nc_min = as_dbl();
  else if (key == "optim.second_order.cs_nc_max") cfg.optim.second_order.cs_nc_max = as_dbl();
  else if (key == "optim.second_order.cs_damping_min") cfg.optim.second_order.cs_damping_min = as_dbl();
  else if (key == "optim.second_order.cs_damping_max") cfg.optim.second_order.cs_damping_max = as_dbl();
  else if (key == "optim.second_order.cs_damping_factor") cfg.optim.second_order.cs_damping_factor = as_dbl();
  else if (key == "optim.second_order.cs_use_scale_candidates") cfg.optim.second_order.cs_use_scale_candidates = as_bool();
  else if (key == "optim.second_order.slm") cfg.optim.second_order.slm = as_bool();
  else if (key == "optim.second_order.slm_every") cfg.optim.second_order.slm_every = as_int();
  else if (key == "optim.second_order.slm_dim") cfg.optim.second_order.slm_dim = as_int();
  else if (key == "optim.second_order.slm_fd_eps") cfg.optim.second_order.slm_fd_eps = as_dbl();
  else if (key == "optim.second_order.slm_log_psi_fd_eps") cfg.optim.second_order.slm_log_psi_fd_eps = as_dbl();
  else if (key == "optim.second_order.slm_diag_shift") cfg.optim.second_order.slm_diag_shift = as_dbl();
  else if (key == "optim.second_order.slm_shift_min") cfg.optim.second_order.slm_shift_min = as_dbl();
  else if (key == "optim.second_order.slm_shift_max") cfg.optim.second_order.slm_shift_max = as_dbl();
  else if (key == "optim.second_order.slm_xi") cfg.optim.second_order.slm_xi = as_dbl();
  else if (key == "optim.second_order.slm_max_radius") cfg.optim.second_order.slm_max_radius = as_dbl();
  else if (key == "optim.second_order.slm_ess_min") cfg.optim.second_order.slm_ess_min = as_dbl();
  else if (key == "optim.second_order.slm_ucb_kappa") cfg.optim.second_order.slm_ucb_kappa = as_dbl();
  else if (key == "optim.second_order.slm_mad_clip") cfg.optim.second_order.slm_mad_clip = as_dbl();
  else if (key == "optim.second_order.slm_svd_tol") cfg.optim.second_order.slm_svd_tol = as_dbl();
  else if (key == "optim.second_order.slm_warmup_steps") cfg.optim.second_order.slm_warmup_steps = as_int();
  else if (key == "optim.basis_anchor.enabled") cfg.optim.basis_anchor.enabled = as_bool();
  else if (key == "optim.basis_anchor.target_state") cfg.optim.basis_anchor.target_state = as_int();
  else if (key == "optim.basis_anchor.basis") cfg.optim.basis_anchor.basis = raw_val;
  else if (key == "optim.basis_anchor.estimator") cfg.optim.basis_anchor.estimator = raw_val;
  else if (key == "optim.basis_anchor.guiding_weight") cfg.optim.basis_anchor.guiding_weight = as_dbl();
  else if (key == "optim.basis_anchor.anchor_batch_size") cfg.optim.basis_anchor.anchor_batch_size = as_int();
  else if (key == "optim.basis_anchor.pretrain_orbital_iterations") cfg.optim.basis_anchor.pretrain_orbital_iterations = as_int();
  else if (key == "optim.basis_anchor.pretrain_iterations") cfg.optim.basis_anchor.pretrain_iterations = as_int();
  else if (key == "optim.basis_anchor.pretrain_lr") cfg.optim.basis_anchor.pretrain_lr = as_dbl();
  else if (key == "optim.basis_anchor.pretrain_wf_lr") cfg.optim.basis_anchor.pretrain_wf_lr = as_dbl();
  else if (key == "optim.basis_anchor.clip_overlap") cfg.optim.basis_anchor.clip_overlap = as_dbl();
  else if (key == "optim.basis_anchor.penalty_weights") cfg.optim.basis_anchor.penalty_weights = as_dbl_vec();
  else if (key == "optim.maxmin_anchor.enabled") cfg.optim.maxmin_anchor.enabled = as_bool();
  else if (key == "optim.maxmin_anchor.subspace_dim") cfg.optim.maxmin_anchor.subspace_dim = as_int();
  else if (key == "optim.maxmin_anchor.num_targets") cfg.optim.maxmin_anchor.num_targets = as_int();
  else if (key == "optim.maxmin_anchor.stiefel_lr") cfg.optim.maxmin_anchor.stiefel_lr = as_dbl();
  else if (key == "optim.maxmin_anchor.stiefel_steps") cfg.optim.maxmin_anchor.stiefel_steps = as_int();
  else if (key == "optim.maxmin_anchor.retraction") cfg.optim.maxmin_anchor.retraction = raw_val;
  else if (key == "optim.maxmin_anchor.penalty_weight") cfg.optim.maxmin_anchor.penalty_weight = as_dbl();
  else if (key == "optim.maxmin_anchor.m_clip") cfg.optim.maxmin_anchor.m_clip = as_dbl();
  else if (key == "optim.maxmin_anchor.anchor_batch_size") cfg.optim.maxmin_anchor.anchor_batch_size = as_int();
  else if (key == "optim.core_hole.enabled") cfg.optim.core_hole.enabled = as_bool();
  else if (key == "optim.core_hole.atom") cfg.optim.core_hole.atom = as_int();
  else if (key == "optim.core_hole.spin") cfg.optim.core_hole.spin = as_int();
  else if (key == "optim.core_hole.lam") cfg.optim.core_hole.lam = as_dbl();
  else if (key == "optim.core_hole.lam_init") cfg.optim.core_hole.lam_init = as_dbl();
  else if (key == "optim.core_hole.ramp_steps") cfg.optim.core_hole.ramp_steps = as_int();
  else if (key == "optim.core_hole.num_electrons") cfg.optim.core_hole.num_electrons = as_int();
  else if (key == "optim.core_hole.estimator") cfg.optim.core_hole.estimator = raw_val;
  else if (key == "optim.core_hole.num_samples") cfg.optim.core_hole.num_samples = as_int();
  else if (key == "optim.core_hole.antithetic") cfg.optim.core_hole.antithetic = as_bool();
  else if (key == "optim.core_hole.num_radial") cfg.optim.core_hole.num_radial = as_int();
  else if (key == "optim.core_hole.num_angular") cfg.optim.core_hole.num_angular = as_int();
  else if (key == "optim.core_hole.quadrature_scale") cfg.optim.core_hole.quadrature_scale = as_dbl();
  else if (key == "optim.core_hole.sample_electrons") cfg.optim.core_hole.sample_electrons = as_int();
  else if (key == "optim.core_hole.ht_eps") cfg.optim.core_hole.ht_eps = as_dbl();
  else if (key == "optim.core_hole.eval_deterministic_electrons") cfg.optim.core_hole.eval_deterministic_electrons = as_bool();
  else if (key == "optim.core_hole.proposal_power") cfg.optim.core_hole.proposal_power = as_dbl();
  else if (key == "optim.core_hole.proposal_components") cfg.optim.core_hole.proposal_components = as_int();
  else if (key == "optim.core_hole.proposal_broad_weight") cfg.optim.core_hole.proposal_broad_weight = as_dbl();
  else if (key == "optim.core_hole.log_ratio_clip") cfg.optim.core_hole.log_ratio_clip = as_dbl();
  else if (key == "optim.core_hole.chi_source") cfg.optim.core_hole.chi_source = raw_val;
  else if (key == "optim.core_hole.chi_file") cfg.optim.core_hole.chi_file = raw_val;
  else if (key == "optim.core_hole.basis") cfg.optim.core_hole.basis = raw_val;
  else if (key == "optim.core_hole.pretrain_delta_scf") cfg.optim.core_hole.pretrain_delta_scf = as_bool();
  else if (key == "optim.landscape.tempered_mcmc") cfg.optim.landscape.tempered_mcmc = as_bool();
  else if (key == "optim.landscape.alpha_init") cfg.optim.landscape.alpha_init = as_dbl();
  else if (key == "optim.landscape.alpha_min") cfg.optim.landscape.alpha_min = as_dbl();
  else if (key == "optim.landscape.ess_target_start") cfg.optim.landscape.ess_target_start = as_dbl();
  else if (key == "optim.landscape.ess_target_end") cfg.optim.landscape.ess_target_end = as_dbl();
  else if (key == "optim.landscape.alpha_anneal_frac") cfg.optim.landscape.alpha_anneal_frac = as_dbl();
  else if (key == "optim.landscape.alpha_ctrl_gain") cfg.optim.landscape.alpha_ctrl_gain = as_dbl();
  else if (key == "optim.landscape.logw_clip") cfg.optim.landscape.logw_clip = as_dbl();
  else if (key == "optim.landscape.homotopy") cfg.optim.landscape.homotopy = as_bool();
  else if (key == "optim.landscape.vee_scale_init") cfg.optim.landscape.vee_scale_init = as_dbl();
  else if (key == "optim.landscape.vee_soft_eps_init") cfg.optim.landscape.vee_soft_eps_init = as_dbl();
  else if (key == "optim.landscape.homotopy_frac") cfg.optim.landscape.homotopy_frac = as_dbl();
  else if (key == "optim.landscape.off_policy_steps") cfg.optim.landscape.off_policy_steps = as_int();
  else if (key == "optim.landscape.off_policy_ess_min") cfg.optim.landscape.off_policy_ess_min = as_dbl();
  else if (key == "optim.landscape.off_policy_kl_max") cfg.optim.landscape.off_policy_kl_max = as_dbl();
  else if (key == "optim.landscape.off_policy_logr_clip") cfg.optim.landscape.off_policy_logr_clip = as_dbl();
  else if (key == "optim.landscape.off_policy_se_mult") cfg.optim.landscape.off_policy_se_mult = as_dbl();
  else if (key == "optim.landscape.adaptive_rejuv_fs_thresh") cfg.optim.landscape.adaptive_rejuv_fs_thresh = as_dbl();
  else if (key == "optim.landscape.adaptive_rejuv_extra_steps") cfg.optim.landscape.adaptive_rejuv_extra_steps = as_int();
  else if (key == "optim.landscape.ema_eval_every") cfg.optim.landscape.ema_eval_every = as_int();
  else if (key == "optim.round2.history_len") cfg.optim.round2.history_len = as_int();
  else if (key == "optim.round2.history_gamma") cfg.optim.round2.history_gamma = as_dbl();
  else if (key == "optim.round2.history_sigma_fs") cfg.optim.round2.history_sigma_fs = as_dbl();
  else if (key == "optim.round2.gauge_weight") cfg.optim.round2.gauge_weight = as_dbl();
  else if (key == "optim.round2.pt_rungs") cfg.optim.round2.pt_rungs = as_int();
  else if (key == "optim.round2.pt_gamma_init") cfg.optim.round2.pt_gamma_init = as_dbl();
  else if (key == "optim.round2.pt_gamma_min") cfg.optim.round2.pt_gamma_min = as_dbl();
  else if (key == "optim.round2.pt_target_swap") cfg.optim.round2.pt_target_swap = as_dbl();
  else if (key == "optim.round2.pt_ctrl_gain") cfg.optim.round2.pt_ctrl_gain = as_dbl();
  else if (key == "optim.round2.pt_anneal_frac") cfg.optim.round2.pt_anneal_frac = as_dbl();
  else if (key == "optim.round2.pt_logw_clip") cfg.optim.round2.pt_logw_clip = as_dbl();
  else if (key == "optim.round2.two_way_damping") cfg.optim.round2.two_way_damping = as_bool();
  else if (key == "optim.round2.damping_min") cfg.optim.round2.damping_min = as_dbl();
  else if (key == "optim.round2.damping_max") cfg.optim.round2.damping_max = as_dbl();
  else if (key == "optim.round2.snr_trust_region") cfg.optim.round2.snr_trust_region = as_bool();
  else if (key == "optim.round2.nc_min") cfg.optim.round2.nc_min = as_dbl();
  else if (key == "optim.round2.nc_max") cfg.optim.round2.nc_max = as_dbl();
  else if (key == "optim.round2.snr_c_lo") cfg.optim.round2.snr_c_lo = as_dbl();
  else if (key == "optim.round2.snr_c_hi") cfg.optim.round2.snr_c_hi = as_dbl();
  else if (key == "optim.round2.snr_oos_cap") cfg.optim.round2.snr_oos_cap = as_dbl();
  else if (key == "optim.round2.snr_polish_frac") cfg.optim.round2.snr_polish_frac = as_dbl();
  else if (key == "optim.round2.snr_warmup_steps") cfg.optim.round2.snr_warmup_steps = as_int();
  else if (key == "optim.round2.total_iterations") cfg.optim.round2.total_iterations = as_i64();
  else if (key == "optim.lifecycle.enabled") cfg.optim.lifecycle.enabled = as_bool();
  else if (key == "optim.lifecycle.probe_steps") cfg.optim.lifecycle.probe_steps = as_int();
  else if (key == "optim.lifecycle.steady_vpe_thresh") cfg.optim.lifecycle.steady_vpe_thresh = as_dbl();
  else if (key == "optim.lifecycle.steady_fs_thresh") cfg.optim.lifecycle.steady_fs_thresh = as_dbl();
  else if (key == "optim.lifecycle.probe_steady_fs_thresh") cfg.optim.lifecycle.probe_steady_fs_thresh = as_dbl();
  else if (key == "optim.lifecycle.descent_rel_vpe_thresh") cfg.optim.lifecycle.descent_rel_vpe_thresh = as_dbl();
  else if (key == "optim.lifecycle.descent_rel_vpe_ratio") cfg.optim.lifecycle.descent_rel_vpe_ratio = as_dbl();
  else if (key == "optim.lifecycle.steady_vpe_ratio_min") cfg.optim.lifecycle.steady_vpe_ratio_min = as_dbl();
  else if (key == "optim.lifecycle.steady_cos_max" || key == "optim.lifecycle.steady_cos_thresh") cfg.optim.lifecycle.steady_cos_max = as_dbl();
  else if (key == "optim.lifecycle.allow_homotopy") cfg.optim.lifecycle.allow_homotopy = as_bool();
  else if (key == "optim.lifecycle.homotopy_min_electrons") cfg.optim.lifecycle.homotopy_min_electrons = as_int();
  else if (key == "optim.lifecycle.homotopy_max_vpe") cfg.optim.lifecycle.homotopy_max_vpe = as_dbl();
  else if (key == "optim.lifecycle.homotopy_vee_scale_init") cfg.optim.lifecycle.homotopy_vee_scale_init = as_dbl();
  else if (key == "optim.lifecycle.escape_frac") cfg.optim.lifecycle.escape_frac = as_dbl();
  else if (key == "optim.lifecycle.escape_min_steps") cfg.optim.lifecycle.escape_min_steps = as_int();
  else if (key == "optim.lifecycle.escape_max_steps") cfg.optim.lifecycle.escape_max_steps = as_int();
  else if (key == "optim.lifecycle.min_descent_steps") cfg.optim.lifecycle.min_descent_steps = as_int();
  else if (key == "optim.lifecycle.max_descent_dwell_steps") cfg.optim.lifecycle.max_descent_dwell_steps = as_int();
  else if (key == "optim.lifecycle.steady_confirm_steps") cfg.optim.lifecycle.steady_confirm_steps = as_int();
  else if (key == "optim.lifecycle.steady_min_remaining_steps") cfg.optim.lifecycle.steady_min_remaining_steps = as_int();
  else if (key == "optim.lifecycle.descent_damping_min") cfg.optim.lifecycle.descent_damping_min = as_dbl();
  else if (key == "optim.lifecycle.descent_damping_max") cfg.optim.lifecycle.descent_damping_max = as_dbl();
  else if (key == "optim.lifecycle.descent_nc_min") cfg.optim.lifecycle.descent_nc_min = as_dbl();
  else if (key == "optim.lifecycle.descent_nc_max") cfg.optim.lifecycle.descent_nc_max = as_dbl();
  else if (key == "optim.lifecycle.history_len") cfg.optim.lifecycle.history_len = as_int();
  else if (key == "optim.lifecycle.history_vram_budget_gib") cfg.optim.lifecycle.history_vram_budget_gib = as_dbl();
  else if (key == "optim.lifecycle.history_gamma") cfg.optim.lifecycle.history_gamma = as_dbl();
  else if (key == "optim.lifecycle.history_sigma_fs") cfg.optim.lifecycle.history_sigma_fs = as_dbl();
  else if (key == "optim.lifecycle.history_gauge_weight") cfg.optim.lifecycle.history_gauge_weight = as_dbl();
  else if (key == "optim.lifecycle.history_alpha_target") cfg.optim.lifecycle.history_alpha_target = as_dbl();
  else if (key == "optim.lifecycle.alpha_ramp_steps") cfg.optim.lifecycle.alpha_ramp_steps = as_int();
  else if (key == "optim.lifecycle.steady_damping_min") cfg.optim.lifecycle.steady_damping_min = as_dbl();
  else if (key == "optim.lifecycle.steady_damping_max") cfg.optim.lifecycle.steady_damping_max = as_dbl();
  else if (key == "optim.lifecycle.steady_nc_min") cfg.optim.lifecycle.steady_nc_min = as_dbl();
  else if (key == "optim.lifecycle.steady_nc_max") cfg.optim.lifecycle.steady_nc_max = as_dbl();
  else if (key == "optim.lifecycle.min_steady_steps") cfg.optim.lifecycle.min_steady_steps = as_int();
  else if (key == "optim.lifecycle.max_steady_dwell_steps") cfg.optim.lifecycle.max_steady_dwell_steps = as_int();
  else if (key == "optim.lifecycle.downshift_grace_steps") cfg.optim.lifecycle.downshift_grace_steps = as_int();
  else if (key == "optim.lifecycle.downshift_confirm_steps") cfg.optim.lifecycle.downshift_confirm_steps = as_int();
  else if (key == "optim.lifecycle.downshift_vpe_mult") cfg.optim.lifecycle.downshift_vpe_mult = as_dbl();
  else if (key == "optim.lifecycle.downshift_fs_mult") cfg.optim.lifecycle.downshift_fs_mult = as_dbl();
  else if (key == "optim.lifecycle.plateau_downshift_vpe_mult") cfg.optim.lifecycle.plateau_downshift_vpe_mult = as_dbl();
  else if (key == "optim.lifecycle.allow_plateau_break") cfg.optim.lifecycle.allow_plateau_break = as_bool();
  else if (key == "optim.lifecycle.plateau_window") cfg.optim.lifecycle.plateau_window = as_int();
  else if (key == "optim.lifecycle.plateau_z") cfg.optim.lifecycle.plateau_z = as_dbl();
  else if (key == "optim.lifecycle.max_plateau_bursts") cfg.optim.lifecycle.max_plateau_bursts = as_int();
  else if (key == "optim.lifecycle.plateau_burst_frac") cfg.optim.lifecycle.plateau_burst_frac = as_dbl();
  else if (key == "optim.lifecycle.plateau_burst_min_steps") cfg.optim.lifecycle.plateau_burst_min_steps = as_int();
  else if (key == "optim.lifecycle.plateau_burst_max_steps") cfg.optim.lifecycle.plateau_burst_max_steps = as_int();
  else if (key == "optim.lifecycle.temp_alpha_init") cfg.optim.lifecycle.temp_alpha_init = as_dbl();
  else if (key == "optim.lifecycle.temp_alpha_min") cfg.optim.lifecycle.temp_alpha_min = as_dbl();
  else if (key == "optim.lifecycle.temp_ess_start") cfg.optim.lifecycle.temp_ess_start = as_dbl();
  else if (key == "optim.lifecycle.temp_ess_end") cfg.optim.lifecycle.temp_ess_end = as_dbl();
  else if (key == "optim.lifecycle.temp_anneal_frac") cfg.optim.lifecycle.temp_anneal_frac = as_dbl();
  else if (key == "optim.lifecycle.temp_ctrl_gain") cfg.optim.lifecycle.temp_ctrl_gain = as_dbl();
  else if (key == "optim.lifecycle.temp_logw_clip") cfg.optim.lifecycle.temp_logw_clip = as_dbl();
  else if (key == "optim.lifecycle.polish_frac") cfg.optim.lifecycle.polish_frac = as_dbl();
  else if (key == "optim.lifecycle.polish_min_steps") cfg.optim.lifecycle.polish_min_steps = as_int();
  else if (key == "optim.lifecycle.polish_hist_vpe_max") cfg.optim.lifecycle.polish_hist_vpe_max = as_dbl();
  else if (key == "optim.lifecycle.polish_hist_fs_max") cfg.optim.lifecycle.polish_hist_fs_max = as_dbl();
  else if (key == "optim.lifecycle.polish_lr_min_ratio") cfg.optim.lifecycle.polish_lr_min_ratio = as_dbl();
  else if (key == "optim.lifecycle.use_ps_clip") cfg.optim.lifecycle.use_ps_clip = as_bool();
  else if (key == "optim.lifecycle.ps_clip_min_electrons") cfg.optim.lifecycle.ps_clip_min_electrons = as_int();
  else if (key == "optim.lifecycle.ps_clip_c_o") cfg.optim.lifecycle.ps_clip_c_o = as_dbl();
  else if (key == "optim.lifecycle.ps_clip_c_e") cfg.optim.lifecycle.ps_clip_c_e = as_dbl();
  else if (key == "optim.lifecycle.total_iterations") cfg.optim.lifecycle.total_iterations = as_i64();
  else if (key == "optim.vmc_overlap.overlap_penalty") cfg.optim.vmc_overlap.overlap_penalty = as_dbl();
  else if (key == "optim.vmc_overlap.weights") cfg.optim.vmc_overlap.weights = as_dbl_vec();
  else if (key.rfind("optim.symmetry.", 0) == 0) {
    apply_symmetry_subconfig_path(cfg.optim.symmetry, key.substr(15), raw_val);
  }
  // Log, Pretrain, Observables, Debug:
  else if (key == "log.stats_frequency") cfg.log.stats_frequency = as_int();
  else if (key == "log.save_frequency") cfg.log.save_frequency = as_dbl();
  else if (key == "log.save_path") cfg.log.save_path = raw_val;
  else if (key == "log.restore_path") cfg.log.restore_path = raw_val;
  else if (key == "pretrain.method") cfg.pretrain.method = raw_val;
  else if (key == "pretrain.iterations") cfg.pretrain.iterations = as_int();
  else if (key == "pretrain.basis") cfg.pretrain.basis = raw_val;
  else if (key == "pretrain.scf_fraction") cfg.pretrain.scf_fraction = as_dbl();
  else if (key == "pretrain.optimizer") cfg.pretrain.optimizer = raw_val;
  else if (key == "pretrain.lr") cfg.pretrain.lr = as_dbl();
  else if (key == "observables.s2") cfg.observables.s2 = as_bool();
  else if (key == "observables.dipole") cfg.observables.dipole = as_bool();
  else if (key == "observables.density") cfg.observables.density = as_bool();
  else if (key == "observables.breit_pauli") cfg.observables.breit_pauli = as_bool();
  else if (key == "observables.breit_pauli_width") cfg.observables.breit_pauli_width = as_dbl();
  else if (key == "observables.spin_orbit") cfg.observables.spin_orbit = as_bool();
  else if (key == "observables.zora_scaled") cfg.observables.zora_scaled = as_bool();
  else if (key == "observables.bp_so_2e") cfg.observables.bp_so_2e = as_bool();
  else if (key == "observables.bp_so_2e_width") cfg.observables.bp_so_2e_width = as_dbl();
  else if (key.rfind("observables.symmetry.", 0) == 0) {
    apply_symmetry_subconfig_path(cfg.observables.symmetry, key.substr(21), raw_val);
  }
  else if (key == "debug.deterministic") cfg.debug.deterministic = as_bool();
  else if (key == "debug.check_nan") cfg.debug.check_nan = as_bool();
  else {
    throw std::invalid_argument("Unknown FermiNetConfig key: " + key);
  }
}

void walk_json_tree(FermiNetConfig& cfg, const std::string& prefix, const JsonVal& v) {
  if (prefix == "system.electrons" && v.type == JsonVal::kArr && v.arr.size() == 2) {
    cfg.system.electrons = {static_cast<int>(v.arr[0].num), static_cast<int>(v.arr[1].num)};
    return;
  }
  if (prefix == "system.molecule" && v.type == JsonVal::kArr) {
    cfg.system.molecule.clear();
    for (const auto& item : v.arr) {
      if (item.type != JsonVal::kObj) continue;
      Atom a;
      if (item.obj.count("symbol")) a.symbol = item.obj.at("symbol").str;
      if (item.obj.count("atomic_number")) a.atomic_number = static_cast<int>(item.obj.at("atomic_number").num);
      else if (!a.symbol.empty()) a.atomic_number = element_by_symbol(a.symbol).atomic_number;
      if (item.obj.count("core_electrons")) a.core_electrons = static_cast<int>(item.obj.at("core_electrons").num);
      if (item.obj.count("charge")) a.charge = item.obj.at("charge").num;
      else a.charge = static_cast<double>(a.atomic_number - a.core_electrons);
      if (item.obj.count("coords") && item.obj.at("coords").arr.size() == 3) {
        const auto& ca = item.obj.at("coords").arr;
        a.coords = {ca[0].num, ca[1].num, ca[2].num};
      }
      cfg.system.molecule.push_back(std::move(a));
    }
    return;
  }
  if (prefix == "system.pbc_lattice" && v.type == JsonVal::kArr && v.arr.size() == 9) {
    double A[9];
    for (int i = 0; i < 9; ++i) A[i] = v.arr[static_cast<std::size_t>(i)].num;
    cfg.system.pbc_lattice = LatticeSpec::from_lattice(A);
    return;
  }
  if (prefix == "network.ferminet.hidden_dims" && v.type == JsonVal::kArr) {
    cfg.network.ferminet.hidden_dims.clear();
    for (const auto& pair : v.arr) {
      if (pair.type == JsonVal::kArr && pair.arr.size() == 2) {
        cfg.network.ferminet.hidden_dims.emplace_back(
            static_cast<int>(pair.arr[0].num), static_cast<int>(pair.arr[1].num));
      }
    }
    return;
  }
  if (prefix == "network.psiformer.mlp_hidden_dims" && v.type == JsonVal::kArr) {
    cfg.network.psiformer.mlp_hidden_dims.clear();
    for (const auto& x : v.arr) cfg.network.psiformer.mlp_hidden_dims.push_back(static_cast<int>(x.num));
    return;
  }
  if (prefix == "network.nodusformer.mlp_hidden_dims" && v.type == JsonVal::kArr) {
    cfg.network.nodusformer.mlp_hidden_dims.clear();
    for (const auto& x : v.arr) cfg.network.nodusformer.mlp_hidden_dims.push_back(static_cast<int>(x.num));
    return;
  }
  if (prefix == "network.nodusformer.dense_steps") {
    if (v.type == JsonVal::kNull) cfg.network.nodusformer.dense_steps.reset();
    else if (v.type == JsonVal::kArr) {
      auto& steps = cfg.network.nodusformer.dense_steps.emplace();
      for (const auto& x : v.arr) steps.push_back(static_cast<int>(x.num));
    } else throw std::invalid_argument("dense_steps expects an array or null");
    return;
  }
  if (prefix == "network.fir_nodusformer.mlp_hidden_dims" && v.type == JsonVal::kArr) {
    cfg.network.fir_nodusformer.mlp_hidden_dims.clear();
    for (const auto& x : v.arr) cfg.network.fir_nodusformer.mlp_hidden_dims.push_back(static_cast<int>(x.num));
    return;
  }
  if (prefix == "network.fir_nodusformer.dense_steps") {
    if (v.type == JsonVal::kNull) cfg.network.fir_nodusformer.dense_steps.reset();
    else if (v.type == JsonVal::kArr) {
      auto& steps = cfg.network.fir_nodusformer.dense_steps.emplace();
      for (const auto& x : v.arr) steps.push_back(static_cast<int>(x.num));
    } else throw std::invalid_argument("dense_steps expects an array or null");
    return;
  }
  if (v.type == JsonVal::kArr && v.arr.size() == 3) {
    if (prefix == "network.symmetry_projection.origin") {
      cfg.network.symmetry_projection.origin = {v.arr[0].num, v.arr[1].num, v.arr[2].num};
      return;
    }
    if (prefix == "optim.symmetry.origin") {
      cfg.optim.symmetry.origin = {v.arr[0].num, v.arr[1].num, v.arr[2].num};
      return;
    }
    if (prefix == "observables.symmetry.origin") {
      cfg.observables.symmetry.origin = {v.arr[0].num, v.arr[1].num, v.arr[2].num};
      return;
    }
  }
  if (prefix == "optim.basis_anchor.penalty_weights" && v.type == JsonVal::kArr) {
    cfg.optim.basis_anchor.penalty_weights.clear();
    for (const auto& x : v.arr) cfg.optim.basis_anchor.penalty_weights.push_back(x.num);
    return;
  }
  if (prefix == "optim.vmc_overlap.weights" && v.type == JsonVal::kArr) {
    cfg.optim.vmc_overlap.weights.clear();
    for (const auto& x : v.arr) cfg.optim.vmc_overlap.weights.push_back(x.num);
    return;
  }

  if (prefix == "observables.spin_orbit_center") {
    if (v.type == JsonVal::kNull) {
      cfg.observables.has_spin_orbit_center = false;
    } else if (v.type == JsonVal::kArr && v.arr.size() == 3) {
      cfg.observables.has_spin_orbit_center = true;
      cfg.observables.spin_orbit_center = {v.arr[0].num, v.arr[1].num, v.arr[2].num};
    }
    return;
  }
  if (v.type == JsonVal::kNull) {
    if (prefix == "system.relativistic.target_mj" || prefix == "network.psiformer.spin_in_backbone") {
      apply_scalar_path(cfg, prefix, "null");
    }
    return;
  }

  if (v.type == JsonVal::kNull && (prefix == "mcmc.metric_drift" || prefix == "mcmc.unr_metric_drift")) {
    cfg.mcmc.metric_drift.reset();
    return;
  }
  if (v.type == JsonVal::kObj) {
    for (const auto& kv : v.obj) {
      const std::string sub = prefix.empty() ? kv.first : (prefix + "." + kv.first);
      walk_json_tree(cfg, sub, kv.second);
    }
    return;
  }
  if (v.type == JsonVal::kBool) {
    apply_scalar_path(cfg, prefix, v.b ? "true" : "false");
  } else if (v.type == JsonVal::kStr) {
    apply_scalar_path(cfg, prefix, v.str);
  } else if (v.type == JsonVal::kNum) {
    std::ostringstream oss;
    oss.precision(17);
    oss << v.num;
    apply_scalar_path(cfg, prefix, oss.str());
  }
}

}  // namespace

std::string FermiNetConfig::to_json() const {
  std::ostringstream o;
  o.precision(16);
  o << "{\n";
  o << "  \"batch_size\": " << batch_size << ",\n";
  o << "  \"use_x64\": " << (use_x64 ? "true" : "false") << ",\n";
  o << "  \"config_module\": " << json_escape(config_module) << ",\n";

  o << "  \"system\": {\n";
  o << "    \"electrons\": [" << system.electrons[0] << ", " << system.electrons[1] << "],\n";
  o << "    \"ndim\": " << system.ndim << ",\n";
  o << "    \"parity\": " << system.parity << ",\n";
  o << "    \"charge\": " << system.charge << ",\n";
  o << "    \"spin\": " << system.spin << ",\n";
  o << "    \"units\": " << json_escape(system.units) << ",\n";
  o << "    \"states\": " << system.states << ",\n";
  o << "    \"ecp\": " << json_escape(system.ecp) << ",\n";
  o << "    \"ecp_quadrature_id\": " << json_escape(system.ecp_quadrature_id) << ",\n";
  {
    const auto& rc = system.relativistic;
    o << "    \"relativistic\": {\"hamiltonian\": " << json_escape(rc.hamiltonian)
      << ", \"speed_of_light\": " << rc.speed_of_light
      << ", \"zora_potential\": " << json_escape(rc.zora_potential)
      << ", \"spin_orbit\": " << (rc.spin_orbit ? "true" : "false")
      << ", \"nuclear_singularity\": " << (rc.nuclear_singularity ? "true" : "false")
      << ", \"singularity_radius\": " << rc.singularity_radius
      << ", \"spin_representation\": " << json_escape(rc.spin_representation)
      << ", \"spin_backbone_max_electrons\": " << rc.spin_backbone_max_electrons
      << ", \"so_adapted_orbitals\": " << (rc.so_adapted_orbitals ? "true" : "false")
      << ", \"thomson_cusp\": " << (rc.thomson_cusp ? "true" : "false")
      << ", \"marginal_spin_max_electrons\": " << rc.marginal_spin_max_electrons
      << ", \"so_screening\": " << json_escape(rc.so_screening)
      << ", \"target_mj\": ";
    if (rc.has_target_mj) o << rc.target_mj;
    else o << "null";
    o << ", \"mj_projection_order\": " << rc.mj_projection_order
      << ", \"so_ecp_quad_points\": " << rc.so_ecp_quad_points
      << ", \"so_ecp\": " << json_escape(rc.so_ecp)
      << ", \"j0_projection\": " << json_escape(rc.j0_projection) << "},\n";
  }
  if (system.pbc_lattice.enabled) {
    o << "    \"pbc_lattice\": [";
    for (int i = 0; i < 9; ++i) o << (i ? ", " : "") << system.pbc_lattice.lattice[i];
    o << "],\n";
  }
  o << "    \"molecule\": [";
  for (std::size_t i = 0; i < system.molecule.size(); ++i) {
    const auto& a = system.molecule[i];
    o << (i ? ", " : "") << "{\"symbol\": " << json_escape(a.symbol)
      << ", \"atomic_number\": " << a.atomic_number
      << ", \"charge\": " << a.charge
      << ", \"core_electrons\": " << a.core_electrons
      << ", \"coords\": [" << a.coords[0] << ", " << a.coords[1] << ", " << a.coords[2] << "]}";
  }
  o << "]\n  },\n";

  o << "  \"mcmc\": {\n";
  o << "    \"burn_in\": " << mcmc.burn_in << ", \"restore_burn_in\": " << mcmc.restore_burn_in
    << ", \"steps\": " << mcmc.steps
    << ", \"init_width\": " << mcmc.init_width << ", \"move_width\": " << mcmc.move_width
    << ", \"adapt_frequency\": " << mcmc.adapt_frequency << ", \"blocks\": " << mcmc.blocks
    << ", \"kernel\": " << json_escape(mcmc.kernel)
    << ", \"adapt_mode\": " << json_escape(mcmc.adapt_mode)
    << ", \"scale_mode\": " << json_escape(mcmc.scale_mode)
    << ", \"core_scale\": " << mcmc.core_scale
    << ", \"drift_damping\": " << json_escape(mcmc.drift_damping)
    << ", \"max_drift_norm\": " << mcmc.max_drift_norm
    << ", \"momentum_persistence\": " << mcmc.momentum_persistence
    << ", \"metric_drift\": "
    << (mcmc.metric_drift.has_value() ? (*mcmc.metric_drift ? "true" : "false") : "null")
    << ", \"single_electron_steps\": " << mcmc.single_electron_steps
    << ", \"mtm_trials\": " << mcmc.mtm_trials
    << ", \"scale_by_nuclear_distance\": " << (mcmc.scale_by_nuclear_distance ? "true" : "false")
    << ", \"spin_sampling\": " << (mcmc.spin_sampling ? "true" : "false")
    << ", \"spin_flips\": " << mcmc.spin_flips << "\n  },\n";

  o << "  \"smc\": {\"enabled\": " << (smc.enabled ? "true" : "false")
    << ", \"ess_threshold\": " << smc.ess_threshold
    << ", \"resampling\": " << json_escape(smc.resampling)
    << ", \"log_weight_clip\": " << smc.log_weight_clip
    << ", \"adaptive_steps\": " << (smc.adaptive_steps ? "true" : "false") << "},\n";

  o << "  \"network\": {\n";
  o << "    \"network_type\": " << json_escape(network.network_type)
    << ", \"complex\": " << (network.complex_output ? "true" : "false")
    << ", \"spinor\": " << (network.spinor ? "true" : "false")
    << ", \"determinants\": " << network.determinants
    << ", \"full_det\": " << (network.full_det ? "true" : "false")
    << ", \"bias_orbitals\": " << (network.bias_orbitals ? "true" : "false")
    << ", \"rescale_inputs\": " << ((is_lapnet(network.network_type) ? network.lapnet.rescale_inputs : network.rescale_inputs) ? "true" : "false")
    << ", \"zora_features\": " << (network.zora_features ? "true" : "false")
    << ", \"jastrow\": " << json_escape(network.jastrow)
    << ", \"envelope\": " << json_escape(network.envelope) << ",\n";
  o << "    \"ferminet\": {\"hidden_dims\": [";
  for (std::size_t i = 0; i < network.ferminet.hidden_dims.size(); ++i) {
    o << (i ? ", " : "") << "[" << network.ferminet.hidden_dims[i].first << ", "
      << network.ferminet.hidden_dims[i].second << "]";
  }
  o << "]},\n";
  if (is_lapnet(network.network_type)) {
    o << "    \"lapnet\": {"
      << "\"num_layers\": " << network.lapnet.num_layers
      << ", \"num_heads\": " << network.lapnet.num_heads
      << ", \"heads_dim\": " << network.lapnet.heads_dim
      << ", \"num_local_updates\": " << network.lapnet.num_local_updates
      << ", \"use_layer_norm\": " << (network.lapnet.use_layer_norm ? "true" : "false")
      << ", \"use_input_bias\": " << (network.lapnet.use_input_bias ? "true" : "false")
      << ", \"use_backbone_bias\": " << (network.lapnet.use_backbone_bias ? "true" : "false")
      << ", \"jastrow_alpha_init\": " << network.lapnet.jastrow_alpha_init
      << ", \"abs_isotropic\": " << (network.lapnet.abs_isotropic ? "true" : "false")
      << "},\n";
  }
  o << "    \"psiformer\": {\"num_layers\": " << network.psiformer.num_layers
    << ", \"num_heads\": " << network.psiformer.num_heads
    << ", \"heads_dim\": " << network.psiformer.heads_dim
    << ", \"mlp_hidden_dims\": [";
  for (std::size_t i = 0; i < network.psiformer.mlp_hidden_dims.size(); ++i) {
    o << (i ? ", " : "") << network.psiformer.mlp_hidden_dims[i];
  }
  o << "]"
    << ", \"use_layer_norm\": " << (network.psiformer.use_layer_norm ? "true" : "false")
    << ", \"norm_type\": " << json_escape(network.psiformer.norm_type)
    << ", \"norm_position\": " << json_escape(network.psiformer.norm_position)
    << ", \"final_norm\": " << (network.psiformer.final_norm ? "true" : "false")
    << ", \"mlp_linear_out\": " << (network.psiformer.mlp_linear_out ? "true" : "false")
    << ", \"residual_init_scale\": " << network.psiformer.residual_init_scale
    << ", \"spin_in_backbone\": "
    << (network.psiformer.spin_in_backbone < 0 ? "null"
        : (network.psiformer.spin_in_backbone ? "true" : "false")) << "},\n";
  o << "    \"nodusformer\": {\"num_layers\": " << network.nodusformer.num_layers
    << ", \"embed_dim\": " << network.nodusformer.embed_dim
    << ", \"num_heads\": " << network.nodusformer.num_heads
    << ", \"heads_dim\": " << network.nodusformer.heads_dim
    << ", \"qk_dim\": " << network.nodusformer.qk_dim
    << ", \"use_layer_norm\": " << (network.nodusformer.use_layer_norm ? "true" : "false")
    << ", \"lowrank_rank\": " << network.nodusformer.lowrank_rank
    << ", \"use_neural_pair_jastrow\": " << (network.nodusformer.use_neural_pair_jastrow ? "true" : "false")
    << ", \"pair_jastrow_ctx_dim\": " << network.nodusformer.pair_jastrow_ctx_dim
    << ", \"pair_jastrow_hidden_dim\": " << network.nodusformer.pair_jastrow_hidden_dim
    << ", \"pair_jastrow_scale\": " << network.nodusformer.pair_jastrow_scale
    << ", \"pair_jastrow_r0\": " << network.nodusformer.pair_jastrow_r0
    << ", \"pair_jastrow_cutoff\": " << network.nodusformer.pair_jastrow_cutoff
    << ", \"attn_mode\": " << json_escape(network.nodusformer.attn_mode)
    << ", \"use_attn_out_proj\": " << (network.nodusformer.use_attn_out_proj ? "true" : "false")
    << ", \"use_det_weights\": " << (network.nodusformer.use_det_weights ? "true" : "false")
    << ", \"envelope_sigma_min\": " << network.nodusformer.envelope_sigma_min
    << ", \"pair_rbf_profile\": " << json_escape(network.nodusformer.pair_rbf_profile)
    << ", \"use_l0_residual\": " << (network.nodusformer.use_l0_residual ? "true" : "false")
    << ", \"use_mb_jastrow\": " << (network.nodusformer.use_mb_jastrow ? "true" : "false")
    << ", \"mb_jastrow_hidden_dim\": " << network.nodusformer.mb_jastrow_hidden_dim
    << ", \"use_en_jastrow\": " << (network.nodusformer.use_en_jastrow ? "true" : "false")
    << ", \"en_jastrow_init_cusp_frac\": " << network.nodusformer.en_jastrow_init_cusp_frac
    << ", \"normalize_envelope_pi\": " << (network.nodusformer.normalize_envelope_pi ? "true" : "false")
    << ", \"normalize_lowrank_heads\": " << (network.nodusformer.normalize_lowrank_heads ? "true" : "false")
    << ", \"zora_envelope_init\": " << (network.nodusformer.zora_envelope_init ? "true" : "false")
    << ", \"lowrank_v_kfac_kronecker\": " << (network.nodusformer.lowrank_v_kfac_kronecker ? "true" : "false")
    << ", \"mlp_hidden_dims\": [";
  for (std::size_t i = 0; i < network.nodusformer.mlp_hidden_dims.size(); ++i) {
    o << (i ? ", " : "") << network.nodusformer.mlp_hidden_dims[i];
  }
  o << "], \"dense_steps\": ";
  if (network.nodusformer.dense_steps) {
    o << "[";
    const auto& steps = *network.nodusformer.dense_steps;
    for (std::size_t i = 0; i < steps.size(); ++i) o << (i ? ", " : "") << steps[i];
    o << "]";
  } else o << "null";
  o << "},\n";
  o << "    \"fir_nodusformer\": {\"num_layers\": " << network.fir_nodusformer.num_layers
    << ", \"embed_dim\": " << network.fir_nodusformer.embed_dim
    << ", \"num_heads\": " << network.fir_nodusformer.num_heads
    << ", \"heads_dim\": " << network.fir_nodusformer.heads_dim
    << ", \"qk_dim\": " << network.fir_nodusformer.qk_dim
    << ", \"use_layer_norm\": " << (network.fir_nodusformer.use_layer_norm ? "true" : "false")
    << ", \"lowrank_rank\": " << network.fir_nodusformer.lowrank_rank
    << ", \"use_neural_pair_jastrow\": " << (network.fir_nodusformer.use_neural_pair_jastrow ? "true" : "false")
    << ", \"pair_jastrow_ctx_dim\": " << network.fir_nodusformer.pair_jastrow_ctx_dim
    << ", \"pair_jastrow_hidden_dim\": " << network.fir_nodusformer.pair_jastrow_hidden_dim
    << ", \"pair_jastrow_scale\": " << network.fir_nodusformer.pair_jastrow_scale
    << ", \"pair_jastrow_r0\": " << network.fir_nodusformer.pair_jastrow_r0
    << ", \"ee_cutoff\": " << network.fir_nodusformer.ee_cutoff
    << ", \"en_cutoff\": " << network.fir_nodusformer.en_cutoff
    << ", \"envelope_cutoff\": " << network.fir_nodusformer.envelope_cutoff
    << ", \"jastrow_cutoff\": " << network.fir_nodusformer.jastrow_cutoff
    << ", \"max_ee_neighbors\": " << network.fir_nodusformer.max_ee_neighbors
    << ", \"max_en_neighbors\": " << network.fir_nodusformer.max_en_neighbors
    << ", \"use_register_jastrow\": " << (network.fir_nodusformer.use_register_jastrow ? "true" : "false")
    << ", \"num_registers\": " << network.fir_nodusformer.num_registers
    << ", \"register_dim\": " << network.fir_nodusformer.register_dim
    << ", \"register_mlp_dim\": " << network.fir_nodusformer.register_mlp_dim
    << ", \"mlp_hidden_dims\": [";
  for (std::size_t i = 0; i < network.fir_nodusformer.mlp_hidden_dims.size(); ++i) {
    o << (i ? ", " : "") << network.fir_nodusformer.mlp_hidden_dims[i];
  }
  o << "], \"dense_steps\": ";
  if (network.fir_nodusformer.dense_steps) {
    o << "[";
    const auto& steps = *network.fir_nodusformer.dense_steps;
    for (std::size_t i = 0; i < steps.size(); ++i) o << (i ? ", " : "") << steps[i];
    o << "]";
  } else o << "null";
  o << "},\n";
  o << "    \"symmetry_projection\": ";
  write_symmetry_subconfig_json(o, network.symmetry_projection);
  o << "\n  },\n";

  o << "  \"optim\": {\n";
  o << "    \"objective\": " << json_escape(optim.objective)
    << ", \"iterations\": " << optim.iterations
    << ", \"optimizer\": " << json_escape(optim.optimizer)
    << ", \"clip_local_energy\": " << optim.clip_local_energy
    << ", \"clip_local_energy_late\": " << optim.clip_local_energy_late
    << ", \"clip_ramp_start\": " << optim.clip_ramp_start
    << ", \"clip_median\": " << (optim.clip_median ? "true" : "false")
    << ", \"center_at_clip\": " << (optim.center_at_clip ? "true" : "false")
    << ", \"reset_if_nan\": " << (optim.reset_if_nan ? "true" : "false")
    << ", \"ema_decay\": " << optim.ema_decay
    << ", \"ema_start_step\": " << optim.ema_start_step
    << ", \"spin_energy\": " << optim.spin_energy
    << ", \"restore_warmup_steps\": " << optim.restore_warmup_steps
    << ", \"init_warmup_steps\": " << optim.init_warmup_steps
    << ", \"det_gauge_recenter_every\": " << optim.det_gauge_recenter_every
    << ", \"det_log_weight_floor\": " << optim.det_log_weight_floor
    << ", \"det_log_weight_pull\": " << optim.det_log_weight_pull
    << ", \"det_log_weight_warmup_steps\": " << optim.det_log_weight_warmup_steps
    << ", \"det_homeostat_floor\": " << optim.det_homeostat_floor
    << ", \"det_homeostat_rate\": " << optim.det_homeostat_rate
    << ", \"det_homeostat_max_step\": " << optim.det_homeostat_max_step
    << ", \"det_homeostat_stop_step\": " << optim.det_homeostat_stop_step
    << ", \"det_mitosis_every\": " << optim.det_mitosis_every
    << ", \"det_mitosis_min_prob\": " << optim.det_mitosis_min_prob
    << ", \"det_mitosis_noise\": " << optim.det_mitosis_noise
    << ", \"det_mitosis_max_per_event\": " << optim.det_mitosis_max_per_event
    << ", \"det_mitosis_stop_step\": " << optim.det_mitosis_stop_step << ",\n";
  o << "    \"lr\": {\"rate\": " << optim.lr.rate << ", \"decay\": " << optim.lr.decay
    << ", \"delay\": " << optim.lr.delay << "},\n";
  o << "    \"kfac\": {\"damping\": " << optim.kfac.damping << ", \"l2_reg\": " << optim.kfac.l2_reg
    << ", \"momentum\": " << optim.kfac.momentum << ", \"norm_constraint\": " << optim.kfac.norm_constraint
    << ", \"cov_ema_decay\": " << optim.kfac.cov_ema_decay << ", \"invert_every\": " << optim.kfac.invert_every
    << ", \"center_diag\": " << (optim.kfac.center_diag ? "true" : "false") << "},\n";
  o << "    \"spring\": {\"mu\": " << optim.spring.momentum.mu
    << ", \"mu_init\": " << optim.spring.momentum.mu_init
    << ", \"mu_warmup_steps\": " << optim.spring.momentum.warmup_steps
    << ", \"damping\": " << optim.spring.damping.damping
    << ", \"damping_mode\": " << json_escape(damping_mode_str(optim.spring.damping.mode))
    << ", \"precond_power\": " << optim.spring.precond.beta
    << ", \"precond_ema_decay\": " << optim.spring.precond.ema_decay
    << ", \"precond_eps\": " << optim.spring.precond.eps
    << ", \"norm_constraint\": " << optim.spring.norm_constraint
    << ", \"gram_mode\": " << json_escape(gram_mode_str(optim.spring.gram.mode))
    << ", \"nystrom_rank\": " << optim.spring.gram.nystrom_rank
    << ", \"mean_score_weight\": " << optim.spring.gram.mean_score_weight
    << ", \"weight_decay\": " << optim.spring.weight_decay
    << ", \"weight_decay_mode\": " << json_escape(wd_mode_str(optim.spring.weight_decay_mode))
    << ", \"rnc_order\": " << optim.spring.rnc.order
    << ", \"rnc_k3_tangent_rotation\": " << (optim.spring.rnc.k3_tangent_rotation ? "true" : "false") << "},\n";
  o << "    \"kspring\": {\"subsample_size\": " << optim.kspring.subsample_size
    << ", \"alpha\": " << optim.kspring.alpha.alpha
    << ", \"damping\": " << optim.kspring.damping.damping
    << ", \"disjoint_grad\": " << (optim.kspring.disjoint_grad ? "true" : "false")
    << ", \"rnc_order\": " << optim.kspring.rnc.order << "},\n";
  o << "    \"ekspring\": {\"subsample_size\": " << optim.ekspring.subsample_size
    << ", \"subsample_mode\": "
    << json_escape(optim.ekspring.subsample_mode == SubsampleMode::Contiguous ? "contiguous" : "jittered_stratified")
    << ", \"alpha\": " << optim.ekspring.alpha.alpha
    << ", \"damping\": " << optim.ekspring.damping.damping
    << ", \"min_damping\": " << optim.ekspring.damping.damping_min
    << ", \"max_damping\": " << optim.ekspring.damping.damping_max
    << ", \"damping_mode\": " << json_escape(damping_mode_str(optim.ekspring.damping.mode))
    << ", \"damping_decay\": " << optim.ekspring.damping.damping_decay
    << ", \"damping_delay\": " << optim.ekspring.damping.damping_delay
    << ", \"lr_damping_coscale\": " << optim.ekspring.lr_damping_coscale
    << ", \"damping_noise_floor_scale\": " << optim.ekspring.damping_noise_floor_scale
    << ", \"use_ekfac\": " << (optim.ekspring.use_ekfac ? "true" : "false")
    << ", \"ekfac_mode\": " << json_escape(ekfac_mode_str(optim.ekspring.ekfac_mode))
    << ", \"centered_shrink_tau\": " << optim.ekspring.centered_shrink_tau
    << ", \"center_diag\": " << (optim.ekspring.center_diag ? "true" : "false")
    << ", \"use_pi_damping\": " << (optim.ekspring.use_pi_damping ? "true" : "false")
    << ", \"diag_raw_ekfac\": " << (optim.ekspring.diag_raw_ekfac ? "true" : "false")
    << ", \"envelope_pi_damping_mult\": " << optim.ekspring.envelope_pi_damping_mult
    << ", \"envelope_sigma_damping_mult\": " << optim.ekspring.envelope_sigma_damping_mult
    << ", \"det_weights_damping_mult\": " << optim.ekspring.det_weights_damping_mult
    << ", \"lowrank_v_damping_mult\": " << optim.ekspring.lowrank_v_damping_mult
    << ", \"det_weights_wd\": " << optim.ekspring.det_weights_wd
    << ", \"use_oos_trust_region\": " << (optim.ekspring.use_oos_trust_region ? "true" : "false")
    << ", \"oos_subsample_size\": " << optim.ekspring.oos_subsample_size
    << ", \"oos_fs_scale\": " << optim.ekspring.oos_fs_scale
    << ", \"eig_update_every\": " << optim.ekspring.eig_update_every
    << ", \"cov_update_every\": " << optim.ekspring.cov_update_every
    << ", \"cov_warmup_steps\": " << optim.ekspring.cov_warmup_steps
    << ", \"momentum\": " << optim.ekspring.momentum.mu
    << ", \"momentum_init\": " << optim.ekspring.momentum.mu_init
    << ", \"momentum_warmup\": " << optim.ekspring.momentum.warmup_steps
    << ", \"momentum_gain_mode\": "
    << json_escape(optim.ekspring.momentum_gain_mode == MomentumGainMode::UnitEma
                       ? "unit_ema"
                       : (optim.ekspring.momentum_gain_mode == MomentumGainMode::Calibrated
                              ? "calibrated"
                              : "ema"))
    << ", \"anti_windup_factor\": " << optim.ekspring.anti_windup_factor
    << ", \"norm_constraint\": " << optim.ekspring.norm_anneal.nc_init
    << ", \"norm_constraint_min\": " << optim.ekspring.norm_anneal.nc_min
    << ", \"norm_constraint_anneal_steps\": " << optim.ekspring.norm_anneal.anneal_steps
    << ", \"use_geodesic\": " << (optim.ekspring.use_geodesic ? "true" : "false")
    << ", \"geodesic_max_ratio\": " << optim.ekspring.geodesic_max_ratio
    << ", \"geodesic_warmup_steps\": " << optim.ekspring.geodesic_warmup_steps
    << ", \"geodesic_full_batch_vjp\": " << (optim.ekspring.geodesic_full_batch_vjp ? "true" : "false")
    << ", \"geodesic_vjp_batch_size\": " << optim.ekspring.geodesic_vjp_batch_size
    << ", \"geodesic_self_curvature\": " << (optim.ekspring.geodesic_self_curvature ? "true" : "false")
    << ", \"geodesic_compare_tangent\": " << (optim.ekspring.geodesic_compare_tangent ? "true" : "false")
    << ", \"geodesic_min_fs_norm\": " << optim.ekspring.geodesic_min_fs_norm
    << ", \"geodesic_clip_mad\": " << optim.ekspring.geodesic_clip_mad
    << ", \"geodesic_damping\": " << optim.ekspring.geodesic_damping
    << ", \"geodesic_oos_guard\": " << (optim.ekspring.geodesic_oos_guard ? "true" : "false")
    << ", \"adaptive_fs_tr\": " << (optim.ekspring.adaptive_fs_tr ? "true" : "false")
    << ", \"adaptive_fs_nc_min\": " << optim.ekspring.adaptive_fs_nc_min
    << ", \"adaptive_fs_nc_max\": " << optim.ekspring.adaptive_fs_nc_max
    << ", \"adaptive_fs_target_defect\": " << optim.ekspring.adaptive_fs_target_defect
    << ", \"adaptive_fs_min_ess\": " << optim.ekspring.adaptive_fs_min_ess
    << ", \"adaptive_fs_grow\": " << optim.ekspring.adaptive_fs_grow
    << ", \"adaptive_fs_shrink\": " << optim.ekspring.adaptive_fs_shrink
    << ", \"geodesic_guard\": "
    << ((optim.ekspring.geodesic_guard.min_ess > 0.0 ||
         optim.ekspring.geodesic_guard.max_defect > 0.0) ? "true" : "false")
    << ", \"centered_marginal_kfac\": " << (optim.ekspring.centered_marginal_kfac ? "true" : "false")
    << ", \"ring_slots\": " << optim.ekspring.ring_slots
    << ", \"ring_decay\": " << optim.ekspring.ring_decay
    << ", \"ring_geodesic_sigma_fs\": " << optim.ekspring.ring_geodesic_sigma_fs
    << ", \"ring_reset_fs_norm\": " << optim.ekspring.ring_reset_fs_norm
    << ", \"ring_vram_budget_gib\": " << optim.ekspring.ring_vram_budget_gib << "},\n";
  o << "    \"res\": {\"k\": " << optim.res.rnc_order
    << ", \"r\": " << optim.res.subsample_size
    << ", \"h\": " << optim.res.ring_slots
    << ", \"ck_ekfac\": " << (optim.res.ck_ekfac ? "true" : "false")
    << ", \"subsample_mode\": "
    << json_escape(optim.res.subsample_mode == SubsampleMode::Contiguous ? "contiguous" : "jittered_stratified")
    << ", \"alpha\": " << optim.res.alpha.alpha
    << ", \"damping\": " << optim.res.damping.damping
    << ", \"min_damping\": " << optim.res.damping.damping_min
    << ", \"damping_mode\": " << json_escape(damping_mode_str(optim.res.damping.mode))
    << ", \"damping_decay\": " << optim.res.damping.damping_decay
    << ", \"damping_delay\": " << optim.res.damping.damping_delay
    << ", \"l2_reg\": " << optim.res.l2_reg
    << ", \"use_ekfac\": " << (optim.res.use_ekfac ? "true" : "false")
    << ", \"ekfac_mode\": " << json_escape(ekfac_mode_str(optim.res.ekfac_mode))
    << ", \"centered_shrink_tau\": " << optim.res.centered_shrink_tau
    << ", \"use_pi_damping\": " << (optim.res.use_pi_damping ? "true" : "false")
    << ", \"cov_ema_decay\": " << optim.res.cov_ema_decay
    << ", \"ekfac_ema_decay\": " << optim.res.ekfac_ema_decay
    << ", \"eig_update_every\": " << optim.res.eig_update_every
    << ", \"cov_update_every\": " << optim.res.cov_update_every
    << ", \"cov_warmup_steps\": " << optim.res.cov_warmup_steps
    << ", \"momentum\": " << optim.res.momentum.mu
    << ", \"momentum_init\": " << optim.res.momentum.mu_init
    << ", \"momentum_warmup\": " << optim.res.momentum.warmup_steps
    << ", \"momentum_gain_mode\": "
    << json_escape(optim.res.momentum_gain_mode == MomentumGainMode::UnitEma
                       ? "unit_ema"
                       : (optim.res.momentum_gain_mode == MomentumGainMode::Calibrated
                              ? "calibrated"
                              : "ema"))
    << ", \"constrain_momentum\": " << (optim.res.constrain_momentum ? "true" : "false")
    << ", \"anti_windup_factor\": " << optim.res.anti_windup_factor
    << ", \"disjoint_grad\": " << (optim.res.disjoint_grad ? "true" : "false")
    << ", \"norm_constraint\": " << optim.res.norm_anneal.nc_init
    << ", \"norm_constraint_min\": " << optim.res.norm_anneal.nc_min
    << ", \"norm_constraint_anneal_steps\": " << optim.res.norm_anneal.anneal_steps
    << ", \"use_oos_trust_region\": " << (optim.res.use_oos_trust_region ? "true" : "false")
    << ", \"oos_subsample_size\": " << optim.res.oos_subsample_size
    << ", \"oos_fs_scale\": " << optim.res.oos_fs_scale
    << ", \"geodesic_max_ratio\": " << optim.res.geodesic_max_ratio
    << ", \"geodesic_warmup_steps\": " << optim.res.geodesic_warmup_steps
    << ", \"geodesic_full_batch_vjp\": " << (optim.res.geodesic_full_batch_vjp ? "true" : "false")
    << ", \"geodesic_vjp_batch_size\": " << optim.res.geodesic_vjp_batch_size
    << ", \"geodesic_self_curvature\": " << (optim.res.geodesic_self_curvature ? "true" : "false")
    << ", \"geodesic_compare_tangent\": " << (optim.res.geodesic_compare_tangent ? "true" : "false")
    << ", \"geodesic_min_fs_norm\": " << optim.res.geodesic_min_fs_norm
    << ", \"geodesic_clip_mad\": " << optim.res.geodesic_clip_mad
    << ", \"geodesic_damping\": " << optim.res.geodesic_damping
    << ", \"geodesic_oos_guard\": " << (optim.res.geodesic_oos_guard ? "true" : "false")
    << ", \"adaptive_fs_tr\": " << (optim.res.adaptive_fs_tr ? "true" : "false")
    << ", \"adaptive_fs_nc_min\": " << optim.res.adaptive_fs_nc_min
    << ", \"adaptive_fs_nc_max\": " << optim.res.adaptive_fs_nc_max
    << ", \"adaptive_fs_target_defect\": " << optim.res.adaptive_fs_target_defect
    << ", \"adaptive_fs_min_ess\": " << optim.res.adaptive_fs_min_ess
    << ", \"adaptive_fs_grow\": " << optim.res.adaptive_fs_grow
    << ", \"adaptive_fs_shrink\": " << optim.res.adaptive_fs_shrink
    << ", \"geodesic_guard\": "
    << ((optim.res.geodesic_guard.min_ess > 0.0 ||
         optim.res.geodesic_guard.max_defect > 0.0) ? "true" : "false")
    << ", \"ring_decay\": " << optim.res.ring_decay
    << ", \"ring_geodesic_sigma_fs\": " << optim.res.ring_geodesic_sigma_fs
    << ", \"ring_reset_fs_norm\": " << optim.res.ring_reset_fs_norm
    << ", \"ring_vram_budget_gib\": " << optim.res.ring_vram_budget_gib
    << ", \"weight_decay\": " << optim.res.weight_decay
    << ", \"weight_decay_mode\": " << json_escape(wd_mode_str(optim.res.weight_decay_mode))
    << ", \"mean_score_weight\": " << optim.res.mean_score_weight
    << ", \"diag_raw_ekfac\": " << (optim.res.diag_raw_ekfac ? "true" : "false")
    << ", \"envelope_pi_damping_mult\": " << optim.res.envelope_pi_damping_mult
    << ", \"envelope_sigma_damping_mult\": " << optim.res.envelope_sigma_damping_mult
    << ", \"det_weights_damping_mult\": " << optim.res.det_weights_damping_mult
    << ", \"lowrank_v_damping_mult\": " << optim.res.lowrank_v_damping_mult
    << ", \"det_weights_wd\": " << optim.res.det_weights_wd << "},\n";
  o << "    \"adam_ekspring\": {\"b1\": " << optim.adam_ekspring.b1
    << ", \"b2\": " << optim.adam_ekspring.b2
    << ", \"eps_rel\": " << optim.adam_ekspring.eps_rel
    << ", \"q_max\": " << optim.adam_ekspring.q_max
    << ", \"rho_0\": " << optim.adam_ekspring.rho_0
    << ", \"rho_ema_decay\": " << optim.adam_ekspring.rho_ema_decay
    << ", \"adam_damping\": " << optim.adam_ekspring.adam_damping
    << ", \"fs_scale\": " << optim.adam_ekspring.fs_scale
    << ", \"oos_fs_scale_adam\": " << optim.adam_ekspring.oos_fs_scale_adam
    << ", \"progressive\": " << (optim.adam_ekspring.progressive ? "true" : "false") << "},\n";
  o << "    \"robust\": {\"ps_clip\": " << (optim.robust.ps_clip ? "true" : "false")
    << ", \"ps_clip_c_o\": " << optim.robust.ps_clip_c_o
    << ", \"ps_clip_c_e\": " << optim.robust.ps_clip_c_e
    << ", \"ps_clip_ess_min\": " << optim.robust.ps_clip_ess_min
    << ", \"ms_sr\": " << (optim.robust.ms_sr ? "true" : "false")
    << ", \"ms_sr_k\": " << optim.robust.ms_sr_k
    << ", \"ms_sr_lambda_min\": " << optim.robust.ms_sr_lambda_min
    << ", \"ms_sr_use_gcv\": " << (optim.robust.ms_sr_use_gcv ? "true" : "false")
    << ", \"prime_momentum\": " << (optim.robust.prime_momentum ? "true" : "false")
    << ", \"prime_c0\": " << optim.robust.prime_c0
    << ", \"prime_mu_max\": " << optim.robust.prime_mu_max
    << ", \"prime_beta\": " << optim.robust.prime_beta
    << ", \"prime_restart_cos\": " << optim.robust.prime_restart_cos
    << ", \"prime_restart_factor\": " << optim.robust.prime_restart_factor
    << ", \"fs_sgld\": " << (optim.robust.fs_sgld ? "true" : "false")
    << ", \"fs_sgld_sigma0\": " << optim.robust.fs_sgld_sigma0
    << ", \"fs_sgld_max_radius\": " << optim.robust.fs_sgld_max_radius
    << ", \"fs_sgld_polish_frac\": " << optim.robust.fs_sgld_polish_frac
    << ", \"fs_sgld_seed\": " << optim.robust.fs_sgld_seed
    << ", \"sgdr_cycles\": " << optim.robust.sgdr_cycles
    << ", \"sgdr_cycle_mult\": " << optim.robust.sgdr_cycle_mult
    << ", \"sgdr_lr_min_ratio\": " << optim.robust.sgdr_lr_min_ratio
    << ", \"sgdr_reset_velocity\": " << (optim.robust.sgdr_reset_velocity ? "true" : "false")
    << ", \"sgdr_best_restore\": " << (optim.robust.sgdr_best_restore ? "true" : "false")
    << ", \"sgdr_ema_alpha\": " << optim.robust.sgdr_ema_alpha
    << ", \"sgdr_eval_warmup\": " << optim.robust.sgdr_eval_warmup
    << ", \"total_iterations\": " << optim.robust.total_iterations << "},\n";
  {
    const auto& so = optim.second_order;
    o << "    \"second_order\": {\"cs_tr\": " << (so.cs_tr ? "true" : "false")
      << ", \"cs_every\": " << so.cs_every
      << ", \"cs_warmup_steps\": " << so.cs_warmup_steps
      << ", \"cs_ess_min\": " << so.cs_ess_min
      << ", \"cs_ucb_kappa\": " << so.cs_ucb_kappa
      << ", \"cs_nc_min\": " << so.cs_nc_min
      << ", \"cs_nc_max\": " << so.cs_nc_max
      << ", \"cs_damping_min\": " << so.cs_damping_min
      << ", \"cs_damping_max\": " << so.cs_damping_max
      << ", \"cs_damping_factor\": " << so.cs_damping_factor
      << ", \"cs_use_scale_candidates\": " << (so.cs_use_scale_candidates ? "true" : "false")
      << ", \"slm\": " << (so.slm ? "true" : "false")
      << ", \"slm_every\": " << so.slm_every
      << ", \"slm_dim\": " << so.slm_dim
      << ", \"slm_fd_eps\": " << so.slm_fd_eps
      << ", \"slm_log_psi_fd_eps\": " << so.slm_log_psi_fd_eps
      << ", \"slm_diag_shift\": " << so.slm_diag_shift
      << ", \"slm_shift_min\": " << so.slm_shift_min
      << ", \"slm_shift_max\": " << so.slm_shift_max
      << ", \"slm_xi\": " << so.slm_xi
      << ", \"slm_max_radius\": " << so.slm_max_radius
      << ", \"slm_ess_min\": " << so.slm_ess_min
      << ", \"slm_ucb_kappa\": " << so.slm_ucb_kappa
      << ", \"slm_mad_clip\": " << so.slm_mad_clip
      << ", \"slm_svd_tol\": " << so.slm_svd_tol
      << ", \"slm_warmup_steps\": " << so.slm_warmup_steps << "},\n";
  }
  o << "    \"basis_anchor\": {\"enabled\": " << (optim.basis_anchor.enabled ? "true" : "false")
    << ", \"target_state\": " << optim.basis_anchor.target_state
    << ", \"anchor_batch_size\": " << optim.basis_anchor.anchor_batch_size
    << ", \"pretrain_orbital_iterations\": " << optim.basis_anchor.pretrain_orbital_iterations
    << ", \"pretrain_iterations\": " << optim.basis_anchor.pretrain_iterations
    << ", \"clip_overlap\": " << optim.basis_anchor.clip_overlap << "},\n";
  o << "    \"maxmin_anchor\": {\"enabled\": " << (optim.maxmin_anchor.enabled ? "true" : "false")
    << ", \"subspace_dim\": " << optim.maxmin_anchor.subspace_dim
    << ", \"num_targets\": " << optim.maxmin_anchor.num_targets
    << ", \"penalty_weight\": " << optim.maxmin_anchor.penalty_weight << "},\n";
  {
    const auto& ch = optim.core_hole;
    o << "    \"core_hole\": {\"enabled\": " << (ch.enabled ? "true" : "false")
      << ", \"atom\": " << ch.atom
      << ", \"spin\": " << ch.spin
      << ", \"lam\": " << ch.lam
      << ", \"lam_init\": " << ch.lam_init
      << ", \"ramp_steps\": " << ch.ramp_steps
      << ", \"num_electrons\": " << ch.num_electrons
      << ", \"estimator\": " << json_escape(ch.estimator)
      << ", \"num_samples\": " << ch.num_samples
      << ", \"antithetic\": " << (ch.antithetic ? "true" : "false")
      << ", \"num_radial\": " << ch.num_radial
      << ", \"num_angular\": " << ch.num_angular
      << ", \"quadrature_scale\": " << ch.quadrature_scale
      << ", \"sample_electrons\": " << ch.sample_electrons
      << ", \"ht_eps\": " << ch.ht_eps
      << ", \"eval_deterministic_electrons\": " << (ch.eval_deterministic_electrons ? "true" : "false")
      << ", \"proposal_power\": " << ch.proposal_power
      << ", \"proposal_components\": " << ch.proposal_components
      << ", \"proposal_broad_weight\": " << ch.proposal_broad_weight
      << ", \"log_ratio_clip\": " << ch.log_ratio_clip
      << ", \"chi_source\": " << json_escape(ch.chi_source)
      << ", \"chi_file\": " << json_escape(ch.chi_file)
      << ", \"basis\": " << json_escape(ch.basis)
      << ", \"pretrain_delta_scf\": " << (ch.pretrain_delta_scf ? "true" : "false") << "},\n";
  }
  {
    const auto& lc = optim.landscape;
    o << "    \"landscape\": {\"tempered_mcmc\": " << (lc.tempered_mcmc ? "true" : "false")
      << ", \"alpha_init\": " << lc.alpha_init
      << ", \"alpha_min\": " << lc.alpha_min
      << ", \"ess_target_start\": " << lc.ess_target_start
      << ", \"ess_target_end\": " << lc.ess_target_end
      << ", \"alpha_anneal_frac\": " << lc.alpha_anneal_frac
      << ", \"alpha_ctrl_gain\": " << lc.alpha_ctrl_gain
      << ", \"logw_clip\": " << lc.logw_clip
      << ", \"homotopy\": " << (lc.homotopy ? "true" : "false")
      << ", \"vee_scale_init\": " << lc.vee_scale_init
      << ", \"vee_soft_eps_init\": " << lc.vee_soft_eps_init
      << ", \"homotopy_frac\": " << lc.homotopy_frac
      << ", \"off_policy_steps\": " << lc.off_policy_steps
      << ", \"off_policy_ess_min\": " << lc.off_policy_ess_min
      << ", \"off_policy_kl_max\": " << lc.off_policy_kl_max
      << ", \"off_policy_logr_clip\": " << lc.off_policy_logr_clip
      << ", \"off_policy_se_mult\": " << lc.off_policy_se_mult
      << ", \"adaptive_rejuv_fs_thresh\": " << lc.adaptive_rejuv_fs_thresh
      << ", \"adaptive_rejuv_extra_steps\": " << lc.adaptive_rejuv_extra_steps
      << ", \"ema_eval_every\": " << lc.ema_eval_every << "},\n";
  }
  {
    const auto& r2 = optim.round2;
    o << "    \"round2\": {\"history_len\": " << r2.history_len
      << ", \"history_gamma\": " << r2.history_gamma
      << ", \"history_sigma_fs\": " << r2.history_sigma_fs
      << ", \"gauge_weight\": " << r2.gauge_weight
      << ", \"pt_rungs\": " << r2.pt_rungs
      << ", \"pt_gamma_init\": " << r2.pt_gamma_init
      << ", \"pt_gamma_min\": " << r2.pt_gamma_min
      << ", \"pt_target_swap\": " << r2.pt_target_swap
      << ", \"pt_ctrl_gain\": " << r2.pt_ctrl_gain
      << ", \"pt_anneal_frac\": " << r2.pt_anneal_frac
      << ", \"pt_logw_clip\": " << r2.pt_logw_clip
      << ", \"two_way_damping\": " << (r2.two_way_damping ? "true" : "false")
      << ", \"damping_min\": " << r2.damping_min
      << ", \"damping_max\": " << r2.damping_max
      << ", \"snr_trust_region\": " << (r2.snr_trust_region ? "true" : "false")
      << ", \"nc_min\": " << r2.nc_min
      << ", \"nc_max\": " << r2.nc_max
      << ", \"snr_c_lo\": " << r2.snr_c_lo
      << ", \"snr_c_hi\": " << r2.snr_c_hi
      << ", \"snr_oos_cap\": " << r2.snr_oos_cap
      << ", \"snr_polish_frac\": " << r2.snr_polish_frac
      << ", \"snr_warmup_steps\": " << r2.snr_warmup_steps
      << ", \"total_iterations\": " << r2.total_iterations << "},\n";
  }
  {
    const auto& lf = optim.lifecycle;
    o << "    \"lifecycle\": {\"enabled\": " << (lf.enabled ? "true" : "false")
      << ", \"probe_steps\": " << lf.probe_steps
      << ", \"steady_vpe_thresh\": " << lf.steady_vpe_thresh
      << ", \"steady_fs_thresh\": " << lf.steady_fs_thresh
      << ", \"probe_steady_fs_thresh\": " << lf.probe_steady_fs_thresh
      << ", \"descent_rel_vpe_thresh\": " << lf.descent_rel_vpe_thresh
      << ", \"descent_rel_vpe_ratio\": " << lf.descent_rel_vpe_ratio
      << ", \"steady_vpe_ratio_min\": " << lf.steady_vpe_ratio_min
      << ", \"steady_cos_max\": " << lf.steady_cos_max
      << ", \"allow_homotopy\": " << (lf.allow_homotopy ? "true" : "false")
      << ", \"homotopy_min_electrons\": " << lf.homotopy_min_electrons
      << ", \"homotopy_max_vpe\": " << lf.homotopy_max_vpe
      << ", \"homotopy_vee_scale_init\": " << lf.homotopy_vee_scale_init
      << ", \"escape_frac\": " << lf.escape_frac
      << ", \"escape_min_steps\": " << lf.escape_min_steps
      << ", \"escape_max_steps\": " << lf.escape_max_steps
      << ", \"min_descent_steps\": " << lf.min_descent_steps
      << ", \"max_descent_dwell_steps\": " << lf.max_descent_dwell_steps
      << ", \"steady_confirm_steps\": " << lf.steady_confirm_steps
      << ", \"steady_min_remaining_steps\": " << lf.steady_min_remaining_steps
      << ", \"descent_damping_min\": " << lf.descent_damping_min
      << ", \"descent_damping_max\": " << lf.descent_damping_max
      << ", \"descent_nc_min\": " << lf.descent_nc_min
      << ", \"descent_nc_max\": " << lf.descent_nc_max
      << ", \"history_len\": " << lf.history_len
      << ", \"history_vram_budget_gib\": " << lf.history_vram_budget_gib
      << ", \"history_gamma\": " << lf.history_gamma
      << ", \"history_sigma_fs\": " << lf.history_sigma_fs
      << ", \"history_gauge_weight\": " << lf.history_gauge_weight
      << ", \"history_alpha_target\": " << lf.history_alpha_target
      << ", \"alpha_ramp_steps\": " << lf.alpha_ramp_steps
      << ", \"steady_damping_min\": " << lf.steady_damping_min
      << ", \"steady_damping_max\": " << lf.steady_damping_max
      << ", \"steady_nc_min\": " << lf.steady_nc_min
      << ", \"steady_nc_max\": " << lf.steady_nc_max
      << ", \"min_steady_steps\": " << lf.min_steady_steps
      << ", \"max_steady_dwell_steps\": " << lf.max_steady_dwell_steps
      << ", \"downshift_grace_steps\": " << lf.downshift_grace_steps
      << ", \"downshift_confirm_steps\": " << lf.downshift_confirm_steps
      << ", \"downshift_vpe_mult\": " << lf.downshift_vpe_mult
      << ", \"downshift_fs_mult\": " << lf.downshift_fs_mult
      << ", \"plateau_downshift_vpe_mult\": " << lf.plateau_downshift_vpe_mult
      << ", \"allow_plateau_break\": " << (lf.allow_plateau_break ? "true" : "false")
      << ", \"plateau_window\": " << lf.plateau_window
      << ", \"plateau_z\": " << lf.plateau_z
      << ", \"max_plateau_bursts\": " << lf.max_plateau_bursts
      << ", \"plateau_burst_frac\": " << lf.plateau_burst_frac
      << ", \"plateau_burst_min_steps\": " << lf.plateau_burst_min_steps
      << ", \"plateau_burst_max_steps\": " << lf.plateau_burst_max_steps
      << ", \"temp_alpha_init\": " << lf.temp_alpha_init
      << ", \"temp_alpha_min\": " << lf.temp_alpha_min
      << ", \"temp_ess_start\": " << lf.temp_ess_start
      << ", \"temp_ess_end\": " << lf.temp_ess_end
      << ", \"temp_anneal_frac\": " << lf.temp_anneal_frac
      << ", \"temp_ctrl_gain\": " << lf.temp_ctrl_gain
      << ", \"temp_logw_clip\": " << lf.temp_logw_clip
      << ", \"polish_frac\": " << lf.polish_frac
      << ", \"polish_min_steps\": " << lf.polish_min_steps
      << ", \"polish_hist_vpe_max\": " << lf.polish_hist_vpe_max
      << ", \"polish_hist_fs_max\": " << lf.polish_hist_fs_max
      << ", \"polish_lr_min_ratio\": " << lf.polish_lr_min_ratio
      << ", \"use_ps_clip\": " << (lf.use_ps_clip ? "true" : "false")
      << ", \"ps_clip_min_electrons\": " << lf.ps_clip_min_electrons
      << ", \"ps_clip_c_o\": " << lf.ps_clip_c_o
      << ", \"ps_clip_c_e\": " << lf.ps_clip_c_e
      << ", \"total_iterations\": " << lf.total_iterations << "},\n";
  }
  o << "    \"symmetry\": ";
  write_symmetry_subconfig_json(o, optim.symmetry);
  o << "\n  },\n";

  o << "  \"log\": {\"stats_frequency\": " << log.stats_frequency
    << ", \"save_frequency\": " << log.save_frequency
    << ", \"save_path\": " << json_escape(log.save_path)
    << ", \"restore_path\": " << json_escape(log.restore_path) << "},\n";
  o << "  \"pretrain\": {\"method\": " << json_escape(pretrain.method)
    << ", \"iterations\": " << pretrain.iterations
    << ", \"basis\": " << json_escape(pretrain.basis)
    << ", \"scf_fraction\": " << pretrain.scf_fraction
    << ", \"optimizer\": " << json_escape(pretrain.optimizer)
    << ", \"lr\": " << pretrain.lr << "},\n";
  o << "  \"observables\": {\"s2\": " << (observables.s2 ? "true" : "false")
    << ", \"dipole\": " << (observables.dipole ? "true" : "false")
    << ", \"density\": " << (observables.density ? "true" : "false")
    << ", \"breit_pauli\": " << (observables.breit_pauli ? "true" : "false")
    << ", \"breit_pauli_width\": " << observables.breit_pauli_width
    << ", \"spin_orbit\": " << (observables.spin_orbit ? "true" : "false")
    << ", \"spin_orbit_center\": ";
  if (observables.has_spin_orbit_center) {
    o << "[" << observables.spin_orbit_center[0] << ", " << observables.spin_orbit_center[1]
      << ", " << observables.spin_orbit_center[2] << "]";
  } else {
    o << "null";
  }
  o << ", \"zora_scaled\": " << (observables.zora_scaled ? "true" : "false")
    << ", \"bp_so_2e\": " << (observables.bp_so_2e ? "true" : "false")
    << ", \"bp_so_2e_width\": " << observables.bp_so_2e_width
    << ", \"symmetry\": ";
  write_symmetry_subconfig_json(o, observables.symmetry);
  o << "},\n";
  o << "  \"debug\": {\"deterministic\": " << (debug.deterministic ? "true" : "false")
    << ", \"check_nan\": " << (debug.check_nan ? "true" : "false") << "}\n";
  o << "}\n";
  return o.str();
}

FermiNetConfig FermiNetConfig::from_json(const std::string& json_text) {
  FermiNetConfig cfg;
  JsonParser parser(json_text);
  JsonVal root = parser.parse();
  walk_json_tree(cfg, "", root);
  cfg.sync_subconfigs();
  return cfg;
}

FermiNetConfig FermiNetConfig::load_json_file(const std::string& path) {
  std::ifstream ifs(path);
  if (!ifs) throw std::runtime_error("Cannot open JSON config file: " + path);
  std::ostringstream ss;
  ss << ifs.rdbuf();
  return from_json(ss.str());
}

void FermiNetConfig::save_json_file(const std::string& path) const {
  std::ofstream ofs(path, std::ios::trunc);
  if (!ofs) throw std::runtime_error("Cannot write JSON config file: " + path);
  ofs << to_json();
}

void FermiNetConfig::apply_cli_override(const std::string& key_eq_value) {
  const std::size_t eq = key_eq_value.find('=');
  if (eq == std::string::npos) {
    throw std::invalid_argument("Expected key=value in CLI override: " + key_eq_value);
  }
  std::string key = key_eq_value.substr(0, eq);
  const std::string val = key_eq_value.substr(eq + 1);
  if (key.rfind("--config.", 0) == 0) {
    key = key.substr(9);
  } else if (key.rfind("--", 0) == 0) {
    key = key.substr(2);
  }
  apply_scalar_path(*this, key, val);
  sync_subconfigs();
}

void FermiNetConfig::apply_cli_args(int argc, const char* const* argv) {
  for (int i = 1; i < argc; ++i) {
    const std::string arg(argv[i]);
    if (arg.rfind("--config=", 0) == 0) {
      *this = load_json_file(arg.substr(9));
    } else if (arg.find('=') != std::string::npos && arg.rfind("--", 0) == 0) {
      apply_cli_override(arg);
    }
  }
}

// =============================================================================
// Built-In Presets for All 20 Benchmark Config Modules (`ferminet/configs/*`)
// =============================================================================

namespace presets {

FermiNetConfig make_atom(const std::string& symbol, int charge, int spin_override) {
  FermiNetConfig cfg;
  cfg.config_module = "ferminet.configs.atom";
  const ElementInfo& el = element_by_symbol(symbol);
  const int ne = el.atomic_number - charge;
  const int sp = spin_override >= 0 ? spin_override : (charge == 0 ? el.spin_config() : (ne % 2));
  cfg.system.charge = charge;
  cfg.system.spin = sp;
  cfg.system.electrons = {(ne + sp) / 2, (ne - sp) / 2};
  cfg.system.molecule = {Atom(symbol, el.atomic_number, {0.0, 0.0, 0.0})};
  cfg.sync_subconfigs();
  return cfg;
}

FermiNetConfig make_diatomic(const std::string& sym1, const std::string& sym2,
                             double bond_length, const std::string& units) {
  FermiNetConfig cfg;
  cfg.config_module = "ferminet.configs.diatomic";
  cfg.system.units = units;
  const ElementInfo& e1 = element_by_symbol(sym1);
  const ElementInfo& e2 = element_by_symbol(sym2);
  const int z_tot = e1.atomic_number + e2.atomic_number;
  const int sp = z_tot % 2;
  cfg.system.electrons = {(z_tot + sp) / 2, (z_tot - sp) / 2};
  cfg.system.molecule = {
      Atom(sym1, e1.atomic_number, {0.0, 0.0, -0.5 * bond_length}),
      Atom(sym2, e2.atomic_number, {0.0, 0.0, +0.5 * bond_length}),
  };
  cfg.sync_subconfigs();
  return cfg;
}

FermiNetConfig make_ch4() {
  FermiNetConfig cfg;
  cfg.config_module = "ferminet.configs.ch4";
  cfg.system.electrons = {5, 5};
  const double d = 1.18886;  // Tetrahedral C-H in Bohr (`r_CH = 2.059 Bohr -> d = r/sqrt(3)`)
  cfg.system.molecule = {
      Atom("C", 6, {0.0, 0.0, 0.0}),
      Atom("H", 1, {+d, +d, +d}),
      Atom("H", 1, {+d, -d, -d}),
      Atom("H", 1, {-d, +d, -d}),
      Atom("H", 1, {-d, -d, +d}),
  };
  cfg.sync_subconfigs();
  return cfg;
}

FermiNetConfig make_nh3() {
  FermiNetConfig cfg;
  cfg.config_module = "ferminet.configs.nh3";
  cfg.system.electrons = {5, 5};
  cfg.system.units = "bohr";
  cfg.system.molecule = {
      Atom("N", 7, {0.0, 0.0, 0.22013}),
      Atom("H", 1, {0.0, 1.77583, -0.51364}),
      Atom("H", 1, {1.53791, -0.88791, -0.51364}),
      Atom("H", 1, {-1.53791, -0.88791, -0.51364}),
  };
  cfg.sync_subconfigs();
  return cfg;
}

FermiNetConfig make_c2h4() {
  FermiNetConfig cfg;
  cfg.config_module = "ferminet.configs.c2h4";
  cfg.system.electrons = {8, 8};
  cfg.system.molecule = {
      Atom("C", 6, {0.0, 0.0, +1.26517}),
      Atom("C", 6, {0.0, 0.0, -1.26517}),
      Atom("H", 1, {0.0, +1.74365, +2.32889}),
      Atom("H", 1, {0.0, -1.74365, +2.32889}),
      Atom("H", 1, {0.0, +1.74365, -2.32889}),
      Atom("H", 1, {0.0, -1.74365, -2.32889}),
  };
  cfg.sync_subconfigs();
  return cfg;
}

FermiNetConfig make_hcl(double bond_length_bohr) {
  FermiNetConfig cfg = make_diatomic("H", "Cl", bond_length_bohr, "bohr");
  cfg.config_module = "ferminet.configs.hcl";
  cfg.system.electrons = {9, 9};
  return cfg;
}

FermiNetConfig make_h4(double radius_bohr, double angle_deg) {
  FermiNetConfig cfg;
  cfg.config_module = "ferminet.configs.h4";
  cfg.system.electrons = {2, 2};
  const double th = 0.5 * angle_deg * (3.14159265358979323846 / 180.0);
  const double x = radius_bohr * std::cos(th);
  const double y = radius_bohr * std::sin(th);
  cfg.system.molecule = {
      Atom("H", 1, {+x, +y, 0.0}),
      Atom("H", 1, {-x, +y, 0.0}),
      Atom("H", 1, {-x, -y, 0.0}),
      Atom("H", 1, {+x, -y, 0.0}),
  };
  cfg.sync_subconfigs();
  return cfg;
}

FermiNetConfig make_hn(int n_atoms, double bond_length_bohr) {
  FermiNetConfig cfg;
  cfg.config_module = "ferminet.configs.hn";
  const int na = (n_atoms + 1) / 2;
  const int nb = n_atoms - na;
  cfg.system.electrons = {na, nb};
  for (int i = 0; i < n_atoms; ++i) {
    cfg.system.molecule.emplace_back("H", 1, std::array<double, 3>{0.0, 0.0, i * bond_length_bohr});
  }
  cfg.sync_subconfigs();
  return cfg;
}

FermiNetConfig make_organic(const std::string& molecule_name) {
  FermiNetConfig cfg = (molecule_name == "ethylene") ? make_c2h4() : make_ch4();
  cfg.config_module = "ferminet.configs.organic";
  return cfg;
}

FermiNetConfig make_heg(int n_alpha, int n_beta, double rs) {
  FermiNetConfig cfg;
  cfg.config_module = "ferminet.configs.heg";
  cfg.system.electrons = {n_alpha, n_beta};
  const int ne = n_alpha + n_beta;
  const double vol = (4.0 * 3.14159265358979323846 / 3.0) * (rs * rs * rs) * static_cast<double>(ne);
  const double L = std::cbrt(vol);
  const double A[9] = {L, 0.0, 0.0, 0.0, L, 0.0, 0.0, 0.0, L};
  cfg.system.pbc_lattice = LatticeSpec::from_lattice(A);
  cfg.network.envelope = "null";
  cfg.pretrain.method = "none";
  cfg.pretrain.iterations = 0;
  cfg.sync_subconfigs();
  return cfg;
}

FermiNetConfig make_li_excited(int num_states) {
  FermiNetConfig cfg = make_atom("Li");
  cfg.config_module = "ferminet.configs.li_excited";
  cfg.system.states = num_states;
  apply_psiformer_preset(cfg);
  return cfg;
}

FermiNetConfig make_li_wqmc() {
  FermiNetConfig cfg = make_atom("Li");
  cfg.config_module = "ferminet.configs.li_wqmc";
  cfg.optim.objective = "wqmc";
  cfg.optim.optimizer = "adam";
  cfg.optim.lr.rate = 1.0e-3;
  cfg.sync_subconfigs();
  return cfg;
}

void apply_psiformer_preset(FermiNetConfig& cfg) {
  cfg.network.network_type = "psiformer";
  cfg.network.full_det = true;
  cfg.network.jastrow = "simple_ee";
  cfg.sync_subconfigs();
}

void apply_nodusformer_preset(FermiNetConfig& cfg) {
  cfg.network.network_type = "nodusformer";
  cfg.network.full_det = true;
  cfg.network.rescale_inputs = true;
  cfg.network.jastrow = "simple_ee";
  cfg.sync_subconfigs();
}

void apply_nodusformer_compact_preset(FermiNetConfig& cfg) {
  cfg.network.network_type = "nodusformer";
  cfg.network.full_det = true;
  cfg.network.rescale_inputs = true;
  cfg.network.jastrow = "simple_ee";

  // Keep the one-electron backbone wide enough for chemistry while reducing
  // the cubic Forward-Laplacian term from dense-V attention.  The residual,
  // core-resolved pair basis, and many-body Jastrow add expressiveness at
  // linear or quadratic cost.
  auto& nf = cfg.network.nodusformer;
  nf.num_layers = 4;
  nf.heads_dim = 16;
  nf.qk_dim = 8;
  nf.lowrank_rank = 16;
  nf.dense_steps = std::vector<int>{1, 3};
  nf.attn_mode = "dense_q";
  nf.pair_rbf_profile = "core_resolved";
  nf.use_l0_residual = true;
  nf.use_mb_jastrow = true;
  nf.normalize_envelope_pi = true;
  nf.normalize_lowrank_heads = true;
  nf.zora_envelope_init = true;
  cfg.pretrain.method = "hf";
  cfg.pretrain.optimizer = "lamb";
  cfg.pretrain.lr = 2.0e-3;
  cfg.sync_subconfigs();
}

namespace {

void apply_nodusformer_v2_tier(FermiNetConfig& cfg,
                               int determinants,
                               int embed_dim,
                               int num_heads,
                               int heads_dim,
                               int qk_dim,
                               int lowrank_rank,
                               const char* attn_mode,
                               int jastrow_hidden_dim) {
  cfg.network.network_type = "nodusformer";
  cfg.network.determinants = determinants;
  cfg.network.full_det = true;
  cfg.network.bias_orbitals = true;
  cfg.network.rescale_inputs = true;
  cfg.network.envelope = "isotropic";
  cfg.network.jastrow = "simple_ee";

  // Thin-1e / fat-many-body NodusFormer v2: shift parameter budget from the 1e MLP
  // into multi-hop dense_v/hybrid attention with cross-head output projection Wo,
  // paired with core_resolved RBF, L0 residual skip, and permutation-invariant MB-Jastrow.
  NodusFormerArchConfig nf{};
  nf.num_layers = 4;
  nf.embed_dim = embed_dim;
  nf.mlp_hidden_dims = {embed_dim};
  nf.num_heads = num_heads;
  nf.heads_dim = heads_dim;
  nf.qk_dim = qk_dim;
  nf.dense_steps = std::vector<int>{1, 2, 3};
  nf.use_layer_norm = true;
  nf.lowrank_rank = lowrank_rank;
  nf.use_neural_pair_jastrow = true;
  nf.pair_jastrow_ctx_dim = 16;
  nf.pair_jastrow_hidden_dim = jastrow_hidden_dim;
  nf.pair_jastrow_scale = 0.5;
  nf.pair_jastrow_r0 = 3.5;
  nf.attn_mode = attn_mode;
  nf.use_attn_out_proj = true;
  nf.use_det_weights = false;
  nf.envelope_sigma_min = 0.05;
  nf.pair_rbf_profile = "core_resolved";
  nf.use_l0_residual = true;
  nf.use_mb_jastrow = true;
  nf.mb_jastrow_hidden_dim = jastrow_hidden_dim;
  cfg.network.nodusformer = std::move(nf);
  cfg.sync_subconfigs();
}

std::string normalize_nf_tier_name(const std::string& raw) {
  std::string t;
  t.reserve(raw.size());
  for (unsigned char c : raw) {
    if (std::isspace(c)) continue;
    t.push_back(c == '-' ? '_' : static_cast<char>(std::tolower(c)));
  }
  const std::string prefix = "nodusformer_";
  if (t.rfind(prefix, 0) == 0) {
    t.erase(0, prefix.size());
  }
  return t;
}

}  // namespace

void apply_nodusformer_s1_preset(FermiNetConfig& cfg) {
  apply_nodusformer_v2_tier(cfg, /*determinants=*/16, /*embed_dim=*/48, /*num_heads=*/4,
                            /*heads_dim=*/16, /*qk_dim=*/16, /*lowrank_rank=*/32,
                            /*attn_mode=*/"dense_v", /*jastrow_hidden_dim=*/48);
}

void apply_nodusformer_s2_preset(FermiNetConfig& cfg) {
  apply_nodusformer_v2_tier(cfg, /*determinants=*/24, /*embed_dim=*/64, /*num_heads=*/4,
                            /*heads_dim=*/24, /*qk_dim=*/16, /*lowrank_rank=*/32,
                            /*attn_mode=*/"dense_v", /*jastrow_hidden_dim=*/48);
}

void apply_nodusformer_tier_preset(FermiNetConfig& cfg, const std::string& tier) {
  const std::string t = normalize_nf_tier_name(tier);
  if (t.empty() || t == "default" || t == "legacy") {
    apply_nodusformer_preset(cfg);
    return;
  }
  if (t == "compact") {
    apply_nodusformer_compact_preset(cfg);
    return;
  }
  if (t == "s1" || t == "s1_dv64") {
    apply_nodusformer_s1_preset(cfg);
    return;
  }
  if (t == "s1_hybrid" || t == "s1_hyb64") {
    apply_nodusformer_v2_tier(cfg, 16, 48, 4, 16, 16, 32, "hybrid", 48);
    return;
  }
  if (t == "s2" || t == "s2_dv96") {
    apply_nodusformer_s2_preset(cfg);
    return;
  }
  if (t == "s2_hybrid" || t == "s2_hyb96") {
    apply_nodusformer_v2_tier(cfg, 24, 64, 4, 24, 16, 32, "hybrid", 48);
    return;
  }
  if (t == "s2_wide" || t == "s2_dv128" || t == "s2_128") {
    apply_nodusformer_v2_tier(cfg, 24, 64, 4, 32, 16, 32, "dense_v", 64);
    return;
  }
  if (t == "s2_wide_hybrid" || t == "s2_hyb128") {
    apply_nodusformer_v2_tier(cfg, 24, 64, 4, 32, 16, 32, "hybrid", 64);
    return;
  }
  throw std::invalid_argument(
      "Unknown NodusFormer architecture preset '" + tier +
      "'; expected one of: s1, s1_hybrid, s2, s2_hybrid, s2_wide, s2_wide_hybrid, compact, default");
}

void apply_fir_nodusformer_preset(FermiNetConfig& cfg) {
  cfg.network.network_type = "fir_nodusformer";
  cfg.network.full_det = true;
  cfg.network.rescale_inputs = true;
  cfg.network.jastrow = "simple_ee";
  cfg.sync_subconfigs();
}

void apply_spring_preset(FermiNetConfig& cfg, int rnc_order) {
  cfg.optim.optimizer = "spring";
  cfg.optim.spring.rnc.order = rnc_order;
  cfg.sync_subconfigs();
}

void apply_kspring_preset(FermiNetConfig& cfg) {
  cfg.optim.optimizer = "kspring";
  cfg.sync_subconfigs();
}

void apply_ekspring_preset(FermiNetConfig& cfg) {
  cfg.optim.optimizer = "ekspring";
  cfg.sync_subconfigs();
}

void apply_res_preset(FermiNetConfig& cfg,
                      std::size_t ring_slots,
                      std::size_t subsample_size,
                      int rnc_order,
                      bool ck_ekfac) {
  cfg.optim.optimizer = "res";
  cfg.optim.lr = {0.05, 1.0, 10000.0};
  cfg.optim.clip_local_energy = 5.0;
  cfg.optim.clip_median = true;
  cfg.optim.center_at_clip = true;
  cfg.optim.ema_decay = 0.999;
  cfg.optim.ema_start_step = 0;
  cfg.optim.robust = RobustOptConfig{};
  cfg.optim.round2 = Round2OptConfig{};
  cfg.optim.lifecycle = LifecycleOptConfig{};
  cfg.mcmc.steps = 5;

  ResConfig rc{};
  rc.rnc_order = rnc_order;
  rc.subsample_size = subsample_size;
  rc.ring_slots = ring_slots;
  rc.ck_ekfac = ck_ekfac;
  cfg.optim.res = rc;
  cfg.sync_subconfigs();
}

void apply_ekspring_p1_preset(FermiNetConfig& cfg) {
  // Compatibility alias pointing to RES (H = 16, r = 128, K = 2, CK-EKFAC + CenteredShrink + EMA):
  apply_res_preset(cfg, /*ring_slots=*/16, /*subsample_size=*/128, /*rnc_order=*/2, /*ck_ekfac=*/true);
}

void apply_modern_sampler_preset(FermiNetConfig& cfg, bool enable_smc) {
  cfg.mcmc.kernel = "unr_mala";
  cfg.mcmc.adapt_mode = "dual_averaging";
  cfg.smc.enabled = enable_smc;
}

FermiNetConfig make_excited_atom(const std::string& symbol, int num_states) {
  FermiNetConfig cfg = make_atom(symbol);
  cfg.config_module = "ferminet.configs.excited.atoms";
  cfg.system.states = num_states;
  apply_psiformer_preset(cfg);
  return cfg;
}

FermiNetConfig make_carbon_dimer(int num_states, double bond_length_bohr) {
  FermiNetConfig cfg = make_diatomic("C", "C", bond_length_bohr, "bohr");
  cfg.config_module = "ferminet.configs.excited.carbon_dimer";
  cfg.system.electrons = {6, 6};
  cfg.system.states = num_states;
  apply_psiformer_preset(cfg);
  return cfg;
}

FermiNetConfig make_twisted_ethylene(double torsion_deg, int num_states) {
  FermiNetConfig cfg = make_c2h4();
  cfg.config_module = "ferminet.configs.excited.twisted_ethylene";
  const double tau = torsion_deg * (3.14159265358979323846 / 180.0);
  const double c = std::cos(tau);
  const double s = std::sin(tau);
  // Rotate second CH2 group (atoms 4, 5) around z-axis by `torsion_deg`:
  for (std::size_t idx : {std::size_t(4), std::size_t(5)}) {
    const double y = cfg.system.molecule[idx].coords[1];
    cfg.system.molecule[idx].coords[0] = -s * y;
    cfg.system.molecule[idx].coords[1] = c * y;
  }
  cfg.system.states = num_states;
  apply_psiformer_preset(cfg);
  return cfg;
}

FermiNetConfig make_double_excitation(const std::string& name, int num_states) {
  FermiNetConfig cfg = make_c2h4();
  cfg.config_module = "ferminet.configs.excited.double_excitation:" + name;
  cfg.system.states = num_states;
  apply_psiformer_preset(cfg);
  return cfg;
}

FermiNetConfig make_benzene(int num_states) {
  FermiNetConfig cfg;
  cfg.config_module = "ferminet.configs.excited.benzene";
  cfg.system.electrons = {21, 21};
  const double r_cc = 2.636;  // ~1.395 A in Bohr
  const double r_ch = 4.685;  // ~2.479 A in Bohr
  for (int k = 0; k < 6; ++k) {
    const double ang = k * (3.14159265358979323846 / 3.0);
    cfg.system.molecule.emplace_back("C", 6, std::array<double, 3>{r_cc * std::cos(ang), r_cc * std::sin(ang), 0.0});
    cfg.system.molecule.emplace_back("H", 1, std::array<double, 3>{r_ch * std::cos(ang), r_ch * std::sin(ang), 0.0});
  }
  cfg.system.states = num_states;
  apply_psiformer_preset(cfg);
  return cfg;
}

FermiNetConfig make_oscillator_eval(const std::string& symbol_or_mol) {
  FermiNetConfig cfg = make_atom(symbol_or_mol);
  cfg.config_module = "ferminet.configs.excited.oscillator";
  cfg.optim.optimizer = "none";
  cfg.observables.dipole = true;
  cfg.sync_subconfigs();
  return cfg;
}

FermiNetConfig make_by_name(const std::string& name) {
  if (name == "atom") return make_atom("Li");
  if (name == "diatomic") return make_diatomic("N", "N", 2.074);
  if (name == "ch4") return make_ch4();
  if (name == "nh3") return make_nh3();
  if (name == "c2h4") return make_c2h4();
  if (name == "hcl") return make_hcl();
  if (name == "h4") return make_h4();
  if (name == "hn") return make_hn();
  if (name == "organic") return make_organic();
  if (name == "heg") return make_heg();
  if (name == "li_excited") return make_li_excited();
  if (name == "li_wqmc") return make_li_wqmc();
  if (name == "excited/presets") {
    FermiNetConfig c = make_ch4();
    apply_psiformer_preset(c);
    apply_spring_preset(c, 2);
    return c;
  }
  if (name == "excited/atoms") return make_excited_atom();
  if (name == "excited/carbon_dimer") return make_carbon_dimer();
  if (name == "excited/twisted_ethylene") return make_twisted_ethylene();
  if (name == "excited/double_excitation") return make_double_excitation();
  if (name == "excited/benzene") return make_benzene();
  if (name == "excited/oscillator") return make_oscillator_eval();
  throw std::invalid_argument("Unknown preset config name: " + name);
}

}  // namespace presets

}  // namespace ferminet::opt
