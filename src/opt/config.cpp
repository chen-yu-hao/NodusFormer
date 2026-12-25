#include "ferminet/opt/config.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string_view>
#include <unordered_map>
#include <unordered_set>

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
    {"X", 0, 0, 0},     {"H", 1, 1, -1},    {"He", 2, 1, -1},   {"Li", 3, 2, -1},   {"Be", 4, 2, -1},
    {"B", 5, 2, -1},    {"C", 6, 2, -1},    {"N", 7, 2, -1},    {"O", 8, 2, -1},    {"F", 9, 2, -1},
    {"Ne", 10, 2, -1},  {"Na", 11, 3, -1},  {"Mg", 12, 3, -1},  {"Al", 13, 3, -1},  {"Si", 14, 3, -1},
    {"P", 15, 3, -1},   {"S", 16, 3, -1},   {"Cl", 17, 3, -1},  {"Ar", 18, 3, -1},  {"K", 19, 4, -1},
    {"Ca", 20, 4, -1},  {"Sc", 21, 4, 1},   {"Ti", 22, 4, 2},   {"V", 23, 4, 3},    {"Cr", 24, 4, 6},
    {"Mn", 25, 4, 5},   {"Fe", 26, 4, 4},   {"Co", 27, 4, 3},   {"Ni", 28, 4, 2},   {"Cu", 29, 4, 1},
    {"Zn", 30, 4, 0},   {"Ga", 31, 4, -1},  {"Ge", 32, 4, -1},  {"As", 33, 4, -1},  {"Se", 34, 4, -1},
    {"Br", 35, 4, -1},  {"Kr", 36, 4, -1},  {"Rb", 37, 5, -1},  {"Sr", 38, 5, -1},  {"Y", 39, 5, 1},
    {"Zr", 40, 5, 2},   {"Nb", 41, 5, 5},   {"Mo", 42, 5, 6},   {"Tc", 43, 5, 5},   {"Ru", 44, 5, 4},
    {"Rh", 45, 5, 3},   {"Pd", 46, 5, 0},   {"Ag", 47, 5, 1},   {"Cd", 48, 5, 0},   {"In", 49, 5, -1},
    {"Sn", 50, 5, -1},  {"Sb", 51, 5, -1},  {"Te", 52, 5, -1},  {"I", 53, 5, -1},   {"Xe", 54, 5, -1},
    {"Cs", 55, 6, -1},  {"Ba", 56, 6, -1},  {"La", 57, 6, 1},   {"Ce", 58, 6, 0},   {"Pr", 59, 6, 3},
    {"Nd", 60, 6, 4},   {"Pm", 61, 6, 5},   {"Sm", 62, 6, 6},   {"Eu", 63, 6, 7},   {"Gd", 64, 6, 8},
    {"Tb", 65, 6, 5},   {"Dy", 66, 6, 4},   {"Ho", 67, 6, 3},   {"Er", 68, 6, 2},   {"Tm", 69, 6, 1},
    {"Yb", 70, 6, 0},   {"Lu", 71, 6, 1},   {"Hf", 72, 6, 2},   {"Ta", 73, 6, 3},   {"W", 74, 6, 4},
    {"Re", 75, 6, 5},   {"Os", 76, 6, 4},   {"Ir", 77, 6, 3},   {"Pt", 78, 6, 2},   {"Au", 79, 6, 1},
    {"Hg", 80, 6, 0},   {"Tl", 81, 6, -1},  {"Pb", 82, 6, -1},  {"Bi", 83, 6, -1},  {"Po", 84, 6, -1},
    {"At", 85, 6, -1},  {"Rn", 86, 6, -1},  {"Fr", 87, 7, -1},  {"Ra", 88, 7, -1},  {"Ac", 89, 7, 1},
    {"Th", 90, 7, 2},   {"Pa", 91, 7, 3},   {"U", 92, 7, 4},    {"Np", 93, 7, 5},   {"Pu", 94, 7, 6},
    {"Am", 95, 7, 7},   {"Cm", 96, 7, 8},   {"Bk", 97, 7, 5},   {"Cf", 98, 7, 4},   {"Es", 99, 7, 3},
    {"Fm", 100, 7, 2},  {"Md", 101, 7, 1},  {"No", 102, 7, 0},  {"Lr", 103, 7, 1},  {"Rf", 104, 7, 2},
    {"Db", 105, 7, 3},  {"Sg", 106, 7, 4},  {"Bh", 107, 7, 5},  {"Hs", 108, 7, 4},  {"Mt", 109, 7, 3},
    {"Ds", 110, 7, 2},  {"Rg", 111, 7, 1},  {"Cn", 112, 7, 0},  {"Nh", 113, 7, -1}, {"Fl", 114, 7, -1},
    {"Mc", 115, 7, -1}, {"Lv", 116, 7, -1}, {"Ts", 117, 7, -1}, {"Og", 118, 7, -1},
};

}  // namespace

int ElementInfo::group() const noexcept {
  if (atomic_number <= 0)
    return 0;
  if ((58 <= atomic_number && atomic_number <= 71) || (90 <= atomic_number && atomic_number <= 103)) {
    return -1;
  }
  if (atomic_number == 2)
    return 18;
  constexpr int kPeriodStarts[7] = {1, 3, 11, 19, 37, 55, 87};
  int g = atomic_number - kPeriodStarts[period - 1] + 1;
  if (period < 4 && g > 2)
    g += 10;
  if (period >= 6 && g > 3)
    g -= 14;
  return g;
}

int ElementInfo::spin_config() const {
  if (explicit_spin >= 0)
    return explicit_spin;
  switch (group()) {
    case 1:
      return 1;
    case 2:
      return 0;
    case 13:
      return 1;
    case 14:
      return 2;
    case 15:
      return 3;
    case 16:
      return 2;
    case 17:
      return 1;
    case 18:
      return 0;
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
    if (canon == el.symbol)
      return el;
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
    if (!sys.pbc.enabled || nd != 3)
      return;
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
        const ElementInfo& el =
            atom.atomic_number > 0 ? element_by_z(atom.atomic_number) : element_by_symbol(atom.symbol);
        const int core_half = atom.core_electrons / 2;
        atom_spins.push_back({std::max(0, el.nalpha() - core_half), std::max(0, el.nbeta() - core_half)});
      }
      std::vector<std::size_t> order(n_atoms);
      for (std::size_t i = 0; i < n_atoms; ++i)
        order[i] = i;
      std::stable_sort(order.begin(), order.end(),
                       [&](std::size_t a, std::size_t b) { return sys.atoms[a].charge > sys.atoms[b].charge; });
      auto adjust_channel = [&](int target, bool is_beta) {
        auto cur_sum = [&]() {
          int s = 0;
          for (const auto& p : atom_spins)
            s += is_beta ? p.second : p.first;
          return s;
        };
        std::size_t idx = 0;
        std::size_t guard = 0;
        while (cur_sum() > target && guard < 10000) {
          auto& cnt = is_beta ? atom_spins[order[idx % n_atoms]].second : atom_spins[order[idx % n_atoms]].first;
          if (cnt > 0)
            --cnt;
          ++idx;
          ++guard;
        }
        idx = 0;
        while (cur_sum() < target && guard < 20000) {
          auto& cnt = is_beta ? atom_spins[order[idx % n_atoms]].second : atom_spins[order[idx % n_atoms]].first;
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
      const ElementInfo& el =
          atom.atomic_number > 0 ? element_by_z(atom.atomic_number) : element_by_symbol(atom.symbol);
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
      for (auto& p : atom_spins)
        std::swap(p.first, p.second);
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
          for (auto& p : atom_spins)
            std::swap(p.first, p.second);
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

namespace {
void sync_subconfigs_impl(FermiNetConfig& cfg, const std::unordered_set<std::string>* expl) noexcept {
  auto has = [expl](const std::string& p) noexcept -> bool { return expl != nullptr && expl->count(p) != 0; };
  auto sync_lr = [&](const char* prefix, LrScheduleConfig& dst) {
    const std::string pfx(prefix);
    if (!has(pfx + ".rate"))
      dst.rate = cfg.optim.lr.rate;
    if (!has(pfx + ".decay"))
      dst.decay = cfg.optim.lr.decay;
    if (!has(pfx + ".delay"))
      dst.delay = cfg.optim.lr.delay;
  };
  sync_lr("optim.adam.lr", cfg.optim.adam.lr);
  sync_lr("optim.lamb.lr", cfg.optim.lamb.lr);
  sync_lr("optim.kfac.lr", cfg.optim.kfac.lr);
  sync_lr("optim.spring.lr", cfg.optim.spring.lr);
  sync_lr("optim.kspring.lr", cfg.optim.kspring.lr);
  sync_lr("optim.ekspring.lr", cfg.optim.ekspring.lr);
  sync_lr("optim.res.lr", cfg.optim.res.lr);

  auto sync_clip = [&](const char* prefix, auto& dst) {
    const std::string pfx(prefix);
    if (!has(pfx + ".clip_local_energy"))
      dst.clip_local_energy = cfg.optim.clip_local_energy;
    if (!has(pfx + ".clip_from_median"))
      dst.clip_from_median = cfg.optim.clip_median;
    if (!has(pfx + ".center_at_clipped_energy")) {
      dst.center_at_clipped_energy = cfg.optim.center_at_clip;
    }
  };
  sync_clip("optim.spring", cfg.optim.spring);
  sync_clip("optim.kspring", cfg.optim.kspring);
  sync_clip("optim.ekspring", cfg.optim.ekspring);
  sync_clip("optim.res", cfg.optim.res);

  RobustOptConfig r_synced = cfg.optim.robust;
  if (r_synced.total_iterations <= 0)
    r_synced.total_iterations = cfg.optim.iterations;
  cfg.optim.spring.robust = r_synced;
  cfg.optim.ekspring.robust = r_synced;
  cfg.optim.res.robust = r_synced;
  Round2OptConfig r2_synced = cfg.optim.round2;
  if (r2_synced.total_iterations <= 0)
    r2_synced.total_iterations = cfg.optim.iterations;
  cfg.optim.spring.round2 = r2_synced;
  cfg.optim.ekspring.round2 = r2_synced;
  cfg.optim.res.round2 = r2_synced;
  if (cfg.optim.optimizer == "lifecycle_ekspring" && !has("optim.lifecycle.enabled")) {
    cfg.optim.lifecycle.enabled = true;
  }
}
}  // namespace

void FermiNetConfig::sync_subconfigs() noexcept {
  sync_subconfigs_impl(*this, nullptr);
}

namespace {
void validate_fields_from_table(const FermiNetConfig& cfg);
}  // namespace

void FermiNetConfig::validate(std::size_t num_ranks) const {
  validate_fields_from_table(*this);
  if (is_lapnet(network.network_type)) {
    const auto& l = network.lapnet;
    if (system.pbc_lattice.enabled || system.states || network.spinor || network.complex_output ||
        system.relativistic.hamiltonian != "none" || !network.full_det ||
        (network.envelope != "isotropic" && network.envelope != "diagonal" && network.envelope != "null") ||
        (network.jastrow != "default" && network.jastrow != "simple_ee" && network.jastrow != "none"))
      throw std::invalid_argument(
          "LapNet requires molecular real ground-state full determinants and a supported molecular envelope and "
          "Jastrow");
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
      (optim.optimizer == "spring" || optim.optimizer == "kspring" || optim.optimizer == "ekspring" ||
       optim.optimizer == "res" || optim.optimizer == "proximal_ekspring" || optim.optimizer == "adam_ekspring" ||
       optim.optimizer == "lifecycle_ekspring")) {
    throw std::invalid_argument("SPRING/RES family optimizers cannot be combined with objective='wqmc'");
  }
  if (optim.optimizer != "none" && optim.optimizer != "adam" && optim.optimizer != "lamb" &&
      optim.optimizer != "kfac" && optim.optimizer != "spring" && optim.optimizer != "kspring" &&
      optim.optimizer != "ekspring" && optim.optimizer != "res" && optim.optimizer != "proximal_ekspring" &&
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
  if (rc.zora_potential != "nuclear" && rc.zora_potential != "screened" && rc.zora_potential != "atomic" &&
      rc.zora_potential != "atomic_sapa") {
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
    if (optim.optimizer != "spring" && optim.optimizer != "ekspring" && optim.optimizer != "res" &&
        optim.optimizer != "proximal_ekspring" && optim.optimizer != "adam_ekspring") {
      throw std::invalid_argument(
          "optim.second_order.{cs_tr,slm} requires optim.optimizer in {spring, ekspring, res, proximal_ekspring, "
          "adam_ekspring}");
    }
    if (optim.objective != "vmc" || system.states >= 2 || use_complex || use_spinor || optim.basis_anchor.enabled ||
        optim.maxmin_anchor.enabled) {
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
    if (!std::isfinite(so.cs_nc_min) || !std::isfinite(so.cs_nc_max) || so.cs_nc_min <= 0.0 ||
        so.cs_nc_max < so.cs_nc_min) {
      throw std::invalid_argument("optim.second_order.cs_nc_{min,max} must be finite and satisfy 0 < min <= max");
    }
    if (!std::isfinite(so.cs_damping_min) || !std::isfinite(so.cs_damping_max) ||
        !std::isfinite(so.cs_damping_factor) || so.cs_damping_min <= 0.0 || so.cs_damping_max < so.cs_damping_min ||
        so.cs_damping_factor <= 1.0) {
      throw std::invalid_argument("optim.second_order.cs_damping_{min,max,factor} invalid");
    }
    if (so.slm_every < 1 || so.slm_warmup_steps < 0) {
      throw std::invalid_argument("optim.second_order.slm_every must be >= 1 and slm_warmup_steps >= 0");
    }
    if (so.slm_dim < 1 || so.slm_dim > 8) {
      throw std::invalid_argument("optim.second_order.slm_dim must be in [1, 8]");
    }
    if (!std::isfinite(so.slm_fd_eps) || so.slm_fd_eps < 0.0 || !std::isfinite(so.slm_log_psi_fd_eps) ||
        so.slm_log_psi_fd_eps < 0.0) {
      throw std::invalid_argument("optim.second_order.slm_*_fd_eps must be finite and >= 0");
    }
    if (!std::isfinite(so.slm_diag_shift) || !std::isfinite(so.slm_shift_min) || !std::isfinite(so.slm_shift_max) ||
        so.slm_diag_shift <= 0.0 || so.slm_shift_min <= 0.0 || so.slm_shift_max < so.slm_shift_min) {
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
  std::string spin_rep = rc.spin_representation;
  if (spin_rep.empty()) {
    if (is_so_ecp || mcmc.spin_sampling || (is_zora_so && network.network_type == "psiformer")) {
      spin_rep = "discrete";
    } else {
      spin_rep = is_zora_so ? "continuous" : "discrete";
    }
  }
  const bool continuous_spin = use_spinor && (spin_rep == "continuous");
  const bool use_spin_sampling =
      is_zora_so || is_so_ecp || use_so || mcmc.spin_sampling || (use_spinor && rc.spin_representation == "continuous");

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
      if (std::abs(two_mj - static_cast<double>(tmj_i)) > 1e-9 || ((std::abs(tmj_i) % 2) != (ne % 2))) {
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
  if (rh != "none" || observables.breit_pauli || observables.spin_orbit || observables.zora_scaled ||
      observables.bp_so_2e) {
    if (system.states > 0 || system.pbc_lattice.enabled || system.ndim != 3) {
      throw std::invalid_argument("Relativistic Hamiltonians/observables require 3D OBC ground states");
    }
    if ((rh == "zora" || rh == "zora_so" || observables.breit_pauli) &&
        (!system.ecp.empty() || system.gen_ecp.enabled || system.pseudo_hamiltonian.enabled)) {
      throw std::invalid_argument("All-electron ZORA / Breit-Pauli cannot be combined with pseudopotentials");
    }
  }
  const bool use_spinor_cfg = (rh == "zora_so") || (rh == "so_ecp") || rc.spin_orbit || network.spinor;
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
      throw std::invalid_argument("NodusFormer requires a 3D open-boundary system (ndim == 3 and PBC disabled)");
    }
    if (network.determinants < 1) {
      throw std::invalid_argument("NodusFormer requires network.determinants >= 1");
    }
    if (nf.num_layers < 1 || nf.embed_dim < 1 || nf.num_heads < 1 || nf.heads_dim < 1 || nf.qk_dim < 1 ||
        nf.lowrank_rank < 1) {
      throw std::invalid_argument(
          "Invalid NodusFormer dimensions: num_layers, embed_dim, num_heads, heads_dim, "
          "qk_dim, and lowrank_rank must all be >= 1");
    }
    for (int d : nf.mlp_hidden_dims) {
      if (d < 1) {
        throw std::invalid_argument("network.nodusformer.mlp_hidden_dims entries must all be >= 1");
      }
    }
    if (nf.dense_steps) {
      for (int s : *nf.dense_steps) {
        if (s <= 0 || s >= nf.num_layers) {
          throw std::invalid_argument("network.nodusformer.dense_steps entries must satisfy 0 < s < num_layers");
        }
      }
    }
    if (nf.use_neural_pair_jastrow && (nf.pair_jastrow_ctx_dim < 1 || nf.pair_jastrow_hidden_dim < 1)) {
      throw std::invalid_argument(
          "network.nodusformer.pair_jastrow_ctx_dim and pair_jastrow_hidden_dim must be >= 1 "
          "when use_neural_pair_jastrow=true");
    }
    if (!std::isfinite(nf.pair_jastrow_scale)) {
      throw std::invalid_argument("network.nodusformer.pair_jastrow_scale must be finite");
    }
    if (!std::isfinite(nf.pair_jastrow_r0) || !(nf.pair_jastrow_r0 > 0.0)) {
      throw std::invalid_argument("network.nodusformer.pair_jastrow_r0 must be finite and > 0");
    }
    if (!std::isfinite(nf.pair_jastrow_cutoff) || nf.pair_jastrow_cutoff < 0.0) {
      throw std::invalid_argument("network.nodusformer.pair_jastrow_cutoff must be finite and >= 0");
    }
    if (!eq_ci(nf.attn_mode, "dense_q") && !eq_ci(nf.attn_mode, "dense_v") && !eq_ci(nf.attn_mode, "hybrid")) {
      throw std::invalid_argument("network.nodusformer.attn_mode must be 'dense_q', 'dense_v', or 'hybrid'; got '" +
                                  nf.attn_mode + "'");
    }
    if (!std::isfinite(nf.envelope_sigma_min) || nf.envelope_sigma_min < 0.0) {
      throw std::invalid_argument("network.nodusformer.envelope_sigma_min must be finite and >= 0");
    }
    if (!eq_ci(nf.pair_rbf_profile, "legacy") && !eq_ci(nf.pair_rbf_profile, "core_resolved")) {
      throw std::invalid_argument("network.nodusformer.pair_rbf_profile must be 'legacy' or 'core_resolved'; got '" +
                                  nf.pair_rbf_profile + "'");
    }
    if (nf.mb_jastrow_hidden_dim < 1) {
      throw std::invalid_argument("network.nodusformer.mb_jastrow_hidden_dim must be >= 1");
    }
    if (!std::isfinite(nf.en_jastrow_init_cusp_frac) || nf.en_jastrow_init_cusp_frac < 0.0) {
      throw std::invalid_argument("network.nodusformer.en_jastrow_init_cusp_frac must be finite and >= 0");
    }
  }
  if (is_fir_nodusformer_cfg) {
    if (system.ndim != 3 || system.pbc_lattice.enabled) {
      throw std::invalid_argument("FiR-NodusFormer requires a 3D open-boundary system (ndim == 3 and PBC disabled)");
    }
    if (use_spinor_cfg) {
      throw std::invalid_argument(
          "2-component spinor wavefunctions support 'psiformer' or 'ferminet' backbones, not 'fir_nodusformer'");
    }
    if (network.complex_output) {
      throw std::invalid_argument("FiR-NodusFormer does not support network.complex_output=true");
    }
    if (!network.full_det) {
      throw std::invalid_argument("FiR-NodusFormer requires network.full_det=true");
    }
    if (network.determinants < 1) {
      throw std::invalid_argument("FiR-NodusFormer requires network.determinants >= 1");
    }
    if (eq_ci(network.jastrow, "spatial_ee") ||
        (!eq_ci(network.jastrow, "default") && !eq_ci(network.jastrow, "simple_ee") &&
         !eq_ci(network.jastrow, "none"))) {
      throw std::invalid_argument("network.jastrow='" + network.jastrow +
                                  "' is not supported with FiR-NodusFormer; use 'default', 'simple_ee', or 'none'");
    }
    if (!network.envelope.empty() && !eq_ci(network.envelope, "isotropic") && !eq_ci(network.envelope, "diagonal") &&
        !eq_ci(network.envelope, "full") && !eq_ci(network.envelope, "bottleneck") &&
        !eq_ci(network.envelope, "null")) {
      throw std::invalid_argument(
          "FiR-NodusFormer requires a pre-determinant molecular envelope "
          "('isotropic', 'diagonal', 'full', 'bottleneck', or 'null'); got '" +
          network.envelope + "'");
    }
    const auto& f = network.fir_nodusformer;
    if (f.num_layers < 1 || f.embed_dim < 1 || f.num_heads < 1 || f.heads_dim < 1 || f.qk_dim < 1 ||
        f.lowrank_rank < 1) {
      throw std::invalid_argument(
          "Invalid FiR-NodusFormer dimensions: num_layers, embed_dim, num_heads, heads_dim, "
          "qk_dim, and lowrank_rank must all be >= 1");
    }
    for (int d : f.mlp_hidden_dims) {
      if (d < 1) {
        throw std::invalid_argument("network.fir_nodusformer.mlp_hidden_dims entries must all be >= 1");
      }
    }
    if (f.dense_steps) {
      for (int s : *f.dense_steps) {
        if (s <= 0 || s >= f.num_layers) {
          throw std::invalid_argument("network.fir_nodusformer.dense_steps entries must satisfy 0 < s < num_layers");
        }
      }
    }
    if (f.use_neural_pair_jastrow && (f.pair_jastrow_ctx_dim < 1 || f.pair_jastrow_hidden_dim < 1)) {
      throw std::invalid_argument(
          "network.fir_nodusformer.pair_jastrow_ctx_dim and pair_jastrow_hidden_dim must be >= 1 "
          "when use_neural_pair_jastrow=true");
    }
    if (!std::isfinite(f.pair_jastrow_scale)) {
      throw std::invalid_argument("network.fir_nodusformer.pair_jastrow_scale must be finite");
    }
    if (!std::isfinite(f.pair_jastrow_r0) || !(f.pair_jastrow_r0 > 0.0)) {
      throw std::invalid_argument("network.fir_nodusformer.pair_jastrow_r0 must be finite and > 0");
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
      throw std::invalid_argument("network.fir_nodusformer.max_ee_neighbors and max_en_neighbors must be >= 0");
    }
    if (f.use_register_jastrow && (f.num_registers < 1 || f.register_dim < 1 || f.register_mlp_dim < 1)) {
      throw std::invalid_argument(
          "network.fir_nodusformer.num_registers, register_dim, and register_mlp_dim must be >= 1 "
          "when use_register_jastrow=true");
    }
  }
  if (use_spinor_cfg && (optim.optimizer == "kspring" || optim.optimizer == "ekspring" || optim.optimizer == "res" ||
                         optim.optimizer == "proximal_ekspring" || optim.optimizer == "adam_ekspring" ||
                         optim.optimizer == "lifecycle_ekspring")) {
    throw std::invalid_argument(
        "2-component complex spinor wavefunctions support optim.optimizer in {'kfac', 'spring', 'adam', 'lamb', "
        "'none'}");
  }
  if (optim.ema_decay < 0.0 || optim.ema_decay >= 1.0) {
    throw std::invalid_argument("optim.ema_decay must be in [0.0, 1.0)");
  }
  if (!std::isfinite(optim.ekspring.centered_shrink_tau) || optim.ekspring.centered_shrink_tau < 0.0 ||
      optim.ekspring.centered_shrink_tau > 1.0) {
    throw std::invalid_argument("optim.ekspring.centered_shrink_tau must be finite and in [0.0, 1.0]");
  }
  if (!eq_ci(pretrain.optimizer, "adam") && !eq_ci(pretrain.optimizer, "lamb")) {
    throw std::invalid_argument("pretrain.optimizer must be 'adam' or 'lamb'; got '" + pretrain.optimizer + "'");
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
  if (optim.init_warmup_steps < 0 || optim.det_gauge_recenter_every < 0 || optim.det_log_weight_warmup_steps < 0) {
    throw std::invalid_argument(
        "optim.{init_warmup_steps,det_gauge_recenter_every,det_log_weight_warmup_steps} must be >= 0");
  }
  if (optim.det_gauge_recenter_every > 0 && is_nodusformer_cfg && !network.nodusformer.use_det_weights) {
    throw std::invalid_argument("optim.det_gauge_recenter_every > 0 requires network.nodusformer.use_det_weights=true");
  }
  if (!std::isfinite(optim.det_log_weight_floor) || optim.det_log_weight_floor > 0.0) {
    throw std::invalid_argument("optim.det_log_weight_floor must be finite and <= 0.0");
  }
  if (!std::isfinite(optim.det_log_weight_pull) || optim.det_log_weight_pull < 0.0 || optim.det_log_weight_pull > 1.0) {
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
  if (optim.det_homeostat_floor < 0.0 && is_nodusformer_cfg && !network.nodusformer.use_det_weights) {
    throw std::invalid_argument("optim.det_homeostat_floor < 0 requires network.nodusformer.use_det_weights=true");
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
  if (optim.det_mitosis_every > 0 && is_nodusformer_cfg && !network.nodusformer.use_det_weights) {
    throw std::invalid_argument("optim.det_mitosis_every > 0 requires network.nodusformer.use_det_weights=true");
  }
  {
    const auto& ek = optim.ekspring;
    if (ek.damping.damping_max < ek.damping.damping_min) {
      throw std::invalid_argument("optim.ekspring.max_damping must be >= min_damping");
    }
    if (ek.adaptive_fs_nc_max < ek.adaptive_fs_nc_min) {
      throw std::invalid_argument("optim.ekspring.adaptive_fs_nc_{min,max} must satisfy min <= max");
    }
    if (ek.ring_slots > 1 && optim.round2.history_len > 0) {
      throw std::invalid_argument("optim.ekspring.ring_slots > 1 cannot be combined with optim.round2.history_len > 0");
    }
  }
  {
    const auto& rc = optim.res;
    if (rc.rnc_order != 1 && rc.rnc_order != 2) {
      throw std::invalid_argument("optim.res.k (rnc_order) must be 1 or 2");
    }
    if (rc.damping.damping_max < rc.damping.damping_min) {
      throw std::invalid_argument("optim.res.max_damping must be >= min_damping");
    }
    if (rc.adaptive_fs_nc_max < rc.adaptive_fs_nc_min) {
      throw std::invalid_argument("optim.res.adaptive_fs_nc_{min,max} must satisfy min <= max");
    }
    if (optim.optimizer == "res" && rc.ring_slots > 1 && optim.round2.history_len > 0) {
      throw std::invalid_argument("optim.res.h (ring_slots) > 1 cannot be combined with optim.round2.history_len > 0");
    }
  }
  {
    const auto& rb = optim.robust;
    if (!std::isfinite(rb.ps_clip_c_o) || rb.ps_clip_c_o < 0.0 || !std::isfinite(rb.ps_clip_c_e) ||
        rb.ps_clip_c_e < 0.0) {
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
    if (!std::isfinite(rb.prime_restart_cos) || rb.prime_restart_cos < -1.0 || rb.prime_restart_cos > 1.0) {
      throw std::invalid_argument("optim.robust.prime_restart_cos must be finite and in [-1, 1]");
    }
    if (!std::isfinite(rb.prime_restart_factor) || rb.prime_restart_factor < 0.0 || rb.prime_restart_factor > 1.0) {
      throw std::invalid_argument("optim.robust.prime_restart_factor must be in [0, 1]");
    }
    if (!std::isfinite(rb.fs_sgld_sigma0) || rb.fs_sgld_sigma0 < 0.0 || !std::isfinite(rb.fs_sgld_max_radius) ||
        rb.fs_sgld_max_radius < 0.0) {
      throw std::invalid_argument("optim.robust.fs_sgld_{sigma0,max_radius} must be finite and >= 0");
    }
    if (!std::isfinite(rb.fs_sgld_polish_frac) || rb.fs_sgld_polish_frac < 0.0 || rb.fs_sgld_polish_frac > 1.0) {
      throw std::invalid_argument("optim.robust.fs_sgld_polish_frac must be in [0, 1]");
    }
    if (rb.sgdr_cycles < 0 || rb.sgdr_cycles > 64 || !std::isfinite(rb.sgdr_cycle_mult) || rb.sgdr_cycle_mult < 1.0 ||
        rb.sgdr_cycle_mult > 10.0) {
      throw std::invalid_argument("optim.robust.sgdr_cycles must be in [0, 64] and sgdr_cycle_mult in [1.0, 10.0]");
    }
    if (!std::isfinite(rb.sgdr_lr_min_ratio) || rb.sgdr_lr_min_ratio < 0.0 || rb.sgdr_lr_min_ratio > 1.0) {
      throw std::invalid_argument("optim.robust.sgdr_lr_min_ratio must be in [0, 1]");
    }
    if (!std::isfinite(rb.sgdr_ema_alpha) || rb.sgdr_ema_alpha <= 0.0 || rb.sgdr_ema_alpha > 1.0) {
      throw std::invalid_argument("optim.robust.sgdr_ema_alpha must be in (0, 1]");
    }
    if (rb.sgdr_eval_warmup < 1) {
      throw std::invalid_argument("optim.robust.sgdr_eval_warmup must be >= 1");
    }
    if (rb.any_enabled() && optim.optimizer != "spring" && optim.optimizer != "ekspring" && optim.optimizer != "res" &&
        optim.optimizer != "proximal_ekspring" && optim.optimizer != "lifecycle_ekspring") {
      throw std::invalid_argument(
          "optim.robust.* is only supported with optim.optimizer in {'spring', 'ekspring', 'res', 'proximal_ekspring', "
          "'lifecycle_ekspring'}");
    }
    if (use_complex && (rb.ms_sr || rb.prime_momentum || rb.fs_sgld || rb.sgdr_cycles >= 2)) {
      throw std::invalid_argument(
          "Complex wavefunctions currently support optim.robust.ps_clip only (ms_sr/prime_momentum/fs_sgld/sgdr "
          "require real wavefunctions)");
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
      throw std::invalid_argument("optim.core_hole is incompatible with optim.basis_anchor / optim.maxmin_anchor");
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
    if (!std::isfinite(ch.lam) || ch.lam < 0.0 || !std::isfinite(ch.lam_init) || ch.lam_init < 0.0 ||
        ch.ramp_steps < 0) {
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
    if (!system.molecule.empty() && (ch.atom < 0 || static_cast<std::size_t>(ch.atom) >= system.molecule.size())) {
      throw std::invalid_argument("optim.core_hole.atom index out of range for system.molecule");
    }
    if ((system.electrons[0] + system.electrons[1] > 0) && system.electrons[static_cast<std::size_t>(ch.spin)] < 1) {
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
      throw std::invalid_argument("optim.landscape.{adaptive_rejuv_fs_thresh,adaptive_rejuv_extra_steps} must be >= 0");
    }
    if (lc.ema_eval_every < 0) {
      throw std::invalid_argument("optim.landscape.ema_eval_every must be >= 0");
    }
    if (lc.any_active() && (use_spinor || use_complex || system.states >= 2 || optim.objective != "vmc" ||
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
        throw std::invalid_argument("optim.round2.pt_rungs >= 2 requires optim.objective == 'vmc' without anchors");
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
      if (!std::isfinite(r2.pt_gamma_init) || r2.pt_gamma_init < r2.pt_gamma_min || r2.pt_gamma_init > 0.995) {
        throw std::invalid_argument("optim.round2.pt_gamma_init must be in [pt_gamma_min, 0.995]");
      }
      if (!std::isfinite(r2.pt_target_swap) || r2.pt_target_swap <= 0.0 || r2.pt_target_swap >= 1.0) {
        throw std::invalid_argument("optim.round2.pt_target_swap must be in (0, 1)");
      }
      if (!std::isfinite(r2.pt_ctrl_gain) || r2.pt_ctrl_gain < 0.0) {
        throw std::invalid_argument("optim.round2.pt_ctrl_gain must be finite and >= 0");
      }
      if (!std::isfinite(r2.pt_anneal_frac) || r2.pt_anneal_frac <= 0.0 || r2.pt_anneal_frac > 1.0) {
        throw std::invalid_argument("optim.round2.pt_anneal_frac must be in (0, 1]");
      }
      if (!std::isfinite(r2.pt_logw_clip) || r2.pt_logw_clip < 0.0) {
        throw std::invalid_argument("optim.round2.pt_logw_clip must be finite and >= 0");
      }
    }
    if (!std::isfinite(r2.damping_min) || !std::isfinite(r2.damping_max) || r2.damping_min <= 0.0 ||
        r2.damping_min > r2.damping_max) {
      throw std::invalid_argument("optim.round2.damping_{min,max} must satisfy 0 < min <= max");
    }
    if (!std::isfinite(r2.nc_min) || !std::isfinite(r2.nc_max) || r2.nc_min <= 0.0 || r2.nc_min > r2.nc_max) {
      throw std::invalid_argument("optim.round2.nc_{min,max} must satisfy 0 < min <= max");
    }
    if (!std::isfinite(r2.snr_c_lo) || !std::isfinite(r2.snr_c_hi) || r2.snr_c_lo >= r2.snr_c_hi ||
        r2.snr_c_lo < -1.0 || r2.snr_c_hi > 1.0) {
      throw std::invalid_argument("optim.round2.snr_c_{lo,hi} must satisfy -1 <= lo < hi <= 1");
    }
    if (!std::isfinite(r2.snr_oos_cap) || r2.snr_oos_cap <= 0.0) {
      throw std::invalid_argument("optim.round2.snr_oos_cap must be finite and > 0");
    }
    if (!std::isfinite(r2.snr_polish_frac) || r2.snr_polish_frac < 0.0 || r2.snr_polish_frac > 1.0) {
      throw std::invalid_argument("optim.round2.snr_polish_frac must be in [0, 1]");
    }
    if (r2.snr_warmup_steps < 1) {
      throw std::invalid_argument("optim.round2.snr_warmup_steps must be >= 1");
    }
    const bool is_ek_opt =
        (optim.optimizer == "ekspring" || optim.optimizer == "res" || optim.optimizer == "proximal_ekspring" ||
         optim.optimizer == "adam_ekspring" || optim.optimizer == "lifecycle_ekspring");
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
      throw std::invalid_argument("optim.round2.* requires real single-state scalar wavefunctions");
    }
  }

  // Full-Lifecycle Auto-Phase EK-SPRING (`optim.lifecycle.*` or `optimizer == "lifecycle_ekspring"`):
  if (optim.lifecycle.enabled || optim.optimizer == "lifecycle_ekspring") {
    const auto& lf = optim.lifecycle;
    if (optim.optimizer != "ekspring" && optim.optimizer != "res" && optim.optimizer != "proximal_ekspring" &&
        optim.optimizer != "lifecycle_ekspring") {
      throw std::invalid_argument(
          "optim.lifecycle.enabled=true requires optim.optimizer in "
          "{ekspring, res, proximal_ekspring, lifecycle_ekspring}");
    }
    if (optim.objective != "vmc" || use_spinor || use_complex || system.states >= 2 || optim.basis_anchor.enabled ||
        optim.maxmin_anchor.enabled) {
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
    if (optim.landscape.tempered_mcmc || optim.landscape.homotopy || optim.landscape.off_policy_steps > 1) {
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
    if (!std::isfinite(lf.steady_vpe_thresh) || lf.steady_vpe_thresh <= 0.0 || !std::isfinite(lf.steady_fs_thresh) ||
        lf.steady_fs_thresh <= 0.0 || !std::isfinite(lf.probe_steady_fs_thresh) || lf.probe_steady_fs_thresh <= 0.0 ||
        !std::isfinite(lf.descent_rel_vpe_thresh) || lf.descent_rel_vpe_thresh <= 0.0 ||
        !std::isfinite(lf.descent_rel_vpe_ratio) || lf.descent_rel_vpe_ratio <= 0.0 ||
        !std::isfinite(lf.steady_vpe_ratio_min) || lf.steady_vpe_ratio_min < 0.0 || lf.steady_vpe_ratio_min > 2.0 ||
        !std::isfinite(lf.steady_cos_max) || lf.steady_cos_max <= 0.0) {
      throw std::invalid_argument("optim.lifecycle threshold parameters must be finite and valid");
    }
    if (lf.homotopy_min_electrons < 1 || !std::isfinite(lf.homotopy_max_vpe) || lf.homotopy_max_vpe <= 0.0 ||
        !std::isfinite(lf.homotopy_vee_scale_init) || lf.homotopy_vee_scale_init < 0.0) {
      throw std::invalid_argument("optim.lifecycle homotopy parameters invalid");
    }
    if (!std::isfinite(lf.escape_frac) || lf.escape_frac < 0.0 || lf.escape_frac > 1.0 || lf.escape_min_steps < 1 ||
        lf.escape_max_steps < lf.escape_min_steps) {
      throw std::invalid_argument("optim.lifecycle escape schedule parameters invalid");
    }
    if (lf.min_descent_steps < 0 || lf.max_descent_dwell_steps < lf.min_descent_steps || lf.steady_confirm_steps < 1 ||
        lf.steady_min_remaining_steps < 0 || lf.min_steady_steps < 0 ||
        lf.max_steady_dwell_steps < lf.min_steady_steps || lf.downshift_grace_steps < 0 ||
        lf.downshift_confirm_steps < 1) {
      throw std::invalid_argument("optim.lifecycle phase step counts invalid");
    }
    if (!std::isfinite(lf.descent_damping_min) || !std::isfinite(lf.descent_damping_max) ||
        lf.descent_damping_min <= 0.0 || lf.descent_damping_min > lf.descent_damping_max ||
        !std::isfinite(lf.steady_damping_min) || !std::isfinite(lf.steady_damping_max) ||
        lf.steady_damping_min <= 0.0 || lf.steady_damping_min > lf.steady_damping_max) {
      throw std::invalid_argument("optim.lifecycle damping_{min,max} must satisfy 0 < min <= max");
    }
    if (!std::isfinite(lf.descent_nc_min) || !std::isfinite(lf.descent_nc_max) || lf.descent_nc_min <= 0.0 ||
        lf.descent_nc_min > lf.descent_nc_max || !std::isfinite(lf.steady_nc_min) || !std::isfinite(lf.steady_nc_max) ||
        lf.steady_nc_min <= 0.0 || lf.steady_nc_min > lf.steady_nc_max) {
      throw std::invalid_argument("optim.lifecycle nc_{min,max} must satisfy 0 < min <= max");
    }
    if (lf.history_len < 0 || lf.history_len > 16 || !std::isfinite(lf.history_vram_budget_gib) ||
        lf.history_vram_budget_gib <= 0.0 || !std::isfinite(lf.history_gamma) || lf.history_gamma <= 0.0 ||
        lf.history_gamma > 1.0 || !std::isfinite(lf.history_sigma_fs) || lf.history_sigma_fs <= 0.0 ||
        !std::isfinite(lf.history_gauge_weight) || lf.history_gauge_weight < 0.0 ||
        !std::isfinite(lf.history_alpha_target) || lf.history_alpha_target <= 0.0 || lf.history_alpha_target >= 1.0 ||
        lf.alpha_ramp_steps < 0) {
      throw std::invalid_argument("optim.lifecycle history parameters invalid");
    }
    if (!std::isfinite(lf.downshift_vpe_mult) || lf.downshift_vpe_mult <= 1.0 || !std::isfinite(lf.downshift_fs_mult) ||
        lf.downshift_fs_mult <= 1.0 || !std::isfinite(lf.plateau_downshift_vpe_mult) ||
        lf.plateau_downshift_vpe_mult <= 1.0) {
      throw std::invalid_argument("optim.lifecycle downshift multipliers must be > 1.0");
    }
    if (lf.plateau_window < 2 || !std::isfinite(lf.plateau_z) || lf.plateau_z < 0.0 || lf.max_plateau_bursts < 0 ||
        !std::isfinite(lf.plateau_burst_frac) || lf.plateau_burst_frac < 0.0 || lf.plateau_burst_frac > 1.0 ||
        lf.plateau_burst_min_steps < 1 || lf.plateau_burst_max_steps < lf.plateau_burst_min_steps) {
      throw std::invalid_argument("optim.lifecycle plateau_break parameters invalid");
    }
    if (!std::isfinite(lf.temp_alpha_min) || lf.temp_alpha_min <= 0.0 || lf.temp_alpha_min > 2.0 ||
        !std::isfinite(lf.temp_alpha_init) || lf.temp_alpha_init < lf.temp_alpha_min || lf.temp_alpha_init > 2.0 ||
        !std::isfinite(lf.temp_ess_start) || lf.temp_ess_start <= 0.0 || lf.temp_ess_start > 1.0 ||
        !std::isfinite(lf.temp_ess_end) || lf.temp_ess_end <= 0.0 || lf.temp_ess_end > 1.0 ||
        !std::isfinite(lf.temp_anneal_frac) || lf.temp_anneal_frac <= 0.0 || lf.temp_anneal_frac > 1.0 ||
        !std::isfinite(lf.temp_ctrl_gain) || lf.temp_ctrl_gain < 0.0 || !std::isfinite(lf.temp_logw_clip) ||
        lf.temp_logw_clip < 0.0) {
      throw std::invalid_argument("optim.lifecycle tempering parameters invalid");
    }
    if (!std::isfinite(lf.polish_frac) || lf.polish_frac < 0.0 || lf.polish_frac > 1.0 || lf.polish_min_steps < 0 ||
        !std::isfinite(lf.polish_hist_vpe_max) || lf.polish_hist_vpe_max <= 0.0 ||
        !std::isfinite(lf.polish_hist_fs_max) || lf.polish_hist_fs_max <= 0.0 ||
        !std::isfinite(lf.polish_lr_min_ratio) || lf.polish_lr_min_ratio <= 0.0 || lf.polish_lr_min_ratio > 1.0) {
      throw std::invalid_argument("optim.lifecycle polish parameters invalid");
    }
    if (lf.ps_clip_min_electrons < 1 || !std::isfinite(lf.ps_clip_c_o) || lf.ps_clip_c_o < 0.0 ||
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
  std::string raw_num;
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
    while (pos_ < s_.size() && std::isspace(static_cast<unsigned char>(s_[pos_])))
      ++pos_;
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
      if (ch >= '0' && ch <= '9')
        code |= static_cast<std::uint32_t>(ch - '0');
      else if (ch >= 'a' && ch <= 'f')
        code |= static_cast<std::uint32_t>(10 + (ch - 'a'));
      else if (ch >= 'A' && ch <= 'F')
        code |= static_cast<std::uint32_t>(10 + (ch - 'A'));
      else
        throw std::invalid_argument("Invalid hex digit in \\uXXXX JSON escape");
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
    if (c == '{')
      return parse_obj();
    if (c == '[')
      return parse_arr();
    if (c == '"') {
      JsonVal v;
      v.type = JsonVal::kStr;
      v.str = parse_string();
      return v;
    }
    if (c == 't' || c == 'f')
      return parse_bool();
    if (c == 'n')
      return parse_null();
    return parse_number();
  }

  std::string parse_string() {
    if (get() != '"')
      throw std::invalid_argument("Expected '\"' in JSON");
    std::string out;
    while (pos_ < s_.size()) {
      const char c = get();
      if (c == '"')
        return out;
      if (c == '\\') {
        if (pos_ >= s_.size())
          throw std::invalid_argument("Unterminated escape in JSON string");
        const char esc = get();
        switch (esc) {
          case '"':
            out.push_back('"');
            break;
          case '\\':
            out.push_back('\\');
            break;
          case '/':
            out.push_back('/');
            break;
          case 'b':
            out.push_back('\b');
            break;
          case 'f':
            out.push_back('\f');
            break;
          case 'n':
            out.push_back('\n');
            break;
          case 'r':
            out.push_back('\r');
            break;
          case 't':
            out.push_back('\t');
            break;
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
    if (peek() == '-' || peek() == '+')
      ++pos_;
    while (pos_ < s_.size() && (std::isdigit(static_cast<unsigned char>(s_[pos_])) || s_[pos_] == '.' ||
                                s_[pos_] == 'e' || s_[pos_] == 'E' || s_[pos_] == '+' || s_[pos_] == '-')) {
      ++pos_;
    }
    if (pos_ == start)
      throw std::invalid_argument("Expected number in JSON");
    JsonVal v;
    v.type = JsonVal::kNum;
    v.raw_num = s_.substr(start, pos_ - start);
    v.num = std::stod(v.raw_num);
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
      if (c == ']')
        break;
      if (c != ',')
        throw std::invalid_argument("Expected ',' or ']' in JSON array");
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
      if (get() != ':')
        throw std::invalid_argument("Expected ':' after JSON key");
      v.obj[k] = parse_value();
      skip_ws();
      const char c = get();
      if (c == '}')
        break;
      if (c != ',')
        throw std::invalid_argument("Expected ',' or '}' in JSON object");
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
      case '"':
        out += "\\\"";
        break;
      case '\\':
        out += "\\\\";
        break;
      case '\b':
        out += "\\b";
        break;
      case '\f':
        out += "\\f";
        break;
      case '\n':
        out += "\\n";
        break;
      case '\r':
        out += "\\r";
        break;
      case '\t':
        out += "\\t";
        break;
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
  if (s == "fixed")
    return DampingMode::Fixed;
  if (s == "decay")
    return DampingMode::Decay;
  if (s == "spectral")
    return DampingMode::Spectral;
  if (s == "variance")
    return DampingMode::Variance;
  if (s == "adaptive")
    return DampingMode::Adaptive;
  throw std::invalid_argument("Unknown damping_mode: " + s);
}

std::string damping_mode_str(DampingMode m) {
  switch (m) {
    case DampingMode::Fixed:
      return "fixed";
    case DampingMode::Decay:
      return "decay";
    case DampingMode::Spectral:
      return "spectral";
    case DampingMode::Variance:
      return "variance";
    case DampingMode::Adaptive:
      return "adaptive";
  }
  return "fixed";
}

GramMode parse_gram_mode(const std::string& s) {
  if (s == "auto")
    return GramMode::Auto;
  if (s == "dense")
    return GramMode::Dense;
  if (s == "sharded")
    return GramMode::Sharded;
  if (s == "streaming")
    return GramMode::Streaming;
  if (s == "nystrom")
    return GramMode::Nystrom;
  throw std::invalid_argument("Unknown gram_mode: " + s);
}

std::string gram_mode_str(GramMode m) {
  switch (m) {
    case GramMode::Auto:
      return "auto";
    case GramMode::Dense:
      return "dense";
    case GramMode::Sharded:
      return "sharded";
    case GramMode::Streaming:
      return "streaming";
    case GramMode::Nystrom:
      return "nystrom";
  }
  return "auto";
}

WeightDecayMode parse_wd_mode(const std::string& s) {
  if (s == "none")
    return WeightDecayMode::None;
  if (s == "decoupled")
    return WeightDecayMode::Decoupled;
  if (s == "nullspace")
    return WeightDecayMode::Nullspace;
  if (s == "nullspace_anchor")
    return WeightDecayMode::NullspaceAnchor;
  if (s == "nullspace_spherical")
    return WeightDecayMode::NullspaceSpherical;
  throw std::invalid_argument("Unknown weight_decay_mode: " + s);
}

std::string wd_mode_str(WeightDecayMode m) {
  switch (m) {
    case WeightDecayMode::None:
      return "none";
    case WeightDecayMode::Decoupled:
      return "decoupled";
    case WeightDecayMode::Nullspace:
      return "nullspace";
    case WeightDecayMode::NullspaceAnchor:
      return "nullspace_anchor";
    case WeightDecayMode::NullspaceSpherical:
      return "nullspace_spherical";
  }
  return "nullspace";
}

EkfacMode parse_ekfac_mode(const std::string& s) {
  if (s == "trace_matched")
    return EkfacMode::TraceMatched;
  if (s == "floor_kfac")
    return EkfacMode::FloorKfac;
  if (s == "raw")
    return EkfacMode::Raw;
  if (s == "centered_shrink" || s == "centered")
    return EkfacMode::CenteredShrink;
  throw std::invalid_argument("Unknown ekfac_mode: " + s);
}

std::string ekfac_mode_str(EkfacMode m) {
  switch (m) {
    case EkfacMode::TraceMatched:
      return "trace_matched";
    case EkfacMode::FloorKfac:
      return "floor_kfac";
    case EkfacMode::Raw:
      return "raw";
    case EkfacMode::CenteredShrink:
      return "centered_shrink";
  }
  return "trace_matched";
}

enum class FieldKind {
  Bool,
  Int,
  Int64,
  SizeT,
  Double,
  String,
  OptBool,
  SpinInBackbone,
  TargetMj,
  DampingModeE,
  EkfacModeE,
  GramModeE,
  NystromDiagRegE,
  WdModeE,
  TrustMetricE,
  SolverTypeE,
  KfacDiagModeE,
  AlphaModeE,
  SubsampleModeE,
  MomentumGainModeE,
  ResUseGeodesic,
  GeodesicGuardBool,
};

enum class RangeRule {
  None,
  MinIncl,
  MinExcl,
  MaxIncl,
  Closed,
  HalfOpenLo,
  HalfOpenHi,
  Open,
};

enum class ValidateScope {
  Always,
  AdamEkSpring,
  SecondOrder,
  Round2Enabled,
  CoreHoleEnabled,
  LifecycleEnabled,
  NodusFormer,
  FirNodusFormer,
};

struct FieldDesc {
  const char* path = "";
  FieldKind kind = FieldKind::Bool;
  void* (*mut_ptr)(FermiNetConfig&) = nullptr;
  const void* (*const_ptr)(const FermiNetConfig&) = nullptr;
  ValidateScope scope = ValidateScope::Always;
  RangeRule range = RangeRule::None;
  double lo = 0.0;
  double hi = 0.0;
  bool emit_in_json = true;
  const char* alias1 = nullptr;
  const char* alias2 = nullptr;
  void (*post_set)(FermiNetConfig&, const std::unordered_set<std::string>*) = nullptr;
};

bool parse_bool_strict(const std::string& raw) {
  if (raw == "true" || raw == "True" || raw == "TRUE" || raw == "1")
    return true;
  if (raw == "false" || raw == "False" || raw == "FALSE" || raw == "0")
    return false;
  throw std::invalid_argument("Invalid boolean string: '" + raw + "'");
}

int parse_int_strict(const std::string& raw) {
  std::size_t idx = 0;
  int v = std::stoi(raw, &idx);
  while (idx < raw.size() && std::isspace(static_cast<unsigned char>(raw[idx])))
    ++idx;
  if (idx != raw.size())
    throw std::invalid_argument("Invalid integer value: '" + raw + "'");
  return v;
}

std::int64_t parse_i64_strict(const std::string& raw) {
  std::size_t idx = 0;
  auto v = static_cast<std::int64_t>(std::stoll(raw, &idx));
  while (idx < raw.size() && std::isspace(static_cast<unsigned char>(raw[idx])))
    ++idx;
  if (idx != raw.size())
    throw std::invalid_argument("Invalid int64 value: '" + raw + "'");
  return v;
}

std::size_t parse_u64_strict(const std::string& raw) {
  for (char c : raw) {
    if (c == '-')
      throw std::invalid_argument("Invalid unsigned integer value: '" + raw + "'");
  }
  std::size_t idx = 0;
  auto v = static_cast<std::size_t>(std::stoull(raw, &idx));
  while (idx < raw.size() && std::isspace(static_cast<unsigned char>(raw[idx])))
    ++idx;
  if (idx != raw.size())
    throw std::invalid_argument("Invalid size_t value: '" + raw + "'");
  return v;
}

double parse_dbl_strict(const std::string& raw) {
  std::size_t idx = 0;
  double v = std::stod(raw, &idx);
  while (idx < raw.size() && std::isspace(static_cast<unsigned char>(raw[idx])))
    ++idx;
  if (idx != raw.size())
    throw std::invalid_argument("Invalid floating-point value: '" + raw + "'");
  return v;
}

std::string to_lower_ascii(std::string s) {
  std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
  return s;
}

SubsampleMode parse_subsample_mode(const std::string& s) {
  const std::string m = to_lower_ascii(s);
  if (m == "jittered_stratified" || m == "stratified")
    return SubsampleMode::JitteredStratified;
  if (m == "contiguous" || m == "rotating")
    return SubsampleMode::Contiguous;
  throw std::invalid_argument("Unknown subsample_mode: " + s);
}

const char* subsample_mode_str(SubsampleMode m) {
  switch (m) {
    case SubsampleMode::JitteredStratified:
      return "jittered_stratified";
    case SubsampleMode::Contiguous:
      return "contiguous";
  }
  return "jittered_stratified";
}

MomentumGainMode parse_momentum_gain_mode(const std::string& s) {
  const std::string m = to_lower_ascii(s);
  if (m == "unit_ema" || m == "unitema")
    return MomentumGainMode::UnitEma;
  if (m == "calibrated")
    return MomentumGainMode::Calibrated;
  if (m == "ema")
    return MomentumGainMode::Ema;
  throw std::invalid_argument("Unknown momentum_gain_mode: " + s);
}

const char* momentum_gain_mode_str(MomentumGainMode m) {
  switch (m) {
    case MomentumGainMode::Calibrated:
      return "calibrated";
    case MomentumGainMode::Ema:
      return "ema";
    case MomentumGainMode::UnitEma:
      return "unit_ema";
  }
  return "unit_ema";
}

TrustRegionMetric parse_trust_metric(const std::string& s) {
  const std::string m = to_lower_ascii(s);
  if (m == "none")
    return TrustRegionMetric::None;
  if (m == "fubini_study")
    return TrustRegionMetric::FubiniStudy;
  if (m == "damped_fubini_study")
    return TrustRegionMetric::DampedFubiniStudy;
  if (m == "fubini_study_pure")
    return TrustRegionMetric::FubiniStudyPure;
  if (m == "precond")
    return TrustRegionMetric::Precond;
  if (m == "euclidean")
    return TrustRegionMetric::Euclidean;
  if (m == "feff")
    return TrustRegionMetric::Feff;
  if (m == "hybrid_kl")
    return TrustRegionMetric::HybridKl;
  if (m == "subspace_kl")
    return TrustRegionMetric::SubspaceKl;
  if (m == "ekfac_kl")
    return TrustRegionMetric::EkfacKl;
  throw std::invalid_argument("Unknown trust_region_metric: " + s);
}

const char* trust_metric_str(TrustRegionMetric m) {
  switch (m) {
    case TrustRegionMetric::None:
      return "none";
    case TrustRegionMetric::FubiniStudy:
      return "fubini_study";
    case TrustRegionMetric::DampedFubiniStudy:
      return "damped_fubini_study";
    case TrustRegionMetric::FubiniStudyPure:
      return "fubini_study_pure";
    case TrustRegionMetric::Precond:
      return "precond";
    case TrustRegionMetric::Euclidean:
      return "euclidean";
    case TrustRegionMetric::Feff:
      return "feff";
    case TrustRegionMetric::HybridKl:
      return "hybrid_kl";
    case TrustRegionMetric::SubspaceKl:
      return "subspace_kl";
    case TrustRegionMetric::EkfacKl:
      return "ekfac_kl";
  }
  return "hybrid_kl";
}

SolverType parse_solver_type(const std::string& s) {
  const std::string m = to_lower_ascii(s);
  if (m == "cholesky")
    return SolverType::Cholesky;
  if (m == "eigh")
    return SolverType::Eigh;
  throw std::invalid_argument("Unknown solver: " + s);
}

const char* solver_type_str(SolverType m) {
  switch (m) {
    case SolverType::Cholesky:
      return "cholesky";
    case SolverType::Eigh:
      return "eigh";
  }
  return "cholesky";
}

KfacGenericDiagMode parse_kfac_diag_mode(const std::string& s) {
  const std::string m = to_lower_ascii(s);
  if (m == "per_walker_exact")
    return KfacGenericDiagMode::PerWalkerExact;
  if (m == "kfac_jax_naive")
    return KfacGenericDiagMode::KfacJaxNaive;
  throw std::invalid_argument("Unknown generic_diag_mode: " + s);
}

const char* kfac_diag_mode_str(KfacGenericDiagMode m) {
  switch (m) {
    case KfacGenericDiagMode::PerWalkerExact:
      return "per_walker_exact";
    case KfacGenericDiagMode::KfacJaxNaive:
      return "kfac_jax_naive";
  }
  return "per_walker_exact";
}

AlphaScheduleMode parse_alpha_mode(const std::string& s) {
  const std::string m = to_lower_ascii(s);
  if (m == "fixed")
    return AlphaScheduleMode::Fixed;
  if (m == "decay")
    return AlphaScheduleMode::Decay;
  if (m == "cosine")
    return AlphaScheduleMode::Cosine;
  throw std::invalid_argument("Unknown alpha_mode: " + s);
}

const char* alpha_mode_str(AlphaScheduleMode m) {
  switch (m) {
    case AlphaScheduleMode::Fixed:
      return "fixed";
    case AlphaScheduleMode::Decay:
      return "decay";
    case AlphaScheduleMode::Cosine:
      return "cosine";
  }
  return "fixed";
}

NystromDiagReg parse_nystrom_diag_reg(const std::string& s) {
  const std::string m = to_lower_ascii(s);
  if (m == "tail_mean")
    return NystromDiagReg::TailMean;
  if (m == "woodbury")
    return NystromDiagReg::Woodbury;
  if (m == "projected")
    return NystromDiagReg::Projected;
  throw std::invalid_argument("Unknown nystrom_diagonal_reg: " + s);
}

const char* nystrom_diag_reg_str(NystromDiagReg m) {
  switch (m) {
    case NystromDiagReg::TailMean:
      return "tail_mean";
    case NystromDiagReg::Woodbury:
      return "woodbury";
    case NystromDiagReg::Projected:
      return "projected";
  }
  return "tail_mean";
}

template <typename T>
struct KindOf;
template <>
struct KindOf<bool> {
  static constexpr FieldKind value = FieldKind::Bool;
};
template <>
struct KindOf<int> {
  static constexpr FieldKind value = FieldKind::Int;
};
template <>
struct KindOf<std::int64_t> {
  static constexpr FieldKind value = FieldKind::Int64;
};
template <>
struct KindOf<std::size_t> {
  static constexpr FieldKind value = FieldKind::SizeT;
};
template <>
struct KindOf<double> {
  static constexpr FieldKind value = FieldKind::Double;
};
template <>
struct KindOf<std::string> {
  static constexpr FieldKind value = FieldKind::String;
};
template <>
struct KindOf<std::optional<bool>> {
  static constexpr FieldKind value = FieldKind::OptBool;
};
template <>
struct KindOf<DampingMode> {
  static constexpr FieldKind value = FieldKind::DampingModeE;
};
template <>
struct KindOf<EkfacMode> {
  static constexpr FieldKind value = FieldKind::EkfacModeE;
};
template <>
struct KindOf<GramMode> {
  static constexpr FieldKind value = FieldKind::GramModeE;
};
template <>
struct KindOf<NystromDiagReg> {
  static constexpr FieldKind value = FieldKind::NystromDiagRegE;
};
template <>
struct KindOf<WeightDecayMode> {
  static constexpr FieldKind value = FieldKind::WdModeE;
};
template <>
struct KindOf<TrustRegionMetric> {
  static constexpr FieldKind value = FieldKind::TrustMetricE;
};
template <>
struct KindOf<SolverType> {
  static constexpr FieldKind value = FieldKind::SolverTypeE;
};
template <>
struct KindOf<KfacGenericDiagMode> {
  static constexpr FieldKind value = FieldKind::KfacDiagModeE;
};
template <>
struct KindOf<AlphaScheduleMode> {
  static constexpr FieldKind value = FieldKind::AlphaModeE;
};
template <>
struct KindOf<SubsampleMode> {
  static constexpr FieldKind value = FieldKind::SubsampleModeE;
};
template <>
struct KindOf<MomentumGainMode> {
  static constexpr FieldKind value = FieldKind::MomentumGainModeE;
};

#define FD_ENTRY_BASE(path_str, member)                                                      \
  FieldDesc {                                                                                \
    path_str, KindOf<std::decay_t<decltype(std::declval<FermiNetConfig&>().member)>>::value, \
        +[](FermiNetConfig& c) -> void* { return &(c.member); },                             \
        +[](const FermiNetConfig& c) -> const void* { return &(c.member); }                  \
  }

#define FD_ENTRY_EX(path_str, member, ...)                                                   \
  FieldDesc {                                                                                \
    path_str, KindOf<std::decay_t<decltype(std::declval<FermiNetConfig&>().member)>>::value, \
        +[](FermiNetConfig& c) -> void* { return &(c.member); },                             \
        +[](const FermiNetConfig& c) -> const void* { return &(c.member); }, __VA_ARGS__     \
  }

#define FD_SELECT(_1, _2, _3, _4, _5, _6, _7, _8, _9, _10, NAME, ...) NAME
#define FD_ENTRY(...)                                                                                               \
  FD_SELECT(__VA_ARGS__, FD_ENTRY_EX, FD_ENTRY_EX, FD_ENTRY_EX, FD_ENTRY_EX, FD_ENTRY_EX, FD_ENTRY_EX, FD_ENTRY_EX, \
            FD_ENTRY_EX, FD_ENTRY_BASE, _)(__VA_ARGS__)

#define FD_CUSTOM_BASE(path_str, kind_val, member)                               \
  FieldDesc {                                                                    \
    path_str, kind_val, +[](FermiNetConfig& c) -> void* { return &(c.member); }, \
        +[](const FermiNetConfig& c) -> const void* { return &(c.member); }      \
  }

#define FD_CUSTOM_EX(path_str, kind_val, member, ...)                                    \
  FieldDesc {                                                                            \
    path_str, kind_val, +[](FermiNetConfig& c) -> void* { return &(c.member); },         \
        +[](const FermiNetConfig& c) -> const void* { return &(c.member); }, __VA_ARGS__ \
  }

#define FD_CUSTOM(...)                                                                                       \
  FD_SELECT(__VA_ARGS__, FD_CUSTOM_EX, FD_CUSTOM_EX, FD_CUSTOM_EX, FD_CUSTOM_EX, FD_CUSTOM_EX, FD_CUSTOM_EX, \
            FD_CUSTOM_EX, FD_CUSTOM_BASE, _, _)(__VA_ARGS__)

#define FD_SYM_BLOCK(pfx, member)                                                                                     \
  FD_ENTRY(pfx ".enabled", member.enabled), FD_ENTRY(pfx ".weight", member.weight),                                   \
      FD_ENTRY(pfx ".omega_symm_var", member.omega_symm_var),                                                         \
      FD_ENTRY(pfx ".equalize_residuals", member.equalize_residuals),                                                 \
      FD_ENTRY(pfx ".clip_log_ratio", member.clip_log_ratio),                                                         \
      FD_ENTRY(pfx ".clip_symm_ratio", member.clip_symm_ratio),                                                       \
      FD_ENTRY(pfx ".rollback_threshold", member.rollback_threshold),                                                 \
      FD_ENTRY(pfx ".rollback_interval", member.rollback_interval), FD_ENTRY(pfx ".group", member.group),             \
      FD_ENTRY(pfx ".irrep", member.irrep), FD_ENTRY(pfx ".spin_flip", member.spin_flip),                             \
      FD_ENTRY(pfx ".spin_parity", member.spin_parity), FD_ENTRY(pfx ".primary_axis", member.primary_axis),           \
      FD_ENTRY(pfx ".component", member.component), FD_ENTRY(pfx ".include_inversion", member.include_inversion),     \
      FD_ENTRY(pfx ".use_c3_only", member.use_c3_only), FD_ENTRY(pfx ".random_so3_weight", member.random_so3_weight), \
      FD_ENTRY(pfx ".log_ratio_clip", member.log_ratio_clip), FD_ENTRY(pfx ".axis", member.axis),                     \
      FD_ENTRY(pfx ".target", member.target), FD_ENTRY(pfx ".angle", member.angle),                                   \
      FD_ENTRY(pfx ".origin.0", member.origin[0], ValidateScope::Always, RangeRule::None, 0.0, 0.0, false,            \
               pfx ".origin_x"),                                                                                      \
      FD_ENTRY(pfx ".origin.1", member.origin[1], ValidateScope::Always, RangeRule::None, 0.0, 0.0, false,            \
               pfx ".origin_y"),                                                                                      \
      FD_ENTRY(pfx ".origin.2", member.origin[2], ValidateScope::Always, RangeRule::None, 0.0, 0.0, false,            \
               pfx ".origin_z")

#define FD_EKSPRING_COMMON(pfx, member)                                                                               \
  FD_ENTRY(pfx ".lr.rate", member.lr.rate), FD_ENTRY(pfx ".lr.decay", member.lr.decay),                               \
      FD_ENTRY(pfx ".lr.delay", member.lr.delay), FD_ENTRY(pfx ".step_scale", member.step_scale),                     \
      FD_ENTRY(pfx ".lr_damping_coscale", member.lr_damping_coscale, ValidateScope::Always, RangeRule::MinIncl, 0.0), \
      FD_ENTRY(pfx ".damping_noise_floor_scale", member.damping_noise_floor_scale, ValidateScope::Always,             \
               RangeRule::MinIncl, 0.0),                                                                              \
      FD_ENTRY(pfx ".subsample_mode", member.subsample_mode),                                                         \
      FD_ENTRY(pfx ".alpha", member.alpha.alpha, ValidateScope::Always, RangeRule::HalfOpenLo, 0.0, 1.0),             \
      FD_ENTRY(pfx ".alpha_mode", member.alpha.mode), FD_ENTRY(pfx ".alpha_min", member.alpha.alpha_min),             \
      FD_ENTRY(pfx ".alpha_decay", member.alpha.alpha_decay), FD_ENTRY(pfx ".alpha_delay", member.alpha.alpha_delay), \
      FD_ENTRY(pfx ".momentum", member.momentum.mu), FD_ENTRY(pfx ".momentum_init", member.momentum.mu_init),         \
      FD_ENTRY(pfx ".momentum_warmup", member.momentum.warmup_steps),                                                 \
      FD_ENTRY(pfx ".momentum_gain_mode", member.momentum_gain_mode),                                                 \
      FD_ENTRY(pfx ".damping", member.damping.damping, ValidateScope::Always, RangeRule::MinExcl, 0.0),               \
      FD_ENTRY(pfx ".min_damping", member.damping.damping_min, ValidateScope::Always, RangeRule::MinIncl, 0.0),       \
      FD_ENTRY(pfx ".max_damping", member.damping.damping_max, ValidateScope::Always, RangeRule::MinExcl, 0.0),       \
      FD_ENTRY(pfx ".damping_mode", member.damping.mode),                                                             \
      FD_ENTRY(pfx ".damping_decay", member.damping.damping_decay, ValidateScope::Always, RangeRule::MinIncl, 0.0),   \
      FD_ENTRY(pfx ".damping_delay", member.damping.damping_delay, ValidateScope::Always, RangeRule::MinIncl, 0.0),   \
      FD_ENTRY(pfx ".spectral_scale", member.damping.spectral_scale),                                                 \
      FD_ENTRY(pfx ".var_ema_decay", member.damping.var_ema_decay), FD_ENTRY(pfx ".l2_reg", member.l2_reg),           \
      FD_ENTRY(pfx ".cov_ema_decay", member.cov_ema_decay, ValidateScope::Always, RangeRule::HalfOpenLo, 0.0, 1.0),   \
      FD_ENTRY(pfx ".cov_update_every", member.cov_update_every, ValidateScope::Always, RangeRule::MinIncl, 1.0),     \
      FD_ENTRY(pfx ".eig_update_every", member.eig_update_every, ValidateScope::Always, RangeRule::MinIncl, 0.0),     \
      FD_ENTRY(pfx ".cov_warmup_steps", member.cov_warmup_steps, ValidateScope::Always, RangeRule::MinIncl, 0.0),     \
      FD_ENTRY(pfx ".use_ekfac", member.use_ekfac), FD_ENTRY(pfx ".ekfac_mode", member.ekfac_mode),                   \
      FD_ENTRY(pfx ".centered_shrink_tau", member.centered_shrink_tau, ValidateScope::Always, RangeRule::Closed, 0.0, \
               1.0),                                                                                                  \
      FD_ENTRY(pfx ".center_diag", member.center_diag), FD_ENTRY(pfx ".use_pi_damping", member.use_pi_damping),       \
      FD_ENTRY(pfx ".ekfac_ema_decay", member.ekfac_ema_decay, ValidateScope::Always, RangeRule::HalfOpenLo, 0.0,     \
               1.0),                                                                                                  \
      FD_ENTRY(pfx ".diag_raw_ekfac", member.diag_raw_ekfac),                                                         \
      FD_ENTRY(pfx ".envelope_pi_damping_mult", member.envelope_pi_damping_mult, ValidateScope::Always,               \
               RangeRule::MinExcl, 0.0),                                                                              \
      FD_ENTRY(pfx ".envelope_sigma_damping_mult", member.envelope_sigma_damping_mult, ValidateScope::Always,         \
               RangeRule::MinExcl, 0.0),                                                                              \
      FD_ENTRY(pfx ".det_weights_damping_mult", member.det_weights_damping_mult, ValidateScope::Always,               \
               RangeRule::MinExcl, 0.0),                                                                              \
      FD_ENTRY(pfx ".lowrank_v_damping_mult", member.lowrank_v_damping_mult, ValidateScope::Always,                   \
               RangeRule::MinExcl, 0.0),                                                                              \
      FD_ENTRY(pfx ".det_weights_wd", member.det_weights_wd, ValidateScope::Always, RangeRule::MinIncl, 0.0),         \
      FD_ENTRY(pfx ".norm_constraint", member.norm_anneal.nc_init),                                                   \
      FD_ENTRY(pfx ".norm_constraint_min", member.norm_anneal.nc_min),                                                \
      FD_ENTRY(pfx ".norm_constraint_anneal_steps", member.norm_anneal.anneal_steps, ValidateScope::Always,           \
               RangeRule::None, 0.0, 0.0, true, pfx ".norm_anneal_steps"),                                            \
      FD_ENTRY(pfx ".trust_region_mode", member.trust_region_mode),                                                   \
      FD_ENTRY(pfx ".use_oos_trust_region", member.use_oos_trust_region),                                             \
      FD_ENTRY(pfx ".oos_subsample_size", member.oos_subsample_size),                                                 \
      FD_ENTRY(pfx ".oos_fs_scale", member.oos_fs_scale, ValidateScope::Always, RangeRule::MinExcl, 0.0),             \
      FD_ENTRY(pfx ".constrain_momentum", member.constrain_momentum),                                                 \
      FD_ENTRY(pfx ".anti_windup_factor", member.anti_windup_factor),                                                 \
      FD_ENTRY(pfx ".disjoint_grad", member.disjoint_grad), FD_ENTRY(pfx ".solver", member.solver),                   \
      FD_ENTRY(pfx ".mean_score_weight", member.mean_score_weight),                                                   \
      FD_ENTRY(pfx ".clip_local_energy", member.clip_local_energy),                                                   \
      FD_ENTRY(pfx ".clip_from_median", member.clip_from_median),                                                     \
      FD_ENTRY(pfx ".center_at_clipped_energy", member.center_at_clipped_energy),                                     \
      FD_ENTRY(pfx ".weight_decay", member.weight_decay),                                                             \
      FD_ENTRY(pfx ".weight_decay_mode", member.weight_decay_mode),                                                   \
      FD_ENTRY(pfx ".geodesic_max_ratio", member.geodesic_max_ratio, ValidateScope::Always, RangeRule::MinIncl, 0.0), \
      FD_ENTRY(pfx ".geodesic_warmup_steps", member.geodesic_warmup_steps, ValidateScope::Always, RangeRule::MinIncl, \
               0.0),                                                                                                  \
      FD_ENTRY(pfx ".geodesic_full_batch_vjp", member.geodesic_full_batch_vjp),                                       \
      FD_ENTRY(pfx ".geodesic_vjp_batch_size", member.geodesic_vjp_batch_size),                                       \
      FD_ENTRY(pfx ".geodesic_self_curvature", member.geodesic_self_curvature),                                       \
      FD_ENTRY(pfx ".geodesic_compare_tangent", member.geodesic_compare_tangent),                                     \
      FD_ENTRY(pfx ".geodesic_min_fs_norm", member.geodesic_min_fs_norm, ValidateScope::Always, RangeRule::MinIncl,   \
               0.0),                                                                                                  \
      FD_ENTRY(pfx ".geodesic_clip_mad", member.geodesic_clip_mad, ValidateScope::Always, RangeRule::MinIncl, 0.0),   \
      FD_ENTRY(pfx ".geodesic_damping", member.geodesic_damping, ValidateScope::Always, RangeRule::MinIncl, 0.0),     \
      FD_ENTRY(pfx ".geodesic_oos_guard", member.geodesic_oos_guard),                                                 \
      FD_CUSTOM(pfx ".geodesic_guard", FieldKind::GeodesicGuardBool, member.geodesic_guard, ValidateScope::Always,    \
                RangeRule::None, 0.0, 0.0, false),                                                                    \
      FD_ENTRY(pfx ".geodesic_guard_min_ess", member.geodesic_guard.min_ess),                                         \
      FD_ENTRY(pfx ".geodesic_guard_max_defect", member.geodesic_guard.max_defect),                                   \
      FD_ENTRY(pfx ".adaptive_fs_tr", member.adaptive_fs_tr),                                                         \
      FD_ENTRY(pfx ".adaptive_fs_nc_min", member.adaptive_fs_nc_min, ValidateScope::Always, RangeRule::MinExcl, 0.0), \
      FD_ENTRY(pfx ".adaptive_fs_nc_max", member.adaptive_fs_nc_max, ValidateScope::Always, RangeRule::MinExcl, 0.0), \
      FD_ENTRY(pfx ".adaptive_fs_target_defect", member.adaptive_fs_target_defect, ValidateScope::Always,             \
               RangeRule::MinExcl, 0.0),                                                                              \
      FD_ENTRY(pfx ".adaptive_fs_min_ess", member.adaptive_fs_min_ess, ValidateScope::Always, RangeRule::Closed, 0.0, \
               1.0),                                                                                                  \
      FD_ENTRY(pfx ".adaptive_fs_grow", member.adaptive_fs_grow, ValidateScope::Always, RangeRule::MinIncl, 1.0),     \
      FD_ENTRY(pfx ".adaptive_fs_shrink", member.adaptive_fs_shrink, ValidateScope::Always, RangeRule::HalfOpenLo,    \
               0.0, 1.0),                                                                                             \
      FD_ENTRY(pfx ".ring_decay", member.ring_decay, ValidateScope::Always, RangeRule::HalfOpenLo, 0.0, 1.0),         \
      FD_ENTRY(pfx ".ring_geodesic_sigma_fs", member.ring_geodesic_sigma_fs, ValidateScope::Always,                   \
               RangeRule::MinIncl, 0.0),                                                                              \
      FD_ENTRY(pfx ".ring_reset_fs_norm", member.ring_reset_fs_norm, ValidateScope::Always, RangeRule::MinIncl, 0.0), \
      FD_ENTRY(pfx ".ring_vram_budget_gib", member.ring_vram_budget_gib, ValidateScope::Always, RangeRule::MinIncl,   \
               0.0)

const std::vector<FieldDesc>& field_table() {
  static const std::vector<FieldDesc> kFields =
      []() {
        std::vector<FieldDesc> f =
            {
                FD_ENTRY("batch_size", batch_size, ValidateScope::Always, RangeRule::MinExcl, 0.0),
                FD_ENTRY("use_x64", use_x64),
                FD_ENTRY("config_module", config_module),

                FD_ENTRY("system.ndim", system.ndim),
                FD_ENTRY("system.parity", system.parity),
                FD_ENTRY("system.charge", system.charge),
                FD_ENTRY("system.spin", system.spin),
                FD_ENTRY("system.units", system.units),
                FD_ENTRY("system.states", system.states),
                FD_ENTRY("system.ecp", system.ecp),
                FD_ENTRY("system.ecp_quadrature_id", system.ecp_quadrature_id),
                FD_ENTRY("system.make_local_energy_fn", system.make_local_energy_fn),
                FD_ENTRY("system.gen_ecp.enabled", system.gen_ecp.enabled),
                FD_ENTRY("system.gen_ecp.path", system.gen_ecp.path),
                FD_ENTRY("system.gen_ecp.up_to_l", system.gen_ecp.up_to_l),
                FD_ENTRY("system.gen_ecp.quadrature_id", system.gen_ecp.quadrature_id),
                FD_ENTRY("system.pseudo_hamiltonian.enabled", system.pseudo_hamiltonian.enabled),
                FD_ENTRY("system.pseudo_hamiltonian.path", system.pseudo_hamiltonian.path),
                FD_ENTRY("system.relativistic.hamiltonian", system.relativistic.hamiltonian),
                FD_ENTRY("system.relativistic.speed_of_light", system.relativistic.speed_of_light),
                FD_ENTRY("system.relativistic.zora_potential", system.relativistic.zora_potential),
                FD_ENTRY("system.relativistic.spin_orbit", system.relativistic.spin_orbit),
                FD_ENTRY("system.relativistic.nuclear_singularity", system.relativistic.nuclear_singularity),
                FD_ENTRY("system.relativistic.singularity_radius", system.relativistic.singularity_radius),
                FD_ENTRY("system.relativistic.spin_representation", system.relativistic.spin_representation),
                FD_ENTRY("system.relativistic.spin_backbone_max_electrons",
                         system.relativistic.spin_backbone_max_electrons),
                FD_ENTRY("system.relativistic.so_adapted_orbitals", system.relativistic.so_adapted_orbitals),
                FD_ENTRY("system.relativistic.thomson_cusp", system.relativistic.thomson_cusp),
                FD_ENTRY("system.relativistic.marginal_spin_max_electrons",
                         system.relativistic.marginal_spin_max_electrons),
                FD_ENTRY("system.relativistic.so_screening", system.relativistic.so_screening),
                FD_ENTRY("system.relativistic.has_target_mj", system.relativistic.has_target_mj),
                FD_CUSTOM("system.relativistic.target_mj", FieldKind::TargetMj, system.relativistic),
                FD_ENTRY("system.relativistic.mj_projection_order", system.relativistic.mj_projection_order),
                FD_ENTRY("system.relativistic.so_ecp_quad_points", system.relativistic.so_ecp_quad_points),
                FD_ENTRY("system.relativistic.so_ecp", system.relativistic.so_ecp),
                FD_ENTRY("system.relativistic.j0_projection", system.relativistic.j0_projection),

                FD_ENTRY("mcmc.burn_in", mcmc.burn_in),
                FD_ENTRY("mcmc.restore_burn_in", mcmc.restore_burn_in),
                FD_ENTRY("mcmc.steps", mcmc.steps),
                FD_ENTRY("mcmc.init_width", mcmc.init_width),
                FD_ENTRY("mcmc.move_width", mcmc.move_width),
                FD_ENTRY("mcmc.adapt_frequency", mcmc.adapt_frequency),
                FD_ENTRY("mcmc.use_hmc", mcmc.use_hmc),
                FD_ENTRY("mcmc.num_leapfrog_steps", mcmc.num_leapfrog_steps),
                FD_ENTRY("mcmc.blocks", mcmc.blocks),
                FD_ENTRY("mcmc.scale_by_nuclear_distance", mcmc.scale_by_nuclear_distance),
                FD_ENTRY("mcmc.kernel", mcmc.kernel),
                FD_ENTRY("mcmc.adapt_mode", mcmc.adapt_mode),
                FD_ENTRY("mcmc.target_acceptance", mcmc.target_acceptance),
                FD_ENTRY("mcmc.scale_mode", mcmc.scale_mode),
                FD_ENTRY("mcmc.core_scale", mcmc.core_scale),
                FD_ENTRY("mcmc.drift_damping", mcmc.drift_damping),
                FD_ENTRY("mcmc.max_drift_norm", mcmc.max_drift_norm, ValidateScope::Always, RangeRule::None, 0.0, 0.0,
                         true, "mcmc.unr_max_global_drift_norm"),
                FD_ENTRY("mcmc.momentum_persistence", mcmc.momentum_persistence, ValidateScope::Always, RangeRule::None,
                         0.0, 0.0, true, "mcmc.unr_momentum_persistence"),
                FD_ENTRY("mcmc.metric_drift", mcmc.metric_drift, ValidateScope::Always, RangeRule::None, 0.0, 0.0, true,
                         "mcmc.unr_metric_drift"),
                FD_ENTRY("mcmc.single_electron_steps", mcmc.single_electron_steps),
                FD_ENTRY("mcmc.mtm_trials", mcmc.mtm_trials),
                FD_ENTRY("mcmc.spin_sampling", mcmc.spin_sampling),
                FD_ENTRY("mcmc.spin_flips", mcmc.spin_flips),
                FD_ENTRY("smc.enabled", smc.enabled),
                FD_ENTRY("smc.ess_threshold", smc.ess_threshold),
                FD_ENTRY("smc.resampling", smc.resampling),
                FD_ENTRY("smc.log_weight_clip", smc.log_weight_clip),
                FD_ENTRY("smc.adaptive_steps", smc.adaptive_steps),
                FD_ENTRY("smc.min_steps", smc.min_steps),
                FD_ENTRY("smc.max_steps", smc.max_steps),

                FD_ENTRY("network.network_type", network.network_type),
                FD_ENTRY("network.complex", network.complex_output),
                FD_ENTRY("network.spinor", network.spinor),
                FD_ENTRY("network.determinants", network.determinants),
                FD_ENTRY("network.full_det", network.full_det),
                FD_ENTRY("network.bias_orbitals", network.bias_orbitals),
                FD_ENTRY(
                    "network.rescale_inputs", network.rescale_inputs, ValidateScope::Always, RangeRule::None, 0.0, 0.0,
                    true, nullptr, nullptr,
                    +[](FermiNetConfig& c, const std::unordered_set<std::string>* expl) {
                      if (!expl || !expl->count("network.lapnet.rescale_inputs")) {
                        c.network.lapnet.rescale_inputs = c.network.rescale_inputs;
                      }
                    }),
                FD_ENTRY("network.zora_features", network.zora_features),
                FD_ENTRY("network.jastrow", network.jastrow),
                FD_ENTRY("network.envelope", network.envelope),
                FD_ENTRY(
                    "network.make_feature_layer_fn", network.make_feature_layer_fn, ValidateScope::Always,
                    RangeRule::None, 0.0, 0.0, true, nullptr, nullptr,
                    +[](FermiNetConfig& c, const std::unordered_set<std::string>* expl) {
                      if (c.network.make_feature_layer_fn == "ferminet.relativistic.make_zora_features" &&
                          (!expl || !expl->count("network.zora_features"))) {
                        c.network.zora_features = true;
                      }
                    }),
                FD_ENTRY("network.make_envelope_fn", network.make_envelope_fn),
                FD_ENTRY("network.ferminet.use_last_layer", network.ferminet.use_last_layer),
                FD_ENTRY("network.ferminet.separate_spin_channels", network.ferminet.separate_spin_channels),
                FD_ENTRY("network.ferminet.nuclear_embedding_dim", network.ferminet.nuclear_embedding_dim),
                FD_ENTRY("network.lapnet.num_layers", network.lapnet.num_layers),
                FD_ENTRY("network.lapnet.num_heads", network.lapnet.num_heads),
                FD_ENTRY("network.lapnet.heads_dim", network.lapnet.heads_dim),
                FD_ENTRY("network.lapnet.num_local_updates", network.lapnet.num_local_updates),
                FD_ENTRY("network.lapnet.use_layer_norm", network.lapnet.use_layer_norm),
                FD_ENTRY("network.lapnet.use_input_bias", network.lapnet.use_input_bias),
                FD_ENTRY("network.lapnet.use_backbone_bias", network.lapnet.use_backbone_bias),
                FD_ENTRY("network.lapnet.rescale_inputs", network.lapnet.rescale_inputs),
                FD_ENTRY("network.lapnet.abs_isotropic", network.lapnet.abs_isotropic),
                FD_ENTRY("network.lapnet.jastrow_alpha_init", network.lapnet.jastrow_alpha_init),
                FD_ENTRY("network.psiformer.num_layers", network.psiformer.num_layers),
                FD_ENTRY("network.psiformer.num_heads", network.psiformer.num_heads),
                FD_ENTRY("network.psiformer.heads_dim", network.psiformer.heads_dim),
                FD_ENTRY("network.psiformer.use_layer_norm", network.psiformer.use_layer_norm),
                FD_ENTRY("network.psiformer.norm_type", network.psiformer.norm_type),
                FD_ENTRY("network.psiformer.norm_position", network.psiformer.norm_position),
                FD_ENTRY("network.psiformer.final_norm", network.psiformer.final_norm),
                FD_ENTRY("network.psiformer.mlp_linear_out", network.psiformer.mlp_linear_out),
                FD_ENTRY("network.psiformer.residual_init_scale", network.psiformer.residual_init_scale),
                FD_CUSTOM("network.psiformer.spin_in_backbone", FieldKind::SpinInBackbone,
                          network.psiformer.spin_in_backbone),
                FD_ENTRY("network.nodusformer.num_layers", network.nodusformer.num_layers, ValidateScope::NodusFormer,
                         RangeRule::MinIncl, 1.0),
                FD_ENTRY("network.nodusformer.embed_dim", network.nodusformer.embed_dim, ValidateScope::NodusFormer,
                         RangeRule::MinIncl, 1.0),
                FD_ENTRY("network.nodusformer.num_heads", network.nodusformer.num_heads, ValidateScope::NodusFormer,
                         RangeRule::MinIncl, 1.0),
                FD_ENTRY("network.nodusformer.heads_dim", network.nodusformer.heads_dim, ValidateScope::NodusFormer,
                         RangeRule::MinIncl, 1.0),
                FD_ENTRY("network.nodusformer.qk_dim", network.nodusformer.qk_dim, ValidateScope::NodusFormer,
                         RangeRule::MinIncl, 1.0),
                FD_ENTRY("network.nodusformer.use_layer_norm", network.nodusformer.use_layer_norm),
                FD_ENTRY("network.nodusformer.lowrank_rank", network.nodusformer.lowrank_rank,
                         ValidateScope::NodusFormer, RangeRule::MinIncl, 1.0),
                FD_ENTRY("network.nodusformer.use_neural_pair_jastrow", network.nodusformer.use_neural_pair_jastrow),
                FD_ENTRY("network.nodusformer.pair_jastrow_ctx_dim", network.nodusformer.pair_jastrow_ctx_dim),
                FD_ENTRY("network.nodusformer.pair_jastrow_hidden_dim", network.nodusformer.pair_jastrow_hidden_dim),
                FD_ENTRY("network.nodusformer.pair_jastrow_scale", network.nodusformer.pair_jastrow_scale),
                FD_ENTRY("network.nodusformer.pair_jastrow_r0", network.nodusformer.pair_jastrow_r0,
                         ValidateScope::NodusFormer, RangeRule::MinExcl, 0.0),
                FD_ENTRY("network.nodusformer.pair_jastrow_cutoff", network.nodusformer.pair_jastrow_cutoff,
                         ValidateScope::NodusFormer, RangeRule::MinIncl, 0.0),
                FD_ENTRY(
                    "network.nodusformer.attn_mode", network.nodusformer.attn_mode, ValidateScope::Always,
                    RangeRule::None, 0.0, 0.0, true, nullptr, nullptr,
                    +[](FermiNetConfig& c, const std::unordered_set<std::string>*) {
                      c.network.nodusformer.attn_mode = to_lower_ascii(c.network.nodusformer.attn_mode);
                    }),
                FD_ENTRY("network.nodusformer.use_attn_out_proj", network.nodusformer.use_attn_out_proj),
                FD_ENTRY("network.nodusformer.use_det_weights", network.nodusformer.use_det_weights),
                FD_ENTRY("network.nodusformer.envelope_sigma_min", network.nodusformer.envelope_sigma_min,
                         ValidateScope::NodusFormer, RangeRule::MinIncl, 0.0),
                FD_ENTRY(
                    "network.nodusformer.pair_rbf_profile", network.nodusformer.pair_rbf_profile, ValidateScope::Always,
                    RangeRule::None, 0.0, 0.0, true, nullptr, nullptr,
                    +[](FermiNetConfig& c, const std::unordered_set<std::string>*) {
                      c.network.nodusformer.pair_rbf_profile = to_lower_ascii(c.network.nodusformer.pair_rbf_profile);
                    }),
                FD_ENTRY("network.nodusformer.use_l0_residual", network.nodusformer.use_l0_residual),
                FD_ENTRY("network.nodusformer.use_mb_jastrow", network.nodusformer.use_mb_jastrow),
                FD_ENTRY("network.nodusformer.mb_jastrow_hidden_dim", network.nodusformer.mb_jastrow_hidden_dim,
                         ValidateScope::NodusFormer, RangeRule::MinIncl, 1.0),
                FD_ENTRY("network.nodusformer.use_en_jastrow", network.nodusformer.use_en_jastrow),
                FD_ENTRY("network.nodusformer.en_jastrow_init_cusp_frac", network.nodusformer.en_jastrow_init_cusp_frac,
                         ValidateScope::NodusFormer, RangeRule::MinIncl, 0.0),
                FD_ENTRY("network.nodusformer.normalize_envelope_pi", network.nodusformer.normalize_envelope_pi),
                FD_ENTRY("network.nodusformer.normalize_lowrank_heads", network.nodusformer.normalize_lowrank_heads),
                FD_ENTRY("network.nodusformer.zora_envelope_init", network.nodusformer.zora_envelope_init),
                FD_ENTRY("network.nodusformer.lowrank_v_kfac_kronecker", network.nodusformer.lowrank_v_kfac_kronecker),
                FD_ENTRY("network.fir_nodusformer.num_layers", network.fir_nodusformer.num_layers,
                         ValidateScope::FirNodusFormer, RangeRule::MinIncl, 1.0),
                FD_ENTRY("network.fir_nodusformer.embed_dim", network.fir_nodusformer.embed_dim,
                         ValidateScope::FirNodusFormer, RangeRule::MinIncl, 1.0),
                FD_ENTRY("network.fir_nodusformer.num_heads", network.fir_nodusformer.num_heads,
                         ValidateScope::FirNodusFormer, RangeRule::MinIncl, 1.0),
                FD_ENTRY("network.fir_nodusformer.heads_dim", network.fir_nodusformer.heads_dim,
                         ValidateScope::FirNodusFormer, RangeRule::MinIncl, 1.0),
                FD_ENTRY("network.fir_nodusformer.qk_dim", network.fir_nodusformer.qk_dim,
                         ValidateScope::FirNodusFormer, RangeRule::MinIncl, 1.0),
                FD_ENTRY("network.fir_nodusformer.use_layer_norm", network.fir_nodusformer.use_layer_norm),
                FD_ENTRY("network.fir_nodusformer.lowrank_rank", network.fir_nodusformer.lowrank_rank,
                         ValidateScope::FirNodusFormer, RangeRule::MinIncl, 1.0),
                FD_ENTRY("network.fir_nodusformer.use_neural_pair_jastrow",
                         network.fir_nodusformer.use_neural_pair_jastrow),
                FD_ENTRY("network.fir_nodusformer.pair_jastrow_ctx_dim", network.fir_nodusformer.pair_jastrow_ctx_dim),
                FD_ENTRY("network.fir_nodusformer.pair_jastrow_hidden_dim",
                         network.fir_nodusformer.pair_jastrow_hidden_dim),
                FD_ENTRY("network.fir_nodusformer.pair_jastrow_scale", network.fir_nodusformer.pair_jastrow_scale),
                FD_ENTRY("network.fir_nodusformer.pair_jastrow_r0", network.fir_nodusformer.pair_jastrow_r0,
                         ValidateScope::FirNodusFormer, RangeRule::MinExcl, 0.0),
                FD_ENTRY("network.fir_nodusformer.ee_cutoff", network.fir_nodusformer.ee_cutoff,
                         ValidateScope::FirNodusFormer, RangeRule::MinExcl, 0.0),
                FD_ENTRY("network.fir_nodusformer.en_cutoff", network.fir_nodusformer.en_cutoff),
                FD_ENTRY("network.fir_nodusformer.envelope_cutoff", network.fir_nodusformer.envelope_cutoff),
                FD_ENTRY("network.fir_nodusformer.jastrow_cutoff", network.fir_nodusformer.jastrow_cutoff),
                FD_ENTRY("network.fir_nodusformer.max_ee_neighbors", network.fir_nodusformer.max_ee_neighbors,
                         ValidateScope::FirNodusFormer, RangeRule::MinIncl, 0.0),
                FD_ENTRY("network.fir_nodusformer.max_en_neighbors", network.fir_nodusformer.max_en_neighbors,
                         ValidateScope::FirNodusFormer, RangeRule::MinIncl, 0.0),
                FD_ENTRY("network.fir_nodusformer.use_register_jastrow", network.fir_nodusformer.use_register_jastrow),
                FD_ENTRY("network.fir_nodusformer.num_registers", network.fir_nodusformer.num_registers),
                FD_ENTRY("network.fir_nodusformer.register_dim", network.fir_nodusformer.register_dim),
                FD_ENTRY("network.fir_nodusformer.register_mlp_dim", network.fir_nodusformer.register_mlp_dim),
                FD_SYM_BLOCK("network.symmetry_projection", network.symmetry_projection),

                FD_ENTRY("optim.objective", optim.objective),
                FD_ENTRY("optim.iterations", optim.iterations),
                FD_ENTRY("optim.optimizer", optim.optimizer),
                FD_ENTRY("optim.max_vmap_batch_size", optim.max_vmap_batch_size),
                FD_ENTRY("optim.clip_local_energy", optim.clip_local_energy),
                FD_ENTRY("optim.clip_local_energy_late", optim.clip_local_energy_late, ValidateScope::Always,
                         RangeRule::MinIncl, 0.0),
                FD_ENTRY("optim.clip_ramp_start", optim.clip_ramp_start, ValidateScope::Always, RangeRule::MinIncl,
                         0.0),
                FD_ENTRY("optim.clip_median", optim.clip_median),
                FD_ENTRY("optim.center_at_clip", optim.center_at_clip),
                FD_ENTRY("optim.reset_if_nan", optim.reset_if_nan),
                FD_ENTRY("optim.ema_decay", optim.ema_decay, ValidateScope::Always, RangeRule::HalfOpenHi, 0.0, 1.0),
                FD_ENTRY("optim.ema_start_step", optim.ema_start_step),
                FD_ENTRY("optim.spin_energy", optim.spin_energy),
                FD_ENTRY("optim.restore_warmup_steps", optim.restore_warmup_steps),
                FD_ENTRY("optim.init_warmup_steps", optim.init_warmup_steps, ValidateScope::Always, RangeRule::MinIncl,
                         0.0),
                FD_ENTRY("optim.det_gauge_recenter_every", optim.det_gauge_recenter_every, ValidateScope::Always,
                         RangeRule::MinIncl, 0.0),
                FD_ENTRY("optim.det_log_weight_floor", optim.det_log_weight_floor, ValidateScope::Always,
                         RangeRule::MaxIncl, 0.0),
                FD_ENTRY("optim.det_log_weight_pull", optim.det_log_weight_pull, ValidateScope::Always,
                         RangeRule::Closed, 0.0, 1.0),
                FD_ENTRY("optim.det_log_weight_warmup_steps", optim.det_log_weight_warmup_steps, ValidateScope::Always,
                         RangeRule::MinIncl, 0.0),
                FD_ENTRY("optim.det_homeostat_floor", optim.det_homeostat_floor, ValidateScope::Always,
                         RangeRule::MaxIncl, 0.0),
                FD_ENTRY("optim.det_homeostat_rate", optim.det_homeostat_rate, ValidateScope::Always,
                         RangeRule::MinExcl, 0.0),
                FD_ENTRY("optim.det_homeostat_max_step", optim.det_homeostat_max_step, ValidateScope::Always,
                         RangeRule::MinExcl, 0.0),
                FD_ENTRY("optim.det_homeostat_stop_step", optim.det_homeostat_stop_step, ValidateScope::Always,
                         RangeRule::MinIncl, 0.0),
                FD_ENTRY("optim.det_mitosis_every", optim.det_mitosis_every, ValidateScope::Always, RangeRule::MinIncl,
                         0.0),
                FD_ENTRY("optim.det_mitosis_min_prob", optim.det_mitosis_min_prob, ValidateScope::Always,
                         RangeRule::Open, 0.0, 1.0),
                FD_ENTRY("optim.det_mitosis_noise", optim.det_mitosis_noise, ValidateScope::Always, RangeRule::MinIncl,
                         0.0),
                FD_ENTRY("optim.det_mitosis_max_per_event", optim.det_mitosis_max_per_event, ValidateScope::Always,
                         RangeRule::MinIncl, 1.0),
                FD_ENTRY("optim.det_mitosis_stop_step", optim.det_mitosis_stop_step, ValidateScope::Always,
                         RangeRule::MinIncl, 0.0),

                FD_ENTRY("optim.lr.rate", optim.lr.rate),
                FD_ENTRY("optim.lr.decay", optim.lr.decay),
                FD_ENTRY("optim.lr.delay", optim.lr.delay),
                FD_ENTRY("optim.adam.lr.rate", optim.adam.lr.rate),
                FD_ENTRY("optim.adam.lr.decay", optim.adam.lr.decay),
                FD_ENTRY("optim.adam.lr.delay", optim.adam.lr.delay),
                FD_ENTRY("optim.adam.b1", optim.adam.b1),
                FD_ENTRY("optim.adam.b2", optim.adam.b2),
                FD_ENTRY("optim.adam.eps", optim.adam.eps),
                FD_ENTRY("optim.adam.eps_root", optim.adam.eps_root),
                FD_ENTRY("optim.lamb.lr.rate", optim.lamb.lr.rate),
                FD_ENTRY("optim.lamb.lr.decay", optim.lamb.lr.decay),
                FD_ENTRY("optim.lamb.lr.delay", optim.lamb.lr.delay),
                FD_ENTRY("optim.lamb.global_grad_clip", optim.lamb.global_grad_clip),
                FD_ENTRY("optim.lamb.b1", optim.lamb.b1),
                FD_ENTRY("optim.lamb.b2", optim.lamb.b2),
                FD_ENTRY("optim.lamb.eps", optim.lamb.eps),
                FD_ENTRY("optim.kfac.lr.rate", optim.kfac.lr.rate),
                FD_ENTRY("optim.kfac.lr.decay", optim.kfac.lr.decay),
                FD_ENTRY("optim.kfac.lr.delay", optim.kfac.lr.delay),
                FD_ENTRY("optim.kfac.damping", optim.kfac.damping),
                FD_ENTRY("optim.kfac.min_damping", optim.kfac.min_damping),
                FD_ENTRY("optim.kfac.l2_reg", optim.kfac.l2_reg),
                FD_ENTRY("optim.kfac.momentum", optim.kfac.momentum),
                FD_ENTRY("optim.kfac.norm_constraint", optim.kfac.norm_constraint),
                FD_ENTRY("optim.kfac.cov_ema_decay", optim.kfac.cov_ema_decay),
                FD_ENTRY("optim.kfac.cov_update_every", optim.kfac.cov_update_every),
                FD_ENTRY("optim.kfac.invert_every", optim.kfac.invert_every),
                FD_ENTRY("optim.kfac.center_diag", optim.kfac.center_diag),
                FD_ENTRY("optim.kfac.generic_diag_mode", optim.kfac.generic_diag_mode),

                FD_ENTRY("optim.spring.lr.rate", optim.spring.lr.rate),
                FD_ENTRY("optim.spring.lr.decay", optim.spring.lr.decay),
                FD_ENTRY("optim.spring.lr.delay", optim.spring.lr.delay),
                FD_ENTRY("optim.spring.step_scale", optim.spring.step_scale),
                FD_ENTRY("optim.spring.mu", optim.spring.momentum.mu),
                FD_ENTRY("optim.spring.mu_init", optim.spring.momentum.mu_init),
                FD_ENTRY("optim.spring.mu_warmup_steps", optim.spring.momentum.warmup_steps),
                FD_ENTRY("optim.spring.damping", optim.spring.damping.damping),
                FD_ENTRY("optim.spring.damping_mode", optim.spring.damping.mode),
                FD_ENTRY("optim.spring.min_damping", optim.spring.damping.damping_min),
                FD_ENTRY("optim.spring.max_damping", optim.spring.damping.damping_max),
                FD_ENTRY("optim.spring.damping_decay", optim.spring.damping.damping_decay),
                FD_ENTRY("optim.spring.damping_delay", optim.spring.damping.damping_delay),
                FD_ENTRY("optim.spring.spectral_scale", optim.spring.damping.spectral_scale),
                FD_ENTRY("optim.spring.var_ema_decay", optim.spring.damping.var_ema_decay),
                FD_ENTRY("optim.spring.precond_power", optim.spring.precond.beta),
                FD_ENTRY("optim.spring.precond_ema_decay", optim.spring.precond.ema_decay),
                FD_ENTRY("optim.spring.precond_eps", optim.spring.precond.eps),
                FD_ENTRY("optim.spring.precond_per_leaf", optim.spring.precond.per_leaf_rms),
                FD_ENTRY("optim.spring.precond_normalize", optim.spring.precond.normalize),
                FD_ENTRY("optim.spring.gram_mode", optim.spring.gram.mode),
                FD_ENTRY("optim.spring.jacobian_chunk_size", optim.spring.gram.jacobian_chunk_size),
                FD_ENTRY("optim.spring.streaming_max_bytes", optim.spring.gram.streaming_max_bytes),
                FD_ENTRY("optim.spring.sharded_num_shards", optim.spring.gram.sharded_num_shards),
                FD_ENTRY("optim.spring.sharded_tile_bytes", optim.spring.gram.sharded_tile_bytes),
                FD_ENTRY("optim.spring.nystrom_rank", optim.spring.gram.nystrom_rank),
                FD_ENTRY("optim.spring.nystrom_diagonal_reg", optim.spring.gram.nystrom_diagonal_reg),
                FD_ENTRY("optim.spring.solver", optim.spring.gram.solver),
                FD_ENTRY("optim.spring.mean_score_weight", optim.spring.gram.mean_score_weight),
                FD_ENTRY("optim.spring.norm_constraint", optim.spring.norm_constraint),
                FD_ENTRY("optim.spring.trust_region_metric", optim.spring.trust_region_metric),
                FD_ENTRY("optim.spring.constrain_momentum", optim.spring.constrain_momentum),
                FD_ENTRY("optim.spring.clip_local_energy", optim.spring.clip_local_energy),
                FD_ENTRY("optim.spring.clip_from_median", optim.spring.clip_from_median),
                FD_ENTRY("optim.spring.center_at_clipped_energy", optim.spring.center_at_clipped_energy),
                FD_ENTRY("optim.spring.weight_decay", optim.spring.weight_decay),
                FD_ENTRY("optim.spring.weight_decay_mode", optim.spring.weight_decay_mode),
                FD_ENTRY("optim.spring.rnc_order", optim.spring.rnc.order),
                FD_ENTRY("optim.spring.rnc_max_accel_ratio", optim.spring.rnc.max_accel_ratio),
                FD_ENTRY("optim.spring.rnc_max_k3_ratio", optim.spring.rnc.max_k3_ratio),
                FD_ENTRY("optim.spring.rnc_k3_tangent_rotation", optim.spring.rnc.k3_tangent_rotation),
                FD_ENTRY("optim.spring.rnc_min_ess", optim.spring.rnc.min_ess),
                FD_ENTRY("optim.spring.rnc_max_defect", optim.spring.rnc.max_defect),
                FD_ENTRY("optim.spring.rnc_max_backtracks", optim.spring.rnc.max_backtracks),
                FD_ENTRY("optim.spring.rnc_backtrack_factor", optim.spring.rnc.backtrack_factor),
                FD_ENTRY("optim.spring.rnc_min_step_fraction", optim.spring.rnc.min_step_fraction),
                FD_ENTRY("optim.spring.rnc_warmup_steps", optim.spring.rnc.warmup_steps),

                FD_ENTRY("optim.kspring.lr.rate", optim.kspring.lr.rate),
                FD_ENTRY("optim.kspring.lr.decay", optim.kspring.lr.decay),
                FD_ENTRY("optim.kspring.lr.delay", optim.kspring.lr.delay),
                FD_ENTRY("optim.kspring.step_scale", optim.kspring.step_scale),
                FD_ENTRY("optim.kspring.subsample_size", optim.kspring.subsample_size),
                FD_ENTRY("optim.kspring.alpha", optim.kspring.alpha.alpha),
                FD_ENTRY("optim.kspring.alpha_mode", optim.kspring.alpha.mode),
                FD_ENTRY("optim.kspring.alpha_min", optim.kspring.alpha.alpha_min),
                FD_ENTRY("optim.kspring.alpha_decay", optim.kspring.alpha.alpha_decay),
                FD_ENTRY("optim.kspring.alpha_delay", optim.kspring.alpha.alpha_delay),
                FD_ENTRY("optim.kspring.momentum", optim.kspring.momentum),
                FD_ENTRY("optim.kspring.damping", optim.kspring.damping.damping),
                FD_ENTRY("optim.kspring.damping_mode", optim.kspring.damping.mode),
                FD_ENTRY("optim.kspring.min_damping", optim.kspring.damping.damping_min),
                FD_ENTRY("optim.kspring.max_damping", optim.kspring.damping.damping_max),
                FD_ENTRY("optim.kspring.damping_decay", optim.kspring.damping.damping_decay),
                FD_ENTRY("optim.kspring.damping_delay", optim.kspring.damping.damping_delay),
                FD_ENTRY("optim.kspring.l2_reg", optim.kspring.l2_reg),
                FD_ENTRY("optim.kspring.cov_ema_decay", optim.kspring.cov_ema_decay),
                FD_ENTRY("optim.kspring.cov_update_every", optim.kspring.cov_update_every),
                FD_ENTRY("optim.kspring.invert_every", optim.kspring.invert_every),
                FD_ENTRY("optim.kspring.norm_constraint", optim.kspring.norm_constraint),
                FD_ENTRY("optim.kspring.trust_region_metric", optim.kspring.trust_region_metric),
                FD_ENTRY("optim.kspring.constrain_momentum", optim.kspring.constrain_momentum),
                FD_ENTRY("optim.kspring.disjoint_grad", optim.kspring.disjoint_grad),
                FD_ENTRY("optim.kspring.solver", optim.kspring.solver),
                FD_ENTRY("optim.kspring.mean_score_weight", optim.kspring.mean_score_weight),
                FD_ENTRY("optim.kspring.clip_local_energy", optim.kspring.clip_local_energy),
                FD_ENTRY("optim.kspring.clip_from_median", optim.kspring.clip_from_median),
                FD_ENTRY("optim.kspring.center_at_clipped_energy", optim.kspring.center_at_clipped_energy),
                FD_ENTRY("optim.kspring.weight_decay", optim.kspring.weight_decay),
                FD_ENTRY("optim.kspring.weight_decay_mode", optim.kspring.weight_decay_mode),
                FD_ENTRY("optim.kspring.rnc_order", optim.kspring.rnc.order),

                FD_EKSPRING_COMMON("optim.ekspring", optim.ekspring),
                FD_ENTRY("optim.ekspring.subsample_size", optim.ekspring.subsample_size),
                FD_ENTRY("optim.ekspring.use_geodesic", optim.ekspring.use_geodesic),
                FD_ENTRY("optim.ekspring.centered_marginal_kfac", optim.ekspring.centered_marginal_kfac),
                FD_ENTRY("optim.ekspring.ring_slots", optim.ekspring.ring_slots, ValidateScope::Always,
                         RangeRule::Closed, 1.0, 64.0),

                FD_EKSPRING_COMMON("optim.res", optim.res),
                FD_ENTRY(
                    "optim.res.k", optim.res.rnc_order, ValidateScope::Always, RangeRule::None, 0.0, 0.0, true,
                    "optim.res.K", "optim.res.rnc_order",
                    +[](FermiNetConfig& c, const std::unordered_set<std::string>* expl) {
                      if (!expl || !expl->count("optim.res.use_geodesic")) {
                        c.optim.res.use_geodesic = (c.optim.res.rnc_order >= 2);
                      }
                    }),
                FD_ENTRY("optim.res.r", optim.res.subsample_size, ValidateScope::Always, RangeRule::MinIncl, 1.0, 0.0,
                         true, "optim.res.subsample_size"),
                FD_ENTRY("optim.res.h", optim.res.ring_slots, ValidateScope::Always, RangeRule::Closed, 1.0, 64.0, true,
                         "optim.res.H", "optim.res.ring_slots"),
                FD_ENTRY(
                    "optim.res.ck_ekfac", optim.res.ck_ekfac, ValidateScope::Always, RangeRule::None, 0.0, 0.0, true,
                    "optim.res.centered_marginal_kfac", nullptr,
                    +[](FermiNetConfig& c, const std::unordered_set<std::string>*) {
                      c.optim.res.centered_marginal_kfac = c.optim.res.ck_ekfac;
                    }),
                FD_CUSTOM("optim.res.use_geodesic", FieldKind::ResUseGeodesic, optim.res, ValidateScope::Always,
                          RangeRule::None, 0.0, 0.0, false),

                FD_ENTRY("optim.adam_ekspring.b1", optim.adam_ekspring.b1, ValidateScope::AdamEkSpring,
                         RangeRule::HalfOpenHi, 0.0, 1.0),
                FD_ENTRY("optim.adam_ekspring.b2", optim.adam_ekspring.b2, ValidateScope::AdamEkSpring,
                         RangeRule::HalfOpenHi, 0.0, 1.0),
                FD_ENTRY("optim.adam_ekspring.eps_rel", optim.adam_ekspring.eps_rel, ValidateScope::AdamEkSpring,
                         RangeRule::MinExcl, 0.0),
                FD_ENTRY("optim.adam_ekspring.q_max", optim.adam_ekspring.q_max, ValidateScope::AdamEkSpring,
                         RangeRule::Closed, 0.0, 0.5),
                FD_ENTRY("optim.adam_ekspring.rho_0", optim.adam_ekspring.rho_0),
                FD_ENTRY("optim.adam_ekspring.rho_ema_decay", optim.adam_ekspring.rho_ema_decay),
                FD_ENTRY("optim.adam_ekspring.adam_damping", optim.adam_ekspring.adam_damping),
                FD_ENTRY("optim.adam_ekspring.fs_scale", optim.adam_ekspring.fs_scale, ValidateScope::AdamEkSpring,
                         RangeRule::MinExcl, 0.0),
                FD_ENTRY("optim.adam_ekspring.oos_fs_scale_adam", optim.adam_ekspring.oos_fs_scale_adam),
                FD_ENTRY("optim.adam_ekspring.progressive", optim.adam_ekspring.progressive),

                FD_ENTRY("optim.robust.ps_clip", optim.robust.ps_clip),
                FD_ENTRY("optim.robust.ps_clip_c_o", optim.robust.ps_clip_c_o, ValidateScope::Always,
                         RangeRule::MinIncl, 0.0),
                FD_ENTRY("optim.robust.ps_clip_c_e", optim.robust.ps_clip_c_e, ValidateScope::Always,
                         RangeRule::MinIncl, 0.0),
                FD_ENTRY("optim.robust.ps_clip_ess_min", optim.robust.ps_clip_ess_min, ValidateScope::Always,
                         RangeRule::HalfOpenLo, 0.0, 1.0),
                FD_ENTRY("optim.robust.ms_sr", optim.robust.ms_sr),
                FD_ENTRY("optim.robust.ms_sr_k", optim.robust.ms_sr_k, ValidateScope::Always, RangeRule::Closed, 1.0,
                         16.0),
                FD_ENTRY("optim.robust.ms_sr_lambda_min", optim.robust.ms_sr_lambda_min, ValidateScope::Always,
                         RangeRule::MinExcl, 0.0),
                FD_ENTRY("optim.robust.ms_sr_use_gcv", optim.robust.ms_sr_use_gcv),
                FD_ENTRY("optim.robust.prime_momentum", optim.robust.prime_momentum),
                FD_ENTRY("optim.robust.prime_c0", optim.robust.prime_c0, ValidateScope::Always, RangeRule::MinExcl,
                         0.0),
                FD_ENTRY("optim.robust.prime_mu_max", optim.robust.prime_mu_max, ValidateScope::Always,
                         RangeRule::HalfOpenHi, 0.0, 1.0),
                FD_ENTRY("optim.robust.prime_beta", optim.robust.prime_beta, ValidateScope::Always,
                         RangeRule::HalfOpenLo, 0.0, 1.0),
                FD_ENTRY("optim.robust.prime_restart_cos", optim.robust.prime_restart_cos, ValidateScope::Always,
                         RangeRule::Closed, -1.0, 1.0),
                FD_ENTRY("optim.robust.prime_restart_factor", optim.robust.prime_restart_factor, ValidateScope::Always,
                         RangeRule::Closed, 0.0, 1.0),
                FD_ENTRY("optim.robust.fs_sgld", optim.robust.fs_sgld),
                FD_ENTRY("optim.robust.fs_sgld_sigma0", optim.robust.fs_sgld_sigma0, ValidateScope::Always,
                         RangeRule::MinIncl, 0.0),
                FD_ENTRY("optim.robust.fs_sgld_max_radius", optim.robust.fs_sgld_max_radius, ValidateScope::Always,
                         RangeRule::MinIncl, 0.0),
                FD_ENTRY("optim.robust.fs_sgld_polish_frac", optim.robust.fs_sgld_polish_frac, ValidateScope::Always,
                         RangeRule::Closed, 0.0, 1.0),
                FD_ENTRY("optim.robust.fs_sgld_seed", optim.robust.fs_sgld_seed),
                FD_ENTRY("optim.robust.sgdr_cycles", optim.robust.sgdr_cycles, ValidateScope::Always, RangeRule::Closed,
                         0.0, 64.0),
                FD_ENTRY("optim.robust.sgdr_cycle_mult", optim.robust.sgdr_cycle_mult, ValidateScope::Always,
                         RangeRule::Closed, 1.0, 10.0),
                FD_ENTRY("optim.robust.sgdr_lr_min_ratio", optim.robust.sgdr_lr_min_ratio, ValidateScope::Always,
                         RangeRule::Closed, 0.0, 1.0),
                FD_ENTRY("optim.robust.sgdr_reset_velocity", optim.robust.sgdr_reset_velocity),
                FD_ENTRY("optim.robust.sgdr_best_restore", optim.robust.sgdr_best_restore),
                FD_ENTRY("optim.robust.sgdr_ema_alpha", optim.robust.sgdr_ema_alpha, ValidateScope::Always,
                         RangeRule::HalfOpenLo, 0.0, 1.0),
                FD_ENTRY("optim.robust.sgdr_eval_warmup", optim.robust.sgdr_eval_warmup, ValidateScope::Always,
                         RangeRule::MinIncl, 1.0),
                FD_ENTRY("optim.robust.total_iterations", optim.robust.total_iterations),

                FD_ENTRY("optim.second_order.cs_tr", optim.second_order.cs_tr),
                FD_ENTRY("optim.second_order.cs_every", optim.second_order.cs_every, ValidateScope::SecondOrder,
                         RangeRule::Closed, 1.0, 100.0),
                FD_ENTRY("optim.second_order.cs_warmup_steps", optim.second_order.cs_warmup_steps,
                         ValidateScope::SecondOrder, RangeRule::MinIncl, 0.0),
                FD_ENTRY("optim.second_order.cs_ess_min", optim.second_order.cs_ess_min, ValidateScope::SecondOrder,
                         RangeRule::HalfOpenLo, 0.0, 1.0),
                FD_ENTRY("optim.second_order.cs_ucb_kappa", optim.second_order.cs_ucb_kappa, ValidateScope::SecondOrder,
                         RangeRule::MinIncl, 0.0),
                FD_ENTRY("optim.second_order.cs_nc_min", optim.second_order.cs_nc_min, ValidateScope::SecondOrder,
                         RangeRule::MinExcl, 0.0),
                FD_ENTRY("optim.second_order.cs_nc_max", optim.second_order.cs_nc_max, ValidateScope::SecondOrder,
                         RangeRule::MinExcl, 0.0),
                FD_ENTRY("optim.second_order.cs_damping_min", optim.second_order.cs_damping_min,
                         ValidateScope::SecondOrder, RangeRule::MinExcl, 0.0),
                FD_ENTRY("optim.second_order.cs_damping_max", optim.second_order.cs_damping_max,
                         ValidateScope::SecondOrder, RangeRule::MinExcl, 0.0),
                FD_ENTRY("optim.second_order.cs_damping_factor", optim.second_order.cs_damping_factor,
                         ValidateScope::SecondOrder, RangeRule::MinExcl, 1.0),
                FD_ENTRY("optim.second_order.cs_use_scale_candidates", optim.second_order.cs_use_scale_candidates),
                FD_ENTRY("optim.second_order.slm", optim.second_order.slm),
                FD_ENTRY("optim.second_order.slm_every", optim.second_order.slm_every, ValidateScope::SecondOrder,
                         RangeRule::MinIncl, 1.0),
                FD_ENTRY("optim.second_order.slm_dim", optim.second_order.slm_dim, ValidateScope::SecondOrder,
                         RangeRule::Closed, 1.0, 8.0),
                FD_ENTRY("optim.second_order.slm_fd_eps", optim.second_order.slm_fd_eps, ValidateScope::SecondOrder,
                         RangeRule::MinIncl, 0.0),
                FD_ENTRY("optim.second_order.slm_log_psi_fd_eps", optim.second_order.slm_log_psi_fd_eps,
                         ValidateScope::SecondOrder, RangeRule::MinIncl, 0.0),
                FD_ENTRY("optim.second_order.slm_diag_shift", optim.second_order.slm_diag_shift,
                         ValidateScope::SecondOrder, RangeRule::MinExcl, 0.0),
                FD_ENTRY("optim.second_order.slm_shift_min", optim.second_order.slm_shift_min,
                         ValidateScope::SecondOrder, RangeRule::MinExcl, 0.0),
                FD_ENTRY("optim.second_order.slm_shift_max", optim.second_order.slm_shift_max,
                         ValidateScope::SecondOrder, RangeRule::MinExcl, 0.0),
                FD_ENTRY("optim.second_order.slm_xi", optim.second_order.slm_xi, ValidateScope::SecondOrder,
                         RangeRule::Closed, 0.0, 1.0),
                FD_ENTRY("optim.second_order.slm_max_radius", optim.second_order.slm_max_radius,
                         ValidateScope::SecondOrder, RangeRule::MinExcl, 0.0),
                FD_ENTRY("optim.second_order.slm_ess_min", optim.second_order.slm_ess_min, ValidateScope::SecondOrder,
                         RangeRule::HalfOpenLo, 0.0, 1.0),
                FD_ENTRY("optim.second_order.slm_ucb_kappa", optim.second_order.slm_ucb_kappa,
                         ValidateScope::SecondOrder, RangeRule::MinIncl, 0.0),
                FD_ENTRY("optim.second_order.slm_mad_clip", optim.second_order.slm_mad_clip, ValidateScope::SecondOrder,
                         RangeRule::MinIncl, 0.0),
                FD_ENTRY("optim.second_order.slm_svd_tol", optim.second_order.slm_svd_tol, ValidateScope::SecondOrder,
                         RangeRule::Open, 0.0, 1.0),
                FD_ENTRY("optim.second_order.slm_warmup_steps", optim.second_order.slm_warmup_steps,
                         ValidateScope::SecondOrder, RangeRule::MinIncl, 0.0),

                FD_ENTRY("optim.wqmc.huber_delta", optim.wqmc.huber_delta),
                FD_ENTRY("optim.wqmc.score_clip", optim.wqmc.score_clip),
                FD_ENTRY("optim.wqmc.grad_clip", optim.wqmc.grad_clip),
                FD_ENTRY("optim.vmc_overlap.overlap_penalty", optim.vmc_overlap.overlap_penalty),
                FD_SYM_BLOCK("optim.symmetry", optim.symmetry),
                FD_ENTRY("optim.basis_anchor.enabled", optim.basis_anchor.enabled),
                FD_ENTRY("optim.basis_anchor.target_state", optim.basis_anchor.target_state),
                FD_ENTRY("optim.basis_anchor.basis", optim.basis_anchor.basis),
                FD_ENTRY("optim.basis_anchor.estimator", optim.basis_anchor.estimator),
                FD_ENTRY("optim.basis_anchor.guiding_weight", optim.basis_anchor.guiding_weight),
                FD_ENTRY("optim.basis_anchor.anchor_batch_size", optim.basis_anchor.anchor_batch_size),
                FD_ENTRY("optim.basis_anchor.pretrain_orbital_iterations",
                         optim.basis_anchor.pretrain_orbital_iterations),
                FD_ENTRY("optim.basis_anchor.pretrain_iterations", optim.basis_anchor.pretrain_iterations),
                FD_ENTRY("optim.basis_anchor.pretrain_lr", optim.basis_anchor.pretrain_lr),
                FD_ENTRY("optim.basis_anchor.pretrain_wf_lr", optim.basis_anchor.pretrain_wf_lr),
                FD_ENTRY("optim.basis_anchor.clip_overlap", optim.basis_anchor.clip_overlap),
                FD_ENTRY("optim.maxmin_anchor.enabled", optim.maxmin_anchor.enabled),
                FD_ENTRY("optim.maxmin_anchor.subspace_dim", optim.maxmin_anchor.subspace_dim),
                FD_ENTRY("optim.maxmin_anchor.num_targets", optim.maxmin_anchor.num_targets),
                FD_ENTRY("optim.maxmin_anchor.stiefel_lr", optim.maxmin_anchor.stiefel_lr),
                FD_ENTRY("optim.maxmin_anchor.stiefel_steps", optim.maxmin_anchor.stiefel_steps),
                FD_ENTRY("optim.maxmin_anchor.retraction", optim.maxmin_anchor.retraction),
                FD_ENTRY("optim.maxmin_anchor.penalty_weight", optim.maxmin_anchor.penalty_weight),
                FD_ENTRY("optim.maxmin_anchor.m_clip", optim.maxmin_anchor.m_clip),
                FD_ENTRY("optim.maxmin_anchor.anchor_batch_size", optim.maxmin_anchor.anchor_batch_size),
                FD_ENTRY("optim.core_hole.enabled", optim.core_hole.enabled),
                FD_ENTRY("optim.core_hole.atom", optim.core_hole.atom),
                FD_ENTRY("optim.core_hole.spin", optim.core_hole.spin),
                FD_ENTRY("optim.core_hole.lam", optim.core_hole.lam, ValidateScope::CoreHoleEnabled, RangeRule::MinIncl,
                         0.0),
                FD_ENTRY("optim.core_hole.lam_init", optim.core_hole.lam_init, ValidateScope::CoreHoleEnabled,
                         RangeRule::MinIncl, 0.0),
                FD_ENTRY("optim.core_hole.ramp_steps", optim.core_hole.ramp_steps, ValidateScope::CoreHoleEnabled,
                         RangeRule::MinIncl, 0.0),
                FD_ENTRY("optim.core_hole.num_electrons", optim.core_hole.num_electrons, ValidateScope::CoreHoleEnabled,
                         RangeRule::MinIncl, 1.0),
                FD_ENTRY("optim.core_hole.estimator", optim.core_hole.estimator),
                FD_ENTRY("optim.core_hole.num_samples", optim.core_hole.num_samples),
                FD_ENTRY("optim.core_hole.antithetic", optim.core_hole.antithetic),
                FD_ENTRY("optim.core_hole.num_radial", optim.core_hole.num_radial),
                FD_ENTRY("optim.core_hole.num_angular", optim.core_hole.num_angular),
                FD_ENTRY("optim.core_hole.quadrature_scale", optim.core_hole.quadrature_scale),
                FD_ENTRY("optim.core_hole.sample_electrons", optim.core_hole.sample_electrons),
                FD_ENTRY("optim.core_hole.ht_eps", optim.core_hole.ht_eps, ValidateScope::CoreHoleEnabled,
                         RangeRule::Closed, 0.0, 1.0),
                FD_ENTRY("optim.core_hole.eval_deterministic_electrons", optim.core_hole.eval_deterministic_electrons),
                FD_ENTRY("optim.core_hole.proposal_power", optim.core_hole.proposal_power),
                FD_ENTRY("optim.core_hole.proposal_components", optim.core_hole.proposal_components),
                FD_ENTRY("optim.core_hole.proposal_broad_weight", optim.core_hole.proposal_broad_weight),
                FD_ENTRY("optim.core_hole.log_ratio_clip", optim.core_hole.log_ratio_clip),
                FD_ENTRY("optim.core_hole.chi_source", optim.core_hole.chi_source),
                FD_ENTRY("optim.core_hole.chi_file", optim.core_hole.chi_file),
                FD_ENTRY("optim.core_hole.basis", optim.core_hole.basis),
                FD_ENTRY("optim.core_hole.pretrain_delta_scf", optim.core_hole.pretrain_delta_scf),
                FD_ENTRY("optim.landscape.tempered_mcmc", optim.landscape.tempered_mcmc),
                FD_ENTRY("optim.landscape.alpha_init", optim.landscape.alpha_init),
                FD_ENTRY("optim.landscape.alpha_min", optim.landscape.alpha_min, ValidateScope::Always,
                         RangeRule::HalfOpenLo, 0.0, 2.0),
                FD_ENTRY("optim.landscape.ess_target_start", optim.landscape.ess_target_start, ValidateScope::Always,
                         RangeRule::HalfOpenLo, 0.0, 1.0),
                FD_ENTRY("optim.landscape.ess_target_end", optim.landscape.ess_target_end, ValidateScope::Always,
                         RangeRule::HalfOpenLo, 0.0, 1.0),
                FD_ENTRY("optim.landscape.alpha_anneal_frac", optim.landscape.alpha_anneal_frac, ValidateScope::Always,
                         RangeRule::HalfOpenLo, 0.0, 1.0),
                FD_ENTRY("optim.landscape.alpha_ctrl_gain", optim.landscape.alpha_ctrl_gain, ValidateScope::Always,
                         RangeRule::MinIncl, 0.0),
                FD_ENTRY("optim.landscape.logw_clip", optim.landscape.logw_clip, ValidateScope::Always,
                         RangeRule::MinIncl, 0.0),
                FD_ENTRY("optim.landscape.homotopy", optim.landscape.homotopy),
                FD_ENTRY("optim.landscape.vee_scale_init", optim.landscape.vee_scale_init, ValidateScope::Always,
                         RangeRule::MinIncl, 0.0),
                FD_ENTRY("optim.landscape.vee_soft_eps_init", optim.landscape.vee_soft_eps_init, ValidateScope::Always,
                         RangeRule::MinIncl, 0.0),
                FD_ENTRY("optim.landscape.homotopy_frac", optim.landscape.homotopy_frac, ValidateScope::Always,
                         RangeRule::Closed, 0.0, 1.0),
                FD_ENTRY("optim.landscape.off_policy_steps", optim.landscape.off_policy_steps, ValidateScope::Always,
                         RangeRule::Closed, 1.0, 16.0),
                FD_ENTRY("optim.landscape.off_policy_ess_min", optim.landscape.off_policy_ess_min,
                         ValidateScope::Always, RangeRule::Closed, 0.0, 1.0),
                FD_ENTRY("optim.landscape.off_policy_kl_max", optim.landscape.off_policy_kl_max, ValidateScope::Always,
                         RangeRule::MinIncl, 0.0),
                FD_ENTRY("optim.landscape.off_policy_logr_clip", optim.landscape.off_policy_logr_clip,
                         ValidateScope::Always, RangeRule::MinIncl, 0.0),
                FD_ENTRY("optim.landscape.off_policy_se_mult", optim.landscape.off_policy_se_mult,
                         ValidateScope::Always, RangeRule::MinIncl, 0.0),
                FD_ENTRY("optim.landscape.adaptive_rejuv_fs_thresh", optim.landscape.adaptive_rejuv_fs_thresh,
                         ValidateScope::Always, RangeRule::MinIncl, 0.0),
                FD_ENTRY("optim.landscape.adaptive_rejuv_extra_steps", optim.landscape.adaptive_rejuv_extra_steps,
                         ValidateScope::Always, RangeRule::MinIncl, 0.0),
                FD_ENTRY("optim.landscape.ema_eval_every", optim.landscape.ema_eval_every, ValidateScope::Always,
                         RangeRule::MinIncl, 0.0),

                FD_ENTRY("optim.round2.history_len", optim.round2.history_len, ValidateScope::Always, RangeRule::Closed,
                         0.0, 16.0),
                FD_ENTRY("optim.round2.history_gamma", optim.round2.history_gamma, ValidateScope::Round2Enabled,
                         RangeRule::HalfOpenLo, 0.0, 1.0),
                FD_ENTRY("optim.round2.history_sigma_fs", optim.round2.history_sigma_fs, ValidateScope::Round2Enabled,
                         RangeRule::MinExcl, 0.0),
                FD_ENTRY("optim.round2.gauge_weight", optim.round2.gauge_weight, ValidateScope::Always,
                         RangeRule::MinIncl, 0.0),
                FD_ENTRY("optim.round2.pt_rungs", optim.round2.pt_rungs, ValidateScope::Always, RangeRule::Closed, 0.0,
                         16.0),
                FD_ENTRY("optim.round2.pt_gamma_init", optim.round2.pt_gamma_init),
                FD_ENTRY("optim.round2.pt_gamma_min", optim.round2.pt_gamma_min),
                FD_ENTRY("optim.round2.pt_target_swap", optim.round2.pt_target_swap),
                FD_ENTRY("optim.round2.pt_ctrl_gain", optim.round2.pt_ctrl_gain),
                FD_ENTRY("optim.round2.pt_anneal_frac", optim.round2.pt_anneal_frac),
                FD_ENTRY("optim.round2.pt_logw_clip", optim.round2.pt_logw_clip),
                FD_ENTRY("optim.round2.two_way_damping", optim.round2.two_way_damping),
                FD_ENTRY("optim.round2.damping_min", optim.round2.damping_min, ValidateScope::Round2Enabled,
                         RangeRule::MinExcl, 0.0),
                FD_ENTRY("optim.round2.damping_max", optim.round2.damping_max, ValidateScope::Round2Enabled,
                         RangeRule::MinExcl, 0.0),
                FD_ENTRY("optim.round2.snr_trust_region", optim.round2.snr_trust_region),
                FD_ENTRY("optim.round2.nc_min", optim.round2.nc_min, ValidateScope::Round2Enabled, RangeRule::MinExcl,
                         0.0),
                FD_ENTRY("optim.round2.nc_max", optim.round2.nc_max, ValidateScope::Round2Enabled, RangeRule::MinExcl,
                         0.0),
                FD_ENTRY("optim.round2.snr_c_lo", optim.round2.snr_c_lo, ValidateScope::Round2Enabled,
                         RangeRule::Closed, -1.0, 1.0),
                FD_ENTRY("optim.round2.snr_c_hi", optim.round2.snr_c_hi, ValidateScope::Round2Enabled,
                         RangeRule::Closed, -1.0, 1.0),
                FD_ENTRY("optim.round2.snr_oos_cap", optim.round2.snr_oos_cap, ValidateScope::Round2Enabled,
                         RangeRule::MinExcl, 0.0),
                FD_ENTRY("optim.round2.snr_polish_frac", optim.round2.snr_polish_frac, ValidateScope::Round2Enabled,
                         RangeRule::Closed, 0.0, 1.0),
                FD_ENTRY("optim.round2.snr_warmup_steps", optim.round2.snr_warmup_steps, ValidateScope::Round2Enabled,
                         RangeRule::MinIncl, 1.0),
                FD_ENTRY("optim.round2.total_iterations", optim.round2.total_iterations),

                FD_ENTRY("optim.lifecycle.enabled", optim.lifecycle.enabled),
                FD_ENTRY("optim.lifecycle.probe_steps", optim.lifecycle.probe_steps, ValidateScope::LifecycleEnabled,
                         RangeRule::MinIncl, 1.0),
                FD_ENTRY("optim.lifecycle.steady_vpe_thresh", optim.lifecycle.steady_vpe_thresh,
                         ValidateScope::LifecycleEnabled, RangeRule::MinExcl, 0.0),
                FD_ENTRY("optim.lifecycle.steady_fs_thresh", optim.lifecycle.steady_fs_thresh,
                         ValidateScope::LifecycleEnabled, RangeRule::MinExcl, 0.0),
                FD_ENTRY("optim.lifecycle.probe_steady_fs_thresh", optim.lifecycle.probe_steady_fs_thresh,
                         ValidateScope::LifecycleEnabled, RangeRule::MinExcl, 0.0),
                FD_ENTRY("optim.lifecycle.descent_rel_vpe_thresh", optim.lifecycle.descent_rel_vpe_thresh,
                         ValidateScope::LifecycleEnabled, RangeRule::MinExcl, 0.0),
                FD_ENTRY("optim.lifecycle.descent_rel_vpe_ratio", optim.lifecycle.descent_rel_vpe_ratio,
                         ValidateScope::LifecycleEnabled, RangeRule::MinExcl, 0.0),
                FD_ENTRY("optim.lifecycle.steady_vpe_ratio_min", optim.lifecycle.steady_vpe_ratio_min,
                         ValidateScope::LifecycleEnabled, RangeRule::Closed, 0.0, 2.0),
                FD_ENTRY("optim.lifecycle.steady_cos_max", optim.lifecycle.steady_cos_max,
                         ValidateScope::LifecycleEnabled, RangeRule::MinExcl, 0.0, 0.0, true,
                         "optim.lifecycle.steady_cos_thresh"),
                FD_ENTRY("optim.lifecycle.allow_homotopy", optim.lifecycle.allow_homotopy),
                FD_ENTRY("optim.lifecycle.homotopy_min_electrons", optim.lifecycle.homotopy_min_electrons,
                         ValidateScope::LifecycleEnabled, RangeRule::MinIncl, 1.0),
                FD_ENTRY("optim.lifecycle.homotopy_max_vpe", optim.lifecycle.homotopy_max_vpe,
                         ValidateScope::LifecycleEnabled, RangeRule::MinExcl, 0.0),
                FD_ENTRY("optim.lifecycle.homotopy_vee_scale_init", optim.lifecycle.homotopy_vee_scale_init,
                         ValidateScope::LifecycleEnabled, RangeRule::MinIncl, 0.0),
                FD_ENTRY("optim.lifecycle.escape_frac", optim.lifecycle.escape_frac, ValidateScope::LifecycleEnabled,
                         RangeRule::Closed, 0.0, 1.0),
                FD_ENTRY("optim.lifecycle.escape_min_steps", optim.lifecycle.escape_min_steps,
                         ValidateScope::LifecycleEnabled, RangeRule::MinIncl, 1.0),
                FD_ENTRY("optim.lifecycle.escape_max_steps", optim.lifecycle.escape_max_steps),
                FD_ENTRY("optim.lifecycle.min_descent_steps", optim.lifecycle.min_descent_steps,
                         ValidateScope::LifecycleEnabled, RangeRule::MinIncl, 0.0),
                FD_ENTRY("optim.lifecycle.max_descent_dwell_steps", optim.lifecycle.max_descent_dwell_steps),
                FD_ENTRY("optim.lifecycle.steady_confirm_steps", optim.lifecycle.steady_confirm_steps,
                         ValidateScope::LifecycleEnabled, RangeRule::MinIncl, 1.0),
                FD_ENTRY("optim.lifecycle.steady_min_remaining_steps", optim.lifecycle.steady_min_remaining_steps,
                         ValidateScope::LifecycleEnabled, RangeRule::MinIncl, 0.0),
                FD_ENTRY("optim.lifecycle.descent_damping_min", optim.lifecycle.descent_damping_min,
                         ValidateScope::LifecycleEnabled, RangeRule::MinExcl, 0.0),
                FD_ENTRY("optim.lifecycle.descent_damping_max", optim.lifecycle.descent_damping_max),
                FD_ENTRY("optim.lifecycle.descent_nc_min", optim.lifecycle.descent_nc_min,
                         ValidateScope::LifecycleEnabled, RangeRule::MinExcl, 0.0),
                FD_ENTRY("optim.lifecycle.descent_nc_max", optim.lifecycle.descent_nc_max),
                FD_ENTRY("optim.lifecycle.history_len", optim.lifecycle.history_len, ValidateScope::LifecycleEnabled,
                         RangeRule::Closed, 0.0, 16.0),
                FD_ENTRY("optim.lifecycle.history_vram_budget_gib", optim.lifecycle.history_vram_budget_gib,
                         ValidateScope::LifecycleEnabled, RangeRule::MinExcl, 0.0),
                FD_ENTRY("optim.lifecycle.history_gamma", optim.lifecycle.history_gamma,
                         ValidateScope::LifecycleEnabled, RangeRule::HalfOpenLo, 0.0, 1.0),
                FD_ENTRY("optim.lifecycle.history_sigma_fs", optim.lifecycle.history_sigma_fs,
                         ValidateScope::LifecycleEnabled, RangeRule::MinExcl, 0.0),
                FD_ENTRY("optim.lifecycle.history_gauge_weight", optim.lifecycle.history_gauge_weight,
                         ValidateScope::LifecycleEnabled, RangeRule::MinIncl, 0.0),
                FD_ENTRY("optim.lifecycle.history_alpha_target", optim.lifecycle.history_alpha_target,
                         ValidateScope::LifecycleEnabled, RangeRule::Open, 0.0, 1.0),
                FD_ENTRY("optim.lifecycle.alpha_ramp_steps", optim.lifecycle.alpha_ramp_steps,
                         ValidateScope::LifecycleEnabled, RangeRule::MinIncl, 0.0),
                FD_ENTRY("optim.lifecycle.steady_damping_min", optim.lifecycle.steady_damping_min,
                         ValidateScope::LifecycleEnabled, RangeRule::MinExcl, 0.0),
                FD_ENTRY("optim.lifecycle.steady_damping_max", optim.lifecycle.steady_damping_max),
                FD_ENTRY("optim.lifecycle.steady_nc_min", optim.lifecycle.steady_nc_min,
                         ValidateScope::LifecycleEnabled, RangeRule::MinExcl, 0.0),
                FD_ENTRY("optim.lifecycle.steady_nc_max", optim.lifecycle.steady_nc_max),
                FD_ENTRY("optim.lifecycle.min_steady_steps", optim.lifecycle.min_steady_steps,
                         ValidateScope::LifecycleEnabled, RangeRule::MinIncl, 0.0),
                FD_ENTRY("optim.lifecycle.max_steady_dwell_steps", optim.lifecycle.max_steady_dwell_steps),
                FD_ENTRY("optim.lifecycle.downshift_grace_steps", optim.lifecycle.downshift_grace_steps,
                         ValidateScope::LifecycleEnabled, RangeRule::MinIncl, 0.0),
                FD_ENTRY("optim.lifecycle.downshift_confirm_steps", optim.lifecycle.downshift_confirm_steps,
                         ValidateScope::LifecycleEnabled, RangeRule::MinIncl, 1.0),
                FD_ENTRY("optim.lifecycle.downshift_vpe_mult", optim.lifecycle.downshift_vpe_mult,
                         ValidateScope::LifecycleEnabled, RangeRule::MinExcl, 1.0),
                FD_ENTRY("optim.lifecycle.downshift_fs_mult", optim.lifecycle.downshift_fs_mult,
                         ValidateScope::LifecycleEnabled, RangeRule::MinExcl, 1.0),
                FD_ENTRY("optim.lifecycle.plateau_downshift_vpe_mult", optim.lifecycle.plateau_downshift_vpe_mult,
                         ValidateScope::LifecycleEnabled, RangeRule::MinExcl, 1.0),
                FD_ENTRY("optim.lifecycle.allow_plateau_break", optim.lifecycle.allow_plateau_break),
                FD_ENTRY("optim.lifecycle.plateau_window", optim.lifecycle.plateau_window,
                         ValidateScope::LifecycleEnabled, RangeRule::MinIncl, 2.0),
                FD_ENTRY("optim.lifecycle.plateau_z", optim.lifecycle.plateau_z, ValidateScope::LifecycleEnabled,
                         RangeRule::MinIncl, 0.0),
                FD_ENTRY("optim.lifecycle.max_plateau_bursts", optim.lifecycle.max_plateau_bursts,
                         ValidateScope::LifecycleEnabled, RangeRule::MinIncl, 0.0),
                FD_ENTRY("optim.lifecycle.plateau_burst_frac", optim.lifecycle.plateau_burst_frac,
                         ValidateScope::LifecycleEnabled, RangeRule::Closed, 0.0, 1.0),
                FD_ENTRY("optim.lifecycle.plateau_burst_min_steps", optim.lifecycle.plateau_burst_min_steps,
                         ValidateScope::LifecycleEnabled, RangeRule::MinIncl, 1.0),
                FD_ENTRY("optim.lifecycle.plateau_burst_max_steps", optim.lifecycle.plateau_burst_max_steps),
                FD_ENTRY("optim.lifecycle.temp_alpha_init", optim.lifecycle.temp_alpha_init),
                FD_ENTRY("optim.lifecycle.temp_alpha_min", optim.lifecycle.temp_alpha_min,
                         ValidateScope::LifecycleEnabled, RangeRule::HalfOpenLo, 0.0, 2.0),
                FD_ENTRY("optim.lifecycle.temp_ess_start", optim.lifecycle.temp_ess_start,
                         ValidateScope::LifecycleEnabled, RangeRule::HalfOpenLo, 0.0, 1.0),
                FD_ENTRY("optim.lifecycle.temp_ess_end", optim.lifecycle.temp_ess_end, ValidateScope::LifecycleEnabled,
                         RangeRule::HalfOpenLo, 0.0, 1.0),
                FD_ENTRY("optim.lifecycle.temp_anneal_frac", optim.lifecycle.temp_anneal_frac,
                         ValidateScope::LifecycleEnabled, RangeRule::HalfOpenLo, 0.0, 1.0),
                FD_ENTRY("optim.lifecycle.temp_ctrl_gain", optim.lifecycle.temp_ctrl_gain,
                         ValidateScope::LifecycleEnabled, RangeRule::MinIncl, 0.0),
                FD_ENTRY("optim.lifecycle.temp_logw_clip", optim.lifecycle.temp_logw_clip,
                         ValidateScope::LifecycleEnabled, RangeRule::MinIncl, 0.0),
                FD_ENTRY("optim.lifecycle.polish_frac", optim.lifecycle.polish_frac, ValidateScope::LifecycleEnabled,
                         RangeRule::Closed, 0.0, 1.0),
                FD_ENTRY("optim.lifecycle.polish_min_steps", optim.lifecycle.polish_min_steps,
                         ValidateScope::LifecycleEnabled, RangeRule::MinIncl, 0.0),
                FD_ENTRY("optim.lifecycle.polish_hist_vpe_max", optim.lifecycle.polish_hist_vpe_max,
                         ValidateScope::LifecycleEnabled, RangeRule::MinExcl, 0.0),
                FD_ENTRY("optim.lifecycle.polish_hist_fs_max", optim.lifecycle.polish_hist_fs_max,
                         ValidateScope::LifecycleEnabled, RangeRule::MinExcl, 0.0),
                FD_ENTRY("optim.lifecycle.polish_lr_min_ratio", optim.lifecycle.polish_lr_min_ratio,
                         ValidateScope::LifecycleEnabled, RangeRule::HalfOpenLo, 0.0, 1.0),
                FD_ENTRY("optim.lifecycle.use_ps_clip", optim.lifecycle.use_ps_clip),
                FD_ENTRY("optim.lifecycle.ps_clip_min_electrons", optim.lifecycle.ps_clip_min_electrons,
                         ValidateScope::LifecycleEnabled, RangeRule::MinIncl, 1.0),
                FD_ENTRY("optim.lifecycle.ps_clip_c_o", optim.lifecycle.ps_clip_c_o, ValidateScope::LifecycleEnabled,
                         RangeRule::MinIncl, 0.0),
                FD_ENTRY("optim.lifecycle.ps_clip_c_e", optim.lifecycle.ps_clip_c_e, ValidateScope::LifecycleEnabled,
                         RangeRule::MinIncl, 0.0),
                FD_ENTRY("optim.lifecycle.total_iterations", optim.lifecycle.total_iterations),

                FD_ENTRY("log.stats_frequency", log.stats_frequency),
                FD_ENTRY("log.save_frequency", log.save_frequency),
                FD_ENTRY("log.save_path", log.save_path),
                FD_ENTRY("log.restore_path", log.restore_path),
                FD_ENTRY("pretrain.method", pretrain.method),
                FD_ENTRY("pretrain.iterations", pretrain.iterations),
                FD_ENTRY("pretrain.basis", pretrain.basis),
                FD_ENTRY("pretrain.scf_fraction", pretrain.scf_fraction),
                FD_ENTRY("pretrain.optimizer", pretrain.optimizer),
                FD_ENTRY("pretrain.lr", pretrain.lr, ValidateScope::Always, RangeRule::MinExcl, 0.0),
                FD_ENTRY("observables.s2", observables.s2),
                FD_ENTRY("observables.dipole", observables.dipole),
                FD_ENTRY("observables.density", observables.density),
                FD_ENTRY("observables.density_basis", observables.density_basis),
                FD_ENTRY("observables.breit_pauli", observables.breit_pauli),
                FD_ENTRY("observables.breit_pauli_width", observables.breit_pauli_width),
                FD_ENTRY("observables.spin_orbit", observables.spin_orbit),
                FD_ENTRY("observables.has_spin_orbit_center", observables.has_spin_orbit_center),
                FD_ENTRY("observables.zora_scaled", observables.zora_scaled),
                FD_ENTRY("observables.bp_so_2e", observables.bp_so_2e),
                FD_ENTRY("observables.bp_so_2e_width", observables.bp_so_2e_width),
                FD_SYM_BLOCK("observables.symmetry", observables.symmetry),
                FD_ENTRY("debug.deterministic", debug.deterministic),
                FD_ENTRY("debug.check_nan", debug.check_nan),
            };
        return f;
      }();
  return kFields;
}

#undef FD_ENTRY
#undef FD_CUSTOM
#undef FD_SYM_BLOCK
#undef FD_EKSPRING_COMMON

const std::unordered_map<std::string_view, const FieldDesc*>& field_lookup() {
  static const std::unordered_map<std::string_view, const FieldDesc*> kMap = []() {
    std::unordered_map<std::string_view, const FieldDesc*> m;
    const auto& table = field_table();
    m.reserve(table.size() * 2);
    for (const auto& fd : table) {
      m[fd.path] = &fd;
      if (fd.alias1)
        m[fd.alias1] = &fd;
      if (fd.alias2)
        m[fd.alias2] = &fd;
    }
    return m;
  }();
  return kMap;
}

bool scope_active(const FermiNetConfig& cfg, ValidateScope s) {
  switch (s) {
    case ValidateScope::Always:
      return true;
    case ValidateScope::AdamEkSpring:
      return cfg.optim.optimizer == "adam_ekspring";
    case ValidateScope::SecondOrder:
      return cfg.optim.second_order.any_enabled();
    case ValidateScope::Round2Enabled:
      return cfg.optim.round2.any_enabled();
    case ValidateScope::CoreHoleEnabled:
      return cfg.optim.core_hole.enabled;
    case ValidateScope::LifecycleEnabled:
      return cfg.optim.lifecycle.enabled || cfg.optim.optimizer == "lifecycle_ekspring";
    case ValidateScope::NodusFormer:
      return cfg.network.network_type == "nodusformer" || cfg.network.network_type == "fast_psiformer_lowrank";
    case ValidateScope::FirNodusFormer:
      return is_fir_nodusformer(cfg.network.network_type);
  }
  return false;
}

bool check_range_rule(double v, RangeRule rule, double lo, double hi) {
  switch (rule) {
    case RangeRule::None:
      return true;
    case RangeRule::MinIncl:
      return v >= lo;
    case RangeRule::MinExcl:
      return v > lo;
    case RangeRule::MaxIncl:
      return v <= hi;
    case RangeRule::Closed:
      return v >= lo && v <= hi;
    case RangeRule::HalfOpenLo:
      return v > lo && v <= hi;
    case RangeRule::HalfOpenHi:
      return v >= lo && v < hi;
    case RangeRule::Open:
      return v > lo && v < hi;
  }
  return true;
}

void validate_fields_from_table(const FermiNetConfig& cfg) {
  for (const auto& fd : field_table()) {
    const void* p = fd.const_ptr(cfg);
    if (fd.kind == FieldKind::Double) {
      const double v = *static_cast<const double*>(p);
      if (!std::isfinite(v)) {
        throw std::invalid_argument(std::string("Config field '") + fd.path + "' must be finite");
      }
      if (scope_active(cfg, fd.scope) && !check_range_rule(v, fd.range, fd.lo, fd.hi)) {
        throw std::invalid_argument(std::string("Config field '") + fd.path + "' out of valid range");
      }
    } else if (scope_active(cfg, fd.scope) && fd.range != RangeRule::None) {
      double v = 0.0;
      if (fd.kind == FieldKind::Int)
        v = static_cast<double>(*static_cast<const int*>(p));
      else if (fd.kind == FieldKind::Int64)
        v = static_cast<double>(*static_cast<const std::int64_t*>(p));
      else if (fd.kind == FieldKind::SizeT)
        v = static_cast<double>(*static_cast<const std::size_t*>(p));
      else
        continue;
      if (!check_range_rule(v, fd.range, fd.lo, fd.hi)) {
        throw std::invalid_argument(std::string("Config field '") + fd.path + "' out of valid range");
      }
    }
  }
}

std::vector<int> parse_int_list_str(const std::string& raw_val) {
  std::vector<int> dst;
  std::string cur;
  for (char ch : raw_val) {
    if (ch == '[' || ch == ']' || ch == '(' || ch == ')' || ch == ' ' || ch == '\t')
      continue;
    if (ch == ',') {
      if (!cur.empty()) {
        dst.push_back(parse_int_strict(cur));
        cur.clear();
      }
    } else {
      cur.push_back(ch);
    }
  }
  if (!cur.empty())
    dst.push_back(parse_int_strict(cur));
  return dst;
}

std::vector<double> parse_dbl_list_str(const std::string& raw_val) {
  std::vector<double> out;
  std::string cur;
  for (char ch : raw_val) {
    if (ch == '[' || ch == ']' || ch == '(' || ch == ')' || ch == ' ' || ch == '\t')
      continue;
    if (ch == ',') {
      if (!cur.empty()) {
        out.push_back(parse_dbl_strict(cur));
        cur.clear();
      }
    } else {
      cur.push_back(ch);
    }
  }
  if (!cur.empty())
    out.push_back(parse_dbl_strict(cur));
  return out;
}

std::vector<std::string> parse_str_list_str(const std::string& raw_val) {
  std::vector<std::string> out;
  std::string cur;
  for (char ch : raw_val) {
    if (ch == '[' || ch == ']' || ch == '(' || ch == ')' || ch == '"' || ch == '\'' || ch == ' ' || ch == '\t')
      continue;
    if (ch == ',') {
      if (!cur.empty()) {
        out.push_back(cur);
        cur.clear();
      }
    } else {
      cur.push_back(ch);
    }
  }
  if (!cur.empty())
    out.push_back(cur);
  return out;
}

void apply_scalar_path(FermiNetConfig& cfg,
                       const std::string& key,
                       const std::string& raw_val,
                       const std::unordered_set<std::string>* explicit_paths = nullptr) {
  const auto& lookup = field_lookup();
  const auto it = lookup.find(key);
  if (it != lookup.end()) {
    const FieldDesc* fd = it->second;
    void* dst = fd->mut_ptr(cfg);
    switch (fd->kind) {
      case FieldKind::Bool:
        *static_cast<bool*>(dst) = parse_bool_strict(raw_val);
        break;
      case FieldKind::Int:
        *static_cast<int*>(dst) = parse_int_strict(raw_val);
        break;
      case FieldKind::Int64:
        *static_cast<std::int64_t*>(dst) = parse_i64_strict(raw_val);
        break;
      case FieldKind::SizeT:
        *static_cast<std::size_t*>(dst) = parse_u64_strict(raw_val);
        break;
      case FieldKind::Double:
        *static_cast<double*>(dst) = parse_dbl_strict(raw_val);
        break;
      case FieldKind::String:
        *static_cast<std::string*>(dst) = raw_val;
        break;
      case FieldKind::OptBool: {
        auto* opt = static_cast<std::optional<bool>*>(dst);
        if (raw_val == "null" || raw_val == "None" || raw_val == "auto")
          opt->reset();
        else
          *opt = parse_bool_strict(raw_val);
        break;
      }
      case FieldKind::SpinInBackbone: {
        auto* sib = static_cast<int*>(dst);
        if (raw_val == "auto" || raw_val == "none" || raw_val == "None" || raw_val == "null" || raw_val == "-1") {
          *sib = -1;
        } else {
          *sib = parse_bool_strict(raw_val) ? 1 : 0;
        }
        break;
      }
      case FieldKind::TargetMj: {
        auto* rc = static_cast<RelativisticConfig*>(dst);
        if (raw_val == "none" || raw_val == "None" || raw_val == "null" || raw_val.empty()) {
          rc->has_target_mj = false;
          rc->target_mj = 0.0;
        } else {
          rc->has_target_mj = true;
          rc->target_mj = parse_dbl_strict(raw_val);
        }
        break;
      }
      case FieldKind::DampingModeE:
        *static_cast<DampingMode*>(dst) = parse_damping_mode(raw_val);
        break;
      case FieldKind::EkfacModeE:
        *static_cast<EkfacMode*>(dst) = parse_ekfac_mode(raw_val);
        break;
      case FieldKind::GramModeE:
        *static_cast<GramMode*>(dst) = parse_gram_mode(raw_val);
        break;
      case FieldKind::NystromDiagRegE:
        *static_cast<NystromDiagReg*>(dst) = parse_nystrom_diag_reg(raw_val);
        break;
      case FieldKind::WdModeE:
        *static_cast<WeightDecayMode*>(dst) = parse_wd_mode(raw_val);
        break;
      case FieldKind::TrustMetricE:
        *static_cast<TrustRegionMetric*>(dst) = parse_trust_metric(raw_val);
        break;
      case FieldKind::SolverTypeE:
        *static_cast<SolverType*>(dst) = parse_solver_type(raw_val);
        break;
      case FieldKind::KfacDiagModeE:
        *static_cast<KfacGenericDiagMode*>(dst) = parse_kfac_diag_mode(raw_val);
        break;
      case FieldKind::AlphaModeE:
        *static_cast<AlphaScheduleMode*>(dst) = parse_alpha_mode(raw_val);
        break;
      case FieldKind::SubsampleModeE:
        *static_cast<SubsampleMode*>(dst) = parse_subsample_mode(raw_val);
        break;
      case FieldKind::MomentumGainModeE:
        *static_cast<MomentumGainMode*>(dst) = parse_momentum_gain_mode(raw_val);
        break;
      case FieldKind::ResUseGeodesic: {
        auto* rc = static_cast<ResConfig*>(dst);
        const bool en = parse_bool_strict(raw_val);
        rc->rnc_order = en ? 2 : 1;
        rc->use_geodesic = en;
        break;
      }
      case FieldKind::GeodesicGuardBool: {
        auto* rg = static_cast<RncConfig*>(dst);
        const bool en = parse_bool_strict(raw_val);
        rg->min_ess = en ? 0.85 : 0.0;
        rg->max_defect = en ? 0.5 : 0.0;
        break;
      }
    }
    if (fd->post_set)
      fd->post_set(cfg, explicit_paths);
    return;
  }

  if (key == "system.gen_ecp.species")
    cfg.system.gen_ecp.species = parse_str_list_str(raw_val);
  else if (key == "system.pseudo_hamiltonian.species")
    cfg.system.pseudo_hamiltonian.species = parse_str_list_str(raw_val);
  else if (key == "network.ferminet.schnet_electron_electron_convolutions")
    cfg.network.ferminet.schnet_electron_electron_convolutions = parse_int_list_str(raw_val);
  else if (key == "network.ferminet.electron_nuclear_aux_dims")
    cfg.network.ferminet.electron_nuclear_aux_dims = parse_int_list_str(raw_val);
  else if (key == "network.psiformer.mlp_hidden_dims")
    cfg.network.psiformer.mlp_hidden_dims = parse_int_list_str(raw_val);
  else if (key == "network.nodusformer.mlp_hidden_dims")
    cfg.network.nodusformer.mlp_hidden_dims = parse_int_list_str(raw_val);
  else if (key == "network.nodusformer.dense_steps") {
    if (raw_val == "null" || raw_val == "None")
      cfg.network.nodusformer.dense_steps.reset();
    else
      cfg.network.nodusformer.dense_steps = parse_int_list_str(raw_val);
  } else if (key == "network.fir_nodusformer.mlp_hidden_dims")
    cfg.network.fir_nodusformer.mlp_hidden_dims = parse_int_list_str(raw_val);
  else if (key == "network.fir_nodusformer.dense_steps") {
    if (raw_val == "null" || raw_val == "None")
      cfg.network.fir_nodusformer.dense_steps.reset();
    else
      cfg.network.fir_nodusformer.dense_steps = parse_int_list_str(raw_val);
  } else if (key == "optim.basis_anchor.penalty_weights")
    cfg.optim.basis_anchor.penalty_weights = parse_dbl_list_str(raw_val);
  else if (key == "optim.vmc_overlap.weights")
    cfg.optim.vmc_overlap.weights = parse_dbl_list_str(raw_val);
  else {
    throw std::invalid_argument("Unknown FermiNetConfig key: " + key);
  }
}

struct JsonBuilder {
  struct Item {
    std::string key;
    std::string raw_json;
    std::unique_ptr<JsonBuilder> obj;
  };
  std::vector<Item> items;
  std::unordered_map<std::string, std::size_t> index;

  void set_raw(std::string_view path, std::string raw) {
    const std::size_t dot = path.find('.');
    if (dot == std::string_view::npos) {
      std::string k(path);
      auto it = index.find(k);
      if (it == index.end()) {
        index.emplace(k, items.size());
        items.push_back(Item{std::move(k), std::move(raw), nullptr});
      } else {
        items[it->second].raw_json = std::move(raw);
        items[it->second].obj.reset();
      }
      return;
    }
    std::string head(path.substr(0, dot));
    auto it = index.find(head);
    JsonBuilder* child = nullptr;
    if (it == index.end()) {
      auto ptr = std::make_unique<JsonBuilder>();
      child = ptr.get();
      index.emplace(head, items.size());
      items.push_back(Item{std::move(head), {}, std::move(ptr)});
    } else {
      if (!items[it->second].obj) {
        items[it->second].obj = std::make_unique<JsonBuilder>();
        items[it->second].raw_json.clear();
      }
      child = items[it->second].obj.get();
    }
    child->set_raw(path.substr(dot + 1), std::move(raw));
  }

  void emit(std::ostringstream& o, int indent = 0) const {
    const std::string pad(static_cast<std::size_t>(indent), ' ');
    const std::string cpad(static_cast<std::size_t>(indent + 2), ' ');
    o << "{\n";
    for (std::size_t i = 0; i < items.size(); ++i) {
      o << cpad << json_escape(items[i].key) << ": ";
      if (items[i].obj) {
        items[i].obj->emit(o, indent + 2);
      } else {
        o << items[i].raw_json;
      }
      o << (i + 1 < items.size() ? ",\n" : "\n");
    }
    o << pad << "}";
  }
};

std::string format_finite_double(double v, const char* path) {
  if (!std::isfinite(v)) {
    throw std::invalid_argument(std::string("Non-finite floating-point value for config key '") + path + "'");
  }
  std::ostringstream oss;
  oss.precision(17);
  oss << v;
  return oss.str();
}

std::string format_int_vec(const std::vector<int>& vec) {
  std::ostringstream o;
  o << "[";
  for (std::size_t i = 0; i < vec.size(); ++i)
    o << (i ? ", " : "") << vec[i];
  o << "]";
  return o.str();
}

std::string format_dbl_vec(const std::vector<double>& vec, const char* path) {
  std::ostringstream o;
  o.precision(17);
  o << "[";
  for (std::size_t i = 0; i < vec.size(); ++i) {
    if (!std::isfinite(vec[i])) {
      throw std::invalid_argument(std::string("Non-finite floating-point element in '") + path + "'");
    }
    o << (i ? ", " : "") << vec[i];
  }
  o << "]";
  return o.str();
}

std::string format_str_vec(const std::vector<std::string>& vec) {
  std::ostringstream o;
  o << "[";
  for (std::size_t i = 0; i < vec.size(); ++i)
    o << (i ? ", " : "") << json_escape(vec[i]);
  o << "]";
  return o.str();
}

std::string format_vec3(const std::array<double, 3>& v, const char* path) {
  for (double x : v) {
    if (!std::isfinite(x)) {
      throw std::invalid_argument(std::string("Non-finite floating-point element in '") + path + "'");
    }
  }
  std::ostringstream o;
  o.precision(17);
  o << "[" << v[0] << ", " << v[1] << ", " << v[2] << "]";
  return o.str();
}

void collect_json_field_paths(const std::string& prefix, const JsonVal& v, std::unordered_set<std::string>& out) {
  if (v.type == JsonVal::kObj) {
    for (const auto& kv : v.obj) {
      const std::string sub = prefix.empty() ? kv.first : (prefix + "." + kv.first);
      collect_json_field_paths(sub, kv.second, out);
    }
    return;
  }
  if (!prefix.empty()) {
    const auto& lookup = field_lookup();
    const auto it = lookup.find(prefix);
    if (it != lookup.end()) {
      out.insert(it->second->path);
    } else {
      out.insert(prefix);
    }
  }
}

void walk_json_tree(FermiNetConfig& cfg,
                    const std::string& prefix,
                    const JsonVal& v,
                    const std::unordered_set<std::string>* explicit_paths = nullptr) {
  if (prefix == "system.electrons" && v.type == JsonVal::kArr && v.arr.size() == 2) {
    cfg.system.electrons = {static_cast<int>(v.arr[0].num), static_cast<int>(v.arr[1].num)};
    return;
  }
  if (prefix == "system.molecule" && v.type == JsonVal::kArr) {
    cfg.system.molecule.clear();
    for (const auto& item : v.arr) {
      if (item.type != JsonVal::kObj)
        continue;
      Atom a;
      if (item.obj.count("symbol"))
        a.symbol = item.obj.at("symbol").str;
      if (item.obj.count("atomic_number"))
        a.atomic_number = static_cast<int>(item.obj.at("atomic_number").num);
      else if (!a.symbol.empty())
        a.atomic_number = element_by_symbol(a.symbol).atomic_number;
      if (item.obj.count("core_electrons"))
        a.core_electrons = static_cast<int>(item.obj.at("core_electrons").num);
      if (item.obj.count("charge"))
        a.charge = item.obj.at("charge").num;
      else
        a.charge = static_cast<double>(a.atomic_number - a.core_electrons);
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
    for (int i = 0; i < 9; ++i)
      A[i] = v.arr[static_cast<std::size_t>(i)].num;
    cfg.system.pbc_lattice = LatticeSpec::from_lattice(A);
    return;
  }
  if (prefix == "system.gen_ecp.species" && v.type == JsonVal::kArr) {
    cfg.system.gen_ecp.species.clear();
    for (const auto& x : v.arr)
      cfg.system.gen_ecp.species.push_back(x.str);
    return;
  }
  if (prefix == "system.pseudo_hamiltonian.species" && v.type == JsonVal::kArr) {
    cfg.system.pseudo_hamiltonian.species.clear();
    for (const auto& x : v.arr)
      cfg.system.pseudo_hamiltonian.species.push_back(x.str);
    return;
  }
  if (prefix == "network.ferminet.hidden_dims" && v.type == JsonVal::kArr) {
    cfg.network.ferminet.hidden_dims.clear();
    for (const auto& pair : v.arr) {
      if (pair.type == JsonVal::kArr && pair.arr.size() == 2) {
        cfg.network.ferminet.hidden_dims.emplace_back(static_cast<int>(pair.arr[0].num),
                                                      static_cast<int>(pair.arr[1].num));
      }
    }
    return;
  }
  if (prefix == "network.ferminet.schnet_electron_electron_convolutions" && v.type == JsonVal::kArr) {
    cfg.network.ferminet.schnet_electron_electron_convolutions.clear();
    for (const auto& x : v.arr)
      cfg.network.ferminet.schnet_electron_electron_convolutions.push_back(static_cast<int>(x.num));
    return;
  }
  if (prefix == "network.ferminet.electron_nuclear_aux_dims" && v.type == JsonVal::kArr) {
    cfg.network.ferminet.electron_nuclear_aux_dims.clear();
    for (const auto& x : v.arr)
      cfg.network.ferminet.electron_nuclear_aux_dims.push_back(static_cast<int>(x.num));
    return;
  }
  if (prefix == "network.psiformer.mlp_hidden_dims" && v.type == JsonVal::kArr) {
    cfg.network.psiformer.mlp_hidden_dims.clear();
    for (const auto& x : v.arr)
      cfg.network.psiformer.mlp_hidden_dims.push_back(static_cast<int>(x.num));
    return;
  }
  if (prefix == "network.nodusformer.mlp_hidden_dims" && v.type == JsonVal::kArr) {
    cfg.network.nodusformer.mlp_hidden_dims.clear();
    for (const auto& x : v.arr)
      cfg.network.nodusformer.mlp_hidden_dims.push_back(static_cast<int>(x.num));
    return;
  }
  if (prefix == "network.nodusformer.dense_steps") {
    if (v.type == JsonVal::kNull)
      cfg.network.nodusformer.dense_steps.reset();
    else if (v.type == JsonVal::kArr) {
      auto& steps = cfg.network.nodusformer.dense_steps.emplace();
      for (const auto& x : v.arr)
        steps.push_back(static_cast<int>(x.num));
    } else
      throw std::invalid_argument("dense_steps expects an array or null");
    return;
  }
  if (prefix == "network.fir_nodusformer.mlp_hidden_dims" && v.type == JsonVal::kArr) {
    cfg.network.fir_nodusformer.mlp_hidden_dims.clear();
    for (const auto& x : v.arr)
      cfg.network.fir_nodusformer.mlp_hidden_dims.push_back(static_cast<int>(x.num));
    return;
  }
  if (prefix == "network.fir_nodusformer.dense_steps") {
    if (v.type == JsonVal::kNull)
      cfg.network.fir_nodusformer.dense_steps.reset();
    else if (v.type == JsonVal::kArr) {
      auto& steps = cfg.network.fir_nodusformer.dense_steps.emplace();
      for (const auto& x : v.arr)
        steps.push_back(static_cast<int>(x.num));
    } else
      throw std::invalid_argument("dense_steps expects an array or null");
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
    for (const auto& x : v.arr)
      cfg.optim.basis_anchor.penalty_weights.push_back(x.num);
    return;
  }
  if (prefix == "optim.vmc_overlap.weights" && v.type == JsonVal::kArr) {
    cfg.optim.vmc_overlap.weights.clear();
    for (const auto& x : v.arr)
      cfg.optim.vmc_overlap.weights.push_back(x.num);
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
    if (prefix == "system.relativistic.target_mj" || prefix == "network.psiformer.spin_in_backbone" ||
        prefix == "mcmc.metric_drift" || prefix == "mcmc.unr_metric_drift") {
      apply_scalar_path(cfg, prefix, "null", explicit_paths);
    }
    return;
  }
  if (v.type == JsonVal::kObj) {
    for (const auto& kv : v.obj) {
      const std::string sub = prefix.empty() ? kv.first : (prefix + "." + kv.first);
      walk_json_tree(cfg, sub, kv.second, explicit_paths);
    }
    return;
  }
  if (v.type == JsonVal::kBool) {
    apply_scalar_path(cfg, prefix, v.b ? "true" : "false", explicit_paths);
  } else if (v.type == JsonVal::kStr) {
    apply_scalar_path(cfg, prefix, v.str, explicit_paths);
  } else if (v.type == JsonVal::kNum) {
    if (!v.raw_num.empty()) {
      apply_scalar_path(cfg, prefix, v.raw_num, explicit_paths);
    } else {
      std::ostringstream oss;
      oss.precision(17);
      oss << v.num;
      apply_scalar_path(cfg, prefix, oss.str(), explicit_paths);
    }
  }
}

}  // namespace

std::string FermiNetConfig::to_json() const {
  JsonBuilder jb;
  for (const auto& fd : field_table()) {
    if (!fd.emit_in_json)
      continue;
    const void* p = fd.const_ptr(*this);
    switch (fd.kind) {
      case FieldKind::Bool:
        jb.set_raw(fd.path, *static_cast<const bool*>(p) ? "true" : "false");
        break;
      case FieldKind::Int:
        jb.set_raw(fd.path, std::to_string(*static_cast<const int*>(p)));
        break;
      case FieldKind::Int64:
        jb.set_raw(fd.path, std::to_string(*static_cast<const std::int64_t*>(p)));
        break;
      case FieldKind::SizeT:
        jb.set_raw(fd.path, std::to_string(*static_cast<const std::size_t*>(p)));
        break;
      case FieldKind::Double:
        jb.set_raw(fd.path, format_finite_double(*static_cast<const double*>(p), fd.path));
        break;
      case FieldKind::String:
        jb.set_raw(fd.path, json_escape(*static_cast<const std::string*>(p)));
        break;
      case FieldKind::OptBool: {
        const auto& ob = *static_cast<const std::optional<bool>*>(p);
        jb.set_raw(fd.path, ob.has_value() ? (*ob ? "true" : "false") : "null");
        break;
      }
      case FieldKind::SpinInBackbone: {
        const int v = *static_cast<const int*>(p);
        jb.set_raw(fd.path, v < 0 ? "null" : (v ? "true" : "false"));
        break;
      }
      case FieldKind::TargetMj: {
        const auto& rc = *static_cast<const RelativisticConfig*>(p);
        jb.set_raw(fd.path, rc.has_target_mj ? format_finite_double(rc.target_mj, fd.path) : "null");
        break;
      }
      case FieldKind::DampingModeE:
        jb.set_raw(fd.path, json_escape(damping_mode_str(*static_cast<const DampingMode*>(p))));
        break;
      case FieldKind::EkfacModeE:
        jb.set_raw(fd.path, json_escape(ekfac_mode_str(*static_cast<const EkfacMode*>(p))));
        break;
      case FieldKind::GramModeE:
        jb.set_raw(fd.path, json_escape(gram_mode_str(*static_cast<const GramMode*>(p))));
        break;
      case FieldKind::NystromDiagRegE:
        jb.set_raw(fd.path, json_escape(nystrom_diag_reg_str(*static_cast<const NystromDiagReg*>(p))));
        break;
      case FieldKind::WdModeE:
        jb.set_raw(fd.path, json_escape(wd_mode_str(*static_cast<const WeightDecayMode*>(p))));
        break;
      case FieldKind::TrustMetricE:
        jb.set_raw(fd.path, json_escape(trust_metric_str(*static_cast<const TrustRegionMetric*>(p))));
        break;
      case FieldKind::SolverTypeE:
        jb.set_raw(fd.path, json_escape(solver_type_str(*static_cast<const SolverType*>(p))));
        break;
      case FieldKind::KfacDiagModeE:
        jb.set_raw(fd.path, json_escape(kfac_diag_mode_str(*static_cast<const KfacGenericDiagMode*>(p))));
        break;
      case FieldKind::AlphaModeE:
        jb.set_raw(fd.path, json_escape(alpha_mode_str(*static_cast<const AlphaScheduleMode*>(p))));
        break;
      case FieldKind::SubsampleModeE:
        jb.set_raw(fd.path, json_escape(subsample_mode_str(*static_cast<const SubsampleMode*>(p))));
        break;
      case FieldKind::MomentumGainModeE:
        jb.set_raw(fd.path, json_escape(momentum_gain_mode_str(*static_cast<const MomentumGainMode*>(p))));
        break;
      case FieldKind::ResUseGeodesic:
      case FieldKind::GeodesicGuardBool:
        break;
    }
  }

  jb.set_raw("system.electrons",
             "[" + std::to_string(system.electrons[0]) + ", " + std::to_string(system.electrons[1]) + "]");
  jb.set_raw("system.gen_ecp.species", format_str_vec(system.gen_ecp.species));
  jb.set_raw("system.pseudo_hamiltonian.species", format_str_vec(system.pseudo_hamiltonian.species));
  if (system.pbc_lattice.enabled) {
    std::ostringstream pbc;
    pbc.precision(17);
    pbc << "[";
    for (int i = 0; i < 9; ++i) {
      if (!std::isfinite(system.pbc_lattice.lattice[i])) {
        throw std::invalid_argument("Non-finite floating-point value in 'system.pbc_lattice'");
      }
      pbc << (i ? ", " : "") << system.pbc_lattice.lattice[i];
    }
    pbc << "]";
    jb.set_raw("system.pbc_lattice", pbc.str());
  }
  {
    std::ostringstream mol;
    mol.precision(17);
    mol << "[";
    for (std::size_t i = 0; i < system.molecule.size(); ++i) {
      const auto& a = system.molecule[i];
      if (!std::isfinite(a.charge)) {
        throw std::invalid_argument("Non-finite charge in 'system.molecule'");
      }
      mol << (i ? ", " : "") << "{\"symbol\": " << json_escape(a.symbol) << ", \"atomic_number\": " << a.atomic_number
          << ", \"charge\": " << a.charge << ", \"core_electrons\": " << a.core_electrons
          << ", \"coords\": " << format_vec3(a.coords, "system.molecule.coords") << "}";
    }
    mol << "]";
    jb.set_raw("system.molecule", mol.str());
  }
  {
    std::ostringstream hd;
    hd << "[";
    for (std::size_t i = 0; i < network.ferminet.hidden_dims.size(); ++i) {
      hd << (i ? ", " : "") << "[" << network.ferminet.hidden_dims[i].first << ", "
         << network.ferminet.hidden_dims[i].second << "]";
    }
    hd << "]";
    jb.set_raw("network.ferminet.hidden_dims", hd.str());
  }
  jb.set_raw("network.ferminet.schnet_electron_electron_convolutions",
             format_int_vec(network.ferminet.schnet_electron_electron_convolutions));
  jb.set_raw("network.ferminet.electron_nuclear_aux_dims", format_int_vec(network.ferminet.electron_nuclear_aux_dims));
  jb.set_raw("network.psiformer.mlp_hidden_dims", format_int_vec(network.psiformer.mlp_hidden_dims));
  jb.set_raw("network.nodusformer.mlp_hidden_dims", format_int_vec(network.nodusformer.mlp_hidden_dims));
  jb.set_raw("network.nodusformer.dense_steps",
             network.nodusformer.dense_steps ? format_int_vec(*network.nodusformer.dense_steps) : "null");
  jb.set_raw("network.fir_nodusformer.mlp_hidden_dims", format_int_vec(network.fir_nodusformer.mlp_hidden_dims));
  jb.set_raw("network.fir_nodusformer.dense_steps",
             network.fir_nodusformer.dense_steps ? format_int_vec(*network.fir_nodusformer.dense_steps) : "null");
  jb.set_raw("network.symmetry_projection.origin",
             format_vec3(network.symmetry_projection.origin, "network.symmetry_projection.origin"));
  jb.set_raw("optim.basis_anchor.penalty_weights",
             format_dbl_vec(optim.basis_anchor.penalty_weights, "optim.basis_anchor.penalty_weights"));
  jb.set_raw("optim.vmc_overlap.weights", format_dbl_vec(optim.vmc_overlap.weights, "optim.vmc_overlap.weights"));
  jb.set_raw("optim.symmetry.origin", format_vec3(optim.symmetry.origin, "optim.symmetry.origin"));
  jb.set_raw("observables.spin_orbit_center",
             observables.has_spin_orbit_center
                 ? format_vec3(observables.spin_orbit_center, "observables.spin_orbit_center")
                 : "null");
  jb.set_raw("observables.symmetry.origin", format_vec3(observables.symmetry.origin, "observables.symmetry.origin"));

  std::ostringstream o;
  jb.emit(o, 0);
  o << "\n";
  return o.str();
}

FermiNetConfig FermiNetConfig::from_json(const std::string& json_text) {
  FermiNetConfig cfg;
  JsonParser parser(json_text);
  JsonVal root = parser.parse();
  std::unordered_set<std::string> explicit_paths;
  collect_json_field_paths("", root, explicit_paths);
  walk_json_tree(cfg, "", root, &explicit_paths);
  sync_subconfigs_impl(cfg, &explicit_paths);
  return cfg;
}

FermiNetConfig FermiNetConfig::load_json_file(const std::string& path) {
  std::ifstream ifs(path);
  if (!ifs)
    throw std::runtime_error("Cannot open JSON config file: " + path);
  std::ostringstream ss;
  ss << ifs.rdbuf();
  return from_json(ss.str());
}

void FermiNetConfig::save_json_file(const std::string& path) const {
  std::ofstream ofs(path, std::ios::trunc);
  if (!ofs)
    throw std::runtime_error("Cannot write JSON config file: " + path);
  ofs << to_json();
}

namespace {

void apply_cli_override_impl(FermiNetConfig& cfg,
                             const std::string& key_eq_value,
                             std::unordered_set<std::string>* explicit_paths) {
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

  const auto& lookup = field_lookup();
  const auto it = lookup.find(key);
  const std::string canonical = (it != lookup.end()) ? std::string(it->second->path) : key;

  const double old_lr_rate = cfg.optim.lr.rate;
  const double old_lr_decay = cfg.optim.lr.decay;
  const double old_lr_delay = cfg.optim.lr.delay;
  const double old_clip = cfg.optim.clip_local_energy;
  const bool old_clip_med = cfg.optim.clip_median;
  const bool old_center_clip = cfg.optim.center_at_clip;

  if (explicit_paths != nullptr)
    explicit_paths->insert(canonical);
  apply_scalar_path(cfg, key, val, explicit_paths);

  auto is_expl = [explicit_paths](const std::string& p) noexcept -> bool {
    return explicit_paths != nullptr && explicit_paths->count(p) != 0;
  };
  if (canonical == "optim.lr.rate") {
    auto prop = [&](const char* pfx, LrScheduleConfig& dst) {
      if (!is_expl(std::string(pfx) + ".rate") && dst.rate == old_lr_rate) {
        dst.rate = cfg.optim.lr.rate;
      }
    };
    prop("optim.adam.lr", cfg.optim.adam.lr);
    prop("optim.lamb.lr", cfg.optim.lamb.lr);
    prop("optim.kfac.lr", cfg.optim.kfac.lr);
    prop("optim.spring.lr", cfg.optim.spring.lr);
    prop("optim.kspring.lr", cfg.optim.kspring.lr);
    prop("optim.ekspring.lr", cfg.optim.ekspring.lr);
    prop("optim.res.lr", cfg.optim.res.lr);
  } else if (canonical == "optim.lr.decay") {
    auto prop = [&](const char* pfx, LrScheduleConfig& dst) {
      if (!is_expl(std::string(pfx) + ".decay") && dst.decay == old_lr_decay) {
        dst.decay = cfg.optim.lr.decay;
      }
    };
    prop("optim.adam.lr", cfg.optim.adam.lr);
    prop("optim.lamb.lr", cfg.optim.lamb.lr);
    prop("optim.kfac.lr", cfg.optim.kfac.lr);
    prop("optim.spring.lr", cfg.optim.spring.lr);
    prop("optim.kspring.lr", cfg.optim.kspring.lr);
    prop("optim.ekspring.lr", cfg.optim.ekspring.lr);
    prop("optim.res.lr", cfg.optim.res.lr);
  } else if (canonical == "optim.lr.delay") {
    auto prop = [&](const char* pfx, LrScheduleConfig& dst) {
      if (!is_expl(std::string(pfx) + ".delay") && dst.delay == old_lr_delay) {
        dst.delay = cfg.optim.lr.delay;
      }
    };
    prop("optim.adam.lr", cfg.optim.adam.lr);
    prop("optim.lamb.lr", cfg.optim.lamb.lr);
    prop("optim.kfac.lr", cfg.optim.kfac.lr);
    prop("optim.spring.lr", cfg.optim.spring.lr);
    prop("optim.kspring.lr", cfg.optim.kspring.lr);
    prop("optim.ekspring.lr", cfg.optim.ekspring.lr);
    prop("optim.res.lr", cfg.optim.res.lr);
  } else if (canonical == "optim.clip_local_energy") {
    auto prop = [&](const char* pfx, auto& dst) {
      if (!is_expl(std::string(pfx) + ".clip_local_energy") && dst.clip_local_energy == old_clip) {
        dst.clip_local_energy = cfg.optim.clip_local_energy;
      }
    };
    prop("optim.spring", cfg.optim.spring);
    prop("optim.kspring", cfg.optim.kspring);
    prop("optim.ekspring", cfg.optim.ekspring);
    prop("optim.res", cfg.optim.res);
  } else if (canonical == "optim.clip_median") {
    auto prop = [&](const char* pfx, auto& dst) {
      if (!is_expl(std::string(pfx) + ".clip_from_median") && dst.clip_from_median == old_clip_med) {
        dst.clip_from_median = cfg.optim.clip_median;
      }
    };
    prop("optim.spring", cfg.optim.spring);
    prop("optim.kspring", cfg.optim.kspring);
    prop("optim.ekspring", cfg.optim.ekspring);
    prop("optim.res", cfg.optim.res);
  } else if (canonical == "optim.center_at_clip") {
    auto prop = [&](const char* pfx, auto& dst) {
      if (!is_expl(std::string(pfx) + ".center_at_clipped_energy") && dst.center_at_clipped_energy == old_center_clip) {
        dst.center_at_clipped_energy = cfg.optim.center_at_clip;
      }
    };
    prop("optim.spring", cfg.optim.spring);
    prop("optim.kspring", cfg.optim.kspring);
    prop("optim.ekspring", cfg.optim.ekspring);
    prop("optim.res", cfg.optim.res);
  }

  RobustOptConfig r_synced = cfg.optim.robust;
  if (r_synced.total_iterations <= 0)
    r_synced.total_iterations = cfg.optim.iterations;
  cfg.optim.spring.robust = r_synced;
  cfg.optim.ekspring.robust = r_synced;
  cfg.optim.res.robust = r_synced;
  Round2OptConfig r2_synced = cfg.optim.round2;
  if (r2_synced.total_iterations <= 0)
    r2_synced.total_iterations = cfg.optim.iterations;
  cfg.optim.spring.round2 = r2_synced;
  cfg.optim.ekspring.round2 = r2_synced;
  cfg.optim.res.round2 = r2_synced;
  if (canonical == "optim.optimizer" && cfg.optim.optimizer == "lifecycle_ekspring" &&
      !is_expl("optim.lifecycle.enabled")) {
    cfg.optim.lifecycle.enabled = true;
  }
}

}  // namespace

void FermiNetConfig::apply_cli_override(const std::string& key_eq_value) {
  apply_cli_override_impl(*this, key_eq_value, nullptr);
}

void FermiNetConfig::apply_cli_args(int argc, const char* const* argv) {
  std::unordered_set<std::string> explicit_paths;
  for (int i = 1; i < argc; ++i) {
    const std::string arg(argv[i]);
    if (arg.rfind("--config=", 0) == 0) {
      const std::string path = arg.substr(9);
      std::ifstream ifs(path);
      if (!ifs)
        throw std::runtime_error("Cannot open JSON config file: " + path);
      std::ostringstream ss;
      ss << ifs.rdbuf();
      JsonParser parser(ss.str());
      JsonVal root = parser.parse();
      explicit_paths.clear();
      collect_json_field_paths("", root, explicit_paths);
      FermiNetConfig loaded;
      walk_json_tree(loaded, "", root, &explicit_paths);
      sync_subconfigs_impl(loaded, &explicit_paths);
      *this = std::move(loaded);
    } else if (arg.find('=') != std::string::npos && arg.rfind("--", 0) == 0) {
      apply_cli_override_impl(*this, arg, &explicit_paths);
    }
  }
}

std::unique_ptr<Optimizer> make_optimizer(const OptimConfig& cfg,
                                          const std::vector<ParamBlockMeta>& blocks,
                                          std::size_t num_params,
                                          const double* init_params) {
  if (cfg.optimizer == "none")
    return nullptr;
  if (cfg.optimizer == "adam") {
    auto opt = std::make_unique<AdamOptimizer>(cfg.adam);
    opt->init(num_params);
    return opt;
  }
  if (cfg.optimizer == "lamb") {
    auto opt = std::make_unique<LambOptimizer>(cfg.lamb, blocks);
    opt->init(num_params);
    return opt;
  }
  if (cfg.optimizer == "kfac") {
    return std::make_unique<KfacOptimizer>(cfg.kfac, blocks, num_params);
  }
  if (cfg.optimizer == "spring") {
    auto opt = std::make_unique<SpringOptimizer>(cfg.spring, blocks);
    opt->init(num_params, init_params);
    return opt;
  }
  if (cfg.optimizer == "kspring") {
    return std::make_unique<KSpringOptimizer>(cfg.kspring, blocks, num_params, init_params);
  }
  if (cfg.optimizer == "proximal_ekspring") {
    return std::make_unique<ProximalEkSpringOptimizer>(cfg.ekspring, blocks, num_params, init_params);
  }
  if (cfg.optimizer == "res") {
    return std::make_unique<EkSpringOptimizer>(cfg.res.to_ekspring_config(), blocks, num_params, init_params);
  }
  if (cfg.optimizer == "ekspring" || cfg.optimizer == "adam_ekspring" || cfg.optimizer == "lifecycle_ekspring") {
    return std::make_unique<EkSpringOptimizer>(cfg.ekspring, blocks, num_params, init_params);
  }
  throw std::invalid_argument("Unrecognized optim.optimizer: " + cfg.optimizer);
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

FermiNetConfig make_diatomic(const std::string& sym1,
                             const std::string& sym2,
                             double bond_length,
                             const std::string& units) {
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
      Atom("C", 6, {0.0, 0.0, 0.0}), Atom("H", 1, {+d, +d, +d}), Atom("H", 1, {+d, -d, -d}),
      Atom("H", 1, {-d, +d, -d}),    Atom("H", 1, {-d, -d, +d}),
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
      Atom("C", 6, {0.0, 0.0, +1.26517}),      Atom("C", 6, {0.0, 0.0, -1.26517}),
      Atom("H", 1, {0.0, +1.74365, +2.32889}), Atom("H", 1, {0.0, -1.74365, +2.32889}),
      Atom("H", 1, {0.0, +1.74365, -2.32889}), Atom("H", 1, {0.0, -1.74365, -2.32889}),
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
    if (std::isspace(c))
      continue;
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
  if (name == "atom")
    return make_atom("Li");
  if (name == "diatomic")
    return make_diatomic("N", "N", 2.074);
  if (name == "ch4")
    return make_ch4();
  if (name == "nh3")
    return make_nh3();
  if (name == "c2h4")
    return make_c2h4();
  if (name == "hcl")
    return make_hcl();
  if (name == "h4")
    return make_h4();
  if (name == "hn")
    return make_hn();
  if (name == "organic")
    return make_organic();
  if (name == "heg")
    return make_heg();
  if (name == "li_excited")
    return make_li_excited();
  if (name == "li_wqmc")
    return make_li_wqmc();
  if (name == "excited/presets") {
    FermiNetConfig c = make_ch4();
    apply_psiformer_preset(c);
    apply_spring_preset(c, 2);
    return c;
  }
  if (name == "excited/atoms")
    return make_excited_atom();
  if (name == "excited/carbon_dimer")
    return make_carbon_dimer();
  if (name == "excited/twisted_ethylene")
    return make_twisted_ethylene();
  if (name == "excited/double_excitation")
    return make_double_excitation();
  if (name == "excited/benzene")
    return make_benzene();
  if (name == "excited/oscillator")
    return make_oscillator_eval();
  throw std::invalid_argument("Unknown preset config name: " + name);
}

}  // namespace presets

}  // namespace ferminet::opt
