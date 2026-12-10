#include "ferminet/ham/gen_ecp.hpp"
#include "ferminet/ham/units.hpp"
#include "tables_internal.hpp"

#include <algorithm>
#include <cassert>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>

namespace ferminet::ham {

namespace {

inline void horner_val_and_deriv(double s,
                                 const std::vector<double>& coeffs,
                                 double& val_out,
                                 double& deriv_out) noexcept {
  if (coeffs.empty()) {
    val_out = 0.0;
    deriv_out = 0.0;
    return;
  }
  const std::size_t deg = coeffs.size() - 1;
  double v = coeffs[deg];
  double d = 0.0;
  for (std::size_t k = deg; k > 0; --k) {
    d = std::fma(d, s, v);
    v = std::fma(v, s, coeffs[k - 1]);
  }
  val_out = v;
  deriv_out = d;
}

inline double int_pow_pos(double r, double r2, int p) noexcept {
  if (p <= 0) return 1.0;
  if (p == 1) return r;
  if (p == 2) return r2;
  if (p == 3) return r2 * r;
  if (p == 4) return r2 * r2;
  double acc = 1.0;
  double base = r;
  int e = p;
  while (e > 0) {
    if (e & 1) acc *= base;
    base *= base;
    e >>= 1;
  }
  return acc;
}

void eval_spec_a_g_np(const GenECPElementSpec& spec,
                      double s,
                      double& a_v,
                      double& ap_v,
                      double& g_v,
                      double& gp_v) noexcept {
  a_v = ap_v = g_v = gp_v = 0.0;
  for (const auto& t : spec.a_terms) {
    if (t.coeff == 0.0) continue;
    const double e = std::exp(-t.alpha * s);
    const double sp = (t.power == 0) ? 1.0 : std::pow(s, t.power);
    a_v += t.coeff * sp * e;
    if (t.power == 0) {
      ap_v += (-t.alpha * t.coeff) * e;
    } else {
      const double sp_m1 = (t.power == 1) ? 1.0 : std::pow(s, t.power - 1);
      ap_v += t.coeff * (static_cast<double>(t.power) * sp_m1 - t.alpha * sp) * e;
    }
  }
  for (const auto& t : spec.g_terms) {
    if (t.coeff == 0.0) continue;
    const double e = std::exp(-t.alpha * s);
    const double sq = (t.power == 0) ? 1.0 : std::pow(s, t.power);
    g_v += t.coeff * sq * e;
    if (t.power == 0) {
      gp_v += (-t.alpha * t.coeff) * e;
    } else {
      const double sq_m1 = (t.power == 1) ? 1.0 : std::pow(s, t.power - 1);
      gp_v += t.coeff * (static_cast<double>(t.power) * sq_m1 - t.alpha * sq) * e;
    }
  }
}

double compute_spec_mass_cutoff(const GenECPElementSpec& spec, double tol) noexcept {
  if (!spec.has_mass_perturbation() || tol <= 0.0) return 0.0;
  // Scan fine grid from r = 20.0 down to 0.0 to find exact last radius exceeding tol
  constexpr int kSteps = 4000;
  constexpr double kRMax = 20.0;
  for (int i = kSteps; i >= 0; --i) {
    const double r = kRMax * static_cast<double>(i) / static_cast<double>(kSteps);
    const double s = r * r;
    double a, ap, g, gp;
    eval_spec_a_g_np(spec, s, a, ap, g, gp);
    const double dm = std::max(std::abs(a), std::abs(a + s * g));
    const double b_mag = std::abs(2.0 * ap + 4.0 * g + 2.0 * s * gp) * r;
    if (std::max(dm, b_mag) > tol) {
      return std::min(kRMax, r + (kRMax / static_cast<double>(kSteps)) * 2.0);
    }
  }
  return 0.0;
}

double compute_erf_local_cutoff(const GenECPElementSpec& spec, double tol) noexcept {
  if (!spec.erf_alpha.has_value() || tol <= 0.0) return 0.0;
  const double a0 = *spec.erf_alpha;
  constexpr int kSteps = 4000;
  constexpr double kRMax = 20.0;
  for (int i = kSteps; i >= 1; --i) {
    const double r = kRMax * static_cast<double>(i) / static_cast<double>(kSteps);
    const double r2 = r * r;
    double v_sr = spec.z_eff * (std::erfc(a0 * r) / r);
    for (const auto& t : spec.local_ecp) {
      v_sr += std::abs(t.coeff) * std::pow(r, t.n - 2) * std::exp(-t.alpha * r2);
    }
    if (std::abs(v_sr) > tol) {
      return std::min(kRMax, r + (kRMax / static_cast<double>(kSteps)) * 2.0);
    }
  }
  return 0.0;
}

// Minimal, zero-dependency recursive-descent JSON parser for `gen_ecp_v1` schema!
struct MiniJsonVal {
  enum Type { kNull, kBool, kNum, kStr, kArr, kObj } type = kNull;
  double num = 0.0;
  bool bval = false;
  std::string str;
  std::vector<MiniJsonVal> arr;
  std::vector<std::pair<std::string, MiniJsonVal>> obj;

  const MiniJsonVal* find(const std::string& key) const {
    if (type != kObj) return nullptr;
    for (const auto& kv : obj) {
      if (kv.first == key) return &kv.second;
    }
    return nullptr;
  }
};

class MiniJsonParser {
 public:
  explicit MiniJsonParser(const std::string& s) : s_(s) {}

  MiniJsonVal parse() {
    skip_ws();
    return parse_val();
  }

 private:
  void skip_ws() {
    while (pos_ < s_.size() && std::isspace(static_cast<unsigned char>(s_[pos_]))) ++pos_;
  }

  char peek() {
    skip_ws();
    return pos_ < s_.size() ? s_[pos_] : '\0';
  }

  std::string parse_str() {
    skip_ws();
    if (pos_ >= s_.size() || s_[pos_] != '"') {
      throw std::invalid_argument("Expected JSON string");
    }
    ++pos_;
    std::string out;
    while (pos_ < s_.size() && s_[pos_] != '"') {
      if (s_[pos_] == '\\' && pos_ + 1 < s_.size()) {
        ++pos_;
      }
      out.push_back(s_[pos_++]);
    }
    if (pos_ >= s_.size() || s_[pos_] != '"') {
      throw std::invalid_argument("Unterminated JSON string");
    }
    ++pos_;
    return out;
  }

  MiniJsonVal parse_val() {
    const char ch = peek();
    if (ch == '"') {
      MiniJsonVal v;
      v.type = MiniJsonVal::kStr;
      v.str = parse_str();
      return v;
    }
    if (ch == '[') {
      ++pos_;
      MiniJsonVal v;
      v.type = MiniJsonVal::kArr;
      if (peek() == ']') {
        ++pos_;
        return v;
      }
      while (true) {
        v.arr.push_back(parse_val());
        const char sep = peek();
        if (sep == ',') {
          ++pos_;
        } else if (sep == ']') {
          ++pos_;
          break;
        } else {
          throw std::invalid_argument("Malformed JSON array");
        }
      }
      return v;
    }
    if (ch == '{') {
      ++pos_;
      MiniJsonVal v;
      v.type = MiniJsonVal::kObj;
      if (peek() == '}') {
        ++pos_;
        return v;
      }
      while (true) {
        std::string key = parse_str();
        if (peek() != ':') throw std::invalid_argument("Expected ':' in JSON object");
        ++pos_;
        v.obj.emplace_back(std::move(key), parse_val());
        const char sep = peek();
        if (sep == ',') {
          ++pos_;
        } else if (sep == '}') {
          ++pos_;
          break;
        } else {
          throw std::invalid_argument("Malformed JSON object");
        }
      }
      return v;
    }
    if (s_.compare(pos_, 4, "null") == 0) {
      pos_ += 4;
      return MiniJsonVal{};
    }
    if (s_.compare(pos_, 4, "true") == 0) {
      pos_ += 4;
      MiniJsonVal v;
      v.type = MiniJsonVal::kBool;
      v.bval = true;
      return v;
    }
    if (s_.compare(pos_, 5, "false") == 0) {
      pos_ += 5;
      MiniJsonVal v;
      v.type = MiniJsonVal::kBool;
      v.bval = false;
      return v;
    }
    // Number (zero-copy via strtod)
    const char* start = s_.c_str() + pos_;
    char* end_ptr = nullptr;
    const double d = std::strtod(start, &end_ptr);
    if (end_ptr == start) {
      throw std::invalid_argument("Expected JSON number");
    }
    pos_ = static_cast<std::size_t>(end_ptr - s_.c_str());
    MiniJsonVal v;
    v.type = MiniJsonVal::kNum;
    v.num = d;
    return v;
  }

  const std::string& s_;
  std::size_t pos_ = 0;
};

GenECPElementSpec spec_from_json_obj(const MiniJsonVal& obj, const std::string& fallback_sym) {
  GenECPElementSpec sp;
  if (const auto* s = obj.find("symbol")) sp.symbol = s->str;
  if (sp.symbol.empty()) sp.symbol = canonical_element_symbol(fallback_sym);
  if (const auto* ce = obj.find("core_electrons")) sp.core_electrons = static_cast<int>(ce->num);
  if (const auto* ze = obj.find("z_eff")) sp.z_eff = ze->num;
  if (const auto* ea = obj.find("erf_alpha")) {
    if (ea->type == MiniJsonVal::kNum) sp.erf_alpha = ea->num;
  }
  if (const auto* at = obj.find("a_terms")) {
    for (const auto& t : at->arr) {
      if (t.arr.size() >= 3) {
        sp.a_terms.push_back(
            GenPolyGaussianTerm{static_cast<int>(t.arr[0].num), t.arr[1].num, t.arr[2].num});
      }
    }
  }
  if (const auto* gt = obj.find("g_terms")) {
    for (const auto& t : gt->arr) {
      if (t.arr.size() >= 3) {
        sp.g_terms.push_back(
            GenPolyGaussianTerm{static_cast<int>(t.arr[0].num), t.arr[1].num, t.arr[2].num});
      }
    }
  }
  if (const auto* lt = obj.find("local_ecp")) {
    for (const auto& t : lt->arr) {
      if (t.arr.size() >= 3) {
        sp.local_ecp.push_back(
            ECPGaussianTerm{-1, static_cast<int>(t.arr[0].num), t.arr[1].num, t.arr[2].num});
      }
    }
  }
  if (const auto* nlt = obj.find("delta_nl_ecp")) {
    for (const auto& ch_pair : nlt->arr) {
      if (ch_pair.arr.size() == 2) {
        const int lv = static_cast<int>(ch_pair.arr[0].num);
        for (const auto& t : ch_pair.arr[1].arr) {
          if (t.arr.size() >= 3) {
            sp.delta_nl_ecp.push_back(
                ECPGaussianTerm{lv, static_cast<int>(t.arr[0].num), t.arr[1].num, t.arr[2].num});
          }
        }
      }
    }
  }
  return sp;
}

}  // namespace

bool GenECPElementSpec::has_mass_perturbation() const noexcept {
  for (const auto& t : a_terms) {
    if (t.coeff != 0.0) return true;
  }
  for (const auto& t : g_terms) {
    if (t.coeff != 0.0) return true;
  }
  return false;
}

bool GenECPElementSpec::is_pure_local() const noexcept {
  for (const auto& t : delta_nl_ecp) {
    if (t.coeff != 0.0) return false;
  }
  return true;
}

double GenECPElementSpec::min_eigenvalue(double r_max, std::size_t n_grid) const noexcept {
  double lam_min = 0.5;
  const std::size_t n = std::max<std::size_t>(2, n_grid);
  for (std::size_t i = 0; i < n; ++i) {
    const double r = r_max * static_cast<double>(i) / static_cast<double>(n - 1);
    const double s = r * r;
    double a, ap, g, gp;
    eval_spec_a_g_np(*this, s, a, ap, g, gp);
    const double m_perp = 0.5 + a;
    const double m_r = 0.5 + a + s * g;
    lam_min = std::min(lam_min, std::min(m_perp, m_r));
  }
  return lam_min;
}

namespace {

std::string normalize_gen_preset_key(const std::string& raw) {
  std::string out;
  out.reserve(raw.size());
  for (unsigned char ch : raw) {
    if (std::isspace(ch)) continue;
    char c = static_cast<char>(std::tolower(ch));
    if (c == '-') c = '_';
    out.push_back(c);
  }
  return out;
}

GenECPElementSpec decode_raw_gen_entry(const detail::RawGenECPEntry& r) {
  GenECPElementSpec sp;
  sp.symbol = r.symbol;
  sp.core_electrons = r.core_electrons;
  sp.z_eff = r.z_eff;
  if (r.has_erf_alpha) sp.erf_alpha = r.erf_alpha;
  sp.a_terms.reserve(r.n_a_terms);
  for (std::size_t k = 0; k < r.n_a_terms; ++k) {
    sp.a_terms.push_back(
        GenPolyGaussianTerm{r.a_terms[k].power, r.a_terms[k].alpha, r.a_terms[k].coeff});
  }
  sp.g_terms.reserve(r.n_g_terms);
  for (std::size_t k = 0; k < r.n_g_terms; ++k) {
    sp.g_terms.push_back(
        GenPolyGaussianTerm{r.g_terms[k].power, r.g_terms[k].alpha, r.g_terms[k].coeff});
  }
  sp.local_ecp.reserve(r.n_local_terms);
  for (std::size_t k = 0; k < r.n_local_terms; ++k) {
    const auto& lt = r.local_terms[k];
    sp.local_ecp.push_back(ECPGaussianTerm{lt.l, lt.n, lt.alpha, lt.coeff});
  }
  sp.delta_nl_ecp.reserve(r.n_nl_terms);
  for (std::size_t k = 0; k < r.n_nl_terms; ++k) {
    const auto& nt = r.nl_terms[k];
    sp.delta_nl_ecp.push_back(ECPGaussianTerm{nt.l, nt.n, nt.alpha, nt.coeff});
  }
  return sp;
}

const detail::RawGenECPEntry* select_raw_gen_registry(const std::string& preset,
                                                      std::size_t& count) noexcept {
  const std::string k = normalize_gen_preset_key(preset);
  if (k == "gen_ecp" || k == "gen_ph" || k == "genph") {
    return detail::raw_gen_ecp_registry(count);
  }
  if (k == "gen_ph_sf6" || k == "gen_ecp_sf6" || k == "sf6_gen_ph" || k == "sf6_gen_ecp") {
    return detail::raw_gen_ecp_sf6_registry(count);
  }
  if (k == "gen_ph_sf6_pure" || k == "gen_ecp_sf6_pure" || k == "sf6_gen_ph_pure" ||
      k == "sf6_gen_ecp_pure" || k == "gen_ph_sf6_pure_local") {
    return detail::raw_gen_ecp_sf6_pure_registry(count);
  }
  count = 0;
  return nullptr;
}

}  // namespace

bool is_builtin_gen_ecp_element(const std::string& symbol) noexcept {
  const std::string canon = canonical_element_symbol(symbol);
  std::size_t count = 0;
  const detail::RawGenECPEntry* reg = detail::raw_gen_ecp_registry(count);
  for (std::size_t i = 0; i < count; ++i) {
    if (canon == reg[i].symbol) return true;
  }
  return false;
}

std::vector<std::string> builtin_gen_ecp_elements() {
  std::size_t count = 0;
  const detail::RawGenECPEntry* reg = detail::raw_gen_ecp_registry(count);
  std::vector<std::string> out;
  out.reserve(count);
  for (std::size_t i = 0; i < count; ++i) {
    out.emplace_back(reg[i].symbol);
  }
  return out;
}

bool is_builtin_gen_ecp_preset(const std::string& preset) noexcept {
  std::size_t count = 0;
  return select_raw_gen_registry(preset, count) != nullptr;
}

GenECPElementSpec load_builtin_gen_ecp_preset(const std::string& preset,
                                              const std::string& symbol) {
  std::size_t count = 0;
  const detail::RawGenECPEntry* reg = select_raw_gen_registry(preset, count);
  if (!reg) {
    throw std::invalid_argument("Unknown built-in GenECP preset: " + preset);
  }
  const std::string canon = canonical_element_symbol(symbol);
  for (std::size_t i = 0; i < count; ++i) {
    if (canon == reg[i].symbol) {
      return decode_raw_gen_entry(reg[i]);
    }
  }
  throw std::invalid_argument("Built-in GenECP preset '" + preset +
                              "' not registered for element: " + symbol);
}

GenECPElementSpec load_builtin_gen_ecp(const std::string& symbol) {
  return load_builtin_gen_ecp_preset("gen_ecp", symbol);
}

GenECPElementSpec parse_gen_ecp_json(const std::string& json_text_or_path,
                                     const std::string& symbol) {
  std::string content = json_text_or_path;
  if (json_text_or_path.find('{') == std::string::npos) {
    std::ifstream ifs(json_text_or_path);
    if (!ifs) {
      throw std::invalid_argument("Cannot open GenECP JSON file: " + json_text_or_path);
    }
    std::ostringstream oss;
    oss << ifs.rdbuf();
    content = oss.str();
  }

  const std::string canon = canonical_element_symbol(symbol);
  MiniJsonParser parser(content);
  const MiniJsonVal root = parser.parse();
  const auto* elems = root.find("elements");
  const auto* vars = root.find("variants");
  if (elems != nullptr) {
    if (const auto* sub = elems->find(symbol)) {
      return spec_from_json_obj(*sub, symbol);
    }
  }
  if (vars != nullptr) {
    if (const auto* sub = vars->find(symbol)) {
      return spec_from_json_obj(*sub, symbol);
    }
  }
  if (elems != nullptr) {
    if (const auto* sub = elems->find(canon)) {
      return spec_from_json_obj(*sub, canon);
    }
  }
  if (vars != nullptr) {
    if (const auto* sub = vars->find(canon)) {
      return spec_from_json_obj(*sub, canon);
    }
  }
  if (elems != nullptr) {
    throw std::invalid_argument("Element " + symbol + " not found in GenECP JSON");
  }
  if (const auto* sub = root.find(symbol)) {
    return spec_from_json_obj(*sub, symbol);
  }
  if (const auto* sub = root.find(canon)) {
    return spec_from_json_obj(*sub, canon);
  }
  return spec_from_json_obj(root, canon);
}

// =============================================================================
// GenMassTable
// =============================================================================

GenMassTable::GenMassTable(const SystemSpec& sys,
                           const std::vector<const GenECPElementSpec*>& per_atom_specs,
                           double mass_cutoff_tol)
    : sys_(sys) {
  const std::size_t na = sys_.atoms.size();
  if (per_atom_specs.size() != na) return;

  for (std::size_t ia = 0; ia < na; ++ia) {
    const GenECPElementSpec* sp = per_atom_specs[ia];
    if (!sp || !sp->has_mass_perturbation()) continue;

    AtomMassEntry entry;
    entry.atom_idx = ia;
    entry.r_cut_mass = compute_spec_mass_cutoff(*sp, mass_cutoff_tol);
    r_cut_max_ = std::max(r_cut_max_, entry.r_cut_mass);

    auto find_or_add_exp = [&](double alpha) -> SharedExpGroup& {
      for (auto& g : entry.exp_groups) {
        if (std::abs(g.alpha - alpha) <= 1e-14 * std::max(1.0, std::abs(g.alpha))) {
          return g;
        }
      }
      entry.exp_groups.push_back(SharedExpGroup{alpha, {}, {}});
      return entry.exp_groups.back();
    };

    for (const auto& t : sp->a_terms) {
      if (t.coeff == 0.0) continue;
      auto& grp = find_or_add_exp(t.alpha);
      if (grp.a_coeffs.size() <= static_cast<std::size_t>(t.power)) {
        grp.a_coeffs.resize(static_cast<std::size_t>(t.power) + 1, 0.0);
      }
      grp.a_coeffs[static_cast<std::size_t>(t.power)] += t.coeff;
    }
    for (const auto& t : sp->g_terms) {
      if (t.coeff == 0.0) continue;
      auto& grp = find_or_add_exp(t.alpha);
      if (grp.g_coeffs.size() <= static_cast<std::size_t>(t.power)) {
        grp.g_coeffs.resize(static_cast<std::size_t>(t.power) + 1, 0.0);
      }
      grp.g_coeffs[static_cast<std::size_t>(t.power)] += t.coeff;
    }

    entries_.push_back(std::move(entry));
  }

  if (entries_.empty()) return;

  pbc_enabled_ = sys_.pbc.enabled;
  if (pbc_enabled_) {
    lll_reduce_basis(sys_.pbc.lattice.data(), A_lll_.data(), nullptr, inv_A_lll_.data(), 0.75);
    pbc_shifts_ = compute_pbc_lattice_shifts(A_lll_.data(), r_cut_max_, true);
  } else {
    pbc_shifts_.push_back({0.0, 0.0, 0.0});
  }
}

void GenMassTable::accumulate_mass_and_drift(core::ConstMatrixView R,
                                             double* mass_ne_x_9,
                                             double* drift_ne_x_3) const noexcept {
  if (!active()) return;
  const std::size_t ne = sys_.num_electrons();
  assert(R.size() == ne * 3);
  const core::ConstMatrixView R_ne_x_3(R.data(), ne, 3);

  for (std::size_t ie = 0; ie < ne; ++ie) {
    const double* re = R_ne_x_3.row_ptr(ie);
    double* Mi = mass_ne_x_9 + 9 * ie;
    double* bi = drift_ne_x_3 + 3 * ie;

    for (const auto& entry : entries_) {
      const auto& ac = sys_.atoms[entry.atom_idx].coords;
      const double rc2 = entry.r_cut_mass * entry.r_cut_mass;
      double dx0 = re[0] - ac[0];
      double dy0 = re[1] - ac[1];
      double dz0 = re[2] - ac[2];
      if (pbc_enabled_) {
        const double d_in[3] = {dx0, dy0, dz0};
        const auto dw = reduce_to_centered_cell(d_in, A_lll_.data(), inv_A_lll_.data());
        dx0 = dw[0];
        dy0 = dw[1];
        dz0 = dw[2];
      }

      for (const auto& sh : pbc_shifts_) {
        const double dx = dx0 + sh[0];
        const double dy = dy0 + sh[1];
        const double dz = dz0 + sh[2];
        const double s = dx * dx + dy * dy + dz * dz;
        if (entry.r_cut_mass > 0.0 && s >= rc2) continue;

        double a_tot = 0.0;
        double g_tot = 0.0;
        double beta_tot = 0.0;

        for (const auto& eg : entry.exp_groups) {
          const double e = std::exp(-eg.alpha * s);
          if (!eg.a_coeffs.empty()) {
            double pa = 0.0, pap = 0.0;
            horner_val_and_deriv(s, eg.a_coeffs, pa, pap);
            a_tot += pa * e;
            const double a_deriv = (pap - eg.alpha * pa) * e;
            beta_tot -= 2.0 * a_deriv;
          }
          if (!eg.g_coeffs.empty()) {
            double pg = 0.0, pgp = 0.0;
            horner_val_and_deriv(s, eg.g_coeffs, pg, pgp);
            const double g_e = pg * e;
            const double g_deriv = (pgp - eg.alpha * pg) * e;
            g_tot += g_e;
            beta_tot -= (4.0 * g_e + 2.0 * s * g_deriv);
          }
        }

        // M_i += a_tot * I_3 + g_tot * d * d^T
        Mi[0] += a_tot + g_tot * dx * dx;
        Mi[1] += g_tot * dx * dy;
        Mi[2] += g_tot * dx * dz;
        Mi[3] += g_tot * dy * dx;
        Mi[4] += a_tot + g_tot * dy * dy;
        Mi[5] += g_tot * dy * dz;
        Mi[6] += g_tot * dz * dx;
        Mi[7] += g_tot * dz * dy;
        Mi[8] += a_tot + g_tot * dz * dz;

        // b_i = -div(M_i) += beta_tot * d
        bi[0] += beta_tot * dx;
        bi[1] += beta_tot * dy;
        bi[2] += beta_tot * dz;
      }
    }
  }
}

// =============================================================================
// GenErfLocalTable
// =============================================================================

GenErfLocalTable::GenErfLocalTable(const SystemSpec& sys,
                                   const std::vector<const GenECPElementSpec*>& per_atom_specs,
                                   double local_cutoff_tol)
    : sys_(sys) {
  const std::size_t na = sys_.atoms.size();
  if (per_atom_specs.size() != na) return;
  for (std::size_t ia = 0; ia < na; ++ia) {
    const GenECPElementSpec* sp = per_atom_specs[ia];
    if (!sp || !sp->erf_alpha.has_value()) continue;
    AtomErfEntry ae;
    ae.atom_idx = ia;
    ae.z_eff = sys_.atoms[ia].charge;
    ae.erf_alpha = *sp->erf_alpha;
    ae.local_ecp = sp->local_ecp;
    ae.r_cut = compute_erf_local_cutoff(*sp, local_cutoff_tol);
    r_cut_max_ = std::max(r_cut_max_, ae.r_cut);
    entries_.push_back(std::move(ae));
  }
}

double GenErfLocalTable::eval_sr_single(std::size_t idx, double r, double r2) const noexcept {
  const AtomErfEntry& ae = entries_[idx];
  const double r_safe = std::max(r, 1e-12);
  double v = 0.0;
  for (const auto& t : ae.local_ecp) {
    if (t.coeff == 0.0) continue;
    const double e = std::exp(-t.alpha * r2);
    switch (t.n) {
      case 0: v += t.coeff * e / (r_safe * r_safe); break;
      case 1: v += t.coeff * e / r_safe; break;
      case 2: v += t.coeff * e; break;
      case 3: v += t.coeff * r * e; break;
      default: v += t.coeff * int_pow_pos(r, r2, t.n - 2) * e; break;
    }
  }
  return v;
}

double GenErfLocalTable::eval_obc_single(std::size_t idx, double r, double r2) const noexcept {
  const AtomErfEntry& ae = entries_[idx];
  return -ae.z_eff * erf_over_r_exact(r, r2, ae.erf_alpha) + eval_sr_single(idx, r, r2);
}

double GenErfLocalTable::eval_local_obc(core::ConstMatrixView R) const noexcept {
  if (!active()) return 0.0;
  const std::size_t ne = sys_.num_electrons();
  assert(R.size() == ne * 3);
  const core::ConstMatrixView R_ne_x_3(R.data(), ne, 3);
  double total = 0.0;
  for (std::size_t k = 0; k < entries_.size(); ++k) {
    const auto& ac = sys_.atoms[entries_[k].atom_idx].coords;
    for (std::size_t ie = 0; ie < ne; ++ie) {
      const double* re = R_ne_x_3.row_ptr(ie);
      const double dx = re[0] - ac[0];
      const double dy = re[1] - ac[1];
      const double dz = re[2] - ac[2];
      const double r2 = dx * dx + dy * dy + dz * dz;
      const double r = std::sqrt(r2);
      total += eval_obc_single(k, r, r2);
    }
  }
  return total;
}

CoreLocalEwaldHook GenErfLocalTable::make_ewald_hook() const {
  CoreLocalEwaldHook hk;
  if (!active()) return hk;
  hk.r_cut_max = r_cut_max_;
  for (const auto& ae : entries_) hk.atom_indices.push_back(ae.atom_idx);
  GenErfLocalTable copy_self = *this;
  hk.eval_common = [copy_self](std::size_t k, double r, double r2, double gamma) -> double {
    const auto& ae = copy_self.entries()[k];
    const double v_diff = ae.z_eff * (erf_over_r_exact(r, r2, gamma) -
                                      erf_over_r_exact(r, r2, ae.erf_alpha));
    return v_diff + copy_self.eval_sr_single(k, r, r2);
  };
  hk.eval_local_only = [copy_self](std::size_t k, double r, double r2) -> double {
    const auto& ae = copy_self.entries()[k];
    const double r_safe = std::max(r, 1e-12);
    return ae.z_eff * (std::erfc(ae.erf_alpha * r_safe) / r_safe) +
           copy_self.eval_sr_single(k, r, r2);
  };
  return hk;
}

}  // namespace ferminet::ham
