#include "ferminet/ham/elements.hpp"
#include "ferminet/ham/units.hpp"

#include <cctype>
#include <stdexcept>

namespace ferminet::ham {

namespace {

constexpr Element kElements[kNumElements] = {
    {"X", 0, 0, 0},     {"H", 1, 1, -1},    {"He", 2, 1, -1},   {"Li", 3, 2, -1},
    {"Be", 4, 2, -1},   {"B", 5, 2, -1},    {"C", 6, 2, -1},    {"N", 7, 2, -1},
    {"O", 8, 2, -1},    {"F", 9, 2, -1},    {"Ne", 10, 2, -1},  {"Na", 11, 3, -1},
    {"Mg", 12, 3, -1},  {"Al", 13, 3, -1},  {"Si", 14, 3, -1},  {"P", 15, 3, -1},
    {"S", 16, 3, -1},   {"Cl", 17, 3, -1},  {"Ar", 18, 3, -1},  {"K", 19, 4, -1},
    {"Ca", 20, 4, -1},  {"Sc", 21, 4, 1},   {"Ti", 22, 4, 2},   {"V", 23, 4, 3},
    {"Cr", 24, 4, 6},   {"Mn", 25, 4, 5},   {"Fe", 26, 4, 4},   {"Co", 27, 4, 3},
    {"Ni", 28, 4, 2},   {"Cu", 29, 4, 1},   {"Zn", 30, 4, 0},   {"Ga", 31, 4, -1},
    {"Ge", 32, 4, -1},  {"As", 33, 4, -1},  {"Se", 34, 4, -1},  {"Br", 35, 4, -1},
    {"Kr", 36, 4, -1},  {"Rb", 37, 5, -1},  {"Sr", 38, 5, -1},  {"Y", 39, 5, 1},
    {"Zr", 40, 5, 2},   {"Nb", 41, 5, 5},   {"Mo", 42, 5, 6},   {"Tc", 43, 5, 5},
    {"Ru", 44, 5, 4},   {"Rh", 45, 5, 3},   {"Pd", 46, 5, 0},   {"Ag", 47, 5, 1},
    {"Cd", 48, 5, 0},   {"In", 49, 5, -1},  {"Sn", 50, 5, -1},  {"Sb", 51, 5, -1},
    {"Te", 52, 5, -1},  {"I", 53, 5, -1},   {"Xe", 54, 5, -1},  {"Cs", 55, 6, -1},
    {"Ba", 56, 6, -1},  {"La", 57, 6, -1},  {"Ce", 58, 6, -1},  {"Pr", 59, 6, -1},
    {"Nd", 60, 6, -1},  {"Pm", 61, 6, -1},  {"Sm", 62, 6, -1},  {"Eu", 63, 6, -1},
    {"Gd", 64, 6, -1},  {"Tb", 65, 6, -1},  {"Dy", 66, 6, -1},  {"Ho", 67, 6, -1},
    {"Er", 68, 6, -1},  {"Tm", 69, 6, -1},  {"Yb", 70, 6, -1},  {"Lu", 71, 6, -1},
    {"Hf", 72, 6, -1},  {"Ta", 73, 6, -1},  {"W", 74, 6, -1},   {"Re", 75, 6, -1},
    {"Os", 76, 6, -1},  {"Ir", 77, 6, -1},  {"Pt", 78, 6, -1},  {"Au", 79, 6, -1},
    {"Hg", 80, 6, -1},  {"Tl", 81, 6, -1},  {"Pb", 82, 6, -1},  {"Bi", 83, 6, -1},
    {"Po", 84, 6, -1},  {"At", 85, 6, -1},  {"Rn", 86, 6, -1},  {"Fr", 87, 7, -1},
    {"Ra", 88, 7, -1},  {"Ac", 89, 7, -1},  {"Th", 90, 7, -1},  {"Pa", 91, 7, -1},
    {"U", 92, 7, -1},   {"Np", 93, 7, -1},  {"Pu", 94, 7, -1},  {"Am", 95, 7, -1},
    {"Cm", 96, 7, -1},  {"Bk", 97, 7, -1},  {"Cf", 98, 7, -1},  {"Es", 99, 7, -1},
    {"Fm", 100, 7, -1}, {"Md", 101, 7, -1}, {"No", 102, 7, -1}, {"Lr", 103, 7, -1},
    {"Rf", 104, 7, -1}, {"Db", 105, 7, -1}, {"Sg", 106, 7, -1}, {"Bh", 107, 7, -1},
    {"Hs", 108, 7, -1}, {"Mt", 109, 7, -1}, {"Ds", 110, 7, -1}, {"Rg", 111, 7, -1},
    {"Cn", 112, 7, -1}, {"Nh", 113, 7, -1}, {"Fl", 114, 7, -1}, {"Mc", 115, 7, -1},
    {"Lv", 116, 7, -1}, {"Ts", 117, 7, -1}, {"Og", 118, 7, -1},
};

}  // namespace

std::string canonical_element_symbol(const std::string& raw_symbol) {
  std::string letters;
  letters.reserve(raw_symbol.size());
  for (unsigned char ch : raw_symbol) {
    if (std::isalpha(ch)) {
      letters.push_back(static_cast<char>(ch));
    } else if (!letters.empty()) {
      break;
    }
  }
  if (letters.empty()) {
    return raw_symbol;
  }
  letters[0] = static_cast<char>(std::toupper(static_cast<unsigned char>(letters[0])));
  for (std::size_t i = 1; i < letters.size(); ++i) {
    letters[i] = static_cast<char>(std::tolower(static_cast<unsigned char>(letters[i])));
  }
  return letters;
}

Atom make_atom(const std::string& symbol,
               double x,
               double y,
               double z,
               bool in_angstrom,
               int core_electrons) {
  const Element& el = element_by_symbol(symbol);
  const double scale = in_angstrom ? kBohrPerAngstrom : 1.0;
  Atom a;
  a.symbol = symbol;
  a.atomic_number = el.atomic_number;
  a.core_electrons = core_electrons;
  a.charge = static_cast<double>(el.atomic_number - core_electrons);
  a.coords = {x * scale, y * scale, z * scale};
  return a;
}

int Element::group() const noexcept {
  if (atomic_number == 0 || period <= 0) {
    return 0;
  }
  const bool is_lanthanide = (atomic_number >= 58 && atomic_number <= 71);
  const bool is_actinide = (atomic_number >= 90 && atomic_number <= 103);
  if (is_lanthanide || is_actinide) {
    return -1;
  }
  if (atomic_number == 2) {  // He
    return 18;
  }
  constexpr int kPeriodStarts[7] = {1, 3, 11, 19, 37, 55, 87};
  int g = atomic_number - kPeriodStarts[period - 1] + 1;
  if (period < 4 && g > 2) {
    g += 10;
  }
  if (period >= 6 && g > 3) {
    g -= 14;
  }
  return g;
}

int Element::spin_config() const {
  if (spin_override >= 0) {
    return spin_override;
  }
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
      throw std::logic_error("Spin configuration for transition/f-block element not set: " +
                             std::string(symbol));
  }
}

const Element* periodic_table() noexcept {
  return kElements;
}

const Element& element_by_atomic_number(int z) {
  if (z < 0 || z >= static_cast<int>(kNumElements)) {
    throw std::out_of_range("Atomic number out of range [0, 118]: " + std::to_string(z));
  }
  return kElements[z];
}

const Element& element_by_symbol(const std::string& symbol) {
  const std::string canon = canonical_element_symbol(symbol);
  for (std::size_t i = 0; i < kNumElements; ++i) {
    if (canon == kElements[i].symbol) {
      return kElements[i];
    }
  }
  throw std::invalid_argument("Unknown chemical element symbol: " + symbol);
}

std::vector<Element> elements_by_period(int period) {
  std::vector<Element> out;
  for (std::size_t i = 0; i < kNumElements; ++i) {
    if (kElements[i].period == period) {
      out.push_back(kElements[i]);
    }
  }
  return out;
}

}  // namespace ferminet::ham
