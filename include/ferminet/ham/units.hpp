#pragma once

#include <string>

#include "ferminet/system.hpp"

namespace ferminet::ham {

/// 1 Bohr in Angstroms (NIST CODATA matching ferminet/utils/units.py).
inline constexpr double kAngstromPerBohr = 0.52917721067;
inline constexpr double kBohrPerAngstrom = 1.0 / kAngstromPerBohr;

/// 1 Hartree in kcal/mol (matching ferminet/utils/units.py).
inline constexpr double kKcalPerHartree = 627.509474;
inline constexpr double kHartreePerKcal = 1.0 / kKcalPerHartree;

constexpr double bohr2angstrom(double x_bohr) noexcept {
  return x_bohr * kAngstromPerBohr;
}

constexpr double angstrom2bohr(double x_angstrom) noexcept {
  return x_angstrom * kBohrPerAngstrom;
}

constexpr double hartree2kcal(double e_hartree) noexcept {
  return e_hartree * kKcalPerHartree;
}

constexpr double kcal2hartree(double e_kcal) noexcept {
  return e_kcal * kHartreePerKcal;
}

/// Strip trailing site digits/indices from an atom label (e.g. "Fe1" -> "Fe", "cl_2" -> "Cl").
std::string canonical_element_symbol(const std::string& raw_symbol);

/// Construct a `ferminet::Atom` in Bohr (converting from Angstrom if `in_angstrom == true`).
Atom make_atom(const std::string& symbol,
               double x,
               double y,
               double z,
               bool in_angstrom = false,
               int core_electrons = 0);

}  // namespace ferminet::ham
