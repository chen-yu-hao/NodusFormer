#pragma once

#include <cstddef>
#include <vector>
#include <string>

namespace ferminet::ham {

/// Chemical element metadata matching `ferminet/utils/elements.py` (`Z = 0 .. 118`).
struct Element {
  const char* symbol = "X";
  int atomic_number = 0;
  int period = 0;
  int spin_override = -1;  ///< `>= 0` if ground-state unpaired electron count is explicitly set

  /// Periodic table group (`1..18`, or `-1` for lanthanides `58..71` and actinides `90..103`).
  int group() const noexcept;

  /// Number of unpaired electrons `N_alpha - N_beta` in neutral ground-state atom (Hund's rule).
  /// Throws `std::logic_error` for heavy d/f-block elements without explicit spin override,
  /// matching `ferminet.utils.elements.Element.spin_config`.
  int spin_config() const;

  int nalpha() const { return (atomic_number + spin_config()) / 2; }
  int nbeta() const { return (atomic_number - spin_config()) / 2; }
};

inline constexpr std::size_t kNumElements = 119;  // Z = 0 ('X') .. 118 ('Og')

/// Full table `Z = 0 .. 118` (`periodic_table()[Z]`).
const Element* periodic_table() noexcept;

/// Lookup element by atomic number `Z` (`0 <= Z <= 118`). Throws `std::out_of_range` otherwise.
const Element& element_by_atomic_number(int z);

/// Lookup element by symbol (accepts site labels like `"Fe1"` via `canonical_element_symbol`).
/// Throws `std::invalid_argument` if unknown.
const Element& element_by_symbol(const std::string& symbol);

/// Return all elements belonging to `period` (`0 .. 7`).
std::vector<Element> elements_by_period(int period);

}  // namespace ferminet::ham
