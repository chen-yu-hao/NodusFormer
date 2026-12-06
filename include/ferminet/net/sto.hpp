#pragma once

#include <cstddef>
#include <string_view>
#include <utility>
#include <vector>

namespace ferminet::net {

/// Single Slater-Type Orbital (STO) parameter pair `(zeta, c)` reverse-fit from STO-6G
/// matching `ferminet/sto.py` (`STO_6G_COEFFS`) to full IEEE-754 float64 precision.
struct StoShellCoeff {
  const char* shell;  ///< Subshell label (`"1s"`, `"2s"`, `"2p"`, `"3s"`, `"3p"`, `"4s"`, `"4p"`)
  double zeta;        ///< Orbital exponent `zeta`
  double coeff;       ///< Normalization / contraction coefficient `c`
};

struct StoElementEntry {
  const char* symbol;
  int atomic_number;
  const StoShellCoeff* shells;
  std::size_t num_shells;
};

namespace detail {

inline constexpr StoShellCoeff kStoH[] = {
    {"1s", 1.2396569932253754, 0.7786482598438814},
};
inline constexpr StoShellCoeff kStoHe[] = {
    {"1s", 1.6895399166477436, 1.2389169650053704},
};
inline constexpr StoShellCoeff kStoLi[] = {
    {"1s", 2.689237663677221, 2.487921264218123},
    {"2s", 0.7999592565921534, 0.18646529682488083},
    {"2p", 1.2131148771860853, 0.2626425031316319},
};
inline constexpr StoShellCoeff kStoBe[] = {
    {"1s", 3.6790735046348035, 3.9812194646017587},
    {"2s", 1.1499342729534248, 0.4619650556409617},
    {"2p", 1.737594734756709, 0.9201071798798099},
};
inline constexpr StoShellCoeff kStoB[] = {
    {"1s", 4.67868616774112, 5.70938862708008},
    {"2s", 1.4999288235962795, 0.8976437475218287},
    {"2p", 2.2716468438938575, 2.3554214877163155},
};
inline constexpr StoShellCoeff kStoC[] = {
    {"1s", 5.668891371758942, 7.615256589029782},
    {"2s", 1.719877299055101, 1.2637414721616658},
    {"2p", 2.603224975467389, 3.791736047605733},
};
inline constexpr StoShellCoeff kStoN[] = {
    {"1s", 6.668046567851146, 9.714119765863773},
    {"2s", 1.9498640428999283, 1.7295555428587879},
    {"2p", 2.953104555611183, 5.903584171692387},
};
inline constexpr StoShellCoeff kStoO[] = {
    {"1s", 7.658312143014643, 11.957311431836787},
    {"2s", 2.2498858861805417, 2.4735485371920998},
    {"2p", 3.382554479984454, 9.404304291880152},
};
inline constexpr StoShellCoeff kStoF[] = {
    {"1s", 8.647725610389443, 14.3478532498991},
    {"2s", 2.5498686974182796, 3.3822880320590616},
    {"2p", 3.8381983263962307, 14.689479350772942},
};
inline constexpr StoShellCoeff kStoNe[] = {
    {"1s", 9.638169483462994, 16.882135191702933},
    {"2s", 2.879839514936209, 4.5849782106230474},
    {"2p", 4.313575648976462, 21.89010672369113},
};
// Preserves exact `ferminet/sto.py` values (where Na and Mg share entries).
inline constexpr StoShellCoeff kStoNa[] = {
    {"1s", 10.606505744603167, 19.48727485747987},
    {"2s", 3.4797896476024155, 7.358433661799946},
    {"3s", 1.7497617130189205, 0.8428386648793419},
    {"2p", 5.214100079417301, 42.5456609714464},
    {"3p", 2.304293894314714, 1.5934349371819814},
};
inline constexpr StoShellCoeff kStoMg[] = {
    {"1s", 10.606505744603167, 19.48727485747987},
    {"2s", 3.4797896476024155, 7.358433661799946},
    {"3s", 1.7497617130189205, 0.8428386648793419},
    {"2p", 5.214100079417301, 42.5456609714464},
    {"3p", 2.304293894314714, 1.5934349371819814},
};
inline constexpr StoShellCoeff kStoAl[] = {
    {"1s", 12.557246008517494, 25.106698511179705},
    {"2s", 4.359619258385573, 12.927028645707773},
    {"3s", 1.6997831803065009, 0.7615604776424957},
    {"2p", 6.554000435218195, 94.73883433477683},
    {"3p", 2.2351712617093247, 1.3827832310783092},
};
inline constexpr StoShellCoeff kStoSi[] = {
    {"1s", 13.528008654654725, 28.074801445575115},
    {"2s", 4.8295674907671104, 16.69869883644322},
    {"3s", 1.7497617129910332, 0.8428386647959631},
    {"2p", 7.211841900405304, 131.56735728268595},
    {"3p", 2.304293894345575, 1.5934349373181378},
};
inline constexpr StoShellCoeff kStoP[] = {
    {"1s", 14.49840434649223, 31.149470127449554},
    {"2s", 5.3092768063608204, 21.157258029235972},
    {"3s", 1.8997434641776487, 1.1239662327153015},
    {"2p", 7.868086018599397, 177.5301649474899},
    {"3p", 2.504478963796671, 2.3183467992744076},
};
inline constexpr StoShellCoeff kStoS[] = {
    {"1s", 15.468177117665267, 34.325592817926776},
    {"2s", 5.788995339687754, 26.26240044766998},
    {"3s", 2.0497271436527353, 1.4664153516476472},
    {"2p", 8.713206244747633, 257.8924790569185},
    {"3p", 2.69317030051437, 3.1966886670849703},
};
inline constexpr StoShellCoeff kStoCl[] = {
    {"1s", 16.42714984359141, 37.564449406190995},
    {"2s", 6.258720160253116, 31.915499495709224},
    {"3s", 2.0997377724242736, 1.5955272516248895},
    {"2p", 9.379020216891835, 331.94837422065166},
    {"3p", 2.7582728076424314, 3.550609030735584},
};
inline constexpr StoShellCoeff kStoAr[] = {
    {"1s", 17.39539980503338, 40.93071746434361},
    {"2s", 6.7395274109023875, 38.411458472102076},
    {"3s", 2.329717983859512, 2.295580734042915},
    {"2p", 10.084117748829376, 424.5775400483707},
    {"3p", 3.060265563420203, 5.664664351842427},
};
inline constexpr StoShellCoeff kStoK[] = {
    {"1s", 18.603597538983905, 45.2640252413769},
    {"2s", 7.259222119835751, 46.24588987232522},
    {"3s", 2.7496572800200547, 4.100159535853956},
    {"4s", 1.4301411982280272, 0.1591563672673338},
    {"2p", 10.773926382192002, 534.0140415145601},
    {"3p", 3.62088857101528, 12.145661267587803},
    {"4p", 1.7834260775485395, 0.19104940003516785},
};
inline constexpr StoShellCoeff kStoCa[] = {
    {"1s", 19.5709944613605, 48.83583953845113},
    {"2s", 7.738732968586929, 54.260484887280676},
    {"3s", 3.0096391625807035, 5.625243917454751},
    {"4s", 1.3601380588639749, 0.12698321714720479},
    {"2p", 11.44277220950772, 656.1541713931504},
    {"3p", 3.951008639686456, 17.85199403770938},
    {"4p", 1.6981898284489827, 0.14655638210969082},
};

}  // namespace detail

inline constexpr StoElementEntry STO_6G_COEFFS[20] = {
    {"H",  1,  detail::kStoH,  sizeof(detail::kStoH)  / sizeof(StoShellCoeff)},
    {"He", 2,  detail::kStoHe, sizeof(detail::kStoHe) / sizeof(StoShellCoeff)},
    {"Li", 3,  detail::kStoLi, sizeof(detail::kStoLi) / sizeof(StoShellCoeff)},
    {"Be", 4,  detail::kStoBe, sizeof(detail::kStoBe) / sizeof(StoShellCoeff)},
    {"B",  5,  detail::kStoB,  sizeof(detail::kStoB)  / sizeof(StoShellCoeff)},
    {"C",  6,  detail::kStoC,  sizeof(detail::kStoC)  / sizeof(StoShellCoeff)},
    {"N",  7,  detail::kStoN,  sizeof(detail::kStoN)  / sizeof(StoShellCoeff)},
    {"O",  8,  detail::kStoO,  sizeof(detail::kStoO)  / sizeof(StoShellCoeff)},
    {"F",  9,  detail::kStoF,  sizeof(detail::kStoF)  / sizeof(StoShellCoeff)},
    {"Ne", 10, detail::kStoNe, sizeof(detail::kStoNe) / sizeof(StoShellCoeff)},
    {"Na", 11, detail::kStoNa, sizeof(detail::kStoNa) / sizeof(StoShellCoeff)},
    {"Mg", 12, detail::kStoMg, sizeof(detail::kStoMg) / sizeof(StoShellCoeff)},
    {"Al", 13, detail::kStoAl, sizeof(detail::kStoAl) / sizeof(StoShellCoeff)},
    {"Si", 14, detail::kStoSi, sizeof(detail::kStoSi) / sizeof(StoShellCoeff)},
    {"P",  15, detail::kStoP,  sizeof(detail::kStoP)  / sizeof(StoShellCoeff)},
    {"S",  16, detail::kStoS,  sizeof(detail::kStoS)  / sizeof(StoShellCoeff)},
    {"Cl", 17, detail::kStoCl, sizeof(detail::kStoCl) / sizeof(StoShellCoeff)},
    {"Ar", 18, detail::kStoAr, sizeof(detail::kStoAr) / sizeof(StoShellCoeff)},
    {"K",  19, detail::kStoK,  sizeof(detail::kStoK)  / sizeof(StoShellCoeff)},
    {"Ca", 20, detail::kStoCa, sizeof(detail::kStoCa) / sizeof(StoShellCoeff)},
};

/// Lookup `STO_6G_COEFFS` entry by element symbol (`"H"` .. `"Ca"`), or `nullptr` if absent.
inline constexpr const StoElementEntry* find_sto_6g(std::string_view symbol) noexcept {
  for (const auto& entry : STO_6G_COEFFS) {
    if (symbol == entry.symbol) {
      return &entry;
    }
  }
  return nullptr;
}

/// Lookup `(zeta, c)` for `(symbol, shell)`, returning `{0.0, 0.0}` if not found.
inline constexpr std::pair<double, double> lookup_sto_6g_shell(std::string_view symbol,
                                                               std::string_view shell) noexcept {
  const StoElementEntry* elem = find_sto_6g(symbol);
  if (elem == nullptr) return {0.0, 0.0};
  for (std::size_t i = 0; i < elem->num_shells; ++i) {
    if (shell == elem->shells[i].shell) {
      return {elem->shells[i].zeta, elem->shells[i].coeff};
    }
  }
  return {0.0, 0.0};
}

}  // namespace ferminet::net
