#include "ferminet/ham/relativistic.hpp"
#include "ferminet/ham/elements.hpp"
#include "ferminet/ham/pseudo_hamiltonian.hpp"

#include <algorithm>
#include <cassert>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <sstream>
#include <stdexcept>

namespace ferminet::ham {

namespace {

constexpr double kPi = 3.141592653589793238462643383279502884;
constexpr double kInvSqrtPi = 0.564189583547756286948079451560772586;
constexpr double kThomasFermiLength = 0.88534;
constexpr double kMoliereA[3] = {0.35, 0.55, 0.10};
constexpr double kMoliereB[3] = {0.3, 1.2, 6.0};

struct RawYukawaEntry {
  double a[3];
  double alpha[3];
};

// Strictly positive 3-Yukawa neutral-atom HelFEM spherical LDA screening parameters for Z = 1..92
// (`ferminet/zora_scaled.py::_ATOMIC_YUKAWA_TABLE`).
constexpr RawYukawaEntry kAtomicYukawaTable[93] = {
    {{1.0, 0.0, 0.0}, {1.0, 1.0, 1.0}},                                 // 0 (unused)
    {{0.923031, 0.069000, 0.007969}, {0.343701, 2.003079, 2.003905}},   // 1 H
    {{0.078383, 0.469505, 0.452112}, {0.566590, 0.566592, 2.258903}},   // 2 He
    {{0.374983, 0.042946, 0.582071}, {0.195688, 2.168248, 2.168258}},   // 3 Li
    {{0.442053, 0.345043, 0.212904}, {0.324879, 2.502640, 2.502649}},   // 4 Be
    {{0.227362, 0.467792, 0.304846}, {0.275253, 1.023457, 3.994941}},   // 5 B
    {{0.217905, 0.609817, 0.172278}, {0.339027, 1.384139, 6.278045}},   // 6 C
    {{0.193833, 0.677015, 0.129152}, {0.391506, 1.611870, 7.717364}},   // 7 N
    {{0.179535, 0.727832, 0.092633}, {0.448370, 1.872077, 9.373744}},   // 8 O
    {{0.170285, 0.775889, 0.053826}, {0.507612, 2.163394, 13.719936}},  // 9 F
    {{0.160706, 0.812947, 0.026347}, {0.563846, 2.440280, 27.951665}},  // 10 Ne
    {{0.106477, 0.796438, 0.097085}, {0.191465, 2.204314, 9.699000}},   // 11 Na
    {{0.155762, 0.713064, 0.131174}, {0.288656, 2.346049, 7.993277}},   // 12 Mg
    {{0.100822, 0.247325, 0.651853}, {0.223568, 0.929550, 3.612438}},   // 13 Al
    {{0.121569, 0.311861, 0.566570}, {0.288591, 1.134236, 4.173425}},   // 14 Si
    {{0.129718, 0.389909, 0.480373}, {0.342912, 1.323511, 4.895331}},   // 15 P
    {{0.126698, 0.462053, 0.411249}, {0.385382, 1.456400, 5.733888}},   // 16 S
    {{0.117712, 0.517140, 0.365148}, {0.419820, 1.543774, 6.529046}},   // 17 Cl
    {{0.109245, 0.559613, 0.331142}, {0.453622, 1.627799, 7.240683}},   // 18 Ar
    {{0.066864, 0.581618, 0.351518}, {0.171145, 1.502223, 7.112950}},   // 19 K
    {{0.101029, 0.585028, 0.313943}, {0.246128, 1.672385, 7.976159}},   // 20 Ca
    {{0.100513, 0.593811, 0.305676}, {0.267228, 1.724253, 8.175729}},   // 21 Sc
    {{0.097506, 0.609690, 0.292804}, {0.283225, 1.796359, 8.456329}},   // 22 Ti
    {{0.090300, 0.632703, 0.276997}, {0.289667, 1.878967, 8.806600}},   // 23 V
    {{0.082985, 0.656963, 0.260052}, {0.293705, 1.969969, 9.219595}},   // 24 Cr
    {{0.076903, 0.679966, 0.243131}, {0.298331, 2.066398, 9.688290}},   // 25 Mn
    {{0.071704, 0.701249, 0.227047}, {0.303312, 2.164869, 10.194991}},  // 26 Fe
    {{0.067136, 0.720401, 0.212463}, {0.308422, 2.262878, 10.710705}},  // 27 Co
    {{0.063069, 0.737154, 0.199777}, {0.313587, 2.358925, 11.202722}},  // 28 Ni
    {{0.061338, 0.749016, 0.189646}, {0.322251, 2.454008, 11.625523}},  // 29 Cu
    {{0.070693, 0.742086, 0.187221}, {0.357574, 2.547140, 11.712552}},  // 30 Zn
    {{0.043401, 0.252146, 0.704453}, {0.229902, 1.339160, 4.186805}},   // 31 Ga
    {{0.080062, 0.635755, 0.284183}, {0.350169, 2.415069, 8.327659}},   // 32 Ge
    {{0.087616, 0.580238, 0.332146}, {0.394216, 2.342510, 7.569749}},   // 33 As
    {{0.088834, 0.508024, 0.403142}, {0.427440, 2.174826, 6.762883}},   // 34 Se
    {{0.086581, 0.470474, 0.442945}, {0.454928, 2.046558, 6.536368}},   // 35 Br
    {{0.083404, 0.465929, 0.450667}, {0.480965, 1.991052, 6.666845}},   // 36 Kr
    {{0.035501, 0.350939, 0.613560}, {0.166518, 1.370196, 5.373168}},   // 37 Rb
    {{0.058111, 0.392495, 0.549394}, {0.240473, 1.594327, 6.018914}},   // 38 Sr
    {{0.061570, 0.402680, 0.535750}, {0.265608, 1.614973, 6.279108}},   // 39 Y
    {{0.062197, 0.420791, 0.517012}, {0.285777, 1.650240, 6.598333}},   // 40 Zr
    {{0.057496, 0.440536, 0.501968}, {0.290683, 1.670133, 6.877711}},   // 41 Nb
    {{0.048715, 0.463488, 0.487797}, {0.283333, 1.687849, 7.137071}},   // 42 Mo
    {{0.042064, 0.485249, 0.472687}, {0.282067, 1.721869, 7.400967}},   // 43 Tc
    {{0.038773, 0.510140, 0.451087}, {0.299368, 1.788220, 7.767444}},   // 44 Ru
    {{0.038955, 0.535236, 0.425809}, {0.324788, 1.876624, 8.226207}},   // 45 Rh
    {{0.038881, 0.557314, 0.403805}, {0.346385, 1.959529, 8.652747}},   // 46 Pd
    {{0.037877, 0.560271, 0.401852}, {0.302020, 1.981014, 8.703744}},   // 47 Ag
    {{0.045323, 0.569269, 0.385408}, {0.332213, 2.065090, 9.067425}},   // 48 Cd
    {{0.044718, 0.540896, 0.414386}, {0.288228, 2.000065, 8.448992}},   // 49 In
    {{0.056462, 0.552923, 0.390615}, {0.339123, 2.108831, 8.993731}},   // 50 Sn
    {{0.065717, 0.552135, 0.382148}, {0.384700, 2.165892, 9.238165}},   // 51 Sb
    {{0.072524, 0.546273, 0.381203}, {0.424565, 2.188889, 9.336296}},   // 52 Te
    {{0.076872, 0.538425, 0.384703}, {0.459044, 2.186050, 9.352401}},   // 53 I
    {{0.078896, 0.530703, 0.390401}, {0.488629, 2.165410, 9.332222}},   // 54 Xe
    {{0.026123, 0.349586, 0.624291}, {0.161462, 1.347458, 5.830988}},   // 55 Cs
    {{0.048482, 0.418755, 0.532763}, {0.245385, 1.658460, 6.929156}},   // 56 Ba
    {{0.050657, 0.445033, 0.504310}, {0.260046, 1.756368, 7.364939}},   // 57 La
    {{0.049678, 0.465652, 0.484670}, {0.262342, 1.836461, 7.672782}},   // 58 Ce
    {{0.048660, 0.481510, 0.469830}, {0.265136, 1.901500, 7.928131}},   // 59 Pr
    {{0.046435, 0.491417, 0.462148}, {0.263630, 1.946760, 8.059831}},   // 60 Nd
    {{0.044555, 0.500455, 0.454990}, {0.262739, 1.992561, 8.187217}},   // 61 Pm
    {{0.042919, 0.508398, 0.448683}, {0.262244, 2.037654, 8.303312}},   // 62 Sm
    {{0.041483, 0.515171, 0.443346}, {0.262064, 2.081511, 8.404723}},   // 63 Eu
    {{0.040189, 0.520672, 0.439139}, {0.262062, 2.123511, 8.487288}},   // 64 Gd
    {{0.039023, 0.524918, 0.436059}, {0.262229, 2.163559, 8.550267}},   // 65 Tb
    {{0.037953, 0.527885, 0.434162}, {0.262493, 2.201387, 8.592181}},   // 66 Dy
    {{0.036973, 0.529599, 0.433428}, {0.262859, 2.236966, 8.613363}},   // 67 Ho
    {{0.036061, 0.530053, 0.433886}, {0.263282, 2.270138, 8.613778}},   // 68 Er
    {{0.035219, 0.529286, 0.435495}, {0.263789, 2.300950, 8.595025}},   // 69 Tm
    {{0.039879, 0.538137, 0.421984}, {0.287388, 2.387333, 8.889780}},   // 70 Yb
    {{0.044042, 0.527262, 0.428696}, {0.314608, 2.400067, 8.838363}},   // 71 Lu
    {{0.046341, 0.513304, 0.440355}, {0.338320, 2.384377, 8.720544}},   // 72 Hf
    {{0.046772, 0.497385, 0.455843}, {0.354006, 2.344679, 8.556609}},   // 73 Ta
    {{0.041393, 0.480223, 0.478384}, {0.350715, 2.255570, 8.303468}},   // 74 W
    {{0.036907, 0.472181, 0.490912}, {0.353997, 2.199549, 8.212812}},   // 75 Re
    {{0.034963, 0.475762, 0.489275}, {0.376670, 2.196776, 8.334714}},   // 76 Os
    {{0.034104, 0.479708, 0.486188}, {0.393042, 2.204669, 8.470239}},   // 77 Ir
    {{0.033163, 0.485001, 0.481836}, {0.408218, 2.218152, 8.618409}},   // 78 Pt
    {{0.030290, 0.475643, 0.494067}, {0.351971, 2.172894, 8.492543}},   // 79 Au
    {{0.033711, 0.476928, 0.489361}, {0.365296, 2.203440, 8.634686}},   // 80 Hg
    {{0.033153, 0.456078, 0.510769}, {0.318536, 2.138106, 8.341804}},   // 81 Tl
    {{0.040002, 0.460516, 0.499482}, {0.355922, 2.199896, 8.584103}},   // 82 Pb
    {{0.046213, 0.458100, 0.495687}, {0.394814, 2.233992, 8.708281}},   // 83 Bi
    {{0.051460, 0.451976, 0.496564}, {0.431089, 2.245817, 8.761687}},   // 84 Po
    {{0.055542, 0.443926, 0.500532}, {0.463783, 2.238715, 8.771606}},   // 85 At
    {{0.058326, 0.435257, 0.506417}, {0.492602, 2.215939, 8.756902}},   // 86 Rn
    {{0.018315, 0.281828, 0.699857}, {0.167045, 1.379685, 6.299713}},   // 87 Fr
    {{0.036688, 0.347048, 0.616264}, {0.261453, 1.733579, 7.295005}},   // 88 Ra
    {{0.039057, 0.366922, 0.594021}, {0.279401, 1.808935, 7.637829}},   // 89 Ac
    {{0.036115, 0.377643, 0.586242}, {0.271733, 1.826633, 7.770591}},   // 90 Th
    {{0.031712, 0.381518, 0.586770}, {0.258098, 1.813697, 7.777773}},   // 91 Pa
    {{0.028170, 0.386771, 0.585059}, {0.246396, 1.815004, 7.809271}},   // 92 U
};

std::string lower_trim_rel(const std::string& s) {
  std::string out;
  for (unsigned char c : s) {
    if (!std::isspace(c))
      out.push_back(static_cast<char>(std::tolower(c)));
  }
  return out;
}

using cdouble = std::complex<double>;

struct ComplexSlogdetResult {
  cdouble phase_unit{0.0, 0.0};  ///< `exp(i * arg(det A))`, or `0` if singular
  double phase = 0.0;
  double logabs = -std::numeric_limits<double>::infinity();
  bool singular = false;
};

/// Self-contained complex partial-pivoting LU `slogdet` + optional Gauss-Jordan `A^{-1}` (`N >= 1`).
ComplexSlogdetResult complex_slogdet_and_inv(std::size_t n,
                                             const cdouble* A_in,
                                             cdouble* A_inv_out,
                                             core::Arena& arena) {
  ComplexSlogdetResult res{};
  if (n == 0) {
    res.phase_unit = {1.0, 0.0};
    res.phase = 0.0;
    res.logabs = 0.0;
    return res;
  }
  if (n == 1) {
    const cdouble v = A_in[0];
    const double av = std::abs(v);
    if (!(av > 0.0) || !std::isfinite(av)) {
      res.singular = true;
      if (A_inv_out != nullptr)
        A_inv_out[0] = {0.0, 0.0};
      return res;
    }
    res.phase = std::arg(v);
    res.phase_unit = v / av;
    res.logabs = std::log(av);
    if (A_inv_out != nullptr)
      A_inv_out[0] = cdouble(1.0, 0.0) / v;
    return res;
  }

  core::ArenaScope scope(arena);
  cdouble* lu = arena.alloc<cdouble>(n * n);
  std::memcpy(lu, A_in, n * n * sizeof(cdouble));
  std::size_t* piv = arena.alloc<std::size_t>(n);
  for (std::size_t i = 0; i < n; ++i)
    piv[i] = i;

  int sign_perm = 1;
  for (std::size_t k = 0; k < n; ++k) {
    std::size_t best_r = k;
    double best_abs = -1.0;
    for (std::size_t r = k; r < n; ++r) {
      const double a = std::abs(lu[r * n + k]);
      if (a > best_abs) {
        best_abs = a;
        best_r = r;
      }
    }
    if (!(best_abs > 1e-300) || !std::isfinite(best_abs)) {
      res.singular = true;
      if (A_inv_out != nullptr) {
        for (std::size_t m = 0; m < n * n; ++m)
          A_inv_out[m] = {0.0, 0.0};
      }
      return res;
    }
    if (best_r != k) {
      std::swap(piv[k], piv[best_r]);
      for (std::size_t c = 0; c < n; ++c) {
        std::swap(lu[k * n + c], lu[best_r * n + c]);
      }
      sign_perm = -sign_perm;
    }
    const cdouble inv_piv = cdouble(1.0, 0.0) / lu[k * n + k];
    for (std::size_t r = k + 1; r < n; ++r) {
      const cdouble mult = lu[r * n + k] * inv_piv;
      lu[r * n + k] = mult;
      for (std::size_t c = k + 1; c < n; ++c) {
        lu[r * n + c] -= mult * lu[k * n + c];
      }
    }
  }

  cdouble unit_prod(static_cast<double>(sign_perm), 0.0);
  double logabs = 0.0;
  for (std::size_t k = 0; k < n; ++k) {
    const cdouble diag = lu[k * n + k];
    const double ad = std::abs(diag);
    logabs += std::log(ad);
    unit_prod *= (diag / ad);
  }
  const double un = std::abs(unit_prod);
  if (un > 0.0)
    unit_prod /= un;
  res.phase_unit = unit_prod;
  res.phase = std::arg(unit_prod);
  res.logabs = logabs;

  if (A_inv_out != nullptr) {
    for (std::size_t m = 0; m < n * n; ++m)
      A_inv_out[m] = {0.0, 0.0};
    for (std::size_t i = 0; i < n; ++i) {
      A_inv_out[i * n + piv[i]] = {1.0, 0.0};
    }
    // Forward substitution L * Y = P * I:
    for (std::size_t i = 1; i < n; ++i) {
      for (std::size_t k = 0; k < i; ++k) {
        const cdouble l_ik = lu[i * n + k];
        if (l_ik == cdouble(0.0, 0.0))
          continue;
        for (std::size_t col = 0; col < n; ++col) {
          A_inv_out[i * n + col] -= l_ik * A_inv_out[k * n + col];
        }
      }
    }
    // Backward substitution U * X = Y:
    for (std::size_t ii = n; ii > 0; --ii) {
      const std::size_t i = ii - 1;
      const cdouble inv_u = cdouble(1.0, 0.0) / lu[i * n + i];
      for (std::size_t k = i + 1; k < n; ++k) {
        const cdouble u_ik = lu[i * n + k];
        if (u_ik == cdouble(0.0, 0.0))
          continue;
        for (std::size_t col = 0; col < n; ++col) {
          A_inv_out[i * n + col] -= u_ik * A_inv_out[k * n + col];
        }
      }
      for (std::size_t col = 0; col < n; ++col) {
        A_inv_out[i * n + col] *= inv_u;
      }
    }
  }
  return res;
}

inline void cross_real_complex(const double a[3], const cdouble b[3], cdouble out[3]) noexcept {
  out[0] = a[1] * b[2] - a[2] * b[1];
  out[1] = a[2] * b[0] - a[0] * b[2];
  out[2] = a[0] * b[1] - a[1] * b[0];
}

inline void cross_complex_complex(const cdouble a[3], const cdouble b[3], cdouble out[3]) noexcept {
  out[0] = a[1] * b[2] - a[2] * b[1];
  out[1] = a[2] * b[0] - a[0] * b[2];
  out[2] = a[0] * b[1] - a[1] * b[0];
}

/// Safe multi-determinant log-sum-exp + normalized determinant weights `alpha_k` + `inv_A_k`
/// matching `relativistic.py::_safe_det_weights_and_inv`.
PsiVal compute_spinor_det_weights_and_inv(std::size_t k_det,
                                          std::size_t n_el,
                                          const cdouble* A_all,
                                          cdouble* alpha_k_out,
                                          cdouble* inv_A_all_out,
                                          core::Arena& arena) {
  core::ArenaScope scope(arena);
  ComplexSlogdetResult* sd = arena.alloc<ComplexSlogdetResult>(k_det);
  double max_la = -std::numeric_limits<double>::infinity();
  for (std::size_t k = 0; k < k_det; ++k) {
    sd[k] = complex_slogdet_and_inv(n_el, A_all + k * n_el * n_el,
                                    (inv_A_all_out != nullptr) ? (inv_A_all_out + k * n_el * n_el) : nullptr, arena);
    if (!sd[k].singular && std::isfinite(sd[k].logabs) && sd[k].logabs > max_la) {
      max_la = sd[k].logabs;
    }
  }
  if (!std::isfinite(max_la)) {
    for (std::size_t k = 0; k < k_det; ++k)
      alpha_k_out[k] = {0.0, 0.0};
    return PsiVal{0.0, -std::numeric_limits<double>::infinity(), true};
  }

  cdouble sum_scaled{0.0, 0.0};
  cdouble* raw_w = arena.alloc<cdouble>(k_det);
  for (std::size_t k = 0; k < k_det; ++k) {
    if (sd[k].singular || !std::isfinite(sd[k].logabs) || (sd[k].logabs < max_la - 250.0)) {
      raw_w[k] = {0.0, 0.0};
      if (inv_A_all_out != nullptr && sd[k].singular) {
        // Regularize singular inverse by `1e-12 * I` just like `relativistic.py:1013`
        core::ArenaScope sub(arena);
        cdouble* a_reg = arena.alloc<cdouble>(n_el * n_el);
        std::memcpy(a_reg, A_all + k * n_el * n_el, n_el * n_el * sizeof(cdouble));
        for (std::size_t d = 0; d < n_el; ++d)
          a_reg[d * n_el + d] += cdouble(1e-12, 0.0);
        complex_slogdet_and_inv(n_el, a_reg, inv_A_all_out + k * n_el * n_el, arena);
      }
    } else {
      raw_w[k] = sd[k].phase_unit * std::exp(sd[k].logabs - max_la);
      sum_scaled += raw_w[k];
    }
  }
  const double abs_sum = std::abs(sum_scaled);
  if (!(abs_sum > 0.0) || !std::isfinite(abs_sum)) {
    for (std::size_t k = 0; k < k_det; ++k)
      alpha_k_out[k] = {0.0, 0.0};
    return PsiVal{0.0, -std::numeric_limits<double>::infinity(), true};
  }
  const cdouble inv_sum = cdouble(1.0, 0.0) / sum_scaled;
  for (std::size_t k = 0; k < k_det; ++k) {
    alpha_k_out[k] = raw_w[k] * inv_sum;
  }
  return PsiVal{std::arg(sum_scaled), max_la + std::log(abs_sum), true};
}

}  // namespace

// =============================================================================
// Enum Parsers
// =============================================================================

RelativisticHamiltonianKind parse_relativistic_hamiltonian(const std::string& name) {
  const std::string k = lower_trim_rel(name);
  if (k.empty() || k == "none" || k == "nonrelativistic") {
    return RelativisticHamiltonianKind::kNone;
  }
  if (k == "zora" || k == "scalar_zora") {
    return RelativisticHamiltonianKind::kZora;
  }
  if (k == "zora_so" || k == "zora-so" || k == "zora_soc" || k == "zorasoc") {
    return RelativisticHamiltonianKind::kZoraSo;
  }
  if (k == "so_ecp" || k == "so-ecp" || k == "soecp") {
    return RelativisticHamiltonianKind::kSoEcp;
  }
  throw std::invalid_argument("Unknown relativistic Hamiltonian: '" + name + "'");
}

const char* relativistic_hamiltonian_name(RelativisticHamiltonianKind k) noexcept {
  switch (k) {
    case RelativisticHamiltonianKind::kNone:
      return "none";
    case RelativisticHamiltonianKind::kZora:
      return "zora";
    case RelativisticHamiltonianKind::kZoraSo:
      return "zora_so";
    case RelativisticHamiltonianKind::kSoEcp:
      return "so_ecp";
  }
  return "none";
}

ZoraPotentialKind parse_zora_potential(const std::string& name) {
  const std::string k = lower_trim_rel(name);
  if (k.empty() || k == "nuclear" || k == "coulomb" || k == "bare") {
    return ZoraPotentialKind::kNuclear;
  }
  if (k == "screened" || k == "moliere" || k == "thomas_fermi") {
    return ZoraPotentialKind::kScreened;
  }
  if (k == "atomic" || k == "mapa" || k == "atomic_mapa") {
    return ZoraPotentialKind::kAtomicMapa;
  }
  if (k == "atomic_sapa" || k == "sapa") {
    return ZoraPotentialKind::kAtomicSapa;
  }
  throw std::invalid_argument("Unknown ZORA potential: '" + name + "'");
}

const char* zora_potential_name(ZoraPotentialKind k) noexcept {
  switch (k) {
    case ZoraPotentialKind::kNuclear:
      return "nuclear";
    case ZoraPotentialKind::kScreened:
      return "screened";
    case ZoraPotentialKind::kAtomicMapa:
      return "atomic";
    case ZoraPotentialKind::kAtomicSapa:
      return "atomic_sapa";
  }
  return "nuclear";
}

SoScreeningKind parse_so_screening(const std::string& name) {
  const std::string k = lower_trim_rel(name);
  if (k.empty() || k == "none")
    return SoScreeningKind::kNone;
  if (k == "boettger" || k == "snso")
    return SoScreeningKind::kBoettger;
  throw std::invalid_argument("Unknown spin-orbit screening mode: '" + name + "'");
}

const char* so_screening_name(SoScreeningKind k) noexcept {
  switch (k) {
    case SoScreeningKind::kNone:
      return "none";
    case SoScreeningKind::kBoettger:
      return "boettger";
  }
  return "none";
}

// =============================================================================
// 1. Exact 1e Analytic Dirac & ZORA Energies & Yukawa Lookup
// =============================================================================

double exact_dirac_1e_energy(double z, int n, int kappa_dirac, double speed_of_light) {
  if (!(z > 0.0 && z < speed_of_light)) {
    throw std::invalid_argument("exact_dirac_1e_energy: requires 0 < Z < c");
  }
  const int k = std::abs(kappa_dirac);
  const int n_r = n - k;
  if (k == 0 || n_r < 0) {
    throw std::invalid_argument("exact_dirac_1e_energy: invalid quantum numbers (n, kappa)");
  }
  const double zc = z / speed_of_light;
  const double gamma = std::sqrt(static_cast<double>(k * k) - zc * zc);
  const double u = z / (speed_of_light * (static_cast<double>(n_r) + gamma));
  const double denom = std::sqrt(1.0 + u * u);
  return -(speed_of_light * speed_of_light) * (u * u) / (denom * (1.0 + denom));
}

double exact_zora_1e_energy(double z, int n, int kappa_dirac, double speed_of_light) {
  const double e_dirac = exact_dirac_1e_energy(z, n, kappa_dirac, speed_of_light);
  return e_dirac / (1.0 + e_dirac / (2.0 * speed_of_light * speed_of_light));
}

AtomicYukawaAtomParams lookup_atomic_yukawa_params(double charge) noexcept {
  AtomicYukawaAtomParams out;
  out.charge = charge;
  const int z_int = static_cast<int>(std::llround(charge));
  if (std::abs(charge - static_cast<double>(z_int)) < 1e-6 && z_int >= 1 && z_int <= 92) {
    const auto& row = kAtomicYukawaTable[z_int];
    out.amps = {row.a[0], row.a[1], row.a[2]};
    out.alphas = {row.alpha[0], row.alpha[1], row.alpha[2]};
  } else {
    const double z_safe = std::max(charge, 1.0);
    const double length = kThomasFermiLength * std::pow(z_safe, -1.0 / 3.0);
    out.amps = {kMoliereA[0], kMoliereA[1], kMoliereA[2]};
    out.alphas = {kMoliereB[0] / length, kMoliereB[1] / length, kMoliereB[2] / length};
  }
  return out;
}

// =============================================================================
// 2. ZoraEvaluator & Scaled ZORA
// =============================================================================

ZoraEvaluator::ZoraEvaluator(const SystemSpec& sys, const ZoraOptions& opts) : active_(true), sys_(sys), opts_(opts) {
  if (!(opts_.speed_of_light > 0.0)) {
    throw std::invalid_argument("ZoraEvaluator: speed_of_light must be positive");
  }
  if (opts_.mapa_smooth_p < 1.0) {
    throw std::invalid_argument("ZoraEvaluator: mapa_smooth_p must be >= 1.0");
  }
  if (opts_.marginalize_spins && opts_.marginal_spin_max_electrons > kMaxMarginalSpinElectrons) {
    throw std::invalid_argument("ZoraEvaluator: marginal_spin_max_electrons exceeds kMaxMarginalSpinElectrons (20)");
  }
  yukawa_.resize(sys_.atoms.size());
  for (std::size_t a = 0; a < sys_.atoms.size(); ++a) {
    yukawa_[a] = lookup_atomic_yukawa_params(sys_.atoms[a].charge);
  }
}

namespace {

inline void eval_per_atom_zora_v_dv(const SystemSpec& sys,
                                    const std::vector<AtomicYukawaAtomParams>& yukawa,
                                    ZoraPotentialKind pot,
                                    double mapa_p,
                                    const double re[3],
                                    double* v_a_out,
                                    double* dv_a_out,
                                    double* dx_a_out,
                                    double* r_a_out) noexcept {
  const std::size_t na = sys.atoms.size();
  for (std::size_t a = 0; a < na; ++a) {
    const double dx = re[0] - sys.atoms[a].coords[0];
    const double dy = re[1] - sys.atoms[a].coords[1];
    const double dz = re[2] - sys.atoms[a].coords[2];
    const double r = std::max(std::sqrt(dx * dx + dy * dy + dz * dz), 1e-30);
    dx_a_out[3 * a + 0] = dx;
    dx_a_out[3 * a + 1] = dy;
    dx_a_out[3 * a + 2] = dz;
    r_a_out[a] = r;

    const double z = sys.atoms[a].charge;
    if (pot == ZoraPotentialKind::kNuclear) {
      v_a_out[a] = -z / r;
      dv_a_out[a] = z / (r * r);
    } else if (pot == ZoraPotentialKind::kScreened) {
      const double z_safe = std::max(z, 1.0);
      const double b_len = kThomasFermiLength * std::pow(z_safe, -1.0 / 3.0);
      double phi = 0.0;
      double dphi = 0.0;
      for (int k = 0; k < 3; ++k) {
        const double alpha = kMoliereB[k] / b_len;
        const double e = std::exp(-alpha * r);
        phi += kMoliereA[k] * e;
        dphi -= kMoliereA[k] * alpha * e;
      }
      v_a_out[a] = -z * phi / r;
      dv_a_out[a] = z * phi / (r * r) - z * dphi / r;
    } else {
      const auto& yp = yukawa[a];
      double phi = 0.0;
      double dphi = 0.0;
      for (int k = 0; k < 3; ++k) {
        const double e = std::exp(-yp.alphas[k] * r);
        phi += yp.amps[k] * e;
        dphi -= yp.amps[k] * yp.alphas[k] * e;
      }
      v_a_out[a] = -z * phi / r;
      dv_a_out[a] = z * phi / (r * r) - z * dphi / r;
    }
  }

  if (pot == ZoraPotentialKind::kAtomicMapa && na > 1 && mapa_p > 1.0) {
    double u_max = 0.0;
    for (std::size_t a = 0; a < na; ++a) {
      const double u = std::max(-v_a_out[a], 0.0);
      if (u > u_max)
        u_max = u;
    }
    if (u_max > 0.0) {
      double s_pow = 0.0;
      for (std::size_t a = 0; a < na; ++a) {
        const double sc = std::max(-v_a_out[a], 0.0) / u_max;
        s_pow += std::pow(sc, mapa_p);
      }
      const double denom = std::pow(s_pow, 1.0 - 1.0 / mapa_p);
      for (std::size_t a = 0; a < na; ++a) {
        const double sc = std::max(-v_a_out[a], 0.0) / u_max;
        const double w = (denom > 0.0) ? (std::pow(sc, mapa_p - 1.0) / denom) : 0.0;
        v_a_out[a] *= w;
        dv_a_out[a] *= w;
      }
    } else {
      for (std::size_t a = 0; a < na; ++a) {
        v_a_out[a] = 0.0;
        dv_a_out[a] = 0.0;
      }
    }
  }
}

}  // namespace

void ZoraEvaluator::eval_model_potential_and_grad(core::ConstMatrixView R_ne3,
                                                  double* v_ne_out,
                                                  double* grad_v_3ne_out) const {
  const std::size_t ne = sys_.num_electrons();
  const std::size_t na = sys_.atoms.size();
  const core::ConstMatrixView R3(R_ne3.data(), ne, 3);

  std::vector<double> v_a(na), dv_a(na), dx_a(3 * na), r_a(na);
  for (std::size_t i = 0; i < ne; ++i) {
    eval_per_atom_zora_v_dv(sys_, yukawa_, opts_.potential, opts_.mapa_smooth_p, R3.row_ptr(i), v_a.data(), dv_a.data(),
                            dx_a.data(), r_a.data());
    double v_sum = 0.0;
    double gx = 0.0, gy = 0.0, gz = 0.0;
    for (std::size_t a = 0; a < na; ++a) {
      v_sum += v_a[a];
      const double fac = dv_a[a] / r_a[a];
      gx += fac * dx_a[3 * a + 0];
      gy += fac * dx_a[3 * a + 1];
      gz += fac * dx_a[3 * a + 2];
    }
    if (v_ne_out != nullptr)
      v_ne_out[i] = v_sum;
    if (grad_v_3ne_out != nullptr) {
      grad_v_3ne_out[3 * i + 0] = gx;
      grad_v_3ne_out[3 * i + 1] = gy;
      grad_v_3ne_out[3 * i + 2] = gz;
    }
  }
}

void ZoraEvaluator::eval_k_and_grad(core::ConstMatrixView R_ne3, double* k_ne_out, double* grad_k_3ne_out) const {
  const std::size_t ne = sys_.num_electrons();
  const double c2 = opts_.speed_of_light * opts_.speed_of_light;
  const double two_c2 = 2.0 * c2;
  std::vector<double> v_ne(ne), gv(3 * ne);
  eval_model_potential_and_grad(R_ne3, v_ne.data(), gv.data());

  for (std::size_t i = 0; i < ne; ++i) {
    const double k_i = c2 / (two_c2 - v_ne[i]);
    if (k_ne_out != nullptr)
      k_ne_out[i] = k_i;
    if (grad_k_3ne_out != nullptr) {
      const double k2_over_c2 = (k_i * k_i) / c2;
      grad_k_3ne_out[3 * i + 0] = k2_over_c2 * gv[3 * i + 0];
      grad_k_3ne_out[3 * i + 1] = k2_over_c2 * gv[3 * i + 1];
      grad_k_3ne_out[3 * i + 2] = k2_over_c2 * gv[3 * i + 2];
    }
  }
}

void ZoraEvaluator::eval_metric_chol_and_u(core::ConstMatrixView R_ne3,
                                           double* metric_chol_LT_out,
                                           double* u_vec_out) const {
  const std::size_t ne = sys_.num_electrons();
  std::vector<double> k_ne(ne), gk(3 * ne);
  eval_k_and_grad(R_ne3, k_ne.data(), gk.data());
  for (std::size_t i = 0; i < ne; ++i) {
    const double sq = std::sqrt(std::max(k_ne[i], 1e-300));
    if (metric_chol_LT_out != nullptr) {
      double* L = metric_chol_LT_out + 9 * i;
      std::memset(L, 0, 9 * sizeof(double));
      L[0] = sq;
      L[4] = sq;
      L[8] = sq;
    }
    if (u_vec_out != nullptr) {
      u_vec_out[3 * i + 0] = -gk[3 * i + 0] / sq;
      u_vec_out[3 * i + 1] = -gk[3 * i + 1] / sq;
      u_vec_out[3 * i + 2] = -gk[3 * i + 2] / sq;
    }
  }
}

void ZoraEvaluator::eval_spin_orbit_field(core::ConstMatrixView R_ne3, double* w_3ne_out) const {
  if (w_3ne_out == nullptr)
    return;
  const std::size_t ne = sys_.num_electrons();
  const std::size_t na = sys_.atoms.size();
  if (opts_.so_screening == SoScreeningKind::kNone) {
    eval_k_and_grad(R_ne3, nullptr, w_3ne_out);
    return;
  }

  const double c2 = opts_.speed_of_light * opts_.speed_of_light;
  const double two_c2 = 2.0 * c2;
  const core::ConstMatrixView R3(R_ne3.data(), ne, 3);
  std::vector<double> v_a(na), dv_a(na), dx_a(3 * na), r_a(na);

  for (std::size_t i = 0; i < ne; ++i) {
    eval_per_atom_zora_v_dv(sys_, yukawa_, opts_.potential, opts_.mapa_smooth_p, R3.row_ptr(i), v_a.data(), dv_a.data(),
                            dx_a.data(), r_a.data());
    double v_sum = 0.0;
    double gx = 0.0, gy = 0.0, gz = 0.0;
    for (std::size_t a = 0; a < na; ++a) {
      v_sum += v_a[a];
      const double z_a = sys_.atoms[a].charge;
      double lam = 1.0;
      if (z_a > 2.0) {
        const double q_p = std::min(2.34, 0.8 * z_a);
        const double r0 = 0.20 / std::max(z_a, 1.0);
        const double u = r_a[a] / r0;
        lam = 1.0 - (q_p / z_a) * (1.0 - std::exp(-u * u));
      }
      const double fac = lam * dv_a[a] / r_a[a];
      gx += fac * dx_a[3 * a + 0];
      gy += fac * dx_a[3 * a + 1];
      gz += fac * dx_a[3 * a + 2];
    }
    const double k_i = c2 / (two_c2 - v_sum);
    const double k2_over_c2 = (k_i * k_i) / c2;
    w_3ne_out[3 * i + 0] = k2_over_c2 * gx;
    w_3ne_out[3 * i + 1] = k2_over_c2 * gy;
    w_3ne_out[3 * i + 2] = k2_over_c2 * gz;
  }
}

double ZoraEvaluator::eval_scaled_zora_d_ibp(core::ConstMatrixView R_ne3,
                                             const double* grad_log_abs_3ne,
                                             const double* grad_phase_3ne) const {
  if (grad_log_abs_3ne == nullptr)
    return 0.0;
  const std::size_t ne = sys_.num_electrons();
  const double c2 = opts_.speed_of_light * opts_.speed_of_light;
  std::vector<double> k_ne(ne);
  eval_k_and_grad(R_ne3, k_ne.data(), nullptr);

  double d_ibp = 0.0;
  for (std::size_t i = 0; i < ne; ++i) {
    // c^2 / (2 c^2 - V)^2 = K_i^2 / c^2
    const double w_i = (k_ne[i] * k_ne[i]) / c2;
    double g2 = 0.0;
    for (int d = 0; d < 3; ++d) {
      const double gr = grad_log_abs_3ne[3 * i + d];
      const double gi = (grad_phase_3ne != nullptr) ? grad_phase_3ne[3 * i + d] : 0.0;
      g2 += gr * gr + gi * gi;
    }
    d_ibp += w_i * g2;
  }
  return d_ibp;
}

double ZoraEvaluator::eval_scaled_zora_d_op(const Wavefunction& wf,
                                            core::ConstMatrixView R_ne3,
                                            core::Arena& arena,
                                            const double* spins_override) const {
  const std::size_t ne = sys_.num_electrons();
  const std::size_t D = 3 * ne;
  const double c = opts_.speed_of_light;
  const double c2 = c * c;

  // \hat{D} = -sum_i div(M_{D, i} grad_i) with M_{D, i} = (K_i^2 / c^2) * I_3:
  //   L_{D, i} = (K_i / c) * I_3,  b_{D, i} = -nabla_i(K_i^2 / c^2) = -(2 K_i / c^2) nabla_i K_i,
  //   u_{D, i} = L_{D, i}^{-1} b_{D, i} = -(2 / c) nabla_i K_i  (completely free of 0/0 as r -> 0!).
  core::ArenaScope scope(arena);
  double* k_ne = arena.alloc<double>(ne);
  double* gk = arena.alloc<double>(D);
  eval_k_and_grad(R_ne3, k_ne, gk);

  double* chol_D = arena.alloc_zero<double>(9 * ne);
  double* u_D = arena.alloc<double>(D);
  for (std::size_t i = 0; i < ne; ++i) {
    const double l_d = std::max(k_ne[i] / c, 1e-300);
    chol_D[9 * i + 0] = l_d;
    chol_D[9 * i + 4] = l_d;
    chol_D[9 * i + 8] = l_d;
    u_D[3 * i + 0] = -(2.0 / c) * gk[3 * i + 0];
    u_D[3 * i + 1] = -(2.0 / c) * gk[3 * i + 1];
    u_D[3 * i + 2] = -(2.0 / c) * gk[3 * i + 2];
  }

  double* gt_re = arena.alloc<double>(D);
  double* gt_im = wf.is_complex() ? arena.alloc<double>(D) : nullptr;
  JetEvalResult jres{};
  const auto* swf = dynamic_cast<const SpinorCapableWavefunction*>(&wf);
  if (swf != nullptr && spins_override != nullptr) {
    jres = swf->eval_jet_with_spins(R_ne3, spins_override, gt_re, gt_im, arena, chol_D);
  } else {
    jres = wf.eval_jet(R_ne3, gt_re, gt_im, arena, chol_D);
  }
  (void)c2;
  return compute_metric_kinetic_from_jet(ne, jres, gt_re, gt_im, u_D).real();
}

ScaledZoraSummary scaled_zora_energy_linearized(const double* energy_series,
                                                const double* d_series,
                                                std::size_t n_steps) {
  ScaledZoraSummary out{};
  if (n_steps == 0 || energy_series == nullptr || d_series == nullptr)
    return out;
  double e_sum = 0.0, d_sum = 0.0;
  for (std::size_t t = 0; t < n_steps; ++t) {
    e_sum += energy_series[t];
    d_sum += d_series[t];
  }
  out.mean_energy = e_sum / static_cast<double>(n_steps);
  out.mean_d = d_sum / static_cast<double>(n_steps);
  const double denom = 1.0 + out.mean_d;
  out.scaled_energy = out.mean_energy / denom;
  if (n_steps < 2)
    return out;

  std::vector<double> z_cur(n_steps);
  for (std::size_t t = 0; t < n_steps; ++t) {
    z_cur[t] = ((energy_series[t] - out.mean_energy) - out.scaled_energy * (d_series[t] - out.mean_d)) / denom;
  }

  double max_se = 0.0;
  std::vector<double> cur = std::move(z_cur);
  while (cur.size() >= 4) {
    const std::size_t m = cur.size();
    double mu = 0.0;
    for (double v : cur)
      mu += v;
    mu /= static_cast<double>(m);
    double s2 = 0.0;
    for (double v : cur) {
      const double dv = v - mu;
      s2 += dv * dv;
    }
    s2 /= static_cast<double>(m * (m - 1));
    const double se = std::sqrt(s2);
    if (se > max_se)
      max_se = se;
    const std::size_t m2 = m / 2;
    if (m2 < 4)
      break;
    std::vector<double> next(m2);
    for (std::size_t k = 0; k < m2; ++k) {
      next[k] = 0.5 * (cur[2 * k] + cur[2 * k + 1]);
    }
    cur = std::move(next);
  }
  if (max_se == 0.0 && n_steps >= 2) {
    double s2 = 0.0;
    for (std::size_t t = 0; t < n_steps; ++t) {
      const double zt = ((energy_series[t] - out.mean_energy) - out.scaled_energy * (d_series[t] - out.mean_d)) / denom;
      s2 += zt * zt;
    }
    max_se = std::sqrt(s2 / static_cast<double>(n_steps * (n_steps - 1)));
  }
  out.scaled_standard_error = max_se;
  return out;
}

// =============================================================================
// 3. Relativistic Nuclear Singularity & ZORA-Thomson Cusps
// =============================================================================

double nuclear_singularity_exponent(double charge, double speed_of_light, int angular_momentum) {
  if (angular_momentum < 0) {
    throw std::invalid_argument("nuclear_singularity_exponent: angular_momentum must be >= 0");
  }
  const double zc = charge / speed_of_light;
  if (zc >= 1.0) {
    throw std::invalid_argument("nuclear_singularity_exponent: requires Z < c");
  }
  const double l = static_cast<double>(angular_momentum);
  return std::sqrt(l * (l + 1.0) + 1.0 - zc * zc) - (l + 1.0);
}

NuclearSingularitySpec NuclearSingularitySpec::build(const SystemSpec& sys,
                                                     double speed_of_light,
                                                     double radius,
                                                     int angular_momentum) {
  NuclearSingularitySpec spec;
  spec.enabled = !sys.atoms.empty();
  spec.angular_momentum = angular_momentum;
  spec.speed_of_light = speed_of_light;
  const std::size_t na = sys.atoms.size();
  spec.atom_coords.resize(na);
  spec.exponents.resize(na);
  spec.radii.resize(na);

  const double c2 = speed_of_light * speed_of_light;
  for (std::size_t a = 0; a < na; ++a) {
    spec.atom_coords[a] = sys.atoms[a].coords;
    const double z = sys.atoms[a].charge;
    spec.exponents[a] = nuclear_singularity_exponent(z, speed_of_light, angular_momentum);
    if (radius > 0.0) {
      spec.radii[a] = radius;
    } else if (angular_momentum > 0) {
      spec.radii[a] = std::max(z / c2, 1e-12);
    } else {
      spec.radii[a] = std::max(0.5, 1.0 / std::max(z, 1.0));
    }
  }
  return spec;
}

double NuclearSingularitySpec::eval_log(core::ConstMatrixView R_ne3) const noexcept {
  if (!enabled)
    return 0.0;
  const std::size_t ne = R_ne3.size() / 3;
  const core::ConstMatrixView R3(R_ne3.data(), ne, 3);
  double acc = 0.0;
  for (std::size_t i = 0; i < ne; ++i) {
    const double* ri = R3.row_ptr(i);
    for (std::size_t a = 0; a < atom_coords.size(); ++a) {
      const double s = exponents[a];
      if (s == 0.0)
        continue;
      const double dx = ri[0] - atom_coords[a][0];
      const double dy = ri[1] - atom_coords[a][1];
      const double dz = ri[2] - atom_coords[a][2];
      const double r = std::max(std::sqrt(dx * dx + dy * dy + dz * dz), 1e-300);
      acc += s * (std::log(r) - std::log(r + radii[a]));
    }
  }
  return acc;
}

double NuclearSingularitySpec::eval_jet_accum(core::ConstMatrixView R_ne3,
                                              const double* metric_chol_LT,
                                              double* grad_accum_3ne,
                                              double& lap_accum) const noexcept {
  if (!enabled)
    return 0.0;
  const std::size_t ne = R_ne3.size() / 3;
  const core::ConstMatrixView R3(R_ne3.data(), ne, 3);
  double val = 0.0;
  double lap = 0.0;

  for (std::size_t i = 0; i < ne; ++i) {
    const double* ri = R3.row_ptr(i);
    double gx = 0.0, gy = 0.0, gz = 0.0;
    const double* Li = (metric_chol_LT != nullptr) ? (metric_chol_LT + 9 * i) : nullptr;

    double M_i[9]{1, 0, 0, 0, 1, 0, 0, 0, 1};
    bool is_iso = true;
    double iso_m = 1.0;
    if (Li != nullptr) {
      for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
          M_i[3 * r + c] =
              Li[3 * r + 0] * Li[3 * c + 0] + Li[3 * r + 1] * Li[3 * c + 1] + Li[3 * r + 2] * Li[3 * c + 2];
        }
      }
      iso_m = M_i[0];
      is_iso = (std::abs(M_i[4] - iso_m) <= 1e-15 * std::max(1.0, iso_m)) &&
               (std::abs(M_i[8] - iso_m) <= 1e-15 * std::max(1.0, iso_m)) &&
               (std::abs(M_i[1]) + std::abs(M_i[2]) + std::abs(M_i[5]) <= 1e-15 * std::max(1.0, iso_m));
    }

    for (std::size_t a = 0; a < atom_coords.size(); ++a) {
      const double s = exponents[a];
      if (s == 0.0)
        continue;
      const double rho = radii[a];
      const double dx = ri[0] - atom_coords[a][0];
      const double dy = ri[1] - atom_coords[a][1];
      const double dz = ri[2] - atom_coords[a][2];
      const double r2 = std::max(dx * dx + dy * dy + dz * dz, 1e-300);
      const double r = std::sqrt(r2);
      const double r_plus_rho = r + rho;

      val += s * (std::log(r) - std::log(r_plus_rho));

      // Exact cancellation-free 3D formulas:
      //   nabla f = [s * rho / (r^2 * (r + rho))] * r_vec
      //   Delta f = s * rho^2 / (r^2 * (r + rho)^2)
      const double g_over_r = (s * rho) / (r2 * r_plus_rho);
      gx += g_over_r * dx;
      gy += g_over_r * dy;
      gz += g_over_r * dz;

      if (is_iso) {
        lap += iso_m * (s * rho * rho) / (r2 * r_plus_rho * r_plus_rho);
      } else {
        // General anisotropic 3x3 metric M_i:
        //   f'(r)/r = s * rho / (r^2 * (r + rho))
        //   f''(r) - f'(r)/r = -s * rho * (3*r + 2*rho) / (r^2 * (r + rho)^2)
        const double tr_M = M_i[0] + M_i[4] + M_i[8];
        const double r_M_r = dx * (M_i[0] * dx + M_i[1] * dy + M_i[2] * dz) +
                             dy * (M_i[3] * dx + M_i[4] * dy + M_i[5] * dz) +
                             dz * (M_i[6] * dx + M_i[7] * dy + M_i[8] * dz);
        const double d2_minus_d1 = -(s * rho * (3.0 * r + 2.0 * rho)) / (r2 * r2 * r_plus_rho * r_plus_rho);
        lap += g_over_r * tr_M + d2_minus_d1 * r_M_r;
      }
    }

    if (grad_accum_3ne != nullptr) {
      if (Li == nullptr) {
        grad_accum_3ne[3 * i + 0] += gx;
        grad_accum_3ne[3 * i + 1] += gy;
        grad_accum_3ne[3 * i + 2] += gz;
      } else {
        // `L_i^T * g`:
        grad_accum_3ne[3 * i + 0] += Li[0] * gx + Li[3] * gy + Li[6] * gz;
        grad_accum_3ne[3 * i + 1] += Li[1] * gx + Li[4] * gy + Li[7] * gz;
        grad_accum_3ne[3 * i + 2] += Li[2] * gx + Li[5] * gy + Li[8] * gz;
      }
    }
  }
  lap_accum += lap;
  return val;
}

double NuclearSingularitySpec::eval_single_electron_delta(std::size_t /*elec_idx*/,
                                                          const double* r_new,
                                                          const double* r_old) const noexcept {
  if (!enabled)
    return 0.0;
  double delta = 0.0;
  for (std::size_t a = 0; a < atom_coords.size(); ++a) {
    const double s = exponents[a];
    if (s == 0.0)
      continue;
    const double rho = radii[a];
    const double dx_n = r_new[0] - atom_coords[a][0];
    const double dy_n = r_new[1] - atom_coords[a][1];
    const double dz_n = r_new[2] - atom_coords[a][2];
    const double rn = std::max(std::sqrt(dx_n * dx_n + dy_n * dy_n + dz_n * dz_n), 1e-300);

    const double dx_o = r_old[0] - atom_coords[a][0];
    const double dy_o = r_old[1] - atom_coords[a][1];
    const double dz_o = r_old[2] - atom_coords[a][2];
    const double ro = std::max(std::sqrt(dx_o * dx_o + dy_o * dy_o + dz_o * dz_o), 1e-300);

    delta += s * ((std::log(rn) - std::log(rn + rho)) - (std::log(ro) - std::log(ro + rho)));
  }
  return delta;
}

namespace {
class SingularitySingleElectronState final : public SingleElectronState {
 public:
  std::unique_ptr<SingleElectronState> base_state;
};
}  // namespace

NuclearSingularityWavefunction::NuclearSingularityWavefunction(std::shared_ptr<Wavefunction> base,
                                                               NuclearSingularitySpec spec)
    : base_(std::move(base)),
      spinor_base_(dynamic_cast<SpinorCapableWavefunction*>(base_.get())),
      spec_(std::move(spec)) {
  if (!base_) {
    throw std::invalid_argument("NuclearSingularityWavefunction: null base wavefunction");
  }
}

PsiVal NuclearSingularityWavefunction::eval_log_psi(core::ConstMatrixView R, core::Arena& arena) const {
  PsiVal p = base_->eval_log_psi(R, arena);
  if (std::isfinite(p.log_abs))
    p.log_abs += spec_.eval_log(R);
  return p;
}

JetEvalResult NuclearSingularityWavefunction::eval_jet(core::ConstMatrixView R,
                                                       double* grad_log_abs_out,
                                                       double* grad_phase_out,
                                                       core::Arena& arena,
                                                       const double* metric_chol_LT) const {
  JetEvalResult res = base_->eval_jet(R, grad_log_abs_out, grad_phase_out, arena, metric_chol_LT);
  double lap_s = 0.0;
  const double log_s = spec_.eval_jet_accum(R, metric_chol_LT, grad_log_abs_out, lap_s);
  if (std::isfinite(res.psi.log_abs))
    res.psi.log_abs += log_s;
  res.lap_log_abs += lap_s;
  return res;
}

PsiVal NuclearSingularityWavefunction::eval_param_grad(core::ConstMatrixView R,
                                                       double* dtheta_log_abs_out,
                                                       double* dtheta_phase_out,
                                                       core::Arena& arena,
                                                       KfacBlockAccumulator* kfac_acc) const {
  PsiVal p = base_->eval_param_grad(R, dtheta_log_abs_out, dtheta_phase_out, arena, kfac_acc);
  if (std::isfinite(p.log_abs))
    p.log_abs += spec_.eval_log(R);
  return p;
}

std::unique_ptr<SingleElectronState> NuclearSingularityWavefunction::init_single_electron(core::ConstMatrixView R,
                                                                                          core::Arena& arena) const {
  auto st = std::make_unique<SingularitySingleElectronState>();
  st->base_state = base_->init_single_electron(R, arena);
  if (!st->base_state) {
    throw std::logic_error(
        "NuclearSingularityWavefunction::init_single_electron: base wavefunction returned null SingleElectronState");
  }
  st->positions = st->base_state->positions;
  st->current_psi = st->base_state->current_psi;
  if (std::isfinite(st->current_psi.log_abs))
    st->current_psi.log_abs += spec_.eval_log(R);
  return st;
}

PsiVal NuclearSingularityWavefunction::ratio_single_electron(const SingleElectronState& state,
                                                             std::size_t elec_idx,
                                                             const double* new_pos,
                                                             core::Arena& arena) const {
  const auto* sst = dynamic_cast<const SingularitySingleElectronState*>(&state);
  if (sst == nullptr || !sst->base_state) {
    throw std::invalid_argument("NuclearSingularityWavefunction::ratio_single_electron: invalid SingleElectronState");
  }
  PsiVal r = base_->ratio_single_electron(*sst->base_state, elec_idx, new_pos, arena);
  if (std::isfinite(r.log_abs)) {
    r.log_abs += spec_.eval_single_electron_delta(elec_idx, new_pos, sst->positions.matrix_view().row_ptr(elec_idx));
  }
  return r;
}

void NuclearSingularityWavefunction::accept_single_electron(SingleElectronState& state,
                                                            std::size_t elec_idx,
                                                            const double* new_pos,
                                                            core::Arena& arena) const {
  auto* sst = dynamic_cast<SingularitySingleElectronState*>(&state);
  if (sst == nullptr || !sst->base_state) {
    throw std::invalid_argument("NuclearSingularityWavefunction::accept_single_electron: invalid SingleElectronState");
  }
  base_->accept_single_electron(*sst->base_state, elec_idx, new_pos, arena);
  std::memcpy(sst->positions.matrix_view().row_ptr(elec_idx), new_pos, 3 * sizeof(double));
  sst->current_psi = sst->base_state->current_psi;
  if (std::isfinite(sst->current_psi.log_abs)) {
    sst->current_psi.log_abs += spec_.eval_log(sst->positions.matrix_view());
  }
}

bool NuclearSingularityWavefunction::is_continuous_spin() const noexcept {
  return spinor_base_ ? spinor_base_->is_continuous_spin() : false;
}
bool NuclearSingularityWavefunction::has_spin_free_components() const noexcept {
  return spinor_base_ ? spinor_base_->has_spin_free_components() : false;
}
std::size_t NuclearSingularityWavefunction::effective_determinants() const noexcept {
  return spinor_base_ ? spinor_base_->effective_determinants() : 0;
}
const std::vector<double>& NuclearSingularityWavefunction::current_spins() const noexcept {
  return spinor_base_ ? spinor_base_->current_spins() : empty_spins_;
}
void NuclearSingularityWavefunction::set_current_spins(const double* spins, std::size_t n) {
  if (spinor_base_)
    spinor_base_->set_current_spins(spins, n);
}
PsiVal NuclearSingularityWavefunction::eval_log_psi_with_spins(core::ConstMatrixView R,
                                                               const double* spins,
                                                               core::Arena& arena) const {
  if (!spinor_base_)
    return eval_log_psi(R, arena);
  PsiVal p = spinor_base_->eval_log_psi_with_spins(R, spins, arena);
  if (std::isfinite(p.log_abs))
    p.log_abs += spec_.eval_log(R);
  return p;
}
JetEvalResult NuclearSingularityWavefunction::eval_jet_with_spins(core::ConstMatrixView R,
                                                                  const double* spins,
                                                                  double* grad_log_abs_out,
                                                                  double* grad_phase_out,
                                                                  core::Arena& arena,
                                                                  const double* metric_chol_LT) const {
  if (!spinor_base_)
    return eval_jet(R, grad_log_abs_out, grad_phase_out, arena, metric_chol_LT);
  JetEvalResult res =
      spinor_base_->eval_jet_with_spins(R, spins, grad_log_abs_out, grad_phase_out, arena, metric_chol_LT);
  double lap_s = 0.0;
  const double log_s = spec_.eval_jet_accum(R, metric_chol_LT, grad_log_abs_out, lap_s);
  if (std::isfinite(res.psi.log_abs))
    res.psi.log_abs += log_s;
  res.lap_log_abs += lap_s;
  return res;
}
PsiVal NuclearSingularityWavefunction::eval_param_grad_with_spins(core::ConstMatrixView R,
                                                                  const double* spins,
                                                                  double* dtheta_log_abs_out,
                                                                  double* dtheta_phase_out,
                                                                  core::Arena& arena,
                                                                  KfacBlockAccumulator* kfac_acc) const {
  if (!spinor_base_) {
    return eval_param_grad(R, dtheta_log_abs_out, dtheta_phase_out, arena, kfac_acc);
  }
  PsiVal p = spinor_base_->eval_param_grad_with_spins(R, spins, dtheta_log_abs_out, dtheta_phase_out, arena, kfac_acc);
  if (std::isfinite(p.log_abs))
    p.log_abs += spec_.eval_log(R);
  return p;
}
void NuclearSingularityWavefunction::eval_spinor_components_primal(core::ConstMatrixView R,
                                                                   double* comp_4_k_n_n_out,
                                                                   core::Arena& arena) const {
  if (spinor_base_)
    spinor_base_->eval_spinor_components_primal(R, comp_4_k_n_n_out, arena);
}
void NuclearSingularityWavefunction::eval_spinor_components_jet(core::ConstMatrixView R,
                                                                const double* metric_chol_LT,
                                                                double* comp_4_k_n_n_out,
                                                                double* jac_d_4_k_n_n_out,
                                                                double* lap_4_k_n_n_out,
                                                                core::Arena& arena) const {
  if (spinor_base_) {
    spinor_base_->eval_spinor_components_jet(R, metric_chol_LT, comp_4_k_n_n_out, jac_d_4_k_n_n_out, lap_4_k_n_n_out,
                                             arena);
  }
}
double NuclearSingularityWavefunction::eval_spinor_jastrow(core::ConstMatrixView R,
                                                           const double* spins,
                                                           const double* metric_chol_LT,
                                                           double* grad_j_3n_out,
                                                           double* lap_j_out,
                                                           core::Arena& arena) const {
  return spinor_base_ ? spinor_base_->eval_spinor_jastrow(R, spins, metric_chol_LT, grad_j_3n_out, lap_j_out, arena)
                      : 0.0;
}
void NuclearSingularityWavefunction::eval_spin_flip_jastrow_deltas(core::ConstMatrixView R,
                                                                   const double* spins,
                                                                   double* delta_j_ne_out,
                                                                   double* grad_delta_j_ne_x_3n_out) const {
  if (spinor_base_) {
    spinor_base_->eval_spin_flip_jastrow_deltas(R, spins, delta_j_ne_out, grad_delta_j_ne_x_3n_out);
  }
}
double NuclearSingularityWavefunction::eval_spinor_singularity(core::ConstMatrixView R,
                                                               const double* metric_chol_LT,
                                                               double* grad_s_3n_out,
                                                               double* lap_s_out) const {
  double v = 0.0;
  double lp = 0.0;
  if (grad_s_3n_out != nullptr)
    std::memset(grad_s_3n_out, 0, R.size() * sizeof(double));
  if (spinor_base_) {
    double base_lp = 0.0;
    v += spinor_base_->eval_spinor_singularity(R, metric_chol_LT, grad_s_3n_out, &base_lp);
    lp += base_lp;
  }
  v += spec_.eval_jet_accum(R, metric_chol_LT, grad_s_3n_out, lp);
  if (lap_s_out != nullptr)
    *lap_s_out = lp;
  return v;
}

std::vector<ZoraThomsonAtomParams> compute_zora_thomson_cusp_params(const SystemSpec& sys,
                                                                    double speed_of_light,
                                                                    double singularity_radius,
                                                                    double cusp_scale) {
  std::vector<ZoraThomsonAtomParams> out(sys.atoms.size());
  const double c2 = speed_of_light * speed_of_light;
  for (std::size_t a = 0; a < sys.atoms.size(); ++a) {
    const double z = std::max(sys.atoms[a].charge, 1.0);
    const double s = nuclear_singularity_exponent(z, speed_of_light, 0);
    const double rho = (singularity_radius > 0.0) ? singularity_radius : std::max(0.5, 1.0 / z);
    const double eps = cusp_scale / z;
    const double r_th = z / (2.0 * c2);
    const double gam2 = (z / speed_of_light) * (z / speed_of_light);

    const double e0_s = -0.5 * z * z;
    const double beta1_s = (s * (s + 3.0) / r_th - z * e0_s / c2) / (2.0 * s + 3.0);
    const double t1_s = beta1_s + s / rho;

    const double e0_p = -0.125 * z * z;
    const double e_sc = 2.0 * (r_th * r_th) * e0_p;
    const double q0 = s + 2.0;
    const double lhs1 = (2.0 * s + 3.0) / (s + 1.0);
    const double c1 = (q0 - e_sc / (s + 1.0)) / lhs1;
    const double q1 = (-gam2 * c1 - e_sc) / (s + 1.0);
    const double c2_coeff = 0.25 * (q1 - e_sc * c1 / (s + 2.0));
    const double beta1_p = c1 / r_th;
    const double beta2_p = c2_coeff / (r_th * r_th);

    const double a1 = -s / rho;
    const double a2 = 0.5 * s * (s + 1.0) / (rho * rho);
    const double f2 = -(0.5 * z) / (2.0 * eps);
    const double t1_p = beta1_p - a1;
    const double t2_p = beta2_p - a2 - f2 - a1 * t1_p;
    const double d1_p = std::max(z, -1.5 * t2_p / std::max(t1_p, 1e-12));
    const double b1_p = t1_p + d1_p;
    const double b2_p = t2_p + d1_p * t1_p;
    const double scale_p = z * d1_p / b2_p;
    const double r_sat_p = std::max(4.0, 20.0 / z);

    out[a] = ZoraThomsonAtomParams{z, eps, t1_s, b1_p, b2_p, d1_p, scale_p, r_sat_p};
  }
  return out;
}

// =============================================================================
// 4. ZORA-SOC 1e Energy, `spin_orbit` Observable, Scalar BP & 2e BP-SO
// =============================================================================

namespace {

/// Compute `H_SO Psi / Psi` and Euclidean `g_i = nabla_i ln Psi` in `O(K N^3)` via Sherman-Morrison
/// from unscaled `(comp, d_comp_dx, ds_dx)` (`relativistic.py::_spin_orbit_from_orbital_jac`).
cdouble eval_discrete_so_from_orbital_jac(const SpinorCapableWavefunction& wf,
                                          core::ConstMatrixView R_ne3,
                                          const double* spins,
                                          const double* w_3ne,
                                          const double* comp_4_k_n_n,
                                          const double* d_comp_dx_d_4_k_n_n,
                                          const double* ds_dx_3n,
                                          const cdouble* pre_A,
                                          const cdouble* pre_alpha,
                                          const cdouble* pre_inv_A,
                                          cdouble* g_3n_out,
                                          cdouble* p_flip_n_x_3n_out,
                                          core::Arena& arena) {
  const std::size_t ne = wf.system().num_electrons();
  const std::size_t D = 3 * ne;
  const std::size_t K = wf.effective_determinants();
  const std::size_t knn = K * ne * ne;

  core::ArenaScope scope(arena);
  const double* u_re = comp_4_k_n_n + 0 * knn;
  const double* u_im = comp_4_k_n_n + 1 * knn;
  const double* d_re = comp_4_k_n_n + 2 * knn;
  const double* d_im = comp_4_k_n_n + 3 * knn;

  cdouble* A_all = nullptr;
  cdouble* alpha = nullptr;
  cdouble* inv_A = nullptr;
  if (pre_A != nullptr && pre_alpha != nullptr && pre_inv_A != nullptr) {
    A_all = const_cast<cdouble*>(pre_A);
    alpha = const_cast<cdouble*>(pre_alpha);
    inv_A = const_cast<cdouble*>(pre_inv_A);
  } else {
    A_all = arena.alloc<cdouble>(knn);
    alpha = arena.alloc<cdouble>(K);
    inv_A = arena.alloc<cdouble>(knn);
    for (std::size_t k = 0; k < K; ++k) {
      for (std::size_t i = 0; i < ne; ++i) {
        const double cu = 0.5 * (1.0 + spins[i]);
        const double cd = 0.5 * (1.0 - spins[i]);
        for (std::size_t m = 0; m < ne; ++m) {
          const std::size_t idx = (k * ne + i) * ne + m;
          A_all[idx] = cdouble(cu * u_re[idx] + cd * d_re[idx], cu * u_im[idx] + cd * d_im[idx]);
        }
      }
    }
    compute_spinor_det_weights_and_inv(K, ne, A_all, alpha, inv_A, arena);
  }

  // `A_tilde[k, i, m]` (flipped row `i`) and `Delta[k, i, m] = A_tilde - A`:
  cdouble* A_tilde = arena.alloc<cdouble>(knn);
  cdouble* Delta = arena.alloc<cdouble>(knn);
  for (std::size_t k = 0; k < K; ++k) {
    for (std::size_t i = 0; i < ne; ++i) {
      const double cu_f = 0.5 * (1.0 - spins[i]);
      const double cd_f = 0.5 * (1.0 + spins[i]);
      for (std::size_t m = 0; m < ne; ++m) {
        const std::size_t idx = (k * ne + i) * ne + m;
        A_tilde[idx] = cdouble(cu_f * u_re[idx] + cd_f * d_re[idx], cu_f * u_im[idx] + cd_f * d_im[idx]);
        Delta[idx] = A_tilde[idx] - A_all[idx];
      }
    }
  }

  // `r_{k, i} = sum_m A_tilde[k, i, m] * inv_A[k, m, i]`
  cdouble* r_ki = arena.alloc<cdouble>(K * ne);
  for (std::size_t k = 0; k < K; ++k) {
    for (std::size_t i = 0; i < ne; ++i) {
      cdouble s{0.0, 0.0};
      for (std::size_t m = 0; m < ne; ++m) {
        s += A_tilde[(k * ne + i) * ne + m] * inv_A[(k * ne + m) * ne + i];
      }
      r_ki[k * ne + i] = s;
    }
  }

  // Spin-flip Jastrow deltas `delta_J[f]` and `grad_delta_J[f, D]`:
  double* dj = arena.alloc_zero<double>(ne);
  double* gdj = arena.alloc_zero<double>(ne * D);
  wf.eval_spin_flip_jastrow_deltas(R_ne3, spins, dj, gdj);

  cdouble* g_tot = arena.alloc_zero<cdouble>(D);
  // If `p_flip_n_x_3n_out != nullptr` (needed for 2e BP-SO), compute full `[f, c]` for all `f, c`;
  // otherwise we only need `f == i` (`c = 3*i + d`) for 1e ZORA-SOC!
  if (p_flip_n_x_3n_out != nullptr) {
    for (std::size_t m = 0; m < ne * D; ++m)
      p_flip_n_x_3n_out[m] = {0.0, 0.0};
  }

  cdouble* p_diag_3n = arena.alloc_zero<cdouble>(D);
  cdouble* B_mat = arena.alloc<cdouble>(ne * ne);
  cdouble* dA_mat = arena.alloc<cdouble>(ne * ne);
  cdouble* dDelta_row = arena.alloc<cdouble>(ne);

  for (std::size_t c = 0; c < D; ++c) {
    const std::size_t e_c = c / 3;
    const double* du_re = d_comp_dx_d_4_k_n_n + (c * 4 + 0) * knn;
    const double* du_im = d_comp_dx_d_4_k_n_n + (c * 4 + 1) * knn;
    const double* dd_re = d_comp_dx_d_4_k_n_n + (c * 4 + 2) * knn;
    const double* dd_im = d_comp_dx_d_4_k_n_n + (c * 4 + 3) * knn;

    cdouble g_det_c{0.0, 0.0};
    for (std::size_t k = 0; k < K; ++k) {
      const cdouble ak = alpha[k];
      if (ak == cdouble(0.0, 0.0))
        continue;
      const cdouble* inv_k = inv_A + k * ne * ne;

      for (std::size_t j = 0; j < ne; ++j) {
        const double cu = 0.5 * (1.0 + spins[j]);
        const double cd = 0.5 * (1.0 - spins[j]);
        for (std::size_t n = 0; n < ne; ++n) {
          const std::size_t idx = (k * ne + j) * ne + n;
          dA_mat[j * ne + n] = cdouble(cu * du_re[idx] + cd * dd_re[idx], cu * du_im[idx] + cd * dd_im[idx]);
        }
      }
      // B_mat = inv_k * dA_mat, g_kc = Tr(B_mat)
      cdouble g_kc{0.0, 0.0};
      for (std::size_t m = 0; m < ne; ++m) {
        for (std::size_t n = 0; n < ne; ++n) {
          cdouble acc{0.0, 0.0};
          for (std::size_t j = 0; j < ne; ++j) {
            acc += inv_k[m * ne + j] * dA_mat[j * ne + n];
          }
          B_mat[m * ne + n] = acc;
        }
        g_kc += B_mat[m * ne + m];
      }
      g_det_c += ak * g_kc;

      const std::size_t f_begin = (p_flip_n_x_3n_out != nullptr) ? 0 : e_c;
      const std::size_t f_end = (p_flip_n_x_3n_out != nullptr) ? ne : (e_c + 1);
      for (std::size_t f = f_begin; f < f_end; ++f) {
        const double s_f = spins[f];
        for (std::size_t m = 0; m < ne; ++m) {
          const std::size_t idx = (k * ne + f) * ne + m;
          // Delta = (u - d) * (-s_f) -> dDelta = (-s_f) * (du - dd)
          dDelta_row[m] = -s_f * cdouble(du_re[idx] - dd_re[idx], du_im[idx] - dd_im[idx]);
        }
        cdouble t2{0.0, 0.0};
        cdouble t3{0.0, 0.0};
        for (std::size_t m = 0; m < ne; ++m) {
          t2 += dDelta_row[m] * inv_k[m * ne + f];
          cdouble bw{0.0, 0.0};
          for (std::size_t n = 0; n < ne; ++n) {
            bw += B_mat[m * ne + n] * inv_k[n * ne + f];
          }
          t3 += Delta[(k * ne + f) * ne + m] * bw;
        }
        const cdouble contrib = ak * (r_ki[k * ne + f] * g_kc + t2 - t3);
        if (f == e_c)
          p_diag_3n[c] += contrib;
        if (p_flip_n_x_3n_out != nullptr)
          p_flip_n_x_3n_out[f * D + c] += contrib;
      }
    }
    g_tot[c] = g_det_c + cdouble(ds_dx_3n[c], 0.0);
  }

  for (std::size_t f = 0; f < ne; ++f) {
    cdouble rho_f{0.0, 0.0};
    for (std::size_t k = 0; k < K; ++k)
      rho_f += alpha[k] * r_ki[k * ne + f];
    const double exp_dj = std::exp(dj[f]);
    if (p_flip_n_x_3n_out != nullptr) {
      for (std::size_t c = 0; c < D; ++c) {
        p_flip_n_x_3n_out[f * D + c] =
            exp_dj * (p_flip_n_x_3n_out[f * D + c] + rho_f * cdouble(ds_dx_3n[c] + gdj[f * D + c], 0.0));
      }
    }
    for (int d = 0; d < 3; ++d) {
      const std::size_t c = 3 * f + d;
      p_diag_3n[c] = exp_dj * (p_diag_3n[c] + rho_f * cdouble(ds_dx_3n[c] + gdj[f * D + c], 0.0));
    }
  }

  if (g_3n_out != nullptr) {
    std::memcpy(g_3n_out, g_tot, D * sizeof(cdouble));
  }

  cdouble so_sum{0.0, 0.0};
  for (std::size_t i = 0; i < ne; ++i) {
    cdouble cr_flip[3], cr_diag[3];
    cross_real_complex(w_3ne + 3 * i, p_diag_3n + 3 * i, cr_flip);
    cross_real_complex(w_3ne + 3 * i, g_tot + 3 * i, cr_diag);
    so_sum += (cr_flip[0] - cdouble(0.0, spins[i]) * cr_flip[1]) + spins[i] * cr_diag[2];
  }
  return cdouble(0.0, -1.0) * so_sum;
}

/// Continuous-spin 1-pass `H_SO Psi / Psi` + `g_i` + `psi_s` (`relativistic.py:424-476`).
cdouble eval_continuous_so_from_orbital_jac(const SpinorCapableWavefunction& wf,
                                            const double* spins,
                                            const double* w_3ne,
                                            const double* comp_4_k_n_n,
                                            const double* d_comp_dx_d_4_k_n_n,
                                            const double* ds_dx_3n,
                                            cdouble* g_3n_out,
                                            cdouble* psi_s_ne_out,
                                            core::Arena& arena) {
  const std::size_t ne = wf.system().num_electrons();
  const std::size_t D = 3 * ne;
  const std::size_t K = wf.effective_determinants();
  const std::size_t knn = K * ne * ne;

  core::ArenaScope scope(arena);
  const double* u_re = comp_4_k_n_n + 0 * knn;
  const double* u_im = comp_4_k_n_n + 1 * knn;
  const double* d_re = comp_4_k_n_n + 2 * knn;
  const double* d_im = comp_4_k_n_n + 3 * knn;

  cdouble* A_all = arena.alloc<cdouble>(knn);
  cdouble* dA_ds = arena.alloc<cdouble>(knn);
  for (std::size_t k = 0; k < K; ++k) {
    for (std::size_t i = 0; i < ne; ++i) {
      const cdouble ep = std::polar(1.0, spins[i]);
      const cdouble em = std::polar(1.0, -spins[i]);
      for (std::size_t m = 0; m < ne; ++m) {
        const std::size_t idx = (k * ne + i) * ne + m;
        const cdouble u(u_re[idx], u_im[idx]);
        const cdouble d(d_re[idx], d_im[idx]);
        A_all[idx] = ep * u + em * d;
        dA_ds[idx] = cdouble(0.0, 1.0) * (ep * u - em * d);
      }
    }
  }

  cdouble* alpha = arena.alloc<cdouble>(K);
  cdouble* inv_A = arena.alloc<cdouble>(knn);
  compute_spinor_det_weights_and_inv(K, ne, A_all, alpha, inv_A, arena);

  cdouble* g_ks = arena.alloc_zero<cdouble>(K * ne);
  cdouble* psi_s = arena.alloc_zero<cdouble>(ne);
  for (std::size_t k = 0; k < K; ++k) {
    for (std::size_t i = 0; i < ne; ++i) {
      cdouble s{0.0, 0.0};
      for (std::size_t m = 0; m < ne; ++m) {
        s += dA_ds[(k * ne + i) * ne + m] * inv_A[(k * ne + m) * ne + i];
      }
      g_ks[k * ne + i] = s;
      psi_s[i] += alpha[k] * s;
    }
  }
  if (psi_s_ne_out != nullptr)
    std::memcpy(psi_s_ne_out, psi_s, ne * sizeof(cdouble));

  cdouble* g_tot = arena.alloc_zero<cdouble>(D);
  cdouble* mixed_3n = arena.alloc_zero<cdouble>(D);
  cdouble* dA_mat = arena.alloc<cdouble>(ne * ne);
  cdouble* B_mat = arena.alloc<cdouble>(ne * ne);

  for (std::size_t i = 0; i < ne; ++i) {
    const cdouble ep = std::polar(1.0, spins[i]);
    const cdouble em = std::polar(1.0, -spins[i]);
    for (int d = 0; d < 3; ++d) {
      const std::size_t c = 3 * i + d;
      const double* du_re = d_comp_dx_d_4_k_n_n + (c * 4 + 0) * knn;
      const double* du_im = d_comp_dx_d_4_k_n_n + (c * 4 + 1) * knn;
      const double* dd_re = d_comp_dx_d_4_k_n_n + (c * 4 + 2) * knn;
      const double* dd_im = d_comp_dx_d_4_k_n_n + (c * 4 + 3) * knn;

      cdouble g_det_c{0.0, 0.0};
      cdouble sum_ak_gks_gkc{0.0, 0.0};
      cdouble sum_ak_d2{0.0, 0.0};
      for (std::size_t k = 0; k < K; ++k) {
        const cdouble ak = alpha[k];
        if (ak == cdouble(0.0, 0.0))
          continue;
        const cdouble* inv_k = inv_A + k * ne * ne;
        for (std::size_t j = 0; j < ne; ++j) {
          const cdouble ep_j = std::polar(1.0, spins[j]);
          const cdouble em_j = std::polar(1.0, -spins[j]);
          for (std::size_t n = 0; n < ne; ++n) {
            const std::size_t idx = (k * ne + j) * ne + n;
            const cdouble du(du_re[idx], du_im[idx]);
            const cdouble dd(dd_re[idx], dd_im[idx]);
            dA_mat[j * ne + n] = ep_j * du + em_j * dd;
          }
        }
        cdouble g_kc{0.0, 0.0};
        for (std::size_t m = 0; m < ne; ++m) {
          for (std::size_t n = 0; n < ne; ++n) {
            cdouble acc{0.0, 0.0};
            for (std::size_t j = 0; j < ne; ++j)
              acc += inv_k[m * ne + j] * dA_mat[j * ne + n];
            B_mat[m * ne + n] = acc;
          }
          g_kc += B_mat[m * ne + m];
        }
        g_det_c += ak * g_kc;
        sum_ak_gks_gkc += ak * g_ks[k * ne + i] * g_kc;

        // `d_{s_i} g_{k, c}` = sum_m [ (d_{s_i} dA_{i, m}) inv_k[m, i] - dA_ds[i, m] (B_mat * inv_k)[m, i] ]
        cdouble d2{0.0, 0.0};
        for (std::size_t m = 0; m < ne; ++m) {
          const std::size_t idx = (k * ne + i) * ne + m;
          const cdouble du(du_re[idx], du_im[idx]);
          const cdouble dd(dd_re[idx], dd_im[idx]);
          const cdouble ds_da = cdouble(0.0, 1.0) * (ep * du - em * dd);
          cdouble bw{0.0, 0.0};
          for (std::size_t n = 0; n < ne; ++n)
            bw += B_mat[m * ne + n] * inv_k[n * ne + i];
          d2 += ds_da * inv_k[m * ne + i] - dA_ds[idx] * bw;
        }
        sum_ak_d2 += ak * d2;
      }
      g_tot[c] = g_det_c + cdouble(ds_dx_3n[c], 0.0);
      mixed_3n[c] = sum_ak_gks_gkc - psi_s[i] * g_det_c + sum_ak_d2;
    }
  }
  if (g_3n_out != nullptr)
    std::memcpy(g_3n_out, g_tot, D * sizeof(cdouble));

  cdouble so_sum{0.0, 0.0};
  for (std::size_t i = 0; i < ne; ++i) {
    const cdouble e2p = std::polar(1.0, 2.0 * spins[i]);
    const cdouble e2m = std::polar(1.0, -2.0 * spins[i]);
    cdouble vx[3], vy[3], vz[3];
    for (int d = 0; d < 3; ++d) {
      const cdouble g = g_tot[3 * i + d];
      const cdouble h = mixed_3n[3 * i + d] + psi_s[i] * g;
      const cdouble plus = 0.5 * e2p * (g + cdouble(0.0, 1.0) * h);
      const cdouble minus = 0.5 * e2m * (g - cdouble(0.0, 1.0) * h);
      vx[d] = plus + minus;
      vy[d] = cdouble(0.0, -1.0) * plus + cdouble(0.0, 1.0) * minus;
      vz[d] = cdouble(0.0, -1.0) * h;
    }
    cdouble cx[3], cy[3], cz[3];
    cross_real_complex(w_3ne + 3 * i, vx, cx);
    cross_real_complex(w_3ne + 3 * i, vy, cy);
    cross_real_complex(w_3ne + 3 * i, vz, cz);
    so_sum += cx[0] + cy[1] + cz[2];
  }
  return cdouble(0.0, -1.0) * so_sum;
}

}  // namespace

std::complex<double> eval_zora_so_walker_energy(const SpinorCapableWavefunction& wf,
                                                const ZoraEvaluator& zora,
                                                core::ConstMatrixView R_ne3,
                                                const double* spins_override,
                                                double v_coulomb,
                                                core::Arena& arena,
                                                double* grad_log_abs_out,
                                                double* grad_phase_out,
                                                PsiVal* psi_out) {
  const std::size_t ne = wf.system().num_electrons();
  const std::size_t D = 3 * ne;
  const std::size_t K = wf.effective_determinants();
  const std::size_t knn = K * ne * ne;
  const auto& zopts = zora.options();
  const double* spins = (spins_override != nullptr) ? spins_override : wf.current_spins().data();

  core::ArenaScope scope(arena);
  double* chol_LT = arena.alloc<double>(9 * ne);
  double* u_vec = arena.alloc<double>(D);
  zora.eval_metric_chol_and_u(R_ne3, chol_LT, u_vec);

  double* k_ne = arena.alloc<double>(ne);
  double* gk_3n = arena.alloc<double>(D);
  zora.eval_k_and_grad(R_ne3, k_ne, gk_3n);

  double* w_3n = arena.alloc<double>(D);
  zora.eval_spin_orbit_field(R_ne3, w_3n);

  // Fast 1-pass `SpinorComponents` path (both single-spin and exact `2^N` spin marginalization):
  if (wf.has_spin_free_components()) {
    double* comp = arena.alloc<double>(4 * knn);
    double* jac_y = arena.alloc<double>(D * 4 * knn);
    double* lap_y = arena.alloc<double>(4 * knn);
    wf.eval_spinor_components_jet(R_ne3, chol_LT, comp, jac_y, lap_y, arena);

    // Unscale directional derivatives `d_comp_dx = jac_y / sqrt(K_i)`:
    double* d_comp_dx = arena.alloc<double>(D * 4 * knn);
    for (std::size_t c = 0; c < D; ++c) {
      const double inv_sq = 1.0 / std::sqrt(std::max(k_ne[c / 3], 1e-300));
      const double* src = jac_y + c * 4 * knn;
      double* dst = d_comp_dx + c * 4 * knn;
      for (std::size_t m = 0; m < 4 * knn; ++m)
        dst[m] = src[m] * inv_sq;
    }

    double* gs_y = arena.alloc_zero<double>(D);
    double laps_y = 0.0;
    const double sing_val = wf.eval_spinor_singularity(R_ne3, chol_LT, gs_y, &laps_y);

    auto eval_single_spin_from_comp = [&](const double* s_vec, double& log_prob_out, PsiVal& pval_out,
                                          cdouble* g_euclid_out) -> cdouble {
      core::ArenaScope sub(arena);
      double* gj_y = arena.alloc_zero<double>(D);
      double lapj_y = 0.0;
      const double j_val = wf.eval_spinor_jastrow(R_ne3, s_vec, chol_LT, gj_y, &lapj_y, arena);

      double* ds_dy = arena.alloc<double>(D);
      double* ds_dx = arena.alloc<double>(D);
      double ds_dy_sq = 0.0;
      for (std::size_t c = 0; c < D; ++c) {
        ds_dy[c] = gj_y[c] + gs_y[c];
        ds_dy_sq += ds_dy[c] * ds_dy[c];
        ds_dx[c] = ds_dy[c] / std::sqrt(std::max(k_ne[c / 3], 1e-300));
      }
      const double laps_tot_y = lapj_y + laps_y;

      cdouble* A_all = arena.alloc<cdouble>(knn);
      cdouble* lapA_y = arena.alloc<cdouble>(knn);
      const double* u_re = comp + 0 * knn;
      const double* u_im = comp + 1 * knn;
      const double* d_re = comp + 2 * knn;
      const double* d_im = comp + 3 * knn;
      const double* lu_re = lap_y + 0 * knn;
      const double* lu_im = lap_y + 1 * knn;
      const double* ld_re = lap_y + 2 * knn;
      const double* ld_im = lap_y + 3 * knn;

      for (std::size_t k = 0; k < K; ++k) {
        for (std::size_t i = 0; i < ne; ++i) {
          const cdouble cu = wf.is_continuous_spin() ? std::polar(1.0, s_vec[i]) : cdouble(0.5 * (1.0 + s_vec[i]), 0.0);
          const cdouble cd =
              wf.is_continuous_spin() ? std::polar(1.0, -s_vec[i]) : cdouble(0.5 * (1.0 - s_vec[i]), 0.0);
          for (std::size_t m = 0; m < ne; ++m) {
            const std::size_t idx = (k * ne + i) * ne + m;
            A_all[idx] = cu * cdouble(u_re[idx], u_im[idx]) + cd * cdouble(d_re[idx], d_im[idx]);
            lapA_y[idx] = cu * cdouble(lu_re[idx], lu_im[idx]) + cd * cdouble(ld_re[idx], ld_im[idx]);
          }
        }
      }

      cdouble* alpha = arena.alloc<cdouble>(K);
      cdouble* inv_A = arena.alloc<cdouble>(knn);
      PsiVal det_psi = compute_spinor_det_weights_and_inv(K, ne, A_all, alpha, inv_A, arena);
      pval_out = det_psi;
      if (std::isfinite(pval_out.log_abs))
        pval_out.log_abs += j_val + sing_val;
      log_prob_out = 2.0 * pval_out.log_abs;

      if (!std::isfinite(det_psi.log_abs)) {
        if (g_euclid_out != nullptr) {
          for (std::size_t c = 0; c < D; ++c)
            g_euclid_out[c] = {0.0, 0.0};
        }
        return cdouble(v_coulomb, 0.0);
      }

      cdouble* g_det_y = arena.alloc_zero<cdouble>(D);
      cdouble* g_kc_sq_sum = arena.alloc_zero<cdouble>(K);
      cdouble* tr_b2_k = arena.alloc_zero<cdouble>(K);
      cdouble* dA_mat = arena.alloc<cdouble>(ne * ne);
      cdouble* B_mat = arena.alloc<cdouble>(ne * ne);

      for (std::size_t c = 0; c < D; ++c) {
        const double* du_re = jac_y + (c * 4 + 0) * knn;
        const double* du_im = jac_y + (c * 4 + 1) * knn;
        const double* dd_re = jac_y + (c * 4 + 2) * knn;
        const double* dd_im = jac_y + (c * 4 + 3) * knn;
        for (std::size_t k = 0; k < K; ++k) {
          if (alpha[k] == cdouble(0.0, 0.0))
            continue;
          const cdouble* inv_k = inv_A + k * ne * ne;
          for (std::size_t j = 0; j < ne; ++j) {
            const cdouble cu =
                wf.is_continuous_spin() ? std::polar(1.0, s_vec[j]) : cdouble(0.5 * (1.0 + s_vec[j]), 0.0);
            const cdouble cd =
                wf.is_continuous_spin() ? std::polar(1.0, -s_vec[j]) : cdouble(0.5 * (1.0 - s_vec[j]), 0.0);
            for (std::size_t n = 0; n < ne; ++n) {
              const std::size_t idx = (k * ne + j) * ne + n;
              dA_mat[j * ne + n] = cu * cdouble(du_re[idx], du_im[idx]) + cd * cdouble(dd_re[idx], dd_im[idx]);
            }
          }
          cdouble g_kc{0.0, 0.0};
          for (std::size_t m = 0; m < ne; ++m) {
            for (std::size_t n = 0; n < ne; ++n) {
              cdouble acc{0.0, 0.0};
              for (std::size_t j = 0; j < ne; ++j)
                acc += inv_k[m * ne + j] * dA_mat[j * ne + n];
              B_mat[m * ne + n] = acc;
            }
            g_kc += B_mat[m * ne + m];
          }
          cdouble tb2{0.0, 0.0};
          for (std::size_t m = 0; m < ne; ++m) {
            for (std::size_t n = 0; n < ne; ++n) {
              tb2 += B_mat[m * ne + n] * B_mat[n * ne + m];
            }
          }
          g_det_y[c] += alpha[k] * g_kc;
          g_kc_sq_sum[k] += g_kc * g_kc;
          tr_b2_k[k] += tb2;
        }
      }

      cdouble lap_det{0.0, 0.0};
      for (std::size_t k = 0; k < K; ++k) {
        if (alpha[k] == cdouble(0.0, 0.0))
          continue;
        const cdouble* inv_k = inv_A + k * ne * ne;
        const cdouble* la_k = lapA_y + k * ne * ne;
        cdouble tr_lap{0.0, 0.0};
        for (std::size_t m = 0; m < ne; ++m) {
          for (std::size_t j = 0; j < ne; ++j)
            tr_lap += inv_k[m * ne + j] * la_k[j * ne + m];
        }
        lap_det += alpha[k] * (tr_lap + g_kc_sq_sum[k] - tr_b2_k[k]);
      }

      cdouble g_dot_ds{0.0, 0.0};
      cdouble gk_dot_gx{0.0, 0.0};
      for (std::size_t c = 0; c < D; ++c) {
        g_dot_ds += g_det_y[c] * ds_dy[c];
        const cdouble gx_c = (g_det_y[c] + ds_dy[c]) / std::sqrt(std::max(k_ne[c / 3], 1e-300));
        if (g_euclid_out != nullptr)
          g_euclid_out[c] = gx_c;
        gk_dot_gx += gk_3n[c] * gx_c;
      }
      // Note: coordinates `y` were scaled by `sqrt(K_i)` (not `sqrt(kappa_i) = sqrt(2 K_i)`),
      // so `lap_psi_y = sum_i K_i * (Delta_i ln Psi + (nabla_i ln Psi)^2)` directly!
      const cdouble lap_psi_y = lap_det + 2.0 * g_dot_ds + cdouble(laps_tot_y + ds_dy_sq, 0.0);
      const cdouble t_zora = -lap_psi_y - gk_dot_gx;

      cdouble e_so{0.0, 0.0};
      if (zopts.spin_orbit) {
        if (wf.is_continuous_spin()) {
          e_so = eval_continuous_so_from_orbital_jac(wf, s_vec, w_3n, comp, d_comp_dx, ds_dx, nullptr, nullptr, arena);
        } else {
          e_so = eval_discrete_so_from_orbital_jac(wf, R_ne3, s_vec, w_3n, comp, d_comp_dx, ds_dx, A_all, alpha, inv_A,
                                                   nullptr, nullptr, arena);
        }
      }
      return cdouble(v_coulomb, 0.0) + t_zora + e_so;
    };

    if (zopts.marginalize_spins && !wf.is_continuous_spin() &&
        zopts.marginal_spin_max_electrons > kMaxMarginalSpinElectrons) {
      throw std::invalid_argument(
          "eval_zora_so_walker_energy: marginal_spin_max_electrons exceeds kMaxMarginalSpinElectrons (20)");
    }
    if (zopts.marginalize_spins && !wf.is_continuous_spin() && ne >= 1 &&
        static_cast<int>(ne) <= zopts.marginal_spin_max_electrons &&
        ne <= static_cast<std::size_t>(kMaxMarginalSpinElectrons)) {
      const std::size_t n_cfg = static_cast<std::size_t>(std::uint64_t{1} << ne);
      double* lp_all = arena.alloc<double>(n_cfg);
      cdouble* el_all = arena.alloc<cdouble>(n_cfg);
      double* s_buf = arena.alloc_zero<double>(ne);
      double max_lp = -std::numeric_limits<double>::infinity();

      PsiVal cur_psi{};
      cdouble* g_cur = (grad_log_abs_out != nullptr || grad_phase_out != nullptr) ? arena.alloc<cdouble>(D) : nullptr;
      bool matched_cur = false;

      for (std::size_t m = 0; m < n_cfg; ++m) {
        bool is_cur = true;
        for (std::size_t i = 0; i < ne; ++i) {
          s_buf[i] = ((m >> (ne - 1 - i)) & 1U) ? -1.0 : 1.0;
          if (std::abs(s_buf[i] - spins[i]) > 0.5)
            is_cur = false;
        }
        PsiVal pv{};
        el_all[m] = eval_single_spin_from_comp(s_buf, lp_all[m], pv, (is_cur && g_cur != nullptr) ? g_cur : nullptr);
        if (is_cur) {
          cur_psi = pv;
          matched_cur = true;
        }
        if (std::isfinite(lp_all[m]) && lp_all[m] > max_lp)
          max_lp = lp_all[m];
      }
      if (!matched_cur && (psi_out != nullptr || g_cur != nullptr)) {
        double dummy_lp = 0.0;
        eval_single_spin_from_comp(spins, dummy_lp, cur_psi, g_cur);
      }
      if (psi_out != nullptr)
        *psi_out = cur_psi;
      if (g_cur != nullptr) {
        for (std::size_t c = 0; c < D; ++c) {
          if (grad_log_abs_out != nullptr)
            grad_log_abs_out[c] = g_cur[c].real();
          if (grad_phase_out != nullptr)
            grad_phase_out[c] = g_cur[c].imag();
        }
      }
      if (!std::isfinite(max_lp))
        return cdouble(v_coulomb, 0.0);
      double w_sum = 0.0;
      cdouble el_weighted{0.0, 0.0};
      for (std::size_t m = 0; m < n_cfg; ++m) {
        if (!std::isfinite(lp_all[m]))
          continue;
        const double wm = std::exp(lp_all[m] - max_lp);
        w_sum += wm;
        if (wm > 1e-30 && std::isfinite(el_all[m].real()) && std::isfinite(el_all[m].imag())) {
          el_weighted += wm * el_all[m];
        }
      }
      return (w_sum > 0.0) ? (el_weighted / w_sum) : cdouble(v_coulomb, 0.0);
    }

    double lp0 = 0.0;
    PsiVal pv0{};
    cdouble* g_euclid = (grad_log_abs_out != nullptr || grad_phase_out != nullptr) ? arena.alloc<cdouble>(D) : nullptr;
    const cdouble el = eval_single_spin_from_comp(spins, lp0, pv0, g_euclid);
    if (psi_out != nullptr)
      *psi_out = pv0;
    if (g_euclid != nullptr) {
      for (std::size_t c = 0; c < D; ++c) {
        if (grad_log_abs_out != nullptr)
          grad_log_abs_out[c] = g_euclid[c].real();
        if (grad_phase_out != nullptr)
          grad_phase_out[c] = g_euclid[c].imag();
      }
    }
    return el;
  }

  // Generic fallback (`spin_in_backbone == true` for discrete spins):
  double* gt_re = arena.alloc<double>(D);
  double* gt_im = arena.alloc<double>(D);
  const JetEvalResult j0 = wf.eval_jet_with_spins(R_ne3, spins, gt_re, gt_im, arena, chol_LT);
  if (psi_out != nullptr)
    *psi_out = j0.psi;

  const cdouble t_zora = compute_metric_kinetic_from_jet(ne, j0, gt_re, gt_im, u_vec);
  double* ge_re = arena.alloc<double>(D);
  double* ge_im = arena.alloc<double>(D);
  recover_euclidean_grad_from_chol(ne, chol_LT, gt_re, ge_re);
  recover_euclidean_grad_from_chol(ne, chol_LT, gt_im, ge_im);
  if (grad_log_abs_out != nullptr)
    std::memcpy(grad_log_abs_out, ge_re, D * sizeof(double));
  if (grad_phase_out != nullptr)
    std::memcpy(grad_phase_out, ge_im, D * sizeof(double));

  if (!zopts.spin_orbit || !std::isfinite(j0.psi.log_abs)) {
    return cdouble(v_coulomb, 0.0) + t_zora;
  }

  double* s_flip = arena.alloc<double>(ne);
  std::memcpy(s_flip, spins, ne * sizeof(double));
  double* gf_re = arena.alloc<double>(D);
  double* gf_im = arena.alloc<double>(D);
  cdouble so_sum{0.0, 0.0};

  for (std::size_t i = 0; i < ne; ++i) {
    const cdouble g0_i[3] = {{ge_re[3 * i + 0], ge_im[3 * i + 0]},
                             {ge_re[3 * i + 1], ge_im[3 * i + 1]},
                             {ge_re[3 * i + 2], ge_im[3 * i + 2]}};
    cdouble cr_diag[3];
    cross_real_complex(w_3n + 3 * i, g0_i, cr_diag);
    so_sum += spins[i] * cr_diag[2];

    s_flip[i] = -spins[i];
    const JetEvalResult jf = wf.eval_jet_with_spins(R_ne3, s_flip, gf_re, gf_im, arena, nullptr);
    s_flip[i] = spins[i];
    if (std::isfinite(jf.psi.log_abs)) {
      const cdouble ratio =
          std::exp(cdouble(jf.psi.log_abs - j0.psi.log_abs, jf.psi.sign_or_phase - j0.psi.sign_or_phase));
      const cdouble gf_i[3] = {{gf_re[3 * i + 0], gf_im[3 * i + 0]},
                               {gf_re[3 * i + 1], gf_im[3 * i + 1]},
                               {gf_re[3 * i + 2], gf_im[3 * i + 2]}};
      cdouble cr_flip[3];
      cross_real_complex(w_3n + 3 * i, gf_i, cr_flip);
      so_sum += ratio * (cr_flip[0] - cdouble(0.0, spins[i]) * cr_flip[1]);
    }
  }
  return cdouble(v_coulomb, 0.0) + t_zora + cdouble(0.0, -1.0) * so_sum;
}

SpinOrbitObservableResult eval_zora_spin_orbit_observable(const SpinorCapableWavefunction& wf,
                                                          const ZoraEvaluator& zora,
                                                          core::ConstMatrixView R_ne3,
                                                          const double* spins_override,
                                                          const std::array<double, 3>& center,
                                                          core::Arena& arena) {
  SpinOrbitObservableResult out{};
  const std::size_t ne = wf.system().num_electrons();
  const std::size_t D = 3 * ne;
  const std::size_t K = wf.effective_determinants();
  const std::size_t knn = K * ne * ne;
  const auto& zopts = zora.options();
  const double* spins = (spins_override != nullptr) ? spins_override : wf.current_spins().data();
  const core::ConstMatrixView R3(R_ne3.data(), ne, 3);

  core::ArenaScope scope(arena);
  double* w_3n = arena.alloc<double>(D);
  zora.eval_spin_orbit_field(R_ne3, w_3n);

  if (wf.has_spin_free_components()) {
    double* comp = arena.alloc<double>(4 * knn);
    double* d_comp_dx = arena.alloc<double>(D * 4 * knn);
    double* lap_dummy = arena.alloc<double>(4 * knn);
    wf.eval_spinor_components_jet(R_ne3, nullptr, comp, d_comp_dx, lap_dummy, arena);

    double* gs = arena.alloc_zero<double>(D);
    const double sing_val = wf.eval_spinor_singularity(R_ne3, nullptr, gs, nullptr);

    auto eval_one = [&](const double* s_vec, double& lp_out, SpinOrbitObservableResult& r_out) {
      core::ArenaScope sub(arena);
      double* gj = arena.alloc_zero<double>(D);
      const double j_val = wf.eval_spinor_jastrow(R_ne3, s_vec, nullptr, gj, nullptr, arena);
      double* ds_dx = arena.alloc<double>(D);
      for (std::size_t c = 0; c < D; ++c)
        ds_dx[c] = gj[c] + gs[c];

      cdouble* g_tot = arena.alloc<cdouble>(D);
      cdouble* psi_s = wf.is_continuous_spin() ? arena.alloc<cdouble>(ne) : nullptr;
      cdouble e_so{0.0, 0.0};

      if (wf.is_continuous_spin()) {
        e_so = eval_continuous_so_from_orbital_jac(wf, s_vec, w_3n, comp, d_comp_dx, ds_dx, g_tot, psi_s, arena);
        lp_out = 0.0;
      } else {
        cdouble* A_all = arena.alloc<cdouble>(knn);
        const double* u_re = comp + 0 * knn;
        const double* u_im = comp + 1 * knn;
        const double* d_re = comp + 2 * knn;
        const double* d_im = comp + 3 * knn;
        for (std::size_t k = 0; k < K; ++k) {
          for (std::size_t i = 0; i < ne; ++i) {
            const double cu = 0.5 * (1.0 + s_vec[i]);
            const double cd = 0.5 * (1.0 - s_vec[i]);
            for (std::size_t m = 0; m < ne; ++m) {
              const std::size_t idx = (k * ne + i) * ne + m;
              A_all[idx] = cdouble(cu * u_re[idx] + cd * d_re[idx], cu * u_im[idx] + cd * d_im[idx]);
            }
          }
        }
        cdouble* alpha = arena.alloc<cdouble>(K);
        cdouble* inv_A = arena.alloc<cdouble>(knn);
        PsiVal pv = compute_spinor_det_weights_and_inv(K, ne, A_all, alpha, inv_A, arena);
        lp_out = std::isfinite(pv.log_abs) ? (2.0 * (pv.log_abs + j_val + sing_val))
                                           : -std::numeric_limits<double>::infinity();
        e_so = eval_discrete_so_from_orbital_jac(wf, R_ne3, s_vec, w_3n, comp, d_comp_dx, ds_dx, A_all, alpha, inv_A,
                                                 g_tot, nullptr, arena);
      }

      cdouble lz{0.0, 0.0};
      for (std::size_t i = 0; i < ne; ++i) {
        const double xr = R3(i, 0) - center[0];
        const double yr = R3(i, 1) - center[1];
        lz += cdouble(0.0, -1.0) * (xr * g_tot[3 * i + 1] - yr * g_tot[3 * i + 0]);
      }
      double sz = 0.0;
      if (wf.is_continuous_spin()) {
        cdouble sz_c{0.0, 0.0};
        for (std::size_t i = 0; i < ne; ++i)
          sz_c += cdouble(0.0, -0.5) * psi_s[i];
        sz = sz_c.real();
      } else {
        for (std::size_t i = 0; i < ne; ++i)
          sz += 0.5 * s_vec[i];
      }
      r_out.e_so = e_so.real();
      r_out.sz = sz;
      r_out.lz = lz.real();
      r_out.jz = r_out.lz + r_out.sz;
    };

    if (zopts.marginalize_spins && !wf.is_continuous_spin() &&
        zopts.marginal_spin_max_electrons > kMaxMarginalSpinElectrons) {
      throw std::invalid_argument(
          "eval_zora_spin_orbit_observable: marginal_spin_max_electrons exceeds kMaxMarginalSpinElectrons (20)");
    }
    if (zopts.marginalize_spins && !wf.is_continuous_spin() && ne >= 1 &&
        static_cast<int>(ne) <= zopts.marginal_spin_max_electrons &&
        ne <= static_cast<std::size_t>(kMaxMarginalSpinElectrons)) {
      const std::size_t n_cfg = static_cast<std::size_t>(std::uint64_t{1} << ne);
      double* lp_all = arena.alloc<double>(n_cfg);
      SpinOrbitObservableResult* obs_all = arena.alloc<SpinOrbitObservableResult>(n_cfg);
      double* s_buf = arena.alloc_zero<double>(ne);
      double max_lp = -std::numeric_limits<double>::infinity();
      for (std::size_t m = 0; m < n_cfg; ++m) {
        for (std::size_t i = 0; i < ne; ++i) {
          s_buf[i] = ((m >> (ne - 1 - i)) & 1U) ? -1.0 : 1.0;
        }
        eval_one(s_buf, lp_all[m], obs_all[m]);
        if (std::isfinite(lp_all[m]) && lp_all[m] > max_lp)
          max_lp = lp_all[m];
      }
      if (!std::isfinite(max_lp))
        return out;
      double w_sum = 0.0;
      for (std::size_t m = 0; m < n_cfg; ++m) {
        if (!std::isfinite(lp_all[m]))
          continue;
        const double wm = std::exp(lp_all[m] - max_lp);
        w_sum += wm;
        if (wm > 1e-30) {
          out.e_so += wm * obs_all[m].e_so;
          out.sz += wm * obs_all[m].sz;
          out.lz += wm * obs_all[m].lz;
          out.jz += wm * obs_all[m].jz;
        }
      }
      if (w_sum > 0.0) {
        out.e_so /= w_sum;
        out.sz /= w_sum;
        out.lz /= w_sum;
        out.jz /= w_sum;
      }
      return out;
    }

    double lp0 = 0.0;
    eval_one(spins, lp0, out);
    return out;
  }

  // Generic fallback:
  double* gre = arena.alloc<double>(D);
  double* gim = arena.alloc<double>(D);
  ZoraOptions zo_so = zopts;
  zo_so.spin_orbit = true;
  ZoraEvaluator ze_so(wf.system(), zo_so);
  ZoraOptions zo_sc = zopts;
  zo_sc.spin_orbit = false;
  ZoraEvaluator ze_sc(wf.system(), zo_sc);
  const cdouble e_tot = eval_zora_so_walker_energy(wf, ze_so, R_ne3, spins, 0.0, arena, gre, gim);
  const cdouble e_sc = eval_zora_so_walker_energy(wf, ze_sc, R_ne3, spins, 0.0, arena);
  out.e_so = (e_tot - e_sc).real();
  cdouble lz{0.0, 0.0};
  for (std::size_t i = 0; i < ne; ++i) {
    const double xr = R3(i, 0) - center[0];
    const double yr = R3(i, 1) - center[1];
    lz += cdouble(0.0, -1.0) *
          (xr * cdouble(gre[3 * i + 1], gim[3 * i + 1]) - yr * cdouble(gre[3 * i + 0], gim[3 * i + 0]));
  }
  double sz = 0.0;
  for (std::size_t i = 0; i < ne; ++i)
    sz += 0.5 * spins[i];
  out.sz = sz;
  out.lz = lz.real();
  out.jz = out.lz + out.sz;
  return out;
}

BreitPauliScalarResult eval_breit_pauli_scalar(const Wavefunction& wf,
                                               core::ConstMatrixView R_ne3,
                                               double contact_width,
                                               double speed_of_light,
                                               core::Arena& arena) {
  BreitPauliScalarResult out{};
  const SystemSpec& sys = wf.system();
  const std::size_t ne = sys.num_electrons();
  const std::size_t nalpha = sys.n_alpha();
  const std::size_t nbeta = sys.n_beta();
  const std::size_t D = 3 * ne;
  if (ne == 0)
    return out;
  const double c2 = speed_of_light * speed_of_light;
  const double width = (contact_width > 0.0) ? contact_width : 0.5;

  core::ArenaScope scope(arena);
  const bool is_cplx = wf.is_complex();
  double* g_re = arena.alloc<double>(D);
  double* g_im = is_cplx ? arena.alloc<double>(D) : nullptr;
  wf.eval_jet(R_ne3, g_re, g_im, arena, nullptr);

  // Full `D x D` Hessian of `ln|Psi|` (and `arg Psi`) via 4-point O(h^4) central difference of `eval_jet`
  double* H_re = arena.alloc<double>(D * D);
  double* H_im = is_cplx ? arena.alloc_zero<double>(D * D) : nullptr;
  core::MatrixView<double> r_pert = core::make_arena_matrix<double>(arena, ne, 3, false);
  std::memcpy(r_pert.data(), R_ne3.data(), D * sizeof(double));

  double* gp2_r = arena.alloc<double>(D);
  double* gp1_r = arena.alloc<double>(D);
  double* gm1_r = arena.alloc<double>(D);
  double* gm2_r = arena.alloc<double>(D);
  double* gp2_i = is_cplx ? arena.alloc<double>(D) : nullptr;
  double* gp1_i = is_cplx ? arena.alloc<double>(D) : nullptr;
  double* gm1_i = is_cplx ? arena.alloc<double>(D) : nullptr;
  double* gm2_i = is_cplx ? arena.alloc<double>(D) : nullptr;

  constexpr double h_fd = 1e-4;
  for (std::size_t col = 0; col < D; ++col) {
    const double orig = r_pert.data()[col];
    r_pert.data()[col] = orig + 2.0 * h_fd;
    wf.eval_jet(r_pert, gp2_r, gp2_i, arena, nullptr);
    r_pert.data()[col] = orig + h_fd;
    wf.eval_jet(r_pert, gp1_r, gp1_i, arena, nullptr);
    r_pert.data()[col] = orig - h_fd;
    wf.eval_jet(r_pert, gm1_r, gm1_i, arena, nullptr);
    r_pert.data()[col] = orig - 2.0 * h_fd;
    wf.eval_jet(r_pert, gm2_r, gm2_i, arena, nullptr);
    r_pert.data()[col] = orig;

    for (std::size_t row = 0; row < D; ++row) {
      H_re[row * D + col] = (-gp2_r[row] + 8.0 * gp1_r[row] - 8.0 * gm1_r[row] + gm2_r[row]) / (12.0 * h_fd);
      if (is_cplx) {
        H_im[row * D + col] = (-gp2_i[row] + 8.0 * gp1_i[row] - 8.0 * gm1_i[row] + gm2_i[row]) / (12.0 * h_fd);
      }
    }
  }

  auto contact_est = [&](const double rv[3], const double gr[3], double lapl) -> double {
    const double r = std::max(std::sqrt(rv[0] * rv[0] + rv[1] * rv[1] + rv[2] * rv[2]), 1e-30);
    const double rhat_grad = (rv[0] * gr[0] + rv[1] * gr[1] + rv[2] * gr[2]) / r;
    const double x2 = (r / width) * (r / width);
    const double w = std::exp(-x2);
    const double one_m_w = -std::expm1(-x2);
    const double g2 = gr[0] * gr[0] + gr[1] * gr[1] + gr[2] * gr[2];
    const double lapl_term = -w / (2.0 * kPi * r) * (lapl + 2.0 * g2);
    const double grad_term = (2.0 * w / (width * width) - one_m_w / (r * r)) * rhat_grad / (2.0 * kPi);
    return lapl_term + grad_term;
  };
  auto grad_contact_est = [&](const double rv[3], const double gr[3]) -> double {
    const double r = std::max(std::sqrt(rv[0] * rv[0] + rv[1] * rv[1] + rv[2] * rv[2]), 1e-30);
    return -(rv[0] * gr[0] + rv[1] * gr[1] + rv[2] * gr[2]) / (2.0 * kPi * r * r * r);
  };

  double* lapl_r = arena.alloc<double>(ne);
  cdouble* lapl_c = arena.alloc<cdouble>(ne);
  const core::ConstMatrixView R3(R_ne3.data(), ne, 3);

  // 1. Mass-velocity:
  double mv_sum = 0.0;
  for (std::size_t i = 0; i < ne; ++i) {
    double lr = 0.0, li = 0.0;
    cdouble g_sq{0.0, 0.0};
    for (int d = 0; d < 3; ++d) {
      const std::size_t idx = 3 * i + d;
      lr += H_re[idx * D + idx];
      if (is_cplx)
        li += H_im[idx * D + idx];
      const cdouble g(g_re[idx], is_cplx ? g_im[idx] : 0.0);
      g_sq += g * g;
    }
    lapl_r[i] = lr;
    lapl_c[i] = cdouble(lr, li);
    const cdouble lap_psi_i = lapl_c[i] + g_sq;
    mv_sum += std::norm(lap_psi_i);
  }
  out.mv = -mv_sum / (8.0 * c2);

  // 2. 1e Darwin:
  double d1_sum = 0.0;
  for (std::size_t i = 0; i < ne; ++i) {
    for (std::size_t a = 0; a < sys.atoms.size(); ++a) {
      const double rv[3] = {R3(i, 0) - sys.atoms[a].coords[0], R3(i, 1) - sys.atoms[a].coords[1],
                            R3(i, 2) - sys.atoms[a].coords[2]};
      d1_sum += sys.atoms[a].charge * contact_est(rv, g_re + 3 * i, lapl_r[i]);
    }
  }
  out.d1 = (kPi / (2.0 * c2)) * d1_sum;

  // 3. 2e Darwin & Spin-Spin Contact (opposite-spin pairs):
  double delta_ee = 0.0;
  for (std::size_t i = 0; i < nalpha; ++i) {
    for (std::size_t j = nalpha; j < nalpha + nbeta; ++j) {
      const double rv[3] = {R3(i, 0) - R3(j, 0), R3(i, 1) - R3(j, 1), R3(i, 2) - R3(j, 2)};
      const double gab[3] = {0.5 * (g_re[3 * i + 0] - g_re[3 * j + 0]), 0.5 * (g_re[3 * i + 1] - g_re[3 * j + 1]),
                             0.5 * (g_re[3 * i + 2] - g_re[3 * j + 2])};
      double cross_ij = 0.0;
      for (int d = 0; d < 3; ++d)
        cross_ij += H_re[(3 * i + d) * D + (3 * j + d)];
      const double lap_ab = 0.25 * (lapl_r[i] + lapl_r[j] - 2.0 * cross_ij);
      delta_ee += 3.0 * grad_contact_est(rv, gab) - 2.0 * contact_est(rv, gab, lap_ab);
    }
  }
  out.d2 = -(kPi / c2) * delta_ee;
  out.ssc = (2.0 * kPi / c2) * delta_ee;

  // 4. Orbit-Orbit:
  cdouble oo_sum{0.0, 0.0};
  for (std::size_t i = 0; i < ne; ++i) {
    for (std::size_t j = i + 1; j < ne; ++j) {
      const double rv[3] = {R3(i, 0) - R3(j, 0), R3(i, 1) - R3(j, 1), R3(i, 2) - R3(j, 2)};
      const double r = std::max(std::sqrt(rv[0] * rv[0] + rv[1] * rv[1] + rv[2] * rv[2]), 1e-30);
      const double rh[3] = {rv[0] / r, rv[1] / r, rv[2] / r};
      double M[3][3];
      for (int a = 0; a < 3; ++a) {
        for (int b = 0; b < 3; ++b) {
          M[a][b] = (((a == b) ? 1.0 : 0.0) + rh[a] * rh[b]) / r;
        }
      }
      cdouble direct{0.0, 0.0};
      cdouble symm{0.0, 0.0};
      cdouble comp_term{0.0, 0.0};
      const double w = std::exp(-((r / width) * (r / width)));
      const double gw[3] = {(-2.0 * w / (width * width)) * rv[0], (-2.0 * w / (width * width)) * rv[1],
                            (-2.0 * w / (width * width)) * rv[2]};

      for (int a = 0; a < 3; ++a) {
        const cdouble gi_a(g_re[3 * i + a], is_cplx ? g_im[3 * i + a] : 0.0);
        for (int b = 0; b < 3; ++b) {
          const cdouble gj_b(g_re[3 * j + b], is_cplx ? g_im[3 * j + b] : 0.0);
          const cdouble hij(H_re[(3 * i + a) * D + (3 * j + b)], is_cplx ? H_im[(3 * i + a) * D + (3 * j + b)] : 0.0);
          const cdouble d2psi = hij + gi_a * gj_b;
          direct -= M[a][b] * d2psi;
          symm += std::conj(gi_a) * M[a][b] * gj_b;
          comp_term += gw[a] * M[a][b] * gj_b;
        }
      }
      const bool same_spin = ((i < nalpha) == (j < nalpha));
      oo_sum += same_spin ? direct : (w * symm + (1.0 - w) * direct + comp_term);
    }
  }
  out.oo = -oo_sum.real() / (2.0 * c2);
  out.total = out.mv + out.d1 + out.d2 + out.ssc + out.oo;
  return out;
}

void eval_ewald_coulomb_fields_bp(core::ConstMatrixView R_ne3,
                                  double switch_width,
                                  double* a_lr_n_n_3_out,
                                  double* phi_sr_n_n_out,
                                  double r_cutoff) noexcept {
  const std::size_t ne = R_ne3.size() / 3;
  const core::ConstMatrixView R3(R_ne3.data(), ne, 3);
  if (a_lr_n_n_3_out != nullptr)
    std::memset(a_lr_n_n_3_out, 0, ne * ne * 3 * sizeof(double));
  if (phi_sr_n_n_out != nullptr)
    std::memset(phi_sr_n_n_out, 0, ne * ne * sizeof(double));

  for (std::size_t i = 0; i < ne; ++i) {
    for (std::size_t j = 0; j < ne; ++j) {
      if (i == j)
        continue;
      const double dx = R3(i, 0) - R3(j, 0);
      const double dy = R3(i, 1) - R3(j, 1);
      const double dz = R3(i, 2) - R3(j, 2);
      const double r = std::sqrt(dx * dx + dy * dy + dz * dz);
      if (!(r > r_cutoff))
        continue;
      const double r_inv = 1.0 / r;
      if (switch_width <= 0.0) {
        const double r_inv3 = r_inv * r_inv * r_inv;
        if (a_lr_n_n_3_out != nullptr) {
          a_lr_n_n_3_out[(i * ne + j) * 3 + 0] = dx * r_inv3;
          a_lr_n_n_3_out[(i * ne + j) * 3 + 1] = dy * r_inv3;
          a_lr_n_n_3_out[(i * ne + j) * 3 + 2] = dz * r_inv3;
        }
      } else {
        const double t = r / switch_width;
        const double t2 = t * t;
        double g_fac = 0.0;
        if (t < 1e-3) {
          const double w3 = switch_width * switch_width * switch_width;
          g_fac = (4.0 * kInvSqrtPi / w3) * (1.0 / 3.0 - t2 / 5.0 + (t2 * t2) / 14.0 - (t2 * t2 * t2) / 54.0);
        } else {
          g_fac = (std::erf(t) - 2.0 * kInvSqrtPi * t * std::exp(-t2)) * (r_inv * r_inv * r_inv);
        }
        if (a_lr_n_n_3_out != nullptr) {
          a_lr_n_n_3_out[(i * ne + j) * 3 + 0] = dx * g_fac;
          a_lr_n_n_3_out[(i * ne + j) * 3 + 1] = dy * g_fac;
          a_lr_n_n_3_out[(i * ne + j) * 3 + 2] = dz * g_fac;
        }
        if (phi_sr_n_n_out != nullptr) {
          phi_sr_n_n_out[i * ne + j] = std::erfc(t) * r_inv;
        }
      }
    }
  }
}

namespace {

BpSo2eResult contract_bp_so_2e_lr_sr(std::size_t ne,
                                     const double* a_lr,
                                     const double* phi_sr,
                                     const cdouble* vx_kic,
                                     const cdouble* vy_kic,
                                     const cdouble* vz_kic,
                                     const cdouble* c_sr_ki,
                                     double speed_of_light) noexcept {
  const double inv_4c2 = 1.0 / (4.0 * speed_of_light * speed_of_light);
  const double inv_2c2 = 1.0 / (2.0 * speed_of_light * speed_of_light);

  cdouble sso_lr{0.0, 0.0};
  cdouble soo_lr{0.0, 0.0};
  for (std::size_t i = 0; i < ne; ++i) {
    double a_sum[3]{0.0, 0.0, 0.0};
    for (std::size_t j = 0; j < ne; ++j) {
      if (i == j)
        continue;
      const double* a_ij = a_lr + (i * ne + j) * 3;
      a_sum[0] += a_ij[0];
      a_sum[1] += a_ij[1];
      a_sum[2] += a_ij[2];

      cdouble cx[3], cy[3], cz[3];
      cross_real_complex(a_ij, vx_kic + (j * ne + i) * 3, cx);
      cross_real_complex(a_ij, vy_kic + (j * ne + i) * 3, cy);
      cross_real_complex(a_ij, vz_kic + (j * ne + i) * 3, cz);
      soo_lr += cx[0] + cy[1] + cz[2];
    }
    cdouble cx_d[3], cy_d[3], cz_d[3];
    cross_real_complex(a_sum, vx_kic + (i * ne + i) * 3, cx_d);
    cross_real_complex(a_sum, vy_kic + (i * ne + i) * 3, cy_d);
    cross_real_complex(a_sum, vz_kic + (i * ne + i) * 3, cz_d);
    sso_lr += cx_d[0] + cy_d[1] + cz_d[2];
  }
  sso_lr *= cdouble(0.0, inv_4c2);
  soo_lr *= cdouble(0.0, inv_2c2);

  cdouble sso_sr{0.0, 0.0};
  cdouble soo_sr{0.0, 0.0};
  if (c_sr_ki != nullptr) {
    for (std::size_t i = 0; i < ne; ++i) {
      double p_sum = 0.0;
      for (std::size_t j = 0; j < ne; ++j) {
        if (i == j)
          continue;
        p_sum += phi_sr[i * ne + j];
        soo_sr += phi_sr[i * ne + j] * c_sr_ki[j * ne + i];
      }
      sso_sr += p_sum * c_sr_ki[i * ne + i];
    }
    sso_sr *= cdouble(0.0, inv_4c2);
    soo_sr *= cdouble(0.0, inv_2c2);
  }

  BpSo2eResult res;
  res.sso = (sso_lr + sso_sr).real();
  res.soo = (soo_lr + soo_sr).real();
  res.total = res.sso + res.soo;
  return res;
}

}  // namespace

BpSo2eResult eval_bp_so_2e_observable(const SpinorCapableWavefunction& wf,
                                      core::ConstMatrixView R_ne3,
                                      const double* spins_override,
                                      double switch_width,
                                      double speed_of_light,
                                      bool marginalize_spins,
                                      core::Arena& arena) {
  BpSo2eResult out{};
  const std::size_t ne = wf.system().num_electrons();
  if (ne < 2)
    return out;
  const std::size_t D = 3 * ne;
  const std::size_t K = wf.effective_determinants();
  const std::size_t knn = K * ne * ne;
  const double* spins = (spins_override != nullptr) ? spins_override : wf.current_spins().data();
  const bool use_sr = (switch_width > 0.0);

  core::ArenaScope scope(arena);
  double* a_lr = arena.alloc<double>(ne * ne * 3);
  double* phi_sr = arena.alloc<double>(ne * ne);
  eval_ewald_coulomb_fields_bp(R_ne3, switch_width, a_lr, phi_sr);

  cdouble* vx = arena.alloc_zero<cdouble>(ne * ne * 3);
  cdouble* vy = arena.alloc_zero<cdouble>(ne * ne * 3);
  cdouble* vz = arena.alloc_zero<cdouble>(ne * ne * 3);
  cdouble* c_sr = use_sr ? arena.alloc_zero<cdouble>(ne * ne) : nullptr;

  if (wf.has_spin_free_components() && !wf.is_continuous_spin()) {
    double* comp = arena.alloc<double>(4 * knn);
    double* d_comp_dx = arena.alloc<double>(D * 4 * knn);
    double* lap_dummy = arena.alloc<double>(4 * knn);
    wf.eval_spinor_components_jet(R_ne3, nullptr, comp, d_comp_dx, lap_dummy, arena);

    double* gs = arena.alloc_zero<double>(D);
    const double sing_val = wf.eval_spinor_singularity(R_ne3, nullptr, gs, nullptr);

    if (marginalize_spins && ne <= 10) {
      const std::size_t n_cfg = static_cast<std::size_t>(std::uint64_t{1} << ne);
      cdouble* psi_m = arena.alloc_zero<cdouble>(n_cfg);
      cdouble* grad_m = arena.alloc_zero<cdouble>(n_cfg * D);

      const double* u_re = comp + 0 * knn;
      const double* u_im = comp + 1 * knn;
      const double* d_re = comp + 2 * knn;
      const double* d_im = comp + 3 * knn;

      double* la_mk = arena.alloc<double>(n_cfg * K);
      cdouble* ph_mk = arena.alloc<cdouble>(n_cfg * K);
      cdouble* g_mk = arena.alloc_zero<cdouble>(n_cfg * K * D);
      double max_la = -std::numeric_limits<double>::infinity();
      double* s_vec = arena.alloc_zero<double>(ne);

      for (std::size_t m = 0; m < n_cfg; ++m) {
        core::ArenaScope sub(arena);
        for (std::size_t i = 0; i < ne; ++i) {
          s_vec[i] = ((m >> (ne - 1 - i)) & 1U) ? -1.0 : 1.0;
        }
        double* gj = arena.alloc_zero<double>(D);
        const double j_val = wf.eval_spinor_jastrow(R_ne3, s_vec, nullptr, gj, nullptr, arena);
        cdouble* A_mat = arena.alloc<cdouble>(ne * ne);
        cdouble* inv_k = arena.alloc<cdouble>(ne * ne);
        for (std::size_t k = 0; k < K; ++k) {
          for (std::size_t i = 0; i < ne; ++i) {
            const double cu = 0.5 * (1.0 + s_vec[i]);
            const double cd = 0.5 * (1.0 - s_vec[i]);
            for (std::size_t col = 0; col < ne; ++col) {
              const std::size_t idx = (k * ne + i) * ne + col;
              A_mat[i * ne + col] = cdouble(cu * u_re[idx] + cd * d_re[idx], cu * u_im[idx] + cd * d_im[idx]);
            }
          }
          const auto sd = complex_slogdet_and_inv(ne, A_mat, inv_k, arena);
          if (sd.singular || !std::isfinite(sd.logabs)) {
            la_mk[m * K + k] = -std::numeric_limits<double>::infinity();
            ph_mk[m * K + k] = {0.0, 0.0};
            continue;
          }
          const double la = sd.logabs + j_val + sing_val;
          la_mk[m * K + k] = la;
          ph_mk[m * K + k] = sd.phase_unit;
          if (la > max_la)
            max_la = la;

          for (std::size_t c = 0; c < D; ++c) {
            const double* du_re = d_comp_dx + (c * 4 + 0) * knn;
            const double* du_im = d_comp_dx + (c * 4 + 1) * knn;
            const double* dd_re = d_comp_dx + (c * 4 + 2) * knn;
            const double* dd_im = d_comp_dx + (c * 4 + 3) * knn;
            cdouble tr{0.0, 0.0};
            for (std::size_t j = 0; j < ne; ++j) {
              const double cu = 0.5 * (1.0 + s_vec[j]);
              const double cd = 0.5 * (1.0 - s_vec[j]);
              for (std::size_t col = 0; col < ne; ++col) {
                const std::size_t idx = (k * ne + j) * ne + col;
                const cdouble da(cu * du_re[idx] + cd * dd_re[idx], cu * du_im[idx] + cd * dd_im[idx]);
                tr += inv_k[col * ne + j] * da;
              }
            }
            g_mk[(m * K + k) * D + c] = tr + cdouble(gj[c] + gs[c], 0.0);
          }
        }
      }

      if (!std::isfinite(max_la))
        return out;
      double denom = 0.0;
      for (std::size_t m = 0; m < n_cfg; ++m) {
        cdouble pm{0.0, 0.0};
        for (std::size_t k = 0; k < K; ++k) {
          const double la = la_mk[m * K + k];
          if (!std::isfinite(la) || la < max_la - 250.0)
            continue;
          const cdouble w_mk = ph_mk[m * K + k] * std::exp(la - max_la);
          pm += w_mk;
          for (std::size_t c = 0; c < D; ++c) {
            grad_m[m * D + c] += w_mk * g_mk[(m * K + k) * D + c];
          }
        }
        psi_m[m] = pm;
        denom += std::norm(pm);
      }
      if (!(denom > 0.0))
        return out;
      const double inv_denom = 1.0 / denom;

      for (std::size_t m = 0; m < n_cfg; ++m) {
        const cdouble pc = std::conj(psi_m[m]);
        for (std::size_t k = 0; k < ne; ++k) {
          const std::size_t bit_k = (std::size_t(1) << (ne - 1 - k));
          const std::size_t mf = m ^ bit_k;
          const double s_mk = ((m & bit_k) != 0) ? -1.0 : 1.0;
          for (std::size_t i = 0; i < ne; ++i) {
            for (int d = 0; d < 3; ++d) {
              const cdouble gf = grad_m[mf * D + 3 * i + d];
              const cdouble gm = grad_m[m * D + 3 * i + d];
              vx[(k * ne + i) * 3 + d] += pc * gf * inv_denom;
              vy[(k * ne + i) * 3 + d] += (cdouble(0.0, -1.0) * pc * s_mk) * gf * inv_denom;
              vz[(k * ne + i) * 3 + d] += (pc * s_mk) * gm * inv_denom;
            }
            if (use_sr) {
              cdouble gfc[3], gmc[3], cr_f[3], cr_d[3];
              for (int d = 0; d < 3; ++d) {
                gfc[d] = std::conj(grad_m[mf * D + 3 * i + d]);
                gmc[d] = std::conj(grad_m[m * D + 3 * i + d]);
              }
              cross_complex_complex(gfc, grad_m + m * D + 3 * i, cr_f);
              cross_complex_complex(gmc, grad_m + m * D + 3 * i, cr_d);
              c_sr[k * ne + i] += (cr_f[0] + cdouble(0.0, s_mk) * cr_f[1] + s_mk * cr_d[2]) * inv_denom;
            }
          }
        }
      }
      return contract_bp_so_2e_lr_sr(ne, a_lr, phi_sr, vx, vy, vz, c_sr, speed_of_light);
    }

    // Single-spin Sherman-Morrison path:
    double* gj = arena.alloc_zero<double>(D);
    wf.eval_spinor_jastrow(R_ne3, spins, nullptr, gj, nullptr, arena);
    double* ds_dx = arena.alloc<double>(D);
    for (std::size_t c = 0; c < D; ++c)
      ds_dx[c] = gj[c] + gs[c];
    double* zero_w = arena.alloc_zero<double>(D);
    cdouble* g_tot = arena.alloc<cdouble>(D);
    cdouble* p_flip = arena.alloc<cdouble>(ne * D);
    eval_discrete_so_from_orbital_jac(wf, R_ne3, spins, zero_w, comp, d_comp_dx, ds_dx, nullptr, nullptr, nullptr,
                                      g_tot, p_flip, arena);

    // Compute exact `rho_k = Psi^{(k)} / Psi` as well:
    const double* u_re = comp + 0 * knn;
    const double* u_im = comp + 1 * knn;
    const double* d_re = comp + 2 * knn;
    const double* d_im = comp + 3 * knn;
    cdouble* A_all = arena.alloc<cdouble>(knn);
    cdouble* alpha = arena.alloc<cdouble>(K);
    cdouble* inv_A = arena.alloc<cdouble>(knn);
    for (std::size_t k = 0; k < K; ++k) {
      for (std::size_t i = 0; i < ne; ++i) {
        const double cu = 0.5 * (1.0 + spins[i]);
        const double cd = 0.5 * (1.0 - spins[i]);
        for (std::size_t m = 0; m < ne; ++m) {
          const std::size_t idx = (k * ne + i) * ne + m;
          A_all[idx] = cdouble(cu * u_re[idx] + cd * d_re[idx], cu * u_im[idx] + cd * d_im[idx]);
        }
      }
    }
    compute_spinor_det_weights_and_inv(K, ne, A_all, alpha, inv_A, arena);
    double* dj = arena.alloc_zero<double>(ne);
    double* gdj = arena.alloc_zero<double>(ne * D);
    wf.eval_spin_flip_jastrow_deltas(R_ne3, spins, dj, gdj);

    for (std::size_t f = 0; f < ne; ++f) {
      cdouble rho_det{0.0, 0.0};
      const double cu_f = 0.5 * (1.0 - spins[f]);
      const double cd_f = 0.5 * (1.0 + spins[f]);
      for (std::size_t kd = 0; kd < K; ++kd) {
        cdouble rk{0.0, 0.0};
        for (std::size_t m = 0; m < ne; ++m) {
          const std::size_t idx = (kd * ne + f) * ne + m;
          const cdouble af(cu_f * u_re[idx] + cd_f * d_re[idx], cu_f * u_im[idx] + cd_f * d_im[idx]);
          rk += af * inv_A[(kd * ne + m) * ne + f];
        }
        rho_det += alpha[kd] * rk;
      }
      const cdouble rho_f = std::exp(dj[f]) * rho_det;
      const cdouble rho_conj = std::conj(rho_f);
      const double sf = spins[f];
      for (std::size_t i = 0; i < ne; ++i) {
        for (int d = 0; d < 3; ++d) {
          const cdouble gi = g_tot[3 * i + d];
          // Note: `<Psi | (sigma_f^a) grad_i Psi> / |Psi|^2`:
          //   `sigma_f^x`: `(Psi^{(f)} / Psi)^*`? Wait: in single-spin sampling `s ~ |Psi(R, s)|^2`,
          //   `sum_s Psi^*(s) (O Psi)(s) = sum_s |Psi(s)|^2 [(O Psi)(s) / Psi(s)]`!
          //   For `(sigma_f^a (-i nabla_i) Psi)(s) / Psi(s)`:
          //   - `x`: `(grad_i Psi^{(f)}) / Psi = p_flip[f, i, d]`!
          //   - `y`: `-i s_f * p_flip[f, i, d]`!
          //   - `z`: `s_f * g_tot[i, d]`!
          vx[(f * ne + i) * 3 + d] = p_flip[f * D + 3 * i + d];
          vy[(f * ne + i) * 3 + d] = cdouble(0.0, -sf) * p_flip[f * D + 3 * i + d];
          vz[(f * ne + i) * 3 + d] = sf * gi;
          (void)rho_conj;
        }
        if (use_sr) {
          cdouble pfc[3], g0c[3], cr_f[3], cr_d[3];
          for (int d = 0; d < 3; ++d) {
            pfc[d] = std::conj(p_flip[f * D + 3 * i + d]);
            g0c[d] = std::conj(g_tot[3 * i + d]);
          }
          cross_complex_complex(pfc, g_tot + 3 * i, cr_f);
          cross_complex_complex(g0c, g_tot + 3 * i, cr_d);
          c_sr[f * ne + i] = cr_f[0] + cdouble(0.0, sf) * cr_f[1] + sf * cr_d[2];
        }
      }
    }
    return contract_bp_so_2e_lr_sr(ne, a_lr, phi_sr, vx, vy, vz, c_sr, speed_of_light);
  }

  // Generic discrete single-spin fallback:
  double* g0_r = arena.alloc<double>(D);
  double* g0_i = arena.alloc<double>(D);
  const JetEvalResult j0 = wf.eval_jet_with_spins(R_ne3, spins, g0_r, g0_i, arena, nullptr);
  if (!std::isfinite(j0.psi.log_abs))
    return out;
  cdouble* g0 = arena.alloc<cdouble>(D);
  for (std::size_t c = 0; c < D; ++c)
    g0[c] = {g0_r[c], g0_i[c]};

  double* s_flip = arena.alloc<double>(ne);
  std::memcpy(s_flip, spins, ne * sizeof(double));
  double* gf_r = arena.alloc<double>(D);
  double* gf_i = arena.alloc<double>(D);

  for (std::size_t f = 0; f < ne; ++f) {
    s_flip[f] = -spins[f];
    const JetEvalResult jf = wf.eval_jet_with_spins(R_ne3, s_flip, gf_r, gf_i, arena, nullptr);
    s_flip[f] = spins[f];
    const cdouble ratio =
        std::isfinite(jf.psi.log_abs)
            ? std::exp(cdouble(jf.psi.log_abs - j0.psi.log_abs, jf.psi.sign_or_phase - j0.psi.sign_or_phase))
            : cdouble(0.0, 0.0);
    const double sf = spins[f];
    for (std::size_t i = 0; i < ne; ++i) {
      cdouble pf_i[3];
      for (int d = 0; d < 3; ++d) {
        pf_i[d] = ratio * cdouble(gf_r[3 * i + d], gf_i[3 * i + d]);
        vx[(f * ne + i) * 3 + d] = pf_i[d];
        vy[(f * ne + i) * 3 + d] = cdouble(0.0, -sf) * pf_i[d];
        vz[(f * ne + i) * 3 + d] = sf * g0[3 * i + d];
      }
      if (use_sr) {
        cdouble pfc[3] = {std::conj(pf_i[0]), std::conj(pf_i[1]), std::conj(pf_i[2])};
        cdouble g0c[3] = {std::conj(g0[3 * i + 0]), std::conj(g0[3 * i + 1]), std::conj(g0[3 * i + 2])};
        cdouble cr_f[3], cr_d[3];
        cross_complex_complex(pfc, g0 + 3 * i, cr_f);
        cross_complex_complex(g0c, g0 + 3 * i, cr_d);
        c_sr[f * ne + i] = cr_f[0] + cdouble(0.0, sf) * cr_f[1] + sf * cr_d[2];
      }
    }
  }
  return contract_bp_so_2e_lr_sr(ne, a_lr, phi_sr, vx, vy, vz, c_sr, speed_of_light);
}

double eval_spinor_marginalized_s2(const SpinorCapableWavefunction& wf,
                                   core::ConstMatrixView R_ne3,
                                   core::Arena& arena) {
  const std::size_t ne = wf.system().num_electrons();
  if (ne == 0 || ne > 12 || wf.is_continuous_spin() || !wf.has_spin_free_components()) {
    return 0.75 * static_cast<double>(ne);
  }
  const std::size_t K = wf.effective_determinants();
  const std::size_t knn = K * ne * ne;
  const std::size_t n_cfg = static_cast<std::size_t>(std::uint64_t{1} << ne);

  core::ArenaScope scope(arena);
  double* comp = arena.alloc<double>(4 * knn);
  wf.eval_spinor_components_primal(R_ne3, comp, arena);
  const double* u_re = comp + 0 * knn;
  const double* u_im = comp + 1 * knn;
  const double* d_re = comp + 2 * knn;
  const double* d_im = comp + 3 * knn;

  double* la_m = arena.alloc<double>(n_cfg);
  cdouble* ph_m = arena.alloc<cdouble>(n_cfg);
  double max_la = -std::numeric_limits<double>::infinity();
  double* s_vec = arena.alloc_zero<double>(ne);

  for (std::size_t m = 0; m < n_cfg; ++m) {
    core::ArenaScope sub(arena);
    for (std::size_t i = 0; i < ne; ++i) {
      s_vec[i] = ((m >> (ne - 1 - i)) & 1U) ? -1.0 : 1.0;
    }
    const double j_val = wf.eval_spinor_jastrow(R_ne3, s_vec, nullptr, nullptr, nullptr, arena);
    cdouble* A_all = arena.alloc<cdouble>(knn);
    cdouble* alpha = arena.alloc<cdouble>(K);
    for (std::size_t k = 0; k < K; ++k) {
      for (std::size_t i = 0; i < ne; ++i) {
        const double cu = 0.5 * (1.0 + s_vec[i]);
        const double cd = 0.5 * (1.0 - s_vec[i]);
        for (std::size_t col = 0; col < ne; ++col) {
          const std::size_t idx = (k * ne + i) * ne + col;
          A_all[idx] = cdouble(cu * u_re[idx] + cd * d_re[idx], cu * u_im[idx] + cd * d_im[idx]);
        }
      }
    }
    const PsiVal pv = compute_spinor_det_weights_and_inv(K, ne, A_all, alpha, nullptr, arena);
    if (!std::isfinite(pv.log_abs)) {
      la_m[m] = -std::numeric_limits<double>::infinity();
      ph_m[m] = {0.0, 0.0};
    } else {
      la_m[m] = pv.log_abs + j_val;
      ph_m[m] = std::polar(1.0, pv.sign_or_phase);
      if (la_m[m] > max_la)
        max_la = la_m[m];
    }
  }
  if (!std::isfinite(max_la))
    return 0.0;

  cdouble* psi = arena.alloc<cdouble>(n_cfg);
  double denom = 0.0;
  for (std::size_t m = 0; m < n_cfg; ++m) {
    psi[m] = std::isfinite(la_m[m]) ? (ph_m[m] * std::exp(la_m[m] - max_la)) : cdouble(0.0, 0.0);
    denom += std::norm(psi[m]);
  }
  if (!(denom > 0.0))
    return 0.0;

  // S^2 = sum_i 3/4 + 2 * sum_{i < j} (1/4 s_i s_j + 1/2 P_{ij}^{spin-swap} on opposite spins)
  double s2_num = 0.0;
  for (std::size_t m = 0; m < n_cfg; ++m) {
    const double p2 = std::norm(psi[m]);
    s2_num += 0.75 * static_cast<double>(ne) * p2;
    for (std::size_t i = 0; i < ne; ++i) {
      const std::size_t bi = (std::size_t(1) << (ne - 1 - i));
      const double si = ((m & bi) != 0) ? -1.0 : 1.0;
      for (std::size_t j = i + 1; j < ne; ++j) {
        const std::size_t bj = (std::size_t(1) << (ne - 1 - j));
        const double sj = ((m & bj) != 0) ? -1.0 : 1.0;
        s2_num += 0.5 * si * sj * p2;
        if (si != sj) {
          const std::size_t m_swap = m ^ bi ^ bj;
          s2_num += (std::conj(psi[m]) * psi[m_swap]).real();
        }
      }
    }
  }
  return s2_num / denom;
}

// =============================================================================
// 5. Two-Component Relativistic Spin-Orbit ECP (`SO-ECP`: `AREP + SOREP`)
// =============================================================================

ECPAtomSpec SOECPAtomSpec::to_scalar_ecp_spec() const {
  ECPAtomSpec out;
  out.symbol = symbol;
  out.core_electrons = core_electrons;
  for (const auto& t : terms) {
    if (!t.is_so) {
      out.terms.push_back(ECPGaussianTerm{t.l, t.n, t.alpha, t.coeff});
    }
  }
  return out;
}

namespace {

int parse_ang_mom_letter(const std::string& tok) {
  const std::string k = lower_trim_rel(tok);
  if (k == "ul" || k == "local" || k == "-1")
    return -1;
  if (k == "s" || k == "0")
    return 0;
  if (k == "p" || k == "1")
    return 1;
  if (k == "d" || k == "2")
    return 2;
  if (k == "f" || k == "3")
    return 3;
  if (k == "g" || k == "4")
    return 4;
  if (k == "h" || k == "5")
    return 5;
  if (k == "i" || k == "6")
    return 6;
  return -2;
}

double eval_so_ecp_channel(const std::vector<SOECPPrimitive>& prims, double r, double r2) noexcept {
  if (prims.empty())
    return 0.0;
  const double r_safe = std::max(r, 1e-12);
  double acc = 0.0;
  for (const auto& p : prims) {
    if (p.coeff == 0.0)
      continue;
    const double e = std::exp(-p.alpha * r2);
    switch (p.n) {
      case 0:
        acc += p.coeff * e / (r_safe * r_safe);
        break;
      case 1:
        acc += p.coeff * e / r_safe;
        break;
      case 2:
        acc += p.coeff * e;
        break;
      case 3:
        acc += p.coeff * r * e;
        break;
      default:
        acc += p.coeff * std::pow(r_safe, p.n - 2) * e;
        break;
    }
  }
  return acc;
}

inline std::string canon_elem_sym_rel(const std::string& raw) {
  std::string out;
  for (char ch : raw) {
    if (std::isalpha(static_cast<unsigned char>(ch))) {
      out.push_back(out.empty() ? static_cast<char>(std::toupper(static_cast<unsigned char>(ch)))
                                : static_cast<char>(std::tolower(static_cast<unsigned char>(ch))));
    }
  }
  return out;
}

}  // namespace

SOECPAtomSpec parse_so_ecp_spec(const std::string& text, const std::string& target_symbol) {
  SOECPAtomSpec out;
  out.symbol = target_symbol;
  const std::string canon_target = target_symbol.empty() ? std::string{} : canon_elem_sym_rel(target_symbol);

  std::istringstream iss(text);
  std::string line;
  bool in_so_section = false;
  bool active_elem = canon_target.empty();
  int cur_l = -1;
  bool cur_is_so = false;

  while (std::getline(iss, line)) {
    const auto hash_pos = line.find('#');
    if (hash_pos != std::string::npos)
      line = line.substr(0, hash_pos);
    std::istringstream ls(line);
    std::vector<std::string> toks;
    std::string tk;
    while (ls >> tk)
      toks.push_back(tk);
    if (toks.empty())
      continue;

    const std::string t0 = lower_trim_rel(toks[0]);
    if (t0 == "ecp") {
      in_so_section = false;
      continue;
    }
    if (t0 == "so") {
      in_so_section = true;
      continue;
    }
    if (t0 == "end")
      break;

    if (toks.size() >= 3 && lower_trim_rel(toks[1]) == "nelec") {
      const std::string sym = canon_elem_sym_rel(toks[0]);
      active_elem = canon_target.empty() || (sym == canon_target);
      if (active_elem) {
        out.symbol = sym;
        out.core_electrons = std::stoi(toks[2]);
      }
      continue;
    }

    if (toks.size() >= 2 && !std::isdigit(static_cast<unsigned char>(toks[0][0])) && toks[0][0] != '-' &&
        toks[0][0] != '+') {
      const std::string sym = canon_elem_sym_rel(toks[0]);
      active_elem = canon_target.empty() || (sym == canon_target);
      if (!active_elem)
        continue;
      if (out.symbol.empty())
        out.symbol = sym;
      const int lm = parse_ang_mom_letter(toks[1]);
      if (lm >= -1) {
        cur_l = lm;
        cur_is_so = in_so_section || (toks.size() >= 3 && lower_trim_rel(toks[2]) == "so");
        if (cur_l > out.l_max)
          out.l_max = cur_l;
      }
      continue;
    }

    if (!active_elem)
      continue;
    // Primitive line: `n  alpha  c_arep  [c_sorep]`
    if (toks.size() >= 3) {
      char* endp = nullptr;
      const long n_pow = std::strtol(toks[0].c_str(), &endp, 10);
      if (endp != toks[0].c_str() && *endp == '\0') {
        for (auto& s : toks) {
          std::replace(s.begin(), s.end(), 'D', 'E');
          std::replace(s.begin(), s.end(), 'd', 'e');
        }
        const double alpha = std::strtod(toks[1].c_str(), nullptr);
        const double c1 = std::strtod(toks[2].c_str(), nullptr);
        if (cur_is_so) {
          if (cur_l >= 1 && c1 != 0.0) {
            out.terms.push_back(SOECPPrimitive{cur_l, true, static_cast<int>(n_pow), alpha, c1});
          }
        } else {
          if (c1 != 0.0) {
            out.terms.push_back(SOECPPrimitive{cur_l, false, static_cast<int>(n_pow), alpha, c1});
          }
          if (toks.size() >= 4 && cur_l >= 1) {
            const double c_so = std::strtod(toks[3].c_str(), nullptr);
            if (c_so != 0.0) {
              out.terms.push_back(SOECPPrimitive{cur_l, true, static_cast<int>(n_pow), alpha, c_so});
            }
          }
        }
      }
    }
  }
  return out;
}

QuadratureRule get_so_ecp_quadrature_rule(int quad_points) {
  if (quad_points <= 6)
    return get_quadrature_rule("octahedron-6");
  if (quad_points == 12)
    return get_quadrature_rule("icosahedron-12");
  if (quad_points == 14)
    return get_quadrature_rule("lebedev-14");
  if (quad_points == 24)
    return get_quadrature_rule("spherical-24");
  if (quad_points == 26)
    return get_quadrature_rule("lebedev-26");
  if (quad_points == 38)
    return get_quadrature_rule("lebedev-38");
  if (quad_points == 50)
    return get_quadrature_rule("lebedev-50");
  try {
    return get_quadrature_rule("lebedev-" + std::to_string(quad_points));
  } catch (...) {
    return get_quadrature_rule("lebedev-50");
  }
}

SOECPEvaluator::SOECPEvaluator(const SystemSpec& eff_sys,
                               const std::vector<const SOECPAtomSpec*>& atom_specs,
                               const SOECPOptions& opts)
    : eff_sys_(eff_sys), opts_(opts) {
  if (opts_.marginalize_spins && opts_.marginal_spin_max_electrons > kMaxMarginalSpinElectrons) {
    throw std::invalid_argument("SOECPEvaluator: marginal_spin_max_electrons exceeds kMaxMarginalSpinElectrons (20)");
  }
  rule_ = get_so_ecp_quadrature_rule(opts_.quad_points);
  obs_rule_ = get_so_ecp_quadrature_rule(std::max(opts_.quad_points, 38));

  for (std::size_t ia = 0; ia < eff_sys_.atoms.size() && ia < atom_specs.size(); ++ia) {
    const SOECPAtomSpec* sp = atom_specs[ia];
    if (sp == nullptr)
      continue;
    int l_max = 0;
    bool has_nl = false;
    for (const auto& t : sp->terms) {
      if (t.l >= 0 && t.coeff != 0.0) {
        has_nl = true;
        if (t.l > l_max)
          l_max = t.l;
      }
    }
    if (!has_nl)
      continue;
    if (l_max >= kMaxSoEcpL) {
      throw std::invalid_argument("SOECPEvaluator: ECP angular momentum l_max >= kMaxSoEcpL (16)");
    }

    SOECPAtomEntry ent;
    ent.atom_idx = ia;
    ent.l_max = l_max;
    ent.arep_channels.resize(static_cast<std::size_t>(l_max + 1));
    ent.sorep_channels.resize(static_cast<std::size_t>(l_max + 1));
    for (const auto& t : sp->terms) {
      if (t.l < 0 || t.coeff == 0.0)
        continue;
      if (t.is_so) {
        if (t.l >= 1)
          ent.sorep_channels[static_cast<std::size_t>(t.l)].push_back(t);
      } else {
        ent.arep_channels[static_cast<std::size_t>(t.l)].push_back(t);
      }
    }

    double r_cut = 0.0;
    for (int step = 4000; step >= 1; --step) {
      const double r = 20.0 * static_cast<double>(step) / 4000.0;
      const double r2 = r * r;
      double vmax = 0.0;
      for (int l = 0; l <= l_max; ++l) {
        vmax = std::max(vmax, std::abs(eval_so_ecp_channel(ent.arep_channels[static_cast<std::size_t>(l)], r, r2)));
        vmax = std::max(vmax, std::abs(eval_so_ecp_channel(ent.sorep_channels[static_cast<std::size_t>(l)], r, r2)));
      }
      if (vmax > opts_.cutoff_tol) {
        r_cut = std::min(20.0, r + 0.02);
        break;
      }
    }
    ent.r_cut = std::max(r_cut, 1.0);
    entries_.push_back(std::move(ent));
  }
}

namespace {

inline void legendre_p_and_deriv(int l_max, double x, double* p_out, double* dp_out) noexcept {
  p_out[0] = 1.0;
  dp_out[0] = 0.0;
  if (l_max <= 0)
    return;
  p_out[1] = x;
  dp_out[1] = 1.0;
  for (int l = 2; l <= l_max; ++l) {
    p_out[l] = ((2 * l - 1) * x * p_out[l - 1] - (l - 1) * p_out[l - 2]) / static_cast<double>(l);
    dp_out[l] = x * dp_out[l - 1] + static_cast<double>(l) * p_out[l - 1];
  }
}

}  // namespace

std::complex<double> SOECPEvaluator::eval_nonlocal(const SpinorCapableWavefunction& wf,
                                                   core::ConstMatrixView R_ne3,
                                                   const double* spins_override,
                                                   core::PCG64& rng,
                                                   core::Arena& arena,
                                                   bool sorep_only,
                                                   bool use_obs_grid,
                                                   const double* fixed_so3_rotations) const {
  if (!active())
    return {0.0, 0.0};
  const std::size_t ne = eff_sys_.num_electrons();
  const std::size_t K = wf.effective_determinants();
  const std::size_t knn = K * ne * ne;
  const double* spins = (spins_override != nullptr) ? spins_override : wf.current_spins().data();
  const core::ConstMatrixView R3(R_ne3.data(), ne, 3);

  const QuadratureRule& qrule = use_obs_grid ? obs_rule_ : rule_;
  const std::size_t nq = qrule.num_points();
  const bool do_rot = (!use_obs_grid) && opts_.random_rotation;

  core::ArenaScope scope(arena);
  core::MatrixView<double> r_trial = core::make_arena_matrix<double>(arena, ne, 3, false);
  std::memcpy(r_trial.data(), R_ne3.data(), ne * 3 * sizeof(double));

  if (opts_.marginalize_spins && !wf.is_continuous_spin() &&
      opts_.marginal_spin_max_electrons > kMaxMarginalSpinElectrons) {
    throw std::invalid_argument(
        "SOECPEvaluator::eval_nonlocal: marginal_spin_max_electrons exceeds kMaxMarginalSpinElectrons (20)");
  }
  const bool do_marg = opts_.marginalize_spins && !wf.is_continuous_spin() && wf.has_spin_free_components() &&
                       ne >= 1 && static_cast<int>(ne) <= opts_.marginal_spin_max_electrons &&
                       ne <= static_cast<std::size_t>(kMaxMarginalSpinElectrons);

  // Base evaluation at R:
  double* comp_base = wf.has_spin_free_components() ? arena.alloc<double>(4 * knn) : nullptr;
  if (comp_base != nullptr) {
    wf.eval_spinor_components_primal(R_ne3, comp_base, arena);
  }

  auto eval_spin_psi_from_comp = [&](const double* comp_ptr, core::ConstMatrixView pos_v,
                                     const double* s_vec) -> PsiVal {
    if (comp_ptr == nullptr)
      return wf.eval_log_psi_with_spins(pos_v, s_vec, arena);
    core::ArenaScope sub(arena);
    const double* u_re = comp_ptr + 0 * knn;
    const double* u_im = comp_ptr + 1 * knn;
    const double* d_re = comp_ptr + 2 * knn;
    const double* d_im = comp_ptr + 3 * knn;
    cdouble* A_all = arena.alloc<cdouble>(knn);
    cdouble* alpha = arena.alloc<cdouble>(K);
    for (std::size_t k = 0; k < K; ++k) {
      for (std::size_t i = 0; i < ne; ++i) {
        const cdouble cu = wf.is_continuous_spin() ? std::polar(1.0, s_vec[i]) : cdouble(0.5 * (1.0 + s_vec[i]), 0.0);
        const cdouble cd = wf.is_continuous_spin() ? std::polar(1.0, -s_vec[i]) : cdouble(0.5 * (1.0 - s_vec[i]), 0.0);
        for (std::size_t m = 0; m < ne; ++m) {
          const std::size_t idx = (k * ne + i) * ne + m;
          A_all[idx] = cu * cdouble(u_re[idx], u_im[idx]) + cd * cdouble(d_re[idx], d_im[idx]);
        }
      }
    }
    PsiVal pv = compute_spinor_det_weights_and_inv(K, ne, A_all, alpha, nullptr, arena);
    if (std::isfinite(pv.log_abs)) {
      pv.log_abs += wf.eval_spinor_jastrow(pos_v, s_vec, nullptr, nullptr, nullptr, arena) +
                    wf.eval_spinor_singularity(pos_v, nullptr, nullptr, nullptr);
    }
    return pv;
  };

  if (do_marg) {
    const std::size_t n_cfg = static_cast<std::size_t>(std::uint64_t{1} << ne);
    PsiVal* pv_base = arena.alloc<PsiVal>(n_cfg);
    double max_la = -std::numeric_limits<double>::infinity();
    double* s_vec = arena.alloc_zero<double>(ne);
    for (std::size_t m = 0; m < n_cfg; ++m) {
      for (std::size_t i = 0; i < ne; ++i)
        s_vec[i] = ((m >> (ne - 1 - i)) & 1U) ? -1.0 : 1.0;
      pv_base[m] = eval_spin_psi_from_comp(comp_base, R_ne3, s_vec);
      if (std::isfinite(pv_base[m].log_abs) && pv_base[m].log_abs > max_la) {
        max_la = pv_base[m].log_abs;
      }
    }
    if (!std::isfinite(max_la))
      return {0.0, 0.0};
    cdouble* psi0_m = arena.alloc<cdouble>(n_cfg);
    double denom = 0.0;
    for (std::size_t m = 0; m < n_cfg; ++m) {
      psi0_m[m] = std::isfinite(pv_base[m].log_abs)
                      ? std::polar(std::exp(pv_base[m].log_abs - max_la), pv_base[m].sign_or_phase)
                      : cdouble(0.0, 0.0);
      denom += std::norm(psi0_m[m]);
    }
    if (!(denom > 0.0))
      return {0.0, 0.0};

    cdouble total_num{0.0, 0.0};
    double* comp_q = arena.alloc<double>(4 * knn);
    cdouble* psiq_m = arena.alloc<cdouble>(n_cfg);
    double p_leg[kMaxSoEcpL]{}, dp_leg[kMaxSoEcpL]{}, v_sc[kMaxSoEcpL]{}, v_so[kMaxSoEcpL]{};

    for (std::size_t ie = 0; ie < ne; ++ie) {
      const std::size_t bit_i = (std::size_t(1) << (ne - 1 - ie));
      const double rx = R3(ie, 0), ry = R3(ie, 1), rz = R3(ie, 2);
      for (std::size_t ea = 0; ea < entries_.size(); ++ea) {
        const auto& ent = entries_[ea];
        if (ent.l_max < 0 || ent.l_max >= kMaxSoEcpL) {
          throw std::invalid_argument("SOECPEvaluator::eval_nonlocal: ent.l_max out of range");
        }
        const auto& ac = eff_sys_.atoms[ent.atom_idx].coords;
        const double dx = rx - ac[0], dy = ry - ac[1], dz = rz - ac[2];
        const double r2 = dx * dx + dy * dy + dz * dz;
        const double r = std::sqrt(r2);
        double rot[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
        if (fixed_so3_rotations != nullptr) {
          std::memcpy(rot, fixed_so3_rotations + (ie * entries_.size() + ea) * 9, 9 * sizeof(double));
        } else if (do_rot) {
          // Match `so_ecp.py`: draw rotation for every `(ie, ea)` pair consistently
          sample_so3_quaternion(rng, rot);
        }
        if (r >= ent.r_cut || r < 1e-12)
          continue;

        double max_ch = 0.0;
        for (int l = 0; l <= ent.l_max; ++l) {
          v_sc[l] = sorep_only ? 0.0 : eval_so_ecp_channel(ent.arep_channels[l], r, r2);
          v_so[l] = (l >= 1) ? eval_so_ecp_channel(ent.sorep_channels[l], r, r2) : 0.0;
          max_ch = std::max(max_ch, std::max(std::abs(v_sc[l]), std::abs(v_so[l])));
        }
        if (max_ch <= opts_.cutoff_tol)
          continue;

        const double rh[3] = {dx / r, dy / r, dz / r};
        for (std::size_t q = 0; q < nq; ++q) {
          const double* qp = qrule.points.matrix_view().row_ptr(q);
          const double om[3] = {rot[0] * qp[0] + rot[1] * qp[1] + rot[2] * qp[2],
                                rot[3] * qp[0] + rot[4] * qp[1] + rot[5] * qp[2],
                                rot[6] * qp[0] + rot[7] * qp[1] + rot[8] * qp[2]};
          const double cos_t = std::clamp(om[0] * rh[0] + om[1] * rh[1] + om[2] * rh[2], -1.0, 1.0);
          legendre_p_and_deriv(ent.l_max, cos_t, p_leg, dp_leg);

          double k_sc = 0.0, k_so = 0.0;
          for (int l = 0; l <= ent.l_max; ++l) {
            k_sc += (2.0 * l + 1.0) * v_sc[l] * p_leg[l];
            if (l >= 1)
              k_so += 0.5 * (2.0 * l + 1.0) * v_so[l] * dp_leg[l];
          }
          k_sc *= qrule.weights[q];
          k_so *= qrule.weights[q];

          r_trial(ie, 0) = ac[0] + r * om[0];
          r_trial(ie, 1) = ac[1] + r * om[1];
          r_trial(ie, 2) = ac[2] + r * om[2];
          wf.eval_spinor_components_primal(r_trial, comp_q, arena);

          for (std::size_t m = 0; m < n_cfg; ++m) {
            for (std::size_t i = 0; i < ne; ++i)
              s_vec[i] = ((m >> (ne - 1 - i)) & 1U) ? -1.0 : 1.0;
            const PsiVal pvq = eval_spin_psi_from_comp(comp_q, r_trial, s_vec);
            psiq_m[m] = std::isfinite(pvq.log_abs) ? std::polar(std::exp(pvq.log_abs - max_la), pvq.sign_or_phase)
                                                   : cdouble(0.0, 0.0);
          }

          // w_q = om x r_hat (`so_ecp.py:424`):
          const double wq[3] = {om[1] * rh[2] - om[2] * rh[1], om[2] * rh[0] - om[0] * rh[2],
                                om[0] * rh[1] - om[1] * rh[0]};
          for (std::size_t m = 0; m < n_cfg; ++m) {
            const double si = ((m & bit_i) != 0) ? -1.0 : 1.0;
            const cdouble p_same = psiq_m[m];
            const cdouble p_flip = psiq_m[m ^ bit_i];
            total_num +=
                std::conj(psi0_m[m]) *
                (k_sc * p_same + k_so * (cdouble(0.0, si * wq[2]) * p_same + cdouble(si * wq[1], wq[0]) * p_flip));
          }
        }
        r_trial(ie, 0) = rx;
        r_trial(ie, 1) = ry;
        r_trial(ie, 2) = rz;
      }
    }
    return total_num / denom;
  }

  // Single-spin path (`has_spin_free_components` evaluates `same` and `flip` from 1 `comp_q` pass!):
  const PsiVal psi0 = eval_spin_psi_from_comp(comp_base, R_ne3, spins);
  if (!std::isfinite(psi0.log_abs))
    return {0.0, 0.0};

  cdouble total_vnl{0.0, 0.0};
  double* comp_q = wf.has_spin_free_components() ? arena.alloc<double>(4 * knn) : nullptr;
  double* s_flip = arena.alloc<double>(ne);
  std::memcpy(s_flip, spins, ne * sizeof(double));
  double p_leg[kMaxSoEcpL]{}, dp_leg[kMaxSoEcpL]{}, v_sc[kMaxSoEcpL]{}, v_so[kMaxSoEcpL]{};

  for (std::size_t ie = 0; ie < ne; ++ie) {
    const double si = spins[ie];
    const double rx = R3(ie, 0), ry = R3(ie, 1), rz = R3(ie, 2);
    for (std::size_t ea = 0; ea < entries_.size(); ++ea) {
      const auto& ent = entries_[ea];
      if (ent.l_max < 0 || ent.l_max >= kMaxSoEcpL) {
        throw std::invalid_argument("SOECPEvaluator::eval_nonlocal: ent.l_max out of range");
      }
      const auto& ac = eff_sys_.atoms[ent.atom_idx].coords;
      const double dx = rx - ac[0], dy = ry - ac[1], dz = rz - ac[2];
      const double r2 = dx * dx + dy * dy + dz * dz;
      const double r = std::sqrt(r2);
      double rot[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
      if (fixed_so3_rotations != nullptr) {
        std::memcpy(rot, fixed_so3_rotations + (ie * entries_.size() + ea) * 9, 9 * sizeof(double));
      } else if (do_rot) {
        sample_so3_quaternion(rng, rot);
      }
      if (r >= ent.r_cut || r < 1e-12)
        continue;

      double max_ch = 0.0;
      for (int l = 0; l <= ent.l_max; ++l) {
        v_sc[l] = sorep_only ? 0.0 : eval_so_ecp_channel(ent.arep_channels[l], r, r2);
        v_so[l] = (l >= 1) ? eval_so_ecp_channel(ent.sorep_channels[l], r, r2) : 0.0;
        max_ch = std::max(max_ch, std::max(std::abs(v_sc[l]), std::abs(v_so[l])));
      }
      if (max_ch <= opts_.cutoff_tol)
        continue;

      const double rh[3] = {dx / r, dy / r, dz / r};
      for (std::size_t q = 0; q < nq; ++q) {
        const double* qp = qrule.points.matrix_view().row_ptr(q);
        const double om[3] = {rot[0] * qp[0] + rot[1] * qp[1] + rot[2] * qp[2],
                              rot[3] * qp[0] + rot[4] * qp[1] + rot[5] * qp[2],
                              rot[6] * qp[0] + rot[7] * qp[1] + rot[8] * qp[2]};
        const double cos_t = std::clamp(om[0] * rh[0] + om[1] * rh[1] + om[2] * rh[2], -1.0, 1.0);
        legendre_p_and_deriv(ent.l_max, cos_t, p_leg, dp_leg);

        double k_sc = 0.0, k_so = 0.0;
        for (int l = 0; l <= ent.l_max; ++l) {
          k_sc += (2.0 * l + 1.0) * v_sc[l] * p_leg[l];
          if (l >= 1)
            k_so += 0.5 * (2.0 * l + 1.0) * v_so[l] * dp_leg[l];
        }
        k_sc *= qrule.weights[q];
        k_so *= qrule.weights[q];

        r_trial(ie, 0) = ac[0] + r * om[0];
        r_trial(ie, 1) = ac[1] + r * om[1];
        r_trial(ie, 2) = ac[2] + r * om[2];

        if (comp_q != nullptr) {
          wf.eval_spinor_components_primal(r_trial, comp_q, arena);
        }
        const PsiVal pv_same = eval_spin_psi_from_comp(comp_q, r_trial, spins);
        const cdouble rho_same = std::isfinite(pv_same.log_abs)
                                     ? std::polar(std::exp(std::min(pv_same.log_abs - psi0.log_abs, 50.0)),
                                                  pv_same.sign_or_phase - psi0.sign_or_phase)
                                     : cdouble(0.0, 0.0);

        cdouble rho_flip{0.0, 0.0};
        if (std::abs(k_so) > 0.0) {
          s_flip[ie] = wf.is_continuous_spin() ? (spins[ie] + 0.5 * kPi) : (-spins[ie]);
          const PsiVal pv_flip = eval_spin_psi_from_comp(comp_q, r_trial, s_flip);
          s_flip[ie] = spins[ie];
          if (std::isfinite(pv_flip.log_abs)) {
            rho_flip = std::polar(std::exp(std::min(pv_flip.log_abs - psi0.log_abs, 50.0)),
                                  pv_flip.sign_or_phase - psi0.sign_or_phase);
          }
        }

        const double wq[3] = {om[1] * rh[2] - om[2] * rh[1], om[2] * rh[0] - om[0] * rh[2],
                              om[0] * rh[1] - om[1] * rh[0]};
        total_vnl +=
            k_sc * rho_same + k_so * (cdouble(0.0, si * wq[2]) * rho_same + cdouble(si * wq[1], wq[0]) * rho_flip);
      }
      r_trial(ie, 0) = rx;
      r_trial(ie, 1) = ry;
      r_trial(ie, 2) = rz;
    }
  }
  return total_vnl;
}

SpinOrbitObservableResult SOECPEvaluator::eval_spin_orbit_observable(const SpinorCapableWavefunction& wf,
                                                                     core::ConstMatrixView R_ne3,
                                                                     const double* spins_override,
                                                                     const std::array<double, 3>& center,
                                                                     core::Arena& arena) const {
  SpinOrbitObservableResult out{};
  core::PCG64 dummy_rng(0ULL);
  out.e_so = eval_nonlocal(wf, R_ne3, spins_override, dummy_rng, arena,
                           /*sorep_only=*/true, /*use_obs_grid=*/true)
                 .real();

  const std::size_t ne = eff_sys_.num_electrons();
  const std::size_t D = 3 * ne;
  const double* spins = (spins_override != nullptr) ? spins_override : wf.current_spins().data();
  const core::ConstMatrixView R3(R_ne3.data(), ne, 3);

  core::ArenaScope scope(arena);
  double* gre = arena.alloc<double>(D);
  double* gim = arena.alloc<double>(D);
  wf.eval_jet_with_spins(R_ne3, spins, gre, gim, arena, nullptr);

  cdouble lz{0.0, 0.0};
  double sz = 0.0;
  for (std::size_t i = 0; i < ne; ++i) {
    const double xr = R3(i, 0) - center[0];
    const double yr = R3(i, 1) - center[1];
    lz += cdouble(0.0, -1.0) *
          (xr * cdouble(gre[3 * i + 1], gim[3 * i + 1]) - yr * cdouble(gre[3 * i + 0], gim[3 * i + 0]));
    sz += 0.5 * spins[i];
  }
  out.sz = sz;
  out.lz = lz.real();
  out.jz = out.lz + out.sz;
  return out;
}

void eval_spinor_ghf_slater_matrix(const SpinorGhfSpec& spec,
                                   core::ConstMatrixView R_ne3,
                                   const double* spins,
                                   bool continuous_spin,
                                   double* target_re_n_x_n_out,
                                   double* target_im_n_x_n_out,
                                   PsiVal* psi_out,
                                   core::Arena& arena) {
  const std::size_t ne = spec.system.num_electrons();
  const std::size_t nao = spec.basis.num_ao();
  if (!spec.valid() || ne == 0 || nao == 0) {
    if (target_re_n_x_n_out != nullptr)
      std::memset(target_re_n_x_n_out, 0, ne * ne * sizeof(double));
    if (target_im_n_x_n_out != nullptr)
      std::memset(target_im_n_x_n_out, 0, ne * ne * sizeof(double));
    if (psi_out != nullptr)
      *psi_out = PsiVal{0.0, -std::numeric_limits<double>::infinity(), true};
    return;
  }

  core::ArenaScope scope(arena);
  core::ConstMatrixView R3(R_ne3.data(), ne, 3);
  core::MatrixView<double> ao = core::make_arena_matrix<double>(arena, ne, nao, false);
  spec.basis.eval_ao_batch(R3, ao);

  const bool has_im =
      (spec.mo_coeff_im.rank() == 2 && spec.mo_coeff_im.dim(0) == 2 * nao && spec.mo_coeff_im.dim(1) == ne);
  const double* cr_up = spec.mo_coeff_re.data();
  const double* cr_dn = spec.mo_coeff_re.data() + nao * ne;
  const double* ci_up = has_im ? spec.mo_coeff_im.data() : nullptr;
  const double* ci_dn = has_im ? (spec.mo_coeff_im.data() + nao * ne) : nullptr;

  cdouble* mat = arena.alloc<cdouble>(ne * ne);
  for (std::size_t i = 0; i < ne; ++i) {
    const double sp = (spins != nullptr) ? spins[i] : 1.0;
    const cdouble cu = continuous_spin ? std::polar(1.0, sp) : cdouble(0.5 * (1.0 + sp), 0.0);
    const cdouble cd = continuous_spin ? std::polar(1.0, -sp) : cdouble(0.5 * (1.0 - sp), 0.0);
    const double* ao_i = ao.row_ptr(i);
    for (std::size_t j = 0; j < ne; ++j) {
      double ur = 0.0, ui = 0.0, dr = 0.0, di = 0.0;
      for (std::size_t mu = 0; mu < nao; ++mu) {
        const double chi = ao_i[mu];
        ur += chi * cr_up[mu * ne + j];
        dr += chi * cr_dn[mu * ne + j];
        if (has_im) {
          ui += chi * ci_up[mu * ne + j];
          di += chi * ci_dn[mu * ne + j];
        }
      }
      const cdouble val = cu * cdouble(ur, ui) + cd * cdouble(dr, di);
      mat[i * ne + j] = val;
      if (target_re_n_x_n_out != nullptr)
        target_re_n_x_n_out[i * ne + j] = val.real();
      if (target_im_n_x_n_out != nullptr)
        target_im_n_x_n_out[i * ne + j] = val.imag();
    }
  }

  if (psi_out != nullptr) {
    const auto sd = complex_slogdet_and_inv(ne, mat, nullptr, arena);
    if (sd.singular || !std::isfinite(sd.logabs)) {
      *psi_out = PsiVal{0.0, -std::numeric_limits<double>::infinity(), true};
    } else {
      *psi_out = PsiVal{std::arg(sd.phase_unit), sd.logabs, true};
    }
  }
}

}  // namespace ferminet::ham
