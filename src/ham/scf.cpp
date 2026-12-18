#include "ferminet/ham/scf.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstring>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <tuple>

#include "ferminet/core/jet.hpp"
#include "ferminet/core/linalg.hpp"

namespace ferminet::ham {

void generate_scf_excitations(int n_alpha,
                              int n_beta,
                              int n_mo_alpha,
                              int n_mo_beta,
                              const std::vector<double>& mo_energy_alpha,
                              const std::vector<double>& mo_energy_beta,
                              std::size_t max_dets,
                              bool ordered,
                              core::PCG64& rng,
                              std::vector<int>& occ_alpha_out,
                              std::vector<int>& occ_beta_out) {
  if (max_dets == 0) {
    occ_alpha_out.clear();
    occ_beta_out.clear();
    return;
  }

  struct DetCandidate {
    double energy = 0.0;
    std::vector<int> occ_a;
    std::vector<int> occ_b;
  };

  std::vector<int> base_a(static_cast<std::size_t>(n_alpha));
  std::vector<int> base_b(static_cast<std::size_t>(n_beta));
  std::iota(base_a.begin(), base_a.end(), 0);
  std::iota(base_b.begin(), base_b.end(), 0);

  auto calc_energy = [&](const std::vector<int>& oa, const std::vector<int>& ob) {
    double e = 0.0;
    for (int i : oa) {
      e += (static_cast<std::size_t>(i) < mo_energy_alpha.size())
               ? mo_energy_alpha[static_cast<std::size_t>(i)]
               : static_cast<double>(i);
    }
    for (int i : ob) {
      e += (static_cast<std::size_t>(i) < mo_energy_beta.size())
               ? mo_energy_beta[static_cast<std::size_t>(i)]
               : static_cast<double>(i);
    }
    return e;
  };

  std::vector<DetCandidate> cands;
  cands.push_back(DetCandidate{calc_energy(base_a, base_b), base_a, base_b});

  if (ordered) {
    // Ground + single excitations (alpha and beta) + opposite-spin/same-spin double excitations
    for (int i = 0; i < n_alpha; ++i) {
      for (int a = n_alpha; a < n_mo_alpha; ++a) {
        auto oa = base_a;
        oa[static_cast<std::size_t>(i)] = a;
        std::sort(oa.begin(), oa.end());
        cands.push_back(DetCandidate{calc_energy(oa, base_b), std::move(oa), base_b});
      }
    }
    for (int j = 0; j < n_beta; ++j) {
      for (int b = n_beta; b < n_mo_beta; ++b) {
        auto ob = base_b;
        ob[static_cast<std::size_t>(j)] = b;
        std::sort(ob.begin(), ob.end());
        cands.push_back(DetCandidate{calc_energy(base_a, ob), base_a, std::move(ob)});
      }
    }
    for (int i = 0; i < n_alpha; ++i) {
      for (int a = n_alpha; a < n_mo_alpha; ++a) {
        auto oa = base_a;
        oa[static_cast<std::size_t>(i)] = a;
        std::sort(oa.begin(), oa.end());
        for (int j = 0; j < n_beta; ++j) {
          for (int b = n_beta; b < n_mo_beta; ++b) {
            auto ob = base_b;
            ob[static_cast<std::size_t>(j)] = b;
            std::sort(ob.begin(), ob.end());
            cands.push_back(DetCandidate{calc_energy(oa, ob), oa, std::move(ob)});
          }
        }
      }
    }
    // Same-spin alpha-alpha double excitations
    for (int i1 = 0; i1 < n_alpha; ++i1) {
      for (int i2 = i1 + 1; i2 < n_alpha; ++i2) {
        for (int a1 = n_alpha; a1 < n_mo_alpha; ++a1) {
          for (int a2 = a1 + 1; a2 < n_mo_alpha; ++a2) {
            auto oa = base_a;
            oa[static_cast<std::size_t>(i1)] = a1;
            oa[static_cast<std::size_t>(i2)] = a2;
            std::sort(oa.begin(), oa.end());
            cands.push_back(DetCandidate{calc_energy(oa, base_b), std::move(oa), base_b});
          }
        }
      }
    }
    // Same-spin beta-beta double excitations
    for (int j1 = 0; j1 < n_beta; ++j1) {
      for (int j2 = j1 + 1; j2 < n_beta; ++j2) {
        for (int b1 = n_beta; b1 < n_mo_beta; ++b1) {
          for (int b2 = b1 + 1; b2 < n_mo_beta; ++b2) {
            auto ob = base_b;
            ob[static_cast<std::size_t>(j1)] = b1;
            ob[static_cast<std::size_t>(j2)] = b2;
            std::sort(ob.begin(), ob.end());
            cands.push_back(DetCandidate{calc_energy(base_a, ob), base_a, std::move(ob)});
          }
        }
      }
    }
    std::stable_sort(cands.begin(), cands.end(),
                     [](const DetCandidate& x, const DetCandidate& y) { return x.energy < y.energy; });
    if (cands.size() > max_dets) {
      cands.resize(max_dets);
    }
  } else {
    // Random spin-preserving single excitations from ground determinant
    std::size_t attempts = 0;
    while (cands.size() < max_dets && attempts < max_dets * 16 + 32) {
      ++attempts;
      auto oa = base_a;
      auto ob = base_b;
      const bool flip_alpha = (n_alpha > 0 && n_mo_alpha > n_alpha) &&
                              ((n_beta == 0 || n_mo_beta <= n_beta) || rng.uniform_01() < 0.5);
      if (flip_alpha) {
        const int occ_i = static_cast<int>(rng.bounded_u64(static_cast<std::uint64_t>(n_alpha)));
        const int virt_a = n_alpha + static_cast<int>(
                                         rng.bounded_u64(static_cast<std::uint64_t>(n_mo_alpha - n_alpha)));
        oa[static_cast<std::size_t>(occ_i)] = virt_a;
        std::sort(oa.begin(), oa.end());
      } else if (n_beta > 0 && n_mo_beta > n_beta) {
        const int occ_j = static_cast<int>(rng.bounded_u64(static_cast<std::uint64_t>(n_beta)));
        const int virt_b = n_beta + static_cast<int>(
                                        rng.bounded_u64(static_cast<std::uint64_t>(n_mo_beta - n_beta)));
        ob[static_cast<std::size_t>(occ_j)] = virt_b;
        std::sort(ob.begin(), ob.end());
      } else {
        break;
      }
      bool dup = false;
      for (const auto& ex : cands) {
        if (ex.occ_a == oa && ex.occ_b == ob) {
          dup = true;
          break;
        }
      }
      if (!dup) {
        cands.push_back(DetCandidate{calc_energy(oa, ob), std::move(oa), std::move(ob)});
      }
    }
  }

  occ_alpha_out.clear();
  occ_beta_out.clear();
  occ_alpha_out.reserve(cands.size() * static_cast<std::size_t>(n_alpha));
  occ_beta_out.reserve(cands.size() * static_cast<std::size_t>(n_beta));
  for (const auto& c : cands) {
    occ_alpha_out.insert(occ_alpha_out.end(), c.occ_a.begin(), c.occ_a.end());
    occ_beta_out.insert(occ_beta_out.end(), c.occ_b.begin(), c.occ_b.end());
  }
}

MultiStatePretrainPlan build_multistate_pretrain_plan(const ScfSpec& spec,
                                                      std::size_t target_states,
                                                      std::size_t net_dets,
                                                      bool allow_multidet_per_state) {
  const std::size_t S = std::max<std::size_t>(1, target_states);
  const std::size_t K = std::max<std::size_t>(1, spec.num_dets);
  const std::size_t ne = std::max<std::size_t>(1, spec.system.num_electrons());
  const bool has_state_ci =
      (spec.num_states >= S && spec.ci_weights.size() >= S * K);

  // Check whether any state has >= 2 significant CI determinants (true CISD / CASCI multi-det state).
  bool any_multidet_state = false;
  if (allow_multidet_per_state && net_dets >= 2 && has_state_ci && K >= 2) {
    for (std::size_t s = 0; s < S; ++s) {
      const double* cw = spec.ci_weights.data() + s * K;
      double max_c = 0.0;
      for (std::size_t k = 0; k < K; ++k) max_c = std::max(max_c, std::abs(cw[k]));
      if (max_c <= 0.0) continue;
      std::size_t n_sig = 0;
      for (std::size_t k = 0; k < K; ++k) {
        if (std::abs(cw[k]) >= 1.0e-3 * max_c) ++n_sig;
      }
      if (n_sig >= 2) {
        any_multidet_state = true;
        break;
      }
    }
  }

  MultiStatePretrainPlan plan;
  plan.num_states = S;

  if (any_multidet_state) {
    plan.kdet_per_state = net_dets;
    plan.multi_det_per_state = true;
    plan.det_indices.assign(S * net_dets, 0);
    plan.orb_scales.assign(S * net_dets, 1.0);
    plan.col0_signs.assign(S * net_dets, 1.0);
    const double inv_ne = 1.0 / static_cast<double>(ne);

    for (std::size_t s = 0; s < S; ++s) {
      const double* cw = spec.ci_weights.data() + s * K;
      double max_c = 0.0;
      for (std::size_t k = 0; k < K; ++k) max_c = std::max(max_c, std::abs(cw[k]));
      std::vector<std::pair<double, std::size_t>> active;
      for (std::size_t k = 0; k < K; ++k) {
        if (max_c > 0.0 && std::abs(cw[k]) >= 1.0e-3 * max_c) {
          active.emplace_back(cw[k], k);
        }
      }
      if (active.empty()) {
        active.emplace_back(1.0, std::min(s, K - 1));
      }
      std::stable_sort(active.begin(), active.end(), [](const auto& a, const auto& b) {
        return std::abs(a.first) > std::abs(b.first);
      });
      const std::size_t M = std::min(net_dets, active.size());
      std::vector<std::size_t> counts(M, 0);
      for (std::size_t j = 0; j < net_dets; ++j) {
        ++counts[j % M];
      }
      double max_eff = 0.0;
      std::vector<double> w_eff(M, 0.0);
      for (std::size_t m = 0; m < M; ++m) {
        w_eff[m] = active[m].first / static_cast<double>(counts[m]);
        max_eff = std::max(max_eff, std::abs(w_eff[m]));
      }
      if (max_eff <= 0.0) max_eff = 1.0;

      for (std::size_t j = 0; j < net_dets; ++j) {
        const std::size_t m = j % M;
        const double w_rel = w_eff[m] / max_eff;
        const std::size_t slot = s * net_dets + j;
        plan.det_indices[slot] = active[m].second;
        plan.orb_scales[slot] = (M > 1) ? std::pow(std::max(std::abs(w_rel), 1.0e-12), inv_ne) : 1.0;
        plan.col0_signs[slot] = (M > 1 && w_rel < 0.0) ? -1.0 : 1.0;
      }
    }
    return plan;
  }

  // Single target determinant per state (`kdet_per_state == 1`) with greedy distinct assignment
  // so states sharing equal-weight determinants (e.g. singlet/triplet pairs) span the exact subspace.
  plan.kdet_per_state = 1;
  plan.multi_det_per_state = false;
  plan.det_indices.assign(S, 0);
  plan.orb_scales.assign(S, 1.0);
  plan.col0_signs.assign(S, 1.0);

  if (has_state_ci) {
    std::vector<bool> used(K, false);
    for (std::size_t s = 0; s < S; ++s) {
      const double* cw = spec.ci_weights.data() + s * K;
      std::size_t best_unused = K;
      double best_unused_w = -1.0;
      std::size_t best_any = std::min(s, K - 1);
      double best_any_w = -1.0;
      for (std::size_t k = 0; k < K; ++k) {
        const double w = std::abs(cw[k]);
        if (w > best_any_w) {
          best_any_w = w;
          best_any = k;
        }
        if (!used[k] && w > best_unused_w) {
          best_unused_w = w;
          best_unused = k;
        }
      }
      const std::size_t chosen = (best_unused < K && best_unused_w > 0.0) ? best_unused : best_any;
      plan.det_indices[s] = chosen;
      used[chosen] = true;
    }
  } else {
    for (std::size_t s = 0; s < S; ++s) {
      plan.det_indices[s] = std::min(s, K - 1);
    }
  }
  return plan;
}

ScfSpec prepare_multistate_scf_spec(ScfSpec spec,
                                    std::size_t target_states,
                                    const std::vector<double>& mo_energy_alpha,
                                    const std::vector<double>& mo_energy_beta,
                                    std::uint64_t seed) {
  const std::size_t S = std::max<std::size_t>(1, target_states);
  if (spec.num_dets == 0) spec.num_dets = 1;
  if (spec.num_states == 0) spec.num_states = 1;
  if (S <= 1) return spec;

  const int na = spec.system.nspins[0];
  const int nb = spec.system.nspins[1];
  const int nmo_a = static_cast<int>(spec.mo_coeff_alpha.dim(1));
  const int nmo_b = (!spec.restricted && !spec.mo_coeff_beta.empty())
                        ? static_cast<int>(spec.mo_coeff_beta.dim(1))
                        : nmo_a;

  if (spec.num_dets < S) {
    std::vector<int> oa, ob;
    core::PCG64 rng(seed ^ 0x5CF1E5ULL);
    generate_scf_excitations(na, nb, nmo_a, nmo_b, mo_energy_alpha, mo_energy_beta, S,
                             /*ordered=*/true, rng, oa, ob);
    const std::size_t n_gen =
        (na > 0) ? (oa.size() / static_cast<std::size_t>(na))
                 : ((nb > 0) ? (ob.size() / static_cast<std::size_t>(nb)) : 1);
    if (n_gen > spec.num_dets) {
      spec.num_dets = n_gen;
      spec.occ_alpha = std::move(oa);
      spec.occ_beta = std::move(ob);
      spec.num_states = std::min(S, n_gen);
      spec.ci_weights.assign(spec.num_states * spec.num_dets, 0.0);
      for (std::size_t s = 0; s < spec.num_states; ++s) {
        spec.ci_weights[s * spec.num_dets + s] = 1.0;
      }
      return spec;
    }
  }

  if (spec.num_states < S && spec.num_dets >= S) {
    spec.num_states = S;
    spec.ci_weights.assign(S * spec.num_dets, 0.0);
    for (std::size_t s = 0; s < S; ++s) {
      spec.ci_weights[s * spec.num_dets + s] = 1.0;
    }
  }
  return spec;
}

ScfWavefunction::ScfWavefunction(ScfSpec spec) : spec_(std::move(spec)) {
  const std::size_t n_ao = spec_.basis.num_ao();
  const std::size_t na = static_cast<std::size_t>(spec_.system.nspins[0]);
  const std::size_t nb = static_cast<std::size_t>(spec_.system.nspins[1]);

  if (spec_.mo_coeff_alpha.rank() != 2 || spec_.mo_coeff_alpha.dim(0) != n_ao) {
    throw std::invalid_argument("ScfWavefunction: mo_coeff_alpha must have shape [N_AO, N_MO]");
  }
  if (!spec_.restricted && !spec_.mo_coeff_beta.empty()) {
    if (spec_.mo_coeff_beta.rank() != 2 || spec_.mo_coeff_beta.dim(0) != n_ao) {
      throw std::invalid_argument("ScfWavefunction: mo_coeff_beta must have shape [N_AO, N_MO]");
    }
  }
  if (spec_.num_dets == 0) spec_.num_dets = 1;
  if (spec_.num_states == 0) spec_.num_states = 1;

  if (spec_.occ_alpha.empty() && na > 0) {
    spec_.occ_alpha.resize(spec_.num_dets * na);
    for (std::size_t k = 0; k < spec_.num_dets; ++k) {
      for (std::size_t i = 0; i < na; ++i) {
        spec_.occ_alpha[k * na + i] = static_cast<int>(i);
      }
    }
  }
  if (spec_.occ_beta.empty() && nb > 0) {
    spec_.occ_beta.resize(spec_.num_dets * nb);
    for (std::size_t k = 0; k < spec_.num_dets; ++k) {
      for (std::size_t i = 0; i < nb; ++i) {
        spec_.occ_beta[k * nb + i] = static_cast<int>(i);
      }
    }
  }
  if (spec_.ci_weights.empty()) {
    spec_.ci_weights.assign(spec_.num_states * spec_.num_dets, 0.0);
    for (std::size_t s = 0; s < spec_.num_states; ++s) {
      spec_.ci_weights[s * spec_.num_dets + std::min(s, spec_.num_dets - 1)] = 1.0;
    }
  } else if (spec_.ci_weights.size() != spec_.num_states * spec_.num_dets) {
    throw std::invalid_argument("ScfWavefunction: ci_weights size must equal num_states * num_dets");
  }
}

void ScfWavefunction::eval_mos(core::ConstMatrixView R_pts_x_3,
                               int spin,
                               core::MatrixView<double> mos_out,
                               core::Arena& arena) const {
  const std::size_t n_pts = R_pts_x_3.rows();
  const std::size_t n_ao = spec_.basis.num_ao();
  const core::ConstMatrixView C = mo_coeff_for_spin(spin);
  assert(mos_out.rows() == n_pts && mos_out.cols() == C.cols());
  if (n_pts == 0 || C.cols() == 0) return;

  core::ArenaScope scope(arena);
  core::MatrixView<double> ao_mat = core::make_arena_matrix<double>(arena, n_pts, n_ao, false);
  spec_.basis.eval_ao_batch(R_pts_x_3, ao_mat);
  core::linalg::gemm(ao_mat, C, mos_out, 1.0, 0.0);
}

void ScfWavefunction::eval_slater_matrices(core::ConstMatrixView R,
                                           core::MatrixView<double>* det_alpha_k_out,
                                           core::MatrixView<double>* det_beta_k_out,
                                           core::Arena& arena) const {
  const std::size_t na = static_cast<std::size_t>(spec_.system.nspins[0]);
  const std::size_t nb = static_cast<std::size_t>(spec_.system.nspins[1]);
  const std::size_t ne = na + nb;
  assert(R.size() == ne * 3);
  const core::ConstMatrixView R_ne_x_3(R.data(), ne, 3);

  core::ArenaScope scope(arena);
  const core::ConstMatrixView Ca = mo_coeff_for_spin(0);
  const core::ConstMatrixView Cb = mo_coeff_for_spin(1);

  core::MatrixView<double> mos_a;
  if (na > 0) {
    mos_a = core::make_arena_matrix<double>(arena, na, Ca.cols(), false);
    eval_mos(R_ne_x_3.row_slice(0, na), 0, mos_a, arena);
  }
  core::MatrixView<double> mos_b;
  if (nb > 0) {
    mos_b = core::make_arena_matrix<double>(arena, nb, Cb.cols(), false);
    eval_mos(R_ne_x_3.row_slice(na, nb), 1, mos_b, arena);
  }

  for (std::size_t k = 0; k < spec_.num_dets; ++k) {
    if (na > 0 && det_alpha_k_out != nullptr) {
      core::MatrixView<double> Da = det_alpha_k_out[k];
      assert(Da.rows() == na && Da.cols() == na);
      for (std::size_t i = 0; i < na; ++i) {
        for (std::size_t j = 0; j < na; ++j) {
          const auto mo_idx = static_cast<std::size_t>(spec_.occ_alpha[k * na + j]);
          Da(i, j) = mos_a(i, mo_idx);
        }
      }
    }
    if (nb > 0 && det_beta_k_out != nullptr) {
      core::MatrixView<double> Db = det_beta_k_out[k];
      assert(Db.rows() == nb && Db.cols() == nb);
      for (std::size_t i = 0; i < nb; ++i) {
        for (std::size_t j = 0; j < nb; ++j) {
          const auto mo_idx = static_cast<std::size_t>(spec_.occ_beta[k * nb + j]);
          Db(i, j) = mos_b(i, mo_idx);
        }
      }
    }
  }
}

PsiVal ScfWavefunction::combine_ci_dets(std::size_t state_idx,
                                        const double* det_signs,
                                        const double* det_logabs) const noexcept {
  const std::size_t K = spec_.num_dets;
  const double* w = spec_.ci_weights.data() + state_idx * K;
  double max_log = -std::numeric_limits<double>::infinity();
  for (std::size_t k = 0; k < K; ++k) {
    if (w[k] != 0.0 && det_signs[k] != 0.0 && std::isfinite(det_logabs[k])) {
      const double lw = det_logabs[k] + std::log(std::abs(w[k]));
      if (lw > max_log) max_log = lw;
    }
  }
  if (!std::isfinite(max_log)) {
    return PsiVal{0.0, -std::numeric_limits<double>::infinity(), false};
  }
  double signed_sum = 0.0;
  for (std::size_t k = 0; k < K; ++k) {
    if (w[k] != 0.0 && det_signs[k] != 0.0 && std::isfinite(det_logabs[k])) {
      const double ws = (w[k] > 0.0) ? det_signs[k] : -det_signs[k];
      signed_sum += ws * std::exp(det_logabs[k] + std::log(std::abs(w[k])) - max_log);
    }
  }
  if (signed_sum == 0.0) {
    return PsiVal{0.0, -std::numeric_limits<double>::infinity(), false};
  }
  return PsiVal{signed_sum > 0.0 ? 1.0 : -1.0, max_log + std::log(std::abs(signed_sum)), false};
}

PsiVal ScfWavefunction::eval_log_psi(core::ConstMatrixView R, core::Arena& arena) const {
  core::ArenaScope scope(arena);
  PsiVal out{};
  eval_states_log_psi(R, &out, arena);
  return out;
}

void ScfWavefunction::eval_states_log_psi(core::ConstMatrixView R,
                                          PsiVal* states_out,
                                          core::Arena& arena) const {
  const std::size_t na = static_cast<std::size_t>(spec_.system.nspins[0]);
  const std::size_t nb = static_cast<std::size_t>(spec_.system.nspins[1]);
  const std::size_t K = spec_.num_dets;

  core::ArenaScope scope(arena);
  std::vector<core::MatrixView<double>> da(K), db(K);
  for (std::size_t k = 0; k < K; ++k) {
    if (na > 0) da[k] = core::make_arena_matrix<double>(arena, na, na, false);
    if (nb > 0) db[k] = core::make_arena_matrix<double>(arena, nb, nb, false);
  }
  eval_slater_matrices(R, na > 0 ? da.data() : nullptr, nb > 0 ? db.data() : nullptr, arena);

  double* det_signs = arena.alloc<double>(K);
  double* det_logabs = arena.alloc<double>(K);
  for (std::size_t k = 0; k < K; ++k) {
    double s = 1.0;
    double l = 0.0;
    if (na > 0) {
      const auto ra = core::linalg::slogdet(da[k], &arena);
      s *= ra.sign;
      l += ra.logabsdet;
    }
    if (nb > 0) {
      const auto rb = core::linalg::slogdet(db[k], &arena);
      s *= rb.sign;
      l += rb.logabsdet;
    }
    det_signs[k] = s;
    det_logabs[k] = l;
  }

  for (std::size_t st = 0; st < spec_.num_states; ++st) {
    states_out[st] = combine_ci_dets(st, det_signs, det_logabs);
  }
}

JetEvalResult ScfWavefunction::eval_jet(core::ConstMatrixView R,
                                        double* grad_log_abs_out,
                                        double* grad_phase_out,
                                        core::Arena& arena,
                                        const double* metric_chol_LT) const {
  const std::size_t D = 3 * spec_.system.num_electrons();
  if (grad_phase_out != nullptr) {
    std::memset(grad_phase_out, 0, D * sizeof(double));
  }
  core::ArenaScope scope(arena);
  JetEvalResult res{};
  core::MatrixView<double> g_mat =
      grad_log_abs_out != nullptr ? core::MatrixView<double>(grad_log_abs_out, 1, D)
                                  : core::MatrixView<double>{};
  eval_states_jet(R, &res, g_mat, core::MatrixView<double>{}, arena, metric_chol_LT);
  return res;
}

void ScfWavefunction::eval_states_jet(core::ConstMatrixView R,
                                      JetEvalResult* jets_out,
                                      core::MatrixView<double> grad_log_abs_s_x_d,
                                      core::MatrixView<double> grad_phase_s_x_d,
                                      core::Arena& arena,
                                      const double* metric_chol_LT) const {
  const std::size_t na = static_cast<std::size_t>(spec_.system.nspins[0]);
  const std::size_t nb = static_cast<std::size_t>(spec_.system.nspins[1]);
  const std::size_t ne = na + nb;
  const std::size_t D = 3 * ne;
  const std::size_t n_ao = spec_.basis.num_ao();
  const std::size_t K = spec_.num_dets;
  assert(R.size() == D);
  if (!grad_phase_s_x_d.empty()) {
    grad_phase_s_x_d.set_zero();
  }

  core::ArenaScope scope(arena);
  const core::ConstMatrixView R_ne_x_3(R.data(), ne, 3);
  const core::ConstMatrixView Ca = mo_coeff_for_spin(0);
  const core::ConstMatrixView Cb = mo_coeff_for_spin(1);
  const std::size_t n_mo_a = Ca.cols();
  const std::size_t n_mo_b = Cb.cols();

  // Per-electron MO val, (metric-transformed) grad [3], and (metric-transformed) lap:
  core::MatrixView<double> mo_val_a, mo_gx_a, mo_gy_a, mo_gz_a, mo_lap_a;
  if (na > 0) {
    mo_val_a = core::make_arena_matrix<double>(arena, na, n_mo_a, false);
    mo_gx_a  = core::make_arena_matrix<double>(arena, na, n_mo_a, false);
    mo_gy_a  = core::make_arena_matrix<double>(arena, na, n_mo_a, false);
    mo_gz_a  = core::make_arena_matrix<double>(arena, na, n_mo_a, false);
    mo_lap_a = core::make_arena_matrix<double>(arena, na, n_mo_a, false);
  }
  core::MatrixView<double> mo_val_b, mo_gx_b, mo_gy_b, mo_gz_b, mo_lap_b;
  if (nb > 0) {
    mo_val_b = core::make_arena_matrix<double>(arena, nb, n_mo_b, false);
    mo_gx_b  = core::make_arena_matrix<double>(arena, nb, n_mo_b, false);
    mo_gy_b  = core::make_arena_matrix<double>(arena, nb, n_mo_b, false);
    mo_gz_b  = core::make_arena_matrix<double>(arena, nb, n_mo_b, false);
    mo_lap_b = core::make_arena_matrix<double>(arena, nb, n_mo_b, false);
  }

  double* ao_val = arena.alloc<double>(n_ao);
  core::MatrixView<double> ao_grad = core::make_arena_matrix<double>(arena, 3, n_ao, false);
  core::MatrixView<double> ao_hess = core::make_arena_matrix<double>(arena, 6, n_ao, false);
  core::MatrixView<double> mo_10 = core::make_arena_matrix<double>(arena, 10, std::max(n_mo_a, n_mo_b), false);
  core::MatrixView<double> ao_10 = core::make_arena_matrix<double>(arena, 10, n_ao, false);

  auto eval_spin_electron_mos = [&](std::size_t e_global,
                                    std::size_t e_local,
                                    core::ConstMatrixView C_spin,
                                    core::MatrixView<double>& mv,
                                    core::MatrixView<double>& mgx,
                                    core::MatrixView<double>& mgy,
                                    core::MatrixView<double>& mgz,
                                    core::MatrixView<double>& mlap) {
    spec_.basis.eval_ao_hess(R_ne_x_3.row_ptr(e_global), ao_val, ao_grad, ao_hess);
    std::memcpy(ao_10.row_ptr(0), ao_val, n_ao * sizeof(double));
    for (std::size_t g = 0; g < 3; ++g) {
      std::memcpy(ao_10.row_ptr(1 + g), ao_grad.row_ptr(g), n_ao * sizeof(double));
    }
    for (std::size_t h = 0; h < 6; ++h) {
      std::memcpy(ao_10.row_ptr(4 + h), ao_hess.row_ptr(h), n_ao * sizeof(double));
    }
    const std::size_t n_mo = C_spin.cols();
    core::MatrixView<double> mo_sub = mo_10.submatrix(0, 0, 10, n_mo);
    core::linalg::gemm(ao_10, C_spin, mo_sub, 1.0, 0.0);

    std::memcpy(mv.row_ptr(e_local), mo_sub.row_ptr(0), n_mo * sizeof(double));
    const double* gx = mo_sub.row_ptr(1);
    const double* gy = mo_sub.row_ptr(2);
    const double* gz = mo_sub.row_ptr(3);
    const double* hxx = mo_sub.row_ptr(4);
    const double* hxy = mo_sub.row_ptr(5);
    const double* hxz = mo_sub.row_ptr(6);
    const double* hyy = mo_sub.row_ptr(7);
    const double* hyz = mo_sub.row_ptr(8);
    const double* hzz = mo_sub.row_ptr(9);

    if (metric_chol_LT == nullptr) {
      std::memcpy(mgx.row_ptr(e_local), gx, n_mo * sizeof(double));
      std::memcpy(mgy.row_ptr(e_local), gy, n_mo * sizeof(double));
      std::memcpy(mgz.row_ptr(e_local), gz, n_mo * sizeof(double));
      double* dst_lap = mlap.row_ptr(e_local);
      for (std::size_t m = 0; m < n_mo; ++m) {
        dst_lap[m] = hxx[m] + hyy[m] + hzz[m];
      }
    } else {
      const double* L = metric_chol_LT + 9 * e_global;
      // M = L * L^T:
      const double mxx = L[0] * L[0] + L[1] * L[1] + L[2] * L[2];
      const double mxy = L[0] * L[3] + L[1] * L[4] + L[2] * L[5];
      const double mxz = L[0] * L[6] + L[1] * L[7] + L[2] * L[8];
      const double myy = L[3] * L[3] + L[4] * L[4] + L[5] * L[5];
      const double myz = L[3] * L[6] + L[4] * L[7] + L[5] * L[8];
      const double mzz = L[6] * L[6] + L[7] * L[7] + L[8] * L[8];

      double* dgx = mgx.row_ptr(e_local);
      double* dgy = mgy.row_ptr(e_local);
      double* dgz = mgz.row_ptr(e_local);
      double* dlap = mlap.row_ptr(e_local);
      for (std::size_t m = 0; m < n_mo; ++m) {
        // g_tilde = L^T * g:
        dgx[m] = L[0] * gx[m] + L[3] * gy[m] + L[6] * gz[m];
        dgy[m] = L[1] * gx[m] + L[4] * gy[m] + L[7] * gz[m];
        dgz[m] = L[2] * gx[m] + L[5] * gy[m] + L[8] * gz[m];
        dlap[m] = mxx * hxx[m] + myy * hyy[m] + mzz * hzz[m] +
                  2.0 * (mxy * hxy[m] + mxz * hxz[m] + myz * hyz[m]);
      }
    }
  };

  for (std::size_t i = 0; i < na; ++i) {
    eval_spin_electron_mos(i, i, Ca, mo_val_a, mo_gx_a, mo_gy_a, mo_gz_a, mo_lap_a);
  }
  for (std::size_t i = 0; i < nb; ++i) {
    eval_spin_electron_mos(na + i, i, Cb, mo_val_b, mo_gx_b, mo_gy_b, mo_gz_b, mo_lap_b);
  }

  std::vector<core::jet::SlaterSlogdetJetOutput> det_jets(K);
  for (std::size_t k = 0; k < K; ++k) {
    det_jets[k].sign = 1.0;
    det_jets[k].logabsdet = 0.0;
    det_jets[k].lap = 0.0;
    det_jets[k].grad.resize({D}, true);

    if (na > 0) {
      const std::size_t Da = 3 * na;
      core::jet::JetView<double> A_jet = core::jet::make_arena_jet<double>(arena, Da, na, na, true);
      core::MatrixView<double> Av = A_jet.val_matrix();
      core::MatrixView<double> Al = A_jet.lap_matrix();
      for (std::size_t i = 0; i < na; ++i) {
        core::MatrixView<double> Agx = A_jet.grad_matrix(3 * i + 0);
        core::MatrixView<double> Agy = A_jet.grad_matrix(3 * i + 1);
        core::MatrixView<double> Agz = A_jet.grad_matrix(3 * i + 2);
        for (std::size_t j = 0; j < na; ++j) {
          const auto mo_idx = static_cast<std::size_t>(spec_.occ_alpha[k * na + j]);
          Av(i, j) = mo_val_a(i, mo_idx);
          Agx(i, j) = mo_gx_a(i, mo_idx);
          Agy(i, j) = mo_gy_a(i, mo_idx);
          Agz(i, j) = mo_gz_a(i, mo_idx);
          Al(i, j) = mo_lap_a(i, mo_idx);
        }
      }
      core::jet::SlaterSlogdetJetOutput out_a;
      core::jet::slater_slogdet_jet(A_jet.reshape_tokens(1, na * na), na, out_a, &arena);
      det_jets[k].sign *= out_a.sign;
      det_jets[k].logabsdet += out_a.logabsdet;
      det_jets[k].lap += out_a.lap;
      std::memcpy(det_jets[k].grad.data(), out_a.grad.data(), Da * sizeof(double));
    }

    if (nb > 0) {
      const std::size_t Db = 3 * nb;
      core::jet::JetView<double> B_jet = core::jet::make_arena_jet<double>(arena, Db, nb, nb, true);
      core::MatrixView<double> Bv = B_jet.val_matrix();
      core::MatrixView<double> Bl = B_jet.lap_matrix();
      for (std::size_t i = 0; i < nb; ++i) {
        core::MatrixView<double> Bgx = B_jet.grad_matrix(3 * i + 0);
        core::MatrixView<double> Bgy = B_jet.grad_matrix(3 * i + 1);
        core::MatrixView<double> Bgz = B_jet.grad_matrix(3 * i + 2);
        for (std::size_t j = 0; j < nb; ++j) {
          const auto mo_idx = static_cast<std::size_t>(spec_.occ_beta[k * nb + j]);
          Bv(i, j) = mo_val_b(i, mo_idx);
          Bgx(i, j) = mo_gx_b(i, mo_idx);
          Bgy(i, j) = mo_gy_b(i, mo_idx);
          Bgz(i, j) = mo_gz_b(i, mo_idx);
          Bl(i, j) = mo_lap_b(i, mo_idx);
        }
      }
      core::jet::SlaterSlogdetJetOutput out_b;
      core::jet::slater_slogdet_jet(B_jet.reshape_tokens(1, nb * nb), nb, out_b, &arena);
      det_jets[k].sign *= out_b.sign;
      det_jets[k].logabsdet += out_b.logabsdet;
      det_jets[k].lap += out_b.lap;
      std::memcpy(det_jets[k].grad.data() + 3 * na, out_b.grad.data(), Db * sizeof(double));
    }
  }

  for (std::size_t st = 0; st < spec_.num_states; ++st) {
    core::jet::SlaterSlogdetJetOutput combined;
    core::jet::logdet_matmul_jet(det_jets.data(), K, spec_.ci_weights.data() + st * K, combined);
    jets_out[st].psi = PsiVal{combined.sign, combined.logabsdet, false};
    jets_out[st].lap_log_abs = combined.lap;
    jets_out[st].lap_phase = 0.0;
    if (!grad_log_abs_s_x_d.empty()) {
      assert(grad_log_abs_s_x_d.rows() == spec_.num_states && grad_log_abs_s_x_d.cols() == D);
      std::memcpy(grad_log_abs_s_x_d.row_ptr(st), combined.grad.data(), D * sizeof(double));
    }
  }
}

PsiVal ScfWavefunction::eval_param_grad(core::ConstMatrixView R,
                                        double* /*dtheta_log_abs_out*/,
                                        double* /*dtheta_phase_out*/,
                                        core::Arena& arena,
                                        KfacBlockAccumulator* /*kfac_acc*/) const {
  return eval_log_psi(R, arena);
}

std::unique_ptr<SingleElectronState> ScfWavefunction::init_single_electron(core::ConstMatrixView R,
                                                                           core::Arena& arena) const {
  const std::size_t na = static_cast<std::size_t>(spec_.system.nspins[0]);
  const std::size_t nb = static_cast<std::size_t>(spec_.system.nspins[1]);
  const std::size_t ne = na + nb;
  const std::size_t K = spec_.num_dets;
  assert(R.size() == ne * 3);

  auto st = std::make_unique<ScfSingleElectronState>();
  st->positions.resize({ne, 3}, false);
  if (R.is_contiguous()) {
    std::memcpy(st->positions.data(), R.data(), ne * 3 * sizeof(double));
  } else {
    for (std::size_t i = 0; i < R.rows(); ++i) {
      std::memcpy(st->positions.data() + i * R.cols(), R.row_ptr(i), R.cols() * sizeof(double));
    }
  }

  core::ArenaScope scope(arena);
  std::vector<core::MatrixView<double>> da(K), db(K);
  st->inv_alpha.resize(K);
  st->inv_beta.resize(K);
  st->sign_alpha.assign(K, 1.0);
  st->logabs_alpha.assign(K, 0.0);
  st->sign_beta.assign(K, 1.0);
  st->logabs_beta.assign(K, 0.0);

  for (std::size_t k = 0; k < K; ++k) {
    if (na > 0) {
      da[k] = core::make_arena_matrix<double>(arena, na, na, false);
      st->inv_alpha[k].resize({na, na}, false);
    }
    if (nb > 0) {
      db[k] = core::make_arena_matrix<double>(arena, nb, nb, false);
      st->inv_beta[k].resize({nb, nb}, false);
    }
  }
  eval_slater_matrices(st->positions.matrix_view(),
                       na > 0 ? da.data() : nullptr,
                       nb > 0 ? db.data() : nullptr,
                       arena);

  double* det_s = arena.alloc<double>(K);
  double* det_l = arena.alloc<double>(K);
  for (std::size_t k = 0; k < K; ++k) {
    if (na > 0) {
      const auto ra = core::linalg::slogdet_and_inv(da[k], st->inv_alpha[k].matrix_view(), &arena);
      st->sign_alpha[k] = ra.sign;
      st->logabs_alpha[k] = ra.logabsdet;
    }
    if (nb > 0) {
      const auto rb = core::linalg::slogdet_and_inv(db[k], st->inv_beta[k].matrix_view(), &arena);
      st->sign_beta[k] = rb.sign;
      st->logabs_beta[k] = rb.logabsdet;
    }
    det_s[k] = st->sign_alpha[k] * st->sign_beta[k];
    det_l[k] = st->logabs_alpha[k] + st->logabs_beta[k];
  }
  st->current_psi = combine_ci_dets(0, det_s, det_l);
  return st;
}

PsiVal ScfWavefunction::ratio_single_electron(const SingleElectronState& state,
                                              std::size_t elec_idx,
                                              const double* new_pos,
                                              core::Arena& arena) const {
  PsiVal out{};
  ratios_single_electron_batch(state, elec_idx, core::ConstMatrixView(new_pos, 1, 3), &out, arena);
  return out;
}

void ScfWavefunction::ratios_single_electron_batch(const SingleElectronState& state,
                                                   std::size_t elec_idx,
                                                   core::ConstMatrixView new_positions,
                                                   PsiVal* ratios_out,
                                                   core::Arena& arena) const {
  const auto* scf_st = dynamic_cast<const ScfSingleElectronState*>(&state);
  if (!scf_st || spec_.num_states != 1) {
    Wavefunction::ratios_single_electron_batch(state, elec_idx, new_positions, ratios_out, arena);
    return;
  }

  const std::size_t nq = new_positions.rows();
  if (nq == 0) return;
  const std::size_t na = static_cast<std::size_t>(spec_.system.nspins[0]);
  const std::size_t nb = static_cast<std::size_t>(spec_.system.nspins[1]);
  const std::size_t K = spec_.num_dets;
  const bool is_alpha = elec_idx < na;
  const std::size_t spin_row = is_alpha ? elec_idx : (elec_idx - na);
  const std::size_t ns = is_alpha ? na : nb;
  const int spin = is_alpha ? 0 : 1;

  // Guard singular base determinant(s): fallback to exact full evaluation if any cached inverse failed
  for (std::size_t k = 0; k < K; ++k) {
    const double s_cur = is_alpha ? scf_st->sign_alpha[k] : scf_st->sign_beta[k];
    if (s_cur == 0.0) {
      Wavefunction::ratios_single_electron_batch(state, elec_idx, new_positions, ratios_out, arena);
      return;
    }
  }

  core::ArenaScope scope(arena);
  const core::ConstMatrixView C_spin = mo_coeff_for_spin(spin);
  core::MatrixView<double> cand_mos = core::make_arena_matrix<double>(arena, nq, C_spin.cols(), false);
  eval_mos(new_positions, spin, cand_mos, arena);

  double* new_row = arena.alloc<double>(ns);
  double* det_s = arena.alloc<double>(K);
  double* det_l = arena.alloc<double>(K);

  for (std::size_t q = 0; q < nq; ++q) {
    const double* mo_q = cand_mos.row_ptr(q);
    for (std::size_t k = 0; k < K; ++k) {
      const int* occ = is_alpha ? (spec_.occ_alpha.data() + k * na)
                                : (spec_.occ_beta.data() + k * nb);
      for (std::size_t j = 0; j < ns; ++j) {
        new_row[j] = mo_q[static_cast<std::size_t>(occ[j])];
      }
      const core::ConstMatrixView A_inv =
          is_alpha ? scf_st->inv_alpha[k].matrix_view() : scf_st->inv_beta[k].matrix_view();
      const double r_det = core::linalg::sherman_morrison_row_ratio(A_inv, spin_row, new_row);
      if (r_det == 0.0) {
        det_s[k] = 0.0;
        det_l[k] = -std::numeric_limits<double>::infinity();
      } else {
        const double r_sign = (r_det > 0.0) ? 1.0 : -1.0;
        const double r_log = std::log(std::abs(r_det));
        if (is_alpha) {
          det_s[k] = (scf_st->sign_alpha[k] * r_sign) * scf_st->sign_beta[k];
          det_l[k] = (scf_st->logabs_alpha[k] + r_log) + scf_st->logabs_beta[k];
        } else {
          det_s[k] = scf_st->sign_alpha[k] * (scf_st->sign_beta[k] * r_sign);
          det_l[k] = scf_st->logabs_alpha[k] + (scf_st->logabs_beta[k] + r_log);
        }
      }
    }
    const PsiVal num_psi = combine_ci_dets(0, det_s, det_l);
    ratios_out[q] = PsiVal::ratio(num_psi, scf_st->current_psi);
  }
}

void ScfWavefunction::accept_single_electron(SingleElectronState& state,
                                             std::size_t elec_idx,
                                             const double* new_pos,
                                             core::Arena& arena) const {
  auto* scf_st = dynamic_cast<ScfSingleElectronState*>(&state);
  if (!scf_st || spec_.num_states != 1) {
    Wavefunction::accept_single_electron(state, elec_idx, new_pos, arena);
    return;
  }

  const std::size_t na = static_cast<std::size_t>(spec_.system.nspins[0]);
  const std::size_t nb = static_cast<std::size_t>(spec_.system.nspins[1]);
  const std::size_t K = spec_.num_dets;
  const bool is_alpha = elec_idx < na;
  const std::size_t spin_row = is_alpha ? elec_idx : (elec_idx - na);
  const std::size_t ns = is_alpha ? na : nb;
  const int spin = is_alpha ? 0 : 1;

  std::memcpy(scf_st->positions.matrix_view().row_ptr(elec_idx), new_pos, 3 * sizeof(double));

  core::ArenaScope scope(arena);
  const core::ConstMatrixView C_spin = mo_coeff_for_spin(spin);
  core::MatrixView<double> cand_mos = core::make_arena_matrix<double>(arena, 1, C_spin.cols(), false);
  eval_mos(core::ConstMatrixView(new_pos, 1, 3), spin, cand_mos, arena);

  double* new_row = arena.alloc<double>(ns);
  double* work = arena.alloc<double>(2 * ns);
  double* det_s = arena.alloc<double>(K);
  double* det_l = arena.alloc<double>(K);

  bool need_reinit = false;
  const double* mo_0 = cand_mos.row_ptr(0);
  for (std::size_t k = 0; k < K; ++k) {
    const int* occ = is_alpha ? (spec_.occ_alpha.data() + k * na)
                              : (spec_.occ_beta.data() + k * nb);
    for (std::size_t j = 0; j < ns; ++j) {
      new_row[j] = mo_0[static_cast<std::size_t>(occ[j])];
    }
    core::MatrixView<double> A_inv =
        is_alpha ? scf_st->inv_alpha[k].matrix_view() : scf_st->inv_beta[k].matrix_view();
    const double r_det = core::linalg::sherman_morrison_row_update(A_inv, spin_row, new_row, work);
    if (std::abs(r_det) < 1e-11 || !std::isfinite(r_det)) {
      need_reinit = true;
      break;
    }
    const double r_sign = (r_det > 0.0) ? 1.0 : -1.0;
    const double r_log = std::log(std::abs(r_det));
    if (is_alpha) {
      scf_st->sign_alpha[k] *= r_sign;
      scf_st->logabs_alpha[k] += r_log;
    } else {
      scf_st->sign_beta[k] *= r_sign;
      scf_st->logabs_beta[k] += r_log;
    }
    det_s[k] = scf_st->sign_alpha[k] * scf_st->sign_beta[k];
    det_l[k] = scf_st->logabs_alpha[k] + scf_st->logabs_beta[k];
  }

  if (need_reinit) {
    auto fresh = init_single_electron(scf_st->positions.matrix_view(), arena);
    *scf_st = std::move(*static_cast<ScfSingleElectronState*>(fresh.get()));
    return;
  }
  scf_st->current_psi = combine_ci_dets(0, det_s, det_l);
}

}  // namespace ferminet::ham
