#include "ferminet/ham/density.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstring>
#include <numeric>
#include <stdexcept>

namespace ferminet::ham {

DensityMatrixEvaluator::DensityMatrixEvaluator(ScfSpec scf_spec)
    : scf_wf_(std::move(scf_spec)) {}

double DensityMatrixEvaluator::eval_hf_prob(const double r_prime[3], core::Arena& arena) const {
  const auto& sp = scf_wf_.spec();
  const std::size_t na = static_cast<std::size_t>(sp.system.nspins[0]);
  const std::size_t nb = static_cast<std::size_t>(sp.system.nspins[1]);
  core::ArenaScope scope(arena);

  const core::ConstMatrixView R1(r_prime, 1, 3);
  if (sp.restricted || sp.mo_coeff_beta.empty()) {
    const std::size_t n_occ = na + nb;
    if (n_occ == 0) return 0.0;
    const std::size_t nmo = sp.mo_coeff_alpha.dim(1);
    if (nmo == 0) return 0.0;
    core::MatrixView<double> mos = core::make_arena_matrix<double>(arena, 1, nmo, false);
    scf_wf_.eval_mos(R1, 0, mos, arena);
    double sum_sq = 0.0;
    for (std::size_t i = 0; i < na; ++i) {
      const double v = mos(0, i);
      sum_sq += v * v;
    }
    for (std::size_t i = 0; i < nb; ++i) {
      const double v = mos(0, i);
      sum_sq += v * v;
    }
    return sum_sq / static_cast<double>(n_occ);
  }

  const std::size_t n_occ = na + nb;
  if (n_occ == 0) return 0.0;
  double sum_sq = 0.0;
  if (na > 0) {
    const std::size_t nmo_a = sp.mo_coeff_alpha.dim(1);
    core::MatrixView<double> mos_a = core::make_arena_matrix<double>(arena, 1, nmo_a, false);
    scf_wf_.eval_mos(R1, 0, mos_a, arena);
    for (std::size_t i = 0; i < na; ++i) {
      sum_sq += mos_a(0, i) * mos_a(0, i);
    }
  }
  if (nb > 0) {
    const std::size_t nmo_b = sp.mo_coeff_beta.dim(1);
    core::MatrixView<double> mos_b = core::make_arena_matrix<double>(arena, 1, nmo_b, false);
    scf_wf_.eval_mos(R1, 1, mos_b, arena);
    for (std::size_t i = 0; i < nb; ++i) {
      sum_sq += mos_b(0, i) * mos_b(0, i);
    }
  }
  return sum_sq / static_cast<double>(n_occ);
}

DensityState DensityMatrixEvaluator::init_state(core::ConstMatrixView walker_positions,
                                                std::uint64_t seed,
                                                std::size_t burn_in_steps,
                                                std::size_t mcmc_steps_per_iter,
                                                std::size_t adapt_frequency,
                                                core::ThreadArenaPool& pool,
                                                int num_threads) const {
  const std::size_t B = walker_positions.rows();
  const std::size_t ne = scf_wf_.system().num_electrons();
  assert(walker_positions.cols() == 3 * ne);

  DensityState st;
  st.step = 0;
  st.positions.resize({B, 3}, false);
  st.probabilities.assign(B, 1.0);
  st.move_width = 0.1;

  core::PCG64 init_rng(seed, 0x9E3779B97F4A7C15ULL);
  const std::size_t total_elec_pts = B * ne;
  for (std::size_t w = 0; w < B; ++w) {
    const auto pick = static_cast<std::size_t>(init_rng.bounded_u64(total_elec_pts));
    const std::size_t bw = pick / ne;
    const std::size_t ie = pick % ne;
    std::memcpy(st.positions.matrix_view().row_ptr(w),
                walker_positions.row_ptr(bw) + 3 * ie,
                3 * sizeof(double));
  }

  core::parallel_for_walkers(
      B, seed, 0ULL,
      [&](std::size_t w, core::Arena& arena, core::PCG64&) {
        st.probabilities[w] = std::max(1e-300, eval_hf_prob(st.positions.matrix_view().row_ptr(w), arena));
      },
      pool, num_threads);

  for (std::size_t it = 0; it < burn_in_steps; ++it) {
    update_state(st, seed + 1000003ULL, mcmc_steps_per_iter, adapt_frequency, pool, num_threads);
  }
  return st;
}

void DensityMatrixEvaluator::update_state(DensityState& state,
                                          std::uint64_t base_seed,
                                          std::size_t mcmc_steps,
                                          std::size_t adapt_frequency,
                                          core::ThreadArenaPool& pool,
                                          int num_threads) const {
  const std::size_t B = state.positions.dim(0);
  if (B == 0 || mcmc_steps == 0) return;

  const double width = state.move_width;
  std::vector<std::size_t> accepted_per_walker(B, 0);

  core::parallel_for_walkers(
      B, base_seed, state.step,
      [&](std::size_t w, core::Arena& arena, core::PCG64& rng) {
        double cur_r[3];
        std::memcpy(cur_r, state.positions.matrix_view().row_ptr(w), 3 * sizeof(double));
        double cur_p = std::max(1e-300, state.probabilities[w]);
        std::size_t acc = 0;

        for (std::size_t s = 0; s < mcmc_steps; ++s) {
          const double prop_r[3] = {
              cur_r[0] + width * rng.normal(),
              cur_r[1] + width * rng.normal(),
              cur_r[2] + width * rng.normal(),
          };
          const double prop_p = std::max(0.0, eval_hf_prob(prop_r, arena));
          if (prop_p >= cur_p || rng.uniform_01() < (prop_p / cur_p)) {
            cur_r[0] = prop_r[0];
            cur_r[1] = prop_r[1];
            cur_r[2] = prop_r[2];
            cur_p = std::max(1e-300, prop_p);
            ++acc;
          }
        }

        std::memcpy(state.positions.matrix_view().row_ptr(w), cur_r, 3 * sizeof(double));
        state.probabilities[w] = cur_p;
        accepted_per_walker[w] = acc;
      },
      pool, num_threads);

  std::size_t total_acc = 0;
  for (std::size_t a : accepted_per_walker) total_acc += a;
  state.last_pmove = static_cast<double>(total_acc) / static_cast<double>(B * mcmc_steps);
  ++state.step;

  if (adapt_frequency > 0 && (state.step % adapt_frequency == 0)) {
    if (state.last_pmove > 0.55) {
      state.move_width *= 1.1;
    } else if (state.last_pmove < 0.50) {
      state.move_width /= 1.1;
    }
  }
}

void DensityMatrixEvaluator::eval_one_rdm_batch(const Wavefunction& wf,
                                                core::ConstMatrixView walker_positions_b_x_d,
                                                const DensityState& state,
                                                core::Tensor<double>& rho_out,
                                                core::ThreadArenaPool& pool,
                                                int num_threads) const {
  const std::size_t B = walker_positions_b_x_d.rows();
  const auto& sys = scf_wf_.system();
  const std::size_t na = static_cast<std::size_t>(sys.nspins[0]);
  const std::size_t nb = static_cast<std::size_t>(sys.nspins[1]);
  const std::size_t ne = na + nb;
  assert(walker_positions_b_x_d.cols() == 3 * ne);
  assert(state.positions.dim(0) == B && state.probabilities.size() == B);

  const std::size_t n_ch = num_spin_channels();
  const std::size_t n_orb = num_mo_alpha();
  rho_out.resize({n_ch, n_orb, n_orb}, true);
  if (B == 0 || ne == 0 || n_orb == 0) return;

  const std::size_t mat_elems = n_ch * n_orb * n_orb;
  core::Tensor<double> per_walker_rho({B, mat_elems}, true);

  core::parallel_for_walkers(
      B, 0x517CC1B727220A95ULL, state.step,
      [&](std::size_t w, core::Arena& arena, core::PCG64&) {
        const core::ConstMatrixView Rw(walker_positions_b_x_d.row_ptr(w), ne, 3);
        const double* r_prime = state.positions.matrix_view().row_ptr(w);
        const double p_hf = std::max(1e-300, state.probabilities[w]);

        const bool use_se = wf.supports_single_electron() && (wf.num_states() == 1);
        std::unique_ptr<SingleElectronState> se_st;
        PsiVal denom{};
        if (use_se) {
          se_st = wf.init_single_electron(Rw, arena);
          denom = se_st->current_psi;
        } else {
          denom = wf.eval_log_psi(Rw, arena);
        }

        double* dst_w = per_walker_rho.matrix_view().row_ptr(w);
        core::MatrixView<double> phi_i = core::make_arena_matrix<double>(arena, 1, n_orb, false);
        core::MatrixView<double> phi_j = core::make_arena_matrix<double>(arena, 1, n_orb, false);
        core::MatrixView<double> r_trial =
            use_se ? core::MatrixView<double>{} : core::make_arena_matrix<double>(arena, ne, 3, false);
        if (!use_se) {
          std::memcpy(r_trial.data(), Rw.data(), ne * 3 * sizeof(double));
        }

        const std::size_t spin_elec_idx[2] = {(na > 0) ? std::size_t{0} : std::size_t{0}, na};
        const std::size_t spin_counts[2] = {(na > 0) ? na : nb, nb};
        const int spin_ids[2] = {(na > 0) ? 0 : 1, 1};
        const double chan_mult = 1.0;

        for (std::size_t ch = 0; ch < n_ch; ++ch) {
          const std::size_t ie = spin_elec_idx[ch];
          const int spin_id = spin_ids[ch];

          PsiVal ratio_val{};
          if (use_se) {
            ratio_val = wf.ratio_single_electron(*se_st, ie, r_prime, arena);
          } else {
            std::memcpy(r_trial.row_ptr(ie), r_prime, 3 * sizeof(double));
            const PsiVal num = wf.eval_log_psi(r_trial, arena);
            ratio_val = PsiVal::ratio(num, denom);
            std::memcpy(r_trial.row_ptr(ie), Rw.row_ptr(ie), 3 * sizeof(double));
          }

          double frac = 0.0;
          if (!wf.is_complex()) {
            if (ratio_val.sign_or_phase != 0.0 && std::isfinite(ratio_val.log_abs)) {
              frac = ratio_val.sign_or_phase * std::exp(ratio_val.log_abs);
            }
          } else if (std::isfinite(ratio_val.log_abs)) {
            frac = std::exp(ratio_val.log_abs) * std::cos(ratio_val.sign_or_phase);
          }

          const double weight =
              (frac / p_hf) * static_cast<double>(spin_counts[ch]) * chan_mult;

          scf_wf_.eval_mos(core::ConstMatrixView(Rw.row_ptr(ie), 1, 3), spin_id, phi_i, arena);
          scf_wf_.eval_mos(core::ConstMatrixView(r_prime, 1, 3), spin_id, phi_j, arena);

          double* ch_out = dst_w + ch * n_orb * n_orb;
          for (std::size_t a = 0; a < n_orb; ++a) {
            const double wa = weight * phi_i(0, a);
            for (std::size_t b = 0; b < n_orb; ++b) {
              ch_out[a * n_orb + b] = wa * phi_j(0, b);
            }
          }
        }
      },
      pool, num_threads);

  // Deterministic ordered reduction across walkers `w = 0 .. B-1`
  const double inv_B = 1.0 / static_cast<double>(B);
  double* out_ptr = rho_out.data();
  for (std::size_t w = 0; w < B; ++w) {
    const double* pw = per_walker_rho.matrix_view().row_ptr(w);
    for (std::size_t k = 0; k < mat_elems; ++k) {
      out_ptr[k] += pw[k];
    }
  }
  for (std::size_t k = 0; k < mat_elems; ++k) {
    out_ptr[k] *= inv_B;
  }
}

}  // namespace ferminet::ham
