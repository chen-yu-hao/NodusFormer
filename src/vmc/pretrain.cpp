#include "ferminet/vmc/pretrain.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>

#include "ferminet/core/linalg.hpp"
#include "ferminet/vmc/samplers.hpp"

namespace ferminet::vmc {

namespace {

constexpr double kNegInf = -std::numeric_limits<double>::infinity();

double dot_network_orbitals(const NetworkOrbitals& a, const NetworkOrbitals& b) noexcept {
  double acc = 0.0;
  if (a.full_det) {
    for (std::size_t i = 0; i < a.full_re.size(); ++i) {
      acc += a.full_re[i] * b.full_re[i];
    }
    if (a.is_complex && !a.full_im.empty() && !b.full_im.empty()) {
      for (std::size_t i = 0; i < a.full_im.size(); ++i) {
        acc += a.full_im[i] * b.full_im[i];
      }
    }
  } else {
    for (std::size_t i = 0; i < a.alpha_re.size(); ++i) {
      acc += a.alpha_re[i] * b.alpha_re[i];
    }
    if (a.is_complex && !a.alpha_im.empty() && !b.alpha_im.empty()) {
      for (std::size_t i = 0; i < a.alpha_im.size(); ++i) {
        acc += a.alpha_im[i] * b.alpha_im[i];
      }
    }
    for (std::size_t i = 0; i < a.beta_re.size(); ++i) {
      acc += a.beta_re[i] * b.beta_re[i];
    }
    if (a.is_complex && !a.beta_im.empty() && !b.beta_im.empty()) {
      for (std::size_t i = 0; i < a.beta_im.size(); ++i) {
        acc += a.beta_im[i] * b.beta_im[i];
      }
    }
  }
  return acc;
}

class PretrainMixtureWavefunction final : public Wavefunction {
 public:
  PretrainMixtureWavefunction(const Wavefunction& nn_wf,
                              const OrbitalTargetFn& target_fn,
                              const ScfLogPsiFn& custom_scf_fn,
                              double scf_fraction,
                              int states)
      : nn_wf_(nn_wf),
        ens_wf_(states > 0 && nn_wf.num_states() > 1
                    ? std::make_unique<EnsembleWavefunction>(nn_wf)
                    : nullptr),
        target_fn_(target_fn),
        custom_scf_fn_(custom_scf_fn),
        scf_fraction_(scf_fraction),
        states_(states),
        empty_blocks_() {
    stacked_sys_ = nn_wf.system();
    if (states > 0) {
      stacked_sys_.nspins[0] *= states;
      stacked_sys_.nspins[1] *= states;
    }
  }

  const SystemSpec& system() const noexcept override { return stacked_sys_; }
  std::size_t num_states() const noexcept override { return 1; }
  bool is_complex() const noexcept override { return false; }
  std::size_t num_params() const noexcept override { return 0; }
  const std::vector<ParamBlockMeta>& param_blocks() const noexcept override {
    return empty_blocks_;
  }
  void get_params(double*) const override {}
  void set_params(const double*) override {}

  PsiVal eval_log_psi(core::ConstMatrixView R, core::Arena& arena) const override {
    const auto eval_nn = [&]() -> double {
      const PsiVal pv = ens_wf_ ? ens_wf_->eval_log_psi(R, arena) : nn_wf_.eval_log_psi(R, arena);
      if (!pv.is_complex && pv.sign_or_phase == 0.0) return kNegInf;
      return pv.log_abs;
    };
    const auto eval_scf = [&]() -> double {
      if (custom_scf_fn_) {
        return custom_scf_fn_(R, arena);
      }
      return eval_scf_slater_log_psi(
          target_fn_, nn_wf_.system(), states_ > 0 ? static_cast<std::size_t>(states_) : 0, R, arena);
    };

    double lp = kNegInf;
    if (scf_fraction_ < 1.0e-6) {
      lp = eval_nn();
    } else if (scf_fraction_ > 0.999999) {
      lp = eval_scf();
    } else {
      const double l_nn = eval_nn();
      const double l_scf = eval_scf();
      if (!std::isfinite(l_nn) || !std::isfinite(l_scf)) {
        lp = kNegInf;
      } else {
        lp = (1.0 - scf_fraction_) * l_nn + scf_fraction_ * l_scf;
      }
    }
    if (!std::isfinite(lp)) {
      return PsiVal{0.0, kNegInf, false};
    }
    return PsiVal{1.0, lp, false};
  }

  JetEvalResult eval_jet(core::ConstMatrixView,
                         double*,
                         double*,
                         core::Arena&,
                         const double*) const override {
    throw std::logic_error("PretrainMixtureWavefunction::eval_jet not used in RWMH pretraining");
  }

  PsiVal eval_param_grad(core::ConstMatrixView,
                         double*,
                         double*,
                         core::Arena&,
                         KfacBlockAccumulator*) const override {
    throw std::logic_error("PretrainMixtureWavefunction::eval_param_grad not used");
  }

 private:
  const Wavefunction& nn_wf_;
  std::unique_ptr<EnsembleWavefunction> ens_wf_;
  const OrbitalTargetFn& target_fn_;
  const ScfLogPsiFn& custom_scf_fn_;
  double scf_fraction_ = 0.0;
  int states_ = 0;
  SystemSpec stacked_sys_;
  std::vector<ParamBlockMeta> empty_blocks_;
};

}  // namespace

void NetworkOrbitals::allocate(std::size_t k_states,
                               std::size_t n_dets,
                               std::size_t n_alpha,
                               std::size_t n_beta,
                               bool is_full_det,
                               bool complex_orbs,
                               bool zero_init) {
  num_states = k_states;
  num_dets = n_dets;
  full_det = is_full_det;
  is_complex = complex_orbs;

  if (is_full_det) {
    const std::size_t ne = n_alpha + n_beta;
    full_re.resize({k_states, n_dets, ne, ne}, zero_init);
    if (complex_orbs) {
      full_im.resize({k_states, n_dets, ne, ne}, zero_init);
    } else {
      full_im.clear();
    }
    alpha_re.clear();
    alpha_im.clear();
    beta_re.clear();
    beta_im.clear();
  } else {
    full_re.clear();
    full_im.clear();
    if (n_alpha > 0) {
      alpha_re.resize({k_states, n_dets, n_alpha, n_alpha}, zero_init);
      if (complex_orbs) {
        alpha_im.resize({k_states, n_dets, n_alpha, n_alpha}, zero_init);
      } else {
        alpha_im.clear();
      }
    } else {
      alpha_re.clear();
      alpha_im.clear();
    }
    if (n_beta > 0) {
      beta_re.resize({k_states, n_dets, n_beta, n_beta}, zero_init);
      if (complex_orbs) {
        beta_im.resize({k_states, n_dets, n_beta, n_beta}, zero_init);
      } else {
        beta_im.clear();
      }
    } else {
      beta_re.clear();
      beta_im.clear();
    }
  }
}

OrbitalVjpFn make_fd_orbital_vjp(ParametricOrbitalFn fn, double fd_eps) {
  return [fn = std::move(fn), fd_eps](
             const Wavefunction& wf,
             core::ConstMatrixView R_ne_x_d,
             NetworkOrbitals& fwd_orbs_out,
             const std::function<void(const NetworkOrbitals& fwd, NetworkOrbitals& cotangent_out)>&
                 make_cotangent,
             double* dtheta_acc_out,
             core::Arena& arena) {
    const std::size_t np = wf.num_params();
    core::ArenaScope scope(arena);
    double* theta = np > 0 ? arena.alloc<double>(np) : nullptr;
    if (np > 0) {
      wf.get_params(theta);
    }
    fn(theta, R_ne_x_d, fwd_orbs_out, arena);

    if (dtheta_acc_out != nullptr && np > 0) {
      NetworkOrbitals cotangent;
      make_cotangent(fwd_orbs_out, cotangent);

      NetworkOrbitals orb_p;
      NetworkOrbitals orb_m;
      const double inv_2h = 0.5 / fd_eps;
      for (std::size_t p = 0; p < np; ++p) {
        const double orig = theta[p];
        theta[p] = orig + fd_eps;
        fn(theta, R_ne_x_d, orb_p, arena);
        theta[p] = orig - fd_eps;
        fn(theta, R_ne_x_d, orb_m, arena);
        theta[p] = orig;

        const double dot_p = dot_network_orbitals(cotangent, orb_p);
        const double dot_m = dot_network_orbitals(cotangent, orb_m);
        dtheta_acc_out[p] += (dot_p - dot_m) * inv_2h;
      }
    }
  };
}

double eval_scf_slater_log_psi(const OrbitalTargetFn& target_fn,
                               const SystemSpec& sys,
                               std::size_t states,
                               core::ConstMatrixView X,
                               core::Arena& arena) {
  const std::size_t na = sys.n_alpha();
  const std::size_t nb = sys.n_beta();
  const std::size_t ne = sys.num_electrons();
  const std::size_t ndim = static_cast<std::size_t>(sys.ndim);
  const std::size_t D = ne * ndim;

  if (states == 0) {
    assert(X.size() == D);
    core::ConstMatrixView R(X.data(), ne, ndim);
    ScfTargetOrbitals targ;
    target_fn(R, targ, arena);

    double log_abs = 0.0;
    if (na > 0) {
      core::ConstMatrixView A(targ.alpha.data(), na, na);
      const auto r = core::linalg::slogdet(A, &arena);
      if (r.sign == 0.0 || !std::isfinite(r.logabsdet)) return kNegInf;
      log_abs += r.logabsdet;
    }
    if (nb > 0) {
      core::ConstMatrixView B(targ.beta.data(), nb, nb);
      const auto r = core::linalg::slogdet(B, &arena);
      if (r.sign == 0.0 || !std::isfinite(r.logabsdet)) return kNegInf;
      log_abs += r.logabsdet;
    }
    return log_abs;
  }

  // Excited-state `K x K` meta-Slater determinant (`pretrain.py` lines 185-193):
  const std::size_t K = states;
  assert(X.size() == K * D);
  core::ArenaScope scope(arena);
  core::MatrixView<double> signs = core::make_arena_matrix<double>(arena, K, K, false);
  core::MatrixView<double> logs = core::make_arena_matrix<double>(arena, K, K, false);

  double max_logdet = kNegInf;
  ScfTargetOrbitals targ;
  for (std::size_t i = 0; i < K; ++i) {
    core::ConstMatrixView R_i(X.data() + i * D, ne, ndim);
    target_fn(R_i, targ, arena);
    const std::size_t a_stride =
        (na > 0 && targ.alpha.rank() == 4) ? (targ.alpha.dim(1) * na * na) : (na * na);
    const std::size_t b_stride =
        (nb > 0 && targ.beta.rank() == 4) ? (targ.beta.dim(1) * nb * nb) : (nb * nb);
    for (std::size_t j = 0; j < K; ++j) {
      double s_ij = 1.0;
      double l_ij = 0.0;
      if (na > 0) {
        core::ConstMatrixView A(targ.alpha.data() + j * a_stride, na, na);
        const auto ra = core::linalg::slogdet(A, &arena);
        if (ra.sign == 0.0 || !std::isfinite(ra.logabsdet)) {
          s_ij = 0.0;
          l_ij = kNegInf;
        } else {
          s_ij *= ra.sign;
          l_ij += ra.logabsdet;
        }
      }
      if (nb > 0 && s_ij != 0.0) {
        core::ConstMatrixView B(targ.beta.data() + j * b_stride, nb, nb);
        const auto rb = core::linalg::slogdet(B, &arena);
        if (rb.sign == 0.0 || !std::isfinite(rb.logabsdet)) {
          s_ij = 0.0;
          l_ij = kNegInf;
        } else {
          s_ij *= rb.sign;
          l_ij += rb.logabsdet;
        }
      }
      signs(i, j) = s_ij;
      logs(i, j) = l_ij;
      if (s_ij != 0.0 && std::isfinite(l_ij) && l_ij > max_logdet) {
        max_logdet = l_ij;
      }
    }
  }

  if (!std::isfinite(max_logdet)) return kNegInf;

  core::MatrixView<double> det_mat = core::make_arena_matrix<double>(arena, K, K, false);
  for (std::size_t i = 0; i < K; ++i) {
    for (std::size_t j = 0; j < K; ++j) {
      det_mat(i, j) = (signs(i, j) != 0.0 && std::isfinite(logs(i, j)))
                          ? signs(i, j) * std::exp(logs(i, j) - max_logdet)
                          : 0.0;
    }
  }
  const auto res = core::linalg::slogdet(det_mat, &arena);
  if (res.sign == 0.0 || !std::isfinite(res.logabsdet)) return kNegInf;
  return res.logabsdet + max_logdet * static_cast<double>(K);
}

Pretrainer::Pretrainer(OrbitalTargetFn target_fn,
                       OrbitalVjpFn orbital_vjp_fn,
                       PretrainConfig cfg,
                       ScfLogPsiFn custom_scf_log_psi_fn)
    : target_fn_(std::move(target_fn)),
      orbital_vjp_fn_(std::move(orbital_vjp_fn)),
      cfg_(cfg),
      custom_scf_log_psi_fn_(std::move(custom_scf_log_psi_fn)) {
  if (cfg_.scf_fraction < 0.0 || cfg_.scf_fraction > 1.0) {
    throw std::invalid_argument("PretrainConfig::scf_fraction must lie in [0, 1]");
  }
}

double Pretrainer::evaluate_loss_and_grad(const Wavefunction& wf,
                                          core::ConstMatrixView walkers_b_x_kd,
                                          double* grad_params_out,
                                          core::ThreadArenaPool& pool) const {
  const std::size_t B = walkers_b_x_kd.rows();
  if (B == 0) return 0.0;

  const SystemSpec& sys = wf.system();
  const std::size_t na = sys.n_alpha();
  const std::size_t nb = sys.n_beta();
  const std::size_t ne = sys.num_electrons();
  const std::size_t ndim = static_cast<std::size_t>(sys.ndim);
  const std::size_t D = ne * ndim;
  const std::size_t K_cfg = cfg_.states > 0 ? static_cast<std::size_t>(cfg_.states) : 1;
  const std::size_t K_state = K_cfg;
  const std::size_t np = wf.num_params();

  if (walkers_b_x_kd.cols() != K_cfg * D) {
    throw std::invalid_argument("Pretrainer::evaluate_loss_and_grad: walker column count mismatch");
  }

  std::vector<double> walker_losses(B, 0.0);
  core::Tensor<double> walker_grads;
  const bool need_grad = (grad_params_out != nullptr && np > 0);
  if (need_grad) {
    walker_grads.resize({B, np}, true);
  }

  core::parallel_for_walkers(
      B, 0ULL, 0ULL,
      [&](std::size_t b, core::Arena& arena, core::PCG64&) {
        double loss_b = 0.0;
        double* grad_b = need_grad ? walker_grads.matrix_view().row_ptr(b) : nullptr;
        ScfTargetOrbitals target;
        NetworkOrbitals fwd;

        for (std::size_t c = 0; c < K_cfg; ++c) {
          core::ConstMatrixView R_cfg(walkers_b_x_kd.row_ptr(b) + c * D, ne, ndim);
          target_fn_(R_cfg, target, arena);

          double loss_cfg = 0.0;
          const auto compute_loss_and_cotangent = [&](const NetworkOrbitals& orbs,
                                                      NetworkOrbitals* cot_ptr) {
            const std::size_t ndet = orbs.num_dets;
            if (orbs.num_states != K_state || ndet == 0) {
              throw std::runtime_error("Pretrainer: NetworkOrbitals shape mismatch");
            }
            if (cot_ptr != nullptr) {
              cot_ptr->allocate(K_state, ndet, na, nb, cfg_.full_det, orbs.is_complex, true);
            }

            double l_acc = 0.0;
            const bool a_is_4d = (target.alpha.rank() == 4);
            const bool b_is_4d = (target.beta.rank() == 4);
            const std::size_t k_targ_a = a_is_4d ? target.alpha.dim(1) : 1;
            const std::size_t k_targ_b = b_is_4d ? target.beta.dim(1) : 1;
            if (cfg_.full_det) {
              const double denom =
                  static_cast<double>(B * K_cfg * K_state * ndet * ne * ne);
              const double inv_n = 1.0 / denom;
              for (std::size_t s = 0; s < K_state; ++s) {
                for (std::size_t k = 0; k < ndet; ++k) {
                  const std::size_t ka = k % k_targ_a;
                  const std::size_t kb = k % k_targ_b;
                  for (std::size_t i = 0; i < ne; ++i) {
                    for (std::size_t j = 0; j < ne; ++j) {
                      double t_val = 0.0;
                      if (i < na && j < na) {
                        t_val = a_is_4d ? target.alpha(s, ka, i, j) : target.alpha(s, i, j);
                      } else if (i >= na && j >= na) {
                        t_val = b_is_4d ? target.beta(s, kb, i - na, j - na)
                                        : target.beta(s, i - na, j - na);
                      }
                      const double d_re = orbs.full_re(s, k, i, j) - t_val;
                      const double d_im = orbs.is_complex ? orbs.full_im(s, k, i, j) : 0.0;
                      l_acc += (d_re * d_re + d_im * d_im) * inv_n;
                      if (cot_ptr != nullptr) {
                        cot_ptr->full_re(s, k, i, j) = 2.0 * d_re * inv_n;
                        if (orbs.is_complex) {
                          cot_ptr->full_im(s, k, i, j) = 2.0 * d_im * inv_n;
                        }
                      }
                    }
                  }
                }
              }
            } else {
              if (na > 0) {
                const double inv_na =
                    1.0 / static_cast<double>(B * K_cfg * K_state * ndet * na * na);
                for (std::size_t s = 0; s < K_state; ++s) {
                  for (std::size_t k = 0; k < ndet; ++k) {
                    const std::size_t ka = k % k_targ_a;
                    for (std::size_t i = 0; i < na; ++i) {
                      for (std::size_t j = 0; j < na; ++j) {
                        const double t_val =
                            a_is_4d ? target.alpha(s, ka, i, j) : target.alpha(s, i, j);
                        const double d_re = orbs.alpha_re(s, k, i, j) - t_val;
                        const double d_im = orbs.is_complex ? orbs.alpha_im(s, k, i, j) : 0.0;
                        l_acc += (d_re * d_re + d_im * d_im) * inv_na;
                        if (cot_ptr != nullptr) {
                          cot_ptr->alpha_re(s, k, i, j) = 2.0 * d_re * inv_na;
                          if (orbs.is_complex) {
                            cot_ptr->alpha_im(s, k, i, j) = 2.0 * d_im * inv_na;
                          }
                        }
                      }
                    }
                  }
                }
              }
              if (nb > 0) {
                const double inv_nb =
                    1.0 / static_cast<double>(B * K_cfg * K_state * ndet * nb * nb);
                for (std::size_t s = 0; s < K_state; ++s) {
                  for (std::size_t k = 0; k < ndet; ++k) {
                    const std::size_t kb = k % k_targ_b;
                    for (std::size_t i = 0; i < nb; ++i) {
                      for (std::size_t j = 0; j < nb; ++j) {
                        const double t_val =
                            b_is_4d ? target.beta(s, kb, i, j) : target.beta(s, i, j);
                        const double d_re = orbs.beta_re(s, k, i, j) - t_val;
                        const double d_im = orbs.is_complex ? orbs.beta_im(s, k, i, j) : 0.0;
                        l_acc += (d_re * d_re + d_im * d_im) * inv_nb;
                        if (cot_ptr != nullptr) {
                          cot_ptr->beta_re(s, k, i, j) = 2.0 * d_re * inv_nb;
                          if (orbs.is_complex) {
                            cot_ptr->beta_im(s, k, i, j) = 2.0 * d_im * inv_nb;
                          }
                        }
                      }
                    }
                  }
                }
              }
            }
            loss_cfg = l_acc;
          };

          bool cotangent_called = false;
          orbital_vjp_fn_(
              wf, R_cfg, fwd,
              [&](const NetworkOrbitals& o, NetworkOrbitals& cot_out) {
                cotangent_called = true;
                compute_loss_and_cotangent(o, &cot_out);
              },
              grad_b, arena);

          if (!cotangent_called) {
            compute_loss_and_cotangent(fwd, nullptr);
          }
          loss_b += loss_cfg;
        }
        walker_losses[b] = loss_b;
      },
      pool);

  double total_loss = 0.0;
  for (std::size_t b = 0; b < B; ++b) {
    total_loss += walker_losses[b];
  }

  if (grad_params_out != nullptr) {
    std::memset(grad_params_out, 0, np * sizeof(double));
    if (np > 0) {
      for (std::size_t b = 0; b < B; ++b) {
        core::linalg::axpy(np, 1.0, walker_grads.matrix_view().row_ptr(b), grad_params_out);
      }
    }
  }

  return total_loss;
}

PretrainHistory Pretrainer::run(
    Wavefunction& wf,
    core::MatrixView<double> walkers_b_x_kd,
    std::uint64_t base_seed,
    const std::function<void(int step, double loss, double pmove)>& logger,
    core::ThreadArenaPool& pool) const {
  PretrainHistory hist;
  if (cfg_.iterations <= 0) return hist;
  hist.losses.reserve(static_cast<std::size_t>(cfg_.iterations));
  hist.pmoves.reserve(static_cast<std::size_t>(cfg_.iterations));

  const std::size_t np = wf.num_params();
  std::vector<double> params(np, 0.0);
  std::vector<double> grads(np, 0.0);
  std::vector<double> adam_m(np, 0.0);
  std::vector<double> adam_v(np, 0.0);
  if (np > 0) {
    wf.get_params(params.data());
  }

  LegacyMcmcConfig mcmc_cfg;
  mcmc_cfg.steps = cfg_.mcmc_steps;
  mcmc_cfg.blocks = 1;
  mcmc_cfg.scale_by_nuclear_distance = false;

  double b1_pow = 1.0;
  double b2_pow = 1.0;

  for (int t = 0; t < cfg_.iterations; ++t) {
    // 1. Evaluate MSE loss & parameter gradients on current walker configurations
    const double loss_val =
        evaluate_loss_and_grad(wf, walkers_b_x_kd, np > 0 ? grads.data() : nullptr, pool);

    // 2. Optax-exact bias-corrected Adam parameter update (`optax.adam(learning_rate)`)
    if (np > 0) {
      b1_pow *= cfg_.adam_b1;
      b2_pow *= cfg_.adam_b2;
      const double inv_bc1 = 1.0 / (1.0 - b1_pow);
      const double inv_bc2 = 1.0 / (1.0 - b2_pow);
      for (std::size_t i = 0; i < np; ++i) {
        const double g = grads[i];
        adam_m[i] = cfg_.adam_b1 * adam_m[i] + (1.0 - cfg_.adam_b1) * g;
        adam_v[i] = cfg_.adam_b2 * adam_v[i] + (1.0 - cfg_.adam_b2) * (g * g);
        const double m_hat = adam_m[i] * inv_bc1;
        const double v_hat = adam_v[i] * inv_bc2;
        params[i] -= cfg_.learning_rate * m_hat / (std::sqrt(v_hat) + cfg_.adam_eps);
      }
      wf.set_params(params.data());
    }

    // 3. Advance MCMC walkers (`steps = 1`, `width = 0.02`) on mixture wavefunction
    double pmove = 0.0;
    if (cfg_.mcmc_steps > 0) {
      PretrainMixtureWavefunction mix_wf(
          wf, target_fn_, custom_scf_log_psi_fn_, cfg_.scf_fraction, cfg_.states);
      pmove = legacy_mcmc_step(
          mix_wf, walkers_b_x_kd, cfg_.mcmc_width, mcmc_cfg, base_seed, static_cast<std::uint64_t>(t), pool);
    }

    hist.losses.push_back(loss_val);
    hist.pmoves.push_back(pmove);
    if (logger) {
      logger(t, loss_val, pmove);
    }
  }

  return hist;
}

}  // namespace ferminet::vmc
