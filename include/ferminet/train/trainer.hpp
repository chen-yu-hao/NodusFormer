#pragma once

#include "ferminet/net/lapnet.hpp"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "ferminet/core/parallel.hpp"
#include "ferminet/core/rng.hpp"
#include "ferminet/core/tensor.hpp"
#include "ferminet/ham/core_hole.hpp"
#include "ferminet/ham/hamiltonian.hpp"
#include "ferminet/ham/relativistic.hpp"
#include "ferminet/ham/scf.hpp"
#include "ferminet/net/spinor.hpp"
#include "ferminet/net/symmetry.hpp"
#include "ferminet/opt/checkpoint.hpp"
#include "ferminet/opt/config.hpp"
#include "ferminet/opt/optimizers.hpp"
#include "ferminet/opt/stats.hpp"
#include "ferminet/system.hpp"
#include "ferminet/vmc/anchors.hpp"
#include "ferminet/vmc/loss.hpp"
#include "ferminet/vmc/pretrain.hpp"
#include "ferminet/vmc/samplers.hpp"
#include "ferminet/wavefunction.hpp"

namespace ferminet::train {

net::LapNetConfig make_lapnet_config(const opt::NetworkConfig& nc, net::EnvelopeConfig env);

/// Runtime options that are not part of `opt::FermiNetConfig`.
struct TrainerOptions {
  std::uint64_t seed = 42;    ///< Master seed (walker init, MCMC, ECP rotations, param init)
  int num_threads = 0;        ///< OpenMP walker threads (`0` -> `omp_get_max_threads()`)
  bool verbose = true;        ///< Print per-step progress to stdout
  int print_every = 10;       ///< Progress print frequency (steps)
  bool write_outputs = true;  ///< Write `train_stats.csv` and `.npz` checkpoints into `log.save_path`
};

/// Per-step training telemetry.
struct TrainStepStats {
  std::int64_t step = 0;
  double energy = 0.0;        ///< Mean (unclipped) local energy (trace for ensemble states)
  double energy_imag = 0.0;
  double variance = 0.0;
  double ewmean = 0.0;
  double ewvar = 0.0;
  double pmove = 0.0;
  double mcmc_width = 0.0;
  double step_time_ms = 0.0;
  double mcmc_time_ms = 0.0;
  double energy_time_ms = 0.0;
  double update_time_ms = 0.0;
  opt::OptimizerStepStats opt{};
  std::vector<double> state_energies;  ///< `[S]` diagonal energies (multi-state only)
  double penalty = 0.0;                ///< Total penalty (overlap / anchor / symmetry + spin)
  double symm_penalty = 0.0;           ///< Mean ST-VMC Hermitian symmetry penalty
  double symm_err = 0.0;               ///< Max `|<K_i> - lambda_i|` across symmetry observables
  double symm_var = 0.0;               ///< Max `Var(K_i)` across symmetry observables
  std::vector<double> symm_op_means;   ///< Per-operator `<K_i>` expectation values
  double s2 = 0.0;
  double spin_pmove = 0.0;
  double ema_energy = 0.0;
  double zora_d_ibp = 0.0;
  double zora_d = 0.0;
  double zora_scaled_energy = 0.0;
  double e_so = 0.0;
  double sz = 0.0;
  double lz = 0.0;
  double jz = 0.0;
  double bp_sso = 0.0;
  double bp_soo = 0.0;
  double bp_so_2e = 0.0;
  double bp_mv = 0.0;
  double bp_d1 = 0.0;
  double bp_d2 = 0.0;
  double bp_ssc = 0.0;
  double bp_oo = 0.0;
  double bp_total = 0.0;
  bool has_core_hole = false;
  double core_hole_e_h = 0.0;
  double core_hole_n_chi = 0.0;
  double core_hole_var_e_h = 0.0;
  double core_hole_var_lam_n = 0.0;
  double core_hole_max_chi_excl = 0.0;
  double core_hole_lam = 0.0;
  int lifecycle_phase = -1;  ///< `0..5` when `lifecycle_ekspring` / `optim.lifecycle.enabled` active; `-1` otherwise
  bool finite = true;
};

/// Full `S x S` multi-state local energy matrix evaluation and non-symmetric eigenspectrum
/// (`Pfau et al., Science 2024` NES-VMC: `E_mat = E[Psi^{-1} H Psi]`, eigenvalues via LAPACK `dgeev`,
/// and leave-one-block-out jackknife standard errors for individual states and excitation gaps).
struct MultiStateEnergyMatrixReport {
  std::size_t num_states = 0;            ///< Number of states `S`
  std::size_t num_samples = 0;           ///< Total walker evaluations (`num_sweeps * B`)
  std::size_t num_valid_samples = 0;     ///< Finite walker evaluations included in the average
  int num_sweeps = 1;                    ///< Number of MCMC evaluation sweeps accumulated
  double trace_energy = 0.0;             ///< `Tr(E_mat) = sum_s Re(lambda_s)`
  double trace_variance = 0.0;           ///< Per-walker variance of `Tr(E_loc)`
  double trace_se = 0.0;                 ///< Jackknife standard error of `Tr(E_mat)`
  double max_imag_eigval = 0.0;          ///< `max_s |Im(lambda_s)|` (`0` for exact real spectrum)
  double asymmetry_norm = 0.0;           ///< Frobenius norm `||E_mat - E_mat^T||_F`
  double mean_pmove = 0.0;               ///< Mean MCMC acceptance across evaluation sweeps (`0` if 1 snapshot)
  bool used_ema_params = false;          ///< Whether EMA parameters were evaluated
  bool promoted_fp64 = false;            ///< Whether FP32 GPU state was promoted to FP64 for evaluation
  int eig_info = 0;                      ///< LAPACK `dgeev` return code (`0` = success)
  core::Tensor<double> energy_matrix;    ///< `[S, S]` mean `E[Psi^{-1} H Psi]`
  core::Tensor<double> energy_matrix_se; ///< `[S, S]` jackknife elementwise standard error
  std::vector<double> diag_energies;     ///< `[S]` diagonal `(E_mat)_{s,s}`
  std::vector<double> eigenvalues_re;    ///< `[S]` ascending real parts of `eig(E_mat)`
  std::vector<double> eigenvalues_im;    ///< `[S]` imaginary parts of `eig(E_mat)`
  std::vector<double> eigenvalues_se;    ///< `[S]` jackknife SE of `Re(lambda_s)`
  std::vector<double> excitation_energies;    ///< `[S]` vertical gaps `Re(lambda_s - lambda_0)`
  std::vector<double> excitation_energies_se; ///< `[S]` correlated jackknife SE of `lambda_s - lambda_0`
  core::Tensor<double> eigenvectors_re;  ///< `[S, S]` right eigenvectors (columns), real part
  core::Tensor<double> eigenvectors_im;  ///< `[S, S]` right eigenvectors (columns), imag part
};

/// Diagonalize `S x S` multi-state local energy matrix samples from `M` block weighted sums and
/// compute leave-one-block-out jackknife standard errors for `E_mat`, eigenvalues, and excitation gaps.
MultiStateEnergyMatrixReport finalize_energy_matrix_report(
    std::size_t num_states,
    std::size_t total_samples,
    std::size_t valid_samples,
    int num_sweeps,
    double trace_variance,
    double mean_pmove,
    bool used_ema_params,
    bool promoted_fp64,
    const std::vector<std::vector<double>>& block_mat_sums,
    const std::vector<double>& block_weights);

/// Wall-clock benchmark of the core training stages at the current state (ms per call).
struct BenchmarkReport {
  std::size_t batch_size = 0;
  std::size_t num_params = 0;
  int num_threads = 0;
  double log_psi_ms = 0.0;      ///< Batched `eval_log_psi`
  double local_energy_ms = 0.0; ///< Batched local energy (Forward-Laplacian + potentials [+ ECP])
  double mcmc_ms = 0.0;         ///< One MCMC sweep (`mcmc.steps` substeps)
  double param_grad_ms = 0.0;   ///< Batched `eval_param_grad`
  double train_step_ms = 0.0;   ///< Full `Trainer::step()` (MCMC + E_L + optimizer)
};

/// End-to-end VMC training driver wiring `opt::FermiNetConfig` -> `SystemSpec` -> network ->
/// pretraining -> sampler -> `ham::LocalEnergyEvaluator` -> loss -> optimizer -> checkpoints & stats.
class Trainer {
 public:
  explicit Trainer(opt::FermiNetConfig cfg, TrainerOptions opts = {});
  ~Trainer();

  Trainer(const Trainer&) = delete;
  Trainer& operator=(const Trainer&) = delete;

  // ---------------------------------------------------------------------------
  // Optional external inputs (call BEFORE `initialize()`)
  // ---------------------------------------------------------------------------

  /// Provide Hartree-Fock / CISD orbitals (e.g. from PySCF) for pretraining and default anchors.
  void set_scf_spec(ham::ScfSpec spec);

  /// Provide Frozen Density Embedding (FDE) external potential specification before `initialize()`.
  void set_fde_spec(const ham::FDEPotentialSpec& spec);

  /// Live hot-swap of Frozen Density Embedding (FDE) external potential (callable before or after
  /// `initialize()`, preserving wavefunction weights, walkers, and optimizer state).
  void update_fde(const ham::FDEPotentialSpec& spec);

  /// Register custom ECP specification (e.g. pseudized covalent link atom `C_cap`) before `initialize()`.
  void set_custom_ecp(const std::string& symbol, const ham::ECPAtomSpec& spec);
  void set_custom_ecps(std::unordered_map<std::string, ham::ECPAtomSpec> specs);
  void set_pp_per_element(std::unordered_map<std::string, std::string> pp_map);

  /// Provide Core-Hole projector orbital `\chi` specification before `initialize()`.
  void set_core_hole_spec(ham::CoreOrbitalSpec spec);

  /// Provide two-component complex GHF spinor orbitals (`[2*N_AO, N_e]`, e.g. from PySCF ZORA/SO-ECP GHF)
  /// for `SpinorWavefunction` pretraining.
  void set_spinor_ghf_spec(ham::SpinorGhfSpec spec);

  /// Provide custom / PySCF-parsed two-component `SOECPAtomSpec` entries keyed by element symbol.
  void set_custom_so_ecp_specs(std::unordered_map<std::string, ham::SOECPAtomSpec> specs);

  /// Provide frozen reference wavefunctions for `basis_anchor` (`k` anchors) or `maxmin_anchor`
  /// (`P` subspace references). Must outlive the Trainer (shared ownership).
  void set_anchor_references(std::vector<std::shared_ptr<const Wavefunction>> refs);

  /// Provide an explicit `PointGroupSymmetryConfig` (`symmetry_constraints.py`) for soft dual-penalty VMC.
  void set_point_group_symmetry(vmc::PointGroupSymmetryConfig symm_cfg);

  // ---------------------------------------------------------------------------
  // Lifecycle
  // ---------------------------------------------------------------------------

  /// Build system, wavefunction, Hamiltonian, sampler, loss, optimizer, walkers; restore checkpoint.
  void initialize();
  bool initialized() const noexcept { return initialized_; }

  /// Hartree-Fock pretraining (`pretrain.method == "hf"`); skipped (empty history) if no SCF available.
  vmc::PretrainHistory pretrain(int iterations = -1);

  /// MCMC burn-in without parameter updates (`steps < 0` -> `mcmc.burn_in`).
  void burn_in(int steps = -1);

  /// Frozen-parameter curvature EMA warmup (`steps` MCMC sweeps + Kronecker Fisher EMA accumulation).
  void warmup_curvature(int steps = 10);

  /// One full training (or inference, if `optimizer == "none"`) iteration.
  TrainStepStats step();

  /// Run `num_steps` iterations (`< 0` -> remaining `optim.iterations`). Callback may return `false` to stop.
  std::vector<TrainStepStats> run(std::int64_t num_steps = -1,
                                  const std::function<bool(const TrainStepStats&)>& callback = {});

  /// Measure stage timings (`iters` repetitions each) without changing parameters.
  BenchmarkReport benchmark(int iters = 5);

  /// Evaluate the full `S x S` NES-VMC local energy matrix `E[Psi^{-1} H Psi]` and diagonalize it
  /// (`dgeev`) with jackknife standard errors for individual state energies and excitation gaps.
  /// Preserves live parameters and walkers (no side effects on training state).
  MultiStateEnergyMatrixReport evaluate_energy_matrix(int num_sweeps = 1,
                                                      int mcmc_steps_per_sweep = -1,
                                                      bool use_ema = false);

  // ---------------------------------------------------------------------------
  // Checkpointing
  // ---------------------------------------------------------------------------
  std::string save_checkpoint(const std::string& dir = "");
  bool restore_checkpoint(const std::string& npz_path);

  // ---------------------------------------------------------------------------
  // Accessors
  // ---------------------------------------------------------------------------
  const opt::FermiNetConfig& config() const noexcept { return cfg_; }
  const SystemSpec& system() const noexcept { return sys_; }
  Wavefunction& wavefunction() noexcept { return *wf_; }
  const Wavefunction& wavefunction() const noexcept { return *wf_; }
  std::shared_ptr<Wavefunction> wavefunction_ptr() const noexcept { return wf_; }
  const Wavefunction& sampling_wavefunction() const noexcept { return *sample_wf_; }
  const ham::LocalEnergyEvaluator& hamiltonian() const noexcept { return *ham_; }
  core::Tensor<double>& walkers() noexcept { return walkers_; }
  const core::Tensor<double>& walkers() const noexcept { return walkers_; }
  core::Tensor<double>& walker_spins() noexcept { return walker_spins_; }
  const core::Tensor<double>& walker_spins() const noexcept { return walker_spins_; }
  const std::vector<double>& ema_params() const noexcept { return ema_params_; }
  std::int64_t current_step() const noexcept { return t_; }
  double mcmc_width() const noexcept;
  const std::vector<double>& last_local_energies() const noexcept { return el_re_; }
  const std::string& save_dir() const noexcept { return save_dir_; }
  std::size_t num_states() const noexcept { return num_states_; }
  bool has_scf() const noexcept { return static_cast<bool>(scf_wf_); }
  bool has_fde() const noexcept { return fde_spec_.has_value() && fde_spec_->enabled(); }
  bool has_core_hole() const noexcept { return core_hole_eval_ != nullptr; }
  const ham::ScfWavefunction* scf_wavefunction() const noexcept { return scf_wf_.get(); }

  /// Evaluate mean local energy & variance on the current walkers without updating anything.
  std::pair<double, double> evaluate_energy();

  /// Evaluate core-hole projector diagnostics `(e_h, n_chi, var_e_h, var_lam_n, max_chi_excl, lam)`
  /// on the current walkers without updating parameters.
  ham::CoreHoleBatchSummary evaluate_core_hole();

 private:
  struct OptimizerBundle;

  void build_system_and_hamiltonian();
  void build_wavefunction();
  void build_symmetry();
  void build_sampler();
  void build_optimizer();
  void build_anchor_objectives();
  void init_walkers();

  bool has_local_penalties() const noexcept {
    return symm_penalty_ != nullptr || cfg_.optim.spin_energy != 0.0 || core_hole_eval_ != nullptr;
  }
  double run_mcmc(std::uint64_t step_seed_idx, double* smc_weights, double* spin_pmove_out = nullptr);
  std::complex<double> eval_spinor_walker_energy(std::size_t w,
                                                 core::ConstMatrixView R,
                                                 core::PCG64& rng,
                                                 core::Arena& arena,
                                                 double* grad_re_out = nullptr,
                                                 double* grad_im_out = nullptr) const;
  void compute_local_energies(std::uint64_t step_idx, bool include_penalties = false);
  void evaluate_relativistic_observables(std::uint64_t step_idx, TrainStepStats& st);
  TrainStepStats update_parameters(std::uint64_t step_idx, const double* smc_weights);
  void fused_spring_update(std::uint64_t step_idx, const double* smc_weights, TrainStepStats& st);
  vmc::FullLocalEnergyFn make_full_local_energy_fn() const;
  vmc::RealLocalEnergyFn make_real_local_energy_fn() const;
  opt::CheckpointPayload make_checkpoint_payload() const;
  void log_step(const TrainStepStats& st);

  opt::FermiNetConfig cfg_;
  TrainerOptions opts_;
  bool initialized_ = false;

  SystemSpec sys_;  ///< Valence (core-stripped) system with effective charges
  std::size_t num_states_ = 1;
  std::unique_ptr<ham::LocalEnergyEvaluator> ham_;
  std::unique_ptr<ham::LocalEnergyEvaluator> ham_state_specific_;

  std::shared_ptr<Wavefunction> wf_;           ///< Trainable base network (owns parameters)
  std::shared_ptr<net::SpinorWavefunction> spinor_wf_;  ///< Non-null when two-component spinor active
  std::shared_ptr<Wavefunction> inner_scalar_wf_;       ///< Unwrapped base network when wrapped in `NuclearSingularityWavefunction`
  std::shared_ptr<Wavefunction> sample_wf_;    ///< Wavefunction sampled by MCMC (ensemble/trace wrapper or `wf_`)
  std::shared_ptr<Wavefunction> opt_wf_;       ///< Wavefunction differentiated by the optimizer (forwards set_params)
  std::unique_ptr<Wavefunction> ensemble_;     ///< `vmc::EnsembleWavefunction` / `StateTraceWavefunction`

  std::unique_ptr<net::SymmetryPenaltyEvaluator> symm_penalty_;
  std::unique_ptr<net::SymmetryObservableEvaluator> symm_obs_;
  std::optional<ham::CoreOrbitalSpec> core_hole_spec_;
  std::unique_ptr<ham::CoreHoleProjector> core_hole_eval_;
  ham::LambdaSchedule core_hole_schedule_{};

  std::shared_ptr<ham::ScfWavefunction> scf_wf_;
  std::optional<ham::FDEPotentialSpec> fde_spec_;
  std::unordered_map<std::string, ham::ECPAtomSpec> custom_ecp_specs_;
  std::unordered_map<std::string, std::string> pp_per_element_;
  bool has_ghf_spec_ = false;
  ham::SpinorGhfSpec ghf_spec_;
  std::unordered_map<std::string, ham::SOECPAtomSpec> custom_so_ecp_specs_;
  std::vector<std::shared_ptr<const Wavefunction>> anchor_refs_;
  std::optional<vmc::PointGroupSymmetryConfig> explicit_symm_cfg_;

  std::unique_ptr<vmc::QmcSampler> sampler_;
  vmc::SamplerState sampler_state_{};
  double legacy_width_ = 0.02;
  std::vector<double> legacy_pmoves_;

  std::unique_ptr<OptimizerBundle> optb_;
  std::unique_ptr<vmc::VmcLossEvaluator> vmc_loss_;
  std::unique_ptr<vmc::WqmcLossEvaluator> wqmc_loss_;
  std::unique_ptr<vmc::EnergyOverlapLossEvaluator> overlap_loss_;
  std::unique_ptr<vmc::BasisAnchorEvaluator> anchor_loss_;
  std::unique_ptr<vmc::MaxMinLossEvaluator> maxmin_loss_;
  std::unique_ptr<vmc::MaxMinAnchorOptimizer> maxmin_opt_;
  std::vector<core::Tensor<double>> anchor_cache_storage_;

  core::Tensor<double> walkers_;       ///< `[B, S * D]`
  core::Tensor<double> walker_spins_;  ///< `[B, N_e]` dynamical spins (`+-1` or `[0, 2*pi)`)
  std::vector<double> el_re_, el_im_;
  std::vector<double> el_eff_re_, el_eff_im_;
  std::vector<double> symm_pen_re_, s2_vals_;
  std::vector<double> core_hole_n_re_, core_hole_n_im_, core_hole_excl_;
  double last_core_hole_lam_ = 0.0;
  bool s2_vals_valid_ = false;
  bool grad_r_cached_ = false;
  std::vector<double> grad_r_re_cache_, grad_r_im_cache_;
  std::vector<double> theta_, grad_;
  std::vector<double> last_good_params_;
  core::Tensor<double> last_good_walkers_;
  bool has_good_snapshot_ = false;
  std::int64_t last_good_step_ = -1;
  double good_var_ema_ = 0.0;
  std::vector<double> ema_params_;
  bool ema_initialized_ = false;
  core::Tensor<double> score_matrix_;  ///< Fused SPRING `[B, P]` (reused, zero per-step allocation)

  std::int64_t t_ = 0;
  int pending_restore_burn_in_ = 0;
  int pending_restore_warmup_steps_ = 0;
  void run_pending_restore_warmup();
  opt::EwStats ew_{0.1};
  core::ThreadArenaPool pool_;
  std::unique_ptr<opt::CsvStatsWriter> csv_;
  std::unique_ptr<opt::PeriodicCheckpointer> ckpt_;
  std::string save_dir_;
};

/// Build linear hard-projection terms `(g_m, c_m)` from a `SymmetrySubConfig`.
std::vector<net::SymmetryTerm> build_symmetry_projection_terms(const opt::SymmetrySubConfig& sc);

/// Build Hermitian class-sum / random-SO(3) ST-VMC operators from a `SymmetrySubConfig`.
std::vector<net::SymmetryOp> build_symmetry_ops(const opt::SymmetrySubConfig& sc,
                                                double default_weight = 1.0);

/// Resolve active observable symmetry subconfig (falls back to `optim.symmetry` or `symmetry_projection`).
opt::SymmetrySubConfig resolve_symmetry_observable_config(const opt::FermiNetConfig& cfg);

/// Build a `ferminet::opt::FermiNetConfig` from a short CLI preset name
/// (`he`, `li`, `be`, `c`, `n`, `ne`, `h2`, `lih`, `n2`, `ch4`, `h4`, `c_ccecp`, or any `presets::make_by_name` key).
opt::FermiNetConfig make_preset(const std::string& name);

}  // namespace ferminet::train
