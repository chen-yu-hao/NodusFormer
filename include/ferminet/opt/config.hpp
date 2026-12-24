#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "ferminet/core/rng.hpp"
#include "ferminet/core/tensor.hpp"
#include "ferminet/opt/lifecycle_controller.hpp"
#include "ferminet/opt/optimizers.hpp"
#include "ferminet/system.hpp"

namespace ferminet::opt {

inline constexpr double kAngstromToBohr = 1.0 / 0.52917721067;  // `utils/units.py` (`ANGSTROM_BOHR = 0.52917721067`)
inline constexpr double kBohrToAngstrom = 0.52917721067;

/// Periodic table element entry matching `ferminet/utils/elements.py` ($Z = 0 \dots 118$).
struct ElementInfo {
  const char* symbol = "X";
  int atomic_number = 0;
  int period = 0;
  int explicit_spin = -1;  ///< `-1` -> infer from main-group Hund's rules

  int group() const noexcept;
  int spin_config() const;
  int nalpha() const { return (atomic_number + spin_config()) / 2; }
  int nbeta() const { return (atomic_number - spin_config()) / 2; }
};

const ElementInfo& element_by_z(int z);
const ElementInfo& element_by_symbol(const std::string& symbol);

/// Exact Hund's-rule electron initialization around nuclei (`train.py:85-239` `init_electrons`):
///   1. Assigns per-atom valence `(n_alpha - core/2, n_beta - core/2)`.
///   2. Searches random atom spin flips up to `max_iter = 10,000` until `(sum n_a, sum n_b) == sys.nspins`
///      (falling back to origin-centered Gaussian if unmatched).
///   3. Orders all `n_alpha` centers followed by all `n_beta` centers, adds `N(0, init_width^2)` jitter,
///      and wraps into the primitive simulation cell if `sys.pbc.enabled`.
/// Returns `[batch_size, sys.coord_dim()]` walker coordinate tensor.
core::Tensor<double> init_electrons(const SystemSpec& sys,
                                    std::size_t batch_size,
                                    double init_width,
                                    core::PCG64& rng,
                                    std::size_t max_iter = 10000);

// =============================================================================
// Full Strongly-Typed Configuration Tree (`base_config.py` & `configs/*`)
// =============================================================================

struct GenEcpConfig {
  bool enabled = false;
  std::string path;
  std::vector<std::string> species;
  int up_to_l = 2;
  std::string quadrature_id = "icosahedron_12";
};

struct PseudoHamiltonianConfig {
  bool enabled = false;
  std::string path;
  std::vector<std::string> species;
};

struct RelativisticConfig {
  std::string hamiltonian = "none";          ///< `"none"|"zora"|"zora_so"|"so_ecp"`
  double speed_of_light = 137.035999084;
  std::string zora_potential = "nuclear";    ///< `"nuclear"|"screened"|"atomic"|"atomic_sapa"`
  bool spin_orbit = false;
  bool nuclear_singularity = true;
  double singularity_radius = 0.0;           ///< `<= 0` -> `max(0.5, 1/Z)`
  std::string spin_representation;           ///< `""` (auto) | `"discrete"` | `"continuous"`
  int spin_backbone_max_electrons = 24;
  bool so_adapted_orbitals = true;
  bool thomson_cusp = true;
  int marginal_spin_max_electrons = 8;
  std::string so_screening = "none";         ///< `"none"|"boettger"`
  bool has_target_mj = false;
  double target_mj = 0.0;
  int mj_projection_order = 4;
  int so_ecp_quad_points = 26;               ///< `12|14|26|38|50`
  std::string so_ecp;
  std::string j0_projection;                 ///< `""|"T"|"O"|"D4_A2"`
};

struct SystemConfig {
  std::array<int, 2> electrons{0, 0};
  int ndim = 3;
  int parity = 0;                            ///< `0`, `+1`, or `-1` inversion parity projection
  std::vector<Atom> molecule;
  int charge = 0;
  int spin = 0;
  std::string units = "bohr";  ///< `"bohr"` or `"angstrom"`
  int states = 0;              ///< `0` -> ground state; `K >= 1` -> `K` excited states
  LatticeSpec pbc_lattice{};
  std::string ecp;             ///< e.g. `"ccecp"`
  std::string ecp_quadrature_id = "icosahedron_12";
  GenEcpConfig gen_ecp{};
  PseudoHamiltonianConfig pseudo_hamiltonian{};
  RelativisticConfig relativistic{};
  std::string make_local_energy_fn;

  SystemSpec to_system_spec() const;
};

struct McmcConfig {
  int burn_in = 100;
  int restore_burn_in = -1;  ///< `< 0` auto (30 sweeps on cross-sampler/external restore); `0` off; `> 0` explicit
  int steps = 10;
  double init_width = 0.8;
  double move_width = 0.02;
  int adapt_frequency = 100;
  bool use_hmc = false;
  int num_leapfrog_steps = 10;
  int blocks = 1;
  bool scale_by_nuclear_distance = false;
  std::string kernel = "legacy";           ///< `"legacy"|"rwmh"|"multiscale_rwmh"|"unr_mala"|"unr_ghmc"|"single_electron"|"hybrid"`
  std::string adapt_mode = "dual_averaging";///< `"dual_averaging"|"robbins_monro"|"legacy"|"none"`
  double target_acceptance = 0.0;          ///< `<= 0` -> auto (`0.68` GHMC, `0.574` MALA/hybrid, `0.42` MS-RWMH, `0.50` RWMH/SE)
  std::string scale_mode = "softmin";      ///< `"none"|"softmin"|"min"|"harmonic"`
  double core_scale = 0.5;
  std::string drift_damping = "unr";       ///< `"unr"|"barker"|"tamed"|"clipped"`
  double max_drift_norm = 1.5;
  double momentum_persistence = 0.0;       ///< `> 0` -> GHMC persistence; auto `0.70` for `"unr_ghmc"`
  std::optional<bool> metric_drift;        ///< `nullopt` -> auto (`true` for `"unr_ghmc"`, `false` otherwise)
  int single_electron_steps = 0;
  int mtm_trials = 4;
  bool spin_sampling = false;
  int spin_flips = 0;
};

struct SmcConfig {
  bool enabled = false;
  double ess_threshold = 0.5;
  std::string resampling = "systematic";   ///< `"systematic"|"global_systematic"`
  double log_weight_clip = 2.0;
  bool adaptive_steps = false;
  int min_steps = 2;
  int max_steps = 20;
};

struct SymmetrySubConfig {
  bool enabled = false;
  double weight = 0.0;
  double omega_symm_var = 0.0;
  bool equalize_residuals = false;
  double clip_log_ratio = 10.0;
  double clip_symm_ratio = 5.0;
  double rollback_threshold = 0.5;
  int rollback_interval = 0;
  std::string group;                    ///< `"d6h"|"c3"|"mirror"|"inversion"|"rotation"|"so3"|"c2v"|"d2h"|"d_inf_h"|"c3v"|"cs"`
  std::string irrep;                    ///< e.g. `"1A2u"`, `"3E1u"`, `"A"`, `"E"`, `"A1"`, `"1P_u"`
  bool spin_flip = false;
  int spin_parity = 0;
  std::string primary_axis = "y";       ///< `"y"` or `"x"` for planar `D_{6h}` frame
  int component = 0;                    ///< `0` or `1` component for 2D `E` irreps
  bool include_inversion = false;       ///< Append explicit inversion operator in `D_{6h}`
  bool use_c3_only = true;              ///< Use `K_{C3}` (default) vs `K_{C6}` in `D_{6h}`
  double random_so3_weight = 0.0;       ///< Random Haar `SO(3)` penalty weight (atomic `L = 0`)
  double log_ratio_clip = 30.0;         ///< Clamp `|ln|Psi(gR)/Psi(R)||` for stability
  int axis = 2;                         ///< Axis `0=x, 1=y, 2=z` for `c3`/`mirror`/`rotation`
  double target = 1.0;                  ///< Eigenvalue target for `mirror`/`inversion`/`rotation`
  double angle = 0.0;                   ///< Rotation angle (radians) for `group == "rotation"`
  std::array<double, 3> origin{0.0, 0.0, 0.0};  ///< Symmetry center `(x, y, z)` in Bohr
};

struct FermiNetArchConfig {
  std::vector<std::pair<int, int>> hidden_dims{{256, 32}, {256, 32}, {256, 32}, {256, 32}};
  bool use_last_layer = false;
  bool separate_spin_channels = false;
  std::vector<int> schnet_electron_electron_convolutions;
  int nuclear_embedding_dim = 0;
  std::vector<int> electron_nuclear_aux_dims;
};

struct PsiformerArchConfig {
  int num_layers = 4;
  int num_heads = 4;
  int heads_dim = 64;
  std::vector<int> mlp_hidden_dims{256};
  bool use_layer_norm = true;
  std::string norm_type;             ///< `""` (auto) | `"none"` | `"layer"` | `"rms"`
  std::string norm_position = "post";///< `"post"` or `"pre"`
  bool final_norm = false;
  bool mlp_linear_out = false;
  double residual_init_scale = 1.0;
  int spin_in_backbone = -1;         ///< `-1` = auto, `0` = false, `1` = true
};

struct LapNetArchConfig {
  int num_layers = 4, num_heads = 4, heads_dim = 64, num_local_updates = 2;
  bool use_layer_norm = false, use_input_bias = true, use_backbone_bias = true;
  bool rescale_inputs = true;
  bool abs_isotropic = true;
  double jastrow_alpha_init = 1.;
};

struct NodusFormerArchConfig {
  int num_layers = 4;
  int embed_dim = 256;
  int num_heads = 4;
  int heads_dim = 64;
  int qk_dim = 64;
  std::vector<int> mlp_hidden_dims{256};
  std::optional<std::vector<int>> dense_steps;  ///< Unset derives `{1, ..., num_layers - 1}` (`{1, 2, 3}` for `num_layers = 4`).
  bool use_layer_norm = true;
  int lowrank_rank = 32;
  bool use_neural_pair_jastrow = true;
  int pair_jastrow_ctx_dim = 16;
  int pair_jastrow_hidden_dim = 48;
  double pair_jastrow_scale = 0.2;
  double pair_jastrow_r0 = 3.5;
  double pair_jastrow_cutoff = 0.0;
  std::string attn_mode = "dense_v";  ///< `"dense_v"` (default), `"dense_q"`, or `"hybrid"`
  bool use_attn_out_proj = false;          ///< Cross-head linear output projection `o_w` on L0 & dense attn
  bool use_det_weights = false;            ///< Gauge-safe zero-mean centered `det_log_weights`
  double envelope_sigma_min = 0.0;         ///< Smooth positive floor (`beta = 10`) on isotropic/bottleneck envelope `sigma` (`0` = off)
  std::string pair_rbf_profile = "legacy"; ///< `"legacy"` (c=0.30) or `"core_resolved"` (c=0.12)
  bool use_l0_residual = false;             ///< Add 1e `g_0` residual skip into L0 many-body stream `a_0`
  bool use_mb_jastrow = false;              ///< Add O(N^2)-Jet permutation-invariant many-body Jastrow `sum_i MLP(a_i)`
  int mb_jastrow_hidden_dim = 48;           ///< Hidden width of many-body Jastrow MLP on `a_i`
  bool use_en_jastrow = false;             ///< Analytic 1e electron-nuclear Padé cusp Jastrow `J_eN`
  double en_jastrow_init_cusp_frac = 0.0;  ///< Initial `c_I / Z_I` fraction for `J_eN` (`0` = neutral, `0.5` = p-wave Kato cusp)
  bool normalize_envelope_pi = false;      ///< Per-column RMS-normalized `envelope_*/pi` (`<pi, grad_pi> = 0`)
  bool normalize_lowrank_heads = false;    ///< Per-det RMS-normalized `orbital_lr` & `lowrank_v` (`<W_k, dW_k> = 0`)
  bool zora_envelope_init = false;         ///< Initialize `env_1e/sigma` spanning `[1.0, Z_I]` across orbitals on atom `I`
  bool lowrank_v_kfac_kronecker = false;   ///< Factor `lowrank_v` as `K` `[R, N]` Kronecker KFAC blocks instead of Diagonal

};

struct FirNodusFormerArchConfig {
  int num_layers = 4;
  int embed_dim = 256;
  int num_heads = 4;
  int heads_dim = 16;
  int qk_dim = 8;
  std::vector<int> mlp_hidden_dims{256};
  std::optional<std::vector<int>> dense_steps;  ///< Unset (`nullopt`) derives schedule; `{}` -> 0 dense steps.
  bool use_layer_norm = true;
  int lowrank_rank = 16;
  bool use_neural_pair_jastrow = true;
  int pair_jastrow_ctx_dim = 16;
  int pair_jastrow_hidden_dim = 48;
  double pair_jastrow_scale = 0.2;
  double pair_jastrow_r0 = 3.5;

  // Finite-range smooth p=4 C^2 cutoffs & GPU graph neighbor-cap hints:
  double ee_cutoff = 5.0;
  double en_cutoff = 20.0;
  double envelope_cutoff = 0.0;
  double jastrow_cutoff = 0.0;
  int max_ee_neighbors = 64;
  int max_en_neighbors = 64;

  // FiRE O(N) spin-separated global register cross-attention Jastrow:
  bool use_register_jastrow = true;
  int num_registers = 16;
  int register_dim = 16;
  int register_mlp_dim = 128;
};

struct NetworkConfig {
  std::string network_type = "ferminet";  ///< `"ferminet"`, `"psiformer"`, `"lapnet"`, `"nodusformer"`, or `"fir_nodusformer"`
  bool complex_output = false;
  bool spinor = false;
  int determinants = 16;
  bool full_det = true;
  bool bias_orbitals = false;
  bool rescale_inputs = false;
  bool zora_features = false;
  std::string jastrow = "default";        ///< `"default"|"none"|"simple_ee"|"spatial_ee"`
  std::string envelope = "isotropic";     ///< `"isotropic"|"diagonal"|"full"|"bottleneck"|"null"|"sto"|"sto_poly"|"multiwave"`
  std::string make_feature_layer_fn;
  std::string make_envelope_fn;
  FermiNetArchConfig ferminet{};
  PsiformerArchConfig psiformer{};
  LapNetArchConfig lapnet{};
  NodusFormerArchConfig nodusformer{};
  FirNodusFormerArchConfig fir_nodusformer{};
  SymmetrySubConfig symmetry_projection{};
};

struct WqmcConfig {
  double huber_delta = 1.0;
  double score_clip = 5.0;
  double grad_clip = 1.0;
};

struct VmcOverlapConfig {
  std::vector<double> weights;
  double overlap_penalty = 1.0;
};

struct BasisAnchorConfig {
  bool enabled = false;
  int target_state = 1;
  std::string basis = "cc-pvdz";
  std::vector<double> penalty_weights;
  std::string estimator = "guiding";  ///< `"guiding"` or `"two_chain"`
  double guiding_weight = 0.25;
  int anchor_batch_size = 4096;
  int pretrain_orbital_iterations = 500;
  int pretrain_iterations = 1000;
  double pretrain_lr = 1.0e-3;
  double pretrain_wf_lr = 1.0e-4;
  double clip_overlap = 5.0;
};

struct MaxMinAnchorConfig {
  bool enabled = false;
  int subspace_dim = 4;
  int num_targets = 2;
  double stiefel_lr = 0.05;
  int stiefel_steps = 5;
  std::string retraction = "cayley";  ///< `"cayley"` or `"polar"`
  double penalty_weight = 2.0;
  double m_clip = 5.0;
  int anchor_batch_size = 4096;
};

struct CoreHoleConfig {
  bool enabled = false;
  int atom = 0;                          ///< Target atom index `A` in `system.molecule`
  int spin = 1;                          ///< Hole spin channel (`0 = alpha`, `1 = beta`)
  double lam = 100.0;                    ///< Penalty strength `\lambda` (Ha)
  double lam_init = 50.0;                ///< Initial `\lambda_0 = min(lam_init, lam)` for linear ramp
  int ramp_steps = 2000;                 ///< Ramp steps (`0` = constant; forced `0` when `optimizer == "none"`)
  int num_electrons = 3;                 ///< Top-`k` hole-channel electrons closest to atom `A`
  std::string estimator = "quadrature";  ///< `"quadrature"|"importance"|"stratified"`
  int num_samples = 16;                  ///< `M` r' samples per evaluated electron (`importance`)
  bool antithetic = true;                ///< Symmetric pairs `(A + u, A - u)` (`importance`, even `M`)
  int num_radial = 4;                    ///< Radial nodes / strata (`quadrature`, `stratified`)
  int num_angular = 6;                   ///< Spherical design size (`6` octahedral or `12` icosahedral)
  double quadrature_scale = 2.0;         ///< `\beta = quadrature_scale * 1.5 / <r>_\chi`
  int sample_electrons = 1;              ///< `0` (sum top-`k`) or `1` (unbiased HT single-electron sampling)
  double ht_eps = 0.01;                  ///< Defensive uniform floor in `[0, 1]` for HT sampling
  bool eval_deterministic_electrons = true;  ///< Auto-switch `sample_electrons -> 0` when `optimizer == "none"`
  double proposal_power = 2.0;           ///< Proposal fit exponent `q ~ <|\chi|^p>`
  int proposal_components = 6;           ///< Number of NNLS components (excluding broad tail)
  double proposal_broad_weight = 0.05;   ///< Broad safety component weight
  double log_ratio_clip = 50.0;          ///< Clamp `ln|Psi(R')| - ln|Psi(R)|` (`<= 0` disables)
  std::string chi_source = "delta_scf";  ///< `"delta_scf"|"neutral_hf"|"file"`
  std::string chi_file;                  ///< Optional `.npz` orbital file path (for `chi_source == "file"`)
  std::string basis = "cc-pCVTZ";        ///< GTO basis for `\chi` construction
  bool pretrain_delta_scf = true;        ///< Pretrain on Delta-SCF core-hole determinant
};

struct LandscapeConfig {
  // #2 Adaptive Tempered-Born Importance Sampling ("Looking Elsewhere" |Psi|^alpha-MCMC):
  bool tempered_mcmc = false;
  double alpha_init = 1.6;
  double alpha_min = 1.2;
  double ess_target_start = 0.35;
  double ess_target_end = 0.90;
  double alpha_anneal_frac = 0.80;
  double alpha_ctrl_gain = 0.10;
  double logw_clip = 4.0;

  // #8 Adiabatic Electronic Homotopy Continuation (Homotopy-VMC: Over-Repulsion & Soft-V_ee):
  bool homotopy = false;
  double vee_scale_init = 1.0;
  double vee_soft_eps_init = 0.0;
  double homotopy_frac = 0.25;

  // #7 Exact Off-Policy Multi-Step Importance-Reweighted Natural Proximal VMC (OP-NP):
  int off_policy_steps = 1;
  double off_policy_ess_min = 0.60;
  double off_policy_kl_max = 0.25;
  double off_policy_logr_clip = 2.5;
  double off_policy_se_mult = 1.0;

  // FS-coupled adaptive MCMC rejuvenation:
  double adaptive_rejuv_fs_thresh = 0.0;
  int adaptive_rejuv_extra_steps = 0;

  // Parameter EMA evaluation cadence (0 = legacy ewmean alias, >0 = evaluate true E_L(ema_params)):
  int ema_eval_every = 0;

  bool any_active() const noexcept {
    return tempered_mcmc || homotopy || off_policy_steps > 1 ||
           (adaptive_rejuv_fs_thresh > 0.0 && adaptive_rejuv_extra_steps > 0) ||
           ema_eval_every > 0;
  }
};

struct SecondOrderConfig {
  // #6 Correlated-Sampling Multi-Damping Trust Region (CS-LM-TR):
  bool cs_tr = false;                     ///< Enable CS-LM-TR multi-damping correlated-sampling trust region
  int cs_every = 4;                       ///< Run CS-LM-TR every K_cs steps (1..100)
  int cs_warmup_steps = 0;                ///< Steps before first CS-LM-TR verification
  double cs_ess_min = 0.70;               ///< Stage 1 normalized ESS pruning threshold
  double cs_ucb_kappa = 0.5;              ///< UCB conservative selection weight (dE + kappa * SE)
  double cs_nc_min = 5.0e-4;              ///< Lower bound for adapted trust-region norm_constraint
  double cs_nc_max = 2.0e-2;              ///< Upper bound for adapted trust-region norm_constraint
  double cs_damping_min = 1.0e-6;         ///< Lower bound for adapted damping lambda_t
  double cs_damping_max = 1.0;            ///< Upper bound for adapted damping lambda_t
  double cs_damping_factor = 4.0;         ///< Multiplicative candidate spread {lam/f, lam, f*lam}
  bool cs_use_scale_candidates = false;   ///< Use step-scale {2.0, 1.0, 0.5} instead of multi-damping

  // #5 Subspace-Projected Linear Method (Krylov / Multi-Damping SLM):
  bool slm = false;                       ///< Enable periodic Subspace-Projected Linear Method
  int slm_every = 8;                      ///< Run 1 SLM step every M_SLM steps (1 = every step)
  int slm_dim = 5;                        ///< Compact candidate subspace dimension k (1..8)
  double slm_fd_eps = 0.0;                ///< Directional E_L FD step (0 = auto: 2e-3 FP64 / 5e-3 FP32)
  double slm_log_psi_fd_eps = 0.0;        ///< Centered FD step for O*V when O is unmaterialized (0 = auto)
  double slm_diag_shift = 0.1;            ///< Initial diagonal stabilization shift a_0
  double slm_shift_min = 1.0e-4;          ///< Minimum adaptive diagonal shift
  double slm_shift_max = 100.0;           ///< Maximum adaptive diagonal shift
  double slm_xi = 0.5;                    ///< Toulouse-Umrigar nonlinear rescaling parameter xi in [0, 1]
  double slm_max_radius = 0.15;           ///< Fubini-Study step radius cap ||alpha||_2 <= r_max
  double slm_ess_min = 0.70;              ///< Correlated-sampling ESS threshold for SLM acceptance
  double slm_ucb_kappa = 0.5;             ///< UCB weight for 3-shift correlated-sampling selection
  double slm_mad_clip = 5.0;              ///< Robust MAD outlier clip on dE and dE_L (<= 0 disables)
  double slm_svd_tol = 1.0e-5;            ///< Relative singular-value drop tolerance for Y = O_bar V
  int slm_warmup_steps = 10;              ///< Base steps before first SLM step

  bool any_enabled() const noexcept { return cs_tr || slm; }
};

struct OptimConfig {
  std::string objective = "vmc";     ///< `"vmc"|"wqmc"|"vmc_overlap"`
  std::int64_t iterations = 1000000;
  std::string optimizer = "kfac";    ///< `"none"|"adam"|"lamb"|"kfac"|"spring"|"kspring"|"ekspring"|"res"|"proximal_ekspring"|"adam_ekspring"|"lifecycle_ekspring"`
  int max_vmap_batch_size = 0;
  double clip_local_energy = 5.0;
  double clip_local_energy_late = 0.0; ///< `> 0` relaxes `clip_local_energy` linearly to this value starting at `clip_ramp_start` (`0` = off)
  std::int64_t clip_ramp_start = 0;    ///< Step where late-stage clip relaxation begins (`0` = immediate when `clip_local_energy_late > 0`)
  bool clip_median = false;
  bool center_at_clip = true;
  bool reset_if_nan = false;
  double ema_decay = 0.0;            ///< Evaluation parameter EMA decay in `(0, 1)` (`0` disables)
  std::int64_t ema_start_step = -1;  ///< `< 0`: legacy `iterations / 2`; `>= 0`: start EMA at explicit step (`0` = immediate)
  double spin_energy = 0.0;
  int restore_warmup_steps = -1;     ///< `< 0` auto (10 frozen-param curvature EMA steps on cold-opt restore); `0` off
  int init_warmup_steps = 0;         ///< `> 0` runs frozen-param curvature EMA warmup once before step 0
  int det_gauge_recenter_every = 0;  ///< `> 0` runs exact log-det gauge recentering every N steps (recommended `100` when `use_det_weights=true`)
  double det_gauge_flush_threshold = 0.05;  ///< `>= 0` deadzone on `max_log_s` (`0.05` = >5% scale drift before flushing Ring & invalidating eigenbases; small drift handled by exact `transport_kfac_curv`)
  double det_log_weight_floor = 0.0; ///< `< 0` clamps or softly pulls `alpha_k - max(alpha) >= floor`
  double det_log_weight_pull = 0.0;  ///< `> 0` smooth soft-tail pull rate in `(0, 1]` for `alpha_k < floor` (0 = hard clamp)
  std::int64_t det_log_weight_warmup_steps = 0;  ///< Holds `alpha_k = 0` for `t < warmup` while recentering orbitals
  double det_homeostat_floor = 0.0;              ///< `< 0` enables smooth alpha-only effective-logdet floor (e.g. `-2.0`; `0` = off)
  double det_homeostat_rate = 0.05;              ///< Proportional pull rate `gamma > 0` for lagging `u_k < floor`
  double det_homeostat_max_step = 0.02;          ///< Max per-step `alpha_k` nudge `> 0`
  std::int64_t det_homeostat_stop_step = 0;      ///< Sunset step (`0` = never stop; `> 0` e.g. `45000` stops before EMA)
  int det_mitosis_every = 0;                     ///< `> 0` revives dead determinants via O(eps^2) antithetic parent splitting every N steps (requires `use_det_weights`)
  double det_mitosis_min_prob = 2.0e-3;          ///< Dead-determinant mean-probability threshold in `(0, 1)`
  double det_mitosis_noise = 0.02;               ///< Antithetic relative RMS orthogonal perturbation on `orbital_lr` (or `orbital_1e` if `R==0`)
  int det_mitosis_max_per_event = 2;             ///< Max dead determinants revived per mitosis event (`>= 1`)
  std::int64_t det_mitosis_stop_step = 0;        ///< Sunset step (`0` = never stop; `> 0` e.g. `45000` stops before EMA)

  LrScheduleConfig lr{0.05, 1.0, 100000.0};
  AdamConfig adam{};
  LambConfig lamb{};
  KfacConfig kfac{};
  SpringConfig spring{};
  KSpringConfig kspring{};
  EkSpringConfig ekspring{};
  ResConfig res{};
  AdamEkSpringConfig adam_ekspring{};
  RobustOptConfig robust{};
  Round2OptConfig round2{};
  LifecycleOptConfig lifecycle{};
  SecondOrderConfig second_order{};
  WqmcConfig wqmc{};
  VmcOverlapConfig vmc_overlap{};
  SymmetrySubConfig symmetry{};
  BasisAnchorConfig basis_anchor{};
  MaxMinAnchorConfig maxmin_anchor{};
  CoreHoleConfig core_hole{};
  LandscapeConfig landscape{};

  /// Return the effective `EkSpringConfig` for `"res"` vs `"ekspring"`-family optimizers.
  EkSpringConfig resolved_ekspring_config() const noexcept {
    return (optimizer == "res") ? res.to_ekspring_config() : ekspring;
  }
};

/// Factory creating a polymorphic `Optimizer` instance from `OptimConfig` (`nullptr` for `"none"`).
std::unique_ptr<Optimizer> make_optimizer(const OptimConfig& cfg,
                                          const std::vector<ParamBlockMeta>& blocks,
                                          std::size_t num_params,
                                          const double* init_params = nullptr);

struct LogConfig {
  int stats_frequency = 1;
  double save_frequency = 10.0;  ///< Minutes between periodic checkpoints
  std::string save_path;
  std::string restore_path;
};

struct PretrainConfig {
  std::string method = "hf";        ///< `"hf"`, `"cisd"`, or `"none"`
  int iterations = 1000;
  std::string basis = "sto-6g";
  double scf_fraction = 0.0;
  std::string optimizer = "adam";   ///< `"adam"` or `"lamb"`
  double lr = 3.0e-4;               ///< Pretraining learning rate
};

struct ObservablesConfig {
  bool s2 = false;
  bool dipole = false;
  bool density = false;
  std::string density_basis = "sto-6g";
  bool breit_pauli = false;
  double breit_pauli_width = 0.5;
  bool spin_orbit = false;
  bool has_spin_orbit_center = false;
  std::array<double, 3> spin_orbit_center{0.0, 0.0, 0.0};
  bool zora_scaled = false;
  bool bp_so_2e = false;
  double bp_so_2e_width = 0.0;
  SymmetrySubConfig symmetry{};
};

struct DebugConfig {
  bool deterministic = false;
  bool check_nan = false;
};

struct FermiNetConfig {
  std::size_t batch_size = 4096;
  bool use_x64 = true;
  std::string config_module = "base_config";

  SystemConfig system{};
  McmcConfig mcmc{};
  SmcConfig smc{};
  NetworkConfig network{};
  OptimConfig optim{};
  LogConfig log{};
  PretrainConfig pretrain{};
  ObservablesConfig observables{};
  DebugConfig debug{};

  /// Validate cross-field invariants (`train.py` & optimizer constructor checks); throws `std::invalid_argument` on error.
  void validate(std::size_t num_ranks = 1) const;

  /// Propagate top-level `optim.{lr, clip_local_energy, clip_median, center_at_clip}` into sub-configs.
  void sync_subconfigs() noexcept;

  /// Serialize to clean, human-readable JSON string.
  std::string to_json() const;

  /// Parse `FermiNetConfig` from a JSON string (supports partial override JSONs on top of defaults).
  static FermiNetConfig from_json(const std::string& json_text);

  static FermiNetConfig load_json_file(const std::string& path);
  void save_json_file(const std::string& path) const;

  /// Apply `--config.a.b=value` (or `a.b=value`) dotted-key CLI override!
  void apply_cli_override(const std::string& key_eq_value);
  void apply_cli_args(int argc, const char* const* argv);
};

// =============================================================================
// Built-In Factory Presets for All 20 Benchmark Config Modules (`configs/*`)
// =============================================================================

namespace presets {

FermiNetConfig make_atom(const std::string& symbol, int charge = 0, int spin_override = -1);
FermiNetConfig make_diatomic(const std::string& sym1, const std::string& sym2,
                             double bond_length, const std::string& units = "bohr");
FermiNetConfig make_ch4();
FermiNetConfig make_nh3();
FermiNetConfig make_c2h4();
FermiNetConfig make_hcl(double bond_length_bohr = 2.4086);
FermiNetConfig make_h4(double radius_bohr = 3.2843, double angle_deg = 85.0);
FermiNetConfig make_hn(int n_atoms = 10, double bond_length_bohr = 1.8);
FermiNetConfig make_organic(const std::string& molecule_name = "bicyclobutane");
FermiNetConfig make_heg(int n_alpha = 7, int n_beta = 7, double rs = 1.0);
FermiNetConfig make_li_excited(int num_states = 4);
FermiNetConfig make_li_wqmc();

// Excited-state benchmark suite (`configs/excited/*`):
void apply_psiformer_preset(FermiNetConfig& cfg);
void apply_nodusformer_preset(FermiNetConfig& cfg);
/// Compact NodusFormer profile with lower Jet cost and physics-informed initialization.
/// The legacy `apply_nodusformer_preset` remains unchanged for checkpoint compatibility.
void apply_nodusformer_compact_preset(FermiNetConfig& cfg);
/// Thin-1e / fat-many-body NodusFormer v2 S1 architecture preset
/// (`d_g=48, H=4, hd=16 -> d_a=64, qk=16, K=16, R=32, dense_v, Wo=true`, core_resolved RBF,
/// L0 residual, MB-Jastrow(48)). Leaves `system`, `optim`, `mcmc`, and `pretrain` untouched.
void apply_nodusformer_s1_preset(FermiNetConfig& cfg);
/// Thin-1e / fat-many-body NodusFormer v2 S2 architecture preset
/// (`d_g=64, H=4, hd=24 -> d_a=96, qk=16, K=24, R=32, dense_v, Wo=true`, core_resolved RBF,
/// L0 residual, MB-Jastrow(48)). Leaves `system`, `optim`, `mcmc`, and `pretrain` untouched.
void apply_nodusformer_s2_preset(FermiNetConfig& cfg);
/// Dispatch a named NodusFormer architecture preset (`"s1"`, `"s1_hybrid"`, `"s2"`, `"s2_hybrid"`,
/// `"s2_wide"`, `"s2_wide_hybrid"`, `"compact"`, `"default"`, plus `-`/`_` and `nodusformer_*` aliases).
void apply_nodusformer_tier_preset(FermiNetConfig& cfg, const std::string& tier);
void apply_fir_nodusformer_preset(FermiNetConfig& cfg);
void apply_spring_preset(FermiNetConfig& cfg, int rnc_order = 1);
void apply_kspring_preset(FermiNetConfig& cfg);
void apply_ekspring_preset(FermiNetConfig& cfg);
void apply_res_preset(FermiNetConfig& cfg,
                      std::size_t ring_slots = 16,
                      std::size_t subsample_size = 128,
                      int rnc_order = 2,
                      bool ck_ekfac = true);
void apply_ekspring_p1_preset(FermiNetConfig& cfg);
void apply_modern_sampler_preset(FermiNetConfig& cfg, bool enable_smc = false);

FermiNetConfig make_excited_atom(const std::string& symbol = "C", int num_states = 3);
FermiNetConfig make_carbon_dimer(int num_states = 4, double bond_length_bohr = 2.348);
FermiNetConfig make_twisted_ethylene(double torsion_deg = 90.0, int num_states = 3);
FermiNetConfig make_double_excitation(const std::string& name = "nitrosomethane", int num_states = 3);
FermiNetConfig make_benzene(int num_states = 3);
FermiNetConfig make_oscillator_eval(const std::string& symbol_or_mol = "Li");

/// Generic named preset dispatcher supporting all 20 module names (`"atom"`, `"ch4"`, `"heg"`, `"excited/benzene"`, etc.).
FermiNetConfig make_by_name(const std::string& preset_name);

}  // namespace presets

}  // namespace ferminet::opt
