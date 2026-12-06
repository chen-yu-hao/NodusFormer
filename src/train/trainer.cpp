#include "ferminet/train/trainer.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <numeric>
#include <stdexcept>

#include "ferminet/ham/observables.hpp"
#include "ferminet/net/ferminet.hpp"
#include "ferminet/net/nodusformer.hpp"
#include "ferminet/net/psiformer.hpp"
#include "ferminet/net/symmetry.hpp"
#include "ferminet/opt/gram.hpp"

#if __has_include("ferminet/ham/hf.hpp")
#include "ferminet/ham/hf.hpp"
#define FERMINET_TRAIN_HAS_HF 1
#endif

namespace ferminet::train {

namespace {

using Clock = std::chrono::steady_clock;

double ms_since(Clock::time_point t0) {
  return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

std::string lower(std::string s) {
  for (auto& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  return s;
}

/// Evaluates through `eval_wf` (e.g. an ensemble wrapper) while routing `set_params` to the
/// parameter-owning base network, so every optimizer's `step_wavefunction` works uniformly.
class ParamForwardingWavefunction final : public Wavefunction {
 public:
  ParamForwardingWavefunction(const Wavefunction& eval_wf, Wavefunction& owner)
      : eval_(eval_wf), owner_(owner) {}

  const SystemSpec& system() const noexcept override { return eval_.system(); }
  std::size_t num_states() const noexcept override { return eval_.num_states(); }
  bool is_complex() const noexcept override { return eval_.is_complex(); }
  std::size_t num_params() const noexcept override { return owner_.num_params(); }
  const std::vector<ParamBlockMeta>& param_blocks() const noexcept override {
    return owner_.param_blocks();
  }
  void get_params(double* out) const override { owner_.get_params(out); }
  void set_params(const double* in) override { owner_.set_params(in); }

  PsiVal eval_log_psi(core::ConstMatrixView R, core::Arena& a) const override {
    return eval_.eval_log_psi(R, a);
  }
  JetEvalResult eval_jet(core::ConstMatrixView R, double* g, double* gp, core::Arena& a,
                         const double* L) const override {
    return eval_.eval_jet(R, g, gp, a, L);
  }
  PsiVal eval_param_grad(core::ConstMatrixView R, double* d, double* dp, core::Arena& a,
                         KfacBlockAccumulator* k) const override {
    return eval_.eval_param_grad(R, d, dp, a, k);
  }
  bool supports_single_electron() const noexcept override {
    return eval_.supports_single_electron();
  }
  std::unique_ptr<SingleElectronState> init_single_electron(core::ConstMatrixView R,
                                                            core::Arena& a) const override {
    return eval_.init_single_electron(R, a);
  }
  PsiVal ratio_single_electron(const SingleElectronState& s, std::size_t e, const double* p,
                               core::Arena& a) const override {
    return eval_.ratio_single_electron(s, e, p, a);
  }
  void ratios_single_electron_batch(const SingleElectronState& s, std::size_t e,
                                    core::ConstMatrixView np, PsiVal* out,
                                    core::Arena& a) const override {
    eval_.ratios_single_electron_batch(s, e, np, out, a);
  }
  void accept_single_electron(SingleElectronState& s, std::size_t e, const double* p,
                              core::Arena& a) const override {
    eval_.accept_single_electron(s, e, p, a);
  }

 private:
  const Wavefunction& eval_;
  Wavefunction& owner_;
};

net::EnvelopeKind envelope_kind(const std::string& name, bool pbc) {
  const std::string n = lower(name);
  if (n == "isotropic" || n.empty()) return pbc ? net::EnvelopeKind::kPbcMultiwave
                                                : net::EnvelopeKind::kIsotropic;
  if (n == "diagonal") return net::EnvelopeKind::kDiagonal;
  if (n == "full") return net::EnvelopeKind::kFull;
  if (n == "bottleneck") return net::EnvelopeKind::kBottleneck;
  if (n == "null") return net::EnvelopeKind::kNull;
  if (n == "sto") return net::EnvelopeKind::kSto;
  if (n == "sto_poly") return net::EnvelopeKind::kStoPoly;
  if (n == "multiwave") return net::EnvelopeKind::kPbcMultiwave;
  throw std::invalid_argument("Unknown network.envelope: " + name);
}

vmc::SamplerKernel sampler_kernel(const std::string& k) {
  const std::string n = lower(k);
  if (n == "rwmh") return vmc::SamplerKernel::kRwmh;
  if (n == "multiscale_rwmh") return vmc::SamplerKernel::kMultiscaleRwmh;
  if (n == "unr_mala") return vmc::SamplerKernel::kUnrMala;
  if (n == "unr_ghmc") return vmc::SamplerKernel::kUnrGhmc;
  if (n == "single_electron") return vmc::SamplerKernel::kSingleElectron;
  if (n == "hybrid") return vmc::SamplerKernel::kHybrid;
  throw std::invalid_argument("Unknown mcmc.kernel: " + k);
}

vmc::AdaptMode adapt_mode(const std::string& m) {
  const std::string n = lower(m);
  if (n == "robbins_monro") return vmc::AdaptMode::kRobbinsMonro;
  if (n == "legacy") return vmc::AdaptMode::kLegacy;
  if (n == "none") return vmc::AdaptMode::kNone;
  return vmc::AdaptMode::kDualAveraging;
}

void mean_var(const std::vector<double>& v, double& mean, double& var) {
  const std::size_t n = v.size();
  mean = 0.0;
  var = 0.0;
  if (n == 0) return;
  for (double x : v) mean += x;
  mean /= static_cast<double>(n);
  for (double x : v) var += (x - mean) * (x - mean);
  var /= static_cast<double>(n);
}

bool is_point_group_symmetry_subconfig(const opt::SymmetrySubConfig& sc) {
  if (!sc.enabled || sc.group.empty() || sc.irrep.empty()) return false;
  const std::string g = lower(sc.group);
  return (g == "c2v" || g == "d2h" || g == "d_inf_h" || g == "dinfh" || g == "c3v" || g == "cs");
}

std::optional<vmc::PointGroupSymmetryConfig> build_point_group_from_subconfig(
    const SystemSpec& sys,
    const opt::SymmetrySubConfig& sc) {
  if (!is_point_group_symmetry_subconfig(sc)) return std::nullopt;
  const std::string g = lower(sc.group);
  const double ws = (sc.weight > 0.0) ? sc.weight : 1.0;
  const double wv = (sc.omega_symm_var > 0.0) ? sc.omega_symm_var : ws;
  vmc::PointGroupSymmetryConfig pg;
  if (g == "c2v") {
    pg = vmc::build_c2v_symmetry(sys, sc.irrep, ws, wv, sc.equalize_residuals);
  } else if (g == "d2h" || g == "d_inf_h" || g == "dinfh") {
    pg = vmc::build_d2h_symmetry(sys, sc.irrep, ws, wv, sc.equalize_residuals);
  } else if (g == "c3v") {
    pg = vmc::build_c3v_symmetry(sys, sc.irrep, ws, wv, sc.equalize_residuals);
  } else if (g == "cs") {
    pg = vmc::build_cs_symmetry(sys, sc.irrep, ws, wv, sc.equalize_residuals);
  } else {
    throw std::invalid_argument(
        "optim.symmetry.group must be one of {'c2v','d2h','d_inf_h','c3v','cs'}, got: " + sc.group);
  }
  pg.clip_log_ratio = sc.clip_log_ratio;
  pg.clip_symm_ratio = sc.clip_symm_ratio;
  return pg;
}

}  // namespace

// =============================================================================
// Optimizer bundle (exactly one member is active)
// =============================================================================

struct Trainer::OptimizerBundle {
  std::string type = "none";
  std::unique_ptr<opt::AdamOptimizer> adam;
  std::unique_ptr<opt::LambOptimizer> lamb;
  std::unique_ptr<opt::KfacOptimizer> kfac;
  std::unique_ptr<opt::SpringOptimizer> spring;
  std::unique_ptr<opt::KSpringOptimizer> kspring;
  std::unique_ptr<opt::EkSpringOptimizer> ekspring;

  bool gradient_based() const noexcept { return type == "adam" || type == "lamb"; }
};

// =============================================================================
// Construction & initialization
// =============================================================================

Trainer::Trainer(opt::FermiNetConfig cfg, TrainerOptions opts)
    : cfg_(std::move(cfg)), opts_(opts), pool_(8ULL * 1024ULL * 1024ULL, opts.num_threads) {
  cfg_.sync_subconfigs();
}

Trainer::~Trainer() = default;

void Trainer::set_scf_spec(ham::ScfSpec spec) {
  scf_wf_ = std::make_shared<ham::ScfWavefunction>(std::move(spec));
}

void Trainer::set_fde_spec(const ham::FDEPotentialSpec& spec) {
  if (initialized_) {
    throw std::logic_error("Trainer::set_fde_spec must be called before initialize()");
  }
  spec.validate();
  fde_spec_ = spec;
}

void Trainer::set_anchor_references(std::vector<std::shared_ptr<const Wavefunction>> refs) {
  anchor_refs_ = std::move(refs);
}

void Trainer::set_point_group_symmetry(vmc::PointGroupSymmetryConfig symm_cfg) {
  explicit_symm_cfg_ = std::move(symm_cfg);
}

double Trainer::mcmc_width() const noexcept {
  return (cfg_.mcmc.kernel == "legacy") ? legacy_width_ : sampler_state_.width;
}

void Trainer::build_system_and_hamiltonian() {
  SystemSpec full = cfg_.system.to_system_spec();
  if (full.num_electrons() == 0) {
    throw std::invalid_argument("system.electrons must be set (n_alpha + n_beta > 0)");
  }

  ham::HamiltonianOptions hopts;
  hopts.pp_type = cfg_.system.ecp;
  if (cfg_.system.gen_ecp.enabled) {
    hopts.pp_type = cfg_.system.gen_ecp.path.empty() ? "gen_ecp" : cfg_.system.gen_ecp.path;
    hopts.pp_symbols = cfg_.system.gen_ecp.species;
  } else if (cfg_.system.pseudo_hamiltonian.enabled) {
    hopts.pp_type = "ph";
    hopts.pp_symbols = cfg_.system.pseudo_hamiltonian.species;
  }
  std::string quad = cfg_.system.ecp_quadrature_id;
  std::replace(quad.begin(), quad.end(), '_', '-');
  if (!quad.empty()) hopts.pp_options.quad_rule = quad;

  // Discover stripped core electrons, then rebuild the evaluator on the valence system.
  if (!hopts.pp_type.empty()) {
    const ham::LocalEnergyEvaluator probe(full, hopts);
    int core_total = 0;
    int z_total = 0;
    for (const Atom& a : probe.effective_system().atoms) {
      core_total += a.core_electrons;
      z_total += a.atomic_number;
    }
    SystemSpec valence = probe.effective_system();
    valence.nspins = full.nspins;
    const int ne = full.nspins[0] + full.nspins[1];
    if (core_total > 0 && ne == z_total - cfg_.system.charge) {
      valence.nspins[0] -= core_total / 2;
      valence.nspins[1] -= core_total - core_total / 2;
      if (valence.nspins[0] < 0 || valence.nspins[1] < 0) {
        throw std::invalid_argument("Pseudopotential core larger than spin channel occupancy");
      }
    }
    full = valence;
  }
  sys_ = full;
  if (fde_spec_.has_value()) {
    hopts.fde = fde_spec_;
  }
  ham_ = std::make_unique<ham::LocalEnergyEvaluator>(sys_, hopts);
  sys_ = ham_->effective_system();

  num_states_ = static_cast<std::size_t>(std::max(cfg_.system.states, 1));
  if (cfg_.system.states > 0) {
    ham::HamiltonianOptions sopts = hopts;
    sopts.state_specific = true;
    ham_state_specific_ = std::make_unique<ham::LocalEnergyEvaluator>(sys_, sopts);
  }
}

void Trainer::build_wavefunction() {
  const auto& nc = cfg_.network;
  const bool pbc = sys_.pbc.enabled;

  net::FeatureLayerConfig feat;
  feat.kind = pbc ? net::FeatureLayerKind::kPbc : net::FeatureLayerKind::kStandard;
  feat.rescale_inputs = nc.rescale_inputs;
  net::EnvelopeConfig env;
  env.kind = envelope_kind(nc.envelope, pbc);

  const std::string jas = lower(nc.jastrow);
  const std::string ntype = lower(nc.network_type);
  const bool psiformer = (ntype == "psiformer");
  const bool nodusformer = (ntype == "nodusformer" || ntype == "fast_psiformer_lowrank");
  net::JastrowKind jkind = net::JastrowKind::kNone;
  if (jas == "simple_ee" || (jas == "default" && (psiformer || nodusformer))) {
    jkind = net::JastrowKind::kSimpleEE;
  }

  const std::size_t states = static_cast<std::size_t>(std::max(cfg_.system.states, 0));
  std::shared_ptr<Wavefunction> base;
  if (nodusformer) {
    net::NodusFormerConfig nf;
    nf.determinants = static_cast<std::size_t>(nc.determinants);
    nf.states = states;
    nf.bias_orbitals = nc.bias_orbitals;
    nf.feature_layer = feat;
    nf.envelope = env;
    nf.jastrow = jkind;
    nf.num_layers = static_cast<std::size_t>(nc.nodusformer.num_layers);
    nf.embed_dim = static_cast<std::size_t>(nc.nodusformer.embed_dim);
    nf.num_heads = static_cast<std::size_t>(nc.nodusformer.num_heads);
    nf.heads_dim = static_cast<std::size_t>(nc.nodusformer.heads_dim);
    nf.qk_dim = static_cast<std::size_t>(nc.nodusformer.qk_dim);
    nf.mlp_hidden_dims.assign(nc.nodusformer.mlp_hidden_dims.begin(),
                              nc.nodusformer.mlp_hidden_dims.end());
    nf.dense_steps.assign(nc.nodusformer.dense_steps.begin(),
                          nc.nodusformer.dense_steps.end());
    nf.use_layer_norm = nc.nodusformer.use_layer_norm;
    nf.lowrank_rank = static_cast<std::size_t>(nc.nodusformer.lowrank_rank);
    nf.use_neural_pair_jastrow = nc.nodusformer.use_neural_pair_jastrow;
    nf.pair_jastrow_ctx_dim = static_cast<std::size_t>(nc.nodusformer.pair_jastrow_ctx_dim);
    nf.pair_jastrow_hidden_dim = static_cast<std::size_t>(nc.nodusformer.pair_jastrow_hidden_dim);
    nf.pair_jastrow_scale = nc.nodusformer.pair_jastrow_scale;
    nf.pair_jastrow_r0 = nc.nodusformer.pair_jastrow_r0;
    base = std::make_shared<net::NodusFormerWavefunction>(sys_, nf, opts_.seed);
  } else if (psiformer) {
    net::PsiformerConfig pc;
    pc.determinants = static_cast<std::size_t>(nc.determinants);
    pc.states = states;
    pc.bias_orbitals = nc.bias_orbitals;
    pc.complex_output = nc.complex_output;
    pc.feature_layer = feat;
    pc.envelope = env;
    pc.jastrow = jkind;
    pc.num_layers = static_cast<std::size_t>(nc.psiformer.num_layers);
    pc.num_heads = static_cast<std::size_t>(nc.psiformer.num_heads);
    pc.heads_dim = static_cast<std::size_t>(nc.psiformer.heads_dim);
    pc.mlp_hidden_dims.assign(nc.psiformer.mlp_hidden_dims.begin(),
                              nc.psiformer.mlp_hidden_dims.end());
    pc.use_layer_norm = nc.psiformer.use_layer_norm;
    base = std::make_shared<net::PsiformerWavefunction>(sys_, pc, opts_.seed);
  } else {
    net::FermiNetConfig fc;
    fc.determinants = static_cast<std::size_t>(nc.determinants);
    fc.states = states;
    fc.full_det = nc.full_det;
    fc.bias_orbitals = nc.bias_orbitals;
    fc.complex_output = nc.complex_output;
    fc.feature_layer = feat;
    fc.envelope = env;
    fc.jastrow = jkind;
    fc.hidden_dims.clear();
    for (const auto& hd : nc.ferminet.hidden_dims) {
      fc.hidden_dims.emplace_back(static_cast<std::size_t>(hd.first),
                                  static_cast<std::size_t>(hd.second));
    }
    fc.use_last_layer = nc.ferminet.use_last_layer;
    fc.separate_spin_channels = nc.ferminet.separate_spin_channels;
    fc.schnet_electron_electron_convolutions.assign(
        nc.ferminet.schnet_electron_electron_convolutions.begin(),
        nc.ferminet.schnet_electron_electron_convolutions.end());
    fc.nuclear_embedding_dim = static_cast<std::size_t>(nc.ferminet.nuclear_embedding_dim);
    fc.electron_nuclear_aux_dims.assign(nc.ferminet.electron_nuclear_aux_dims.begin(),
                                        nc.ferminet.electron_nuclear_aux_dims.end());
    base = std::make_shared<net::FermiNetWavefunction>(sys_, fc, opts_.seed);
  }

  const auto& sp = nc.symmetry_projection;
  if (sp.enabled) {
    std::array<double, 3> proj_orig = sp.origin;
    std::vector<net::SymmetryTerm> terms;
    const std::string spg = lower(sp.group);
    if (spg == "cs") {
      const auto pg = vmc::build_cs_symmetry(sys_, sp.irrep);
      proj_orig = pg.origin;
      terms = net::involution_projection_terms(pg.ops[0].orthogonal_matrix(), pg.ops[0].target);
    } else if (spg == "c2v") {
      const auto pg = vmc::build_c2v_symmetry(sys_, sp.irrep);
      proj_orig = pg.origin;
      terms = {
          net::SymmetryTerm{net::identity_matrix_3x3(), 0.25},
          net::SymmetryTerm{pg.ops[0].orthogonal_matrix(), 0.25 * pg.ops[0].target},
          net::SymmetryTerm{pg.ops[1].orthogonal_matrix(), 0.25 * pg.ops[1].target},
          net::SymmetryTerm{pg.ops[2].orthogonal_matrix(), 0.25 * pg.ops[2].target},
      };
    } else {
      terms = build_symmetry_projection_terms(sp);
    }
    if (opts_.verbose && !sys_.atoms.empty()) {
      for (const auto& t : terms) {
        if (!net::verify_nuclear_symmetry(sys_, t.matrix, proj_orig, 1e-3)) {
          std::printf("[trainer] WARNING: symmetry_projection transform breaks nuclear symmetry (check primary_axis/origin)\n");
          break;
        }
      }
    }
    base = std::make_shared<net::SymmetryProjectedWavefunction>(base, std::move(terms), proj_orig);
  }
  wf_ = base;

  // Multi-state wrappers: determinant-of-ansatze ensemble (`vmc`) or product trace (`vmc_overlap`).
  if (cfg_.system.states > 0) {
    if (cfg_.optim.objective == "vmc_overlap") {
      ensemble_ = std::make_unique<vmc::StateTraceWavefunction>(*wf_);
    } else {
      ensemble_ = std::make_unique<vmc::EnsembleWavefunction>(*wf_);
    }
    auto fwd = std::make_shared<ParamForwardingWavefunction>(*ensemble_, *wf_);
    sample_wf_ = fwd;
    opt_wf_ = fwd;
  } else {
    sample_wf_ = wf_;
    opt_wf_ = wf_;
  }
}

void Trainer::build_symmetry() {
  symm_penalty_.reset();
  symm_obs_.reset();

  const auto& os = cfg_.optim.symmetry;
  const bool use_pg_dual_symm =
      explicit_symm_cfg_.has_value() || is_point_group_symmetry_subconfig(os);
  if (os.enabled && !use_pg_dual_symm) {
    auto ops = build_symmetry_ops(os, /*default_weight=*/1.0);
    if (!ops.empty()) {
      if (opts_.verbose && !sys_.atoms.empty()) {
        bool ok = true;
        for (const auto& op : ops) {
          for (const auto& m : op.matrices) {
            if (!net::verify_nuclear_symmetry(sys_, m, os.origin, 1e-3)) {
              ok = false;
              break;
            }
          }
          if (!ok) break;
        }
        if (!ok) {
          std::printf("[trainer] WARNING: optim.symmetry transform breaks nuclear symmetry (check primary_axis/origin)\n");
        }
      }
      symm_penalty_ = std::make_unique<net::SymmetryPenaltyEvaluator>(
          std::move(ops), os.origin, os.log_ratio_clip);
    }
  }

  if (cfg_.observables.symmetry.enabled) {
    const auto eff = resolve_symmetry_observable_config(cfg_);
    if (!is_point_group_symmetry_subconfig(eff)) {
      auto obs_ops = build_symmetry_ops(eff, /*default_weight=*/1.0);
      if (!obs_ops.empty()) {
        auto eval = std::make_unique<net::SymmetryObservableEvaluator>(
            std::move(obs_ops), eff.origin, eff.log_ratio_clip);
        if (eval->num_static_ops() > 0) {
          symm_obs_ = std::move(eval);
        }
      }
    }
  }
}

void Trainer::build_sampler() {
  const auto& mc = cfg_.mcmc;
  legacy_width_ = mc.move_width;
  sampler_state_ = vmc::init_sampler_state(cfg_.batch_size, mc.move_width);
  if (mc.kernel == "legacy") return;

  vmc::SamplerConfig sc;
  sc.kernel = sampler_kernel(mc.kernel);
  sc.steps = mc.steps;
  sc.blocks = mc.blocks;
  sc.scale.use_nuclear_scale = (lower(mc.scale_mode) != "none") && !sys_.atoms.empty();
  const std::string sm = lower(mc.scale_mode);
  sc.scale.scale_mode = (sm == "min") ? vmc::ScaleMode::kMin
                       : (sm == "harmonic") ? vmc::ScaleMode::kHarmonic
                                            : vmc::ScaleMode::kSoftmin;
  sc.unr_use_barker = (lower(mc.drift_damping) == "barker");
  sc.unr_max_global_drift_norm = mc.max_drift_norm;
  sc.unr_momentum_persistence = mc.momentum_persistence;
  sc.unr_metric_drift = mc.metric_drift;
  if (mc.single_electron_steps > 0) sc.single_electron_sweeps = mc.single_electron_steps;
  sc.single_electron_trials = std::max(1, mc.mtm_trials);
  sc.adapt_mode = adapt_mode(mc.adapt_mode);
  sc.target_pmove = mc.target_acceptance;
  const auto& smc = cfg_.smc;
  sc.smc_enabled = smc.enabled;
  sc.smc_ess_threshold = smc.ess_threshold;
  sc.smc_adaptive_steps = smc.adaptive_steps;
  sc.smc_min_steps = smc.min_steps;
  sc.smc_max_steps = smc.max_steps;
  sc.smc_log_weight_clip = smc.log_weight_clip;
  sc.smc_pass_weights_to_optimizer = smc.enabled;
  sampler_ = std::make_unique<vmc::QmcSampler>(sc);
  sampler_state_ = vmc::init_sampler_state(cfg_.batch_size, mc.move_width, 0.0,
                                           sampler_->effective_target_pmove(),
                                           sample_wf_->system().coord_dim(),
                                           sampler_->effective_momentum_persistence() > 0.0);
}

void Trainer::build_optimizer() {
  optb_ = std::make_unique<OptimizerBundle>();
  const auto& oc = cfg_.optim;
  optb_->type = oc.optimizer;
  const std::size_t P = wf_->num_params();
  theta_.assign(P, 0.0);
  grad_.assign(P, 0.0);
  wf_->get_params(theta_.data());
  const auto& blocks = wf_->param_blocks();

  if (oc.optimizer == "adam") {
    optb_->adam = std::make_unique<opt::AdamOptimizer>(oc.adam);
    optb_->adam->init(P);
  } else if (oc.optimizer == "lamb") {
    optb_->lamb = std::make_unique<opt::LambOptimizer>(oc.lamb, blocks);
    optb_->lamb->init(P);
  } else if (oc.optimizer == "kfac") {
    optb_->kfac = std::make_unique<opt::KfacOptimizer>(oc.kfac, blocks, P);
  } else if (oc.optimizer == "spring") {
    optb_->spring = std::make_unique<opt::SpringOptimizer>(oc.spring, blocks);
    optb_->spring->init(P, theta_.data());
  } else if (oc.optimizer == "kspring") {
    optb_->kspring = std::make_unique<opt::KSpringOptimizer>(oc.kspring, blocks, P, theta_.data());
  } else if (oc.optimizer == "ekspring" || oc.optimizer == "proximal_ekspring") {
    optb_->ekspring = std::make_unique<opt::EkSpringOptimizer>(oc.ekspring, blocks, P, theta_.data());
  } else if (oc.optimizer != "none") {
    throw std::invalid_argument("Unknown optim.optimizer: " + oc.optimizer);
  }

  const bool spring_family = optb_->spring || optb_->kspring || optb_->ekspring;
  const bool has_symm_obj =
      explicit_symm_cfg_.has_value() || is_point_group_symmetry_subconfig(oc.symmetry);
  const bool special_objective = oc.objective != "vmc" || oc.basis_anchor.enabled ||
                                 oc.maxmin_anchor.enabled || has_symm_obj;
  if (spring_family && special_objective) {
    throw std::invalid_argument(
        "SPRING-family optimizers support only objective='vmc' without anchors; "
        "use adam, lamb or kfac for wqmc / vmc_overlap / basis_anchor / maxmin_anchor");
  }

  vmc::VmcLossConfig lc;
  lc.clip_local_energy = oc.clip_local_energy;
  lc.clip_from_median = oc.clip_median;
  lc.center_at_clipped_energy = oc.center_at_clip;
  vmc_loss_ = std::make_unique<vmc::VmcLossEvaluator>(make_full_local_energy_fn(), lc);

  if (oc.objective == "wqmc") {
    vmc::WqmcLossConfig wc;
    wc.clip_local_energy = oc.clip_local_energy;
    wc.clip_from_median = oc.clip_median;
    wc.center_at_clipped_energy = oc.center_at_clip;
    wqmc_loss_ = std::make_unique<vmc::WqmcLossEvaluator>(make_real_local_energy_fn(), wc);
  } else if (oc.objective == "vmc_overlap") {
    if (cfg_.system.states <= 1) {
      throw std::invalid_argument("objective='vmc_overlap' requires system.states >= 2");
    }
    vmc::EnergyOverlapLossConfig ec;
    ec.clip_local_energy = oc.clip_local_energy;
    ec.clip_from_median = oc.clip_median;
    ec.center_at_clipped_energy = oc.center_at_clip;
    ec.overlap_penalty = oc.vmc_overlap.overlap_penalty;
    ec.overlap_weights = oc.vmc_overlap.weights;
    const ham::LocalEnergyEvaluator* hs = ham_state_specific_.get();
    const Wavefunction* base = wf_.get();
    overlap_loss_ = std::make_unique<vmc::EnergyOverlapLossEvaluator>(
        [hs, base](core::ConstMatrixView X, core::PCG64& rng, core::Arena& arena, double* e_out) {
          ham::MultiStateEnergyResult res;
          hs->eval_walker_multistate(*base, X, rng, arena, res);
          std::copy(res.E_re.data(), res.E_re.data() + res.E_re.size(), e_out);
        },
        ec);
  }
}

void Trainer::build_anchor_objectives() {
  const auto& oc = cfg_.optim;
  std::optional<vmc::PointGroupSymmetryConfig> symm_cfg = explicit_symm_cfg_;
  if (!symm_cfg.has_value() && oc.symmetry.enabled) {
    symm_cfg = build_point_group_from_subconfig(sys_, oc.symmetry);
  }

  if (!oc.basis_anchor.enabled && !oc.maxmin_anchor.enabled && !symm_cfg.has_value()) return;
  if (cfg_.system.states > 0) {
    throw std::invalid_argument("basis_anchor / maxmin_anchor / optim.symmetry operate on a single target state (system.states = 0)");
  }

  std::vector<std::shared_ptr<const Wavefunction>> refs = anchor_refs_;
  if ((oc.basis_anchor.enabled || oc.maxmin_anchor.enabled) && refs.empty() && scf_wf_) {
    refs.push_back(scf_wf_);
  }
  if ((oc.basis_anchor.enabled || oc.maxmin_anchor.enabled) && refs.empty()) {
    throw std::invalid_argument(
        "basis_anchor / maxmin_anchor require reference states: call set_anchor_references() "
        "or set_scf_spec() (or build with the C++ Hartree-Fock solver)");
  }
  anchor_refs_ = refs;

  const std::size_t n_cache =
      static_cast<std::size_t>(oc.basis_anchor.enabled ? oc.basis_anchor.anchor_batch_size
                                                       : oc.maxmin_anchor.anchor_batch_size);
  std::vector<vmc::AnchorCache> caches;
  if (oc.basis_anchor.enabled || oc.maxmin_anchor.enabled) {
    for (std::size_t j = 0; j < refs.size(); ++j) {
      caches.push_back(vmc::sample_wavefunction_anchor_cache(
          *refs[j], std::max<std::size_t>(n_cache, 64), opts_.seed + 1000 + j, 128, 300, 10, 0.35,
          "reference_" + std::to_string(j), pool_));
    }
  }

  if (oc.basis_anchor.enabled || symm_cfg.has_value()) {
    std::vector<vmc::AnchorSpec> anchors;
    if (oc.basis_anchor.enabled) {
      for (std::size_t j = 0; j < refs.size(); ++j) {
        vmc::AnchorSpec a;
        a.name = "anchor_" + std::to_string(j);
        a.penalty_lambda = (j < oc.basis_anchor.penalty_weights.size())
                               ? oc.basis_anchor.penalty_weights[j] : 10.0;
        a.phi_wf = refs[j].get();
        a.cache = caches[j];
        anchors.push_back(std::move(a));
      }
    }
    vmc::BasisAnchoredLossConfig bc;
    bc.anchor_batch_size =
        caches.empty() ? 256 : std::min<std::size_t>(256, caches[0].signs.size());
    bc.clip_local_energy = oc.clip_local_energy;
    bc.clip_overlap = oc.basis_anchor.clip_overlap;
    bc.clip_from_median = oc.clip_median;
    bc.center_at_clipped_energy = oc.center_at_clip;
    bc.symmetry_config = std::move(symm_cfg);
    anchor_loss_ = std::make_unique<vmc::BasisAnchorEvaluator>(make_real_local_energy_fn(),
                                                               std::move(anchors), bc);
  } else {
    vmc::ReferenceSubspace sub;
    for (std::size_t j = 0; j < refs.size(); ++j) {
      sub.names.push_back("ref_" + std::to_string(j));
      sub.phi_wfs.push_back(refs[j].get());
      sub.caches.push_back(caches[j]);
      sub.ref_energies.push_back(std::nullopt);
      sub.anchor_fidelity_priors.push_back(1.0);
    }
    const std::size_t P = refs.size();
    const std::size_t k = std::max<std::size_t>(
        1, std::min<std::size_t>(static_cast<std::size_t>(std::max(oc.maxmin_anchor.num_targets, 1)), P));
    std::vector<double> lambdas(k, oc.maxmin_anchor.penalty_weight);
    vmc::MaxMinLossConfig mc;
    mc.anchor_batch_size = std::min<std::size_t>(256, caches[0].signs.size());
    mc.clip_local_energy = oc.clip_local_energy;
    mc.clip_from_median = oc.clip_median;
    mc.center_at_clipped_energy = oc.center_at_clip;
    maxmin_loss_ = std::make_unique<vmc::MaxMinLossEvaluator>(make_real_local_energy_fn(),
                                                              std::move(sub), lambdas, mc);
    vmc::MaxMinScheduleConfig sc;
    sc.total_iterations = static_cast<int>(std::min<std::int64_t>(oc.iterations, 1 << 30));
    sc.u_lr = oc.maxmin_anchor.stiefel_lr;
    sc.u_update_every = std::max(1, oc.maxmin_anchor.stiefel_steps);
    sc.u_warmup_steps = std::min(sc.u_warmup_steps, sc.total_iterations / 4);
    sc.u_freeze_last_steps = std::min(sc.u_freeze_last_steps, sc.total_iterations / 4);
    sc.retraction = (lower(oc.maxmin_anchor.retraction) == "polar")
                        ? vmc::StiefelRetraction::kPolar : vmc::StiefelRetraction::kCayley;
    maxmin_opt_ = std::make_unique<vmc::MaxMinAnchorOptimizer>(P, k, lambdas, sc);
  }
}

void Trainer::init_walkers() {
  const std::size_t B = cfg_.batch_size;
  const std::size_t D = sys_.coord_dim();
  const std::size_t S = (cfg_.system.states > 0) ? num_states_ : 1;
  walkers_.resize({B, S * D}, false);
  core::PCG64 rng = core::PCG64::for_walker(opts_.seed, 0xC0FFEE, 0);
  for (std::size_t s = 0; s < S; ++s) {
    core::Tensor<double> w = opt::init_electrons(sys_, B, cfg_.mcmc.init_width, rng);
    for (std::size_t b = 0; b < B; ++b) {
      std::memcpy(walkers_.data() + b * S * D + s * D, w.data() + b * D, D * sizeof(double));
    }
  }
  el_re_.assign(B, 0.0);
  el_im_.assign(B, 0.0);
  el_eff_re_.assign(B, 0.0);
  el_eff_im_.assign(B, 0.0);
  symm_pen_re_.assign(B, 0.0);
  s2_vals_.assign(B, 0.0);
  s2_vals_valid_ = false;
}

void Trainer::initialize() {
  if (initialized_) return;
  cfg_.validate();
  build_system_and_hamiltonian();
  build_wavefunction();
  build_symmetry();

#ifdef FERMINET_TRAIN_HAS_HF
  if (!scf_wf_ && lower(cfg_.pretrain.method) == "hf" && !sys_.pbc.enabled &&
      cfg_.system.ecp.empty() && !cfg_.system.gen_ecp.enabled &&
      !cfg_.system.pseudo_hamiltonian.enabled) {
    try {
      const ham::AOBasis basis = ham::AOBasis::sto3g(sys_);
      ham::HartreeFockResult hf = ham::run_hartree_fock(sys_, basis);
      if (hf.converged) {
        scf_wf_ = std::make_shared<ham::ScfWavefunction>(std::move(hf.spec));
        if (opts_.verbose) std::printf("[trainer] Hartree-Fock (STO-3G) E = %.8f Ha\n", hf.energy);
      }
    } catch (const std::exception& e) {
      if (opts_.verbose) std::printf("[trainer] Hartree-Fock unavailable: %s\n", e.what());
    }
  }
#endif

  build_sampler();
  build_optimizer();
  build_anchor_objectives();
  init_walkers();

  if (opts_.write_outputs) {
    save_dir_ = opt::ensure_save_directory(cfg_.log.save_path);
    const std::string ckpt = opt::resolve_restore_checkpoint(save_dir_, cfg_.log.restore_path);
    if (!ckpt.empty()) restore_checkpoint(ckpt);
    opt::TrainStatsSchema schema;
    schema.is_complex = cfg_.network.complex_output;
    schema.modern_sampler = cfg_.mcmc.kernel != "legacy";
    schema.smc_enabled = cfg_.smc.enabled;
    schema.optimizer = cfg_.optim.optimizer;
    schema.num_states = static_cast<std::size_t>(std::max(cfg_.system.states, 0));
    schema.has_s2 = cfg_.observables.s2;
    if (symm_obs_ && symm_obs_->num_static_ops() > 0) {
      schema.has_symmetry = true;
      for (const auto& op : symm_obs_->static_ops()) {
        schema.symmetry_irreps.push_back(op.name);
      }
    }
    csv_ = std::make_unique<opt::CsvStatsWriter>(save_dir_ + "/train_stats.csv", schema, t_ > 0);
    ckpt_ = std::make_unique<opt::PeriodicCheckpointer>(save_dir_, cfg_.log.save_frequency);
  } else if (!cfg_.log.restore_path.empty()) {
    const std::string ckpt = opt::resolve_restore_checkpoint("", cfg_.log.restore_path);
    if (!ckpt.empty()) restore_checkpoint(ckpt);
  }
  initialized_ = true;

  if (opts_.verbose) {
    std::printf("[trainer] %s | N_e=(%d,%d) atoms=%zu states=%zu | params=%zu | B=%zu | opt=%s | mcmc=%s\n",
                cfg_.network.network_type.c_str(), sys_.nspins[0], sys_.nspins[1], sys_.num_atoms(),
                num_states_, wf_->num_params(), cfg_.batch_size, cfg_.optim.optimizer.c_str(),
                cfg_.mcmc.kernel.c_str());
  }
}

// =============================================================================
// Local energy callbacks
// =============================================================================

vmc::FullLocalEnergyFn Trainer::make_full_local_energy_fn() const {
  const ham::LocalEnergyEvaluator* h = ham_.get();
  const Wavefunction* base = wf_.get();
  const net::SymmetryPenaltyEvaluator* spen = symm_penalty_.get();
  const double w_s2 = cfg_.optim.spin_energy;
  const bool multi = cfg_.system.states > 0;
  const std::size_t S = num_states_;
  return [h, base, spen, w_s2, multi, S](core::ConstMatrixView R, core::PCG64& rng, core::Arena& arena,
                                         double& e_re, double& e_im, core::MatrixView<double> mat_re,
                                         core::MatrixView<double> mat_im) {
    if (!multi) {
      const auto br = h->eval_walker(*base, R, rng, arena);
      e_re = br.total_re;
      e_im = br.total_im;
      if (spen != nullptr) {
        const auto p = spen->eval_single_state(*base, R, arena, &rng);
        e_re += p.real();
        e_im += p.imag();
      }
      if (w_s2 != 0.0) {
        e_re += w_s2 * ham::eval_s2_local(*base, R, arena);
      }
      return;
    }
    ham::MultiStateEnergyResult res;
    h->eval_walker_multistate(*base, R, rng, arena, res);
    e_re = res.trace_re;
    e_im = res.trace_im;
    if (!mat_re.empty()) std::copy(res.E_re.data(), res.E_re.data() + mat_re.size(), mat_re.data());
    if (!mat_im.empty() && !res.E_im.empty()) {
      std::copy(res.E_im.data(), res.E_im.data() + mat_im.size(), mat_im.data());
    }
    if (spen != nullptr) {
      core::ArenaScope scope(arena);
      auto pre = core::make_arena_matrix<double>(arena, S, S, true);
      auto pim = base->is_complex() ? core::make_arena_matrix<double>(arena, S, S, true)
                                    : core::MatrixView<double>{};
      spen->eval_multi_state(*base, R, pre, pim, arena, &rng);
      for (std::size_t i = 0; i < S; ++i) {
        e_re += pre(i, i);
        if (!pim.empty()) e_im += pim(i, i);
      }
      if (!mat_re.empty()) {
        for (std::size_t idx = 0; idx < S * S; ++idx) mat_re.data()[idx] += pre.data()[idx];
      }
      if (!mat_im.empty() && !pim.empty()) {
        for (std::size_t idx = 0; idx < S * S; ++idx) mat_im.data()[idx] += pim.data()[idx];
      }
    }
    if (w_s2 != 0.0) {
      core::Tensor<double> s2m;
      ham::eval_s2_matrix(*base, R, arena, s2m);
      for (std::size_t i = 0; i < S; ++i) e_re += w_s2 * s2m(i, i);
      if (!mat_re.empty()) {
        for (std::size_t idx = 0; idx < S * S; ++idx) mat_re.data()[idx] += w_s2 * s2m.data()[idx];
      }
    }
  };
}

vmc::RealLocalEnergyFn Trainer::make_real_local_energy_fn() const {
  const ham::LocalEnergyEvaluator* h = ham_.get();
  const Wavefunction* base = wf_.get();
  const net::SymmetryPenaltyEvaluator* spen = symm_penalty_.get();
  const double w_s2 = cfg_.optim.spin_energy;
  return [h, base, spen, w_s2](core::ConstMatrixView R, core::PCG64& rng, core::Arena& arena) {
    double e = h->eval_walker(*base, R, rng, arena).total_re;
    if (spen != nullptr) e += spen->eval_single_state(*base, R, arena, &rng).real();
    if (w_s2 != 0.0) e += w_s2 * ham::eval_s2_local(*base, R, arena);
    return e;
  };
}

// =============================================================================
// Pretraining & burn-in
// =============================================================================

vmc::PretrainHistory Trainer::pretrain(int iterations) {
  initialize();
  vmc::PretrainHistory hist;
  const int iters = (iterations >= 0) ? iterations : cfg_.pretrain.iterations;
  if (lower(cfg_.pretrain.method) != "hf" || iters <= 0 || t_ > 0) return hist;
  if (!scf_wf_) {
    if (opts_.verbose) std::printf("[trainer] pretrain skipped: no SCF reference (set_scf_spec)\n");
    return hist;
  }
  if (cfg_.system.states > 0) {
    if (opts_.verbose) std::printf("[trainer] pretrain skipped: multi-state reference not supported\n");
    return hist;
  }
  const auto t0 = Clock::now();

  // Preferred path (`pretrain.py`): exact orbital-MSE matching with the analytic network-orbital VJP.
  const bool orbital_vjp = !wf_->is_complex() &&
                           (dynamic_cast<const net::FermiNetWavefunction*>(wf_.get()) != nullptr ||
                            dynamic_cast<const net::PsiformerWavefunction*>(wf_.get()) != nullptr ||
                            dynamic_cast<const net::NodusFormerWavefunction*>(wf_.get()) != nullptr);
  if (orbital_vjp) {
    const std::size_t na = sys_.n_alpha(), nb = sys_.n_beta();
    const std::string nt_lc = lower(cfg_.network.network_type);
    const bool full_det = nt_lc == "psiformer" || nt_lc == "nodusformer" ||
                          nt_lc == "fast_psiformer_lowrank" || cfg_.network.full_det;
    const std::size_t ndet = static_cast<std::size_t>(cfg_.network.determinants);
    const ham::ScfWavefunction* scf = scf_wf_.get();
    const std::size_t kdet = scf->num_dets();

    vmc::OrbitalTargetFn target = [scf, na, nb, kdet](core::ConstMatrixView R, vmc::ScfTargetOrbitals& out,
                                                      core::Arena& arena) {
      core::ArenaScope scope(arena);
      std::vector<core::MatrixView<double>> va(kdet), vb(kdet);
      for (std::size_t k = 0; k < kdet; ++k) {
        va[k] = core::make_arena_matrix<double>(arena, na, na);
        vb[k] = core::make_arena_matrix<double>(arena, nb, nb);
      }
      scf->eval_slater_matrices(R, na ? va.data() : nullptr, nb ? vb.data() : nullptr, arena);
      if (na) { out.alpha.resize({1, na, na}, false); std::memcpy(out.alpha.data(), va[0].data(), na * na * sizeof(double)); }
      if (nb) { out.beta.resize({1, nb, nb}, false); std::memcpy(out.beta.data(), vb[0].data(), nb * nb * sizeof(double)); }
    };

    // Net layout: full_det -> 1 tensor [K, N, N]; block -> one [K, n_c, n_c] per ACTIVE spin channel.
    auto to_netorbs = [=](const std::vector<core::Tensor<double>>& o, vmc::NetworkOrbitals& dst) {
      dst.allocate(1, ndet, na, nb, full_det, false, false);
      if (full_det) {
        std::memcpy(dst.full_re.data(), o[0].data(), o[0].size() * sizeof(double));
        return;
      }
      std::size_t c = 0;
      if (na) { std::memcpy(dst.alpha_re.data(), o[c].data(), o[c].size() * sizeof(double)); ++c; }
      if (nb) std::memcpy(dst.beta_re.data(), o[c].data(), o[c].size() * sizeof(double));
    };
    auto from_netorbs = [=](const vmc::NetworkOrbitals& src, std::vector<core::Tensor<double>>& cot) {
      if (full_det) {
        std::memcpy(cot[0].data(), src.full_re.data(), cot[0].size() * sizeof(double));
        return;
      }
      std::size_t c = 0;
      if (na) { std::memcpy(cot[c].data(), src.alpha_re.data(), cot[c].size() * sizeof(double)); ++c; }
      if (nb) std::memcpy(cot[c].data(), src.beta_re.data(), cot[c].size() * sizeof(double));
    };

    vmc::OrbitalVjpFn vjp = [=](const Wavefunction& wf, core::ConstMatrixView R, vmc::NetworkOrbitals& fwd,
                                const std::function<void(const vmc::NetworkOrbitals&, vmc::NetworkOrbitals&)>& mk,
                                double* dtheta_acc, core::Arena& arena) {
      std::vector<core::Tensor<double>> orbs;
      std::function<void(const std::vector<core::Tensor<double>>&, std::vector<core::Tensor<double>>&)> net_mk;
      if (mk && dtheta_acc != nullptr) {
        net_mk = [&](const std::vector<core::Tensor<double>>& o, std::vector<core::Tensor<double>>& cot) {
          to_netorbs(o, fwd);
          vmc::NetworkOrbitals c;
          c.allocate(1, ndet, na, nb, full_det, false, true);
          mk(fwd, c);
          from_netorbs(c, cot);
        };
      }
      if (const auto* f = dynamic_cast<const net::FermiNetWavefunction*>(&wf)) {
        f->eval_orbitals_vjp(R, orbs, net_mk, dtheta_acc, arena);
      } else if (const auto* nf = dynamic_cast<const net::NodusFormerWavefunction*>(&wf)) {
        nf->eval_orbitals_vjp(R, orbs, net_mk, dtheta_acc, arena);
      } else {
        dynamic_cast<const net::PsiformerWavefunction&>(wf).eval_orbitals_vjp(R, orbs, net_mk, dtheta_acc, arena);
      }
      if (!net_mk) to_netorbs(orbs, fwd);
    };

    vmc::PretrainConfig pc;
    pc.iterations = iters;
    pc.scf_fraction = cfg_.pretrain.scf_fraction;
    pc.full_det = full_det;
    pc.states = 0;
    vmc::Pretrainer pre(target, vjp, pc);
    const int every = std::max(1, iters / 10);
    hist = pre.run(*wf_, walkers_.matrix_view(), opts_.seed + 77,
                   [&](int s, double loss, double pmove) {
                     if (opts_.verbose && (s % every == 0 || s == iters - 1)) {
                       std::printf("[pretrain] iter %5d | orbital MSE = %.6e | pmove = %.3f\n", s, loss, pmove);
                     }
                   },
                   pool_);
    wf_->get_params(theta_.data());
    if (opts_.verbose) {
      std::printf("[trainer] pretrain (orbital MSE, %d iters) done in %.1f s\n", iters, ms_since(t0) / 1e3);
    }
    return hist;
  }

  // Fallback: fidelity-based alignment (sign + amplitude) of the network onto |Psi_SCF|^2 samples.
  const vmc::AnchorCache cache = vmc::sample_wavefunction_anchor_cache(
      *scf_wf_, std::max<std::size_t>(4 * cfg_.batch_size, 1024), opts_.seed + 77, 128, 300, 5,
      0.35, "scf_pretrain", pool_);
  const double fid = vmc::pretrain_to_reference_wf(
      *wf_, cache, opts_.seed + 78, iters, std::min<std::size_t>(cfg_.batch_size, 512), 3.0e-3, pool_);
  wf_->get_params(theta_.data());
  hist.losses.push_back(1.0 - fid);
  // Re-seed walkers from the SCF distribution so burn-in starts near equilibrium.
  const std::size_t D = sys_.coord_dim();
  const std::size_t n_cache = cache.signs.size();
  for (std::size_t b = 0; b < cfg_.batch_size; ++b) {
    std::memcpy(walkers_.data() + b * D, cache.positions.data() + (b % n_cache) * D, D * sizeof(double));
  }
  if (opts_.verbose) {
    std::printf("[trainer] pretrain: %d iters, SCF fidelity = %.5f (%.1f s)\n", iters, fid,
                ms_since(t0) / 1e3);
  }
  return hist;
}

double Trainer::run_mcmc(std::uint64_t step_idx, double* smc_weights) {
  core::MatrixView<double> W = walkers_.matrix_view();
  if (cfg_.mcmc.kernel == "legacy") {
    vmc::LegacyMcmcConfig lc;
    lc.steps = cfg_.mcmc.steps;
    lc.blocks = cfg_.mcmc.blocks;
    lc.scale_by_nuclear_distance = cfg_.mcmc.scale_by_nuclear_distance;
    lc.adapt_frequency = cfg_.mcmc.adapt_frequency;
    const double pmove = vmc::legacy_mcmc_step(*sample_wf_, W, legacy_width_, lc, opts_.seed,
                                               step_idx, pool_);
    vmc::update_mcmc_width(static_cast<int>(step_idx), legacy_width_, cfg_.mcmc.adapt_frequency,
                           pmove, legacy_pmoves_);
    return pmove;
  }
  const vmc::SamplerDiagnostics d =
      sampler_->step(*sample_wf_, W, sampler_state_, opts_.seed, step_idx, smc_weights, pool_);
  return d.pmove;
}

void Trainer::burn_in(int steps) {
  initialize();
  const int n = (steps >= 0) ? steps : cfg_.mcmc.burn_in;
  if (n <= 0 || t_ > 0) return;
  const auto t0 = Clock::now();
  double pm = 0.0;
  for (int i = 0; i < n; ++i) pm = run_mcmc(0xB000000ULL + static_cast<std::uint64_t>(i), nullptr);
  if (opts_.verbose) {
    std::printf("[trainer] burn-in: %d sweeps, pmove = %.3f, width = %.4f (%.1f s)\n", n, pm,
                mcmc_width(), ms_since(t0) / 1e3);
  }
}

// =============================================================================
// Training step
// =============================================================================

void Trainer::compute_local_energies(std::uint64_t step_idx, bool include_penalties) {
  const std::size_t B = walkers_.dim(0);
  const bool do_pen = include_penalties && has_local_penalties();
  const net::SymmetryPenaltyEvaluator* spen = do_pen ? symm_penalty_.get() : nullptr;
  const double w_s2 = do_pen ? cfg_.optim.spin_energy : 0.0;
  s2_vals_valid_ = (w_s2 != 0.0 && cfg_.system.states == 0);

  if (cfg_.system.states > 0) {
    const ham::LocalEnergyEvaluator* h = ham_.get();
    const Wavefunction* base = wf_.get();
    const std::size_t S = num_states_;
    const std::size_t ne = sys_.num_electrons();
    core::parallel_for_walkers(
        B, opts_.seed ^ 0xE1E1ULL, step_idx,
        [&](std::size_t w, core::Arena& arena, core::PCG64& rng) {
          const core::ConstMatrixView X(walkers_.data() + w * walkers_.dim(1), S * ne, 3);
          ham::MultiStateEnergyResult res;
          h->eval_walker_multistate(*base, X, rng, arena, res);
          el_re_[w] = res.trace_re;
          el_im_[w] = res.trace_im;
          double sp_re = 0.0, sp_im = 0.0, s2_tr = 0.0;
          if (spen != nullptr) {
            core::ArenaScope scope(arena);
            auto pre = core::make_arena_matrix<double>(arena, S, S, true);
            auto pim = base->is_complex() ? core::make_arena_matrix<double>(arena, S, S, true)
                                          : core::MatrixView<double>{};
            spen->eval_multi_state(*base, X, pre, pim, arena, &rng);
            for (std::size_t i = 0; i < S; ++i) {
              sp_re += pre(i, i);
              if (!pim.empty()) sp_im += pim(i, i);
            }
          }
          if (w_s2 != 0.0) {
            core::Tensor<double> s2m;
            ham::eval_s2_matrix(*base, X, arena, s2m);
            for (std::size_t i = 0; i < S; ++i) s2_tr += s2m(i, i);
          }
          symm_pen_re_[w] = sp_re;
          s2_vals_[w] = s2_tr;
          el_eff_re_[w] = el_re_[w] + sp_re + w_s2 * s2_tr;
          el_eff_im_[w] = el_im_[w] + sp_im;
        },
        pool_, opts_.num_threads);
    return;
  }

  if (!do_pen) {
    ham_->eval_batch(*wf_, walkers_.matrix_view(), opts_.seed ^ 0xE1E1ULL, step_idx, el_re_.data(),
                     el_im_.data(), nullptr, {}, {}, pool_, opts_.num_threads);
    return;
  }

  const ham::LocalEnergyEvaluator* h = ham_.get();
  const Wavefunction* base = wf_.get();
  const std::size_t ne = sys_.num_electrons();
  core::parallel_for_walkers(
      B, opts_.seed ^ 0xE1E1ULL, step_idx,
      [&](std::size_t w, core::Arena& arena, core::PCG64& rng) {
        const core::ConstMatrixView R(walkers_.data() + w * walkers_.dim(1), ne, 3);
        const auto br = h->eval_walker(*base, R, rng, arena);
        el_re_[w] = br.total_re;
        el_im_[w] = br.total_im;
        double sp_re = 0.0, sp_im = 0.0, s2_v = 0.0;
        if (spen != nullptr) {
          const auto p = spen->eval_single_state(*base, R, arena, &rng);
          sp_re = p.real();
          sp_im = p.imag();
        }
        if (w_s2 != 0.0) {
          s2_v = ham::eval_s2_local(*base, R, arena);
        }
        symm_pen_re_[w] = sp_re;
        s2_vals_[w] = s2_v;
        el_eff_re_[w] = el_re_[w] + sp_re + w_s2 * s2_v;
        el_eff_im_[w] = el_im_[w] + sp_im;
      },
      pool_, opts_.num_threads);
}

void Trainer::fused_spring_update(std::uint64_t step_idx, const double* smc_weights,
                                  TrainStepStats& st) {
  // ONE OpenMP pass per walker: Forward-Laplacian local energy [+ ST-VMC penalties] + score row.
  const std::size_t B = walkers_.dim(0);
  const std::size_t P = wf_->num_params();
  const bool cmplx = wf_->is_complex();
  const std::size_t ne = sys_.num_electrons();
  const bool do_pen = has_local_penalties();
  const net::SymmetryPenaltyEvaluator* spen = symm_penalty_.get();
  const double w_s2 = cfg_.optim.spin_energy;
  s2_vals_valid_ = (w_s2 != 0.0);

  if (score_matrix_.rank() != 2 || score_matrix_.dim(0) != (cmplx ? 2 * B : B) ||
      score_matrix_.dim(1) != P) {
    score_matrix_.resize({cmplx ? 2 * B : B, P}, false);
  }
  const auto t0 = Clock::now();
  const ham::LocalEnergyEvaluator* h = ham_.get();
  const Wavefunction* wf = wf_.get();
  core::parallel_for_walkers(
      B, opts_.seed ^ 0xE1E1ULL, step_idx,
      [&](std::size_t w, core::Arena& arena, core::PCG64& rng) {
        const core::ConstMatrixView R(walkers_.data() + w * walkers_.dim(1), ne, 3);
        const auto br = h->eval_walker(*wf, R, rng, arena);
        el_re_[w] = br.total_re;
        el_im_[w] = br.total_im;
        if (do_pen) {
          double sp_re = 0.0, sp_im = 0.0, s2_v = 0.0;
          if (spen != nullptr) {
            const auto p = spen->eval_single_state(*wf, R, arena, &rng);
            sp_re = p.real();
            sp_im = p.imag();
          }
          if (w_s2 != 0.0) {
            s2_v = ham::eval_s2_local(*wf, R, arena);
          }
          symm_pen_re_[w] = sp_re;
          s2_vals_[w] = s2_v;
          el_eff_re_[w] = el_re_[w] + sp_re + w_s2 * s2_v;
          el_eff_im_[w] = el_im_[w] + sp_im;
        }
        wf->eval_param_grad(R, score_matrix_.data() + w * P,
                            cmplx ? score_matrix_.data() + (B + w) * P : nullptr, arena, nullptr);
      },
      pool_, opts_.num_threads);
  st.energy_time_ms = ms_since(t0);
  if (do_pen) {
    double sp_mean = 0.0, sp_var = 0.0, s2_mean = 0.0, s2_var = 0.0;
    mean_var(symm_pen_re_, sp_mean, sp_var);
    if (w_s2 != 0.0) mean_var(s2_vals_, s2_mean, s2_var);
    st.symm_penalty = sp_mean;
    st.penalty = sp_mean + w_s2 * s2_mean;
  }

  const auto t1 = Clock::now();
  const core::ConstMatrixView O_re(score_matrix_.data(), B, P);
  const core::ConstMatrixView O_im = cmplx ? core::ConstMatrixView(score_matrix_.data() + B * P, B, P)
                                           : core::ConstMatrixView{};
  const opt::MatrixScoreProvider prov(O_re, O_im);
  core::PCG64 rng = core::PCG64::for_walker(opts_.seed, step_idx, 0x5E1F);
  wf_->get_params(theta_.data());
  const double* opt_el_re = do_pen ? el_eff_re_.data() : el_re_.data();
  const double* opt_el_im = cmplx ? (do_pen ? el_eff_im_.data() : el_im_.data()) : nullptr;
  st.opt = optb_->spring->step(theta_.data(), prov, opt_el_re, opt_el_im, smc_weights, nullptr, &rng);
  wf_->set_params(theta_.data());
  st.update_time_ms = ms_since(t1);
}

TrainStepStats Trainer::update_parameters(std::uint64_t step_idx, const double* smc_weights) {
  TrainStepStats st;
  s2_vals_valid_ = false;
  const auto& oc = cfg_.optim;
  const std::size_t B = walkers_.dim(0);
  const std::size_t P = wf_->num_params();
  const bool cmplx = wf_->is_complex();
  const core::ConstMatrixView W = walkers_.matrix_view();
  auto apply_grad = [&](double loss, double var) {
    wf_->get_params(theta_.data());
    if (optb_->adam) st.opt = optb_->adam->step(theta_.data(), grad_.data(), P, loss, var);
    if (optb_->lamb) st.opt = optb_->lamb->step(theta_.data(), grad_.data(), P, loss, var);
    if (optb_->kfac) st.opt = optb_->kfac->step_from_grad(theta_.data(), grad_.data(), B, loss, var);
    if (optb_->type != "none") wf_->set_params(theta_.data());
  };
  opt::KfacCurvatureEstimator* kacc = optb_->kfac ? &optb_->kfac->estimator() : nullptr;

  // ---- Special objectives (gradient-based) ----
  if (wqmc_loss_ || overlap_loss_ || anchor_loss_ || maxmin_loss_) {
    if (kacc) kacc->begin_batch();
    double* g = (optb_->type == "none") ? nullptr : grad_.data();
    const auto t0 = Clock::now();
    if (wqmc_loss_) {
      const auto aux = wqmc_loss_->evaluate(*opt_wf_, W, opts_.seed, step_idx, g, kacc, pool_);
      std::copy(aux.local_energy.data(), aux.local_energy.data() + B, el_re_.begin());
      st.energy_time_ms = ms_since(t0);
      apply_grad(aux.loss, aux.variance);
    } else if (overlap_loss_) {
      // Overlap loss differentiates the base multi-state network on stacked `[B, S*D]` walkers.
      const auto aux = overlap_loss_->evaluate(*wf_, W, opts_.seed, step_idx, g, kacc, pool_);
      st.state_energies = aux.energy;
      st.penalty = aux.loss - aux.weighted_clipped_energy;
      for (std::size_t b = 0; b < B; ++b) {
        double s = 0.0;
        for (std::size_t i = 0; i < num_states_; ++i) s += aux.local_energy.data()[b * num_states_ + i];
        el_re_[b] = s;
      }
      st.energy_time_ms = ms_since(t0);
      apply_grad(aux.loss, 0.0);
    } else if (anchor_loss_) {
      const auto aux = anchor_loss_->evaluate(*opt_wf_, W, opts_.seed, step_idx, g, kacc, {},
                                              nullptr, nullptr, smc_weights, pool_);
      std::copy(aux.local_energy.data(), aux.local_energy.data() + B, el_re_.begin());
      st.penalty = aux.penalty_loss + aux.symm_loss;
      st.energy_time_ms = ms_since(t0);
      apply_grad(aux.loss, aux.variance);
    } else {
      const auto aux = maxmin_loss_->evaluate(*opt_wf_, W, maxmin_opt_->current_u(), opts_.seed,
                                              step_idx, g, kacc, {}, nullptr, nullptr, smc_weights, pool_);
      std::copy(aux.local_energy.data(), aux.local_energy.data() + B, el_re_.begin());
      st.penalty = aux.penalty_loss;
      st.energy_time_ms = ms_since(t0);
      maxmin_opt_->observe_and_maybe_step(static_cast<int>(t_), aux);
      apply_grad(aux.loss, aux.variance);
    }
    return st;
  }

  // ---- Standard VMC energy objective ----
  const bool fits_dense =
      static_cast<double>(B) * static_cast<double>(P) * (cmplx ? 16.0 : 8.0) <=
      static_cast<double>(oc.spring.gram.streaming_max_bytes);
  if (optb_->spring && cfg_.system.states == 0 && oc.spring.rnc.order <= 1 && fits_dense &&
      oc.spring.gram.mode != opt::GramMode::Streaming && oc.spring.gram.mode != opt::GramMode::Nystrom) {
    fused_spring_update(step_idx, smc_weights, st);
    return st;
  }

  if (optb_->gradient_based() || optb_->type == "none") {
    const auto t0 = Clock::now();
    double* g = optb_->gradient_based() ? grad_.data() : nullptr;
    if (!has_local_penalties()) {
      s2_vals_valid_ = false;
      const auto aux = vmc_loss_->evaluate(*opt_wf_, W, opts_.seed ^ 0xE1E1ULL, step_idx, g, nullptr,
                                           {}, nullptr, nullptr, smc_weights, pool_);
      std::copy(aux.local_energy_real.data(), aux.local_energy_real.data() + B, el_re_.begin());
      if (cmplx && !aux.local_energy_imag.empty()) {
        std::copy(aux.local_energy_imag.data(), aux.local_energy_imag.data() + B, el_im_.begin());
      }
      st.energy_time_ms = ms_since(t0);
      const auto t1 = Clock::now();
      if (g != nullptr) apply_grad(aux.loss, aux.variance);
      st.update_time_ms = ms_since(t1);
      return st;
    }

    compute_local_energies(step_idx, /*include_penalties=*/true);
    double sp_mean = 0.0, sp_var = 0.0, s2_mean = 0.0, s2_var = 0.0;
    mean_var(symm_pen_re_, sp_mean, sp_var);
    if (cfg_.optim.spin_energy != 0.0) mean_var(s2_vals_, s2_mean, s2_var);
    st.symm_penalty = sp_mean;
    st.penalty = sp_mean + cfg_.optim.spin_energy * s2_mean;
    st.energy_time_ms = ms_since(t0);

    const auto t1 = Clock::now();
    if (g != nullptr) {
      const double* w_base = W.data();
      const std::size_t w_ld = W.ld();
      vmc::VmcLossEvaluator precomp_loss(
          vmc::FullLocalEnergyFn([this, w_base, w_ld, cmplx](
                                     core::ConstMatrixView R, core::PCG64&, core::Arena&,
                                     double& e_re, double& e_im, core::MatrixView<double>,
                                     core::MatrixView<double>) {
            const std::size_t idx = static_cast<std::size_t>(R.data() - w_base) / w_ld;
            e_re = el_eff_re_[idx];
            e_im = cmplx ? el_eff_im_[idx] : 0.0;
          }),
          vmc_loss_->config());
      const auto aux = precomp_loss.evaluate(*opt_wf_, W, opts_.seed ^ 0xE1E1ULL, step_idx, g,
                                             nullptr, {}, nullptr, nullptr, smc_weights, pool_);
      apply_grad(aux.loss, aux.variance);
    }
    st.update_time_ms = ms_since(t1);
    return st;
  }

  // KFAC / SPRING (streaming, RNC, multi-state) / K-SPRING / EK-SPRING: E_L pass + optimizer pass.
  const auto t0 = Clock::now();
  const bool do_pen = has_local_penalties();
  compute_local_energies(step_idx, /*include_penalties=*/do_pen);
  if (do_pen) {
    double sp_mean = 0.0, sp_var = 0.0, s2_mean = 0.0, s2_var = 0.0;
    mean_var(symm_pen_re_, sp_mean, sp_var);
    if (cfg_.optim.spin_energy != 0.0) mean_var(s2_vals_, s2_mean, s2_var);
    st.symm_penalty = sp_mean;
    st.penalty = sp_mean + cfg_.optim.spin_energy * s2_mean;
  }
  st.energy_time_ms = ms_since(t0);
  const auto t1 = Clock::now();
  const double* ere = do_pen ? el_eff_re_.data() : el_re_.data();
  const double* eim = cmplx ? (do_pen ? el_eff_im_.data() : el_im_.data()) : nullptr;
  if (optb_->kfac) {
    st.opt = optb_->kfac->step_wavefunction(*opt_wf_, W, ere, eim, oc.clip_local_energy,
                                            oc.clip_median, oc.center_at_clip, opts_.num_threads);
  } else if (optb_->spring) {
    core::PCG64 rng = core::PCG64::for_walker(opts_.seed, step_idx, 0x5E1F);
    st.opt = optb_->spring->step_wavefunction(*opt_wf_, W, ere, eim, smc_weights, &rng,
                                              opts_.num_threads);
  } else if (optb_->kspring) {
    st.opt = optb_->kspring->step_wavefunction(*opt_wf_, W, ere, eim, opts_.num_threads);
  } else if (optb_->ekspring) {
    st.opt = optb_->ekspring->step_wavefunction(*opt_wf_, W, ere, eim,
                                                opts_.seed + static_cast<std::uint64_t>(step_idx),
                                                opts_.num_threads);
  }
  st.update_time_ms = ms_since(t1);
  return st;
}

TrainStepStats Trainer::step() {
  initialize();
  const auto t0 = Clock::now();
  const std::uint64_t step_idx = static_cast<std::uint64_t>(t_);
  std::vector<double> smc_w;
  double* smc_ptr = nullptr;
  if (cfg_.smc.enabled && cfg_.mcmc.kernel != "legacy") {
    smc_w.assign(cfg_.batch_size, 1.0);
    smc_ptr = smc_w.data();
  }

  const auto tm = Clock::now();
  const double pmove = run_mcmc(step_idx, smc_ptr);
  const double mcmc_ms = ms_since(tm);

  TrainStepStats st = update_parameters(step_idx, smc_ptr);
  st.step = t_;
  st.pmove = pmove;
  st.mcmc_time_ms = mcmc_ms;
  st.mcmc_width = mcmc_width();
  mean_var(el_re_, st.energy, st.variance);
  if (wf_->is_complex()) {
    double v_im = 0.0;
    mean_var(el_im_, st.energy_imag, v_im);
  }
  st.finite = std::isfinite(st.energy) && std::isfinite(st.variance);
  if (st.finite) ew_.update(st.energy);
  st.ewmean = ew_.mean;
  st.ewvar = ew_.variance;

  if (cfg_.observables.s2 && cfg_.system.states == 0) {
    if (s2_vals_valid_) {
      double v = 0.0;
      mean_var(s2_vals_, st.s2, v);
    } else {
      std::vector<double> s2(walkers_.dim(0), 0.0);
      const Wavefunction* wf = wf_.get();
      const std::size_t ne = sys_.num_electrons();
      core::parallel_for_walkers(
          walkers_.dim(0), opts_.seed, step_idx,
          [&](std::size_t w, core::Arena& arena, core::PCG64&) {
            s2[w] = ham::eval_s2_local(*wf, core::ConstMatrixView(walkers_.data() + w * walkers_.dim(1), ne, 3), arena);
          },
          pool_, opts_.num_threads);
      double v = 0.0;
      mean_var(s2, st.s2, v);
    }
  }

  if (symm_obs_ && cfg_.system.states == 0 && symm_obs_->num_static_ops() > 0) {
    const std::size_t B = walkers_.dim(0);
    const std::size_t n_ops = symm_obs_->num_static_ops();
    const Wavefunction* wf = wf_.get();
    const net::SymmetryObservableEvaluator* obs = symm_obs_.get();
    const std::size_t ne = sys_.num_electrons();
    core::Tensor<double> per_walker({B, n_ops * 2}, true);
    core::parallel_for_walkers(
        B, opts_.seed ^ 0x5757ULL, step_idx,
        [&](std::size_t w, core::Arena& arena, core::PCG64&) {
          core::MatrixView<double> dst(per_walker.data() + w * (n_ops * 2), n_ops, 2);
          obs->eval_walker(*wf, core::ConstMatrixView(walkers_.data() + w * walkers_.dim(1), ne, 3),
                           dst, arena);
        },
        pool_, opts_.num_threads);
    core::Tensor<double> mean_kk2({n_ops, 2}, true);
    const double inv_b = (B > 0) ? (1.0 / static_cast<double>(B)) : 0.0;
    for (std::size_t w = 0; w < B; ++w) {
      const double* row = per_walker.data() + w * (n_ops * 2);
      for (std::size_t i = 0; i < n_ops * 2; ++i) mean_kk2.data()[i] += inv_b * row[i];
    }
    const net::SymmetryStatsReport rep = obs->summarize(mean_kk2.matrix_view());
    st.symm_err = rep.max_err;
    st.symm_var = rep.max_var;
    st.symm_op_means.reserve(rep.ops.size());
    for (const auto& op : rep.ops) st.symm_op_means.push_back(op.mean);
  }

  st.step_time_ms = ms_since(t0);
  log_step(st);
  ++t_;
  if (ckpt_ && ckpt_->should_save(t_ - 1, cfg_.optim.iterations)) {
    ckpt_->save(make_checkpoint_payload());
  }
  return st;
}

std::vector<TrainStepStats> Trainer::run(std::int64_t num_steps,
                                         const std::function<bool(const TrainStepStats&)>& callback) {
  initialize();
  const std::int64_t n = (num_steps >= 0) ? num_steps : std::max<std::int64_t>(cfg_.optim.iterations - t_, 0);
  std::vector<TrainStepStats> hist;
  hist.reserve(static_cast<std::size_t>(std::min<std::int64_t>(n, 1 << 20)));
  for (std::int64_t i = 0; i < n; ++i) {
    hist.push_back(step());
    if (callback && !callback(hist.back())) break;
  }
  if (ckpt_) ckpt_->save(make_checkpoint_payload());
  if (csv_) csv_->flush();
  return hist;
}

std::pair<double, double> Trainer::evaluate_energy() {
  initialize();
  compute_local_energies(static_cast<std::uint64_t>(t_) ^ 0xEEEEULL);
  double m = 0.0, v = 0.0;
  mean_var(el_re_, m, v);
  return {m, v};
}

void Trainer::log_step(const TrainStepStats& st) {
  if (csv_ && (cfg_.log.stats_frequency <= 1 || st.step % cfg_.log.stats_frequency == 0)) {
    opt::TrainStatsRow row;
    row.step = st.step;
    row.energy = st.energy;
    row.energy_imag = st.energy_imag;
    row.ewmean = st.ewmean;
    row.ewvar = st.ewvar;
    row.pmove = st.pmove;
    row.variance = st.variance;
    row.mcmc_width = st.mcmc_width;
    row.mcmc_step_size = st.mcmc_width;
    row.opt = st.opt;
    row.state_energies = st.state_energies;
    row.s2 = st.s2;
    row.symm_proj = st.symm_penalty;
    row.symm_err = st.symm_err;
    row.symm_var = st.symm_var;
    row.symm_weights = st.symm_op_means;
    csv_->write_row(row, false);
  }
  if (opts_.verbose && opts_.print_every > 0 && st.step % opts_.print_every == 0) {
    std::printf("step %6lld | E = %+.6f | var = %.4e | ewm = %+.6f | pmove = %.3f | w = %.4f",
                static_cast<long long>(st.step), st.energy, st.variance, st.ewmean, st.pmove,
                st.mcmc_width);
    if (symm_penalty_) std::printf(" | spen = %.3e", st.symm_penalty);
    if (symm_obs_) std::printf(" | serr = %.3e | svar = %.3e", st.symm_err, st.symm_var);
    if (cfg_.observables.s2) std::printf(" | S2 = %.4f", st.s2);
    std::printf(" | %7.1f ms (mcmc %.1f, E_L %.1f, opt %.1f)\n", st.step_time_ms, st.mcmc_time_ms,
                st.energy_time_ms, st.update_time_ms);
    std::fflush(stdout);
  }
}

// =============================================================================
// Benchmark
// =============================================================================

BenchmarkReport Trainer::benchmark(int iters) {
  initialize();
  iters = std::max(1, iters);
  BenchmarkReport rep;
  rep.batch_size = walkers_.dim(0);
  rep.num_params = wf_->num_params();
  rep.num_threads = (opts_.num_threads > 0) ? opts_.num_threads : core::max_threads();
  const std::size_t B = walkers_.dim(0);
  const std::size_t rows = walkers_.dim(1) / 3;
  const Wavefunction* swf = sample_wf_.get();
  std::vector<double> sink(B, 0.0);

  auto time_it = [&](const std::function<void()>& fn) {
    fn();  // warm-up
    const auto t0 = Clock::now();
    for (int i = 0; i < iters; ++i) fn();
    return ms_since(t0) / iters;
  };

  rep.log_psi_ms = time_it([&] {
    core::parallel_for_walkers(
        B, 1, 1,
        [&](std::size_t w, core::Arena& arena, core::PCG64&) {
          sink[w] = swf->eval_log_psi(core::ConstMatrixView(walkers_.data() + w * walkers_.dim(1), rows, 3), arena).log_abs;
        },
        pool_, opts_.num_threads);
  });
  rep.local_energy_ms = time_it([&] { compute_local_energies(static_cast<std::uint64_t>(t_)); });

  const std::size_t P = opt_wf_->num_params();
  const int nthr = rep.num_threads;
  std::vector<std::vector<double>> tl(static_cast<std::size_t>(nthr), std::vector<double>(P, 0.0));
  const Wavefunction* owf = opt_wf_.get();
  rep.param_grad_ms = time_it([&] {
    core::parallel_for_walkers(
        B, 1, 1,
        [&](std::size_t w, core::Arena& arena, core::PCG64&) {
          owf->eval_param_grad(core::ConstMatrixView(walkers_.data() + w * walkers_.dim(1), rows, 3),
                               tl[static_cast<std::size_t>(core::thread_id()) % tl.size()].data(), nullptr, arena, nullptr);
        },
        pool_, opts_.num_threads);
  });

  const core::Tensor<double> saved_walkers = walkers_;
  rep.mcmc_ms = time_it([&] { run_mcmc(0xBE7C4ULL, nullptr); });
  walkers_ = saved_walkers;

  const bool verbose = opts_.verbose;
  opts_.verbose = false;
  std::vector<double> saved_theta(P, 0.0);
  wf_->get_params(saved_theta.data());
  rep.train_step_ms = time_it([&] { step(); });
  wf_->set_params(saved_theta.data());
  opts_.verbose = verbose;
  return rep;
}

// =============================================================================
// Checkpointing
// =============================================================================

opt::CheckpointPayload Trainer::make_checkpoint_payload() const {
  opt::CheckpointPayload p;
  p.step = std::max<std::int64_t>(t_ - 1, 0);
  p.positions = walkers_;
  const std::size_t B = walkers_.dim(0);
  const std::size_t ne_tot = walkers_.dim(1) / 3;
  p.spins.resize({B, ne_tot}, false);
  const std::vector<double> spins = sys_.canonical_spins();
  for (std::size_t b = 0; b < B; ++b) {
    for (std::size_t i = 0; i < ne_tot; ++i) p.spins(b, i) = spins[i % spins.size()];
  }
  p.atoms = sys_.atom_coords_tensor();
  p.charges = sys_.atom_charges();
  p.params.assign(wf_->num_params(), 0.0);
  wf_->get_params(p.params.data());
  p.mcmc_width = mcmc_width();
  p.optimizer_type = optb_ ? optb_->type : "none";
  auto put = [&p](const std::string& name, const std::vector<double>& v) {
    if (v.empty()) return;
    core::Tensor<double> t({v.size()}, false);
    std::copy(v.begin(), v.end(), t.data());
    p.opt_tensors[name] = std::move(t);
  };
  if (optb_) {
    if (optb_->adam) { put("adam_mu", optb_->adam->state().mu); put("adam_nu", optb_->adam->state().nu); }
    if (optb_->lamb) { put("adam_mu", optb_->lamb->state().mu); put("adam_nu", optb_->lamb->state().nu); }
    if (optb_->kfac) put("kfac_velocity", optb_->kfac->velocities());
    if (optb_->spring) {
      put("spring_phi", optb_->spring->state().phi);
      put("spring_diag", optb_->spring->state().diag_fisher_ema);
    }
    if (optb_->kspring) put("kspring_velocity", optb_->kspring->state().velocity);
    if (optb_->ekspring) put("ekspring_velocity", optb_->ekspring->state().velocity);
    core::Tensor<double> sc({1}, false);
    sc[0] = static_cast<double>(t_);
    p.opt_tensors["opt_step"] = std::move(sc);
  }
  return p;
}

std::string Trainer::save_checkpoint(const std::string& dir) {
  initialize();
  const std::string d = dir.empty() ? (save_dir_.empty() ? opt::ensure_save_directory("") : save_dir_)
                                    : opt::ensure_save_directory(dir);
  const opt::CheckpointPayload p = make_checkpoint_payload();
  const std::string path = opt::format_checkpoint_filename(d, p.step);
  opt::save_checkpoint_npz(path, p);
  return path;
}

bool Trainer::restore_checkpoint(const std::string& npz_path) {
  if (!wf_ || !optb_) {
    throw std::logic_error("restore_checkpoint requires an initialized Trainer");
  }
  const opt::RestoreOutcome r = opt::load_checkpoint_npz(npz_path, cfg_.batch_size, optb_->type,
                                                         wf_->num_params());
  if (!r.restored) return false;
  const auto& p = r.payload;
  if (p.params.size() != wf_->num_params()) {
    throw std::runtime_error("Checkpoint parameter count mismatch: " + npz_path);
  }
  wf_->set_params(p.params.data());
  theta_ = p.params;
  if (p.positions.rank() == 2 && p.positions.dim(1) == walkers_.dim(1) &&
      p.positions.dim(0) == walkers_.dim(0)) {
    walkers_ = p.positions;
  }
  legacy_width_ = p.mcmc_width;
  sampler_state_.width = p.mcmc_width;
  t_ = r.t_init;
  if (r.opt_state_compatible) {
    auto get = [&p](const std::string& name, std::vector<double>& dst) {
      auto it = p.opt_tensors.find(name);
      if (it != p.opt_tensors.end() && it->second.size() == dst.size()) {
        std::copy(it->second.data(), it->second.data() + dst.size(), dst.begin());
      }
    };
    std::int64_t opt_step = t_;
    if (auto it = p.opt_tensors.find("opt_step"); it != p.opt_tensors.end() && it->second.size() == 1) {
      opt_step = static_cast<std::int64_t>(it->second[0]);
    }
    if (optb_->adam) { get("adam_mu", optb_->adam->state().mu); get("adam_nu", optb_->adam->state().nu); optb_->adam->state().step = opt_step; }
    if (optb_->lamb) { get("adam_mu", optb_->lamb->state().mu); get("adam_nu", optb_->lamb->state().nu); optb_->lamb->state().step = opt_step; }
    if (optb_->kfac) { get("kfac_velocity", optb_->kfac->velocities()); optb_->kfac->set_step_count(opt_step); }
    if (optb_->spring) {
      get("spring_phi", optb_->spring->state().phi);
      get("spring_diag", optb_->spring->state().diag_fisher_ema);
      optb_->spring->state().step = opt_step;
    }
    if (optb_->kspring) { get("kspring_velocity", optb_->kspring->state().velocity); optb_->kspring->state().step = opt_step; }
    if (optb_->ekspring) { get("ekspring_velocity", optb_->ekspring->state().velocity); optb_->ekspring->state().step = opt_step; }
  }
  if (opts_.verbose) {
    std::printf("[trainer] restored %s (t_init = %lld, opt_state %s)\n", npz_path.c_str(),
                static_cast<long long>(t_), r.opt_state_compatible ? "restored" : "reset");
  }
  return true;
}

// =============================================================================
// ST-VMC Symmetry Config Builders (shared by CPU Trainer & CUDA GpuTrainer)
// =============================================================================

std::vector<net::SymmetryTerm> build_symmetry_projection_terms(const opt::SymmetrySubConfig& sc) {
  const std::string g = lower(sc.group);
  const char primary = sc.primary_axis.empty()
                           ? 'y'
                           : static_cast<char>(std::tolower(static_cast<unsigned char>(sc.primary_axis[0])));
  if (g == "c3") {
    const char sector = sc.irrep.empty() ? 'A' : static_cast<char>(std::toupper(static_cast<unsigned char>(sc.irrep[0])));
    return net::c3_projection_terms(sector, sc.axis);
  }
  if (g == "d6h" || g == "benzene") {
    return net::d6h_projection_terms(sc.irrep, primary);
  }
  if (g == "mirror" || g == "sigma") {
    return net::involution_projection_terms(net::mirror_matrix(sc.axis), sc.target);
  }
  if (g == "inversion" || g == "inv" || g == "ci") {
    return net::involution_projection_terms(net::inversion_matrix(), sc.target);
  }
  throw std::invalid_argument(
      "symmetry_projection.group must be 'c3', 'd6h', 'mirror', or 'inversion' (got '" + sc.group + "')");
}

std::vector<net::SymmetryOp> build_symmetry_ops(const opt::SymmetrySubConfig& sc,
                                                double default_weight) {
  constexpr double kPi = 3.14159265358979323846264338327950288;
  const std::string g = lower(sc.group);
  const double w = (sc.weight > 0.0) ? sc.weight : default_weight;
  const char primary = sc.primary_axis.empty()
                           ? 'y'
                           : static_cast<char>(std::tolower(static_cast<unsigned char>(sc.primary_axis[0])));
  std::vector<net::SymmetryOp> ops;

  if (g == "d6h" || g == "benzene") {
    ops = net::benzene_d6h_ops(sc.irrep, primary, sc.component, sc.include_inversion,
                               sc.use_c3_only, w);
  } else if (g == "c3") {
    double tgt = sc.target;
    if (!sc.irrep.empty()) {
      const char c0 = static_cast<char>(std::toupper(static_cast<unsigned char>(sc.irrep[0])));
      if (c0 == 'A') tgt = 1.0;
      else if (c0 == 'E') tgt = -0.5;
    }
    ops.push_back(net::make_rotation_op(sc.axis, 2.0 * kPi / 3.0, tgt, w, "K_C3"));
  } else if (g == "mirror" || g == "sigma") {
    ops.push_back(net::make_mirror_op(sc.axis, sc.target, w));
  } else if (g == "inversion" || g == "inv" || g == "ci") {
    ops.push_back(net::make_inversion_op(sc.target, w));
  } else if (g == "rotation") {
    ops.push_back(net::make_rotation_op(sc.axis, sc.angle, sc.target, w));
  } else if (g == "so3") {
    const double w_so3 = (sc.random_so3_weight > 0.0) ? sc.random_so3_weight : w;
    if (w_so3 > 0.0) ops.push_back(net::make_random_so3_op(w_so3));
    return ops;
  } else if (!g.empty()) {
    throw std::invalid_argument(
        "symmetry.group must be 'd6h', 'c3', 'mirror', 'inversion', 'rotation', or 'so3' (got '" +
        sc.group + "')");
  }

  if (sc.random_so3_weight > 0.0) {
    ops.push_back(net::make_random_so3_op(sc.random_so3_weight));
  }
  return ops;
}

opt::SymmetrySubConfig resolve_symmetry_observable_config(const opt::FermiNetConfig& cfg) {
  const auto& obs = cfg.observables.symmetry;
  if (!obs.group.empty() || obs.random_so3_weight > 0.0) return obs;
  if (cfg.optim.symmetry.enabled && (!cfg.optim.symmetry.group.empty() || cfg.optim.symmetry.random_so3_weight > 0.0)) {
    return cfg.optim.symmetry;
  }
  if (cfg.network.symmetry_projection.enabled && !cfg.network.symmetry_projection.group.empty()) {
    return cfg.network.symmetry_projection;
  }
  return obs;
}

// =============================================================================
// CLI presets
// =============================================================================

opt::FermiNetConfig make_preset(const std::string& name) {
  const std::string n = lower(name);
  if (n == "h2") return opt::presets::make_diatomic("H", "H", 1.4);
  if (n == "lih") return opt::presets::make_diatomic("Li", "H", 3.015);
  if (n == "n2") return opt::presets::make_diatomic("N", "N", 2.074);
  if (n == "ch4") return opt::presets::make_ch4();
  if (n == "h4") return opt::presets::make_h4();
  if (n == "c_ccecp" || n == "c-ccecp") {
    opt::FermiNetConfig c = opt::presets::make_atom("C");
    c.system.ecp = "ccecp";
    return c;
  }
  // Single-atom presets by element symbol (`he`, `li`, `be`, `c`, `n`, `o`, `ne`, ...).
  if (!n.empty() && n.size() <= 2) {
    std::string sym = n;
    sym[0] = static_cast<char>(std::toupper(static_cast<unsigned char>(sym[0])));
    try {
      (void)opt::element_by_symbol(sym);
      return opt::presets::make_atom(sym);
    } catch (const std::exception&) {
    }
  }
  return opt::presets::make_by_name(name);
}

}  // namespace ferminet::train
