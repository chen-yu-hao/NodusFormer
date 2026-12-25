#include "ferminet/train/trainer.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <numeric>
#include <stdexcept>

#include "ferminet/core/linalg.hpp"
#include "ferminet/ham/observables.hpp"
#include "ferminet/net/ferminet.hpp"
#include "ferminet/net/fir_nodusformer.hpp"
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
  for (auto& c : s)
    c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  return s;
}

/// Evaluates through `eval_wf` (e.g. an ensemble wrapper) while routing `set_params` to the
/// parameter-owning base network, so every optimizer's `step_wavefunction` works uniformly.
class ParamForwardingWavefunction final : public Wavefunction {
 public:
  ParamForwardingWavefunction(const Wavefunction& eval_wf, Wavefunction& owner) : eval_(eval_wf), owner_(owner) {}

  const SystemSpec& system() const noexcept override { return eval_.system(); }
  std::size_t num_states() const noexcept override { return eval_.num_states(); }
  bool is_complex() const noexcept override { return eval_.is_complex(); }
  std::size_t num_params() const noexcept override { return owner_.num_params(); }
  const std::vector<ParamBlockMeta>& param_blocks() const noexcept override { return owner_.param_blocks(); }
  void get_params(double* out) const override { owner_.get_params(out); }
  void set_params(const double* in) override { owner_.set_params(in); }

  PsiVal eval_log_psi(core::ConstMatrixView R, core::Arena& a) const override { return eval_.eval_log_psi(R, a); }
  JetEvalResult eval_jet(core::ConstMatrixView R,
                         double* g,
                         double* gp,
                         core::Arena& a,
                         const double* L) const override {
    return eval_.eval_jet(R, g, gp, a, L);
  }
  PsiVal eval_param_grad(core::ConstMatrixView R,
                         double* d,
                         double* dp,
                         core::Arena& a,
                         KfacBlockAccumulator* k) const override {
    return eval_.eval_param_grad(R, d, dp, a, k);
  }
  bool supports_single_electron() const noexcept override { return eval_.supports_single_electron(); }
  std::unique_ptr<SingleElectronState> init_single_electron(core::ConstMatrixView R, core::Arena& a) const override {
    return eval_.init_single_electron(R, a);
  }
  PsiVal ratio_single_electron(const SingleElectronState& s,
                               std::size_t e,
                               const double* p,
                               core::Arena& a) const override {
    return eval_.ratio_single_electron(s, e, p, a);
  }
  void ratios_single_electron_batch(const SingleElectronState& s,
                                    std::size_t e,
                                    core::ConstMatrixView np,
                                    PsiVal* out,
                                    core::Arena& a) const override {
    eval_.ratios_single_electron_batch(s, e, np, out, a);
  }
  void accept_single_electron(SingleElectronState& s, std::size_t e, const double* p, core::Arena& a) const override {
    eval_.accept_single_electron(s, e, p, a);
  }

 private:
  const Wavefunction& eval_;
  Wavefunction& owner_;
};

net::EnvelopeKind envelope_kind(const std::string& name, bool pbc) {
  const std::string n = lower(name);
  if (n == "isotropic" || n.empty())
    return pbc ? net::EnvelopeKind::kPbcMultiwave : net::EnvelopeKind::kIsotropic;
  if (n == "diagonal")
    return net::EnvelopeKind::kDiagonal;
  if (n == "full")
    return net::EnvelopeKind::kFull;
  if (n == "bottleneck")
    return net::EnvelopeKind::kBottleneck;
  if (n == "null")
    return net::EnvelopeKind::kNull;
  if (n == "sto")
    return net::EnvelopeKind::kSto;
  if (n == "sto_poly")
    return net::EnvelopeKind::kStoPoly;
  if (n == "multiwave")
    return net::EnvelopeKind::kPbcMultiwave;
  throw std::invalid_argument("Unknown network.envelope: " + name);
}

vmc::SamplerKernel sampler_kernel(const std::string& k) {
  const std::string n = lower(k);
  if (n == "rwmh")
    return vmc::SamplerKernel::kRwmh;
  if (n == "multiscale_rwmh")
    return vmc::SamplerKernel::kMultiscaleRwmh;
  if (n == "unr_mala")
    return vmc::SamplerKernel::kUnrMala;
  if (n == "unr_ghmc")
    return vmc::SamplerKernel::kUnrGhmc;
  if (n == "single_electron")
    return vmc::SamplerKernel::kSingleElectron;
  if (n == "hybrid")
    return vmc::SamplerKernel::kHybrid;
  throw std::invalid_argument("Unknown mcmc.kernel: " + k);
}

vmc::AdaptMode adapt_mode(const std::string& m) {
  const std::string n = lower(m);
  if (n == "robbins_monro")
    return vmc::AdaptMode::kRobbinsMonro;
  if (n == "legacy")
    return vmc::AdaptMode::kLegacy;
  if (n == "none")
    return vmc::AdaptMode::kNone;
  return vmc::AdaptMode::kDualAveraging;
}

void mean_var(const std::vector<double>& v, double& mean, double& var) {
  const std::size_t n = v.size();
  mean = 0.0;
  var = 0.0;
  if (n == 0)
    return;
  for (double x : v)
    mean += x;
  mean /= static_cast<double>(n);
  for (double x : v)
    var += (x - mean) * (x - mean);
  var /= static_cast<double>(n);
}

void weighted_mean_var_and_probs(const std::vector<double>& v,
                                 const double* weights,
                                 double& mean,
                                 double& var,
                                 std::vector<double>& probs_out) {
  const std::size_t n = v.size();
  mean = 0.0;
  var = 0.0;
  probs_out.assign(n, 0.0);
  if (n == 0)
    return;
  if (weights == nullptr) {
    const double inv_n = 1.0 / static_cast<double>(n);
    std::fill(probs_out.begin(), probs_out.end(), inv_n);
    mean_var(v, mean, var);
    return;
  }
  double w_sum = 0.0;
  for (std::size_t i = 0; i < n; ++i) {
    const double w = (std::isfinite(weights[i]) && weights[i] > 0.0) ? weights[i] : 0.0;
    probs_out[i] = w;
    w_sum += w;
  }
  if (w_sum <= 0.0 || !std::isfinite(w_sum)) {
    const double inv_n = 1.0 / static_cast<double>(n);
    std::fill(probs_out.begin(), probs_out.end(), inv_n);
    mean_var(v, mean, var);
    return;
  }
  const double inv_w = 1.0 / w_sum;
  for (std::size_t i = 0; i < n; ++i) {
    probs_out[i] *= inv_w;
    mean += probs_out[i] * v[i];
  }
  for (std::size_t i = 0; i < n; ++i) {
    const double d = v[i] - mean;
    var += probs_out[i] * d * d;
  }
}

bool is_point_group_symmetry_subconfig(const opt::SymmetrySubConfig& sc) {
  if (!sc.enabled || sc.group.empty() || sc.irrep.empty())
    return false;
  const std::string g = lower(sc.group);
  return (g == "c2v" || g == "d2h" || g == "d_inf_h" || g == "dinfh" || g == "c3v" || g == "cs");
}

std::optional<vmc::PointGroupSymmetryConfig> build_point_group_from_subconfig(const SystemSpec& sys,
                                                                              const opt::SymmetrySubConfig& sc) {
  if (!is_point_group_symmetry_subconfig(sc))
    return std::nullopt;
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
    throw std::invalid_argument("optim.symmetry.group must be one of {'c2v','d2h','d_inf_h','c3v','cs'}, got: " +
                                sc.group);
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
  std::unique_ptr<opt::Optimizer> opt;
  opt::AdamOptimizer* adam = nullptr;
  opt::LambOptimizer* lamb = nullptr;
  opt::KfacOptimizer* kfac = nullptr;
  opt::SpringOptimizer* spring = nullptr;
  opt::KSpringOptimizer* kspring = nullptr;
  opt::EkSpringOptimizer* ekspring = nullptr;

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
    throw std::logic_error(
        "Trainer::set_fde_spec must be called before initialize(); use update_fde() after initialize()");
  }
  spec.validate();
  fde_spec_ = spec;
}

void Trainer::update_fde(const ham::FDEPotentialSpec& spec) {
  spec.validate();
  fde_spec_ = spec;
  if (initialized_) {
    if (ham_)
      ham_->update_fde(spec);
    if (ham_state_specific_)
      ham_state_specific_->update_fde(spec);
  }
}

void Trainer::set_custom_ecp(const std::string& symbol, const ham::ECPAtomSpec& spec) {
  if (initialized_) {
    throw std::logic_error("Trainer::set_custom_ecp must be called before initialize()");
  }
  custom_ecp_specs_[symbol] = spec;
}

void Trainer::set_custom_ecps(std::unordered_map<std::string, ham::ECPAtomSpec> specs) {
  if (initialized_) {
    throw std::logic_error("Trainer::set_custom_ecps must be called before initialize()");
  }
  for (auto& kv : specs) {
    custom_ecp_specs_[kv.first] = std::move(kv.second);
  }
}

void Trainer::set_pp_per_element(std::unordered_map<std::string, std::string> pp_map) {
  if (initialized_) {
    throw std::logic_error("Trainer::set_pp_per_element must be called before initialize()");
  }
  pp_per_element_ = std::move(pp_map);
}

void Trainer::set_core_hole_spec(ham::CoreOrbitalSpec spec) {
  if (initialized_) {
    throw std::logic_error("Trainer::set_core_hole_spec must be called before initialize()");
  }
  spec.validate(false);
  core_hole_spec_ = std::move(spec);
}

void Trainer::set_spinor_ghf_spec(ham::SpinorGhfSpec spec) {
  ghf_spec_ = std::move(spec);
  has_ghf_spec_ = true;
}

void Trainer::set_custom_so_ecp_specs(std::unordered_map<std::string, ham::SOECPAtomSpec> specs) {
  custom_so_ecp_specs_ = std::move(specs);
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
  if (!quad.empty())
    hopts.pp_options.quad_rule = quad;
  hopts.custom_ecp_specs = custom_ecp_specs_;
  hopts.pp_per_element = pp_per_element_;

  const auto& rc = cfg_.system.relativistic;
  const std::string rh = lower(rc.hamiltonian);
  if (rh == "zora") {
    hopts.relativistic =
        rc.spin_orbit ? ham::RelativisticHamiltonianKind::kZoraSo : ham::RelativisticHamiltonianKind::kZora;
  } else if (rh == "zora_so") {
    hopts.relativistic = ham::RelativisticHamiltonianKind::kZoraSo;
  } else if (rh == "so_ecp") {
    hopts.relativistic = ham::RelativisticHamiltonianKind::kSoEcp;
  } else {
    hopts.relativistic = ham::RelativisticHamiltonianKind::kNone;
  }

  hopts.zora_options.speed_of_light = rc.speed_of_light;
  hopts.zora_options.spin_orbit = (rh == "zora_so") || rc.spin_orbit;
  hopts.zora_options.potential = ham::parse_zora_potential(rc.zora_potential);
  hopts.zora_options.so_screening = ham::parse_so_screening(rc.so_screening);
  hopts.zora_options.marginalize_spins = (rc.marginal_spin_max_electrons > 0);
  hopts.zora_options.marginal_spin_max_electrons = rc.marginal_spin_max_electrons;

  hopts.so_ecp_options.quad_points = rc.so_ecp_quad_points;
  hopts.so_ecp_options.marginalize_spins = (rc.marginal_spin_max_electrons > 0);
  hopts.so_ecp_options.marginal_spin_max_electrons = rc.marginal_spin_max_electrons;
  hopts.so_ecp_spec = !rc.so_ecp.empty() ? rc.so_ecp : cfg_.system.ecp;
  hopts.custom_so_ecp_specs = custom_so_ecp_specs_;
  if (hopts.relativistic == ham::RelativisticHamiltonianKind::kSoEcp) {
    hopts.pp_type.clear();  // Handled directly by `SOECPEvaluator`
  }

  // Discover stripped core electrons, then rebuild the evaluator on the valence system.
  if (!hopts.pp_type.empty() || !hopts.custom_ecp_specs.empty() || !hopts.pp_per_element.empty() ||
      hopts.relativistic == ham::RelativisticHamiltonianKind::kSoEcp) {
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

net::LapNetConfig make_lapnet_config(const opt::NetworkConfig& nc, net::EnvelopeConfig env) {
  net::LapNetConfig c;
  c.num_layers = nc.lapnet.num_layers;
  c.num_heads = nc.lapnet.num_heads;
  c.heads_dim = nc.lapnet.heads_dim;
  c.num_local_updates = nc.lapnet.num_local_updates;
  c.use_layer_norm = nc.lapnet.use_layer_norm;
  c.use_input_bias = nc.lapnet.use_input_bias;
  c.use_backbone_bias = nc.lapnet.use_backbone_bias;
  c.envelope = env;
  c.jastrow_alpha_init = nc.lapnet.jastrow_alpha_init;
  c.abs_isotropic = nc.lapnet.abs_isotropic;
  c.rescale_inputs = nc.lapnet.rescale_inputs;
  c.bias_orbitals = nc.bias_orbitals;
  c.determinants = nc.determinants;
  c.jastrow = nc.jastrow == "none" ? net::JastrowKind::kNone : net::JastrowKind::kSimpleEE;
  return c;
}

void Trainer::build_wavefunction() {
  const auto& nc = cfg_.network;
  const auto& rc = cfg_.system.relativistic;
  const std::string rh = lower(rc.hamiltonian);
  const bool is_zora_so = (rh == "zora_so");
  const bool is_so_ecp = (rh == "so_ecp");
  const bool use_zora = (rh == "zora" || rh == "zora_so");
  const bool use_so = is_zora_so || rc.spin_orbit;
  const bool use_spinor = is_zora_so || is_so_ecp || use_so || nc.spinor;
  const bool pbc = sys_.pbc.enabled;

  const std::string jas = lower(nc.jastrow);
  const std::string ntype = lower(nc.network_type);
  const bool psiformer = (ntype == "psiformer");
  const bool nodusformer = (ntype == "nodusformer" || ntype == "fast_psiformer_lowrank");
  const bool fir_nodusformer = (ntype == "fir_nodusformer" || ntype == "fire_nodusformer");
  if (use_spinor && (nodusformer || fir_nodusformer)) {
    throw std::invalid_argument("2-component spinor wavefunctions support 'psiformer' or 'ferminet' backbones, not '" +
                                nc.network_type + "'");
  }
  net::JastrowKind jkind = net::JastrowKind::kNone;
  if (jas == "spatial_ee") {
    if (nodusformer || fir_nodusformer) {
      throw std::invalid_argument(
          "network.jastrow='spatial_ee' is not supported with NodusFormer/FiR-NodusFormer; use 'simple_ee' or 'none'");
    }
    jkind = net::JastrowKind::kSpatialEE;
  } else if (jas == "simple_ee" || (jas == "default" && (psiformer || nodusformer || fir_nodusformer))) {
    jkind = net::JastrowKind::kSimpleEE;
  }

  if (use_spinor) {
    net::SpinorConfig sc;
    sc.backbone = psiformer ? "psiformer" : "ferminet";
    sc.determinants = static_cast<std::size_t>(nc.determinants);
    sc.bias_orbitals = nc.bias_orbitals;

    if (!rc.spin_representation.empty()) {
      sc.spin_representation = lower(rc.spin_representation);
    } else if (is_so_ecp || cfg_.mcmc.spin_sampling || (is_zora_so && psiformer)) {
      sc.spin_representation = "discrete";
    } else {
      sc.spin_representation = is_zora_so ? "continuous" : "discrete";
    }

    if (!rc.j0_projection.empty()) {
      sc.spin_in_backbone = 0;
    } else if (nc.psiformer.spin_in_backbone >= 0) {
      sc.spin_in_backbone = nc.psiformer.spin_in_backbone;
    } else if (sc.spin_representation == "continuous" || is_so_ecp) {
      sc.spin_in_backbone = 0;
    } else if (use_so) {
      sc.spin_in_backbone = (static_cast<int>(sys_.num_electrons()) <= rc.spin_backbone_max_electrons) ? 1 : 0;
    } else {
      sc.spin_in_backbone = 1;
    }

    sc.so_adapted_orbitals = is_so_ecp ? false : rc.so_adapted_orbitals;
    sc.nuclear_singularity = is_so_ecp ? false : (use_zora && rc.nuclear_singularity);
    sc.thomson_cusp = sc.nuclear_singularity && rc.thomson_cusp;
    sc.singularity_radius = rc.singularity_radius;
    sc.speed_of_light = rc.speed_of_light;
    sc.zora_envelope_init = use_zora;
    sc.zora_features = nc.zora_features;
    sc.rescale_inputs = nc.rescale_inputs;
    sc.jastrow = jkind;
    sc.parity = cfg_.system.parity;
    sc.has_target_mj = rc.has_target_mj;
    sc.target_mj = rc.target_mj;
    sc.mj_projection_order = rc.mj_projection_order;
    sc.j0_projection = rc.j0_projection;
    sc.symmetry_center = (sys_.atoms.size() == 1) ? sys_.atoms[0].coords : std::array<double, 3>{0.0, 0.0, 0.0};

    sc.num_layers = static_cast<std::size_t>(nc.psiformer.num_layers);
    sc.num_heads = static_cast<std::size_t>(nc.psiformer.num_heads);
    sc.heads_dim = static_cast<std::size_t>(nc.psiformer.heads_dim);
    sc.mlp_hidden_dims.assign(nc.psiformer.mlp_hidden_dims.begin(), nc.psiformer.mlp_hidden_dims.end());
    const std::string nt = lower(nc.psiformer.norm_type);
    if (nt == "rms")
      sc.norm_type = net::SpinorNormKind::kRmsNorm;
    else if (nt == "none")
      sc.norm_type = net::SpinorNormKind::kNone;
    else if (nt == "layer")
      sc.norm_type = net::SpinorNormKind::kLayerNorm;
    else
      sc.norm_type = nc.psiformer.use_layer_norm ? net::SpinorNormKind::kLayerNorm : net::SpinorNormKind::kNone;
    sc.norm_position =
        (lower(nc.psiformer.norm_position) == "pre") ? net::SpinorNormPosition::kPre : net::SpinorNormPosition::kPost;
    sc.final_norm = nc.psiformer.final_norm;
    sc.mlp_linear_out = nc.psiformer.mlp_linear_out;
    sc.residual_init_scale = nc.psiformer.residual_init_scale;

    sc.ferminet_hidden_dims.clear();
    for (const auto& hd : nc.ferminet.hidden_dims) {
      sc.ferminet_hidden_dims.emplace_back(static_cast<std::size_t>(hd.first), static_cast<std::size_t>(hd.second));
    }

    spinor_wf_ = std::make_shared<net::SpinorWavefunction>(sys_, sc, opts_.seed);
    wf_ = spinor_wf_;
    sample_wf_ = wf_;
    opt_wf_ = wf_;
    return;
  }

  net::FeatureLayerConfig feat;
  feat.kind = pbc ? net::FeatureLayerKind::kPbc : net::FeatureLayerKind::kStandard;
  feat.rescale_inputs = nc.rescale_inputs;
  feat.zora_features = nc.zora_features;
  net::EnvelopeConfig env;
  env.kind = envelope_kind(nc.envelope, pbc);

  const std::size_t states = static_cast<std::size_t>(std::max(cfg_.system.states, 0));
  std::shared_ptr<Wavefunction> base;
  if (ntype == "lapnet") {
    base = std::make_shared<net::LapNetWavefunction>(sys_, make_lapnet_config(nc, env), opts_.seed);
  } else if (nodusformer) {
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
    nf.mlp_hidden_dims.assign(nc.nodusformer.mlp_hidden_dims.begin(), nc.nodusformer.mlp_hidden_dims.end());
    if (nc.nodusformer.dense_steps) {
      const auto& steps = *nc.nodusformer.dense_steps;
      nf.dense_steps.emplace(steps.begin(), steps.end());
    }
    nf.use_layer_norm = nc.nodusformer.use_layer_norm;
    nf.lowrank_rank = static_cast<std::size_t>(nc.nodusformer.lowrank_rank);
    nf.use_neural_pair_jastrow = nc.nodusformer.use_neural_pair_jastrow;
    nf.pair_jastrow_ctx_dim = static_cast<std::size_t>(nc.nodusformer.pair_jastrow_ctx_dim);
    nf.pair_jastrow_hidden_dim = static_cast<std::size_t>(nc.nodusformer.pair_jastrow_hidden_dim);
    nf.pair_jastrow_scale = nc.nodusformer.pair_jastrow_scale;
    nf.pair_jastrow_r0 = nc.nodusformer.pair_jastrow_r0;
    nf.pair_jastrow_cutoff = nc.nodusformer.pair_jastrow_cutoff;
    nf.attn_mode = nc.nodusformer.attn_mode;
    nf.use_attn_out_proj = nc.nodusformer.use_attn_out_proj;
    nf.use_det_weights = nc.nodusformer.use_det_weights;
    nf.envelope_sigma_min = nc.nodusformer.envelope_sigma_min;
    nf.pair_rbf_profile = nc.nodusformer.pair_rbf_profile;
    nf.use_l0_residual = nc.nodusformer.use_l0_residual;
    nf.use_mb_jastrow = nc.nodusformer.use_mb_jastrow;
    nf.mb_jastrow_hidden_dim = static_cast<std::size_t>(nc.nodusformer.mb_jastrow_hidden_dim);
    nf.use_en_jastrow = nc.nodusformer.use_en_jastrow;
    nf.en_jastrow_init_cusp_frac = nc.nodusformer.en_jastrow_init_cusp_frac;
    nf.normalize_envelope_pi = nc.nodusformer.normalize_envelope_pi;
    nf.normalize_lowrank_heads = nc.nodusformer.normalize_lowrank_heads;
    nf.zora_envelope_init = nc.nodusformer.zora_envelope_init;
    nf.lowrank_v_kfac_kronecker = nc.nodusformer.lowrank_v_kfac_kronecker;
    base = std::make_shared<net::NodusFormerWavefunction>(sys_, nf, opts_.seed);
  } else if (fir_nodusformer) {
    net::FirNodusFormerConfig fnf;
    fnf.determinants = static_cast<std::size_t>(nc.determinants);
    fnf.states = states;
    fnf.bias_orbitals = nc.bias_orbitals;
    fnf.feature_layer = feat;
    fnf.envelope = env;
    fnf.jastrow = jkind;
    fnf.num_layers = static_cast<std::size_t>(nc.fir_nodusformer.num_layers);
    fnf.embed_dim = static_cast<std::size_t>(nc.fir_nodusformer.embed_dim);
    fnf.num_heads = static_cast<std::size_t>(nc.fir_nodusformer.num_heads);
    fnf.heads_dim = static_cast<std::size_t>(nc.fir_nodusformer.heads_dim);
    fnf.qk_dim = static_cast<std::size_t>(nc.fir_nodusformer.qk_dim);
    fnf.mlp_hidden_dims.assign(nc.fir_nodusformer.mlp_hidden_dims.begin(), nc.fir_nodusformer.mlp_hidden_dims.end());
    if (nc.fir_nodusformer.dense_steps) {
      const auto& steps = *nc.fir_nodusformer.dense_steps;
      fnf.dense_steps.emplace(steps.begin(), steps.end());
    }
    fnf.use_layer_norm = nc.fir_nodusformer.use_layer_norm;
    fnf.lowrank_rank = static_cast<std::size_t>(nc.fir_nodusformer.lowrank_rank);
    fnf.use_neural_pair_jastrow = nc.fir_nodusformer.use_neural_pair_jastrow;
    fnf.pair_jastrow_ctx_dim = static_cast<std::size_t>(nc.fir_nodusformer.pair_jastrow_ctx_dim);
    fnf.pair_jastrow_hidden_dim = static_cast<std::size_t>(nc.fir_nodusformer.pair_jastrow_hidden_dim);
    fnf.pair_jastrow_scale = nc.fir_nodusformer.pair_jastrow_scale;
    fnf.pair_jastrow_r0 = nc.fir_nodusformer.pair_jastrow_r0;
    fnf.ee_cutoff = nc.fir_nodusformer.ee_cutoff;
    fnf.en_cutoff = nc.fir_nodusformer.en_cutoff;
    fnf.envelope_cutoff = nc.fir_nodusformer.envelope_cutoff;
    fnf.jastrow_cutoff = nc.fir_nodusformer.jastrow_cutoff;
    fnf.max_ee_neighbors = static_cast<std::size_t>(nc.fir_nodusformer.max_ee_neighbors);
    fnf.max_en_neighbors = static_cast<std::size_t>(nc.fir_nodusformer.max_en_neighbors);
    fnf.use_register_jastrow = nc.fir_nodusformer.use_register_jastrow;
    fnf.num_registers = static_cast<std::size_t>(nc.fir_nodusformer.num_registers);
    fnf.register_dim = static_cast<std::size_t>(nc.fir_nodusformer.register_dim);
    fnf.register_mlp_dim = static_cast<std::size_t>(nc.fir_nodusformer.register_mlp_dim);
    base = std::make_shared<net::FirNodusFormerWavefunction>(sys_, fnf, opts_.seed);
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
    pc.mlp_hidden_dims.assign(nc.psiformer.mlp_hidden_dims.begin(), nc.psiformer.mlp_hidden_dims.end());
    pc.use_layer_norm = nc.psiformer.use_layer_norm;
    pc.norm_type = nc.psiformer.norm_type;
    pc.norm_position = nc.psiformer.norm_position;
    pc.final_norm = nc.psiformer.final_norm;
    pc.mlp_linear_out = nc.psiformer.mlp_linear_out;
    pc.residual_init_scale = nc.psiformer.residual_init_scale;
    pc.zora_envelope_init = use_zora;
    if (use_zora && pc.norm_type.empty()) {
      pc.norm_type = "rms";
      pc.norm_position = "pre";
      pc.final_norm = false;
      pc.mlp_linear_out = true;
      if (pc.residual_init_scale == 1.0) {
        pc.residual_init_scale = 1.0 / std::sqrt(2.0 * static_cast<double>(std::max<std::size_t>(pc.num_layers, 1)));
      }
    }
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
      fc.hidden_dims.emplace_back(static_cast<std::size_t>(hd.first), static_cast<std::size_t>(hd.second));
    }
    fc.use_last_layer = nc.ferminet.use_last_layer;
    fc.separate_spin_channels = nc.ferminet.separate_spin_channels;
    fc.schnet_electron_electron_convolutions.assign(nc.ferminet.schnet_electron_electron_convolutions.begin(),
                                                    nc.ferminet.schnet_electron_electron_convolutions.end());
    fc.nuclear_embedding_dim = static_cast<std::size_t>(nc.ferminet.nuclear_embedding_dim);
    fc.electron_nuclear_aux_dims.assign(nc.ferminet.electron_nuclear_aux_dims.begin(),
                                        nc.ferminet.electron_nuclear_aux_dims.end());
    base = std::make_shared<net::FermiNetWavefunction>(sys_, fc, opts_.seed);
  }

  inner_scalar_wf_ = base;
  if (use_zora && rc.nuclear_singularity) {
    base = std::make_shared<ham::NuclearSingularityWavefunction>(
        base, ham::NuclearSingularitySpec::build(sys_, rc.speed_of_light, rc.singularity_radius, 0));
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
          std::printf(
              "[trainer] WARNING: symmetry_projection transform breaks nuclear symmetry (check primary_axis/origin)\n");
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
  const bool use_pg_dual_symm = explicit_symm_cfg_.has_value() || is_point_group_symmetry_subconfig(os);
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
          if (!ok)
            break;
        }
        if (!ok) {
          std::printf(
              "[trainer] WARNING: optim.symmetry transform breaks nuclear symmetry (check primary_axis/origin)\n");
        }
      }
      symm_penalty_ = std::make_unique<net::SymmetryPenaltyEvaluator>(std::move(ops), os.origin, os.log_ratio_clip);
    }
  }

  if (cfg_.observables.symmetry.enabled) {
    const auto eff = resolve_symmetry_observable_config(cfg_);
    if (!is_point_group_symmetry_subconfig(eff)) {
      auto obs_ops = build_symmetry_ops(eff, /*default_weight=*/1.0);
      if (!obs_ops.empty()) {
        auto eval =
            std::make_unique<net::SymmetryObservableEvaluator>(std::move(obs_ops), eff.origin, eff.log_ratio_clip);
        if (eval->num_static_ops() > 0) {
          symm_obs_ = std::move(eval);
        }
      }
    }
  }

  core_hole_eval_.reset();
  if (cfg_.optim.core_hole.enabled) {
    const auto& ch = cfg_.optim.core_hole;
    const bool is_eval = (lower(cfg_.optim.optimizer) == "none");
    ham::CoreOrbitalSpec orb;
    if (core_hole_spec_.has_value()) {
      orb = *core_hole_spec_;
    } else {
      const std::string b = lower(ch.basis);
      if (b == "sto-3g" || b == "sto3g") {
        orb = ham::build_sto3g_core_orbital(sys_, static_cast<std::size_t>(ch.atom), ch.spin);
      } else {
        throw std::invalid_argument("Trainer: optim.core_hole.enabled=true with basis '" + ch.basis +
                                    "' requires supplying a CoreOrbitalSpec via set_core_hole_spec() "
                                    "(or use basis='sto-3g' for standalone C++ construction)");
      }
    }
    ham::CoreHoleOptions copts;
    copts.hole_spin = ch.spin;
    copts.num_electrons = ch.num_electrons;
    copts.estimator = ham::parse_core_hole_estimator(ch.estimator);
    copts.num_samples = ch.num_samples;
    copts.antithetic = ch.antithetic;
    copts.num_radial = ch.num_radial;
    copts.num_angular = ch.num_angular;
    copts.quadrature_scale = ch.quadrature_scale;
    copts.sample_electrons = (is_eval && ch.eval_deterministic_electrons) ? 0 : ch.sample_electrons;
    copts.ht_eps = ch.ht_eps;
    copts.proposal_power = ch.proposal_power;
    copts.proposal_components = ch.proposal_components;
    copts.proposal_broad_weight = ch.proposal_broad_weight;
    copts.log_ratio_clip = ch.log_ratio_clip;

    const int eff_ramp = is_eval ? 0 : ch.ramp_steps;
    core_hole_schedule_ = ham::LambdaSchedule(ch.lam, eff_ramp, ch.lam_init);
    core_hole_eval_ = std::make_unique<ham::CoreHoleProjector>(sys_, std::move(orb), copts);
  }
}

void Trainer::build_sampler() {
  const auto& mc = cfg_.mcmc;
  legacy_width_ = mc.move_width;
  sampler_state_ = vmc::init_sampler_state(cfg_.batch_size, mc.move_width);
  if (lower(mc.kernel) == "legacy")
    return;

  vmc::SamplerConfig sc;
  sc.kernel = sampler_kernel(mc.kernel);
  sc.steps = mc.steps;
  sc.blocks = mc.blocks;
  sc.scale.use_nuclear_scale = (lower(mc.scale_mode) != "none") && !sys_.atoms.empty();
  const std::string sm = lower(mc.scale_mode);
  sc.scale.scale_mode = (sm == "min")        ? vmc::ScaleMode::kMin
                        : (sm == "harmonic") ? vmc::ScaleMode::kHarmonic
                                             : vmc::ScaleMode::kSoftmin;
  sc.unr_use_barker = (lower(mc.drift_damping) == "barker");
  sc.unr_max_global_drift_norm = mc.max_drift_norm;
  sc.unr_momentum_persistence = mc.momentum_persistence;
  sc.unr_metric_drift = mc.metric_drift;
  if (mc.single_electron_steps > 0)
    sc.single_electron_sweeps = mc.single_electron_steps;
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
  sampler_state_ =
      vmc::init_sampler_state(cfg_.batch_size, mc.move_width, 0.0, sampler_->effective_target_pmove(),
                              sample_wf_->system().coord_dim(), sampler_->effective_momentum_persistence() > 0.0);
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

  optb_->opt = opt::make_optimizer(oc, blocks, P, theta_.data());
  optb_->adam = dynamic_cast<opt::AdamOptimizer*>(optb_->opt.get());
  optb_->lamb = dynamic_cast<opt::LambOptimizer*>(optb_->opt.get());
  optb_->kfac = dynamic_cast<opt::KfacOptimizer*>(optb_->opt.get());
  optb_->spring = dynamic_cast<opt::SpringOptimizer*>(optb_->opt.get());
  optb_->kspring = dynamic_cast<opt::KSpringOptimizer*>(optb_->opt.get());
  optb_->ekspring = dynamic_cast<opt::EkSpringOptimizer*>(optb_->opt.get());

  if (spinor_wf_) {
    if (optb_->kspring || optb_->ekspring) {
      throw std::invalid_argument(
          "2-component spinor wavefunctions do not support K-SPRING / EK-SPRING / RES optimizers; "
          "use 'kfac', 'spring', 'adam', 'lamb', or 'none'");
    }
    if (optb_->spring) {
      const bool cmplx = wf_->is_complex();
      const bool fits_dense = static_cast<double>(cfg_.batch_size) * static_cast<double>(P) * (cmplx ? 16.0 : 8.0) <=
                              static_cast<double>(oc.spring.gram.streaming_max_bytes);
      const bool ok_fused =
          (cfg_.system.states == 0 && oc.spring.rnc.order <= 1 && fits_dense &&
           oc.spring.gram.mode != opt::GramMode::Streaming && oc.spring.gram.mode != opt::GramMode::Nystrom);
      if (!ok_fused) {
        throw std::invalid_argument(
            "2-component spinor SPRING requires single-state, rnc.order <= 1, and dense/sharded Gram mode");
      }
    }
  }

  const bool spring_family = optb_->spring || optb_->kspring || optb_->ekspring;
  const bool has_symm_obj = explicit_symm_cfg_.has_value() || is_point_group_symmetry_subconfig(oc.symmetry);
  const bool special_objective =
      oc.objective != "vmc" || oc.basis_anchor.enabled || oc.maxmin_anchor.enabled || has_symm_obj;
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

  if (!oc.basis_anchor.enabled && !oc.maxmin_anchor.enabled && !symm_cfg.has_value())
    return;
  if (cfg_.system.states > 0) {
    throw std::invalid_argument(
        "basis_anchor / maxmin_anchor / optim.symmetry operate on a single target state (system.states = 0)");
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

  const std::size_t n_cache = static_cast<std::size_t>(oc.basis_anchor.enabled ? oc.basis_anchor.anchor_batch_size
                                                                               : oc.maxmin_anchor.anchor_batch_size);
  std::vector<vmc::AnchorCache> caches;
  if (oc.basis_anchor.enabled || oc.maxmin_anchor.enabled) {
    for (std::size_t j = 0; j < refs.size(); ++j) {
      caches.push_back(vmc::sample_wavefunction_anchor_cache(*refs[j], std::max<std::size_t>(n_cache, 64),
                                                             opts_.seed + 1000 + j, 128, 300, 10, 0.35,
                                                             "reference_" + std::to_string(j), pool_));
    }
  }

  if (oc.basis_anchor.enabled || symm_cfg.has_value()) {
    std::vector<vmc::AnchorSpec> anchors;
    if (oc.basis_anchor.enabled) {
      for (std::size_t j = 0; j < refs.size(); ++j) {
        vmc::AnchorSpec a;
        a.name = "anchor_" + std::to_string(j);
        a.penalty_lambda = (j < oc.basis_anchor.penalty_weights.size()) ? oc.basis_anchor.penalty_weights[j] : 10.0;
        a.phi_wf = refs[j].get();
        a.cache = caches[j];
        anchors.push_back(std::move(a));
      }
    }
    vmc::BasisAnchoredLossConfig bc;
    bc.anchor_batch_size = caches.empty() ? 256 : std::min<std::size_t>(256, caches[0].signs.size());
    bc.clip_local_energy = oc.clip_local_energy;
    bc.clip_overlap = oc.basis_anchor.clip_overlap;
    bc.clip_from_median = oc.clip_median;
    bc.center_at_clipped_energy = oc.center_at_clip;
    bc.symmetry_config = std::move(symm_cfg);
    anchor_loss_ = std::make_unique<vmc::BasisAnchorEvaluator>(make_real_local_energy_fn(), std::move(anchors), bc);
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
    maxmin_loss_ = std::make_unique<vmc::MaxMinLossEvaluator>(make_real_local_energy_fn(), std::move(sub), lambdas, mc);
    vmc::MaxMinScheduleConfig sc;
    sc.total_iterations = static_cast<int>(std::min<std::int64_t>(oc.iterations, 1 << 30));
    sc.u_lr = oc.maxmin_anchor.stiefel_lr;
    sc.u_update_every = std::max(1, oc.maxmin_anchor.stiefel_steps);
    sc.u_warmup_steps = std::min(sc.u_warmup_steps, sc.total_iterations / 4);
    sc.u_freeze_last_steps = std::min(sc.u_freeze_last_steps, sc.total_iterations / 4);
    sc.retraction = (lower(oc.maxmin_anchor.retraction) == "polar") ? vmc::StiefelRetraction::kPolar
                                                                    : vmc::StiefelRetraction::kCayley;
    maxmin_opt_ = std::make_unique<vmc::MaxMinAnchorOptimizer>(P, k, lambdas, sc);
  }
}

void Trainer::init_walkers() {
  const std::size_t B = cfg_.batch_size;
  const std::size_t D = sys_.coord_dim();
  const std::size_t ne = sys_.num_electrons();
  const std::size_t S = (cfg_.system.states > 0) ? num_states_ : 1;
  walkers_.resize({B, S * D}, false);
  core::PCG64 rng = core::PCG64::for_walker(opts_.seed, 0xC0FFEE, 0);
  for (std::size_t s = 0; s < S; ++s) {
    core::Tensor<double> w = opt::init_electrons(sys_, B, cfg_.mcmc.init_width, rng);
    for (std::size_t b = 0; b < B; ++b) {
      std::memcpy(walkers_.data() + b * S * D + s * D, w.data() + b * D, D * sizeof(double));
    }
  }
  walker_spins_.resize({B, ne}, false);
  if (spinor_wf_ && spinor_wf_->is_continuous_spin()) {
    constexpr double kTwoPi = 6.283185307179586476925286766559;
    for (std::size_t i = 0; i < B * ne; ++i) {
      walker_spins_.data()[i] = kTwoPi * rng.uniform_01();
    }
  } else {
    const std::vector<double> can = sys_.canonical_spins();
    for (std::size_t b = 0; b < B; ++b) {
      for (std::size_t i = 0; i < ne; ++i) {
        walker_spins_(b, i) = can[i % can.size()];
      }
    }
  }
  el_re_.assign(B, 0.0);
  el_im_.assign(B, 0.0);
  el_eff_re_.assign(B, 0.0);
  el_eff_im_.assign(B, 0.0);
  symm_pen_re_.assign(B, 0.0);
  s2_vals_.assign(B, 0.0);
  core_hole_n_re_.assign(B, 0.0);
  core_hole_n_im_.assign(B, 0.0);
  core_hole_excl_.assign(B, 0.0);
  s2_vals_valid_ = false;
  grad_r_re_cache_.assign(B * D, 0.0);
  grad_r_im_cache_.assign(B * D, 0.0);
}

void Trainer::initialize() {
  if (initialized_)
    return;
  cfg_.validate();
  {
    const std::string opt_l = lower(cfg_.optim.optimizer);
    if (cfg_.optim.lifecycle.enabled || opt_l == "lifecycle_ekspring") {
      throw std::invalid_argument("optim.lifecycle / lifecycle_ekspring requires the CUDA backend (GpuTrainer)");
    }
    if (opt_l == "adam_ekspring") {
      throw std::invalid_argument("optim.optimizer='adam_ekspring' requires the CUDA backend (GpuTrainer)");
    }
    if (cfg_.optim.second_order.any_enabled()) {
      throw std::invalid_argument("optim.second_order.{cs_tr,slm} requires the CUDA backend (GpuTrainer)");
    }
    if (cfg_.optim.robust.any_enabled()) {
      throw std::invalid_argument("optim.robust.* requires the CUDA backend (GpuTrainer)");
    }
    if (cfg_.optim.round2.any_enabled()) {
      throw std::invalid_argument("optim.round2.* requires the CUDA backend (GpuTrainer)");
    }
    if (cfg_.optim.landscape.any_active()) {
      throw std::invalid_argument("optim.landscape.* requires the CUDA backend (GpuTrainer)");
    }
  }
  build_system_and_hamiltonian();
  build_wavefunction();
  build_symmetry();

#ifdef FERMINET_TRAIN_HAS_HF
  const bool is_so_ecp = (lower(cfg_.system.relativistic.hamiltonian) == "so_ecp");
  const std::string pre_method_lc = lower(cfg_.pretrain.method);
  if ((pre_method_lc == "hf" || pre_method_lc == "cisd") && !sys_.pbc.enabled && cfg_.system.ecp.empty() &&
      !cfg_.system.gen_ecp.enabled && !cfg_.system.pseudo_hamiltonian.enabled && !is_so_ecp &&
      custom_ecp_specs_.empty() && pp_per_element_.empty()) {
    if (spinor_wf_ && !has_ghf_spec_) {
      try {
        const ham::AOBasis basis = ham::AOBasis::sto3g(sys_);
        ham::HartreeFockResult hf = ham::run_hartree_fock(sys_, basis);
        if (hf.converged) {
          const std::size_t nao = basis.num_ao();
          const std::size_t na = sys_.n_alpha();
          const std::size_t nb = sys_.n_beta();
          const std::size_t ne = na + nb;
          ham::SpinorGhfSpec gspec;
          gspec.system = sys_;
          gspec.basis = basis;
          gspec.mo_coeff_re.resize({2 * nao, ne}, true);
          gspec.mo_coeff_im.resize({2 * nao, ne}, true);
          for (std::size_t ao = 0; ao < nao; ++ao) {
            for (std::size_t c = 0; c < na; ++c) {
              gspec.mo_coeff_re(ao, c) = hf.spec.mo_coeff_alpha(ao, c);
            }
            const auto& cb = hf.spec.restricted ? hf.spec.mo_coeff_alpha : hf.spec.mo_coeff_beta;
            for (std::size_t c = 0; c < nb; ++c) {
              gspec.mo_coeff_re(nao + ao, na + c) = cb(ao, c);
            }
          }
          ghf_spec_ = std::move(gspec);
          has_ghf_spec_ = true;
          if (opts_.verbose)
            std::printf("[trainer] Spinor GHF (STO-3G) E = %.8f Ha\n", hf.energy);
        }
      } catch (const std::exception& e) {
        if (opts_.verbose)
          std::printf("[trainer] Spinor STO-3G unavailable: %s\n", e.what());
      }
    } else if (!spinor_wf_ && !scf_wf_) {
      try {
        const ham::AOBasis basis = ham::AOBasis::sto3g(sys_);
        const std::string pre_m = lower(cfg_.pretrain.method);
        if (cfg_.system.states >= 2 && (pre_m == "cisd" || basis.num_ao() <= 24)) {
          ham::CisdResult cisd = ham::run_cisd(sys_, basis, num_states_);
          if (cisd.converged) {
            scf_wf_ = std::make_shared<ham::ScfWavefunction>(std::move(cisd.spec));
            if (opts_.verbose) {
              std::printf("[trainer] CISD (STO-3G, S=%zu, K=%zu) E =", scf_wf_->num_states(), scf_wf_->num_dets());
              for (double es : cisd.state_energies)
                std::printf(" %.6f", es);
              std::printf(" Ha\n");
            }
          }
        } else {
          ham::HartreeFockResult hf = ham::run_hartree_fock(sys_, basis);
          if (hf.converged) {
            ham::ScfSpec sp = (cfg_.system.states >= 2)
                                  ? ham::prepare_multistate_scf_spec(std::move(hf.spec), num_states_,
                                                                     hf.mo_energy_alpha, hf.mo_energy_beta, opts_.seed)
                                  : std::move(hf.spec);
            scf_wf_ = std::make_shared<ham::ScfWavefunction>(std::move(sp));
            if (opts_.verbose)
              std::printf("[trainer] Hartree-Fock (STO-3G) E = %.8f Ha\n", hf.energy);
          }
        }
      } catch (const std::exception& e) {
        if (opts_.verbose)
          std::printf("[trainer] Hartree-Fock/CISD unavailable: %s\n", e.what());
      }
    }
  }
#endif
  if (scf_wf_ && !spinor_wf_ && cfg_.system.states >= 2) {
    ham::ScfSpec sp = scf_wf_->spec();
    const std::string pre_m = lower(cfg_.pretrain.method);
    if (sp.num_dets < num_states_) {
      bool upgraded_cisd = false;
#ifdef FERMINET_TRAIN_HAS_HF
      if (pre_m == "cisd" && !sys_.pbc.enabled && sp.basis.num_ao() > 0 && sp.basis.num_ao() <= 24 &&
          cfg_.system.ecp.empty() && !cfg_.system.gen_ecp.enabled && !cfg_.system.pseudo_hamiltonian.enabled &&
          custom_ecp_specs_.empty() && pp_per_element_.empty()) {
        try {
          ham::CisdResult cisd = ham::run_cisd(sys_, sp.basis, num_states_);
          if (cisd.converged && cisd.spec.num_dets >= num_states_) {
            sp = std::move(cisd.spec);
            upgraded_cisd = true;
          }
        } catch (const std::exception&) {
        }
      }
#endif
      if (!upgraded_cisd) {
        sp = ham::prepare_multistate_scf_spec(std::move(sp), num_states_, {}, {}, opts_.seed);
      }
      scf_wf_ = std::make_shared<ham::ScfWavefunction>(std::move(sp));
    } else if (sp.num_states < num_states_) {
      sp = ham::prepare_multistate_scf_spec(std::move(sp), num_states_, {}, {}, opts_.seed);
      scf_wf_ = std::make_shared<ham::ScfWavefunction>(std::move(sp));
    }
  }

  build_sampler();
  build_optimizer();
  build_anchor_objectives();
  init_walkers();

  if (opts_.write_outputs) {
    save_dir_ = opt::ensure_save_directory(cfg_.log.save_path);
    const std::string ckpt = opt::resolve_restore_checkpoint(save_dir_, cfg_.log.restore_path);
    if (!ckpt.empty())
      restore_checkpoint(ckpt);
    opt::TrainStatsSchema schema;
    schema.is_complex = wf_->is_complex();
    schema.modern_sampler = (!spinor_wf_) && (cfg_.mcmc.kernel != "legacy");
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
    schema.has_spin_pmove = static_cast<bool>(spinor_wf_);
    schema.has_ema_energy = (cfg_.optim.ema_decay > 0.0);
    schema.has_zora_scaled = cfg_.observables.zora_scaled;
    schema.has_spin_orbit = cfg_.observables.spin_orbit;
    schema.has_bp_so_2e = cfg_.observables.bp_so_2e;
    schema.has_breit_pauli = cfg_.observables.breit_pauli;
    schema.has_core_hole = (core_hole_eval_ != nullptr);
    csv_ = std::make_unique<opt::CsvStatsWriter>(save_dir_ + "/train_stats.csv", schema, t_ > 0);
    ckpt_ = std::make_unique<opt::PeriodicCheckpointer>(save_dir_, cfg_.log.save_frequency);
  } else if (!cfg_.log.restore_path.empty()) {
    const std::string ckpt = opt::resolve_restore_checkpoint("", cfg_.log.restore_path);
    if (!ckpt.empty())
      restore_checkpoint(ckpt);
  }
  initialized_ = true;

  if (opts_.verbose) {
    std::printf("[trainer] %s%s | N_e=(%d,%d) atoms=%zu states=%zu | params=%zu | B=%zu | opt=%s | ham=%s\n",
                cfg_.network.network_type.c_str(), spinor_wf_ ? "(spinor)" : "", sys_.nspins[0], sys_.nspins[1],
                sys_.num_atoms(), num_states_, wf_->num_params(), cfg_.batch_size, cfg_.optim.optimizer.c_str(),
                cfg_.system.relativistic.hamiltonian.c_str());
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
  return [h, base, spen, w_s2, multi, S](core::ConstMatrixView R, core::PCG64& rng, core::Arena& arena, double& e_re,
                                         double& e_im, core::MatrixView<double> mat_re,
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
    if (!mat_re.empty())
      std::copy(res.E_re.data(), res.E_re.data() + mat_re.size(), mat_re.data());
    if (!mat_im.empty() && !res.E_im.empty()) {
      std::copy(res.E_im.data(), res.E_im.data() + mat_im.size(), mat_im.data());
    }
    if (spen != nullptr) {
      core::ArenaScope scope(arena);
      auto pre = core::make_arena_matrix<double>(arena, S, S, true);
      auto pim = base->is_complex() ? core::make_arena_matrix<double>(arena, S, S, true) : core::MatrixView<double>{};
      spen->eval_multi_state(*base, R, pre, pim, arena, &rng);
      for (std::size_t i = 0; i < S; ++i) {
        e_re += pre(i, i);
        if (!pim.empty())
          e_im += pim(i, i);
      }
      if (!mat_re.empty()) {
        for (std::size_t idx = 0; idx < S * S; ++idx)
          mat_re.data()[idx] += pre.data()[idx];
      }
      if (!mat_im.empty() && !pim.empty()) {
        for (std::size_t idx = 0; idx < S * S; ++idx)
          mat_im.data()[idx] += pim.data()[idx];
      }
    }
    if (w_s2 != 0.0) {
      core::Tensor<double> s2m;
      ham::eval_s2_matrix(*base, R, arena, s2m);
      for (std::size_t i = 0; i < S; ++i)
        e_re += w_s2 * s2m(i, i);
      if (!mat_re.empty()) {
        for (std::size_t idx = 0; idx < S * S; ++idx)
          mat_re.data()[idx] += w_s2 * s2m.data()[idx];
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
    if (spen != nullptr)
      e += spen->eval_single_state(*base, R, arena, &rng).real();
    if (w_s2 != 0.0)
      e += w_s2 * ham::eval_s2_local(*base, R, arena);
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
  const std::string pre_m_lc = lower(cfg_.pretrain.method);
  if ((pre_m_lc != "hf" && pre_m_lc != "cisd") || iters <= 0 || t_ > 0)
    return hist;

  // Two-component Spinor 2c-GHF orbital-MSE pretraining (`spinor.py::make_ghf_pretrain_step`):
  if (spinor_wf_) {
    if (!has_ghf_spec_) {
      if (opts_.verbose)
        std::printf("[trainer] spinor pretrain skipped: no GHF reference (set_spinor_ghf_spec)\n");
      return hist;
    }
    const auto t0 = Clock::now();
    const std::size_t B = walkers_.dim(0);
    const std::size_t ne = sys_.num_electrons();
    const std::size_t P = spinor_wf_->num_params();
    const int nthr = (opts_.num_threads > 0) ? opts_.num_threads : core::max_threads();

    opt::AdamConfig acfg;
    acfg.lr = {3.0e-4, 0.0, 1.0};
    opt::AdamOptimizer pre_adam(acfg);
    pre_adam.init(P);
    spinor_wf_->get_params(theta_.data());

    net::SpinorMcmcConfig mcfg;
    mcfg.steps = 1;
    mcfg.move_width = 0.02;
    mcfg.scale_by_nuclear_distance = cfg_.mcmc.scale_by_nuclear_distance;
    mcfg.spin_sampling = true;
    mcfg.spin_flips = 1;
    mcfg.marginalize_spins = false;

    std::vector<std::vector<double>> tl_g(static_cast<std::size_t>(nthr), std::vector<double>(P, 0.0));
    std::vector<double> w_losses(B, 0.0);
    const int every = std::max(1, iters / 10);

    for (int s = 0; s < iters; ++s) {
      for (auto& g : tl_g)
        std::fill(g.begin(), g.end(), 0.0);
      core::parallel_for_walkers(
          B, opts_.seed + 77ULL, static_cast<std::uint64_t>(s),
          [&](std::size_t w, core::Arena& arena, core::PCG64&) {
            core::ArenaScope scope(arena);
            const core::ConstMatrixView R(walkers_.matrix_view().row_ptr(w), ne, 3);
            const double* sp = walker_spins_.matrix_view().row_ptr(w);
            double* tgt_re = arena.alloc<double>(ne * ne);
            double* tgt_im = arena.alloc<double>(ne * ne);
            ham::eval_spinor_ghf_slater_matrix(ghf_spec_, R, sp, spinor_wf_->is_continuous_spin(), tgt_re, tgt_im,
                                               nullptr, arena);
            double* g_loc = tl_g[static_cast<std::size_t>(core::thread_id()) % tl_g.size()].data();
            w_losses[w] = spinor_wf_->eval_ghf_orbitals_mse_vjp(R, sp, tgt_re, tgt_im, g_loc, arena);
          },
          pool_, opts_.num_threads);

      double mean_loss = 0.0;
      for (double l : w_losses)
        mean_loss += l;
      mean_loss /= static_cast<double>(B);

      std::fill(grad_.begin(), grad_.end(), 0.0);
      const double inv_b = 1.0 / static_cast<double>(B);
      for (const auto& g : tl_g) {
        core::linalg::axpy(P, inv_b, g.data(), grad_.data());
      }
      pre_adam.step(theta_.data(), grad_.data(), P, mean_loss, 0.0);
      spinor_wf_->set_params(theta_.data());

      const auto mst =
          net::run_spinor_mcmc_batch(*spinor_wf_, walkers_.matrix_view(), walker_spins_.matrix_view(), mcfg,
                                     opts_.seed + 88ULL, static_cast<std::uint64_t>(s), pool_, opts_.num_threads);
      hist.losses.push_back(mean_loss);
      hist.pmoves.push_back(mst.pmove);
      if (opts_.verbose && (s % every == 0 || s == iters - 1)) {
        std::printf("[pretrain] iter %5d | spinor GHF MSE = %.6e | pmove = %.3f\n", s, mean_loss, mst.pmove);
      }
    }
    if (optb_ && optb_->spring)
      optb_->spring->init(P, theta_.data());
    if (opts_.verbose) {
      std::printf("[trainer] spinor pretrain (%d iters) done in %.1f s\n", iters, ms_since(t0) / 1e3);
    }
    return hist;
  }

  if (!scf_wf_) {
    if (opts_.verbose)
      std::printf("[trainer] pretrain skipped: no SCF/CISD reference (set_scf_spec)\n");
    return hist;
  }
  const std::size_t S_pre = (cfg_.system.states > 0) ? num_states_ : 1;
  if (cfg_.system.states >= 2 && scf_wf_->num_dets() < S_pre) {
    if (opts_.verbose) {
      std::printf(
          "[trainer] multi-state pretrain skipped: SCF/CISD reference has only %zu "
          "determinant(s) for states=%zu (provide a larger PySCF basis/CISD via set_scf)\n",
          scf_wf_->num_dets(), S_pre);
    }
    return hist;
  }
  const auto t0 = Clock::now();

  // Preferred path (`pretrain.py`): exact orbital-MSE matching with the analytic network-orbital VJP
  // (unwrapping `NuclearSingularityWavefunction` when scalar ZORA is active, provided `wf_` is not wrapped in
  // `SymmetryProjectedWavefunction`).
  const bool has_symm_proj = dynamic_cast<const net::SymmetryProjectedWavefunction*>(wf_.get()) != nullptr;
  Wavefunction* inner_wf = (!has_symm_proj && inner_scalar_wf_) ? inner_scalar_wf_.get() : wf_.get();
  const bool orbital_vjp =
      !inner_wf->is_complex() && (dynamic_cast<const net::FermiNetWavefunction*>(inner_wf) != nullptr ||
                                  dynamic_cast<const net::PsiformerWavefunction*>(inner_wf) != nullptr ||
                                  dynamic_cast<const net::NodusFormerWavefunction*>(inner_wf) != nullptr ||
                                  dynamic_cast<const net::FirNodusFormerWavefunction*>(inner_wf) != nullptr);
  if (orbital_vjp) {
    const std::size_t na = sys_.n_alpha(), nb = sys_.n_beta();
    const std::string nt_lc = lower(cfg_.network.network_type);
    const bool full_det = nt_lc == "psiformer" || nt_lc == "nodusformer" || nt_lc == "fast_psiformer_lowrank" ||
                          nt_lc == "fir_nodusformer" || nt_lc == "fire_nodusformer" || cfg_.network.full_det;
    const std::size_t ndet = static_cast<std::size_t>(cfg_.network.determinants);
    const ham::ScfWavefunction* scf = scf_wf_.get();
    const std::size_t kdet = scf->num_dets();
    const ham::MultiStatePretrainPlan plan =
        ham::build_multistate_pretrain_plan(scf->spec(), S_pre, ndet, /*allow_multidet_per_state=*/true);

    vmc::OrbitalTargetFn target = [scf, na, nb, kdet, plan](core::ConstMatrixView R, vmc::ScfTargetOrbitals& out,
                                                            core::Arena& arena) {
      core::ArenaScope scope(arena);
      std::vector<core::MatrixView<double>> va(kdet), vb(kdet);
      for (std::size_t k = 0; k < kdet; ++k) {
        if (na)
          va[k] = core::make_arena_matrix<double>(arena, na, na);
        if (nb)
          vb[k] = core::make_arena_matrix<double>(arena, nb, nb);
      }
      scf->eval_slater_matrices(R, na ? va.data() : nullptr, nb ? vb.data() : nullptr, arena);
      const std::size_t S = plan.num_states;
      const std::size_t ks = plan.kdet_per_state;
      if (na) {
        if (plan.multi_det_per_state) {
          out.alpha.resize({S, ks, na, na}, false);
        } else {
          out.alpha.resize({S, na, na}, false);
        }
        for (std::size_t s = 0; s < S; ++s) {
          for (std::size_t m = 0; m < ks; ++m) {
            const std::size_t slot = s * ks + m;
            const std::size_t dk = std::min(plan.det_indices[slot], kdet - 1);
            const double sc = plan.orb_scales[slot];
            const double c0s = plan.col0_signs[slot];
            for (std::size_t i = 0; i < na; ++i) {
              for (std::size_t j = 0; j < na; ++j) {
                const double val = va[dk](i, j) * sc * ((j == 0) ? c0s : 1.0);
                if (plan.multi_det_per_state)
                  out.alpha(s, m, i, j) = val;
                else
                  out.alpha(s, i, j) = val;
              }
            }
          }
        }
      }
      if (nb) {
        if (plan.multi_det_per_state) {
          out.beta.resize({S, ks, nb, nb}, false);
        } else {
          out.beta.resize({S, nb, nb}, false);
        }
        for (std::size_t s = 0; s < S; ++s) {
          for (std::size_t m = 0; m < ks; ++m) {
            const std::size_t slot = s * ks + m;
            const std::size_t dk = std::min(plan.det_indices[slot], kdet - 1);
            const double sc = plan.orb_scales[slot];
            const double c0s = (na == 0) ? plan.col0_signs[slot] : 1.0;
            for (std::size_t i = 0; i < nb; ++i) {
              for (std::size_t j = 0; j < nb; ++j) {
                const double val = vb[dk](i, j) * sc * ((j == 0) ? c0s : 1.0);
                if (plan.multi_det_per_state)
                  out.beta(s, m, i, j) = val;
                else
                  out.beta(s, i, j) = val;
              }
            }
          }
        }
      }
    };

    auto to_netorbs = [=](const std::vector<core::Tensor<double>>& o, vmc::NetworkOrbitals& dst) {
      dst.allocate(S_pre, ndet, na, nb, full_det, false, false);
      if (full_det) {
        std::memcpy(dst.full_re.data(), o[0].data(), o[0].size() * sizeof(double));
        return;
      }
      std::size_t c = 0;
      if (na) {
        std::memcpy(dst.alpha_re.data(), o[c].data(), o[c].size() * sizeof(double));
        ++c;
      }
      if (nb)
        std::memcpy(dst.beta_re.data(), o[c].data(), o[c].size() * sizeof(double));
    };
    auto from_netorbs = [=](const vmc::NetworkOrbitals& src, std::vector<core::Tensor<double>>& cot) {
      if (full_det) {
        std::memcpy(cot[0].data(), src.full_re.data(), cot[0].size() * sizeof(double));
        return;
      }
      std::size_t c = 0;
      if (na) {
        std::memcpy(cot[c].data(), src.alpha_re.data(), cot[c].size() * sizeof(double));
        ++c;
      }
      if (nb)
        std::memcpy(cot[c].data(), src.beta_re.data(), cot[c].size() * sizeof(double));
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
          c.allocate(S_pre, ndet, na, nb, full_det, false, true);
          mk(fwd, c);
          from_netorbs(c, cot);
        };
      }
      const Wavefunction* uw = &wf;
      if (const auto* nw = dynamic_cast<const ham::NuclearSingularityWavefunction*>(uw)) {
        uw = &nw->base();
      }
      if (const auto* f = dynamic_cast<const net::FermiNetWavefunction*>(uw)) {
        f->eval_orbitals_vjp(R, orbs, net_mk, dtheta_acc, arena);
      } else if (const auto* nf = dynamic_cast<const net::NodusFormerWavefunction*>(uw)) {
        nf->eval_orbitals_vjp(R, orbs, net_mk, dtheta_acc, arena);
      } else if (const auto* fnf = dynamic_cast<const net::FirNodusFormerWavefunction*>(uw)) {
        fnf->eval_orbitals_vjp(R, orbs, net_mk, dtheta_acc, arena);
      } else {
        dynamic_cast<const net::PsiformerWavefunction&>(*uw).eval_orbitals_vjp(R, orbs, net_mk, dtheta_acc, arena);
      }
      if (!net_mk)
        to_netorbs(orbs, fwd);
    };

    vmc::ScfLogPsiFn custom_scf_lp{};
    std::unique_ptr<vmc::EnsembleWavefunction> scf_ens;
    if (cfg_.system.states >= 2 && scf->num_states() == S_pre) {
      scf_ens = std::make_unique<vmc::EnsembleWavefunction>(*scf);
      const vmc::EnsembleWavefunction* scf_ens_ptr = scf_ens.get();
      custom_scf_lp = [scf_ens_ptr](core::ConstMatrixView X, core::Arena& arena) -> double {
        const PsiVal pv = scf_ens_ptr->eval_log_psi(X, arena);
        return (!pv.is_complex && pv.sign_or_phase == 0.0) ? -std::numeric_limits<double>::infinity() : pv.log_abs;
      };
    }

    vmc::PretrainConfig pc;
    pc.iterations = iters;
    pc.learning_rate = (cfg_.pretrain.lr > 0.0) ? cfg_.pretrain.lr : 3.0e-4;
    pc.scf_fraction = cfg_.pretrain.scf_fraction;
    pc.full_det = full_det;
    pc.states = cfg_.system.states;
    vmc::Pretrainer pre(target, vjp, pc, std::move(custom_scf_lp));
    const int every = std::max(1, iters / 10);
    hist = pre.run(
        *wf_, walkers_.matrix_view(), opts_.seed + 77,
        [&](int s, double loss, double pmove) {
          if (opts_.verbose && (s % every == 0 || s == iters - 1)) {
            std::printf("[pretrain] iter %5d | orbital MSE = %.6e | pmove = %.3f\n", s, loss, pmove);
          }
        },
        pool_);
    wf_->get_params(theta_.data());
    if (optb_ && optb_->spring)
      optb_->spring->init(wf_->num_params(), theta_.data());
    if (opts_.verbose) {
      std::printf("[trainer] pretrain (S=%zu%s orbital MSE, %d iters) done in %.1f s\n", S_pre,
                  plan.multi_det_per_state ? ", CISD-multidet" : "", iters, ms_since(t0) / 1e3);
    }
    return hist;
  }

  // Fallback: fidelity-based alignment (sign + amplitude) of the network onto |Psi_SCF|^2 samples.
  const vmc::AnchorCache cache =
      vmc::sample_wavefunction_anchor_cache(*scf_wf_, std::max<std::size_t>(4 * cfg_.batch_size, 1024), opts_.seed + 77,
                                            128, 300, 5, 0.35, "scf_pretrain", pool_);
  const double fid = vmc::pretrain_to_reference_wf(*wf_, cache, opts_.seed + 78, iters,
                                                   std::min<std::size_t>(cfg_.batch_size, 512), 3.0e-3, pool_);
  wf_->get_params(theta_.data());
  hist.losses.push_back(1.0 - fid);
  // Re-seed walkers from the SCF distribution so burn-in starts near equilibrium.
  const std::size_t D = sys_.coord_dim();
  const std::size_t n_cache = cache.signs.size();
  for (std::size_t b = 0; b < cfg_.batch_size; ++b) {
    std::memcpy(walkers_.data() + b * D, cache.positions.data() + (b % n_cache) * D, D * sizeof(double));
  }
  if (opts_.verbose) {
    std::printf("[trainer] pretrain: %d iters, SCF fidelity = %.5f (%.1f s)\n", iters, fid, ms_since(t0) / 1e3);
  }
  return hist;
}

double Trainer::run_mcmc(std::uint64_t step_idx, double* smc_weights, double* spin_pmove_out) {
  core::MatrixView<double> W = walkers_.matrix_view();
  if (spin_pmove_out != nullptr)
    *spin_pmove_out = 0.0;
  if (spinor_wf_) {
    const auto& rc = cfg_.system.relativistic;
    const std::string rh = lower(rc.hamiltonian);
    const bool use_spin_samp = (rh == "zora_so" || rh == "so_ecp" || rc.spin_orbit || cfg_.mcmc.spin_sampling ||
                                spinor_wf_->is_continuous_spin());
    net::SpinorMcmcConfig scfg;
    scfg.steps = cfg_.mcmc.steps;
    scfg.move_width = legacy_width_;
    scfg.scale_by_nuclear_distance = cfg_.mcmc.scale_by_nuclear_distance;
    scfg.spin_sampling = use_spin_samp;
    scfg.spin_flips = cfg_.mcmc.spin_flips;
    scfg.marginalize_spins = use_spin_samp && (rc.marginal_spin_max_electrons > 0);
    scfg.marginal_spin_max_electrons = rc.marginal_spin_max_electrons;
    const auto st = net::run_spinor_mcmc_batch(*spinor_wf_, W, walker_spins_.matrix_view(), scfg, opts_.seed, step_idx,
                                               pool_, opts_.num_threads);
    vmc::update_mcmc_width(static_cast<int>(step_idx), legacy_width_, cfg_.mcmc.adapt_frequency, st.pmove,
                           legacy_pmoves_);
    sampler_state_.width = legacy_width_;
    if (spin_pmove_out != nullptr)
      *spin_pmove_out = st.spin_pmove;
    return st.pmove;
  }
  if (cfg_.mcmc.kernel == "legacy") {
    vmc::LegacyMcmcConfig lc;
    lc.steps = cfg_.mcmc.steps;
    lc.blocks = cfg_.mcmc.blocks;
    lc.scale_by_nuclear_distance = cfg_.mcmc.scale_by_nuclear_distance;
    lc.adapt_frequency = cfg_.mcmc.adapt_frequency;
    const double pmove = vmc::legacy_mcmc_step(*sample_wf_, W, legacy_width_, lc, opts_.seed, step_idx, pool_);
    vmc::update_mcmc_width(static_cast<int>(step_idx), legacy_width_, cfg_.mcmc.adapt_frequency, pmove, legacy_pmoves_);
    return pmove;
  }
  const vmc::SamplerDiagnostics d =
      sampler_->step(*sample_wf_, W, sampler_state_, opts_.seed, step_idx, smc_weights, pool_);
  return d.pmove;
}

void Trainer::burn_in(int steps) {
  initialize();
  const int n = (steps >= 0) ? steps : cfg_.mcmc.burn_in;
  if (steps > 0)
    pending_restore_burn_in_ = 0;
  if (n <= 0 || (steps < 0 && t_ > 0))
    return;
  const auto t0 = Clock::now();
  double pm = 0.0;
  for (int i = 0; i < n; ++i)
    pm = run_mcmc(0xB000000ULL + static_cast<std::uint64_t>(i), nullptr);
  if (opts_.verbose) {
    std::printf("[trainer] burn-in: %d sweeps, pmove = %.3f, width = %.4f (%.1f s)\n", n, pm, mcmc_width(),
                ms_since(t0) / 1e3);
  }
}

void Trainer::warmup_curvature(int steps) {
  initialize();
  pending_restore_warmup_steps_ = 0;
  if (steps <= 0 || !optb_ || spinor_wf_ || (!optb_->kfac && !optb_->kspring && !optb_->ekspring)) {
    return;
  }
  const auto t0 = Clock::now();
  const std::size_t B = walkers_.dim(0);
  const std::size_t P = opt_wf_->num_params();
  const std::size_t nd = static_cast<std::size_t>(sys_.ndim);
  const bool cmplx = opt_wf_->is_complex();
  if (B == 0 || P == 0)
    return;

  opt::KfacCurvatureEstimator* est =
      optb_->kfac ? &optb_->kfac->estimator()
                  : (optb_->kspring ? &optb_->kspring->estimator() : &optb_->ekspring->estimator());
  const opt::EkSpringConfig resolved_ec = cfg_.optim.resolved_ekspring_config();
  const bool ck_ekspring = optb_->ekspring && resolved_ec.centered_marginal_kfac;
  std::vector<double> dummy_re(P, 0.0), dummy_im(cmplx ? P : 0, 0.0);
  double pm = 0.0;
  for (int s = 0; s < steps; ++s) {
    pm = run_mcmc(0xC000000ULL + static_cast<std::uint64_t>(s), nullptr);
    const core::ConstMatrixView W = walkers_.matrix_view();
    // Multi-state `opt_wf_` consumes `S * ne` rows per walker (cf. `Trainer::benchmark`).
    const std::size_t rows = W.cols() / nd;
    if (ck_ekspring) {
      const std::size_t r = std::min<std::size_t>(B, std::max<std::size_t>(1, resolved_ec.subsample_size));
      const std::size_t m_tot = cmplx ? (2 * r) : r;
      const std::size_t offset = (static_cast<std::size_t>(s) * r) % B;
      core::Tensor<double> O_bar({m_tot, P}, false);
      std::vector<double> mu_re(P, 0.0), mu_im(cmplx ? P : 0, 0.0);
      core::Arena arena;
      for (std::size_t i = 0; i < r; ++i) {
        arena.reset();
        const std::size_t w = (offset + i) % B;
        core::ConstMatrixView R_w(W.row_ptr(w), rows, nd);
        double* dst_re = O_bar.matrix_view().row_ptr(i);
        double* dst_im = cmplx ? O_bar.matrix_view().row_ptr(r + i) : nullptr;
        opt_wf_->eval_param_grad(R_w, dst_re, dst_im, arena, nullptr);
        for (std::size_t j = 0; j < P; ++j)
          mu_re[j] += dst_re[j];
        if (cmplx) {
          for (std::size_t j = 0; j < P; ++j)
            mu_im[j] += dst_im[j];
        }
      }
      const double inv_r = 1.0 / static_cast<double>(r);
      const double inv_sqrt_rm1 = 1.0 / std::sqrt(static_cast<double>(std::max<std::size_t>(r > 1 ? (r - 1) : 1, 1)));
      for (std::size_t j = 0; j < P; ++j)
        mu_re[j] *= inv_r;
      if (cmplx) {
        for (std::size_t j = 0; j < P; ++j)
          mu_im[j] *= inv_r;
      }
      for (std::size_t i = 0; i < r; ++i) {
        double* dst_re = O_bar.matrix_view().row_ptr(i);
        for (std::size_t j = 0; j < P; ++j)
          dst_re[j] = (dst_re[j] - mu_re[j]) * inv_sqrt_rm1;
        if (cmplx) {
          double* dst_im = O_bar.matrix_view().row_ptr(r + i);
          for (std::size_t j = 0; j < P; ++j)
            dst_im[j] = (dst_im[j] - mu_im[j]) * inv_sqrt_rm1;
        }
      }
      est->update_ema_from_centered_scores(O_bar.matrix_view(), resolved_ec.cov_ema_decay);
      optb_->ekspring->warmup_curvature(0, /*refresh_eigenbases=*/(s + 1 == steps));
      continue;
    }
    est->begin_batch();
    core::Arena arena;
    for (std::size_t w = 0; w < B; ++w) {
      arena.reset();
      core::ConstMatrixView R_w(W.row_ptr(w), rows, nd);
      opt_wf_->eval_param_grad(R_w, dummy_re.data(), cmplx ? dummy_im.data() : nullptr, arena, est);
    }
    if (optb_->kfac) {
      est->finalize_batch_and_update_ema(B, cfg_.optim.kfac.cov_ema_decay, cfg_.optim.kfac.center_diag);
    } else if (optb_->kspring) {
      est->finalize_batch_and_update_ema(B, cfg_.optim.kspring.cov_ema_decay);
    } else if (optb_->ekspring) {
      optb_->ekspring->warmup_curvature(B, /*refresh_eigenbases=*/(s + 1 == steps));
    }
  }
  if (opts_.verbose) {
    std::printf("[trainer] curvature warmup (%s): %d steps, pmove = %.3f, width = %.4f (%.1f s)\n", optb_->type.c_str(),
                steps, pm, mcmc_width(), ms_since(t0) / 1e3);
  }
}

void Trainer::run_pending_restore_warmup() {
  if (pending_restore_burn_in_ <= 0 && pending_restore_warmup_steps_ <= 0)
    return;
  const int b_steps = pending_restore_burn_in_;
  const int w_steps = pending_restore_warmup_steps_;
  pending_restore_burn_in_ = 0;
  pending_restore_warmup_steps_ = 0;
  if (b_steps > 0) {
    const auto t0 = Clock::now();
    double pm = 0.0;
    for (int i = 0; i < b_steps; ++i) {
      pm = run_mcmc(0xB500000ULL + static_cast<std::uint64_t>(i), nullptr);
    }
    if (opts_.verbose) {
      std::printf("[trainer] restore burn-in: %d sweeps, pmove = %.3f, width = %.4f (%.1f s)\n", b_steps, pm,
                  mcmc_width(), ms_since(t0) / 1e3);
    }
  }
  if (w_steps > 0) {
    warmup_curvature(w_steps);
  }
}

// =============================================================================
// Training step
// =============================================================================

std::complex<double> Trainer::eval_spinor_walker_energy(std::size_t w,
                                                        core::ConstMatrixView R,
                                                        core::PCG64& rng,
                                                        core::Arena& arena,
                                                        double* grad_re_out,
                                                        double* grad_im_out) const {
  const std::size_t ne = sys_.num_electrons();
  const std::size_t D = 3 * ne;
  const double* spins_w = walker_spins_.matrix_view().row_ptr(w);
  double v_ee = 0.0, v_ei = 0.0, v_ii = 0.0;
  ham_->eval_local_potentials(R, arena, v_ee, v_ei, v_ii);
  const double v_coul = v_ee + v_ei + v_ii;

  const auto rel = ham_->options().relativistic;
  if (rel == ham::RelativisticHamiltonianKind::kZoraSo || rel == ham::RelativisticHamiltonianKind::kZora) {
    return ham::eval_zora_so_walker_energy(*spinor_wf_, ham_->zora(), R, spins_w, v_coul, arena, grad_re_out,
                                           grad_im_out, nullptr);
  }

  core::ArenaScope scope(arena);
  double* gr = (grad_re_out != nullptr) ? grad_re_out : arena.alloc<double>(D);
  double* gi = (grad_im_out != nullptr) ? grad_im_out : arena.alloc<double>(D);
  const JetEvalResult jres = spinor_wf_->eval_jet_with_spins(R, spins_w, gr, gi, arena, nullptr);
  const auto kin = ham::compute_euclidean_kinetic_from_jet(D, jres, gr, gi);
  std::complex<double> vnl{0.0, 0.0};
  if (ham_->so_ecp().active()) {
    vnl = ham_->so_ecp().eval_nonlocal(*spinor_wf_, R, spins_w, rng, arena, false, false, nullptr);
  }
  return kin + std::complex<double>(v_coul, 0.0) + vnl;
}

void Trainer::compute_local_energies(std::uint64_t step_idx, bool include_penalties) {
  grad_r_cached_ = false;
  const std::size_t B = walkers_.dim(0);
  const std::size_t ne = sys_.num_electrons();
  const std::size_t D = 3 * ne;
  if (spinor_wf_) {
    const bool cache_grad = cfg_.observables.zora_scaled || cfg_.observables.spin_orbit;
    if (cache_grad) {
      grad_r_re_cache_.resize(B * D);
      grad_r_im_cache_.resize(B * D);
    }
    core::parallel_for_walkers(
        B, opts_.seed ^ 0xE1E1ULL, step_idx,
        [&](std::size_t w, core::Arena& arena, core::PCG64& rng) {
          const core::ConstMatrixView R(walkers_.matrix_view().row_ptr(w), ne, 3);
          const auto e =
              eval_spinor_walker_energy(w, R, rng, arena, cache_grad ? (grad_r_re_cache_.data() + w * D) : nullptr,
                                        cache_grad ? (grad_r_im_cache_.data() + w * D) : nullptr);
          el_re_[w] = e.real();
          el_im_[w] = e.imag();
        },
        pool_, opts_.num_threads);
    grad_r_cached_ = cache_grad && (!ham_->so_ecp().active());
    return;
  }

  const bool do_pen = include_penalties && has_local_penalties();
  const net::SymmetryPenaltyEvaluator* spen = do_pen ? symm_penalty_.get() : nullptr;
  const double w_s2 = do_pen ? cfg_.optim.spin_energy : 0.0;
  s2_vals_valid_ = (w_s2 != 0.0 && cfg_.system.states == 0);
  if (cfg_.system.states > 0) {
    const ham::LocalEnergyEvaluator* h = ham_.get();
    const Wavefunction* base = wf_.get();
    const std::size_t S = num_states_;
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
            auto pim =
                base->is_complex() ? core::make_arena_matrix<double>(arena, S, S, true) : core::MatrixView<double>{};
            spen->eval_multi_state(*base, X, pre, pim, arena, &rng);
            for (std::size_t i = 0; i < S; ++i) {
              sp_re += pre(i, i);
              if (!pim.empty())
                sp_im += pim(i, i);
            }
          }
          if (w_s2 != 0.0) {
            core::Tensor<double> s2m;
            ham::eval_s2_matrix(*base, X, arena, s2m);
            for (std::size_t i = 0; i < S; ++i)
              s2_tr += s2m(i, i);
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
    core::MatrixView<double> g_view{};
    core::MatrixView<double> g_im_view{};
    const bool cmplx = wf_->is_complex();
    if (cfg_.observables.zora_scaled) {
      grad_r_re_cache_.resize(B * D);
      g_view = core::MatrixView<double>(grad_r_re_cache_.data(), B, D);
      if (cmplx) {
        grad_r_im_cache_.resize(B * D);
        g_im_view = core::MatrixView<double>(grad_r_im_cache_.data(), B, D);
      }
    }
    ham_->eval_batch(*wf_, walkers_.matrix_view(), opts_.seed ^ 0xE1E1ULL, step_idx, el_re_.data(), el_im_.data(),
                     nullptr, g_view, g_im_view, pool_, opts_.num_threads);
    grad_r_cached_ = cfg_.observables.zora_scaled;
    return;
  }

  const bool cache_grad = cfg_.observables.zora_scaled;
  const bool cmplx = wf_->is_complex();
  if (cache_grad) {
    grad_r_re_cache_.resize(B * D);
    if (cmplx)
      grad_r_im_cache_.resize(B * D);
  }
  const ham::LocalEnergyEvaluator* h = ham_.get();
  const Wavefunction* base = wf_.get();
  const ham::CoreHoleProjector* ch_eval = core_hole_eval_.get();
  const double ch_lam = (ch_eval != nullptr) ? core_hole_schedule_.value(t_) : 0.0;
  last_core_hole_lam_ = ch_lam;
  core::parallel_for_walkers(
      B, opts_.seed ^ 0xE1E1ULL, step_idx,
      [&](std::size_t w, core::Arena& arena, core::PCG64& rng) {
        const core::ConstMatrixView R(walkers_.data() + w * walkers_.dim(1), ne, 3);
        const auto br = h->eval_walker(*base, R, rng, arena, cache_grad ? (grad_r_re_cache_.data() + w * D) : nullptr,
                                       (cache_grad && cmplx) ? (grad_r_im_cache_.data() + w * D) : nullptr);
        el_re_[w] = br.total_re;
        el_im_[w] = br.total_im;
        double sp_re = 0.0, sp_im = 0.0, s2_v = 0.0;
        double ch_re = 0.0, ch_im = 0.0, ch_ex = 0.0;
        if (spen != nullptr) {
          const auto p = spen->eval_single_state(*base, R, arena, &rng);
          sp_re = p.real();
          sp_im = p.imag();
        }
        if (w_s2 != 0.0) {
          s2_v = ham::eval_s2_local(*base, R, arena);
        }
        if (ch_eval != nullptr) {
          core::PCG64 ch_rng = core::PCG64::for_walker(opts_.seed ^ 0x0C0EULL, step_idx, w);
          const auto chr = ch_eval->eval_walker(*base, R, ch_rng, arena, &br.psi);
          ch_re = chr.n_local.real();
          ch_im = chr.n_local.imag();
          ch_ex = chr.max_chi_excl;
        }
        symm_pen_re_[w] = sp_re;
        s2_vals_[w] = s2_v;
        core_hole_n_re_[w] = ch_re;
        core_hole_n_im_[w] = ch_im;
        core_hole_excl_[w] = ch_ex;
        el_eff_re_[w] = el_re_[w] + sp_re + w_s2 * s2_v + ((ch_lam != 0.0) ? (ch_lam * ch_re) : 0.0);
        el_eff_im_[w] = el_im_[w] + sp_im + ((ch_lam != 0.0) ? (ch_lam * ch_im) : 0.0);
      },
      pool_, opts_.num_threads);
  grad_r_cached_ = cache_grad;
}

void Trainer::fused_spring_update(std::uint64_t step_idx, const double* smc_weights, TrainStepStats& st) {
  // ONE OpenMP pass per walker: Forward-Laplacian local energy [+ ST-VMC penalties] + score row.
  const std::size_t B = walkers_.dim(0);
  const std::size_t P = wf_->num_params();
  const bool cmplx = wf_->is_complex();
  const std::size_t ne = sys_.num_electrons();
  const std::size_t D = 3 * ne;
  const bool do_pen = (!spinor_wf_) && has_local_penalties();
  const net::SymmetryPenaltyEvaluator* spen = symm_penalty_.get();
  const double w_s2 = cfg_.optim.spin_energy;
  s2_vals_valid_ = (do_pen && w_s2 != 0.0);
  if (score_matrix_.rank() != 2 || score_matrix_.dim(0) != (cmplx ? 2 * B : B) || score_matrix_.dim(1) != P) {
    score_matrix_.resize({cmplx ? 2 * B : B, P}, false);
  }
  const bool cache_grad = cfg_.observables.zora_scaled || cfg_.observables.spin_orbit;
  if (cache_grad) {
    grad_r_re_cache_.resize(B * D);
    if (cmplx)
      grad_r_im_cache_.resize(B * D);
  }
  const auto t0 = Clock::now();
  const ham::LocalEnergyEvaluator* h = ham_.get();
  const Wavefunction* wf = wf_.get();
  const ham::CoreHoleProjector* ch_eval = core_hole_eval_.get();
  const double ch_lam = (ch_eval != nullptr) ? core_hole_schedule_.value(t_) : 0.0;
  last_core_hole_lam_ = ch_lam;
  core::parallel_for_walkers(
      B, opts_.seed ^ 0xE1E1ULL, step_idx,
      [&](std::size_t w, core::Arena& arena, core::PCG64& rng) {
        const core::ConstMatrixView R(walkers_.data() + w * walkers_.dim(1), ne, 3);
        if (spinor_wf_) {
          const auto e =
              eval_spinor_walker_energy(w, R, rng, arena, cache_grad ? (grad_r_re_cache_.data() + w * D) : nullptr,
                                        cache_grad ? (grad_r_im_cache_.data() + w * D) : nullptr);
          el_re_[w] = e.real();
          el_im_[w] = e.imag();
          spinor_wf_->eval_param_grad_with_spins(R, walker_spins_.matrix_view().row_ptr(w),
                                                 score_matrix_.data() + w * P, score_matrix_.data() + (B + w) * P,
                                                 arena, nullptr);
        } else {
          const auto br = h->eval_walker(*wf, R, rng, arena, cache_grad ? (grad_r_re_cache_.data() + w * D) : nullptr,
                                         (cache_grad && cmplx) ? (grad_r_im_cache_.data() + w * D) : nullptr);
          el_re_[w] = br.total_re;
          el_im_[w] = br.total_im;
          if (do_pen) {
            double sp_re = 0.0, sp_im = 0.0, s2_v = 0.0;
            double ch_re = 0.0, ch_im = 0.0, ch_ex = 0.0;
            if (spen != nullptr) {
              const auto p = spen->eval_single_state(*wf, R, arena, &rng);
              sp_re = p.real();
              sp_im = p.imag();
            }
            if (w_s2 != 0.0) {
              s2_v = ham::eval_s2_local(*wf, R, arena);
            }
            if (ch_eval != nullptr) {
              core::PCG64 ch_rng = core::PCG64::for_walker(opts_.seed ^ 0x0C0EULL, step_idx, w);
              const auto chr = ch_eval->eval_walker(*wf, R, ch_rng, arena, &br.psi);
              ch_re = chr.n_local.real();
              ch_im = chr.n_local.imag();
              ch_ex = chr.max_chi_excl;
            }
            symm_pen_re_[w] = sp_re;
            s2_vals_[w] = s2_v;
            core_hole_n_re_[w] = ch_re;
            core_hole_n_im_[w] = ch_im;
            core_hole_excl_[w] = ch_ex;
            el_eff_re_[w] = el_re_[w] + sp_re + w_s2 * s2_v + ((ch_lam != 0.0) ? (ch_lam * ch_re) : 0.0);
            el_eff_im_[w] = el_im_[w] + sp_im + ((ch_lam != 0.0) ? (ch_lam * ch_im) : 0.0);
          }
          wf->eval_param_grad(R, score_matrix_.data() + w * P, cmplx ? score_matrix_.data() + (B + w) * P : nullptr,
                              arena, nullptr);
        }
      },
      pool_, opts_.num_threads);
  grad_r_cached_ = cache_grad && (!spinor_wf_ || !ham_->so_ecp().active());
  st.energy_time_ms = ms_since(t0);
  if (do_pen) {
    double sp_mean = 0.0, sp_var = 0.0, s2_mean = 0.0, s2_var = 0.0;
    mean_var(symm_pen_re_, sp_mean, sp_var);
    if (w_s2 != 0.0)
      mean_var(s2_vals_, s2_mean, s2_var);
    st.symm_penalty = sp_mean;
    st.penalty = sp_mean + w_s2 * s2_mean;
    if (ch_eval != nullptr) {
      const auto chs = ham::summarize_core_hole_diagnostics(el_re_.data(), core_hole_n_re_.data(),
                                                            core_hole_excl_.data(), B, ch_lam);
      st.has_core_hole = true;
      st.core_hole_e_h = chs.e_h;
      st.core_hole_n_chi = chs.n_chi;
      st.core_hole_var_e_h = chs.var_e_h;
      st.core_hole_var_lam_n = chs.var_lam_n;
      st.core_hole_max_chi_excl = chs.max_chi_excl;
      st.core_hole_lam = chs.lam;
      st.penalty += chs.lam * chs.n_chi;
    }
  }

  const auto t1 = Clock::now();
  const core::ConstMatrixView O_re(score_matrix_.data(), B, P);
  const core::ConstMatrixView O_im =
      cmplx ? core::ConstMatrixView(score_matrix_.data() + B * P, B, P) : core::ConstMatrixView{};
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
  grad_r_cached_ = false;
  const auto& oc = cfg_.optim;
  const std::size_t B = walkers_.dim(0);
  const std::size_t P = wf_->num_params();
  const bool cmplx = wf_->is_complex();
  const core::ConstMatrixView W = walkers_.matrix_view();
  auto apply_grad = [&](double loss, double var) {
    wf_->get_params(theta_.data());
    if (optb_->opt) {
      st.opt = optb_->opt->apply_gradient(theta_.data(), grad_.data(), P, B, loss, var);
      wf_->set_params(theta_.data());
    }
  };
  opt::KfacCurvatureEstimator* kacc = optb_->kfac ? &optb_->kfac->estimator() : nullptr;

  // ---- Special objectives (gradient-based) ----
  if (wqmc_loss_ || overlap_loss_ || anchor_loss_ || maxmin_loss_) {
    if (kacc)
      kacc->begin_batch();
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
        for (std::size_t i = 0; i < num_states_; ++i)
          s += aux.local_energy.data()[b * num_states_ + i];
        el_re_[b] = s;
      }
      st.energy_time_ms = ms_since(t0);
      apply_grad(aux.loss, 0.0);
    } else if (anchor_loss_) {
      const auto aux =
          anchor_loss_->evaluate(*opt_wf_, W, opts_.seed, step_idx, g, kacc, {}, nullptr, nullptr, smc_weights, pool_);
      std::copy(aux.local_energy.data(), aux.local_energy.data() + B, el_re_.begin());
      st.penalty = aux.penalty_loss + aux.symm_loss;
      st.energy_time_ms = ms_since(t0);
      apply_grad(aux.loss, aux.variance);
    } else {
      const auto aux = maxmin_loss_->evaluate(*opt_wf_, W, maxmin_opt_->current_u(), opts_.seed, step_idx, g, kacc, {},
                                              nullptr, nullptr, smc_weights, pool_);
      std::copy(aux.local_energy.data(), aux.local_energy.data() + B, el_re_.begin());
      st.penalty = aux.penalty_loss;
      st.energy_time_ms = ms_since(t0);
      maxmin_opt_->observe_and_maybe_step(static_cast<int>(t_), aux);
      apply_grad(aux.loss, aux.variance);
    }
    return st;
  }

  // ---- Standard VMC energy objective ----
  const bool fits_dense = static_cast<double>(B) * static_cast<double>(P) * (cmplx ? 16.0 : 8.0) <=
                          static_cast<double>(oc.spring.gram.streaming_max_bytes);
  if (optb_->spring && cfg_.system.states == 0 && oc.spring.rnc.order <= 1 && fits_dense &&
      oc.spring.gram.mode != opt::GramMode::Streaming && oc.spring.gram.mode != opt::GramMode::Nystrom) {
    fused_spring_update(step_idx, smc_weights, st);
    return st;
  }

  // ---- Spinor per-walker spin path for Adam / LAMB / KFAC / none ----
  if (spinor_wf_) {
    const auto t0 = Clock::now();
    compute_local_energies(step_idx);
    st.energy_time_ms = ms_since(t0);
    if (optb_->type == "none")
      return st;

    const auto t1 = Clock::now();
    double mean_re = 0.0, var_re = 0.0, mean_im = 0.0, var_im = 0.0;
    std::vector<double> p_w, p_w_im;
    weighted_mean_var_and_probs(el_re_, smc_weights, mean_re, var_re, p_w);
    weighted_mean_var_and_probs(el_im_, smc_weights, mean_im, var_im, p_w_im);
    std::vector<double> diff_re(B, 0.0), diff_im(B, 0.0);
    double c_re = 0.0, c_im = 0.0;
    vmc::clip_local_values_complex(el_re_.data(), el_im_.data(), B, mean_re, mean_im, oc.clip_local_energy,
                                   oc.clip_median, oc.center_at_clip, false, c_re, c_im, diff_re.data(), diff_im.data(),
                                   smc_weights ? p_w.data() : nullptr);

    const int nthr = (opts_.num_threads > 0) ? opts_.num_threads : core::max_threads();
    std::vector<std::vector<double>> tl_g(static_cast<std::size_t>(nthr), std::vector<double>(P, 0.0));
    std::vector<std::unique_ptr<opt::KfacCurvatureEstimator>> tl_k;
    if (kacc) {
      kacc->begin_batch();
      tl_k.resize(static_cast<std::size_t>(nthr));
      for (int ti = 0; ti < nthr; ++ti) {
        tl_k[static_cast<std::size_t>(ti)] = std::make_unique<opt::KfacCurvatureEstimator>(wf_->param_blocks(), P);
        tl_k[static_cast<std::size_t>(ti)]->begin_batch();
      }
    }

    const std::size_t ne = sys_.num_electrons();
    core::parallel_for_walkers(
        B, opts_.seed ^ 0x9999ULL, step_idx,
        [&](std::size_t w, core::Arena& arena, core::PCG64&) {
          core::ArenaScope scope(arena);
          const std::size_t tid = static_cast<std::size_t>(core::thread_id()) % tl_g.size();
          double* d_re = arena.alloc<double>(P);
          double* d_im = arena.alloc<double>(P);
          const core::ConstMatrixView R(walkers_.matrix_view().row_ptr(w), ne, 3);
          spinor_wf_->eval_param_grad_with_spins(R, walker_spins_.matrix_view().row_ptr(w), d_re, d_im, arena,
                                                 kacc ? tl_k[tid].get() : nullptr);
          const double pw = p_w[w];
          const double wr = 2.0 * diff_re[w] * pw;
          const double wi = 2.0 * (diff_im[w] + c_im) * pw;
          double* g_dst = tl_g[tid].data();
          for (std::size_t p = 0; p < P; ++p) {
            g_dst[p] += wr * d_re[p] + wi * d_im[p];
          }
        },
        pool_, opts_.num_threads);

    std::fill(grad_.begin(), grad_.end(), 0.0);
    for (const auto& g : tl_g)
      core::linalg::axpy(P, 1.0, g.data(), grad_.data());
    if (kacc) {
      for (const auto& wk : tl_k)
        kacc->merge_batch_from(*wk);
    }
    apply_grad(mean_re, var_re);
    st.update_time_ms = ms_since(t1);
    return st;
  }

  if (optb_->gradient_based() || optb_->type == "none") {
    const auto t0 = Clock::now();
    double* g = optb_->gradient_based() ? grad_.data() : nullptr;
    if (!has_local_penalties()) {
      s2_vals_valid_ = false;
      const auto aux = vmc_loss_->evaluate(*opt_wf_, W, opts_.seed ^ 0xE1E1ULL, step_idx, g, nullptr, {}, nullptr,
                                           nullptr, smc_weights, pool_);
      std::copy(aux.local_energy_real.data(), aux.local_energy_real.data() + B, el_re_.begin());
      if (cmplx && !aux.local_energy_imag.empty()) {
        std::copy(aux.local_energy_imag.data(), aux.local_energy_imag.data() + B, el_im_.begin());
      }
      st.energy_time_ms = ms_since(t0);
      const auto t1 = Clock::now();
      if (g != nullptr)
        apply_grad(aux.loss, aux.variance);
      st.update_time_ms = ms_since(t1);
      return st;
    }

    compute_local_energies(step_idx, /*include_penalties=*/true);
    double sp_mean = 0.0, sp_var = 0.0, s2_mean = 0.0, s2_var = 0.0;
    mean_var(symm_pen_re_, sp_mean, sp_var);
    if (cfg_.optim.spin_energy != 0.0)
      mean_var(s2_vals_, s2_mean, s2_var);
    st.symm_penalty = sp_mean;
    st.penalty = sp_mean + cfg_.optim.spin_energy * s2_mean;
    if (core_hole_eval_ != nullptr) {
      const auto chs = ham::summarize_core_hole_diagnostics(el_re_.data(), core_hole_n_re_.data(),
                                                            core_hole_excl_.data(), B, last_core_hole_lam_);
      st.has_core_hole = true;
      st.core_hole_e_h = chs.e_h;
      st.core_hole_n_chi = chs.n_chi;
      st.core_hole_var_e_h = chs.var_e_h;
      st.core_hole_var_lam_n = chs.var_lam_n;
      st.core_hole_max_chi_excl = chs.max_chi_excl;
      st.core_hole_lam = chs.lam;
      st.penalty += chs.lam * chs.n_chi;
    }
    st.energy_time_ms = ms_since(t0);

    const auto t1 = Clock::now();
    if (g != nullptr) {
      const double* w_base = W.data();
      const std::size_t w_ld = W.ld();
      vmc::VmcLossEvaluator precomp_loss(
          vmc::FullLocalEnergyFn([this, w_base, w_ld, cmplx](core::ConstMatrixView R, core::PCG64&, core::Arena&,
                                                             double& e_re, double& e_im, core::MatrixView<double>,
                                                             core::MatrixView<double>) {
            const std::size_t idx = static_cast<std::size_t>(R.data() - w_base) / w_ld;
            e_re = el_eff_re_[idx];
            e_im = cmplx ? el_eff_im_[idx] : 0.0;
          }),
          vmc_loss_->config());
      const auto aux = precomp_loss.evaluate(*opt_wf_, W, opts_.seed ^ 0xE1E1ULL, step_idx, g, nullptr, {}, nullptr,
                                             nullptr, smc_weights, pool_);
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
    if (cfg_.optim.spin_energy != 0.0)
      mean_var(s2_vals_, s2_mean, s2_var);
    st.symm_penalty = sp_mean;
    st.penalty = sp_mean + cfg_.optim.spin_energy * s2_mean;
    if (core_hole_eval_ != nullptr) {
      const auto chs = ham::summarize_core_hole_diagnostics(el_re_.data(), core_hole_n_re_.data(),
                                                            core_hole_excl_.data(), B, last_core_hole_lam_);
      st.has_core_hole = true;
      st.core_hole_e_h = chs.e_h;
      st.core_hole_n_chi = chs.n_chi;
      st.core_hole_var_e_h = chs.var_e_h;
      st.core_hole_var_lam_n = chs.var_lam_n;
      st.core_hole_max_chi_excl = chs.max_chi_excl;
      st.core_hole_lam = chs.lam;
      st.penalty += chs.lam * chs.n_chi;
    }
  }
  st.energy_time_ms = ms_since(t0);
  const auto t1 = Clock::now();
  const double* ere = do_pen ? el_eff_re_.data() : el_re_.data();
  const double* eim = cmplx ? (do_pen ? el_eff_im_.data() : el_im_.data()) : nullptr;
  if (optb_->opt && optb_->opt->uses_wavefunction()) {
    core::PCG64 rng = core::PCG64::for_walker(opts_.seed, step_idx, 0x5E1F);
    opt::OptimizerWavefunctionContext ctx;
    ctx.clip_local_energy = oc.clip_local_energy;
    ctx.clip_from_median = oc.clip_median;
    ctx.center_at_clipped_energy = oc.center_at_clip;
    ctx.smc_weights = smc_weights;
    ctx.rng = &rng;
    ctx.seed = opts_.seed + static_cast<std::uint64_t>(step_idx);
    ctx.num_threads = opts_.num_threads;
    st.opt = optb_->opt->step_wavefunction_with(*opt_wf_, W, ere, eim, ctx);
  }
  st.update_time_ms = ms_since(t1);
  return st;
}

void Trainer::evaluate_relativistic_observables(std::uint64_t step_idx, TrainStepStats& st) {
  const std::size_t B = walkers_.dim(0);
  const std::size_t ne = sys_.num_electrons();
  const std::size_t D = 3 * ne;
  if (B == 0 || cfg_.system.states > 0)
    return;

  if (cfg_.observables.zora_scaled && ham_->zora().active()) {
    std::vector<double> d_ibp_b(B, 0.0), d_op_b(B, 0.0);
    const bool have_g = grad_r_cached_ && (grad_r_re_cache_.size() == B * D) &&
                        (!wf_->is_complex() || grad_r_im_cache_.size() == B * D);
    core::parallel_for_walkers(
        B, opts_.seed ^ 0xD1B9ULL, step_idx,
        [&](std::size_t w, core::Arena& arena, core::PCG64&) {
          const core::ConstMatrixView R(walkers_.matrix_view().row_ptr(w), ne, 3);
          const double* sp = spinor_wf_ ? walker_spins_.matrix_view().row_ptr(w) : nullptr;
          if (have_g) {
            d_ibp_b[w] = ham_->zora().eval_scaled_zora_d_ibp(
                R, grad_r_re_cache_.data() + w * D, wf_->is_complex() ? (grad_r_im_cache_.data() + w * D) : nullptr);
          } else {
            core::ArenaScope scope(arena);
            double* gr = arena.alloc<double>(D);
            double* gi = wf_->is_complex() ? arena.alloc<double>(D) : nullptr;
            if (spinor_wf_)
              spinor_wf_->eval_jet_with_spins(R, sp, gr, gi, arena, nullptr);
            else
              wf_->eval_jet(R, gr, gi, arena, nullptr);
            d_ibp_b[w] = ham_->zora().eval_scaled_zora_d_ibp(R, gr, gi);
          }
          d_op_b[w] = ham_->zora().eval_scaled_zora_d_op(*wf_, R, arena, sp);
        },
        pool_, opts_.num_threads);
    double v_tmp = 0.0;
    mean_var(d_ibp_b, st.zora_d_ibp, v_tmp);
    mean_var(d_op_b, st.zora_d, v_tmp);
    st.zora_scaled_energy = st.energy / (1.0 + st.zora_d_ibp);
  }

  if (cfg_.observables.spin_orbit && spinor_wf_) {
    std::vector<double> eso_b(B, 0.0), sz_b(B, 0.0), lz_b(B, 0.0), jz_b(B, 0.0);
    const std::array<double, 3> ctr =
        cfg_.observables.has_spin_orbit_center
            ? cfg_.observables.spin_orbit_center
            : ((sys_.atoms.size() == 1) ? sys_.atoms[0].coords : std::array<double, 3>{0.0, 0.0, 0.0});
    const bool is_so_ecp = ham_->so_ecp().active();
    core::parallel_for_walkers(
        B, opts_.seed ^ 0x50EBULL, step_idx,
        [&](std::size_t w, core::Arena& arena, core::PCG64& rng) {
          const core::ConstMatrixView R(walkers_.matrix_view().row_ptr(w), ne, 3);
          const double* sp = walker_spins_.matrix_view().row_ptr(w);
          if (is_so_ecp) {
            core::ArenaScope scope(arena);
            double* gr = arena.alloc<double>(D);
            double* gi = arena.alloc<double>(D);
            spinor_wf_->eval_jet_with_spins(R, sp, gr, gi, arena, nullptr);
            const auto v_so = ham_->so_ecp().eval_nonlocal(*spinor_wf_, R, sp, rng, arena, true, true, nullptr);
            double sz_w = 0.0, lz_w = 0.0;
            for (std::size_t i = 0; i < ne; ++i) {
              sz_w += 0.5 * sp[i];
              const double xr = R(i, 0) - ctr[0];
              const double yr = R(i, 1) - ctr[1];
              lz_w += xr * gi[3 * i + 1] - yr * gi[3 * i + 0];
            }
            eso_b[w] = v_so.real();
            sz_b[w] = sz_w;
            lz_b[w] = lz_w;
            jz_b[w] = lz_w + sz_w;
          } else {
            const auto obs = ham::eval_zora_spin_orbit_observable(*spinor_wf_, ham_->zora(), R, sp, ctr, arena);
            eso_b[w] = obs.e_so;
            sz_b[w] = obs.sz;
            lz_b[w] = obs.lz;
            jz_b[w] = obs.jz;
          }
        },
        pool_, opts_.num_threads);
    double v_tmp = 0.0;
    mean_var(eso_b, st.e_so, v_tmp);
    mean_var(sz_b, st.sz, v_tmp);
    mean_var(lz_b, st.lz, v_tmp);
    mean_var(jz_b, st.jz, v_tmp);
  }

  if (cfg_.observables.bp_so_2e && spinor_wf_ && !spinor_wf_->is_continuous_spin()) {
    std::vector<double> sso_b(B, 0.0), soo_b(B, 0.0), tot_b(B, 0.0);
    core::parallel_for_walkers(
        B, opts_.seed ^ 0xB950ULL, step_idx,
        [&](std::size_t w, core::Arena& arena, core::PCG64&) {
          const core::ConstMatrixView R(walkers_.matrix_view().row_ptr(w), ne, 3);
          const auto bp = ham::eval_bp_so_2e_observable(
              *spinor_wf_, R, walker_spins_.matrix_view().row_ptr(w), cfg_.observables.bp_so_2e_width,
              cfg_.system.relativistic.speed_of_light, cfg_.system.relativistic.marginal_spin_max_electrons > 0, arena);
          sso_b[w] = bp.sso;
          soo_b[w] = bp.soo;
          tot_b[w] = bp.total;
        },
        pool_, opts_.num_threads);
    double v_tmp = 0.0;
    mean_var(sso_b, st.bp_sso, v_tmp);
    mean_var(soo_b, st.bp_soo, v_tmp);
    mean_var(tot_b, st.bp_so_2e, v_tmp);
  }

  if (cfg_.observables.breit_pauli && !spinor_wf_) {
    std::vector<double> mv_b(B), d1_b(B), d2_b(B), ssc_b(B), oo_b(B), tot_b(B);
    core::parallel_for_walkers(
        B, opts_.seed ^ 0xB91EULL, step_idx,
        [&](std::size_t w, core::Arena& arena, core::PCG64&) {
          const core::ConstMatrixView R(walkers_.matrix_view().row_ptr(w), ne, 3);
          const auto bp = ham::eval_breit_pauli_scalar(*wf_, R, cfg_.observables.breit_pauli_width,
                                                       cfg_.system.relativistic.speed_of_light, arena);
          mv_b[w] = bp.mv;
          d1_b[w] = bp.d1;
          d2_b[w] = bp.d2;
          ssc_b[w] = bp.ssc;
          oo_b[w] = bp.oo;
          tot_b[w] = bp.total;
        },
        pool_, opts_.num_threads);
    double v_tmp = 0.0;
    mean_var(mv_b, st.bp_mv, v_tmp);
    mean_var(d1_b, st.bp_d1, v_tmp);
    mean_var(d2_b, st.bp_d2, v_tmp);
    mean_var(ssc_b, st.bp_ssc, v_tmp);
    mean_var(oo_b, st.bp_oo, v_tmp);
    mean_var(tot_b, st.bp_total, v_tmp);
  }
}

TrainStepStats Trainer::step() {
  initialize();
  run_pending_restore_warmup();
  const auto t0 = Clock::now();
  const std::uint64_t step_idx = static_cast<std::uint64_t>(t_);
  std::vector<double> smc_w;
  double* smc_ptr = nullptr;
  if (cfg_.smc.enabled && cfg_.mcmc.kernel != "legacy" && !spinor_wf_) {
    smc_w.assign(cfg_.batch_size, 1.0);
    smc_ptr = smc_w.data();
  }

  const auto tm = Clock::now();
  double spin_pmove = 0.0;
  const double pmove = run_mcmc(step_idx, smc_ptr, &spin_pmove);
  const double mcmc_ms = ms_since(tm);

  if (cfg_.optim.reset_if_nan && !has_good_snapshot_ && wf_->num_params() > 0) {
    last_good_params_.resize(wf_->num_params());
    wf_->get_params(last_good_params_.data());
    last_good_walkers_ = walkers_;
    has_good_snapshot_ = true;
    last_good_step_ = t_;
  }

  TrainStepStats st = update_parameters(step_idx, smc_ptr);
  st.step = t_;
  st.pmove = pmove;
  st.spin_pmove = spin_pmove;
  st.mcmc_time_ms = mcmc_ms;
  st.mcmc_width = mcmc_width();
  if (smc_ptr != nullptr) {
    std::vector<double> p_tmp;
    weighted_mean_var_and_probs(st.has_core_hole ? el_eff_re_ : el_re_, smc_ptr, st.energy, st.variance, p_tmp);
    if (wf_->is_complex()) {
      double v_im = 0.0;
      weighted_mean_var_and_probs(el_im_, smc_ptr, st.energy_imag, v_im, p_tmp);
    }
  } else {
    mean_var(st.has_core_hole ? el_eff_re_ : el_re_, st.energy, st.variance);
    if (wf_->is_complex()) {
      double v_im = 0.0;
      mean_var(el_im_, st.energy_imag, v_im);
    }
  }
  const bool opt_bad = st.opt.nan_rolled_back || !std::isfinite(st.opt.step_norm);
  st.finite = std::isfinite(st.energy) && std::isfinite(st.variance) && !opt_bad;
  if (cfg_.optim.reset_if_nan && has_good_snapshot_) {
    if (!st.finite) {
      wf_->set_params(last_good_params_.data());
      walkers_ = last_good_walkers_;
      if (optb_ && optb_->opt) {
        optb_->opt->reset_velocity();
      }
      if (opts_.verbose) {
        std::printf("[trainer] rollback at step %lld -> snapshot step %lld (velocity reset)\n",
                    static_cast<long long>(t_), static_cast<long long>(last_good_step_));
      }
    } else {
      const double cur_v = st.variance;
      const bool healthy_var = (good_var_ema_ <= 0.0) || (cur_v <= 25.0 * std::max(good_var_ema_, 1.0));
      if (healthy_var) {
        good_var_ema_ = (good_var_ema_ <= 0.0) ? cur_v : (0.95 * good_var_ema_ + 0.05 * cur_v);
        if ((t_ - last_good_step_) >= 10) {
          last_good_params_.resize(wf_->num_params());
          wf_->get_params(last_good_params_.data());
          last_good_walkers_ = walkers_;
          last_good_step_ = t_;
        }
      }
    }
  }
  if (st.finite)
    ew_.update(st.energy);
  st.ewmean = ew_.mean;
  st.ewvar = ew_.variance;

  // Antithetic dead-determinant mitosis (CPU parity with GpuTrainer):
  if (st.finite && optb_ && optb_->type != "none" && cfg_.optim.det_mitosis_every > 0 &&
      ((t_ + 1) % cfg_.optim.det_mitosis_every == 0) &&
      (cfg_.optim.det_mitosis_stop_step == 0 || t_ < cfg_.optim.det_mitosis_stop_step) && !spinor_wf_ &&
      cfg_.system.states < 2) {
    if (auto* nf = dynamic_cast<net::NodusFormerWavefunction*>(wf_.get())) {
      const std::size_t K = nf->config().determinants;
      const auto& lay = nf->layout();
      const std::size_t B = walkers_.dim(0);
      if (nf->config().use_det_weights && lay.has_det_weights && K > 1 && lay.num_states == 1 && B > 0) {
        const std::size_t ne = sys_.num_electrons();
        std::vector<double> raw_ld(B * K, -std::numeric_limits<double>::infinity());
        core::parallel_for_walkers(
            B, opts_.seed ^ 0xA171ULL, step_idx,
            [&](std::size_t b, core::Arena& arena, core::PCG64&) {
              const core::ConstMatrixView R(walkers_.data() + b * walkers_.dim(1), ne, 3);
              const auto orbs = nf->eval_orbitals(R, arena);
              if (orbs.empty() || orbs[0].size() < K * ne * ne)
                return;
              for (std::size_t k = 0; k < K; ++k) {
                const core::ConstMatrixView mat_k(orbs[0].data() + k * ne * ne, ne, ne);
                raw_ld[b * K + k] = core::linalg::slogdet(mat_k, &arena).logabsdet;
              }
            },
            pool_, opts_.num_threads);
        const double* p_cur = nf->params_data();
        std::vector<double> mean_p(K, 0.0);
        std::size_t valid = 0;
        for (std::size_t b = 0; b < B; ++b) {
          double max_e = -std::numeric_limits<double>::infinity();
          for (std::size_t k = 0; k < K; ++k) {
            const double v = raw_ld[b * K + k];
            if (std::isfinite(v))
              max_e = std::max(max_e, v + p_cur[lay.off_det_log_weights + k]);
          }
          if (!std::isfinite(max_e))
            continue;
          double sum_a = 0.0;
          std::vector<double> pw(K, 0.0);
          for (std::size_t k = 0; k < K; ++k) {
            const double v = raw_ld[b * K + k];
            if (std::isfinite(v)) {
              pw[k] = std::exp((v + p_cur[lay.off_det_log_weights + k]) - max_e);
              sum_a += pw[k];
            }
          }
          if (!(sum_a > 0.0))
            continue;
          for (std::size_t k = 0; k < K; ++k)
            mean_p[k] += pw[k] / sum_a;
          ++valid;
        }
        if (valid > 0) {
          for (double& mp : mean_p)
            mp /= static_cast<double>(valid);
          const std::uint64_t m_seed = opts_.seed ^ (static_cast<std::uint64_t>(t_ + 1) * 0x9e3779b97f4a7c15ULL);
          const auto mplan = net::NodusFormerWavefunction::plan_det_mitosis(
              mean_p, cfg_.optim.det_mitosis_min_prob, cfg_.optim.det_mitosis_noise,
              cfg_.optim.det_mitosis_max_per_event, m_seed);
          if (mplan.applied) {
            const std::size_t P_cur = wf_->num_params();
            nf->apply_det_mitosis(mplan);
            if (ema_initialized_ && ema_params_.size() == P_cur) {
              net::NodusFormerWavefunction::apply_det_mitosis_f64(sys_, nf->config(), lay, nf->param_blocks(),
                                                                  ema_params_.data(), mplan, /*mode=*/1);
            }
            auto build_curv_mitosis_spec = [&]() {
              opt::DetCurvatureMitosisSpec cspec;
              cspec.num_dets = K;
              cspec.parents = mplan.parents;
              cspec.children = mplan.children;
              const auto& blocks = nf->param_blocks();
              const std::size_t rank = nf->config().lowrank_rank;

              auto add_env_blocks = [&](const net::EnvelopeSpec& env_spec, std::size_t M) {
                if (env_spec.stage != net::EnvelopeApplyStage::kPreDeterminant || K == 0 || M == 0) {
                  return;
                }
                const auto kind = env_spec.cfg.kind;
                if (kind == net::EnvelopeKind::kNull) {
                  return;
                }
                const std::size_t D_out = K * M;
                for (const auto& cm : env_spec.channels) {
                  if (cm.out_dim != D_out) {
                    continue;
                  }
                  auto handle_blk = [&](std::size_t blk_idx) {
                    if (blk_idx >= blocks.size()) {
                      return;
                    }
                    const ParamBlockMeta& bm = blocks[blk_idx];
                    if (bm.kfac_type == ParamBlockType::Diagonal ||
                        bm.kfac_type == ParamBlockType::ScaleShiftDiagonal) {
                      if (bm.size > 0 && (bm.size % D_out) == 0) {
                        cspec.diag_blocks.push_back(opt::DetDiagMitosisBlock{blk_idx, bm.size / D_out, M});
                      }
                    } else if (bm.kfac_type == ParamBlockType::DenseKronecker ||
                               bm.kfac_type == ParamBlockType::RepeatedDenseKronecker ||
                               bm.kfac_type == ParamBlockType::QmcBlockedDense) {
                      if (bm.out_dim > 0 && (bm.out_dim % D_out) == 0) {
                        cspec.joint_kron_blocks.push_back(opt::DetKronGMitosisBlock{blk_idx, M});
                      }
                    }
                  };
                  if (kind == net::EnvelopeKind::kBottleneck) {
                    handle_blk(cm.blk_w);
                  } else if (kind == net::EnvelopeKind::kPbcMultiwave) {
                    handle_blk(cm.blk_sigma);
                  } else {
                    handle_blk(cm.blk_pi);
                    handle_blk(cm.blk_sigma);
                  }
                }
              };

              add_env_blocks(lay.env_1e_spec, ne);
              if (rank > 0) {
                add_env_blocks(lay.env_lr_spec, rank);
              }
              for (const auto& o1 : lay.orbital_1e) {
                cspec.joint_kron_blocks.push_back(opt::DetKronGMitosisBlock{o1.blk_idx, ne});
              }
              if (rank > 0) {
                for (const auto& olr : lay.orbital_lr) {
                  cspec.joint_kron_blocks.push_back(opt::DetKronGMitosisBlock{olr.blk_idx, rank});
                }
                if (!lay.lowrank_v_kronecker) {
                  cspec.diag_blocks.push_back(opt::DetDiagMitosisBlock{lay.blk_lowrank_v, 1, rank * ne});
                } else if (lay.blk_lowrank_v_kron.size() == K) {
                  cspec.per_det_kron_groups.push_back(opt::DetPerDetKronMitosisGroup{lay.blk_lowrank_v_kron});
                }
              }
              if (lay.has_det_weights) {
                cspec.diag_blocks.push_back(opt::DetDiagMitosisBlock{lay.blk_det_log_weights, 1, 1});
              }
              return cspec;
            };

            if (optb_->ekspring) {
              auto& est = optb_->ekspring->state();
              if (est.velocity.size() == P_cur) {
                net::NodusFormerWavefunction::apply_det_mitosis_f64(sys_, nf->config(), lay, nf->param_blocks(),
                                                                    est.velocity.data(), mplan, /*mode=*/2);
              }
              if (est.anchor_params.size() == P_cur) {
                net::NodusFormerWavefunction::apply_det_mitosis_f64(sys_, nf->config(), lay, nf->param_blocks(),
                                                                    est.anchor_params.data(), mplan, /*mode=*/1);
              }
              if (est.ekfac_diag_ema.size() == P_cur) {
                net::NodusFormerWavefunction::apply_det_mitosis_f64(sys_, nf->config(), lay, nf->param_blocks(),
                                                                    est.ekfac_diag_ema.data(), mplan, /*mode=*/3);
              }
              optb_->ekspring->sync_after_det_mitosis(build_curv_mitosis_spec());
            } else if (optb_->kspring) {
              auto& kst = optb_->kspring->state();
              if (kst.velocity.size() == P_cur) {
                net::NodusFormerWavefunction::apply_det_mitosis_f64(sys_, nf->config(), lay, nf->param_blocks(),
                                                                    kst.velocity.data(), mplan, /*mode=*/2);
              }
              if (kst.anchor_params.size() == P_cur) {
                net::NodusFormerWavefunction::apply_det_mitosis_f64(sys_, nf->config(), lay, nf->param_blocks(),
                                                                    kst.anchor_params.data(), mplan, /*mode=*/1);
              }
              optb_->kspring->sync_after_det_mitosis(build_curv_mitosis_spec());
            } else if (optb_->kfac) {
              auto& kvel = optb_->kfac->velocities();
              if (kvel.size() == P_cur) {
                net::NodusFormerWavefunction::apply_det_mitosis_f64(sys_, nf->config(), lay, nf->param_blocks(),
                                                                    kvel.data(), mplan, /*mode=*/2);
              }
              optb_->kfac->sync_after_det_mitosis(build_curv_mitosis_spec());
            } else if (optb_->spring) {
              auto& sst = optb_->spring->state();
              if (sst.phi.size() == P_cur) {
                net::NodusFormerWavefunction::apply_det_mitosis_f64(sys_, nf->config(), lay, nf->param_blocks(),
                                                                    sst.phi.data(), mplan, /*mode=*/2);
              }
              if (sst.anchor_params.size() == P_cur) {
                net::NodusFormerWavefunction::apply_det_mitosis_f64(sys_, nf->config(), lay, nf->param_blocks(),
                                                                    sst.anchor_params.data(), mplan, /*mode=*/1);
              }
              if (sst.diag_fisher_ema.size() == P_cur) {
                net::NodusFormerWavefunction::apply_det_mitosis_f64(sys_, nf->config(), lay, nf->param_blocks(),
                                                                    sst.diag_fisher_ema.data(), mplan, /*mode=*/4);
              }
            } else if (optb_->adam) {
              auto& ast = optb_->adam->state();
              if (ast.mu.size() == P_cur) {
                net::NodusFormerWavefunction::apply_det_mitosis_f64(sys_, nf->config(), lay, nf->param_blocks(),
                                                                    ast.mu.data(), mplan, /*mode=*/2);
              }
              if (ast.nu.size() == P_cur) {
                net::NodusFormerWavefunction::apply_det_mitosis_f64(sys_, nf->config(), lay, nf->param_blocks(),
                                                                    ast.nu.data(), mplan, /*mode=*/4);
              }
            } else if (optb_->lamb) {
              auto& lst = optb_->lamb->state();
              if (lst.mu.size() == P_cur) {
                net::NodusFormerWavefunction::apply_det_mitosis_f64(sys_, nf->config(), lay, nf->param_blocks(),
                                                                    lst.mu.data(), mplan, /*mode=*/2);
              }
              if (lst.nu.size() == P_cur) {
                net::NodusFormerWavefunction::apply_det_mitosis_f64(sys_, nf->config(), lay, nf->param_blocks(),
                                                                    lst.nu.data(), mplan, /*mode=*/4);
              }
            }
            sampler_state_.has_prev_log_psi = false;
          }
        }
      }
    }
  }

  // Smooth alpha-only effective-logdet homeostat (CPU parity with GpuTrainer):
  if (st.finite && optb_ && optb_->type != "none" && cfg_.optim.det_homeostat_floor < 0.0 &&
      (cfg_.optim.det_homeostat_stop_step == 0 || t_ < cfg_.optim.det_homeostat_stop_step) && !spinor_wf_ &&
      cfg_.system.states < 2) {
    if (auto* nf = dynamic_cast<net::NodusFormerWavefunction*>(wf_.get())) {
      const std::size_t K = nf->config().determinants;
      const auto& lay = nf->layout();
      const std::size_t B = walkers_.dim(0);
      if (nf->config().use_det_weights && lay.has_det_weights && K > 1 && lay.num_states == 1 && B > 0) {
        const std::size_t ne = sys_.num_electrons();
        std::vector<double> raw_ld(B * K, -std::numeric_limits<double>::infinity());
        core::parallel_for_walkers(
            B, opts_.seed ^ 0xD370ULL, step_idx,
            [&](std::size_t b, core::Arena& arena, core::PCG64&) {
              const core::ConstMatrixView R(walkers_.data() + b * walkers_.dim(1), ne, 3);
              const auto orbs = nf->eval_orbitals(R, arena);
              if (orbs.empty() || orbs[0].size() < K * ne * ne)
                return;
              for (std::size_t k = 0; k < K; ++k) {
                const core::ConstMatrixView mat_k(orbs[0].data() + k * ne * ne, ne, ne);
                raw_ld[b * K + k] = core::linalg::slogdet(mat_k, &arena).logabsdet;
              }
            },
            pool_, opts_.num_threads);
        std::vector<double> med_ld(K, -std::numeric_limits<double>::infinity());
        std::vector<double> alpha(K, 0.0);
        std::vector<double> vals;
        vals.reserve(B);
        bool all_finite = true;
        double max_eff = -std::numeric_limits<double>::infinity();
        const double* p_cur = nf->params_data();
        for (std::size_t k = 0; k < K; ++k) {
          vals.clear();
          for (std::size_t b = 0; b < B; ++b) {
            const double v = raw_ld[b * K + k];
            if (std::isfinite(v))
              vals.push_back(v);
          }
          alpha[k] = p_cur[lay.off_det_log_weights + k];
          if (vals.empty() || !std::isfinite(alpha[k])) {
            all_finite = false;
            break;
          }
          const std::size_t mid = vals.size() / 2;
          std::nth_element(vals.begin(), vals.begin() + mid, vals.end());
          double hi = vals[mid];
          if ((vals.size() & 1u) == 0u) {
            const double lo = *std::max_element(vals.begin(), vals.begin() + mid);
            med_ld[k] = 0.5 * (lo + hi);
          } else {
            med_ld[k] = hi;
          }
          const double eff = alpha[k] + med_ld[k];
          if (eff > max_eff)
            max_eff = eff;
        }
        if (all_finite && std::isfinite(max_eff)) {
          const double floor = cfg_.optim.det_homeostat_floor;
          const double rate = cfg_.optim.det_homeostat_rate;
          const double max_step = cfg_.optim.det_homeostat_max_step;
          bool any_nudged = false;
          double sum_alpha = 0.0;
          std::vector<double> nudges(K, 0.0);
          for (std::size_t k = 0; k < K; ++k) {
            const double u_k = (alpha[k] + med_ld[k]) - max_eff;
            if (u_k < floor) {
              nudges[k] = std::min(max_step, rate * (floor - u_k));
              alpha[k] += nudges[k];
              any_nudged = true;
            }
            sum_alpha += alpha[k];
          }
          const double mean_alpha = sum_alpha / static_cast<double>(K);
          if (any_nudged && std::isfinite(mean_alpha)) {
            const std::size_t P_cur = wf_->num_params();
            theta_.resize(P_cur);
            wf_->get_params(theta_.data());
            for (std::size_t k = 0; k < K; ++k) {
              theta_[lay.off_det_log_weights + k] = alpha[k] - mean_alpha;
            }
            wf_->set_params(theta_.data());

            auto sync_host_anchor = [&](std::vector<double>& anc) {
              if (anc.size() != P_cur)
                return;
              double s_anc = 0.0;
              for (std::size_t k = 0; k < K; ++k) {
                anc[lay.off_det_log_weights + k] += nudges[k];
                s_anc += anc[lay.off_det_log_weights + k];
              }
              const double m_anc = s_anc / static_cast<double>(K);
              if (std::isfinite(m_anc)) {
                for (std::size_t k = 0; k < K; ++k) {
                  anc[lay.off_det_log_weights + k] -= m_anc;
                }
              }
            };
            if (optb_->ekspring)
              sync_host_anchor(optb_->ekspring->state().anchor_params);
            else if (optb_->kspring)
              sync_host_anchor(optb_->kspring->state().anchor_params);
            else if (optb_->spring)
              sync_host_anchor(optb_->spring->state().anchor_params);

            if (ema_initialized_ && ema_params_.size() == P_cur) {
              double s_ema = 0.0;
              for (std::size_t k = 0; k < K; ++k)
                s_ema += ema_params_[lay.off_det_log_weights + k];
              const double m_ema = s_ema / static_cast<double>(K);
              if (std::isfinite(m_ema)) {
                for (std::size_t k = 0; k < K; ++k)
                  ema_params_[lay.off_det_log_weights + k] -= m_ema;
              }
            }
            sampler_state_.has_prev_log_psi = false;
          }
        }
      }
    }
  }

  // Optional evaluation parameter EMA (`optim.ema_decay` in `(0, 1)`, starting at `ema_start_step`):
  const std::int64_t ema_start_step =
      (cfg_.optim.ema_start_step >= 0) ? cfg_.optim.ema_start_step : (cfg_.optim.iterations / 2);
  if (cfg_.optim.ema_decay > 0.0 && t_ >= ema_start_step) {
    const std::size_t P = wf_->num_params();
    wf_->get_params(theta_.data());
    if (!ema_initialized_ || ema_params_.size() != P) {
      ema_params_ = theta_;
      ema_initialized_ = true;
    } else {
      const double dec = cfg_.optim.ema_decay;
      for (std::size_t j = 0; j < P; ++j) {
        ema_params_[j] = dec * ema_params_[j] + (1.0 - dec) * theta_[j];
      }
    }
    st.ema_energy = st.ewmean;
  }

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
            const core::ConstMatrixView R(walkers_.data() + w * walkers_.dim(1), ne, 3);
            if (spinor_wf_) {
              s2[w] = ham::eval_spinor_marginalized_s2(*spinor_wf_, R, arena);
            } else {
              s2[w] = ham::eval_s2_local(*wf, R, arena);
            }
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
          obs->eval_walker(*wf, core::ConstMatrixView(walkers_.data() + w * walkers_.dim(1), ne, 3), dst, arena);
        },
        pool_, opts_.num_threads);
    core::Tensor<double> mean_kk2({n_ops, 2}, true);
    const double inv_b = (B > 0) ? (1.0 / static_cast<double>(B)) : 0.0;
    for (std::size_t w = 0; w < B; ++w) {
      const double* row = per_walker.data() + w * (n_ops * 2);
      for (std::size_t i = 0; i < n_ops * 2; ++i)
        mean_kk2.data()[i] += inv_b * row[i];
    }
    const net::SymmetryStatsReport rep = obs->summarize(mean_kk2.matrix_view());
    st.symm_err = rep.max_err;
    st.symm_var = rep.max_var;
    st.symm_op_means.reserve(rep.ops.size());
    for (const auto& op : rep.ops)
      st.symm_op_means.push_back(op.mean);
  }

  evaluate_relativistic_observables(step_idx, st);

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
    if (callback && !callback(hist.back()))
      break;
  }
  if (ckpt_)
    ckpt_->save(make_checkpoint_payload());
  if (csv_)
    csv_->flush();
  return hist;
}

std::pair<double, double> Trainer::evaluate_energy() {
  initialize();
  compute_local_energies(static_cast<std::uint64_t>(t_) ^ 0xEEEEULL);
  double m = 0.0, v = 0.0;
  mean_var(el_re_, m, v);
  return {m, v};
}

ham::CoreHoleBatchSummary Trainer::evaluate_core_hole() {
  initialize();
  if (!core_hole_eval_) {
    throw std::logic_error("Trainer::evaluate_core_hole called when optim.core_hole.enabled == false");
  }
  compute_local_energies(static_cast<std::uint64_t>(t_) ^ 0xEEEEULL, /*include_penalties=*/true);
  return ham::summarize_core_hole_diagnostics(el_re_.data(), core_hole_n_re_.data(), core_hole_excl_.data(),
                                              walkers_.dim(0), last_core_hole_lam_);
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
    row.spin_pmove = st.spin_pmove;
    row.ema_energy = st.ema_energy;
    row.zora_d_ibp = st.zora_d_ibp;
    row.zora_d = st.zora_d;
    row.zora_scaled_energy = st.zora_scaled_energy;
    row.e_so = st.e_so;
    row.sz = st.sz;
    row.lz = st.lz;
    row.jz = st.jz;
    row.bp_sso = st.bp_sso;
    row.bp_soo = st.bp_soo;
    row.bp_so_2e = st.bp_so_2e;
    row.bp_mv = st.bp_mv;
    row.bp_d1 = st.bp_d1;
    row.bp_d2 = st.bp_d2;
    row.bp_ssc = st.bp_ssc;
    row.bp_oo = st.bp_oo;
    row.bp_total = st.bp_total;
    row.core_hole_e_h = st.core_hole_e_h;
    row.core_hole_n_chi = st.core_hole_n_chi;
    row.core_hole_var_e_h = st.core_hole_var_e_h;
    row.core_hole_var_lam_n = st.core_hole_var_lam_n;
    row.core_hole_max_chi_excl = st.core_hole_max_chi_excl;
    row.core_hole_lam = st.core_hole_lam;
    csv_->write_row(row, false);
  }
  if (opts_.verbose && opts_.print_every > 0 && st.step % opts_.print_every == 0) {
    std::printf("step %6lld | E = %+.6f | var = %.4e | ewm = %+.6f | pmove = %.3f | w = %.4f",
                static_cast<long long>(st.step), st.energy, st.variance, st.ewmean, st.pmove, st.mcmc_width);
    if (symm_penalty_)
      std::printf(" | spen = %.3e", st.symm_penalty);
    if (symm_obs_)
      std::printf(" | serr = %.3e | svar = %.3e", st.symm_err, st.symm_var);
    if (cfg_.observables.s2)
      std::printf(" | S2 = %.4f", st.s2);
    if (st.has_core_hole) {
      std::printf(" | n_chi = %+.4e | lam = %.1f | excl = %.2e", st.core_hole_n_chi, st.core_hole_lam,
                  st.core_hole_max_chi_excl);
    }
    std::printf(" | %7.1f ms (mcmc %.1f, E_L %.1f, opt %.1f)\n", st.step_time_ms, st.mcmc_time_ms, st.energy_time_ms,
                st.update_time_ms);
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
    for (int i = 0; i < iters; ++i)
      fn();
    return ms_since(t0) / iters;
  };

  rep.log_psi_ms = time_it([&] {
    core::parallel_for_walkers(
        B, 1, 1,
        [&](std::size_t w, core::Arena& arena, core::PCG64&) {
          const core::ConstMatrixView R(walkers_.data() + w * walkers_.dim(1), rows, 3);
          sink[w] = spinor_wf_
                        ? spinor_wf_->eval_log_psi_with_spins(R, walker_spins_.matrix_view().row_ptr(w), arena).log_abs
                        : swf->eval_log_psi(R, arena).log_abs;
        },
        pool_, opts_.num_threads);
  });
  rep.local_energy_ms = time_it([&] { compute_local_energies(static_cast<std::uint64_t>(t_), has_local_penalties()); });

  const std::size_t P = opt_wf_->num_params();
  const int nthr = rep.num_threads;
  std::vector<std::vector<double>> tl(static_cast<std::size_t>(nthr), std::vector<double>(P, 0.0));
  std::vector<std::vector<double>> tl_im(spinor_wf_ ? static_cast<std::size_t>(nthr) : 0,
                                         std::vector<double>(spinor_wf_ ? P : 0, 0.0));
  const Wavefunction* owf = opt_wf_.get();
  rep.param_grad_ms = time_it([&] {
    core::parallel_for_walkers(
        B, 1, 1,
        [&](std::size_t w, core::Arena& arena, core::PCG64&) {
          const std::size_t tid = static_cast<std::size_t>(core::thread_id()) % tl.size();
          const core::ConstMatrixView R(walkers_.data() + w * walkers_.dim(1), rows, 3);
          if (spinor_wf_) {
            spinor_wf_->eval_param_grad_with_spins(R, walker_spins_.matrix_view().row_ptr(w), tl[tid].data(),
                                                   tl_im[tid].data(), arena, nullptr);
          } else {
            owf->eval_param_grad(R, tl[tid].data(), nullptr, arena, nullptr);
          }
        },
        pool_, opts_.num_threads);
  });

  const core::Tensor<double> saved_walkers = walkers_;
  const core::Tensor<double> saved_spins = walker_spins_;
  rep.mcmc_ms = time_it([&] { run_mcmc(0xBE7C4ULL, nullptr); });
  walkers_ = saved_walkers;
  walker_spins_ = saved_spins;

  const bool verbose = opts_.verbose;
  opts_.verbose = false;
  std::vector<double> saved_theta(P, 0.0);
  wf_->get_params(saved_theta.data());
  // Keep pending restore burn-in / curvature warmup out of the timed `step()` and for the real run.
  const int saved_pending_burn_in = pending_restore_burn_in_;
  const int saved_pending_warmup = pending_restore_warmup_steps_;
  pending_restore_burn_in_ = 0;
  pending_restore_warmup_steps_ = 0;
  rep.train_step_ms = time_it([&] { step(); });
  pending_restore_burn_in_ = saved_pending_burn_in;
  pending_restore_warmup_steps_ = saved_pending_warmup;
  wf_->set_params(saved_theta.data());
  opts_.verbose = verbose;
  return rep;
}

// =============================================================================
// Full S x S Multi-State Energy Matrix Evaluation & Eigenvalue Diagonalization
// =============================================================================

MultiStateEnergyMatrixReport finalize_energy_matrix_report(std::size_t num_states,
                                                           std::size_t total_samples,
                                                           std::size_t valid_samples,
                                                           int num_sweeps,
                                                           double trace_variance,
                                                           double mean_pmove,
                                                           bool used_ema_params,
                                                           bool promoted_fp64,
                                                           const std::vector<std::vector<double>>& block_mat_sums,
                                                           const std::vector<double>& block_weights) {
  MultiStateEnergyMatrixReport rep;
  const std::size_t S = num_states;
  const std::size_t SS = S * S;
  rep.num_states = S;
  rep.num_samples = total_samples;
  rep.num_valid_samples = valid_samples;
  rep.num_sweeps = num_sweeps;
  rep.trace_variance = trace_variance;
  rep.mean_pmove = mean_pmove;
  rep.used_ema_params = used_ema_params;
  rep.promoted_fp64 = promoted_fp64;
  rep.energy_matrix.resize({S, S}, true);
  rep.energy_matrix_se.resize({S, S}, true);
  rep.diag_energies.assign(S, 0.0);
  rep.eigenvalues_re.assign(S, 0.0);
  rep.eigenvalues_im.assign(S, 0.0);
  rep.eigenvalues_se.assign(S, 0.0);
  rep.excitation_energies.assign(S, 0.0);
  rep.excitation_energies_se.assign(S, 0.0);
  rep.eigenvectors_re.resize({S, S}, true);
  rep.eigenvectors_im.resize({S, S}, true);
  if (S == 0)
    return rep;

  std::vector<std::size_t> active_blocks;
  active_blocks.reserve(block_weights.size());
  std::vector<double> total_mat_sum(SS, 0.0);
  double total_w = 0.0;
  for (std::size_t m = 0; m < block_weights.size(); ++m) {
    if (m < block_mat_sums.size() && block_mat_sums[m].size() == SS && block_weights[m] > 0.0 &&
        std::isfinite(block_weights[m])) {
      active_blocks.push_back(m);
      total_w += block_weights[m];
      for (std::size_t idx = 0; idx < SS; ++idx) {
        total_mat_sum[idx] += block_mat_sums[m][idx];
      }
    }
  }
  if (active_blocks.empty() || total_w <= 0.0) {
    rep.eig_info = -1;
    return rep;
  }

  for (std::size_t r = 0; r < S; ++r) {
    for (std::size_t c = 0; c < S; ++c) {
      rep.energy_matrix(r, c) = total_mat_sum[r * S + c] / total_w;
    }
    rep.diag_energies[r] = rep.energy_matrix(r, r);
    rep.trace_energy += rep.energy_matrix(r, r);
  }
  double asym_sq = 0.0;
  for (std::size_t r = 0; r < S; ++r) {
    for (std::size_t c = 0; c < S; ++c) {
      const double diff = rep.energy_matrix(r, c) - rep.energy_matrix(c, r);
      asym_sq += diff * diff;
    }
  }
  rep.asymmetry_norm = std::sqrt(asym_sq);

  const core::linalg::RealEigResult eig = core::linalg::eig_real(rep.energy_matrix.matrix_view());
  rep.eig_info = eig.info;
  if (eig.info == 0) {
    rep.eigenvalues_re = eig.eigvals_re;
    rep.eigenvalues_im = eig.eigvals_im;
    rep.eigenvectors_re = eig.eigvecs_re;
    rep.eigenvectors_im = eig.eigvecs_im;
    for (std::size_t s = 0; s < S; ++s) {
      rep.max_imag_eigval = std::max(rep.max_imag_eigval, std::abs(eig.eigvals_im[s]));
      rep.excitation_energies[s] = eig.eigvals_re[s] - eig.eigvals_re[0];
    }
  }

  // Leave-one-block-out jackknife standard errors across active blocks (`M >= 2`).
  const std::size_t M = active_blocks.size();
  if (M >= 2) {
    std::vector<std::vector<double>> loo_mat;
    std::vector<double> loo_tr;
    std::vector<std::vector<double>> loo_lam;
    std::vector<std::vector<double>> loo_gap;
    loo_mat.reserve(M);
    loo_tr.reserve(M);
    loo_lam.reserve(M);
    loo_gap.reserve(M);

    core::Tensor<double> E_loo({S, S}, false);
    for (std::size_t idx_b = 0; idx_b < M; ++idx_b) {
      const std::size_t m = active_blocks[idx_b];
      const double w_loo = total_w - block_weights[m];
      if (w_loo <= 0.0)
        continue;
      std::vector<double> em(SS, 0.0);
      double tr_l = 0.0;
      for (std::size_t r = 0; r < S; ++r) {
        for (std::size_t c = 0; c < S; ++c) {
          const double v = (total_mat_sum[r * S + c] - block_mat_sums[m][r * S + c]) / w_loo;
          E_loo(r, c) = v;
          em[r * S + c] = v;
        }
        tr_l += E_loo(r, r);
      }
      loo_mat.push_back(std::move(em));
      loo_tr.push_back(tr_l);
      const core::linalg::RealEigResult eig_l = core::linalg::eig_real(E_loo.matrix_view());
      if (eig_l.info == 0) {
        loo_lam.push_back(eig_l.eigvals_re);
        std::vector<double> g(S, 0.0);
        for (std::size_t s = 0; s < S; ++s)
          g[s] = eig_l.eigvals_re[s] - eig_l.eigvals_re[0];
        loo_gap.push_back(std::move(g));
      }
    }

    auto jackknife_se = [](const std::vector<double>& vals) -> double {
      const std::size_t n = vals.size();
      if (n < 2)
        return 0.0;
      double mean = 0.0;
      for (double v : vals)
        mean += v;
      mean /= static_cast<double>(n);
      double ss = 0.0;
      for (double v : vals) {
        const double d = v - mean;
        ss += d * d;
      }
      return std::sqrt((static_cast<double>(n - 1) / static_cast<double>(n)) * ss);
    };

    rep.trace_se = jackknife_se(loo_tr);
    if (loo_mat.size() >= 2) {
      std::vector<double> col(loo_mat.size());
      for (std::size_t r = 0; r < S; ++r) {
        for (std::size_t c = 0; c < S; ++c) {
          for (std::size_t g = 0; g < loo_mat.size(); ++g)
            col[g] = loo_mat[g][r * S + c];
          rep.energy_matrix_se(r, c) = jackknife_se(col);
        }
      }
    }
    if (loo_lam.size() >= 2) {
      std::vector<double> col(loo_lam.size());
      for (std::size_t s = 0; s < S; ++s) {
        for (std::size_t g = 0; g < loo_lam.size(); ++g)
          col[g] = loo_lam[g][s];
        rep.eigenvalues_se[s] = jackknife_se(col);
      }
    }
    if (loo_gap.size() >= 2) {
      std::vector<double> col(loo_gap.size());
      for (std::size_t s = 0; s < S; ++s) {
        for (std::size_t g = 0; g < loo_gap.size(); ++g)
          col[g] = loo_gap[g][s];
        rep.excitation_energies_se[s] = (s == 0) ? 0.0 : jackknife_se(col);
      }
    }
  }
  return rep;
}

MultiStateEnergyMatrixReport Trainer::evaluate_energy_matrix(int num_sweeps, int mcmc_steps_per_sweep, bool use_ema) {
  initialize();
  if (cfg_.system.states < 2) {
    throw std::invalid_argument("Trainer::evaluate_energy_matrix requires system.states >= 2");
  }
  if (num_sweeps < 1) {
    throw std::invalid_argument("Trainer::evaluate_energy_matrix requires num_sweeps >= 1");
  }
  const std::size_t S = num_states_;
  const std::size_t SS = S * S;
  const std::size_t B = walkers_.dim(0);
  const std::size_t ne = sys_.num_electrons();
  const std::size_t P = wf_->num_params();
  const bool use_ema_actual = use_ema && ema_initialized_ && ema_params_.size() == P && P > 0;

  // Save live walkers and parameters so evaluation has zero side effects on training state.
  core::Tensor<double> eval_walkers = walkers_;
  std::vector<double> saved_params(P, 0.0);
  if (P > 0)
    wf_->get_params(saved_params.data());
  struct ParamRestoreGuard {
    Wavefunction* wf = nullptr;
    const std::vector<double>* saved = nullptr;
    bool active = false;
    ~ParamRestoreGuard() noexcept {
      if (active && wf != nullptr && saved != nullptr && !saved->empty()) {
        wf->set_params(saved->data());
      }
    }
  } param_guard{wf_.get(), &saved_params, false};

  std::vector<double> is_weights(B, 1.0);
  if (use_ema_actual) {
    std::vector<double> lp_cur(B, 0.0);
    if (num_sweeps == 1) {
      const Wavefunction* swf = sample_wf_.get();
      core::parallel_for_walkers(
          B, opts_.seed ^ 0xE16E0ULL, static_cast<std::uint64_t>(t_),
          [&](std::size_t w, core::Arena& arena, core::PCG64&) {
            const core::ConstMatrixView X(eval_walkers.data() + w * eval_walkers.dim(1), S * ne, 3);
            const PsiVal pv = swf->eval_log_psi(X, arena);
            lp_cur[w] =
                (!pv.is_complex && pv.sign_or_phase == 0.0) ? -std::numeric_limits<double>::infinity() : pv.log_abs;
          },
          pool_, opts_.num_threads);
    }
    wf_->set_params(ema_params_.data());
    param_guard.active = true;
    if (num_sweeps == 1) {
      const Wavefunction* swf = sample_wf_.get();
      std::vector<double> lp_ema(B, 0.0);
      core::parallel_for_walkers(
          B, opts_.seed ^ 0xE16E1ULL, static_cast<std::uint64_t>(t_),
          [&](std::size_t w, core::Arena& arena, core::PCG64&) {
            const core::ConstMatrixView X(eval_walkers.data() + w * eval_walkers.dim(1), S * ne, 3);
            const PsiVal pv = swf->eval_log_psi(X, arena);
            lp_ema[w] =
                (!pv.is_complex && pv.sign_or_phase == 0.0) ? -std::numeric_limits<double>::infinity() : pv.log_abs;
          },
          pool_, opts_.num_threads);
      double max_lr = -std::numeric_limits<double>::infinity();
      for (std::size_t w = 0; w < B; ++w) {
        if (std::isfinite(lp_cur[w]) && std::isfinite(lp_ema[w])) {
          max_lr = std::max(max_lr, 2.0 * (lp_ema[w] - lp_cur[w]));
        }
      }
      for (std::size_t w = 0; w < B; ++w) {
        if (std::isfinite(lp_cur[w]) && std::isfinite(lp_ema[w]) && std::isfinite(max_lr)) {
          const double d = std::clamp(2.0 * (lp_ema[w] - lp_cur[w]) - max_lr, -60.0, 0.0);
          is_weights[w] = std::exp(d);
        } else {
          is_weights[w] = 0.0;
        }
      }
    }
  }

  const std::size_t num_blocks =
      (num_sweeps >= 2) ? static_cast<std::size_t>(num_sweeps) : std::min<std::size_t>(B, 32);
  std::vector<std::vector<double>> block_mat_sums(num_blocks, std::vector<double>(SS, 0.0));
  std::vector<double> block_weights(num_blocks, 0.0);

  const int eval_steps = (mcmc_steps_per_sweep >= 0) ? mcmc_steps_per_sweep : cfg_.mcmc.steps;
  vmc::LegacyMcmcConfig eval_legacy_cfg;
  eval_legacy_cfg.steps = std::max(1, eval_steps);
  eval_legacy_cfg.blocks = 1;
  eval_legacy_cfg.scale_by_nuclear_distance = cfg_.mcmc.scale_by_nuclear_distance;
  const double eval_width = mcmc_width();

  std::size_t total_samples = 0;
  std::size_t valid_samples = 0;
  double tr_w_sum = 0.0;
  double tr_sum = 0.0;
  double tr_sq_sum = 0.0;
  double pmove_sum = 0.0;
  int pmove_cnt = 0;

  std::vector<double> sweep_mats(B * SS, 0.0);
  std::vector<double> sweep_tr(B, 0.0);
  std::vector<std::uint8_t> sweep_valid(B, 0);

  const ham::LocalEnergyEvaluator* h = ham_.get();
  const Wavefunction* base = wf_.get();

  for (int sw = 0; sw < num_sweeps; ++sw) {
    if ((sw > 0 || (use_ema_actual && num_sweeps > 1)) && eval_steps > 0) {
      const double pm = vmc::legacy_mcmc_step(*sample_wf_, eval_walkers.matrix_view(), eval_width, eval_legacy_cfg,
                                              opts_.seed ^ 0xE16E5ULL,
                                              static_cast<std::uint64_t>(t_) + static_cast<std::uint64_t>(sw), pool_);
      pmove_sum += pm;
      ++pmove_cnt;
    }

    core::parallel_for_walkers(
        B, opts_.seed ^ 0xE16EAULL, static_cast<std::uint64_t>(t_) + static_cast<std::uint64_t>(sw),
        [&](std::size_t w, core::Arena& arena, core::PCG64& rng) {
          const core::ConstMatrixView X(eval_walkers.data() + w * eval_walkers.dim(1), S * ne, 3);
          ham::MultiStateEnergyResult res;
          h->eval_walker_multistate(*base, X, rng, arena, res);
          bool ok = std::isfinite(res.trace_re) && res.E_re.size() == SS;
          if (ok) {
            for (std::size_t idx = 0; idx < SS; ++idx) {
              if (!std::isfinite(res.E_re.data()[idx])) {
                ok = false;
                break;
              }
            }
          }
          sweep_valid[w] = ok ? 1 : 0;
          if (ok) {
            sweep_tr[w] = res.trace_re;
            std::memcpy(sweep_mats.data() + w * SS, res.E_re.data(), SS * sizeof(double));
          }
        },
        pool_, opts_.num_threads);

    total_samples += B;
    for (std::size_t w = 0; w < B; ++w) {
      if (!sweep_valid[w])
        continue;
      const double wt = (num_sweeps == 1) ? is_weights[w] : 1.0;
      if (wt <= 0.0 || !std::isfinite(wt))
        continue;
      ++valid_samples;
      const std::size_t blk = (num_sweeps >= 2) ? static_cast<std::size_t>(sw) : ((w * num_blocks) / B);
      block_weights[blk] += wt;
      for (std::size_t idx = 0; idx < SS; ++idx) {
        block_mat_sums[blk][idx] += wt * sweep_mats[w * SS + idx];
      }
      tr_w_sum += wt;
      tr_sum += wt * sweep_tr[w];
      tr_sq_sum += wt * sweep_tr[w] * sweep_tr[w];
    }
  }

  double trace_var = 0.0;
  if (tr_w_sum > 0.0) {
    const double mean_tr = tr_sum / tr_w_sum;
    trace_var = std::max(0.0, tr_sq_sum / tr_w_sum - mean_tr * mean_tr);
  }
  const double mean_pm = (pmove_cnt > 0) ? (pmove_sum / static_cast<double>(pmove_cnt)) : 0.0;
  return finalize_energy_matrix_report(S, total_samples, valid_samples, num_sweeps, trace_var, mean_pm, use_ema_actual,
                                       /*promoted_fp64=*/false, block_mat_sums, block_weights);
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
  if (!walker_spins_.empty() && walker_spins_.dim(0) == B && walker_spins_.dim(1) == ne_tot) {
    p.spins = walker_spins_;
  } else {
    p.spins.resize({B, ne_tot}, false);
    const std::vector<double> spins = sys_.canonical_spins();
    for (std::size_t b = 0; b < B; ++b) {
      for (std::size_t i = 0; i < ne_tot; ++i)
        p.spins(b, i) = spins[i % spins.size()];
    }
  }
  if (ema_initialized_ && !ema_params_.empty()) {
    core::Tensor<double> ema_t({ema_params_.size()}, false);
    std::copy(ema_params_.begin(), ema_params_.end(), ema_t.data());
    p.extra_tensors["ema_params"] = std::move(ema_t);
  }
  p.atoms = sys_.atom_coords_tensor();
  p.charges = sys_.atom_charges();
  p.params.assign(wf_->num_params(), 0.0);
  wf_->get_params(p.params.data());
  p.mcmc_width = mcmc_width();
  p.optimizer_type = optb_ ? optb_->type : "none";
  p.sampler_kernel = lower(cfg_.mcmc.kernel);
  auto put = [&p](const std::string& name, const std::vector<double>& v) {
    if (v.empty())
      return;
    core::Tensor<double> t({v.size()}, false);
    std::copy(v.begin(), v.end(), t.data());
    p.opt_tensors[name] = std::move(t);
  };
  if (optb_) {
    if (optb_->adam) {
      put("adam_mu", optb_->adam->state().mu);
      put("adam_nu", optb_->adam->state().nu);
    }
    if (optb_->lamb) {
      put("adam_mu", optb_->lamb->state().mu);
      put("adam_nu", optb_->lamb->state().nu);
    }
    if (optb_->kfac)
      put("kfac_velocity", optb_->kfac->velocities());
    if (optb_->spring) {
      put("spring_phi", optb_->spring->state().phi);
      put("spring_diag", optb_->spring->state().diag_fisher_ema);
    }
    if (optb_->kspring)
      put("kspring_velocity", optb_->kspring->state().velocity);
    if (optb_->ekspring) {
      put("ekspring_velocity", optb_->ekspring->state().velocity);
      put("ekspring_kfac_diag", optb_->ekspring->state().kfac_diag);
      put("ekspring_diag_ema", optb_->ekspring->state().ekfac_diag_ema);
      core::Tensor<double> es({1}, false);
      es[0] = static_cast<double>(optb_->ekspring->state().ekfac_step);
      p.opt_tensors["ekspring_ekfac_step"] = std::move(es);
      if (optb_->ekspring->config().centered_marginal_kfac) {
        core::Tensor<double> ckm({1}, false);
        ckm[0] = 1.0;
        p.opt_tensors["ekspring_ck_mode"] = std::move(ckm);
      }
      const double anc_val = optb_->ekspring->state().adaptive_nc;
      if (anc_val > 0.0 && std::isfinite(anc_val)) {
        core::Tensor<double> anc({1}, false);
        anc[0] = anc_val;
        p.opt_tensors["ekspring_adaptive_nc"] = std::move(anc);
      }
    }
    core::Tensor<double> sc({1}, false);
    sc[0] = static_cast<double>(t_);
    p.opt_tensors["opt_step"] = std::move(sc);
  }
  return p;
}

std::string Trainer::save_checkpoint(const std::string& dir) {
  initialize();
  const std::string d =
      dir.empty() ? (save_dir_.empty() ? opt::ensure_save_directory("") : save_dir_) : opt::ensure_save_directory(dir);
  const opt::CheckpointPayload p = make_checkpoint_payload();
  const std::string path = opt::format_checkpoint_filename(d, p.step);
  opt::save_checkpoint_npz(path, p);
  return path;
}

bool Trainer::restore_checkpoint(const std::string& npz_path) {
  if (!wf_ || !optb_) {
    throw std::logic_error("restore_checkpoint requires an initialized Trainer");
  }
  const opt::RestoreOutcome r =
      opt::load_checkpoint_npz(npz_path, cfg_.batch_size, optb_->type, wf_->num_params(), lower(cfg_.mcmc.kernel));
  if (!r.restored)
    return false;
  const auto& p = r.payload;
  if (p.params.size() != wf_->num_params()) {
    throw std::runtime_error("Checkpoint parameter count mismatch: " + npz_path);
  }
  wf_->set_params(p.params.data());
  theta_ = p.params;
  if (p.positions.rank() == 2 && p.positions.dim(1) == walkers_.dim(1) && p.positions.dim(0) == walkers_.dim(0)) {
    walkers_ = p.positions;
  }
  if (p.spins.rank() == 2 && p.spins.dim(0) == walker_spins_.dim(0) && p.spins.dim(1) == walker_spins_.dim(1)) {
    walker_spins_ = p.spins;
  }
  if (auto it_ema = p.extra_tensors.find("ema_params");
      it_ema != p.extra_tensors.end() && it_ema->second.size() == wf_->num_params()) {
    ema_params_.assign(it_ema->second.data(), it_ema->second.data() + it_ema->second.size());
    ema_initialized_ = true;
  }
  legacy_width_ = p.mcmc_width;
  sampler_state_.width = p.mcmc_width;
  has_good_snapshot_ = false;
  last_good_step_ = -1;
  good_var_ema_ = 0.0;
  if (optb_->ekspring) {
    optb_->ekspring->flush_ring();
  }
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
    if (optb_->adam) {
      get("adam_mu", optb_->adam->state().mu);
      get("adam_nu", optb_->adam->state().nu);
      optb_->adam->state().step = opt_step;
    }
    if (optb_->lamb) {
      get("adam_mu", optb_->lamb->state().mu);
      get("adam_nu", optb_->lamb->state().nu);
      optb_->lamb->state().step = opt_step;
    }
    if (optb_->kfac) {
      get("kfac_velocity", optb_->kfac->velocities());
      optb_->kfac->set_step_count(opt_step);
    }
    if (optb_->spring) {
      get("spring_phi", optb_->spring->state().phi);
      get("spring_diag", optb_->spring->state().diag_fisher_ema);
      optb_->spring->state().step = opt_step;
    }
    if (optb_->kspring) {
      get("kspring_velocity", optb_->kspring->state().velocity);
      optb_->kspring->state().step = opt_step;
    }
    if (optb_->ekspring) {
      auto& st = optb_->ekspring->state();
      get("ekspring_velocity", st.velocity);
      get("ekspring_kfac_diag", st.kfac_diag);
      get("ekspring_diag_ema", st.ekfac_diag_ema);
      if (auto it = p.opt_tensors.find("ekspring_ekfac_step"); it != p.opt_tensors.end() && it->second.size() == 1) {
        st.ekfac_step = static_cast<std::int64_t>(it->second[0]);
      }
      const bool ck_saved =
          (p.opt_tensors.find("ekspring_ck_mode") != p.opt_tensors.end() &&
           p.opt_tensors.at("ekspring_ck_mode").size() == 1 && p.opt_tensors.at("ekspring_ck_mode")[0] > 0.5);
      if (optb_->ekspring->config().centered_marginal_kfac != ck_saved) {
        std::fill(st.kfac_diag.begin(), st.kfac_diag.end(), 0.0);
        std::fill(st.ekfac_diag_ema.begin(), st.ekfac_diag_ema.end(), 0.0);
        st.ekfac_step = 0;
      }
      if (auto it = p.opt_tensors.find("ekspring_adaptive_nc");
          it != p.opt_tensors.end() && it->second.size() == 1 && std::isfinite(it->second[0]) && it->second[0] > 0.0) {
        st.adaptive_nc = it->second[0];
      }
      st.step = opt_step;
      optb_->ekspring->flush_ring();
    }
  }
  const bool has_kfac_curv = (!spinor_wf_) && optb_ && (optb_->kfac || optb_->kspring || optb_->ekspring);
  pending_restore_burn_in_ = (cfg_.mcmc.restore_burn_in > 0)
                                 ? cfg_.mcmc.restore_burn_in
                                 : ((cfg_.mcmc.restore_burn_in < 0 && !r.sampler_compatible) ? 30 : 0);
  pending_restore_warmup_steps_ =
      (cfg_.optim.restore_warmup_steps > 0)
          ? (has_kfac_curv ? cfg_.optim.restore_warmup_steps : 0)
          : ((cfg_.optim.restore_warmup_steps < 0 && !r.opt_state_compatible && has_kfac_curv) ? 10 : 0);
  if (opts_.verbose) {
    std::printf("[trainer] restored %s (t_init = %lld, opt_state %s, sampler %s%s)\n", npz_path.c_str(),
                static_cast<long long>(t_), r.opt_state_compatible ? "restored" : "reset",
                r.sampler_compatible ? "matched" : "switched",
                (pending_restore_burn_in_ > 0 || pending_restore_warmup_steps_ > 0)
                    ? (", queued burn_in=" + std::to_string(pending_restore_burn_in_) +
                       " warmup=" + std::to_string(pending_restore_warmup_steps_))
                          .c_str()
                    : "");
  }
  return true;
}

// =============================================================================
// ST-VMC Symmetry Config Builders (shared by CPU Trainer & CUDA GpuTrainer)
// =============================================================================

std::vector<net::SymmetryTerm> build_symmetry_projection_terms(const opt::SymmetrySubConfig& sc) {
  const std::string g = lower(sc.group);
  const char primary =
      sc.primary_axis.empty() ? 'y' : static_cast<char>(std::tolower(static_cast<unsigned char>(sc.primary_axis[0])));
  if (g == "c3") {
    const char sector =
        sc.irrep.empty() ? 'A' : static_cast<char>(std::toupper(static_cast<unsigned char>(sc.irrep[0])));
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
  throw std::invalid_argument("symmetry_projection.group must be 'c3', 'd6h', 'mirror', or 'inversion' (got '" +
                              sc.group + "')");
}

std::vector<net::SymmetryOp> build_symmetry_ops(const opt::SymmetrySubConfig& sc, double default_weight) {
  constexpr double kPi = 3.14159265358979323846264338327950288;
  const std::string g = lower(sc.group);
  const double w = (sc.weight > 0.0) ? sc.weight : default_weight;
  const char primary =
      sc.primary_axis.empty() ? 'y' : static_cast<char>(std::tolower(static_cast<unsigned char>(sc.primary_axis[0])));
  std::vector<net::SymmetryOp> ops;

  if (g == "d6h" || g == "benzene") {
    ops = net::benzene_d6h_ops(sc.irrep, primary, sc.component, sc.include_inversion, sc.use_c3_only, w);
  } else if (g == "c3") {
    double tgt = sc.target;
    if (!sc.irrep.empty()) {
      const char c0 = static_cast<char>(std::toupper(static_cast<unsigned char>(sc.irrep[0])));
      if (c0 == 'A')
        tgt = 1.0;
      else if (c0 == 'E')
        tgt = -0.5;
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
    if (w_so3 > 0.0)
      ops.push_back(net::make_random_so3_op(w_so3));
    return ops;
  } else if (!g.empty()) {
    throw std::invalid_argument(
        "symmetry.group must be 'd6h', 'c3', 'mirror', 'inversion', 'rotation', or 'so3' (got '" + sc.group + "')");
  }

  if (sc.random_so3_weight > 0.0) {
    ops.push_back(net::make_random_so3_op(sc.random_so3_weight));
  }
  return ops;
}

opt::SymmetrySubConfig resolve_symmetry_observable_config(const opt::FermiNetConfig& cfg) {
  const auto& obs = cfg.observables.symmetry;
  if (!obs.group.empty() || obs.random_so3_weight > 0.0)
    return obs;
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
  if (n == "h2")
    return opt::presets::make_diatomic("H", "H", 1.4);
  if (n == "lih")
    return opt::presets::make_diatomic("Li", "H", 3.015);
  if (n == "n2")
    return opt::presets::make_diatomic("N", "N", 2.074);
  if (n == "ch4")
    return opt::presets::make_ch4();
  if (n == "h4")
    return opt::presets::make_h4();
  if (n == "benzene") {
    opt::FermiNetConfig c = opt::presets::make_benzene(/*num_states=*/0);
    c.config_module = "ferminet.configs.benzene";
    return c;
  }
  if (n == "c_ccecp" || n == "c-ccecp") {
    opt::FermiNetConfig c = opt::presets::make_atom("C");
    c.system.ecp = "ccecp";
    return c;
  }
  if (n == "he_zora" || n == "he-zora") {
    opt::FermiNetConfig c = opt::presets::make_atom("He");
    opt::presets::apply_psiformer_preset(c);
    opt::presets::apply_spring_preset(c, 1);
    c.system.relativistic.hamiltonian = "zora";
    c.system.relativistic.zora_potential = "atomic";
    c.observables.zora_scaled = true;
    return c;
  }
  if (n == "ne_zora" || n == "ne-zora") {
    opt::FermiNetConfig c = opt::presets::make_atom("Ne");
    opt::presets::apply_psiformer_preset(c);
    opt::presets::apply_spring_preset(c, 1);
    c.system.relativistic.hamiltonian = "zora";
    c.system.relativistic.zora_potential = "atomic";
    c.observables.zora_scaled = true;
    return c;
  }
  if (n == "b_zora_so" || n == "b-zora-so") {
    opt::FermiNetConfig c = opt::presets::make_atom("B");
    opt::presets::apply_psiformer_preset(c);
    opt::presets::apply_spring_preset(c, 1);
    c.system.relativistic.hamiltonian = "zora_so";
    c.system.relativistic.zora_potential = "atomic";
    c.system.relativistic.so_screening = "boettger";
    c.observables.spin_orbit = true;
    c.observables.zora_scaled = true;
    return c;
  }
  if (n == "ne_zora_so" || n == "ne-zora-so") {
    opt::FermiNetConfig c = opt::presets::make_atom("Ne");
    opt::presets::apply_psiformer_preset(c);
    opt::presets::apply_spring_preset(c, 1);
    c.system.relativistic.hamiltonian = "zora_so";
    c.system.relativistic.zora_potential = "atomic";
    c.system.relativistic.so_screening = "boettger";
    c.observables.spin_orbit = true;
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
