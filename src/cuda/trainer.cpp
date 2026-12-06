#include "ferminet/cuda/trainer.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>

#include "ferminet/core/rng.hpp"
#include "ferminet/ham/hamiltonian.hpp"
#include "ferminet/net/ferminet.hpp"
#include "ferminet/net/nodusformer.hpp"
#include "ferminet/net/psiformer.hpp"
#include "ferminet/opt/checkpoint.hpp"
#include "ferminet/opt/stats.hpp"

#if __has_include("ferminet/ham/hf.hpp")
#include "ferminet/ham/hf.hpp"
#define FERMINET_CUDA_TRAIN_HAS_HF 1
#endif

namespace ferminet::cuda {

namespace {

using Clock = std::chrono::steady_clock;

double ms_since(Clock::time_point t0) {
  return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

std::string lower(std::string s) {
  for (auto& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  return s;
}

MatmulPrecision to_matmul_precision(CudaPrecision p) noexcept {
  switch (p) {
    case CudaPrecision::kFp32:
    case CudaPrecision::kFp64:
      return MatmulPrecision::kPedanticFp32;
    case CudaPrecision::kTf32:
      return MatmulPrecision::kTensorTf32;
  }
  return MatmulPrecision::kPedanticFp32;
}

net::EnvelopeKind parse_envelope_kind(const std::string& name, bool pbc) {
  const std::string n = lower(name);
  if (n == "isotropic" || n.empty()) {
    return pbc ? net::EnvelopeKind::kPbcMultiwave : net::EnvelopeKind::kIsotropic;
  }
  if (n == "diagonal") return net::EnvelopeKind::kDiagonal;
  if (n == "full") return net::EnvelopeKind::kFull;
  if (n == "bottleneck") return net::EnvelopeKind::kBottleneck;
  if (n == "null") return net::EnvelopeKind::kNull;
  if (n == "sto") return net::EnvelopeKind::kSto;
  if (n == "sto_poly") return net::EnvelopeKind::kStoPoly;
  if (n == "multiwave") return net::EnvelopeKind::kPbcMultiwave;
  throw std::invalid_argument("Unknown network.envelope: " + name);
}

vmc::SamplerKernel parse_sampler_kernel(const std::string& k) {
  const std::string n = lower(k);
  if (n == "rwmh" || n == "legacy") return vmc::SamplerKernel::kRwmh;
  if (n == "multiscale_rwmh") return vmc::SamplerKernel::kMultiscaleRwmh;
  if (n == "unr_mala") return vmc::SamplerKernel::kUnrMala;
  if (n == "unr_ghmc") return vmc::SamplerKernel::kUnrGhmc;
  if (n == "single_electron") return vmc::SamplerKernel::kSingleElectron;
  if (n == "hybrid") return vmc::SamplerKernel::kHybrid;
  throw std::invalid_argument("Unknown mcmc.kernel: " + k);
}

vmc::AdaptMode parse_adapt_mode(const std::string& m) {
  const std::string n = lower(m);
  if (n == "robbins_monro") return vmc::AdaptMode::kRobbinsMonro;
  if (n == "legacy") return vmc::AdaptMode::kLegacy;
  if (n == "none") return vmc::AdaptMode::kNone;
  return vmc::AdaptMode::kDualAveraging;
}

template <typename T>
std::vector<opt::GpuKfacBlockInput<T>> make_kfac_inputs(const DeviceKfacStats<T>& stats) {
  std::vector<opt::GpuKfacBlockInput<T>> out(stats.num_blocks());
  for (std::size_t i = 0; i < stats.num_blocks(); ++i) {
    const auto& bs = stats[i];
    auto& dst = out[i];
    dst.batch_scale = 1.0;  // `DeviceKfacStats` is already normalized by `1 / B` across chunks!
    if (bs.meta.kfac_type == ParamBlockType::QmcBlockedDense) {
      dst.sub_A.resize(bs.kron.size(), nullptr);
      dst.sub_G.resize(bs.kron.size(), nullptr);
      for (std::size_t j = 0; j < bs.kron.size(); ++j) {
        dst.sub_A[j] = bs.d_A_ptr(j);
        dst.sub_G[j] = bs.d_G_ptr(j);
      }
    } else if (!bs.kron.empty()) {
      dst.d_A = bs.d_A_ptr(0);
      dst.d_G = bs.d_G_ptr(0);
    }
    if (bs.has_diagonal()) {
      dst.d_diag = bs.d_diag.data();
    }
  }
  return out;
}

}  // namespace

CudaPrecision parse_cuda_precision(const std::string& s) {
  const std::string n = lower(s);
  if (n == "fp32" || n == "float32" || n == "f32" || n == "single") return CudaPrecision::kFp32;
  if (n == "fp64" || n == "float64" || n == "f64" || n == "double") return CudaPrecision::kFp64;
  if (n == "tf32" || n == "tensor32") return CudaPrecision::kTf32;
  throw std::invalid_argument("Unknown CUDA precision '" + s + "' (expected fp32, fp64, or tf32)");
}

const char* cuda_precision_name(CudaPrecision p) noexcept {
  switch (p) {
    case CudaPrecision::kFp32: return "fp32";
    case CudaPrecision::kFp64: return "fp64";
    case CudaPrecision::kTf32: return "tf32";
  }
  return "fp32";
}

// =============================================================================
// GpuTrainer<T>
// =============================================================================

template <typename T>
GpuTrainer<T>::GpuTrainer(ferminet::opt::FermiNetConfig cfg, GpuTrainerOptions opts)
    : cfg_(std::move(cfg)),
      opts_(opts),
      ctx_(opts.device_id, opts.arena_bytes, to_matmul_precision(opts.precision)) {
  cfg_.sync_subconfigs();
}

template <typename T>
GpuTrainer<T>::~GpuTrainer() = default;

template <typename T>
void GpuTrainer<T>::set_scf_spec(ham::ScfSpec spec) {
  scf_spec_ = std::move(spec);
  has_scf_spec_ = true;
}

template <typename T>
void GpuTrainer<T>::set_fde_spec(const ham::FDEPotentialSpec& spec) {
  if (initialized_) {
    throw std::logic_error("GpuTrainer::set_fde_spec must be called before initialize()");
  }
  spec.validate();
  fde_spec_ = spec;
}

template <typename T>
double GpuTrainer<T>::mcmc_width() const noexcept {
  return (lower(cfg_.mcmc.kernel) == "legacy") ? sampler_state_.legacy_width
                                               : sampler_state_.host.width;
}

template <typename T>
void GpuTrainer<T>::build_system_and_hamiltonian() {
  if (cfg_.system.states > 0) {
    throw std::invalid_argument(
        "GpuTrainer currently targets single-state VMC (system.states == 0); use CPU Trainer for multi-state ensembles");
  }
  if (cfg_.network.complex_output) {
    throw std::invalid_argument("GpuTrainer currently targets real wavefunctions (complex_output == false)");
  }
  if (cfg_.optim.objective != "vmc" || cfg_.optim.basis_anchor.enabled ||
      cfg_.optim.maxmin_anchor.enabled) {
    throw std::invalid_argument(
        "GpuTrainer supports standard VMC objective ('vmc' without anchors); use CPU Trainer for anchor/overlap/wqmc");
  }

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
  cpu_ham_ = std::make_unique<ham::LocalEnergyEvaluator>(sys_, hopts);
  sys_ = cpu_ham_->effective_system();
  ham_ = std::make_unique<GpuLocalEnergy<T>>(*cpu_ham_);
}

template <typename T>
void GpuTrainer<T>::build_wavefunction() {
  const auto& nc = cfg_.network;
  const bool pbc = sys_.pbc.enabled;

  net::FeatureLayerConfig feat;
  feat.kind = pbc ? net::FeatureLayerKind::kPbc : net::FeatureLayerKind::kStandard;
  feat.rescale_inputs = nc.rescale_inputs;

  net::EnvelopeConfig env;
  env.kind = parse_envelope_kind(nc.envelope, pbc);

  const std::string jas = lower(nc.jastrow);
  const std::string ntype = lower(nc.network_type);
  const bool psiformer = (ntype == "psiformer");
  const bool nodusformer = (ntype == "nodusformer" || ntype == "fast_psiformer_lowrank");
  net::JastrowKind jkind = net::JastrowKind::kNone;
  if (jas == "simple_ee" || (jas == "default" && (psiformer || nodusformer))) {
    jkind = net::JastrowKind::kSimpleEE;
  }

  if (nodusformer) {
    net::NodusFormerConfig nf;
    nf.determinants = static_cast<std::size_t>(nc.determinants);
    nf.states = 0;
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
    auto cpu_nf = std::make_shared<net::NodusFormerWavefunction>(sys_, nf, opts_.seed);
    cpu_wf_init_ = cpu_nf;
    wf_ = std::make_shared<GpuNodusFormer<T>>(ctx_, *cpu_nf);
  } else if (psiformer) {
    net::PsiformerConfig pc;
    pc.determinants = static_cast<std::size_t>(nc.determinants);
    pc.states = 0;
    pc.bias_orbitals = nc.bias_orbitals;
    pc.complex_output = false;
    pc.feature_layer = feat;
    pc.envelope = env;
    pc.jastrow = jkind;
    pc.num_layers = static_cast<std::size_t>(nc.psiformer.num_layers);
    pc.num_heads = static_cast<std::size_t>(nc.psiformer.num_heads);
    pc.heads_dim = static_cast<std::size_t>(nc.psiformer.heads_dim);
    pc.mlp_hidden_dims.assign(nc.psiformer.mlp_hidden_dims.begin(),
                              nc.psiformer.mlp_hidden_dims.end());
    pc.use_layer_norm = nc.psiformer.use_layer_norm;
    auto cpu_p = std::make_shared<net::PsiformerWavefunction>(sys_, pc, opts_.seed);
    cpu_wf_init_ = cpu_p;
    wf_ = std::make_shared<GpuPsiformer<T>>(ctx_, *cpu_p);
  } else {
    net::FermiNetConfig fc;
    fc.determinants = static_cast<std::size_t>(nc.determinants);
    fc.states = 0;
    fc.full_det = nc.full_det;
    fc.bias_orbitals = nc.bias_orbitals;
    fc.complex_output = false;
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
    auto cpu_f = std::make_shared<net::FermiNetWavefunction>(sys_, fc, opts_.seed);
    cpu_wf_init_ = cpu_f;
    wf_ = std::make_shared<GpuFermiNet<T>>(ctx_, *cpu_f);
  }

  // Scale internal auto-chunking conservatively with electron count so peak arena usage stays < 4 GiB:
  const std::size_t ne = sys_.num_electrons();
  const std::size_t jet_chunk = (ne >= 14) ? 128 : 256;
  const std::size_t vjp_chunk = (ne >= 14) ? 128 : 256;
  wf_->set_chunk_sizes(4096, jet_chunk, vjp_chunk);

  const auto& sp = nc.symmetry_projection;
  if (sp.enabled) {
    auto terms = train::build_symmetry_projection_terms(sp);
    if (opts_.verbose && !sys_.atoms.empty()) {
      for (const auto& t : terms) {
        if (!net::verify_nuclear_symmetry(sys_, t.matrix, sp.origin, 1e-3)) {
          std::printf("[gpu_trainer] WARNING: symmetry_projection transform breaks nuclear symmetry (check primary_axis/origin)\n");
          break;
        }
      }
    }
    wf_ = std::make_shared<GpuSymmetryProjectedWavefunction<T>>(std::move(wf_), std::move(terms),
                                                                sp.origin);
  }

  const GpuWavefunction<T>* wf_ptr = wf_.get();
  log_psi_fn_ = [wf_ptr](CudaContext& c, std::size_t b, const T* d_r, T* d_s, T* d_la) {
    wf_ptr->eval_log_psi_batch(c, b, d_r, d_s, d_la);
  };
  jet_fn_ = [wf_ptr](CudaContext& c, std::size_t b, const T* d_r, T* d_s, T* d_la, T* d_g, T* d_lap,
                     const T* d_chol) {
    wf_ptr->eval_jet_batch(c, b, d_r, d_s, d_la, d_g, d_lap, d_chol);
  };
}

template <typename T>
void GpuTrainer<T>::build_symmetry_and_observables() {
  symm_penalty_.reset();
  symm_obs_.reset();
  s2_eval_.reset();

  const auto& os = cfg_.optim.symmetry;
  if (os.enabled) {
    auto ops = train::build_symmetry_ops(os, /*default_weight=*/1.0);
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
          std::printf("[gpu_trainer] WARNING: optim.symmetry transform breaks nuclear symmetry (check primary_axis/origin)\n");
        }
      }
      symm_penalty_ = std::make_unique<GpuSymmetryPenalty<T>>(std::move(ops), os.origin,
                                                              os.log_ratio_clip);
    }
  }

  if (cfg_.observables.symmetry.enabled) {
    const auto eff = train::resolve_symmetry_observable_config(cfg_);
    auto obs_ops = train::build_symmetry_ops(eff, /*default_weight=*/1.0);
    if (!obs_ops.empty()) {
      auto eval = std::make_unique<GpuSymmetryObservable<T>>(std::move(obs_ops), eff.origin,
                                                             eff.log_ratio_clip);
      if (eval->num_static_ops() > 0) symm_obs_ = std::move(eval);
    }
  }

  if (cfg_.optim.spin_energy != 0.0 || cfg_.observables.s2) {
    s2_eval_ = std::make_unique<GpuS2Evaluator<T>>(sys_);
  }
}

template <typename T>
void GpuTrainer<T>::build_sampler_and_loss() {
  const auto& mc = cfg_.mcmc;
  GpuSamplerOptions sopts;
  const bool is_legacy = (lower(mc.kernel) == "legacy");
  if (is_legacy) {
    sopts.sampler.kernel = vmc::SamplerKernel::kRwmh;
    sopts.sampler.steps = mc.steps;
    sopts.sampler.blocks = mc.blocks;
    sopts.sampler.adapt_mode = vmc::AdaptMode::kLegacy;
    sopts.legacy_harmonic_scale = mc.scale_by_nuclear_distance;
    sopts.legacy_padded_blocks = true;
    sopts.legacy_adapt_frequency = mc.adapt_frequency;
  } else {
    sopts.sampler.kernel = parse_sampler_kernel(mc.kernel);
    sopts.sampler.steps = mc.steps;
    sopts.sampler.blocks = mc.blocks;
    sopts.sampler.scale.use_nuclear_scale =
        (lower(mc.scale_mode) != "none") && !sys_.atoms.empty();
    const std::string sm = lower(mc.scale_mode);
    sopts.sampler.scale.scale_mode = (sm == "min")        ? vmc::ScaleMode::kMin
                                     : (sm == "harmonic") ? vmc::ScaleMode::kHarmonic
                                                          : vmc::ScaleMode::kSoftmin;
    sopts.sampler.unr_use_barker = (lower(mc.drift_damping) == "barker");
    sopts.sampler.unr_max_global_drift_norm = mc.max_drift_norm;
    sopts.sampler.unr_momentum_persistence = mc.momentum_persistence;
    sopts.sampler.unr_metric_drift = mc.metric_drift;
    if (mc.single_electron_steps > 0) {
      sopts.sampler.single_electron_sweeps = mc.single_electron_steps;
    }
    sopts.sampler.single_electron_trials = std::max(1, mc.mtm_trials);
    sopts.sampler.adapt_mode = parse_adapt_mode(mc.adapt_mode);
    sopts.sampler.target_pmove = mc.target_acceptance;
  }

  sampler_ = std::make_unique<GpuSampler<T>>(sys_, sopts);
  sampler_state_.init(cfg_.batch_size, sys_.coord_dim(), mc.move_width, 0.0,
                      sampler_->effective_target_pmove());

  GpuLossClipConfig lcfg;
  lcfg.clip_local_energy = cfg_.optim.clip_local_energy;
  lcfg.clip_from_median = cfg_.optim.clip_median;
  lcfg.center_at_clipped_energy = cfg_.optim.center_at_clip;
  clipper_ = std::make_unique<GpuLossClipper<T>>(lcfg);
}

template <typename T>
void GpuTrainer<T>::build_optimizer() {
  const auto& oc = cfg_.optim;
  opt_type_ = lower(oc.optimizer);
  const std::size_t B = cfg_.batch_size;
  const std::size_t D = sys_.coord_dim();
  const std::size_t P = wf_->num_params();
  const auto& blocks = wf_->param_blocks();

  d_E_L_.resize(B, true, ctx_.stream());
  if (has_local_penalties()) {
    d_E_eff_.resize(B, true, ctx_.stream());
  }
  if (has_local_penalties() || symm_obs_ != nullptr || s2_eval_ != nullptr) {
    d_sign_.resize(B, true, ctx_.stream());
    d_log_abs_.resize(B, true, ctx_.stream());
  }
  d_grad_weights_.resize(B, true, ctx_.stream());
  d_spring_eps_bar_.resize(B, true, ctx_.stream());
  {
    std::vector<T> h_ones(B, T(1));
    d_uniform_w_b_.upload(h_ones.data(), B, ctx_.stream());
  }

  if (opt_type_ == "adam") {
    d_grad_.resize(P, true, ctx_.stream());
    adam_ = std::make_unique<opt::GpuAdamOptimizer<T>>(oc.adam, P, 0.0);
    adam_->init(ctx_, P);
  } else if (opt_type_ == "lamb") {
    d_grad_.resize(P, true, ctx_.stream());
    lamb_ = std::make_unique<opt::GpuLambOptimizer<T>>(oc.lamb, blocks, P);
    lamb_->init(ctx_, P);
  } else if (opt_type_ == "kfac") {
    d_grad_.resize(P, true, ctx_.stream());
    kfac_stats_.init(blocks);
    kfac_ = std::make_unique<opt::GpuKfacOptimizer<T>>(oc.kfac, blocks, P, &ctx_);
  } else if (opt_type_ == "spring") {
    spring_ = std::make_unique<opt::GpuSpringOptimizer<T>>(oc.spring, blocks);
    spring_->init(ctx_, P, wf_->d_params());
    const std::size_t dense_bytes = B * P * sizeof(T);
    spring_use_sharded_ = (dense_bytes > opts_.spring_max_dense_bytes);
    if (!spring_use_sharded_ && B * P > 0) {
      d_spring_O_.resize(B * P, false, ctx_.stream());
    }
  } else if (opt_type_ == "kspring") {
    d_grad_.resize(P, true, ctx_.stream());
    kfac_stats_.init(blocks);
    kspring_ =
        std::make_unique<opt::GpuKSpringOptimizer<T>>(cfg_, blocks, P, &ctx_, wf_->d_params());
    const std::size_t r =
        std::min<std::size_t>(B, std::max<std::size_t>(1, oc.kspring.subsample_size));
    d_sub_R_.resize(r * D, false, ctx_.stream());
    d_sub_O_.resize(r * P, false, ctx_.stream());
    d_sub_idx_.resize(r, false, ctx_.stream());
  } else if (opt_type_ == "ekspring" || opt_type_ == "proximal_ekspring") {
    d_grad_.resize(P, true, ctx_.stream());
    kfac_stats_.init(blocks);
    ekspring_ =
        std::make_unique<opt::GpuEkSpringOptimizer<T>>(cfg_, blocks, P, &ctx_, wf_->d_params());
    const std::size_t r =
        std::min<std::size_t>(B, std::max<std::size_t>(1, oc.ekspring.subsample_size));
    d_sub_R_.resize(r * D, false, ctx_.stream());
    d_sub_O_.resize(r * P, false, ctx_.stream());
    d_sub_idx_.resize(r, false, ctx_.stream());
    if (oc.ekspring.use_oos_trust_region && B > r) {
      const std::size_t r_oos_req = (oc.ekspring.oos_subsample_size > 0)
                                        ? static_cast<std::size_t>(oc.ekspring.oos_subsample_size)
                                        : r;
      const std::size_t r_oos = std::min<std::size_t>(B - r, std::max<std::size_t>(1, r_oos_req));
      d_oos_R_.resize(r_oos * D, false, ctx_.stream());
      d_oos_idx_.resize(r_oos, false, ctx_.stream());
    }
  } else if (opt_type_ != "none") {
    throw std::invalid_argument(
        "GpuTrainer supports optim.optimizer in {spring, kfac, kspring, ekspring, adam, lamb, none}; got: " +
        oc.optimizer);
  }
}

template <typename T>
void GpuTrainer<T>::init_walkers() {
  const std::size_t B = cfg_.batch_size;
  const std::size_t D = sys_.coord_dim();
  core::PCG64 rng = core::PCG64::for_walker(opts_.seed, 0xC0FFEE, 0);
  const core::Tensor<double> h_w = ferminet::opt::init_electrons(sys_, B, cfg_.mcmc.init_width, rng);
  upload_walkers(h_w.data(), B * D);
  if (sys_.pbc.enabled) {
    sampler_->wrap_to_cell_batch(ctx_, B, d_R_.data());
  }
  sampler_state_.invalidate_cache();
}

template <typename T>
void GpuTrainer<T>::initialize() {
  if (initialized_) return;
  cfg_.validate();
  build_system_and_hamiltonian();
  build_wavefunction();
  build_symmetry_and_observables();

#ifdef FERMINET_CUDA_TRAIN_HAS_HF
  if (!has_scf_spec_ && lower(cfg_.pretrain.method) == "hf" && !sys_.pbc.enabled &&
      cfg_.system.ecp.empty() && !cfg_.system.gen_ecp.enabled &&
      !cfg_.system.pseudo_hamiltonian.enabled) {
    try {
      const ham::AOBasis basis = ham::AOBasis::sto3g(sys_);
      ham::HartreeFockResult hf = ham::run_hartree_fock(sys_, basis);
      if (hf.converged) {
        scf_spec_ = std::move(hf.spec);
        has_scf_spec_ = true;
        if (opts_.verbose) {
          std::printf("[gpu_trainer] Hartree-Fock (STO-3G) E = %.8f Ha\n", hf.energy);
        }
      }
    } catch (const std::exception& e) {
      if (opts_.verbose) {
        std::printf("[gpu_trainer] Hartree-Fock unavailable: %s\n", e.what());
      }
    }
  }
#endif
  if (has_scf_spec_) {
    scf_target_ = std::make_unique<GpuScfTarget<T>>(scf_spec_);
  }

  build_sampler_and_loss();
  build_optimizer();
  init_walkers();

  if (opts_.write_outputs) {
    save_dir_ = ferminet::opt::ensure_save_directory(cfg_.log.save_path);
    const std::string ckpt =
        ferminet::opt::resolve_restore_checkpoint(save_dir_, cfg_.log.restore_path);
    if (!ckpt.empty()) restore_checkpoint(ckpt);

    ferminet::opt::TrainStatsSchema schema;
    schema.is_complex = false;
    schema.modern_sampler = (lower(cfg_.mcmc.kernel) != "legacy");
    schema.smc_enabled = false;
    schema.optimizer = cfg_.optim.optimizer;
    schema.num_states = 0;
    schema.has_s2 = cfg_.observables.s2;
    if (symm_obs_ && symm_obs_->num_static_ops() > 0) {
      schema.has_symmetry = true;
      for (const auto& op : symm_obs_->static_ops()) {
        schema.symmetry_irreps.push_back(op.name);
      }
    }
    csv_ = std::make_unique<ferminet::opt::CsvStatsWriter>(save_dir_ + "/train_stats.csv", schema,
                                                           t_ > 0);
    ckpt_ = std::make_unique<ferminet::opt::PeriodicCheckpointer>(save_dir_, cfg_.log.save_frequency);
  } else if (!cfg_.log.restore_path.empty()) {
    const std::string ckpt = ferminet::opt::resolve_restore_checkpoint("", cfg_.log.restore_path);
    if (!ckpt.empty()) restore_checkpoint(ckpt);
  }

  ctx_.synchronize();
  initialized_ = true;

  if (opts_.verbose) {
    std::printf(
        "[gpu_trainer] %s (%s on %s) | N_e=(%d,%d) atoms=%zu | params=%zu | B=%zu | opt=%s%s | mcmc=%s\n",
        cfg_.network.network_type.c_str(), cuda_precision_name(opts_.precision),
        ctx_.props().name.c_str(), sys_.nspins[0], sys_.nspins[1], sys_.num_atoms(),
        wf_->num_params(), cfg_.batch_size, cfg_.optim.optimizer.c_str(),
        spring_use_sharded_ ? "(sharded)" : "", cfg_.mcmc.kernel.c_str());
  }
}

template <typename T>
vmc::PretrainHistory GpuTrainer<T>::pretrain(int iterations) {
  initialize();
  vmc::PretrainHistory hist;
  const int iters = (iterations >= 0) ? iterations : cfg_.pretrain.iterations;
  if (lower(cfg_.pretrain.method) != "hf" || iters <= 0 || t_ > 0) return hist;
  if (!scf_target_) {
    if (opts_.verbose) std::printf("[gpu_trainer] pretrain skipped: no SCF reference\n");
    return hist;
  }

  const auto t0 = Clock::now();
  const std::size_t B = cfg_.batch_size;
  const std::size_t D = sys_.coord_dim();
  const std::size_t P = wf_->num_params();
  const std::size_t na = sys_.n_alpha();
  const std::size_t nb = sys_.n_beta();
  const std::size_t kdet_scf = scf_target_->num_dets();

  DeviceBuffer<T> d_ta(na > 0 ? B * kdet_scf * na * na : 0);
  DeviceBuffer<T> d_tb(nb > 0 ? B * kdet_scf * nb * nb : 0);
  DeviceBuffer<T> d_ta0((kdet_scf > 1 && na > 0) ? B * na * na : 0);
  DeviceBuffer<T> d_tb0((kdet_scf > 1 && nb > 0) ? B * nb * nb : 0);
  DeviceBuffer<T> d_pgrad(P, true, ctx_.stream());

  ferminet::opt::AdamConfig pre_acfg;
  pre_acfg.lr = {3.0e-4, 0.0, 1.0};
  pre_acfg.b1 = 0.9;
  pre_acfg.b2 = 0.999;
  pre_acfg.eps = 1e-8;
  opt::GpuAdamOptimizer<T> pre_adam(pre_acfg, P, 0.0);
  pre_adam.init(ctx_, P);

  GpuSamplerOptions pre_sopts;
  pre_sopts.sampler.kernel = vmc::SamplerKernel::kRwmh;
  pre_sopts.sampler.steps = 1;
  pre_sopts.sampler.blocks = 1;
  pre_sopts.sampler.scale.use_nuclear_scale = false;
  pre_sopts.sampler.adapt_mode = vmc::AdaptMode::kNone;
  GpuSampler<T> pre_sampler(sys_, pre_sopts);
  GpuSamplerState<T> pre_sstate;
  pre_sstate.init(B, D, 0.02, 0.0, 0.5);

  const double scf_frac = std::clamp(cfg_.pretrain.scf_fraction, 0.0, 1.0);
  const GpuScfTarget<T>* scf_ptr = scf_target_.get();
  const GpuWavefunction<T>* wf_ptr = wf_.get();

  GpuLogPsiBatchFn<T> pre_log_psi_fn =
      [wf_ptr, scf_ptr, scf_frac](CudaContext& c, std::size_t b_cnt, const T* d_r, T* d_s, T* d_la) {
        if (scf_frac <= 0.0) {
          wf_ptr->eval_log_psi_batch(c, b_cnt, d_r, d_s, d_la);
          return;
        }
        if (scf_frac >= 1.0) {
          scf_ptr->eval_log_psi_batch(c, b_cnt, d_r, d_s, d_la);
          return;
        }
        DeviceArenaScope scope(c.arena());
        T* nn_s = c.arena().alloc<T>(b_cnt);
        T* nn_l = c.arena().alloc<T>(b_cnt);
        T* sc_s = c.arena().alloc<T>(b_cnt);
        T* sc_l = c.arena().alloc<T>(b_cnt);
        wf_ptr->eval_log_psi_batch(c, b_cnt, d_r, nn_s, nn_l);
        scf_ptr->eval_log_psi_batch(c, b_cnt, d_r, sc_s, sc_l);
        detail::blend_pretrain_log_psi_cuda<T>(c, b_cnt, scf_frac, nn_s, nn_l, sc_s, sc_l, d_s,
                                               d_la);
      };

  const int every = std::max(1, iters / 10);
  hist.losses.reserve(static_cast<std::size_t>(iters));
  hist.pmoves.reserve(static_cast<std::size_t>(iters));

  for (int s = 0; s < iters; ++s) {
    scf_target_->eval_target_matrices_batch(ctx_, B, d_R_.data(),
                                            na > 0 ? d_ta.data() : nullptr,
                                            nb > 0 ? d_tb.data() : nullptr);
    const T* ta_use = na > 0 ? d_ta.data() : nullptr;
    const T* tb_use = nb > 0 ? d_tb.data() : nullptr;
    if (kdet_scf > 1) {
      if (na > 0) {
        FERMINET_CUDA_CHECK(cudaMemcpy2DAsync(
            d_ta0.data(), na * na * sizeof(T), d_ta.data(), kdet_scf * na * na * sizeof(T),
            na * na * sizeof(T), B, cudaMemcpyDeviceToDevice, ctx_.stream()));
        ta_use = d_ta0.data();
      }
      if (nb > 0) {
        FERMINET_CUDA_CHECK(cudaMemcpy2DAsync(
            d_tb0.data(), nb * nb * sizeof(T), d_tb.data(), kdet_scf * nb * nb * sizeof(T),
            nb * nb * sizeof(T), B, cudaMemcpyDeviceToDevice, ctx_.stream()));
        tb_use = d_tb0.data();
      }
    }

    const double loss = wf_->eval_orbitals_mse_grad_batch(ctx_, B, d_R_.data(), ta_use, tb_use,
                                                          d_pgrad.data());
    pre_adam.step(ctx_, wf_->d_params(), d_pgrad.data(), P, loss, 0.0);

    pre_sstate.invalidate_cache();
    const vmc::SamplerDiagnostics diag =
        pre_sampler.step(ctx_, B, d_R_.data(), pre_sstate, pre_log_psi_fn, GpuJetBatchFn<T>{},
                         opts_.seed + 77ULL, static_cast<std::uint64_t>(s), /*should_adapt=*/false,
                         /*reuse_cached_psi=*/false);

    hist.losses.push_back(loss);
    hist.pmoves.push_back(diag.pmove);
    if (opts_.verbose && (s % every == 0 || s == iters - 1)) {
      std::printf("[gpu_pretrain] iter %5d | orbital MSE = %.6e | pmove = %.3f\n", s, loss,
                  diag.pmove);
    }
  }

  // Re-initialize anchor params if NullspaceAnchor is active after pretraining:
  if (spring_) {
    spring_->init(ctx_, P, wf_->d_params());
  }
  if (kspring_) {
    kspring_->init(ctx_, P, wf_->d_params());
  }
  if (ekspring_) {
    ekspring_->init(ctx_, P, wf_->d_params());
  }
  sampler_state_.invalidate_cache();
  ctx_.synchronize();

  if (opts_.verbose) {
    std::printf("[gpu_trainer] pretrain (GPU orbital MSE, %d iters) done in %.2f s\n", iters,
                ms_since(t0) / 1e3);
  }
  return hist;
}

template <typename T>
double GpuTrainer<T>::run_mcmc_step(std::uint64_t step_idx,
                                    bool should_adapt,
                                    bool reuse_cached_psi) {
  const vmc::SamplerDiagnostics d =
      sampler_->step(ctx_, cfg_.batch_size, d_R_.data(), sampler_state_, log_psi_fn_, jet_fn_,
                     opts_.seed, step_idx, should_adapt, reuse_cached_psi);
  return d.pmove;
}

template <typename T>
void GpuTrainer<T>::burn_in(int steps) {
  initialize();
  const int n = (steps >= 0) ? steps : cfg_.mcmc.burn_in;
  if (n <= 0 || t_ > 0) return;
  const auto t0 = Clock::now();
  double pm = 0.0;
  for (int i = 0; i < n; ++i) {
    pm = run_mcmc_step(0xB000000ULL + static_cast<std::uint64_t>(i), /*should_adapt=*/true,
                       /*reuse_cached_psi=*/(i > 0));
  }
  ctx_.synchronize();
  if (opts_.verbose) {
    std::printf("[gpu_trainer] burn-in: %d sweeps, pmove = %.3f, width = %.4f (%.2f s)\n", n, pm,
                mcmc_width(), ms_since(t0) / 1e3);
  }
}

template <typename T>
train::TrainStepStats GpuTrainer<T>::step() {
  initialize();
  const auto t_step0 = Clock::now();
  const std::uint64_t step_idx = static_cast<std::uint64_t>(t_);
  const std::size_t B = cfg_.batch_size;
  const std::size_t D = sys_.coord_dim();
  const std::size_t P = wf_->num_params();

  // 1. VRAM-resident MCMC sweep:
  const auto t_m0 = Clock::now();
  const double pmove = run_mcmc_step(step_idx, /*should_adapt=*/true, sampler_state_.cache_valid);
  ctx_.synchronize();
  const double mcmc_ms = ms_since(t_m0);

  // 2. VRAM-resident Local Energy + ST-VMC Penalties + Observables + TV Outlier Clipping:
  const auto t_e0 = Clock::now();
  const bool need_psi_cache =
      has_local_penalties() || (symm_obs_ != nullptr) || (s2_eval_ != nullptr);
  ham_->eval_batch(ctx_, B, d_R_.data(), jet_fn_, log_psi_fn_, opts_.seed ^ 0xE1E1ULL, step_idx,
                   d_E_L_.data(), need_psi_cache ? d_sign_.data() : nullptr,
                   need_psi_cache ? d_log_abs_.data() : nullptr);

  const T* d_opt_energy = d_E_L_.data();
  double symm_pen_mean = 0.0;
  double s2_mean = 0.0;
  bool s2_computed = false;
  if (has_local_penalties()) {
    FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_E_eff_.data(), d_E_L_.data(), B * sizeof(T),
                                        cudaMemcpyDeviceToDevice, ctx_.stream()));
    if (symm_penalty_) {
      symm_pen_mean = symm_penalty_->eval_batch(
          ctx_, *wf_, B, d_R_.data(), d_sign_.data(), d_log_abs_.data(),
          opts_.seed ^ 0x5757ULL, step_idx, nullptr, d_E_eff_.data());
    }
    if (cfg_.optim.spin_energy != 0.0) {
      s2_mean = s2_eval_->eval_batch(ctx_, *wf_, B, d_R_.data(), d_sign_.data(),
                                     d_log_abs_.data(), nullptr, cfg_.optim.spin_energy,
                                     d_E_eff_.data());
      s2_computed = true;
    }
    d_opt_energy = d_E_eff_.data();
  }

  // Reuse `(d_sign_, d_log_abs_)` on pre-update `theta_t` for zero-extra-pass `<S^2>` & symmetry diagnostics:
  if (cfg_.observables.s2 && !s2_computed && s2_eval_) {
    s2_mean = s2_eval_->eval_batch(ctx_, *wf_, B, d_R_.data(), d_sign_.data(), d_log_abs_.data());
    s2_computed = true;
  }
  net::SymmetryStatsReport symm_rep{};
  if (symm_obs_) {
    symm_rep = symm_obs_->eval_batch(ctx_, *wf_, B, d_R_.data(), d_sign_.data(), d_log_abs_.data());
  }

  const bool need_grad_w = (opt_type_ == "adam" || opt_type_ == "lamb" || opt_type_ == "kfac" ||
                            opt_type_ == "kspring" || opt_type_ == "ekspring" ||
                            opt_type_ == "proximal_ekspring");
  const bool need_spring_eps = (opt_type_ == "spring" && !spring_use_sharded_);
  const GpuLossStats lstats = clipper_->clip_and_weight(
      ctx_, B, d_opt_energy, need_grad_w ? d_grad_weights_.data() : nullptr,
      need_spring_eps ? d_spring_eps_bar_.data() : nullptr);
  const GpuLossStats bare_stats =
      has_local_penalties() ? clipper_->clip_and_weight(ctx_, B, d_E_L_.data()) : lstats;
  const double energy_ms = ms_since(t_e0);

  // 3. VRAM-resident Parameter VJP + Optimizer Update:
  const auto t_u0 = Clock::now();
  train::TrainStepStats st;
  if (opt_type_ == "adam") {
    wf_->eval_param_grad_batch(ctx_, B, d_R_.data(), d_grad_weights_.data(), d_grad_.data());
    st.opt = adam_->step(ctx_, wf_->d_params(), d_grad_.data(), P, lstats.energy_mean,
                         lstats.energy_var);
    sampler_state_.invalidate_cache();
  } else if (opt_type_ == "lamb") {
    wf_->eval_param_grad_batch(ctx_, B, d_R_.data(), d_grad_weights_.data(), d_grad_.data());
    st.opt = lamb_->step(ctx_, wf_->d_params(), d_grad_.data(), P, lstats.energy_mean,
                         lstats.energy_var);
    sampler_state_.invalidate_cache();
  } else if (opt_type_ == "kfac") {
    const int cov_every = std::max(1, kfac_->config().cov_update_every);
    const bool need_cov = (kfac_->step_count() % cov_every == 0);
    wf_->eval_param_grad_batch(ctx_, B, d_R_.data(), d_grad_weights_.data(), d_grad_.data(),
                               nullptr, need_cov ? &kfac_stats_ : nullptr);
    const auto kfac_inputs =
        need_cov ? make_kfac_inputs<T>(kfac_stats_) : std::vector<opt::GpuKfacBlockInput<T>>{};
    st.opt = kfac_->step(ctx_, wf_->d_params(), d_grad_.data(), kfac_inputs, B, lstats.energy_mean,
                         lstats.energy_var);
    sampler_state_.invalidate_cache();
  } else if (opt_type_ == "spring") {
    if (!spring_use_sharded_) {
      wf_->eval_param_grad_batch(ctx_, B, d_R_.data(), nullptr, nullptr, d_spring_O_.data());
      st.opt = spring_->step_from_centered_energy_inplace(
          ctx_, wf_->d_params(), d_spring_O_.matrix_view(B, P), d_spring_eps_bar_.data(),
          lstats.energy_mean, lstats.energy_var, d_uniform_w_b_.data());
    } else {
      const std::size_t shard_cols = std::min<std::size_t>(
          P, std::max<std::size_t>(65536, (4ULL << 30) / std::max<std::size_t>(1, B * sizeof(T))));
      const std::size_t bc_max = std::max<std::size_t>(
          16, std::min<std::size_t>(256, (1ULL << 30) / std::max<std::size_t>(1, P * sizeof(T))));
      const GpuWavefunction<T>* wf_ptr = wf_.get();
      const T* d_R_ptr = d_R_.data();

      opt::GpuScoreColumnShardFn<T> shard_fn =
          [wf_ptr, d_R_ptr, B, D, P, bc_max](CudaContext& c, std::size_t col_off,
                                             std::size_t num_cols, DeviceMatrixView<T> dst) {
            for (std::size_t b0 = 0; b0 < B; b0 += bc_max) {
              const std::size_t bc = std::min(bc_max, B - b0);
              DeviceArenaScope scope(c.arena());
              T* d_tmp = c.arena().alloc<T>(bc * P);
              wf_ptr->eval_param_grad_batch(c, bc, d_R_ptr + b0 * D, nullptr, nullptr, d_tmp);
              FERMINET_CUDA_CHECK(cudaMemcpy2DAsync(
                  dst.row_ptr(b0), dst.ld() * sizeof(T), d_tmp + col_off, P * sizeof(T),
                  num_cols * sizeof(T), bc, cudaMemcpyDeviceToDevice, c.stream()));
            }
          };
      st.opt = spring_->step_column_sharded(ctx_, wf_->d_params(), B, P, shard_fn, d_opt_energy,
                                            nullptr, shard_cols);
    }
    sampler_state_.invalidate_cache();
  } else if (opt_type_ == "kspring") {
    const int cov_every = std::max(1, kspring_->config().cov_update_every);
    const bool need_cov = (kspring_->step_count() % cov_every == 0);
    wf_->eval_param_grad_batch(ctx_, B, d_R_.data(), d_grad_weights_.data(), d_grad_.data(),
                               nullptr, need_cov ? &kfac_stats_ : nullptr);
    const auto kfac_inputs =
        need_cov ? make_kfac_inputs<T>(kfac_stats_) : std::vector<opt::GpuKfacBlockInput<T>>{};

    const std::size_t r = std::min<std::size_t>(
        B, std::max<std::size_t>(1, kspring_->config().subsample_size));
    std::vector<std::size_t> h_idx(r);
    if (r >= B) {
      for (std::size_t i = 0; i < r; ++i) h_idx[i] = i;
    } else {
      const std::size_t offset = (static_cast<std::size_t>(kspring_->step_count()) * r) % B;
      for (std::size_t i = 0; i < r; ++i) h_idx[i] = (offset + i) % B;
    }
    d_sub_idx_.upload(h_idx.data(), r, ctx_.stream());
    detail::gather_walker_rows_cuda<T>(ctx_, r, D, d_R_.data(), d_sub_idx_.data(), d_sub_R_.data());
    wf_->eval_param_grad_batch(ctx_, r, d_sub_R_.data(), nullptr, nullptr, d_sub_O_.data());

    st.opt = kspring_->step_from_subsample(ctx_, wf_->d_params(), d_grad_.data(),
                                           d_sub_O_.matrix_view(r, P), kfac_inputs, B,
                                           lstats.energy_mean, lstats.energy_var);
    sampler_state_.invalidate_cache();
  } else if (opt_type_ == "ekspring" || opt_type_ == "proximal_ekspring") {
    const auto& ecfg = ekspring_->config();
    const int cov_every = std::max(1, ecfg.cov_update_every);
    const bool need_cov = (ekspring_->step_count() % cov_every == 0);
    wf_->eval_param_grad_batch(ctx_, B, d_R_.data(), d_grad_weights_.data(), d_grad_.data(),
                               nullptr, need_cov ? &kfac_stats_ : nullptr);
    const auto kfac_inputs =
        need_cov ? make_kfac_inputs<T>(kfac_stats_) : std::vector<opt::GpuKfacBlockInput<T>>{};

    const std::size_t r = std::min<std::size_t>(B, std::max<std::size_t>(1, ecfg.subsample_size));
    std::vector<std::size_t> sub_idx(r);
    const std::uint64_t base_seed = opts_.seed + static_cast<std::uint64_t>(step_idx);
    if (ecfg.subsample_mode == ferminet::opt::SubsampleMode::JitteredStratified && r < B) {
      core::PCG64 sub_rng =
          core::PCG64::for_walker(base_seed, static_cast<std::uint64_t>(ekspring_->step_count()), 0xE459ULL);
      for (std::size_t i = 0; i < r; ++i) {
        const std::size_t s0 = (i * B) / r;
        const std::size_t s1 = std::max(s0 + 1, ((i + 1) * B) / r);
        sub_idx[i] = s0 + static_cast<std::size_t>(sub_rng.bounded_u64(s1 - s0));
      }
    } else {
      const std::size_t offset = (static_cast<std::size_t>(ekspring_->step_count()) * r) % B;
      for (std::size_t i = 0; i < r; ++i) sub_idx[i] = (offset + i) % B;
    }
    d_sub_idx_.upload(sub_idx.data(), r, ctx_.stream());
    detail::gather_walker_rows_cuda<T>(ctx_, r, D, d_R_.data(), d_sub_idx_.data(), d_sub_R_.data());
    wf_->eval_param_grad_batch(ctx_, r, d_sub_R_.data(), nullptr, nullptr, d_sub_O_.data());

    std::size_t r_oos = 0;
    opt::GpuLogPsiAtParamsFn<T> oos_log_psi_fn;
    if (ecfg.use_oos_trust_region && B > r) {
      const std::size_t oos_target =
          (ecfg.oos_subsample_size > 0) ? ecfg.oos_subsample_size : r;
      r_oos = std::min(oos_target, B - r);
      std::vector<std::size_t> oos_idx;
      oos_idx.reserve(r_oos);
      if (ecfg.subsample_mode == ferminet::opt::SubsampleMode::JitteredStratified && r_oos == r &&
          B >= 2 * r) {
        core::PCG64 oos_rng = core::PCG64::for_walker(
            base_seed, static_cast<std::uint64_t>(ekspring_->step_count()), 0x005F5ULL);
        for (std::size_t i = 0; i < r; ++i) {
          const std::size_t s0 = (i * B) / r;
          const std::size_t s1 = std::max(s0 + 1, ((i + 1) * B) / r);
          const std::size_t len = s1 - s0;
          const std::size_t j1 = sub_idx[i] - s0;
          const std::size_t shift =
              (len > 1) ? (1 + static_cast<std::size_t>(oos_rng.bounded_u64(len - 1))) : 0;
          oos_idx.push_back(s0 + ((j1 + shift) % len));
        }
      } else if (ecfg.subsample_mode == ferminet::opt::SubsampleMode::Contiguous && B >= r + r_oos) {
        const std::size_t offset = ((static_cast<std::size_t>(ekspring_->step_count()) * r) + r) % B;
        for (std::size_t i = 0; i < r_oos; ++i) oos_idx.push_back((offset + i) % B);
      } else {
        std::vector<std::uint8_t> is_sub(B, 0);
        for (std::size_t w : sub_idx) is_sub[w] = 1;
        std::vector<std::size_t> comp;
        comp.reserve(B - r);
        for (std::size_t w = 0; w < B; ++w) {
          if (!is_sub[w]) comp.push_back(w);
        }
        if (r_oos == comp.size()) {
          oos_idx = std::move(comp);
        } else {
          core::PCG64 oos_rng = core::PCG64::for_walker(
              base_seed, static_cast<std::uint64_t>(ekspring_->step_count()), 0x005F5ULL);
          for (std::size_t i = 0; i < r_oos; ++i) {
            const std::size_t s0 = (i * comp.size()) / r_oos;
            const std::size_t s1 = std::max(s0 + 1, ((i + 1) * comp.size()) / r_oos);
            oos_idx.push_back(comp[s0 + static_cast<std::size_t>(oos_rng.bounded_u64(s1 - s0))]);
          }
        }
      }
      if (d_oos_idx_.size() < r_oos) d_oos_idx_.resize(r_oos, false, ctx_.stream());
      if (d_oos_R_.size() < r_oos * D) d_oos_R_.resize(r_oos * D, false, ctx_.stream());
      d_oos_idx_.upload(oos_idx.data(), r_oos, ctx_.stream());
      detail::gather_walker_rows_cuda<T>(ctx_, r_oos, D, d_R_.data(), d_oos_idx_.data(),
                                         d_oos_R_.data());

      GpuWavefunction<T>* wf_mut = wf_.get();
      const T* d_oos_R_ptr = d_oos_R_.data();
      oos_log_psi_fn = [wf_mut, d_oos_R_ptr, r_oos, P](CudaContext& c, const T* d_params_eval,
                                                       T* d_log_abs_out) {
        DeviceArenaScope scope(c.arena());
        T* d_sign_tmp = c.arena().alloc<T>(r_oos);
        T* d_wf_p = wf_mut->d_params();
        if (d_params_eval != d_wf_p) {
          T* d_saved = c.arena().alloc<T>(P);
          FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_saved, d_wf_p, P * sizeof(T),
                                              cudaMemcpyDeviceToDevice, c.stream()));
          FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_wf_p, d_params_eval, P * sizeof(T),
                                              cudaMemcpyDeviceToDevice, c.stream()));
          wf_mut->eval_log_psi_batch(c, r_oos, d_oos_R_ptr, d_sign_tmp, d_log_abs_out);
          FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_wf_p, d_saved, P * sizeof(T),
                                              cudaMemcpyDeviceToDevice, c.stream()));
        } else {
          wf_mut->eval_log_psi_batch(c, r_oos, d_oos_R_ptr, d_sign_tmp, d_log_abs_out);
        }
      };
    }

    opt::GpuLogPsiAtParamsFn<T> sub_log_psi_fn;
    if (ecfg.use_geodesic &&
        ekspring_->step_count() >= std::max<std::int64_t>(ecfg.geodesic_warmup_steps, 1)) {
      GpuWavefunction<T>* wf_mut = wf_.get();
      const T* d_sub_R_ptr = d_sub_R_.data();
      sub_log_psi_fn = [wf_mut, d_sub_R_ptr, r, P](CudaContext& c, const T* d_params_eval,
                                                   T* d_log_abs_out) {
        DeviceArenaScope scope(c.arena());
        T* d_sign_tmp = c.arena().alloc<T>(r);
        T* d_wf_p = wf_mut->d_params();
        if (d_params_eval != d_wf_p) {
          T* d_saved = c.arena().alloc<T>(P);
          FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_saved, d_wf_p, P * sizeof(T),
                                              cudaMemcpyDeviceToDevice, c.stream()));
          FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_wf_p, d_params_eval, P * sizeof(T),
                                              cudaMemcpyDeviceToDevice, c.stream()));
          wf_mut->eval_log_psi_batch(c, r, d_sub_R_ptr, d_sign_tmp, d_log_abs_out);
          FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_wf_p, d_saved, P * sizeof(T),
                                              cudaMemcpyDeviceToDevice, c.stream()));
        } else {
          wf_mut->eval_log_psi_batch(c, r, d_sub_R_ptr, d_sign_tmp, d_log_abs_out);
        }
      };
    }

    st.opt = ekspring_->step_from_subsample(
        ctx_, wf_->d_params(), d_grad_.data(), d_sub_O_.matrix_view(r, P), kfac_inputs, B,
        lstats.energy_mean, lstats.energy_var, /*skip_eigen_refresh=*/false,
        /*d_O_oos_r_x_p=*/{}, r_oos, oos_log_psi_fn, sub_log_psi_fn);
    sampler_state_.invalidate_cache();
  }
  ctx_.synchronize();
  const double update_ms = ms_since(t_u0);

  st.step = t_;
  st.energy = bare_stats.energy_mean;
  st.variance = bare_stats.energy_var;
  st.symm_penalty = symm_pen_mean;
  st.penalty = symm_pen_mean + cfg_.optim.spin_energy * s2_mean;
  if (s2_computed) st.s2 = s2_mean;
  if (symm_obs_) {
    st.symm_err = symm_rep.max_err;
    st.symm_var = symm_rep.max_var;
    st.symm_op_means.reserve(symm_rep.ops.size());
    for (const auto& op : symm_rep.ops) st.symm_op_means.push_back(op.mean);
  }
  st.pmove = pmove;
  st.mcmc_width = mcmc_width();
  st.mcmc_time_ms = mcmc_ms;
  st.energy_time_ms = energy_ms;
  st.update_time_ms = update_ms;
  st.finite = std::isfinite(st.energy) && std::isfinite(st.variance);
  if (st.finite) ew_.update(st.energy);
  st.ewmean = ew_.mean;
  st.ewvar = ew_.variance;
  st.step_time_ms = ms_since(t_step0);

  log_step(st);
  ++t_;
  if (ckpt_ && ckpt_->should_save(t_ - 1, cfg_.optim.iterations)) {
    ckpt_->save(make_checkpoint_payload());
  }
  return st;
}

template <typename T>
std::vector<train::TrainStepStats> GpuTrainer<T>::run(
    std::int64_t num_steps,
    const std::function<bool(const train::TrainStepStats&)>& callback) {
  initialize();
  const std::int64_t n =
      (num_steps >= 0) ? num_steps : std::max<std::int64_t>(cfg_.optim.iterations - t_, 0);
  std::vector<train::TrainStepStats> hist;
  hist.reserve(static_cast<std::size_t>(std::min<std::int64_t>(n, 1 << 20)));
  for (std::int64_t i = 0; i < n; ++i) {
    hist.push_back(step());
    if (callback && !callback(hist.back())) break;
  }
  if (ckpt_) ckpt_->save(make_checkpoint_payload());
  if (csv_) csv_->flush();
  return hist;
}

template <typename T>
std::pair<double, double> GpuTrainer<T>::evaluate_energy() {
  initialize();
  const std::size_t B = cfg_.batch_size;
  ham_->eval_batch(ctx_, B, d_R_.data(), jet_fn_, log_psi_fn_,
                   opts_.seed ^ 0xEEEEULL, static_cast<std::uint64_t>(t_), d_E_L_.data());
  const GpuLossStats ls = clipper_->clip_and_weight(ctx_, B, d_E_L_.data());
  return {ls.energy_mean, ls.energy_var};
}

template <typename T>
train::BenchmarkReport GpuTrainer<T>::benchmark(int iters) {
  initialize();
  iters = std::max(1, iters);
  const std::size_t B = cfg_.batch_size;
  const std::size_t D = sys_.coord_dim();
  const std::size_t P = wf_->num_params();

  train::BenchmarkReport rep;
  rep.batch_size = B;
  rep.num_params = P;
  rep.num_threads = 1;  // Single GPU stream

  auto time_gpu_ms = [&](const std::function<void()>& fn) {
    fn();
    ctx_.synchronize();
    cudaEvent_t ev0 = nullptr, ev1 = nullptr;
    FERMINET_CUDA_CHECK(cudaEventCreate(&ev0));
    FERMINET_CUDA_CHECK(cudaEventCreate(&ev1));
    FERMINET_CUDA_CHECK(cudaEventRecord(ev0, ctx_.stream()));
    for (int i = 0; i < iters; ++i) fn();
    FERMINET_CUDA_CHECK(cudaEventRecord(ev1, ctx_.stream()));
    FERMINET_CUDA_CHECK(cudaEventSynchronize(ev1));
    float ms = 0.0f;
    FERMINET_CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
    FERMINET_CUDA_CHECK(cudaEventDestroy(ev0));
    FERMINET_CUDA_CHECK(cudaEventDestroy(ev1));
    return static_cast<double>(ms) / static_cast<double>(iters);
  };

  DeviceBuffer<T> d_sign_tmp(B), d_log_tmp(B), d_grad_tmp(P);
  rep.log_psi_ms = time_gpu_ms([&] {
    wf_->eval_log_psi_batch(ctx_, B, d_R_.data(), d_sign_tmp.data(), d_log_tmp.data());
  });

  rep.local_energy_ms = time_gpu_ms([&] {
    ham_->eval_batch(ctx_, B, d_R_.data(), jet_fn_, log_psi_fn_, opts_.seed ^ 0xE1E1ULL,
                     static_cast<std::uint64_t>(t_), d_E_L_.data());
  });

  rep.param_grad_ms = time_gpu_ms([&] {
    wf_->eval_param_grad_batch(ctx_, B, d_R_.data(), d_grad_weights_.data(), d_grad_tmp.data());
  });

  // Save walkers + params + optimizer state so `benchmark()` has zero side effects:
  DeviceBuffer<T> saved_R(B * D), saved_params(P);
  FERMINET_CUDA_CHECK(cudaMemcpyAsync(saved_R.data(), d_R_.data(), B * D * sizeof(T),
                                      cudaMemcpyDeviceToDevice, ctx_.stream()));
  FERMINET_CUDA_CHECK(cudaMemcpyAsync(saved_params.data(), wf_->d_params(), P * sizeof(T),
                                      cudaMemcpyDeviceToDevice, ctx_.stream()));
  ctx_.synchronize();

  const std::int64_t saved_t = t_;
  const auto saved_ew = ew_;
  const double saved_width = sampler_state_.host.width;
  const double saved_leg_width = sampler_state_.legacy_width;

  ferminet::opt::AdamState saved_adam;
  std::vector<double> saved_kfac_vel;
  std::int64_t saved_kfac_step = 0;
  ferminet::opt::SpringState saved_spring;
  ferminet::opt::KSpringState saved_kspring;
  ferminet::opt::EkSpringState saved_ekspring;
  if (adam_) saved_adam = adam_->download_state(ctx_);
  if (lamb_) saved_adam = lamb_->download_state(ctx_);
  if (kfac_) {
    saved_kfac_vel.resize(P, 0.0);
    kfac_->download_velocities(ctx_, saved_kfac_vel.data());
    saved_kfac_step = kfac_->step_count();
  }
  if (spring_) saved_spring = spring_->download_state(ctx_);
  if (kspring_) saved_kspring = kspring_->download_state(ctx_);
  if (ekspring_) saved_ekspring = ekspring_->download_state(ctx_);

  rep.mcmc_ms = time_gpu_ms([&] {
    run_mcmc_step(0xBE7C4ULL, /*should_adapt=*/false, /*reuse_cached_psi=*/false);
  });

  FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_R_.data(), saved_R.data(), B * D * sizeof(T),
                                      cudaMemcpyDeviceToDevice, ctx_.stream()));
  sampler_state_.invalidate_cache();
  ctx_.synchronize();

  const bool prev_verbose = opts_.verbose;
  const bool prev_write = opts_.write_outputs;
  opts_.verbose = false;
  opts_.write_outputs = false;

  // Warmup 1 step + measure `iters` full train steps via wall-clock (since `step()` synchronizes):
  step();
  const auto t0 = Clock::now();
  for (int i = 0; i < iters; ++i) step();
  rep.train_step_ms = ms_since(t0) / static_cast<double>(iters);

  opts_.verbose = prev_verbose;
  opts_.write_outputs = prev_write;

  // Restore exact pre-benchmark state:
  FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_R_.data(), saved_R.data(), B * D * sizeof(T),
                                      cudaMemcpyDeviceToDevice, ctx_.stream()));
  FERMINET_CUDA_CHECK(cudaMemcpyAsync(wf_->d_params(), saved_params.data(), P * sizeof(T),
                                      cudaMemcpyDeviceToDevice, ctx_.stream()));
  t_ = saved_t;
  ew_ = saved_ew;
  sampler_state_.host.width = saved_width;
  sampler_state_.legacy_width = saved_leg_width;
  sampler_state_.invalidate_cache();
  if (adam_) adam_->upload_state(ctx_, saved_adam);
  if (lamb_) lamb_->upload_state(ctx_, saved_adam);
  if (kfac_) {
    kfac_->upload_velocities(ctx_, saved_kfac_vel.data());
    kfac_->set_step_count(saved_kfac_step);
  }
  if (spring_) spring_->upload_state(ctx_, saved_spring);
  if (kspring_) kspring_->upload_state(ctx_, saved_kspring);
  if (ekspring_) ekspring_->upload_state(ctx_, saved_ekspring);
  ctx_.synchronize();

  return rep;
}

template <typename T>
void GpuTrainer<T>::log_step(const train::TrainStepStats& st) {
  if (csv_ && (cfg_.log.stats_frequency <= 1 || st.step % cfg_.log.stats_frequency == 0)) {
    ferminet::opt::TrainStatsRow row;
    row.step = st.step;
    row.energy = st.energy;
    row.energy_imag = 0.0;
    row.ewmean = st.ewmean;
    row.ewvar = st.ewvar;
    row.pmove = st.pmove;
    row.variance = st.variance;
    row.mcmc_width = st.mcmc_width;
    row.mcmc_step_size = st.mcmc_width;
    row.opt = st.opt;
    row.s2 = st.s2;
    row.symm_proj = st.symm_penalty;
    row.symm_err = st.symm_err;
    row.symm_var = st.symm_var;
    row.symm_weights = st.symm_op_means;
    csv_->write_row(row, false);
  }
  if (opts_.verbose && opts_.print_every > 0 && st.step % opts_.print_every == 0) {
    std::printf(
        "step %6lld | E = %+.6f | var = %.4e | ewm = %+.6f | pmove = %.3f | w = %.4f",
        static_cast<long long>(st.step), st.energy, st.variance, st.ewmean, st.pmove,
        st.mcmc_width);
    if (symm_penalty_) std::printf(" | spen = %.3e", st.symm_penalty);
    if (symm_obs_) std::printf(" | serr = %.3e | svar = %.3e", st.symm_err, st.symm_var);
    if (cfg_.observables.s2) std::printf(" | S2 = %.4f", st.s2);
    std::printf(" | %7.2f ms (mcmc %.2f, E_L %.2f, opt %.2f)\n", st.step_time_ms, st.mcmc_time_ms,
                st.energy_time_ms, st.update_time_ms);
    std::fflush(stdout);
  }
}

template <typename T>
core::Tensor<double> GpuTrainer<T>::download_walkers() {
  initialize();
  const std::size_t B = cfg_.batch_size;
  const std::size_t D = sys_.coord_dim();
  std::vector<T> h_tmp(B * D);
  d_R_.download(h_tmp.data(), B * D, ctx_.stream());
  ctx_.synchronize();
  core::Tensor<double> out({B, D}, false);
  for (std::size_t i = 0; i < B * D; ++i) out.data()[i] = static_cast<double>(h_tmp[i]);
  return out;
}

template <typename T>
void GpuTrainer<T>::upload_walkers(const double* h_walkers_b_x_d, std::size_t count) {
  const std::size_t expected = cfg_.batch_size * sys_.coord_dim();
  if (count != expected) {
    throw std::invalid_argument("GpuTrainer::upload_walkers size mismatch");
  }
  std::vector<T> h_tmp(count);
  for (std::size_t i = 0; i < count; ++i) h_tmp[i] = static_cast<T>(h_walkers_b_x_d[i]);
  d_R_.upload(h_tmp.data(), count, ctx_.stream());
  sampler_state_.invalidate_cache();
  ctx_.synchronize();
}

template <typename T>
std::vector<double> GpuTrainer<T>::download_params() {
  initialize();
  std::vector<double> out(wf_->num_params(), 0.0);
  wf_->download_params(ctx_, out.data());
  return out;
}

template <typename T>
void GpuTrainer<T>::upload_params(const double* h_params, std::size_t count) {
  initialize();
  if (count != wf_->num_params()) {
    throw std::invalid_argument("GpuTrainer::upload_params size mismatch");
  }
  wf_->upload_params(ctx_, h_params);
  sampler_state_.invalidate_cache();
}

template <typename T>
std::vector<double> GpuTrainer<T>::download_local_energies() {
  initialize();
  const std::size_t B = cfg_.batch_size;
  std::vector<T> h_tmp(B);
  d_E_L_.download(h_tmp.data(), B, ctx_.stream());
  ctx_.synchronize();
  std::vector<double> out(B);
  for (std::size_t i = 0; i < B; ++i) out[i] = static_cast<double>(h_tmp[i]);
  return out;
}

template <typename T>
ferminet::opt::CheckpointPayload GpuTrainer<T>::make_checkpoint_payload() {
  ferminet::opt::CheckpointPayload p;
  p.step = std::max<std::int64_t>(t_ - 1, 0);
  p.positions = download_walkers();
  const std::size_t B = cfg_.batch_size;
  const std::size_t ne = sys_.num_electrons();
  p.spins.resize({B, ne}, false);
  const std::vector<double> spins = sys_.canonical_spins();
  for (std::size_t b = 0; b < B; ++b) {
    for (std::size_t i = 0; i < ne; ++i) p.spins(b, i) = spins[i % spins.size()];
  }
  p.atoms = sys_.atom_coords_tensor();
  p.charges = sys_.atom_charges();
  p.params = download_params();
  p.mcmc_width = mcmc_width();
  p.optimizer_type = opt_type_;

  auto put = [&p](const std::string& name, const std::vector<double>& v) {
    if (v.empty()) return;
    core::Tensor<double> t({v.size()}, false);
    std::copy(v.begin(), v.end(), t.data());
    p.opt_tensors[name] = std::move(t);
  };

  if (adam_) {
    const auto st = adam_->download_state(ctx_);
    put("adam_mu", st.mu);
    put("adam_nu", st.nu);
  } else if (lamb_) {
    const auto st = lamb_->download_state(ctx_);
    put("adam_mu", st.mu);
    put("adam_nu", st.nu);
  } else if (kfac_) {
    std::vector<double> vel(wf_->num_params(), 0.0);
    kfac_->download_velocities(ctx_, vel.data());
    put("kfac_velocity", vel);
  } else if (spring_) {
    const auto st = spring_->download_state(ctx_);
    put("spring_phi", st.phi);
    put("spring_diag", st.diag_fisher_ema);
  } else if (kspring_) {
    const auto st = kspring_->download_state(ctx_);
    put("kspring_velocity", st.velocity);
  } else if (ekspring_) {
    const auto st = ekspring_->download_state(ctx_);
    put("ekspring_velocity", st.velocity);
    put("ekspring_kfac_diag", st.kfac_diag);
    put("ekspring_diag_ema", st.ekfac_diag_ema);
    core::Tensor<double> es({1}, false);
    es[0] = static_cast<double>(st.ekfac_step);
    p.opt_tensors["ekspring_ekfac_step"] = std::move(es);
  }

  core::Tensor<double> sc({1}, false);
  sc[0] = static_cast<double>(t_);
  p.opt_tensors["opt_step"] = std::move(sc);
  return p;
}

template <typename T>
std::string GpuTrainer<T>::save_checkpoint(const std::string& dir) {
  initialize();
  const std::string d =
      dir.empty() ? (save_dir_.empty() ? ferminet::opt::ensure_save_directory("") : save_dir_)
                  : ferminet::opt::ensure_save_directory(dir);
  const ferminet::opt::CheckpointPayload p = make_checkpoint_payload();
  const std::string path = ferminet::opt::format_checkpoint_filename(d, p.step);
  ferminet::opt::save_checkpoint_npz(path, p);
  return path;
}

template <typename T>
bool GpuTrainer<T>::restore_checkpoint(const std::string& npz_path) {
  if (!wf_) {
    throw std::logic_error("restore_checkpoint requires an initialized GpuTrainer");
  }
  const ferminet::opt::RestoreOutcome r =
      ferminet::opt::load_checkpoint_npz(npz_path, cfg_.batch_size, opt_type_, wf_->num_params());
  if (!r.restored) return false;
  const auto& p = r.payload;
  const std::size_t P = wf_->num_params();
  if (p.params.size() != P) {
    throw std::runtime_error("Checkpoint parameter count mismatch: " + npz_path);
  }

  wf_->upload_params(ctx_, p.params.data());
  if (p.positions.rank() == 2 && p.positions.dim(0) == cfg_.batch_size &&
      p.positions.dim(1) == sys_.coord_dim()) {
    upload_walkers(p.positions.data(), p.positions.size());
  }
  sampler_state_.host.width = p.mcmc_width;
  sampler_state_.legacy_width = p.mcmc_width;
  sampler_state_.invalidate_cache();
  t_ = r.t_init;

  if (r.opt_state_compatible) {
    auto get = [&p](const std::string& name, std::vector<double>& dst) {
      auto it = p.opt_tensors.find(name);
      if (it != p.opt_tensors.end() && it->second.size() == dst.size()) {
        std::copy(it->second.data(), it->second.data() + dst.size(), dst.begin());
      }
    };
    std::int64_t opt_step = t_;
    if (auto it = p.opt_tensors.find("opt_step");
        it != p.opt_tensors.end() && it->second.size() == 1) {
      opt_step = static_cast<std::int64_t>(it->second[0]);
    }
    if (adam_) {
      auto st = adam_->download_state(ctx_);
      get("adam_mu", st.mu);
      get("adam_nu", st.nu);
      st.step = opt_step;
      adam_->upload_state(ctx_, st);
    } else if (lamb_) {
      auto st = lamb_->download_state(ctx_);
      get("adam_mu", st.mu);
      get("adam_nu", st.nu);
      st.step = opt_step;
      lamb_->upload_state(ctx_, st);
    } else if (kfac_) {
      std::vector<double> vel(P, 0.0);
      get("kfac_velocity", vel);
      kfac_->upload_velocities(ctx_, vel.data());
      kfac_->set_step_count(opt_step);
    } else if (spring_) {
      auto st = spring_->download_state(ctx_);
      get("spring_phi", st.phi);
      get("spring_diag", st.diag_fisher_ema);
      st.step = opt_step;
      spring_->upload_state(ctx_, st);
    } else if (kspring_) {
      auto st = kspring_->download_state(ctx_);
      get("kspring_velocity", st.velocity);
      st.step = opt_step;
      kspring_->upload_state(ctx_, st);
    } else if (ekspring_) {
      auto st = ekspring_->download_state(ctx_);
      get("ekspring_velocity", st.velocity);
      get("ekspring_kfac_diag", st.kfac_diag);
      get("ekspring_diag_ema", st.ekfac_diag_ema);
      if (auto it = p.opt_tensors.find("ekspring_ekfac_step");
          it != p.opt_tensors.end() && it->second.size() == 1) {
        st.ekfac_step = static_cast<std::int64_t>(it->second[0]);
      }
      st.step = opt_step;
      ekspring_->upload_state(ctx_, st);
    }
  }
  ctx_.synchronize();

  if (opts_.verbose) {
    std::printf("[gpu_trainer] restored %s (t_init = %lld, opt_state %s)\n", npz_path.c_str(),
                static_cast<long long>(t_), r.opt_state_compatible ? "restored" : "reset");
  }
  return true;
}

template class GpuTrainer<float>;
template class GpuTrainer<double>;

// =============================================================================
// CudaTrainerRunner (Type-Erased FP32 / TF32 / FP64 Dispatcher)
// =============================================================================

CudaTrainerRunner::CudaTrainerRunner(ferminet::opt::FermiNetConfig cfg, GpuTrainerOptions opts)
    : precision_(opts.precision) {
  if (opts.precision == CudaPrecision::kFp64) {
    f64_ = std::make_unique<GpuTrainer<double>>(std::move(cfg), opts);
  } else {
    f32_ = std::make_unique<GpuTrainer<float>>(std::move(cfg), opts);
  }
}

CudaTrainerRunner::~CudaTrainerRunner() = default;

void CudaTrainerRunner::set_scf_spec(ham::ScfSpec spec) {
  if (f64_) f64_->set_scf_spec(std::move(spec));
  else f32_->set_scf_spec(std::move(spec));
}

void CudaTrainerRunner::set_fde_spec(const ham::FDEPotentialSpec& spec) {
  if (f64_) f64_->set_fde_spec(spec);
  else f32_->set_fde_spec(spec);
}

void CudaTrainerRunner::initialize() {
  if (f64_) f64_->initialize();
  else f32_->initialize();
}

bool CudaTrainerRunner::initialized() const noexcept {
  return f64_ ? f64_->initialized() : f32_->initialized();
}

vmc::PretrainHistory CudaTrainerRunner::pretrain(int iterations) {
  return f64_ ? f64_->pretrain(iterations) : f32_->pretrain(iterations);
}

void CudaTrainerRunner::burn_in(int steps) {
  if (f64_) f64_->burn_in(steps);
  else f32_->burn_in(steps);
}

train::TrainStepStats CudaTrainerRunner::step() {
  return f64_ ? f64_->step() : f32_->step();
}

std::vector<train::TrainStepStats> CudaTrainerRunner::run(
    std::int64_t num_steps,
    const std::function<bool(const train::TrainStepStats&)>& callback) {
  return f64_ ? f64_->run(num_steps, callback) : f32_->run(num_steps, callback);
}

train::BenchmarkReport CudaTrainerRunner::benchmark(int iters) {
  return f64_ ? f64_->benchmark(iters) : f32_->benchmark(iters);
}

std::pair<double, double> CudaTrainerRunner::evaluate_energy() {
  return f64_ ? f64_->evaluate_energy() : f32_->evaluate_energy();
}

std::string CudaTrainerRunner::save_checkpoint(const std::string& dir) {
  return f64_ ? f64_->save_checkpoint(dir) : f32_->save_checkpoint(dir);
}

bool CudaTrainerRunner::restore_checkpoint(const std::string& npz_path) {
  return f64_ ? f64_->restore_checkpoint(npz_path) : f32_->restore_checkpoint(npz_path);
}

const ferminet::opt::FermiNetConfig& CudaTrainerRunner::config() const noexcept {
  return f64_ ? f64_->config() : f32_->config();
}

const SystemSpec& CudaTrainerRunner::system() const noexcept {
  return f64_ ? f64_->system() : f32_->system();
}

std::size_t CudaTrainerRunner::num_params() const noexcept {
  return f64_ ? f64_->num_params() : f32_->num_params();
}

std::int64_t CudaTrainerRunner::current_step() const noexcept {
  return f64_ ? f64_->current_step() : f32_->current_step();
}

double CudaTrainerRunner::mcmc_width() const noexcept {
  return f64_ ? f64_->mcmc_width() : f32_->mcmc_width();
}

const std::string& CudaTrainerRunner::save_dir() const noexcept {
  return f64_ ? f64_->save_dir() : f32_->save_dir();
}

std::string CudaTrainerRunner::device_name() const {
  return f64_ ? f64_->context().props().name : f32_->context().props().name;
}

core::Tensor<double> CudaTrainerRunner::download_walkers() {
  return f64_ ? f64_->download_walkers() : f32_->download_walkers();
}

void CudaTrainerRunner::upload_walkers(const double* h_walkers_b_x_d, std::size_t count) {
  if (f64_) f64_->upload_walkers(h_walkers_b_x_d, count);
  else f32_->upload_walkers(h_walkers_b_x_d, count);
}

std::vector<double> CudaTrainerRunner::download_params() {
  return f64_ ? f64_->download_params() : f32_->download_params();
}

void CudaTrainerRunner::upload_params(const double* h_params, std::size_t count) {
  if (f64_) f64_->upload_params(h_params, count);
  else f32_->upload_params(h_params, count);
}

std::vector<double> CudaTrainerRunner::download_local_energies() {
  return f64_ ? f64_->download_local_energies() : f32_->download_local_energies();
}

}  // namespace ferminet::cuda
