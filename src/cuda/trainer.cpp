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
void GpuTrainer<T>::set_spinor_ghf_spec(ham::SpinorGhfSpec spec) {
  ghf_spec_ = std::move(spec);
  has_ghf_spec_ = true;
}

template <typename T>
void GpuTrainer<T>::set_custom_so_ecp_specs(
    std::unordered_map<std::string, ham::SOECPAtomSpec> specs) {
  custom_so_ecp_specs_ = std::move(specs);
}

template <typename T>
double GpuTrainer<T>::mcmc_width() const noexcept {
  if (spinor_sampler_) return spinor_sampler_->move_width();
  return (lower(cfg_.mcmc.kernel) == "legacy") ? sampler_state_.legacy_width
                                               : sampler_state_.host.width;
}

template <typename T>
void GpuTrainer<T>::build_system_and_hamiltonian() {
  if (cfg_.system.states > 0) {
    throw std::invalid_argument(
        "GpuTrainer currently targets single-state VMC (system.states == 0); use CPU Trainer for multi-state ensembles");
  }
  const auto& rc = cfg_.system.relativistic;
  const std::string rh = lower(rc.hamiltonian);
  const bool is_zora_so = (rh == "zora_so");
  const bool is_so_ecp = (rh == "so_ecp");
  const bool use_so = is_zora_so || rc.spin_orbit;
  const bool use_spinor = is_zora_so || is_so_ecp || use_so || cfg_.network.spinor;

  if (cfg_.network.complex_output && !use_spinor) {
    throw std::invalid_argument(
        "GpuTrainer currently targets real scalar wavefunctions or 2-component complex spinor wavefunctions");
  }
  if (cfg_.network.symmetry_projection.enabled) {
    throw std::invalid_argument("GpuTrainer does not yet enable symmetry_projection; use CPU Trainer");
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

  if (rh == "zora") {
    hopts.relativistic = rc.spin_orbit ? ham::RelativisticHamiltonianKind::kZoraSo
                                       : ham::RelativisticHamiltonianKind::kZora;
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
    hopts.pp_type.clear();
  }

  if (!hopts.pp_type.empty() || hopts.relativistic == ham::RelativisticHamiltonianKind::kSoEcp) {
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
  cpu_ham_ = std::make_unique<ham::LocalEnergyEvaluator>(sys_, hopts);
  sys_ = cpu_ham_->effective_system();
  ham_ = std::make_unique<GpuLocalEnergy<T>>(*cpu_ham_);
  if (use_spinor || cfg_.observables.breit_pauli) {
    rel_engine_ = std::make_unique<GpuRelativisticEngine<T>>(ctx_, *cpu_ham_);
  }
}

template <typename T>
void GpuTrainer<T>::build_wavefunction() {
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
  const bool psiformer = lower(nc.network_type) == "psiformer";
  net::JastrowKind jkind = net::JastrowKind::kNone;
  if (jas == "spatial_ee") {
    jkind = net::JastrowKind::kSpatialEE;
  } else if (jas == "simple_ee" || (jas == "default" && psiformer)) {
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
      sc.spin_in_backbone =
          (static_cast<int>(sys_.num_electrons()) <= rc.spin_backbone_max_electrons) ? 1 : 0;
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
    sc.symmetry_center = (sys_.atoms.size() == 1) ? sys_.atoms[0].coords
                                                  : std::array<double, 3>{0.0, 0.0, 0.0};

    sc.num_layers = static_cast<std::size_t>(nc.psiformer.num_layers);
    sc.num_heads = static_cast<std::size_t>(nc.psiformer.num_heads);
    sc.heads_dim = static_cast<std::size_t>(nc.psiformer.heads_dim);
    sc.mlp_hidden_dims.assign(nc.psiformer.mlp_hidden_dims.begin(),
                              nc.psiformer.mlp_hidden_dims.end());
    const std::string nt = lower(nc.psiformer.norm_type);
    if (nt == "rms") sc.norm_type = net::SpinorNormKind::kRmsNorm;
    else if (nt == "none") sc.norm_type = net::SpinorNormKind::kNone;
    else if (nt == "layer") sc.norm_type = net::SpinorNormKind::kLayerNorm;
    else sc.norm_type = nc.psiformer.use_layer_norm ? net::SpinorNormKind::kLayerNorm
                                                    : net::SpinorNormKind::kNone;
    sc.norm_position = (lower(nc.psiformer.norm_position) == "pre")
                           ? net::SpinorNormPosition::kPre
                           : net::SpinorNormPosition::kPost;
    sc.final_norm = nc.psiformer.final_norm;
    sc.mlp_linear_out = nc.psiformer.mlp_linear_out;
    sc.residual_init_scale = nc.psiformer.residual_init_scale;

    sc.ferminet_hidden_dims.clear();
    for (const auto& hd : nc.ferminet.hidden_dims) {
      sc.ferminet_hidden_dims.emplace_back(static_cast<std::size_t>(hd.first),
                                           static_cast<std::size_t>(hd.second));
    }

    auto cpu_sp = std::make_shared<net::SpinorWavefunction>(sys_, sc, opts_.seed);
    cpu_wf_init_ = cpu_sp;
    auto gpu_sp = std::make_unique<GpuSpinorWavefunction<T>>(ctx_, *cpu_sp);
    const std::size_t ne = sys_.num_electrons();
    const std::size_t g_sz = gpu_sp->group_size();
    const std::size_t jet_chunk = std::max<std::size_t>(16, ((ne >= 14) ? 128 : 256) / std::max<std::size_t>(g_sz, 1));
    const std::size_t vjp_chunk = jet_chunk;
    gpu_sp->set_chunk_sizes(std::max<std::size_t>(64, 4096 / std::max<std::size_t>(g_sz, 1)),
                            jet_chunk, vjp_chunk);
    spinor_wf_ = gpu_sp.get();
    wf_ = std::move(gpu_sp);
  } else {
    net::FeatureLayerConfig feat;
    feat.kind = pbc ? net::FeatureLayerKind::kPbc : net::FeatureLayerKind::kStandard;
    feat.rescale_inputs = nc.rescale_inputs;
    feat.zora_features = nc.zora_features;

    net::EnvelopeConfig env;
    env.kind = parse_envelope_kind(nc.envelope, pbc);

    std::shared_ptr<GpuWavefunction<T>> base_gpu;
    if (psiformer) {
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
          pc.residual_init_scale =
              1.0 / std::sqrt(2.0 * static_cast<double>(std::max<std::size_t>(pc.num_layers, 1)));
        }
      }
      auto cpu_p = std::make_shared<net::PsiformerWavefunction>(sys_, pc, opts_.seed);
      cpu_wf_init_ = cpu_p;
      base_gpu = std::make_shared<GpuPsiformer<T>>(ctx_, *cpu_p);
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
      base_gpu = std::make_shared<GpuFermiNet<T>>(ctx_, *cpu_f);
    }

    const std::size_t ne = sys_.num_electrons();
    const std::size_t jet_chunk = (ne >= 14) ? 128 : 256;
    const std::size_t vjp_chunk = (ne >= 14) ? 128 : 256;
    base_gpu->set_chunk_sizes(4096, jet_chunk, vjp_chunk);
    inner_gpu_wf_ = base_gpu;

    if (use_zora && rc.nuclear_singularity) {
      wf_ = std::make_unique<GpuNuclearSingularityWavefunction<T>>(
          ctx_, inner_gpu_wf_, sys_, rc.singularity_radius, 0, rc.speed_of_light);
      wf_->set_chunk_sizes(4096, jet_chunk, vjp_chunk);
    } else {
      // Transfer unique ownership via thin forwarding or direct creation:
      // Note: `inner_gpu_wf_` is kept alive ONLY when wrapped; when unwrapped, move raw ptr into `wf_`!
      inner_gpu_wf_.reset();
      if (psiformer) {
        wf_ = std::make_unique<GpuPsiformer<T>>(
            ctx_, dynamic_cast<const net::PsiformerWavefunction&>(*cpu_wf_init_));
      } else {
        wf_ = std::make_unique<GpuFermiNet<T>>(
            ctx_, dynamic_cast<const net::FermiNetWavefunction&>(*cpu_wf_init_));
      }
      wf_->set_chunk_sizes(4096, jet_chunk, vjp_chunk);
    }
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
  if (spinor_wf_) {
    const auto& rc = cfg_.system.relativistic;
    const std::string rh = lower(rc.hamiltonian);
    const bool use_spin_samp = (rh == "zora_so" || rh == "so_ecp" || rc.spin_orbit ||
                                mc.spin_sampling || spinor_wf_->is_continuous_spin());
    net::SpinorMcmcConfig smc_cfg;
    smc_cfg.steps = mc.steps;
    smc_cfg.move_width = mc.move_width;
    smc_cfg.scale_by_nuclear_distance = mc.scale_by_nuclear_distance;
    smc_cfg.spin_sampling = use_spin_samp;
    smc_cfg.spin_flips = mc.spin_flips;
    smc_cfg.marginalize_spins = use_spin_samp && (rc.marginal_spin_max_electrons > 0);
    smc_cfg.marginal_spin_max_electrons = rc.marginal_spin_max_electrons;
    spinor_sampler_ = std::make_unique<GpuSpinorSampler<T>>(
        ctx_, sys_, smc_cfg, static_cast<double>(std::max(1, mc.adapt_frequency)), 0.50);
    cplx_clipper_ = std::make_unique<GpuComplexLossClipper<T>>(lcfg);
  }
}

template <typename T>
void GpuTrainer<T>::build_optimizer() {
  const auto& oc = cfg_.optim;
  opt_type_ = lower(oc.optimizer);
  const std::size_t B = cfg_.batch_size;
  const std::size_t P = wf_->num_params();
  const auto& blocks = wf_->param_blocks();

  d_E_L_.resize(B, true, ctx_.stream());
  d_grad_weights_.resize(B, true, ctx_.stream());
  d_spring_eps_bar_.resize(B, true, ctx_.stream());
  if (spinor_wf_) {
    d_E_im_t_.resize(B, true, ctx_.stream());
    d_E_re_f64_.resize(B, true, ctx_.stream());
    d_E_im_f64_.resize(B, true, ctx_.stream());
    d_w_re_f64_.resize(B, true, ctx_.stream());
    d_w_im_f64_.resize(B, true, ctx_.stream());
  }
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
    const std::size_t dense_bytes = (spinor_wf_ ? 2ULL : 1ULL) * B * P * sizeof(T);
    spring_use_sharded_ = (!spinor_wf_) && (dense_bytes > opts_.spring_max_dense_bytes);
    if (!spring_use_sharded_ && B * P > 0) {
      d_spring_O_.resize(B * P, false, ctx_.stream());
      if (spinor_wf_) d_spring_O_im_.resize(B * P, false, ctx_.stream());
    }
  } else if (opt_type_ != "none") {
    throw std::invalid_argument(
        "GpuTrainer supports optim.optimizer in {spring, kfac, adam, lamb, none}; got: " +
        oc.optimizer);
  }
}

template <typename T>
void GpuTrainer<T>::init_walkers() {
  const std::size_t B = cfg_.batch_size;
  const std::size_t D = sys_.coord_dim();
  const std::size_t ne = sys_.num_electrons();
  core::PCG64 rng = core::PCG64::for_walker(opts_.seed, 0xC0FFEE, 0);
  const core::Tensor<double> h_w = ferminet::opt::init_electrons(sys_, B, cfg_.mcmc.init_width, rng);
  upload_walkers(h_w.data(), B * D);
  if (sys_.pbc.enabled) {
    sampler_->wrap_to_cell_batch(ctx_, B, d_R_.data());
  }
  if (spinor_wf_) {
    std::vector<double> h_sp(B * ne, 1.0);
    if (spinor_wf_->is_continuous_spin()) {
      constexpr double kTwoPi = 6.283185307179586476925286766559;
      for (std::size_t i = 0; i < B * ne; ++i) h_sp[i] = kTwoPi * rng.uniform_01();
    } else {
      const std::vector<double> can = sys_.canonical_spins();
      for (std::size_t b = 0; b < B; ++b) {
        for (std::size_t i = 0; i < ne; ++i) h_sp[b * ne + i] = can[i % can.size()];
      }
    }
    upload_spins(h_sp.data(), B * ne);
  }
  sampler_state_.invalidate_cache();
}

template <typename T>
void GpuTrainer<T>::initialize() {
  if (initialized_) return;
  cfg_.validate();
  build_system_and_hamiltonian();
  build_wavefunction();

#ifdef FERMINET_CUDA_TRAIN_HAS_HF
  const bool is_so_ecp = (lower(cfg_.system.relativistic.hamiltonian) == "so_ecp");
  if (lower(cfg_.pretrain.method) == "hf" && !sys_.pbc.enabled &&
      cfg_.system.ecp.empty() && !cfg_.system.gen_ecp.enabled &&
      !cfg_.system.pseudo_hamiltonian.enabled && !is_so_ecp) {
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
          if (opts_.verbose) {
            std::printf("[gpu_trainer] Spinor GHF (STO-3G) E = %.8f Ha\n", hf.energy);
          }
        }
      } catch (const std::exception& e) {
        if (opts_.verbose) {
          std::printf("[gpu_trainer] Spinor STO-3G unavailable: %s\n", e.what());
        }
      }
    } else if (!spinor_wf_ && !has_scf_spec_) {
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
  }
#endif
  if (has_scf_spec_ && !spinor_wf_) {
    scf_target_ = std::make_unique<GpuScfTarget<T>>(scf_spec_);
  }
  if (has_ghf_spec_ && spinor_wf_) {
    ghf_target_ = std::make_unique<GpuSpinorGhfTarget<T>>(ctx_, ghf_spec_);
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
    schema.is_complex = wf_->is_complex();
    schema.modern_sampler = (!spinor_wf_) && (lower(cfg_.mcmc.kernel) != "legacy");
    schema.smc_enabled = false;
    schema.optimizer = cfg_.optim.optimizer;
    schema.num_states = 0;
    schema.has_s2 = cfg_.observables.s2 && spinor_wf_;
    schema.has_spin_pmove = static_cast<bool>(spinor_wf_);
    schema.has_ema_energy = (cfg_.optim.ema_decay > 0.0);
    schema.has_zora_scaled = cfg_.observables.zora_scaled;
    schema.has_spin_orbit = cfg_.observables.spin_orbit;
    schema.has_bp_so_2e = cfg_.observables.bp_so_2e;
    schema.has_breit_pauli = cfg_.observables.breit_pauli;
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
        "[gpu_trainer] %s%s (%s on %s) | N_e=(%d,%d) atoms=%zu | params=%zu | B=%zu | opt=%s%s | ham=%s\n",
        cfg_.network.network_type.c_str(), spinor_wf_ ? "(spinor)" : "",
        cuda_precision_name(opts_.precision), ctx_.props().name.c_str(), sys_.nspins[0],
        sys_.nspins[1], sys_.num_atoms(), wf_->num_params(), cfg_.batch_size,
        cfg_.optim.optimizer.c_str(), spring_use_sharded_ ? "(sharded)" : "",
        cfg_.system.relativistic.hamiltonian.c_str());
  }
}

template <typename T>
vmc::PretrainHistory GpuTrainer<T>::pretrain(int iterations) {
  initialize();
  vmc::PretrainHistory hist;
  const int iters = (iterations >= 0) ? iterations : cfg_.pretrain.iterations;
  if (lower(cfg_.pretrain.method) != "hf" || iters <= 0 || t_ > 0) return hist;

  // VRAM 2-Component Spinor GHF Orbital-MSE Pretraining:
  if (spinor_wf_) {
    if (!ghf_target_ || !ghf_target_->valid()) {
      if (opts_.verbose) std::printf("[gpu_trainer] spinor pretrain skipped: no GHF reference\n");
      return hist;
    }
    const auto t0 = Clock::now();
    const std::size_t B = cfg_.batch_size;
    const std::size_t ne = sys_.num_electrons();
    const std::size_t P = wf_->num_params();

    DeviceBuffer<double> d_tgt_re(B * ne * ne);
    DeviceBuffer<double> d_tgt_im(B * ne * ne);
    DeviceBuffer<T> d_pgrad(P, true, ctx_.stream());

    ferminet::opt::AdamConfig pre_acfg;
    pre_acfg.lr = {3.0e-4, 0.0, 1.0};
    opt::GpuAdamOptimizer<T> pre_adam(pre_acfg, P, 0.0);
    pre_adam.init(ctx_, P);

    net::SpinorMcmcConfig pre_mcfg;
    pre_mcfg.steps = 1;
    pre_mcfg.move_width = 0.02;
    pre_mcfg.scale_by_nuclear_distance = cfg_.mcmc.scale_by_nuclear_distance;
    pre_mcfg.spin_sampling = true;
    pre_mcfg.spin_flips = 1;
    pre_mcfg.marginalize_spins = false;
    GpuSpinorSampler<T> pre_sp_sampler(ctx_, sys_, pre_mcfg, 1000.0, 0.50);

    const double scf_frac = std::clamp(cfg_.pretrain.scf_fraction, 0.0, 1.0);
    const int every = std::max(1, iters / 10);
    hist.losses.reserve(static_cast<std::size_t>(iters));
    hist.pmoves.reserve(static_cast<std::size_t>(iters));

    for (int s = 0; s < iters; ++s) {
      ghf_target_->eval_target_and_slogdet_batch(
          ctx_, B, d_R_.data(), d_spins_f64_.data(), spinor_wf_->is_continuous_spin(),
          d_tgt_re.data(), d_tgt_im.data(), nullptr, nullptr);
      const double loss = spinor_wf_->eval_ghf_orbitals_mse_grad_batch(
          ctx_, B, d_R_.data(), d_spins_f64_.data(), d_tgt_re.data(), d_tgt_im.data(),
          d_pgrad.data());
      pre_adam.step(ctx_, wf_->d_params(), d_pgrad.data(), P, loss, 0.0);

      GpuSpinorSamplerStats mst{};
      if (scf_frac >= 0.5) {
        mst = pre_sp_sampler.step_ghf_reference(
            ctx_, *ghf_target_, spinor_wf_->is_continuous_spin(), B, d_R_.data(),
            d_spins_f64_.data(), opts_.seed + 77ULL, static_cast<std::uint64_t>(s));
      } else {
        mst = pre_sp_sampler.step_spinor(
            ctx_, *spinor_wf_, B, d_R_.data(), d_spins_f64_.data(),
            opts_.seed + 77ULL, static_cast<std::uint64_t>(s), false);
      }
      spinor_wf_->ensure_default_spins(ctx_, B);
      FERMINET_CUDA_CHECK(cudaMemcpyAsync(
          spinor_wf_->d_spins(), d_spins_f64_.data(), B * ne * sizeof(double),
          cudaMemcpyDeviceToDevice, ctx_.stream()));

      hist.losses.push_back(loss);
      hist.pmoves.push_back(mst.pmove);
      if (opts_.verbose && (s % every == 0 || s == iters - 1)) {
        std::printf("[gpu_pretrain] iter %5d | spinor GHF MSE = %.6e | pmove = %.3f\n",
                    s, loss, mst.pmove);
      }
    }
    if (spring_) spring_->init(ctx_, P, wf_->d_params());
    ctx_.synchronize();
    if (opts_.verbose) {
      std::printf("[gpu_trainer] spinor pretrain (GPU GHF MSE, %d iters) done in %.2f s\n",
                  iters, ms_since(t0) / 1e3);
    }
    return hist;
  }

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

  // Re-initialize SPRING anchor params if NullspaceAnchor is active after pretraining:
  if (spring_) {
    spring_->init(ctx_, P, wf_->d_params());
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
                                    bool reuse_cached_psi,
                                    double* spin_pmove_out) {
  if (spin_pmove_out != nullptr) *spin_pmove_out = 0.0;
  if (spinor_wf_ && spinor_sampler_) {
    const std::size_t B = cfg_.batch_size;
    const std::size_t ne = sys_.num_electrons();
    const GpuSpinorSamplerStats st = spinor_sampler_->step_spinor(
        ctx_, *spinor_wf_, B, d_R_.data(), d_spins_f64_.data(), opts_.seed, step_idx, should_adapt);
    spinor_wf_->ensure_default_spins(ctx_, B);
    FERMINET_CUDA_CHECK(cudaMemcpyAsync(
        spinor_wf_->d_spins(), d_spins_f64_.data(), B * ne * sizeof(double),
        cudaMemcpyDeviceToDevice, ctx_.stream()));
    if (spin_pmove_out != nullptr) *spin_pmove_out = st.spin_pmove;
    return st.pmove;
  }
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
void GpuTrainer<T>::evaluate_relativistic_observables_gpu(std::uint64_t step_idx,
                                                          bool grad_cached,
                                                          train::TrainStepStats& st) {
  const std::size_t B = cfg_.batch_size;
  const std::size_t D = sys_.coord_dim();
  if (B == 0) return;

  if (cfg_.observables.zora_scaled && cpu_ham_->zora().active()) {
    if (spinor_wf_ && rel_engine_) {
      DeviceArenaScope scope(ctx_.arena());
      double* d_gr = grad_cached ? d_grad_r_re_f64_.data() : ctx_.arena().alloc<double>(B * D);
      double* d_gi = grad_cached ? d_grad_r_im_f64_.data() : ctx_.arena().alloc<double>(B * D);
      if (!grad_cached) {
        double* d_ph = ctx_.arena().alloc<double>(B);
        double* d_la = ctx_.arena().alloc<double>(B);
        spinor_wf_->eval_jet_with_spins_fp64_batch(
            ctx_, B, d_R_.data(), d_spins_f64_.data(), d_ph, d_la, d_gr, d_gi, nullptr, nullptr, nullptr);
      }
      double* d_ibp = ctx_.arena().alloc<double>(B);
      double* d_op = ctx_.arena().alloc<double>(B);
      rel_engine_->eval_scaled_zora_d_ibp_complex_batch(ctx_, B, d_R_.data(), d_gr, d_gi, d_ibp);
      rel_engine_->eval_scaled_zora_d_op_spinor_batch(
          ctx_, *spinor_wf_, B, d_R_.data(), d_spins_f64_.data(), d_op);
      detail::mean_f64_columns_cuda(ctx_, B, 1, d_ibp, &st.zora_d_ibp);
      detail::mean_f64_columns_cuda(ctx_, B, 1, d_op, &st.zora_d);
      st.zora_scaled_energy = st.energy / (1.0 + st.zora_d_ibp);
    } else {
      DeviceArenaScope scope(ctx_.arena());
      T* d_gr = grad_cached ? d_grad_r_scalar_.data() : ctx_.arena().alloc<T>(B * D);
      if (!grad_cached) {
        T* d_s = ctx_.arena().alloc<T>(B);
        T* d_la = ctx_.arena().alloc<T>(B);
        T* d_lap = ctx_.arena().alloc<T>(B);
        wf_->eval_jet_batch(ctx_, B, d_R_.data(), d_s, d_la, d_gr, d_lap, nullptr);
      }
      T* d_ibp_t = ctx_.arena().alloc<T>(B);
      T* d_op_t = ctx_.arena().alloc<T>(B);
      ham_->eval_scaled_zora_d_ibp_batch(ctx_, B, d_R_.data(), d_gr, nullptr, d_ibp_t);
      ham_->eval_scaled_zora_d_op_batch(ctx_, B, d_R_.data(), jet_fn_, d_op_t);
      std::vector<T> h_ibp(B), h_op(B);
      FERMINET_CUDA_CHECK(cudaMemcpyAsync(h_ibp.data(), d_ibp_t, B * sizeof(T),
                                          cudaMemcpyDeviceToHost, ctx_.stream()));
      FERMINET_CUDA_CHECK(cudaMemcpyAsync(h_op.data(), d_op_t, B * sizeof(T),
                                          cudaMemcpyDeviceToHost, ctx_.stream()));
      ctx_.synchronize();
      double s_ibp = 0.0, s_op = 0.0;
      for (std::size_t b = 0; b < B; ++b) {
        s_ibp += static_cast<double>(h_ibp[b]);
        s_op += static_cast<double>(h_op[b]);
      }
      st.zora_d_ibp = s_ibp / static_cast<double>(B);
      st.zora_d = s_op / static_cast<double>(B);
      st.zora_scaled_energy = st.energy / (1.0 + st.zora_d_ibp);
    }
  }

  if (cfg_.observables.spin_orbit && spinor_wf_ && rel_engine_) {
    DeviceArenaScope scope(ctx_.arena());
    double* d_obs4 = ctx_.arena().alloc<double>(B * 4);
    const std::array<double, 3> ctr =
        cfg_.observables.has_spin_orbit_center
            ? cfg_.observables.spin_orbit_center
            : ((sys_.atoms.size() == 1) ? sys_.atoms[0].coords : std::array<double, 3>{0.0, 0.0, 0.0});
    rel_engine_->eval_spin_orbit_observable_batch(
        ctx_, *spinor_wf_, B, d_R_.data(), d_spins_f64_.data(), ctr,
        rel_engine_->has_so_ecp(), d_obs4);
    double m4[4]{};
    detail::mean_f64_columns_cuda(ctx_, B, 4, d_obs4, m4);
    st.e_so = m4[0];
    st.sz = m4[1];
    st.lz = m4[2];
    st.jz = m4[3];
  }

  if (cfg_.observables.bp_so_2e && spinor_wf_ && rel_engine_ && !spinor_wf_->is_continuous_spin()) {
    DeviceArenaScope scope(ctx_.arena());
    double* d_obs3 = ctx_.arena().alloc<double>(B * 3);
    rel_engine_->eval_bp_so_2e_observable_batch(
        ctx_, *spinor_wf_, B, d_R_.data(), d_spins_f64_.data(),
        cfg_.observables.bp_so_2e_width,
        cfg_.system.relativistic.marginal_spin_max_electrons > 0, d_obs3);
    double m3[3]{};
    detail::mean_f64_columns_cuda(ctx_, B, 3, d_obs3, m3);
    st.bp_sso = m3[0];
    st.bp_soo = m3[1];
    st.bp_so_2e = m3[2];
  }

  if (cfg_.observables.s2 && spinor_wf_ && rel_engine_ && !spinor_wf_->is_continuous_spin()) {
    DeviceArenaScope scope(ctx_.arena());
    double* d_s2 = ctx_.arena().alloc<double>(B);
    rel_engine_->eval_marginalized_s2_batch(ctx_, *spinor_wf_, B, d_R_.data(), d_s2);
    detail::mean_f64_columns_cuda(ctx_, B, 1, d_s2, &st.s2);
  }

  if (cfg_.observables.breit_pauli && !spinor_wf_ && rel_engine_) {
    (void)step_idx;
    DeviceArenaScope scope(ctx_.arena());
    double* d_obs6 = ctx_.arena().alloc<double>(B * 6);
    rel_engine_->eval_breit_pauli_scalar_batch(
        ctx_, *wf_, B, d_R_.data(), cfg_.observables.breit_pauli_width, d_obs6);
    double m6[6]{};
    detail::mean_f64_columns_cuda(ctx_, B, 6, d_obs6, m6);
    st.bp_mv = m6[0];
    st.bp_d1 = m6[1];
    st.bp_d2 = m6[2];
    st.bp_ssc = m6[3];
    st.bp_oo = m6[4];
    st.bp_total = m6[5];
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
  double spin_pmove = 0.0;
  const double pmove =
      run_mcmc_step(step_idx, /*should_adapt=*/true, sampler_state_.cache_valid, &spin_pmove);
  ctx_.synchronize();
  const double mcmc_ms = ms_since(t_m0);

  train::TrainStepStats st;
  bool grad_cached = false;

  if (spinor_wf_ && rel_engine_) {
    // 2A. Spinor ZORA-SOC / SO-ECP Local Energy + Complex TV Outlier Clipping:
    const auto t_e0 = Clock::now();
    const bool is_so_ecp = rel_engine_->has_so_ecp();
    const bool cache_g = (!is_so_ecp) && cfg_.observables.zora_scaled;
    if (cache_g) {
      d_grad_r_re_f64_.resize(B * D, false, ctx_.stream());
      d_grad_r_im_f64_.resize(B * D, false, ctx_.stream());
    }
    if (is_so_ecp) {
      rel_engine_->eval_so_ecp_energy_batch(
          ctx_, *spinor_wf_, B, d_R_.data(), d_spins_f64_.data(),
          opts_.seed ^ 0xE1E1ULL, step_idx, d_E_re_f64_.data(), d_E_im_f64_.data());
    } else {
      rel_engine_->eval_zora_so_energy_batch(
          ctx_, *spinor_wf_, B, d_R_.data(), d_spins_f64_.data(), d_E_re_f64_.data(),
          d_E_im_f64_.data(), cache_g ? d_grad_r_re_f64_.data() : nullptr,
          cache_g ? d_grad_r_im_f64_.data() : nullptr);
      grad_cached = cache_g;
    }

    const bool need_grad_w = (opt_type_ == "adam" || opt_type_ == "lamb" || opt_type_ == "kfac");
    const GpuComplexLossStats clstats = cplx_clipper_->clip_and_weight(
        ctx_, B, d_E_re_f64_.data(), d_E_im_f64_.data(),
        need_grad_w ? d_w_re_f64_.data() : nullptr,
        need_grad_w ? d_w_im_f64_.data() : nullptr);
    detail::cast_f64_to_t_cuda<T>(ctx_, B, d_E_re_f64_.data(), d_E_L_.data());
    const double energy_ms = ms_since(t_e0);

    // 3A. Complex Spinor Parameter VJP + Optimizer Update:
    const auto t_u0 = Clock::now();
    if (opt_type_ == "adam") {
      spinor_wf_->eval_param_grad_complex_batch(
          ctx_, B, d_R_.data(), d_spins_f64_.data(), d_w_re_f64_.data(), d_w_im_f64_.data(),
          d_grad_.data());
      st.opt = adam_->step(ctx_, wf_->d_params(), d_grad_.data(), P, clstats.energy_mean_re,
                           clstats.energy_var);
    } else if (opt_type_ == "lamb") {
      spinor_wf_->eval_param_grad_complex_batch(
          ctx_, B, d_R_.data(), d_spins_f64_.data(), d_w_re_f64_.data(), d_w_im_f64_.data(),
          d_grad_.data());
      st.opt = lamb_->step(ctx_, wf_->d_params(), d_grad_.data(), P, clstats.energy_mean_re,
                           clstats.energy_var);
    } else if (opt_type_ == "kfac") {
      const int cov_every = std::max(1, kfac_->config().cov_update_every);
      const bool need_cov = (kfac_->step_count() % cov_every == 0);
      spinor_wf_->eval_param_grad_complex_batch(
          ctx_, B, d_R_.data(), d_spins_f64_.data(), d_w_re_f64_.data(), d_w_im_f64_.data(),
          d_grad_.data(), {}, {}, need_cov ? &kfac_stats_ : nullptr);
      const auto kfac_inputs =
          need_cov ? make_kfac_inputs<T>(kfac_stats_) : std::vector<opt::GpuKfacBlockInput<T>>{};
      st.opt = kfac_->step(ctx_, wf_->d_params(), d_grad_.data(), kfac_inputs, B,
                           clstats.energy_mean_re, clstats.energy_var);
    } else if (opt_type_ == "spring") {
      detail::cast_f64_to_t_cuda<T>(ctx_, B, d_E_im_f64_.data(), d_E_im_t_.data());
      spinor_wf_->eval_param_grad_complex_batch(
          ctx_, B, d_R_.data(), d_spins_f64_.data(), nullptr, nullptr, nullptr,
          d_spring_O_.matrix_view(B, P), d_spring_O_im_.matrix_view(B, P));
      st.opt = spring_->step_complex_inplace(
          ctx_, wf_->d_params(), d_spring_O_.matrix_view(B, P), d_spring_O_im_.matrix_view(B, P),
          d_E_L_.data(), d_E_im_t_.data(), nullptr);
    }
    ctx_.synchronize();
    st.energy = clstats.energy_mean_re;
    st.energy_imag = clstats.energy_mean_im;
    st.variance = clstats.energy_var;
    st.energy_time_ms = energy_ms;
    st.update_time_ms = ms_since(t_u0);
  } else {
    // 2B. Scalar (Non-Relativistic or Scalar ZORA) VRAM Local Energy + Clipping:
    const auto t_e0 = Clock::now();
    const bool cache_g = cfg_.observables.zora_scaled && cpu_ham_->zora().active();
    if (cache_g) d_grad_r_scalar_.resize(B * D, false, ctx_.stream());
    ham_->eval_batch(ctx_, B, d_R_.data(), jet_fn_, log_psi_fn_, opts_.seed ^ 0xE1E1ULL, step_idx,
                     d_E_L_.data(), nullptr, nullptr, cache_g ? d_grad_r_scalar_.data() : nullptr);
    grad_cached = cache_g;

    const bool need_grad_w = (opt_type_ == "adam" || opt_type_ == "lamb" || opt_type_ == "kfac");
    const bool need_spring_eps = (opt_type_ == "spring" && !spring_use_sharded_);
    const GpuLossStats lstats = clipper_->clip_and_weight(
        ctx_, B, d_E_L_.data(), need_grad_w ? d_grad_weights_.data() : nullptr,
        need_spring_eps ? d_spring_eps_bar_.data() : nullptr);
    const double energy_ms = ms_since(t_e0);

    // 3B. Scalar VRAM Parameter VJP + Optimizer Update:
    const auto t_u0 = Clock::now();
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
        st.opt = spring_->step_column_sharded(ctx_, wf_->d_params(), B, P, shard_fn, d_E_L_.data(),
                                              nullptr, shard_cols);
      }
      sampler_state_.invalidate_cache();
    }
    ctx_.synchronize();
    st.energy = lstats.energy_mean;
    st.variance = lstats.energy_var;
    st.energy_time_ms = energy_ms;
    st.update_time_ms = ms_since(t_u0);
  }

  st.step = t_;
  st.pmove = pmove;
  st.spin_pmove = spin_pmove;
  st.mcmc_width = mcmc_width();
  st.mcmc_time_ms = mcmc_ms;
  st.finite = std::isfinite(st.energy) && std::isfinite(st.variance);
  if (st.finite) ew_.update(st.energy);
  st.ewmean = ew_.mean;
  st.ewvar = ew_.variance;

  if (cfg_.optim.ema_decay > 0.0 && t_ >= cfg_.optim.iterations / 2) {
    std::vector<double> cur_p = download_params();
    if (!ema_initialized_ || ema_params_.size() != P) {
      ema_params_ = std::move(cur_p);
      ema_initialized_ = true;
    } else {
      const double dec = cfg_.optim.ema_decay;
      for (std::size_t j = 0; j < P; ++j) {
        ema_params_[j] = dec * ema_params_[j] + (1.0 - dec) * cur_p[j];
      }
    }
    st.ema_energy = st.ewmean;
  }

  evaluate_relativistic_observables_gpu(step_idx, grad_cached, st);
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
  if (spinor_wf_ && rel_engine_) {
    if (rel_engine_->has_so_ecp()) {
      rel_engine_->eval_so_ecp_energy_batch(
          ctx_, *spinor_wf_, B, d_R_.data(), d_spins_f64_.data(), opts_.seed ^ 0xEEEEULL,
          static_cast<std::uint64_t>(t_), d_E_re_f64_.data(), d_E_im_f64_.data());
    } else {
      rel_engine_->eval_zora_so_energy_batch(
          ctx_, *spinor_wf_, B, d_R_.data(), d_spins_f64_.data(), d_E_re_f64_.data(),
          d_E_im_f64_.data());
    }
    detail::cast_f64_to_t_cuda<T>(ctx_, B, d_E_re_f64_.data(), d_E_L_.data());
    const GpuComplexLossStats cls =
        cplx_clipper_->clip_and_weight(ctx_, B, d_E_re_f64_.data(), d_E_im_f64_.data());
    return {cls.energy_mean_re, cls.energy_var};
  }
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
    if (spinor_wf_ && rel_engine_) {
      if (rel_engine_->has_so_ecp()) {
        rel_engine_->eval_so_ecp_energy_batch(
            ctx_, *spinor_wf_, B, d_R_.data(), d_spins_f64_.data(), opts_.seed ^ 0xE1E1ULL,
            static_cast<std::uint64_t>(t_), d_E_re_f64_.data(), d_E_im_f64_.data());
      } else {
        rel_engine_->eval_zora_so_energy_batch(
            ctx_, *spinor_wf_, B, d_R_.data(), d_spins_f64_.data(), d_E_re_f64_.data(),
            d_E_im_f64_.data());
      }
    } else {
      ham_->eval_batch(ctx_, B, d_R_.data(), jet_fn_, log_psi_fn_, opts_.seed ^ 0xE1E1ULL,
                       static_cast<std::uint64_t>(t_), d_E_L_.data());
    }
  });

  rep.param_grad_ms = time_gpu_ms([&] {
    if (spinor_wf_) {
      spinor_wf_->eval_param_grad_complex_batch(
          ctx_, B, d_R_.data(), d_spins_f64_.data(), d_w_re_f64_.data(), d_w_im_f64_.data(),
          d_grad_tmp.data());
    } else {
      wf_->eval_param_grad_batch(ctx_, B, d_R_.data(), d_grad_weights_.data(), d_grad_tmp.data());
    }
  });

  // Save walkers + spins + params + optimizer state so `benchmark()` has zero side effects:
  const std::size_t ne = sys_.num_electrons();
  DeviceBuffer<T> saved_R(B * D), saved_params(P);
  DeviceBuffer<double> saved_spins(spinor_wf_ ? B * ne : 0);
  FERMINET_CUDA_CHECK(cudaMemcpyAsync(saved_R.data(), d_R_.data(), B * D * sizeof(T),
                                      cudaMemcpyDeviceToDevice, ctx_.stream()));
  if (spinor_wf_) {
    FERMINET_CUDA_CHECK(cudaMemcpyAsync(saved_spins.data(), d_spins_f64_.data(),
                                        B * ne * sizeof(double), cudaMemcpyDeviceToDevice,
                                        ctx_.stream()));
  }
  FERMINET_CUDA_CHECK(cudaMemcpyAsync(saved_params.data(), wf_->d_params(), P * sizeof(T),
                                      cudaMemcpyDeviceToDevice, ctx_.stream()));
  ctx_.synchronize();

  const std::int64_t saved_t = t_;
  const auto saved_ew = ew_;
  const double saved_width = sampler_state_.host.width;
  const double saved_leg_width = sampler_state_.legacy_width;
  const double saved_sp_width = spinor_sampler_ ? spinor_sampler_->move_width() : 0.02;

  ferminet::opt::AdamState saved_adam;
  std::vector<double> saved_kfac_vel;
  std::int64_t saved_kfac_step = 0;
  ferminet::opt::SpringState saved_spring;
  if (adam_) saved_adam = adam_->download_state(ctx_);
  if (lamb_) saved_adam = lamb_->download_state(ctx_);
  if (kfac_) {
    saved_kfac_vel.resize(P, 0.0);
    kfac_->download_velocities(ctx_, saved_kfac_vel.data());
    saved_kfac_step = kfac_->step_count();
  }
  if (spring_) saved_spring = spring_->download_state(ctx_);

  rep.mcmc_ms = time_gpu_ms([&] {
    run_mcmc_step(0xBE7C4ULL, /*should_adapt=*/false, /*reuse_cached_psi=*/false);
  });

  FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_R_.data(), saved_R.data(), B * D * sizeof(T),
                                      cudaMemcpyDeviceToDevice, ctx_.stream()));
  if (spinor_wf_) {
    FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_spins_f64_.data(), saved_spins.data(),
                                        B * ne * sizeof(double), cudaMemcpyDeviceToDevice,
                                        ctx_.stream()));
    FERMINET_CUDA_CHECK(cudaMemcpyAsync(spinor_wf_->d_spins(), saved_spins.data(),
                                        B * ne * sizeof(double), cudaMemcpyDeviceToDevice,
                                        ctx_.stream()));
  }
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
  if (spinor_wf_) {
    FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_spins_f64_.data(), saved_spins.data(),
                                        B * ne * sizeof(double), cudaMemcpyDeviceToDevice,
                                        ctx_.stream()));
    FERMINET_CUDA_CHECK(cudaMemcpyAsync(spinor_wf_->d_spins(), saved_spins.data(),
                                        B * ne * sizeof(double), cudaMemcpyDeviceToDevice,
                                        ctx_.stream()));
  }
  FERMINET_CUDA_CHECK(cudaMemcpyAsync(wf_->d_params(), saved_params.data(), P * sizeof(T),
                                      cudaMemcpyDeviceToDevice, ctx_.stream()));
  t_ = saved_t;
  ew_ = saved_ew;
  sampler_state_.host.width = saved_width;
  sampler_state_.legacy_width = saved_leg_width;
  if (spinor_sampler_) spinor_sampler_->set_move_width(saved_sp_width);
  sampler_state_.invalidate_cache();
  if (adam_) adam_->upload_state(ctx_, saved_adam);
  if (lamb_) lamb_->upload_state(ctx_, saved_adam);
  if (kfac_) {
    kfac_->upload_velocities(ctx_, saved_kfac_vel.data());
    kfac_->set_step_count(saved_kfac_step);
  }
  if (spring_) spring_->upload_state(ctx_, saved_spring);
  ctx_.synchronize();

  return rep;
}

template <typename T>
void GpuTrainer<T>::log_step(const train::TrainStepStats& st) {
  if (csv_ && (cfg_.log.stats_frequency <= 1 || st.step % cfg_.log.stats_frequency == 0)) {
    ferminet::opt::TrainStatsRow row;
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
    row.s2 = st.s2;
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
    csv_->write_row(row, false);
  }
  if (opts_.verbose && opts_.print_every > 0 && st.step % opts_.print_every == 0) {
    std::printf(
        "step %6lld | E = %+.6f | var = %.4e | ewm = %+.6f | pmove = %.3f | w = %.4f | %7.2f ms"
        " (mcmc %.2f, E_L %.2f, opt %.2f)\n",
        static_cast<long long>(st.step), st.energy, st.variance, st.ewmean, st.pmove, st.mcmc_width,
        st.step_time_ms, st.mcmc_time_ms, st.energy_time_ms, st.update_time_ms);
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
core::Tensor<double> GpuTrainer<T>::download_spins() {
  initialize();
  const std::size_t B = cfg_.batch_size;
  const std::size_t ne = sys_.num_electrons();
  core::Tensor<double> out({B, ne}, false);
  if (spinor_wf_ && d_spins_f64_.size() == B * ne) {
    d_spins_f64_.download(out.data(), B * ne, ctx_.stream());
    ctx_.synchronize();
  } else {
    const std::vector<double> can = sys_.canonical_spins();
    for (std::size_t b = 0; b < B; ++b) {
      for (std::size_t i = 0; i < ne; ++i) out(b, i) = can[i % can.size()];
    }
  }
  return out;
}

template <typename T>
void GpuTrainer<T>::upload_spins(const double* h_spins_b_x_ne, std::size_t count) {
  const std::size_t B = cfg_.batch_size;
  const std::size_t ne = sys_.num_electrons();
  if (count != B * ne) {
    throw std::invalid_argument("GpuTrainer::upload_spins size mismatch");
  }
  d_spins_f64_.upload(h_spins_b_x_ne, count, ctx_.stream());
  if (spinor_wf_) {
    spinor_wf_->upload_spins(ctx_, B, h_spins_b_x_ne);
  }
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
  p.spins = download_spins();
  if (ema_initialized_ && !ema_params_.empty()) {
    core::Tensor<double> ema_t({ema_params_.size()}, false);
    std::copy(ema_params_.begin(), ema_params_.end(), ema_t.data());
    p.extra_tensors["ema_params"] = std::move(ema_t);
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
  if (spinor_wf_ && p.spins.rank() == 2 && p.spins.dim(0) == cfg_.batch_size &&
      p.spins.dim(1) == sys_.num_electrons()) {
    upload_spins(p.spins.data(), p.spins.size());
  }
  if (auto it_ema = p.extra_tensors.find("ema_params");
      it_ema != p.extra_tensors.end() && it_ema->second.size() == P) {
    ema_params_.assign(it_ema->second.data(), it_ema->second.data() + P);
    ema_initialized_ = true;
  }
  sampler_state_.host.width = p.mcmc_width;
  sampler_state_.legacy_width = p.mcmc_width;
  if (spinor_sampler_) spinor_sampler_->set_move_width(p.mcmc_width);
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

void CudaTrainerRunner::set_spinor_ghf_spec(ham::SpinorGhfSpec spec) {
  if (f64_) f64_->set_spinor_ghf_spec(std::move(spec));
  else f32_->set_spinor_ghf_spec(std::move(spec));
}

void CudaTrainerRunner::set_custom_so_ecp_specs(
    std::unordered_map<std::string, ham::SOECPAtomSpec> specs) {
  if (f64_) f64_->set_custom_so_ecp_specs(std::move(specs));
  else f32_->set_custom_so_ecp_specs(std::move(specs));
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

bool CudaTrainerRunner::is_spinor() const noexcept {
  return f64_ ? f64_->is_spinor() : f32_->is_spinor();
}

core::Tensor<double> CudaTrainerRunner::download_walkers() {
  return f64_ ? f64_->download_walkers() : f32_->download_walkers();
}

void CudaTrainerRunner::upload_walkers(const double* h_walkers_b_x_d, std::size_t count) {
  if (f64_) f64_->upload_walkers(h_walkers_b_x_d, count);
  else f32_->upload_walkers(h_walkers_b_x_d, count);
}

core::Tensor<double> CudaTrainerRunner::download_spins() {
  return f64_ ? f64_->download_spins() : f32_->download_spins();
}

void CudaTrainerRunner::upload_spins(const double* h_spins_b_x_ne, std::size_t count) {
  if (f64_) f64_->upload_spins(h_spins_b_x_ne, count);
  else f32_->upload_spins(h_spins_b_x_ne, count);
}

std::vector<double> CudaTrainerRunner::download_params() {
  return f64_ ? f64_->download_params() : f32_->download_params();
}

void CudaTrainerRunner::upload_params(const double* h_params, std::size_t count) {
  if (f64_) f64_->upload_params(h_params, count);
  else f32_->upload_params(h_params, count);
}

const std::vector<double>& CudaTrainerRunner::ema_params() const noexcept {
  return f64_ ? f64_->ema_params() : f32_->ema_params();
}

std::vector<double> CudaTrainerRunner::download_local_energies() {
  return f64_ ? f64_->download_local_energies() : f32_->download_local_energies();
}

}  // namespace ferminet::cuda
