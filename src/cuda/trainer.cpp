#include "ferminet/cuda/trainer.hpp"
#include "opt_landscape_sampling.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <unordered_set>

#include "ferminet/core/rng.hpp"
#include "ferminet/ham/hamiltonian.hpp"
#include "ferminet/net/ferminet.hpp"
#include "ferminet/net/fir_nodusformer.hpp"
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
      return MatmulPrecision::kDefaultFp32;
    case CudaPrecision::kTf32:
      return MatmulPrecision::kTensorTf32;
    case CudaPrecision::kPedanticFp32:
      return MatmulPrecision::kPedanticFp32;
  }
  return MatmulPrecision::kDefaultFp32;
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
      dst.d_diag_sum = bs.d_diag_sum.empty() ? nullptr : bs.d_diag_sum.data();
    }
  }
  return out;
}

}  // namespace

CudaPrecision parse_cuda_precision(const std::string& s) {
  const std::string n = lower(s);
  if (n == "fp32" || n == "float32" || n == "f32" || n == "single") return CudaPrecision::kFp32;
  if (n == "pedantic_fp32" || n == "strict_fp32") return CudaPrecision::kPedanticFp32;
  if (n == "fp64" || n == "float64" || n == "f64" || n == "double") return CudaPrecision::kFp64;
  if (n == "tf32" || n == "tensor32") return CudaPrecision::kTf32;
  throw std::invalid_argument(
      "Unknown CUDA precision '" + s + "' (expected fp32, pedantic_fp32, fp64, or tf32)");
}

const char* cuda_precision_name(CudaPrecision p) noexcept {
  switch (p) {
    case CudaPrecision::kFp32: return "fp32";
    case CudaPrecision::kFp64: return "fp64";
    case CudaPrecision::kTf32: return "tf32";
    case CudaPrecision::kPedanticFp32: return "pedantic_fp32";
  }
  return "fp32";
}

namespace {

bool is_gpu_point_group_symmetry_subconfig(const ferminet::opt::SymmetrySubConfig& sc) {
  if (!sc.enabled || sc.group.empty() || sc.irrep.empty()) return false;
  const std::string g = lower(sc.group);
  return (g == "c2v" || g == "d2h" || g == "d_inf_h" || g == "dinfh" || g == "c3v" || g == "cs");
}

std::optional<vmc::PointGroupSymmetryConfig> resolve_gpu_point_group_from_subconfig(
    const SystemSpec& sys,
    const ferminet::opt::SymmetrySubConfig& sc) {
  if (!is_gpu_point_group_symmetry_subconfig(sc)) return std::nullopt;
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

std::vector<net::SymmetryTerm> build_hard_projector_terms(
    const SystemSpec& sys,
    const ferminet::opt::SymmetrySubConfig& sp,
    std::array<double, 3>& origin_out) {
  origin_out = sp.origin;
  const std::string g = lower(sp.group);
  if (g == "cs") {
    const auto pg = vmc::build_cs_symmetry(sys, sp.irrep);
    origin_out = pg.origin;
    return net::involution_projection_terms(pg.ops[0].orthogonal_matrix(), pg.ops[0].target);
  }
  if (g == "c2v") {
    const auto pg = vmc::build_c2v_symmetry(sys, sp.irrep);
    origin_out = pg.origin;
    return {
        net::SymmetryTerm{net::identity_matrix_3x3(), 0.25},
        net::SymmetryTerm{pg.ops[0].orthogonal_matrix(), 0.25 * pg.ops[0].target},
        net::SymmetryTerm{pg.ops[1].orthogonal_matrix(), 0.25 * pg.ops[1].target},
        net::SymmetryTerm{pg.ops[2].orthogonal_matrix(), 0.25 * pg.ops[2].target},
    };
  }
  return train::build_symmetry_projection_terms(sp);
}

template <typename U>
GpuAnchorSpec<U> convert_cpu_ref_to_gpu_anchor(
    CudaContext& ctx,
    const SystemSpec& sys,
    const std::shared_ptr<const Wavefunction>& ref,
    double penalty_lambda,
    std::size_t n_cache,
    std::uint64_t seed,
    std::size_t idx,
    std::vector<std::shared_ptr<const void>>& owners_out) {
  const std::string nm = "anchor_" + std::to_string(idx);
  if (const auto* bwf = dynamic_cast<const vmc::BasisAnchorWavefunction*>(ref.get())) {
    auto gref = std::make_shared<GpuRefWavefunction<U>>(sys, bwf->ref_params());
    owners_out.push_back(gref);
    auto cache = sample_gpu_anchor_cache<U>(
        ctx, sys, gref->make_log_psi_fn(), std::max<std::size_t>(n_cache, 64),
        seed + 1000ULL + idx, 256, 300, 10, 0.35, /*use_harmonic_nuclear_scale=*/true, "gpu_gto_mcmc");
    return GpuAnchorSpec<U>::from_ref_wf(ctx, gref, penalty_lambda, std::move(cache), nm);
  }
  if (const auto* swf = dynamic_cast<const ham::ScfWavefunction*>(ref.get())) {
    auto gscf = std::make_shared<GpuScfTarget<U>>(swf->spec());
    owners_out.push_back(gscf);
    auto cache = sample_gpu_anchor_cache<U>(
        ctx, sys, gscf->make_log_psi_fn(), std::max<std::size_t>(n_cache, 64),
        seed + 1000ULL + idx, 256, 300, 10, 0.35, /*use_harmonic_nuclear_scale=*/true, "gpu_scf_mcmc");
    GpuAnchorSpec<U> sp;
    sp.name = nm;
    sp.penalty_lambda = penalty_lambda;
    sp.phi_log_psi_fn = gscf->make_log_psi_fn();
    sp.cache = std::move(cache);
    return sp;
  }
  if (const auto* nfwf = dynamic_cast<const net::NodusFormerWavefunction*>(ref.get())) {
    auto gnf = std::make_shared<GpuNodusFormer<U>>(ctx, *nfwf);
    owners_out.push_back(gnf);
    const GpuWavefunction<U>* ptr = gnf.get();
    GpuLogPsiBatchFn<U> fn = [ptr](CudaContext& c, std::size_t B, const U* d_R, U* d_s, U* d_la) {
      ptr->eval_log_psi_batch(c, B, d_R, d_s, d_la);
    };
    auto cache = sample_gpu_anchor_cache<U>(
        ctx, sys, fn, std::max<std::size_t>(n_cache, 64),
        seed + 1000ULL + idx, 256, 300, 10, 0.35, /*use_harmonic_nuclear_scale=*/true, "gpu_frozen_nodusformer");
    return GpuAnchorSpec<U>::from_frozen_nn(ctx, gnf, penalty_lambda, std::move(cache), nm);
  }
  if (const auto* fnfwf = dynamic_cast<const net::FirNodusFormerWavefunction*>(ref.get())) {
    auto gfnf = std::make_shared<GpuFirNodusFormer<U>>(ctx, *fnfwf);
    owners_out.push_back(gfnf);
    const GpuWavefunction<U>* ptr = gfnf.get();
    GpuLogPsiBatchFn<U> fn = [ptr](CudaContext& c, std::size_t B, const U* d_R, U* d_s, U* d_la) {
      ptr->eval_log_psi_batch(c, B, d_R, d_s, d_la);
    };
    auto cache = sample_gpu_anchor_cache<U>(
        ctx, sys, fn, std::max<std::size_t>(n_cache, 64),
        seed + 1000ULL + idx, 256, 300, 10, 0.35, /*use_harmonic_nuclear_scale=*/true, "gpu_frozen_fir_nodusformer");
    return GpuAnchorSpec<U>::from_frozen_nn(ctx, gfnf, penalty_lambda, std::move(cache), nm);
  }
  if (const auto* pwf = dynamic_cast<const net::PsiformerWavefunction*>(ref.get())) {
    auto gpsi = std::make_shared<GpuPsiformer<U>>(ctx, *pwf);
    owners_out.push_back(gpsi);
    const GpuWavefunction<U>* ptr = gpsi.get();
    GpuLogPsiBatchFn<U> fn = [ptr](CudaContext& c, std::size_t B, const U* d_R, U* d_s, U* d_la) {
      ptr->eval_log_psi_batch(c, B, d_R, d_s, d_la);
    };
    auto cache = sample_gpu_anchor_cache<U>(
        ctx, sys, fn, std::max<std::size_t>(n_cache, 64),
        seed + 1000ULL + idx, 256, 300, 10, 0.35, /*use_harmonic_nuclear_scale=*/true, "gpu_frozen_psiformer");
    return GpuAnchorSpec<U>::from_frozen_nn(ctx, gpsi, penalty_lambda, std::move(cache), nm);
  }
  if (const auto* fwf = dynamic_cast<const net::FermiNetWavefunction*>(ref.get())) {
    auto gfn = std::make_shared<GpuFermiNet<U>>(ctx, *fwf);
    owners_out.push_back(gfn);
    const GpuWavefunction<U>* ptr = gfn.get();
    GpuLogPsiBatchFn<U> fn = [ptr](CudaContext& c, std::size_t B, const U* d_R, U* d_s, U* d_la) {
      ptr->eval_log_psi_batch(c, B, d_R, d_s, d_la);
    };
    auto cache = sample_gpu_anchor_cache<U>(
        ctx, sys, fn, std::max<std::size_t>(n_cache, 64),
        seed + 1000ULL + idx, 256, 300, 10, 0.35, /*use_harmonic_nuclear_scale=*/true, "gpu_frozen_ferminet");
    return GpuAnchorSpec<U>::from_frozen_nn(ctx, gfn, penalty_lambda, std::move(cache), nm);
  }
  // Generic CPU Wavefunction fallback (evaluates host `eval_log_psi` when queried):
  owners_out.push_back(ref);
  const auto host_cache = vmc::sample_wavefunction_anchor_cache(
      *ref, std::max<std::size_t>(n_cache, 64), seed + 1000ULL + idx, 128, 300, 10, 0.35, "host_wf_cache");
  GpuAnchorSpec<U> sp;
  sp.name = nm;
  sp.penalty_lambda = penalty_lambda;
  sp.cache = GpuAnchorCache<U>::from_host(ctx, host_cache);
  const std::size_t ne = sys.num_electrons();
  const std::size_t D = sys.coord_dim();
  sp.phi_log_psi_fn = [ref, ne, D](CudaContext& c, std::size_t B, const U* d_R, U* d_s, U* d_la) {
    std::vector<U> h_R(B * D), h_s(B, U(0)), h_la(B, static_cast<U>(-INFINITY));
    FERMINET_CUDA_CHECK(cudaMemcpyAsync(h_R.data(), d_R, B * D * sizeof(U), cudaMemcpyDeviceToHost, c.stream()));
    c.synchronize();
    core::Arena arena(4ULL << 20);
    std::vector<double> r_d(D);
    for (std::size_t b = 0; b < B; ++b) {
      core::ArenaScope s(arena);
      for (std::size_t d = 0; d < D; ++d) r_d[d] = static_cast<double>(h_R[b * D + d]);
      const PsiVal pv = ref->eval_log_psi(core::ConstMatrixView(r_d.data(), ne, 3), arena);
      h_s[b] = static_cast<U>(pv.sign_or_phase);
      h_la[b] = static_cast<U>(pv.log_abs);
    }
    if (d_s != nullptr) {
      FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_s, h_s.data(), B * sizeof(U), cudaMemcpyHostToDevice, c.stream()));
    }
    if (d_la != nullptr) {
      FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_la, h_la.data(), B * sizeof(U), cudaMemcpyHostToDevice, c.stream()));
    }
    c.synchronize();
  };
  return sp;
}

template <typename T>
GpuSingleElectronBatchFn<T> make_gpu_se_fn(const GpuWavefunction<T>* wf_ptr) {
  if (wf_ptr == nullptr || !wf_ptr->supports_single_electron_batch()) return {};
  return [wf_ptr](CudaContext& c, std::size_t b, const T* d_r, std::size_t ng, std::size_t qtot,
                  const int* d_gw, const int* d_ge, const int* d_gq, const int* d_mg,
                  const T* d_mp, T* d_s, T* d_la) {
    wf_ptr->eval_single_electron_batch(c, b, d_r, ng, qtot, d_gw, d_ge, d_gq, d_mg, d_mp, d_s, d_la);
  };
}

GpuTrainerOptions normalize_trainer_options(GpuTrainerOptions opts) {
  if (opts.device_ids.empty()) {
    opts.device_ids.push_back(opts.device_id);
  }
  std::unordered_set<int> seen;
  seen.reserve(opts.device_ids.size());
  for (int id : opts.device_ids) {
    if (id < 0) {
      throw std::invalid_argument("GpuTrainer: negative CUDA device_id in device_ids: " +
                                  std::to_string(id));
    }
    if (!seen.insert(id).second) {
      throw std::invalid_argument("GpuTrainer: duplicate CUDA device_id in device_ids: " +
                                  std::to_string(id));
    }
  }
  validate_gpu_device_ids(opts.device_ids);
  opts.device_id = opts.device_ids.front();
  return opts;
}

}  // namespace

// =============================================================================
// GpuTrainer<T>::GpuShard (Replica State for Ranks 1 .. G-1)
// =============================================================================

template <typename T>
struct GpuTrainer<T>::GpuShard {
  int rank = 0;
  int device_id = 0;
  std::size_t walker_offset = 0;
  std::size_t walker_count = 0;

  std::unique_ptr<CudaContext> ctx;
  std::shared_ptr<GpuWavefunction<T>> raw_wf;
  std::shared_ptr<GpuWavefunction<T>> base_wf;
  std::shared_ptr<GpuWavefunction<T>> wf;
  GpuLogPsiBatchFn<T> log_psi_fn;
  GpuJetBatchFn<T> jet_fn;
  GpuValGradBatchFn<T> val_grad_fn;
  GpuSingleElectronBatchFn<T> se_fn;
  std::unique_ptr<GpuLocalEnergy<T>> ham;
  std::unique_ptr<GpuSampler<T>> sampler;
  GpuSamplerState<T> sampler_state;
  std::unique_ptr<GpuScfTarget<T>> scf_target;
  std::unique_ptr<GpuSymmetryPenalty<T>> symm_penalty;
  std::unique_ptr<GpuSymmetryObservable<T>> symm_obs;
  GpuSymmetryEvalCache<T> symm_cache;

  DeviceBuffer<T> d_R;
  DeviceBuffer<T> d_E_L;
  DeviceBuffer<T> d_E_eff;
  DeviceBuffer<T> d_sign;
  DeviceBuffer<T> d_log_abs;
  DeviceBuffer<T> d_grad_weights;
  DeviceBuffer<T> d_grad;
  DeviceBuffer<T> d_spring_O;
  DeviceKfacStats<T> kfac_stats;
  DeviceKfacStats<T> kfac_stats_sub;
  DeviceKfacStats<T> kfac_stats_rem;
  DeviceBuffer<T> d_sub_R;
  DeviceBuffer<T> d_sub_O;
  DeviceBuffer<std::size_t> d_sub_idx;
  DeviceBuffer<T> d_oos_R;
  DeviceBuffer<std::size_t> d_oos_idx;
  DeviceBuffer<std::size_t> d_rem_idx;
  DeviceBuffer<T> d_rem_R;
  DeviceBuffer<T> d_sub_w;
  DeviceBuffer<T> d_rem_w;
  DeviceBuffer<T> d_grad_rem;
  PinnedHostBuffer<std::size_t> h_idx_pinned;
  DeviceBuffer<T> d_last_good_R;
  DeviceBuffer<T> d_sgdr_best_R;
  DeviceBuffer<T> d_tmp_log_abs;
  DeviceBuffer<T> d_tmp_w;
  vmc::SamplerDiagnostics last_diag{};

  ~GpuShard() noexcept {
    (void)cudaSetDevice(device_id);
    d_tmp_w = DeviceBuffer<T>{};
    d_tmp_log_abs = DeviceBuffer<T>{};
    d_sgdr_best_R = DeviceBuffer<T>{};
    d_last_good_R = DeviceBuffer<T>{};
    d_grad_rem = DeviceBuffer<T>{};
    d_rem_w = DeviceBuffer<T>{};
    d_sub_w = DeviceBuffer<T>{};
    d_rem_R = DeviceBuffer<T>{};
    d_rem_idx = DeviceBuffer<std::size_t>{};
    d_oos_idx = DeviceBuffer<std::size_t>{};
    d_oos_R = DeviceBuffer<T>{};
    d_sub_idx = DeviceBuffer<std::size_t>{};
    d_sub_O = DeviceBuffer<T>{};
    d_sub_R = DeviceBuffer<T>{};
    kfac_stats_rem = DeviceKfacStats<T>{};
    kfac_stats_sub = DeviceKfacStats<T>{};
    kfac_stats = DeviceKfacStats<T>{};
    d_spring_O = DeviceBuffer<T>{};
    d_grad = DeviceBuffer<T>{};
    d_grad_weights = DeviceBuffer<T>{};
    d_log_abs = DeviceBuffer<T>{};
    d_sign = DeviceBuffer<T>{};
    d_E_eff = DeviceBuffer<T>{};
    d_E_L = DeviceBuffer<T>{};
    d_R = DeviceBuffer<T>{};
    symm_cache = GpuSymmetryEvalCache<T>{};
    symm_obs.reset();
    symm_penalty.reset();
    scf_target.reset();
    sampler.reset();
    sampler_state = GpuSamplerState<T>{};
    ham.reset();
    wf.reset();
    base_wf.reset();
    raw_wf.reset();
    ctx.reset();
  }
};

// =============================================================================
// GpuTrainer<T>
// =============================================================================

template <typename T>
GpuTrainer<T>::GpuTrainer(ferminet::opt::FermiNetConfig cfg, GpuTrainerOptions opts)
    : cfg_(std::move(cfg)),
      opts_(normalize_trainer_options(std::move(opts))),
      device_ids_(opts_.device_ids),
      ctx_(opts_.device_id, opts_.arena_bytes, to_matmul_precision(opts_.precision)) {
  cfg_.sync_subconfigs();
}

template <typename T>
GpuTrainer<T>::~GpuTrainer() {
  clear_multi_gpu_exec_hooks();
  worker_pool_.reset();
  comm_.reset();
  shards_.clear();
  shard_ctxs_.clear();
  (void)cudaSetDevice(ctx_.device_id());
}

template <typename T>
void GpuTrainer<T>::wire_multi_gpu_exec_hooks() noexcept {
  if (!multi_gpu_active()) {
    clear_multi_gpu_exec_hooks();
    return;
  }
  if (ekspring_) {
    ekspring_->curvature().set_multi_gpu_exec(worker_pool_.get(), &shard_ctxs_, comm_.get());
  }
  if (kspring_) {
    kspring_->curvature().set_multi_gpu_exec(worker_pool_.get(), &shard_ctxs_, comm_.get());
  }
  if (kfac_) {
    kfac_->set_multi_gpu_exec(worker_pool_.get(), &shard_ctxs_, comm_.get());
  }
}

template <typename T>
void GpuTrainer<T>::clear_multi_gpu_exec_hooks() noexcept {
  if (ekspring_) ekspring_->curvature().set_multi_gpu_exec(nullptr, nullptr, nullptr);
  if (kspring_) kspring_->curvature().set_multi_gpu_exec(nullptr, nullptr, nullptr);
  if (kfac_) kfac_->set_multi_gpu_exec(nullptr, nullptr, nullptr);
}

template <typename T>
std::size_t GpuTrainer<T>::symm_cache_hits() const noexcept {
  std::size_t total = symm_cache_.hits();
  for (const auto& sh : shards_) {
    if (sh) total += sh->symm_cache.hits();
  }
  return total;
}

template <typename T>
std::size_t GpuTrainer<T>::symm_cache_misses() const noexcept {
  std::size_t total = symm_cache_.misses();
  for (const auto& sh : shards_) {
    if (sh) total += sh->symm_cache.misses();
  }
  return total;
}

template <typename T>
void GpuTrainer<T>::set_scf_spec(ham::ScfSpec spec) {
  scf_spec_ = std::move(spec);
  has_scf_spec_ = true;
}

template <typename T>
void GpuTrainer<T>::set_fde_spec(const ham::FDEPotentialSpec& spec) {
  if (initialized_) {
    throw std::logic_error("GpuTrainer::set_fde_spec must be called before initialize(); use update_fde() after initialize()");
  }
  spec.validate();
  fde_spec_ = spec;
}

template <typename T>
void GpuTrainer<T>::update_fde(const ham::FDEPotentialSpec& spec) {
  spec.validate();
  fde_spec_ = spec;
  if (initialized_) {
    if (cpu_ham_) cpu_ham_->update_fde(spec);
    if (ham_) {
      ctx_.bind_device();
      ham_->update_fde(ctx_, spec);
    }
    for (auto& sh : shards_) {
      sh->ctx->bind_device();
      if (sh->ham) sh->ham->update_fde(*sh->ctx, spec);
    }
    ctx_.bind_device();
  }
}

template <typename T>
void GpuTrainer<T>::set_custom_ecp(const std::string& symbol, const ham::ECPAtomSpec& spec) {
  if (initialized_) {
    throw std::logic_error("GpuTrainer::set_custom_ecp must be called before initialize()");
  }
  custom_ecp_specs_[symbol] = spec;
}

template <typename T>
void GpuTrainer<T>::set_custom_ecps(std::unordered_map<std::string, ham::ECPAtomSpec> specs) {
  if (initialized_) {
    throw std::logic_error("GpuTrainer::set_custom_ecps must be called before initialize()");
  }
  for (auto& kv : specs) {
    custom_ecp_specs_[kv.first] = std::move(kv.second);
  }
}

template <typename T>
void GpuTrainer<T>::set_pp_per_element(std::unordered_map<std::string, std::string> pp_map) {
  if (initialized_) {
    throw std::logic_error("GpuTrainer::set_pp_per_element must be called before initialize()");
  }
  pp_per_element_ = std::move(pp_map);
}

template <typename T>
void GpuTrainer<T>::set_core_hole_spec(ham::CoreOrbitalSpec spec) {
  if (initialized_) {
    throw std::logic_error("GpuTrainer::set_core_hole_spec must be called before initialize()");
  }
  spec.validate(false);
  core_hole_spec_ = std::move(spec);
}

template <typename T>
void GpuTrainer<T>::set_anchor_references(std::vector<std::shared_ptr<const Wavefunction>> refs,
                                          std::shared_ptr<const Wavefunction> pretrain_target_ref) {
  anchor_refs_ = std::move(refs);
  pretrain_target_ref_ = std::move(pretrain_target_ref);
}

template <typename T>
void GpuTrainer<T>::set_point_group_symmetry(vmc::PointGroupSymmetryConfig symm_cfg) {
  explicit_symm_cfg_ = std::move(symm_cfg);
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
  if ((use_spinor || (!rh.empty() && rh != "none")) && cfg_.system.states >= 2) {
    throw std::invalid_argument(
        "GpuTrainer: relativistic and 2c spinor VMC require single-state mode (system.states <= 1)");
  }
  if (cfg_.optim.objective != "vmc" && cfg_.optim.objective != "vmc_overlap") {
    throw std::invalid_argument(
        "GpuTrainer supports optim.objective in {'vmc', 'vmc_overlap'}; use CPU Trainer for 'wqmc'");
  }
  if (cfg_.optim.objective == "vmc_overlap" && cfg_.system.states <= 1) {
    throw std::invalid_argument("objective='vmc_overlap' requires system.states >= 2");
  }
  num_states_ = static_cast<std::size_t>(std::max(cfg_.system.states, 1));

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
  hopts.custom_ecp_specs = custom_ecp_specs_;
  hopts.pp_per_element = pp_per_element_;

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
  const std::string ntype = lower(nc.network_type);
  const bool psiformer = (ntype == "psiformer");
  const bool nodusformer = (ntype == "nodusformer" || ntype == "fast_psiformer_lowrank");
  const bool fir_nodusformer = (ntype == "fir_nodusformer" || ntype == "fire_nodusformer");
  net::JastrowKind jkind = net::JastrowKind::kNone;
  if (use_spinor && (nodusformer || fir_nodusformer)) {
    throw std::invalid_argument(
        "2-component spinor wavefunctions support 'psiformer' or 'ferminet' backbones, not '" +
        nc.network_type + "'");
  }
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
    auto gpu_sp = std::make_shared<GpuSpinorWavefunction<T>>(ctx_, *cpu_sp);
    const std::size_t ne = sys_.num_electrons();
    const std::size_t g_sz = gpu_sp->group_size();
    const std::size_t jet_chunk =
        std::max<std::size_t>(16, ((ne >= 14) ? 128 : 256) / std::max<std::size_t>(g_sz, 1));
    const std::size_t vjp_chunk = jet_chunk;
    gpu_sp->set_chunk_sizes(std::max<std::size_t>(64, 4096 / std::max<std::size_t>(g_sz, 1)),
                            jet_chunk, vjp_chunk);
    spinor_wf_ = gpu_sp.get();
    raw_wf_ = gpu_sp;
    base_wf_ = gpu_sp;
    wf_ = gpu_sp;
  } else {
    net::FeatureLayerConfig feat;
    feat.kind = pbc ? net::FeatureLayerKind::kPbc : net::FeatureLayerKind::kStandard;
    feat.rescale_inputs = nc.rescale_inputs;
    feat.zora_features = nc.zora_features;

    net::EnvelopeConfig env;
    env.kind = parse_envelope_kind(nc.envelope, pbc);

    const std::size_t states_cfg = static_cast<std::size_t>(std::max(cfg_.system.states, 0));
    if (ntype == "lapnet") {
      auto cpu = std::make_shared<net::LapNetWavefunction>(sys_, train::make_lapnet_config(nc, env), opts_.seed);
      cpu_wf_init_ = cpu;
      base_wf_ = std::make_shared<GpuLapNet<T>>(ctx_, *cpu);
    } else if (nodusformer) {
      net::NodusFormerConfig nf;
      nf.determinants = static_cast<std::size_t>(nc.determinants);
      nf.states = states_cfg;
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

      auto cpu_nf = std::make_shared<net::NodusFormerWavefunction>(sys_, nf, opts_.seed);
      cpu_wf_init_ = cpu_nf;
      base_wf_ = std::make_shared<GpuNodusFormer<T>>(ctx_, *cpu_nf);
    } else if (fir_nodusformer) {
      net::FirNodusFormerConfig fnf;
      fnf.determinants = static_cast<std::size_t>(nc.determinants);
      fnf.states = states_cfg;
      fnf.bias_orbitals = nc.bias_orbitals;
      fnf.feature_layer = feat;
      fnf.envelope = env;
      fnf.jastrow = jkind;
      fnf.num_layers = static_cast<std::size_t>(nc.fir_nodusformer.num_layers);
      fnf.embed_dim = static_cast<std::size_t>(nc.fir_nodusformer.embed_dim);
      fnf.num_heads = static_cast<std::size_t>(nc.fir_nodusformer.num_heads);
      fnf.heads_dim = static_cast<std::size_t>(nc.fir_nodusformer.heads_dim);
      fnf.qk_dim = static_cast<std::size_t>(nc.fir_nodusformer.qk_dim);
      fnf.mlp_hidden_dims.assign(nc.fir_nodusformer.mlp_hidden_dims.begin(),
                                 nc.fir_nodusformer.mlp_hidden_dims.end());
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
      auto cpu_fnf = std::make_shared<net::FirNodusFormerWavefunction>(sys_, fnf, opts_.seed);
      cpu_wf_init_ = cpu_fnf;
      base_wf_ = std::make_shared<GpuFirNodusFormer<T>>(ctx_, *cpu_fnf);
    } else if (psiformer) {
      net::PsiformerConfig pc;
      pc.determinants = static_cast<std::size_t>(nc.determinants);
      pc.states = states_cfg;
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
      base_wf_ = std::make_shared<GpuPsiformer<T>>(ctx_, *cpu_p);
    } else {
      net::FermiNetConfig fc;
      fc.determinants = static_cast<std::size_t>(nc.determinants);
      fc.states = states_cfg;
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
      base_wf_ = std::make_shared<GpuFermiNet<T>>(ctx_, *cpu_f);
    }

    // Scale internal auto-chunking conservatively with electron count so peak arena usage stays < 4 GiB:
    const std::size_t ne = sys_.num_electrons();
    std::size_t log_psi_chunk = 4096;
    std::size_t jet_chunk = (ne >= 14) ? 128 : 256;
    std::size_t vjp_chunk = (ne >= 14) ? 128 : 256;
    if (nodusformer || fir_nodusformer) {
      log_psi_chunk = (ne >= 150) ? 512 : ((ne >= 80) ? 1024 : 4096);
      jet_chunk = (ne >= 150) ? 64 : ((ne >= 48) ? 128 : ((ne >= 24) ? 256 : ((ne >= 14) ? 512 : 1024)));
      vjp_chunk = (ne >= 150) ? 128 : ((ne >= 48) ? 256 : ((ne >= 24) ? 512 : 1024));
    } else if (opts_.precision == CudaPrecision::kFp32 && !psiformer &&
               base_wf_->num_params() < 100000) {
      ctx_.set_matmul_precision(MatmulPrecision::kPedanticFp32);
    }
    base_wf_->set_chunk_sizes(log_psi_chunk, jet_chunk, vjp_chunk);
    base_wf_->set_workspace_budget(opts_.workspace_bytes);

    if (use_zora && rc.nuclear_singularity) {
      inner_gpu_wf_ = base_wf_;
      base_wf_ = std::make_shared<GpuNuclearSingularityWavefunction<T>>(
          ctx_, inner_gpu_wf_, sys_, rc.singularity_radius, 0, rc.speed_of_light);
      base_wf_->set_chunk_sizes(log_psi_chunk, jet_chunk, vjp_chunk);
    }

    raw_wf_ = base_wf_;
    if (nc.symmetry_projection.enabled) {
      std::array<double, 3> proj_orig = nc.symmetry_projection.origin;
      auto terms = build_hard_projector_terms(sys_, nc.symmetry_projection, proj_orig);
      if (opts_.verbose && !sys_.atoms.empty()) {
        for (const auto& t : terms) {
          if (!net::verify_nuclear_symmetry(sys_, t.matrix, proj_orig, 1e-3)) {
            std::printf("[gpu_trainer] WARNING: symmetry_projection transform breaks nuclear symmetry (check primary_axis/origin)\n");
            break;
          }
        }
      }
      base_wf_ = std::make_shared<GpuSymmetryProjectedWavefunction<T>>(
          base_wf_, std::move(terms), proj_orig);
    }

    if (cfg_.system.states >= 2) {
      if (cfg_.optim.objective == "vmc_overlap") {
        wf_ = std::make_shared<GpuStateTraceWavefunction<T>>(base_wf_);
      } else {
        wf_ = std::make_shared<GpuTotalAnsatzWavefunction<T>>(base_wf_);
      }
    } else {
      wf_ = base_wf_;
    }
  }
  sample_coord_dim_ = wf_->system().coord_dim();

  const GpuWavefunction<T>* wf_ptr = wf_.get();
  log_psi_fn_ = [wf_ptr](CudaContext& c, std::size_t b, const T* d_r, T* d_s, T* d_la) {
    wf_ptr->eval_log_psi_batch(c, b, d_r, d_s, d_la);
  };
  jet_fn_ = [wf_ptr](CudaContext& c, std::size_t b, const T* d_r, T* d_s, T* d_la, T* d_g, T* d_lap,
                     const T* d_chol) {
    wf_ptr->eval_jet_batch(c, b, d_r, d_s, d_la, d_g, d_lap, d_chol);
  };
  val_grad_fn_ = [wf_ptr](CudaContext& c, std::size_t b, const T* d_r, T* d_s, T* d_la, T* d_g) {
    wf_ptr->eval_val_grad_batch(c, b, d_r, d_s, d_la, d_g);
  };
  se_fn_ = make_gpu_se_fn(wf_ptr);
}

template <typename T>
void GpuTrainer<T>::build_symmetry_and_observables() {
  symm_penalty_.reset();
  symm_obs_.reset();
  s2_eval_.reset();

  if (cfg_.system.states >= 2 || spinor_wf_) return;

  const auto& os = cfg_.optim.symmetry;
  const bool use_pg_dual_symm =
      explicit_symm_cfg_.has_value() || is_gpu_point_group_symmetry_subconfig(os);
  if (os.enabled && !use_pg_dual_symm) {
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
    if (!is_gpu_point_group_symmetry_subconfig(eff)) {
      auto obs_ops = train::build_symmetry_ops(eff, /*default_weight=*/1.0);
      if (!obs_ops.empty()) {
        auto eval = std::make_unique<GpuSymmetryObservable<T>>(std::move(obs_ops), eff.origin,
                                                               eff.log_ratio_clip);
        if (eval->num_static_ops() > 0) symm_obs_ = std::move(eval);
      }
    }
  }

  if (cfg_.optim.spin_energy != 0.0 || cfg_.observables.s2) {
    s2_eval_ = std::make_unique<GpuS2Evaluator<T>>(sys_);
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
        throw std::invalid_argument(
            "GpuTrainer: optim.core_hole.enabled=true with basis '" + ch.basis +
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
    core_hole_eval_ = std::make_unique<GpuCoreHoleProjector<T>>(sys_, std::move(orb), copts);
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
  sopts.sampler.smc_enabled = cfg_.smc.enabled;
  sopts.sampler.smc_ess_threshold = cfg_.smc.ess_threshold;
  sopts.sampler.smc_adaptive_steps = cfg_.smc.adaptive_steps;
  sopts.sampler.smc_min_steps = cfg_.smc.min_steps;
  sopts.sampler.smc_max_steps = cfg_.smc.max_steps;
  sopts.sampler.smc_pass_weights_to_optimizer = cfg_.smc.enabled;
  sopts.sampler.smc_log_weight_clip = cfg_.smc.log_weight_clip;

  sampler_ = std::make_unique<GpuSampler<T>>(wf_->system(), sopts);
  const std::size_t init_b = (local_batch_size_ > 0) ? local_batch_size_ : cfg_.batch_size;
  sampler_state_.init(init_b, sample_coord_dim_, mc.move_width, 0.0,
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
void GpuTrainer<T>::build_excited_objectives() {
  const auto& oc = cfg_.optim;
  active_symm_cfg_ = explicit_symm_cfg_;
  if (!active_symm_cfg_.has_value() && oc.symmetry.enabled) {
    active_symm_cfg_ = resolve_gpu_point_group_from_subconfig(sys_, oc.symmetry);
  }

  if (pretrain_target_ref_) {
    if (const auto* bwf = dynamic_cast<const vmc::BasisAnchorWavefunction*>(pretrain_target_ref_.get())) {
      gpu_pretrain_ref_ = std::make_shared<GpuRefWavefunction<T>>(sys_, bwf->ref_params());
    }
  }

  if (oc.objective == "vmc_overlap") {
    vmc::EnergyOverlapLossConfig ec;
    ec.clip_local_energy = oc.clip_local_energy;
    ec.clip_from_median = oc.clip_median;
    ec.center_at_clipped_energy = oc.center_at_clip;
    ec.overlap_penalty = oc.vmc_overlap.overlap_penalty;
    ec.overlap_weights = oc.vmc_overlap.weights;
    overlap_eval_ = std::make_unique<GpuEnergyOverlapEvaluator<T>>(ec);
    return;
  }

  const bool want_basis_or_symm = oc.basis_anchor.enabled || active_symm_cfg_.has_value();
  if (!want_basis_or_symm && !oc.maxmin_anchor.enabled) return;

  if (cfg_.system.states > 0) {
    throw std::invalid_argument(
        "GpuTrainer: basis_anchor / maxmin_anchor / point-group optim.symmetry require system.states == 0");
  }

  std::vector<std::shared_ptr<const Wavefunction>> refs = anchor_refs_;
  if ((oc.basis_anchor.enabled || oc.maxmin_anchor.enabled) && refs.empty() && has_scf_spec_) {
    refs.push_back(std::make_shared<ham::ScfWavefunction>(scf_spec_));
  }
  if ((oc.basis_anchor.enabled || oc.maxmin_anchor.enabled) && refs.empty()) {
    throw std::invalid_argument(
        "GpuTrainer: basis_anchor / maxmin_anchor require reference states via set_anchor_references() or set_scf_spec()");
  }
  anchor_refs_ = refs;

  if (want_basis_or_symm && !oc.maxmin_anchor.enabled) {
    std::vector<GpuAnchorSpec<T>> g_anchors;
    if (oc.basis_anchor.enabled) {
      const std::size_t n_c = static_cast<std::size_t>(std::max(oc.basis_anchor.anchor_batch_size, 64));
      for (std::size_t j = 0; j < refs.size(); ++j) {
        const double lam = (j < oc.basis_anchor.penalty_weights.size())
                               ? oc.basis_anchor.penalty_weights[j]
                               : 10.0;
        g_anchors.push_back(convert_cpu_ref_to_gpu_anchor<T>(
            ctx_, sys_, refs[j], lam, n_c, opts_.seed, j, gpu_anchor_owners_));
      }
    }
    GpuBasisAnchoredLossConfig bcfg;
    bcfg.anchor_batch_size =
        g_anchors.empty() ? 256 : std::min<std::size_t>(256, g_anchors[0].cache.n_cache);
    bcfg.clip_local_energy = oc.clip_local_energy;
    bcfg.clip_overlap = oc.basis_anchor.clip_overlap;
    bcfg.clip_from_median = oc.clip_median;
    bcfg.center_at_clipped_energy = oc.center_at_clip;
    bcfg.spin_energy = oc.spin_energy;
    bcfg.symmetry_config = active_symm_cfg_;
    anchor_eval_ = std::make_unique<GpuBasisAnchoredEvaluator<T>>(std::move(g_anchors), std::move(bcfg));
  } else if (oc.maxmin_anchor.enabled) {
    const std::size_t n_c = static_cast<std::size_t>(std::max(oc.maxmin_anchor.anchor_batch_size, 64));
    std::vector<GpuAnchorSpec<T>> g_refs;
    for (std::size_t p = 0; p < refs.size(); ++p) {
      g_refs.push_back(convert_cpu_ref_to_gpu_anchor<T>(
          ctx_, sys_, refs[p], oc.maxmin_anchor.penalty_weight, n_c, opts_.seed, p, gpu_anchor_owners_));
    }
    const std::size_t P_sub = g_refs.size();
    const std::size_t k_dim = std::max<std::size_t>(
        1, std::min<std::size_t>(static_cast<std::size_t>(std::max(oc.maxmin_anchor.num_targets, 1)), P_sub - 1));
    std::vector<double> lambdas(k_dim, oc.maxmin_anchor.penalty_weight);
    vmc::MaxMinLossConfig mcfg;
    mcfg.anchor_batch_size = std::min<std::size_t>(256, g_refs[0].cache.n_cache);
    mcfg.clip_local_energy = oc.clip_local_energy;
    mcfg.clip_overlap = oc.maxmin_anchor.m_clip;
    mcfg.clip_from_median = oc.clip_median;
    mcfg.center_at_clipped_energy = oc.center_at_clip;
    maxmin_eval_ = std::make_unique<GpuMaxMinEvaluator<T>>(std::move(g_refs), lambdas, mcfg);

    vmc::MaxMinScheduleConfig sc;
    sc.total_iterations = static_cast<int>(std::min<std::int64_t>(oc.iterations, 1 << 30));
    sc.u_lr = oc.maxmin_anchor.stiefel_lr;
    sc.u_update_every = std::max(1, oc.maxmin_anchor.stiefel_steps);
    sc.u_warmup_steps = std::min(sc.u_warmup_steps, sc.total_iterations / 4);
    sc.u_freeze_last_steps = std::min(sc.u_freeze_last_steps, sc.total_iterations / 4);
    sc.retraction = (lower(oc.maxmin_anchor.retraction) == "polar")
                        ? vmc::StiefelRetraction::kPolar
                        : vmc::StiefelRetraction::kCayley;
    maxmin_opt_ = std::make_unique<vmc::MaxMinAnchorOptimizer>(P_sub, k_dim, lambdas, sc);
  }
}

template <typename T>
void GpuTrainer<T>::build_optimizer() {
  const auto& oc = cfg_.optim;
  opt_type_ = lower(oc.optimizer);
  const std::size_t B = cfg_.batch_size;
  const std::size_t D = sample_coord_dim_;
  const std::size_t P = wf_->num_params();
  const auto& blocks = wf_->param_blocks();

  d_E_L_.resize(B, true, ctx_.stream());
  if ((cfg_.system.states < 2) && has_local_penalties()) {
    d_E_eff_.resize(B, true, ctx_.stream());
  }
  const auto& lcfg = oc.landscape;
  const ferminet::opt::EkSpringConfig resolved_ec = oc.resolved_ekspring_config();
  const bool want_lifecycle = (opt_type_ == "lifecycle_ekspring") || oc.lifecycle.enabled;
  const bool need_ekspring_log_abs =
      (cfg_.system.states < 2) &&
      (opt_type_ == "ekspring" || opt_type_ == "res" || opt_type_ == "proximal_ekspring" ||
       opt_type_ == "adam_ekspring" || opt_type_ == "lifecycle_ekspring") &&
      (resolved_ec.adaptive_fs_tr || resolved_ec.use_oos_trust_region ||
       (resolved_ec.use_geodesic &&
        (resolved_ec.geodesic_self_curvature || resolved_ec.geodesic_compare_tangent ||
         resolved_ec.geodesic_full_batch_vjp ||
         resolved_ec.geodesic_guard.min_ess > 0.0 ||
         resolved_ec.geodesic_guard.max_defect > 0.0)));
  const auto& r2cfg = oc.round2;
  const bool need_landscape_log_abs =
      (cfg_.system.states < 2) && !spinor_wf_ &&
      (lcfg.tempered_mcmc || lcfg.off_policy_steps > 1 || r2cfg.pt_active() || want_lifecycle ||
       (oc.ema_decay > 0.0 && lcfg.ema_eval_every > 0));
  const bool use_second_order =
      (cfg_.system.states < 2) && !spinor_wf_ && !anchor_eval_ && !maxmin_eval_ && !overlap_eval_ &&
      oc.second_order.any_enabled();
  if ((cfg_.system.states < 2) &&
      (has_local_penalties() || symm_obs_ != nullptr || s2_eval_ != nullptr ||
       need_ekspring_log_abs || need_landscape_log_abs || use_second_order)) {
    if (has_local_penalties() || symm_obs_ != nullptr || s2_eval_ != nullptr) {
      d_sign_.resize(B, true, ctx_.stream());
    }
    d_log_abs_.resize(B, true, ctx_.stream());
  }
  landscape_telemetry_ = LandscapeTelemetry{};
  landscape_telemetry_.current_alpha =
      (lcfg.tempered_mcmc && opt_type_ != "none")
          ? std::clamp(lcfg.alpha_init, lcfg.alpha_min, 2.0)
          : 2.0;
  landscape_telemetry_.last_mcmc_alpha = 2.0;
  landscape_telemetry_.pt_gamma =
      (r2cfg.pt_active() && opt_type_ != "none")
          ? std::clamp(r2cfg.pt_gamma_init, r2cfg.pt_gamma_min, 0.995)
          : 1.0;
  landscape_telemetry_.pt_min_alpha =
      (r2cfg.pt_active() && opt_type_ != "none")
          ? (2.0 * std::pow(landscape_telemetry_.pt_gamma, r2cfg.pt_rungs - 1))
          : 2.0;
  landscape_horizon_ = std::max<std::int64_t>(oc.iterations, 1);
  round2_horizon_ = std::max<std::int64_t>(
      (r2cfg.total_iterations > 0) ? r2cfg.total_iterations : oc.iterations, 1);
  pending_extra_mcmc_steps_ = 0;
  prev_step_was_tempered_ = false;
  prev_step_was_homotopy_deformed_ = false;
  pt_gamma_ = landscape_telemetry_.pt_gamma;
  prev_step_was_pt_ = false;
  last_pt_active_ = false;
  last_pt_rungs_ = 0;
  last_pt_rung_alphas_.clear();
  if (!spinor_wf_ && (cfg_.system.states < 2)) {
    if (lcfg.tempered_mcmc || lcfg.off_policy_steps > 1 || r2cfg.pt_active() || want_lifecycle) {
      d_is_weights_.resize(B, false, ctx_.stream());
      d_is_weights_f64_.resize(B, false, ctx_.stream());
    }
    if (r2cfg.pt_active()) {
      d_pt_alphas_f64_.resize(B, false, ctx_.stream());
    }
    if (lcfg.off_policy_steps > 1) {
      d_op_log_abs0_.resize(B, false, ctx_.stream());
      if (P > 0) d_op_prev_params_.resize(P, false, ctx_.stream());
      if (lcfg.tempered_mcmc || r2cfg.pt_active()) {
        d_is_base_weights_f64_.resize(B, false, ctx_.stream());
      }
    }
  }
  if ((cfg_.system.states < 2) && core_hole_eval_ != nullptr) {
    d_ch_n_f64_.resize(B, true, ctx_.stream());
    d_ch_excl_f64_.resize(B, true, ctx_.stream());
  }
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
    if (anchor_eval_ || maxmin_eval_ || overlap_eval_) {
      throw std::invalid_argument(
          "GpuTrainer: SPRING supports objective='vmc' without basis_anchor/maxmin/symmetry; use kfac, adam, or lamb");
    }
    spring_ = std::make_unique<opt::GpuSpringOptimizer<T>>(oc.spring, blocks);
    spring_->init(ctx_, P, wf_->d_params());
    spring_->set_rng_seed(opts_.seed);
    const std::size_t dense_bytes = (spinor_wf_ ? 2ULL : 1ULL) * B * P * sizeof(T);
    if (num_devices() > 1) {
      constexpr std::size_t kPhase1SpringMaxBytes = 512ULL * 1024ULL * 1024ULL;
      const std::size_t mgpu_cap = std::min(opts_.spring_max_dense_bytes, kPhase1SpringMaxBytes);
      if (dense_bytes > mgpu_cap) {
        throw std::invalid_argument(
            "GpuTrainer multi-GPU (Phase 1): SPRING dense score matrix (" +
            std::to_string((dense_bytes + (1ULL << 20) - 1) / (1ULL << 20)) +
            " MiB) exceeds Phase 1 cap (" + std::to_string(mgpu_cap / (1ULL << 20)) +
            " MiB); use optim.optimizer='ekspring', 'res', or 'kfac' for multi-GPU, "
            "or run SPRING on a single GPU (Phase 2 adds distributed block-Gram)");
      }
      spring_use_sharded_ = false;
    } else {
      spring_use_sharded_ = (!spinor_wf_) && (dense_bytes > opts_.spring_max_dense_bytes);
    }
    if (!spring_use_sharded_ && B * P > 0) {
      d_spring_O_.resize(B * P, false, ctx_.stream());
      if (spinor_wf_) d_spring_O_im_.resize(B * P, false, ctx_.stream());
    }
  } else if (opt_type_ == "kspring") {
    if (spinor_wf_) {
      throw std::invalid_argument(
          "GpuTrainer: K-SPRING targets real scalar wavefunctions; use kfac, spring, adam, or lamb for 2c spinors");
    }
    if (anchor_eval_ || maxmin_eval_ || overlap_eval_) {
      throw std::invalid_argument(
          "GpuTrainer: K-SPRING supports objective='vmc' without basis_anchor/maxmin/point-group symmetry; use kfac, adam, or lamb");
    }
    d_grad_.resize(P, true, ctx_.stream());
    kfac_stats_.init(blocks);
    kspring_ =
        std::make_unique<opt::GpuKSpringOptimizer<T>>(cfg_, blocks, P, &ctx_, wf_->d_params());
    const std::size_t r =
        std::min<std::size_t>(B, std::max<std::size_t>(1, oc.kspring.subsample_size));
    d_sub_R_.resize(r * D, false, ctx_.stream());
    d_sub_O_.resize(r * P, false, ctx_.stream());
    d_sub_idx_.resize(r, false, ctx_.stream());
  } else if (opt_type_ == "ekspring" || opt_type_ == "res" || opt_type_ == "proximal_ekspring" ||
             opt_type_ == "adam_ekspring" || opt_type_ == "lifecycle_ekspring") {
    if (spinor_wf_) {
      throw std::invalid_argument(
          "GpuTrainer: RES/EK-SPRING targets real scalar wavefunctions; use kfac, spring, adam, or lamb for 2c spinors");
    }
    if (maxmin_eval_ || overlap_eval_) {
      throw std::invalid_argument(
          "GpuTrainer: RES/EK-SPRING supports single-state 'vmc' and 'basis_anchor' (not maxmin/vmc_overlap); use kfac, adam, or lamb");
    }
    if (anchor_eval_ && want_lifecycle) {
      throw std::invalid_argument(
          "GpuTrainer: lifecycle_ekspring targets ground-state VMC only; use optim.optimizer='res' or 'ekspring' with basis_anchor");
    }
    d_grad_.resize(P, true, ctx_.stream());
    kfac_stats_.init(blocks);
    ekspring_ =
        std::make_unique<opt::GpuEkSpringOptimizer<T>>(cfg_, blocks, P, &ctx_, wf_->d_params());
    ekspring_->set_rng_seed(opts_.seed);
    if (oc.robust.ps_clip || want_lifecycle) {
      d_ps_energy_w_.resize(B, false, ctx_.stream());
    }
    const std::size_t r =
        std::min<std::size_t>(B, std::max<std::size_t>(1, resolved_ec.subsample_size));
    d_sub_R_.resize(r * D, false, ctx_.stream());
    d_sub_O_.resize(r * P, false, ctx_.stream());
    d_sub_idx_.resize(r, false, ctx_.stream());
    if ((resolved_ec.use_oos_trust_region || resolved_ec.geodesic_oos_guard) && B > r) {
      const std::size_t r_oos_req = (resolved_ec.oos_subsample_size > 0)
                                        ? static_cast<std::size_t>(resolved_ec.oos_subsample_size)
                                        : r;
      const std::size_t r_oos = std::min<std::size_t>(B - r, std::max<std::size_t>(1, r_oos_req));
      d_oos_R_.resize(r_oos * D, false, ctx_.stream());
      d_oos_idx_.resize(r_oos, false, ctx_.stream());
    }
    if (base_wf_ == wf_ &&
        (dynamic_cast<GpuNodusFormer<double>*>(wf_.get()) != nullptr ||
         dynamic_cast<GpuFirNodusFormer<double>*>(wf_.get()) != nullptr) &&
        sys_.num_electrons() > 108) {
      // The drift graph, forward graph and training arena have independent lifetimes.
      // Reserve the optimizer's whitened score matrix before sizing their walker batches.
      const std::size_t free_bytes = ctx_.free_and_total_vram().first;
      const std::size_t score_bytes = r * P * sizeof(T);
      const auto budget = free_bytes > score_bytes ? (free_bytes - score_bytes) / 4 : free_bytes / 4;
      if (opts_.workspace_bytes == 0) wf_->set_workspace_budget(std::max<std::size_t>(1, budget));
      const auto coord_cap = wf_->vjp_chunk_size();
      // Parameter VJP keeps multiple square Slater arrays plus ordered-pair intermediates.
      // Its calibrated chunk can shrink independently of the MCMC coordinate VJP.
      const auto ne = sys_.num_electrons();
      const auto matrix_bytes = wf_->determinants() * ne * ne * sizeof(T);
      const auto param_cap = std::max<std::size_t>(1, budget / (8 * matrix_bytes));
      wf_->set_chunk_sizes(0, 0, std::min(coord_cap, param_cap), coord_cap);
    }
  } else if (opt_type_ != "none") {
    throw std::invalid_argument(
        "GpuTrainer supports optim.optimizer in {spring, kfac, kspring, ekspring, res, adam_ekspring, lifecycle_ekspring, adam, lamb, none}; got: " +
        oc.optimizer);
  }
  lifecycle_restored_from_ckpt_ = false;
  if (want_lifecycle && ekspring_ && !spinor_wf_ && (cfg_.system.states < 2) &&
      !anchor_eval_ && !maxmin_eval_ && !overlap_eval_) {
    ferminet::opt::LifecycleOptConfig lfc = oc.lifecycle;
    lfc.enabled = true;
    const std::size_t r_sub =
        std::min<std::size_t>(B, std::max<std::size_t>(1, resolved_ec.subsample_size));
    const std::int64_t init_horizon =
        (lfc.total_iterations > 0) ? lfc.total_iterations : std::max<std::int64_t>(oc.iterations, 1);
    const std::size_t free_vram = ctx_.free_and_total_vram().first;
    lifecycle_ctrl_.initialize(
        lfc, static_cast<int>(sys_.num_electrons()), init_horizon, resolved_ec.alpha.alpha,
        r_sub, P, sizeof(T), free_vram);
  } else {
    lifecycle_ctrl_.disable();
  }
  sgdr_best_ema_energy_ = std::numeric_limits<double>::infinity();
  sgdr_has_best_ = false;
  sgdr_cycle_ema_energy_ = 0.0;
  sgdr_cycle_ema_init_ = false;
  sgdr_cycle_steps_ = 0;
  sgdr_last_cycle_ = -1;
  sgdr_restores_count_ = 0;
  sgdr_set_horizon((oc.robust.total_iterations > 0) ? oc.robust.total_iterations : oc.iterations);
  round2_set_horizon((oc.round2.total_iterations > 0) ? oc.round2.total_iterations : oc.iterations);

  second_order_.reset();
  if (use_second_order) {
    if (!spring_ && !ekspring_) {
      throw std::invalid_argument(
          "GpuTrainer: optim.second_order.{cs_tr,slm} requires spring or ekspring/adam_ekspring");
    }
    if (spring_ && spring_use_sharded_) {
      throw std::invalid_argument(
          "GpuTrainer: optim.second_order.{cs_tr,slm} with SPRING requires dense scores "
          "(B*P*sizeof(T) <= spring_max_dense_bytes); use optim.optimizer=ekspring for huge B*P");
    }
    second_order_ = std::make_unique<opt::GpuSecondOrderController<T>>(oc.second_order);
    if (spring_) {
      second_order_->initialize(spring_->current_base_nc(), spring_->current_base_damping());
    } else if (ekspring_) {
      second_order_->initialize(ekspring_->current_base_nc(), ekspring_->current_base_damping());
    }
  }
  if (multi_gpu_active()) {
    wire_multi_gpu_exec_hooks();
  }
}

template <typename T>
void GpuTrainer<T>::init_walkers() {
  const std::size_t B = cfg_.batch_size;
  const std::size_t D1 = sys_.coord_dim();
  const std::size_t ne = sys_.num_electrons();
  const std::size_t S = (cfg_.system.states >= 2) ? num_states_ : 1;
  core::Tensor<double> h_all({B, S * D1}, false);
  core::PCG64 rng = core::PCG64::for_walker(opts_.seed, 0xC0FFEE, 0);
  for (std::size_t s = 0; s < S; ++s) {
    const core::Tensor<double> h_w = ferminet::opt::init_electrons(sys_, B, cfg_.mcmc.init_width, rng);
    for (std::size_t b = 0; b < B; ++b) {
      std::memcpy(h_all.data() + b * S * D1 + s * D1, h_w.data() + b * D1, D1 * sizeof(double));
    }
  }
  upload_walkers(h_all.data(), B * sample_coord_dim_);
  if (sys_.pbc.enabled) {
    if (multi_gpu_active()) {
      worker_pool_->parallel_for([&](int g) {
        auto& c = rank_ctx(g);
        c.bind_device();
        rank_sampler(g).wrap_to_cell_batch(c, walker_partition_.counts[static_cast<std::size_t>(g)],
                                           rank_d_R(g));
      });
      ctx_.bind_device();
    } else {
      sampler_->wrap_to_cell_batch(ctx_, B, d_R_.data());
    }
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
  invalidate_all_sampler_caches();
}

template <typename T>
void GpuTrainer<T>::validate_multi_gpu_config_pre_build() const {
  if (num_devices() <= 1) return;
  const std::size_t G = device_ids_.size();
  if (cfg_.batch_size < G) {
    throw std::invalid_argument(
        "GpuTrainer multi-GPU (Phase 1): batch_size (" + std::to_string(cfg_.batch_size) +
        ") must be >= num_devices (" + std::to_string(G) + ")");
  }
  const auto& rc = cfg_.system.relativistic;
  const std::string rh = lower(rc.hamiltonian);
  const bool use_spinor = (rh == "zora_so") || (rh == "so_ecp") || rc.spin_orbit || cfg_.network.spinor;
  if (use_spinor) {
    throw std::invalid_argument(
        "GpuTrainer multi-GPU (Phase 1): spinor / spin-orbit / SO-ECP mode is not supported "
        "with num_devices() > 1");
  }
  if ((!rh.empty() && rh != "none") || cfg_.observables.zora_scaled || cfg_.observables.breit_pauli) {
    throw std::invalid_argument(
        "GpuTrainer multi-GPU (Phase 1): relativistic Hamiltonians and observables "
        "(zora/breit_pauli) are not supported with num_devices() > 1");
  }
  if (cfg_.system.states > 0) {
    throw std::invalid_argument(
        "GpuTrainer multi-GPU (Phase 1): multi-state mode (system.states > 0) is not supported "
        "with num_devices() > 1");
  }
  if (lower(cfg_.optim.objective) == "vmc_overlap") {
    throw std::invalid_argument(
        "GpuTrainer multi-GPU (Phase 1): optim.objective='vmc_overlap' is not supported "
        "with num_devices() > 1");
  }
  const auto& oc = cfg_.optim;
  if (oc.basis_anchor.enabled || oc.maxmin_anchor.enabled || !anchor_refs_.empty() ||
      pretrain_target_ref_ != nullptr || explicit_symm_cfg_.has_value() ||
      is_gpu_point_group_symmetry_subconfig(oc.symmetry)) {
    throw std::invalid_argument(
        "GpuTrainer multi-GPU (Phase 1): excited-state objectives "
        "(basis_anchor / maxmin_anchor / point-group symmetry / anchor_refs) are not supported "
        "with num_devices() > 1");
  }
  if (oc.round2.pt_active()) {
    throw std::invalid_argument(
        "GpuTrainer multi-GPU (Phase 1): Parallel Tempering (round2.pt_rungs >= 2) is not "
        "supported with num_devices() > 1");
  }
  if (cfg_.smc.enabled) {
    throw std::invalid_argument(
        "GpuTrainer multi-GPU (Phase 1): SMC (smc.enabled=true) is not supported "
        "with num_devices() > 1");
  }
  if (oc.second_order.any_enabled()) {
    throw std::invalid_argument(
        "GpuTrainer multi-GPU (Phase 1): second-order CS-TR/SLM (optim.second_order) is not "
        "supported with num_devices() > 1");
  }
  if (oc.landscape.off_policy_steps > 1) {
    throw std::invalid_argument(
        "GpuTrainer multi-GPU (Phase 1): off-policy multi-step mode "
        "(optim.landscape.off_policy_steps > 1) is not supported with num_devices() > 1");
  }
  if (oc.spin_energy != 0.0 || cfg_.observables.s2 || oc.core_hole.enabled) {
    throw std::invalid_argument(
        "GpuTrainer multi-GPU (Phase 1): local penalty/observable modes "
        "(spin_energy / observables.s2 / core_hole) "
        "are not supported with num_devices() > 1");
  }
}

template <typename T>
void GpuTrainer<T>::build_multi_gpu_shards() {
  clear_multi_gpu_exec_hooks();
  shards_.clear();
  shard_ctxs_.clear();
  worker_pool_.reset();
  comm_.reset();
  if (num_devices() <= 1) return;

  const std::size_t G = device_ids_.size();
  const std::size_t B = cfg_.batch_size;
  const std::size_t D = sample_coord_dim_;
  const std::size_t P = wf_->num_params();
  const auto& oc = cfg_.optim;

  worker_pool_ = std::make_unique<DeviceWorkerPool>(device_ids_);
  comm_ = std::make_unique<CudaP2PComm>(device_ids_);

  std::vector<net::SymmetryTerm> proj_terms;
  std::array<double, 3> proj_orig{0.0, 0.0, 0.0};
  if (cfg_.network.symmetry_projection.enabled) {
    proj_terms = build_hard_projector_terms(sys_, cfg_.network.symmetry_projection, proj_orig);
  }

  std::size_t r_global = 0;
  std::size_t r_oos_global = 0;
  if (kspring_) {
    r_global = std::min<std::size_t>(B, std::max<std::size_t>(1, oc.kspring.subsample_size));
  } else if (ekspring_) {
    const auto ec = oc.resolved_ekspring_config();
    r_global = std::min<std::size_t>(B, std::max<std::size_t>(1, ec.subsample_size));
    if ((ec.use_oos_trust_region || ec.geodesic_oos_guard) && B > r_global) {
      const std::size_t r_oos_req =
          (ec.oos_subsample_size > 0) ? static_cast<std::size_t>(ec.oos_subsample_size) : r_global;
      r_oos_global = std::min<std::size_t>(B - r_global, std::max<std::size_t>(1, r_oos_req));
    }
  }
  const WalkerPartition sub_part = (r_global > 0) ? partition_walkers(r_global, G) : WalkerPartition{};
  const WalkerPartition oos_part =
      (r_oos_global > 0) ? partition_walkers(r_oos_global, G) : WalkerPartition{};

  shards_.reserve(G - 1);
  for (std::size_t g = 1; g < G; ++g) {
    auto sh = std::make_unique<GpuShard>();
    sh->rank = static_cast<int>(g);
    sh->device_id = device_ids_[g];
    sh->walker_offset = walker_partition_.offsets[g];
    sh->walker_count = walker_partition_.counts[g];
    const std::size_t bg = sh->walker_count;

    sh->ctx = std::make_unique<CudaContext>(sh->device_id, opts_.arena_bytes, ctx_.matmul_precision());
    sh->ctx->bind_device();

    if (const auto* cfnf = dynamic_cast<const net::FirNodusFormerWavefunction*>(cpu_wf_init_.get())) {
      sh->raw_wf = std::make_shared<GpuFirNodusFormer<T>>(*sh->ctx, *cfnf);
    } else if (const auto* cnf = dynamic_cast<const net::NodusFormerWavefunction*>(cpu_wf_init_.get())) {
      sh->raw_wf = std::make_shared<GpuNodusFormer<T>>(*sh->ctx, *cnf);
    } else if (const auto* cp = dynamic_cast<const net::PsiformerWavefunction*>(cpu_wf_init_.get())) {
      sh->raw_wf = std::make_shared<GpuPsiformer<T>>(*sh->ctx, *cp);
    } else if (const auto* cl = dynamic_cast<const net::LapNetWavefunction*>(cpu_wf_init_.get())) {
      sh->raw_wf = std::make_shared<GpuLapNet<T>>(*sh->ctx, *cl);
    } else if (const auto* cf = dynamic_cast<const net::FermiNetWavefunction*>(cpu_wf_init_.get())) {
      sh->raw_wf = std::make_shared<GpuFermiNet<T>>(*sh->ctx, *cf);
    } else {
      throw std::invalid_argument("GpuTrainer multi-GPU: unsupported wavefunction architecture");
    }
    sh->raw_wf->set_chunk_sizes(raw_wf_->log_psi_chunk_size(), raw_wf_->jet_chunk_size(),
                                raw_wf_->vjp_chunk_size(), raw_wf_->coordinate_chunk_size());
    sh->raw_wf->set_workspace_budget(opts_.workspace_bytes);

    if (cfg_.network.symmetry_projection.enabled) {
      sh->base_wf = std::make_shared<GpuSymmetryProjectedWavefunction<T>>(sh->raw_wf, proj_terms,
                                                                          proj_orig);
    } else {
      sh->base_wf = sh->raw_wf;
    }
    sh->wf = sh->base_wf;

    const GpuWavefunction<T>* wf_ptr = sh->wf.get();
    sh->log_psi_fn = [wf_ptr](CudaContext& c, std::size_t b, const T* d_r, T* d_s, T* d_la) {
      wf_ptr->eval_log_psi_batch(c, b, d_r, d_s, d_la);
    };
    sh->jet_fn = [wf_ptr](CudaContext& c, std::size_t b, const T* d_r, T* d_s, T* d_la, T* d_g,
                          T* d_lap, const T* d_chol) {
      wf_ptr->eval_jet_batch(c, b, d_r, d_s, d_la, d_g, d_lap, d_chol);
    };
    sh->val_grad_fn = [wf_ptr](CudaContext& c, std::size_t b, const T* d_r, T* d_s, T* d_la,
                               T* d_g) {
      wf_ptr->eval_val_grad_batch(c, b, d_r, d_s, d_la, d_g);
    };
    sh->se_fn = make_gpu_se_fn(wf_ptr);

    sh->ham = std::make_unique<GpuLocalEnergy<T>>(*cpu_ham_);
    sh->sampler = std::make_unique<GpuSampler<T>>(sh->wf->system(), sampler_->options());
    sh->sampler_state.init(bg, D, cfg_.mcmc.move_width, 0.0, sh->sampler->effective_target_pmove());
    if (has_scf_spec_) {
      sh->scf_target = std::make_unique<GpuScfTarget<T>>(scf_spec_);
    }
    if (symm_penalty_) {
      const auto& os = cfg_.optim.symmetry;
      auto ops = train::build_symmetry_ops(os, /*default_weight=*/1.0);
      if (!ops.empty()) {
        sh->symm_penalty = std::make_unique<GpuSymmetryPenalty<T>>(
            std::move(ops), os.origin, os.log_ratio_clip);
      }
    }
    if (symm_obs_) {
      const auto eff = train::resolve_symmetry_observable_config(cfg_);
      auto obs_ops = train::build_symmetry_ops(eff, /*default_weight=*/1.0);
      if (!obs_ops.empty()) {
        auto eval = std::make_unique<GpuSymmetryObservable<T>>(
            std::move(obs_ops), eff.origin, eff.log_ratio_clip);
        if (eval->num_static_ops() > 0) sh->symm_obs = std::move(eval);
      }
    }

    cudaStream_t st = sh->ctx->stream();
    sh->d_R.resize(bg * D, false, st);
    sh->d_E_L.resize(bg, true, st);
    if (!d_E_eff_.empty()) sh->d_E_eff.resize(bg, true, st);
    if (!d_sign_.empty()) sh->d_sign.resize(bg, true, st);
    if (!d_log_abs_.empty()) sh->d_log_abs.resize(bg, true, st);
    sh->d_grad_weights.resize(bg, true, st);
    if (!d_grad_.empty()) sh->d_grad.resize(P, true, st);
    if (opt_type_ == "spring" && bg * P > 0) {
      sh->d_spring_O.resize(bg * P, false, st);
    }
    if (!kfac_stats_.empty()) {
      sh->kfac_stats.init(sh->wf->param_blocks());
    }
    if (r_global > 0) {
      const std::size_t rg = std::max<std::size_t>(1, sub_part.counts[g]);
      sh->d_sub_R.resize(rg * D, false, st);
      sh->d_sub_O.resize(rg * P, false, st);
      sh->d_sub_idx.resize(rg, false, st);
    }
    if (r_oos_global > 0) {
      const std::size_t rog = std::max<std::size_t>(1, oos_part.counts[g]);
      sh->d_oos_R.resize(rog * D, false, st);
      sh->d_oos_idx.resize(rog, false, st);
    }
    sh->d_tmp_log_abs.resize(bg, false, st);
    sh->d_tmp_w.resize(bg, false, st);
    shards_.push_back(std::move(sh));
  }

  ctx_.bind_device();
  shard_ctxs_.reserve(G);
  shard_ctxs_.push_back(&ctx_);
  for (auto& sh : shards_) {
    shard_ctxs_.push_back(sh->ctx.get());
  }

  broadcast_params_to_shards();
  wire_multi_gpu_exec_hooks();
}

template <typename T>
CudaContext& GpuTrainer<T>::rank_ctx(int rank) noexcept {
  return (rank == 0) ? ctx_ : *shards_[static_cast<std::size_t>(rank - 1)]->ctx;
}

template <typename T>
GpuWavefunction<T>& GpuTrainer<T>::rank_wf(int rank) noexcept {
  return (rank == 0) ? *wf_ : *shards_[static_cast<std::size_t>(rank - 1)]->wf;
}

template <typename T>
GpuWavefunction<T>& GpuTrainer<T>::rank_raw_wf(int rank) noexcept {
  return (rank == 0) ? *raw_wf_ : *shards_[static_cast<std::size_t>(rank - 1)]->raw_wf;
}

template <typename T>
GpuLocalEnergy<T>& GpuTrainer<T>::rank_ham(int rank) noexcept {
  return (rank == 0) ? *ham_ : *shards_[static_cast<std::size_t>(rank - 1)]->ham;
}

template <typename T>
GpuSampler<T>& GpuTrainer<T>::rank_sampler(int rank) noexcept {
  return (rank == 0) ? *sampler_ : *shards_[static_cast<std::size_t>(rank - 1)]->sampler;
}

template <typename T>
GpuSamplerState<T>& GpuTrainer<T>::rank_sampler_state(int rank) noexcept {
  return (rank == 0) ? sampler_state_ : shards_[static_cast<std::size_t>(rank - 1)]->sampler_state;
}

template <typename T>
T* GpuTrainer<T>::rank_d_R(int rank) noexcept {
  return (rank == 0) ? d_R_.data() : shards_[static_cast<std::size_t>(rank - 1)]->d_R.data();
}

template <typename T>
void GpuTrainer<T>::sync_all_shards() const {
  if (!multi_gpu_active()) {
    ctx_.synchronize();
    return;
  }
  for (CudaContext* c : shard_ctxs_) {
    c->bind_device();
    c->synchronize();
  }
  ctx_.bind_device();
}

template <typename T>
void GpuTrainer<T>::broadcast_params_to_shards() {
  if (!multi_gpu_active()) {
    if (raw_wf_) raw_wf_->on_params_updated();
    return;
  }
  const std::size_t P = wf_->num_params();
  const int G = num_devices();
  if (P > 0) {
    std::vector<T*> dsts(static_cast<std::size_t>(G));
    for (int g = 0; g < G; ++g) {
      dsts[static_cast<std::size_t>(g)] = rank_wf(g).d_params();
    }
    comm_->broadcast_from_leader(shard_ctxs_, wf_->d_params(), dsts, P);
  }
  for (int g = 0; g < G; ++g) {
    rank_raw_wf(g).on_params_updated();
  }
}

template <typename T>
void GpuTrainer<T>::invalidate_all_sampler_caches(bool clear_momentum_and_prev) noexcept {
  sampler_state_.invalidate_cache();
  symm_cache_.invalidate();
  if (clear_momentum_and_prev) {
    sampler_state_.momentum_valid = false;
    sampler_state_.has_prev_log_psi = false;
  }
  for (auto& sh : shards_) {
    sh->sampler_state.invalidate_cache();
    sh->symm_cache.invalidate();
    if (clear_momentum_and_prev) {
      sh->sampler_state.momentum_valid = false;
      sh->sampler_state.has_prev_log_psi = false;
    }
  }
}

template <typename T>
void GpuTrainer<T>::sync_sampler_state_to_shards() noexcept {
  for (auto& sh : shards_) {
    sh->sampler_state.host.width = sampler_state_.host.width;
    sh->sampler_state.host.secondary_width = sampler_state_.host.secondary_width;
    sh->sampler_state.host.log_width_avg = sampler_state_.host.log_width_avg;
    sh->sampler_state.host.adapt_h = sampler_state_.host.adapt_h;
    sh->sampler_state.host.adapt_step = sampler_state_.host.adapt_step;
    sh->sampler_state.host.pmove_ema = sampler_state_.host.pmove_ema;
    sh->sampler_state.host.ess_ema = sampler_state_.host.ess_ema;
    sh->sampler_state.legacy_width = sampler_state_.legacy_width;
    sh->sampler_state.legacy_pmoves = sampler_state_.legacy_pmoves;
  }
}

template <typename T>
void GpuTrainer<T>::set_all_vee_homotopy(double vee_scale, double vee_soft_eps) noexcept {
  if (ham_) ham_->set_vee_homotopy(vee_scale, vee_soft_eps);
  for (auto& sh : shards_) {
    if (sh->ham) sh->ham->set_vee_homotopy(vee_scale, vee_soft_eps);
  }
}

template <typename T>
void GpuTrainer<T>::eval_local_energy_parallel(std::uint64_t base_seed,
                                               std::uint64_t step_idx,
                                               T* d_E_L_out,
                                               T* d_log_abs_out,
                                               T* d_sign_out) {
  if (!multi_gpu_active()) {
    ham_->eval_batch(ctx_, cfg_.batch_size, d_R_.data(), jet_fn_, log_psi_fn_, base_seed, step_idx,
                     d_E_L_out, d_sign_out, d_log_abs_out, nullptr, nullptr, se_fn_);
    return;
  }
  const int G = num_devices();
  const bool want_la = (d_log_abs_out != nullptr);
  const bool want_sign = (d_sign_out != nullptr);
  worker_pool_->parallel_for([&](int g) {
    auto& c = rank_ctx(g);
    c.bind_device();
    const std::size_t bg = walker_partition_.counts[static_cast<std::size_t>(g)];
    T* d_e_g = (g == 0) ? d_E_L_out : shards_[static_cast<std::size_t>(g - 1)]->d_E_L.data();
    T* d_s_g = nullptr;
    if (want_sign) {
      if (g == 0) {
        d_s_g = d_sign_out;
      } else {
        auto& sh = *shards_[static_cast<std::size_t>(g - 1)];
        if (sh.d_sign.size() < bg) sh.d_sign.resize(bg, false, c.stream());
        d_s_g = sh.d_sign.data();
      }
    }
    T* d_la_g = nullptr;
    if (want_la) {
      if (g == 0) {
        d_la_g = d_log_abs_out;
      } else {
        auto& sh = *shards_[static_cast<std::size_t>(g - 1)];
        if (sh.d_log_abs.size() < bg) sh.d_log_abs.resize(bg, false, c.stream());
        d_la_g = sh.d_log_abs.data();
      }
    }
    const auto& jfn = (g == 0) ? jet_fn_ : shards_[static_cast<std::size_t>(g - 1)]->jet_fn;
    const auto& lpfn = (g == 0) ? log_psi_fn_ : shards_[static_cast<std::size_t>(g - 1)]->log_psi_fn;
    const auto& sfn = (g == 0) ? se_fn_ : shards_[static_cast<std::size_t>(g - 1)]->se_fn;
    rank_ham(g).eval_batch(c, bg, rank_d_R(g), jfn, lpfn, derive_rank_seed(base_seed, g), step_idx,
                           d_e_g, d_s_g, d_la_g, nullptr, nullptr, sfn);
  });

  std::vector<const T*> e_srcs(static_cast<std::size_t>(G));
  e_srcs[0] = d_E_L_out;
  for (int g = 1; g < G; ++g) {
    e_srcs[static_cast<std::size_t>(g)] = shards_[static_cast<std::size_t>(g - 1)]->d_E_L.data();
  }
  comm_->gather_rows_to_leader(shard_ctxs_, e_srcs, walker_partition_.counts, 1, d_E_L_out);

  if (want_sign) {
    std::vector<const T*> s_srcs(static_cast<std::size_t>(G));
    s_srcs[0] = d_sign_out;
    for (int g = 1; g < G; ++g) {
      s_srcs[static_cast<std::size_t>(g)] =
          shards_[static_cast<std::size_t>(g - 1)]->d_sign.data();
    }
    comm_->gather_rows_to_leader(shard_ctxs_, s_srcs, walker_partition_.counts, 1, d_sign_out);
  }

  if (want_la) {
    std::vector<const T*> la_srcs(static_cast<std::size_t>(G));
    la_srcs[0] = d_log_abs_out;
    for (int g = 1; g < G; ++g) {
      la_srcs[static_cast<std::size_t>(g)] =
          shards_[static_cast<std::size_t>(g - 1)]->d_log_abs.data();
    }
    comm_->gather_rows_to_leader(shard_ctxs_, la_srcs, walker_partition_.counts, 1, d_log_abs_out);
  }
}

template <typename T>
void GpuTrainer<T>::eval_param_grad_parallel(const T* d_grad_weights_global,
                                             T* d_grad_out,
                                             DeviceKfacStats<T>* kfac_stats_out) {
  if (!multi_gpu_active()) {
    wf_->eval_param_grad_batch(ctx_, cfg_.batch_size, d_R_.data(), d_grad_weights_global,
                               d_grad_out, nullptr, kfac_stats_out);
    return;
  }
  const int G = num_devices();
  const std::size_t P = wf_->num_params();
  if (d_grad_weights_global != nullptr) {
    std::vector<T*> gw_dsts(static_cast<std::size_t>(G));
    gw_dsts[0] = const_cast<T*>(d_grad_weights_global);
    for (int g = 1; g < G; ++g) {
      gw_dsts[static_cast<std::size_t>(g)] =
          shards_[static_cast<std::size_t>(g - 1)]->d_grad_weights.data();
    }
    comm_->scatter_rows_from_leader(shard_ctxs_, d_grad_weights_global, walker_partition_.counts, 1,
                                    gw_dsts);
  }
  worker_pool_->parallel_for([&](int g) {
    auto& c = rank_ctx(g);
    c.bind_device();
    const std::size_t bg = walker_partition_.counts[static_cast<std::size_t>(g)];
    const T* d_gw_g = (d_grad_weights_global == nullptr)
                          ? nullptr
                          : ((g == 0) ? d_grad_weights_global
                                      : shards_[static_cast<std::size_t>(g - 1)]->d_grad_weights.data());
    T* d_g_g = nullptr;
    if (d_grad_out != nullptr) {
      if (g == 0) {
        d_g_g = d_grad_out;
      } else {
        auto& sh = *shards_[static_cast<std::size_t>(g - 1)];
        if (sh.d_grad.size() < P) sh.d_grad.resize(P, false, c.stream());
        d_g_g = sh.d_grad.data();
      }
    }
    DeviceKfacStats<T>* ks_g =
        (kfac_stats_out == nullptr)
            ? nullptr
            : ((g == 0) ? kfac_stats_out : &shards_[static_cast<std::size_t>(g - 1)]->kfac_stats);
    rank_wf(g).eval_param_grad_batch(c, bg, rank_d_R(g), d_gw_g, d_g_g, nullptr, ks_g);
  });

  if (d_grad_out != nullptr) {
    std::vector<const T*> g_srcs(static_cast<std::size_t>(G));
    g_srcs[0] = d_grad_out;
    for (int g = 1; g < G; ++g) {
      g_srcs[static_cast<std::size_t>(g)] = shards_[static_cast<std::size_t>(g - 1)]->d_grad.data();
    }
    comm_->allreduce_sum_to_leader(shard_ctxs_, g_srcs, d_grad_out, P);
  }
  if (kfac_stats_out != nullptr) {
    std::vector<const DeviceKfacStats<T>*> ks_srcs(static_cast<std::size_t>(G));
    ks_srcs[0] = kfac_stats_out;
    for (int g = 1; g < G; ++g) {
      ks_srcs[static_cast<std::size_t>(g)] = &shards_[static_cast<std::size_t>(g - 1)]->kfac_stats;
    }
    comm_->allreduce_kfac_stats_to_leader(shard_ctxs_, ks_srcs, *kfac_stats_out, walker_weights_);
  }
}

template <typename T>
void GpuTrainer<T>::eval_spring_scores_parallel(T* d_spring_O_global) {
  if (!multi_gpu_active()) {
    wf_->eval_param_grad_batch(ctx_, cfg_.batch_size, d_R_.data(), nullptr, nullptr,
                               d_spring_O_global);
    return;
  }
  const int G = num_devices();
  const std::size_t P = wf_->num_params();
  worker_pool_->parallel_for([&](int g) {
    auto& c = rank_ctx(g);
    c.bind_device();
    const std::size_t bg = walker_partition_.counts[static_cast<std::size_t>(g)];
    T* d_o_g = (g == 0) ? d_spring_O_global
                        : shards_[static_cast<std::size_t>(g - 1)]->d_spring_O.data();
    rank_wf(g).eval_param_grad_batch(c, bg, rank_d_R(g), nullptr, nullptr, d_o_g);
  });
  std::vector<const T*> o_srcs(static_cast<std::size_t>(G));
  o_srcs[0] = d_spring_O_global;
  for (int g = 1; g < G; ++g) {
    o_srcs[static_cast<std::size_t>(g)] =
        shards_[static_cast<std::size_t>(g - 1)]->d_spring_O.data();
  }
  comm_->gather_rows_to_leader(shard_ctxs_, o_srcs, walker_partition_.counts, P, d_spring_O_global);
}

template <typename T>
void GpuTrainer<T>::eval_subsample_vjp_parallel(std::size_t r,
                                                std::size_t r_oos,
                                                bool need_cov,
                                                bool use_is_weights,
                                                const std::vector<std::size_t>& sub_idx_in,
                                                const std::vector<std::size_t>& oos_idx_in,
                                                std::vector<std::size_t>& sub_counts_out,
                                                std::vector<std::size_t>& oos_counts_out,
                                                std::vector<const T*>& sub_R_ptrs_out,
                                                std::vector<const T*>& oos_R_ptrs_out) {
  const int G = num_devices();
  const std::size_t B = cfg_.batch_size;
  const std::size_t P = wf_->num_params();
  const std::size_t D = sample_coord_dim_;

  std::vector<T*> gw_dsts(static_cast<std::size_t>(G));
  gw_dsts[0] = d_grad_weights_.data();
  for (int g = 1; g < G; ++g) {
    gw_dsts[static_cast<std::size_t>(g)] =
        shards_[static_cast<std::size_t>(g - 1)]->d_grad_weights.data();
  }
  comm_->scatter_rows_from_leader(shard_ctxs_, d_grad_weights_.data(), walker_partition_.counts, 1,
                                  gw_dsts);

  sub_R_ptrs_out.assign(static_cast<std::size_t>(G), nullptr);
  oos_R_ptrs_out.assign(static_cast<std::size_t>(G), nullptr);

  // Fast full-batch single-pass when `r == B` and no IS resampling:
  if (!use_is_weights && r >= B && sub_idx_in.empty()) {
    sub_counts_out = walker_partition_.counts;
    oos_counts_out.assign(static_cast<std::size_t>(G), 0);
    for (int g = 0; g < G; ++g) {
      sub_R_ptrs_out[static_cast<std::size_t>(g)] = rank_d_R(g);
    }
    worker_pool_->parallel_for([&](int g) {
      auto& c = rank_ctx(g);
      c.bind_device();
      const std::size_t bg = walker_partition_.counts[static_cast<std::size_t>(g)];
      T* d_sub_o_g = nullptr;
      if (g == 0) {
        d_sub_o_g = d_sub_O_.data();
      } else {
        auto& sh = *shards_[static_cast<std::size_t>(g - 1)];
        if (sh.d_sub_O.size() < bg * P) sh.d_sub_O.resize(bg * P, false, c.stream());
        d_sub_o_g = sh.d_sub_O.data();
      }
      const T* d_gw_g = (g == 0) ? d_grad_weights_.data()
                                 : shards_[static_cast<std::size_t>(g - 1)]->d_grad_weights.data();
      T* d_g_g = (g == 0) ? d_grad_.data() : shards_[static_cast<std::size_t>(g - 1)]->d_grad.data();
      DeviceKfacStats<T>* ks_g =
          need_cov ? ((g == 0) ? &kfac_stats_ : &shards_[static_cast<std::size_t>(g - 1)]->kfac_stats)
                   : nullptr;
      rank_wf(g).eval_param_grad_batch(c, bg, rank_d_R(g), d_gw_g, d_g_g, d_sub_o_g, ks_g);
    });
    std::vector<const T*> g_srcs(static_cast<std::size_t>(G));
    std::vector<const T*> o_srcs(static_cast<std::size_t>(G));
    g_srcs[0] = d_grad_.data();
    o_srcs[0] = d_sub_O_.data();
    for (int g = 1; g < G; ++g) {
      g_srcs[static_cast<std::size_t>(g)] = shards_[static_cast<std::size_t>(g - 1)]->d_grad.data();
      o_srcs[static_cast<std::size_t>(g)] = shards_[static_cast<std::size_t>(g - 1)]->d_sub_O.data();
    }
    comm_->allreduce_sum_to_leader(shard_ctxs_, g_srcs, d_grad_.data(), P);
    if (need_cov) {
      std::vector<const DeviceKfacStats<T>*> ks_srcs(static_cast<std::size_t>(G));
      ks_srcs[0] = &kfac_stats_;
      for (int g = 1; g < G; ++g) {
        ks_srcs[static_cast<std::size_t>(g)] = &shards_[static_cast<std::size_t>(g - 1)]->kfac_stats;
      }
      comm_->allreduce_kfac_stats_to_leader(shard_ctxs_, ks_srcs, kfac_stats_, walker_weights_);
    }
    comm_->gather_rows_to_leader(shard_ctxs_, o_srcs, sub_counts_out, P, d_sub_O_.data());
    return;
  }

  auto find_rank = [&](std::size_t w) -> int {
    for (int g = 0; g < G; ++g) {
      const std::size_t off = walker_partition_.offsets[static_cast<std::size_t>(g)];
      const std::size_t cnt = walker_partition_.counts[static_cast<std::size_t>(g)];
      if (w >= off && w < off + cnt) return g;
    }
    throw std::logic_error("GpuTrainer multi-GPU: walker index out of partition range");
  };

  std::vector<std::vector<std::size_t>> sub_local(static_cast<std::size_t>(G));
  std::vector<std::vector<std::size_t>> oos_local(static_cast<std::size_t>(G));
  for (std::size_t w : sub_idx_in) {
    const int g = find_rank(w);
    sub_local[static_cast<std::size_t>(g)].push_back(
        w - walker_partition_.offsets[static_cast<std::size_t>(g)]);
  }
  for (std::size_t w : oos_idx_in) {
    const int g = find_rank(w);
    oos_local[static_cast<std::size_t>(g)].push_back(
        w - walker_partition_.offsets[static_cast<std::size_t>(g)]);
  }

  std::vector<std::size_t> sub_global_order;
  sub_global_order.reserve(r);
  std::vector<std::size_t> oos_global_order;
  oos_global_order.reserve(r_oos);
  sub_counts_out.resize(static_cast<std::size_t>(G));
  oos_counts_out.resize(static_cast<std::size_t>(G));
  for (int g = 0; g < G; ++g) {
    const std::size_t gu = static_cast<std::size_t>(g);
    const std::size_t off = walker_partition_.offsets[gu];
    sub_counts_out[gu] = sub_local[gu].size();
    oos_counts_out[gu] = oos_local[gu].size();
    for (std::size_t wl : sub_local[gu]) sub_global_order.push_back(off + wl);
    for (std::size_t wl : oos_local[gu]) oos_global_order.push_back(off + wl);
  }

  const auto split_env = []() -> int {
    const char* v = std::getenv("FERMINET_TRAINER_SPLIT_VJP");
    if (!v || !*v) return -1;
    return std::atoi(v);
  }();
  std::vector<std::vector<std::size_t>> rem_local(static_cast<std::size_t>(G));
  std::vector<bool> use_split_rank(static_cast<std::size_t>(G), false);
  std::vector<bool> full_unique_rank(static_cast<std::size_t>(G), false);
  std::vector<bool> is_identity_rank(static_cast<std::size_t>(G), false);
  if (!use_is_weights) {
    for (int g = 0; g < G; ++g) {
      const std::size_t gu = static_cast<std::size_t>(g);
      const std::size_t bg = walker_partition_.counts[gu];
      const std::size_t rg = sub_local[gu].size();
      if (rg == 0) continue;
      std::vector<std::uint8_t> mark(bg, 0);
      bool has_dup = false;
      for (std::size_t wl : sub_local[gu]) {
        if (mark[wl]) {
          has_dup = true;
          break;
        }
        mark[wl] = 1;
      }
      if (has_dup) continue;
      if (rg == bg) {
        full_unique_rank[gu] = true;
        bool ident = true;
        for (std::size_t i = 0; i < bg; ++i) {
          if (sub_local[gu][i] != i) {
            ident = false;
            break;
          }
        }
        is_identity_rank[gu] = ident;
        continue;
      }
      // Default ON in multi-GPU whenever `0 < rg < bg` and `sub_local[g]` is deduplicated:
      // every shard evaluates exactly `rg + (bg - rg) == bg` walkers (zero redundant VJP pass!),
      // balancing both `JitteredStratified` (`r/G` per shard) and `Contiguous` across all GPUs.
      if (split_env != 0) {
        rem_local[gu].reserve(bg - rg);
        for (std::size_t wl = 0; wl < bg; ++wl) {
          if (!mark[wl]) rem_local[gu].push_back(wl);
        }
        if (rem_local[gu].size() == bg - rg) {
          use_split_rank[gu] = true;
        }
      }
    }
  }

  // Upload global `d_sub_idx_` / `d_oos_idx_` (and rank-0 `d_rem_idx_`) on leader before parallel_for.
  // Because rank 0 has `walker_offset == 0`, the first `sub_counts_out[0]` / `oos_counts_out[0]`
  // entries of `d_sub_idx_` / `d_oos_idx_` are ALSO rank 0's exact local indices!
  ctx_.bind_device();
  const std::size_t n_rem0 = use_split_rank[0] ? rem_local[0].size() : 0;
  const std::size_t idx0_need = sub_global_order.size() + n_rem0 + oos_global_order.size();
  if (h_idx_pinned_.size() < idx0_need) {
    ctx_.synchronize();
    h_idx_pinned_.resize(idx0_need);
  }
  std::size_t* h0 = h_idx_pinned_.data();
  std::copy(sub_global_order.begin(), sub_global_order.end(), h0);
  if (n_rem0 > 0) std::copy(rem_local[0].begin(), rem_local[0].end(), h0 + sub_global_order.size());
  if (!oos_global_order.empty()) {
    std::copy(oos_global_order.begin(), oos_global_order.end(),
              h0 + sub_global_order.size() + n_rem0);
  }
  if (!sub_global_order.empty()) {
    if (d_sub_idx_.size() < sub_global_order.size()) {
      d_sub_idx_.resize(sub_global_order.size(), false, ctx_.stream());
    }
    d_sub_idx_.upload(h0, sub_global_order.size(), ctx_.stream());
  }
  if (n_rem0 > 0) {
    if (d_rem_idx_.size() < n_rem0) d_rem_idx_.resize(n_rem0, false, ctx_.stream());
    d_rem_idx_.upload(h0 + sub_global_order.size(), n_rem0, ctx_.stream());
  }
  if (!oos_global_order.empty()) {
    if (d_oos_idx_.size() < oos_global_order.size()) {
      d_oos_idx_.resize(oos_global_order.size(), false, ctx_.stream());
    }
    d_oos_idx_.upload(h0 + sub_global_order.size() + n_rem0, oos_global_order.size(), ctx_.stream());
  }

  worker_pool_->parallel_for([&](int g) {
    const std::size_t gu = static_cast<std::size_t>(g);
    auto& c = rank_ctx(g);
    c.bind_device();
    cudaStream_t st = c.stream();
    const std::size_t bg = walker_partition_.counts[gu];
    const std::size_t rg = sub_local[gu].size();
    const std::size_t rog = oos_local[gu].size();
    const std::size_t n_rem_g = use_split_rank[gu] ? rem_local[gu].size() : 0;

    auto& wf_g = rank_wf(g);
    const T* d_R_g = rank_d_R(g);
    const T* d_gw_g = (g == 0) ? d_grad_weights_.data()
                               : shards_[gu - 1]->d_grad_weights.data();
    T* d_grad_g = (g == 0) ? d_grad_.data() : shards_[gu - 1]->d_grad.data();
    DeviceKfacStats<T>* ks_g =
        need_cov ? ((g == 0) ? &kfac_stats_ : &shards_[gu - 1]->kfac_stats) : nullptr;

    DeviceBuffer<std::size_t>& b_sub_idx = (g == 0) ? d_sub_idx_ : shards_[gu - 1]->d_sub_idx;
    DeviceBuffer<std::size_t>& b_rem_idx = (g == 0) ? d_rem_idx_ : shards_[gu - 1]->d_rem_idx;
    DeviceBuffer<std::size_t>& b_oos_idx = (g == 0) ? d_oos_idx_ : shards_[gu - 1]->d_oos_idx;
    DeviceBuffer<T>& b_sub_R = (g == 0) ? d_sub_R_ : shards_[gu - 1]->d_sub_R;
    DeviceBuffer<T>& b_rem_R = (g == 0) ? d_rem_R_ : shards_[gu - 1]->d_rem_R;
    DeviceBuffer<T>& b_oos_R = (g == 0) ? d_oos_R_ : shards_[gu - 1]->d_oos_R;
    DeviceBuffer<T>& b_sub_w = (g == 0) ? d_sub_w_ : shards_[gu - 1]->d_sub_w;
    DeviceBuffer<T>& b_rem_w = (g == 0) ? d_rem_w_ : shards_[gu - 1]->d_rem_w;
    DeviceBuffer<T>& b_grad_rem = (g == 0) ? d_grad_rem_ : shards_[gu - 1]->d_grad_rem;
    DeviceBuffer<T>& b_sub_O = (g == 0) ? d_sub_O_ : shards_[gu - 1]->d_sub_O;
    DeviceKfacStats<T>& ks_sub = (g == 0) ? kfac_stats_sub_ : shards_[gu - 1]->kfac_stats_sub;
    DeviceKfacStats<T>& ks_rem = (g == 0) ? kfac_stats_rem_ : shards_[gu - 1]->kfac_stats_rem;

    if (g > 0) {
      auto& sh = *shards_[gu - 1];
      const std::size_t need_i = rg + n_rem_g + rog;
      if (need_i > 0) {
        if (sh.h_idx_pinned.size() < need_i) {
          c.synchronize();
          sh.h_idx_pinned.resize(need_i);
        }
        std::size_t* hg = sh.h_idx_pinned.data();
        if (rg > 0) {
          std::copy(sub_local[gu].begin(), sub_local[gu].end(), hg);
          if (b_sub_idx.size() < rg) b_sub_idx.resize(rg, false, st);
          b_sub_idx.upload(hg, rg, st);
        }
        if (n_rem_g > 0) {
          std::copy(rem_local[gu].begin(), rem_local[gu].end(), hg + rg);
          if (b_rem_idx.size() < n_rem_g) b_rem_idx.resize(n_rem_g, false, st);
          b_rem_idx.upload(hg + rg, n_rem_g, st);
        }
        if (rog > 0) {
          std::copy(oos_local[gu].begin(), oos_local[gu].end(), hg + rg + n_rem_g);
          if (b_oos_idx.size() < rog) b_oos_idx.resize(rog, false, st);
          b_oos_idx.upload(hg + rg + n_rem_g, rog, st);
        }
      }
    }

    if (rog > 0) {
      if (b_oos_R.size() < rog * D) b_oos_R.resize(rog * D, false, st);
      detail::gather_walker_rows_cuda<T>(c, rog, D, d_R_g, b_oos_idx.data(), b_oos_R.data());
      oos_R_ptrs_out[gu] = b_oos_R.data();
    }

    if (rg > 0) {
      if (is_identity_rank[gu]) {
        sub_R_ptrs_out[gu] = d_R_g;
      } else {
        if (b_sub_R.size() < rg * D) b_sub_R.resize(rg * D, false, st);
        detail::gather_walker_rows_cuda<T>(c, rg, D, d_R_g, b_sub_idx.data(), b_sub_R.data());
        sub_R_ptrs_out[gu] = b_sub_R.data();
      }
      if (g > 0 && b_sub_O.size() < rg * P) {
        b_sub_O.resize(rg * P, false, st);
      }
    }

    if (rg == 0) {
      wf_g.eval_param_grad_batch(c, bg, d_R_g, d_gw_g, d_grad_g, nullptr, ks_g);
    } else if (full_unique_rank[gu]) {
      if (is_identity_rank[gu]) {
        wf_g.eval_param_grad_batch(c, bg, d_R_g, d_gw_g, d_grad_g, b_sub_O.data(), ks_g);
      } else {
        if (b_sub_w.size() < bg) b_sub_w.resize(bg, false, st);
        detail::gather_walker_rows_cuda<T>(c, bg, 1, d_gw_g, b_sub_idx.data(), b_sub_w.data());
        wf_g.eval_param_grad_batch(c, bg, b_sub_R.data(), b_sub_w.data(), d_grad_g, b_sub_O.data(),
                                   ks_g);
      }
    } else if (use_split_rank[gu]) {
      if (b_rem_R.size() < n_rem_g * D) b_rem_R.resize(n_rem_g * D, false, st);
      if (b_sub_w.size() < rg) b_sub_w.resize(rg, false, st);
      if (b_rem_w.size() < n_rem_g) b_rem_w.resize(n_rem_g, false, st);
      if (b_grad_rem.size() < P) b_grad_rem.resize(P, false, st);
      if (need_cov) {
        if (ks_sub.empty()) ks_sub.init(wf_g.param_blocks());
        if (ks_rem.empty()) ks_rem.init(wf_g.param_blocks());
      }
      detail::gather_walker_rows_cuda<T>(c, n_rem_g, D, d_R_g, b_rem_idx.data(), b_rem_R.data());
      detail::gather_walker_rows_cuda<T>(c, rg, 1, d_gw_g, b_sub_idx.data(), b_sub_w.data());
      detail::gather_walker_rows_cuda<T>(c, n_rem_g, 1, d_gw_g, b_rem_idx.data(), b_rem_w.data());
      wf_g.eval_param_grad_batch(c, rg, sub_R_ptrs_out[gu], b_sub_w.data(), d_grad_g,
                                 b_sub_O.data(), need_cov ? &ks_sub : nullptr);
      wf_g.eval_param_grad_batch(c, n_rem_g, b_rem_R.data(), b_rem_w.data(), b_grad_rem.data(),
                                 nullptr, need_cov ? &ks_rem : nullptr);
      blas::axpy<T>(c, P, T(1), b_grad_rem.data(), d_grad_g);
      if (need_cov) {
        detail::combine_kfac_stats_cuda<T>(
            c, static_cast<double>(rg) / static_cast<double>(bg), ks_sub,
            static_cast<double>(n_rem_g) / static_cast<double>(bg), ks_rem, *ks_g);
      }
    } else {
      wf_g.eval_param_grad_batch(c, bg, d_R_g, d_gw_g, d_grad_g, nullptr, ks_g);
      wf_g.eval_param_grad_batch(c, rg, sub_R_ptrs_out[gu], nullptr, nullptr, b_sub_O.data());
    }
  });

  std::vector<const T*> g_srcs(static_cast<std::size_t>(G));
  std::vector<const T*> o_srcs(static_cast<std::size_t>(G));
  g_srcs[0] = d_grad_.data();
  o_srcs[0] = (sub_counts_out[0] > 0) ? d_sub_O_.data() : nullptr;
  for (int g = 1; g < G; ++g) {
    const std::size_t gu = static_cast<std::size_t>(g);
    g_srcs[gu] = shards_[gu - 1]->d_grad.data();
    o_srcs[gu] = (sub_counts_out[gu] > 0) ? shards_[gu - 1]->d_sub_O.data() : nullptr;
  }
  comm_->allreduce_sum_to_leader(shard_ctxs_, g_srcs, d_grad_.data(), P);
  if (need_cov) {
    std::vector<const DeviceKfacStats<T>*> ks_srcs(static_cast<std::size_t>(G));
    ks_srcs[0] = &kfac_stats_;
    for (int g = 1; g < G; ++g) {
      ks_srcs[static_cast<std::size_t>(g)] = &shards_[static_cast<std::size_t>(g - 1)]->kfac_stats;
    }
    comm_->allreduce_kfac_stats_to_leader(shard_ctxs_, ks_srcs, kfac_stats_, walker_weights_);
  }
  comm_->gather_rows_to_leader(shard_ctxs_, o_srcs, sub_counts_out, P, d_sub_O_.data());
}

template <typename T>
opt::GpuLogPsiMultiParamsFn<T> GpuTrainer<T>::make_multi_log_psi_fn_mgpu(
    std::vector<const T*> d_R_per_rank,
    std::vector<std::size_t> counts_per_rank) {
  const std::size_t P = wf_->num_params();
  return [this, d_R_per_rank = std::move(d_R_per_rank),
          counts_per_rank = std::move(counts_per_rank), P](
             CudaContext& c0, std::size_t num_pts, const T* const* d_params_list,
             T* const* d_log_abs_list) {
    if (num_pts == 0) return;
    const int G = num_devices();
    c0.bind_device();
    DeviceArenaScope scope(c0.arena());
    T* d_wf_p = wf_->d_params();
    bool any_diff = false;
    for (std::size_t k = 0; k < num_pts; ++k) {
      if (d_params_list[k] != d_wf_p) {
        any_diff = true;
        break;
      }
    }
    T* d_saved = nullptr;
    if (any_diff) {
      d_saved = c0.arena().alloc<T>(P);
      FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_saved, d_wf_p, P * sizeof(T),
                                          cudaMemcpyDeviceToDevice, c0.stream()));
    }
    struct MgpuRestoreGuard {
      GpuTrainer<T>* self = nullptr;
      T* dst = nullptr;
      const T* src = nullptr;
      std::size_t P_cnt = 0;
      cudaStream_t stream = nullptr;
      bool active = false;
      ~MgpuRestoreGuard() noexcept {
        if (active && self != nullptr && dst != nullptr && src != nullptr && P_cnt > 0) {
          try {
            self->ctx_.bind_device();
            (void)cudaMemcpyAsync(dst, src, P_cnt * sizeof(T), cudaMemcpyDeviceToDevice, stream);
            self->broadcast_params_to_shards();
          } catch (...) {
          }
        }
      }
    } guard{this, d_wf_p, d_saved, P, c0.stream(), any_diff};

    std::vector<const T*> la_srcs(static_cast<std::size_t>(G), nullptr);
    for (std::size_t k = 0; k < num_pts; ++k) {
      c0.bind_device();
      if (d_params_list[k] != d_wf_p) {
        FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_wf_p, d_params_list[k], P * sizeof(T),
                                            cudaMemcpyDeviceToDevice, c0.stream()));
        broadcast_params_to_shards();
      } else if (any_diff && k > 0) {
        FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_wf_p, d_saved, P * sizeof(T),
                                            cudaMemcpyDeviceToDevice, c0.stream()));
        broadcast_params_to_shards();
      }
      worker_pool_->parallel_for([&](int g) {
        const std::size_t gu = static_cast<std::size_t>(g);
        const std::size_t ng = counts_per_rank[gu];
        if (ng == 0) return;
        CudaContext& cg = rank_ctx(g);
        cg.bind_device();
        DeviceArenaScope sc(cg.arena());
        T* d_sign_tmp = cg.arena().alloc<T>(ng);
        T* d_la_out = nullptr;
        if (g == 0) {
          d_la_out = d_log_abs_list[k];
        } else {
          auto& sh = *shards_[gu - 1];
          if (sh.d_tmp_log_abs.size() < ng) sh.d_tmp_log_abs.resize(ng, false, cg.stream());
          d_la_out = sh.d_tmp_log_abs.data();
        }
        rank_wf(g).eval_log_psi_batch(cg, ng, d_R_per_rank[gu], d_sign_tmp, d_la_out);
      });
      la_srcs[0] = (counts_per_rank[0] > 0) ? d_log_abs_list[k] : nullptr;
      for (int g = 1; g < G; ++g) {
        const std::size_t gu = static_cast<std::size_t>(g);
        la_srcs[gu] = (counts_per_rank[gu] > 0) ? shards_[gu - 1]->d_tmp_log_abs.data() : nullptr;
      }
      comm_->gather_rows_to_leader(shard_ctxs_, la_srcs, counts_per_rank, 1, d_log_abs_list[k]);
    }

    if (any_diff) {
      guard.active = false;
      c0.bind_device();
      FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_wf_p, d_saved, P * sizeof(T),
                                          cudaMemcpyDeviceToDevice, c0.stream()));
      broadcast_params_to_shards();
    }
  };
}

template <typename T>
void GpuTrainer<T>::initialize() {
  if (initialized_) return;
  cfg_.validate();
  validate_multi_gpu_config_pre_build();
  walker_partition_ = partition_walkers(cfg_.batch_size, device_ids_.size());
  walker_weights_.resize(device_ids_.size(), 1.0);
  if (cfg_.batch_size > 0) {
    for (std::size_t g = 0; g < device_ids_.size(); ++g) {
      walker_weights_[g] =
          static_cast<double>(walker_partition_.counts[g]) / static_cast<double>(cfg_.batch_size);
    }
  }
  local_batch_size_ = walker_partition_.counts.empty() ? cfg_.batch_size : walker_partition_.counts[0];
  ctx_.bind_device();
  build_system_and_hamiltonian();
  build_wavefunction();
  if (cfg_.smc.enabled) {
    if (spinor_wf_ != nullptr) {
      throw std::invalid_argument(
          "GpuTrainer::initialize: smc.enabled is incompatible with spinor wavefunctions");
    }
    if (cfg_.optim.round2.pt_active()) {
      throw std::invalid_argument(
          "GpuTrainer::initialize: smc.enabled is incompatible with parallel tempering (pt_rungs >= 2)");
    }
    if (lower(cfg_.mcmc.kernel) == "legacy") {
      throw std::invalid_argument(
          "GpuTrainer::initialize: smc.enabled requires a modern MCMC kernel (not legacy)");
    }
  }
  build_symmetry_and_observables();

#ifdef FERMINET_CUDA_TRAIN_HAS_HF
  const bool is_so_ecp = (lower(cfg_.system.relativistic.hamiltonian) == "so_ecp");
  const std::string pre_method_lc = lower(cfg_.pretrain.method);
  if ((pre_method_lc == "hf" || pre_method_lc == "cisd") && !sys_.pbc.enabled &&
      cfg_.system.ecp.empty() && !cfg_.system.gen_ecp.enabled &&
      !cfg_.system.pseudo_hamiltonian.enabled && !is_so_ecp &&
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
        const std::string pre_m = lower(cfg_.pretrain.method);
        if (cfg_.system.states >= 2 && (pre_m == "cisd" || basis.num_ao() <= 24)) {
          ham::CisdResult cisd = ham::run_cisd(sys_, basis, num_states_);
          if (cisd.converged) {
            scf_spec_ = std::move(cisd.spec);
            has_scf_spec_ = true;
            if (opts_.verbose) {
              std::printf("[gpu_trainer] CISD (STO-3G, S=%zu, K=%zu) E =",
                          scf_spec_.num_states, scf_spec_.num_dets);
              for (double es : cisd.state_energies) std::printf(" %.6f", es);
              std::printf(" Ha\n");
            }
          }
        } else {
          ham::HartreeFockResult hf = ham::run_hartree_fock(sys_, basis);
          if (hf.converged) {
            scf_spec_ = (cfg_.system.states >= 2)
                            ? ham::prepare_multistate_scf_spec(
                                  std::move(hf.spec), num_states_, hf.mo_energy_alpha,
                                  hf.mo_energy_beta, opts_.seed)
                            : std::move(hf.spec);
            has_scf_spec_ = true;
            if (opts_.verbose) {
              std::printf("[gpu_trainer] Hartree-Fock (STO-3G) E = %.8f Ha\n", hf.energy);
            }
          }
        }
      } catch (const std::exception& e) {
        if (opts_.verbose) {
          std::printf("[gpu_trainer] Hartree-Fock/CISD unavailable: %s\n", e.what());
        }
      }
    }
  }
#endif
  if (has_scf_spec_ && !spinor_wf_) {
    if (cfg_.system.states >= 2) {
      const std::string pre_m = lower(cfg_.pretrain.method);
      if (scf_spec_.num_dets < num_states_) {
        bool upgraded_cisd = false;
#ifdef FERMINET_CUDA_TRAIN_HAS_HF
        if (pre_m == "cisd" && !sys_.pbc.enabled && scf_spec_.basis.num_ao() > 0 &&
            scf_spec_.basis.num_ao() <= 24 && cfg_.system.ecp.empty() &&
            !cfg_.system.gen_ecp.enabled && !cfg_.system.pseudo_hamiltonian.enabled &&
            custom_ecp_specs_.empty() && pp_per_element_.empty()) {
          try {
            ham::CisdResult cisd = ham::run_cisd(sys_, scf_spec_.basis, num_states_);
            if (cisd.converged && cisd.spec.num_dets >= num_states_) {
              scf_spec_ = std::move(cisd.spec);
              upgraded_cisd = true;
              if (opts_.verbose) {
                std::printf("[gpu_trainer] CISD (custom basis, S=%zu, K=%zu) E =",
                            scf_spec_.num_states, scf_spec_.num_dets);
                for (double es : cisd.state_energies) std::printf(" %.6f", es);
                std::printf(" Ha\n");
              }
            }
          } catch (const std::exception&) {
          }
        }
#endif
        if (!upgraded_cisd) {
          scf_spec_ = ham::prepare_multistate_scf_spec(std::move(scf_spec_), num_states_, {}, {},
                                                       opts_.seed);
        }
      } else if (scf_spec_.num_states < num_states_) {
        scf_spec_ = ham::prepare_multistate_scf_spec(std::move(scf_spec_), num_states_, {}, {},
                                                     opts_.seed);
      }
    }
    scf_target_ = std::make_unique<GpuScfTarget<T>>(scf_spec_);
  }
  if (has_ghf_spec_ && spinor_wf_) {
    ghf_target_ = std::make_unique<GpuSpinorGhfTarget<T>>(ctx_, ghf_spec_);
  }

  build_sampler_and_loss();
  build_excited_objectives();
  build_optimizer();
  if (num_devices() > 1) {
    build_multi_gpu_shards();
  }
  init_walkers();

  if (opts_.write_outputs) {
    save_dir_ = ferminet::opt::ensure_save_directory(cfg_.log.save_path);
    const std::string ckpt =
        ferminet::opt::resolve_restore_checkpoint(save_dir_, cfg_.log.restore_path);
    if (!ckpt.empty()) restore_checkpoint(ckpt);

    ferminet::opt::TrainStatsSchema schema;
    schema.is_complex = wf_->is_complex();
    schema.modern_sampler = (!spinor_wf_) && (lower(cfg_.mcmc.kernel) != "legacy");
    schema.smc_enabled = cfg_.smc.enabled;
    schema.optimizer = opt_type_;
    schema.num_states = static_cast<std::size_t>(std::max(cfg_.system.states, 0));
    schema.has_s2 = cfg_.observables.s2 || (cfg_.optim.spin_energy != 0.0);
    schema.has_spin_pmove = static_cast<bool>(spinor_wf_);
    schema.has_ema_energy = (cfg_.optim.ema_decay > 0.0);
    schema.has_zora_scaled = cfg_.observables.zora_scaled;
    schema.has_spin_orbit = cfg_.observables.spin_orbit;
    schema.has_bp_so_2e = cfg_.observables.bp_so_2e;
    schema.has_breit_pauli = cfg_.observables.breit_pauli;
    schema.has_core_hole = (core_hole_eval_ != nullptr);
    schema.has_lifecycle = lifecycle_ctrl_.enabled();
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

  sync_all_shards();
  initialized_ = true;

  if (opts_.verbose) {
    std::string gpu_desc;
    if (multi_gpu_active()) {
      gpu_desc = " | gpus=" + std::to_string(num_devices()) + " [";
      for (std::size_t g = 0; g < device_ids_.size(); ++g) {
        if (g > 0) gpu_desc += ",";
        gpu_desc += std::to_string(device_ids_[g]);
      }
      gpu_desc += "]";
    }
    std::printf(
        "[gpu_trainer] %s%s (%s on %s%s) | N_e=(%d,%d) atoms=%zu | params=%zu | B=%zu | opt=%s%s | ham=%s\n",
        cfg_.network.network_type.c_str(), spinor_wf_ ? "(spinor)" : "",
        cuda_precision_name(opts_.precision), ctx_.props().name.c_str(), gpu_desc.c_str(),
        sys_.nspins[0], sys_.nspins[1], sys_.num_atoms(), wf_->num_params(), cfg_.batch_size,
        cfg_.optim.optimizer.c_str(), spring_use_sharded_ ? "(sharded)" : "",
        cfg_.system.relativistic.hamiltonian.c_str());
  }
}

template <typename T>
vmc::PretrainHistory GpuTrainer<T>::pretrain(int iterations) {
  initialize();
  vmc::PretrainHistory hist;
  const int iters = (iterations >= 0) ? iterations : cfg_.pretrain.iterations;
  if (lower(cfg_.pretrain.method) == "none" || iters <= 0 || t_ > 0) return hist;

  // Excited-state 2-stage GPU pretraining onto `pretrain_target_ref_` (`BasisAnchorWavefunction` or generic WF):
  if (!spinor_wf_ && (gpu_pretrain_ref_ || pretrain_target_ref_)) {
    const auto t0 = Clock::now();
    const std::size_t B = cfg_.batch_size;
    const std::size_t D = sample_coord_dim_;
    const std::size_t n_c = std::max<std::size_t>(4 * B, 1024);

    GpuAnchorCache<T> target_cache;
    if (gpu_pretrain_ref_) {
      target_cache = sample_gpu_anchor_cache<T>(
          ctx_, sys_, gpu_pretrain_ref_->make_log_psi_fn(), n_c, opts_.seed + 70ULL,
          256, 300, 10, 0.35, /*use_harmonic_nuclear_scale=*/true, "gpu_pretrain_ref");
      const int orb_iters = std::max(0, cfg_.optim.basis_anchor.pretrain_orbital_iterations);
      if (orb_iters > 0) {
        const double mse = pretrain_orbitals_from_ref_cuda<T>(
            ctx_, *base_wf_, *gpu_pretrain_ref_, target_cache, opts_.seed + 71ULL,
            orb_iters, std::min<std::size_t>(B, 512), cfg_.optim.basis_anchor.pretrain_lr, 10.0);
        hist.losses.push_back(mse);
        if (opts_.verbose) {
          std::printf("[gpu_pretrain] Stage-1a orbital MSE (%d iters) = %.6e\n", orb_iters, mse);
        }
      }
    } else {
      std::vector<std::shared_ptr<const void>> tmp_own;
      auto gsp = convert_cpu_ref_to_gpu_anchor<T>(
          ctx_, sys_, pretrain_target_ref_, 0.0, n_c, opts_.seed + 70ULL, 0, tmp_own);
      target_cache = std::move(gsp.cache);
    }

    const int wf_iters = (iterations >= 0) ? iterations
                                           : std::max(iters, cfg_.optim.basis_anchor.pretrain_iterations);
    const double fid = pretrain_to_reference_wf_cuda<T>(
        ctx_, *base_wf_, target_cache, opts_.seed + 72ULL,
        wf_iters, std::min<std::size_t>(B, 512), cfg_.optim.basis_anchor.pretrain_wf_lr, 10.0);
    hist.losses.push_back(1.0 - fid);

    // Re-seed live walkers `d_R_` directly in VRAM from `target_cache`:
    if (cfg_.system.states <= 1 && target_cache.n_cache > 0) {
      for (std::size_t b0 = 0; b0 < B; b0 += target_cache.n_cache) {
        const std::size_t take = std::min(target_cache.n_cache, B - b0);
        FERMINET_CUDA_CHECK(cudaMemcpyAsync(
            d_R_.data() + b0 * D, target_cache.d_positions.data(), take * D * sizeof(T),
            cudaMemcpyDeviceToDevice, ctx_.stream()));
      }
    }
    sampler_state_.invalidate_cache();
    ctx_.synchronize();
    if (opts_.verbose) {
      std::printf("[gpu_trainer] excited pretrain (%d wf iters) fidelity = %.5f in %.2f s\n",
                  wf_iters, fid, ms_since(t0) / 1e3);
    }
    return hist;
  }

  const std::string pre_m_lc = lower(cfg_.pretrain.method);
  if (pre_m_lc != "hf" && pre_m_lc != "cisd") return hist;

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
    if (opts_.verbose) std::printf("[gpu_trainer] pretrain skipped: no SCF/CISD reference\n");
    return hist;
  }

  // Multi-state SCF / CISD pretraining (`system.states >= 2`, NES-VMC & `vmc_overlap`):
  if (cfg_.system.states >= 2) {
    const std::size_t S = num_states_;
    if (scf_target_->num_dets() < S) {
      if (opts_.verbose) {
        std::printf(
            "[gpu_trainer] multi-state pretrain skipped: SCF/CISD reference has only %zu "
            "determinant(s) for states=%zu (provide a larger PySCF basis/CISD via set_scf)\n",
            scf_target_->num_dets(), S);
      }
      return hist;
    }

    const auto t0 = Clock::now();
    const std::size_t B = cfg_.batch_size;
    const std::size_t D1 = sys_.coord_dim();
    const std::size_t D = sample_coord_dim_;
    const std::size_t P = base_wf_->num_params();
    const std::size_t na = sys_.n_alpha();
    const std::size_t nb = sys_.n_beta();

    auto* gnf_base = dynamic_cast<GpuNodusFormer<T>*>(base_wf_.get());
    const ham::MultiStatePretrainPlan plan = ham::build_multistate_pretrain_plan(
        scf_target_->spec(), S, base_wf_->determinants(), gnf_base != nullptr);
    const std::size_t M_slots = plan.det_indices.size();

    DeviceBuffer<T> d_R_c(B * D1);
    DeviceBuffer<T> d_ta(na > 0 ? B * M_slots * na * na : 0);
    DeviceBuffer<T> d_tb(nb > 0 ? B * M_slots * nb * nb : 0);
    DeviceBuffer<T> d_pgrad(P, true, ctx_.stream());

    const std::string pre_opt_name = lower(cfg_.pretrain.optimizer);
    const bool use_pre_lamb = (pre_opt_name == "lamb");
    const double pre_lr = (cfg_.pretrain.lr > 0.0) ? cfg_.pretrain.lr : 3.0e-4;
    ferminet::opt::AdamConfig pre_acfg;
    pre_acfg.lr = {pre_lr, 0.0, 1.0};
    pre_acfg.b1 = 0.9;
    pre_acfg.b2 = 0.999;
    pre_acfg.eps = 1e-8;
    opt::GpuAdamOptimizer<T> pre_adam(pre_acfg, P, 0.0);
    ferminet::opt::LambConfig pre_lcfg;
    pre_lcfg.lr = {pre_lr, 0.0, 1.0};
    pre_lcfg.b1 = 0.9;
    pre_lcfg.b2 = 0.999;
    pre_lcfg.eps = 1e-7;
    opt::GpuLambOptimizer<T> pre_lamb(pre_lcfg, base_wf_->param_blocks(), P);
    if (use_pre_lamb) {
      pre_lamb.init(ctx_, P);
    } else {
      pre_adam.init(ctx_, P);
    }

    GpuSamplerOptions pre_sopts;
    pre_sopts.sampler.kernel = vmc::SamplerKernel::kRwmh;
    pre_sopts.sampler.steps = 1;
    pre_sopts.sampler.blocks = 1;
    pre_sopts.sampler.scale.use_nuclear_scale = false;
    pre_sopts.sampler.adapt_mode = vmc::AdaptMode::kNone;
    GpuSampler<T> pre_sampler(wf_->system(), pre_sopts);
    GpuSamplerState<T> pre_sstate;
    pre_sstate.init(B, D, 0.02, 0.0, 0.5);

    const double scf_frac = std::clamp(cfg_.pretrain.scf_fraction, 0.0, 1.0);
    const GpuScfTarget<T>* scf_ptr = scf_target_.get();
    const GpuWavefunction<T>* wf_ptr = wf_.get();
    const bool scf_has_s_states = (scf_ptr->num_states() >= S);

    GpuLogPsiBatchFn<T> pre_log_psi_fn =
        [wf_ptr, scf_ptr, scf_frac, S, scf_has_s_states](
            CudaContext& c, std::size_t b_cnt, const T* d_r, T* d_s, T* d_la) {
          if (scf_frac <= 0.0 || !scf_has_s_states) {
            wf_ptr->eval_log_psi_batch(c, b_cnt, d_r, d_s, d_la);
            return;
          }
          if (scf_frac >= 1.0) {
            scf_ptr->eval_total_ansatz_log_psi_batch(c, b_cnt, S, d_r, d_s, d_la);
            return;
          }
          DeviceArenaScope scope(c.arena());
          T* nn_s = c.arena().alloc<T>(b_cnt);
          T* nn_l = c.arena().alloc<T>(b_cnt);
          T* sc_s = c.arena().alloc<T>(b_cnt);
          T* sc_l = c.arena().alloc<T>(b_cnt);
          wf_ptr->eval_log_psi_batch(c, b_cnt, d_r, nn_s, nn_l);
          scf_ptr->eval_total_ansatz_log_psi_batch(c, b_cnt, S, d_r, sc_s, sc_l);
          detail::blend_pretrain_log_psi_cuda<T>(c, b_cnt, scf_frac, nn_s, nn_l, sc_s, sc_l, d_s,
                                                 d_la);
        };

    const int every = (iters >= 500) ? 100 : std::max(1, iters / 10);
    hist.losses.reserve(static_cast<std::size_t>(iters));
    hist.pmoves.reserve(static_cast<std::size_t>(iters));

    for (int step_i = 0; step_i < iters; ++step_i) {
      // All S replicas in the meta-determinant share the exact same single-replica marginal
      // distribution; rotating one replica `c = step_i % S` per step supervises all S states'
      // orbitals simultaneously on B configurations with Sx lower pretraining cost.
      const std::size_t c = static_cast<std::size_t>(step_i) % S;
      slice_replica_coords_cuda<T>(ctx_, B, S, D1, c, d_R_.data(), d_R_c.data());
      scf_target_->eval_planned_target_matrices_batch(
          ctx_, B, d_R_c.data(), plan, na > 0 ? d_ta.data() : nullptr,
          nb > 0 ? d_tb.data() : nullptr);
      double loss = 0.0;
      if (plan.multi_det_per_state && gnf_base != nullptr) {
        loss = gnf_base->eval_orbitals_mse_grad_multidet_batch(
            ctx_, B, d_R_c.data(), plan.kdet_per_state,
            na > 0 ? d_ta.data() : nullptr, nb > 0 ? d_tb.data() : nullptr, d_pgrad.data());
      } else {
        loss = base_wf_->eval_orbitals_mse_grad_batch(
            ctx_, B, d_R_c.data(), na > 0 ? d_ta.data() : nullptr,
            nb > 0 ? d_tb.data() : nullptr, d_pgrad.data());
      }
      if (use_pre_lamb) {
        pre_lamb.step(ctx_, base_wf_->d_params(), d_pgrad.data(), P, loss, 0.0);
      } else {
        pre_adam.step(ctx_, base_wf_->d_params(), d_pgrad.data(), P, loss, 0.0);
      }

      pre_sstate.invalidate_cache();
      const vmc::SamplerDiagnostics diag =
          pre_sampler.step(ctx_, B, d_R_.data(), pre_sstate, pre_log_psi_fn, GpuJetBatchFn<T>{},
                           opts_.seed + 77ULL, static_cast<std::uint64_t>(step_i),
                           /*should_adapt=*/false, /*reuse_cached_psi=*/false);

      hist.losses.push_back(loss);
      hist.pmoves.push_back(diag.pmove);
      if (opts_.verbose && (step_i % every == 0 || step_i == iters - 1)) {
        const double el_s = ms_since(t0) / 1e3;
        std::printf("[gpu_pretrain] iter %5d/%d | multi-state (S=%zu%s) orbital MSE = %.6e | pmove = %.3f | %.1fs\n",
                    step_i, iters, S, plan.multi_det_per_state ? ", CISD-multidet" : "", loss,
                    diag.pmove, el_s);
        std::fflush(stdout);
      }
    }

    if (spring_) spring_->init(ctx_, P, wf_->d_params());
    if (kspring_) kspring_->init(ctx_, P, wf_->d_params());
    if (ekspring_) ekspring_->init(ctx_, P, wf_->d_params());
    sampler_state_.invalidate_cache();
    ctx_.synchronize();

    if (opts_.verbose) {
      std::printf("[gpu_trainer] multi-state pretrain (S=%zu, %s, %d iters) done in %.2f s\n",
                  S, plan.multi_det_per_state ? "CISD-multidet" : "SCF/CISD", iters,
                  ms_since(t0) / 1e3);
      std::fflush(stdout);
    }
    return hist;
  }

  const auto t0 = Clock::now();
  const std::size_t B = cfg_.batch_size;
  const std::size_t D = sample_coord_dim_;
  const std::size_t P = wf_->num_params();
  const std::size_t na = sys_.n_alpha();
  const std::size_t nb = sys_.n_beta();
  const std::size_t kdet_scf = scf_target_->num_dets();
  auto* gnf_pre = dynamic_cast<GpuNodusFormer<T>*>(wf_.get());
  const ham::MultiStatePretrainPlan gs_plan = ham::build_multistate_pretrain_plan(
      scf_target_->spec(), 1, wf_->determinants(), gnf_pre != nullptr && wf_->num_states() == 1);
  const bool use_planned_multidet = (gs_plan.multi_det_per_state && gnf_pre != nullptr && wf_->num_states() == 1);
  const std::size_t ta_slots = use_planned_multidet ? gs_plan.det_indices.size() : kdet_scf;

  const std::string pre_opt_name = lower(cfg_.pretrain.optimizer);
  const bool use_pre_lamb = (pre_opt_name == "lamb");
  const double pre_lr = (cfg_.pretrain.lr > 0.0) ? cfg_.pretrain.lr : 3.0e-4;
  ferminet::opt::AdamConfig pre_acfg;
  pre_acfg.lr = {pre_lr, 0.0, 1.0};
  pre_acfg.b1 = 0.9;
  pre_acfg.b2 = 0.999;
  pre_acfg.eps = 1e-8;
  opt::GpuAdamOptimizer<T> pre_adam(pre_acfg, P, 0.0);
  ferminet::opt::LambConfig pre_lcfg;
  pre_lcfg.lr = {pre_lr, 0.0, 1.0};
  pre_lcfg.b1 = 0.9;
  pre_lcfg.b2 = 0.999;
  pre_lcfg.eps = 1e-7;
  opt::GpuLambOptimizer<T> pre_lamb(pre_lcfg, wf_->param_blocks(), P);
  if (use_pre_lamb) {
    pre_lamb.init(ctx_, P);
  } else {
    pre_adam.init(ctx_, P);
  }

  GpuSamplerOptions pre_sopts;
  pre_sopts.sampler.kernel = vmc::SamplerKernel::kRwmh;
  pre_sopts.sampler.steps = 1;
  pre_sopts.sampler.blocks = 1;
  pre_sopts.sampler.scale.use_nuclear_scale = false;
  pre_sopts.sampler.adapt_mode = vmc::AdaptMode::kNone;

  const double scf_frac = std::clamp(cfg_.pretrain.scf_fraction, 0.0, 1.0);
  const int every = std::max(1, iters / 10);
  hist.losses.reserve(static_cast<std::size_t>(iters));
  hist.pmoves.reserve(static_cast<std::size_t>(iters));

  if (multi_gpu_active()) {
    const int G = num_devices();
    struct PretrainRankState {
      int device_id = 0;
      DeviceBuffer<T> d_ta;
      DeviceBuffer<T> d_tb;
      DeviceBuffer<T> d_ta0;
      DeviceBuffer<T> d_tb0;
      DeviceBuffer<T> d_pgrad;
      std::unique_ptr<GpuSampler<T>> sampler;
      GpuSamplerState<T> sstate;
      GpuLogPsiBatchFn<T> log_psi_fn;
      ~PretrainRankState() noexcept {
        (void)cudaSetDevice(device_id);
        sampler.reset();
        sstate = GpuSamplerState<T>{};
        d_pgrad = DeviceBuffer<T>{};
        d_tb0 = DeviceBuffer<T>{};
        d_ta0 = DeviceBuffer<T>{};
        d_tb = DeviceBuffer<T>{};
        d_ta = DeviceBuffer<T>{};
      }
    };
    std::vector<std::unique_ptr<PretrainRankState>> pre_ranks(static_cast<std::size_t>(G));
    for (int g = 0; g < G; ++g) {
      const std::size_t gu = static_cast<std::size_t>(g);
      const std::size_t bg = walker_partition_.counts[gu];
      auto& cg = rank_ctx(g);
      cg.bind_device();
      auto ps = std::make_unique<PretrainRankState>();
      ps->device_id = cg.device_id();
      cudaStream_t st = cg.stream();
      if (na > 0) ps->d_ta.resize(bg * ta_slots * na * na, false, st);
      if (nb > 0) ps->d_tb.resize(bg * ta_slots * nb * nb, false, st);
      if (!use_planned_multidet && kdet_scf > 1 && na > 0) ps->d_ta0.resize(bg * na * na, false, st);
      if (!use_planned_multidet && kdet_scf > 1 && nb > 0) ps->d_tb0.resize(bg * nb * nb, false, st);
      ps->d_pgrad.resize(P, true, st);
      ps->sampler = std::make_unique<GpuSampler<T>>(sys_, pre_sopts);
      ps->sstate.init(bg, D, 0.02, 0.0, 0.5);
      const GpuScfTarget<T>* scf_p =
          (g == 0) ? scf_target_.get() : shards_[gu - 1]->scf_target.get();
      const GpuWavefunction<T>* wf_p = &rank_wf(g);
      ps->log_psi_fn =
          [wf_p, scf_p, scf_frac](CudaContext& c, std::size_t b_cnt, const T* d_r, T* d_s, T* d_la) {
            if (scf_frac <= 0.0) {
              wf_p->eval_log_psi_batch(c, b_cnt, d_r, d_s, d_la);
              return;
            }
            if (scf_frac >= 1.0) {
              scf_p->eval_log_psi_batch(c, b_cnt, d_r, d_s, d_la);
              return;
            }
            DeviceArenaScope scope(c.arena());
            T* nn_s = c.arena().alloc<T>(b_cnt);
            T* nn_l = c.arena().alloc<T>(b_cnt);
            T* sc_s = c.arena().alloc<T>(b_cnt);
            T* sc_l = c.arena().alloc<T>(b_cnt);
            wf_p->eval_log_psi_batch(c, b_cnt, d_r, nn_s, nn_l);
            scf_p->eval_log_psi_batch(c, b_cnt, d_r, sc_s, sc_l);
            detail::blend_pretrain_log_psi_cuda<T>(c, b_cnt, scf_frac, nn_s, nn_l, sc_s, sc_l, d_s,
                                                   d_la);
          };
      pre_ranks[gu] = std::move(ps);
    }
    ctx_.bind_device();

    std::vector<const T*> pgrad_srcs(static_cast<std::size_t>(G));
    for (int g = 0; g < G; ++g) {
      pgrad_srcs[static_cast<std::size_t>(g)] = pre_ranks[static_cast<std::size_t>(g)]->d_pgrad.data();
    }
    std::vector<double> rank_losses(static_cast<std::size_t>(G), 0.0);
    std::vector<double> rank_pmoves(static_cast<std::size_t>(G), 0.0);

    for (int s = 0; s < iters; ++s) {
      worker_pool_->parallel_for([&](int g) {
        const std::size_t gu = static_cast<std::size_t>(g);
        const std::size_t bg = walker_partition_.counts[gu];
        auto& cg = rank_ctx(g);
        cg.bind_device();
        auto& ps = *pre_ranks[gu];
        auto& wf_g = rank_wf(g);
        const GpuScfTarget<T>& scf_g =
            (g == 0) ? *scf_target_ : *shards_[gu - 1]->scf_target;
        const T* d_R_g = rank_d_R(g);
        auto* gnf_g = dynamic_cast<GpuNodusFormer<T>*>(&wf_g);

        double loss_g = 0.0;
        if (use_planned_multidet && gnf_g != nullptr) {
          scf_g.eval_planned_target_matrices_batch(
              cg, bg, d_R_g, gs_plan, na > 0 ? ps.d_ta.data() : nullptr,
              nb > 0 ? ps.d_tb.data() : nullptr);
          loss_g = gnf_g->eval_orbitals_mse_grad_multidet_batch(
              cg, bg, d_R_g, gs_plan.kdet_per_state, na > 0 ? ps.d_ta.data() : nullptr,
              nb > 0 ? ps.d_tb.data() : nullptr, ps.d_pgrad.data());
        } else {
          scf_g.eval_target_matrices_batch(cg, bg, d_R_g, na > 0 ? ps.d_ta.data() : nullptr,
                                           nb > 0 ? ps.d_tb.data() : nullptr);
          if (kdet_scf > 1 && wf_g.num_states() == 1 && gnf_g != nullptr) {
            loss_g = gnf_g->eval_orbitals_mse_grad_multidet_batch(
                cg, bg, d_R_g, kdet_scf, na > 0 ? ps.d_ta.data() : nullptr,
                nb > 0 ? ps.d_tb.data() : nullptr, ps.d_pgrad.data());
          } else {
            const T* ta_use = na > 0 ? ps.d_ta.data() : nullptr;
            const T* tb_use = nb > 0 ? ps.d_tb.data() : nullptr;
            if (kdet_scf > 1) {
              if (na > 0) {
                FERMINET_CUDA_CHECK(cudaMemcpy2DAsync(
                    ps.d_ta0.data(), na * na * sizeof(T), ps.d_ta.data(),
                    kdet_scf * na * na * sizeof(T), na * na * sizeof(T), bg,
                    cudaMemcpyDeviceToDevice, cg.stream()));
                ta_use = ps.d_ta0.data();
              }
              if (nb > 0) {
                FERMINET_CUDA_CHECK(cudaMemcpy2DAsync(
                    ps.d_tb0.data(), nb * nb * sizeof(T), ps.d_tb.data(),
                    kdet_scf * nb * nb * sizeof(T), nb * nb * sizeof(T), bg,
                    cudaMemcpyDeviceToDevice, cg.stream()));
                tb_use = ps.d_tb0.data();
              }
            }
            loss_g = wf_g.eval_orbitals_mse_grad_batch(cg, bg, d_R_g, ta_use, tb_use,
                                                       ps.d_pgrad.data());
          }
        }
        rank_losses[gu] = loss_g;
      });

      double loss = 0.0;
      for (int g = 0; g < G; ++g) {
        loss += walker_weights_[static_cast<std::size_t>(g)] *
                rank_losses[static_cast<std::size_t>(g)];
      }
      comm_->allreduce_sum_to_leader(shard_ctxs_, pgrad_srcs, pre_ranks[0]->d_pgrad.data(), P,
                                     walker_weights_);
      ctx_.bind_device();
      if (use_pre_lamb) {
        pre_lamb.step(ctx_, wf_->d_params(), pre_ranks[0]->d_pgrad.data(), P, loss, 0.0);
      } else {
        pre_adam.step(ctx_, wf_->d_params(), pre_ranks[0]->d_pgrad.data(), P, loss, 0.0);
      }
      broadcast_params_to_shards();

      worker_pool_->parallel_for([&](int g) {
        const std::size_t gu = static_cast<std::size_t>(g);
        const std::size_t bg = walker_partition_.counts[gu];
        auto& cg = rank_ctx(g);
        cg.bind_device();
        auto& ps = *pre_ranks[gu];
        ps.sstate.invalidate_cache();
        const vmc::SamplerDiagnostics diag = ps.sampler->step(
            cg, bg, rank_d_R(g), ps.sstate, ps.log_psi_fn, GpuJetBatchFn<T>{},
            derive_rank_seed(opts_.seed + 77ULL, g), static_cast<std::uint64_t>(s),
            /*should_adapt=*/false, /*reuse_cached_psi=*/false);
        rank_pmoves[gu] = diag.pmove;
      });
      ctx_.bind_device();

      double pmove = 0.0;
      for (int g = 0; g < G; ++g) {
        pmove += walker_weights_[static_cast<std::size_t>(g)] *
                 rank_pmoves[static_cast<std::size_t>(g)];
      }
      hist.losses.push_back(loss);
      hist.pmoves.push_back(pmove);
      if (opts_.verbose && (s % every == 0 || s == iters - 1)) {
        std::printf("[gpu_pretrain] iter %5d | orbital MSE = %.6e | pmove = %.3f\n", s, loss,
                    pmove);
      }
    }
    sync_all_shards();
    pre_ranks.clear();
    ctx_.bind_device();
  } else {
    DeviceBuffer<T> d_ta(na > 0 ? B * ta_slots * na * na : 0);
    DeviceBuffer<T> d_tb(nb > 0 ? B * ta_slots * nb * nb : 0);
    DeviceBuffer<T> d_ta0((!use_planned_multidet && kdet_scf > 1 && na > 0) ? B * na * na : 0);
    DeviceBuffer<T> d_tb0((!use_planned_multidet && kdet_scf > 1 && nb > 0) ? B * nb * nb : 0);
    DeviceBuffer<T> d_pgrad(P, true, ctx_.stream());

    GpuSampler<T> pre_sampler(sys_, pre_sopts);
    GpuSamplerState<T> pre_sstate;
    pre_sstate.init(B, D, 0.02, 0.0, 0.5);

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

    for (int s = 0; s < iters; ++s) {
      double loss = 0.0;
      if (use_planned_multidet) {
        scf_target_->eval_planned_target_matrices_batch(
            ctx_, B, d_R_.data(), gs_plan, na > 0 ? d_ta.data() : nullptr,
            nb > 0 ? d_tb.data() : nullptr);
        loss = gnf_pre->eval_orbitals_mse_grad_multidet_batch(
            ctx_, B, d_R_.data(), gs_plan.kdet_per_state, na > 0 ? d_ta.data() : nullptr,
            nb > 0 ? d_tb.data() : nullptr, d_pgrad.data());
      } else {
        scf_target_->eval_target_matrices_batch(ctx_, B, d_R_.data(),
                                                na > 0 ? d_ta.data() : nullptr,
                                                nb > 0 ? d_tb.data() : nullptr);
        if (kdet_scf > 1 && wf_->num_states() == 1 && gnf_pre != nullptr) {
          loss = gnf_pre->eval_orbitals_mse_grad_multidet_batch(
              ctx_, B, d_R_.data(), kdet_scf, na > 0 ? d_ta.data() : nullptr,
              nb > 0 ? d_tb.data() : nullptr, d_pgrad.data());
        } else {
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
          loss = wf_->eval_orbitals_mse_grad_batch(ctx_, B, d_R_.data(), ta_use, tb_use,
                                                   d_pgrad.data());
        }
      }
      if (use_pre_lamb) {
        pre_lamb.step(ctx_, wf_->d_params(), d_pgrad.data(), P, loss, 0.0);
      } else {
        pre_adam.step(ctx_, wf_->d_params(), d_pgrad.data(), P, loss, 0.0);
      }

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
  invalidate_all_sampler_caches();
  sync_all_shards();

  if (opts_.verbose) {
    std::printf("[gpu_trainer] pretrain (GPU %s, %d iters) done in %.2f s\n",
                use_planned_multidet ? "planned multidet orbital MSE" : "orbital MSE", iters,
                ms_since(t0) / 1e3);
  }
  return hist;
}

template <typename T>
double GpuTrainer<T>::run_mcmc_step(std::uint64_t step_idx,
                                    bool should_adapt,
                                    bool reuse_cached_psi,
                                    double* spin_pmove_out,
                                    double sampling_alpha,
                                    const double* d_alpha_per_walker,
                                    vmc::SamplerDiagnostics* diag_out) {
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
    landscape_telemetry_.last_mcmc_alpha = 2.0;
    if (spin_pmove_out != nullptr) *spin_pmove_out = st.spin_pmove;
    if (diag_out != nullptr) {
      *diag_out = vmc::SamplerDiagnostics{};
      diag_out->pmove = st.pmove;
    }
    return st.pmove;
  }
  const double alpha =
      (std::isfinite(sampling_alpha) && sampling_alpha > 0.0) ? sampling_alpha : 2.0;
  if (!multi_gpu_active()) {
    const vmc::SamplerDiagnostics d =
        sampler_->step(ctx_, cfg_.batch_size, d_R_.data(), sampler_state_, log_psi_fn_, jet_fn_,
                       opts_.seed, step_idx, should_adapt, reuse_cached_psi, val_grad_fn_, se_fn_,
                       alpha, d_alpha_per_walker);
    landscape_telemetry_.last_mcmc_alpha = alpha;
    if (diag_out != nullptr) *diag_out = d;
    return d.pmove;
  }

  const int G = num_devices();
  const double prev_pmove_ema = sampler_state_.host.pmove_ema;
  const double prev_ess_ema = sampler_state_.host.ess_ema;
  std::vector<vmc::SamplerDiagnostics> diags(static_cast<std::size_t>(G));
  worker_pool_->parallel_for([&](int g) {
    const std::size_t gu = static_cast<std::size_t>(g);
    auto& cg = rank_ctx(g);
    cg.bind_device();
    const std::size_t bg = walker_partition_.counts[gu];
    const auto& lpfn = (g == 0) ? log_psi_fn_ : shards_[gu - 1]->log_psi_fn;
    const auto& jfn = (g == 0) ? jet_fn_ : shards_[gu - 1]->jet_fn;
    const auto& vgfn = (g == 0) ? val_grad_fn_ : shards_[gu - 1]->val_grad_fn;
    const auto& sfn = (g == 0) ? se_fn_ : shards_[gu - 1]->se_fn;
    auto& sstate = rank_sampler_state(g);
    diags[gu] = rank_sampler(g).step(
        cg, bg, rank_d_R(g), sstate, lpfn, jfn, derive_rank_seed(opts_.seed, g), step_idx,
        /*should_adapt=*/false, reuse_cached_psi && sstate.cache_valid, vgfn, sfn, alpha, nullptr);
  });
  ctx_.bind_device();

  vmc::SamplerDiagnostics global_diag{};
  double global_pmove = 0.0;
  double global_steps = 0.0;
  double global_msjd = 0.0;
  double global_msjd_core = 0.0;
  double global_msjd_val = 0.0;
  double global_ess = 0.0;
  for (int g = 0; g < G; ++g) {
    const std::size_t gu = static_cast<std::size_t>(g);
    const double wg = walker_weights_[gu];
    global_pmove += wg * diags[gu].pmove;
    global_steps += wg * diags[gu].steps_taken;
    global_msjd += wg * diags[gu].msjd;
    global_msjd_core += wg * diags[gu].msjd_core;
    global_msjd_val += wg * diags[gu].msjd_valence;
    global_ess += wg * diags[gu].ess_ratio;
  }

  // Unified global-pmove width adaptation on leader, broadcast to all shards:
  const auto& sopts = sampler_->options();
  const auto& scfg = sopts.sampler;
  if (should_adapt) {
    const int adapt_step_before = sampler_state_.host.adapt_step;
    if (sopts.legacy_adapt_frequency > 0 && scfg.adapt_mode == vmc::AdaptMode::kLegacy) {
      vmc::update_mcmc_width(static_cast<int>(step_idx), sampler_state_.legacy_width,
                             sopts.legacy_adapt_frequency, global_pmove,
                             sampler_state_.legacy_pmoves, sopts.legacy_pmove_max,
                             sopts.legacy_pmove_min);
      sampler_state_.host.width = sampler_state_.legacy_width;
    } else {
      vmc::adapt_primary_width(sampler_state_.host.width, sampler_state_.host.log_width_avg,
                               sampler_state_.host.adapt_h, sampler_state_.host.adapt_step,
                               global_pmove, /*should_adapt=*/(global_steps > 0.0),
                               scfg.adapt_mode, sampler_->effective_target_pmove(),
                               scfg.adapt_rate, scfg.min_width, scfg.max_width);
      if (scfg.kernel == vmc::SamplerKernel::kHybrid && scfg.hybrid_secondary_steps > 0) {
        sampler_state_.host.secondary_width = vmc::adapt_secondary_width(
            sampler_state_.host.secondary_width, adapt_step_before, global_pmove, true,
            scfg.adapt_mode, 0.50, scfg.adapt_rate, scfg.min_width, scfg.max_width);
      }
      sampler_state_.legacy_width = sampler_state_.host.width;
    }
  }
  sampler_state_.host.pmove_ema =
      (global_steps > 0.0) ? (0.9 * prev_pmove_ema + 0.1 * global_pmove) : prev_pmove_ema;
  sampler_state_.host.ess_ema = 0.9 * prev_ess_ema + 0.1 * global_ess;
  sync_sampler_state_to_shards();

  global_diag.pmove = global_pmove;
  global_diag.width = sampler_state_.host.width;
  global_diag.msjd = global_msjd;
  global_diag.msjd_core = global_msjd_core;
  global_diag.msjd_valence = global_msjd_val;
  global_diag.ess_ratio = global_ess;
  global_diag.smc_resampled = 0.0;
  global_diag.steps_taken = global_steps;

  landscape_telemetry_.last_mcmc_alpha = alpha;
  if (diag_out != nullptr) *diag_out = global_diag;
  return global_pmove;
}

template <typename T>
void GpuTrainer<T>::run_burn_in_sweeps(int n, std::uint64_t seed_base, const char* label) {
  if (n <= 0) return;
  const auto t0 = Clock::now();
  double pm = 0.0;
  for (int i = 0; i < n; ++i) {
    pm = run_mcmc_step(seed_base + static_cast<std::uint64_t>(i), /*should_adapt=*/true,
                       /*reuse_cached_psi=*/(i > 0));
  }
  sync_all_shards();
  if (opts_.verbose) {
    std::printf("[gpu_trainer] %s: %d sweeps, pmove = %.3f, width = %.4f (%.2f s)\n", label, n, pm,
                mcmc_width(), ms_since(t0) / 1e3);
  }
}

template <typename T>
void GpuTrainer<T>::burn_in(int steps) {
  initialize();
  const int n = (steps >= 0) ? steps : cfg_.mcmc.burn_in;
  if (steps > 0) pending_restore_burn_in_ = 0;
  if (n <= 0 || (steps < 0 && t_ > 0)) return;
  run_burn_in_sweeps(n, 0xB000000ULL, "burn-in");
}

template <typename T>
void GpuTrainer<T>::warmup_curvature(int steps) {
  initialize();
  pending_restore_warmup_steps_ = 0;
  init_warmup_done_ = true;
  if (steps <= 0 || spinor_wf_ || (!kfac_ && !kspring_ && !ekspring_)) return;
  const auto t0 = Clock::now();
  const std::size_t B = cfg_.batch_size;
  if (B == 0) return;
  const bool ck_ekspring = (ekspring_ && ekspring_->config().centered_marginal_kfac);
  if (!ck_ekspring) {
    FERMINET_CUDA_CHECK(cudaMemsetAsync(d_grad_weights_.data(), 0, B * sizeof(T), ctx_.stream()));
  }
  const std::size_t P = wf_->num_params();
  const std::size_t D = sample_coord_dim_;
  const std::size_t r_ck =
      ck_ekspring ? std::min<std::size_t>(B, std::max<std::size_t>(1, ekspring_->config().subsample_size))
                  : 0;
  double pm = 0.0;
  for (int s = 0; s < steps; ++s) {
    pm = run_mcmc_step(0xC000000ULL + static_cast<std::uint64_t>(s), /*should_adapt=*/true,
                       /*reuse_cached_psi=*/(s > 0 || sampler_state_.cache_valid));
    if (ck_ekspring) {
      if (multi_gpu_active()) {
        const int G = num_devices();
        const WalkerPartition ck_part = partition_walkers(r_ck, static_cast<std::size_t>(G));
        worker_pool_->parallel_for([&](int g) {
          const std::size_t gu = static_cast<std::size_t>(g);
          const std::size_t rg = ck_part.counts[gu];
          if (rg == 0) return;
          const std::size_t bg = walker_partition_.counts[gu];
          auto& cg = rank_ctx(g);
          cg.bind_device();
          cudaStream_t st = cg.stream();
          DeviceBuffer<T>& b_sub_O = (g == 0) ? d_sub_O_ : shards_[gu - 1]->d_sub_O;
          if (g > 0 && b_sub_O.size() < rg * P) b_sub_O.resize(rg * P, false, st);
          const T* d_eval_R = rank_d_R(g);
          if (rg < bg) {
            const std::size_t offset = (static_cast<std::size_t>(s) * rg) % bg;
            PinnedHostBuffer<std::size_t>& h_pin =
                (g == 0) ? h_idx_pinned_ : shards_[gu - 1]->h_idx_pinned;
            if (h_pin.size() < rg) {
              cg.synchronize();
              h_pin.resize(rg);
            }
            for (std::size_t i = 0; i < rg; ++i) h_pin.data()[i] = (offset + i) % bg;
            DeviceBuffer<std::size_t>& b_idx = (g == 0) ? d_sub_idx_ : shards_[gu - 1]->d_sub_idx;
            DeviceBuffer<T>& b_sub_R = (g == 0) ? d_sub_R_ : shards_[gu - 1]->d_sub_R;
            if (b_idx.size() < rg) b_idx.resize(rg, false, st);
            if (b_sub_R.size() < rg * D) b_sub_R.resize(rg * D, false, st);
            b_idx.upload(h_pin.data(), rg, st);
            detail::gather_walker_rows_cuda<T>(cg, rg, D, rank_d_R(g), b_idx.data(), b_sub_R.data());
            d_eval_R = b_sub_R.data();
          }
          rank_wf(g).eval_param_grad_batch(cg, rg, d_eval_R, nullptr, nullptr, b_sub_O.data());
        });
        std::vector<const T*> o_srcs(static_cast<std::size_t>(G), nullptr);
        o_srcs[0] = (ck_part.counts[0] > 0) ? d_sub_O_.data() : nullptr;
        for (int g = 1; g < G; ++g) {
          const std::size_t gu = static_cast<std::size_t>(g);
          o_srcs[gu] = (ck_part.counts[gu] > 0) ? shards_[gu - 1]->d_sub_O.data() : nullptr;
        }
        comm_->gather_rows_to_leader(shard_ctxs_, o_srcs, ck_part.counts, P, d_sub_O_.data());
        ekspring_->warmup_curvature_from_scores(
            ctx_, ConstDeviceMatrixView<T>(d_sub_O_.data(), r_ck, P, P),
            /*refresh_eigenbases=*/(s + 1 == steps));
        continue;
      }
      const T* d_sub_R_eval = d_R_.data();
      if (r_ck < B) {
        const std::size_t offset = (static_cast<std::size_t>(s) * r_ck) % B;
        if (h_idx_pinned_.size() < r_ck) h_idx_pinned_.resize(r_ck);
        std::size_t* h_idx = h_idx_pinned_.data();
        for (std::size_t i = 0; i < r_ck; ++i) h_idx[i] = (offset + i) % B;
        d_sub_idx_.upload(h_idx, r_ck, ctx_.stream());
        detail::gather_walker_rows_cuda<T>(ctx_, r_ck, D, d_R_.data(), d_sub_idx_.data(),
                                           d_sub_R_.data());
        d_sub_R_eval = d_sub_R_.data();
      }
      wf_->eval_param_grad_batch(ctx_, r_ck, d_sub_R_eval, nullptr, nullptr, d_sub_O_.data());
      ekspring_->warmup_curvature_from_scores(
          ctx_, ConstDeviceMatrixView<T>(d_sub_O_.data(), r_ck, P, P),
          /*refresh_eigenbases=*/(s + 1 == steps));
      continue;
    }
    if (multi_gpu_active()) {
      eval_param_grad_parallel(d_grad_weights_.data(), d_grad_.data(), &kfac_stats_);
    } else {
      wf_->eval_param_grad_batch(ctx_, B, d_R_.data(), d_grad_weights_.data(), d_grad_.data(),
                                 nullptr, &kfac_stats_);
    }
    const auto kfac_inputs = make_kfac_inputs<T>(kfac_stats_);
    if (kfac_) {
      kfac_->update_ema(ctx_, kfac_inputs, cfg_.optim.kfac.cov_ema_decay);
    } else if (kspring_) {
      kspring_->curvature().update_ema(ctx_, kfac_inputs, cfg_.optim.kspring.cov_ema_decay);
    } else if (ekspring_) {
      ekspring_->warmup_curvature(ctx_, kfac_inputs, /*refresh_eigenbases=*/(s + 1 == steps));
    }
  }
  sync_all_shards();
  if (opts_.verbose) {
    std::printf("[gpu_trainer] curvature warmup (%s): %d steps, pmove = %.3f, width = %.4f (%.2f s)\n",
                opt_type_.c_str(), steps, pm, mcmc_width(), ms_since(t0) / 1e3);
  }
}

template <typename T>
void GpuTrainer<T>::run_pending_restore_warmup() {
  if (pending_restore_burn_in_ <= 0 && pending_restore_warmup_steps_ <= 0) return;
  const int b_steps = pending_restore_burn_in_;
  const int w_steps = pending_restore_warmup_steps_;
  pending_restore_burn_in_ = 0;
  pending_restore_warmup_steps_ = 0;
  if (b_steps > 0) {
    run_burn_in_sweeps(b_steps, 0xB500000ULL, "restore burn-in");
  }
  if (w_steps > 0) {
    warmup_curvature(w_steps);
  }
}

template <typename T>
void GpuTrainer<T>::reset_optimizer_velocity() {
  if (kfac_) kfac_->reset_velocity(ctx_);
  if (spring_) spring_->reset_velocity(ctx_);
  if (kspring_) kspring_->reset_velocity(ctx_);
  if (ekspring_) {
    ekspring_->reset_velocity(ctx_);
    if (opt_type_ == "adam_ekspring") ekspring_->reset_progressive_adam(ctx_);
  }
  if (second_order_) {
    if (spring_) {
      spring_->clear_dynamic_overrides();
      second_order_->reset_dynamic_state(spring_->current_base_nc(), spring_->current_base_damping());
    } else if (ekspring_) {
      ekspring_->clear_dynamic_overrides();
      second_order_->reset_dynamic_state(ekspring_->current_base_nc(),
                                         ekspring_->current_base_damping());
    }
  }
}

template <typename T>
void GpuTrainer<T>::sgdr_set_horizon(std::int64_t horizon) {
  sgdr_horizon_ = (horizon > 0) ? horizon : cfg_.optim.iterations;
  if (spring_) spring_->set_total_iterations(sgdr_horizon_);
  if (ekspring_) ekspring_->set_total_iterations(sgdr_horizon_);
}

template <typename T>
void GpuTrainer<T>::round2_set_horizon(std::int64_t horizon) {
  const std::int64_t r2_h = (horizon > 0) ? horizon : cfg_.optim.iterations;
  round2_horizon_ = std::max<std::int64_t>(r2_h, 1);
  if (spring_) spring_->set_round2_total_iterations(r2_h);
  if (ekspring_) ekspring_->set_round2_total_iterations(r2_h);
}

template <typename T>
bool GpuTrainer<T>::homotopy_deformed_at_step(std::int64_t step_t) const noexcept {
  if (lifecycle_ctrl_.enabled()) {
    return (lifecycle_ctrl_.phase() == ferminet::opt::LifecyclePhase::Escape);
  }
  const auto& lc = cfg_.optim.landscape;
  if (!lc.homotopy) return false;
  const bool allow_l =
      !spinor_wf_ && (cfg_.system.states < 2) && !overlap_eval_ && !anchor_eval_ &&
      !maxmin_eval_ && (opt_type_ != "none");
  if (!allow_l) return false;
  const std::int64_t T_tot = std::max<std::int64_t>(landscape_horizon_, 1);
  const double T_hom = lc.homotopy_frac * static_cast<double>(T_tot);
  return (T_hom > 0.0 && static_cast<double>(step_t) < T_hom);
}

template <typename T>
void GpuTrainer<T>::sgdr_begin_step_check() {
  const auto& rc = cfg_.optim.robust;
  if (rc.sgdr_cycles < 2 || spinor_wf_ || (!spring_ && !ekspring_) || opt_type_ == "adam_ekspring") {
    return;
  }
  const auto sgdr = ferminet::opt::eval_sgdr_schedule(t_, sgdr_horizon_, rc);
  if (sgdr_last_cycle_ >= 0 && sgdr.cycle_idx != sgdr_last_cycle_) {
    const std::size_t P = wf_->num_params();
    const std::size_t local_BD = local_batch_size_ * sample_coord_dim_;
    const bool worsened = !sgdr_cycle_ema_init_ || !std::isfinite(sgdr_cycle_ema_energy_) ||
                          (sgdr_cycle_ema_energy_ > sgdr_best_ema_energy_);
    if (rc.sgdr_best_restore && sgdr_has_best_ && worsened &&
        d_sgdr_best_params_.size() == P && P > 0) {
      FERMINET_CUDA_CHECK(cudaMemcpyAsync(wf_->d_params(), d_sgdr_best_params_.data(),
                                          P * sizeof(T), cudaMemcpyDeviceToDevice, ctx_.stream()));
      broadcast_params_to_shards();
      if (d_sgdr_best_R_.size() == local_BD && local_BD > 0) {
        FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_R_.data(), d_sgdr_best_R_.data(), local_BD * sizeof(T),
                                            cudaMemcpyDeviceToDevice, ctx_.stream()));
      }
      if (multi_gpu_active()) {
        const std::size_t D = sample_coord_dim_;
        worker_pool_->parallel_for([&](int g) {
          if (g == 0) return;
          auto& sh = *shards_[static_cast<std::size_t>(g - 1)];
          sh.ctx->bind_device();
          const std::size_t sh_bd = sh.walker_count * D;
          if (sh.d_sgdr_best_R.size() == sh_bd && sh_bd > 0) {
            FERMINET_CUDA_CHECK(cudaMemcpyAsync(sh.d_R.data(), sh.d_sgdr_best_R.data(),
                                                sh_bd * sizeof(T), cudaMemcpyDeviceToDevice,
                                                sh.ctx->stream()));
          }
        });
        ctx_.bind_device();
      }
      if (ema_initialized_ && d_ema_params_.size() == P) {
        detail::update_ema_params_f64_cuda<T>(ctx_, P, cfg_.optim.ema_decay,
                                              d_sgdr_best_params_.data(), d_ema_params_.data(),
                                              /*init=*/true);
        ema_host_dirty_ = true;
      }
      invalidate_all_sampler_caches(/*clear_momentum_and_prev=*/true);
      // Always flush #R1 history & reset second-order dynamic trust-region state on a discontinuous
      // best-basin parameter/walker teleport, even when `sgdr_reset_velocity == false`.
      if (ekspring_) ekspring_->flush_history();
      if (second_order_) {
        if (spring_) {
          spring_->clear_dynamic_overrides();
          second_order_->reset_dynamic_state(spring_->current_base_nc(),
                                             spring_->current_base_damping());
        } else if (ekspring_) {
          ekspring_->clear_dynamic_overrides();
          second_order_->reset_dynamic_state(ekspring_->current_base_nc(),
                                             ekspring_->current_base_damping());
        }
      }
      ++sgdr_restores_count_;
      if (opts_.verbose) {
        std::printf(
            "[sgdr] cycle %d -> %d (step %lld): restored best basin (EMA E = %+.6f -> best = %+.6f)\n",
            sgdr_last_cycle_, sgdr.cycle_idx, static_cast<long long>(t_), sgdr_cycle_ema_energy_,
            sgdr_best_ema_energy_);
        std::fflush(stdout);
      }
    }
    sgdr_cycle_ema_init_ = false;
    sgdr_cycle_steps_ = 0;
    if (rc.sgdr_reset_velocity) {
      reset_optimizer_velocity();
    }
  }
  sgdr_last_cycle_ = sgdr.cycle_idx;
}

template <typename T>
void GpuTrainer<T>::sgdr_end_step_update(const train::TrainStepStats& st,
                                         bool rolled_back,
                                         bool step_was_homotopy_deformed) {
  const auto& rc = cfg_.optim.robust;
  if (rc.sgdr_cycles < 2 || spinor_wf_ || (!spring_ && !ekspring_) || opt_type_ == "adam_ekspring") {
    return;
  }
  // Cross-track (A): Defer SGDR cycle EMA & best-basin snapshot tracking while homotopy is
  // deforming V_ee (t_ < T_hom) so deformed energies never falsely beat exact ground-state energies!
  if (step_was_homotopy_deformed) {
    sgdr_cycle_ema_init_ = false;
    sgdr_cycle_steps_ = 0;
    return;
  }
  const std::size_t P = wf_->num_params();
  const std::size_t local_BD = local_batch_size_ * sample_coord_dim_;
  if (st.finite && !rolled_back) {
    const double a = std::clamp(rc.sgdr_ema_alpha, 1.0e-3, 1.0);
    sgdr_cycle_ema_energy_ =
        sgdr_cycle_ema_init_ ? ((1.0 - a) * sgdr_cycle_ema_energy_ + a * st.energy) : st.energy;
    sgdr_cycle_ema_init_ = true;
    ++sgdr_cycle_steps_;
    if (rc.sgdr_best_restore && sgdr_cycle_steps_ >= std::max(1, rc.sgdr_eval_warmup) &&
        (!sgdr_has_best_ || sgdr_cycle_ema_energy_ < sgdr_best_ema_energy_) && P > 0) {
      if (d_sgdr_best_params_.size() != P) d_sgdr_best_params_.resize(P, false, ctx_.stream());
      if (d_sgdr_best_R_.size() != local_BD) d_sgdr_best_R_.resize(local_BD, false, ctx_.stream());
      FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_sgdr_best_params_.data(), wf_->d_params(),
                                          P * sizeof(T), cudaMemcpyDeviceToDevice, ctx_.stream()));
      if (local_BD > 0) {
        FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_sgdr_best_R_.data(), d_R_.data(),
                                            local_BD * sizeof(T), cudaMemcpyDeviceToDevice,
                                            ctx_.stream()));
      }
      if (multi_gpu_active()) {
        const std::size_t D = sample_coord_dim_;
        worker_pool_->parallel_for([&](int g) {
          if (g == 0) return;
          auto& sh = *shards_[static_cast<std::size_t>(g - 1)];
          sh.ctx->bind_device();
          const std::size_t sh_bd = sh.walker_count * D;
          if (sh.d_sgdr_best_R.size() != sh_bd) {
            sh.d_sgdr_best_R.resize(sh_bd, false, sh.ctx->stream());
          }
          if (sh_bd > 0) {
            FERMINET_CUDA_CHECK(cudaMemcpyAsync(sh.d_sgdr_best_R.data(), sh.d_R.data(),
                                                sh_bd * sizeof(T), cudaMemcpyDeviceToDevice,
                                                sh.ctx->stream()));
          }
        });
        ctx_.bind_device();
      }
      sgdr_best_ema_energy_ = sgdr_cycle_ema_energy_;
      sgdr_has_best_ = true;
    }
  }
  const auto sgdr = ferminet::opt::eval_sgdr_schedule(t_, sgdr_horizon_, rc);
  if (rc.sgdr_best_restore && sgdr.is_cycle_end && sgdr.is_polish_cycle && sgdr_has_best_ &&
      d_sgdr_best_params_.size() == P && P > 0) {
    const bool worsened = !sgdr_cycle_ema_init_ || !std::isfinite(sgdr_cycle_ema_energy_) ||
                          (sgdr_cycle_ema_energy_ > sgdr_best_ema_energy_);
    if (worsened) {
      FERMINET_CUDA_CHECK(cudaMemcpyAsync(wf_->d_params(), d_sgdr_best_params_.data(),
                                          P * sizeof(T), cudaMemcpyDeviceToDevice, ctx_.stream()));
      broadcast_params_to_shards();
      if (d_sgdr_best_R_.size() == local_BD && local_BD > 0) {
        FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_R_.data(), d_sgdr_best_R_.data(),
                                            local_BD * sizeof(T), cudaMemcpyDeviceToDevice,
                                            ctx_.stream()));
      }
      if (multi_gpu_active()) {
        const std::size_t D = sample_coord_dim_;
        worker_pool_->parallel_for([&](int g) {
          if (g == 0) return;
          auto& sh = *shards_[static_cast<std::size_t>(g - 1)];
          sh.ctx->bind_device();
          const std::size_t sh_bd = sh.walker_count * D;
          if (sh.d_sgdr_best_R.size() == sh_bd && sh_bd > 0) {
            FERMINET_CUDA_CHECK(cudaMemcpyAsync(sh.d_R.data(), sh.d_sgdr_best_R.data(),
                                                sh_bd * sizeof(T), cudaMemcpyDeviceToDevice,
                                                sh.ctx->stream()));
          }
        });
        ctx_.bind_device();
      }
      if (ema_initialized_ && d_ema_params_.size() == P) {
        detail::update_ema_params_f64_cuda<T>(ctx_, P, cfg_.optim.ema_decay,
                                              d_sgdr_best_params_.data(), d_ema_params_.data(),
                                              /*init=*/true);
        ema_host_dirty_ = true;
      }
      invalidate_all_sampler_caches(/*clear_momentum_and_prev=*/true);
      reset_optimizer_velocity();
      ++sgdr_restores_count_;
      if (opts_.verbose) {
        std::printf(
            "[sgdr] final polish end (step %lld): restored best basin (EMA E = %+.6f -> best = %+.6f)\n",
            static_cast<long long>(t_), sgdr_cycle_ema_energy_, sgdr_best_ema_energy_);
        std::fflush(stdout);
      }
    }
  }
}

template <typename T>
void GpuTrainer<T>::save_good_snapshot() {
  const std::size_t P = wf_->num_params();
  const std::size_t B = cfg_.batch_size;
  if (P == 0 || B == 0) return;
  const std::size_t local_BD = local_batch_size_ * sample_coord_dim_;
  if (d_last_good_params_.size() != P) d_last_good_params_.resize(P, false, ctx_.stream());
  if (d_last_good_R_.size() != local_BD) {
    d_last_good_R_.resize(local_BD, false, ctx_.stream());
  }
  FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_last_good_params_.data(), wf_->d_params(), P * sizeof(T),
                                      cudaMemcpyDeviceToDevice, ctx_.stream()));
  FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_last_good_R_.data(), d_R_.data(),
                                      local_BD * sizeof(T),
                                      cudaMemcpyDeviceToDevice, ctx_.stream()));
  if (multi_gpu_active()) {
    const std::size_t D = sample_coord_dim_;
    worker_pool_->parallel_for([&](int g) {
      if (g == 0) return;
      auto& sh = *shards_[static_cast<std::size_t>(g - 1)];
      sh.ctx->bind_device();
      const std::size_t sh_bd = sh.walker_count * D;
      if (sh.d_last_good_R.size() != sh_bd) {
        sh.d_last_good_R.resize(sh_bd, false, sh.ctx->stream());
      }
      FERMINET_CUDA_CHECK(cudaMemcpyAsync(sh.d_last_good_R.data(), sh.d_R.data(),
                                          sh_bd * sizeof(T), cudaMemcpyDeviceToDevice,
                                          sh.ctx->stream()));
    });
    ctx_.bind_device();
  }
  if (ema_initialized_ && d_ema_params_.size() == P) {
    if (d_last_good_ema_params_.size() != P) {
      d_last_good_ema_params_.resize(P, false, ctx_.stream());
    }
    FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_last_good_ema_params_.data(), d_ema_params_.data(),
                                        P * sizeof(double), cudaMemcpyDeviceToDevice,
                                        ctx_.stream()));
    has_good_ema_snapshot_ = true;
  } else {
    has_good_ema_snapshot_ = false;
  }
  has_good_snapshot_ = true;
  last_good_step_ = t_;
}

template <typename T>
void GpuTrainer<T>::rollback_to_good_snapshot(const char* reason) {
  if (!has_good_snapshot_) return;
  const std::size_t P = wf_->num_params();
  const std::size_t local_BD = local_batch_size_ * sample_coord_dim_;
  FERMINET_CUDA_CHECK(cudaMemcpyAsync(wf_->d_params(), d_last_good_params_.data(), P * sizeof(T),
                                      cudaMemcpyDeviceToDevice, ctx_.stream()));
  broadcast_params_to_shards();
  FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_R_.data(), d_last_good_R_.data(),
                                      local_BD * sizeof(T),
                                      cudaMemcpyDeviceToDevice, ctx_.stream()));
  if (multi_gpu_active()) {
    const std::size_t D = sample_coord_dim_;
    worker_pool_->parallel_for([&](int g) {
      if (g == 0) return;
      auto& sh = *shards_[static_cast<std::size_t>(g - 1)];
      sh.ctx->bind_device();
      const std::size_t sh_bd = sh.walker_count * D;
      if (sh.d_last_good_R.size() == sh_bd && sh_bd > 0) {
        FERMINET_CUDA_CHECK(cudaMemcpyAsync(sh.d_R.data(), sh.d_last_good_R.data(),
                                            sh_bd * sizeof(T), cudaMemcpyDeviceToDevice,
                                            sh.ctx->stream()));
      }
    });
    ctx_.bind_device();
  }
  if (has_good_ema_snapshot_ && d_last_good_ema_params_.size() == P) {
    if (d_ema_params_.size() != P) d_ema_params_.resize(P, false, ctx_.stream());
    FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_ema_params_.data(), d_last_good_ema_params_.data(),
                                        P * sizeof(double), cudaMemcpyDeviceToDevice,
                                        ctx_.stream()));
    ema_initialized_ = true;
    ema_host_dirty_ = true;
  } else if (ema_initialized_) {
    ema_initialized_ = false;
    ema_host_dirty_ = false;
    ema_params_.clear();
  }
  reset_optimizer_velocity();
  if (ekspring_) ekspring_->flush_history();
  invalidate_all_sampler_caches(/*clear_momentum_and_prev=*/true);
  if (opts_.verbose) {
    std::printf("[gpu_trainer] rollback at step %lld -> snapshot step %lld (%s; velocity reset)\n",
                static_cast<long long>(t_), static_cast<long long>(last_good_step_), reason);
    std::fflush(stdout);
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
  run_pending_restore_warmup();
  if (!init_warmup_done_ && cfg_.optim.init_warmup_steps > 0 &&
      !spinor_wf_ && (kfac_ || kspring_ || ekspring_)) {
    init_warmup_done_ = true;
    const std::int64_t opt_step =
        ekspring_ ? ekspring_->step_count()
                  : (kspring_ ? kspring_->step_count() : kfac_->step_count());
    if (t_ <= 1 && opt_step <= 1) {
      warmup_curvature(cfg_.optim.init_warmup_steps);
    }
  }
  sgdr_begin_step_check();
  StepPhaseContext sctx;
  step_prepare_landscape_and_pt_phase(sctx);
  step_mcmc_and_pt_phase(sctx);
  if (spinor_wf_ && rel_engine_) {
    step_spinor_phase(sctx);
  } else if (step_excited_objectives_phase(sctx)) {
    return sctx.st;
  } else {
    step_standard_energy_clip_and_opt_phase(sctx);
  }
  step_finalize_and_log_phase(sctx);
  return sctx.st;
}

template <typename T>
void GpuTrainer<T>::step_prepare_landscape_and_pt_phase(StepPhaseContext& sctx) {
  sctx.t_step0 = Clock::now();
  sctx.step_idx = static_cast<std::uint64_t>(t_);
  const std::size_t B = cfg_.batch_size;
  sctx.B = B;
  sctx.P = wf_->num_params();
  sctx.D = sample_coord_dim_;

  const auto& lcfg = cfg_.optim.landscape;
  const auto& r2cfg = cfg_.optim.round2;
  sctx.allow_landscape =
      !spinor_wf_ && (cfg_.system.states < 2) && !overlap_eval_ && !anchor_eval_ &&
      !maxmin_eval_ && (opt_type_ != "none");
  sctx.lifecycle_active =
      lifecycle_ctrl_.enabled() && sctx.allow_landscape && (ekspring_ != nullptr);
  sctx.lc_ctrl =
      sctx.lifecycle_active ? lifecycle_ctrl_.current_control() : ferminet::opt::LifecycleStepControl{};

  sctx.alpha_t = 2.0;
  sctx.ess_target_t = 1.0;
  sctx.in_anneal_window = false;
  sctx.tempered_active_this_step = false;
  if (sctx.lifecycle_active) {
    sctx.alpha_t = sctx.lc_ctrl.mcmc_alpha;
    sctx.ess_target_t = sctx.lc_ctrl.temp_ess_target;
    sctx.in_anneal_window = sctx.lc_ctrl.temp_in_ctrl_window;
    sctx.tempered_active_this_step = sctx.lc_ctrl.tempered_active;
    landscape_telemetry_.current_alpha = sctx.alpha_t;
  } else if (sctx.allow_landscape && lcfg.tempered_mcmc) {
    const std::int64_t T_tot = std::max<std::int64_t>(landscape_horizon_, 1);
    const std::int64_t T_anneal = static_cast<std::int64_t>(
        std::floor(lcfg.alpha_anneal_frac * static_cast<double>(T_tot)));
    if (T_anneal > 0 && t_ < T_anneal) {
      sctx.in_anneal_window = true;
      sctx.alpha_t = std::clamp(landscape_telemetry_.current_alpha, lcfg.alpha_min, 2.0);
      const double tau =
          std::clamp(static_cast<double>(t_) / static_cast<double>(T_anneal), 0.0, 1.0);
      constexpr double kPi = 3.14159265358979323846;
      sctx.ess_target_t = lcfg.ess_target_start +
                     (lcfg.ess_target_end - lcfg.ess_target_start) * 0.5 * (1.0 - std::cos(kPi * tau));
      sctx.tempered_active_this_step = (sctx.alpha_t < 2.0 - 1.0e-12);
    } else {
      sctx.alpha_t = 2.0;
      landscape_telemetry_.current_alpha = 2.0;
    }
  }

  // Round-2 #R2 Multi-Rung Parallel Tempering setup (`alpha_ell = 2.0 * gamma_t^ell`, alpha_0 = 2.0):
  sctx.pt_L = (sctx.allow_landscape && r2cfg.pt_active() &&
                    (B % static_cast<std::size_t>(r2cfg.pt_rungs) == 0))
                       ? r2cfg.pt_rungs
                       : 0;
  sctx.pt_in_ctrl_window = false;
  sctx.pt_active_this_step = false;
  sctx.pt_gamma_t = 1.0;
  sctx.h_pt_rung_alphas.clear();
  if (sctx.pt_L >= 2) {
    const std::int64_t T_tot = std::max<std::int64_t>(round2_horizon_, 1);
    const std::int64_t T_anneal = static_cast<std::int64_t>(
        std::floor(r2cfg.pt_anneal_frac * static_cast<double>(T_tot)));
    if (T_anneal > 0 && t_ < T_anneal) {
      sctx.pt_in_ctrl_window = true;
      sctx.pt_gamma_t = std::clamp(pt_gamma_, r2cfg.pt_gamma_min, 0.995);
      sctx.pt_active_this_step = (sctx.pt_gamma_t < 1.0 - 1.0e-12);
    } else if (r2cfg.pt_anneal_frac < 1.0) {
      const double span = std::max<double>(static_cast<double>(T_tot - T_anneal), 1.0);
      const double tau = std::clamp(static_cast<double>(t_ - T_anneal) / span, 0.0, 1.0);
      if (tau < 0.8) {
        constexpr double kPi = 3.14159265358979323846;
        const double g0 = std::clamp(pt_gamma_, r2cfg.pt_gamma_min, 0.995);
        sctx.pt_gamma_t = g0 + (1.0 - g0) * 0.5 * (1.0 - std::cos(kPi * (tau / 0.8)));
        sctx.pt_active_this_step = (sctx.pt_gamma_t < 1.0 - 1.0e-6);
      } else {
        sctx.pt_gamma_t = 1.0;
        sctx.pt_active_this_step = false;
      }
    }
    if (sctx.pt_active_this_step) {
      sctx.h_pt_rung_alphas.resize(static_cast<std::size_t>(sctx.pt_L), 2.0);
      const std::size_t M = B / static_cast<std::size_t>(sctx.pt_L);
      std::vector<double> h_walker_alphas(B, 2.0);
      double gp = 1.0;
      for (int ell = 0; ell < sctx.pt_L; ++ell) {
        sctx.h_pt_rung_alphas[static_cast<std::size_t>(ell)] = 2.0 * gp;
        std::fill(h_walker_alphas.begin() + static_cast<std::ptrdiff_t>(ell * M),
                  h_walker_alphas.begin() + static_cast<std::ptrdiff_t>((ell + 1) * M), 2.0 * gp);
        gp *= sctx.pt_gamma_t;
      }
      if (d_pt_alphas_f64_.size() != B) d_pt_alphas_f64_.resize(B, false, ctx_.stream());
      d_pt_alphas_f64_.upload(h_walker_alphas.data(), B, ctx_.stream());
      ctx_.synchronize();
    }
  }
}

template <typename T>
void GpuTrainer<T>::step_mcmc_and_pt_phase(StepPhaseContext& sctx) {

  // 1. VRAM-resident MCMC sweep (with optional tempered-Born / PT-Tempering & FS-coupled rejuvenation):
  const auto t_m0 = Clock::now();
  sctx.spin_pmove = 0.0;
  vmc::SamplerDiagnostics sdiag{};
  const auto& r2cfg = cfg_.optim.round2;
  const double* d_pt_alpha_ptr = sctx.pt_active_this_step ? d_pt_alphas_f64_.data() : nullptr;
  sctx.pmove = run_mcmc_step(
      sctx.step_idx, /*should_adapt=*/true, sampler_state_.cache_valid, &sctx.spin_pmove,
      sctx.alpha_t, d_pt_alpha_ptr, &sdiag);
  int extra_rejuv = sctx.allow_landscape ? pending_extra_mcmc_steps_ : 0;
  pending_extra_mcmc_steps_ = 0;
  if (sctx.allow_landscape && ((prev_step_was_tempered_ && !sctx.tempered_active_this_step) ||
                          (prev_step_was_pt_ && !sctx.pt_active_this_step))) {
    // Re-equilibrate onto exact Born |Psi|^2 when transitioning out of tempered / PT sampling:
    extra_rejuv = std::max(extra_rejuv, 1);
  }
  prev_step_was_tempered_ = sctx.tempered_active_this_step;
  prev_step_was_pt_ = sctx.pt_active_this_step;
  for (int rx = 0; rx < extra_rejuv; ++rx) {
    run_mcmc_step(sctx.step_idx ^ (0x9E3779B97F4A7C15ULL + static_cast<std::uint64_t>(rx + 1)),
                  /*should_adapt=*/false, /*reuse_cached_psi=*/true, nullptr, sctx.alpha_t,
                  d_pt_alpha_ptr);
  }
  sctx.ess_ratio = sdiag.ess_ratio;
  sctx.smc_resampled = sdiag.smc_resampled;
  sctx.steps_taken = sdiag.steps_taken;
  sctx.smc_weights_active = false;
  if (cfg_.smc.enabled && !spinor_wf_ &&
      (cfg_.system.states < 2) && sampler_state_.has_prev_log_psi &&
      !sctx.smc_resampled && sctx.steps_taken < 0.5 && extra_rejuv == 0 &&
      !sctx.pt_active_this_step && !sctx.tempered_active_this_step) {
    if (d_smc_weights_.size() < sctx.B) d_smc_weights_.resize(sctx.B, false, ctx_.stream());
    if (d_smc_weights_f64_.size() < sctx.B) d_smc_weights_f64_.resize(sctx.B, false, ctx_.stream());
    detail::compute_smc_weights_mean1_cuda<T>(
        ctx_, sctx.B, sampler_state_.d_sign.data(), sampler_state_.d_log_abs.data(),
        sampler_state_.d_log_psi_prev.data(), cfg_.smc.log_weight_clip,
        d_smc_weights_.data(), d_smc_weights_f64_.data());
    sctx.smc_weights_active = true;
  }

  // Zero-extra-`log_psi` replica exchange across adjacent PT rungs (using cached `sampler_state_`):
  if (sctx.pt_active_this_step && sampler_state_.cache_valid) {
    const std::size_t M = sctx.B / static_cast<std::size_t>(sctx.pt_L);
    core::PCG64 pt_rng = core::PCG64::for_walker(opts_.seed ^ 0x50545357ULL, sctx.step_idx, 0);
    const std::size_t shift_k = static_cast<std::size_t>(pt_rng.bounded_u64(M));
    const int parity = (sctx.pt_L == 2) ? 0 : static_cast<int>(sctx.step_idx & 1ULL);
    const detail::PtSwapStats sw = detail::pt_replica_exchange_cuda<T>(
        ctx_, sctx.B, sample_coord_dim_, sctx.pt_L, sctx.h_pt_rung_alphas.data(), parity, shift_k,
        opts_.seed ^ 0x50544558ULL, sctx.step_idx, d_R_.data(), sampler_state_.d_sign.data(),
        sampler_state_.d_log_abs.data(),
        sampler_state_.grad_cache_valid ? sampler_state_.d_grad_r.data() : nullptr,
        sampler_state_.has_prev_log_psi ? sampler_state_.d_log_psi_prev.data() : nullptr,
        sampler_state_.momentum_valid ? sampler_state_.d_momentum.data() : nullptr);
    landscape_telemetry_.pt_gamma = sctx.pt_gamma_t;
    landscape_telemetry_.pt_min_alpha = sctx.h_pt_rung_alphas.back();
    landscape_telemetry_.last_pt_swap_rate = sw.accept_rate;
    landscape_telemetry_.pt_total_swaps_attempted += static_cast<std::int64_t>(sw.attempted);
    landscape_telemetry_.pt_total_swaps_accepted += static_cast<std::int64_t>(sw.accepted);
    if (sctx.pt_in_ctrl_window && sw.attempted > 0) {
      pt_gamma_ = std::clamp(
          pt_gamma_ + r2cfg.pt_ctrl_gain * (r2cfg.pt_target_swap - sw.accept_rate),
          r2cfg.pt_gamma_min, 0.995);
    }
  } else {
    landscape_telemetry_.pt_gamma = 1.0;
    landscape_telemetry_.pt_min_alpha = 2.0;
    landscape_telemetry_.last_pt_swap_rate = 0.0;
  }
  last_pt_active_ = sctx.pt_active_this_step;
  last_pt_rungs_ = sctx.pt_active_this_step ? sctx.pt_L : 0;
  last_pt_rung_alphas_ = sctx.pt_active_this_step ? sctx.h_pt_rung_alphas : std::vector<double>{};
  if (spinor_wf_) ctx_.synchronize();
  sctx.mcmc_ms = ms_since(t_m0);
}

template <typename T>
void GpuTrainer<T>::step_spinor_phase(StepPhaseContext& sctx) {
  const std::size_t B = sctx.B;
  const std::size_t P = sctx.P;
  const std::size_t D = sctx.D;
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
        opts_.seed ^ 0xE1E1ULL, sctx.step_idx, d_E_re_f64_.data(), d_E_im_f64_.data());
  } else {
    rel_engine_->eval_zora_so_energy_batch(
        ctx_, *spinor_wf_, B, d_R_.data(), d_spins_f64_.data(), d_E_re_f64_.data(),
        d_E_im_f64_.data(), cache_g ? d_grad_r_re_f64_.data() : nullptr,
        cache_g ? d_grad_r_im_f64_.data() : nullptr);
    sctx.grad_cached = cache_g;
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
    sctx.st.opt = adam_->step(ctx_, wf_->d_params(), d_grad_.data(), P, clstats.energy_mean_re,
                         clstats.energy_var);
  } else if (opt_type_ == "lamb") {
    spinor_wf_->eval_param_grad_complex_batch(
        ctx_, B, d_R_.data(), d_spins_f64_.data(), d_w_re_f64_.data(), d_w_im_f64_.data(),
        d_grad_.data());
    sctx.st.opt = lamb_->step(ctx_, wf_->d_params(), d_grad_.data(), P, clstats.energy_mean_re,
                         clstats.energy_var);
  } else if (opt_type_ == "kfac") {
    const int cov_every = std::max(1, kfac_->config().cov_update_every);
    const bool need_cov = (kfac_->step_count() % cov_every == 0);
    spinor_wf_->eval_param_grad_complex_batch(
        ctx_, B, d_R_.data(), d_spins_f64_.data(), d_w_re_f64_.data(), d_w_im_f64_.data(),
        d_grad_.data(), {}, {}, need_cov ? &kfac_stats_ : nullptr);
    const auto kfac_inputs =
        need_cov ? make_kfac_inputs<T>(kfac_stats_) : std::vector<opt::GpuKfacBlockInput<T>>{};
    sctx.st.opt = kfac_->step(ctx_, wf_->d_params(), d_grad_.data(), kfac_inputs, B,
                         clstats.energy_mean_re, clstats.energy_var);
  } else if (opt_type_ == "spring") {
    detail::cast_f64_to_t_cuda<T>(ctx_, B, d_E_im_f64_.data(), d_E_im_t_.data());
    spinor_wf_->eval_param_grad_complex_batch(
        ctx_, B, d_R_.data(), d_spins_f64_.data(), nullptr, nullptr, nullptr,
        d_spring_O_.matrix_view(B, P), d_spring_O_im_.matrix_view(B, P));
    sctx.st.opt = spring_->step_complex_inplace(
        ctx_, wf_->d_params(), d_spring_O_.matrix_view(B, P), d_spring_O_im_.matrix_view(B, P),
        d_E_L_.data(), d_E_im_t_.data(), nullptr);
  }
  ctx_.synchronize();
  sctx.st.energy = clstats.energy_mean_re;
  sctx.st.energy_imag = clstats.energy_mean_im;
  sctx.st.variance = clstats.energy_var;
  sctx.st.energy_time_ms = energy_ms;
  sctx.st.update_time_ms = ms_since(t_u0);
}

template <typename T>
bool GpuTrainer<T>::step_excited_objectives_phase(StepPhaseContext& sctx) {
  const std::size_t B = sctx.B;
  const std::size_t P = sctx.P;
  const std::size_t D = sctx.D;
  const std::uint64_t step_idx = sctx.step_idx;
  auto apply_grad_step = [&](double loss_val, double var_val, bool did_kfac_cov,
                             train::TrainStepStats& out_st) {
    if (opt_type_ == "adam") {
      out_st.opt = adam_->step(ctx_, wf_->d_params(), d_grad_.data(), P, loss_val, var_val);
      sampler_state_.invalidate_cache();
    } else if (opt_type_ == "lamb") {
      out_st.opt = lamb_->step(ctx_, wf_->d_params(), d_grad_.data(), P, loss_val, var_val);
      sampler_state_.invalidate_cache();
    } else if (opt_type_ == "kfac") {
      const auto kfac_inputs =
          did_kfac_cov ? make_kfac_inputs<T>(kfac_stats_) : std::vector<opt::GpuKfacBlockInput<T>>{};
      out_st.opt =
          kfac_->step(ctx_, wf_->d_params(), d_grad_.data(), kfac_inputs, B, loss_val, var_val);
      sampler_state_.invalidate_cache();
    }
  };

  const bool want_grad =
      (opt_type_ == "adam" || opt_type_ == "lamb" || opt_type_ == "kfac" || ekspring_ != nullptr);
  const bool need_kfac_cov =
      (kfac_ && (kfac_->step_count() % std::max(1, kfac_->config().cov_update_every) == 0)) ||
      (ekspring_ && !ekspring_->config().centered_marginal_kfac &&
       (ekspring_->config().should_update_cov(ekspring_->step_count()) ||
        !ekspring_->curvature().eigenbases_ready()));

  // Save initial snapshot for `reset_if_nan` / symmetry `rollback_interval` when enabled:
  const bool use_rollback =
      cfg_.optim.reset_if_nan ||
      (active_symm_cfg_.has_value() && cfg_.optim.symmetry.rollback_interval > 0);
  if (use_rollback && !has_good_snapshot_ && P > 0) {
    save_good_snapshot();
  }

  // ---- Special GPU Excited-State Evaluators (`vmc_overlap`, `basis_anchor`/`symmetry`, `maxmin`) ----
  if (overlap_eval_ || anchor_eval_ || maxmin_eval_) {
    const auto t_e0 = Clock::now();
    T* grad_ptr = want_grad ? d_grad_.data() : nullptr;
    DeviceKfacStats<T>* kstats_ptr = need_kfac_cov ? &kfac_stats_ : nullptr;

    if (overlap_eval_) {
      const auto aux = overlap_eval_->evaluate(
          ctx_, *base_wf_, *ham_, B, d_R_.data(), opts_.seed, sctx.step_idx, d_E_L_.data(),
          grad_ptr, kstats_ptr);
      const double energy_ms = ms_since(t_e0);
      const auto t_u0 = Clock::now();
      double tr_e = 0.0;
      for (double es : aux.state_energies) tr_e += es;
      apply_grad_step(aux.loss, 0.0, need_kfac_cov, sctx.st);
      ctx_.synchronize();
      sctx.st.energy = tr_e;
      sctx.st.variance = aux.state_variances.empty() ? 0.0 : aux.state_variances[0];
      sctx.st.state_energies = aux.state_energies;
      sctx.st.penalty = aux.penalty_loss;
      sctx.st.energy_time_ms = energy_ms;
      sctx.st.update_time_ms = ms_since(t_u0);
    } else if (anchor_eval_) {
      T* log_abs_ptr = (d_log_abs_.size() >= B) ? d_log_abs_.data() : nullptr;
      const auto aux = anchor_eval_->evaluate(
          ctx_, *wf_, *ham_, B, d_R_.data(), opts_.seed, sctx.step_idx, d_E_L_.data(),
          grad_ptr, kstats_ptr, log_abs_ptr);
      const double energy_ms = ms_since(t_e0);
      const auto t_u0 = Clock::now();

      bool bad_step = !std::isfinite(aux.energy) || !std::isfinite(aux.loss);
      bool symm_violated = false;
      if (!bad_step && active_symm_cfg_.has_value() && cfg_.optim.symmetry.rollback_interval > 0 &&
          t_ > 0 && (t_ % cfg_.optim.symmetry.rollback_interval == 0)) {
        double max_err = 0.0;
        for (double er : aux.symm_err) max_err = std::max(max_err, er);
        if (max_err > cfg_.optim.symmetry.rollback_threshold) symm_violated = true;
      }

      if ((bad_step && cfg_.optim.reset_if_nan && has_good_snapshot_) ||
          (symm_violated && has_good_snapshot_)) {
        rollback_to_good_snapshot(symm_violated ? "symmetry violation" : "non-finite excited loss");
        sctx.rolled_back = true;
        ctx_.synchronize();
      } else {
        if (use_rollback && !bad_step && P > 0 &&
            (cfg_.optim.symmetry.rollback_interval <= 0 ||
             (t_ % cfg_.optim.symmetry.rollback_interval == 0))) {
          save_good_snapshot();
        }
        if (ekspring_) {
          const auto& ecfg = ekspring_->config();
          const std::size_t r = std::min<std::size_t>(B, std::max<std::size_t>(1, ecfg.subsample_size));
          const std::uint64_t base_seed = opts_.seed + static_cast<std::uint64_t>(step_idx);
          std::size_t r_oos = 0;
          const T* d_sub_R_eval = d_R_.data();

          if (r < B) {
            std::vector<std::size_t> sub_idx(r);
            if (ecfg.subsample_mode == ferminet::opt::SubsampleMode::JitteredStratified) {
              core::PCG64 sub_rng = core::PCG64::for_walker(
                  base_seed, static_cast<std::uint64_t>(ekspring_->step_count()), 0xE459ULL);
              for (std::size_t i = 0; i < r; ++i) {
                const std::size_t s0 = (i * B) / r;
                const std::size_t s1 = std::max(s0 + 1, ((i + 1) * B) / r);
                sub_idx[i] = s0 + static_cast<std::size_t>(sub_rng.bounded_u64(s1 - s0));
              }
            } else {
              const std::size_t offset = (static_cast<std::size_t>(ekspring_->step_count()) * r) % B;
              for (std::size_t i = 0; i < r; ++i) sub_idx[i] = (offset + i) % B;
            }

            std::vector<std::size_t> oos_idx;
            if ((ecfg.use_oos_trust_region || ecfg.geodesic_oos_guard) && B > r) {
              const std::size_t oos_target =
                  (ecfg.oos_subsample_size > 0) ? ecfg.oos_subsample_size : r;
              r_oos = std::min(oos_target, B - r);
              oos_idx.reserve(r_oos);
              if (ecfg.subsample_mode == ferminet::opt::SubsampleMode::JitteredStratified &&
                  r_oos == r && B >= 2 * r) {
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
              } else if (ecfg.subsample_mode == ferminet::opt::SubsampleMode::Contiguous &&
                         B >= r + r_oos) {
                const std::size_t offset =
                    ((static_cast<std::size_t>(ekspring_->step_count()) * r) + r) % B;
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
                    oos_idx.push_back(
                        comp[s0 + static_cast<std::size_t>(oos_rng.bounded_u64(s1 - s0))]);
                  }
                }
              }
            }

            const std::size_t idx_need = r + r_oos;
            if (h_idx_pinned_.size() < idx_need) h_idx_pinned_.resize(idx_need);
            std::size_t* h_stage = h_idx_pinned_.data();
            std::copy(sub_idx.begin(), sub_idx.end(), h_stage);
            if (r_oos > 0) std::copy(oos_idx.begin(), oos_idx.end(), h_stage + r);

            d_sub_idx_.upload(h_stage, r, ctx_.stream());
            detail::gather_walker_rows_cuda<T>(ctx_, r, D, d_R_.data(), d_sub_idx_.data(),
                                               d_sub_R_.data());
            d_sub_R_eval = d_sub_R_.data();

            if (r_oos > 0) {
              if (d_oos_idx_.size() < r_oos) d_oos_idx_.resize(r_oos, false, ctx_.stream());
              if (d_oos_R_.size() < r_oos * D) d_oos_R_.resize(r_oos * D, false, ctx_.stream());
              d_oos_idx_.upload(h_stage + r, r_oos, ctx_.stream());
              detail::gather_walker_rows_cuda<T>(ctx_, r_oos, D, d_R_.data(), d_oos_idx_.data(),
                                                 d_oos_R_.data());
            }
          }

          // Pure live-walker score matrix `d_sub_O_` [r, P] (unpolluted by anchor cache or symmetry ops):
          wf_->eval_param_grad_batch(ctx_, r, d_sub_R_eval, nullptr, nullptr, d_sub_O_.data());

          const auto kfac_inputs = need_kfac_cov ? make_kfac_inputs<T>(kfac_stats_)
                                                 : std::vector<opt::GpuKfacBlockInput<T>>{};
          GpuWavefunction<T>* wf_mut = wf_.get();
          auto make_multi_log_psi_fn =
              [wf_mut, P](const T* d_R_eval, std::size_t n_eval) -> opt::GpuLogPsiMultiParamsFn<T> {
            return [wf_mut, d_R_eval, n_eval, P](CudaContext& c, std::size_t num_pts,
                                                 const T* const* d_params_list,
                                                 T* const* d_log_abs_list) {
              if (num_pts == 0) return;
              DeviceArenaScope scope(c.arena());
              T* d_sign_tmp = c.arena().alloc<T>(n_eval);
              T* d_wf_p = wf_mut->d_params();
              bool any_diff = false;
              for (std::size_t k = 0; k < num_pts; ++k) {
                if (d_params_list[k] != d_wf_p) {
                  any_diff = true;
                  break;
                }
              }
              T* d_saved = nullptr;
              if (any_diff) {
                d_saved = c.arena().alloc<T>(P);
                FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_saved, d_wf_p, P * sizeof(T),
                                                    cudaMemcpyDeviceToDevice, c.stream()));
              }
              struct RestoreGuard {
                T* dst = nullptr;
                const T* src = nullptr;
                std::size_t bytes = 0;
                cudaStream_t stream = nullptr;
                bool active = false;
                ~RestoreGuard() noexcept {
                  if (active && dst != nullptr && src != nullptr && bytes > 0) {
                    (void)cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToDevice, stream);
                  }
                }
              } guard{d_wf_p, d_saved, P * sizeof(T), c.stream(), any_diff};
              for (std::size_t k = 0; k < num_pts; ++k) {
                if (d_params_list[k] != d_wf_p) {
                  FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_wf_p, d_params_list[k], P * sizeof(T),
                                                      cudaMemcpyDeviceToDevice, c.stream()));
                } else if (any_diff && k > 0) {
                  FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_wf_p, d_saved, P * sizeof(T),
                                                      cudaMemcpyDeviceToDevice, c.stream()));
                }
                wf_mut->eval_log_psi_batch(c, n_eval, d_R_eval, d_sign_tmp, d_log_abs_list[k]);
              }
              if (any_diff) {
                guard.active = false;
                FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_wf_p, d_saved, P * sizeof(T),
                                                    cudaMemcpyDeviceToDevice, c.stream()));
              }
            };
          };

          DeviceArenaScope hooks_scope(ctx_.arena());
          opt::EkSpringStepHooks<T> hooks{};
          const bool has_log_abs = (log_abs_ptr != nullptr);
          if (r_oos > 0) {
            hooks.oos_multi_fn = make_multi_log_psi_fn(d_oos_R_.data(), r_oos);
            if (has_log_abs && (ecfg.use_oos_trust_region || ecfg.geodesic_oos_guard ||
                                ecfg.adaptive_fs_tr)) {
              T* d_lp_oos0 = ctx_.arena().alloc<T>(r_oos);
              detail::gather_walker_rows_cuda<T>(ctx_, r_oos, 1, log_abs_ptr, d_oos_idx_.data(),
                                                 d_lp_oos0);
              hooks.d_log_abs_oos0 = d_lp_oos0;
            }
          }
          const std::int64_t min_geo_step =
              ecfg.geodesic_self_curvature ? std::max<std::int64_t>(ecfg.geodesic_warmup_steps, 0)
                                           : std::max<std::int64_t>(ecfg.geodesic_warmup_steps, 1);
          const bool geo_active = ecfg.use_geodesic && (ekspring_->step_count() >= min_geo_step);
          if (geo_active || ecfg.adaptive_fs_tr) {
            hooks.sub_multi_fn = make_multi_log_psi_fn(d_sub_R_eval, r);
            if (has_log_abs) {
              if (r >= B) {
                hooks.d_log_abs_sub0 = log_abs_ptr;
              } else {
                T* d_lp_sub0 = ctx_.arena().alloc<T>(r);
                detail::gather_walker_rows_cuda<T>(ctx_, r, 1, log_abs_ptr, d_sub_idx_.data(),
                                                   d_lp_sub0);
                hooks.d_log_abs_sub0 = d_lp_sub0;
              }
            }
          }
          if (geo_active && ecfg.geodesic_full_batch_vjp && B > 0) {
            const std::size_t b_geo =
                (ecfg.geodesic_vjp_batch_size > 0)
                    ? std::min<std::size_t>(B, ecfg.geodesic_vjp_batch_size)
                    : B;
            hooks.geo_vjp_walkers = b_geo;
            hooks.d_log_abs_geo0 = has_log_abs ? log_abs_ptr : nullptr;
            hooks.geo_vjp_multi_fn = make_multi_log_psi_fn(d_R_.data(), b_geo);
            const T* d_R_ptr = d_R_.data();
            hooks.geo_vjp_grad_fn = [wf_mut, d_R_ptr, b_geo](CudaContext& c, const T* d_w,
                                                             T* d_g_out) {
              wf_mut->eval_param_grad_batch(c, b_geo, d_R_ptr, d_w, d_g_out);
            };
          }

          auto scores = d_sub_O_.matrix_view(r, P);
          const auto reuse_env = []() -> int {
            const char* v = std::getenv("FERMINET_EKSPRING_REUSE_SCORES");
            if (!v || !*v) return -1;
            return std::atoi(v);
          }();
          bool want_reuse_scores = (reuse_env > 0);
          if (reuse_env < 0) {
            const std::size_t score_bytes = r * P * sizeof(T);
            const std::size_t avail_vram =
                ctx_.free_and_total_vram().first + ctx_.arena().reusable_bytes();
            want_reuse_scores = (score_bytes > 0) && (avail_vram < 3ULL * score_bytes);
          }
          if (want_reuse_scores) hooks.reusable_subsample_scores = scores;

          if (opt_type_ == "adam_ekspring") {
            sctx.st.opt = ekspring_->step_progressive_adam(
                ctx_, wf_->d_params(), d_grad_.data(), scores, kfac_inputs, B, aux.loss,
                aux.variance, cfg_.optim.adam_ekspring, /*skip_eigen_refresh=*/false, r_oos,
                opt::GpuLogPsiAtParamsFn<T>{}, hooks);
          } else {
            sctx.st.opt = ekspring_->step_from_subsample(
                ctx_, wf_->d_params(), d_grad_.data(), scores, kfac_inputs, B, aux.loss,
                aux.variance, /*skip_eigen_refresh=*/false, /*d_O_oos_r_x_p=*/{}, r_oos,
                opt::GpuLogPsiAtParamsFn<T>{}, opt::GpuLogPsiAtParamsFn<T>{}, hooks);
          }
          sampler_state_.invalidate_cache();

          const bool opt_nan = sctx.st.opt.nan_rolled_back || !std::isfinite(sctx.st.opt.step_norm);
          if (opt_nan && cfg_.optim.reset_if_nan && has_good_snapshot_) {
            rollback_to_good_snapshot("non-finite optimizer update");
            sctx.rolled_back = true;
          }
        } else {
          apply_grad_step(aux.loss, aux.variance, need_kfac_cov, sctx.st);
        }
        ctx_.synchronize();
      }
      sctx.st.energy = aux.energy;
      sctx.st.variance = aux.variance;
      sctx.st.penalty = aux.penalty_loss + aux.symm_loss;
      sctx.st.s2 = aux.s2;
      sctx.st.energy_time_ms = energy_ms;
      sctx.st.update_time_ms = ms_since(t_u0);
    } else {
      const auto aux = maxmin_eval_->evaluate(
          ctx_, *wf_, *ham_, B, d_R_.data(), maxmin_opt_->current_u(), opts_.seed, sctx.step_idx,
          d_E_L_.data(), grad_ptr, kstats_ptr);
      const double energy_ms = ms_since(t_e0);
      const auto t_u0 = Clock::now();
      maxmin_opt_->observe_and_maybe_step(static_cast<int>(t_), aux);
      apply_grad_step(aux.loss, aux.variance, need_kfac_cov, sctx.st);
      ctx_.synchronize();
      sctx.st.energy = aux.energy;
      sctx.st.variance = aux.variance;
      sctx.st.penalty = aux.penalty_loss;
      sctx.st.energy_time_ms = energy_ms;
      sctx.st.update_time_ms = ms_since(t_u0);
    }

    sctx.st.step = t_;
    sctx.st.pmove = sctx.pmove;
    sctx.st.mcmc_width = mcmc_width();
    sctx.st.mcmc_time_ms = sctx.mcmc_ms;
    sctx.st.finite = std::isfinite(sctx.st.energy) && std::isfinite(sctx.st.variance);
    if (sctx.st.finite) ew_.update(sctx.st.energy);
    sctx.st.ewmean = ew_.mean;
    sctx.st.ewvar = ew_.variance;
    const std::int64_t ema_start_step =
        (cfg_.optim.ema_start_step >= 0) ? cfg_.optim.ema_start_step : (cfg_.optim.iterations / 2);
    if (sctx.st.finite && !sctx.rolled_back && cfg_.optim.ema_decay > 0.0 &&
        t_ >= ema_start_step && P > 0) {
      const bool init_ema = (!ema_initialized_ || d_ema_params_.size() != P);
      if (init_ema) d_ema_params_.resize(P, false, ctx_.stream());
      detail::update_ema_params_f64_cuda<T>(ctx_, P, cfg_.optim.ema_decay, wf_->d_params(),
                                            d_ema_params_.data(), init_ema);
      ema_initialized_ = true;
      ema_host_dirty_ = true;
      sctx.st.ema_energy = sctx.st.ewmean;
    }
    sctx.st.step_time_ms = ms_since(sctx.t_step0);
    log_step(sctx.st);
    ++t_;
    if (ckpt_ && ckpt_->should_save(t_ - 1, cfg_.optim.iterations)) {
      ckpt_->save(make_checkpoint_payload());
    }
    return true;
  }

  return false;
}

template <typename T>
void GpuTrainer<T>::step_standard_energy_clip_and_opt_phase(StepPhaseContext& sctx) {
  const std::size_t B = sctx.B;
  const std::size_t P = sctx.P;
  const std::size_t D = sctx.D;
  const auto& lcfg = cfg_.optim.landscape;
  const auto& r2cfg = cfg_.optim.round2;

  // 2B. Adiabatic Electronic Homotopy Continuation (`Homotopy-VMC`: s_t / sqrt(r_ij^2 + eps_t^2)):
  if (sctx.lifecycle_active) {
    set_all_vee_homotopy(sctx.lc_ctrl.vee_scale, sctx.lc_ctrl.vee_soft_eps);
    landscape_telemetry_.last_vee_scale = sctx.lc_ctrl.vee_scale;
    landscape_telemetry_.last_vee_soft_eps = sctx.lc_ctrl.vee_soft_eps;
  } else if (sctx.allow_landscape && lcfg.homotopy) {
    const std::int64_t T_tot = std::max<std::int64_t>(landscape_horizon_, 1);
    const double T_hom = lcfg.homotopy_frac * static_cast<double>(T_tot);
    double s_t = 1.0;
    double eps_t = 0.0;
    if (T_hom > 0.0 && static_cast<double>(t_) < T_hom) {
      const double tau = std::clamp(static_cast<double>(t_) / T_hom, 0.0, 1.0);
      constexpr double kPi = 3.14159265358979323846;
      s_t = lcfg.vee_scale_init + (1.0 - lcfg.vee_scale_init) * 0.5 * (1.0 - std::cos(kPi * tau));
      eps_t = lcfg.vee_soft_eps_init * 0.5 * (1.0 + std::cos(kPi * tau));
    }
    set_all_vee_homotopy(s_t, eps_t);
    landscape_telemetry_.last_vee_scale = s_t;
    landscape_telemetry_.last_vee_soft_eps = eps_t;
  } else if (lcfg.homotopy) {
    set_all_vee_homotopy(1.0, 0.0);
    landscape_telemetry_.last_vee_scale = 1.0;
    landscape_telemetry_.last_vee_soft_eps = 0.0;
  }
  // Round-2 #R3: re-anchor two-way dual-EMA damping baseline `v_0` on homotopy completion:
  if (!sctx.lifecycle_active) {
    const bool deformed_now = homotopy_deformed_at_step(t_);
    if (prev_step_was_homotopy_deformed_ && !deformed_now) {
      if (spring_) spring_->reanchor_two_way_damping();
      if (ekspring_) ekspring_->reanchor_two_way_damping();
    }
    prev_step_was_homotopy_deformed_ = deformed_now;
  }

  // 2B+3B. VRAM-resident Local Energy + Optional Tempered-Born / Off-Policy Multi-Step Inner Loop:
  const bool single_state = (cfg_.system.states < 2);
  const int K_inner = (sctx.allow_landscape && single_state) ? std::max(1, lcfg.off_policy_steps) : 1;
  const bool need_psi_cache =
      single_state && ((symm_penalty_ != nullptr) || (cfg_.optim.spin_energy != 0.0) ||
                       (core_hole_eval_ != nullptr) || (symm_obs_ != nullptr) ||
                       (s2_eval_ != nullptr));
  const bool need_ekspring_log_abs =
      single_state && (ekspring_ != nullptr) &&
      (ekspring_->config().adaptive_fs_tr ||
       (ekspring_->config().use_geodesic &&
        (ekspring_->config().geodesic_self_curvature ||
         ekspring_->config().geodesic_compare_tangent ||
         ekspring_->config().geodesic_full_batch_vjp ||
         ekspring_->config().geodesic_guard.min_ess > 0.0 ||
         ekspring_->config().geodesic_guard.max_defect > 0.0)));
  const bool need_landscape_log_abs =
      single_state && (sctx.tempered_active_this_step || sctx.pt_active_this_step || K_inner > 1 ||
                       (cfg_.optim.ema_decay > 0.0 && lcfg.ema_eval_every > 0));
  if ((need_ekspring_log_abs || need_landscape_log_abs || second_order_ != nullptr) &&
      d_log_abs_.size() < B) {
    d_log_abs_.resize(B, false, ctx_.stream());
  }
  const bool cache_g = single_state && cfg_.observables.zora_scaled && cpu_ham_->zora().active();
  if (cache_g) d_grad_r_scalar_.resize(B * D, false, ctx_.stream());

  const bool need_grad_w = (opt_type_ == "adam" || opt_type_ == "lamb" || opt_type_ == "kfac" ||
                            opt_type_ == "kspring" || opt_type_ == "ekspring" ||
                            opt_type_ == "res" ||
                            opt_type_ == "proximal_ekspring" || opt_type_ == "adam_ekspring" ||
                            opt_type_ == "lifecycle_ekspring");
  const bool need_spring_eps = (opt_type_ == "spring" && !spring_use_sharded_);
  const bool use_ek_ps_clip_e =
      (sctx.lifecycle_active ? sctx.lc_ctrl.use_ps_clip : cfg_.optim.robust.ps_clip) &&
      (opt_type_ == "ekspring" || opt_type_ == "res" || opt_type_ == "proximal_ekspring" ||
       opt_type_ == "lifecycle_ekspring");
  const double ek_ps_clip_c_e =
      sctx.lifecycle_active ? sctx.lc_ctrl.ps_clip_c_e : cfg_.optim.robust.ps_clip_c_e;
  bool tempered_is_finite_this_step = true;

  std::vector<double> ms_state_energies;
  double symm_pen_mean = 0.0;
  double s2_mean = 0.0;
  bool s2_computed = false;
  ham::CoreHoleBatchSummary ch_summary{};
  bool ch_computed = false;
  net::SymmetryStatsReport symm_rep{};

  GpuLossStats m0_lstats{};
  GpuLossStats m0_bare_stats{};
  double total_energy_ms = 0.0;
  double total_update_ms = 0.0;
  double prev_energy_is = 0.0;
  double base_ess_norm = 1.0;
  double op_last_ess_rel = 1.0;
  double prev_op_ess_rel = 1.0;
  double max_step_fs = 0.0;
  double prev_max_step_fs = 0.0;
  double min_rnc_ess = 1.0;
  double prev_min_rnc_ess = 1.0;
  ferminet::opt::OptimizerStepStats last_good_opt{};
  ferminet::opt::OptimizerStepStats prev_good_opt{};
  int executed_inner_steps = 0;

  if (!sctx.tempered_active_this_step && !sctx.pt_active_this_step) {
    landscape_telemetry_.last_is_ess_norm = 1.0;
    landscape_telemetry_.last_is_kl = 0.0;
  }

  if (cfg_.optim.clip_local_energy_late > 0.0 && cfg_.optim.clip_local_energy > 0.0) {
    const double eff_clip = ferminet::opt::eval_scheduled_clip(
        cfg_.optim.clip_local_energy, cfg_.optim.clip_local_energy_late,
        cfg_.optim.clip_ramp_start, t_);
    if (std::abs(eff_clip - clipper_->config().clip_local_energy) > 1.0e-12) {
      GpuLossClipConfig clip_cfg = clipper_->config();
      clip_cfg.clip_local_energy = eff_clip;
      clipper_ = std::make_unique<GpuLossClipper<T>>(clip_cfg);
    }
  }

  for (int inner_m = 0; inner_m < K_inner; ++inner_m) {
    const auto t_e0 = Clock::now();
    if (!single_state) {
      const auto ms = eval_multistate_local_energy_cuda<T>(
          ctx_, *base_wf_, *ham_, B, d_R_.data(), opts_.seed ^ 0xE1E1ULL, sctx.step_idx, d_E_L_.data());
      ms_state_energies = ms.state_energies;
    } else if (multi_gpu_active()) {
      const bool want_la =
          need_psi_cache || need_ekspring_log_abs || need_landscape_log_abs || (second_order_ != nullptr);
      eval_local_energy_parallel(opts_.seed ^ 0xE1E1ULL, sctx.step_idx, d_E_L_.data(),
                                 want_la ? d_log_abs_.data() : nullptr,
                                 need_psi_cache ? d_sign_.data() : nullptr);
    } else {
      ham_->eval_batch(
          ctx_, B, d_R_.data(), jet_fn_, log_psi_fn_, opts_.seed ^ 0xE1E1ULL, sctx.step_idx,
          d_E_L_.data(), need_psi_cache ? d_sign_.data() : nullptr,
          (need_psi_cache || need_ekspring_log_abs || need_landscape_log_abs ||
           second_order_ != nullptr)
              ? d_log_abs_.data()
              : nullptr,
          (cache_g && inner_m == 0) ? d_grad_r_scalar_.data() : nullptr, nullptr, se_fn_);
      if (inner_m == 0) sctx.grad_cached = cache_g;
    }

    const T* d_opt_energy = d_E_L_.data();
    if (multi_gpu_active()) {
      if (single_state && (symm_penalty_ != nullptr || symm_obs_ != nullptr)) {
        const int G = num_devices();
        const bool do_pen = (symm_penalty_ != nullptr);
        const bool do_obs = (inner_m == 0 && symm_obs_ != nullptr);
        std::vector<double> shard_pen_means(static_cast<std::size_t>(G), 0.0);
        std::vector<net::SymmetryStatsReport> shard_obs_reps(
            do_obs ? static_cast<std::size_t>(G) : 0);
        worker_pool_->parallel_for([&](int g) {
          const std::size_t gu = static_cast<std::size_t>(g);
          auto& cg = rank_ctx(g);
          cg.bind_device();
          const std::size_t bg = walker_partition_.counts[gu];
          const T* d_R_g = rank_d_R(g);
          const T* d_s_g = (g == 0) ? d_sign_.data() : shards_[gu - 1]->d_sign.data();
          const T* d_la_g = (g == 0) ? d_log_abs_.data() : shards_[gu - 1]->d_log_abs.data();
          auto& cache_g = (g == 0) ? symm_cache_ : shards_[gu - 1]->symm_cache;
          cache_g.begin_step(d_R_g, bg);
          if (do_pen) {
            const T* d_e_g = (g == 0) ? d_E_L_.data() : shards_[gu - 1]->d_E_L.data();
            T* d_eff_g = (g == 0) ? d_E_eff_.data() : shards_[gu - 1]->d_E_eff.data();
            FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_eff_g, d_e_g, bg * sizeof(T),
                                                cudaMemcpyDeviceToDevice, cg.stream()));
            auto* sp_g = (g == 0) ? symm_penalty_.get() : shards_[gu - 1]->symm_penalty.get();
            shard_pen_means[gu] = sp_g->eval_batch(
                cg, rank_wf(g), bg, d_R_g, d_s_g, d_la_g,
                derive_rank_seed(opts_.seed ^ 0x5757ULL, g), sctx.step_idx,
                nullptr, d_eff_g, &cache_g);
          }
          if (do_obs) {
            auto* so_g = (g == 0) ? symm_obs_.get() : shards_[gu - 1]->symm_obs.get();
            shard_obs_reps[gu] = so_g->eval_batch(
                cg, rank_wf(g), bg, d_R_g, d_s_g, d_la_g, 0.01, 0.01, &cache_g);
          }
        });
        ctx_.bind_device();
        if (do_pen) {
          double pen_mean = 0.0;
          for (int g = 0; g < G; ++g) {
            pen_mean += walker_weights_[static_cast<std::size_t>(g)] *
                        shard_pen_means[static_cast<std::size_t>(g)];
          }
          if (inner_m == 0) symm_pen_mean = pen_mean;
          std::vector<const T*> eff_srcs(static_cast<std::size_t>(G));
          eff_srcs[0] = d_E_eff_.data();
          for (int g = 1; g < G; ++g) {
            eff_srcs[static_cast<std::size_t>(g)] =
                shards_[static_cast<std::size_t>(g - 1)]->d_E_eff.data();
          }
          comm_->gather_rows_to_leader(shard_ctxs_, eff_srcs, walker_partition_.counts, 1,
                                       d_E_eff_.data());
          d_opt_energy = d_E_eff_.data();
        }
        if (do_obs) {
          symm_rep = GpuSymmetryObservable<T>::merge_shard_reports(
              shard_obs_reps, walker_partition_.counts);
        }
      }
    } else {
      if (single_state && (symm_penalty_ != nullptr || symm_obs_ != nullptr)) {
        symm_cache_.begin_step(d_R_.data(), B);
      }
      if (single_state && has_local_penalties()) {
        FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_E_eff_.data(), d_E_L_.data(), B * sizeof(T),
                                            cudaMemcpyDeviceToDevice, ctx_.stream()));
        if (symm_penalty_) {
          const double sp = symm_penalty_->eval_batch(
              ctx_, *wf_, B, d_R_.data(), d_sign_.data(), d_log_abs_.data(),
              opts_.seed ^ 0x5757ULL, sctx.step_idx, nullptr, d_E_eff_.data(), &symm_cache_);
          if (inner_m == 0) symm_pen_mean = sp;
        }
        if (cfg_.optim.spin_energy != 0.0) {
          const double s2v = s2_eval_->eval_batch(
              ctx_, *wf_, B, d_R_.data(), d_sign_.data(), d_log_abs_.data(), nullptr,
              cfg_.optim.spin_energy, d_E_eff_.data());
          if (inner_m == 0) {
            s2_mean = s2v;
            s2_computed = true;
          }
        }
        if (core_hole_eval_) {
          const double lam_t = core_hole_schedule_.value(t_);
          core_hole_eval_->eval_batch(
              ctx_, B, d_R_.data(), d_sign_.data(), d_log_abs_.data(), log_psi_fn_,
              opts_.seed ^ 0x0C0EULL, sctx.step_idx, lam_t,
              d_ch_n_f64_.data(), nullptr, d_ch_excl_f64_.data(), d_E_eff_.data(),
              nullptr, se_fn_);
          if (inner_m == 0) {
            ch_summary = GpuCoreHoleProjector<T>::summarize_batch_device(
                ctx_, B, d_E_L_.data(), d_ch_n_f64_.data(), d_ch_excl_f64_.data(), lam_t);
            ch_computed = true;
          }
        }
        d_opt_energy = d_E_eff_.data();
      }

      // Reuse `(d_sign_, d_log_abs_)` on pre-update `theta_t` (`inner_m == 0`) for `<S^2>` & symmetry:
      if (inner_m == 0) {
        if (cfg_.observables.s2 && !s2_computed && s2_eval_) {
          s2_mean = s2_eval_->eval_batch(ctx_, *wf_, B, d_R_.data(), d_sign_.data(), d_log_abs_.data());
          s2_computed = true;
        }
        if (symm_obs_) {
          symm_rep = symm_obs_->eval_batch(ctx_, *wf_, B, d_R_.data(), d_sign_.data(),
                                           d_log_abs_.data(), 0.01, 0.01, &symm_cache_);
        }
      }
    }

    // Exact Born / Off-Policy Importance Weighting & Early-Stop Rollback Gate:
    bool use_is_weights = false;
    if (inner_m == 0) {
      if (K_inner > 1) {
        if (d_op_log_abs0_.size() < B) d_op_log_abs0_.resize(B, false, ctx_.stream());
        FERMINET_CUDA_CHECK(cudaMemcpyAsync(
            d_op_log_abs0_.data(), d_log_abs_.data(), B * sizeof(T),
            cudaMemcpyDeviceToDevice, ctx_.stream()));
      }
      if (need_landscape_log_abs) {
        sctx.ema_sampling_log_abs = (K_inner > 1) ? d_op_log_abs0_.data() : d_log_abs_.data();
      }
      if (sctx.pt_active_this_step) {
        if (d_is_weights_.size() < B) d_is_weights_.resize(B, false, ctx_.stream());
        if (d_is_weights_f64_.size() < B) d_is_weights_f64_.resize(B, false, ctx_.stream());
        const detail::ImportanceWeightStats is_stats =
            detail::compute_pt_stratified_weights_cuda<T>(
                ctx_, B, sctx.pt_L, sctx.h_pt_rung_alphas.data(), d_log_abs_.data(), d_opt_energy,
                r2cfg.pt_logw_clip, d_is_weights_.data(), d_is_weights_f64_.data());
        use_is_weights = true;
        base_ess_norm = is_stats.ess_norm;
        prev_energy_is = is_stats.energy_is;
        landscape_telemetry_.last_is_ess_norm = is_stats.ess_norm;
        landscape_telemetry_.last_is_kl = is_stats.kl_div;
        if (K_inner > 1) {
          if (d_is_base_weights_f64_.size() < B) {
            d_is_base_weights_f64_.resize(B, false, ctx_.stream());
          }
          FERMINET_CUDA_CHECK(cudaMemcpyAsync(
              d_is_base_weights_f64_.data(), d_is_weights_f64_.data(), B * sizeof(double),
              cudaMemcpyDeviceToDevice, ctx_.stream()));
        }
      } else if (sctx.tempered_active_this_step) {
        if (d_is_weights_.size() < B) d_is_weights_.resize(B, false, ctx_.stream());
        if (d_is_weights_f64_.size() < B) d_is_weights_f64_.resize(B, false, ctx_.stream());
        const double eff_logw_clip = sctx.lifecycle_active ? sctx.lc_ctrl.temp_logw_clip : lcfg.logw_clip;
        const detail::ImportanceWeightStats is_stats =
            detail::compute_tempered_born_weights_cuda<T>(
                ctx_, B, d_log_abs_.data(), d_opt_energy, 2.0 - sctx.alpha_t, eff_logw_clip,
                d_is_weights_.data(), d_is_weights_f64_.data());
        use_is_weights = true;
        base_ess_norm = is_stats.ess_norm;
        prev_energy_is = is_stats.energy_is;
        landscape_telemetry_.last_is_ess_norm = is_stats.ess_norm;
        landscape_telemetry_.last_is_kl = is_stats.kl_div;
        tempered_is_finite_this_step = is_stats.finite;
        if (!sctx.lifecycle_active && is_stats.finite) {
          landscape_telemetry_.current_alpha = std::clamp(
              sctx.alpha_t + lcfg.alpha_ctrl_gain * (sctx.ess_target_t - is_stats.ess_norm),
              lcfg.alpha_min, 2.0);
        }
        if (K_inner > 1) {
          if (d_is_base_weights_f64_.size() < B) {
            d_is_base_weights_f64_.resize(B, false, ctx_.stream());
          }
          FERMINET_CUDA_CHECK(cudaMemcpyAsync(
              d_is_base_weights_f64_.data(), d_is_weights_f64_.data(), B * sizeof(double),
              cudaMemcpyDeviceToDevice, ctx_.stream()));
        }
      } else if (!sctx.lifecycle_active && sctx.in_anneal_window) {
        // Skip IS weights at exact alpha=2.0 (ESS_norm == 1.0), but keep the ESS controller
        // active so sctx.alpha_t does not latch permanently at 2.0 during t_ < T_anneal:
        landscape_telemetry_.current_alpha = std::clamp(
            2.0 + lcfg.alpha_ctrl_gain * (sctx.ess_target_t - 1.0), lcfg.alpha_min, 2.0);
      }
    } else {
      if (d_is_weights_.size() < B) d_is_weights_.resize(B, false, ctx_.stream());
      if (d_is_weights_f64_.size() < B) d_is_weights_f64_.resize(B, false, ctx_.stream());
      const detail::ImportanceWeightStats op_stats =
          sctx.pt_active_this_step
              ? detail::compute_pt_stratified_weights_cuda<T>(
                    ctx_, B, sctx.pt_L, sctx.h_pt_rung_alphas.data(), d_log_abs_.data(), d_opt_energy,
                    r2cfg.pt_logw_clip, d_is_weights_.data(), d_is_weights_f64_.data(),
                    d_op_log_abs0_.data(), lcfg.off_policy_logr_clip,
                    d_is_base_weights_f64_.data(), base_ess_norm)
              : detail::compute_off_policy_weights_cuda<T>(
                    ctx_, B, d_log_abs_.data(), d_op_log_abs0_.data(), d_opt_energy, sctx.alpha_t,
                    lcfg.off_policy_logr_clip, lcfg.logw_clip,
                    sctx.tempered_active_this_step ? d_is_base_weights_f64_.data() : nullptr,
                    base_ess_norm, d_is_weights_.data(), d_is_weights_f64_.data());
      total_energy_ms += ms_since(t_e0);

      const bool non_finite = !op_stats.finite;
      const bool energy_degraded =
          !non_finite && std::isfinite(prev_energy_is) &&
          (op_stats.energy_is > prev_energy_is + lcfg.off_policy_se_mult * op_stats.energy_se);
      const double abs_ess_floor = std::min(0.15, lcfg.off_policy_ess_min);
      const bool ess_dropped =
          (op_stats.ess_rel < lcfg.off_policy_ess_min) || (op_stats.ess_norm < abs_ess_floor);
      const bool kl_exceeded = (op_stats.kl_rel > lcfg.off_policy_kl_max);

      prev_op_ess_rel = op_last_ess_rel;
      op_last_ess_rel = op_stats.ess_rel;
      if (non_finite || energy_degraded || ess_dropped || kl_exceeded) {
        ++landscape_telemetry_.total_off_policy_early_stops;
        if ((non_finite || energy_degraded) && P > 0 && d_op_prev_params_.size() == P) {
          FERMINET_CUDA_CHECK(cudaMemcpyAsync(
              wf_->d_params(), d_op_prev_params_.data(), P * sizeof(T),
              cudaMemcpyDeviceToDevice, ctx_.stream()));
          sampler_state_.invalidate_cache();
          reset_optimizer_velocity();
          if (executed_inner_steps > 0) --executed_inner_steps;
          max_step_fs = prev_max_step_fs;
          min_rnc_ess = prev_min_rnc_ess;
          op_last_ess_rel = prev_op_ess_rel;
          sctx.st.opt = prev_good_opt;
          ++landscape_telemetry_.total_off_policy_rollbacks;
        }
        break;
      }
      prev_energy_is = op_stats.energy_is;
      landscape_telemetry_.last_is_ess_norm = op_stats.ess_norm;
      landscape_telemetry_.last_is_kl = op_stats.kl_div;
      use_is_weights = true;
    }

    const auto t_c0 = Clock::now();
    const bool have_walker_weights = use_is_weights || sctx.smc_weights_active;
    const T* d_w_active = use_is_weights
                              ? d_is_weights_.data()
                              : (sctx.smc_weights_active ? d_smc_weights_.data() : nullptr);
    const double* d_w_f64_active =
        use_is_weights ? d_is_weights_f64_.data()
                       : (sctx.smc_weights_active ? d_smc_weights_f64_.data() : nullptr);
    const T* d_clip_weights_in = d_w_active;
    double ps_base_mean = 0.0;
    double ps_base_var = 0.0;
    if (use_ek_ps_clip_e) {
      if (d_ps_energy_w_.size() != B) d_ps_energy_w_.resize(B, false, ctx_.stream());
      opt::compute_ps_clip_energy_weights_gpu<T>(
          ctx_, B, d_opt_energy, ek_ps_clip_c_e, d_ps_energy_w_.data(),
          &ps_base_mean, &ps_base_var, d_w_f64_active);
      d_clip_weights_in = d_ps_energy_w_.data();
    }
    const GpuLossStats lstats = clipper_->clip_and_weight(
        ctx_, B, d_opt_energy, need_grad_w ? d_grad_weights_.data() : nullptr,
        need_spring_eps ? d_spring_eps_bar_.data() : nullptr, nullptr, d_clip_weights_in);
    GpuLossStats bare_stats = lstats;
    if (use_ek_ps_clip_e) {
      // Preserve exact unbiased Born mean/variance for logging, ewmean, and SGDR EMA!
      bare_stats.energy_mean = ps_base_mean;
      bare_stats.energy_var = ps_base_var;
      bare_stats.energy_std = std::sqrt(std::max(0.0, ps_base_var));
    }
    if (inner_m == 0) {
      if (single_state && has_local_penalties()) {
        if (ch_computed) {
          bare_stats.energy_mean = ch_summary.e_h;
          bare_stats.energy_var = ch_summary.var_e_h;
          bare_stats.energy_std = std::sqrt(std::max(0.0, ch_summary.var_e_h));
        } else {
          bare_stats = clipper_->clip_and_weight(ctx_, B, d_E_L_.data(), nullptr, nullptr,
                                                 nullptr, d_w_active);
        }
      }
      m0_lstats = lstats;
      if (use_ek_ps_clip_e) {
        m0_lstats.energy_mean = ps_base_mean;
        m0_lstats.energy_var = ps_base_var;
        m0_lstats.energy_std = std::sqrt(std::max(0.0, ps_base_var));
      }
      m0_bare_stats = bare_stats;
      if (!sctx.tempered_active_this_step && !sctx.pt_active_this_step) {
        prev_energy_is = use_ek_ps_clip_e ? ps_base_mean : lstats.energy_mean;
      }
      total_energy_ms += ms_since(t_e0);
    } else {
      total_energy_ms += ms_since(t_c0);
    }

    // 3B. Scalar VRAM Parameter VJP + Optimizer Update:
    const auto t_u0 = Clock::now();
    if (inner_m == 0) sctx.st.state_energies = std::move(ms_state_energies);
    const bool energy_bad = !std::isfinite(lstats.energy_mean) || !std::isfinite(lstats.energy_var) ||
                            !std::isfinite(bare_stats.energy_mean) ||
                            !std::isfinite(bare_stats.energy_var);
    if (energy_bad) {
      if (inner_m > 0 && P > 0 && d_op_prev_params_.size() == P) {
        FERMINET_CUDA_CHECK(cudaMemcpyAsync(
            wf_->d_params(), d_op_prev_params_.data(), P * sizeof(T),
            cudaMemcpyDeviceToDevice, ctx_.stream()));
        sampler_state_.invalidate_cache();
        reset_optimizer_velocity();
        if (executed_inner_steps > 0) --executed_inner_steps;
        max_step_fs = prev_max_step_fs;
        min_rnc_ess = prev_min_rnc_ess;
        op_last_ess_rel = prev_op_ess_rel;
        sctx.st.opt = prev_good_opt;
        ++landscape_telemetry_.total_off_policy_rollbacks;
      } else if (cfg_.optim.reset_if_nan && has_good_snapshot_) {
        rollback_to_good_snapshot("non-finite local energy");
        sctx.rolled_back = true;
      }
      total_update_ms += ms_since(t_u0);
      break;
    }

    if (inner_m == 0 && cfg_.optim.reset_if_nan && P > 0) {
      const double cur_v =
          (lstats.clipped_energy_var > 0.0 && std::isfinite(lstats.clipped_energy_var))
              ? lstats.clipped_energy_var
              : lstats.energy_var;
      const bool healthy_var =
          (good_var_ema_ <= 0.0) ||
          (cur_v <= 25.0 * std::max(good_var_ema_, 1.0) &&
           lstats.energy_var <= 1.0e4 * std::max(good_var_ema_, 1.0));
      if (healthy_var) {
        good_var_ema_ = (good_var_ema_ <= 0.0) ? cur_v : (0.95 * good_var_ema_ + 0.05 * cur_v);
        if (!has_good_snapshot_ || (t_ - last_good_step_) >= 10) {
          save_good_snapshot();
        }
      }
    }
    if (K_inner > 1 && P > 0) {
      if (d_op_prev_params_.size() < P) d_op_prev_params_.resize(P, false, ctx_.stream());
      FERMINET_CUDA_CHECK(cudaMemcpyAsync(
          d_op_prev_params_.data(), wf_->d_params(), P * sizeof(T),
          cudaMemcpyDeviceToDevice, ctx_.stream()));
    }
    bool ran_second_order_step = false;
    step_standard_optimizer_phase(
        sctx, inner_m, single_state, have_walker_weights, use_ek_ps_clip_e,
        d_opt_energy, d_w_active, d_w_f64_active, lstats, ps_base_mean,
        ran_second_order_step, max_step_fs, min_rnc_ess);

    const bool opt_nan = sctx.st.opt.nan_rolled_back || !std::isfinite(sctx.st.opt.step_norm);
    if (opt_nan) {
      if (inner_m > 0 && P > 0 && d_op_prev_params_.size() == P) {
        FERMINET_CUDA_CHECK(cudaMemcpyAsync(
            wf_->d_params(), d_op_prev_params_.data(), P * sizeof(T),
            cudaMemcpyDeviceToDevice, ctx_.stream()));
        sampler_state_.invalidate_cache();
        reset_optimizer_velocity();
        sctx.st.opt = last_good_opt;
        ++landscape_telemetry_.total_off_policy_rollbacks;
      } else if (cfg_.optim.reset_if_nan && has_good_snapshot_) {
        rollback_to_good_snapshot("non-finite optimizer update");
        sctx.rolled_back = true;
      }
      total_update_ms += ms_since(t_u0);
      break;
    }
    ++executed_inner_steps;
    prev_good_opt = last_good_opt;
    last_good_opt = sctx.st.opt;
    prev_max_step_fs = max_step_fs;
    prev_min_rnc_ess = min_rnc_ess;
    {
      double inner_fs = 0.0;
      if (std::isfinite(sctx.st.opt.oos_fs_norm) && sctx.st.opt.oos_fs_norm > 0.0) {
        inner_fs = std::max(inner_fs, sctx.st.opt.oos_fs_norm);
      }
      if (std::isfinite(sctx.st.opt.fs_norm_sq) && sctx.st.opt.fs_norm_sq > 0.0) {
        const double raw_fs = std::sqrt(sctx.st.opt.fs_norm_sq);
        // For SPRING/K-SPRING/EK-SPRING, `fs_norm_sq` is the pre-LR/trust-scale Fisher norm
        // ||O phi||^2, whereas accepted SLM steps store the already-scaled ||alpha||^2.
        const bool pre_scaled =
            !ran_second_order_step &&
            (opt_type_ == "spring" || opt_type_ == "kspring" || opt_type_ == "ekspring" ||
             opt_type_ == "res" || opt_type_ == "proximal_ekspring" ||
             opt_type_ == "adam_ekspring" || opt_type_ == "lifecycle_ekspring");
        const double scale =
            pre_scaled ? (std::max(0.0, sctx.st.opt.learning_rate) * std::max(0.0, sctx.st.opt.trust_scale))
                       : 1.0;
        inner_fs = std::max(inner_fs, raw_fs * scale);
      }
      if (inner_fs == 0.0 && std::isfinite(sctx.st.opt.step_norm) && sctx.st.opt.step_norm > 0.0) {
        inner_fs = sctx.st.opt.step_norm;
      }
      max_step_fs = std::max(max_step_fs, inner_fs);
      if (sctx.st.opt.rnc.ess > 0.0 && std::isfinite(sctx.st.opt.rnc.ess)) {
        min_rnc_ess = std::min(min_rnc_ess, sctx.st.opt.rnc.ess);
      }
    }
    total_update_ms += ms_since(t_u0);
    if (ran_second_order_step) break;
  }

  landscape_telemetry_.last_off_policy_steps_executed = executed_inner_steps;

  // FS-coupled adaptive MCMC rejuvenation check for the next step:
  if (sctx.allow_landscape && !sctx.rolled_back && executed_inner_steps > 0 &&
      lcfg.adaptive_rejuv_fs_thresh > 0.0 && lcfg.adaptive_rejuv_extra_steps > 0) {
    const bool fs_triggered = (max_step_fs > lcfg.adaptive_rejuv_fs_thresh);
    const bool ess_triggered =
        (K_inner > 1 && op_last_ess_rel < lcfg.off_policy_ess_min) ||
        (min_rnc_ess < 0.85);
    if (fs_triggered || ess_triggered) {
      pending_extra_mcmc_steps_ = lcfg.adaptive_rejuv_extra_steps;
      ++landscape_telemetry_.total_adaptive_rejuv_triggers;
    }
  }

  sync_all_shards();
  sctx.st.energy = ch_computed ? m0_lstats.energy_mean : m0_bare_stats.energy_mean;
  sctx.st.variance = ch_computed ? m0_lstats.energy_var : m0_bare_stats.energy_var;
  sctx.st.symm_penalty = symm_pen_mean;
  sctx.st.penalty = symm_pen_mean + cfg_.optim.spin_energy * s2_mean;
  if (ch_computed) {
    sctx.st.has_core_hole = true;
    sctx.st.core_hole_e_h = ch_summary.e_h;
    sctx.st.core_hole_n_chi = ch_summary.n_chi;
    sctx.st.core_hole_var_e_h = ch_summary.var_e_h;
    sctx.st.core_hole_var_lam_n = ch_summary.var_lam_n;
    sctx.st.core_hole_max_chi_excl = ch_summary.max_chi_excl;
    sctx.st.core_hole_lam = ch_summary.lam;
    sctx.st.penalty += ch_summary.lam * ch_summary.n_chi;
  }
  if (s2_computed) sctx.st.s2 = s2_mean;
  if (symm_obs_) {
    sctx.st.symm_err = symm_rep.max_err;
    sctx.st.symm_var = symm_rep.max_var;
    sctx.st.symm_op_means.reserve(symm_rep.ops.size());
    for (const auto& op : symm_rep.ops) sctx.st.symm_op_means.push_back(op.mean);
  }
  sctx.st.energy_time_ms = total_energy_ms;
  sctx.st.update_time_ms = total_update_ms;
  if (sctx.lifecycle_active) {
    sctx.st.lifecycle_phase = static_cast<int>(sctx.lc_ctrl.phase);
    const bool step_finite =
        std::isfinite(sctx.st.energy) && std::isfinite(sctx.st.variance) &&
        !sctx.st.opt.nan_rolled_back && std::isfinite(sctx.st.opt.step_norm) && !sctx.rolled_back;
    ferminet::opt::LifecycleStepObservation lobs{};
    lobs.step = t_;
    lobs.energy_mean = sctx.st.energy;
    // Feed outlier-robust clipped variance (same signal as #R3 and reset_if_nan) to prevent
    // single-walker nodal Cauchy spikes from triggering false emergency downshifts:
    lobs.energy_var =
        (m0_lstats.clipped_energy_var > 0.0 && std::isfinite(m0_lstats.clipped_energy_var))
            ? m0_lstats.clipped_energy_var
            : sctx.st.variance;
    double step_fs = 0.0;
    if (std::isfinite(sctx.st.opt.oos_fs_norm) && sctx.st.opt.oos_fs_norm > 0.0) {
      step_fs = sctx.st.opt.oos_fs_norm;
    } else if (std::isfinite(sctx.st.opt.step_norm) && sctx.st.opt.step_norm > 0.0) {
      step_fs = sctx.st.opt.step_norm;
    }
    lobs.step_fs_norm = step_fs;
    lobs.cos_ema = sctx.st.opt.r2_cos_ema;
    lobs.is_ess_norm = landscape_telemetry_.last_is_ess_norm;
    lobs.is_stats_finite = tempered_is_finite_this_step;
    lobs.finite = step_finite;

    const auto lres = lifecycle_ctrl_.observe_step(lobs);
    if (lres.request_flush_history && ekspring_) {
      ekspring_->flush_history();
    }
    if (lres.request_reanchor_r3 && ekspring_) {
      ekspring_->reset_two_way_damping_anchor();
    }
    if (lres.request_reset_tempered_alpha) {
      landscape_telemetry_.current_alpha = 2.0;
    }
    if (lres.transitioned) {
      if (lres.event.from_phase == ferminet::opt::LifecyclePhase::Escape && ham_) {
        set_all_vee_homotopy(1.0, 0.0);
        landscape_telemetry_.last_vee_scale = 1.0;
        landscape_telemetry_.last_vee_soft_eps = 0.0;
      }
      if (opts_.verbose) {
        std::printf(
            "[lifecycle] step=%lld %s -> %s (vpe=%.4e, fs_ema=%.4e, alpha=%.3f, reason=%s)\n",
            static_cast<long long>(lres.event.step),
            ferminet::opt::lifecycle_phase_name(lres.event.from_phase),
            ferminet::opt::lifecycle_phase_name(lres.event.to_phase),
            lres.event.vpe, lres.event.fs_ema, lres.event.alpha_eff,
            lres.event.reason.c_str());
        std::fflush(stdout);
      }
    }
  }
}

template <typename T>
void GpuTrainer<T>::step_standard_optimizer_phase(
    StepPhaseContext& sctx,
    int inner_m,
    bool single_state,
    bool use_is_weights,
    bool use_ek_ps_clip_e,
    const T* d_opt_energy,
    const T* d_w_active,
    const double* d_w_f64_active,
    const GpuLossStats& lstats,
    double& ps_base_mean,
    bool& ran_second_order_step,
    double& max_step_fs,
    double& min_rnc_ess) {
  const std::size_t B = sctx.B;
  const std::size_t P = sctx.P;
  const std::size_t D = sctx.D;
  const std::uint64_t step_idx = sctx.step_idx;
  (void)max_step_fs;
  (void)min_rnc_ess;
  if (opt_type_ == "adam") {
    if (multi_gpu_active()) {
      eval_param_grad_parallel(d_grad_weights_.data(), d_grad_.data(), nullptr);
    } else {
      wf_->eval_param_grad_batch(ctx_, B, d_R_.data(), d_grad_weights_.data(), d_grad_.data());
    }
    sctx.st.opt = adam_->step(ctx_, wf_->d_params(), d_grad_.data(), P, lstats.energy_mean,
                         lstats.energy_var);
    broadcast_params_to_shards();
    invalidate_all_sampler_caches();
  } else if (opt_type_ == "lamb") {
    if (multi_gpu_active()) {
      eval_param_grad_parallel(d_grad_weights_.data(), d_grad_.data(), nullptr);
    } else {
      wf_->eval_param_grad_batch(ctx_, B, d_R_.data(), d_grad_weights_.data(), d_grad_.data());
    }
    sctx.st.opt = lamb_->step(ctx_, wf_->d_params(), d_grad_.data(), P, lstats.energy_mean,
                         lstats.energy_var);
    broadcast_params_to_shards();
    invalidate_all_sampler_caches();
  } else if (opt_type_ == "kfac") {
    const int cov_every = std::max(1, kfac_->config().cov_update_every);
    const bool need_cov = (kfac_->step_count() % cov_every == 0);
    if (multi_gpu_active()) {
      eval_param_grad_parallel(d_grad_weights_.data(), d_grad_.data(),
                               need_cov ? &kfac_stats_ : nullptr);
    } else {
      wf_->eval_param_grad_batch(ctx_, B, d_R_.data(), d_grad_weights_.data(), d_grad_.data(),
                                 nullptr, need_cov ? &kfac_stats_ : nullptr);
    }
    const auto kfac_inputs =
        need_cov ? make_kfac_inputs<T>(kfac_stats_) : std::vector<opt::GpuKfacBlockInput<T>>{};
    sctx.st.opt = kfac_->step(ctx_, wf_->d_params(), d_grad_.data(), kfac_inputs, B, lstats.energy_mean,
                         lstats.energy_var);
    broadcast_params_to_shards();
    invalidate_all_sampler_caches();
  } else if (opt_type_ == "spring") {
    auto make_so_callbacks = [&]() {
      GpuWavefunction<T>* wf_mut = wf_.get();
      const T* d_R_ptr = d_R_.data();
      const GpuLocalEnergy<T>* ham_ptr = ham_.get();
      const auto& jet_ref = jet_fn_;
      const auto& lp_ref = log_psi_fn_;
      const auto& se_ref = se_fn_;
      const std::uint64_t e_seed = opts_.seed ^ 0xE1E1ULL;
      const bool with_pen = single_state && has_local_penalties();
      GpuSymmetryPenalty<T>* sp_ptr = symm_penalty_.get();
      GpuS2Evaluator<T>* s2_ptr = s2_eval_.get();
      GpuCoreHoleProjector<T>* ch_ptr = core_hole_eval_.get();
      const double spin_e = cfg_.optim.spin_energy;
      const double ch_lam = ch_ptr ? core_hole_schedule_.value(t_) : 0.0;
      const std::uint64_t sp_seed = opts_.seed ^ 0x5757ULL;
      const std::uint64_t ch_seed = opts_.seed ^ 0x0C0EULL;

      opt::SecondOrderLogPsiMultiFn<T> so_lp =
          [wf_mut, d_R_ptr, B, P](CudaContext& c, std::size_t num_pts,
                                  const T* const* d_p_list, T* const* d_lp_list) {
            if (num_pts == 0) return;
            DeviceArenaScope sc(c.arena());
            T* d_sign_tmp = c.arena().alloc<T>(B);
            T* d_wf_p = wf_mut->d_params();
            T* d_saved = c.arena().alloc<T>(P);
            FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_saved, d_wf_p, P * sizeof(T),
                                                cudaMemcpyDeviceToDevice, c.stream()));
            struct Guard {
              T* dst; const T* src; std::size_t bytes; cudaStream_t s; bool on;
              ~Guard() noexcept {
                if (on) (void)cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToDevice, s);
              }
            } g{d_wf_p, d_saved, P * sizeof(T), c.stream(), true};
            for (std::size_t k = 0; k < num_pts; ++k) {
              FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_wf_p, d_p_list[k], P * sizeof(T),
                                                  cudaMemcpyDeviceToDevice, c.stream()));
              wf_mut->eval_log_psi_batch(c, B, d_R_ptr, d_sign_tmp, d_lp_list[k]);
            }
            g.on = false;
            FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_wf_p, d_saved, P * sizeof(T),
                                                cudaMemcpyDeviceToDevice, c.stream()));
          };

      opt::SecondOrderEnergyMultiFn<T> so_en =
          [wf_mut, ham_ptr, d_R_ptr, B, P, &jet_ref, &lp_ref, &se_ref, e_seed, step_idx,
           with_pen, sp_ptr, s2_ptr, ch_ptr, spin_e, ch_lam, sp_seed, ch_seed](
              CudaContext& c, std::size_t num_pts, const T* const* d_p_list,
              T* const* d_E_list) {
            if (num_pts == 0) return;
            DeviceArenaScope sc(c.arena());
            T* d_wf_p = wf_mut->d_params();
            T* d_saved = c.arena().alloc<T>(P);
            T* d_s_tmp = with_pen ? c.arena().alloc<T>(B) : nullptr;
            T* d_l_tmp = with_pen ? c.arena().alloc<T>(B) : nullptr;
            double* d_ch_n = (with_pen && ch_ptr) ? c.arena().alloc<double>(B) : nullptr;
            double* d_ch_ex = (with_pen && ch_ptr) ? c.arena().alloc<double>(B) : nullptr;
            FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_saved, d_wf_p, P * sizeof(T),
                                                cudaMemcpyDeviceToDevice, c.stream()));
            struct Guard {
              T* dst; const T* src; std::size_t bytes; cudaStream_t s; bool on;
              ~Guard() noexcept {
                if (on) (void)cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToDevice, s);
              }
            } g{d_wf_p, d_saved, P * sizeof(T), c.stream(), true};
            for (std::size_t k = 0; k < num_pts; ++k) {
              FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_wf_p, d_p_list[k], P * sizeof(T),
                                                  cudaMemcpyDeviceToDevice, c.stream()));
              ham_ptr->eval_batch(c, B, d_R_ptr, jet_ref, lp_ref, e_seed, step_idx, d_E_list[k],
                                  d_s_tmp, d_l_tmp, nullptr, nullptr, se_ref);
              if (with_pen) {
                if (sp_ptr) {
                  sp_ptr->eval_batch(c, *wf_mut, B, d_R_ptr, d_s_tmp, d_l_tmp, sp_seed, step_idx,
                                     nullptr, d_E_list[k]);
                }
                if (spin_e != 0.0 && s2_ptr) {
                  s2_ptr->eval_batch(c, *wf_mut, B, d_R_ptr, d_s_tmp, d_l_tmp, nullptr, spin_e,
                                     d_E_list[k]);
                }
                if (ch_ptr) {
                  ch_ptr->eval_batch(c, B, d_R_ptr, d_s_tmp, d_l_tmp, lp_ref, ch_seed, step_idx,
                                     ch_lam, d_ch_n, nullptr, d_ch_ex, d_E_list[k], nullptr,
                                     se_ref);
                }
              }
            }
            g.on = false;
            FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_wf_p, d_saved, P * sizeof(T),
                                                cudaMemcpyDeviceToDevice, c.stream()));
          };
      return std::make_pair(std::move(so_lp), std::move(so_en));
    };

    const bool do_slm = (inner_m == 0) && second_order_ && second_order_->should_run_slm(t_);
    const bool do_cs =
        (inner_m == 0) && second_order_ && !do_slm && second_order_->should_run_cs_tr(t_);
    if (second_order_ && second_order_->cs_tr_enabled()) {
      spring_->set_dynamic_overrides(
          second_order_->current_lambda(spring_->current_base_damping(0.0, lstats.energy_var)),
          second_order_->current_nc(spring_->current_base_nc()));
    }

    if (!spring_use_sharded_) {
      if (multi_gpu_active()) {
        eval_spring_scores_parallel(d_spring_O_.data());
      } else {
        wf_->eval_param_grad_batch(ctx_, B, d_R_.data(), nullptr, nullptr, d_spring_O_.data());
      }
      const T* d_spring_w = (d_w_active != nullptr) ? d_w_active : d_uniform_w_b_.data();
      if (do_cs) {
        ran_second_order_step = true;
        DeviceArenaScope so_scope(ctx_.arena());
        auto [so_lp, so_en] = make_so_callbacks();
        const auto specs = second_order_->build_cs_tr_specs(
            spring_->current_base_damping(0.0, lstats.energy_var), spring_->current_base_nc());
        const std::size_t M = specs.size();
        T* d_deltas_buf = ctx_.arena().alloc<T>(M * P);
        T* d_phis_buf = ctx_.arena().alloc<T>(M * P);
        std::vector<T*> d_deltas(M), d_phis(M);
        std::vector<const T*> d_deltas_c(M);
        for (std::size_t m = 0; m < M; ++m) {
          d_deltas[m] = d_deltas_buf + m * P;
          d_deltas_c[m] = d_deltas[m];
          d_phis[m] = d_phis_buf + m * P;
        }
        const auto cands = spring_->prepare_and_generate_candidates_inplace(
            ctx_, wf_->d_params(), d_spring_O_.matrix_view(B, P), d_spring_eps_bar_.data(),
            lstats.energy_mean, lstats.energy_var, d_spring_w, specs, d_deltas.data(),
            d_phis.data(), nullptr, nullptr, d_opt_energy);
        const auto dec = second_order_->evaluate_and_decide_cs_tr(
            ctx_, B, P, wf_->d_params(), d_log_abs_.data(), d_opt_energy, d_w_active,
            d_deltas_c.data(), cands, so_lp, so_en);
        if (dec.accepted && dec.winner_idx >= 0) {
          const std::size_t wi = static_cast<std::size_t>(dec.winner_idx);
          spring_->commit_candidate(ctx_, wf_->d_params(), d_deltas[wi], d_phis[wi]);
          sctx.st.opt = cands[wi].stats;
          sctx.st.opt.norm_constraint = dec.new_nc;
        } else {
          spring_->reject_step(ctx_, /*rollback_ema=*/true);
          sctx.st.opt = cands[M / 2].stats;
          sctx.st.opt.step_norm = 0.0;
          sctx.st.opt.nan_rolled_back = false;
          sctx.st.opt.damping = dec.new_lambda;
          sctx.st.opt.norm_constraint = dec.new_nc;
        }
        spring_->set_dynamic_overrides(dec.new_lambda, dec.new_nc);
      } else if (do_slm) {
        ran_second_order_step = true;
        DeviceArenaScope so_scope(ctx_.arena());
        auto [so_lp, so_en] = make_so_callbacks();
        const double ref_lam =
            second_order_->current_lambda(spring_->current_base_damping(0.0, lstats.energy_var));
        const double ref_nc = second_order_->current_nc(spring_->current_base_nc());
        const auto specs =
            second_order_->build_slm_basis_specs(ref_lam, ref_nc, /*include_base_fallback=*/true);
        const std::size_t M = specs.size();
        const std::size_t fb_idx = M - 1;
        T* d_deltas_buf = ctx_.arena().alloc<T>(M * P);
        T* d_phi_fb = ctx_.arena().alloc<T>(P);
        T* d_precond_grad = ctx_.arena().alloc<T>(P);
        T* d_slm_delta = ctx_.arena().alloc<T>(P);
        std::vector<T*> d_deltas(M), d_phis(M, nullptr);
        for (std::size_t m = 0; m < M; ++m) d_deltas[m] = d_deltas_buf + m * P;
        d_phis[fb_idx] = d_phi_fb;

        const auto cands = spring_->prepare_and_generate_candidates_inplace(
            ctx_, wf_->d_params(), d_spring_O_.matrix_view(B, P), d_spring_eps_bar_.data(),
            lstats.energy_mean, lstats.energy_var, d_spring_w, specs, d_deltas.data(),
            d_phis.data(), d_precond_grad, nullptr, d_opt_energy);

        std::vector<const T*> basis_vecs;
        basis_vecs.reserve(fb_idx + 2);
        for (std::size_t m = 0; m < fb_idx; ++m) {
          if (cands[m].valid) basis_vecs.push_back(d_deltas[m]);
        }
        basis_vecs.push_back(spring_->d_phi_ptr());
        basis_vecs.push_back(d_precond_grad);

        const auto o_tilde_view = d_spring_O_.matrix_view(B, P);
        const opt::GpuSpringOptimizer<T>* sp_const = spring_.get();
        opt::SecondOrderApplyOBarBasisFn<T> exact_obar_fn =
            [sp_const, o_tilde_view](CudaContext& c, ConstDeviceMatrixView<T> d_V,
                                     DeviceMatrixView<T> d_Y) {
              sp_const->apply_o_bar_basis(c, o_tilde_view, d_V, d_Y);
            };

        const auto slm_dec = second_order_->run_slm_step(
            ctx_, B, P, wf_->d_params(), d_log_abs_.data(), d_opt_energy, d_w_active,
            basis_vecs, so_lp, so_en, exact_obar_fn, d_slm_delta);

        if (slm_dec.accepted) {
          spring_->commit_candidate(ctx_, wf_->d_params(), d_slm_delta, nullptr,
                                    /*velocity_damp_if_null=*/0.5);
          sctx.st.opt = cands[fb_idx].stats;
          sctx.st.opt.damping = slm_dec.a_diag_used;
          sctx.st.opt.step_norm = slm_dec.alpha_norm;
          sctx.st.opt.fs_norm_sq = slm_dec.alpha_norm * slm_dec.alpha_norm;
          sctx.st.opt.nan_rolled_back = false;
        } else if (cands[fb_idx].valid) {
          spring_->commit_candidate(ctx_, wf_->d_params(), d_deltas[fb_idx], d_phi_fb);
          sctx.st.opt = cands[fb_idx].stats;
        } else {
          spring_->reject_step(ctx_, /*rollback_ema=*/true);
          sctx.st.opt = cands[fb_idx].stats;
          sctx.st.opt.nan_rolled_back = true;
        }
      } else {
        sctx.st.opt = spring_->step_from_centered_energy_inplace(
            ctx_, wf_->d_params(), d_spring_O_.matrix_view(B, P), d_spring_eps_bar_.data(),
            lstats.energy_mean, lstats.energy_var, d_spring_w, d_opt_energy);
      }
    } else {
      const std::size_t shard_cols = std::min<std::size_t>(
          P, std::max<std::size_t>(65536, (4ULL << 30) / std::max<std::size_t>(1, B * sizeof(T))));
      const std::size_t bc_max = std::max<std::size_t>(
          16, std::min<std::size_t>(256, (1ULL << 30) / std::max<std::size_t>(1, P * sizeof(T))));
      const GpuWavefunction<T>* wf_ptr = wf_.get();
      const T* d_R_ptr = d_R_.data();

      opt::GpuScoreColumnShardFn<T> shard_fn =
          [wf_ptr, d_R_ptr, B, S_D = sample_coord_dim_, P, bc_max](
              CudaContext& c, std::size_t col_off, std::size_t num_cols, DeviceMatrixView<T> dst) {
            for (std::size_t b0 = 0; b0 < B; b0 += bc_max) {
              const std::size_t bc = std::min(bc_max, B - b0);
              DeviceArenaScope scope(c.arena());
              T* d_tmp = c.arena().alloc<T>(bc * P);
              wf_ptr->eval_param_grad_batch(c, bc, d_R_ptr + b0 * S_D, nullptr, nullptr, d_tmp);
              FERMINET_CUDA_CHECK(cudaMemcpy2DAsync(
                  dst.row_ptr(b0), dst.ld() * sizeof(T), d_tmp + col_off, P * sizeof(T),
                  num_cols * sizeof(T), bc, cudaMemcpyDeviceToDevice, c.stream()));
            }
          };
      sctx.st.opt = spring_->step_column_sharded(ctx_, wf_->d_params(), B, P, shard_fn, d_opt_energy,
                                            d_w_active, shard_cols);
    }
    broadcast_params_to_shards();
    invalidate_all_sampler_caches();
  } else if (opt_type_ == "kspring") {
    const int cov_every = std::max(1, kspring_->config().cov_update_every);
    const bool need_cov = (kspring_->step_count() % cov_every == 0);
    const std::size_t r = std::min<std::size_t>(
        B, std::max<std::size_t>(1, kspring_->config().subsample_size));

    if (multi_gpu_active()) {
      std::vector<std::size_t> sub_idx;
      const bool is_resamp = use_is_weights || sctx.smc_weights_active;
      if (is_resamp) {
        core::PCG64 sub_rng = core::PCG64::for_walker(
            opts_.seed + step_idx, static_cast<std::uint64_t>(kspring_->step_count()), 0x15F5ULL);
        detail::systematic_resample_indices_cuda(
            ctx_, B, r, d_w_f64_active, sub_rng.uniform_01(), d_sub_idx_.data());
        sub_idx.resize(r);
        d_sub_idx_.download(sub_idx.data(), r, ctx_.stream());
        ctx_.synchronize();
      } else if (r < B) {
        const std::size_t offset = (static_cast<std::size_t>(kspring_->step_count()) * r) % B;
        sub_idx.resize(r);
        for (std::size_t i = 0; i < r; ++i) sub_idx[i] = (offset + i) % B;
      }
      std::vector<std::size_t> sub_counts, oos_counts;
      std::vector<const T*> sub_R_ptrs, oos_R_ptrs;
      eval_subsample_vjp_parallel(r, /*r_oos=*/0, need_cov, is_resamp, sub_idx, {}, sub_counts,
                                  oos_counts, sub_R_ptrs, oos_R_ptrs);
    } else if (use_is_weights || sctx.smc_weights_active) {
      wf_->eval_param_grad_batch(ctx_, B, d_R_.data(), d_grad_weights_.data(), d_grad_.data(),
                                 nullptr, need_cov ? &kfac_stats_ : nullptr);
      core::PCG64 sub_rng = core::PCG64::for_walker(
          opts_.seed + step_idx, static_cast<std::uint64_t>(kspring_->step_count()), 0x15F5ULL);
      if (sctx.pt_active_this_step) {
        detail::pt_stratified_subsample_indices_cuda(
            ctx_, B, sctx.pt_L, r, d_w_f64_active, sub_rng.next_u64(), d_sub_idx_.data());
      } else {
        detail::systematic_resample_indices_cuda(
            ctx_, B, r, d_w_f64_active, sub_rng.uniform_01(), d_sub_idx_.data());
      }
      detail::gather_walker_rows_cuda<T>(ctx_, r, D, d_R_.data(), d_sub_idx_.data(), d_sub_R_.data());
      wf_->eval_param_grad_batch(ctx_, r, d_sub_R_.data(), nullptr, nullptr, d_sub_O_.data());
    } else if (r >= B) {
      // Exact single-pass VJP when `r == B`: capture `d_sub_O_`, `d_grad_`, and KFAC together!
      wf_->eval_param_grad_batch(ctx_, B, d_R_.data(), d_grad_weights_.data(), d_grad_.data(),
                                 d_sub_O_.data(), need_cov ? &kfac_stats_ : nullptr);
    } else {
      const auto split_env = []() -> int {
        const char* v = std::getenv("FERMINET_TRAINER_SPLIT_VJP");
        if (!v || !*v) return -1;
        return std::atoi(v);
      }();
      const bool use_split = (split_env == 1) || (split_env < 0 && 2 * r >= B);
      const std::size_t offset = (static_cast<std::size_t>(kspring_->step_count()) * r) % B;
      if (use_split) {
        const std::size_t n_rem = B - r;
        if (h_idx_pinned_.size() < B) h_idx_pinned_.resize(B);
        std::size_t* h_stage = h_idx_pinned_.data();
        for (std::size_t i = 0; i < r; ++i) h_stage[i] = (offset + i) % B;
        for (std::size_t i = 0; i < n_rem; ++i) h_stage[r + i] = (offset + r + i) % B;
        if (d_rem_idx_.size() < n_rem) d_rem_idx_.resize(n_rem, false, ctx_.stream());
        if (d_rem_R_.size() < n_rem * D) d_rem_R_.resize(n_rem * D, false, ctx_.stream());
        if (d_sub_w_.size() < r) d_sub_w_.resize(r, false, ctx_.stream());
        if (d_rem_w_.size() < n_rem) d_rem_w_.resize(n_rem, false, ctx_.stream());
        if (d_grad_rem_.size() < P) d_grad_rem_.resize(P, false, ctx_.stream());
        if (need_cov) {
          if (kfac_stats_sub_.empty()) kfac_stats_sub_.init(wf_->param_blocks());
          if (kfac_stats_rem_.empty()) kfac_stats_rem_.init(wf_->param_blocks());
        }
        d_sub_idx_.upload(h_stage, r, ctx_.stream());
        d_rem_idx_.upload(h_stage + r, n_rem, ctx_.stream());
        detail::gather_walker_rows_cuda<T>(ctx_, r, D, d_R_.data(), d_sub_idx_.data(), d_sub_R_.data());
        detail::gather_walker_rows_cuda<T>(ctx_, n_rem, D, d_R_.data(), d_rem_idx_.data(), d_rem_R_.data());
        detail::gather_walker_rows_cuda<T>(ctx_, r, 1, d_grad_weights_.data(), d_sub_idx_.data(), d_sub_w_.data());
        detail::gather_walker_rows_cuda<T>(ctx_, n_rem, 1, d_grad_weights_.data(), d_rem_idx_.data(), d_rem_w_.data());
        wf_->eval_param_grad_batch(ctx_, r, d_sub_R_.data(), d_sub_w_.data(), d_grad_.data(),
                                   d_sub_O_.data(), need_cov ? &kfac_stats_sub_ : nullptr);
        wf_->eval_param_grad_batch(ctx_, n_rem, d_rem_R_.data(), d_rem_w_.data(),
                                   d_grad_rem_.data(), nullptr,
                                   need_cov ? &kfac_stats_rem_ : nullptr);
        blas::axpy<T>(ctx_, P, T(1), d_grad_rem_.data(), d_grad_.data());
        if (need_cov) {
          detail::combine_kfac_stats_cuda<T>(
              ctx_, static_cast<double>(r) / static_cast<double>(B), kfac_stats_sub_,
              static_cast<double>(n_rem) / static_cast<double>(B), kfac_stats_rem_, kfac_stats_);
        }
      } else {
        wf_->eval_param_grad_batch(ctx_, B, d_R_.data(), d_grad_weights_.data(), d_grad_.data(),
                                   nullptr, need_cov ? &kfac_stats_ : nullptr);
        if (h_idx_pinned_.size() < r) h_idx_pinned_.resize(r);
        std::size_t* h_stage = h_idx_pinned_.data();
        for (std::size_t i = 0; i < r; ++i) h_stage[i] = (offset + i) % B;
        d_sub_idx_.upload(h_stage, r, ctx_.stream());
        detail::gather_walker_rows_cuda<T>(ctx_, r, D, d_R_.data(), d_sub_idx_.data(), d_sub_R_.data());
        wf_->eval_param_grad_batch(ctx_, r, d_sub_R_.data(), nullptr, nullptr, d_sub_O_.data());
      }
    }
    const auto kfac_inputs =
        need_cov ? make_kfac_inputs<T>(kfac_stats_) : std::vector<opt::GpuKfacBlockInput<T>>{};

    sctx.st.opt = kspring_->step_from_subsample(ctx_, wf_->d_params(), d_grad_.data(),
                                           d_sub_O_.matrix_view(r, P), kfac_inputs, B,
                                           lstats.energy_mean, lstats.energy_var);
    broadcast_params_to_shards();
    invalidate_all_sampler_caches();
  } else if (opt_type_ == "ekspring" || opt_type_ == "res" || opt_type_ == "proximal_ekspring" ||
             opt_type_ == "adam_ekspring" || opt_type_ == "lifecycle_ekspring") {
    if (sctx.lifecycle_active) {
      ekspring_->set_lifecycle_overrides(
          /*active=*/true, sctx.lc_ctrl.use_history, sctx.lc_ctrl.history_len, sctx.lc_ctrl.alpha_eff,
          sctx.lc_ctrl.gauge_weight, sctx.lc_ctrl.use_ps_clip, sctx.lc_ctrl.use_two_way_damping,
          sctx.lc_ctrl.hold_rprog_unity, sctx.lc_ctrl.damping_min, sctx.lc_ctrl.use_snr_tr,
          sctx.lc_ctrl.nc_min, sctx.lc_ctrl.nc_max, sctx.lc_ctrl.in_polish, sctx.lc_ctrl.polish_progress,
          sctx.lc_ctrl.damping_max, sctx.lc_ctrl.history_gamma, sctx.lc_ctrl.history_sigma_fs,
          sctx.lc_ctrl.ps_clip_c_o, sctx.lc_ctrl.ps_clip_c_e, sctx.lc_ctrl.lr_mult);
    }
    const auto& ecfg = ekspring_->config();
    const bool need_ekspring_log_abs =
        single_state &&
        (ecfg.adaptive_fs_tr ||
         (ecfg.use_geodesic &&
          (ecfg.geodesic_self_curvature || ecfg.geodesic_compare_tangent ||
           ecfg.geodesic_full_batch_vjp ||
           ecfg.geodesic_guard.min_ess > 0.0 || ecfg.geodesic_guard.max_defect > 0.0)));
    // Force a covariance batch when eigenbases are missing (same-optimizer checkpoint restore does
    // not serialize Kronecker EMAs), so `update_eigenbases()` never runs on all-zero factors.
    // Skip `DeviceKfacStats` entirely when `centered_marginal_kfac` builds curvature from `d_sub_O_`.
    const bool need_cov = !ecfg.centered_marginal_kfac &&
                          (ecfg.should_update_cov(ekspring_->step_count()) ||
                           !ekspring_->curvature().eigenbases_ready());
    const std::size_t r = std::min<std::size_t>(B, std::max<std::size_t>(1, ecfg.subsample_size));
    const std::uint64_t base_seed = opts_.seed + static_cast<std::uint64_t>(step_idx);

    std::size_t r_oos = 0;
    const T* d_sub_R_eval = d_R_.data();
    std::vector<std::size_t> mgpu_sub_counts;
    std::vector<std::size_t> mgpu_oos_counts;
    std::vector<const T*> mgpu_sub_R_ptrs;
    std::vector<const T*> mgpu_oos_R_ptrs;

    if (multi_gpu_active()) {
      const bool is_resamp = use_is_weights || sctx.smc_weights_active;
      std::vector<std::size_t> sub_idx;
      std::vector<std::size_t> oos_idx;
      if (is_resamp) {
        core::PCG64 sub_rng = core::PCG64::for_walker(
            base_seed, static_cast<std::uint64_t>(ekspring_->step_count()), 0xE459ULL);
        if ((ecfg.use_oos_trust_region || ecfg.geodesic_oos_guard) && B > r) {
          const std::size_t oos_target =
              (ecfg.oos_subsample_size > 0) ? ecfg.oos_subsample_size : r;
          r_oos = std::min(oos_target, B - r);
          if (d_oos_idx_.size() < r_oos) d_oos_idx_.resize(r_oos, false, ctx_.stream());
        }
        const double u0 = sub_rng.uniform_01();
        detail::systematic_resample_indices_cuda(
            ctx_, B, r, d_w_f64_active, u0, d_sub_idx_.data());
        sub_idx.resize(r);
        d_sub_idx_.download(sub_idx.data(), r, ctx_.stream());
        if (r_oos > 0) {
          const double u_oos = std::fmod(u0 + 0.5, 1.0);
          detail::systematic_resample_indices_cuda(
              ctx_, B, r_oos, d_w_f64_active, u_oos, d_oos_idx_.data());
          oos_idx.resize(r_oos);
          d_oos_idx_.download(oos_idx.data(), r_oos, ctx_.stream());
        }
        ctx_.synchronize();
      } else if (r < B) {
        sub_idx.resize(r);
        if (ecfg.subsample_mode == ferminet::opt::SubsampleMode::JitteredStratified) {
          core::PCG64 sub_rng = core::PCG64::for_walker(
              base_seed, static_cast<std::uint64_t>(ekspring_->step_count()), 0xE459ULL);
          for (std::size_t i = 0; i < r; ++i) {
            const std::size_t s0 = (i * B) / r;
            const std::size_t s1 = std::max(s0 + 1, ((i + 1) * B) / r);
            sub_idx[i] = s0 + static_cast<std::size_t>(sub_rng.bounded_u64(s1 - s0));
          }
        } else {
          const std::size_t offset = (static_cast<std::size_t>(ekspring_->step_count()) * r) % B;
          for (std::size_t i = 0; i < r; ++i) sub_idx[i] = (offset + i) % B;
        }
        if ((ecfg.use_oos_trust_region || ecfg.geodesic_oos_guard) && B > r) {
          const std::size_t oos_target =
              (ecfg.oos_subsample_size > 0) ? ecfg.oos_subsample_size : r;
          r_oos = std::min(oos_target, B - r);
          oos_idx.reserve(r_oos);
          if (ecfg.subsample_mode == ferminet::opt::SubsampleMode::JitteredStratified &&
              r_oos == r && B >= 2 * r) {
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
          } else if (ecfg.subsample_mode == ferminet::opt::SubsampleMode::Contiguous &&
                     B >= r + r_oos) {
            const std::size_t offset =
                ((static_cast<std::size_t>(ekspring_->step_count()) * r) + r) % B;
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
                oos_idx.push_back(
                    comp[s0 + static_cast<std::size_t>(oos_rng.bounded_u64(s1 - s0))]);
              }
            }
          }
        }
      }
      eval_subsample_vjp_parallel(r, r_oos, need_cov, is_resamp, sub_idx, oos_idx, mgpu_sub_counts,
                                  mgpu_oos_counts, mgpu_sub_R_ptrs, mgpu_oos_R_ptrs);
    } else if (use_is_weights || sctx.smc_weights_active) {
      // Exact full-batch importance-reweighted gradient + on-device systematic importance
      // resampling for Born-unbiased Woodbury subspace `d_sub_O_` and OOS walkers `d_oos_R_`:
      wf_->eval_param_grad_batch(ctx_, B, d_R_.data(), d_grad_weights_.data(), d_grad_.data(),
                                 nullptr, need_cov ? &kfac_stats_ : nullptr);
      core::PCG64 sub_rng = core::PCG64::for_walker(
          base_seed, static_cast<std::uint64_t>(ekspring_->step_count()), 0xE459ULL);
      if ((ecfg.use_oos_trust_region || ecfg.geodesic_oos_guard) && B > r) {
        const std::size_t oos_target =
            (ecfg.oos_subsample_size > 0) ? ecfg.oos_subsample_size : r;
        r_oos = std::min(oos_target, B - r);
        if (d_oos_idx_.size() < r_oos) d_oos_idx_.resize(r_oos, false, ctx_.stream());
        if (d_oos_R_.size() < r_oos * D) d_oos_R_.resize(r_oos * D, false, ctx_.stream());
      }
      if (sctx.pt_active_this_step) {
        detail::pt_stratified_subsample_indices_cuda(
            ctx_, B, sctx.pt_L, r, d_w_f64_active, sub_rng.next_u64(), d_sub_idx_.data(),
            r_oos, (r_oos > 0) ? d_oos_idx_.data() : nullptr);
      } else {
        const double u0 = sub_rng.uniform_01();
        detail::systematic_resample_indices_cuda(
            ctx_, B, r, d_w_f64_active, u0, d_sub_idx_.data());
        if (r_oos > 0) {
          const double u_oos = std::fmod(u0 + 0.5, 1.0);
          detail::systematic_resample_indices_cuda(
              ctx_, B, r_oos, d_w_f64_active, u_oos, d_oos_idx_.data());
        }
      }
      detail::gather_walker_rows_cuda<T>(ctx_, r, D, d_R_.data(), d_sub_idx_.data(), d_sub_R_.data());
      d_sub_R_eval = d_sub_R_.data();
      if (r_oos > 0) {
        detail::gather_walker_rows_cuda<T>(ctx_, r_oos, D, d_R_.data(), d_oos_idx_.data(),
                                           d_oos_R_.data());
      }
      wf_->eval_param_grad_batch(ctx_, r, d_sub_R_.data(), nullptr, nullptr, d_sub_O_.data());
    } else if (r >= B) {
      // Exact single-pass VJP when `r == B`: identity subsample order eliminates 2nd VJP & gather!
      wf_->eval_param_grad_batch(ctx_, B, d_R_.data(), d_grad_weights_.data(), d_grad_.data(),
                                 d_sub_O_.data(), need_cov ? &kfac_stats_ : nullptr);
    } else {
      std::vector<std::size_t> sub_idx(r);
      if (ecfg.subsample_mode == ferminet::opt::SubsampleMode::JitteredStratified) {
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

      std::vector<std::size_t> oos_idx;
      if ((ecfg.use_oos_trust_region || ecfg.geodesic_oos_guard) && B > r) {
        const std::size_t oos_target =
            (ecfg.oos_subsample_size > 0) ? ecfg.oos_subsample_size : r;
        r_oos = std::min(oos_target, B - r);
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
      }

      const auto split_env = []() -> int {
        const char* v = std::getenv("FERMINET_TRAINER_SPLIT_VJP");
        if (!v || !*v) return -1;
        return std::atoi(v);
      }();
      bool use_split = (split_env == 1) || (split_env < 0 && 2 * r >= B);
      std::vector<std::size_t> rem_idx;
      if (use_split) {
        std::vector<std::uint8_t> is_sub(B, 0);
        for (std::size_t w : sub_idx) is_sub[w] = 1;
        rem_idx.reserve(B - r);
        for (std::size_t w = 0; w < B; ++w) {
          if (!is_sub[w]) rem_idx.push_back(w);
        }
        if (rem_idx.size() != B - r) use_split = false;
      }

      const std::size_t n_rem = use_split ? rem_idx.size() : 0;
      const std::size_t idx_need = r + n_rem + r_oos;
      if (h_idx_pinned_.size() < idx_need) h_idx_pinned_.resize(idx_need);
      std::size_t* h_stage = h_idx_pinned_.data();
      std::copy(sub_idx.begin(), sub_idx.end(), h_stage);
      if (use_split) std::copy(rem_idx.begin(), rem_idx.end(), h_stage + r);
      if (r_oos > 0) std::copy(oos_idx.begin(), oos_idx.end(), h_stage + r + n_rem);

      d_sub_idx_.upload(h_stage, r, ctx_.stream());
      detail::gather_walker_rows_cuda<T>(ctx_, r, D, d_R_.data(), d_sub_idx_.data(), d_sub_R_.data());
      d_sub_R_eval = d_sub_R_.data();

      if (r_oos > 0) {
        if (d_oos_idx_.size() < r_oos) d_oos_idx_.resize(r_oos, false, ctx_.stream());
        if (d_oos_R_.size() < r_oos * D) d_oos_R_.resize(r_oos * D, false, ctx_.stream());
        d_oos_idx_.upload(h_stage + r + n_rem, r_oos, ctx_.stream());
        detail::gather_walker_rows_cuda<T>(ctx_, r_oos, D, d_R_.data(), d_oos_idx_.data(),
                                           d_oos_R_.data());
      }

      if (use_split) {
        if (d_rem_idx_.size() < n_rem) d_rem_idx_.resize(n_rem, false, ctx_.stream());
        if (d_rem_R_.size() < n_rem * D) d_rem_R_.resize(n_rem * D, false, ctx_.stream());
        if (d_sub_w_.size() < r) d_sub_w_.resize(r, false, ctx_.stream());
        if (d_rem_w_.size() < n_rem) d_rem_w_.resize(n_rem, false, ctx_.stream());
        if (d_grad_rem_.size() < P) d_grad_rem_.resize(P, false, ctx_.stream());
        if (need_cov) {
          if (kfac_stats_sub_.empty()) kfac_stats_sub_.init(wf_->param_blocks());
          if (kfac_stats_rem_.empty()) kfac_stats_rem_.init(wf_->param_blocks());
        }
        d_rem_idx_.upload(h_stage + r, n_rem, ctx_.stream());
        detail::gather_walker_rows_cuda<T>(ctx_, n_rem, D, d_R_.data(), d_rem_idx_.data(),
                                           d_rem_R_.data());
        detail::gather_walker_rows_cuda<T>(ctx_, r, 1, d_grad_weights_.data(), d_sub_idx_.data(),
                                           d_sub_w_.data());
        detail::gather_walker_rows_cuda<T>(ctx_, n_rem, 1, d_grad_weights_.data(),
                                           d_rem_idx_.data(), d_rem_w_.data());
        wf_->eval_param_grad_batch(ctx_, r, d_sub_R_.data(), d_sub_w_.data(), d_grad_.data(),
                                   d_sub_O_.data(), need_cov ? &kfac_stats_sub_ : nullptr);
        wf_->eval_param_grad_batch(ctx_, n_rem, d_rem_R_.data(), d_rem_w_.data(),
                                   d_grad_rem_.data(), nullptr,
                                   need_cov ? &kfac_stats_rem_ : nullptr);
        blas::axpy<T>(ctx_, P, T(1), d_grad_rem_.data(), d_grad_.data());
        if (need_cov) {
          detail::combine_kfac_stats_cuda<T>(
              ctx_, static_cast<double>(r) / static_cast<double>(B), kfac_stats_sub_,
              static_cast<double>(n_rem) / static_cast<double>(B), kfac_stats_rem_, kfac_stats_);
        }
      } else {
        wf_->eval_param_grad_batch(ctx_, B, d_R_.data(), d_grad_weights_.data(), d_grad_.data(),
                                   nullptr, need_cov ? &kfac_stats_ : nullptr);
        wf_->eval_param_grad_batch(ctx_, r, d_sub_R_.data(), nullptr, nullptr, d_sub_O_.data());
      }
    }

    const auto kfac_inputs =
        need_cov ? make_kfac_inputs<T>(kfac_stats_) : std::vector<opt::GpuKfacBlockInput<T>>{};

    GpuWavefunction<T>* wf_mut = wf_.get();
    auto make_multi_log_psi_fn =
        [wf_mut, P](const T* d_R_eval, std::size_t n_eval) -> opt::GpuLogPsiMultiParamsFn<T> {
      return [wf_mut, d_R_eval, n_eval, P](CudaContext& c, std::size_t num_pts,
                                           const T* const* d_params_list,
                                           T* const* d_log_abs_list) {
        if (num_pts == 0) return;
        DeviceArenaScope scope(c.arena());
        T* d_sign_tmp = c.arena().alloc<T>(n_eval);
        T* d_wf_p = wf_mut->d_params();
        bool any_diff = false;
        for (std::size_t k = 0; k < num_pts; ++k) {
          if (d_params_list[k] != d_wf_p) {
            any_diff = true;
            break;
          }
        }
        T* d_saved = nullptr;
        if (any_diff) {
          d_saved = c.arena().alloc<T>(P);
          FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_saved, d_wf_p, P * sizeof(T),
                                              cudaMemcpyDeviceToDevice, c.stream()));
        }
        struct RestoreGuard {
          T* dst = nullptr;
          const T* src = nullptr;
          std::size_t bytes = 0;
          cudaStream_t stream = nullptr;
          bool active = false;
          ~RestoreGuard() noexcept {
            if (active && dst != nullptr && src != nullptr && bytes > 0) {
              (void)cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToDevice, stream);
            }
          }
        } guard{d_wf_p, d_saved, P * sizeof(T), c.stream(), any_diff};
        for (std::size_t k = 0; k < num_pts; ++k) {
          if (d_params_list[k] != d_wf_p) {
            FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_wf_p, d_params_list[k], P * sizeof(T),
                                                cudaMemcpyDeviceToDevice, c.stream()));
          } else if (any_diff && k > 0) {
            FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_wf_p, d_saved, P * sizeof(T),
                                                cudaMemcpyDeviceToDevice, c.stream()));
          }
          wf_mut->eval_log_psi_batch(c, n_eval, d_R_eval, d_sign_tmp, d_log_abs_list[k]);
        }
        if (any_diff) {
          guard.active = false;
          FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_wf_p, d_saved, P * sizeof(T),
                                              cudaMemcpyDeviceToDevice, c.stream()));
        }
      };
    };

    DeviceArenaScope hooks_scope(ctx_.arena());
    opt::EkSpringStepHooks<T> hooks{};
    if (use_ek_ps_clip_e) {
      if (r >= B && !use_is_weights) {
        hooks.d_sub_local_energy = d_opt_energy;
      } else {
        T* d_el_sub = ctx_.arena().alloc<T>(r);
        detail::gather_walker_rows_cuda<T>(ctx_, r, 1, d_opt_energy, d_sub_idx_.data(),
                                           d_el_sub);
        hooks.d_sub_local_energy = d_el_sub;
      }
    }
    if (r_oos > 0) {
      hooks.oos_multi_fn = multi_gpu_active()
                               ? make_multi_log_psi_fn_mgpu(mgpu_oos_R_ptrs, mgpu_oos_counts)
                               : make_multi_log_psi_fn(d_oos_R_.data(), r_oos);
      if (need_ekspring_log_abs && (ecfg.geodesic_oos_guard || ecfg.adaptive_fs_tr)) {
        T* d_lp_oos0 = ctx_.arena().alloc<T>(r_oos);
        detail::gather_walker_rows_cuda<T>(ctx_, r_oos, 1, d_log_abs_.data(), d_oos_idx_.data(),
                                           d_lp_oos0);
        hooks.d_log_abs_oos0 = d_lp_oos0;
      }
    }
    const std::int64_t min_geo_step =
        ecfg.geodesic_self_curvature ? std::max<std::int64_t>(ecfg.geodesic_warmup_steps, 0)
                                     : std::max<std::int64_t>(ecfg.geodesic_warmup_steps, 1);
    const bool geo_active = ecfg.use_geodesic && (ekspring_->step_count() >= min_geo_step);
    if (geo_active || ecfg.adaptive_fs_tr) {
      hooks.sub_multi_fn = multi_gpu_active()
                               ? make_multi_log_psi_fn_mgpu(mgpu_sub_R_ptrs, mgpu_sub_counts)
                               : make_multi_log_psi_fn(d_sub_R_eval, r);
      if (need_ekspring_log_abs) {
        if (r >= B && !use_is_weights) {
          hooks.d_log_abs_sub0 = d_log_abs_.data();
        } else {
          T* d_lp_sub0 = ctx_.arena().alloc<T>(r);
          detail::gather_walker_rows_cuda<T>(ctx_, r, 1, d_log_abs_.data(), d_sub_idx_.data(),
                                             d_lp_sub0);
          hooks.d_log_abs_sub0 = d_lp_sub0;
        }
      }
    }
    if (geo_active && ecfg.geodesic_full_batch_vjp && B > 0) {
      const std::size_t b_geo =
          (ecfg.geodesic_vjp_batch_size > 0)
              ? std::min<std::size_t>(B, ecfg.geodesic_vjp_batch_size)
              : B;
      hooks.geo_vjp_walkers = b_geo;
      if (multi_gpu_active()) {
        const int G = num_devices();
        const WalkerPartition geo_part = partition_walkers(b_geo, static_cast<std::size_t>(G));
        std::vector<const T*> geo_R_ptrs(static_cast<std::size_t>(G), nullptr);
        std::vector<std::size_t> geo_counts(static_cast<std::size_t>(G), 0);
        std::size_t assigned_geo = 0;
        for (int g = 0; g < G; ++g) {
          const std::size_t gu = static_cast<std::size_t>(g);
          geo_counts[gu] = std::min(geo_part.counts[gu], walker_partition_.counts[gu]);
          assigned_geo += geo_counts[gu];
        }
        if (assigned_geo < b_geo) {
          std::size_t rem_geo = b_geo - assigned_geo;
          for (int g = 0; g < G && rem_geo > 0; ++g) {
            const std::size_t gu = static_cast<std::size_t>(g);
            const std::size_t cap = walker_partition_.counts[gu] - geo_counts[gu];
            const std::size_t add = std::min(rem_geo, cap);
            geo_counts[gu] += add;
            rem_geo -= add;
          }
        }
        for (int g = 0; g < G; ++g) {
          const std::size_t gu = static_cast<std::size_t>(g);
          geo_R_ptrs[gu] = (geo_counts[gu] > 0) ? rank_d_R(g) : nullptr;
        }
        if (need_ekspring_log_abs) {
          if (geo_counts == walker_partition_.counts) {
            hooks.d_log_abs_geo0 = d_log_abs_.data();
          } else {
            T* d_lp_geo0 = ctx_.arena().alloc<T>(b_geo);
            std::size_t dst_off = 0;
            for (int g = 0; g < G; ++g) {
              const std::size_t gu = static_cast<std::size_t>(g);
              const std::size_t cg = geo_counts[gu];
              if (cg > 0) {
                FERMINET_CUDA_CHECK(cudaMemcpyAsync(
                    d_lp_geo0 + dst_off, d_log_abs_.data() + walker_partition_.offsets[gu],
                    cg * sizeof(T), cudaMemcpyDeviceToDevice, ctx_.stream()));
                dst_off += cg;
              }
            }
            hooks.d_log_abs_geo0 = d_lp_geo0;
          }
        } else {
          hooks.d_log_abs_geo0 = nullptr;
        }
        hooks.geo_vjp_multi_fn = make_multi_log_psi_fn_mgpu(geo_R_ptrs, geo_counts);
        hooks.geo_vjp_grad_fn = [this, geo_counts, P](CudaContext&, const T* d_w_geo, T* d_g_out) {
          const int G = num_devices();
          std::vector<T*> w_dsts(static_cast<std::size_t>(G), nullptr);
          w_dsts[0] = (geo_counts[0] > 0) ? const_cast<T*>(d_w_geo) : nullptr;
          for (int g = 1; g < G; ++g) {
            const std::size_t gu = static_cast<std::size_t>(g);
            const std::size_t cg = geo_counts[gu];
            if (cg > 0) {
              auto& sh = *shards_[gu - 1];
              sh.ctx->bind_device();
              if (sh.d_tmp_w.size() < cg) sh.d_tmp_w.resize(cg, false, sh.ctx->stream());
              w_dsts[gu] = sh.d_tmp_w.data();
            }
          }
          ctx_.bind_device();
          comm_->scatter_rows_from_leader(shard_ctxs_, d_w_geo, geo_counts, 1, w_dsts);
          worker_pool_->parallel_for([&](int g) {
            const std::size_t gu = static_cast<std::size_t>(g);
            auto& cg = rank_ctx(g);
            cg.bind_device();
            const std::size_t cnt = geo_counts[gu];
            T* d_g_g = (g == 0) ? d_g_out : shards_[gu - 1]->d_grad.data();
            if (cnt == 0) {
              if (P > 0) FERMINET_CUDA_CHECK(cudaMemsetAsync(d_g_g, 0, P * sizeof(T), cg.stream()));
              return;
            }
            const T* d_w_g = (g == 0) ? d_w_geo : shards_[gu - 1]->d_tmp_w.data();
            rank_wf(g).eval_param_grad_batch(cg, cnt, rank_d_R(g), d_w_g, d_g_g);
          });
          std::vector<const T*> g_srcs(static_cast<std::size_t>(G), nullptr);
          g_srcs[0] = d_g_out;
          for (int g = 1; g < G; ++g) {
            g_srcs[static_cast<std::size_t>(g)] =
                shards_[static_cast<std::size_t>(g - 1)]->d_grad.data();
          }
          comm_->allreduce_sum_to_leader(shard_ctxs_, g_srcs, d_g_out, P);
        };
      } else {
        hooks.d_log_abs_geo0 = need_ekspring_log_abs ? d_log_abs_.data() : nullptr;
        hooks.geo_vjp_multi_fn = make_multi_log_psi_fn(d_R_.data(), b_geo);
        const T* d_R_ptr = d_R_.data();
        hooks.geo_vjp_grad_fn = [wf_mut, d_R_ptr, b_geo](CudaContext& c, const T* d_w,
                                                         T* d_g_out) {
          wf_mut->eval_param_grad_batch(c, b_geo, d_R_ptr, d_w, d_g_out);
        };
      }
    }

    auto scores = d_sub_O_.matrix_view(r, P);
    const auto reuse_env = []() -> int {
      const char* v = std::getenv("FERMINET_EKSPRING_REUSE_SCORES");
      if (!v || !*v) return -1;
      return std::atoi(v);
    }();
    bool want_reuse_scores = false;
    if (reuse_env >= 0) {
      want_reuse_scores = (reuse_env != 0);
    } else {
      const bool large_f64_nf =
          base_wf_ == wf_ &&
          (dynamic_cast<GpuNodusFormer<double>*>(wf_.get()) != nullptr ||
           dynamic_cast<GpuFirNodusFormer<double>*>(wf_.get()) != nullptr) &&
          sys_.num_electrons() > 108;
      const std::size_t score_bytes = r * P * sizeof(T);
      const std::size_t avail_vram =
          ctx_.free_and_total_vram().first + ctx_.arena().reusable_bytes();
      const bool tight_vram = (score_bytes > 0) && (avail_vram < 3ULL * score_bytes);
      want_reuse_scores = large_f64_nf || tight_vram;
    }
    if (want_reuse_scores) {
      hooks.reusable_subsample_scores = scores;
    }

    const bool do_slm = (inner_m == 0) && second_order_ && second_order_->should_run_slm(t_);
    const bool do_cs =
        (inner_m == 0) && second_order_ && !do_slm && second_order_->should_run_cs_tr(t_);
    if (second_order_ && second_order_->cs_tr_enabled()) {
      ekspring_->set_dynamic_overrides(
          second_order_->current_lambda(ekspring_->current_base_damping(lstats.clipped_energy_var)),
          second_order_->current_nc(ekspring_->current_base_nc()));
    }

    const double ek_energy_mean = use_ek_ps_clip_e ? ps_base_mean : lstats.energy_mean;
    if (do_cs || do_slm) {
      ran_second_order_step = true;
      DeviceArenaScope so_scope(ctx_.arena());
      const T* d_R_ptr = d_R_.data();
      const GpuLocalEnergy<T>* ham_ptr = ham_.get();
      const auto& jet_ref = jet_fn_;
      const auto& lp_ref = log_psi_fn_;
      const auto& se_ref = se_fn_;
      const std::uint64_t e_seed = opts_.seed ^ 0xE1E1ULL;
      const bool with_pen = single_state && has_local_penalties();
      GpuSymmetryPenalty<T>* sp_ptr = symm_penalty_.get();
      GpuS2Evaluator<T>* s2_ptr = s2_eval_.get();
      GpuCoreHoleProjector<T>* ch_ptr = core_hole_eval_.get();
      const double spin_e = cfg_.optim.spin_energy;
      const double ch_lam = ch_ptr ? core_hole_schedule_.value(t_) : 0.0;
      const std::uint64_t sp_seed = opts_.seed ^ 0x5757ULL;
      const std::uint64_t ch_seed = opts_.seed ^ 0x0C0EULL;

      opt::SecondOrderLogPsiMultiFn<T> so_lp = make_multi_log_psi_fn(d_R_ptr, B);
      opt::SecondOrderEnergyMultiFn<T> so_en =
          [wf_mut, ham_ptr, d_R_ptr, B, P, &jet_ref, &lp_ref, &se_ref, e_seed, step_idx,
           with_pen, sp_ptr, s2_ptr, ch_ptr, spin_e, ch_lam, sp_seed, ch_seed](
              CudaContext& c, std::size_t num_pts, const T* const* d_p_list,
              T* const* d_E_list) {
            if (num_pts == 0) return;
            DeviceArenaScope sc(c.arena());
            T* d_wf_p = wf_mut->d_params();
            T* d_saved = c.arena().alloc<T>(P);
            T* d_s_tmp = with_pen ? c.arena().alloc<T>(B) : nullptr;
            T* d_l_tmp = with_pen ? c.arena().alloc<T>(B) : nullptr;
            double* d_ch_n = (with_pen && ch_ptr) ? c.arena().alloc<double>(B) : nullptr;
            double* d_ch_ex = (with_pen && ch_ptr) ? c.arena().alloc<double>(B) : nullptr;
            FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_saved, d_wf_p, P * sizeof(T),
                                                cudaMemcpyDeviceToDevice, c.stream()));
            struct Guard {
              T* dst; const T* src; std::size_t bytes; cudaStream_t s; bool on;
              ~Guard() noexcept {
                if (on) (void)cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToDevice, s);
              }
            } g{d_wf_p, d_saved, P * sizeof(T), c.stream(), true};
            for (std::size_t k = 0; k < num_pts; ++k) {
              FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_wf_p, d_p_list[k], P * sizeof(T),
                                                  cudaMemcpyDeviceToDevice, c.stream()));
              ham_ptr->eval_batch(c, B, d_R_ptr, jet_ref, lp_ref, e_seed, step_idx, d_E_list[k],
                                  d_s_tmp, d_l_tmp, nullptr, nullptr, se_ref);
              if (with_pen) {
                if (sp_ptr) {
                  sp_ptr->eval_batch(c, *wf_mut, B, d_R_ptr, d_s_tmp, d_l_tmp, sp_seed, step_idx,
                                     nullptr, d_E_list[k]);
                }
                if (spin_e != 0.0 && s2_ptr) {
                  s2_ptr->eval_batch(c, *wf_mut, B, d_R_ptr, d_s_tmp, d_l_tmp, nullptr, spin_e,
                                     d_E_list[k]);
                }
                if (ch_ptr) {
                  ch_ptr->eval_batch(c, B, d_R_ptr, d_s_tmp, d_l_tmp, lp_ref, ch_seed, step_idx,
                                     ch_lam, d_ch_n, nullptr, d_ch_ex, d_E_list[k], nullptr,
                                     se_ref);
                }
              }
            }
            g.on = false;
            FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_wf_p, d_saved, P * sizeof(T),
                                                cudaMemcpyDeviceToDevice, c.stream()));
          };

      if (do_cs) {
        const auto specs = second_order_->build_cs_tr_specs(
            ekspring_->current_base_damping(lstats.clipped_energy_var),
            ekspring_->current_base_nc());
        const std::size_t M = specs.size();
        T* d_deltas_buf = ctx_.arena().alloc<T>(M * P);
        T* d_vels_buf = ctx_.arena().alloc<T>(M * P);
        std::vector<T*> d_deltas(M), d_vels(M);
        std::vector<const T*> d_deltas_c(M);
        for (std::size_t m = 0; m < M; ++m) {
          d_deltas[m] = d_deltas_buf + m * P;
          d_deltas_c[m] = d_deltas[m];
          d_vels[m] = d_vels_buf + m * P;
        }
        const auto cands = ekspring_->prepare_and_generate_candidates(
            ctx_, wf_->d_params(), d_grad_.data(), scores, kfac_inputs, B, ek_energy_mean,
            lstats.clipped_energy_var, specs, d_deltas.data(), d_vels.data(), nullptr,
            hooks.d_sub_local_energy);
        const auto dec = second_order_->evaluate_and_decide_cs_tr(
            ctx_, B, P, wf_->d_params(), d_log_abs_.data(), d_opt_energy, d_w_active,
            d_deltas_c.data(), cands, so_lp, so_en);
        if (dec.accepted && dec.winner_idx >= 0) {
          const std::size_t wi = static_cast<std::size_t>(dec.winner_idx);
          ekspring_->commit_candidate(ctx_, wf_->d_params(), d_deltas[wi], d_vels[wi]);
          sctx.st.opt = cands[wi].stats;
          sctx.st.opt.norm_constraint = dec.new_nc;
        } else {
          ekspring_->reject_step(ctx_);
          sctx.st.opt = cands[M / 2].stats;
          sctx.st.opt.step_norm = 0.0;
          sctx.st.opt.nan_rolled_back = false;
          sctx.st.opt.damping = dec.new_lambda;
          sctx.st.opt.norm_constraint = dec.new_nc;
        }
        ekspring_->set_dynamic_overrides(dec.new_lambda, dec.new_nc);
      } else {
        // SLM step on EK-SPRING / Adam-EK-SPRING (uses zero-VRAM 2-pt centered FD of `log|Psi|`):
        const double ref_lam = second_order_->current_lambda(
            ekspring_->current_base_damping(lstats.clipped_energy_var));
        const double ref_nc = second_order_->current_nc(ekspring_->current_base_nc());
        const bool need_fb_cand = (opt_type_ != "adam_ekspring");
        const auto specs = second_order_->build_slm_basis_specs(ref_lam, ref_nc, need_fb_cand);
        const std::size_t M = specs.size();
        const std::size_t n_md = need_fb_cand ? (M - 1) : M;
        T* d_deltas_buf = ctx_.arena().alloc<T>(M * P);
        T* d_vel_fb = need_fb_cand ? ctx_.arena().alloc<T>(P) : nullptr;
        T* d_precond_grad = ctx_.arena().alloc<T>(P);
        T* d_slm_delta = ctx_.arena().alloc<T>(P);
        std::vector<T*> d_deltas(M), d_vels(M, nullptr);
        for (std::size_t m = 0; m < M; ++m) d_deltas[m] = d_deltas_buf + m * P;
        if (need_fb_cand) d_vels[n_md] = d_vel_fb;

        const auto cands = ekspring_->prepare_and_generate_candidates(
            ctx_, wf_->d_params(), d_grad_.data(), scores, kfac_inputs, B, ek_energy_mean,
            lstats.clipped_energy_var, specs, d_deltas.data(), d_vels.data(), d_precond_grad,
            hooks.d_sub_local_energy);

        std::vector<const T*> basis_vecs;
        basis_vecs.reserve(n_md + 2);
        for (std::size_t m = 0; m < n_md; ++m) {
          if (cands[m].valid) basis_vecs.push_back(d_deltas[m]);
        }
        basis_vecs.push_back(ekspring_->d_velocity_ptr());
        basis_vecs.push_back(d_precond_grad);

        const auto slm_dec = second_order_->run_slm_step(
            ctx_, B, P, wf_->d_params(), d_log_abs_.data(), d_opt_energy, d_w_active,
            basis_vecs, so_lp, so_en, opt::SecondOrderApplyOBarBasisFn<T>{}, d_slm_delta);

        if (slm_dec.accepted) {
          ekspring_->commit_candidate(ctx_, wf_->d_params(), d_slm_delta, nullptr,
                                      /*velocity_damp_if_null=*/0.5);
          sctx.st.opt = need_fb_cand ? cands[n_md].stats : cands[0].stats;
          sctx.st.opt.damping = slm_dec.a_diag_used;
          sctx.st.opt.step_norm = slm_dec.alpha_norm;
          sctx.st.opt.fs_norm_sq = slm_dec.alpha_norm * slm_dec.alpha_norm;
          sctx.st.opt.nan_rolled_back = false;
        } else if (!need_fb_cand) {
          // `prepare_and_generate_candidates` already updated KFAC covariance EMA for this batch;
          // pass empty `kfac_inputs` so `step_progressive_adam` does not double-count it.
          sctx.st.opt = ekspring_->step_progressive_adam(
              ctx_, wf_->d_params(), d_grad_.data(), scores,
              std::vector<opt::GpuKfacBlockInput<T>>{}, B, lstats.energy_mean,
              lstats.clipped_energy_var, cfg_.optim.adam_ekspring,
              /*skip_eigen_refresh=*/true, r_oos, opt::GpuLogPsiAtParamsFn<T>{}, hooks);
        } else if (cands[n_md].valid) {
          ekspring_->commit_candidate(ctx_, wf_->d_params(), d_deltas[n_md], d_vel_fb);
          sctx.st.opt = cands[n_md].stats;
        } else {
          ekspring_->reject_step(ctx_);
          sctx.st.opt = cands[n_md].stats;
          sctx.st.opt.nan_rolled_back = true;
        }
      }
    } else if (opt_type_ == "adam_ekspring") {
      sctx.st.opt = ekspring_->step_progressive_adam(
          ctx_, wf_->d_params(), d_grad_.data(), scores, kfac_inputs, B,
          lstats.energy_mean, lstats.clipped_energy_var, cfg_.optim.adam_ekspring,
          /*skip_eigen_refresh=*/false, r_oos, opt::GpuLogPsiAtParamsFn<T>{}, hooks);
    } else {
      sctx.st.opt = ekspring_->step_from_subsample(
          ctx_, wf_->d_params(), d_grad_.data(), scores, kfac_inputs, B,
          ek_energy_mean, lstats.clipped_energy_var,
          /*skip_eigen_refresh=*/false, /*d_O_oos_r_x_p=*/{}, r_oos,
          opt::GpuLogPsiAtParamsFn<T>{}, opt::GpuLogPsiAtParamsFn<T>{}, hooks);
    }
    broadcast_params_to_shards();
    invalidate_all_sampler_caches();
  }
}

template <typename T>
void GpuTrainer<T>::step_finalize_and_log_phase(StepPhaseContext& sctx) {
  const auto& lcfg = cfg_.optim.landscape;

  const bool step_was_homotopy_deformed =
      sctx.lifecycle_active ? (sctx.lc_ctrl.phase == ferminet::opt::LifecyclePhase::Escape)
                       : homotopy_deformed_at_step(t_);
  sctx.st.step = t_;
  sctx.st.pmove = sctx.pmove;
  sctx.st.spin_pmove = sctx.spin_pmove;
  sctx.st.mcmc_width = mcmc_width();
  sctx.st.mcmc_time_ms = sctx.mcmc_ms;
  const bool opt_bad = sctx.st.opt.nan_rolled_back || !std::isfinite(sctx.st.opt.step_norm);
  sctx.st.finite = std::isfinite(sctx.st.energy) && std::isfinite(sctx.st.variance) && !opt_bad && !sctx.rolled_back;
  if (sctx.st.finite) ew_.update(sctx.st.energy);
  sctx.st.ewmean = ew_.mean;
  sctx.st.ewvar = ew_.variance;
  sgdr_end_step_update(sctx.st, sctx.rolled_back, step_was_homotopy_deformed);

  if (sctx.st.finite && !sctx.rolled_back && cfg_.optim.det_gauge_recenter_every > 0 &&
      ((t_ + 1) % cfg_.optim.det_gauge_recenter_every == 0) &&
      !spinor_wf_ && cfg_.system.states < 2) {
    if (auto* nf = dynamic_cast<GpuNodusFormer<T>*>(base_wf_.get())) {
      if (nf->config().use_det_weights && nf->determinants() > 1) {
        const bool hold_zero = (t_ < cfg_.optim.det_log_weight_warmup_steps);
        const auto plan = nf->recenter_det_gauge(ctx_, cfg_.optim.det_log_weight_floor, hold_zero,
                                                 cfg_.optim.det_log_weight_pull);
        if (plan.applied) {
          double max_log_s = 0.0;
          for (double sk : plan.s_k) {
            if (sk > 0.0 && std::isfinite(sk)) {
              max_log_s = std::max(max_log_s, std::abs(std::log(sk)));
            }
          }
          const bool flush_gauge = (max_log_s > cfg_.optim.det_gauge_flush_threshold);

          auto transport_kfac_curv = [&](opt::GpuKfacOptimizer<T>& curv, double* d_ekfac_diag_ema) {
            if (d_ekfac_diag_ema != nullptr) {
              // Scale `Diagonal` & scalar-per-det slices (`env_1e.pi`, `env_lr.pi`, `lowrank_v`)
              // of `d_ekfac_diag_ema` by `c_b^{-2}`, leaving joint-det Kronecker blocks untouched.
              nf->apply_det_gauge_to_buffer_f64(ctx_, d_ekfac_diag_ema, plan, /*mode=*/-3);
            }
            if (!(max_log_s > 1.0e-12)) return;

            const auto& nlay = nf->layout();
            const auto& ncfg = nf->config();
            const std::size_t K_det = ncfg.determinants;
            const std::size_t ne = sys_.num_electrons();
            const std::size_t rank = ncfg.lowrank_rank;
            const std::size_t d_g = ncfg.embed_dim;
            const std::size_t d_a = nlay.many_body_dim;
            if (K_det == 0 || ne == 0 || plan.s_k.size() != K_det) return;

            std::vector<double> inv_s(K_det, 1.0), inv_s2(K_det, 1.0);
            std::vector<double> inv_sqrt_s(K_det, 1.0), inv_sqrt_s2(K_det, 1.0);
            std::vector<double> inv_cbrt_s(K_det, 1.0), inv_cbrt_s2(K_det, 1.0);
            for (std::size_t k = 0; k < K_det; ++k) {
              const double sk =
                  (plan.s_k[k] > 0.0 && std::isfinite(plan.s_k[k])) ? plan.s_k[k] : 1.0;
              inv_s[k] = 1.0 / sk;
              inv_s2[k] = inv_s[k] * inv_s[k];
              inv_sqrt_s[k] = 1.0 / plan.sqrt_s_k[k];
              inv_sqrt_s2[k] = inv_sqrt_s[k] * inv_sqrt_s[k];
              inv_cbrt_s[k] = 1.0 / plan.cbrt_s_k[k];
              inv_cbrt_s2[k] = inv_cbrt_s[k] * inv_cbrt_s[k];
            }
            const auto& inv_orb1e_c = plan.scale_env_1e ? inv_sqrt_s : inv_s;
            const auto& inv_envlr_c2 = plan.scale_lr_heads ? inv_cbrt_s2 : inv_s2;
            const auto& inv_lr_c = plan.scale_env_lr ? inv_cbrt_s : inv_sqrt_s;
            const auto& inv_lr_c2 = plan.scale_env_lr ? inv_cbrt_s2 : inv_sqrt_s2;

            for (std::size_t ch = 0; ch < nlay.active_spin_counts.size(); ++ch) {
              if (plan.scale_env_1e && ch < nlay.env_1e_spec.channels.size()) {
                curv.rescale_diag_block_det_cols(ctx_, nlay.env_1e_spec.channels[ch].blk_pi,
                                                 nlay.env_1e_spec.natoms, K_det, ne,
                                                 inv_sqrt_s2.data());
              }
              if (ch < nlay.orbital_1e.size()) {
                const auto& o1 = nlay.orbital_1e[ch];
                const double rho_o1 = curv.rescale_kron_g_det_cols(
                    ctx_, o1.blk_idx, K_det, ne, inv_orb1e_c.data(), flush_gauge);
                if (d_ekfac_diag_ema != nullptr && rho_o1 != 1.0) {
                  opt::scale_f64_span_cuda(ctx_, d_ekfac_diag_ema + o1.off_w, d_g * K_det * ne,
                                           rho_o1);
                  if (o1.has_bias) {
                    opt::scale_f64_span_cuda(ctx_, d_ekfac_diag_ema + o1.off_b, K_det * ne,
                                             rho_o1);
                  }
                }
              }
              if (rank > 0) {
                if (plan.scale_env_lr && ch < nlay.env_lr_spec.channels.size()) {
                  curv.rescale_diag_block_det_cols(ctx_, nlay.env_lr_spec.channels[ch].blk_pi,
                                                   nlay.env_lr_spec.natoms, K_det, rank,
                                                   inv_envlr_c2.data());
                }
                if (plan.scale_lr_heads && ch < nlay.orbital_lr.size()) {
                  const auto& olr = nlay.orbital_lr[ch];
                  const double rho_olr = curv.rescale_kron_g_det_cols(
                      ctx_, olr.blk_idx, K_det, rank, inv_lr_c.data(), flush_gauge);
                  if (d_ekfac_diag_ema != nullptr && rho_olr != 1.0) {
                    opt::scale_f64_span_cuda(ctx_, d_ekfac_diag_ema + olr.off_w,
                                             d_a * K_det * rank, rho_olr);
                  }
                }
              }
            }
            if (rank > 0 && plan.scale_lr_heads) {
              if (!nlay.lowrank_v_kronecker) {
                curv.rescale_diag_block_det_cols(ctx_, nlay.blk_lowrank_v, 1, K_det, rank * ne,
                                                 inv_lr_c2.data());
              } else if (nlay.blk_lowrank_v_kron.size() == K_det) {
                for (std::size_t k = 0; k < K_det; ++k) {
                  const double c_lr_k = plan.scale_env_lr ? plan.cbrt_s_k[k] : plan.sqrt_s_k[k];
                  const double scale_p = (c_lr_k > 0.0) ? (plan.s_k[k] / c_lr_k) : 1.0;
                  curv.rescale_kron_block_scalars(ctx_, nlay.blk_lowrank_v_kron[k],
                                                  scale_p * scale_p, inv_s2[k], flush_gauge);
                }
              }
            }
            ctx_.synchronize();
          };

          if (ekspring_) {
            if (ekspring_->d_velocity() != nullptr) {
              nf->apply_det_gauge_to_buffer(ctx_, ekspring_->d_velocity(), plan, /*mode=*/2);
            }
            if (ekspring_->d_anchor_params() != nullptr) {
              nf->apply_det_gauge_to_buffer(ctx_, ekspring_->d_anchor_params(), plan, /*mode=*/1);
            }
            transport_kfac_curv(ekspring_->curvature(), ekspring_->d_ekfac_diag_ema());
            if (opt_type_ == "adam_ekspring") {
              if (ekspring_->d_prog_adam_mu() != nullptr) {
                nf->apply_det_gauge_to_buffer_f64(ctx_, ekspring_->d_prog_adam_mu(), plan, /*mode=*/2);
              }
              if (ekspring_->d_prog_adam_nu() != nullptr) {
                // Second moment `nu` of contravariant preconditioned steps scales as `c_b^2`.
                nf->apply_det_gauge_to_buffer_f64(ctx_, ekspring_->d_prog_adam_nu(), plan, /*mode=*/2);
                nf->apply_det_gauge_to_buffer_f64(ctx_, ekspring_->d_prog_adam_nu(), plan, /*mode=*/2);
              }
            }
            // Flush whitened RES ring & Round-2 history only when gauge scale drift exceeds the
            // configured deadzone `det_gauge_flush_threshold` (small drifts are handled by exact
            // `transport_kfac_curv` without invalidating eigenbases or discarding the H=16 Ring).
            if (flush_gauge) {
              ekspring_->curvature().invalidate_eigenbases();
              ekspring_->flush_history();
              ekspring_->flush_ring();
            }
          } else if (kspring_) {
            if (kspring_->d_velocity() != nullptr) {
              nf->apply_det_gauge_to_buffer(ctx_, kspring_->d_velocity(), plan, /*mode=*/2);
            }
            if (kspring_->d_anchor_params() != nullptr) {
              nf->apply_det_gauge_to_buffer(ctx_, kspring_->d_anchor_params(), plan, /*mode=*/1);
            }
            transport_kfac_curv(kspring_->curvature(), nullptr);
            if (flush_gauge) {
              kspring_->curvature().invalidate_eigenbases();
            }
          } else if (kfac_) {
            if (kfac_->d_velocity() != nullptr) {
              nf->apply_det_gauge_to_buffer(ctx_, kfac_->d_velocity(), plan, /*mode=*/2);
            }
            transport_kfac_curv(*kfac_, nullptr);
            if (flush_gauge) {
              kfac_->invalidate_eigenbases();
            }
          } else if (spring_) {
            if (spring_->d_velocity() != nullptr) {
              nf->apply_det_gauge_to_buffer(ctx_, spring_->d_velocity(), plan, /*mode=*/2);
            }
            if (spring_->d_anchor_params() != nullptr) {
              nf->apply_det_gauge_to_buffer(ctx_, spring_->d_anchor_params(), plan, /*mode=*/1);
            }
            if (spring_->d_diag_fisher_ema() != nullptr) {
              nf->apply_det_gauge_to_buffer_f64(ctx_, spring_->d_diag_fisher_ema(), plan, /*mode=*/-2);
            }
          } else if (adam_) {
            if (adam_->d_mu() != nullptr) {
              nf->apply_det_gauge_to_buffer_f64(ctx_, adam_->d_mu(), plan, /*mode=*/-1);
            }
            if (adam_->d_nu() != nullptr) {
              nf->apply_det_gauge_to_buffer_f64(ctx_, adam_->d_nu(), plan, /*mode=*/-2);
            }
          } else if (lamb_) {
            if (lamb_->d_mu() != nullptr) {
              nf->apply_det_gauge_to_buffer_f64(ctx_, lamb_->d_mu(), plan, /*mode=*/-1);
            }
            if (lamb_->d_nu() != nullptr) {
              nf->apply_det_gauge_to_buffer_f64(ctx_, lamb_->d_nu(), plan, /*mode=*/-2);
            }
          }
          if (ema_initialized_ && d_ema_params_.size() == sctx.P) {
            nf->apply_det_gauge_to_buffer_f64(ctx_, d_ema_params_.data(), plan, /*mode=*/1);
            ema_host_dirty_ = true;
          }
          broadcast_params_to_shards();
          invalidate_all_sampler_caches();
        }
      }
    }
  }

  if (sctx.st.finite && !sctx.rolled_back && opt_type_ != "none" &&
      cfg_.optim.det_mitosis_every > 0 &&
      ((t_ + 1) % cfg_.optim.det_mitosis_every == 0) &&
      (cfg_.optim.det_mitosis_stop_step == 0 || t_ < cfg_.optim.det_mitosis_stop_step) &&
      !spinor_wf_ && cfg_.system.states < 2) {
    if (auto* nf = dynamic_cast<GpuNodusFormer<T>*>(base_wf_.get())) {
      if (nf->config().use_det_weights && nf->determinants() > 1) {
        const std::uint64_t m_seed =
            opts_.seed ^ (static_cast<std::uint64_t>(t_ + 1) * 0x9e3779b97f4a7c15ULL);
        const auto mplan = nf->mitosis_dead_dets(
            ctx_, cfg_.optim.det_mitosis_min_prob, cfg_.optim.det_mitosis_noise,
            cfg_.optim.det_mitosis_max_per_event, m_seed);
        if (mplan.applied) {
          if (ekspring_) {
            if (ekspring_->d_velocity() != nullptr) {
              nf->apply_det_mitosis_to_buffer(ctx_, ekspring_->d_velocity(), mplan, /*mode=*/2);
            }
            if (ekspring_->d_anchor_params() != nullptr) {
              nf->apply_det_mitosis_to_buffer(ctx_, ekspring_->d_anchor_params(), mplan, /*mode=*/1);
            }
            if (opt_type_ == "adam_ekspring") {
              if (ekspring_->d_prog_adam_mu() != nullptr) {
                nf->apply_det_mitosis_to_buffer_f64(ctx_, ekspring_->d_prog_adam_mu(), mplan, /*mode=*/2);
              }
              if (ekspring_->d_prog_adam_nu() != nullptr) {
                nf->apply_det_mitosis_to_buffer_f64(ctx_, ekspring_->d_prog_adam_nu(), mplan, /*mode=*/4);
              }
            }
            if (ekspring_->d_ekfac_diag_ema() != nullptr) {
              nf->apply_det_mitosis_to_buffer_f64(ctx_, ekspring_->d_ekfac_diag_ema(), mplan, /*mode=*/3);
            }
            ekspring_->curvature().invalidate_eigenbases();
            ekspring_->flush_history();
            ekspring_->flush_ring();
          } else if (kspring_) {
            if (kspring_->d_velocity() != nullptr) {
              nf->apply_det_mitosis_to_buffer(ctx_, kspring_->d_velocity(), mplan, /*mode=*/2);
            }
            if (kspring_->d_anchor_params() != nullptr) {
              nf->apply_det_mitosis_to_buffer(ctx_, kspring_->d_anchor_params(), mplan, /*mode=*/1);
            }
            kspring_->curvature().invalidate_eigenbases();
          } else if (kfac_) {
            if (kfac_->d_velocity() != nullptr) {
              nf->apply_det_mitosis_to_buffer(ctx_, kfac_->d_velocity(), mplan, /*mode=*/2);
            }
            kfac_->invalidate_eigenbases();
          } else if (spring_) {
            if (spring_->d_velocity() != nullptr) {
              nf->apply_det_mitosis_to_buffer(ctx_, spring_->d_velocity(), mplan, /*mode=*/2);
            }
            if (spring_->d_anchor_params() != nullptr) {
              nf->apply_det_mitosis_to_buffer(ctx_, spring_->d_anchor_params(), mplan, /*mode=*/1);
            }
            if (spring_->d_diag_fisher_ema() != nullptr) {
              nf->apply_det_mitosis_to_buffer_f64(ctx_, spring_->d_diag_fisher_ema(), mplan, /*mode=*/4);
            }
          } else if (adam_) {
            if (adam_->d_mu() != nullptr) {
              nf->apply_det_mitosis_to_buffer_f64(ctx_, adam_->d_mu(), mplan, /*mode=*/2);
            }
            if (adam_->d_nu() != nullptr) {
              nf->apply_det_mitosis_to_buffer_f64(ctx_, adam_->d_nu(), mplan, /*mode=*/4);
            }
          } else if (lamb_) {
            if (lamb_->d_mu() != nullptr) {
              nf->apply_det_mitosis_to_buffer_f64(ctx_, lamb_->d_mu(), mplan, /*mode=*/2);
            }
            if (lamb_->d_nu() != nullptr) {
              nf->apply_det_mitosis_to_buffer_f64(ctx_, lamb_->d_nu(), mplan, /*mode=*/4);
            }
          }
          if (ema_initialized_ && d_ema_params_.size() == sctx.P) {
            nf->apply_det_mitosis_to_buffer_f64(ctx_, d_ema_params_.data(), mplan, /*mode=*/1);
            ema_host_dirty_ = true;
          }
          broadcast_params_to_shards();
          invalidate_all_sampler_caches();
          if (opts_.verbose) {
            std::printf("[det_mitosis step=%lld] revived %zu dead det(s):",
                        static_cast<long long>(t_ + 1), mplan.children.size());
            for (std::size_t i = 0; i < mplan.children.size(); ++i) {
              std::printf(" %zu->%zu", mplan.parents[i], mplan.children[i]);
            }
            std::printf("\n");
          }
        }
      }
    }
  }

  if (sctx.st.finite && !sctx.rolled_back && opt_type_ != "none" &&
      cfg_.optim.det_homeostat_floor < 0.0 &&
      (cfg_.optim.det_homeostat_stop_step == 0 || t_ < cfg_.optim.det_homeostat_stop_step) &&
      !spinor_wf_ && cfg_.system.states < 2) {
    if (auto* nf = dynamic_cast<GpuNodusFormer<T>*>(base_wf_.get())) {
      const std::size_t K = nf->determinants();
      if (nf->config().use_det_weights && K > 1) {
        std::size_t det_w_off = 0;
        bool found_det_w = false;
        for (const auto& blk : nf->param_blocks()) {
          if (blk.name == "det_log_weights" && blk.size == K) {
            det_w_off = blk.offset;
            found_det_w = true;
            break;
          }
        }
        if (found_det_w) {
          const auto diag = nf->det_diagnostics(ctx_);
          if (diag.num_walkers > 0 && diag.det_median_logdets.size() == K &&
              diag.det_log_weights.size() == K) {
            bool all_finite = true;
            double max_eff = -std::numeric_limits<double>::infinity();
            std::vector<double> alpha = diag.det_log_weights;
            for (std::size_t k = 0; k < K; ++k) {
              const double mk = diag.det_median_logdets[k];
              if (!std::isfinite(mk) || !std::isfinite(alpha[k])) {
                all_finite = false;
                break;
              }
              const double eff = alpha[k] + mk;
              if (eff > max_eff) max_eff = eff;
            }
            if (all_finite && std::isfinite(max_eff)) {
              const double floor = cfg_.optim.det_homeostat_floor;
              const double rate = cfg_.optim.det_homeostat_rate;
              const double max_step = cfg_.optim.det_homeostat_max_step;
              bool any_nudged = false;
              double sum_alpha = 0.0;
              std::vector<double> nudges(K, 0.0);
              for (std::size_t k = 0; k < K; ++k) {
                const double u_k = (alpha[k] + diag.det_median_logdets[k]) - max_eff;
                if (u_k < floor) {
                  nudges[k] = std::min(max_step, rate * (floor - u_k));
                  alpha[k] += nudges[k];
                  any_nudged = true;
                }
                sum_alpha += alpha[k];
              }
              const double mean_alpha = sum_alpha / static_cast<double>(K);
              if (any_nudged && std::isfinite(mean_alpha)) {
                std::vector<T> h_alpha(K);
                for (std::size_t k = 0; k < K; ++k) {
                  h_alpha[k] = static_cast<T>(alpha[k] - mean_alpha);
                }
                FERMINET_CUDA_CHECK(cudaMemcpyAsync(
                    nf->d_params() + det_w_off, h_alpha.data(), K * sizeof(T),
                    cudaMemcpyHostToDevice, ctx_.stream()));
                ctx_.synchronize();

                auto sync_anchor_homeostat = [&](T* d_anchor) {
                  if (d_anchor == nullptr) return;
                  std::vector<T> h_anc(K);
                  FERMINET_CUDA_CHECK(cudaMemcpyAsync(
                      h_anc.data(), d_anchor + det_w_off, K * sizeof(T),
                      cudaMemcpyDeviceToHost, ctx_.stream()));
                  ctx_.synchronize();
                  double s_anc = 0.0;
                  std::vector<double> anc_f64(K, 0.0);
                  for (std::size_t k = 0; k < K; ++k) {
                    anc_f64[k] = static_cast<double>(h_anc[k]) + nudges[k];
                    s_anc += anc_f64[k];
                  }
                  const double m_anc = s_anc / static_cast<double>(K);
                  if (std::isfinite(m_anc)) {
                    for (std::size_t k = 0; k < K; ++k) {
                      h_anc[k] = static_cast<T>(anc_f64[k] - m_anc);
                    }
                    FERMINET_CUDA_CHECK(cudaMemcpyAsync(
                        d_anchor + det_w_off, h_anc.data(), K * sizeof(T),
                        cudaMemcpyHostToDevice, ctx_.stream()));
                    ctx_.synchronize();
                  }
                };
                if (ekspring_) sync_anchor_homeostat(ekspring_->d_anchor_params());
                else if (kspring_) sync_anchor_homeostat(kspring_->d_anchor_params());
                else if (spring_) sync_anchor_homeostat(spring_->d_anchor_params());

                if (ema_initialized_ && d_ema_params_.size() == sctx.P) {
                  std::vector<double> h_ema_a(K);
                  FERMINET_CUDA_CHECK(cudaMemcpyAsync(
                      h_ema_a.data(), d_ema_params_.data() + det_w_off, K * sizeof(double),
                      cudaMemcpyDeviceToHost, ctx_.stream()));
                  ctx_.synchronize();
                  double s_ema = 0.0;
                  for (std::size_t k = 0; k < K; ++k) s_ema += h_ema_a[k];
                  const double m_ema = s_ema / static_cast<double>(K);
                  if (std::isfinite(m_ema)) {
                    for (std::size_t k = 0; k < K; ++k) h_ema_a[k] -= m_ema;
                    FERMINET_CUDA_CHECK(cudaMemcpyAsync(
                        d_ema_params_.data() + det_w_off, h_ema_a.data(), K * sizeof(double),
                        cudaMemcpyHostToDevice, ctx_.stream()));
                    ema_host_dirty_ = true;
                  }
                }
                ctx_.synchronize();
                nf->invalidate_eval_caches();
                broadcast_params_to_shards();
                invalidate_all_sampler_caches();
              }
            }
          }
        }
      }
    }
  }

  const std::int64_t ema_start_step =
      (cfg_.optim.ema_start_step >= 0)
          ? cfg_.optim.ema_start_step
          : ((lcfg.ema_eval_every > 0) ? (std::max<std::int64_t>(landscape_horizon_, 1) / 2)
                                       : (cfg_.optim.iterations / 2));
  if (sctx.st.finite && !sctx.rolled_back && cfg_.optim.ema_decay > 0.0 &&
      t_ >= ema_start_step && sctx.P > 0) {
    const bool init_ema = (!ema_initialized_ || d_ema_params_.size() != sctx.P);
    if (init_ema) d_ema_params_.resize(sctx.P, false, ctx_.stream());
    detail::update_ema_params_f64_cuda<T>(ctx_, sctx.P, cfg_.optim.ema_decay, wf_->d_params(),
                                          d_ema_params_.data(), init_ema);
    ema_initialized_ = true;
    ema_host_dirty_ = true;
    if (lcfg.ema_eval_every > 0 &&
        (!landscape_telemetry_.has_ema_energy || (t_ % lcfg.ema_eval_every == 0))) {
      const auto [e_ema, v_ema] = evaluate_ema_energy_impl(sctx.ema_sampling_log_abs);
      (void)v_ema;
      if (std::isfinite(e_ema)) {
        landscape_telemetry_.last_ema_energy = e_ema;
        landscape_telemetry_.has_ema_energy = true;
      }
    }
    sctx.st.ema_energy = landscape_telemetry_.has_ema_energy ? landscape_telemetry_.last_ema_energy
                                                        : sctx.st.ewmean;
  }

  evaluate_relativistic_observables_gpu(sctx.step_idx, sctx.grad_cached, sctx.st);
  sctx.st.step_time_ms = ms_since(sctx.t_step0);

  log_step(sctx.st);
  ++t_;
  if (ckpt_ && ckpt_->should_save(t_ - 1, cfg_.optim.iterations)) {
    ckpt_->save(make_checkpoint_payload());
  }}

template <typename T>
std::vector<train::TrainStepStats> GpuTrainer<T>::run(
    std::int64_t num_steps,
    const std::function<bool(const train::TrainStepStats&)>& callback) {
  initialize();
  const std::int64_t n =
      (num_steps >= 0) ? num_steps : std::max<std::int64_t>(cfg_.optim.iterations - t_, 0);
  if (cfg_.optim.robust.total_iterations <= 0 && num_steps > 0) {
    sgdr_set_horizon(t_ + num_steps);
  }
  if (cfg_.optim.round2.total_iterations <= 0 && num_steps > 0) {
    round2_set_horizon(t_ + num_steps);
  }
  if (num_steps > 0) {
    if (t_ == 0 && cfg_.optim.iterations == 1000000) {
      landscape_horizon_ = num_steps;
    } else if (t_ + num_steps > landscape_horizon_) {
      landscape_horizon_ = t_ + num_steps;
    }
  }
  if (lifecycle_ctrl_.enabled() && cfg_.optim.lifecycle.total_iterations <= 0) {
    if (num_steps > 0) {
      const std::int64_t target_h = lifecycle_ctrl_.session_step() + num_steps;
      // Preserve explicit `optim.iterations` budgets across chunked `run(N)` milestone loops,
      // while auto-sizing when `optim.iterations` is still at its default sentinel (1,000,000).
      if (cfg_.optim.iterations == 1000000 && !lifecycle_restored_from_ckpt_) {
        lifecycle_ctrl_.set_horizon(target_h);
      } else if (target_h > lifecycle_ctrl_.total_steps()) {
        lifecycle_ctrl_.set_horizon(target_h);
      }
    } else if (n > 0) {
      const std::int64_t target_h = lifecycle_ctrl_.session_step() + n;
      if (!lifecycle_restored_from_ckpt_ || target_h > lifecycle_ctrl_.total_steps()) {
        lifecycle_ctrl_.set_horizon(target_h);
      }
    }
  }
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
GpuDetDiagnostics GpuTrainer<T>::det_diagnostics() {
  if (auto* nf = dynamic_cast<const GpuNodusFormer<T>*>(base_wf_.get())) {
    return nf->det_diagnostics(ctx_);
  }
  return GpuDetDiagnostics{};
}

template <typename T>
std::pair<double, double> GpuTrainer<T>::evaluate_energy() {
  initialize();
  const std::size_t B = cfg_.batch_size;

  // Always evaluate at exact physical Hamiltonian `(vee_scale=1.0, vee_soft_eps=0.0)`:
  struct ExactHamGuard {
    GpuTrainer<T>* self = nullptr;
    double prev_s = 1.0;
    double prev_eps = 0.0;
    explicit ExactHamGuard(GpuTrainer<T>* tr)
        : self(tr),
          prev_s((tr && tr->ham_) ? tr->ham_->vee_scale() : 1.0),
          prev_eps((tr && tr->ham_) ? tr->ham_->vee_soft_eps() : 0.0) {
      if (self && (prev_s != 1.0 || prev_eps != 0.0)) self->set_all_vee_homotopy(1.0, 0.0);
    }
    ~ExactHamGuard() noexcept {
      if (self && (prev_s != 1.0 || prev_eps != 0.0)) self->set_all_vee_homotopy(prev_s, prev_eps);
    }
  } ham_guard(this);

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
  if (cfg_.system.states >= 2) {
    eval_multistate_local_energy_cuda<T>(
        ctx_, *base_wf_, *ham_, B, d_R_.data(), opts_.seed ^ 0xEEEEULL,
        static_cast<std::uint64_t>(t_), d_E_L_.data());
    const GpuLossStats ls = clipper_->clip_and_weight(ctx_, B, d_E_L_.data());
    return {ls.energy_mean, ls.energy_var};
  }

  // Ensure exact Born |Psi|^2 evaluation even if walkers were sampled under PT or tempered alpha < 2.0:
  if (last_pt_active_ && last_pt_rungs_ >= 2 &&
      last_pt_rung_alphas_.size() == static_cast<std::size_t>(last_pt_rungs_)) {
    DeviceArenaScope scope(ctx_.arena());
    T* d_la_eval = ctx_.arena().alloc<T>(B);
    ham_->eval_batch(ctx_, B, d_R_.data(), jet_fn_, log_psi_fn_,
                     opts_.seed ^ 0xEEEEULL, static_cast<std::uint64_t>(t_), d_E_L_.data(),
                     nullptr, d_la_eval, nullptr, nullptr, se_fn_);
    const detail::ImportanceWeightStats wstats = detail::compute_pt_stratified_weights_cuda<T>(
        ctx_, B, last_pt_rungs_, last_pt_rung_alphas_.data(), d_la_eval, d_E_L_.data(),
        /*pt_logw_clip=*/0.0, nullptr);
    return {wstats.energy_is, wstats.energy_var};
  }
  const bool walkers_tempered = (landscape_telemetry_.last_mcmc_alpha < 2.0 - 1.0e-12);
  if (walkers_tempered) {
    DeviceArenaScope scope(ctx_.arena());
    T* d_la_eval = ctx_.arena().alloc<T>(B);
    eval_local_energy_parallel(opts_.seed ^ 0xEEEEULL, static_cast<std::uint64_t>(t_),
                               d_E_L_.data(), d_la_eval);
    const detail::ImportanceWeightStats wstats = detail::compute_tempered_born_weights_cuda<T>(
        ctx_, B, d_la_eval, d_E_L_.data(), 2.0 - landscape_telemetry_.last_mcmc_alpha,
        /*logw_clip=*/0.0, nullptr);
    return {wstats.energy_is, wstats.energy_var};
  }

  eval_local_energy_parallel(opts_.seed ^ 0xEEEEULL, static_cast<std::uint64_t>(t_),
                             d_E_L_.data(), nullptr);
  const GpuLossStats ls = clipper_->clip_and_weight(ctx_, B, d_E_L_.data());
  return {ls.energy_mean, ls.energy_var};
}

template <typename T>
std::pair<double, double> GpuTrainer<T>::evaluate_ema_energy() {
  return evaluate_ema_energy_impl(nullptr);
}

template <typename T>
std::pair<double, double> GpuTrainer<T>::evaluate_ema_energy_impl(const T* d_sampling_log_abs) {
  initialize();
  const std::size_t B = cfg_.batch_size;
  const std::size_t P = wf_->num_params();
  if (!ema_initialized_ || d_ema_params_.size() != P || P == 0 || spinor_wf_ ||
      cfg_.system.states >= 2) {
    return evaluate_energy();
  }

  // Restore exact physical Hamiltonian `(1.0, 0.0)` and live parameters on exit:
  struct ExactHamGuard {
    GpuTrainer<T>* self = nullptr;
    double prev_s = 1.0;
    double prev_eps = 0.0;
    explicit ExactHamGuard(GpuTrainer<T>* tr)
        : self(tr),
          prev_s((tr && tr->ham_) ? tr->ham_->vee_scale() : 1.0),
          prev_eps((tr && tr->ham_) ? tr->ham_->vee_soft_eps() : 0.0) {
      if (self && (prev_s != 1.0 || prev_eps != 0.0)) self->set_all_vee_homotopy(1.0, 0.0);
    }
    ~ExactHamGuard() noexcept {
      if (self && (prev_s != 1.0 || prev_eps != 0.0)) self->set_all_vee_homotopy(prev_s, prev_eps);
    }
  } ham_guard(this);

  ctx_.bind_device();
  DeviceArenaScope scope(ctx_.arena());
  const T* d_la_sampling = d_sampling_log_abs;
  if (d_la_sampling == nullptr) {
    T* d_la_cur = ctx_.arena().alloc<T>(B);
    if (multi_gpu_active()) {
      const int G = num_devices();
      worker_pool_->parallel_for([&](int g) {
        const std::size_t gu = static_cast<std::size_t>(g);
        const std::size_t bg = walker_partition_.counts[gu];
        CudaContext& cg = rank_ctx(g);
        cg.bind_device();
        DeviceArenaScope sc(cg.arena());
        T* d_sign_tmp = cg.arena().alloc<T>(bg);
        T* d_la_g = (g == 0) ? d_la_cur : shards_[gu - 1]->d_tmp_log_abs.data();
        rank_wf(g).eval_log_psi_batch(cg, bg, rank_d_R(g), d_sign_tmp, d_la_g);
      });
      std::vector<const T*> la_srcs(static_cast<std::size_t>(G));
      la_srcs[0] = d_la_cur;
      for (int g = 1; g < G; ++g) {
        la_srcs[static_cast<std::size_t>(g)] =
            shards_[static_cast<std::size_t>(g - 1)]->d_tmp_log_abs.data();
      }
      comm_->gather_rows_to_leader(shard_ctxs_, la_srcs, walker_partition_.counts, 1, d_la_cur);
    } else {
      T* d_sign_tmp = ctx_.arena().alloc<T>(B);
      // Self-contained public path: evaluate current-param `ln|Psi_cur(R)|` as sampling density:
      wf_->eval_log_psi_batch(ctx_, B, d_R_.data(), d_sign_tmp, d_la_cur);
    }
    d_la_sampling = d_la_cur;
  }
  T* d_la_ema = ctx_.arena().alloc<T>(B);
  T* d_E_ema = ctx_.arena().alloc<T>(B);
  T* d_saved_params = ctx_.arena().alloc<T>(P);

  // Swap `wf_->d_params()` <- `d_ema_params_` (FP64 -> T) with RAII restore guard across all shards:
  T* d_wf_p = wf_->d_params();
  FERMINET_CUDA_CHECK(cudaMemcpyAsync(
      d_saved_params, d_wf_p, P * sizeof(T), cudaMemcpyDeviceToDevice, ctx_.stream()));
  struct ParamsRestoreGuard {
    GpuTrainer<T>* self = nullptr;
    T* dst = nullptr;
    const T* src = nullptr;
    std::size_t P_cnt = 0;
    cudaStream_t stream = nullptr;
    bool active = true;
    ~ParamsRestoreGuard() noexcept {
      if (active && self != nullptr && dst != nullptr && src != nullptr && P_cnt > 0) {
        try {
          self->ctx_.bind_device();
          (void)cudaMemcpyAsync(dst, src, P_cnt * sizeof(T), cudaMemcpyDeviceToDevice, stream);
          self->broadcast_params_to_shards();
        } catch (...) {
        }
      }
    }
  } param_guard{this, d_wf_p, d_saved_params, P, ctx_.stream(), true};

  detail::cast_f64_to_t_cuda<T>(ctx_, P, d_ema_params_.data(), d_wf_p);
  broadcast_params_to_shards();
  eval_local_energy_parallel(opts_.seed ^ 0xE3AEULL, static_cast<std::uint64_t>(t_),
                             d_E_ema, d_la_ema);

  const double logr_clip =
      (cfg_.optim.landscape.logw_clip > 0.0) ? std::max(cfg_.optim.landscape.logw_clip, 6.0) : 0.0;
  const detail::ImportanceWeightStats wstats =
      (last_pt_active_ && last_pt_rungs_ >= 2 &&
       last_pt_rung_alphas_.size() == static_cast<std::size_t>(last_pt_rungs_))
          ? detail::compute_pt_stratified_weights_cuda<T>(
                ctx_, B, last_pt_rungs_, last_pt_rung_alphas_.data(), d_la_ema, d_E_ema,
                /*pt_logw_clip=*/0.0, nullptr, nullptr, d_la_sampling, logr_clip)
          : detail::compute_off_policy_weights_cuda<T>(
                ctx_, B, d_la_ema, d_la_sampling, d_E_ema, landscape_telemetry_.last_mcmc_alpha,
                logr_clip, /*tempered_logw_clip=*/0.0, nullptr, 1.0, nullptr, nullptr);

  param_guard.active = false;
  ctx_.bind_device();
  FERMINET_CUDA_CHECK(cudaMemcpyAsync(
      d_wf_p, d_saved_params, P * sizeof(T), cudaMemcpyDeviceToDevice, ctx_.stream()));
  broadcast_params_to_shards();
  return {wstats.energy_is, wstats.energy_var};
}

template <typename T>
ham::CoreHoleBatchSummary GpuTrainer<T>::evaluate_core_hole() {
  initialize();
  if (!core_hole_eval_) {
    throw std::logic_error("GpuTrainer::evaluate_core_hole called when optim.core_hole.enabled == false");
  }
  const std::size_t B = cfg_.batch_size;
  const std::uint64_t step_idx = static_cast<std::uint64_t>(t_);
  ham_->eval_batch(ctx_, B, d_R_.data(), jet_fn_, log_psi_fn_,
                   opts_.seed ^ 0xEEEEULL, step_idx, d_E_L_.data(),
                   d_sign_.data(), d_log_abs_.data(), nullptr, nullptr,
                   se_fn_);
  const double lam_t = core_hole_schedule_.value(t_);
  core_hole_eval_->eval_batch(
      ctx_, B, d_R_.data(), d_sign_.data(), d_log_abs_.data(), log_psi_fn_,
      opts_.seed ^ 0x0C0EULL, step_idx, lam_t,
      d_ch_n_f64_.data(), nullptr, d_ch_excl_f64_.data(), nullptr,
      nullptr, se_fn_);
  return GpuCoreHoleProjector<T>::summarize_batch_device(
      ctx_, B, d_E_L_.data(), d_ch_n_f64_.data(), d_ch_excl_f64_.data(), lam_t);
}

template <typename T>
GpuPostConvergenceReport GpuTrainer<T>::evaluate_excited_diagnostics(std::size_t n_energy_samples,
                                                                     std::size_t n_guide_samples,
                                                                     bool promote_fp64) {
  initialize();
  if (multi_gpu_active()) {
    throw std::invalid_argument(
        "GpuTrainer::evaluate_excited_diagnostics is not supported in Phase 1 multi-GPU mode");
  }
  if (cfg_.system.states >= 2) {
    throw std::invalid_argument(
        "evaluate_excited_diagnostics applies to single-state excited VMC (system.states == 0)");
  }
  const std::size_t B = cfg_.batch_size;
  if constexpr (std::is_same_v<T, double>) {
    (void)promote_fp64;
    const std::vector<GpuAnchorSpec<double>> empty_anc;
    const auto& ancs = anchor_eval_ ? anchor_eval_->anchors() : empty_anc;
    return evaluate_post_convergence_diagnostics_cuda<double>(
        ctx_, *base_wf_, *ham_, B, d_R_.data(), ancs, opts_.seed ^ 0x57A6E3ULL,
        n_energy_samples, n_guide_samples, 200, 5, mcmc_width(), active_symm_cfg_);
  } else {
    if (!promote_fp64) {
      const std::vector<GpuAnchorSpec<float>> empty_anc;
      const auto& ancs = anchor_eval_ ? anchor_eval_->anchors() : empty_anc;
      return evaluate_post_convergence_diagnostics_cuda<float>(
          ctx_, *base_wf_, *ham_, B, d_R_.data(), ancs, opts_.seed ^ 0x57A6E3ULL,
          n_energy_samples, n_guide_samples, 200, 5, mcmc_width(), active_symm_cfg_);
    }

    // Stage-3 exact `fp32 -> fp64` promotion (`basis_anchored_vmc.py` parity):
    std::shared_ptr<GpuWavefunction<double>> wf_f64;
    if (const auto* cfnf = dynamic_cast<const net::FirNodusFormerWavefunction*>(cpu_wf_init_.get())) {
      wf_f64 = std::make_shared<GpuFirNodusFormer<double>>(ctx_, *cfnf);
    } else if (const auto* cnf = dynamic_cast<const net::NodusFormerWavefunction*>(cpu_wf_init_.get())) {
      wf_f64 = std::make_shared<GpuNodusFormer<double>>(ctx_, *cnf);
    } else if (const auto* cp = dynamic_cast<const net::PsiformerWavefunction*>(cpu_wf_init_.get())) {
      wf_f64 = std::make_shared<GpuPsiformer<double>>(ctx_, *cp);
    } else if (const auto* cf = dynamic_cast<const net::FermiNetWavefunction*>(cpu_wf_init_.get())) {
      wf_f64 = std::make_shared<GpuFermiNet<double>>(ctx_, *cf);
    }
    const std::size_t ne = sys_.num_electrons();
    wf_f64->set_chunk_sizes(4096, (ne >= 14) ? 64 : 128, (ne >= 14) ? 64 : 128);
    const std::vector<double> h_params = download_params();
    wf_f64->upload_params(ctx_, h_params.data());
    if (cfg_.network.symmetry_projection.enabled) {
      std::array<double, 3> proj_orig{0.0, 0.0, 0.0};
      auto terms = build_hard_projector_terms(sys_, cfg_.network.symmetry_projection, proj_orig);
      wf_f64 = std::make_shared<GpuSymmetryProjectedWavefunction<double>>(
          wf_f64, std::move(terms), proj_orig);
    }

    GpuLocalEnergy<double> ham_f64(*cpu_ham_);
    const core::Tensor<double> h_walkers = download_walkers();
    DeviceBuffer<double> d_R_f64(h_walkers.size());
    d_R_f64.upload(h_walkers.data(), h_walkers.size(), ctx_.stream());

    std::vector<std::shared_ptr<const void>> tmp_owners;
    std::vector<GpuAnchorSpec<double>> ancs_f64;
    if (cfg_.optim.basis_anchor.enabled) {
      const std::size_t n_c =
          static_cast<std::size_t>(std::max(cfg_.optim.basis_anchor.anchor_batch_size, 256));
      for (std::size_t j = 0; j < anchor_refs_.size(); ++j) {
        const double lam = (j < cfg_.optim.basis_anchor.penalty_weights.size())
                               ? cfg_.optim.basis_anchor.penalty_weights[j]
                               : 10.0;
        ancs_f64.push_back(convert_cpu_ref_to_gpu_anchor<double>(
            ctx_, sys_, anchor_refs_[j], lam, n_c, opts_.seed ^ 0xF64ULL, j, tmp_owners));
      }
    }
    return evaluate_post_convergence_diagnostics_cuda<double>(
        ctx_, *wf_f64, ham_f64, B, d_R_f64.data(), ancs_f64, opts_.seed ^ 0x57A6E3ULL,
        n_energy_samples, n_guide_samples, 200, 5, mcmc_width(), active_symm_cfg_);
  }
}

template <typename T>
train::MultiStateEnergyMatrixReport GpuTrainer<T>::evaluate_energy_matrix(
    int num_sweeps,
    int mcmc_steps_per_sweep,
    bool use_ema,
    bool promote_fp64) {
  initialize();
  if (cfg_.system.states < 2) {
    throw std::invalid_argument(
        "GpuTrainer::evaluate_energy_matrix requires system.states >= 2");
  }
  if (num_sweeps < 1) {
    throw std::invalid_argument(
        "GpuTrainer::evaluate_energy_matrix requires num_sweeps >= 1");
  }

  // Always evaluate at exact physical Hamiltonian `(vee_scale=1.0, vee_soft_eps=0.0)`:
  struct ExactHamGuard {
    GpuLocalEnergy<T>* ham = nullptr;
    double prev_s = 1.0;
    double prev_eps = 0.0;
    explicit ExactHamGuard(GpuLocalEnergy<T>* h)
        : ham(h), prev_s(h ? h->vee_scale() : 1.0), prev_eps(h ? h->vee_soft_eps() : 0.0) {
      if (ham && (prev_s != 1.0 || prev_eps != 0.0)) ham->set_vee_homotopy(1.0, 0.0);
    }
    ~ExactHamGuard() noexcept {
      if (ham && (prev_s != 1.0 || prev_eps != 0.0)) ham->set_vee_homotopy(prev_s, prev_eps);
    }
  } ham_guard(ham_.get());

  const std::size_t B = cfg_.batch_size;
  const std::size_t S = num_states_;
  const std::size_t SS = S * S;
  const std::size_t D = sample_coord_dim_;
  const std::size_t P = wf_->num_params();
  const bool use_ema_actual = use_ema && ema_initialized_ && d_ema_params_.size() == P && P > 0;
  const int eval_steps = (mcmc_steps_per_sweep >= 0) ? mcmc_steps_per_sweep : cfg_.mcmc.steps;
  const double eval_width = mcmc_width();

  auto make_eval_sampler_opts = [&]() {
    const auto& mc = cfg_.mcmc;
    GpuSamplerOptions sopts;
    const bool is_legacy = (lower(mc.kernel) == "legacy");
    if (is_legacy) {
      sopts.sampler.kernel = vmc::SamplerKernel::kRwmh;
      sopts.sampler.steps = std::max(1, eval_steps);
      sopts.sampler.blocks = mc.blocks;
      sopts.legacy_harmonic_scale = mc.scale_by_nuclear_distance;
      sopts.legacy_padded_blocks = true;
    } else {
      sopts.sampler.kernel = parse_sampler_kernel(mc.kernel);
      sopts.sampler.steps = std::max(1, eval_steps);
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
      sopts.sampler.single_electron_trials = std::max(1, mc.mtm_trials);
    }
    sopts.sampler.adapt_mode = vmc::AdaptMode::kNone;
    return sopts;
  };

  auto run_eval = [&](auto* tag_ptr,
                      const GpuWavefunction<std::remove_pointer_t<decltype(tag_ptr)>>& eval_base,
                      const GpuWavefunction<std::remove_pointer_t<decltype(tag_ptr)>>& eval_sample,
                      const GpuLocalEnergy<std::remove_pointer_t<decltype(tag_ptr)>>& eval_ham,
                      std::remove_pointer_t<decltype(tag_ptr)>* d_R_eval,
                      const std::vector<double>& is_weights,
                      bool did_promote) -> train::MultiStateEnergyMatrixReport {
    using U = std::remove_pointer_t<decltype(tag_ptr)>;
    const std::size_t num_blocks =
        (num_sweeps >= 2) ? static_cast<std::size_t>(num_sweeps) : std::min<std::size_t>(B, 32);
    std::vector<std::vector<double>> block_mat_sums(num_blocks, std::vector<double>(SS, 0.0));
    std::vector<double> block_weights(num_blocks, 0.0);

    DeviceBuffer<U> d_tr(B, false, ctx_.stream());
    DeviceBuffer<U> d_E_mat(B * SS, false, ctx_.stream());
    std::vector<U> h_tr(B);
    std::vector<U> h_mat(B * SS);

    std::unique_ptr<GpuSampler<U>> eval_sampler;
    GpuSamplerState<U> eval_sstate;
    GpuLogPsiBatchFn<U> lp_fn;
    GpuJetBatchFn<U> j_fn;
    GpuValGradBatchFn<U> vg_fn;
    if (num_sweeps > 1 && eval_steps > 0) {
      eval_sampler = std::make_unique<GpuSampler<U>>(eval_sample.system(), make_eval_sampler_opts());
      eval_sstate.init(B, D, eval_width, 0.0, eval_sampler->effective_target_pmove());
      const GpuWavefunction<U>* swp = &eval_sample;
      lp_fn = [swp](CudaContext& c, std::size_t bc, const U* dr, U* ds, U* dla) {
        swp->eval_log_psi_batch(c, bc, dr, ds, dla);
      };
      j_fn = [swp](CudaContext& c, std::size_t bc, const U* dr, U* ds, U* dla, U* dg, U* dlap,
                   const U* dchol) {
        swp->eval_jet_batch(c, bc, dr, ds, dla, dg, dlap, dchol);
      };
      vg_fn = [swp](CudaContext& c, std::size_t bc, const U* dr, U* ds, U* dla, U* dg) {
        swp->eval_val_grad_batch(c, bc, dr, ds, dla, dg);
      };
    }

    std::size_t total_samples = 0;
    std::size_t valid_samples = 0;
    double tr_w_sum = 0.0;
    double tr_sum = 0.0;
    double tr_sq_sum = 0.0;
    double pmove_sum = 0.0;
    int pmove_cnt = 0;

    for (int sw = 0; sw < num_sweeps; ++sw) {
      if ((sw > 0 || (use_ema_actual && num_sweeps > 1)) && eval_sampler) {
        const vmc::SamplerDiagnostics diag = eval_sampler->step(
            ctx_, B, d_R_eval, eval_sstate, lp_fn, j_fn, opts_.seed ^ 0xE16E5ULL,
            static_cast<std::uint64_t>(t_) + static_cast<std::uint64_t>(sw),
            /*should_adapt=*/false, /*reuse_cached_psi=*/(sw > 0), vg_fn,
            GpuSingleElectronBatchFn<U>{}, 2.0, nullptr);
        pmove_sum += diag.pmove;
        ++pmove_cnt;
      }

      eval_multistate_local_energy_cuda<U>(
          ctx_, eval_base, eval_ham, B, d_R_eval, opts_.seed ^ 0xE16EAULL,
          static_cast<std::uint64_t>(t_) + static_cast<std::uint64_t>(sw), d_tr.data(),
          d_E_mat.data());

      FERMINET_CUDA_CHECK(cudaMemcpyAsync(h_tr.data(), d_tr.data(), B * sizeof(U),
                                          cudaMemcpyDeviceToHost, ctx_.stream()));
      FERMINET_CUDA_CHECK(cudaMemcpyAsync(h_mat.data(), d_E_mat.data(), B * SS * sizeof(U),
                                          cudaMemcpyDeviceToHost, ctx_.stream()));
      ctx_.synchronize();

      total_samples += B;
      for (std::size_t b = 0; b < B; ++b) {
        const double tr_b = static_cast<double>(h_tr[b]);
        bool ok = std::isfinite(tr_b);
        if (ok) {
          for (std::size_t idx = 0; idx < SS; ++idx) {
            if (!std::isfinite(static_cast<double>(h_mat[b * SS + idx]))) {
              ok = false;
              break;
            }
          }
        }
        if (!ok) continue;
        const double wt = (num_sweeps == 1) ? is_weights[b] : 1.0;
        if (wt <= 0.0 || !std::isfinite(wt)) continue;
        ++valid_samples;
        const std::size_t blk =
            (num_sweeps >= 2) ? static_cast<std::size_t>(sw) : ((b * num_blocks) / B);
        block_weights[blk] += wt;
        for (std::size_t idx = 0; idx < SS; ++idx) {
          block_mat_sums[blk][idx] += wt * static_cast<double>(h_mat[b * SS + idx]);
        }
        tr_w_sum += wt;
        tr_sum += wt * tr_b;
        tr_sq_sum += wt * tr_b * tr_b;
      }
    }

    double trace_var = 0.0;
    if (tr_w_sum > 0.0) {
      const double mean_tr = tr_sum / tr_w_sum;
      trace_var = std::max(0.0, tr_sq_sum / tr_w_sum - mean_tr * mean_tr);
    }
    const double mean_pm = (pmove_cnt > 0) ? (pmove_sum / static_cast<double>(pmove_cnt)) : 0.0;
    return train::finalize_energy_matrix_report(S, total_samples, valid_samples, num_sweeps,
                                                trace_var, mean_pm, use_ema_actual, did_promote,
                                                block_mat_sums, block_weights);
  };

  auto compute_is_weights_from_log_abs = [&](const auto& h_lp_cur, const auto& h_lp_ema) {
    std::vector<double> w(B, 1.0);
    double max_lr = -std::numeric_limits<double>::infinity();
    for (std::size_t b = 0; b < B; ++b) {
      const double lc = static_cast<double>(h_lp_cur[b]);
      const double le = static_cast<double>(h_lp_ema[b]);
      if (std::isfinite(lc) && std::isfinite(le)) {
        max_lr = std::max(max_lr, 2.0 * (le - lc));
      }
    }
    for (std::size_t b = 0; b < B; ++b) {
      const double lc = static_cast<double>(h_lp_cur[b]);
      const double le = static_cast<double>(h_lp_ema[b]);
      if (std::isfinite(lc) && std::isfinite(le) && std::isfinite(max_lr)) {
        w[b] = std::exp(std::clamp(2.0 * (le - lc) - max_lr, -60.0, 0.0));
      } else {
        w[b] = 0.0;
      }
    }
    return w;
  };

  if constexpr (std::is_same_v<T, float>) {
    if (promote_fp64) {
      std::shared_ptr<GpuWavefunction<double>> base_f64;
      if (const auto* cfnf = dynamic_cast<const net::FirNodusFormerWavefunction*>(cpu_wf_init_.get())) {
        base_f64 = std::make_shared<GpuFirNodusFormer<double>>(ctx_, *cfnf);
      } else if (const auto* cnf = dynamic_cast<const net::NodusFormerWavefunction*>(cpu_wf_init_.get())) {
        base_f64 = std::make_shared<GpuNodusFormer<double>>(ctx_, *cnf);
      } else if (const auto* cp = dynamic_cast<const net::PsiformerWavefunction*>(cpu_wf_init_.get())) {
        base_f64 = std::make_shared<GpuPsiformer<double>>(ctx_, *cp);
      } else if (const auto* cf = dynamic_cast<const net::FermiNetWavefunction*>(cpu_wf_init_.get())) {
        base_f64 = std::make_shared<GpuFermiNet<double>>(ctx_, *cf);
      }
      if (!base_f64) {
        throw std::logic_error(
            "GpuTrainer::evaluate_energy_matrix(promote_fp64=true): unsupported network backbone");
      }
      const std::size_t ne = sys_.num_electrons();
      base_f64->set_chunk_sizes(4096, (ne >= 14) ? 64 : 128, (ne >= 14) ? 64 : 128);
      if (cfg_.network.symmetry_projection.enabled) {
        std::array<double, 3> proj_orig{0.0, 0.0, 0.0};
        auto terms = build_hard_projector_terms(sys_, cfg_.network.symmetry_projection, proj_orig);
        base_f64 = std::make_shared<GpuSymmetryProjectedWavefunction<double>>(
            base_f64, std::move(terms), proj_orig);
      }
      std::shared_ptr<GpuWavefunction<double>> sample_f64 =
          (cfg_.optim.objective == "vmc_overlap")
              ? std::static_pointer_cast<GpuWavefunction<double>>(
                    std::make_shared<GpuStateTraceWavefunction<double>>(base_f64))
              : std::static_pointer_cast<GpuWavefunction<double>>(
                    std::make_shared<GpuTotalAnsatzWavefunction<double>>(base_f64));

      const core::Tensor<double> h_walkers = download_walkers();
      DeviceBuffer<double> d_R_f64(h_walkers.size());
      d_R_f64.upload(h_walkers.data(), h_walkers.size(), ctx_.stream());

      std::vector<double> is_w(B, 1.0);
      if (use_ema_actual) {
        if (num_sweeps == 1) {
          const std::vector<double> h_live = download_params();
          base_f64->upload_params(ctx_, h_live.data());
          DeviceBuffer<double> d_s(B), d_lp_cur(B), d_lp_ema(B);
          sample_f64->eval_log_psi_batch(ctx_, B, d_R_f64.data(), d_s.data(), d_lp_cur.data());
          base_f64->upload_params(ctx_, ema_params().data());
          sample_f64->eval_log_psi_batch(ctx_, B, d_R_f64.data(), d_s.data(), d_lp_ema.data());
          std::vector<double> h_cur(B), h_ema(B);
          d_lp_cur.download(h_cur.data(), B, ctx_.stream());
          d_lp_ema.download(h_ema.data(), B, ctx_.stream());
          ctx_.synchronize();
          is_w = compute_is_weights_from_log_abs(h_cur, h_ema);
        } else {
          base_f64->upload_params(ctx_, ema_params().data());
        }
      } else {
        const std::vector<double> h_live = download_params();
        base_f64->upload_params(ctx_, h_live.data());
      }

      GpuLocalEnergy<double> ham_f64(*cpu_ham_);
      return run_eval(static_cast<double*>(nullptr), *base_f64, *sample_f64, ham_f64,
                      d_R_f64.data(), is_w, /*did_promote=*/true);
    }
  }

  // Native precision evaluation (`T = float` or `T = double`), zero side effects on live state:
  DeviceBuffer<T> d_saved_params;
  struct NativeParamRestore {
    T* dst = nullptr;
    const T* src = nullptr;
    std::size_t bytes = 0;
    cudaStream_t stream = nullptr;
    bool active = false;
    ~NativeParamRestore() noexcept {
      if (active && dst != nullptr && src != nullptr && bytes > 0) {
        (void)cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToDevice, stream);
        (void)cudaStreamSynchronize(stream);
      }
    }
  } param_restore{};

  std::vector<double> is_w(B, 1.0);
  if (use_ema_actual) {
    d_saved_params.resize(P, false, ctx_.stream());
    T* d_wf_p = wf_->d_params();
    FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_saved_params.data(), d_wf_p, P * sizeof(T),
                                        cudaMemcpyDeviceToDevice, ctx_.stream()));
    param_restore = {d_wf_p, d_saved_params.data(), P * sizeof(T), ctx_.stream(), true};

    DeviceBuffer<T> d_s_tmp, d_lp_cur, d_lp_ema;
    if (num_sweeps == 1) {
      d_s_tmp.resize(B, false, ctx_.stream());
      d_lp_cur.resize(B, false, ctx_.stream());
      d_lp_ema.resize(B, false, ctx_.stream());
      wf_->eval_log_psi_batch(ctx_, B, d_R_.data(), d_s_tmp.data(), d_lp_cur.data());
    }
    detail::cast_f64_to_t_cuda<T>(ctx_, P, d_ema_params_.data(), d_wf_p);
    if (num_sweeps == 1) {
      wf_->eval_log_psi_batch(ctx_, B, d_R_.data(), d_s_tmp.data(), d_lp_ema.data());
      std::vector<T> h_cur(B), h_ema(B);
      d_lp_cur.download(h_cur.data(), B, ctx_.stream());
      d_lp_ema.download(h_ema.data(), B, ctx_.stream());
      ctx_.synchronize();
      is_w = compute_is_weights_from_log_abs(h_cur, h_ema);
    }
  }

  DeviceBuffer<T> d_R_copy;
  T* d_R_use = d_R_.data();
  if (num_sweeps > 1) {
    d_R_copy.resize(B * D, false, ctx_.stream());
    FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_R_copy.data(), d_R_.data(), B * D * sizeof(T),
                                        cudaMemcpyDeviceToDevice, ctx_.stream()));
    d_R_use = d_R_copy.data();
  }
  return run_eval(static_cast<T*>(nullptr), *base_wf_, *wf_, *ham_, d_R_use, is_w,
                  /*did_promote=*/false);
}

template <typename T>
train::BenchmarkReport GpuTrainer<T>::benchmark(int iters) {
  initialize();
  iters = std::max(1, iters);
  const std::size_t B = cfg_.batch_size;
  const std::size_t P = wf_->num_params();

  train::BenchmarkReport rep;
  rep.batch_size = B;
  rep.num_params = P;
  rep.num_threads = num_devices();

  auto time_gpu_ms = [&](const std::function<void()>& fn) {
    fn();
    fn();
    sync_all_shards();
    if (multi_gpu_active()) {
      const auto t0 = Clock::now();
      for (int i = 0; i < iters; ++i) {
        fn();
        sync_all_shards();
      }
      return ms_since(t0) / static_cast<double>(iters);
    }
    CudaEventHandle ev0(0), ev1(0);
    ev0.record(ctx_.stream());
    for (int i = 0; i < iters; ++i) fn();
    ev1.record(ctx_.stream());
    ev1.synchronize();
    const float ms = ev1.elapsed_ms(ev0);
    return static_cast<double>(ms) / static_cast<double>(iters);
  };

  DeviceBuffer<T> d_sign_tmp(multi_gpu_active() ? 0 : B);
  DeviceBuffer<T> d_log_tmp(multi_gpu_active() ? 0 : B);
  DeviceBuffer<T> d_grad_tmp(P);
  rep.log_psi_ms = time_gpu_ms([&] {
    if (multi_gpu_active()) {
      worker_pool_->parallel_for([&](int g) {
        const std::size_t bg = walker_partition_.counts[static_cast<std::size_t>(g)];
        CudaContext& cg = rank_ctx(g);
        cg.bind_device();
        DeviceArenaScope sc(cg.arena());
        T* ds = cg.arena().alloc<T>(bg);
        T* dl = cg.arena().alloc<T>(bg);
        rank_wf(g).eval_log_psi_batch(cg, bg, rank_d_R(g), ds, dl);
      });
      ctx_.bind_device();
    } else {
      wf_->eval_log_psi_batch(ctx_, B, d_R_.data(), d_sign_tmp.data(), d_log_tmp.data());
    }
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
    } else if (cfg_.system.states >= 2) {
      eval_multistate_local_energy_cuda<T>(
          ctx_, *base_wf_, *ham_, B, d_R_.data(), opts_.seed ^ 0xE1E1ULL,
          static_cast<std::uint64_t>(t_), d_E_L_.data());
    } else if (multi_gpu_active()) {
      eval_local_energy_parallel(opts_.seed ^ 0xE1E1ULL, static_cast<std::uint64_t>(t_),
                                 d_E_L_.data(), nullptr);
    } else {
      ham_->eval_batch(ctx_, B, d_R_.data(), jet_fn_, log_psi_fn_, opts_.seed ^ 0xE1E1ULL,
                       static_cast<std::uint64_t>(t_), d_E_L_.data(),
                       core_hole_eval_ ? d_sign_.data() : nullptr,
                       core_hole_eval_ ? d_log_abs_.data() : nullptr,
                       nullptr, nullptr, se_fn_);
      if (core_hole_eval_) {
        const double lam_t = core_hole_schedule_.value(t_);
        core_hole_eval_->eval_batch(
            ctx_, B, d_R_.data(), d_sign_.data(), d_log_abs_.data(), log_psi_fn_,
            opts_.seed ^ 0x0C0EULL, static_cast<std::uint64_t>(t_), lam_t,
            d_ch_n_f64_.data(), nullptr, d_ch_excl_f64_.data(), d_E_eff_.data(),
            nullptr, se_fn_);
      }
    }
  });

  rep.param_grad_ms = time_gpu_ms([&] {
    if (spinor_wf_) {
      spinor_wf_->eval_param_grad_complex_batch(
          ctx_, B, d_R_.data(), d_spins_f64_.data(), d_w_re_f64_.data(), d_w_im_f64_.data(),
          d_grad_tmp.data());
    } else if (multi_gpu_active()) {
      eval_param_grad_parallel(d_grad_weights_.data(), d_grad_tmp.data(), nullptr);
    } else {
      wf_->eval_param_grad_batch(ctx_, B, d_R_.data(), d_grad_weights_.data(), d_grad_tmp.data());
    }
  });

  // Save walkers + spins + params + optimizer state so `benchmark()` has zero side effects:
  const std::size_t D = sample_coord_dim_;
  const std::size_t ne = sys_.num_electrons();
  core::Tensor<double> saved_R_host;
  DeviceBuffer<T> saved_R(multi_gpu_active() ? 0 : B * D);
  DeviceBuffer<T> saved_params(P);
  DeviceBuffer<double> saved_spins(spinor_wf_ ? B * ne : 0);
  if (multi_gpu_active()) {
    saved_R_host = download_walkers();
  } else {
    FERMINET_CUDA_CHECK(cudaMemcpyAsync(saved_R.data(), d_R_.data(), B * D * sizeof(T),
                                        cudaMemcpyDeviceToDevice, ctx_.stream()));
  }
  if (spinor_wf_) {
    FERMINET_CUDA_CHECK(cudaMemcpyAsync(saved_spins.data(), d_spins_f64_.data(),
                                        B * ne * sizeof(double), cudaMemcpyDeviceToDevice,
                                        ctx_.stream()));
  }
  FERMINET_CUDA_CHECK(cudaMemcpyAsync(saved_params.data(), wf_->d_params(), P * sizeof(T),
                                      cudaMemcpyDeviceToDevice, ctx_.stream()));
  sync_all_shards();

  const std::int64_t saved_t = t_;
  const auto saved_ew = ew_;
  const double saved_sgdr_best_e = sgdr_best_ema_energy_;
  const bool saved_sgdr_has_best = sgdr_has_best_;
  const double saved_sgdr_cyc_e = sgdr_cycle_ema_energy_;
  const bool saved_sgdr_cyc_init = sgdr_cycle_ema_init_;
  const int saved_sgdr_cyc_steps = sgdr_cycle_steps_;
  const int saved_sgdr_last_cyc = sgdr_last_cycle_;
  const int saved_sgdr_restores = sgdr_restores_count_;
  const auto saved_sampler = sampler_state_.host;
  const auto saved_pmoves = sampler_state_.legacy_pmoves;
  const double saved_leg_width = sampler_state_.legacy_width;
  const double saved_sp_width = spinor_sampler_ ? spinor_sampler_->move_width() : 0.02;

  ferminet::opt::AdamState saved_adam;
  auto* curvature = ekspring_ ? &ekspring_->curvature() : (kspring_ ? &kspring_->curvature() : kfac_.get());
  std::optional<opt::GpuKfacOptimizer<T>> saved_curvature;
  if (curvature) saved_curvature.emplace(curvature->clone(ctx_));
  ferminet::opt::SpringState saved_spring;
  ferminet::opt::KSpringState saved_kspring;
  ferminet::opt::EkSpringState saved_ekspring;
  std::optional<ferminet::opt::AdamEkSpringState> saved_progressive;
  std::optional<opt::SecondOrderState> saved_second_order;
  if (adam_) saved_adam = adam_->download_state(ctx_);
  if (lamb_) saved_adam = lamb_->download_state(ctx_);
  if (spring_) saved_spring = spring_->download_state(ctx_);
  if (kspring_) saved_kspring = kspring_->download_state(ctx_);
  if (ekspring_) saved_ekspring = ekspring_->download_state(ctx_);
  if (opt_type_ == "adam_ekspring") {
    saved_progressive = ekspring_->download_progressive_adam_state(ctx_);
  }
  if (second_order_) saved_second_order = second_order_->state();

  const bool prev_verbose = opts_.verbose;
  const bool prev_write = opts_.write_outputs;
  // `step()` consumes pending restore burn-in / curvature warmup; keep them for the real run.
  const int saved_pending_burn_in = pending_restore_burn_in_;
  const int saved_pending_warmup = pending_restore_warmup_steps_;
  const bool saved_init_warmup = init_warmup_done_;
  const LandscapeTelemetry saved_landscape = landscape_telemetry_;
  const int saved_pending_rejuv = pending_extra_mcmc_steps_;
  const bool saved_prev_tempered = prev_step_was_tempered_;
  const double saved_vee_s = ham_ ? ham_->vee_scale() : 1.0;
  const double saved_vee_eps = ham_ ? ham_->vee_soft_eps() : 0.0;
  const auto saved_lifecycle = lifecycle_ctrl_;
  const bool saved_lc_restored = lifecycle_restored_from_ckpt_;
  const auto saved_ek_r2_state =
      ekspring_ ? ekspring_->round2_state() : ferminet::opt::Round2AdaptiveState{};
  const auto saved_ek_lc_ov =
      ekspring_ ? ekspring_->lifecycle_overrides()
                : typename opt::GpuEkSpringOptimizer<T>::LifecycleOverrides{};
  pending_restore_burn_in_ = 0;
  pending_restore_warmup_steps_ = 0;
  init_warmup_done_ = true;
  auto restore = [&] {
    opts_.verbose = prev_verbose;
    opts_.write_outputs = prev_write;
    pending_restore_burn_in_ = saved_pending_burn_in;
    pending_restore_warmup_steps_ = saved_pending_warmup;
    init_warmup_done_ = saved_init_warmup;
    landscape_telemetry_ = saved_landscape;
    pending_extra_mcmc_steps_ = saved_pending_rejuv;
    prev_step_was_tempered_ = saved_prev_tempered;
    set_all_vee_homotopy(saved_vee_s, saved_vee_eps);
    // Restore exact pre-benchmark state:
    if (multi_gpu_active()) {
      upload_walkers(saved_R_host.data(), saved_R_host.size());
    } else {
      FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_R_.data(), saved_R.data(), B * D * sizeof(T),
                                          cudaMemcpyDeviceToDevice, ctx_.stream()));
    }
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
    broadcast_params_to_shards();
    t_ = saved_t;
    ew_ = saved_ew;
    sgdr_best_ema_energy_ = saved_sgdr_best_e;
    sgdr_has_best_ = saved_sgdr_has_best;
    sgdr_cycle_ema_energy_ = saved_sgdr_cyc_e;
    sgdr_cycle_ema_init_ = saved_sgdr_cyc_init;
    sgdr_cycle_steps_ = saved_sgdr_cyc_steps;
    sgdr_last_cycle_ = saved_sgdr_last_cyc;
    sgdr_restores_count_ = saved_sgdr_restores;
    sampler_state_.host = saved_sampler;
    sampler_state_.legacy_pmoves = saved_pmoves;
    sampler_state_.legacy_width = saved_leg_width;
    if (spinor_sampler_) spinor_sampler_->set_move_width(saved_sp_width);
    sync_sampler_state_to_shards();
    invalidate_all_sampler_caches();
    if (adam_) adam_->upload_state(ctx_, saved_adam);
    if (lamb_) lamb_->upload_state(ctx_, saved_adam);
    if (curvature) {
      *curvature = std::move(*saved_curvature);
      wire_multi_gpu_exec_hooks();
    }
    if (spring_) spring_->upload_state(ctx_, saved_spring);
    if (kspring_) kspring_->upload_state(ctx_, saved_kspring);
    if (ekspring_) {
      ekspring_->upload_state(ctx_, saved_ekspring);
      ekspring_->set_round2_state(saved_ek_r2_state);
      ekspring_->set_lifecycle_overrides_struct(saved_ek_lc_ov);
    }
    lifecycle_ctrl_ = saved_lifecycle;
    lifecycle_restored_from_ckpt_ = saved_lc_restored;
    if (saved_progressive) ekspring_->upload_progressive_adam_state(ctx_, *saved_progressive);
    if (second_order_ && saved_second_order) {
      second_order_->set_state(*saved_second_order);
      if (spring_) spring_->clear_dynamic_overrides();
      if (ekspring_) ekspring_->clear_dynamic_overrides();
    }
    sync_all_shards();
  };
  try {
    rep.mcmc_ms = time_gpu_ms([&] {
      run_mcmc_step(0xBE7C4ULL, /*should_adapt=*/false, /*reuse_cached_psi=*/false);
    });

    if (multi_gpu_active()) {
      upload_walkers(saved_R_host.data(), saved_R_host.size());
    } else {
      FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_R_.data(), saved_R.data(), B * D * sizeof(T),
                                          cudaMemcpyDeviceToDevice, ctx_.stream()));
    }
    if (spinor_wf_) {
      FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_spins_f64_.data(), saved_spins.data(),
                                          B * ne * sizeof(double), cudaMemcpyDeviceToDevice,
                                          ctx_.stream()));
      FERMINET_CUDA_CHECK(cudaMemcpyAsync(spinor_wf_->d_spins(), saved_spins.data(),
                                          B * ne * sizeof(double), cudaMemcpyDeviceToDevice,
                                          ctx_.stream()));
    }
    invalidate_all_sampler_caches();
    sync_all_shards();

    opts_.verbose = false;
    opts_.write_outputs = false;

    // Warmup 1 step + measure `iters` full train steps via wall-clock (since `step()` synchronizes):
    step();
    const auto t0 = Clock::now();
    for (int i = 0; i < iters; ++i) step();
    rep.train_step_ms = ms_since(t0) / static_cast<double>(iters);
  } catch (...) {
    restore();
    throw;
  }
  restore();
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
    row.smc_ess = sampler_state_.host.ess_ema;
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
    row.lifecycle_phase = st.lifecycle_phase;
    csv_->write_row(row, false);
  }
  if (opts_.verbose && opts_.print_every > 0 && st.step % opts_.print_every == 0) {
    std::printf(
        "step %6lld | E = %+.6f | var = %.4e | ewm = %+.6f | pmove = %.3f | w = %.4f",
        static_cast<long long>(st.step), st.energy, st.variance, st.ewmean, st.pmove,
        st.mcmc_width);
    if (anchor_eval_ || maxmin_eval_ || overlap_eval_) std::printf(" | pen = %.3e", st.penalty);
    if (symm_penalty_) std::printf(" | spen = %.3e", st.symm_penalty);
    if (symm_obs_) std::printf(" | serr = %.3e | svar = %.3e", st.symm_err, st.symm_var);
    if (cfg_.observables.s2 || cfg_.optim.spin_energy != 0.0) std::printf(" | S2 = %.4f", st.s2);
    if (st.has_core_hole) {
      std::printf(" | n_chi = %+.4e | lam = %.1f | excl = %.2e",
                  st.core_hole_n_chi, st.core_hole_lam, st.core_hole_max_chi_excl);
    }
    if (cfg_.optim.landscape.any_active()) {
      if (cfg_.optim.landscape.tempered_mcmc) {
        std::printf(" | a=%.2f ess=%.2f", landscape_telemetry_.last_mcmc_alpha,
                    landscape_telemetry_.last_is_ess_norm);
      }
      if (cfg_.optim.landscape.homotopy) {
        std::printf(" | s=%.2f e=%.2f", landscape_telemetry_.last_vee_scale,
                    landscape_telemetry_.last_vee_soft_eps);
      }
      if (cfg_.optim.landscape.off_policy_steps > 1) {
        std::printf(" | op=%d", landscape_telemetry_.last_off_policy_steps_executed);
      }
    }
    if (cfg_.optim.round2.any_enabled()) {
      if (cfg_.optim.round2.pt_active()) {
        std::printf(" | pt_g=%.2f sw=%.2f ess=%.2f", landscape_telemetry_.pt_gamma,
                    landscape_telemetry_.last_pt_swap_rate, landscape_telemetry_.last_is_ess_norm);
      }
      if (cfg_.optim.round2.history_len > 0) {
        std::printf(" | h=%d", st.opt.r2_history_slots);
      }
      if (cfg_.optim.round2.snr_trust_region) {
        std::printf(" | cos=%.2f nc=%.2e", st.opt.r2_cos_ema, st.opt.norm_constraint);
      }
    }
    if (lifecycle_ctrl_.enabled() && st.lifecycle_phase >= 0) {
      const auto ph = static_cast<ferminet::opt::LifecyclePhase>(st.lifecycle_phase);
      std::printf(" | ph=%s", ferminet::opt::lifecycle_phase_name(ph));
      if (ph == ferminet::opt::LifecyclePhase::Escape) {
        std::printf(" s=%.2f", landscape_telemetry_.last_vee_scale);
      } else if (ph == ferminet::opt::LifecyclePhase::PlateauBreak) {
        std::printf(" ta=%.2f ess=%.2f h=%d", landscape_telemetry_.last_mcmc_alpha,
                    landscape_telemetry_.last_is_ess_norm, st.opt.r2_history_slots);
      } else if (st.opt.r2_history_slots > 0) {
        std::printf(" h=%d a=%.2f nc=%.2e", st.opt.r2_history_slots, st.opt.alpha,
                    st.opt.norm_constraint);
      } else if (ph != ferminet::opt::LifecyclePhase::Probe) {
        std::printf(" nc=%.2e", st.opt.norm_constraint);
      }
    }
    std::printf(" | %7.2f ms (mcmc %.2f, E_L %.2f, opt %.2f)\n", st.step_time_ms, st.mcmc_time_ms,
                st.energy_time_ms, st.update_time_ms);
    std::fflush(stdout);
  }
}

template <typename T>
core::Tensor<double> GpuTrainer<T>::download_walkers() {
  initialize();
  const std::size_t B = cfg_.batch_size;
  const std::size_t D = sample_coord_dim_;
  std::vector<T> h_tmp(B * D);
  if (multi_gpu_active()) {
    worker_pool_->parallel_for([&](int g) {
      const std::size_t gu = static_cast<std::size_t>(g);
      const std::size_t bg = walker_partition_.counts[gu];
      const std::size_t off = walker_partition_.offsets[gu];
      auto& cg = rank_ctx(g);
      cg.bind_device();
      const DeviceBuffer<T>& buf = (g == 0) ? d_R_ : shards_[gu - 1]->d_R;
      buf.download(h_tmp.data() + off * D, bg * D, cg.stream());
      cg.synchronize();
    });
    ctx_.bind_device();
  } else {
    d_R_.download(h_tmp.data(), B * D, ctx_.stream());
    ctx_.synchronize();
  }
  core::Tensor<double> out({B, D}, false);
  for (std::size_t i = 0; i < B * D; ++i) out.data()[i] = static_cast<double>(h_tmp[i]);
  return out;
}

template <typename T>
void GpuTrainer<T>::upload_walkers(const double* h_walkers_b_x_d, std::size_t count) {
  const std::size_t expected = cfg_.batch_size * sample_coord_dim_;
  if (count != expected) {
    throw std::invalid_argument("GpuTrainer::upload_walkers size mismatch");
  }
  std::vector<T> h_tmp(count);
  for (std::size_t i = 0; i < count; ++i) h_tmp[i] = static_cast<T>(h_walkers_b_x_d[i]);
  if (multi_gpu_active()) {
    const std::size_t D = sample_coord_dim_;
    worker_pool_->parallel_for([&](int g) {
      const std::size_t gu = static_cast<std::size_t>(g);
      const std::size_t bg = walker_partition_.counts[gu];
      const std::size_t off = walker_partition_.offsets[gu];
      auto& cg = rank_ctx(g);
      cg.bind_device();
      DeviceBuffer<T>& buf = (g == 0) ? d_R_ : shards_[gu - 1]->d_R;
      buf.upload(h_tmp.data() + off * D, bg * D, cg.stream());
      rank_sampler_state(g).invalidate_cache();
      cg.synchronize();
    });
    ctx_.bind_device();
  } else {
    d_R_.upload(h_tmp.data(), count, ctx_.stream());
    sampler_state_.invalidate_cache();
    ctx_.synchronize();
  }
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
  broadcast_params_to_shards();
  invalidate_all_sampler_caches();
}

template <typename T>
void GpuTrainer<T>::sync_ema_params_to_host() const noexcept {
  if (!ema_initialized_ || !ema_host_dirty_ || d_ema_params_.empty()) return;
  try {
    ema_params_.resize(d_ema_params_.size());
    if (cudaMemcpyAsync(ema_params_.data(), d_ema_params_.data(),
                        d_ema_params_.size() * sizeof(double), cudaMemcpyDeviceToHost,
                        ctx_.stream()) == cudaSuccess &&
        cudaStreamSynchronize(ctx_.stream()) == cudaSuccess) {
      ema_host_dirty_ = false;
    }
  } catch (...) {
  }
}

template <typename T>
const std::vector<double>& GpuTrainer<T>::ema_params() const noexcept {
  sync_ema_params_to_host();
  return ema_params_;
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
  sync_ema_params_to_host();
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
  p.sampler_kernel = lower(cfg_.mcmc.kernel);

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
    core::Tensor<double> rm({5}, false);
    rm[0] = st.prime_mu;
    rm[1] = st.last_ms_lambda;
    rm[2] = st.adaptive_var.ema_energy_var;
    rm[3] = st.adaptive_var.ref_energy_var;
    rm[4] = st.adaptive_var.initialized ? 1.0 : 0.0;
    p.opt_tensors["robust_meta"] = std::move(rm);
    {
      const auto& r2s = spring_->round2_state();
      core::Tensor<double> r2m({11}, false);
      r2m[0] = r2s.v_fast;
      r2m[1] = r2s.v_slow;
      r2m[2] = r2s.v_0;
      r2m[3] = static_cast<double>(r2s.var_steps);
      r2m[4] = r2s.last_r_spike;
      r2m[5] = r2s.last_r_prog;
      r2m[6] = r2s.initialized ? 1.0 : 0.0;
      r2m[7] = r2s.cos_ema;
      r2m[8] = r2s.cos_initialized ? 1.0 : 0.0;
      r2m[9] = r2s.nc_dyn;
      r2m[10] = r2s.nc_initialized ? 1.0 : 0.0;
      p.opt_tensors["round2_meta"] = std::move(r2m);
    }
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
    core::Tensor<double> av({3}, false);
    av[0] = st.adaptive_var.ema_energy_var;
    av[1] = st.adaptive_var.ref_energy_var;
    av[2] = st.adaptive_var.initialized ? 1.0 : 0.0;
    p.opt_tensors["ekspring_adaptive_var"] = std::move(av);
    if (ekspring_->config().centered_marginal_kfac) {
      core::Tensor<double> ckm({1}, false);
      ckm[0] = 1.0;
      p.opt_tensors["ekspring_ck_mode"] = std::move(ckm);
    }
    if (st.adaptive_nc > 0.0 && std::isfinite(st.adaptive_nc)) {
      core::Tensor<double> anc({1}, false);
      anc[0] = st.adaptive_nc;
      p.opt_tensors["ekspring_adaptive_nc"] = std::move(anc);
    }
    core::Tensor<double> rm({5}, false);
    rm[0] = st.prime_mu;
    rm[1] = st.last_ms_lambda;
    rm[2] = st.adaptive_var.ema_energy_var;
    rm[3] = st.adaptive_var.ref_energy_var;
    rm[4] = st.adaptive_var.initialized ? 1.0 : 0.0;
    p.opt_tensors["robust_meta"] = std::move(rm);
    {
      const auto& r2s = ekspring_->round2_state();
      core::Tensor<double> r2m({11}, false);
      r2m[0] = r2s.v_fast;
      r2m[1] = r2s.v_slow;
      r2m[2] = r2s.v_0;
      r2m[3] = static_cast<double>(r2s.var_steps);
      r2m[4] = r2s.last_r_spike;
      r2m[5] = r2s.last_r_prog;
      r2m[6] = r2s.initialized ? 1.0 : 0.0;
      r2m[7] = r2s.cos_ema;
      r2m[8] = r2s.cos_initialized ? 1.0 : 0.0;
      r2m[9] = r2s.nc_dyn;
      r2m[10] = r2s.nc_initialized ? 1.0 : 0.0;
      p.opt_tensors["round2_meta"] = std::move(r2m);
    }
    if (lifecycle_ctrl_.enabled()) {
      p.extra_tensors["lifecycle/state"] = lifecycle_ctrl_.serialize();
      auto lct = lifecycle_ctrl_.serialize_transitions();
      if (!lct.empty()) p.extra_tensors["lifecycle/transitions"] = std::move(lct);
      core::Tensor<double> lcr({4}, false);
      lcr[0] = landscape_telemetry_.last_mcmc_alpha;
      lcr[1] = prev_step_was_tempered_ ? 1.0 : 0.0;
      lcr[2] = landscape_telemetry_.last_vee_scale;
      lcr[3] = landscape_telemetry_.last_vee_soft_eps;
      p.extra_tensors["lifecycle/runtime"] = std::move(lcr);
    }
    if (opt_type_ == "adam_ekspring") {
      const auto ast = ekspring_->download_progressive_adam_state(ctx_);
      put("adam_ek_mu", ast.mu);
      put("adam_ek_nu", ast.nu);
      core::Tensor<double> am({3}, false);
      am[0] = static_cast<double>(ast.adam_step);
      am[1] = ast.nat_fs_ratio_ema;
      am[2] = ast.last_prog_w;
      p.opt_tensors["adam_ek_meta"] = std::move(am);
    }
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
      ferminet::opt::load_checkpoint_npz(npz_path, cfg_.batch_size, opt_type_, wf_->num_params(),
                                         lower(cfg_.mcmc.kernel));
  if (!r.restored) return false;
  const auto& p = r.payload;
  const std::size_t P = wf_->num_params();
  if (p.params.size() != P) {
    throw std::runtime_error("Checkpoint parameter count mismatch: " + npz_path);
  }

  wf_->upload_params(ctx_, p.params.data());
  broadcast_params_to_shards();
  if (p.positions.rank() == 2 && p.positions.dim(0) == cfg_.batch_size &&
      p.positions.dim(1) == sample_coord_dim_) {
    upload_walkers(p.positions.data(), p.positions.size());
  }
  if (spinor_wf_ && p.spins.rank() == 2 && p.spins.dim(0) == cfg_.batch_size &&
      p.spins.dim(1) == sys_.num_electrons()) {
    upload_spins(p.spins.data(), p.spins.size());
  }
  if (auto it_ema = p.extra_tensors.find("ema_params");
      it_ema != p.extra_tensors.end() && it_ema->second.size() == P) {
    ema_params_.assign(it_ema->second.data(), it_ema->second.data() + P);
    d_ema_params_.resize(P, false, ctx_.stream());
    d_ema_params_.upload(ema_params_.data(), P, ctx_.stream());
    ema_initialized_ = true;
    ema_host_dirty_ = false;
  } else {
    ema_initialized_ = false;
    ema_host_dirty_ = false;
    ema_params_.clear();
  }
  sampler_state_.host.width = p.mcmc_width;
  sampler_state_.legacy_width = p.mcmc_width;
  if (spinor_sampler_) spinor_sampler_->set_move_width(p.mcmc_width);
  sync_sampler_state_to_shards();
  invalidate_all_sampler_caches(/*clear_momentum_and_prev=*/true);
  has_good_snapshot_ = false;
  has_good_ema_snapshot_ = false;
  last_good_step_ = -1;
  good_var_ema_ = 0.0;
  sgdr_best_ema_energy_ = std::numeric_limits<double>::infinity();
  sgdr_has_best_ = false;
  sgdr_cycle_ema_energy_ = 0.0;
  sgdr_cycle_ema_init_ = false;
  sgdr_cycle_steps_ = 0;
  sgdr_last_cycle_ = -1;
  sgdr_restores_count_ = 0;
  pending_extra_mcmc_steps_ = 0;
  prev_step_was_tempered_ = false;
  prev_step_was_homotopy_deformed_ = false;
  prev_step_was_pt_ = false;
  last_pt_active_ = false;
  last_pt_rungs_ = 0;
  last_pt_rung_alphas_.clear();
  pt_gamma_ = cfg_.optim.round2.pt_active()
                  ? std::clamp(cfg_.optim.round2.pt_gamma_init, cfg_.optim.round2.pt_gamma_min, 0.995)
                  : 1.0;
  landscape_telemetry_.pt_gamma = pt_gamma_;
  landscape_telemetry_.last_pt_swap_rate = 0.0;
  landscape_telemetry_.current_alpha =
      (cfg_.optim.landscape.tempered_mcmc && opt_type_ != "none")
          ? std::clamp(cfg_.optim.landscape.alpha_init, cfg_.optim.landscape.alpha_min, 2.0)
          : 2.0;
  landscape_telemetry_.last_mcmc_alpha = 2.0;
  landscape_telemetry_.last_vee_scale = 1.0;
  landscape_telemetry_.last_vee_soft_eps = 0.0;
  landscape_telemetry_.has_ema_energy = false;
  set_all_vee_homotopy(1.0, 0.0);
  if (spring_) spring_->set_round2_state(ferminet::opt::Round2AdaptiveState{});
  if (ekspring_) {
    ekspring_->flush_history();
    ekspring_->flush_ring();
    ekspring_->set_round2_state(ferminet::opt::Round2AdaptiveState{});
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
      if (auto it = p.opt_tensors.find("robust_meta");
          it != p.opt_tensors.end() && it->second.size() >= 5) {
        st.prime_mu = it->second[0];
        st.last_ms_lambda = it->second[1];
        st.adaptive_var.ema_energy_var = it->second[2];
        st.adaptive_var.ref_energy_var = it->second[3];
        st.adaptive_var.initialized = (it->second[4] > 0.5);
      }
      st.step = opt_step;
      spring_->upload_state(ctx_, st);
      if (auto it = p.opt_tensors.find("round2_meta");
          it != p.opt_tensors.end() && it->second.size() >= 11) {
        ferminet::opt::Round2AdaptiveState r2s{};
        r2s.v_fast = it->second[0];
        r2s.v_slow = it->second[1];
        r2s.v_0 = it->second[2];
        r2s.var_steps = static_cast<int>(std::llround(it->second[3]));
        r2s.last_r_spike = it->second[4];
        r2s.last_r_prog = it->second[5];
        r2s.initialized = (it->second[6] > 0.5);
        r2s.cos_ema = it->second[7];
        r2s.cos_initialized = (it->second[8] > 0.5);
        r2s.nc_dyn = it->second[9];
        r2s.nc_initialized = (it->second[10] > 0.5);
        spring_->set_round2_state(r2s);
      }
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
      const bool ck_saved =
          (p.opt_tensors.find("ekspring_ck_mode") != p.opt_tensors.end() &&
           p.opt_tensors.at("ekspring_ck_mode").size() == 1 &&
           p.opt_tensors.at("ekspring_ck_mode")[0] > 0.5);
      if (ekspring_->config().centered_marginal_kfac != ck_saved) {
        std::fill(st.kfac_diag.begin(), st.kfac_diag.end(), 0.0);
        std::fill(st.ekfac_diag_ema.begin(), st.ekfac_diag_ema.end(), 0.0);
        st.ekfac_step = 0;
      }
      if (auto it = p.opt_tensors.find("robust_meta");
          it != p.opt_tensors.end() && it->second.size() >= 5) {
        st.prime_mu = it->second[0];
        st.last_ms_lambda = it->second[1];
        st.adaptive_var.ema_energy_var = it->second[2];
        st.adaptive_var.ref_energy_var = it->second[3];
        st.adaptive_var.initialized = (it->second[4] > 0.5);
      } else if (auto it = p.opt_tensors.find("ekspring_adaptive_var");
                 it != p.opt_tensors.end() && it->second.size() >= 3) {
        st.adaptive_var.ema_energy_var = it->second[0];
        st.adaptive_var.ref_energy_var = it->second[1];
        st.adaptive_var.initialized = (it->second[2] > 0.5);
      }
      if (auto it = p.opt_tensors.find("ekspring_adaptive_nc");
          it != p.opt_tensors.end() && it->second.size() == 1 &&
          std::isfinite(it->second[0]) && it->second[0] > 0.0) {
        st.adaptive_nc = it->second[0];
      }
      st.step = opt_step;
      ekspring_->upload_state(ctx_, st);
      if (auto it = p.opt_tensors.find("round2_meta");
          it != p.opt_tensors.end() && it->second.size() >= 11) {
        ferminet::opt::Round2AdaptiveState r2s{};
        r2s.v_fast = it->second[0];
        r2s.v_slow = it->second[1];
        r2s.v_0 = it->second[2];
        r2s.var_steps = static_cast<int>(std::llround(it->second[3]));
        r2s.last_r_spike = it->second[4];
        r2s.last_r_prog = it->second[5];
        r2s.initialized = (it->second[6] > 0.5);
        r2s.cos_ema = it->second[7];
        r2s.cos_initialized = (it->second[8] > 0.5);
        r2s.nc_dyn = it->second[9];
        r2s.nc_initialized = (it->second[10] > 0.5);
        ekspring_->set_round2_state(r2s);
      }
      if (opt_type_ == "adam_ekspring" &&
          p.opt_tensors.find("adam_ek_mu") != p.opt_tensors.end()) {
        auto ast = ekspring_->download_progressive_adam_state(ctx_);
        get("adam_ek_mu", ast.mu);
        get("adam_ek_nu", ast.nu);
        if (auto it = p.opt_tensors.find("adam_ek_meta");
            it != p.opt_tensors.end() && it->second.size() >= 3) {
          ast.adam_step = static_cast<std::int64_t>(it->second[0]);
          ast.nat_fs_ratio_ema = it->second[1];
          ast.last_prog_w = it->second[2];
        }
        ekspring_->upload_progressive_adam_state(ctx_, ast);
      }
    }
  }
  if (lifecycle_ctrl_.enabled()) {
    auto it_lc = p.extra_tensors.find("lifecycle/state");
    if (it_lc != p.extra_tensors.end() && lifecycle_ctrl_.deserialize(it_lc->second)) {
      if (auto it_tr = p.extra_tensors.find("lifecycle/transitions");
          it_tr != p.extra_tensors.end()) {
        lifecycle_ctrl_.deserialize_transitions(it_tr->second);
      }
      if (cfg_.optim.lifecycle.total_iterations > 0) {
        lifecycle_ctrl_.set_horizon(cfg_.optim.lifecycle.total_iterations);
      }
      lifecycle_restored_from_ckpt_ = true;
      const auto lc_ctrl = lifecycle_ctrl_.current_control();
      landscape_telemetry_.current_alpha = lc_ctrl.mcmc_alpha;
      if (auto it_rt = p.extra_tensors.find("lifecycle/runtime");
          it_rt != p.extra_tensors.end() && it_rt->second.size() >= 4) {
        const double saved_alpha =
            std::isfinite(it_rt->second[0]) ? std::clamp(it_rt->second[0], 0.1, 2.0) : 2.0;
        landscape_telemetry_.last_mcmc_alpha = saved_alpha;
        prev_step_was_tempered_ =
            (std::isfinite(it_rt->second[1]) && it_rt->second[1] > 0.5) ||
            (saved_alpha < 2.0 - 1.0e-12);
      } else {
        landscape_telemetry_.last_mcmc_alpha = lc_ctrl.mcmc_alpha;
        prev_step_was_tempered_ = lc_ctrl.tempered_active;
      }
      set_all_vee_homotopy(lc_ctrl.vee_scale, lc_ctrl.vee_soft_eps);
      landscape_telemetry_.last_vee_scale = lc_ctrl.vee_scale;
      landscape_telemetry_.last_vee_soft_eps = lc_ctrl.vee_soft_eps;
      if (ekspring_) {
        ekspring_->set_lifecycle_overrides(
            /*active=*/true, lc_ctrl.use_history, lc_ctrl.history_len, lc_ctrl.alpha_eff,
            lc_ctrl.gauge_weight, lc_ctrl.use_ps_clip, lc_ctrl.use_two_way_damping,
            lc_ctrl.hold_rprog_unity, lc_ctrl.damping_min, lc_ctrl.use_snr_tr,
            lc_ctrl.nc_min, lc_ctrl.nc_max, lc_ctrl.in_polish, lc_ctrl.polish_progress,
            lc_ctrl.damping_max, lc_ctrl.history_gamma, lc_ctrl.history_sigma_fs,
            lc_ctrl.ps_clip_c_o, lc_ctrl.ps_clip_c_e, lc_ctrl.lr_mult);
      }
    } else {
      // External / non-lifecycle checkpoint (e.g. converged 81k-step ekspring ckpt):
      // probe fresh from session_step 0 so PROBE auto-detects converged regime cleanly!
      lifecycle_ctrl_.reset_to_probe();
      lifecycle_restored_from_ckpt_ = false;
      landscape_telemetry_.current_alpha = 2.0;
      landscape_telemetry_.last_mcmc_alpha = 2.0;
      prev_step_was_tempered_ = false;
      set_all_vee_homotopy(1.0, 0.0);
      landscape_telemetry_.last_vee_scale = 1.0;
      landscape_telemetry_.last_vee_soft_eps = 0.0;
      if (ekspring_) {
        ekspring_->clear_lifecycle_overrides();
        ekspring_->reset_two_way_damping_anchor();
      }
    }
  }
  if (second_order_) {
    if (spring_) {
      spring_->clear_dynamic_overrides();
      second_order_->reset_dynamic_state(spring_->current_base_nc(), spring_->current_base_damping());
    } else if (ekspring_) {
      ekspring_->clear_dynamic_overrides();
      second_order_->reset_dynamic_state(ekspring_->current_base_nc(),
                                         ekspring_->current_base_damping());
    }
  }
  const bool has_kfac_curv = (!spinor_wf_) && (kfac_ || kspring_ || ekspring_);
  pending_restore_burn_in_ =
      (cfg_.mcmc.restore_burn_in > 0)
          ? cfg_.mcmc.restore_burn_in
          : ((cfg_.mcmc.restore_burn_in < 0 && !r.sampler_compatible) ? 30 : 0);
  const bool opt_switched = (p.optimizer_type != opt_type_);
  pending_restore_warmup_steps_ =
      (cfg_.optim.restore_warmup_steps > 0)
          ? (has_kfac_curv ? cfg_.optim.restore_warmup_steps : 0)
          : ((cfg_.optim.restore_warmup_steps < 0 && (!r.opt_state_compatible || opt_switched) &&
              has_kfac_curv)
                 ? 10
                 : 0);
  sync_all_shards();

  if (opts_.verbose) {
    std::printf(
        "[gpu_trainer] restored %s (t_init = %lld, opt_state %s, sampler %s%s)\n",
        npz_path.c_str(), static_cast<long long>(t_),
        r.opt_state_compatible ? "restored" : "reset",
        r.sampler_compatible ? "matched" : "switched",
        (pending_restore_burn_in_ > 0 || pending_restore_warmup_steps_ > 0)
            ? (", queued burn_in=" + std::to_string(pending_restore_burn_in_) +
               " warmup=" + std::to_string(pending_restore_warmup_steps_))
                  .c_str()
            : "");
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

void CudaTrainerRunner::update_fde(const ham::FDEPotentialSpec& spec) {
  if (f64_) f64_->update_fde(spec);
  else f32_->update_fde(spec);
}

void CudaTrainerRunner::set_custom_ecp(const std::string& symbol, const ham::ECPAtomSpec& spec) {
  if (f64_) f64_->set_custom_ecp(symbol, spec);
  else f32_->set_custom_ecp(symbol, spec);
}

void CudaTrainerRunner::set_custom_ecps(std::unordered_map<std::string, ham::ECPAtomSpec> specs) {
  if (f64_) f64_->set_custom_ecps(std::move(specs));
  else f32_->set_custom_ecps(std::move(specs));
}

void CudaTrainerRunner::set_pp_per_element(std::unordered_map<std::string, std::string> pp_map) {
  if (f64_) f64_->set_pp_per_element(std::move(pp_map));
  else f32_->set_pp_per_element(std::move(pp_map));
}

void CudaTrainerRunner::set_core_hole_spec(ham::CoreOrbitalSpec spec) {
  if (f64_) f64_->set_core_hole_spec(std::move(spec));
  else f32_->set_core_hole_spec(std::move(spec));
}

void CudaTrainerRunner::set_anchor_references(
    std::vector<std::shared_ptr<const Wavefunction>> refs,
    std::shared_ptr<const Wavefunction> pretrain_target_ref) {
  if (f64_) f64_->set_anchor_references(std::move(refs), std::move(pretrain_target_ref));
  else f32_->set_anchor_references(std::move(refs), std::move(pretrain_target_ref));
}

void CudaTrainerRunner::set_point_group_symmetry(vmc::PointGroupSymmetryConfig symm_cfg) {
  if (f64_) f64_->set_point_group_symmetry(std::move(symm_cfg));
  else f32_->set_point_group_symmetry(std::move(symm_cfg));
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

void CudaTrainerRunner::warmup_curvature(int steps) {
  if (f64_) f64_->warmup_curvature(steps);
  else f32_->warmup_curvature(steps);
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

std::pair<double, double> CudaTrainerRunner::evaluate_ema_energy() {
  return f64_ ? f64_->evaluate_ema_energy() : f32_->evaluate_ema_energy();
}

const LandscapeTelemetry& CudaTrainerRunner::landscape_telemetry() const noexcept {
  return f64_ ? f64_->landscape_telemetry() : f32_->landscape_telemetry();
}

ham::CoreHoleBatchSummary CudaTrainerRunner::evaluate_core_hole() {
  return f64_ ? f64_->evaluate_core_hole() : f32_->evaluate_core_hole();
}

GpuDetDiagnostics CudaTrainerRunner::det_diagnostics() {
  return f64_ ? f64_->det_diagnostics() : f32_->det_diagnostics();
}

GpuPostConvergenceReport CudaTrainerRunner::evaluate_excited_diagnostics(
    std::size_t n_energy_samples,
    std::size_t n_guide_samples,
    bool promote_fp64) {
  return f64_ ? f64_->evaluate_excited_diagnostics(n_energy_samples, n_guide_samples, promote_fp64)
              : f32_->evaluate_excited_diagnostics(n_energy_samples, n_guide_samples, promote_fp64);
}

train::MultiStateEnergyMatrixReport CudaTrainerRunner::evaluate_energy_matrix(
    int num_sweeps,
    int mcmc_steps_per_sweep,
    bool use_ema,
    bool promote_fp64) {
  return f64_ ? f64_->evaluate_energy_matrix(num_sweeps, mcmc_steps_per_sweep, use_ema, promote_fp64)
              : f32_->evaluate_energy_matrix(num_sweeps, mcmc_steps_per_sweep, use_ema, promote_fp64);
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

int CudaTrainerRunner::num_devices() const noexcept {
  return f64_ ? f64_->num_devices() : f32_->num_devices();
}

const std::vector<int>& CudaTrainerRunner::device_ids() const noexcept {
  return f64_ ? f64_->device_ids() : f32_->device_ids();
}

bool CudaTrainerRunner::is_spinor() const noexcept {
  return f64_ ? f64_->is_spinor() : f32_->is_spinor();
}

bool CudaTrainerRunner::has_core_hole() const noexcept {
  return f64_ ? f64_->has_core_hole() : f32_->has_core_hole();
}

std::string CudaTrainerRunner::lifecycle_phase_name() const {
  return f64_ ? f64_->lifecycle_phase_name() : f32_->lifecycle_phase_name();
}

const std::vector<ferminet::opt::LifecycleTransitionEvent>&
CudaTrainerRunner::lifecycle_transitions() const noexcept {
  return f64_ ? f64_->lifecycle_transitions() : f32_->lifecycle_transitions();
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
