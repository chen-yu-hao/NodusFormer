#pragma once

#include <pybind11/functional.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "ferminet/core/tensor.hpp"
#include "ferminet/ham/core_hole.hpp"
#include "ferminet/net/envelopes.hpp"
#include "ferminet/net/jastrow.hpp"
#include "ferminet/net/nodusformer.hpp"
#include "ferminet/opt/optimizers.hpp"
#include "ferminet/train/trainer.hpp"
#include "ferminet/wavefunction.hpp"

#ifdef FERMINET_HAS_CUDA_TRAIN
#include "ferminet/cuda/buffer.hpp"
#include "ferminet/cuda/core_hole.hpp"
#include "ferminet/cuda/ham_vmc.hpp"
#include "ferminet/cuda/net.hpp"
#include "ferminet/cuda/opt.hpp"
#include "ferminet/cuda/relativistic.hpp"
#include "ferminet/cuda/runtime.hpp"
#include "ferminet/cuda/spinor.hpp"
#include "ferminet/cuda/wavefunction.hpp"
#endif

namespace ferminet::bindings {

namespace py = pybind11;
using F64Array = py::array_t<double, py::array::c_style | py::array::forcecast>;

inline core::ConstMatrixView as_matrix(const F64Array& a, std::size_t cols) {
  if (cols == 0)
    throw std::invalid_argument("expected positive column width");
  const py::ssize_t nd = a.ndim();
  const std::size_t n = static_cast<std::size_t>(a.size());
  if (nd == 2) {
    if (static_cast<std::size_t>(a.shape(1)) != cols) {
      throw std::invalid_argument("2D array second dimension does not match expected width");
    }
  } else if (nd == 1) {
    if (n % cols != 0) {
      throw std::invalid_argument("1D array size incompatible with expected width");
    }
  } else {
    throw std::invalid_argument("expected a 1D or 2D array");
  }
  return core::ConstMatrixView(a.data(), n / cols, cols);
}

class InplaceWalkerBuffer {
 public:
  InplaceWalkerBuffer(py::array& arr, std::size_t cols) : cols_(cols) {
    if (cols_ == 0)
      throw std::invalid_argument("expected positive column width");
    if (!arr.writeable()) {
      throw std::invalid_argument("walkers array must be writeable for in-place MCMC step");
    }
    if ((arr.flags() & py::array::c_style) == 0) {
      throw std::invalid_argument("walkers array must be C-contiguous for in-place MCMC step");
    }
    const py::ssize_t nd = arr.ndim();
    const std::size_t n = static_cast<std::size_t>(arr.size());
    if (nd == 2) {
      if (static_cast<std::size_t>(arr.shape(1)) != cols_) {
        throw std::invalid_argument("2D walkers array second dimension does not match coord_dim");
      }
      rows_ = static_cast<std::size_t>(arr.shape(0));
    } else if (nd == 1) {
      if (n != cols_) {
        throw std::invalid_argument("1D walkers array length does not match coord_dim");
      }
      rows_ = 1;
    } else {
      throw std::invalid_argument("walkers array must be 1D [D] or 2D [B, D]");
    }

    if (arr.dtype().is(py::dtype::of<double>())) {
      f64_ptr_ = static_cast<double*>(arr.mutable_data());
    } else if (arr.dtype().is(py::dtype::of<float>())) {
      f32_ptr_ = static_cast<float*>(arr.mutable_data());
      staging_.resize(rows_ * cols_);
      for (std::size_t i = 0; i < staging_.size(); ++i) {
        staging_[i] = static_cast<double>(f32_ptr_[i]);
      }
      f64_ptr_ = staging_.data();
    } else {
      throw std::invalid_argument("walkers array must have dtype float64 or float32");
    }
  }

  core::MatrixView<double> view() noexcept { return core::MatrixView<double>(f64_ptr_, rows_, cols_); }

  void commit() noexcept {
    if (f32_ptr_ != nullptr) {
      for (std::size_t i = 0; i < staging_.size(); ++i) {
        f32_ptr_[i] = static_cast<float>(staging_[i]);
      }
    }
  }

 private:
  std::size_t rows_ = 0;
  std::size_t cols_ = 0;
  double* f64_ptr_ = nullptr;
  float* f32_ptr_ = nullptr;
  std::vector<double> staging_;
};

class InplaceParamBuffer {
 public:
  explicit InplaceParamBuffer(py::array& arr) : size_(static_cast<std::size_t>(arr.size())) {
    if (!arr.writeable()) {
      throw std::invalid_argument("params array must be writeable for in-place optimizer step");
    }
    if ((arr.flags() & py::array::c_style) == 0) {
      throw std::invalid_argument("params array must be C-contiguous for in-place optimizer step");
    }
    if (arr.dtype().is(py::dtype::of<double>())) {
      f64_ptr_ = static_cast<double*>(arr.mutable_data());
    } else if (arr.dtype().is(py::dtype::of<float>())) {
      f32_ptr_ = static_cast<float*>(arr.mutable_data());
      staging_.resize(size_);
      for (std::size_t i = 0; i < size_; ++i) {
        staging_[i] = static_cast<double>(f32_ptr_[i]);
      }
      f64_ptr_ = staging_.data();
    } else {
      throw std::invalid_argument("params array must have dtype float64 or float32");
    }
  }

  double* data() noexcept { return f64_ptr_; }
  std::size_t size() const noexcept { return size_; }

  void commit() noexcept {
    if (f32_ptr_ != nullptr) {
      for (std::size_t i = 0; i < size_; ++i) {
        f32_ptr_[i] = static_cast<float>(staging_[i]);
      }
    }
  }

 private:
  std::size_t size_ = 0;
  double* f64_ptr_ = nullptr;
  float* f32_ptr_ = nullptr;
  std::vector<double> staging_;
};

inline F64Array vec_to_np(const std::vector<double>& v) {
  F64Array out(static_cast<py::ssize_t>(v.size()));
  if (!v.empty()) {
    std::copy(v.begin(), v.end(), out.mutable_data());
  }
  return out;
}

inline F64Array tensor_to_np(const core::Tensor<double>& t) {
  std::vector<py::ssize_t> shape;
  shape.reserve(t.rank());
  for (std::size_t i = 0; i < t.rank(); ++i) {
    shape.push_back(static_cast<py::ssize_t>(t.dim(i)));
  }
  F64Array out(shape);
  if (t.size() > 0)
    std::copy(t.data(), t.data() + t.size(), out.mutable_data());
  return out;
}

inline std::size_t walker_width(const Wavefunction& wf) {
  return wf.system().coord_dim();
}

inline std::size_t checked_coord_ndim(const SystemSpec& sys) {
  if (sys.ndim <= 0) {
    throw std::invalid_argument("SystemSpec.ndim must be positive");
  }
  const std::size_t nd = static_cast<std::size_t>(sys.ndim);
  const std::size_t ne = sys.num_electrons();
  if (ne > 0 && nd > (std::numeric_limits<std::size_t>::max)() / ne) {
    throw std::invalid_argument("SystemSpec coord_dim overflow");
  }
  if (ne * nd != sys.coord_dim()) {
    throw std::invalid_argument("SystemSpec coord_dim mismatch");
  }
  return nd;
}

inline py::dict step_stats_dict(const train::TrainStepStats& s) {
  py::dict d;
  d["step"] = s.step;
  d["energy"] = s.energy;
  d["energy_imag"] = s.energy_imag;
  d["variance"] = s.variance;
  d["ewmean"] = s.ewmean;
  d["ewvar"] = s.ewvar;
  d["pmove"] = s.pmove;
  d["mcmc_width"] = s.mcmc_width;
  d["step_time_ms"] = s.step_time_ms;
  d["mcmc_time_ms"] = s.mcmc_time_ms;
  d["energy_time_ms"] = s.energy_time_ms;
  d["update_time_ms"] = s.update_time_ms;
  d["learning_rate"] = s.opt.learning_rate;
  d["damping"] = s.opt.damping;
  d["step_norm"] = s.opt.step_norm;
  d["oos_fs_norm"] = s.opt.oos_fs_norm;
  d["state_energies"] = s.state_energies;
  d["penalty"] = s.penalty;
  d["symm_penalty"] = s.symm_penalty;
  d["symm_err"] = s.symm_err;
  d["symm_var"] = s.symm_var;
  d["symm_op_means"] = s.symm_op_means;
  d["s2"] = s.s2;
  d["spin_pmove"] = s.spin_pmove;
  d["ema_energy"] = s.ema_energy;
  d["zora_d_ibp"] = s.zora_d_ibp;
  d["zora_d"] = s.zora_d;
  d["zora_scaled_energy"] = s.zora_scaled_energy;
  d["e_so"] = s.e_so;
  d["sz"] = s.sz;
  d["lz"] = s.lz;
  d["jz"] = s.jz;
  d["bp_sso"] = s.bp_sso;
  d["bp_soo"] = s.bp_soo;
  d["bp_so_2e"] = s.bp_so_2e;
  d["bp_mv"] = s.bp_mv;
  d["bp_d1"] = s.bp_d1;
  d["bp_d2"] = s.bp_d2;
  d["bp_ssc"] = s.bp_ssc;
  d["bp_oo"] = s.bp_oo;
  d["bp_total"] = s.bp_total;
  d["has_core_hole"] = s.has_core_hole;
  if (s.has_core_hole) {
    d["e_h"] = s.core_hole_e_h;
    d["n_chi"] = s.core_hole_n_chi;
    d["var_e_h"] = s.core_hole_var_e_h;
    d["var_lam_n"] = s.core_hole_var_lam_n;
    d["max_chi_excl"] = s.core_hole_max_chi_excl;
    d["lam"] = s.core_hole_lam;
  }
  if (s.lifecycle_phase >= 0) {
    d["lifecycle_phase"] = s.lifecycle_phase;
    d["lifecycle_phase_name"] =
        std::string(opt::lifecycle_phase_name(static_cast<opt::LifecyclePhase>(s.lifecycle_phase)));
  }
  return d;
}

inline py::dict core_hole_summary_dict(const ham::CoreHoleBatchSummary& r) {
  py::dict d;
  d["e_h"] = r.e_h;
  d["n_chi"] = r.n_chi;
  d["var_e_h"] = r.var_e_h;
  d["var_lam_n"] = r.var_lam_n;
  d["max_chi_excl"] = r.max_chi_excl;
  d["lam"] = r.lam;
  return d;
}

inline py::dict energy_matrix_report_dict(const train::MultiStateEnergyMatrixReport& r) {
  py::dict d;
  d["num_states"] = r.num_states;
  d["num_samples"] = r.num_samples;
  d["num_valid_samples"] = r.num_valid_samples;
  d["num_sweeps"] = r.num_sweeps;
  d["trace_energy"] = r.trace_energy;
  d["trace_variance"] = r.trace_variance;
  d["trace_se"] = r.trace_se;
  d["max_imag_eigval"] = r.max_imag_eigval;
  d["asymmetry_norm"] = r.asymmetry_norm;
  d["mean_pmove"] = r.mean_pmove;
  d["used_ema_params"] = r.used_ema_params;
  d["promoted_fp64"] = r.promoted_fp64;
  d["eig_info"] = r.eig_info;
  d["energy_matrix"] = tensor_to_np(r.energy_matrix);
  d["energy_matrix_se"] = tensor_to_np(r.energy_matrix_se);
  d["diag_energies"] = vec_to_np(r.diag_energies);
  d["eigenvalues_re"] = vec_to_np(r.eigenvalues_re);
  d["eigenvalues_im"] = vec_to_np(r.eigenvalues_im);
  d["eigenvalues_se"] = vec_to_np(r.eigenvalues_se);
  d["excitation_energies"] = vec_to_np(r.excitation_energies);
  d["excitation_energies_se"] = vec_to_np(r.excitation_energies_se);
  d["eigenvectors_re"] = tensor_to_np(r.eigenvectors_re);
  d["eigenvectors_im"] = tensor_to_np(r.eigenvectors_im);
  return d;
}

inline py::dict opt_stats_dict(const opt::OptimizerStepStats& s) {
  py::dict d;
  d["step"] = s.step;
  d["loss"] = s.loss_re;
  d["variance"] = s.variance;
  d["learning_rate"] = s.learning_rate;
  d["damping"] = s.damping;
  d["step_norm"] = s.step_norm;
  d["trust_scale"] = s.trust_scale;
  d["oos_fs_norm"] = s.oos_fs_norm;
  return d;
}

inline py::dict bench_report_dict(const train::BenchmarkReport& r) {
  py::dict d;
  d["batch_size"] = r.batch_size;
  d["num_params"] = r.num_params;
  d["num_threads"] = r.num_threads;
  d["log_psi_ms"] = r.log_psi_ms;
  d["local_energy_ms"] = r.local_energy_ms;
  d["mcmc_ms"] = r.mcmc_ms;
  d["param_grad_ms"] = r.param_grad_ms;
  d["train_step_ms"] = r.train_step_ms;
  return d;
}

inline net::EnvelopeKind parse_envelope(const std::string& n) {
  if (n == "isotropic")
    return net::EnvelopeKind::kIsotropic;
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
  throw std::invalid_argument("unknown envelope: " + n);
}

inline net::JastrowKind parse_jastrow(const std::string& n) {
  if (n == "spatial_ee")
    return net::JastrowKind::kSpatialEE;
  if (n == "simple_ee")
    return net::JastrowKind::kSimpleEE;
  if (n == "none")
    return net::JastrowKind::kNone;
  throw std::invalid_argument("unknown jastrow: " + n);
}

inline std::string envelope_kind_str(net::EnvelopeKind k) {
  switch (k) {
    case net::EnvelopeKind::kIsotropic:
      return "isotropic";
    case net::EnvelopeKind::kDiagonal:
      return "diagonal";
    case net::EnvelopeKind::kFull:
      return "full";
    case net::EnvelopeKind::kBottleneck:
      return "bottleneck";
    case net::EnvelopeKind::kNull:
      return "null";
    case net::EnvelopeKind::kSto:
      return "sto";
    case net::EnvelopeKind::kStoPoly:
      return "sto_poly";
    case net::EnvelopeKind::kPbcMultiwave:
      return "multiwave";
  }
  return "isotropic";
}

inline std::string jastrow_kind_str(net::JastrowKind k) {
  switch (k) {
    case net::JastrowKind::kNone:
      return "none";
    case net::JastrowKind::kSimpleEE:
      return "simple_ee";
    case net::JastrowKind::kSpatialEE:
      return "spatial_ee";
  }
  return "simple_ee";
}

inline bool param_blocks_equal(const std::vector<ParamBlockMeta>& a, const std::vector<ParamBlockMeta>& b) {
  if (a.size() != b.size())
    return false;
  for (std::size_t i = 0; i < a.size(); ++i) {
    const auto& x = a[i];
    const auto& y = b[i];
    if (x.name != y.name || x.offset != y.offset || x.size != y.size || x.in_dim != y.in_dim ||
        x.out_dim != y.out_dim || x.repeat_count != y.repeat_count || x.has_bias != y.has_bias ||
        x.bias_offset != y.bias_offset || x.weight_decay != y.weight_decay || x.kfac_type != y.kfac_type ||
        x.shape != y.shape) {
      return false;
    }
  }
  return true;
}

#ifdef FERMINET_HAS_CUDA
inline py::dict det_diagnostics_dict(const cuda::GpuDetDiagnostics& r) {
  py::dict d;
  d["num_walkers"] = r.num_walkers;
  d["num_dets"] = r.num_dets;
  d["k_eff_walker"] = r.k_eff_walker;
  d["k_eff_global"] = r.k_eff_global;
  d["active_dets"] = r.active_dets;
  d["dead_dets"] = r.dead_dets;
  d["min_delta_logdet"] = r.min_delta_logdet;
  d["sign_cancellation"] = r.sign_cancellation;
  d["det_log_weights"] = vec_to_np(r.det_log_weights);
  d["det_mean_probs"] = vec_to_np(r.det_mean_probs);
  d["det_median_logdets"] = vec_to_np(r.det_median_logdets);
  return d;
}
#endif

#ifdef FERMINET_HAS_CUDA_TRAIN
inline std::shared_ptr<cuda::CudaContext> ensure_ctx(std::shared_ptr<cuda::CudaContext> ctx, int device_id = 0) {
  if (ctx)
    return ctx;
  return std::make_shared<cuda::CudaContext>(device_id, 256ULL * 1024ULL * 1024ULL,
                                             cuda::MatmulPrecision::kDefaultFp32);
}

inline void check_same_cuda_device(const cuda::CudaContext& a, const cuda::CudaContext& b, const char* op) {
  if (a.device_id() != b.device_id()) {
    throw std::invalid_argument(std::string(op) + ": CUDA device_id mismatch (" + std::to_string(a.device_id()) +
                                " vs " + std::to_string(b.device_id()) + ")");
  }
}

class ScopedCudaContextLock {
 public:
  explicit ScopedCudaContextLock(const cuda::CudaContext& ctx) : lock_(ctx.mutex()) { ctx.bind_device(); }

  ScopedCudaContextLock(const ScopedCudaContextLock&) = delete;
  ScopedCudaContextLock& operator=(const ScopedCudaContextLock&) = delete;

 private:
  std::lock_guard<std::recursive_mutex> lock_;
};

inline void lock_two_contexts_and_bind(const cuda::CudaContext& a,
                                       const cuda::CudaContext& b,
                                       std::unique_lock<std::recursive_mutex>& lk_a,
                                       std::unique_lock<std::recursive_mutex>& lk_b) {
  if (&a == &b) {
    lk_a = std::unique_lock<std::recursive_mutex>(a.mutex());
    a.bind_device();
  } else if (&a < &b) {
    lk_a = std::unique_lock<std::recursive_mutex>(a.mutex());
    lk_b = std::unique_lock<std::recursive_mutex>(b.mutex());
    a.bind_device();
  } else {
    lk_b = std::unique_lock<std::recursive_mutex>(b.mutex());
    lk_a = std::unique_lock<std::recursive_mutex>(a.mutex());
    a.bind_device();
  }
}

template <typename T>
inline void upload_from_f64(cuda::CudaContext& ctx, const double* src, std::size_t n, cuda::DeviceBuffer<T>& dst) {
  if (n == 0)
    return;
  ScopedCudaContextLock lk(ctx);
  if constexpr (std::is_same_v<T, double>) {
    dst.upload(src, n, ctx.stream());
    ctx.synchronize();
  } else {
    T* stg = ctx.staging_ptr<T>(n);
    for (std::size_t i = 0; i < n; ++i)
      stg[i] = static_cast<T>(src[i]);
    dst.upload(stg, n, ctx.stream());
    ctx.synchronize();
  }
}

template <typename T>
inline void download_to_f64(cuda::CudaContext& ctx, const cuda::DeviceBuffer<T>& src, std::size_t n, double* dst) {
  if (n == 0)
    return;
  ScopedCudaContextLock lk(ctx);
  if constexpr (std::is_same_v<T, double>) {
    src.download(dst, n, ctx.stream());
    ctx.synchronize();
  } else {
    T* stg = ctx.staging_ptr<T>(n);
    src.download(stg, n, ctx.stream());
    ctx.synchronize();
    for (std::size_t i = 0; i < n; ++i)
      dst[i] = static_cast<double>(stg[i]);
  }
}

template <typename T>
struct PyGpuWavefunction {
  std::shared_ptr<cuda::CudaContext> ctx;
  std::unique_ptr<cuda::GpuWavefunction<T>> wf;
  virtual ~PyGpuWavefunction() = default;
};

template <typename T>
struct PyGpuFermiNet final : PyGpuWavefunction<T> {};

template <typename T>
struct PyGpuLapNet final : PyGpuWavefunction<T> {};

template <typename T>
struct PyGpuPsiformer final : PyGpuWavefunction<T> {};

template <typename T>
struct PyGpuNodusFormer final : PyGpuWavefunction<T> {};

template <typename T>
struct PyGpuFirNodusFormer final : PyGpuWavefunction<T> {};

template <typename T>
struct PyGpuSpinorWavefunction final : PyGpuWavefunction<T> {
  cuda::GpuSpinorWavefunction<T>* spinor = nullptr;
};
#endif

// Shared helper to apply `py::kwargs` into `net::NodusFormerConfig` (with optional extraction of
// `seed` and CUDA `ctx` / `device_id` when `allow_cuda_args == true`).
inline std::size_t checked_nonneg_size(const py::handle& val, const char* key) {
  const long long v = val.cast<long long>();
  if (v < 0) {
    throw std::invalid_argument(std::string("NodusFormerConfig: ") + key + " must be >= 0");
  }
  return static_cast<std::size_t>(v);
}

inline void populate_nodusformer_config_from_kwargs(const py::kwargs& kwargs,
                                                    net::NodusFormerConfig& c,
                                                    std::uint64_t& seed_out
#ifdef FERMINET_HAS_CUDA_TRAIN
                                                    ,
                                                    bool allow_cuda_args = false,
                                                    std::shared_ptr<cuda::CudaContext>* ctx_out = nullptr,
                                                    int* device_id_out = nullptr
#endif
) {
  for (auto item : kwargs) {
    const std::string key = py::str(item.first);
    const py::handle val = item.second;
    if (key == "determinants") {
      c.determinants = checked_nonneg_size(val, "determinants");
    } else if (key == "states") {
      c.states = checked_nonneg_size(val, "states");
    } else if (key == "bias_orbitals") {
      c.bias_orbitals = val.cast<bool>();
    } else if (key == "rescale_inputs") {
      c.feature_layer.rescale_inputs = val.cast<bool>();
    } else if (key == "zora_features") {
      c.feature_layer.zora_features = val.cast<bool>();
    } else if (key == "include_r_ae") {
      c.feature_layer.include_r_ae = val.cast<bool>();
    } else if (key == "envelope") {
      c.envelope.kind = parse_envelope(val.cast<std::string>());
    } else if (key == "jastrow") {
      c.jastrow = parse_jastrow(val.cast<std::string>());
    } else if (key == "num_layers") {
      c.num_layers = checked_nonneg_size(val, "num_layers");
    } else if (key == "embed_dim") {
      c.embed_dim = checked_nonneg_size(val, "embed_dim");
    } else if (key == "num_heads") {
      c.num_heads = checked_nonneg_size(val, "num_heads");
    } else if (key == "heads_dim") {
      c.heads_dim = checked_nonneg_size(val, "heads_dim");
    } else if (key == "qk_dim") {
      c.qk_dim = checked_nonneg_size(val, "qk_dim");
    } else if (key == "mlp_hidden_dims") {
      const auto dims = val.cast<std::vector<long long>>();
      c.mlp_hidden_dims.clear();
      c.mlp_hidden_dims.reserve(dims.size());
      for (long long d : dims) {
        if (d < 0)
          throw std::invalid_argument("mlp_hidden_dims entries must be >= 0");
        c.mlp_hidden_dims.push_back(static_cast<std::size_t>(d));
      }
    } else if (key == "dense_steps") {
      if (val.is_none()) {
        c.dense_steps = std::nullopt;
      } else {
        const auto steps = val.cast<std::vector<long long>>();
        std::vector<std::size_t> out;
        out.reserve(steps.size());
        for (long long s : steps) {
          if (s < 0)
            throw std::invalid_argument("dense_steps entries must be >= 0");
          out.push_back(static_cast<std::size_t>(s));
        }
        c.dense_steps = std::move(out);
      }
    } else if (key == "use_layer_norm") {
      c.use_layer_norm = val.cast<bool>();
    } else if (key == "lowrank_rank") {
      c.lowrank_rank = checked_nonneg_size(val, "lowrank_rank");
    } else if (key == "use_neural_pair_jastrow") {
      c.use_neural_pair_jastrow = val.cast<bool>();
    } else if (key == "pair_jastrow_ctx_dim") {
      c.pair_jastrow_ctx_dim = checked_nonneg_size(val, "pair_jastrow_ctx_dim");
    } else if (key == "pair_jastrow_hidden_dim") {
      c.pair_jastrow_hidden_dim = checked_nonneg_size(val, "pair_jastrow_hidden_dim");
    } else if (key == "pair_jastrow_scale") {
      c.pair_jastrow_scale = val.cast<double>();
    } else if (key == "pair_jastrow_r0") {
      c.pair_jastrow_r0 = val.cast<double>();
    } else if (key == "pair_jastrow_cutoff") {
      c.pair_jastrow_cutoff = val.cast<double>();
    } else if (key == "attn_mode") {
      c.attn_mode = val.cast<std::string>();
    } else if (key == "use_attn_out_proj") {
      c.use_attn_out_proj = val.cast<bool>();
    } else if (key == "use_det_weights") {
      c.use_det_weights = val.cast<bool>();
    } else if (key == "envelope_sigma_min") {
      c.envelope_sigma_min = val.cast<double>();
    } else if (key == "pair_rbf_profile") {
      c.pair_rbf_profile = val.cast<std::string>();
    } else if (key == "use_l0_residual") {
      c.use_l0_residual = val.cast<bool>();
    } else if (key == "use_mb_jastrow") {
      c.use_mb_jastrow = val.cast<bool>();
    } else if (key == "mb_jastrow_hidden_dim") {
      c.mb_jastrow_hidden_dim = checked_nonneg_size(val, "mb_jastrow_hidden_dim");
    } else if (key == "use_en_jastrow") {
      c.use_en_jastrow = val.cast<bool>();
    } else if (key == "en_jastrow_init_cusp_frac") {
      c.en_jastrow_init_cusp_frac = val.cast<double>();
    } else if (key == "normalize_envelope_pi") {
      c.normalize_envelope_pi = val.cast<bool>();
    } else if (key == "normalize_lowrank_heads") {
      c.normalize_lowrank_heads = val.cast<bool>();
    } else if (key == "zora_envelope_init") {
      c.zora_envelope_init = val.cast<bool>();
    } else if (key == "lowrank_v_kfac_kronecker") {
      c.lowrank_v_kfac_kronecker = val.cast<bool>();
    } else if (key == "state_scale") {
      c.state_scale = val.cast<std::vector<double>>();
    } else if (key == "seed") {
      seed_out = val.cast<std::uint64_t>();
#ifdef FERMINET_HAS_CUDA_TRAIN
    } else if (allow_cuda_args && key == "ctx") {
      if (ctx_out != nullptr) {
        *ctx_out = val.is_none() ? nullptr : val.cast<std::shared_ptr<cuda::CudaContext>>();
      }
    } else if (allow_cuda_args && key == "device_id") {
      if (device_id_out != nullptr)
        *device_id_out = val.cast<int>();
#endif
    } else {
      throw py::type_error("NodusFormer: unexpected keyword argument '" + key + "'");
    }
  }
}

void bind_system_config(py::module_& m);
void bind_wavefunctions(py::module_& m);
void bind_hamiltonian_fde(py::module_& m);
void bind_excited_relativistic(py::module_& m);
void bind_opt_train_cpu(py::module_& m);
void bind_cuda_wf(py::module_& m);
void bind_cuda_ham_opt(py::module_& m);
void bind_cuda_trainer(py::module_& m);

}  // namespace ferminet::bindings
