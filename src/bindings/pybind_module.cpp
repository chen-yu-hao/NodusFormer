// Python bindings for ferminet_cpp (pybind11). All heavy CPU & CUDA calls release the GIL.
#include <pybind11/functional.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <cstring>
#if defined(__linux__)
#include <dlfcn.h>
#endif
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#if defined(__linux__) && defined(FERMINET_USE_MKL)
#include <dlfcn.h>
#include <link.h>
#endif

#include "ferminet/core/linalg.hpp"
#include "ferminet/core/parallel.hpp"
#include "ferminet/ham/core_hole.hpp"
#include "ferminet/ham/fde.hpp"
#include "ferminet/ham/gen_ecp.hpp"
#include "ferminet/ham/gto.hpp"
#include "ferminet/ham/hamiltonian.hpp"
#include "ferminet/ham/hf.hpp"
#include "ferminet/ham/relativistic.hpp"
#include "ferminet/ham/scf.hpp"
#include "ferminet/net/ferminet.hpp"
#include "ferminet/net/fir_nodusformer.hpp"
#include "ferminet/net/nodusformer.hpp"
#include "ferminet/net/psiformer.hpp"
#include "ferminet/net/spinor.hpp"
#include "ferminet/opt/config.hpp"
#include "ferminet/opt/optimizers.hpp"
#include "ferminet/train/trainer.hpp"
#include "ferminet/vmc/loss.hpp"
#include "ferminet/vmc/samplers.hpp"

#ifdef FERMINET_HAS_CUDA_TRAIN
#include "ferminet/cuda/core_hole.hpp"
#include "ferminet/cuda/ham_vmc.hpp"
#include "ferminet/cuda/net.hpp"
#include "ferminet/cuda/opt.hpp"
#include "ferminet/cuda/relativistic.hpp"
#include "ferminet/cuda/runtime.hpp"
#include "ferminet/cuda/spinor.hpp"
#include "ferminet/cuda/trainer.hpp"
#include "ferminet/cuda/wavefunction.hpp"
#endif

namespace py = pybind11;
using namespace ferminet;

namespace {

using F64Array = py::array_t<double, py::array::c_style | py::array::forcecast>;

/// View a numpy array as `[rows, cols]` row-major matrix (zero-copy after forcecast).
core::ConstMatrixView as_matrix(const F64Array& a, std::size_t cols) {
  if (cols == 0) throw std::invalid_argument("expected positive column width");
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

/// RAII adapter for in-place `[B, cols]` walker arrays: rejects read-only or non-C-contiguous
/// views (preventing silent `forcecast` copy discard), operates zero-copy on `float64`, and
/// writes back in-place when given a C-contiguous writeable `float32` array.
class InplaceWalkerBuffer {
 public:
  InplaceWalkerBuffer(py::array& arr, std::size_t cols) : cols_(cols) {
    if (cols_ == 0) throw std::invalid_argument("expected positive column width");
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

  core::MatrixView<double> view() noexcept {
    return core::MatrixView<double>(f64_ptr_, rows_, cols_);
  }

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

/// RAII adapter for in-place flat parameter vectors (`AdamOptimizer.step`): rejects read-only
/// or non-C-contiguous arrays, operates zero-copy on `float64`, and writes back in-place on `float32`.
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

F64Array vec_to_np(const std::vector<double>& v) {
  F64Array out(static_cast<py::ssize_t>(v.size()));
  std::copy(v.begin(), v.end(), out.mutable_data());
  return out;
}

F64Array tensor_to_np(const core::Tensor<double>& t) {
  std::vector<py::ssize_t> shape;
  for (std::size_t i = 0; i < t.rank(); ++i) shape.push_back(static_cast<py::ssize_t>(t.dim(i)));
  F64Array out(shape);
  if (t.size() > 0) std::copy(t.data(), t.data() + t.size(), out.mutable_data());
  return out;
}

std::size_t walker_width(const Wavefunction& wf) { return wf.system().coord_dim(); }

py::dict step_stats_dict(const train::TrainStepStats& s) {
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
    d["lifecycle_phase_name"] = std::string(
        opt::lifecycle_phase_name(static_cast<opt::LifecyclePhase>(s.lifecycle_phase)));
  }
  return d;
}

py::dict core_hole_summary_dict(const ham::CoreHoleBatchSummary& r) {
  py::dict d;
  d["e_h"] = r.e_h;
  d["n_chi"] = r.n_chi;
  d["var_e_h"] = r.var_e_h;
  d["var_lam_n"] = r.var_lam_n;
  d["max_chi_excl"] = r.max_chi_excl;
  d["lam"] = r.lam;
  return d;
}

py::dict energy_matrix_report_dict(const train::MultiStateEnergyMatrixReport& r) {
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

#ifdef FERMINET_HAS_CUDA
py::dict det_diagnostics_dict(const cuda::GpuDetDiagnostics& r) {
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

py::dict opt_stats_dict(const opt::OptimizerStepStats& s) {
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

py::dict bench_report_dict(const train::BenchmarkReport& r) {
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

net::EnvelopeKind parse_envelope(const std::string& n) {
  if (n == "isotropic") return net::EnvelopeKind::kIsotropic;
  if (n == "diagonal") return net::EnvelopeKind::kDiagonal;
  if (n == "full") return net::EnvelopeKind::kFull;
  if (n == "bottleneck") return net::EnvelopeKind::kBottleneck;
  if (n == "null") return net::EnvelopeKind::kNull;
  if (n == "sto") return net::EnvelopeKind::kSto;
  if (n == "sto_poly") return net::EnvelopeKind::kStoPoly;
  if (n == "multiwave") return net::EnvelopeKind::kPbcMultiwave;
  throw std::invalid_argument("unknown envelope: " + n);
}

net::JastrowKind parse_jastrow(const std::string& n) {
  if (n == "spatial_ee") return net::JastrowKind::kSpatialEE;
  if (n == "simple_ee") return net::JastrowKind::kSimpleEE;
  if (n == "none") return net::JastrowKind::kNone;
  throw std::invalid_argument("unknown jastrow: " + n);
}

std::string envelope_kind_str(net::EnvelopeKind k) {
  switch (k) {
    case net::EnvelopeKind::kIsotropic: return "isotropic";
    case net::EnvelopeKind::kDiagonal: return "diagonal";
    case net::EnvelopeKind::kFull: return "full";
    case net::EnvelopeKind::kBottleneck: return "bottleneck";
    case net::EnvelopeKind::kNull: return "null";
    case net::EnvelopeKind::kSto: return "sto";
    case net::EnvelopeKind::kStoPoly: return "sto_poly";
    case net::EnvelopeKind::kPbcMultiwave: return "multiwave";
  }
  return "isotropic";
}

std::string jastrow_kind_str(net::JastrowKind k) {
  switch (k) {
    case net::JastrowKind::kNone: return "none";
    case net::JastrowKind::kSimpleEE: return "simple_ee";
    case net::JastrowKind::kSpatialEE: return "spatial_ee";
  }
  return "simple_ee";
}

/// Shared-ownership holder so Python-side evaluators keep their wavefunction/hamiltonian alive.
struct LossHolder {
  std::shared_ptr<ham::LocalEnergyEvaluator> ham;
  std::shared_ptr<Wavefunction> wf;
  std::unique_ptr<vmc::VmcLossEvaluator> loss;
};

#ifdef FERMINET_HAS_CUDA_TRAIN

std::shared_ptr<cuda::CudaContext> ensure_ctx(std::shared_ptr<cuda::CudaContext> ctx, int device_id = 0) {
  if (ctx) return ctx;
  return std::make_shared<cuda::CudaContext>(device_id, 256ULL * 1024ULL * 1024ULL,
                                             cuda::MatmulPrecision::kDefaultFp32);
}

template <typename T>
void upload_from_f64(cuda::CudaContext& ctx, const double* src, std::size_t n, cuda::DeviceBuffer<T>& dst) {
  if constexpr (std::is_same_v<T, double>) {
    dst.upload(src, n, ctx.stream());
  } else {
    std::vector<T> tmp(n);
    for (std::size_t i = 0; i < n; ++i) tmp[i] = static_cast<T>(src[i]);
    dst.upload(tmp.data(), n, ctx.stream());
  }
}

template <typename T>
void download_to_f64(cuda::CudaContext& ctx, const cuda::DeviceBuffer<T>& src, std::size_t n, double* dst) {
  if constexpr (std::is_same_v<T, double>) {
    src.download(dst, n, ctx.stream());
    ctx.synchronize();
  } else {
    std::vector<T> tmp(n);
    src.download(tmp.data(), n, ctx.stream());
    ctx.synchronize();
    for (std::size_t i = 0; i < n; ++i) dst[i] = static_cast<double>(tmp[i]);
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

template <typename T>
struct PyGpuRelativisticEngine {
  std::shared_ptr<cuda::CudaContext> ctx;
  std::unique_ptr<cuda::GpuRelativisticEngine<T>> eng;
};

template <typename T>
struct PyGpuLocalEnergy {
  std::shared_ptr<cuda::CudaContext> ctx;
  std::unique_ptr<cuda::GpuLocalEnergy<T>> ham;
};

template <typename T>
struct PyGpuCoreHoleProjector {
  std::shared_ptr<cuda::CudaContext> ctx;
  std::unique_ptr<cuda::GpuCoreHoleProjector<T>> proj;
};

template <typename T>
struct PyGpuSampler {
  std::shared_ptr<cuda::CudaContext> ctx;
  std::unique_ptr<cuda::GpuSampler<T>> sampler;
  cuda::GpuSamplerState<T> state;
  cuda::DeviceBuffer<T> d_walkers;
  std::size_t vram_batch = 0;
  double default_width = 0.02;
};

template <typename T>
struct PyGpuSpringOptimizer {
  std::shared_ptr<cuda::CudaContext> ctx;
  std::unique_ptr<cuda::opt::GpuSpringOptimizer<T>> opt;
  cuda::GpuLossClipper<T> clipper;
  cuda::DeviceBuffer<T> d_O;
  cuda::DeviceBuffer<T> d_eps_bar;
  cuda::DeviceBuffer<T> d_ones_b;
};

template <typename T>
struct PyGpuKfacOptimizer {
  std::shared_ptr<cuda::CudaContext> ctx;
  std::unique_ptr<cuda::opt::GpuKfacOptimizer<T>> opt;
  cuda::GpuLossClipper<T> clipper;
  cuda::DeviceKfacStats<T> stats;
  cuda::DeviceBuffer<T> d_grad;
  cuda::DeviceBuffer<T> d_weights;
};

template <typename T>
void register_gpu_precision_bindings(py::module_& m, const std::string& sfx) {
  const std::string wf_base_name = "GpuWavefunction" + sfx;
  const std::string fn_name = "GpuFermiNet" + sfx;
  const std::string ps_name = "GpuPsiformer" + sfx;
  const std::string nf_name = "GpuNodusFormer" + sfx;
  const std::string fnf_name = "GpuFirNodusFormer" + sfx;
  const std::string ham_name = "GpuLocalEnergy" + sfx;
  const std::string ch_name = "GpuCoreHoleProjector" + sfx;
  const std::string samp_name = "GpuSampler" + sfx;
  const std::string spr_name = "GpuSpringOptimizer" + sfx;
  const std::string kf_name = "GpuKfacOptimizer" + sfx;

  py::class_<PyGpuWavefunction<T>, std::shared_ptr<PyGpuWavefunction<T>>>(m, wf_base_name.c_str())
      .def_property_readonly("num_params", [](const PyGpuWavefunction<T>& w) { return w.wf->num_params(); })
      .def_property_readonly("num_states", [](const PyGpuWavefunction<T>& w) { return w.wf->num_states(); })
      .def_property_readonly("full_det", [](const PyGpuWavefunction<T>& w) { return w.wf->full_det(); })
      .def_property_readonly("determinants", [](const PyGpuWavefunction<T>& w) { return w.wf->determinants(); })
      .def_property_readonly("system", [](const PyGpuWavefunction<T>& w) { return w.wf->system(); })
      .def_property_readonly("context", [](const PyGpuWavefunction<T>& w) { return w.ctx; })
      .def_property_readonly("last_chunk_sizes", [](const PyGpuWavefunction<T>& w) {
             return w.wf->last_chunk_sizes();
           }, "Largest chunk used by forward, Jet, VJP and pretraining in the last call to each.")
      .def("set_workspace_budget", [](PyGpuWavefunction<T>& w, std::size_t bytes) {
             w.wf->set_workspace_budget(bytes);
           }, py::arg("bytes"))
      .def("set_chunk_sizes", [](PyGpuWavefunction<T>& w, std::size_t lp, std::size_t jt,
                                 std::size_t vj, std::size_t coord) {
             w.wf->set_chunk_sizes(lp, jt, vj, coord);
           }, py::arg("log_psi_chunk") = 4096, py::arg("jet_chunk") = 256,
              py::arg("vjp_chunk") = 256, py::arg("coordinate_chunk") = 0)
      .def("get_params", [](const PyGpuWavefunction<T>& w) {
             F64Array out(static_cast<py::ssize_t>(w.wf->num_params()));
             { py::gil_scoped_release nogil; w.wf->download_params(*w.ctx, out.mutable_data()); }
             return out;
           })
      .def("set_params", [](PyGpuWavefunction<T>& w, F64Array p) {
             if (static_cast<std::size_t>(p.size()) != w.wf->num_params()) {
               throw std::invalid_argument("param size mismatch");
             }
             py::gil_scoped_release nogil;
             w.wf->upload_params(*w.ctx, p.data());
           })
      .def("log_psi", [](const PyGpuWavefunction<T>& w, F64Array pos) {
             const std::size_t D = w.wf->system().coord_dim();
             const core::ConstMatrixView X = as_matrix(pos, D);
             const std::size_t B = X.rows();
             F64Array sign(static_cast<py::ssize_t>(B)), logabs(static_cast<py::ssize_t>(B));
             {
               py::gil_scoped_release nogil;
               cuda::DeviceBuffer<T> d_R(B * D), d_s(B), d_la(B);
               upload_from_f64(*w.ctx, X.data(), B * D, d_R);
               w.wf->eval_log_psi_batch(*w.ctx, B, d_R.data(), d_s.data(), d_la.data());
               download_to_f64(*w.ctx, d_s, B, sign.mutable_data());
               download_to_f64(*w.ctx, d_la, B, logabs.mutable_data());
             }
             return py::make_tuple(sign, logabs);
           }, py::arg("positions"))
      .def("val_grad", [](const PyGpuWavefunction<T>& w, F64Array pos) {
             const std::size_t D = w.wf->system().coord_dim();
             const core::ConstMatrixView X = as_matrix(pos, D);
             const std::size_t B = X.rows();
             F64Array sign(static_cast<py::ssize_t>(B)), logabs(static_cast<py::ssize_t>(B));
             F64Array grad({static_cast<py::ssize_t>(B), static_cast<py::ssize_t>(D)});
             {
               py::gil_scoped_release nogil;
               cuda::DeviceBuffer<T> d_R(B * D), d_s(B), d_la(B), d_g(B * D);
               upload_from_f64(*w.ctx, X.data(), B * D, d_R);
               w.wf->eval_val_grad_batch(*w.ctx, B, d_R.data(), d_s.data(), d_la.data(), d_g.data());
               download_to_f64(*w.ctx, d_s, B, sign.mutable_data());
               download_to_f64(*w.ctx, d_la, B, logabs.mutable_data());
               download_to_f64(*w.ctx, d_g, B * D, grad.mutable_data());
             }
             return py::make_tuple(sign, logabs, grad);
           }, py::arg("positions"))
      .def("jet", [](const PyGpuWavefunction<T>& w, F64Array pos) {
             const std::size_t D = w.wf->system().coord_dim();
             const core::ConstMatrixView X = as_matrix(pos, D);
             const std::size_t B = X.rows();
             F64Array sign(static_cast<py::ssize_t>(B)), logabs(static_cast<py::ssize_t>(B)),
                      lap(static_cast<py::ssize_t>(B));
             F64Array grad({static_cast<py::ssize_t>(B), static_cast<py::ssize_t>(D)});
             {
               py::gil_scoped_release nogil;
               cuda::DeviceBuffer<T> d_R(B * D), d_s(B), d_la(B), d_g(B * D), d_lp(B);
               upload_from_f64(*w.ctx, X.data(), B * D, d_R);
               w.wf->eval_jet_batch(*w.ctx, B, d_R.data(), d_s.data(), d_la.data(), d_g.data(), d_lp.data());
               download_to_f64(*w.ctx, d_s, B, sign.mutable_data());
               download_to_f64(*w.ctx, d_la, B, logabs.mutable_data());
               download_to_f64(*w.ctx, d_g, B * D, grad.mutable_data());
               download_to_f64(*w.ctx, d_lp, B, lap.mutable_data());
             }
             return py::make_tuple(sign, logabs, grad, lap);
           }, py::arg("positions"))
      .def("param_grad", [](const PyGpuWavefunction<T>& w, F64Array pos, py::object weights, bool return_scores) {
             const std::size_t D = w.wf->system().coord_dim();
             const core::ConstMatrixView X = as_matrix(pos, D);
             const std::size_t B = X.rows();
             const std::size_t P = w.wf->num_params();
             F64Array grad(static_cast<py::ssize_t>(P));
             F64Array scores;
             if (return_scores) {
               scores = F64Array({static_cast<py::ssize_t>(B), static_cast<py::ssize_t>(P)});
             }
             bool has_w = !weights.is_none();
             F64Array w_arr;
             if (has_w) {
               w_arr = weights.cast<F64Array>();
               if (static_cast<std::size_t>(w_arr.size()) != B) {
                 throw std::invalid_argument("weights length must match batch size B");
               }
             }
             {
               py::gil_scoped_release nogil;
               cuda::DeviceBuffer<T> d_R(B * D), d_g(P), d_w, d_O;
               upload_from_f64(*w.ctx, X.data(), B * D, d_R);
               if (has_w) {
                 d_w.resize(B);
                 upload_from_f64(*w.ctx, w_arr.data(), B, d_w);
               }
               if (return_scores) d_O.resize(B * P);
               w.wf->eval_param_grad_batch(*w.ctx, B, d_R.data(), has_w ? d_w.data() : nullptr,
                                           d_g.data(), return_scores ? d_O.data() : nullptr);
               download_to_f64(*w.ctx, d_g, P, grad.mutable_data());
               if (return_scores) download_to_f64(*w.ctx, d_O, B * P, scores.mutable_data());
             }
             if (return_scores) return py::object(py::make_tuple(grad, scores));
             return py::object(grad);
           }, py::arg("positions"), py::arg("weights") = py::none(), py::arg("return_scores") = false);

  py::class_<PyGpuFermiNet<T>, PyGpuWavefunction<T>, std::shared_ptr<PyGpuFermiNet<T>>>(m, fn_name.c_str())
      .def(py::init([](const net::FermiNetWavefunction& cpu_wf,
                       std::shared_ptr<cuda::CudaContext> ctx, int device_id) {
             auto h = std::make_shared<PyGpuFermiNet<T>>();
             h->ctx = ensure_ctx(std::move(ctx), device_id);
             h->wf = std::make_unique<cuda::GpuFermiNet<T>>(*h->ctx, cpu_wf);
             return h;
           }),
           py::arg("cpu_wf"), py::arg("ctx") = nullptr, py::arg("device_id") = 0)
      .def(py::init([](const SystemSpec& sys, std::vector<std::pair<int, int>> hidden_dims,
                       int determinants, bool full_det, const std::string& envelope,
                       const std::string& jastrow, bool rescale_inputs, std::uint64_t seed,
                       std::shared_ptr<cuda::CudaContext> ctx, int device_id) {
             net::FermiNetConfig c;
             c.determinants = static_cast<std::size_t>(determinants);
             c.full_det = full_det;
             c.envelope.kind = parse_envelope(envelope);
             c.jastrow = parse_jastrow(jastrow);
             c.feature_layer.rescale_inputs = rescale_inputs;
             if (sys.pbc.enabled) c.feature_layer.kind = net::FeatureLayerKind::kPbc;
             c.hidden_dims.clear();
             for (auto& hd : hidden_dims) c.hidden_dims.emplace_back(hd.first, hd.second);
             auto h = std::make_shared<PyGpuFermiNet<T>>();
             h->ctx = ensure_ctx(std::move(ctx), device_id);
             h->wf = std::make_unique<cuda::GpuFermiNet<T>>(*h->ctx, sys, c, seed);
             return h;
           }),
           py::arg("system"),
           py::arg("hidden_dims") = std::vector<std::pair<int, int>>{{256, 32}, {256, 32}, {256, 32}, {256, 32}},
           py::arg("determinants") = 16, py::arg("full_det") = true, py::arg("envelope") = "isotropic",
           py::arg("jastrow") = "none", py::arg("rescale_inputs") = false, py::arg("seed") = 42,
           py::arg("ctx") = nullptr, py::arg("device_id") = 0);

  py::class_<PyGpuLapNet<T>, PyGpuWavefunction<T>, std::shared_ptr<PyGpuLapNet<T>>>(m, (std::string("GpuLapNet") + sfx).c_str())
      .def(py::init([](const net::LapNetWavefunction& cpu_wf,
                       std::shared_ptr<cuda::CudaContext> ctx, int device_id) {
             auto h = std::make_shared<PyGpuLapNet<T>>();
             h->ctx = ensure_ctx(std::move(ctx), device_id);
             h->wf = std::make_unique<cuda::GpuLapNet<T>>(*h->ctx, cpu_wf);
             return h;
           }),
           py::arg("cpu_wf"), py::arg("ctx") = nullptr, py::arg("device_id") = 0);

  py::class_<PyGpuPsiformer<T>, PyGpuWavefunction<T>, std::shared_ptr<PyGpuPsiformer<T>>>(m, ps_name.c_str())
      .def(py::init([](const net::PsiformerWavefunction& cpu_wf,
                       std::shared_ptr<cuda::CudaContext> ctx, int device_id) {
             auto h = std::make_shared<PyGpuPsiformer<T>>();
             h->ctx = ensure_ctx(std::move(ctx), device_id);
             h->wf = std::make_unique<cuda::GpuPsiformer<T>>(*h->ctx, cpu_wf);
             return h;
           }),
           py::arg("cpu_wf"), py::arg("ctx") = nullptr, py::arg("device_id") = 0)
      .def(py::init([](const SystemSpec& sys, int num_layers, int num_heads, int heads_dim,
                       std::vector<int> mlp_hidden_dims, bool use_layer_norm, int determinants,
                       const std::string& envelope, const std::string& jastrow, bool rescale_inputs,
                       std::uint64_t seed, std::shared_ptr<cuda::CudaContext> ctx, int device_id) {
             net::PsiformerConfig c;
             c.num_layers = static_cast<std::size_t>(num_layers);
             c.num_heads = static_cast<std::size_t>(num_heads);
             c.heads_dim = static_cast<std::size_t>(heads_dim);
             c.mlp_hidden_dims.assign(mlp_hidden_dims.begin(), mlp_hidden_dims.end());
             c.use_layer_norm = use_layer_norm;
             c.determinants = static_cast<std::size_t>(determinants);
             c.envelope.kind = parse_envelope(envelope);
             c.jastrow = parse_jastrow(jastrow);
             c.feature_layer.rescale_inputs = rescale_inputs;
             if (sys.pbc.enabled) c.feature_layer.kind = net::FeatureLayerKind::kPbc;
             auto h = std::make_shared<PyGpuPsiformer<T>>();
             h->ctx = ensure_ctx(std::move(ctx), device_id);
             h->wf = std::make_unique<cuda::GpuPsiformer<T>>(*h->ctx, sys, c, seed);
             return h;
           }),
           py::arg("system"), py::arg("num_layers") = 4, py::arg("num_heads") = 4, py::arg("heads_dim") = 64,
           py::arg("mlp_hidden_dims") = std::vector<int>{256}, py::arg("use_layer_norm") = true,
           py::arg("determinants") = 16, py::arg("envelope") = "isotropic", py::arg("jastrow") = "simple_ee",
           py::arg("rescale_inputs") = false, py::arg("seed") = 42, py::arg("ctx") = nullptr,
           py::arg("device_id") = 0);

  py::class_<PyGpuNodusFormer<T>, PyGpuWavefunction<T>, std::shared_ptr<PyGpuNodusFormer<T>>>(m, nf_name.c_str())
      .def("set_spins", [](PyGpuNodusFormer<T>& w, std::vector<double> spins) {
             static_cast<cuda::GpuNodusFormer<T>&>(*w.wf).set_spins(*w.ctx, std::move(spins));
           }, py::arg("spins"))
      .def(py::init([](const net::NodusFormerWavefunction& cpu_wf,
                       std::shared_ptr<cuda::CudaContext> ctx, int device_id) {
             auto h = std::make_shared<PyGpuNodusFormer<T>>();
             h->ctx = ensure_ctx(std::move(ctx), device_id);
             h->wf = std::make_unique<cuda::GpuNodusFormer<T>>(*h->ctx, cpu_wf);
             return h;
           }),
           py::arg("cpu_wf"), py::arg("ctx") = nullptr, py::arg("device_id") = 0)
      .def(py::init([](const SystemSpec& sys, int num_layers, int embed_dim, int num_heads, int heads_dim,
                       int qk_dim, std::vector<int> mlp_hidden_dims, std::optional<std::vector<std::size_t>> dense_steps,
                       bool use_layer_norm, int lowrank_rank, bool use_neural_pair_jastrow,
                       int pair_jastrow_ctx_dim, int pair_jastrow_hidden_dim, double pair_jastrow_scale,
                       double pair_jastrow_r0, int determinants, bool bias_orbitals,
                       const std::string& envelope, const std::string& jastrow, bool rescale_inputs,
                       std::uint64_t seed, std::shared_ptr<cuda::CudaContext> ctx, int device_id,
                       const std::string& attn_mode, bool use_attn_out_proj,
                       bool use_det_weights, double envelope_sigma_min, bool zora_features,
                       const std::string& pair_rbf_profile, bool use_l0_residual,
                       bool use_mb_jastrow, int mb_jastrow_hidden_dim,
                       bool use_en_jastrow, double en_jastrow_init_cusp_frac,
                       bool normalize_envelope_pi, bool zora_envelope_init,
                       bool lowrank_v_kfac_kronecker, bool normalize_lowrank_heads) {
             net::NodusFormerConfig c;
             c.num_layers = static_cast<std::size_t>(num_layers);
             c.embed_dim = static_cast<std::size_t>(embed_dim);
             c.num_heads = static_cast<std::size_t>(num_heads);
             c.heads_dim = static_cast<std::size_t>(heads_dim);
             c.qk_dim = static_cast<std::size_t>(qk_dim);
             c.mlp_hidden_dims.assign(mlp_hidden_dims.begin(), mlp_hidden_dims.end());
             c.dense_steps = std::move(dense_steps);
             c.use_layer_norm = use_layer_norm;
             c.lowrank_rank = static_cast<std::size_t>(lowrank_rank);
             c.use_neural_pair_jastrow = use_neural_pair_jastrow;
             c.pair_jastrow_ctx_dim = static_cast<std::size_t>(pair_jastrow_ctx_dim);
             c.pair_jastrow_hidden_dim = static_cast<std::size_t>(pair_jastrow_hidden_dim);
             c.pair_jastrow_scale = pair_jastrow_scale;
             c.pair_jastrow_r0 = pair_jastrow_r0;
             c.determinants = static_cast<std::size_t>(determinants);
             c.bias_orbitals = bias_orbitals;
             c.envelope.kind = parse_envelope(envelope);
             c.jastrow = parse_jastrow(jastrow);
             c.feature_layer.rescale_inputs = rescale_inputs;
             c.feature_layer.zora_features = zora_features;
             if (sys.pbc.enabled) c.feature_layer.kind = net::FeatureLayerKind::kPbc;
             c.attn_mode = attn_mode;
             c.use_attn_out_proj = use_attn_out_proj;
             c.use_det_weights = use_det_weights;
             c.envelope_sigma_min = envelope_sigma_min;
             c.pair_rbf_profile = pair_rbf_profile;
             c.use_l0_residual = use_l0_residual;
             c.use_mb_jastrow = use_mb_jastrow;
             c.mb_jastrow_hidden_dim = static_cast<std::size_t>(mb_jastrow_hidden_dim);
             c.use_en_jastrow = use_en_jastrow;
             c.en_jastrow_init_cusp_frac = en_jastrow_init_cusp_frac;
             c.normalize_envelope_pi = normalize_envelope_pi;
             c.normalize_lowrank_heads = normalize_lowrank_heads;
             c.zora_envelope_init = zora_envelope_init;
             c.lowrank_v_kfac_kronecker = lowrank_v_kfac_kronecker;
             auto h = std::make_shared<PyGpuNodusFormer<T>>();
             h->ctx = ensure_ctx(std::move(ctx), device_id);
             h->wf = std::make_unique<cuda::GpuNodusFormer<T>>(*h->ctx, sys, c, seed);
             return h;
           }),
           py::arg("system"), py::arg("num_layers") = 4, py::arg("embed_dim") = 256,
           py::arg("num_heads") = 4, py::arg("heads_dim") = 64, py::arg("qk_dim") = 64,
           py::arg("mlp_hidden_dims") = std::vector<int>{256},
           py::arg("dense_steps") = py::none(), py::arg("use_layer_norm") = true,
           py::arg("lowrank_rank") = 32, py::arg("use_neural_pair_jastrow") = true,
           py::arg("pair_jastrow_ctx_dim") = 16, py::arg("pair_jastrow_hidden_dim") = 48,
           py::arg("pair_jastrow_scale") = 0.2, py::arg("pair_jastrow_r0") = 3.5,
           py::arg("determinants") = 16, py::arg("bias_orbitals") = false,
           py::arg("envelope") = "isotropic", py::arg("jastrow") = "simple_ee",
           py::arg("rescale_inputs") = true, py::arg("seed") = 42, py::arg("ctx") = nullptr,
           py::arg("device_id") = 0, py::arg("attn_mode") = "dense_v",
           py::arg("use_attn_out_proj") = false, py::arg("use_det_weights") = false,
           py::arg("envelope_sigma_min") = 0.0, py::arg("zora_features") = false,
           py::arg("pair_rbf_profile") = "legacy", py::arg("use_l0_residual") = false,
           py::arg("use_mb_jastrow") = false, py::arg("mb_jastrow_hidden_dim") = 48,
           py::arg("use_en_jastrow") = false, py::arg("en_jastrow_init_cusp_frac") = 0.0,
           py::arg("normalize_envelope_pi") = false, py::arg("zora_envelope_init") = false,
           py::arg("lowrank_v_kfac_kronecker") = false,
           py::arg("normalize_lowrank_heads") = false);

  py::class_<PyGpuFirNodusFormer<T>, PyGpuWavefunction<T>, std::shared_ptr<PyGpuFirNodusFormer<T>>>(
      m, fnf_name.c_str())
      .def("set_spins", [](PyGpuFirNodusFormer<T>& w, std::vector<double> spins) {
             static_cast<cuda::GpuFirNodusFormer<T>&>(*w.wf).set_spins(*w.ctx, std::move(spins));
           }, py::arg("spins"))
      .def_property_readonly("spins", [](const PyGpuFirNodusFormer<T>& w) {
             return static_cast<const cuda::GpuFirNodusFormer<T>&>(*w.wf).spins();
           })
      .def_property_readonly("config", [](const PyGpuFirNodusFormer<T>& w) {
             return static_cast<const cuda::GpuFirNodusFormer<T>&>(*w.wf).config();
           })
      .def_property_readonly("ee_neighbor_cap", [](const PyGpuFirNodusFormer<T>& w) {
             return static_cast<const cuda::GpuFirNodusFormer<T>&>(*w.wf).ee_neighbor_cap();
           })
      .def_property_readonly("en_neighbor_cap", [](const PyGpuFirNodusFormer<T>& w) {
             return static_cast<const cuda::GpuFirNodusFormer<T>&>(*w.wf).en_neighbor_cap();
           })
      .def_property_readonly("overflow_fallback_count", [](const PyGpuFirNodusFormer<T>& w) {
             return static_cast<const cuda::GpuFirNodusFormer<T>&>(*w.wf).overflow_fallback_count();
           })
      .def("reset_overflow_fallback_count", [](const PyGpuFirNodusFormer<T>& w) {
             static_cast<const cuda::GpuFirNodusFormer<T>&>(*w.wf).reset_overflow_fallback_count();
           })
      .def(py::init([](const net::FirNodusFormerWavefunction& cpu_wf,
                       std::shared_ptr<cuda::CudaContext> ctx, int device_id) {
             auto h = std::make_shared<PyGpuFirNodusFormer<T>>();
             h->ctx = ensure_ctx(std::move(ctx), device_id);
             h->wf = std::make_unique<cuda::GpuFirNodusFormer<T>>(*h->ctx, cpu_wf);
             return h;
           }),
           py::arg("cpu_wf"), py::arg("ctx") = nullptr, py::arg("device_id") = 0)
      .def(py::init([](const SystemSpec& sys, const net::FirNodusFormerConfig& cfg,
                       std::uint64_t seed, std::shared_ptr<cuda::CudaContext> ctx, int device_id) {
             auto h = std::make_shared<PyGpuFirNodusFormer<T>>();
             h->ctx = ensure_ctx(std::move(ctx), device_id);
             h->wf = std::make_unique<cuda::GpuFirNodusFormer<T>>(*h->ctx, sys, cfg, seed);
             return h;
           }),
           py::arg("system"), py::arg("config"), py::arg("seed") = 42,
           py::arg("ctx") = nullptr, py::arg("device_id") = 0)
      .def(py::init([](const SystemSpec& sys, int num_layers, int embed_dim, int num_heads, int heads_dim,
                       int qk_dim, std::vector<int> mlp_hidden_dims,
                       std::optional<std::vector<std::size_t>> dense_steps,
                       bool use_layer_norm, int lowrank_rank, bool use_neural_pair_jastrow,
                       int pair_jastrow_ctx_dim, int pair_jastrow_hidden_dim, double pair_jastrow_scale,
                       double pair_jastrow_r0, double ee_cutoff, double en_cutoff,
                       double envelope_cutoff, double jastrow_cutoff,
                       int max_ee_neighbors, int max_en_neighbors,
                       bool use_register_jastrow, int num_registers, int register_dim,
                       int register_mlp_dim, int determinants, bool bias_orbitals,
                       const std::string& envelope, const std::string& jastrow,
                       bool rescale_inputs, bool zora_features, int states,
                       std::uint64_t seed, std::shared_ptr<cuda::CudaContext> ctx, int device_id) {
             if (max_ee_neighbors < 0 || max_en_neighbors < 0) {
               throw std::invalid_argument("max_ee_neighbors and max_en_neighbors must be >= 0");
             }
             net::FirNodusFormerConfig c;
             c.num_layers = static_cast<std::size_t>(num_layers);
             c.embed_dim = static_cast<std::size_t>(embed_dim);
             c.num_heads = static_cast<std::size_t>(num_heads);
             c.heads_dim = static_cast<std::size_t>(heads_dim);
             c.qk_dim = static_cast<std::size_t>(qk_dim);
             c.mlp_hidden_dims.assign(mlp_hidden_dims.begin(), mlp_hidden_dims.end());
             c.dense_steps = std::move(dense_steps);
             c.use_layer_norm = use_layer_norm;
             c.lowrank_rank = static_cast<std::size_t>(lowrank_rank);
             c.use_neural_pair_jastrow = use_neural_pair_jastrow;
             c.pair_jastrow_ctx_dim = static_cast<std::size_t>(pair_jastrow_ctx_dim);
             c.pair_jastrow_hidden_dim = static_cast<std::size_t>(pair_jastrow_hidden_dim);
             c.pair_jastrow_scale = pair_jastrow_scale;
             c.pair_jastrow_r0 = pair_jastrow_r0;
             c.ee_cutoff = ee_cutoff;
             c.en_cutoff = en_cutoff;
             c.envelope_cutoff = envelope_cutoff;
             c.jastrow_cutoff = jastrow_cutoff;
             c.max_ee_neighbors = static_cast<std::size_t>(max_ee_neighbors);
             c.max_en_neighbors = static_cast<std::size_t>(max_en_neighbors);
             c.use_register_jastrow = use_register_jastrow;
             c.num_registers = static_cast<std::size_t>(num_registers);
             c.register_dim = static_cast<std::size_t>(register_dim);
             c.register_mlp_dim = static_cast<std::size_t>(register_mlp_dim);
             c.determinants = static_cast<std::size_t>(determinants);
             c.bias_orbitals = bias_orbitals;
             c.envelope.kind = parse_envelope(envelope);
             c.jastrow = parse_jastrow(jastrow);
             c.feature_layer.rescale_inputs = rescale_inputs;
             c.feature_layer.zora_features = zora_features;
             c.states = static_cast<std::size_t>(states);
             auto h = std::make_shared<PyGpuFirNodusFormer<T>>();
             h->ctx = ensure_ctx(std::move(ctx), device_id);
             h->wf = std::make_unique<cuda::GpuFirNodusFormer<T>>(*h->ctx, sys, c, seed);
             return h;
           }),
           py::arg("system"), py::arg("num_layers") = 4, py::arg("embed_dim") = 256,
           py::arg("num_heads") = 4, py::arg("heads_dim") = 16, py::arg("qk_dim") = 8,
           py::arg("mlp_hidden_dims") = std::vector<int>{256},
           py::arg("dense_steps") = py::none(), py::arg("use_layer_norm") = true,
           py::arg("lowrank_rank") = 16, py::arg("use_neural_pair_jastrow") = true,
           py::arg("pair_jastrow_ctx_dim") = 16, py::arg("pair_jastrow_hidden_dim") = 48,
           py::arg("pair_jastrow_scale") = 0.2, py::arg("pair_jastrow_r0") = 3.5,
           py::arg("ee_cutoff") = 5.0, py::arg("en_cutoff") = 20.0,
           py::arg("envelope_cutoff") = 0.0, py::arg("jastrow_cutoff") = 0.0,
           py::arg("max_ee_neighbors") = 64, py::arg("max_en_neighbors") = 64,
           py::arg("use_register_jastrow") = true, py::arg("num_registers") = 16,
           py::arg("register_dim") = 16, py::arg("register_mlp_dim") = 128,
           py::arg("determinants") = 16, py::arg("bias_orbitals") = false,
           py::arg("envelope") = "isotropic", py::arg("jastrow") = "simple_ee",
           py::arg("rescale_inputs") = true, py::arg("zora_features") = false,
           py::arg("states") = 0, py::arg("seed") = 42, py::arg("ctx") = nullptr,
           py::arg("device_id") = 0);

  py::class_<PyGpuLocalEnergy<T>, std::shared_ptr<PyGpuLocalEnergy<T>>>(m, ham_name.c_str())
      .def(py::init([](const SystemSpec& sys, const std::string& pp_type, const std::string& quad_rule,
                       std::shared_ptr<cuda::CudaContext> ctx, int device_id,
                       const std::vector<std::string>& pp_symbols,
                       std::optional<ham::FDEPotentialSpec> fde,
                       std::optional<std::unordered_map<std::string, ham::ECPAtomSpec>> custom_ecps,
                       std::optional<std::unordered_map<std::string, std::string>> pp_per_element) {
             ham::HamiltonianOptions o;
             o.pp_type = pp_type;
             o.pp_symbols = pp_symbols;
             if (!quad_rule.empty()) o.pp_options.quad_rule = quad_rule;
             if (fde.has_value()) o.fde = std::move(fde);
             if (custom_ecps.has_value()) o.custom_ecp_specs = std::move(*custom_ecps);
             if (pp_per_element.has_value()) o.pp_per_element = std::move(*pp_per_element);
             auto h = std::make_shared<PyGpuLocalEnergy<T>>();
             h->ctx = ensure_ctx(std::move(ctx), device_id);
             h->ham = std::make_unique<cuda::GpuLocalEnergy<T>>(sys, o);
             return h;
           }),
           py::arg("system"), py::arg("pp_type") = "", py::arg("quad_rule") = "",
           py::arg("ctx") = nullptr, py::arg("device_id") = 0,
           py::arg("pp_symbols") = std::vector<std::string>{},
           py::arg("fde") = std::nullopt,
           py::arg("custom_ecps") = std::nullopt,
           py::arg("pp_per_element") = std::nullopt)
      .def(py::init([](const ham::LocalEnergyEvaluator& cpu_ham,
                       std::shared_ptr<cuda::CudaContext> ctx, int device_id) {
             auto h = std::make_shared<PyGpuLocalEnergy<T>>();
             h->ctx = ensure_ctx(std::move(ctx), device_id);
             h->ham = std::make_unique<cuda::GpuLocalEnergy<T>>(cpu_ham);
             return h;
           }),
           py::arg("cpu_ham"), py::arg("ctx") = nullptr, py::arg("device_id") = 0)
      .def_property_readonly("effective_system", [](const PyGpuLocalEnergy<T>& h) { return h.ham->effective_system(); })
      .def_property_readonly("nuclear_repulsion", [](const PyGpuLocalEnergy<T>& h) { return h.ham->nuclear_repulsion(); })
      .def_property_readonly("has_nonlocal_ecp", [](const PyGpuLocalEnergy<T>& h) { return h.ham->has_nonlocal_ecp(); })
      .def_property_readonly("has_metric_mass", [](const PyGpuLocalEnergy<T>& h) { return h.ham->has_metric_mass(); })
      .def_property_readonly("has_fde", [](const PyGpuLocalEnergy<T>& h) { return h.ham->has_fde(); })
      .def("update_fde", [](PyGpuLocalEnergy<T>& h, const ham::FDEPotentialSpec& fde) {
             py::gil_scoped_release nogil;
             h.ham->update_fde(*h.ctx, fde);
           }, py::arg("fde_spec"))
      .def("eval_fde", [](const PyGpuLocalEnergy<T>& h, F64Array pos,
                          bool include_const_energy, int n_alpha) {
             const std::size_t D = h.ham->coord_dim();
             const core::ConstMatrixView X = as_matrix(pos, D);
             const std::size_t B = X.rows();
             F64Array out(static_cast<py::ssize_t>(B));
             if (B > 0) {
               py::gil_scoped_release nogil;
               cuda::DeviceBuffer<T> d_R(B * D), d_v(B);
               upload_from_f64(*h.ctx, X.data(), B * D, d_R);
               h.ham->eval_fde_batch(*h.ctx, B, d_R.data(), d_v.data(), include_const_energy, n_alpha);
               download_to_f64(*h.ctx, d_v, B, out.mutable_data());
             }
             return out;
           }, py::arg("positions"), py::arg("include_const_energy") = false, py::arg("n_alpha") = -1)
      .def("local_energy", [](const PyGpuLocalEnergy<T>& h, const PyGpuWavefunction<T>& w, F64Array pos,
                              std::uint64_t seed, std::uint64_t step) {
             const std::size_t D = h.ham->coord_dim();
             const core::ConstMatrixView X = as_matrix(pos, D);
             const std::size_t B = X.rows();
             F64Array el(static_cast<py::ssize_t>(B));
             {
               py::gil_scoped_release nogil;
               cuda::DeviceBuffer<T> d_R(B * D), d_el(B);
               upload_from_f64(*h.ctx, X.data(), B * D, d_R);
               const cuda::GpuWavefunction<T>* wf_ptr = w.wf.get();
               cuda::GpuLogPsiBatchFn<T> lp = [wf_ptr](cuda::CudaContext& c, std::size_t b, const T* r, T* s, T* la) {
                 wf_ptr->eval_log_psi_batch(c, b, r, s, la);
               };
               cuda::GpuJetBatchFn<T> jf = [wf_ptr](cuda::CudaContext& c, std::size_t b, const T* r, T* s, T* la, T* g,
                                                    T* lap, const T* chol) {
                 wf_ptr->eval_jet_batch(c, b, r, s, la, g, lap, chol);
               };
               cuda::GpuSingleElectronBatchFn<T> se_fn;
               if (wf_ptr->supports_single_electron_batch()) {
                 se_fn = [wf_ptr](cuda::CudaContext& c, std::size_t b, const T* r, std::size_t ng,
                                  std::size_t qtot, const int* gw, const int* ge, const int* gq,
                                  const int* mg, const T* mp, T* s, T* la) {
                   wf_ptr->eval_single_electron_batch(c, b, r, ng, qtot, gw, ge, gq, mg, mp, s, la);
                 };
               }
               h.ham->eval_batch(*h.ctx, B, d_R.data(), jf, lp, seed, step, d_el.data(),
                                 nullptr, nullptr, nullptr, nullptr, se_fn);
               download_to_f64(*h.ctx, d_el, B, el.mutable_data());
             }
             return el;
           }, py::arg("wf"), py::arg("positions"), py::arg("seed") = 0, py::arg("step") = 0);

  py::class_<PyGpuCoreHoleProjector<T>, std::shared_ptr<PyGpuCoreHoleProjector<T>>>(m, ch_name.c_str())
      .def(py::init([](const SystemSpec& sys, const ham::CoreOrbitalSpec& orbital,
                       const ham::CoreHoleOptions& opts, std::shared_ptr<cuda::CudaContext> ctx,
                       int device_id, std::size_t max_quad_batch) {
             auto h = std::make_shared<PyGpuCoreHoleProjector<T>>();
             h->ctx = ensure_ctx(std::move(ctx), device_id);
             h->proj = std::make_unique<cuda::GpuCoreHoleProjector<T>>(sys, orbital, opts, max_quad_batch);
             return h;
           }),
           py::arg("system"), py::arg("orbital"), py::arg("options") = ham::CoreHoleOptions{},
           py::arg("ctx") = nullptr, py::arg("device_id") = 0, py::arg("max_quad_batch") = 131072)
      .def_property_readonly("k_electrons", [](const PyGpuCoreHoleProjector<T>& h) { return h.proj->k_electrons(); })
      .def_property_readonly("n_eval_electrons",
                             [](const PyGpuCoreHoleProjector<T>& h) { return h.proj->n_eval_electrons(); })
      .def_property_readonly("n_points_per_electron",
                             [](const PyGpuCoreHoleProjector<T>& h) { return h.proj->n_points_per_electron(); })
      .def_property("max_quad_batch",
                    [](const PyGpuCoreHoleProjector<T>& h) { return h.proj->max_quad_batch(); },
                    [](PyGpuCoreHoleProjector<T>& h, std::size_t v) { h.proj->set_max_quad_batch(v); })
      .def("eval_batch",
           [](const PyGpuCoreHoleProjector<T>& h, const PyGpuWavefunction<T>& w, F64Array pos,
              std::uint64_t seed, std::uint64_t step, py::object fixed_rotations) {
             const std::size_t D = h.proj->system().coord_dim();
             const core::ConstMatrixView X = as_matrix(pos, D);
             const std::size_t B = X.rows();
             F64Array n_local(static_cast<py::ssize_t>(B));
             F64Array max_excl(static_cast<py::ssize_t>(B));
             std::vector<double> rot_host;
             bool has_rot = false;
             if (!fixed_rotations.is_none()) {
               F64Array rot_arr = fixed_rotations.cast<F64Array>();
               const std::size_t expected =
                   B * static_cast<std::size_t>(h.proj->n_eval_electrons()) *
                   static_cast<std::size_t>(h.proj->options().num_radial) * 9ULL;
               if (static_cast<std::size_t>(rot_arr.size()) != expected) {
                 throw std::invalid_argument(
                     "GpuCoreHoleProjector.eval_batch: fixed_rotations size mismatch");
               }
               rot_host.assign(rot_arr.data(), rot_arr.data() + expected);
               has_rot = true;
             }
             {
               py::gil_scoped_release nogil;
               cuda::DeviceBuffer<T> d_R(B * D);
               cuda::DeviceBuffer<double> d_n(B), d_excl(B), d_rot;
               upload_from_f64(*h.ctx, X.data(), B * D, d_R);
               const double* d_rot_ptr = nullptr;
               if (has_rot) {
                 d_rot.resize(rot_host.size());
                 d_rot.upload(rot_host.data(), rot_host.size(), h.ctx->stream());
                 d_rot_ptr = d_rot.data();
               }
               const cuda::GpuWavefunction<T>* wf_ptr = w.wf.get();
               cuda::GpuLogPsiBatchFn<T> lp = [wf_ptr](cuda::CudaContext& c, std::size_t b, const T* r, T* s, T* la) {
                 wf_ptr->eval_log_psi_batch(c, b, r, s, la);
               };
               cuda::GpuSingleElectronBatchFn<T> se_fn;
               if (wf_ptr->supports_single_electron_batch()) {
                 se_fn = [wf_ptr](cuda::CudaContext& c, std::size_t b, const T* r, std::size_t ng,
                                  std::size_t qtot, const int* gw, const int* ge, const int* gq,
                                  const int* mg, const T* mp, T* s, T* la) {
                   wf_ptr->eval_single_electron_batch(c, b, r, ng, qtot, gw, ge, gq, mg, mp, s, la);
                 };
               }
               h.proj->eval_batch(*h.ctx, B, d_R.data(), nullptr, nullptr, lp, seed, step, 0.0,
                                  d_n.data(), nullptr, d_excl.data(), nullptr, d_rot_ptr, se_fn);
               d_n.download(n_local.mutable_data(), B, h.ctx->stream());
               d_excl.download(max_excl.mutable_data(), B, h.ctx->stream());
               h.ctx->synchronize();
             }
             return py::make_tuple(n_local, max_excl);
           },
           py::arg("wf"), py::arg("positions"), py::arg("seed") = 0, py::arg("step") = 0,
           py::arg("fixed_rotations") = py::none());

  py::class_<PyGpuSampler<T>, std::shared_ptr<PyGpuSampler<T>>>(m, samp_name.c_str())
      .def(py::init([](const SystemSpec& sys, const std::string& kernel, int steps, double move_width,
                       bool nuclear_scale, std::shared_ptr<cuda::CudaContext> ctx, int device_id) {
             cuda::GpuSamplerOptions sopts;
             if (kernel == "legacy") {
               sopts.sampler.kernel = vmc::SamplerKernel::kRwmh;
               sopts.sampler.steps = steps;
               sopts.sampler.adapt_mode = vmc::AdaptMode::kLegacy;
               sopts.legacy_harmonic_scale = nuclear_scale;
               sopts.legacy_padded_blocks = true;
             } else {
               sopts.sampler.kernel = kernel == "rwmh"              ? vmc::SamplerKernel::kRwmh
                                      : kernel == "multiscale_rwmh" ? vmc::SamplerKernel::kMultiscaleRwmh
                                      : kernel == "unr_mala"        ? vmc::SamplerKernel::kUnrMala
                                      : kernel == "unr_ghmc"        ? vmc::SamplerKernel::kUnrGhmc
                                      : kernel == "single_electron" ? vmc::SamplerKernel::kSingleElectron
                                      : kernel == "hybrid"          ? vmc::SamplerKernel::kHybrid
                                                                    : throw std::invalid_argument("unknown kernel: " + kernel);
               sopts.sampler.steps = steps;
               sopts.sampler.scale.use_nuclear_scale = nuclear_scale;
             }
             auto s = std::make_shared<PyGpuSampler<T>>();
             s->ctx = ensure_ctx(std::move(ctx), device_id);
             s->sampler = std::make_unique<cuda::GpuSampler<T>>(sys, sopts);
             s->default_width = move_width;
             return s;
           }),
           py::arg("system"), py::arg("kernel") = "rwmh", py::arg("steps") = 10,
           py::arg("move_width") = 0.02, py::arg("nuclear_scale") = true,
           py::arg("ctx") = nullptr, py::arg("device_id") = 0)
      .def("init_vram_walkers", [](PyGpuSampler<T>& s, F64Array walkers) {
             const std::size_t D = s.sampler->system().coord_dim();
             const core::ConstMatrixView X = as_matrix(walkers, D);
             const std::size_t B = X.rows();
             py::gil_scoped_release nogil;
             s.vram_batch = B;
             s.state.init(B, D, s.default_width, 0.0, s.sampler->effective_target_pmove());
             s.d_walkers.resize(B * D);
             upload_from_f64(*s.ctx, X.data(), B * D, s.d_walkers);
           }, py::arg("walkers"))
      .def("step_vram", [](PyGpuSampler<T>& s, const PyGpuWavefunction<T>& w, std::uint64_t seed,
                           std::uint64_t step_idx, bool should_adapt, bool reuse_cached_psi) {
             if (s.vram_batch == 0) throw std::logic_error("call init_vram_walkers first");
             vmc::SamplerDiagnostics d;
             {
               py::gil_scoped_release nogil;
               const cuda::GpuWavefunction<T>* wf_ptr = w.wf.get();
               cuda::GpuLogPsiBatchFn<T> lp = [wf_ptr](cuda::CudaContext& c, std::size_t b, const T* r, T* sg, T* la) {
                 wf_ptr->eval_log_psi_batch(c, b, r, sg, la);
               };
               cuda::GpuJetBatchFn<T> jf = [wf_ptr](cuda::CudaContext& c, std::size_t b, const T* r, T* sg, T* la, T* g,
                                                    T* lap, const T* chol) {
                 wf_ptr->eval_jet_batch(c, b, r, sg, la, g, lap, chol);
               };
               cuda::GpuValGradBatchFn<T> vgf = [wf_ptr](cuda::CudaContext& c, std::size_t b, const T* r, T* sg, T* la,
                                                         T* g) {
                 wf_ptr->eval_val_grad_batch(c, b, r, sg, la, g);
               };
               d = s.sampler->step(*s.ctx, s.vram_batch, s.d_walkers.data(), s.state, lp, jf, seed,
                                   step_idx, should_adapt, reuse_cached_psi, vgf);
               s.ctx->synchronize();
             }
             py::dict r;
             r["pmove"] = d.pmove;
             r["width"] = d.width;
             r["msjd"] = d.msjd;
             return r;
           }, py::arg("wf"), py::arg("seed") = 0, py::arg("step") = 0,
           py::arg("should_adapt") = true, py::arg("reuse_cached_psi") = true)
      .def("get_vram_walkers", [](const PyGpuSampler<T>& s) {
             const std::size_t D = s.sampler->system().coord_dim();
             F64Array out({static_cast<py::ssize_t>(s.vram_batch), static_cast<py::ssize_t>(D)});
             if (s.vram_batch > 0) {
               py::gil_scoped_release nogil;
               download_to_f64(*s.ctx, s.d_walkers, s.vram_batch * D, out.mutable_data());
             }
             return out;
           })
      .def("step", [](PyGpuSampler<T>& s, const PyGpuWavefunction<T>& w, py::array walkers,
                      std::uint64_t seed, std::uint64_t step_idx) {
             const std::size_t D = s.sampler->system().coord_dim();
             InplaceWalkerBuffer wbuf(walkers, D);
             core::MatrixView<double> W = wbuf.view();
             const std::size_t B = W.rows();
             vmc::SamplerDiagnostics d;
             {
               py::gil_scoped_release nogil;
               if (s.vram_batch != B) {
                 s.vram_batch = B;
                 s.state.init(B, D, s.default_width, 0.0, s.sampler->effective_target_pmove());
                 s.d_walkers.resize(B * D);
               }
               upload_from_f64(*s.ctx, W.data(), B * D, s.d_walkers);
               s.state.invalidate_cache();
               const cuda::GpuWavefunction<T>* wf_ptr = w.wf.get();
               cuda::GpuLogPsiBatchFn<T> lp = [wf_ptr](cuda::CudaContext& c, std::size_t b, const T* r, T* sg, T* la) {
                 wf_ptr->eval_log_psi_batch(c, b, r, sg, la);
               };
               cuda::GpuJetBatchFn<T> jf = [wf_ptr](cuda::CudaContext& c, std::size_t b, const T* r, T* sg, T* la, T* g,
                                                    T* lap, const T* chol) {
                 wf_ptr->eval_jet_batch(c, b, r, sg, la, g, lap, chol);
               };
               cuda::GpuValGradBatchFn<T> vgf = [wf_ptr](cuda::CudaContext& c, std::size_t b, const T* r, T* sg, T* la,
                                                         T* g) {
                 wf_ptr->eval_val_grad_batch(c, b, r, sg, la, g);
               };
               d = s.sampler->step(*s.ctx, B, s.d_walkers.data(), s.state, lp, jf, seed, step_idx,
                                   true, false, vgf);
               download_to_f64(*s.ctx, s.d_walkers, B * D, W.data());
               wbuf.commit();
             }
             py::dict r;
             r["pmove"] = d.pmove;
             r["width"] = d.width;
             r["msjd"] = d.msjd;
             return r;
           }, py::arg("wf"), py::arg("walkers"), py::arg("seed") = 0, py::arg("step") = 0);

  py::class_<PyGpuSpringOptimizer<T>, std::shared_ptr<PyGpuSpringOptimizer<T>>>(m, spr_name.c_str())
      .def(py::init([](PyGpuWavefunction<T>& w, double lr, double damping, double momentum,
                       double norm_constraint, double clip_local_energy, bool clip_median) {
             opt::SpringConfig c;
             c.lr.rate = lr;
             c.damping.damping = damping;
             c.momentum.mu = momentum;
             c.norm_constraint = norm_constraint;
             c.clip_local_energy = clip_local_energy;
             c.clip_from_median = clip_median;
             cuda::GpuLossClipConfig lc;
             lc.clip_local_energy = clip_local_energy;
             lc.clip_from_median = clip_median;
             auto h = std::make_shared<PyGpuSpringOptimizer<T>>();
             h->ctx = w.ctx;
             h->clipper = cuda::GpuLossClipper<T>(lc);
             h->opt = std::make_unique<cuda::opt::GpuSpringOptimizer<T>>(c, w.wf->param_blocks());
             h->opt->init(*h->ctx, w.wf->num_params(), w.wf->d_params());
             return h;
           }),
           py::arg("wf"), py::arg("lr") = 0.05, py::arg("damping") = 1e-3, py::arg("momentum") = 0.99,
           py::arg("norm_constraint") = 1e-3, py::arg("clip_local_energy") = 5.0,
           py::arg("clip_median") = true)
      .def("step", [](PyGpuSpringOptimizer<T>& o, PyGpuWavefunction<T>& w, F64Array walkers, F64Array local_energy) {
             const std::size_t D = w.wf->system().coord_dim();
             const core::ConstMatrixView X = as_matrix(walkers, D);
             const std::size_t B = X.rows();
             const std::size_t P = w.wf->num_params();
             if (static_cast<std::size_t>(local_energy.size()) != B) {
               throw std::invalid_argument("local_energy size must match walker batch size B");
             }
             opt::OptimizerStepStats st;
             {
               py::gil_scoped_release nogil;
               cuda::DeviceBuffer<T> d_R(B * D), d_el(B);
               upload_from_f64(*o.ctx, X.data(), B * D, d_R);
               upload_from_f64(*o.ctx, local_energy.data(), B, d_el);
               if (o.d_ones_b.size() != B) {
                 std::vector<T> ones(B, T(1));
                 o.d_ones_b.upload(ones.data(), B, o.ctx->stream());
               }
               o.d_eps_bar.resize(B);
               const auto ls = o.clipper.clip_and_weight(*o.ctx, B, d_el.data(), nullptr, o.d_eps_bar.data());
               o.d_O.resize(B * P);
               w.wf->eval_param_grad_batch(*o.ctx, B, d_R.data(), nullptr, nullptr, o.d_O.data());
               st = o.opt->step_from_centered_energy_inplace(
                   *o.ctx, w.wf->d_params(), o.d_O.matrix_view(B, P), o.d_eps_bar.data(),
                   ls.energy_mean, ls.energy_var, o.d_ones_b.data());
               o.ctx->synchronize();
             }
             return opt_stats_dict(st);
           }, py::arg("wf"), py::arg("walkers"), py::arg("local_energy"));

  py::class_<PyGpuKfacOptimizer<T>, std::shared_ptr<PyGpuKfacOptimizer<T>>>(m, kf_name.c_str())
      .def(py::init([](PyGpuWavefunction<T>& w, double lr, double damping, double norm_constraint,
                       double clip_local_energy, bool clip_median) {
             opt::KfacConfig c;
             c.lr.rate = lr;
             c.damping = damping;
             c.norm_constraint = norm_constraint;
             cuda::GpuLossClipConfig lc;
             lc.clip_local_energy = clip_local_energy;
             lc.clip_from_median = clip_median;
             auto h = std::make_shared<PyGpuKfacOptimizer<T>>();
             h->ctx = w.ctx;
             h->clipper = cuda::GpuLossClipper<T>(lc);
             h->stats.init(w.wf->param_blocks());
             h->d_grad.resize(w.wf->num_params());
             h->opt = std::make_unique<cuda::opt::GpuKfacOptimizer<T>>(
                 c, w.wf->param_blocks(), w.wf->num_params(), h->ctx.get());
             return h;
           }),
           py::arg("wf"), py::arg("lr") = 0.05, py::arg("damping") = 1e-3,
           py::arg("norm_constraint") = 1e-3, py::arg("clip_local_energy") = 5.0,
           py::arg("clip_median") = true)
      .def("step", [](PyGpuKfacOptimizer<T>& o, PyGpuWavefunction<T>& w, F64Array walkers, F64Array local_energy) {
             const std::size_t D = w.wf->system().coord_dim();
             const core::ConstMatrixView X = as_matrix(walkers, D);
             const std::size_t B = X.rows();
             if (static_cast<std::size_t>(local_energy.size()) != B) {
               throw std::invalid_argument("local_energy size must match walker batch size B");
             }
             opt::OptimizerStepStats st;
             {
               py::gil_scoped_release nogil;
               cuda::DeviceBuffer<T> d_R(B * D), d_el(B);
               upload_from_f64(*o.ctx, X.data(), B * D, d_R);
               upload_from_f64(*o.ctx, local_energy.data(), B, d_el);
               o.d_weights.resize(B);
               const auto ls = o.clipper.clip_and_weight(*o.ctx, B, d_el.data(), o.d_weights.data());
               w.wf->eval_param_grad_batch(*o.ctx, B, d_R.data(), o.d_weights.data(),
                                           o.d_grad.data(), nullptr, &o.stats);
               std::vector<cuda::opt::GpuKfacBlockInput<T>> inputs(o.stats.num_blocks());
               for (std::size_t i = 0; i < o.stats.num_blocks(); ++i) {
                 const auto& bs = o.stats[i];
                 if (bs.meta.kfac_type == ParamBlockType::QmcBlockedDense) {
                   inputs[i].sub_A.resize(bs.kron.size(), nullptr);
                   inputs[i].sub_G.resize(bs.kron.size(), nullptr);
                   for (std::size_t j = 0; j < bs.kron.size(); ++j) {
                     inputs[i].sub_A[j] = bs.d_A_ptr(j);
                     inputs[i].sub_G[j] = bs.d_G_ptr(j);
                   }
                 } else if (!bs.kron.empty()) {
                   inputs[i].d_A = bs.d_A_ptr(0);
                   inputs[i].d_G = bs.d_G_ptr(0);
                 }
                 if (bs.has_diagonal()) inputs[i].d_diag = bs.d_diag.data();
               }
               st = o.opt->step(*o.ctx, w.wf->d_params(), o.d_grad.data(), inputs, B,
                                ls.energy_mean, ls.energy_var);
               o.ctx->synchronize();
             }
             return opt_stats_dict(st);
           }, py::arg("wf"), py::arg("walkers"), py::arg("local_energy"));

  const std::string sp_wf_name = "GpuSpinorWavefunction" + sfx;
  const std::string rel_eng_name = "GpuRelativisticEngine" + sfx;

  py::class_<PyGpuSpinorWavefunction<T>, PyGpuWavefunction<T>,
             std::shared_ptr<PyGpuSpinorWavefunction<T>>>(m, sp_wf_name.c_str())
      .def(py::init([](const net::SpinorWavefunction& cpu_wf,
                       std::shared_ptr<cuda::CudaContext> ctx, int device_id) {
             auto h = std::make_shared<PyGpuSpinorWavefunction<T>>();
             h->ctx = ensure_ctx(std::move(ctx), device_id);
             auto g = std::make_unique<cuda::GpuSpinorWavefunction<T>>(*h->ctx, cpu_wf);
             h->spinor = g.get();
             h->wf = std::move(g);
             return h;
           }),
           py::arg("cpu_wf"), py::arg("ctx") = nullptr, py::arg("device_id") = 0)
      .def("log_psi_with_spins", [](const PyGpuSpinorWavefunction<T>& w, F64Array pos, F64Array spins) {
             const std::size_t D = w.spinor->system().coord_dim();
             const std::size_t ne = w.spinor->system().num_electrons();
             const core::ConstMatrixView X = as_matrix(pos, D);
             const core::ConstMatrixView S = as_matrix(spins, ne);
             const std::size_t B = X.rows();
             if (S.rows() != B) throw std::invalid_argument("spins batch size mismatch");
             F64Array ph(static_cast<py::ssize_t>(B)), la(static_cast<py::ssize_t>(B));
             {
               py::gil_scoped_release nogil;
               cuda::DeviceBuffer<T> d_R(B * D);
               cuda::DeviceBuffer<double> d_S(B * ne), d_ph(B), d_la(B);
               upload_from_f64(*w.ctx, X.data(), B * D, d_R);
               d_S.upload(S.data(), B * ne, w.ctx->stream());
               w.spinor->eval_log_psi_with_spins_fp64_batch(
                   *w.ctx, B, d_R.data(), d_S.data(), d_ph.data(), d_la.data());
               d_ph.download(ph.mutable_data(), B, w.ctx->stream());
               d_la.download(la.mutable_data(), B, w.ctx->stream());
               w.ctx->synchronize();
             }
             return py::make_tuple(ph, la);
           }, py::arg("positions"), py::arg("spins"))
      .def("jet_with_spins", [](const PyGpuSpinorWavefunction<T>& w, F64Array pos, F64Array spins) {
             const std::size_t D = w.spinor->system().coord_dim();
             const std::size_t ne = w.spinor->system().num_electrons();
             const core::ConstMatrixView X = as_matrix(pos, D);
             const core::ConstMatrixView S = as_matrix(spins, ne);
             const std::size_t B = X.rows();
             if (S.rows() != B) throw std::invalid_argument("spins batch size mismatch");
             F64Array ph(static_cast<py::ssize_t>(B)), la(static_cast<py::ssize_t>(B)),
                      lr(static_cast<py::ssize_t>(B)), li(static_cast<py::ssize_t>(B));
             F64Array gr({static_cast<py::ssize_t>(B), static_cast<py::ssize_t>(D)}),
                      gi({static_cast<py::ssize_t>(B), static_cast<py::ssize_t>(D)});
             {
               py::gil_scoped_release nogil;
               cuda::DeviceBuffer<T> d_R(B * D);
               cuda::DeviceBuffer<double> d_S(B * ne), d_ph(B), d_la(B), d_gr(B * D), d_gi(B * D),
                                          d_lr(B), d_li(B);
               upload_from_f64(*w.ctx, X.data(), B * D, d_R);
               d_S.upload(S.data(), B * ne, w.ctx->stream());
               w.spinor->eval_jet_with_spins_fp64_batch(
                   *w.ctx, B, d_R.data(), d_S.data(), d_ph.data(), d_la.data(),
                   d_gr.data(), d_gi.data(), d_lr.data(), d_li.data());
               d_ph.download(ph.mutable_data(), B, w.ctx->stream());
               d_la.download(la.mutable_data(), B, w.ctx->stream());
               d_gr.download(gr.mutable_data(), B * D, w.ctx->stream());
               d_gi.download(gi.mutable_data(), B * D, w.ctx->stream());
               d_lr.download(lr.mutable_data(), B, w.ctx->stream());
               d_li.download(li.mutable_data(), B, w.ctx->stream());
               w.ctx->synchronize();
             }
             return py::make_tuple(ph, la, gr, gi, lr, li);
           }, py::arg("positions"), py::arg("spins"))
      .def("param_grad_complex", [](const PyGpuSpinorWavefunction<T>& w, F64Array pos, F64Array spins) {
             const std::size_t D = w.spinor->system().coord_dim();
             const std::size_t ne = w.spinor->system().num_electrons();
             const std::size_t P = w.spinor->num_params();
             const core::ConstMatrixView X = as_matrix(pos, D);
             const core::ConstMatrixView S = as_matrix(spins, ne);
             const std::size_t B = X.rows();
             if (S.rows() != B) throw std::invalid_argument("spins batch size mismatch");
             F64Array ore({static_cast<py::ssize_t>(B), static_cast<py::ssize_t>(P)}),
                      oim({static_cast<py::ssize_t>(B), static_cast<py::ssize_t>(P)});
             {
               py::gil_scoped_release nogil;
               cuda::DeviceBuffer<T> d_R(B * D), d_Or(B * P), d_Oi(B * P);
               cuda::DeviceBuffer<double> d_S(B * ne);
               upload_from_f64(*w.ctx, X.data(), B * D, d_R);
               d_S.upload(S.data(), B * ne, w.ctx->stream());
               w.spinor->eval_param_grad_complex_batch(
                   *w.ctx, B, d_R.data(), d_S.data(), nullptr, nullptr, nullptr,
                   d_Or.matrix_view(B, P), d_Oi.matrix_view(B, P));
               download_to_f64(*w.ctx, d_Or, B * P, ore.mutable_data());
               download_to_f64(*w.ctx, d_Oi, B * P, oim.mutable_data());
             }
             return py::make_tuple(ore, oim);
           }, py::arg("positions"), py::arg("spins"));

  py::class_<PyGpuRelativisticEngine<T>, std::shared_ptr<PyGpuRelativisticEngine<T>>>(
      m, rel_eng_name.c_str())
      .def(py::init([](const ham::LocalEnergyEvaluator& cpu_ham,
                       std::shared_ptr<cuda::CudaContext> ctx, int device_id) {
             auto h = std::make_shared<PyGpuRelativisticEngine<T>>();
             h->ctx = ensure_ctx(std::move(ctx), device_id);
             h->eng = std::make_unique<cuda::GpuRelativisticEngine<T>>(*h->ctx, cpu_ham);
             return h;
           }),
           py::arg("cpu_ham"), py::arg("ctx") = nullptr, py::arg("device_id") = 0)
      .def("zora_so_energy", [](const PyGpuRelativisticEngine<T>& h,
                                const PyGpuSpinorWavefunction<T>& w, F64Array pos, F64Array spins) {
             const std::size_t D = w.spinor->system().coord_dim();
             const std::size_t ne = w.spinor->system().num_electrons();
             const core::ConstMatrixView X = as_matrix(pos, D);
             const core::ConstMatrixView S = as_matrix(spins, ne);
             const std::size_t B = X.rows();
             F64Array er(static_cast<py::ssize_t>(B)), ei(static_cast<py::ssize_t>(B));
             {
               py::gil_scoped_release nogil;
               cuda::DeviceBuffer<T> d_R(B * D);
               cuda::DeviceBuffer<double> d_S(B * ne), d_er(B), d_ei(B);
               upload_from_f64(*h.ctx, X.data(), B * D, d_R);
               d_S.upload(S.data(), B * ne, h.ctx->stream());
               h.eng->eval_zora_so_energy_batch(
                   *h.ctx, *w.spinor, B, d_R.data(), d_S.data(), d_er.data(), d_ei.data());
               d_er.download(er.mutable_data(), B, h.ctx->stream());
               d_ei.download(ei.mutable_data(), B, h.ctx->stream());
               h.ctx->synchronize();
             }
             return py::make_tuple(er, ei);
           }, py::arg("wf"), py::arg("positions"), py::arg("spins"))
      .def("so_ecp_energy", [](const PyGpuRelativisticEngine<T>& h,
                               const PyGpuSpinorWavefunction<T>& w, F64Array pos, F64Array spins,
                               std::uint64_t seed, std::uint64_t step) {
             const std::size_t D = w.spinor->system().coord_dim();
             const std::size_t ne = w.spinor->system().num_electrons();
             const core::ConstMatrixView X = as_matrix(pos, D);
             const core::ConstMatrixView S = as_matrix(spins, ne);
             const std::size_t B = X.rows();
             F64Array er(static_cast<py::ssize_t>(B)), ei(static_cast<py::ssize_t>(B));
             {
               py::gil_scoped_release nogil;
               cuda::DeviceBuffer<T> d_R(B * D);
               cuda::DeviceBuffer<double> d_S(B * ne), d_er(B), d_ei(B);
               upload_from_f64(*h.ctx, X.data(), B * D, d_R);
               d_S.upload(S.data(), B * ne, h.ctx->stream());
               h.eng->eval_so_ecp_energy_batch(
                   *h.ctx, *w.spinor, B, d_R.data(), d_S.data(), seed, step,
                   d_er.data(), d_ei.data());
               d_er.download(er.mutable_data(), B, h.ctx->stream());
               d_ei.download(ei.mutable_data(), B, h.ctx->stream());
               h.ctx->synchronize();
             }
             return py::make_tuple(er, ei);
           }, py::arg("wf"), py::arg("positions"), py::arg("spins"), py::arg("seed") = 42, py::arg("step") = 0)
      .def("bp_so_2e_observable", [](const PyGpuRelativisticEngine<T>& h,
                                     const PyGpuSpinorWavefunction<T>& w, F64Array pos, F64Array spins,
                                     double switch_width, bool marginalize_spins) {
             const std::size_t D = w.spinor->system().coord_dim();
             const std::size_t ne = w.spinor->system().num_electrons();
             const core::ConstMatrixView X = as_matrix(pos, D);
             const core::ConstMatrixView S = as_matrix(spins, ne);
             const std::size_t B = X.rows();
             F64Array obs({static_cast<py::ssize_t>(B), py::ssize_t(3)});
             {
               py::gil_scoped_release nogil;
               cuda::DeviceBuffer<T> d_R(B * D);
               cuda::DeviceBuffer<double> d_S(B * ne), d_o(B * 3);
               upload_from_f64(*h.ctx, X.data(), B * D, d_R);
               d_S.upload(S.data(), B * ne, h.ctx->stream());
               h.eng->eval_bp_so_2e_observable_batch(
                   *h.ctx, *w.spinor, B, d_R.data(), d_S.data(), switch_width,
                   marginalize_spins, d_o.data());
               d_o.download(obs.mutable_data(), B * 3, h.ctx->stream());
               h.ctx->synchronize();
             }
             return obs;
           }, py::arg("wf"), py::arg("positions"), py::arg("spins"),
           py::arg("switch_width") = 0.0, py::arg("marginalize_spins") = false);
}

#endif  // FERMINET_HAS_CUDA_TRAIN

}  // namespace

PYBIND11_MODULE(ferminet_cpp, m) {
#if defined(__linux__) && defined(FERMINET_USE_MKL)
  // Python imports extension modules with RTLD_LOCAL, which prevents system Intel MKL
  // (`libmkl_core.so`) from resolving symbols when it dynamically `dlopen()`s ISA kernels
  // (`libmkl_def.so` / `libmkl_avx512.so`). Promote already-mapped MKL DSOs to RTLD_GLOBAL.
  ::dl_iterate_phdr(
      [](struct dl_phdr_info* info, std::size_t, void*) -> int {
        if (info->dlpi_name != nullptr && std::strstr(info->dlpi_name, "libmkl_") != nullptr) {
          ::dlopen(info->dlpi_name, RTLD_LAZY | RTLD_NOLOAD | RTLD_GLOBAL);
        }
        return 0;
      },
      nullptr);
  for (const char* soname : {"libmkl_core.so.2", "libmkl_gnu_thread.so.2",
                             "libmkl_sequential.so.2", "libmkl_intel_lp64.so.2",
                             "libmkl_core.so", "libmkl_gnu_thread.so",
                             "libmkl_sequential.so", "libmkl_intel_lp64.so"}) {
    (void)dlopen(soname, RTLD_NOW | RTLD_NOLOAD | RTLD_GLOBAL);
  }
#endif
  m.doc() = "ferminet_cpp: high-performance C++/CUDA FermiNet & Psiformer VMC (AVX-512 + MKL + CUDA sm_89)";
  m.def("max_threads", &core::max_threads, "Number of OpenMP walker threads");
#ifdef FERMINET_HAS_CUDA_TRAIN
  m.def("has_cuda_support", []() { return true; }, "Whether ferminet_cpp was built with CUDA support");
  m.def("cuda_device_count", &cuda::device_count, "Number of visible CUDA GPUs");
  m.def("cuda_device_name", [](int dev) { return cuda::query_device_props(dev).name; },
        py::arg("device_id") = 0);
#else
  m.def("has_cuda_support", []() { return false; }, "Whether ferminet_cpp was built with CUDA support");
  m.def("cuda_device_count", []() { return 0; }, "Number of visible CUDA GPUs");
#endif

  // --------------------------------------------------------------------------- System
  py::class_<Atom>(m, "Atom")
      .def_static("from_atomic_number", [](int z, std::array<double, 3> coords, double charge) {
             return Atom(opt::element_by_z(z).symbol, z, coords, charge);
           }, py::arg("atomic_number"), py::arg("coords"), py::arg("charge") = -1.0)
      .def(py::init([](const std::string& sym, int z, std::array<double, 3> xyz, double charge, int n_core) {
             return Atom(sym, z, xyz, charge, n_core);
           }),
           py::arg("symbol"), py::arg("atomic_number"), py::arg("coords"), py::arg("charge") = -1.0,
           py::arg("core_electrons") = 0)
      .def_readwrite("symbol", &Atom::symbol)
      .def_readwrite("atomic_number", &Atom::atomic_number)
      .def_readwrite("charge", &Atom::charge)
      .def_readwrite("coords", &Atom::coords)
      .def_readwrite("core_electrons", &Atom::core_electrons)
      .def("__repr__", [](const Atom& a) {
        return "Atom(" + a.symbol + ", Z=" + std::to_string(a.atomic_number) + ")";
      });

  py::class_<SystemSpec>(m, "SystemSpec")
      .def(py::init<>())
      .def(py::init([](std::vector<Atom> atoms, std::array<int, 2> nspins) {
             SystemSpec s;
             s.atoms = std::move(atoms);
             s.nspins = nspins;
             return s;
           }),
           py::arg("atoms"), py::arg("nspins"))
      .def_readwrite("atoms", &SystemSpec::atoms)
      .def_readwrite("nspins", &SystemSpec::nspins)
      .def_readwrite("ndim", &SystemSpec::ndim)
      .def("num_electrons", &SystemSpec::num_electrons)
      .def("coord_dim", &SystemSpec::coord_dim)
      .def("num_atoms", &SystemSpec::num_atoms)
      .def("set_lattice", [](SystemSpec& s, F64Array lat) {
        if (lat.size() != 9) throw std::invalid_argument("lattice must have 9 entries");
        s.pbc = LatticeSpec::from_lattice(lat.data());
      });

  // --------------------------------------------------------------------------- Config
  py::class_<opt::FermiNetConfig>(m, "FermiNetConfig")
      .def(py::init<>())
      .def_static("preset", &train::make_preset, py::arg("name"))
      .def_static("from_json", &opt::FermiNetConfig::from_json)
      .def_static("load_json", &opt::FermiNetConfig::load_json_file)
      .def("to_json", &opt::FermiNetConfig::to_json)
      .def("save_json", &opt::FermiNetConfig::save_json_file)
      .def("set", [](opt::FermiNetConfig& c, const std::string& key, py::object value) {
             std::string v = py::str(value);
             if (py::isinstance<py::bool_>(value)) v = value.cast<bool>() ? "true" : "false";
             c.apply_cli_override(key + "=" + v);
             c.sync_subconfigs();
           }, py::arg("key"), py::arg("value"), "Dotted-key override, e.g. cfg.set('optim.optimizer', 'spring')")
      .def("validate", [](const opt::FermiNetConfig& c) { c.validate(); })
      .def("apply_nodusformer_preset",
           [](opt::FermiNetConfig& c, const std::string& tier) -> opt::FermiNetConfig& {
             opt::presets::apply_nodusformer_tier_preset(c, tier);
             return c;
           },
           py::arg("tier") = "", py::return_value_policy::reference_internal,
           "Apply a NodusFormer architecture preset ('', 's1', 's1_hybrid', 's2', 's2_hybrid', 's2_wide', 's2_wide_hybrid', 'compact')")
      .def("apply_nodusformer_s1",
           [](opt::FermiNetConfig& c) -> opt::FermiNetConfig& {
             opt::presets::apply_nodusformer_s1_preset(c);
             return c;
           },
           py::return_value_policy::reference_internal,
           "Apply the thin-1e / fat-many-body NodusFormer v2 S1 architecture preset (d_g=48, H=4, hd=16, qk=16, K=16, R=32, dense_v, Wo=True)")
      .def("apply_nodusformer_s2",
           [](opt::FermiNetConfig& c) -> opt::FermiNetConfig& {
             opt::presets::apply_nodusformer_s2_preset(c);
             return c;
           },
           py::return_value_policy::reference_internal,
           "Apply the thin-1e / fat-many-body NodusFormer v2 S2 architecture preset (d_g=64, H=4, hd=24, qk=16, K=24, R=32, dense_v, Wo=True)")
      .def("apply_res",
           [](opt::FermiNetConfig& c, std::size_t H, std::size_t r, int K, bool ck_ekfac) {
             opt::presets::apply_res_preset(c, H, r, K, ck_ekfac);
           },
           py::arg("H") = 16, py::arg("r") = 128, py::arg("K") = 2, py::arg("ck_ekfac") = true,
           "Apply the RES (RNC-EKFAC-SPRING) optimizer preset (default H=16 geodesic ring, r=128, K=2 VJP-Wiener, CK-EKFAC + CenteredShrink(0.15), damping 5e-4->1e-4, nc 2e-3->5e-4, EMA=0.999)")
      .def("apply_principled_p1",
           [](opt::FermiNetConfig& c) { opt::presets::apply_ekspring_p1_preset(c); },
           "Compatibility alias for apply_res(H=16, r=128, K=2, ck_ekfac=True)")
      .def("system_spec", [](const opt::FermiNetConfig& c) { return c.system.to_system_spec(); })
      .def("set_system", [](opt::FermiNetConfig& c, const SystemSpec& s) {
             c.system.molecule = s.atoms;
             c.system.electrons = s.nspins;
             c.system.ndim = s.ndim;
             c.system.units = "bohr";
             c.system.pbc_lattice = s.pbc;
             c.sync_subconfigs();
           }, py::arg("system"))
      .def_readwrite("batch_size", &opt::FermiNetConfig::batch_size)
      .def("__repr__", &opt::FermiNetConfig::to_json);

  // --------------------------------------------------------------------------- Wavefunctions
  py::class_<Wavefunction, std::shared_ptr<Wavefunction>>(m, "Wavefunction")
      .def_property_readonly("num_params", &Wavefunction::num_params)
      .def_property_readonly("num_states", &Wavefunction::num_states)
      .def_property_readonly("is_complex", &Wavefunction::is_complex)
      .def_property_readonly("system", &Wavefunction::system, py::return_value_policy::copy)
      .def("get_params", [](const Wavefunction& wf) {
        F64Array out(static_cast<py::ssize_t>(wf.num_params()));
        wf.get_params(out.mutable_data());
        return out;
      })
      .def("set_params", [](Wavefunction& wf, F64Array p) {
        if (static_cast<std::size_t>(p.size()) != wf.num_params()) throw std::invalid_argument("param size mismatch");
        wf.set_params(p.data());
      })
      .def("log_psi", [](const Wavefunction& wf, F64Array pos) {
             const std::size_t D = walker_width(wf);
             const core::ConstMatrixView X = as_matrix(pos, D);
             const std::size_t B = X.rows();
             const std::size_t ne = D / 3;
             F64Array sign(static_cast<py::ssize_t>(B)), logabs(static_cast<py::ssize_t>(B));
             double* ps = sign.mutable_data();
             double* pl = logabs.mutable_data();
             {
               py::gil_scoped_release nogil;
               core::parallel_for_walkers(B, 0, 0, [&](std::size_t w, core::Arena& arena, core::PCG64&) {
                 const PsiVal p = wf.eval_log_psi(core::ConstMatrixView(X.row_ptr(w), ne, 3), arena);
                 ps[w] = p.sign_or_phase;
                 pl[w] = p.log_abs;
               });
             }
             return py::make_tuple(sign, logabs);
           }, py::arg("positions"), "Batched (sign_or_phase, log|psi|) for positions [B, 3*N_e]")
      .def("jet", [](const Wavefunction& wf, F64Array pos) {
             const std::size_t D = walker_width(wf);
             const core::ConstMatrixView X = as_matrix(pos, D);
             const std::size_t B = X.rows();
             const std::size_t ne = D / 3;
             F64Array logabs(static_cast<py::ssize_t>(B)), lap(static_cast<py::ssize_t>(B));
             F64Array grad({static_cast<py::ssize_t>(B), static_cast<py::ssize_t>(D)});
             double* pl = logabs.mutable_data();
             double* pz = lap.mutable_data();
             double* pg = grad.mutable_data();
             {
               py::gil_scoped_release nogil;
               core::parallel_for_walkers(B, 0, 0, [&](std::size_t w, core::Arena& arena, core::PCG64&) {
                 const JetEvalResult r = wf.eval_jet(core::ConstMatrixView(X.row_ptr(w), ne, 3), pg + w * D, nullptr, arena);
                 pl[w] = r.psi.log_abs;
                 pz[w] = r.lap_log_abs;
               });
             }
             return py::make_tuple(logabs, grad, lap);
           }, py::arg("positions"), "Forward-Laplacian: (log|psi|, grad_R log|psi| [B,D], lap_R log|psi| [B])")
      .def("param_grad", [](const Wavefunction& wf, F64Array pos) {
             const std::size_t D = walker_width(wf);
             const core::ConstMatrixView X = as_matrix(pos, D);
             const std::size_t B = X.rows();
             const std::size_t P = wf.num_params();
             F64Array out({static_cast<py::ssize_t>(B), static_cast<py::ssize_t>(P)});
             double* po = out.mutable_data();
             {
               py::gil_scoped_release nogil;
               core::parallel_for_walkers(B, 0, 0, [&](std::size_t w, core::Arena& arena, core::PCG64&) {
                 wf.eval_param_grad(core::ConstMatrixView(X.row_ptr(w), D / 3, 3), po + w * P, nullptr, arena);
               });
             }
             return out;
           }, py::arg("positions"), "Per-walker d log|psi| / d theta  [B, P]");

  auto make_net_cfg = [](auto& c, int determinants, const std::string& envelope, const std::string& jastrow,
                         bool full_det_unused, bool complex_output, bool rescale) {
    (void)full_det_unused;
    c.determinants = static_cast<std::size_t>(determinants);
    c.envelope.kind = parse_envelope(envelope);
    c.jastrow = parse_jastrow(jastrow);
    c.complex_output = complex_output;
    c.feature_layer.rescale_inputs = rescale;
  };

  py::class_<net::FermiNetWavefunction, Wavefunction, std::shared_ptr<net::FermiNetWavefunction>>(m, "FermiNetWavefunction")
      .def(py::init([make_net_cfg](const SystemSpec& sys, std::vector<std::pair<int, int>> hidden_dims, int determinants,
                                   bool full_det, const std::string& envelope, const std::string& jastrow,
                                   bool complex_output, bool rescale_inputs, int states, std::uint64_t seed) {
             net::FermiNetConfig c;
             make_net_cfg(c, determinants, envelope, jastrow, full_det, complex_output, rescale_inputs);
             c.full_det = full_det;
             c.states = static_cast<std::size_t>(states);
             c.hidden_dims.clear();
             for (auto& h : hidden_dims) c.hidden_dims.emplace_back(h.first, h.second);
             if (sys.pbc.enabled) c.feature_layer.kind = net::FeatureLayerKind::kPbc;
             return std::make_shared<net::FermiNetWavefunction>(sys, c, seed);
           }),
           py::arg("system"), py::arg("hidden_dims") = std::vector<std::pair<int, int>>{{256, 32}, {256, 32}, {256, 32}, {256, 32}},
           py::arg("determinants") = 16, py::arg("full_det") = true, py::arg("envelope") = "isotropic",
           py::arg("jastrow") = "none", py::arg("complex_output") = false, py::arg("rescale_inputs") = false,
           py::arg("states") = 0, py::arg("seed") = 42)
      .def("orbitals", [](const net::FermiNetWavefunction& wf, F64Array R) {
        core::Arena arena(1 << 20);
        std::vector<F64Array> out;
        for (const auto& t : wf.eval_orbitals(as_matrix(R, 3), arena)) out.push_back(tensor_to_np(t));
        return out;
      });

  py::class_<net::LapNetWavefunction, Wavefunction, std::shared_ptr<net::LapNetWavefunction>>(m, "LapNetWavefunction")
      .def(py::init([](const SystemSpec& sys, int num_layers, int num_heads, int heads_dim,
                       int determinants, bool use_layer_norm, int num_local_updates,
                       bool use_input_bias, bool use_backbone_bias, bool bias_orbitals,
                       bool rescale_inputs, bool abs_isotropic, const std::string& jastrow, std::uint64_t seed,
                       const std::string& envelope, double jastrow_alpha_init) {
        net::LapNetConfig c;
        c.num_layers = num_layers;
        c.num_heads = num_heads;
        c.heads_dim = heads_dim;
        c.determinants = determinants;
        c.use_layer_norm = use_layer_norm;
        c.num_local_updates = num_local_updates;
        c.use_input_bias = use_input_bias;
        c.use_backbone_bias = use_backbone_bias;
        c.bias_orbitals = bias_orbitals;
        c.rescale_inputs = rescale_inputs;
        c.abs_isotropic = abs_isotropic;
        c.envelope.kind = parse_envelope(envelope);
        c.jastrow_alpha_init = jastrow_alpha_init;
        c.jastrow = parse_jastrow(jastrow);
        return std::make_shared<net::LapNetWavefunction>(sys, c, seed);
      }), py::arg("system"), py::arg("num_layers") = 4, py::arg("num_heads") = 4,
          py::arg("heads_dim") = 64, py::arg("determinants") = 16, py::arg("use_layer_norm") = false,
          py::arg("num_local_updates") = 2, py::arg("use_input_bias") = true,
          py::arg("use_backbone_bias") = true, py::arg("bias_orbitals") = false,
          py::arg("rescale_inputs") = true, py::arg("abs_isotropic") = true,
          py::arg("jastrow") = "simple_ee", py::arg("seed") = 42,
          py::arg("envelope") = "isotropic", py::arg("jastrow_alpha_init") = 1.);

  py::class_<net::PsiformerWavefunction, Wavefunction, std::shared_ptr<net::PsiformerWavefunction>>(m, "PsiformerWavefunction")
      .def(py::init([make_net_cfg](const SystemSpec& sys, int num_layers, int num_heads, int heads_dim,
                                   std::vector<int> mlp_hidden_dims, bool use_layer_norm, int determinants,
                                   const std::string& envelope, const std::string& jastrow, bool complex_output,
                                   bool rescale_inputs, int states, std::uint64_t seed) {
             net::PsiformerConfig c;
             make_net_cfg(c, determinants, envelope, jastrow, true, complex_output, rescale_inputs);
             c.num_layers = static_cast<std::size_t>(num_layers);
             c.num_heads = static_cast<std::size_t>(num_heads);
             c.heads_dim = static_cast<std::size_t>(heads_dim);
             c.mlp_hidden_dims.assign(mlp_hidden_dims.begin(), mlp_hidden_dims.end());
             c.use_layer_norm = use_layer_norm;
             c.states = static_cast<std::size_t>(states);
             return std::make_shared<net::PsiformerWavefunction>(sys, c, seed);
           }),
           py::arg("system"), py::arg("num_layers") = 4, py::arg("num_heads") = 4, py::arg("heads_dim") = 64,
           py::arg("mlp_hidden_dims") = std::vector<int>{256}, py::arg("use_layer_norm") = true,
           py::arg("determinants") = 16, py::arg("envelope") = "isotropic", py::arg("jastrow") = "simple_ee",
           py::arg("complex_output") = false, py::arg("rescale_inputs") = false, py::arg("states") = 0,
           py::arg("seed") = 42);

  py::class_<net::NodusFormerWavefunction, Wavefunction, std::shared_ptr<net::NodusFormerWavefunction>>(
      m, "NodusFormerWavefunction")
      .def("set_spins", &net::NodusFormerWavefunction::set_spins, py::arg("spins"))
      .def(py::init([](const SystemSpec& sys, int num_layers, int embed_dim, int num_heads, int heads_dim,
                       int qk_dim, std::vector<int> mlp_hidden_dims, std::optional<std::vector<std::size_t>> dense_steps,
                       bool use_layer_norm, int lowrank_rank, bool use_neural_pair_jastrow,
                       int pair_jastrow_ctx_dim, int pair_jastrow_hidden_dim, double pair_jastrow_scale,
                       double pair_jastrow_r0, int determinants, bool bias_orbitals,
                       const std::string& envelope, const std::string& jastrow, bool rescale_inputs,
                       int states, std::uint64_t seed, const std::string& attn_mode,
                       bool use_attn_out_proj, bool use_det_weights, double envelope_sigma_min,
                       bool zora_features, const std::string& pair_rbf_profile, bool use_l0_residual,
                       bool use_mb_jastrow, int mb_jastrow_hidden_dim,
                       bool use_en_jastrow, double en_jastrow_init_cusp_frac,
                       bool normalize_envelope_pi, bool zora_envelope_init,
                       bool lowrank_v_kfac_kronecker, bool normalize_lowrank_heads) {
             net::NodusFormerConfig c;
             c.num_layers = static_cast<std::size_t>(num_layers);
             c.embed_dim = static_cast<std::size_t>(embed_dim);
             c.num_heads = static_cast<std::size_t>(num_heads);
             c.heads_dim = static_cast<std::size_t>(heads_dim);
             c.qk_dim = static_cast<std::size_t>(qk_dim);
             c.mlp_hidden_dims.assign(mlp_hidden_dims.begin(), mlp_hidden_dims.end());
             c.dense_steps = std::move(dense_steps);
             c.use_layer_norm = use_layer_norm;
             c.lowrank_rank = static_cast<std::size_t>(lowrank_rank);
             c.use_neural_pair_jastrow = use_neural_pair_jastrow;
             c.pair_jastrow_ctx_dim = static_cast<std::size_t>(pair_jastrow_ctx_dim);
             c.pair_jastrow_hidden_dim = static_cast<std::size_t>(pair_jastrow_hidden_dim);
             c.pair_jastrow_scale = pair_jastrow_scale;
             c.pair_jastrow_r0 = pair_jastrow_r0;
             c.determinants = static_cast<std::size_t>(determinants);
             c.bias_orbitals = bias_orbitals;
             c.envelope.kind = parse_envelope(envelope);
             c.jastrow = parse_jastrow(jastrow);
             c.feature_layer.rescale_inputs = rescale_inputs;
             c.feature_layer.zora_features = zora_features;
             if (sys.pbc.enabled) c.feature_layer.kind = net::FeatureLayerKind::kPbc;
             c.states = static_cast<std::size_t>(states);
             c.attn_mode = attn_mode;
             c.use_attn_out_proj = use_attn_out_proj;
             c.use_det_weights = use_det_weights;
             c.envelope_sigma_min = envelope_sigma_min;
             c.pair_rbf_profile = pair_rbf_profile;
             c.use_l0_residual = use_l0_residual;
             c.use_mb_jastrow = use_mb_jastrow;
             c.mb_jastrow_hidden_dim = static_cast<std::size_t>(mb_jastrow_hidden_dim);
             c.use_en_jastrow = use_en_jastrow;
             c.en_jastrow_init_cusp_frac = en_jastrow_init_cusp_frac;
             c.normalize_envelope_pi = normalize_envelope_pi;
             c.normalize_lowrank_heads = normalize_lowrank_heads;
             c.zora_envelope_init = zora_envelope_init;
             c.lowrank_v_kfac_kronecker = lowrank_v_kfac_kronecker;
             return std::make_shared<net::NodusFormerWavefunction>(sys, c, seed);
           }),
           py::arg("system"), py::arg("num_layers") = 4, py::arg("embed_dim") = 256,
           py::arg("num_heads") = 4, py::arg("heads_dim") = 64, py::arg("qk_dim") = 64,
           py::arg("mlp_hidden_dims") = std::vector<int>{256},
           py::arg("dense_steps") = py::none(), py::arg("use_layer_norm") = true,
           py::arg("lowrank_rank") = 32, py::arg("use_neural_pair_jastrow") = true,
           py::arg("pair_jastrow_ctx_dim") = 16, py::arg("pair_jastrow_hidden_dim") = 48,
           py::arg("pair_jastrow_scale") = 0.2, py::arg("pair_jastrow_r0") = 3.5,
           py::arg("determinants") = 16, py::arg("bias_orbitals") = false,
           py::arg("envelope") = "isotropic", py::arg("jastrow") = "simple_ee",
           py::arg("rescale_inputs") = true, py::arg("states") = 0, py::arg("seed") = 42,
           py::arg("attn_mode") = "dense_v", py::arg("use_attn_out_proj") = false,
           py::arg("use_det_weights") = false, py::arg("envelope_sigma_min") = 0.0,
           py::arg("zora_features") = false, py::arg("pair_rbf_profile") = "legacy",
           py::arg("use_l0_residual") = false, py::arg("use_mb_jastrow") = false,
           py::arg("mb_jastrow_hidden_dim") = 48, py::arg("use_en_jastrow") = false,
           py::arg("en_jastrow_init_cusp_frac") = 0.0, py::arg("normalize_envelope_pi") = false,
           py::arg("zora_envelope_init") = false, py::arg("lowrank_v_kfac_kronecker") = false,
           py::arg("normalize_lowrank_heads") = false)
      .def("orbitals", [](const net::NodusFormerWavefunction& wf, F64Array R) {
        core::Arena arena(1 << 20);
        std::vector<F64Array> out;
        for (const auto& t : wf.eval_orbitals(as_matrix(R, 3), arena)) out.push_back(tensor_to_np(t));
        return out;
      });

  py::class_<net::FirNodusFormerConfig>(m, "FirNodusFormerConfig")
      .def(py::init<>())
      .def_readwrite("determinants", &net::FirNodusFormerConfig::determinants)
      .def_readwrite("states", &net::FirNodusFormerConfig::states)
      .def_readwrite("bias_orbitals", &net::FirNodusFormerConfig::bias_orbitals)
      .def_property(
          "rescale_inputs",
          [](const net::FirNodusFormerConfig& c) { return c.feature_layer.rescale_inputs; },
          [](net::FirNodusFormerConfig& c, bool v) { c.feature_layer.rescale_inputs = v; })
      .def_property(
          "zora_features",
          [](const net::FirNodusFormerConfig& c) { return c.feature_layer.zora_features; },
          [](net::FirNodusFormerConfig& c, bool v) { c.feature_layer.zora_features = v; })
      .def_property(
          "envelope",
          [](const net::FirNodusFormerConfig& c) { return envelope_kind_str(c.envelope.kind); },
          [](net::FirNodusFormerConfig& c, const std::string& v) { c.envelope.kind = parse_envelope(v); })
      .def_property(
          "jastrow",
          [](const net::FirNodusFormerConfig& c) { return jastrow_kind_str(c.jastrow); },
          [](net::FirNodusFormerConfig& c, const std::string& v) { c.jastrow = parse_jastrow(v); })
      .def_readwrite("num_layers", &net::FirNodusFormerConfig::num_layers)
      .def_readwrite("embed_dim", &net::FirNodusFormerConfig::embed_dim)
      .def_readwrite("num_heads", &net::FirNodusFormerConfig::num_heads)
      .def_readwrite("heads_dim", &net::FirNodusFormerConfig::heads_dim)
      .def_readwrite("qk_dim", &net::FirNodusFormerConfig::qk_dim)
      .def_readwrite("mlp_hidden_dims", &net::FirNodusFormerConfig::mlp_hidden_dims)
      .def_readwrite("dense_steps", &net::FirNodusFormerConfig::dense_steps)
      .def_readwrite("use_layer_norm", &net::FirNodusFormerConfig::use_layer_norm)
      .def_readwrite("lowrank_rank", &net::FirNodusFormerConfig::lowrank_rank)
      .def_readwrite("use_neural_pair_jastrow", &net::FirNodusFormerConfig::use_neural_pair_jastrow)
      .def_readwrite("pair_jastrow_ctx_dim", &net::FirNodusFormerConfig::pair_jastrow_ctx_dim)
      .def_readwrite("pair_jastrow_hidden_dim", &net::FirNodusFormerConfig::pair_jastrow_hidden_dim)
      .def_readwrite("pair_jastrow_scale", &net::FirNodusFormerConfig::pair_jastrow_scale)
      .def_readwrite("pair_jastrow_r0", &net::FirNodusFormerConfig::pair_jastrow_r0)
      .def_readwrite("ee_cutoff", &net::FirNodusFormerConfig::ee_cutoff)
      .def_readwrite("en_cutoff", &net::FirNodusFormerConfig::en_cutoff)
      .def_readwrite("envelope_cutoff", &net::FirNodusFormerConfig::envelope_cutoff)
      .def_readwrite("jastrow_cutoff", &net::FirNodusFormerConfig::jastrow_cutoff)
      .def_readwrite("max_ee_neighbors", &net::FirNodusFormerConfig::max_ee_neighbors)
      .def_readwrite("max_en_neighbors", &net::FirNodusFormerConfig::max_en_neighbors)
      .def_readwrite("use_register_jastrow", &net::FirNodusFormerConfig::use_register_jastrow)
      .def_readwrite("num_registers", &net::FirNodusFormerConfig::num_registers)
      .def_readwrite("register_dim", &net::FirNodusFormerConfig::register_dim)
      .def_readwrite("register_mlp_dim", &net::FirNodusFormerConfig::register_mlp_dim)
      .def_readwrite("state_scale", &net::FirNodusFormerConfig::state_scale);

  py::class_<net::FirNodusFormerWavefunction, Wavefunction, std::shared_ptr<net::FirNodusFormerWavefunction>>(
      m, "FirNodusFormerWavefunction")
      .def("set_spins", &net::FirNodusFormerWavefunction::set_spins, py::arg("spins"))
      .def_property_readonly("spins", &net::FirNodusFormerWavefunction::spins)
      .def_property_readonly("config", &net::FirNodusFormerWavefunction::config,
                             py::return_value_policy::copy)
      .def_property_readonly("supports_single_electron",
                             &net::FirNodusFormerWavefunction::supports_single_electron)
      .def(py::init([](const SystemSpec& sys, const net::FirNodusFormerConfig& cfg, std::uint64_t seed) {
             return std::make_shared<net::FirNodusFormerWavefunction>(sys, cfg, seed);
           }),
           py::arg("system"), py::arg("config"), py::arg("seed") = 42)
      .def(py::init([](const SystemSpec& sys, int num_layers, int embed_dim, int num_heads, int heads_dim,
                       int qk_dim, std::vector<int> mlp_hidden_dims,
                       std::optional<std::vector<std::size_t>> dense_steps,
                       bool use_layer_norm, int lowrank_rank, bool use_neural_pair_jastrow,
                       int pair_jastrow_ctx_dim, int pair_jastrow_hidden_dim, double pair_jastrow_scale,
                       double pair_jastrow_r0, double ee_cutoff, double en_cutoff,
                       double envelope_cutoff, double jastrow_cutoff,
                       int max_ee_neighbors, int max_en_neighbors,
                       bool use_register_jastrow, int num_registers, int register_dim,
                       int register_mlp_dim, int determinants, bool bias_orbitals,
                       const std::string& envelope, const std::string& jastrow,
                       bool rescale_inputs, bool zora_features, int states, std::uint64_t seed) {
             if (max_ee_neighbors < 0 || max_en_neighbors < 0) {
               throw std::invalid_argument("max_ee_neighbors and max_en_neighbors must be >= 0");
             }
             net::FirNodusFormerConfig c;
             c.num_layers = static_cast<std::size_t>(num_layers);
             c.embed_dim = static_cast<std::size_t>(embed_dim);
             c.num_heads = static_cast<std::size_t>(num_heads);
             c.heads_dim = static_cast<std::size_t>(heads_dim);
             c.qk_dim = static_cast<std::size_t>(qk_dim);
             c.mlp_hidden_dims.assign(mlp_hidden_dims.begin(), mlp_hidden_dims.end());
             c.dense_steps = std::move(dense_steps);
             c.use_layer_norm = use_layer_norm;
             c.lowrank_rank = static_cast<std::size_t>(lowrank_rank);
             c.use_neural_pair_jastrow = use_neural_pair_jastrow;
             c.pair_jastrow_ctx_dim = static_cast<std::size_t>(pair_jastrow_ctx_dim);
             c.pair_jastrow_hidden_dim = static_cast<std::size_t>(pair_jastrow_hidden_dim);
             c.pair_jastrow_scale = pair_jastrow_scale;
             c.pair_jastrow_r0 = pair_jastrow_r0;
             c.ee_cutoff = ee_cutoff;
             c.en_cutoff = en_cutoff;
             c.envelope_cutoff = envelope_cutoff;
             c.jastrow_cutoff = jastrow_cutoff;
             c.max_ee_neighbors = static_cast<std::size_t>(max_ee_neighbors);
             c.max_en_neighbors = static_cast<std::size_t>(max_en_neighbors);
             c.use_register_jastrow = use_register_jastrow;
             c.num_registers = static_cast<std::size_t>(num_registers);
             c.register_dim = static_cast<std::size_t>(register_dim);
             c.register_mlp_dim = static_cast<std::size_t>(register_mlp_dim);
             c.determinants = static_cast<std::size_t>(determinants);
             c.bias_orbitals = bias_orbitals;
             c.envelope.kind = parse_envelope(envelope);
             c.jastrow = parse_jastrow(jastrow);
             c.feature_layer.rescale_inputs = rescale_inputs;
             c.feature_layer.zora_features = zora_features;
             c.states = static_cast<std::size_t>(states);
             return std::make_shared<net::FirNodusFormerWavefunction>(sys, c, seed);
           }),
           py::arg("system"), py::arg("num_layers") = 4, py::arg("embed_dim") = 256,
           py::arg("num_heads") = 4, py::arg("heads_dim") = 16, py::arg("qk_dim") = 8,
           py::arg("mlp_hidden_dims") = std::vector<int>{256},
           py::arg("dense_steps") = py::none(), py::arg("use_layer_norm") = true,
           py::arg("lowrank_rank") = 16, py::arg("use_neural_pair_jastrow") = true,
           py::arg("pair_jastrow_ctx_dim") = 16, py::arg("pair_jastrow_hidden_dim") = 48,
           py::arg("pair_jastrow_scale") = 0.2, py::arg("pair_jastrow_r0") = 3.5,
           py::arg("ee_cutoff") = 5.0, py::arg("en_cutoff") = 20.0,
           py::arg("envelope_cutoff") = 0.0, py::arg("jastrow_cutoff") = 0.0,
           py::arg("max_ee_neighbors") = 64, py::arg("max_en_neighbors") = 64,
           py::arg("use_register_jastrow") = true, py::arg("num_registers") = 16,
           py::arg("register_dim") = 16, py::arg("register_mlp_dim") = 128,
           py::arg("determinants") = 16, py::arg("bias_orbitals") = false,
           py::arg("envelope") = "isotropic", py::arg("jastrow") = "simple_ee",
           py::arg("rescale_inputs") = true, py::arg("zora_features") = false,
           py::arg("states") = 0, py::arg("seed") = 42)
      .def("orbitals", [](const net::FirNodusFormerWavefunction& wf, F64Array R) {
        core::Arena arena(1 << 20);
        std::vector<F64Array> out;
        for (const auto& t : wf.eval_orbitals(as_matrix(R, 3), arena)) out.push_back(tensor_to_np(t));
        return out;
      });

  // --------------------------------------------------------------------------- GTOShell, AOBasis & ScfWavefunction
  py::class_<ham::GTOShell>(m, "GTOShell")
      .def_static("from_raw", [](std::size_t atom_idx, std::array<double, 3> center, int l,
                                 std::vector<double> exps, std::vector<double> raw_coeffs,
                                 std::size_t n_ctr) {
             return ham::AOBasis::make_shell_from_raw(atom_idx, center, l, exps, raw_coeffs, n_ctr);
           },
           py::arg("atom_idx"), py::arg("center"), py::arg("l"), py::arg("exponents"),
           py::arg("raw_coeffs"), py::arg("n_ctr") = 1)
      .def_static("from_bas_env", [](std::size_t atom_idx, std::array<double, 3> center, int l,
                                     std::vector<double> exps, std::vector<double> bas_env_coeffs,
                                     std::size_t n_ctr) {
             return ham::AOBasis::make_shell_from_bas_env(atom_idx, center, l, exps, bas_env_coeffs, n_ctr);
           },
           py::arg("atom_idx"), py::arg("center"), py::arg("l"), py::arg("exponents"),
           py::arg("bas_env_coeffs"), py::arg("n_ctr") = 1);

  py::class_<ham::AOBasis>(m, "AOBasis")
      .def(py::init<bool>(), py::arg("cartesian") = false)
      .def(py::init<std::vector<ham::GTOShell>, bool>(),
           py::arg("shells"), py::arg("cartesian") = false)
      .def_static("sto3g", &ham::AOBasis::sto3g, py::arg("system"), py::arg("cartesian") = false)
      .def("add_shell",
           [](ham::AOBasis& basis,
              F64Array center,
              int l,
              F64Array exponents,
              F64Array coeffs,
              bool cartesian,
              const std::string& coeff_mode,
              std::size_t atom_idx) {
             if (center.size() != 3) {
               throw std::invalid_argument("AOBasis.add_shell: center must have 3 coordinates (Bohr)");
             }
             if (exponents.ndim() != 1 || exponents.size() == 0) {
               throw std::invalid_argument("AOBasis.add_shell: exponents must be a non-empty 1D array");
             }
             const std::size_t n_prim = static_cast<std::size_t>(exponents.size());
             std::size_t n_ctr = 1;
             if (coeffs.ndim() == 1) {
               if (static_cast<std::size_t>(coeffs.size()) != n_prim) {
                 throw std::invalid_argument("AOBasis.add_shell: 1D coeffs length must match exponents");
               }
               n_ctr = 1;
             } else if (coeffs.ndim() == 2) {
               if (static_cast<std::size_t>(coeffs.shape(0)) != n_prim || coeffs.shape(1) <= 0) {
                 throw std::invalid_argument("AOBasis.add_shell: 2D coeffs must have shape (n_prim, n_ctr)");
               }
               n_ctr = static_cast<std::size_t>(coeffs.shape(1));
             } else {
               throw std::invalid_argument("AOBasis.add_shell: coeffs must be 1D (n_prim,) or 2D (n_prim, n_ctr)");
             }
             const std::array<double, 3> c3{center.data()[0], center.data()[1], center.data()[2]};
             const std::vector<double> exp_v(exponents.data(), exponents.data() + n_prim);
             const std::vector<double> coeff_v(coeffs.data(), coeffs.data() + n_prim * n_ctr);
             basis.add_pyscf_shell(c3, l, exp_v, coeff_v, n_ctr, cartesian, coeff_mode, atom_idx);
           },
           py::arg("center"),
           py::arg("l"),
           py::arg("exponents"),
           py::arg("coeffs"),
           py::arg("cartesian") = false,
           py::arg("coeff_mode") = "bas_env",
           py::arg("atom_idx") = 0,
           "Append a GTO shell. Default coeff_mode='bas_env' expects PySCF mol._env contraction "
           "coefficients reshaped as (n_prim, n_ctr); coeff_mode='raw' expects mol.bas_ctr_coeff(ib); "
           "coeff_mode='norm' expects fully normalized coefficients.")
      .def("nao", &ham::AOBasis::num_ao, "Total number of atomic orbitals")
      .def_property_readonly("num_ao", &ham::AOBasis::num_ao)
      .def_property_readonly("num_shells", &ham::AOBasis::num_shells)
      .def_property_readonly("is_cartesian", &ham::AOBasis::is_cartesian)
      .def("eval_ao",
           [](const ham::AOBasis& basis, F64Array coords) -> F64Array {
             const std::size_t nao = basis.num_ao();
             if (coords.ndim() == 1) {
               if (coords.size() != 3) {
                 throw std::invalid_argument("AOBasis.eval_ao: 1D coords must have shape (3,)");
               }
               F64Array out(static_cast<py::ssize_t>(nao));
               if (nao > 0) basis.eval_ao(coords.data(), out.mutable_data());
               return out;
             }
             if (coords.ndim() != 2 || coords.shape(1) != 3) {
               throw std::invalid_argument("AOBasis.eval_ao: coords must have shape (N_pts, 3)");
             }
             const std::size_t n_pts = static_cast<std::size_t>(coords.shape(0));
             F64Array out({static_cast<py::ssize_t>(n_pts), static_cast<py::ssize_t>(nao)});
             if (n_pts > 0 && nao > 0) {
               py::gil_scoped_release nogil;
               basis.eval_ao_batch(core::ConstMatrixView(coords.data(), n_pts, 3),
                                   core::MatrixView<double>(out.mutable_data(), n_pts, nao));
             }
             return out;
           },
           py::arg("coords"),
           "Evaluate AO basis values [N_pts, nao] at 3D Bohr coordinates [N_pts, 3]")
      .def("eval_ao_batch", [](const ham::AOBasis& b, F64Array pts_n_x_3) {
             const core::ConstMatrixView P = as_matrix(pts_n_x_3, 3);
             const std::size_t N = P.rows();
             const std::size_t nao = b.num_ao();
             F64Array out({static_cast<py::ssize_t>(N), static_cast<py::ssize_t>(nao)});
             core::MatrixView<double> M(out.mutable_data(), N, nao);
             {
               py::gil_scoped_release nogil;
               b.eval_ao_batch(P, M);
             }
             return out;
           }, py::arg("points"));

  py::class_<ham::ScfWavefunction, Wavefunction, std::shared_ptr<ham::ScfWavefunction>>(m, "ScfWavefunction")
      .def(py::init([](const SystemSpec& sys, F64Array mo_alpha, py::object mo_beta) {
             ham::ScfSpec spec;
             spec.system = sys;
             spec.basis = ham::AOBasis::sto3g(sys);
             if (mo_alpha.ndim() != 2) throw std::invalid_argument("mo_coeff_alpha must be [nao, nmo]");
             spec.mo_coeff_alpha.resize({static_cast<std::size_t>(mo_alpha.shape(0)), static_cast<std::size_t>(mo_alpha.shape(1))}, false);
             std::copy(mo_alpha.data(), mo_alpha.data() + mo_alpha.size(), spec.mo_coeff_alpha.data());
             if (!mo_beta.is_none()) {
               F64Array mb = mo_beta.cast<F64Array>();
               if (mb.ndim() != 2) throw std::invalid_argument("mo_coeff_beta must be [nao, nmo]");
               spec.restricted = false;
               spec.mo_coeff_beta.resize({static_cast<std::size_t>(mb.shape(0)), static_cast<std::size_t>(mb.shape(1))}, false);
               std::copy(mb.data(), mb.data() + mb.size(), spec.mo_coeff_beta.data());
             }
             return std::make_shared<ham::ScfWavefunction>(std::move(spec));
           }),
           py::arg("system"), py::arg("mo_coeff_alpha"), py::arg("mo_coeff_beta") = py::none(),
           "Hartree-Fock Slater determinant on the built-in STO-3G basis (PySCF 'sto-3g' AO order)")
      .def(py::init([](const SystemSpec& sys, const ham::AOBasis& basis, F64Array mo_alpha, py::object mo_beta,
                       py::object occ_alpha, py::object occ_beta, py::object ci_weights) {
             ham::ScfSpec spec;
             spec.system = sys;
             spec.basis = basis;
             if (mo_alpha.ndim() != 2) throw std::invalid_argument("mo_coeff_alpha must be [nao, nmo]");
             spec.mo_coeff_alpha.resize({static_cast<std::size_t>(mo_alpha.shape(0)), static_cast<std::size_t>(mo_alpha.shape(1))}, false);
             std::copy(mo_alpha.data(), mo_alpha.data() + mo_alpha.size(), spec.mo_coeff_alpha.data());
             if (!mo_beta.is_none()) {
               F64Array mb = mo_beta.cast<F64Array>();
               if (mb.ndim() != 2) throw std::invalid_argument("mo_coeff_beta must be [nao, nmo]");
               spec.restricted = false;
               spec.mo_coeff_beta.resize({static_cast<std::size_t>(mb.shape(0)), static_cast<std::size_t>(mb.shape(1))}, false);
               std::copy(mb.data(), mb.data() + mb.size(), spec.mo_coeff_beta.data());
             }
             if (!occ_alpha.is_none() || !occ_beta.is_none() || !ci_weights.is_none()) {
               using I32Array = py::array_t<int, py::array::c_style | py::array::forcecast>;
               std::size_t kdet = 0;
               if (!occ_alpha.is_none()) {
                 I32Array oa = occ_alpha.cast<I32Array>();
                 if (oa.ndim() != 2 || static_cast<std::size_t>(oa.shape(1)) != sys.n_alpha()) {
                   throw std::invalid_argument("occ_alpha must have shape [K, n_alpha]");
                 }
                 kdet = static_cast<std::size_t>(oa.shape(0));
                 spec.occ_alpha.assign(oa.data(), oa.data() + oa.size());
               }
               if (!occ_beta.is_none()) {
                 I32Array ob = occ_beta.cast<I32Array>();
                 if (ob.ndim() != 2 || static_cast<std::size_t>(ob.shape(1)) != sys.n_beta()) {
                   throw std::invalid_argument("occ_beta must have shape [K, n_beta]");
                 }
                 const std::size_t kb = static_cast<std::size_t>(ob.shape(0));
                 if (kdet > 0 && kb != kdet) {
                   throw std::invalid_argument("occ_alpha and occ_beta must have the same number of determinants K");
                 }
                 kdet = kb;
                 spec.occ_beta.assign(ob.data(), ob.data() + ob.size());
               }
               if (!ci_weights.is_none()) {
                 F64Array cw = ci_weights.cast<F64Array>();
                 if (cw.ndim() != 1 && cw.ndim() != 2) {
                   throw std::invalid_argument("ci_weights must have shape [K] or [S, K]");
                 }
                 const std::size_t kc = static_cast<std::size_t>(cw.shape(cw.ndim() - 1));
                 if (kdet > 0 && kc != kdet) {
                   throw std::invalid_argument("ci_weights last dimension must equal K");
                 }
                 kdet = kc;
                 spec.num_states = (cw.ndim() == 2) ? static_cast<std::size_t>(cw.shape(0)) : 1;
                 spec.ci_weights.assign(cw.data(), cw.data() + cw.size());
               }
               if (kdet == 0) throw std::invalid_argument("ScfWavefunction: num_dets must be >= 1");
               spec.num_dets = kdet;
             }
             return std::make_shared<ham::ScfWavefunction>(std::move(spec));
           }),
           py::arg("system"), py::arg("basis"), py::arg("mo_coeff_alpha"), py::arg("mo_coeff_beta") = py::none(),
           py::arg("occ_alpha") = py::none(), py::arg("occ_beta") = py::none(),
           py::arg("ci_weights") = py::none(),
           "Single- or multi-determinant Slater wavefunction on an arbitrary PySCF AOBasis")
      .def_property_readonly("basis", &ham::ScfWavefunction::basis, py::return_value_policy::copy);

  m.def("run_cisd",
        [](const SystemSpec& sys, py::object basis_obj, std::size_t num_states,
           bool restricted, std::size_t max_dets, bool include_doubles) {
          ham::AOBasis basis = basis_obj.is_none()
                                   ? ham::AOBasis::sto3g(sys, false)
                                   : basis_obj.cast<ham::AOBasis>();
          ham::CisdOptions opts;
          opts.hf.restricted = restricted;
          opts.max_dets = max_dets;
          opts.include_doubles = include_doubles;
          ham::CisdResult res;
          {
            py::gil_scoped_release g;
            res = ham::run_cisd(sys, basis, num_states, opts);
          }
          py::dict d;
          d["converged"] = res.converged;
          d["hf_energy"] = res.hf_energy;
          d["num_states"] = res.spec.num_states;
          d["num_dets"] = res.spec.num_dets;
          d["state_energies"] = vec_to_np(res.state_energies);
          d["mo_energy_alpha"] = vec_to_np(res.mo_energy_alpha);
          d["mo_energy_beta"] = vec_to_np(res.mo_energy_beta);
          d["scf_wavefunction"] = std::make_shared<ham::ScfWavefunction>(std::move(res.spec));
          return d;
        },
        py::arg("system"), py::arg("basis") = py::none(), py::arg("num_states") = 2,
        py::arg("restricted") = true, py::arg("max_dets") = 512,
        py::arg("include_doubles") = true,
        "Run analytic-GTO HF + CIS/CISD diagonalization and return multi-state ScfWavefunction & energies");

  m.def("diagonalize_energy_matrix",
        [](F64Array e_mat) {
          if (e_mat.ndim() != 2 || e_mat.shape(0) != e_mat.shape(1)) {
            throw std::invalid_argument("diagonalize_energy_matrix requires a square [S, S] array");
          }
          const std::size_t S = static_cast<std::size_t>(e_mat.shape(0));
          core::linalg::RealEigResult eig;
          {
            py::gil_scoped_release g;
            eig = core::linalg::eig_real(core::ConstMatrixView(e_mat.data(), S, S));
          }
          double asym_sq = 0.0;
          for (std::size_t r = 0; r < S; ++r) {
            for (std::size_t c = 0; c < S; ++c) {
              const double diff = e_mat.at(r, c) - e_mat.at(c, r);
              asym_sq += diff * diff;
            }
          }
          double max_im = 0.0;
          std::vector<double> gaps(S, 0.0);
          for (std::size_t s = 0; s < S; ++s) {
            max_im = std::max(max_im, std::abs(eig.eigvals_im[s]));
            if (S > 0) gaps[s] = eig.eigvals_re[s] - eig.eigvals_re[0];
          }
          py::dict d;
          d["info"] = eig.info;
          d["eigenvalues_re"] = vec_to_np(eig.eigvals_re);
          d["eigenvalues_im"] = vec_to_np(eig.eigvals_im);
          d["excitation_energies"] = vec_to_np(gaps);
          d["eigenvectors_re"] = tensor_to_np(eig.eigvecs_re);
          d["eigenvectors_im"] = tensor_to_np(eig.eigvecs_im);
          d["max_imag_eigval"] = max_im;
          d["asymmetry_norm"] = std::sqrt(asym_sq);
          return d;
        },
        py::arg("energy_matrix"),
        "Diagonalize a general real S x S NES-VMC energy matrix via LAPACK dgeev");

  // --------------------------------------------------------------------------- Custom ECPs & Link-Atom Pseudopotentials
  py::class_<ham::ECPGaussianTerm>(m, "ECPGaussianTerm")
      .def(py::init([](int l, int n, double alpha, double coeff) {
             return ham::ECPGaussianTerm{l, n, alpha, coeff};
           }),
           py::arg("l") = -1, py::arg("n") = 2, py::arg("alpha") = 1.0, py::arg("coeff") = 0.0,
           "Gaussian primitive coeff * r^(n - 2) * exp(-alpha * r^2) (l = -1 for local ul, l >= 0 for channel l)")
      .def_readwrite("l", &ham::ECPGaussianTerm::l)
      .def_readwrite("n", &ham::ECPGaussianTerm::n)
      .def_readwrite("alpha", &ham::ECPGaussianTerm::alpha)
      .def_readwrite("coeff", &ham::ECPGaussianTerm::coeff);

  py::class_<ham::ECPAtomSpec>(m, "ECPAtomSpec")
      .def(py::init([](const std::string& symbol, int core_electrons, std::vector<ham::ECPGaussianTerm> terms) {
             return ham::ECPAtomSpec{symbol, core_electrons, std::move(terms)};
           }),
           py::arg("symbol") = "", py::arg("core_electrons") = 0,
           py::arg("terms") = std::vector<ham::ECPGaussianTerm>{})
      .def_readwrite("symbol", &ham::ECPAtomSpec::symbol)
      .def_readwrite("core_electrons", &ham::ECPAtomSpec::core_electrons)
      .def_readwrite("terms", &ham::ECPAtomSpec::terms)
      .def("add_term", [](ham::ECPAtomSpec& s, int l, int n, double alpha, double coeff) {
             s.terms.push_back(ham::ECPGaussianTerm{l, n, alpha, coeff});
           }, py::arg("l"), py::arg("n"), py::arg("alpha"), py::arg("coeff"))
      .def_static("from_nwchem", [](const std::string& nwchem_text, const std::string& symbol) {
             return ham::load_ecp_spec(nwchem_text, symbol);
           }, py::arg("nwchem_text"), py::arg("symbol") = "",
           "Parse an NWChem/PySCF ECP text block for `symbol`")
      .def_static("builtin", &ham::load_ecp_spec, py::arg("ecp_name"), py::arg("symbol"),
           "Load built-in 'ccecp' or 'bfd' ECP spec for `symbol`")
      .def_static("make_link_atom_c_cap",
                  [](const std::string& symbol, int core_electrons,
                     int ul_n, double ul_alpha, double ul_coeff,
                     int s_n, double s_alpha, double s_coeff) {
                    ham::ECPAtomSpec sp;
                    sp.symbol = symbol;
                    sp.core_electrons = core_electrons;
                    if (ul_coeff != 0.0) {
                      sp.terms.push_back(ham::ECPGaussianTerm{-1, ul_n, ul_alpha, ul_coeff});
                    }
                    if (s_coeff != 0.0) {
                      sp.terms.push_back(ham::ECPGaussianTerm{0, s_n, s_alpha, s_coeff});
                    }
                    return sp;
                  },
                  py::arg("symbol") = "C_cap", py::arg("core_electrons") = 2,
                  py::arg("ul_n") = 2, py::arg("ul_alpha") = 1.55, py::arg("ul_coeff") = -0.92,
                  py::arg("s_n") = 2, py::arg("s_alpha") = 2.75, py::arg("s_coeff") = 11.80,
                  "Construct 1-valence-electron pseudized covalent link-atom ECP (`C_cap`, Z_eff = 1)");

  // --------------------------------------------------------------------------- FDE Potential
  m.def("prefilter_cubic_bspline_3d",
        [](F64Array values_3d) {
          if (values_3d.ndim() != 3) {
            throw std::invalid_argument("prefilter_cubic_bspline_3d: values_3d must be 3D (Nx, Ny, Nz)");
          }
          const std::array<int, 3> sh{
              static_cast<int>(values_3d.shape(0)),
              static_cast<int>(values_3d.shape(1)),
              static_cast<int>(values_3d.shape(2)),
          };
          std::vector<double> coeffs;
          {
            py::gil_scoped_release nogil;
            coeffs = ham::prefilter_cubic_bspline_3d(values_3d.data(), sh);
          }
          F64Array out({static_cast<py::ssize_t>(sh[0]),
                        static_cast<py::ssize_t>(sh[1]),
                        static_cast<py::ssize_t>(sh[2])});
          std::copy(coeffs.begin(), coeffs.end(), out.mutable_data());
          return out;
        },
        py::arg("values_3d"),
        "Compute exact C^2 3D cardinal cubic B-spline coefficients on (Nx, Ny, Nz) (Nx, Ny, Nz >= 4)");

  auto configure_smooth_spec = [](ham::FDEPotentialSpec& spec,
                                  py::object bspline_coeffs_3d,
                                  F64Array box_origin,
                                  F64Array spacings,
                                  py::object near_r_B,
                                  py::object near_Z_B,
                                  py::object near_q_cons,
                                  py::object near_mu_cons,
                                  double omega_split,
                                  double taper_margin_bohr,
                                  py::object near_species_idx,
                                  py::object u_sr_table,
                                  py::object u_sr_r_cut,
                                  py::object u_sr_table_beta,
                                  py::object macro_v_3d,
                                  py::object macro_origin,
                                  py::object macro_spacings,
                                  py::object bspline_coeffs_beta_3d,
                                  int n_alpha,
                                  double const_energy) {
    spec.smooth_enabled = true;
    spec.omega_split = omega_split;
    spec.taper_margin_bohr = taper_margin_bohr;
    spec.n_alpha = n_alpha;
    spec.const_energy = const_energy;

    if (box_origin.size() != 3 || spacings.size() != 3) {
      throw std::invalid_argument("FDEPotentialSpec.set_smooth: box_origin and spacings must have length 3");
    }
    spec.box_origin = {box_origin.data()[0], box_origin.data()[1], box_origin.data()[2]};
    spec.spacings = {spacings.data()[0], spacings.data()[1], spacings.data()[2]};

    if (!bspline_coeffs_3d.is_none()) {
      F64Array bs = bspline_coeffs_3d.cast<F64Array>();
      if (bs.ndim() != 3) {
        throw std::invalid_argument("bspline_coeffs_3d must be 3D (Nx, Ny, Nz)");
      }
      spec.grid_shape = {
          static_cast<int>(bs.shape(0)),
          static_cast<int>(bs.shape(1)),
          static_cast<int>(bs.shape(2)),
      };
      spec.bspline_coeffs_3d.assign(bs.data(), bs.data() + bs.size());
    } else {
      spec.grid_shape = {0, 0, 0};
      spec.bspline_coeffs_3d.clear();
    }

    if (!bspline_coeffs_beta_3d.is_none()) {
      F64Array bsb = bspline_coeffs_beta_3d.cast<F64Array>();
      if (bsb.ndim() != 3) {
        throw std::invalid_argument("bspline_coeffs_beta_3d must be 3D (Nx, Ny, Nz)");
      }
      spec.bspline_coeffs_beta_3d.assign(bsb.data(), bsb.data() + bsb.size());
    } else {
      spec.bspline_coeffs_beta_3d.clear();
    }

    if (!near_Z_B.is_none()) {
      F64Array zb = near_Z_B.cast<F64Array>();
      if (zb.ndim() != 1) throw std::invalid_argument("near_Z_B must be 1D");
      const std::size_t nn = static_cast<std::size_t>(zb.size());
      spec.near_Z_B.assign(zb.data(), zb.data() + nn);
      if (nn == 0) {
        spec.near_r_B.clear();
        spec.near_q_cons.clear();
      } else {
        if (near_r_B.is_none() || near_q_cons.is_none()) {
          throw std::invalid_argument("near_r_B and near_q_cons required when near_Z_B is non-empty");
        }
        F64Array rb = near_r_B.cast<F64Array>();
        F64Array qb = near_q_cons.cast<F64Array>();
        if (rb.ndim() != 2 || static_cast<std::size_t>(rb.shape(0)) != nn || rb.shape(1) != 3) {
          throw std::invalid_argument("near_r_B must have shape (N_near, 3)");
        }
        if (qb.ndim() != 1 || static_cast<std::size_t>(qb.size()) != nn) {
          throw std::invalid_argument("near_q_cons must have shape (N_near,)");
        }
        spec.near_r_B.assign(rb.data(), rb.data() + rb.size());
        spec.near_q_cons.assign(qb.data(), qb.data() + qb.size());
      }
    } else {
      spec.near_r_B.clear();
      spec.near_Z_B.clear();
      spec.near_q_cons.clear();
    }

    if (!near_mu_cons.is_none()) {
      F64Array mu = near_mu_cons.cast<F64Array>();
      if (mu.size() == 0) {
        spec.near_mu_cons.clear();
      } else {
        if (mu.ndim() != 2 || mu.shape(1) != 3) {
          throw std::invalid_argument("near_mu_cons must have shape (N_near, 3)");
        }
        spec.near_mu_cons.assign(mu.data(), mu.data() + mu.size());
      }
    } else {
      spec.near_mu_cons.clear();
    }

    if (!near_species_idx.is_none()) {
      py::array_t<int, py::array::c_style | py::array::forcecast> sp_arr = near_species_idx.cast<py::array_t<int, py::array::c_style | py::array::forcecast>>();
      spec.near_species_idx.assign(sp_arr.data(), sp_arr.data() + sp_arr.size());
    } else {
      spec.near_species_idx.clear();
    }

    if (!u_sr_table.is_none()) {
      F64Array ut = u_sr_table.cast<F64Array>();
      if (ut.size() == 0) {
        spec.u_sr_n_species = 0;
        spec.u_sr_n_knots = 0;
        spec.u_sr_table.clear();
        spec.u_sr_r_cut.clear();
      } else {
        if (ut.ndim() == 1) {
          spec.u_sr_n_species = 1;
          spec.u_sr_n_knots = static_cast<int>(ut.shape(0));
        } else if (ut.ndim() == 2) {
          spec.u_sr_n_species = static_cast<int>(ut.shape(0));
          spec.u_sr_n_knots = static_cast<int>(ut.shape(1));
        } else {
          throw std::invalid_argument("u_sr_table must have shape (N_species, N_knots) or (N_knots,)");
        }
        spec.u_sr_table.assign(ut.data(), ut.data() + ut.size());
        if (u_sr_r_cut.is_none()) {
          throw std::invalid_argument("u_sr_r_cut required when u_sr_table is provided");
        }
        if (py::isinstance<py::float_>(u_sr_r_cut) || py::isinstance<py::int_>(u_sr_r_cut)) {
          spec.u_sr_r_cut.assign(static_cast<std::size_t>(spec.u_sr_n_species), u_sr_r_cut.cast<double>());
        } else {
          F64Array rc_arr = u_sr_r_cut.cast<F64Array>();
          if (rc_arr.size() == 1 && spec.u_sr_n_species > 1) {
            spec.u_sr_r_cut.assign(static_cast<std::size_t>(spec.u_sr_n_species), rc_arr.data()[0]);
          } else {
            spec.u_sr_r_cut.assign(rc_arr.data(), rc_arr.data() + rc_arr.size());
          }
        }
      }
    } else {
      spec.u_sr_n_species = 0;
      spec.u_sr_n_knots = 0;
      spec.u_sr_table.clear();
      spec.u_sr_r_cut.clear();
    }

    if (!u_sr_table_beta.is_none()) {
      F64Array utb = u_sr_table_beta.cast<F64Array>();
      spec.u_sr_table_beta.assign(utb.data(), utb.data() + utb.size());
    } else {
      spec.u_sr_table_beta.clear();
    }

    if (!macro_v_3d.is_none()) {
      F64Array mv = macro_v_3d.cast<F64Array>();
      if (mv.size() == 0) {
        spec.macro_grid_shape = {0, 0, 0};
        spec.macro_v_3d.clear();
      } else {
        if (mv.ndim() != 3) throw std::invalid_argument("macro_v_3d must be 3D (Mx, My, Mz)");
        if (macro_origin.is_none() || macro_spacings.is_none()) {
          throw std::invalid_argument("macro_origin and macro_spacings required when macro_v_3d is set");
        }
        F64Array mo = macro_origin.cast<F64Array>();
        F64Array ms = macro_spacings.cast<F64Array>();
        if (mo.size() != 3 || ms.size() != 3) {
          throw std::invalid_argument("macro_origin and macro_spacings must have length 3");
        }
        spec.macro_grid_shape = {
            static_cast<int>(mv.shape(0)),
            static_cast<int>(mv.shape(1)),
            static_cast<int>(mv.shape(2)),
        };
        spec.macro_origin = {mo.data()[0], mo.data()[1], mo.data()[2]};
        spec.macro_spacings = {ms.data()[0], ms.data()[1], ms.data()[2]};
        spec.macro_v_3d.assign(mv.data(), mv.data() + mv.size());
      }
    } else {
      spec.macro_grid_shape = {0, 0, 0};
      spec.macro_v_3d.clear();
    }

    spec.validate();
  };

  py::class_<ham::FDEPotentialSpec>(m, "FDEPotentialSpec")
      .def(py::init<>())
      .def(py::init([](F64Array v_emb_3d,
                       F64Array box_origin,
                       F64Array spacings,
                       F64Array r_atoms_B,
                       F64Array q_eff_B,
                       double const_energy,
                       py::object v_emb_beta_3d,
                       int n_alpha) {
             if (v_emb_3d.ndim() != 3) {
               throw std::invalid_argument("FDEPotentialSpec: v_emb_3d must have 3 dimensions (Nx, Ny, Nz)");
             }
             if (box_origin.size() != 3) {
               throw std::invalid_argument("FDEPotentialSpec: box_origin must have length 3");
             }
             if (spacings.size() != 3) {
               throw std::invalid_argument("FDEPotentialSpec: spacings must have length 3");
             }
             if (q_eff_B.ndim() != 1) {
               throw std::invalid_argument("FDEPotentialSpec: q_eff_B must be a 1D array of shape (N_B,)");
             }
             const std::size_t n_b = static_cast<std::size_t>(q_eff_B.size());
             if (n_b == 0) {
               if (r_atoms_B.size() != 0) {
                 throw std::invalid_argument("FDEPotentialSpec: r_atoms_B must be empty when q_eff_B is empty");
               }
             } else if (r_atoms_B.ndim() != 2 ||
                        static_cast<std::size_t>(r_atoms_B.shape(0)) != n_b ||
                        r_atoms_B.shape(1) != 3) {
               throw std::invalid_argument("FDEPotentialSpec: r_atoms_B must have shape (N_B, 3)");
             }

             ham::FDEPotentialSpec spec;
             spec.grid_shape = {
                 static_cast<int>(v_emb_3d.shape(0)),
                 static_cast<int>(v_emb_3d.shape(1)),
                 static_cast<int>(v_emb_3d.shape(2)),
             };
             spec.v_emb_3d.assign(v_emb_3d.data(), v_emb_3d.data() + v_emb_3d.size());
             if (!v_emb_beta_3d.is_none()) {
               F64Array vb = v_emb_beta_3d.cast<F64Array>();
               if (vb.ndim() != 3) throw std::invalid_argument("v_emb_beta_3d must be 3D");
               spec.v_emb_beta_3d.assign(vb.data(), vb.data() + vb.size());
             }
             spec.box_origin = {box_origin.data()[0], box_origin.data()[1], box_origin.data()[2]};
             spec.spacings = {spacings.data()[0], spacings.data()[1], spacings.data()[2]};
             spec.r_atoms_B.assign(r_atoms_B.data(), r_atoms_B.data() + r_atoms_B.size());
             spec.q_eff_B.assign(q_eff_B.data(), q_eff_B.data() + q_eff_B.size());
             spec.const_energy = const_energy;
             spec.n_alpha = n_alpha;
             spec.validate();
             return spec;
           }),
           py::arg("v_emb_3d"),
           py::arg("box_origin"),
           py::arg("spacings"),
           py::arg("r_atoms_B"),
           py::arg("q_eff_B"),
           py::arg("const_energy") = 0.0,
           py::arg("v_emb_beta_3d") = py::none(),
           py::arg("n_alpha") = -1)
      .def_static("from_smooth",
                  [configure_smooth_spec](py::object bspline_coeffs_3d,
                                          F64Array box_origin,
                                          F64Array spacings,
                                          py::object near_r_B,
                                          py::object near_Z_B,
                                          py::object near_q_cons,
                                          py::object near_mu_cons,
                                          double omega_split,
                                          double taper_margin_bohr,
                                          py::object near_species_idx,
                                          py::object u_sr_table,
                                          py::object u_sr_r_cut,
                                          py::object u_sr_table_beta,
                                          py::object macro_v_3d,
                                          py::object macro_origin,
                                          py::object macro_spacings,
                                          py::object bspline_coeffs_beta_3d,
                                          int n_alpha,
                                          double const_energy) {
                    ham::FDEPotentialSpec spec;
                    configure_smooth_spec(
                        spec, bspline_coeffs_3d, box_origin, spacings,
                        near_r_B, near_Z_B, near_q_cons, near_mu_cons,
                        omega_split, taper_margin_bohr, near_species_idx,
                        u_sr_table, u_sr_r_cut, u_sr_table_beta,
                        macro_v_3d, macro_origin, macro_spacings,
                        bspline_coeffs_beta_3d, n_alpha, const_energy);
                    return spec;
                  },
                  py::arg("bspline_coeffs_3d"),
                  py::arg("box_origin"),
                  py::arg("spacings"),
                  py::arg("near_r_B") = py::none(),
                  py::arg("near_Z_B") = py::none(),
                  py::arg("near_q_cons") = py::none(),
                  py::arg("near_mu_cons") = py::none(),
                  py::arg("omega_split") = 1.2,
                  py::arg("taper_margin_bohr") = 0.85,
                  py::arg("near_species_idx") = py::none(),
                  py::arg("u_sr_table") = py::none(),
                  py::arg("u_sr_r_cut") = py::none(),
                  py::arg("u_sr_table_beta") = py::none(),
                  py::arg("macro_v_3d") = py::none(),
                  py::arg("macro_origin") = py::none(),
                  py::arg("macro_spacings") = py::none(),
                  py::arg("bspline_coeffs_beta_3d") = py::none(),
                  py::arg("n_alpha") = -1,
                  py::arg("const_energy") = 0.0)
      .def("set_smooth",
           [configure_smooth_spec](ham::FDEPotentialSpec& spec,
                                   py::object bspline_coeffs_3d,
                                   F64Array box_origin,
                                   F64Array spacings,
                                   py::object near_r_B,
                                   py::object near_Z_B,
                                   py::object near_q_cons,
                                   py::object near_mu_cons,
                                   double omega_split,
                                   double taper_margin_bohr,
                                   py::object near_species_idx,
                                   py::object u_sr_table,
                                   py::object u_sr_r_cut,
                                   py::object u_sr_table_beta,
                                   py::object macro_v_3d,
                                   py::object macro_origin,
                                   py::object macro_spacings,
                                   py::object bspline_coeffs_beta_3d,
                                   int n_alpha,
                                   double const_energy) {
             configure_smooth_spec(
                 spec, bspline_coeffs_3d, box_origin, spacings,
                 near_r_B, near_Z_B, near_q_cons, near_mu_cons,
                 omega_split, taper_margin_bohr, near_species_idx,
                 u_sr_table, u_sr_r_cut, u_sr_table_beta,
                 macro_v_3d, macro_origin, macro_spacings,
                 bspline_coeffs_beta_3d, n_alpha, const_energy);
           },
           py::arg("bspline_coeffs_3d"),
           py::arg("box_origin"),
           py::arg("spacings"),
           py::arg("near_r_B") = py::none(),
           py::arg("near_Z_B") = py::none(),
           py::arg("near_q_cons") = py::none(),
           py::arg("near_mu_cons") = py::none(),
           py::arg("omega_split") = 1.2,
           py::arg("taper_margin_bohr") = 0.85,
           py::arg("near_species_idx") = py::none(),
           py::arg("u_sr_table") = py::none(),
           py::arg("u_sr_r_cut") = py::none(),
           py::arg("u_sr_table_beta") = py::none(),
           py::arg("macro_v_3d") = py::none(),
           py::arg("macro_origin") = py::none(),
           py::arg("macro_spacings") = py::none(),
           py::arg("bspline_coeffs_beta_3d") = py::none(),
           py::arg("n_alpha") = -1,
           py::arg("const_energy") = 0.0)
      .def("set_spin_potential",
           [](ham::FDEPotentialSpec& spec,
              py::object v_emb_beta_3d,
              py::object bspline_coeffs_beta_3d,
              int n_alpha,
              py::object u_sr_table_beta) {
             spec.n_alpha = n_alpha;
             if (!v_emb_beta_3d.is_none()) {
               F64Array vb = v_emb_beta_3d.cast<F64Array>();
               spec.v_emb_beta_3d.assign(vb.data(), vb.data() + vb.size());
             }
             if (!bspline_coeffs_beta_3d.is_none()) {
               F64Array bsb = bspline_coeffs_beta_3d.cast<F64Array>();
               spec.bspline_coeffs_beta_3d.assign(bsb.data(), bsb.data() + bsb.size());
             }
             if (!u_sr_table_beta.is_none()) {
               F64Array utb = u_sr_table_beta.cast<F64Array>();
               spec.u_sr_table_beta.assign(utb.data(), utb.data() + utb.size());
             }
             spec.validate();
           },
           py::arg("v_emb_beta_3d") = py::none(),
           py::arg("bspline_coeffs_beta_3d") = py::none(),
           py::arg("n_alpha") = -1,
           py::arg("u_sr_table_beta") = py::none())
      .def("set_polarizable",
           [](ham::FDEPotentialSpec& spec,
              F64Array pol_coords,
              F64Array pol_alpha,
              F64Array pol_mu_induced_mean,
              py::object pol_E_mean,
              double pol_thole_a,
              double pol_cp_factor,
              double pol_self_energy,
              py::object r_atoms_A,
              py::object z_atoms_A) {
             if (pol_alpha.ndim() != 1) throw std::invalid_argument("pol_alpha must be 1D (N_pol,)");
             const std::size_t np = static_cast<std::size_t>(pol_alpha.size());
             if (np == 0) {
               spec.pol_coords.clear();
               spec.pol_alpha.clear();
               spec.pol_mu_induced_mean.clear();
               spec.pol_E_mean.clear();
               spec.pol_r_atoms_A.clear();
               spec.pol_z_atoms_A.clear();
               spec.pol_self_energy = 0.0;
               spec.pol_cp_factor = 0.0;
               return;
             }
             if (pol_coords.ndim() != 2 || static_cast<std::size_t>(pol_coords.shape(0)) != np || pol_coords.shape(1) != 3) {
               throw std::invalid_argument("pol_coords must have shape (N_pol, 3)");
             }
             if (pol_mu_induced_mean.ndim() != 2 || static_cast<std::size_t>(pol_mu_induced_mean.shape(0)) != np || pol_mu_induced_mean.shape(1) != 3) {
               throw std::invalid_argument("pol_mu_induced_mean must have shape (N_pol, 3)");
             }
             spec.pol_coords.assign(pol_coords.data(), pol_coords.data() + pol_coords.size());
             spec.pol_alpha.assign(pol_alpha.data(), pol_alpha.data() + pol_alpha.size());
             spec.pol_mu_induced_mean.assign(pol_mu_induced_mean.data(), pol_mu_induced_mean.data() + pol_mu_induced_mean.size());
             if (!pol_E_mean.is_none()) {
               F64Array em = pol_E_mean.cast<F64Array>();
               if (em.ndim() != 2 || static_cast<std::size_t>(em.shape(0)) != np || em.shape(1) != 3) {
                 throw std::invalid_argument("pol_E_mean must have shape (N_pol, 3)");
               }
               spec.pol_E_mean.assign(em.data(), em.data() + em.size());
             } else {
               spec.pol_E_mean.clear();
             }
             if (!r_atoms_A.is_none() && !z_atoms_A.is_none()) {
               F64Array ra = r_atoms_A.cast<F64Array>();
               F64Array za = z_atoms_A.cast<F64Array>();
               if (za.ndim() != 1) throw std::invalid_argument("z_atoms_A must be 1D");
               if (ra.size() != 3 * za.size()) throw std::invalid_argument("r_atoms_A must have shape (N_A_atoms, 3)");
               spec.pol_r_atoms_A.assign(ra.data(), ra.data() + ra.size());
               spec.pol_z_atoms_A.assign(za.data(), za.data() + za.size());
             }
             spec.pol_thole_a = pol_thole_a;
             spec.pol_cp_factor = pol_cp_factor;
             spec.pol_self_energy = pol_self_energy;
             spec.validate();
           },
           py::arg("pol_coords"),
           py::arg("pol_alpha"),
           py::arg("pol_mu_induced_mean"),
           py::arg("pol_E_mean") = py::none(),
           py::arg("pol_thole_a") = 2.10,
           py::arg("pol_cp_factor") = 0.0,
           py::arg("pol_self_energy") = 0.0,
           py::arg("r_atoms_A") = py::none(),
           py::arg("z_atoms_A") = py::none())
      .def("clear_polarizable", [](ham::FDEPotentialSpec& spec) {
             spec.pol_coords.clear();
             spec.pol_alpha.clear();
             spec.pol_mu_induced_mean.clear();
             spec.pol_E_mean.clear();
             spec.pol_r_atoms_A.clear();
             spec.pol_z_atoms_A.clear();
             spec.pol_cp_factor = 0.0;
             spec.pol_self_energy = 0.0;
           })
      .def_readwrite("const_energy", &ham::FDEPotentialSpec::const_energy)
      .def_readwrite("n_alpha", &ham::FDEPotentialSpec::n_alpha)
      .def_readwrite("smooth_enabled", &ham::FDEPotentialSpec::smooth_enabled)
      .def_readwrite("taper_margin_bohr", &ham::FDEPotentialSpec::taper_margin_bohr)
      .def_readwrite("omega_split", &ham::FDEPotentialSpec::omega_split)
      .def_readwrite("grid_shape", &ham::FDEPotentialSpec::grid_shape)
      .def_readwrite("box_origin", &ham::FDEPotentialSpec::box_origin)
      .def_readwrite("spacings", &ham::FDEPotentialSpec::spacings)
      .def_readwrite("macro_grid_shape", &ham::FDEPotentialSpec::macro_grid_shape)
      .def_readwrite("macro_origin", &ham::FDEPotentialSpec::macro_origin)
      .def_readwrite("macro_spacings", &ham::FDEPotentialSpec::macro_spacings)
      .def_readwrite("pol_thole_a", &ham::FDEPotentialSpec::pol_thole_a)
      .def_readwrite("pol_cp_factor", &ham::FDEPotentialSpec::pol_cp_factor)
      .def_readwrite("pol_self_energy", &ham::FDEPotentialSpec::pol_self_energy)
      .def_property_readonly("n_atoms_B", &ham::FDEPotentialSpec::num_atoms_B)
      .def_property_readonly("n_near_atoms_B", &ham::FDEPotentialSpec::num_near_atoms_B)
      .def_property_readonly("n_pol_sites", &ham::FDEPotentialSpec::num_pol_sites)
      .def_property(
          "v_emb_3d",
          [](const ham::FDEPotentialSpec& s) {
            F64Array out({static_cast<py::ssize_t>(s.grid_shape[0]),
                          static_cast<py::ssize_t>(s.grid_shape[1]),
                          static_cast<py::ssize_t>(s.grid_shape[2])});
            if (!s.v_emb_3d.empty()) {
              std::copy(s.v_emb_3d.begin(), s.v_emb_3d.end(), out.mutable_data());
            }
            return out;
          },
          [](ham::FDEPotentialSpec& s, F64Array v) {
            if (v.ndim() != 3) throw std::invalid_argument("v_emb_3d must be 3D");
            s.grid_shape = {static_cast<int>(v.shape(0)), static_cast<int>(v.shape(1)), static_cast<int>(v.shape(2))};
            s.v_emb_3d.assign(v.data(), v.data() + v.size());
          })
      .def_property(
          "v_emb_beta_3d",
          [](const ham::FDEPotentialSpec& s) -> py::object {
            if (s.v_emb_beta_3d.empty()) return py::none();
            F64Array out({static_cast<py::ssize_t>(s.grid_shape[0]),
                          static_cast<py::ssize_t>(s.grid_shape[1]),
                          static_cast<py::ssize_t>(s.grid_shape[2])});
            std::copy(s.v_emb_beta_3d.begin(), s.v_emb_beta_3d.end(), out.mutable_data());
            return out;
          },
          [](ham::FDEPotentialSpec& s, py::object v) {
            if (v.is_none()) { s.v_emb_beta_3d.clear(); return; }
            F64Array arr = v.cast<F64Array>();
            if (arr.ndim() != 3) throw std::invalid_argument("v_emb_beta_3d must be 3D");
            s.v_emb_beta_3d.assign(arr.data(), arr.data() + arr.size());
          })
      .def_property(
          "bspline_coeffs_3d",
          [](const ham::FDEPotentialSpec& s) {
            F64Array out({static_cast<py::ssize_t>(s.grid_shape[0]),
                          static_cast<py::ssize_t>(s.grid_shape[1]),
                          static_cast<py::ssize_t>(s.grid_shape[2])});
            if (!s.bspline_coeffs_3d.empty()) {
              std::copy(s.bspline_coeffs_3d.begin(), s.bspline_coeffs_3d.end(), out.mutable_data());
            }
            return out;
          },
          [](ham::FDEPotentialSpec& s, F64Array v) {
            if (v.ndim() != 3) throw std::invalid_argument("bspline_coeffs_3d must be 3D");
            s.grid_shape = {static_cast<int>(v.shape(0)), static_cast<int>(v.shape(1)), static_cast<int>(v.shape(2))};
            s.bspline_coeffs_3d.assign(v.data(), v.data() + v.size());
          })
      .def_property(
          "bspline_coeffs_beta_3d",
          [](const ham::FDEPotentialSpec& s) -> py::object {
            if (s.bspline_coeffs_beta_3d.empty()) return py::none();
            F64Array out({static_cast<py::ssize_t>(s.grid_shape[0]),
                          static_cast<py::ssize_t>(s.grid_shape[1]),
                          static_cast<py::ssize_t>(s.grid_shape[2])});
            std::copy(s.bspline_coeffs_beta_3d.begin(), s.bspline_coeffs_beta_3d.end(), out.mutable_data());
            return out;
          },
          [](ham::FDEPotentialSpec& s, py::object v) {
            if (v.is_none()) { s.bspline_coeffs_beta_3d.clear(); return; }
            F64Array arr = v.cast<F64Array>();
            if (arr.ndim() != 3) throw std::invalid_argument("bspline_coeffs_beta_3d must be 3D");
            s.bspline_coeffs_beta_3d.assign(arr.data(), arr.data() + arr.size());
          })
      .def_property(
          "macro_v_3d",
          [](const ham::FDEPotentialSpec& s) -> py::object {
            if (s.macro_v_3d.empty()) return py::none();
            F64Array out({static_cast<py::ssize_t>(s.macro_grid_shape[0]),
                          static_cast<py::ssize_t>(s.macro_grid_shape[1]),
                          static_cast<py::ssize_t>(s.macro_grid_shape[2])});
            std::copy(s.macro_v_3d.begin(), s.macro_v_3d.end(), out.mutable_data());
            return out;
          },
          [](ham::FDEPotentialSpec& s, py::object v) {
            if (v.is_none()) { s.macro_grid_shape = {0, 0, 0}; s.macro_v_3d.clear(); return; }
            F64Array arr = v.cast<F64Array>();
            if (arr.ndim() != 3) throw std::invalid_argument("macro_v_3d must be 3D");
            s.macro_grid_shape = {static_cast<int>(arr.shape(0)), static_cast<int>(arr.shape(1)), static_cast<int>(arr.shape(2))};
            s.macro_v_3d.assign(arr.data(), arr.data() + arr.size());
          })
      .def_property(
          "r_atoms_B",
          [](const ham::FDEPotentialSpec& s) {
            const py::ssize_t nb = static_cast<py::ssize_t>(s.q_eff_B.size());
            F64Array out({nb, static_cast<py::ssize_t>(3)});
            if (!s.r_atoms_B.empty()) {
              std::copy(s.r_atoms_B.begin(), s.r_atoms_B.end(), out.mutable_data());
            }
            return out;
          },
          [](ham::FDEPotentialSpec& s, F64Array r) {
            if (r.size() == 0) {
              s.r_atoms_B.clear();
              return;
            }
            if (r.ndim() != 2 || r.shape(1) != 3) throw std::invalid_argument("r_atoms_B must have shape (N_B, 3)");
            s.r_atoms_B.assign(r.data(), r.data() + r.size());
          })
      .def_property(
          "q_eff_B",
          [](const ham::FDEPotentialSpec& s) { return vec_to_np(s.q_eff_B); },
          [](ham::FDEPotentialSpec& s, F64Array q) {
            if (q.ndim() != 1) throw std::invalid_argument("q_eff_B must be 1D");
            s.q_eff_B.assign(q.data(), q.data() + q.size());
          })
      .def_property(
          "near_r_B",
          [](const ham::FDEPotentialSpec& s) {
            const py::ssize_t nb = static_cast<py::ssize_t>(s.near_Z_B.size());
            F64Array out({nb, static_cast<py::ssize_t>(3)});
            if (!s.near_r_B.empty()) std::copy(s.near_r_B.begin(), s.near_r_B.end(), out.mutable_data());
            return out;
          },
          [](ham::FDEPotentialSpec& s, F64Array r) {
            if (r.size() == 0) { s.near_r_B.clear(); return; }
            if (r.ndim() != 2 || r.shape(1) != 3) throw std::invalid_argument("near_r_B must have shape (N_near, 3)");
            s.near_r_B.assign(r.data(), r.data() + r.size());
          })
      .def_property(
          "near_Z_B",
          [](const ham::FDEPotentialSpec& s) { return vec_to_np(s.near_Z_B); },
          [](ham::FDEPotentialSpec& s, F64Array z) {
            if (z.ndim() != 1) throw std::invalid_argument("near_Z_B must be 1D");
            s.near_Z_B.assign(z.data(), z.data() + z.size());
          })
      .def_property(
          "near_q_cons",
          [](const ham::FDEPotentialSpec& s) { return vec_to_np(s.near_q_cons); },
          [](ham::FDEPotentialSpec& s, F64Array q) {
            if (q.ndim() != 1) throw std::invalid_argument("near_q_cons must be 1D");
            s.near_q_cons.assign(q.data(), q.data() + q.size());
          })
      .def_property(
          "near_mu_cons",
          [](const ham::FDEPotentialSpec& s) -> py::object {
            if (s.near_mu_cons.empty()) return py::none();
            const py::ssize_t nb = static_cast<py::ssize_t>(s.near_mu_cons.size() / 3);
            F64Array out({nb, static_cast<py::ssize_t>(3)});
            std::copy(s.near_mu_cons.begin(), s.near_mu_cons.end(), out.mutable_data());
            return out;
          },
          [](ham::FDEPotentialSpec& s, py::object mu) {
            if (mu.is_none()) { s.near_mu_cons.clear(); return; }
            F64Array arr = mu.cast<F64Array>();
            if (arr.size() == 0) { s.near_mu_cons.clear(); return; }
            if (arr.ndim() != 2 || arr.shape(1) != 3) throw std::invalid_argument("near_mu_cons must have shape (N_near, 3)");
            s.near_mu_cons.assign(arr.data(), arr.data() + arr.size());
          })
      .def_property(
          "pol_coords",
          [](const ham::FDEPotentialSpec& s) {
            const py::ssize_t np = static_cast<py::ssize_t>(s.pol_alpha.size());
            F64Array out({np, static_cast<py::ssize_t>(3)});
            if (!s.pol_coords.empty()) std::copy(s.pol_coords.begin(), s.pol_coords.end(), out.mutable_data());
            return out;
          },
          [](ham::FDEPotentialSpec& s, F64Array c) {
            if (c.size() == 0) { s.pol_coords.clear(); return; }
            if (c.ndim() != 2 || c.shape(1) != 3) throw std::invalid_argument("pol_coords must have shape (N_pol, 3)");
            s.pol_coords.assign(c.data(), c.data() + c.size());
          })
      .def_property(
          "pol_alpha",
          [](const ham::FDEPotentialSpec& s) { return vec_to_np(s.pol_alpha); },
          [](ham::FDEPotentialSpec& s, F64Array a) {
            if (a.ndim() != 1) throw std::invalid_argument("pol_alpha must be 1D");
            s.pol_alpha.assign(a.data(), a.data() + a.size());
          })
      .def_property(
          "pol_mu_induced_mean",
          [](const ham::FDEPotentialSpec& s) {
            const py::ssize_t np = static_cast<py::ssize_t>(s.pol_mu_induced_mean.size() / 3);
            F64Array out({np, static_cast<py::ssize_t>(3)});
            if (!s.pol_mu_induced_mean.empty()) std::copy(s.pol_mu_induced_mean.begin(), s.pol_mu_induced_mean.end(), out.mutable_data());
            return out;
          },
          [](ham::FDEPotentialSpec& s, F64Array m) {
            if (m.size() == 0) { s.pol_mu_induced_mean.clear(); return; }
            if (m.ndim() != 2 || m.shape(1) != 3) throw std::invalid_argument("pol_mu_induced_mean must have shape (N_pol, 3)");
            s.pol_mu_induced_mean.assign(m.data(), m.data() + m.size());
          })
      .def_property(
          "pol_E_mean",
          [](const ham::FDEPotentialSpec& s) -> py::object {
            if (s.pol_E_mean.empty()) return py::none();
            const py::ssize_t np = static_cast<py::ssize_t>(s.pol_E_mean.size() / 3);
            F64Array out({np, static_cast<py::ssize_t>(3)});
            std::copy(s.pol_E_mean.begin(), s.pol_E_mean.end(), out.mutable_data());
            return out;
          },
          [](ham::FDEPotentialSpec& s, py::object e) {
            if (e.is_none()) { s.pol_E_mean.clear(); return; }
            F64Array arr = e.cast<F64Array>();
            if (arr.size() == 0) { s.pol_E_mean.clear(); return; }
            if (arr.ndim() != 2 || arr.shape(1) != 3) throw std::invalid_argument("pol_E_mean must have shape (N_pol, 3)");
            s.pol_E_mean.assign(arr.data(), arr.data() + arr.size());
          })
      .def("enabled", &ham::FDEPotentialSpec::enabled)
      .def("has_spin_potential", &ham::FDEPotentialSpec::has_spin_potential)
      .def("has_polarizable", &ham::FDEPotentialSpec::has_polarizable)
      .def("has_macro_grid", &ham::FDEPotentialSpec::has_macro_grid)
      .def("validate", &ham::FDEPotentialSpec::validate);

  m.def("eval_v_emb_cpu",
        [](F64Array positions, const ham::FDEPotentialSpec& fde_spec,
           bool include_const_energy, py::object batch_override, int n_alpha) -> py::object {
          bool is_batch = false;
          std::size_t B = 1;
          std::size_t ne = 0;

          if (positions.ndim() == 1) {
            if (positions.size() % 3 != 0) {
              throw std::invalid_argument("eval_v_emb_cpu: 1D positions length must be divisible by 3");
            }
            is_batch = !batch_override.is_none() && batch_override.cast<bool>();
            ne = static_cast<std::size_t>(positions.size()) / 3;
            B = 1;
          } else if (positions.ndim() == 3) {
            if (positions.shape(2) != 3) {
              throw std::invalid_argument("eval_v_emb_cpu: 3D positions must have shape (B, N_A, 3)");
            }
            is_batch = true;
            B = static_cast<std::size_t>(positions.shape(0));
            ne = static_cast<std::size_t>(positions.shape(1));
          } else if (positions.ndim() == 2) {
            if (positions.shape(1) % 3 != 0) {
              throw std::invalid_argument("eval_v_emb_cpu: 2D positions shape[1] must be divisible by 3");
            }
            if (!batch_override.is_none()) {
              is_batch = batch_override.cast<bool>();
            } else {
              // (N_A, 3) defaults to single walker (matching eval_v_emb_jax); (B, 3*N_A) with N_A != 1 is batch
              is_batch = (positions.shape(1) != 3);
            }
            if (is_batch) {
              B = static_cast<std::size_t>(positions.shape(0));
              ne = static_cast<std::size_t>(positions.shape(1)) / 3;
            } else {
              if (positions.shape(1) != 3) {
                throw std::invalid_argument("eval_v_emb_cpu: single-walker 2D positions must have shape (N_A, 3)");
              }
              B = 1;
              ne = static_cast<std::size_t>(positions.shape(0));
            }
          } else {
            throw std::invalid_argument(
                "eval_v_emb_cpu: positions must have shape (3*N_A,), (N_A, 3), (B, 3*N_A), or (B, N_A, 3)");
          }

          ham::FDEEvaluator eval(fde_spec);
          if (!is_batch) {
            double val = 0.0;
            {
              py::gil_scoped_release nogil;
              const core::ConstMatrixView R(positions.data(), ne, 3);
              val = include_const_energy ? eval.eval_total(R, n_alpha)
                                         : eval.eval_electrons_only(R, n_alpha);
            }
            return py::float_(val);
          }

          F64Array out(static_cast<py::ssize_t>(B));
          if (B > 0) {
            py::gil_scoped_release nogil;
            eval.eval_batch(core::ConstMatrixView(positions.data(), B, 3 * ne),
                            out.mutable_data(), include_const_energy, 0, n_alpha);
          }
          return out;
        },
        py::arg("positions"),
        py::arg("fde_spec"),
        py::arg("include_const_energy") = false,
        py::arg("batch") = py::none(),
        py::arg("n_alpha") = -1,
        "Evaluate FDE embedding potential sum_i v_emb(r_i) on CPU (scalar for (N_A, 3)/(3*N_A,), (B,) array for batch)");

  // --------------------------------------------------------------------------- Excited-State Reference & Symmetry
  py::class_<vmc::BasisShellSpec>(m, "BasisShellSpec")
      .def_static("from_raw_contractions",
                  [](int atom_idx, int l, std::vector<double> exponents, F64Array raw_coeffs) {
                    const std::size_t np = exponents.size();
                    if (np == 0 || static_cast<std::size_t>(raw_coeffs.size()) % np != 0) {
                      throw std::invalid_argument("raw_coeffs size must be a multiple of len(exponents)");
                    }
                    const std::size_t nc = static_cast<std::size_t>(raw_coeffs.size()) / np;
                    return vmc::BasisShellSpec::from_raw_contractions(
                        atom_idx, l, std::move(exponents), core::ConstMatrixView(raw_coeffs.data(), np, nc));
                  },
                  py::arg("atom_idx"), py::arg("angular_momentum"), py::arg("exponents"), py::arg("raw_coeffs"))
      .def_static("single_primitive", &vmc::BasisShellSpec::single_primitive,
                  py::arg("atom_idx"), py::arg("angular_momentum"), py::arg("exponent"));

  py::class_<vmc::AOBasisParams>(m, "AOBasisParams")
      .def_readonly("nao", &vmc::AOBasisParams::nao)
      .def_readonly("n_ao_cart", &vmc::AOBasisParams::n_ao_cart)
      .def_readonly("l_max", &vmc::AOBasisParams::l_max)
      .def_readonly("is_cart", &vmc::AOBasisParams::is_cart);

  m.def("build_ao_params", &vmc::build_ao_params,
        py::arg("system"), py::arg("shells"), py::arg("is_cart") = false);

  py::class_<vmc::CanonicalDeterminants>(m, "CanonicalDeterminants")
      .def_readonly("ci_coeffs", &vmc::CanonicalDeterminants::ci_coeffs);

  m.def("canonicalize_determinants", &vmc::canonicalize_determinants,
        py::arg("ci_coeffs"), py::arg("occ_alpha"), py::arg("occ_beta"),
        py::arg("n_alpha"), py::arg("n_beta"),
        py::arg("prune_tol") = 1.0e-12, py::arg("normalize_ci") = true);

  m.def("determinants_from_ci_matrix",
        [](F64Array ci_mat, int n_cas, int n_elec_cas_a, int n_elec_cas_b, int n_core,
           double prune_tol, bool normalize_ci) {
          if (ci_mat.ndim() != 2) throw std::invalid_argument("ci_mat must be 2D");
          return vmc::determinants_from_ci_matrix(
              core::ConstMatrixView(ci_mat.data(), static_cast<std::size_t>(ci_mat.shape(0)),
                                    static_cast<std::size_t>(ci_mat.shape(1))),
              n_cas, n_elec_cas_a, n_elec_cas_b, n_core, prune_tol, normalize_ci);
        },
        py::arg("ci_mat"), py::arg("n_cas"), py::arg("n_elec_cas_a"), py::arg("n_elec_cas_b"),
        py::arg("n_core") = 0, py::arg("prune_tol") = 1.0e-12, py::arg("normalize_ci") = true);

  py::class_<vmc::RefWavefunctionParams>(m, "RefWavefunctionParams")
      .def_readonly("n_det", &vmc::RefWavefunctionParams::n_det)
      .def_readonly("n_alpha", &vmc::RefWavefunctionParams::n_alpha)
      .def_readonly("n_beta", &vmc::RefWavefunctionParams::n_beta);

  m.def("build_ref_params",
        [](const vmc::AOBasisParams& ao, F64Array mo_a, py::object mo_b,
           const vmc::CanonicalDeterminants& dets) {
          if (mo_a.ndim() != 2) throw std::invalid_argument("mo_coeff_alpha must be 2D [nao, nmo]");
          const core::ConstMatrixView ma(
              mo_a.data(), static_cast<std::size_t>(mo_a.shape(0)), static_cast<std::size_t>(mo_a.shape(1)));
          if (mo_b.is_none()) {
            return vmc::build_ref_params(ao, ma, ma, dets);
          }
          F64Array mb_arr = mo_b.cast<F64Array>();
          if (mb_arr.ndim() != 2) throw std::invalid_argument("mo_coeff_beta must be 2D [nao, nmo]");
          const core::ConstMatrixView mb(
              mb_arr.data(), static_cast<std::size_t>(mb_arr.shape(0)), static_cast<std::size_t>(mb_arr.shape(1)));
          return vmc::build_ref_params(ao, ma, mb, dets);
        },
        py::arg("ao_params"), py::arg("mo_coeff_alpha"), py::arg("mo_coeff_beta") = py::none(),
        py::arg("dets") = vmc::CanonicalDeterminants{});

  py::class_<vmc::BasisAnchorWavefunction, Wavefunction, std::shared_ptr<vmc::BasisAnchorWavefunction>>(
      m, "BasisAnchorWavefunction")
      .def(py::init<SystemSpec, vmc::RefWavefunctionParams>(), py::arg("system"), py::arg("ref_params"))
      .def_property_readonly("n_det", [](const vmc::BasisAnchorWavefunction& w) {
        return w.ref_params().n_det;
      });

  py::class_<vmc::PointGroupOpSpec>(m, "PointGroupOpSpec")
      .def_readwrite("target", &vmc::PointGroupOpSpec::target)
      .def_readwrite("name", &vmc::PointGroupOpSpec::name)
      .def_readwrite("weight", &vmc::PointGroupOpSpec::weight)
      .def_readwrite("var_weight", &vmc::PointGroupOpSpec::var_weight)
      .def_static("mirror", &vmc::PointGroupOpSpec::mirror,
                  py::arg("axis"), py::arg("target"), py::arg("name") = "",
                  py::arg("weight") = 1.0, py::arg("var_weight") = 1.0)
      .def_static("mirror_vec", &vmc::PointGroupOpSpec::mirror_vec,
                  py::arg("axis_vec"), py::arg("target"), py::arg("name") = "",
                  py::arg("weight") = 1.0, py::arg("var_weight") = 1.0)
      .def_static("inversion", &vmc::PointGroupOpSpec::inversion,
                  py::arg("target"), py::arg("name") = "inversion",
                  py::arg("weight") = 1.0, py::arg("var_weight") = 1.0)
      .def_static("rotation", &vmc::PointGroupOpSpec::rotation,
                  py::arg("axis"), py::arg("angle_rad"), py::arg("target"), py::arg("name") = "",
                  py::arg("weight") = 1.0, py::arg("var_weight") = 1.0)
      .def_static("rotation_vec", &vmc::PointGroupOpSpec::rotation_vec,
                  py::arg("axis_vec"), py::arg("angle_rad"), py::arg("target"), py::arg("name") = "",
                  py::arg("weight") = 1.0, py::arg("var_weight") = 1.0)
      .def_static("improper_rotation_vec", &vmc::PointGroupOpSpec::improper_rotation_vec,
                  py::arg("axis_vec"), py::arg("angle_rad"), py::arg("target"), py::arg("name") = "",
                  py::arg("weight") = 1.0, py::arg("var_weight") = 1.0);

  py::class_<vmc::PointGroupSymmetryConfig>(m, "PointGroupSymmetryConfig")
      .def(py::init<>())
      .def_readwrite("ops", &vmc::PointGroupSymmetryConfig::ops)
      .def_readwrite("origin", &vmc::PointGroupSymmetryConfig::origin)
      .def_readwrite("omega_symm", &vmc::PointGroupSymmetryConfig::omega_symm)
      .def_readwrite("omega_symm_var", &vmc::PointGroupSymmetryConfig::omega_symm_var)
      .def_readwrite("equalize_residuals", &vmc::PointGroupSymmetryConfig::equalize_residuals)
      .def_readwrite("clip_log_ratio", &vmc::PointGroupSymmetryConfig::clip_log_ratio)
      .def_readwrite("clip_symm_ratio", &vmc::PointGroupSymmetryConfig::clip_symm_ratio)
      .def_readwrite("point_group", &vmc::PointGroupSymmetryConfig::point_group)
      .def_readwrite("irrep", &vmc::PointGroupSymmetryConfig::irrep);

  m.def("build_c2v_symmetry", &vmc::build_c2v_symmetry,
        py::arg("system"), py::arg("irrep"), py::arg("omega_symm") = 1.0,
        py::arg("omega_symm_var") = 1.0, py::arg("equalize_residuals") = false, py::arg("tol") = 1.0e-5);
  m.def("build_d2h_symmetry", &vmc::build_d2h_symmetry,
        py::arg("system"), py::arg("irrep"), py::arg("omega_symm") = 1.0,
        py::arg("omega_symm_var") = 1.0, py::arg("equalize_residuals") = false, py::arg("tol") = 1.0e-5);
  m.def("build_c3v_symmetry", &vmc::build_c3v_symmetry,
        py::arg("system"), py::arg("irrep"), py::arg("omega_symm") = 1.0,
        py::arg("omega_symm_var") = 1.0, py::arg("equalize_residuals") = false, py::arg("tol") = 1.0e-5);
  m.def("build_cs_symmetry", &vmc::build_cs_symmetry,
        py::arg("system"), py::arg("irrep"), py::arg("omega_symm") = 1.0,
        py::arg("omega_symm_var") = 1.0, py::arg("equalize_residuals") = false, py::arg("tol") = 1.0e-5);
  m.def("verify_nuclear_invariance", &vmc::verify_nuclear_invariance,
        py::arg("system"), py::arg("symmetry_config"), py::arg("tol") = 1.0e-5);

  py::class_<ham::SpinorGhfSpec>(m, "SpinorGhfSpec")
      .def(py::init([](const SystemSpec& sys, const ham::AOBasis& basis, F64Array mo_re, F64Array mo_im) {
             if (mo_re.ndim() != 2 || mo_im.ndim() != 2) {
               throw std::invalid_argument("mo_coeff_re and mo_coeff_im must be 2D [2*nao, n_el]");
             }
             ham::SpinorGhfSpec g;
             g.system = sys;
             g.basis = basis;
             g.mo_coeff_re.resize({static_cast<std::size_t>(mo_re.shape(0)),
                                   static_cast<std::size_t>(mo_re.shape(1))}, false);
             g.mo_coeff_im.resize({static_cast<std::size_t>(mo_im.shape(0)),
                                   static_cast<std::size_t>(mo_im.shape(1))}, false);
             std::copy(mo_re.data(), mo_re.data() + mo_re.size(), g.mo_coeff_re.data());
             std::copy(mo_im.data(), mo_im.data() + mo_im.size(), g.mo_coeff_im.data());
             return g;
           }),
           py::arg("system"), py::arg("basis"), py::arg("mo_coeff_re"), py::arg("mo_coeff_im"))
      .def_property_readonly("valid", &ham::SpinorGhfSpec::valid);

  // --------------------------------------------------------------------------- Relativistic Primitives & Spinor
  m.def("dirac_one_electron_energy", &ham::exact_dirac_1e_energy,
        py::arg("z"), py::arg("n") = 1, py::arg("kappa_dirac") = -1, py::arg("speed_of_light") = ham::kSpeedOfLight);
  m.def("zora_one_electron_energy", &ham::exact_zora_1e_energy,
        py::arg("z"), py::arg("n") = 1, py::arg("kappa_dirac") = -1, py::arg("speed_of_light") = ham::kSpeedOfLight);
  m.def("nuclear_singularity_exponent", &ham::nuclear_singularity_exponent,
        py::arg("z"), py::arg("speed_of_light") = ham::kSpeedOfLight, py::arg("ell") = 0);
  m.def("scaled_zora_energy_linearized", [](F64Array e_series, F64Array d_series) {
          if (e_series.size() != d_series.size()) {
            throw std::invalid_argument("energy_series and d_series must have the same length");
          }
          const auto s = ham::scaled_zora_energy_linearized(
              e_series.data(), d_series.data(), static_cast<std::size_t>(e_series.size()));
          py::dict d;
          d["scaled_energy"] = s.scaled_energy;
          d["std_error"] = s.scaled_standard_error;
          d["mean_energy"] = s.mean_energy;
          d["mean_d"] = s.mean_d;
          return d;
        }, py::arg("energy_series"), py::arg("d_series"));

  py::class_<ham::ZoraEvaluator>(m, "ZoraEvaluator")
      .def(py::init([](const SystemSpec& sys, const std::string& potential, double speed_of_light,
                       bool spin_orbit, const std::string& so_screening) {
             ham::ZoraOptions zo;
             zo.potential = ham::parse_zora_potential(potential);
             zo.speed_of_light = speed_of_light;
             zo.spin_orbit = spin_orbit;
             zo.so_screening = ham::parse_so_screening(so_screening);
             return ham::ZoraEvaluator(sys, zo);
           }),
           py::arg("system"), py::arg("potential") = "nuclear",
           py::arg("speed_of_light") = ham::kSpeedOfLight, py::arg("spin_orbit") = false,
           py::arg("so_screening") = "none")
      .def("eval_grid_k_and_so", [](const ham::ZoraEvaluator& z, F64Array pts_n_x_3) {
             const core::ConstMatrixView P = as_matrix(pts_n_x_3, 3);
             const std::size_t N = P.rows();
             F64Array k_out(static_cast<py::ssize_t>(N));
             F64Array w_out({static_cast<py::ssize_t>(N), py::ssize_t(3)});
             double* pk = k_out.mutable_data();
             double* pw = w_out.mutable_data();
             {
               py::gil_scoped_release nogil;
               SystemSpec sys1 = z.system();
               sys1.nspins = {1, 0};
               ham::ZoraEvaluator z1(sys1, z.options());
               core::parallel_for_walkers(N, 0, 0, [&](std::size_t i, core::Arena&, core::PCG64&) {
                 const core::ConstMatrixView ri(P.row_ptr(i), 1, 3);
                 z1.eval_k_and_grad(ri, &pk[i], nullptr);
                 z1.eval_spin_orbit_field(ri, pw + 3 * i);
               });
             }
             return py::make_tuple(k_out, w_out);
           }, py::arg("points"));

  py::class_<ham::SOECPPrimitive>(m, "SOECPPrimitive")
      .def(py::init<>())
      .def(py::init([](int l, bool is_so, int n, double alpha, double coeff) {
             return ham::SOECPPrimitive{l, is_so, n, alpha, coeff};
           }),
           py::arg("l"), py::arg("is_so"), py::arg("n"), py::arg("alpha"), py::arg("coeff"))
      .def_readwrite("l", &ham::SOECPPrimitive::l)
      .def_readwrite("is_so", &ham::SOECPPrimitive::is_so)
      .def_readwrite("n", &ham::SOECPPrimitive::n)
      .def_readwrite("alpha", &ham::SOECPPrimitive::alpha)
      .def_readwrite("coeff", &ham::SOECPPrimitive::coeff);

  py::class_<ham::SOECPAtomSpec>(m, "SOECPAtomSpec")
      .def(py::init<>())
      .def_static("parse", &ham::parse_so_ecp_spec, py::arg("text"), py::arg("target_symbol") = "")
      .def_readwrite("symbol", &ham::SOECPAtomSpec::symbol)
      .def_readwrite("core_electrons", &ham::SOECPAtomSpec::core_electrons)
      .def_readwrite("l_max", &ham::SOECPAtomSpec::l_max)
      .def_readwrite("terms", &ham::SOECPAtomSpec::terms);

  py::class_<net::SpinorWavefunction, Wavefunction, std::shared_ptr<net::SpinorWavefunction>>(
      m, "SpinorWavefunction")
      .def(py::init([](const SystemSpec& sys, const std::string& backbone, int determinants,
                       const std::string& spin_representation, int spin_in_backbone,
                       bool so_adapted_orbitals, bool thomson_cusp, bool nuclear_singularity,
                       double singularity_radius, double speed_of_light, const std::string& jastrow,
                       int parity, py::object target_mj, int mj_projection_order,
                       const std::string& j0_projection, int num_layers, int num_heads,
                       int heads_dim, std::vector<int> mlp_hidden_dims, bool zora_features,
                       std::uint64_t seed) {
             net::SpinorConfig c;
             c.backbone = backbone;
             c.determinants = static_cast<std::size_t>(determinants);
             c.spin_representation = spin_representation;
             c.spin_in_backbone = spin_in_backbone;
             c.so_adapted_orbitals = so_adapted_orbitals;
             c.thomson_cusp = thomson_cusp;
             c.nuclear_singularity = nuclear_singularity;
             c.singularity_radius = singularity_radius;
             c.speed_of_light = speed_of_light;
             c.jastrow = parse_jastrow(jastrow);
             c.parity = parity;
             if (!target_mj.is_none()) {
               c.has_target_mj = true;
               c.target_mj = target_mj.cast<double>();
             }
             c.mj_projection_order = mj_projection_order;
             c.j0_projection = j0_projection;
             c.symmetry_center = (sys.atoms.size() == 1) ? sys.atoms[0].coords
                                                         : std::array<double, 3>{0.0, 0.0, 0.0};
             c.num_layers = static_cast<std::size_t>(num_layers);
             c.num_heads = static_cast<std::size_t>(num_heads);
             c.heads_dim = static_cast<std::size_t>(heads_dim);
             c.mlp_hidden_dims.assign(mlp_hidden_dims.begin(), mlp_hidden_dims.end());
             c.zora_features = zora_features;
             return std::make_shared<net::SpinorWavefunction>(sys, c, seed);
           }),
           py::arg("system"), py::arg("backbone") = "psiformer", py::arg("determinants") = 16,
           py::arg("spin_representation") = "discrete", py::arg("spin_in_backbone") = -1,
           py::arg("so_adapted_orbitals") = true, py::arg("thomson_cusp") = true,
           py::arg("nuclear_singularity") = true, py::arg("singularity_radius") = 0.0,
           py::arg("speed_of_light") = ham::kSpeedOfLight, py::arg("jastrow") = "simple_ee",
           py::arg("parity") = 0, py::arg("target_mj") = py::none(),
           py::arg("mj_projection_order") = 4, py::arg("j0_projection") = "",
           py::arg("num_layers") = 4, py::arg("num_heads") = 4, py::arg("heads_dim") = 64,
           py::arg("mlp_hidden_dims") = std::vector<int>{256}, py::arg("zora_features") = false,
           py::arg("seed") = 42)
      .def("log_psi_with_spins", [](const net::SpinorWavefunction& wf, F64Array pos, F64Array spins) {
             const std::size_t D = wf.system().coord_dim();
             const std::size_t ne = wf.system().num_electrons();
             const core::ConstMatrixView X = as_matrix(pos, D);
             const core::ConstMatrixView S = as_matrix(spins, ne);
             const std::size_t B = X.rows();
             if (S.rows() != B) throw std::invalid_argument("spins batch size mismatch");
             F64Array ph(static_cast<py::ssize_t>(B)), la(static_cast<py::ssize_t>(B));
             double* pph = ph.mutable_data();
             double* pla = la.mutable_data();
             {
               py::gil_scoped_release nogil;
               core::parallel_for_walkers(B, 0, 0, [&](std::size_t w, core::Arena& arena, core::PCG64&) {
                 const auto p = wf.eval_log_psi_with_spins(
                     core::ConstMatrixView(X.row_ptr(w), ne, 3), S.row_ptr(w), arena);
                 pph[w] = p.sign_or_phase;
                 pla[w] = p.log_abs;
               });
             }
             return py::make_tuple(ph, la);
           }, py::arg("positions"), py::arg("spins"))
      .def("bp_so_2e_observable", [](const net::SpinorWavefunction& wf, F64Array pos, F64Array spins,
                                     double switch_width, double speed_of_light, bool marginalize_spins) {
             const std::size_t D = wf.system().coord_dim();
             const std::size_t ne = wf.system().num_electrons();
             const core::ConstMatrixView X = as_matrix(pos, D);
             const core::ConstMatrixView S = as_matrix(spins, ne);
             const std::size_t B = X.rows();
             if (S.rows() != B) throw std::invalid_argument("spins batch size mismatch");
             F64Array obs({static_cast<py::ssize_t>(B), py::ssize_t(3)});
             double* po = obs.mutable_data();
             {
               py::gil_scoped_release nogil;
               core::parallel_for_walkers(B, 0, 0, [&](std::size_t w, core::Arena& arena, core::PCG64&) {
                 const auto r = ham::eval_bp_so_2e_observable(
                     wf, core::ConstMatrixView(X.row_ptr(w), ne, 3), S.row_ptr(w),
                     switch_width, speed_of_light, marginalize_spins, arena);
                 po[3 * w + 0] = r.sso;
                 po[3 * w + 1] = r.soo;
                 po[3 * w + 2] = r.total;
               });
             }
             return obs;
           }, py::arg("positions"), py::arg("spins"), py::arg("switch_width") = 0.0,
           py::arg("speed_of_light") = ham::kSpeedOfLight, py::arg("marginalize_spins") = false);

  // --------------------------------------------------------------------------- Hamiltonian
  m.def("builtin_gen_ecp_elements", &ham::builtin_gen_ecp_elements,
        "List all built-in Gen-PH / GenECP registry element symbols.");
  m.def("is_builtin_gen_ecp_element", &ham::is_builtin_gen_ecp_element, py::arg("symbol"));
  m.def("is_builtin_gen_ecp_preset", &ham::is_builtin_gen_ecp_preset, py::arg("preset"));

  py::class_<ham::LocalEnergyEvaluator, std::shared_ptr<ham::LocalEnergyEvaluator>>(m, "LocalEnergyEvaluator")
      .def(py::init([](const SystemSpec& sys, const std::string& pp_type, const std::string& quad_rule,
                        const std::vector<std::string>& pp_symbols,
                        std::optional<ham::FDEPotentialSpec> fde,
                        const std::string& relativistic, const std::string& zora_potential,
                        double speed_of_light, bool spin_orbit, const std::string& so_screening,
                        int marginal_spin_max_electrons, int so_ecp_quad_points,
                        std::unordered_map<std::string, ham::SOECPAtomSpec> custom_so_ecp,
                        std::optional<std::unordered_map<std::string, ham::ECPAtomSpec>> custom_ecps,
                        std::optional<std::unordered_map<std::string, std::string>> pp_per_element) {
             ham::HamiltonianOptions o;
             o.pp_type = pp_type;
             o.pp_symbols = pp_symbols;
             if (!quad_rule.empty()) o.pp_options.quad_rule = quad_rule;
             if (fde.has_value()) o.fde = std::move(fde);
             if (custom_ecps.has_value()) o.custom_ecp_specs = std::move(*custom_ecps);
             if (pp_per_element.has_value()) o.pp_per_element = std::move(*pp_per_element);
             if (relativistic == "zora") {
               o.relativistic = spin_orbit ? ham::RelativisticHamiltonianKind::kZoraSo
                                           : ham::RelativisticHamiltonianKind::kZora;
             } else if (relativistic == "zora_so") {
               o.relativistic = ham::RelativisticHamiltonianKind::kZoraSo;
             } else if (relativistic == "so_ecp") {
               o.relativistic = ham::RelativisticHamiltonianKind::kSoEcp;
             }
             o.zora_options.potential = ham::parse_zora_potential(zora_potential);
             o.zora_options.speed_of_light = speed_of_light;
             o.zora_options.spin_orbit = (relativistic == "zora_so") || spin_orbit;
             o.zora_options.so_screening = ham::parse_so_screening(so_screening);
             o.zora_options.marginalize_spins = (marginal_spin_max_electrons > 0);
             o.zora_options.marginal_spin_max_electrons = marginal_spin_max_electrons;
             o.so_ecp_options.quad_points = so_ecp_quad_points;
             o.so_ecp_options.marginalize_spins = (marginal_spin_max_electrons > 0);
             o.so_ecp_options.marginal_spin_max_electrons = marginal_spin_max_electrons;
             o.custom_so_ecp_specs = std::move(custom_so_ecp);
             return std::make_shared<ham::LocalEnergyEvaluator>(sys, o);
           }),
           py::arg("system"), py::arg("pp_type") = "", py::arg("quad_rule") = "",
           py::arg("pp_symbols") = std::vector<std::string>{},
           py::arg("fde") = std::nullopt,
           py::arg("relativistic") = "none", py::arg("zora_potential") = "nuclear",
           py::arg("speed_of_light") = ham::kSpeedOfLight, py::arg("spin_orbit") = false,
           py::arg("so_screening") = "none", py::arg("marginal_spin_max_electrons") = 8,
           py::arg("so_ecp_quad_points") = 26,
           py::arg("custom_so_ecp") = std::unordered_map<std::string, ham::SOECPAtomSpec>{},
           py::arg("custom_ecps") = std::nullopt,
           py::arg("pp_per_element") = std::nullopt)
      .def_property_readonly("effective_system", &ham::LocalEnergyEvaluator::effective_system, py::return_value_policy::copy)
      .def_property_readonly("nuclear_repulsion", &ham::LocalEnergyEvaluator::nuclear_repulsion)
      .def_property_readonly("has_nonlocal_ecp", &ham::LocalEnergyEvaluator::has_nonlocal_ecp)
      .def_property_readonly("has_metric_mass", &ham::LocalEnergyEvaluator::has_metric_mass)
      .def_property_readonly("has_fde", &ham::LocalEnergyEvaluator::has_fde)
      .def("update_fde", [](ham::LocalEnergyEvaluator& h, const ham::FDEPotentialSpec& fde) {
             py::gil_scoped_release nogil;
             h.update_fde(fde);
           }, py::arg("fde_spec"))
      .def("local_energy_spinor", [](const ham::LocalEnergyEvaluator& h, const net::SpinorWavefunction& wf,
                                     F64Array pos, F64Array spins, std::uint64_t seed, std::uint64_t step) {
             const std::size_t D = wf.system().coord_dim();
             const std::size_t ne = wf.system().num_electrons();
             const core::ConstMatrixView X = as_matrix(pos, D);
             const core::ConstMatrixView S = as_matrix(spins, ne);
             const std::size_t B = X.rows();
             if (S.rows() != B) throw std::invalid_argument("spins batch size mismatch");
             F64Array er(static_cast<py::ssize_t>(B)), ei(static_cast<py::ssize_t>(B));
             double* per = er.mutable_data();
             double* pei = ei.mutable_data();
             {
               py::gil_scoped_release nogil;
               core::parallel_for_walkers(B, seed, step, [&](std::size_t w, core::Arena& arena, core::PCG64& rng) {
                 const core::ConstMatrixView R(X.row_ptr(w), ne, 3);
                 double vee = 0.0, vei = 0.0, vii = 0.0;
                 h.eval_local_potentials(R, arena, vee, vei, vii);
                 const double vc = vee + vei + vii;
                 if (h.options().relativistic == ham::RelativisticHamiltonianKind::kZoraSo ||
                     h.options().relativistic == ham::RelativisticHamiltonianKind::kZora) {
                   const auto c = ham::eval_zora_so_walker_energy(
                       wf, h.zora(), R, S.row_ptr(w), vc, arena);
                   per[w] = c.real();
                   pei[w] = c.imag();
                 } else {
                   double* gr = arena.alloc<double>(D);
                   double* gi = arena.alloc<double>(D);
                   const auto jr = wf.eval_jet_with_spins(R, S.row_ptr(w), gr, gi, arena, nullptr);
                   const auto kin = ham::compute_euclidean_kinetic_from_jet(D, jr, gr, gi);
                   const auto vnl = h.so_ecp().eval_nonlocal(wf, R, S.row_ptr(w), rng, arena, false, false, nullptr);
                   per[w] = kin.real() + vc + vnl.real();
                   pei[w] = kin.imag() + vnl.imag();
                 }
               });
             }
             return py::make_tuple(er, ei);
           }, py::arg("wf"), py::arg("positions"), py::arg("spins"), py::arg("seed") = 42, py::arg("step") = 0)
      .def("local_energy", [](const ham::LocalEnergyEvaluator& h, const Wavefunction& wf, F64Array pos,
                              std::uint64_t seed, std::uint64_t step) {
             const core::ConstMatrixView X = as_matrix(pos, walker_width(wf));
             F64Array el(static_cast<py::ssize_t>(X.rows()));
             {
               py::gil_scoped_release nogil;
               h.eval_batch(wf, X, seed, step, el.mutable_data());
             }
             return el;
           }, py::arg("wf"), py::arg("positions"), py::arg("seed") = 0, py::arg("step") = 0)
      .def("breakdown", [](const ham::LocalEnergyEvaluator& h, const Wavefunction& wf, F64Array R, std::uint64_t seed) {
             core::Arena arena(1 << 22);
             core::PCG64 rng(seed);
             const auto b = h.eval_walker(wf, as_matrix(R, 3), rng, arena);
             py::dict d;
             d["kinetic"] = b.kinetic_re;
             d["v_ee"] = b.v_ee;
             d["v_ei_or_local"] = b.v_ei_or_local;
             d["v_ii"] = b.v_ii;
             d["v_nonlocal"] = b.v_nonlocal_re;
             d["total"] = b.total_re;
             return d;
           }, py::arg("wf"), py::arg("R"), py::arg("seed") = 0);

  // --------------------------------------------------------------------------- Core-Hole Projector
  py::class_<ham::GaussianMixtureProposalSpec>(m, "GaussianMixtureProposalSpec")
      .def(py::init<>())
      .def(py::init([](std::array<double, 3> center, std::vector<double> weights, std::vector<double> sigmas) {
             ham::GaussianMixtureProposalSpec p;
             p.center = center;
             p.weights = std::move(weights);
             p.sigmas = std::move(sigmas);
             p.validate();
             return p;
           }),
           py::arg("center"), py::arg("weights"), py::arg("sigmas"))
      .def_readwrite("center", &ham::GaussianMixtureProposalSpec::center)
      .def_property(
          "weights",
          [](const ham::GaussianMixtureProposalSpec& p) { return vec_to_np(p.weights); },
          [](ham::GaussianMixtureProposalSpec& p, F64Array w) { p.weights.assign(w.data(), w.data() + w.size()); })
      .def_property(
          "sigmas",
          [](const ham::GaussianMixtureProposalSpec& p) { return vec_to_np(p.sigmas); },
          [](ham::GaussianMixtureProposalSpec& p, F64Array s) { p.sigmas.assign(s.data(), s.data() + s.size()); })
      .def("validate", &ham::GaussianMixtureProposalSpec::validate)
      .def("log_density", [](const ham::GaussianMixtureProposalSpec& p, std::array<double, 3> u) {
        return p.log_density(u.data());
      }, py::arg("u"))
      .def("density_r", &ham::GaussianMixtureProposalSpec::density_r, py::arg("r"))
      .def("radial_cdf", &ham::GaussianMixtureProposalSpec::radial_cdf, py::arg("r"))
      .def("radial_inverse_cdf", &ham::GaussianMixtureProposalSpec::radial_inverse_cdf,
           py::arg("u"), py::arg("iterations") = 48);

  py::class_<ham::CoreOrbitalSpec>(m, "CoreOrbitalSpec")
      .def(py::init<>())
      .def(py::init([](const ham::AOBasis& basis, F64Array coeff, std::size_t atom_index,
                       std::array<double, 3> center, double mean_r, double mean_r2,
                       std::optional<ham::GaussianMixtureProposalSpec> proposal) {
             ham::CoreOrbitalSpec s;
             s.basis = basis;
             s.coeff.assign(coeff.data(), coeff.data() + coeff.size());
             s.atom_index = atom_index;
             s.center = center;
             s.mean_r = mean_r;
             s.mean_r2 = mean_r2;
             if (proposal.has_value()) s.proposal = std::move(*proposal);
             s.validate(false);
             return s;
           }),
           py::arg("basis"), py::arg("coeff"), py::arg("atom_index") = 0,
           py::arg("center") = std::array<double, 3>{0.0, 0.0, 0.0},
           py::arg("mean_r") = 0.0, py::arg("mean_r2") = 0.0,
           py::arg("proposal") = std::nullopt)
      .def_readwrite("basis", &ham::CoreOrbitalSpec::basis)
      .def_property(
          "coeff",
          [](const ham::CoreOrbitalSpec& s) { return vec_to_np(s.coeff); },
          [](ham::CoreOrbitalSpec& s, F64Array c) { s.coeff.assign(c.data(), c.data() + c.size()); })
      .def_readwrite("atom_index", &ham::CoreOrbitalSpec::atom_index)
      .def_readwrite("center", &ham::CoreOrbitalSpec::center)
      .def_readwrite("mean_r", &ham::CoreOrbitalSpec::mean_r)
      .def_readwrite("mean_r2", &ham::CoreOrbitalSpec::mean_r2)
      .def_readwrite("proposal", &ham::CoreOrbitalSpec::proposal)
      .def("enabled", &ham::CoreOrbitalSpec::enabled)
      .def("validate", &ham::CoreOrbitalSpec::validate, py::arg("check_norm") = false)
      .def("eval_chi", [](const ham::CoreOrbitalSpec& s, F64Array coords) -> py::object {
             if (coords.ndim() == 1) {
               if (coords.size() != 3) throw std::invalid_argument("CoreOrbitalSpec.eval_chi: 1D coords must have size 3");
               return py::float_(s.eval_point(coords.data()));
             }
             if (coords.ndim() != 2 || coords.shape(1) != 3) {
               throw std::invalid_argument("CoreOrbitalSpec.eval_chi: coords must have shape (N, 3)");
             }
             const std::size_t N = static_cast<std::size_t>(coords.shape(0));
             F64Array out(static_cast<py::ssize_t>(N));
             if (N > 0) {
               py::gil_scoped_release nogil;
               s.eval_batch(core::ConstMatrixView(coords.data(), N, 3), out.mutable_data());
             }
             return out;
           }, py::arg("coords"))
      .def("min_exponent", &ham::CoreOrbitalSpec::min_exponent, py::arg("rel_threshold") = 1e-3)
      .def("radial_moments", &ham::CoreOrbitalSpec::compute_radial_moments)
      .def("fit_proposal", &ham::CoreOrbitalSpec::fit_proposal,
           py::arg("power") = 2.0, py::arg("num_components") = 6, py::arg("broad_weight") = 0.05);

  py::class_<ham::CoreHoleOptions>(m, "CoreHoleOptions")
      .def(py::init([](int hole_spin, int num_electrons, const std::string& estimator,
                       int num_samples, bool antithetic, int num_radial, int num_angular,
                       double quadrature_scale, int sample_electrons, double ht_eps,
                       double proposal_power, int proposal_components,
                       double proposal_broad_weight, double log_ratio_clip) {
             ham::CoreHoleOptions o;
             o.hole_spin = hole_spin;
             o.num_electrons = num_electrons;
             o.estimator = ham::parse_core_hole_estimator(estimator);
             o.num_samples = num_samples;
             o.antithetic = antithetic;
             o.num_radial = num_radial;
             o.num_angular = num_angular;
             o.quadrature_scale = quadrature_scale;
             o.sample_electrons = sample_electrons;
             o.ht_eps = ht_eps;
             o.proposal_power = proposal_power;
             o.proposal_components = proposal_components;
             o.proposal_broad_weight = proposal_broad_weight;
             o.log_ratio_clip = log_ratio_clip;
             o.validate();
             return o;
           }),
           py::arg("hole_spin") = 1, py::arg("num_electrons") = 3, py::arg("estimator") = "quadrature",
           py::arg("num_samples") = 16, py::arg("antithetic") = true, py::arg("num_radial") = 4,
           py::arg("num_angular") = 6, py::arg("quadrature_scale") = 2.0, py::arg("sample_electrons") = 1,
           py::arg("ht_eps") = 0.01, py::arg("proposal_power") = 2.0, py::arg("proposal_components") = 6,
           py::arg("proposal_broad_weight") = 0.05, py::arg("log_ratio_clip") = 50.0)
      .def_readwrite("hole_spin", &ham::CoreHoleOptions::hole_spin)
      .def_readwrite("num_electrons", &ham::CoreHoleOptions::num_electrons)
      .def_property(
          "estimator",
          [](const ham::CoreHoleOptions& o) { return std::string(ham::core_hole_estimator_name(o.estimator)); },
          [](ham::CoreHoleOptions& o, const std::string& e) { o.estimator = ham::parse_core_hole_estimator(e); })
      .def_readwrite("num_samples", &ham::CoreHoleOptions::num_samples)
      .def_readwrite("antithetic", &ham::CoreHoleOptions::antithetic)
      .def_readwrite("num_radial", &ham::CoreHoleOptions::num_radial)
      .def_readwrite("num_angular", &ham::CoreHoleOptions::num_angular)
      .def_readwrite("quadrature_scale", &ham::CoreHoleOptions::quadrature_scale)
      .def_readwrite("sample_electrons", &ham::CoreHoleOptions::sample_electrons)
      .def_readwrite("ht_eps", &ham::CoreHoleOptions::ht_eps)
      .def_readwrite("proposal_power", &ham::CoreHoleOptions::proposal_power)
      .def_readwrite("proposal_components", &ham::CoreHoleOptions::proposal_components)
      .def_readwrite("proposal_broad_weight", &ham::CoreHoleOptions::proposal_broad_weight)
      .def_readwrite("log_ratio_clip", &ham::CoreHoleOptions::log_ratio_clip)
      .def("validate", &ham::CoreHoleOptions::validate);

  py::class_<ham::LambdaSchedule>(m, "LambdaSchedule")
      .def(py::init<double, int, double>(), py::arg("lam") = 0.0, py::arg("ramp_steps") = 0, py::arg("lam_init") = 0.0)
      .def_property_readonly("dynamic", &ham::LambdaSchedule::dynamic)
      .def_property_readonly("lam", &ham::LambdaSchedule::lam)
      .def_property_readonly("lam_init", &ham::LambdaSchedule::lam_init)
      .def_property_readonly("ramp_steps", &ham::LambdaSchedule::ramp_steps)
      .def("value", &ham::LambdaSchedule::value, py::arg("step"));

  py::class_<ham::CoreHoleProjector, std::shared_ptr<ham::CoreHoleProjector>>(m, "CoreHoleProjector")
      .def(py::init<const SystemSpec&, ham::CoreOrbitalSpec, ham::CoreHoleOptions>(),
           py::arg("system"), py::arg("orbital"), py::arg("options") = ham::CoreHoleOptions{})
      .def_property_readonly("spin_offset", &ham::CoreHoleProjector::spin_offset)
      .def_property_readonly("n_spin", &ham::CoreHoleProjector::n_spin)
      .def_property_readonly("k_electrons", &ham::CoreHoleProjector::k_electrons)
      .def_property_readonly("n_eval_electrons", &ham::CoreHoleProjector::n_eval_electrons)
      .def_property_readonly("n_points_per_electron", &ham::CoreHoleProjector::n_points_per_electron)
      .def_property_readonly("quadrature_beta", &ham::CoreHoleProjector::quadrature_beta)
      .def_property_readonly("rad_r", [](const ham::CoreHoleProjector& p) { return vec_to_np(p.rad_r()); })
      .def_property_readonly("rad_w", [](const ham::CoreHoleProjector& p) { return vec_to_np(p.rad_w()); })
      .def_property_readonly("ang_pts", [](const ham::CoreHoleProjector& p) {
        const auto& a = p.ang_pts();
        const py::ssize_t n = static_cast<py::ssize_t>(a.size() / 3);
        F64Array out({n, static_cast<py::ssize_t>(3)});
        if (!a.empty()) std::copy(a.begin(), a.end(), out.mutable_data());
        return out;
      })
      .def_property_readonly("proposal", &ham::CoreHoleProjector::proposal, py::return_value_policy::copy)
      .def("eval_batch",
           [](const ham::CoreHoleProjector& p, const Wavefunction& wf, F64Array pos,
              std::uint64_t seed, std::uint64_t step, py::object fixed_rotations) {
             const core::ConstMatrixView X = as_matrix(pos, walker_width(wf));
             const std::size_t B = X.rows();
             F64Array n_local(static_cast<py::ssize_t>(B));
             F64Array max_excl(static_cast<py::ssize_t>(B));
             const double* rot_ptr = nullptr;
             std::vector<double> rot_buf;
             if (!fixed_rotations.is_none()) {
               F64Array rot_arr = fixed_rotations.cast<F64Array>();
               const std::size_t expected =
                   B * static_cast<std::size_t>(p.n_eval_electrons()) *
                   static_cast<std::size_t>(p.options().num_radial) * 9ULL;
               if (static_cast<std::size_t>(rot_arr.size()) != expected) {
                 throw std::invalid_argument("CoreHoleProjector.eval_batch: fixed_rotations size mismatch");
               }
               rot_buf.assign(rot_arr.data(), rot_arr.data() + expected);
               rot_ptr = rot_buf.data();
             }
             {
               py::gil_scoped_release nogil;
               p.eval_batch(wf, X, seed, step, n_local.mutable_data(), nullptr,
                            max_excl.mutable_data(), nullptr, rot_ptr);
             }
             return py::make_tuple(n_local, max_excl);
           },
           py::arg("wf"), py::arg("positions"), py::arg("seed") = 0, py::arg("step") = 0,
           py::arg("fixed_rotations") = py::none());

  m.def("compute_ao_overlap", [](const ham::AOBasis& basis) {
    core::Tensor<double> S;
    {
      py::gil_scoped_release nogil;
      S = ham::compute_ao_overlap(basis);
    }
    return tensor_to_np(S);
  }, py::arg("basis"), "Exact analytical AO overlap matrix S_{mu,nu} [nao, nao].");

  m.def("compute_orbital_norm", [](const ham::AOBasis& basis, F64Array coeff) {
    std::vector<double> c(coeff.data(), coeff.data() + coeff.size());
    py::gil_scoped_release nogil;
    return ham::compute_orbital_norm(basis, c);
  }, py::arg("basis"), py::arg("coeff"), "Analytical squared norm c^T S c of a GTO orbital.");

  m.def("gauss_laguerre_roots", [](int n, double alpha) {
    std::vector<double> x, w;
    ham::gauss_laguerre_roots(n, alpha, x, w);
    return py::make_tuple(vec_to_np(x), vec_to_np(w));
  }, py::arg("n"), py::arg("alpha") = 2.0, "Generalized Gauss-Laguerre quadrature nodes and weights.");

  m.def("spherical_design_points", [](int num_angular) {
    std::vector<double> pts;
    ham::spherical_design_points(num_angular, pts);
    F64Array out({static_cast<py::ssize_t>(num_angular), static_cast<py::ssize_t>(3)});
    std::copy(pts.begin(), pts.end(), out.mutable_data());
    return out;
  }, py::arg("num_angular"), "Canonical spherical design points on S^2 (6 octahedral or 12 icosahedral).");

  m.def("build_sto3g_core_orbital", &ham::build_sto3g_core_orbital,
        py::arg("system"), py::arg("atom_index") = 0, py::arg("hole_spin") = 1,
        "Build a standalone STO-3G localized 1s core orbital via built-in UHF.");

  m.def("eval_determinant_exact_n_local",
        [](const ham::ScfWavefunction& scf_wf, const ham::CoreOrbitalSpec& chi,
           F64Array positions, int hole_spin) -> py::object {
          const std::size_t ne = scf_wf.system().num_electrons();
          const std::size_t D = scf_wf.system().coord_dim();
          if (positions.ndim() == 2 && static_cast<std::size_t>(positions.shape(0)) == ne &&
              positions.shape(1) == 3) {
            return py::float_(ham::eval_determinant_exact_n_local(
                scf_wf.spec(), chi, core::ConstMatrixView(positions.data(), ne, 3), hole_spin));
          }
          const core::ConstMatrixView X = as_matrix(positions, D);
          const std::size_t B = X.rows();
          if (hole_spin != 0 && hole_spin != 1) {
            throw std::invalid_argument("eval_determinant_exact_n_local: hole_spin must be 0 or 1");
          }
          const auto& scf = scf_wf.spec();
          const std::size_t n_spin =
              static_cast<std::size_t>((hole_spin == 0) ? scf.system.nspins[0] : scf.system.nspins[1]);
          F64Array out(static_cast<py::ssize_t>(B));
          double* po = out.mutable_data();
          if (n_spin == 0) {
            std::fill_n(po, B, 0.0);
            return out;
          }
          const std::size_t nao = scf.basis.num_ao();
          if (chi.basis.num_ao() != nao || chi.coeff.size() != nao) {
            throw std::invalid_argument(
                "eval_determinant_exact_n_local: scf.basis and chi AO count mismatch");
          }
          const auto& C = (hole_spin == 0 || scf.restricted || scf.mo_coeff_beta.empty())
                              ? scf.mo_coeff_alpha
                              : scf.mo_coeff_beta;
          if (C.rank() != 2 || C.shape()[0] != nao) {
            throw std::invalid_argument("eval_determinant_exact_n_local: invalid MO coefficient shape");
          }
          const std::vector<int>& occ = (hole_spin == 0) ? scf.occ_alpha : scf.occ_beta;
          if (!occ.empty() && occ.size() < n_spin) {
            throw std::invalid_argument("eval_determinant_exact_n_local: occupancy table too small");
          }
          const std::size_t nmo = C.shape()[1];
          auto occ_col = [&](std::size_t j) -> std::size_t {
            if (!occ.empty() && occ[j] < 0) {
              throw std::invalid_argument("eval_determinant_exact_n_local: negative occupied MO index");
            }
            const std::size_t col = occ.empty() ? j : static_cast<std::size_t>(occ[j]);
            if (col >= nmo) {
              throw std::invalid_argument("eval_determinant_exact_n_local: occupied MO index out of range");
            }
            return col;
          };
          core::Tensor<double> S = ham::compute_ao_overlap(scf.basis);
          std::vector<double> S_chi(nao, 0.0);
          for (std::size_t mu = 0; mu < nao; ++mu) {
            double acc = 0.0;
            for (std::size_t nu = 0; nu < nao; ++nu) acc += S(mu, nu) * chi.coeff[nu];
            S_chi[mu] = acc;
          }
          std::vector<double> s_vec(n_spin, 0.0);
          for (std::size_t i = 0; i < n_spin; ++i) {
            const std::size_t col = occ_col(i);
            double acc = 0.0;
            for (std::size_t mu = 0; mu < nao; ++mu) acc += C(mu, col) * S_chi[mu];
            s_vec[i] = acc;
          }
          {
            py::gil_scoped_release nogil;
            for (std::size_t b = 0; b < B; ++b) {
              po[b] = ham::eval_determinant_exact_n_local(
                  scf, chi, core::ConstMatrixView(X.row_ptr(b), ne, 3), hole_spin, s_vec.data());
            }
          }
          return out;
        },
        py::arg("scf_wavefunction"), py::arg("orbital"), py::arg("positions"), py::arg("hole_spin") = 1,
        "Exact analytical N_L(R) = s^T A^{-1} chi(R) for a single-determinant ScfWavefunction.");

  // --------------------------------------------------------------------------- Sampler
  py::class_<vmc::SamplerState>(m, "SamplerState")
      .def(py::init([](std::size_t batch, double width) { return vmc::init_sampler_state(batch, width); }),
           py::arg("batch_size"), py::arg("move_width") = 0.02)
      .def_readwrite("width", &vmc::SamplerState::width)
      .def_readwrite("pmove_ema", &vmc::SamplerState::pmove_ema);

  py::class_<vmc::QmcSampler>(m, "QmcSampler")
      .def(py::init([](const std::string& kernel, int steps, bool nuclear_scale) {
             vmc::SamplerConfig c;
             c.kernel = kernel == "rwmh"              ? vmc::SamplerKernel::kRwmh
                        : kernel == "multiscale_rwmh" ? vmc::SamplerKernel::kMultiscaleRwmh
                        : kernel == "unr_mala"        ? vmc::SamplerKernel::kUnrMala
                        : kernel == "unr_ghmc"        ? vmc::SamplerKernel::kUnrGhmc
                        : kernel == "single_electron" ? vmc::SamplerKernel::kSingleElectron
                        : kernel == "hybrid"          ? vmc::SamplerKernel::kHybrid
                                                      : throw std::invalid_argument("unknown kernel: " + kernel);
             c.steps = steps;
             c.scale.use_nuclear_scale = nuclear_scale;
             return vmc::QmcSampler(c);
           }),
           py::arg("kernel") = "rwmh", py::arg("steps") = 10, py::arg("nuclear_scale") = true)
      .def("step", [](const vmc::QmcSampler& s, const Wavefunction& wf, py::array walkers, vmc::SamplerState& st,
                      std::uint64_t seed, std::uint64_t step) {
             InplaceWalkerBuffer wbuf(walkers, walker_width(wf));
             core::MatrixView<double> W = wbuf.view();
             vmc::SamplerDiagnostics d;
             {
               py::gil_scoped_release nogil;
               d = s.step(wf, W, st, seed, step);
               wbuf.commit();
             }
             py::dict r;
             r["pmove"] = d.pmove;
             r["width"] = d.width;
             r["msjd"] = d.msjd;
             return r;
           }, py::arg("wf"), py::arg("walkers"), py::arg("state"), py::arg("seed") = 0, py::arg("step") = 0,
           "In-place MCMC step on a writeable C-contiguous float64/float32 walkers array [B, 3*N_e]");

  // --------------------------------------------------------------------------- Loss
  py::class_<LossHolder>(m, "VmcLossEvaluator")
      .def(py::init([](std::shared_ptr<ham::LocalEnergyEvaluator> h, std::shared_ptr<Wavefunction> wf,
                       double clip, bool clip_median) {
             auto holder = std::make_unique<LossHolder>();
             holder->ham = h;
             holder->wf = wf;
             vmc::VmcLossConfig c;
             c.clip_local_energy = clip;
             c.clip_from_median = clip_median;
             const ham::LocalEnergyEvaluator* hp = h.get();
             const Wavefunction* wp = wf.get();
             holder->loss = std::make_unique<vmc::VmcLossEvaluator>(
                 vmc::RealLocalEnergyFn([hp, wp](core::ConstMatrixView R, core::PCG64& rng, core::Arena& a) {
                   return hp->eval_walker(*wp, R, rng, a).total_re;
                 }),
                 c);
             return holder;
           }),
           py::arg("hamiltonian"), py::arg("wf"), py::arg("clip_local_energy") = 5.0, py::arg("clip_median") = false)
      .def("evaluate", [](const LossHolder& l, F64Array walkers, std::uint64_t seed, std::uint64_t step) {
             const core::ConstMatrixView W = as_matrix(walkers, walker_width(*l.wf));
             F64Array grad(static_cast<py::ssize_t>(l.wf->num_params()));
             vmc::VmcLossAuxData aux;
             {
               py::gil_scoped_release nogil;
               aux = l.loss->evaluate(*l.wf, W, seed, step, grad.mutable_data());
             }
             py::dict d;
             d["loss"] = aux.loss;
             d["variance"] = aux.variance;
             d["local_energy"] = tensor_to_np(aux.local_energy_real);
             return py::make_tuple(d, grad);
           }, py::arg("walkers"), py::arg("seed") = 0, py::arg("step") = 0,
           "Returns (aux, grad) with grad = 1/2 d<E>/dtheta (loss.py convention)");

  // --------------------------------------------------------------------------- Optimizers
  py::class_<opt::AdamOptimizer>(m, "AdamOptimizer")
      .def(py::init([](std::size_t num_params, double lr, double decay, double delay) {
             opt::AdamConfig c;
             c.lr = {lr, decay, delay};
             opt::AdamOptimizer o(c);
             o.init(num_params);
             return o;
           }),
           py::arg("num_params"), py::arg("lr") = 0.05, py::arg("lr_decay") = 1.0, py::arg("lr_delay") = 100000.0)
      .def("step", [](opt::AdamOptimizer& o, py::array params, F64Array grad) {
        InplaceParamBuffer pbuf(params);
        if (pbuf.size() != static_cast<std::size_t>(grad.size())) {
          throw std::invalid_argument("params/grad size mismatch");
        }
        opt::OptimizerStepStats st;
        {
          py::gil_scoped_release nogil;
          st = o.step(pbuf.data(), grad.data(), pbuf.size());
          pbuf.commit();
        }
        return opt_stats_dict(st);
      }, py::arg("params"), py::arg("grad"),
      "In-place Adam update of a writeable C-contiguous float64/float32 params array");

  py::class_<opt::KfacOptimizer>(m, "KfacOptimizer")
      .def(py::init([](const Wavefunction& wf, double lr, double damping, double norm_constraint) {
             opt::KfacConfig c;
             c.lr.rate = lr;
             c.damping = damping;
             c.norm_constraint = norm_constraint;
             return std::make_unique<opt::KfacOptimizer>(c, wf.param_blocks(), wf.num_params());
           }),
           py::arg("wf"), py::arg("lr") = 0.05, py::arg("damping") = 1e-3, py::arg("norm_constraint") = 1e-3)
      .def("step", [](opt::KfacOptimizer& o, Wavefunction& wf, F64Array walkers, F64Array local_energy, double clip) {
        const core::ConstMatrixView W = as_matrix(walkers, walker_width(wf));
        opt::OptimizerStepStats s;
        {
          py::gil_scoped_release nogil;
          s = o.step_wavefunction(wf, W, local_energy.data(), nullptr, clip);
        }
        return opt_stats_dict(s);
      }, py::arg("wf"), py::arg("walkers"), py::arg("local_energy"), py::arg("clip_local_energy") = 5.0);

  py::class_<opt::SpringOptimizer>(m, "SpringOptimizer")
      .def(py::init([](const Wavefunction& wf, double lr, double damping, double momentum, double norm_constraint) {
             opt::SpringConfig c;
             c.lr.rate = lr;
             c.damping.damping = damping;
             c.momentum.mu = momentum;
             c.norm_constraint = norm_constraint;
             auto o = std::make_unique<opt::SpringOptimizer>(c, wf.param_blocks());
             std::vector<double> th(wf.num_params());
             wf.get_params(th.data());
             o->init(wf.num_params(), th.data());
             return o;
           }),
           py::arg("wf"), py::arg("lr") = 0.05, py::arg("damping") = 1e-3, py::arg("momentum") = 0.99,
           py::arg("norm_constraint") = 1e-3)
      .def("step", [](opt::SpringOptimizer& o, Wavefunction& wf, F64Array walkers, F64Array local_energy) {
        const core::ConstMatrixView W = as_matrix(walkers, walker_width(wf));
        opt::OptimizerStepStats s;
        {
          py::gil_scoped_release nogil;
          s = o.step_wavefunction(wf, W, local_energy.data());
        }
        return opt_stats_dict(s);
      }, py::arg("wf"), py::arg("walkers"), py::arg("local_energy"));

  // --------------------------------------------------------------------------- CPU Trainer
  py::class_<train::Trainer>(m, "Trainer")
      .def(py::init([](const opt::FermiNetConfig& cfg, std::uint64_t seed, int threads, bool verbose,
                       bool write_outputs, int print_every) {
             train::TrainerOptions o;
             o.seed = seed;
             o.num_threads = threads;
             o.verbose = verbose;
             o.write_outputs = write_outputs;
             o.print_every = print_every;
             return std::make_unique<train::Trainer>(cfg, o);
           }),
           py::arg("config"), py::arg("seed") = 42, py::arg("threads") = 0, py::arg("verbose") = true,
           py::arg("write_outputs") = false, py::arg("print_every") = 10)
      .def("set_scf", [](train::Trainer& t, std::shared_ptr<ham::ScfWavefunction> scf) { t.set_scf_spec(scf->spec()); },
           py::arg("scf_wavefunction"))
      .def("set_fde", [](train::Trainer& t, const ham::FDEPotentialSpec& fde) { t.set_fde_spec(fde); },
           py::arg("fde_spec"))
      .def("update_fde", [](train::Trainer& t, const ham::FDEPotentialSpec& fde) {
             py::gil_scoped_release g;
             t.update_fde(fde);
           }, py::arg("fde_spec"))
      .def("set_custom_ecp", [](train::Trainer& t, const std::string& sym, const ham::ECPAtomSpec& spec) {
             t.set_custom_ecp(sym, spec);
           }, py::arg("symbol"), py::arg("ecp_spec"))
      .def("set_custom_ecps", [](train::Trainer& t, std::unordered_map<std::string, ham::ECPAtomSpec> specs) {
             t.set_custom_ecps(std::move(specs));
           }, py::arg("custom_ecps"))
      .def("set_pp_per_element", [](train::Trainer& t, std::unordered_map<std::string, std::string> pp_map) {
             t.set_pp_per_element(std::move(pp_map));
           }, py::arg("pp_per_element"))
      .def("set_core_hole", [](train::Trainer& t, const ham::CoreOrbitalSpec& orb) { t.set_core_hole_spec(orb); },
           py::arg("orbital"))
      .def_property_readonly("has_core_hole", &train::Trainer::has_core_hole)
      .def("set_anchor_references", &train::Trainer::set_anchor_references, py::arg("refs"))
      .def("set_point_group_symmetry", &train::Trainer::set_point_group_symmetry, py::arg("symmetry_config"))
      .def("set_spinor_ghf", &train::Trainer::set_spinor_ghf_spec, py::arg("ghf_spec"))
      .def("set_custom_so_ecp", &train::Trainer::set_custom_so_ecp_specs, py::arg("so_ecp_specs"))
      .def("initialize", [](train::Trainer& t) { py::gil_scoped_release g; t.initialize(); })
      .def("pretrain", [](train::Trainer& t, int iters) {
             vmc::PretrainHistory h;
             { py::gil_scoped_release g; h = t.pretrain(iters); }
             return h.losses;
           }, py::arg("iterations") = -1)
      .def("burn_in", [](train::Trainer& t, int steps) { py::gil_scoped_release g; t.burn_in(steps); },
           py::arg("steps") = -1)
      .def("warmup_curvature",
           [](train::Trainer& t, int steps) { py::gil_scoped_release g; t.warmup_curvature(steps); },
           py::arg("steps") = 10)
      .def("step", [](train::Trainer& t) {
        train::TrainStepStats s;
        { py::gil_scoped_release g; s = t.step(); }
        return step_stats_dict(s);
      })
      .def("run", [](train::Trainer& t, long long n) {
             std::vector<train::TrainStepStats> h;
             { py::gil_scoped_release g; h = t.run(n); }
             std::vector<double> e, v, sp, se, sv, s2;
             std::vector<double> eh, nchi, veh, vln, mex, lamv;
             bool any_ch = false;
             for (const auto& s : h) {
               e.push_back(s.energy);
               v.push_back(s.variance);
               sp.push_back(s.symm_penalty);
               se.push_back(s.symm_err);
               sv.push_back(s.symm_var);
               s2.push_back(s.s2);
               if (s.has_core_hole) any_ch = true;
               eh.push_back(s.core_hole_e_h);
               nchi.push_back(s.core_hole_n_chi);
               veh.push_back(s.core_hole_var_e_h);
               vln.push_back(s.core_hole_var_lam_n);
               mex.push_back(s.core_hole_max_chi_excl);
               lamv.push_back(s.core_hole_lam);
             }
             py::dict d;
             d["energy"] = vec_to_np(e);
             d["variance"] = vec_to_np(v);
             d["symm_penalty"] = vec_to_np(sp);
             d["symm_err"] = vec_to_np(se);
             d["symm_var"] = vec_to_np(sv);
             d["s2"] = vec_to_np(s2);
             if (any_ch) {
               d["e_h"] = vec_to_np(eh);
               d["n_chi"] = vec_to_np(nchi);
               d["var_e_h"] = vec_to_np(veh);
               d["var_lam_n"] = vec_to_np(vln);
               d["max_chi_excl"] = vec_to_np(mex);
               d["lam"] = vec_to_np(lamv);
             }
             if (!h.empty() && !h[0].state_energies.empty()) {
               const std::size_t ns = h[0].state_energies.size();
               core::Tensor<double> se_mat({h.size(), ns}, true);
               for (std::size_t i = 0; i < h.size(); ++i) {
                 for (std::size_t s = 0; s < std::min(ns, h[i].state_energies.size()); ++s) {
                   se_mat(i, s) = h[i].state_energies[s];
                 }
               }
               d["state_energies"] = tensor_to_np(se_mat);
             }
             return d;
           }, py::arg("num_steps") = -1)
      .def("evaluate_energy", [](train::Trainer& t) { py::gil_scoped_release g; return t.evaluate_energy(); })
      .def("evaluate_energy_matrix",
           [](train::Trainer& t, int num_sweeps, int mcmc_steps_per_sweep, bool use_ema) {
             train::MultiStateEnergyMatrixReport rep;
             {
               py::gil_scoped_release g;
               rep = t.evaluate_energy_matrix(num_sweeps, mcmc_steps_per_sweep, use_ema);
             }
             return energy_matrix_report_dict(rep);
           },
           py::arg("num_sweeps") = 1, py::arg("mcmc_steps_per_sweep") = -1,
           py::arg("use_ema") = false,
           "Evaluate full S x S NES-VMC energy matrix E[Psi^{-1} H Psi] and diagonalize with jackknife SEs")
      .def("evaluate_core_hole", [](train::Trainer& t) {
             ham::CoreHoleBatchSummary s;
             { py::gil_scoped_release g; s = t.evaluate_core_hole(); }
             return core_hole_summary_dict(s);
           })
      .def("benchmark", [](train::Trainer& t, int iters) {
             train::BenchmarkReport r;
             { py::gil_scoped_release g; r = t.benchmark(iters); }
             return bench_report_dict(r);
           }, py::arg("iters") = 5)
      .def("save_checkpoint", &train::Trainer::save_checkpoint, py::arg("dir") = "")
      .def("restore_checkpoint", &train::Trainer::restore_checkpoint, py::arg("path"))
      .def_property_readonly("step_index", &train::Trainer::current_step)
      .def_property_readonly("system", &train::Trainer::system, py::return_value_policy::copy)
      .def_property_readonly("wavefunction", &train::Trainer::wavefunction_ptr)
      .def_property("walkers",
                    [](const train::Trainer& t) { return tensor_to_np(t.walkers()); },
                    [](train::Trainer& t, F64Array w) {
                      auto& dst = t.walkers();
                      if (static_cast<std::size_t>(w.size()) != dst.size()) throw std::invalid_argument("walker shape mismatch");
                      std::copy(w.data(), w.data() + w.size(), dst.data());
                    })
      .def_property("spins",
                    [](const train::Trainer& t) { return tensor_to_np(t.walker_spins()); },
                    [](train::Trainer& t, F64Array s) {
                      auto& dst = t.walker_spins();
                      if (static_cast<std::size_t>(s.size()) != dst.size()) throw std::invalid_argument("spins shape mismatch");
                      std::copy(s.data(), s.data() + s.size(), dst.data());
                    })
      .def_property_readonly("ema_params", [](const train::Trainer& t) { return vec_to_np(t.ema_params()); })
      .def_property_readonly("local_energies", [](const train::Trainer& t) { return vec_to_np(t.last_local_energies()); });

#ifdef FERMINET_HAS_CUDA_TRAIN
  // --------------------------------------------------------------------------- CUDA Context & Subsystems
  py::class_<cuda::CudaContext, std::shared_ptr<cuda::CudaContext>>(m, "CudaContext")
      .def(py::init([](int device_id, std::size_t arena_mb, const std::string& precision) {
             const auto p = cuda::parse_cuda_precision(precision);
             const auto mp = (p == cuda::CudaPrecision::kTf32)          ? cuda::MatmulPrecision::kTensorTf32
                             : (p == cuda::CudaPrecision::kPedanticFp32) ? cuda::MatmulPrecision::kPedanticFp32
                                                                        : cuda::MatmulPrecision::kDefaultFp32;
             return std::make_shared<cuda::CudaContext>(device_id, arena_mb * 1024ULL * 1024ULL, mp);
           }),
           py::arg("device_id") = 0, py::arg("arena_mb") = 256, py::arg("precision") = "fp32")
      .def("synchronize", [](const cuda::CudaContext& c) { py::gil_scoped_release g; c.synchronize(); })
      .def_property_readonly("device_id", &cuda::CudaContext::device_id)
      .def_property_readonly("device_name", [](const cuda::CudaContext& c) { return c.props().name; })
      .def("vram_gb", [](const cuda::CudaContext& c) {
        const auto [free_b, tot_b] = c.free_and_total_vram();
        constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;
        return py::make_tuple(static_cast<double>(free_b) / kGiB, static_cast<double>(tot_b) / kGiB);
      });

  register_gpu_precision_bindings<float>(m, "F32");
  register_gpu_precision_bindings<double>(m, "F64");

  auto parse_cuda_fde_batch_dims = [](const F64Array& positions, std::size_t& B_out, std::size_t& ne_out) {
    if (positions.ndim() == 3) {
      if (positions.shape(2) != 3) {
        throw std::invalid_argument("eval_v_emb_cuda: 3D positions must have shape (B, N_A, 3)");
      }
      B_out = static_cast<std::size_t>(positions.shape(0));
      ne_out = static_cast<std::size_t>(positions.shape(1));
    } else if (positions.ndim() == 2) {
      if (positions.shape(1) % 3 != 0) {
        throw std::invalid_argument("eval_v_emb_cuda: 2D positions must have shape (B, 3 * N_A)");
      }
      B_out = static_cast<std::size_t>(positions.shape(0));
      ne_out = static_cast<std::size_t>(positions.shape(1)) / 3;
    } else if (positions.ndim() == 1 && positions.size() % 3 == 0) {
      B_out = 1;
      ne_out = static_cast<std::size_t>(positions.size()) / 3;
    } else {
      throw std::invalid_argument("eval_v_emb_cuda: positions must have shape (B, 3*N_A) or (B, N_A, 3)");
    }
  };

  m.def("eval_v_emb_cuda_f64",
        [parse_cuda_fde_batch_dims](std::shared_ptr<cuda::CudaContext> ctx,
                                    F64Array positions,
                                    const ham::FDEPotentialSpec& fde_spec,
                                    bool include_const_energy,
                                    int n_alpha) {
          std::size_t B = 0, ne = 0;
          parse_cuda_fde_batch_dims(positions, B, ne);
          auto c = ensure_ctx(std::move(ctx), 0);
          F64Array out(static_cast<py::ssize_t>(B));
          if (B > 0) {
            py::gil_scoped_release nogil;
            cuda::DeviceBuffer<double> d_R(B * 3 * ne), d_v(B);
            if (B * 3 * ne > 0) {
              upload_from_f64<double>(*c, positions.data(), B * 3 * ne, d_R);
            }
            cuda::eval_fde_electrons_batch_cuda<double>(
                *c, B, ne, d_R.data(), fde_spec, d_v.data(), include_const_energy, n_alpha);
            download_to_f64<double>(*c, d_v, B, out.mutable_data());
          }
          return out;
        },
        py::arg("ctx"),
        py::arg("positions"),
        py::arg("fde_spec"),
        py::arg("include_const_energy") = false,
        py::arg("n_alpha") = -1,
        "Evaluate FDE embedding potential on CUDA in FP64 for batch positions (B, 3*N_A) or (B, N_A, 3) -> (B,)");

  m.def("eval_v_emb_cuda_f32",
        [parse_cuda_fde_batch_dims](std::shared_ptr<cuda::CudaContext> ctx,
                                    F64Array positions,
                                    const ham::FDEPotentialSpec& fde_spec,
                                    bool include_const_energy,
                                    int n_alpha) {
          std::size_t B = 0, ne = 0;
          parse_cuda_fde_batch_dims(positions, B, ne);
          auto c = ensure_ctx(std::move(ctx), 0);
          F64Array out(static_cast<py::ssize_t>(B));
          if (B > 0) {
            py::gil_scoped_release nogil;
            cuda::DeviceBuffer<float> d_R(B * 3 * ne), d_v(B);
            if (B * 3 * ne > 0) {
              upload_from_f64<float>(*c, positions.data(), B * 3 * ne, d_R);
            }
            cuda::eval_fde_electrons_batch_cuda<float>(
                *c, B, ne, d_R.data(), fde_spec, d_v.data(), include_const_energy, n_alpha);
            download_to_f64<float>(*c, d_v, B, out.mutable_data());
          }
          return out;
        },
        py::arg("ctx"),
        py::arg("positions"),
        py::arg("fde_spec"),
        py::arg("include_const_energy") = false,
        py::arg("n_alpha") = -1,
        "Evaluate FDE embedding potential on CUDA in FP32 for batch positions (B, 3*N_A) or (B, N_A, 3) -> (B,)");

  py::class_<cuda::CudaTrainerRunner>(m, "GpuTrainer")
      .def(py::init([](const opt::FermiNetConfig& cfg, const std::string& precision, int device_id,
                       std::uint64_t seed, bool verbose, bool write_outputs, int print_every, std::size_t workspace_mib) {
             cuda::GpuTrainerOptions o;
             o.seed = seed;
             o.device_id = device_id;
             o.precision = cuda::parse_cuda_precision(precision);
             o.verbose = verbose;
             o.write_outputs = write_outputs;
             o.print_every = print_every;
             if (workspace_mib > (std::numeric_limits<std::size_t>::max() >> 20))
               throw std::invalid_argument("workspace_mib is too large");
             o.workspace_bytes = workspace_mib << 20;
             return std::make_unique<cuda::CudaTrainerRunner>(cfg, o);
           }),
           py::arg("config"), py::arg("precision") = "fp32", py::arg("device_id") = 0,
           py::arg("seed") = 42, py::arg("verbose") = true, py::arg("write_outputs") = false,
           py::arg("print_every") = 10, py::arg("workspace_mib") = 0)
      .def("set_scf", [](cuda::CudaTrainerRunner& t, std::shared_ptr<ham::ScfWavefunction> scf) {
             t.set_scf_spec(scf->spec());
           }, py::arg("scf_wavefunction"))
      .def("set_fde", [](cuda::CudaTrainerRunner& t, const ham::FDEPotentialSpec& fde) {
             t.set_fde_spec(fde);
           }, py::arg("fde_spec"))
      .def("update_fde", [](cuda::CudaTrainerRunner& t, const ham::FDEPotentialSpec& fde) {
             py::gil_scoped_release g;
             t.update_fde(fde);
           }, py::arg("fde_spec"))
      .def("set_custom_ecp", [](cuda::CudaTrainerRunner& t, const std::string& sym, const ham::ECPAtomSpec& spec) {
             t.set_custom_ecp(sym, spec);
           }, py::arg("symbol"), py::arg("ecp_spec"))
      .def("set_custom_ecps", [](cuda::CudaTrainerRunner& t, std::unordered_map<std::string, ham::ECPAtomSpec> specs) {
             t.set_custom_ecps(std::move(specs));
           }, py::arg("custom_ecps"))
      .def("set_pp_per_element", [](cuda::CudaTrainerRunner& t, std::unordered_map<std::string, std::string> pp_map) {
             t.set_pp_per_element(std::move(pp_map));
           }, py::arg("pp_per_element"))
      .def("set_core_hole", [](cuda::CudaTrainerRunner& t, const ham::CoreOrbitalSpec& orb) {
             t.set_core_hole_spec(orb);
           }, py::arg("orbital"))
      .def_property_readonly("has_core_hole", &cuda::CudaTrainerRunner::has_core_hole)
      .def("set_anchor_references",
           [](cuda::CudaTrainerRunner& t, std::vector<std::shared_ptr<const Wavefunction>> refs,
              std::shared_ptr<const Wavefunction> pretrain_target_ref) {
             t.set_anchor_references(std::move(refs), std::move(pretrain_target_ref));
           },
           py::arg("refs"), py::arg("pretrain_target_ref") = nullptr)
      .def("set_point_group_symmetry", &cuda::CudaTrainerRunner::set_point_group_symmetry,
           py::arg("symmetry_config"))
      .def("set_spinor_ghf", &cuda::CudaTrainerRunner::set_spinor_ghf_spec, py::arg("ghf_spec"))
      .def("set_custom_so_ecp", &cuda::CudaTrainerRunner::set_custom_so_ecp_specs, py::arg("so_ecp_specs"))
      .def("evaluate_excited_diagnostics",
           [](cuda::CudaTrainerRunner& t, std::size_t n_energy, std::size_t n_guide, bool promote_fp64) {
             cuda::GpuPostConvergenceReport rep;
             { py::gil_scoped_release g; rep = t.evaluate_excited_diagnostics(n_energy, n_guide, promote_fp64); }
             py::dict d;
             d["final_energy"] = rep.report.final_energy.value;
             d["final_energy_se"] = rep.report.final_energy.std_err;
             d["s2"] = rep.s2_mean;
             d["mean_sum_r2"] = rep.report.rydberg_extent.mean_sum_r2;
             d["se_sum_r2"] = rep.report.rydberg_extent.se_sum_r2;
             d["mean_r_max"] = rep.report.rydberg_extent.mean_r_max;
             d["p95_r_max"] = rep.report.rydberg_extent.p95_r_max;
             if (rep.report.total_delta_E_shift.has_value()) {
               d["total_delta_E_shift"] = *rep.report.total_delta_E_shift;
               d["bias_corrected_energy"] = *rep.report.bias_corrected_energy;
             }
             py::list ancs;
             for (const auto& a : rep.report.anchor_diagnostics) {
               py::dict ad;
               ad["name"] = a.name;
               ad["fidelity"] = a.overlap.fidelity.value;
               ad["fidelity_se"] = a.overlap.fidelity.std_err;
               ad["mu_squared"] = a.multiplier.mu_squared.value;
               ad["mu_squared_se"] = a.multiplier.mu_squared.std_err;
               if (a.delta_E_j.has_value()) ad["delta_E_j"] = *a.delta_E_j;
               ancs.append(std::move(ad));
             }
             d["anchors"] = std::move(ancs);
             if (rep.report.symmetry_report.has_value()) {
               py::dict sd;
               sd["point_group"] = rep.report.symmetry_report->point_group;
               sd["irrep"] = rep.report.symmetry_report->irrep;
               sd["max_abs_err"] = rep.report.symmetry_report->max_abs_err;
               sd["max_target_msd"] = rep.report.symmetry_report->max_target_msd;
               d["symmetry"] = std::move(sd);
             }
             return d;
           },
           py::arg("n_energy_samples") = 2048, py::arg("n_guide_samples") = 2048,
           py::arg("promote_fp64") = true)
      .def("initialize", [](cuda::CudaTrainerRunner& t) { py::gil_scoped_release g; t.initialize(); })
      .def("pretrain", [](cuda::CudaTrainerRunner& t, int iters) {
             vmc::PretrainHistory h;
             { py::gil_scoped_release g; h = t.pretrain(iters); }
             return h.losses;
           }, py::arg("iterations") = -1)
      .def("burn_in", [](cuda::CudaTrainerRunner& t, int steps) { py::gil_scoped_release g; t.burn_in(steps); },
           py::arg("steps") = -1)
      .def("warmup_curvature",
           [](cuda::CudaTrainerRunner& t, int steps) { py::gil_scoped_release g; t.warmup_curvature(steps); },
           py::arg("steps") = 10)
      .def("step", [](cuda::CudaTrainerRunner& t) {
             train::TrainStepStats s;
             { py::gil_scoped_release g; s = t.step(); }
             return step_stats_dict(s);
           })
      .def("run", [](cuda::CudaTrainerRunner& t, long long n) {
             std::vector<train::TrainStepStats> h;
             { py::gil_scoped_release g; h = t.run(n); }
             std::vector<double> e, v, ms, sp, se, sv, s2;
             std::vector<double> eh, nchi, veh, vln, mex, lamv, lph;
             bool any_ch = false;
             bool any_lc = false;
             for (const auto& s : h) {
               e.push_back(s.energy);
               v.push_back(s.variance);
               ms.push_back(s.step_time_ms);
               sp.push_back(s.symm_penalty);
               se.push_back(s.symm_err);
               sv.push_back(s.symm_var);
               s2.push_back(s.s2);
               if (s.has_core_hole) any_ch = true;
               eh.push_back(s.core_hole_e_h);
               nchi.push_back(s.core_hole_n_chi);
               veh.push_back(s.core_hole_var_e_h);
               vln.push_back(s.core_hole_var_lam_n);
               mex.push_back(s.core_hole_max_chi_excl);
               lamv.push_back(s.core_hole_lam);
               if (s.lifecycle_phase >= 0) any_lc = true;
               lph.push_back(static_cast<double>(s.lifecycle_phase));
             }
             py::dict d;
             d["energy"] = vec_to_np(e);
             d["variance"] = vec_to_np(v);
             d["step_time_ms"] = vec_to_np(ms);
             d["symm_penalty"] = vec_to_np(sp);
             d["symm_err"] = vec_to_np(se);
             d["symm_var"] = vec_to_np(sv);
             d["s2"] = vec_to_np(s2);
             if (any_ch) {
               d["e_h"] = vec_to_np(eh);
               d["n_chi"] = vec_to_np(nchi);
               d["var_e_h"] = vec_to_np(veh);
               d["var_lam_n"] = vec_to_np(vln);
               d["max_chi_excl"] = vec_to_np(mex);
               d["lam"] = vec_to_np(lamv);
             }
             if (any_lc) {
               d["lifecycle_phase"] = vec_to_np(lph);
             }
             if (!h.empty() && !h[0].state_energies.empty()) {
               const std::size_t ns = h[0].state_energies.size();
               core::Tensor<double> se_mat({h.size(), ns}, true);
               for (std::size_t i = 0; i < h.size(); ++i) {
                 for (std::size_t s = 0; s < std::min(ns, h[i].state_energies.size()); ++s) {
                   se_mat(i, s) = h[i].state_energies[s];
                 }
               }
               d["state_energies"] = tensor_to_np(se_mat);
             }
             return d;
           }, py::arg("num_steps") = -1)
      .def("evaluate_energy", [](cuda::CudaTrainerRunner& t) { py::gil_scoped_release g; return t.evaluate_energy(); })
      .def("evaluate_ema_energy", [](cuda::CudaTrainerRunner& t) { py::gil_scoped_release g; return t.evaluate_ema_energy(); })
      .def("evaluate_energy_matrix",
           [](cuda::CudaTrainerRunner& t, int num_sweeps, int mcmc_steps_per_sweep,
              bool use_ema, bool promote_fp64) {
             train::MultiStateEnergyMatrixReport rep;
             {
               py::gil_scoped_release g;
               rep = t.evaluate_energy_matrix(num_sweeps, mcmc_steps_per_sweep, use_ema, promote_fp64);
             }
             return energy_matrix_report_dict(rep);
           },
           py::arg("num_sweeps") = 1, py::arg("mcmc_steps_per_sweep") = -1,
           py::arg("use_ema") = false, py::arg("promote_fp64") = false,
           "Evaluate full S x S NES-VMC energy matrix E[Psi^{-1} H Psi] in VRAM and diagonalize with jackknife SEs")
      .def("evaluate_core_hole", [](cuda::CudaTrainerRunner& t) {
             ham::CoreHoleBatchSummary s;
             { py::gil_scoped_release g; s = t.evaluate_core_hole(); }
             return core_hole_summary_dict(s);
           })
      .def("det_diagnostics", [](cuda::CudaTrainerRunner& t) {
             cuda::GpuDetDiagnostics s;
             { py::gil_scoped_release g; s = t.det_diagnostics(); }
             return det_diagnostics_dict(s);
           })
      .def("benchmark", [](cuda::CudaTrainerRunner& t, int iters) {
             train::BenchmarkReport r;
             { py::gil_scoped_release g; r = t.benchmark(iters); }
             return bench_report_dict(r);
           }, py::arg("iters") = 5)
      .def("save_checkpoint", &cuda::CudaTrainerRunner::save_checkpoint, py::arg("dir") = "")
      .def("restore_checkpoint", &cuda::CudaTrainerRunner::restore_checkpoint, py::arg("path"))
      .def_property_readonly("step_index", &cuda::CudaTrainerRunner::current_step)
      .def_property_readonly("num_params", &cuda::CudaTrainerRunner::num_params)
      .def_property_readonly("lifecycle_phase_name",
                             &cuda::CudaTrainerRunner::lifecycle_phase_name)
      .def_property_readonly("lifecycle_transitions", [](const cuda::CudaTrainerRunner& t) {
        py::list out;
        for (const auto& ev : t.lifecycle_transitions()) {
          py::dict d;
          d["step"] = ev.step;
          d["from_phase"] = std::string(opt::lifecycle_phase_name(ev.from_phase));
          d["to_phase"] = std::string(opt::lifecycle_phase_name(ev.to_phase));
          d["reason"] = ev.reason;
          d["vpe"] = ev.vpe;
          d["fs_ema"] = ev.fs_ema;
          d["alpha_eff"] = ev.alpha_eff;
          out.append(std::move(d));
        }
        return out;
      })
      .def_property_readonly("system", &cuda::CudaTrainerRunner::system, py::return_value_policy::copy)
      .def_property_readonly("device_name", &cuda::CudaTrainerRunner::device_name)
      .def_property_readonly("precision", [](const cuda::CudaTrainerRunner& t) {
        return std::string(cuda::cuda_precision_name(t.precision()));
      })
      .def_property("walkers",
                    [](cuda::CudaTrainerRunner& t) {
                      core::Tensor<double> w;
                      { py::gil_scoped_release g; w = t.download_walkers(); }
                      return tensor_to_np(w);
                    },
                    [](cuda::CudaTrainerRunner& t, F64Array w) {
                      const double* ptr = w.data();
                      const std::size_t n = static_cast<std::size_t>(w.size());
                      py::gil_scoped_release g;
                      t.upload_walkers(ptr, n);
                    })
      .def_property("params",
                    [](cuda::CudaTrainerRunner& t) {
                      std::vector<double> p;
                      { py::gil_scoped_release g; p = t.download_params(); }
                      return vec_to_np(p);
                    },
                    [](cuda::CudaTrainerRunner& t, F64Array p) {
                      const double* ptr = p.data();
                      const std::size_t n = static_cast<std::size_t>(p.size());
                      py::gil_scoped_release g;
                      t.upload_params(ptr, n);
                    })
      .def_property("spins",
                    [](cuda::CudaTrainerRunner& t) {
                      core::Tensor<double> s;
                      { py::gil_scoped_release g; s = t.download_spins(); }
                      return tensor_to_np(s);
                    },
                    [](cuda::CudaTrainerRunner& t, F64Array s) {
                      const double* ptr = s.data();
                      const std::size_t n = static_cast<std::size_t>(s.size());
                      py::gil_scoped_release g;
                      t.upload_spins(ptr, n);
                    })
      .def_property_readonly("ema_params", [](const cuda::CudaTrainerRunner& t) {
        return vec_to_np(t.ema_params());
      })
      .def_property_readonly("local_energies", [](cuda::CudaTrainerRunner& t) {
        std::vector<double> el;
        { py::gil_scoped_release g; el = t.download_local_energies(); }
        return vec_to_np(el);
      });
#endif
}
