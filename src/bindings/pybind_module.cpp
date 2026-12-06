// Python bindings for ferminet_cpp (pybind11). All heavy CPU & CUDA calls release the GIL.
#include <pybind11/functional.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <algorithm>
#if defined(__linux__)
#include <dlfcn.h>
#endif
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include "ferminet/core/parallel.hpp"
#include "ferminet/ham/gto.hpp"
#include "ferminet/ham/hamiltonian.hpp"
#include "ferminet/ham/relativistic.hpp"
#include "ferminet/ham/scf.hpp"
#include "ferminet/net/ferminet.hpp"
#include "ferminet/net/psiformer.hpp"
#include "ferminet/net/spinor.hpp"
#include "ferminet/opt/config.hpp"
#include "ferminet/opt/optimizers.hpp"
#include "ferminet/train/trainer.hpp"
#include "ferminet/vmc/loss.hpp"
#include "ferminet/vmc/samplers.hpp"

#ifdef FERMINET_HAS_CUDA_TRAIN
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

/// View a numpy array as `[rows, cols]` row-major matrix (zero-copy).
core::ConstMatrixView as_matrix(const F64Array& a, std::size_t cols) {
  const std::size_t n = static_cast<std::size_t>(a.size());
  if (cols == 0 || n % cols != 0) throw std::invalid_argument("array size incompatible with expected width");
  return core::ConstMatrixView(a.data(), n / cols, cols);
}

core::MatrixView<double> as_mut_matrix(F64Array& a, std::size_t cols) {
  const std::size_t n = static_cast<std::size_t>(a.size());
  if (cols == 0 || n % cols != 0) throw std::invalid_argument("array size incompatible with expected width");
  return core::MatrixView<double>(a.mutable_data(), n / cols, cols);
}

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
  d["state_energies"] = s.state_energies;
  d["penalty"] = s.penalty;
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
  return d;
}

py::dict opt_stats_dict(const opt::OptimizerStepStats& s) {
  py::dict d;
  d["step"] = s.step;
  d["loss"] = s.loss_re;
  d["variance"] = s.variance;
  d["learning_rate"] = s.learning_rate;
  d["damping"] = s.damping;
  d["step_norm"] = s.step_norm;
  d["trust_scale"] = s.trust_scale;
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
                                             cuda::MatmulPrecision::kPedanticFp32);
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
struct PyGpuPsiformer final : PyGpuWavefunction<T> {};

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
  const std::string ham_name = "GpuLocalEnergy" + sfx;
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
      .def("set_chunk_sizes", [](PyGpuWavefunction<T>& w, std::size_t lp, std::size_t jt, std::size_t vj) {
             w.wf->set_chunk_sizes(lp, jt, vj);
           }, py::arg("log_psi_chunk") = 4096, py::arg("jet_chunk") = 256, py::arg("vjp_chunk") = 256)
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

  py::class_<PyGpuLocalEnergy<T>, std::shared_ptr<PyGpuLocalEnergy<T>>>(m, ham_name.c_str())
      .def(py::init([](const SystemSpec& sys, const std::string& pp_type, const std::string& quad_rule,
                       std::shared_ptr<cuda::CudaContext> ctx, int device_id) {
             ham::HamiltonianOptions o;
             o.pp_type = pp_type;
             if (!quad_rule.empty()) o.pp_options.quad_rule = quad_rule;
             auto h = std::make_shared<PyGpuLocalEnergy<T>>();
             h->ctx = ensure_ctx(std::move(ctx), device_id);
             h->ham = std::make_unique<cuda::GpuLocalEnergy<T>>(sys, o);
             return h;
           }),
           py::arg("system"), py::arg("pp_type") = "", py::arg("quad_rule") = "",
           py::arg("ctx") = nullptr, py::arg("device_id") = 0)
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
               h.ham->eval_batch(*h.ctx, B, d_R.data(), jf, lp, seed, step, d_el.data());
               download_to_f64(*h.ctx, d_el, B, el.mutable_data());
             }
             return el;
           }, py::arg("wf"), py::arg("positions"), py::arg("seed") = 0, py::arg("step") = 0);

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
               d = s.sampler->step(*s.ctx, s.vram_batch, s.d_walkers.data(), s.state, lp, jf, seed,
                                   step_idx, should_adapt, reuse_cached_psi);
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
      .def("step", [](PyGpuSampler<T>& s, const PyGpuWavefunction<T>& w, F64Array walkers,
                      std::uint64_t seed, std::uint64_t step_idx) {
             const std::size_t D = s.sampler->system().coord_dim();
             core::MatrixView<double> W = as_mut_matrix(walkers, D);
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
               d = s.sampler->step(*s.ctx, B, s.d_walkers.data(), s.state, lp, jf, seed, step_idx,
                                   true, false);
               download_to_f64(*s.ctx, s.d_walkers, B * D, W.data());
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
  // Promote split Intel MKL shared libraries from Python's default `RTLD_LOCAL` to `RTLD_GLOBAL`
  // so `libmkl_core.so`'s internal `dlopen("libmkl_avx512.so")` resolves MKL service symbols.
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
      .def(py::init<std::vector<ham::GTOShell>, bool>(),
           py::arg("shells"), py::arg("cartesian") = false)
      .def_static("sto3g", &ham::AOBasis::sto3g, py::arg("system"), py::arg("cartesian") = false)
      .def_property_readonly("num_ao", &ham::AOBasis::num_ao)
      .def_property_readonly("num_shells", &ham::AOBasis::num_shells)
      .def_property_readonly("is_cartesian", &ham::AOBasis::is_cartesian)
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
               spec.restricted = false;
               spec.mo_coeff_beta.resize({static_cast<std::size_t>(mb.shape(0)), static_cast<std::size_t>(mb.shape(1))}, false);
               std::copy(mb.data(), mb.data() + mb.size(), spec.mo_coeff_beta.data());
             }
             return std::make_shared<ham::ScfWavefunction>(std::move(spec));
           }),
           py::arg("system"), py::arg("mo_coeff_alpha"), py::arg("mo_coeff_beta") = py::none(),
           "Hartree-Fock Slater determinant on the built-in STO-3G basis (PySCF 'sto-3g' AO order)")
      .def(py::init([](const SystemSpec& sys, const ham::AOBasis& basis, F64Array mo_alpha, py::object mo_beta) {
             ham::ScfSpec spec;
             spec.system = sys;
             spec.basis = basis;
             if (mo_alpha.ndim() != 2) throw std::invalid_argument("mo_coeff_alpha must be [nao, nmo]");
             spec.mo_coeff_alpha.resize({static_cast<std::size_t>(mo_alpha.shape(0)), static_cast<std::size_t>(mo_alpha.shape(1))}, false);
             std::copy(mo_alpha.data(), mo_alpha.data() + mo_alpha.size(), spec.mo_coeff_alpha.data());
             if (!mo_beta.is_none()) {
               F64Array mb = mo_beta.cast<F64Array>();
               spec.restricted = false;
               spec.mo_coeff_beta.resize({static_cast<std::size_t>(mb.shape(0)), static_cast<std::size_t>(mb.shape(1))}, false);
               std::copy(mb.data(), mb.data() + mb.size(), spec.mo_coeff_beta.data());
             }
             return std::make_shared<ham::ScfWavefunction>(std::move(spec));
           }),
           py::arg("system"), py::arg("basis"), py::arg("mo_coeff_alpha"), py::arg("mo_coeff_beta") = py::none());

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
  py::class_<ham::LocalEnergyEvaluator, std::shared_ptr<ham::LocalEnergyEvaluator>>(m, "LocalEnergyEvaluator")
      .def(py::init([](const SystemSpec& sys, const std::string& pp_type, const std::string& quad_rule,
                       const std::string& relativistic, const std::string& zora_potential,
                       double speed_of_light, bool spin_orbit, const std::string& so_screening,
                       int marginal_spin_max_electrons, int so_ecp_quad_points,
                       std::unordered_map<std::string, ham::SOECPAtomSpec> custom_so_ecp) {
             ham::HamiltonianOptions o;
             o.pp_type = pp_type;
             if (!quad_rule.empty()) o.pp_options.quad_rule = quad_rule;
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
           py::arg("relativistic") = "none", py::arg("zora_potential") = "nuclear",
           py::arg("speed_of_light") = ham::kSpeedOfLight, py::arg("spin_orbit") = false,
           py::arg("so_screening") = "none", py::arg("marginal_spin_max_electrons") = 8,
           py::arg("so_ecp_quad_points") = 26,
           py::arg("custom_so_ecp") = std::unordered_map<std::string, ham::SOECPAtomSpec>{})
      .def_property_readonly("effective_system", &ham::LocalEnergyEvaluator::effective_system, py::return_value_policy::copy)
      .def_property_readonly("nuclear_repulsion", &ham::LocalEnergyEvaluator::nuclear_repulsion)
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
                        : kernel == "single_electron" ? vmc::SamplerKernel::kSingleElectron
                        : kernel == "hybrid"          ? vmc::SamplerKernel::kHybrid
                                                      : throw std::invalid_argument("unknown kernel: " + kernel);
             c.steps = steps;
             c.scale.use_nuclear_scale = nuclear_scale;
             return vmc::QmcSampler(c);
           }),
           py::arg("kernel") = "rwmh", py::arg("steps") = 10, py::arg("nuclear_scale") = true)
      .def("step", [](const vmc::QmcSampler& s, const Wavefunction& wf, F64Array walkers, vmc::SamplerState& st,
                      std::uint64_t seed, std::uint64_t step) {
             core::MatrixView<double> W = as_mut_matrix(walkers, walker_width(wf));
             vmc::SamplerDiagnostics d;
             {
               py::gil_scoped_release nogil;
               d = s.step(wf, W, st, seed, step);
             }
             py::dict r;
             r["pmove"] = d.pmove;
             r["width"] = d.width;
             r["msjd"] = d.msjd;
             return r;
           }, py::arg("wf"), py::arg("walkers"), py::arg("state"), py::arg("seed") = 0, py::arg("step") = 0,
           "In-place MCMC step on a C-contiguous float64 walkers array [B, 3*N_e]");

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
           py::arg("num_params"), py::arg("lr") = 0.05, py::arg("lr_decay") = 1.0, py::arg("lr_delay") = 10000.0)
      .def("step", [](opt::AdamOptimizer& o, F64Array params, F64Array grad) {
        if (params.size() != grad.size()) throw std::invalid_argument("params/grad size mismatch");
        return opt_stats_dict(o.step(params.mutable_data(), grad.data(), static_cast<std::size_t>(params.size())));
      }, py::arg("params"), py::arg("grad"), "In-place Adam update of a float64 params array");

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
      .def("step", [](train::Trainer& t) {
        train::TrainStepStats s;
        { py::gil_scoped_release g; s = t.step(); }
        return step_stats_dict(s);
      })
      .def("run", [](train::Trainer& t, long long n) {
             std::vector<train::TrainStepStats> h;
             { py::gil_scoped_release g; h = t.run(n); }
             std::vector<double> e, v;
             for (const auto& s : h) { e.push_back(s.energy); v.push_back(s.variance); }
             py::dict d;
             d["energy"] = vec_to_np(e);
             d["variance"] = vec_to_np(v);
             return d;
           }, py::arg("num_steps") = -1)
      .def("evaluate_energy", [](train::Trainer& t) { py::gil_scoped_release g; return t.evaluate_energy(); })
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
             const auto mp = (p == cuda::CudaPrecision::kTf32) ? cuda::MatmulPrecision::kTensorTf32
                                                               : cuda::MatmulPrecision::kPedanticFp32;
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

  py::class_<cuda::CudaTrainerRunner>(m, "GpuTrainer")
      .def(py::init([](const opt::FermiNetConfig& cfg, const std::string& precision, int device_id,
                       std::uint64_t seed, bool verbose, bool write_outputs, int print_every) {
             cuda::GpuTrainerOptions o;
             o.seed = seed;
             o.device_id = device_id;
             o.precision = cuda::parse_cuda_precision(precision);
             o.verbose = verbose;
             o.write_outputs = write_outputs;
             o.print_every = print_every;
             return std::make_unique<cuda::CudaTrainerRunner>(cfg, o);
           }),
           py::arg("config"), py::arg("precision") = "fp32", py::arg("device_id") = 0,
           py::arg("seed") = 42, py::arg("verbose") = true, py::arg("write_outputs") = false,
           py::arg("print_every") = 10)
      .def("set_scf", [](cuda::CudaTrainerRunner& t, std::shared_ptr<ham::ScfWavefunction> scf) {
             t.set_scf_spec(scf->spec());
           }, py::arg("scf_wavefunction"))
      .def("set_spinor_ghf", &cuda::CudaTrainerRunner::set_spinor_ghf_spec, py::arg("ghf_spec"))
      .def("set_custom_so_ecp", &cuda::CudaTrainerRunner::set_custom_so_ecp_specs, py::arg("so_ecp_specs"))
      .def("initialize", [](cuda::CudaTrainerRunner& t) { py::gil_scoped_release g; t.initialize(); })
      .def("pretrain", [](cuda::CudaTrainerRunner& t, int iters) {
             vmc::PretrainHistory h;
             { py::gil_scoped_release g; h = t.pretrain(iters); }
             return h.losses;
           }, py::arg("iterations") = -1)
      .def("burn_in", [](cuda::CudaTrainerRunner& t, int steps) { py::gil_scoped_release g; t.burn_in(steps); },
           py::arg("steps") = -1)
      .def("step", [](cuda::CudaTrainerRunner& t) {
             train::TrainStepStats s;
             { py::gil_scoped_release g; s = t.step(); }
             return step_stats_dict(s);
           })
      .def("run", [](cuda::CudaTrainerRunner& t, long long n) {
             std::vector<train::TrainStepStats> h;
             { py::gil_scoped_release g; h = t.run(n); }
             std::vector<double> e, v, ms;
             for (const auto& s : h) {
               e.push_back(s.energy);
               v.push_back(s.variance);
               ms.push_back(s.step_time_ms);
             }
             py::dict d;
             d["energy"] = vec_to_np(e);
             d["variance"] = vec_to_np(v);
             d["step_time_ms"] = vec_to_np(ms);
             return d;
           }, py::arg("num_steps") = -1)
      .def("evaluate_energy", [](cuda::CudaTrainerRunner& t) { py::gil_scoped_release g; return t.evaluate_energy(); })
      .def("benchmark", [](cuda::CudaTrainerRunner& t, int iters) {
             train::BenchmarkReport r;
             { py::gil_scoped_release g; r = t.benchmark(iters); }
             return bench_report_dict(r);
           }, py::arg("iters") = 5)
      .def("save_checkpoint", &cuda::CudaTrainerRunner::save_checkpoint, py::arg("dir") = "")
      .def("restore_checkpoint", &cuda::CudaTrainerRunner::restore_checkpoint, py::arg("path"))
      .def_property_readonly("step_index", &cuda::CudaTrainerRunner::current_step)
      .def_property_readonly("num_params", &cuda::CudaTrainerRunner::num_params)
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
                      py::gil_scoped_release g;
                      t.upload_walkers(w.data(), static_cast<std::size_t>(w.size()));
                    })
      .def_property("params",
                    [](cuda::CudaTrainerRunner& t) {
                      std::vector<double> p;
                      { py::gil_scoped_release g; p = t.download_params(); }
                      return vec_to_np(p);
                    },
                    [](cuda::CudaTrainerRunner& t, F64Array p) {
                      py::gil_scoped_release g;
                      t.upload_params(p.data(), static_cast<std::size_t>(p.size()));
                    })
      .def_property("spins",
                    [](cuda::CudaTrainerRunner& t) {
                      core::Tensor<double> s;
                      { py::gil_scoped_release g; s = t.download_spins(); }
                      return tensor_to_np(s);
                    },
                    [](cuda::CudaTrainerRunner& t, F64Array s) {
                      py::gil_scoped_release g;
                      t.upload_spins(s.data(), static_cast<std::size_t>(s.size()));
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
