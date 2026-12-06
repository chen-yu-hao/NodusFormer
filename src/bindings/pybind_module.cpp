// Python bindings for ferminet_cpp (pybind11). All heavy CPU & CUDA calls release the GIL.
#include <pybind11/functional.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "ferminet/core/parallel.hpp"
#include "ferminet/ham/fde.hpp"
#include "ferminet/ham/gto.hpp"
#include "ferminet/ham/hamiltonian.hpp"
#include "ferminet/ham/scf.hpp"
#include "ferminet/net/ferminet.hpp"
#include "ferminet/net/psiformer.hpp"
#include "ferminet/opt/config.hpp"
#include "ferminet/opt/optimizers.hpp"
#include "ferminet/train/trainer.hpp"
#include "ferminet/vmc/loss.hpp"
#include "ferminet/vmc/samplers.hpp"

#ifdef FERMINET_HAS_CUDA_TRAIN
#include "ferminet/cuda/ham_vmc.hpp"
#include "ferminet/cuda/net.hpp"
#include "ferminet/cuda/opt.hpp"
#include "ferminet/cuda/runtime.hpp"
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
                       std::shared_ptr<cuda::CudaContext> ctx, int device_id,
                       std::optional<ham::FDEPotentialSpec> fde,
                       std::optional<std::unordered_map<std::string, ham::ECPAtomSpec>> custom_ecps,
                       std::optional<std::unordered_map<std::string, std::string>> pp_per_element) {
             ham::HamiltonianOptions o;
             o.pp_type = pp_type;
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
           py::arg("ctx") = nullptr, py::arg("device_id") = 0, py::arg("fde") = std::nullopt,
           py::arg("custom_ecps") = std::nullopt, py::arg("pp_per_element") = std::nullopt)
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
}

#endif  // FERMINET_HAS_CUDA_TRAIN

}  // namespace

PYBIND11_MODULE(ferminet_cpp, m) {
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

  // --------------------------------------------------------------------------- AOBasis & ScfWavefunction
  py::class_<ham::AOBasis>(m, "AOBasis")
      .def(py::init<bool>(), py::arg("cartesian") = false)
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
           "Evaluate AO basis values [N_pts, nao] at 3D Bohr coordinates [N_pts, 3]");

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
      .def(py::init([](const SystemSpec& sys, const ham::AOBasis& basis, F64Array mo_alpha, py::object mo_beta) {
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
             return std::make_shared<ham::ScfWavefunction>(std::move(spec));
           }),
           py::arg("system"), py::arg("basis"), py::arg("mo_coeff_alpha"), py::arg("mo_coeff_beta") = py::none(),
           "Slater determinant on an arbitrary PySCF AOBasis (supports supermolecule nao_super > nao_A for FDE pretraining)")
      .def_property_readonly("basis", &ham::ScfWavefunction::basis, py::return_value_policy::copy);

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

  // --------------------------------------------------------------------------- Hamiltonian
  py::class_<ham::LocalEnergyEvaluator, std::shared_ptr<ham::LocalEnergyEvaluator>>(m, "LocalEnergyEvaluator")
      .def(py::init([](const SystemSpec& sys, const std::string& pp_type, const std::string& quad_rule,
                       std::optional<ham::FDEPotentialSpec> fde,
                       std::optional<std::unordered_map<std::string, ham::ECPAtomSpec>> custom_ecps,
                       std::optional<std::unordered_map<std::string, std::string>> pp_per_element) {
             ham::HamiltonianOptions o;
             o.pp_type = pp_type;
             if (!quad_rule.empty()) o.pp_options.quad_rule = quad_rule;
             if (fde.has_value()) o.fde = std::move(fde);
             if (custom_ecps.has_value()) o.custom_ecp_specs = std::move(*custom_ecps);
             if (pp_per_element.has_value()) o.pp_per_element = std::move(*pp_per_element);
             return std::make_shared<ham::LocalEnergyEvaluator>(sys, o);
           }),
           py::arg("system"), py::arg("pp_type") = "", py::arg("quad_rule") = "", py::arg("fde") = std::nullopt,
           py::arg("custom_ecps") = std::nullopt, py::arg("pp_per_element") = std::nullopt)
      .def_property_readonly("effective_system", &ham::LocalEnergyEvaluator::effective_system, py::return_value_policy::copy)
      .def_property_readonly("nuclear_repulsion", &ham::LocalEnergyEvaluator::nuclear_repulsion)
      .def_property_readonly("has_nonlocal_ecp", &ham::LocalEnergyEvaluator::has_nonlocal_ecp)
      .def_property_readonly("has_fde", &ham::LocalEnergyEvaluator::has_fde)
      .def("update_fde", [](ham::LocalEnergyEvaluator& h, const ham::FDEPotentialSpec& fde) {
             py::gil_scoped_release nogil;
             h.update_fde(fde);
           }, py::arg("fde_spec"))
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
      .def_property_readonly("local_energies", [](cuda::CudaTrainerRunner& t) {
        std::vector<double> el;
        { py::gil_scoped_release g; el = t.download_local_energies(); }
        return vec_to_np(el);
      });
#endif
}
