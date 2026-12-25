#include "bindings_common.hpp"

#ifdef FERMINET_HAS_CUDA_TRAIN
#include "ferminet/cuda/trainer.hpp"
#endif

namespace ferminet::bindings {

#ifdef FERMINET_HAS_CUDA_TRAIN

namespace {

template <typename T>
void register_gpu_wf_precision(py::module_& m, const std::string& sfx) {
  const std::string wf_base_name = "GpuWavefunction" + sfx;
  const std::string fn_name = "GpuFermiNet" + sfx;
  const std::string ps_name = "GpuPsiformer" + sfx;
  const std::string nf_name = "GpuNodusFormer" + sfx;
  const std::string fnf_name = "GpuFirNodusFormer" + sfx;
  const std::string sp_wf_name = "GpuSpinorWavefunction" + sfx;

  py::class_<PyGpuWavefunction<T>, std::shared_ptr<PyGpuWavefunction<T>>>(m, wf_base_name.c_str())
      .def_property_readonly("num_params", [](const PyGpuWavefunction<T>& w) { return w.wf->num_params(); })
      .def_property_readonly("num_states", [](const PyGpuWavefunction<T>& w) { return w.wf->num_states(); })
      .def_property_readonly("full_det", [](const PyGpuWavefunction<T>& w) { return w.wf->full_det(); })
      .def_property_readonly("determinants", [](const PyGpuWavefunction<T>& w) { return w.wf->determinants(); })
      .def_property_readonly("system", [](const PyGpuWavefunction<T>& w) { return w.wf->system(); })
      .def_property_readonly("context", [](const PyGpuWavefunction<T>& w) { return w.ctx; })
      .def_property_readonly(
          "last_chunk_sizes",
          [](const PyGpuWavefunction<T>& w) {
            py::gil_scoped_release nogil;
            ScopedCudaContextLock lk(*w.ctx);
            return w.wf->last_chunk_sizes();
          },
          "Largest chunk used by forward, Jet, VJP and pretraining in the last call to each.")
      .def(
          "set_workspace_budget",
          [](PyGpuWavefunction<T>& w, std::size_t bytes) {
            py::gil_scoped_release nogil;
            ScopedCudaContextLock lk(*w.ctx);
            w.wf->set_workspace_budget(bytes);
          },
          py::arg("bytes"))
      .def(
          "set_chunk_sizes",
          [](PyGpuWavefunction<T>& w, std::size_t lp, std::size_t jt, std::size_t vj, std::size_t coord) {
            py::gil_scoped_release nogil;
            ScopedCudaContextLock lk(*w.ctx);
            w.wf->set_chunk_sizes(lp, jt, vj, coord);
          },
          py::arg("log_psi_chunk") = 4096, py::arg("jet_chunk") = 256, py::arg("vjp_chunk") = 256,
          py::arg("coordinate_chunk") = 0)
      .def("get_params",
           [](const PyGpuWavefunction<T>& w) {
             F64Array out(static_cast<py::ssize_t>(w.wf->num_params()));
             double* pout = out.mutable_data();
             {
               py::gil_scoped_release nogil;
               ScopedCudaContextLock lk(*w.ctx);
               w.wf->download_params(*w.ctx, pout);
             }
             return out;
           })
      .def("set_params",
           [](PyGpuWavefunction<T>& w, F64Array p) {
             if (static_cast<std::size_t>(p.size()) != w.wf->num_params()) {
               throw std::invalid_argument("param size mismatch");
             }
             const double* pin = p.data();
             py::gil_scoped_release nogil;
             ScopedCudaContextLock lk(*w.ctx);
             w.wf->upload_params(*w.ctx, pin);
           })
      .def(
          "log_psi",
          [](const PyGpuWavefunction<T>& w, F64Array pos) {
            const std::size_t D = w.wf->system().coord_dim();
            const core::ConstMatrixView X = as_matrix(pos, D);
            const std::size_t B = X.rows();
            F64Array sign(static_cast<py::ssize_t>(B)), logabs(static_cast<py::ssize_t>(B));
            const double* px = X.data();
            double* ps = sign.mutable_data();
            double* pl = logabs.mutable_data();
            {
              py::gil_scoped_release nogil;
              ScopedCudaContextLock lk(*w.ctx);
              cuda::DeviceBuffer<T> d_R(B * D), d_s(B), d_la(B);
              upload_from_f64(*w.ctx, px, B * D, d_R);
              w.wf->eval_log_psi_batch(*w.ctx, B, d_R.data(), d_s.data(), d_la.data());
              download_to_f64(*w.ctx, d_s, B, ps);
              download_to_f64(*w.ctx, d_la, B, pl);
            }
            return py::make_tuple(sign, logabs);
          },
          py::arg("positions"))
      .def(
          "val_grad",
          [](const PyGpuWavefunction<T>& w, F64Array pos) {
            const std::size_t D = w.wf->system().coord_dim();
            const core::ConstMatrixView X = as_matrix(pos, D);
            const std::size_t B = X.rows();
            F64Array sign(static_cast<py::ssize_t>(B)), logabs(static_cast<py::ssize_t>(B));
            F64Array grad({static_cast<py::ssize_t>(B), static_cast<py::ssize_t>(D)});
            const double* px = X.data();
            double* ps = sign.mutable_data();
            double* pl = logabs.mutable_data();
            double* pg = grad.mutable_data();
            {
              py::gil_scoped_release nogil;
              ScopedCudaContextLock lk(*w.ctx);
              cuda::DeviceBuffer<T> d_R(B * D), d_s(B), d_la(B), d_g(B * D);
              upload_from_f64(*w.ctx, px, B * D, d_R);
              w.wf->eval_val_grad_batch(*w.ctx, B, d_R.data(), d_s.data(), d_la.data(), d_g.data());
              download_to_f64(*w.ctx, d_s, B, ps);
              download_to_f64(*w.ctx, d_la, B, pl);
              download_to_f64(*w.ctx, d_g, B * D, pg);
            }
            return py::make_tuple(sign, logabs, grad);
          },
          py::arg("positions"))
      .def(
          "jet",
          [](const PyGpuWavefunction<T>& w, F64Array pos) {
            const std::size_t D = w.wf->system().coord_dim();
            const core::ConstMatrixView X = as_matrix(pos, D);
            const std::size_t B = X.rows();
            F64Array sign(static_cast<py::ssize_t>(B)), logabs(static_cast<py::ssize_t>(B)),
                lap(static_cast<py::ssize_t>(B));
            F64Array grad({static_cast<py::ssize_t>(B), static_cast<py::ssize_t>(D)});
            const double* px = X.data();
            double* ps = sign.mutable_data();
            double* pl = logabs.mutable_data();
            double* pg = grad.mutable_data();
            double* pz = lap.mutable_data();
            {
              py::gil_scoped_release nogil;
              ScopedCudaContextLock lk(*w.ctx);
              cuda::DeviceBuffer<T> d_R(B * D), d_s(B), d_la(B), d_g(B * D), d_lp(B);
              upload_from_f64(*w.ctx, px, B * D, d_R);
              w.wf->eval_jet_batch(*w.ctx, B, d_R.data(), d_s.data(), d_la.data(), d_g.data(), d_lp.data());
              download_to_f64(*w.ctx, d_s, B, ps);
              download_to_f64(*w.ctx, d_la, B, pl);
              download_to_f64(*w.ctx, d_g, B * D, pg);
              download_to_f64(*w.ctx, d_lp, B, pz);
            }
            return py::make_tuple(sign, logabs, grad, lap);
          },
          py::arg("positions"))
      .def(
          "param_grad",
          [](const PyGpuWavefunction<T>& w, F64Array pos, py::object weights, py::object return_scores) -> py::object {
            const std::size_t D = w.wf->system().coord_dim();
            const core::ConstMatrixView X = as_matrix(pos, D);
            const std::size_t B = X.rows();
            const std::size_t P = w.wf->num_params();
            const double* px = X.data();

            if (weights.is_none() && return_scores.is_none()) {
              F64Array scores({static_cast<py::ssize_t>(B), static_cast<py::ssize_t>(P)});
              double* ps = scores.mutable_data();
              {
                py::gil_scoped_release nogil;
                ScopedCudaContextLock lk(*w.ctx);
                cuda::DeviceBuffer<T> d_R(B * D), d_O(B * P);
                upload_from_f64(*w.ctx, px, B * D, d_R);
                w.wf->eval_param_grad_batch(*w.ctx, B, d_R.data(), nullptr, nullptr, d_O.data());
                download_to_f64(*w.ctx, d_O, B * P, ps);
              }
              return py::object(scores);
            }

            const bool want_scores = return_scores.is_none() ? false : return_scores.cast<bool>();
            const bool has_w = !weights.is_none();
            F64Array w_arr;
            const double* pw = nullptr;
            if (has_w) {
              w_arr = weights.cast<F64Array>();
              if (w_arr.ndim() != 1 || static_cast<std::size_t>(w_arr.size()) != B) {
                throw std::invalid_argument("weights must be a 1D array of length matching batch size B");
              }
              pw = w_arr.data();
            }

            F64Array grad(static_cast<py::ssize_t>(P));
            double* pg = grad.mutable_data();
            F64Array scores;
            double* ps = nullptr;
            if (want_scores) {
              scores = F64Array({static_cast<py::ssize_t>(B), static_cast<py::ssize_t>(P)});
              ps = scores.mutable_data();
            }
            {
              py::gil_scoped_release nogil;
              ScopedCudaContextLock lk(*w.ctx);
              cuda::DeviceBuffer<T> d_R(B * D), d_g(P), d_w, d_O;
              upload_from_f64(*w.ctx, px, B * D, d_R);
              if (has_w) {
                d_w.resize(B);
                upload_from_f64(*w.ctx, pw, B, d_w);
              }
              if (want_scores)
                d_O.resize(B * P);
              w.wf->eval_param_grad_batch(*w.ctx, B, d_R.data(), has_w ? d_w.data() : nullptr, d_g.data(),
                                          want_scores ? d_O.data() : nullptr);
              download_to_f64(*w.ctx, d_g, P, pg);
              if (want_scores)
                download_to_f64(*w.ctx, d_O, B * P, ps);
            }
            if (want_scores)
              return py::object(py::make_tuple(grad, scores));
            return py::object(grad);
          },
          py::arg("positions"), py::arg("weights") = py::none(), py::arg("return_scores") = py::none());

  py::class_<PyGpuFermiNet<T>, PyGpuWavefunction<T>, std::shared_ptr<PyGpuFermiNet<T>>>(m, fn_name.c_str())
      .def(py::init([](const net::FermiNetWavefunction& cpu_wf, std::shared_ptr<cuda::CudaContext> ctx, int device_id) {
             py::gil_scoped_release nogil;
             auto h = std::make_shared<PyGpuFermiNet<T>>();
             h->ctx = ensure_ctx(std::move(ctx), device_id);
             ScopedCudaContextLock lk(*h->ctx);
             h->wf = std::make_unique<cuda::GpuFermiNet<T>>(*h->ctx, cpu_wf);
             return h;
           }),
           py::arg("cpu_wf"), py::arg("ctx") = nullptr, py::arg("device_id") = 0)
      .def(py::init([](const SystemSpec& sys, std::vector<std::pair<int, int>> hidden_dims, int determinants,
                       bool full_det, const std::string& envelope, const std::string& jastrow, bool rescale_inputs,
                       std::uint64_t seed, std::shared_ptr<cuda::CudaContext> ctx, int device_id) {
             if (determinants < 0)
               throw std::invalid_argument("determinants must be >= 0");
             net::FermiNetConfig c;
             c.determinants = static_cast<std::size_t>(determinants);
             c.full_det = full_det;
             c.envelope.kind = parse_envelope(envelope);
             c.jastrow = parse_jastrow(jastrow);
             c.feature_layer.rescale_inputs = rescale_inputs;
             if (sys.pbc.enabled)
               c.feature_layer.kind = net::FeatureLayerKind::kPbc;
             c.hidden_dims.clear();
             for (auto& hd : hidden_dims) {
               if (hd.first < 0 || hd.second < 0)
                 throw std::invalid_argument("hidden_dims must be >= 0");
               c.hidden_dims.emplace_back(hd.first, hd.second);
             }
             py::gil_scoped_release nogil;
             auto h = std::make_shared<PyGpuFermiNet<T>>();
             h->ctx = ensure_ctx(std::move(ctx), device_id);
             ScopedCudaContextLock lk(*h->ctx);
             h->wf = std::make_unique<cuda::GpuFermiNet<T>>(*h->ctx, sys, std::move(c), seed);
             return h;
           }),
           py::arg("system"),
           py::arg("hidden_dims") = std::vector<std::pair<int, int>>{{256, 32}, {256, 32}, {256, 32}, {256, 32}},
           py::arg("determinants") = 16, py::arg("full_det") = true, py::arg("envelope") = "isotropic",
           py::arg("jastrow") = "none", py::arg("rescale_inputs") = false, py::arg("seed") = 42,
           py::arg("ctx") = nullptr, py::arg("device_id") = 0);

  py::class_<PyGpuLapNet<T>, PyGpuWavefunction<T>, std::shared_ptr<PyGpuLapNet<T>>>(
      m, (std::string("GpuLapNet") + sfx).c_str())
      .def(py::init([](const net::LapNetWavefunction& cpu_wf, std::shared_ptr<cuda::CudaContext> ctx, int device_id) {
             py::gil_scoped_release nogil;
             auto h = std::make_shared<PyGpuLapNet<T>>();
             h->ctx = ensure_ctx(std::move(ctx), device_id);
             ScopedCudaContextLock lk(*h->ctx);
             h->wf = std::make_unique<cuda::GpuLapNet<T>>(*h->ctx, cpu_wf);
             return h;
           }),
           py::arg("cpu_wf"), py::arg("ctx") = nullptr, py::arg("device_id") = 0);

  py::class_<PyGpuPsiformer<T>, PyGpuWavefunction<T>, std::shared_ptr<PyGpuPsiformer<T>>>(m, ps_name.c_str())
      .def(
          py::init([](const net::PsiformerWavefunction& cpu_wf, std::shared_ptr<cuda::CudaContext> ctx, int device_id) {
            py::gil_scoped_release nogil;
            auto h = std::make_shared<PyGpuPsiformer<T>>();
            h->ctx = ensure_ctx(std::move(ctx), device_id);
            ScopedCudaContextLock lk(*h->ctx);
            h->wf = std::make_unique<cuda::GpuPsiformer<T>>(*h->ctx, cpu_wf);
            return h;
          }),
          py::arg("cpu_wf"), py::arg("ctx") = nullptr, py::arg("device_id") = 0)
      .def(py::init([](const SystemSpec& sys, int num_layers, int num_heads, int heads_dim,
                       std::vector<int> mlp_hidden_dims, bool use_layer_norm, int determinants,
                       const std::string& envelope, const std::string& jastrow, bool rescale_inputs, std::uint64_t seed,
                       std::shared_ptr<cuda::CudaContext> ctx, int device_id) {
             if (num_layers < 0 || num_heads < 0 || heads_dim < 0 || determinants < 0) {
               throw std::invalid_argument("GpuPsiformer dims must be >= 0");
             }
             net::PsiformerConfig c;
             c.num_layers = static_cast<std::size_t>(num_layers);
             c.num_heads = static_cast<std::size_t>(num_heads);
             c.heads_dim = static_cast<std::size_t>(heads_dim);
             for (int d : mlp_hidden_dims) {
               if (d < 0)
                 throw std::invalid_argument("mlp_hidden_dims must be >= 0");
               c.mlp_hidden_dims.push_back(static_cast<std::size_t>(d));
             }
             c.use_layer_norm = use_layer_norm;
             c.determinants = static_cast<std::size_t>(determinants);
             c.envelope.kind = parse_envelope(envelope);
             c.jastrow = parse_jastrow(jastrow);
             c.feature_layer.rescale_inputs = rescale_inputs;
             if (sys.pbc.enabled)
               c.feature_layer.kind = net::FeatureLayerKind::kPbc;
             py::gil_scoped_release nogil;
             auto h = std::make_shared<PyGpuPsiformer<T>>();
             h->ctx = ensure_ctx(std::move(ctx), device_id);
             ScopedCudaContextLock lk(*h->ctx);
             h->wf = std::make_unique<cuda::GpuPsiformer<T>>(*h->ctx, sys, std::move(c), seed);
             return h;
           }),
           py::arg("system"), py::arg("num_layers") = 4, py::arg("num_heads") = 4, py::arg("heads_dim") = 64,
           py::arg("mlp_hidden_dims") = std::vector<int>{256}, py::arg("use_layer_norm") = true,
           py::arg("determinants") = 16, py::arg("envelope") = "isotropic", py::arg("jastrow") = "simple_ee",
           py::arg("rescale_inputs") = false, py::arg("seed") = 42, py::arg("ctx") = nullptr, py::arg("device_id") = 0);

  py::class_<PyGpuNodusFormer<T>, PyGpuWavefunction<T>, std::shared_ptr<PyGpuNodusFormer<T>>>(m, nf_name.c_str())
      .def(
          "set_spins",
          [](PyGpuNodusFormer<T>& w, std::vector<double> spins) {
            py::gil_scoped_release nogil;
            ScopedCudaContextLock lk(*w.ctx);
            static_cast<cuda::GpuNodusFormer<T>&>(*w.wf).set_spins(*w.ctx, std::move(spins));
          },
          py::arg("spins"))
      .def_property_readonly(
          "config",
          [](const PyGpuNodusFormer<T>& w) { return static_cast<const cuda::GpuNodusFormer<T>&>(*w.wf).config(); },
          py::return_value_policy::copy)
      .def(py::init(
               [](const net::NodusFormerWavefunction& cpu_wf, std::shared_ptr<cuda::CudaContext> ctx, int device_id) {
                 py::gil_scoped_release nogil;
                 auto h = std::make_shared<PyGpuNodusFormer<T>>();
                 h->ctx = ensure_ctx(std::move(ctx), device_id);
                 ScopedCudaContextLock lk(*h->ctx);
                 h->wf = std::make_unique<cuda::GpuNodusFormer<T>>(*h->ctx, cpu_wf);
                 return h;
               }),
           py::arg("cpu_wf"), py::arg("ctx") = nullptr, py::arg("device_id") = 0)
      .def(py::init([](const SystemSpec& sys, const net::NodusFormerConfig& cfg, std::uint64_t seed,
                       std::shared_ptr<cuda::CudaContext> ctx, int device_id) {
             net::NodusFormerConfig c = cfg;
             if (sys.pbc.enabled)
               c.feature_layer.kind = net::FeatureLayerKind::kPbc;
             py::gil_scoped_release nogil;
             auto h = std::make_shared<PyGpuNodusFormer<T>>();
             h->ctx = ensure_ctx(std::move(ctx), device_id);
             ScopedCudaContextLock lk(*h->ctx);
             h->wf = std::make_unique<cuda::GpuNodusFormer<T>>(*h->ctx, sys, std::move(c), seed);
             return h;
           }),
           py::arg("system"), py::arg("config"), py::arg("seed") = 42, py::arg("ctx") = nullptr,
           py::arg("device_id") = 0)
      .def(py::init([](const SystemSpec& sys, py::kwargs kwargs) {
             net::NodusFormerConfig c;
             std::uint64_t seed = 42ULL;
             std::shared_ptr<cuda::CudaContext> ctx;
             int device_id = 0;
             populate_nodusformer_config_from_kwargs(kwargs, c, seed, true, &ctx, &device_id);
             if (sys.pbc.enabled)
               c.feature_layer.kind = net::FeatureLayerKind::kPbc;
             py::gil_scoped_release nogil;
             auto h = std::make_shared<PyGpuNodusFormer<T>>();
             h->ctx = ensure_ctx(std::move(ctx), device_id);
             ScopedCudaContextLock lk(*h->ctx);
             h->wf = std::make_unique<cuda::GpuNodusFormer<T>>(*h->ctx, sys, std::move(c), seed);
             return h;
           }),
           py::arg("system"));

  py::class_<PyGpuFirNodusFormer<T>, PyGpuWavefunction<T>, std::shared_ptr<PyGpuFirNodusFormer<T>>>(m, fnf_name.c_str())
      .def(
          "set_spins",
          [](PyGpuFirNodusFormer<T>& w, std::vector<double> spins) {
            py::gil_scoped_release nogil;
            ScopedCudaContextLock lk(*w.ctx);
            static_cast<cuda::GpuFirNodusFormer<T>&>(*w.wf).set_spins(*w.ctx, std::move(spins));
          },
          py::arg("spins"))
      .def_property_readonly(
          "spins",
          [](const PyGpuFirNodusFormer<T>& w) { return static_cast<const cuda::GpuFirNodusFormer<T>&>(*w.wf).spins(); })
      .def_property_readonly("config",
                             [](const PyGpuFirNodusFormer<T>& w) {
                               return static_cast<const cuda::GpuFirNodusFormer<T>&>(*w.wf).config();
                             })
      .def_property_readonly("ee_neighbor_cap",
                             [](const PyGpuFirNodusFormer<T>& w) {
                               return static_cast<const cuda::GpuFirNodusFormer<T>&>(*w.wf).ee_neighbor_cap();
                             })
      .def_property_readonly("en_neighbor_cap",
                             [](const PyGpuFirNodusFormer<T>& w) {
                               return static_cast<const cuda::GpuFirNodusFormer<T>&>(*w.wf).en_neighbor_cap();
                             })
      .def_property_readonly("overflow_fallback_count",
                             [](const PyGpuFirNodusFormer<T>& w) {
                               py::gil_scoped_release nogil;
                               ScopedCudaContextLock lk(*w.ctx);
                               return static_cast<const cuda::GpuFirNodusFormer<T>&>(*w.wf).overflow_fallback_count();
                             })
      .def("reset_overflow_fallback_count",
           [](const PyGpuFirNodusFormer<T>& w) {
             py::gil_scoped_release nogil;
             ScopedCudaContextLock lk(*w.ctx);
             static_cast<const cuda::GpuFirNodusFormer<T>&>(*w.wf).reset_overflow_fallback_count();
           })
      .def(py::init([](const net::FirNodusFormerWavefunction& cpu_wf, std::shared_ptr<cuda::CudaContext> ctx,
                       int device_id) {
             py::gil_scoped_release nogil;
             auto h = std::make_shared<PyGpuFirNodusFormer<T>>();
             h->ctx = ensure_ctx(std::move(ctx), device_id);
             ScopedCudaContextLock lk(*h->ctx);
             h->wf = std::make_unique<cuda::GpuFirNodusFormer<T>>(*h->ctx, cpu_wf);
             return h;
           }),
           py::arg("cpu_wf"), py::arg("ctx") = nullptr, py::arg("device_id") = 0)
      .def(py::init([](const SystemSpec& sys, const net::FirNodusFormerConfig& cfg, std::uint64_t seed,
                       std::shared_ptr<cuda::CudaContext> ctx, int device_id) {
             py::gil_scoped_release nogil;
             auto h = std::make_shared<PyGpuFirNodusFormer<T>>();
             h->ctx = ensure_ctx(std::move(ctx), device_id);
             ScopedCudaContextLock lk(*h->ctx);
             h->wf = std::make_unique<cuda::GpuFirNodusFormer<T>>(*h->ctx, sys, cfg, seed);
             return h;
           }),
           py::arg("system"), py::arg("config"), py::arg("seed") = 42, py::arg("ctx") = nullptr,
           py::arg("device_id") = 0)
      .def(py::init([](const SystemSpec& sys, int num_layers, int embed_dim, int num_heads, int heads_dim, int qk_dim,
                       std::vector<int> mlp_hidden_dims, std::optional<std::vector<std::size_t>> dense_steps,
                       bool use_layer_norm, int lowrank_rank, bool use_neural_pair_jastrow, int pair_jastrow_ctx_dim,
                       int pair_jastrow_hidden_dim, double pair_jastrow_scale, double pair_jastrow_r0, double ee_cutoff,
                       double en_cutoff, double envelope_cutoff, double jastrow_cutoff, int max_ee_neighbors,
                       int max_en_neighbors, bool use_register_jastrow, int num_registers, int register_dim,
                       int register_mlp_dim, int determinants, bool bias_orbitals, const std::string& envelope,
                       const std::string& jastrow, bool rescale_inputs, bool zora_features, int states,
                       std::uint64_t seed, std::shared_ptr<cuda::CudaContext> ctx, int device_id) {
             if (num_layers < 0 || embed_dim < 0 || num_heads < 0 || heads_dim < 0 || qk_dim < 0 || lowrank_rank < 0 ||
                 pair_jastrow_ctx_dim < 0 || pair_jastrow_hidden_dim < 0 || max_ee_neighbors < 0 ||
                 max_en_neighbors < 0 || num_registers < 0 || register_dim < 0 || register_mlp_dim < 0 ||
                 determinants < 0 || states < 0) {
               throw std::invalid_argument("GpuFirNodusFormer dimensions/counts must be >= 0");
             }
             for (int d : mlp_hidden_dims) {
               if (d < 0) {
                 throw std::invalid_argument("mlp_hidden_dims entries must be >= 0");
               }
             }
             net::FirNodusFormerConfig c;
             c.num_layers = static_cast<std::size_t>(num_layers);
             c.embed_dim = static_cast<std::size_t>(embed_dim);
             c.num_heads = static_cast<std::size_t>(num_heads);
             c.heads_dim = static_cast<std::size_t>(heads_dim);
             c.qk_dim = static_cast<std::size_t>(qk_dim);
             c.mlp_hidden_dims.clear();
             c.mlp_hidden_dims.reserve(mlp_hidden_dims.size());
             for (int d : mlp_hidden_dims) {
               c.mlp_hidden_dims.push_back(static_cast<std::size_t>(d));
             }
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
             py::gil_scoped_release nogil;
             auto h = std::make_shared<PyGpuFirNodusFormer<T>>();
             h->ctx = ensure_ctx(std::move(ctx), device_id);
             ScopedCudaContextLock lk(*h->ctx);
             h->wf = std::make_unique<cuda::GpuFirNodusFormer<T>>(*h->ctx, sys, std::move(c), seed);
             return h;
           }),
           py::arg("system"), py::arg("num_layers") = 4, py::arg("embed_dim") = 256, py::arg("num_heads") = 4,
           py::arg("heads_dim") = 16, py::arg("qk_dim") = 8, py::arg("mlp_hidden_dims") = std::vector<int>{256},
           py::arg("dense_steps") = py::none(), py::arg("use_layer_norm") = true, py::arg("lowrank_rank") = 16,
           py::arg("use_neural_pair_jastrow") = true, py::arg("pair_jastrow_ctx_dim") = 16,
           py::arg("pair_jastrow_hidden_dim") = 48, py::arg("pair_jastrow_scale") = 0.2,
           py::arg("pair_jastrow_r0") = 3.5, py::arg("ee_cutoff") = 5.0, py::arg("en_cutoff") = 20.0,
           py::arg("envelope_cutoff") = 0.0, py::arg("jastrow_cutoff") = 0.0, py::arg("max_ee_neighbors") = 64,
           py::arg("max_en_neighbors") = 64, py::arg("use_register_jastrow") = true, py::arg("num_registers") = 16,
           py::arg("register_dim") = 16, py::arg("register_mlp_dim") = 128, py::arg("determinants") = 16,
           py::arg("bias_orbitals") = false, py::arg("envelope") = "isotropic", py::arg("jastrow") = "simple_ee",
           py::arg("rescale_inputs") = true, py::arg("zora_features") = false, py::arg("states") = 0,
           py::arg("seed") = 42, py::arg("ctx") = nullptr, py::arg("device_id") = 0);

  py::class_<PyGpuSpinorWavefunction<T>, PyGpuWavefunction<T>, std::shared_ptr<PyGpuSpinorWavefunction<T>>>(
      m, sp_wf_name.c_str())
      .def(py::init([](const net::SpinorWavefunction& cpu_wf, std::shared_ptr<cuda::CudaContext> ctx, int device_id) {
             py::gil_scoped_release nogil;
             auto h = std::make_shared<PyGpuSpinorWavefunction<T>>();
             h->ctx = ensure_ctx(std::move(ctx), device_id);
             ScopedCudaContextLock lk(*h->ctx);
             auto g = std::make_unique<cuda::GpuSpinorWavefunction<T>>(*h->ctx, cpu_wf);
             h->spinor = g.get();
             h->wf = std::move(g);
             return h;
           }),
           py::arg("cpu_wf"), py::arg("ctx") = nullptr, py::arg("device_id") = 0)
      .def(
          "log_psi_with_spins",
          [](const PyGpuSpinorWavefunction<T>& w, F64Array pos, F64Array spins) {
            const std::size_t D = w.spinor->system().coord_dim();
            const std::size_t ne = w.spinor->system().num_electrons();
            const core::ConstMatrixView X = as_matrix(pos, D);
            const core::ConstMatrixView S = as_matrix(spins, ne);
            const std::size_t B = X.rows();
            if (S.rows() != B)
              throw std::invalid_argument("spins batch size mismatch");
            F64Array ph(static_cast<py::ssize_t>(B)), la(static_cast<py::ssize_t>(B));
            const double* px = X.data();
            const double* ps_in = S.data();
            double* pph = ph.mutable_data();
            double* pla = la.mutable_data();
            {
              py::gil_scoped_release nogil;
              ScopedCudaContextLock lk(*w.ctx);
              cuda::DeviceBuffer<T> d_R(B * D);
              cuda::DeviceBuffer<double> d_S(B * ne), d_ph(B), d_la(B);
              upload_from_f64(*w.ctx, px, B * D, d_R);
              upload_from_f64(*w.ctx, ps_in, B * ne, d_S);
              w.spinor->eval_log_psi_with_spins_fp64_batch(*w.ctx, B, d_R.data(), d_S.data(), d_ph.data(), d_la.data());
              download_to_f64(*w.ctx, d_ph, B, pph);
              download_to_f64(*w.ctx, d_la, B, pla);
            }
            return py::make_tuple(ph, la);
          },
          py::arg("positions"), py::arg("spins"))
      .def(
          "jet_with_spins",
          [](const PyGpuSpinorWavefunction<T>& w, F64Array pos, F64Array spins) {
            const std::size_t D = w.spinor->system().coord_dim();
            const std::size_t ne = w.spinor->system().num_electrons();
            const core::ConstMatrixView X = as_matrix(pos, D);
            const core::ConstMatrixView S = as_matrix(spins, ne);
            const std::size_t B = X.rows();
            if (S.rows() != B)
              throw std::invalid_argument("spins batch size mismatch");
            F64Array ph(static_cast<py::ssize_t>(B)), la(static_cast<py::ssize_t>(B)), lr(static_cast<py::ssize_t>(B)),
                li(static_cast<py::ssize_t>(B));
            F64Array gr({static_cast<py::ssize_t>(B), static_cast<py::ssize_t>(D)}),
                gi({static_cast<py::ssize_t>(B), static_cast<py::ssize_t>(D)});
            const double* px = X.data();
            const double* ps_in = S.data();
            double* pph = ph.mutable_data();
            double* pla = la.mutable_data();
            double* pgr = gr.mutable_data();
            double* pgi = gi.mutable_data();
            double* plr = lr.mutable_data();
            double* pli = li.mutable_data();
            {
              py::gil_scoped_release nogil;
              ScopedCudaContextLock lk(*w.ctx);
              cuda::DeviceBuffer<T> d_R(B * D);
              cuda::DeviceBuffer<double> d_S(B * ne), d_ph(B), d_la(B), d_gr(B * D), d_gi(B * D), d_lr(B), d_li(B);
              upload_from_f64(*w.ctx, px, B * D, d_R);
              upload_from_f64(*w.ctx, ps_in, B * ne, d_S);
              w.spinor->eval_jet_with_spins_fp64_batch(*w.ctx, B, d_R.data(), d_S.data(), d_ph.data(), d_la.data(),
                                                       d_gr.data(), d_gi.data(), d_lr.data(), d_li.data());
              d_ph.download(pph, B, w.ctx->stream());
              d_la.download(pla, B, w.ctx->stream());
              d_gr.download(pgr, B * D, w.ctx->stream());
              d_gi.download(pgi, B * D, w.ctx->stream());
              d_lr.download(plr, B, w.ctx->stream());
              d_li.download(pli, B, w.ctx->stream());
              w.ctx->synchronize();
            }
            return py::make_tuple(ph, la, gr, gi, lr, li);
          },
          py::arg("positions"), py::arg("spins"))
      .def(
          "param_grad_complex",
          [](const PyGpuSpinorWavefunction<T>& w, F64Array pos, F64Array spins) {
            const std::size_t D = w.spinor->system().coord_dim();
            const std::size_t ne = w.spinor->system().num_electrons();
            const std::size_t P = w.spinor->num_params();
            const core::ConstMatrixView X = as_matrix(pos, D);
            const core::ConstMatrixView S = as_matrix(spins, ne);
            const std::size_t B = X.rows();
            if (S.rows() != B)
              throw std::invalid_argument("spins batch size mismatch");
            F64Array ore({static_cast<py::ssize_t>(B), static_cast<py::ssize_t>(P)}),
                oim({static_cast<py::ssize_t>(B), static_cast<py::ssize_t>(P)});
            const double* px = X.data();
            const double* ps_in = S.data();
            double* pore = ore.mutable_data();
            double* poim = oim.mutable_data();
            {
              py::gil_scoped_release nogil;
              ScopedCudaContextLock lk(*w.ctx);
              cuda::DeviceBuffer<T> d_R(B * D), d_Or(B * P), d_Oi(B * P);
              cuda::DeviceBuffer<double> d_S(B * ne);
              upload_from_f64(*w.ctx, px, B * D, d_R);
              upload_from_f64(*w.ctx, ps_in, B * ne, d_S);
              w.spinor->eval_param_grad_complex_batch(*w.ctx, B, d_R.data(), d_S.data(), nullptr, nullptr, nullptr,
                                                      d_Or.matrix_view(B, P), d_Oi.matrix_view(B, P));
              download_to_f64(*w.ctx, d_Or, B * P, pore);
              download_to_f64(*w.ctx, d_Oi, B * P, poim);
            }
            return py::make_tuple(ore, oim);
          },
          py::arg("positions"), py::arg("spins"));
}

}  // namespace

void bind_cuda_wf(py::module_& m) {
  py::class_<cuda::CudaContext, std::shared_ptr<cuda::CudaContext>>(m, "CudaContext")
      .def(py::init([](int device_id, std::size_t arena_mb, const std::string& precision) {
             if (arena_mb > ((std::numeric_limits<std::size_t>::max)() >> 20)) {
               throw std::invalid_argument("arena_mb is too large");
             }
             const auto p = cuda::parse_cuda_precision(precision);
             const auto mp = (p == cuda::CudaPrecision::kTf32)           ? cuda::MatmulPrecision::kTensorTf32
                             : (p == cuda::CudaPrecision::kPedanticFp32) ? cuda::MatmulPrecision::kPedanticFp32
                                                                         : cuda::MatmulPrecision::kDefaultFp32;
             py::gil_scoped_release nogil;
             return std::make_shared<cuda::CudaContext>(device_id, arena_mb << 20, mp);
           }),
           py::arg("device_id") = 0, py::arg("arena_mb") = 256, py::arg("precision") = "fp32")
      .def("synchronize",
           [](const cuda::CudaContext& c) {
             py::gil_scoped_release g;
             ScopedCudaContextLock lk(c);
             c.synchronize();
           })
      .def_property_readonly("device_id", &cuda::CudaContext::device_id)
      .def_property_readonly("device_name", [](const cuda::CudaContext& c) { return c.props().name; })
      .def("vram_gb", [](const cuda::CudaContext& c) {
        std::pair<std::size_t, std::size_t> mem;
        {
          py::gil_scoped_release g;
          ScopedCudaContextLock lk(c);
          mem = c.free_and_total_vram();
        }
        constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;
        return py::make_tuple(static_cast<double>(mem.first) / kGiB, static_cast<double>(mem.second) / kGiB);
      });

  register_gpu_wf_precision<float>(m, "F32");
  register_gpu_wf_precision<double>(m, "F64");
}

#else

void bind_cuda_wf(py::module_&) {}

#endif  // FERMINET_HAS_CUDA_TRAIN

}  // namespace ferminet::bindings
