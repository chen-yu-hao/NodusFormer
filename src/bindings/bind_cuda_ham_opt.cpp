#include "bindings_common.hpp"

namespace ferminet::bindings {

#ifdef FERMINET_HAS_CUDA_TRAIN

namespace {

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
  std::size_t num_params = 0;
  std::vector<ParamBlockMeta> blocks_sig;
};

template <typename T>
struct PyGpuKfacOptimizer {
  std::shared_ptr<cuda::CudaContext> ctx;
  std::unique_ptr<cuda::opt::GpuKfacOptimizer<T>> opt;
  cuda::GpuLossClipper<T> clipper;
  cuda::DeviceKfacStats<T> stats;
  cuda::DeviceBuffer<T> d_grad;
  cuda::DeviceBuffer<T> d_weights;
  std::size_t num_params = 0;
  std::vector<ParamBlockMeta> blocks_sig;
};

template <typename T>
void register_gpu_ham_opt_precision(py::module_& m, const std::string& sfx) {
  const std::string ham_name = "GpuLocalEnergy" + sfx;
  const std::string ch_name = "GpuCoreHoleProjector" + sfx;
  const std::string samp_name = "GpuSampler" + sfx;
  const std::string spr_name = "GpuSpringOptimizer" + sfx;
  const std::string kf_name = "GpuKfacOptimizer" + sfx;
  const std::string rel_eng_name = "GpuRelativisticEngine" + sfx;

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
             py::gil_scoped_release nogil;
             auto h = std::make_shared<PyGpuLocalEnergy<T>>();
             h->ctx = ensure_ctx(std::move(ctx), device_id);
             ScopedCudaContextLock lk(*h->ctx);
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
             py::gil_scoped_release nogil;
             auto h = std::make_shared<PyGpuLocalEnergy<T>>();
             h->ctx = ensure_ctx(std::move(ctx), device_id);
             ScopedCudaContextLock lk(*h->ctx);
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
             ScopedCudaContextLock lk(*h.ctx);
             h.ham->update_fde(*h.ctx, fde);
           }, py::arg("fde_spec"))
      .def("eval_fde", [](const PyGpuLocalEnergy<T>& h, F64Array pos,
                          bool include_const_energy, int n_alpha) {
             const std::size_t D = h.ham->coord_dim();
             const core::ConstMatrixView X = as_matrix(pos, D);
             const std::size_t B = X.rows();
             F64Array out(static_cast<py::ssize_t>(B));
             const double* px = X.data();
             double* po = out.mutable_data();
             if (B > 0) {
               py::gil_scoped_release nogil;
               ScopedCudaContextLock lk(*h.ctx);
               cuda::DeviceBuffer<T> d_R(B * D), d_v(B);
               upload_from_f64(*h.ctx, px, B * D, d_R);
               h.ham->eval_fde_batch(*h.ctx, B, d_R.data(), d_v.data(), include_const_energy, n_alpha);
               download_to_f64(*h.ctx, d_v, B, po);
             }
             return out;
           }, py::arg("positions"), py::arg("include_const_energy") = false, py::arg("n_alpha") = -1)
      .def("local_energy", [](const PyGpuLocalEnergy<T>& h, const PyGpuWavefunction<T>& w, F64Array pos,
                              std::uint64_t seed, std::uint64_t step) {
             check_same_cuda_device(*h.ctx, *w.ctx, "GpuLocalEnergy.local_energy");
             if (h.ham->coord_dim() != w.wf->system().coord_dim() ||
                 h.ham->num_electrons() != w.wf->system().num_electrons()) {
               throw std::invalid_argument("GpuLocalEnergy.local_energy: system/coord_dim mismatch with wavefunction");
             }
             const std::size_t D = h.ham->coord_dim();
             const core::ConstMatrixView X = as_matrix(pos, D);
             const std::size_t B = X.rows();
             F64Array el(static_cast<py::ssize_t>(B));
             const double* px = X.data();
             double* pel = el.mutable_data();
             {
               py::gil_scoped_release nogil;
               std::unique_lock<std::recursive_mutex> lk_h, lk_w;
               lock_two_contexts_and_bind(*h.ctx, *w.ctx, lk_h, lk_w);
               if (h.ctx.get() != w.ctx.get()) w.ctx->synchronize();
               cuda::DeviceBuffer<T> d_R(B * D), d_el(B);
               upload_from_f64(*h.ctx, px, B * D, d_R);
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
               download_to_f64(*h.ctx, d_el, B, pel);
             }
             return el;
           }, py::arg("wf"), py::arg("positions"), py::arg("seed") = 0, py::arg("step") = 0);

  py::class_<PyGpuCoreHoleProjector<T>, std::shared_ptr<PyGpuCoreHoleProjector<T>>>(m, ch_name.c_str())
      .def(py::init([](const SystemSpec& sys, const ham::CoreOrbitalSpec& orbital,
                       const ham::CoreHoleOptions& opts, std::shared_ptr<cuda::CudaContext> ctx,
                       int device_id, std::size_t max_quad_batch) {
             py::gil_scoped_release nogil;
             auto h = std::make_shared<PyGpuCoreHoleProjector<T>>();
             h->ctx = ensure_ctx(std::move(ctx), device_id);
             ScopedCudaContextLock lk(*h->ctx);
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
             check_same_cuda_device(*h.ctx, *w.ctx, "GpuCoreHoleProjector.eval_batch");
             if (h.proj->system().coord_dim() != w.wf->system().coord_dim() ||
                 h.proj->system().num_electrons() != w.wf->system().num_electrons()) {
               throw std::invalid_argument("GpuCoreHoleProjector.eval_batch: system/coord_dim mismatch");
             }
             const std::size_t D = h.proj->system().coord_dim();
             const core::ConstMatrixView X = as_matrix(pos, D);
             const std::size_t B = X.rows();
             F64Array n_local(static_cast<py::ssize_t>(B));
             F64Array max_excl(static_cast<py::ssize_t>(B));
             const double* px = X.data();
             double* pn = n_local.mutable_data();
             double* pm = max_excl.mutable_data();
             std::vector<double> rot_host;
             bool has_rot = false;
             if (!fixed_rotations.is_none()) {
               F64Array rot_arr = fixed_rotations.cast<F64Array>();
               const std::size_t expected =
                   B * static_cast<std::size_t>(h.proj->n_eval_electrons()) *
                   static_cast<std::size_t>(h.proj->options().num_radial) * 9ULL;
               if (static_cast<std::size_t>(rot_arr.size()) != expected) {
                 throw std::invalid_argument("GpuCoreHoleProjector.eval_batch: fixed_rotations size mismatch");
               }
               rot_host.assign(rot_arr.data(), rot_arr.data() + expected);
               has_rot = true;
             }
             {
               py::gil_scoped_release nogil;
               std::unique_lock<std::recursive_mutex> lk_h, lk_w;
               lock_two_contexts_and_bind(*h.ctx, *w.ctx, lk_h, lk_w);
               if (h.ctx.get() != w.ctx.get()) w.ctx->synchronize();
               cuda::DeviceBuffer<T> d_R(B * D);
               cuda::DeviceBuffer<double> d_n(B), d_excl(B), d_rot;
               upload_from_f64(*h.ctx, px, B * D, d_R);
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
               d_n.download(pn, B, h.ctx->stream());
               d_excl.download(pm, B, h.ctx->stream());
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
             py::gil_scoped_release nogil;
             auto s = std::make_shared<PyGpuSampler<T>>();
             s->ctx = ensure_ctx(std::move(ctx), device_id);
             ScopedCudaContextLock lk(*s->ctx);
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
             const double* px = X.data();
             py::gil_scoped_release nogil;
             ScopedCudaContextLock lk(*s.ctx);
             s.vram_batch = B;
             s.state.init(B, D, s.default_width, 0.0, s.sampler->effective_target_pmove());
             s.d_walkers.resize(B * D);
             upload_from_f64(*s.ctx, px, B * D, s.d_walkers);
           }, py::arg("walkers"))
      .def("step_vram", [](PyGpuSampler<T>& s, const PyGpuWavefunction<T>& w, std::uint64_t seed,
                           std::uint64_t step_idx, bool should_adapt, bool reuse_cached_psi) {
             check_same_cuda_device(*s.ctx, *w.ctx, "GpuSampler.step_vram");
             if (s.sampler->system().coord_dim() != w.wf->system().coord_dim()) {
               throw std::invalid_argument("GpuSampler.step_vram: coord_dim mismatch with wavefunction");
             }
             if (s.vram_batch == 0) throw std::logic_error("call init_vram_walkers first");
             vmc::SamplerDiagnostics d;
             {
               py::gil_scoped_release nogil;
               std::unique_lock<std::recursive_mutex> lk_s, lk_w;
               lock_two_contexts_and_bind(*s.ctx, *w.ctx, lk_s, lk_w);
               if (s.ctx.get() != w.ctx.get()) w.ctx->synchronize();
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
             double* po = out.mutable_data();
             if (s.vram_batch > 0) {
               py::gil_scoped_release nogil;
               ScopedCudaContextLock lk(*s.ctx);
               download_to_f64(*s.ctx, s.d_walkers, s.vram_batch * D, po);
             }
             return out;
           })
      .def("step", [](PyGpuSampler<T>& s, const PyGpuWavefunction<T>& w, py::array walkers,
                      std::uint64_t seed, std::uint64_t step_idx) {
             check_same_cuda_device(*s.ctx, *w.ctx, "GpuSampler.step");
             if (s.sampler->system().coord_dim() != w.wf->system().coord_dim()) {
               throw std::invalid_argument("GpuSampler.step: coord_dim mismatch with wavefunction");
             }
             const std::size_t D = s.sampler->system().coord_dim();
             InplaceWalkerBuffer wbuf(walkers, D);
             core::MatrixView<double> W = wbuf.view();
             const std::size_t B = W.rows();
             vmc::SamplerDiagnostics d;
             {
               py::gil_scoped_release nogil;
               std::unique_lock<std::recursive_mutex> lk_s, lk_w;
               lock_two_contexts_and_bind(*s.ctx, *w.ctx, lk_s, lk_w);
               if (s.ctx.get() != w.ctx.get()) w.ctx->synchronize();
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
             py::gil_scoped_release nogil;
             ScopedCudaContextLock lk(*w.ctx);
             auto h = std::make_shared<PyGpuSpringOptimizer<T>>();
             h->ctx = w.ctx;
             h->num_params = w.wf->num_params();
             h->blocks_sig = w.wf->param_blocks();
             h->clipper = cuda::GpuLossClipper<T>(lc);
             h->opt = std::make_unique<cuda::opt::GpuSpringOptimizer<T>>(c, h->blocks_sig);
             h->opt->init(*h->ctx, h->num_params, w.wf->d_params());
             h->ctx->synchronize();
             return h;
           }),
           py::arg("wf"), py::arg("lr") = 0.05, py::arg("damping") = 1e-3, py::arg("momentum") = 0.99,
           py::arg("norm_constraint") = 1e-3, py::arg("clip_local_energy") = 5.0,
           py::arg("clip_median") = true)
      .def("step", [](PyGpuSpringOptimizer<T>& o, PyGpuWavefunction<T>& w, F64Array walkers, F64Array local_energy) {
             check_same_cuda_device(*o.ctx, *w.ctx, "GpuSpringOptimizer.step");
             if (w.wf->num_params() != o.num_params || !param_blocks_equal(w.wf->param_blocks(), o.blocks_sig)) {
               throw std::invalid_argument("GpuSpringOptimizer.step: wavefunction parameters/blocks mismatch");
             }
             const std::size_t D = w.wf->system().coord_dim();
             const core::ConstMatrixView X = as_matrix(walkers, D);
             const std::size_t B = X.rows();
             const std::size_t P = w.wf->num_params();
             if (local_energy.ndim() != 1 || static_cast<std::size_t>(local_energy.size()) != B) {
               throw std::invalid_argument("GpuSpringOptimizer.step: local_energy must be 1D with length B");
             }
             const double* px = X.data();
             const double* pe = local_energy.data();
             opt::OptimizerStepStats st;
             {
               py::gil_scoped_release nogil;
               std::unique_lock<std::recursive_mutex> lk_o, lk_w;
               lock_two_contexts_and_bind(*o.ctx, *w.ctx, lk_o, lk_w);
               if (o.ctx.get() != w.ctx.get()) w.ctx->synchronize();
               cuda::DeviceBuffer<T> d_R(B * D), d_el(B);
               upload_from_f64(*o.ctx, px, B * D, d_R);
               upload_from_f64(*o.ctx, pe, B, d_el);
               const T* d_ones = o.ctx->template ones_ptr<T>(B);
               o.d_eps_bar.resize(B);
               const auto ls = o.clipper.clip_and_weight(*o.ctx, B, d_el.data(), nullptr, o.d_eps_bar.data());
               o.d_O.resize(B * P);
               w.wf->eval_param_grad_batch(*o.ctx, B, d_R.data(), nullptr, nullptr, o.d_O.data());
               st = o.opt->step_from_centered_energy_inplace(
                   *o.ctx, w.wf->d_params(), o.d_O.matrix_view(B, P), o.d_eps_bar.data(),
                   ls.energy_mean, ls.energy_var, d_ones);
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
             py::gil_scoped_release nogil;
             ScopedCudaContextLock lk(*w.ctx);
             auto h = std::make_shared<PyGpuKfacOptimizer<T>>();
             h->ctx = w.ctx;
             h->num_params = w.wf->num_params();
             h->blocks_sig = w.wf->param_blocks();
             h->clipper = cuda::GpuLossClipper<T>(lc);
             h->stats.init(h->blocks_sig);
             h->d_grad.resize(h->num_params);
             h->opt = std::make_unique<cuda::opt::GpuKfacOptimizer<T>>(
                 c, h->blocks_sig, h->num_params, h->ctx.get());
             h->ctx->synchronize();
             return h;
           }),
           py::arg("wf"), py::arg("lr") = 0.05, py::arg("damping") = 1e-3,
           py::arg("norm_constraint") = 1e-3, py::arg("clip_local_energy") = 5.0,
           py::arg("clip_median") = true)
      .def("step", [](PyGpuKfacOptimizer<T>& o, PyGpuWavefunction<T>& w, F64Array walkers, F64Array local_energy) {
             check_same_cuda_device(*o.ctx, *w.ctx, "GpuKfacOptimizer.step");
             if (w.wf->num_params() != o.num_params || !param_blocks_equal(w.wf->param_blocks(), o.blocks_sig)) {
               throw std::invalid_argument("GpuKfacOptimizer.step: wavefunction parameters/blocks mismatch");
             }
             const std::size_t D = w.wf->system().coord_dim();
             const core::ConstMatrixView X = as_matrix(walkers, D);
             const std::size_t B = X.rows();
             if (local_energy.ndim() != 1 || static_cast<std::size_t>(local_energy.size()) != B) {
               throw std::invalid_argument("GpuKfacOptimizer.step: local_energy must be 1D with length B");
             }
             const double* px = X.data();
             const double* pe = local_energy.data();
             opt::OptimizerStepStats st;
             {
               py::gil_scoped_release nogil;
               std::unique_lock<std::recursive_mutex> lk_o, lk_w;
               lock_two_contexts_and_bind(*o.ctx, *w.ctx, lk_o, lk_w);
               if (o.ctx.get() != w.ctx.get()) w.ctx->synchronize();
               cuda::DeviceBuffer<T> d_R(B * D), d_el(B);
               upload_from_f64(*o.ctx, px, B * D, d_R);
               upload_from_f64(*o.ctx, pe, B, d_el);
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

  py::class_<PyGpuRelativisticEngine<T>, std::shared_ptr<PyGpuRelativisticEngine<T>>>(
      m, rel_eng_name.c_str())
      .def(py::init([](const ham::LocalEnergyEvaluator& cpu_ham,
                       std::shared_ptr<cuda::CudaContext> ctx, int device_id) {
             py::gil_scoped_release nogil;
             auto h = std::make_shared<PyGpuRelativisticEngine<T>>();
             h->ctx = ensure_ctx(std::move(ctx), device_id);
             ScopedCudaContextLock lk(*h->ctx);
             h->eng = std::make_unique<cuda::GpuRelativisticEngine<T>>(*h->ctx, cpu_ham);
             return h;
           }),
           py::arg("cpu_ham"), py::arg("ctx") = nullptr, py::arg("device_id") = 0)
      .def("zora_so_energy", [](const PyGpuRelativisticEngine<T>& h,
                                const PyGpuSpinorWavefunction<T>& w, F64Array pos, F64Array spins) {
             check_same_cuda_device(*h.ctx, *w.ctx, "GpuRelativisticEngine.zora_so_energy");
             if (h.eng->effective_system().coord_dim() != w.spinor->system().coord_dim() ||
                 h.eng->effective_system().num_electrons() != w.spinor->system().num_electrons()) {
               throw std::invalid_argument("GpuRelativisticEngine.zora_so_energy: system mismatch");
             }
             const std::size_t D = w.spinor->system().coord_dim();
             const std::size_t ne = w.spinor->system().num_electrons();
             const core::ConstMatrixView X = as_matrix(pos, D);
             const core::ConstMatrixView S = as_matrix(spins, ne);
             const std::size_t B = X.rows();
             if (S.rows() != B) throw std::invalid_argument("spins batch size mismatch");
             F64Array er(static_cast<py::ssize_t>(B)), ei(static_cast<py::ssize_t>(B));
             const double* px = X.data();
             const double* ps = S.data();
             double* per = er.mutable_data();
             double* pei = ei.mutable_data();
             {
               py::gil_scoped_release nogil;
               std::unique_lock<std::recursive_mutex> lk_h, lk_w;
               lock_two_contexts_and_bind(*h.ctx, *w.ctx, lk_h, lk_w);
               if (h.ctx.get() != w.ctx.get()) w.ctx->synchronize();
               cuda::DeviceBuffer<T> d_R(B * D);
               cuda::DeviceBuffer<double> d_S(B * ne), d_er(B), d_ei(B);
               upload_from_f64(*h.ctx, px, B * D, d_R);
               upload_from_f64(*h.ctx, ps, B * ne, d_S);
               h.eng->eval_zora_so_energy_batch(
                   *h.ctx, *w.spinor, B, d_R.data(), d_S.data(), d_er.data(), d_ei.data());
               d_er.download(per, B, h.ctx->stream());
               d_ei.download(pei, B, h.ctx->stream());
               h.ctx->synchronize();
             }
             return py::make_tuple(er, ei);
           }, py::arg("wf"), py::arg("positions"), py::arg("spins"))
      .def("so_ecp_energy", [](const PyGpuRelativisticEngine<T>& h,
                               const PyGpuSpinorWavefunction<T>& w, F64Array pos, F64Array spins,
                               std::uint64_t seed, std::uint64_t step) {
             check_same_cuda_device(*h.ctx, *w.ctx, "GpuRelativisticEngine.so_ecp_energy");
             if (h.eng->effective_system().coord_dim() != w.spinor->system().coord_dim() ||
                 h.eng->effective_system().num_electrons() != w.spinor->system().num_electrons()) {
               throw std::invalid_argument("GpuRelativisticEngine.so_ecp_energy: system mismatch");
             }
             const std::size_t D = w.spinor->system().coord_dim();
             const std::size_t ne = w.spinor->system().num_electrons();
             const core::ConstMatrixView X = as_matrix(pos, D);
             const core::ConstMatrixView S = as_matrix(spins, ne);
             const std::size_t B = X.rows();
             if (S.rows() != B) throw std::invalid_argument("spins batch size mismatch");
             F64Array er(static_cast<py::ssize_t>(B)), ei(static_cast<py::ssize_t>(B));
             const double* px = X.data();
             const double* ps = S.data();
             double* per = er.mutable_data();
             double* pei = ei.mutable_data();
             {
               py::gil_scoped_release nogil;
               std::unique_lock<std::recursive_mutex> lk_h, lk_w;
               lock_two_contexts_and_bind(*h.ctx, *w.ctx, lk_h, lk_w);
               if (h.ctx.get() != w.ctx.get()) w.ctx->synchronize();
               cuda::DeviceBuffer<T> d_R(B * D);
               cuda::DeviceBuffer<double> d_S(B * ne), d_er(B), d_ei(B);
               upload_from_f64(*h.ctx, px, B * D, d_R);
               upload_from_f64(*h.ctx, ps, B * ne, d_S);
               h.eng->eval_so_ecp_energy_batch(
                   *h.ctx, *w.spinor, B, d_R.data(), d_S.data(), seed, step,
                   d_er.data(), d_ei.data());
               d_er.download(per, B, h.ctx->stream());
               d_ei.download(pei, B, h.ctx->stream());
               h.ctx->synchronize();
             }
             return py::make_tuple(er, ei);
           }, py::arg("wf"), py::arg("positions"), py::arg("spins"), py::arg("seed") = 42, py::arg("step") = 0)
      .def("bp_so_2e_observable", [](const PyGpuRelativisticEngine<T>& h,
                                     const PyGpuSpinorWavefunction<T>& w, F64Array pos, F64Array spins,
                                     double switch_width, bool marginalize_spins) {
             check_same_cuda_device(*h.ctx, *w.ctx, "GpuRelativisticEngine.bp_so_2e_observable");
             if (h.eng->effective_system().coord_dim() != w.spinor->system().coord_dim() ||
                 h.eng->effective_system().num_electrons() != w.spinor->system().num_electrons()) {
               throw std::invalid_argument("GpuRelativisticEngine.bp_so_2e_observable: system mismatch");
             }
             const std::size_t D = w.spinor->system().coord_dim();
             const std::size_t ne = w.spinor->system().num_electrons();
             const core::ConstMatrixView X = as_matrix(pos, D);
             const core::ConstMatrixView S = as_matrix(spins, ne);
             const std::size_t B = X.rows();
             if (S.rows() != B) throw std::invalid_argument("spins batch size mismatch");
             F64Array obs({static_cast<py::ssize_t>(B), py::ssize_t(3)});
             const double* px = X.data();
             const double* ps = S.data();
             double* pobs = obs.mutable_data();
             {
               py::gil_scoped_release nogil;
               std::unique_lock<std::recursive_mutex> lk_h, lk_w;
               lock_two_contexts_and_bind(*h.ctx, *w.ctx, lk_h, lk_w);
               if (h.ctx.get() != w.ctx.get()) w.ctx->synchronize();
               cuda::DeviceBuffer<T> d_R(B * D);
               cuda::DeviceBuffer<double> d_S(B * ne), d_o(B * 3);
               upload_from_f64(*h.ctx, px, B * D, d_R);
               upload_from_f64(*h.ctx, ps, B * ne, d_S);
               h.eng->eval_bp_so_2e_observable_batch(
                   *h.ctx, *w.spinor, B, d_R.data(), d_S.data(), switch_width,
                   marginalize_spins, d_o.data());
               d_o.download(pobs, B * 3, h.ctx->stream());
               h.ctx->synchronize();
             }
             return obs;
           }, py::arg("wf"), py::arg("positions"), py::arg("spins"),
           py::arg("switch_width") = 0.0, py::arg("marginalize_spins") = false);
}

}  // namespace

void bind_cuda_ham_opt(py::module_& m) {
  register_gpu_ham_opt_precision<float>(m, "F32");
  register_gpu_ham_opt_precision<double>(m, "F64");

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
          F64Array out(static_cast<py::ssize_t>(B));
          const double* px = positions.data();
          double* po = out.mutable_data();
          if (B > 0) {
            py::gil_scoped_release nogil;
            auto c = ensure_ctx(std::move(ctx), 0);
            ScopedCudaContextLock lk(*c);
            cuda::DeviceBuffer<double> d_R(B * 3 * ne), d_v(B);
            if (B * 3 * ne > 0) {
              upload_from_f64<double>(*c, px, B * 3 * ne, d_R);
            }
            cuda::eval_fde_electrons_batch_cuda<double>(
                *c, B, ne, d_R.data(), fde_spec, d_v.data(), include_const_energy, n_alpha);
            download_to_f64<double>(*c, d_v, B, po);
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
          F64Array out(static_cast<py::ssize_t>(B));
          const double* px = positions.data();
          double* po = out.mutable_data();
          if (B > 0) {
            py::gil_scoped_release nogil;
            auto c = ensure_ctx(std::move(ctx), 0);
            ScopedCudaContextLock lk(*c);
            cuda::DeviceBuffer<float> d_R(B * 3 * ne), d_v(B);
            if (B * 3 * ne > 0) {
              upload_from_f64<float>(*c, px, B * 3 * ne, d_R);
            }
            cuda::eval_fde_electrons_batch_cuda<float>(
                *c, B, ne, d_R.data(), fde_spec, d_v.data(), include_const_energy, n_alpha);
            download_to_f64<float>(*c, d_v, B, po);
          }
          return out;
        },
        py::arg("ctx"),
        py::arg("positions"),
        py::arg("fde_spec"),
        py::arg("include_const_energy") = false,
        py::arg("n_alpha") = -1,
        "Evaluate FDE embedding potential on CUDA in FP32 for batch positions (B, 3*N_A) or (B, N_A, 3) -> (B,)");
}

#else

void bind_cuda_ham_opt(py::module_&) {}

#endif  // FERMINET_HAS_CUDA_TRAIN

}  // namespace ferminet::bindings
