#include "bindings_common.hpp"

#include "ferminet/core/parallel.hpp"
#include "ferminet/net/ferminet.hpp"
#include "ferminet/net/fir_nodusformer.hpp"
#include "ferminet/net/lapnet.hpp"
#include "ferminet/net/nodusformer.hpp"
#include "ferminet/net/psiformer.hpp"

namespace ferminet::bindings {

void bind_wavefunctions(py::module_& m) {
  py::class_<Wavefunction, std::shared_ptr<Wavefunction>>(m, "Wavefunction")
      .def_property_readonly("num_params", &Wavefunction::num_params)
      .def_property_readonly("num_states", &Wavefunction::num_states)
      .def_property_readonly("is_complex", &Wavefunction::is_complex)
      .def_property_readonly("system", &Wavefunction::system, py::return_value_policy::copy)
      .def("get_params", [](const Wavefunction& wf) {
        F64Array out(static_cast<py::ssize_t>(wf.num_params()));
        double* pout = out.mutable_data();
        {
          py::gil_scoped_release nogil;
          wf.get_params(pout);
        }
        return out;
      })
      .def("set_params", [](Wavefunction& wf, F64Array p) {
        if (static_cast<std::size_t>(p.size()) != wf.num_params()) {
          throw std::invalid_argument("param size mismatch");
        }
        const double* pin = p.data();
        py::gil_scoped_release nogil;
        wf.set_params(pin);
      })
      .def("log_psi", [](const Wavefunction& wf, F64Array pos) {
             const std::size_t ndim = checked_coord_ndim(wf.system());
             const std::size_t ne = wf.system().num_electrons();
             const std::size_t D = walker_width(wf);
             const core::ConstMatrixView X = as_matrix(pos, D);
             const std::size_t B = X.rows();
             F64Array sign(static_cast<py::ssize_t>(B)), logabs(static_cast<py::ssize_t>(B));
             double* ps = sign.mutable_data();
             double* pl = logabs.mutable_data();
             {
               py::gil_scoped_release nogil;
               core::parallel_for_walkers(B, 0, 0, [&](std::size_t w, core::Arena& arena, core::PCG64&) {
                 const PsiVal p = wf.eval_log_psi(core::ConstMatrixView(X.row_ptr(w), ne, ndim), arena);
                 ps[w] = p.sign_or_phase;
                 pl[w] = p.log_abs;
               });
             }
             return py::make_tuple(sign, logabs);
           }, py::arg("positions"), "Batched (sign_or_phase, log|psi|) for positions [B, ndim*N_e]")
      .def("jet", [](const Wavefunction& wf, F64Array pos) {
             const std::size_t ndim = checked_coord_ndim(wf.system());
             const std::size_t ne = wf.system().num_electrons();
             const std::size_t D = walker_width(wf);
             const core::ConstMatrixView X = as_matrix(pos, D);
             const std::size_t B = X.rows();
             F64Array sign(static_cast<py::ssize_t>(B)), logabs(static_cast<py::ssize_t>(B)),
                      lap(static_cast<py::ssize_t>(B));
             F64Array grad({static_cast<py::ssize_t>(B), static_cast<py::ssize_t>(D)});
             double* ps = sign.mutable_data();
             double* pl = logabs.mutable_data();
             double* pz = lap.mutable_data();
             double* pg = grad.mutable_data();
             {
               py::gil_scoped_release nogil;
               core::parallel_for_walkers(B, 0, 0, [&](std::size_t w, core::Arena& arena, core::PCG64&) {
                 const JetEvalResult r = wf.eval_jet(
                     core::ConstMatrixView(X.row_ptr(w), ne, ndim), pg + w * D, nullptr, arena);
                 ps[w] = r.psi.sign_or_phase;
                 pl[w] = r.psi.log_abs;
                 pz[w] = r.lap_log_abs;
               });
             }
             return py::make_tuple(sign, logabs, grad, lap);
           }, py::arg("positions"),
           "Forward-Laplacian: (sign_or_phase, log|psi|, grad_R log|psi| [B,D], lap_R log|psi| [B])")
      .def("param_grad", [](const Wavefunction& wf, F64Array pos, py::object weights,
                            py::object return_scores) -> py::object {
             const std::size_t ndim = checked_coord_ndim(wf.system());
             const std::size_t ne = wf.system().num_electrons();
             const std::size_t D = walker_width(wf);
             const core::ConstMatrixView X = as_matrix(pos, D);
             const std::size_t B = X.rows();
             const std::size_t P = wf.num_params();

             if (weights.is_none() && return_scores.is_none()) {
               F64Array out({static_cast<py::ssize_t>(B), static_cast<py::ssize_t>(P)});
               double* po = out.mutable_data();
               {
                 py::gil_scoped_release nogil;
                 core::parallel_for_walkers(B, 0, 0, [&](std::size_t w, core::Arena& arena, core::PCG64&) {
                   wf.eval_param_grad(
                       core::ConstMatrixView(X.row_ptr(w), ne, ndim), po + w * P, nullptr, arena);
                 });
               }
               return py::object(out);
             }

             const bool want_scores = return_scores.is_none() ? false : return_scores.cast<bool>();
             const bool has_w = !weights.is_none();
             F64Array w_arr;
             const double* w_ptr = nullptr;
             if (has_w) {
               w_arr = weights.cast<F64Array>();
               if (w_arr.ndim() != 1 || static_cast<std::size_t>(w_arr.size()) != B) {
                 throw std::invalid_argument("weights must be a 1D array of length matching batch size B");
               }
               w_ptr = w_arr.data();
             }

             F64Array grad(static_cast<py::ssize_t>(P));
             double* pg = grad.mutable_data();
             std::fill_n(pg, P, 0.0);

             if (want_scores) {
               F64Array scores({static_cast<py::ssize_t>(B), static_cast<py::ssize_t>(P)});
               double* ps = scores.mutable_data();
               {
                 py::gil_scoped_release nogil;
                 core::parallel_for_walkers(B, 0, 0, [&](std::size_t w, core::Arena& arena, core::PCG64&) {
                   wf.eval_param_grad(
                       core::ConstMatrixView(X.row_ptr(w), ne, ndim), ps + w * P, nullptr, arena);
                 });
                 for (std::size_t w = 0; w < B; ++w) {
                   const double ww = has_w ? w_ptr[w] : 1.0;
                   const double* row = ps + w * P;
                   for (std::size_t p = 0; p < P; ++p) pg[p] += ww * row[p];
                 }
               }
               return py::object(py::make_tuple(grad, scores));
             }

             {
               py::gil_scoped_release nogil;
               const std::size_t nt = static_cast<std::size_t>(std::max(core::max_threads(), 1));
               std::vector<std::vector<double>> tgrads(nt, std::vector<double>(P, 0.0));
               core::parallel_for_walkers(B, 0, 0, [&](std::size_t w, core::Arena& arena, core::PCG64&) {
                 const int tid = core::thread_id();
                 double* tmp = arena.alloc<double>(P);
                 wf.eval_param_grad(
                     core::ConstMatrixView(X.row_ptr(w), ne, ndim), tmp, nullptr, arena);
                 const double ww = has_w ? w_ptr[w] : 1.0;
                 double* tg = tgrads[static_cast<std::size_t>(tid)].data();
                 for (std::size_t p = 0; p < P; ++p) tg[p] += ww * tmp[p];
               });
               for (std::size_t t = 0; t < nt; ++t) {
                 const double* tg = tgrads[t].data();
                 for (std::size_t p = 0; p < P; ++p) pg[p] += tg[p];
               }
             }
             return py::object(grad);
           },
           py::arg("positions"), py::arg("weights") = py::none(), py::arg("return_scores") = py::none(),
           "Per-walker scores [B, P] (default), or weighted grad [P] / (grad [P], scores [B, P])");

  auto make_net_cfg = [](auto& c, int determinants, const std::string& envelope, const std::string& jastrow,
                         bool full_det_unused, bool complex_output, bool rescale) {
    (void)full_det_unused;
    if (determinants < 0) throw std::invalid_argument("determinants must be >= 0");
    c.determinants = static_cast<std::size_t>(determinants);
    c.envelope.kind = parse_envelope(envelope);
    c.jastrow = parse_jastrow(jastrow);
    c.complex_output = complex_output;
    c.feature_layer.rescale_inputs = rescale;
  };

  py::class_<net::FermiNetWavefunction, Wavefunction, std::shared_ptr<net::FermiNetWavefunction>>(
      m, "FermiNetWavefunction")
      .def(py::init([make_net_cfg](const SystemSpec& sys, std::vector<std::pair<int, int>> hidden_dims,
                                   int determinants, bool full_det, const std::string& envelope,
                                   const std::string& jastrow, bool complex_output, bool rescale_inputs,
                                   int states, std::uint64_t seed) {
             if (states < 0) throw std::invalid_argument("states must be >= 0");
             net::FermiNetConfig c;
             make_net_cfg(c, determinants, envelope, jastrow, full_det, complex_output, rescale_inputs);
             c.full_det = full_det;
             c.states = static_cast<std::size_t>(states);
             c.hidden_dims.clear();
             for (auto& h : hidden_dims) {
               if (h.first < 0 || h.second < 0) throw std::invalid_argument("hidden_dims must be >= 0");
               c.hidden_dims.emplace_back(h.first, h.second);
             }
             if (sys.pbc.enabled) c.feature_layer.kind = net::FeatureLayerKind::kPbc;
             py::gil_scoped_release nogil;
             return std::make_shared<net::FermiNetWavefunction>(sys, c, seed);
           }),
           py::arg("system"), py::arg("hidden_dims") = std::vector<std::pair<int, int>>{{256, 32}, {256, 32}, {256, 32}, {256, 32}},
           py::arg("determinants") = 16, py::arg("full_det") = true, py::arg("envelope") = "isotropic",
           py::arg("jastrow") = "none", py::arg("complex_output") = false, py::arg("rescale_inputs") = false,
           py::arg("states") = 0, py::arg("seed") = 42)
      .def("orbitals", [](const net::FermiNetWavefunction& wf, F64Array R) {
        const std::size_t ndim = checked_coord_ndim(wf.system());
        const core::ConstMatrixView Rm = as_matrix(R, ndim);
        if (Rm.rows() != wf.system().num_electrons()) {
          throw std::invalid_argument("orbitals: expected R of shape [N_e, ndim]");
        }
        std::vector<core::Tensor<double>> orbs;
        {
          py::gil_scoped_release nogil;
          core::Arena arena(1 << 20);
          orbs = wf.eval_orbitals(Rm, arena);
        }
        std::vector<F64Array> out;
        out.reserve(orbs.size());
        for (const auto& t : orbs) out.push_back(tensor_to_np(t));
        return out;
      });

  py::class_<net::LapNetWavefunction, Wavefunction, std::shared_ptr<net::LapNetWavefunction>>(
      m, "LapNetWavefunction")
      .def(py::init([](const SystemSpec& sys, int num_layers, int num_heads, int heads_dim,
                       int determinants, bool use_layer_norm, int num_local_updates,
                       bool use_input_bias, bool use_backbone_bias, bool bias_orbitals,
                       bool rescale_inputs, bool abs_isotropic, const std::string& jastrow,
                       std::uint64_t seed, const std::string& envelope, double jastrow_alpha_init) {
             if (num_layers < 0 || num_heads < 0 || heads_dim < 0 ||
                 determinants < 0 || num_local_updates < 0) {
               throw std::invalid_argument(
                   "LapNetWavefunction integer dimensions/counts must be >= 0");
             }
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
             py::gil_scoped_release nogil;
             return std::make_shared<net::LapNetWavefunction>(sys, c, seed);
           }),
           py::arg("system"), py::arg("num_layers") = 4, py::arg("num_heads") = 4,
           py::arg("heads_dim") = 64, py::arg("determinants") = 16, py::arg("use_layer_norm") = false,
           py::arg("num_local_updates") = 2, py::arg("use_input_bias") = true,
           py::arg("use_backbone_bias") = true, py::arg("bias_orbitals") = false,
           py::arg("rescale_inputs") = true, py::arg("abs_isotropic") = true,
           py::arg("jastrow") = "simple_ee", py::arg("seed") = 42,
           py::arg("envelope") = "isotropic", py::arg("jastrow_alpha_init") = 1.0);

  py::class_<net::PsiformerWavefunction, Wavefunction, std::shared_ptr<net::PsiformerWavefunction>>(
      m, "PsiformerWavefunction")
      .def(py::init([make_net_cfg](const SystemSpec& sys, int num_layers, int num_heads, int heads_dim,
                                   std::vector<int> mlp_hidden_dims, bool use_layer_norm, int determinants,
                                   const std::string& envelope, const std::string& jastrow,
                                   bool complex_output, bool rescale_inputs, int states,
                                   std::uint64_t seed) {
             if (num_layers < 0 || num_heads < 0 || heads_dim < 0 || states < 0) {
               throw std::invalid_argument("PsiformerWavefunction dims/states must be >= 0");
             }
             net::PsiformerConfig c;
             make_net_cfg(c, determinants, envelope, jastrow, true, complex_output, rescale_inputs);
             c.num_layers = static_cast<std::size_t>(num_layers);
             c.num_heads = static_cast<std::size_t>(num_heads);
             c.heads_dim = static_cast<std::size_t>(heads_dim);
             c.mlp_hidden_dims.clear();
             for (int d : mlp_hidden_dims) {
               if (d < 0) throw std::invalid_argument("mlp_hidden_dims must be >= 0");
               c.mlp_hidden_dims.push_back(static_cast<std::size_t>(d));
             }
             c.use_layer_norm = use_layer_norm;
             c.states = static_cast<std::size_t>(states);
             py::gil_scoped_release nogil;
             return std::make_shared<net::PsiformerWavefunction>(sys, c, seed);
           }),
           py::arg("system"), py::arg("num_layers") = 4, py::arg("num_heads") = 4, py::arg("heads_dim") = 64,
           py::arg("mlp_hidden_dims") = std::vector<int>{256}, py::arg("use_layer_norm") = true,
           py::arg("determinants") = 16, py::arg("envelope") = "isotropic", py::arg("jastrow") = "simple_ee",
           py::arg("complex_output") = false, py::arg("rescale_inputs") = false, py::arg("states") = 0,
           py::arg("seed") = 42);

  py::class_<net::NodusFormerConfig>(m, "NodusFormerConfig")
      .def(py::init<>())
      .def_readwrite("determinants", &net::NodusFormerConfig::determinants)
      .def_readwrite("states", &net::NodusFormerConfig::states)
      .def_readwrite("bias_orbitals", &net::NodusFormerConfig::bias_orbitals)
      .def_property(
          "rescale_inputs",
          [](const net::NodusFormerConfig& c) { return c.feature_layer.rescale_inputs; },
          [](net::NodusFormerConfig& c, bool v) { c.feature_layer.rescale_inputs = v; })
      .def_property(
          "zora_features",
          [](const net::NodusFormerConfig& c) { return c.feature_layer.zora_features; },
          [](net::NodusFormerConfig& c, bool v) { c.feature_layer.zora_features = v; })
      .def_property(
          "include_r_ae",
          [](const net::NodusFormerConfig& c) { return c.feature_layer.include_r_ae; },
          [](net::NodusFormerConfig& c, bool v) { c.feature_layer.include_r_ae = v; })
      .def_property(
          "envelope",
          [](const net::NodusFormerConfig& c) { return envelope_kind_str(c.envelope.kind); },
          [](net::NodusFormerConfig& c, const std::string& v) { c.envelope.kind = parse_envelope(v); })
      .def_property(
          "jastrow",
          [](const net::NodusFormerConfig& c) { return jastrow_kind_str(c.jastrow); },
          [](net::NodusFormerConfig& c, const std::string& v) { c.jastrow = parse_jastrow(v); })
      .def_readwrite("num_layers", &net::NodusFormerConfig::num_layers)
      .def_readwrite("embed_dim", &net::NodusFormerConfig::embed_dim)
      .def_readwrite("num_heads", &net::NodusFormerConfig::num_heads)
      .def_readwrite("heads_dim", &net::NodusFormerConfig::heads_dim)
      .def_readwrite("qk_dim", &net::NodusFormerConfig::qk_dim)
      .def_readwrite("mlp_hidden_dims", &net::NodusFormerConfig::mlp_hidden_dims)
      .def_readwrite("dense_steps", &net::NodusFormerConfig::dense_steps)
      .def_readwrite("use_layer_norm", &net::NodusFormerConfig::use_layer_norm)
      .def_readwrite("lowrank_rank", &net::NodusFormerConfig::lowrank_rank)
      .def_readwrite("use_neural_pair_jastrow", &net::NodusFormerConfig::use_neural_pair_jastrow)
      .def_readwrite("pair_jastrow_ctx_dim", &net::NodusFormerConfig::pair_jastrow_ctx_dim)
      .def_readwrite("pair_jastrow_hidden_dim", &net::NodusFormerConfig::pair_jastrow_hidden_dim)
      .def_readwrite("pair_jastrow_scale", &net::NodusFormerConfig::pair_jastrow_scale)
      .def_readwrite("pair_jastrow_r0", &net::NodusFormerConfig::pair_jastrow_r0)
      .def_readwrite("pair_jastrow_cutoff", &net::NodusFormerConfig::pair_jastrow_cutoff)
      .def_readwrite("attn_mode", &net::NodusFormerConfig::attn_mode)
      .def_readwrite("use_attn_out_proj", &net::NodusFormerConfig::use_attn_out_proj)
      .def_readwrite("use_det_weights", &net::NodusFormerConfig::use_det_weights)
      .def_readwrite("envelope_sigma_min", &net::NodusFormerConfig::envelope_sigma_min)
      .def_readwrite("pair_rbf_profile", &net::NodusFormerConfig::pair_rbf_profile)
      .def_readwrite("use_l0_residual", &net::NodusFormerConfig::use_l0_residual)
      .def_readwrite("use_mb_jastrow", &net::NodusFormerConfig::use_mb_jastrow)
      .def_readwrite("mb_jastrow_hidden_dim", &net::NodusFormerConfig::mb_jastrow_hidden_dim)
      .def_readwrite("use_en_jastrow", &net::NodusFormerConfig::use_en_jastrow)
      .def_readwrite("en_jastrow_init_cusp_frac", &net::NodusFormerConfig::en_jastrow_init_cusp_frac)
      .def_readwrite("normalize_envelope_pi", &net::NodusFormerConfig::normalize_envelope_pi)
      .def_readwrite("normalize_lowrank_heads", &net::NodusFormerConfig::normalize_lowrank_heads)
      .def_readwrite("zora_envelope_init", &net::NodusFormerConfig::zora_envelope_init)
      .def_readwrite("lowrank_v_kfac_kronecker", &net::NodusFormerConfig::lowrank_v_kfac_kronecker)
      .def_readwrite("state_scale", &net::NodusFormerConfig::state_scale);

  py::class_<net::NodusFormerWavefunction, Wavefunction, std::shared_ptr<net::NodusFormerWavefunction>>(
      m, "NodusFormerWavefunction")
      .def("set_spins", &net::NodusFormerWavefunction::set_spins, py::arg("spins"))
      .def_property_readonly("spins", &net::NodusFormerWavefunction::spins)
      .def_property_readonly("config", &net::NodusFormerWavefunction::config,
                             py::return_value_policy::copy)
      .def_property_readonly("supports_single_electron",
                             &net::NodusFormerWavefunction::supports_single_electron)
      .def(py::init([](const SystemSpec& sys, const net::NodusFormerConfig& cfg, std::uint64_t seed) {
             net::NodusFormerConfig c = cfg;
             if (sys.pbc.enabled) c.feature_layer.kind = net::FeatureLayerKind::kPbc;
             py::gil_scoped_release nogil;
             return std::make_shared<net::NodusFormerWavefunction>(sys, std::move(c), seed);
           }),
           py::arg("system"), py::arg("config"), py::arg("seed") = 42)
      .def(py::init([](const SystemSpec& sys, py::kwargs kwargs) {
             net::NodusFormerConfig c;
             std::uint64_t seed = 42ULL;
             populate_nodusformer_config_from_kwargs(kwargs, c, seed);
             if (sys.pbc.enabled) c.feature_layer.kind = net::FeatureLayerKind::kPbc;
             py::gil_scoped_release nogil;
             return std::make_shared<net::NodusFormerWavefunction>(sys, std::move(c), seed);
           }),
           py::arg("system"))
      .def("orbitals", [](const net::NodusFormerWavefunction& wf, F64Array R) {
        const std::size_t ndim = checked_coord_ndim(wf.system());
        const core::ConstMatrixView Rm = as_matrix(R, ndim);
        if (Rm.rows() != wf.system().num_electrons()) {
          throw std::invalid_argument("orbitals: expected R of shape [N_e, ndim]");
        }
        std::vector<core::Tensor<double>> orbs;
        {
          py::gil_scoped_release nogil;
          core::Arena arena(1 << 20);
          orbs = wf.eval_orbitals(Rm, arena);
        }
        std::vector<F64Array> out;
        out.reserve(orbs.size());
        for (const auto& t : orbs) out.push_back(tensor_to_np(t));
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
             py::gil_scoped_release nogil;
             return std::make_shared<net::FirNodusFormerWavefunction>(sys, cfg, seed);
           }),
           py::arg("system"), py::arg("config"), py::arg("seed") = 42)
      .def(py::init([](const SystemSpec& sys, int num_layers, int embed_dim, int num_heads, int heads_dim,
                       int qk_dim, std::vector<int> mlp_hidden_dims,
                       std::optional<std::vector<long long>> dense_steps,
                       bool use_layer_norm, int lowrank_rank, bool use_neural_pair_jastrow,
                       int pair_jastrow_ctx_dim, int pair_jastrow_hidden_dim, double pair_jastrow_scale,
                       double pair_jastrow_r0, double ee_cutoff, double en_cutoff,
                       double envelope_cutoff, double jastrow_cutoff,
                       int max_ee_neighbors, int max_en_neighbors,
                       bool use_register_jastrow, int num_registers, int register_dim,
                       int register_mlp_dim, int determinants, bool bias_orbitals,
                       const std::string& envelope, const std::string& jastrow,
                       bool rescale_inputs, bool zora_features, int states, std::uint64_t seed) {
             if (num_layers < 0 || embed_dim < 0 || num_heads < 0 || heads_dim < 0 ||
                 qk_dim < 0 || lowrank_rank < 0 || pair_jastrow_ctx_dim < 0 ||
                 pair_jastrow_hidden_dim < 0 || max_ee_neighbors < 0 || max_en_neighbors < 0 ||
                 num_registers < 0 || register_dim < 0 || register_mlp_dim < 0 ||
                 determinants < 0 || states < 0) {
               throw std::invalid_argument(
                   "FirNodusFormerWavefunction integer dimensions/counts must be >= 0");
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
               if (d < 0) {
                 throw std::invalid_argument(
                     "FirNodusFormerWavefunction mlp_hidden_dims entries must be >= 0");
               }
               c.mlp_hidden_dims.push_back(static_cast<std::size_t>(d));
             }
             if (dense_steps.has_value()) {
               std::vector<std::size_t> ds;
               ds.reserve(dense_steps->size());
               for (long long s : *dense_steps) {
                 if (s < 0) {
                   throw std::invalid_argument(
                       "FirNodusFormerWavefunction dense_steps entries must be >= 0");
                 }
                 ds.push_back(static_cast<std::size_t>(s));
               }
               c.dense_steps = std::move(ds);
             } else {
               c.dense_steps = std::nullopt;
             }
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
             return std::make_shared<net::FirNodusFormerWavefunction>(sys, std::move(c), seed);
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
        const std::size_t ndim = checked_coord_ndim(wf.system());
        const core::ConstMatrixView Rm = as_matrix(R, ndim);
        if (Rm.rows() != wf.system().num_electrons()) {
          throw std::invalid_argument("orbitals: expected R of shape [N_e, ndim]");
        }
        std::vector<core::Tensor<double>> orbs;
        {
          py::gil_scoped_release nogil;
          core::Arena arena(1 << 20);
          orbs = wf.eval_orbitals(Rm, arena);
        }
        std::vector<F64Array> out;
        out.reserve(orbs.size());
        for (const auto& t : orbs) out.push_back(tensor_to_np(t));
        return out;
      });
}

}  // namespace ferminet::bindings
