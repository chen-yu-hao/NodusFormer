#include "bindings_common.hpp"

#include "ferminet/ham/hamiltonian.hpp"
#include "ferminet/ham/scf.hpp"
#include "ferminet/vmc/loss.hpp"
#include "ferminet/vmc/samplers.hpp"

namespace ferminet::bindings {

namespace {

struct LossHolder {
  std::shared_ptr<ham::LocalEnergyEvaluator> ham;
  std::shared_ptr<Wavefunction> wf;
  std::unique_ptr<vmc::VmcLossEvaluator> loss;
};

}  // namespace

void bind_opt_train_cpu(py::module_& m) {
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
      .def(
          "step",
          [](const vmc::QmcSampler& s, const Wavefunction& wf, py::array walkers, vmc::SamplerState& st,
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
          },
          py::arg("wf"), py::arg("walkers"), py::arg("state"), py::arg("seed") = 0, py::arg("step") = 0,
          "In-place MCMC step on a writeable C-contiguous float64/float32 walkers array [B, D]");

  // --------------------------------------------------------------------------- Loss
  py::class_<LossHolder>(m, "VmcLossEvaluator")
      .def(py::init([](std::shared_ptr<ham::LocalEnergyEvaluator> h, std::shared_ptr<Wavefunction> wf, double clip,
                       bool clip_median) {
             if (!h) {
               throw std::invalid_argument("VmcLossEvaluator: hamiltonian must not be None");
             }
             if (!wf) {
               throw std::invalid_argument("VmcLossEvaluator: wf must not be None");
             }
             if (h->effective_system().coord_dim() != wf->system().coord_dim()) {
               throw std::invalid_argument("VmcLossEvaluator: hamiltonian and wf coord_dim mismatch");
             }
             py::gil_scoped_release nogil;
             auto holder = std::make_unique<LossHolder>();
             holder->ham = std::move(h);
             holder->wf = std::move(wf);
             vmc::VmcLossConfig c;
             c.clip_local_energy = clip;
             c.clip_from_median = clip_median;
             const ham::LocalEnergyEvaluator* hp = holder->ham.get();
             const Wavefunction* wp = holder->wf.get();
             holder->loss = std::make_unique<vmc::VmcLossEvaluator>(
                 vmc::RealLocalEnergyFn([hp, wp](core::ConstMatrixView R, core::PCG64& rng, core::Arena& a) {
                   return hp->eval_walker(*wp, R, rng, a).total_re;
                 }),
                 c);
             return holder;
           }),
           py::arg("hamiltonian").none(false), py::arg("wf").none(false), py::arg("clip_local_energy") = 5.0,
           py::arg("clip_median") = false)
      .def(
          "evaluate",
          [](const LossHolder& l, F64Array walkers, std::uint64_t seed, std::uint64_t step) {
            const core::ConstMatrixView W = as_matrix(walkers, walker_width(*l.wf));
            F64Array grad(static_cast<py::ssize_t>(l.wf->num_params()));
            double* pg = grad.mutable_data();
            vmc::VmcLossAuxData aux;
            {
              py::gil_scoped_release nogil;
              aux = l.loss->evaluate(*l.wf, W, seed, step, pg);
            }
            py::dict d;
            d["loss"] = aux.loss;
            d["variance"] = aux.variance;
            d["local_energy"] = tensor_to_np(aux.local_energy_real);
            return py::make_tuple(d, grad);
          },
          py::arg("walkers"), py::arg("seed") = 0, py::arg("step") = 0,
          "Returns (aux, grad) with grad = 1/2 d<E>/dtheta (loss.py convention)");

  // --------------------------------------------------------------------------- Optimizers
  py::class_<opt::AdamOptimizer>(m, "AdamOptimizer")
      .def(py::init([](std::size_t num_params, double lr, double decay, double delay) {
             opt::AdamConfig c;
             c.lr = {lr, decay, delay};
             py::gil_scoped_release nogil;
             opt::AdamOptimizer o(c);
             o.init(num_params);
             return o;
           }),
           py::arg("num_params"), py::arg("lr") = 0.05, py::arg("lr_decay") = 1.0, py::arg("lr_delay") = 100000.0)
      .def(
          "step",
          [](opt::AdamOptimizer& o, py::array params, F64Array grad) {
            InplaceParamBuffer pbuf(params);
            if (pbuf.size() != static_cast<std::size_t>(grad.size())) {
              throw std::invalid_argument("params/grad size mismatch");
            }
            const double* pgrad = grad.data();
            opt::OptimizerStepStats st;
            {
              py::gil_scoped_release nogil;
              st = o.step(pbuf.data(), pgrad, pbuf.size());
              pbuf.commit();
            }
            return opt_stats_dict(st);
          },
          py::arg("params"), py::arg("grad"),
          "In-place Adam update of a writeable C-contiguous float64/float32 params array");

  py::class_<opt::KfacOptimizer>(m, "KfacOptimizer")
      .def(py::init([](const Wavefunction& wf, double lr, double damping, double norm_constraint) {
             opt::KfacConfig c;
             c.lr.rate = lr;
             c.damping = damping;
             c.norm_constraint = norm_constraint;
             py::gil_scoped_release nogil;
             return std::make_unique<opt::KfacOptimizer>(c, wf.param_blocks(), wf.num_params());
           }),
           py::arg("wf"), py::arg("lr") = 0.05, py::arg("damping") = 1e-3, py::arg("norm_constraint") = 1e-3)
      .def(
          "step",
          [](opt::KfacOptimizer& o, Wavefunction& wf, F64Array walkers, F64Array local_energy, double clip) {
            const core::ConstMatrixView W = as_matrix(walkers, walker_width(wf));
            if (local_energy.ndim() != 1 || static_cast<std::size_t>(local_energy.size()) != W.rows()) {
              throw std::invalid_argument(
                  "KfacOptimizer.step: local_energy must be 1D with length matching walkers batch size B");
            }
            if (wf.num_params() != o.estimator().num_params() ||
                !param_blocks_equal(wf.param_blocks(), o.estimator().blocks())) {
              throw std::invalid_argument("KfacOptimizer.step: wavefunction parameters/blocks mismatch");
            }
            const double* pe = local_energy.data();
            opt::OptimizerStepStats s;
            {
              py::gil_scoped_release nogil;
              s = o.step_wavefunction(wf, W, pe, nullptr, clip);
            }
            return opt_stats_dict(s);
          },
          py::arg("wf"), py::arg("walkers"), py::arg("local_energy"), py::arg("clip_local_energy") = 5.0);

  struct PySpringOptimizer {
    std::unique_ptr<opt::SpringOptimizer> opt;
    std::size_t num_params = 0;
    std::vector<ParamBlockMeta> blocks_sig;
  };

  py::class_<PySpringOptimizer>(m, "SpringOptimizer")
      .def(py::init([](const Wavefunction& wf, double lr, double damping, double momentum, double norm_constraint) {
             opt::SpringConfig c;
             c.lr.rate = lr;
             c.damping.damping = damping;
             c.momentum.mu = momentum;
             c.norm_constraint = norm_constraint;
             auto h = std::make_unique<PySpringOptimizer>();
             h->num_params = wf.num_params();
             h->blocks_sig = wf.param_blocks();
             py::gil_scoped_release nogil;
             h->opt = std::make_unique<opt::SpringOptimizer>(c, h->blocks_sig);
             std::vector<double> th(h->num_params);
             wf.get_params(th.data());
             h->opt->init(h->num_params, th.data());
             return h;
           }),
           py::arg("wf"), py::arg("lr") = 0.05, py::arg("damping") = 1e-3, py::arg("momentum") = 0.99,
           py::arg("norm_constraint") = 1e-3)
      .def(
          "step",
          [](PySpringOptimizer& o, Wavefunction& wf, F64Array walkers, F64Array local_energy) {
            const core::ConstMatrixView W = as_matrix(walkers, walker_width(wf));
            if (local_energy.ndim() != 1 || static_cast<std::size_t>(local_energy.size()) != W.rows()) {
              throw std::invalid_argument(
                  "SpringOptimizer.step: local_energy must be 1D with length matching walkers batch size B");
            }
            if (wf.num_params() != o.num_params || !param_blocks_equal(wf.param_blocks(), o.blocks_sig)) {
              throw std::invalid_argument("SpringOptimizer.step: wavefunction parameters/blocks mismatch");
            }
            const double* pe = local_energy.data();
            opt::OptimizerStepStats s;
            {
              py::gil_scoped_release nogil;
              s = o.opt->step_wavefunction(wf, W, pe);
            }
            return opt_stats_dict(s);
          },
          py::arg("wf"), py::arg("walkers"), py::arg("local_energy"));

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
             py::gil_scoped_release nogil;
             return std::make_unique<train::Trainer>(cfg, o);
           }),
           py::arg("config"), py::arg("seed") = 42, py::arg("threads") = 0, py::arg("verbose") = true,
           py::arg("write_outputs") = false, py::arg("print_every") = 10)
      .def(
          "set_scf",
          [](train::Trainer& t, std::shared_ptr<ham::ScfWavefunction> scf) {
            if (!scf)
              throw std::invalid_argument("Trainer.set_scf: scf_wavefunction must not be None");
            t.set_scf_spec(scf->spec());
          },
          py::arg("scf_wavefunction").none(false))
      .def(
          "set_fde", [](train::Trainer& t, const ham::FDEPotentialSpec& fde) { t.set_fde_spec(fde); },
          py::arg("fde_spec"))
      .def(
          "update_fde",
          [](train::Trainer& t, const ham::FDEPotentialSpec& fde) {
            py::gil_scoped_release g;
            t.update_fde(fde);
          },
          py::arg("fde_spec"))
      .def(
          "set_custom_ecp",
          [](train::Trainer& t, const std::string& sym, const ham::ECPAtomSpec& spec) { t.set_custom_ecp(sym, spec); },
          py::arg("symbol"), py::arg("ecp_spec"))
      .def(
          "set_custom_ecps",
          [](train::Trainer& t, std::unordered_map<std::string, ham::ECPAtomSpec> specs) {
            t.set_custom_ecps(std::move(specs));
          },
          py::arg("custom_ecps"))
      .def(
          "set_pp_per_element",
          [](train::Trainer& t, std::unordered_map<std::string, std::string> pp_map) {
            t.set_pp_per_element(std::move(pp_map));
          },
          py::arg("pp_per_element"))
      .def(
          "set_core_hole", [](train::Trainer& t, const ham::CoreOrbitalSpec& orb) { t.set_core_hole_spec(orb); },
          py::arg("orbital"))
      .def_property_readonly("has_core_hole", &train::Trainer::has_core_hole)
      .def(
          "set_anchor_references",
          [](train::Trainer& t, std::vector<std::shared_ptr<const Wavefunction>> refs) {
            for (std::size_t i = 0; i < refs.size(); ++i) {
              if (!refs[i]) {
                throw std::invalid_argument("Trainer.set_anchor_references: refs elements must not be None");
              }
            }
            t.set_anchor_references(std::move(refs));
          },
          py::arg("refs").none(false))
      .def("set_point_group_symmetry", &train::Trainer::set_point_group_symmetry, py::arg("symmetry_config"))
      .def("set_spinor_ghf", &train::Trainer::set_spinor_ghf_spec, py::arg("ghf_spec"))
      .def("set_custom_so_ecp", &train::Trainer::set_custom_so_ecp_specs, py::arg("so_ecp_specs"))
      .def("initialize",
           [](train::Trainer& t) {
             py::gil_scoped_release g;
             t.initialize();
           })
      .def(
          "pretrain",
          [](train::Trainer& t, int iters) {
            vmc::PretrainHistory h;
            {
              py::gil_scoped_release g;
              h = t.pretrain(iters);
            }
            return h.losses;
          },
          py::arg("iterations") = -1)
      .def(
          "burn_in",
          [](train::Trainer& t, int steps) {
            py::gil_scoped_release g;
            t.burn_in(steps);
          },
          py::arg("steps") = -1)
      .def(
          "warmup_curvature",
          [](train::Trainer& t, int steps) {
            py::gil_scoped_release g;
            t.warmup_curvature(steps);
          },
          py::arg("steps") = 10)
      .def("step",
           [](train::Trainer& t) {
             train::TrainStepStats s;
             {
               py::gil_scoped_release g;
               s = t.step();
             }
             return step_stats_dict(s);
           })
      .def(
          "run",
          [](train::Trainer& t, long long n) {
            std::vector<train::TrainStepStats> h;
            {
              py::gil_scoped_release g;
              h = t.run(n);
            }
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
              if (s.has_core_hole)
                any_ch = true;
              eh.push_back(s.core_hole_e_h);
              nchi.push_back(s.core_hole_n_chi);
              veh.push_back(s.core_hole_var_e_h);
              vln.push_back(s.core_hole_var_lam_n);
              mex.push_back(s.core_hole_max_chi_excl);
              lamv.push_back(s.core_hole_lam);
              if (s.lifecycle_phase >= 0)
                any_lc = true;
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
          },
          py::arg("num_steps") = -1)
      .def("evaluate_energy",
           [](train::Trainer& t) {
             py::gil_scoped_release g;
             return t.evaluate_energy();
           })
      .def(
          "evaluate_energy_matrix",
          [](train::Trainer& t, int num_sweeps, int mcmc_steps_per_sweep, bool use_ema) {
            train::MultiStateEnergyMatrixReport rep;
            {
              py::gil_scoped_release g;
              rep = t.evaluate_energy_matrix(num_sweeps, mcmc_steps_per_sweep, use_ema);
            }
            return energy_matrix_report_dict(rep);
          },
          py::arg("num_sweeps") = 1, py::arg("mcmc_steps_per_sweep") = -1, py::arg("use_ema") = false,
          "Evaluate full S x S NES-VMC energy matrix E[Psi^{-1} H Psi] and diagonalize with jackknife SEs")
      .def("evaluate_core_hole",
           [](train::Trainer& t) {
             ham::CoreHoleBatchSummary s;
             {
               py::gil_scoped_release g;
               s = t.evaluate_core_hole();
             }
             return core_hole_summary_dict(s);
           })
      .def(
          "benchmark",
          [](train::Trainer& t, int iters) {
            train::BenchmarkReport r;
            {
              py::gil_scoped_release g;
              r = t.benchmark(iters);
            }
            return bench_report_dict(r);
          },
          py::arg("iters") = 5)
      .def(
          "save_checkpoint",
          [](train::Trainer& t, const std::string& dir) {
            py::gil_scoped_release g;
            return t.save_checkpoint(dir);
          },
          py::arg("dir") = "")
      .def(
          "restore_checkpoint",
          [](train::Trainer& t, const std::string& path) {
            py::gil_scoped_release g;
            return t.restore_checkpoint(path);
          },
          py::arg("path"))
      .def_property_readonly("step_index", &train::Trainer::current_step)
      .def_property_readonly("system", &train::Trainer::system, py::return_value_policy::copy)
      .def_property_readonly("wavefunction", &train::Trainer::wavefunction_ptr)
      .def_property(
          "walkers", [](const train::Trainer& t) { return tensor_to_np(t.walkers()); },
          [](train::Trainer& t, F64Array w) {
            auto& dst = t.walkers();
            if (static_cast<std::size_t>(w.size()) != dst.size())
              throw std::invalid_argument("walker shape mismatch");
            std::copy(w.data(), w.data() + w.size(), dst.data());
          })
      .def_property(
          "spins", [](const train::Trainer& t) { return tensor_to_np(t.walker_spins()); },
          [](train::Trainer& t, F64Array s) {
            auto& dst = t.walker_spins();
            if (static_cast<std::size_t>(s.size()) != dst.size())
              throw std::invalid_argument("spins shape mismatch");
            std::copy(s.data(), s.data() + s.size(), dst.data());
          })
      .def_property_readonly("ema_params", [](const train::Trainer& t) { return vec_to_np(t.ema_params()); })
      .def_property_readonly("local_energies",
                             [](const train::Trainer& t) { return vec_to_np(t.last_local_energies()); });
}

}  // namespace ferminet::bindings
