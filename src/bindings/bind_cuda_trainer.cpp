#include "bindings_common.hpp"

#ifdef FERMINET_HAS_CUDA_TRAIN
#include "ferminet/cuda/trainer.hpp"
#include "ferminet/ham/scf.hpp"
#endif

namespace ferminet::bindings {

#ifdef FERMINET_HAS_CUDA_TRAIN

namespace {

struct PyGpuTrainer {
  std::unique_ptr<cuda::CudaTrainerRunner> runner;
  mutable std::recursive_mutex mu;
  int device_id = 0;

  void bind_device() const {
    const cudaError_t err = cudaSetDevice(device_id);
    if (err != cudaSuccess) {
      throw std::runtime_error(std::string("GpuTrainer cudaSetDevice failed: ") + cudaGetErrorString(err));
    }
  }
};

}  // namespace

void bind_cuda_trainer(py::module_& m) {
  py::class_<PyGpuTrainer, std::shared_ptr<PyGpuTrainer>>(m, "GpuTrainer")
      .def(py::init([](const opt::FermiNetConfig& cfg, const std::string& precision, int device_id, std::uint64_t seed,
                       bool verbose, bool write_outputs, int print_every, std::size_t workspace_mib) {
             cuda::GpuTrainerOptions o;
             o.seed = seed;
             o.device_id = device_id;
             o.precision = cuda::parse_cuda_precision(precision);
             o.verbose = verbose;
             o.write_outputs = write_outputs;
             o.print_every = print_every;
             if (workspace_mib > ((std::numeric_limits<std::size_t>::max)() >> 20)) {
               throw std::invalid_argument("workspace_mib is too large");
             }
             o.workspace_bytes = workspace_mib << 20;
             py::gil_scoped_release nogil;
             auto t = std::make_shared<PyGpuTrainer>();
             t->device_id = device_id;
             t->bind_device();
             t->runner = std::make_unique<cuda::CudaTrainerRunner>(cfg, o);
             return t;
           }),
           py::arg("config"), py::arg("precision") = "fp32", py::arg("device_id") = 0, py::arg("seed") = 42,
           py::arg("verbose") = true, py::arg("write_outputs") = false, py::arg("print_every") = 10,
           py::arg("workspace_mib") = 0)
      .def(
          "set_scf",
          [](PyGpuTrainer& t, std::shared_ptr<ham::ScfWavefunction> scf) {
            if (!scf)
              throw std::invalid_argument("GpuTrainer.set_scf: scf_wavefunction must not be None");
            const auto spec = scf->spec();
            py::gil_scoped_release g;
            std::lock_guard<std::recursive_mutex> lk(t.mu);
            t.bind_device();
            t.runner->set_scf_spec(spec);
          },
          py::arg("scf_wavefunction").none(false))
      .def(
          "set_fde",
          [](PyGpuTrainer& t, const ham::FDEPotentialSpec& fde) {
            py::gil_scoped_release g;
            std::lock_guard<std::recursive_mutex> lk(t.mu);
            t.bind_device();
            t.runner->set_fde_spec(fde);
          },
          py::arg("fde_spec"))
      .def(
          "update_fde",
          [](PyGpuTrainer& t, const ham::FDEPotentialSpec& fde) {
            py::gil_scoped_release g;
            std::lock_guard<std::recursive_mutex> lk(t.mu);
            t.bind_device();
            t.runner->update_fde(fde);
          },
          py::arg("fde_spec"))
      .def(
          "set_custom_ecp",
          [](PyGpuTrainer& t, const std::string& sym, const ham::ECPAtomSpec& spec) {
            py::gil_scoped_release g;
            std::lock_guard<std::recursive_mutex> lk(t.mu);
            t.bind_device();
            t.runner->set_custom_ecp(sym, spec);
          },
          py::arg("symbol"), py::arg("ecp_spec"))
      .def(
          "set_custom_ecps",
          [](PyGpuTrainer& t, std::unordered_map<std::string, ham::ECPAtomSpec> specs) {
            py::gil_scoped_release g;
            std::lock_guard<std::recursive_mutex> lk(t.mu);
            t.bind_device();
            t.runner->set_custom_ecps(std::move(specs));
          },
          py::arg("custom_ecps"))
      .def(
          "set_pp_per_element",
          [](PyGpuTrainer& t, std::unordered_map<std::string, std::string> pp_map) {
            py::gil_scoped_release g;
            std::lock_guard<std::recursive_mutex> lk(t.mu);
            t.bind_device();
            t.runner->set_pp_per_element(std::move(pp_map));
          },
          py::arg("pp_per_element"))
      .def(
          "set_core_hole",
          [](PyGpuTrainer& t, const ham::CoreOrbitalSpec& orb) {
            py::gil_scoped_release g;
            std::lock_guard<std::recursive_mutex> lk(t.mu);
            t.bind_device();
            t.runner->set_core_hole_spec(orb);
          },
          py::arg("orbital"))
      .def_property_readonly("has_core_hole",
                             [](const PyGpuTrainer& t) {
                               py::gil_scoped_release g;
                               std::lock_guard<std::recursive_mutex> lk(t.mu);
                               return t.runner->has_core_hole();
                             })
      .def(
          "set_anchor_references",
          [](PyGpuTrainer& t, std::vector<std::shared_ptr<const Wavefunction>> refs,
             std::shared_ptr<const Wavefunction> pretrain_target_ref) {
            for (std::size_t i = 0; i < refs.size(); ++i) {
              if (!refs[i]) {
                throw std::invalid_argument("GpuTrainer.set_anchor_references: refs elements must not be None");
              }
            }
            py::gil_scoped_release g;
            std::lock_guard<std::recursive_mutex> lk(t.mu);
            t.bind_device();
            t.runner->set_anchor_references(std::move(refs), std::move(pretrain_target_ref));
          },
          py::arg("refs").none(false), py::arg("pretrain_target_ref") = nullptr)
      .def(
          "set_point_group_symmetry",
          [](PyGpuTrainer& t, vmc::PointGroupSymmetryConfig symm_cfg) {
            py::gil_scoped_release g;
            std::lock_guard<std::recursive_mutex> lk(t.mu);
            t.bind_device();
            t.runner->set_point_group_symmetry(std::move(symm_cfg));
          },
          py::arg("symmetry_config"))
      .def(
          "set_spinor_ghf",
          [](PyGpuTrainer& t, ham::SpinorGhfSpec ghf_spec) {
            py::gil_scoped_release g;
            std::lock_guard<std::recursive_mutex> lk(t.mu);
            t.bind_device();
            t.runner->set_spinor_ghf_spec(std::move(ghf_spec));
          },
          py::arg("ghf_spec"))
      .def(
          "set_custom_so_ecp",
          [](PyGpuTrainer& t, std::unordered_map<std::string, ham::SOECPAtomSpec> so_ecp_specs) {
            py::gil_scoped_release g;
            std::lock_guard<std::recursive_mutex> lk(t.mu);
            t.bind_device();
            t.runner->set_custom_so_ecp_specs(std::move(so_ecp_specs));
          },
          py::arg("so_ecp_specs"))
      .def(
          "evaluate_excited_diagnostics",
          [](PyGpuTrainer& t, std::size_t n_energy, std::size_t n_guide, bool promote_fp64) {
            cuda::GpuPostConvergenceReport rep;
            {
              py::gil_scoped_release g;
              std::lock_guard<std::recursive_mutex> lk(t.mu);
              t.bind_device();
              rep = t.runner->evaluate_excited_diagnostics(n_energy, n_guide, promote_fp64);
            }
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
              if (a.delta_E_j.has_value())
                ad["delta_E_j"] = *a.delta_E_j;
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
          py::arg("n_energy_samples") = 2048, py::arg("n_guide_samples") = 2048, py::arg("promote_fp64") = true)
      .def("initialize",
           [](PyGpuTrainer& t) {
             py::gil_scoped_release g;
             std::lock_guard<std::recursive_mutex> lk(t.mu);
             t.bind_device();
             t.runner->initialize();
           })
      .def(
          "pretrain",
          [](PyGpuTrainer& t, int iters) {
            vmc::PretrainHistory h;
            {
              py::gil_scoped_release g;
              std::lock_guard<std::recursive_mutex> lk(t.mu);
              t.bind_device();
              h = t.runner->pretrain(iters);
            }
            return h.losses;
          },
          py::arg("iterations") = -1)
      .def(
          "burn_in",
          [](PyGpuTrainer& t, int steps) {
            py::gil_scoped_release g;
            std::lock_guard<std::recursive_mutex> lk(t.mu);
            t.bind_device();
            t.runner->burn_in(steps);
          },
          py::arg("steps") = -1)
      .def(
          "warmup_curvature",
          [](PyGpuTrainer& t, int steps) {
            py::gil_scoped_release g;
            std::lock_guard<std::recursive_mutex> lk(t.mu);
            t.bind_device();
            t.runner->warmup_curvature(steps);
          },
          py::arg("steps") = 10)
      .def("step",
           [](PyGpuTrainer& t) {
             train::TrainStepStats s;
             {
               py::gil_scoped_release g;
               std::lock_guard<std::recursive_mutex> lk(t.mu);
               t.bind_device();
               s = t.runner->step();
             }
             return step_stats_dict(s);
           })
      .def(
          "run",
          [](PyGpuTrainer& t, long long n) {
            std::vector<train::TrainStepStats> h;
            {
              py::gil_scoped_release g;
              std::lock_guard<std::recursive_mutex> lk(t.mu);
              t.bind_device();
              h = t.runner->run(n);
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
           [](PyGpuTrainer& t) {
             py::gil_scoped_release g;
             std::lock_guard<std::recursive_mutex> lk(t.mu);
             t.bind_device();
             return t.runner->evaluate_energy();
           })
      .def("evaluate_ema_energy",
           [](PyGpuTrainer& t) {
             py::gil_scoped_release g;
             std::lock_guard<std::recursive_mutex> lk(t.mu);
             t.bind_device();
             return t.runner->evaluate_ema_energy();
           })
      .def(
          "evaluate_energy_matrix",
          [](PyGpuTrainer& t, int num_sweeps, int mcmc_steps_per_sweep, bool use_ema, bool promote_fp64) {
            train::MultiStateEnergyMatrixReport rep;
            {
              py::gil_scoped_release g;
              std::lock_guard<std::recursive_mutex> lk(t.mu);
              t.bind_device();
              rep = t.runner->evaluate_energy_matrix(num_sweeps, mcmc_steps_per_sweep, use_ema, promote_fp64);
            }
            return energy_matrix_report_dict(rep);
          },
          py::arg("num_sweeps") = 1, py::arg("mcmc_steps_per_sweep") = -1, py::arg("use_ema") = false,
          py::arg("promote_fp64") = false,
          "Evaluate full S x S NES-VMC energy matrix E[Psi^{-1} H Psi] in VRAM and diagonalize with jackknife SEs")
      .def("evaluate_core_hole",
           [](PyGpuTrainer& t) {
             ham::CoreHoleBatchSummary s;
             {
               py::gil_scoped_release g;
               std::lock_guard<std::recursive_mutex> lk(t.mu);
               t.bind_device();
               s = t.runner->evaluate_core_hole();
             }
             return core_hole_summary_dict(s);
           })
      .def("det_diagnostics",
           [](PyGpuTrainer& t) {
             cuda::GpuDetDiagnostics s;
             {
               py::gil_scoped_release g;
               std::lock_guard<std::recursive_mutex> lk(t.mu);
               t.bind_device();
               s = t.runner->det_diagnostics();
             }
             return det_diagnostics_dict(s);
           })
      .def(
          "benchmark",
          [](PyGpuTrainer& t, int iters) {
            train::BenchmarkReport r;
            {
              py::gil_scoped_release g;
              std::lock_guard<std::recursive_mutex> lk(t.mu);
              t.bind_device();
              r = t.runner->benchmark(iters);
            }
            return bench_report_dict(r);
          },
          py::arg("iters") = 5)
      .def(
          "save_checkpoint",
          [](PyGpuTrainer& t, const std::string& dir) {
            py::gil_scoped_release g;
            std::lock_guard<std::recursive_mutex> lk(t.mu);
            t.bind_device();
            return t.runner->save_checkpoint(dir);
          },
          py::arg("dir") = "")
      .def(
          "restore_checkpoint",
          [](PyGpuTrainer& t, const std::string& path) {
            py::gil_scoped_release g;
            std::lock_guard<std::recursive_mutex> lk(t.mu);
            t.bind_device();
            return t.runner->restore_checkpoint(path);
          },
          py::arg("path"))
      .def_property_readonly("step_index",
                             [](const PyGpuTrainer& t) {
                               py::gil_scoped_release g;
                               std::lock_guard<std::recursive_mutex> lk(t.mu);
                               return t.runner->current_step();
                             })
      .def_property_readonly("num_params",
                             [](const PyGpuTrainer& t) {
                               py::gil_scoped_release g;
                               std::lock_guard<std::recursive_mutex> lk(t.mu);
                               return t.runner->num_params();
                             })
      .def_property_readonly("lifecycle_phase_name",
                             [](const PyGpuTrainer& t) {
                               py::gil_scoped_release g;
                               std::lock_guard<std::recursive_mutex> lk(t.mu);
                               return t.runner->lifecycle_phase_name();
                             })
      .def_property_readonly("lifecycle_transitions",
                             [](const PyGpuTrainer& t) {
                               std::vector<opt::LifecycleTransitionEvent> events;
                               {
                                 py::gil_scoped_release g;
                                 std::lock_guard<std::recursive_mutex> lk(t.mu);
                                 events = t.runner->lifecycle_transitions();
                               }
                               py::list out;
                               for (const auto& ev : events) {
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
      .def_property_readonly(
          "system",
          [](const PyGpuTrainer& t) {
            py::gil_scoped_release g;
            std::lock_guard<std::recursive_mutex> lk(t.mu);
            return t.runner->system();
          },
          py::return_value_policy::copy)
      .def_property_readonly("device_name",
                             [](const PyGpuTrainer& t) {
                               py::gil_scoped_release g;
                               std::lock_guard<std::recursive_mutex> lk(t.mu);
                               return t.runner->device_name();
                             })
      .def_property_readonly("precision",
                             [](const PyGpuTrainer& t) {
                               py::gil_scoped_release g;
                               std::lock_guard<std::recursive_mutex> lk(t.mu);
                               return std::string(cuda::cuda_precision_name(t.runner->precision()));
                             })
      .def_property(
          "walkers",
          [](PyGpuTrainer& t) {
            core::Tensor<double> w;
            {
              py::gil_scoped_release g;
              std::lock_guard<std::recursive_mutex> lk(t.mu);
              t.bind_device();
              w = t.runner->download_walkers();
            }
            return tensor_to_np(w);
          },
          [](PyGpuTrainer& t, F64Array w) {
            const double* ptr = w.data();
            const std::size_t n = static_cast<std::size_t>(w.size());
            py::gil_scoped_release g;
            std::lock_guard<std::recursive_mutex> lk(t.mu);
            t.bind_device();
            t.runner->upload_walkers(ptr, n);
          })
      .def_property(
          "params",
          [](PyGpuTrainer& t) {
            std::vector<double> p;
            {
              py::gil_scoped_release g;
              std::lock_guard<std::recursive_mutex> lk(t.mu);
              t.bind_device();
              p = t.runner->download_params();
            }
            return vec_to_np(p);
          },
          [](PyGpuTrainer& t, F64Array p) {
            const double* ptr = p.data();
            const std::size_t n = static_cast<std::size_t>(p.size());
            py::gil_scoped_release g;
            std::lock_guard<std::recursive_mutex> lk(t.mu);
            t.bind_device();
            t.runner->upload_params(ptr, n);
          })
      .def_property(
          "spins",
          [](PyGpuTrainer& t) {
            core::Tensor<double> s;
            {
              py::gil_scoped_release g;
              std::lock_guard<std::recursive_mutex> lk(t.mu);
              t.bind_device();
              s = t.runner->download_spins();
            }
            return tensor_to_np(s);
          },
          [](PyGpuTrainer& t, F64Array s) {
            const double* ptr = s.data();
            const std::size_t n = static_cast<std::size_t>(s.size());
            py::gil_scoped_release g;
            std::lock_guard<std::recursive_mutex> lk(t.mu);
            t.bind_device();
            t.runner->upload_spins(ptr, n);
          })
      .def_property_readonly("ema_params",
                             [](const PyGpuTrainer& t) {
                               std::vector<double> p;
                               {
                                 py::gil_scoped_release g;
                                 std::lock_guard<std::recursive_mutex> lk(t.mu);
                                 p = t.runner->ema_params();
                               }
                               return vec_to_np(p);
                             })
      .def_property_readonly("local_energies", [](PyGpuTrainer& t) {
        std::vector<double> el;
        {
          py::gil_scoped_release g;
          std::lock_guard<std::recursive_mutex> lk(t.mu);
          t.bind_device();
          el = t.runner->download_local_energies();
        }
        return vec_to_np(el);
      });
}

#else

void bind_cuda_trainer(py::module_&) {}

#endif  // FERMINET_HAS_CUDA_TRAIN

}  // namespace ferminet::bindings
