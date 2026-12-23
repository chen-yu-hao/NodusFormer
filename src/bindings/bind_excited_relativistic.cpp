#include "bindings_common.hpp"

#include "ferminet/core/parallel.hpp"
#include "ferminet/ham/relativistic.hpp"
#include "ferminet/net/spinor.hpp"
#include "ferminet/net/symmetry.hpp"
#include "ferminet/vmc/anchors.hpp"

namespace ferminet::bindings {

void bind_excited_relativistic(py::module_& m) {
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

  m.def("build_ao_params", [](const SystemSpec& sys, const std::vector<vmc::BasisShellSpec>& shells, bool is_cart) {
          py::gil_scoped_release nogil;
          return vmc::build_ao_params(sys, shells, is_cart);
        },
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
          const core::ConstMatrixView cm(
              ci_mat.data(), static_cast<std::size_t>(ci_mat.shape(0)),
              static_cast<std::size_t>(ci_mat.shape(1)));
          py::gil_scoped_release nogil;
          return vmc::determinants_from_ci_matrix(
              cm, n_cas, n_elec_cas_a, n_elec_cas_b, n_core, prune_tol, normalize_ci);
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
            py::gil_scoped_release nogil;
            return vmc::build_ref_params(ao, ma, ma, dets);
          }
          F64Array mb_arr = mo_b.cast<F64Array>();
          if (mb_arr.ndim() != 2) throw std::invalid_argument("mo_coeff_beta must be 2D [nao, nmo]");
          const core::ConstMatrixView mb(
              mb_arr.data(), static_cast<std::size_t>(mb_arr.shape(0)), static_cast<std::size_t>(mb_arr.shape(1)));
          py::gil_scoped_release nogil;
          return vmc::build_ref_params(ao, ma, mb, dets);
        },
        py::arg("ao_params"), py::arg("mo_coeff_alpha"), py::arg("mo_coeff_beta") = py::none(),
        py::arg("dets") = vmc::CanonicalDeterminants{});

  py::class_<vmc::BasisAnchorWavefunction, Wavefunction, std::shared_ptr<vmc::BasisAnchorWavefunction>>(
      m, "BasisAnchorWavefunction")
      .def(py::init([](SystemSpec sys, vmc::RefWavefunctionParams ref_params) {
             py::gil_scoped_release nogil;
             return std::make_shared<vmc::BasisAnchorWavefunction>(std::move(sys), std::move(ref_params));
           }),
           py::arg("system"), py::arg("ref_params"))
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
             py::gil_scoped_release nogil;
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
             if (determinants < 0 || num_layers < 0 || num_heads < 0 || heads_dim < 0) {
               throw std::invalid_argument("SpinorWavefunction dims must be >= 0");
             }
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
             for (int d : mlp_hidden_dims) {
               if (d < 0) throw std::invalid_argument("mlp_hidden_dims must be >= 0");
               c.mlp_hidden_dims.push_back(static_cast<std::size_t>(d));
             }
             c.zora_features = zora_features;
             py::gil_scoped_release nogil;
             return std::make_shared<net::SpinorWavefunction>(sys, std::move(c), seed);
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
             const std::size_t ndim = checked_coord_ndim(wf.system());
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
                     core::ConstMatrixView(X.row_ptr(w), ne, ndim), S.row_ptr(w), arena);
                 pph[w] = p.sign_or_phase;
                 pla[w] = p.log_abs;
               });
             }
             return py::make_tuple(ph, la);
           }, py::arg("positions"), py::arg("spins"))
      .def("bp_so_2e_observable", [](const net::SpinorWavefunction& wf, F64Array pos, F64Array spins,
                                     double switch_width, double speed_of_light, bool marginalize_spins) {
             const std::size_t ndim = checked_coord_ndim(wf.system());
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
                     wf, core::ConstMatrixView(X.row_ptr(w), ne, ndim), S.row_ptr(w),
                     switch_width, speed_of_light, marginalize_spins, arena);
                 po[3 * w + 0] = r.sso;
                 po[3 * w + 1] = r.soo;
                 po[3 * w + 2] = r.total;
               });
             }
             return obs;
           }, py::arg("positions"), py::arg("spins"), py::arg("switch_width") = 0.0,
           py::arg("speed_of_light") = ham::kSpeedOfLight, py::arg("marginalize_spins") = false);
}

}  // namespace ferminet::bindings
