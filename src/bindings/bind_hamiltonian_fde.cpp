#include "bindings_common.hpp"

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
#include "ferminet/net/spinor.hpp"

namespace ferminet::bindings {

namespace {

inline std::array<int, 3> checked_grid_shape(py::ssize_t nx,
                                             py::ssize_t ny,
                                             py::ssize_t nz,
                                             const char* name) {
  constexpr py::ssize_t kIntMax = static_cast<py::ssize_t>((std::numeric_limits<int>::max)());
  if (nx < 0 || ny < 0 || nz < 0 || nx > kIntMax || ny > kIntMax || nz > kIntMax) {
    throw std::invalid_argument(std::string(name) + ": grid dimensions must be in [0, INT_MAX]");
  }
  const std::size_t ux = static_cast<std::size_t>(nx);
  const std::size_t uy = static_cast<std::size_t>(ny);
  const std::size_t uz = static_cast<std::size_t>(nz);
  constexpr std::size_t kMaxElems =
      static_cast<std::size_t>((std::numeric_limits<py::ssize_t>::max)()) / sizeof(double);
  if (ux > 0 && uy > kMaxElems / ux) {
    throw std::invalid_argument(std::string(name) + ": grid element count overflow");
  }
  const std::size_t xy = ux * uy;
  if (xy > 0 && uz > kMaxElems / xy) {
    throw std::invalid_argument(std::string(name) + ": grid element count overflow");
  }
  return {static_cast<int>(nx), static_cast<int>(ny), static_cast<int>(nz)};
}

inline std::size_t checked_grid_total(const std::array<int, 3>& sh, const char* name) {
  (void)checked_grid_shape(sh[0], sh[1], sh[2], name);
  return static_cast<std::size_t>(sh[0]) * static_cast<std::size_t>(sh[1]) *
         static_cast<std::size_t>(sh[2]);
}

inline F64Array checked_vec_to_3d_array(const std::vector<double>& vec,
                                        const std::array<int, 3>& sh,
                                        const char* name,
                                        bool allow_empty) {
  const std::size_t expected = checked_grid_total(sh, name);
  if (vec.empty() && allow_empty) {
    F64Array out({static_cast<py::ssize_t>(sh[0]),
                  static_cast<py::ssize_t>(sh[1]),
                  static_cast<py::ssize_t>(sh[2])});
    if (expected > 0) std::fill_n(out.mutable_data(), expected, 0.0);
    return out;
  }
  if (vec.size() != expected) {
    throw std::invalid_argument(std::string(name) + ": data size (" +
                                std::to_string(vec.size()) +
                                ") does not match grid_shape product (" +
                                std::to_string(expected) + ")");
  }
  F64Array out({static_cast<py::ssize_t>(sh[0]),
                static_cast<py::ssize_t>(sh[1]),
                static_cast<py::ssize_t>(sh[2])});
  if (!vec.empty()) std::copy(vec.begin(), vec.end(), out.mutable_data());
  return out;
}

inline F64Array checked_vec_to_nx3_array(const std::vector<double>& vec, const char* name) {
  if (vec.size() % 3 != 0) {
    throw std::invalid_argument(std::string(name) + ": vector length (" +
                                std::to_string(vec.size()) + ") must be a multiple of 3");
  }
  const py::ssize_t rows = static_cast<py::ssize_t>(vec.size() / 3);
  F64Array out({rows, py::ssize_t(3)});
  if (!vec.empty()) std::copy(vec.begin(), vec.end(), out.mutable_data());
  return out;
}

}  // namespace

void bind_hamiltonian_fde(py::module_& m) {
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
      .def_static("sto3g", [](const SystemSpec& sys, bool cartesian) {
             py::gil_scoped_release nogil;
             return ham::AOBasis::sto3g(sys, cartesian);
           }, py::arg("system"), py::arg("cartesian") = false)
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
           "Append a GTO shell.")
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
               if (nao > 0) {
                 const double* pcoords = coords.data();
                 double* pout = out.mutable_data();
                 py::gil_scoped_release nogil;
                 basis.eval_ao(pcoords, pout);
               }
               return out;
             }
             if (coords.ndim() != 2 || coords.shape(1) != 3) {
               throw std::invalid_argument("AOBasis.eval_ao: coords must have shape (N_pts, 3)");
             }
             const std::size_t n_pts = static_cast<std::size_t>(coords.shape(0));
             F64Array out({static_cast<py::ssize_t>(n_pts), static_cast<py::ssize_t>(nao)});
             if (n_pts > 0 && nao > 0) {
               const double* pcoords = coords.data();
               double* pout = out.mutable_data();
               py::gil_scoped_release nogil;
               basis.eval_ao_batch(core::ConstMatrixView(pcoords, n_pts, 3),
                                   core::MatrixView<double>(pout, n_pts, nao));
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
             double* pout = out.mutable_data();
             {
               py::gil_scoped_release nogil;
               b.eval_ao_batch(P, core::MatrixView<double>(pout, N, nao));
             }
             return out;
           }, py::arg("points"));

  py::class_<ham::ScfWavefunction, Wavefunction, std::shared_ptr<ham::ScfWavefunction>>(m, "ScfWavefunction")
      .def(py::init([](const SystemSpec& sys, F64Array mo_alpha, py::object mo_beta) {
             ham::ScfSpec spec;
             spec.system = sys;
             if (mo_alpha.ndim() != 2) throw std::invalid_argument("mo_coeff_alpha must be [nao, nmo]");
             spec.mo_coeff_alpha.resize({static_cast<std::size_t>(mo_alpha.shape(0)),
                                         static_cast<std::size_t>(mo_alpha.shape(1))}, false);
             std::copy(mo_alpha.data(), mo_alpha.data() + mo_alpha.size(), spec.mo_coeff_alpha.data());
             if (!mo_beta.is_none()) {
               F64Array mb = mo_beta.cast<F64Array>();
               if (mb.ndim() != 2) throw std::invalid_argument("mo_coeff_beta must be [nao, nmo]");
               spec.restricted = false;
               spec.mo_coeff_beta.resize({static_cast<std::size_t>(mb.shape(0)),
                                          static_cast<std::size_t>(mb.shape(1))}, false);
               std::copy(mb.data(), mb.data() + mb.size(), spec.mo_coeff_beta.data());
             }
             py::gil_scoped_release nogil;
             spec.basis = ham::AOBasis::sto3g(sys);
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
             spec.mo_coeff_alpha.resize({static_cast<std::size_t>(mo_alpha.shape(0)),
                                         static_cast<std::size_t>(mo_alpha.shape(1))}, false);
             std::copy(mo_alpha.data(), mo_alpha.data() + mo_alpha.size(), spec.mo_coeff_alpha.data());
             if (!mo_beta.is_none()) {
               F64Array mb = mo_beta.cast<F64Array>();
               if (mb.ndim() != 2) throw std::invalid_argument("mo_coeff_beta must be [nao, nmo]");
               spec.restricted = false;
               spec.mo_coeff_beta.resize({static_cast<std::size_t>(mb.shape(0)),
                                          static_cast<std::size_t>(mb.shape(1))}, false);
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
             py::gil_scoped_release nogil;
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
          const bool has_basis = !basis_obj.is_none();
          ham::AOBasis basis = has_basis ? basis_obj.cast<ham::AOBasis>() : ham::AOBasis();
          ham::CisdOptions opts;
          opts.hf.restricted = restricted;
          opts.max_dets = max_dets;
          opts.include_doubles = include_doubles;
          ham::CisdResult res;
          {
            py::gil_scoped_release g;
            if (!has_basis) basis = ham::AOBasis::sto3g(sys, false);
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
          const double* ptr = e_mat.data();
          core::linalg::RealEigResult eig;
          double asym_sq = 0.0;
          {
            py::gil_scoped_release g;
            eig = core::linalg::eig_real(core::ConstMatrixView(ptr, S, S));
            for (std::size_t r = 0; r < S; ++r) {
              for (std::size_t c = 0; c < S; ++c) {
                const double diff = ptr[r * S + c] - ptr[c * S + r];
                asym_sq += diff * diff;
              }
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
          const std::array<int, 3> sh = checked_grid_shape(
              values_3d.shape(0), values_3d.shape(1), values_3d.shape(2), "prefilter_cubic_bspline_3d");
          const double* vdata = values_3d.data();
          std::vector<double> coeffs;
          {
            py::gil_scoped_release nogil;
            coeffs = ham::prefilter_cubic_bspline_3d(vdata, sh);
          }
          F64Array out({static_cast<py::ssize_t>(sh[0]),
                        static_cast<py::ssize_t>(sh[1]),
                        static_cast<py::ssize_t>(sh[2])});
          if (!coeffs.empty()) std::copy(coeffs.begin(), coeffs.end(), out.mutable_data());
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
      spec.grid_shape = checked_grid_shape(
          bs.shape(0), bs.shape(1), bs.shape(2), "bspline_coeffs_3d");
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
      const auto bsh = checked_grid_shape(
          bsb.shape(0), bsb.shape(1), bsb.shape(2), "bspline_coeffs_beta_3d");
      if (bsh != spec.grid_shape) {
        throw std::invalid_argument("bspline_coeffs_beta_3d shape must match bspline_coeffs_3d");
      }
      spec.bspline_coeffs_beta_3d.assign(bsb.data(), bsb.data() + bsb.size());
    } else {
      spec.bspline_coeffs_beta_3d.clear();
    }

    std::size_t nn = 0;
    if (!near_Z_B.is_none()) {
      F64Array zb = near_Z_B.cast<F64Array>();
      if (zb.ndim() != 1) throw std::invalid_argument("near_Z_B must be 1D");
      nn = static_cast<std::size_t>(zb.size());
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
        if (mu.ndim() != 2 || mu.shape(1) != 3 || static_cast<std::size_t>(mu.shape(0)) != nn) {
          throw std::invalid_argument("near_mu_cons must have shape (N_near, 3)");
        }
        spec.near_mu_cons.assign(mu.data(), mu.data() + mu.size());
      }
    } else {
      spec.near_mu_cons.clear();
    }

    if (!near_species_idx.is_none()) {
      auto sp_arr = near_species_idx.cast<py::array_t<int, py::array::c_style | py::array::forcecast>>();
      if (sp_arr.size() > 0 &&
          (sp_arr.ndim() != 1 || static_cast<std::size_t>(sp_arr.size()) != nn)) {
        throw std::invalid_argument("near_species_idx must have shape (N_near,)");
      }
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
        constexpr py::ssize_t kIntMax = static_cast<py::ssize_t>((std::numeric_limits<int>::max)());
        if (ut.ndim() == 1) {
          if (ut.shape(0) > kIntMax) throw std::invalid_argument("u_sr_table knots exceeds INT_MAX");
          spec.u_sr_n_species = 1;
          spec.u_sr_n_knots = static_cast<int>(ut.shape(0));
        } else if (ut.ndim() == 2) {
          if (ut.shape(0) > kIntMax || ut.shape(1) > kIntMax) {
            throw std::invalid_argument("u_sr_table shape exceeds INT_MAX");
          }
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
          if (rc_arr.ndim() != 1) throw std::invalid_argument("u_sr_r_cut must be scalar or 1D");
          if (rc_arr.size() == 1 && spec.u_sr_n_species > 1) {
            spec.u_sr_r_cut.assign(static_cast<std::size_t>(spec.u_sr_n_species), rc_arr.data()[0]);
          } else if (static_cast<int>(rc_arr.size()) == spec.u_sr_n_species) {
            spec.u_sr_r_cut.assign(rc_arr.data(), rc_arr.data() + rc_arr.size());
          } else {
            throw std::invalid_argument("u_sr_r_cut length must match u_sr_n_species");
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
      if (utb.size() > 0 && static_cast<std::size_t>(utb.size()) != spec.u_sr_table.size()) {
        throw std::invalid_argument("u_sr_table_beta size must match u_sr_table");
      }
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
        spec.macro_grid_shape = checked_grid_shape(
            mv.shape(0), mv.shape(1), mv.shape(2), "macro_v_3d");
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
             spec.grid_shape = checked_grid_shape(
                 v_emb_3d.shape(0), v_emb_3d.shape(1), v_emb_3d.shape(2), "v_emb_3d");
             spec.v_emb_3d.assign(v_emb_3d.data(), v_emb_3d.data() + v_emb_3d.size());
             if (!v_emb_beta_3d.is_none()) {
               F64Array vb = v_emb_beta_3d.cast<F64Array>();
               if (vb.ndim() != 3) throw std::invalid_argument("v_emb_beta_3d must be 3D");
               const auto bsh = checked_grid_shape(
                   vb.shape(0), vb.shape(1), vb.shape(2), "v_emb_beta_3d");
               if (bsh != spec.grid_shape) {
                 throw std::invalid_argument("v_emb_beta_3d shape must match v_emb_3d");
               }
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
             std::vector<double> new_v_beta = spec.v_emb_beta_3d;
             std::vector<double> new_bs_beta = spec.bspline_coeffs_beta_3d;
             std::vector<double> new_u_beta = spec.u_sr_table_beta;

             if (!v_emb_beta_3d.is_none()) {
               F64Array vb = v_emb_beta_3d.cast<F64Array>();
               if (vb.ndim() != 3) throw std::invalid_argument("v_emb_beta_3d must be 3D");
               const auto bsh = checked_grid_shape(
                   vb.shape(0), vb.shape(1), vb.shape(2), "v_emb_beta_3d");
               if (bsh != spec.grid_shape) {
                 throw std::invalid_argument("v_emb_beta_3d shape must match grid_shape");
               }
               new_v_beta.assign(vb.data(), vb.data() + vb.size());
             }
             if (!bspline_coeffs_beta_3d.is_none()) {
               F64Array bsb = bspline_coeffs_beta_3d.cast<F64Array>();
               if (bsb.ndim() != 3) throw std::invalid_argument("bspline_coeffs_beta_3d must be 3D");
               const auto bsh = checked_grid_shape(
                   bsb.shape(0), bsb.shape(1), bsb.shape(2), "bspline_coeffs_beta_3d");
               if (bsh != spec.grid_shape) {
                 throw std::invalid_argument("bspline_coeffs_beta_3d shape must match grid_shape");
               }
               new_bs_beta.assign(bsb.data(), bsb.data() + bsb.size());
             }
             if (!u_sr_table_beta.is_none()) {
               F64Array utb = u_sr_table_beta.cast<F64Array>();
               if (utb.size() > 0 && static_cast<std::size_t>(utb.size()) != spec.u_sr_table.size()) {
                 throw std::invalid_argument("u_sr_table_beta size must match u_sr_table");
               }
               new_u_beta.assign(utb.data(), utb.data() + utb.size());
             }
             ham::FDEPotentialSpec tmp = spec;
             tmp.n_alpha = n_alpha;
             tmp.v_emb_beta_3d = std::move(new_v_beta);
             tmp.bspline_coeffs_beta_3d = std::move(new_bs_beta);
             tmp.u_sr_table_beta = std::move(new_u_beta);
             tmp.validate();
             spec = std::move(tmp);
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
             if (r_atoms_A.is_none() != z_atoms_A.is_none()) {
               throw std::invalid_argument(
                   "set_polarizable: r_atoms_A and z_atoms_A must both be provided or both be None");
             }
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
             if (pol_coords.ndim() != 2 || static_cast<std::size_t>(pol_coords.shape(0)) != np ||
                 pol_coords.shape(1) != 3) {
               throw std::invalid_argument("pol_coords must have shape (N_pol, 3)");
             }
             if (pol_mu_induced_mean.ndim() != 2 ||
                 static_cast<std::size_t>(pol_mu_induced_mean.shape(0)) != np ||
                 pol_mu_induced_mean.shape(1) != 3) {
               throw std::invalid_argument("pol_mu_induced_mean must have shape (N_pol, 3)");
             }

             ham::FDEPotentialSpec tmp = spec;
             tmp.pol_coords.assign(pol_coords.data(), pol_coords.data() + pol_coords.size());
             tmp.pol_alpha.assign(pol_alpha.data(), pol_alpha.data() + pol_alpha.size());
             tmp.pol_mu_induced_mean.assign(
                 pol_mu_induced_mean.data(), pol_mu_induced_mean.data() + pol_mu_induced_mean.size());
             if (!pol_E_mean.is_none()) {
               F64Array em = pol_E_mean.cast<F64Array>();
               if (em.ndim() != 2 || static_cast<std::size_t>(em.shape(0)) != np || em.shape(1) != 3) {
                 throw std::invalid_argument("pol_E_mean must have shape (N_pol, 3)");
               }
               tmp.pol_E_mean.assign(em.data(), em.data() + em.size());
             } else {
               tmp.pol_E_mean.clear();
             }
             if (!r_atoms_A.is_none() && !z_atoms_A.is_none()) {
               F64Array ra = r_atoms_A.cast<F64Array>();
               F64Array za = z_atoms_A.cast<F64Array>();
               if (za.ndim() != 1) throw std::invalid_argument("z_atoms_A must be 1D");
               if (za.size() == 0) {
                 if (ra.size() != 0) throw std::invalid_argument("r_atoms_A must be empty when z_atoms_A is empty");
               } else if (ra.ndim() != 2 || ra.shape(0) != za.size() || ra.shape(1) != 3) {
                 throw std::invalid_argument("r_atoms_A must have shape (N_A_atoms, 3)");
               }
               tmp.pol_r_atoms_A.assign(ra.data(), ra.data() + ra.size());
               tmp.pol_z_atoms_A.assign(za.data(), za.data() + za.size());
             } else {
               tmp.pol_r_atoms_A.clear();
               tmp.pol_z_atoms_A.clear();
             }
             tmp.pol_thole_a = pol_thole_a;
             tmp.pol_cp_factor = pol_cp_factor;
             tmp.pol_self_energy = pol_self_energy;
             tmp.validate();
             spec = std::move(tmp);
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
      .def_property(
          "grid_shape",
          [](const ham::FDEPotentialSpec& s) { return s.grid_shape; },
          [](ham::FDEPotentialSpec& s, std::array<long long, 3> sh) {
            s.grid_shape = checked_grid_shape(
                static_cast<py::ssize_t>(sh[0]),
                static_cast<py::ssize_t>(sh[1]),
                static_cast<py::ssize_t>(sh[2]),
                "grid_shape");
          })
      .def_readwrite("box_origin", &ham::FDEPotentialSpec::box_origin)
      .def_readwrite("spacings", &ham::FDEPotentialSpec::spacings)
      .def_property(
          "macro_grid_shape",
          [](const ham::FDEPotentialSpec& s) { return s.macro_grid_shape; },
          [](ham::FDEPotentialSpec& s, std::array<long long, 3> sh) {
            s.macro_grid_shape = checked_grid_shape(
                static_cast<py::ssize_t>(sh[0]),
                static_cast<py::ssize_t>(sh[1]),
                static_cast<py::ssize_t>(sh[2]),
                "macro_grid_shape");
          })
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
            return checked_vec_to_3d_array(s.v_emb_3d, s.grid_shape, "v_emb_3d", true);
          },
          [](ham::FDEPotentialSpec& s, F64Array v) {
            if (v.ndim() != 3) throw std::invalid_argument("v_emb_3d must be 3D");
            s.grid_shape = checked_grid_shape(v.shape(0), v.shape(1), v.shape(2), "v_emb_3d");
            s.v_emb_3d.assign(v.data(), v.data() + v.size());
          })
      .def_property(
          "v_emb_beta_3d",
          [](const ham::FDEPotentialSpec& s) -> py::object {
            if (s.v_emb_beta_3d.empty()) return py::none();
            return checked_vec_to_3d_array(s.v_emb_beta_3d, s.grid_shape, "v_emb_beta_3d", false);
          },
          [](ham::FDEPotentialSpec& s, py::object v) {
            if (v.is_none()) { s.v_emb_beta_3d.clear(); return; }
            F64Array arr = v.cast<F64Array>();
            if (arr.ndim() != 3) throw std::invalid_argument("v_emb_beta_3d must be 3D");
            const auto bsh = checked_grid_shape(arr.shape(0), arr.shape(1), arr.shape(2), "v_emb_beta_3d");
            if (bsh != s.grid_shape) {
              throw std::invalid_argument("v_emb_beta_3d shape must match grid_shape");
            }
            s.v_emb_beta_3d.assign(arr.data(), arr.data() + arr.size());
          })
      .def_property(
          "bspline_coeffs_3d",
          [](const ham::FDEPotentialSpec& s) {
            return checked_vec_to_3d_array(s.bspline_coeffs_3d, s.grid_shape, "bspline_coeffs_3d", true);
          },
          [](ham::FDEPotentialSpec& s, F64Array v) {
            if (v.ndim() != 3) throw std::invalid_argument("bspline_coeffs_3d must be 3D");
            s.grid_shape = checked_grid_shape(v.shape(0), v.shape(1), v.shape(2), "bspline_coeffs_3d");
            s.bspline_coeffs_3d.assign(v.data(), v.data() + v.size());
          })
      .def_property(
          "bspline_coeffs_beta_3d",
          [](const ham::FDEPotentialSpec& s) -> py::object {
            if (s.bspline_coeffs_beta_3d.empty()) return py::none();
            return checked_vec_to_3d_array(
                s.bspline_coeffs_beta_3d, s.grid_shape, "bspline_coeffs_beta_3d", false);
          },
          [](ham::FDEPotentialSpec& s, py::object v) {
            if (v.is_none()) { s.bspline_coeffs_beta_3d.clear(); return; }
            F64Array arr = v.cast<F64Array>();
            if (arr.ndim() != 3) throw std::invalid_argument("bspline_coeffs_beta_3d must be 3D");
            const auto bsh = checked_grid_shape(
                arr.shape(0), arr.shape(1), arr.shape(2), "bspline_coeffs_beta_3d");
            if (bsh != s.grid_shape) {
              throw std::invalid_argument("bspline_coeffs_beta_3d shape must match grid_shape");
            }
            s.bspline_coeffs_beta_3d.assign(arr.data(), arr.data() + arr.size());
          })
      .def_property(
          "macro_v_3d",
          [](const ham::FDEPotentialSpec& s) -> py::object {
            if (s.macro_v_3d.empty()) return py::none();
            return checked_vec_to_3d_array(s.macro_v_3d, s.macro_grid_shape, "macro_v_3d", false);
          },
          [](ham::FDEPotentialSpec& s, py::object v) {
            if (v.is_none()) { s.macro_grid_shape = {0, 0, 0}; s.macro_v_3d.clear(); return; }
            F64Array arr = v.cast<F64Array>();
            if (arr.ndim() != 3) throw std::invalid_argument("macro_v_3d must be 3D");
            s.macro_grid_shape = checked_grid_shape(
                arr.shape(0), arr.shape(1), arr.shape(2), "macro_v_3d");
            s.macro_v_3d.assign(arr.data(), arr.data() + arr.size());
          })
      .def_property(
          "r_atoms_B",
          [](const ham::FDEPotentialSpec& s) {
            return checked_vec_to_nx3_array(s.r_atoms_B, "r_atoms_B");
          },
          [](ham::FDEPotentialSpec& s, F64Array r) {
            if (r.size() == 0) { s.r_atoms_B.clear(); return; }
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
            return checked_vec_to_nx3_array(s.near_r_B, "near_r_B");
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
            return checked_vec_to_nx3_array(s.near_mu_cons, "near_mu_cons");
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
            return checked_vec_to_nx3_array(s.pol_coords, "pol_coords");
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
            return checked_vec_to_nx3_array(s.pol_mu_induced_mean, "pol_mu_induced_mean");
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
            return checked_vec_to_nx3_array(s.pol_E_mean, "pol_E_mean");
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

          const double* pos_ptr = positions.data();
          if (!is_batch) {
            double val = 0.0;
            {
              py::gil_scoped_release nogil;
              ham::FDEEvaluator eval(fde_spec);
              const core::ConstMatrixView R(pos_ptr, ne, 3);
              val = include_const_energy ? eval.eval_total(R, n_alpha)
                                         : eval.eval_electrons_only(R, n_alpha);
            }
            return py::float_(val);
          }

          F64Array out(static_cast<py::ssize_t>(B));
          double* out_ptr = out.mutable_data();
          {
            py::gil_scoped_release nogil;
            ham::FDEEvaluator eval(fde_spec);
            if (B > 0) {
              eval.eval_batch(core::ConstMatrixView(pos_ptr, B, 3 * ne),
                              out_ptr, include_const_energy, 0, n_alpha);
            }
          }
          return out;
        },
        py::arg("positions"),
        py::arg("fde_spec"),
        py::arg("include_const_energy") = false,
        py::arg("batch") = py::none(),
        py::arg("n_alpha") = -1,
        "Evaluate FDE embedding potential sum_i v_emb(r_i) on CPU");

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
             py::gil_scoped_release nogil;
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
      .def_property_readonly("effective_system", &ham::LocalEnergyEvaluator::effective_system,
                             py::return_value_policy::copy)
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
             if (h.effective_system().num_electrons() != wf.system().num_electrons() ||
                 h.effective_system().coord_dim() != wf.system().coord_dim()) {
               throw std::invalid_argument(
                   "LocalEnergyEvaluator.local_energy_spinor: evaluator and wavefunction system dimensions mismatch");
             }
             if (h.options().relativistic == ham::RelativisticHamiltonianKind::kNone) {
               throw std::invalid_argument(
                   "LocalEnergyEvaluator.local_energy_spinor: requires relativistic != 'none'");
             }
             const std::size_t ndim = checked_coord_ndim(wf.system());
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
                 const core::ConstMatrixView R(X.row_ptr(w), ne, ndim);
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
             if (h.effective_system().num_electrons() != wf.system().num_electrons() ||
                 h.effective_system().coord_dim() != wf.system().coord_dim()) {
               throw std::invalid_argument(
                   "LocalEnergyEvaluator.local_energy: evaluator and wavefunction system dimensions mismatch");
             }
             const core::ConstMatrixView X = as_matrix(pos, walker_width(wf));
             F64Array el(static_cast<py::ssize_t>(X.rows()));
             double* pel = el.mutable_data();
             {
               py::gil_scoped_release nogil;
               h.eval_batch(wf, X, seed, step, pel);
             }
             return el;
           }, py::arg("wf"), py::arg("positions"), py::arg("seed") = 0, py::arg("step") = 0)
      .def("breakdown", [](const ham::LocalEnergyEvaluator& h, const Wavefunction& wf, F64Array R, std::uint64_t seed) {
             if (h.effective_system().num_electrons() != wf.system().num_electrons() ||
                 h.effective_system().coord_dim() != wf.system().coord_dim()) {
               throw std::invalid_argument(
                   "LocalEnergyEvaluator.breakdown: evaluator and wavefunction system dimensions mismatch");
             }
             const std::size_t ndim = checked_coord_ndim(wf.system());
             const core::ConstMatrixView Rm = as_matrix(R, ndim);
             if (Rm.rows() != wf.system().num_electrons()) {
               throw std::invalid_argument(
                   "LocalEnergyEvaluator.breakdown: expected R of shape [N_e, ndim]");
             }
             ham::LocalEnergyBreakdown b;
             {
               py::gil_scoped_release nogil;
               core::Arena arena(1 << 22);
               core::PCG64 rng(seed);
               b = h.eval_walker(wf, Rm, rng, arena);
             }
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
               const double* pc = coords.data();
               double v = 0.0;
               {
                 py::gil_scoped_release nogil;
                 v = s.eval_point(pc);
               }
               return py::float_(v);
             }
             if (coords.ndim() != 2 || coords.shape(1) != 3) {
               throw std::invalid_argument("CoreOrbitalSpec.eval_chi: coords must have shape (N, 3)");
             }
             const std::size_t N = static_cast<std::size_t>(coords.shape(0));
             F64Array out(static_cast<py::ssize_t>(N));
             if (N > 0) {
               const double* pc = coords.data();
               double* po = out.mutable_data();
               py::gil_scoped_release nogil;
               s.eval_batch(core::ConstMatrixView(pc, N, 3), po);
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
      .def(py::init([](const SystemSpec& sys, ham::CoreOrbitalSpec orbital, ham::CoreHoleOptions opts) {
             py::gil_scoped_release nogil;
             return std::make_shared<ham::CoreHoleProjector>(sys, std::move(orbital), std::move(opts));
           }),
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
        return checked_vec_to_nx3_array(p.ang_pts(), "ang_pts");
      })
      .def_property_readonly("proposal", &ham::CoreHoleProjector::proposal, py::return_value_policy::copy)
      .def("eval_batch",
           [](const ham::CoreHoleProjector& p, const Wavefunction& wf, F64Array pos,
              std::uint64_t seed, std::uint64_t step, py::object fixed_rotations) {
             if (p.system().num_electrons() != wf.system().num_electrons() ||
                 p.system().coord_dim() != wf.system().coord_dim()) {
               throw std::invalid_argument(
                   "CoreHoleProjector.eval_batch: projector and wavefunction system dimensions mismatch");
             }
             const core::ConstMatrixView X = as_matrix(pos, walker_width(wf));
             const std::size_t B = X.rows();
             F64Array n_local(static_cast<py::ssize_t>(B));
             F64Array max_excl(static_cast<py::ssize_t>(B));
             double* pn = n_local.mutable_data();
             double* pm = max_excl.mutable_data();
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
               p.eval_batch(wf, X, seed, step, pn, nullptr, pm, nullptr, rot_ptr);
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

  m.def("build_sto3g_core_orbital", [](const SystemSpec& sys, std::size_t atom_index, int hole_spin) {
          py::gil_scoped_release nogil;
          return ham::build_sto3g_core_orbital(sys, atom_index, hole_spin);
        },
        py::arg("system"), py::arg("atom_index") = 0, py::arg("hole_spin") = 1,
        "Build a standalone STO-3G localized 1s core orbital via built-in UHF.");

  m.def("eval_determinant_exact_n_local",
        [](const ham::ScfWavefunction& scf_wf, const ham::CoreOrbitalSpec& chi,
           F64Array positions, int hole_spin) -> py::object {
          const std::size_t ne = scf_wf.system().num_electrons();
          const std::size_t D = scf_wf.system().coord_dim();
          if (positions.ndim() == 2 && static_cast<std::size_t>(positions.shape(0)) == ne &&
              positions.shape(1) == 3) {
            const double* ppos = positions.data();
            double val = 0.0;
            {
              py::gil_scoped_release nogil;
              val = ham::eval_determinant_exact_n_local(
                  scf_wf.spec(), chi, core::ConstMatrixView(ppos, ne, 3), hole_spin);
            }
            return py::float_(val);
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
          std::vector<std::size_t> cols(n_spin);
          for (std::size_t i = 0; i < n_spin; ++i) cols[i] = occ_col(i);
          {
            py::gil_scoped_release nogil;
            core::Tensor<double> S = ham::compute_ao_overlap(scf.basis);
            std::vector<double> S_chi(nao, 0.0);
            for (std::size_t mu = 0; mu < nao; ++mu) {
              double acc = 0.0;
              for (std::size_t nu = 0; nu < nao; ++nu) acc += S(mu, nu) * chi.coeff[nu];
              S_chi[mu] = acc;
            }
            std::vector<double> s_vec(n_spin, 0.0);
            for (std::size_t i = 0; i < n_spin; ++i) {
              const std::size_t col = cols[i];
              double acc = 0.0;
              for (std::size_t mu = 0; mu < nao; ++mu) acc += C(mu, col) * S_chi[mu];
              s_vec[i] = acc;
            }
            for (std::size_t b = 0; b < B; ++b) {
              po[b] = ham::eval_determinant_exact_n_local(
                  scf, chi, core::ConstMatrixView(X.row_ptr(b), ne, 3), hole_spin, s_vec.data());
            }
          }
          return out;
        },
        py::arg("scf_wavefunction"), py::arg("orbital"), py::arg("positions"), py::arg("hole_spin") = 1,
        "Exact analytical N_L(R) = s^T A^{-1} chi(R) for a single-determinant ScfWavefunction.");
}

}  // namespace ferminet::bindings
