#include "bindings_common.hpp"

#include "ferminet/opt/config.hpp"

namespace ferminet::bindings {

void bind_system_config(py::module_& m) {
  py::class_<Atom>(m, "Atom")
      .def_static(
          "from_atomic_number",
          [](int z, std::array<double, 3> coords, double charge) {
            return Atom(opt::element_by_z(z).symbol, z, coords, charge);
          },
          py::arg("atomic_number"), py::arg("coords"), py::arg("charge") = -1.0)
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
      .def("__repr__",
           [](const Atom& a) { return "Atom(" + a.symbol + ", Z=" + std::to_string(a.atomic_number) + ")"; });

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
        if (lat.size() != 9)
          throw std::invalid_argument("lattice must have 9 entries");
        s.pbc = LatticeSpec::from_lattice(lat.data());
      });

  py::class_<opt::FermiNetConfig>(m, "FermiNetConfig")
      .def(py::init<>())
      .def_static(
          "preset",
          [](const std::string& name) {
            py::gil_scoped_release nogil;
            return train::make_preset(name);
          },
          py::arg("name"))
      .def_static("from_json",
                  [](const std::string& j) {
                    py::gil_scoped_release nogil;
                    return opt::FermiNetConfig::from_json(j);
                  })
      .def_static("load_json",
                  [](const std::string& path) {
                    py::gil_scoped_release nogil;
                    return opt::FermiNetConfig::load_json_file(path);
                  })
      .def("to_json",
           [](const opt::FermiNetConfig& c) {
             py::gil_scoped_release nogil;
             return c.to_json();
           })
      .def("save_json",
           [](const opt::FermiNetConfig& c, const std::string& path) {
             py::gil_scoped_release nogil;
             c.save_json_file(path);
           })
      .def(
          "set",
          [](opt::FermiNetConfig& c, const std::string& key, py::object value) {
            std::string v = py::str(value);
            if (py::isinstance<py::bool_>(value))
              v = value.cast<bool>() ? "true" : "false";
            c.apply_cli_override(key + "=" + v);
            c.sync_subconfigs();
          },
          py::arg("key"), py::arg("value"), "Dotted-key override, e.g. cfg.set('optim.optimizer', 'spring')")
      .def("validate",
           [](const opt::FermiNetConfig& c) {
             py::gil_scoped_release nogil;
             c.validate();
           })
      .def(
          "apply_nodusformer_preset",
          [](opt::FermiNetConfig& c, const std::string& tier) -> opt::FermiNetConfig& {
            opt::presets::apply_nodusformer_tier_preset(c, tier);
            return c;
          },
          py::arg("tier") = "", py::return_value_policy::reference_internal,
          "Apply a NodusFormer architecture preset ('', 's1', 's1_hybrid', 's2', 's2_hybrid', 's2_wide', "
          "'s2_wide_hybrid', 'compact')")
      .def(
          "apply_nodusformer_s1",
          [](opt::FermiNetConfig& c) -> opt::FermiNetConfig& {
            opt::presets::apply_nodusformer_s1_preset(c);
            return c;
          },
          py::return_value_policy::reference_internal,
          "Apply the thin-1e / fat-many-body NodusFormer v2 S1 architecture preset (d_g=48, H=4, hd=16, qk=16, K=16, "
          "R=32, dense_v, Wo=True)")
      .def(
          "apply_nodusformer_s2",
          [](opt::FermiNetConfig& c) -> opt::FermiNetConfig& {
            opt::presets::apply_nodusformer_s2_preset(c);
            return c;
          },
          py::return_value_policy::reference_internal,
          "Apply the thin-1e / fat-many-body NodusFormer v2 S2 architecture preset (d_g=64, H=4, hd=24, qk=16, K=24, "
          "R=32, dense_v, Wo=True)")
      .def(
          "apply_res",
          [](opt::FermiNetConfig& c, std::size_t H, std::size_t r, int K, bool ck_ekfac) {
            opt::presets::apply_res_preset(c, H, r, K, ck_ekfac);
          },
          py::arg("H") = 16, py::arg("r") = 128, py::arg("K") = 2, py::arg("ck_ekfac") = true,
          "Apply the RES (RNC-EKFAC-SPRING) optimizer preset")
      .def(
          "apply_principled_p1", [](opt::FermiNetConfig& c) { opt::presets::apply_ekspring_p1_preset(c); },
          "Compatibility alias for apply_res(H=16, r=128, K=2, ck_ekfac=True)")
      .def("system_spec", [](const opt::FermiNetConfig& c) { return c.system.to_system_spec(); })
      .def(
          "set_system",
          [](opt::FermiNetConfig& c, const SystemSpec& s) {
            c.system.molecule = s.atoms;
            c.system.electrons = s.nspins;
            c.system.ndim = s.ndim;
            c.system.units = "bohr";
            c.system.pbc_lattice = s.pbc;
            c.sync_subconfigs();
          },
          py::arg("system"))
      .def_readwrite("batch_size", &opt::FermiNetConfig::batch_size)
      .def("__repr__", &opt::FermiNetConfig::to_json);
}

}  // namespace ferminet::bindings
