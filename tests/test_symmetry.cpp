// Comprehensive CPU ST-VMC symmetry & spin-squared test suite:
//   1. JSON round-trip & CLI dotted-key overrides for SymmetrySubConfig (projection/optim/obs)
//   2. All 12 D6h irreps (primary_axis 'y' & 'x', C3 & C6) zero-variance check + mixed-state detection
//   3. End-to-end CPU Trainer ST-VMC: hard projection (C3/D6h), soft Hermitian class-sum penalty
//      (SPRING/KFAC/Adam), spin-squared penalty + <S^2> observable, random SO(3) penalty, CSV stats
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

#include "ferminet/core/arena.hpp"
#include "ferminet/core/rng.hpp"
#include "ferminet/core/tensor.hpp"
#include "ferminet/net/ferminet.hpp"
#include "ferminet/net/symmetry.hpp"
#include "ferminet/opt/config.hpp"
#include "ferminet/train/trainer.hpp"

using namespace ferminet;

namespace {

int g_fail = 0;

#define CHECK(cond, msg)                                                           \
  do {                                                                             \
    if (!(cond)) {                                                                 \
      std::fprintf(stderr, "[FAIL] %s:%d: %s (%s)\n", __FILE__, __LINE__, msg, #cond); \
      ++g_fail;                                                                    \
    }                                                                              \
  } while (0)

#define CHECK_CLOSE(act, exp, tol, msg)                                            \
  do {                                                                             \
    const double _a = (act);                                                       \
    const double _e = (exp);                                                       \
    if (!std::isfinite(_a) || std::abs(_a - _e) > (tol)) {                         \
      std::fprintf(stderr, "[FAIL] %s:%d: %s (actual=%.12g expected=%.12g tol=%.3e)\n", \
                   __FILE__, __LINE__, msg, _a, _e, static_cast<double>(tol));     \
      ++g_fail;                                                                    \
    }                                                                              \
  } while (0)

constexpr double kPi = 3.14159265358979323846264338327950288;

SystemSpec make_hex_h6_system(char primary_axis = 'y') {
  SystemSpec sys;
  sys.ndim = 3;
  sys.nspins = {2, 2};
  const double offset = (primary_axis == 'y') ? (0.5 * kPi) : 0.0;
  for (int k = 0; k < 6; ++k) {
    const double ang = offset + static_cast<double>(k) * (kPi / 3.0);
    sys.atoms.emplace_back("H", 1, std::array<double, 3>{1.8 * std::cos(ang), 1.8 * std::sin(ang), 0.0});
  }
  return sys;
}

opt::FermiNetConfig make_hex_h6_cfg(char primary_axis = 'y') {
  opt::FermiNetConfig c;
  c.batch_size = 16;
  c.system.electrons = {2, 2};
  c.system.molecule = make_hex_h6_system(primary_axis).atoms;
  c.network.network_type = "ferminet";
  c.network.determinants = 2;
  c.network.ferminet.hidden_dims = {{16, 4}, {16, 4}};
  c.network.envelope = "isotropic";
  c.pretrain.method = "none";
  c.mcmc.kernel = "rwmh";
  c.mcmc.steps = 4;
  c.mcmc.burn_in = 5;
  c.mcmc.move_width = 0.2;
  c.optim.clip_local_energy = 5.0;
  c.optim.clip_median = true;
  c.optim.lr.rate = 0.02;
  c.sync_subconfigs();
  return c;
}

core::Tensor<double> random_walker(std::size_t ne, std::uint64_t seed) {
  core::PCG64 rng(seed);
  core::Tensor<double> R({ne, 3}, false);
  for (std::size_t i = 0; i < ne * 3; ++i) R.data()[i] = 0.7 * rng.normal();
  return R;
}

void test_config_roundtrip_and_cli_overrides() {
  std::printf("[1/4] Config JSON round-trip & CLI dotted-key overrides...\n");
  opt::FermiNetConfig cfg = make_hex_h6_cfg('y');
  cfg.apply_cli_override("network.symmetry_projection.enabled=true");
  cfg.apply_cli_override("network.symmetry_projection.group=c3");
  cfg.apply_cli_override("network.symmetry_projection.irrep=A");
  cfg.apply_cli_override("network.symmetry_projection.axis=2");
  cfg.apply_cli_override("network.symmetry_projection.origin_z=0.25");

  cfg.apply_cli_override("optim.symmetry.enabled=true");
  cfg.apply_cli_override("optim.symmetry.group=d6h");
  cfg.apply_cli_override("optim.symmetry.irrep=3E1u");
  cfg.apply_cli_override("optim.symmetry.weight=2.5");
  cfg.apply_cli_override("optim.symmetry.primary_axis=x");
  cfg.apply_cli_override("optim.symmetry.component=1");
  cfg.apply_cli_override("optim.symmetry.include_inversion=true");
  cfg.apply_cli_override("optim.symmetry.use_c3_only=false");
  cfg.apply_cli_override("optim.symmetry.random_so3_weight=0.5");
  cfg.apply_cli_override("optim.symmetry.log_ratio_clip=25.0");
  cfg.apply_cli_override("optim.spin_energy=1.25");

  cfg.apply_cli_override("observables.symmetry.enabled=true");
  cfg.apply_cli_override("observables.s2=true");

  const std::string json = cfg.to_json();
  const opt::FermiNetConfig rt = opt::FermiNetConfig::from_json(json);

  CHECK(rt.network.symmetry_projection.enabled, "proj enabled");
  CHECK(rt.network.symmetry_projection.group == "c3", "proj group");
  CHECK(rt.network.symmetry_projection.irrep == "A", "proj irrep");
  CHECK_CLOSE(rt.network.symmetry_projection.origin[2], 0.25, 1e-12, "proj origin z");

  CHECK(rt.optim.symmetry.enabled, "opt symm enabled");
  CHECK(rt.optim.symmetry.group == "d6h", "opt symm group");
  CHECK(rt.optim.symmetry.irrep == "3E1u", "opt symm irrep");
  CHECK_CLOSE(rt.optim.symmetry.weight, 2.5, 1e-12, "opt symm weight");
  CHECK(rt.optim.symmetry.primary_axis == "x", "opt symm primary_axis");
  CHECK(rt.optim.symmetry.component == 1, "opt symm component");
  CHECK(rt.optim.symmetry.include_inversion, "opt symm include_inversion");
  CHECK(!rt.optim.symmetry.use_c3_only, "opt symm use_c3_only");
  CHECK_CLOSE(rt.optim.symmetry.random_so3_weight, 0.5, 1e-12, "opt symm so3 weight");
  CHECK_CLOSE(rt.optim.symmetry.log_ratio_clip, 25.0, 1e-12, "opt symm log_ratio_clip");
  CHECK_CLOSE(rt.optim.spin_energy, 1.25, 1e-12, "opt spin_energy");
  CHECK(rt.observables.symmetry.enabled, "obs symm enabled");
  CHECK(rt.observables.s2, "obs s2 enabled");

  // Observable config fallback to optim.symmetry when observables.symmetry.group is empty:
  const auto eff_obs = train::resolve_symmetry_observable_config(rt);
  CHECK(eff_obs.group == "d6h" && eff_obs.irrep == "3E1u", "obs fallback to optim.symmetry");
}

void test_all_12_d6h_irreps_and_mixed_state_detection() {
  std::printf("[2/4] All 12 D6h irreps zero-variance & 50/50 mixed-state detection...\n");
  const std::vector<std::string> irreps = {
      "A1g", "A2g", "B1g", "B2g", "E1g", "E2g",
      "A1u", "A2u", "B1u", "B2u", "E1u", "E2u"};

  core::Arena arena(16ULL * 1024ULL * 1024ULL);
  const auto R = random_walker(4, 1001ULL);

  for (char primary : {'y', 'x'}) {
    const SystemSpec sys = make_hex_h6_system(primary);
    net::FermiNetConfig fc;
    fc.hidden_dims = {{10, 4}, {10, 4}};
    fc.determinants = 2;
    auto base = std::make_shared<net::FermiNetWavefunction>(sys, fc, 777ULL);

    for (const auto& ir : irreps) {
      const auto pterms = net::d6h_projection_terms(ir, primary);
      for (const auto& t : pterms) {
        CHECK(net::verify_nuclear_symmetry(sys, t.matrix, {0.0, 0.0, 0.0}, 1e-10),
              "D6h nuclear symmetry");
      }
      auto proj = std::make_shared<net::SymmetryProjectedWavefunction>(base, pterms);

      // For 1D irreps all ops (including mirrors) have zero local penalty on the full character projector.
      // For 2D E irreps, full character projector projects onto the 2D subspace so K_C3 / K_C6 / sigma_z / inv
      // are exact eigenvalues (sigma_x/sigma_y separate components 0 vs 1).
      const bool is_e = (!ir.empty() && ir[0] == 'E');
      for (bool use_c3 : {true, false}) {
        const auto all_ops = net::benzene_d6h_ops(ir, primary, 0, true, use_c3, 1.0);
        std::vector<net::SymmetryOp> check_ops;
        for (const auto& op : all_ops) {
          if (is_e && (op.name == "sigma_x" || op.name == "sigma_y")) continue;
          check_ops.push_back(op);
        }
        net::SymmetryPenaltyEvaluator pen(check_ops);
        const auto val = pen.eval_single_state(*proj, R.matrix_view(), arena);
        CHECK_CLOSE(val.real(), 0.0, 1e-10, ("D6h zero local penalty for " + ir).c_str());

        net::SymmetryObservableEvaluator obs(check_ops);
        core::Tensor<double> kk2({obs.num_static_ops(), 2}, true);
        obs.eval_walker(*proj, R.matrix_view(), kk2.matrix_view(), arena);
        const auto rep = obs.summarize(kk2.matrix_view(), 1e-9, 1e-9);
        CHECK(rep.passed, ("D6h observable pass for " + ir).c_str());
        CHECK_CLOSE(rep.max_err, 0.0, 1e-10, "D6h max_err == 0");
        CHECK_CLOSE(rep.max_var, 0.0, 1e-10, "D6h max_var == 0");
      }
    }

    // 50/50 mixed-state detection: `Psi_mix = P_{A2u} Psi + P_{E2u} Psi` satisfies D2h mirrors
    // `sigma_x, sigma_y, sigma_z` of `1A2u` (with E2u component 1), yet has K_C3 variance > 0!
    // Use combined projection terms `P_{A2u} + P_{E2u}`:
    auto t_a2u = net::d6h_projection_terms("1A2u", primary);
    auto t_e2u = net::d6h_projection_terms("1E2u", primary);
    std::vector<net::SymmetryTerm> mix_terms = t_a2u;
    mix_terms.insert(mix_terms.end(), t_e2u.begin(), t_e2u.end());
    auto psi_mix = std::make_shared<net::SymmetryProjectedWavefunction>(base, mix_terms);

    const auto ops_a2u = net::benzene_d6h_ops("1A2u", primary, 0, false, true, 1.0);
    net::SymmetryObservableEvaluator obs_a2u(ops_a2u);
    constexpr int kWalkers = 24;
    core::Tensor<double> mean_kk2({obs_a2u.num_static_ops(), 2}, true);
    core::Tensor<double> tmp_kk2({obs_a2u.num_static_ops(), 2}, true);
    for (int w = 0; w < kWalkers; ++w) {
      const auto Rw = random_walker(4, 2000ULL + static_cast<std::uint64_t>(w));
      obs_a2u.eval_walker(*psi_mix, Rw.matrix_view(), tmp_kk2.matrix_view(), arena);
      for (std::size_t i = 0; i < tmp_kk2.size(); ++i) {
        mean_kk2.data()[i] += tmp_kk2.data()[i] / static_cast<double>(kWalkers);
      }
    }
    const auto rep_mix = obs_a2u.summarize(mean_kk2.matrix_view(), 0.01, 0.01);
    CHECK(!rep_mix.passed, "Mixed A2u+E2u state must fail A2u symmetry check");
    CHECK(rep_mix.max_var > 0.05 || rep_mix.max_err > 0.05,
          "Mixed A2u+E2u must exhibit nonzero K_C3 error/variance");
  }
}

void test_cpu_trainer_st_vmc_modes() {
  std::printf("[3/4] CPU Trainer ST-VMC (hard projection, soft penalty across Adam/KFAC/SPRING, CSV)...\n");
  const std::string tmp_dir =
      (std::filesystem::temp_directory_path() / "nodusformer_test_symmetry_csv").string();
  std::filesystem::remove_all(tmp_dir);

  // 3A. Hard D6h projection + observables.symmetry + CSV check (SPRING & KFAC):
  for (const char* opt_cstr : {"spring", "kfac"}) {
    const std::string opt_name(opt_cstr);
    opt::FermiNetConfig c = make_hex_h6_cfg('y');
    c.optim.optimizer = opt_name;
    c.network.symmetry_projection.enabled = true;
    c.network.symmetry_projection.group = "d6h";
    c.network.symmetry_projection.irrep = "1A2u";
    c.network.symmetry_projection.primary_axis = "y";
    c.observables.symmetry.enabled = true;
    c.observables.symmetry.group = "d6h";
    c.observables.symmetry.irrep = "1A2u";
    c.observables.symmetry.primary_axis = "y";
    c.log.save_path = (opt_name == "spring") ? tmp_dir : "";

    train::TrainerOptions topts;
    topts.seed = 42;
    topts.num_threads = 2;
    topts.verbose = false;
    topts.write_outputs = (opt_name == "spring");

    train::Trainer tr(c, topts);
    tr.burn_in(2);
    const auto hist = tr.run(3);
    CHECK(hist.size() == 3, "Hard projection run completed 3 steps");
    for (const auto& st : hist) {
      CHECK(st.finite, "Hard projection step finite");
      CHECK_CLOSE(st.symm_err, 0.0, 1e-10, "Hard D6h projection has exact symm_err == 0");
      CHECK_CLOSE(st.symm_var, 0.0, 1e-10, "Hard D6h projection has exact symm_var == 0");
    }
  }

  // Verify CSV header includes `symm_proj,symm_err,symm_var,symm_sigma_x,...`:
  {
    std::ifstream ifs(tmp_dir + "/train_stats.csv");
    std::string header;
    CHECK(static_cast<bool>(std::getline(ifs, header)), "CSV header readable");
    CHECK(header.find("symm_err") != std::string::npos, "CSV header has symm_err");
    CHECK(header.find("symm_var") != std::string::npos, "CSV header has symm_var");
    CHECK(header.find("symm_K_C3") != std::string::npos, "CSV header has symm_K_C3");
  }
  std::filesystem::remove_all(tmp_dir);

  // 3B. Soft Hermitian D6h class-sum penalty across Adam, KFAC, and SPRING:
  for (const char* opt_cstr : {"adam", "kfac", "spring"}) {
    const std::string opt_name(opt_cstr);
    opt::FermiNetConfig c = make_hex_h6_cfg('y');
    c.optim.optimizer = opt_name;
    c.optim.symmetry.enabled = true;
    c.optim.symmetry.group = "d6h";
    c.optim.symmetry.irrep = "1A2u";
    c.optim.symmetry.weight = 5.0;
    c.optim.symmetry.primary_axis = "y";
    c.observables.symmetry.enabled = true;  // auto-falls back to optim.symmetry!

    train::TrainerOptions topts;
    topts.seed = 101;
    topts.num_threads = 2;
    topts.verbose = false;
    topts.write_outputs = false;

    train::Trainer tr(c, topts);
    tr.burn_in(2);
    const auto hist = tr.run(3);
    CHECK(hist.size() == 3, ("Soft penalty run (" + opt_name + ") completed 3 steps").c_str());
    for (const auto& st : hist) {
      CHECK(st.finite, ("Soft penalty finite (" + opt_name + ")").c_str());
      CHECK(std::isfinite(st.symm_penalty), "symm_penalty finite");
      CHECK(st.symm_op_means.size() == 4, "D6h default has 4 static ops (sx, sy, sz, K_C3)");
    }
  }
}

void test_spin_energy_and_random_so3() {
  std::printf("[4/4] Spin-squared penalty (<S^2>) & atomic random SO(3) penalty on He...\n");
  opt::FermiNetConfig c = train::make_preset("he");
  c.batch_size = 16;
  c.network.determinants = 2;
  c.network.ferminet.hidden_dims = {{12, 4}, {12, 4}};
  c.pretrain.method = "none";
  c.mcmc.kernel = "rwmh";
  c.mcmc.steps = 4;
  c.mcmc.burn_in = 5;
  c.mcmc.move_width = 0.3;
  c.optim.optimizer = "spring";
  c.optim.spin_energy = 1.0;
  c.optim.symmetry.enabled = true;
  c.optim.symmetry.group = "so3";
  c.optim.symmetry.random_so3_weight = 0.5;
  c.observables.s2 = true;
  c.sync_subconfigs();

  train::TrainerOptions topts;
  topts.seed = 77;
  topts.num_threads = 2;
  topts.verbose = false;
  topts.write_outputs = false;

  train::Trainer tr(c, topts);
  tr.burn_in(2);
  const auto hist = tr.run(4);
  CHECK(hist.size() == 4, "He spin+SO(3) run completed 4 steps");
  for (const auto& st : hist) {
    CHECK(st.finite, "He spin+SO(3) step finite");
    CHECK(std::isfinite(st.s2), "He <S^2> finite");
    CHECK(std::isfinite(st.symm_penalty), "He SO(3) symm_penalty finite");
  }
}

}  // namespace

int main() {
  try {
    test_config_roundtrip_and_cli_overrides();
    test_all_12_d6h_irreps_and_mixed_state_detection();
    test_cpu_trainer_st_vmc_modes();
    test_spin_energy_and_random_so3();

    if (g_fail == 0) {
      std::printf("\n[PASS] All CPU ST-VMC symmetry & S^2 tests passed (0 failures)!\n");
      return 0;
    }
    std::fprintf(stderr, "\n[FAIL] %d checks failed in test_symmetry!\n", g_fail);
    return 1;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "Unhandled exception in test_symmetry: %s\n", e.what());
    return 1;
  }
}
