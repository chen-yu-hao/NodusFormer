// ferminet_cli: standalone C++ FermiNet / Psiformer / NodusFormer / FiR-NodusFormer VMC driver (CPU AVX-512 & CUDA GPU).
//
//   ferminet_cli --preset=he --device=cuda --precision=fp32 --config.batch_size=1024 --steps=500
//   ferminet_cli --config=run.json --device=cpu --config.optim.optimizer=spring --threads=56
//   ferminet_cli --preset=ch4 --device=cuda --precision=fp32 --benchmark --bench_iters=5
#include <algorithm>
#include <cctype>
#include <charconv>
#include <limits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <stdexcept>
#include <string>
#include <vector>

#include "ferminet/core/parallel.hpp"
#include "ferminet/train/trainer.hpp"

#ifdef FERMINET_HAS_CUDA_TRAIN
#include "ferminet/cuda/comm.hpp"
#include "ferminet/cuda/runtime.hpp"
#include "ferminet/cuda/trainer.hpp"
#endif

namespace {

void print_usage() {
  std::printf(
      "Usage: ferminet_cli [--preset=NAME | --config=FILE.json] [--config.a.b=VALUE ...] [options]\n"
      "  --preset=NAME        he|li|be|c|n|o|ne|h2|lih|n2|ch4|h4|benzene|c_ccecp|atom|diatomic|...\n"
      "  --config=FILE        JSON config (partial overrides on top of defaults/preset)\n"
      "  --config.a.b=VALUE   dotted-key override (e.g. --config.optim.optimizer=spring)\n"
      "  --network=NAME       wavefunction architecture (ferminet|psiformer|lapnet|nodusformer|nodusformer_s1|nodusformer_s2|fir_nodusformer)\n"
      "  --nodusformer-preset=TIER  NodusFormer v2 arch tier before overrides (s1|s1_hybrid|s2|s2_hybrid|s2_wide|s2_wide_hybrid|compact)\n"
      "  --optimizer=NAME     select the optimizer (res|ekspring|kfac|spring|kspring|lifecycle_ekspring|adam|lamb|none)\n"
      "  --correlated         NodusFormer with orbital bias, pair Jastrow and EK-SPRING (before overrides)\n"
      "  --device=DEV         auto|cuda|cpu (default: auto -> cuda if built & GPU visible)\n"
      "  --gpu-workspace-mib=N  per-chunk scratch target (default: automatic from available VRAM)\n"
      "  --gpu=ID             CUDA device ordinal (default 0)\n"
      "  --gpus=SPEC          multi-GPU CUDA device ordinals (e.g. 0,1,2,3 or all)\n"
      "  --precision=PREC     fp32|pedantic_fp32|fp64|tf32 for CUDA execution (default fp32)\n"
      "  --seed=N             master RNG seed (default 42)\n"
      "  --threads=N          OpenMP CPU walker threads (default: OMP_NUM_THREADS / all)\n"
      "  --steps=N            training steps (default: optim.iterations)\n"
      "  --print_every=N      progress print interval (default 10)\n"
      "  --no_pretrain        skip Hartree-Fock pretraining\n"
      "  --no_output          do not write train_stats.csv / checkpoints\n"
      "  --dump_config        print the resolved JSON config and exit\n"
      "  --benchmark          time log_psi / E_L / MCMC / param-grad / train step and exit\n"
      "  --bench_iters=N      repetitions per benchmark stage (default 5)\n"
      "\nPython local energy from the repository root\n"
      "  python python/example_native.py\n"
      "  Build ferminet_cpp_py for your Python. The example selects native CUDA when\n"
      "  available and C++ CPU otherwise.\n");
}

bool starts_with(const std::string& s, const char* p) { return s.rfind(p, 0) == 0; }

std::string to_lower(std::string s) {
  for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  return s;
}

std::string canonical_nf_preset_key(std::string s) {
  s = to_lower(std::move(s));
  for (char& c : s) {
    if (c == '-') c = '_';
  }
  if (starts_with(s, "nodusformer_")) s.erase(0, std::strlen("nodusformer_"));
  return s;
}

void print_benchmark_table(const char* backend_desc, const ferminet::train::BenchmarkReport& r) {
  std::printf("\n=== ferminet_cpp benchmark [%s] (B=%zu, P=%zu) ===\n", backend_desc,
              r.batch_size, r.num_params);
  std::printf("%-26s %12s %14s\n", "stage", "ms/call", "walkers/s");
  auto row = [&](const char* n, double ms) {
    std::printf("%-26s %12.3f %14.0f\n", n, ms,
                ms > 0 ? 1e3 * static_cast<double>(r.batch_size) / ms : 0.0);
  };
  row("log_psi (forward)", r.log_psi_ms);
  row("local_energy (E_L)", r.local_energy_ms);
  row("mcmc sweep", r.mcmc_ms);
  row("param_grad (VJP)", r.param_grad_ms);
  row("train step (total)", r.train_step_ms);
}

void print_tail_summary(const std::vector<ferminet::train::TrainStepStats>& hist) {
  if (hist.empty()) return;
  const std::size_t n = hist.size();
  const std::size_t tail = std::max<std::size_t>(1, n / 5);
  double m = 0.0;
  for (std::size_t i = n - tail; i < n; ++i) m += hist[i].energy;
  std::printf("[cli] done: %zu steps, mean E (last %zu) = %.6f Ha\n", n, tail,
              m / static_cast<double>(tail));
}

}  // namespace

int main(int argc, char** argv) {
  using namespace ferminet;
  std::string preset, config_path, nf_preset;
  std::string device = "auto";
  std::string precision;
  bool precision_set = false;
  int gpu_id = 0;
  bool gpu_id_set = false;
  std::string gpus_spec;
  bool gpus_set = false;
  std::size_t workspace_mib = 0;
  std::vector<std::string> overrides;
  train::TrainerOptions topts;
  long long steps = -1;
  bool benchmark = false, dump = false, no_pretrain = false, correlated = false;
  int bench_iters = 5;

  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "-h" || a == "--help") { print_usage(); return 0; }
    else if (starts_with(a, "--preset=")) preset = a.substr(9);
    else if (starts_with(a, "--config=")) config_path = a.substr(9);
    else if (starts_with(a, "--config.")) overrides.push_back(a.substr(9));
    else if (starts_with(a, "--nodusformer-preset=")) {
      const std::string val = a.substr(std::strlen("--nodusformer-preset="));
      if (!nf_preset.empty() && canonical_nf_preset_key(nf_preset) != canonical_nf_preset_key(val)) {
        std::fprintf(stderr, "Conflicting NodusFormer presets: '%s' vs '%s'\n",
                     nf_preset.c_str(), val.c_str());
        return 2;
      }
      nf_preset = val;
    }
    else if (starts_with(a, "--nf-preset=")) {
      const std::string val = a.substr(std::strlen("--nf-preset="));
      if (!nf_preset.empty() && canonical_nf_preset_key(nf_preset) != canonical_nf_preset_key(val)) {
        std::fprintf(stderr, "Conflicting NodusFormer presets: '%s' vs '%s'\n",
                     nf_preset.c_str(), val.c_str());
        return 2;
      }
      nf_preset = val;
    }
    else if (starts_with(a, "--network=")) {
      const std::string net_val = a.substr(10);
      const std::string net_lc = to_lower(net_val);
      if (starts_with(net_lc, "nodusformer_") || starts_with(net_lc, "nodusformer-")) {
        if (!nf_preset.empty() &&
            canonical_nf_preset_key(nf_preset) != canonical_nf_preset_key(net_val)) {
          std::fprintf(stderr, "Conflicting NodusFormer presets: '%s' vs '%s'\n",
                       nf_preset.c_str(), net_val.c_str());
          return 2;
        }
        nf_preset = net_val;
      } else {
        overrides.push_back("network.network_type=" + net_val);
      }
    }
    else if (starts_with(a, "--optimizer=")) overrides.push_back("optim.optimizer=" + to_lower(a.substr(12)));
    else if (starts_with(a, "--device=")) device = to_lower(a.substr(9));
    else if (starts_with(a, "--gpu-workspace-mib=")) {
      const char* end = a.data() + a.size();
      auto parsed = std::from_chars(a.data() + std::strlen("--gpu-workspace-mib="), end, workspace_mib);
      if (parsed.ec != std::errc{} || parsed.ptr != end || workspace_mib > (std::numeric_limits<std::size_t>::max() >> 20)) {
        std::fprintf(stderr, "Invalid --gpu-workspace-mib value\n");
        return 2;
      }
    }
    else if (starts_with(a, "--gpu=")) {
      const char* start = a.data() + std::strlen("--gpu=");
      const char* end = a.data() + a.size();
      int parsed_id = -1;
      auto parsed = std::from_chars(start, end, parsed_id);
      if (parsed.ec != std::errc{} || parsed.ptr != end || parsed_id < 0) {
        std::fprintf(stderr, "Invalid --gpu value: '%s' (expected non-negative integer)\n", start);
        return 2;
      }
      gpu_id = parsed_id;
      gpu_id_set = true;
    }
    else if (starts_with(a, "--gpus=")) {
      gpus_spec = a.substr(std::strlen("--gpus="));
      if (gpus_spec.empty()) {
        std::fprintf(stderr, "Invalid --gpus value: specification must not be empty\n");
        return 2;
      }
      gpus_set = true;
    }
    else if (starts_with(a, "--precision=")) { precision = to_lower(a.substr(12)); precision_set = true; }
    else if (starts_with(a, "--seed=")) topts.seed = std::strtoull(a.c_str() + 7, nullptr, 10);
    else if (starts_with(a, "--threads=")) topts.num_threads = std::atoi(a.c_str() + 10);
    else if (starts_with(a, "--steps=")) steps = std::atoll(a.c_str() + 8);
    else if (starts_with(a, "--print_every=")) topts.print_every = std::atoi(a.c_str() + 14);
    else if (starts_with(a, "--bench_iters=")) bench_iters = std::atoi(a.c_str() + 14);
    else if (a == "--benchmark") benchmark = true;
    else if (a == "--correlated") correlated = true;
    else if (a == "--dump_config") dump = true;
    else if (a == "--no_pretrain") no_pretrain = true;
    else if (a == "--no_output") topts.write_outputs = false;
    else if (a == "--quiet") topts.verbose = false;
    else { std::fprintf(stderr, "Unknown argument: %s\n", a.c_str()); print_usage(); return 2; }
  }

  try {
    if (device != "auto" && device != "cpu" && device != "cuda" && device != "gpu") {
      throw std::invalid_argument("--device must be auto, cuda, or cpu (got '" + device + "')");
    }
    if (gpu_id_set && gpus_set) {
      throw std::invalid_argument("cannot specify both --gpu= and --gpus=");
    }
    if (gpus_set && device == "cpu") {
      throw std::invalid_argument("cannot combine --gpus= with --device=cpu");
    }
    if (!preset.empty() && !config_path.empty()) {
      throw std::invalid_argument(
          "use either --preset or --config (combine --config with --config.a.b overrides)");
    }
    opt::FermiNetConfig cfg =
        !config_path.empty() ? opt::FermiNetConfig::load_json_file(config_path)
        : !preset.empty()    ? train::make_preset(preset)
                             : opt::FermiNetConfig{};
    if (correlated) {
      opt::presets::apply_nodusformer_preset(cfg);
      cfg.network.bias_orbitals = true;
      cfg.network.nodusformer.use_neural_pair_jastrow = true;
      opt::presets::apply_ekspring_preset(cfg);
    }
    if (!nf_preset.empty()) {
      opt::presets::apply_nodusformer_tier_preset(cfg, nf_preset);
    }
    for (const auto& ov : overrides) cfg.apply_cli_override(ov);
    if (no_pretrain) cfg.pretrain.method = "none";
    cfg.sync_subconfigs();
    if (dump) { std::printf("%s\n", cfg.to_json().c_str()); return 0; }
    if (benchmark) topts.write_outputs = false;

    bool use_cuda = false;
#ifdef FERMINET_HAS_CUDA_TRAIN
    const std::string opt_lc = to_lower(cfg.optim.optimizer);
    const std::string obj_lc = to_lower(cfg.optim.objective);
    const std::string rel_h = to_lower(cfg.system.relativistic.hamiltonian);
    const bool rel_active = (rel_h != "none") || cfg.observables.breit_pauli ||
                            cfg.observables.spin_orbit || cfg.observables.zora_scaled ||
                            cfg.observables.bp_so_2e || cfg.network.spinor;
    const bool use_spinor = (rel_h == "zora_so" || rel_h == "so_ecp" ||
                             cfg.system.relativistic.spin_orbit || cfg.network.spinor);
    if (!precision_set) {
      precision = rel_active ? "fp64" : "fp32";
    }
    const bool cfg_gpu_compatible =
        use_spinor
            ? ((cfg.system.states == 0) && (obj_lc == "vmc") &&
               !cfg.network.symmetry_projection.enabled && !cfg.optim.basis_anchor.enabled &&
               !cfg.optim.maxmin_anchor.enabled &&
               (opt_lc == "spring" || opt_lc == "kfac" || opt_lc == "adam" || opt_lc == "lamb" ||
                opt_lc == "none"))
            : (!cfg.network.complex_output && (obj_lc == "vmc" || obj_lc == "vmc_overlap") &&
               (cfg.system.states <= 16) && (!rel_active || cfg.system.states <= 1) &&
               (opt_lc == "spring" || opt_lc == "kfac" || opt_lc == "kspring" ||
                opt_lc == "ekspring" || opt_lc == "res" || opt_lc == "proximal_ekspring" ||
                opt_lc == "adam_ekspring" || opt_lc == "lifecycle_ekspring" ||
                opt_lc == "adam" || opt_lc == "lamb" || opt_lc == "none"));
    if (gpus_set) {
      if (cuda::device_count() <= 0) {
        throw std::runtime_error("--gpus=" + gpus_spec +
                                 " requested, but no CUDA GPUs are visible");
      }
      use_cuda = true;
    } else if (device == "cuda" || device == "gpu") {
      if (cuda::device_count() <= 0) {
        throw std::runtime_error("--device=cuda requested, but no CUDA GPUs are visible");
      }
      use_cuda = true;
    } else if (device == "auto" && cuda::device_count() > 0 && cfg_gpu_compatible) {
      use_cuda = true;
    }

    if (use_cuda) {
      cuda::GpuTrainerOptions gopts;
      gopts.seed = topts.seed;
      if (gpus_set) {
        gopts.device_ids = cuda::parse_gpu_device_ids(gpus_spec);
        gopts.device_id = gopts.device_ids.front();
      } else {
        gopts.device_id = gpu_id;
      }
      gopts.workspace_bytes = workspace_mib << 20;
      gopts.precision = cuda::parse_cuda_precision(precision);
      gopts.verbose = topts.verbose;
      gopts.print_every = topts.print_every;
      gopts.write_outputs = topts.write_outputs;

      cuda::CudaTrainerRunner runner(cfg, gopts);
      runner.initialize();
      std::string gpu_desc = runner.device_name();
      if (runner.num_devices() > 1) {
        gpu_desc = std::to_string(runner.num_devices()) + "x " + gpu_desc + " [";
        const auto& ids = runner.device_ids();
        for (std::size_t idx = 0; idx < ids.size(); ++idx) {
          if (idx > 0) gpu_desc += ",";
          gpu_desc += std::to_string(ids[idx]);
        }
        gpu_desc += "]";
      }
      std::printf("[cli] backend = cuda (%s, %s) | save_dir = %s\n",
                  gpu_desc.c_str(), cuda::cuda_precision_name(runner.precision()),
                  runner.save_dir().empty() ? "(none)" : runner.save_dir().c_str());

      if (benchmark) {
        runner.burn_in(std::min(cfg.mcmc.burn_in, 20));
        const train::BenchmarkReport r = runner.benchmark(bench_iters);
        const std::string desc = std::string("CUDA ") +
                                 cuda::cuda_precision_name(runner.precision()) + " (" +
                                 gpu_desc + ")";
        print_benchmark_table(desc.c_str(), r);
        return 0;
      }

      runner.pretrain();
      runner.burn_in();
      print_tail_summary(runner.run(steps));
      return 0;
    }
#else
    (void)gpu_id;
    (void)gpu_id_set;
    (void)gpus_spec;
    (void)precision;
    (void)precision_set;
    (void)use_cuda;
    if (gpus_set) {
      throw std::runtime_error(
          "--gpus= requested, but ferminet_cli was built without -DFERMINET_ENABLE_CUDA=ON");
    }
    if (device == "cuda" || device == "gpu") {
      throw std::runtime_error(
          "--device=cuda requested, but ferminet_cli was built without -DFERMINET_ENABLE_CUDA=ON");
    }
#endif

    if (cfg.optim.second_order.any_enabled()) {
      throw std::invalid_argument(
          "optim.second_order.{cs_tr,slm} requires the CUDA backend (--device=cuda with a visible GPU)");
    }
    if (cfg.optim.lifecycle.enabled || to_lower(cfg.optim.optimizer) == "lifecycle_ekspring") {
      throw std::invalid_argument(
          "optim.lifecycle / lifecycle_ekspring requires the CUDA backend (--device=cuda with a visible GPU)");
    }
    if (cfg.optim.robust.any_enabled()) {
      throw std::invalid_argument(
          "optim.robust.* requires the CUDA backend (--device=cuda with a visible GPU)");
    }
    if (cfg.optim.round2.any_enabled()) {
      throw std::invalid_argument(
          "optim.round2.* requires the CUDA backend (--device=cuda with a visible GPU)");
    }
    if (cfg.optim.landscape.any_active()) {
      throw std::invalid_argument(
          "optim.landscape.* requires the CUDA backend (--device=cuda with a visible GPU)");
    }
    train::Trainer trainer(cfg, topts);
    trainer.initialize();
    const int nthr = topts.num_threads > 0 ? topts.num_threads : core::max_threads();
    std::printf("[cli] backend = cpu (threads = %d) | save_dir = %s\n", nthr,
                trainer.save_dir().empty() ? "(none)" : trainer.save_dir().c_str());

    if (benchmark) {
      trainer.burn_in(std::min(cfg.mcmc.burn_in, 20));
      const train::BenchmarkReport r = trainer.benchmark(bench_iters);
      const std::string desc = "CPU threads=" + std::to_string(r.num_threads);
      print_benchmark_table(desc.c_str(), r);
      return 0;
    }

    trainer.pretrain();
    trainer.burn_in();
    print_tail_summary(trainer.run(steps));
  } catch (const std::exception& e) {
    std::fprintf(stderr, "[cli] error: %s\n", e.what());
    return 1;
  }
  return 0;
}
