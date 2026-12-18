#pragma once

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <map>
#include <string>
#include <vector>

#include "ferminet/core/tensor.hpp"

namespace ferminet::opt {

/// Complete checkpoint payload mirroring `ferminet/checkpoint.py` (`qmcjax_ckpt_%06d.npz`).
struct CheckpointPayload {
  std::int64_t step = 0;                 ///< Saved step `t`; upon restore, `t_init = step + 1`!
  core::Tensor<double> positions;        ///< `[B, D]` walker coordinates
  core::Tensor<double> spins;            ///< `[B, N_e]` spin assignments (`+1` / `-1`)
  core::Tensor<double> atoms;            ///< `[N_atom, 3]` nuclear coordinates
  std::vector<double> charges;           ///< `[N_atom]` effective charges
  std::vector<double> params;            ///< `[P]` flat contiguous parameter vector
  double mcmc_width = 0.02;

  std::string optimizer_type = "none";   ///< `"adam"|"lamb"|"kfac"|"spring"|"kspring"|"ekspring"|"res"|"none"`
  std::string sampler_kernel;            ///< `"legacy"|"rwmh"|"multiscale_rwmh"|"unr_mala"|"unr_ghmc"|...`
  std::map<std::string, core::Tensor<double>> opt_tensors;  ///< Named optimizer state arrays (`opt/*`)
  std::map<std::string, core::Tensor<double>> extra_tensors;///< Optional `sampler/*`, `density/*`, `param_leaf/*`
};

struct RestoreOutcome {
  CheckpointPayload payload;
  std::int64_t t_init = 0;               ///< `payload.step + 1` (`0` if no checkpoint found)
  bool restored = false;
  bool opt_state_compatible = false;
  bool sampler_compatible = true;
  std::string checkpoint_path;
};

/// Format canonical checkpoint filename `qmcjax_ckpt_%06lld.npz` inside `dir`.
std::string format_checkpoint_filename(const std::string& dir, std::int64_t step);

/// Create directory `save_path` (or auto-generate `ferminet_YYYY_MM_DD_HH_MM_SS` if empty).
std::string ensure_save_directory(const std::string& save_path);

/// Find highest-numbered valid `qmcjax_ckpt_<digits>.npz` in `dir` (`""` if none).
std::string find_last_checkpoint(const std::string& dir);

/// Check `save_path` first (job preemption recovery), then `restore_path` (`checkpoint.py` priority).
std::string resolve_restore_checkpoint(const std::string& save_path,
                                       const std::string& restore_path);

/// Write `CheckpointPayload` as a genuine uncompressed ZIP `.npz` archive (`ZIP_STORED` + IEEE CRC-32
/// + `.npy` v1.0 members), 100% readable by Python `numpy.load()` AND C++ `load_checkpoint_npz()`!
/// Uses atomic write-to-`.tmp` + `rename` so interrupted writes never corrupt existing checkpoints.
void save_checkpoint_npz(const std::string& npz_path, const CheckpointPayload& payload);

/// Load `CheckpointPayload` from an uncompressed `.npz` archive (`np.savez` / `save_checkpoint_npz`),
/// optionally resizing walker batch (`positions`, `spins`) by truncation or tiling if `target_batch_size > 0`
/// and checking optimizer compatibility against `(expected_optimizer, expected_num_params)`.
RestoreOutcome load_checkpoint_npz(const std::string& npz_path,
                                   std::size_t target_batch_size = 0,
                                   const std::string& expected_optimizer = "",
                                   std::size_t expected_num_params = 0,
                                   const std::string& expected_sampler = "");

/// Periodic wall-clock checkpoint manager (`save_frequency` in minutes + forced final-step save).
class PeriodicCheckpointer {
 public:
  explicit PeriodicCheckpointer(std::string save_dir, double save_frequency_minutes = 10.0);

  const std::string& save_dir() const noexcept { return save_dir_; }

  bool should_save(std::int64_t step, std::int64_t total_iterations) const noexcept;
  std::string save(const CheckpointPayload& payload);

 private:
  std::string save_dir_;
  double save_interval_sec_ = 600.0;
  std::chrono::steady_clock::time_point last_save_time_;
};

}  // namespace ferminet::opt
