#pragma once

#include <cstddef>
#include <cstdint>
#include <fstream>
#include <string>
#include <utility>
#include <vector>

#include "ferminet/core/tensor.hpp"
#include "ferminet/opt/optimizers.hpp"

namespace ferminet::opt {

/// Tony Finch exponentially weighted mean & variance (`ferminet/utils/statistics.py:34-61`).
struct EwStats {
  double alpha = 0.1;
  double mean = 0.0;
  double variance = 0.0;
  bool initialized = false;

  explicit EwStats(double alpha_val = 0.1) noexcept : alpha(alpha_val) {}

  void reset() noexcept {
    mean = 0.0;
    variance = 0.0;
    initialized = false;
  }

  void update(double x) noexcept {
    if (!initialized) {
      mean = x;
      variance = 0.0;
      initialized = true;
      return;
    }
    const double delta = x - mean;
    mean += alpha * delta;
    variance = (1.0 - alpha) * (variance + alpha * delta * delta);
  }
};

/// Flyvbjerg-Petersen (1989) / `pyblock` statistical reblocking result (`utils/analysis_tools.py`).
struct ReblockLevel {
  std::size_t iteration = 0;
  std::size_t block_length = 1;
  std::size_t num_blocks = 0;
  double mean = 0.0;
  double std_err = 0.0;
  double std_err_err = 0.0;
};

struct ReblockSummary {
  double mean = 0.0;
  double naive_std_err = 0.0;
  double std_err = 0.0;
  double std_err_err = 0.0;
  std::size_t optimal_block_length = 1;
  std::size_t optimal_iteration = 0;
  bool found_optimal = false;
  std::vector<ReblockLevel> levels;
};

/// Compute autocorrelation-corrected standard error via Flyvbjerg-Petersen power-of-2 blocking
/// with Ambegaokar-Troyer / `pyblock` `B^3 > 2 N_0 (SE_B / SE_0)^4` optimal block selection!
ReblockSummary reblock_flyvbjerg_petersen(const double* series,
                                          std::size_t length,
                                          std::size_t burn_in = 0);

/// Schema & row writer for `train_stats.csv` (`ferminet/utils/writers.py`, `train.py:1600-1915`).
struct TrainStatsSchema {
  bool is_complex = false;
  bool modern_sampler = false;
  bool smc_enabled = false;
  std::string optimizer = "kfac";  ///< `"none"|"adam"|"lamb"|"kfac"|"spring"|"kspring"|"ekspring"|"res"`
  std::size_t num_states = 0;      ///< `0` -> ground state; `K >= 1` -> `energy_0..K-1`, `variance_0..K-1`
  bool has_s2 = false;
  bool has_dipole = false;
  bool has_symmetry = false;
  std::vector<std::string> symmetry_irreps;

  // Relativistic & spinor telemetry:
  bool has_spin_pmove = false;
  bool has_ema_energy = false;
  bool has_zora_scaled = false;
  bool has_spin_orbit = false;
  bool has_bp_so_2e = false;
  bool has_breit_pauli = false;

  // Core-hole projector telemetry:
  bool has_core_hole = false;

  // Full-Lifecycle Auto-Phase telemetry:
  bool has_lifecycle = false;
};

struct TrainStatsRow {
  std::int64_t step = 0;
  double energy = 0.0;
  double energy_imag = 0.0;
  double ewmean = 0.0;
  double ewvar = 0.0;
  double pmove = 0.0;
  double variance = 0.0;
  double mcmc_width = 0.02;

  // Modern sampler / SMC telemetry:
  double mcmc_step_size = 0.02;
  double msjd = 0.0;
  double smc_ess = 1.0;

  // Optimizer telemetry (`spring` / `kspring` / `ekspring`):
  OptimizerStepStats opt{};

  // Excited states (`num_states > 0`):
  std::vector<double> state_energies;
  std::vector<double> state_variances;

  // Observables:
  double s2 = 0.0;
  double dipole[3]{0.0, 0.0, 0.0};
  double symm_proj = 0.0;
  double symm_err = 0.0;
  double symm_var = 0.0;
  std::vector<double> symm_weights;

  // Relativistic & spinor telemetry:
  double spin_pmove = 0.0;
  double ema_energy = 0.0;
  double zora_d_ibp = 0.0;
  double zora_d = 0.0;
  double zora_scaled_energy = 0.0;
  double e_so = 0.0;
  double sz = 0.0;
  double lz = 0.0;
  double jz = 0.0;
  double bp_sso = 0.0;
  double bp_soo = 0.0;
  double bp_so_2e = 0.0;
  double bp_mv = 0.0;
  double bp_d1 = 0.0;
  double bp_d2 = 0.0;
  double bp_ssc = 0.0;
  double bp_oo = 0.0;
  double bp_total = 0.0;

  // Core-hole projector telemetry:
  double core_hole_e_h = 0.0;
  double core_hole_n_chi = 0.0;
  double core_hole_var_e_h = 0.0;
  double core_hole_var_lam_n = 0.0;
  double core_hole_max_chi_excl = 0.0;
  double core_hole_lam = 0.0;

  // Full-Lifecycle Auto-Phase telemetry (`0..5`, `-1` when inactive):
  int lifecycle_phase = -1;
};

class CsvStatsWriter {
 public:
  CsvStatsWriter() = default;
  CsvStatsWriter(const std::string& csv_path,
                 const TrainStatsSchema& schema,
                 bool append_if_exists = false);

  void open(const std::string& csv_path,
            const TrainStatsSchema& schema,
            bool append_if_exists = false);

  void write_row(const TrainStatsRow& row, bool flush_now = true);
  void flush();
  void close();

  const std::vector<std::string>& columns() const noexcept { return columns_; }

 private:
  TrainStatsSchema schema_;
  std::vector<std::string> columns_;
  std::ofstream ofs_;
};

// =============================================================================
// NumPy `.npy` v1.0 Reader, Writer & Streaming Appender (`npy_append_array` replacement)
// =============================================================================

/// Serialize a contiguous `double` tensor to raw NumPy `.npy` v1.0 bytes (`<f8`, C-order).
std::vector<std::uint8_t> encode_npy_f64(const double* data,
                                         const std::vector<std::size_t>& shape);

/// Decode a little-endian float64 (`<f8`) or float32 (`<f4`) or int64 (`<i8`) `.npy` byte buffer
/// into a `core::Tensor<double>`.
core::Tensor<double> decode_npy_to_f64(const std::uint8_t* bytes, std::size_t num_bytes);

/// Streaming `.npy` v1.0 file appender for `energy_matrix.npy`, `s2_matrix.npy`,
/// `dipole_matrix.npy`, and `density_matrix.npy`: rewrites the fixed-width 128-byte `.npy`
/// header `shape[0]` in-place on every appended step, 100% readable by `numpy.load()`!
class NpyStreamAppender {
 public:
  NpyStreamAppender() = default;
  NpyStreamAppender(const std::string& path,
                    const std::vector<std::size_t>& item_shape,
                    bool truncate = true);

  void open(const std::string& path,
            const std::vector<std::size_t>& item_shape,
            bool truncate = true);

  /// Append 1 item (`prod(item_shape)` doubles), incrementing `shape = (count, item_shape...)`.
  void append(const double* item_data);

  std::size_t count() const noexcept { return count_; }

 private:
  void rewrite_header();

  std::string path_;
  std::vector<std::size_t> item_shape_;
  std::size_t item_elems_ = 0;
  std::size_t count_ = 0;
  std::size_t data_offset_ = 128;
  std::uint8_t header_major_ = 1;
};

}  // namespace ferminet::opt
