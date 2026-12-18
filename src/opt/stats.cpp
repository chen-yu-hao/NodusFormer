#include "ferminet/opt/stats.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <iomanip>
#include <limits>
#include <sstream>
#include <stdexcept>

namespace ferminet::opt {

// =============================================================================
// Flyvbjerg-Petersen Reblocking (`utils/analysis_tools.py`)
// =============================================================================

ReblockSummary reblock_flyvbjerg_petersen(const double* series,
                                          std::size_t length,
                                          std::size_t burn_in) {
  ReblockSummary out;
  if (series == nullptr || burn_in >= length) {
    return out;
  }

  const std::size_t n0 = length - burn_in;
  std::vector<double> cur(series + burn_in, series + length);

  double sum0 = 0.0;
  for (double x : cur) sum0 += x;
  out.mean = sum0 / static_cast<double>(n0);

  std::size_t iter = 0;
  std::size_t blk_len = 1;
  while (cur.size() >= 2) {
    const std::size_t nb = cur.size();
    double m = 0.0;
    for (double x : cur) m += x;
    m /= static_cast<double>(nb);

    double sq = 0.0;
    for (double x : cur) {
      const double d = x - m;
      sq += d * d;
    }
    // Unbiased sample variance of block means `s^2 / (nb - 1)`, so SE of overall mean is `sqrt(s^2 / (nb * (nb - 1)))`
    const double se = std::sqrt(sq / (static_cast<double>(nb) * static_cast<double>(nb - 1)));
    const double se_err = se / std::sqrt(2.0 * static_cast<double>(nb - 1));

    ReblockLevel lvl;
    lvl.iteration = iter;
    lvl.block_length = blk_len;
    lvl.num_blocks = nb;
    lvl.mean = m;
    lvl.std_err = se;
    lvl.std_err_err = se_err;
    out.levels.push_back(lvl);

    if (iter == 0) {
      out.naive_std_err = se;
      out.std_err = se;
      out.std_err_err = se_err;
    }

    // Pairwise block transformation:
    const std::size_t next_nb = nb / 2;
    if (next_nb < 2) break;
    std::vector<double> next(next_nb, 0.0);
    for (std::size_t i = 0; i < next_nb; ++i) {
      next[i] = 0.5 * (cur[2 * i] + cur[2 * i + 1]);
    }
    cur = std::move(next);
    ++iter;
    blk_len *= 2;
  }

  // `pyblock` optimal block selection: first `k` where `B_k^3 > 2 * n0 * (SE_k / SE_0)^4`
  // AND holds for remaining tail (or fallback to maximum `std_err` across `num_blocks >= 4`):
  if (!out.levels.empty() && out.naive_std_err > 0.0) {
    const double se0 = out.naive_std_err;
    for (std::size_t k = 0; k < out.levels.size(); ++k) {
      const auto& lv = out.levels[k];
      const double b_cubed = std::pow(static_cast<double>(lv.block_length), 3.0);
      const double rhs = 2.0 * static_cast<double>(n0) * std::pow(lv.std_err / se0, 4.0);
      if (b_cubed > rhs) {
        out.std_err = lv.std_err;
        out.std_err_err = lv.std_err_err;
        out.optimal_block_length = lv.block_length;
        out.optimal_iteration = lv.iteration;
        out.found_optimal = true;
        break;
      }
    }
    if (!out.found_optimal) {
      double best_se = out.naive_std_err;
      for (const auto& lv : out.levels) {
        if (lv.num_blocks >= 4 && lv.std_err >= best_se) {
          best_se = lv.std_err;
          out.std_err = lv.std_err;
          out.std_err_err = lv.std_err_err;
          out.optimal_block_length = lv.block_length;
          out.optimal_iteration = lv.iteration;
        }
      }
    }
  }
  return out;
}

// =============================================================================
// CsvStatsWriter (`train_stats.csv`)
// =============================================================================

CsvStatsWriter::CsvStatsWriter(const std::string& csv_path,
                               const TrainStatsSchema& schema,
                               bool append_if_exists) {
  open(csv_path, schema, append_if_exists);
}

void CsvStatsWriter::open(const std::string& csv_path,
                          const TrainStatsSchema& schema,
                          bool append_if_exists) {
  schema_ = schema;
  columns_ = {"step", "energy"};
  if (schema_.is_complex) columns_.push_back("energy_imag");
  columns_.insert(columns_.end(), {"ewmean", "ewvar", "pmove", "variance", "mcmc_width"});

  if (schema_.modern_sampler) {
    columns_.push_back("mcmc_step_size");
    columns_.push_back("msjd");
    if (schema_.smc_enabled) columns_.push_back("smc_ess");
  }

  if (schema_.optimizer == "spring") {
    columns_.insert(columns_.end(), {
        "spring_damping", "spring_momentum", "spring_lr", "spring_trust_scale",
        "spring_fs_norm_sq", "spring_precond_norm_sq", "spring_rnc_alpha",
        "spring_rnc_ess", "spring_rnc_defect", "spring_rnc_backtracks"});
  } else if (schema_.optimizer == "kspring") {
    columns_.insert(columns_.end(), {
        "kspring_damping", "kspring_alpha", "kspring_lr", "kspring_trust_scale",
        "kspring_feff_norm_sq", "kspring_fs_norm_sq", "kspring_rnc_alpha",
        "kspring_rnc_ess", "kspring_rnc_defect"});
  } else if (schema_.optimizer == "ekspring" || schema_.optimizer == "res" ||
             schema_.optimizer == "proximal_ekspring" ||
             schema_.optimizer == "adam_ekspring" || schema_.optimizer == "lifecycle_ekspring") {
    columns_.insert(columns_.end(), {
        "ekspring_damping", "ekspring_alpha", "ekspring_momentum", "ekspring_lr",
        "ekspring_clip_scale", "ekspring_buf_scale", "ekspring_nc",
        "ekspring_metric_sq", "ekspring_oos_fs_norm", "ekspring_geo_scale",
        "ekspring_ess", "ekspring_defect"});
  }

  for (std::size_t s = 0; s < schema_.num_states; ++s) {
    columns_.push_back("energy_" + std::to_string(s));
    columns_.push_back("variance_" + std::to_string(s));
  }

  if (schema_.has_s2) columns_.push_back("s2");
  if (schema_.has_dipole) {
    columns_.insert(columns_.end(), {"dipole_x", "dipole_y", "dipole_z"});
  }
  if (schema_.has_symmetry) {
    columns_.push_back("symm_proj");
    columns_.push_back("symm_err");
    columns_.push_back("symm_var");
    for (const auto& ir : schema_.symmetry_irreps) {
      columns_.push_back("symm_" + ir);
    }
  }

  if (schema_.has_spin_pmove) columns_.push_back("spin_pmove");
  if (schema_.has_ema_energy) columns_.push_back("ema_energy");
  if (schema_.has_zora_scaled) {
    columns_.insert(columns_.end(), {"zora_d_ibp", "zora_d", "zora_scaled_energy"});
  }
  if (schema_.has_spin_orbit) {
    columns_.insert(columns_.end(), {"e_so", "sz", "lz", "jz"});
  }
  if (schema_.has_bp_so_2e) {
    columns_.insert(columns_.end(), {"bp_sso", "bp_soo", "bp_so_2e"});
  }
  if (schema_.has_breit_pauli) {
    columns_.insert(columns_.end(), {"bp_mv", "bp_d1", "bp_d2", "bp_ssc", "bp_oo", "bp_total"});
  }
  if (schema_.has_core_hole) {
    columns_.insert(columns_.end(), {"e_h", "n_chi", "var_e_h", "var_lam_n", "max_chi_excl", "lam"});
  }
  if (schema_.has_lifecycle) {
    columns_.push_back("lifecycle_phase");
  }

  bool exists_nonempty = false;
  if (append_if_exists) {
    std::ifstream chk(csv_path, std::ios::ate | std::ios::binary);
    exists_nonempty = chk.good() && chk.tellg() > 0;
  }

  ofs_.open(csv_path, append_if_exists ? std::ios::app : std::ios::trunc);
  if (!ofs_) {
    throw std::runtime_error("Cannot open CSV stats file: " + csv_path);
  }
  if (!exists_nonempty) {
    for (std::size_t i = 0; i < columns_.size(); ++i) {
      if (i > 0) ofs_ << ',';
      ofs_ << columns_[i];
    }
    ofs_ << '\n';
    ofs_.flush();
  }
}

void CsvStatsWriter::write_row(const TrainStatsRow& r, bool flush_now) {
  if (!ofs_.is_open()) return;
  ofs_ << std::setprecision(16);
  ofs_ << r.step << ',' << r.energy;
  if (schema_.is_complex) ofs_ << ',' << r.energy_imag;
  ofs_ << ',' << r.ewmean << ',' << r.ewvar << ',' << r.pmove
       << ',' << r.variance << ',' << r.mcmc_width;

  if (schema_.modern_sampler) {
    ofs_ << ',' << r.mcmc_step_size << ',' << r.msjd;
    if (schema_.smc_enabled) ofs_ << ',' << r.smc_ess;
  }

  if (schema_.optimizer == "spring") {
    ofs_ << ',' << r.opt.damping << ',' << r.opt.momentum << ',' << r.opt.learning_rate
         << ',' << r.opt.trust_scale << ',' << r.opt.fs_norm_sq << ',' << r.opt.precond_norm_sq
         << ',' << r.opt.rnc.step_fraction << ',' << r.opt.rnc.ess
         << ',' << r.opt.rnc.defect << ',' << r.opt.rnc.backtracks;
  } else if (schema_.optimizer == "kspring") {
    ofs_ << ',' << r.opt.damping << ',' << r.opt.alpha << ',' << r.opt.learning_rate
         << ',' << r.opt.trust_scale << ',' << r.opt.precond_norm_sq << ',' << r.opt.fs_norm_sq
         << ',' << r.opt.rnc.step_fraction << ',' << r.opt.rnc.ess << ',' << r.opt.rnc.defect;
  } else if (schema_.optimizer == "ekspring" || schema_.optimizer == "res" ||
             schema_.optimizer == "proximal_ekspring" ||
             schema_.optimizer == "adam_ekspring" || schema_.optimizer == "lifecycle_ekspring") {
    ofs_ << ',' << r.opt.damping << ',' << r.opt.alpha << ',' << r.opt.momentum
         << ',' << r.opt.learning_rate << ',' << r.opt.trust_scale << ',' << r.opt.buffer_scale
         << ',' << r.opt.norm_constraint << ',' << r.opt.precond_norm_sq
         << ',' << r.opt.oos_fs_norm << ',' << r.opt.rnc.accel_scale
         << ',' << r.opt.rnc.ess << ',' << r.opt.rnc.defect;
  }

  for (std::size_t s = 0; s < schema_.num_states; ++s) {
    const double es = s < r.state_energies.size() ? r.state_energies[s] : 0.0;
    const double vs = s < r.state_variances.size() ? r.state_variances[s] : 0.0;
    ofs_ << ',' << es << ',' << vs;
  }

  if (schema_.has_s2) ofs_ << ',' << r.s2;
  if (schema_.has_dipole) {
    ofs_ << ',' << r.dipole[0] << ',' << r.dipole[1] << ',' << r.dipole[2];
  }
  if (schema_.has_symmetry) {
    ofs_ << ',' << r.symm_proj << ',' << r.symm_err << ',' << r.symm_var;
    for (std::size_t i = 0; i < schema_.symmetry_irreps.size(); ++i) {
      ofs_ << ',' << (i < r.symm_weights.size() ? r.symm_weights[i] : 0.0);
    }
  }
  if (schema_.has_spin_pmove) ofs_ << ',' << r.spin_pmove;
  if (schema_.has_ema_energy) ofs_ << ',' << r.ema_energy;
  if (schema_.has_zora_scaled) {
    ofs_ << ',' << r.zora_d_ibp << ',' << r.zora_d << ',' << r.zora_scaled_energy;
  }
  if (schema_.has_spin_orbit) {
    ofs_ << ',' << r.e_so << ',' << r.sz << ',' << r.lz << ',' << r.jz;
  }
  if (schema_.has_bp_so_2e) {
    ofs_ << ',' << r.bp_sso << ',' << r.bp_soo << ',' << r.bp_so_2e;
  }
  if (schema_.has_breit_pauli) {
    ofs_ << ',' << r.bp_mv << ',' << r.bp_d1 << ',' << r.bp_d2
         << ',' << r.bp_ssc << ',' << r.bp_oo << ',' << r.bp_total;
  }
  if (schema_.has_core_hole) {
    ofs_ << ',' << r.core_hole_e_h << ',' << r.core_hole_n_chi << ',' << r.core_hole_var_e_h
         << ',' << r.core_hole_var_lam_n << ',' << r.core_hole_max_chi_excl << ',' << r.core_hole_lam;
  }
  if (schema_.has_lifecycle) {
    ofs_ << ',' << r.lifecycle_phase;
  }
  ofs_ << '\n';
  if (flush_now) ofs_.flush();
}

void CsvStatsWriter::flush() {
  if (ofs_.is_open()) ofs_.flush();
}

void CsvStatsWriter::close() {
  if (ofs_.is_open()) ofs_.close();
}

// =============================================================================
// NumPy `.npy` v1.0 Codec & Streaming Appender
// =============================================================================

namespace {

constexpr std::size_t kFixedNpyTotalHeader = 128;

std::vector<std::uint8_t> make_npy_v1_header(const std::vector<std::size_t>& shape,
                                             std::size_t total_header_bytes = kFixedNpyTotalHeader) {
  std::ostringstream dict;
  dict << "{'descr': '<f8', 'fortran_order': False, 'shape': (";
  for (std::size_t i = 0; i < shape.size(); ++i) {
    if (i > 0) dict << ", ";
    dict << shape[i];
  }
  if (shape.size() == 1) dict << ",";
  dict << "), }";

  std::string body = dict.str();
  const std::size_t min_total = 10 + body.size() + 1;
  std::size_t total = std::max(total_header_bytes, ((min_total + 63) / 64) * 64);
  const std::size_t header_len = total - 10;

  std::vector<std::uint8_t> hdr(total, static_cast<std::uint8_t>(' '));
  hdr[0] = 0x93;
  hdr[1] = 'N';
  hdr[2] = 'U';
  hdr[3] = 'M';
  hdr[4] = 'P';
  hdr[5] = 'Y';
  hdr[6] = 1;  // major v1
  hdr[7] = 0;  // minor v0
  hdr[8] = static_cast<std::uint8_t>(header_len & 0xFFU);
  hdr[9] = static_cast<std::uint8_t>((header_len >> 8U) & 0xFFU);
  std::memcpy(hdr.data() + 10, body.data(), body.size());
  hdr[total - 1] = '\n';
  return hdr;
}

}  // namespace

std::vector<std::uint8_t> encode_npy_f64(const double* data,
                                         const std::vector<std::size_t>& shape) {
  std::size_t count = 1;
  for (std::size_t d : shape) count *= d;
  if (shape.empty()) count = 1;  // 0D scalar `.npy`

  std::vector<std::uint8_t> out = make_npy_v1_header(shape);
  const std::size_t hdr_sz = out.size();
  const std::size_t data_bytes = count * sizeof(double);
  out.resize(hdr_sz + data_bytes);
  if (data != nullptr && data_bytes > 0) {
    std::memcpy(out.data() + hdr_sz, data, data_bytes);
  }
  return out;
}

core::Tensor<double> decode_npy_to_f64(const std::uint8_t* bytes, std::size_t num_bytes) {
  if (num_bytes < 10 || bytes[0] != 0x93 || std::memcmp(bytes + 1, "NUMPY", 5) != 0) {
    throw std::runtime_error("Invalid NumPy .npy magic header");
  }
  const std::uint8_t major = bytes[6];
  std::size_t hdr_offset = 10;
  std::size_t hdr_len = 0;
  if (major == 1) {
    hdr_len = static_cast<std::size_t>(bytes[8]) |
              (static_cast<std::size_t>(bytes[9]) << 8U);
    hdr_offset = 10;
  } else {
    if (num_bytes < 12) throw std::runtime_error("Truncated .npy v2 header");
    hdr_len = static_cast<std::size_t>(bytes[8]) |
              (static_cast<std::size_t>(bytes[9]) << 8U) |
              (static_cast<std::size_t>(bytes[10]) << 16U) |
              (static_cast<std::size_t>(bytes[11]) << 24U);
    hdr_offset = 12;
  }
  if (hdr_offset + hdr_len > num_bytes) {
    throw std::runtime_error("Truncated .npy header dictionary");
  }

  const std::string hdr_str(reinterpret_cast<const char*>(bytes + hdr_offset), hdr_len);

  // Parse `'descr'`:
  std::string descr = "<f8";
  const std::size_t dpos = hdr_str.find("descr");
  if (dpos != std::string::npos) {
    const std::size_t col = hdr_str.find(':', dpos + 5);
    const std::size_t q1 =
        (col != std::string::npos) ? hdr_str.find_first_of("'\"", col + 1) : std::string::npos;
    const std::size_t q2 =
        (q1 != std::string::npos) ? hdr_str.find_first_of("'\"", q1 + 1) : std::string::npos;
    if (q1 != std::string::npos && q2 != std::string::npos) {
      descr = hdr_str.substr(q1 + 1, q2 - q1 - 1);
    }
  }
  if (!descr.empty() && descr[0] == '>') {
    throw std::runtime_error("Big-endian .npy dtype descr is not supported: " + descr);
  }
  const std::string dtype_body =
      (!descr.empty() && (descr[0] == '<' || descr[0] == '|' || descr[0] == '='))
          ? descr.substr(1)
          : descr;

  // Parse `'fortran_order'`:
  bool fortran_order = false;
  const std::size_t fpos = hdr_str.find("fortran_order");
  if (fpos != std::string::npos) {
    const std::size_t col = hdr_str.find(':', fpos);
    if (col != std::string::npos) {
      std::size_t vpos = col + 1;
      while (vpos < hdr_str.size() && std::isspace(static_cast<unsigned char>(hdr_str[vpos]))) {
        ++vpos;
      }
      if (hdr_str.compare(vpos, 4, "True") == 0) {
        fortran_order = true;
      } else if (hdr_str.compare(vpos, 5, "False") != 0) {
        throw std::runtime_error("Invalid fortran_order value in .npy header");
      }
    }
  }

  // Parse `'shape': (...)`:
  std::vector<std::size_t> shape;
  const std::size_t spos = hdr_str.find("shape");
  if (spos != std::string::npos) {
    const std::size_t lp = hdr_str.find('(', spos);
    const std::size_t rp = (lp != std::string::npos) ? hdr_str.find(')', lp) : std::string::npos;
    if (lp != std::string::npos && rp != std::string::npos) {
      const std::string tup = hdr_str.substr(lp + 1, rp - lp - 1);
      std::size_t idx = 0;
      while (idx < tup.size()) {
        while (idx < tup.size() && !std::isdigit(static_cast<unsigned char>(tup[idx]))) ++idx;
        if (idx >= tup.size()) break;
        std::size_t e = idx;
        while (e < tup.size() && std::isdigit(static_cast<unsigned char>(tup[e]))) ++e;
        shape.push_back(static_cast<std::size_t>(std::stoull(tup.substr(idx, e - idx))));
        idx = e;
      }
    }
  }
  if (shape.empty()) {
    shape.push_back(1);  // Scalar 0D array -> `[1]`
  }
  if (shape.size() > core::kMaxTensorRank) {
    throw std::runtime_error("Unsupported .npy rank > 6 (" + std::to_string(shape.size()) + ")");
  }

  core::Tensor<double> raw_out(shape, true);
  const std::size_t count = raw_out.size();
  const std::uint8_t* payload = bytes + hdr_offset + hdr_len;
  const std::size_t avail = num_bytes - (hdr_offset + hdr_len);

  auto decode_elements = [&](auto type_tag, const char* err_msg) {
    using SrcT = decltype(type_tag);
    if (count > avail / sizeof(SrcT)) throw std::runtime_error(err_msg);
    double* dst = raw_out.data();
    for (std::size_t i = 0; i < count; ++i) {
      SrcT v{};
      std::memcpy(&v, payload + i * sizeof(SrcT), sizeof(SrcT));
      dst[i] = static_cast<double>(v);
    }
  };

  if (dtype_body == "f8") {
    if (count > avail / sizeof(double)) throw std::runtime_error("Truncated <f8 .npy payload");
    if (count > 0) std::memcpy(raw_out.data(), payload, count * sizeof(double));
  } else if (dtype_body == "f4") {
    decode_elements(float{}, "Truncated <f4 .npy payload");
  } else if (dtype_body == "i8") {
    decode_elements(std::int64_t{}, "Truncated <i8 .npy payload");
  } else if (dtype_body == "u8") {
    decode_elements(std::uint64_t{}, "Truncated <u8 .npy payload");
  } else if (dtype_body == "i4") {
    decode_elements(std::int32_t{}, "Truncated <i4 .npy payload");
  } else if (dtype_body == "u4") {
    decode_elements(std::uint32_t{}, "Truncated <u4 .npy payload");
  } else if (dtype_body == "b1" || dtype_body == "u1") {
    decode_elements(std::uint8_t{}, "Truncated byte/bool .npy payload");
  } else {
    throw std::runtime_error("Unsupported .npy dtype descr: " + descr);
  }

  if (!fortran_order || shape.size() <= 1 || count == 0) {
    return raw_out;
  }

  // Convert Fortran column-major payload to C row-major `Tensor<double>`:
  const std::size_t rank = shape.size();
  std::array<std::size_t, core::kMaxTensorRank> f_strides{};
  f_strides[0] = 1;
  for (std::size_t d = 1; d < rank; ++d) {
    f_strides[d] = f_strides[d - 1] * shape[d - 1];
  }
  core::Tensor<double> c_out(shape, false);
  const double* src = raw_out.data();
  double* dst = c_out.data();
  for (std::size_t c_idx = 0; c_idx < count; ++c_idx) {
    std::size_t rem = c_idx;
    std::size_t f_idx = 0;
    for (std::size_t d = rank; d-- > 0;) {
      const std::size_t coord = (shape[d] > 0) ? (rem % shape[d]) : 0;
      rem = (shape[d] > 0) ? (rem / shape[d]) : 0;
      f_idx += coord * f_strides[d];
    }
    dst[c_idx] = src[f_idx];
  }
  return c_out;
}

NpyStreamAppender::NpyStreamAppender(const std::string& path,
                                     const std::vector<std::size_t>& item_shape,
                                     bool truncate) {
  open(path, item_shape, truncate);
}

void NpyStreamAppender::open(const std::string& path,
                             const std::vector<std::size_t>& item_shape,
                             bool truncate) {
  path_ = path;
  item_shape_ = item_shape;
  item_elems_ = 1;
  for (std::size_t d : item_shape_) item_elems_ *= d;
  count_ = 0;

  if (truncate) {
    std::ofstream ofs(path_, std::ios::binary | std::ios::trunc);
    if (!ofs) throw std::runtime_error("Cannot create streaming .npy file: " + path_);
    std::vector<std::size_t> full_shape{0};
    full_shape.insert(full_shape.end(), item_shape_.begin(), item_shape_.end());
    const auto hdr = make_npy_v1_header(full_shape, kFixedNpyTotalHeader);
    ofs.write(reinterpret_cast<const char*>(hdr.data()), static_cast<std::streamsize>(hdr.size()));
  }
}

void NpyStreamAppender::rewrite_header() {
  std::vector<std::size_t> full_shape{count_};
  full_shape.insert(full_shape.end(), item_shape_.begin(), item_shape_.end());
  const auto hdr = make_npy_v1_header(full_shape, kFixedNpyTotalHeader);
  if (hdr.size() != kFixedNpyTotalHeader) {
    throw std::runtime_error("NpyStreamAppender header exceeded fixed 128-byte reservation");
  }
  std::fstream fs(path_, std::ios::in | std::ios::out | std::ios::binary);
  if (!fs) throw std::runtime_error("Cannot rewrite header of .npy file: " + path_);
  fs.seekp(0, std::ios::beg);
  fs.write(reinterpret_cast<const char*>(hdr.data()), static_cast<std::streamsize>(hdr.size()));
}

void NpyStreamAppender::append(const double* item_data) {
  {
    std::ofstream ofs(path_, std::ios::binary | std::ios::app);
    if (!ofs) throw std::runtime_error("Cannot append to .npy file: " + path_);
    ofs.write(reinterpret_cast<const char*>(item_data),
              static_cast<std::streamsize>(item_elems_ * sizeof(double)));
  }
  ++count_;
  rewrite_header();
}

}  // namespace ferminet::opt
