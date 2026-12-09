#include "ferminet/opt/checkpoint.hpp"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <stdexcept>

#include "ferminet/opt/stats.hpp"

namespace ferminet::opt {

namespace fs = std::filesystem;

namespace {

// Standard IEEE 802.3 CRC-32 (`0xEDB88320` reflected polynomial) required by PKZIP / `.npz`:
std::uint32_t crc32_ieee(const std::uint8_t* data, std::size_t len) noexcept {
  std::uint32_t crc = 0xFFFFFFFFU;
  for (std::size_t i = 0; i < len; ++i) {
    crc ^= static_cast<std::uint32_t>(data[i]);
    for (int b = 0; b < 8; ++b) {
      const std::uint32_t mask = -(crc & 1U);
      crc = (crc >> 1U) ^ (0xEDB88320U & mask);
    }
  }
  return ~crc;
}

void push_u16(std::vector<std::uint8_t>& buf, std::uint16_t v) {
  buf.push_back(static_cast<std::uint8_t>(v & 0xFFU));
  buf.push_back(static_cast<std::uint8_t>((v >> 8U) & 0xFFU));
}

void push_u32(std::vector<std::uint8_t>& buf, std::uint32_t v) {
  buf.push_back(static_cast<std::uint8_t>(v & 0xFFU));
  buf.push_back(static_cast<std::uint8_t>((v >> 8U) & 0xFFU));
  buf.push_back(static_cast<std::uint8_t>((v >> 16U) & 0xFFU));
  buf.push_back(static_cast<std::uint8_t>((v >> 24U) & 0xFFU));
}

std::uint16_t read_u16(const std::uint8_t* p) noexcept {
  return static_cast<std::uint16_t>(p[0]) |
         static_cast<std::uint16_t>(static_cast<std::uint16_t>(p[1]) << 8U);
}

std::uint32_t read_u32(const std::uint8_t* p) noexcept {
  return static_cast<std::uint32_t>(p[0]) |
         (static_cast<std::uint32_t>(p[1]) << 8U) |
         (static_cast<std::uint32_t>(p[2]) << 16U) |
         (static_cast<std::uint32_t>(p[3]) << 24U);
}

struct ZipEntry {
  std::string filename;
  std::vector<std::uint8_t> data;
  std::uint32_t crc32 = 0;
  std::uint32_t local_header_offset = 0;
};

void write_zip_stored(const std::string& path, std::vector<ZipEntry>& entries) {
  std::vector<std::uint8_t> archive;
  archive.reserve(4096);

  for (auto& e : entries) {
    e.crc32 = crc32_ieee(e.data.data(), e.data.size());
    e.local_header_offset = static_cast<std::uint32_t>(archive.size());
    const auto sz32 = static_cast<std::uint32_t>(e.data.size());
    const auto fn_len = static_cast<std::uint16_t>(e.filename.size());

    // Local File Header (`0x04034b50`):
    push_u32(archive, 0x04034B50U);
    push_u16(archive, 20);      // version needed (2.0)
    push_u16(archive, 0);       // flags
    push_u16(archive, 0);       // compression = 0 (ZIP_STORED)
    push_u16(archive, 0);       // mod time
    push_u16(archive, 0);       // mod date
    push_u32(archive, e.crc32);
    push_u32(archive, sz32);    // compressed size
    push_u32(archive, sz32);    // uncompressed size
    push_u16(archive, fn_len);
    push_u16(archive, 0);       // extra len
    archive.insert(archive.end(), e.filename.begin(), e.filename.end());
    archive.insert(archive.end(), e.data.begin(), e.data.end());
  }

  const auto cd_offset = static_cast<std::uint32_t>(archive.size());
  for (const auto& e : entries) {
    const auto sz32 = static_cast<std::uint32_t>(e.data.size());
    const auto fn_len = static_cast<std::uint16_t>(e.filename.size());

    // Central Directory Header (`0x02014b50`):
    push_u32(archive, 0x02014B50U);
    push_u16(archive, 20);      // version made by
    push_u16(archive, 20);      // version needed
    push_u16(archive, 0);       // flags
    push_u16(archive, 0);       // compression = 0 (ZIP_STORED)
    push_u16(archive, 0);       // mod time
    push_u16(archive, 0);       // mod date
    push_u32(archive, e.crc32);
    push_u32(archive, sz32);
    push_u32(archive, sz32);
    push_u16(archive, fn_len);
    push_u16(archive, 0);       // extra len
    push_u16(archive, 0);       // comment len
    push_u16(archive, 0);       // disk number
    push_u16(archive, 0);       // internal attr
    push_u32(archive, 0);       // external attr
    push_u32(archive, e.local_header_offset);
    archive.insert(archive.end(), e.filename.begin(), e.filename.end());
  }

  const auto cd_size = static_cast<std::uint32_t>(archive.size()) - cd_offset;
  const auto num_entries = static_cast<std::uint16_t>(entries.size());

  // End of Central Directory Record (`0x06054b50`):
  push_u32(archive, 0x06054B50U);
  push_u16(archive, 0);
  push_u16(archive, 0);
  push_u16(archive, num_entries);
  push_u16(archive, num_entries);
  push_u32(archive, cd_size);
  push_u32(archive, cd_offset);
  push_u16(archive, 0);

  const std::string tmp_path = path + ".tmp";
  {
    std::ofstream ofs(tmp_path, std::ios::binary | std::ios::trunc);
    if (!ofs) {
      throw std::runtime_error("Cannot open temporary checkpoint file: " + tmp_path);
    }
    ofs.write(reinterpret_cast<const char*>(archive.data()),
              static_cast<std::streamsize>(archive.size()));
    ofs.flush();
    if (!ofs.good()) {
      throw std::runtime_error("Failed writing checkpoint archive: " + tmp_path);
    }
  }
  fs::rename(tmp_path, path);
}

std::map<std::string, std::vector<std::uint8_t>> read_zip_stored(const std::string& path) {
  std::ifstream ifs(path, std::ios::binary | std::ios::ate);
  if (!ifs) {
    throw std::runtime_error("Cannot open .npz archive: " + path);
  }
  const auto file_sz = static_cast<std::size_t>(ifs.tellg());
  ifs.seekg(0, std::ios::beg);
  std::vector<std::uint8_t> buf(file_sz);
  if (file_sz > 0) {
    ifs.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(file_sz));
  }

  // Locate End of Central Directory (`0x06054b50`) from the end of the file:
  if (file_sz < 22) {
    throw std::runtime_error("Corrupt .npz archive (too small): " + path);
  }
  std::size_t eocd_pos = file_sz - 22;
  bool found_eocd = false;
  while (true) {
    if (read_u32(buf.data() + eocd_pos) == 0x06054B50U) {
      found_eocd = true;
      break;
    }
    if (eocd_pos == 0 || (file_sz - eocd_pos) > 65557) break;
    --eocd_pos;
  }
  if (!found_eocd) {
    throw std::runtime_error("Corrupt .npz archive (missing EOCD): " + path);
  }

  const std::uint16_t num_entries = read_u16(buf.data() + eocd_pos + 10);
  std::size_t cd_pos = read_u32(buf.data() + eocd_pos + 16);

  std::map<std::string, std::vector<std::uint8_t>> files;
  for (std::uint16_t i = 0; i < num_entries; ++i) {
    if (cd_pos + 46 > file_sz || read_u32(buf.data() + cd_pos) != 0x02014B50U) {
      throw std::runtime_error("Corrupt .npz central directory entry");
    }
    const std::uint16_t method = read_u16(buf.data() + cd_pos + 10);
    if (method != 0) {
      throw std::runtime_error("Compressed ZIP method != 0 in .npz (use uncompressed np.savez)");
    }
    const std::uint32_t expected_crc = read_u32(buf.data() + cd_pos + 16);
    const std::uint32_t uncomp_sz = read_u32(buf.data() + cd_pos + 24);
    const std::uint16_t fn_len = read_u16(buf.data() + cd_pos + 28);
    const std::uint16_t extra_len = read_u16(buf.data() + cd_pos + 30);
    const std::uint16_t comment_len = read_u16(buf.data() + cd_pos + 32);
    const std::uint32_t local_off = read_u32(buf.data() + cd_pos + 42);

    std::string fname(reinterpret_cast<const char*>(buf.data() + cd_pos + 46), fn_len);
    cd_pos += 46 + fn_len + extra_len + comment_len;

    if (local_off + 30 > file_sz || read_u32(buf.data() + local_off) != 0x04034B50U) {
      throw std::runtime_error("Corrupt .npz local header for " + fname);
    }
    const std::uint16_t l_fn_len = read_u16(buf.data() + local_off + 26);
    const std::uint16_t l_ex_len = read_u16(buf.data() + local_off + 28);
    const std::size_t data_off = local_off + 30 + l_fn_len + l_ex_len;
    if (data_off + uncomp_sz > file_sz) {
      throw std::runtime_error("Truncated .npz member data for " + fname);
    }
    const std::uint32_t actual_crc = crc32_ieee(buf.data() + data_off, uncomp_sz);
    if (actual_crc != expected_crc) {
      throw std::runtime_error("CRC-32 mismatch in .npz member: " + fname);
    }

    if (fname.size() > 4 && fname.substr(fname.size() - 4) == ".npy") {
      fname.resize(fname.size() - 4);
    }
    files[fname] = std::vector<std::uint8_t>(buf.data() + data_off,
                                             buf.data() + data_off + uncomp_sz);
  }
  return files;
}

core::Tensor<double> resize_walker_batch(const core::Tensor<double>& src,
                                         std::size_t target_b) {
  if (src.empty() || src.rank() != 2 || target_b == 0 || src.dim(0) == target_b) {
    return src;
  }
  const std::size_t old_b = src.dim(0);
  const std::size_t cols = src.dim(1);
  core::Tensor<double> dst({target_b, cols}, false);
  for (std::size_t i = 0; i < target_b; ++i) {
    std::memcpy(dst.matrix_view().row_ptr(i),
                src.matrix_view().row_ptr(i % old_b),
                cols * sizeof(double));
  }
  return dst;
}

std::vector<std::size_t> tensor_shape_vec(const core::Tensor<double>& t) {
  std::vector<std::size_t> s(t.rank());
  for (std::size_t i = 0; i < t.rank(); ++i) s[i] = t.dim(i);
  return s;
}

bool parse_ckpt_step(const std::string& filename, std::int64_t& step_out) {
  const std::string prefix = "qmcjax_ckpt_";
  const std::string suffix = ".npz";
  if (filename.size() <= prefix.size() + suffix.size()) return false;
  if (filename.compare(0, prefix.size(), prefix) != 0) return false;
  if (filename.compare(filename.size() - suffix.size(), suffix.size(), suffix) != 0) return false;
  const std::string digits = filename.substr(prefix.size(),
                                             filename.size() - prefix.size() - suffix.size());
  if (digits.empty()) return false;
  for (char c : digits) {
    if (!std::isdigit(static_cast<unsigned char>(c))) return false;
  }
  step_out = static_cast<std::int64_t>(std::stoll(digits));
  return true;
}

}  // namespace

std::string format_checkpoint_filename(const std::string& dir, std::int64_t step) {
  char buf[64];
  std::snprintf(buf, sizeof(buf), "qmcjax_ckpt_%06lld.npz", static_cast<long long>(step < 0 ? 0 : step));
  if (dir.empty()) return std::string(buf);
  return (fs::path(dir) / buf).string();
}

std::string ensure_save_directory(const std::string& save_path) {
  std::string dir = save_path;
  if (dir.empty()) {
    const std::time_t now = std::time(nullptr);
    std::tm tm_now{};
    localtime_r(&now, &tm_now);
    char buf[64];
    std::strftime(buf, sizeof(buf), "ferminet_%Y_%m_%d_%H_%M_%S", &tm_now);
    dir = buf;
  }
  fs::create_directories(dir);
  return dir;
}

std::string find_last_checkpoint(const std::string& dir) {
  if (dir.empty() || !fs::exists(dir) || !fs::is_directory(dir)) {
    return "";
  }
  std::vector<std::pair<std::int64_t, std::string>> candidates;
  for (const auto& entry : fs::directory_iterator(dir)) {
    if (!entry.is_regular_file()) continue;
    const std::string fname = entry.path().filename().string();
    std::int64_t st = 0;
    if (parse_ckpt_step(fname, st)) {
      candidates.emplace_back(st, entry.path().string());
    }
  }
  std::sort(candidates.begin(), candidates.end(),
            [](const auto& a, const auto& b) { return a.first > b.first; });

  for (const auto& cand : candidates) {
    try {
      (void)read_zip_stored(cand.second);
      return cand.second;
    } catch (...) {
      // Skip corrupt/incomplete checkpoint and fall back to earlier step (`checkpoint.py` behavior)
    }
  }
  return "";
}

std::string resolve_restore_checkpoint(const std::string& save_path,
                                       const std::string& restore_path) {
  const std::string from_save = find_last_checkpoint(save_path);
  if (!from_save.empty()) return from_save;
  return find_last_checkpoint(restore_path);
}

void save_checkpoint_npz(const std::string& npz_path, const CheckpointPayload& payload) {
  const fs::path p(npz_path);
  if (p.has_parent_path() && !p.parent_path().empty()) {
    fs::create_directories(p.parent_path());
  }

  std::vector<ZipEntry> entries;
  auto add_arr = [&](const std::string& name, const double* ptr, const std::vector<std::size_t>& shape) {
    ZipEntry e;
    e.filename = name + ".npy";
    e.data = encode_npy_f64(ptr, shape);
    entries.push_back(std::move(e));
  };

  const double t_dbl = static_cast<double>(payload.step);
  add_arr("t", &t_dbl, {1});
  add_arr("mcmc_width", &payload.mcmc_width, {1});

  if (!payload.positions.empty()) {
    add_arr("positions", payload.positions.data(), tensor_shape_vec(payload.positions));
  }
  if (!payload.spins.empty()) {
    add_arr("spins", payload.spins.data(), tensor_shape_vec(payload.spins));
  }
  if (!payload.atoms.empty()) {
    add_arr("atoms", payload.atoms.data(), tensor_shape_vec(payload.atoms));
  }
  if (!payload.charges.empty()) {
    add_arr("charges", payload.charges.data(), {payload.charges.size()});
  }
  if (!payload.params.empty()) {
    add_arr("params_flat", payload.params.data(), {payload.params.size()});
  }

  // Encode `optimizer_type` as ASCII byte-code doubles so the entire `.npz` uses pure numeric `.npy` arrays
  // (`allow_pickle=False` safe in Python `np.load`!):
  std::vector<double> opt_chars(payload.optimizer_type.size(), 0.0);
  for (std::size_t i = 0; i < payload.optimizer_type.size(); ++i) {
    opt_chars[i] = static_cast<double>(static_cast<unsigned char>(payload.optimizer_type[i]));
  }
  if (!opt_chars.empty()) {
    add_arr("opt_meta/optimizer_type", opt_chars.data(), {opt_chars.size()});
  }
  if (!payload.sampler_kernel.empty()) {
    std::vector<double> sk_chars(payload.sampler_kernel.size(), 0.0);
    for (std::size_t i = 0; i < payload.sampler_kernel.size(); ++i) {
      sk_chars[i] = static_cast<double>(static_cast<unsigned char>(payload.sampler_kernel[i]));
    }
    add_arr("mcmc_meta/kernel", sk_chars.data(), {sk_chars.size()});
  }

  for (const auto& kv : payload.opt_tensors) {
    if (!kv.second.empty()) {
      add_arr("opt/" + kv.first, kv.second.data(), tensor_shape_vec(kv.second));
    }
  }
  for (const auto& kv : payload.extra_tensors) {
    if (!kv.second.empty()) {
      add_arr(kv.first, kv.second.data(), tensor_shape_vec(kv.second));
    }
  }

  write_zip_stored(npz_path, entries);
}

RestoreOutcome load_checkpoint_npz(const std::string& npz_path,
                                   std::size_t target_batch_size,
                                   const std::string& expected_optimizer,
                                   std::size_t expected_num_params,
                                   const std::string& expected_sampler) {
  RestoreOutcome out;
  if (npz_path.empty() || !fs::exists(npz_path)) {
    return out;
  }

  const auto members = read_zip_stored(npz_path);
  out.restored = true;
  out.checkpoint_path = npz_path;

  auto get_tensor = [&](const std::string& key) -> core::Tensor<double> {
    const auto it = members.find(key);
    if (it == members.end()) return core::Tensor<double>{};
    return decode_npy_to_f64(it->second.data(), it->second.size());
  };

  const auto t_arr = get_tensor("t");
  if (!t_arr.empty()) {
    out.payload.step = static_cast<std::int64_t>(std::llround(t_arr[0]));
  }
  out.t_init = out.payload.step + 1;

  const auto w_arr = get_tensor("mcmc_width");
  if (!w_arr.empty()) {
    out.payload.mcmc_width = w_arr[0];
  }

  out.payload.positions = resize_walker_batch(get_tensor("positions"), target_batch_size);
  out.payload.spins = resize_walker_batch(get_tensor("spins"), target_batch_size);
  out.payload.atoms = get_tensor("atoms");

  const auto ch_arr = get_tensor("charges");
  out.payload.charges.assign(ch_arr.data(), ch_arr.data() + ch_arr.size());

  const auto p_arr = get_tensor("params_flat");
  out.payload.params.assign(p_arr.data(), p_arr.data() + p_arr.size());

  const auto opt_type_arr = get_tensor("opt_meta/optimizer_type");
  if (!opt_type_arr.empty()) {
    std::string s;
    s.reserve(opt_type_arr.size());
    for (std::size_t i = 0; i < opt_type_arr.size(); ++i) {
      s.push_back(static_cast<char>(static_cast<int>(std::llround(opt_type_arr[i]))));
    }
    out.payload.optimizer_type = std::move(s);
  }

  const auto sk_arr = get_tensor("mcmc_meta/kernel");
  if (!sk_arr.empty()) {
    std::string sk;
    sk.reserve(sk_arr.size());
    for (std::size_t i = 0; i < sk_arr.size(); ++i) {
      sk.push_back(static_cast<char>(static_cast<int>(std::llround(sk_arr[i]))));
    }
    out.payload.sampler_kernel = std::move(sk);
  }

  for (const auto& kv : members) {
    if (kv.first.rfind("opt/", 0) == 0) {
      out.payload.opt_tensors[kv.first.substr(4)] =
          decode_npy_to_f64(kv.second.data(), kv.second.size());
    } else if (kv.first != "t" && kv.first != "mcmc_width" && kv.first != "positions" &&
               kv.first != "spins" && kv.first != "atoms" && kv.first != "charges" &&
               kv.first != "params_flat" && kv.first != "opt_meta/optimizer_type" &&
               kv.first != "mcmc_meta/kernel") {
      out.payload.extra_tensors[kv.first] =
          decode_npy_to_f64(kv.second.data(), kv.second.size());
    }
  }

  // Cross-optimizer & cross-sampler compatibility check:
  bool compat = !out.payload.opt_tensors.empty();
  if (!expected_optimizer.empty() && out.payload.optimizer_type != expected_optimizer) {
    compat = false;
  }
  if (!expected_sampler.empty() && out.payload.sampler_kernel != expected_sampler) {
    out.sampler_compatible = false;
  }
  if (compat && expected_num_params > 0) {
    for (const auto& kv : out.payload.opt_tensors) {
      // Vector parameter-sized buffers (`phi`, `mu`, `nu`, `velocity`, `diag_fisher_ema`, `ekfac_diag_ema`)
      if ((kv.first == "phi" || kv.first == "mu" || kv.first == "nu" ||
           kv.first == "velocity" || kv.first == "diag_fisher_ema" ||
           kv.first == "ekfac_diag_ema") &&
          kv.second.size() != expected_num_params) {
        compat = false;
        break;
      }
    }
  }
  out.opt_state_compatible = compat;
  return out;
}

PeriodicCheckpointer::PeriodicCheckpointer(std::string save_dir,
                                           double save_frequency_minutes)
    : save_dir_(ensure_save_directory(save_dir)),
      save_interval_sec_(std::max(save_frequency_minutes, 0.0) * 60.0),
      last_save_time_(std::chrono::steady_clock::now()) {}

bool PeriodicCheckpointer::should_save(std::int64_t step,
                                       std::int64_t total_iterations) const noexcept {
  if (total_iterations > 0 && step >= total_iterations - 1) {
    return true;
  }
  const auto elapsed = std::chrono::duration<double>(
      std::chrono::steady_clock::now() - last_save_time_).count();
  return elapsed > save_interval_sec_;
}

std::string PeriodicCheckpointer::save(const CheckpointPayload& payload) {
  const std::string path = format_checkpoint_filename(save_dir_, payload.step);
  save_checkpoint_npz(path, payload);
  last_save_time_ = std::chrono::steady_clock::now();
  return path;
}

}  // namespace ferminet::opt
