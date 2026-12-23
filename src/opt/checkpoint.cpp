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
#include <limits>
#include <stdexcept>
#include <thread>
#if defined(__unix__) || defined(__APPLE__)
#include <unistd.h>
#endif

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

void push_u64(std::vector<std::uint8_t>& buf, std::uint64_t v) {
  push_u32(buf, static_cast<std::uint32_t>(v & 0xFFFFFFFFULL));
  push_u32(buf, static_cast<std::uint32_t>((v >> 32U) & 0xFFFFFFFFULL));
}

std::uint32_t read_u32(const std::uint8_t* p) noexcept {
  return static_cast<std::uint32_t>(p[0]) |
         (static_cast<std::uint32_t>(p[1]) << 8U) |
         (static_cast<std::uint32_t>(p[2]) << 16U) |
         (static_cast<std::uint32_t>(p[3]) << 24U);
}

std::uint64_t read_u64(const std::uint8_t* p) noexcept {
  return static_cast<std::uint64_t>(read_u32(p)) |
         (static_cast<std::uint64_t>(read_u32(p + 4)) << 32U);
}

struct ZipEntry {
  std::string filename;
  std::vector<std::uint8_t> data;
  std::uint32_t crc32 = 0;
  std::uint64_t local_header_offset = 0;
};

void write_zip_stored(const std::string& path, std::vector<ZipEntry>& entries) {
  constexpr std::uint64_t kZip32Max = 0xFFFFFFFFULL;
  constexpr std::size_t kZip16Max = 0xFFFFU;

#if defined(__unix__) || defined(__APPLE__)
  const auto pid_tag = static_cast<unsigned long>(::getpid());
#else
  const unsigned long pid_tag = 0;
#endif
  const auto tid_tag = std::hash<std::thread::id>{}(std::this_thread::get_id());
  const std::string tmp_path =
      path + ".tmp." + std::to_string(pid_tag) + "_" + std::to_string(tid_tag);

  bool wrote_ok = false;
  struct TempFileCleanup {
    const std::string& p;
    bool& ok;
    ~TempFileCleanup() noexcept {
      if (!ok) {
        std::error_code ec;
        fs::remove(p, ec);
      }
    }
  } cleanup{tmp_path, wrote_ok};

  {
    std::ofstream ofs(tmp_path, std::ios::binary | std::ios::trunc);
    if (!ofs) {
      throw std::runtime_error("Cannot open temporary checkpoint file: " + tmp_path);
    }

    std::uint64_t cursor = 0;
    bool need_zip64_eocd = (entries.size() >= kZip16Max);
    std::vector<std::uint8_t> hdr;
    hdr.reserve(256);

    for (auto& e : entries) {
      if (e.filename.size() > kZip16Max) {
        throw std::runtime_error("ZIP entry filename exceeds 65535 bytes");
      }
      e.crc32 = crc32_ieee(e.data.data(), e.data.size());
      e.local_header_offset = cursor;
      const std::uint64_t sz = e.data.size();
      const bool entry_z64 = (sz >= kZip32Max);
      if (entry_z64 || e.local_header_offset >= kZip32Max) need_zip64_eocd = true;
      const auto fn_len = static_cast<std::uint16_t>(e.filename.size());

      hdr.clear();
      push_u32(hdr, 0x04034B50U);
      push_u16(hdr, entry_z64 ? 45 : 20);
      push_u16(hdr, 0);
      push_u16(hdr, 0);  // ZIP_STORED
      push_u16(hdr, 0);
      push_u16(hdr, 0);
      push_u32(hdr, e.crc32);
      push_u32(hdr, entry_z64 ? 0xFFFFFFFFU : static_cast<std::uint32_t>(sz));
      push_u32(hdr, entry_z64 ? 0xFFFFFFFFU : static_cast<std::uint32_t>(sz));
      push_u16(hdr, fn_len);
      push_u16(hdr, entry_z64 ? 20 : 0);
      hdr.insert(hdr.end(), e.filename.begin(), e.filename.end());
      if (entry_z64) {
        push_u16(hdr, 0x0001U);  // ZIP64 extended information extra field
        push_u16(hdr, 16);
        push_u64(hdr, sz);
        push_u64(hdr, sz);
      }

      ofs.write(reinterpret_cast<const char*>(hdr.data()),
                static_cast<std::streamsize>(hdr.size()));
      if (!e.data.empty()) {
        ofs.write(reinterpret_cast<const char*>(e.data.data()),
                  static_cast<std::streamsize>(e.data.size()));
      }
      cursor += hdr.size() + sz;
    }

    const std::uint64_t cd_offset = cursor;
    if (cd_offset >= kZip32Max) need_zip64_eocd = true;

    for (const auto& e : entries) {
      const std::uint64_t sz = e.data.size();
      const bool sz_z64 = (sz >= kZip32Max);
      const bool off_z64 = (e.local_header_offset >= kZip32Max);
      const std::uint16_t z64_payload =
          static_cast<std::uint16_t>((sz_z64 ? 16 : 0) + (off_z64 ? 8 : 0));
      const std::uint16_t extra_len = z64_payload > 0 ? static_cast<std::uint16_t>(4 + z64_payload) : 0;
      const auto fn_len = static_cast<std::uint16_t>(e.filename.size());

      hdr.clear();
      push_u32(hdr, 0x02014B50U);
      push_u16(hdr, extra_len > 0 ? 45 : 20);
      push_u16(hdr, extra_len > 0 ? 45 : 20);
      push_u16(hdr, 0);
      push_u16(hdr, 0);
      push_u16(hdr, 0);
      push_u16(hdr, 0);
      push_u32(hdr, e.crc32);
      push_u32(hdr, sz_z64 ? 0xFFFFFFFFU : static_cast<std::uint32_t>(sz));
      push_u32(hdr, sz_z64 ? 0xFFFFFFFFU : static_cast<std::uint32_t>(sz));
      push_u16(hdr, fn_len);
      push_u16(hdr, extra_len);
      push_u16(hdr, 0);
      push_u16(hdr, 0);
      push_u16(hdr, 0);
      push_u32(hdr, 0);
      push_u32(hdr, off_z64 ? 0xFFFFFFFFU : static_cast<std::uint32_t>(e.local_header_offset));
      hdr.insert(hdr.end(), e.filename.begin(), e.filename.end());
      if (extra_len > 0) {
        push_u16(hdr, 0x0001U);
        push_u16(hdr, z64_payload);
        if (sz_z64) {
          push_u64(hdr, sz);
          push_u64(hdr, sz);
        }
        if (off_z64) {
          push_u64(hdr, e.local_header_offset);
        }
      }
      ofs.write(reinterpret_cast<const char*>(hdr.data()),
                static_cast<std::streamsize>(hdr.size()));
      cursor += hdr.size();
    }

    const std::uint64_t cd_size = cursor - cd_offset;
    if (cd_size >= kZip32Max) need_zip64_eocd = true;

    hdr.clear();
    if (need_zip64_eocd) {
      const std::uint64_t z64_eocd_off = cursor;
      // ZIP64 End of Central Directory Record (`0x06064b50`):
      push_u32(hdr, 0x06064B50U);
      push_u64(hdr, 44);
      push_u16(hdr, 45);
      push_u16(hdr, 45);
      push_u32(hdr, 0);
      push_u32(hdr, 0);
      push_u64(hdr, entries.size());
      push_u64(hdr, entries.size());
      push_u64(hdr, cd_size);
      push_u64(hdr, cd_offset);
      // ZIP64 End of Central Directory Locator (`0x07064b50`):
      push_u32(hdr, 0x07064B50U);
      push_u32(hdr, 0);
      push_u64(hdr, z64_eocd_off);
      push_u32(hdr, 1);
    }

    // Standard End of Central Directory Record (`0x06054b50`):
    const std::uint16_t eocd_entries =
        entries.size() >= kZip16Max ? 0xFFFFU : static_cast<std::uint16_t>(entries.size());
    push_u32(hdr, 0x06054B50U);
    push_u16(hdr, 0);
    push_u16(hdr, 0);
    push_u16(hdr, eocd_entries);
    push_u16(hdr, eocd_entries);
    push_u32(hdr, cd_size >= kZip32Max ? 0xFFFFFFFFU : static_cast<std::uint32_t>(cd_size));
    push_u32(hdr, cd_offset >= kZip32Max ? 0xFFFFFFFFU : static_cast<std::uint32_t>(cd_offset));
    push_u16(hdr, 0);

    ofs.write(reinterpret_cast<const char*>(hdr.data()),
              static_cast<std::streamsize>(hdr.size()));
    ofs.flush();
    if (!ofs.good()) {
      throw std::runtime_error("Failed writing checkpoint archive: " + tmp_path);
    }
  }
  fs::rename(tmp_path, path);
  wrote_ok = true;
}

std::map<std::string, std::vector<std::uint8_t>> read_zip_stored(const std::string& path) {
  std::ifstream ifs(path, std::ios::binary | std::ios::ate);
  if (!ifs) {
    throw std::runtime_error("Cannot open .npz archive: " + path);
  }
  const auto tell_pos = ifs.tellg();
  if (tell_pos < 0) {
    throw std::runtime_error("Cannot determine .npz archive size: " + path);
  }
  const auto file_sz = static_cast<std::size_t>(tell_pos);
  ifs.seekg(0, std::ios::beg);
  std::vector<std::uint8_t> buf(file_sz);
  if (file_sz > 0) {
    ifs.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(file_sz));
    if (!ifs) {
      throw std::runtime_error("Failed reading .npz archive: " + path);
    }
  }

  // Locate End of Central Directory (`0x06054b50`) from the end of the file:
  if (file_sz < 22) {
    throw std::runtime_error("Corrupt .npz archive (too small): " + path);
  }
  std::size_t eocd_pos = file_sz - 22;
  bool found_eocd = false;
  while (true) {
    if (read_u32(buf.data() + eocd_pos) == 0x06054B50U) {
      const std::uint16_t eocd_comment_len = read_u16(buf.data() + eocd_pos + 20);
      if (eocd_pos + 22ULL + eocd_comment_len == file_sz) {
        found_eocd = true;
        break;
      }
    }
    if (eocd_pos == 0 || (file_sz - eocd_pos) > 65557) break;
    --eocd_pos;
  }
  if (!found_eocd) {
    throw std::runtime_error("Corrupt .npz archive (missing EOCD): " + path);
  }

  std::uint64_t num_entries = read_u16(buf.data() + eocd_pos + 10);
  std::uint64_t cd_pos_u64 = read_u32(buf.data() + eocd_pos + 16);

  // Check optional ZIP64 EOCD Locator (`0x07064b50`) right before EOCD:
  if (eocd_pos >= 20 && read_u32(buf.data() + eocd_pos - 20) == 0x07064B50U) {
    const std::uint64_t z64_off = read_u64(buf.data() + eocd_pos - 12);
    if (z64_off > file_sz || file_sz - z64_off < 56 ||
        read_u32(buf.data() + z64_off) != 0x06064B50U) {
      throw std::runtime_error("Corrupt ZIP64 EOCD record in .npz: " + path);
    }
    num_entries = read_u64(buf.data() + z64_off + 32);
    cd_pos_u64 = read_u64(buf.data() + z64_off + 48);
  }
  if (cd_pos_u64 > file_sz) {
    throw std::runtime_error("Corrupt .npz central directory offset");
  }
  std::size_t cd_pos = static_cast<std::size_t>(cd_pos_u64);

  std::map<std::string, std::vector<std::uint8_t>> files;
  for (std::uint64_t i = 0; i < num_entries; ++i) {
    if (cd_pos > file_sz || file_sz - cd_pos < 46 || read_u32(buf.data() + cd_pos) != 0x02014B50U) {
      throw std::runtime_error("Corrupt .npz central directory entry");
    }
    const std::uint16_t method = read_u16(buf.data() + cd_pos + 10);
    if (method != 0) {
      throw std::runtime_error("Compressed ZIP method != 0 in .npz (use uncompressed np.savez)");
    }
    const std::uint32_t expected_crc = read_u32(buf.data() + cd_pos + 16);
    std::uint64_t comp_sz = read_u32(buf.data() + cd_pos + 20);
    std::uint64_t uncomp_sz = read_u32(buf.data() + cd_pos + 24);
    const std::uint16_t fn_len = read_u16(buf.data() + cd_pos + 28);
    const std::uint16_t extra_len = read_u16(buf.data() + cd_pos + 30);
    const std::uint16_t comment_len = read_u16(buf.data() + cd_pos + 32);
    std::uint64_t local_off = read_u32(buf.data() + cd_pos + 42);

    const std::size_t cd_entry_bytes =
        46ULL + static_cast<std::size_t>(fn_len) + static_cast<std::size_t>(extra_len) +
        static_cast<std::size_t>(comment_len);
    if (file_sz - cd_pos < cd_entry_bytes) {
      throw std::runtime_error("Truncated .npz central directory variable fields");
    }

    std::string fname(reinterpret_cast<const char*>(buf.data() + cd_pos + 46), fn_len);

    // Parse optional ZIP64 extra field (`0x0001`) if 32-bit sentinel `0xFFFFFFFF` is present:
    if (extra_len > 0 &&
        (uncomp_sz == 0xFFFFFFFFULL || comp_sz == 0xFFFFFFFFULL || local_off == 0xFFFFFFFFULL)) {
      const std::uint8_t* ex = buf.data() + cd_pos + 46 + fn_len;
      std::size_t ep = 0;
      while (ep + 4 <= extra_len) {
        const std::uint16_t tag = read_u16(ex + ep);
        const std::uint16_t sz = read_u16(ex + ep + 2);
        ep += 4;
        if (ep + sz > extra_len) break;
        if (tag == 0x0001U) {
          std::size_t cur = 0;
          if (uncomp_sz == 0xFFFFFFFFULL && cur + 8 <= sz) {
            uncomp_sz = read_u64(ex + ep + cur);
            cur += 8;
          }
          if (comp_sz == 0xFFFFFFFFULL && cur + 8 <= sz) {
            comp_sz = read_u64(ex + ep + cur);
            cur += 8;
          }
          if (local_off == 0xFFFFFFFFULL && cur + 8 <= sz) {
            local_off = read_u64(ex + ep + cur);
            cur += 8;
          }
          break;
        }
        ep += sz;
      }
    }
    cd_pos += cd_entry_bytes;

    if (local_off > file_sz || file_sz - static_cast<std::size_t>(local_off) < 30 ||
        read_u32(buf.data() + local_off) != 0x04034B50U) {
      throw std::runtime_error("Corrupt .npz local header for " + fname);
    }
    const auto lo = static_cast<std::size_t>(local_off);
    const std::uint16_t l_fn_len = read_u16(buf.data() + lo + 26);
    const std::uint16_t l_ex_len = read_u16(buf.data() + lo + 28);
    const std::size_t l_hdr_total =
        30ULL + static_cast<std::size_t>(l_fn_len) + static_cast<std::size_t>(l_ex_len);
    if (file_sz - lo < l_hdr_total) {
      throw std::runtime_error("Truncated .npz local header variable fields for " + fname);
    }
    const std::size_t data_off = lo + l_hdr_total;
    if (uncomp_sz > file_sz - data_off) {
      throw std::runtime_error("Truncated .npz member data for " + fname);
    }
    const auto uncomp_sz_st = static_cast<std::size_t>(uncomp_sz);
    const std::uint32_t actual_crc = crc32_ieee(buf.data() + data_off, uncomp_sz_st);
    if (actual_crc != expected_crc) {
      throw std::runtime_error("CRC-32 mismatch in .npz member: " + fname);
    }

    if (fname.size() > 4 && fname.substr(fname.size() - 4) == ".npy") {
      fname.resize(fname.size() - 4);
    }
    files[fname] = std::vector<std::uint8_t>(buf.data() + data_off,
                                             buf.data() + data_off + uncomp_sz_st);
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
  auto is_ekspring_family = [](const std::string& name) {
    return name == "ekspring" || name == "res" || name == "proximal_ekspring" ||
           name == "adam_ekspring" || name == "lifecycle_ekspring";
  };
  const bool ekspring_family_compat =
      is_ekspring_family(expected_optimizer) && is_ekspring_family(out.payload.optimizer_type);
  if (!expected_optimizer.empty() && out.payload.optimizer_type != expected_optimizer &&
      !ekspring_family_compat) {
    compat = false;
  }
  if (!expected_sampler.empty() && out.payload.sampler_kernel != expected_sampler) {
    out.sampler_compatible = false;
  }
  auto is_param_sized_opt_key = [](const std::string& key) -> bool {
    const std::size_t dot = key.rfind('.');
    const std::string leaf = (dot == std::string::npos) ? key : key.substr(dot + 1);
    if (leaf == "phi" || leaf == "mu" || leaf == "nu" || leaf == "velocity" ||
        leaf == "diag_fisher_ema" || leaf == "ekfac_diag_ema" || leaf == "kfac_diag" ||
        leaf == "diag_ema" || leaf == "spring_diag") {
      return true;
    }
    auto ends_with = [&](const char* suf, std::size_t len) {
      return leaf.size() > len && leaf.compare(leaf.size() - len, len, suf) == 0;
    };
    return ends_with("_phi", 4) || ends_with("_mu", 3) || ends_with("_nu", 3) ||
           ends_with("_velocity", 9) || ends_with("_diag_fisher_ema", 16) ||
           ends_with("_ekfac_diag_ema", 15) || ends_with("_kfac_diag", 10) ||
           ends_with("_diag_ema", 9) || ends_with("_diag", 5);
  };

  const std::size_t ref_num_params =
      (expected_num_params > 0) ? expected_num_params : out.payload.params.size();
  if (ref_num_params > 0) {
    for (const auto& kv : out.payload.opt_tensors) {
      if (is_param_sized_opt_key(kv.first) && kv.second.size() != ref_num_params) {
        throw std::runtime_error(
            "Checkpoint optimizer tensor '" + kv.first + "' size mismatch: expected " +
            std::to_string(ref_num_params) + ", got " + std::to_string(kv.second.size()));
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
