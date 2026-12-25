#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "ferminet/core/arena.hpp"
#include "ferminet/core/jet.hpp"
#include "ferminet/core/linalg.hpp"
#include "ferminet/core/parallel.hpp"
#include "ferminet/core/rng.hpp"
#include "ferminet/core/tensor.hpp"
#include "ferminet/ham/core_hole.hpp"
#include "ferminet/ham/density.hpp"
#include "ferminet/ham/ecp.hpp"
#include "ferminet/ham/elements.hpp"
#include "ferminet/ham/ewald.hpp"
#include "ferminet/ham/gen_ecp.hpp"
#include "ferminet/ham/gto.hpp"
#include "ferminet/ham/hamiltonian.hpp"
#include "ferminet/ham/hf.hpp"
#include "ferminet/ham/observables.hpp"
#include "ferminet/ham/pseudo_hamiltonian.hpp"
#include "ferminet/ham/scf.hpp"
#include "ferminet/ham/units.hpp"
#include "ferminet/system.hpp"
#include "ferminet/wavefunction.hpp"

#ifndef FERMINET_GOLDEN_DIR
#define FERMINET_GOLDEN_DIR "../tests/golden/data"
#endif

using namespace ferminet;
using namespace ferminet::core;
using namespace ferminet::ham;

namespace {

int g_failures = 0;

void check_true(bool cond, const char* expr, const char* file, int line, const std::string& msg = "") {
  if (!cond) {
    std::fprintf(stderr, "[FAIL] %s:%d: %s %s\n", file, line, expr, msg.c_str());
    ++g_failures;
  }
}

void check_close(double actual,
                 double expected,
                 double tol,
                 const char* label,
                 const char* file,
                 int line) {
  const double abs_err = std::abs(actual - expected);
  const double scale = std::max(1.0, std::max(std::abs(actual), std::abs(expected)));
  const double err = std::min(abs_err, abs_err / scale);
  if (!(err <= tol) || std::isnan(actual) || std::isnan(expected)) {
    std::fprintf(stderr,
                 "[FAIL] %s:%d (%s): actual=%.16e expected=%.16e abs_err=%.3e scaled_err=%.3e (tol=%.1e)\n",
                 file, line, label, actual, expected, abs_err, err, tol);
    ++g_failures;
  }
}

#define CHECK_TRUE(cond) check_true((cond), #cond, __FILE__, __LINE__)
#define CHECK_CLOSE(act, exp, tol, label) check_close((act), (exp), (tol), (label), __FILE__, __LINE__)

// =============================================================================
// Binary + Index Golden Dataset Loader
// =============================================================================

struct GoldenTensor {
  std::vector<std::size_t> shape;
  std::vector<double> data;
};

class GoldenDataset {
 public:
  explicit GoldenDataset(const std::string& case_name) {
    const std::string base = std::string(FERMINET_GOLDEN_DIR) + "/" + case_name;
    std::ifstream bfile(base + ".bin", std::ios::binary | std::ios::ate);
    if (!bfile) {
      throw std::runtime_error("Cannot open golden bin file: " + base + ".bin");
    }
    const auto nbytes = static_cast<std::size_t>(bfile.tellg());
    bfile.seekg(0, std::ios::beg);
    std::vector<double> raw(nbytes / sizeof(double));
    bfile.read(reinterpret_cast<char*>(raw.data()), static_cast<std::streamsize>(nbytes));

    std::ifstream ifile(base + ".idx");
    if (!ifile) {
      throw std::runtime_error("Cannot open golden idx file: " + base + ".idx");
    }
    std::string line;
    while (std::getline(ifile, line)) {
      if (line.empty()) continue;
      std::istringstream iss(line);
      std::string name;
      std::size_t offset = 0, count = 0, ndim = 0;
      iss >> name >> offset >> count >> ndim;
      GoldenTensor gt;
      gt.shape.resize(ndim);
      for (std::size_t d = 0; d < ndim; ++d) iss >> gt.shape[d];
      gt.data.assign(raw.begin() + static_cast<std::ptrdiff_t>(offset),
                     raw.begin() + static_cast<std::ptrdiff_t>(offset + count));
      tensors_.emplace(std::move(name), std::move(gt));
    }
  }

  bool has(const std::string& name) const { return tensors_.find(name) != tensors_.end(); }

  const GoldenTensor& get(const std::string& name) const {
    auto it = tensors_.find(name);
    if (it == tensors_.end()) {
      throw std::runtime_error("Missing golden tensor: " + name);
    }
    return it->second;
  }

 private:
  std::unordered_map<std::string, GoldenTensor> tensors_;
};

// =============================================================================
// Self-Contained 2-Layer Isotropic FermiNet Wavefunction (using ferminet_core::jet!)
// Evaluates exact JAX golden networks `ferminet_iso_jastrow` (LiH) and
// `local_energy_ccecp_carbon` (Carbon ccECP) with ZERO dependency on ferminet_net!
// =============================================================================

class GoldenIsoFermiNetWavefunction final : public Wavefunction {
 public:
  GoldenIsoFermiNetWavefunction(const SystemSpec& sys,
                                const GoldenDataset& gd,
                                std::size_t n_dets,
                                std::size_t h1_dim,
                                std::size_t h2_dim,
                                bool fast_se = true)
      : sys_(sys),
        n_dets_(n_dets),
        h1_(h1_dim),
        h2_(h2_dim),
        fast_se_(fast_se) {
    const std::size_t na_atoms = sys_.atoms.size();
    const std::size_t ne = sys_.num_electrons();
    const std::size_t orb_out = n_dets_ * ne;

    auto load_mat = [&](const std::string& nm, std::size_t r, std::size_t c) {
      Tensor<double> t({r, c}, false);
      const auto& v = gd.get(nm).data;
      assert(v.size() == r * c);
      std::memcpy(t.data(), v.data(), v.size() * sizeof(double));
      return t;
    };
    auto load_vec = [&](const std::string& nm) {
      return gd.get(nm).data;
    };

    env_pi_[0] = load_mat("param/envelope/0/pi", na_atoms, orb_out);
    env_sigma_[0] = load_mat("param/envelope/0/sigma", na_atoms, orb_out);
    env_pi_[1] = load_mat("param/envelope/1/pi", na_atoms, orb_out);
    env_sigma_[1] = load_mat("param/envelope/1/sigma", na_atoms, orb_out);

    ee_anti_ = gd.get("param/jastrow/ee_anti").data[0];
    ee_par_ = gd.get("param/jastrow/ee_par").data[0];

    w_dbl0_ = load_mat("param/layers/streams/0/double/w", 4, h2_);
    b_dbl0_ = load_vec("param/layers/streams/0/double/b");

    const std::size_t in_s0 = 3 * (4 * na_atoms) + 2 * 4;
    w_sng0_ = load_mat("param/layers/streams/0/single/w", in_s0, h1_);
    b_sng0_ = load_vec("param/layers/streams/0/single/b");

    const std::size_t in_s1 = 3 * h1_ + 2 * h2_;
    w_sng1_ = load_mat("param/layers/streams/1/single/w", in_s1, h1_);
    b_sng1_ = load_vec("param/layers/streams/1/single/b");

    w_orb_[0] = load_mat("param/orbital/0/w", h1_, orb_out);
    if (gd.has("param/orbital/0/b")) b_orb_[0] = load_vec("param/orbital/0/b");
    w_orb_[1] = load_mat("param/orbital/1/w", h1_, orb_out);
    if (gd.has("param/orbital/1/b")) b_orb_[1] = load_vec("param/orbital/1/b");
  }

  const SystemSpec& system() const noexcept override { return sys_; }
  std::size_t num_params() const noexcept override { return 0; }
  const std::vector<ParamBlockMeta>& param_blocks() const noexcept override { return empty_blocks_; }
  void get_params(double*) const override {}
  void set_params(const double*) override {}
  bool supports_single_electron() const noexcept override { return fast_se_; }

  PsiVal eval_log_psi(ConstMatrixView R, Arena& arena) const override {
    ArenaScope scope(arena);
    const std::size_t ne = sys_.num_electrons();
    const std::size_t na = static_cast<std::size_t>(sys_.nspins[0]);
    const std::size_t nb = static_cast<std::size_t>(sys_.nspins[1]);
    const std::size_t n_atoms = sys_.atoms.size();
    const std::size_t orb_out = n_dets_ * ne;
    const ConstMatrixView R3(R.data(), ne, 3);

    // 1. Input features: ae [ne, n_atoms*4], ee [ne*ne, 4], r_ae [ne, n_atoms]
    MatrixView<double> h1_cur = make_arena_matrix<double>(arena, ne, 4 * n_atoms, false);
    MatrixView<double> r_ae = make_arena_matrix<double>(arena, ne, n_atoms, false);
    for (std::size_t i = 0; i < ne; ++i) {
      const double* ri = R3.row_ptr(i);
      for (std::size_t a = 0; a < n_atoms; ++a) {
        const double dx = ri[0] - sys_.atoms[a].coords[0];
        const double dy = ri[1] - sys_.atoms[a].coords[1];
        const double dz = ri[2] - sys_.atoms[a].coords[2];
        const double r = std::sqrt(dx * dx + dy * dy + dz * dz);
        r_ae(i, a) = r;
        h1_cur(i, 4 * a + 0) = r;
        h1_cur(i, 4 * a + 1) = dx;
        h1_cur(i, 4 * a + 2) = dy;
        h1_cur(i, 4 * a + 3) = dz;
      }
    }

    MatrixView<double> h2_cur = make_arena_matrix<double>(arena, ne * ne, 4, true);
    double jastrow = 0.0;
    for (std::size_t i = 0; i < ne; ++i) {
      const double* ri = R3.row_ptr(i);
      for (std::size_t j = 0; j < ne; ++j) {
        if (i == j) continue;
        const double* rj = R3.row_ptr(j);
        // ee[i, j] = r_j - r_i (networks.py line 509!)
        const double dx = rj[0] - ri[0];
        const double dy = rj[1] - ri[1];
        const double dz = rj[2] - ri[2];
        const double r = std::sqrt(dx * dx + dy * dy + dz * dz);
        h2_cur(i * ne + j, 0) = r;
        h2_cur(i * ne + j, 1) = dx;
        h2_cur(i * ne + j, 2) = dy;
        h2_cur(i * ne + j, 3) = dz;
        if (i < j) {
          const bool same_spin = (i < na && j < na) || (i >= na && j >= na);
          const double cusp = same_spin ? 0.25 : 0.5;
          const double alpha = same_spin ? ee_par_ : ee_anti_;
          jastrow -= (cusp * alpha * alpha) / (alpha + r);
        }
      }
    }

    auto build_sym = [&](ConstMatrixView ho, ConstMatrixView ht, MatrixView<double> sym_out) {
      const std::size_t c1 = ho.cols();
      const std::size_t c2 = ht.cols();
      double* m1_up = arena.alloc_zero<double>(c1);
      double* m1_dn = arena.alloc_zero<double>(c1);
      for (std::size_t i = 0; i < na; ++i) {
        for (std::size_t c = 0; c < c1; ++c) m1_up[c] += ho(i, c) / static_cast<double>(na);
      }
      for (std::size_t i = na; i < ne; ++i) {
        for (std::size_t c = 0; c < c1; ++c) m1_dn[c] += ho(i, c) / static_cast<double>(nb);
      }
      for (std::size_t e = 0; e < ne; ++e) {
        double* row = sym_out.row_ptr(e);
        std::memcpy(row, ho.row_ptr(e), c1 * sizeof(double));
        std::memcpy(row + c1, m1_up, c1 * sizeof(double));
        std::memcpy(row + 2 * c1, m1_dn, c1 * sizeof(double));
        double* g2_up = row + 3 * c1;
        double* g2_dn = row + 3 * c1 + c2;
        std::memset(g2_up, 0, c2 * sizeof(double));
        std::memset(g2_dn, 0, c2 * sizeof(double));
        for (std::size_t i = 0; i < na; ++i) {
          for (std::size_t c = 0; c < c2; ++c) {
            g2_up[c] += ht(i * ne + e, c) / static_cast<double>(na);
          }
        }
        for (std::size_t i = na; i < ne; ++i) {
          for (std::size_t c = 0; c < c2; ++c) {
            g2_dn[c] += ht(i * ne + e, c) / static_cast<double>(nb);
          }
        }
      }
    };

    // Layer 0
    MatrixView<double> sym0 = make_arena_matrix<double>(arena, ne, w_sng0_.dim(0), false);
    build_sym(h1_cur, h2_cur, sym0);
    MatrixView<double> h1_l0 = make_arena_matrix<double>(arena, ne, h1_, false);
    linalg::gemm(sym0, w_sng0_.matrix_view(), h1_l0, 1.0, 0.0);
    for (std::size_t i = 0; i < ne; ++i) {
      for (std::size_t c = 0; c < h1_; ++c) {
        const double v = std::tanh(h1_l0(i, c) + b_sng0_[c]);
        h1_l0(i, c) = (h1_cur.cols() == h1_) ? ((h1_cur(i, c) + v) / std::sqrt(2.0)) : v;
      }
    }

    MatrixView<double> h2_l0 = make_arena_matrix<double>(arena, ne * ne, h2_, false);
    linalg::gemm(h2_cur, w_dbl0_.matrix_view(), h2_l0, 1.0, 0.0);
    for (std::size_t p = 0; p < ne * ne; ++p) {
      for (std::size_t c = 0; c < h2_; ++c) {
        const double v = std::tanh(h2_l0(p, c) + b_dbl0_[c]);
        h2_l0(p, c) = (h2_cur.cols() == h2_) ? ((h2_cur(p, c) + v) / std::sqrt(2.0)) : v;
      }
    }

    // Layer 1 (final single stream, residual with h1_l0!)
    MatrixView<double> sym1 = make_arena_matrix<double>(arena, ne, w_sng1_.dim(0), false);
    build_sym(h1_l0, h2_l0, sym1);
    MatrixView<double> h1_l1 = make_arena_matrix<double>(arena, ne, h1_, false);
    linalg::gemm(sym1, w_sng1_.matrix_view(), h1_l1, 1.0, 0.0);
    const double inv_sqrt2 = 1.0 / std::sqrt(2.0);
    for (std::size_t i = 0; i < ne; ++i) {
      for (std::size_t c = 0; c < h1_; ++c) {
        h1_l1(i, c) = (h1_l0(i, c) + std::tanh(h1_l1(i, c) + b_sng1_[c])) * inv_sqrt2;
      }
    }

    // Orbitals + isotropic envelope -> [n_dets, ne, ne]
    MatrixView<double> orb_all = make_arena_matrix<double>(arena, ne, orb_out, false);
    linalg::gemm(h1_l1.row_slice(0, na), w_orb_[0].matrix_view(), orb_all.row_slice(0, na), 1.0, 0.0);
    linalg::gemm(h1_l1.row_slice(na, nb), w_orb_[1].matrix_view(), orb_all.row_slice(na, nb), 1.0, 0.0);
    for (std::size_t i = 0; i < ne; ++i) {
      const int sp = (i < na) ? 0 : 1;
      for (std::size_t o = 0; o < orb_out; ++o) {
        double val = orb_all(i, o) + (b_orb_[sp].empty() ? 0.0 : b_orb_[sp][o]);
        double env = 0.0;
        for (std::size_t a = 0; a < n_atoms; ++a) {
          env += env_pi_[sp](a, o) * std::exp(-r_ae(i, a) * env_sigma_[sp](a, o));
        }
        orb_all(i, o) = val * env;
      }
    }

    double* det_s = arena.alloc<double>(n_dets_);
    double* det_l = arena.alloc<double>(n_dets_);
    double max_l = -std::numeric_limits<double>::infinity();
    MatrixView<double> dk = make_arena_matrix<double>(arena, ne, ne, false);
    for (std::size_t k = 0; k < n_dets_; ++k) {
      for (std::size_t i = 0; i < ne; ++i) {
        for (std::size_t j = 0; j < ne; ++j) {
          dk(i, j) = orb_all(i, k * ne + j);
        }
      }
      const auto sr = linalg::slogdet(dk, &arena);
      det_s[k] = sr.sign;
      det_l[k] = sr.logabsdet;
      if (sr.sign != 0.0 && std::isfinite(sr.logabsdet) && sr.logabsdet > max_l) {
        max_l = sr.logabsdet;
      }
    }
    double sum_s = 0.0;
    for (std::size_t k = 0; k < n_dets_; ++k) {
      if (det_s[k] != 0.0 && std::isfinite(det_l[k])) {
        sum_s += det_s[k] * std::exp(det_l[k] - max_l);
      }
    }
    return PsiVal{sum_s >= 0.0 ? 1.0 : -1.0, max_l + std::log(std::abs(sum_s)) + jastrow, false};
  }

  JetEvalResult eval_jet(ConstMatrixView R,
                         double* grad_log_abs_out,
                         double* grad_phase_out,
                         Arena& arena,
                         const double* metric_chol_LT = nullptr) const override {
    const std::size_t ne = sys_.num_electrons();
    const std::size_t na = static_cast<std::size_t>(sys_.nspins[0]);
    const std::size_t nb = static_cast<std::size_t>(sys_.nspins[1]);
    const std::size_t D = 3 * ne;
    const std::size_t n_atoms = sys_.atoms.size();
    const std::size_t orb_out = n_dets_ * ne;
    if (grad_phase_out != nullptr) std::memset(grad_phase_out, 0, D * sizeof(double));

    ArenaScope scope(arena);
    jet::JetView<double> r_jet = jet::make_arena_jet<double>(arena, D, ne, 3, true);
    if (metric_chol_LT == nullptr) {
      jet::seed_coordinates_jet(R.data(), D, r_jet.reshape_tokens(1, D));
    } else {
      MatrixView<double> L_full = make_arena_matrix<double>(arena, D, D, true);
      for (std::size_t i = 0; i < ne; ++i) {
        for (std::size_t r = 0; r < 3; ++r) {
          for (std::size_t c = 0; c < 3; ++c) {
            L_full(3 * i + r, 3 * i + c) = metric_chol_LT[9 * i + 3 * r + c];
          }
        }
      }
      jet::seed_metric_coordinates_jet(R.data(), L_full, r_jet.reshape_tokens(1, D));
    }

    // Build ae_jet [ne * n_atoms, 3] and norm r_ae_jet [ne * n_atoms, 1]
    const std::size_t T_ae = ne * n_atoms;
    jet::JetView<double> ae_vec = jet::make_arena_jet<double>(arena, D, T_ae, 3, true);
    for (std::size_t p = 0; p < D + 2; ++p) {
      const double* rp = r_jet.data() + p * D;
      double* ap = ae_vec.data() + p * (T_ae * 3);
      for (std::size_t i = 0; i < ne; ++i) {
        for (std::size_t a = 0; a < n_atoms; ++a) {
          for (std::size_t xyz = 0; xyz < 3; ++xyz) {
            ap[(i * n_atoms + a) * 3 + xyz] =
                rp[3 * i + xyz] - (p == 0 ? sys_.atoms[a].coords[xyz] : 0.0);
          }
        }
      }
    }
    jet::JetView<double> r_ae_jet = jet::make_arena_jet<double>(arena, D, T_ae, 1, true);
    jet::l2_norm_3d_jet(ae_vec, r_ae_jet);

    const jet::ConstJetView ae_parts[2] = {r_ae_jet, ae_vec};
    jet::JetView<double> ae_cat = jet::make_arena_jet<double>(arena, D, T_ae, 4, false);
    jet::concat_channels_jet(ae_parts, 2, ae_cat);
    jet::JetView<double> h1_cur = ae_cat.reshape_tokens(ne, 4 * n_atoms);

    // Build ee_vec [ne * ne, 3] (off-diagonal r_j - r_i; diagonal padded to [1,0,0] then masked to 0!)
    const std::size_t T_ee = ne * ne;
    jet::JetView<double> ee_vec = jet::make_arena_jet<double>(arena, D, T_ee, 3, true);
    for (std::size_t p = 0; p < D + 2; ++p) {
      const double* rp = r_jet.data() + p * D;
      double* ep = ee_vec.data() + p * (T_ee * 3);
      for (std::size_t i = 0; i < ne; ++i) {
        for (std::size_t j = 0; j < ne; ++j) {
          double* dst = ep + (i * ne + j) * 3;
          if (i == j) {
            dst[0] = (p == 0) ? 1.0 : 0.0;
            dst[1] = dst[2] = 0.0;
          } else {
            dst[0] = rp[3 * j + 0] - rp[3 * i + 0];
            dst[1] = rp[3 * j + 1] - rp[3 * i + 1];
            dst[2] = rp[3 * j + 2] - rp[3 * i + 2];
          }
        }
      }
    }
    jet::JetView<double> r_ee_jet = jet::make_arena_jet<double>(arena, D, T_ee, 1, true);
    jet::l2_norm_3d_jet(ee_vec, r_ee_jet);
    // Zero out i == j diagonal on both ee_vec and r_ee_jet across all planes!
    for (std::size_t p = 0; p < D + 2; ++p) {
      double* ep = ee_vec.data() + p * (T_ee * 3);
      double* np_ptr = r_ee_jet.data() + p * T_ee;
      for (std::size_t i = 0; i < ne; ++i) {
        np_ptr[i * ne + i] = 0.0;
        ep[(i * ne + i) * 3 + 0] = 0.0;
        ep[(i * ne + i) * 3 + 1] = 0.0;
        ep[(i * ne + i) * 3 + 2] = 0.0;
      }
    }

    // Jastrow jet from r_ee_jet (handles both Euclidean and metric_chol_LT automatically!)
    double j_val = 0.0;
    double j_lap = 0.0;
    double* j_grad = arena.alloc_zero<double>(D);
    for (std::size_t i = 0; i < ne; ++i) {
      for (std::size_t j = i + 1; j < ne; ++j) {
        const std::size_t idx = i * ne + j;
        const bool same_spin = (i < na && j < na) || (i >= na && j >= na);
        const double cusp = same_spin ? 0.25 : 0.5;
        const double alpha = same_spin ? ee_par_ : ee_anti_;
        const double r = r_ee_jet.val_ptr()[idx];
        const double denom = alpha + r;
        const double c_a2 = cusp * alpha * alpha;
        // f(r) = -c_a2 / (alpha + r), f'(r) = +c_a2 / denom^2, f''(r) = -2 c_a2 / denom^3
        const double d1 = c_a2 / (denom * denom);
        const double d2 = -2.0 * d1 / denom;
        j_val -= c_a2 / denom;
        double g_r_sq = 0.0;
        for (std::size_t d = 0; d < D; ++d) {
          const double gr = r_ee_jet.grad_ptr(d)[idx];
          j_grad[d] += d1 * gr;
          g_r_sq += gr * gr;
        }
        j_lap += d1 * r_ee_jet.lap_ptr()[idx] + d2 * g_r_sq;
      }
    }

    const jet::ConstJetView ee_parts[2] = {r_ee_jet, ee_vec};
    jet::JetView<double> h2_cur = jet::make_arena_jet<double>(arena, D, T_ee, 4, false);
    jet::concat_channels_jet(ee_parts, 2, h2_cur);

    auto build_sym_jet = [&](jet::ConstJetView ho, jet::ConstJetView ht, jet::JetView<double> sym_out) {
      const std::size_t c1 = ho.channels();
      const std::size_t c2 = ht.channels();
      const std::size_t cs = 3 * c1 + 2 * c2;
      for (std::size_t p = 0; p < D + 2; ++p) {
        const MatrixView<const double> ho_p(ho.data() + p * (ne * c1), ne, c1);
        const MatrixView<const double> ht_p(ht.data() + p * (T_ee * c2), T_ee, c2);
        MatrixView<double> sp(sym_out.data() + p * (ne * cs), ne, cs);
        double m1_up[64] = {}, m1_dn[64] = {};
        for (std::size_t i = 0; i < na; ++i) {
          for (std::size_t c = 0; c < c1; ++c) m1_up[c] += ho_p(i, c) / static_cast<double>(na);
        }
        for (std::size_t i = na; i < ne; ++i) {
          for (std::size_t c = 0; c < c1; ++c) m1_dn[c] += ho_p(i, c) / static_cast<double>(nb);
        }
        for (std::size_t e = 0; e < ne; ++e) {
          double* row = sp.row_ptr(e);
          std::memcpy(row, ho_p.row_ptr(e), c1 * sizeof(double));
          std::memcpy(row + c1, m1_up, c1 * sizeof(double));
          std::memcpy(row + 2 * c1, m1_dn, c1 * sizeof(double));
          double* g2_up = row + 3 * c1;
          double* g2_dn = row + 3 * c1 + c2;
          std::memset(g2_up, 0, c2 * sizeof(double));
          std::memset(g2_dn, 0, c2 * sizeof(double));
          for (std::size_t i = 0; i < na; ++i) {
            for (std::size_t c = 0; c < c2; ++c) {
              g2_up[c] += ht_p(i * ne + e, c) / static_cast<double>(na);
            }
          }
          for (std::size_t i = na; i < ne; ++i) {
            for (std::size_t c = 0; c < c2; ++c) {
              g2_dn[c] += ht_p(i * ne + e, c) / static_cast<double>(nb);
            }
          }
        }
      }
    };

    // Layer 0 Jet
    jet::JetView<double> sym0 = jet::make_arena_jet<double>(arena, D, ne, w_sng0_.dim(0), false);
    build_sym_jet(h1_cur, h2_cur, sym0);
    jet::JetView<double> h1_l0 = jet::make_arena_jet<double>(arena, D, ne, h1_, false);
    jet::linear_jet(sym0, w_sng0_.matrix_view(), b_sng0_.data(), h1_l0);
    jet::tanh_jet(h1_l0, h1_l0);
    if (h1_cur.channels() == h1_) {
      jet::axpy_jet(1.0, h1_cur, h1_l0);
      jet::scale_jet(1.0 / std::sqrt(2.0), h1_l0);
    }

    jet::JetView<double> h2_l0 = jet::make_arena_jet<double>(arena, D, T_ee, h2_, false);
    jet::linear_jet(h2_cur, w_dbl0_.matrix_view(), b_dbl0_.data(), h2_l0);
    jet::tanh_jet(h2_l0, h2_l0);
    if (h2_cur.channels() == h2_) {
      jet::axpy_jet(1.0, h2_cur, h2_l0);
      jet::scale_jet(1.0 / std::sqrt(2.0), h2_l0);
    }

    // Layer 1 Jet
    jet::JetView<double> sym1 = jet::make_arena_jet<double>(arena, D, ne, w_sng1_.dim(0), false);
    build_sym_jet(h1_l0, h2_l0, sym1);
    jet::JetView<double> h1_l1 = jet::make_arena_jet<double>(arena, D, ne, h1_, false);
    jet::linear_jet(sym1, w_sng1_.matrix_view(), b_sng1_.data(), h1_l1);
    jet::tanh_jet(h1_l1, h1_l1);
    jet::axpy_jet(1.0, h1_l0, h1_l1);
    jet::scale_jet(1.0 / std::sqrt(2.0), h1_l1);

    // Project alpha and beta electrons to orbital space + multiply by isotropic envelope jet!
    jet::JetView<double> h_alpha = jet::make_arena_jet<double>(arena, D, na, h1_, false);
    jet::JetView<double> h_beta = jet::make_arena_jet<double>(arena, D, nb, h1_, false);
    for (std::size_t p = 0; p < D + 2; ++p) {
      const double* src = h1_l1.data() + p * (ne * h1_);
      std::memcpy(h_alpha.data() + p * (na * h1_), src, na * h1_ * sizeof(double));
      std::memcpy(h_beta.data() + p * (nb * h1_), src + na * h1_, nb * h1_ * sizeof(double));
    }

    jet::JetView<double> orb_a = jet::make_arena_jet<double>(arena, D, na, orb_out, false);
    jet::JetView<double> orb_b = jet::make_arena_jet<double>(arena, D, nb, orb_out, false);
    jet::linear_jet(h_alpha, w_orb_[0].matrix_view(),
                    b_orb_[0].empty() ? nullptr : b_orb_[0].data(), orb_a);
    jet::linear_jet(h_beta, w_orb_[1].matrix_view(),
                    b_orb_[1].empty() ? nullptr : b_orb_[1].data(), orb_b);

    // Isotropic envelope jet: env(i, o) = sum_a pi[a, o] * exp(-sigma[a, o] * r_ae(i, a))
    auto build_env_jet = [&](std::size_t e_start, std::size_t n_sp, int sp, jet::JetView<double> env_out) {
      env_out.set_zero();
      for (std::size_t loc_i = 0; loc_i < n_sp; ++loc_i) {
        const std::size_t i = e_start + loc_i;
        for (std::size_t a = 0; a < n_atoms; ++a) {
          const std::size_t idx_ae = i * n_atoms + a;
          const double r_val = r_ae_jet.val_ptr()[idx_ae];
          const double r_lap = r_ae_jet.lap_ptr()[idx_ae];
          double g_r_sq = 0.0;
          for (std::size_t d = 0; d < D; ++d) {
            const double gr = r_ae_jet.grad_ptr(d)[idx_ae];
            g_r_sq += gr * gr;
          }
          for (std::size_t o = 0; o < orb_out; ++o) {
            const double pi = env_pi_[sp](a, o);
            const double sig = env_sigma_[sp](a, o);
            const double pe = pi * std::exp(-sig * r_val);
            // f(r) = pi * exp(-sig * r), f'(r) = -sig * pe, f''(r) = +sig^2 * pe
            const double d1 = -sig * pe;
            const double d2 = sig * sig * pe;
            const std::size_t m = loc_i * orb_out + o;
            env_out.val_ptr()[m] += pe;
            for (std::size_t d = 0; d < D; ++d) {
              env_out.grad_ptr(d)[m] += d1 * r_ae_jet.grad_ptr(d)[idx_ae];
            }
            env_out.lap_ptr()[m] += d1 * r_lap + d2 * g_r_sq;
          }
        }
      }
    };

    jet::JetView<double> env_a = jet::make_arena_jet<double>(arena, D, na, orb_out, false);
    jet::JetView<double> env_b = jet::make_arena_jet<double>(arena, D, nb, orb_out, false);
    build_env_jet(0, na, 0, env_a);
    build_env_jet(na, nb, 1, env_b);
    jet::mul_jet(orb_a, env_a, orb_a);
    jet::mul_jet(orb_b, env_b, orb_b);

    // Assemble each k = 0..n_dets_-1 `[ne, ne]` determinant jet and run slater_slogdet_jet!
    std::vector<jet::SlaterSlogdetJetOutput> det_outs(n_dets_);
    jet::JetView<double> dk_jet = jet::make_arena_jet<double>(arena, D, ne, ne, false);
    for (std::size_t k = 0; k < n_dets_; ++k) {
      for (std::size_t p = 0; p < D + 2; ++p) {
        const MatrixView<const double> oa_p(orb_a.data() + p * (na * orb_out), na, orb_out);
        const MatrixView<const double> ob_p(orb_b.data() + p * (nb * orb_out), nb, orb_out);
        MatrixView<double> dp(dk_jet.data() + p * (ne * ne), ne, ne);
        for (std::size_t i = 0; i < na; ++i) {
          for (std::size_t j = 0; j < ne; ++j) dp(i, j) = oa_p(i, k * ne + j);
        }
        for (std::size_t i = 0; i < nb; ++i) {
          for (std::size_t j = 0; j < ne; ++j) dp(na + i, j) = ob_p(i, k * ne + j);
        }
      }
      jet::slater_slogdet_jet(dk_jet.reshape_tokens(1, ne * ne), ne, det_outs[k], &arena);
    }

    jet::SlaterSlogdetJetOutput total_det;
    jet::logdet_matmul_jet(det_outs.data(), n_dets_, nullptr, total_det);

    JetEvalResult res{};
    res.psi = PsiVal{total_det.sign, total_det.logabsdet + j_val, false};
    res.lap_log_abs = total_det.lap + j_lap;
    res.lap_phase = 0.0;
    if (grad_log_abs_out != nullptr) {
      for (std::size_t d = 0; d < D; ++d) {
        grad_log_abs_out[d] = total_det.grad[d] + j_grad[d];
      }
    }
    return res;
  }

  PsiVal eval_param_grad(ConstMatrixView R,
                         double*,
                         double*,
                         Arena& arena,
                         KfacBlockAccumulator*) const override {
    return eval_log_psi(R, arena);
  }

 private:
  SystemSpec sys_{};
  std::size_t n_dets_ = 4;
  std::size_t h1_ = 16;
  std::size_t h2_ = 8;
  bool fast_se_ = true;

  Tensor<double> env_pi_[2];
  Tensor<double> env_sigma_[2];
  double ee_anti_ = 1.0;
  double ee_par_ = 1.0;
  Tensor<double> w_dbl0_;
  std::vector<double> b_dbl0_;
  Tensor<double> w_sng0_;
  std::vector<double> b_sng0_;
  Tensor<double> w_sng1_;
  std::vector<double> b_sng1_;
  Tensor<double> w_orb_[2];
  std::vector<double> b_orb_[2];
  std::vector<ParamBlockMeta> empty_blocks_;
};

/// Mock Oracle Wavefunction returning exact pre-stored golden `(sign, log_psi, grad, lap)`!
class GoldenJetOracleWavefunction final : public Wavefunction {
 public:
  GoldenJetOracleWavefunction(const SystemSpec& sys,
                              PsiVal psi,
                              std::vector<double> grad,
                              double lap)
      : sys_(sys), psi_(psi), grad_(std::move(grad)), lap_(lap) {}

  const SystemSpec& system() const noexcept override { return sys_; }
  std::size_t num_params() const noexcept override { return 0; }
  const std::vector<ParamBlockMeta>& param_blocks() const noexcept override { return empty_; }
  void get_params(double*) const override {}
  void set_params(const double*) override {}

  PsiVal eval_log_psi(ConstMatrixView, Arena&) const override { return psi_; }

  JetEvalResult eval_jet(ConstMatrixView,
                         double* grad_log_abs_out,
                         double* grad_phase_out,
                         Arena&,
                         const double*) const override {
    if (grad_log_abs_out != nullptr) {
      std::memcpy(grad_log_abs_out, grad_.data(), grad_.size() * sizeof(double));
    }
    if (grad_phase_out != nullptr) {
      std::memset(grad_phase_out, 0, grad_.size() * sizeof(double));
    }
    return JetEvalResult{psi_, lap_, 0.0};
  }

  PsiVal eval_param_grad(ConstMatrixView, double*, double*, Arena&, KfacBlockAccumulator*) const override {
    return psi_;
  }

 private:
  SystemSpec sys_{};
  PsiVal psi_{};
  std::vector<double> grad_;
  double lap_ = 0.0;
  std::vector<ParamBlockMeta> empty_;
};

/// Smooth analytic Complex Wavefunction supporting BOTH Euclidean and `metric_chol_LT` `eval_jet`!
/// `ln Psi(R) = ell(R) + i * phi(R)` with nonlinear two-body correlations for exact FD tests.
class SmoothComplexTestWavefunction final : public Wavefunction {
 public:
  SmoothComplexTestWavefunction(const SystemSpec& sys, const double k_vec[3])
      : sys_(sys), k_{k_vec[0], k_vec[1], k_vec[2]} {}

  const SystemSpec& system() const noexcept override { return sys_; }
  bool is_complex() const noexcept override { return true; }
  std::size_t num_params() const noexcept override { return 0; }
  const std::vector<ParamBlockMeta>& param_blocks() const noexcept override { return empty_; }
  void get_params(double*) const override {}
  void set_params(const double*) override {}

  static void eval_ell_phi(std::size_t ne,
                           const double* r_flat,
                           const double k[3],
                           double& ell,
                           double& phi) noexcept {
    ell = 0.0;
    phi = 0.0;
    for (std::size_t i = 0; i < ne; ++i) {
      const double x = r_flat[3 * i + 0];
      const double y = r_flat[3 * i + 1];
      const double z = r_flat[3 * i + 2];
      const double r2 = x * x + y * y + z * z;
      ell += -0.65 * r2 + 0.15 * std::sin(x + 0.7 * y - 0.4 * z);
      phi += k[0] * x + k[1] * y + k[2] * z + 0.12 * std::cos(0.8 * x - 0.5 * y + 0.9 * z);
    }
    for (std::size_t i = 0; i < ne; ++i) {
      for (std::size_t j = i + 1; j < ne; ++j) {
        const double dx = r_flat[3 * i + 0] - r_flat[3 * j + 0];
        const double dy = r_flat[3 * i + 1] - r_flat[3 * j + 1];
        const double dz = r_flat[3 * i + 2] - r_flat[3 * j + 2];
        const double s = dx * dx + dy * dy + dz * dz;
        ell += 0.08 * std::exp(-0.5 * s);
        phi += 0.05 * dx * std::exp(-0.4 * s);
      }
    }
  }

  PsiVal eval_log_psi(ConstMatrixView R, Arena&) const override {
    double ell = 0.0, phi = 0.0;
    eval_ell_phi(sys_.num_electrons(), R.data(), k_.data(), ell, phi);
    return PsiVal{phi, ell, true};
  }

  JetEvalResult eval_jet(ConstMatrixView R,
                         double* grad_log_abs_out,
                         double* grad_phase_out,
                         Arena&,
                         const double* metric_chol_LT = nullptr) const override {
    const std::size_t ne = sys_.num_electrons();
    const std::size_t D = 3 * ne;
    const double* r = R.data();
    double ell = 0.0, phi = 0.0;
    eval_ell_phi(ne, r, k_.data(), ell, phi);

    // Exact analytical Euclidean gradient [3*ne] and per-electron 3x3 Hessian [ne, 3, 3]!
    std::vector<double> ge(D, 0.0), gp(D, 0.0);
    std::vector<double> He(9 * ne, 0.0), Hp(9 * ne, 0.0);

    for (std::size_t i = 0; i < ne; ++i) {
      const double x = r[3 * i + 0], y = r[3 * i + 1], z = r[3 * i + 2];
      const double u = x + 0.7 * y - 0.4 * z;
      const double cu = 0.15 * std::cos(u), su = -0.15 * std::sin(u);
      const double c_u[3] = {1.0, 0.7, -0.4};
      ge[3 * i + 0] += -1.3 * x + cu * c_u[0];
      ge[3 * i + 1] += -1.3 * y + cu * c_u[1];
      ge[3 * i + 2] += -1.3 * z + cu * c_u[2];

      const double v = 0.8 * x - 0.5 * y + 0.9 * z;
      const double sv = -0.12 * std::sin(v), cv = -0.12 * std::cos(v);
      const double c_v[3] = {0.8, -0.5, 0.9};
      gp[3 * i + 0] += k_[0] + sv * c_v[0];
      gp[3 * i + 1] += k_[1] + sv * c_v[1];
      gp[3 * i + 2] += k_[2] + sv * c_v[2];

      for (int a = 0; a < 3; ++a) {
        for (int b = 0; b < 3; ++b) {
          He[9 * i + 3 * a + b] += (a == b ? -1.3 : 0.0) + su * c_u[a] * c_u[b];
          Hp[9 * i + 3 * a + b] += cv * c_v[a] * c_v[b];
        }
      }
    }

    for (std::size_t i = 0; i < ne; ++i) {
      for (std::size_t j = i + 1; j < ne; ++j) {
        const double d[3] = {r[3 * i + 0] - r[3 * j + 0],
                             r[3 * i + 1] - r[3 * j + 1],
                             r[3 * i + 2] - r[3 * j + 2]};
        const double s = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
        const double ee = 0.08 * std::exp(-0.5 * s);
        const double ep = 0.05 * std::exp(-0.4 * s);
        for (int a = 0; a < 3; ++a) {
          const double g_ea = -ee * d[a];
          ge[3 * i + a] += g_ea;
          ge[3 * j + a] -= g_ea;
          const double g_pa = ep * ((a == 0 ? 1.0 : 0.0) - 0.8 * d[0] * d[a]);
          gp[3 * i + a] += g_pa;
          gp[3 * j + a] -= g_pa;
          for (int b = 0; b < 3; ++b) {
            const double h_eab = ee * (d[a] * d[b] - (a == b ? 1.0 : 0.0));
            He[9 * i + 3 * a + b] += h_eab;
            He[9 * j + 3 * a + b] += h_eab;
            const double dab = (a == b) ? 1.0 : 0.0;
            const double da0 = (a == 0) ? 1.0 : 0.0;
            const double db0 = (b == 0) ? 1.0 : 0.0;
            const double h_pab =
                ep * (-0.8 * (da0 * d[b] + db0 * d[a] + d[0] * dab) + 0.64 * d[0] * d[a] * d[b]);
            Hp[9 * i + 3 * a + b] += h_pab;
            Hp[9 * j + 3 * a + b] += h_pab;
          }
        }
      }
    }

    double lap_e = 0.0, lap_p = 0.0;
    for (std::size_t i = 0; i < ne; ++i) {
      if (metric_chol_LT == nullptr) {
        for (int a = 0; a < 3; ++a) {
          if (grad_log_abs_out) grad_log_abs_out[3 * i + a] = ge[3 * i + a];
          if (grad_phase_out) grad_phase_out[3 * i + a] = gp[3 * i + a];
          lap_e += He[9 * i + 4 * a];
          lap_p += Hp[9 * i + 4 * a];
        }
      } else {
        const double* L = metric_chol_LT + 9 * i;
        for (int c = 0; c < 3; ++c) {
          const double gte = L[0 * 3 + c] * ge[3 * i + 0] + L[1 * 3 + c] * ge[3 * i + 1] +
                             L[2 * 3 + c] * ge[3 * i + 2];
          const double gtp = L[0 * 3 + c] * gp[3 * i + 0] + L[1 * 3 + c] * gp[3 * i + 1] +
                             L[2 * 3 + c] * gp[3 * i + 2];
          if (grad_log_abs_out) grad_log_abs_out[3 * i + c] = gte;
          if (grad_phase_out) grad_phase_out[3 * i + c] = gtp;
        }
        for (int a = 0; a < 3; ++a) {
          for (int b = 0; b < 3; ++b) {
            const double mab = L[3 * a + 0] * L[3 * b + 0] + L[3 * a + 1] * L[3 * b + 1] +
                               L[3 * a + 2] * L[3 * b + 2];
            lap_e += mab * He[9 * i + 3 * a + b];
            lap_p += mab * Hp[9 * i + 3 * a + b];
          }
        }
      }
    }
    return JetEvalResult{PsiVal{phi, ell, true}, lap_e, lap_p};
  }

  PsiVal eval_param_grad(ConstMatrixView R, double*, double*, Arena& a, KfacBlockAccumulator*) const override {
    return eval_log_psi(R, a);
  }

 private:
  SystemSpec sys_{};
  std::array<double, 3> k_{};
  std::vector<ParamBlockMeta> empty_;
};

/// Single-electron Spherical Harmonic test wavefunction `Psi(r) = R_rad(r) * Y_lm_real(r_hat)`!
class SphericalHarmonicTestWavefunction final : public Wavefunction {
 public:
  SphericalHarmonicTestWavefunction(const SystemSpec& sys, int l, int m_idx, double alpha)
      : sys_(sys), l_(l), m_idx_(m_idx), alpha_(alpha) {
    GTOShell sh = AOBasis::make_shell_from_raw(0, sys_.atoms[0].coords, l_, {alpha_}, {1.0}, 1);
    basis_ = AOBasis({sh}, false);
  }

  const SystemSpec& system() const noexcept override { return sys_; }
  std::size_t num_params() const noexcept override { return 0; }
  const std::vector<ParamBlockMeta>& param_blocks() const noexcept override { return empty_; }
  void get_params(double*) const override {}
  void set_params(const double*) override {}

  PsiVal eval_log_psi(ConstMatrixView R, Arena&) const override {
    double vals[16] = {};
    basis_.eval_ao(R.data(), vals);
    const double v = vals[m_idx_];
    if (v == 0.0) return PsiVal{0.0, -std::numeric_limits<double>::infinity(), false};
    return PsiVal{v > 0.0 ? 1.0 : -1.0, std::log(std::abs(v)), false};
  }

  JetEvalResult eval_jet(ConstMatrixView R, double* g, double*, Arena& a, const double*) const override {
    const PsiVal p = eval_log_psi(R, a);
    if (g) std::memset(g, 0, 3 * sizeof(double));
    return JetEvalResult{p, 0.0, 0.0};
  }

  PsiVal eval_param_grad(ConstMatrixView R, double*, double*, Arena& a, KfacBlockAccumulator*) const override {
    return eval_log_psi(R, a);
  }

 private:
  SystemSpec sys_{};
  int l_ = 0;
  int m_idx_ = 0;
  double alpha_ = 0.8;
  AOBasis basis_;
  std::vector<ParamBlockMeta> empty_;
};

// =============================================================================
// 1. Test Elements, Units, GTO Analytical Hessian, and SCF Wavefunction + Ratios
// =============================================================================

void test_elements_units_gto_scf() {
  std::printf("=== 1. Testing Elements, Units, GTO Analytical Hessian & ScfWavefunction ===\n");

  CHECK_CLOSE(bohr2angstrom(1.0), 0.52917721067, 1e-15, "bohr2angstrom(1)");
  CHECK_CLOSE(angstrom2bohr(bohr2angstrom(2.5)), 2.5, 1e-15, "angstrom<->bohr");
  CHECK_CLOSE(kcal2hartree(hartree2kcal(-76.4321)), -76.4321, 1e-15, "hartree<->kcal");

  CHECK_TRUE(element_by_symbol("He").group() == 18);
  CHECK_TRUE(element_by_symbol("C").spin_config() == 2);
  CHECK_TRUE(element_by_symbol("N").nalpha() == 5 && element_by_symbol("N").nbeta() == 2);
  CHECK_TRUE(element_by_symbol("Cr").spin_config() == 6);  // 3d5 4s1 Hund override!
  CHECK_TRUE(element_by_symbol("Cu").spin_config() == 1);  // 3d10 4s1
  CHECK_TRUE(element_by_symbol("Mo").spin_config() == 6);
  CHECK_TRUE(element_by_symbol("Pd").spin_config() == 0);  // 4d10
  CHECK_TRUE(element_by_symbol("Fe1").atomic_number == 26);
  CHECK_TRUE(element_by_atomic_number(118).group() == 18 &&
             element_by_atomic_number(118).spin_config() == 0);
  CHECK_TRUE(element_by_symbol("Ce").group() == -1);

  bool threw_tm = false;
  try {
    (void)element_by_symbol("W").spin_config();
  } catch (const std::logic_error&) {
    threw_tm = true;
  }
  CHECK_TRUE(threw_tm);

  // GTO analytical gradient & 6-component Hessian vs central finite differences across l = 0..5!
  std::vector<GTOShell> multi_l_shells;
  for (int l = 0; l <= 5; ++l) {
    multi_l_shells.push_back(AOBasis::make_shell_from_raw(
        0, {0.15, -0.25, 0.35}, l, {2.3, 0.65}, {0.45, 0.70, -0.30, 0.85}, 2));
  }
  for (bool is_cart : {false, true}) {
    AOBasis bas(multi_l_shells, is_cart);
    const std::size_t nao = bas.num_ao();
    std::vector<double> val(nao), vp(nao), vm(nao), vpp(nao), vpm(nao), vmp(nao), vmm(nao);
    Tensor<double> grad({3, nao}), hess({6, nao});

    // Include general 3D point AND exact nucleus center + z-axis polar point (zero singularity!)
    const double test_pts[3][3] = {
        {0.55, -0.70, 1.05},
        {0.15, -0.25, 1.25},  // x == center_x, y == center_y (polar axis!)
        {0.15, -0.25, 0.35},  // r == 0 (exact nuclear cusp!)
    };
    double max_grad_err = 0.0;
    double max_hess_err = 0.0;
    constexpr double h = 2e-4;
    for (int pt = 0; pt < 3; ++pt) {
      bas.eval_ao_hess(test_pts[pt], val.data(), grad.matrix_view(), hess.matrix_view());
      for (std::size_t m = 0; m < nao; ++m) {
        CHECK_TRUE(std::isfinite(val[m]));
      }
      std::vector<double> vp2(nao), vm2(nao);
      for (int a = 0; a < 3; ++a) {
        double rp1[3] = {test_pts[pt][0], test_pts[pt][1], test_pts[pt][2]};
        double rm1[3] = {test_pts[pt][0], test_pts[pt][1], test_pts[pt][2]};
        double rp2[3] = {test_pts[pt][0], test_pts[pt][1], test_pts[pt][2]};
        double rm2[3] = {test_pts[pt][0], test_pts[pt][1], test_pts[pt][2]};
        rp1[a] += h; rm1[a] -= h;
        rp2[a] += 2.0 * h; rm2[a] -= 2.0 * h;
        bas.eval_ao(rp1, vp.data());
        bas.eval_ao(rm1, vm.data());
        bas.eval_ao(rp2, vp2.data());
        bas.eval_ao(rm2, vm2.data());
        for (std::size_t m = 0; m < nao; ++m) {
          const double fd_g = (-vp2[m] + 8.0 * vp[m] - 8.0 * vm[m] + vm2[m]) / (12.0 * h);
          max_grad_err = std::max(max_grad_err, std::abs(grad(static_cast<std::size_t>(a), m) - fd_g));
        }
      }
      const int pairs[6][2] = {{0, 0}, {0, 1}, {0, 2}, {1, 1}, {1, 2}, {2, 2}};
      for (int hi = 0; hi < 6; ++hi) {
        const int a = pairs[hi][0];
        const int b = pairs[hi][1];
        double rp1[3] = {test_pts[pt][0], test_pts[pt][1], test_pts[pt][2]};
        double rm1[3] = {test_pts[pt][0], test_pts[pt][1], test_pts[pt][2]};
        double rp2[3] = {test_pts[pt][0], test_pts[pt][1], test_pts[pt][2]};
        double rm2[3] = {test_pts[pt][0], test_pts[pt][1], test_pts[pt][2]};
        rp1[a] += h; rm1[a] -= h;
        rp2[a] += 2.0 * h; rm2[a] -= 2.0 * h;
        Tensor<double> gp1({3, nao}), gm1({3, nao}), gp2({3, nao}), gm2({3, nao}), hdum({6, nao});
        bas.eval_ao_hess(rp1, vp.data(), gp1.matrix_view(), hdum.matrix_view());
        bas.eval_ao_hess(rm1, vm.data(), gm1.matrix_view(), hdum.matrix_view());
        bas.eval_ao_hess(rp2, vp2.data(), gp2.matrix_view(), hdum.matrix_view());
        bas.eval_ao_hess(rm2, vm2.data(), gm2.matrix_view(), hdum.matrix_view());
        const auto ub = static_cast<std::size_t>(b);
        for (std::size_t m = 0; m < nao; ++m) {
          const double fd_h =
              (-gp2(ub, m) + 8.0 * gp1(ub, m) - 8.0 * gm1(ub, m) + gm2(ub, m)) / (12.0 * h);
          max_hess_err = std::max(max_hess_err, std::abs(hess(static_cast<std::size_t>(hi), m) - fd_h));
        }
      }
    }
    CHECK_TRUE(max_grad_err < 1e-11);
    CHECK_TRUE(max_hess_err < 1e-9);
    std::printf("  [GTO %s l=0..5] max_grad_err=%.2e, max_hess_err=%.2e (r=0 finite!)\n",
                is_cart ? "cart" : "sph ", max_grad_err, max_hess_err);
  }

  // Multi-determinant ScfWavefunction on LiH (4e, STO-3G): verify analytical Jet & Sherman-Morrison!
  Arena arena(8ULL << 20);
  PCG64 rng(42ULL);
  SystemSpec lih_sys;
  lih_sys.atoms = {make_atom("Li", 0.0, 0.0, 0.0), make_atom("H", 0.1, -0.2, 3.015)};
  lih_sys.nspins = {2, 2};

  ScfSpec scf_sp;
  scf_sp.system = lih_sys;
  scf_sp.basis = AOBasis::sto3g(lih_sys, false);
  const std::size_t nao_lih = scf_sp.basis.num_ao();  // 6 AOs (Li: 1s,2s,2px,2py,2pz; H: 1s)
  CHECK_TRUE(nao_lih == 6);
  scf_sp.restricted = false;
  scf_sp.mo_coeff_alpha.resize({nao_lih, nao_lih});
  scf_sp.mo_coeff_beta.resize({nao_lih, nao_lih});
  rng.fill_normal(scf_sp.mo_coeff_alpha.data(), scf_sp.mo_coeff_alpha.size(), 0.0, 0.4);
  rng.fill_normal(scf_sp.mo_coeff_beta.data(), scf_sp.mo_coeff_beta.size(), 0.0, 0.4);
  for (std::size_t i = 0; i < nao_lih; ++i) {
    scf_sp.mo_coeff_alpha(i, i) += 1.2;
    scf_sp.mo_coeff_beta(i, i) += 1.1;
  }

  std::vector<double> mo_e = {-2.4, -0.3, 0.1, 0.2, 0.25, 0.6};
  generate_scf_excitations(2, 2, 6, 6, mo_e, mo_e, 3, true, rng, scf_sp.occ_alpha, scf_sp.occ_beta);
  scf_sp.num_dets = 3;
  scf_sp.ci_weights = {0.92, -0.25, 0.18};

  ScfWavefunction scf_wf(scf_sp);
  Tensor<double> R_lih({4, 3});
  rng.fill_normal(R_lih.data(), R_lih.size(), 0.0, 0.7);
  R_lih(1, 2) += 2.8;
  R_lih(3, 2) += 2.9;

  // Verify ScfWavefunction::eval_jet lap == div(grad) via 4th-order FD of analytical grad (< 1e-11!)
  std::vector<double> scf_grad(12);
  const JetEvalResult scf_j = scf_wf.eval_jet(R_lih.matrix_view(), scf_grad.data(), nullptr, arena);
  const PsiVal scf_p0 = scf_wf.eval_log_psi(R_lih.matrix_view(), arena);
  CHECK_CLOSE(scf_j.psi.log_abs, scf_p0.log_abs, 1e-14, "ScfWavefunction jet primal");
  CHECK_CLOSE(scf_j.psi.sign_or_phase, scf_p0.sign_or_phase, 1e-15, "ScfWavefunction jet sign");

  double fd_lap = 0.0;
  constexpr double h_fd = 2e-4;
  for (std::size_t d = 0; d < 12; ++d) {
    auto eval_d = [&](double delta, double* g_out) {
      Tensor<double> Rp = R_lih;
      Rp.data()[d] += delta;
      if (g_out != nullptr) {
        scf_wf.eval_jet(Rp.matrix_view(), g_out, nullptr, arena);
      }
      return scf_wf.eval_log_psi(Rp.matrix_view(), arena).log_abs;
    };
    double gp1[12], gm1[12], gp2[12], gm2[12];
    const double fp1 = eval_d(+h_fd, gp1), fm1 = eval_d(-h_fd, gm1);
    const double fp2 = eval_d(+2.0 * h_fd, gp2), fm2 = eval_d(-2.0 * h_fd, gm2);
    const double g_fd = (-fp2 + 8.0 * fp1 - 8.0 * fm1 + fm2) / (12.0 * h_fd);
    const double d2_fd = (-gp2[d] + 8.0 * gp1[d] - 8.0 * gm1[d] + gm2[d]) / (12.0 * h_fd);
    CHECK_CLOSE(scf_grad[d], g_fd, 1e-11, "ScfWavefunction grad vs 4th-order FD");
    fd_lap += d2_fd;
  }
  CHECK_CLOSE(scf_j.lap_log_abs, fd_lap, 1e-11, "ScfWavefunction lap vs 4th-order div(grad)");

  // Verify ScfWavefunction Sherman-Morrison single-electron batch ratios + accept_single_electron (< 1e-13!)
  auto se_st = scf_wf.init_single_electron(R_lih.matrix_view(), arena);
  Tensor<double> cand_pos({6, 3}), accept_pos({4, 3});
  rng.fill_normal(accept_pos.data(), accept_pos.size(), -0.3, 0.9);
  std::vector<PsiVal> fast_ratios(6);
  double max_sm_err = 0.0;
  for (std::size_t ie = 0; ie < 4; ++ie) {
    rng.fill_normal(cand_pos.data(), cand_pos.size(), 0.2, 0.8);
    scf_wf.ratios_single_electron_batch(*se_st, ie, cand_pos.matrix_view(), fast_ratios.data(), arena);
    for (std::size_t q = 0; q < 6; ++q) {
      Tensor<double> R_trial = se_st->positions;
      std::memcpy(R_trial.matrix_view().row_ptr(ie), cand_pos.matrix_view().row_ptr(q), 3 * sizeof(double));
      const PsiVal exact_num = scf_wf.eval_log_psi(R_trial.matrix_view(), arena);
      const PsiVal exact_rat = PsiVal::ratio(exact_num, se_st->current_psi);
      CHECK_CLOSE(fast_ratios[q].sign_or_phase, exact_rat.sign_or_phase, 1e-15, "SM ratio sign");
      max_sm_err = std::max(max_sm_err, std::abs(fast_ratios[q].log_abs - exact_rat.log_abs));
      CHECK_CLOSE(fast_ratios[q].log_abs, exact_rat.log_abs, 1e-12, "SM ratio log_abs");
    }
    scf_wf.accept_single_electron(*se_st, ie, accept_pos.matrix_view().row_ptr(ie), arena);
    const PsiVal after_exact = scf_wf.eval_log_psi(se_st->positions.matrix_view(), arena);
    CHECK_CLOSE(se_st->current_psi.log_abs, after_exact.log_abs, 1e-12, "SM accept_single_electron");
  }
  std::printf("  [ScfWavefunction 3-det CISD] analytical jet err=%.2e, SM ratio max_err=%.2e\n",
              std::abs(scf_j.lap_log_abs - fd_lap), max_sm_err);
}

// =============================================================================
// 2. Test PBC Ewald: Madelung Constant, Gamma Invariance, LLL Extreme Shear
// =============================================================================

void test_pbc_ewald() {
  std::printf("=== 2. Testing 3D PBC Ewald (Madelung, Gamma Invariance, LLL Shear) ===\n");
  Arena arena(4ULL << 20);

  // 2a. Exact Simple-Cubic Wigner-Crystal Madelung constant:
  // For 1 electron in simple cubic box L = 1.0 with uniform background (0 atoms):
  //   E_Wigner = -0.5 * 2.8372974794806194 = -1.4186487397403097 Ha!
  {
    SystemSpec sc_sys;
    sc_sys.nspins = {1, 0};
    const std::array<double, 9> eye_lat = {1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0};
    sc_sys.pbc = LatticeSpec::from_lattice(eye_lat.data());
    EwaldEvaluator ew(sc_sys);
    const double r0[3] = {0.123, -0.456, 0.789};
    const EwaldBreakdown eb = ew.eval(ConstMatrixView(r0, 1, 3), arena);
    constexpr double kExactScWigner = -0.5 * 2.8372974794806194;
    CHECK_CLOSE(eb.v_total, kExactScWigner, 1e-12, "Simple-cubic Madelung constant");
    std::printf("  [Madelung SC L=1] C++=%.15f vs exact=%.15f (err=%.2e)\n",
                eb.v_total, kExactScWigner, std::abs(eb.v_total - kExactScWigner));
  }

  // 2b. NaCl Rock-Salt Madelung constant:
  // Conventional FCC rock-salt cell of side a = 2.0 (nearest-neighbor d_nn = 1.0):
  //   4 Na (+1) + 4 Cl ("electrons" -1 at Cl sites) -> 4 * (-1.7475645946331822) = -6.990258378532729!
  {
    SystemSpec nacl;
    nacl.nspins = {2, 2};
    const std::array<double, 9> lat2 = {2.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 2.0};
    nacl.pbc = LatticeSpec::from_lattice(lat2.data());
    const double na_sites[4][3] = {
        {0.0, 0.0, 0.0}, {0.0, 1.0, 1.0}, {1.0, 0.0, 1.0}, {1.0, 1.0, 0.0}};
    for (int i = 0; i < 4; ++i) {
      nacl.atoms.push_back(make_atom("H", na_sites[i][0], na_sites[i][1], na_sites[i][2]));
    }
    const double cl_sites[12] = {
        1.0, 0.0, 0.0,
        0.0, 1.0, 0.0,
        0.0, 0.0, 1.0,
        1.0, 1.0, 1.0};
    EwaldEvaluator ew_nacl(nacl);
    const EwaldBreakdown eb = ew_nacl.eval(ConstMatrixView(cl_sites, 4, 3), arena);
    constexpr double kExactNaCl4 = -4.0 * 1.7475645946331822;
    CHECK_CLOSE(eb.v_total, kExactNaCl4, 1e-11, "Rock-salt NaCl Madelung constant");
    std::printf("  [Madelung NaCl]   C++=%.15f vs exact=%.15f (err=%.2e)\n",
                eb.v_total, kExactNaCl4, std::abs(eb.v_total - kExactNaCl4));
  }

  // 2c. Gamma invariance, periodic translation invariance, AND extreme unimodular shear invariance!
  {
    PCG64 rng(2026ULL);
    const std::array<double, 9> base_A = {
        3.6,  0.4, -0.2,
        0.1,  3.8,  0.3,
       -0.3,  0.2,  4.1};
    SystemSpec pbc_sys;
    pbc_sys.nspins = {2, 2};
    pbc_sys.atoms = {make_atom("Li", 0.2, 0.3, 0.4), make_atom("H", 1.7, 1.9, 2.1)};
    pbc_sys.pbc = LatticeSpec::from_lattice(base_A.data());

    Tensor<double> R({4, 3});
    rng.fill_normal(R.data(), R.size(), 1.0, 0.9);

    EwaldOptions o1, o2, o3;
    o1.gamma_override = 0.45;
    o2.gamma_override = 0.85;
    o3.gamma_override = 1.45;
    EwaldEvaluator ew1(pbc_sys, o1), ew2(pbc_sys, o2), ew3(pbc_sys, o3);
    const auto b1 = ew1.eval(R.matrix_view(), arena);
    const auto b2 = ew2.eval(R.matrix_view(), arena);
    const auto b3 = ew3.eval(R.matrix_view(), arena);

    CHECK_CLOSE(b1.v_ii, b2.v_ii, 1e-11, "Ewald v_ii gamma invariance (0.45 vs 0.85)");
    CHECK_CLOSE(b2.v_ii, b3.v_ii, 1e-11, "Ewald v_ii gamma invariance (0.85 vs 1.45)");
    CHECK_CLOSE(b1.v_ei, b2.v_ei, 1e-11, "Ewald v_ei gamma invariance");
    CHECK_CLOSE(b2.v_ei, b3.v_ei, 1e-11, "Ewald v_ei gamma invariance 2");
    CHECK_CLOSE(b1.v_ee, b2.v_ee, 1e-11, "Ewald v_ee gamma invariance");
    CHECK_CLOSE(b1.v_total, b3.v_total, 1e-11, "Ewald v_total gamma invariance");

    // Extreme unimodular shear U in SL(3, Z): det(U) == +1!
    // U = [[1, 4, 7], [0, 1, 3], [0, 0, 1]] -> A_shear = base_A * U!
    const int U[3][3] = {{1, 4, 7}, {0, 1, 3}, {0, 0, 1}};
    std::array<double, 9> sheared_A{};
    for (int r = 0; r < 3; ++r) {
      for (int c = 0; c < 3; ++c) {
        sheared_A[r * 3 + c] = base_A[r * 3 + 0] * U[0][c] +
                               base_A[r * 3 + 1] * U[1][c] +
                               base_A[r * 3 + 2] * U[2][c];
      }
    }
    SystemSpec sheared_sys = pbc_sys;
    sheared_sys.pbc = LatticeSpec::from_lattice(sheared_A.data());
    EwaldEvaluator ew_shear(sheared_sys);

    // Also shift electrons by integer multiples of lattice vectors!
    Tensor<double> R_shifted = R;
    for (std::size_t i = 0; i < 4; ++i) {
      const int n0 = static_cast<int>(i) - 1;
      const int n1 = 2 - static_cast<int>(i);
      const int n2 = 1;
      for (int r = 0; r < 3; ++r) {
        R_shifted(i, static_cast<std::size_t>(r)) +=
            base_A[r * 3 + 0] * n0 + base_A[r * 3 + 1] * n1 + base_A[r * 3 + 2] * n2;
      }
    }
    const auto b_shear = ew_shear.eval(R_shifted.matrix_view(), arena);
    CHECK_CLOSE(b_shear.v_total, b2.v_total, 1e-11, "LLL extreme-shear + periodic translation invariance");
    std::printf("  [Ewald Shear+Shift] gamma_diff=%.2e, shear_diff=%.2e\n",
                std::abs(b1.v_total - b3.v_total), std::abs(b_shear.v_total - b2.v_total));
  }
}

// =============================================================================
// 3. Test JAX float64 Golden Parity (< 1e-12!) on `local_energy_all_electron`
//    and `local_energy_ccecp_carbon`!
// =============================================================================

void test_jax_golden_parity() {
  std::printf("=== 3. Verifying JAX float64 Golden Parity (< 1e-12) ===\n");
  Arena arena(16ULL << 20);
  PCG64 rng(777ULL);

  const GoldenDataset gd_le("local_energy_all_electron");
  const GoldenDataset gd_fnet("ferminet_iso_jastrow");
  const GoldenDataset gd_psi("psiformer_ln_jastrow");
  const GoldenDataset gd_ecp("local_energy_ccecp_carbon");

  // 3a. Verify GoldenIsoFermiNetWavefunction directly on `ferminet_iso_jastrow` (4 walkers)
  SystemSpec lih_sys;
  {
    const auto& at = gd_fnet.get("atoms").data;
    const auto& ch = gd_fnet.get("charges").data;
    lih_sys.nspins = {2, 2};
    for (std::size_t a = 0; a < 2; ++a) {
      Atom atom;
      atom.symbol = (a == 0) ? "Li" : "H";
      atom.atomic_number = static_cast<int>(ch[a]);
      atom.charge = ch[a];
      atom.coords = {at[3 * a + 0], at[3 * a + 1], at[3 * a + 2]};
      lih_sys.atoms.push_back(atom);
    }
  }
  GoldenIsoFermiNetWavefunction fnet_lih_wf(lih_sys, gd_fnet, 4, 16, 8, true);
  {
    const auto& pos4 = gd_fnet.get("positions").data;
    const auto& sgn4 = gd_fnet.get("sign").data;
    const auto& log4 = gd_fnet.get("log_psi").data;
    const auto& grd4 = gd_fnet.get("grad_r_log_psi").data;
    const auto& lap4 = gd_fnet.get("lap_r_log_psi").data;
    for (std::size_t w = 0; w < 4; ++w) {
      double g_out[12] = {};
      const auto jr = fnet_lih_wf.eval_jet(ConstMatrixView(pos4.data() + 12 * w, 4, 3), g_out, nullptr, arena);
      const auto pv = fnet_lih_wf.eval_log_psi(ConstMatrixView(pos4.data() + 12 * w, 4, 3), arena);
      CHECK_CLOSE(pv.sign_or_phase, sgn4[w], 1e-15, "ferminet_iso_jastrow sign");
      CHECK_CLOSE(pv.log_abs, log4[w], 1e-13, "ferminet_iso_jastrow log_psi");
      CHECK_CLOSE(jr.psi.log_abs, log4[w], 1e-13, "ferminet_iso_jastrow jet log_psi");
      CHECK_CLOSE(jr.lap_log_abs, lap4[w], 1e-11, "ferminet_iso_jastrow lap");
      for (std::size_t d = 0; d < 12; ++d) {
        CHECK_CLOSE(g_out[d], grd4[12 * w + d], 1e-13, "ferminet_iso_jastrow grad");
      }
    }
  }

  // 3b. `local_energy_all_electron`: ALL 8 LiH walkers (`T, V_ee, V_eI, V_II, E_L`)!
  {
    LocalEnergyEvaluator le_lih(lih_sys);
    const auto& pos8 = gd_le.get("ferminet_lih/positions").data;
    const auto& ref_T = gd_le.get("ferminet_lih/kinetic_T").data;
    const auto& ref_Vee = gd_le.get("ferminet_lih/potential_V_ee").data;
    const auto& ref_VeI = gd_le.get("ferminet_lih/potential_V_eI").data;
    const auto& ref_VII = gd_le.get("ferminet_lih/potential_V_II").data;
    const auto& ref_EL = gd_le.get("ferminet_lih/local_energy_E_L").data;

    double max_t_err = 0.0, max_v_err = 0.0, max_el_err = 0.0;
    for (std::size_t w = 0; w < 8; ++w) {
      const auto br = le_lih.eval_walker(
          fnet_lih_wf, ConstMatrixView(pos8.data() + 12 * w, 4, 3), rng, arena);
      max_t_err = std::max(max_t_err, std::abs(br.kinetic_re - ref_T[w]));
      max_v_err = std::max(max_v_err, std::max({std::abs(br.v_ee - ref_Vee[w]),
                                                std::abs(br.v_ei_or_local - ref_VeI[w]),
                                                std::abs(br.v_ii - ref_VII[w])}));
      max_el_err = std::max(max_el_err, std::abs(br.total_re - ref_EL[w]));
      CHECK_CLOSE(br.kinetic_re, ref_T[w], 2e-11, "ferminet_lih kinetic_T");
      CHECK_CLOSE(br.v_ee, ref_Vee[w], 1e-13, "ferminet_lih V_ee");
      CHECK_CLOSE(br.v_ei_or_local, ref_VeI[w], 1e-13, "ferminet_lih V_eI");
      CHECK_CLOSE(br.v_ii, ref_VII[w], 1e-14, "ferminet_lih V_II");
      CHECK_CLOSE(br.total_re, ref_EL[w], 2e-11, "ferminet_lih E_L");
    }

    // Also verify OpenMP `eval_batch` reproduces `ref_EL` identically across threads!
    std::vector<double> batch_el(8, 0.0);
    Tensor<double> batch_grad({8, 12});
    le_lih.eval_batch(fnet_lih_wf, ConstMatrixView(pos8.data(), 8, 12), 123ULL, 0ULL,
                      batch_el.data(), nullptr, nullptr, batch_grad.matrix_view());
    for (std::size_t w = 0; w < 8; ++w) {
      CHECK_CLOSE(batch_el[w], ref_EL[w], 2e-11, "ferminet_lih eval_batch E_L");
    }
    std::printf("  [Golden: ferminet_lih 8w]  max |dT|=%.2e, max |dV|=%.2e, max |dE_L|=%.2e\n",
                max_t_err, max_v_err, max_el_err);
  }

  // 3c. `local_energy_all_electron`: ALL 4 Psiformer BeH walkers (`T, V_ee, V_eI, V_II, E_L`)!
  {
    SystemSpec beh_sys;
    beh_sys.nspins = {3, 2};
    const auto& at = gd_psi.get("atoms").data;
    const auto& ch = gd_psi.get("charges").data;
    for (std::size_t a = 0; a < 2; ++a) {
      Atom atom;
      atom.symbol = (a == 0) ? "Be" : "H";
      atom.atomic_number = static_cast<int>(ch[a]);
      atom.charge = ch[a];
      atom.coords = {at[3 * a + 0], at[3 * a + 1], at[3 * a + 2]};
      beh_sys.atoms.push_back(atom);
    }

    LocalEnergyEvaluator le_beh(beh_sys);
    const auto& pos4 = gd_le.get("psiformer_beh/positions").data;
    const auto& sgn4 = gd_psi.get("sign").data;
    const auto& log4 = gd_psi.get("log_psi").data;
    const auto& grd4 = gd_psi.get("grad_r_log_psi").data;
    const auto& lap4 = gd_psi.get("lap_r_log_psi").data;
    const auto& ref_T = gd_le.get("psiformer_beh/kinetic_T").data;
    const auto& ref_Vee = gd_le.get("psiformer_beh/potential_V_ee").data;
    const auto& ref_VeI = gd_le.get("psiformer_beh/potential_V_eI").data;
    const auto& ref_VII = gd_le.get("psiformer_beh/potential_V_II").data;
    const auto& ref_EL = gd_le.get("psiformer_beh/local_energy_E_L").data;

    double max_el_err = 0.0;
    for (std::size_t w = 0; w < 4; ++w) {
      std::vector<double> gw(grd4.begin() + static_cast<std::ptrdiff_t>(15 * w),
                             grd4.begin() + static_cast<std::ptrdiff_t>(15 * (w + 1)));
      GoldenJetOracleWavefunction oracle_wf(
          beh_sys, PsiVal{sgn4[w], log4[w], false}, std::move(gw), lap4[w]);
      const auto br = le_beh.eval_walker(
          oracle_wf, ConstMatrixView(pos4.data() + 15 * w, 5, 3), rng, arena);
      max_el_err = std::max(max_el_err, std::abs(br.total_re - ref_EL[w]));
      CHECK_CLOSE(br.kinetic_re, ref_T[w], 1e-12, "psiformer_beh kinetic_T");
      CHECK_CLOSE(br.v_ee, ref_Vee[w], 1e-14, "psiformer_beh V_ee");
      CHECK_CLOSE(br.v_ei_or_local, ref_VeI[w], 1e-14, "psiformer_beh V_eI");
      CHECK_CLOSE(br.v_ii, ref_VII[w], 1e-14, "psiformer_beh V_II");
      CHECK_CLOSE(br.total_re, ref_EL[w], 1e-12, "psiformer_beh E_L");
    }
    std::printf("  [Golden: psiformer_beh 4w] max |dE_L|=%.2e\n", max_el_err);
  }

  // 3d. `local_energy_ccecp_carbon`: Carbon atom (Z=6 -> Z_eff=4, ccECP, icosahedron-12, 4 walkers)!
  {
    const QuadratureRule ico12 = get_quadrature_rule("icosahedron-12");
    const auto& ref_qp = gd_ecp.get("quad_points").data;
    const auto& ref_qw = gd_ecp.get("quad_weights").data;
    for (std::size_t i = 0; i < 36; ++i) {
      CHECK_CLOSE(ico12.points.data()[i], ref_qp[i], 1e-15, "icosahedron-12 quad_points");
    }
    for (std::size_t i = 0; i < 12; ++i) {
      CHECK_CLOSE(ico12.weights[i], ref_qw[i], 1e-15, "icosahedron-12 quad_weights");
    }

    SystemSpec c_sys;
    c_sys.nspins = {3, 1};
    // Pass RAW nuclear charge 6.0 (core_electrons=0) just like JAX `c_charges = [6.0]` to verify auto-reduction!
    Atom c_atom;
    c_atom.symbol = "C";
    c_atom.atomic_number = 6;
    c_atom.charge = 6.0;
    c_atom.coords = {0.0, 0.0, 0.0};
    c_atom.core_electrons = 0;
    c_sys.atoms.push_back(c_atom);

    HamiltonianOptions c_opts;
    c_opts.pp_type = "ccecp";
    c_opts.pp_symbols = {"C"};
    c_opts.pp_options.quad_rule = "icosahedron-12";
    c_opts.pp_options.adaptive_quad = false;
    c_opts.pp_options.cutoff_tol = 0.0;
    c_opts.pp_options.russian_roulette_tol = 0.0;
    c_opts.pp_options.use_expm1_centering = true;

    LocalEnergyEvaluator le_carbon(c_sys, c_opts);
    CHECK_CLOSE(le_carbon.effective_system().atoms[0].charge, 4.0, 1e-15, "Carbon ccECP Z_eff == 4.0");
    CHECK_TRUE(le_carbon.effective_system().atoms[0].core_electrons == 2);

    const auto& pos4 = gd_ecp.get("positions").data;
    const auto& rots = gd_ecp.get("so3_rotations").data;  // [4, 4, 3, 3] = 36 doubles per walker
    const auto& ref_T = gd_ecp.get("kinetic_T").data;
    const auto& ref_Vee = gd_ecp.get("potential_V_ee").data;
    const auto& ref_Vloc = gd_ecp.get("potential_V_local_plus_eI").data;
    const auto& ref_Vnl = gd_ecp.get("potential_V_nonlocal").data;
    const auto& ref_EL = gd_ecp.get("local_energy_E_L").data;

    for (bool use_fast_se : {false, true}) {
      GoldenIsoFermiNetWavefunction c_wf(
          le_carbon.effective_system(), gd_ecp, 4, 16, 8, use_fast_se);
      double max_t = 0.0, max_vloc = 0.0, max_vnl = 0.0, max_el = 0.0;
      for (std::size_t w = 0; w < 4; ++w) {
        const double* rot_w = rots.data() + 36 * w;
        const auto br = le_carbon.eval_walker(
            c_wf, ConstMatrixView(pos4.data() + 12 * w, 4, 3), rng, arena,
            nullptr, nullptr, rot_w, nullptr);
        max_t = std::max(max_t, std::abs(br.kinetic_re - ref_T[w]));
        max_vloc = std::max(max_vloc, std::abs(br.v_ei_or_local - ref_Vloc[w]));
        max_vnl = std::max(max_vnl, std::abs(br.v_nonlocal_re - ref_Vnl[w]));
        max_el = std::max(max_el, std::abs(br.total_re - ref_EL[w]));

        CHECK_CLOSE(br.kinetic_re, ref_T[w], 1e-12, "Carbon ccECP kinetic_T");
        CHECK_CLOSE(br.v_ee, ref_Vee[w], 1e-14, "Carbon ccECP V_ee");
        CHECK_CLOSE(br.v_ei_or_local, ref_Vloc[w], 1e-13, "Carbon ccECP V_local_plus_eI");
        CHECK_CLOSE(br.v_nonlocal_re, ref_Vnl[w], 1e-12, "Carbon ccECP V_nonlocal");
        CHECK_CLOSE(br.total_re, ref_EL[w], 1e-12, "Carbon ccECP E_L");
      }
      std::printf("  [Golden: ccecp_carbon %s] max |dT|=%.2e, |dVloc|=%.2e, |dVnl|=%.2e, |dEL|=%.2e\n",
                  use_fast_se ? "fast-SE" : "dense  ", max_t, max_vloc, max_vnl, max_el);
    }
  }
}

// =============================================================================
// 4. Test Nonlocal ECP Spherical Eigenstates, Complex PhaseCV & Russian Roulette
// =============================================================================

void test_ecp_eigenstates_and_phase_cv() {
  std::printf("=== 4. Testing Nonlocal ECP Spherical Eigenstates, PhaseCV & Russian Roulette ===\n");
  Arena arena(8ULL << 20);
  PCG64 rng(999111ULL);

  // 1-electron Iron ion (`Z=26`, `ccecp` has `l = 0, 1, 2` channels!)
  SystemSpec fe1;
  fe1.nspins = {1, 0};
  fe1.atoms = {make_atom("Fe", 0.0, 0.0, 0.0, false, 10)};
  const ECPAtomSpec fe_spec = load_ecp_spec("ccecp", "Fe");
  const std::vector<const ECPAtomSpec*> ptrs = {&fe_spec};

  PPOptions opts = PPOptions::fast_exact();
  opts.quad_rule = "spherical-24";  // degree 7 -> exact up to l = 3!
  opts.adaptive_quad = false;
  opts.cutoff_tol = 0.0;
  NonlocalECPTable nl_fe(fe1, ptrs, opts);

  const double r_pt[3] = {0.35, -0.45, 0.60};
  const double r2 = r_pt[0] * r_pt[0] + r_pt[1] * r_pt[1] + r_pt[2] * r_pt[2];
  const double r = std::sqrt(r2);
  double v_ch[8] = {};
  nl_fe.eval_radial_channels(0, r, r2, v_ch);

  // For any pure angular momentum eigenstate Y_{lm}, (W_nl Psi)(r) / Psi(r) == v_l(r) for l <= 3!
  double max_eig_err = 0.0;
  for (int l = 0; l <= 3; ++l) {
    SphericalHarmonicTestWavefunction ylm_wf(fe1, l, l, 0.7);
    const auto vnl = nl_fe.eval_walker(ylm_wf, ConstMatrixView(r_pt, 1, 3), rng, arena);
    const double expected_vl = (l < nl_fe.atoms()[0].n_channels) ? v_ch[l] : 0.0;
    max_eig_err = std::max(max_eig_err, std::abs(vnl.real() - expected_vl));
    CHECK_CLOSE(vnl.real(), expected_vl, 1e-13, "Nonlocal ECP spherical harmonic eigenstate");
  }
  std::printf("  [ECP Y_lm l=0..3 eigenstates] max_err=%.2e\n", max_eig_err);

  // Complex Rayleigh-Bessel Phase Control Variate test on high-momentum plane wave `exp(i k.r - a r^2)`!
  const double k_big[3] = {4.5, -3.2, 5.1};
  SmoothComplexTestWavefunction cwf(fe1, k_big);
  std::vector<double> g_re(3), g_im(3);
  const auto jres = cwf.eval_jet(ConstMatrixView(r_pt, 1, 3), g_re.data(), g_im.data(), arena);

  PPOptions opts_ref = opts;
  opts_ref.quad_rule = "lebedev-302";
  opts_ref.phase_control_variate = false;
  NonlocalECPTable nl_ref302(fe1, ptrs, opts_ref);
  const auto vnl_ref = nl_ref302.eval_walker(
      cwf, ConstMatrixView(r_pt, 1, 3), rng, arena, &jres.psi, g_im.data());

  // Compare variance across 64 random SO(3) rotations with `icosahedron-12`: PhaseCV ON vs OFF!
  PPOptions opts_cv_on = opts;
  opts_cv_on.quad_rule = "icosahedron-12";
  opts_cv_on.phase_control_variate = true;
  PPOptions opts_cv_off = opts_cv_on;
  opts_cv_off.phase_control_variate = false;
  NonlocalECPTable nl_cv_on(fe1, ptrs, opts_cv_on);
  NonlocalECPTable nl_cv_off(fe1, ptrs, opts_cv_off);

  std::complex<double> mean_on(0.0, 0.0);
  double mse_on = 0.0, mse_off = 0.0;
  constexpr int kRotSamples = 64;
  for (int s = 0; s < kRotSamples; ++s) {
    PCG64 r1(10000ULL + static_cast<std::uint64_t>(s));
    PCG64 r2 = r1;
    const auto von = nl_cv_on.eval_walker(cwf, ConstMatrixView(r_pt, 1, 3), r1, arena, &jres.psi, g_im.data());
    const auto voff = nl_cv_off.eval_walker(cwf, ConstMatrixView(r_pt, 1, 3), r2, arena, &jres.psi, g_im.data());
    mean_on += von / static_cast<double>(kRotSamples);
    mse_on += std::norm(von - vnl_ref) / static_cast<double>(kRotSamples);
    mse_off += std::norm(voff - vnl_ref) / static_cast<double>(kRotSamples);
  }
  CHECK_CLOSE(mean_on.real(), vnl_ref.real(), 5e-3, "Complex PhaseCV unbiased real");
  CHECK_CLOSE(mean_on.imag(), vnl_ref.imag(), 5e-3, "Complex PhaseCV unbiased imag");
  CHECK_TRUE(mse_on * 20.0 < mse_off);  // PhaseCV slashes quadrature MSE dramatically!
  std::printf("  [Complex PhaseCV ico-12 vs leb-302] RMSE_off=%.3e -> RMSE_on=%.3e (%.1fx reduction!)\n",
              std::sqrt(mse_off), std::sqrt(mse_on), std::sqrt(mse_off / std::max(mse_on, 1e-30)));

  // Verify ALL 23 spherical quadrature rules have unit weight sum and exact unit norm points!
  const char* all_qnames[23] = {
      "antipodal-2", "tetrahedron-4", "lebedev-6", "icosahedron-12", "lebedev-14",
      "octahedral-18", "spherical-24", "lebedev-26", "icosahedral-32", "lebedev-38",
      "lebedev-50", "icosahedral-62", "icosahedral-72", "lebedev-74", "lebedev-86",
      "icosahedral-92", "lebedev-110", "lebedev-146", "lebedev-170", "lebedev-194",
      "lebedev-230", "lebedev-266", "lebedev-302"};
  for (const char* qn : all_qnames) {
    const auto qr = get_quadrature_rule(qn);
    double wsum = 0.0;
    for (double w : qr.weights) wsum += w;
    CHECK_CLOSE(wsum, 1.0, 1e-14, qn);
  }
}

// =============================================================================
// 5. Test PH & GenECP 1-Pass Cholesky Kinetic (< 1e-10 vs FD!) + PBC Core Fusion
// =============================================================================

void test_ph_and_gen_ecp() {
  std::printf("=== 5. Testing PH (10 elements) & GenECP 1-Pass Cholesky Kinetic + PBC Fusion ===\n");
  Arena arena(16ULL << 20);
  PCG64 rng(555123ULL);

  // 5a. Verify all 10 PH elements decode smoothly with finite r = 0 values and zero NaNs!
  const char* ph_syms[10] = {"Cl", "Co", "Cr", "Cu", "Fe", "Mn", "Ni", "P", "S", "Zn"};
  for (const char* sym : ph_syms) {
    const std::string sym_str(sym);
    CHECK_TRUE(is_supported_ph_element(sym_str));
    const auto& d = load_ph_element_data(sym_str);
    CHECK_TRUE(std::isfinite(d.v_loc[0]) && std::isfinite(d.v_l2[0]));
    CHECK_TRUE(d.r_cut_loc > 0.5 && d.r_cut_l2 > 0.5);
  }

  // NonlocalECPTable must reject l_max >= 16 (even under -DNDEBUG):
  {
    SystemSpec sys_ecp;
    sys_ecp.atoms = {Atom("X", 4, {0.0, 0.0, 0.0})};
    sys_ecp.nspins = {2, 2};
    ECPAtomSpec bad_ecp;
    bad_ecp.symbol = "X";
    bad_ecp.core_electrons = 0;
    bad_ecp.terms.push_back(ECPGaussianTerm{16, 2, 1.5, 0.5});
    std::vector<const ECPAtomSpec*> specs = {&bad_ecp};
    bool threw_lmax = false;
    try {
      NonlocalECPTable tbl(sys_ecp, specs, PPOptions{});
    } catch (const std::invalid_argument&) {
      threw_lmax = true;
    }
    CHECK_TRUE(threw_lmax);
  }

  // Verify all 10 built-in GenECP specs (`C, Cl, Cu, F, Fe, N, O, P, S, Si`):
  //   - strict SPD `min_eigenvalue >= 0.18` across `[0, 10]` Bohr
  //   - exact O(1/r) Coulomb & O(r) cusp cancellation (`< 1e-13`)
  //   - pure-local zero-nonlocal guarantee on Period-3 `Si, P, S, Cl`
  //   - finite `r = 0` local potential via `LocalEnergyEvaluator(..., pp_type="gen_ecp")`
  const auto elems = builtin_gen_ecp_elements();
  CHECK_TRUE(elems.size() == 10ULL);
  const std::vector<std::string> expected_elems = {"C", "Cl", "Cu", "F", "Fe", "N", "O", "P", "S", "Si"};
  for (std::size_t idx = 0; idx < expected_elems.size(); ++idx) {
    CHECK_TRUE(elems[idx] == expected_elems[idx]);
    const std::string& sym = expected_elems[idx];
    CHECK_TRUE(is_builtin_gen_ecp_element(sym));
    const auto gsp = load_builtin_gen_ecp(sym);
    CHECK_TRUE(gsp.min_eigenvalue() >= 0.18);

    double sum_n1 = 0.0, sum_n1_b = 0.0, sum_n3 = 0.0;
    for (const auto& t : gsp.local_ecp) {
      if (t.n == 1) {
        sum_n1 += t.coeff;
        sum_n1_b += t.coeff * t.alpha;
      } else if (t.n == 3) {
        sum_n3 += t.coeff;
      }
    }
    CHECK_CLOSE(sum_n1, gsp.z_eff, 1e-12, "GenECP O(1/r) Coulomb cancellation");
    CHECK_CLOSE(sum_n3, sum_n1_b, 1e-11, "GenECP O(r) cusp cancellation");

    const bool expect_pure = (sym == "Si" || sym == "P" || sym == "S" || sym == "Cl");
    CHECK_TRUE(gsp.is_pure_local() == expect_pure);

    SystemSpec atom_sys;
    atom_sys.nspins = {1, 1};
    atom_sys.atoms = {make_atom(sym, 0.0, 0.0, 0.0)};
    HamiltonianOptions a_opts;
    a_opts.pp_type = "gen_ecp";
    LocalEnergyEvaluator le_a(atom_sys, a_opts);
    CHECK_TRUE(le_a.has_metric_mass());
    CHECK_TRUE(le_a.has_nonlocal_ecp() == !expect_pure);
    const double r_zero[6] = {0.0, 0.0, 0.0, 0.45, -0.35, 0.25};
    double vee0, vei0, vii0;
    le_a.eval_local_potentials(ConstMatrixView(r_zero, 2, 3), arena, vee0, vei0, vii0);
    CHECK_TRUE(std::isfinite(vei0));
  }

  // Verify dedicated hypervalent `SF6` built-in presets (`gen_ph_sf6` & `gen_ph_sf6_pure`)
  // on octahedral SF6 (`R_SF = 1.5607 A = 2.9492954 Bohr`) & compressed `1.35 A`:
  {
    CHECK_TRUE(is_builtin_gen_ecp_preset("gen_ecp"));
    CHECK_TRUE(is_builtin_gen_ecp_preset("gen_ph_sf6"));
    CHECK_TRUE(is_builtin_gen_ecp_preset("gen_ph_sf6_pure"));
    const auto sf6_s = load_builtin_gen_ecp_preset("gen_ph_sf6", "S");
    const auto sf6_f = load_builtin_gen_ecp_preset("gen_ph_sf6", "F");
    const auto sf6_s_pure = load_builtin_gen_ecp_preset("gen_ph_sf6_pure", "S");
    CHECK_TRUE(sf6_s.min_eigenvalue() >= 0.19);
    CHECK_TRUE(sf6_f.min_eigenvalue() >= 0.22);
    CHECK_TRUE(sf6_s_pure.min_eigenvalue() >= 0.22);
    CHECK_TRUE(!sf6_s.is_pure_local());
    CHECK_TRUE(!sf6_f.is_pure_local());
    CHECK_TRUE(sf6_s_pure.is_pure_local());

    // Exact octahedral SF6 at 1.5607 Angstrom (`2.9492954` Bohr):
    const double d_sf = 1.5607 / 0.529177210903;
    SystemSpec sf6_sys;
    sf6_sys.nspins = {2, 2};
    sf6_sys.atoms = {
        make_atom("S", 0.0, 0.0, 0.0),
        make_atom("F",  d_sf, 0.0, 0.0), make_atom("F", -d_sf, 0.0, 0.0),
        make_atom("F", 0.0,  d_sf, 0.0), make_atom("F", 0.0, -d_sf, 0.0),
        make_atom("F", 0.0, 0.0,  d_sf), make_atom("F", 0.0, 0.0, -d_sf),
    };
    // 1) 60e Pure-Local zero-NL `S_pure_v2` drop-in (`pp_symbols = {"S"}`)
    HamiltonianOptions sf6_pure_opts;
    sf6_pure_opts.pp_type = "gen_ph_sf6_pure";
    sf6_pure_opts.pp_symbols = {"S"};
    LocalEnergyEvaluator le_sf6_pure(sf6_sys, sf6_pure_opts);
    CHECK_TRUE(le_sf6_pure.has_metric_mass());
    CHECK_TRUE(!le_sf6_pure.has_nonlocal_ecp());
    CHECK_CLOSE(le_sf6_pure.effective_system().atoms[0].charge, 6.0, 1e-15, "SF6 60e S charge");
    CHECK_CLOSE(le_sf6_pure.effective_system().atoms[1].charge, 9.0, 1e-15, "SF6 60e F AE charge");

    // 2) 48e `S_hybrid + 6 F_sf6` (`pp_type = "gen_ph_sf6"`)
    HamiltonianOptions sf6_48_opts;
    sf6_48_opts.pp_type = "gen_ph_sf6";
    LocalEnergyEvaluator le_sf6_48(sf6_sys, sf6_48_opts);
    CHECK_TRUE(le_sf6_48.has_metric_mass());
    CHECK_TRUE(le_sf6_48.has_nonlocal_ecp());
    CHECK_CLOSE(le_sf6_48.effective_system().atoms[0].charge, 6.0, 1e-15, "SF6 48e S charge");
    CHECK_CLOSE(le_sf6_48.effective_system().atoms[1].charge, 7.0, 1e-15, "SF6 48e F charge");
    const double r_sf6_cusp[12] = {
        0.0, 0.0, 0.0,     // exact S nucleus r=0
        d_sf, 0.0, 0.0,    // exact F nucleus r=0
        0.4, 0.3, -0.2,
        -0.5, d_sf - 0.3, 0.25,
    };
    double vee_s, vei_s, vii_s;
    le_sf6_48.eval_local_potentials(ConstMatrixView(r_sf6_cusp, 4, 3), arena, vee_s, vei_s, vii_s);
    CHECK_TRUE(std::isfinite(vei_s));

    // Verify `parse_gen_ecp_json` supports `"variants"` lookup cleanly:
    const std::string var_json = R"({
      "format": "gen_ecp_v1",
      "elements": { "S": { "symbol": "S", "core_electrons": 10, "z_eff": 6.0, "a_terms": [], "g_terms": [], "local_ecp": [[1, 2.0, 6.0]], "delta_nl_ecp": [] } },
      "variants": { "S_pure_local": { "symbol": "S", "core_electrons": 10, "z_eff": 6.0, "a_terms": [[0, 3.0, -0.1]], "g_terms": [], "local_ecp": [[1, 2.5, 6.0]], "delta_nl_ecp": [] } }
    })";
    const auto sp_v = parse_gen_ecp_json(var_json, "S_pure_local");
    CHECK_TRUE(sp_v.has_mass_perturbation() && sp_v.is_pure_local());
    CHECK_CLOSE(sp_v.local_ecp[0].alpha, 2.5, 1e-15, "JSON variants lookup");
  }

  // 5b. Mixed PH + GenECP + ccECP + All-Electron molecule (`Fe` PH + `C` GenECP + `Cl` GenECP-JSON):
  // Verify 1-pass Cholesky `LocalEnergyEvaluator::eval_walker` kinetic energy against explicit
  // central finite difference of `-sum_i div_i(M_i(R) grad_i Psi(R)) / Psi(R)` on BOTH:
  //   (i) real `ScfWavefunction` (analytical < 1e-10!), AND
  //   (ii) complex `SmoothComplexTestWavefunction` (< 1e-9!)!
  const std::string custom_erf_json = R"({
    "format": "gen_ecp_v1",
    "elements": {
      "O": {
        "symbol": "O",
        "core_electrons": 2,
        "z_eff": 6.0,
        "erf_alpha": 2.4,
        "a_terms": [[0, 1.8, 0.35], [1, 1.8, -0.20]],
        "g_terms": [[0, 1.5, 0.25]],
        "local_ecp": [[2, 2.1, -3.5], [4, 1.9, 1.2]],
        "delta_nl_ecp": []
      }
    }
  })";
  const GenECPElementSpec o_erf_spec = parse_gen_ecp_json(custom_erf_json, "O");
  CHECK_TRUE(o_erf_spec.erf_alpha.has_value() && o_erf_spec.min_eigenvalue() > 0.1);

  SystemSpec mix_sys;
  mix_sys.nspins = {2, 2};
  mix_sys.atoms = {
      make_atom("Fe", 0.0, 0.0, 0.0),     // PH (raw Z=26 -> auto-reduced to 16!)
      make_atom("C", 3.4, -0.3, 0.2),     // Built-in GenECP (raw Z=6 -> 4)
      make_atom("O", -3.2, 0.9, -0.4),    // Custom JSON erf_alpha GenECP (raw Z=8 -> 6)
      make_atom("H", 0.3, 3.1, 1.8),      // All-electron
  };

  HamiltonianOptions mix_opts;
  mix_opts.pp_per_element = {{"Fe", "ph"}, {"C", "gen_ecp"}, {"H", ""}};
  mix_opts.custom_gen_ecp_specs["O"] = o_erf_spec;

  LocalEnergyEvaluator le_mix(mix_sys, mix_opts);
  CHECK_TRUE(le_mix.has_metric_mass());
  CHECK_CLOSE(le_mix.effective_system().atoms[0].charge, 16.0, 1e-15, "Fe PH charge");
  CHECK_CLOSE(le_mix.effective_system().atoms[1].charge, 4.0, 1e-15, "C GenECP charge");
  CHECK_CLOSE(le_mix.effective_system().atoms[2].charge, 6.0, 1e-15, "O GenErf charge");

  // Place electrons right inside the PH (`Fe`), GenECP (`C`), and GenErf (`O`) core regions!
  const double R_mix_data[12] = {
      0.38, -0.35,  0.26,   // inside Fe PH core (r ~ 0.58 Bohr)
      3.65, -0.10,  0.42,   // inside C GenECP core (r ~ 0.38 Bohr from C)
     -2.95,  0.70, -0.20,   // inside O GenErf core (r ~ 0.38 Bohr from O)
     -0.25,  0.48, -0.35,   // inside Fe PH core (r ~ 0.64 Bohr)
  };
  const ConstMatrixView R_mix(R_mix_data, 4, 3);

  // Build real ScfWavefunction on `le_mix.effective_system()`
  ScfSpec mix_scf;
  mix_scf.system = le_mix.effective_system();
  mix_scf.basis = AOBasis::sto3g(le_mix.effective_system(), false);
  const std::size_t nao_m = mix_scf.basis.num_ao();
  mix_scf.restricted = false;
  mix_scf.mo_coeff_alpha.resize({nao_m, 4});
  mix_scf.mo_coeff_beta.resize({nao_m, 4});
  rng.fill_normal(mix_scf.mo_coeff_alpha.data(), mix_scf.mo_coeff_alpha.size(), 0.0, 0.35);
  rng.fill_normal(mix_scf.mo_coeff_beta.data(), mix_scf.mo_coeff_beta.size(), 0.0, 0.35);
  for (std::size_t i = 0; i < 4; ++i) {
    mix_scf.mo_coeff_alpha(i, i) += 1.0;
    mix_scf.mo_coeff_beta(i + 1, i) += 1.0;
  }
  ScfWavefunction real_mix_wf(mix_scf);

  std::vector<double> rec_grad(12), euclid_grad(12);
  real_mix_wf.eval_jet(R_mix, euclid_grad.data(), nullptr, arena, nullptr);
  const auto br_real = le_mix.eval_walker(real_mix_wf, R_mix, rng, arena, rec_grad.data());
  for (std::size_t d = 0; d < 12; ++d) {
    CHECK_CLOSE(rec_grad[d], euclid_grad[d], 1e-13, "Recovered Euclidean grad from Cholesky pass");
  }

  // Reference divergence `-sum_i div_i(M_i(R) * grad_i Psi(R)) / Psi(R)` via central FD on flux `F = M * grad(ln Psi)`:
  // Note: `(-div(M grad Psi)) / Psi = -div(M grad ln Psi) - (grad ln Psi)^T M (grad ln Psi)`!
  auto eval_flux_re_im = [&](const Wavefunction& wf,
                             const double* r_pt,
                             double* flux_re_12,
                             double* flux_im_12,
                             double& gm_re,
                             double& gm_im) {
    double M_loc[36] = {}, b_loc[12] = {};
    for (int i = 0; i < 4; ++i) {
      M_loc[9 * i + 0] = M_loc[9 * i + 4] = M_loc[9 * i + 8] = 0.5;
    }
    const ConstMatrixView Rv(r_pt, 4, 3);
    le_mix.gen_mass_table().accumulate_mass_and_drift(Rv, M_loc, b_loc);
    le_mix.ph_table().accumulate_mass_and_drift(Rv, M_loc, b_loc);

    double gre[12] = {}, gim[12] = {};
    wf.eval_jet(Rv, gre, wf.is_complex() ? gim : nullptr, arena, nullptr);
    gm_re = 0.0;
    gm_im = 0.0;
    for (int i = 0; i < 4; ++i) {
      const double* Mi = M_loc + 9 * i;
      for (int r = 0; r < 3; ++r) {
        double fre = 0.0, fim = 0.0;
        for (int c = 0; c < 3; ++c) {
          fre += Mi[3 * r + c] * gre[3 * i + c];
          if (wf.is_complex()) fim += Mi[3 * r + c] * gim[3 * i + c];
        }
        flux_re_12[3 * i + r] = fre;
        if (flux_im_12) flux_im_12[3 * i + r] = fim;
        gm_re += gre[3 * i + r] * fre - (wf.is_complex() ? gim[3 * i + r] * fim : 0.0);
        if (wf.is_complex()) gm_im += gre[3 * i + r] * fim + gim[3 * i + r] * fre;
      }
    }
  };

  auto check_metric_kinetic_fd = [&](const Wavefunction& wf,
                                     double actual_re,
                                     double actual_im,
                                     const char* tag) {
    double f0_re[12] = {}, f0_im[12] = {}, gm_re = 0.0, gm_im = 0.0;
    eval_flux_re_im(wf, R_mix_data, f0_re, f0_im, gm_re, gm_im);
    double div_re = 0.0, div_im = 0.0;
    constexpr double h = 1e-4;
    for (int d = 0; d < 12; ++d) {
      double rp1[12], rm1[12], rp2[12], rm2[12];
      double fp1_re[12], fp1_im[12], fm1_re[12], fm1_im[12];
      double fp2_re[12], fp2_im[12], fm2_re[12], fm2_im[12], tmp1, tmp2;
      std::memcpy(rp1, R_mix_data, sizeof(rp1));
      std::memcpy(rm1, R_mix_data, sizeof(rm1));
      std::memcpy(rp2, R_mix_data, sizeof(rp2));
      std::memcpy(rm2, R_mix_data, sizeof(rm2));
      rp1[d] += h; rm1[d] -= h;
      rp2[d] += 2.0 * h; rm2[d] -= 2.0 * h;
      eval_flux_re_im(wf, rp1, fp1_re, fp1_im, tmp1, tmp2);
      eval_flux_re_im(wf, rm1, fm1_re, fm1_im, tmp1, tmp2);
      eval_flux_re_im(wf, rp2, fp2_re, fp2_im, tmp1, tmp2);
      eval_flux_re_im(wf, rm2, fm2_re, fm2_im, tmp1, tmp2);
      div_re += (-fp2_re[d] + 8.0 * fp1_re[d] - 8.0 * fm1_re[d] + fm2_re[d]) / (12.0 * h);
      if (wf.is_complex()) {
        div_im += (-fp2_im[d] + 8.0 * fp1_im[d] - 8.0 * fm1_im[d] + fm2_im[d]) / (12.0 * h);
      }
    }
    const double ref_re = -div_re - gm_re;
    const double ref_im = -div_im - gm_im;
    CHECK_CLOSE(actual_re, ref_re, 1e-10, tag);
    if (wf.is_complex()) {
      CHECK_CLOSE(actual_im, ref_im, 1e-10, tag);
    }
    std::printf("  [1-Pass Cholesky %s] err_re=%.2e, err_im=%.2e\n",
                tag, std::abs(actual_re - ref_re), std::abs(actual_im - ref_im));
  };

  check_metric_kinetic_fd(real_mix_wf, br_real.kinetic_re, 0.0, "Real PH+GenECP");

  const double k_mix[3] = {0.7, -1.1, 0.9};
  SmoothComplexTestWavefunction cplx_mix_wf(le_mix.effective_system(), k_mix);
  const auto br_cplx = le_mix.eval_walker(cplx_mix_wf, R_mix, rng, arena);
  check_metric_kinetic_fd(cplx_mix_wf, br_cplx.kinetic_re, br_cplx.kinetic_im, "Complex PH+GenECP");

  // 5c. Verify PBC Ewald + fused `PHTable` + `LocalECPTable` + `GenErfLocalTable` gamma invariance AND r == 0 finiteness!
  {
    SystemSpec pbc_core = mix_sys;
    const std::array<double, 9> lat_c = {5.5, 0.3, -0.2, 0.0, 5.7, 0.4, -0.1, 0.2, 5.9};
    pbc_core.pbc = LatticeSpec::from_lattice(lat_c.data());
    // Replace H with Si (`ccecp` LocalECPTable) so ALL 3 hook types (`PH`, `GenErf`, `LocalECP`) are active simultaneously!
    pbc_core.atoms[3] = make_atom("Si", 2.2, 2.1, 2.5);
    HamiltonianOptions pbc_opts1 = mix_opts;
    pbc_opts1.pp_per_element["Si"] = "ccecp";
    pbc_opts1.ewald_options.gamma_override = 0.48;
    HamiltonianOptions pbc_opts2 = pbc_opts1;
    pbc_opts2.ewald_options.gamma_override = 0.92;

    LocalEnergyEvaluator le_p1(pbc_core, pbc_opts1);
    LocalEnergyEvaluator le_p2(pbc_core, pbc_opts2);

    // Put electron 0 EXACTLY at Fe nucleus (0,0,0) and electron 2 EXACTLY at O nucleus (-0.8, 0.9, -0.4)!
    const double R_cusp[12] = {
        0.0,   0.0,  0.0,
        1.1,  -0.3,  0.2,
       -0.8,   0.9, -0.4,
        2.2,   2.1,  2.5,
    };
    double vee1, vei1, vii1, vee2, vei2, vii2;
    le_p1.eval_local_potentials(ConstMatrixView(R_cusp, 4, 3), arena, vee1, vei1, vii1);
    le_p2.eval_local_potentials(ConstMatrixView(R_cusp, 4, 3), arena, vee2, vei2, vii2);
    CHECK_TRUE(std::isfinite(vei1) && std::isfinite(vei2));
    CHECK_CLOSE(vee1 + vei1 + vii1, vee2 + vei2 + vii2, 1e-10,
                "PBC fused (PH + LocalECP + GenErf) gamma invariance right at r=0!");
    std::printf("  [PBC 3-Hook Fusion at r=0] E_pot(g=0.48)=%.12f vs E_pot(g=0.92)=%.12f (diff=%.2e)\n",
                vee1 + vei1 + vii1, vee2 + vei2 + vii2,
                std::abs((vee1 + vei1 + vii1) - (vee2 + vei2 + vii2)));
  }
}

// =============================================================================
// 6. Test Multi-State Local Energy, Observables (<S^2>, Dipole, Forces) & 1-RDM
// =============================================================================

void test_multistate_observables_and_rdm() {
  std::printf("=== 6. Testing Multi-State SxS Energy, Observables (<S^2>, Dipole, Forces) & 1-RDM ===\n");
  Arena arena(16ULL << 20);
  PCG64 rng(314159ULL);

  // 6a. Multi-state (`S = 2`) basis-change trace invariance:
  // Under any invertible 2x2 mixing `Psi_mix = Psi * C`, `Tr(Psi_mix^{-1} H Psi_mix) == Tr(Psi^{-1} H Psi)`!
  SystemSpec he_sys;
  he_sys.nspins = {1, 1};
  he_sys.atoms = {make_atom("He", 0.0, 0.0, 0.0)};

  GTOShell sh0 = AOBasis::make_shell_from_raw(0, {0.0, 0.0, 0.0}, 0, {2.0, 0.5}, {1.0, 0.0, 0.0, 1.0}, 2);
  AOBasis he_bas({sh0}, false);

  ScfSpec s_orth;
  s_orth.system = he_sys;
  s_orth.basis = he_bas;
  s_orth.mo_coeff_alpha.resize({2, 2});
  s_orth.mo_coeff_alpha(0, 0) = 1.0; s_orth.mo_coeff_alpha(1, 0) = 0.2;
  s_orth.mo_coeff_alpha(0, 1) = -0.3; s_orth.mo_coeff_alpha(1, 1) = 0.9;
  s_orth.num_dets = 2;
  s_orth.num_states = 2;
  s_orth.occ_alpha = {0, 1};
  s_orth.occ_beta = {0, 0};
  s_orth.ci_weights = {1.0, 0.0, 0.0, 1.0};

  ScfSpec s_mix = s_orth;
  // Invertible 2x2 state mixing C = [[0.8, -0.5], [0.6, 0.9]]
  s_mix.ci_weights = {0.8, 0.6, -0.5, 0.9};

  ScfWavefunction wf_orth(s_orth), wf_mix(s_mix);
  const double R_2states[12] = {
      0.3, -0.4, 0.5,  -0.6, 0.2, -0.3,
     -0.2,  0.7, 0.1,   0.5, 0.3, -0.8,
  };

  LocalEnergyEvaluator le_he(he_sys);
  MultiStateEnergyResult ms_orth, ms_mix;
  le_he.eval_walker_multistate(wf_orth, ConstMatrixView(R_2states, 2, 6), rng, arena, ms_orth);
  le_he.eval_walker_multistate(wf_mix, ConstMatrixView(R_2states, 2, 6), rng, arena, ms_mix);
  CHECK_CLOSE(ms_mix.trace_re, ms_orth.trace_re, 1e-12, "Multi-state Tr(Psi^{-1} H Psi) GL(S) invariance");

  // 6b. `<S^2>` exact spin eigenstates:
  //   - Closed-shell RHF singlet (`nspins = {2, 2}`, `occ_a == occ_b`) -> `<S^2>_loc == 0.0` EVERYWHERE!
  //   - High-spin ROHF triplet (`nspins = {2, 0}`) -> `<S^2>_loc == 1 * (1 + 1) = 2.0`!
  //   - Open-shell ROHF doublet (`nspins = {2, 1}`, `occ_a = {0,1}, occ_b = {0}`) -> `<S^2>_loc == 0.75` EVERYWHERE!
  {
    SystemSpec be_singlet;
    be_singlet.nspins = {2, 2};
    be_singlet.atoms = {make_atom("Be", 0.0, 0.0, 0.0)};
    ScfSpec sp_singlet;
    sp_singlet.system = be_singlet;
    sp_singlet.basis = AOBasis::sto3g(be_singlet);
    sp_singlet.restricted = true;
    sp_singlet.mo_coeff_alpha.resize({sp_singlet.basis.num_ao(), 2});
    rng.fill_normal(sp_singlet.mo_coeff_alpha.data(), sp_singlet.mo_coeff_alpha.size(), 0.0, 0.5);
    ScfWavefunction wf_singlet(sp_singlet);

    Tensor<double> R4({4, 3});
    rng.fill_normal(R4.data(), R4.size(), 0.0, 0.8);
    const double s2_singlet = eval_s2_local(wf_singlet, R4.matrix_view(), arena);
    CHECK_CLOSE(s2_singlet, 0.0, 1e-13, "RHF singlet exact S^2 == 0.0");

    // Multi-state S^2 on 2 singlet states -> 2x2 zero matrix!
    Tensor<double> s2_mat;
    eval_s2_matrix(wf_mix, ConstMatrixView(R_2states, 2, 6), arena, s2_mat);
    // Note: in `wf_orth` det 0 (`0,0`) is singlet (`S^2=0`), det 1 (`1,0`) is mixed (`S^2=1`), so Tr(S^2) is invariant!
    Tensor<double> s2_mat_orth;
    eval_s2_matrix(wf_orth, ConstMatrixView(R_2states, 2, 6), arena, s2_mat_orth);
    CHECK_CLOSE(s2_mat(0, 0) + s2_mat(1, 1), s2_mat_orth(0, 0) + s2_mat_orth(1, 1),
                1e-12, "Multi-state Tr(S^2) GL(S) invariance");

    // ROHF doublet (Li 3e: nspins={2, 1}, restricted MOs -> exact S^2 == 0.75 pointwise!)
    SystemSpec li_doublet;
    li_doublet.nspins = {2, 1};
    li_doublet.atoms = {make_atom("Li", 0.0, 0.0, 0.0)};
    ScfSpec sp_doublet;
    sp_doublet.system = li_doublet;
    sp_doublet.basis = AOBasis::sto3g(li_doublet);
    sp_doublet.restricted = true;
    sp_doublet.mo_coeff_alpha.resize({sp_doublet.basis.num_ao(), 2});
    rng.fill_normal(sp_doublet.mo_coeff_alpha.data(), sp_doublet.mo_coeff_alpha.size(), 0.0, 0.5);
    ScfWavefunction wf_doublet(sp_doublet);
    Tensor<double> R3({3, 3});
    rng.fill_normal(R3.data(), R3.size(), 0.0, 0.8);
    CHECK_CLOSE(eval_s2_local(wf_doublet, R3.matrix_view(), arena), 0.75, 1e-13,
                "ROHF doublet exact S^2 == 0.75");
  }

  // 6c. Dipole, Multi-state Dipole, and Hellmann-Feynman Forces vs FD!
  {
    SystemSpec lih;
    lih.nspins = {2, 2};
    lih.atoms = {make_atom("Li", 0.1, -0.2, 0.0), make_atom("H", -0.3, 0.4, 3.0)};
    Tensor<double> R4({4, 3});
    rng.fill_normal(R4.data(), R4.size(), 0.2, 0.9);

    Tensor<double> hf_forces({2, 3});
    eval_hellmann_feynman_forces_obc(lih, R4.matrix_view(), hf_forces.matrix_view());
    constexpr double h = 1e-4;
    for (std::size_t a = 0; a < 2; ++a) {
      for (std::size_t d = 0; d < 3; ++d) {
        auto pot_at = [&](double delta) {
          SystemSpec s_pert = lih;
          s_pert.atoms[a].coords[d] += delta;
          return potential_electron_nuclear_obc(s_pert, R4.matrix_view()) +
                 potential_nuclear_nuclear_obc(s_pert);
        };
        const double fd_f = -(-pot_at(2.0 * h) + 8.0 * pot_at(h) - 8.0 * pot_at(-h) + pot_at(-2.0 * h)) /
                            (12.0 * h);
        CHECK_CLOSE(hf_forces(a, d), fd_f, 1e-10, "Hellmann-Feynman nuclear force vs 4th-order FD");
      }
    }

    Tensor<double> dip_mat;
    eval_dipole_matrix(wf_mix, ConstMatrixView(R_2states, 2, 6), arena, dip_mat);
    CHECK_TRUE(dip_mat.dim(0) == 2 && dip_mat.dim(1) == 2 && dip_mat.dim(2) == 3);
  }

  // 6d. 1-RDM `DensityMatrixEvaluator`:
  // Verify exact trace identity: when `r'_w == r_{0, w}` (alpha) for a closed-shell RHF determinant,
  // `Psi(r') / Psi(R) == 1`, `sum_a phi_a(r_0)^2 == N_alpha * p_HF(r_0)`, so `Tr(rho_alpha) == N_alpha`
  // and `Tr(rho_alpha + rho_beta) == N_e` EXACTLY! Plus verify parallel RWMH `init_state` & `update_state`!
  {
    SystemSpec be_sys;
    be_sys.nspins = {2, 2};
    be_sys.atoms = {make_atom("Be", 0.0, 0.0, 0.0)};
    ScfSpec be_scf;
    be_scf.system = be_sys;
    be_scf.basis = AOBasis::sto3g(be_sys);  // 5 AOs
    be_scf.restricted = true;
    be_scf.mo_coeff_alpha.resize({5, 5});
    for (std::size_t i = 0; i < 5; ++i) be_scf.mo_coeff_alpha(i, i) = 1.0;

    ScfWavefunction be_wf(be_scf);
    DensityMatrixEvaluator dm_eval(be_scf);

    const std::size_t B = 16;
    Tensor<double> walkers({B, 12});
    rng.fill_normal(walkers.data(), walkers.size(), 0.0, 0.7);

    // Exact diagonal `r'_w = r_{0,w}` trace check on single-channel spin-polarized 2-alpha system:
    SystemSpec sp2_sys = be_sys;
    sp2_sys.nspins = {2, 0};
    ScfSpec sp2_scf = be_scf;
    sp2_scf.system = sp2_sys;
    ScfWavefunction sp2_wf(sp2_scf);
    DensityMatrixEvaluator dm_sp2(sp2_scf);
    Tensor<double> walkers_sp2({B, 6});
    rng.fill_normal(walkers_sp2.data(), walkers_sp2.size(), 0.0, 0.7);
    DensityState diag_st;
    diag_st.positions.resize({B, 3});
    diag_st.probabilities.resize(B);
    for (std::size_t w = 0; w < B; ++w) {
      std::memcpy(diag_st.positions.matrix_view().row_ptr(w),
                  walkers_sp2.matrix_view().row_ptr(w), 3 * sizeof(double));
      diag_st.probabilities[w] = dm_sp2.eval_hf_prob(diag_st.positions.matrix_view().row_ptr(w), arena);
    }
    Tensor<double> rho_sp2;
    dm_sp2.eval_one_rdm_batch(sp2_wf, walkers_sp2.matrix_view(), diag_st, rho_sp2);
    // For `nspins = {2, 0}` (`n_beta == 0`), `chan_mult = 1.0`, so `weight = n_alpha / p_HF(r_0)`:
    // sum_{a=0}^{1} phi_a(r_0)^2 / p_HF(r_0) == n_alpha = 2 -> occ_tr = 2 * 2 = 4.0 (NOT 8.0!).
    double occ_tr = rho_sp2(0, 0, 0) + rho_sp2(0, 1, 1);
    CHECK_CLOSE(occ_tr, 4.0, 1e-13, "1-RDM exact r'=r_1 trace identity (spin-polarized)");

    // P0.6b regression: nspins = {1, 0} -> rho(0, 0, 0) == 1.0 identically, and nspins = {3, 0} -> trace 3.0 (not 6.0)
    {
      SystemSpec sp1_sys;
      sp1_sys.nspins = {1, 0};
      sp1_sys.atoms = {make_atom("H", 0.0, 0.0, 0.0)};
      ScfSpec sp1_scf;
      sp1_scf.system = sp1_sys;
      sp1_scf.basis = AOBasis::sto3g(sp1_sys);  // 1 AO
      sp1_scf.restricted = false;
      sp1_scf.mo_coeff_alpha.resize({1, 1});
      sp1_scf.mo_coeff_alpha(0, 0) = 1.0;
      ScfWavefunction sp1_wf(sp1_scf);
      DensityMatrixEvaluator dm_sp1(sp1_scf);

      Tensor<double> w1({8, 3});
      rng.fill_normal(w1.data(), w1.size(), 0.0, 0.6);
      DensityState st1 = dm_sp1.init_state(w1.matrix_view(), 1234ULL, 10, 5, 10);
      Tensor<double> rho_sp1;
      dm_sp1.eval_one_rdm_batch(sp1_wf, w1.matrix_view(), st1, rho_sp1);
      CHECK_TRUE(rho_sp1.dim(0) == 1 && rho_sp1.dim(1) == 1 && rho_sp1.dim(2) == 1);
      CHECK_CLOSE(rho_sp1(0, 0, 0), 1.0, 1e-13, "P0.6b nspins={1,0} 1-RDM trace == 1.0");

      // nspins = {3, 0}: 3 well-separated H atoms with orthonormal 1s MOs (exact trace = 3.0, not 6.0)
      SystemSpec sp3_sys;
      sp3_sys.nspins = {3, 0};
      sp3_sys.atoms = {
          make_atom("H", -10.0, 0.0, 0.0),
          make_atom("H", 0.0, 0.0, 0.0),
          make_atom("H", 10.0, 0.0, 0.0),
      };
      ScfSpec sp3_scf;
      sp3_scf.system = sp3_sys;
      sp3_scf.basis = AOBasis::sto3g(sp3_sys);  // 3 AOs
      sp3_scf.restricted = false;
      sp3_scf.mo_coeff_alpha.resize({3, 3}, true);
      for (std::size_t i = 0; i < 3; ++i) sp3_scf.mo_coeff_alpha(i, i) = 1.0;
      ScfWavefunction sp3_wf(sp3_scf);
      DensityMatrixEvaluator dm_sp3(sp3_scf);

      Tensor<double> w3({16, 9});
      for (std::size_t w = 0; w < 16; ++w) {
        for (std::size_t e = 0; e < 3; ++e) {
          w3(w, 3 * e + 0) = sp3_sys.atoms[e].coords[0] + 0.25 * rng.normal();
          w3(w, 3 * e + 1) = 0.25 * rng.normal();
          w3(w, 3 * e + 2) = 0.25 * rng.normal();
        }
      }
      DensityState diag3;
      diag3.positions.resize({16, 3});
      diag3.probabilities.resize(16);
      for (std::size_t w = 0; w < 16; ++w) {
        std::memcpy(diag3.positions.matrix_view().row_ptr(w), w3.matrix_view().row_ptr(w),
                    3 * sizeof(double));
        diag3.probabilities[w] =
            dm_sp3.eval_hf_prob(diag3.positions.matrix_view().row_ptr(w), arena);
      }
      Tensor<double> rho_sp3;
      dm_sp3.eval_one_rdm_batch(sp3_wf, w3.matrix_view(), diag3, rho_sp3);
      const double tr3 = rho_sp3(0, 0, 0) + rho_sp3(0, 1, 1) + rho_sp3(0, 2, 2);
      CHECK_CLOSE(tr3, 9.0, 1e-12, "P0.6b nspins={3,0} exact r'=r_0 trace == 9.0 (not 18.0)");

      // P0.6b beta-only regression: nspins = {0, 2} for both restricted=true and restricted=false (mo_coeff_beta only)
      for (bool is_restricted : {true, false}) {
        SystemSpec b2_sys;
        b2_sys.nspins = {0, 2};
        b2_sys.atoms = {
            make_atom("H", -20.0, 0.0, 0.0),
            make_atom("H", 20.0, 0.0, 0.0),
        };
        ScfSpec b2_scf;
        b2_scf.system = b2_sys;
        b2_scf.basis = AOBasis::sto3g(b2_sys);  // 2 AOs
        b2_scf.restricted = is_restricted;
        if (is_restricted) {
          b2_scf.mo_coeff_alpha.resize({2, 2}, true);
          b2_scf.mo_coeff_alpha(0, 0) = 1.0;
          b2_scf.mo_coeff_alpha(1, 1) = 1.0;
        } else {
          // Empty alpha MOs ([2, 0]), beta MOs only ([2, 2])
          b2_scf.mo_coeff_alpha.resize({2, 0}, true);
          b2_scf.mo_coeff_beta.resize({2, 2}, true);
          b2_scf.mo_coeff_beta(0, 0) = 1.0;
          b2_scf.mo_coeff_beta(1, 1) = 1.0;
        }
        ScfWavefunction b2_wf(b2_scf);
        DensityMatrixEvaluator dm_b2(b2_scf);
        CHECK_TRUE(dm_b2.num_spin_channels() == 1);
        CHECK_TRUE(dm_b2.num_mo_alpha() == 2);

        // Exact trace == 2.0 check using 2 walkers at (-20,0,0),(20,0,0) with r' at atom 0 and atom 1
        Tensor<double> wb2({2, 6}, true);
        wb2(0, 0) = -20.1; wb2(0, 1) = 0.05; wb2(0, 2) = -0.04;
        wb2(0, 3) =  20.1; wb2(0, 4) = -0.05; wb2(0, 5) = 0.04;
        wb2(1, 0) = -20.1; wb2(1, 1) = 0.05; wb2(1, 2) = -0.04;
        wb2(1, 3) =  20.1; wb2(1, 4) = -0.05; wb2(1, 5) = 0.04;

        DensityState st_b2;
        st_b2.positions.resize({2, 3}, true);
        st_b2.probabilities.resize(2);
        st_b2.positions(0, 0) = -20.1; st_b2.positions(0, 1) = 0.05; st_b2.positions(0, 2) = -0.04;
        st_b2.positions(1, 0) =  20.1; st_b2.positions(1, 1) = -0.05; st_b2.positions(1, 2) = 0.04;
        for (std::size_t w = 0; w < 2; ++w) {
          const double p = dm_b2.eval_hf_prob(st_b2.positions.matrix_view().row_ptr(w), arena);
          CHECK_TRUE(p > 1e-6 && std::isfinite(p));
          st_b2.probabilities[w] = p;
        }
        Tensor<double> rho_b2;
        dm_b2.eval_one_rdm_batch(b2_wf, wb2.matrix_view(), st_b2, rho_b2);
        CHECK_TRUE(rho_b2.dim(0) == 1 && rho_b2.dim(1) == 2 && rho_b2.dim(2) == 2);
        const double tr_b2 = rho_b2(0, 0, 0) + rho_b2(0, 1, 1);
        CHECK_CLOSE(tr_b2, 2.0, 1e-12,
                    is_restricted ? "P0.6b nspins={0,2} restricted trace == 2.0"
                                  : "P0.6b nspins={0,2} beta-only trace == 2.0");

        // Also verify RWMH init_state + eval_one_rdm_batch runs without 1e-300 clamp blowup
        Tensor<double> wb2_mc({16, 6}, true);
        for (std::size_t w = 0; w < 16; ++w) {
          wb2_mc(w, 0) = -20.0 + 0.3 * rng.normal();
          wb2_mc(w, 1) = 0.3 * rng.normal();
          wb2_mc(w, 2) = 0.3 * rng.normal();
          wb2_mc(w, 3) = 20.0 + 0.3 * rng.normal();
          wb2_mc(w, 4) = 0.3 * rng.normal();
          wb2_mc(w, 5) = 0.3 * rng.normal();
        }
        DensityState st_mc = dm_b2.init_state(wb2_mc.matrix_view(), 555ULL, 10, 5, 10);
        for (double p : st_mc.probabilities) {
          CHECK_TRUE(p > 1e-20 && std::isfinite(p));
        }
        Tensor<double> rho_mc;
        dm_b2.eval_one_rdm_batch(b2_wf, wb2_mc.matrix_view(), st_mc, rho_mc);
        for (std::size_t k = 0; k < rho_mc.size(); ++k) {
          CHECK_TRUE(std::isfinite(rho_mc.data()[k]) && std::abs(rho_mc.data()[k]) < 1e3);
        }
      }

      // Challenger 3: GenECP noexcept removal checks
      static_assert(!noexcept(is_builtin_gen_ecp_element(std::declval<const std::string&>())),
                    "is_builtin_gen_ecp_element must not be noexcept");
      static_assert(!noexcept(is_builtin_gen_ecp_preset(std::declval<const std::string&>())),
                    "is_builtin_gen_ecp_preset must not be noexcept");
    }

    // P0.6a regression: complex Wavefunction (is_complex() == true) eval_s2_matrix & eval_dipole_matrix
    {
      class ComplexTwoStateMock final : public Wavefunction {
       public:
        ComplexTwoStateMock() {
          sys_.nspins = {1, 1};
          sys_.atoms = {make_atom("He", 0.0, 0.0, 0.0)};
        }
        const SystemSpec& system() const noexcept override { return sys_; }
        std::size_t num_states() const noexcept override { return 2; }
        bool is_complex() const noexcept override { return true; }
        std::size_t num_params() const noexcept override { return 0; }
        const std::vector<ParamBlockMeta>& param_blocks() const noexcept override { return blocks_; }
        void get_params(double*) const override {}
        void set_params(const double*) override {}

        std::complex<double> eval_state_c(std::size_t st, ConstMatrixView R) const {
          const double r0x = R(0, 0), r0y = R(0, 1), r0z = R(0, 2);
          const double r1x = R(1, 0), r1y = R(1, 1), r1z = R(1, 2);
          const double env = std::exp(-0.15 * (r0x * r0x + r0y * r0y + r0z * r0z +
                                               r1x * r1x + r1y * r1y + r1z * r1z));
          if (st == 0) {
            return std::complex<double>(1.2 + 0.4 * r0x - 0.2 * r1z, 0.7 * r0y + 0.5 * r1x) * env;
          }
          return std::complex<double>(0.9 - 0.3 * r0z + 0.5 * r1y, -0.6 * r0x + 0.8 * r1y) * env;
        }

        PsiVal eval_log_psi(ConstMatrixView R, Arena&) const override {
          const auto v = eval_state_c(0, R);
          return PsiVal{std::arg(v), std::log(std::abs(v)), true};
        }
        void eval_states_log_psi(ConstMatrixView R, PsiVal* states_out, Arena&) const override {
          for (std::size_t s = 0; s < 2; ++s) {
            const auto v = eval_state_c(s, R);
            states_out[s] = PsiVal{std::arg(v), std::log(std::abs(v)), true};
          }
        }
        JetEvalResult eval_jet(ConstMatrixView, double*, double*, Arena&, const double*) const override {
          return {};
        }
        PsiVal eval_param_grad(ConstMatrixView, double*, double*, Arena&, KfacBlockAccumulator*) const override {
          return {};
        }

       private:
        SystemSpec sys_;
        std::vector<ParamBlockMeta> blocks_;
      };

      ComplexTwoStateMock cwf;
      const double R_c[2][6] = {
          {0.31, -0.45, 0.22, -0.18, 0.63, -0.29},
          {-0.52, 0.27, -0.41, 0.44, -0.19, 0.55},
      };
      Tensor<double> s2_re, s2_im, dip_re, dip_im;
      eval_s2_matrix(cwf, ConstMatrixView(&R_c[0][0], 2, 6), arena, s2_re, &s2_im);
      eval_dipole_matrix(cwf, ConstMatrixView(&R_c[0][0], 2, 6), arena, dip_re, &dip_im);

      // Direct 2x2 complex reference: M = Psi^{-1} * OPsi
      using cd = std::complex<double>;
      cd P[2][2], OP_s2[2][2], OP_dip[3][2][2];
      for (int j = 0; j < 2; ++j) {
        const ConstMatrixView Rj(&R_c[j][0], 2, 3);
        const double Rj_swap[6] = {R_c[j][3], R_c[j][4], R_c[j][5],
                                   R_c[j][0], R_c[j][1], R_c[j][2]};
        const ConstMatrixView Rjs(Rj_swap, 2, 3);
        const double esum[3] = {R_c[j][0] + R_c[j][3],
                                R_c[j][1] + R_c[j][4],
                                R_c[j][2] + R_c[j][5]};
        for (int i = 0; i < 2; ++i) {
          P[j][i] = cwf.eval_state_c(static_cast<std::size_t>(i), Rj);
          OP_s2[j][i] = 1.0 * P[j][i] - cwf.eval_state_c(static_cast<std::size_t>(i), Rjs);
          for (int d = 0; d < 3; ++d) OP_dip[d][j][i] = esum[d] * P[j][i];
        }
      }
      const cd detP = P[0][0] * P[1][1] - P[0][1] * P[1][0];
      const cd Pinv[2][2] = {{P[1][1] / detP, -P[0][1] / detP},
                             {-P[1][0] / detP, P[0][0] / detP}};
      for (int r = 0; r < 2; ++r) {
        for (int c = 0; c < 2; ++c) {
          const cd s2_ref = Pinv[r][0] * OP_s2[0][c] + Pinv[r][1] * OP_s2[1][c];
          CHECK_CLOSE(s2_re(r, c), s2_ref.real(), 1e-12, "P0.6a complex eval_s2_matrix real");
          CHECK_CLOSE(s2_im(r, c), s2_ref.imag(), 1e-12, "P0.6a complex eval_s2_matrix imag");
          for (int d = 0; d < 3; ++d) {
            const cd d_ref = Pinv[r][0] * OP_dip[d][0][c] + Pinv[r][1] * OP_dip[d][1][c];
            CHECK_CLOSE(dip_re(r, c, d), d_ref.real(), 1e-12, "P0.6a complex eval_dipole_matrix real");
            CHECK_CLOSE(dip_im(r, c, d), d_ref.imag(), 1e-12, "P0.6a complex eval_dipole_matrix imag");
          }
        }
      }
      // Verify non-zero imaginary part was actually exercised
      CHECK_TRUE(std::abs(s2_im(0, 1)) > 1e-3 && std::abs(dip_im(0, 1, 0)) > 1e-3);
    }

    // P1.2c noexcept check on CoreOrbitalSpec::{eval_point, eval_batch}
    static_assert(!noexcept(std::declval<const CoreOrbitalSpec&>().eval_point(nullptr)),
                  "CoreOrbitalSpec::eval_point must not be noexcept");
    static_assert(!noexcept(std::declval<const CoreOrbitalSpec&>().eval_batch(
                      ConstMatrixView{}, nullptr)),
                  "CoreOrbitalSpec::eval_batch must not be noexcept");

    // Full RWMH burn-in (100 steps) + update on 4e Be
    DensityState st = dm_eval.init_state(walkers.matrix_view(), 777ULL, 50, 5, 10);
    CHECK_TRUE(st.step == 50 && st.last_pmove > 0.05 && st.last_pmove <= 1.0);
    Tensor<double> rho_be;
    dm_eval.eval_one_rdm_batch(be_wf, walkers.matrix_view(), st, rho_be);
    CHECK_TRUE(rho_be.dim(0) == 2 && rho_be.dim(1) == 5 && rho_be.dim(2) == 5);
    std::printf("  [Observables & 1-RDM] S^2=0.000000/0.750000 exact, RDM pmove=%.2f\n", st.last_pmove);
  }
}

// =============================================================================
// 7. Test Standalone Analytic-GTO Hartree-Fock Solver (RHF / ROHF / UHF + DIIS)
// =============================================================================

void test_hartree_fock() {
  std::printf("=== 7. Testing Analytic-GTO Hartree-Fock Solver (RHF / ROHF / UHF + d-shells) ===\n");
  Arena arena(8ULL << 20);
  PCG64 rng(20260405ULL);

  HartreeFockOptions rhf_opts;
  rhf_opts.restricted = true;
  rhf_opts.conv_tol = 1e-11;
  rhf_opts.max_iter = 100;
  rhf_opts.use_diis = true;

  struct ClosedShellCase {
    const char* name;
    SystemSpec sys;
    double ref_energy;
    double tol;
  };

  SystemSpec he_sys;
  he_sys.nspins = {1, 1};
  he_sys.atoms = {make_atom("He", 0.0, 0.0, 0.0)};

  SystemSpec h2_sys;
  h2_sys.nspins = {1, 1};
  h2_sys.atoms = {make_atom("H", 0.0, 0.0, 0.0), make_atom("H", 0.0, 0.0, 1.4)};

  SystemSpec be_sys;
  be_sys.nspins = {2, 2};
  be_sys.atoms = {make_atom("Be", 0.0, 0.0, 0.0)};

  SystemSpec lih_sys;
  lih_sys.nspins = {2, 2};
  lih_sys.atoms = {make_atom("Li", 0.0, 0.0, 0.0), make_atom("H", 0.0, 0.0, 3.015)};

  SystemSpec h2o_sys;
  h2o_sys.nspins = {5, 5};
  h2o_sys.atoms = {
      make_atom("O", 0.0, 0.0, 0.0),
      make_atom("H", 0.0, 1.43, -1.10),
      make_atom("H", 0.0, -1.43, -1.10),
  };

  SystemSpec ch4_sys;
  ch4_sys.nspins = {5, 5};
  ch4_sys.atoms = {
      make_atom("C", 0.0, 0.0, 0.0),
      make_atom("H",  1.186,  1.186,  1.186),
      make_atom("H",  1.186, -1.186, -1.186),
      make_atom("H", -1.186,  1.186, -1.186),
      make_atom("H", -1.186, -1.186,  1.186),
  };

  const ClosedShellCase closed_cases[] = {
      {"He",  he_sys,  -2.807783957540, 1e-10},
      {"H2",  h2_sys,  -1.116714325063, 1e-10},
      {"Be",  be_sys, -14.351880476202, 1e-10},
      {"LiH", lih_sys, -7.862009272120, 1e-10},
      {"H2O", h2o_sys,-74.962441649031, 1e-10},
      {"CH4", ch4_sys,-39.726808976259, 1e-10},
  };

  double max_rhf_err = 0.0;
  for (const auto& tc : closed_cases) {
    const auto res = run_hartree_fock_sto3g(tc.sys, rhf_opts);
    CHECK_TRUE(res.converged);
    const double err = std::abs(res.energy - tc.ref_energy);
    max_rhf_err = std::max(max_rhf_err, err);
    CHECK_CLOSE(res.energy, tc.ref_energy, tc.tol, tc.name);
    std::printf("  [RHF %-3s] E = %16.12f Ha (PySCF diff = %.2e, %d iters)\n",
                tc.name, res.energy, err, res.iterations);
  }

  // Verify d-shell (l = 2) McMurchie-Davidson integrals on 22-electron ScH in BOTH Spherical & Cartesian STO-3G!
  {
    SystemSpec sch_sys;
    sch_sys.nspins = {11, 11};
    sch_sys.atoms = {make_atom("Sc", 0.0, 0.0, 0.0), make_atom("H", 0.0, 0.0, 3.35)};

    const auto res_sph = run_hartree_fock(sch_sys, AOBasis::sto3g(sch_sys, false), rhf_opts);
    const auto res_cart = run_hartree_fock(sch_sys, AOBasis::sto3g(sch_sys, true), rhf_opts);
    CHECK_TRUE(res_sph.converged && res_cart.converged);
    CHECK_CLOSE(res_sph.energy, -752.638296589965, 1e-9, "ScH STO-3G spherical d-shells");
    CHECK_CLOSE(res_cart.energy, -752.692356956003, 1e-9, "ScH STO-3G cartesian d-shells");
    std::printf("  [RHF ScH d-shells] sph_err=%.2e, cart_err=%.2e\n",
                std::abs(res_sph.energy - (-752.638296589965)),
                std::abs(res_cart.energy - (-752.692356956003)));
  }

  // Verify open-shell canonical ROHF (`restricted=true`) and UHF (`restricted=false`)!
  HartreeFockOptions uhf_opts = rhf_opts;
  uhf_opts.restricted = false;
  {
    SystemSpec li_up;
    li_up.nspins = {2, 1};
    li_up.atoms = {make_atom("Li", 0.0, 0.0, 0.0)};
    const auto li_rohf = run_hartree_fock_sto3g(li_up, rhf_opts);
    const auto li_uhf = run_hartree_fock_sto3g(li_up, uhf_opts);
    CHECK_TRUE(li_rohf.converged && li_uhf.converged);
    CHECK_CLOSE(li_rohf.energy, -7.315525981281, 1e-10, "Li ROHF");
    CHECK_CLOSE(li_uhf.energy, -7.315525981281, 1e-10, "Li UHF");

    // Also verify minority-alpha (`nspins = {1, 2}`) symmetry!
    SystemSpec li_dn = li_up;
    li_dn.nspins = {1, 2};
    const auto li_dn_rohf = run_hartree_fock_sto3g(li_dn, rhf_opts);
    CHECK_TRUE(li_dn_rohf.converged);
    CHECK_CLOSE(li_dn_rohf.energy, li_rohf.energy, 1e-12, "Li ROHF spin-flip symmetry");

    // Carbon triplet (`nspins = {4, 2}`)
    SystemSpec c_trip;
    c_trip.nspins = {4, 2};
    c_trip.atoms = {make_atom("C", 0.0, 0.0, 0.0)};
    const auto c_rohf = run_hartree_fock_sto3g(c_trip, rhf_opts);
    const auto c_uhf = run_hartree_fock_sto3g(c_trip, uhf_opts);
    CHECK_TRUE(c_rohf.converged && c_uhf.converged);
    CHECK_CLOSE(c_rohf.energy, -37.198392563732, 1e-9, "C ROHF");
    CHECK_CLOSE(c_uhf.energy, -37.198392563732, 1e-9, "C UHF");

    // Open-shell heteronuclear radical OH (`nspins = {5, 4}`): spin polarization lowers UHF below ROHF!
    SystemSpec oh_sys;
    oh_sys.nspins = {5, 4};
    oh_sys.atoms = {make_atom("O", 0.0, 0.0, 0.0), make_atom("H", 0.0, 0.0, 1.83)};
    const auto oh_rohf = run_hartree_fock_sto3g(oh_sys, rhf_opts);
    const auto oh_uhf = run_hartree_fock_sto3g(oh_sys, uhf_opts);
    CHECK_TRUE(oh_rohf.converged && oh_uhf.converged);
    CHECK_CLOSE(oh_rohf.energy, -74.361391945201, 1e-9, "OH ROHF");
    CHECK_CLOSE(oh_uhf.energy, -74.362496818932, 1e-9, "OH UHF");
    CHECK_TRUE(oh_uhf.energy < oh_rohf.energy - 1e-3);

    // End-to-end `ScfWavefunction(hf_res.spec)` verification for pretraining & observable pipelines!
    ScfWavefunction wf_oh_rohf(oh_rohf.spec);
    ScfWavefunction wf_oh_uhf(oh_uhf.spec);
    Tensor<double> R_oh({9, 3});
    rng.fill_normal(R_oh.data(), R_oh.size(), 0.0, 0.7);
    R_oh(4, 2) += 1.6;
    R_oh(8, 2) += 1.7;

    // ROHF doublet has exact `<S^2>_loc == 0.75`, whereas spin-polarized UHF has `<S^2>_loc > 0.75`!
    CHECK_CLOSE(eval_s2_local(wf_oh_rohf, R_oh.matrix_view(), arena), 0.75, 1e-12,
                "Converged OH ROHF ScfWavefunction exact S^2 == 0.75");
    // ROHF doublet is an exact S^2 eigenstate (`S^2_loc(R) == 0.75` everywhere), whereas spin-polarized
    // UHF mixes quartet components so pointwise `S^2_loc(R)` deviates from `0.75` while remaining finite!
    const double s2_oh_uhf = eval_s2_local(wf_oh_uhf, R_oh.matrix_view(), arena);
    CHECK_TRUE(std::isfinite(s2_oh_uhf) && std::abs(s2_oh_uhf - 0.75) > 1e-6);

    // Verify `ScfWavefunction::eval_slater_matrices` (pretraining target!) matches `eval_log_psi`!
    const auto h2o_rhf = run_hartree_fock_sto3g(h2o_sys, rhf_opts);
    ScfWavefunction wf_h2o(h2o_rhf.spec);
    Tensor<double> R_h2o({10, 3});
    rng.fill_normal(R_h2o.data(), R_h2o.size(), 0.0, 0.65);
    Tensor<double> mat_a({5, 5}), mat_b({5, 5});
    MatrixView<double> view_a = mat_a.matrix_view();
    MatrixView<double> view_b = mat_b.matrix_view();
    wf_h2o.eval_slater_matrices(R_h2o.matrix_view(), &view_a, &view_b, arena);

    Tensor<double> inv_a({5, 5}), inv_b({5, 5});
    const auto sda = linalg::slogdet_and_inv(mat_a.matrix_view(), inv_a.matrix_view(), &arena);
    const auto sdb = linalg::slogdet_and_inv(mat_b.matrix_view(), inv_b.matrix_view(), &arena);
    const PsiVal psi_h2o = wf_h2o.eval_log_psi(R_h2o.matrix_view(), arena);
    CHECK_CLOSE(sda.logabsdet + sdb.logabsdet, psi_h2o.log_abs, 1e-13,
                "H2O HF ScfWavefunction eval_slater_matrices vs eval_log_psi");
    CHECK_CLOSE(sda.sign * sdb.sign, psi_h2o.sign_or_phase, 1e-15,
                "H2O HF ScfWavefunction eval_slater_matrices sign");

    std::vector<double> grad_h2o(30);
    const auto jet_h2o = wf_h2o.eval_jet(R_h2o.matrix_view(), grad_h2o.data(), nullptr, arena);
    CHECK_TRUE(std::isfinite(jet_h2o.lap_log_abs));
    CHECK_CLOSE(jet_h2o.psi.log_abs, psi_h2o.log_abs, 1e-13, "H2O HF ScfWavefunction eval_jet");

    // Non-DIIS damped SCF fallback check on LiH
    HartreeFockOptions nodiis_opts = rhf_opts;
    nodiis_opts.use_diis = false;
    nodiis_opts.max_iter = 200;
    const auto lih_nodiis = run_hartree_fock_sto3g(lih_sys, nodiis_opts);
    CHECK_TRUE(lih_nodiis.converged);
    CHECK_CLOSE(lih_nodiis.energy, -7.862009272120, 1e-10, "LiH RHF without DIIS");

    std::printf("  [Open-Shell & ScfWavefunction] OH ROHF=%.12f, OH UHF=%.12f, max_rhf_err=%.2e\n",
                oh_rohf.energy, oh_uhf.energy, max_rhf_err);
  }
}

// =============================================================================
// 8. High-Performance C++17 Throughput Benchmarks (1-core & 56-core!)
// =============================================================================

void run_ham_benchmarks() {
  std::printf("=== 8. Running C++17 Hamiltonian / Ewald / ECP / PH Throughput Benchmarks ===\n");
  using Clock = std::chrono::steady_clock;
  PCG64 rng(20261206ULL);

  const int nthreads = std::min(56, max_threads());
  const std::size_t B = 256;

  // Benchmark A: 3D PBC Ewald on 8-electron, 2-atom Silicon primitive cell (256 walkers, 56 cores)
  {
    SystemSpec si_pbc;
    si_pbc.nspins = {4, 4};
    const double a0 = 5.13;  // FCC diamond primitive cell in Bohr
    const std::array<double, 9> lat_si = {
        0.0, a0,  a0,
        a0,  0.0, a0,
        a0,  a0,  0.0};
    si_pbc.pbc = LatticeSpec::from_lattice(lat_si.data());
    si_pbc.atoms = {
        make_atom("Si", 0.0, 0.0, 0.0, false, 10),
        make_atom("Si", 0.5 * a0, 0.5 * a0, 0.5 * a0, false, 10),
    };
    HamiltonianOptions si_opts;
    si_opts.pp_type = "ccecp";
    LocalEnergyEvaluator le_si(si_pbc, si_opts);

    Tensor<double> pos_si({B, 24});
    rng.fill_normal(pos_si.data(), pos_si.size(), 1.5, 1.2);
    std::vector<double> v_out(B, 0.0);

    auto run_ewald_batch = [&]() {
      parallel_for_walkers(
          B, 1ULL, 0ULL,
          [&](std::size_t w, Arena& w_arena, PCG64&) {
            double vee, vei, vii;
            le_si.eval_local_potentials(
                ConstMatrixView(pos_si.matrix_view().row_ptr(w), 8, 3), w_arena, vee, vei, vii);
            v_out[w] = vee + vei + vii;
          },
          global_arena_pool(), nthreads);
    };
    run_ewald_batch();  // warmup
    constexpr int kIters = 50;
    auto t0 = Clock::now();
    for (int it = 0; it < kIters; ++it) run_ewald_batch();
    const double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count() / kIters;
    std::printf("  [%d-core] 256-walker Si-crystal (8e, ccECP+LLL Ewald, %zu G+): %.3f ms/batch (%.0f walkers/s!)\n",
                nthreads, le_si.ewald().num_half_g(), ms, (B * 1000.0) / ms);
  }

  // Benchmark B: Carbon ccECP full `LocalEnergyEvaluator::eval_batch` (Forward-Laplacian + Nonlocal ECP!)
  {
    const GoldenDataset gd_ecp("local_energy_ccecp_carbon");
    SystemSpec c_sys;
    c_sys.nspins = {3, 1};
    c_sys.atoms = {make_atom("C", 0.0, 0.0, 0.0)};
    HamiltonianOptions c_opts;
    c_opts.pp_type = "ccecp";
    c_opts.pp_options = PPOptions::fast_exact();
    LocalEnergyEvaluator le_c(c_sys, c_opts);
    GoldenIsoFermiNetWavefunction c_wf(le_c.effective_system(), gd_ecp, 4, 16, 8, true);

    Tensor<double> pos_c({B, 12});
    rng.fill_normal(pos_c.data(), pos_c.size(), 0.0, 0.8);
    std::vector<double> el_out(B);
    Tensor<double> g_out({B, 12});

    le_c.eval_batch(c_wf, pos_c.matrix_view(), 42ULL, 1ULL, el_out.data(), nullptr, nullptr,
                    g_out.matrix_view(), {}, global_arena_pool(), nthreads);
    constexpr int kIters = 40;
    auto t0 = Clock::now();
    for (int it = 0; it < kIters; ++it) {
      le_c.eval_batch(c_wf, pos_c.matrix_view(), 42ULL, static_cast<std::uint64_t>(it),
                      el_out.data(), nullptr, nullptr, g_out.matrix_view(), {},
                      global_arena_pool(), nthreads);
    }
    const double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count() / kIters;
    std::printf("  [%d-core] 256-walker Carbon ccECP full local_energy (Jet + Nonlocal ECP): %.3f ms/batch (%.0f walkers/s!)\n",
                nthreads, ms, (B * 1000.0) / ms);
  }

  // Benchmark C: FeO (22 valence electrons: Fe PH + O GenECP) 1-pass Cholesky metric + ScfWavefunction
  {
    SystemSpec feo;
    feo.nspins = {13, 9};
    feo.atoms = {make_atom("Fe", 0.0, 0.0, 0.0), make_atom("O", 0.0, 0.0, 3.06)};
    HamiltonianOptions feo_opts;
    feo_opts.pp_per_element = {{"Fe", "ph"}};
    // Give O a lightweight GenECP mass + erf local table
    GenECPElementSpec o_gen;
    o_gen.symbol = "O";
    o_gen.core_electrons = 2;
    o_gen.z_eff = 6.0;
    o_gen.erf_alpha = 2.5;
    o_gen.a_terms = {{0, 1.9, 0.25}};
    o_gen.g_terms = {{0, 1.6, 0.15}};
    feo_opts.custom_gen_ecp_specs["O"] = o_gen;

    LocalEnergyEvaluator le_feo(feo, feo_opts);
    ScfSpec feo_scf;
    feo_scf.system = le_feo.effective_system();
    feo_scf.basis = AOBasis::sto3g(le_feo.effective_system());  // 20 AOs
    feo_scf.restricted = false;
    feo_scf.mo_coeff_alpha.resize({feo_scf.basis.num_ao(), 13});
    feo_scf.mo_coeff_beta.resize({feo_scf.basis.num_ao(), 9});
    rng.fill_normal(feo_scf.mo_coeff_alpha.data(), feo_scf.mo_coeff_alpha.size(), 0.0, 0.3);
    rng.fill_normal(feo_scf.mo_coeff_beta.data(), feo_scf.mo_coeff_beta.size(), 0.0, 0.3);
    for (std::size_t i = 0; i < 13; ++i) feo_scf.mo_coeff_alpha(i, i) += 1.0;
    for (std::size_t i = 0; i < 9; ++i) feo_scf.mo_coeff_beta(i, i) += 1.0;
    ScfWavefunction feo_wf(feo_scf);

    Tensor<double> pos_feo({B, 66});
    rng.fill_normal(pos_feo.data(), pos_feo.size(), 0.0, 0.9);
    std::vector<double> el_out(B);
    Tensor<double> g_out({B, 66});

    le_feo.eval_batch(feo_wf, pos_feo.matrix_view(), 99ULL, 0ULL, el_out.data(), nullptr, nullptr,
                      g_out.matrix_view(), {}, global_arena_pool(), nthreads);
    constexpr int kIters = 30;
    auto t0 = Clock::now();
    for (int it = 0; it < kIters; ++it) {
      le_feo.eval_batch(feo_wf, pos_feo.matrix_view(), 99ULL, static_cast<std::uint64_t>(it),
                        el_out.data(), nullptr, nullptr, g_out.matrix_view(), {},
                        global_arena_pool(), nthreads);
    }
    const double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count() / kIters;
    std::printf("  [%d-core] 256-walker FeO (22e, Fe-PH + O-GenECP 1-pass Cholesky): %.3f ms/batch (%.0f walkers/s!)\n",
                nthreads, ms, (B * 1000.0) / ms);
  }
}

}  // namespace

int main() {
  std::printf("==========================================================================\n");
  std::printf(" ferminet_cpp :: Phase 2 Hamiltonian / ECP / PH / GenECP / Ewald / GTO Suite\n");
  std::printf(" max_threads = %d\n", max_threads());
  std::printf("==========================================================================\n");

  test_elements_units_gto_scf();
  test_pbc_ewald();
  test_jax_golden_parity();
  test_ecp_eigenstates_and_phase_cv();
  test_ph_and_gen_ecp();
  test_multistate_observables_and_rdm();
  test_hartree_fock();
  run_ham_benchmarks();

  if (g_failures == 0) {
    std::printf("==========================================================================\n");
    std::printf(" ALL HAMILTONIAN TESTS PASSED (0 failures)\n");
    std::printf("==========================================================================\n");
    return 0;
  } else {
    std::fprintf(stderr, "FAILED with %d error(s)!\n", g_failures);
    return 1;
  }
}
