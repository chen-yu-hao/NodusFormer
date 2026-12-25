#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "ferminet/core/arena.hpp"
#include "ferminet/core/linalg.hpp"
#include "ferminet/core/parallel.hpp"
#include "ferminet/core/rng.hpp"
#include "ferminet/core/tensor.hpp"
#include "ferminet/core/vjp.hpp"
#include "ferminet/opt/checkpoint.hpp"
#include "ferminet/opt/config.hpp"
#include "ferminet/opt/gram.hpp"
#include "ferminet/opt/optimizers.hpp"
#include "ferminet/opt/preconditioners.hpp"
#include "ferminet/opt/rnc.hpp"
#include "ferminet/opt/schedules.hpp"
#include "ferminet/opt/stats.hpp"
#include "ferminet/system.hpp"
#include "ferminet/wavefunction.hpp"

#ifndef FERMINET_GOLDEN_DIR
#define FERMINET_GOLDEN_DIR "../tests/golden/data"
#endif

namespace {

using namespace ferminet;
using namespace ferminet::opt;

#define REQUIRE_TRUE(cond, msg)                                              \
  do {                                                                       \
    if (!(cond)) {                                                           \
      std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, (msg)); \
      std::exit(1);                                                          \
    }                                                                        \
  } while (0)

#define REQUIRE_NEAR(val, ref, tol, msg)                                                                              \
  do {                                                                                                                \
    const double _v = (val);                                                                                          \
    const double _r = (ref);                                                                                          \
    const double _err = std::abs(_v - _r);                                                                            \
    if (!std::isfinite(_err) || _err > (tol)) {                                                                       \
      std::fprintf(stderr, "[FAIL] %s:%d: %s | got=%.16e ref=%.16e err=%.3e > %.3e\n", __FILE__, __LINE__, (msg), _v, \
                   _r, _err, static_cast<double>(tol));                                                               \
      std::exit(1);                                                                                                   \
    }                                                                                                                 \
  } while (0)

double max_abs_diff(const double* a, const double* b, std::size_t n) {
  double m = 0.0;
  for (std::size_t i = 0; i < n; ++i) {
    const double d = std::abs(a[i] - b[i]);
    if (!std::isfinite(d))
      return std::numeric_limits<double>::infinity();
    if (d > m)
      m = d;
  }
  return m;
}

// =============================================================================
// Golden Dataset Loader (`.idx` + `.bin` IEEE-754 float64)
// =============================================================================

struct GoldenSuite {
  std::map<std::string, core::Tensor<double>> tensors;

  static GoldenSuite load(const std::string& base_path_no_ext) {
    GoldenSuite gs;
    const std::string idx_path = base_path_no_ext + ".idx";
    const std::string bin_path = base_path_no_ext + ".bin";

    std::ifstream bfile(bin_path, std::ios::binary | std::ios::ate);
    REQUIRE_TRUE(bfile.good(), ("Cannot open golden bin: " + bin_path).c_str());
    const std::size_t total_bytes = static_cast<std::size_t>(bfile.tellg());
    bfile.seekg(0, std::ios::beg);
    std::vector<double> raw(total_bytes / sizeof(double), 0.0);
    bfile.read(reinterpret_cast<char*>(raw.data()), static_cast<std::streamsize>(total_bytes));

    std::ifstream ifile(idx_path);
    REQUIRE_TRUE(ifile.good(), ("Cannot open golden idx: " + idx_path).c_str());
    std::string line;
    while (std::getline(ifile, line)) {
      if (line.empty())
        continue;
      std::istringstream iss(line);
      std::string name;
      std::size_t off = 0, count = 0, ndim = 0;
      iss >> name >> off >> count >> ndim;
      std::vector<std::size_t> shape(ndim);
      for (std::size_t d = 0; d < ndim; ++d)
        iss >> shape[d];
      if (shape.empty())
        shape.push_back(count);
      core::Tensor<double> t(shape, false);
      REQUIRE_TRUE(t.size() == count && off + count <= raw.size(),
                   ("Invalid shape/offset in golden idx for " + name).c_str());
      std::memcpy(t.data(), raw.data() + off, count * sizeof(double));
      gs.tensors[name] = std::move(t);
    }
    return gs;
  }
};

// =============================================================================
// Smooth Differentiable Test Wavefunction Exercising ALL 5 KFAC Block Types!
// =============================================================================
// Architecture (for 2 atoms, 2 electrons, D = 6):
//   Block 0 (`RepeatedDenseKronecker`, `M_rep=2`, `in=3`, `out=4`, `has_bias=true`, `wd=true`):
//     `H1 = tanh(R * W1 + b1)` (`[2, 4]`)
//   Block 1 (`ScaleShiftDiagonal`, `size=8`):
//     `H2 = H1 * gamma + beta` (`[2, 4]`)
//   Block 2 (`DenseKronecker`, `M_rep=1`, `in=8`, `out=4`, `has_bias=true`, `wd=true`):
//     `h_flat = reshape(H2, [1, 8])`, `Y = tanh(h_flat * W2 + b2)` (`[1, 4]`)
//   Block 3 (`QmcBlockedDense`, `N_atom=2`, `in=3`, `out=3*2=6`, `size=36`, `fixed_scale=3`):
//     Full-envelope contraction `env_e = sum_{a,k,m,n} ae[e,a,k] * sigma[k,m,a,n]^2`
//   Block 4 (`Diagonal`, `size=2`, `wd=false`):
//     Jastrow-like scalar weights `c0 * sum(Y) + c1 * env_sum`
// Exact analytical `eval_log_psi` AND `eval_param_grad` (unit-seed VJP + `KfacBlockAccumulator`)!

class FiveBlockSyntheticWavefunction final : public Wavefunction {
 public:
  explicit FiveBlockSyntheticWavefunction(bool complex_mode = false, std::uint64_t seed = 12345)
      : complex_(complex_mode) {
    sys_.ndim = 3;
    sys_.nspins = {1, 1};
    sys_.atoms = {
        Atom("Li", 3, {0.0, 0.0, -1.5}),
        Atom("H", 1, {0.0, 0.0, +1.5}),
    };

    // Layout offsets in `theta`:
    //   0: W1 [3,4]=12, b1 [4]=4 -> offset 0, bias_offset 12, size 16
    //   1: scale_shift [8]       -> offset 16, size 8
    //   2: W2 [8,4]=32, b2 [4]=4 -> offset 24, bias_offset 56, size 36
    //   3: QmcBlockedDense sigma [3,3,2,2]=36 -> offset 60, size 36
    //   4: Diagonal jastrow [2] (+ [4] phase weights if complex) -> offset 96, size 2 (or 6)
    blocks_.push_back(ParamBlockMeta{
        "streams/0/single", 0, 16, 3, 4, 2, true, 12, true, ParamBlockType::RepeatedDenseKronecker, {3, 4}});
    blocks_.push_back(ParamBlockMeta{
        "layernorm/0/scale_shift", 16, 8, 0, 0, 1, false, 0, false, ParamBlockType::ScaleShiftDiagonal, {8}});
    blocks_.push_back(
        ParamBlockMeta{"head/dense", 24, 36, 8, 4, 1, true, 56, true, ParamBlockType::DenseKronecker, {8, 4}});
    blocks_.push_back(ParamBlockMeta{
        "envelope/0/sigma", 60, 36, 3, 6, 2, false, 0, false, ParamBlockType::QmcBlockedDense, {3, 3, 2, 2}});
    const std::size_t diag_sz = complex_ ? 6 : 2;
    blocks_.push_back(
        ParamBlockMeta{"jastrow/weights", 96, diag_sz, 0, 0, 1, false, 0, false, ParamBlockType::Diagonal, {diag_sz}});

    params_.resize(96 + diag_sz, 0.0);
    core::PCG64 rng(seed);
    rng.fill_normal(params_.data(), params_.size(), 0.0, 0.25);
    // Initialize `gamma` near 1.0 and `c0, c1` non-zero:
    for (int j = 0; j < 4; ++j)
      params_[16 + j] = 1.0 + 0.1 * rng.normal();
    params_[96] = 0.6;
    params_[97] = 0.2;
    if (complex_) {
      for (int j = 0; j < 4; ++j)
        params_[98 + j] = 0.3 * (j + 1);
    }
  }

  const SystemSpec& system() const noexcept override { return sys_; }
  bool is_complex() const noexcept override { return complex_; }
  std::size_t num_params() const noexcept override { return params_.size(); }
  const std::vector<ParamBlockMeta>& param_blocks() const noexcept override { return blocks_; }

  void get_params(double* out) const override { std::memcpy(out, params_.data(), params_.size() * sizeof(double)); }
  void set_params(const double* in) override { std::memcpy(params_.data(), in, params_.size() * sizeof(double)); }

  PsiVal eval_log_psi(core::ConstMatrixView R, core::Arena& arena) const override {
    return eval_param_grad(R, nullptr, nullptr, arena, nullptr);
  }

  JetEvalResult eval_jet(core::ConstMatrixView R, double*, double*, core::Arena& arena, const double*) const override {
    JetEvalResult res;
    res.psi = eval_log_psi(R, arena);
    return res;
  }

  PsiVal eval_param_grad(core::ConstMatrixView R,
                         double* dtheta_re,
                         double* dtheta_im,
                         core::Arena& /*arena*/,
                         KfacBlockAccumulator* kfac_acc) const override {
    // Unpack coordinates `X` (`[2, 3]`):
    double X[6];
    std::memcpy(X, R.data(), 6 * sizeof(double));
    core::ConstMatrixView X_mat(X, 2, 3);

    const double* W1 = params_.data() + 0;
    const double* b1 = params_.data() + 12;
    const double* gamma = params_.data() + 16;
    const double* beta = params_.data() + 20;
    const double* W2 = params_.data() + 24;
    const double* b2 = params_.data() + 56;
    const double* sigma = params_.data() + 60;  // [k=3, m=3, j=2, n=2]
    const double c0 = params_[96];
    const double c1 = params_[97];

    // Forward Block 0: `Z1 = X * W1 + b1`, `H1 = tanh(Z1)` (`[2, 4]`)
    double H1[8];
    for (std::size_t e = 0; e < 2; ++e) {
      for (std::size_t o = 0; o < 4; ++o) {
        double s = b1[o];
        for (std::size_t k = 0; k < 3; ++k)
          s += X[3 * e + k] * W1[4 * k + o];
        H1[4 * e + o] = std::tanh(s);
      }
    }

    // Forward Block 1: `H2 = H1 * gamma + beta` (`[2, 4]`, flattened `h_flat` `[1, 8]`)
    double H2[8];
    for (std::size_t e = 0; e < 2; ++e) {
      for (std::size_t o = 0; o < 4; ++o) {
        H2[4 * e + o] = H1[4 * e + o] * gamma[o] + beta[o];
      }
    }

    // Forward Block 2: `Z2 = H2_flat * W2 + b2`, `Y = tanh(Z2)` (`[1, 4]`)
    double Y[4];
    for (std::size_t o = 0; o < 4; ++o) {
      double s = b2[o];
      for (std::size_t k = 0; k < 8; ++k)
        s += H2[k] * W2[4 * k + o];
      Y[o] = std::tanh(s);
    }

    // Forward Block 3: `QmcBlockedDense` `U[e, j, m, n] = sum_k ae[e, j, k] * sigma[k, m, j, n]`
    double ae[2][2][3];
    double U[2][2][6];  // `[e=2, j=2, mn=6]`
    double env_sum = 0.0;
    for (std::size_t e = 0; e < 2; ++e) {
      for (std::size_t j = 0; j < 2; ++j) {
        for (std::size_t k = 0; k < 3; ++k) {
          ae[e][j][k] = X[3 * e + k] - sys_.atoms[j].coords[k];
        }
        for (std::size_t m = 0; m < 3; ++m) {
          for (std::size_t n = 0; n < 2; ++n) {
            double s = 0.0;
            for (std::size_t k = 0; k < 3; ++k) {
              s += ae[e][j][k] * sigma[((k * 3 + m) * 2 + j) * 2 + n];
            }
            const std::size_t mn = 2 * m + n;
            U[e][j][mn] = s;
            env_sum += 0.5 * s * s;
          }
        }
      }
    }

    const double sum_y = Y[0] + Y[1] + Y[2] + Y[3];
    const double log_abs = c0 * sum_y + c1 * env_sum;
    double phase = 1.0;
    if (complex_) {
      phase = 0.0;
      for (int o = 0; o < 4; ++o)
        phase += params_[98 + o] * Y[o];
    }

    if (dtheta_re == nullptr && dtheta_im == nullptr && kfac_acc == nullptr) {
      return PsiVal{phase, log_abs, complex_};
    }

    auto backprop_channel = [&](const double d_y_out[4], double d_env, double d_c0, double d_c1, const double* d_c_im,
                                double* dtheta_out, double dZ2_save[4], double dZ1_save[8], double dU_save[2][2][6],
                                double d_diag_save[6]) {
      if (dtheta_out != nullptr) {
        std::memset(dtheta_out, 0, params_.size() * sizeof(double));
        dtheta_out[96] = d_c0;
        dtheta_out[97] = d_c1;
        if (complex_ && d_c_im != nullptr) {
          for (int o = 0; o < 4; ++o)
            dtheta_out[98 + o] = d_c_im[o];
        }
      }
      d_diag_save[0] = d_c0;
      d_diag_save[1] = d_c1;
      for (int o = 0; o < 4; ++o) {
        d_diag_save[2 + o] = (complex_ && d_c_im != nullptr) ? d_c_im[o] : 0.0;
      }

      // Block 3 backward (`QmcBlockedDense`):
      for (std::size_t e = 0; e < 2; ++e) {
        for (std::size_t j = 0; j < 2; ++j) {
          for (std::size_t m = 0; m < 3; ++m) {
            for (std::size_t n = 0; n < 2; ++n) {
              const std::size_t mn = 2 * m + n;
              const double du = d_env * U[e][j][mn];
              dU_save[e][j][mn] = du;
              if (dtheta_out != nullptr) {
                for (std::size_t k = 0; k < 3; ++k) {
                  dtheta_out[60 + ((k * 3 + m) * 2 + j) * 2 + n] += ae[e][j][k] * du;
                }
              }
            }
          }
        }
      }

      // Block 2 backward (`DenseKronecker`):
      double dH2[8]{};
      for (std::size_t o = 0; o < 4; ++o) {
        const double dz2 = d_y_out[o] * (1.0 - Y[o] * Y[o]);
        dZ2_save[o] = dz2;
        if (dtheta_out != nullptr) {
          dtheta_out[56 + o] += dz2;
          for (std::size_t k = 0; k < 8; ++k) {
            dtheta_out[24 + 4 * k + o] += H2[k] * dz2;
          }
        }
        for (std::size_t k = 0; k < 8; ++k) {
          dH2[k] += dz2 * W2[4 * k + o];
        }
      }

      // Block 1 backward (`ScaleShiftDiagonal`):
      double dH1[8]{};
      for (std::size_t e = 0; e < 2; ++e) {
        for (std::size_t o = 0; o < 4; ++o) {
          const double dh2 = dH2[4 * e + o];
          if (dtheta_out != nullptr) {
            dtheta_out[16 + o] += H1[4 * e + o] * dh2;
            dtheta_out[20 + o] += dh2;
          }
          dH1[4 * e + o] = dh2 * gamma[o];
        }
      }

      // Block 0 backward (`RepeatedDenseKronecker`):
      for (std::size_t e = 0; e < 2; ++e) {
        for (std::size_t o = 0; o < 4; ++o) {
          const double dz1 = dH1[4 * e + o] * (1.0 - H1[4 * e + o] * H1[4 * e + o]);
          dZ1_save[4 * e + o] = dz1;
          if (dtheta_out != nullptr) {
            dtheta_out[12 + o] += dz1;
            for (std::size_t k = 0; k < 3; ++k) {
              dtheta_out[0 + 4 * k + o] += X[3 * e + k] * dz1;
            }
          }
        }
      }
    };

    const double dy_re[4] = {c0, c0, c0, c0};
    double dZ2_re[4]{}, dZ1_re[8]{}, dU_re[2][2][6]{}, d_diag_re[6]{};
    std::vector<double> tmp_re(params_.size(), 0.0);
    double* target_re = (dtheta_re != nullptr) ? dtheta_re : tmp_re.data();
    backprop_channel(dy_re, c1, sum_y, env_sum, nullptr, target_re, dZ2_re, dZ1_re, dU_re, d_diag_re);

    double dZ2_im[4]{}, dZ1_im[8]{}, dU_im[2][2][6]{}, d_diag_im[6]{};
    std::vector<double> tmp_im;
    double* target_im = dtheta_im;
    if (complex_) {
      if (target_im == nullptr) {
        tmp_im.assign(params_.size(), 0.0);
        target_im = tmp_im.data();
      }
      const double dy_im[4] = {params_[98], params_[99], params_[100], params_[101]};
      backprop_channel(dy_im, 0.0, 0.0, 0.0, Y, target_im, dZ2_im, dZ1_im, dU_im, d_diag_im);
    }

    if (kfac_acc != nullptr) {
      // Block 0 (`RepeatedDenseKronecker`):
      kfac_acc->accumulate_dense(0, X_mat, true, core::ConstMatrixView(dZ1_re, 2, 4),
                                 complex_ ? core::ConstMatrixView(dZ1_im, 2, 4) : core::ConstMatrixView{});
      // Block 1 (`ScaleShiftDiagonal`):
      kfac_acc->accumulate_diagonal(1, target_re + 16, complex_ ? (target_im + 16) : nullptr, 8);
      // Block 2 (`DenseKronecker`):
      kfac_acc->accumulate_dense(2, core::ConstMatrixView(H2, 1, 8), true, core::ConstMatrixView(dZ2_re, 1, 4),
                                 complex_ ? core::ConstMatrixView(dZ2_im, 1, 4) : core::ConstMatrixView{});
      // Block 3 (`QmcBlockedDense`, per atom `j = 0, 1`):
      for (std::size_t j = 0; j < 2; ++j) {
        double ae_j[6], du_j_re[12], du_j_im[12];
        for (std::size_t e = 0; e < 2; ++e) {
          std::memcpy(ae_j + 3 * e, ae[e][j], 3 * sizeof(double));
          std::memcpy(du_j_re + 6 * e, dU_re[e][j], 6 * sizeof(double));
          if (complex_)
            std::memcpy(du_j_im + 6 * e, dU_im[e][j], 6 * sizeof(double));
        }
        kfac_acc->accumulate_qmc_blocked_dense(
            3, j, core::ConstMatrixView(ae_j, 2, 3), core::ConstMatrixView(du_j_re, 2, 6),
            complex_ ? core::ConstMatrixView(du_j_im, 2, 6) : core::ConstMatrixView{});
      }
      // Block 4 (`Diagonal`):
      kfac_acc->accumulate_diagonal(4, d_diag_re, complex_ ? d_diag_im : nullptr, complex_ ? 6 : 2);
    }

    return PsiVal{phase, log_abs, complex_};
  }

 private:
  SystemSpec sys_{};
  bool complex_ = false;
  std::vector<ParamBlockMeta> blocks_;
  std::vector<double> params_;
};

// =============================================================================
// Test 1: JAX Float64 Golden `spring_step_update` Parity (< 1e-10)
// =============================================================================

#ifndef FERMINET_GOLDEN_DIR
#define FERMINET_GOLDEN_DIR "../tests/golden/data"
#endif

void test_golden_spring_step_update() {
  const std::string golden_base = std::string(FERMINET_GOLDEN_DIR) + "/spring_step_update";
  const GoldenSuite gs = GoldenSuite::load(golden_base);

  const auto& p0_flat = gs.tensors.at("param_init_flat");
  const auto& el0 = gs.tensors.at("step0_inputs/local_energy");
  const auto& eps0_ref = gs.tensors.at("step0_inputs/eps_bar");
  const auto& O_raw0 = gs.tensors.at("step0_inputs/O_raw");

  const std::size_t B = el0.size();
  const std::size_t P = p0_flat.size();
  REQUIRE_TRUE(B == 8 && P == 2282, "Expected B=8, P=2282 in spring_step_update golden");

  // 1a. Verify `clip_and_center_local_energies`:
  const LocalEnergyClipResult clip =
      clip_and_center_local_energies(el0.data(), nullptr, B, false, 5.0, false, true, nullptr);
  const double eps_err = max_abs_diff(clip.eps_bar.data(), eps0_ref.data(), B);
  REQUIRE_TRUE(eps_err < 1.0e-14, "eps_bar mismatch vs JAX float64 golden");

  MatrixScoreProvider prov0(O_raw0.matrix_view());

  // 1b. Vanilla Isotropic SPRING (`lr=0.05, damping=1e-3, mu=0.90, beta=0, gamma=0, trust=None`):
  {
    SpringConfig vcfg;
    vcfg.lr = {0.05, 0.0, 10000.0};
    vcfg.damping = {1.0e-3, DampingMode::Fixed, 1.0e-5, 1.0e-1, 0.0, 10000.0, 1.0e-3, 0.95};
    vcfg.momentum = {0.90, 0.90, 0};
    vcfg.precond.beta = 0.0;
    vcfg.gram.mode = GramMode::Dense;
    vcfg.gram.mean_score_weight = 0.0;
    vcfg.trust_region_metric = TrustRegionMetric::None;
    vcfg.clip_local_energy = 5.0;
    vcfg.clip_from_median = false;
    vcfg.center_at_clipped_energy = true;

    SpringOptimizer vopt(vcfg);
    std::vector<double> params(p0_flat.data(), p0_flat.data() + P);
    vopt.init(P, params.data());

    GramWorkspace ws;
    vopt.step(params.data(), prov0, el0.data(), nullptr, nullptr, nullptr, nullptr, &ws);

    const auto& gram_ref = gs.tensors.at("vanilla_f64/step1_gram");
    const auto& c_ref = gs.tensors.at("vanilla_f64/step1_dual_c");
    const auto& phi_ref = gs.tensors.at("vanilla_f64/step1_phi");
    const auto& p1_ref = gs.tensors.at("vanilla_f64/step1_params_flat");

    core::Tensor<double> gram_damped = ws.G_c;
    for (std::size_t i = 0; i < B; ++i)
      gram_damped(i, i) += ws.damping;

    double gram_max = 1.0;
    for (std::size_t i = 0; i < B * B; ++i)
      gram_max = std::max(gram_max, std::abs(gram_ref[i]));
    double c_max = 1.0;
    for (std::size_t i = 0; i < B; ++i)
      c_max = std::max(c_max, std::abs(c_ref[i]));

    const double err_gram_rel = max_abs_diff(gram_damped.data(), gram_ref.data(), B * B) / gram_max;
    const double err_c_rel = max_abs_diff(ws.dual_c.data(), c_ref.data(), B) / c_max;
    // Project out the `1_B in ker(O_bar^T)` zero-mode (where `cond(G_c + lam I) ~ 9e8`):
    double mean_dc = 0.0;
    for (std::size_t i = 0; i < B; ++i)
      mean_dc += (ws.dual_c[i] - c_ref[i]) / static_cast<double>(B);
    double err_c_centered = 0.0;
    for (std::size_t i = 0; i < B; ++i) {
      err_c_centered = std::max(err_c_centered, std::abs((ws.dual_c[i] - c_ref[i]) - mean_dc) / c_max);
    }
    const double err_phi = max_abs_diff(ws.phi.data(), phi_ref.data(), P);
    const double err_params = max_abs_diff(params.data(), p1_ref.data(), P);

    std::printf(
        "  [Golden Vanilla SPRING] gram_rel=%.3e | c_centered_rel=%.3e (raw=%.3e) | phi_abs=%.3e | params_abs=%.3e\n",
        err_gram_rel, err_c_centered, err_c_rel, err_phi, err_params);
    REQUIRE_TRUE(err_gram_rel < 1.0e-14, "Vanilla SPRING Gram rel error >= 1e-14");
    REQUIRE_TRUE(err_c_centered < 1.0e-11 && err_c_rel < 1.0e-7, "Vanilla SPRING dual_c error");
    REQUIRE_TRUE(err_phi < 1.0e-10, "Vanilla SPRING phi abs error >= 1e-10");
    REQUIRE_TRUE(err_params < 1.0e-10, "Vanilla SPRING params abs error >= 1e-10");
  }

  // 1c. Exact JAX `SpringOptimizer` (`precond.normalize = true`: `(f_hat / f_mean + eps)^beta / mean(...)`)
  //     vs `spring_opt_jax/step1_*`, AND `pspring_f64` (`(f_hat + 1e-4)^0.5 / mean(...)`, i.e. `eps = 1e-4 / f_mean`):
  {
    SpringConfig pcfg;
    pcfg.lr = {0.05, 0.0, 10000.0};
    pcfg.damping = {1.0e-3, DampingMode::Fixed, 1.0e-5, 1.0e-1, 0.0, 10000.0, 1.0e-3, 0.95};
    pcfg.momentum = {0.99, 0.80, 200};
    pcfg.precond = {0.5, 0.95, 1.0e-4, false, true};
    pcfg.gram.mode = GramMode::Dense;
    pcfg.gram.mean_score_weight = 1.0;
    pcfg.norm_constraint = 1.0e-3;
    pcfg.trust_region_metric = TrustRegionMetric::FubiniStudy;
    pcfg.clip_local_energy = 5.0;
    pcfg.clip_from_median = false;
    pcfg.center_at_clipped_energy = true;

    // (i) Compare directly against `spring_opt_jax/step1_*` (exact `ferminet.optimizers.spring.SpringOptimizer`):
    SpringOptimizer jax_mirror_opt(pcfg);
    std::vector<double> params_jax_m(p0_flat.data(), p0_flat.data() + P);
    jax_mirror_opt.init(P, params_jax_m.data());
    const OptimizerStepStats st_jm =
        jax_mirror_opt.step(params_jax_m.data(), prov0, el0.data(), nullptr, nullptr, nullptr, nullptr, nullptr);

    const auto& jax_p1_ref = gs.tensors.at("spring_opt_jax/step1_params_flat");
    const auto& jax_mom_ref = gs.tensors.at("spring_opt_jax/step1_momentum");
    const auto& jax_sc_ref = gs.tensors.at("spring_opt_jax/step1_scalars");
    const double err_vs_jax_opt = max_abs_diff(params_jax_m.data(), jax_p1_ref.data(), P);
    const double err_vs_jax_mom = max_abs_diff(jax_mirror_opt.state().phi.data(), jax_mom_ref.data(), P);
    std::printf("  [Golden SpringOpt JAX]  params_err=%.3e | mom_err=%.3e | ts_err=%.3e (note: JAX lr=fp32)\n",
                err_vs_jax_opt, err_vs_jax_mom, std::abs(st_jm.trust_scale - jax_sc_ref[4]));
    REQUIRE_TRUE(err_vs_jax_opt < 1.0e-6, "SpringOptimizer vs JAX SpringOptimizer params");

    // (ii) Compare pure float64 P-SPRING against `pspring_f64/step1_*`
    //      (`generate_goldens.py:1287` used `(diag_hat + 1e-4)^0.5 / mean`, equivalent to `eps = 1e-4 /
    //      mean(diag_hat)`):
    const auto& O_bar0 = gs.tensors.at("step0_inputs/O_bar");
    double f_sum = 0.0;
    for (std::size_t i = 0; i < O_bar0.size(); ++i)
      f_sum += O_bar0[i] * O_bar0[i];
    const double f_mean0 = f_sum / static_cast<double>(P);

    SpringConfig pf64_cfg = pcfg;
    pf64_cfg.precond.eps = 1.0e-4 / f_mean0;
    SpringOptimizer popt(pf64_cfg);
    std::vector<double> params(p0_flat.data(), p0_flat.data() + P);
    popt.init(P, params.data());

    GramWorkspace ws;
    const OptimizerStepStats st = popt.step(params.data(), prov0, el0.data(), nullptr, nullptr, nullptr, nullptr, &ws);

    const auto& d_ref = gs.tensors.at("pspring_f64/step1_d_vec");
    const auto& phi_ref = gs.tensors.at("pspring_f64/step1_phi");
    const auto& sc_ref = gs.tensors.at("pspring_f64/step1_scalars");
    const auto& p1_ref = gs.tensors.at("pspring_f64/step1_params_flat");

    const double err_d = max_abs_diff(ws.precond.d.data(), d_ref.data(), P);
    const double err_phi = max_abs_diff(ws.phi.data(), phi_ref.data(), P);
    const double err_params = max_abs_diff(params.data(), p1_ref.data(), P);

    std::printf("  [Golden P-SPRING f64]   max_err: d_vec=%.3e | phi=%.3e | params=%.3e | ts_err=%.3e\n", err_d,
                err_phi, err_params, std::abs(st.trust_scale - sc_ref[3]));

    REQUIRE_TRUE(err_d < 1.0e-12, "P-SPRING d_vec error >= 1e-12");
    REQUIRE_TRUE(err_phi < 1.0e-10, "P-SPRING phi error >= 1e-10");
    REQUIRE_TRUE(err_params < 1.0e-10, "P-SPRING params error >= 1e-10");
    REQUIRE_NEAR(st.learning_rate, sc_ref[0], 1.0e-14, "P-SPRING lr");
    REQUIRE_NEAR(st.damping, sc_ref[1], 1.0e-14, "P-SPRING damping");
    REQUIRE_NEAR(st.momentum, sc_ref[2], 1.0e-14, "P-SPRING momentum");
    REQUIRE_NEAR(st.trust_scale, sc_ref[3], 1.0e-11, "P-SPRING trust_scale");
    REQUIRE_NEAR(st.step_norm, sc_ref[4], 1.0e-11, "P-SPRING step_norm");
    REQUIRE_NEAR(st.fs_norm_sq, sc_ref[5], 1.0e-9, "P-SPRING fs_norm_sq");
  }
}

// =============================================================================
// Test 2: All 4 Gram Modes + Complex Gauge Lock + 4 WD Modes + Spherical <g,W>=0
// =============================================================================

void test_spring_gram_modes_and_wd() {
  const std::size_t B = 10;
  const std::size_t P = 64;
  core::PCG64 rng(20261206ULL);

  core::Tensor<double> O_re({B, P}, false), O_im({B, P}, false);
  rng.fill_normal(O_re.data(), O_re.size(), 0.0, 0.8);
  rng.fill_normal(O_im.data(), O_im.size(), 0.0, 0.6);

  std::vector<double> el_re(B), el_im(B), raw_w(B), p0(P);
  rng.fill_normal(el_re.data(), B, -7.5, 0.4);
  rng.fill_normal(el_im.data(), B, 0.0, 0.15);
  for (std::size_t i = 0; i < B; ++i)
    raw_w[i] = 0.3 + rng.uniform_01();
  rng.fill_normal(p0.data(), P, 0.0, 0.5);

  std::vector<ParamBlockMeta> blocks = {
      {"layers/0/w", 0, 32, 8, 4, 1, false, 0, true, ParamBlockType::DenseKronecker, {8, 4}},
      {"layers/1/w", 32, 24, 4, 6, 1, false, 0, true, ParamBlockType::DenseKronecker, {4, 6}},
      {"envelope/0/sigma", 56, 6, 0, 0, 1, false, 0, false, ParamBlockType::Diagonal, {2, 3}},
      {"jastrow/ee", 62, 2, 0, 0, 1, false, 0, false, ParamBlockType::Diagonal, {2}},
  };

  // Verify `build_spherical_isotropy_target` exact `<g_sph, W>_F == 0` (< 1e-13):
  std::vector<double> g_sph(P, 0.0);
  build_spherical_isotropy_target(p0.data(), blocks, P, g_sph.data());
  const double dot_blk0 = core::linalg::dot(32, g_sph.data(), p0.data());
  const double dot_blk1 = core::linalg::dot(24, g_sph.data() + 32, p0.data() + 32);
  const double env_jas_norm = core::linalg::nrm2(8, g_sph.data() + 56);
  REQUIRE_NEAR(dot_blk0, 0.0, 1.0e-14, "Spherical WD block 0 orthogonality <g_sph, W>");
  REQUIRE_NEAR(dot_blk1, 0.0, 1.0e-14, "Spherical WD block 1 orthogonality <g_sph, W>");
  REQUIRE_NEAR(env_jas_norm, 0.0, 1.0e-15, "Envelope/Jastrow excluded from spherical WD");

  // Compare Complex Weighted P-SPRING across `Dense`, `Sharded`, `Streaming`, and `Nystrom(rank=B)`
  // over 2 consecutive steps (exercising Kaczmarz velocity carry + rank-2 SMW gauge lock + nullspace WD):
  MatrixScoreProvider prov_cmplx(O_re.matrix_view(), O_im.matrix_view());

  auto run_mode = [&](GramMode mode, std::size_t chunk_sz, WeightDecayMode wd_mode) {
    SpringConfig cfg;
    cfg.gram.mode = mode;
    cfg.gram.jacobian_chunk_size = chunk_sz;
    cfg.gram.sharded_num_shards = 3;
    cfg.gram.nystrom_rank = B;
    cfg.gram.mean_score_weight = 1.3;
    cfg.weight_decay = (wd_mode == WeightDecayMode::None) ? 0.0 : 0.02;
    cfg.weight_decay_mode = wd_mode;
    SpringOptimizer opt(cfg, blocks);
    std::vector<double> theta = p0;
    opt.init(P, theta.data());
    core::PCG64 r_nys(77);
    opt.step(theta.data(), prov_cmplx, el_re.data(), el_im.data(), raw_w.data(), nullptr, &r_nys);
    opt.step(theta.data(), prov_cmplx, el_re.data(), el_im.data(), raw_w.data(), nullptr, &r_nys);
    return std::make_pair(theta, opt.state().phi);
  };

  const auto [th_dense, phi_dense] = run_mode(GramMode::Dense, 0, WeightDecayMode::NullspaceSpherical);
  const auto [th_shard, phi_shard] = run_mode(GramMode::Sharded, 4, WeightDecayMode::NullspaceSpherical);
  const auto [th_stream, phi_stream] = run_mode(GramMode::Streaming, 3, WeightDecayMode::NullspaceSpherical);
  const auto [th_nys, phi_nys] = run_mode(GramMode::Nystrom, 4, WeightDecayMode::NullspaceSpherical);
  (void)phi_dense;
  (void)phi_shard;
  (void)phi_stream;
  (void)phi_nys;

  REQUIRE_TRUE(max_abs_diff(th_dense.data(), th_shard.data(), P) < 1.0e-12,
               "Dense vs Sharded complex P-SPRING mismatch");
  REQUIRE_TRUE(max_abs_diff(th_dense.data(), th_stream.data(), P) < 1.0e-12,
               "Dense vs Streaming complex P-SPRING mismatch");
  REQUIRE_TRUE(max_abs_diff(th_dense.data(), th_nys.data(), P) < 1.0e-10,
               "Dense vs full-rank Nystrom complex P-SPRING mismatch");
  // Verify nullspace WD never pollutes carried Kaczmarz velocity `phi` on step 1:
  {
    SpringConfig c1, c2;
    c1.weight_decay = 0.0;
    c2.weight_decay = 0.05;
    c2.weight_decay_mode = WeightDecayMode::NullspaceAnchor;
    SpringOptimizer o1(c1, blocks), o2(c2, blocks);
    std::vector<double> t1 = p0, t2 = p0;
    o1.init(P, t1.data());
    o2.init(P, t2.data());
    o1.step(t1.data(), prov_cmplx, el_re.data(), el_im.data(), raw_w.data());
    o2.step(t2.data(), prov_cmplx, el_re.data(), el_im.data(), raw_w.data());
    REQUIRE_TRUE(max_abs_diff(o1.state().phi.data(), o2.state().phi.data(), P) < 1.0e-15,
                 "Weight decay polluted carried Kaczmarz momentum phi!");
  }

  // Verify Schur-complement pivot guard + `dsyevd` fallback on indefinite matrix:
  {
    core::Tensor<double> G_bad({4, 4}, true);
    G_bad(0, 0) = 2.0;
    G_bad(1, 1) =
        -9.9e-4;  // With `lam = 1e-3`, `G_bad(1,1) + lam = 1e-5 => L_11 = 3.16e-3 < 0.5*sqrt(1e-3) = 1.58e-2`!
    G_bad(2, 2) = 1.0;
    G_bad(3, 3) = 0.5;
    const SpdFactor fac = factor_spd_system(G_bad.matrix_view(), 1.0e-3, SolverType::Cholesky);
    REQUIRE_TRUE(!fac.used_cholesky, "Schur-complement pivot guard must trigger eigh fallback");
    const double rhs[4] = {1.0, 1.0, 1.0, 1.0};
    double sol[4]{};
    solve_from_factor(fac, rhs, sol);
    // Clamped eigenvalue of mode 1 is `max(-9.9e-4, 0) + 1e-3 = 1e-3 => sol[1] = 1000.0`!
    REQUIRE_NEAR(sol[1], 1000.0, 1.0e-9, "PSD eigh fallback clamped solve");
  }

  // Verify NaN rollback guard:
  {
    SpringOptimizer nopt;
    std::vector<double> th = p0;
    nopt.init(P, th.data());
    std::vector<double> bad_el = el_re;
    bad_el[2] = std::numeric_limits<double>::quiet_NaN();
    const OptimizerStepStats st = nopt.step(th.data(), prov_cmplx, bad_el.data(), el_im.data());
    REQUIRE_TRUE(st.nan_rolled_back, "NaN local energy must trigger rollback");
    REQUIRE_TRUE(max_abs_diff(th.data(), p0.data(), P) == 0.0, "Parameters mutated during NaN rollback");
  }
}

// =============================================================================
// Test 3: RNC Orders K = 1, 2, 3 + Tangent Rotation + Backtracking
// =============================================================================

void test_rnc_orders_and_backtracking() {
  FiveBlockSyntheticWavefunction wf(false, 991);
  const std::size_t B = 8;
  const std::size_t P = wf.num_params();
  core::PCG64 rng(555);
  core::Tensor<double> pos = init_electrons(wf.system(), B, 0.7, rng);

  // Verify `FiveBlockSyntheticWavefunction::eval_param_grad` against central FD first:
  {
    core::Arena arena(1 << 20);
    std::vector<double> theta(P), g_ana(P);
    wf.get_params(theta.data());
    core::ConstMatrixView R0(pos.matrix_view().row_ptr(0), 2, 3);
    wf.eval_param_grad(R0, g_ana.data(), nullptr, arena, nullptr);
    const double h = 1.0e-6;
    for (std::size_t j = 0; j < P; ++j) {
      std::vector<double> tp = theta, tm = theta;
      tp[j] += h;
      tm[j] -= h;
      wf.set_params(tp.data());
      const double lp = wf.eval_log_psi(R0, arena).log_abs;
      wf.set_params(tm.data());
      const double lm = wf.eval_log_psi(R0, arena).log_abs;
      REQUIRE_NEAR(g_ana[j], (lp - lm) / (2.0 * h), 1.0e-9, "Synthetic WF param_grad vs FD");
    }
    wf.set_params(theta.data());
  }

  // Verify `WavefunctionCurveEvaluator` `d2` and `d3` on cubic polynomial `ln Psi(s)` check
  // AND run full `SpringOptimizer::step_wavefunction` with `rnc.order = 2` and `rnc.order = 3` (`k3_tangent_rotation =
  // true`)!
  std::vector<double> el(B);
  rng.fill_normal(el.data(), B, -7.4, 0.3);

  for (int k_order : {1, 2, 3}) {
    FiveBlockSyntheticWavefunction wf_k(false, 991);
    SpringConfig scfg;
    scfg.lr.rate = 0.05;
    scfg.rnc.order = k_order;
    scfg.rnc.k3_tangent_rotation = (k_order == 3);
    scfg.rnc.min_ess = 0.80;
    scfg.rnc.max_defect = 0.60;

    SpringOptimizer sopt(scfg, wf_k.param_blocks());
    const OptimizerStepStats st = sopt.step_wavefunction(wf_k, pos.matrix_view(), el.data());
    REQUIRE_TRUE(!st.nan_rolled_back && std::isfinite(st.step_norm), "RNC-SPRING step must be finite");
    if (k_order >= 2) {
      REQUIRE_TRUE(st.rnc.accel_scale > 0.0 && st.rnc.accel_scale <= 1.0, "RNC K>=2 accel_scale in (0,1]");
      REQUIRE_TRUE(st.rnc.ess >= 0.80 || st.rnc.step_fraction == scfg.rnc.min_step_fraction,
                   "RNC curve search ESS guard");
    }
    if (k_order == 3) {
      REQUIRE_TRUE(st.rnc.k3_scale > 0.0 && st.rnc.k3_scale <= 1.0, "RNC K=3 k3_scale in (0,1]");
    }
  }
}

// =============================================================================
// Test 4: First-Order Optimizers (`Adam` & `LAMB`)
// =============================================================================

void test_adam_and_lamb() {
  const std::size_t P = 8;
  std::vector<double> p_adam(P, 1.0), g(P);
  for (std::size_t j = 0; j < P; ++j)
    g[j] = 0.5 * static_cast<double>(j + 1);

  AdamConfig acfg;
  acfg.lr = {0.01, 1.0, 100.0};
  AdamOptimizer adam(acfg);
  adam.step(p_adam.data(), g.data(), P);

  // On step 0 (`t=0`), `mu_hat = g`, `nu_hat = g^2`, `lr(0) = 0.01`, so `p_1[j] = 1 - 0.01 * g[j] / (|g[j]| + 1e-8)`:
  for (std::size_t j = 0; j < P; ++j) {
    const double expected = 1.0 - 0.01 * (g[j] / (std::abs(g[j]) + 1.0e-8));
    REQUIRE_NEAR(p_adam[j], expected, 1.0e-15, "Adam step 0 exact Optax match");
  }

  std::vector<ParamBlockMeta> blocks = {
      {"w", 0, 4, 2, 2, 1, false, 0, true, ParamBlockType::DenseKronecker, {2, 2}},
      {"zero_b", 4, 4, 0, 0, 1, false, 0, false, ParamBlockType::Diagonal, {4}},
  };
  std::vector<double> p_lamb = {2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};  // block 0 norm = 2.0, block 1 norm = 0.0
  LambConfig lcfg;
  lcfg.lr = {0.1, 0.0, 100.0};
  LambOptimizer lamb(lcfg, blocks);
  const OptimizerStepStats lst = lamb.step(p_lamb.data(), g.data(), P);
  REQUIRE_TRUE(lst.trust_scale < 1.0, "LAMB global norm clip 1.0 triggered");
  REQUIRE_TRUE(std::isfinite(lst.step_norm) && lst.step_norm > 0.0, "LAMB zero-norm leaf guard");
}

// =============================================================================
// Test 5: Native C++ KFAC (All 5 Block Types + OpenMP Determinism)
// =============================================================================

void test_native_kfac_all_5_blocks() {
  FiveBlockSyntheticWavefunction wf_1t(true, 2026);
  FiveBlockSyntheticWavefunction wf_4t(true, 2026);

  const std::size_t B = 12;
  const std::size_t P = wf_1t.num_params();
  core::PCG64 rng(777);
  core::Tensor<double> pos = init_electrons(wf_1t.system(), B, 0.6, rng);
  std::vector<double> el_re(B), el_im(B);
  rng.fill_normal(el_re.data(), B, -7.2, 0.5);
  rng.fill_normal(el_im.data(), B, 0.0, 0.1);

  KfacConfig kcfg;
  kcfg.lr = {0.02, 1.0, 1000.0};
  kcfg.damping = 1.0e-3;
  kcfg.momentum = 0.5;
  kcfg.norm_constraint = 1.0e-3;

  KfacOptimizer opt_1t(kcfg, wf_1t.param_blocks(), P);
  KfacOptimizer opt_4t(kcfg, wf_4t.param_blocks(), P);

  for (int s = 0; s < 2; ++s) {
    opt_1t.step_wavefunction(wf_1t, pos.matrix_view(), el_re.data(), el_im.data(), 5.0, false, true, 1);
    opt_4t.step_wavefunction(wf_4t, pos.matrix_view(), el_re.data(), el_im.data(), 5.0, false, true, 4);
  }

  std::vector<double> p1(P), p4(P);
  wf_1t.get_params(p1.data());
  wf_4t.get_params(p4.data());
  REQUIRE_TRUE(max_abs_diff(p1.data(), p4.data(), P) < 1.0e-13,
               "Native C++ KFAC 1-thread vs 4-thread determinism across all 5 block types");

  // Verify `factor_A` and `factor_G` are strictly SPD / non-zero across all Kronecker blocks:
  REQUIRE_TRUE(opt_1t.estimator().factor_A(0)(0, 0) > 0.0 && opt_1t.estimator().factor_G(0)(0, 0) > 0.0,
               "RepeatedDenseKronecker A, G populated");
  REQUIRE_TRUE(opt_1t.estimator().factor_A(2)(0, 0) > 0.0 && opt_1t.estimator().factor_G(2)(0, 0) > 0.0,
               "DenseKronecker A, G populated");
  REQUIRE_TRUE(opt_1t.estimator().factor_A(3, 0)(0, 0) > 0.0 && opt_1t.estimator().factor_A(3, 1)(0, 0) > 0.0,
               "QmcBlockedDense per-atom A_0, A_1 populated");
  REQUIRE_TRUE(opt_1t.estimator().factor_diag(1)[0] > 0.0 && opt_1t.estimator().factor_diag(4)[0] > 0.0,
               "ScaleShiftDiagonal & Diagonal factors populated");
}

// =============================================================================
// Test 6: K-SPRING Exact r x r Woodbury vs Dense P x P Inverse (< 1e-12)
// =============================================================================

void test_kspring_woodbury_exactness() {
  FiveBlockSyntheticWavefunction wf(false, 31415);
  const std::size_t B = 16;
  const std::size_t r = 5;
  const std::size_t P = wf.num_params();

  core::PCG64 rng(888);
  core::Tensor<double> pos = init_electrons(wf.system(), B, 0.5, rng);
  std::vector<double> el_re(B);
  rng.fill_normal(el_re.data(), B, -7.5, 0.3);

  KSpringConfig cfg;
  cfg.lr = {0.05, 0.0, 10000.0};
  cfg.subsample_size = r;
  cfg.alpha = {0.75, AlphaScheduleMode::Fixed, 0.2, 1.0, 10000.0};
  cfg.momentum = 0.0;
  cfg.damping.damping = 2.0e-3;
  cfg.norm_constraint = 0.0;
  cfg.trust_region_metric = TrustRegionMetric::None;
  cfg.mean_score_weight = 0.8;
  cfg.disjoint_grad = true;

  std::vector<double> p0(P);
  wf.get_params(p0.data());

  KSpringOptimizer ks_opt(cfg, wf.param_blocks(), P, p0.data());
  ks_opt.step_wavefunction(wf, pos.matrix_view(), el_re.data(), nullptr, 2);

  std::vector<double> p_ks(P);
  wf.get_params(p_ks.data());

  // Reconstruct dense `P x P` matrix `F_eff = (1 - alpha) K_inv^{-1} + alpha O_bar_r^T O_bar_r + gamma M_r M_r^T`
  // by probing `ks_opt.estimator().apply_inverse(e_j)` and verify exact `< 1e-12` Woodbury parity!
  core::Tensor<double> K_inv({P, P}, true), Id({P, P}, true);
  for (std::size_t j = 0; j < P; ++j)
    Id(j, j) = 1.0;
  ks_opt.estimator().apply_inverse_batch(Id.matrix_view(), K_inv.matrix_view());

  // Invert `K_inv` via Cholesky (`K_mat = K_inv^{-1}`):
  core::Tensor<double> K_mat({P, P}, false);
  REQUIRE_TRUE(core::linalg::cholesky_solve(K_inv.matrix_view(), Id.matrix_view(), K_mat.matrix_view(), 0.0) == 0,
               "Invert K_inv for dense reference");

  // Materialize `O_raw` on all `B` walkers at `p0`:
  wf.set_params(p0.data());
  core::Tensor<double> O_all({B, P}, false);
  WavefunctionScoreProvider sp(wf, pos.matrix_view());
  sp.eval_chunk(0, B, O_all.matrix_view(), core::MatrixView<double>{});

  std::vector<double> mu_r(P, 0.0);
  for (std::size_t i = 0; i < r; ++i)
    core::linalg::axpy(P, 1.0 / r, O_all.matrix_view().row_ptr(i), mu_r.data());
  core::Tensor<double> O_bar_r({r, P}, false);
  for (std::size_t i = 0; i < r; ++i) {
    for (std::size_t j = 0; j < P; ++j) {
      O_bar_r(i, j) = (O_all(i, j) - mu_r[j]) / std::sqrt(static_cast<double>(r));
    }
  }

  // Assemble dense `F_eff`:
  const double alpha = 0.75;
  const double gamma = 0.8;
  core::Tensor<double> F_eff({P, P}, false);
  for (std::size_t i = 0; i < P; ++i) {
    for (std::size_t j = 0; j < P; ++j) {
      F_eff(i, j) = (1.0 - alpha) * K_mat(i, j) + gamma * mu_r[i] * mu_r[j];
    }
  }
  core::linalg::gemm(O_bar_r.matrix_view(), O_bar_r.matrix_view(), F_eff.matrix_view(), alpha, 1.0,
                     core::linalg::Transpose::kTrans, core::linalg::Transpose::kNoTrans);

  // Explicit complement gradient on walkers `[r .. B-1]`:
  const LocalEnergyClipResult clip = clip_and_center_local_energies(el_re.data(), nullptr, B, false, 5.0, false, true);
  std::vector<double> g_comp(P, 0.0);
  for (std::size_t i = r; i < B; ++i) {
    const double w = (clip.clipped_re[i] - clip.clipped_mean_re) / static_cast<double>(B - r);
    core::linalg::axpy(P, w, O_all.matrix_view().row_ptr(i), g_comp.data());
  }

  std::vector<double> d_dense(P, 0.0);
  REQUIRE_TRUE(core::linalg::cholesky_solve_vec(F_eff.matrix_view(), g_comp.data(), d_dense.data(), 0.0) == 0,
               "Dense F_eff solve");
  std::vector<double> p_ref(P, 0.0);
  for (std::size_t j = 0; j < P; ++j)
    p_ref[j] = p0[j] - 0.05 * d_dense[j];

  const double ks_err = max_abs_diff(p_ks.data(), p_ref.data(), P);
  std::printf("  [K-SPRING Woodbury]     max_err vs dense P x P inverse + disjoint_grad: %.3e\n", ks_err);
  REQUIRE_TRUE(ks_err < 1.0e-12, "K-SPRING Woodbury + disjoint_grad mismatch vs dense P x P solve");
}

// =============================================================================
// Test 7: EK-SPRING Traps A, B (+/-1 Sign-Flip Invariance), C & Geodesic
// =============================================================================

void test_ekspring_traps_and_sign_invariance() {
  FiveBlockSyntheticWavefunction wf_a(false, 4242);
  FiveBlockSyntheticWavefunction wf_b(false, 4242);

  const std::size_t B = 16;
  const std::size_t r = 6;
  const std::size_t P = wf_a.num_params();
  core::PCG64 rng(999);
  core::Tensor<double> pos = init_electrons(wf_a.system(), B, 0.55, rng);
  std::vector<double> el_re(B);
  rng.fill_normal(el_re.data(), B, -7.3, 0.35);

  EkSpringConfig cfg;
  cfg.subsample_size = r;
  cfg.use_geodesic = true;
  cfg.geodesic_warmup_steps = 1;  // Active on step 1!

  std::vector<double> p0(P);
  wf_a.get_params(p0.data());

  EkSpringOptimizer opt_a(cfg, wf_a.param_blocks(), P, p0.data());
  EkSpringOptimizer opt_b(cfg, wf_b.param_blocks(), P, p0.data());

  // Step 0: populates `velocity` (`v_0`), `ekfac_diag_ema`, and eigenbases `(Q_A, Q_G)`:
  opt_a.step_wavefunction(wf_a, pos.matrix_view(), el_re.data(), nullptr, 101, 2);
  opt_b.step_wavefunction(wf_b, pos.matrix_view(), el_re.data(), nullptr, 101, 2);

  // Inject random +/-1 column sign flips into ALL Kronecker eigenbases of `opt_b`!
  for (std::size_t bi = 0; bi < wf_b.param_blocks().size(); ++bi) {
    opt_b.estimator().flip_eigenbasis_signs_for_test(bi, 0xCAFEBABEULL + bi);
  }

  // Step 1 (`eig_update_every == 25`, so step 1 uses the sign-flipped eigenbases AND runs cross-step geodesic!):
  const OptimizerStepStats st_a = opt_a.step_wavefunction(wf_a, pos.matrix_view(), el_re.data(), nullptr, 202, 2);
  const OptimizerStepStats st_b = opt_b.step_wavefunction(wf_b, pos.matrix_view(), el_re.data(), nullptr, 202, 2);
  REQUIRE_NEAR(st_a.step_norm, st_b.step_norm, 1.0e-13, "EK-SPRING Trap B step_norm invariance");

  std::vector<double> pa(P), pb(P);
  wf_a.get_params(pa.data());
  wf_b.get_params(pb.data());
  const double sign_flip_param_err = max_abs_diff(pa.data(), pb.data(), P);
  const double sign_flip_vel_err = max_abs_diff(opt_a.state().velocity.data(), opt_b.state().velocity.data(), P);
  std::printf("  [EK-SPRING Trap B]      +/-1 eigenvector sign-flip max_err: params=%.3e | vel=%.3e\n",
              sign_flip_param_err, sign_flip_vel_err);
  REQUIRE_TRUE(sign_flip_param_err < 1.0e-13 && sign_flip_vel_err < 1.0e-13,
               "EK-SPRING Trap B sign-flip invariance violated");
  REQUIRE_TRUE(st_a.rnc.accel_scale > 0.0, "EK-SPRING Challenge 2 cross-step geodesic executed");

  // Verify `MomentumGainMode::Calibrated`:
  //   `(A_r^T A_r + rho * (1 - mu) I) u_inf = (1 + rho * (1 - mu)) g_tilde`
  //   -> On whitened unit mode `sigma = 1`: `G(1) = 1.0` (`v_inf = M_k^{-1} g`),
  //   -> On null mode `sigma = 0` (`O_sub == 0`): `G(0) = (1 + rho*(1-mu)) / (rho*(1-mu)) = 1.025 / 0.025 = 41.0`!
  {
    EkSpringConfig gcfg = cfg;
    gcfg.alpha.alpha = 0.8;
    gcfg.use_ekfac = false;
    gcfg.use_pi_damping = false;
    gcfg.use_oos_trust_region = false;
    gcfg.momentum = {0.9, 0.9, 0};
    gcfg.momentum_gain_mode = MomentumGainMode::Calibrated;
    gcfg.trust_region_mode = TrustRegionMetric::None;
    gcfg.use_geodesic = false;
    gcfg.damping = {0.01, DampingMode::Fixed, 1e-5, 1e-1, 0.0, 10000.0, 1e-3, 0.95};
    EkSpringOptimizer gopt(gcfg, wf_a.param_blocks(), P);
    std::vector<double> th(P, 0.0), g_const(P, 0.25);
    core::Tensor<double> O_zero({4, P}, true);
    // Step 0 (`t == 0 => mu_0 == 0`): exact `((1 - alpha) M + alpha O^T O)^{-1} g = (1 / ((1 - 0.8) * 0.01)) * 0.25 =
    // 125.0`:
    gopt.step_from_subsample(th.data(), g_const.data(), O_zero.matrix_view(), core::ConstMatrixView{}, 16, true, 0.0,
                             0.0);
    REQUIRE_NEAR(gopt.state().velocity[0], 125.0, 1.0e-11, "EK-SPRING step 0 exact K-SPRING equivalence");

    for (int it = 1; it < 250; ++it) {
      gopt.step_from_subsample(th.data(), g_const.data(), O_zero.matrix_view(), core::ConstMatrixView{}, 16, false, 0.0,
                               0.0);
    }
    // Asymptotic stationary velocity on `sigma = 0` (`rho = 0.25, 1 - mu = 0.1`): `41.0 * (0.25 / 0.01) = 1025.0`!
    for (std::size_t j = 0; j < P; ++j) {
      REQUIRE_NEAR(gopt.state().velocity[j], 1025.0, 1.0e-7, "EK-SPRING calibrated stationary gain G(0)");
    }
  }

  // Verify EK-SPRING v2 upgrades:
  //   1. Trace-matched EKFAC block-trace preservation (`sum_{block} cal == sum_{block} kfac_diag`)
  //      and `dim <= 1` block exact KFAC fallback.
  //   2. 1D pi-adjusted cross-damping (`m_cross >= id_w`, strictly > id_w on Kronecker blocks).
  //   3. Out-of-sample empirical Fubini-Study trust region (`oos_fs_norm <= sqrt(nc) * oos_fs_scale`).
  {
    std::vector<double> kfac_diag(P, 0.0), m_cross(P, 0.0), ek_cal(P, 0.0);
    opt_a.estimator().extract_kfac_diag(kfac_diag.data());
    opt_a.estimator().compute_pi_damping_cross(kfac_diag.data(), 1.0e-3, m_cross.data());
    opt_a.estimator().calibrate_ekfac_diag(opt_a.state().ekfac_diag_ema.data(), kfac_diag.data(),
                                           EkfacMode::TraceMatched, ek_cal.data());
    bool saw_pi_gt_id = false;
    for (std::size_t j = 0; j < P; ++j) {
      REQUIRE_TRUE(m_cross[j] >= 1.0e-3 - 1.0e-15, "pi-damping cross term >= id_w");
      if (m_cross[j] > 1.0e-3 + 1.0e-9)
        saw_pi_gt_id = true;
    }
    REQUIRE_TRUE(saw_pi_gt_id, "pi-damping cross term must exceed id_w on Kronecker blocks");
    for (const auto& blk : wf_a.param_blocks()) {
      double tr_k = 0.0, tr_c = 0.0;
      for (std::size_t k = 0; k < blk.size; ++k) {
        tr_k += kfac_diag[blk.offset + k];
        tr_c += ek_cal[blk.offset + k];
      }
      if (tr_k > 1.0e-12) {
        REQUIRE_NEAR(tr_c, tr_k, 1.0e-11 * std::max(1.0, tr_k), "TraceMatched preserves block trace");
      }
    }

    EkSpringConfig oos_cfg;
    oos_cfg.subsample_size = r;
    oos_cfg.use_ekfac = true;
    oos_cfg.ekfac_mode = EkfacMode::TraceMatched;
    oos_cfg.use_pi_damping = true;
    oos_cfg.use_oos_trust_region = true;
    oos_cfg.oos_fs_scale = 0.25;
    oos_cfg.norm_anneal = {1.0e-4, 1.0e-4, 1};
    oos_cfg.lr = {1.0, 0.0, 10000.0};
    oos_cfg.use_geodesic = false;
    FiveBlockSyntheticWavefunction wf_oos(false, 4242);
    EkSpringOptimizer oos_opt(oos_cfg, wf_oos.param_blocks(), P, p0.data());
    const OptimizerStepStats oos_st =
        oos_opt.step_wavefunction(wf_oos, pos.matrix_view(), el_re.data(), nullptr, 303, 2);
    const double oos_lim = std::sqrt(1.0e-4) * oos_cfg.oos_fs_scale;
    REQUIRE_TRUE(std::isfinite(oos_st.oos_fs_norm) && oos_st.oos_fs_norm <= oos_lim + 1.0e-12,
                 "EK-SPRING v2 OOS FS trust region must bound oos_fs_norm");

    // Verify cold-start cov/eig warmup schedule, shock-proof adaptive damping, and binary
    // geodesic guard (rejection keeps full 1.0 * delta1 and never throttles buffer_scale).
    EkSpringConfig wcfg;
    REQUIRE_TRUE(wcfg.should_update_cov(0) && wcfg.should_update_cov(1) && wcfg.should_update_cov(49),
                 "EK-SPRING cov warmup updates every step for t < 50");
    REQUIRE_TRUE(!wcfg.should_update_cov(51) && wcfg.should_update_cov(55),
                 "EK-SPRING cov cadence returns to cov_update_every after warmup");
    REQUIRE_TRUE(wcfg.should_update_eig(0) && !wcfg.should_update_eig(1) && wcfg.should_update_eig(2) &&
                     wcfg.should_update_eig(4) && wcfg.should_update_eig(8) && wcfg.should_update_eig(16) &&
                     !wcfg.should_update_eig(17) && wcfg.should_update_eig(25),
                 "EK-SPRING eig warmup refreshes at 0,2,4,8,16,25 without touching t=1");

    REQUIRE_NEAR(wcfg.norm_anneal.nc_init, 1.0e-3, 1.0e-12,
                 "EK-SPRING default norm_anneal.nc_init must be universal 1e-3");
    REQUIRE_NEAR(wcfg.norm_anneal.nc_min, 1.0e-3, 1.0e-12, "EK-SPRING default norm_anneal.nc_min must be 1e-3");

    AdaptiveVarState avs;
    DampingConfig dcfg{1.0e-3, DampingMode::Adaptive, 5.0e-4, 100.0, 0.0, 10000.0, 1.0e-3, 0.95};
    (void)compute_damping(dcfg, 0, 0.0, 500.0, &avs);
    double d_after_shock = 0.0;
    for (int s = 1; s <= 15; ++s) {
      d_after_shock = compute_damping(dcfg, s, 0.0, 40.0, &avs);
    }
    REQUIRE_NEAR(d_after_shock, 1.0e-3, 1.0e-12, "Adaptive damping must not collapse during cold-start variance drop");
    double d_low_var = 0.0;
    for (int s = 16; s <= 220; ++s) {
      d_low_var = compute_damping(dcfg, s, 0.0, 1.5, &avs);
    }
    REQUIRE_NEAR(d_low_var, 1.0e-3, 1.0e-12,
                 "Adaptive damping must track lower envelope and stay at cfg.damping even when var < 5");
    double d_rebound = 0.0;
    for (int s = 221; s <= 320; ++s) {
      d_rebound = compute_damping(dcfg, s, 0.0, 6.0, &avs);
    }
    REQUIRE_TRUE(d_rebound > 1.9e-3 && d_rebound < 2.05e-3,
                 "Adaptive damping must brake by ~sqrt(ema/ref) on variance rebound (1.5 -> 6.0)");

    // Scale invariance: 150x smaller system variance (0.01 -> 0.04) must produce identical braking!
    AdaptiveVarState avs_small;
    (void)compute_damping(dcfg, 0, 0.0, 1.0, &avs_small);
    for (int s = 1; s <= 220; ++s)
      (void)compute_damping(dcfg, s, 0.0, 0.01, &avs_small);
    double d_small_rebound = 0.0;
    for (int s = 221; s <= 320; ++s)
      d_small_rebound = compute_damping(dcfg, s, 0.0, 0.04, &avs_small);
    REQUIRE_NEAR(d_small_rebound, d_rebound, 2.0e-5,
                 "Adaptive lower-envelope braking must be scale-invariant across system sizes");

    // Verify `MomentumGainMode::UnitEma` gives exact unit stationary gain G(0) = 1.0 on ker(A_r)!
    {
      EkSpringConfig ucfg = cfg;
      ucfg.alpha.alpha = 0.2;
      ucfg.use_ekfac = false;
      ucfg.use_pi_damping = false;
      ucfg.use_oos_trust_region = false;
      ucfg.momentum = {0.9, 0.9, 0};
      ucfg.momentum_gain_mode = MomentumGainMode::UnitEma;
      ucfg.trust_region_mode = TrustRegionMetric::None;
      ucfg.use_geodesic = false;
      ucfg.damping = {0.01, DampingMode::Fixed, 1e-5, 1e-1, 0.0, 10000.0, 1e-3, 0.95};
      EkSpringOptimizer uopt(ucfg, wf_a.param_blocks(), P);
      std::vector<double> th(P, 0.0), g_const(P, 0.25);
      core::Tensor<double> O_zero({4, P}, true);
      for (int it = 0; it < 200; ++it) {
        uopt.step_from_subsample(th.data(), g_const.data(), O_zero.matrix_view(), core::ConstMatrixView{}, 16, it == 0,
                                 0.0, 0.0);
      }
      // Stationary velocity on ker(A_r) (`O_sub == 0`): exact `M^{-1} g = 0.25 / 0.01 = 25.0`!
      REQUIRE_NEAR(uopt.state().velocity[0], 25.0, 1.0e-7, "EK-SPRING UnitEma exact unit gain G(0)=1");
    }

    // Force geodesic guard rejection (tight max_defect) and verify delta1 is NOT shrunk!
    EkSpringConfig rcfg = cfg;
    rcfg.geodesic_warmup_steps = 1;
    rcfg.geodesic_guard.max_defect = 1.0e-12;  // Guaranteed rejection
    EkSpringConfig ncfg = rcfg;
    ncfg.use_geodesic = false;
    FiveBlockSyntheticWavefunction wf_rej(false, 4242), wf_nogeo(false, 4242);
    EkSpringOptimizer opt_rej(rcfg, wf_rej.param_blocks(), P, p0.data());
    EkSpringOptimizer opt_nogeo(ncfg, wf_nogeo.param_blocks(), P, p0.data());
    opt_rej.step_wavefunction(wf_rej, pos.matrix_view(), el_re.data(), nullptr, 101, 2);
    opt_nogeo.step_wavefunction(wf_nogeo, pos.matrix_view(), el_re.data(), nullptr, 101, 2);
    const OptimizerStepStats st_rej =
        opt_rej.step_wavefunction(wf_rej, pos.matrix_view(), el_re.data(), nullptr, 202, 2);
    const OptimizerStepStats st_nogeo =
        opt_nogeo.step_wavefunction(wf_nogeo, pos.matrix_view(), el_re.data(), nullptr, 202, 2);
    REQUIRE_NEAR(st_rej.rnc.step_fraction, 1.0, 1.0e-15, "Binary geodesic rejection keeps step_fraction=1");
    REQUIRE_NEAR(st_rej.rnc.accel_scale, 0.0, 1.0e-15, "Binary geodesic rejection zeroes accel_scale");
    REQUIRE_NEAR(st_rej.buffer_scale, st_nogeo.buffer_scale, 1.0e-15,
                 "Binary geodesic rejection must not throttle momentum buffer_scale");
    std::vector<double> p_rej(P), p_nogeo(P);
    wf_rej.get_params(p_rej.data());
    wf_nogeo.get_params(p_nogeo.data());
    REQUIRE_TRUE(max_abs_diff(p_rej.data(), p_nogeo.data(), P) < 1.0e-14,
                 "Binary geodesic rejection must apply exact full first-order step delta1");
  }

  // Verify O1 (`center_diag`) & O2 (`EkfacMode::CenteredShrink`, `centered_shrink_tau`) defaults & math:
  {
    KfacConfig def_kc;
    EkSpringConfig def_ek;
    REQUIRE_TRUE(!def_kc.center_diag && !def_ek.center_diag && def_ek.ekfac_mode == EkfacMode::TraceMatched &&
                     std::abs(def_ek.centered_shrink_tau - 0.15) < 1e-12,
                 "Optimizer O1/O2 defaults preserve strict legacy behavior");

    // 5-block layout with non-zero-mean diagonal scores:
    std::vector<ParamBlockMeta> blks(5);
    blks[0] = {"rep_dense", 0, 56, 6, 8, 2, true, 48, true, ParamBlockType::RepeatedDenseKronecker, {6, 8}};
    blks[1] = {"scale_shift", 56, 16, 16, 1, 2, false, 0, false, ParamBlockType::ScaleShiftDiagonal, {16}};
    blks[2] = {"dense_nobias", 72, 96, 12, 8, 1, false, 0, true, ParamBlockType::DenseKronecker, {12, 8}};
    blks[3] = {"qmc_env", 168, 72, 3, 12, 2, false, 0, false, ParamBlockType::QmcBlockedDense, {3, 3, 2, 4}};
    blks[4] = {"jastrow_diag", 240, 10, 10, 1, 1, false, 0, false, ParamBlockType::Diagonal, {10}};
    const std::size_t P5 = 256, B5 = 32;
    core::PCG64 r5(20261215ULL);
    core::Tensor<double> X0({B5 * 2, 6}, false), dY0({B5 * 2, 8}, false);
    core::Tensor<double> X2({B5, 12}, false), dY2({B5, 8}, false);
    core::Tensor<double> ae0({B5 * 2, 3}, false), du0({B5 * 2, 12}, false);
    core::Tensor<double> ae1({B5 * 2, 3}, false), du1({B5 * 2, 12}, false);
    core::Tensor<double> d_ss({B5, 16}, false), d_jd({B5, 10}, false);
    r5.fill_normal(X0.data(), X0.size(), 0.2, 0.5);
    r5.fill_normal(dY0.data(), dY0.size(), 0.1, 0.3);
    r5.fill_normal(X2.data(), X2.size(), -0.1, 0.5);
    r5.fill_normal(dY2.data(), dY2.size(), 0.0, 0.3);
    r5.fill_normal(ae0.data(), ae0.size(), 0.0, 0.6);
    r5.fill_normal(du0.data(), du0.size(), 0.0, 0.2);
    r5.fill_normal(ae1.data(), ae1.size(), 0.0, 0.6);
    r5.fill_normal(du1.data(), du1.size(), 0.0, 0.2);
    r5.fill_normal(d_ss.data(), d_ss.size(), 2.5, 0.25);   // large non-zero mean
    r5.fill_normal(d_jd.data(), d_jd.size(), -1.8, 0.20);  // large non-zero mean

    KfacCurvatureEstimator est_unc(blks, P5), est_cen(blks, P5);
    est_unc.begin_batch();
    est_cen.begin_batch();
    for (std::size_t b = 0; b < B5; ++b) {
      for (auto* e : {&est_unc, &est_cen}) {
        e->accumulate_dense(0, X0.matrix_view().row_slice(2 * b, 2), true, dY0.matrix_view().row_slice(2 * b, 2));
        e->accumulate_diagonal(1, d_ss.matrix_view().row_ptr(b), nullptr, 16);
        e->accumulate_dense(2, X2.matrix_view().row_slice(b, 1), false, dY2.matrix_view().row_slice(b, 1));
        e->accumulate_qmc_blocked_dense(3, 0, ae0.matrix_view().row_slice(2 * b, 2),
                                        du0.matrix_view().row_slice(2 * b, 2));
        e->accumulate_qmc_blocked_dense(3, 1, ae1.matrix_view().row_slice(2 * b, 2),
                                        du1.matrix_view().row_slice(2 * b, 2));
        e->accumulate_diagonal(4, d_jd.matrix_view().row_ptr(b), nullptr, 10);
      }
    }
    est_unc.finalize_batch_and_update_ema(B5, 0.95, /*center_diag=*/false);
    est_cen.finalize_batch_and_update_ema(B5, 0.95, /*center_diag=*/true);
    REQUIRE_TRUE(!est_unc.has_centered_diag() && est_cen.has_centered_diag(),
                 "has_centered_diag tracks center_diag flag");
    // Check exact `unc - cen == 2 * mean^2` on Diagonal & ScaleShift blocks:
    for (std::size_t i = 0; i < 16; ++i) {
      double mu = 0.0;
      for (std::size_t b = 0; b < B5; ++b)
        mu += d_ss(b, i);
      mu /= static_cast<double>(B5);
      const double diff = est_unc.factor_diag(1).data()[i] - est_cen.factor_diag(1).data()[i];
      REQUIRE_NEAR(diff, 2.0 * mu * mu, 1e-12, "ScaleShift center_diag subtracts exact 2*E[O]^2");
    }
    for (std::size_t i = 0; i < 10; ++i) {
      double mu = 0.0;
      for (std::size_t b = 0; b < B5; ++b)
        mu += d_jd(b, i);
      mu /= static_cast<double>(B5);
      const double diff = est_unc.factor_diag(4).data()[i] - est_cen.factor_diag(4).data()[i];
      REQUIRE_NEAR(diff, 2.0 * mu * mu, 1e-12, "Diagonal center_diag subtracts exact 2*E[O]^2");
    }

    est_unc.update_eigenbases();
    est_cen.update_eigenbases();
    std::vector<double> kd_unc(P5), kd_cen(P5), ek_hat(P5);
    est_unc.extract_kfac_diag(kd_unc.data());
    est_cen.extract_kfac_diag(kd_cen.data());
    for (std::size_t j = 0; j < P5; ++j) {
      ek_hat[j] = 0.05 + 0.02 * static_cast<double>((j * 17) % 13);
    }

    const double tau = 0.15;
    std::vector<double> cal_unc(P5), cal_cen(P5);
    est_unc.calibrate_ekfac_diag(ek_hat.data(), kd_unc.data(), EkfacMode::CenteredShrink, cal_unc.data(), tau);
    est_cen.calibrate_ekfac_diag(ek_hat.data(), kd_cen.data(), EkfacMode::CenteredShrink, cal_cen.data(), tau);

    // Kronecker blocks preserve `tr(cal) == tr(ek_hat)`; diagonal blocks keep `ek_hat` (uncentered)
    // or blend `0.5*ek_hat + 0.5*(0.5*kf)` (centered); uncovered tail keeps `ek_hat`:
    for (const auto& m : blks) {
      const bool is_kron =
          (m.kfac_type == ParamBlockType::DenseKronecker || m.kfac_type == ParamBlockType::RepeatedDenseKronecker ||
           m.kfac_type == ParamBlockType::QmcBlockedDense);
      if (is_kron) {
        double tr_e = 0.0, tr_cu = 0.0, tr_cc = 0.0;
        for (std::size_t k = 0; k < m.size; ++k) {
          tr_e += ek_hat[m.offset + k];
          tr_cu += cal_unc[m.offset + k];
          tr_cc += cal_cen[m.offset + k];
        }
        REQUIRE_NEAR(tr_cu, tr_e, 1e-12 * std::max(1.0, tr_e), "CenteredShrink preserves Kronecker tr_E");
        REQUIRE_NEAR(tr_cc, tr_e, 1e-12 * std::max(1.0, tr_e), "CenteredShrink preserves Kronecker tr_E (cen)");
      } else {
        for (std::size_t k = 0; k < m.size; ++k) {
          const std::size_t idx = m.offset + k;
          REQUIRE_NEAR(cal_unc[idx], ek_hat[idx], 1e-15, "CenteredShrink uncentered diag keeps ek_hat");
          const double expected_cen = 0.5 * ek_hat[idx] + 0.5 * (0.5 * kd_cen[idx]);
          REQUIRE_NEAR(cal_cen[idx], expected_cen, 1e-14, "CenteredShrink centered diag blends 0.5*ek + 0.25*kf");
        }
      }
    }
    for (std::size_t j = 250; j < P5; ++j) {
      REQUIRE_NEAR(cal_unc[j], ek_hat[j], 1e-15, "Uncovered params keep ek_hat");
      REQUIRE_NEAR(cal_cen[j], ek_hat[j], 1e-15, "Uncovered params keep ek_hat (cen)");
    }

    // Verify centered pi-damping rescales Kronecker excess cross term by `sqrt(tr_E / tr_K)`:
    const double id_w = 1e-3;
    std::vector<double> mc_raw(P5), mc_cen(P5);
    est_cen.compute_pi_damping_cross(kd_cen.data(), id_w, mc_raw.data(), false);
    est_cen.compute_pi_damping_cross(kd_cen.data(), id_w, mc_cen.data(), true);
    for (const auto& m : blks) {
      const bool is_kron =
          (m.kfac_type == ParamBlockType::DenseKronecker || m.kfac_type == ParamBlockType::RepeatedDenseKronecker ||
           m.kfac_type == ParamBlockType::QmcBlockedDense);
      double tr_k = 0.0, tr_e = 0.0;
      for (std::size_t k = 0; k < m.size; ++k) {
        tr_k += kd_cen[m.offset + k];
        tr_e += ek_hat[m.offset + k];
      }
      const double scale = is_kron ? std::sqrt(tr_e / tr_k) : 1.0;
      for (std::size_t k = 0; k < m.size; ++k) {
        const std::size_t idx = m.offset + k;
        const double expected = scale * std::max(mc_raw[idx] - id_w, 0.0) + id_w;
        REQUIRE_NEAR(mc_cen[idx], expected, 1e-13 * std::max(1.0, expected),
                     "CenteredShrink pi-damping cross rescaling exact");
      }
    }
  }
}

// =============================================================================
// Test 8: Config Presets, JSON/CLI, `init_electrons`, `.npz` Checkpointer & Stats
// =============================================================================

void test_config_checkpoint_and_stats() {
  // 8a. Verify all 19 named presets build & validate cleanly:
  const std::vector<std::string> names = {
      "atom",
      "diatomic",
      "ch4",
      "nh3",
      "c2h4",
      "hcl",
      "h4",
      "hn",
      "organic",
      "heg",
      "li_excited",
      "li_wqmc",
      "excited/presets",
      "excited/atoms",
      "excited/carbon_dimer",
      "excited/twisted_ethylene",
      "excited/double_excitation",
      "excited/benzene",
      "excited/oscillator",
  };
  for (const auto& nm : names) {
    FermiNetConfig c = presets::make_by_name(nm);
    c.validate(4);
  }

  // 8b. JSON round-trip + CLI dotted-key overrides:
  FermiNetConfig cfg = presets::make_ch4();
  REQUIRE_TRUE(cfg.network.nodusformer.heads_dim == 64 && cfg.network.nodusformer.qk_dim == 64 &&
                   cfg.network.nodusformer.lowrank_rank == 32 && cfg.network.nodusformer.attn_mode == "dense_v" &&
                   !cfg.network.nodusformer.dense_steps.has_value() &&
                   cfg.network.nodusformer.pair_rbf_profile == "legacy" && !cfg.network.nodusformer.use_l0_residual &&
                   !cfg.network.nodusformer.use_mb_jastrow && cfg.network.nodusformer.mb_jastrow_hidden_dim == 48 &&
                   !cfg.optim.kfac.center_diag && !cfg.optim.ekspring.center_diag &&
                   cfg.optim.ekspring.ekfac_mode == EkfacMode::TraceMatched &&
                   std::abs(cfg.optim.ekspring.centered_shrink_tau - 0.15) < 1e-12 &&
                   cfg.pretrain.optimizer == "adam" && std::abs(cfg.pretrain.lr - 3.0e-4) < 1e-12,
               "NodusFormer v2 & optimizer/pretrain defaults preserve strict legacy behavior");
  REQUIRE_TRUE(std::abs(cfg.optim.lr.delay - 100000.0) < 1e-12 &&
                   std::abs(cfg.optim.kfac.lr.delay - 100000.0) < 1e-12 &&
                   std::abs(cfg.optim.spring.lr.delay - 100000.0) < 1e-12 &&
                   std::abs(cfg.optim.kspring.lr.delay - 100000.0) < 1e-12 &&
                   std::abs(cfg.optim.ekspring.lr.delay - 100000.0) < 1e-12,
               "Default optim.lr.delay=100000 synced across optimizers");
  for (const std::string value : {"[]", "null", "[1]"}) {
    cfg.apply_cli_override("network.nodusformer.dense_steps=" + value);
    const auto roundtrip = FermiNetConfig::from_json(cfg.to_json());
    REQUIRE_TRUE(roundtrip.network.nodusformer.dense_steps == cfg.network.nodusformer.dense_steps,
                 "dense step schedule round-trip");
    REQUIRE_TRUE(roundtrip.network.nodusformer.dense_steps.has_value() == (value != "null"),
                 "automatic and explicit dense steps remain distinguishable");
  }
  cfg.apply_cli_override("--config.optim.optimizer=spring");
  cfg.apply_cli_override("--config.optim.spring.rnc_order=3");
  cfg.apply_cli_override("--config.optim.ekspring.ekfac_mode=floor_kfac");
  cfg.apply_cli_override("--config.optim.ekspring.oos_fs_scale=1.8");
  cfg.apply_cli_override("--config.mcmc.kernel=unr_ghmc");
  cfg.apply_cli_override("--config.mcmc.momentum_persistence=0.72");
  cfg.apply_cli_override("--config.mcmc.metric_drift=true");
  cfg.apply_cli_override("--config.batch_size=512");
  const std::string js = cfg.to_json();
  const FermiNetConfig cfg2 = FermiNetConfig::from_json(js);
  REQUIRE_TRUE(cfg2.batch_size == 512 && cfg2.optim.optimizer == "spring" && cfg2.optim.spring.rnc.order == 3 &&
                   cfg2.optim.ekspring.ekfac_mode == EkfacMode::FloorKfac &&
                   std::abs(cfg2.optim.ekspring.oos_fs_scale - 1.8) < 1e-12 && cfg2.mcmc.kernel == "unr_ghmc" &&
                   std::abs(cfg2.mcmc.momentum_persistence - 0.72) < 1e-12 && cfg2.mcmc.metric_drift &&
                   cfg2.system.molecule.size() == 5,
               "FermiNetConfig JSON round-trip");

  FermiNetConfig lapnet = presets::make_ch4();
  lapnet.network.network_type = "LapNet";
  lapnet.network.lapnet.num_heads = 3;
  REQUIRE_TRUE(FermiNetConfig::from_json(lapnet.to_json()).network.lapnet.num_heads == 3,
               "Preserve mixed-case LapNet settings in JSON");
  lapnet.network.lapnet.num_heads = 0;
  bool rejected = false;
  try {
    lapnet.validate(1);
  } catch (const std::invalid_argument&) {
    rejected = true;
  }
  REQUIRE_TRUE(rejected, "Validate mixed-case LapNet dimensions");

  // 8b-1. NodusFormer v2 + O1/O2 optimizer + pretrain CLI/JSON round-trip & validation:
  {
    FermiNetConfig v2 = presets::make_ch4();
    presets::apply_nodusformer_preset(v2);
    v2.apply_cli_override("--config.network.nodusformer.pair_rbf_profile=CORE_RESOLVED");
    v2.apply_cli_override("--config.network.nodusformer.use_l0_residual=true");
    v2.apply_cli_override("--config.network.nodusformer.use_mb_jastrow=true");
    v2.apply_cli_override("--config.network.nodusformer.mb_jastrow_hidden_dim=64");
    v2.apply_cli_override("--config.optim.optimizer=ekspring");
    v2.apply_cli_override("--config.optim.kfac.center_diag=true");
    v2.apply_cli_override("--config.optim.ekspring.ekfac_mode=centered_shrink");
    v2.apply_cli_override("--config.optim.ekspring.centered_shrink_tau=0.25");
    v2.apply_cli_override("--config.optim.ekspring.center_diag=true");
    v2.apply_cli_override("--config.pretrain.optimizer=lamb");
    v2.apply_cli_override("--config.pretrain.lr=2e-3");
    v2.validate(1);
    const FermiNetConfig v2_rt = FermiNetConfig::from_json(v2.to_json());
    v2_rt.validate(1);
    REQUIRE_TRUE(
        v2_rt.network.nodusformer.pair_rbf_profile == "core_resolved" && v2_rt.network.nodusformer.use_l0_residual &&
            v2_rt.network.nodusformer.use_mb_jastrow && v2_rt.network.nodusformer.mb_jastrow_hidden_dim == 64 &&
            v2_rt.optim.kfac.center_diag && v2_rt.optim.ekspring.ekfac_mode == EkfacMode::CenteredShrink &&
            std::abs(v2_rt.optim.ekspring.centered_shrink_tau - 0.25) < 1e-12 && v2_rt.optim.ekspring.center_diag &&
            v2_rt.pretrain.optimizer == "lamb" && std::abs(v2_rt.pretrain.lr - 2e-3) < 1e-12,
        "NodusFormer v2 + O1/O2 + pretrain JSON round-trip");

    auto expect_bad = [&](FermiNetConfig bad, const char* msg) {
      bool threw = false;
      try {
        bad.validate(1);
      } catch (const std::invalid_argument&) {
        threw = true;
      }
      REQUIRE_TRUE(threw, msg);
    };
    {
      auto b = v2_rt;
      b.network.nodusformer.pair_rbf_profile = "bad";
      expect_bad(b, "invalid pair_rbf_profile");
    }
    {
      auto b = v2_rt;
      b.network.nodusformer.mb_jastrow_hidden_dim = 0;
      expect_bad(b, "mb_jastrow_hidden_dim < 1");
    }
    {
      auto b = v2_rt;
      b.optim.ekspring.centered_shrink_tau = -0.1;
      expect_bad(b, "centered_shrink_tau < 0");
    }
    {
      auto b = v2_rt;
      b.optim.ekspring.centered_shrink_tau = 1.2;
      expect_bad(b, "centered_shrink_tau > 1");
    }
    {
      auto b = v2_rt;
      b.pretrain.optimizer = "sgd";
      expect_bad(b, "invalid pretrain.optimizer");
    }
    {
      auto b = v2_rt;
      b.pretrain.lr = 0.0;
      expect_bad(b, "pretrain.lr <= 0");
    }
  }

  // 8b-2. Compact NodusFormer profile keeps the legacy preset unchanged while
  // reducing dense Jet cost and enabling physics-informed initialization.
  {
    FermiNetConfig compact = presets::make_ch4();
    presets::apply_nodusformer_compact_preset(compact);
    const auto& nf = compact.network.nodusformer;
    REQUIRE_TRUE(compact.network.network_type == "nodusformer" && nf.heads_dim == 16 && nf.qk_dim == 8 &&
                     nf.lowrank_rank == 16 && nf.attn_mode == "dense_q" && nf.dense_steps.has_value() &&
                     *nf.dense_steps == std::vector<int>({1, 3}) && nf.use_l0_residual && nf.use_mb_jastrow &&
                     nf.normalize_envelope_pi && nf.normalize_lowrank_heads && nf.zora_envelope_init &&
                     compact.pretrain.optimizer == "lamb",
                 "apply_nodusformer_compact_preset defaults");
    compact.validate(1);

    auto expect_bad_nodus = [&](FermiNetConfig bad, const char* msg) {
      bool threw = false;
      try {
        bad.validate(1);
      } catch (const std::invalid_argument&) {
        threw = true;
      }
      REQUIRE_TRUE(threw, msg);
    };
    {
      auto b = compact;
      b.network.nodusformer.embed_dim = 0;
      expect_bad_nodus(b, "NodusFormer embed_dim < 1");
    }
    {
      auto b = compact;
      b.network.nodusformer.mlp_hidden_dims = {0};
      expect_bad_nodus(b, "NodusFormer MLP width < 1");
    }
    {
      auto b = compact;
      b.network.nodusformer.pair_jastrow_r0 = std::numeric_limits<double>::quiet_NaN();
      expect_bad_nodus(b, "NodusFormer non-finite pair_jastrow_r0");
    }
    {
      auto b = compact;
      b.network.nodusformer.pair_jastrow_scale = std::numeric_limits<double>::infinity();
      expect_bad_nodus(b, "NodusFormer non-finite pair_jastrow_scale");
    }
  }

  // 8b-2b. Thin-1e / fat-many-body NodusFormer v2 S1 & S2 architecture presets:
  {
    FermiNetConfig s1 = presets::make_benzene(0);
    s1.optim.optimizer = "lifecycle_ekspring";
    s1.mcmc.kernel = "unr_ghmc";
    s1.batch_size = 4096;
    presets::apply_nodusformer_s1_preset(s1);
    s1.validate(1);
    const auto& nf1 = s1.network.nodusformer;
    REQUIRE_TRUE(s1.network.network_type == "nodusformer" && s1.network.determinants == 16 && s1.network.full_det &&
                     s1.network.bias_orbitals && s1.network.rescale_inputs && s1.network.envelope == "isotropic" &&
                     s1.network.jastrow == "simple_ee" && nf1.num_layers == 4 && nf1.embed_dim == 48 &&
                     nf1.mlp_hidden_dims == std::vector<int>({48}) && nf1.num_heads == 4 && nf1.heads_dim == 16 &&
                     nf1.qk_dim == 16 && nf1.lowrank_rank == 32 && nf1.dense_steps.has_value() &&
                     *nf1.dense_steps == std::vector<int>({1, 2, 3}) && nf1.attn_mode == "dense_v" &&
                     nf1.use_attn_out_proj && !nf1.use_det_weights && std::abs(nf1.envelope_sigma_min - 0.05) < 1e-12 &&
                     nf1.use_neural_pair_jastrow && nf1.pair_jastrow_ctx_dim == 16 &&
                     nf1.pair_jastrow_hidden_dim == 48 && std::abs(nf1.pair_jastrow_scale - 0.5) < 1e-12 &&
                     nf1.pair_rbf_profile == "core_resolved" && nf1.use_l0_residual && nf1.use_mb_jastrow &&
                     nf1.mb_jastrow_hidden_dim == 48 && s1.optim.optimizer == "lifecycle_ekspring" &&
                     s1.mcmc.kernel == "unr_ghmc" && s1.batch_size == 4096,
                 "apply_nodusformer_s1_preset fields and non-network preservation");
    const FermiNetConfig s1_rt = FermiNetConfig::from_json(s1.to_json());
    s1_rt.validate(1);
    REQUIRE_TRUE(s1_rt.to_json() == s1.to_json(), "S1 preset JSON round-trip");

    // Applying S2 on top of compact must reset stale compact-only runtime flags.
    FermiNetConfig s2 = presets::make_ch4();
    presets::apply_nodusformer_compact_preset(s2);
    presets::apply_nodusformer_s2_preset(s2);
    s2.validate(1);
    const auto& nf2 = s2.network.nodusformer;
    REQUIRE_TRUE(s2.network.determinants == 24 && nf2.embed_dim == 64 &&
                     nf2.mlp_hidden_dims == std::vector<int>({64}) && nf2.num_heads == 4 && nf2.heads_dim == 24 &&
                     nf2.qk_dim == 16 && nf2.lowrank_rank == 32 && nf2.attn_mode == "dense_v" &&
                     nf2.use_attn_out_proj && nf2.pair_jastrow_hidden_dim == 48 && nf2.mb_jastrow_hidden_dim == 48 &&
                     !nf2.normalize_envelope_pi && !nf2.normalize_lowrank_heads && !nf2.zora_envelope_init,
                 "apply_nodusformer_s2_preset fields and clean reset");

    // Tier dispatcher, aliases, hyphen/case normalization, and wide/hybrid variants.
    FermiNetConfig alias_s1 = presets::make_benzene(0);
    alias_s1.optim.optimizer = s1.optim.optimizer;
    alias_s1.mcmc.kernel = s1.mcmc.kernel;
    alias_s1.batch_size = s1.batch_size;
    presets::apply_nodusformer_tier_preset(alias_s1, "NodusFormer-S1_dv64");
    REQUIRE_TRUE(alias_s1.to_json() == s1.to_json(), "S1 tier alias normalization");

    FermiNetConfig s1_hyb = presets::make_ch4();
    presets::apply_nodusformer_tier_preset(s1_hyb, "s1-hybrid");
    s1_hyb.validate(1);
    REQUIRE_TRUE(s1_hyb.network.nodusformer.attn_mode == "hybrid" && s1_hyb.network.nodusformer.embed_dim == 48 &&
                     s1_hyb.network.nodusformer.heads_dim == 16,
                 "s1_hybrid tier preset");

    FermiNetConfig s2_hyb = presets::make_ch4();
    presets::apply_nodusformer_tier_preset(s2_hyb, "s2_hyb96");
    s2_hyb.validate(1);
    REQUIRE_TRUE(s2_hyb.network.nodusformer.attn_mode == "hybrid" && s2_hyb.network.determinants == 24 &&
                     s2_hyb.network.nodusformer.heads_dim == 24,
                 "s2_hybrid tier preset");

    FermiNetConfig s2_w = presets::make_ch4();
    presets::apply_nodusformer_tier_preset(s2_w, "s2-wide");
    s2_w.validate(1);
    REQUIRE_TRUE(s2_w.network.determinants == 24 && s2_w.network.nodusformer.embed_dim == 64 &&
                     s2_w.network.nodusformer.heads_dim == 32 && s2_w.network.nodusformer.attn_mode == "dense_v" &&
                     s2_w.network.nodusformer.pair_jastrow_hidden_dim == 64 &&
                     s2_w.network.nodusformer.mb_jastrow_hidden_dim == 64,
                 "s2_wide tier preset");

    FermiNetConfig s2_wh = presets::make_ch4();
    presets::apply_nodusformer_tier_preset(s2_wh, "S2_HYB128");
    s2_wh.validate(1);
    REQUIRE_TRUE(s2_wh.network.nodusformer.attn_mode == "hybrid" && s2_wh.network.nodusformer.heads_dim == 32 &&
                     s2_wh.network.nodusformer.mb_jastrow_hidden_dim == 64,
                 "s2_wide_hybrid tier preset");

    bool threw_tier = false;
    try {
      presets::apply_nodusformer_tier_preset(s2_wh, "s99_unknown");
    } catch (const std::invalid_argument&) {
      threw_tier = true;
    }
    REQUIRE_TRUE(threw_tier, "unknown NodusFormer tier preset rejected");
  }

  // 8b-3. FiR-NodusFormer preset, dense_steps null vs [], JSON round-trip & validation:
  {
    FermiNetConfig fir = presets::make_ch4();
    presets::apply_fir_nodusformer_preset(fir);
    REQUIRE_TRUE(fir.network.network_type == "fir_nodusformer" && fir.network.full_det && fir.network.rescale_inputs &&
                     fir.network.jastrow == "simple_ee",
                 "apply_fir_nodusformer_preset defaults");
    fir.validate(1);

    for (const std::string value : {"[]", "null", "[1, 3]"}) {
      fir.apply_cli_override("network.fir_nodusformer.dense_steps=" + value);
      const auto rt = FermiNetConfig::from_json(fir.to_json());
      REQUIRE_TRUE(rt.network.fir_nodusformer.dense_steps == fir.network.fir_nodusformer.dense_steps,
                   "FiR-NodusFormer dense_steps round-trip");
      REQUIRE_TRUE(rt.network.fir_nodusformer.dense_steps.has_value() == (value != "null"),
                   "FiR-NodusFormer auto (null) vs explicit ([]) dense_steps distinguishable");
    }

    fir.apply_cli_override("--config.network.fir_nodusformer.ee_cutoff=4.5");
    fir.apply_cli_override("--config.network.fir_nodusformer.en_cutoff=15.0");
    fir.apply_cli_override("--config.network.fir_nodusformer.envelope_cutoff=12.0");
    fir.apply_cli_override("--config.network.fir_nodusformer.jastrow_cutoff=6.0");
    fir.apply_cli_override("--config.network.fir_nodusformer.max_ee_neighbors=32");
    fir.apply_cli_override("--config.network.fir_nodusformer.max_en_neighbors=16");
    fir.apply_cli_override("--config.network.fir_nodusformer.use_register_jastrow=true");
    fir.apply_cli_override("--config.network.fir_nodusformer.num_registers=8");
    fir.apply_cli_override("--config.network.fir_nodusformer.register_dim=12");
    fir.apply_cli_override("--config.network.fir_nodusformer.register_mlp_dim=64");
    fir.apply_cli_override("--config.network.fir_nodusformer.mlp_hidden_dims=[128, 128]");
    fir.validate(1);
    const FermiNetConfig fir_rt = FermiNetConfig::from_json(fir.to_json());
    REQUIRE_NEAR(fir_rt.network.fir_nodusformer.ee_cutoff, 4.5, 1e-12, "fir ee_cutoff round-trip");
    REQUIRE_NEAR(fir_rt.network.fir_nodusformer.en_cutoff, 15.0, 1e-12, "fir en_cutoff round-trip");
    REQUIRE_NEAR(fir_rt.network.fir_nodusformer.envelope_cutoff, 12.0, 1e-12, "fir envelope_cutoff round-trip");
    REQUIRE_NEAR(fir_rt.network.fir_nodusformer.jastrow_cutoff, 6.0, 1e-12, "fir jastrow_cutoff round-trip");
    REQUIRE_TRUE(fir_rt.network.fir_nodusformer.max_ee_neighbors == 32 &&
                     fir_rt.network.fir_nodusformer.max_en_neighbors == 16 &&
                     fir_rt.network.fir_nodusformer.use_register_jastrow &&
                     fir_rt.network.fir_nodusformer.num_registers == 8 &&
                     fir_rt.network.fir_nodusformer.register_dim == 12 &&
                     fir_rt.network.fir_nodusformer.register_mlp_dim == 64 &&
                     fir_rt.network.fir_nodusformer.mlp_hidden_dims == std::vector<int>({128, 128}),
                 "FiR-NodusFormer fields JSON round-trip");

    // Non-positive en/envelope/jastrow cutoffs disable/inherit cleanly, and 0 neighbor caps are valid:
    {
      FermiNetConfig ok = fir_rt;
      ok.network.network_type = "FiR_NodusFormer";
      ok.network.fir_nodusformer.en_cutoff = 0.0;
      ok.network.fir_nodusformer.envelope_cutoff = -1.0;
      ok.network.fir_nodusformer.jastrow_cutoff = 0.0;
      ok.network.fir_nodusformer.max_ee_neighbors = 0;
      ok.network.fir_nodusformer.max_en_neighbors = 0;
      ok.network.fir_nodusformer.use_register_jastrow = false;
      ok.network.fir_nodusformer.num_registers = 0;
      ok.validate(1);
      ok.network.network_type = "fire_nodusformer";
      ok.validate(1);
    }

    auto expect_invalid = [&](const FermiNetConfig& bad, const char* msg) {
      bool threw = false;
      try {
        bad.validate(1);
      } catch (const std::invalid_argument&) {
        threw = true;
      }
      REQUIRE_TRUE(threw, msg);
    };

    {
      FermiNetConfig bad = fir_rt;
      bad.network.fir_nodusformer.ee_cutoff = 0.0;
      expect_invalid(bad, "FiR-NodusFormer must reject ee_cutoff == 0");
    }
    {
      FermiNetConfig bad = fir_rt;
      bad.network.fir_nodusformer.ee_cutoff = -1.0;
      expect_invalid(bad, "FiR-NodusFormer must reject ee_cutoff < 0");
    }
    {
      FermiNetConfig bad = fir_rt;
      bad.network.fir_nodusformer.ee_cutoff = std::numeric_limits<double>::quiet_NaN();
      expect_invalid(bad, "FiR-NodusFormer must reject NaN ee_cutoff");
    }
    {
      FermiNetConfig bad = fir_rt;
      bad.network.fir_nodusformer.en_cutoff = std::numeric_limits<double>::infinity();
      expect_invalid(bad, "FiR-NodusFormer must reject non-finite en_cutoff");
    }
    {
      FermiNetConfig bad = fir_rt;
      bad.network.fir_nodusformer.max_ee_neighbors = -1;
      expect_invalid(bad, "FiR-NodusFormer must reject negative max_ee_neighbors");
    }
    {
      FermiNetConfig bad = fir_rt;
      bad.network.fir_nodusformer.dense_steps = std::vector<int>{0};
      expect_invalid(bad, "FiR-NodusFormer must reject dense_steps == 0");
    }
    {
      FermiNetConfig bad = fir_rt;
      bad.network.fir_nodusformer.dense_steps = std::vector<int>{bad.network.fir_nodusformer.num_layers};
      expect_invalid(bad, "FiR-NodusFormer must reject dense_steps >= num_layers");
    }
    {
      FermiNetConfig bad = fir_rt;
      bad.network.fir_nodusformer.use_register_jastrow = true;
      bad.network.fir_nodusformer.num_registers = 0;
      expect_invalid(bad, "FiR-NodusFormer must reject num_registers == 0 when register Jastrow enabled");
    }
    {
      FermiNetConfig bad = fir_rt;
      bad.network.full_det = false;
      expect_invalid(bad, "FiR-NodusFormer must reject full_det == false");
    }
    {
      FermiNetConfig bad = fir_rt;
      bad.network.complex_output = true;
      expect_invalid(bad, "FiR-NodusFormer must reject complex_output == true");
    }
    {
      FermiNetConfig bad = fir_rt;
      bad.network.spinor = true;
      expect_invalid(bad, "FiR-NodusFormer must reject spinor == true");
    }
    {
      FermiNetConfig bad = fir_rt;
      bad.network.jastrow = "spatial_ee";
      expect_invalid(bad, "FiR-NodusFormer must reject spatial_ee jastrow");
    }
    {
      FermiNetConfig bad = fir_rt;
      bad.network.envelope = "sto";
      expect_invalid(bad, "FiR-NodusFormer must reject pre-orbital STO envelope");
    }
    {
      FermiNetConfig bad = presets::make_heg(2, 2, 1.0);
      presets::apply_fir_nodusformer_preset(bad);
      bad.network.envelope = "null";
      expect_invalid(bad, "FiR-NodusFormer must reject PBC systems");
    }
  }

  // 8c. `init_electrons` Hund's-rule spin assignment + PBC wrapping:
  {
    core::PCG64 rng(42);
    // O2 triplet (`8 + 8 = 16e`, `nspins = {9, 7}` -> each O has `(5, 3)`, so `(5+4? No: O is Z=8, spin=2 -> (5,3))`;
    // two O atoms in parallel give `(10, 6)`, and flipping one O atom gives `(5+3, 3+5) = (8, 8)` singlet!):
    SystemSpec o2_singlet;
    o2_singlet.nspins = {8, 8};
    o2_singlet.atoms = {Atom("O", 8, {0.0, 0.0, -1.1}), Atom("O", 8, {0.0, 0.0, +1.1})};
    core::Tensor<double> pos_o2 = init_electrons(o2_singlet, 4, 1.0e-6, rng);
    REQUIRE_TRUE(pos_o2.dim(0) == 4 && pos_o2.dim(1) == 48, "init_electrons O2 shape");

    const FermiNetConfig heg_cfg = presets::make_heg(7, 7, 1.5);
    const SystemSpec heg_sys = heg_cfg.system.to_system_spec();
    const double L = heg_sys.pbc.lattice[0];
    core::Tensor<double> pos_heg = init_electrons(heg_sys, 4, 5.0, rng);
    for (std::size_t i = 0; i < pos_heg.size(); ++i) {
      REQUIRE_TRUE(pos_heg[i] >= 0.0 && pos_heg[i] < L, "init_electrons PBC cell wrapping");
    }
  }

  // 8d. `.npz` Checkpointer round-trip, `t_init = t + 1`, walker resize & cross-optimizer fallback:
  const std::string tmp_dir = (std::filesystem::temp_directory_path() / "ferminet_cpp_tmp_ckpt_test").string();
  std::filesystem::remove_all(tmp_dir);
  {
    CheckpointPayload pay;
    pay.step = 42;
    pay.mcmc_width = 0.035;
    pay.positions = core::Tensor<double>({8, 12}, false);
    for (std::size_t i = 0; i < pay.positions.size(); ++i)
      pay.positions[i] = static_cast<double>(i);
    pay.spins = core::Tensor<double>({8, 4}, false);
    pay.spins.fill(1.0);
    pay.params = {1.5, -2.5, 3.5, 4.5};
    pay.optimizer_type = "kfac";
    pay.sampler_kernel = "rwmh";
    core::Tensor<double> vel({4}, false);
    for (int i = 0; i < 4; ++i)
      vel[i] = 0.1 * (i + 1);
    pay.opt_tensors["velocity"] = vel;

    const std::string ckpt_file = format_checkpoint_filename(tmp_dir, 42);
    save_checkpoint_npz(ckpt_file, pay);

    const std::string found = resolve_restore_checkpoint(tmp_dir, "");
    REQUIRE_TRUE(found == ckpt_file, "find_last_checkpoint discovery");

    // Same optimizer + same sampler + batch_size=8 -> compatible == true, `t_init == 43`:
    const RestoreOutcome r_same = load_checkpoint_npz(found, 8, "kfac", 4, "rwmh");
    REQUIRE_TRUE(r_same.restored && r_same.t_init == 43 && r_same.opt_state_compatible && r_same.sampler_compatible &&
                     r_same.payload.sampler_kernel == "rwmh",
                 "Checkpoint same-optimizer same-sampler restore");
    REQUIRE_NEAR(r_same.payload.mcmc_width, 0.035, 1.0e-15, "Restored mcmc_width");
    REQUIRE_TRUE(max_abs_diff(r_same.payload.params.data(), pay.params.data(), 4) == 0.0, "Restored params exact");

    // Cross-optimizer (`kfac -> spring`) + cross-sampler (`rwmh -> unr_ghmc`) + walker tiling (`8 -> 12`):
    const RestoreOutcome r_cross = load_checkpoint_npz(found, 12, "spring", 4, "unr_ghmc");
    REQUIRE_TRUE(r_cross.restored && !r_cross.opt_state_compatible && !r_cross.sampler_compatible &&
                     r_cross.payload.positions.dim(0) == 12,
                 "Checkpoint cross-optimizer + cross-sampler warmstart + batch tiling");

    // Config keys for restore burn-in & curvature warmup round-trip via JSON:
    FermiNetConfig rcfg = presets::make_ch4();
    rcfg.apply_cli_override("mcmc.restore_burn_in=40");
    rcfg.apply_cli_override("optim.restore_warmup_steps=12");
    const auto rcfg2 = FermiNetConfig::from_json(rcfg.to_json());
    REQUIRE_TRUE(rcfg2.mcmc.restore_burn_in == 40 && rcfg2.optim.restore_warmup_steps == 12,
                 "restore_burn_in and restore_warmup_steps JSON round-trip");

    // EK-SPRING v2 keys (momentum gain mode, anti-windup, cov warmup, momentum schedule) round-trip:
    rcfg.apply_cli_override("optim.ekspring.momentum_gain_mode=calibrated");
    rcfg.apply_cli_override("optim.ekspring.anti_windup_factor=0.75");
    rcfg.apply_cli_override("optim.ekspring.cov_warmup_steps=17");
    rcfg.apply_cli_override("optim.ekspring.momentum_init=0.35");
    rcfg.apply_cli_override("optim.ekspring.momentum_warmup=123");
    rcfg.apply_cli_override("optim.ekspring.norm_constraint_anneal_steps=4567");
    const auto rcfg3 = FermiNetConfig::from_json(rcfg.to_json());
    REQUIRE_TRUE(rcfg3.optim.ekspring.momentum_gain_mode == MomentumGainMode::Calibrated &&
                     rcfg3.optim.ekspring.anti_windup_factor == 0.75 && rcfg3.optim.ekspring.cov_warmup_steps == 17 &&
                     rcfg3.optim.ekspring.momentum.mu_init == 0.35 &&
                     rcfg3.optim.ekspring.momentum.warmup_steps == 123 &&
                     rcfg3.optim.ekspring.norm_anneal.anneal_steps == 4567,
                 "EK-SPRING v2 momentum/cov-warmup keys JSON round-trip");

    // Streaming `.npy` appender +CsvStatsWriter:
    const std::string npy_stream = tmp_dir + "/energy_matrix.npy";
    NpyStreamAppender app(npy_stream, {2, 2}, true);
    const double m0[4] = {1.0, 0.1, 0.1, 2.0};
    const double m1[4] = {1.1, 0.05, 0.05, 2.1};
    app.append(m0);
    app.append(m1);

    std::ifstream nfs(npy_stream, std::ios::binary | std::ios::ate);
    const auto nsz = static_cast<std::size_t>(nfs.tellg());
    nfs.seekg(0);
    std::vector<std::uint8_t> nbytes(nsz);
    nfs.read(reinterpret_cast<char*>(nbytes.data()), static_cast<std::streamsize>(nsz));
    const core::Tensor<double> loaded_mat = decode_npy_to_f64(nbytes.data(), nsz);
    REQUIRE_TRUE(loaded_mat.rank() == 3 && loaded_mat.dim(0) == 2 && loaded_mat.dim(1) == 2 && loaded_mat.dim(2) == 2,
                 "NpyStreamAppender shape (2, 2, 2)");
    REQUIRE_NEAR(loaded_mat(1, 1, 1), 2.1, 1.0e-15, "NpyStreamAppender value");

    TrainStatsSchema schema;
    schema.optimizer = "spring";
    schema.modern_sampler = true;
    schema.smc_enabled = true;
    schema.has_s2 = true;
    CsvStatsWriter csv(tmp_dir + "/train_stats.csv", schema, false);
    TrainStatsRow row;
    row.step = 0;
    row.energy = -7.478;
    csv.write_row(row);
    csv.close();
  }
  std::filesystem::remove_all(tmp_dir);

  // 8e. Tony Finch `EwStats` + Flyvbjerg-Petersen reblocking:
  {
    EwStats ew(0.1);
    const double xs[5] = {-7.0, -7.5, -7.4, -7.48, -7.47};
    for (double x : xs)
      ew.update(x);
    // Explicit step-by-step reference:
    double m = xs[0], s = 0.0;
    for (int i = 1; i < 5; ++i) {
      const double d = xs[i] - m;
      m += 0.1 * d;
      s = 0.9 * (s + 0.1 * d * d);
    }
    REQUIRE_NEAR(ew.mean, m, 1.0e-15, "Tony Finch ewmean");
    REQUIRE_NEAR(ew.variance, s, 1.0e-15, "Tony Finch ewvar");

    // Correlated AR(1) series (`rho = 0.8 => tau_int = (1+0.8)/(1-0.8) = 9 => true SE ~ 3 * naive SE`):
    core::PCG64 r_ar(1234);
    std::vector<double> ar(4096, 0.0);
    double cur = 0.0;
    for (std::size_t i = 0; i < ar.size(); ++i) {
      cur = 0.8 * cur + r_ar.normal();
      ar[i] = -7.5 + cur;
    }
    const ReblockSummary rb = reblock_flyvbjerg_petersen(ar.data(), ar.size(), 256);
    REQUIRE_TRUE(rb.std_err > 1.8 * rb.naive_std_err && rb.optimal_block_length >= 8,
                 "Flyvbjerg-Petersen autocorrelation SE inflation");
  }
}

// =============================================================================
// Microbenchmark: C++ Optimizer Step Latency on Xeon Platinum 8176
// =============================================================================

void bench_optimizers() {
  // 1. Golden LiH (`B=8, P=2282`) P-SPRING solver latency:
  const GoldenSuite gs = GoldenSuite::load(std::string(FERMINET_GOLDEN_DIR) + "/spring_step_update");
  const auto& p0 = gs.tensors.at("param_init_flat");
  const auto& el0 = gs.tensors.at("step0_inputs/local_energy");
  const auto& O0 = gs.tensors.at("step0_inputs/O_raw");
  MatrixScoreProvider prov_small(O0.matrix_view());

  SpringConfig scfg;
  SpringOptimizer sopt(scfg);
  std::vector<double> th(p0.data(), p0.data() + p0.size());
  sopt.init(p0.size(), th.data());
  sopt.step(th.data(), prov_small, el0.data());  // warmup

  const int iters_small = 200;
  const auto t0 = std::chrono::steady_clock::now();
  for (int i = 0; i < iters_small; ++i) {
    sopt.step(th.data(), prov_small, el0.data());
  }
  const double us_small =
      std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / iters_small;

  // 2. Medium Production Scale (`B=256, P=32768`) P-SPRING linear algebra solve latency:
  const std::size_t B_med = 256;
  const std::size_t P_med = 32768;
  core::PCG64 rng(7);
  core::Tensor<double> O_med({B_med, P_med}, false);
  rng.fill_normal(O_med.data(), O_med.size(), 0.0, 0.1);
  std::vector<double> el_med(B_med, -75.0), th_med(P_med, 0.01);
  for (std::size_t i = 0; i < B_med; ++i)
    el_med[i] += 0.1 * rng.normal();

  MatrixScoreProvider prov_med(O_med.matrix_view());
  SpringOptimizer sopt_med(scfg);
  sopt_med.init(P_med, th_med.data());
  sopt_med.step(th_med.data(), prov_med, el_med.data());  // warmup

  const int iters_med = 10;
  const auto t1 = std::chrono::steady_clock::now();
  for (int i = 0; i < iters_med; ++i) {
    sopt_med.step(th_med.data(), prov_med, el_med.data());
  }
  const double ms_med =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t1).count() / iters_med;

  // 3. Full Production Scale (`B=1024, P=31552`) P-SPRING linear algebra solve latency:
  const std::size_t B_lg = 1024;
  const std::size_t P_lg = 31552;
  core::Tensor<double> O_lg({B_lg, P_lg}, false);
  rng.fill_normal(O_lg.data(), O_lg.size(), 0.0, 0.1);
  std::vector<double> el_lg(B_lg, -2.9), th_lg(P_lg, 0.01);
  for (std::size_t i = 0; i < B_lg; ++i)
    el_lg[i] += 0.1 * rng.normal();

  MatrixScoreProvider prov_lg(O_lg.matrix_view());
  SpringOptimizer sopt_lg(scfg);
  sopt_lg.init(P_lg, th_lg.data());
  sopt_lg.step(th_lg.data(), prov_lg, el_lg.data());  // warmup

  const int iters_lg = 5;
  const auto t2 = std::chrono::steady_clock::now();
  for (int i = 0; i < iters_lg; ++i) {
    sopt_lg.step(th_lg.data(), prov_lg, el_lg.data());
  }
  const double ms_lg =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t2).count() / iters_lg;

  std::printf(
      "  [Speed Benchmark]       P-SPRING solve: %.2f us (B=8, P=2282) | %.2f ms (B=256, P=32768) | %.2f ms (B=1024, "
      "P=31552)\n",
      us_small, ms_med, ms_lg);
}

void test_npy_and_npz_hardening() {
  // 1. Fortran-order 2x3 matrix decoding (`[[1, 2, 3], [4, 5, 6]]` stored col-major `[1,4,2,5,3,6]`):
  const std::string f_dict = "{'descr': '<f8', 'fortran_order': True, 'shape': (2, 3), }";
  std::vector<std::uint8_t> f_npy(128, static_cast<std::uint8_t>(' '));
  f_npy[0] = 0x93;
  std::memcpy(f_npy.data() + 1, "NUMPY", 5);
  f_npy[6] = 1;
  f_npy[7] = 0;
  f_npy[8] = 118;
  f_npy[9] = 0;
  std::memcpy(f_npy.data() + 10, f_dict.data(), f_dict.size());
  f_npy[127] = '\n';
  const double col_major[6] = {1.0, 4.0, 2.0, 5.0, 3.0, 6.0};
  const auto* cm_bytes = reinterpret_cast<const std::uint8_t*>(col_major);
  f_npy.insert(f_npy.end(), cm_bytes, cm_bytes + sizeof(col_major));
  // Prepend 1 dummy byte to force unaligned odd offset:
  std::vector<std::uint8_t> unaligned_buf{0xAB};
  unaligned_buf.insert(unaligned_buf.end(), f_npy.begin(), f_npy.end());
  const auto t_f = opt::decode_npy_to_f64(unaligned_buf.data() + 1, f_npy.size());
  REQUIRE_TRUE(t_f.rank() == 2 && t_f.dim(0) == 2 && t_f.dim(1) == 3, "Fortran .npy shape");
  REQUIRE_TRUE(t_f(0, 0) == 1.0 && t_f(0, 1) == 2.0 && t_f(0, 2) == 3.0 && t_f(1, 0) == 4.0 && t_f(1, 1) == 5.0 &&
                   t_f(1, 2) == 6.0,
               "Fortran .npy col-major -> row-major transpose");

  // 2. Unaligned `<i8` decoding:
  const std::string i8_dict = "{'descr': '<i8', 'fortran_order': False, 'shape': (3,), }";
  std::vector<std::uint8_t> i8_npy(129, static_cast<std::uint8_t>(' '));
  i8_npy[0] = 0xAB;
  i8_npy[1] = 0x93;
  std::memcpy(i8_npy.data() + 2, "NUMPY", 5);
  i8_npy[7] = 1;
  i8_npy[8] = 0;
  i8_npy[9] = 118;
  i8_npy[10] = 0;
  std::memcpy(i8_npy.data() + 11, i8_dict.data(), i8_dict.size());
  i8_npy[128] = '\n';
  const std::int64_t ivals[3] = {-7, 0, 42};
  const auto* ibytes = reinterpret_cast<const std::uint8_t*>(ivals);
  i8_npy.insert(i8_npy.end(), ibytes, ibytes + sizeof(ivals));
  const auto t_i8 = opt::decode_npy_to_f64(i8_npy.data() + 1, i8_npy.size() - 1);
  REQUIRE_TRUE(t_i8.size() == 3 && t_i8[0] == -7.0 && t_i8[1] == 0.0 && t_i8[2] == 42.0, "Unaligned <i8 .npy decode");

  // 3. Big-endian `>f8` and rank > 6 must throw cleanly:
  std::vector<std::uint8_t> be_npy = f_npy;
  const std::string be_dict = "{'descr': '>f8', 'fortran_order': False, 'shape': (2, 3), }";
  std::memcpy(be_npy.data() + 10, be_dict.data(), be_dict.size());
  bool threw_be = false;
  try {
    (void)opt::decode_npy_to_f64(be_npy.data(), be_npy.size());
  } catch (...) {
    threw_be = true;
  }
  REQUIRE_TRUE(threw_be, "Big-endian .npy rejected");

  std::vector<std::uint8_t> r7_npy(128, static_cast<std::uint8_t>(' '));
  r7_npy[0] = 0x93;
  std::memcpy(r7_npy.data() + 1, "NUMPY", 5);
  r7_npy[6] = 1;
  r7_npy[7] = 0;
  r7_npy[8] = 118;
  r7_npy[9] = 0;
  const std::string r7_dict = "{'descr': '<f8', 'fortran_order': False, 'shape': (1,1,1,1,1,1,1), }";
  std::memcpy(r7_npy.data() + 10, r7_dict.data(), r7_dict.size());
  r7_npy[127] = '\n';
  bool threw_r7 = false;
  try {
    (void)opt::decode_npy_to_f64(r7_npy.data(), r7_npy.size());
  } catch (...) {
    threw_r7 = true;
  }
  REQUIRE_TRUE(threw_r7, "Rank > 6 .npy rejected");

  // 4. Corrupt `.npz` with oversized central-directory `fn_len` must throw without OOB read:
  const std::string bad_npz = "/tmp/ferminet_test_corrupt_fnlen.npz";
  {
    opt::CheckpointPayload p;
    p.step = 1;
    p.params = {1.0, 2.0};
    opt::save_checkpoint_npz(bad_npz, p);
    std::ifstream ifs(bad_npz, std::ios::binary | std::ios::ate);
    std::vector<char> raw(static_cast<std::size_t>(ifs.tellg()));
    ifs.seekg(0);
    ifs.read(raw.data(), static_cast<std::streamsize>(raw.size()));
    for (std::size_t i = 0; i + 46 <= raw.size(); ++i) {
      if (static_cast<unsigned char>(raw[i]) == 0x50 && static_cast<unsigned char>(raw[i + 1]) == 0x4B &&
          static_cast<unsigned char>(raw[i + 2]) == 0x01 && static_cast<unsigned char>(raw[i + 3]) == 0x02) {
        raw[i + 28] = static_cast<char>(0xFF);
        raw[i + 29] = static_cast<char>(0xFF);
        break;
      }
    }
    std::ofstream ofs(bad_npz, std::ios::binary | std::ios::trunc);
    ofs.write(raw.data(), static_cast<std::streamsize>(raw.size()));
  }
  bool threw_npz = false;
  try {
    (void)opt::load_checkpoint_npz(bad_npz, 0, "", 0);
  } catch (...) {
    threw_npz = true;
  }
  std::remove(bad_npz.c_str());
  REQUIRE_TRUE(threw_npz, "Corrupt .npz oversized fn_len rejected safely");

  // 5. `slogdet` & `slogdet_and_inv` NaN detection for N = 1, 2:
  const double qnan = std::numeric_limits<double>::quiet_NaN();
  core::Tensor<double> m1({1, 1}), inv1({1, 1});
  m1(0, 0) = qnan;
  const auto r1 = core::linalg::slogdet_and_inv(m1.matrix_view(), inv1.matrix_view());
  REQUIRE_TRUE(r1.info < 0 && std::isnan(r1.sign) && std::isnan(r1.logabsdet), "slogdet_and_inv N=1 NaN detected");
  core::Tensor<double> m2({2, 2}), inv2({2, 2});
  m2(0, 0) = 1.0;
  m2(0, 1) = qnan;
  m2(1, 0) = 0.0;
  m2(1, 1) = 1.0;
  const auto r2a = core::linalg::slogdet(m2.matrix_view());
  const auto r2b = core::linalg::slogdet_and_inv(m2.matrix_view(), inv2.matrix_view());
  REQUIRE_TRUE(r2a.info < 0 && std::isnan(r2a.sign) && r2b.info < 0 && std::isnan(r2b.sign),
               "slogdet & slogdet_and_inv N=2 NaN detected");

  // 6. Concurrent host threads calling `parallel_for_walkers` on default `global_arena_pool()`:
  auto worker = [](int id) {
    for (int it = 0; it < 16; ++it) {
      std::vector<double> out(32, 0.0);
      core::parallel_for_walkers(32, 1234ULL + id, static_cast<std::uint64_t>(it),
                                 [&](std::size_t w, core::Arena& a, core::PCG64& rng) {
                                   double* buf = a.alloc<double>(256);
                                   for (int k = 0; k < 256; ++k)
                                     buf[k] = rng.uniform_01();
                                   out[w] = buf[0] + buf[255];
                                 });
      REQUIRE_TRUE(std::isfinite(out[0]) && std::isfinite(out[31]), "Concurrent arena output finite");
    }
  };
  std::thread t1(worker, 1), t2(worker, 2), t3(worker, 3);
  t1.join();
  t2.join();
  t3.join();

  // 7. JSON parser hardening: trailing garbage rejected, \uXXXX + surrogate pairs & control escapes:
  bool threw_trailing = false;
  try {
    (void)opt::FermiNetConfig::from_json("{\"batch_size\": 16} trailing");
  } catch (...) {
    threw_trailing = true;
  }
  REQUIRE_TRUE(threw_trailing, "JSON trailing garbage rejected");

  const auto cfg_u =
      opt::FermiNetConfig::from_json("{\"log\": {\"save_path\": \"/tmp/\\u4e2d\\u6587\\t\\r\\n\\uD83D\\uDE80\"}}");
  REQUIRE_TRUE(cfg_u.log.save_path == "/tmp/\xE4\xB8\xAD\xE6\x96\x87\t\r\n\xF0\x9F\x9A\x80",
               "JSON \\uXXXX & UTF-16 surrogate pair decoded");
  const auto cfg_rt = opt::FermiNetConfig::from_json(cfg_u.to_json());
  REQUIRE_TRUE(cfg_rt.log.save_path == cfg_u.log.save_path, "JSON escape round-trip preserves control chars & UTF-8");
}

void test_ekspring_det_weights_controls() {
  // 1. Config JSON round-trip & validation guards for det_weights_*, lowrank_v_damping_mult & normalize_lowrank_heads:
  FermiNetConfig cfg = presets::make_ch4();
  REQUIRE_TRUE(!cfg.network.nodusformer.normalize_lowrank_heads, "normalize_lowrank_heads must default to false");
  cfg.optim.optimizer = "ekspring";
  cfg.optim.ekspring.det_weights_damping_mult = 50.0;
  cfg.optim.ekspring.lowrank_v_damping_mult = 10.0;
  cfg.optim.ekspring.det_weights_wd = 0.005;
  cfg.apply_cli_override("network.nodusformer.normalize_lowrank_heads=true");
  cfg.apply_cli_override("network.nodusformer.use_det_weights=true");
  cfg.apply_cli_override("optim.det_homeostat_floor=-2.0");
  cfg.apply_cli_override("optim.det_homeostat_rate=0.05");
  cfg.apply_cli_override("optim.det_homeostat_max_step=0.02");
  cfg.apply_cli_override("optim.det_homeostat_stop_step=45000");
  REQUIRE_TRUE(cfg.network.nodusformer.normalize_lowrank_heads, "normalize_lowrank_heads CLI override must set true");
  cfg.validate();
  const auto cfg_rt = FermiNetConfig::from_json(cfg.to_json());
  REQUIRE_TRUE(cfg_rt.network.nodusformer.normalize_lowrank_heads, "normalize_lowrank_heads JSON round-trip");
  REQUIRE_NEAR(cfg_rt.optim.det_homeostat_floor, -2.0, 1.0e-15, "det_homeostat_floor JSON round-trip");
  REQUIRE_NEAR(cfg_rt.optim.det_homeostat_rate, 0.05, 1.0e-15, "det_homeostat_rate JSON round-trip");
  REQUIRE_NEAR(cfg_rt.optim.det_homeostat_max_step, 0.02, 1.0e-15, "det_homeostat_max_step JSON round-trip");
  REQUIRE_TRUE(cfg_rt.optim.det_homeostat_stop_step == 45000, "det_homeostat_stop_step JSON round-trip");
  {
    auto expect_bad = [](const FermiNetConfig& bad, const char* msg) {
      bool threw = false;
      try {
        bad.validate();
      } catch (const std::invalid_argument&) {
        threw = true;
      }
      REQUIRE_TRUE(threw, msg);
    };
    FermiNetConfig b1 = cfg;
    b1.optim.det_homeostat_floor = 0.1;
    expect_bad(b1, "Positive det_homeostat_floor must throw");
    FermiNetConfig b2 = cfg;
    b2.optim.det_homeostat_rate = 0.0;
    expect_bad(b2, "Non-positive det_homeostat_rate must throw");
    FermiNetConfig b3 = cfg;
    b3.optim.det_homeostat_max_step = -0.01;
    expect_bad(b3, "Non-positive det_homeostat_max_step must throw");
    FermiNetConfig b4 = cfg;
    b4.optim.det_homeostat_stop_step = -1;
    expect_bad(b4, "Negative det_homeostat_stop_step must throw");
    FermiNetConfig b5 = cfg;
    b5.network.network_type = "nodusformer";
    b5.network.nodusformer.use_det_weights = false;
    expect_bad(b5, "det_homeostat_floor < 0 without use_det_weights on NodusFormer must throw");
  }
  REQUIRE_NEAR(cfg_rt.optim.ekspring.det_weights_damping_mult, 50.0, 1.0e-15,
               "det_weights_damping_mult JSON round-trip");
  REQUIRE_NEAR(cfg_rt.optim.ekspring.lowrank_v_damping_mult, 10.0, 1.0e-15, "lowrank_v_damping_mult JSON round-trip");
  REQUIRE_NEAR(cfg_rt.optim.ekspring.det_weights_wd, 0.005, 1.0e-15, "det_weights_wd JSON round-trip");

  // 1b. RES MR-v2 forwarding + det_mitosis config round-trip & validation:
  {
    FermiNetConfig rcfg = presets::make_ch4();
    presets::apply_nodusformer_s2_preset(rcfg);
    presets::apply_res_preset(rcfg, 16);
    rcfg.apply_cli_override("network.nodusformer.use_det_weights=true");
    rcfg.apply_cli_override("optim.res.det_weights_damping_mult=8.0");
    rcfg.apply_cli_override("optim.res.lowrank_v_damping_mult=4.0");
    rcfg.apply_cli_override("optim.res.det_weights_wd=0.002");
    rcfg.apply_cli_override("optim.res.envelope_pi_damping_mult=2.5");
    rcfg.apply_cli_override("optim.res.envelope_sigma_damping_mult=1.5");
    rcfg.apply_cli_override("optim.det_mitosis_every=150");
    rcfg.apply_cli_override("optim.det_mitosis_min_prob=0.003");
    rcfg.apply_cli_override("optim.det_mitosis_noise=0.015");
    rcfg.apply_cli_override("optim.det_mitosis_max_per_event=3");
    rcfg.apply_cli_override("optim.det_mitosis_stop_step=40000");
    rcfg.validate();
    const auto rrt = FermiNetConfig::from_json(rcfg.to_json());
    const auto ek_res = rrt.optim.resolved_ekspring_config();
    REQUIRE_NEAR(ek_res.det_weights_damping_mult, 8.0, 1.0e-15, "RES det_weights_damping_mult forwarded");
    REQUIRE_NEAR(ek_res.lowrank_v_damping_mult, 4.0, 1.0e-15, "RES lowrank_v_damping_mult forwarded");
    REQUIRE_NEAR(ek_res.det_weights_wd, 0.002, 1.0e-15, "RES det_weights_wd forwarded");
    REQUIRE_NEAR(ek_res.envelope_pi_damping_mult, 2.5, 1.0e-15, "RES envelope_pi_damping_mult forwarded");
    REQUIRE_NEAR(ek_res.envelope_sigma_damping_mult, 1.5, 1.0e-15, "RES envelope_sigma_damping_mult forwarded");
    REQUIRE_TRUE(rrt.optim.det_mitosis_every == 150, "det_mitosis_every JSON round-trip");
    REQUIRE_NEAR(rrt.optim.det_mitosis_min_prob, 0.003, 1.0e-15, "det_mitosis_min_prob JSON round-trip");
    REQUIRE_NEAR(rrt.optim.det_mitosis_noise, 0.015, 1.0e-15, "det_mitosis_noise JSON round-trip");
    REQUIRE_TRUE(rrt.optim.det_mitosis_max_per_event == 3, "det_mitosis_max_per_event JSON round-trip");
    REQUIRE_TRUE(rrt.optim.det_mitosis_stop_step == 40000, "det_mitosis_stop_step JSON round-trip");
    bool threw = false;
    FermiNetConfig bad_m = rcfg;
    bad_m.network.nodusformer.use_det_weights = false;
    try {
      bad_m.validate();
    } catch (const std::invalid_argument&) {
      threw = true;
    }
    REQUIRE_TRUE(threw, "det_mitosis_every > 0 without use_det_weights must throw");

    // Verify CPU `EkSpringOptimizer::estimator().invalidate_eigenbases()` forces fresh eigenbases:
    ParamBlockMeta kblk;
    kblk.name = "orb";
    kblk.offset = 0;
    kblk.size = 6;
    kblk.in_dim = 2;
    kblk.out_dim = 3;
    kblk.repeat_count = 1;
    kblk.kfac_type = ParamBlockType::DenseKronecker;
    kblk.shape = {2, 3};
    std::vector<double> init_p(6, 0.2);
    EkSpringOptimizer ek_cpu(ek_res, {kblk}, 6, init_p.data());
    core::Tensor<double> O_sub({4, 6}, true);
    for (std::size_t r = 0; r < 4; ++r) {
      for (std::size_t c = 0; c < 6; ++c) {
        O_sub(r, c) = 0.05 * static_cast<double>((r + 1) * (c + 1));
      }
    }
    std::vector<double> g_all(6, 0.01);
    (void)ek_cpu.step_from_subsample(init_p.data(), g_all.data(), O_sub.matrix_view(), {}, 4, false, -1.0, 0.1);
    REQUIRE_TRUE(ek_cpu.estimator().eigenbases_ready(), "CPU EkSpringOptimizer eigenbases ready after step 1");
    ek_cpu.estimator().invalidate_eigenbases();
    REQUIRE_TRUE(!ek_cpu.estimator().eigenbases_ready(), "CPU invalidate_eigenbases() marks eigenbases dirty");
    (void)ek_cpu.step_from_subsample(init_p.data(), g_all.data(), O_sub.matrix_view(), {}, 4, false, -1.0, 0.1);
    REQUIRE_TRUE(ek_cpu.estimator().eigenbases_ready(),
                 "CPU EkSpringOptimizer refreshes eigenbases on step immediately following invalidation");
  }

  for (double bad_m : {0.0, -5.0, std::numeric_limits<double>::quiet_NaN()}) {
    FermiNetConfig bad = cfg;
    bad.optim.ekspring.det_weights_damping_mult = bad_m;
    bool threw = false;
    try {
      bad.validate();
    } catch (const std::invalid_argument&) {
      threw = true;
    }
    REQUIRE_TRUE(threw, "Invalid det_weights_damping_mult must throw");

    FermiNetConfig bad_lv = cfg;
    bad_lv.optim.ekspring.lowrank_v_damping_mult = bad_m;
    bool threw_lv = false;
    try {
      bad_lv.validate();
    } catch (const std::invalid_argument&) {
      threw_lv = true;
    }
    REQUIRE_TRUE(threw_lv, "Invalid lowrank_v_damping_mult must throw");
  }
  for (double bad_w : {-1.0e-4, std::numeric_limits<double>::quiet_NaN()}) {
    FermiNetConfig bad = cfg;
    bad.optim.ekspring.det_weights_wd = bad_w;
    bool threw = false;
    try {
      bad.validate();
    } catch (const std::invalid_argument&) {
      threw = true;
    }
    REQUIRE_TRUE(threw, "Invalid det_weights_wd must throw");
  }

  // 2. Mask + span builder & exact step scaling/WD behavior on CPU EkSpringOptimizer:
  std::vector<ParamBlockMeta> blocks = {
      {"layer0/w", 0, 16, 4, 4, 1, false, 0, true, ParamBlockType::DenseKronecker, {4, 4}},
      {"envelope_1e/pi", 16, 8, 0, 0, 1, false, 0, false, ParamBlockType::Diagonal, {8}},
      {"det_log_weights", 24, 6, 0, 0, 1, false, 0, false, ParamBlockType::Diagonal, {6}},
      {"lowrank_v", 30, 8, 0, 0, 1, false, 0, false, ParamBlockType::Diagonal, {8}},
  };
  const std::size_t P = 38;
  std::vector<std::uint8_t> dmask;
  std::vector<double> dmult;
  std::vector<std::pair<std::size_t, std::size_t>> dw_spans;
  build_ekspring_diag_masks(blocks, P, 10.0, 5.0, dmask, dmult, 50.0, &dw_spans, 12.0);
  REQUIRE_TRUE(dw_spans.size() == 1 && dw_spans[0].first == 24 && dw_spans[0].second == 6,
               "det_weight_spans matches det_log_weights block only");
  for (std::size_t j = 0; j < 16; ++j)
    REQUIRE_NEAR(dmult[j], 1.0, 1.0e-15, "dense mult=1");
  for (std::size_t j = 16; j < 24; ++j)
    REQUIRE_NEAR(dmult[j], 10.0, 1.0e-15, "env_pi mult=10");
  for (std::size_t j = 24; j < 30; ++j)
    REQUIRE_NEAR(dmult[j], 50.0, 1.0e-15, "det_w mult=50");
  for (std::size_t j = 30; j < 38; ++j)
    REQUIRE_NEAR(dmult[j], 12.0, 1.0e-15, "lowrank_v mult=12");

  core::PCG64 rng(4242);
  const std::size_t B = 12, r = 6;
  std::vector<double> p0(P, 0.2);
  for (std::size_t k = 0; k < 6; ++k)
    p0[24 + k] = -2.0 * static_cast<double>(k);
  std::vector<double> grad(P);
  rng.fill_normal(grad.data(), P, 0.0, 0.05);
  core::Tensor<double> X0({B, 4}, false), dY0({B, 4}, false);
  core::Tensor<double> d_env({B, 8}, false), d_dw({B, 6}, false), d_lv({B, 8}, false), O_sub({r, P}, false);
  rng.fill_normal(X0.data(), X0.size(), 0.0, 0.5);
  rng.fill_normal(dY0.data(), dY0.size(), 0.0, 0.3);
  rng.fill_normal(d_env.data(), d_env.size(), 0.0, 0.2);
  // Small scores on det_log_weights & lowrank_v mimicking low-curvature regime (ek_diag ~ 1e-5 << id_w = 1e-3):
  rng.fill_normal(d_dw.data(), d_dw.size(), 0.0, 3.0e-3);
  rng.fill_normal(d_lv.data(), d_lv.size(), 0.0, 3.0e-3);
  rng.fill_normal(O_sub.data(), O_sub.size(), 0.0, 0.05);
  for (std::size_t i = 0; i < r; ++i) {
    rng.fill_normal(O_sub.matrix_view().row_ptr(i) + 24, 14, 0.0, 3.0e-3);
  }

  auto run_once = [&](double dw_mult, double dw_wd, double lv_mult) {
    EkSpringConfig ek;
    ek.lr = {0.05, 0.0, 10000.0};
    ek.subsample_size = r;
    ek.alpha = {0.0, AlphaScheduleMode::Fixed, 0.0, 1.0, 10000.0};  // pure EK-FAC diagonal decoupling
    ek.mean_score_weight = 0.0;
    ek.momentum = {0.0, 0.0, 1};
    ek.damping.mode = DampingMode::Fixed;
    ek.damping.damping = 1.0e-3;
    ek.norm_anneal = {0.0, 0.0, 1};
    ek.trust_region_mode = TrustRegionMetric::None;
    ek.use_oos_trust_region = false;
    ek.diag_raw_ekfac = true;
    ek.envelope_pi_damping_mult = 10.0;
    ek.det_weights_damping_mult = dw_mult;
    ek.lowrank_v_damping_mult = lv_mult;
    ek.det_weights_wd = dw_wd;
    std::vector<double> p = p0;
    EkSpringOptimizer opt(ek, blocks, P, p.data());
    opt.estimator().begin_batch();
    for (std::size_t b = 0; b < B; ++b) {
      opt.estimator().accumulate_dense(0, X0.matrix_view().row_slice(b, 1), false, dY0.matrix_view().row_slice(b, 1));
      opt.estimator().accumulate_diagonal(1, d_env.matrix_view().row_ptr(b), nullptr, 8);
      opt.estimator().accumulate_diagonal(2, d_dw.matrix_view().row_ptr(b), nullptr, 6);
      opt.estimator().accumulate_diagonal(3, d_lv.matrix_view().row_ptr(b), nullptr, 8);
    }
    opt.step_from_subsample(p.data(), grad.data(), O_sub.matrix_view(), {}, B, true, -10.0, 0.5);
    return p;
  };

  const auto p_base = run_once(1.0, 0.0, 1.0);
  const auto p_damp = run_once(50.0, 0.0, 10.0);
  const auto p_wd = run_once(50.0, 0.5, 10.0);

  double n_base = 0.0, n_damp = 0.0, lv_base = 0.0, lv_damp = 0.0;
  for (std::size_t j = 24; j < 30; ++j) {
    n_base += (p_base[j] - p0[j]) * (p_base[j] - p0[j]);
    n_damp += (p_damp[j] - p0[j]) * (p_damp[j] - p0[j]);
  }
  for (std::size_t j = 30; j < 38; ++j) {
    lv_base += (p_base[j] - p0[j]) * (p_base[j] - p0[j]);
    lv_damp += (p_damp[j] - p0[j]) * (p_damp[j] - p0[j]);
  }
  REQUIRE_TRUE(std::sqrt(n_damp) < 0.05 * std::sqrt(n_base),
               "det_weights_damping_mult=50 must strongly damp low-curvature det_log_weights");
  REQUIRE_TRUE(std::sqrt(lv_damp) < 0.15 * std::sqrt(lv_base),
               "lowrank_v_damping_mult=10 must damp low-curvature lowrank_v by ~10x");
  REQUIRE_TRUE(max_abs_diff(p_base.data(), p_damp.data(), 24) < 1.0e-6,
               "det_weights/lowrank_v damping_mult must leave other blocks decoupled (alpha_t=1e-7)");
  REQUIRE_TRUE(max_abs_diff(p_damp.data(), p_wd.data(), 24) == 0.0 &&
                   max_abs_diff(p_damp.data() + 30, p_wd.data() + 30, 8) == 0.0,
               "det_weights_wd must leave non-det_log_weights blocks (incl. lowrank_v) bit-exact");
  const double dw_coeff = 0.05 * 0.5;
  for (std::size_t j = 24; j < 30; ++j) {
    REQUIRE_NEAR(p_wd[j] - p_damp[j], -dw_coeff * p0[j], 1.0e-14,
                 "det_weights_wd exact decoupled L2 decay on det_log_weights");
  }
}

void test_ekspring_p1_centered_ring() {
  // 1. Compatibility alias `apply_ekspring_p1_preset` -> RES (H=16, r=128, K=2, CK-EKFAC + CenteredShrink + EMA):
  FermiNetConfig cfg = presets::make_ch4();
  cfg.apply_cli_override("optim.round2.history_len=4");
  cfg.apply_cli_override("optim.robust.ps_clip=true");
  presets::apply_ekspring_p1_preset(cfg);
  cfg.validate();

  REQUIRE_TRUE(cfg.optim.optimizer == "res", "P-I alias optimizer == res");
  REQUIRE_NEAR(cfg.optim.ema_decay, 0.999, 1.0e-15, "P-I ema_decay");
  REQUIRE_TRUE(cfg.optim.ema_start_step == 0, "P-I ema_start_step == 0");
  REQUIRE_TRUE(cfg.optim.clip_median, "P-I clip_median == true");
  REQUIRE_NEAR(cfg.optim.lr.rate, 0.05, 1.0e-15, "P-I lr.rate");
  REQUIRE_NEAR(cfg.optim.lr.decay, 1.0, 1.0e-15, "P-I lr.decay");
  REQUIRE_NEAR(cfg.optim.lr.delay, 10000.0, 1.0e-15, "P-I lr.delay");
  REQUIRE_TRUE(cfg.mcmc.steps == 5, "P-I mcmc.steps == 5");
  REQUIRE_TRUE(cfg.optim.round2.history_len == 0 && !cfg.optim.robust.ps_clip && !cfg.optim.lifecycle.enabled,
               "P-I alias clears round2/robust/lifecycle overrides");

  const EkSpringConfig ec = cfg.optim.resolved_ekspring_config();
  REQUIRE_TRUE(ec.centered_marginal_kfac && ec.ekfac_mode == EkfacMode::CenteredShrink && ec.use_pi_damping,
               "P-I CK-EKFAC + CenteredShrink flags");
  REQUIRE_NEAR(ec.centered_shrink_tau, 0.15, 1.0e-15, "P-I centered_shrink_tau");
  REQUIRE_TRUE(ec.cov_update_every == 5 && ec.eig_update_every == 500 && ec.cov_warmup_steps == 0,
               "P-I curvature cadence");
  REQUIRE_TRUE(ec.ring_slots == 16 && ec.subsample_mode == SubsampleMode::Contiguous &&
                   ec.momentum_gain_mode == MomentumGainMode::UnitEma,
               "P-I ring/subsample/momentum_gain_mode");
  REQUIRE_NEAR(ec.ring_decay, 0.95, 1.0e-15, "P-I ring_decay");
  REQUIRE_NEAR(ec.ring_geodesic_sigma_fs, 0.10, 1.0e-15, "P-I ring_geodesic_sigma_fs");
  REQUIRE_NEAR(ec.ring_vram_budget_gib, 6.0, 1.0e-15, "P-I ring_vram_budget_gib");
  REQUIRE_NEAR(ec.damping.damping, 5.0e-4, 1.0e-15, "P-I damping");
  REQUIRE_NEAR(ec.damping.damping_min, 1.0e-4, 1.0e-15, "P-I damping_min");
  REQUIRE_NEAR(ec.damping.damping_decay, 1.5, 1.0e-15, "P-I damping_decay");
  REQUIRE_NEAR(ec.damping.damping_delay, 5000.0, 1.0e-15, "P-I damping_delay");
  REQUIRE_NEAR(ec.norm_anneal.nc_init, 2.0e-3, 1.0e-15, "P-I nc_init");
  REQUIRE_NEAR(ec.norm_anneal.nc_min, 5.0e-4, 1.0e-15, "P-I nc_min");
  REQUIRE_TRUE(ec.damping.mode == DampingMode::Adaptive && ec.use_oos_trust_region && ec.use_geodesic &&
                   ec.geodesic_full_batch_vjp && ec.geodesic_self_curvature && ec.geodesic_compare_tangent &&
                   ec.geodesic_oos_guard,
               "P-I damping mode / OOS / VJP-Wiener geodesic");
  REQUIRE_NEAR(ec.geodesic_damping, 0.1, 1.0e-15, "P-I geodesic_damping");
  REQUIRE_TRUE(ec.geodesic_warmup_steps == 25, "P-I geodesic_warmup_steps == 25");

  const FermiNetConfig rt = FermiNetConfig::from_json(cfg.to_json());
  rt.validate();
  const EkSpringConfig rt_ec = rt.optim.resolved_ekspring_config();
  REQUIRE_TRUE(rt.optim.optimizer == "res" && rt.optim.ema_start_step == 0 && rt_ec.centered_marginal_kfac &&
                   rt_ec.ekfac_mode == EkfacMode::CenteredShrink && rt_ec.ring_slots == 16 &&
                   rt_ec.eig_update_every == 500 && rt_ec.subsample_mode == SubsampleMode::Contiguous &&
                   rt_ec.damping.mode == DampingMode::Adaptive,
               "P-I JSON round-trip flags");
  REQUIRE_NEAR(rt_ec.centered_shrink_tau, 0.15, 1.0e-15, "P-I JSON round-trip centered_shrink_tau");
  REQUIRE_NEAR(rt_ec.ring_geodesic_sigma_fs, 0.10, 1.0e-15, "P-I JSON round-trip sigma_fs");
  REQUIRE_NEAR(rt_ec.damping.damping_decay, 1.5, 1.0e-15, "P-I JSON round-trip damping_decay");
  REQUIRE_NEAR(rt_ec.damping.damping_delay, 5000.0, 1.0e-15, "P-I JSON round-trip damping_delay");

  // Validation guards (both legacy optim.ekspring.* and optim.res.*):
  auto expect_invalid = [&](const FermiNetConfig& base, const std::string& ov, const char* msg) {
    FermiNetConfig bad = base;
    bool threw = false;
    try {
      bad.apply_cli_override(ov);
      bad.validate();
    } catch (...) {
      threw = true;
    }
    REQUIRE_TRUE(threw, msg);
  };
  FermiNetConfig ek_base = presets::make_ch4();
  ek_base.apply_cli_override("optim.optimizer=ekspring");
  ek_base.apply_cli_override("optim.ekspring.ring_slots=16");
  expect_invalid(ek_base, "optim.ekspring.ring_slots=0", "ekspring ring_slots=0 must throw");
  expect_invalid(ek_base, "optim.ekspring.ring_slots=65", "ekspring ring_slots=65 must throw");
  expect_invalid(ek_base, "optim.ekspring.ring_decay=0.0", "ekspring ring_decay=0 must throw");
  expect_invalid(ek_base, "optim.ekspring.ring_geodesic_sigma_fs=-0.1", "ekspring negative sigma_fs must throw");
  expect_invalid(ek_base, "optim.round2.history_len=4", "ekspring ring_slots>1 + round2.history_len>0 must throw");
  expect_invalid(cfg, "optim.round2.history_len=4", "res H>1 + round2.history_len>0 must throw");

  // 2. Auto-VRAM cap + `should_update_eig` gating + geodesic slot weight normalization:
  REQUIRE_TRUE(compute_capped_ring_slots(16, 128, 1000000, 2, 6.0, 20ULL << 30) == 16,
               "VRAM cap preserves K=16 under 6 GiB budget");
  const std::size_t capped = compute_capped_ring_slots(16, 128, 1000000, 2, 0.5, 20ULL << 30);
  REQUIRE_TRUE(capped >= 1 && capped < 16, "VRAM cap shrinks K when budget is tight");

  EkSpringConfig leg_ec{};
  leg_ec.eig_update_every = 500;
  REQUIRE_TRUE(!leg_ec.should_update_eig(32) && !leg_ec.should_update_eig(64) && !leg_ec.should_update_eig(128),
               "Legacy should_update_eig unchanged at {32,64,128}");
  REQUIRE_TRUE(ec.should_update_eig(32) && ec.should_update_eig(64) && ec.should_update_eig(128),
               "CK-EKFAC should_update_eig fires at {32,64,128}");

  std::vector<double> sw;
  std::vector<double> fs_sq = {0.01, 0.04, 0.09, 0.02};
  compute_ring_slot_weights(4, 2, 4, 0.95, 0.10, fs_sq, sw);
  double sw_sum_sq = 0.0;
  for (double w : sw)
    sw_sum_sq += w * w;
  REQUIRE_NEAR(sw_sum_sq, 1.0, 1.0e-14, "Ring slot weights sum(w_s^2) == 1.0");
  REQUIRE_TRUE(sw[2] > sw[1] && sw[1] > sw[0], "Ring slot weights monotonically favor newer slots");

  // 3. Exact `CK-EKFAC` trace identity (`tr(K_c) / tr(ekfac_hat) == 1.0`) + shift invariance + sign-flip + NaN
  // rollback:
  std::vector<ParamBlockMeta> blocks;
  std::size_t off = 0;
  {
    ParamBlockMeta b;
    b.name = "dense0";
    b.kfac_type = ParamBlockType::DenseKronecker;
    b.offset = off;
    b.in_dim = 6;
    b.out_dim = 5;
    b.size = 35;
    b.has_bias = true;
    b.bias_offset = off + 30;
    b.shape = {6, 5};
    blocks.push_back(b);
    off += 35;
  }
  {
    ParamBlockMeta b;
    b.name = "qmc0";
    b.kfac_type = ParamBlockType::QmcBlockedDense;
    b.offset = off;
    b.in_dim = 3;
    b.out_dim = 6;  // 3 * n_orb (n_orb = 2)
    b.repeat_count = 2;
    b.size = 36;
    b.shape = {3, 3, 2, 2};
    blocks.push_back(b);
    off += 36;
  }
  {
    ParamBlockMeta b;
    b.name = "scale0";
    b.kfac_type = ParamBlockType::ScaleShiftDiagonal;
    b.offset = off;
    b.size = 8;
    blocks.push_back(b);
    off += 8;
  }
  {
    ParamBlockMeta b;
    b.name = "diag0";
    b.kfac_type = ParamBlockType::Diagonal;
    b.offset = off;
    b.size = 7;
    blocks.push_back(b);
    off += 7;
  }
  const std::size_t P = off + 5;  // +5 uncovered params
  const std::size_t r = 16;
  const std::size_t B = 64;

  core::PCG64 rng(20261216ULL);
  core::Tensor<double> O_raw({r, P}, false);
  rng.fill_normal(O_raw.data(), O_raw.size(), 0.0, 0.4);
  std::vector<double> col_shift(P, 0.0);
  for (std::size_t j = 0; j < P; ++j)
    col_shift[j] = 10.0 * rng.normal();
  core::Tensor<double> O_shifted({r, P}, false);
  for (std::size_t i = 0; i < r; ++i) {
    for (std::size_t j = 0; j < P; ++j) {
      O_shifted(i, j) = O_raw(i, j) + col_shift[j];
    }
  }

  // Exact trace identity on single batch (`cov_ema_decay = 0.0` -> `C_A, C_G` exact sample marginals):
  {
    core::Tensor<double> O_bar({r, P}, false);
    const double inv_r = 1.0 / static_cast<double>(r);
    const double inv_sqrt_rm1 = 1.0 / std::sqrt(static_cast<double>(r - 1));
    for (std::size_t j = 0; j < P; ++j) {
      double mu = 0.0;
      for (std::size_t i = 0; i < r; ++i)
        mu += O_raw(i, j);
      mu *= inv_r;
      for (std::size_t i = 0; i < r; ++i)
        O_bar(i, j) = (O_raw(i, j) - mu) * inv_sqrt_rm1;
    }
    KfacCurvatureEstimator est(blocks, P);
    est.set_centered_marginal_mode(true);
    est.update_ema_from_centered_scores(O_bar.matrix_view(), 0.0);
    est.update_eigenbases();
    std::vector<double> kfac_diag(P, 0.0);
    est.extract_kfac_diag(kfac_diag.data());
    core::Tensor<double> U_eig({r, P}, false);
    est.project_batch_to_eigenbasis(O_bar.matrix_view(), U_eig.matrix_view());
    std::vector<double> ekfac_hat(P, 0.0);
    for (std::size_t j = 0; j < P; ++j) {
      double s2 = 0.0;
      for (std::size_t i = 0; i < r; ++i)
        s2 += U_eig(i, j) * U_eig(i, j);
      ekfac_hat[j] = s2;
    }
    for (const auto& b : blocks) {
      double tr_k = 0.0, tr_e = 0.0;
      if (b.kfac_type == ParamBlockType::DenseKronecker || b.kfac_type == ParamBlockType::RepeatedDenseKronecker) {
        const std::size_t w_sz = b.in_dim * b.out_dim;
        for (std::size_t k = 0; k < w_sz; ++k) {
          tr_k += kfac_diag[b.offset + k];
          tr_e += ekfac_hat[b.offset + k];
        }
        if (b.has_bias) {
          for (std::size_t k = 0; k < b.out_dim; ++k) {
            tr_k += kfac_diag[b.bias_offset + k];
            tr_e += ekfac_hat[b.bias_offset + k];
          }
        }
      } else {
        for (std::size_t k = 0; k < b.size; ++k) {
          tr_k += kfac_diag[b.offset + k];
          tr_e += ekfac_hat[b.offset + k];
        }
      }
      REQUIRE_NEAR(tr_k / tr_e, 1.0, 1.0e-12, "CK-EKFAC exact trace ratio tr(K_c)/tr(ekfac_hat) == 1.0");
    }
  }

  // Multi-step shift invariance (`O -> O + c`), sign-flip invariance, & NaN rollback with Geodesic Ring:
  EkSpringConfig p1_cfg;
  p1_cfg.centered_marginal_kfac = true;
  p1_cfg.ekfac_mode = EkfacMode::Raw;
  p1_cfg.use_pi_damping = true;
  p1_cfg.cov_update_every = 2;
  p1_cfg.eig_update_every = 5;
  p1_cfg.cov_warmup_steps = 2;
  p1_cfg.ring_slots = 4;
  p1_cfg.ring_decay = 0.95;
  p1_cfg.ring_geodesic_sigma_fs = 0.10;
  p1_cfg.momentum_gain_mode = MomentumGainMode::UnitEma;
  p1_cfg.momentum = {0.92, 0.0, 4};
  p1_cfg.alpha = {0.20, AlphaScheduleMode::Fixed, 0.20, 1.0, 10000.0};
  p1_cfg.damping = {1.0e-4, DampingMode::Adaptive, 5.0e-5, 100.0, 1.5, 10000.0, 1.0e-3, 0.95};
  p1_cfg.norm_anneal = {1.0e-3, 1.0e-3, 10000};
  p1_cfg.lr = {0.012, 1.0, 100000.0};
  p1_cfg.use_oos_trust_region = false;
  p1_cfg.use_geodesic = false;

  std::vector<double> p_init(P, 0.0);
  rng.fill_normal(p_init.data(), P, 0.0, 0.2);
  std::vector<double> p_a = p_init, p_b = p_init, p_c = p_init;
  EkSpringOptimizer opt_a(p1_cfg, blocks, P, p_a.data());
  EkSpringOptimizer opt_b(p1_cfg, blocks, P, p_b.data());
  EkSpringOptimizer opt_c(p1_cfg, blocks, P, p_c.data());

  for (int s = 0; s < 8; ++s) {
    core::Tensor<double> O_s({r, P}, false), O_sh({r, P}, false);
    rng.fill_normal(O_s.data(), O_s.size(), 0.0, 0.3);
    for (std::size_t i = 0; i < r; ++i) {
      for (std::size_t j = 0; j < P; ++j)
        O_sh(i, j) = O_s(i, j) + col_shift[j];
    }
    std::vector<double> g(P, 0.0);
    rng.fill_normal(g.data(), P, 0.0, 0.1);
    const double var = 0.5 + 0.05 * s;

    opt_a.step_from_subsample(p_a.data(), g.data(), O_s.matrix_view(), {}, B, false, -5.0, var);
    opt_b.step_from_subsample(p_b.data(), g.data(), O_sh.matrix_view(), {}, B, false, -5.0, var);
    opt_c.step_from_subsample(p_c.data(), g.data(), O_s.matrix_view(), {}, B, false, -5.0, var);

    if (s == 0) {
      // Flip eigenvector signs during warmup (t=1 < cov_warmup_steps=2 auto-flushes both rings,
      // then s=1..4 accumulate L=1..4 slots in opposite-sign eigenbases!):
      opt_c.estimator().flip_eigenbasis_signs_for_test(0, 0xCAFEBABEULL);
      opt_c.estimator().flip_eigenbasis_signs_for_test(1, 0x12345678ULL);
    }
    REQUIRE_TRUE(max_abs_diff(p_a.data(), p_b.data(), P) < 1.0e-11,
                 "CK-EKFAC + Ring must be shift-invariant under O -> O + c");
    REQUIRE_TRUE(max_abs_diff(p_a.data(), p_c.data(), P) < 1.0e-12,
                 "CK-EKFAC + Ring must be invariant under +/-1 eigenvector sign flips");
  }

  // NaN rollback leaves parameters unchanged and flushes ring safely:
  std::vector<double> p_before_nan = p_a;
  std::vector<double> g_nan(P, 0.0);
  g_nan[0] = std::numeric_limits<double>::quiet_NaN();
  const auto st_nan = opt_a.step_from_subsample(p_a.data(), g_nan.data(), O_raw.matrix_view(), {}, B, false, -5.0, 0.5);
  REQUIRE_TRUE(st_nan.nan_rolled_back && max_abs_diff(p_a.data(), p_before_nan.data(), P) == 0.0,
               "CK-EKFAC + Ring NaN rollback preserves params");
  // Next valid step after rollback must succeed cleanly:
  std::vector<double> g_ok(P, 0.05);
  const auto st_after =
      opt_a.step_from_subsample(p_a.data(), g_ok.data(), O_raw.matrix_view(), {}, B, false, -5.0, 0.5);
  REQUIRE_TRUE(!st_after.nan_rolled_back && std::isfinite(st_after.step_norm),
               "CK-EKFAC + Ring recovers cleanly after NaN rollback");
}

void test_res_optimizer() {
  // 1. Default `optim.optimizer = "res"` contract (H=16, r=128, K=2 VJP-Wiener, CK-EKFAC + CenteredShrink):
  FermiNetConfig cfg = presets::make_ch4();
  cfg.apply_cli_override("optim.optimizer=res");
  cfg.validate();

  REQUIRE_TRUE(cfg.optim.optimizer == "res", "RES optimizer name");
  REQUIRE_TRUE(cfg.optim.res.rnc_order == 2, "RES default K == 2");
  REQUIRE_TRUE(cfg.optim.res.subsample_size == 128, "RES default r == 128");
  REQUIRE_TRUE(cfg.optim.res.ring_slots == 16, "RES default H == 16");
  REQUIRE_TRUE(cfg.optim.res.ck_ekfac, "RES default CK-EKFAC == true");
  REQUIRE_TRUE(cfg.optim.res.ekfac_mode == EkfacMode::CenteredShrink, "RES default ekfac_mode == CenteredShrink");
  REQUIRE_NEAR(cfg.optim.res.centered_shrink_tau, 0.15, 1.0e-15, "RES default centered_shrink_tau == 0.15");
  REQUIRE_TRUE(cfg.optim.res.eig_update_every == 0, "RES default eig_update_every == 0 (auto)");
  REQUIRE_TRUE(cfg.optim.res.resolved_eig_update_every() == 500, "RES auto eig_update_every(H=16) == 500");
  REQUIRE_TRUE(cfg.optim.res.cov_warmup_steps == 0, "RES default cov_warmup_steps == 0");
  REQUIRE_NEAR(cfg.optim.lr.rate, 0.05, 1.0e-15, "RES default lr == 0.05");
  REQUIRE_NEAR(cfg.optim.res.damping.damping, 5.0e-4, 1.0e-15, "RES default damping == 5e-4");
  REQUIRE_NEAR(cfg.optim.res.damping.damping_min, 1.0e-4, 1.0e-15, "RES default min_damping == 1e-4");
  REQUIRE_NEAR(cfg.optim.res.damping.damping_decay, 1.5, 1.0e-15, "RES default damping_decay == 1.5");
  REQUIRE_NEAR(cfg.optim.res.damping.damping_delay, 5000.0, 1.0e-15, "RES default damping_delay == 5000");
  REQUIRE_NEAR(cfg.optim.res.norm_anneal.nc_init, 2.0e-3, 1.0e-15, "RES default nc_init == 2e-3");
  REQUIRE_NEAR(cfg.optim.res.norm_anneal.nc_min, 5.0e-4, 1.0e-15, "RES default nc_min == 5e-4");
  REQUIRE_TRUE(cfg.optim.res.geodesic_full_batch_vjp && cfg.optim.res.geodesic_self_curvature &&
                   cfg.optim.res.geodesic_compare_tangent && cfg.optim.res.geodesic_oos_guard,
               "RES default VJP-Wiener + Self2pt + OOS-Cmp enabled");
  REQUIRE_NEAR(cfg.optim.res.geodesic_damping, 0.1, 1.0e-15, "RES default geodesic_damping == 0.1");
  REQUIRE_TRUE(cfg.optim.res.geodesic_warmup_steps == 25, "RES default geodesic_warmup_steps == 25");
  REQUIRE_TRUE(cfg.optim.res.geodesic_vjp_batch_size == 1024, "RES default geodesic_vjp_batch_size == 1024");

  const EkSpringConfig ec_def = cfg.optim.resolved_ekspring_config();
  REQUIRE_TRUE(ec_def.use_geodesic && ec_def.geodesic_guard.order == 2 && ec_def.subsample_size == 128 &&
                   ec_def.ring_slots == 16 && ec_def.centered_marginal_kfac &&
                   ec_def.ekfac_mode == EkfacMode::CenteredShrink && ec_def.use_pi_damping &&
                   ec_def.subsample_mode == SubsampleMode::Contiguous && ec_def.eig_update_every == 500,
               "RES default resolved EkSpringConfig (H=16)");
  REQUIRE_NEAR(ec_def.centered_shrink_tau, 0.15, 1.0e-15, "RES resolved centered_shrink_tau");
  REQUIRE_NEAR(ec_def.ring_decay, 0.95, 1.0e-15, "RES armed ring_decay");
  REQUIRE_NEAR(ec_def.ring_geodesic_sigma_fs, 0.10, 1.0e-15, "RES armed ring_geodesic_sigma_fs");

  // Lowering H -> 1 via concise paper-symbol alias (`H`) automatically switches eig_update_every -> 25:
  cfg.apply_cli_override("optim.res.H=1");
  cfg.apply_cli_override("optim.res.r=256");
  cfg.apply_cli_override("optim.res.K=1");
  cfg.validate();
  REQUIRE_TRUE(cfg.optim.res.ring_slots == 1 && cfg.optim.res.subsample_size == 256 && cfg.optim.res.rnc_order == 1,
               "RES concise aliases H/r/K parsed");
  REQUIRE_TRUE(cfg.optim.res.resolved_eig_update_every() == 25, "RES auto eig_update_every(H=1) == 25");
  const EkSpringConfig ec_k1 = cfg.optim.resolved_ekspring_config();
  REQUIRE_TRUE(!ec_k1.use_geodesic && ec_k1.geodesic_guard.order == 1 && ec_k1.ring_slots == 1 &&
                   ec_k1.subsample_size == 256 && ec_k1.eig_update_every == 25,
               "RES K=1 disables geodesic and H=1 auto-selects eig_update_every=25");

  // Explicit eig_update_every & centered_shrink_tau override + JSON round-trip:
  cfg.apply_cli_override("optim.res.H=16");
  cfg.apply_cli_override("optim.res.eig_update_every=100");
  cfg.apply_cli_override("optim.res.rnc_order=2");
  cfg.apply_cli_override("optim.res.centered_marginal_kfac=false");
  cfg.apply_cli_override("optim.res.centered_shrink_tau=0.25");
  const FermiNetConfig rt = FermiNetConfig::from_json(cfg.to_json());
  rt.validate();
  REQUIRE_TRUE(rt.optim.optimizer == "res" && rt.optim.res.rnc_order == 2 && rt.optim.res.subsample_size == 256 &&
                   rt.optim.res.ring_slots == 16 && !rt.optim.res.ck_ekfac &&
                   rt.optim.res.resolved_eig_update_every() == 100,
               "RES JSON round-trip preserves all fields");
  REQUIRE_NEAR(rt.optim.res.centered_shrink_tau, 0.25, 1.0e-15, "RES JSON round-trip preserves centered_shrink_tau");

  // 2. `apply_res_preset` (default H=16 universal vs explicit H=1 single-factor ablation):
  FermiNetConfig p_def = presets::make_ch4();
  presets::apply_res_preset(p_def);
  p_def.validate();
  REQUIRE_TRUE(p_def.optim.optimizer == "res" && p_def.optim.res.ring_slots == 16 &&
                   p_def.optim.res.subsample_size == 128 && p_def.optim.res.rnc_order == 2 &&
                   p_def.optim.res.ck_ekfac && p_def.optim.res.ekfac_mode == EkfacMode::CenteredShrink &&
                   p_def.optim.res.resolved_eig_update_every() == 500 && p_def.optim.clip_median,
               "apply_res_preset() default H=16 core params");
  REQUIRE_NEAR(p_def.optim.lr.rate, 0.05, 1.0e-15, "apply_res_preset() lr");
  REQUIRE_NEAR(p_def.optim.lr.delay, 10000.0, 1.0e-15, "apply_res_preset() lr.delay");
  REQUIRE_NEAR(p_def.optim.res.damping.damping, 5.0e-4, 1.0e-15, "apply_res_preset() damping");
  REQUIRE_NEAR(p_def.optim.res.damping.damping_min, 1.0e-4, 1.0e-15, "apply_res_preset() min_damping");
  REQUIRE_NEAR(p_def.optim.res.damping.damping_decay, 1.5, 1.0e-15, "apply_res_preset() damping_decay");
  REQUIRE_NEAR(p_def.optim.ema_decay, 0.999, 1.0e-15, "apply_res_preset() ema on");
  REQUIRE_TRUE(p_def.optim.ema_start_step == 0, "apply_res_preset() ema_start_step == 0");

  FermiNetConfig p_h1 = presets::make_ch4();
  presets::apply_res_preset(p_h1, /*ring_slots=*/1, /*subsample_size=*/128, /*rnc_order=*/2,
                            /*ck_ekfac=*/true);
  p_h1.validate();
  REQUIRE_TRUE(p_h1.optim.optimizer == "res" && p_h1.optim.res.ring_slots == 1 &&
                   p_h1.optim.res.resolved_eig_update_every() == 25,
               "apply_res_preset(H=1) single-step cadence");
  REQUIRE_NEAR(p_h1.optim.lr.rate, 0.05, 1.0e-15, "apply_res_preset(H=1) unified lr");
  REQUIRE_NEAR(p_h1.optim.res.damping.damping, 5.0e-4, 1.0e-15, "apply_res_preset(H=1) unified damping");
  REQUIRE_NEAR(p_h1.optim.res.damping.damping_decay, 1.5, 1.0e-15, "apply_res_preset(H=1) unified damping_decay");
  REQUIRE_NEAR(p_h1.optim.ema_decay, 0.999, 1.0e-15, "apply_res_preset(H=1) unified ema");

  // 3. Validation guards:
  auto expect_invalid = [&](const std::string& ov, const char* msg) {
    FermiNetConfig bad = p_def;
    bool threw = false;
    try {
      bad.apply_cli_override(ov);
      bad.validate();
    } catch (...) {
      threw = true;
    }
    REQUIRE_TRUE(threw, msg);
  };
  expect_invalid("optim.res.K=0", "RES K=0 must throw");
  expect_invalid("optim.res.K=3", "RES K=3 must throw");
  expect_invalid("optim.res.r=0", "RES r=0 must throw");
  expect_invalid("optim.res.H=0", "RES H=0 must throw");
  expect_invalid("optim.res.H=65", "RES H=65 must throw");
  expect_invalid("optim.res.eig_update_every=-1", "RES eig_update_every=-1 must throw");
  expect_invalid("optim.res.centered_shrink_tau=-0.1", "RES negative centered_shrink_tau must throw");
  expect_invalid("optim.res.centered_shrink_tau=1.5", "RES centered_shrink_tau>1 must throw");
  expect_invalid("optim.objective=wqmc", "RES + wqmc must throw");
  expect_invalid("network.spinor=true", "RES + 2c spinor must throw");

  // 4. EXACT dense P x P verification of Ring RNC K=2 geodesic solve (directly guards `1/sw_cur` fix!):
  //    Solves `[(1-alpha) M_k + alpha sum_s w_s J_s^T J_s] Delta_2 = -alpha J_cur^T F2_bar`
  //    in primal parameter space (NO Woodbury) and verifies `2*(delta_K2 - delta_K1)` matches < 1e-11!
  {
    std::vector<ParamBlockMeta> blocks;
    std::size_t off = 0;
    {
      ParamBlockMeta b;
      b.name = "dense0";
      b.kfac_type = ParamBlockType::DenseKronecker;
      b.offset = off;
      b.in_dim = 4;
      b.out_dim = 3;
      b.size = 15;
      b.has_bias = true;
      b.bias_offset = off + 12;
      b.shape = {4, 3};
      blocks.push_back(b);
      off += 15;
    }
    {
      ParamBlockMeta b;
      b.name = "scale0";
      b.kfac_type = ParamBlockType::ScaleShiftDiagonal;
      b.offset = off;
      b.size = 5;
      blocks.push_back(b);
      off += 5;
    }
    const std::size_t P = off;
    const std::size_t r = 6;
    const std::size_t H = 4;
    const std::size_t B = 32;

    ResConfig rc{};
    rc.rnc_order = 2;
    rc.subsample_size = r;
    rc.ring_slots = H;
    rc.ck_ekfac = true;
    rc.ekfac_mode = EkfacMode::Raw;
    rc.use_pi_damping = false;  // exact diagonal M_k in eigenbasis for closed-form dense P x P check
    rc.alpha = {0.35, AlphaScheduleMode::Fixed, 0.35, 1.0, 10000.0};
    rc.damping = {1.0e-2, DampingMode::Fixed, 1.0e-2, 100.0, 0.0, 10000.0, 1.0e-3, 0.95};
    rc.momentum = {0.85, 0.85, 0};
    rc.momentum_gain_mode = MomentumGainMode::UnitEma;
    rc.cov_update_every = 100;
    rc.eig_update_every = 200;
    rc.cov_warmup_steps = 0;
    rc.ring_decay = 0.85;
    rc.ring_geodesic_sigma_fs = 0.0;
    rc.use_oos_trust_region = false;
    rc.norm_anneal = {100.0, 100.0, 1000};
    rc.lr = {0.02, 1.0, 100000.0};
    rc.geodesic_max_ratio = 100.0;  // unclamped geo_scale == 1.0 so exact magnitude is tested!
    rc.geodesic_warmup_steps = 7;   // fires ONLY at step t=7 (after t=4 cold-start flush -> ring_L == 4!)
    rc.geodesic_full_batch_vjp = false;
    rc.geodesic_self_curvature = false;
    rc.geodesic_compare_tangent = false;
    rc.geodesic_oos_guard = false;
    rc.geodesic_damping = 0.0;
    rc.geodesic_guard.min_ess = 0.0;
    rc.geodesic_guard.max_defect = 0.0;

    ResConfig rc_k1 = rc;
    rc_k1.rnc_order = 1;

    struct RecordingCurve final : public RncCurveEvaluator {
      std::size_t r_w, P_w;
      mutable std::vector<double> last_f2;
      RecordingCurve(std::size_t rr, std::size_t pp) : r_w(rr), P_w(pp) {}
      std::size_t num_walkers() const noexcept override { return r_w; }
      std::size_t num_params() const noexcept override { return P_w; }
      bool is_complex() const noexcept override { return false; }
      void eval_log_psi(const double*, double* re_out, double*) const override { std::fill(re_out, re_out + r_w, 0.0); }
      void eval_d2_log_psi(const double*, const double* v1, const double* v2, double* f2_re, double*) const override {
        double dot = 0.0;
        for (std::size_t j = 0; j < P_w; ++j)
          dot += v1[j] * v2[j];
        last_f2.assign(r_w, 0.0);
        for (std::size_t i = 0; i < r_w; ++i) {
          f2_re[i] = (0.3 + 0.17 * static_cast<double>(i + 1)) * (dot + 0.05 * static_cast<double>(i));
          last_f2[i] = f2_re[i];
        }
      }
      void eval_d3_curve_log_psi(const double*, const double*, const double*, double* f3_re, double*) const override {
        std::fill(f3_re, f3_re + r_w, 0.0);
      }
      void eval_weighted_hvp(const double*, const double*, const double*, const double*, double* out) const override {
        std::fill(out, out + P_w, 0.0);
      }
    };

    core::PCG64 rng(0x52455332ULL);
    std::vector<double> p0(P, 0.0);
    rng.fill_normal(p0.data(), P, 0.0, 0.25);
    std::vector<double> p_k1 = p0, p_k2 = p0;

    EkSpringOptimizer opt_k1(rc_k1.to_ekspring_config(), blocks, P, p_k1.data());
    EkSpringOptimizer opt_k2(rc.to_ekspring_config(), blocks, P, p_k2.data());
    RecordingCurve curve(r, P);

    std::vector<core::Tensor<double>> Os(8);
    std::vector<std::vector<double>> gs(8, std::vector<double>(P, 0.0));
    for (int s = 0; s < 8; ++s) {
      Os[s].resize({r, P}, false);
      rng.fill_normal(Os[s].data(), Os[s].size(), 0.0, 0.4);
      rng.fill_normal(gs[s].data(), P, 0.0, 0.15);
    }

    std::vector<std::vector<double>> m_diag_hist(H);
    const double beta_ek = rc.ekfac_ema_decay;
    const double lam_t = rc.damping.damping;
    auto capture_m_diag = [&]() {
      const double bias_ek = 1.0 - std::pow(beta_ek, static_cast<double>(opt_k1.state().ekfac_step));
      std::vector<double> md(P, 0.0);
      for (std::size_t j = 0; j < P; ++j) {
        md[j] = std::max(opt_k1.state().ekfac_diag_ema[j] / std::max(bias_ek, 1.0e-12) + lam_t, 1.0e-12);
      }
      return md;
    };

    for (int s = 0; s < 7; ++s) {
      opt_k1.step_from_subsample(p_k1.data(), gs[s].data(), Os[s].matrix_view(), {}, B, false, -5.0, 0.5, nullptr,
                                 nullptr, &curve);
      opt_k2.step_from_subsample(p_k2.data(), gs[s].data(), Os[s].matrix_view(), {}, B, false, -5.0, 0.5, nullptr,
                                 nullptr, &curve);
      if (s >= 4)
        m_diag_hist[static_cast<std::size_t>(s - 4)] = capture_m_diag();
    }
    REQUIRE_TRUE(max_abs_diff(p_k1.data(), p_k2.data(), P) == 0.0,
                 "RES K=1 and K=2 identical prior to geodesic step t=7");

    const auto st_k1 = opt_k1.step_from_subsample(p_k1.data(), gs[7].data(), Os[7].matrix_view(), {}, B, false, -5.0,
                                                  0.5, nullptr, nullptr, &curve);
    const auto st_k2 = opt_k2.step_from_subsample(p_k2.data(), gs[7].data(), Os[7].matrix_view(), {}, B, false, -5.0,
                                                  0.5, nullptr, nullptr, &curve);
    m_diag_hist[3] = capture_m_diag();
    REQUIRE_TRUE(st_k1.rnc.accel_scale == 0.0 && st_k1.rnc.d2_norm_sq == 0.0, "RES K=1 has zero geodesic acceleration");
    REQUIRE_NEAR(st_k2.rnc.accel_scale, 1.0, 1.0e-15, "RES K=2 unclamped geo_scale == 1.0");

    std::vector<double> delta2_meas(P, 0.0);
    double d2_norm = 0.0;
    for (std::size_t j = 0; j < P; ++j) {
      delta2_meas[j] = 2.0 * (p_k2[j] - p_k1[j]);
      d2_norm += delta2_meas[j] * delta2_meas[j];
    }
    REQUIRE_TRUE(std::sqrt(d2_norm) > 1.0e-6, "RES K=2 Ring geodesic delta2 must be non-trivial");

    // Reconstruct exact dense whitened P x P matrix `M_w = rho_t I + sum_s w_s A_s^T A_s`
    // and exact RHS `-A_cur^T F2_bar` (unweighted by sw_cur!) with NO Woodbury identity:
    std::vector<double> sw;
    compute_ring_slot_weights(H, 3, H, rc.ring_decay, 0.0, {}, sw);
    REQUIRE_TRUE(sw[3] < 0.65, "H=4 current slot sw_cur < 0.65 (bug would cause >2.4x error)");
    const double rho_t = (1.0 - rc.alpha.alpha) / rc.alpha.alpha;
    const double inv_sqrt_rm1 = 1.0 / std::sqrt(static_cast<double>(r - 1));
    core::Tensor<double> M_w({P, P}, true);
    for (std::size_t j = 0; j < P; ++j)
      M_w(j, j) = rho_t;

    std::vector<core::Tensor<double>> A_ring(H);
    for (std::size_t slot = 0; slot < H; ++slot) {
      const auto& O_s = Os[4 + slot];
      A_ring[slot].resize({r, P}, false);
      std::vector<double> mu(P, 0.0);
      for (std::size_t i = 0; i < r; ++i) {
        for (std::size_t j = 0; j < P; ++j)
          mu[j] += O_s(i, j) / static_cast<double>(r);
      }
      for (std::size_t i = 0; i < r; ++i) {
        std::vector<double> row_bar(P, 0.0), row_eig(P, 0.0);
        for (std::size_t j = 0; j < P; ++j)
          row_bar[j] = (O_s(i, j) - mu[j]) * inv_sqrt_rm1;
        opt_k1.estimator().project_to_eigenbasis(row_bar.data(), row_eig.data());
        for (std::size_t j = 0; j < P; ++j) {
          A_ring[slot](i, j) = row_eig[j] / std::sqrt(m_diag_hist[slot][j]);
        }
      }
      const double w_s = sw[slot] * sw[slot];
      for (std::size_t i = 0; i < P; ++i) {
        for (std::size_t j = 0; j < P; ++j) {
          double acc = 0.0;
          for (std::size_t k = 0; k < r; ++k)
            acc += A_ring[slot](k, i) * A_ring[slot](k, j);
          M_w(i, j) += w_s * acc;
        }
      }
    }

    double f2_mean = 0.0;
    for (double v : curve.last_f2)
      f2_mean += v;
    f2_mean /= static_cast<double>(r);
    std::vector<double> F2_bar_cur(r, 0.0);
    for (std::size_t i = 0; i < r; ++i)
      F2_bar_cur[i] = (curve.last_f2[i] - f2_mean) * inv_sqrt_rm1;
    std::vector<double> rhs2_w(P, 0.0);
    for (std::size_t j = 0; j < P; ++j) {
      double acc = 0.0;
      for (std::size_t i = 0; i < r; ++i)
        acc += A_ring[3](i, j) * F2_bar_cur[i];
      rhs2_w[j] = -acc;
    }

    std::vector<double> u2_exact(P, 0.0);
    const int chol_info = core::linalg::cholesky_solve_vec(M_w.matrix_view(), rhs2_w.data(), u2_exact.data(), 0.0);
    REQUIRE_TRUE(chol_info == 0, "Dense P x P M_w Cholesky must succeed");
    std::vector<double> u2_unw(P, 0.0), delta2_exact(P, 0.0);
    for (std::size_t j = 0; j < P; ++j)
      u2_unw[j] = u2_exact[j] / std::sqrt(m_diag_hist[3][j]);
    opt_k1.estimator().lift_from_eigenbasis(u2_unw.data(), delta2_exact.data());

    const double err_d2 = max_abs_diff(delta2_meas.data(), delta2_exact.data(), P);
    std::printf("  [RES H=4 Ring RNC Dense Check] sw_cur=%.4f | max_err=%.3e | ||d2||=%.3e\n", sw[3], err_d2,
                std::sqrt(d2_norm));
    REQUIRE_TRUE(err_d2 < 1.0e-11, "RES H=4 Ring RNC geodesic delta2 must match exact dense P x P solve (< 1e-11)");
  }

  // 5. Checkpoint cross-family compatibility (`res` <-> `ekspring`):
  {
    const std::string path = "/tmp/test_res_ckpt_compat.npz";
    CheckpointPayload pl;
    pl.step = 10;
    pl.optimizer_type = "res";
    pl.sampler_kernel = "unr_ghmc";
    pl.params = {1.0, 2.0, 3.0, 4.0};
    pl.positions = core::Tensor<double>({1, 6}, false);
    for (std::size_t i = 0; i < 6; ++i)
      pl.positions[i] = 0.1 * static_cast<double>(i + 1);
    core::Tensor<double> vel({4}, true);
    core::Tensor<double> ck({1}, false);
    ck[0] = 1.0;
    pl.opt_tensors["ekspring_velocity"] = std::move(vel);
    pl.opt_tensors["ekspring_ck_mode"] = std::move(ck);
    save_checkpoint_npz(path, pl);

    const auto r_same = load_checkpoint_npz(path, 1, "res", 4, "unr_ghmc");
    const auto r_cross = load_checkpoint_npz(path, 1, "ekspring", 4, "unr_ghmc");
    REQUIRE_TRUE(r_same.restored && r_same.opt_state_compatible, "res -> res ckpt compatible");
    REQUIRE_TRUE(r_cross.restored && r_cross.opt_state_compatible, "res -> ekspring ckpt compatible");
    std::remove(path.c_str());
  }
}

// =============================================================================
// Test 9: Independent Analytical Fubini-Study Metric & Christoffel Geodesic
// =============================================================================
// Curved 2-parameter Gaussian family on x in R:
//   alpha(theta) = exp(theta_0 + 0.5 * theta_1),   mu(theta) = theta_1 + 0.5 * theta_0^2,
//   log|psi_theta(x)| = -0.5 * alpha(theta) * (x - mu(theta))^2
//                       + (kappa / 6) * (theta_0 - theta_0^*)^2 * (x - mu^*)^3.
// At theta = theta^*:
//   - Exact Born density is N(mu^*, sigma^2 = 1/(2 alpha^*)), z = (x - mu^*)/sigma ~ N(0,1).
//   - Scores: O_i(x) = -(a_i/4) z^2 + m_i sqrt(alpha^*/2) z, a = (1, 0.5), m = (theta_0^*, 1).
//   - Exact non-diagonal Fubini-Study metric:
//       g_{ij}(theta^*) = (1/8) a_i a_j + (alpha^*/2) m_i m_j.
//   - Exact 2nd-order RNC Christoffel symbols Gamma^k_{ij} = g^{kl} Cov(O_l, d_i d_j log|psi|):
//       Gamma_{k,ij} = (1/8) a_k a_i a_j
//                    + (alpha^*/2) m_k (a_i m_j + a_j m_i + delta_{i0} delta_{j0})
//                    + (kappa / (4 alpha^*)) m_k delta_{i0} delta_{j0}.
//   - kappa = 0 gives purely tangential 2nd derivative (manifold defect drops O(eta) -> O(eta^2));
//     kappa > 0 injects a non-zero normal Hermite-3 component testing exact FS projection.

class CurvedGaussianWavefunction final : public Wavefunction {
 public:
  CurvedGaussianWavefunction(double theta0_star, double theta1_star, double kappa)
      : theta0_star_(theta0_star),
        theta1_star_(theta1_star),
        mu_star_(theta1_star + 0.5 * theta0_star * theta0_star),
        kappa_(kappa),
        params_{theta0_star, theta1_star} {
    sys_.ndim = 3;
    sys_.nspins = {1, 0};
    sys_.atoms = {Atom("H", 1, {0.0, 0.0, 0.0})};
    blocks_.push_back(ParamBlockMeta{"gaussian/params", 0, 2, 0, 0, 1, false, 0, false, ParamBlockType::Diagonal, {2}});
  }

  const SystemSpec& system() const noexcept override { return sys_; }
  bool is_complex() const noexcept override { return false; }
  std::size_t num_params() const noexcept override { return 2; }
  const std::vector<ParamBlockMeta>& param_blocks() const noexcept override { return blocks_; }

  void get_params(double* out) const override {
    out[0] = params_[0];
    out[1] = params_[1];
  }
  void set_params(const double* in) override {
    params_[0] = in[0];
    params_[1] = in[1];
  }

  PsiVal eval_log_psi(core::ConstMatrixView R, core::Arena& /*arena*/) const override {
    const double x = R(0, 0);
    const double th0 = params_[0];
    const double th1 = params_[1];
    const double alpha = std::exp(th0 + 0.5 * th1);
    const double mu = th1 + 0.5 * th0 * th0;
    const double d = x - mu;
    const double ds = x - mu_star_;
    const double dt0 = th0 - theta0_star_;
    const double lp = -0.5 * alpha * d * d + (kappa_ / 6.0) * dt0 * dt0 * ds * ds * ds;
    return PsiVal{1.0, lp, false};
  }

  JetEvalResult eval_jet(core::ConstMatrixView R, double*, double*, core::Arena& arena, const double*) const override {
    JetEvalResult res;
    res.psi = eval_log_psi(R, arena);
    return res;
  }

  PsiVal eval_param_grad(core::ConstMatrixView R,
                         double* dtheta_re,
                         double* /*dtheta_im*/,
                         core::Arena& arena,
                         KfacBlockAccumulator* kfac_acc) const override {
    const double x = R(0, 0);
    const double th0 = params_[0];
    const double th1 = params_[1];
    const double alpha = std::exp(th0 + 0.5 * th1);
    const double mu = th1 + 0.5 * th0 * th0;
    const double d = x - mu;
    const double ds = x - mu_star_;
    const double dt0 = th0 - theta0_star_;
    const double g0 = -0.5 * alpha * d * d + alpha * d * th0 + (kappa_ / 3.0) * dt0 * ds * ds * ds;
    const double g1 = -0.25 * alpha * d * d + alpha * d;
    if (dtheta_re != nullptr) {
      dtheta_re[0] = g0;
      dtheta_re[1] = g1;
    }
    if (kfac_acc != nullptr) {
      const double g[2] = {g0, g1};
      kfac_acc->accumulate_diagonal(0, g, nullptr, 2);
    }
    return eval_log_psi(R, arena);
  }

 private:
  SystemSpec sys_;
  std::vector<ParamBlockMeta> blocks_;
  double theta0_star_ = 0.0;
  double theta1_star_ = 0.0;
  double mu_star_ = 0.0;
  double kappa_ = 0.0;
  std::vector<double> params_;
};

// Exact 16-point equal-weight symmetric Gaussian quadrature matching E[z^m] for m=1..5 to 1e-15.
std::vector<double> make_exact_gaussian_quadrature_16() {
  const double v2[6] = {0.05, 0.15, 0.25, 0.40, 0.60, 0.85};
  double s1 = 0.0, s2 = 0.0;
  for (double u2 : v2) {
    s1 += u2;
    s2 += u2 * u2;
  }
  const double rem1 = 8.0 - s1;   // 5.70
  const double rem2 = 24.0 - s2;  // 22.67
  const double prod = 0.5 * (rem1 * rem1 - rem2);
  const double disc = std::sqrt(rem1 * rem1 - 4.0 * prod);
  const double u7_sq = 0.5 * (rem1 - disc);
  const double u8_sq = 0.5 * (rem1 + disc);
  const double pos_u[8] = {std::sqrt(v2[0]), std::sqrt(v2[1]), std::sqrt(v2[2]), std::sqrt(v2[3]),
                           std::sqrt(v2[4]), std::sqrt(v2[5]), std::sqrt(u7_sq), std::sqrt(u8_sq)};
  std::vector<double> zs;
  zs.reserve(16);
  for (int i = 0; i < 8; ++i) {
    zs.push_back(-pos_u[i]);
    zs.push_back(+pos_u[i]);
  }
  return zs;
}

void test_analytical_fubini_study_and_christoffel_geodesic() {
  const std::vector<double> zs = make_exact_gaussian_quadrature_16();
  const std::size_t B = zs.size();
  REQUIRE_TRUE(B == 16, "Exact 16-point Gaussian quadrature size");
  double m1 = 0.0, m2 = 0.0, m3 = 0.0, m4 = 0.0, m5 = 0.0;
  for (double z : zs) {
    const double z2 = z * z;
    m1 += z;
    m2 += z2;
    m3 += z2 * z;
    m4 += z2 * z2;
    m5 += z2 * z2 * z;
  }
  const double inv_b = 1.0 / static_cast<double>(B);
  REQUIRE_NEAR(m1 * inv_b, 0.0, 1.0e-15, "Gaussian quad m1 == 0");
  REQUIRE_NEAR(m2 * inv_b, 1.0, 1.0e-15, "Gaussian quad m2 == 1");
  REQUIRE_NEAR(m3 * inv_b, 0.0, 1.0e-15, "Gaussian quad m3 == 0");
  REQUIRE_NEAR(m4 * inv_b, 3.0, 1.0e-14, "Gaussian quad m4 == 3");
  REQUIRE_NEAR(m5 * inv_b, 0.0, 1.0e-14, "Gaussian quad m5 == 0");

  const double th0_star = 0.3;
  const double th1_star = -0.4;
  const double alpha_star = std::exp(th0_star + 0.5 * th1_star);
  const double mu_star = th1_star + 0.5 * th0_star * th0_star;
  const double sigma = 1.0 / std::sqrt(2.0 * alpha_star);
  const double omega = 1.5;
  const double eta = 0.05;

  // Exact analytical Fubini-Study metric g_{ij}(theta^*) and its inverse g^{ij}:
  const double a[2] = {1.0, 0.5};
  const double m[2] = {th0_star, 1.0};
  double g_mat[2][2]{};
  for (int i = 0; i < 2; ++i) {
    for (int j = 0; j < 2; ++j) {
      g_mat[i][j] = 0.125 * a[i] * a[j] + 0.5 * alpha_star * m[i] * m[j];
    }
  }
  REQUIRE_TRUE(std::abs(g_mat[0][1]) > 0.1, "Analytical FS metric must be genuinely non-diagonal");
  const double det_g = g_mat[0][0] * g_mat[1][1] - g_mat[0][1] * g_mat[1][0];
  double g_inv[2][2]{
      {g_mat[1][1] / det_g, -g_mat[0][1] / det_g},
      {-g_mat[1][0] / det_g, g_mat[0][0] / det_g},
  };

  // Exact 1D harmonic oscillator local energy & VMC gradient grad_all = (1/2) nabla E(theta^*):
  double grad_exact[2]{};
  for (int i = 0; i < 2; ++i) {
    const double dE_di =
        (0.25 * alpha_star - 0.25 * omega * omega / alpha_star) * a[i] + omega * omega * mu_star * m[i];
    grad_exact[i] = 0.5 * dE_di;
  }

  double delta1_exact[2]{};
  for (int k = 0; k < 2; ++k) {
    delta1_exact[k] = -eta * (g_inv[k][0] * grad_exact[0] + g_inv[k][1] * grad_exact[1]);
  }
  const double d1_ref_norm = std::hypot(delta1_exact[0], delta1_exact[1]);
  REQUIRE_TRUE(d1_ref_norm > 1.0e-3, "Analytical natural gradient step must be non-trivial");

  core::Tensor<double> pos({B, 3}, true);
  std::vector<double> el_re(B, 0.0);
  double e_mean = 0.0;
  for (std::size_t b = 0; b < B; ++b) {
    const double x = mu_star + sigma * zs[b];
    pos(b, 0) = x;
    const double dx = x - mu_star;
    el_re[b] = 0.5 * alpha_star - 0.5 * alpha_star * alpha_star * dx * dx + 0.5 * omega * omega * x * x;
    e_mean += el_re[b] * inv_b;
  }

  for (double kappa : {0.0, 1.5}) {
    CurvedGaussianWavefunction wf(th0_star, th1_star, kappa);
    const std::size_t P = wf.num_params();
    core::Tensor<double> O_mat({B, P}, false);
    core::Arena arena;
    for (std::size_t b = 0; b < B; ++b) {
      arena.reset();
      core::ConstMatrixView R_b(pos.matrix_view().row_ptr(b), 1, 3);
      wf.eval_param_grad(R_b, O_mat.matrix_view().row_ptr(b), nullptr, arena, nullptr);
    }

    // Verify empirical covariance matches exact analytical FS metric g_{ij} and VMC gradient:
    double O_mean[2] = {0.0, 0.0};
    for (std::size_t b = 0; b < B; ++b) {
      O_mean[0] += O_mat(b, 0) * inv_b;
      O_mean[1] += O_mat(b, 1) * inv_b;
    }
    double g_emp[2][2]{};
    double grad_emp[2]{};
    for (std::size_t b = 0; b < B; ++b) {
      const double o0 = O_mat(b, 0) - O_mean[0];
      const double o1 = O_mat(b, 1) - O_mean[1];
      g_emp[0][0] += o0 * o0 * inv_b;
      g_emp[0][1] += o0 * o1 * inv_b;
      g_emp[1][0] += o1 * o0 * inv_b;
      g_emp[1][1] += o1 * o1 * inv_b;
      grad_emp[0] += (el_re[b] - e_mean) * O_mat(b, 0) * inv_b;
      grad_emp[1] += (el_re[b] - e_mean) * O_mat(b, 1) * inv_b;
    }
    for (int i = 0; i < 2; ++i) {
      REQUIRE_NEAR(grad_emp[i], grad_exact[i], 1.0e-13, "Empirical VMC gradient matches exact analytical (1/2) dE");
      for (int j = 0; j < 2; ++j) {
        REQUIRE_NEAR(g_emp[i][j], g_mat[i][j], 1.0e-13, "Empirical Cov(O_i, O_j) matches analytical FS metric");
      }
    }

    // Exact closed-form Christoffel symbols Gamma^k_{ij} = g^{kl} Cov(O_l, d_i d_j log|psi|):
    double gamma_lower[2][2][2]{};
    for (int k = 0; k < 2; ++k) {
      for (int i = 0; i < 2; ++i) {
        for (int j = 0; j < 2; ++j) {
          const double d00 = (i == 0 && j == 0) ? 1.0 : 0.0;
          gamma_lower[k][i][j] = 0.125 * a[k] * a[i] * a[j] +
                                 0.5 * alpha_star * m[k] * (a[i] * m[j] + a[j] * m[i] + d00) +
                                 (kappa / (4.0 * alpha_star)) * m[k] * d00;
        }
      }
    }
    double delta2_exact[2] = {0.0, 0.0};
    for (int k = 0; k < 2; ++k) {
      for (int i = 0; i < 2; ++i) {
        for (int j = 0; j < 2; ++j) {
          const double gamma_k_ij = g_inv[k][0] * gamma_lower[0][i][j] + g_inv[k][1] * gamma_lower[1][i][j];
          delta2_exact[k] -= gamma_k_ij * delta1_exact[i] * delta1_exact[j];
        }
      }
    }
    const double d2_ref_norm = std::hypot(delta2_exact[0], delta2_exact[1]);
    REQUIRE_TRUE(d2_ref_norm > 1.0e-4, "Analytical Christoffel geodesic acceleration must be non-trivial");

    // Configure EkSpringOptimizer in exact unregularized FS limit (alpha -> 1, no clipping/damping):
    EkSpringConfig base_cfg;
    base_cfg.subsample_size = B;
    base_cfg.centered_marginal_kfac = false;
    base_cfg.alpha = {1.0, AlphaScheduleMode::Fixed, 1.0, 1.0, 10000.0};
    base_cfg.damping = {1.0e-2, DampingMode::Fixed, 1.0e-2, 100.0, 0.0, 10000.0, 1.0e-3, 0.95};
    base_cfg.use_ekfac = false;
    base_cfg.use_pi_damping = false;
    base_cfg.momentum = {0.0, 0.0, 0};
    base_cfg.momentum_gain_mode = MomentumGainMode::Calibrated;
    base_cfg.trust_region_mode = TrustRegionMetric::None;
    base_cfg.use_oos_trust_region = false;
    base_cfg.lr = {eta, 0.0, 10000.0};
    base_cfg.ring_slots = 1;
    base_cfg.geodesic_clip_mad = 0.0;
    base_cfg.geodesic_damping = 0.0;
    base_cfg.geodesic_self_curvature = true;
    base_cfg.geodesic_warmup_steps = 0;
    base_cfg.geodesic_max_ratio = 100.0;
    base_cfg.geodesic_guard.min_ess = 0.0;
    base_cfg.geodesic_guard.max_defect = 0.0;

    // 1. Natural gradient step (K=1):
    EkSpringConfig cfg_k1 = base_cfg;
    cfg_k1.use_geodesic = false;
    std::vector<double> p_k1 = {th0_star, th1_star};
    EkSpringOptimizer opt_k1(cfg_k1, wf.param_blocks(), P, p_k1.data());
    opt_k1.step_from_subsample(p_k1.data(), grad_exact, O_mat.matrix_view(), {}, B, false, e_mean, 0.1);
    const double delta1_meas[2] = {p_k1[0] - th0_star, p_k1[1] - th1_star};
    const double d1_rel_err =
        std::hypot(delta1_meas[0] - delta1_exact[0], delta1_meas[1] - delta1_exact[1]) / d1_ref_norm;
    REQUIRE_TRUE(d1_rel_err < 1.0e-5, "CPU EkSpring natural gradient must match exact -eta * g^{-1} grad within 1e-5");

    // 2. 2nd-order RNC geodesic acceleration (K=2), testing BOTH full-batch VJP and subsample paths:
    WavefunctionCurveEvaluator wf_curve(wf, pos.matrix_view(), 2);
    for (bool use_vjp : {false, true}) {
      EkSpringConfig cfg_k2 = base_cfg;
      cfg_k2.use_geodesic = true;
      cfg_k2.geodesic_full_batch_vjp = use_vjp;
      std::vector<double> p_k2 = {th0_star, th1_star};
      EkSpringOptimizer opt_k2(cfg_k2, wf.param_blocks(), P, p_k2.data());
      const auto st_k2 = opt_k2.step_from_subsample(p_k2.data(), grad_exact, O_mat.matrix_view(), {}, B, false, e_mean,
                                                    0.1, nullptr, nullptr, &wf_curve);
      REQUIRE_NEAR(st_k2.rnc.accel_scale, 1.0, 1.0e-14, "Unclamped analytical geodesic accel_scale == 1");
      const double delta2_meas[2] = {2.0 * (p_k2[0] - p_k1[0]), 2.0 * (p_k2[1] - p_k1[1])};
      const double d2_rel_err =
          std::hypot(delta2_meas[0] - delta2_exact[0], delta2_meas[1] - delta2_exact[1]) / d2_ref_norm;
      std::printf("  [Analytical FS+Christoffel CPU kappa=%.1f %s] d1_rel=%.2e | d2_rel=%.2e\n", kappa,
                  use_vjp ? "VJP" : "Sub", d1_rel_err, d2_rel_err);
      REQUIRE_TRUE(d2_rel_err < 5.0e-5, "CPU EkSpring geodesic Delta_2 must match exact -Gamma^k_{ij} d1^i d1^j");

      // For purely tangential curvature (kappa=0), verify geodesic step cuts manifold defect > 20x:
      if (kappa == 0.0 && use_vjp) {
        std::vector<double> lp0(B), lp1(B), lp2(B);
        const double th_base[2] = {th0_star, th1_star};
        wf_curve.eval_log_psi(th_base, lp0.data(), nullptr);
        wf_curve.eval_log_psi(p_k1.data(), lp1.data(), nullptr);
        wf_curve.eval_log_psi(p_k2.data(), lp2.data(), nullptr);
        auto centered_defect = [&](const std::vector<double>& lp_try) {
          double m_act = 0.0, m_lin = 0.0;
          std::vector<double> act(B), lin(B);
          for (std::size_t b = 0; b < B; ++b) {
            act[b] = lp_try[b] - lp0[b];
            lin[b] = O_mat(b, 0) * delta1_meas[0] + O_mat(b, 1) * delta1_meas[1];
            m_act += act[b] * inv_b;
            m_lin += lin[b] * inv_b;
          }
          double num = 0.0, den = 0.0;
          for (std::size_t b = 0; b < B; ++b) {
            const double da = act[b] - m_act;
            const double dl = lin[b] - m_lin;
            num += (da - dl) * (da - dl);
            den += dl * dl;
          }
          return std::sqrt(num / std::max(den, 1.0e-30));
        };
        const double def1 = centered_defect(lp1);
        const double def2 = centered_defect(lp2);
        std::printf("  [Analytical Manifold Defect kappa=0] tangent=%.3e -> geodesic=%.3e (%.1fx lower)\n", def1, def2,
                    def1 / std::max(def2, 1.0e-30));
        REQUIRE_TRUE(def2 < 0.05 * def1, "Analytical geodesic step must reduce manifold defect by >20x");
      }
    }
  }
}

// =============================================================================
// Test 10: CPU Full-Batch VJP, Disjoint OOS Guard, Non-Finite OOS,
//          Ring m_diag Drift Auto-Flush & Lightweight RES Checkpoint Continuity
// =============================================================================

void test_cpu_vjp_oos_guard_drift_and_res_ckpt() {
  // ---------------------------------------------------------------------------
  // 10a. Direct `WavefunctionCurveEvaluator::eval_full_batch_d2_vjp` verification
  // ---------------------------------------------------------------------------
  {
    FiveBlockSyntheticWavefunction wf(false, 202601ULL);
    const std::size_t B = 24;
    const std::size_t P = wf.num_params();
    core::PCG64 rng(202602ULL);
    core::Tensor<double> pos = init_electrons(wf.system(), B, 0.55, rng);

    std::vector<double> theta(P, 0.0), v1(P, 0.0), v2(P, 0.0);
    wf.get_params(theta.data());
    rng.fill_normal(v1.data(), P, 0.0, 0.02);
    rng.fill_normal(v2.data(), P, 0.0, 0.02);

    WavefunctionCurveEvaluator eval(wf, pos.matrix_view(), 2);

    // Explicit reference scores O[b, j] at theta:
    core::Tensor<double> O_all({B, P}, false);
    core::Arena arena;
    for (std::size_t b = 0; b < B; ++b) {
      arena.reset();
      core::ConstMatrixView R_b(pos.matrix_view().row_ptr(b), wf.system().num_electrons(),
                                static_cast<std::size_t>(wf.system().ndim));
      wf.eval_param_grad(R_b, O_all.matrix_view().row_ptr(b), nullptr, arena, nullptr);
    }

    for (bool self_curv : {false, true}) {
      const double* d1_ptr = self_curv ? v2.data() : v1.data();
      std::vector<double> g_vjp(P, 0.0);
      const bool ok = eval.eval_full_batch_d2_vjp(theta.data(), d1_ptr, v2.data(), 0.0, g_vjp.data());
      REQUIRE_TRUE(ok, "WavefunctionCurveEvaluator::eval_full_batch_d2_vjp must return true (no fallback)");

      // Explicit reference: (1/B) sum_b (f2[b] - f2_bar) * O[b, j]:
      std::vector<double> f2(B, 0.0);
      eval.eval_d2_log_psi(theta.data(), d1_ptr, v2.data(), f2.data(), nullptr);
      double f2_bar = 0.0;
      for (double v : f2)
        f2_bar += v / static_cast<double>(B);
      std::vector<double> g_ref(P, 0.0);
      for (std::size_t b = 0; b < B; ++b) {
        const double wb = (f2[b] - f2_bar) / static_cast<double>(B);
        const double* Ob = O_all.matrix_view().row_ptr(b);
        for (std::size_t j = 0; j < P; ++j)
          g_ref[j] += wb * Ob[j];
      }
      double ref_inf = 0.0;
      for (double v : g_ref)
        ref_inf = std::max(ref_inf, std::abs(v));
      const double rel_err = max_abs_diff(g_vjp.data(), g_ref.data(), P) / std::max(ref_inf, 1.0e-12);
      std::printf("  [CPU eval_full_batch_d2_vjp %s] rel_err=%.2e | ||g_ref||_inf=%.3e\n",
                  self_curv ? "Self2pt" : "Polar4pt", rel_err, ref_inf);
      REQUIRE_TRUE(ref_inf > 1.0e-8 && rel_err < 1.0e-4,
                   "CPU eval_full_batch_d2_vjp must match explicit (1/B) sum (f2-f2_bar) * O_i");

      // Also check MAD-clipped call succeeds and restores wavefunction parameters verbatim:
      std::vector<double> g_clip(P, 0.0);
      REQUIRE_TRUE(eval.eval_full_batch_d2_vjp(theta.data(), d1_ptr, v2.data(), 5.0, g_clip.data()),
                   "CPU eval_full_batch_d2_vjp with clip_mad=5.0 must return true");
      for (double v : g_clip)
        REQUIRE_TRUE(std::isfinite(v), "MAD-clipped VJP output must be finite");
      std::vector<double> theta_after(P, 0.0);
      wf.get_params(theta_after.data());
      REQUIRE_TRUE(max_abs_diff(theta_after.data(), theta.data(), P) == 0.0,
                   "eval_full_batch_d2_vjp must restore wavefunction parameters");
    }

    // Verify EkSpringOptimizer::step_wavefunction uses full-batch VJP (differs from r-walker subsample):
    std::vector<double> el_re(B, 0.0);
    rng.fill_normal(el_re.data(), B, -7.2, 0.35);
    EkSpringConfig c_vjp;
    c_vjp.subsample_size = 6;
    c_vjp.use_geodesic = true;
    c_vjp.geodesic_self_curvature = true;
    c_vjp.geodesic_warmup_steps = 0;
    c_vjp.geodesic_full_batch_vjp = true;
    c_vjp.geodesic_clip_mad = 0.0;
    c_vjp.geodesic_guard.min_ess = 0.0;
    c_vjp.geodesic_guard.max_defect = 0.0;
    EkSpringConfig c_sub = c_vjp;
    c_sub.geodesic_full_batch_vjp = false;

    FiveBlockSyntheticWavefunction wf_vjp(false, 202601ULL), wf_sub(false, 202601ULL);
    EkSpringOptimizer opt_vjp(c_vjp, wf_vjp.param_blocks(), P, theta.data());
    EkSpringOptimizer opt_sub(c_sub, wf_sub.param_blocks(), P, theta.data());
    const auto st_vjp = opt_vjp.step_wavefunction(wf_vjp, pos.matrix_view(), el_re.data(), nullptr, 77, 2);
    const auto st_sub = opt_sub.step_wavefunction(wf_sub, pos.matrix_view(), el_re.data(), nullptr, 77, 2);
    std::vector<double> pv(P), ps(P);
    wf_vjp.get_params(pv.data());
    wf_sub.get_params(ps.data());
    REQUIRE_TRUE(st_vjp.rnc.accel_scale > 0.0 && st_vjp.rnc.d2_norm_sq > 0.0 && st_sub.rnc.accel_scale > 0.0 &&
                     st_sub.rnc.d2_norm_sq > 0.0 && max_abs_diff(pv.data(), ps.data(), P) > 1.0e-7,
                 "CPU EkSpringOptimizer::step_wavefunction must execute true full-batch VJP (distinct from subsample)");
  }

  // ---------------------------------------------------------------------------
  // 10b. CPU Disjoint OOS Guard (`geodesic_oos_guard = true`) & Adaptive FS-TR
  // ---------------------------------------------------------------------------
  {
    const std::size_t P = 12;
    const std::size_t r = 8;
    const std::size_t r_oos = 8;
    std::vector<ParamBlockMeta> blocks = {
        ParamBlockMeta{"diag_oos", 0, P, 0, 0, 1, false, 0, false, ParamBlockType::Diagonal, {P}}};

    core::PCG64 rng(202603ULL);
    core::Tensor<double> O_sub({r, P}, false), O_oos({r_oos, P}, false);
    rng.fill_normal(O_sub.data(), O_sub.size(), 0.0, 0.25);
    rng.fill_normal(O_oos.data(), O_oos.size(), 0.0, 0.25);
    std::vector<double> g_all(P, 0.0), p0(P, 0.0);
    rng.fill_normal(g_all.data(), P, 0.0, 0.15);
    rng.fill_normal(p0.data(), P, 0.0, 0.2);

    // Precompute exact delta1 (K=1) and unclamped delta2 (K=2) using a fixed curvature vector f2_fixed:
    EkSpringConfig cfg;
    cfg.subsample_size = r;
    cfg.centered_marginal_kfac = true;
    cfg.ekfac_mode = EkfacMode::Raw;
    cfg.use_pi_damping = false;
    cfg.alpha = {0.25, AlphaScheduleMode::Fixed, 0.25, 1.0, 10000.0};
    cfg.damping = {1.0e-2, DampingMode::Fixed, 1.0e-2, 100.0, 0.0, 10000.0, 1.0e-3, 0.95};
    cfg.momentum = {0.0, 0.0, 0};
    cfg.momentum_gain_mode = MomentumGainMode::UnitEma;
    cfg.norm_anneal = {1.0e-3, 1.0e-3, 100};
    cfg.lr = {0.20, 0.0, 10000.0};
    cfg.use_oos_trust_region = true;
    cfg.oos_fs_scale = 2.2;
    cfg.use_geodesic = true;
    cfg.geodesic_self_curvature = true;
    cfg.geodesic_full_batch_vjp = false;
    cfg.geodesic_warmup_steps = 0;
    cfg.geodesic_max_ratio = 0.25;
    cfg.geodesic_compare_tangent = true;
    cfg.geodesic_guard.min_ess = 0.85;
    cfg.geodesic_guard.max_defect = 0.50;
    cfg.adaptive_fs_tr = true;
    cfg.adaptive_fs_nc_min = 2.0e-4;
    cfg.adaptive_fs_nc_max = 1.0e-2;
    cfg.adaptive_fs_target_defect = 0.25;
    cfg.adaptive_fs_min_ess = 0.80;
    cfg.adaptive_fs_grow = 1.25;
    cfg.adaptive_fs_shrink = 0.70;

    std::vector<double> f2_fixed(r, 0.0);
    for (std::size_t i = 0; i < r; ++i) {
      f2_fixed[i] = 0.06 * ((i % 2 == 0) ? +1.0 : -1.0) * (1.0 + 0.3 * static_cast<double>(i));
    }

    // Homogeneous quadratic perturbation curve: exact Jacobian O at theta_base, controllable defect1/defect2.
    struct ControlledQuadraticCurve final : public RncCurveEvaluator {
      core::ConstMatrixView O;
      std::vector<double> th0, u1, u_perp, f2_vals;
      double a1 = 0.0, b2 = 0.0, c2 = 0.0;
      double bad_geo_amp = 0.0;
      double bad_tan_amp = 0.0;
      double both_bad_amp = 0.0;

      std::size_t num_walkers() const noexcept override { return O.rows(); }
      std::size_t num_params() const noexcept override { return O.cols(); }
      bool is_complex() const noexcept override { return false; }

      void eval_log_psi(const double* th, double* re_out, double*) const override {
        const std::size_t n = O.rows();
        const std::size_t p = O.cols();
        std::vector<double> d(p, 0.0);
        double d_par = 0.0, d_perp = 0.0;
        for (std::size_t j = 0; j < p; ++j) {
          d[j] = th[j] - th0[j];
          d_par += d[j] * u1[j];
          d_perp += d[j] * u_perp[j];
        }
        const double ratio = (std::abs(a1 + b2) > 1.0e-15) ? (c2 / (a1 + b2)) : 0.0;
        const double tan_err_term = ratio * d_par - d_perp;  // 0 at trial2, nonzero at trial1
        for (std::size_t i = 0; i < n; ++i) {
          double lin = 0.0;
          const double* row = O.row_ptr(i);
          for (std::size_t j = 0; j < p; ++j)
            lin += row[j] * d[j];
          const double sgn = (i % 2 == 0) ? +1.0 : -1.0;
          const double quad = bad_geo_amp * (d_perp * d_perp) + bad_tan_amp * (tan_err_term * tan_err_term) +
                              both_bad_amp * (d_par * d_par);
          re_out[i] = lin + sgn * quad;
        }
      }
      void eval_d2_log_psi(const double*, const double*, const double*, double* f2_re, double*) const override {
        for (std::size_t i = 0; i < O.rows(); ++i) {
          f2_re[i] = (i < f2_vals.size()) ? f2_vals[i] : 0.0;
        }
      }
      void eval_d3_curve_log_psi(const double*, const double*, const double*, double* f3_re, double*) const override {
        std::fill(f3_re, f3_re + O.rows(), 0.0);
      }
      void eval_weighted_hvp(const double*, const double*, const double*, const double*, double* out) const override {
        std::fill(out, out + O.cols(), 0.0);
      }
    };

    // Shadow K=1 and unguarded K=2 runs to determine exact (delta1, delta2) geometry:
    std::vector<double> p_k1 = p0, p_k2_raw = p0;
    {
      EkSpringConfig c1 = cfg;
      c1.use_geodesic = false;
      c1.adaptive_fs_tr = false;
      EkSpringOptimizer o1(c1, blocks, P, p_k1.data());
      o1.step_from_subsample(p_k1.data(), g_all.data(), O_sub.matrix_view(), {}, 32, false, -5.0, 0.5, nullptr, nullptr,
                             nullptr, false, O_oos.matrix_view(), {});
    }
    ControlledQuadraticCurve probe_curve;
    probe_curve.O = O_sub.matrix_view();
    probe_curve.th0 = p0;
    probe_curve.u1.assign(P, 0.0);
    probe_curve.u_perp.assign(P, 0.0);
    probe_curve.f2_vals = f2_fixed;
    {
      EkSpringConfig c2 = cfg;
      c2.geodesic_compare_tangent = false;
      c2.adaptive_fs_tr = false;
      c2.geodesic_guard.min_ess = 0.0;
      c2.geodesic_guard.max_defect = 0.0;
      EkSpringOptimizer o2(c2, blocks, P, p_k2_raw.data());
      o2.step_from_subsample(p_k2_raw.data(), g_all.data(), O_sub.matrix_view(), {}, 32, false, -5.0, 0.5, nullptr,
                             nullptr, &probe_curve, false, O_oos.matrix_view(), {});
    }

    std::vector<double> d1(P), d2(P), u1(P), u_perp(P);
    double a1 = 0.0;
    for (std::size_t j = 0; j < P; ++j) {
      d1[j] = p_k1[j] - p0[j];
      d2[j] = 2.0 * (p_k2_raw[j] - p_k1[j]);
      a1 += d1[j] * d1[j];
    }
    a1 = std::sqrt(a1);
    for (std::size_t j = 0; j < P; ++j)
      u1[j] = d1[j] / a1;
    double d2_par = 0.0;
    for (std::size_t j = 0; j < P; ++j)
      d2_par += d2[j] * u1[j];
    double d2_perp_norm = 0.0;
    for (std::size_t j = 0; j < P; ++j) {
      u_perp[j] = d2[j] - d2_par * u1[j];
      d2_perp_norm += u_perp[j] * u_perp[j];
    }
    d2_perp_norm = std::sqrt(d2_perp_norm);
    REQUIRE_TRUE(a1 > 1.0e-5 && d2_perp_norm > 1.0e-5, "OOS guard test needs non-collinear delta1 & delta2");
    for (std::size_t j = 0; j < P; ++j)
      u_perp[j] /= d2_perp_norm;
    const double b2 = 0.5 * d2_par;
    const double c2 = 0.5 * d2_perp_norm;

    auto make_curve = [&](core::ConstMatrixView Om, double bad_geo, double bad_tan, double both_bad) {
      ControlledQuadraticCurve c;
      c.O = Om;
      c.th0 = p0;
      c.u1 = u1;
      c.u_perp = u_perp;
      c.f2_vals = f2_fixed;
      c.a1 = a1;
      c.b2 = b2;
      c.c2 = c2;
      c.bad_geo_amp = bad_geo;
      c.bad_tan_amp = bad_tan;
      c.both_bad_amp = both_bad;
      return c;
    };

    const double amp_bad_geo = 0.25 / (c2 * c2);
    const double tan_scale = (c2 * a1) / std::max(std::abs(a1 + b2), 1.0e-12);
    const double amp_bad_tan = 0.05 / (tan_scale * tan_scale);

    // Case 1: Subsample favors geodesic (good geo, bad tan), while OOS penalizes geodesic (bad geo, good tan):
    {
      auto sub_c = make_curve(O_sub.matrix_view(), 0.0, amp_bad_tan, 0.0);
      auto oos_c = make_curve(O_oos.matrix_view(), amp_bad_geo, 0.0, 0.0);

      EkSpringConfig c_sub_guard = cfg;
      c_sub_guard.geodesic_oos_guard = false;
      std::vector<double> p_sub = p0;
      EkSpringOptimizer opt_sub(c_sub_guard, blocks, P, p_sub.data());
      const auto st_sub =
          opt_sub.step_from_subsample(p_sub.data(), g_all.data(), O_sub.matrix_view(), {}, 32, false, -5.0, 0.5,
                                      nullptr, nullptr, &sub_c, false, O_oos.matrix_view(), {}, &oos_c);

      EkSpringConfig c_oos_guard = cfg;
      c_oos_guard.geodesic_oos_guard = true;
      std::vector<double> p_oos = p0;
      EkSpringOptimizer opt_oos(c_oos_guard, blocks, P, p_oos.data());
      const auto st_oos =
          opt_oos.step_from_subsample(p_oos.data(), g_all.data(), O_sub.matrix_view(), {}, 32, false, -5.0, 0.5,
                                      nullptr, nullptr, &sub_c, false, O_oos.matrix_view(), {}, &oos_c);

      REQUIRE_TRUE(st_sub.rnc.backtracks == 0 && st_sub.rnc.accel_scale > 0.0,
                   "CPU geodesic_oos_guard=false should accept when subsample looks good");
      REQUIRE_TRUE(st_oos.rnc.backtracks == 1 && st_oos.rnc.accel_scale == 0.0 &&
                       max_abs_diff(p_oos.data(), p_k1.data(), P) < 1.0e-13,
                   "CPU geodesic_oos_guard=true must reject when disjoint OOS has large quadratic defect");
    }

    // Case 2 (vice versa): Subsample penalizes geodesic, while OOS favors geodesic:
    {
      auto sub_c = make_curve(O_sub.matrix_view(), amp_bad_geo, 0.0, 0.0);
      auto oos_c = make_curve(O_oos.matrix_view(), 0.0, amp_bad_tan, 0.0);

      EkSpringConfig c_sub_guard = cfg;
      c_sub_guard.geodesic_oos_guard = false;
      std::vector<double> p_sub = p0;
      EkSpringOptimizer opt_sub(c_sub_guard, blocks, P, p_sub.data());
      const auto st_sub =
          opt_sub.step_from_subsample(p_sub.data(), g_all.data(), O_sub.matrix_view(), {}, 32, false, -5.0, 0.5,
                                      nullptr, nullptr, &sub_c, false, O_oos.matrix_view(), {}, &oos_c);

      EkSpringConfig c_oos_guard = cfg;
      c_oos_guard.geodesic_oos_guard = true;
      std::vector<double> p_oos = p0;
      EkSpringOptimizer opt_oos(c_oos_guard, blocks, P, p_oos.data());
      const auto st_oos =
          opt_oos.step_from_subsample(p_oos.data(), g_all.data(), O_sub.matrix_view(), {}, 32, false, -5.0, 0.5,
                                      nullptr, nullptr, &sub_c, false, O_oos.matrix_view(), {}, &oos_c);

      REQUIRE_TRUE(st_sub.rnc.backtracks == 1 && st_sub.rnc.accel_scale == 0.0,
                   "CPU geodesic_oos_guard=false should reject when subsample has bad defect");
      REQUIRE_TRUE(st_oos.rnc.backtracks == 0 && st_oos.rnc.accel_scale > 0.0 &&
                       max_abs_diff(p_oos.data(), p_k2_raw.data(), P) < 1.0e-13,
                   "CPU geodesic_oos_guard=true must accept when disjoint OOS favors geodesic");
    }

    // Case 3: Adaptive FS-TR (K=1) responds strictly to disjoint OOS defect (not subsample defect):
    {
      const double amp_both = 0.25 / (a1 * a1);
      auto sub_clean = make_curve(O_sub.matrix_view(), 0.0, 0.0, 0.0);
      auto oos_bad = make_curve(O_oos.matrix_view(), 0.0, 0.0, amp_both);
      EkSpringConfig c_tr_sub = cfg;
      c_tr_sub.use_geodesic = false;
      c_tr_sub.geodesic_oos_guard = false;
      EkSpringConfig c_tr_oos = c_tr_sub;
      c_tr_oos.geodesic_oos_guard = true;

      std::vector<double> p_ts = p0, p_to = p0;
      EkSpringOptimizer opt_ts(c_tr_sub, blocks, P, p_ts.data());
      EkSpringOptimizer opt_to(c_tr_oos, blocks, P, p_to.data());
      opt_ts.step_from_subsample(p_ts.data(), g_all.data(), O_sub.matrix_view(), {}, 32, false, -5.0, 0.5, nullptr,
                                 nullptr, &sub_clean, false, O_oos.matrix_view(), {}, &oos_bad);
      opt_to.step_from_subsample(p_to.data(), g_all.data(), O_sub.matrix_view(), {}, 32, false, -5.0, 0.5, nullptr,
                                 nullptr, &sub_clean, false, O_oos.matrix_view(), {}, &oos_bad);
      REQUIRE_TRUE(opt_ts.state().adaptive_nc > cfg.norm_anneal.nc_init,
                   "Adaptive FS-TR with subsample guard grows nc on clean subsample");
      REQUIRE_TRUE(opt_to.state().adaptive_nc < cfg.norm_anneal.nc_init,
                   "Adaptive FS-TR with geodesic_oos_guard=true shrinks nc on high-defect disjoint OOS");
    }
    std::printf("  [CPU Disjoint OOS Guard + Adaptive FS-TR] Case 1/2/3 OK\n");
  }

  // ---------------------------------------------------------------------------
  // 10c. CPU Non-Finite OOS Handling & 10-MAD Finite Outlier Protection
  // ---------------------------------------------------------------------------
  {
    const std::size_t P = 10;
    const std::size_t r = 8;
    const std::size_t r_oos = 24;
    std::vector<ParamBlockMeta> blocks = {
        ParamBlockMeta{"diag_nf", 0, P, 0, 0, 1, false, 0, false, ParamBlockType::Diagonal, {P}}};
    core::PCG64 rng(202604ULL);
    core::Tensor<double> O_sub({r, P}, false), O_oos({r_oos, P}, false);
    rng.fill_normal(O_sub.data(), O_sub.size(), 0.0, 0.3);
    rng.fill_normal(O_oos.data(), O_oos.size(), 0.0, 0.3);
    std::vector<double> g_all(P, 0.0), p0(P, 0.0);
    rng.fill_normal(g_all.data(), P, 0.0, 0.15);
    rng.fill_normal(p0.data(), P, 0.0, 0.2);

    EkSpringConfig c;
    c.subsample_size = r;
    c.centered_marginal_kfac = true;
    c.ekfac_mode = EkfacMode::Raw;
    c.use_pi_damping = false;
    c.ring_slots = 4;
    c.cov_warmup_steps = 0;
    c.eig_update_every = 100;
    c.damping = {1.0e-2, DampingMode::Fixed, 1.0e-2, 100.0, 0.0, 10000.0, 1.0e-3, 0.95};
    c.use_oos_trust_region = true;
    c.oos_fs_scale = 2.2;
    c.use_geodesic = false;
    c.adaptive_fs_tr = true;
    c.adaptive_fs_nc_min = 1.0e-4;
    c.adaptive_fs_nc_max = 1.0e-2;
    c.norm_anneal = {2.0e-3, 2.0e-3, 100};

    for (double bad_val : {std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::infinity()}) {
      std::vector<double> p = p0;
      EkSpringOptimizer opt(c, blocks, P, p.data());
      // Run 2 clean steps so ring_count == 2 and adaptive_nc is initialized:
      opt.step_from_subsample(p.data(), g_all.data(), O_sub.matrix_view(), {}, 32, false, -5.0, 0.5, nullptr, nullptr,
                              nullptr, false, O_oos.matrix_view(), {});
      opt.step_from_subsample(p.data(), g_all.data(), O_sub.matrix_view(), {}, 32, false, -5.0, 0.5, nullptr, nullptr,
                              nullptr, true, O_oos.matrix_view(), {});
      REQUIRE_TRUE(opt.ring_count() == 2, "Ring populated before non-finite OOS step");
      const std::vector<double> p_before = p;
      const std::vector<double> ema_before = opt.state().ekfac_diag_ema;
      const double nc_before = opt.state().adaptive_nc;

      core::Tensor<double> O_bad = O_oos;
      O_bad(3, 0) = bad_val;
      const auto st_bad = opt.step_from_subsample(p.data(), g_all.data(), O_sub.matrix_view(), {}, 32, false, -5.0, 0.5,
                                                  nullptr, nullptr, nullptr, true, O_bad.matrix_view(), {});
      REQUIRE_TRUE(st_bad.nan_rolled_back, "Non-finite OOS must set nan_rolled_back=true");
      REQUIRE_TRUE(st_bad.trust_scale == 0.0 && st_bad.buffer_scale == 0.0 && st_bad.oos_fs_norm == 0.0 &&
                       st_bad.step_norm == 0.0 && st_bad.rnc.accel_scale == 0.0,
                   "Non-finite OOS must zero step/trust/buffer scales and skip geodesic");
      REQUIRE_TRUE(max_abs_diff(p.data(), p_before.data(), P) == 0.0,
                   "Non-finite OOS must leave parameters completely untouched");
      REQUIRE_TRUE(max_abs_diff(opt.state().ekfac_diag_ema.data(), ema_before.data(), P) == 0.0,
                   "Non-finite OOS must roll back ekfac_diag_ema");
      REQUIRE_TRUE(opt.ring_count() == 0, "Non-finite OOS must flush ring");
      REQUIRE_TRUE(opt.state().adaptive_nc < nc_before, "Non-finite OOS must shrink adaptive_nc safely");

      // Next clean step must recover:
      const auto st_rec = opt.step_from_subsample(p.data(), g_all.data(), O_sub.matrix_view(), {}, 32, false, -5.0, 0.5,
                                                  nullptr, nullptr, nullptr, true, O_oos.matrix_view(), {});
      REQUIRE_TRUE(!st_rec.nan_rolled_back && std::isfinite(st_rec.step_norm) &&
                       max_abs_diff(p.data(), p_before.data(), P) > 1.0e-8,
                   "CPU EkSpring must recover cleanly after non-finite OOS rollback");
    }

    // 10-MAD winsorized variance on a single extreme finite OOS outlier row:
    {
      std::vector<double> p_clean = p0, p_out = p0;
      EkSpringOptimizer opt_clean(c, blocks, P, p_clean.data());
      EkSpringOptimizer opt_out(c, blocks, P, p_out.data());
      core::Tensor<double> O_outlier = O_oos;
      for (std::size_t j = 0; j < P; ++j)
        O_outlier(0, j) *= 1.0e6;
      const auto st_cl =
          opt_clean.step_from_subsample(p_clean.data(), g_all.data(), O_sub.matrix_view(), {}, 32, false, -5.0, 0.5,
                                        nullptr, nullptr, nullptr, false, O_oos.matrix_view(), {});
      const auto st_ou =
          opt_out.step_from_subsample(p_out.data(), g_all.data(), O_sub.matrix_view(), {}, 32, false, -5.0, 0.5,
                                      nullptr, nullptr, nullptr, false, O_outlier.matrix_view(), {});
      REQUIRE_TRUE(!st_ou.nan_rolled_back && std::isfinite(st_ou.oos_fs_norm) &&
                       st_ou.oos_fs_norm < 10.0 * std::max(st_cl.oos_fs_norm, 1.0e-6),
                   "CPU 10-MAD winsorized OOS-TR must bound finite extreme outlier");
    }
    std::printf("  [CPU Non-Finite OOS Protection & 10-MAD Clipping] OK\n");
  }

  // ---------------------------------------------------------------------------
  // 10d. CPU Ring `m_diag` Drift Auto-Flush (`rms_log_drift > 0.35`)
  // ---------------------------------------------------------------------------
  {
    const std::size_t P = 16;
    const std::size_t r = 8;
    std::vector<ParamBlockMeta> blocks = {
        ParamBlockMeta{"diag_drift", 0, P, 0, 0, 1, false, 0, false, ParamBlockType::Diagonal, {P}}};
    core::PCG64 rng(202605ULL);
    std::vector<double> p(P, 0.0), g(P, 0.0);
    rng.fill_normal(p.data(), P, 0.0, 0.2);
    rng.fill_normal(g.data(), P, 0.0, 0.1);

    EkSpringConfig c;
    c.subsample_size = r;
    c.centered_marginal_kfac = true;
    c.ekfac_mode = EkfacMode::Raw;
    c.use_pi_damping = false;
    c.ring_slots = 4;
    c.cov_warmup_steps = 0;
    c.eig_update_every = 100;
    c.cov_update_every = 100;
    c.ekfac_ema_decay = 0.20;
    c.damping = {1.0e-3, DampingMode::Fixed, 1.0e-3, 100.0, 0.0, 10000.0, 1.0e-3, 0.95};
    c.ring_geodesic_sigma_fs = 0.0;
    c.ring_reset_fs_norm = 0.0;
    c.use_oos_trust_region = false;
    c.use_geodesic = false;

    core::Tensor<double> O_base({r, P}, false);
    rng.fill_normal(O_base.data(), O_base.size(), 0.0, 0.3);
    auto make_O = [&](double mult) {
      core::Tensor<double> O_s({r, P}, false);
      for (std::size_t idx = 0; idx < O_s.size(); ++idx) {
        O_s.data()[idx] = mult * (O_base.data()[idx] + 0.01 * rng.normal());
      }
      return O_s;
    };

    EkSpringOptimizer opt(c, blocks, P, p.data());
    REQUIRE_TRUE(opt.effective_ring_slots() == 4, "CPU effective_ring_slots == 4");
    for (int s = 0; s < 3; ++s) {
      const auto O_s = make_O(1.0);
      opt.step_from_subsample(p.data(), g.data(), O_s.matrix_view(), {}, 32, false, -5.0, 0.5, nullptr, nullptr,
                              nullptr, /*skip_eigen_refresh=*/(s > 0));
    }
    REQUIRE_TRUE(opt.ring_count() == 3, "CPU ring accumulates 3 slots before m_diag drift");

    // Induce large m_diag shift (5x score scale -> ~20x m_diag jump -> rms_log_drift ~ 3.0 >> 0.35)
    // with eigenbasis refresh skipped and Fixed damping (id_w unchanged):
    const auto O_big = make_O(5.0);
    opt.step_from_subsample(p.data(), g.data(), O_big.matrix_view(), {}, 32, false, -5.0, 0.5, nullptr, nullptr,
                            nullptr, /*skip_eigen_refresh=*/true);
    REQUIRE_TRUE(opt.ring_count() == 1, "CPU Ring must auto-flush on m_diag rms_log_drift > 0.35 (ring_count -> 1)");

    // Subsequent steps at the new scale stay within rms_log_drift ~ 0.20 < 0.35 of refreshed baseline:
    for (int s = 0; s < 2; ++s) {
      const auto O_big2 = make_O(5.0);
      opt.step_from_subsample(p.data(), g.data(), O_big2.matrix_view(), {}, 32, false, -5.0, 0.5, nullptr, nullptr,
                              nullptr, /*skip_eigen_refresh=*/true);
    }
    REQUIRE_TRUE(opt.ring_count() == 3, "CPU Ring resumes accumulating slots after m_diag drift auto-flush");
    std::printf("  [CPU Ring m_diag Drift Auto-Flush] 3 -> flush(1) -> 3 OK\n");
  }

  // ---------------------------------------------------------------------------
  // 10e. Lightweight CPU RES Uninterrupted vs Checkpoint-Resumed Equivalence
  //      (Runs in GitHub CPU CI via `test_opt` on every PR!)
  // ---------------------------------------------------------------------------
  {
    const std::string ckpt_path =
        (std::filesystem::temp_directory_path() / "ferminet_test_opt_res_ckpt_equiv.npz").string();
    std::remove(ckpt_path.c_str());

    const std::size_t B = 24;
    const std::size_t r = 6;
    core::PCG64 rng(202606ULL);
    FiveBlockSyntheticWavefunction wf_ref(false, 7777ULL);
    const std::size_t P = wf_ref.num_params();
    core::Tensor<double> pos = init_electrons(wf_ref.system(), B, 0.55, rng);

    // Deterministic synthetic local energies depending on current params (tests real trajectory coupling):
    auto compute_el = [&](const Wavefunction& wf, std::int64_t step_idx) {
      std::vector<double> el(B, 0.0);
      core::Arena arena;
      for (std::size_t b = 0; b < B; ++b) {
        arena.reset();
        core::ConstMatrixView R_b(pos.matrix_view().row_ptr(b), wf.system().num_electrons(),
                                  static_cast<std::size_t>(wf.system().ndim));
        const double lp = wf.eval_log_psi(R_b, arena).log_abs;
        el[b] = -7.0 + 0.15 * std::sin(lp + 0.1 * static_cast<double>(step_idx + b));
      }
      return el;
    };

    ResConfig rc{};
    rc.rnc_order = 2;
    rc.subsample_size = r;
    rc.ring_slots = 4;
    rc.ck_ekfac = true;
    rc.cov_ema_decay = 1.0e-30;  // strictly in (0, 1] with 1 + 1e-30 == 1 in FP64 -> exact single-step marginal
    rc.cov_update_every = 1;
    rc.eig_update_every = 8;  // refreshes at t=0,2,4 -> checkpoint at N1=4 aligns with t=4 refresh!
    rc.cov_warmup_steps = 0;
    rc.damping = {1.0e-3, DampingMode::Fixed, 1.0e-3, 100.0, 0.0, 10000.0, 1.0e-3, 0.95};
    rc.geodesic_warmup_steps = 1;
    rc.geodesic_full_batch_vjp = true;
    rc.geodesic_oos_guard = true;
    rc.geodesic_compare_tangent = true;
    rc.adaptive_fs_tr = true;
    rc.use_oos_trust_region = true;
    const EkSpringConfig ec = rc.to_ekspring_config();

    std::vector<double> p0(P, 0.0);
    wf_ref.get_params(p0.data());

    // Run A: uninterrupted N1 + N2 = 4 + 4 = 8 steps:
    FiveBlockSyntheticWavefunction wf_a(false, 7777ULL);
    EkSpringOptimizer opt_a(ec, wf_a.param_blocks(), P, p0.data());
    std::vector<OptimizerStepStats> hist_a;
    for (int s = 0; s < 8; ++s) {
      const auto el = compute_el(wf_a, s);
      hist_a.push_back(opt_a.step_wavefunction(wf_a, pos.matrix_view(), el.data(), nullptr,
                                               500ULL + static_cast<std::uint64_t>(s), 1));
    }

    // Run B: N1 = 4 steps -> save .npz checkpoint -> load into fresh wf_b + opt_b -> N2 = 4 steps:
    FiveBlockSyntheticWavefunction wf_b1(false, 7777ULL);
    EkSpringOptimizer opt_b1(ec, wf_b1.param_blocks(), P, p0.data());
    for (int s = 0; s < 4; ++s) {
      const auto el = compute_el(wf_b1, s);
      opt_b1.step_wavefunction(wf_b1, pos.matrix_view(), el.data(), nullptr, 500ULL + static_cast<std::uint64_t>(s), 1);
    }

    CheckpointPayload pay;
    pay.step = opt_b1.state().step - 1;
    pay.optimizer_type = "res";
    pay.sampler_kernel = "legacy";
    pay.positions = pos;
    pay.params.assign(P, 0.0);
    wf_b1.get_params(pay.params.data());
    auto put_vec = [&](const std::string& k, const std::vector<double>& v) {
      core::Tensor<double> t({v.size()}, false);
      std::copy(v.begin(), v.end(), t.data());
      pay.opt_tensors[k] = std::move(t);
    };
    put_vec("ekspring_velocity", opt_b1.state().velocity);
    put_vec("ekspring_kfac_diag", opt_b1.state().kfac_diag);
    put_vec("ekspring_diag_ema", opt_b1.state().ekfac_diag_ema);
    {
      core::Tensor<double> t1({1}, false);
      t1[0] = static_cast<double>(opt_b1.state().ekfac_step);
      pay.opt_tensors["ekspring_ekfac_step"] = t1;
      t1[0] = 1.0;
      pay.opt_tensors["ekspring_ck_mode"] = t1;
      t1[0] = opt_b1.state().adaptive_nc;
      pay.opt_tensors["ekspring_adaptive_nc"] = t1;
      t1[0] = static_cast<double>(opt_b1.state().step);
      pay.opt_tensors["opt_step"] = t1;
    }
    save_checkpoint_npz(ckpt_path, pay);

    const RestoreOutcome ro = load_checkpoint_npz(ckpt_path, B, "res", P, "legacy");
    REQUIRE_TRUE(ro.restored && ro.opt_state_compatible && ro.t_init == 4,
                 "RES lightweight checkpoint restore metadata");

    FiveBlockSyntheticWavefunction wf_b2(false, 9999ULL);  // different init seed, overwritten by ckpt!
    wf_b2.set_params(ro.payload.params.data());
    EkSpringOptimizer opt_b2(ec, wf_b2.param_blocks(), P, ro.payload.params.data());
    auto load_vec = [&](const std::string& k, std::vector<double>& dst) {
      const auto& t = ro.payload.opt_tensors.at(k);
      REQUIRE_TRUE(t.size() == dst.size(), "Restored RES tensor size");
      std::copy(t.data(), t.data() + dst.size(), dst.begin());
    };
    load_vec("ekspring_velocity", opt_b2.state().velocity);
    load_vec("ekspring_kfac_diag", opt_b2.state().kfac_diag);
    load_vec("ekspring_diag_ema", opt_b2.state().ekfac_diag_ema);
    opt_b2.state().ekfac_step = static_cast<std::int64_t>(ro.payload.opt_tensors.at("ekspring_ekfac_step")[0]);
    opt_b2.state().adaptive_nc = ro.payload.opt_tensors.at("ekspring_adaptive_nc")[0];
    opt_b2.state().step = static_cast<std::int64_t>(ro.payload.opt_tensors.at("opt_step")[0]);
    opt_b2.flush_ring();

    std::vector<OptimizerStepStats> hist_b;
    for (int s = 4; s < 8; ++s) {
      const auto el = compute_el(wf_b2, s);
      hist_b.push_back(opt_b2.step_wavefunction(wf_b2, pos.matrix_view(), el.data(), nullptr,
                                                500ULL + static_cast<std::uint64_t>(s), 1));
    }

    std::vector<double> pa(P), pb(P);
    wf_a.get_params(pa.data());
    wf_b2.get_params(pb.data());
    const double param_err = max_abs_diff(pa.data(), pb.data(), P);
    const double vel_err = max_abs_diff(opt_a.state().velocity.data(), opt_b2.state().velocity.data(), P);
    REQUIRE_TRUE(opt_b2.state().step == opt_a.state().step && opt_b2.state().step == 8,
                 "RES checkpoint-resumed step counter parity");
    REQUIRE_TRUE(opt_b2.ring_count() == 4 && opt_a.ring_count() == 4,
                 "RES H=4 ring refilled identically across resumed steps 4..7");
    for (int k = 0; k < 4; ++k) {
      REQUIRE_TRUE(hist_b[k].step == hist_a[4 + k].step, "Per-step counter match");
      REQUIRE_NEAR(hist_b[k].step_norm, hist_a[4 + k].step_norm, 1.0e-11, "Resumed step_norm parity");
      REQUIRE_NEAR(hist_b[k].oos_fs_norm, hist_a[4 + k].oos_fs_norm, 1.0e-11, "Resumed oos_fs_norm parity");
      REQUIRE_NEAR(hist_b[k].rnc.d2_norm_sq, hist_a[4 + k].rnc.d2_norm_sq, 1.0e-11, "Resumed d2_norm_sq parity");
    }
    REQUIRE_TRUE(param_err < 1.0e-11 && vel_err < 1.0e-11,
                 "CPU RES uninterrupted vs checkpoint-resumed params & velocity parity (< 1e-11)");
    std::printf("  [CPU RES H=4 Checkpoint Equivalence] param_err=%.2e | vel_err=%.2e OK\n", param_err, vel_err);
    std::remove(ckpt_path.c_str());
  }

  // 6. !oos_invalid gating of det_weights_wd (invalid OOS rollback must NOT decay det_log_weights):
  {
    std::vector<ParamBlockMeta> blocks = {
        {"layer0/w", 0, 16, 4, 4, 1, false, 0, true, ParamBlockType::DenseKronecker, {4, 4}},
        {"det_log_weights", 16, 6, 0, 0, 1, false, 0, false, ParamBlockType::Diagonal, {6}},
        {"lowrank_v", 22, 8, 0, 0, 1, false, 0, false, ParamBlockType::Diagonal, {8}},
    };
    const std::size_t P = 30, B = 24, r = 8;
    EkSpringConfig cfg;
    cfg.centered_marginal_kfac = true;
    cfg.ekfac_mode = EkfacMode::Raw;
    cfg.use_pi_damping = true;
    cfg.subsample_size = r;
    cfg.lr = {0.05, 0.0, 10000.0};
    cfg.alpha = {0.25, AlphaScheduleMode::Fixed, 0.25, 1.0, 10000.0};
    cfg.momentum = {0.85, 0.85, 1};
    cfg.damping = {1.0e-3, DampingMode::Fixed, 1.0e-3, 1.0, 0.0, 10000.0, 1.0e-3, 0.95};
    cfg.norm_anneal = {1.0e-2, 1.0e-2, 10000};
    cfg.use_oos_trust_region = true;
    cfg.use_geodesic = false;
    cfg.det_weights_wd = 0.5;

    core::PCG64 rng(9091);
    std::vector<double> p(P, 0.25);
    for (std::size_t k = 0; k < 6; ++k)
      p[16 + k] = -1.2 * static_cast<double>(k + 1);
    EkSpringOptimizer opt(cfg, blocks, P, p.data());

    core::Tensor<double> O_sub({r, P}, false), O_oos({r, P}, false);
    rng.fill_normal(O_sub.data(), O_sub.size(), 0.0, 0.3);
    rng.fill_normal(O_oos.data(), O_oos.size(), 0.0, 0.3);
    std::vector<double> g(P, 0.0);
    rng.fill_normal(g.data(), P, 0.0, 0.1);

    const auto st0 = opt.step_from_subsample(p.data(), g.data(), O_sub.matrix_view(), {}, B, false, -5.0, 0.2, nullptr,
                                             nullptr, nullptr, false, O_oos.matrix_view());
    REQUIRE_TRUE(!st0.nan_rolled_back, "CPU valid OOS step with det_weights_wd must succeed");

    // Step 1: corrupt O_oos with NaN -> oos_invalid must roll back and skip det_weights_wd completely:
    const std::vector<double> p_before = p;
    O_oos(0, 0) = std::numeric_limits<double>::quiet_NaN();
    const auto st1 = opt.step_from_subsample(p.data(), g.data(), O_sub.matrix_view(), {}, B, false, -5.0, 0.2, nullptr,
                                             nullptr, nullptr, false, O_oos.matrix_view());
    REQUIRE_TRUE(st1.nan_rolled_back, "CPU NaN OOS must trigger nan_rolled_back");
    REQUIRE_NEAR(st1.trust_scale, 0.0, 1.0e-15, "CPU NaN OOS must zero trust_scale");
    REQUIRE_NEAR(st1.buffer_scale, 0.0, 1.0e-15, "CPU NaN OOS must zero buffer_scale");
    double max_drift = 0.0;
    for (std::size_t j = 0; j < P; ++j)
      max_drift = std::max(max_drift, std::abs(p[j] - p_before[j]));
    REQUIRE_TRUE(max_drift == 0.0,
                 "CPU invalid OOS rollback must leave all params (including det_log_weights) bit-exact");
    std::printf("  [CPU !oos_invalid det_weights_wd Gating] max_drift=%.2e OK\n", max_drift);
  }
}

void test_audit_remediation_regressions() {
  std::printf("[Audit Remediation 1B Regressions in test_opt]\n");

  // 1. P0.3: apply_inverse throws std::logic_error when !inverses_ready();
  //    KfacOptimizer / KSpringOptimizer / EkSpringOptimizer refresh on first post-restore step
  //    even when step_ % invert_every != 0.
  {
    std::vector<ParamBlockMeta> blocks = {
        {"layer0/w", 0, 4, 2, 2, 1, false, 0, true, ParamBlockType::DenseKronecker, {2, 2}},
    };
    KfacCurvatureEstimator est(blocks, 4);
    double g[4] = {1.0, 2.0, 3.0, 4.0}, out[4] = {};
    bool threw = false;
    try {
      est.apply_inverse(g, out);
    } catch (const std::logic_error&) {
      threw = true;
    }
    REQUIRE_TRUE(threw, "P0.3: apply_inverse must throw std::logic_error when !inverses_ready()");

    // KfacOptimizer step_from_grad at step_ = 3 with invert_every = 5 while !inverses_ready():
    KfacConfig kcfg;
    kcfg.invert_every = 5;
    kcfg.cov_update_every = 1;
    KfacOptimizer kopt(kcfg, blocks, 4);
    kopt.set_step_count(3);
    kopt.estimator().begin_batch();
    double act[2] = {1.0, -0.5}, dy[2] = {0.3, 0.7};
    kopt.estimator().accumulate_dense(0, core::ConstMatrixView(act, 1, 2), false, core::ConstMatrixView(dy, 1, 2));
    double params[4] = {0.1, 0.2, 0.3, 0.4};
    auto kst = kopt.step_from_grad(params, g, 1, -1.0, 0.1);
    REQUIRE_TRUE(kopt.estimator().inverses_ready() && std::isfinite(kst.step_norm) && kst.step_norm > 0.0,
                 "P0.3: KfacOptimizer refreshes inverses when !inverses_ready() at non-multiple step");

    // KSpringOptimizer step_from_subsample at step = 3 with invert_every = 5:
    KSpringConfig kscfg;
    kscfg.invert_every = 5;
    kscfg.cov_update_every = 1;
    kscfg.subsample_size = 2;
    KSpringOptimizer ksopt(kscfg, blocks, 4, params);
    ksopt.state().step = 3;
    core::Tensor<double> O_sub({2, 4}, false);
    O_sub(0, 0) = 0.5;
    O_sub(0, 1) = -0.3;
    O_sub(0, 2) = 0.2;
    O_sub(0, 3) = 0.1;
    O_sub(1, 0) = -0.2;
    O_sub(1, 1) = 0.6;
    O_sub(1, 2) = -0.4;
    O_sub(1, 3) = 0.3;
    auto ksst = ksopt.step_from_subsample(params, g, O_sub.matrix_view(), {}, 4, false, -1.0, 0.1);
    REQUIRE_TRUE(ksopt.estimator().inverses_ready() && std::isfinite(ksst.step_norm) && ksst.step_norm > 0.0,
                 "P0.3: KSpringOptimizer refreshes inverses when !inverses_ready() at non-multiple step");

    // EkSpringOptimizer step_from_subsample at step = 3 with eig_update_every = 5 & !eigenbases_ready():
    EkSpringConfig ecfg;
    ecfg.eig_update_every = 5;
    ecfg.cov_update_every = 5;
    ecfg.cov_warmup_steps = 0;
    ecfg.subsample_size = 2;
    ecfg.use_geodesic = false;
    ecfg.use_oos_trust_region = false;
    EkSpringOptimizer eopt(ecfg, blocks, 4, params);
    eopt.state().step = 3;
    eopt.state().ekfac_step = 3;
    REQUIRE_TRUE(!eopt.estimator().eigenbases_ready(), "P0.3: fresh/restored EkSpring starts !eigenbases_ready()");
    auto est_st = eopt.step_from_subsample(params, g, O_sub.matrix_view(), {}, 4, false, -1.0, 0.1);
    REQUIRE_TRUE(eopt.estimator().eigenbases_ready() && std::isfinite(est_st.step_norm) && est_st.step_norm > 0.0,
                 "P0.3: EkSpringOptimizer refreshes eigenbases when !eigenbases_ready() at non-multiple step");
  }

  // 2. P0.5c: weighted_median ignores NaN / +Inf / -Inf without UB:
  {
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double inf = std::numeric_limits<double>::infinity();
    const double vals[6] = {nan, 10.0, inf, 2.0, -inf, 6.0};
    const double probs[6] = {0.5, 0.1, 0.2, 0.6, 0.1, 0.3};
    const double med = weighted_median(vals, probs, 6);
    REQUIRE_NEAR(med, 2.0, 1.0e-12, "P0.5c: weighted_median ignores NaN/Inf and returns finite weighted median");

    const double all_bad[2] = {nan, inf};
    const double bad_p[2] = {0.5, 0.5};
    REQUIRE_NEAR(weighted_median(all_bad, bad_p, 2), 0.0, 1.0e-12,
                 "P0.5c: weighted_median returns 0.0 cleanly when no finite values exist");
  }

  // 3. P1.1a: load_checkpoint_npz validates param-sized optimizer keys by leaf name:
  {
    const std::string path = "/tmp/nf_test_p11a_ckpt.npz";
    CheckpointPayload pay;
    pay.step = 2;
    pay.optimizer_type = "ekspring";
    pay.params = {1.0, 2.0, 3.0, 4.0};
    pay.positions = core::Tensor<double>({2, 3}, false);
    core::Tensor<double> bad_vel({3}, false);  // mismatch: P=4, size=3
    bad_vel[0] = bad_vel[1] = bad_vel[2] = 0.0;
    pay.opt_tensors["ekspring.velocity"] = bad_vel;
    save_checkpoint_npz(path, pay);

    bool threw_dot = false;
    try {
      (void)load_checkpoint_npz(path, 2, "ekspring", 4);
    } catch (const std::runtime_error&) {
      threw_dot = true;
    }
    REQUIRE_TRUE(threw_dot, "P1.1a: load_checkpoint_npz rejects mismatched 'ekspring.velocity' size");

    pay.opt_tensors.clear();
    pay.opt_tensors["adam.mu"] = bad_vel;
    save_checkpoint_npz(path, pay);
    bool threw_adam = false;
    try {
      (void)load_checkpoint_npz(path, 2, "adam", 4);
    } catch (const std::runtime_error&) {
      threw_adam = true;
    }
    REQUIRE_TRUE(threw_adam, "P1.1a: load_checkpoint_npz rejects mismatched 'adam.mu' size");

    // Non-param scalar key (size 1) must still load fine:
    pay.opt_tensors.clear();
    core::Tensor<double> good_vel({4}, false);
    for (int i = 0; i < 4; ++i)
      good_vel[static_cast<std::size_t>(i)] = 0.1 * i;
    core::Tensor<double> scalar_step({1}, false);
    scalar_step[0] = 2.0;
    pay.opt_tensors["ekspring.velocity"] = good_vel;
    pay.opt_tensors["opt_step"] = scalar_step;
    save_checkpoint_npz(path, pay);
    auto ro = load_checkpoint_npz(path, 2, "ekspring", 4);
    REQUIRE_TRUE(ro.restored && ro.payload.opt_tensors.at("ekspring.velocity").size() == 4,
                 "P1.1a: load_checkpoint_npz succeeds when param-sized keys match");
    std::remove(path.c_str());
  }

  // 4. P1.1b: NpyStreamAppender append resume (truncate=false):
  {
    const std::string npy_path = "/tmp/nf_test_p11b_append.npy";
    std::remove(npy_path.c_str());
    {
      NpyStreamAppender app;
      app.open(npy_path, {3}, /*truncate=*/true);
      double r0[3] = {1.0, 2.0, 3.0};
      double r1[3] = {4.0, 5.0, 6.0};
      double r2[3] = {7.0, 8.0, 9.0};
      app.append(r0);
      app.append(r1);
      app.append(r2);
    }
    {
      NpyStreamAppender app;
      app.open(npy_path, {3}, /*truncate=*/false);
      REQUIRE_TRUE(app.count() == 3, "P1.1b: resumed NpyStreamAppender count == 3");
      double r3[3] = {10.0, 11.0, 12.0};
      double r4[3] = {13.0, 14.0, 15.0};
      app.append(r3);
      app.append(r4);
      REQUIRE_TRUE(app.count() == 5, "P1.1b: appended NpyStreamAppender count == 5");
    }
    std::ifstream ifs(npy_path, std::ios::binary);
    std::vector<std::uint8_t> raw((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
    const core::Tensor<double> loaded = decode_npy_to_f64(raw.data(), raw.size());
    REQUIRE_TRUE(loaded.rank() == 2 && loaded.dim(0) == 5 && loaded.dim(1) == 3,
                 "P1.1b: loaded resumed .npy has exact shape (5, 3)");
    for (std::size_t i = 0; i < 15; ++i) {
      REQUIRE_NEAR(loaded.data()[i], static_cast<double>(i + 1), 1.0e-15, "P1.1b: resumed .npy element exact parity");
    }
    // Mismatched column shape must throw:
    bool threw_shape = false;
    try {
      NpyStreamAppender bad;
      bad.open(npy_path, {4}, /*truncate=*/false);
    } catch (const std::runtime_error&) {
      threw_shape = true;
    }
    REQUIRE_TRUE(threw_shape, "P1.1b: NpyStreamAppender rejects mismatched column shape on resume");
    std::remove(npy_path.c_str());
  }

  // 5. P1.1c: SpringOptimizer Adaptive damping & KSpring/EkSpring WeightDecayMode::Nullspace:
  {
    std::vector<ParamBlockMeta> blocks = {
        {"layer0/w", 0, 4, 2, 2, 1, false, 0, true, ParamBlockType::DenseKronecker, {2, 2}},
    };
    SpringConfig scfg;
    scfg.damping = {1.0e-3, DampingMode::Adaptive, 1.0e-5, 1.0e1, 0.0, 10000.0, 1.0e-3, 0.5};
    scfg.lr = {0.01, 0.0, 1000.0};
    scfg.weight_decay = 0.0;
    SpringOptimizer sopt(scfg, blocks);
    double p_s[4] = {1.0, -1.0, 0.5, 0.2};
    sopt.init(4, p_s);

    core::Tensor<double> O({2, 4}, false);
    O(0, 0) = 1.0;
    O(0, 1) = 0.0;
    O(0, 2) = 0.0;
    O(0, 3) = 0.0;
    O(1, 0) = 0.0;
    O(1, 1) = 1.0;
    O(1, 2) = 0.0;
    O(1, 3) = 0.0;
    MatrixScoreProvider prov(O.matrix_view(), {});
    const double el_lo[2] = {-1.0, 1.0};    // var = 1.0
    const double el_hi[2] = {-10.0, 10.0};  // var = 100.0 -> brake > 1!
    const auto st0 = sopt.step(p_s, prov, el_lo);
    REQUIRE_TRUE(sopt.state().adaptive_var.initialized, "P1.1c: Spring Adaptive initializes adaptive_var");
    const auto st1 = sopt.step(p_s, prov, el_hi);
    REQUIRE_TRUE(st1.damping > st0.damping * 1.5,
                 "P1.1c: Spring DampingMode::Adaptive increases damping on variance spike");

    // KSpringOptimizer WeightDecayMode::Nullspace: O_bar_r * delta_wd == 0!
    KSpringConfig kscfg;
    kscfg.lr = {1.0, 0.0, 1000.0};
    kscfg.subsample_size = 2;
    kscfg.momentum = 0.0;
    kscfg.weight_decay_mode = WeightDecayMode::Nullspace;
    double p_k0[4] = {1.0, 2.0, 3.0, 4.0};
    double p_k1[4] = {1.0, 2.0, 3.0, 4.0};
    double g0[4] = {0.0, 0.0, 0.0, 0.0};
    kscfg.weight_decay = 0.0;
    KSpringOptimizer ks_nowd(kscfg, blocks, 4, p_k0);
    kscfg.weight_decay = 0.5;
    KSpringOptimizer ks_wd(kscfg, blocks, 4, p_k1);
    O(0, 0) = 1.0;
    O(0, 1) = 0.5;
    O(0, 2) = 0.0;
    O(0, 3) = 0.0;
    O(1, 0) = 0.0;
    O(1, 1) = 1.0;
    O(1, 2) = 0.5;
    O(1, 3) = 0.0;
    // Center O along rows so O_bar = O - mean(O) is known:
    // Actually nullspace projection is orthogonal to O_bar_r (centered rows O_sub - mean_row(O_sub))!
    ks_nowd.step_from_subsample(p_k0, g0, O.matrix_view(), {}, 4, false, -1.0, 0.1);
    ks_wd.step_from_subsample(p_k1, g0, O.matrix_view(), {}, 4, false, -1.0, 0.1);
    double dw_ks[4];
    double dw_ks_norm = 0.0;
    for (int j = 0; j < 4; ++j) {
      dw_ks[j] = p_k1[j] - p_k0[j];
      dw_ks_norm += dw_ks[j] * dw_ks[j];
    }
    REQUIRE_TRUE(dw_ks_norm > 1.0e-4, "P1.1c: KSpring Nullspace WD produces non-zero weight decay step");
    // O_bar_r row = O[0] - mean(O), orthogonal to delta_wd:
    double obar_dot_ks = 0.0;
    for (int i = 0; i < 2; ++i) {
      double dot = 0.0;
      for (int j = 0; j < 4; ++j) {
        const double mean_j = 0.5 * (O(0, j) + O(1, j));
        dot += (O(i, j) - mean_j) * dw_ks[j];
      }
      obar_dot_ks += dot * dot;
    }
    REQUIRE_TRUE(std::sqrt(obar_dot_ks) < 1.0e-10,
                 "P1.1c: KSpring Nullspace WD satisfies ||O_bar_r * delta_wd|| < 1e-10");

    // KSpringOptimizer DampingMode::Adaptive updates damping across steps:
    {
      KSpringConfig kadp;
      kadp.damping = {1.0e-3, DampingMode::Adaptive, 1.0e-5, 1.0e1, 0.0, 10000.0, 1.0e-3, 0.5};
      kadp.lr = {0.01, 0.0, 1000.0};
      kadp.subsample_size = 2;
      double p_kadp[4] = {1.0, -1.0, 0.5, 0.2};
      KSpringOptimizer ks_adp(kadp, blocks, 4, p_kadp);
      const auto kst0 = ks_adp.step_from_subsample(p_kadp, g0, O.matrix_view(), {}, 2, false, -1.0, 1.0);
      REQUIRE_TRUE(ks_adp.state().adaptive_var.initialized, "P1.1c: KSpring Adaptive initializes adaptive_var");
      const auto kst1 = ks_adp.step_from_subsample(p_kadp, g0, O.matrix_view(), {}, 2, false, -1.0, 100.0);
      REQUIRE_TRUE(kst1.damping > kst0.damping * 1.5,
                   "P1.1c: KSpring DampingMode::Adaptive increases damping on variance spike");
    }

    // EkSpringOptimizer WeightDecayMode::Nullspace:
    EkSpringConfig ecfg;
    ecfg.lr = {1.0, 0.0, 1000.0};
    ecfg.subsample_size = 2;
    ecfg.momentum = {0.0, 0.0, 0};
    ecfg.weight_decay_mode = WeightDecayMode::Nullspace;
    ecfg.use_geodesic = false;
    ecfg.use_oos_trust_region = false;
    double p_e0[4] = {1.0, 2.0, 3.0, 4.0};
    double p_e1[4] = {1.0, 2.0, 3.0, 4.0};
    ecfg.weight_decay = 0.0;
    EkSpringOptimizer ek_nowd(ecfg, blocks, 4, p_e0);
    ecfg.weight_decay = 0.5;
    EkSpringOptimizer ek_wd(ecfg, blocks, 4, p_e1);
    ek_nowd.step_from_subsample(p_e0, g0, O.matrix_view(), {}, 4, false, -1.0, 0.1);
    ek_wd.step_from_subsample(p_e1, g0, O.matrix_view(), {}, 4, false, -1.0, 0.1);
    double dw_ek[4];
    double dw_ek_norm = 0.0;
    for (int j = 0; j < 4; ++j) {
      dw_ek[j] = p_e1[j] - p_e0[j];
      dw_ek_norm += dw_ek[j] * dw_ek[j];
    }
    REQUIRE_TRUE(dw_ek_norm > 1.0e-4, "P1.1c: EkSpring Nullspace WD produces non-zero weight decay step");
    double obar_dot_ek = 0.0;
    for (int i = 0; i < 2; ++i) {
      double dot = 0.0;
      for (int j = 0; j < 4; ++j) {
        const double mean_j = 0.5 * (O(0, j) + O(1, j));
        dot += (O(i, j) - mean_j) * dw_ek[j];
      }
      obar_dot_ek += dot * dot;
    }
    REQUIRE_TRUE(std::sqrt(obar_dot_ek) < 1.0e-10,
                 "P1.1c: EkSpring Nullspace WD satisfies ||O_bar_r * delta_wd|| < 1e-10");
  }

  // 6. P1.1e: smc_weights support in KfacOptimizer, KSpringOptimizer, EkSpringOptimizer step_wavefunction:
  {
    FiveBlockSyntheticWavefunction wf_u(false, 3030ULL), wf_w(false, 3030ULL);
    const std::size_t B = 4, P = wf_u.num_params();
    core::Tensor<double> pos({B, 6}, false);
    core::PCG64 rng(7070ULL);
    rng.fill_normal(pos.data(), pos.size(), 0.0, 0.8);
    // Concentrate all SMC weight on walker 0, while walker 1..3 have large opposing energies:
    const double el_re[4] = {-1.0, 50.0, -50.0, 20.0};
    const double w_skew[4] = {1000.0, 0.0, 0.0, 0.0};
    const double w_unif[4] = {1.0, 1.0, 1.0, 1.0};

    // With all weight on walker 0, clipped residual eps_bar_0 == (el_0 - el_0) == 0 -> ZERO parameter update!
    {
      KfacConfig kc;
      KfacOptimizer ko(kc, wf_w.param_blocks(), P);
      const auto st_w = ko.step_wavefunction(wf_w, pos.matrix_view(), el_re, nullptr, 5.0, false, true, 1, w_skew);
      REQUIRE_NEAR(st_w.step_norm, 0.0, 1.0e-12,
                   "P1.1e: KfacOptimizer::step_wavefunction honors smc_weights (zero residual when 1 walker carries "
                   "all weight)");
      KfacOptimizer ku(kc, wf_u.param_blocks(), P);
      const auto st_u = ku.step_wavefunction(wf_u, pos.matrix_view(), el_re, nullptr, 5.0, false, true, 1, w_unif);
      REQUIRE_TRUE(st_u.step_norm > 1.0e-6, "P1.1e: uniform weights produce non-zero Kfac update");
    }
    {
      KSpringConfig ksc;
      ksc.subsample_size = 4;
      std::vector<double> p0(P);
      wf_w.get_params(p0.data());
      KSpringOptimizer kso(ksc, wf_w.param_blocks(), P, p0.data());
      const auto st_w = kso.step_wavefunction(wf_w, pos.matrix_view(), el_re, nullptr, 1, w_skew);
      REQUIRE_NEAR(st_w.step_norm, 0.0, 1.0e-12, "P1.1e: KSpringOptimizer::step_wavefunction honors smc_weights");
    }
    {
      EkSpringConfig ec;
      ec.subsample_size = 4;
      ec.use_geodesic = false;
      ec.use_oos_trust_region = false;
      std::vector<double> p0(P);
      wf_w.get_params(p0.data());
      EkSpringOptimizer eso(ec, wf_w.param_blocks(), P, p0.data());
      const auto st_w = eso.step_wavefunction(wf_w, pos.matrix_view(), el_re, nullptr, 42ULL, 1, w_skew);
      REQUIRE_NEAR(st_w.step_norm, 0.0, 1.0e-12, "P1.1e: EkSpringOptimizer::step_wavefunction honors smc_weights");
    }
  }

  // 7. P1.1f & Stage 3.2a/3.2b: FieldDesc round-trip, strict as_bool, metric_drift null, NaN to_json, damping_delay=0,
  // make_optimizer, ResConfig inheritance:
  {
    auto cfg = presets::make_atom("He");
    cfg.network.lapnet.rescale_inputs = false;
    cfg.optim.adam.eps_root = 1.0e-6;
    cfg.optim.lamb.global_grad_clip = 2.5;
    cfg.optim.wqmc.huber_delta = 1.5;
    cfg.optim.basis_anchor.guiding_weight = 0.4;
    cfg.optim.maxmin_anchor.stiefel_lr = 0.08;
    cfg.optim.ekspring.cov_ema_decay = 0.91;
    cfg.optim.ekspring.damping.damping_delay = 0.0;
    cfg.optim.res.damping.damping_delay = 0.0;
    cfg.optim.res.step_scale = 0.7;
    cfg.observables.density_basis = "cc-pvdz";
    cfg.mcmc.metric_drift = true;
    cfg.sync_subconfigs();
    cfg.validate();  // damping_delay == 0.0 must be valid!

    const std::string j = cfg.to_json();
    auto rt = FermiNetConfig::from_json(j);
    rt.validate();
    REQUIRE_TRUE(!rt.network.lapnet.rescale_inputs, "P1.1f/3.2b: round-trip lapnet.rescale_inputs");
    REQUIRE_NEAR(rt.optim.adam.eps_root, 1.0e-6, 1.0e-15, "P1.1f/3.2b: round-trip adam.eps_root");
    REQUIRE_NEAR(rt.optim.lamb.global_grad_clip, 2.5, 1.0e-15, "P1.1f/3.2b: round-trip lamb.global_grad_clip");
    REQUIRE_NEAR(rt.optim.wqmc.huber_delta, 1.5, 1.0e-15, "P1.1f/3.2b: round-trip wqmc.huber_delta");
    REQUIRE_NEAR(rt.optim.basis_anchor.guiding_weight, 0.4, 1.0e-15,
                 "P1.1f/3.2b: round-trip basis_anchor.guiding_weight");
    REQUIRE_NEAR(rt.optim.maxmin_anchor.stiefel_lr, 0.08, 1.0e-15, "P1.1f/3.2b: round-trip maxmin_anchor.stiefel_lr");
    REQUIRE_NEAR(rt.optim.ekspring.cov_ema_decay, 0.91, 1.0e-15, "P1.1f/3.2b: round-trip ekspring.cov_ema_decay");
    REQUIRE_NEAR(rt.optim.res.step_scale, 0.7, 1.0e-15, "P1.1f/3.2b: round-trip res.step_scale");
    REQUIRE_TRUE(rt.observables.density_basis == "cc-pvdz", "P1.1f/3.2b: round-trip observables.density_basis");

    // P1.1f Gate 2 regression: parent/subconfig sync & alphabetical JSON walk must not clobber explicit overrides:
    {
      auto cfg_ov = presets::make_atom("He");
      cfg_ov.network.rescale_inputs = true;
      cfg_ov.network.lapnet.rescale_inputs = false;
      cfg_ov.optim.lr.rate = 0.05;
      cfg_ov.optim.lr.delay = 10000.0;
      cfg_ov.optim.clip_median = false;
      cfg_ov.optim.clip_local_energy = 5.0;
      cfg_ov.optim.res.lr.rate = 0.0125;
      cfg_ov.optim.res.lr.delay = 250.0;
      cfg_ov.optim.res.clip_from_median = true;
      cfg_ov.optim.res.clip_local_energy = 7.5;
      cfg_ov.optim.spring.lr.delay = 777.0;
      const std::string j_ov = cfg_ov.to_json();
      const auto rt_ov = FermiNetConfig::from_json(j_ov);
      REQUIRE_TRUE(rt_ov.network.rescale_inputs, "P1.1f: round-trip network.rescale_inputs=true");
      REQUIRE_TRUE(
          !rt_ov.network.lapnet.rescale_inputs,
          "P1.1f: round-trip preserves network.lapnet.rescale_inputs=false despite network.rescale_inputs=true");
      REQUIRE_NEAR(rt_ov.optim.lr.rate, 0.05, 1.0e-15, "P1.1f: round-trip optim.lr.rate");
      REQUIRE_NEAR(rt_ov.optim.lr.delay, 10000.0, 1.0e-15, "P1.1f: round-trip optim.lr.delay");
      REQUIRE_NEAR(rt_ov.optim.res.lr.rate, 0.0125, 1.0e-15, "P1.1f: round-trip preserves optim.res.lr.rate override");
      REQUIRE_NEAR(rt_ov.optim.res.lr.delay, 250.0, 1.0e-15, "P1.1f: round-trip preserves optim.res.lr.delay override");
      REQUIRE_TRUE(rt_ov.optim.res.clip_from_median, "P1.1f: round-trip preserves optim.res.clip_from_median override");
      REQUIRE_NEAR(rt_ov.optim.res.clip_local_energy, 7.5, 1.0e-15,
                   "P1.1f: round-trip preserves optim.res.clip_local_energy override");
      REQUIRE_NEAR(rt_ov.optim.spring.lr.delay, 777.0, 1.0e-15,
                   "P1.1f: round-trip preserves optim.spring.lr.delay override");
      REQUIRE_TRUE(rt_ov.to_json() == j_ov,
                   "P1.1f: full FermiNetConfig::from_json(cfg.to_json()).to_json() == cfg.to_json()");
    }

    // metric_drift null resets optional:
    auto rt_null = FermiNetConfig::from_json("{\"mcmc\": {\"metric_drift\": true}}");
    REQUIRE_TRUE(rt_null.mcmc.metric_drift.has_value() && *rt_null.mcmc.metric_drift,
                 "P1.1f: metric_drift=true parsed");
    auto rt_reset = FermiNetConfig::from_json("{\"mcmc\": {\"metric_drift\": true, \"unr_metric_drift\": null}}");
    REQUIRE_TRUE(!rt_reset.mcmc.metric_drift.has_value(),
                 "P1.1f: null mcmc.unr_metric_drift resets metric_drift to nullopt");

    // Invalid bool throws:
    bool threw_bool = false;
    try {
      (void)FermiNetConfig::from_json("{\"smc\": {\"enabled\": \"maybe\"}}");
    } catch (const std::invalid_argument&) {
      threw_bool = true;
    }
    REQUIRE_TRUE(threw_bool, "P1.1f: from_json rejects invalid boolean string 'maybe'");

    // to_json rejects NaN/Inf:
    auto bad_nan = cfg;
    bad_nan.optim.kfac.damping = std::numeric_limits<double>::quiet_NaN();
    bool threw_nan = false;
    try {
      (void)bad_nan.to_json();
    } catch (const std::invalid_argument&) {
      threw_nan = true;
    }
    REQUIRE_TRUE(threw_nan, "P1.1f: to_json rejects NaN");

    // Stage 3.2a: ResConfig inherits EkSpringConfig & make_optimizer polymorphic factory:
    ResConfig rc;
    rc.lr_damping_coscale = 0.25;
    rc.damping_noise_floor_scale = 0.5;
    rc.center_diag = true;
    EkSpringConfig ec_conv = rc.to_ekspring_config();
    REQUIRE_NEAR(ec_conv.lr_damping_coscale, 0.25, 1.0e-15, "Stage 3.2a: ResConfig inherits lr_damping_coscale");
    REQUIRE_NEAR(ec_conv.damping_noise_floor_scale, 0.5, 1.0e-15,
                 "Stage 3.2a: ResConfig inherits damping_noise_floor_scale");
    REQUIRE_TRUE(ec_conv.center_diag, "Stage 3.2a: ResConfig inherits center_diag");

    std::vector<ParamBlockMeta> blocks = {
        {"layer0/w", 0, 4, 2, 2, 1, false, 0, true, ParamBlockType::DenseKronecker, {2, 2}},
    };
    const double p0[4] = {0.1, 0.2, 0.3, 0.4};
    cfg.optim.optimizer = "none";
    REQUIRE_TRUE(make_optimizer(cfg.optim, blocks, 4, p0) == nullptr,
                 "Stage 3.2a: make_optimizer('none') returns nullptr");
    for (const char* name : {"adam", "lamb", "kfac", "spring", "kspring", "ekspring", "res", "proximal_ekspring"}) {
      cfg.optim.optimizer = name;
      auto opt = make_optimizer(cfg.optim, blocks, 4, p0);
      REQUIRE_TRUE(opt != nullptr, (std::string("Stage 3.2a: make_optimizer creates ") + name).c_str());
    }

    // PR #60 audit guards:
    // (a) clip_and_center_local_energies filters NaN/Inf across median/mean & center_at_clipped=false:
    {
      const double nan = std::numeric_limits<double>::quiet_NaN();
      const double inf = std::numeric_limits<double>::infinity();
      const double el_re[5] = {nan, 1.0, 2.0, inf, 3.0};
      const double el_im[5] = {-inf, -0.5, 0.0, nan, 0.5};
      for (bool med : {true, false}) {
        for (bool ctr_clip : {true, false}) {
          const auto cr =
              clip_and_center_local_energies(el_re, el_im, 5, /*is_complex=*/true, 5.0, med, ctr_clip, nullptr);
          REQUIRE_TRUE(std::isfinite(cr.clipped_mean_re) && std::isfinite(cr.clipped_mean_im) &&
                           std::isfinite(cr.clipped_variance),
                       "clip_and_center_local_energies clipped stats finite under NaN/Inf");
          for (double x : cr.eps_bar) {
            REQUIRE_TRUE(std::isfinite(x), "clip_and_center_local_energies eps_bar finite under NaN/Inf");
          }
        }
      }
    }

    // (b) KfacCurvatureEstimator !eigenbases_ready_ throws logic_error (even under -DNDEBUG),
    //     and KfacOptimizer with cov_update_every > 1 refreshes cold curvature when !inverses_ready():
    {
      KfacCurvatureEstimator est(blocks, 4);
      double buf[4]{};
      int threw_cnt = 0;
      try {
        est.extract_kfac_diag(buf);
      } catch (const std::logic_error&) {
        ++threw_cnt;
      }
      try {
        est.compute_pi_damping_cross(buf, 1e-3, buf);
      } catch (const std::logic_error&) {
        ++threw_cnt;
      }
      try {
        est.project_to_eigenbasis(p0, buf);
      } catch (const std::logic_error&) {
        ++threw_cnt;
      }
      try {
        est.lift_from_eigenbasis(p0, buf);
      } catch (const std::logic_error&) {
        ++threw_cnt;
      }
      REQUIRE_TRUE(threw_cnt == 4, "KfacCurvatureEstimator throws std::logic_error before update_eigenbases()");

      KfacConfig kc;
      kc.cov_update_every = 4;
      kc.invert_every = 4;
      KfacOptimizer kopt(kc, blocks, 4);
      kopt.set_step_count(1);  // simulate checkpoint restore at step_ % cov_update_every != 0
      REQUIRE_TRUE(!kopt.estimator().inverses_ready(), "cold KfacOptimizer starts !inverses_ready()");
      CurvedGaussianWavefunction gwf(0.2, -0.1, 0.0);
      std::vector<ParamBlockMeta> gblocks = gwf.param_blocks();
      KfacOptimizer kopt_wf(kc, gblocks, gwf.num_params());
      kopt_wf.set_step_count(1);
      core::Tensor<double> pos({4, 3}, true);
      pos(0, 0) = -0.7;
      pos(1, 0) = -0.2;
      pos(2, 0) = 0.3;
      pos(3, 0) = 0.9;
      const double el4[4] = {-0.5, -0.4, -0.6, -0.45};
      kopt_wf.step_wavefunction(gwf, pos.matrix_view(), el4);
      REQUIRE_TRUE(kopt_wf.estimator().inverses_ready(), "KfacOptimizer latches inverses_ready");
      REQUIRE_TRUE(kopt_wf.estimator().factor_diag(0).data()[0] > 0.0,
                   "KfacOptimizer post-restore cold step updates curvature EMA when step % cov_update_every != 0");
    }

    // (c) 64-bit integer lossless JSON round-trip (> 2^53 and >= 1e17) & CLI override preservation:
    {
      FermiNetConfig c64 = FermiNetConfig::from_json("{}");
      constexpr std::uint64_t kSeed64 = 18014398509481984ULL + 777ULL;  // > 2^54 and > 1e16
      constexpr std::size_t kBytes64 = 250000000000000003ULL;           // > 2.5e17 (scientific notation in double)
      c64.optim.robust.fs_sgld_seed = kSeed64;
      c64.optim.spring.gram.streaming_max_bytes = kBytes64;
      const FermiNetConfig c64_rt = FermiNetConfig::from_json(c64.to_json());
      REQUIRE_TRUE(c64_rt.optim.robust.fs_sgld_seed == kSeed64,
                   "64-bit fs_sgld_seed round-trips losslessly through JSON");
      REQUIRE_TRUE(c64_rt.optim.spring.gram.streaming_max_bytes == kBytes64,
                   "64-bit streaming_max_bytes >= 1e17 round-trips without scientific-notation error");

      FermiNetConfig c_cli;
      c_cli.apply_cli_override("--optim.ekspring.lr.rate=0.0125");
      c_cli.apply_cli_override("--batch_size=256");
      REQUIRE_NEAR(c_cli.optim.ekspring.lr.rate, 0.0125, 1.0e-15,
                   "apply_cli_override preserves explicit sub-optimizer lr.rate across subsequent flags");
      c_cli.apply_cli_override("--optim.lr.rate=0.08");
      REQUIRE_NEAR(c_cli.optim.ekspring.lr.rate, 0.0125, 1.0e-15,
                   "top-level optim.lr.rate override preserves previously customized optim.ekspring.lr.rate");
      REQUIRE_NEAR(c_cli.optim.spring.lr.rate, 0.08, 1.0e-15,
                   "top-level optim.lr.rate override propagates to non-overridden sub-optimizers");
    }

    // (d) NpyStreamAppender trailing-byte rejection & 64-byte external .npy header re-padding:
    {
      const auto tag = static_cast<unsigned long long>(std::chrono::steady_clock::now().time_since_epoch().count());
      const std::string npy_path =
          (std::filesystem::temp_directory_path() / ("ferminet_test_npy_repad_" + std::to_string(tag) + ".npy"))
              .string();
      const double init_rows[4] = {1.25, 2.5, 3.75, 5.0};
      const auto bytes64 = encode_npy_f64(init_rows, {2, 2});
      {
        std::ofstream ofs(npy_path, std::ios::binary | std::ios::trunc);
        ofs.write(reinterpret_cast<const char*>(bytes64.data()), static_cast<std::streamsize>(bytes64.size()));
      }
      // Re-open 64-byte-header .npy without truncate -> must re-pad to >= 128 bytes and append cleanly:
      {
        NpyStreamAppender app(npy_path, {2}, /*truncate=*/false);
        REQUIRE_TRUE(app.count() == 2, "NpyStreamAppender resumes 2 existing rows from 64-byte .npy");
        const double row3[2] = {6.25, 7.5};
        app.append(row3);
        REQUIRE_TRUE(app.count() == 3, "NpyStreamAppender appends 3rd row after header re-pad");
      }
      {
        std::ifstream ifs(npy_path, std::ios::binary | std::ios::ate);
        const std::size_t fsz = static_cast<std::size_t>(ifs.tellg());
        ifs.seekg(0, std::ios::beg);
        std::vector<std::uint8_t> raw(fsz);
        ifs.read(reinterpret_cast<char*>(raw.data()), static_cast<std::streamsize>(fsz));
        const auto dec = decode_npy_to_f64(raw.data(), raw.size());
        REQUIRE_TRUE(dec.rank() == 2 && dec.dim(0) == 3 && dec.dim(1) == 2, "Re-padded .npy decodes with shape (3, 2)");
        REQUIRE_NEAR(dec(0, 0), 1.25, 1e-15, "Re-padded .npy row 0 preserved");
        REQUIRE_NEAR(dec(2, 1), 7.5, 1e-15, "Re-padded .npy row 2 appended");
      }
      // Append 4 trailing garbage bytes -> open(truncate=false) must throw:
      {
        std::ofstream ofs(npy_path, std::ios::binary | std::ios::app);
        const char junk[4] = {'x', 'y', 'z', 'w'};
        ofs.write(junk, 4);
      }
      bool threw_trailing = false;
      try {
        NpyStreamAppender bad_app(npy_path, {2}, /*truncate=*/false);
      } catch (const std::runtime_error&) {
        threw_trailing = true;
      }
      std::remove(npy_path.c_str());
      REQUIRE_TRUE(threw_trailing, "NpyStreamAppender rejects .npy with trailing partial-row bytes");
    }
  }
}

void test_det_mitosis_curvature_sync() {
  // Multi-determinant NodusFormer-structured test wavefunction (K=4, ne=3, rank=2, d_g=4, d_a=4, na=2)
  // covering ALL block types involved in det_mitosis:
  //   - Unaffected backbone `layers/embed` (RepeatedDenseKronecker [3, 4])
  //   - Det-indexed `envelope/0/pi` (Diagonal [na=2, K*ne=12])
  //   - Det-indexed `envelope/0/sigma` (QmcBlockedDense [3, 3, na=2, K*ne=12], out_dim = 3*K*ne = 36)
  //   - Det-indexed `orbital_1e/0` (RepeatedDenseKronecker [d_g=4, K*ne=12] WITH bias placed before weights!)
  //   - Det-indexed `orbital_lr/0` (RepeatedDenseKronecker [d_a=4, K*rank=8])
  //   - Det-indexed `lowrank_v` in BOTH `!lowrank_v_kronecker` (Diagonal [K=4, rank=2, ne=3])
  //     and `lowrank_v_kronecker` (4 per-det RepeatedDenseKronecker [rank=2, ne=3]) modes
  //   - Det-indexed `det_log_weights` (Diagonal [K=4])
  struct MitosisMockWavefunction final : Wavefunction {
    enum : std::size_t { kDets = 4, kNe = 3, kRank = 2, kNa = 2, kDg = 4, kDa = 4 };

    SystemSpec sys;
    bool lv_kron = false;
    std::vector<ParamBlockMeta> blocks;
    std::vector<double> theta;

    std::size_t blk_embed = 0, off_embed = 0;
    std::size_t blk_env_pi = 0, off_env_pi = 0;
    std::size_t blk_env_sig = 0, off_env_sig = 0;
    std::size_t blk_o1e = 0, off_o1e_b = 0, off_o1e_w = 0;
    std::size_t blk_olr = 0, off_olr_w = 0;
    std::size_t blk_lv_diag = 0, off_lv = 0;
    std::vector<std::size_t> blk_lv_kron;
    std::size_t blk_det_w = 0, off_det_w = 0;

    explicit MitosisMockWavefunction(bool lowrank_v_kron) : lv_kron(lowrank_v_kron) {
      sys.ndim = 3;
      sys.nspins = {2, 1};
      sys.atoms = {Atom("Li", 3, {0.0, 0.0, 0.0}), Atom("H", 1, {0.0, 0.0, 2.0})};

      std::size_t cur = 0;
      auto push_blk = [&](ParamBlockMeta b) {
        const std::size_t idx = blocks.size();
        blocks.push_back(std::move(b));
        return idx;
      };

      // 1. Unaffected backbone `layers/embed` [3, 4]
      off_embed = cur;
      blk_embed = push_blk({"layers/embed",
                            cur,
                            3 * kDg,
                            3,
                            kDg,
                            kNe,
                            false,
                            0,
                            true,
                            ParamBlockType::RepeatedDenseKronecker,
                            {3, kDg}});
      cur += 3 * kDg;

      // 2. `envelope/0/pi` Diagonal [na=2, K*ne=12]
      off_env_pi = cur;
      blk_env_pi = push_blk({"envelope/0/pi",
                             cur,
                             kNa * kDets * kNe,
                             0,
                             0,
                             1,
                             false,
                             0,
                             false,
                             ParamBlockType::Diagonal,
                             {kNa, kDets * kNe}});
      cur += kNa * kDets * kNe;

      // 3. `envelope/0/sigma` QmcBlockedDense [3, 3, na=2, K*ne=12] (out_dim = 3 * K * ne = 36, repeat_count = na = 2)
      off_env_sig = cur;
      const std::size_t sz_esig = 3 * 3 * kNa * kDets * kNe;
      blk_env_sig = push_blk({"envelope/0/sigma",
                              cur,
                              sz_esig,
                              3,
                              3 * kDets * kNe,
                              kNa,
                              false,
                              0,
                              false,
                              ParamBlockType::QmcBlockedDense,
                              {3, 3, kNa, kDets * kNe}});
      cur += sz_esig;

      // 4. `orbital_1e/0`: bias [K*ne] BEFORE weight [d_g, K*ne] (exact NodusFormer alphabetical order!)
      const std::size_t d_out_1e = kDets * kNe;
      off_o1e_b = cur;
      cur += d_out_1e;
      off_o1e_w = cur;
      blk_o1e = push_blk({"orbital_1e/0",
                          off_o1e_w,
                          kDg * d_out_1e + d_out_1e,
                          kDg,
                          d_out_1e,
                          kNe,
                          true,
                          off_o1e_b,
                          true,
                          ParamBlockType::RepeatedDenseKronecker,
                          {kDg, d_out_1e}});
      cur += kDg * d_out_1e;

      // 5. `orbital_lr/0` [d_a=4, K*rank=8]
      const std::size_t d_out_lr = kDets * kRank;
      off_olr_w = cur;
      blk_olr = push_blk({"orbital_lr/0",
                          cur,
                          kDa * d_out_lr,
                          kDa,
                          d_out_lr,
                          kNe,
                          false,
                          0,
                          true,
                          ParamBlockType::RepeatedDenseKronecker,
                          {kDa, d_out_lr}});
      cur += kDa * d_out_lr;

      // 6. `lowrank_v` [K=4, rank=2, ne=3]
      off_lv = cur;
      const std::size_t sz_lv_one = kRank * kNe;
      if (!lv_kron) {
        blk_lv_diag = push_blk({"lowrank_v",
                                cur,
                                kDets * sz_lv_one,
                                0,
                                0,
                                1,
                                false,
                                0,
                                true,
                                ParamBlockType::Diagonal,
                                {kDets, kRank, kNe}});
        cur += kDets * sz_lv_one;
      } else {
        blk_lv_kron.resize(kDets);
        for (std::size_t k = 0; k < kDets; ++k) {
          blk_lv_kron[k] = push_blk({"lowrank_v/" + std::to_string(k),
                                     cur,
                                     sz_lv_one,
                                     kRank,
                                     kNe,
                                     kNe,
                                     false,
                                     0,
                                     true,
                                     ParamBlockType::RepeatedDenseKronecker,
                                     {kRank, kNe}});
          cur += sz_lv_one;
        }
      }

      // 7. `det_log_weights` Diagonal [K=4]
      off_det_w = cur;
      blk_det_w =
          push_blk({"det_log_weights", cur, kDets, 0, 0, 1, false, 0, false, ParamBlockType::Diagonal, {kDets}});
      cur += kDets;

      theta.resize(cur, 0.0);
      core::PCG64 rng(20261225ULL);
      rng.fill_normal(theta.data(), theta.size(), 0.0, 0.25);
      // Make det 0 dominant, dets 1 & 2 moderate, and det 3 dead (`alpha_3 = -60` -> ~0 gradient/curvature!):
      theta[off_det_w + 0] = 1.6;
      theta[off_det_w + 1] = 0.2;
      theta[off_det_w + 2] = -0.3;
      theta[off_det_w + 3] = -60.0;
    }

    DetCurvatureMitosisSpec make_mitosis_spec(std::size_t kp, std::size_t kd) const {
      DetCurvatureMitosisSpec s;
      s.num_dets = kDets;
      s.parents = {kp};
      s.children = {kd};
      s.diag_blocks.push_back({blk_env_pi, kNa, kNe});
      s.diag_blocks.push_back({blk_det_w, 1, 1});
      if (!lv_kron) {
        s.diag_blocks.push_back({blk_lv_diag, 1, kRank * kNe});
      } else {
        s.per_det_kron_groups.push_back({blk_lv_kron});
      }
      s.joint_kron_blocks.push_back({blk_env_sig, kNe});
      s.joint_kron_blocks.push_back({blk_o1e, kNe});
      s.joint_kron_blocks.push_back({blk_olr, kRank});
      return s;
    }

    void apply_param_mitosis(std::size_t kp, std::size_t kd) {
      auto copy_cols = [&](std::size_t off, std::size_t rows, std::size_t M) {
        const std::size_t stride = kDets * M;
        for (std::size_t r = 0; r < rows; ++r) {
          std::memcpy(theta.data() + off + r * stride + kd * M, theta.data() + off + r * stride + kp * M,
                      M * sizeof(double));
        }
      };
      copy_cols(off_env_pi, kNa, kNe);
      copy_cols(off_env_sig, 3 * 3 * kNa, kNe);
      copy_cols(off_o1e_b, 1, kNe);
      copy_cols(off_o1e_w, kDg, kNe);
      copy_cols(off_olr_w, kDa, kRank);
      copy_cols(off_lv, 1, kRank * kNe);
      const double a_split = theta[off_det_w + kp] - std::log(2.0);
      theta[off_det_w + kp] = a_split;
      theta[off_det_w + kd] = a_split;
    }

    const SystemSpec& system() const noexcept override { return sys; }
    std::size_t num_params() const noexcept override { return theta.size(); }
    const std::vector<ParamBlockMeta>& param_blocks() const noexcept override { return blocks; }
    void get_params(double* out) const override { std::memcpy(out, theta.data(), theta.size() * sizeof(double)); }
    void set_params(const double* in) override { std::memcpy(theta.data(), in, theta.size() * sizeof(double)); }

    // Smooth log-sum-exp over K determinants with exact analytic gradients & KFAC accumulator calls!
    PsiVal eval_impl(core::ConstMatrixView R, double* dtheta, KfacBlockAccumulator* kfac_acc) const {
      // Embed: g = R @ W_embed  ([ne=3, 3] @ [3, d_g=4] -> [3, 4])
      double g[kNe][kDg]{};
      for (std::size_t i = 0; i < kNe; ++i) {
        for (std::size_t c = 0; c < kDg; ++c) {
          double acc = 0.0;
          for (std::size_t d = 0; d < 3; ++d) {
            acc += R(i, d) * theta[off_embed + d * kDg + c];
          }
          g[i][c] = std::tanh(acc + 0.1 * static_cast<double>(i + 1));
        }
      }
      // Per-det scalar proxy `L_k` combining env_pi, env_sig, orbital_1e (w+b), orbital_lr, lowrank_v:
      double L[kDets]{};
      for (std::size_t k = 0; k < kDets; ++k) {
        double lk = 0.0;
        for (std::size_t i = 0; i < kNe; ++i) {
          const std::size_t col1e = k * kNe + i;
          double orb = theta[off_o1e_b + col1e];
          for (std::size_t c = 0; c < kDg; ++c) {
            orb += g[i][c] * theta[off_o1e_w + c * (kDets * kNe) + col1e];
          }
          double env = 0.0;
          for (std::size_t a = 0; a < kNa; ++a) {
            const double dx = R(i, 0) - sys.atoms[a].coords[0];
            const double dy = R(i, 1) - sys.atoms[a].coords[1];
            const double dz = R(i, 2) - sys.atoms[a].coords[2];
            const double u[3] = {dx, dy, dz};
            double r_sq = 1.0e-4;
            for (std::size_t al = 0; al < 3; ++al) {
              for (std::size_t be = 0; be < 3; ++be) {
                const double s = theta[off_env_sig + ((al * 3 + be) * kNa + a) * (kDets * kNe) + col1e];
                r_sq += 0.05 * (u[al] * s) * (u[al] * s);
              }
            }
            env += theta[off_env_pi + a * (kDets * kNe) + col1e] * std::exp(-0.2 * std::sqrt(r_sq));
          }
          double lr = 0.0;
          for (std::size_t r = 0; r < kRank; ++r) {
            const std::size_t col_lr = k * kRank + r;
            double p_ir = 0.0;
            for (std::size_t c = 0; c < kDa; ++c) {
              p_ir += g[i][c] * theta[off_olr_w + c * (kDets * kRank) + col_lr];
            }
            lr += p_ir * theta[off_lv + (k * kRank + r) * kNe + i];
          }
          lk += (orb * env + lr) * (0.3 + 0.1 * static_cast<double>(i));
        }
        L[k] = lk;
      }

      double mean_a = 0.0;
      for (std::size_t k = 0; k < kDets; ++k)
        mean_a += theta[off_det_w + k];
      mean_a /= static_cast<double>(kDets);
      double eff[kDets]{};
      double max_e = -1.0e300;
      for (std::size_t k = 0; k < kDets; ++k) {
        eff[k] = L[k] + (theta[off_det_w + k] - mean_a);
        max_e = std::max(max_e, eff[k]);
      }
      double sum_w = 0.0;
      double pk[kDets]{};
      for (std::size_t k = 0; k < kDets; ++k) {
        pk[k] = std::exp(eff[k] - max_e);
        sum_w += pk[k];
      }
      for (std::size_t k = 0; k < kDets; ++k)
        pk[k] /= sum_w;
      const double log_abs = max_e + std::log(sum_w);

      if (dtheta != nullptr || kfac_acc != nullptr) {
        std::vector<double> g_local(theta.size(), 0.0);
        double* dg_out = dtheta ? dtheta : g_local.data();
        std::memset(dg_out, 0, theta.size() * sizeof(double));

        core::Tensor<double> X_emb({kNe, 3}, true);
        core::Tensor<double> dY_emb({kNe, kDg}, true);
        core::Tensor<double> X_g({kNe, kDg}, true);
        core::Tensor<double> dY_o1e({kNe, kDets * kNe}, true);
        core::Tensor<double> dY_olr({kNe, kDets * kRank}, true);
        std::array<core::Tensor<double>, kNa> ae_atom;
        std::array<core::Tensor<double>, kNa> dY_esig;
        for (std::size_t a = 0; a < kNa; ++a) {
          ae_atom[a].resize({kNe, 3}, true);
          dY_esig[a].resize({kNe, 3 * kDets * kNe}, true);
        }
        std::array<core::Tensor<double>, kDets> X_lv, dY_lv;
        for (std::size_t k = 0; k < kDets; ++k) {
          X_lv[k].resize({kNe, kRank}, true);
          dY_lv[k].resize({kNe, kNe}, true);
        }

        for (std::size_t i = 0; i < kNe; ++i) {
          for (std::size_t d = 0; d < 3; ++d)
            X_emb(i, d) = R(i, d);
          for (std::size_t c = 0; c < kDg; ++c)
            X_g(i, c) = g[i][c];
          for (std::size_t a = 0; a < kNa; ++a) {
            for (std::size_t d = 0; d < 3; ++d) {
              ae_atom[a](i, d) = R(i, d) - sys.atoms[a].coords[d];
            }
          }
        }

        for (std::size_t k = 0; k < kDets; ++k) {
          dg_out[off_det_w + k] = pk[k] - (1.0 / static_cast<double>(kDets));
          const double dlk = pk[k];
          for (std::size_t i = 0; i < kNe; ++i) {
            const double wi = dlk * (0.3 + 0.1 * static_cast<double>(i));
            const std::size_t col1e = k * kNe + i;
            double orb = theta[off_o1e_b + col1e];
            for (std::size_t c = 0; c < kDg; ++c) {
              orb += g[i][c] * theta[off_o1e_w + c * (kDets * kNe) + col1e];
            }
            double env = 0.0;
            for (std::size_t a = 0; a < kNa; ++a) {
              double r_sq = 1.0e-4;
              for (std::size_t al = 0; al < 3; ++al) {
                const double u_al = ae_atom[a](i, al);
                for (std::size_t be = 0; be < 3; ++be) {
                  const double s = theta[off_env_sig + ((al * 3 + be) * kNa + a) * (kDets * kNe) + col1e];
                  r_sq += 0.05 * (u_al * s) * (u_al * s);
                }
              }
              env += theta[off_env_pi + a * (kDets * kNe) + col1e] * std::exp(-0.2 * std::sqrt(r_sq));
            }

            const double d_orb = wi * env;
            const double d_env = wi * orb;
            dY_o1e(i, col1e) += d_orb;
            dg_out[off_o1e_b + col1e] += d_orb;
            for (std::size_t c = 0; c < kDg; ++c) {
              dg_out[off_o1e_w + c * (kDets * kNe) + col1e] += g[i][c] * d_orb;
              dY_emb(i, c) += d_orb * theta[off_o1e_w + c * (kDets * kNe) + col1e] * (1.0 - g[i][c] * g[i][c]);
            }

            for (std::size_t a = 0; a < kNa; ++a) {
              double r_sq = 1.0e-4;
              for (std::size_t al = 0; al < 3; ++al) {
                const double u_al = ae_atom[a](i, al);
                for (std::size_t be = 0; be < 3; ++be) {
                  const double s = theta[off_env_sig + ((al * 3 + be) * kNa + a) * (kDets * kNe) + col1e];
                  r_sq += 0.05 * (u_al * s) * (u_al * s);
                }
              }
              const double r_norm = std::sqrt(r_sq);
              const double ex = std::exp(-0.2 * r_norm);
              const double pi_v = theta[off_env_pi + a * (kDets * kNe) + col1e];
              dg_out[off_env_pi + a * (kDets * kNe) + col1e] += d_env * ex;
              const double coeff = d_env * pi_v * ex * (-0.2 / (2.0 * r_norm)) * 0.1;
              for (std::size_t al = 0; al < 3; ++al) {
                const double u_al = ae_atom[a](i, al);
                for (std::size_t be = 0; be < 3; ++be) {
                  const std::size_t idx = off_env_sig + ((al * 3 + be) * kNa + a) * (kDets * kNe) + col1e;
                  const double s = theta[idx];
                  dg_out[idx] += coeff * u_al * u_al * s;
                  dY_esig[a](i, be * (kDets * kNe) + col1e) += coeff * u_al * s;
                }
              }
            }

            for (std::size_t r = 0; r < kRank; ++r) {
              const std::size_t col_lr = k * kRank + r;
              double p_ir = 0.0;
              for (std::size_t c = 0; c < kDa; ++c) {
                p_ir += g[i][c] * theta[off_olr_w + c * (kDets * kRank) + col_lr];
              }
              const double v_val = theta[off_lv + (k * kRank + r) * kNe + i];
              const double d_pir = wi * v_val;
              dY_olr(i, col_lr) += d_pir;
              for (std::size_t c = 0; c < kDa; ++c) {
                dg_out[off_olr_w + c * (kDets * kRank) + col_lr] += g[i][c] * d_pir;
                dY_emb(i, c) += d_pir * theta[off_olr_w + c * (kDets * kRank) + col_lr] * (1.0 - g[i][c] * g[i][c]);
              }
              dg_out[off_lv + (k * kRank + r) * kNe + i] += wi * p_ir;
              X_lv[k](i, r) = p_ir;
              dY_lv[k](i, i) += wi;
            }
          }
        }

        for (std::size_t i = 0; i < kNe; ++i) {
          for (std::size_t d = 0; d < 3; ++d) {
            for (std::size_t c = 0; c < kDg; ++c) {
              dg_out[off_embed + d * kDg + c] += X_emb(i, d) * dY_emb(i, c);
            }
          }
        }

        if (kfac_acc != nullptr) {
          kfac_acc->accumulate_dense(blk_embed, X_emb.matrix_view(), false, dY_emb.matrix_view());
          kfac_acc->accumulate_diagonal(blk_env_pi, dg_out + off_env_pi, nullptr, kNa * kDets * kNe);
          for (std::size_t a = 0; a < kNa; ++a) {
            kfac_acc->accumulate_qmc_blocked_dense(blk_env_sig, a, ae_atom[a].matrix_view(), dY_esig[a].matrix_view());
          }
          kfac_acc->accumulate_dense(blk_o1e, X_g.matrix_view(), true, dY_o1e.matrix_view());
          kfac_acc->accumulate_dense(blk_olr, X_g.matrix_view(), false, dY_olr.matrix_view());
          if (!lv_kron) {
            kfac_acc->accumulate_diagonal(blk_lv_diag, dg_out + off_lv, nullptr, kDets * kRank * kNe);
          } else {
            for (std::size_t k = 0; k < kDets; ++k) {
              kfac_acc->accumulate_dense(blk_lv_kron[k], X_lv[k].matrix_view(), false, dY_lv[k].matrix_view());
            }
          }
          kfac_acc->accumulate_diagonal(blk_det_w, dg_out + off_det_w, nullptr, kDets);
        }
      }
      return PsiVal{1.0, log_abs, false};
    }

    PsiVal eval_log_psi(core::ConstMatrixView R, core::Arena&) const override { return eval_impl(R, nullptr, nullptr); }
    JetEvalResult eval_jet(core::ConstMatrixView R, double*, double*, core::Arena& a, const double*) const override {
      JetEvalResult jr;
      jr.psi = eval_log_psi(R, a);
      return jr;
    }
    PsiVal eval_param_grad(core::ConstMatrixView R,
                           double* dtheta_re,
                           double*,
                           core::Arena&,
                           KfacBlockAccumulator* kfac_acc) const override {
      return eval_impl(R, dtheta_re, kfac_acc);
    }
  };

  constexpr std::size_t B = 16;
  constexpr std::size_t D = 3 * MitosisMockWavefunction::kNe;
  core::Tensor<double> walkers({B, D}, false);
  std::vector<double> el(B, 0.0);
  {
    core::PCG64 rng(7711ULL);
    rng.fill_normal(walkers.data(), walkers.size(), 0.0, 0.7);
    for (std::size_t b = 0; b < B; ++b) {
      el[b] = -7.4 + 0.15 * std::sin(static_cast<double>(b + 1));
    }
  }

  auto check_g_mitosis_and_psd = [](const core::Tensor<double>& G_before, const core::Tensor<double>& G_after,
                                    std::size_t K, std::size_t cols_per_det, std::size_t kp, std::size_t kd,
                                    const char* label) {
    const std::size_t dg = G_after.dim(0);
    const std::size_t group_stride = K * cols_per_det;
    REQUIRE_TRUE(dg > 0 && (dg % group_stride) == 0, label);
    const std::size_t groups = dg / group_stride;
    for (std::size_t g1 = 0; g1 < groups; ++g1) {
      for (std::size_t k1 = 0; k1 < K; ++k1) {
        const std::size_t src_k1 = (k1 == kd) ? kp : k1;
        for (std::size_t m1 = 0; m1 < cols_per_det; ++m1) {
          const std::size_t r = g1 * group_stride + k1 * cols_per_det + m1;
          const std::size_t sr = g1 * group_stride + src_k1 * cols_per_det + m1;
          for (std::size_t g2 = 0; g2 < groups; ++g2) {
            for (std::size_t k2 = 0; k2 < K; ++k2) {
              const std::size_t src_k2 = (k2 == kd) ? kp : k2;
              for (std::size_t m2 = 0; m2 < cols_per_det; ++m2) {
                const std::size_t c = g2 * group_stride + k2 * cols_per_det + m2;
                const std::size_t sc = g2 * group_stride + src_k2 * cols_per_det + m2;
                REQUIRE_NEAR(G_after(r, c), G_before(sr, sc), 1.0e-14, label);
                REQUIRE_NEAR(G_after(r, c), G_after(c, r), 1.0e-14, label);
              }
            }
          }
        }
      }
    }
    core::Tensor<double> Q({dg, dg}, false);
    std::vector<double> evals(dg, 0.0);
    REQUIRE_TRUE(core::linalg::eigh_symmetric(G_after.matrix_view(), evals.data(), Q.matrix_view()) == 0, label);
    for (double ev : evals) {
      REQUIRE_TRUE(std::isfinite(ev) && ev >= -1.0e-12, label);
    }
  };

  constexpr std::size_t kp = 0;
  constexpr std::size_t kd = 3;

  // Test across BOTH `lowrank_v_kronecker in {false, true}` AND `centered_marginal_kfac in {false, true}`:
  for (bool lv_kron : {false, true}) {
    for (bool ck_mode : {false, true}) {
      MitosisMockWavefunction wf(lv_kron);
      EkSpringConfig ekc;
      ekc.subsample_size = 8;
      ekc.ring_slots = 4;
      ekc.cov_update_every = 1;
      ekc.eig_update_every = 25;
      ekc.cov_warmup_steps = 10;
      ekc.ekfac_ema_decay = 0.95;
      ekc.centered_marginal_kfac = ck_mode;
      ekc.ekfac_mode = ck_mode ? EkfacMode::CenteredShrink : EkfacMode::TraceMatched;
      ekc.use_geodesic = false;

      EkSpringOptimizer opt(ekc, wf.param_blocks(), wf.num_params());
      for (int s = 0; s < 3; ++s) {
        const auto st = opt.step_wavefunction(wf, walkers.matrix_view(), el.data(), nullptr, 42ULL + s, 1);
        REQUIRE_TRUE(std::isfinite(st.step_norm), "pre-mitosis EkSpring step finite");
      }
      REQUIRE_TRUE(opt.state().ekfac_step == 3, "EkSpring accumulated 3 EKFAC steps");
      REQUIRE_TRUE(opt.ring_count() >= 1, "EkSpring accumulated ring slots before mitosis");

      // Snapshot pre-mitosis curvature & ekfac_diag_ema:
      const auto G_o1e_pre = opt.estimator().factor_G(wf.blk_o1e);
      const auto G_olr_pre = opt.estimator().factor_G(wf.blk_olr);
      const auto G_esig0_pre = opt.estimator().factor_G(wf.blk_env_sig, 0);
      const auto G_esig1_pre = opt.estimator().factor_G(wf.blk_env_sig, 1);
      const auto D_epi_pre = opt.estimator().factor_diag(wf.blk_env_pi);
      const auto D_dw_pre = opt.estimator().factor_diag(wf.blk_det_w);
      const auto ek_ema_pre = opt.state().ekfac_diag_ema;

      // Dead det `kd == 3` must have ~0 envelope/orbital curvature before mitosis while parent `kp == 0` is > 0
      // (and `det_log_weights` differs between active `kp` and dead `kd`):
      REQUIRE_TRUE(D_epi_pre.data()[kp * MitosisMockWavefunction::kNe] > 1.0e-8 &&
                       D_epi_pre.data()[kd * MitosisMockWavefunction::kNe] < 1.0e-20,
                   "Dead det has ~0 env_pi diag curvature before mitosis while parent is active");
      REQUIRE_TRUE(std::abs(D_dw_pre.data()[kp] - D_dw_pre.data()[kd]) > 1.0e-6,
                   "Parent and dead det have distinct det_log_weights diag curvature before mitosis");
      REQUIRE_TRUE(G_o1e_pre(kp * MitosisMockWavefunction::kNe, kp * MitosisMockWavefunction::kNe) > 1.0e-8 &&
                       G_o1e_pre(kd * MitosisMockWavefunction::kNe, kd * MitosisMockWavefunction::kNe) < 1.0e-20,
                   "Dead det has ~0 Kronecker G curvature before mitosis while parent is active");

      core::Tensor<double> A_lv_kp_pre, G_lv_kp_pre, A_lv_1_pre, G_lv_1_pre, D_lv_pre;
      if (lv_kron) {
        A_lv_kp_pre = opt.estimator().factor_A(wf.blk_lv_kron[kp]);
        G_lv_kp_pre = opt.estimator().factor_G(wf.blk_lv_kron[kp]);
        A_lv_1_pre = opt.estimator().factor_A(wf.blk_lv_kron[1]);
        G_lv_1_pre = opt.estimator().factor_G(wf.blk_lv_kron[1]);
      } else {
        D_lv_pre = opt.estimator().factor_diag(wf.blk_lv_diag);
      }

      // Apply parameter + curvature mitosis (`kp=0 -> kd=3`):
      wf.apply_param_mitosis(kp, kd);
      const auto mspec = wf.make_mitosis_spec(kp, kd);
      opt.sync_after_det_mitosis(mspec);

      // 1. Synchronous refresh & ring flush checks:
      REQUIRE_TRUE(opt.estimator().eigenbases_ready(), "EkSpring eigenbases refreshed synchronously on mitosis");
      REQUIRE_TRUE(opt.ring_count() == 0, "EkSpring ring flushed on mitosis");

      // 2. Diagonal blocks `ema_diag[kd] == ema_diag[kp]` (and `ekfac_diag_ema[kd] == ekfac_diag_ema_pre[kp]`):
      const auto& D_epi_post = opt.estimator().factor_diag(wf.blk_env_pi);
      const auto& D_dw_post = opt.estimator().factor_diag(wf.blk_det_w);
      REQUIRE_NEAR(D_dw_post.data()[kd], D_dw_pre.data()[kp], 1.0e-15, "det_log_weights ema_diag[kd] == ema_diag[kp]");
      REQUIRE_NEAR(opt.state().ekfac_diag_ema[wf.off_det_w + kd], ek_ema_pre[wf.off_det_w + kp], 1.0e-15,
                   "det_log_weights ekfac_diag_ema[kd] == ekfac_diag_ema[kp]");
      for (std::size_t a = 0; a < MitosisMockWavefunction::kNa; ++a) {
        for (std::size_t i = 0; i < MitosisMockWavefunction::kNe; ++i) {
          const std::size_t ip = a * (4 * 3) + kp * 3 + i;
          const std::size_t id = a * (4 * 3) + kd * 3 + i;
          REQUIRE_NEAR(D_epi_post.data()[id], D_epi_pre.data()[ip], 1.0e-15, "env_pi ema_diag[kd] == ema_diag[kp]");
          REQUIRE_NEAR(opt.state().ekfac_diag_ema[wf.off_env_pi + id], ek_ema_pre[wf.off_env_pi + ip], 1.0e-15,
                       "env_pi ekfac_diag_ema[kd] == ekfac_diag_ema[kp]");
        }
      }

      // 3. Joint Kronecker `ema_g` congruent clone & symmetric PSD preservation:
      check_g_mitosis_and_psd(G_o1e_pre, opt.estimator().factor_G(wf.blk_o1e), 4, 3, kp, kd, "orbital_1e G mitosis");
      check_g_mitosis_and_psd(G_olr_pre, opt.estimator().factor_G(wf.blk_olr), 4, 2, kp, kd, "orbital_lr G mitosis");
      check_g_mitosis_and_psd(G_esig0_pre, opt.estimator().factor_G(wf.blk_env_sig, 0), 4, 3, kp, kd,
                              "env_sig atom0 QmcBlockedDense G mitosis");
      check_g_mitosis_and_psd(G_esig1_pre, opt.estimator().factor_G(wf.blk_env_sig, 1), 4, 3, kp, kd,
                              "env_sig atom1 QmcBlockedDense G mitosis");

      // 4. `lowrank_v` Diagonal vs per-det Kronecker copy:
      if (!lv_kron) {
        const auto& D_lv_post = opt.estimator().factor_diag(wf.blk_lv_diag);
        for (std::size_t j = 0; j < 6; ++j) {
          REQUIRE_NEAR(D_lv_post.data()[kd * 6 + j], D_lv_pre.data()[kp * 6 + j], 1.0e-15,
                       "lowrank_v Diagonal ema_diag[kd] == ema_diag[kp]");
          REQUIRE_NEAR(opt.state().ekfac_diag_ema[wf.off_lv + kd * 6 + j], ek_ema_pre[wf.off_lv + kp * 6 + j], 1.0e-15,
                       "lowrank_v Diagonal ekfac_diag_ema[kd] == ekfac_diag_ema[kp]");
        }
      } else {
        const auto& A_kd = opt.estimator().factor_A(wf.blk_lv_kron[kd]);
        const auto& G_kd = opt.estimator().factor_G(wf.blk_lv_kron[kd]);
        for (std::size_t j = 0; j < A_kd.size(); ++j) {
          REQUIRE_NEAR(A_kd.data()[j], A_lv_kp_pre.data()[j], 1.0e-15, "lowrank_v_kron[kd] A == [kp] A");
        }
        for (std::size_t j = 0; j < G_kd.size(); ++j) {
          REQUIRE_NEAR(G_kd.data()[j], G_lv_kp_pre.data()[j], 1.0e-15, "lowrank_v_kron[kd] G == [kp] G");
        }
        // Uninvolved det 1 factor_A/G unchanged:
        for (std::size_t j = 0; j < A_lv_1_pre.size(); ++j) {
          REQUIRE_TRUE(opt.estimator().factor_A(wf.blk_lv_kron[1]).data()[j] == A_lv_1_pre.data()[j],
                       "uninvolved lowrank_v_kron[1] A untouched");
        }
      }

      // 5. Bias-aware `ekfac_diag_ema` reset on affected Kronecker blocks vs preservation on unaffected blocks:
      const double expected_bias = 1.0 - std::pow(ekc.ekfac_ema_decay, 3.0);
      const auto& kd_ref = opt.state().kfac_diag;
      const auto& ek_post = opt.state().ekfac_diag_ema;

      // Unaffected backbone `layers/embed` must be bit-identical:
      for (std::size_t j = wf.off_embed; j < wf.off_embed + 3 * 4; ++j) {
        REQUIRE_TRUE(ek_post[j] == ek_ema_pre[j], "Unaffected backbone layers/embed ekfac_diag_ema preserved");
      }
      // Affected `orbital_1e/0` BOTH bias span AND weight span reset to `(1 - beta^3) * kfac_diag`:
      for (std::size_t j = wf.off_o1e_b; j < wf.off_o1e_b + 12; ++j) {
        REQUIRE_NEAR(ek_post[j] / expected_bias, kd_ref[j], 1.0e-14,
                     "orbital_1e bias ekfac_diag_ema reset to bias-scaled refreshed kfac_diag");
      }
      for (std::size_t j = wf.off_o1e_w; j < wf.off_o1e_w + 4 * 12; ++j) {
        REQUIRE_NEAR(ek_post[j] / expected_bias, kd_ref[j], 1.0e-14,
                     "orbital_1e weight ekfac_diag_ema reset to bias-scaled refreshed kfac_diag");
      }
      // Affected `orbital_lr/0` & `envelope/0/sigma` reset:
      for (std::size_t j = wf.off_olr_w; j < wf.off_olr_w + 4 * 8; ++j) {
        REQUIRE_NEAR(ek_post[j] / expected_bias, kd_ref[j], 1.0e-14,
                     "orbital_lr ekfac_diag_ema reset to bias-scaled refreshed kfac_diag");
      }
      for (std::size_t j = wf.off_env_sig; j < wf.off_env_sig + 3 * 3 * 2 * 12; ++j) {
        REQUIRE_NEAR(ek_post[j] / expected_bias, kd_ref[j], 1.0e-14,
                     "QmcBlockedDense env_sigma ekfac_diag_ema reset to bias-scaled refreshed kfac_diag");
      }
      if (lv_kron) {
        // Child `lowrank_v/3` reset, while parent `lowrank_v/0` & uninvolved `1,2` preserved!
        for (std::size_t k = 0; k < 4; ++k) {
          for (std::size_t j = wf.off_lv + k * 6; j < wf.off_lv + (k + 1) * 6; ++j) {
            if (k == kd) {
              REQUIRE_NEAR(ek_post[j] / expected_bias, kd_ref[j], 1.0e-14,
                           "child lowrank_v_kron[kd] ekfac_diag_ema reset");
            } else {
              REQUIRE_TRUE(ek_post[j] == ek_ema_pre[j], "non-child lowrank_v_kron[k != kd] ekfac_diag_ema preserved");
            }
          }
        }
      }

      // 6. Post-mitosis EkSpring step (with eig_update_every=25 so it relies on our synchronous refresh!) is finite:
      const auto st_post = opt.step_wavefunction(wf, walkers.matrix_view(), el.data(), nullptr, 999ULL, 1);
      REQUIRE_TRUE(std::isfinite(st_post.step_norm) && st_post.step_norm > 0.0,
                   "Post-mitosis EkSpring step is finite and non-zero");
    }

    // Also verify `KSpringOptimizer` and `KfacOptimizer` curvature mitosis & synchronous inverse refresh:
    {
      MitosisMockWavefunction wf_ks(lv_kron);
      KSpringConfig ksc;
      ksc.subsample_size = 8;
      ksc.cov_update_every = 5;
      ksc.invert_every = 5;
      KSpringOptimizer ksopt(ksc, wf_ks.param_blocks(), wf_ks.num_params());
      ksopt.step_wavefunction(wf_ks, walkers.matrix_view(), el.data(), nullptr, 1);
      const auto G_pre = ksopt.estimator().factor_G(wf_ks.blk_o1e);
      const auto D_pre = ksopt.estimator().factor_diag(wf_ks.blk_det_w);
      wf_ks.apply_param_mitosis(kp, kd);
      ksopt.sync_after_det_mitosis(wf_ks.make_mitosis_spec(kp, kd));
      REQUIRE_TRUE(ksopt.estimator().inverses_ready(), "KSpring inverses refreshed synchronously on mitosis");
      REQUIRE_NEAR(ksopt.estimator().factor_diag(wf_ks.blk_det_w).data()[kd], D_pre.data()[kp], 1.0e-15,
                   "KSpring det_log_weights ema_diag[kd] == ema_diag[kp]");
      check_g_mitosis_and_psd(G_pre, ksopt.estimator().factor_G(wf_ks.blk_o1e), 4, 3, kp, kd, "KSpring orbital_1e G");
      const auto st_ks = ksopt.step_wavefunction(wf_ks, walkers.matrix_view(), el.data(), nullptr, 1);
      REQUIRE_TRUE(std::isfinite(st_ks.step_norm) && st_ks.step_norm > 0.0, "Post-mitosis KSpring step finite");
    }
    {
      MitosisMockWavefunction wf_kf(lv_kron);
      KfacConfig kfc;
      kfc.cov_update_every = 5;
      kfc.invert_every = 5;
      KfacOptimizer kfopt(kfc, wf_kf.param_blocks(), wf_kf.num_params());
      kfopt.step_wavefunction(wf_kf, walkers.matrix_view(), el.data(), nullptr, 5.0, false, true, 1);
      const auto G_pre = kfopt.estimator().factor_G(wf_kf.blk_o1e);
      const auto D_pre = kfopt.estimator().factor_diag(wf_kf.blk_det_w);
      wf_kf.apply_param_mitosis(kp, kd);
      kfopt.sync_after_det_mitosis(wf_kf.make_mitosis_spec(kp, kd));
      REQUIRE_TRUE(kfopt.estimator().inverses_ready(), "KFAC inverses refreshed synchronously on mitosis");
      REQUIRE_NEAR(kfopt.estimator().factor_diag(wf_kf.blk_det_w).data()[kd], D_pre.data()[kp], 1.0e-15,
                   "KFAC det_log_weights ema_diag[kd] == ema_diag[kp]");
      check_g_mitosis_and_psd(G_pre, kfopt.estimator().factor_G(wf_kf.blk_o1e), 4, 3, kp, kd, "KFAC orbital_1e G");
      const auto st_kf = kfopt.step_wavefunction(wf_kf, walkers.matrix_view(), el.data(), nullptr, 5.0, false, true, 1);
      REQUIRE_TRUE(std::isfinite(st_kf.step_norm) && st_kf.step_norm > 0.0, "Post-mitosis KFAC step finite");
    }
  }

  // Also verify `ekfac_step == 0` (warmed KFAC stats before first EKFAC step) seeds `0.0` (no un-bias-corrected spike):
  {
    MitosisMockWavefunction wf0(false);
    EkSpringConfig ekc0;
    ekc0.subsample_size = 8;
    ekc0.use_geodesic = false;
    EkSpringOptimizer opt0(ekc0, wf0.param_blocks(), wf0.num_params());
    core::Arena arena(1 << 20);
    opt0.estimator().begin_batch();
    for (std::size_t b = 0; b < B; ++b) {
      std::vector<double> g_tmp(wf0.num_params(), 0.0);
      wf0.eval_param_grad(core::ConstMatrixView(walkers.matrix_view().row_ptr(b), 3, 3), g_tmp.data(), nullptr, arena,
                          &opt0.estimator());
    }
    opt0.warmup_curvature(B, true);
    REQUIRE_TRUE(opt0.state().ekfac_step == 0 && opt0.estimator().eigenbases_ready(), "warmed at ekfac_step == 0");
    std::fill(opt0.state().ekfac_diag_ema.begin(), opt0.state().ekfac_diag_ema.end(), 1.23);
    wf0.apply_param_mitosis(kp, kd);
    opt0.sync_after_det_mitosis(wf0.make_mitosis_spec(kp, kd));
    for (std::size_t j = wf0.off_o1e_b; j < wf0.off_o1e_w + 4 * 12; ++j) {
      REQUIRE_NEAR(opt0.state().ekfac_diag_ema[j], 0.0, 1.0e-15, "ekfac_step == 0 seeds 0.0 on affected Kronecker");
    }
    for (std::size_t j = wf0.off_embed; j < wf0.off_embed + 3 * 4; ++j) {
      REQUIRE_NEAR(opt0.state().ekfac_diag_ema[j], 1.23, 1.0e-15, "ekfac_step == 0 preserves unaffected backbone");
    }
    const auto st0 = opt0.step_wavefunction(wf0, walkers.matrix_view(), el.data(), nullptr, 17ULL, 1);
    REQUIRE_TRUE(std::isfinite(st0.step_norm) && st0.step_norm > 0.0, "Post-mitosis step from ekfac_step==0 finite");
  }
}

}  // namespace

int main() {
  std::printf("=== Running ferminet_opt test suite ===\n");

  test_golden_spring_step_update();
  std::printf("[PASS] 1. JAX float64 golden spring_step_update (Vanilla & P-SPRING < 1e-10)\n");

  test_spring_gram_modes_and_wd();
  std::printf("[PASS] 2. All 4 Gram modes, complex SMW gauge lock, Schur pivot guard & spherical WD\n");

  test_rnc_orders_and_backtracking();
  std::printf("[PASS] 3. RNC orders K=1,2,3, row-projected tangent rotation HVP & ESS backtracking\n");

  test_adam_and_lamb();
  std::printf("[PASS] 4. Adam & LAMB exact Optax parity\n");

  test_native_kfac_all_5_blocks();
  std::printf("[PASS] 5. Native C++ KFAC across all 5 curvature block types & OpenMP determinism\n");

  test_kspring_woodbury_exactness();
  std::printf("[PASS] 6. K-SPRING exact r x r Woodbury & disjoint_grad (< 1e-12 vs dense P x P)\n");

  test_ekspring_traps_and_sign_invariance();
  test_ekspring_p1_centered_ring();
  test_res_optimizer();
  std::printf("[PASS] 7. EK-SPRING & RES (K=2, r=128, H=1..16, CK-EKFAC, exact dense Ring RNC)\n");

  test_config_checkpoint_and_stats();
  test_npy_and_npz_hardening();
  test_ekspring_det_weights_controls();
  std::printf(
      "[PASS] 8. FermiNetConfig (all 20 presets + JSON/CLI), init_electrons, .npz ckpt, stats & det_weights "
      "controls\n");

  test_analytical_fubini_study_and_christoffel_geodesic();
  std::printf("[PASS] 9. Analytical Fubini-Study metric & Christoffel geodesic verification (kappa=0,1.5)\n");

  test_cpu_vjp_oos_guard_drift_and_res_ckpt();
  std::printf("[PASS] 10. CPU Full-Batch VJP, Disjoint OOS Guard, Non-Finite OOS, Ring m_diag Drift & RES Ckpt\n");

  test_audit_remediation_regressions();
  std::printf("[PASS] 11. Audit Remediation 1B Regressions (P0.3, P0.5c, P1.1a/b/c/e/f, Stage 3.2a/b)\n");

  test_det_mitosis_curvature_sync();
  std::printf(
      "[PASS] 12. Determinant Mitosis Curvature Sync (EkSpring/CK-EKFAC/KSpring/KFAC, PSD G, bias-aware EKFAC)\n");

  bench_optimizers();
  std::printf("=== ALL ferminet_opt TESTS PASSED (100%%) ===\n");
  return 0;
}
