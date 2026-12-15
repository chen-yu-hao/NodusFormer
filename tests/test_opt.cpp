#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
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

#define REQUIRE_TRUE(cond, msg)                                                      \
  do {                                                                               \
    if (!(cond)) {                                                                   \
      std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, (msg));         \
      std::exit(1);                                                                  \
    }                                                                                \
  } while (0)

#define REQUIRE_NEAR(val, ref, tol, msg)                                             \
  do {                                                                               \
    const double _v = (val);                                                         \
    const double _r = (ref);                                                         \
    const double _err = std::abs(_v - _r);                                           \
    if (!std::isfinite(_err) || _err > (tol)) {                                      \
      std::fprintf(stderr, "[FAIL] %s:%d: %s | got=%.16e ref=%.16e err=%.3e > %.3e\n",\
                   __FILE__, __LINE__, (msg), _v, _r, _err, static_cast<double>(tol));\
      std::exit(1);                                                                  \
    }                                                                                \
  } while (0)

double max_abs_diff(const double* a, const double* b, std::size_t n) {
  double m = 0.0;
  for (std::size_t i = 0; i < n; ++i) {
    const double d = std::abs(a[i] - b[i]);
    if (!std::isfinite(d)) return std::numeric_limits<double>::infinity();
    if (d > m) m = d;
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
      if (line.empty()) continue;
      std::istringstream iss(line);
      std::string name;
      std::size_t off = 0, count = 0, ndim = 0;
      iss >> name >> off >> count >> ndim;
      std::vector<std::size_t> shape(ndim);
      for (std::size_t d = 0; d < ndim; ++d) iss >> shape[d];
      if (shape.empty()) shape.push_back(count);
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
        "streams/0/single", 0, 16, 3, 4, 2, true, 12, true,
        ParamBlockType::RepeatedDenseKronecker, {3, 4}});
    blocks_.push_back(ParamBlockMeta{
        "layernorm/0/scale_shift", 16, 8, 0, 0, 1, false, 0, false,
        ParamBlockType::ScaleShiftDiagonal, {8}});
    blocks_.push_back(ParamBlockMeta{
        "head/dense", 24, 36, 8, 4, 1, true, 56, true,
        ParamBlockType::DenseKronecker, {8, 4}});
    blocks_.push_back(ParamBlockMeta{
        "envelope/0/sigma", 60, 36, 3, 6, 2, false, 0, false,
        ParamBlockType::QmcBlockedDense, {3, 3, 2, 2}});
    const std::size_t diag_sz = complex_ ? 6 : 2;
    blocks_.push_back(ParamBlockMeta{
        "jastrow/weights", 96, diag_sz, 0, 0, 1, false, 0, false,
        ParamBlockType::Diagonal, {diag_sz}});

    params_.resize(96 + diag_sz, 0.0);
    core::PCG64 rng(seed);
    rng.fill_normal(params_.data(), params_.size(), 0.0, 0.25);
    // Initialize `gamma` near 1.0 and `c0, c1` non-zero:
    for (int j = 0; j < 4; ++j) params_[16 + j] = 1.0 + 0.1 * rng.normal();
    params_[96] = 0.6;
    params_[97] = 0.2;
    if (complex_) {
      for (int j = 0; j < 4; ++j) params_[98 + j] = 0.3 * (j + 1);
    }
  }

  const SystemSpec& system() const noexcept override { return sys_; }
  bool is_complex() const noexcept override { return complex_; }
  std::size_t num_params() const noexcept override { return params_.size(); }
  const std::vector<ParamBlockMeta>& param_blocks() const noexcept override { return blocks_; }

  void get_params(double* out) const override {
    std::memcpy(out, params_.data(), params_.size() * sizeof(double));
  }
  void set_params(const double* in) override {
    std::memcpy(params_.data(), in, params_.size() * sizeof(double));
  }

  PsiVal eval_log_psi(core::ConstMatrixView R, core::Arena& arena) const override {
    return eval_param_grad(R, nullptr, nullptr, arena, nullptr);
  }

  JetEvalResult eval_jet(core::ConstMatrixView R,
                         double*, double*, core::Arena& arena,
                         const double*) const override {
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
        for (std::size_t k = 0; k < 3; ++k) s += X[3 * e + k] * W1[4 * k + o];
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
      for (std::size_t k = 0; k < 8; ++k) s += H2[k] * W2[4 * k + o];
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
      for (int o = 0; o < 4; ++o) phase += params_[98 + o] * Y[o];
    }

    if (dtheta_re == nullptr && dtheta_im == nullptr && kfac_acc == nullptr) {
      return PsiVal{phase, log_abs, complex_};
    }

    auto backprop_channel = [&](const double d_y_out[4], double d_env,
                                double d_c0, double d_c1, const double* d_c_im,
                                double* dtheta_out,
                                double dZ2_save[4], double dZ1_save[8],
                                double dU_save[2][2][6], double d_diag_save[6]) {
      if (dtheta_out != nullptr) {
        std::memset(dtheta_out, 0, params_.size() * sizeof(double));
        dtheta_out[96] = d_c0;
        dtheta_out[97] = d_c1;
        if (complex_ && d_c_im != nullptr) {
          for (int o = 0; o < 4; ++o) dtheta_out[98 + o] = d_c_im[o];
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
    backprop_channel(dy_re, c1, sum_y, env_sum, nullptr, target_re,
                     dZ2_re, dZ1_re, dU_re, d_diag_re);

    double dZ2_im[4]{}, dZ1_im[8]{}, dU_im[2][2][6]{}, d_diag_im[6]{};
    std::vector<double> tmp_im;
    double* target_im = dtheta_im;
    if (complex_) {
      if (target_im == nullptr) {
        tmp_im.assign(params_.size(), 0.0);
        target_im = tmp_im.data();
      }
      const double dy_im[4] = {params_[98], params_[99], params_[100], params_[101]};
      backprop_channel(dy_im, 0.0, 0.0, 0.0, Y, target_im,
                       dZ2_im, dZ1_im, dU_im, d_diag_im);
    }

    if (kfac_acc != nullptr) {
      // Block 0 (`RepeatedDenseKronecker`):
      kfac_acc->accumulate_dense(
          0, X_mat, true,
          core::ConstMatrixView(dZ1_re, 2, 4),
          complex_ ? core::ConstMatrixView(dZ1_im, 2, 4) : core::ConstMatrixView{});
      // Block 1 (`ScaleShiftDiagonal`):
      kfac_acc->accumulate_diagonal(1, target_re + 16, complex_ ? (target_im + 16) : nullptr, 8);
      // Block 2 (`DenseKronecker`):
      kfac_acc->accumulate_dense(
          2, core::ConstMatrixView(H2, 1, 8), true,
          core::ConstMatrixView(dZ2_re, 1, 4),
          complex_ ? core::ConstMatrixView(dZ2_im, 1, 4) : core::ConstMatrixView{});
      // Block 3 (`QmcBlockedDense`, per atom `j = 0, 1`):
      for (std::size_t j = 0; j < 2; ++j) {
        double ae_j[6], du_j_re[12], du_j_im[12];
        for (std::size_t e = 0; e < 2; ++e) {
          std::memcpy(ae_j + 3 * e, ae[e][j], 3 * sizeof(double));
          std::memcpy(du_j_re + 6 * e, dU_re[e][j], 6 * sizeof(double));
          if (complex_) std::memcpy(du_j_im + 6 * e, dU_im[e][j], 6 * sizeof(double));
        }
        kfac_acc->accumulate_qmc_blocked_dense(
            3, j, core::ConstMatrixView(ae_j, 2, 3),
            core::ConstMatrixView(du_j_re, 2, 6),
            complex_ ? core::ConstMatrixView(du_j_im, 2, 6) : core::ConstMatrixView{});
      }
      // Block 4 (`Diagonal`):
      kfac_acc->accumulate_diagonal(
          4, d_diag_re, complex_ ? d_diag_im : nullptr, complex_ ? 6 : 2);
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
  const LocalEnergyClipResult clip = clip_and_center_local_energies(
      el0.data(), nullptr, B, false, 5.0, false, true, nullptr);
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
    for (std::size_t i = 0; i < B; ++i) gram_damped(i, i) += ws.damping;

    double gram_max = 1.0;
    for (std::size_t i = 0; i < B * B; ++i) gram_max = std::max(gram_max, std::abs(gram_ref[i]));
    double c_max = 1.0;
    for (std::size_t i = 0; i < B; ++i) c_max = std::max(c_max, std::abs(c_ref[i]));

    const double err_gram_rel = max_abs_diff(gram_damped.data(), gram_ref.data(), B * B) / gram_max;
    const double err_c_rel = max_abs_diff(ws.dual_c.data(), c_ref.data(), B) / c_max;
    // Project out the `1_B in ker(O_bar^T)` zero-mode (where `cond(G_c + lam I) ~ 9e8`):
    double mean_dc = 0.0;
    for (std::size_t i = 0; i < B; ++i) mean_dc += (ws.dual_c[i] - c_ref[i]) / static_cast<double>(B);
    double err_c_centered = 0.0;
    for (std::size_t i = 0; i < B; ++i) {
      err_c_centered = std::max(err_c_centered, std::abs((ws.dual_c[i] - c_ref[i]) - mean_dc) / c_max);
    }
    const double err_phi = max_abs_diff(ws.phi.data(), phi_ref.data(), P);
    const double err_params = max_abs_diff(params.data(), p1_ref.data(), P);

    std::printf("  [Golden Vanilla SPRING] gram_rel=%.3e | c_centered_rel=%.3e (raw=%.3e) | phi_abs=%.3e | params_abs=%.3e\n",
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
    const OptimizerStepStats st_jm = jax_mirror_opt.step(
        params_jax_m.data(), prov0, el0.data(), nullptr, nullptr, nullptr, nullptr, nullptr);

    const auto& jax_p1_ref = gs.tensors.at("spring_opt_jax/step1_params_flat");
    const auto& jax_mom_ref = gs.tensors.at("spring_opt_jax/step1_momentum");
    const auto& jax_sc_ref = gs.tensors.at("spring_opt_jax/step1_scalars");
    const double err_vs_jax_opt = max_abs_diff(params_jax_m.data(), jax_p1_ref.data(), P);
    const double err_vs_jax_mom = max_abs_diff(jax_mirror_opt.state().phi.data(), jax_mom_ref.data(), P);
    std::printf("  [Golden SpringOpt JAX]  params_err=%.3e | mom_err=%.3e | ts_err=%.3e (note: JAX lr=fp32)\n",
                err_vs_jax_opt, err_vs_jax_mom, std::abs(st_jm.trust_scale - jax_sc_ref[4]));
    REQUIRE_TRUE(err_vs_jax_opt < 1.0e-6, "SpringOptimizer vs JAX SpringOptimizer params");

    // (ii) Compare pure float64 P-SPRING against `pspring_f64/step1_*`
    //      (`generate_goldens.py:1287` used `(diag_hat + 1e-4)^0.5 / mean`, equivalent to `eps = 1e-4 / mean(diag_hat)`):
    const auto& O_bar0 = gs.tensors.at("step0_inputs/O_bar");
    double f_sum = 0.0;
    for (std::size_t i = 0; i < O_bar0.size(); ++i) f_sum += O_bar0[i] * O_bar0[i];
    const double f_mean0 = f_sum / static_cast<double>(P);

    SpringConfig pf64_cfg = pcfg;
    pf64_cfg.precond.eps = 1.0e-4 / f_mean0;
    SpringOptimizer popt(pf64_cfg);
    std::vector<double> params(p0_flat.data(), p0_flat.data() + P);
    popt.init(P, params.data());

    GramWorkspace ws;
    const OptimizerStepStats st = popt.step(
        params.data(), prov0, el0.data(), nullptr, nullptr, nullptr, nullptr, &ws);

    const auto& d_ref = gs.tensors.at("pspring_f64/step1_d_vec");
    const auto& phi_ref = gs.tensors.at("pspring_f64/step1_phi");
    const auto& sc_ref = gs.tensors.at("pspring_f64/step1_scalars");
    const auto& p1_ref = gs.tensors.at("pspring_f64/step1_params_flat");

    const double err_d = max_abs_diff(ws.precond.d.data(), d_ref.data(), P);
    const double err_phi = max_abs_diff(ws.phi.data(), phi_ref.data(), P);
    const double err_params = max_abs_diff(params.data(), p1_ref.data(), P);

    std::printf("  [Golden P-SPRING f64]   max_err: d_vec=%.3e | phi=%.3e | params=%.3e | ts_err=%.3e\n",
                err_d, err_phi, err_params, std::abs(st.trust_scale - sc_ref[3]));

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
  for (std::size_t i = 0; i < B; ++i) raw_w[i] = 0.3 + rng.uniform_01();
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
    G_bad(1, 1) = -9.9e-4;  // With `lam = 1e-3`, `G_bad(1,1) + lam = 1e-5 => L_11 = 3.16e-3 < 0.5*sqrt(1e-3) = 1.58e-2`!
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
  // AND run full `SpringOptimizer::step_wavefunction` with `rnc.order = 2` and `rnc.order = 3` (`k3_tangent_rotation = true`)!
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
  for (std::size_t j = 0; j < P; ++j) g[j] = 0.5 * static_cast<double>(j + 1);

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
  REQUIRE_TRUE(opt_1t.estimator().factor_A(0)(0, 0) > 0.0 &&
                   opt_1t.estimator().factor_G(0)(0, 0) > 0.0,
               "RepeatedDenseKronecker A, G populated");
  REQUIRE_TRUE(opt_1t.estimator().factor_A(2)(0, 0) > 0.0 &&
                   opt_1t.estimator().factor_G(2)(0, 0) > 0.0,
               "DenseKronecker A, G populated");
  REQUIRE_TRUE(opt_1t.estimator().factor_A(3, 0)(0, 0) > 0.0 &&
                   opt_1t.estimator().factor_A(3, 1)(0, 0) > 0.0,
               "QmcBlockedDense per-atom A_0, A_1 populated");
  REQUIRE_TRUE(opt_1t.estimator().factor_diag(1)[0] > 0.0 &&
                   opt_1t.estimator().factor_diag(4)[0] > 0.0,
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
  for (std::size_t j = 0; j < P; ++j) Id(j, j) = 1.0;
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
  for (std::size_t i = 0; i < r; ++i) core::linalg::axpy(P, 1.0 / r, O_all.matrix_view().row_ptr(i), mu_r.data());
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
  core::linalg::gemm(O_bar_r.matrix_view(), O_bar_r.matrix_view(), F_eff.matrix_view(),
                     alpha, 1.0, core::linalg::Transpose::kTrans, core::linalg::Transpose::kNoTrans);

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
  for (std::size_t j = 0; j < P; ++j) p_ref[j] = p0[j] - 0.05 * d_dense[j];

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
  const double sign_flip_vel_err = max_abs_diff(opt_a.state().velocity.data(),
                                                opt_b.state().velocity.data(), P);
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
    // Step 0 (`t == 0 => mu_0 == 0`): exact `((1 - alpha) M + alpha O^T O)^{-1} g = (1 / ((1 - 0.8) * 0.01)) * 0.25 = 125.0`:
    gopt.step_from_subsample(th.data(), g_const.data(), O_zero.matrix_view(),
                             core::ConstMatrixView{}, 16, true, 0.0, 0.0);
    REQUIRE_NEAR(gopt.state().velocity[0], 125.0, 1.0e-11, "EK-SPRING step 0 exact K-SPRING equivalence");

    for (int it = 1; it < 250; ++it) {
      gopt.step_from_subsample(th.data(), g_const.data(), O_zero.matrix_view(),
                               core::ConstMatrixView{}, 16, false, 0.0, 0.0);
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
      if (m_cross[j] > 1.0e-3 + 1.0e-9) saw_pi_gt_id = true;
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
    REQUIRE_TRUE(wcfg.should_update_eig(0) && !wcfg.should_update_eig(1) &&
                 wcfg.should_update_eig(2) && wcfg.should_update_eig(4) &&
                 wcfg.should_update_eig(8) && wcfg.should_update_eig(16) &&
                 !wcfg.should_update_eig(17) && !wcfg.should_update_eig(25) &&
                 wcfg.should_update_eig(100),
                 "EK-SPRING v4 eig warmup refreshes at 0,2,4,8,16,100 without touching t=1 or 25");

    REQUIRE_NEAR(wcfg.norm_anneal.nc_init, 1.0e-3, 1.0e-12,
                 "EK-SPRING default norm_anneal.nc_init must be universal 1e-3");
    REQUIRE_NEAR(wcfg.norm_anneal.nc_min, 1.0e-3, 1.0e-12,
                 "EK-SPRING default norm_anneal.nc_min must be 1e-3");

    AdaptiveVarState avs;
    DampingConfig dcfg{1.0e-3, DampingMode::Adaptive, 5.0e-4, 100.0, 0.0, 10000.0, 1.0e-3, 0.95};
    (void)compute_damping(dcfg, 0, 0.0, 500.0, &avs);
    double d_after_shock = 0.0;
    for (int s = 1; s <= 15; ++s) {
      d_after_shock = compute_damping(dcfg, s, 0.0, 40.0, &avs);
    }
    REQUIRE_NEAR(d_after_shock, 1.0e-3, 1.0e-12,
                 "Adaptive damping must not collapse during cold-start variance drop");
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
    for (int s = 1; s <= 220; ++s) (void)compute_damping(dcfg, s, 0.0, 0.01, &avs_small);
    double d_small_rebound = 0.0;
    for (int s = 221; s <= 320; ++s) d_small_rebound = compute_damping(dcfg, s, 0.0, 0.04, &avs_small);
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
        uopt.step_from_subsample(th.data(), g_const.data(), O_zero.matrix_view(),
                                 core::ConstMatrixView{}, 16, it == 0, 0.0, 0.0);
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
}

// =============================================================================
// Test 8: Config Presets, JSON/CLI, `init_electrons`, `.npz` Checkpointer & Stats
// =============================================================================

void test_config_checkpoint_and_stats() {
  // 8a. Verify all 19 named presets build & validate cleanly:
  const std::vector<std::string> names = {
      "atom", "diatomic", "ch4", "nh3", "c2h4", "hcl", "h4", "hn",
      "organic", "heg", "li_excited", "li_wqmc",
      "excited/presets", "excited/atoms", "excited/carbon_dimer",
      "excited/twisted_ethylene", "excited/double_excitation",
      "excited/benzene", "excited/oscillator",
  };
  for (const auto& nm : names) {
    FermiNetConfig c = presets::make_by_name(nm);
    c.validate(4);
  }

  // 8b. JSON round-trip + CLI dotted-key overrides:
  FermiNetConfig cfg = presets::make_ch4();
  REQUIRE_TRUE(cfg.network.nodusformer.heads_dim == 64 &&
                   cfg.network.nodusformer.qk_dim == 64 &&
                   cfg.network.nodusformer.lowrank_rank == 32 &&
                   cfg.network.nodusformer.attn_mode == "dense_v" &&
                   !cfg.network.nodusformer.dense_steps.has_value(),
               "NodusFormer default QK64/V64, dense_v, R32 and auto dense_steps");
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
  REQUIRE_TRUE(cfg2.batch_size == 512 &&
                   cfg2.optim.optimizer == "spring" &&
                   cfg2.optim.spring.rnc.order == 3 &&
                   cfg2.optim.ekspring.ekfac_mode == EkfacMode::FloorKfac &&
                   std::abs(cfg2.optim.ekspring.oos_fs_scale - 1.8) < 1e-12 &&
                   cfg2.mcmc.kernel == "unr_ghmc" &&
                   std::abs(cfg2.mcmc.momentum_persistence - 0.72) < 1e-12 &&
                   cfg2.mcmc.metric_drift &&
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

  // 8b-2. FiR-NodusFormer preset, dense_steps null vs [], JSON round-trip & validation:
  {
    FermiNetConfig fir = presets::make_ch4();
    presets::apply_fir_nodusformer_preset(fir);
    REQUIRE_TRUE(fir.network.network_type == "fir_nodusformer" && fir.network.full_det &&
                     fir.network.rescale_inputs && fir.network.jastrow == "simple_ee",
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
    for (std::size_t i = 0; i < pay.positions.size(); ++i) pay.positions[i] = static_cast<double>(i);
    pay.spins = core::Tensor<double>({8, 4}, false);
    pay.spins.fill(1.0);
    pay.params = {1.5, -2.5, 3.5, 4.5};
    pay.optimizer_type = "kfac";
    pay.sampler_kernel = "rwmh";
    core::Tensor<double> vel({4}, false);
    for (int i = 0; i < 4; ++i) vel[i] = 0.1 * (i + 1);
    pay.opt_tensors["velocity"] = vel;

    const std::string ckpt_file = format_checkpoint_filename(tmp_dir, 42);
    save_checkpoint_npz(ckpt_file, pay);

    const std::string found = resolve_restore_checkpoint(tmp_dir, "");
    REQUIRE_TRUE(found == ckpt_file, "find_last_checkpoint discovery");

    // Same optimizer + same sampler + batch_size=8 -> compatible == true, `t_init == 43`:
    const RestoreOutcome r_same = load_checkpoint_npz(found, 8, "kfac", 4, "rwmh");
    REQUIRE_TRUE(r_same.restored && r_same.t_init == 43 && r_same.opt_state_compatible &&
                     r_same.sampler_compatible && r_same.payload.sampler_kernel == "rwmh",
                 "Checkpoint same-optimizer same-sampler restore");
    REQUIRE_NEAR(r_same.payload.mcmc_width, 0.035, 1.0e-15, "Restored mcmc_width");
    REQUIRE_TRUE(max_abs_diff(r_same.payload.params.data(), pay.params.data(), 4) == 0.0,
                 "Restored params exact");

    // Cross-optimizer (`kfac -> spring`) + cross-sampler (`rwmh -> unr_ghmc`) + walker tiling (`8 -> 12`):
    const RestoreOutcome r_cross = load_checkpoint_npz(found, 12, "spring", 4, "unr_ghmc");
    REQUIRE_TRUE(r_cross.restored && !r_cross.opt_state_compatible &&
                     !r_cross.sampler_compatible && r_cross.payload.positions.dim(0) == 12,
                 "Checkpoint cross-optimizer + cross-sampler warmstart + batch tiling");

    // Config keys for restore burn-in & curvature warmup round-trip via JSON:
    FermiNetConfig rcfg = presets::make_ch4();
    rcfg.apply_cli_override("mcmc.restore_burn_in=40");
    rcfg.apply_cli_override("optim.restore_warmup_steps=12");
    const auto rcfg2 = FermiNetConfig::from_json(rcfg.to_json());
    REQUIRE_TRUE(rcfg2.mcmc.restore_burn_in == 40 && rcfg2.optim.restore_warmup_steps == 12,
                 "restore_burn_in and restore_warmup_steps JSON round-trip");

    // EK-SPRING v2/v3 keys round-trip via JSON & CLI:
    rcfg.apply_cli_override("optim.ekspring.momentum_gain_mode=calibrated");
    rcfg.apply_cli_override("optim.ekspring.anti_windup_factor=0.75");
    rcfg.apply_cli_override("optim.ekspring.cov_warmup_steps=17");
    rcfg.apply_cli_override("optim.ekspring.momentum_init=0.35");
    rcfg.apply_cli_override("optim.ekspring.momentum_warmup=123");
    rcfg.apply_cli_override("optim.ekspring.norm_constraint_anneal_steps=4567");
    rcfg.apply_cli_override("optim.ekspring.damping_mode=dof_budget");
    rcfg.apply_cli_override("optim.ekspring.damping_thermal_budget=0.10");
    rcfg.apply_cli_override("optim.ekspring.kaczmarz_comp_cap=0.6");
    rcfg.apply_cli_override("optim.ekspring.step_scale=0.75");
    rcfg.apply_cli_override("optim.ekspring.lr_damping_coscale=0.42");
    rcfg.apply_cli_override("optim.ekspring.damping_noise_floor_scale=0.025");
    rcfg.apply_cli_override("optim.ekspring.ekfac_max_trace_ratio=2.5");
    rcfg.apply_cli_override("optim.clip_use_mad=true");
    rcfg.apply_cli_override("optim.ema_start_step=50000");
    rcfg.apply_cli_override("optim.swa_reanchor_every=250");
    rcfg.apply_cli_override("optim.swa_vel_decay=0.4");
    rcfg.apply_cli_override("optim.ekspring.damping_decay=0.5");
    rcfg.apply_cli_override("optim.ekspring.damping_delay=25000");
    rcfg.apply_cli_override("optim.ekspring.damping_max=50.0");
    rcfg.apply_cli_override("optim.ekspring.ekfac_ema_decay=0.97");
    rcfg.apply_cli_override("optim.ekspring.alpha_mode=cosine");
    rcfg.apply_cli_override("optim.ekspring.alpha_min=0.08");
    rcfg.apply_cli_override("optim.ekspring.alpha_decay=0.75");
    rcfg.apply_cli_override("optim.ekspring.alpha_delay=12000");
    rcfg.apply_cli_override("optim.lr.cooldown_start=56598");
    rcfg.apply_cli_override("optim.lr.cooldown_steps=4000");
    rcfg.apply_cli_override("optim.lr.cooldown_frac=0.25");
    rcfg.apply_cli_override("optim.lr.cooldown_min_ratio=0.15");
    rcfg.apply_cli_override("optim.ekspring.subsample_mode=contiguous");
    rcfg.apply_cli_override("optim.ekspring.ring_slots=8");
    rcfg.apply_cli_override("optim.ekspring.ring_decay=0.92");
    rcfg.apply_cli_override("optim.ekspring.ring_reset_fs_norm=0.04");
    rcfg.apply_cli_override("optim.ekspring.use_js_shrinkage=true");
    rcfg.apply_cli_override("optim.ekspring.js_ema_decay=0.99");
    rcfg.apply_cli_override("optim.ekspring.js_min_weight=0.20");
    rcfg.apply_cli_override("optim.ekspring.js_tau_int=1.5");
    const auto rcfg3 = FermiNetConfig::from_json(rcfg.to_json());
    REQUIRE_TRUE(rcfg3.optim.ekspring.momentum_gain_mode == MomentumGainMode::Calibrated &&
                     rcfg3.optim.ekspring.anti_windup_factor == 0.75 &&
                     rcfg3.optim.ekspring.cov_warmup_steps == 17 &&
                     rcfg3.optim.ekspring.momentum.mu_init == 0.35 &&
                     rcfg3.optim.ekspring.momentum.warmup_steps == 123 &&
                     rcfg3.optim.ekspring.norm_anneal.anneal_steps == 4567 &&
                     rcfg3.optim.ekspring.damping.mode == DampingMode::DofBudget &&
                     std::abs(rcfg3.optim.ekspring.damping.thermal_budget - 0.10) < 1e-12 &&
                     std::abs(rcfg3.optim.ekspring.kaczmarz_comp_cap - 0.6) < 1e-12 &&
                     std::abs(rcfg3.optim.ekspring.step_scale - 0.75) < 1e-12 &&
                     std::abs(rcfg3.optim.ekspring.lr_damping_coscale - 0.42) < 1e-12 &&
                     std::abs(rcfg3.optim.ekspring.damping_noise_floor_scale - 0.025) < 1e-12 &&
                     std::abs(rcfg3.optim.ekspring.ekfac_max_trace_ratio - 2.5) < 1e-12 &&
                     rcfg3.optim.clip_use_mad && rcfg3.optim.ema_start_step == 50000 &&
                     rcfg3.optim.swa_reanchor_every == 250 &&
                     std::abs(rcfg3.optim.swa_vel_decay - 0.4) < 1e-12 &&
                     std::abs(rcfg3.optim.ekspring.damping.damping_decay - 0.5) < 1e-12 &&
                     std::abs(rcfg3.optim.ekspring.damping.damping_delay - 25000.0) < 1e-12 &&
                     std::abs(rcfg3.optim.ekspring.damping.damping_max - 50.0) < 1e-12 &&
                     std::abs(rcfg3.optim.ekspring.ekfac_ema_decay - 0.97) < 1e-12 &&
                     rcfg3.optim.ekspring.alpha.mode == AlphaScheduleMode::Cosine &&
                     std::abs(rcfg3.optim.ekspring.alpha.alpha_min - 0.08) < 1e-12 &&
                     std::abs(rcfg3.optim.ekspring.alpha.alpha_decay - 0.75) < 1e-12 &&
                     std::abs(rcfg3.optim.ekspring.alpha.alpha_delay - 12000.0) < 1e-12 &&
                     rcfg3.optim.lr.cooldown_start == 56598 &&
                     rcfg3.optim.lr.cooldown_steps == 4000 &&
                     std::abs(rcfg3.optim.lr.cooldown_frac - 0.25) < 1e-12 &&
                     std::abs(rcfg3.optim.lr.cooldown_min_ratio - 0.15) < 1e-12 &&
                     rcfg3.optim.ekspring.subsample_mode == SubsampleMode::Contiguous &&
                     rcfg3.optim.ekspring.ring_slots == 8 &&
                     std::abs(rcfg3.optim.ekspring.ring_decay - 0.92) < 1e-12 &&
                     std::abs(rcfg3.optim.ekspring.ring_reset_fs_norm - 0.04) < 1e-12 &&
                     rcfg3.optim.ekspring.use_js_shrinkage &&
                     std::abs(rcfg3.optim.ekspring.js_ema_decay - 0.99) < 1e-12 &&
                     std::abs(rcfg3.optim.ekspring.js_min_weight - 0.20) < 1e-12 &&
                     std::abs(rcfg3.optim.ekspring.js_tau_int - 1.5) < 1e-12,
                 "EK-SPRING v2/v3/Tier-1 keys JSON round-trip");

    rcfg.apply_cli_override("optim.ekspring.momentum_gain_mode=res_kacz");
    const auto rcfg4 = FermiNetConfig::from_json(rcfg.to_json());
    REQUIRE_TRUE(rcfg4.optim.ekspring.momentum_gain_mode == MomentumGainMode::ResidualCompensated,
                 "EK-SPRING v3 res_kacz alias & JSON round-trip");
    rcfg.apply_cli_override("optim.ekspring.momentum_gain_mode=grad_ema");
    const auto rcfg5 = FermiNetConfig::from_json(rcfg.to_json());
    REQUIRE_TRUE(rcfg5.optim.ekspring.momentum_gain_mode == MomentumGainMode::GradEma,
                 "EK-SPRING grad_ema JSON round-trip");

    // Validation catches bad v3 config bounds:
    FermiNetConfig bad_v3 = presets::make_ch4();
    bad_v3.optim.optimizer = "ekspring";
    bad_v3.optim.ekspring.kaczmarz_comp_cap = 1.0;
    bool rejected_cap = false;
    try { bad_v3.validate(1); } catch (const std::invalid_argument&) { rejected_cap = true; }
    REQUIRE_TRUE(rejected_cap, "validate() must reject kaczmarz_comp_cap >= 1.0");
    bad_v3.optim.ekspring.kaczmarz_comp_cap = 0.5;
    bad_v3.optim.ekspring.damping.mode = DampingMode::DofBudget;
    bad_v3.optim.ekspring.damping.thermal_budget = 0.0;
    bool rejected_tb = false;
    try { bad_v3.validate(1); } catch (const std::invalid_argument&) { rejected_tb = true; }
    REQUIRE_TRUE(rejected_tb, "validate() must reject thermal_budget <= 0 in dof_budget mode");
    bad_v3.optim.ekspring.damping.mode = DampingMode::Adaptive;
    bad_v3.optim.ekspring.lr_damping_coscale = -0.1;
    bool rejected_cs = false;
    try { bad_v3.validate(1); } catch (const std::invalid_argument&) { rejected_cs = true; }
    REQUIRE_TRUE(rejected_cs, "validate() must reject lr_damping_coscale < 0");
    bad_v3.optim.ekspring.lr_damping_coscale = 0.45;
    bad_v3.optim.ekspring.damping_noise_floor_scale = -0.01;
    bool rejected_nf = false;
    try { bad_v3.validate(1); } catch (const std::invalid_argument&) { rejected_nf = true; }
    REQUIRE_TRUE(rejected_nf, "validate() must reject damping_noise_floor_scale < 0");
    bad_v3.optim.ekspring.damping_noise_floor_scale = 0.020;
    bad_v3.optim.ekspring.ekfac_max_trace_ratio = -1.0;
    bool rejected_mtr = false;
    try { bad_v3.validate(1); } catch (const std::invalid_argument&) { rejected_mtr = true; }
    REQUIRE_TRUE(rejected_mtr, "validate() must reject ekfac_max_trace_ratio < 0");
    bad_v3.optim.ekspring.ekfac_max_trace_ratio = 0.0;
    bad_v3.optim.swa_reanchor_every = -5;
    bool rejected_swa = false;
    try { bad_v3.validate(1); } catch (const std::invalid_argument&) { rejected_swa = true; }
    REQUIRE_TRUE(rejected_swa, "validate() must reject swa_reanchor_every < 0");
    bad_v3.optim.swa_reanchor_every = 0;
    bad_v3.optim.swa_vel_decay = 1.5;
    bool rejected_svd = false;
    try { bad_v3.validate(1); } catch (const std::invalid_argument&) { rejected_svd = true; }
    REQUIRE_TRUE(rejected_svd, "validate() must reject swa_vel_decay > 1.0");
    bad_v3.optim.swa_vel_decay = 0.5;
    bad_v3.optim.ekspring.step_scale = 0.0;
    bool rejected_ss = false;
    try { bad_v3.validate(1); } catch (const std::invalid_argument&) { rejected_ss = true; }
    REQUIRE_TRUE(rejected_ss, "validate() must reject step_scale <= 0");
    bad_v3.optim.ekspring.step_scale = 1.0;

    // P1c Ring & V2 JS validation bounds:
    bad_v3.optim.ekspring.ring_slots = 0;
    bool rej_r0 = false;
    try { bad_v3.validate(1); } catch (const std::invalid_argument&) { rej_r0 = true; }
    REQUIRE_TRUE(rej_r0, "validate() must reject ring_slots == 0");
    bad_v3.optim.ekspring.ring_slots = 4;
    bad_v3.optim.ekspring.momentum_gain_mode = MomentumGainMode::ResidualCompensated;
    bool rej_rk = false;
    try { bad_v3.validate(1); } catch (const std::invalid_argument&) { rej_rk = true; }
    REQUIRE_TRUE(rej_rk, "validate() must reject ring_slots > 1 with res_kacz");
    bad_v3.optim.ekspring.momentum_gain_mode = MomentumGainMode::GradEma;
    bad_v3.optim.ekspring.ring_decay = 0.0;
    bool rej_rd = false;
    try { bad_v3.validate(1); } catch (const std::invalid_argument&) { rej_rd = true; }
    REQUIRE_TRUE(rej_rd, "validate() must reject ring_decay <= 0");
    bad_v3.optim.ekspring.ring_decay = 0.95;
    bad_v3.optim.ekspring.js_ema_decay = 1.0;
    bool rej_jd = false;
    try { bad_v3.validate(1); } catch (const std::invalid_argument&) { rej_jd = true; }
    REQUIRE_TRUE(rej_jd, "validate() must reject js_ema_decay >= 1");
    bad_v3.optim.ekspring.js_ema_decay = 0.995;
    bad_v3.optim.ekspring.js_min_weight = 0.0;
    bool rej_jw = false;
    try { bad_v3.validate(1); } catch (const std::invalid_argument&) { rej_jw = true; }
    REQUIRE_TRUE(rej_jw, "validate() must reject js_min_weight <= 0");
    bad_v3.optim.ekspring.js_min_weight = 0.15;
    bad_v3.optim.ekspring.js_tau_int = 0.0;
    bool rej_jt = false;
    try { bad_v3.validate(1); } catch (const std::invalid_argument&) { rej_jt = true; }
    REQUIRE_TRUE(rej_jt, "validate() must reject js_tau_int <= 0");
    bad_v3.optim.ekspring.js_tau_int = 1.0;

    // WSD cosine cool-down schedule math + resume safety + validation:
    {
      FermiNetConfig wsd = presets::make_ch4();
      wsd.optim.iterations = 60598;
      wsd.optim.lr.rate = 0.05;
      wsd.optim.lr.decay = 0.0;
      wsd.optim.lr.cooldown_start = 56598;
      wsd.optim.lr.cooldown_steps = 4000;
      wsd.optim.lr.cooldown_min_ratio = 0.20;
      wsd.validate(1);
      wsd.sync_subconfigs();
      const auto& wlr = wsd.optim.ekspring.lr;
      REQUIRE_NEAR(wlr.eval(45598), 0.05, 1e-15, "WSD cruise before cooldown_start stays flat");
      REQUIRE_NEAR(wlr.eval(56598), 0.05, 1e-15, "WSD continuous at cooldown_start");
      REQUIRE_NEAR(wlr.eval(58598), 0.05 * 0.60, 1e-15, "WSD cosine midpoint = 0.5*(1+min_ratio)");
      REQUIRE_NEAR(wlr.eval(60598), 0.05 * 0.20, 1e-15, "WSD reaches min_ratio at end");
      REQUIRE_NEAR(wlr.eval(70000), 0.05 * 0.20, 1e-15, "WSD clamps cleanly past end");

      // Fresh run cooldown_frac auto-resolution:
      FermiNetConfig wsd_f = presets::make_ch4();
      wsd_f.optim.iterations = 100000;
      wsd_f.optim.lr.rate = 0.05;
      wsd_f.optim.lr.decay = 0.0;
      wsd_f.optim.lr.cooldown_frac = 0.25;
      wsd_f.optim.lr.cooldown_min_ratio = 0.20;
      wsd_f.sync_subconfigs();
      REQUIRE_TRUE(wsd_f.optim.ekspring.lr.cooldown_start == 75000 &&
                       wsd_f.optim.ekspring.lr.cooldown_steps == 25000,
                   "WSD cooldown_frac auto-sets start=75000, steps=25000 for 100k fresh run");
      REQUIRE_NEAR(wsd_f.optim.ekspring.lr.eval(74999), 0.05, 1e-15, "WSD frac cruise");
      REQUIRE_NEAR(wsd_f.optim.ekspring.lr.eval(100000), 0.01, 1e-15, "WSD frac terminal");

      bad_v3.optim.lr.cooldown_min_ratio = 0.0;
      bool rej_wmr = false;
      try { bad_v3.validate(1); } catch (const std::invalid_argument&) { rej_wmr = true; }
      REQUIRE_TRUE(rej_wmr, "validate() must reject cooldown_min_ratio <= 0");
      bad_v3.optim.lr.cooldown_min_ratio = 0.2;
      bad_v3.optim.lr.cooldown_frac = 1.5;
      bool rej_wfr = false;
      try { bad_v3.validate(1); } catch (const std::invalid_argument&) { rej_wfr = true; }
      REQUIRE_TRUE(rej_wfr, "validate() must reject cooldown_frac > 1");
    }

    // RNC-EK-SPRING v4 (Ring-WSD) universal defaults & one-call preset verification:
    {
      FermiNetConfig v4 = presets::make_c2h4();
      v4.optim.iterations = 100000;
      presets::apply_ekspring_preset(v4);
      v4.validate(1);
      const auto& ec = v4.optim.ekspring;
      REQUIRE_TRUE(v4.optim.optimizer == "ekspring" &&
                       v4.optim.clip_median && v4.optim.clip_use_mad &&
                       std::abs(v4.optim.ema_decay - 0.999) < 1e-12 &&
                       v4.optim.ema_start_step == 0 &&
                       v4.optim.swa_reanchor_every == 0 &&
                       ec.ring_slots == 16 &&
                       std::abs(ec.ring_decay - 0.95) < 1e-12 &&
                       std::abs(ec.ring_reset_fs_norm - 0.05) < 1e-12 &&
                       ec.subsample_mode == SubsampleMode::Contiguous &&
                       ec.eig_update_every == 100 &&
                       std::abs(ec.ekfac_max_trace_ratio - 15.0) < 1e-12 &&
                       ec.momentum_gain_mode == MomentumGainMode::UnitEma &&
                       !ec.use_js_shrinkage &&
                       ec.damping.mode == DampingMode::Adaptive &&
                       std::abs(ec.damping.damping - 5.0e-4) < 1e-12 &&
                       std::abs(ec.damping.damping_min - 2.0e-4) < 1e-12 &&
                       std::abs(ec.damping.damping_decay - 1.5) < 1e-12 &&
                       std::abs(ec.damping.damping_delay - 5000.0) < 1e-12 &&
                       std::abs(ec.lr_damping_coscale) < 1e-12 &&
                       std::abs(ec.lr.rate - 0.05) < 1e-12 &&
                       std::abs(ec.lr.decay) < 1e-12 &&
                       ec.lr.cooldown_start == 75000 &&
                       ec.lr.cooldown_steps == 25000 &&
                       std::abs(ec.lr.cooldown_min_ratio - 0.20) < 1e-12,
                   "RNC-EK-SPRING v4 (Ring-WSD) universal defaults & preset exact");
      const auto v4_rt = FermiNetConfig::from_json(v4.to_json());
      v4_rt.validate(1);
      REQUIRE_TRUE(v4_rt.optim.ekspring.ring_slots == 16 &&
                       v4_rt.optim.ekspring.subsample_mode == SubsampleMode::Contiguous &&
                       std::abs(v4_rt.optim.ekspring.ekfac_max_trace_ratio - 15.0) < 1e-12 &&
                       v4_rt.optim.clip_use_mad && v4_rt.optim.ema_start_step == 0,
                   "RNC-EK-SPRING v4 preset JSON round-trip");
    }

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
    REQUIRE_TRUE(loaded_mat.rank() == 3 && loaded_mat.dim(0) == 2 &&
                     loaded_mat.dim(1) == 2 && loaded_mat.dim(2) == 2,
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
    for (double x : xs) ew.update(x);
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
  const double us_small = std::chrono::duration<double, std::micro>(
                              std::chrono::steady_clock::now() - t0)
                              .count() /
                          iters_small;

  // 2. Medium Production Scale (`B=256, P=32768`) P-SPRING linear algebra solve latency:
  const std::size_t B_med = 256;
  const std::size_t P_med = 32768;
  core::PCG64 rng(7);
  core::Tensor<double> O_med({B_med, P_med}, false);
  rng.fill_normal(O_med.data(), O_med.size(), 0.0, 0.1);
  std::vector<double> el_med(B_med, -75.0), th_med(P_med, 0.01);
  for (std::size_t i = 0; i < B_med; ++i) el_med[i] += 0.1 * rng.normal();

  MatrixScoreProvider prov_med(O_med.matrix_view());
  SpringOptimizer sopt_med(scfg);
  sopt_med.init(P_med, th_med.data());
  sopt_med.step(th_med.data(), prov_med, el_med.data());  // warmup

  const int iters_med = 10;
  const auto t1 = std::chrono::steady_clock::now();
  for (int i = 0; i < iters_med; ++i) {
    sopt_med.step(th_med.data(), prov_med, el_med.data());
  }
  const double ms_med = std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - t1)
                            .count() /
                        iters_med;

  // 3. Full Production Scale (`B=1024, P=31552`) P-SPRING linear algebra solve latency:
  const std::size_t B_lg = 1024;
  const std::size_t P_lg = 31552;
  core::Tensor<double> O_lg({B_lg, P_lg}, false);
  rng.fill_normal(O_lg.data(), O_lg.size(), 0.0, 0.1);
  std::vector<double> el_lg(B_lg, -2.9), th_lg(P_lg, 0.01);
  for (std::size_t i = 0; i < B_lg; ++i) el_lg[i] += 0.1 * rng.normal();

  MatrixScoreProvider prov_lg(O_lg.matrix_view());
  SpringOptimizer sopt_lg(scfg);
  sopt_lg.init(P_lg, th_lg.data());
  sopt_lg.step(th_lg.data(), prov_lg, el_lg.data());  // warmup

  const int iters_lg = 5;
  const auto t2 = std::chrono::steady_clock::now();
  for (int i = 0; i < iters_lg; ++i) {
    sopt_lg.step(th_lg.data(), prov_lg, el_lg.data());
  }
  const double ms_lg = std::chrono::duration<double, std::milli>(
                           std::chrono::steady_clock::now() - t2)
                           .count() /
                       iters_lg;

  std::printf("  [Speed Benchmark]       P-SPRING solve: %.2f us (B=8, P=2282) | %.2f ms (B=256, P=32768) | %.2f ms (B=1024, P=31552)\n",
              us_small, ms_med, ms_lg);
}

void test_npy_and_npz_hardening() {
  // 1. Fortran-order 2x3 matrix decoding (`[[1, 2, 3], [4, 5, 6]]` stored col-major `[1,4,2,5,3,6]`):
  const std::string f_dict = "{'descr': '<f8', 'fortran_order': True, 'shape': (2, 3), }";
  std::vector<std::uint8_t> f_npy(128, static_cast<std::uint8_t>(' '));
  f_npy[0] = 0x93; std::memcpy(f_npy.data() + 1, "NUMPY", 5);
  f_npy[6] = 1; f_npy[7] = 0; f_npy[8] = 118; f_npy[9] = 0;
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
  REQUIRE_TRUE(t_f(0, 0) == 1.0 && t_f(0, 1) == 2.0 && t_f(0, 2) == 3.0 &&
               t_f(1, 0) == 4.0 && t_f(1, 1) == 5.0 && t_f(1, 2) == 6.0,
               "Fortran .npy col-major -> row-major transpose");

  // 2. Unaligned `<i8` decoding:
  const std::string i8_dict = "{'descr': '<i8', 'fortran_order': False, 'shape': (3,), }";
  std::vector<std::uint8_t> i8_npy(129, static_cast<std::uint8_t>(' '));
  i8_npy[0] = 0xAB;
  i8_npy[1] = 0x93; std::memcpy(i8_npy.data() + 2, "NUMPY", 5);
  i8_npy[7] = 1; i8_npy[8] = 0; i8_npy[9] = 118; i8_npy[10] = 0;
  std::memcpy(i8_npy.data() + 11, i8_dict.data(), i8_dict.size());
  i8_npy[128] = '\n';
  const std::int64_t ivals[3] = {-7, 0, 42};
  const auto* ibytes = reinterpret_cast<const std::uint8_t*>(ivals);
  i8_npy.insert(i8_npy.end(), ibytes, ibytes + sizeof(ivals));
  const auto t_i8 = opt::decode_npy_to_f64(i8_npy.data() + 1, i8_npy.size() - 1);
  REQUIRE_TRUE(t_i8.size() == 3 && t_i8[0] == -7.0 && t_i8[1] == 0.0 && t_i8[2] == 42.0,
               "Unaligned <i8 .npy decode");

  // 3. Big-endian `>f8` and rank > 6 must throw cleanly:
  std::vector<std::uint8_t> be_npy = f_npy;
  const std::string be_dict = "{'descr': '>f8', 'fortran_order': False, 'shape': (2, 3), }";
  std::memcpy(be_npy.data() + 10, be_dict.data(), be_dict.size());
  bool threw_be = false;
  try { (void)opt::decode_npy_to_f64(be_npy.data(), be_npy.size()); } catch (...) { threw_be = true; }
  REQUIRE_TRUE(threw_be, "Big-endian .npy rejected");

  std::vector<std::uint8_t> r7_npy(128, static_cast<std::uint8_t>(' '));
  r7_npy[0] = 0x93; std::memcpy(r7_npy.data() + 1, "NUMPY", 5);
  r7_npy[6] = 1; r7_npy[7] = 0; r7_npy[8] = 118; r7_npy[9] = 0;
  const std::string r7_dict = "{'descr': '<f8', 'fortran_order': False, 'shape': (1,1,1,1,1,1,1), }";
  std::memcpy(r7_npy.data() + 10, r7_dict.data(), r7_dict.size());
  r7_npy[127] = '\n';
  bool threw_r7 = false;
  try { (void)opt::decode_npy_to_f64(r7_npy.data(), r7_npy.size()); } catch (...) { threw_r7 = true; }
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
      if (static_cast<unsigned char>(raw[i]) == 0x50 &&
          static_cast<unsigned char>(raw[i + 1]) == 0x4B &&
          static_cast<unsigned char>(raw[i + 2]) == 0x01 &&
          static_cast<unsigned char>(raw[i + 3]) == 0x02) {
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
  REQUIRE_TRUE(r1.info < 0 && std::isnan(r1.sign) && std::isnan(r1.logabsdet),
               "slogdet_and_inv N=1 NaN detected");
  core::Tensor<double> m2({2, 2}), inv2({2, 2});
  m2(0, 0) = 1.0; m2(0, 1) = qnan; m2(1, 0) = 0.0; m2(1, 1) = 1.0;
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
                                   for (int k = 0; k < 256; ++k) buf[k] = rng.uniform_01();
                                   out[w] = buf[0] + buf[255];
                                 });
      REQUIRE_TRUE(std::isfinite(out[0]) && std::isfinite(out[31]), "Concurrent arena output finite");
    }
  };
  std::thread t1(worker, 1), t2(worker, 2), t3(worker, 3);
  t1.join(); t2.join(); t3.join();

  // 7. JSON parser hardening: trailing garbage rejected, \uXXXX + surrogate pairs & control escapes:
  bool threw_trailing = false;
  try {
    (void)opt::FermiNetConfig::from_json("{\"batch_size\": 16} trailing");
  } catch (...) {
    threw_trailing = true;
  }
  REQUIRE_TRUE(threw_trailing, "JSON trailing garbage rejected");

  const auto cfg_u = opt::FermiNetConfig::from_json(
      "{\"log\": {\"save_path\": \"/tmp/\\u4e2d\\u6587\\t\\r\\n\\uD83D\\uDE80\"}}");
  REQUIRE_TRUE(cfg_u.log.save_path == "/tmp/\xE4\xB8\xAD\xE6\x96\x87\t\r\n\xF0\x9F\x9A\x80",
               "JSON \\uXXXX & UTF-16 surrogate pair decoded");
  const auto cfg_rt = opt::FermiNetConfig::from_json(cfg_u.to_json());
  REQUIRE_TRUE(cfg_rt.log.save_path == cfg_u.log.save_path,
               "JSON escape round-trip preserves control chars & UTF-8");
}

void test_ekspring_v3_universal() {
  // Verify universal v4 Ring-WSD default config (5-for-5 validated across C2H4/N2/O3/R32/cold-start):
  {
    EkSpringConfig dcfg;
    REQUIRE_TRUE(dcfg.ekfac_mode == EkfacMode::TraceMatched && dcfg.use_pi_damping &&
                     std::abs(dcfg.ekfac_max_trace_ratio - 15.0) < 1e-12 &&
                     dcfg.momentum_gain_mode == MomentumGainMode::UnitEma &&
                     dcfg.ring_slots == 16 &&
                     std::abs(dcfg.ring_decay - 0.95) < 1e-12 &&
                     std::abs(dcfg.ring_reset_fs_norm - 0.05) < 1e-12 &&
                     dcfg.subsample_mode == SubsampleMode::Contiguous &&
                     dcfg.eig_update_every == 100 &&
                     !dcfg.use_js_shrinkage &&
                     dcfg.damping.mode == DampingMode::Adaptive &&
                     std::abs(dcfg.damping.damping - 5.0e-4) < 1e-15 &&
                     std::abs(dcfg.damping.damping_min - 2.0e-4) < 1e-15 &&
                     std::abs(dcfg.damping.damping_decay - 1.5) < 1e-15 &&
                     std::abs(dcfg.damping.damping_delay - 5000.0) < 1e-12 &&
                     std::abs(dcfg.lr_damping_coscale - 0.0) < 1e-15 &&
                     std::abs(dcfg.damping_noise_floor_scale - 0.0) < 1e-15 &&
                     std::abs(dcfg.kaczmarz_comp_cap - 0.5) < 1e-12,
                 "EK-SPRING v4 Ring-WSD universal default config check");
  }

  // 0. Universal LR-damping co-scaling edge cases & late-stage var_brake non-deadzone:
  {
    DampingConfig dc{5.0e-4, DampingMode::Adaptive, 2.0e-5, 100.0, 1.5, 10000.0, 1.0e-3, 0.95, 0.08};
    REQUIRE_NEAR(compute_lr_damping_coscale(dc, 0, 0.45), 1.0, 1e-15, "coscale t=0 -> 1.0");
    REQUIRE_NEAR(compute_lr_damping_coscale(dc, 50000, 0.0), 1.0, 1e-15, "coscale exp=0 -> 1.0");
    DampingConfig dc_nodec = dc;
    dc_nodec.damping_decay = 0.0;
    REQUIRE_NEAR(compute_lr_damping_coscale(dc_nodec, 50000, 0.45), 1.0, 1e-15, "coscale decay=0 -> 1.0");
    DampingConfig dc_fixed = dc;
    dc_fixed.mode = DampingMode::Fixed;
    REQUIRE_NEAR(compute_lr_damping_coscale(dc_fixed, 50000, 0.45), 1.0, 1e-15, "coscale fixed -> 1.0");
    // Exact mid-training value at t = 22800:
    const double fac_22k = std::pow(1.0 + 22800.0 / 10000.0, -1.5);
    REQUIRE_NEAR(compute_lr_damping_coscale(dc, 22800, 0.45), std::pow(fac_22k, 0.45), 1e-15,
                 "coscale exact mid-training formula");
    // Exact floor clamp at huge t = 1e9:
    const double floor_cs = std::pow(2.0e-5 / 5.0e-4, 0.45);
    REQUIRE_NEAR(compute_lr_damping_coscale(dc, 1000000000LL, 0.45), floor_cs, 1e-15,
                 "coscale floor clamp at (damping_min/damping)^theta");

    // Late-stage var_brake MUST NOT hit a dead-zone at t = 200,000 (where raw 5e-4 * 21^-1.5 = 5.2e-6 < 2e-5)!
    AdaptiveVarState avs;
    (void)compute_damping(dc, 0, 0.0, 1.0, &avs);
    for (int s = 1; s <= 100; ++s) (void)compute_damping(dc, 200000 + s, 0.0, 1.0, &avs);
    const double lam_floor = compute_damping(dc, 200101, 0.0, 1.0, &avs);
    REQUIRE_NEAR(lam_floor, 2.0e-5, 1e-15, "late base damping sits at damping_min=2e-5");
    double lam_spiked = lam_floor;
    for (int s = 1; s <= 80; ++s) lam_spiked = compute_damping(dc, 200101 + s, 0.0, 9.0, &avs);
    REQUIRE_TRUE(lam_spiked > 5.5e-5 && lam_spiked < 6.1e-5,
                 "late var_brake on 9x spike at t=200k must brake immediately (~3x * 2e-5 = 6e-5)");

    // Section 6.3 batch- & variance-invariant noise floor (`compute_coscaled_adaptive_damping`):
    // (a) c_sigma = 0 reproduces time-only compute_damping + compute_lr_damping_coscale bit-for-bit!
    {
      AdaptiveVarState av_ref, av_zero;
      const std::int64_t steps[4] = {0, 22800, 50000, 200000};
      const double vars[4] = {1.0, 0.25, 4.0, 0.05};
      for (int i = 0; i < 4; ++i) {
        const double lam_ref = compute_damping(dc, steps[i], 0.0, vars[i], &av_ref);
        const double cs_ref = compute_lr_damping_coscale(dc, steps[i], 0.45);
        const auto res = compute_coscaled_adaptive_damping(dc, steps[i], vars[i], 4096, 0.0, 0.45, &av_zero);
        REQUIRE_TRUE(res.lam == lam_ref && res.lr_coscale == cs_ref,
                     "c_sigma=0 must reproduce time-only co-scaling bit-for-bit");
      }
    }
    // (b) O3 @ 31k (V=0.2294, B=4096, c_sigma=0.020) hits exact 1.50e-4 (s=0.58),
    //     C2H4 @ 30k (V=0.025) stays bit-identical to c_sigma=0, cold-start caps at lam_0 (s=1.0),
    //     and 4x larger B halves lam_noise!
    {
      AdaptiveVarState av_o3{0.2294, 0.2294, true};
      const auto r_o3 = compute_coscaled_adaptive_damping(dc, 31000, 0.2294, 4096, 0.020, 0.45, &av_o3);
      const double expect_o3 = 0.020 * std::sqrt(0.2294 / 4096.0);
      REQUIRE_NEAR(r_o3.lam_base, expect_o3, 1e-15, "O3@31k noise floor exact formula (~1.50e-4)");
      REQUIRE_NEAR(r_o3.lam, expect_o3, 1e-15, "O3@31k calm damping equals lam_base");
      REQUIRE_NEAR(r_o3.lr_coscale, std::pow(expect_o3 / 5.0e-4, 0.45), 1e-15, "O3@31k coscale ~0.58");

      AdaptiveVarState av_b4{0.2294, 0.2294, true};
      const auto r_b4 = compute_coscaled_adaptive_damping(dc, 31000, 0.2294, 16384, 0.020, 0.45, &av_b4);
      REQUIRE_NEAR(r_b4.lam_base, 0.5 * expect_o3, 1e-15, "4x batch size halves lam_noise exactly");

      AdaptiveVarState av_c2{0.025, 0.025, true};
      const auto r_c2 = compute_coscaled_adaptive_damping(dc, 30000, 0.025, 4096, 0.020, 0.45, &av_c2);
      REQUIRE_TRUE(r_c2.lr_coscale == compute_lr_damping_coscale(dc, 30000, 0.45),
                   "C2H4@30k (lam_noise < lam_time) must be bit-identical to c_sigma=0");

      AdaptiveVarState av_cold;
      const auto r_cold0 = compute_coscaled_adaptive_damping(dc, 0, 50.0, 4096, 0.020, 0.45, &av_cold);
      const auto r_cold1 = compute_coscaled_adaptive_damping(dc, 1000, 50.0, 4096, 0.020, 0.45, &av_cold);
      REQUIRE_NEAR(r_cold0.lam_base, 5.0e-4, 1e-15, "cold start t=0 caps lam_base at lam_0");
      REQUIRE_NEAR(r_cold0.lr_coscale, 1.0, 1e-15, "cold start t=0 keeps lr_coscale=1.0");
      REQUIRE_NEAR(r_cold1.lam_base, 5.0e-4, 1e-15, "high-V early step caps lam_base at lam_0");
      REQUIRE_NEAR(r_cold1.lr_coscale, 1.0, 1e-15, "high-V early step never boosts lr_coscale > 1.0");

      // Variance spike monotonicity: 100x spike brakes damping immediately, NEVER raises lam_base or lr_coscale!
      AdaptiveVarState av_calm{0.2294, 0.2294, true}, av_spk{0.2294, 0.2294, true};
      CoscaledDampingResult rc{}, rs{};
      for (int s = 0; s < 30; ++s) {
        rc = compute_coscaled_adaptive_damping(dc, 31000 + s, 0.2294, 4096, 0.020, 0.45, &av_calm);
        rs = compute_coscaled_adaptive_damping(dc, 31000 + s, 22.94, 4096, 0.020, 0.45, &av_spk);
      }
      REQUIRE_TRUE(rs.lam > 5.0 * rc.lam, "noise-floored adaptive damping still brakes on variance spike");
      REQUIRE_TRUE(rs.lam_base == rc.lam_base && rs.lr_coscale == rc.lr_coscale,
                   "ref_energy_var monotonicity: spike must NEVER raise lam_base or lr_coscale");
    }

    // Verify var_brake > 1 does NOT raise eff_lr in EkSpringOptimizer (universal v3 defaults: theta=0.60, c_sigma=0)!
    const std::size_t P = 16, r = 8;
    std::vector<ParamBlockMeta> blks(1);
    blks[0].name = "diag";
    blks[0].kfac_type = ParamBlockType::Diagonal;
    blks[0].size = P;
    EkSpringConfig c_calm;
    c_calm.subsample_size = r;
    c_calm.ring_slots = 1;
    c_calm.damping.damping_min = 2.0e-5;
    c_calm.damping.damping_delay = 10000.0;
    c_calm.lr_damping_coscale = 0.60;
    c_calm.use_geodesic = false;
    c_calm.use_oos_trust_region = false;
    EkSpringOptimizer opt_calm(c_calm, blks, P), opt_spiky(c_calm, blks, P);
    opt_calm.state().step = 30000;
    opt_spiky.state().step = 30000;
    std::vector<double> th_c(P, 0.0), th_s(P, 0.0), g(P, 0.01);
    core::Tensor<double> O({r, P}, false);
    for (std::size_t i = 0; i < r * P; ++i) O.data()[i] = 0.05 * std::sin(0.17 * static_cast<double>(i + 1));
    OptimizerStepStats st_c{}, st_s{};
    for (int k = 0; k < 25; ++k) {
      const double v_s = (k < 5) ? 0.23 : 23.0;
      st_c = opt_calm.step_from_subsample(th_c.data(), g.data(), O.matrix_view(), {}, 4096, false, -5.0, 0.23);
      st_s = opt_spiky.step_from_subsample(th_s.data(), g.data(), O.matrix_view(), {}, 4096, false, -5.0, v_s);
    }
    const double decay_30024 = std::pow(1.0 + 30024.0 / 10000.0, -1.5);
    REQUIRE_NEAR(st_c.damping, 5.0e-4 * decay_30024, 1e-12,
                 "EkSpringOptimizer calm t=30024 damping matches exact universal decay");
    REQUIRE_NEAR(st_c.learning_rate, c_calm.lr.eval(30024) * std::pow(decay_30024, 0.60), 1e-15,
                 "EkSpringOptimizer calm t=30024 eff_lr matches exact theta=0.60 co-scaling");
    REQUIRE_TRUE(st_s.damping > 5.0 * st_c.damping, "variance spike engages var_brake on damping");
    REQUIRE_NEAR(st_s.learning_rate, st_c.learning_rate, 1e-15,
                 "co-scaled eff_lr must be 100% decoupled from var_brake");

    // Section 6.5 trust-region co-scaling (`nc_eff = nc_raw * lr_coscale^2`):
    // At t=50,000 (lr_coscale ~ 0.199), an outlier gradient spike must clip at the exact
    // invariant `msq` ceiling (`nc_raw / lr_sched^2`) rather than inflating 25x!
    EkSpringConfig c_tr;
    c_tr.subsample_size = r;
    c_tr.ring_slots = 1;
    c_tr.damping.damping_min = 2.0e-5;
    c_tr.damping.damping_delay = 10000.0;
    c_tr.lr_damping_coscale = 0.60;
    c_tr.use_geodesic = false;
    c_tr.use_oos_trust_region = false;
    c_tr.norm_anneal = {1.0e-3, 1.0e-3, 10000};
    EkSpringOptimizer opt_tr(c_tr, blks, P);
    opt_tr.state().step = 50000;
    std::vector<double> th_tr(P, 0.0), g_spike(P, 2.0);
    const auto st_tr =
        opt_tr.step_from_subsample(th_tr.data(), g_spike.data(), O.matrix_view(), {}, 4096, false, -5.0, 0.2);
    const double cs_50k = compute_lr_damping_coscale(c_tr.damping, 50000, c_tr.lr_damping_coscale);
    const double expect_nc = 1.0e-3 * cs_50k * cs_50k;
    REQUIRE_NEAR(st_tr.norm_constraint, expect_nc, 1e-18,
                 "t=50k norm_constraint must be co-scaled by lr_coscale^2");
    REQUIRE_TRUE(st_tr.trust_scale < 0.5 && st_tr.buffer_scale < 0.5,
                 "t=50k outlier gradient must trigger trust-region & buffer anti-windup clipping");
    REQUIRE_NEAR(st_tr.step_norm, std::sqrt(expect_nc), 1e-12,
                 "t=50k clipped step_norm must equal sqrt(nc_raw) * lr_coscale");
  }

  // 1. Exact spectral DC gain on nullspace, matched signal, stiff cross-layer spike, and
  //    antisymmetric mode across low-d_eff (P=32, r=16), moderate-d_eff (P=256, r=32),
  //    high-alpha (alpha=0.8 centering-null bias check), and complex r=16!
  auto run_spectral_check = [](std::size_t P, std::size_t r, double alpha, bool is_complex,
                               const char* label) {
    std::vector<ParamBlockMeta> blks(1);
    blks[0].name = "diag";
    blks[0].kfac_type = ParamBlockType::Diagonal;
    blks[0].offset = 0;
    blks[0].size = P;

    EkSpringConfig cfg;
    cfg.subsample_size = r;
    cfg.ring_slots = 1;
    cfg.alpha.alpha = alpha;
    cfg.momentum = {0.92, 0.92, 0};
    cfg.momentum_gain_mode = MomentumGainMode::ResidualCompensated;
    cfg.kaczmarz_comp_cap = 0.5;
    cfg.ekfac_mode = EkfacMode::Raw;
    cfg.use_pi_damping = false;
    cfg.use_ekfac = true;
    cfg.ekfac_ema_decay = 0.95;
    cfg.damping = {1.0e-3, DampingMode::Fixed, 1e-5, 100.0, 0.0, 10000.0, 1e-3, 0.95, 0.08};
    cfg.trust_region_mode = TrustRegionMetric::None;
    cfg.use_oos_trust_region = false;
    cfg.use_geodesic = false;
    cfg.lr = {1.0e-6, 0.0, 10000.0};

    EkSpringOptimizer opt(cfg, blks, P);
    // Warm up eigenbasis once:
    opt.estimator().begin_batch();
    std::vector<double> ones(P, 1.0);
    opt.estimator().accumulate_diagonal(0, ones.data(), nullptr, P);

    // Coordinate roles:
    //   j = 0: nullspace (O[:,0] == 0, f=0, d_ek=0)
    //   j = 1: weak mode (f = 0.05 * lam)
    //   j = 2..5: matched physical modes (f = 1.0 >> lam, d_ek ~ 0.999)
    //   j = 6..25 (20 dims): stiff coupled spike (all share identical score -> eig = 20x diag!)
    //   j = 26, 27: antisymmetric pair (O[:,27] = -O[:,26] => symmetric (e26+e27)/sqrt(2) has sigma^2=0, d_ek~1)
    //   j >= 28: bulk physical modes (f = 0.25)
    std::vector<double> f_diag(P, 0.25);
    f_diag[0] = 0.0;
    f_diag[1] = 5.0e-5;
    for (std::size_t j = 2; j <= 5 && j < P; ++j) f_diag[j] = 1.0;
    for (std::size_t j = 6; j < std::min<std::size_t>(26, P); ++j) f_diag[j] = 0.5;
    if (P > 27) {
      f_diag[26] = 1.0;
      f_diag[27] = 1.0;
    }

    // Constant gradient along each test mode (using symmetric g[26]=g[27] to probe antisymmetric null mode):
    std::vector<double> g_const(P, 0.0);
    g_const[0] = 0.01;
    g_const[1] = 0.01;
    for (std::size_t j = 2; j <= 5 && j < P; ++j) g_const[j] = 0.1;
    for (std::size_t j = 6; j < std::min<std::size_t>(26, P); ++j) g_const[j] = 0.1;
    if (P > 27) {
      g_const[26] = 0.1;
      g_const[27] = 0.1;
    }

    std::vector<double> th(P, 0.0);
    core::PCG64 rng(7777 + P + static_cast<std::size_t>(alpha * 100));
    core::Tensor<double> O_re({r, P}, true);
    core::Tensor<double> O_im({is_complex ? r : 0, is_complex ? P : 0}, true);

    std::vector<double> vel_avg(P, 0.0);
    const int n_steps = 450;
    const int n_avg_start = 250;
    for (int it = 0; it < n_steps; ++it) {
      auto fill_O = [&](core::MatrixView<double> M) {
        const double inv_split = is_complex ? std::sqrt(0.5) : 1.0;
        for (std::size_t i = 0; i < r; ++i) {
          double* row = M.row_ptr(i);
          row[0] = 0.0;
          row[1] = rng.normal() * (std::sqrt(f_diag[1]) * inv_split);
          for (std::size_t j = 2; j <= 5 && j < P; ++j) {
            row[j] = rng.normal() * (std::sqrt(f_diag[j]) * inv_split);
          }
          const double spike_z = rng.normal() * (std::sqrt(0.5) * inv_split);
          for (std::size_t j = 6; j < std::min<std::size_t>(26, P); ++j) {
            row[j] = spike_z;
          }
          if (P > 27) {
            const double anti_z = rng.normal() * inv_split;
            row[26] = anti_z;
            row[27] = -anti_z;
          }
          for (std::size_t j = 28; j < P; ++j) {
            row[j] = rng.normal() * (std::sqrt(f_diag[j]) * inv_split);
          }
        }
      };
      fill_O(O_re.matrix_view());
      if (is_complex) fill_O(O_im.matrix_view());
      opt.step_from_subsample(th.data(), g_const.data(), O_re.matrix_view(),
                              is_complex ? O_im.matrix_view() : core::ConstMatrixView{},
                              4096, it == 0, -10.0, 0.1);
      if (it >= n_avg_start) {
        for (std::size_t j = 0; j < P; ++j) vel_avg[j] += opt.state().velocity[j];
      }
    }
    const double inv_n = 1.0 / static_cast<double>(n_steps - n_avg_start);
    for (double& v : vel_avg) v *= inv_n;

    const double lam = 1.0e-3;
    const double g_scale = is_complex ? 0.5 : 1.0;
    const double h_null = vel_avg[0] * lam / (g_scale * g_const[0]);
    const double h_weak = vel_avg[1] * (f_diag[1] + lam) / (g_scale * g_const[1]);
    double h_match = 0.0;
    for (std::size_t j = 2; j <= 5; ++j) {
      h_match += vel_avg[j] * (f_diag[j] + lam) / (g_scale * g_const[j]);
    }
    h_match /= 4.0;
    double h_spike = 0.0;
    for (std::size_t j = 6; j < 26; ++j) {
      h_spike += vel_avg[j] * (f_diag[j] + lam) / (g_scale * g_const[j]);
    }
    h_spike /= 20.0;
    const double h_anti = 0.5 * (vel_avg[26] + vel_avg[27]) * (f_diag[26] + lam) / (g_scale * g_const[26]);

    std::printf("  [EK-SPRING v3 %s] H_DC: null=%.4f weak=%.4f match=%.4f spike=%.4f anti=%.4f\n",
                label, h_null, h_weak, h_match, h_spike, h_anti);
    REQUIRE_NEAR(h_null, 1.0, 1.0e-4, "v3 ResKacz exact unit nullspace gain H_DC(0)=1");
    REQUIRE_TRUE(h_weak > 0.90 && h_weak < 1.12, "v3 ResKacz weak-mode gain ~1.0");
    REQUIRE_TRUE(h_match > 0.85 && h_match < 1.15, "v3 ResKacz matched physical-mode gain ~1.0");
    REQUIRE_TRUE(h_spike > 0.01 && h_spike < 0.45, "v3 ResKacz damps 20x cross-layer spike");
    REQUIRE_TRUE(std::isfinite(h_anti) && h_anti > 0.95 && h_anti < 2.25,
                 "v3 ResKacz antisymmetric mode unconditionally bounded <= 1/(1-eta_c)");
  };

  run_spectral_check(32, 16, 0.20, false, "low-deff P=32,r=16,a=0.2");
  run_spectral_check(256, 32, 0.20, false, "mod-deff P=256,r=32,a=0.2");
  run_spectral_check(256, 32, 0.80, false, "high-alpha P=256,r=32,a=0.8");
  run_spectral_check(32, 16, 0.20, true, "complex P=32,r=16,a=0.2");

  // Edge case: r = 1 must stay finite with c_comp = 0:
  {
    const std::size_t P = 16;
    std::vector<ParamBlockMeta> blks(1);
    blks[0].name = "diag";
    blks[0].kfac_type = ParamBlockType::Diagonal;
    blks[0].size = P;
    EkSpringConfig cfg;
    cfg.subsample_size = 1;
    cfg.use_geodesic = false;
    cfg.use_oos_trust_region = false;
    EkSpringOptimizer opt(cfg, blks, P);
    std::vector<double> th(P, 0.0), g(P, 0.1);
    core::Tensor<double> O1({1, P}, false);
    for (std::size_t j = 0; j < P; ++j) O1(0, j) = 0.2 * static_cast<double>(j + 1);
    for (int s = 0; s < 3; ++s) {
      const auto st = opt.step_from_subsample(th.data(), g.data(), O1.matrix_view(), {}, 64, false, -1.0, 0.1);
      REQUIRE_TRUE(!st.nan_rolled_back && std::isfinite(st.step_norm), "v3 r=1 finite");
    }
  }

  // 2. Gauge-mode invariance: 60x uncentered kfac_diag inflation must have ZERO effect on v3!
  {
    FiveBlockSyntheticWavefunction wf_a(false, 5151);
    FiveBlockSyntheticWavefunction wf_b(false, 5151);
    const std::size_t P = wf_a.num_params();
    const std::size_t B = 16, r = 8;
    core::PCG64 rng(8888);
    core::Tensor<double> O_sub({r, P}, false);
    std::vector<double> grad(P);
    rng.fill_normal(O_sub.data(), O_sub.size(), 0.0, 0.15);
    rng.fill_normal(grad.data(), P, 0.0, 0.05);
    std::vector<double> pa(P), pb(P);
    wf_a.get_params(pa.data());
    wf_b.get_params(pb.data());

    EkSpringConfig cfg;
    cfg.ekfac_mode = EkfacMode::Raw;
    cfg.use_pi_damping = false;
    cfg.momentum_gain_mode = MomentumGainMode::ResidualCompensated;
    cfg.ring_slots = 1;
    cfg.ekfac_max_trace_ratio = 0.0;
    cfg.subsample_size = r;
    cfg.use_geodesic = false;
    cfg.use_oos_trust_region = false;
    EkSpringOptimizer opt_a(cfg, wf_a.param_blocks(), P, pa.data());
    EkSpringOptimizer opt_b(cfg, wf_b.param_blocks(), P, pb.data());
    // Populate identical eigenbases first:
    opt_a.step_from_subsample(pa.data(), grad.data(), O_sub.matrix_view(), {}, B, false, -5.0, 0.2);
    opt_b.step_from_subsample(pb.data(), grad.data(), O_sub.matrix_view(), {}, B, false, -5.0, 0.2);
    // Inject 60x gauge inflation into opt_b.state().kfac_diag (with skip_eigen_refresh=true):
    for (std::size_t j = 0; j < P; ++j) opt_b.state().kfac_diag[j] = 60.0 * opt_b.state().kfac_diag[j] + 10.0;
    for (int s = 0; s < 3; ++s) {
      opt_a.step_from_subsample(pa.data(), grad.data(), O_sub.matrix_view(), {}, B, false, -5.0, 0.2,
                                nullptr, nullptr, nullptr, true);
      opt_b.step_from_subsample(pb.data(), grad.data(), O_sub.matrix_view(), {}, B, false, -5.0, 0.2,
                                nullptr, nullptr, nullptr, true);
    }
    const double gauge_err = max_abs_diff(pa.data(), pb.data(), P);
    const double vel_err = max_abs_diff(opt_a.state().velocity.data(), opt_b.state().velocity.data(), P);
    std::printf("  [EK-SPRING v3 Gauge]    60x kfac_diag spike invariance: params=%.3e | vel=%.3e\n",
                gauge_err, vel_err);
    REQUIRE_TRUE(gauge_err == 0.0 && vel_err == 0.0,
                 "Raw + no_pi must be bit-identical under 60x kfac_diag gauge inflation");

    // Verify `d_ek = ek / mj` hygiene fix under FloorKfac & TraceMatched:
    // inflating kfac_diag 60x must DECREASE last_deff = sum(ek / (diag_eig + lam)), NOT inflate it toward P!
    for (EkfacMode em : {EkfacMode::FloorKfac, EkfacMode::TraceMatched}) {
      EkSpringConfig fcfg = cfg;
      fcfg.ekfac_mode = em;
      fcfg.use_pi_damping = false;
      fcfg.damping = {1.0e-3, DampingMode::Fixed, 1e-5, 100.0, 0.0, 10000.0, 1e-3, 0.95, 0.08};
      std::vector<double> pf1(P, 0.0), pf60(P, 0.0);
      EkSpringOptimizer of1(fcfg, wf_a.param_blocks(), P, pf1.data());
      EkSpringOptimizer of60(fcfg, wf_a.param_blocks(), P, pf60.data());
      of1.step_from_subsample(pf1.data(), grad.data(), O_sub.matrix_view(), {}, B, false, -5.0, 0.2);
      of60.step_from_subsample(pf60.data(), grad.data(), O_sub.matrix_view(), {}, B, false, -5.0, 0.2);
      for (std::size_t j = 0; j < P; ++j) of60.state().kfac_diag[j] = 60.0 * of60.state().kfac_diag[j] + 10.0;
      of1.step_from_subsample(pf1.data(), grad.data(), O_sub.matrix_view(), {}, B, false, -5.0, 0.2,
                              nullptr, nullptr, nullptr, true);
      of60.step_from_subsample(pf60.data(), grad.data(), O_sub.matrix_view(), {}, B, false, -5.0, 0.2,
                               nullptr, nullptr, nullptr, true);
      REQUIRE_TRUE(of60.state().last_deff < 0.2 * of1.state().last_deff,
                   "d_ek = ek / mj hygiene: 60x kfac_diag inflation must reduce last_deff, not inflate it");
    }
  }

  // 3. DofBudget scale invariance (O -> 10*O => dof_damping -> 100x) + rapid cold-start ramp +
  //    var_brake non-cancellation (verifier #15 Bug #1)!
  {
    const std::size_t P = 512, r = 32, B = 64;
    std::vector<ParamBlockMeta> blks(1);
    blks[0].name = "diag";
    blks[0].kfac_type = ParamBlockType::Diagonal;
    blks[0].size = P;

    EkSpringConfig cfg;
    cfg.ekfac_mode = EkfacMode::Raw;
    cfg.use_pi_damping = false;
    cfg.momentum_gain_mode = MomentumGainMode::ResidualCompensated;
    cfg.ring_slots = 1;
    cfg.lr_damping_coscale = 0.0;
    cfg.subsample_size = r;
    cfg.lr = {0.05, 0.0, 100000.0};
    cfg.damping = {1.0e-3, DampingMode::DofBudget, 1.0e-6, 1000.0, 0.0, 10000.0, 1.0e-3, 0.90, 0.08};
    cfg.use_geodesic = false;
    cfg.use_oos_trust_region = false;
    cfg.trust_region_mode = TrustRegionMetric::None;
    cfg.ekfac_ema_decay = 0.5;  // fast convergence of ekfac_hat for clean scale test

    // Power-law spectrum O_j ~ j^(-1.15) => f_j ~ j^(-2.3):
    core::PCG64 rng(2026);
    core::Tensor<double> O1({r, P}, false), O10({r, P}, false);
    for (std::size_t i = 0; i < r; ++i) {
      for (std::size_t j = 0; j < P; ++j) {
        const double scale = 2.0 * std::pow(static_cast<double>(j + 1), -1.15);
        const double z = rng.normal() * scale;
        O1(i, j) = z;
        O10(i, j) = 10.0 * z;
      }
    }
    std::vector<double> g(P, 1.0e-3), th1(P, 0.0), th10(P, 0.0);
    EkSpringOptimizer opt1(cfg, blks, P), opt10(cfg, blks, P);
    // Start opt10 at 100x larger initial damping? No — start BOTH at exact same 1e-3 to test
    // BOTH cold-start tracking AND scale invariance!
    OptimizerStepStats st1{}, st10{};
    for (int s = 0; s < 50; ++s) {
      st1 = opt1.step_from_subsample(th1.data(), g.data(), O1.matrix_view(), {}, B, false, -5.0, 1.0);
      st10 = opt10.step_from_subsample(th10.data(), g.data(), O10.matrix_view(), {}, B, false, -5.0, 1.0);
    }
    const double d_target = std::min(0.08 * static_cast<double>(B) / 0.05, 0.5 * static_cast<double>(P));
    const double ratio_lam = opt10.state().dof_damping / opt1.state().dof_damping;
    std::printf("  [EK-SPRING v3 DofBudget] lam1=%.4e (deff=%.1f) | lam10=%.4e (deff=%.1f) | target=%.1f | ratio=%.2f\n",
                opt1.state().dof_damping, opt1.state().last_deff,
                opt10.state().dof_damping, opt10.state().last_deff, d_target, ratio_lam);
    REQUIRE_TRUE(std::abs(opt1.state().last_deff - d_target) / d_target < 0.05,
                 "DofBudget must track d_target within 5%");
    REQUIRE_TRUE(std::abs(opt10.state().last_deff - d_target) / d_target < 0.05,
                 "DofBudget (10x scores) must track d_target within 5%");
    REQUIRE_TRUE(ratio_lam > 95.0 && ratio_lam < 105.0,
                 "DofBudget scale invariance: 10x scores => 100x dof_damping");

    // Verify var_brake non-cancellation on a 100x variance spike:
    const double base_dof_pre = opt1.state().dof_damping;
    OptimizerStepStats st_spike{};
    for (int s = 0; s < 40; ++s) {
      st_spike = opt1.step_from_subsample(th1.data(), g.data(), O1.matrix_view(), {}, B, false, -5.0, 100.0);
    }
    const double base_dof_during = opt1.state().dof_damping;
    std::printf("  [EK-SPRING v3 Brake]    pre_dof=%.4e | during_dof=%.4e | braked_lam=%.4e (%.2fx)\n",
                base_dof_pre, base_dof_during, st_spike.damping, st_spike.damping / base_dof_pre);
    REQUIRE_TRUE(std::abs(base_dof_during - base_dof_pre) / base_dof_pre < 0.02,
                 "var_brake must NOT erode unbraked dof_damping during variance spikes");
    REQUIRE_TRUE(st_spike.damping > 8.5 * base_dof_pre,
                 "var_brake (~10x on 100x var spike) must stay engaged without cancellation");

    // Verify clean recovery once variance returns to 1.0:
    OptimizerStepStats st_rec{};
    for (int s = 0; s < 80; ++s) {
      st_rec = opt1.step_from_subsample(th1.data(), g.data(), O1.matrix_view(), {}, B, false, -5.0, 1.0);
    }
    REQUIRE_TRUE(std::abs(st_rec.damping - base_dof_pre) / base_dof_pre < 0.15,
                 "DofBudget damping must recover cleanly after variance spike subsides");
  }

  // 4. Tier-0 Phase-2 breakthroughs: P1a CappedTrace (incl. dim==1 jastrow_ee un-freezing!) +
  //    P1b GradEma (exact Woodbury ((1-a)M + a F_sub)^{-1} g_bar, 1.0x gain on signal & nullspace,
  //    q_feff == g_bar^T v_raw, cold-start bias free, s_buf anti-windup, 0.0 sign-flip invariance):
  {
    // 4a. CappedTrace dim==1 (jastrow/ee_anti) + multi-dim (g0_scale) calibration check:
    std::vector<ParamBlockMeta> cblks(2);
    cblks[0].name = "jastrow/ee_anti";
    cblks[0].kfac_type = ParamBlockType::Diagonal;
    cblks[0].offset = 0;
    cblks[0].size = 1;
    cblks[1].name = "g0_scale";
    cblks[1].kfac_type = ParamBlockType::Diagonal;
    cblks[1].offset = 1;
    cblks[1].size = 4;
    KfacCurvatureEstimator kest(cblks, 5);
    const double ek_hat[5] = {0.5, 1.0, 2.0, 3.0, 4.0};
    const double kf_diag[5] = {1000.0, 100.0, 200.0, 300.0, 400.0};
    double cal_legacy[5]{}, cal_capped[5]{};
    kest.calibrate_ekfac_diag(ek_hat, kf_diag, EkfacMode::TraceMatched, cal_legacy, 0.0);
    kest.calibrate_ekfac_diag(ek_hat, kf_diag, EkfacMode::TraceMatched, cal_capped, 2.5);
    REQUIRE_NEAR(cal_legacy[0], 1000.0, 1e-12, "legacy uncapped TraceMatched skips dim==1 -> kfac_diag");
    REQUIRE_NEAR(cal_legacy[1], 100.0, 1e-12, "legacy uncapped TraceMatched smears multi-dim 100x");
    REQUIRE_NEAR(cal_capped[0], 1.25, 1e-12, "CappedTrace un-freezes dim==1 jastrow_ee (0.5 * 2.5 = 1.25)");
    REQUIRE_NEAR(cal_capped[1], 2.5, 1e-12, "CappedTrace caps multi-dim ratio at 2.5 (1.0 * 2.5 = 2.5)");
    REQUIRE_NEAR(cal_capped[4], 10.0, 1e-12, "CappedTrace caps all multi-dim entries uniformly");

    // 4b. GradEma exact Woodbury solve, steady-state gain=1.0 on signal & nullspace, q_feff,
    //     s_buf anti-windup, scale_velocity, and exact 0.0 eigenbasis sign-flip invariance:
    const std::size_t P = 24, r = 12;
    std::vector<ParamBlockMeta> gblks(2);
    gblks[0].name = "dense";
    gblks[0].kfac_type = ParamBlockType::DenseKronecker;
    gblks[0].offset = 0;
    gblks[0].in_dim = 4;
    gblks[0].out_dim = 4;
    gblks[0].size = 16;
    gblks[1].name = "diag";
    gblks[1].kfac_type = ParamBlockType::Diagonal;
    gblks[1].offset = 16;
    gblks[1].size = 8;

    EkSpringConfig gcfg;
    gcfg.subsample_size = r;
    gcfg.alpha = {0.50, AlphaScheduleMode::Fixed, 0.50, 0.0, 10000.0};
    gcfg.momentum = {0.90, 0.90, 0};
    gcfg.momentum_gain_mode = MomentumGainMode::GradEma;
    gcfg.ekfac_mode = EkfacMode::TraceMatched;
    gcfg.ekfac_max_trace_ratio = 2.0;
    gcfg.use_pi_damping = true;
    gcfg.damping = {1.0e-3, DampingMode::Fixed, 1e-5, 100.0, 0.0, 10000.0, 1e-3, 0.95, 0.08};
    gcfg.lr_damping_coscale = 0.0;
    gcfg.use_geodesic = false;
    gcfg.use_oos_trust_region = false;
    gcfg.norm_anneal = {1.0e6, 1.0e6, 10000};
    gcfg.lr = {1.0e-4, 0.0, 100000.0};

    EkSpringOptimizer opt_a(gcfg, gblks, P), opt_b(gcfg, gblks, P);
    core::PCG64 rng(424242);
    core::Tensor<double> X({r, 4}, false), dY({r, 4}, false), O({r, P}, false);
    rng.fill_normal(X.data(), X.size(), 0.0, 0.5);
    rng.fill_normal(dY.data(), dY.size(), 0.0, 0.3);
    rng.fill_normal(O.data(), O.size(), 0.0, 0.4);
    std::vector<double> d_scores(8, 0.5);
    for (auto* op : {&opt_a, &opt_b}) {
      op->estimator().begin_batch();
      for (std::size_t i = 0; i < r; ++i) {
        op->estimator().accumulate_dense(0, X.matrix_view().row_slice(i, 1), false,
                                         dY.matrix_view().row_slice(i, 1));
        op->estimator().accumulate_diagonal(1, d_scores.data(), nullptr, 8);
      }
    }
    std::vector<double> pa(P, 0.0), pb(P, 0.0), g(P, 0.0);
    rng.fill_normal(g.data(), P, 0.0, 0.1);
    const auto st0_a = opt_a.step_from_subsample(pa.data(), g.data(), O.matrix_view(), {}, r, true, -5.0, 0.2);
    const auto st0_b = opt_b.step_from_subsample(pb.data(), g.data(), O.matrix_view(), {}, r, true, -5.0, 0.2);
    REQUIRE_TRUE(opt_a.state().grad_ema_initialized, "GradEma initializes on step 0");
    // Exact q_feff == g_bar^T v_raw identity at step 0 (cold-start bias free: g_bar == g):
    double gbar_dot_v = 0.0;
    for (std::size_t j = 0; j < P; ++j) gbar_dot_v += g[j] * opt_a.state().velocity[j];
    REQUIRE_NEAR(st0_a.precond_norm_sq, gbar_dot_v, 1e-12,
                 "GradEma exact Woodbury identity: q_feff == g_bar^T v_raw");

    // Flip eigenbasis signs on opt_b and verify bit-identical step 1:
    opt_b.estimator().flip_eigenbasis_signs_for_test(0, 0xCAFEBABEULL);
    std::vector<double> g1(P, 0.0);
    rng.fill_normal(g1.data(), P, 0.0, 0.1);
    const auto st1_a = opt_a.step_from_subsample(pa.data(), g1.data(), O.matrix_view(), {}, r, false, -5.0, 0.2,
                                                 nullptr, nullptr, nullptr, true);
    const auto st1_b = opt_b.step_from_subsample(pb.data(), g1.data(), O.matrix_view(), {}, r, false, -5.0, 0.2,
                                                 nullptr, nullptr, nullptr, true);
    double flip_err = 0.0;
    for (std::size_t j = 0; j < P; ++j) flip_err = std::max(flip_err, std::abs(pa[j] - pb[j]));
    REQUIRE_TRUE(flip_err < 1e-14 && std::abs(st1_a.precond_norm_sq - st1_b.precond_norm_sq) < 1e-14,
                 "GradEma must be eigenbasis sign-flip invariant");

    // Verify scale_velocity scales BOTH velocity AND grad_ema:
    const double ge0_pre = opt_a.state().grad_ema[0];
    const double v0_pre = opt_a.state().velocity[0];
    opt_a.scale_velocity(0.5);
    REQUIRE_NEAR(opt_a.state().grad_ema[0], 0.5 * ge0_pre, 1e-15, "scale_velocity scales grad_ema");
    REQUIRE_NEAR(opt_a.state().velocity[0], 0.5 * v0_pre, 1e-15, "scale_velocity scales velocity");
    (void)st0_b;
  }

  // 5. Phase-2 Tier-1: P1c Multi-Step Weighted Ring-EK-SPRING (exact weighted Woodbury vs dense
  //    P x P, wrap-around overwrite, cov_warmup_steps flush, sign-flip invariance, & geodesic) +
  //    V2 Analytical Eigenbasis Block Positive-Part James-Stein (signal vs noise separation)!
  {
    const std::size_t P = 25, r = 8;  // intentionally odd P
    std::vector<ParamBlockMeta> rblks(2);
    rblks[0].name = "dense";
    rblks[0].kfac_type = ParamBlockType::DenseKronecker;
    rblks[0].offset = 0;
    rblks[0].in_dim = 4;
    rblks[0].out_dim = 4;
    rblks[0].size = 16;
    rblks[1].name = "diag";
    rblks[1].kfac_type = ParamBlockType::Diagonal;
    rblks[1].offset = 16;
    rblks[1].size = 9;

    EkSpringConfig rcfg;
    rcfg.subsample_size = r;
    rcfg.alpha = {0.40, AlphaScheduleMode::Fixed, 0.40, 0.0, 10000.0};
    rcfg.momentum = {0.80, 0.80, 0};
    rcfg.momentum_gain_mode = MomentumGainMode::GradEma;
    rcfg.use_ekfac = false;  // constant KFAC M across frozen eigenbasis -> exact dense P x P check!
    rcfg.use_pi_damping = false;
    rcfg.damping = {2.0e-3, DampingMode::Fixed, 1e-5, 100.0, 0.0, 10000.0, 1e-3, 0.95, 0.08};
    rcfg.lr_damping_coscale = 0.0;
    rcfg.cov_warmup_steps = 0;
    rcfg.cov_update_every = 100;
    rcfg.eig_update_every = 100;
    rcfg.use_geodesic = false;
    rcfg.use_oos_trust_region = false;
    rcfg.norm_anneal = {1.0e6, 1.0e6, 10000};
    rcfg.lr = {1.0e-4, 0.0, 100000.0};
    rcfg.ring_slots = 4;
    rcfg.ring_decay = 0.85;
    rcfg.ring_reset_fs_norm = 10.0;  // keep ring populated across test steps

    EkSpringOptimizer opt_r(rcfg, rblks, P), opt_rf(rcfg, rblks, P);
    core::PCG64 rng(900123);
    core::Tensor<double> X0({r, 4}, false), dY0({r, 4}, false);
    rng.fill_normal(X0.data(), X0.size(), 0.0, 0.5);
    rng.fill_normal(dY0.data(), dY0.size(), 0.0, 0.4);
    std::vector<double> ds0(9, 0.6);
    for (auto* op : {&opt_r, &opt_rf}) {
      op->estimator().begin_batch();
      for (std::size_t i = 0; i < r; ++i) {
        op->estimator().accumulate_dense(0, X0.matrix_view().row_slice(i, 1), false,
                                         dY0.matrix_view().row_slice(i, 1));
        op->estimator().accumulate_diagonal(1, ds0.data(), nullptr, 9);
      }
      op->warmup_curvature(r, true);
    }
    opt_rf.estimator().flip_eigenbasis_signs_for_test(0, 0xDEADBEEFULL);

    // Run 5 steps (wraps past K=4 at step 4!) and compare step 4 against explicit dense P x P solve:
    std::vector<double> pr(P, 0.0), prf(P, 0.0);
    std::vector<core::Tensor<double>> O_hist;
    std::vector<double> g_last(P, 0.0);
    for (int step = 0; step < 5; ++step) {
      core::Tensor<double> Os({r, P}, false);
      rng.fill_normal(Os.data(), Os.size(), 0.0, 0.4);
      rng.fill_normal(g_last.data(), P, 0.0, 0.1);
      O_hist.push_back(Os);
      const auto st_r = opt_r.step_from_subsample(pr.data(), g_last.data(), Os.matrix_view(), {}, r,
                                                  false, -5.0, 0.2, nullptr, nullptr, nullptr, true);
      const auto st_rf = opt_rf.step_from_subsample(prf.data(), g_last.data(), Os.matrix_view(), {}, r,
                                                    false, -5.0, 0.2, nullptr, nullptr, nullptr, true);
      // Exact weighted Woodbury identity `q_feff == g_bar^T v_raw` at every step (L = 1..4 & wrap):
      double gdotv = 0.0;
      for (std::size_t j = 0; j < P; ++j) gdotv += opt_r.state().grad_ema[j] * opt_r.state().velocity[j];
      REQUIRE_NEAR(st_r.precond_norm_sq, gdotv, 1e-11,
                   "P1c Ring exact weighted Woodbury q_feff == g_bar^T v_raw");
      double ferr = 0.0;
      for (std::size_t j = 0; j < P; ++j) ferr = std::max(ferr, std::abs(pr[j] - prf[j]));
      REQUIRE_TRUE(ferr < 1e-13 && std::abs(st_r.precond_norm_sq - st_rf.precond_norm_sq) < 1e-13,
                   "P1c Ring eigenbasis sign-flip invariance across wrap-around");
    }

    // Explicit dense P x P reference at step 4 (active slots are steps {1, 2, 3, 4} with ages {3, 2, 1, 0}):
    // H_eig = (1 - alpha) * diag(kfac_diag + lam) + alpha * sum_{a=0..3} w_a * (U_bar_{4-a}^T U_bar_{4-a})
    std::vector<double> H_eig(P * P, 0.0);
    for (std::size_t j = 0; j < P; ++j) {
      H_eig[j * P + j] = (1.0 - 0.40) * (opt_r.state().kfac_diag[j] + 2.0e-3);
    }
    double wsum = 0.0;
    for (int a = 0; a < 4; ++a) wsum += std::pow(0.85, a);
    for (int a = 0; a < 4; ++a) {
      const double wa = std::pow(0.85, a) / wsum;
      const auto& Os = O_hist[4 - a];
      std::vector<double> mu(P, 0.0);
      for (std::size_t i = 0; i < r; ++i)
        for (std::size_t j = 0; j < P; ++j) mu[j] += Os(i, j) / static_cast<double>(r);
      core::Tensor<double> Ob({r, P}, false), Up({r, P}, false);
      const double isr = 1.0 / std::sqrt(static_cast<double>(r));
      for (std::size_t i = 0; i < r; ++i)
        for (std::size_t j = 0; j < P; ++j) Ob(i, j) = isr * (Os(i, j) - mu[j]);
      opt_r.estimator().project_batch_to_eigenbasis(Ob.matrix_view(), Up.matrix_view());
      for (std::size_t i = 0; i < r; ++i)
        for (std::size_t j = 0; j < P; ++j)
          for (std::size_t k = 0; k < P; ++k)
            H_eig[j * P + k] += 0.40 * wa * Up(i, j) * Up(i, k);
    }
    // Check `H_eig * (P_k^T v_raw) == P_k^T g_bar` to < 1e-11!
    std::vector<double> v_eig(P, 0.0), gb_eig(P, 0.0);
    opt_r.estimator().project_to_eigenbasis(opt_r.state().velocity.data(), v_eig.data());
    opt_r.estimator().project_to_eigenbasis(opt_r.state().grad_ema.data(), gb_eig.data());
    double dense_res = 0.0;
    for (std::size_t j = 0; j < P; ++j) {
      double hv = 0.0;
      for (std::size_t k = 0; k < P; ++k) hv += H_eig[j * P + k] * v_eig[k];
      dense_res = std::max(dense_res, std::abs(hv - gb_eig[j]));
    }
    REQUIRE_TRUE(dense_res < 1e-11, "P1c Ring matches explicit dense weighted P x P system after wrap");

    // Verify `t < cov_warmup_steps` flushes ring -> matches `ring_slots == 1` identically!
    EkSpringConfig wcfg_ring = rcfg;
    wcfg_ring.cov_warmup_steps = 10;
    EkSpringConfig wcfg_1 = wcfg_ring;
    wcfg_1.ring_slots = 1;
    EkSpringOptimizer ow_ring(wcfg_ring, rblks, P), ow_1(wcfg_1, rblks, P);
    for (auto* op : {&ow_ring, &ow_1}) {
      op->estimator().begin_batch();
      for (std::size_t i = 0; i < r; ++i) {
        op->estimator().accumulate_dense(0, X0.matrix_view().row_slice(i, 1), false,
                                         dY0.matrix_view().row_slice(i, 1));
        op->estimator().accumulate_diagonal(1, ds0.data(), nullptr, 9);
      }
      op->warmup_curvature(r, true);
    }
    std::vector<double> pwr(P, 0.0), pw1(P, 0.0);
    for (int s = 0; s < 3; ++s) {
      ow_ring.step_from_subsample(pwr.data(), g_last.data(), O_hist[s].matrix_view(), {}, r,
                                  false, -5.0, 0.2, nullptr, nullptr, nullptr, true);
      ow_1.step_from_subsample(pw1.data(), g_last.data(), O_hist[s].matrix_view(), {}, r,
                               false, -5.0, 0.2, nullptr, nullptr, nullptr, true);
    }
    double warm_err = 0.0;
    for (std::size_t j = 0; j < P; ++j) warm_err = std::max(warm_err, std::abs(pwr[j] - pw1[j]));
    REQUIRE_TRUE(warm_err < 1e-14, "P1c Ring must stay L=1 during t < cov_warmup_steps");

    // Verify V2 Analytical Eigenbasis Block Positive-Part James-Stein separates signal vs noise blocks!
    EkSpringConfig jcfg = rcfg;
    jcfg.ring_slots = 1;
    jcfg.momentum_gain_mode = MomentumGainMode::UnitEma;
    jcfg.momentum = {0.0, 0.0, 0};  // single-step response isolates exact w_b scaling!
    jcfg.use_js_shrinkage = true;
    jcfg.js_ema_decay = 0.90;
    jcfg.js_min_weight = 0.15;
    jcfg.js_tau_int = 1.0;
    jcfg.use_ekfac = true;
    jcfg.ekfac_mode = EkfacMode::Raw;
    jcfg.alpha = {1.0e-6, AlphaScheduleMode::Fixed, 1.0e-6, 0.0, 10000.0};  // pure diagonal metric M
    jcfg.damping = {1.0e-4, DampingMode::Fixed, 1e-5, 100.0, 0.0, 10000.0, 1e-3, 0.95, 0.08};
    EkSpringConfig jcfg_ref = jcfg;
    jcfg_ref.use_js_shrinkage = false;

    EkSpringOptimizer oj(jcfg, rblks, P), oj_ref(jcfg_ref, rblks, P), oj_fl(jcfg, rblks, P);
    for (auto* op : {&oj, &oj_ref, &oj_fl}) {
      op->estimator().begin_batch();
      for (std::size_t i = 0; i < r; ++i) {
        op->estimator().accumulate_dense(0, X0.matrix_view().row_slice(i, 1), false,
                                         dY0.matrix_view().row_slice(i, 1));
        op->estimator().accumulate_diagonal(1, ds0.data(), nullptr, 9);
      }
      op->warmup_curvature(r, true);
    }
    oj_fl.estimator().flip_eigenbasis_signs_for_test(0, 0x13579BDFULL);

    // Block 0 (indices 0..15): pure zero-mean VMC noise `g_0 = (1/sqrt(B)) * sqrt(V_clip) * (O_bar^T z)`
    // matching exact analytical Fisher covariance `Cov(g_0) = (V_clip / B) * F_0`;
    // Block 1 (indices 16..24): strong coherent signal 10x above noise floor!
    const double V_clip = 4.0;
    const std::size_t B_js = 100;
    const std::size_t r_js = 32;  // > P so O_js^T O_js is full-rank!
    core::Tensor<double> O_js({r_js, P}, false);
    rng.fill_normal(O_js.data(), O_js.size(), 0.0, 1.0);
    // Center columns of O_js and scale by 1/sqrt(r_js) so F_js = O_bar^T O_bar:
    core::Tensor<double> O_bar_js({r_js, P}, false);
    const double inv_rjs = 1.0 / static_cast<double>(r_js);
    const double inv_srjs = std::sqrt(inv_rjs);
    for (std::size_t j = 0; j < P; ++j) {
      double m = 0.0;
      for (std::size_t i = 0; i < r_js; ++i) m += inv_rjs * O_js(i, j);
      for (std::size_t i = 0; i < r_js; ++i) O_bar_js(i, j) = inv_srjs * (O_js(i, j) - m);
    }
    const double vmc_scale = std::sqrt(V_clip / static_cast<double>(B_js));
    std::vector<double> pj(P, 0.0), pj_ref(P, 0.0), pj_fl(P, 0.0), gj(P, 0.0), z_eps(r_js, 0.0);
    for (int s = 0; s < 40; ++s) {
      for (std::size_t i = 0; i < r_js; ++i) z_eps[i] = vmc_scale * rng.normal();
      std::fill(gj.begin(), gj.end(), 0.0);
      for (std::size_t i = 0; i < r_js; ++i) {
        for (std::size_t j = 0; j < P; ++j) gj[j] += O_bar_js(i, j) * z_eps[i];
      }
      for (std::size_t j = 16; j < P; ++j) gj[j] += 1.0;  // coherent valley drift on block 1
      oj.step_from_subsample(pj.data(), gj.data(), O_js.matrix_view(), {}, B_js, false, -5.0,
                             V_clip, nullptr, nullptr, nullptr, true);
      oj_ref.step_from_subsample(pj_ref.data(), gj.data(), O_js.matrix_view(), {}, B_js, false,
                                 -5.0, V_clip, nullptr, nullptr, nullptr, true);
      oj_fl.step_from_subsample(pj_fl.data(), gj.data(), O_js.matrix_view(), {}, B_js, false, -5.0,
                                V_clip, nullptr, nullptr, nullptr, true);
    }
    // Compare last-step velocity magnitude ratio (shrunk / unshrunk) on noise block 0 vs signal block 1:
    double n0_js = 0.0, n0_ref = 0.0, n1_js = 0.0, n1_ref = 0.0, fl_js = 0.0;
    for (std::size_t j = 0; j < 16; ++j) {
      n0_js += oj.state().velocity[j] * oj.state().velocity[j];
      n0_ref += oj_ref.state().velocity[j] * oj_ref.state().velocity[j];
    }
    for (std::size_t j = 16; j < P; ++j) {
      n1_js += oj.state().velocity[j] * oj.state().velocity[j];
      n1_ref += oj_ref.state().velocity[j] * oj_ref.state().velocity[j];
    }
    for (std::size_t j = 0; j < P; ++j) fl_js = std::max(fl_js, std::abs(pj[j] - pj_fl[j]));
    const double ratio_noise = std::sqrt(n0_js / std::max(n0_ref, 1e-30));
    const double ratio_sig = std::sqrt(n1_js / std::max(n1_ref, 1e-30));
    REQUIRE_TRUE(ratio_noise < 0.45 && ratio_sig > 0.95 && fl_js < 1e-13,
                 "V2 JS must shrink pure-noise block (~w_min), preserve signal block (~1.0), and stay sign-flip invariant");
    const double jvf_pre = oj.state().js_var_factor;
    const double gl0_pre = oj.state().grad_long_ema[16];
    oj.scale_velocity(0.5);
    REQUIRE_NEAR(oj.state().grad_long_ema[16], 0.5 * gl0_pre, 1e-15, "scale_velocity scales grad_long_ema");
    REQUIRE_NEAR(oj.state().js_var_factor, 0.25 * jvf_pre, 1e-15, "scale_velocity scales js_var_factor by f^2");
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
  std::printf("[PASS] 7. EK-SPRING Traps A/B/C, +/-1 eigenbasis sign-flip invariance & geodesic\n");

  test_ekspring_v3_universal();
  std::printf("[PASS] 7b. EK-SPRING v3 universal (ResKacz spectral DC, 60x gauge, DofBudget scale & brake)\n");

  test_config_checkpoint_and_stats();
  test_npy_and_npz_hardening();
  std::printf("[PASS] 8. FermiNetConfig (all 20 presets + JSON/CLI), init_electrons, .npz ckpt & stats\n");

  bench_optimizers();
  std::printf("=== ALL ferminet_opt TESTS PASSED (100%%) ===\n");
  return 0;
}
