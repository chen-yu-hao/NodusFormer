#include <algorithm>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include "ferminet/core/arena.hpp"
#include "ferminet/core/linalg.hpp"
#include "ferminet/core/parallel.hpp"
#include "ferminet/core/rng.hpp"
#include "ferminet/core/tensor.hpp"
#include "ferminet/net/net.hpp"
#include "ferminet/net/spinor.hpp"

#ifndef FERMINET_GOLDEN_DATA_DIR
#define FERMINET_GOLDEN_DATA_DIR "../tests/golden/data"
#endif

namespace {

using namespace ferminet;
using namespace ferminet::net;

int g_failures = 0;

void check_true(bool cond, const char* expr, const char* file, int line, const std::string& msg = "") {
  if (!cond) {
    std::fprintf(stderr, "[FAIL] %s:%d: %s %s\n", file, line, expr, msg.c_str());
    ++g_failures;
  }
}

double scaled_error(double actual, double expected) {
  if (std::isnan(actual) || std::isnan(expected)) {
    return std::numeric_limits<double>::infinity();
  }
  const double abs_err = std::abs(actual - expected);
  const double scale = std::max(1.0, std::max(std::abs(actual), std::abs(expected)));
  return std::min(abs_err, abs_err / scale);
}

void check_close(double actual,
                 double expected,
                 double tol,
                 const char* label,
                 const char* file,
                 int line) {
  const double err = scaled_error(actual, expected);
  if (!(err <= tol)) {
    std::fprintf(stderr,
                 "[FAIL] %s:%d (%s): actual=%.15e expected=%.15e abs_err=%.3e scaled_err=%.3e (tol=%.1e)\n",
                 file, line, label, actual, expected, std::abs(actual - expected), err, tol);
    ++g_failures;
  }
}

#define CHECK_TRUE(cond) check_true((cond), #cond, __FILE__, __LINE__)
#define CHECK_CLOSE(act, exp, tol, label) check_close((act), (exp), (tol), (label), __FILE__, __LINE__)

inline double unwrap_phase_diff(double dphi) noexcept {
  return std::atan2(std::sin(dphi), std::cos(dphi));
}

// -----------------------------------------------------------------------------
// Golden Binary & Index Reader (`*.idx` + `*.bin`)
// -----------------------------------------------------------------------------

struct GoldenTensorInfo {
  std::size_t offset = 0;
  std::size_t count = 0;
  std::vector<std::size_t> shape;
};

struct GoldenBundle {
  std::string case_name;
  std::vector<double> data;
  std::unordered_map<std::string, GoldenTensorInfo> index;

  static GoldenBundle load(const std::string& dir, const std::string& name) {
    GoldenBundle b;
    b.case_name = name;

    const std::string idx_path = dir + "/" + name + ".idx";
    std::ifstream idx_in(idx_path);
    if (!idx_in) {
      throw std::runtime_error("Cannot open golden index file: " + idx_path);
    }
    std::string line;
    std::size_t max_end = 0;
    while (std::getline(idx_in, line)) {
      if (line.empty()) continue;
      std::istringstream iss(line);
      std::string tname;
      GoldenTensorInfo info;
      std::size_t ndim = 0;
      iss >> tname >> info.offset >> info.count >> ndim;
      info.shape.resize(ndim);
      for (std::size_t d = 0; d < ndim; ++d) {
        iss >> info.shape[d];
      }
      max_end = std::max(max_end, info.offset + info.count);
      b.index.emplace(std::move(tname), std::move(info));
    }

    const std::string bin_path = dir + "/" + name + ".bin";
    std::ifstream bin_in(bin_path, std::ios::binary | std::ios::ate);
    if (!bin_in) {
      throw std::runtime_error("Cannot open golden binary file: " + bin_path);
    }
    const std::streamsize nbytes = bin_in.tellg();
    if (nbytes < 0 || (static_cast<std::size_t>(nbytes) % sizeof(double)) != 0) {
      throw std::runtime_error("Invalid golden binary byte size: " + bin_path);
    }
    const std::size_t ndoubles = static_cast<std::size_t>(nbytes) / sizeof(double);
    if (ndoubles < max_end) {
      throw std::runtime_error("Golden binary truncated: " + bin_path);
    }
    b.data.resize(ndoubles);
    bin_in.seekg(0, std::ios::beg);
    bin_in.read(reinterpret_cast<char*>(b.data.data()), nbytes);
    return b;
  }

  const GoldenTensorInfo& info(const std::string& name) const {
    auto it = index.find(name);
    if (it == index.end()) {
      throw std::runtime_error("Missing tensor '" + name + "' in golden case '" + case_name + "'");
    }
    return it->second;
  }

  const double* ptr(const std::string& name) const {
    return data.data() + info(name).offset;
  }
};

struct GoldenParitySummary {
  std::string name;
  double max_orb_err = 0.0;
  double max_psi_err = 0.0;
  double max_grad_r_err = 0.0;
  double max_lap_r_err = 0.0;
  double max_grad_theta_err = 0.0;
};

SystemSpec make_system_from_golden(const GoldenBundle& b, int n_alpha, int n_beta) {
  const auto& a_info = b.info("atoms");
  const auto& c_info = b.info("charges");
  const std::size_t na = c_info.count;
  CHECK_TRUE(a_info.count == 3 * na);

  const double* a_ptr = b.ptr("atoms");
  const double* c_ptr = b.ptr("charges");

  SystemSpec sys;
  sys.nspins = {n_alpha, n_beta};
  sys.ndim = 3;
  for (std::size_t i = 0; i < na; ++i) {
    const int z = static_cast<int>(std::llround(c_ptr[i]));
    sys.atoms.emplace_back("X", z,
                           std::array<double, 3>{a_ptr[3 * i + 0], a_ptr[3 * i + 1], a_ptr[3 * i + 2]},
                           c_ptr[i], 0);
  }
  return sys;
}

template <typename WavefnT>
GoldenParitySummary verify_golden_wavefunction_case(const GoldenBundle& b,
                                                    WavefnT& wf,
                                                    double tol = 1e-10) {
  GoldenParitySummary rep;
  rep.name = b.case_name;

  const auto& pf_info = b.info("param_flat");
  CHECK_TRUE(wf.num_params() == pf_info.count);
  wf.set_params(b.ptr("param_flat"));

  // Check roundtrip get_params:
  std::vector<double> roundtrip(wf.num_params(), 0.0);
  wf.get_params(roundtrip.data());
  for (std::size_t p = 0; p < wf.num_params(); ++p) {
    CHECK_CLOSE(roundtrip[p], b.ptr("param_flat")[p], 1e-15, "get_params_roundtrip");
  }

  const auto& pos_info = b.info("positions");
  const std::size_t batch = pos_info.shape[0];
  const std::size_t D = pos_info.shape[1];
  const std::size_t ne = wf.system().num_electrons();
  CHECK_TRUE(D == 3 * ne);

  const double* pos_all = b.ptr("positions");
  const double* ref_sign = b.ptr("sign");
  const double* ref_log = b.ptr("log_psi");
  const double* ref_grad_r = b.ptr("grad_r_log_psi");
  const double* ref_lap_r = b.ptr("lap_r_log_psi");
  const double* ref_grad_theta = b.ptr("grad_params_log_psi_flat");

  core::Arena arena(16ULL * 1024ULL * 1024ULL);
  std::vector<double> grad_r(D, 0.0);
  std::vector<double> grad_theta(wf.num_params(), 0.0);

  for (std::size_t w = 0; w < batch; ++w) {
    core::ArenaScope scope(arena);
    core::ConstMatrixView R_w(pos_all + w * D, ne, 3, 3);

    // 1. Orbitals parity:
    const auto orbs = wf.eval_orbitals(R_w, arena);
    for (std::size_t c = 0; c < orbs.size(); ++c) {
      const std::string key = "orbitals_" + std::to_string(c);
      const auto& o_info = b.info(key);
      const std::size_t per_w = o_info.count / batch;
      CHECK_TRUE(orbs[c].size() == per_w);
      const double* ref_o = b.ptr(key) + w * per_w;
      for (std::size_t idx = 0; idx < per_w; ++idx) {
        const double err = scaled_error(orbs[c].data()[idx], ref_o[idx]);
        rep.max_orb_err = std::max(rep.max_orb_err, err);
        CHECK_CLOSE(orbs[c].data()[idx], ref_o[idx], tol, (b.case_name + ":" + key).c_str());
      }
    }

    // 2. Primal eval_log_psi parity:
    const PsiVal p_val = wf.eval_log_psi(R_w, arena);
    CHECK_CLOSE(p_val.sign_or_phase, ref_sign[w], tol, (b.case_name + ":primal_sign").c_str());
    CHECK_CLOSE(p_val.log_abs, ref_log[w], tol, (b.case_name + ":primal_log_psi").c_str());
    rep.max_psi_err = std::max(rep.max_psi_err, scaled_error(p_val.log_abs, ref_log[w]));

    // 3. Analytical Forward-Laplacian eval_jet parity:
    std::fill(grad_r.begin(), grad_r.end(), 0.0);
    const JetEvalResult jet = wf.eval_jet(R_w, grad_r.data(), nullptr, arena, nullptr);
    CHECK_CLOSE(jet.psi.sign_or_phase, ref_sign[w], tol, (b.case_name + ":jet_sign").c_str());
    CHECK_CLOSE(jet.psi.log_abs, ref_log[w], tol, (b.case_name + ":jet_log_psi").c_str());
    rep.max_psi_err = std::max(rep.max_psi_err, scaled_error(jet.psi.log_abs, ref_log[w]));

    for (std::size_t d = 0; d < D; ++d) {
      const double err = scaled_error(grad_r[d], ref_grad_r[w * D + d]);
      rep.max_grad_r_err = std::max(rep.max_grad_r_err, err);
      CHECK_CLOSE(grad_r[d], ref_grad_r[w * D + d], tol, (b.case_name + ":grad_r").c_str());
    }
    const double lap_err = scaled_error(jet.lap_log_abs, ref_lap_r[w]);
    rep.max_lap_r_err = std::max(rep.max_lap_r_err, lap_err);
    CHECK_CLOSE(jet.lap_log_abs, ref_lap_r[w], tol, (b.case_name + ":lap_r").c_str());

    // 4. Analytical reverse-mode eval_param_grad parity:
    std::fill(grad_theta.begin(), grad_theta.end(), 0.0);
    const PsiVal pg_val = wf.eval_param_grad(R_w, grad_theta.data(), nullptr, arena, nullptr);
    CHECK_CLOSE(pg_val.sign_or_phase, ref_sign[w], tol, (b.case_name + ":vjp_sign").c_str());
    CHECK_CLOSE(pg_val.log_abs, ref_log[w], tol, (b.case_name + ":vjp_log_psi").c_str());

    const std::size_t P = wf.num_params();
    const double* ref_gt_w = ref_grad_theta + w * P;
    for (std::size_t p = 0; p < P; ++p) {
      const double err = scaled_error(grad_theta[p], ref_gt_w[p]);
      rep.max_grad_theta_err = std::max(rep.max_grad_theta_err, err);
      CHECK_CLOSE(grad_theta[p], ref_gt_w[p], tol, (b.case_name + ":grad_theta").c_str());
    }
  }

  std::printf("  [PASS] Golden %-26s | orb=%.2e  psi=%.2e  grad_r=%.2e  lap_r=%.2e  grad_th=%.2e\n",
              b.case_name.c_str(), rep.max_orb_err, rep.max_psi_err,
              rep.max_grad_r_err, rep.max_lap_r_err, rep.max_grad_theta_err);
  return rep;
}

// -----------------------------------------------------------------------------
// High-Order Central Finite-Difference Verifier (`< 1e-10` on Euclidean,
// Anisotropic `metric_chol_LT`, Complex Phase, Multi-State, and `eval_param_grad`)
// -----------------------------------------------------------------------------

void verify_wavefunction_fd(Wavefunction& wf,
                            core::ConstMatrixView R_in,
                            const char* label,
                            bool test_metric_chol = true,
                            double tol = 1e-10) {
  core::Arena arena(32ULL * 1024ULL * 1024ULL);
  const std::size_t ns = wf.num_states();
  const std::size_t D = wf.system().coord_dim();
  const std::size_t ne_total = D / 3;
  const std::size_t P = wf.num_params();
  const bool cplx = wf.is_complex();

  core::Tensor<double> R_base({ne_total, 3}, false);
  std::memcpy(R_base.data(), R_in.data(), D * sizeof(double));

  auto run_jet_fd_pass = [&](const double* metric_LT, const char* sublabel) {
    std::vector<JetEvalResult> jets(ns);
    core::Tensor<double> gre({ns, D}, true);
    core::Tensor<double> gim({ns, D}, true);
    wf.eval_states_jet(R_base.matrix_view(), jets.data(),
                       gre.matrix_view(),
                       cplx ? gim.matrix_view() : core::MatrixView<double>{},
                       arena, metric_LT);

    std::vector<PsiVal> base_states(ns);
    wf.eval_states_log_psi(R_base.matrix_view(), base_states.data(), arena);
    for (std::size_t s = 0; s < ns; ++s) {
      CHECK_CLOSE(jets[s].psi.log_abs, base_states[s].log_abs, tol, sublabel);
      if (cplx) {
        CHECK_CLOSE(unwrap_phase_diff(jets[s].psi.sign_or_phase - base_states[s].sign_or_phase),
                    0.0, tol, sublabel);
      } else {
        CHECK_CLOSE(jets[s].psi.sign_or_phase, base_states[s].sign_or_phase, tol, sublabel);
      }
    }

    // 1. Verify analytical gradient `gre` / `gim` against 5-point O(h^4) central FD of `eval_states_log_psi`,
    //    and verify analytical Laplacian `lap_log_abs` / `lap_phase` against 5-point O(h^4) divergence
    //    `sum_d d(g_d)/dy_d` along auxiliary coordinates `R_e(y) = R_e0 + L_e y_e` (`< 1e-11` roundoff + truncation!).
    // 7-point O(h^6) central first-derivative stencil at h = 2e-4:
    //   roundoff ~ eps / (2e-4) ~ 1e-12, truncation ~ (2e-4)^6 / 140 ~ 5e-25!
    constexpr double h = 5.0e-4;
    constexpr int kS6[6] = {-3, -2, -1, 1, 2, 3};
    constexpr double kC6[6] = {-1.0 / 60.0, 3.0 / 20.0, -0.75, 0.75, -3.0 / 20.0, 1.0 / 60.0};

    std::vector<double> fd_lap_re(ns, 0.0);
    std::vector<double> fd_lap_im(ns, 0.0);
    core::Tensor<double> R_pert({ne_total, 3}, false);
    std::vector<JetEvalResult> pert_jets(ns);
    core::Tensor<double> pert_gre({ns, D}, true);
    core::Tensor<double> pert_gim({ns, D}, true);

    for (std::size_t e = 0; e < ne_total; ++e) {
      const double* Le = (metric_LT != nullptr) ? (metric_LT + 9 * e) : nullptr;
      for (std::size_t a = 0; a < 3; ++a) {
        const std::size_t d = 3 * e + a;
        std::vector<double> f_re(6 * ns, 0.0);
        std::vector<double> f_im(6 * ns, 0.0);
        std::vector<double> gd_re(6 * ns, 0.0);
        std::vector<double> gd_im(6 * ns, 0.0);

        for (int k = 0; k < 6; ++k) {
          const double step = static_cast<double>(kS6[k]) * h;
          std::memcpy(R_pert.data(), R_base.data(), D * sizeof(double));
          if (Le == nullptr) {
            R_pert(e, a) += step;
          } else {
            R_pert(e, 0) += Le[0 * 3 + a] * step;
            R_pert(e, 1) += Le[1 * 3 + a] * step;
            R_pert(e, 2) += Le[2 * 3 + a] * step;
          }
          core::ArenaScope step_scope(arena);
          wf.eval_states_jet(R_pert.matrix_view(), pert_jets.data(),
                             pert_gre.matrix_view(),
                             cplx ? pert_gim.matrix_view() : core::MatrixView<double>{},
                             arena, metric_LT);
          for (std::size_t s = 0; s < ns; ++s) {
            f_re[k * ns + s] = pert_jets[s].psi.log_abs;
            gd_re[k * ns + s] = pert_gre(s, d);
            if (cplx) {
              f_im[k * ns + s] =
                  unwrap_phase_diff(pert_jets[s].psi.sign_or_phase - base_states[s].sign_or_phase);
              gd_im[k * ns + s] = pert_gim(s, d);
            }
          }
        }

        for (std::size_t s = 0; s < ns; ++s) {
          double g1_re = 0.0;
          double d2_re = 0.0;
          double g1_im = 0.0;
          double d2_im = 0.0;
          for (int k = 0; k < 6; ++k) {
            g1_re += kC6[k] * f_re[k * ns + s];
            d2_re += kC6[k] * gd_re[k * ns + s];
            if (cplx) {
              g1_im += kC6[k] * f_im[k * ns + s];
              d2_im += kC6[k] * gd_im[k * ns + s];
            }
          }
          g1_re /= h;
          d2_re /= h;
          CHECK_CLOSE(gre(s, d), g1_re, tol, sublabel);
          fd_lap_re[s] += d2_re;

          if (cplx) {
            g1_im /= h;
            d2_im /= h;
            CHECK_CLOSE(gim(s, d), g1_im, tol, sublabel);
            fd_lap_im[s] += d2_im;
          }
        }
      }
    }

    for (std::size_t s = 0; s < ns; ++s) {
      CHECK_CLOSE(jets[s].lap_log_abs, fd_lap_re[s], tol, sublabel);
      if (cplx) {
        CHECK_CLOSE(jets[s].lap_phase, fd_lap_im[s], tol, sublabel);
      }
    }
  };

  const std::string euclid_lbl = std::string(label) + ":euclid_jet";
  run_jet_fd_pass(nullptr, euclid_lbl.c_str());

  if (test_metric_chol) {
    // Build smooth, anisotropic, non-diagonal per-electron lower-triangular Cholesky factors L_e:
    core::PCG64 rng(0x517CC1B727220A95ULL);
    std::vector<double> L_chol(9 * ne_total, 0.0);
    for (std::size_t e = 0; e < ne_total; ++e) {
      double* Le = L_chol.data() + 9 * e;
      Le[0] = 0.85 + 0.3 * rng.uniform_01();
      Le[3] = 0.22 * (2.0 * rng.uniform_01() - 1.0);
      Le[4] = 0.90 + 0.3 * rng.uniform_01();
      Le[6] = 0.18 * (2.0 * rng.uniform_01() - 1.0);
      Le[7] = 0.25 * (2.0 * rng.uniform_01() - 1.0);
      Le[8] = 0.80 + 0.35 * rng.uniform_01();
    }
    const std::string metric_lbl = std::string(label) + ":metric_chol_jet";
    run_jet_fd_pass(L_chol.data(), metric_lbl.c_str());
  }

  // Parameter gradient 5-point O(h^4) central FD:
  if (P > 0) {
    std::vector<PsiVal> states_vjp(ns);
    core::Tensor<double> dre({ns, P}, true);
    core::Tensor<double> dim({ns, P}, true);
    wf.eval_states_param_grad(R_base.matrix_view(), states_vjp.data(),
                              dre.matrix_view(),
                              cplx ? dim.matrix_view() : core::MatrixView<double>{},
                              arena, nullptr);

    std::vector<double> theta_orig(P, 0.0);
    wf.get_params(theta_orig.data());
    std::vector<double> theta_pert = theta_orig;

    // Sample up to 96 parameters evenly across all blocks (including first/last of every block)
    // when P is large, or 100% of parameters when P <= 128:
    std::vector<std::size_t> param_indices;
    if (P <= 128) {
      param_indices.resize(P);
      for (std::size_t p = 0; p < P; ++p) param_indices[p] = p;
    } else {
      for (const auto& blk : wf.param_blocks()) {
        if (blk.has_bias && blk.in_dim > 0 && blk.out_dim > 0) {
          param_indices.push_back(blk.bias_offset);
          param_indices.push_back(blk.bias_offset + blk.out_dim - 1);
          param_indices.push_back(blk.offset);
          param_indices.push_back(blk.offset + blk.in_dim * blk.out_dim - 1);
        } else if (blk.size > 0) {
          param_indices.push_back(blk.offset);
          param_indices.push_back(blk.offset + blk.size - 1);
        }
      }
      const std::size_t stride = std::max<std::size_t>(1, P / 64);
      for (std::size_t p = 0; p < P; p += stride) param_indices.push_back(p);
      std::sort(param_indices.begin(), param_indices.end());
      param_indices.erase(std::unique(param_indices.begin(), param_indices.end()),
                          param_indices.end());
    }

    constexpr double hp = 8.0e-4;
    constexpr int kSp[6] = {-3, -2, -1, 1, 2, 3};
    constexpr double kCp[6] = {-1.0 / 60.0, 3.0 / 20.0, -0.75, 0.75, -3.0 / 20.0, 1.0 / 60.0};
    std::vector<PsiVal> pert_s(ns);
    const std::string p_lbl = std::string(label) + ":param_grad";

    for (std::size_t p : param_indices) {
      std::vector<double> vals_re(6 * ns, 0.0);
      std::vector<double> vals_im(6 * ns, 0.0);
      for (int k = 0; k < 6; ++k) {
        theta_pert[p] = theta_orig[p] + static_cast<double>(kSp[k]) * hp;
        wf.set_params(theta_pert.data());
        core::ArenaScope step_scope(arena);
        wf.eval_states_log_psi(R_base.matrix_view(), pert_s.data(), arena);
        for (std::size_t s = 0; s < ns; ++s) {
          vals_re[k * ns + s] = pert_s[s].log_abs;
          if (cplx) {
            vals_im[k * ns + s] =
                unwrap_phase_diff(pert_s[s].sign_or_phase - states_vjp[s].sign_or_phase);
          }
        }
      }
      theta_pert[p] = theta_orig[p];
      for (std::size_t s = 0; s < ns; ++s) {
        double fd_re = 0.0;
        double fd_im = 0.0;
        for (int k = 0; k < 6; ++k) {
          fd_re += kCp[k] * vals_re[k * ns + s];
          if (cplx) fd_im += kCp[k] * vals_im[k * ns + s];
        }
        fd_re /= hp;
        CHECK_CLOSE(dre(s, p), fd_re, tol, p_lbl.c_str());
        if (cplx) {
          fd_im /= hp;
          CHECK_CLOSE(dim(s, p), fd_im, tol, p_lbl.c_str());
        }
      }
    }
    wf.set_params(theta_orig.data());
  }
}

core::Tensor<double> random_positions(std::size_t ne, std::uint64_t seed) {
  core::PCG64 rng(seed);
  core::Tensor<double> R({ne, 3}, false);
  for (std::size_t i = 0; i < ne; ++i) {
    for (std::size_t a = 0; a < 3; ++a) {
      R(i, a) = 0.75 * rng.normal() + 0.15 * static_cast<double>(i + 1) * (a == 2 ? 1.0 : -0.4);
    }
  }
  return R;
}

// -----------------------------------------------------------------------------
// Mock KFAC Accumulator for Curvature Hook Verification
// -----------------------------------------------------------------------------

class MockKfacAccumulator final : public KfacBlockAccumulator {
 public:
  explicit MockKfacAccumulator(std::size_t n_blocks)
      : dense_calls(n_blocks, 0), qmc_calls(n_blocks, 0), diag_calls(n_blocks, 0) {}

  void accumulate_dense(std::size_t block_idx,
                        core::ConstMatrixView X,
                        bool has_bias,
                        core::ConstMatrixView dY_re,
                        core::ConstMatrixView dY_im = {}) override {
    (void)has_bias;
    CHECK_TRUE(block_idx < dense_calls.size());
    CHECK_TRUE(X.rows() == dY_re.rows() && X.rows() > 0);
    if (!dY_im.empty()) {
      CHECK_TRUE(dY_im.rows() == dY_re.rows() && dY_im.cols() == dY_re.cols());
    }
    dense_calls[block_idx] += 1;
  }

  void accumulate_qmc_blocked_dense(std::size_t block_idx,
                                    std::size_t atom_idx,
                                    core::ConstMatrixView ae_atom,
                                    core::ConstMatrixView dY_re,
                                    core::ConstMatrixView dY_im = {}) override {
    (void)atom_idx;
    CHECK_TRUE(block_idx < qmc_calls.size());
    CHECK_TRUE(ae_atom.cols() == 3 && ae_atom.rows() == dY_re.rows());
    if (!dY_im.empty()) {
      CHECK_TRUE(dY_im.rows() == dY_re.rows() && dY_im.cols() == dY_re.cols());
    }
    qmc_calls[block_idx] += 1;
  }

  void accumulate_diagonal(std::size_t block_idx,
                           const double* dparam_re,
                           const double* dparam_im,
                           std::size_t n) override {
    (void)dparam_im;
    CHECK_TRUE(block_idx < diag_calls.size());
    CHECK_TRUE(dparam_re != nullptr && n > 0);
    diag_calls[block_idx] += 1;
  }

  std::vector<int> dense_calls;
  std::vector<int> qmc_calls;
  std::vector<int> diag_calls;
};

// -----------------------------------------------------------------------------
// Suite 1: All 6 JAX Float64 Golden Cases
// -----------------------------------------------------------------------------

void run_golden_parity_tests(const std::string& golden_dir) {
  std::printf("\n=== [1/5] JAX Float64 Golden Parity Suite (dir=%s) ===\n", golden_dir.c_str());

  // 1. ferminet_iso_jastrow
  {
    const auto b = GoldenBundle::load(golden_dir, "ferminet_iso_jastrow");
    const SystemSpec sys = make_system_from_golden(b, 2, 2);
    FermiNetConfig opts;
    opts.hidden_dims = {{16, 8}, {16, 8}};
    opts.determinants = 4;
    opts.full_det = true;
    opts.bias_orbitals = true;
    opts.use_last_layer = false;
    opts.separate_spin_channels = false;
    opts.feature_layer.rescale_inputs = false;
    opts.envelope.kind = EnvelopeKind::kIsotropic;
    opts.jastrow = JastrowKind::kSimpleEE;
    FermiNetWavefunction wf(sys, opts, 1ULL);
    verify_golden_wavefunction_case(b, wf, 1e-10);
  }

  // 2. ferminet_full_env_jastrow
  {
    const auto b = GoldenBundle::load(golden_dir, "ferminet_full_env_jastrow");
    const SystemSpec sys = make_system_from_golden(b, 3, 2);
    FermiNetConfig opts;
    opts.hidden_dims = {{16, 8}, {16, 8}};
    opts.determinants = 4;
    opts.full_det = true;
    opts.bias_orbitals = false;
    opts.use_last_layer = true;
    opts.separate_spin_channels = false;
    opts.feature_layer.rescale_inputs = false;
    opts.envelope.kind = EnvelopeKind::kFull;
    opts.jastrow = JastrowKind::kSimpleEE;
    FermiNetWavefunction wf(sys, opts, 2ULL);
    verify_golden_wavefunction_case(b, wf, 1e-10);
  }

  // 3. ferminet_block_det
  {
    const auto b = GoldenBundle::load(golden_dir, "ferminet_block_det");
    const SystemSpec sys = make_system_from_golden(b, 3, 2);
    FermiNetConfig opts;
    opts.hidden_dims = {{16, 8}, {16, 8}};
    opts.determinants = 4;
    opts.full_det = false;
    opts.bias_orbitals = false;
    opts.use_last_layer = false;
    opts.separate_spin_channels = true;
    opts.feature_layer.rescale_inputs = false;
    opts.envelope.kind = EnvelopeKind::kIsotropic;
    opts.jastrow = JastrowKind::kSimpleEE;
    FermiNetWavefunction wf(sys, opts, 3ULL);
    verify_golden_wavefunction_case(b, wf, 1e-10);
  }

  // 4. psiformer_ln_jastrow
  {
    const auto b = GoldenBundle::load(golden_dir, "psiformer_ln_jastrow");
    const SystemSpec sys = make_system_from_golden(b, 3, 2);
    PsiformerConfig opts;
    opts.num_layers = 2;
    opts.num_heads = 2;
    opts.heads_dim = 8;
    opts.mlp_hidden_dims = {16};
    opts.use_layer_norm = true;
    opts.determinants = 4;
    opts.bias_orbitals = false;
    opts.feature_layer.rescale_inputs = true;
    opts.envelope.kind = EnvelopeKind::kIsotropic;
    opts.jastrow = JastrowKind::kSimpleEE;
    PsiformerWavefunction wf(sys, opts, 4ULL);
    verify_golden_wavefunction_case(b, wf, 1e-10);
  }

  // 5. psiformer_noln_full_env
  {
    const auto b = GoldenBundle::load(golden_dir, "psiformer_noln_full_env");
    const SystemSpec sys = make_system_from_golden(b, 2, 2);
    PsiformerConfig opts;
    opts.num_layers = 2;
    opts.num_heads = 2;
    opts.heads_dim = 8;
    opts.mlp_hidden_dims = {16};
    opts.use_layer_norm = false;
    opts.determinants = 4;
    opts.bias_orbitals = true;
    opts.feature_layer.rescale_inputs = false;
    opts.envelope.kind = EnvelopeKind::kFull;
    opts.jastrow = JastrowKind::kSimpleEE;
    PsiformerWavefunction wf(sys, opts, 5ULL);
    verify_golden_wavefunction_case(b, wf, 1e-10);
  }

  // 6. single_electron_ratios (FermiNet + Psiformer + Sherman-Morrison)
  {
    const auto se = GoldenBundle::load(golden_dir, "single_electron_ratios");
    const auto fn_b = GoldenBundle::load(golden_dir, "ferminet_full_env_jastrow");
    const auto ps_b = GoldenBundle::load(golden_dir, "psiformer_ln_jastrow");
    const SystemSpec sys = make_system_from_golden(se, 3, 2);

    FermiNetConfig fn_opts;
    fn_opts.hidden_dims = {{16, 8}, {16, 8}};
    fn_opts.determinants = 4;
    fn_opts.full_det = true;
    fn_opts.bias_orbitals = false;
    fn_opts.use_last_layer = true;
    fn_opts.separate_spin_channels = false;
    fn_opts.feature_layer.rescale_inputs = false;
    fn_opts.envelope.kind = EnvelopeKind::kFull;
    fn_opts.jastrow = JastrowKind::kSimpleEE;
    FermiNetWavefunction fn_wf(sys, fn_opts, 10ULL);
    fn_wf.set_params(fn_b.ptr("param_flat"));

    PsiformerConfig ps_opts;
    ps_opts.num_layers = 2;
    ps_opts.num_heads = 2;
    ps_opts.heads_dim = 8;
    ps_opts.mlp_hidden_dims = {16};
    ps_opts.use_layer_norm = true;
    ps_opts.determinants = 4;
    ps_opts.bias_orbitals = false;
    ps_opts.feature_layer.rescale_inputs = true;
    ps_opts.envelope.kind = EnvelopeKind::kIsotropic;
    ps_opts.jastrow = JastrowKind::kSimpleEE;
    PsiformerWavefunction ps_wf(sys, ps_opts, 11ULL);
    ps_wf.set_params(ps_b.ptr("param_flat"));

    CHECK_TRUE(fn_wf.supports_single_electron());
    CHECK_TRUE(ps_wf.supports_single_electron());

    const double* base_pos = se.ptr("base_positions");         // [2, 15]
    const double* cand_pos = se.ptr("candidate_positions");    // [2, 5, 4, 3]
    const double* fn_sr = se.ptr("ferminet/sign_ratio");       // [2, 5, 4]
    const double* fn_dl = se.ptr("ferminet/delta_log_psi");    // [2, 5, 4]
    const double* ps_sr = se.ptr("psiformer/sign_ratio");      // [2, 5, 4]
    const double* ps_dl = se.ptr("psiformer/delta_log_psi");   // [2, 5, 4]

    core::Arena arena(8ULL * 1024ULL * 1024ULL);
    double max_fn_err = 0.0;
    double max_ps_err = 0.0;
    double max_accept_err = 0.0;

    auto test_wf_se = [&](const Wavefunction& wf, const double* ref_sr, const double* ref_dl,
                          double& max_err_out, const char* tag) {
      for (std::size_t w = 0; w < 2; ++w) {
        core::ConstMatrixView R_w(base_pos + w * 15, 5, 3, 3);
        auto st = wf.init_single_electron(R_w, arena);
        std::vector<PsiVal> batch_ratios(4);

        for (std::size_t e = 0; e < 5; ++e) {
          const double* cands_we = cand_pos + ((w * 5 + e) * 4) * 3;
          core::ConstMatrixView cands_view(cands_we, 4, 3, 3);
          wf.ratios_single_electron_batch(*st, e, cands_view, batch_ratios.data(), arena);

          for (std::size_t q = 0; q < 4; ++q) {
            const std::size_t idx = (w * 5 + e) * 4 + q;
            const PsiVal single_r = wf.ratio_single_electron(*st, e, cands_view.row_ptr(q), arena);

            CHECK_CLOSE(batch_ratios[q].sign_or_phase, ref_sr[idx], 1e-12, tag);
            CHECK_CLOSE(batch_ratios[q].log_abs, ref_dl[idx], 1e-10, tag);
            CHECK_CLOSE(single_r.sign_or_phase, ref_sr[idx], 1e-12, tag);
            CHECK_CLOSE(single_r.log_abs, ref_dl[idx], 1e-10, tag);
            max_err_out = std::max(max_err_out, scaled_error(batch_ratios[q].log_abs, ref_dl[idx]));
          }
        }

        // Sequential accept_single_electron chain across all 5 electrons:
        for (std::size_t e = 0; e < 5; ++e) {
          const double* new_pos = cand_pos + ((w * 5 + e) * 4 + (e % 4)) * 3;
          wf.accept_single_electron(*st, e, new_pos, arena);
          const PsiVal exact_psi = wf.eval_log_psi(st->positions.matrix_view(), arena);
          CHECK_CLOSE(st->current_psi.sign_or_phase, exact_psi.sign_or_phase, 1e-12, tag);
          CHECK_CLOSE(st->current_psi.log_abs, exact_psi.log_abs, 1e-10, tag);
          max_accept_err = std::max(max_accept_err,
                                    scaled_error(st->current_psi.log_abs, exact_psi.log_abs));

          // Verify ratio after accept also matches fresh full evaluation!
          const std::size_t next_e = (e + 1) % 5;
          const double* probe_pos = cand_pos + ((w * 5 + next_e) * 4 + 3) * 3;
          const PsiVal inc_ratio = wf.ratio_single_electron(*st, next_e, probe_pos, arena);
          core::Tensor<double> R_trial = st->positions;
          std::memcpy(R_trial.matrix_view().row_ptr(next_e), probe_pos, 3 * sizeof(double));
          const PsiVal full_ratio = PsiVal::ratio(wf.eval_log_psi(R_trial.matrix_view(), arena),
                                                  exact_psi);
          CHECK_CLOSE(inc_ratio.sign_or_phase, full_ratio.sign_or_phase, 1e-12, tag);
          CHECK_CLOSE(inc_ratio.log_abs, full_ratio.log_abs, 1e-10, tag);
          max_accept_err = std::max(max_accept_err,
                                    scaled_error(inc_ratio.log_abs, full_ratio.log_abs));
        }
      }
    };

    test_wf_se(fn_wf, fn_sr, fn_dl, max_fn_err, "single_elec:ferminet");
    test_wf_se(ps_wf, ps_sr, ps_dl, max_ps_err, "single_elec:psiformer");

    // Verify Sherman-Morrison golden test vector:
    core::ConstMatrixView sm_A_inv(se.ptr("sm_test/A_inv"), 5, 5, 5);
    const std::size_t moved_row = static_cast<std::size_t>(std::llround(se.ptr("sm_test/moved_row_index")[0]));
    const double* new_row = se.ptr("sm_test/new_row");
    const double ref_det_ratio = se.ptr("sm_test/det_ratio")[0];
    const double* ref_new_inv = se.ptr("sm_test/A_new_inv");

    const double ratio = core::linalg::sherman_morrison_row_ratio(sm_A_inv, moved_row, new_row);
    CHECK_CLOSE(ratio, ref_det_ratio, 1e-12, "sm_test/det_ratio");

    core::Tensor<double> A_inv_upd({5, 5}, false);
    std::memcpy(A_inv_upd.data(), se.ptr("sm_test/A_inv"), 25 * sizeof(double));
    const double ratio2 =
        core::linalg::sherman_morrison_row_update(A_inv_upd.matrix_view(), moved_row, new_row);
    CHECK_CLOSE(ratio2, ref_det_ratio, 1e-12, "sm_test/update_ratio");
    double max_sm_inv_err = 0.0;
    for (std::size_t idx = 0; idx < 25; ++idx) {
      max_sm_inv_err = std::max(max_sm_inv_err, scaled_error(A_inv_upd.data()[idx], ref_new_inv[idx]));
      CHECK_CLOSE(A_inv_upd.data()[idx], ref_new_inv[idx], 1e-10, "sm_test/A_new_inv");
    }

    std::printf("  [PASS] Golden %-26s | fn=%.2e  ps=%.2e  accept=%.2e  sm_inv=%.2e\n",
                "single_electron_ratios", max_fn_err, max_ps_err, max_accept_err, max_sm_inv_err);
  }
}

// -----------------------------------------------------------------------------
// Suite 2: All 8 Envelopes, STO-6G Table & PBC Lattice Periodicity
// -----------------------------------------------------------------------------

void run_envelope_pbc_sto_tests() {
  std::printf("\n=== [2/5] All Envelopes, PBC Periodicity & STO-6G FD Suite ===\n");

  // 1. STO-6G table integrity (Z = 1..20):
  CHECK_TRUE(sizeof(STO_6G_COEFFS) / sizeof(STO_6G_COEFFS[0]) == 20);
  for (std::size_t idx = 0; idx < 20; ++idx) {
    const auto& el = STO_6G_COEFFS[idx];
    CHECK_TRUE(el.atomic_number == static_cast<int>(idx + 1));
    CHECK_TRUE(el.num_shells >= 1 && el.num_shells <= 7);
    CHECK_TRUE(find_sto_6g(el.symbol) == &el);
    for (std::size_t s = 0; s < el.num_shells; ++s) {
      const auto& sh = el.shells[s];
      CHECK_TRUE(sh.zeta > 0.0 && sh.coeff > 0.0);
      const auto [z_lk, c_lk] = lookup_sto_6g_shell(el.symbol, sh.shell);
      CHECK_CLOSE(z_lk, sh.zeta, 1e-15, "sto_lookup_zeta");
      CHECK_CLOSE(c_lk, sh.coeff, 1e-15, "sto_lookup_coeff");
    }
  }
  CHECK_TRUE(find_sto_6g("U") == nullptr);

  // 2. OBC envelopes on LiH (Z=3, Z=1): Isotropic, Diagonal, Full, Bottleneck, Null, Sto, StoPoly
  SystemSpec lih;
  lih.nspins = {2, 2};
  lih.atoms = {
      Atom("Li", 3, {0.0, 0.0, 0.0}),
      Atom("H",  1, {0.2, -0.15, 3.015}),
  };
  const auto R_lih = random_positions(4, 101ULL);

  const std::vector<std::pair<EnvelopeKind, const char*>> env_cases = {
      {EnvelopeKind::kIsotropic,  "env_isotropic"},
      {EnvelopeKind::kDiagonal,   "env_diagonal"},
      {EnvelopeKind::kFull,       "env_full"},
      {EnvelopeKind::kBottleneck, "env_bottleneck"},
      {EnvelopeKind::kNull,       "env_null"},
      {EnvelopeKind::kSto,        "env_sto"},
      {EnvelopeKind::kStoPoly,    "env_sto_poly"},
  };

  for (const auto& [kind, name] : env_cases) {
    FermiNetConfig opts;
    opts.hidden_dims = {{12, 6}, {12, 6}};
    opts.determinants = 2;
    opts.full_det = (kind != EnvelopeKind::kDiagonal);  // cover both full_det & block_det!
    opts.bias_orbitals = (kind == EnvelopeKind::kBottleneck);
    opts.feature_layer.rescale_inputs = (kind == EnvelopeKind::kDiagonal);
    opts.envelope.kind = kind;
    opts.envelope.bottleneck_nenv = 4;
    opts.jastrow = JastrowKind::kSimpleEE;

    FermiNetWavefunction wf(lih, opts, 200ULL + static_cast<std::uint64_t>(kind));
    // Note: STO and STOPoly initialize `pi` to zero by default in JAX `envelopes.py`!
    // Randomize parameters slightly around init so STO / STOPoly branches are 100% active!
    if (kind == EnvelopeKind::kSto || kind == EnvelopeKind::kStoPoly) {
      std::vector<double> th(wf.num_params());
      wf.get_params(th.data());
      core::PCG64 rng(999ULL + static_cast<std::uint64_t>(kind));
      for (const auto& blk : wf.param_blocks()) {
        if (blk.name.find("envelope/") == 0 && blk.name.find("/pi") != std::string::npos) {
          for (std::size_t i = 0; i < blk.size; ++i) {
            th[blk.offset + i] = 0.35 * rng.normal();
          }
        }
      }
      wf.set_params(th.data());
    }
    verify_wavefunction_fd(wf, R_lih.matrix_view(), name, true, 1e-10);

    // Also verify SingleElectronState on Bottleneck (`PRE_DETERMINANT`) and PRE_ORBITAL (`StoPoly`):
    if (kind == EnvelopeKind::kBottleneck || kind == EnvelopeKind::kDiagonal ||
        kind == EnvelopeKind::kStoPoly) {
      core::Arena arena(4ULL * 1024ULL * 1024ULL);
      auto st = wf.init_single_electron(R_lih.matrix_view(), arena);
      const double new_pos[3] = {-0.35, 0.62, 1.15};
      const PsiVal r_inc = wf.ratio_single_electron(*st, 2, new_pos, arena);
      core::Tensor<double> R_trial = R_lih;
      std::memcpy(R_trial.matrix_view().row_ptr(2), new_pos, 3 * sizeof(double));
      const PsiVal r_full = PsiVal::ratio(wf.eval_log_psi(R_trial.matrix_view(), arena),
                                          st->current_psi);
      CHECK_CLOSE(r_inc.sign_or_phase, r_full.sign_or_phase, 1e-12, name);
      CHECK_CLOSE(r_inc.log_abs, r_full.log_abs, 1e-11, name);
    }
  }

  // 3. Triclinic PBC cell + `make_pbc_kpoints` + `PbcMultiwave` envelope + PBC `SimpleEE` Jastrow:
  const double A_triclinic[9] = {
      4.2, 0.3, 0.1,
      0.2, 4.5, -0.2,
      -0.1, 0.25, 4.8};
  SystemSpec pbc_sys;
  pbc_sys.nspins = {2, 1};
  pbc_sys.pbc = LatticeSpec::from_lattice(A_triclinic);
  pbc_sys.atoms = {
      Atom("He", 2, {0.1, 0.2, 0.3}),
      Atom("H",  1, {1.8, 2.0, 2.1}),
  };

  const auto kpts = make_pbc_kpoints(pbc_sys.pbc.lattice.data(), pbc_sys.nspins, 3);
  CHECK_TRUE(kpts.rank() == 2 && kpts.dim(0) >= 3 && kpts.dim(1) == 3);
  // First k-point must be Gamma = (0, 0, 0):
  CHECK_CLOSE(kpts(0, 0), 0.0, 1e-14, "pbc_kpts_gamma_x");
  CHECK_CLOSE(kpts(0, 1), 0.0, 1e-14, "pbc_kpts_gamma_y");
  CHECK_CLOSE(kpts(0, 2), 0.0, 1e-14, "pbc_kpts_gamma_z");

  const auto R_pbc = random_positions(3, 303ULL);
  {
    PsiformerConfig opts;
    opts.num_layers = 2;
    opts.num_heads = 2;
    opts.heads_dim = 6;
    opts.mlp_hidden_dims = {12};
    opts.use_layer_norm = true;
    opts.determinants = 2;
    opts.feature_layer.kind = FeatureLayerKind::kPbc;
    opts.feature_layer.rescale_inputs = true;
    opts.feature_layer.include_r_ae = true;
    opts.envelope.kind = EnvelopeKind::kPbcMultiwave;
    opts.jastrow = JastrowKind::kSimpleEE;

    PsiformerWavefunction wf(pbc_sys, opts, 304ULL);
    verify_wavefunction_fd(wf, R_pbc.matrix_view(), "pbc_psiformer_multiwave", true, 1e-10);

    // Check strict periodic invariance under shifting electron 1 by integer lattice vector A * n:
    core::Arena arena(4ULL * 1024ULL * 1024ULL);
    const PsiVal base_p = wf.eval_log_psi(R_pbc.matrix_view(), arena);
    core::Tensor<double> R_shifted = R_pbc;
    const int n_lat[3] = {1, -2, 1};
    for (int a = 0; a < 3; ++a) {
      R_shifted(1, a) += A_triclinic[3 * a + 0] * n_lat[0] +
                         A_triclinic[3 * a + 1] * n_lat[1] +
                         A_triclinic[3 * a + 2] * n_lat[2];
    }
    const PsiVal shift_p = wf.eval_log_psi(R_shifted.matrix_view(), arena);
    CHECK_CLOSE(shift_p.sign_or_phase, base_p.sign_or_phase, 1e-12, "pbc_periodic_sign");
    CHECK_CLOSE(shift_p.log_abs, base_p.log_abs, 1e-11, "pbc_periodic_log_abs");
  }

  std::printf("  [PASS] All 8 Envelopes, STO-6G (Z=1..20) & Triclinic PBC FD (< 1e-10)\n");
}

// -----------------------------------------------------------------------------
// Suite 3: Advanced FermiNet & Psiformer Variants (SchNet, Polarized 1x1,
// Complex Mode, Multi-State, Antisymmetry & KFAC Accumulator)
// -----------------------------------------------------------------------------

void run_advanced_architecture_tests() {
  std::printf("\n=== [3/5] SchNet, Complex, Multi-State, Spin-Polarized & KFAC Suite ===\n");

  SystemSpec beh;
  beh.nspins = {2, 1};
  beh.atoms = {
      Atom("Li", 3, {-0.1, 0.1, 0.0}),
      Atom("H",  1, {0.2, -0.3, 2.2}),
  };
  const auto R3 = random_positions(3, 401ULL);

  // 1. FermiNet with SchNet e-e + e-nuclear convolutions + nuclear embedding + h_elec_ion MLP:
  {
    FermiNetConfig opts;
    opts.hidden_dims = {{12, 6}, {12, 6}};
    opts.determinants = 2;
    opts.use_last_layer = true;
    opts.schnet_electron_electron_convolutions = {6, 6, 6};
    opts.nuclear_embedding_dim = 6;
    opts.electron_nuclear_aux_dims = {6, 6};
    opts.schnet_electron_nuclear_convolutions = {6, 6, 6};
    opts.feature_layer.rescale_inputs = true;
    opts.envelope.kind = EnvelopeKind::kIsotropic;
    opts.jastrow = JastrowKind::kSimpleEE;
    FermiNetWavefunction wf(beh, opts, 402ULL);
    verify_wavefunction_fd(wf, R3.matrix_view(), "ferminet_schnet_en_ee", true, 1e-10);
  }

  // 2. Spin-polarized 1-electron (1, 0) & 3-electron (3, 0) + (2, 1) block_det (tests 1x1 det fast path):
  {
    SystemSpec h_atom;
    h_atom.nspins = {1, 0};
    h_atom.atoms = {Atom("H", 1, {0.0, 0.0, 0.0})};
    const auto R1 = random_positions(1, 403ULL);

    FermiNetConfig opts;
    opts.hidden_dims = {{10, 4}, {10, 4}};
    opts.determinants = 2;
    opts.full_det = false;
    opts.jastrow = JastrowKind::kNone;
    FermiNetWavefunction wf1(h_atom, opts, 404ULL);
    verify_wavefunction_fd(wf1, R1.matrix_view(), "ferminet_1e_block_det", true, 1e-10);

    SystemSpec n_pol;
    n_pol.nspins = {3, 0};
    n_pol.atoms = {Atom("Li", 3, {0.05, -0.05, 0.1})};
    opts.separate_spin_channels = true;
    opts.jastrow = JastrowKind::kSimpleEE;
    FermiNetWavefunction wf3(n_pol, opts, 405ULL);
    verify_wavefunction_fd(wf3, R3.matrix_view(), "ferminet_3alpha_0beta", true, 1e-10);
  }

  // 3. Complex FermiNet & Complex Psiformer (verifies Wirtinger VJP & complex slogdet Jet):
  {
    FermiNetConfig fn_c;
    fn_c.hidden_dims = {{12, 6}, {12, 6}};
    fn_c.determinants = 2;
    fn_c.complex_output = true;
    fn_c.bias_orbitals = true;
    fn_c.envelope.kind = EnvelopeKind::kFull;
    fn_c.jastrow = JastrowKind::kSimpleEE;
    FermiNetWavefunction wf_fn_c(beh, fn_c, 406ULL);
    verify_wavefunction_fd(wf_fn_c, R3.matrix_view(), "ferminet_complex_full_env", true, 1e-10);

    PsiformerConfig ps_c;
    ps_c.num_layers = 2;
    ps_c.num_heads = 2;
    ps_c.heads_dim = 6;
    ps_c.mlp_hidden_dims = {12};
    ps_c.use_layer_norm = true;
    ps_c.determinants = 2;
    ps_c.complex_output = true;
    ps_c.envelope.kind = EnvelopeKind::kIsotropic;
    ps_c.jastrow = JastrowKind::kSimpleEE;
    PsiformerWavefunction wf_ps_c(beh, ps_c, 407ULL);
    verify_wavefunction_fd(wf_ps_c, R3.matrix_view(), "psiformer_complex_ln", true, 1e-10);

    // Complex single-electron ratio parity vs full eval_log_psi:
    core::Arena arena(4ULL * 1024ULL * 1024ULL);
    auto st = wf_ps_c.init_single_electron(R3.matrix_view(), arena);
    const double cand[3] = {0.42, -0.51, 0.88};
    const PsiVal r_inc = wf_ps_c.ratio_single_electron(*st, 0, cand, arena);
    core::Tensor<double> R_tr = R3;
    std::memcpy(R_tr.matrix_view().row_ptr(0), cand, 3 * sizeof(double));
    const PsiVal r_ex = PsiVal::ratio(wf_ps_c.eval_log_psi(R_tr.matrix_view(), arena), st->current_psi);
    CHECK_CLOSE(unwrap_phase_diff(r_inc.sign_or_phase - r_ex.sign_or_phase), 0.0, 1e-11, "cplx_se_phase");
    CHECK_CLOSE(r_inc.log_abs, r_ex.log_abs, 1e-11, "cplx_se_log_abs");
  }

  // 4. Multi-state FermiNet (`states = 3`, `state_scale`) & Multi-state Psiformer (`states = 2`):
  {
    FermiNetConfig fn_ms;
    fn_ms.hidden_dims = {{12, 6}, {12, 6}};
    fn_ms.determinants = 2;
    fn_ms.states = 3;
    fn_ms.state_scale = {1.0, 0.65, 1.35};
    fn_ms.envelope.kind = EnvelopeKind::kIsotropic;
    fn_ms.jastrow = JastrowKind::kSimpleEE;
    FermiNetWavefunction wf_fn_ms(beh, fn_ms, 408ULL);
    CHECK_TRUE(wf_fn_ms.num_states() == 3);
    verify_wavefunction_fd(wf_fn_ms, R3.matrix_view(), "ferminet_multistate_3", true, 1e-10);

    PsiformerConfig ps_ms;
    ps_ms.num_layers = 2;
    ps_ms.num_heads = 2;
    ps_ms.heads_dim = 6;
    ps_ms.mlp_hidden_dims = {12};
    ps_ms.use_layer_norm = false;
    ps_ms.determinants = 2;
    ps_ms.states = 2;
    ps_ms.envelope.kind = EnvelopeKind::kBottleneck;
    ps_ms.envelope.bottleneck_nenv = 3;
    PsiformerWavefunction wf_ps_ms(beh, ps_ms, 409ULL);
    CHECK_TRUE(wf_ps_ms.num_states() == 2);
    verify_wavefunction_fd(wf_ps_ms, R3.matrix_view(), "psiformer_multistate_2", true, 1e-10);

    // Fermionic antisymmetry check: swapping two alpha electrons (0 <-> 1) flips sign!
    core::Arena arena(4ULL * 1024ULL * 1024ULL);
    PsiVal s_orig[2];
    wf_ps_ms.eval_states_log_psi(R3.matrix_view(), s_orig, arena);
    core::Tensor<double> R_swap = R3;
    for (int a = 0; a < 3; ++a) std::swap(R_swap(0, a), R_swap(1, a));
    PsiVal s_swap[2];
    wf_ps_ms.eval_states_log_psi(R_swap.matrix_view(), s_swap, arena);
    for (int s = 0; s < 2; ++s) {
      CHECK_CLOSE(s_swap[s].sign_or_phase, -s_orig[s].sign_or_phase, 1e-12, "antisym_sign");
      CHECK_CLOSE(s_swap[s].log_abs, s_orig[s].log_abs, 1e-12, "antisym_log_abs");
    }
  }

  // 5. KFAC Curvature Block Hook Coverage (FermiNet Full-Env & Psiformer LayerNorm):
  {
    core::Arena arena(8ULL * 1024ULL * 1024ULL);

    FermiNetConfig fn_o;
    fn_o.hidden_dims = {{12, 6}, {12, 6}};
    fn_o.determinants = 2;
    fn_o.envelope.kind = EnvelopeKind::kFull;
    fn_o.jastrow = JastrowKind::kSimpleEE;
    FermiNetWavefunction fn_wf(beh, fn_o, 410ULL);

    MockKfacAccumulator fn_kfac(fn_wf.param_blocks().size());
    std::vector<double> dth(fn_wf.num_params(), 0.0);
    fn_wf.eval_param_grad(R3.matrix_view(), dth.data(), nullptr, arena, &fn_kfac);
    for (std::size_t b = 0; b < fn_wf.param_blocks().size(); ++b) {
      const auto& meta = fn_wf.param_blocks()[b];
      if (meta.kfac_type == ParamBlockType::DenseKronecker ||
          meta.kfac_type == ParamBlockType::RepeatedDenseKronecker) {
        CHECK_TRUE(fn_kfac.dense_calls[b] == 1);
      } else if (meta.kfac_type == ParamBlockType::QmcBlockedDense) {
        CHECK_TRUE(fn_kfac.qmc_calls[b] == static_cast<int>(beh.num_atoms()));
      } else if (meta.kfac_type == ParamBlockType::Diagonal) {
        CHECK_TRUE(fn_kfac.diag_calls[b] == 1);
      }
    }

    PsiformerConfig ps_o;
    ps_o.num_layers = 2;
    ps_o.num_heads = 2;
    ps_o.heads_dim = 6;
    ps_o.mlp_hidden_dims = {12};
    ps_o.use_layer_norm = true;
    ps_o.determinants = 2;
    PsiformerWavefunction ps_wf(beh, ps_o, 411ULL);

    MockKfacAccumulator ps_kfac(ps_wf.param_blocks().size());
    dth.assign(ps_wf.num_params(), 0.0);
    ps_wf.eval_param_grad(R3.matrix_view(), dth.data(), nullptr, arena, &ps_kfac);
    for (std::size_t b = 0; b < ps_wf.param_blocks().size(); ++b) {
      const auto& meta = ps_wf.param_blocks()[b];
      if (meta.kfac_type == ParamBlockType::RepeatedDenseKronecker) {
        CHECK_TRUE(ps_kfac.dense_calls[b] == 1);
      } else if (meta.kfac_type == ParamBlockType::ScaleShiftDiagonal ||
                 meta.kfac_type == ParamBlockType::Diagonal) {
        CHECK_TRUE(ps_kfac.diag_calls[b] == 1);
      }
    }
  }

  // 6. Analytical Orbital-Matrix VJP (`eval_orbitals_vjp` for Pretraining) vs 7-point O(h^6) FD (< 1e-10):
  {
    auto verify_orb_vjp = [&](auto& wf, const char* tag) {
      core::Arena arena(16ULL * 1024ULL * 1024ULL);
      const std::size_t P = wf.num_params();
      const auto ref_orbs = wf.eval_orbitals(R3.matrix_view(), arena);

      // Forward-only path (`dtheta_acc == nullptr`) must match `eval_orbitals` identically:
      std::vector<core::Tensor<double>> fwd_only;
      wf.eval_orbitals_vjp(R3.matrix_view(), fwd_only, {}, nullptr, arena);
      CHECK_TRUE(fwd_only.size() == ref_orbs.size());
      for (std::size_t b = 0; b < ref_orbs.size(); ++b) {
        CHECK_TRUE(fwd_only[b].size() == ref_orbs[b].size());
        for (std::size_t idx = 0; idx < ref_orbs[b].size(); ++idx) {
          CHECK_CLOSE(fwd_only[b].data()[idx], ref_orbs[b].data()[idx], 1e-15, tag);
        }
      }

      // Build deterministic target `T[b]` & positive weights `W[b]` for `L = 0.5 * sum W*(O - T)^2`:
      core::PCG64 rng(9001ULL);
      std::vector<core::Tensor<double>> tgt(ref_orbs.size());
      std::vector<core::Tensor<double>> wgt(ref_orbs.size());
      for (std::size_t b = 0; b < ref_orbs.size(); ++b) {
        tgt[b].resize(ref_orbs[b].shape().data(), ref_orbs[b].rank(), false);
        wgt[b].resize(ref_orbs[b].shape().data(), ref_orbs[b].rank(), false);
        for (std::size_t idx = 0; idx < ref_orbs[b].size(); ++idx) {
          tgt[b].data()[idx] = rng.normal();
          wgt[b].data()[idx] = 0.4 + rng.uniform_01();
        }
      }

      auto eval_loss = [&](const std::vector<core::Tensor<double>>& orbs) {
        double loss = 0.0;
        for (std::size_t b = 0; b < orbs.size(); ++b) {
          for (std::size_t idx = 0; idx < orbs[b].size(); ++idx) {
            const double diff = orbs[b].data()[idx] - tgt[b].data()[idx];
            loss += 0.5 * wgt[b].data()[idx] * diff * diff;
          }
        }
        return loss;
      };

      // Non-zero baseline in `dtheta_acc` to verify `+=` accumulation semantics!
      std::vector<double> base_acc(P, 0.0);
      rng.fill_normal(base_acc.data(), P, 0.0, 0.5);
      std::vector<double> dtheta = base_acc;
      std::vector<core::Tensor<double>> vjp_orbs;

      wf.eval_orbitals_vjp(
          R3.matrix_view(), vjp_orbs,
          [&](const std::vector<core::Tensor<double>>& orbs,
              std::vector<core::Tensor<double>>& cot) {
            CHECK_TRUE(orbs.size() == cot.size());
            for (std::size_t b = 0; b < orbs.size(); ++b) {
              CHECK_TRUE(orbs[b].size() == cot[b].size());
              for (std::size_t idx = 0; idx < orbs[b].size(); ++idx) {
                CHECK_CLOSE(orbs[b].data()[idx], ref_orbs[b].data()[idx], 1e-15, tag);
                cot[b].data()[idx] = wgt[b].data()[idx] * (orbs[b].data()[idx] - tgt[b].data()[idx]);
              }
            }
          },
          dtheta.data(), arena);

      for (std::size_t p = 0; p < P; ++p) {
        dtheta[p] -= base_acc[p];
      }

      // Check first/last of EVERY ParamBlockMeta + strided coverage across all parameters:
      std::vector<std::size_t> pidxs;
      for (const auto& blk : wf.param_blocks()) {
        if (blk.has_bias && blk.in_dim > 0 && blk.out_dim > 0) {
          pidxs.push_back(blk.bias_offset);
          pidxs.push_back(blk.bias_offset + blk.out_dim - 1);
          pidxs.push_back(blk.offset);
          pidxs.push_back(blk.offset + blk.in_dim * blk.out_dim - 1);
        } else if (blk.size > 0) {
          pidxs.push_back(blk.offset);
          pidxs.push_back(blk.offset + blk.size - 1);
        }
      }
      const std::size_t stride = std::max<std::size_t>(1, P / 64);
      for (std::size_t p = 0; p < P; p += stride) pidxs.push_back(p);
      std::sort(pidxs.begin(), pidxs.end());
      pidxs.erase(std::unique(pidxs.begin(), pidxs.end()), pidxs.end());

      std::vector<double> theta_orig(P, 0.0);
      wf.get_params(theta_orig.data());
      std::vector<double> theta_pert = theta_orig;

      constexpr double hp = 8.0e-4;
      constexpr int kSp[6] = {-3, -2, -1, 1, 2, 3};
      constexpr double kCp[6] = {-1.0 / 60.0, 3.0 / 20.0, -0.75, 0.75, -3.0 / 20.0, 1.0 / 60.0};

      for (std::size_t p : pidxs) {
        double fd = 0.0;
        for (int k = 0; k < 6; ++k) {
          theta_pert[p] = theta_orig[p] + static_cast<double>(kSp[k]) * hp;
          wf.set_params(theta_pert.data());
          core::ArenaScope step_scope(arena);
          const auto pert_orbs = wf.eval_orbitals(R3.matrix_view(), arena);
          fd += kCp[k] * eval_loss(pert_orbs);
        }
        theta_pert[p] = theta_orig[p];
        fd /= hp;
        CHECK_CLOSE(dtheta[p], fd, 1e-10, tag);
      }
      wf.set_params(theta_orig.data());
    };

    // (a) FermiNet: full_det + Full env + SimpleEE + bias_orbitals + use_last_layer + states=2
    {
      FermiNetConfig c;
      c.hidden_dims = {{10, 4}, {10, 4}};
      c.determinants = 2;
      c.states = 2;
      c.full_det = true;
      c.bias_orbitals = true;
      c.use_last_layer = true;
      c.envelope.kind = EnvelopeKind::kFull;
      c.jastrow = JastrowKind::kSimpleEE;
      FermiNetWavefunction wf(beh, c, 450ULL);
      verify_orb_vjp(wf, "orb_vjp:ferminet_full_det");
    }
    // (b) FermiNet: block_det + separate_spin_channels + StoPoly (PRE_ORBITAL) + complex_output
    {
      FermiNetConfig c;
      c.hidden_dims = {{10, 4}, {10, 4}};
      c.determinants = 2;
      c.full_det = false;
      c.separate_spin_channels = true;
      c.complex_output = true;
      c.envelope.kind = EnvelopeKind::kStoPoly;
      c.jastrow = JastrowKind::kSimpleEE;
      FermiNetWavefunction wf(beh, c, 451ULL);
      std::vector<double> th(wf.num_params());
      wf.get_params(th.data());
      core::PCG64 rng(452ULL);
      for (const auto& blk : wf.param_blocks()) {
        if (blk.name == "envelope/pi") {
          for (std::size_t i = 0; i < blk.size; ++i) th[blk.offset + i] = 0.3 * rng.normal();
        }
      }
      wf.set_params(th.data());
      verify_orb_vjp(wf, "orb_vjp:ferminet_block_stopoly_cplx");
    }
    // (c) Psiformer: LayerNorm + SimpleEE + states=2
    {
      PsiformerConfig c;
      c.num_layers = 2;
      c.num_heads = 2;
      c.heads_dim = 6;
      c.mlp_hidden_dims = {12};
      c.use_layer_norm = true;
      c.determinants = 2;
      c.states = 2;
      c.envelope.kind = EnvelopeKind::kIsotropic;
      c.jastrow = JastrowKind::kSimpleEE;
      PsiformerWavefunction wf(beh, c, 453ULL);
      verify_orb_vjp(wf, "orb_vjp:psiformer_ln_ms2");
    }
    // (d) Psiformer: No-LN + Full env + bias_orbitals + complex_output
    {
      PsiformerConfig c;
      c.num_layers = 2;
      c.num_heads = 2;
      c.heads_dim = 6;
      c.mlp_hidden_dims = {12};
      c.use_layer_norm = false;
      c.determinants = 2;
      c.bias_orbitals = true;
      c.complex_output = true;
      c.envelope.kind = EnvelopeKind::kFull;
      c.jastrow = JastrowKind::kSimpleEE;
      PsiformerWavefunction wf(beh, c, 454ULL);
      verify_orb_vjp(wf, "orb_vjp:psiformer_noln_full_cplx");
    }
  }

  std::printf("  [PASS] SchNet, Spin-Polarized, Complex, Multi-State, Orbital-VJP & KFAC Hooks (< 1e-10)\n");
}

// -----------------------------------------------------------------------------
// Suite 4: Symmetry Projectors, Penalties, Observables & Excited-State Wrappers
// -----------------------------------------------------------------------------

void run_symmetry_and_excited_state_tests() {
  std::printf("\n=== [4/5] D6h Symmetry Projector, Zero-Variance Penalty & Excited-State Suite ===\n");

  // Planar hexagonal H6 model in the xy plane (exact D6h nuclear frame with C0/C3 on y-axis):
  constexpr double kPi = 3.1415926535897932384626433832795;
  SystemSpec hex_sys;
  hex_sys.nspins = {2, 2};
  for (int k = 0; k < 6; ++k) {
    const double ang = 0.5 * kPi + static_cast<double>(k) * (kPi / 3.0);
    hex_sys.atoms.emplace_back("H", 1, std::array<double, 3>{1.8 * std::cos(ang), 1.8 * std::sin(ang), 0.0});
  }

  // 1. Verify nuclear frame under all 24 D6h elements:
  const auto a1g_terms = d6h_projection_terms("1A1g", 'y');
  CHECK_TRUE(a1g_terms.size() == 24);
  for (const auto& t : a1g_terms) {
    CHECK_TRUE(verify_nuclear_symmetry(hex_sys, t.matrix, {0.0, 0.0, 0.0}, 1e-10));
  }

  // 2. Check all 12 D6h irreps & zero-variance class-sum penalty on pure projected wavefunctions:
  auto base_fn = std::make_shared<FermiNetWavefunction>(hex_sys, [&]() {
    FermiNetConfig o;
    o.hidden_dims = {{10, 4}, {10, 4}};
    o.determinants = 2;
    return o;
  }(), 501ULL);

  core::Arena arena(16ULL * 1024ULL * 1024ULL);
  const auto R4 = random_positions(4, 502ULL);

  // Project onto 1A2u: must have zero local penalty and exact eigenvalues under `benzene_d6h_ops("1A2u")`:
  {
    auto proj_a2u = std::make_shared<SymmetryProjectedWavefunction>(
        base_fn, d6h_projection_terms("1A2u", 'y'));
    const auto ops_a2u = benzene_d6h_ops("1A2u", 'y', 0, true, false, 1.0);
    SymmetryPenaltyEvaluator pen_a2u(ops_a2u);
    const auto pval = pen_a2u.eval_single_state(*proj_a2u, R4.matrix_view(), arena);
    CHECK_CLOSE(pval.real(), 0.0, 1e-12, "d6h_1A2u_zero_penalty");

    // Orthogonality: evaluating 1B1g penalty on 1A2u state must be strictly positive!
    SymmetryPenaltyEvaluator pen_b1g(benzene_d6h_ops("1B1g", 'y'));
    const auto pval_wrong = pen_b1g.eval_single_state(*proj_a2u, R4.matrix_view(), arena);
    CHECK_TRUE(pval_wrong.real() > 1.0);

    // Observable summary across 2 walkers:
    SymmetryObservableEvaluator obs(ops_a2u);
    core::Tensor<double> mean_kk2({obs.num_static_ops(), 2}, true);
    core::Tensor<double> tmp_kk2({obs.num_static_ops(), 2}, true);
    for (int w = 0; w < 2; ++w) {
      const auto Rw = random_positions(4, 510ULL + static_cast<std::uint64_t>(w));
      obs.eval_walker(*proj_a2u, Rw.matrix_view(), tmp_kk2.matrix_view(), arena);
      for (std::size_t i = 0; i < tmp_kk2.size(); ++i) mean_kk2.data()[i] += 0.5 * tmp_kk2.data()[i];
    }
    const auto summary = obs.summarize(mean_kk2.matrix_view(), 1e-10, 1e-10);
    CHECK_TRUE(summary.passed);
    CHECK_CLOSE(summary.max_err, 0.0, 1e-12, "d6h_1A2u_obs_err");
    CHECK_CLOSE(summary.max_var, 0.0, 1e-12, "d6h_1A2u_obs_var");
  }

  // 3. FD check on SymmetryProjectedWavefunction (both Real C3-E & Complex Involution, with metric_chol_LT!):
  {
    SystemSpec tri_sys;
    tri_sys.nspins = {2, 1};
    for (int k = 0; k < 3; ++k) {
      const double ang = static_cast<double>(k) * (2.0 * kPi / 3.0);
      tri_sys.atoms.emplace_back("H", 1, std::array<double, 3>{1.4 * std::cos(ang), 1.4 * std::sin(ang), 0.1});
    }
    const auto R_tri = random_positions(3, 520ULL);

    FermiNetConfig o_real;
    o_real.hidden_dims = {{10, 4}, {10, 4}};
    o_real.determinants = 2;
    auto inner_real = std::make_shared<FermiNetWavefunction>(tri_sys, o_real, 521ULL);
    SymmetryProjectedWavefunction proj_c3e(
        inner_real, c3_projection_terms('E', 2), {0.0, 0.0, 0.1});
    verify_wavefunction_fd(proj_c3e, R_tri.matrix_view(), "symm_proj_c3_E_real", true, 1e-10);

    FermiNetConfig o_cplx = o_real;
    o_cplx.complex_output = true;
    auto inner_cplx = std::make_shared<FermiNetWavefunction>(tri_sys, o_cplx, 522ULL);
    SymmetryProjectedWavefunction proj_inv_c(
        inner_cplx, involution_projection_terms(mirror_matrix(0), -1.0), {0.0, 0.0, 0.1});
    verify_wavefunction_fd(proj_inv_c, R_tri.matrix_view(), "symm_proj_inv_complex", true, 1e-10);

    // Haar SO(3) matrix orthogonality & det == +1:
    core::PCG64 rng(523ULL);
    const Mat3 Q = random_so3_matrix(rng);
    for (int i = 0; i < 3; ++i) {
      for (int j = 0; j < 3; ++j) {
        const double dot = Q[3 * i + 0] * Q[3 * j + 0] +
                           Q[3 * i + 1] * Q[3 * j + 1] +
                           Q[3 * i + 2] * Q[3 * j + 2];
        CHECK_CLOSE(dot, (i == j) ? 1.0 : 0.0, 1e-13, "so3_orthogonality");
      }
    }
    const double det_Q = Q[0] * (Q[4] * Q[8] - Q[5] * Q[7]) -
                         Q[1] * (Q[3] * Q[8] - Q[5] * Q[6]) +
                         Q[2] * (Q[3] * Q[7] - Q[4] * Q[6]);
    CHECK_CLOSE(det_Q, 1.0, 1e-13, "so3_proper_det");
  }

  // 4. Excited-State Wrappers: `StateTraceWavefunction`, `TotalAnsatzWavefunction`, and multi-state penalty:
  {
    SystemSpec he_sys;
    he_sys.nspins = {1, 1};
    he_sys.atoms = {Atom("He", 2, {0.0, 0.0, 0.0})};

    // Real S = 2:
    FermiNetConfig ms_real;
    ms_real.hidden_dims = {{10, 4}, {10, 4}};
    ms_real.determinants = 2;
    ms_real.states = 2;
    auto inner_ms_r = std::make_shared<FermiNetWavefunction>(he_sys, ms_real, 530ULL);

    const auto R_meta = random_positions(4, 531ULL);  // S * N_e = 2 * 2 = 4 rows
    StateTraceWavefunction trace_r(inner_ms_r);
    TotalAnsatzWavefunction total_r(inner_ms_r);

    verify_wavefunction_fd(trace_r, R_meta.matrix_view(), "state_trace_real", true, 1e-10);
    verify_wavefunction_fd(total_r, R_meta.matrix_view(), "total_ansatz_real", true, 1e-10);

    // Meta-Slater antisymmetry under configuration swap R^{(0)} <-> R^{(1)}:
    const PsiVal tot_0 = total_r.eval_log_psi(R_meta.matrix_view(), arena);
    core::Tensor<double> R_cfg_swap = R_meta;
    for (std::size_t e = 0; e < 2; ++e) {
      for (int a = 0; a < 3; ++a) {
        std::swap(R_cfg_swap(e, a), R_cfg_swap(2 + e, a));
      }
    }
    const PsiVal tot_swap = total_r.eval_log_psi(R_cfg_swap.matrix_view(), arena);
    CHECK_CLOSE(tot_swap.sign_or_phase, -tot_0.sign_or_phase, 1e-12, "total_ansatz_cfg_antisym_sign");
    CHECK_CLOSE(tot_swap.log_abs, tot_0.log_abs, 1e-12, "total_ansatz_cfg_antisym_log");

    // Multi-state symmetry penalty matrix [2, 2]:
    SymmetryPenaltyEvaluator ms_pen({make_inversion_op(1.0), make_random_so3_op(0.25)});
    core::Tensor<double> pen_re({2, 2}, true);
    core::PCG64 rng(532ULL);
    ms_pen.eval_multi_state(*inner_ms_r, R_meta.matrix_view(), pen_re.matrix_view(), {}, arena, &rng);
    CHECK_TRUE(std::isfinite(pen_re(0, 0)) && std::isfinite(pen_re(1, 1)));

    // Complex S = 2:
    FermiNetConfig ms_cplx = ms_real;
    ms_cplx.complex_output = true;
    auto inner_ms_c = std::make_shared<FermiNetWavefunction>(he_sys, ms_cplx, 533ULL);
    TotalAnsatzWavefunction total_c(inner_ms_c);
    verify_wavefunction_fd(total_c, R_meta.matrix_view(), "total_ansatz_complex", true, 1e-10);
  }

  std::printf("  [PASS] D6h Symmetry Projector, Zero-Variance Penalty & Excited-State Wrappers (< 1e-10)\n");
}

// -----------------------------------------------------------------------------
// Suite 5: C++ vs JAX Float64 Wall-Clock Speed Benchmark
// (Exact configs & baselines from `tests/golden/data/jax_bench_f64.json`)
// -----------------------------------------------------------------------------

struct JaxBenchRef {
  const char* label;
  double jax_fwd_ms;
  double jax_folx_ms;
  double jax_se_ms;  // 0 if not in jax_bench_f64.json
};

void run_speed_benchmarks(bool full_molecules = false) {
  const int nthreads = std::min(56, core::max_threads());
  std::printf("\n=== [5/5] C++ (OpenMP=%d, MKL AVX-512) vs JAX Float64 (XLA 56T) Speed Benchmark ===\n",
              nthreads);
  std::printf("  %-26s | %-10s | %-11s | %-11s | %-10s | %-11s\n",
              "Case (full default dims)", "Params", "Stage", "C++ (ms)", "JAX (ms)", "Speedup");
  std::printf("  ---------------------------+------------+-------------+-------------+------------+------------\n");

  core::ThreadArenaPool pool(16ULL * 1024ULL * 1024ULL, nthreads);

  auto bench_case = [&](const char* case_name,
                        Wavefunction& wf,
                        std::size_t batch_size,
                        std::size_t expected_params,
                        double jax_fwd_ms,
                        double jax_folx_ms,
                        double jax_se_sweep_ms) {
    CHECK_TRUE(wf.num_params() == expected_params);
    const std::size_t ne = wf.system().num_electrons();
    const std::size_t D = 3 * ne;

    // Pre-generate batch walkers:
    core::Tensor<double> walkers({batch_size, D}, false);
    core::PCG64 rng(777ULL);
    rng.fill_normal(walkers.data(), walkers.size(), 0.0, 0.8);

    std::vector<PsiVal> out_psi(batch_size);
    core::Tensor<double> out_grad({batch_size, D}, true);
    std::vector<double> out_lap(batch_size, 0.0);

    auto measure_median_ms = [&](int warmup, int repeats, auto&& body) {
      for (int i = 0; i < warmup; ++i) body();
      std::vector<double> times;
      times.reserve(static_cast<std::size_t>(repeats));
      for (int r = 0; r < repeats; ++r) {
        const auto t0 = std::chrono::steady_clock::now();
        body();
        const auto t1 = std::chrono::steady_clock::now();
        times.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
      }
      std::sort(times.begin(), times.end());
      return times[times.size() / 2];
    };

    // 1. Forward `eval_log_psi`:
    const double cpp_fwd = measure_median_ms(2, 7, [&]() {
      core::parallel_for_walkers(
          batch_size, 1ULL, 0ULL,
          [&](std::size_t w, core::Arena& arena, core::PCG64&) {
            core::ConstMatrixView Rw(walkers.matrix_view().row_ptr(w), ne, 3, 3);
            out_psi[w] = wf.eval_log_psi(Rw, arena);
          },
          pool, nthreads);
    });
    std::printf("  %-26s | %10zu | %-11s | %9.3f ms | %8.3f ms | %8.2fx\n",
                case_name, wf.num_params(), "log_psi", cpp_fwd, jax_fwd_ms, jax_fwd_ms / cpp_fwd);

    // 2. Forward-Laplacian `eval_jet` (vs JAX `local_energy_folx`):
    const double cpp_jet = measure_median_ms(1, 5, [&]() {
      core::parallel_for_walkers(
          batch_size, 2ULL, 0ULL,
          [&](std::size_t w, core::Arena& arena, core::PCG64&) {
            core::ConstMatrixView Rw(walkers.matrix_view().row_ptr(w), ne, 3, 3);
            const auto jr = wf.eval_jet(Rw, out_grad.matrix_view().row_ptr(w), nullptr, arena);
            out_lap[w] = jr.lap_log_abs;
          },
          pool, nthreads);
    });
    std::printf("  %-26s | %10zu | %-11s | %9.3f ms | %8.3f ms | %8.2fx\n",
                case_name, wf.num_params(), "eval_jet", cpp_jet, jax_folx_ms, jax_folx_ms / cpp_jet);

    // 3. Single-electron 1-sweep (`init_single_electron` + `ne` moves, ~50% accept):
    if (jax_se_sweep_ms > 0.0 && wf.supports_single_electron()) {
      const double cpp_se = measure_median_ms(1, 5, [&]() {
        core::parallel_for_walkers(
            batch_size, 3ULL, 0ULL,
            [&](std::size_t w, core::Arena& arena, core::PCG64& wrng) {
              core::ConstMatrixView Rw(walkers.matrix_view().row_ptr(w), ne, 3, 3);
              auto st = wf.init_single_electron(Rw, arena);
              for (std::size_t e = 0; e < ne; ++e) {
                double cand[3] = {
                    st->positions(e, 0) + 0.15 * wrng.normal(),
                    st->positions(e, 1) + 0.15 * wrng.normal(),
                    st->positions(e, 2) + 0.15 * wrng.normal()};
                const PsiVal r = wf.ratio_single_electron(*st, e, cand, arena);
                if (2.0 * r.log_abs > std::log(wrng.uniform_open_closed())) {
                  wf.accept_single_electron(*st, e, cand, arena);
                }
              }
            },
            pool, nthreads);
      });
      std::printf("  %-26s | %10zu | %-11s | %9.3f ms | %8.3f ms | %8.2fx\n",
                  case_name, wf.num_params(), "1e_1sweep", cpp_se, jax_se_sweep_ms,
                  jax_se_sweep_ms / cpp_se);
    }
  };

  // Exact full-size architectures from `jax_bench_f64.json` / `docs/jax_baseline.md` (B=256, 56c):
  FermiNetConfig fn_prod;
  fn_prod.jastrow = JastrowKind::kSimpleEE;

  PsiformerConfig ps_prod;
  ps_prod.num_layers = 4;
  ps_prod.num_heads = 4;
  ps_prod.heads_dim = 64;
  ps_prod.mlp_hidden_dims = {256};
  ps_prod.use_layer_norm = true;
  ps_prod.jastrow = JastrowKind::kSimpleEE;

  // 1. He (2e, nspins=[1,1]), batch=256:
  {
    SystemSpec he;
    he.nspins = {1, 1};
    he.atoms = {Atom("He", 2, {0.0, 0.0, 0.0})};

    FermiNetWavefunction fn_he(he, fn_prod, 801ULL);
    bench_case("He (2e) FermiNet B=256", fn_he, 256, 663906, 7.5849, 52.0271, 0.0);

    PsiformerWavefunction ps_he(he, ps_prod, 802ULL);
    bench_case("He (2e) Psiformer B=256", ps_he, 256, 1596802, 25.4570, 131.9703, 0.0);
  }

  // 2. Be (4e, nspins=[2,2]), batch=256 & batch=64:
  {
    SystemSpec be;
    be.nspins = {2, 2};
    be.atoms = {Atom("Be", 4, {0.0, 0.0, 0.0})};

    FermiNetWavefunction fn_be(be, fn_prod, 803ULL);
    bench_case("Be (4e) FermiNet B=256", fn_be, 256, 680418, 20.7926, 212.4784, 66.4967);

    PsiformerWavefunction ps_be(be, ps_prod, 804ULL);
    bench_case("Be (4e) Psiformer B=64", ps_be, 64, 1613314, 18.8565, 134.9216, 0.0);
  }

  // 3. C (6e, nspins=[4,2]), batch=256:
  {
    SystemSpec c_atom;
    c_atom.nspins = {4, 2};
    c_atom.atoms = {Atom("C", 6, {0.0, 0.0, 0.0})};

    FermiNetWavefunction fn_c(c_atom, fn_prod, 805ULL);
    bench_case("C (6e) FermiNet B=256", fn_c, 256, fn_c.num_params(), 21.8100, 463.6500, 0.0);

    PsiformerWavefunction ps_c(c_atom, ps_prod, 806ULL);
    bench_case("C (6e) Psiformer B=256", ps_c, 256, ps_c.num_params(), 34.0200, 751.7000, 0.0);
  }

  if (!full_molecules) return;

  // 4. CH4 (10e, nspins=[5,5]), batch=256:
  {
    SystemSpec ch4;
    ch4.nspins = {5, 5};
    ch4.atoms = {
        Atom("C", 6, {0.0, 0.0, 0.0}),
        Atom("H", 1, { 1.1888,  1.1888,  1.1888}),
        Atom("H", 1, { 1.1888, -1.1888, -1.1888}),
        Atom("H", 1, {-1.1888,  1.1888, -1.1888}),
        Atom("H", 1, {-1.1888, -1.1888,  1.1888}),
    };

    FermiNetWavefunction fn_ch4(ch4, fn_prod, 807ULL);
    bench_case("CH4 (10e) FermiNet B=256", fn_ch4, 256, fn_ch4.num_params(), 36.6900, 564.9000, 0.0);

    PsiformerWavefunction ps_ch4(ch4, ps_prod, 808ULL);
    bench_case("CH4 (10e) Psiformer B=256", ps_ch4, 256, ps_ch4.num_params(), 63.8900, 1518.8500, 0.0);
  }

  // 5. N2 (14e, nspins=[7,7]), batch=256:
  {
    SystemSpec n2;
    n2.nspins = {7, 7};
    n2.atoms = {
        Atom("N", 7, {0.0, 0.0, -1.037}),
        Atom("N", 7, {0.0, 0.0,  1.037}),
    };

    FermiNetWavefunction fn_n2(n2, fn_prod, 809ULL);
    bench_case("N2 (14e) FermiNet B=256", fn_n2, 256, fn_n2.num_params(), 63.8100, 1164.5000, 0.0);

    PsiformerWavefunction ps_n2(n2, ps_prod, 810ULL);
    bench_case("N2 (14e) Psiformer B=256", ps_n2, 256, ps_n2.num_params(), 95.2300, 4017.8000, 0.0);
  }
}

void run_spinor_bounds_tests() {
  std::printf("\n=== [P0.5a] Testing Spinor Marginalization Cap & ne=34 Stack Safety ===\n");
  SystemSpec big_sys;
  big_sys.atoms = {Atom("Ar", 18, {-2.0, 0.0, 0.0}), Atom("S", 16, {2.0, 0.0, 0.0})};
  big_sys.nspins = {17, 17};
  const std::size_t ne = big_sys.num_electrons();
  const std::size_t D = 3 * ne;

  SpinorConfig scfg;
  scfg.backbone = "psiformer";
  scfg.determinants = 1;
  scfg.num_layers = 1;
  scfg.num_heads = 1;
  scfg.heads_dim = 4;
  scfg.mlp_hidden_dims = {8};
  scfg.jastrow = JastrowKind::kSimpleEE;
  SpinorWavefunction wf(big_sys, scfg, 123ULL);

  core::Arena arena(16ULL << 20);
  core::ThreadArenaPool pool(16ULL << 20, 2);
  core::Tensor<double> walkers({2, D});
  core::Tensor<double> spins({2, ne});
  core::PCG64 rng(456ULL);
  rng.fill_normal(walkers.data(), walkers.size(), 0.0, 1.0);
  for (std::size_t b = 0; b < 2; ++b) {
    for (std::size_t i = 0; i < ne; ++i) {
      spins(b, i) = (i < 17) ? 1.0 : -1.0;
    }
  }

  // 1. Forward & Jet at ne = 34 (> 32) without stack OOB
  {
    core::ConstMatrixView R0(walkers.matrix_view().row_ptr(0), ne, 3);
    const PsiVal pv = wf.eval_log_psi(R0, arena);
    std::vector<double> g_la(D, 0.0), g_ph(D, 0.0);
    const JetEvalResult jr = wf.eval_jet(R0, g_la.data(), g_ph.data(), arena);
    CHECK_TRUE(std::isfinite(pv.log_abs) && std::isfinite(jr.lap_log_abs));
  }

  // 2. Reject marginal_spin_max_electrons > kMaxMarginalSpinElectrons (20)
  {
    SpinorMcmcConfig bad_cfg;
    bad_cfg.steps = 1;
    bad_cfg.marginalize_spins = true;
    bad_cfg.marginal_spin_max_electrons = kMaxMarginalSpinElectrons + 1;
    bool threw = false;
    try {
      (void)run_spinor_mcmc_batch(wf, walkers.matrix_view(), spins.matrix_view(),
                                  bad_cfg, 789ULL, 0ULL, pool, 1);
    } catch (const std::invalid_argument&) {
      threw = true;
    }
    CHECK_TRUE(threw);
  }

  // 3. ne=34 with marginal_spin_max_electrons=8 safely uses Woodbury instead of 2^34
  {
    SpinorMcmcConfig ok_cfg;
    ok_cfg.steps = 2;
    ok_cfg.marginalize_spins = true;
    ok_cfg.marginal_spin_max_electrons = 8;
    const auto stats = run_spinor_mcmc_batch(wf, walkers.matrix_view(), spins.matrix_view(),
                                             ok_cfg, 790ULL, 1ULL, pool, 1);
    CHECK_TRUE(stats.pmove >= 0.0 && stats.pmove <= 1.0 &&
               stats.spin_pmove >= 0.0 && stats.spin_pmove <= 1.0);
  }
  std::printf("  [PASS] Spinor P0.5a bounds & ne=34 stack safety\n");
}

}  // namespace

int main(int argc, char** argv) {
  std::string golden_dir = FERMINET_GOLDEN_DATA_DIR;
  bool run_bench = true;
  bool bench_full = false;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--no-bench") {
      run_bench = false;
    } else if (arg == "--bench-full") {
      run_bench = true;
      bench_full = true;
    } else {
      golden_dir = arg;
    }
  }

  try {
    run_golden_parity_tests(golden_dir);
    run_envelope_pbc_sto_tests();
    run_advanced_architecture_tests();
    run_symmetry_and_excited_state_tests();
    run_spinor_bounds_tests();
    if (run_bench) {
      run_speed_benchmarks(bench_full);
    }
  } catch (const std::exception& ex) {
    std::fprintf(stderr, "\n[FATAL EXCEPTION] %s\n", ex.what());
    return 1;
  }

  if (g_failures == 0) {
    std::printf("\n[ALL TESTS PASSED] 0 failures in test_net.\n");
    return 0;
  }
  std::fprintf(stderr, "\n[FAILED] %d checks failed in test_net.\n", g_failures);
  return 1;
}
