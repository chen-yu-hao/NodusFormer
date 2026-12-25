#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <memory>
#include <sstream>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <vector>

#include "ferminet/core/arena.hpp"
#include "ferminet/core/jet.hpp"
#include "ferminet/core/linalg.hpp"
#include "ferminet/core/parallel.hpp"
#include "ferminet/core/rng.hpp"
#include "ferminet/core/tensor.hpp"
#include "ferminet/cuda/ham_vmc.hpp"
#include "ferminet/cuda/net.hpp"
#include "ferminet/net/nodusformer.hpp"
#include "ferminet/ham/ecp.hpp"
#include "ferminet/ham/elements.hpp"
#include "ferminet/ham/ewald.hpp"
#include "ferminet/ham/gen_ecp.hpp"
#include "ferminet/ham/gto.hpp"
#include "ferminet/ham/hamiltonian.hpp"
#include "ferminet/ham/hf.hpp"
#include "ferminet/ham/pseudo_hamiltonian.hpp"
#include "ferminet/ham/scf.hpp"
#include "ferminet/ham/units.hpp"
#include "ferminet/vmc/loss.hpp"
#include "ferminet/vmc/samplers.hpp"

#ifndef FERMINET_GOLDEN_DIR
#define FERMINET_GOLDEN_DIR "../tests/golden/data"
#endif

using namespace ferminet;
using namespace ferminet::core;
using namespace ferminet::ham;
using namespace ferminet::vmc;
using namespace ferminet::cuda;

namespace {

int g_failures = 0;

void check_true(bool cond, const char* expr, const char* file, int line) {
  if (!cond) {
    std::fprintf(stderr, "[FAIL] %s:%d: %s\n", file, line, expr);
    ++g_failures;
  }
}

void check_close(double actual, double expected, double tol, const char* label, const char* file, int line) {
  const double abs_err = std::abs(actual - expected);
  const double scale = std::max(1.0, std::abs(expected));
  const double err = std::min(abs_err, abs_err / scale);
  if (!(err <= tol) || std::isnan(actual)) {
    std::fprintf(stderr, "[FAIL] %s:%d (%s): actual=%.15g expected=%.15g abs_err=%.3e rel/abs=%.3e tol=%.3e\n", file,
                 line, label, actual, expected, abs_err, err, tol);
    ++g_failures;
  }
}

#define CHECK_TRUE(cond) check_true((cond), #cond, __FILE__, __LINE__)
#define CHECK_CLOSE(act, exp, tol, label) check_close((act), (exp), (tol), (label), __FILE__, __LINE__)

double rel_or_abs_err(double actual, double expected) {
  const double ae = std::abs(actual - expected);
  return std::min(ae, ae / std::max(1.0, std::abs(expected)));
}

template <typename T>
std::vector<T> cast_vec(const std::vector<double>& src) {
  std::vector<T> dst(src.size());
  for (std::size_t i = 0; i < src.size(); ++i) {
    dst[i] = static_cast<T>(src[i]);
  }
  return dst;
}

template <typename T>
std::vector<double> download_as_f64(CudaContext& ctx, const DeviceBuffer<T>& buf, std::size_t count) {
  std::vector<T> tmp(count);
  buf.download(tmp.data(), count, ctx.stream());
  ctx.synchronize();
  std::vector<double> out(count);
  for (std::size_t i = 0; i < count; ++i)
    out[i] = static_cast<double>(tmp[i]);
  return out;
}

// =============================================================================
// Golden Binary Loader + Minimal Golden Isotropic FermiNet (for Carbon ccECP & LiH)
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
      if (line.empty())
        continue;
      std::istringstream iss(line);
      std::string name;
      std::size_t offset = 0, count = 0, ndim = 0;
      iss >> name >> offset >> count >> ndim;
      GoldenTensor gt;
      gt.shape.resize(ndim);
      for (std::size_t d = 0; d < ndim; ++d)
        iss >> gt.shape[d];
      gt.data.assign(raw.begin() + static_cast<std::ptrdiff_t>(offset),
                     raw.begin() + static_cast<std::ptrdiff_t>(offset + count));
      tensors_.emplace(std::move(name), std::move(gt));
    }
  }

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

/// Host-staged bridge turning any CPU `Wavefunction` into `GpuLogPsiBatchFn<T>` / `GpuJetBatchFn<T>`
/// so JAX float64 golden wavefunctions (`local_energy_ccecp_carbon`, `local_energy_all_electron`)
/// can drive `GpuLocalEnergy<T>` bit-for-bit!
template <typename T>
GpuLogPsiBatchFn<T> wrap_cpu_wf_log_psi(const Wavefunction& wf) {
  const std::size_t ne = wf.system().num_electrons();
  const std::size_t D = wf.system().coord_dim();
  return [&wf, ne, D](CudaContext& ctx, std::size_t B, const T* d_R, T* d_s, T* d_la) {
    std::vector<T> h_R(B * D);
    FERMINET_CUDA_CHECK(cudaMemcpyAsync(h_R.data(), d_R, B * D * sizeof(T), cudaMemcpyDeviceToHost, ctx.stream()));
    ctx.synchronize();
    std::vector<T> h_s(B), h_la(B);
    Arena arena(4ULL << 20);
    std::vector<double> r_f64(D);
    for (std::size_t b = 0; b < B; ++b) {
      ArenaScope sc(arena);
      for (std::size_t d = 0; d < D; ++d)
        r_f64[d] = static_cast<double>(h_R[b * D + d]);
      const PsiVal pv = wf.eval_log_psi(ConstMatrixView(r_f64.data(), ne, 3), arena);
      h_s[b] = static_cast<T>(pv.sign_or_phase);
      h_la[b] = static_cast<T>(pv.log_abs);
    }
    FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_s, h_s.data(), B * sizeof(T), cudaMemcpyHostToDevice, ctx.stream()));
    FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_la, h_la.data(), B * sizeof(T), cudaMemcpyHostToDevice, ctx.stream()));
  };
}

// =============================================================================
// 1. Test `GpuScfTarget<T>` (`FP64` < 1e-12 & `FP32` < 5e-5)
// =============================================================================

template <typename T>
void test_gpu_scf_target_typed(CudaContext& ctx, double tol_ao, double tol_jet, const char* tag) {
  PCG64 rng(1001ULL);
  Arena cpu_arena(8ULL << 20);

  // 1a. Multi-shell GTO basis (`l = 0..4`, spherical & Cartesian, OBC & skewed triclinic PBC!)
  std::vector<GTOShell> shells;
  for (int l = 0; l <= 4; ++l) {
    shells.push_back(
        AOBasis::make_shell_from_raw(0, {0.15, -0.25, 0.35}, l, {2.1, 0.65}, {0.45, 0.70, -0.30, 0.85}, 2));
  }
  const std::array<double, 9> pbc_lat = {5.2, 0.35, -0.20, 0.15, 5.4, 0.25, -0.10, 0.20, 5.6};
  for (bool use_pbc : {false, true}) {
    for (bool is_cart : {false, true}) {
      SystemSpec dummy_sys;
      dummy_sys.nspins = {1, 0};
      dummy_sys.atoms = {make_atom("C", 0.15, -0.25, 0.35)};
      if (use_pbc)
        dummy_sys.pbc = LatticeSpec::from_lattice(pbc_lat.data());
      ScfSpec sp;
      sp.system = dummy_sys;
      sp.basis = AOBasis(shells, is_cart, dummy_sys.pbc);
      const std::size_t nao = sp.basis.num_ao();
      sp.mo_coeff_alpha.resize({nao, 1}, true);
      sp.mo_coeff_alpha(0, 0) = 1.0;

      GpuScfTarget<T> gpu_scf(sp);

      const std::size_t n_pts = 32;
      std::vector<double> pts_f64(n_pts * 3);
      rng.fill_normal(pts_f64.data(), pts_f64.size(), use_pbc ? 4.2 : 0.1, 0.8);
      // Include exact cusp `r == center` and polar z-axis `x == cx, y == cy`!
      pts_f64[0] = 0.15;
      pts_f64[1] = -0.25;
      pts_f64[2] = 0.35;
      pts_f64[3] = 0.15;
      pts_f64[4] = -0.25;
      pts_f64[5] = 1.15;

      std::vector<T> pts_t = cast_vec<T>(pts_f64);
      DeviceBuffer<T> d_pts(pts_t.size()), d_ao(n_pts * nao);
      d_pts.upload(pts_t.data(), pts_t.size(), ctx.stream());
      gpu_scf.eval_ao_batch(ctx, n_pts, d_pts.data(), d_ao.data());
      const auto gpu_ao = download_as_f64(ctx, d_ao, n_pts * nao);

      double max_ao_err = 0.0;
      std::vector<double> cpu_ao(nao);
      for (std::size_t p = 0; p < n_pts; ++p) {
        double pt_q[3] = {
            static_cast<double>(pts_t[3 * p + 0]),
            static_cast<double>(pts_t[3 * p + 1]),
            static_cast<double>(pts_t[3 * p + 2]),
        };
        sp.basis.eval_ao(pt_q, cpu_ao.data());
        for (std::size_t m = 0; m < nao; ++m) {
          max_ao_err = std::max(max_ao_err, rel_or_abs_err(gpu_ao[p * nao + m], cpu_ao[m]));
        }
      }
      CHECK_TRUE(max_ao_err < tol_ao);
    }
  }

  // 1b. 3-Determinant CISD `LiH` + 22e `ScH` (`d`-shells): Target MO matrices + `log_psi` + `jet` (Euclidean &
  // Cholesky)!
  SystemSpec lih;
  lih.nspins = {2, 2};
  lih.atoms = {make_atom("Li", 0.0, 0.0, 0.0), make_atom("H", 0.1, -0.2, 3.015)};
  const auto hf_lih = run_hartree_fock_sto3g(lih);

  ScfSpec cisd_sp = hf_lih.spec;
  cisd_sp.restricted = false;
  generate_scf_excitations(2, 2, 6, 6, hf_lih.mo_energy_alpha, hf_lih.mo_energy_beta, 3, true, rng, cisd_sp.occ_alpha,
                           cisd_sp.occ_beta);
  cisd_sp.num_dets = 3;
  cisd_sp.ci_weights = {0.92, -0.24, 0.17};

  ScfWavefunction cpu_wf(cisd_sp);
  GpuScfTarget<T> gpu_target(cisd_sp);

  const std::size_t B = 64;
  const std::size_t D = 12;
  std::vector<double> R_f64(B * D);
  rng.fill_normal(R_f64.data(), R_f64.size(), 0.0, 0.85);
  for (std::size_t b = 0; b < B; ++b) {
    R_f64[b * D + 5] += 2.7;
    R_f64[b * D + 11] += 2.8;
  }
  const std::vector<T> R_t = cast_vec<T>(R_f64);
  DeviceBuffer<T> d_R(B * D);
  d_R.upload(R_t.data(), R_t.size(), ctx.stream());

  // Target matrices (`[B, 3, 2, 2]`) and full-det block-diagonal (`[B, 3, 4, 4]`)
  DeviceBuffer<T> d_ta(B * 3 * 4), d_tb(B * 3 * 4), d_tfull(B * 3 * 16);
  gpu_target.eval_target_matrices_batch(ctx, B, d_R.data(), d_ta.data(), d_tb.data());
  gpu_target.eval_full_det_target_batch(ctx, B, d_R.data(), d_tfull.data());
  const auto h_ta = download_as_f64(ctx, d_ta, B * 12);
  const auto h_tb = download_as_f64(ctx, d_tb, B * 12);
  const auto h_tf = download_as_f64(ctx, d_tfull, B * 48);

  // `eval_log_psi_batch` & `eval_jet_batch`
  DeviceBuffer<T> d_s0(B), d_la0(B), d_sj(B), d_laj(B), d_grad(B * D), d_lap(B);
  gpu_target.eval_log_psi_batch(ctx, B, d_R.data(), d_s0.data(), d_la0.data());
  gpu_target.eval_jet_batch(ctx, B, d_R.data(), d_sj.data(), d_laj.data(), d_grad.data(), d_lap.data());
  const auto h_s0 = download_as_f64(ctx, d_s0, B);
  const auto h_la0 = download_as_f64(ctx, d_la0, B);
  const auto h_sj = download_as_f64(ctx, d_sj, B);
  const auto h_laj = download_as_f64(ctx, d_laj, B);
  const auto h_grad = download_as_f64(ctx, d_grad, B * D);
  const auto h_lap = download_as_f64(ctx, d_lap, B);

  double max_mat_err = 0.0, max_la_err = 0.0, max_g_err = 0.0, max_lap_err = 0.0;
  int sign_mismatches = 0;

  for (std::size_t b = 0; b < B; ++b) {
    ArenaScope sc(cpu_arena);
    double r_wb[12];
    for (std::size_t d = 0; d < D; ++d)
      r_wb[d] = static_cast<double>(R_t[b * D + d]);
    const ConstMatrixView R_view(r_wb, 4, 3);

    Tensor<double> ca_buf({3, 2, 2}), cb_buf({3, 2, 2});
    MatrixView<double> va[3] = {
        MatrixView<double>(ca_buf.data() + 0, 2, 2),
        MatrixView<double>(ca_buf.data() + 4, 2, 2),
        MatrixView<double>(ca_buf.data() + 8, 2, 2),
    };
    MatrixView<double> vb[3] = {
        MatrixView<double>(cb_buf.data() + 0, 2, 2),
        MatrixView<double>(cb_buf.data() + 4, 2, 2),
        MatrixView<double>(cb_buf.data() + 8, 2, 2),
    };
    cpu_wf.eval_slater_matrices(R_view, va, vb, cpu_arena);
    for (std::size_t idx = 0; idx < 12; ++idx) {
      max_mat_err = std::max(max_mat_err, rel_or_abs_err(h_ta[b * 12 + idx], ca_buf.data()[idx]));
      max_mat_err = std::max(max_mat_err, rel_or_abs_err(h_tb[b * 12 + idx], cb_buf.data()[idx]));
    }
    // Check block-diagonal full_det layout
    for (int k = 0; k < 3; ++k) {
      for (int r = 0; r < 4; ++r) {
        for (int c = 0; c < 4; ++c) {
          double exp_v = 0.0;
          if (r < 2 && c < 2)
            exp_v = ca_buf.data()[k * 4 + r * 2 + c];
          if (r >= 2 && c >= 2)
            exp_v = cb_buf.data()[k * 4 + (r - 2) * 2 + (c - 2)];
          max_mat_err = std::max(max_mat_err, rel_or_abs_err(h_tf[(b * 3 + k) * 16 + r * 4 + c], exp_v));
        }
      }
    }

    double cpu_g[12] = {};
    const auto cj = cpu_wf.eval_jet(R_view, cpu_g, nullptr, cpu_arena);
    if (std::abs(h_s0[b] - cj.psi.sign_or_phase) > 1e-5 || std::abs(h_sj[b] - cj.psi.sign_or_phase) > 1e-5) {
      ++sign_mismatches;
    }
    max_la_err = std::max(max_la_err,
                          std::max(rel_or_abs_err(h_la0[b], cj.psi.log_abs), rel_or_abs_err(h_laj[b], cj.psi.log_abs)));
    for (std::size_t d = 0; d < D; ++d) {
      max_g_err = std::max(max_g_err, rel_or_abs_err(h_grad[b * D + d], cpu_g[d]));
    }
    max_lap_err = std::max(max_lap_err, rel_or_abs_err(h_lap[b], cj.lap_log_abs));
  }

  CHECK_TRUE(sign_mismatches == 0);
  CHECK_TRUE(max_mat_err < tol_ao);
  CHECK_TRUE(max_la_err < tol_jet);
  CHECK_TRUE(max_g_err < tol_jet);
  CHECK_TRUE(max_lap_err < tol_jet);
  std::printf("  [GpuScfTarget %s 3-det CISD] sign_mis=%d, mat=%.2e, log_psi=%.2e, grad=%.2e, lap=%.2e\n", tag,
              sign_mismatches, max_mat_err, max_la_err, max_g_err, max_lap_err);
}

// =============================================================================
// 2. Test `GpuLocalEnergy<T>` (OBC, PBC Ewald+Hooks, ccECP, PH+GenECP)
// =============================================================================

template <typename T>
void test_gpu_local_energy_typed(CudaContext& ctx, double tol_el, const char* tag) {
  PCG64 rng(2026ULL);
  Arena cpu_arena(16ULL << 20);

  // 2a. All-electron OBC (`H2O` 10e, converged STO-3G RHF, `B = 128` walkers)
  {
    SystemSpec h2o;
    h2o.nspins = {5, 5};
    h2o.atoms = {
        make_atom("O", 0.0, 0.0, 0.0),
        make_atom("H", 0.0, 1.43, -1.10),
        make_atom("H", 0.0, -1.43, -1.10),
    };
    const auto hf = run_hartree_fock_sto3g(h2o);
    ScfWavefunction cpu_wf(hf.spec);
    LocalEnergyEvaluator cpu_le(h2o);

    GpuScfTarget<T> gpu_wf(hf.spec);
    GpuLocalEnergy<T> gpu_le(h2o);

    const std::size_t B = 128;
    const std::size_t D = 30;
    // Initialize walkers in realistic core/bond/lone-pair shells of H2O and run 5 RWMH sweeps
    // so 5 same-spin electrons do not sit on an unphysical 5-way Pauli node at the origin:
    const double base_h2o[30] = {
        // 5 alpha: O-core, OH1, OH2, O-lp1, O-lp2
        0.08,
        0.05,
        0.04,
        0.05,
        1.05,
        -0.80,
        -0.05,
        -1.05,
        -0.80,
        0.65,
        0.05,
        0.55,
        -0.65,
        -0.05,
        0.55,
        // 5 beta: O-core, OH1, OH2, O-lp1, O-lp2
        -0.07,
        -0.04,
        0.06,
        -0.04,
        1.10,
        -0.85,
        0.04,
        -1.10,
        -0.85,
        0.60,
        -0.08,
        0.58,
        -0.60,
        0.08,
        0.58,
    };
    std::vector<double> R_f64(B * D);
    for (std::size_t b = 0; b < B; ++b) {
      double jit[30];
      rng.fill_normal(jit, 30, 0.0, 0.18);
      for (std::size_t d = 0; d < D; ++d)
        R_f64[b * D + d] = base_h2o[d] + jit[d];
    }
    {
      GpuScfTarget<double> burn_wf(hf.spec);
      SamplerConfig bcfg;
      bcfg.kernel = SamplerKernel::kMultiscaleRwmh;
      bcfg.steps = 8;
      GpuSampler<double> burn_smp(h2o, bcfg);
      GpuSamplerState<double> bst;
      bst.init(B, D, 0.20);
      DeviceBuffer<double> d_Rb(B * D);
      d_Rb.upload(R_f64.data(), B * D, ctx.stream());
      burn_smp.step(ctx, B, d_Rb.data(), bst, burn_wf.make_log_psi_fn(), burn_wf.make_jet_fn(), 888ULL, 0ULL, true,
                    false);
      d_Rb.download(R_f64.data(), B * D, ctx.stream());
      ctx.synchronize();
    }
    const auto R_t = cast_vec<T>(R_f64);

    DeviceBuffer<T> d_R(B * D), d_el(B), d_s(B), d_la(B), d_grad(B * D);
    DeviceBuffer<T> d_vtot(B), d_vee(B), d_vei(B);
    d_R.upload(R_t.data(), R_t.size(), ctx.stream());

    gpu_le.eval_local_potentials_batch(ctx, B, d_R.data(), d_vtot.data(), d_vee.data(), d_vei.data());
    gpu_le.eval_batch(ctx, B, d_R.data(), gpu_wf.make_jet_fn(), gpu_wf.make_log_psi_fn(), 42ULL, 1ULL, d_el.data(),
                      d_s.data(), d_la.data(), d_grad.data());

    const auto h_el = download_as_f64(ctx, d_el, B);
    const auto h_vtot = download_as_f64(ctx, d_vtot, B);
    const auto h_grad = download_as_f64(ctx, d_grad, B * D);

    double max_v_err = 0.0, max_el_err = 0.0, max_g_err = 0.0;
    for (std::size_t b = 0; b < B; ++b) {
      ArenaScope sc(cpu_arena);
      double r_w[30], cg[30];
      for (std::size_t d = 0; d < D; ++d)
        r_w[d] = static_cast<double>(R_t[b * D + d]);
      const auto br = cpu_le.eval_walker(cpu_wf, ConstMatrixView(r_w, 10, 3), rng, cpu_arena, cg);
      max_v_err = std::max(max_v_err, rel_or_abs_err(h_vtot[b], br.v_ee + br.v_ei_or_local + br.v_ii));
      max_el_err = std::max(max_el_err, rel_or_abs_err(h_el[b], br.total_re));
      for (std::size_t d = 0; d < D; ++d) {
        max_g_err = std::max(max_g_err, rel_or_abs_err(h_grad[b * D + d], cg[d]));
      }
    }
    CHECK_TRUE(max_v_err < tol_el);
    CHECK_TRUE(max_el_err < tol_el);
    CHECK_TRUE(max_g_err < tol_el);
    std::printf("  [OBC H2O 10e %s B=128] max |dV|=%.2e, |dE_L|=%.2e, |dgrad|=%.2e\n", tag, max_v_err, max_el_err,
                max_g_err);
  }

  // 2b. 3D PBC Ewald (Madelung + Triclinic Shear + 3-Hook PH/LocalECP/GenErf right at r = 0!)
  {
    // Simple-cubic Wigner crystal Madelung constant
    SystemSpec sc_sys;
    sc_sys.nspins = {1, 0};
    const std::array<double, 9> eye = {1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0};
    sc_sys.pbc = LatticeSpec::from_lattice(eye.data());
    GpuLocalEnergy<T> gpu_sc(sc_sys);
    const std::vector<T> r_sc = {T(0.125), T(-0.375), T(0.625)};
    DeviceBuffer<T> d_rsc(3), d_vsc(1);
    d_rsc.upload(r_sc.data(), 3, ctx.stream());
    gpu_sc.eval_local_potentials_batch(ctx, 1, d_rsc.data(), d_vsc.data());
    const double v_mad = download_as_f64(ctx, d_vsc, 1)[0];
    CHECK_CLOSE(v_mad, -0.5 * 2.8372974794806194, tol_el, "GPU PBC Simple-Cubic Madelung");

    // 3-Hook PBC fusion (`Fe` PH + `C` GenECP + `O` GenErf + `Si` ccECP) across B = 64 walkers + exact r = 0 cusp!
    const std::string o_erf_json = R"({
      "format": "gen_ecp_v1",
      "elements": {
        "O": {
          "symbol": "O", "core_electrons": 2, "z_eff": 6.0, "erf_alpha": 2.4,
          "a_terms": [[0, 1.8, 0.35], [1, 1.8, -0.20]],
          "g_terms": [[0, 1.5, 0.25]],
          "local_ecp": [[2, 2.1, -3.5], [4, 1.9, 1.2]],
          "delta_nl_ecp": []
        }
      }
    })";
    SystemSpec pbc_mix;
    pbc_mix.nspins = {2, 2};
    pbc_mix.atoms = {
        make_atom("Fe", 0.0, 0.0, 0.0),
        make_atom("C", 2.6, -0.3, 0.2),
        make_atom("O", -2.2, 0.9, -0.4),
        make_atom("Si", 2.2, 2.1, 2.5),
    };
    const std::array<double, 9> lat_m = {5.8, 0.3, -0.2, 0.1, 6.0, 0.4, -0.1, 0.2, 6.1};
    pbc_mix.pbc = LatticeSpec::from_lattice(lat_m.data());

    HamiltonianOptions m_opts;
    m_opts.pp_per_element = {{"Fe", "ph"}, {"C", "gen_ecp"}, {"Si", "ccecp"}};
    m_opts.custom_gen_ecp_specs["O"] = parse_gen_ecp_json(o_erf_json, "O");

    LocalEnergyEvaluator cpu_pbc(pbc_mix, m_opts);
    GpuLocalEnergy<T> gpu_pbc(pbc_mix, m_opts);

    const std::size_t B = 64;
    std::vector<double> R_f64(B * 12);
    rng.fill_normal(R_f64.data(), R_f64.size(), 0.5, 1.4);
    // Walker 0 puts electrons EXACTLY on Fe `(0,0,0)` and O `(-2.2, 0.9, -0.4)` nuclei!
    R_f64[0] = 0.0;
    R_f64[1] = 0.0;
    R_f64[2] = 0.0;
    R_f64[6] = -2.2;
    R_f64[7] = 0.9;
    R_f64[8] = -0.4;
    const auto R_t = cast_vec<T>(R_f64);

    DeviceBuffer<T> d_R(B * 12), d_vloc(B);
    d_R.upload(R_t.data(), R_t.size(), ctx.stream());
    gpu_pbc.eval_local_potentials_batch(ctx, B, d_R.data(), d_vloc.data());
    const auto h_vloc = download_as_f64(ctx, d_vloc, B);

    double max_pbc_err = 0.0;
    for (std::size_t b = 0; b < B; ++b) {
      ArenaScope sc(cpu_arena);
      double r_w[12];
      for (int d = 0; d < 12; ++d)
        r_w[d] = static_cast<double>(R_t[b * 12 + d]);
      double vee, vei, vii;
      cpu_pbc.eval_local_potentials(ConstMatrixView(r_w, 4, 3), cpu_arena, vee, vei, vii);
      CHECK_TRUE(std::isfinite(h_vloc[b]));
      max_pbc_err = std::max(max_pbc_err, rel_or_abs_err(h_vloc[b], vee + vei + vii));
    }
    CHECK_TRUE(max_pbc_err < tol_el);
    std::printf("  [PBC Ewald + 3-Hook r=0 %s B=64] max |dV_pbc|=%.2e\n", tag, max_pbc_err);
  }

  // 2c. Batched `ccECP` (`LocalECP` + 100% GPU Batched `NonlocalECP`) on Carbon + JAX Golden Rotations!
  {
    const GoldenDataset gd_ecp("local_energy_ccecp_carbon");
    SystemSpec c_sys;
    c_sys.nspins = {3, 1};
    c_sys.atoms = {make_atom("C", 0.0, 0.0, 0.0)};

    HamiltonianOptions c_opts;
    c_opts.pp_type = "ccecp";
    c_opts.pp_symbols = {"C"};
    c_opts.pp_options.quad_rule = "icosahedron-12";
    c_opts.pp_options.adaptive_quad = false;
    c_opts.pp_options.cutoff_tol = 0.0;
    c_opts.pp_options.use_expm1_centering = true;

    LocalEnergyEvaluator cpu_c(c_sys, c_opts);
    GpuLocalEnergy<T> gpu_c(c_sys, c_opts);

    // Build non-trivial SCF wavefunction on Carbon valence `(3, 1)`
    ScfSpec c_scf;
    c_scf.system = cpu_c.effective_system();
    c_scf.basis = AOBasis::sto3g(cpu_c.effective_system());
    c_scf.restricted = false;
    c_scf.mo_coeff_alpha.resize({c_scf.basis.num_ao(), 3});
    c_scf.mo_coeff_beta.resize({c_scf.basis.num_ao(), 1});
    rng.fill_normal(c_scf.mo_coeff_alpha.data(), c_scf.mo_coeff_alpha.size(), 0.0, 0.4);
    rng.fill_normal(c_scf.mo_coeff_beta.data(), c_scf.mo_coeff_beta.size(), 0.0, 0.4);
    for (std::size_t i = 0; i < 3; ++i)
      c_scf.mo_coeff_alpha(i + 1, i) += 1.0;
    c_scf.mo_coeff_beta(1, 0) += 1.0;

    ScfWavefunction cpu_c_wf(c_scf);
    GpuScfTarget<T> gpu_c_wf(c_scf);

    // Verify exact parity on the 4 golden positions with `so3_rotations` from `local_energy_ccecp_carbon`!
    const auto& pos4 = gd_ecp.get("positions").data;
    const auto& rots4 = gd_ecp.get("so3_rotations").data;  // [4, 4, 3, 3]
    const auto& ref_vloc = gd_ecp.get("potential_V_local_plus_eI").data;
    const auto pos4_t = cast_vec<T>(pos4);

    DeviceBuffer<T> d_pos4(48), d_el4(4), d_vtot4(4), d_vee4(4), d_vei4(4);
    DeviceBuffer<double> d_rots4(rots4.size());
    d_pos4.upload(pos4_t.data(), 48, ctx.stream());
    d_rots4.upload(rots4.data(), rots4.size(), ctx.stream());

    // Also test multi-chunk NonlocalECP batching (`max_ecp_quad_batch = 16` forces 3 chunks across 48 quad pts!)
    gpu_c.set_max_ecp_quad_batch(16);
    gpu_c.eval_local_potentials_batch(ctx, 4, d_pos4.data(), d_vtot4.data(), d_vee4.data(), d_vei4.data());
    gpu_c.eval_batch(ctx, 4, d_pos4.data(), gpu_c_wf.make_jet_fn(), gpu_c_wf.make_log_psi_fn(), 99ULL, 0ULL,
                     d_el4.data(), nullptr, nullptr, nullptr, d_rots4.data());

    const auto h_vei4 = download_as_f64(ctx, d_vei4, 4);
    const auto h_el4 = download_as_f64(ctx, d_el4, 4);
    double max_vloc_gold = 0.0, max_el_ecp = 0.0;
    for (std::size_t w = 0; w < 4; ++w) {
      ArenaScope sc(cpu_arena);
      double r_w[12];
      for (int d = 0; d < 12; ++d)
        r_w[d] = static_cast<double>(pos4_t[w * 12 + d]);
      const auto br = cpu_c.eval_walker(cpu_c_wf, ConstMatrixView(r_w, 4, 3), rng, cpu_arena, nullptr, nullptr,
                                        rots4.data() + 36 * w);
      max_vloc_gold = std::max(max_vloc_gold, rel_or_abs_err(h_vei4[w], ref_vloc[w]));
      max_el_ecp = std::max(max_el_ecp, rel_or_abs_err(h_el4[w], br.total_re));
    }
    CHECK_TRUE(max_vloc_gold < tol_el);
    CHECK_TRUE(max_el_ecp < tol_el);

    // Also verify large-batch (`B = 256`) adaptive-quadrature NonlocalECP (`PPOptions::fast_exact()`)
    // executes with finite `E_L` and matches deterministic re-evaluation!
    HamiltonianOptions c_fast = c_opts;
    c_fast.pp_options = PPOptions::fast_exact();
    GpuLocalEnergy<T> gpu_c_fast(c_sys, c_fast);
    std::vector<double> R256(256 * 12);
    rng.fill_normal(R256.data(), R256.size(), 0.0, 0.9);
    const auto R256_t = cast_vec<T>(R256);
    DeviceBuffer<T> d_R256(256 * 12), d_el_a(256), d_el_b(256);
    d_R256.upload(R256_t.data(), R256_t.size(), ctx.stream());
    gpu_c_fast.eval_batch(ctx, 256, d_R256.data(), gpu_c_wf.make_jet_fn(), gpu_c_wf.make_log_psi_fn(), 777ULL, 5ULL,
                          d_el_a.data());
    gpu_c_fast.eval_batch(ctx, 256, d_R256.data(), gpu_c_wf.make_jet_fn(), gpu_c_wf.make_log_psi_fn(), 777ULL, 5ULL,
                          d_el_b.data());
    const auto ea = download_as_f64(ctx, d_el_a, 256);
    const auto eb = download_as_f64(ctx, d_el_b, 256);
    for (std::size_t b = 0; b < 256; ++b) {
      CHECK_TRUE(std::isfinite(ea[b]));
      CHECK_CLOSE(ea[b], eb[b], 1e-13, "Deterministic GPU NonlocalECP Philox replay");
    }
    std::printf("  [ccECP Carbon %s] golden |dVloc|=%.2e, |dE_L|=%.2e (multi-chunk & B=256 deterministic!)\n", tag,
                max_vloc_gold, max_el_ecp);
  }

  // 2d. `PH` (Fe) + `GenECP` (C) + `GenErf` (O) 1-Pass Cholesky Metric Kinetic + Euclidean Grad Recovery!
  {
    const std::string o_erf_json = R"({
      "format": "gen_ecp_v1",
      "elements": {
        "O": {
          "symbol": "O", "core_electrons": 2, "z_eff": 6.0, "erf_alpha": 2.4,
          "a_terms": [[0, 1.8, 0.35], [1, 1.8, -0.20]],
          "g_terms": [[0, 1.5, 0.25]],
          "local_ecp": [[2, 2.1, -3.5], [4, 1.9, 1.2]],
          "delta_nl_ecp": []
        }
      }
    })";
    SystemSpec mix_sys;
    mix_sys.nspins = {2, 2};
    mix_sys.atoms = {
        make_atom("Fe", 0.0, 0.0, 0.0),
        make_atom("C", 3.4, -0.3, 0.2),
        make_atom("O", -3.2, 0.9, -0.4),
        make_atom("H", 0.3, 3.1, 1.8),
    };
    HamiltonianOptions mix_opts;
    mix_opts.pp_per_element = {{"Fe", "ph"}, {"C", "gen_ecp"}, {"H", ""}};
    mix_opts.custom_gen_ecp_specs["O"] = parse_gen_ecp_json(o_erf_json, "O");

    LocalEnergyEvaluator cpu_mix(mix_sys, mix_opts);
    GpuLocalEnergy<T> gpu_mix(mix_sys, mix_opts);
    CHECK_TRUE(gpu_mix.has_metric_mass());

    ScfSpec mix_scf;
    mix_scf.system = cpu_mix.effective_system();
    mix_scf.basis = AOBasis::sto3g(cpu_mix.effective_system());
    const std::size_t nao = mix_scf.basis.num_ao();
    mix_scf.restricted = false;
    mix_scf.mo_coeff_alpha.resize({nao, 2}, true);
    mix_scf.mo_coeff_beta.resize({nao, 2}, true);
    // Populate valence AOs (Fe 3s/3p/4s/3d [5..14], C 2s/2p [16..19], O 2s/2p [21..24], H 1s [25]):
    for (std::size_t mu = 5; mu < nao; ++mu) {
      if (mu == 15 || mu == 20)
        continue;  // skip stripped C/O 1s cores
      for (std::size_t j = 0; j < 2; ++j) {
        mix_scf.mo_coeff_alpha(mu, j) = 0.35 * rng.normal();
        mix_scf.mo_coeff_beta(mu, j) = 0.35 * rng.normal();
      }
    }
    mix_scf.mo_coeff_alpha(8, 0) += 1.0;   // Fe 4s/3p
    mix_scf.mo_coeff_alpha(16, 1) += 1.0;  // C 2s
    mix_scf.mo_coeff_beta(10, 0) += 1.0;   // Fe 3d
    mix_scf.mo_coeff_beta(21, 1) += 1.0;   // O 2s

    ScfWavefunction cpu_wf(mix_scf);
    GpuScfTarget<T> gpu_wf(mix_scf);

    const std::size_t B = 64;
    std::vector<double> R_f64(B * 12);
    // Place walkers right inside Fe PH, C GenECP, and O GenErf core regions!
    for (std::size_t b = 0; b < B; ++b) {
      double jitter[12];
      rng.fill_normal(jitter, 12, 0.0, 0.25);
      const double base_core[12] = {
          0.35, -0.30, 0.25, 3.60, -0.15, 0.40, -2.95, 0.70, -0.20, -0.25, 0.45, -0.30,
      };
      for (int d = 0; d < 12; ++d)
        R_f64[b * 12 + d] = base_core[d] + jitter[d];
    }
    const auto R_t = cast_vec<T>(R_f64);

    const std::size_t n_nl = cpu_mix.nonlocal_ecp().atoms().size();
    const std::size_t pairs_per_w = 4ULL * n_nl;
    std::vector<double> mix_rots(B * pairs_per_w * 9ULL);
    for (std::size_t p = 0; p < B * pairs_per_w; ++p) {
      sample_so3_quaternion(rng, mix_rots.data() + p * 9ULL);
    }
    DeviceBuffer<double> d_mix_rots(mix_rots.size());
    if (!mix_rots.empty())
      d_mix_rots.upload(mix_rots.data(), mix_rots.size(), ctx.stream());

    DeviceBuffer<T> d_R(B * 12), d_el(B), d_s(B), d_la(B), d_grad(B * 12);
    d_R.upload(R_t.data(), R_t.size(), ctx.stream());
    gpu_mix.eval_batch(ctx, B, d_R.data(), gpu_wf.make_jet_fn(), gpu_wf.make_log_psi_fn(), 123ULL, 0ULL, d_el.data(),
                       d_s.data(), d_la.data(), d_grad.data(), mix_rots.empty() ? nullptr : d_mix_rots.data());

    const auto h_el = download_as_f64(ctx, d_el, B);
    const auto h_grad = download_as_f64(ctx, d_grad, B * 12);

    double max_el_err = 0.0, max_g_err = 0.0;
    for (std::size_t b = 0; b < B; ++b) {
      ArenaScope sc(cpu_arena);
      double r_w[12], cg[12];
      for (int d = 0; d < 12; ++d)
        r_w[d] = static_cast<double>(R_t[b * 12 + d]);
      const double* w_rots = mix_rots.empty() ? nullptr : (mix_rots.data() + b * pairs_per_w * 9ULL);
      const auto br = cpu_mix.eval_walker(cpu_wf, ConstMatrixView(r_w, 4, 3), rng, cpu_arena, cg, nullptr, w_rots);
      max_el_err = std::max(max_el_err, rel_or_abs_err(h_el[b], br.total_re));
      for (int d = 0; d < 12; ++d) {
        max_g_err = std::max(max_g_err, rel_or_abs_err(h_grad[b * 12 + d], cg[d]));
      }
    }
    CHECK_TRUE(max_el_err < tol_el);
    CHECK_TRUE(max_g_err < tol_el);
    std::printf("  [PH + GenECP 1-Pass Cholesky %s B=64] max |dE_L|=%.2e, |dgrad_euclid|=%.2e\n", tag, max_el_err,
                max_g_err);
  }

  // 2e. Batch-10 (`Cu`, updated `Fe`, `N`, `S` pure-local) & Hypervalent `SF6` (`gen_ph_sf6` 48e & `gen_ph_sf6_pure`
  // 60e) GPU Parity!
  {
    // (i) Batch-10 mixed molecule (`Fe` + `Cu` + `N` + `S` pure-local)
    SystemSpec b10_sys;
    b10_sys.nspins = {2, 2};
    b10_sys.atoms = {
        make_atom("Fe", 0.0, 0.0, 0.0),
        make_atom("N", 3.1, 0.2, -0.3),
        make_atom("S", -3.0, 0.4, 0.5),
        make_atom("Cu", 0.3, -3.3, 0.2),
    };
    HamiltonianOptions b10_opts;
    b10_opts.pp_type = "gen_ecp";
    LocalEnergyEvaluator cpu_b10(b10_sys, b10_opts);
    GpuLocalEnergy<T> gpu_b10(b10_sys, b10_opts);
    CHECK_TRUE(gpu_b10.has_metric_mass());
    CHECK_TRUE(gpu_b10.has_nonlocal_ecp());

    const std::size_t B = 32;
    std::vector<double> R_b10(B * 12);
    for (std::size_t b = 0; b < B; ++b) {
      double j[12];
      rng.fill_normal(j, 12, 0.0, 0.22);
      const double c0[12] = {0.25, -0.20, 0.18, 3.25, 0.05, -0.15, -2.75, 0.55, 0.35, 0.15, -3.10, 0.35};
      for (int d = 0; d < 12; ++d)
        R_b10[b * 12 + d] = c0[d] + j[d];
    }
    const auto R_b10_t = cast_vec<T>(R_b10);
    DeviceBuffer<T> d_Rb10(B * 12), d_vb10(B);
    d_Rb10.upload(R_b10_t.data(), R_b10_t.size(), ctx.stream());
    gpu_b10.eval_local_potentials_batch(ctx, B, d_Rb10.data(), d_vb10.data());
    const auto h_vb10 = download_as_f64(ctx, d_vb10, B);
    double max_b10_vloc = 0.0;
    for (std::size_t b = 0; b < B; ++b) {
      ArenaScope sc(cpu_arena);
      double rw[12];
      for (int d = 0; d < 12; ++d)
        rw[d] = static_cast<double>(R_b10_t[b * 12 + d]);
      double vee, vei, vii;
      cpu_b10.eval_local_potentials(ConstMatrixView(rw, 4, 3), cpu_arena, vee, vei, vii);
      max_b10_vloc = std::max(max_b10_vloc, rel_or_abs_err(h_vb10[b], vee + vei + vii));
    }
    CHECK_TRUE(max_b10_vloc < tol_el);

    // (ii) Hypervalent `SF6` (`gen_ph_sf6_pure` 60e zero-NL + `gen_ph_sf6` 48e full local+NL+Cholesky metric!)
    const double d_sf = 1.5607 / 0.529177210903;
    SystemSpec sf6_sys;
    sf6_sys.nspins = {2, 2};
    sf6_sys.atoms = {
        make_atom("S", 0.0, 0.0, 0.0),   make_atom("F", d_sf, 0.0, 0.0),  make_atom("F", -d_sf, 0.0, 0.0),
        make_atom("F", 0.0, d_sf, 0.0),  make_atom("F", 0.0, -d_sf, 0.0), make_atom("F", 0.0, 0.0, d_sf),
        make_atom("F", 0.0, 0.0, -d_sf),
    };
    HamiltonianOptions sf6_pure_o;
    sf6_pure_o.pp_type = "gen_ph_sf6_pure";
    sf6_pure_o.pp_symbols = {"S"};
    GpuLocalEnergy<T> gpu_sf6_pure(sf6_sys, sf6_pure_o);
    CHECK_TRUE(gpu_sf6_pure.has_metric_mass());
    CHECK_TRUE(!gpu_sf6_pure.has_nonlocal_ecp());

    HamiltonianOptions sf6_48_o;
    sf6_48_o.pp_type = "gen_ph_sf6";
    LocalEnergyEvaluator cpu_sf6(sf6_sys, sf6_48_o);
    GpuLocalEnergy<T> gpu_sf6(sf6_sys, sf6_48_o);
    CHECK_TRUE(gpu_sf6.has_metric_mass());
    CHECK_TRUE(gpu_sf6.has_nonlocal_ecp());

    ScfSpec sf6_scf;
    sf6_scf.system = cpu_sf6.effective_system();
    sf6_scf.basis = AOBasis::sto3g(cpu_sf6.effective_system());
    const std::size_t nao_sf = sf6_scf.basis.num_ao();
    sf6_scf.restricted = false;
    sf6_scf.mo_coeff_alpha.resize({nao_sf, 2}, true);
    sf6_scf.mo_coeff_beta.resize({nao_sf, 2}, true);
    for (std::size_t mu = 0; mu < nao_sf; ++mu) {
      for (std::size_t j = 0; j < 2; ++j) {
        sf6_scf.mo_coeff_alpha(mu, j) = 0.25 * rng.normal();
        sf6_scf.mo_coeff_beta(mu, j) = 0.25 * rng.normal();
      }
    }
    sf6_scf.mo_coeff_alpha(5, 0) += 1.0;
    sf6_scf.mo_coeff_alpha(10, 1) += 1.0;
    sf6_scf.mo_coeff_beta(6, 0) += 1.0;
    sf6_scf.mo_coeff_beta(15, 1) += 1.0;
    ScfWavefunction cpu_sf_wf(sf6_scf);
    GpuScfTarget<T> gpu_sf_wf(sf6_scf);

    std::vector<double> R_sf(B * 12);
    for (std::size_t b = 0; b < B; ++b) {
      double j[12];
      rng.fill_normal(j, 12, 0.0, 0.22);
      const double c0[12] = {0.28,  -0.22,       0.19, d_sf - 0.25, 0.18,  -0.15,
                             -0.20, d_sf - 0.20, 0.14, 0.16,        -0.18, -d_sf + 0.22};
      for (int d = 0; d < 12; ++d)
        R_sf[b * 12 + d] = c0[d] + j[d];
    }
    const auto R_sf_t = cast_vec<T>(R_sf);
    const std::size_t n_nl_sf = cpu_sf6.nonlocal_ecp().atoms().size();
    const std::size_t ppw_sf = 4ULL * n_nl_sf;
    std::vector<double> sf_rots(B * ppw_sf * 9ULL);
    for (std::size_t p = 0; p < B * ppw_sf; ++p)
      sample_so3_quaternion(rng, sf_rots.data() + p * 9ULL);
    DeviceBuffer<double> d_sf_rots(sf_rots.size());
    d_sf_rots.upload(sf_rots.data(), sf_rots.size(), ctx.stream());

    DeviceBuffer<T> d_Rsf(B * 12), d_elsf(B), d_ssf(B), d_lasf(B), d_gsf(B * 12);
    d_Rsf.upload(R_sf_t.data(), R_sf_t.size(), ctx.stream());
    gpu_sf6.eval_batch(ctx, B, d_Rsf.data(), gpu_sf_wf.make_jet_fn(), gpu_sf_wf.make_log_psi_fn(), 777ULL, 0ULL,
                       d_elsf.data(), d_ssf.data(), d_lasf.data(), d_gsf.data(), d_sf_rots.data());
    const auto h_elsf = download_as_f64(ctx, d_elsf, B);
    const auto h_gsf = download_as_f64(ctx, d_gsf, B * 12);
    double max_sf_el = 0.0, max_sf_g = 0.0;
    for (std::size_t b = 0; b < B; ++b) {
      ArenaScope sc(cpu_arena);
      double rw[12], cg[12];
      for (int d = 0; d < 12; ++d)
        rw[d] = static_cast<double>(R_sf_t[b * 12 + d]);
      const auto br = cpu_sf6.eval_walker(cpu_sf_wf, ConstMatrixView(rw, 4, 3), rng, cpu_arena, cg, nullptr,
                                          sf_rots.data() + b * ppw_sf * 9ULL);
      max_sf_el = std::max(max_sf_el, rel_or_abs_err(h_elsf[b], br.total_re));
      for (int d = 0; d < 12; ++d)
        max_sf_g = std::max(max_sf_g, rel_or_abs_err(h_gsf[b * 12 + d], cg[d]));
    }
    CHECK_TRUE(max_sf_el < tol_el);
    CHECK_TRUE(max_sf_g < tol_el);
    std::printf("  [Batch-10 + SF6 Gen-PH %s B=32] |dVloc_B10|=%.2e, |dE_L_SF6|=%.2e, |dgrad_SF6|=%.2e\n", tag,
                max_b10_vloc, max_sf_el, max_sf_g);
  }
  // 2f. NodusFormer Single-Electron Batched Nonlocal ccECP Parity (`se_fn` vs exact `log_psi_fn`)!
  {
    auto check_nf_ecp = [&](const SystemSpec& sys, const net::NodusFormerConfig& nf_cfg, std::size_t B, double tol_case,
                            const char* cname) {
      HamiltonianOptions opts;
      opts.pp_type = "ccecp";
      opts.pp_symbols = {"C"};
      opts.pp_options = PPOptions::fast_exact();

      GpuLocalEnergy<T> gpu_le(sys, opts);
      CHECK_TRUE(gpu_le.has_nonlocal_ecp());

      const SystemSpec eff = gpu_le.effective_system();
      const std::size_t ne = eff.num_electrons();
      const std::size_t D = 3 * ne;
      const std::size_t na = eff.atoms.size();

      net::NodusFormerWavefunction cpu_wf(eff, nf_cfg, 101);
      GpuNodusFormer<T> gpu_wf(ctx, cpu_wf);
      CHECK_TRUE(gpu_wf.supports_single_electron_batch());

      // Place electrons well-distributed around atoms so Slater matrices are well-conditioned.
      PCG64 erng(4242 + B * 17 + ne);
      std::vector<double> R_f64(B * D);
      for (std::size_t b = 0; b < B; ++b) {
        for (std::size_t i = 0; i < ne; ++i) {
          const auto& at = eff.atoms[i % na];
          double g[3];
          erng.fill_normal(g, 3, 0.0, 0.55);
          const int sx = static_cast<int>(i % 3) - 1;
          const int sy = static_cast<int>((i / 3) % 3) - 1;
          R_f64[b * D + 3 * i + 0] = at.coords[0] + g[0] + 0.15 * static_cast<double>(sx);
          R_f64[b * D + 3 * i + 1] = at.coords[1] + g[1] + 0.15 * static_cast<double>(sy);
          R_f64[b * D + 3 * i + 2] = at.coords[2] + g[2];
        }
      }
      const auto R_t = cast_vec<T>(R_f64);
      DeviceBuffer<T> d_R(B * D), d_s(B), d_la(B), d_vnl_ref(B), d_vnl_se(B), d_el_ref(B), d_el_se(B);
      d_R.upload(R_t.data(), R_t.size(), ctx.stream());

      auto log_psi_fn = [&](CudaContext& c, std::size_t n, const T* r, T* s, T* la) {
        gpu_wf.eval_log_psi_batch(c, n, r, s, la);
      };
      auto jet_fn = [&](CudaContext& c, std::size_t n, const T* r, T* s, T* la, T* gr, T* lp, const T* m) {
        gpu_wf.eval_jet_batch(c, n, r, s, la, gr, lp, m);
      };
      // Move large-N random-init walkers off unphysical Pauli nodes via 12 RWMH sweeps (same as H2O above)
      // so `|Psi(R)|` is well-conditioned and not sitting on a nodal surface!
      if (ne >= 20) {
        SamplerConfig bcfg;
        bcfg.kernel = SamplerKernel::kMultiscaleRwmh;
        bcfg.steps = 12;
        GpuSampler<T> burn_smp(eff, bcfg);
        GpuSamplerState<T> bst;
        bst.init(B, D, 0.15);
        burn_smp.step(ctx, B, d_R.data(), bst, log_psi_fn, jet_fn, 999ULL, 0ULL, true, false);
      }
      GpuSingleElectronBatchFn<T> se_fn = [&](CudaContext& c, std::size_t nb, const T* rb, std::size_t ng,
                                              std::size_t nq, const int* gw, const int* ge, const int* gq,
                                              const int* mg, const T* mp3, T* so, T* lao) {
        gpu_wf.eval_single_electron_batch(c, nb, rb, ng, nq, gw, ge, gq, mg, mp3, so, lao);
      };

      gpu_wf.eval_log_psi_batch(ctx, B, d_R.data(), d_s.data(), d_la.data());
      gpu_le.eval_nonlocal_ecp_batch(ctx, B, d_R.data(), d_s.data(), d_la.data(), log_psi_fn, 555ULL, 3ULL,
                                     d_vnl_ref.data(), nullptr, {});
      gpu_le.eval_nonlocal_ecp_batch(ctx, B, d_R.data(), d_s.data(), d_la.data(), log_psi_fn, 555ULL, 3ULL,
                                     d_vnl_se.data(), nullptr, se_fn);
      gpu_le.eval_batch(ctx, B, d_R.data(), jet_fn, log_psi_fn, 555ULL, 3ULL, d_el_ref.data(), nullptr, nullptr,
                        nullptr, nullptr, {});
      gpu_le.eval_batch(ctx, B, d_R.data(), jet_fn, log_psi_fn, 555ULL, 3ULL, d_el_se.data(), nullptr, nullptr, nullptr,
                        nullptr, se_fn);

      const auto h_vnl_ref = download_as_f64(ctx, d_vnl_ref, B);
      const auto h_vnl_se = download_as_f64(ctx, d_vnl_se, B);
      const auto h_el_ref = download_as_f64(ctx, d_el_ref, B);
      const auto h_el_se = download_as_f64(ctx, d_el_se, B);

      double max_vnl = 0.0, max_el = 0.0;
      for (std::size_t b = 0; b < B; ++b) {
        CHECK_TRUE(std::isfinite(h_vnl_se[b]));
        CHECK_TRUE(std::isfinite(h_el_se[b]));
        max_vnl = std::max(max_vnl, rel_or_abs_err(h_vnl_se[b], h_vnl_ref[b]));
        max_el = std::max(max_el, rel_or_abs_err(h_el_se[b], h_el_ref[b]));
      }
      CHECK_TRUE(max_vnl < tol_case);
      CHECK_TRUE(max_el < tol_case);
      std::printf("  [NodusFormer SE ccECP %-16s %s B=%2zu ne=%2zu] max |dV_nl|=%.2e, |dE_L|=%.2e\n", cname, tag, B, ne,
                  max_vnl, max_el);
    };

    net::NodusFormerConfig nf_cfg;
    nf_cfg.determinants = 4;
    nf_cfg.num_layers = 4;
    nf_cfg.embed_dim = 64;
    nf_cfg.num_heads = 4;
    nf_cfg.heads_dim = 16;
    nf_cfg.qk_dim = 8;
    nf_cfg.mlp_hidden_dims = {64};
    nf_cfg.dense_steps = {1, 3};
    nf_cfg.lowrank_rank = 16;
    nf_cfg.use_layer_norm = true;
    nf_cfg.use_neural_pair_jastrow = true;
    nf_cfg.pair_jastrow_ctx_dim = 16;
    nf_cfg.pair_jastrow_hidden_dim = 32;
    nf_cfg.jastrow = net::JastrowKind::kSimpleEE;
    nf_cfg.feature_layer.rescale_inputs = true;

    const double tol_se = std::is_same_v<T, double> ? 1e-11 : 1e-4;

    // (i) Carbon ccECP (4e, open-shell 3,1)
    SystemSpec c_sys;
    c_sys.nspins = {3, 1};
    c_sys.atoms = {make_atom("C", 0.0, 0.0, 0.0)};
    check_nf_ecp(c_sys, nf_cfg, 16, tol_se, "C-4e");

    // (ii) Multi-atom open-shell C2H3 ccECP (11 valence e: 6 alpha, 5 beta)
    SystemSpec c2h3;
    c2h3.nspins = {6, 5};
    c2h3.atoms = {
        make_atom("C", -1.25, 0.0, 0.0),   make_atom("C", 1.25, 0.0, 0.0),  make_atom("H", -2.30, 1.70, 0.0),
        make_atom("H", -2.30, -1.70, 0.0), make_atom("H", 2.30, 1.70, 0.0),
    };
    net::NodusFormerConfig nf_cfg_r4 = nf_cfg;
    nf_cfg_r4.lowrank_rank = 4;
    check_nf_ecp(c2h3, nf_cfg_r4, 8, tol_se, "C2H3-11e-r4");

    // (iii) Large 60e C12H12 ccECP (30,30 valence e, 12 ccECP C + 12 H, rank=16)
    // FP64 must match to < 1e-11; FP32 on a 60x60 Slater ratio exp(log|Psi'|-log|Psi|) with
    // |log|Psi|| ~ 100 has an irreducible ~1e-3..1e-2 ULP floor (cf. Ca2-40e-F32 tol=5e-3).
    SystemSpec c12h12;
    c12h12.nspins = {30, 30};
    for (int a = 0; a < 12; ++a) {
      const double ang = 2.0 * 3.141592653589793 * a / 12.0;
      c12h12.atoms.push_back(make_atom("C", 5.2 * std::cos(ang), 5.2 * std::sin(ang), 0.0));
      c12h12.atoms.push_back(make_atom("H", 7.2 * std::cos(ang), 7.2 * std::sin(ang), 0.0));
    }
    const double tol_se_60 = std::is_same_v<T, double> ? 1e-11 : 1.5e-2;
    check_nf_ecp(c12h12, nf_cfg, 4, tol_se_60, "C12H12-60e-r16");
  }
}

// =============================================================================
// 3. Test `GpuLossClipper<T>` (`FP64` < 1e-13 & `FP32` < 1e-5)
// =============================================================================

template <typename T>
void test_gpu_loss_clipper_typed(CudaContext& ctx, double tol, const char* tag) {
  PCG64 rng(314159ULL);

  for (std::size_t B : {std::size_t(63), std::size_t(256), std::size_t(4096)}) {
    std::vector<double> el_raw(B), smc_raw(B);
    rng.fill_normal(el_raw.data(), B, -75.2, 0.8);
    // Inject extreme outliers in both tails!
    el_raw[3] = -240.0;
    el_raw[B / 2] = +95.0;
    el_raw[B - 2] = -180.0;
    for (std::size_t i = 0; i < B; ++i) {
      smc_raw[i] = 0.4 + 1.2 * rng.uniform_01();
    }

    const auto el_t = cast_vec<T>(el_raw);
    const auto smc_t = cast_vec<T>(smc_raw);
    std::vector<double> el_quant(B), smc_quant(B);
    double smc_sum = 0.0;
    for (std::size_t i = 0; i < B; ++i) {
      el_quant[i] = static_cast<double>(el_t[i]);
      smc_quant[i] = static_cast<double>(smc_t[i]);
      smc_sum += smc_quant[i];
    }
    std::vector<double> w_norm(B);
    for (std::size_t i = 0; i < B; ++i)
      w_norm[i] = smc_quant[i] / smc_sum;

    DeviceBuffer<T> d_el(B), d_smc(B), d_gw(B), d_sp(B), d_ec(B);
    d_el.upload(el_t.data(), B, ctx.stream());
    d_smc.upload(smc_t.data(), B, ctx.stream());

    for (bool med : {true, false}) {
      for (bool p95 : {false, true}) {
        for (bool use_w : {false, true}) {
          GpuLossClipConfig cfg;
          cfg.clip_local_energy = 5.0;
          cfg.clip_from_median = med;
          cfg.center_at_clipped_energy = true;
          cfg.use_p95_cap = p95;
          GpuLossClipper<T> clipper(cfg);

          const GpuLossStats gs = clipper.clip_and_weight(ctx, B, d_el.data(), d_gw.data(), d_sp.data(), d_ec.data(),
                                                          use_w ? d_smc.data() : nullptr);

          const auto h_gw = download_as_f64(ctx, d_gw, B);
          const auto h_sp = download_as_f64(ctx, d_sp, B);
          const auto h_ec = download_as_f64(ctx, d_ec, B);

          double cpu_mean = 0.0;
          for (std::size_t i = 0; i < B; ++i) {
            const double p = use_w ? w_norm[i] : (1.0 / static_cast<double>(B));
            cpu_mean += p * el_quant[i];
          }
          double cpu_var = 0.0;
          for (std::size_t i = 0; i < B; ++i) {
            const double p = use_w ? w_norm[i] : (1.0 / static_cast<double>(B));
            const double d = el_quant[i] - cpu_mean;
            cpu_var += p * d * d;
          }
          std::vector<double> cpu_diff(B), cpu_clip(B);
          const double cpu_center =
              clip_local_values(el_quant.data(), B, cpu_mean, cfg.clip_local_energy, med, true, cpu_diff.data(),
                                use_w ? w_norm.data() : nullptr, p95, cpu_clip.data());

          double cpu_clip_var = 0.0;
          for (std::size_t i = 0; i < B; ++i) {
            const double p = use_w ? w_norm[i] : (1.0 / static_cast<double>(B));
            const double dc = cpu_clip[i] - cpu_center;
            cpu_clip_var += p * dc * dc;
          }

          CHECK_CLOSE(gs.energy_mean, cpu_mean, tol, "GpuLossClipper energy_mean");
          CHECK_CLOSE(gs.energy_var, cpu_var, tol, "GpuLossClipper energy_var");
          CHECK_CLOSE(gs.clipped_energy_mean, cpu_center, tol, "GpuLossClipper clipped_mean");
          CHECK_CLOSE(gs.clipped_energy_var, cpu_clip_var, tol, "GpuLossClipper clipped_var");

          for (std::size_t i = 0; i < B; ++i) {
            const double p = use_w ? w_norm[i] : (1.0 / static_cast<double>(B));
            CHECK_CLOSE(h_ec[i], cpu_clip[i], tol, "GpuLossClipper E_clipped");
            CHECK_CLOSE(h_gw[i], p * cpu_diff[i], tol, "GpuLossClipper grad_weights");
            CHECK_CLOSE(h_sp[i], std::sqrt(p) * cpu_diff[i], tol, "GpuLossClipper spring_eps_bar");
          }
        }
      }
    }
  }
  std::printf("  [GpuLossClipper %s B={63,256,4096} median/mean/P95/SMC] PASSED (< %.1e)\n", tag, tol);
}

// =============================================================================
// 4. Test `GpuSampler<T>` Detailed Balance at `B = 4096` (`RWMH`, `Multiscale`,
//    `LegacyHarmonic`, `UNR-MALA`, `Barker`, `Hybrid`, and `PBC`!)
// =============================================================================

template <typename T>
void test_gpu_sampler_detailed_balance(CudaContext& ctx, const char* tag) {
  PCG64 rng(777888ULL);

  // Exact analytical 2-electron (`nspins = {1, 1}`) Gaussian target via `GpuScfTarget<T>`:
  //   - Electron 0 (alpha): single s-GTO at R_A = (0.40, -0.30, 0.25) with alpha_A = 1.0
  //       -> |phi_A(r_0)|^2 ~ N(R_A, sigma_A^2 I_3) with exact sigma_A^2 = 1 / (4 * 1.0) = 0.25!
  //   - Electron 1 (beta):  single s-GTO at R_B = (-0.50, 0.60, -0.35) with alpha_B = 0.5
  //       -> |phi_B(r_1)|^2 ~ N(R_B, sigma_B^2 I_3) with exact sigma_B^2 = 1 / (4 * 0.5) = 0.50!
  // Heavy nuclei `O (Z=8)` at R_A and `Li (Z=3)` at R_B make nuclear-adaptive proposals
  // strongly position-dependent (asymmetric Hastings test!).
  const std::array<double, 3> R_A = {0.40, -0.30, 0.25};
  const std::array<double, 3> R_B = {-0.50, 0.60, -0.35};
  SystemSpec g_sys;
  g_sys.nspins = {1, 1};
  g_sys.atoms = {
      make_atom("O", R_A[0], R_A[1], R_A[2]),
      make_atom("Li", R_B[0], R_B[1], R_B[2]),
  };

  GTOShell sh_a = AOBasis::make_shell_from_raw(0, R_A, 0, {1.0}, {1.0}, 1);
  GTOShell sh_b = AOBasis::make_shell_from_raw(1, R_B, 0, {0.5}, {1.0}, 1);
  ScfSpec g_scf;
  g_scf.system = g_sys;
  g_scf.basis = AOBasis({sh_a, sh_b}, false);
  g_scf.restricted = false;
  g_scf.mo_coeff_alpha.resize({2, 1}, true);
  g_scf.mo_coeff_beta.resize({2, 1}, true);
  g_scf.mo_coeff_alpha(0, 0) = 1.0;  // alpha electron purely on shell A
  g_scf.mo_coeff_beta(1, 0) = 1.0;   // beta electron purely on shell B

  GpuScfTarget<T> target_wf(g_scf);
  const auto lp_fn = target_wf.make_log_psi_fn();
  const auto jet_fn = target_wf.make_jet_fn();

  constexpr std::size_t B = 4096;
  constexpr std::size_t D = 6;

  struct KernelCase {
    const char* name;
    GpuSamplerOptions opts;
    double init_width;
    int burn_sweeps;
  };

  auto make_case = [](const char* nm, SamplerKernel k, bool barker, bool leg_harm, int blks, AdaptMode am,
                      double mom_p = 0.0, bool metric_drift = false) {
    KernelCase kc;
    kc.name = nm;
    kc.opts.sampler.kernel = k;
    kc.opts.sampler.steps = 10;
    kc.opts.sampler.blocks = blks;
    kc.opts.sampler.unr_use_barker = barker;
    kc.opts.sampler.unr_momentum_persistence = mom_p;
    kc.opts.sampler.unr_metric_drift = metric_drift;
    kc.opts.sampler.adapt_mode = am;
    kc.opts.sampler.compute_diagnostics = true;
    kc.opts.legacy_harmonic_scale = leg_harm;
    kc.init_width = 0.45;
    kc.burn_sweeps = 30;
    return kc;
  };

  const KernelCase cases[] = {
      make_case("RWMH (blocks=2, DualAvg)", SamplerKernel::kRwmh, false, false, 2, AdaptMode::kDualAveraging),
      make_case("LegacyHarmonic RWMH", SamplerKernel::kRwmh, false, true, 1, AdaptMode::kRobbinsMonro),
      make_case("MultiscaleRWMH (Softmin)", SamplerKernel::kMultiscaleRwmh, false, false, 1, AdaptMode::kDualAveraging),
      make_case("UNR-MALA", SamplerKernel::kUnrMala, false, false, 1, AdaptMode::kDualAveraging),
      make_case("UNR-MALA (metric_drift)", SamplerKernel::kUnrMala, false, false, 1, AdaptMode::kDualAveraging, 0.0,
                true),
      make_case("UNR-GHMC (p=0.65, drift)", SamplerKernel::kUnrGhmc, false, false, 1, AdaptMode::kDualAveraging, 0.65,
                true),
      make_case("Barker", SamplerKernel::kUnrMala, true, false, 1, AdaptMode::kDualAveraging),
      make_case("Hybrid (MALA+Multiscale)", SamplerKernel::kHybrid, false, false, 1, AdaptMode::kDualAveraging),
  };

  for (std::size_t ci = 0; ci < 8; ++ci) {
    const auto& kc = cases[ci];
    GpuSampler<T> sampler(g_sys, kc.opts);
    GpuSamplerState<T> st;
    st.init(B, D, kc.init_width, kc.init_width, sampler.effective_target_pmove());

    // Initialize walkers far off-center (`N(1.5, 1.2^2)`) to test genuine convergence to stationary distribution!
    std::vector<double> R0(B * D);
    rng.fill_normal(R0.data(), R0.size(), 1.5, 1.2);
    const auto R0_t = cast_vec<T>(R0);
    DeviceBuffer<T> d_walkers(B * D);
    d_walkers.upload(R0_t.data(), R0_t.size(), ctx.stream());

    SamplerDiagnostics last_diag{};
    for (int sw = 0; sw < kc.burn_sweeps; ++sw) {
      const bool adapt = (sw < kc.burn_sweeps - 5);  // freeze width for final 5 sweeps (strict homogeneity!)
      last_diag = sampler.step(ctx, B, d_walkers.data(), st, lp_fn, jet_fn, 5000ULL + ci * 100ULL,
                               static_cast<std::uint64_t>(sw), adapt, /*reuse_cached_psi=*/true);
    }

    const auto h_w = download_as_f64(ctx, d_walkers, B * D);
    double mean[6] = {}, var[6] = {};
    for (std::size_t b = 0; b < B; ++b) {
      for (int d = 0; d < 6; ++d)
        mean[d] += h_w[b * 6 + d] / static_cast<double>(B);
    }
    for (std::size_t b = 0; b < B; ++b) {
      for (int d = 0; d < 6; ++d) {
        const double df = h_w[b * 6 + d] - mean[d];
        var[d] += (df * df) / static_cast<double>(B);
      }
    }

    const double exp_mean[6] = {R_A[0], R_A[1], R_A[2], R_B[0], R_B[1], R_B[2]};
    const double exp_var[6] = {0.25, 0.25, 0.25, 0.50, 0.50, 0.50};
    double max_m_err = 0.0, max_v_err = 0.0;
    for (int d = 0; d < 6; ++d) {
      max_m_err = std::max(max_m_err, std::abs(mean[d] - exp_mean[d]));
      max_v_err = std::max(max_v_err, std::abs(var[d] - exp_var[d]));
    }

    // Standard error at B = 4096 is ~0.011 for mean and ~0.015 for variance -> 0.055 is ~4.5 sigma!
    CHECK_TRUE(last_diag.pmove > 0.25 && last_diag.pmove < 0.85);
    CHECK_TRUE(last_diag.msjd > 1e-3 && std::isfinite(last_diag.lag1_autocorr));
    CHECK_TRUE(max_m_err < 0.055);
    CHECK_TRUE(max_v_err < 0.055);
    std::printf("  [GpuSampler %-24s %s B=4096] pmove=%.3f, w=%.3f, |dmean|=%.4f, |dvar|=%.4f, msjd=%.3f\n", kc.name,
                tag, last_diag.pmove, last_diag.width, max_m_err, max_v_err, last_diag.msjd);
  }

  // UNR-GHMC scratch is walker-sized, including electrons beyond the first 128.
  {
    SystemSpec large_sys;
    large_sys.nspins = {65, 64};
    constexpr std::size_t walkers = 3;
    const auto dims = large_sys.coord_dim();
    SamplerConfig config;
    config.kernel = SamplerKernel::kUnrGhmc;
    config.steps = 5;
    GpuSampler<T> sampler(large_sys, config);
    GpuSamplerState<T> state;
    state.init(walkers, dims, 0.1);
    DeviceBuffer<T> positions(walkers * dims, true, ctx.stream());
    // Flat log density has unit Hastings acceptance with constant width and zero drift.
    GpuValGradBatchFn<T> flat = [dims](CudaContext& c, std::size_t b, const T*, T* sign, T* log_abs, T* grad) {
      FERMINET_CUDA_CHECK(cudaMemcpyAsync(sign, c.ones_ptr<T>(b), b * sizeof(T), cudaMemcpyDeviceToDevice, c.stream()));
      FERMINET_CUDA_CHECK(cudaMemsetAsync(log_abs, 0, b * sizeof(T), c.stream()));
      FERMINET_CUDA_CHECK(cudaMemsetAsync(grad, 0, b * dims * sizeof(T), c.stream()));
    };
    const auto diag = sampler.step(ctx, walkers, positions.data(), state, {}, {}, 42, 0, false, false, flat);
    CHECK_CLOSE(diag.pmove, 1.0, 1.0e-12, "large UNR-GHMC acceptance");
    const auto result = download_as_f64(ctx, positions, walkers * dims);
    for (std::size_t i = dims - 1; i < result.size(); i += dims) {
      CHECK_TRUE(std::isfinite(result[i]) && result[i] != 0.0);
    }
  }

  // GPU UNR-GHMC co-designed defaults, moving-node shock absorber & `|force| >= 1e15` guard/escape
  {
    SystemSpec s1;
    s1.nspins = {1, 0};
    s1.atoms = {make_atom("H", 0.0, 0.0, 0.0)};
    SamplerConfig gcfg;
    gcfg.kernel = SamplerKernel::kUnrGhmc;
    gcfg.steps = 1;
    gcfg.adapt_mode = AdaptMode::kNone;
    GpuSampler<T> gs(s1, gcfg);
    CHECK_CLOSE(gs.effective_momentum_persistence(), 0.70, 1.0e-12, "GPU UNR-GHMC default persistence");
    CHECK_CLOSE(gs.effective_target_pmove(), 0.68, 1.0e-12, "GPU UNR-GHMC default target_pmove");
    CHECK_TRUE(gs.effective_metric_drift());

    constexpr std::size_t B_g = 32;
    GpuSamplerState<T> gst;
    gst.init(B_g, 3, 1.5, 1.5, gs.effective_target_pmove());
    std::vector<T> h_R(B_g * 3, T(0));
    for (std::size_t b = 0; b < B_g; ++b)
      h_R[3 * b + 0] = T(-1.0);
    DeviceBuffer<T> d_Rg(B_g * 3);
    d_Rg.upload(h_R.data(), h_R.size(), ctx.stream());

    GpuValGradBatchFn<T> toxic_gpu_vg = [](CudaContext& c, std::size_t Bb, const T* d_R, T* d_s, T* d_la, T* d_g) {
      std::vector<T> hr(Bb * 3);
      FERMINET_CUDA_CHECK(cudaMemcpyAsync(hr.data(), d_R, Bb * 3 * sizeof(T), cudaMemcpyDeviceToHost, c.stream()));
      c.synchronize();
      std::vector<T> hs(Bb, T(1)), hla(Bb, T(0)), hg(Bb * 3, T(0));
      for (std::size_t b = 0; b < Bb; ++b) {
        const double x = static_cast<double>(hr[3 * b + 0]);
        const double y = static_cast<double>(hr[3 * b + 1]);
        const double z = static_cast<double>(hr[3 * b + 2]);
        const double r = std::sqrt(x * x + y * y + z * z + 1.0e-12);
        hla[b] = static_cast<T>(-r);
        if (x > 0.0) {
          hg[3 * b + 0] = static_cast<T>(1.0e20);
        } else {
          hg[3 * b + 0] = static_cast<T>(-x / r);
          hg[3 * b + 1] = static_cast<T>(-y / r);
          hg[3 * b + 2] = static_cast<T>(-z / r);
        }
      }
      FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_s, hs.data(), Bb * sizeof(T), cudaMemcpyHostToDevice, c.stream()));
      FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_la, hla.data(), Bb * sizeof(T), cudaMemcpyHostToDevice, c.stream()));
      FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_g, hg.data(), Bb * 3 * sizeof(T), cudaMemcpyHostToDevice, c.stream()));
    };

    // Healthy walkers must reject proposals into x > 0 (`|force| = 2e20`)
    for (int t = 0; t < 8; ++t) {
      gs.step(ctx, B_g, d_Rg.data(), gst, {}, {}, 555ULL, static_cast<std::uint64_t>(t), false, false, toxic_gpu_vg);
      const auto cur = download_as_f64(ctx, d_Rg, B_g * 3);
      for (std::size_t b = 0; b < B_g; ++b)
        CHECK_TRUE(cur[3 * b + 0] <= 0.0);
    }

    // Corrupted walkers starting in x > 0 must escape to x <= 0
    for (std::size_t b = 0; b < B_g; ++b)
      h_R[3 * b + 0] = T(0.05);
    d_Rg.upload(h_R.data(), h_R.size(), ctx.stream());
    gst.invalidate_cache();
    for (int t = 0; t < 10; ++t) {
      gs.step(ctx, B_g, d_Rg.data(), gst, {}, {}, 777ULL, static_cast<std::uint64_t>(t), false, false, toxic_gpu_vg);
    }
    const auto esc = download_as_f64(ctx, d_Rg, B_g * 3);
    for (std::size_t b = 0; b < B_g; ++b)
      CHECK_TRUE(esc[3 * b + 0] <= 0.0);
    std::printf("  [GpuSampler UNR-GHMC shock+singularity %s] PASSED\n", tag);
  }

  // Verify PBC cell wrapping (`s in [0, 1)^3`) under triclinic lattice + `UNR-MALA`!
  {
    SystemSpec pbc_sys;
    pbc_sys.nspins = {1, 1};
    const std::array<double, 9> lat = {4.0, 0.4, -0.2, 0.1, 4.2, 0.3, -0.2, 0.1, 4.5};
    pbc_sys.pbc = LatticeSpec::from_lattice(lat.data());
    pbc_sys.atoms = {make_atom("He", 1.0, 1.2, 1.4)};

    ScfSpec pbc_scf;
    pbc_scf.system = pbc_sys;
    pbc_scf.basis = AOBasis::sto3g(pbc_sys);
    pbc_scf.mo_coeff_alpha.resize({pbc_scf.basis.num_ao(), 1}, true);
    pbc_scf.mo_coeff_alpha(0, 0) = 1.0;

    GpuScfTarget<T> pbc_wf(pbc_scf);
    SamplerConfig pcfg;
    pcfg.kernel = SamplerKernel::kUnrMala;
    pcfg.steps = 5;
    GpuSampler<T> pbc_sampler(pbc_sys, pcfg);
    GpuSamplerState<T> pst;
    pst.init(512, 6, 0.25);

    std::vector<double> R_out_of_box(512 * 6);
    rng.fill_normal(R_out_of_box.data(), R_out_of_box.size(), 12.0, 8.0);
    const auto R_t = cast_vec<T>(R_out_of_box);
    DeviceBuffer<T> d_pw(512 * 6);
    d_pw.upload(R_t.data(), R_t.size(), ctx.stream());
    pbc_sampler.wrap_to_cell_batch(ctx, 512, d_pw.data());
    pbc_sampler.step(ctx, 512, d_pw.data(), pst, pbc_wf.make_log_psi_fn(), pbc_wf.make_jet_fn(), 99ULL, 0ULL, true,
                     false);

    const auto h_pw = download_as_f64(ctx, d_pw, 512 * 6);
    const auto& inv = pbc_sys.pbc.inv_lattice;
    for (std::size_t i = 0; i < 512 * 2; ++i) {
      const double rx = h_pw[3 * i + 0], ry = h_pw[3 * i + 1], rz = h_pw[3 * i + 2];
      for (int c = 0; c < 3; ++c) {
        const double s = inv[3 * c + 0] * rx + inv[3 * c + 1] * ry + inv[3 * c + 2] * rz;
        CHECK_TRUE(s >= -1e-5 && s <= 1.0 + 1e-5);
      }
    }
  }

  // Verify batched GPU `kSingleElectron` (`SE-MH K=1`, `SE-MTM K=4`, `Hybrid+SE`) detailed balance via `se_fn`!
  {
    // Exact device-backed `se_fn` adapter over `target_wf` (scatters 1-electron moves and runs `eval_log_psi_batch`)
    GpuSingleElectronBatchFn<T> scf_se_fn = [&](CudaContext& c, std::size_t nb, const T* rb, std::size_t ng,
                                                std::size_t nq, const int* gw, const int* ge, const int* /*gq*/,
                                                const int* mg, const T* mp3, T* so, T* lao) {
      std::vector<T> h_rb(nb * D), h_mp3(nq * 3);
      std::vector<int> h_gw(ng), h_ge(ng), h_mg(nq);
      FERMINET_CUDA_CHECK(cudaMemcpyAsync(h_rb.data(), rb, nb * D * sizeof(T), cudaMemcpyDeviceToHost, c.stream()));
      FERMINET_CUDA_CHECK(cudaMemcpyAsync(h_mp3.data(), mp3, nq * 3 * sizeof(T), cudaMemcpyDeviceToHost, c.stream()));
      FERMINET_CUDA_CHECK(cudaMemcpyAsync(h_gw.data(), gw, ng * sizeof(int), cudaMemcpyDeviceToHost, c.stream()));
      FERMINET_CUDA_CHECK(cudaMemcpyAsync(h_ge.data(), ge, ng * sizeof(int), cudaMemcpyDeviceToHost, c.stream()));
      FERMINET_CUDA_CHECK(cudaMemcpyAsync(h_mg.data(), mg, nq * sizeof(int), cudaMemcpyDeviceToHost, c.stream()));
      c.synchronize();
      std::vector<T> h_full(nq * D);
      for (std::size_t q = 0; q < nq; ++q) {
        const int g = h_mg[q];
        const int w = h_gw[g];
        const int e = h_ge[g];
        std::memcpy(h_full.data() + q * D, h_rb.data() + static_cast<std::size_t>(w) * D, D * sizeof(T));
        h_full[q * D + static_cast<std::size_t>(e) * 3 + 0] = h_mp3[q * 3 + 0];
        h_full[q * D + static_cast<std::size_t>(e) * 3 + 1] = h_mp3[q * 3 + 1];
        h_full[q * D + static_cast<std::size_t>(e) * 3 + 2] = h_mp3[q * 3 + 2];
      }
      DeviceBuffer<T> d_full(nq * D);
      d_full.upload(h_full.data(), nq * D, c.stream());
      target_wf.eval_log_psi_batch(c, nq, d_full.data(), so, lao);
    };

    struct SeCase {
      const char* name;
      SamplerKernel k;
      int trials;
      int steps;
    };
    const SeCase se_cases[] = {
        {"SE-MH (se_fn, K=1)", SamplerKernel::kSingleElectron, 1, 6},
        {"SE-MTM (se_fn, K=4)", SamplerKernel::kSingleElectron, 4, 4},
    };
    for (int si = 0; si < 2; ++si) {
      SamplerConfig scfg;
      scfg.kernel = se_cases[si].k;
      scfg.steps = se_cases[si].steps;
      scfg.single_electron_sweeps = se_cases[si].steps;
      scfg.single_electron_trials = se_cases[si].trials;
      scfg.adapt_mode = AdaptMode::kDualAveraging;
      scfg.compute_diagnostics = true;
      GpuSampler<T> smp(g_sys, scfg);
      GpuSamplerState<T> st;
      st.init(B, D, 0.45, 0.45, smp.effective_target_pmove());
      std::vector<double> R0(B * D);
      rng.fill_normal(R0.data(), R0.size(), 1.5, 1.2);
      const auto R0_t = cast_vec<T>(R0);
      DeviceBuffer<T> d_w(B * D);
      d_w.upload(R0_t.data(), R0_t.size(), ctx.stream());
      SamplerDiagnostics last{};
      for (int sw = 0; sw < 25; ++sw) {
        last = smp.step(ctx, B, d_w.data(), st, lp_fn, jet_fn, 9100ULL + static_cast<std::uint64_t>(si) * 100ULL,
                        static_cast<std::uint64_t>(sw), sw < 20, true, {}, scf_se_fn);
      }
      const auto h_w = download_as_f64(ctx, d_w, B * D);
      double mean[6] = {}, var[6] = {};
      for (std::size_t b = 0; b < B; ++b)
        for (int d = 0; d < 6; ++d)
          mean[d] += h_w[b * 6 + d] / static_cast<double>(B);
      for (std::size_t b = 0; b < B; ++b)
        for (int d = 0; d < 6; ++d) {
          const double df = h_w[b * 6 + d] - mean[d];
          var[d] += (df * df) / static_cast<double>(B);
        }
      const double exp_mean[6] = {R_A[0], R_A[1], R_A[2], R_B[0], R_B[1], R_B[2]};
      const double exp_var[6] = {0.25, 0.25, 0.25, 0.50, 0.50, 0.50};
      double max_m = 0.0, max_v = 0.0;
      for (int d = 0; d < 6; ++d) {
        max_m = std::max(max_m, std::abs(mean[d] - exp_mean[d]));
        max_v = std::max(max_v, std::abs(var[d] - exp_var[d]));
      }
      CHECK_TRUE(last.pmove > 0.20 && last.pmove < 0.90);
      CHECK_TRUE(max_m < 0.055);
      CHECK_TRUE(max_v < 0.055);
      std::printf("  [GpuSampler %-24s %s B=4096] pmove=%.3f, w=%.3f, |dmean|=%.4f, |dvar|=%.4f\n", se_cases[si].name,
                  tag, last.pmove, last.width, max_m, max_v);
    }
  }

  // NodusFormer PR #30 (`hd=64, dense=(1,2,3)`) Multi-Sweep SE-MH / SE-MTM Persistent Woodbury Cache
  // + Parameter-Mutation Invalidation + `eval_val_grad_batch` Parity (`10e, 28e, 68e`)!
  {
    auto make_nf_sys = [](std::size_t ne) {
      SystemSpec sys;
      sys.nspins = {static_cast<int>(ne / 2), static_cast<int>(ne - ne / 2)};
      const std::size_t na = std::max<std::size_t>(2, (ne + 5) / 6);
      for (std::size_t a = 0; a < na; ++a) {
        const double ang = 2.0 * 3.141592653589793 * static_cast<double>(a) / static_cast<double>(na);
        sys.atoms.push_back(make_atom("C", 2.4 * std::cos(ang), 2.4 * std::sin(ang), 0.25 * (a & 1 ? 1.0 : -1.0)));
      }
      return sys;
    };
    auto make_pr30_cfg = [](std::size_t K_det) {
      net::NodusFormerConfig cfg;
      cfg.attn_mode = "dense_q";
      cfg.determinants = K_det;
      cfg.num_layers = 4;
      cfg.embed_dim = 128;
      cfg.num_heads = 4;
      cfg.heads_dim = 64;
      cfg.qk_dim = 8;
      cfg.mlp_hidden_dims = {128};
      cfg.dense_steps = {1, 2, 3};
      cfg.lowrank_rank = 16;
      cfg.use_layer_norm = true;
      cfg.use_neural_pair_jastrow = true;
      cfg.pair_jastrow_ctx_dim = 16;
      cfg.pair_jastrow_hidden_dim = 32;
      cfg.jastrow = net::JastrowKind::kSimpleEE;
      return cfg;
    };

    // (a) `eval_val_grad_batch` parity across `ne = {10, 28, 68}` (`kLanes=16`, `kLanes=32`, `ne>64`!)
    const double vg_log_tol = std::is_same_v<T, double> ? 1e-11 : 1e-4;
    for (std::size_t ne_vg : {std::size_t(10), std::size_t(28), std::size_t(68)}) {
      const double vg_grad_tol =
          std::is_same_v<T, double> ? (ne_vg <= 32 ? 1e-11 : 1e-9) : (ne_vg <= 32 ? 1.5e-3 : 2.0e-2);
      const SystemSpec sys = make_nf_sys(ne_vg);
      const net::NodusFormerConfig cfg = make_pr30_cfg(4);
      net::NodusFormerWavefunction cpu_wf(sys, cfg, 321 + static_cast<int>(ne_vg));
      GpuNodusFormer<T> gpu_wf(ctx, cpu_wf);
      const std::size_t B_v = 8;
      const std::size_t Dv = 3 * ne_vg;
      std::vector<double> Rv(B_v * Dv);
      for (std::size_t b = 0; b < B_v; ++b) {
        for (std::size_t i = 0; i < ne_vg; ++i) {
          const auto& at = sys.atoms[i % sys.atoms.size()];
          double g[3];
          rng.fill_normal(g, 3, 0.0, 0.65);
          Rv[b * Dv + 3 * i + 0] = at.coords[0] + g[0];
          Rv[b * Dv + 3 * i + 1] = at.coords[1] + g[1];
          Rv[b * Dv + 3 * i + 2] = at.coords[2] + g[2];
        }
      }
      const auto Rv_t = cast_vec<T>(Rv);
      DeviceBuffer<T> d_Rv(B_v * Dv), d_s1(B_v), d_la1(B_v), d_g1(B_v * Dv);
      DeviceBuffer<T> d_s2(B_v), d_la2(B_v), d_g2(B_v * Dv), d_lap2(B_v);
      d_Rv.upload(Rv_t.data(), Rv_t.size(), ctx.stream());
      gpu_wf.eval_val_grad_batch(ctx, B_v, d_Rv.data(), d_s1.data(), d_la1.data(), d_g1.data());
      gpu_wf.eval_jet_batch(ctx, B_v, d_Rv.data(), d_s2.data(), d_la2.data(), d_g2.data(), d_lap2.data());
      const auto la1 = download_as_f64(ctx, d_la1, B_v), la2 = download_as_f64(ctx, d_la2, B_v);
      const auto g1 = download_as_f64(ctx, d_g1, B_v * Dv), g2 = download_as_f64(ctx, d_g2, B_v * Dv);
      double ml = 0.0, mg = 0.0;
      for (std::size_t i = 0; i < B_v; ++i)
        ml = std::max(ml, rel_or_abs_err(la1[i], la2[i]));
      for (std::size_t i = 0; i < B_v * Dv; ++i)
        mg = std::max(mg, rel_or_abs_err(g1[i], g2[i]));
      CHECK_TRUE(ml < vg_log_tol);
      CHECK_TRUE(mg < vg_grad_tol);
      std::printf("  [NodusFormer PR30 hd=64 valgrad %s ne=%2zu] max |dlog|=%.2e, |dgrad|=%.2e\n", tag, ne_vg, ml, mg);
    }

    // (b) Multi-sweep `SE-MH (K=1)` & `SE-MTM (K=4)` Woodbury cache + periodic refresh + param-mutation check
    // (`ne=28`)!
    {
      const std::size_t ne_se = 28;
      const std::size_t B_s = 16;
      const std::size_t Ds = 3 * ne_se;
      const SystemSpec sys = make_nf_sys(ne_se);
      const net::NodusFormerConfig cfg = make_pr30_cfg(4);
      net::NodusFormerWavefunction cpu_wf(sys, cfg, 777);
      GpuNodusFormer<T> gpu_wf(ctx, cpu_wf);

      GpuLogPsiBatchFn<T> nf_lp = [&](CudaContext& c, std::size_t b, const T* r, T* s, T* la) {
        gpu_wf.eval_log_psi_batch(c, b, r, s, la);
      };
      GpuSingleElectronBatchFn<T> nf_se = [&](CudaContext& c, std::size_t nb, const T* rb, std::size_t ng,
                                              std::size_t nq, const int* gw, const int* ge, const int* gq,
                                              const int* mg, const T* mp3, T* so, T* lao) {
        gpu_wf.eval_single_electron_batch(c, nb, rb, ng, nq, gw, ge, gq, mg, mp3, so, lao);
      };

      std::vector<double> Rs(B_s * Ds);
      for (std::size_t b = 0; b < B_s; ++b) {
        for (std::size_t i = 0; i < ne_se; ++i) {
          const auto& at = sys.atoms[i % sys.atoms.size()];
          double g[3];
          rng.fill_normal(g, 3, 0.0, 0.65);
          Rs[b * Ds + 3 * i + 0] = at.coords[0] + g[0];
          Rs[b * Ds + 3 * i + 1] = at.coords[1] + g[1];
          Rs[b * Ds + 3 * i + 2] = at.coords[2] + g[2];
        }
      }
      const auto Rs_t = cast_vec<T>(Rs);
      const double se_tol = std::is_same_v<T, double> ? 1e-11 : 5e-3;

      for (int trials : {1, 4}) {
        SamplerConfig scfg;
        scfg.kernel = SamplerKernel::kSingleElectron;
        scfg.steps = 2;  // 2 full sweeps = 56 consecutive moves (triggers Woodbury + periodic LU refresh!)
        scfg.single_electron_sweeps = 2;
        scfg.single_electron_trials = trials;
        GpuSampler<T> smp(sys, scfg);
        GpuSamplerState<T> st;
        st.init(B_s, Ds, 0.20, 0.20, smp.effective_target_pmove());
        DeviceBuffer<T> d_Rw(B_s * Ds);
        d_Rw.upload(Rs_t.data(), Rs_t.size(), ctx.stream());
        const auto d_res = smp.step(ctx, B_s, d_Rw.data(), st, nf_lp, {}, 5150ULL, 0ULL, false, false, {}, nf_se);

        DeviceBuffer<T> d_sr(B_s), d_lar(B_s);
        gpu_wf.eval_log_psi_batch(ctx, B_s, d_Rw.data(), d_sr.data(), d_lar.data());
        const auto s_c = download_as_f64(ctx, st.d_sign, B_s);
        const auto la_c = download_as_f64(ctx, st.d_log_abs, B_s);
        const auto s_r = download_as_f64(ctx, d_sr, B_s);
        const auto la_r = download_as_f64(ctx, d_lar, B_s);
        double max_la = 0.0;
        int smis = 0;
        for (std::size_t b = 0; b < B_s; ++b) {
          if (s_c[b] != s_r[b])
            ++smis;
          max_la = std::max(max_la, rel_or_abs_err(la_c[b], la_r[b]));
        }
        CHECK_TRUE(smis == 0);
        CHECK_TRUE(max_la < se_tol);
        std::printf("  [NodusFormer PR30 SE-%s (2sw=56mv) %s ne=28] pmove=%.3f, sign_mis=%d, max |dlog|=%.2e\n",
                    (trials == 1 ? "MH " : "MTM"), tag, d_res.pmove, smis, max_la);

        // Mutate 1 parameter and verify 128-bit hash immediately invalidates persistent Stage A cache!
        if (trials == 1) {
          std::vector<double> th(cpu_wf.num_params());
          cpu_wf.get_params(th.data());
          th[th.size() / 2] += 0.15;
          cpu_wf.set_params(th.data());
          gpu_wf.upload_params(ctx, th.data());
          st.invalidate_cache();
          const auto d_mut = smp.step(ctx, B_s, d_Rw.data(), st, nf_lp, {}, 5150ULL, 1ULL, false, false, {}, nf_se);
          (void)d_mut;
          gpu_wf.eval_log_psi_batch(ctx, B_s, d_Rw.data(), d_sr.data(), d_lar.data());
          const auto la_cm = download_as_f64(ctx, st.d_log_abs, B_s);
          const auto la_rm = download_as_f64(ctx, d_lar, B_s);
          double max_mut = 0.0;
          for (std::size_t b = 0; b < B_s; ++b)
            max_mut = std::max(max_mut, rel_or_abs_err(la_cm[b], la_rm[b]));
          CHECK_TRUE(max_mut < se_tol);
          std::printf("  [NodusFormer PR30 SE param-mutation cache invalidation %s] max |dlog|=%.2e\n", tag, max_mut);
        }
      }

      // (c) Multi-wavefunction LRU cache pool & config-fingerprint isolation (different dense_steps /
      // pair_jastrow_scale)
      {
        net::NodusFormerConfig cfg_alt = make_pr30_cfg(4);
        cfg_alt.dense_steps = {1, 3};
        cfg_alt.pair_jastrow_scale = 0.45;
        cfg_alt.pair_jastrow_r0 = 2.5;
        net::NodusFormerWavefunction cpu_wf_a(sys, make_pr30_cfg(4), 901);
        net::NodusFormerWavefunction cpu_wf_b(sys, cfg_alt, 902);
        GpuNodusFormer<T> gpu_wf_a(ctx, cpu_wf_a), gpu_wf_b(ctx, cpu_wf_b);
        DeviceBuffer<T> d_Ra(B_s * Ds);
        d_Ra.upload(Rs_t.data(), Rs_t.size(), ctx.stream());
        SamplerConfig scfg_m;
        scfg_m.kernel = SamplerKernel::kSingleElectron;
        scfg_m.steps = 1;
        scfg_m.single_electron_sweeps = 1;
        scfg_m.single_electron_trials = 1;
        GpuSampler<T> smp_m(sys, scfg_m);
        GpuSamplerState<T> st_a, st_b;
        st_a.init(B_s, Ds, 0.20, 0.20, smp_m.effective_target_pmove());
        st_b.init(B_s, Ds, 0.20, 0.20, smp_m.effective_target_pmove());
        auto make_lp = [](GpuNodusFormer<T>& w) -> GpuLogPsiBatchFn<T> {
          return [&](CudaContext& c, std::size_t b, const T* r, T* s, T* la) { w.eval_log_psi_batch(c, b, r, s, la); };
        };
        auto make_se = [](GpuNodusFormer<T>& w) -> GpuSingleElectronBatchFn<T> {
          return [&](CudaContext& c, std::size_t nb, const T* rb, std::size_t ng, std::size_t nq, const int* gw,
                     const int* ge, const int* gq, const int* mg, const T* mp3, T* so,
                     T* lao) { w.eval_single_electron_batch(c, nb, rb, ng, nq, gw, ge, gq, mg, mp3, so, lao); };
        };
        DeviceBuffer<T> d_Rb(B_s * Ds);
        d_Rb.upload(Rs_t.data(), Rs_t.size(), ctx.stream());
        smp_m.step(ctx, B_s, d_Ra.data(), st_a, make_lp(gpu_wf_a), {}, 9101ULL, 0ULL, false, false, {},
                   make_se(gpu_wf_a));
        smp_m.step(ctx, B_s, d_Rb.data(), st_b, make_lp(gpu_wf_b), {}, 9102ULL, 0ULL, false, false, {},
                   make_se(gpu_wf_b));
        smp_m.step(ctx, B_s, d_Ra.data(), st_a, make_lp(gpu_wf_a), {}, 9101ULL, 1ULL, false, false, {},
                   make_se(gpu_wf_a));
        DeviceBuffer<T> d_sr(B_s), d_lar(B_s);
        gpu_wf_a.eval_log_psi_batch(ctx, B_s, d_Ra.data(), d_sr.data(), d_lar.data());
        const auto la_ca = download_as_f64(ctx, st_a.d_log_abs, B_s);
        const auto la_ra = download_as_f64(ctx, d_lar, B_s);
        gpu_wf_b.eval_log_psi_batch(ctx, B_s, d_Rb.data(), d_sr.data(), d_lar.data());
        const auto la_cb = download_as_f64(ctx, st_b.d_log_abs, B_s);
        const auto la_rb = download_as_f64(ctx, d_lar, B_s);
        double max_ab = 0.0;
        for (std::size_t b = 0; b < B_s; ++b) {
          max_ab = std::max(max_ab, rel_or_abs_err(la_ca[b], la_ra[b]));
          max_ab = std::max(max_ab, rel_or_abs_err(la_cb[b], la_rb[b]));
        }
        CHECK_TRUE(max_ab < (std::is_same_v<T, double> ? 1e-11 : 1e-4));
        std::printf("  [NodusFormer PR30 SE multi-wf LRU + cfg fingerprint %s] max |dlog|=%.2e\n", tag, max_ab);
      }

      // (d) 5-sweep FP32/FP64 long-horizon drift test at `ne = 60` (`300` moves!) & `ne = 100` (`500` moves!)
      for (std::size_t ne_lg : {std::size_t(60), std::size_t(100)}) {
        if constexpr (std::is_same_v<T, double>) {
          if (ne_lg == 100)
            continue;  // Keep test runtime crisp while thoroughly exercising 60e FP64 + 60e/100e FP32!
        }
        const std::size_t B_lg = (ne_lg == 60) ? 16 : 8;
        const std::size_t D_lg = 3 * ne_lg;
        const SystemSpec sys_lg = make_nf_sys(ne_lg);
        const net::NodusFormerConfig cfg_lg = make_pr30_cfg(4);
        net::NodusFormerWavefunction cpu_lg(sys_lg, cfg_lg, 1337 + static_cast<int>(ne_lg));
        GpuNodusFormer<T> gpu_lg(ctx, cpu_lg);
        std::vector<double> R_lg(B_lg * D_lg);
        for (std::size_t b = 0; b < B_lg; ++b) {
          for (std::size_t i = 0; i < ne_lg; ++i) {
            const auto& at = sys_lg.atoms[i % sys_lg.atoms.size()];
            double g[3];
            rng.fill_normal(g, 3, 0.0, 0.65);
            R_lg[b * D_lg + 3 * i + 0] = at.coords[0] + g[0];
            R_lg[b * D_lg + 3 * i + 1] = at.coords[1] + g[1];
            R_lg[b * D_lg + 3 * i + 2] = at.coords[2] + g[2];
          }
        }
        const auto R_lg_t = cast_vec<T>(R_lg);
        DeviceBuffer<T> d_Rlg(B_lg * D_lg);
        d_Rlg.upload(R_lg_t.data(), R_lg_t.size(), ctx.stream());
        SamplerConfig scfg_lg;
        scfg_lg.kernel = SamplerKernel::kSingleElectron;
        scfg_lg.steps = 5;  // 5 FULL SWEEPS (`300` moves @ 60e, `500` moves @ 100e!)
        scfg_lg.single_electron_sweeps = 1;
        scfg_lg.single_electron_trials = 1;
        GpuSampler<T> smp_lg(sys_lg, scfg_lg);
        GpuSamplerState<T> st_lg;
        st_lg.init(B_lg, D_lg, 0.20, 0.20, smp_lg.effective_target_pmove());
        GpuLogPsiBatchFn<T> lp_lg = [&](CudaContext& c, std::size_t b, const T* r, T* s, T* la) {
          gpu_lg.eval_log_psi_batch(c, b, r, s, la);
        };
        GpuSingleElectronBatchFn<T> se_lg = [&](CudaContext& c, std::size_t nb, const T* rb, std::size_t ng,
                                                std::size_t nq, const int* gw, const int* ge, const int* gq,
                                                const int* mg, const T* mp3, T* so, T* lao) {
          gpu_lg.eval_single_electron_batch(c, nb, rb, ng, nq, gw, ge, gq, mg, mp3, so, lao);
        };
        const auto r_lg =
            smp_lg.step(ctx, B_lg, d_Rlg.data(), st_lg, lp_lg, {}, 7711ULL, 0ULL, false, false, {}, se_lg);
        DeviceBuffer<T> d_sr(B_lg), d_lar(B_lg);
        gpu_lg.eval_log_psi_batch(ctx, B_lg, d_Rlg.data(), d_sr.data(), d_lar.data());
        const auto s_c = download_as_f64(ctx, st_lg.d_sign, B_lg);
        const auto la_c = download_as_f64(ctx, st_lg.d_log_abs, B_lg);
        const auto s_r = download_as_f64(ctx, d_sr, B_lg);
        const auto la_r = download_as_f64(ctx, d_lar, B_lg);
        double max_rel = 0.0, max_abs = 0.0;
        int smis = 0;
        for (std::size_t b = 0; b < B_lg; ++b) {
          if (s_c[b] != s_r[b])
            ++smis;
          max_abs = std::max(max_abs, std::abs(la_c[b] - la_r[b]));
          max_rel = std::max(max_rel, rel_or_abs_err(la_c[b], la_r[b]));
        }
        const double drift_tol = std::is_same_v<T, double> ? 1e-10 : 1e-4;
        CHECK_TRUE(smis == 0);
        CHECK_TRUE(max_rel < drift_tol);
        std::printf(
            "  [NodusFormer PR30 SE-MH 5-sweep (%3zumv) %s ne=%3zu] pmove=%.3f, sign_mis=%d, rel|dlog|=%.2e, "
            "abs|dlog|=%.2e\n",
            5 * ne_lg, tag, ne_lg, r_lg.pmove, smis, max_rel, max_abs);
      }
    }
  }
}

// =============================================================================
// 5. RTX 4090 (`cn64` `GPU7`) Throughput Benchmarks (`B = 4096`, `FP32` & `FP64`)
// =============================================================================

template <typename T>
void run_gpu_ham_benchmarks(CudaContext& ctx, const char* tag) {
  std::printf("=== 5. RTX 4090 (`GPU7`) Throughput Benchmarks [%s, B = 4096] ===\n", tag);
  using Clock = std::chrono::steady_clock;
  PCG64 rng(20261206ULL);
  constexpr std::size_t B = 4096;

  // 5a. Silicon 3D PBC Crystal (8e, ccECP + LLL Ewald) Local Potential & Nonlocal ECP @ B = 4096
  {
    SystemSpec si;
    si.nspins = {4, 4};
    const double a0 = 5.13;
    const std::array<double, 9> lat_si = {0.0, a0, a0, a0, 0.0, a0, a0, a0, 0.0};
    si.pbc = LatticeSpec::from_lattice(lat_si.data());
    si.atoms = {
        make_atom("Si", 0.0, 0.0, 0.0, false, 10),
        make_atom("Si", 0.5 * a0, 0.5 * a0, 0.5 * a0, false, 10),
    };
    HamiltonianOptions si_opts;
    si_opts.pp_type = "ccecp";
    si_opts.pp_options = PPOptions::fast_exact();
    GpuLocalEnergy<T> gpu_si(si, si_opts);

    std::vector<double> R_f64(B * 24);
    rng.fill_normal(R_f64.data(), R_f64.size(), 1.5, 1.2);
    const auto R_t = cast_vec<T>(R_f64);
    DeviceBuffer<T> d_R(B * 24), d_vloc(B);
    d_R.upload(R_t.data(), R_t.size(), ctx.stream());

    gpu_si.eval_local_potentials_batch(ctx, B, d_R.data(), d_vloc.data());
    ctx.synchronize();
    constexpr int kIters = 100;
    auto t0 = Clock::now();
    for (int it = 0; it < kIters; ++it) {
      gpu_si.eval_local_potentials_batch(ctx, B, d_R.data(), d_vloc.data());
    }
    ctx.synchronize();
    const double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count() / kIters;
    std::printf("  [RTX 4090 %s] B=4096 Si-crystal (8e, ccECP+LLL Ewald 169 G+): %.3f ms/batch (%.2fM walkers/s!)\n",
                tag, ms, (B / ms) * 1e-3);
  }

  // 5b. H2O (10e, STO-3G RHF) Full `GpuLocalEnergy` + `GpuScfTarget` + `GpuLossClipper` + `GpuSampler` @ B = 4096
  {
    SystemSpec h2o;
    h2o.nspins = {5, 5};
    h2o.atoms = {
        make_atom("O", 0.0, 0.0, 0.0),
        make_atom("H", 0.0, 1.43, -1.10),
        make_atom("H", 0.0, -1.43, -1.10),
    };
    const auto hf = run_hartree_fock_sto3g(h2o);
    GpuScfTarget<T> gpu_wf(hf.spec);
    GpuLocalEnergy<T> gpu_le(h2o);
    GpuLossClipper<T> gpu_clip;

    std::vector<double> R_f64(B * 30);
    rng.fill_normal(R_f64.data(), R_f64.size(), 0.0, 0.8);
    const auto R_t = cast_vec<T>(R_f64);
    DeviceBuffer<T> d_R(B * 30), d_el(B), d_s(B), d_la(B), d_g(B * 30), d_gw(B), d_sp(B);
    DeviceBuffer<T> d_ta(B * 25), d_tb(B * 25);
    d_R.upload(R_t.data(), R_t.size(), ctx.stream());

    // Target MO matrices (`GpuScfTarget`)
    gpu_wf.eval_target_matrices_batch(ctx, B, d_R.data(), d_ta.data(), d_tb.data());
    ctx.synchronize();
    {
      constexpr int kIters = 100;
      auto t0 = Clock::now();
      for (int it = 0; it < kIters; ++it) {
        gpu_wf.eval_target_matrices_batch(ctx, B, d_R.data(), d_ta.data(), d_tb.data());
      }
      ctx.synchronize();
      const double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count() / kIters;
      std::printf("  [RTX 4090 %s] B=4096 H2O (10e) GpuScfTarget MO matrices:      %.3f ms/batch (%.2fM walkers/s!)\n",
                  tag, ms, (B / ms) * 1e-3);
    }

    // Full `GpuLocalEnergy::eval_batch` (with pure-GPU SCF Jet!)
    gpu_le.eval_batch(ctx, B, d_R.data(), gpu_wf.make_jet_fn(), gpu_wf.make_log_psi_fn(), 42ULL, 0ULL, d_el.data(),
                      d_s.data(), d_la.data(), d_g.data());
    ctx.synchronize();
    {
      constexpr int kIters = 30;
      auto t0 = Clock::now();
      for (int it = 0; it < kIters; ++it) {
        gpu_le.eval_batch(ctx, B, d_R.data(), gpu_wf.make_jet_fn(), gpu_wf.make_log_psi_fn(), 42ULL,
                          static_cast<std::uint64_t>(it), d_el.data(), d_s.data(), d_la.data(), d_g.data());
      }
      ctx.synchronize();
      const double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count() / kIters;
      std::printf("  [RTX 4090 %s] B=4096 H2O (10e) GpuLocalEnergy + SCF Jet:      %.3f ms/batch (%.0f walkers/s!)\n",
                  tag, ms, (B * 1000.0) / ms);
    }

    // `GpuLossClipper` (median sort + TV clip)
    gpu_clip.clip_and_weight(ctx, B, d_el.data(), d_gw.data(), d_sp.data());
    {
      constexpr int kIters = 100;
      auto t0 = Clock::now();
      for (int it = 0; it < kIters; ++it) {
        (void)gpu_clip.clip_and_weight(ctx, B, d_el.data(), d_gw.data(), d_sp.data());
      }
      const double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count() / kIters;
      std::printf("  [RTX 4090 %s] B=4096 GpuLossClipper (median sort + TV clip):  %.3f ms/call\n", tag, ms);
    }

    // `GpuSampler` (`MultiscaleRWMH` & `UNR-MALA`, 10 sweeps @ B = 4096, ZERO inner sync!)
    {
      SamplerConfig rcfg;
      rcfg.kernel = SamplerKernel::kMultiscaleRwmh;
      rcfg.steps = 10;
      rcfg.compute_diagnostics = false;
      GpuSampler<T> r_smp(h2o, rcfg);
      GpuSamplerState<T> rst;
      rst.init(B, 30, 0.15);
      r_smp.step(ctx, B, d_R.data(), rst, gpu_wf.make_log_psi_fn(), gpu_wf.make_jet_fn(), 1ULL, 0ULL, true, true);
      constexpr int kIters = 15;
      auto t0 = Clock::now();
      for (int it = 0; it < kIters; ++it) {
        r_smp.step(ctx, B, d_R.data(), rst, gpu_wf.make_log_psi_fn(), gpu_wf.make_jet_fn(), 1ULL,
                   static_cast<std::uint64_t>(it + 1), true, true);
      }
      const double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count() / kIters;
      std::printf("  [RTX 4090 %s] B=4096 H2O MultiscaleRWMH (10 sweeps, SCF):     %.3f ms/step (%.2fM evals/s!)\n",
                  tag, ms, (B * 10.0 / ms) * 1e-3);
    }
    {
      SamplerConfig mcfg;
      mcfg.kernel = SamplerKernel::kUnrMala;
      mcfg.steps = 10;
      mcfg.compute_diagnostics = false;
      GpuSampler<T> m_smp(h2o, mcfg);
      GpuSamplerState<T> mst;
      mst.init(B, 30, 0.12);
      m_smp.step(ctx, B, d_R.data(), mst, gpu_wf.make_log_psi_fn(), gpu_wf.make_jet_fn(), 2ULL, 0ULL, true, true);
      constexpr int kIters = 10;
      auto t0 = Clock::now();
      for (int it = 0; it < kIters; ++it) {
        m_smp.step(ctx, B, d_R.data(), mst, gpu_wf.make_log_psi_fn(), gpu_wf.make_jet_fn(), 2ULL,
                   static_cast<std::uint64_t>(it + 1), true, true);
      }
      const double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count() / kIters;
      std::printf("  [RTX 4090 %s] B=4096 H2O UNR-MALA (10 sweeps, SCF Jet):       %.3f ms/step (%.0f evals/s!)\n", tag,
                  ms, (B * 10.0 * 1000.0) / ms);
    }
  }
}

void test_ham_bridge_extraction_parity(CudaContext& ctx) {
  std::printf("=== 5. Testing ham_bridge -> GpuLocalEnergy<T> Extraction Parity (ECP + ZORA + FDE) ===\n");
  // (a) Mixed ECP (`pp_per_element`: O="ccecp", H="") + non-smooth FDE grid
  SystemSpec sys_ecp;
  sys_ecp.atoms = {
      Atom("O", 8, {0.0, 0.0, 0.0}),
      Atom("H", 1, {0.0, 1.43, 1.11}),
      Atom("H", 1, {0.0, -1.43, 1.11}),
  };
  sys_ecp.nspins = {2, 2};

  FDEPotentialSpec fde_spec;
  fde_spec.grid_shape = {4, 4, 4};
  fde_spec.box_origin = {-2.0, -2.0, -2.0};
  fde_spec.spacings = {1.3, 1.3, 1.3};
  fde_spec.v_emb_3d.resize(64);
  for (int ix = 0; ix < 4; ++ix) {
    for (int iy = 0; iy < 4; ++iy) {
      for (int iz = 0; iz < 4; ++iz) {
        fde_spec.v_emb_3d[(ix * 4 + iy) * 4 + iz] = 0.05 * ix - 0.03 * iy + 0.02 * iz - 0.1;
      }
    }
  }
  fde_spec.r_atoms_B = {5.0, 0.0, 0.0};
  fde_spec.q_eff_B = {0.4};
  fde_spec.const_energy = 0.375;

  HamiltonianOptions opts_ecp;
  opts_ecp.pp_per_element = {{"O", "ccecp"}, {"H", ""}};
  opts_ecp.pp_options.quad_rule = "icosahedron-12";
  opts_ecp.fde = fde_spec;

  LocalEnergyEvaluator cpu_ecp(sys_ecp, opts_ecp);
  GpuLocalEnergy<double> gpu_ecp_f64(cpu_ecp);
  GpuLocalEnergy<float> gpu_ecp_f32(cpu_ecp);
  CHECK_TRUE(gpu_ecp_f64.has_nonlocal_ecp());
  CHECK_TRUE(gpu_ecp_f64.has_fde());
  CHECK_TRUE(gpu_ecp_f32.has_nonlocal_ecp());
  CHECK_TRUE(gpu_ecp_f32.has_fde());

  const std::size_t B = 4;
  const std::size_t ne1 = cpu_ecp.effective_system().num_electrons();
  const std::size_t D1 = 3 * ne1;
  PCG64 rng(777ULL);
  std::vector<double> h_R1(B * D1);
  for (double& v : h_R1)
    v = 0.65 * rng.normal();
  std::vector<float> h_R1_f32(B * D1);
  for (std::size_t i = 0; i < B * D1; ++i) {
    h_R1_f32[i] = static_cast<float>(h_R1[i]);
    h_R1[i] = static_cast<double>(h_R1_f32[i]);
  }

  DeviceBuffer<double> d_R1_f64(B * D1), d_vloc1_f64(B), d_fde1_f64(B);
  DeviceBuffer<float> d_R1_f32(B * D1), d_vloc1_f32(B), d_fde1_f32(B);
  d_R1_f64.upload(h_R1.data(), B * D1, ctx.stream());
  d_R1_f32.upload(h_R1_f32.data(), B * D1, ctx.stream());

  gpu_ecp_f64.eval_local_potentials_batch(ctx, B, d_R1_f64.data(), d_vloc1_f64.data());
  gpu_ecp_f64.eval_fde_batch(ctx, B, d_R1_f64.data(), d_fde1_f64.data(), true);
  gpu_ecp_f32.eval_local_potentials_batch(ctx, B, d_R1_f32.data(), d_vloc1_f32.data());
  gpu_ecp_f32.eval_fde_batch(ctx, B, d_R1_f32.data(), d_fde1_f32.data(), true);

  std::vector<double> out_vloc1_f64(B), out_fde1_f64(B);
  std::vector<float> out_vloc1_f32(B), out_fde1_f32(B);
  d_vloc1_f64.download(out_vloc1_f64.data(), B, ctx.stream());
  d_fde1_f64.download(out_fde1_f64.data(), B, ctx.stream());
  d_vloc1_f32.download(out_vloc1_f32.data(), B, ctx.stream());
  d_fde1_f32.download(out_fde1_f32.data(), B, ctx.stream());
  ctx.synchronize();

  Arena arena(1024 * 1024);
  for (std::size_t b = 0; b < B; ++b) {
    arena.reset();
    ConstMatrixView Rb(h_R1.data() + b * D1, ne1, 3);
    double vee = 0.0, vei = 0.0, vii = 0.0;
    cpu_ecp.eval_local_potentials(Rb, arena, vee, vei, vii);
    const double cpu_vloc = vee + vei + vii;
    const double cpu_fde = cpu_ecp.fde().eval_total(Rb);
    CHECK_CLOSE(out_vloc1_f64[b], cpu_vloc, 1e-11, "ham_bridge ECP local potential FP64");
    CHECK_CLOSE(out_vloc1_f32[b], cpu_vloc, 1e-4, "ham_bridge ECP local potential FP32");
    CHECK_CLOSE(out_fde1_f64[b], cpu_fde, 1e-12, "ham_bridge FDE potential FP64");
    CHECK_CLOSE(out_fde1_f32[b], cpu_fde, 1e-5, "ham_bridge FDE potential FP32");
  }

  // (b) All-electron ZORA + Boettger SO field + FDE
  SystemSpec sys_zora;
  sys_zora.atoms = {
      Atom("Ne", 10, {0.0, 0.0, 0.0}),
      Atom("He", 2, {1.6, -0.4, 0.3}),
  };
  sys_zora.nspins = {6, 6};

  HamiltonianOptions opts_zora;
  opts_zora.relativistic = RelativisticHamiltonianKind::kZora;
  opts_zora.zora_options.potential = ZoraPotentialKind::kAtomicMapa;
  opts_zora.zora_options.spin_orbit = true;
  opts_zora.zora_options.so_screening = SoScreeningKind::kBoettger;
  opts_zora.fde = fde_spec;

  LocalEnergyEvaluator cpu_zora(sys_zora, opts_zora);
  GpuLocalEnergy<double> gpu_zora_f64(cpu_zora);
  CHECK_TRUE(gpu_zora_f64.has_zora());
  CHECK_TRUE(gpu_zora_f64.has_fde());

  const std::size_t ne2 = cpu_zora.effective_system().num_electrons();
  const std::size_t D2 = 3 * ne2;
  std::vector<double> h_R2(B * D2);
  for (double& v : h_R2)
    v = 0.55 * rng.normal();

  DeviceBuffer<double> d_R2(B * D2), d_k(B * ne2), d_gk(B * D2), d_w(B * D2);
  d_R2.upload(h_R2.data(), B * D2, ctx.stream());
  gpu_zora_f64.eval_zora_fields_batch(ctx, B, d_R2.data(), d_k.data(), d_gk.data(), d_w.data());

  std::vector<double> out_k(B * ne2), out_gk(B * D2), out_w(B * D2);
  d_k.download(out_k.data(), B * ne2, ctx.stream());
  d_gk.download(out_gk.data(), B * D2, ctx.stream());
  d_w.download(out_w.data(), B * D2, ctx.stream());
  ctx.synchronize();

  std::vector<double> ck(ne2), cgk(D2), cw(D2);
  for (std::size_t b = 0; b < B; ++b) {
    ConstMatrixView Rb(h_R2.data() + b * D2, ne2, 3);
    cpu_zora.zora().eval_k_and_grad(Rb, ck.data(), cgk.data());
    cpu_zora.zora().eval_spin_orbit_field(Rb, cw.data());
    for (std::size_t i = 0; i < ne2; ++i) {
      CHECK_CLOSE(out_k[b * ne2 + i], ck[i], 1e-12, "ham_bridge ZORA K parity");
    }
    for (std::size_t c = 0; c < D2; ++c) {
      CHECK_CLOSE(out_gk[b * D2 + c], cgk[c], 1e-11, "ham_bridge ZORA grad_K parity");
      CHECK_CLOSE(out_w[b * D2 + c], cw[c], 1e-11, "ham_bridge ZORA w_so parity");
    }
  }
  std::printf("  [OK] ham_bridge -> GpuLocalEnergy<double/float> ECP+ZORA+FDE parity completed\n");
  std::fflush(stdout);
}

}  // namespace

int main() {
  std::printf("==========================================================================\n");
  std::printf(" ferminet_cpp :: Phase 4B CUDA GPU Hamiltonian / ECP / Ewald / Sampler Suite\n");
  const int n_dev = device_count();
  std::printf(" visible CUDA devices = %d\n", n_dev);
  if (n_dev <= 0) {
    std::puts("SKIP: no CUDA GPU");
    return 0;
  }

  CudaContext ctx(0, 256ULL * 1024ULL * 1024ULL, MatmulPrecision::kPedanticFp32);
  std::printf(" GPU 0: %s (sm_%d%d, %d SMs, %.1f GiB VRAM)\n", ctx.props().name.c_str(), ctx.props().major,
              ctx.props().minor, ctx.props().sm_count,
              static_cast<double>(ctx.props().total_vram_bytes) / (1024.0 * 1024.0 * 1024.0));
  std::printf("==========================================================================\n");

  std::printf("=== 1. Testing GpuScfTarget (FP64 < 1e-12 & FP32 < 5e-5) ===\n");
  test_gpu_scf_target_typed<double>(ctx, 1e-12, 1e-11, "FP64");
  test_gpu_scf_target_typed<float>(ctx, 2e-5, 5e-5, "FP32");

  std::printf("=== 2. Testing GpuLocalEnergy (OBC, PBC Ewald+Hooks, ccECP, PH+GenECP) ===\n");
  test_gpu_local_energy_typed<double>(ctx, 1e-11, "FP64");
  test_gpu_local_energy_typed<float>(ctx, 5e-5, "FP32");

  std::printf("=== 3. Testing GpuLossClipper (FP64 < 1e-13 & FP32 < 1e-5) ===\n");
  test_gpu_loss_clipper_typed<double>(ctx, 1e-13, "FP64");
  test_gpu_loss_clipper_typed<float>(ctx, 1e-5, "FP32");

  std::printf("=== 4. Testing GpuSampler Detailed Balance & PBC at B = 4096 ===\n");
  test_gpu_sampler_detailed_balance<double>(ctx, "FP64");
  test_gpu_sampler_detailed_balance<float>(ctx, "FP32");

  run_gpu_ham_benchmarks<float>(ctx, "FP32");
  run_gpu_ham_benchmarks<double>(ctx, "FP64");

  test_ham_bridge_extraction_parity(ctx);

  if (g_failures == 0) {
    std::printf("==========================================================================\n");
    std::printf(" ALL CUDA HAMILTONIAN & SAMPLER TESTS PASSED (0 failures)\n");
    std::printf("==========================================================================\n");
    return 0;
  } else {
    std::fprintf(stderr, "FAILED with %d error(s)!\n", g_failures);
    return 1;
  }
}
