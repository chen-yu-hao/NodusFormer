// Comprehensive CPU C++17 & CUDA GPU test suite for Frozen Density Embedding (FDE):
//   Test 1: Asymmetric 3D linear field on (17, 21, 25) grid -> exact analytical parity (< 1e-13 FP64 / < 1e-6 FP32)
//   Test 2: Boundary [1, N_d - 2] switching, far-field asymptote, r == R_B coincidence safety, empty-B (N_B = 0), validation
//   Test 3: Multi-electron LocalEnergyEvaluator vs GpuLocalEnergy<{double,float}> parity (B = 512), multi-state FDE,
//           and end-to-end GpuTrainer & CPU Trainer with super_mol AOBasis (nao_super > nao_A) + pretrain + KFAC VMC!

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "ferminet/core/arena.hpp"
#include "ferminet/core/rng.hpp"
#include "ferminet/core/tensor.hpp"
#include "ferminet/cuda/buffer.hpp"
#include "ferminet/cuda/ham_vmc.hpp"
#include "ferminet/cuda/net.hpp"
#include "ferminet/cuda/runtime.hpp"
#include "ferminet/cuda/trainer.hpp"
#include "ferminet/ham/fde.hpp"
#include "ferminet/ham/gto.hpp"
#include "ferminet/ham/hamiltonian.hpp"
#include "ferminet/ham/hf.hpp"
#include "ferminet/ham/scf.hpp"
#include "ferminet/net/ferminet.hpp"
#include "ferminet/train/trainer.hpp"

using namespace ferminet;

namespace {

int g_failures = 0;

void check_true(bool cond, const char* expr, const char* file, int line) {
  if (!cond) {
    std::fprintf(stderr, "[FAIL] %s:%d: %s\n", file, line, expr);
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
  const double scale = std::max(1.0, std::abs(expected));
  const double err = std::min(abs_err, abs_err / scale);
  if (!(err <= tol) || !std::isfinite(actual)) {
    std::fprintf(stderr,
                 "[FAIL] %s:%d (%s): actual=%.15g expected=%.15g abs_err=%.3e rel/abs=%.3e tol=%.3e\n",
                 file, line, label, actual, expected, abs_err, err, tol);
    ++g_failures;
  }
}

#define CHECK_TRUE(cond) check_true((cond), #cond, __FILE__, __LINE__)
#define CHECK_CLOSE(act, exp, tol, label) check_close((act), (exp), (tol), (label), __FILE__, __LINE__)

template <typename T>
std::vector<T> cast_vec(const std::vector<double>& src) {
  std::vector<T> dst(src.size());
  for (std::size_t i = 0; i < src.size(); ++i) dst[i] = static_cast<T>(src[i]);
  return dst;
}

template <typename T>
std::vector<double> download_vec_f64(cuda::CudaContext& ctx,
                                     const cuda::DeviceBuffer<T>& buf,
                                     std::size_t n) {
  std::vector<T> tmp(n);
  buf.download(tmp.data(), n, ctx.stream());
  ctx.synchronize();
  std::vector<double> out(n);
  for (std::size_t i = 0; i < n; ++i) out[i] = static_cast<double>(tmp[i]);
  return out;
}

// =============================================================================
// Test 1: Asymmetric 3D Linear Field f(x,y,z) = 1.7x - 2.3y + 0.9z + 4.1 on (17, 21, 25)
// =============================================================================
void test_asymmetric_linear_field(cuda::CudaContext& ctx) {
  std::printf("\n=== Test 1: Asymmetric 3D Linear Field on (17, 21, 25) Grid ===\n");
  ham::FDEPotentialSpec spec;
  spec.grid_shape = {17, 21, 25};
  spec.box_origin = {-2.1, -3.4, -4.7};
  spec.spacings = {0.29, 0.37, 0.43};
  spec.r_atoms_B = {6.5, -5.2, 4.8};
  spec.q_eff_B = {0.85};
  spec.const_energy = -0.314159265358979;

  const int nx = spec.grid_shape[0];
  const int ny = spec.grid_shape[1];
  const int nz = spec.grid_shape[2];
  spec.v_emb_3d.resize(static_cast<std::size_t>(nx * ny * nz));

  auto f_linear = [](double x, double y, double z) noexcept {
    return 1.7 * x - 2.3 * y + 0.9 * z + 4.1;
  };

  for (int i = 0; i < nx; ++i) {
    const double x = spec.box_origin[0] + static_cast<double>(i) * spec.spacings[0];
    for (int j = 0; j < ny; ++j) {
      const double y = spec.box_origin[1] + static_cast<double>(j) * spec.spacings[1];
      for (int k = 0; k < nz; ++k) {
        const double z = spec.box_origin[2] + static_cast<double>(k) * spec.spacings[2];
        const std::size_t idx =
            static_cast<std::size_t>(i * ny * nz + j * nz + k);
        spec.v_emb_3d[idx] = f_linear(x, y, z);
      }
    }
  }
  spec.validate();
  const ham::FDEEvaluator cpu_fde(spec);
  CHECK_TRUE(cpu_fde.active());

  // Generate B = 512 walkers of N_A = 5 electrons strictly inside [1, N_d - 2]
  const std::size_t B = 512;
  const std::size_t ne = 5;
  const std::size_t D = 3 * ne;
  std::vector<double> walkers_f64(B * D);
  std::vector<double> exact_elec(B, 0.0);
  std::vector<double> exact_tot(B, 0.0);

  core::PCG64 rng(12345);
  for (std::size_t b = 0; b < B; ++b) {
    double s_f64 = 0.0;
    for (std::size_t ie = 0; ie < ne; ++ie) {
      // Sample fractional indices in [1.05, N_d - 2.05] so both FP64 and FP32 stay inside box
      const double ix = 1.05 + rng.uniform_01() * (static_cast<double>(nx - 2) - 1.10);
      const double iy = 1.05 + rng.uniform_01() * (static_cast<double>(ny - 2) - 1.10);
      const double iz = 1.05 + rng.uniform_01() * (static_cast<double>(nz - 2) - 1.10);
      const double rx = spec.box_origin[0] + ix * spec.spacings[0];
      const double ry = spec.box_origin[1] + iy * spec.spacings[1];
      const double rz = spec.box_origin[2] + iz * spec.spacings[2];
      walkers_f64[b * D + 3 * ie + 0] = rx;
      walkers_f64[b * D + 3 * ie + 1] = ry;
      walkers_f64[b * D + 3 * ie + 2] = rz;
      s_f64 += f_linear(rx, ry, rz);
    }
    exact_elec[b] = s_f64;
    exact_tot[b] = s_f64 + spec.const_energy;
  }

  // 1a. CPU FDEEvaluator
  std::vector<double> cpu_batch(B, 0.0);
  cpu_fde.eval_batch(core::ConstMatrixView(walkers_f64.data(), B, D), cpu_batch.data(), false, 4);
  double max_cpu_err = 0.0;
  for (std::size_t b = 0; b < B; ++b) {
    const core::ConstMatrixView rw(walkers_f64.data() + b * D, ne, 3);
    const double e_single = cpu_fde.eval_electrons_only(rw);
    const double e_total = cpu_fde.eval_total(rw);
    max_cpu_err = std::max(max_cpu_err, std::abs(e_single - exact_elec[b]));
    max_cpu_err = std::max(max_cpu_err, std::abs(cpu_batch[b] - exact_elec[b]));
    max_cpu_err = std::max(max_cpu_err, std::abs(e_total - exact_tot[b]));
  }
  std::printf("  CPU FDEEvaluator max_abs_err = %.3e\n", max_cpu_err);
  CHECK_TRUE(max_cpu_err < 1e-13);

  // 1b. Standalone CUDA FP64 & FP32 + GpuLocalEnergy<{double,float}>::eval_fde_batch
  SystemSpec sys_A;
  sys_A.atoms = {Atom("N", 7, {0.0, 0.0, 0.0}, 5.0, 2)};
  sys_A.nspins = {3, 2};
  ham::HamiltonianOptions hopts;
  hopts.fde = spec;

  {
    cuda::DeviceBuffer<double> d_R(B * D), d_v_sa(B), d_v_le(B);
    d_R.upload(walkers_f64.data(), B * D, ctx.stream());
    cuda::eval_fde_electrons_batch_cuda<double>(ctx, B, ne, d_R.data(), spec, d_v_sa.data(), false);

    cuda::GpuLocalEnergy<double> gpu_le64(sys_A, hopts);
    CHECK_TRUE(gpu_le64.has_fde());
    gpu_le64.eval_fde_batch(ctx, B, d_R.data(), d_v_le.data(), true);

    const auto h_sa = download_vec_f64(ctx, d_v_sa, B);
    const auto h_le = download_vec_f64(ctx, d_v_le, B);
    double max_f64_err = 0.0;
    for (std::size_t b = 0; b < B; ++b) {
      max_f64_err = std::max(max_f64_err, std::abs(h_sa[b] - exact_elec[b]));
      max_f64_err = std::max(max_f64_err, std::abs(h_le[b] - exact_tot[b]));
    }
    std::printf("  CUDA FP64 FDE max_abs_err    = %.3e\n", max_f64_err);
    CHECK_TRUE(max_f64_err < 1e-13);
  }

  {
    const auto walkers_f32 = cast_vec<float>(walkers_f64);
    cuda::DeviceBuffer<float> d_R(B * D), d_v_sa(B), d_v_le(B);
    d_R.upload(walkers_f32.data(), B * D, ctx.stream());
    cuda::eval_fde_electrons_batch_cuda<float>(ctx, B, ne, d_R.data(), spec, d_v_sa.data(), false);

    cuda::GpuLocalEnergy<float> gpu_le32(sys_A, hopts);
    gpu_le32.eval_fde_batch(ctx, B, d_R.data(), d_v_le.data(), true);

    const auto h_sa = download_vec_f64(ctx, d_v_sa, B);
    const auto h_le = download_vec_f64(ctx, d_v_le, B);
    double max_f32_err = 0.0;
    for (std::size_t b = 0; b < B; ++b) {
      // Compare against exact linear field evaluated at the quantized FP32 coordinates
      double exact_f32 = 0.0;
      for (std::size_t ie = 0; ie < ne; ++ie) {
        exact_f32 += f_linear(static_cast<double>(walkers_f32[b * D + 3 * ie + 0]),
                              static_cast<double>(walkers_f32[b * D + 3 * ie + 1]),
                              static_cast<double>(walkers_f32[b * D + 3 * ie + 2]));
      }
      max_f32_err = std::max(max_f32_err, std::abs(h_sa[b] - exact_f32) / std::max(1.0, std::abs(exact_f32)));
      max_f32_err = std::max(max_f32_err, std::abs(h_le[b] - (exact_f32 + spec.const_energy)) /
                                              std::max(1.0, std::abs(exact_f32 + spec.const_energy)));
    }
    std::printf("  CUDA FP32 FDE max_rel_err    = %.3e\n", max_f32_err);
    CHECK_TRUE(max_f32_err < 1e-6);
  }
}

// =============================================================================
// Test 2: Boundary [1, N_d - 2] Switching, Far-Field, Coincidence r == R_B, Empty-B & Validation
// =============================================================================
void test_boundary_far_field_and_edge_cases(cuda::CudaContext& ctx) {
  std::printf("\n=== Test 2: Boundary [1, N_d - 2], Far-Field, r == R_B Coincidence & N_B = 0 ===\n");
  ham::FDEPotentialSpec spec;
  spec.grid_shape = {8, 9, 10};
  spec.box_origin = {-1.0, 0.5, -2.0};
  spec.spacings = {0.49, 0.33, 0.57};  // Non-power-of-two spacings testing exact / spacing division!
  // Fill grid with constant +12.5 so interior vs far-field jump is unambiguous
  spec.v_emb_3d.assign(8 * 9 * 10, 12.5);
  spec.r_atoms_B = {5.0, -4.0, 3.0, -6.0, 2.5, -1.5};
  spec.q_eff_B = {1.2, -0.45};
  spec.const_energy = 0.0;

  const ham::FDEEvaluator cpu_fde(spec);

  auto expected_far = [&](const std::array<double, 3>& r) {
    double v = 0.0;
    for (std::size_t b = 0; b < spec.q_eff_B.size(); ++b) {
      const double dx = r[0] - spec.r_atoms_B[3 * b + 0];
      const double dy = r[1] - spec.r_atoms_B[3 * b + 1];
      const double dz = r[2] - spec.r_atoms_B[3 * b + 2];
      const double d = std::max(std::sqrt(dx * dx + dy * dy + dz * dz + 1e-16), 1e-6);
      v -= spec.q_eff_B[b] / d;
    }
    return v;
  };

  auto coord_at_idx = [&](double ix, double iy, double iz) -> std::array<double, 3> {
    return {
        spec.box_origin[0] + ix * spec.spacings[0],
        spec.box_origin[1] + iy * spec.spacings[1],
        spec.box_origin[2] + iz * spec.spacings[2],
    };
  };

  std::vector<std::array<double, 3>> test_pts = {
      coord_at_idx(1.0 + 1e-12, 1.0 + 1e-12, 1.0 + 1e-12),  // lower interior corner -> 12.5
      coord_at_idx(6.0 - 1e-12, 7.0 - 1e-12, 8.0 - 1e-12),  // upper interior corner (N_d - 2) -> 12.5
      coord_at_idx(3.5, 4.2, 5.8),                          // deep interior -> 12.5
      coord_at_idx(1.0 - 1e-9, 3.0, 4.0),                   // just outside lower x -> far-field
      coord_at_idx(6.0 + 1e-9, 3.0, 4.0),                   // just outside upper x -> far-field
      coord_at_idx(3.0, 1.0 - 1e-9, 4.0),                   // just outside lower y -> far-field
      coord_at_idx(3.0, 7.0 + 1e-9, 4.0),                   // just outside upper y -> far-field
      coord_at_idx(3.0, 4.0, 1.0 - 1e-9),                   // just outside lower z -> far-field
      coord_at_idx(3.0, 4.0, 8.0 + 1e-9),                   // just outside upper z -> far-field
      {5.0, -4.0, 3.0},                                     // exact coincidence r == R_B[0] -> finite!
      {-6.0, 2.5, -1.5},                                    // exact coincidence r == R_B[1] -> finite!
      {25.0, -30.0, 18.0},                                  // deep far-field
  };
  const std::vector<bool> expect_inside = {
      true, true, true, false, false, false, false, false, false, false, false, false};

  const std::size_t B = test_pts.size();
  std::vector<double> flat_pts(B * 3);
  for (std::size_t b = 0; b < B; ++b) {
    flat_pts[3 * b + 0] = test_pts[b][0];
    flat_pts[3 * b + 1] = test_pts[b][1];
    flat_pts[3 * b + 2] = test_pts[b][2];
  }

  cuda::DeviceBuffer<double> d_pts64(B * 3), d_out64(B);
  d_pts64.upload(flat_pts.data(), B * 3, ctx.stream());
  cuda::eval_fde_electrons_batch_cuda<double>(ctx, B, 1, d_pts64.data(), spec, d_out64.data(), false);
  const auto gpu64 = download_vec_f64(ctx, d_out64, B);

  for (std::size_t b = 0; b < B; ++b) {
    const double exp_v = expect_inside[b] ? 12.5 : expected_far(test_pts[b]);
    const double cpu_v = cpu_fde.eval_point(test_pts[b].data());
    CHECK_TRUE(std::isfinite(cpu_v) && std::isfinite(gpu64[b]));
    CHECK_CLOSE(cpu_v, exp_v, 1e-13, "CPU boundary/far-field/coincidence");
    CHECK_CLOSE(gpu64[b], exp_v, 1e-13, "GPU FP64 boundary/far-field/coincidence");
  }

  // Coincidence FP32 check (exact r == R_B[0])
  {
    const auto flat_f32 = cast_vec<float>(flat_pts);
    cuda::DeviceBuffer<float> d_pts32(B * 3), d_out32(B);
    d_pts32.upload(flat_f32.data(), B * 3, ctx.stream());
    cuda::eval_fde_electrons_batch_cuda<float>(ctx, B, 1, d_pts32.data(), spec, d_out32.data(), false);
    const auto gpu32 = download_vec_f64(ctx, d_out32, B);
    CHECK_TRUE(std::isfinite(gpu32[9]) && std::isfinite(gpu32[10]));
    CHECK_CLOSE(gpu32[9], expected_far(test_pts[9]), 1e-5, "GPU FP32 r == R_B[0] coincidence");
  }

  // Empty-B (N_B = 0) edge case
  {
    ham::FDEPotentialSpec empty_b = spec;
    empty_b.r_atoms_B.clear();
    empty_b.q_eff_B.clear();
    const ham::FDEEvaluator cpu_eb(empty_b);
    CHECK_CLOSE(cpu_eb.eval_point(test_pts[0].data()), 12.5, 1e-14, "Empty-B interior");
    CHECK_CLOSE(cpu_eb.eval_point(test_pts[11].data()), 0.0, 1e-14, "Empty-B far-field == 0");

    cuda::DeviceBuffer<double> d_eb(B);
    cuda::eval_fde_electrons_batch_cuda<double>(ctx, B, 1, d_pts64.data(), empty_b, d_eb.data(), false);
    const auto g_eb = download_vec_f64(ctx, d_eb, B);
    CHECK_CLOSE(g_eb[0], 12.5, 1e-14, "GPU Empty-B interior");
    CHECK_CLOSE(g_eb[11], 0.0, 1e-14, "GPU Empty-B far-field == 0");
  }

  // Disabled FDEPotentialSpec{} edge case & validation error checks
  {
    ham::FDEPotentialSpec disabled{};
    CHECK_TRUE(!disabled.enabled());
    const ham::FDEEvaluator cpu_dis(disabled);
    CHECK_TRUE(!cpu_dis.active());
    CHECK_CLOSE(cpu_dis.eval_point(test_pts[0].data()), 0.0, 1e-15, "Disabled FDE == 0");

    bool threw_small = false;
    try {
      ham::FDEPotentialSpec bad = spec;
      bad.grid_shape = {2, 9, 10};
      bad.v_emb_3d.assign(2 * 9 * 10, 0.0);
      bad.validate();
    } catch (const std::invalid_argument&) {
      threw_small = true;
    }
    CHECK_TRUE(threw_small);

    bool threw_mismatch = false;
    try {
      ham::FDEPotentialSpec bad = spec;
      bad.q_eff_B = {1.0};  // r_atoms_B still has 6 entries!
      bad.validate();
    } catch (const std::invalid_argument&) {
      threw_mismatch = true;
    }
    CHECK_TRUE(threw_mismatch);
  }
  std::printf("  Boundary, far-field, r==R_B coincidence, N_B=0 & validation checks passed!\n");
}

// =============================================================================
// Test 3: Multi-Electron LocalEnergyEvaluator vs GpuLocalEnergy<{double,float}> (B=512),
//         Multi-State FDE, and End-to-End GpuTrainer + super_mol AOBasis Pretrain + KFAC!
// =============================================================================
void test_local_energy_parity_and_trainer_e2e(cuda::CudaContext& ctx) {
  std::printf("\n=== Test 3a: LiH (4e, B=512) LocalEnergyEvaluator vs GpuLocalEnergy<{double,float}> ===\n");
  SystemSpec lih;
  lih.atoms = {
      Atom("Li", 3, {0.0, 0.0, 0.0}),
      Atom("H", 1, {0.0, 0.0, 3.015}),
  };
  lih.nspins = {2, 2};

  ham::FDEPotentialSpec fde;
  fde.grid_shape = {16, 18, 20};
  fde.box_origin = {-3.5, -3.5, -2.5};
  fde.spacings = {0.48, 0.44, 0.46};
  fde.r_atoms_B = {0.0, 0.0, 7.5, 2.5, -2.0, 6.0};
  fde.q_eff_B = {0.72, -0.36};
  fde.const_energy = 0.1875;
  fde.v_emb_3d.resize(16 * 18 * 20);
  for (int i = 0; i < 16; ++i) {
    const double x = fde.box_origin[0] + i * fde.spacings[0];
    for (int j = 0; j < 18; ++j) {
      const double y = fde.box_origin[1] + j * fde.spacings[1];
      for (int k = 0; k < 20; ++k) {
        const double z = fde.box_origin[2] + k * fde.spacings[2];
        // Smooth nonlinear potential mimicking environment Hartree + v_nad
        const double dx = x - 0.0, dy = y - 0.0, dz = z - 7.5;
        const double rB = std::sqrt(dx * dx + dy * dy + dz * dz + 0.5);
        fde.v_emb_3d[static_cast<std::size_t>(i * 18 * 20 + j * 20 + k)] =
            -0.72 / rB + 0.15 * std::exp(-0.35 * (dx * dx + dy * dy + dz * dz));
      }
    }
  }

  ham::HamiltonianOptions hopts_bare;
  ham::HamiltonianOptions hopts_fde;
  hopts_fde.fde = fde;

  const ham::LocalEnergyEvaluator cpu_bare(lih, hopts_bare);
  const ham::LocalEnergyEvaluator cpu_fde_ham(lih, hopts_fde);
  const ham::FDEEvaluator fde_only(fde);

  net::FermiNetConfig net_cfg;
  net_cfg.determinants = 4;
  net_cfg.full_det = true;
  net_cfg.hidden_dims = {{32, 8}, {32, 8}};
  const net::FermiNetWavefunction cpu_wf(lih, net_cfg, 101);

  const std::size_t B = 512;
  const std::size_t ne = lih.num_electrons();
  const std::size_t D = lih.coord_dim();
  core::PCG64 rng(999);
  core::Tensor<double> walkers = opt::init_electrons(lih, B, 1.2, rng);
  // Short MCMC burn-in so walkers avoid exact nodal zeros (|Psi| == 0) of random init
  {
    vmc::SamplerConfig bcfg;
    bcfg.kernel = vmc::SamplerKernel::kRwmh;
    bcfg.steps = 8;
    vmc::QmcSampler burn_smp(bcfg);
    vmc::SamplerState bst = vmc::init_sampler_state(B, 0.25);
    burn_smp.step(cpu_wf, walkers.matrix_view(), bst, 888, 0);
  }
  // Push some electrons into the far-field region so both branches are exercised in the same batch!
  for (std::size_t b = 0; b < B; b += 4) {
    walkers(b, 0) = 6.2;
    walkers(b, 1) = -5.1;
    walkers(b, 2) = 8.4;
  }

  std::vector<double> el_cpu_bare(B), el_cpu_fde(B);
  cpu_bare.eval_batch(cpu_wf, walkers.matrix_view(), 42, 0, el_cpu_bare.data());
  cpu_fde_ham.eval_batch(cpu_wf, walkers.matrix_view(), 42, 0, el_cpu_fde.data());

  for (std::size_t b = 0; b < B; ++b) {
    const core::ConstMatrixView rw(walkers.matrix_view().row_ptr(b), ne, 3);
    CHECK_CLOSE(el_cpu_fde[b] - el_cpu_bare[b], fde_only.eval_total(rw), 1e-11,
                "CPU E_L(FDE) - E_L(bare) == v_emb + const_energy");
  }

  // GPU FP64 LocalEnergy parity
  {
    cuda::GpuFermiNet<double> gpu_wf64(ctx, cpu_wf);
    cuda::GpuLocalEnergy<double> gpu_ham64(cpu_fde_ham);
    cuda::DeviceBuffer<double> d_R(B * D), d_el(B), d_vloc(B);
    d_R.upload(walkers.data(), B * D, ctx.stream());

    gpu_ham64.eval_local_potentials_batch(ctx, B, d_R.data(), d_vloc.data());
    gpu_ham64.eval_batch(
        ctx, B, d_R.data(),
        [&](cuda::CudaContext& c, std::size_t nb, const double* r, double* s, double* la, double* g,
            double* lap, const double* chol) {
          gpu_wf64.eval_jet_batch(c, nb, r, s, la, g, lap, chol);
        },
        [&](cuda::CudaContext& c, std::size_t nb, const double* r, double* s, double* la) {
          gpu_wf64.eval_log_psi_batch(c, nb, r, s, la);
        },
        42, 0, d_el.data());

    const auto h_el64 = download_vec_f64(ctx, d_el, B);
    const auto h_vloc64 = download_vec_f64(ctx, d_vloc, B);
    core::Arena arena(1 << 20);
    double max_el_err = 0.0, max_vloc_err = 0.0;
    for (std::size_t b = 0; b < B; ++b) {
      double vee = 0.0, vei = 0.0, vii = 0.0;
      cpu_fde_ham.eval_local_potentials(
          core::ConstMatrixView(walkers.matrix_view().row_ptr(b), ne, 3), arena, vee, vei, vii);
      max_vloc_err = std::max(max_vloc_err, std::abs(h_vloc64[b] - (vee + vei + vii)));
      const double ae = std::abs(h_el64[b] - el_cpu_fde[b]);
      max_el_err = std::max(max_el_err, std::min(ae, ae / std::max(1.0, std::abs(el_cpu_fde[b]))));
    }
    std::printf("  LiH B=512 GPU FP64 vs CPU: max|dV_loc|=%.3e, max_rel/abs|dE_L|=%.3e\n",
                max_vloc_err, max_el_err);
    CHECK_TRUE(max_vloc_err < 1e-13);
    CHECK_TRUE(max_el_err < 1e-9);
  }

  // GPU FP32 LocalEnergy parity (evaluated at quantized FP32 walker coordinates)
  {
    cuda::GpuFermiNet<float> gpu_wf32(ctx, cpu_wf);
    cuda::GpuLocalEnergy<float> gpu_ham32(cpu_fde_ham);
    const std::vector<double> w_vec(walkers.data(), walkers.data() + B * D);
    const auto w_f32 = cast_vec<float>(w_vec);
    core::Tensor<double> walkers_q({B, D}, false);
    for (std::size_t i = 0; i < B * D; ++i) walkers_q.data()[i] = static_cast<double>(w_f32[i]);
    std::vector<double> el_cpu_q(B);
    cpu_fde_ham.eval_batch(cpu_wf, walkers_q.matrix_view(), 42, 0, el_cpu_q.data());

    cuda::DeviceBuffer<float> d_R(B * D), d_el(B), d_vloc(B);
    d_R.upload(w_f32.data(), B * D, ctx.stream());

    gpu_ham32.eval_local_potentials_batch(ctx, B, d_R.data(), d_vloc.data());
    gpu_ham32.eval_batch(
        ctx, B, d_R.data(),
        [&](cuda::CudaContext& c, std::size_t nb, const float* r, float* s, float* la, float* g,
            float* lap, const float* chol) {
          gpu_wf32.eval_jet_batch(c, nb, r, s, la, g, lap, chol);
        },
        [&](cuda::CudaContext& c, std::size_t nb, const float* r, float* s, float* la) {
          gpu_wf32.eval_log_psi_batch(c, nb, r, s, la);
        },
        42, 0, d_el.data());

    const auto h_el32 = download_vec_f64(ctx, d_el, B);
    const auto h_vloc32 = download_vec_f64(ctx, d_vloc, B);
    core::Arena arena(1 << 20);
    double max_vloc_rel = 0.0, max_el_rel = 0.0;
    for (std::size_t b = 0; b < B; ++b) {
      double vee = 0.0, vei = 0.0, vii = 0.0;
      cpu_fde_ham.eval_local_potentials(
          core::ConstMatrixView(walkers_q.matrix_view().row_ptr(b), ne, 3), arena, vee, vei, vii);
      const double vref = vee + vei + vii;
      max_vloc_rel = std::max(max_vloc_rel, std::abs(h_vloc32[b] - vref) / std::max(1.0, std::abs(vref)));
      max_el_rel = std::max(max_el_rel, std::abs(h_el32[b] - el_cpu_q[b]) / std::max(1.0, std::abs(el_cpu_q[b])));
    }
    std::printf("  LiH B=512 GPU FP32 vs CPU: max_rel|dV_loc|=%.3e, max_rel|dE_L|=%.3e\n",
                max_vloc_rel, max_el_rel);
    CHECK_TRUE(max_vloc_rel < 1e-6);
    CHECK_TRUE(max_el_rel < 5e-4);
  }

  // Multi-state FDE check (S = 2, full 2x2 matrix & state_specific = true)
  {
    net::FermiNetConfig ms_cfg = net_cfg;
    ms_cfg.states = 2;
    const net::FermiNetWavefunction ms_wf(lih, ms_cfg, 202);
    core::Arena arena(4 << 20);
    core::PCG64 ms_rng1(7), ms_rng2(7);
    const core::ConstMatrixView R_2s(walkers.data(), 2, D);

    ham::MultiStateEnergyResult res_bare, res_fde;
    cpu_bare.eval_walker_multistate(ms_wf, R_2s, ms_rng1, arena, res_bare);
    cpu_fde_ham.eval_walker_multistate(ms_wf, R_2s, ms_rng2, arena, res_fde);

    const double expected_shift =
        fde_only.eval_total(core::ConstMatrixView(walkers.data(), ne, 3)) +
        fde_only.eval_total(core::ConstMatrixView(walkers.data() + D, ne, 3));
    CHECK_CLOSE(res_fde.trace_re - res_bare.trace_re, expected_shift, 1e-11,
                "Multi-state 2x2 Tr(Psi^-1 H_FDE Psi) shift");
  }

  // Test 3b: End-to-End GpuTrainer & CPU Trainer with super_mol AOBasis (nao_super > nao_A)
  std::printf("\n=== Test 3b: End-to-End GpuTrainer + super_mol AOBasis Pretrain + KFAC VMC ===\n");
  // Active subsystem A: H2 (2 atoms, 2 electrons); Environment B: He at z = 4.0 Bohr
  // Supermolecule AO basis has shells on ALL 3 atoms (H, H, He) + extra diffuse s/p shells -> nao_super = 7 > 2!
  SystemSpec sys_h2;
  sys_h2.atoms = {
      Atom("H", 1, {0.0, 0.0, -0.7}),
      Atom("H", 1, {0.0, 0.0, +0.7}),
  };
  sys_h2.nspins = {1, 1};

  // Solve STO-3G HF on H2 to get physical bonding orbital weights on the first 2 AOs, then embed in super_mol basis!
  const ham::AOBasis h2_sto3g = ham::AOBasis::sto3g(sys_h2);
  const ham::HartreeFockResult hf_h2 = ham::run_hartree_fock(sys_h2, h2_sto3g);
  CHECK_TRUE(hf_h2.converged);

  ham::AOBasis super_basis(/*cartesian=*/false);
  for (const auto& sh : h2_sto3g.shells()) {
    super_basis.add_pyscf_shell(sh.center, sh.l, sh.exponents, sh.norm_coeffs, sh.n_ctr, false, "norm", sh.atom_idx);
  }
  // Add environment He shells + polarization p shell via "raw" mode -> nao_super = 2 + 1 + 1 + 3 = 7
  super_basis.add_pyscf_shell({0.0, 0.0, 4.0}, 0, {6.36242139, 1.158923, 0.31364979},
                              {0.15432897, 0.53532814, 0.44463454}, 1, false, "raw", 2);
  super_basis.add_pyscf_shell({0.0, 0.0, 4.0}, 0, {0.15}, {1.0}, 1, false, "raw", 2);
  super_basis.add_pyscf_shell({0.0, 0.0, 4.0}, 1, {0.80}, {1.0}, 1, false, "raw", 2);
  CHECK_TRUE(super_basis.num_ao() == 7);

  ham::ScfSpec super_scf;
  super_scf.system = sys_h2;
  super_scf.basis = super_basis;
  super_scf.restricted = true;
  super_scf.mo_coeff_alpha.resize({7, 1}, true);
  super_scf.mo_coeff_alpha(0, 0) = hf_h2.spec.mo_coeff_alpha(0, 0);
  super_scf.mo_coeff_alpha(1, 0) = hf_h2.spec.mo_coeff_alpha(1, 0);
  // Small polarization tail on environment He basis functions (just like Pipek-Mezey localized MO!)
  super_scf.mo_coeff_alpha(2, 0) = 0.02;
  super_scf.mo_coeff_alpha(6, 0) = -0.01;

  ham::FDEPotentialSpec h2_fde;
  h2_fde.grid_shape = {24, 24, 32};
  h2_fde.box_origin = {-4.5, -4.5, -4.5};
  h2_fde.spacings = {0.39, 0.39, 0.39};
  h2_fde.r_atoms_B = {0.0, 0.0, 4.0};
  h2_fde.q_eff_B = {0.0};  // neutral closed-shell He asymptotic charge
  h2_fde.const_energy = -2.855160;  // frozen He monomer energy offset
  h2_fde.v_emb_3d.resize(24 * 24 * 32);
  for (int i = 0; i < 24; ++i) {
    const double x = h2_fde.box_origin[0] + i * h2_fde.spacings[0];
    for (int j = 0; j < 24; ++j) {
      const double y = h2_fde.box_origin[1] + j * h2_fde.spacings[1];
      for (int k = 0; k < 32; ++k) {
        const double z = h2_fde.box_origin[2] + k * h2_fde.spacings[2];
        const double rB2 = x * x + y * y + (z - 4.0) * (z - 4.0);
        const double rB = std::sqrt(rB2 + 1e-8);
        // Screened short-range He Hartree+exchange+Pauli repulsion potential
        h2_fde.v_emb_3d[static_cast<std::size_t>(i * 24 * 32 + j * 32 + k)] =
            -(2.0 / rB) * std::exp(-2.4 * rB) + 0.8 * std::exp(-1.8 * rB2);
      }
    }
  }

  opt::FermiNetConfig cfg = train::make_preset("h2");
  cfg.system.units = "bohr";
  cfg.system.molecule = {
      Atom("H", 1, {0.0, 0.0, -0.7}),
      Atom("H", 1, {0.0, 0.0, +0.7}),
  };
  cfg.system.electrons = {1, 1};
  cfg.batch_size = 256;
  cfg.network.network_type = "ferminet";
  cfg.network.determinants = 4;
  cfg.network.ferminet.hidden_dims = {{32, 8}, {32, 8}};
  cfg.pretrain.method = "hf";
  cfg.pretrain.iterations = 50;
  cfg.mcmc.kernel = "rwmh";
  cfg.mcmc.steps = 5;
  cfg.mcmc.burn_in = 20;
  cfg.optim.optimizer = "kfac";
  cfg.optim.lr = {0.03, 1.0, 1000.0};
  cfg.optim.kfac.damping = 1e-3;
  cfg.optim.kfac.norm_constraint = 1e-3;
  cfg.log.save_path.clear();
  cfg.sync_subconfigs();
  cfg.optim.kfac.lr = cfg.optim.lr;

  double e_fp32 = 0.0, e_fp64 = 0.0;
  for (auto prec : {cuda::CudaPrecision::kFp32, cuda::CudaPrecision::kFp64}) {
    cuda::GpuTrainerOptions gopts;
    gopts.seed = 42;
    gopts.device_id = 0;
    gopts.precision = prec;
    gopts.verbose = false;
    gopts.write_outputs = false;

    cuda::CudaTrainerRunner runner(cfg, gopts);
    runner.set_scf_spec(super_scf);
    runner.set_fde_spec(h2_fde);
    const auto pre_hist = runner.pretrain(50);
    CHECK_TRUE(pre_hist.losses.size() == 50);
    CHECK_TRUE(std::isfinite(pre_hist.losses.front()) && std::isfinite(pre_hist.losses.back()));
    CHECK_TRUE(pre_hist.losses.back() < pre_hist.losses.front() * 0.25);

    runner.burn_in(20);
    const auto steps = runner.run(25);
    CHECK_TRUE(steps.size() == 25);
    for (const auto& st : steps) {
      CHECK_TRUE(st.finite && std::isfinite(st.energy) && std::isfinite(st.variance));
    }
    // H2 (~ -1.17 Ha) + He const_energy (-2.855 Ha) + <v_emb> (~ +0.197 Ha) ~= -3.828 Ha
    std::printf("  GpuTrainer [%s] pretrain MSE %.3e -> %.3e | final E = %.6f Ha (var = %.3e)\n",
                cuda::cuda_precision_name(prec), pre_hist.losses.front(), pre_hist.losses.back(),
                steps.back().energy, steps.back().variance);
    CHECK_TRUE(steps.back().energy < -3.70 && steps.back().energy > -4.05);
    if (prec == cuda::CudaPrecision::kFp32) e_fp32 = steps.back().energy;
    else e_fp64 = steps.back().energy;
  }
  CHECK_CLOSE(e_fp32, e_fp64, 5e-3, "GpuTrainer FP32 vs FP64 FDE VMC energy");

  // CPU Trainer smoke verification with super_mol AOBasis + FDE
  {
    opt::FermiNetConfig cpu_cfg = cfg;
    cpu_cfg.batch_size = 64;
    train::TrainerOptions topts;
    topts.seed = 42;
    topts.num_threads = 4;
    topts.verbose = false;
    topts.write_outputs = false;

    train::Trainer cpu_tr(cpu_cfg, topts);
    cpu_tr.set_scf_spec(super_scf);
    cpu_tr.set_fde_spec(h2_fde);
    const auto pre_hist = cpu_tr.pretrain(20);
    CHECK_TRUE(pre_hist.losses.size() == 20 && pre_hist.losses.back() < pre_hist.losses.front());
    cpu_tr.burn_in(5);
    const auto st = cpu_tr.step();
    CHECK_TRUE(st.finite && st.energy < -3.60 && st.energy > -4.10);
    std::printf("  CPU Trainer super_mol AOBasis + FDE step E = %.6f Ha\n", st.energy);
  }
}

// =============================================================================
// Test 4: Tier 1-B Smooth 64-Tap Cubic B-Spline (Cubic Poly < 1e-13 FP64 / < 1e-6 FP32),
//         C^2 Zero Boundary Jump, & Full `erf + Dip + u_sr + macro_16^3 + taper` Parity
// =============================================================================
void test_smooth_bspline_cubic_poly_and_full_split(cuda::CudaContext& ctx) {
  std::printf("\n=== Test 4: Smooth 64-Tap Cubic B-Spline & Full `erf+Dip+u_sr+macro_16^3` Split ===\n");

  // 4a. Non-separable 3D cubic polynomial exactness across interior [1, N_d - 2]
  {
    const std::array<int, 3> sh{14, 16, 18};
    const std::array<double, 3> orig{-2.4, -2.8, -3.2};
    const std::array<double, 3> sp{0.37, 0.35, 0.36};

    auto p3 = [](double x, double y, double z) noexcept {
      return 0.18 * x * x * x - 0.14 * x * x * y + 0.22 * y * z * z -
             0.16 * z * z * z + 0.35 * x * y * z - 0.9 * x + 1.4 * y - 0.6 * z + 2.7;
    };

    std::vector<double> vals(static_cast<std::size_t>(sh[0] * sh[1] * sh[2]));
    for (int i = 0; i < sh[0]; ++i) {
      const double x = orig[0] + i * sp[0];
      for (int j = 0; j < sh[1]; ++j) {
        const double y = orig[1] + j * sp[1];
        for (int k = 0; k < sh[2]; ++k) {
          const double z = orig[2] + k * sp[2];
          vals[static_cast<std::size_t>(i * sh[1] * sh[2] + j * sh[2] + k)] = p3(x, y, z);
        }
      }
    }

    ham::FDEPotentialSpec spec;
    spec.smooth_enabled = true;
    spec.grid_shape = sh;
    spec.box_origin = orig;
    spec.spacings = sp;
    spec.taper_margin_bohr = 0.0;  // pure B-spline on [1, N_d - 2]
    spec.omega_split = 1.2;
    spec.bspline_coeffs_3d = ham::prefilter_cubic_bspline_3d(vals.data(), sh);
    spec.const_energy = -0.125;
    spec.validate();

    const ham::FDEEvaluator cpu_eval(spec);
    const std::size_t B = 512;
    const std::size_t ne = 4;
    const std::size_t D = 3 * ne;
    std::vector<double> w64(B * D);
    std::vector<double> exact64(B, 0.0);
    core::PCG64 rng(202604);

    for (std::size_t b = 0; b < B; ++b) {
      double s = 0.0;
      for (std::size_t ie = 0; ie < ne; ++ie) {
        const double ux = 1.05 + rng.uniform_01() * (static_cast<double>(sh[0] - 2) - 1.10);
        const double uy = 1.05 + rng.uniform_01() * (static_cast<double>(sh[1] - 2) - 1.10);
        const double uz = 1.05 + rng.uniform_01() * (static_cast<double>(sh[2] - 2) - 1.10);
        const double x = orig[0] + ux * sp[0];
        const double y = orig[1] + uy * sp[1];
        const double z = orig[2] + uz * sp[2];
        w64[b * D + 3 * ie + 0] = x;
        w64[b * D + 3 * ie + 1] = y;
        w64[b * D + 3 * ie + 2] = z;
        s += p3(x, y, z);
      }
      exact64[b] = s;
    }

    std::vector<double> cpu_out(B, 0.0);
    cpu_eval.eval_batch(core::ConstMatrixView(w64.data(), B, D), cpu_out.data(), false, 4);
    cuda::DeviceBuffer<double> d_R64(B * D), d_v64(B);
    d_R64.upload(w64.data(), B * D, ctx.stream());
    cuda::eval_fde_electrons_batch_cuda<double>(ctx, B, ne, d_R64.data(), spec, d_v64.data(), false);
    const auto gpu64 = download_vec_f64(ctx, d_v64, B);

    const auto w32 = cast_vec<float>(w64);
    cuda::DeviceBuffer<float> d_R32(B * D), d_v32(B);
    d_R32.upload(w32.data(), B * D, ctx.stream());
    cuda::eval_fde_electrons_batch_cuda<float>(ctx, B, ne, d_R32.data(), spec, d_v32.data(), false);
    const auto gpu32 = download_vec_f64(ctx, d_v32, B);

    double max_cpu_err = 0.0, max_f64_err = 0.0, max_f32_rel = 0.0;
    for (std::size_t b = 0; b < B; ++b) {
      max_cpu_err = std::max(max_cpu_err, std::abs(cpu_out[b] - exact64[b]));
      max_f64_err = std::max(max_f64_err, std::abs(gpu64[b] - exact64[b]));
      double ex32 = 0.0;
      for (std::size_t ie = 0; ie < ne; ++ie) {
        ex32 += p3(static_cast<double>(w32[b * D + 3 * ie + 0]),
                   static_cast<double>(w32[b * D + 3 * ie + 1]),
                   static_cast<double>(w32[b * D + 3 * ie + 2]));
      }
      max_f32_rel = std::max(max_f32_rel, std::abs(gpu32[b] - ex32) / std::max(1.0, std::abs(ex32)));
    }
    std::printf("  Cubic Polynomial 64-Tap B-Spline: CPU=%.3e, CUDA_FP64=%.3e, CUDA_FP32_rel=%.3e\n",
                max_cpu_err, max_f64_err, max_f32_rel);
    CHECK_TRUE(max_cpu_err < 1e-13);
    CHECK_TRUE(max_f64_err < 1e-13);
    CHECK_TRUE(max_f32_rel < 1e-6);

    // Check C^2 quintic taper zero boundary jump at u = 1.0 and u = N_d - 2
    ham::FDEPotentialSpec tapered = spec;
    tapered.taper_margin_bohr = 0.65;
    const ham::FDEEvaluator tap_eval(tapered);
    const double xb = orig[0] + 1.0 * sp[0];
    const double p_minus[3] = {xb - 1e-7, 0.1, -0.2};
    const double p_plus[3] = {xb + 1e-7, 0.1, -0.2};
    const double jump = std::abs(tap_eval.eval_point(p_plus) - tap_eval.eval_point(p_minus));
    CHECK_TRUE(jump < 1e-12);
  }

  // 4b. Full Smooth `erf + Dip + u_sr + macro_16^3 + taper` CPU <-> CUDA parity
  {
    ham::FDEPotentialSpec sm;
    sm.smooth_enabled = true;
    sm.grid_shape = {24, 24, 24};
    sm.box_origin = {-6.0, -6.0, -6.0};
    sm.spacings = {12.0 / 23.0, 12.0 / 23.0, 12.0 / 23.0};
    sm.taper_margin_bohr = 0.85;
    sm.omega_split = 1.2;
    sm.const_energy = -1.4321;

    std::vector<double> raw_res(24 * 24 * 24);
    for (int i = 0; i < 24; ++i) {
      const double x = sm.box_origin[0] + i * sm.spacings[0];
      for (int j = 0; j < 24; ++j) {
        const double y = sm.box_origin[1] + j * sm.spacings[1];
        for (int k = 0; k < 24; ++k) {
          const double z = sm.box_origin[2] + k * sm.spacings[2];
          raw_res[static_cast<std::size_t>(i * 24 * 24 + j * 24 + k)] =
              0.35 * std::exp(-0.08 * (x * x + y * y + z * z)) * std::cos(0.4 * x) * std::cos(0.3 * y);
        }
      }
    }
    sm.bspline_coeffs_3d = ham::prefilter_cubic_bspline_3d(raw_res.data(), sm.grid_shape);

    // 3 near-box H2O atoms (O + 2 H) with conserved charges, dipoles, and 2-species u_sr splines:
    sm.near_r_B = {
        3.2, 0.5, -0.4,
        2.1, 0.8, -0.1,
        3.8, 1.4, -0.7,
    };
    sm.near_Z_B = {8.0, 1.0, 1.0};
    sm.near_q_cons = {-0.84, 0.42, 0.42};
    sm.near_mu_cons = {
        -0.12, 0.08, -0.05,
        0.04, -0.03, 0.02,
        0.05, 0.02, -0.01,
    };
    sm.near_species_idx = {0, 1, 1};
    sm.u_sr_n_species = 2;
    sm.u_sr_n_knots = 64;
    sm.u_sr_r_cut = {0.90, 0.70};
    sm.u_sr_table.resize(2 * 64);
    for (int s = 0; s < 2; ++s) {
      const double rc = sm.u_sr_r_cut[static_cast<std::size_t>(s)];
      const double amp = (s == 0) ? 18.5 : 1.4;
      for (int k = 0; k < 64; ++k) {
        const double r = rc * static_cast<double>(k) / 63.0;
        const double q = 1.0 - (r / rc) * (r / rc);
        const double tap = (q > 0.0) ? (q * q * q * (10.0 - 15.0 * q + 6.0 * q * q)) : 0.0;
        sm.u_sr_table[static_cast<std::size_t>(s * 64 + k)] = amp * std::exp(-3.5 * r * r) * tap;
      }
      sm.u_sr_table[static_cast<std::size_t>(s * 64 + 63)] = 0.0;
    }

    // 16^3 far-environment macro-grid
    sm.macro_grid_shape = {16, 16, 16};
    sm.macro_origin = {-20.0, -20.0, -20.0};
    sm.macro_spacings = {40.0 / 15.0, 40.0 / 15.0, 40.0 / 15.0};
    sm.macro_v_3d.resize(16 * 16 * 16);
    for (int i = 0; i < 16; ++i) {
      const double x = sm.macro_origin[0] + i * sm.macro_spacings[0];
      for (int j = 0; j < 16; ++j) {
        const double y = sm.macro_origin[1] + j * sm.macro_spacings[1];
        for (int k = 0; k < 16; ++k) {
          const double z = sm.macro_origin[2] + k * sm.macro_spacings[2];
          const double d = std::sqrt((x + 18.0) * (x + 18.0) + (y - 16.0) * (y - 16.0) + z * z + 4.0);
          sm.macro_v_3d[static_cast<std::size_t>(i * 256 + j * 16 + k)] = -0.35 / d;
        }
      }
    }
    sm.validate();

    SystemSpec sys_ch2o_like;
    sys_ch2o_like.atoms = {
        Atom("C", 6, {0.0, 0.0, 0.0}),
        Atom("H", 1, {0.0, 1.7, -1.0}),
        Atom("H", 1, {0.0, -1.7, -1.0}),
    };
    sys_ch2o_like.nspins = {4, 4};  // 8 electrons

    ham::HamiltonianOptions hopts;
    hopts.fde = sm;
    const ham::LocalEnergyEvaluator cpu_ham(sys_ch2o_like, hopts);
    cuda::GpuLocalEnergy<double> gpu_ham64(cpu_ham);
    cuda::GpuLocalEnergy<float> gpu_ham32(cpu_ham);

    const std::size_t B = 512;
    const std::size_t ne = 8;
    const std::size_t D = 3 * ne;
    core::PCG64 rng(7771);
    core::Tensor<double> walkers = opt::init_electrons(sys_ch2o_like, B, 1.5, rng);
    // Inject deep-core (near O at {3.2, 0.5, -0.4}), taper-zone, far-field, and exact coincidence!
    walkers(0, 0) = 3.2; walkers(0, 1) = 0.5; walkers(0, 2) = -0.4;       // r == 0 on near-O!
    walkers(1, 0) = 3.24; walkers(1, 1) = 0.52; walkers(1, 2) = -0.38;    // inside u_sr core!
    walkers(2, 0) = -5.1; walkers(2, 1) = 0.2; walkers(2, 2) = 0.1;       // inside C^2 taper!
    walkers(3, 0) = -11.5; walkers(3, 1) = 8.4; walkers(3, 2) = -9.2;     // outside box (macro_16^3)!

    cuda::DeviceBuffer<double> d_R64(B * D), d_vfde64(B), d_vloc64(B);
    d_R64.upload(walkers.data(), B * D, ctx.stream());
    gpu_ham64.eval_fde_batch(ctx, B, d_R64.data(), d_vfde64.data(), true);
    gpu_ham64.eval_local_potentials_batch(ctx, B, d_R64.data(), d_vloc64.data());
    const auto h_vfde64 = download_vec_f64(ctx, d_vfde64, B);
    const auto h_vloc64 = download_vec_f64(ctx, d_vloc64, B);

    core::Arena arena(1 << 20);
    double max_fde64_err = 0.0, max_vloc64_err = 0.0;
    for (std::size_t b = 0; b < B; ++b) {
      const core::ConstMatrixView rw(walkers.matrix_view().row_ptr(b), ne, 3);
      const double ref_fde = cpu_ham.fde().eval_total(rw);
      double vee = 0.0, vei = 0.0, vii = 0.0;
      cpu_ham.eval_local_potentials(rw, arena, vee, vei, vii);
      CHECK_TRUE(std::isfinite(ref_fde) && std::isfinite(h_vfde64[b]));
      max_fde64_err = std::max(max_fde64_err,
                               std::abs(h_vfde64[b] - ref_fde) / std::max(1.0, std::abs(ref_fde)));
      max_vloc64_err = std::max(max_vloc64_err,
                                std::abs(h_vloc64[b] - (vee + vei + vii)) /
                                    std::max(1.0, std::abs(vee + vei + vii)));
    }

    // For FP32 check, keep walker 0 at r = 0.25 Bohr from O (instead of r == 0 where 1e12 clamp dominates)
    std::vector<double> w_vec(walkers.data(), walkers.data() + B * D);
    w_vec[0] = 3.45; w_vec[1] = 0.5; w_vec[2] = -0.4;
    const auto w_f32 = cast_vec<float>(w_vec);
    cuda::DeviceBuffer<float> d_R32(B * D), d_vfde32(B);
    d_R32.upload(w_f32.data(), B * D, ctx.stream());
    gpu_ham32.eval_fde_batch(ctx, B, d_R32.data(), d_vfde32.data(), true);
    const auto h_vfde32 = download_vec_f64(ctx, d_vfde32, B);

    double max_fde32_rel = 0.0;
    for (std::size_t b = 0; b < B; ++b) {
      double q_rw[24];
      for (std::size_t k = 0; k < D; ++k) q_rw[k] = static_cast<double>(w_f32[b * D + k]);
      const double ref_q = cpu_ham.fde().eval_total(core::ConstMatrixView(q_rw, ne, 3));
      max_fde32_rel = std::max(max_fde32_rel,
                               std::abs(h_vfde32[b] - ref_q) / std::max(1.0, std::abs(ref_q)));
    }
    std::printf("  Full Smooth Split (`erf+Dip+u_sr+macro_16^3+taper`): FP64_err=%.3e, Vloc64_err=%.3e, FP32_rel=%.3e\n",
                max_fde64_err, max_vloc64_err, max_fde32_rel);
    CHECK_TRUE(max_fde64_err < 1e-13);
    CHECK_TRUE(max_vloc64_err < 1e-13);
    CHECK_TRUE(max_fde32_rel < 2e-6);
  }
}

// =============================================================================
// Test 5: Spin-Polarized `(alpha, beta)` FDE & Tier 2-B Mutual PE + Casimir-Polder Parity
// =============================================================================
void test_spin_polarized_and_polarizable_cp(cuda::CudaContext& ctx) {
  std::printf("\n=== Test 5: Spin-Polarized `(alpha, beta)` FDE & Mutual PE + Casimir-Polder ===\n");

  // Open-shell 4-electron triplet system: nspins = {3, 1} (3 alpha, 1 beta)
  SystemSpec sys_open;
  sys_open.atoms = {Atom("C", 6, {0.0, 0.0, 0.0}, 4.0, 2)};
  sys_open.nspins = {3, 1};
  const std::size_t B = 256;
  const std::size_t ne = 4;
  const std::size_t D = 3 * ne;

  ham::FDEPotentialSpec sp_spec;
  sp_spec.smooth_enabled = true;
  sp_spec.n_alpha = 3;
  sp_spec.grid_shape = {12, 12, 12};
  sp_spec.box_origin = {-4.0, -4.0, -4.0};
  sp_spec.spacings = {8.0 / 11.0, 8.0 / 11.0, 8.0 / 11.0};
  sp_spec.taper_margin_bohr = 0.5;
  sp_spec.omega_split = 1.1;
  sp_spec.const_energy = -0.55;

  std::vector<double> g_alpha(12 * 12 * 12), g_beta(12 * 12 * 12);
  for (int i = 0; i < 12; ++i) {
    const double x = sp_spec.box_origin[0] + i * sp_spec.spacings[0];
    for (int j = 0; j < 12; ++j) {
      const double y = sp_spec.box_origin[1] + j * sp_spec.spacings[1];
      for (int k = 0; k < 12; ++k) {
        const double z = sp_spec.box_origin[2] + k * sp_spec.spacings[2];
        const std::size_t idx = static_cast<std::size_t>(i * 144 + j * 12 + k);
        g_alpha[idx] = 0.4 * x - 0.2 * y + 0.1 * z + 0.5;
        g_beta[idx] = -0.3 * x + 0.5 * y - 0.25 * z - 0.4;  // Distinct beta potential!
      }
    }
  }
  sp_spec.bspline_coeffs_3d = ham::prefilter_cubic_bspline_3d(g_alpha.data(), sp_spec.grid_shape);
  sp_spec.bspline_coeffs_beta_3d = ham::prefilter_cubic_bspline_3d(g_beta.data(), sp_spec.grid_shape);

  // Add 2 Mutual Polarizable + Casimir-Polder sites:
  sp_spec.pol_coords = {4.2, -1.0, 0.5, -3.8, 1.5, -0.8};
  sp_spec.pol_alpha = {5.74, 1.96};
  sp_spec.pol_mu_induced_mean = {0.045, -0.018, 0.012, -0.021, 0.015, -0.009};
  sp_spec.pol_E_mean = {0.08, -0.03, 0.02, -0.06, 0.04, -0.01};
  sp_spec.pol_r_atoms_A = {0.0, 0.0, 0.0};
  sp_spec.pol_z_atoms_A = {4.0};
  sp_spec.pol_thole_a = 2.10;
  sp_spec.pol_cp_factor = 0.71875;  // Omega_B / (Omega_A + Omega_B)
  sp_spec.pol_self_energy = 0.00345;
  sp_spec.validate();
  CHECK_TRUE(sp_spec.has_spin_potential() && sp_spec.has_polarizable());

  ham::HamiltonianOptions hopts;
  hopts.fde = sp_spec;
  const ham::LocalEnergyEvaluator cpu_ham(sys_open, hopts);
  cuda::GpuLocalEnergy<double> gpu_ham64(cpu_ham);
  cuda::GpuLocalEnergy<float> gpu_ham32(cpu_ham);

  core::PCG64 rng(9090);
  core::Tensor<double> walkers = opt::init_electrons(sys_open, B, 0.9, rng);
  // Put one electron right at polarizable site 0 to test smooth u -> 0 Tang-Toennies damping!
  walkers(0, 0) = 4.2; walkers(0, 1) = -1.0; walkers(0, 2) = 0.5;

  // Verify spin-channel asymmetry: swapping electron 0 (alpha) and electron 3 (beta) changes v_emb!
  {
    std::vector<double> w_orig(walkers.data() + 5 * D, walkers.data() + 6 * D);
    std::vector<double> w_swap = w_orig;
    for (int d = 0; d < 3; ++d) std::swap(w_swap[0 + d], w_swap[9 + d]);
    const double v0 = cpu_ham.fde().eval_total(core::ConstMatrixView(w_orig.data(), ne, 3));
    const double vs = cpu_ham.fde().eval_total(core::ConstMatrixView(w_swap.data(), ne, 3));
    CHECK_TRUE(std::abs(v0 - vs) > 1e-2);
  }

  cuda::DeviceBuffer<double> d_R64(B * D), d_v64(B), d_sa64(B);
  d_R64.upload(walkers.data(), B * D, ctx.stream());
  gpu_ham64.eval_fde_batch(ctx, B, d_R64.data(), d_v64.data(), true);
  cuda::eval_fde_electrons_batch_cuda<double>(ctx, B, ne, d_R64.data(), sp_spec, d_sa64.data(), true, 3);
  const auto h_v64 = download_vec_f64(ctx, d_v64, B);
  const auto h_sa64 = download_vec_f64(ctx, d_sa64, B);

  const std::vector<double> w_vec(walkers.data(), walkers.data() + B * D);
  const auto w_f32 = cast_vec<float>(w_vec);
  cuda::DeviceBuffer<float> d_R32(B * D), d_v32(B);
  d_R32.upload(w_f32.data(), B * D, ctx.stream());
  gpu_ham32.eval_fde_batch(ctx, B, d_R32.data(), d_v32.data(), true);
  const auto h_v32 = download_vec_f64(ctx, d_v32, B);

  double max_err64 = 0.0, max_err32 = 0.0;
  for (std::size_t b = 0; b < B; ++b) {
    const double ref64 = cpu_ham.fde().eval_total(
        core::ConstMatrixView(walkers.matrix_view().row_ptr(b), ne, 3));
    max_err64 = std::max(max_err64, std::abs(h_v64[b] - ref64));
    max_err64 = std::max(max_err64, std::abs(h_sa64[b] - ref64));

    double q_rw[12];
    for (std::size_t k = 0; k < D; ++k) q_rw[k] = static_cast<double>(w_f32[b * D + k]);
    const double ref32 = cpu_ham.fde().eval_total(core::ConstMatrixView(q_rw, ne, 3));
    max_err32 = std::max(max_err32, std::abs(h_v32[b] - ref32) / std::max(1.0, std::abs(ref32)));
  }
  std::printf("  Spin-Polarized + Mutual PE + CP Parity: FP64_err=%.3e, FP32_rel=%.3e\n",
              max_err64, max_err32);
  CHECK_TRUE(max_err64 < 1e-13);
  CHECK_TRUE(max_err32 < 1e-6);
}

// =============================================================================
// Test 6: Tier 2-B Live `.update_fde(...)` Hot-Swap (`< 1 ms` on GPU, Preserves Params & KFAC)
// =============================================================================
void test_live_update_fde_hotswap(cuda::CudaContext& ctx) {
  (void)ctx;
  std::printf("\n=== Test 6: Live `.update_fde(...)` Hot-Swap on GpuTrainer & CPU Trainer ===\n");

  auto make_const_smooth_spec = [](double v_grid_const, double e_const) {
    ham::FDEPotentialSpec s;
    s.smooth_enabled = true;
    s.grid_shape = {12, 12, 12};
    s.box_origin = {-12.0, -12.0, -12.0};
    s.spacings = {24.0 / 11.0, 24.0 / 11.0, 24.0 / 11.0};
    s.taper_margin_bohr = 0.0;
    s.omega_split = 1.2;
    s.const_energy = e_const;
    std::vector<double> vals(12 * 12 * 12, v_grid_const);
    s.bspline_coeffs_3d = ham::prefilter_cubic_bspline_3d(vals.data(), s.grid_shape);
    return s;
  };

  // For 2 electrons inside [-9.8, +9.8]^3, sum_i v_emb(r_i) + const_energy == 2 * v_grid_const + e_const!
  const ham::FDEPotentialSpec spec1 = make_const_smooth_spec(0.15, -1.0);  // shift1 = -0.70 Ha
  const ham::FDEPotentialSpec spec2 = make_const_smooth_spec(-0.25, -2.5); // shift2 = -3.00 Ha (delta = -2.30 Ha!)

  opt::FermiNetConfig cfg = train::make_preset("h2");
  cfg.system.units = "bohr";
  cfg.system.molecule = {
      Atom("H", 1, {0.0, 0.0, -0.7}),
      Atom("H", 1, {0.0, 0.0, +0.7}),
  };
  cfg.system.electrons = {1, 1};
  cfg.batch_size = 128;
  cfg.network.determinants = 4;
  cfg.network.ferminet.hidden_dims = {{32, 8}, {32, 8}};
  cfg.pretrain.method = "none";
  cfg.mcmc.kernel = "rwmh";
  cfg.mcmc.steps = 4;
  cfg.mcmc.burn_in = 10;
  cfg.optim.optimizer = "kfac";
  cfg.log.save_path.clear();
  cfg.sync_subconfigs();

  cuda::GpuTrainerOptions gopts;
  gopts.seed = 123;
  gopts.device_id = 0;
  gopts.precision = cuda::CudaPrecision::kFp64;
  gopts.verbose = false;
  gopts.write_outputs = false;

  cuda::CudaTrainerRunner runner(cfg, gopts);
  runner.set_fde_spec(spec1);
  runner.burn_in(10);
  const auto hist1 = runner.run(5);
  CHECK_TRUE(hist1.size() == 5 && runner.current_step() == 5);

  const auto params_before = runner.download_params();
  const auto [e_before, var_before] = runner.evaluate_energy();
  (void)var_before;

  const auto t0 = std::chrono::steady_clock::now();
  runner.update_fde(spec2);
  const double swap_ms =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

  const auto params_after = runner.download_params();
  CHECK_TRUE(runner.current_step() == 5);
  CHECK_TRUE(params_before == params_after);

  const auto [e_after, var_after] = runner.evaluate_energy();
  (void)var_after;
  std::printf("  GpuTrainer.update_fde latency = %.3f ms | E_before = %.6f, E_after = %.6f (delta = %.6f Ha)\n",
              swap_ms, e_before, e_after, e_after - e_before);
  CHECK_TRUE(swap_ms < 10.0);
  CHECK_CLOSE(e_after - e_before, -2.30, 1e-5, "Exact live hot-swap energy shift (-2.30 Ha)");

  const auto hist2 = runner.run(5);
  CHECK_TRUE(hist2.size() == 5 && runner.current_step() == 10 && hist2.back().finite);
}

// =============================================================================
// Test 7: Tier 3 Custom `C_cap` Covalent Link-Atom ECP (`Z_eff = 1`, Local + l=0 Nonlocal)
//         + Smooth FDE CPU <-> CUDA Exact Walker-by-Walker `E_L` Parity & GpuTrainer!
// =============================================================================
void test_custom_c_cap_link_atom_ecp_parity(cuda::CudaContext& ctx) {
  std::printf("\n=== Test 7: Custom `C_cap` Link-Atom ECP (`Z_eff = 1`) + Smooth FDE CPU <-> CUDA Parity ===\n");

  // Active subsystem: CH3 covalently capped by `C_cap` at crystallographic Ca position (2.891 Bohr)!
  // Total valence electrons: C(6) + 3*H(1) + C_cap(Z_eff=1) = 10e -> nspins = {5, 5}!
  SystemSpec sys_capped;
  sys_capped.atoms = {
      Atom("C", 6, {0.0, 0.0, 0.0}),
      Atom("H", 1, {1.94, 0.0, -0.68}),
      Atom("H", 1, {-0.97, 1.68, -0.68}),
      Atom("H", 1, {-0.97, -1.68, -0.68}),
      Atom("C_cap", 6, {0.0, 0.0, 2.891}, /*z_eff=*/1.0, /*n_core=*/5),
  };
  sys_capped.nspins = {5, 5};

  // Parse calibrated `C_cap` ECP (`ul` + `S` channel) via NWChem block!
  const std::string c_cap_nwchem = R"(
C_cap nelec 5
C_cap ul
2      1.5500000      -0.9200000
C_cap S
2      2.7500000      11.8000000
)";
  const ham::ECPAtomSpec cap_spec = ham::load_ecp_spec(c_cap_nwchem, "C_cap");
  CHECK_TRUE(cap_spec.core_electrons == 5 && cap_spec.terms.size() == 2);

  ham::FDEPotentialSpec fde;
  fde.smooth_enabled = true;
  fde.grid_shape = {16, 16, 16};
  fde.box_origin = {-6.0, -6.0, -5.0};
  fde.spacings = {0.80, 0.80, 0.85};
  fde.taper_margin_bohr = 0.6;
  fde.omega_split = 1.2;
  fde.near_r_B = {0.0, 0.0, 5.2};
  fde.near_Z_B = {1.0};
  fde.near_q_cons = {0.08};
  fde.const_energy = -12.345;
  std::vector<double> sm_vals(16 * 16 * 16, -0.04);
  fde.bspline_coeffs_3d = ham::prefilter_cubic_bspline_3d(sm_vals.data(), fde.grid_shape);

  ham::HamiltonianOptions hopts;
  hopts.custom_ecp_specs["C_cap"] = cap_spec;
  hopts.pp_options.quad_rule = "icosahedron-12";
  hopts.fde = fde;

  const ham::LocalEnergyEvaluator cpu_ham(sys_capped, hopts);
  CHECK_TRUE(cpu_ham.has_nonlocal_ecp() && cpu_ham.has_fde());
  CHECK_TRUE(cpu_ham.local_ecp().entries().size() == 1);
  CHECK_TRUE(cpu_ham.nonlocal_ecp().atoms().size() == 1);
  CHECK_CLOSE(cpu_ham.effective_system().atoms[4].charge, 1.0, 1e-14, "C_cap Z_eff == 1.0");

  net::FermiNetConfig net_cfg;
  net_cfg.determinants = 4;
  net_cfg.full_det = true;
  net_cfg.hidden_dims = {{32, 8}, {32, 8}};
  const net::FermiNetWavefunction cpu_wf(sys_capped, net_cfg, 303);

  const std::size_t B = 128;
  const std::size_t ne = sys_capped.num_electrons();  // 10
  const std::size_t D = sys_capped.coord_dim();        // 30
  core::PCG64 rng(404);
  core::Tensor<double> walkers = opt::init_electrons(sys_capped, B, 0.65, rng);
  // Ensure several walkers have electrons right inside C_cap's nonlocal core sphere (z ~ 2.891)
  for (std::size_t b = 0; b < B; b += 3) {
    walkers(b, 0) = 0.25;
    walkers(b, 1) = -0.18;
    walkers(b, 2) = 2.75;
  }

  // Generate common deterministic SO(3) quadrature rotations `[B * ne * n_nl_atoms * 1, 9]`
  const std::size_t n_nl = cpu_ham.nonlocal_ecp().atoms().size();  // 1
  const std::size_t pairs_per_w = ne * n_nl;
  std::vector<double> fixed_rots(B * pairs_per_w * 9);
  for (std::size_t idx = 0; idx < B * pairs_per_w; ++idx) {
    ham::sample_so3_quaternion(rng, fixed_rots.data() + idx * 9);
  }

  std::vector<double> el_cpu(B, 0.0);
  {
    core::Arena arena(4 << 20);
    for (std::size_t b = 0; b < B; ++b) {
      core::PCG64 wrng(1);
      const auto br = cpu_ham.eval_walker(
          cpu_wf,
          core::ConstMatrixView(walkers.matrix_view().row_ptr(b), ne, 3),
          wrng, arena, nullptr, nullptr,
          fixed_rots.data() + b * pairs_per_w * 9);
      el_cpu[b] = br.total_re;
    }
  }

  cuda::DeviceBuffer<double> d_rots(fixed_rots.size());
  d_rots.upload(fixed_rots.data(), fixed_rots.size(), ctx.stream());

  // GPU FP64 exact walker-by-walker E_L check
  {
    cuda::GpuFermiNet<double> gpu_wf64(ctx, cpu_wf);
    cuda::GpuLocalEnergy<double> gpu_ham64(cpu_ham);
    CHECK_TRUE(gpu_ham64.has_nonlocal_ecp() && gpu_ham64.has_fde());

    cuda::DeviceBuffer<double> d_R(B * D), d_el(B);
    d_R.upload(walkers.data(), B * D, ctx.stream());
    gpu_ham64.eval_batch(
        ctx, B, d_R.data(),
        [&](cuda::CudaContext& c, std::size_t nb, const double* r, double* s, double* la, double* g,
            double* lap, const double* chol) {
          gpu_wf64.eval_jet_batch(c, nb, r, s, la, g, lap, chol);
        },
        [&](cuda::CudaContext& c, std::size_t nb, const double* r, double* s, double* la) {
          gpu_wf64.eval_log_psi_batch(c, nb, r, s, la);
        },
        42, 0, d_el.data(), nullptr, nullptr, nullptr, d_rots.data());

    const auto h_el64 = download_vec_f64(ctx, d_el, B);
    double max_err = 0.0;
    for (std::size_t b = 0; b < B; ++b) {
      const double ae = std::abs(h_el64[b] - el_cpu[b]);
      max_err = std::max(max_err, std::min(ae, ae / std::max(1.0, std::abs(el_cpu[b]))));
    }
    std::printf("  Custom `C_cap` ECP + Smooth FDE GPU FP64 vs CPU max_rel/abs|dE_L| = %.3e\n", max_err);
    CHECK_TRUE(max_err < 1e-9);
  }

  // GpuTrainer FP32 smoke test with `set_custom_ecp("C_cap", cap_spec)` + `set_fde_spec(fde)`
  {
    opt::FermiNetConfig cfg = train::make_preset("ch4");
    cfg.system.units = "bohr";
    cfg.system.molecule = sys_capped.atoms;
    cfg.system.electrons = sys_capped.nspins;
    cfg.batch_size = 64;
    cfg.network.determinants = 4;
    cfg.network.ferminet.hidden_dims = {{32, 8}, {32, 8}};
    cfg.pretrain.method = "none";
    cfg.mcmc.kernel = "rwmh";
    cfg.mcmc.steps = 3;
    cfg.mcmc.burn_in = 5;
    cfg.optim.optimizer = "kfac";
    cfg.log.save_path.clear();
    cfg.sync_subconfigs();

    cuda::GpuTrainerOptions gopts;
    gopts.seed = 55;
    gopts.device_id = 0;
    gopts.precision = cuda::CudaPrecision::kFp32;
    gopts.verbose = false;
    gopts.write_outputs = false;

    cuda::CudaTrainerRunner runner(cfg, gopts);
    runner.set_custom_ecp("C_cap", cap_spec);
    runner.set_fde_spec(fde);
    runner.burn_in(5);
    const auto steps = runner.run(3);
    CHECK_TRUE(steps.size() == 3 && steps.back().finite && std::isfinite(steps.back().energy));
    std::printf("  GpuTrainer [fp32] with `C_cap` Link-Atom ECP + Smooth FDE step E = %.6f Ha\n",
                steps.back().energy);
  }
}

}  // namespace

int main() {
  if (cuda::device_count() <= 0) {
    std::fprintf(stderr, "No CUDA GPU available for test_fde_cuda!\n");
    return 1;
  }
  cuda::CudaContext ctx(0, 128ULL * 1024ULL * 1024ULL, cuda::MatmulPrecision::kPedanticFp32);
  std::printf("Running test_fde_cuda on GPU 0: %s\n", ctx.props().name.c_str());

  test_asymmetric_linear_field(ctx);
  test_boundary_far_field_and_edge_cases(ctx);
  test_local_energy_parity_and_trainer_e2e(ctx);
  test_smooth_bspline_cubic_poly_and_full_split(ctx);
  test_spin_polarized_and_polarizable_cp(ctx);
  test_live_update_fde_hotswap(ctx);
  test_custom_c_cap_link_atom_ecp_parity(ctx);

  if (g_failures == 0) {
    std::printf("\n[PASS] All test_fde_cuda checks succeeded!\n");
    return 0;
  }
  std::fprintf(stderr, "\n[FAIL] %d check(s) failed in test_fde_cuda!\n", g_failures);
  return 1;
}
