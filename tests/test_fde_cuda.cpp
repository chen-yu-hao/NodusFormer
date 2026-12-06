// Comprehensive CPU C++17 & CUDA GPU test suite for Frozen Density Embedding (FDE):
//   Test 1: Asymmetric 3D linear field on (17, 21, 25) grid -> exact analytical parity (< 1e-13 FP64 / < 1e-6 FP32)
//   Test 2: Boundary [1, N_d - 2] switching, far-field asymptote, r == R_B coincidence safety, empty-B (N_B = 0), validation
//   Test 3: Multi-electron LocalEnergyEvaluator vs GpuLocalEnergy<{double,float}> parity (B = 512), multi-state FDE,
//           and end-to-end GpuTrainer & CPU Trainer with super_mol AOBasis (nao_super > nao_A) + pretrain + KFAC VMC!

#include <algorithm>
#include <array>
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

  if (g_failures == 0) {
    std::printf("\n[PASS] All test_fde_cuda checks succeeded!\n");
    return 0;
  }
  std::fprintf(stderr, "\n[FAIL] %d check(s) failed in test_fde_cuda!\n", g_failures);
  return 1;
}
