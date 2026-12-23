#include "ferminet/cuda/blas.hpp"
#include "ferminet/cuda/net.hpp"
#include "ferminet/cuda/runtime.hpp"
#include "ferminet/net/nodusformer.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <random>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

#include "ferminet/core/arena.hpp"
#include "ferminet/core/linalg.hpp"
#include "ferminet/core/rng.hpp"
#include "ferminet/core/vjp.hpp"

namespace {

using namespace ferminet;
using namespace ferminet::net;
using namespace ferminet::cuda;

int g_failures = 0;

#define CHECK_COND(cond, msg)                                                           \
  do {                                                                                  \
    if (!(cond)) {                                                                      \
      std::cerr << "[FAIL] " << __FILE__ << ":" << __LINE__ << " — " << (msg) << "\n"; \
      ++g_failures;                                                                     \
    }                                                                                   \
  } while (0)

double max_rel_or_abs_diff(const double* got, const double* ref, std::size_t n) {
  double scale = 1.0;
  double max_abs = 0.0;
  for (std::size_t i = 0; i < n; ++i) {
    if (!std::isfinite(got[i]) || !std::isfinite(ref[i])) return 1.0e300;
    scale = std::max(scale, std::abs(ref[i]));
    max_abs = std::max(max_abs, std::abs(got[i] - ref[i]));
  }
  return max_abs / scale;
}

void quantize_to_fp32(std::vector<double>& v) {
  for (double& x : v) x = static_cast<double>(static_cast<float>(x));
}

template <typename T>
std::vector<T> cast_vec(const std::vector<double>& src) {
  std::vector<T> out(src.size());
  for (std::size_t i = 0; i < src.size(); ++i) out[i] = static_cast<T>(src[i]);
  return out;
}

template <typename T>
std::vector<double> download_as_double(CudaContext& ctx, const DeviceBuffer<T>& buf) {
  std::vector<T> h(buf.size());
  buf.download(h.data(), buf.size(), ctx.stream());
  ctx.synchronize();
  std::vector<double> out(h.size());
  for (std::size_t i = 0; i < h.size(); ++i) out[i] = static_cast<double>(h[i]);
  return out;
}

struct GoldenArray {
  std::vector<std::size_t> shape;
  std::vector<double> data;
};

struct GoldenBundle {
  std::unordered_map<std::string, GoldenArray> arrays;
  const GoldenArray& get(const std::string& name) const {
    auto it = arrays.find(name);
    if (it == arrays.end()) throw std::runtime_error("Missing golden array: " + name);
    return it->second;
  }
};

GoldenBundle load_golden_bundle(const std::string& base_path) {
  GoldenBundle bundle;
  std::ifstream idx(base_path + ".idx");
  if (!idx) throw std::runtime_error("Cannot open " + base_path + ".idx");
  std::ifstream bin(base_path + ".bin", std::ios::binary);
  if (!bin) throw std::runtime_error("Cannot open " + base_path + ".bin");

  std::string line;
  while (std::getline(idx, line)) {
    if (line.empty()) continue;
    std::istringstream iss(line);
    std::string name;
    std::size_t offset_elems = 0, count_elems = 0, ndim = 0;
    iss >> name >> offset_elems >> count_elems >> ndim;
    GoldenArray arr;
    arr.shape.resize(ndim);
    for (std::size_t d = 0; d < ndim; ++d) iss >> arr.shape[d];
    arr.data.resize(count_elems);
    bin.seekg(static_cast<std::streamoff>(offset_elems * sizeof(double)));
    bin.read(reinterpret_cast<char*>(arr.data.data()),
             static_cast<std::streamsize>(count_elems * sizeof(double)));
    bundle.arrays.emplace(std::move(name), std::move(arr));
  }
  return bundle;
}

class CpuRefKfacAccumulator final : public KfacBlockAccumulator {
 public:
  struct SubKron {
    core::Tensor<double> A;
    core::Tensor<double> G;
  };
  struct BlockAcc {
    ParamBlockMeta meta;
    std::vector<SubKron> kron;
    std::vector<double> diag_sq;
    std::vector<double> diag_sum;
  };

  explicit CpuRefKfacAccumulator(const std::vector<ParamBlockMeta>& blocks) : blocks_(blocks.size()) {
    for (std::size_t bi = 0; bi < blocks.size(); ++bi) {
      const auto& m = blocks[bi];
      blocks_[bi].meta = m;
      if (m.kfac_type == ParamBlockType::DenseKronecker ||
          m.kfac_type == ParamBlockType::RepeatedDenseKronecker) {
        const std::size_t d_a = m.in_dim + (m.has_bias ? 1 : 0);
        const std::size_t d_g = m.out_dim;
        blocks_[bi].kron.resize(1);
        blocks_[bi].kron[0].A.resize({d_a, d_a}, true);
        blocks_[bi].kron[0].G.resize({d_g, d_g}, true);
      } else {
        blocks_[bi].diag_sq.assign(m.size, 0.0);
        blocks_[bi].diag_sum.assign(m.size, 0.0);
      }
    }
  }

  void accumulate_dense(std::size_t bi,
                        core::ConstMatrixView X,
                        bool has_bias,
                        core::ConstMatrixView dY_re,
                        core::ConstMatrixView dY_im) override {
    auto& sk = blocks_[bi].kron[0];
    core::vjp::accumulate_kronecker_stats(X, has_bias && blocks_[bi].meta.has_bias, dY_re, dY_im,
                                          sk.A.matrix_view(), sk.G.matrix_view(), 1.0, 2.0);
  }

  void accumulate_diagonal(std::size_t bi,
                           const double* dparam_re,
                           const double*,
                           std::size_t n) override {
    auto& b = blocks_[bi];
    for (std::size_t i = 0; i < n; ++i) {
      const double g = dparam_re[i];
      b.diag_sq[i] += 2.0 * g * g;
      b.diag_sum[i] += g;
    }
  }

  void scale_by_inv_b(std::size_t B) {
    const double inv_b = 1.0 / static_cast<double>(B);
    for (auto& b : blocks_) {
      for (auto& sk : b.kron) {
        core::linalg::scal(sk.A.size(), inv_b, sk.A.data());
        core::linalg::scal(sk.G.size(), inv_b, sk.G.data());
      }
      for (double& v : b.diag_sq) v *= inv_b;
      for (double& v : b.diag_sum) v *= inv_b;
    }
  }

  const std::vector<BlockAcc>& blocks() const noexcept { return blocks_; }

 private:
  std::vector<BlockAcc> blocks_;
};

std::vector<double> make_walkers(const SystemSpec& sys, std::size_t B, std::uint64_t seed) {
  const std::size_t ne = sys.num_electrons();
  const std::size_t na = sys.num_atoms();
  const std::size_t D = 3 * ne;
  core::PCG64 rng(seed);
  std::vector<double> R(B * D, 0.0);
  for (std::size_t b = 0; b < B; ++b) {
    for (std::size_t i = 0; i < ne; ++i) {
      const auto& at = sys.atoms[i % na];
      double g[3];
      rng.fill_normal(g, 3, 0.0, 0.65);
      const int sx = static_cast<int>(i % 3) - 1;
      const int sy = static_cast<int>((i / 3) % 3) - 1;
      R[b * D + 3 * i + 0] = at.coords[0] + g[0] + 0.15 * static_cast<double>(sx);
      R[b * D + 3 * i + 1] = at.coords[1] + g[1] + 0.15 * static_cast<double>(sy);
      R[b * D + 3 * i + 2] = at.coords[2] + g[2];
    }
  }
  return R;
}

struct GoldenCase {
  std::string name;
  SystemSpec sys;
  NodusFormerConfig cfg;
  double tol_f64;
  double tol_f32;
};

void run_golden_case_gpu(CudaContext& ctx, const GoldenCase& tc) {
  const std::string base = std::string(FERMINET_GOLDEN_DATA_DIR) + "/" + tc.name;
  const GoldenBundle g = load_golden_bundle(base);
  const auto& g_params = g.get("flat_params");
  const auto& g_R = g.get("R");
  const auto& g_sign = g.get("sign");
  const auto& g_log = g.get("log_abs");
  const auto& g_grad = g.get("grad_r");
  const auto& g_lap = g.get("lap_r");
  const auto& g_dp = g.get("dtheta_log_abs");

  const std::size_t B = g_R.shape[0];
  const std::size_t N = tc.sys.num_electrons();
  const std::size_t D = 3 * N;

  NodusFormerWavefunction cpu_wf(tc.sys, tc.cfg);
  const std::size_t P = cpu_wf.num_params();
  CHECK_COND(P == g_params.data.size(), tc.name + ": param count mismatch");
  cpu_wf.set_params(g_params.data.data());

  // 1) FP64 GPU vs exact JAX FP64 golden
  {
    GpuNodusFormer<double> gpu_wf(ctx, cpu_wf);

    DeviceBuffer<double> d_R(B * D);
    d_R.upload(g_R.data.data(), B * D, ctx.stream());

    DeviceBuffer<double> d_sign_lp(B), d_log_lp(B);
    gpu_wf.eval_log_psi_batch(ctx, B, d_R.data(), d_sign_lp.data(), d_log_lp.data());

    DeviceBuffer<double> d_sign_j(B), d_log_j(B), d_grad_r(B * D), d_lap_r(B);
    gpu_wf.eval_jet_batch(ctx, B, d_R.data(), d_sign_j.data(), d_log_j.data(), d_grad_r.data(),
                          d_lap_r.data());

    std::vector<double> h_w(B, 1.0);
    DeviceBuffer<double> d_w(B), d_pgrad(P), d_O_buf(B * P), d_sign_v(B), d_log_v(B);
    d_w.upload(h_w.data(), B, ctx.stream());
    DeviceMatrixView<double> d_O(d_O_buf.data(), B, P, P);
    gpu_wf.eval_param_grad_batch(ctx, B, d_R.data(), d_w.data(), d_pgrad.data(), d_O, nullptr,
                                 d_sign_v.data(), d_log_v.data());

    const auto sign_lp = download_as_double(ctx, d_sign_lp);
    const auto log_lp = download_as_double(ctx, d_log_lp);
    const auto sign_j = download_as_double(ctx, d_sign_j);
    const auto log_j = download_as_double(ctx, d_log_j);
    const auto grad_r = download_as_double(ctx, d_grad_r);
    const auto lap_r = download_as_double(ctx, d_lap_r);
    const auto sign_v = download_as_double(ctx, d_sign_v);
    const auto log_v = download_as_double(ctx, d_log_v);
    const auto gpu_O = download_as_double(ctx, d_O_buf);
    const auto gpu_pgrad = download_as_double(ctx, d_pgrad);

    const auto hit = gpu_wf.checkpoint_stats();
    CHECK_COND(hit.reused_walkers == B && hit.replayed_backbones == 0 &&
                   hit.refactored_matrices == 0,
               tc.name + ": expected complete checkpoint hit");
    GpuNodusFormer<double> fresh(ctx, cpu_wf);
    DeviceBuffer<double> ref_grad(P), ref_O(B * P);
    fresh.eval_param_grad_batch(ctx, B, d_R.data(), d_w.data(), ref_grad.data(),
                                ref_O.matrix_view(B, P));
    const auto ref = download_as_double(ctx, ref_grad);
    const auto ref_scores = download_as_double(ctx, ref_O);
    const double grad_diff = max_rel_or_abs_diff(ref.data(), gpu_pgrad.data(), P);
    const double score_diff = max_rel_or_abs_diff(ref_scores.data(), gpu_O.data(), B * P);
    CHECK_COND(grad_diff < tc.tol_f64 && score_diff < tc.tol_f64,
               tc.name + ": checkpoint VJP parity");
    auto mismatch_test = [&](bool change_params) {
      const double changed = change_params ? g_params.data[0] + 0.125 : g_R.data[0] + 0.125;
      double* ptr = change_params ? gpu_wf.d_params() : d_R.data();
      FERMINET_CUDA_CHECK(
          cudaMemcpyAsync(ptr, &changed, sizeof(double), cudaMemcpyHostToDevice, ctx.stream()));
      auto before = gpu_wf.checkpoint_stats();
      gpu_wf.eval_param_grad_batch(ctx, B, d_R.data(), d_w.data(), d_pgrad.data());
      auto after = gpu_wf.checkpoint_stats();
      CHECK_COND(after.reused_walkers == before.reused_walkers &&
                     after.replayed_backbones - before.replayed_backbones == B &&
                     after.refactored_matrices - before.refactored_matrices ==
                         B * tc.cfg.determinants,
                 tc.name + ": stale checkpoint consumed");
      const double original = change_params ? g_params.data[0] : g_R.data[0];
      FERMINET_CUDA_CHECK(
          cudaMemcpyAsync(ptr, &original, sizeof(double), cudaMemcpyHostToDevice, ctx.stream()));
      ctx.synchronize();
    };
    mismatch_test(false);
    mismatch_test(true);
    std::printf("[checkpoint] %s B=%zu replay=%zu LU=%zu grad=%.3e scores=%.3e\n", tc.name.c_str(),
                B, hit.replayed_backbones, hit.refactored_matrices, grad_diff, score_diff);

    std::size_t sign_err = 0;
    for (std::size_t b = 0; b < B; ++b) {
      if (sign_lp[b] != g_sign.data[b] || sign_j[b] != g_sign.data[b] ||
          sign_v[b] != g_sign.data[b]) {
        ++sign_err;
      }
    }
    const double e_log = std::max(
        {max_rel_or_abs_diff(log_lp.data(), g_log.data.data(), B),
         max_rel_or_abs_diff(log_j.data(), g_log.data.data(), B),
         max_rel_or_abs_diff(log_v.data(), g_log.data.data(), B)});
    const double e_grad = max_rel_or_abs_diff(grad_r.data(), g_grad.data.data(), B * D);
    const double e_lap = max_rel_or_abs_diff(lap_r.data(), g_lap.data.data(), B);
    const double e_dp = max_rel_or_abs_diff(gpu_O.data(), g_dp.data.data(), B * P);

    std::vector<double> ref_sum_dp(P, 0.0);
    for (std::size_t b = 0; b < B; ++b) {
      core::linalg::axpy(P, 1.0, g_dp.data.data() + b * P, ref_sum_dp.data());
    }
    const double e_sum = max_rel_or_abs_diff(gpu_pgrad.data(), ref_sum_dp.data(), P);

    std::printf("[GPU-F64 vs JAX] %-24s | P=%7zu | log=%.2e grad=%.2e lap=%.2e dp=%.2e sum=%.2e\n",
                tc.name.c_str(), P, e_log, e_grad, e_lap, e_dp, e_sum);
    CHECK_COND(sign_err == 0, tc.name + " FP64 sign mismatch");
    CHECK_COND(e_log < tc.tol_f64, tc.name + " FP64 log error");
    CHECK_COND(e_grad < tc.tol_f64, tc.name + " FP64 grad error");
    CHECK_COND(e_lap < tc.tol_f64, tc.name + " FP64 lap error");
    CHECK_COND(e_dp < tc.tol_f64, tc.name + " FP64 dp error");
    CHECK_COND(e_sum < tc.tol_f64, tc.name + " FP64 sum dp error");
  }

  // 2) FP32 GPU vs exact JAX FP64 golden (checking float32 precision & zero sign flips)
  {
    GpuNodusFormer<float> gpu_wf(ctx, cpu_wf);

    const auto h_R_f32 = cast_vec<float>(g_R.data);
    DeviceBuffer<float> d_R(B * D);
    d_R.upload(h_R_f32.data(), B * D, ctx.stream());

    DeviceBuffer<float> d_sign_lp(B), d_log_lp(B);
    gpu_wf.eval_log_psi_batch(ctx, B, d_R.data(), d_sign_lp.data(), d_log_lp.data());

    DeviceBuffer<float> d_sign_j(B), d_log_j(B), d_grad_r(B * D), d_lap_r(B);
    gpu_wf.eval_jet_batch(ctx, B, d_R.data(), d_sign_j.data(), d_log_j.data(), d_grad_r.data(),
                          d_lap_r.data());

    std::vector<float> h_w(B, 1.0f);
    DeviceBuffer<float> d_w(B), d_pgrad(P), d_O_buf(B * P), d_sign_v(B), d_log_v(B);
    d_w.upload(h_w.data(), B, ctx.stream());
    DeviceMatrixView<float> d_O(d_O_buf.data(), B, P, P);
    gpu_wf.eval_param_grad_batch(ctx, B, d_R.data(), d_w.data(), d_pgrad.data(), d_O, nullptr,
                                 d_sign_v.data(), d_log_v.data());

    const auto sign_j = download_as_double(ctx, d_sign_j);
    const auto log_j = download_as_double(ctx, d_log_j);
    const auto grad_r = download_as_double(ctx, d_grad_r);
    const auto lap_r = download_as_double(ctx, d_lap_r);
    const auto gpu_O = download_as_double(ctx, d_O_buf);

    // Exercise the weighted direct-VJP seed independently of the unit SPRING score path.
    for (std::size_t b = 0; b < B; ++b) {
      h_w[b] = (b % 2 ? -0.5f : 0.75f) / static_cast<float>(b + 1);
    }
    d_w.upload(h_w.data(), B, ctx.stream());
    gpu_wf.eval_param_grad_batch(ctx, B, d_R.data(), d_w.data(), d_pgrad.data());
    const auto weighted = download_as_double(ctx, d_pgrad);
    GpuNodusFormer<float> fresh(ctx, cpu_wf);
    fresh.eval_param_grad_batch(ctx, B, d_R.data(), d_w.data(), d_pgrad.data());
    const auto reference = download_as_double(ctx, d_pgrad);
    const double weighted_error = max_rel_or_abs_diff(weighted.data(), reference.data(), P);
    const auto hit = gpu_wf.checkpoint_stats();
    CHECK_COND(hit.reused_walkers == 2 * B && hit.replayed_backbones == 0 &&
                   hit.refactored_matrices == 0 && weighted_error < tc.tol_f32,
               tc.name + ": weighted FP32 checkpoint parity");
    std::printf("[checkpoint FP32] %s weighted grad=%.3e\n", tc.name.c_str(), weighted_error);

    std::size_t sign_err = 0;
    for (std::size_t b = 0; b < B; ++b) {
      if (sign_j[b] != g_sign.data[b]) ++sign_err;
    }
    const double e_log = max_rel_or_abs_diff(log_j.data(), g_log.data.data(), B);
    const double e_grad = max_rel_or_abs_diff(grad_r.data(), g_grad.data.data(), B * D);
    const double e_lap = max_rel_or_abs_diff(lap_r.data(), g_lap.data.data(), B);
    const double e_dp = max_rel_or_abs_diff(gpu_O.data(), g_dp.data.data(), B * P);

    std::printf("[GPU-F32 vs JAX] %-24s | P=%7zu | log=%.2e grad=%.2e lap=%.2e dp=%.2e\n",
                tc.name.c_str(), P, e_log, e_grad, e_lap, e_dp);
    CHECK_COND(sign_err == 0, tc.name + " FP32 sign mismatch");
    CHECK_COND(e_log < tc.tol_f32, tc.name + " FP32 log error");
    CHECK_COND(e_grad < tc.tol_f32, tc.name + " FP32 grad error");
    CHECK_COND(e_lap < tc.tol_f32, tc.name + " FP32 lap error");
    CHECK_COND(e_dp < tc.tol_f32, tc.name + " FP32 dp error");
  }
}

template <typename T>
void verify_spring_kfac_pretrain_metric(CudaContext& ctx,
                                        const SystemSpec& sys,
                                        const NodusFormerConfig& cfg,
                                        std::size_t B,
                                        double tol,
                                        const std::string& label) {
  NodusFormerWavefunction cpu_wf(sys, cfg, 42);
  const std::size_t P = cpu_wf.num_params();
  std::vector<double> params(cpu_wf.params_data(), cpu_wf.params_data() + P);
  if constexpr (std::is_same_v<T, float>) {
    quantize_to_fp32(params);
    cpu_wf.set_params(params.data());
  }

  GpuNodusFormer<T> gpu_wf(ctx, cpu_wf);
  // Force uneven multi-chunk boundaries
  gpu_wf.set_chunk_sizes(7, 5, 9);

  const std::size_t N = sys.num_electrons();
  const std::size_t D = 3 * N;
  std::vector<double> h_R = make_walkers(sys, B, 2026);
  std::vector<double> h_w(B);
  for (std::size_t b = 0; b < B; ++b) {
    h_w[b] = 0.35 * std::sin(0.41 * static_cast<double>(b) + 0.3) + 0.5;
  }
  if constexpr (std::is_same_v<T, float>) {
    quantize_to_fp32(h_R);
    quantize_to_fp32(h_w);
  }

  const auto h_R_T = cast_vec<T>(h_R);
  const auto h_w_T = cast_vec<T>(h_w);
  DeviceBuffer<T> d_R(B * D), d_w(B), d_grad(P), d_grad2(P);
  d_R.upload(h_R_T.data(), B * D, ctx.stream());
  d_w.upload(h_w_T.data(), B, ctx.stream());

  const std::size_t ld_O = P + 7;
  DeviceBuffer<T> d_O_buf(B * ld_O);
  d_O_buf.zero(ctx.stream());
  DeviceMatrixView<T> d_O_view(d_O_buf.data(), B, P, ld_O);

  // Run the same weighted VJP before and after a Jet for exactly these walkers.
  DeviceKfacStats<T> uncached_kfac;
  gpu_wf.eval_param_grad_batch(ctx, B, d_R.data(), d_w.data(), d_grad.data(), nullptr,
                               &uncached_kfac);
  const auto uncached = download_as_double(ctx, d_grad);
  DeviceBuffer<T> checkpoint_lap(B);
  gpu_wf.eval_jet_batch(ctx, B, d_R.data(), nullptr, nullptr, nullptr, checkpoint_lap.data());
  const auto before = gpu_wf.checkpoint_stats();
  DeviceKfacStats<T> d_kfac, d_kfac2;
  gpu_wf.eval_param_grad_batch(ctx, B, d_R.data(), d_w.data(), d_grad.data(), d_O_view, &d_kfac);
  gpu_wf.eval_param_grad_batch(ctx, B, d_R.data(), d_w.data(), d_grad2.data(), nullptr, &d_kfac2);

  const auto gpu_grad = download_as_double(ctx, d_grad);
  const auto gpu_grad2 = download_as_double(ctx, d_grad2);
  const auto after = gpu_wf.checkpoint_stats();
  const double checkpoint_error = max_rel_or_abs_diff(gpu_grad.data(), uncached.data(), P);
  CHECK_COND(checkpoint_error < tol && after.reused_walkers - before.reused_walkers == 2 * B &&
                 after.replayed_backbones == before.replayed_backbones &&
                 after.refactored_matrices == before.refactored_matrices,
             label + " cached training VJP");
  std::printf("[training tape] %s reused=%zu replay=%zu LU=%zu grad=%.3e\n", label.c_str(),
              after.reused_walkers - before.reused_walkers,
              after.replayed_backbones - before.replayed_backbones,
              after.refactored_matrices - before.refactored_matrices, checkpoint_error);
  const auto gpu_O_raw = download_as_double(ctx, d_O_buf);

  core::Arena arena(64 * 1024 * 1024);
  CpuRefKfacAccumulator cpu_kfac(cpu_wf.param_blocks());
  std::vector<double> cpu_O(B * P, 0.0), cpu_grad(P, 0.0);
  for (std::size_t b = 0; b < B; ++b) {
    core::ConstMatrixView Rb(h_R.data() + b * D, N, 3);
    double* row_b = cpu_O.data() + b * P;
    cpu_wf.eval_param_grad(Rb, row_b, nullptr, arena, &cpu_kfac);
    core::linalg::axpy(P, h_w[b], row_b, cpu_grad.data());
  }
  cpu_kfac.scale_by_inv_b(B);

  // CPU parameter VJP passes all N*N rows to the KFAC accumulator, including zero self pairs.
  // Compare A independently of the output-gradient factor G and of the VJP error tolerances.
  std::vector<std::size_t> pair_blocks{cpu_wf.layout().attn_l0.pair_w.blk_idx};
  for (const auto& attention : cpu_wf.layout().dense_attn)
    pair_blocks.push_back(attention.pair_w.blk_idx);
  double max_pair_A_error = 0;
  for (const auto block : pair_blocks) {
    const auto& ordered = cpu_kfac.blocks()[block].kron[0].A;
    for (const auto* stats : {&uncached_kfac, &d_kfac, &d_kfac2}) {
      const auto actual = download_as_double(ctx, (*stats)[block].kron[0].d_A);
      CHECK_COND(actual.size() == ordered.size(), label + " pair input covariance shape");
      for (std::size_t i = 0; i < std::min(actual.size(), ordered.size()); ++i) {
        const double error = std::abs(actual[i] - ordered.data()[i]);
        CHECK_COND(std::isfinite(error), label + " non-finite pair input covariance");
        max_pair_A_error = std::max(max_pair_A_error, error);
      }
    }
  }
  CHECK_COND(max_pair_A_error < (std::is_same_v<T, double> ? 1e-12 : 1e-5),
             label + " unordered vs ordered pair input covariance");
  std::printf("[pair KFAC A] %s blocks=%zu max absolute error %.3e\n",
              label.c_str(), pair_blocks.size(), max_pair_A_error);

  std::vector<double> gpu_O_packed(B * P);
  for (std::size_t b = 0; b < B; ++b) {
    std::memcpy(gpu_O_packed.data() + b * P, gpu_O_raw.data() + b * ld_O, P * sizeof(double));
  }
  const double e_g = std::max(max_rel_or_abs_diff(gpu_grad.data(), cpu_grad.data(), P),
                              max_rel_or_abs_diff(gpu_grad2.data(), cpu_grad.data(), P));
  const double e_o = max_rel_or_abs_diff(gpu_O_packed.data(), cpu_O.data(), B * P);
  double e_kfac = 0.0;
  for (std::size_t bi = 0; bi < cpu_kfac.blocks().size(); ++bi) {
    const auto& cb = cpu_kfac.blocks()[bi];
    const auto& gb1 = d_kfac[bi];
    const auto& gb2 = d_kfac2[bi];
    CHECK_COND(gb1.kron.size() == cb.kron.size(), label + " kron sub-block count");
    for (std::size_t sub = 0; sub < cb.kron.size(); ++sub) {
      const auto gA1 = download_as_double(ctx, gb1.kron[sub].d_A);
      const auto gG1 = download_as_double(ctx, gb1.kron[sub].d_G);
      const auto gA2 = download_as_double(ctx, gb2.kron[sub].d_A);
      const auto gG2 = download_as_double(ctx, gb2.kron[sub].d_G);
      e_kfac = std::max(e_kfac, max_rel_or_abs_diff(gA1.data(), cb.kron[sub].A.data(), gA1.size()));
      e_kfac = std::max(e_kfac, max_rel_or_abs_diff(gA2.data(), cb.kron[sub].A.data(), gA2.size()));
      e_kfac = std::max(e_kfac, max_rel_or_abs_diff(gG1.data(), cb.kron[sub].G.data(), gG1.size()));
      e_kfac = std::max(e_kfac, max_rel_or_abs_diff(gG2.data(), cb.kron[sub].G.data(), gG2.size()));
    }
    if (!cb.diag_sq.empty()) {
      const auto gd1 = download_as_double(ctx, gb1.d_diag);
      const auto gs1 = download_as_double(ctx, gb1.d_diag_sum);
      const auto gd2 = download_as_double(ctx, gb2.d_diag);
      e_kfac = std::max(e_kfac, max_rel_or_abs_diff(gd1.data(), cb.diag_sq.data(), gd1.size()));
      e_kfac = std::max(e_kfac, max_rel_or_abs_diff(gd2.data(), cb.diag_sq.data(), gd2.size()));
      e_kfac = std::max(e_kfac, max_rel_or_abs_diff(gs1.data(), cb.diag_sum.data(), gs1.size()));
    }
  }

  // Test HF orbital MSE pretraining VJP
  const std::size_t na = sys.n_alpha();
  const std::size_t nb = sys.n_beta();
  std::vector<double> h_target_a(B * na * na, 0.0), h_target_b(B * nb * nb, 0.0);
  core::PCG64 trng(999);
  trng.fill_normal(h_target_a.data(), h_target_a.size(), 0.0, 0.5);
  trng.fill_normal(h_target_b.data(), h_target_b.size(), 0.0, 0.5);
  if constexpr (std::is_same_v<T, float>) {
    quantize_to_fp32(h_target_a);
    quantize_to_fp32(h_target_b);
  }
  const auto h_ta_T = cast_vec<T>(h_target_a);
  const auto h_tb_T = cast_vec<T>(h_target_b);
  DeviceBuffer<T> d_ta(h_ta_T.size()), d_tb(h_tb_T.size()), d_pre_grad(P);
  if (!h_ta_T.empty()) d_ta.upload(h_ta_T.data(), h_ta_T.size(), ctx.stream());
  if (!h_tb_T.empty()) d_tb.upload(h_tb_T.data(), h_tb_T.size(), ctx.stream());
  const double gpu_mse = gpu_wf.eval_orbitals_mse_grad_batch(
      ctx, B, d_R.data(), d_ta.data(), nb > 0 ? d_tb.data() : nullptr, d_pre_grad.data());
  const auto gpu_pre_grad = download_as_double(ctx, d_pre_grad);

  std::vector<double> cpu_pre_grad(P, 0.0);
  double cpu_mse = 0.0;
  const std::size_t k_tot = cfg.determinants;
  const double inv_scale = 1.0 / static_cast<double>(B * k_tot * N * N);
  for (std::size_t b = 0; b < B; ++b) {
    core::ConstMatrixView Rb(h_R.data() + b * D, N, 3);
    std::vector<core::Tensor<double>> orbs_out;
    std::vector<double> dp(P, 0.0);
    cpu_wf.eval_orbitals_vjp(
        Rb, orbs_out,
        [&](const std::vector<core::Tensor<double>>& orbs,
            std::vector<core::Tensor<double>>& d_orbs) {
          d_orbs.resize(1);
          d_orbs[0].resize({k_tot, N, N}, true);
          const double* o_ptr = orbs[0].data();
          double* do_ptr = d_orbs[0].data();
          for (std::size_t k = 0; k < k_tot; ++k) {
            for (std::size_t i = 0; i < N; ++i) {
              for (std::size_t j = 0; j < N; ++j) {
                double tgt = 0.0;
                if (i < na && j < na) {
                  tgt = h_target_a[(b * na + i) * na + j];
                } else if (i >= na && j >= na) {
                  tgt = h_target_b[(b * nb + (i - na)) * nb + (j - na)];
                }
                const std::size_t idx = (k * N + i) * N + j;
                const double diff = o_ptr[idx] - tgt;
                cpu_mse += diff * diff * inv_scale;
                do_ptr[idx] = 2.0 * diff * inv_scale;
              }
            }
          }
        },
        dp.data(), arena);
    core::linalg::axpy(P, 1.0, dp.data(), cpu_pre_grad.data());
  }
  const double e_mse = std::abs(gpu_mse - cpu_mse) / std::max(1.0, std::abs(cpu_mse));
  const double e_pre = max_rel_or_abs_diff(gpu_pre_grad.data(), cpu_pre_grad.data(), P);

  // Test non-identity metric_chol_LT on GPU vs CPU
  std::vector<double> h_M(B * N * 9, 0.0);
  for (std::size_t b = 0; b < B; ++b) {
    for (std::size_t i = 0; i < N; ++i) {
      double* L = h_M.data() + (b * N + i) * 9;
      const double t = 0.05 * static_cast<double>(b + i + 1);
      L[0] = 1.05 + 0.01 * t;
      L[3] = 0.08;
      L[4] = 0.94;
      L[6] = -0.05;
      L[7] = 0.06;
      L[8] = 1.08;
    }
  }
  if constexpr (std::is_same_v<T, float>) quantize_to_fp32(h_M);
  const auto h_M_T = cast_vec<T>(h_M);
  DeviceBuffer<T> d_M(h_M_T.size()), d_sm(B), d_lm(B), d_gm(B * D), d_lapm(B);
  d_M.upload(h_M_T.data(), h_M_T.size(), ctx.stream());
  gpu_wf.eval_jet_batch(ctx, B, d_R.data(), d_sm.data(), d_lm.data(), d_gm.data(), d_lapm.data(),
                        d_M.data());
  const auto gpu_gm = download_as_double(ctx, d_gm);
  const auto gpu_lapm = download_as_double(ctx, d_lapm);

  std::vector<double> cpu_gm(B * D), cpu_lapm(B);
  for (std::size_t b = 0; b < B; ++b) {
    core::ConstMatrixView Rb(h_R.data() + b * D, N, 3);
    const JetEvalResult jr =
        cpu_wf.eval_jet(Rb, cpu_gm.data() + b * D, nullptr, arena, h_M.data() + b * N * 9);
    cpu_lapm[b] = jr.lap_log_abs;
  }
  const double e_mg = max_rel_or_abs_diff(gpu_gm.data(), cpu_gm.data(), B * D);
  const double e_ml = max_rel_or_abs_diff(gpu_lapm.data(), cpu_lapm.data(), B);

  // Test 1st-order reverse-mode `eval_val_grad_batch` (both Euclidean & `metric_chol_LT`) vs CPU Jet:
  // Exercise graph replay after the direct pointer slots have filled.
  gpu_wf.set_chunk_sizes(0, 0, 2);
  DeviceBuffer<T> d_svg(B), d_lvg(B), d_gvg(B * D), d_svg_m(B), d_lvg_m(B), d_gvg_m(B * D);
  gpu_wf.eval_val_grad_batch(ctx, B, d_R.data(), d_svg.data(), d_lvg.data(), d_gvg.data());
  gpu_wf.eval_val_grad_batch(ctx, B, d_R.data(), d_svg_m.data(), d_lvg_m.data(), d_gvg_m.data(),
                             d_M.data());
  const auto gpu_lvg = download_as_double(ctx, d_lvg);
  const auto gpu_gvg = download_as_double(ctx, d_gvg);
  const auto gpu_gvg_m = download_as_double(ctx, d_gvg_m);
  d_gvg.zero(ctx.stream());
  gpu_wf.eval_val_grad_batch(ctx, B, d_R.data(), nullptr, nullptr, d_gvg.data());
  const auto gpu_grad_only = download_as_double(ctx, d_gvg);

  std::vector<double> cpu_lvg(B), cpu_gvg(B * D);
  for (std::size_t b = 0; b < B; ++b) {
    core::ConstMatrixView Rb(h_R.data() + b * D, N, 3);
    const JetEvalResult jr = cpu_wf.eval_jet(Rb, cpu_gvg.data() + b * D, nullptr, arena);
    cpu_lvg[b] = jr.psi.log_abs;
  }
  const double e_vg_l = max_rel_or_abs_diff(gpu_lvg.data(), cpu_lvg.data(), B);
  const double e_vg_g = max_rel_or_abs_diff(gpu_gvg.data(), cpu_gvg.data(), B * D);
  const double e_vg_m = max_rel_or_abs_diff(gpu_gvg_m.data(), cpu_gm.data(), B * D);

  std::printf(
      "[GPU-FULL %-18s] O=%.2e g=%.2e kfac=%.2e mse=%.2e pre=%.2e mg=%.2e ml=%.2e vg=%.2e vgm=%.2e\n",
      label.c_str(), e_o, e_g, e_kfac, e_mse, e_pre, e_mg, e_ml, e_vg_g, e_vg_m);
  CHECK_COND(e_o < tol, label + " spring_O");
  CHECK_COND(e_g < tol, label + " weighted grad");
  CHECK_COND(e_kfac < tol, label + " KFAC stats");
  CHECK_COND(e_mse < tol, label + " pretrain MSE");
  CHECK_COND(e_pre < tol, label + " pretrain grad");
  CHECK_COND(e_mg < tol, label + " metric grad");
  CHECK_COND(e_ml < tol, label + " metric lap");
  CHECK_COND(e_vg_l < tol, label + " val_grad log_psi");
  CHECK_COND(e_vg_g < tol, label + " val_grad Euclidean grad_r");
  CHECK_COND(max_rel_or_abs_diff(gpu_grad_only.data(), cpu_gvg.data(), B * D) < tol,
             label + " val_grad optional outputs");
  CHECK_COND(e_vg_m < tol, label + " val_grad metric grad_r");
}

void verify_fp32_projection_replay(CudaContext& ctx, const SystemSpec& sys, NodusFormerConfig cfg) {
  // Isolate projection arithmetic from the FP32 atomic gradient sums in both Jastrows.
  cfg.use_neural_pair_jastrow = false;
  cfg.jastrow = JastrowKind::kNone;
  NodusFormerWavefunction cpu_wf(sys, cfg, 42);
  GpuNodusFormer<float> wf(ctx, cpu_wf);
  constexpr std::size_t batch = 7;
  constexpr std::size_t cap = 3;
  wf.set_chunk_sizes(0, cap, 0);
  const auto dim = sys.coord_dim();
  const auto walkers = cast_vec<float>(make_walkers(sys, batch, 2026));
  DeviceBuffer<float> positions(walkers.size()), result(batch * (dim + 3));
  positions.upload(walkers.data(), walkers.size(), ctx.stream());
  auto evaluate = [&] {
    float* out = result.data();
    wf.eval_jet_batch(ctx, batch, positions.data(), out, out + batch, out + 2 * batch,
                      out + (dim + 2) * batch);
  };
  auto read = [&] {
    std::vector<float> values(result.size());
    result.download(values.data(), values.size(), ctx.stream());
    ctx.synchronize();
    CHECK_COND(std::all_of(values.begin(), values.end(), [](float x) { return std::isfinite(x); }),
               "40e FP32 projected Jet must be finite");
    return values;
  };
  evaluate();  // Calibrate the workspace before capturing the 3 + 3 + 1 layout.
  ctx.synchronize();
  CHECK_COND(wf.last_chunk_sizes()[1] == cap, "40e FP32 Jet chunk cap");

  cudaGraph_t graph;
  cudaGraphExec_t exec;
  FERMINET_CUDA_CHECK(cudaStreamBeginCapture(ctx.stream(), cudaStreamCaptureModeThreadLocal));
  evaluate();  // Stream capture selects the original singleton contractions.
  FERMINET_CUDA_CHECK(cudaStreamEndCapture(ctx.stream(), &graph));
  FERMINET_CUDA_CHECK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
  FERMINET_CUDA_CHECK(cudaGraphDestroy(graph));
  auto compare = [&] {
    evaluate();
    auto eager = read();
    result.zero(ctx.stream());
    FERMINET_CUDA_CHECK(cudaGraphLaunch(exec, ctx.stream()));
    auto captured = read();
    CHECK_COND(std::memcmp(eager.data(), captured.data(), result.size() * sizeof(float)) == 0,
               "40e FP32 batched and captured singleton Jets must agree bitwise");
    return eager;
  };
  const auto before = compare();
  std::vector<double> params(cpu_wf.params_data(), cpu_wf.params_data() + cpu_wf.num_params());
  params[cpu_wf.layout().embed.off_w] += 0.125;
  wf.upload_params(ctx, params.data());
  const auto after = compare();
  CHECK_COND(before != after, "40e FP32 projection replay must use the updated weights");
  FERMINET_CUDA_CHECK(cudaGraphExecDestroy(exec));
}

// The batched solver must mask undefined inverse entries for a singular matrix.
void check_large_singular_slater(CudaContext& ctx) {
  SystemSpec sys;
  sys.ndim = 3;
  sys.nspins = {55, 55};
  for (int i = 0; i < 11; ++i) sys.atoms.emplace_back("Ne", 10, std::array<double, 3>{2.5 * i, 0., 0.});
  NodusFormerConfig cfg;
  cfg.determinants = 1;
  cfg.jastrow = JastrowKind::kNone;
  cfg.use_neural_pair_jastrow = false;
  NodusFormerWavefunction cpu(sys, cfg, 43);
  std::vector<double> zero_params(cpu.num_params(), 0.0);
  cpu.set_params(zero_params.data());
  GpuNodusFormer<double> gpu(ctx, cpu);
  const std::size_t d = sys.coord_dim();
  std::vector<double> coords(d);
  for (std::size_t i = 0; i < d; ++i) coords[i] = 0.037 * (i + 1);
  DeviceBuffer<double> pos(d), sign(1), log_abs(1), grad(d), lap(1);
  pos.upload(coords.data(), d, ctx.stream());
  auto check_sign_log = [&] {
    CHECK_COND(download_as_double(ctx, sign)[0] == 0.0, "singular Slater sign");
    CHECK_COND(download_as_double(ctx, log_abs)[0] == -INFINITY, "singular Slater log-abs");
  };
  gpu.eval_log_psi_batch(ctx, 1, pos.data(), sign.data(), log_abs.data());
  check_sign_log();
  gpu.eval_val_grad_batch(ctx, 1, pos.data(), sign.data(), log_abs.data(), grad.data());
  check_sign_log();
  CHECK_COND(download_as_double(ctx, grad) == std::vector<double>(d, 0.), "singular Slater gradient");
  gpu.eval_jet_batch(ctx, 1, pos.data(), sign.data(), log_abs.data(), grad.data(), lap.data());
  DeviceBuffer<double> param_grad(cpu.num_params());
  gpu.eval_param_grad_batch(ctx, 1, pos.data(), nullptr, param_grad.data());
  const auto stats = gpu.checkpoint_stats();
  CHECK_COND(stats.reused_walkers == 1 && stats.replayed_backbones == 0 &&
                 stats.refactored_matrices == 0,
             "110e singular checkpoint hit");
  CHECK_COND(download_as_double(ctx, param_grad) == std::vector<double>(cpu.num_params(), 0.0),
             "110e singular checkpoint adjoint");
  check_sign_log();
  CHECK_COND(download_as_double(ctx, grad) == std::vector<double>(d, 0.), "singular Slater Jet gradient");
  CHECK_COND(download_as_double(ctx, lap)[0] == 0.0, "singular Slater Laplacian");
}

void perturb_multiref_params(NodusFormerWavefunction& cpu_wf, std::uint64_t seed);

template <typename T>
void verify_single_electron_batch(CudaContext& ctx,
                                  const SystemSpec& sys,
                                  const NodusFormerConfig& cfg,
                                  std::size_t B,
                                  std::size_t max_groups_per_walker,
                                  std::size_t moves_per_group,
                                  double tol,
                                  const std::string& label,
                                  bool force_singular_base = false,
                                  std::size_t active_state = 0) {
  NodusFormerWavefunction cpu_wf(sys, cfg, 77);
  if (cfg.use_det_weights || cfg.envelope_sigma_min > 0.0 ||
      cfg.normalize_envelope_pi || cfg.use_en_jastrow) {
    perturb_multiref_params(cpu_wf, 777);
  }
  GpuNodusFormer<T> gpu_wf(ctx, cpu_wf);
  if (active_state > 0) gpu_wf.set_active_state(active_state);
  CHECK_COND(gpu_wf.supports_single_electron_batch(), label + " supports_single_electron_batch");

  const std::size_t ne = sys.num_electrons();
  const std::size_t D = 3 * ne;
  std::vector<double> h_R = make_walkers(sys, B, 2027);
  if (force_singular_base && B > 0 && ne >= 2) {
    // Make two same-spin electrons coincident on walker 0 so base M is strictly singular (det = 0),
    // exercising per-determinant fallback -> se_direct_flagged_slater_kernel when moved apart!
    for (std::size_t c = 0; c < 3; ++c) h_R[3 * 1 + c] = h_R[3 * 0 + c];
  }
  if constexpr (std::is_same_v<T, float>) quantize_to_fp32(h_R);
  const auto h_R_T = cast_vec<T>(h_R);

  // Build grouped single-electron moves (including sparse walkers and varying group sizes).
  core::PCG64 rng(9001 + B * 37 + ne);
  std::vector<int> h_gw, h_ge, h_gq, h_mg;
  std::vector<T> h_move_pos3;
  std::vector<T> h_R_full;
  h_gq.push_back(0);

  for (std::size_t w = 0; w < B; ++w) {
    // Skip one interior walker when B >= 4 to verify sparse active-walker indexing.
    if (!force_singular_base && B >= 4 && w == B / 2) continue;
    // When walker 0 has coincident electrons (r_0 == r_1), only moving e=0 or e=1 breaks the
    // exact det(M') == 0 singularity; other walkers (w > 0) exercise the Rank-(R+1) lemma path
    // in the same batch!
    const std::size_t n_e_grp =
        (force_singular_base && w == 0) ? 2 : std::min(ne, max_groups_per_walker);
    for (std::size_t gi = 0; gi < n_e_grp; ++gi) {
      const std::size_t e = (force_singular_base && w == 0)
                                ? gi
                                : ((gi * (ne / std::max<std::size_t>(1, n_e_grp)) + w) % ne);
      const std::size_t n_q = (gi == 0) ? moves_per_group : std::max<std::size_t>(1, moves_per_group - (gi % 3));
      const int g_id = static_cast<int>(h_gw.size());
      h_gw.push_back(static_cast<int>(w));
      h_ge.push_back(static_cast<int>(e));
      for (std::size_t m = 0; m < n_q; ++m) {
        double off[3];
        rng.fill_normal(off, 3, 0.0, 0.55);
        T pos3[3];
        for (int c = 0; c < 3; ++c) {
          pos3[c] = static_cast<T>(h_R[w * D + 3 * e + c] + off[c] + (force_singular_base ? 0.35 : 0.0));
          h_move_pos3.push_back(pos3[c]);
        }
        h_mg.push_back(g_id);
        const std::size_t row0 = h_R_full.size();
        h_R_full.insert(h_R_full.end(), h_R_T.begin() + static_cast<std::ptrdiff_t>(w * D),
                        h_R_T.begin() + static_cast<std::ptrdiff_t>((w + 1) * D));
        for (int c = 0; c < 3; ++c) h_R_full[row0 + 3 * e + c] = pos3[c];
      }
      h_gq.push_back(static_cast<int>(h_mg.size()));
    }
  }

  const std::size_t G = h_gw.size();
  const std::size_t Q = h_mg.size();
  CHECK_COND(G > 0 && Q > 0, label + " non-empty moves");

  DeviceBuffer<T> d_R_base(B * D), d_move_pos3(Q * 3), d_R_full(Q * D);
  DeviceBuffer<int> d_gw(G), d_ge(G), d_gq(G + 1), d_mg(Q);
  DeviceBuffer<T> d_s_se(Q), d_la_se(Q), d_s_ref(Q), d_la_ref(Q);
  d_R_base.upload(h_R_T.data(), B * D, ctx.stream());
  d_move_pos3.upload(h_move_pos3.data(), Q * 3, ctx.stream());
  d_R_full.upload(h_R_full.data(), Q * D, ctx.stream());
  d_gw.upload(h_gw.data(), G, ctx.stream());
  d_ge.upload(h_ge.data(), G, ctx.stream());
  d_gq.upload(h_gq.data(), G + 1, ctx.stream());
  d_mg.upload(h_mg.data(), Q, ctx.stream());

  gpu_wf.eval_single_electron_batch(ctx, B, d_R_base.data(), G, Q,
                                    d_gw.data(), d_ge.data(), d_gq.data(), d_mg.data(),
                                    d_move_pos3.data(), d_s_se.data(), d_la_se.data());
  gpu_wf.eval_log_psi_batch(ctx, Q, d_R_full.data(), d_s_ref.data(), d_la_ref.data());

  const auto s_se = download_as_double(ctx, d_s_se);
  const auto la_se = download_as_double(ctx, d_la_se);
  const auto s_ref = download_as_double(ctx, d_s_ref);
  const auto la_ref = download_as_double(ctx, d_la_ref);

  std::size_t sign_err = 0;
  double max_la_err = 0.0;
  for (std::size_t q = 0; q < Q; ++q) {
    if (s_se[q] != s_ref[q]) ++sign_err;
    if (std::isfinite(la_ref[q])) {
      if (!std::isfinite(la_se[q])) {
        max_la_err = 1.0e300;
      } else {
        const double ae = std::abs(la_se[q] - la_ref[q]);
        const double denom = std::max(1.0, std::abs(la_ref[q]));
        max_la_err = std::max(max_la_err, ae / denom);
      }
    } else {
      if (std::isfinite(la_se[q])) max_la_err = 1.0e300;
    }
  }

  std::printf("[GPU-SE %-26s] B=%2zu ne=%2zu G=%3zu Q=%4zu | sign_err=%zu log_err=%.2e\n",
              label.c_str(), B, ne, G, Q, sign_err, max_la_err);
  CHECK_COND(sign_err == 0, label + " SE sign mismatch");
  CHECK_COND(max_la_err < tol, label + " SE log_abs mismatch");
}

// =============================================================================
// Track B1 Dedicated Fast `eval_val_grad` Parity, Graph Replay & Edge-Case Suite
// =============================================================================
void verify_valgrad_fast_suite(CudaContext& ctx) {
  auto rel_err = [](const std::vector<double>& a, const std::vector<double>& b) {
    double num = 0.0, den = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
      if (!std::isfinite(a[i]) || !std::isfinite(b[i])) return std::numeric_limits<double>::infinity();
      num = std::max(num, std::abs(a[i] - b[i]));
      den = std::max(den, std::abs(b[i]));
    }
    return num / std::max(1.0, den);
  };

  // 1) Full 60e AE production architecture (exercises q8v16 head-major attn, 128-thread DGETRI,
  //    fused wk_k in lowrank_dP_r4 + cached_iso_orb_bwd, h48 NJ, kC=256/64 RMSNorm, CUDA Graphs).
  {
    SystemSpec sys;
    sys.ndim = 3;
    sys.nspins = {30, 30};
    for (int i = 0; i < 6; ++i) {
      const double ang = 2.0 * 3.14159265358979323846 * i / 6.0;
      sys.atoms.emplace_back("Ne", 10, std::array<double, 3>{2.8 * std::cos(ang), 2.8 * std::sin(ang), (i & 1) ? 0.4 : -0.4});
    }
    NodusFormerConfig cfg;
    cfg.attn_mode = "dense_q";
    cfg.determinants = 16;
    cfg.num_layers = 4;
    cfg.embed_dim = 256;
    cfg.num_heads = 4;
    cfg.heads_dim = 16;
    cfg.qk_dim = 8;
    cfg.mlp_hidden_dims = {256};
    cfg.dense_steps = {1, 3};
    cfg.use_layer_norm = true;
    cfg.lowrank_rank = 16;
    cfg.use_neural_pair_jastrow = true;
    cfg.pair_jastrow_ctx_dim = 16;
    cfg.pair_jastrow_hidden_dim = 48;
    cfg.jastrow = JastrowKind::kSimpleEE;
    cfg.feature_layer.rescale_inputs = true;

    const std::size_t B = 8;
    const std::size_t D = sys.coord_dim();
    std::mt19937_64 rng(20261209ULL);
    std::normal_distribution<double> nd(0.0, 1.2);
    std::vector<double> R_f64(B * D);
    std::vector<float> R_f32(B * D);
    for (std::size_t i = 0; i < B * D; ++i) {
      R_f64[i] = nd(rng);
      R_f32[i] = static_cast<float>(R_f64[i]);
    }

    NodusFormerWavefunction cpu_wf(sys, cfg, 77);
    GpuNodusFormer<double> wf64(ctx, cpu_wf);
    GpuNodusFormer<float> wf32(ctx, cpu_wf);

    DeviceBuffer<double> d_R64(B * D), d_s64(B), d_l64(B), d_g64(B * D), d_lap64(B);
    DeviceBuffer<double> d_s_vg64(B), d_l_vg64(B), d_g_vg64(B * D), d_g_null64(B * D);
    d_R64.upload(R_f64.data(), B * D, ctx.stream());

    wf64.eval_jet_batch(ctx, B, d_R64.data(), d_s64.data(), d_l64.data(), d_g64.data(), d_lap64.data());
    // Call 3x: calibration -> graph warmup -> graph capture & replay!
    for (int it = 0; it < 3; ++it) {
      d_g_vg64.zero(ctx.stream());
      wf64.eval_val_grad_batch(ctx, B, d_R64.data(), d_s_vg64.data(), d_l_vg64.data(), d_g_vg64.data());
    }
    const auto s_ref = download_as_double(ctx, d_s64);
    const auto l_ref = download_as_double(ctx, d_l64);
    const auto g_ref = download_as_double(ctx, d_g64);
    const auto s_vg = download_as_double(ctx, d_s_vg64);
    const auto l_vg = download_as_double(ctx, d_l_vg64);
    const auto g_vg = download_as_double(ctx, d_g_vg64);

    const double err_l64 = rel_err(l_vg, l_ref);
    const double err_g64 = rel_err(g_vg, g_ref);
    std::printf("[GPU-VG-FAST 60e-F64 ] log=%.2e grad=%.2e\n", err_l64, err_g64);
    CHECK_COND(s_vg == s_ref, "60e FP64 val_grad sign parity");
    CHECK_COND(err_l64 < 1e-11, "60e FP64 val_grad log_abs parity");
    CHECK_COND(err_g64 < 1e-9, "60e FP64 val_grad gradient parity");

    // Optional null sign/log_abs outputs must match full val_grad gradient identically.
    d_g_null64.zero(ctx.stream());
    wf64.eval_val_grad_batch(ctx, B, d_R64.data(), nullptr, nullptr, d_g_null64.data());
    const auto g_null = download_as_double(ctx, d_g_null64);
    CHECK_COND(rel_err(g_null, g_vg) < 1e-13, "60e FP64 val_grad nullptr sign/log_abs parity");

    // Weight mutation + CUDA Graph replay parity!
    std::vector<double> mutated(cpu_wf.params_data(), cpu_wf.params_data() + cpu_wf.num_params());
    mutated[cpu_wf.layout().embed.off_w] += 0.25;
    wf64.upload_params(ctx, mutated.data());
    wf64.eval_jet_batch(ctx, B, d_R64.data(), d_s64.data(), d_l64.data(), d_g64.data(), d_lap64.data());
    wf64.eval_val_grad_batch(ctx, B, d_R64.data(), d_s_vg64.data(), d_l_vg64.data(), d_g_vg64.data());
    const auto g_ref_mut = download_as_double(ctx, d_g64);
    const auto g_vg_mut = download_as_double(ctx, d_g_vg64);
    CHECK_COND(rel_err(g_vg_mut, g_vg) > 1e-4, "60e FP64 graph replay must reflect updated weights");
    CHECK_COND(rel_err(g_vg_mut, g_ref_mut) < 1e-9, "60e FP64 graph replay parity after upload_params");

    // FP32 parity vs FP64 ground truth + graph replay.
    DeviceBuffer<float> d_R32(B * D), d_s32(B), d_l32(B), d_g32(B * D);
    d_R32.upload(R_f32.data(), B * D, ctx.stream());
    for (int it = 0; it < 3; ++it) {
      d_g32.zero(ctx.stream());
      wf32.eval_val_grad_batch(ctx, B, d_R32.data(), d_s32.data(), d_l32.data(), d_g32.data());
    }
    const auto l_vg32 = download_as_double(ctx, d_l32);
    const auto g_vg32 = download_as_double(ctx, d_g32);
    const double err_l32 = rel_err(l_vg32, l_ref);
    const double err_g32 = rel_err(g_vg32, g_ref);
    std::printf("[GPU-VG-FAST 60e-F32 ] log=%.2e grad=%.2e\n", err_l32, err_g32);
    CHECK_COND(err_l32 < 1e-4, "60e FP32 val_grad log_abs parity vs FP64");
    CHECK_COND(err_g32 < 2e-2, "60e FP32 val_grad gradient parity vs FP64");

    // Singular 60e recovery inside 128-thread DGETRI + fused wk_k path (zero NaNs!).
    std::vector<double> zeros(cpu_wf.num_params(), 0.0);
    wf64.upload_params(ctx, zeros.data());
    wf64.eval_val_grad_batch(ctx, 2, d_R64.data(), d_s_vg64.data(), d_l_vg64.data(), d_g_vg64.data());
    const auto s_sing = download_as_double(ctx, d_s_vg64);
    const auto l_sing = download_as_double(ctx, d_l_vg64);
    const auto g_sing = download_as_double(ctx, d_g_vg64);
    CHECK_COND(s_sing[0] == 0.0 && s_sing[1] == 0.0, "60e singular DGETRI sign == 0");
    CHECK_COND(l_sing[0] == -INFINITY && l_sing[1] == -INFINITY, "60e singular DGETRI log_abs == -inf");
    bool all_zero = true;
    for (std::size_t i = 0; i < 2 * D; ++i) {
      if (g_sing[i] != 0.0) all_zero = false;
    }
    CHECK_COND(all_zero, "60e singular DGETRI gradient == 0");
  }

  // 2) Excited-state (state=1 of 2), bias_orbitals=true, no LayerNorm, no NJ on ne=40 (DGETRI + wk_k).
  {
    SystemSpec sys;
    sys.ndim = 3;
    sys.nspins = {20, 20};
    sys.atoms = {Atom("Ca", 20, {0.0, 0.0, -1.8}), Atom("Ca", 20, {0.0, 0.0, +1.8})};
    NodusFormerConfig cfg;
    cfg.states = 2;
    cfg.state_scale = {0.0, 0.35};
    cfg.determinants = 4;
    cfg.num_layers = 2;
    cfg.embed_dim = 64;
    cfg.num_heads = 4;
    cfg.heads_dim = 16;
    cfg.qk_dim = 8;
    cfg.mlp_hidden_dims = {64};
    cfg.dense_steps = {1};
    cfg.use_layer_norm = false;
    cfg.bias_orbitals = true;
    cfg.lowrank_rank = 8;
    cfg.use_neural_pair_jastrow = false;
    cfg.jastrow = JastrowKind::kNone;
    cfg.feature_layer.rescale_inputs = false;

    const std::size_t B = 4;
    const std::size_t D = sys.coord_dim();
    std::mt19937_64 rng(998877ULL);
    std::normal_distribution<double> nd(0.0, 1.3);
    std::vector<double> R(B * D);
    for (auto& v : R) v = nd(rng);

    NodusFormerWavefunction cpu_wf(sys, cfg, 91);
    GpuNodusFormer<double> wf(ctx, cpu_wf);
    wf.set_active_state(1);

    DeviceBuffer<double> d_R(B * D), d_s(B), d_l(B), d_g(B * D), d_lap(B);
    DeviceBuffer<double> d_sv(B), d_lv(B), d_gv(B * D);
    d_R.upload(R.data(), B * D, ctx.stream());
    wf.eval_jet_batch(ctx, B, d_R.data(), d_s.data(), d_l.data(), d_g.data(), d_lap.data());
    wf.eval_val_grad_batch(ctx, B, d_R.data(), d_sv.data(), d_lv.data(), d_gv.data());
    wf.eval_val_grad_batch(ctx, B, d_R.data(), d_sv.data(), d_lv.data(), d_gv.data());
    const double el = rel_err(download_as_double(ctx, d_lv), download_as_double(ctx, d_l));
    const double eg = rel_err(download_as_double(ctx, d_gv), download_as_double(ctx, d_g));
    std::printf("[GPU-VG-FAST 40e-S1  ] log=%.2e grad=%.2e\n", el, eg);
    CHECK_COND(download_as_double(ctx, d_sv) == download_as_double(ctx, d_s), "40e state=1 sign parity");
    CHECK_COND(el < 1e-11, "40e state=1 log_abs parity");
    CHECK_COND(eg < 1e-10, "40e state=1 gradient parity");
  }

  // 3) Stage 1 regression: diagonal envelope + simple_ee + NJ + non-power-of-2 embed_dim=48 val_grad parity.
  {
    SystemSpec c2h4;
    c2h4.ndim = 3;
    c2h4.nspins = {8, 8};
    c2h4.atoms = {
        Atom("C", 6, {0.0, 0.0, -1.26}),
        Atom("C", 6, {0.0, 0.0, +1.26}),
        Atom("H", 1, {0.0, +1.75, -2.32}),
        Atom("H", 1, {0.0, -1.75, -2.32}),
        Atom("H", 1, {0.0, +1.75, +2.32}),
        Atom("H", 1, {0.0, -1.75, +2.32}),
    };
    NodusFormerConfig cfg;
    cfg.determinants = 4;
    cfg.num_layers = 4;
    cfg.embed_dim = 48;  // exercises strided RMSNorm warp kernel (C != 64, 128, 256)
    cfg.num_heads = 4;
    cfg.heads_dim = 8;
    cfg.qk_dim = 4;
    cfg.mlp_hidden_dims = {48};
    cfg.dense_steps = {1, 3};
    cfg.use_layer_norm = true;
    cfg.lowrank_rank = 4;
    cfg.envelope.kind = EnvelopeKind::kDiagonal;
    cfg.jastrow = JastrowKind::kSimpleEE;
    cfg.use_neural_pair_jastrow = true;
    cfg.pair_jastrow_ctx_dim = 8;
    cfg.pair_jastrow_hidden_dim = 16;
    cfg.feature_layer.rescale_inputs = true;

    const std::size_t B = 4;
    const std::size_t D = c2h4.coord_dim();
    std::vector<double> R = make_walkers(c2h4, B, 20260401ULL);
    NodusFormerWavefunction cpu_wf(c2h4, cfg, 113);
    GpuNodusFormer<double> wf64(ctx, cpu_wf);
    GpuNodusFormer<float> wf32(ctx, cpu_wf);

    const std::size_t ne = c2h4.num_electrons();
    core::Arena arena(64 * 1024 * 1024);
    std::vector<double> s_cpu(B), l_cpu(B), g_cpu(B * D);
    for (std::size_t b = 0; b < B; ++b) {
      core::ConstMatrixView Rb(R.data() + b * D, ne, 3);
      const JetEvalResult jr = cpu_wf.eval_jet(Rb, g_cpu.data() + b * D, nullptr, arena);
      s_cpu[b] = jr.psi.sign_or_phase;
      l_cpu[b] = jr.psi.log_abs;
    }

    DeviceBuffer<double> d_R64(B * D), d_s64(B), d_l64(B), d_g64(B * D);
    d_R64.upload(R.data(), B * D, ctx.stream());
    wf64.eval_val_grad_batch(ctx, B, d_R64.data(), d_s64.data(), d_l64.data(), d_g64.data());
    const auto s_gpu64 = download_as_double(ctx, d_s64);
    const auto l_gpu64 = download_as_double(ctx, d_l64);
    const auto g_gpu64 = download_as_double(ctx, d_g64);
    const double err_l64 = rel_err(l_gpu64, l_cpu);
    const double err_g64 = rel_err(g_gpu64, g_cpu);
    std::printf("[GPU-VG-DIAG C2H4-F64] log=%.2e grad=%.2e\n", err_l64, err_g64);
    CHECK_COND(s_gpu64 == s_cpu, "C2H4 diagonal env + simple_ee + NJ FP64 sign parity");
    CHECK_COND(err_l64 < 1e-11, "C2H4 diagonal env + simple_ee + NJ FP64 log_abs parity");
    CHECK_COND(err_g64 < 1e-9, "C2H4 diagonal env + simple_ee + NJ FP64 grad parity");

    std::vector<double> R_q = R;
    quantize_to_fp32(R_q);
    const auto R_f32 = cast_vec<float>(R_q);
    DeviceBuffer<float> d_R32(B * D), d_s32(B), d_l32(B), d_g32(B * D);
    d_R32.upload(R_f32.data(), B * D, ctx.stream());
    wf32.eval_val_grad_batch(ctx, B, d_R32.data(), d_s32.data(), d_l32.data(), d_g32.data());
    const double err_l32 = rel_err(download_as_double(ctx, d_l32), l_cpu);
    const double err_g32 = rel_err(download_as_double(ctx, d_g32), g_cpu);
    std::printf("[GPU-VG-DIAG C2H4-F32] log=%.2e grad=%.2e\n", err_l32, err_g32);
    CHECK_COND(err_l32 < 1e-4, "C2H4 diagonal env + simple_ee + NJ FP32 log_abs parity");
    CHECK_COND(err_g32 < 1e-2, "C2H4 diagonal env + simple_ee + NJ FP32 grad parity");
  }

  // 4) Stage 1 regression: ne=128 & ne=340 FP64 k=16 rank=16 Jet SMEM gating (T4/L4 safe).
  for (std::size_t ne_big : {std::size_t{128}, std::size_t{340}}) {
    SystemSpec sys;
    sys.ndim = 3;
    sys.nspins = {static_cast<int>(ne_big / 2), static_cast<int>(ne_big - ne_big / 2)};
    const std::size_t na_big = (ne_big + 9) / 10;
    for (std::size_t a = 0; a < na_big; ++a) {
      sys.atoms.emplace_back("Ne", 10, std::array<double, 3>{2.8 * static_cast<double>(a), 0.0, 0.0});
    }
    NodusFormerConfig cfg;
    cfg.determinants = 16;
    cfg.num_layers = (ne_big <= 128) ? 2 : 1;
    cfg.embed_dim = 16;
    cfg.num_heads = 2;
    cfg.heads_dim = 8;
    cfg.qk_dim = 4;
    cfg.mlp_hidden_dims = {16};
    cfg.dense_steps = (ne_big <= 128) ? std::vector<std::size_t>{1} : std::vector<std::size_t>{};
    cfg.use_layer_norm = true;
    cfg.lowrank_rank = 16;
    cfg.use_neural_pair_jastrow = false;
    cfg.jastrow = JastrowKind::kNone;

    const std::size_t B = 1;
    const std::size_t D = sys.coord_dim();
    std::vector<double> R = make_walkers(sys, B, 20260402ULL + ne_big);
    NodusFormerWavefunction cpu_wf(sys, cfg, 127);
    // Randomize isotropic envelope pi/sigma so the ne_big x ne_big Slater matrices are full-rank
    // and well-conditioned (default uniform pi=sigma=1 caps rank at 2*embed_dim + lowrank_rank).
    {
      std::vector<double> params(cpu_wf.params_data(), cpu_wf.params_data() + cpu_wf.num_params());
      std::mt19937_64 prng(20260403ULL + ne_big);
      std::uniform_real_distribution<double> u_pi(-1.5, 1.5);
      std::uniform_real_distribution<double> u_sig(0.5, 1.8);
      for (const auto& blk : cpu_wf.param_blocks()) {
        if (blk.name.rfind("envelope_", 0) != 0) continue;
        const bool is_sigma = (blk.name.size() >= 6 &&
                               blk.name.compare(blk.name.size() - 6, 6, "/sigma") == 0);
        for (std::size_t i = 0; i < blk.size; ++i) {
          params[blk.offset + i] = is_sigma ? u_sig(prng) : u_pi(prng);
        }
      }
      cpu_wf.set_params(params.data());
    }
    GpuNodusFormer<double> wf64(ctx, cpu_wf);

    DeviceBuffer<double> d_R(B * D), d_s(B), d_l(B), d_g(B * D), d_lap(B);
    DeviceBuffer<double> d_sv(B), d_lv(B), d_gv(B * D);
    d_R.upload(R.data(), B * D, ctx.stream());
    wf64.eval_jet_batch(ctx, B, d_R.data(), d_s.data(), d_l.data(), d_g.data(), d_lap.data());
    wf64.eval_val_grad_batch(ctx, B, d_R.data(), d_sv.data(), d_lv.data(), d_gv.data());

    const auto s_jet = download_as_double(ctx, d_s);
    const auto l_jet = download_as_double(ctx, d_l);
    const auto g_jet = download_as_double(ctx, d_g);
    const auto lap_jet = download_as_double(ctx, d_lap);
    const auto s_vg = download_as_double(ctx, d_sv);
    const auto l_vg = download_as_double(ctx, d_lv);
    const auto g_vg = download_as_double(ctx, d_gv);
    const double el = rel_err(l_jet, l_vg);
    const double eg = rel_err(g_jet, g_vg);
    std::printf("[GPU-JET-BIG ne=%3zu ] log=%.2e grad=%.2e lap=%.3e\n", ne_big, el, eg, lap_jet[0]);
    CHECK_COND(std::isfinite(l_jet[0]) && std::isfinite(lap_jet[0]),
               "ne=" + std::to_string(ne_big) + " FP64 k=16 r=16 Jet finite");
    CHECK_COND(s_jet == s_vg, "ne=" + std::to_string(ne_big) + " FP64 k=16 r=16 Jet sign parity");
    CHECK_COND(el < 1e-9, "ne=" + std::to_string(ne_big) + " FP64 k=16 r=16 Jet log_abs parity");
    CHECK_COND(eg < 1e-8, "ne=" + std::to_string(ne_big) + " FP64 k=16 r=16 Jet grad parity");
  }
}

// =============================================================================
// Stage 3b Lean JetTape Reuse Suite (HM/TM/SpinEC/FusedOlr, Tiled, noLN, Cross-Stream)
// =============================================================================
template <typename T>
void verify_checkpoint_case(CudaContext& ctx,
                            const SystemSpec& sys,
                            const NodusFormerConfig& cfg,
                            std::size_t B,
                            double tol,
                            const std::string& label,
                            std::size_t chunk_jet = 0,
                            std::size_t chunk_vjp = 0) {
  NodusFormerWavefunction cpu_wf(sys, cfg, 137);
  const std::size_t P = cpu_wf.num_params();
  if constexpr (std::is_same_v<T, float>) {
    std::vector<double> p(cpu_wf.params_data(), cpu_wf.params_data() + P);
    quantize_to_fp32(p);
    cpu_wf.set_params(p.data());
  }
  GpuNodusFormer<T> wf(ctx, cpu_wf);
  GpuNodusFormer<T> ref_wf(ctx, cpu_wf);
  if (chunk_jet > 0 || chunk_vjp > 0) {
    wf.set_chunk_sizes(0, chunk_jet, chunk_vjp);
  }

  const std::size_t D = sys.coord_dim();
  std::vector<double> h_R = make_walkers(sys, B, 20261210ULL + B);
  std::vector<double> h_w(B);
  for (std::size_t b = 0; b < B; ++b) {
    h_w[b] = (b % 2 ? -0.6 : 0.85) / static_cast<double>(b + 1);
  }
  if constexpr (std::is_same_v<T, float>) {
    quantize_to_fp32(h_R);
    quantize_to_fp32(h_w);
  }
  const auto h_R_T = cast_vec<T>(h_R);
  const auto h_w_T = cast_vec<T>(h_w);
  DeviceBuffer<T> d_R(B * D), d_w(B), d_lap(B);
  DeviceBuffer<T> d_grad(P), d_ref_grad(P), d_O(B * P), d_ref_O(B * P);
  DeviceBuffer<T> d_sign(B), d_log(B), d_ref_sign(B), d_ref_log(B);
  d_R.upload(h_R_T.data(), B * D, ctx.stream());
  d_w.upload(h_w_T.data(), B, ctx.stream());

  // 1) Uncached reference vs Step-1 cached JetTape reuse (with null d_log_abs on Jet).
  DeviceKfacStats<T> ref_kfac, cached_kfac;
  ref_wf.eval_param_grad_batch(ctx, B, d_R.data(), d_w.data(), d_ref_grad.data(),
                               d_ref_O.matrix_view(B, P), &ref_kfac, d_ref_sign.data(),
                               d_ref_log.data());
  wf.eval_jet_batch(ctx, B, d_R.data(), nullptr, nullptr, nullptr, d_lap.data());
  wf.eval_param_grad_batch(ctx, B, d_R.data(), d_w.data(), d_grad.data(), d_O.matrix_view(B, P),
                           &cached_kfac, d_sign.data(), d_log.data());
  const auto s1 = wf.checkpoint_stats();

  const auto got_s = download_as_double(ctx, d_sign);
  const auto ref_s = download_as_double(ctx, d_ref_sign);
  const auto got_l = download_as_double(ctx, d_log);
  const auto ref_l = download_as_double(ctx, d_ref_log);
  const auto got_g = download_as_double(ctx, d_grad);
  const auto ref_g = download_as_double(ctx, d_ref_grad);
  const auto got_O = download_as_double(ctx, d_O);
  const auto ref_O = download_as_double(ctx, d_ref_O);

  const double e_log = max_rel_or_abs_diff(got_l.data(), ref_l.data(), B);
  const double e_grad = max_rel_or_abs_diff(got_g.data(), ref_g.data(), P);
  const double e_O = max_rel_or_abs_diff(got_O.data(), ref_O.data(), B * P);
  double e_kfac = 0.0;
  for (std::size_t bi = 0; bi < ref_kfac.num_blocks(); ++bi) {
    for (std::size_t sub = 0; sub < ref_kfac[bi].kron.size(); ++sub) {
      const auto gA = download_as_double(ctx, cached_kfac[bi].kron[sub].d_A);
      const auto rA = download_as_double(ctx, ref_kfac[bi].kron[sub].d_A);
      const auto gG = download_as_double(ctx, cached_kfac[bi].kron[sub].d_G);
      const auto rG = download_as_double(ctx, ref_kfac[bi].kron[sub].d_G);
      e_kfac = std::max(e_kfac, max_rel_or_abs_diff(gA.data(), rA.data(), gA.size()));
      e_kfac = std::max(e_kfac, max_rel_or_abs_diff(gG.data(), rG.data(), gG.size()));
    }
    if (!ref_kfac[bi].d_diag.empty()) {
      const auto gd = download_as_double(ctx, cached_kfac[bi].d_diag);
      const auto rd = download_as_double(ctx, ref_kfac[bi].d_diag);
      e_kfac = std::max(e_kfac, max_rel_or_abs_diff(gd.data(), rd.data(), gd.size()));
    }
  }

  // 2) Step-2 consecutive reuse (exercises `avail = free_vram + tape.reusable_bytes()`).
  std::vector<double> h_R2 = h_R;
  for (std::size_t i = 0; i < h_R2.size(); ++i) h_R2[i] += 0.07 * std::sin(0.3 * i + 1.0);
  if constexpr (std::is_same_v<T, float>) quantize_to_fp32(h_R2);
  const auto h_R2_T = cast_vec<T>(h_R2);
  d_R.upload(h_R2_T.data(), B * D, ctx.stream());
  wf.eval_jet_batch(ctx, B, d_R.data(), nullptr, nullptr, nullptr, d_lap.data());
  wf.eval_param_grad_batch(ctx, B, d_R.data(), d_w.data(), d_grad.data());
  ref_wf.eval_param_grad_batch(ctx, B, d_R.data(), d_w.data(), d_ref_grad.data());
  const auto s2 = wf.checkpoint_stats();
  const auto got_g2 = download_as_double(ctx, d_grad);
  const auto ref_g2 = download_as_double(ctx, d_ref_grad);
  const double e_step2 = max_rel_or_abs_diff(got_g2.data(), ref_g2.data(), P);

  std::printf(
      "[JetTape %-24s] reused=%zu replay=%zu LU=%zu | log=%.2e grad=%.2e O=%.2e kfac=%.2e s2=%.2e\n",
      label.c_str(), s2.reused_walkers, s2.replayed_backbones, s2.refactored_matrices, e_log,
      e_grad, e_O, e_kfac, e_step2);
  CHECK_COND(s1.reused_walkers == B && s1.replayed_backbones == 0 && s1.refactored_matrices == 0,
             label + " step-1 checkpoint hit");
  CHECK_COND(s2.reused_walkers == 2 * B && s2.replayed_backbones == 0 &&
                 s2.refactored_matrices == 0,
             label + " step-2 consecutive checkpoint hit");
  CHECK_COND(got_s == ref_s, label + " checkpoint sign parity");
  CHECK_COND(e_log < tol, label + " checkpoint log_abs parity");
  CHECK_COND(e_grad < tol, label + " checkpoint grad parity");
  CHECK_COND(e_O < tol, label + " checkpoint spring_O parity");
  CHECK_COND(e_kfac < tol, label + " checkpoint KFAC parity");
  CHECK_COND(e_step2 < tol, label + " step-2 checkpoint grad parity");
}

void verify_checkpoint_reuse_suite(CudaContext& ctx) {
  // a) 60e AE production config (HM FP32 + fused_olr_traces + spin_ec + tm_r16_slater + DGETRI).
  {
    SystemSpec sys;
    sys.ndim = 3;
    sys.nspins = {30, 30};
    for (int i = 0; i < 6; ++i) {
      const double ang = 2.0 * 3.14159265358979323846 * i / 6.0;
      sys.atoms.emplace_back("Ne", 10,
                             std::array<double, 3>{2.8 * std::cos(ang), 2.8 * std::sin(ang),
                                                   (i & 1) ? 0.4 : -0.4});
    }
    NodusFormerConfig cfg;
    cfg.attn_mode = "dense_q";
    cfg.determinants = 16;
    cfg.num_layers = 4;
    cfg.embed_dim = 256;
    cfg.num_heads = 4;
    cfg.heads_dim = 16;
    cfg.qk_dim = 8;
    cfg.mlp_hidden_dims = {256};
    cfg.dense_steps = {1, 3};
    cfg.use_layer_norm = true;
    cfg.lowrank_rank = 16;
    cfg.use_neural_pair_jastrow = true;
    cfg.pair_jastrow_ctx_dim = 16;
    cfg.pair_jastrow_hidden_dim = 48;
    cfg.jastrow = JastrowKind::kSimpleEE;
    cfg.feature_layer.rescale_inputs = true;

    verify_checkpoint_case<float>(ctx, sys, cfg, 4, 1e-2, "60e-AE-HM-F32");
    verify_checkpoint_case<double>(ctx, sys, cfg, 2, 1e-9, "60e-AE-TM-F64");

    // b) 60e AE FP32 without LayerNorm (`rmsnorm_qproj_jet_hm_c64<false>` + `fused_dense_waa<false>`).
    NodusFormerConfig cfg_noln = cfg;
    cfg_noln.use_layer_norm = false;
    cfg_noln.bias_orbitals = true;
    cfg_noln.determinants = 4;
    verify_checkpoint_case<float>(ctx, sys, cfg_noln, 4, 1e-2, "60e-AE-HM-noLN-F32");
  }

  // c) C2H4 16e FP32 with d_a=64, rank=16 & mismatched Jet/VJP chunks (`TM c64` + `ne<=32` warp LU).
  {
    SystemSpec c2h4;
    c2h4.ndim = 3;
    c2h4.nspins = {8, 8};
    c2h4.atoms = {
        Atom("C", 6, {0.0, 0.0, -1.26}), Atom("C", 6, {0.0, 0.0, +1.26}),
        Atom("H", 1, {0.0, +1.75, -2.32}), Atom("H", 1, {0.0, -1.75, -2.32}),
        Atom("H", 1, {0.0, +1.75, +2.32}), Atom("H", 1, {0.0, -1.75, +2.32}),
    };
    NodusFormerConfig cfg;
    cfg.attn_mode = "dense_q";
    cfg.determinants = 4;
    cfg.num_layers = 4;
    cfg.embed_dim = 64;
    cfg.num_heads = 4;
    cfg.heads_dim = 16;
    cfg.qk_dim = 8;
    cfg.mlp_hidden_dims = {64};
    cfg.dense_steps = {1, 3};
    cfg.use_layer_norm = true;
    cfg.lowrank_rank = 16;
    cfg.use_neural_pair_jastrow = true;
    cfg.pair_jastrow_ctx_dim = 16;
    cfg.pair_jastrow_hidden_dim = 48;
    cfg.jastrow = JastrowKind::kSimpleEE;
    cfg.feature_layer.rescale_inputs = true;

    verify_checkpoint_case<float>(ctx, c2h4, cfg, 6, 5e-3, "C2H4-16e-TMc64-F32", 4, 3);
    verify_checkpoint_case<double>(ctx, c2h4, cfg, 6, 1e-10, "C2H4-16e-TM-F64", 4, 3);

    // f) API invalidation (`upload_params`, `set_spins`, `set_state_scale`) + cross-stream reuse.
    NodusFormerWavefunction cpu_wf(c2h4, cfg, 151);
    GpuNodusFormer<double> wf(ctx, cpu_wf);
    const std::size_t B = 4;
    const std::size_t D = c2h4.coord_dim();
    const std::size_t P = cpu_wf.num_params();
    const auto h_R = make_walkers(c2h4, B, 20261211ULL);
    DeviceBuffer<double> d_R(B * D), d_lap(B), d_grad(P), d_ref(P);
    d_R.upload(h_R.data(), B * D, ctx.stream());

    auto expect_miss = [&](const std::string& reason) {
      const auto b = wf.checkpoint_stats();
      wf.eval_param_grad_batch(ctx, B, d_R.data(), nullptr, d_grad.data());
      const auto a = wf.checkpoint_stats();
      CHECK_COND(a.reused_walkers == b.reused_walkers &&
                     a.replayed_backbones - b.replayed_backbones == B &&
                     a.refactored_matrices - b.refactored_matrices == B * cfg.determinants,
                 "JetTape invalidation: " + reason);
    };

    // upload_params invalidates tape
    wf.eval_jet_batch(ctx, B, d_R.data(), nullptr, nullptr, nullptr, d_lap.data());
    std::vector<double> p2(cpu_wf.params_data(), cpu_wf.params_data() + P);
    p2[0] += 0.05;
    wf.upload_params(ctx, p2.data());
    expect_miss("upload_params");

    // set_spins invalidates tape
    wf.eval_jet_batch(ctx, B, d_R.data(), nullptr, nullptr, nullptr, d_lap.data());
    std::vector<double> spins(c2h4.num_electrons(), 1.0);
    for (std::size_t i = 8; i < spins.size(); ++i) spins[i] = -1.0;
    wf.set_spins(ctx, spins);
    expect_miss("set_spins");

    // set_state_scale invalidates tape
    wf.eval_jet_batch(ctx, B, d_R.data(), nullptr, nullptr, nullptr, d_lap.data());
    wf.set_state_scale({0.25});
    expect_miss("set_state_scale");

    // Cross-stream reuse (record on ctx stream 1, consume on ctx2 stream 2)
    CudaContext ctx2(ctx.device_id(), 64ULL * 1024ULL * 1024ULL, ctx.matmul_precision());
    wf.eval_jet_batch(ctx, B, d_R.data(), nullptr, nullptr, nullptr, d_lap.data());
    const auto cs_before = wf.checkpoint_stats();
    wf.eval_param_grad_batch(ctx2, B, d_R.data(), nullptr, d_grad.data());
    const auto cs_after = wf.checkpoint_stats();
    const auto got_cs = download_as_double(ctx2, d_grad);
    GpuNodusFormer<double> ref_wf(ctx2, cpu_wf);
    ref_wf.upload_params(ctx2, p2.data());
    ref_wf.set_state_scale({0.25});
    ref_wf.eval_param_grad_batch(ctx2, B, d_R.data(), nullptr, d_ref.data());
    const auto ref_cs = download_as_double(ctx2, d_ref);
    const double e_cs = max_rel_or_abs_diff(got_cs.data(), ref_cs.data(), P);
    CHECK_COND(cs_after.reused_walkers - cs_before.reused_walkers == B &&
                   cs_after.replayed_backbones == cs_before.replayed_backbones &&
                   cs_after.refactored_matrices == cs_before.refactored_matrices && e_cs < 1e-10,
               "JetTape cross-stream reuse parity");
    std::printf("[JetTape cross-stream    ] reused=%zu grad=%.2e\n",
                cs_after.reused_walkers - cs_before.reused_walkers, e_cs);
  }

  // d) 68e FP32 with k_tot=9 (`K_tile=8` -> tiled `k_len < k_tot` 8+1 in `use_tm_r16_slater`).
  {
    SystemSpec sys68;
    sys68.ndim = 3;
    sys68.nspins = {34, 34};
    for (int i = 0; i < 7; ++i) {
      const double ang = 2.0 * 3.14159265358979323846 * i / 7.0;
      sys68.atoms.emplace_back("Ne", 10, std::array<double, 3>{3.2 * std::cos(ang), 3.2 * std::sin(ang), 0.0});
    }
    NodusFormerConfig cfg;
    cfg.determinants = 9;
    cfg.num_layers = 2;
    cfg.embed_dim = 64;
    cfg.num_heads = 4;
    cfg.heads_dim = 16;
    cfg.qk_dim = 8;
    cfg.mlp_hidden_dims = {64};
    cfg.dense_steps = {1};
    cfg.use_layer_norm = true;
    cfg.lowrank_rank = 16;
    cfg.use_neural_pair_jastrow = true;
    cfg.pair_jastrow_ctx_dim = 16;
    cfg.pair_jastrow_hidden_dim = 48;
    cfg.jastrow = JastrowKind::kSimpleEE;
    cfg.feature_layer.rescale_inputs = true;
    verify_checkpoint_case<float>(ctx, sys68, cfg, 2, 1e-2, "68e-k9-tiled-F32");
  }

  // e) 20e `noLN + noDense + kNone + noNJ + bias_orbitals` (direct `saved_out0` on L0 TM).
  {
    SystemSpec m20;
    m20.ndim = 3;
    m20.nspins = {10, 10};
    for (int a = 0; a < 5; ++a) {
      const double ang = 2.0 * 3.14159265358979323846 * a / 5.0;
      m20.atoms.emplace_back("C", 4, std::array<double, 3>{2.8 * std::cos(ang), 2.8 * std::sin(ang), 0.0});
    }
    NodusFormerConfig cfg;
    cfg.determinants = 4;
    cfg.num_layers = 2;
    cfg.embed_dim = 64;
    cfg.num_heads = 4;
    cfg.heads_dim = 16;
    cfg.qk_dim = 8;
    cfg.mlp_hidden_dims = {64};
    cfg.dense_steps = {};
    cfg.use_layer_norm = false;
    cfg.bias_orbitals = true;
    cfg.lowrank_rank = 8;
    cfg.use_neural_pair_jastrow = false;
    cfg.jastrow = JastrowKind::kNone;
    cfg.feature_layer.rescale_inputs = false;
    verify_checkpoint_case<float>(ctx, m20, cfg, 4, 5e-3, "20e-noLN-noDense-F32");
    verify_checkpoint_case<double>(ctx, m20, cfg, 4, 1e-10, "20e-noLN-noDense-F64");
  }
}

// =============================================================================
// 11) Multi-Reference Sparse-Laplacian NodusFormer Upgrade Suite:
//     - attn_mode: "dense_v", "hybrid", "dense_q"
//     - use_attn_out_proj (W_o on L0 & dense steps)
//     - use_det_weights (non-zero weights, shift-gauge invariance, multi-state, JetTape VJP)
//     - envelope_sigma_min > 0 (negative raw sigma, kIsotropic + kBottleneck, graph mutation, KFAC)
//     - cyclic multi-det SCF orbital-MSE pretraining (kdet_scf > 1)
//     - wide O3 (24e, d_a=256, H=4, hd=64, dense=(1,2,3), R=16 & R=24) TC-256 + FuseOlr + W_qa_next
// =============================================================================
double compute_coulomb_potential(const SystemSpec& sys, const double* r_ne_x_3) {
  const std::size_t ne = sys.num_electrons();
  const std::size_t na = sys.num_atoms();
  double v = 0.0;
  for (std::size_t i = 0; i < ne; ++i) {
    for (std::size_t j = i + 1; j < ne; ++j) {
      const double dx = r_ne_x_3[3 * i + 0] - r_ne_x_3[3 * j + 0];
      const double dy = r_ne_x_3[3 * i + 1] - r_ne_x_3[3 * j + 1];
      const double dz = r_ne_x_3[3 * i + 2] - r_ne_x_3[3 * j + 2];
      v += 1.0 / std::sqrt(dx * dx + dy * dy + dz * dz + 1e-30);
    }
    for (std::size_t a = 0; a < na; ++a) {
      const double dx = r_ne_x_3[3 * i + 0] - sys.atoms[a].coords[0];
      const double dy = r_ne_x_3[3 * i + 1] - sys.atoms[a].coords[1];
      const double dz = r_ne_x_3[3 * i + 2] - sys.atoms[a].coords[2];
      v -= sys.atoms[a].charge / std::sqrt(dx * dx + dy * dy + dz * dz + 1e-30);
    }
  }
  for (std::size_t a = 0; a < na; ++a) {
    for (std::size_t b = a + 1; b < na; ++b) {
      const double dx = sys.atoms[a].coords[0] - sys.atoms[b].coords[0];
      const double dy = sys.atoms[a].coords[1] - sys.atoms[b].coords[1];
      const double dz = sys.atoms[a].coords[2] - sys.atoms[b].coords[2];
      v += (sys.atoms[a].charge * sys.atoms[b].charge) /
           std::sqrt(dx * dx + dy * dy + dz * dz + 1e-30);
    }
  }
  return v;
}

void perturb_multiref_params(NodusFormerWavefunction& cpu_wf, std::uint64_t seed) {
  const std::size_t P = cpu_wf.num_params();
  std::vector<double> params(cpu_wf.params_data(), cpu_wf.params_data() + P);
  const auto& lay = cpu_wf.layout();
  const auto& cfg = cpu_wf.config();
  const auto& blocks = cpu_wf.param_blocks();
  core::PCG64 rng(seed);
  bool changed = false;

  if (lay.has_det_weights) {
    // Non-zero mean & spread to strictly test zero-mean centering and non-uniform determinant weights
    const std::size_t k_tot = blocks[lay.blk_det_log_weights].size;
    for (std::size_t k = 0; k < k_tot; ++k) {
      double g = 0.0;
      rng.fill_normal(&g, 1, 0.35, 0.6);
      params[lay.off_det_log_weights + k] = g;
    }
    changed = true;
  }
  if (cfg.envelope_sigma_min > 0.0) {
    // Include strongly negative, near-floor, and positive raw sigma values!
    auto fill_sigma_spec = [&](const EnvelopeSpec& spec) {
      if (spec.cfg.kind != EnvelopeKind::kIsotropic && spec.cfg.kind != EnvelopeKind::kBottleneck) {
        return;
      }
      for (const auto& cm : spec.channels) {
        if (cm.blk_sigma >= blocks.size()) continue;
        const auto& b = blocks[cm.blk_sigma];
        for (std::size_t i = 0; i < b.size; ++i) {
          const int mod = static_cast<int>(i % 4);
          if (mod == 0) params[b.offset + i] = -0.65 - 0.1 * static_cast<double>(i % 5);
          else if (mod == 1) params[b.offset + i] = -0.05;
          else if (mod == 2) params[b.offset + i] = cfg.envelope_sigma_min;
          else params[b.offset + i] = 0.45 + 0.15 * static_cast<double>(i % 7);
        }
        changed = true;
      }
    };
    fill_sigma_spec(lay.env_1e_spec);
    fill_sigma_spec(lay.env_lr_spec);
  }
  if (lay.mbj.enabled) {
    const std::size_t d_h = cfg.mb_jastrow_hidden_dim;
    for (std::size_t c = 0; c < d_h; ++c) {
      double g = 0.0;
      rng.fill_normal(&g, 1, 0.0, 0.35);
      params[lay.mbj.off_b1 + c] = g;
    }
    changed = true;
  }
  if (lay.has_en_jastrow) {
    const auto& b = blocks[lay.blk_en_jastrow];
    const std::size_t na = b.size / 2;
    for (std::size_t a = 0; a < na; ++a) {
      params[b.offset + a] = 0.45 * static_cast<double>((a % 3) + 1) * ((a & 1) ? -0.5 : 1.0);
      params[b.offset + na + a] = ((a & 1) ? -0.35 : 0.6) + 0.15 * static_cast<double>(a % 4);
    }
    changed = true;
  }
  if (cfg.normalize_envelope_pi) {
    auto fill_pi_spec = [&](const EnvelopeSpec& spec) {
      if (spec.cfg.kind != EnvelopeKind::kIsotropic && spec.cfg.kind != EnvelopeKind::kBottleneck) {
        return;
      }
      for (const auto& cm : spec.channels) {
        if (cm.blk_pi >= blocks.size()) continue;
        const auto& b = blocks[cm.blk_pi];
        for (std::size_t i = 0; i < b.size; ++i) {
          const double sgn = (i % 3 == 0) ? -1.0 : 1.0;
          params[b.offset + i] = sgn * (0.35 + 0.31 * static_cast<double>(i % 7));
        }
        changed = true;
      }
    };
    fill_pi_spec(lay.env_1e_spec);
    fill_pi_spec(lay.env_lr_spec);
  }
  if (cfg.normalize_lowrank_heads && cfg.lowrank_rank > 0) {
    const std::size_t k_tot = lay.k_tot;
    const std::size_t rank = cfg.lowrank_rank;
    const std::size_t d_a = lay.many_body_dim;
    const std::size_t N = cpu_wf.system().num_electrons();
    const std::size_t mr = k_tot * rank;
    for (std::size_t ch = 0; ch < lay.orbital_lr.size(); ++ch) {
      const auto& olr = lay.orbital_lr[ch];
      for (std::size_t k = 0; k < k_tot; ++k) {
        const double sc = 0.35 + 0.55 * static_cast<double>(k % 5) + 0.15 * static_cast<double>(ch);
        for (std::size_t i = 0; i < d_a; ++i) {
          for (std::size_t r = 0; r < rank; ++r) {
            params[olr.off_w + i * mr + k * rank + r] *= sc;
          }
        }
      }
    }
    for (std::size_t k = 0; k < k_tot; ++k) {
      const double sc = 0.45 + 0.65 * static_cast<double>((k + 2) % 4);
      for (std::size_t j = 0; j < rank * N; ++j) {
        params[lay.off_lowrank_v + k * rank * N + j] *= sc;
      }
    }
    changed = true;
  }
  if (changed) cpu_wf.set_params(params.data());
}

template <typename T>
void verify_multiref_se_cache(CudaContext& ctx, const SystemSpec& sys,
                              const NodusFormerConfig& cfg, const std::string& label,
                              std::size_t active_state = 0) {
  constexpr std::size_t B = 2, Q = 4;
  const std::size_t D = 3 * sys.num_electrons();
  NodusFormerWavefunction cpu(sys, cfg, 137);
  perturb_multiref_params(cpu, 777);
  GpuNodusFormer<T> wf(ctx, cpu);
  wf.set_active_state(active_state);
  CHECK_COND(wf.supports_single_electron_batch(), label + " SE unsupported");
  auto x = cast_vec<T>(make_walkers(sys, B, 31415));
  const int walkers[B] = {0, 1}, offsets[B + 1] = {0, 2, 4}, groups[Q] = {0, 0, 1, 1};
  DeviceBuffer<int> gw(B), ge(B), go(B + 1), mg(Q);
  gw.upload(walkers, B, ctx.stream());
  go.upload(offsets, B + 1, ctx.stream());
  mg.upload(groups, Q, ctx.stream());
  DeviceBuffer<T> base(B * D), moves(Q * 3), dense(Q * D), s(Q), l(Q), ref_s(Q), ref_l(Q);
  double worst = 0.0;
  auto check = [&](int e) {
    const int electrons[B] = {e, e + 1};
    std::vector<T> trial(Q * 3), full(Q * D);
    for (std::size_t q = 0; q < Q; ++q) {
      const auto w = groups[q];
      std::copy_n(x.data() + w * D, D, full.data() + q * D);
      for (int c = 0; c < 3; ++c) {
        auto& r = full[q * D + 3 * electrons[w] + c];
        r += T(0.08 * (q + 1) / (c + 1));
        trial[3 * q + c] = r;
      }
    }
    ge.upload(electrons, B, ctx.stream());
    moves.upload(trial.data(), trial.size(), ctx.stream());
    base.upload(x.data(), x.size(), ctx.stream());
    dense.upload(full.data(), full.size(), ctx.stream());
    wf.eval_single_electron_batch(ctx, B, base.data(), B, Q, gw.data(), ge.data(), go.data(),
                                  mg.data(), moves.data(), s.data(), l.data());
    wf.eval_log_psi_batch(ctx, Q, dense.data(), ref_s.data(), ref_l.data());
    CHECK_COND(download_as_double(ctx, s) == download_as_double(ctx, ref_s), label + " SE signs");
    const auto got = download_as_double(ctx, l), ref = download_as_double(ctx, ref_l);
    for (std::size_t q = 0; q < Q; ++q) {
      const double err = std::abs(got[q] - ref[q]) / std::max(1.0, std::abs(ref[q]));
      CHECK_COND(err < (std::is_same_v<T, float> ? 2e-4 : 1e-11), label + " SE log_abs");
      worst = std::max(worst, err);
    }
    return trial;
  };
  check(0);
  const auto trial = check(0);  // Both walkers rejected the first proposals.
  std::copy_n(trial.data() + 3, 3, x.data());  // Only walker 0 accepts proposal 1.
  check(1);
  const auto off = cpu.layout().off_det_log_weights + active_state * cfg.determinants;
  const T changed = static_cast<T>(cpu.params_data()[off] + 0.8);
  FERMINET_CUDA_CHECK(cudaMemcpyAsync(wf.d_params() + off, &changed, sizeof(T),
                                      cudaMemcpyHostToDevice, ctx.stream()));
  check(1);
  const auto st = wf.checkpoint_stats();
  std::printf("[MULTIREF-SE %s] log=%.3e rebuilt=%zu reused=%zu updated=%zu fallback=%zu\n",
              label.c_str(), worst, st.se_rebuilt_walkers, st.se_reused_walkers,
              st.se_updated_walkers, st.se_fallback_moves);
  if (std::is_same_v<T, float> && cfg.attn_mode == "dense_v" &&
      2 * cfg.lowrank_rank >= sys.num_electrons()) {
    CHECK_COND(st.se_fallback_moves == 4 * Q && st.se_rebuilt_walkers == 0,
               label + " high-rank FP32 safety fallback");
    return;
  }
  CHECK_COND(st.se_rebuilt_walkers == 2 * B && st.se_reused_walkers == 2 * B - 1 &&
                 st.se_updated_walkers == 1 && st.se_fallback_moves == 0,
             label + " SE cache transition counters");
}

template <typename T>
void verify_multiref_case(CudaContext& ctx,
                          const SystemSpec& sys,
                          const NodusFormerConfig& cfg,
                          std::size_t B,
                          double tol_val,
                          double tol_vjp,
                          const std::string& label,
                          bool test_full_vjp_kfac = true,
                          bool test_graph_mutation = false,
                          std::size_t active_state = 0) {
  NodusFormerWavefunction cpu_wf(sys, cfg, 137 + static_cast<std::uint64_t>(active_state));
  perturb_multiref_params(cpu_wf, 777 + B * 13 + active_state);
  const std::size_t P = cpu_wf.num_params();
  std::vector<double> params(cpu_wf.params_data(), cpu_wf.params_data() + P);
  const std::size_t N = sys.num_electrons();
  const std::size_t D = 3 * N;
  std::vector<double> h_R = make_walkers(sys, B, 31415 + N * 17 + active_state);
  std::vector<double> h_w(B);
  for (std::size_t b = 0; b < B; ++b) {
    h_w[b] = 0.4 * std::cos(0.37 * static_cast<double>(b) + 0.2) + 0.65;
  }
  if constexpr (std::is_same_v<T, float>) {
    quantize_to_fp32(params);
    cpu_wf.set_params(params.data());
    quantize_to_fp32(h_R);
    quantize_to_fp32(h_w);
  }

  GpuNodusFormer<T> gpu_wf(ctx, cpu_wf);
  if (active_state > 0) gpu_wf.set_active_state(active_state);

  const bool se_supported_cfg = (cfg.envelope.kind == EnvelopeKind::kIsotropic &&
                                 cfg.lowrank_rank > 0 && !cfg.use_core_rbf() &&
                                 !cfg.use_l0_residual && !cfg.use_mb_jastrow);
  if (se_supported_cfg) {
    verify_single_electron_batch<T>(ctx, sys, cfg, B, 3, 4,
        std::is_same_v<T, double> ? 1e-10 : 2e-4, label, false, active_state);
  } else if (cfg.envelope.kind != EnvelopeKind::kNull || cfg.use_core_rbf() ||
             cfg.use_l0_residual || cfg.use_mb_jastrow) {
    CHECK_COND(!gpu_wf.supports_single_electron_batch(), label + " unsupported SE config");
  }

  const auto h_R_T = cast_vec<T>(h_R);
  const auto h_w_T = cast_vec<T>(h_w);
  DeviceBuffer<T> d_R(B * D), d_w(B);
  d_R.upload(h_R_T.data(), B * D, ctx.stream());
  d_w.upload(h_w_T.data(), B, ctx.stream());

  // 1) eval_log_psi_batch
  DeviceBuffer<T> d_s_lp(B), d_l_lp(B);
  gpu_wf.eval_log_psi_batch(ctx, B, d_R.data(), d_s_lp.data(), d_l_lp.data());
  const auto gpu_s_lp = download_as_double(ctx, d_s_lp);
  const auto gpu_l_lp = download_as_double(ctx, d_l_lp);

  // 2) eval_val_grad_batch (3 calls to exercise CUDA Graph capture & replay)
  DeviceBuffer<T> d_s_vg(B), d_l_vg(B), d_g_vg(B * D);
  for (int rep = 0; rep < 3; ++rep) {
    gpu_wf.eval_val_grad_batch(ctx, B, d_R.data(), d_s_vg.data(), d_l_vg.data(), d_g_vg.data());
  }
  const auto gpu_l_vg = download_as_double(ctx, d_l_vg);
  const auto gpu_g_vg = download_as_double(ctx, d_g_vg);

  // 3) eval_jet_batch (3 calls to exercise CUDA Graph capture & replay + JetTape fill)
  DeviceBuffer<T> d_s_j(B), d_l_j(B), d_g_j(B * D), d_lap_j(B);
  for (int rep = 0; rep < 3; ++rep) {
    gpu_wf.eval_jet_batch(ctx, B, d_R.data(), d_s_j.data(), d_l_j.data(), d_g_j.data(),
                          d_lap_j.data());
  }
  const auto gpu_s_j = download_as_double(ctx, d_s_j);
  const auto gpu_l_j = download_as_double(ctx, d_l_j);
  const auto gpu_g_j = download_as_double(ctx, d_g_j);
  const auto gpu_lap_j = download_as_double(ctx, d_lap_j);

  // CPU FP64 reference (log_psi, grad, lap, E_L)
  core::Arena arena(128 * 1024 * 1024);
  std::vector<double> cpu_s(B), cpu_l(B), cpu_g(B * D), cpu_lap(B), cpu_el(B), gpu_el(B);
  const std::size_t n_states = cpu_wf.num_states();
  for (std::size_t b = 0; b < B; ++b) {
    core::ConstMatrixView Rb(h_R.data() + b * D, N, 3);
    if (n_states == 1) {
      const JetEvalResult jr = cpu_wf.eval_jet(Rb, cpu_g.data() + b * D, nullptr, arena);
      cpu_s[b] = jr.psi.sign_or_phase;
      cpu_l[b] = jr.psi.log_abs;
      cpu_lap[b] = jr.lap_log_abs;
    } else {
      std::vector<JetEvalResult> jrs(n_states);
      std::vector<double> g_all(n_states * D, 0.0);
      cpu_wf.eval_states_jet(Rb, jrs.data(), core::MatrixView<double>(g_all.data(), n_states, D),
                             core::MatrixView<double>{}, arena);
      cpu_s[b] = jrs[active_state].psi.sign_or_phase;
      cpu_l[b] = jrs[active_state].psi.log_abs;
      cpu_lap[b] = jrs[active_state].lap_log_abs;
      std::memcpy(cpu_g.data() + b * D, g_all.data() + active_state * D, D * sizeof(double));
    }
    const double v_pot = compute_coulomb_potential(sys, h_R.data() + b * D);
    double g2_c = 0.0, g2_g = 0.0;
    for (std::size_t d = 0; d < D; ++d) {
      g2_c += cpu_g[b * D + d] * cpu_g[b * D + d];
      g2_g += gpu_g_j[b * D + d] * gpu_g_j[b * D + d];
    }
    cpu_el[b] = -0.5 * (cpu_lap[b] + g2_c) + v_pot;
    gpu_el[b] = -0.5 * (gpu_lap_j[b] + g2_g) + v_pot;
  }

  for (std::size_t b = 0; b < B; ++b) {
    CHECK_COND(gpu_s_lp[b] == cpu_s[b] && gpu_s_j[b] == cpu_s[b], label + " sign parity");
  }
  const double e_lp = max_rel_or_abs_diff(gpu_l_lp.data(), cpu_l.data(), B);
  const double e_lvg = max_rel_or_abs_diff(gpu_l_vg.data(), cpu_l.data(), B);
  const double e_gvg = max_rel_or_abs_diff(gpu_g_vg.data(), cpu_g.data(), B * D);
  const double e_lj = max_rel_or_abs_diff(gpu_l_j.data(), cpu_l.data(), B);
  const double e_gj = max_rel_or_abs_diff(gpu_g_j.data(), cpu_g.data(), B * D);
  const double e_lapj = max_rel_or_abs_diff(gpu_lap_j.data(), cpu_lap.data(), B);
  const double e_el = max_rel_or_abs_diff(gpu_el.data(), cpu_el.data(), B);

  CHECK_COND(e_lp < tol_val, label + " log_psi");
  CHECK_COND(e_lvg < tol_val, label + " val_grad log");
  CHECK_COND(e_gvg < tol_vjp, label + " val_grad grad");
  CHECK_COND(e_lj < tol_val, label + " jet log");
  CHECK_COND(e_gj < tol_vjp, label + " jet grad");
  CHECK_COND(e_lapj < tol_vjp, label + " jet lap");
  CHECK_COND(e_el < tol_vjp, label + " local energy E_L");

  double e_cold = 0.0, e_reuse = 0.0, e_o = 0.0, e_kfac = 0.0, e_pre = 0.0, e_mg = 0.0, e_ml = 0.0;
  if (test_full_vjp_kfac) {
    // 4) JetTape reuse VJP + SPRING O + KFAC stats (reusing the JetTape just populated above!)
    const auto st_before = gpu_wf.checkpoint_stats();
    DeviceBuffer<T> d_grad_reuse(P), d_grad_cold(P), d_O_buf(B * P);
    d_O_buf.zero(ctx.stream());
    DeviceMatrixView<T> d_O_view(d_O_buf.data(), B, P, P);
    DeviceKfacStats<T> d_kfac_reuse, d_kfac_cold;
    gpu_wf.eval_param_grad_batch(ctx, B, d_R.data(), d_w.data(), d_grad_reuse.data(), d_O_view,
                                 &d_kfac_reuse);
    const auto st_after = gpu_wf.checkpoint_stats();
    CHECK_COND(st_after.reused_walkers - st_before.reused_walkers == B &&
                   st_after.replayed_backbones == st_before.replayed_backbones &&
                   st_after.refactored_matrices == st_before.refactored_matrices,
               label + " JetTape zero-replay reuse");

    // 5) Cold VJP (invalidate tape via re-uploading same params) with multi-chunk boundary
    gpu_wf.upload_params(ctx, params.data());
    gpu_wf.set_chunk_sizes(3, 3, 3);
    gpu_wf.eval_param_grad_batch(ctx, B, d_R.data(), d_w.data(), d_grad_cold.data(), nullptr,
                                 &d_kfac_cold);

    const auto g_reuse = download_as_double(ctx, d_grad_reuse);
    const auto g_cold = download_as_double(ctx, d_grad_cold);
    const auto g_O = download_as_double(ctx, d_O_buf);

    CpuRefKfacAccumulator cpu_kfac(cpu_wf.param_blocks());
    std::vector<double> cpu_O(B * P, 0.0), cpu_grad(P, 0.0);
    for (std::size_t b = 0; b < B; ++b) {
      core::ConstMatrixView Rb(h_R.data() + b * D, N, 3);
      double* row_b = cpu_O.data() + b * P;
      if (n_states == 1) {
        cpu_wf.eval_param_grad(Rb, row_b, nullptr, arena, &cpu_kfac);
      } else {
        core::Tensor<double> dp_all({n_states, P}, true);
        std::vector<PsiVal> pvals(n_states);
        // Only accumulate KFAC for the active state using a scoped dummy or direct check on O/grad
        cpu_wf.eval_states_param_grad(Rb, pvals.data(), dp_all.matrix_view(),
                                      core::MatrixView<double>{}, arena, nullptr);
        std::memcpy(row_b, dp_all.matrix_view().row_ptr(active_state), P * sizeof(double));
      }
      core::linalg::axpy(P, h_w[b], row_b, cpu_grad.data());
    }
    if (n_states == 1) cpu_kfac.scale_by_inv_b(B);

    e_reuse = max_rel_or_abs_diff(g_reuse.data(), cpu_grad.data(), P);
    e_cold = max_rel_or_abs_diff(g_cold.data(), cpu_grad.data(), P);
    e_o = max_rel_or_abs_diff(g_O.data(), cpu_O.data(), B * P);
    CHECK_COND(e_reuse < tol_vjp, label + " param_grad (JetTape reuse)");
    CHECK_COND(e_cold < tol_vjp, label + " param_grad (cold multi-chunk)");
    CHECK_COND(e_o < tol_vjp, label + " SPRING O-matrix");

    if (n_states == 1) {
      for (std::size_t bi = 0; bi < cpu_kfac.blocks().size(); ++bi) {
        const auto& cb = cpu_kfac.blocks()[bi];
        for (const auto* ks : {&d_kfac_reuse, &d_kfac_cold}) {
          const auto& gb = (*ks)[bi];
          CHECK_COND(gb.kron.size() == cb.kron.size(), label + " KFAC kron count");
          for (std::size_t sub = 0; sub < cb.kron.size(); ++sub) {
            const auto gA = download_as_double(ctx, gb.kron[sub].d_A);
            const auto gG = download_as_double(ctx, gb.kron[sub].d_G);
            e_kfac = std::max(e_kfac, max_rel_or_abs_diff(gA.data(), cb.kron[sub].A.data(), gA.size()));
            e_kfac = std::max(e_kfac, max_rel_or_abs_diff(gG.data(), cb.kron[sub].G.data(), gG.size()));
          }
          if (!cb.diag_sq.empty()) {
            const auto gd = download_as_double(ctx, gb.d_diag);
            const auto gs = download_as_double(ctx, gb.d_diag_sum);
            e_kfac = std::max(e_kfac, max_rel_or_abs_diff(gd.data(), cb.diag_sq.data(), gd.size()));
            e_kfac = std::max(e_kfac, max_rel_or_abs_diff(gs.data(), cb.diag_sum.data(), gs.size()));
          }
        }
      }
      CHECK_COND(e_kfac < tol_vjp, label + " KFAC stats (Kron + Diag)");

      // 6) HF orbital-MSE pretrain VJP
      const std::size_t na = sys.n_alpha();
      const std::size_t nb = sys.n_beta();
      std::vector<double> h_ta(B * na * na, 0.0), h_tb(B * nb * nb, 0.0);
      core::PCG64 trng(54321);
      trng.fill_normal(h_ta.data(), h_ta.size(), 0.0, 0.45);
      trng.fill_normal(h_tb.data(), h_tb.size(), 0.0, 0.45);
      if constexpr (std::is_same_v<T, float>) {
        quantize_to_fp32(h_ta);
        quantize_to_fp32(h_tb);
      }
      const auto h_ta_T = cast_vec<T>(h_ta);
      const auto h_tb_T = cast_vec<T>(h_tb);
      DeviceBuffer<T> d_ta(h_ta_T.size()), d_tb(h_tb_T.size()), d_pre_g(P);
      if (!h_ta_T.empty()) d_ta.upload(h_ta_T.data(), h_ta_T.size(), ctx.stream());
      if (!h_tb_T.empty()) d_tb.upload(h_tb_T.data(), h_tb_T.size(), ctx.stream());
      const double gpu_mse = gpu_wf.eval_orbitals_mse_grad_batch(
          ctx, B, d_R.data(), d_ta.data(), nb > 0 ? d_tb.data() : nullptr, d_pre_g.data());
      const auto gpu_pre_g = download_as_double(ctx, d_pre_g);

      std::vector<double> cpu_pre_g(P, 0.0);
      double cpu_mse = 0.0;
      const std::size_t k_tot = cfg.determinants;
      const double inv_scale = 1.0 / static_cast<double>(B * k_tot * N * N);
      for (std::size_t b = 0; b < B; ++b) {
        core::ConstMatrixView Rb(h_R.data() + b * D, N, 3);
        std::vector<core::Tensor<double>> orbs_out;
        std::vector<double> dp(P, 0.0);
        cpu_wf.eval_orbitals_vjp(
            Rb, orbs_out,
            [&](const std::vector<core::Tensor<double>>& orbs,
                std::vector<core::Tensor<double>>& d_orbs) {
              d_orbs.resize(1);
              d_orbs[0].resize({k_tot, N, N}, true);
              const double* o_ptr = orbs[0].data();
              double* do_ptr = d_orbs[0].data();
              for (std::size_t k = 0; k < k_tot; ++k) {
                for (std::size_t i = 0; i < N; ++i) {
                  for (std::size_t j = 0; j < N; ++j) {
                    double tgt = 0.0;
                    if (i < na && j < na) tgt = h_ta[(b * na + i) * na + j];
                    else if (i >= na && j >= na) tgt = h_tb[(b * nb + (i - na)) * nb + (j - na)];
                    const std::size_t idx = (k * N + i) * N + j;
                    const double diff = o_ptr[idx] - tgt;
                    cpu_mse += diff * diff * inv_scale;
                    do_ptr[idx] = 2.0 * diff * inv_scale;
                  }
                }
              }
            },
            dp.data(), arena);
        core::linalg::axpy(P, 1.0, dp.data(), cpu_pre_g.data());
      }
      const double e_mse = std::abs(gpu_mse - cpu_mse) / std::max(1.0, std::abs(cpu_mse));
      e_pre = max_rel_or_abs_diff(gpu_pre_g.data(), cpu_pre_g.data(), P);
      CHECK_COND(e_mse < tol_val, label + " pretrain MSE");
      CHECK_COND(e_pre < tol_vjp, label + " pretrain grad");

      // 7) Anisotropic metric_chol_LT Jet + val_grad parity
      std::vector<double> h_M(B * N * 9, 0.0);
      for (std::size_t b = 0; b < B; ++b) {
        for (std::size_t i = 0; i < N; ++i) {
          double* L = h_M.data() + (b * N + i) * 9;
          L[0] = 1.04 + 0.01 * static_cast<double>((b + i) % 5);
          L[3] = 0.07;
          L[4] = 0.93;
          L[6] = -0.06;
          L[7] = 0.05;
          L[8] = 1.07;
        }
      }
      if constexpr (std::is_same_v<T, float>) quantize_to_fp32(h_M);
      const auto h_M_T = cast_vec<T>(h_M);
      DeviceBuffer<T> d_M(h_M_T.size()), d_sm(B), d_lm(B), d_gm(B * D), d_lapm(B);
      d_M.upload(h_M_T.data(), h_M_T.size(), ctx.stream());
      gpu_wf.eval_jet_batch(ctx, B, d_R.data(), d_sm.data(), d_lm.data(), d_gm.data(),
                            d_lapm.data(), d_M.data());
      const auto gpu_gm = download_as_double(ctx, d_gm);
      const auto gpu_lapm = download_as_double(ctx, d_lapm);
      std::vector<double> cpu_gm(B * D), cpu_lapm(B);
      for (std::size_t b = 0; b < B; ++b) {
        const JetEvalResult jr =
            cpu_wf.eval_jet(core::ConstMatrixView(h_R.data() + b * D, N, 3), cpu_gm.data() + b * D,
                            nullptr, arena, h_M.data() + b * N * 9);
        cpu_lapm[b] = jr.lap_log_abs;
      }
      e_mg = max_rel_or_abs_diff(gpu_gm.data(), cpu_gm.data(), B * D);
      e_ml = max_rel_or_abs_diff(gpu_lapm.data(), cpu_lapm.data(), B);
      CHECK_COND(e_mg < tol_vjp, label + " metric grad");
      CHECK_COND(e_ml < tol_vjp, label + " metric lap");
    }
  }

  // 8) Optional: In-place parameter mutation (weights + negative sigma + det_log_weights)
  //    after warmup (val_grad bypasses graph capture for non-isotropic envelopes).
  if (test_graph_mutation && n_states == 1) {
    std::vector<double> p2 = params;
    if (cfg.qk_dim == 64 && std::is_same_v<T, float>) {
      // Isolate Q/K replay from the near-node O3 determinant under a global perturbation.
      const auto perturb_qk = [&](const auto& layer) {
        for (const auto& w : {layer.q_w, layer.k_w})
          for (std::size_t i = 0; i < w.in_dim * w.out_dim; i += 19) p2[w.off_w + i] += 0.035;
      };
      perturb_qk(cpu_wf.layout().attn_l0);
      for (const auto& layer : cpu_wf.layout().dense_attn) perturb_qk(layer);
    } else {
      for (std::size_t i = 0; i < P; i += 19) p2[i] += 0.035;
    }
    if (cfg.envelope_sigma_min > 0.0) {
      for (const auto& cm : cpu_wf.layout().env_1e_spec.channels) {
        if (cm.blk_sigma < cpu_wf.param_blocks().size()) {
          const auto& blk = cpu_wf.param_blocks()[cm.blk_sigma];
          for (std::size_t i = 0; i < blk.size; ++i) p2[blk.offset + i] = -0.3 + 0.04 * (i % 9);
        }
      }
    }
    if (cpu_wf.layout().has_det_weights) {
      const auto& blk = cpu_wf.param_blocks()[cpu_wf.layout().blk_det_log_weights];
      for (std::size_t k = 0; k < blk.size; ++k) p2[blk.offset + k] -= 0.25 * static_cast<double>(k);
    }
    if (cfg.normalize_lowrank_heads && cfg.lowrank_rank > 0) {
      const auto& lay = cpu_wf.layout();
      const std::size_t k_tot = lay.k_tot;
      const std::size_t rank = cfg.lowrank_rank;
      const std::size_t d_a = lay.many_body_dim;
      const std::size_t mr = k_tot * rank;
      for (std::size_t ch = 0; ch < lay.orbital_lr.size(); ++ch) {
        const auto& olr = lay.orbital_lr[ch];
        for (std::size_t k = 0; k < k_tot; ++k) {
          const double sc = 0.6 + 0.35 * static_cast<double>((k + 1) % 4);
          for (std::size_t i = 0; i < d_a; ++i) {
            for (std::size_t r = 0; r < rank; ++r) {
              const std::size_t idx = olr.off_w + i * mr + k * rank + r;
              p2[idx] = p2[idx] * sc + 0.03 * std::sin(0.5 * static_cast<double>(i + r + k));
            }
          }
        }
      }
      for (std::size_t k = 0; k < k_tot; ++k) {
        const double sc = 0.7 + 0.4 * static_cast<double>(k % 3);
        for (std::size_t j = 0; j < rank * N; ++j) {
          const std::size_t idx = lay.off_lowrank_v + k * rank * N + j;
          p2[idx] = p2[idx] * sc + 0.04 * std::cos(0.3 * static_cast<double>(j + k));
        }
      }
    }
    if constexpr (std::is_same_v<T, float>) quantize_to_fp32(p2);
    cpu_wf.set_params(p2.data());
    gpu_wf.upload_params(ctx, p2.data());
    gpu_wf.eval_val_grad_batch(ctx, B, d_R.data(), d_s_vg.data(), d_l_vg.data(), d_g_vg.data());
    gpu_wf.eval_jet_batch(ctx, B, d_R.data(), d_s_j.data(), d_l_j.data(), d_g_j.data(),
                          d_lap_j.data());
    const auto gl_vg2 = download_as_double(ctx, d_l_vg);
    const auto gg_vg2 = download_as_double(ctx, d_g_vg);
    const auto gl_j2 = download_as_double(ctx, d_l_j);
    const auto glap_j2 = download_as_double(ctx, d_lap_j);
    std::vector<double> cl2(B), cg2(B * D), clap2(B);
    for (std::size_t b = 0; b < B; ++b) {
      const JetEvalResult jr = cpu_wf.eval_jet(core::ConstMatrixView(h_R.data() + b * D, N, 3),
                                               cg2.data() + b * D, nullptr, arena);
      cl2[b] = jr.psi.log_abs;
      clap2[b] = jr.lap_log_abs;
    }
    CHECK_COND(max_rel_or_abs_diff(gl_vg2.data(), cl2.data(), B) < tol_val,
               label + " graph-mutation val_grad log");
    if (cfg.envelope.kind == EnvelopeKind::kBottleneck) {
      // Bottleneck uses eager val_grad. Compare a fresh parameter upload
      // against the updated instance with the same and different chunk shapes.
      GpuNodusFormer<T> fresh(ctx, cpu_wf);
      for (std::size_t cap : {1u, 2u, 3u, 5u}) {
        fresh.set_chunk_sizes(0, 0, 0, cap);
        fresh.eval_val_grad_batch(ctx, B, d_R.data(), d_s_vg.data(), d_l_vg.data(), d_g_vg.data());
        const auto log = download_as_double(ctx, d_l_vg);
        const auto grad = download_as_double(ctx, d_g_vg);
        const auto cpu_err = max_rel_or_abs_diff(log.data(), cl2.data(), B);
        const auto updated_err = max_rel_or_abs_diff(log.data(), gl_vg2.data(), B);
        std::printf("[Bottleneck %s] chunk=%zu CPU=%.9e updated=%.9e\n",
                    label.c_str(), cap, cpu_err, updated_err);
        CHECK_COND(cpu_err < tol_val && updated_err < tol_val, label + " val_grad chunk log");
        if (cap == gpu_wf.coordinate_chunk_size()) {
          CHECK_COND(updated_err == 0.0, label + " fresh vs updated log at matched chunk");
        }
        CHECK_COND(max_rel_or_abs_diff(grad.data(), cg2.data(), B * D) < tol_vjp,
                   label + " val_grad chunk grad");
      }
    }
    CHECK_COND(max_rel_or_abs_diff(gg_vg2.data(), cg2.data(), B * D) < tol_vjp,
               label + " graph-mutation val_grad grad");
    CHECK_COND(max_rel_or_abs_diff(gl_j2.data(), cl2.data(), B) < tol_val,
               label + " graph-mutation jet log");
    if (cfg.qk_dim == 64) {
      GpuNodusFormer<T> fresh(ctx, cpu_wf);
      fresh.set_chunk_sizes(0, gpu_wf.jet_chunk_size(), 0);
      // Warm past the one-walker memory probe before comparing reduction shapes.
      for (int rep = 0; rep < 3; ++rep) {
        fresh.eval_jet_batch(ctx, B, d_R.data(), d_s_j.data(), d_l_j.data(), d_g_j.data(),
                             d_lap_j.data());
      }
      const auto fresh_lap = download_as_double(ctx, d_lap_j);
      const double fresh_diff = max_rel_or_abs_diff(glap_j2.data(), fresh_lap.data(), B);
      const double fresh_tol = std::is_same_v<T, double> ? 1e-11 : 1e-5;
      if (fresh_diff > 0.0) {
        std::printf("[QK64-FRESH %s] graph_mut_vs_fresh_lap=%.2e\n", label.c_str(), fresh_diff);
      }
      CHECK_COND(fresh_diff < fresh_tol,
                 label + " graph-mutation jet lap vs fresh");
    }
    CHECK_COND(max_rel_or_abs_diff(glap_j2.data(), clap2.data(), B) < tol_vjp,
               label + " graph-mutation jet lap");
  }

  std::printf(
      "[MULTIREF %-28s] lp=%.2e vg=%.2e jg=%.2e lap=%.2e EL=%.2e | cold=%.2e reuse=%.2e O=%.2e "
      "kfac=%.2e pre=%.2e\n",
      label.c_str(), e_lp, e_gvg, e_gj, e_lapj, e_el, e_cold, e_reuse, e_o, e_kfac, e_pre);
}

void verify_multiref_attention_suite(CudaContext& ctx) {
  std::cout << "\n=== 11) Multi-Ref Sparse-Laplacian NodusFormer CUDA Suite ===\n";

  // Molecules: closed-shell H2O (5,5), open-shell Li (2,1), open-shell CH3 (4,3), closed-shell O3 (12,12)
  SystemSpec h2o;
  h2o.ndim = 3;
  h2o.atoms = {
      Atom("O", 8, {0.0, 0.0, 0.0}),
      Atom("H", 1, {0.0, +1.430, 1.107}),
      Atom("H", 1, {0.0, -1.430, 1.107}),
  };
  h2o.nspins = {5, 5};

  SystemSpec li_open;
  li_open.ndim = 3;
  li_open.atoms = {Atom("Li", 3, {0.0, 0.0, 0.0})};
  li_open.nspins = {2, 1};

  SystemSpec ch3_open;
  ch3_open.ndim = 3;
  ch3_open.atoms = {
      Atom("C", 6, {0.0, 0.0, 0.0}),
      Atom("H", 1, {2.04, 0.0, 0.0}),
      Atom("H", 1, {-1.02, 1.766, 0.0}),
      Atom("H", 1, {-1.02, -1.766, 0.0}),
  };
  ch3_open.nspins = {5, 4};

  SystemSpec o3_24e;
  o3_24e.ndim = 3;
  o3_24e.atoms = {
      Atom("O", 8, {0.0, 0.0, 0.0}),
      Atom("O", 8, {+2.054, 0.0, 1.258}),
      Atom("O", 8, {-2.054, 0.0, 1.258}),
  };
  o3_24e.nspins = {12, 12};

  // Base small config (general non-TC256 path)
  NodusFormerConfig small_base;
  small_base.determinants = 4;
  small_base.num_layers = 4;
  small_base.embed_dim = 32;
  small_base.num_heads = 2;
  small_base.qk_dim = 4;
  small_base.heads_dim = 16;
  small_base.mlp_hidden_dims = {32};
  small_base.dense_steps = {1, 2, 3};
  small_base.use_layer_norm = true;
  small_base.lowrank_rank = 6;
  small_base.use_neural_pair_jastrow = true;
  small_base.pair_jastrow_ctx_dim = 8;
  small_base.pair_jastrow_hidden_dim = 16;
  small_base.jastrow = JastrowKind::kSimpleEE;
  small_base.feature_layer.rescale_inputs = true;

  // Different nuclear charges exercise the eight-column ZORA stride and per-atom scales.
  {
    auto zora = small_base;
    zora.feature_layer.zora_features = true;
    verify_multiref_case<double>(ctx, h2o, zora, 6, 1e-12, 1e-11, "H2O-ZORA-features-F64");
    verify_multiref_case<float>(ctx, h2o, zora, 6, 2e-4, 3e-3, "H2O-ZORA-features-F32");
  }

  // 11a) H2O (closed-shell): dense_v, dense_v+all, hybrid+all, hybrid(1 dense), dense_q+all, L0-only W_o
  {
    NodusFormerConfig c_dv = small_base;
    c_dv.attn_mode = "dense_v";
    verify_multiref_case<double>(ctx, h2o, c_dv, 6, 1e-12, 1e-11, "H2O-dense_v-F64", true, true);
    verify_multiref_case<float>(ctx, h2o, c_dv, 6, 2e-4, 3e-3, "H2O-dense_v-F32", true, true);

    NodusFormerConfig c_dv_all = c_dv;
    c_dv_all.use_attn_out_proj = true;
    c_dv_all.use_det_weights = true;
    c_dv_all.envelope_sigma_min = 0.05;
    auto c_dv_incr = c_dv_all;
    c_dv_incr.lowrank_rank = 3;
    verify_single_electron_batch<float>(ctx, h2o, c_dv_incr, 6, 3, 4, 2e-4, "H2O-dv-incremental-F32");
    verify_multiref_case<double>(ctx, h2o, c_dv_all, 6, 1e-12, 1e-12, "H2O-dv+wo+dw+smin-F64", true,
                                 true);
    verify_multiref_case<float>(ctx, h2o, c_dv_all, 6, 5e-5, 5e-4, "H2O-dv+wo+dw+smin-F32", true,
                                true);

    NodusFormerConfig c_hyb = c_dv_all;
    c_hyb.attn_mode = "hybrid";
    verify_multiref_case<double>(ctx, h2o, c_hyb, 6, 1e-12, 1e-12, "H2O-hyb+all-F64", true, true);
    verify_multiref_case<float>(ctx, h2o, c_hyb, 6, 5e-5, 5e-4, "H2O-hyb+all-F32", true, true);

    NodusFormerConfig c_hyb1 = c_hyb;
    c_hyb1.dense_steps = {1};
    verify_multiref_case<double>(ctx, h2o, c_hyb1, 5, 1e-12, 1e-12, "H2O-hyb-d1-F64", true, false);

    NodusFormerConfig c_dq_all = c_dv_all;
    c_dq_all.attn_mode = "dense_q";
    verify_multiref_se_cache<double>(ctx, h2o, c_dq_all, "H2O-dense_q-F64");
    verify_multiref_case<double>(ctx, h2o, c_dq_all, 6, 1e-12, 1e-12, "H2O-dq+all-F64", true, true);
    verify_multiref_case<float>(ctx, h2o, c_dq_all, 6, 5e-5, 5e-4, "H2O-dq+all-F32", true, true);

    NodusFormerConfig c_l0 = c_dv_all;
    c_l0.dense_steps = {};
    verify_multiref_case<double>(ctx, h2o, c_l0, 5, 1e-12, 1e-11, "H2O-L0only-all-F64", true, false);
  }

  // 11b) Open-shell Li (2,1) & Plane-Major paths: kBottleneck + sigma_min, kDiagonal + noLN + noNJ, states=2
  {
    NodusFormerConfig c_li = small_base;
    c_li.attn_mode = "dense_v";
    c_li.use_attn_out_proj = true;
    c_li.use_det_weights = true;
    c_li.envelope_sigma_min = 0.08;
    c_li.lowrank_rank = 3;
    verify_multiref_case<double>(ctx, li_open, c_li, 6, 1e-12, 1e-12, "Li-open-dv+all-F64", true,
                                 true);
    verify_multiref_case<float>(ctx, li_open, c_li, 6, 5e-5, 5e-4, "Li-open-dv+all-F32", true, true);

    NodusFormerConfig c_bn = c_li;
    c_bn.envelope.kind = EnvelopeKind::kBottleneck;
    c_bn.envelope.bottleneck_nenv = 4;
    verify_multiref_case<double>(ctx, h2o, c_bn, 5, 1e-12, 1e-12, "H2O-Bottleneck-PM-F64", true,
                                 true);
    verify_multiref_case<float>(ctx, h2o, c_bn, 5, 5e-5, 5e-4, "H2O-Bottleneck-PM-F32", true, true);

    NodusFormerConfig c_diag = small_base;
    c_diag.attn_mode = "dense_v";
    c_diag.use_attn_out_proj = true;
    c_diag.use_det_weights = true;
    c_diag.use_layer_norm = false;
    c_diag.use_neural_pair_jastrow = false;
    c_diag.jastrow = JastrowKind::kNone;
    c_diag.envelope.kind = EnvelopeKind::kDiagonal;
    verify_multiref_case<double>(ctx, h2o, c_diag, 5, 1e-12, 1e-12, "H2O-Diag-noLN-PM-F64", true,
                                 false);

    NodusFormerConfig c_ms = c_li;
    c_ms.states = 2;
    c_ms.state_scale = {0.2, -0.45};
    verify_multiref_se_cache<double>(ctx, li_open, c_ms, "Li-state1-F64", 1);
    verify_multiref_case<double>(ctx, li_open, c_ms, 5, 1e-12, 1e-12, "Li-states2-s0-F64", true,
                                 false, 0);
    verify_multiref_case<double>(ctx, li_open, c_ms, 5, 1e-12, 1e-12, "Li-states2-s1-F64", true,
                                 false, 1);
    verify_multiref_case<float>(ctx, li_open, c_ms, 5, 5e-5, 5e-4, "Li-states2-s1-F32", true, false,
                                1);
  }

  // 11c) det_log_weights exact shift-gauge invariance & zero-sum gradient check (F64)
  {
    NodusFormerConfig c_g = small_base;
    c_g.attn_mode = "dense_v";
    c_g.use_det_weights = true;
    c_g.use_attn_out_proj = true;
    NodusFormerWavefunction wf1(h2o, c_g, 202);
    perturb_multiref_params(wf1, 888);
    const std::size_t P = wf1.num_params();
    std::vector<double> p1(wf1.params_data(), wf1.params_data() + P);
    std::vector<double> p2 = p1;
    const std::size_t off_dw = wf1.layout().off_det_log_weights;
    const std::size_t K = c_g.determinants;
    for (std::size_t k = 0; k < K; ++k) p2[off_dw + k] += 3.25;
    NodusFormerWavefunction wf2(h2o, c_g, 202);
    wf2.set_params(p2.data());

    GpuNodusFormer<double> g1(ctx, wf1), g2(ctx, wf2);
    const std::size_t B = 4, D = 3 * h2o.num_electrons();
    const auto h_R = make_walkers(h2o, B, 777);
    const std::vector<double> h_w(B, 1.0);
    DeviceBuffer<double> d_R(B * D), d_w(B);
    d_R.upload(h_R.data(), B * D, ctx.stream());
    d_w.upload(h_w.data(), B, ctx.stream());
    DeviceBuffer<double> s1(B), l1(B), gr1(B * D), lap1(B), dp1(P);
    DeviceBuffer<double> s2(B), l2(B), gr2(B * D), lap2(B), dp2(P);
    g1.eval_jet_batch(ctx, B, d_R.data(), s1.data(), l1.data(), gr1.data(), lap1.data());
    g2.eval_jet_batch(ctx, B, d_R.data(), s2.data(), l2.data(), gr2.data(), lap2.data());
    g1.eval_param_grad_batch(ctx, B, d_R.data(), d_w.data(), dp1.data());
    g2.eval_param_grad_batch(ctx, B, d_R.data(), d_w.data(), dp2.data());
    const auto hl1 = download_as_double(ctx, l1), hl2 = download_as_double(ctx, l2);
    const auto hlap1 = download_as_double(ctx, lap1), hlap2 = download_as_double(ctx, lap2);
    const auto hdp1 = download_as_double(ctx, dp1), hdp2 = download_as_double(ctx, dp2);
    double sum_dw_grad = 0.0;
    for (std::size_t k = 0; k < K; ++k) sum_dw_grad += hdp1[off_dw + k];
    const double el_inv = max_rel_or_abs_diff(hl1.data(), hl2.data(), B);
    const double elap_inv = max_rel_or_abs_diff(hlap1.data(), hlap2.data(), B);
    const double edp_inv = max_rel_or_abs_diff(hdp1.data(), hdp2.data(), P);
    std::printf("[MULTIREF det_w gauge inv F64   ] log=%.2e lap=%.2e dp=%.2e sum_dw=%.2e\n",
                el_inv, elap_inv, edp_inv, std::abs(sum_dw_grad));
    CHECK_COND(el_inv < 1e-13 && elap_inv < 1e-13 && edp_inv < 1e-13 &&
                   std::abs(sum_dw_grad) < 1e-13,
               "det_log_weights gauge invariance");
  }

  // 11d) Production defaults (QK64/V64, dense_v, R32) and legacy QK8 variants.
  //      and wide open-shell CH3 (9e, 5+4, d_a=256, R=16): hits TC-256 + FuseOlr + W_qa_next!
  {
    const NodusFormerConfig defaults;
    verify_multiref_case<double>(ctx, o3_24e, defaults, 2, 1e-11, 1e-10, "O3-QK64-R32-F64", true, true);
    verify_multiref_case<float>(ctx, o3_24e, defaults, 2, 2e-4, 2e-3, "O3-QK64-R32-F32", true, true);
    {
      ferminet::cuda::ScopedMatmulPrecision production(
          ctx, ferminet::cuda::MatmulPrecision::kDefaultFp32);
      verify_multiref_case<float>(ctx, o3_24e, defaults, 2, 2e-4, 2e-3, "O3-QK64-R32-TC", true, true);
    }

    NodusFormerConfig o3_base;
    o3_base.attn_mode = "dense_q";
    o3_base.determinants = 4;
    o3_base.num_layers = 4;
    o3_base.embed_dim = 256;
    o3_base.num_heads = 4;
    o3_base.qk_dim = 8;
    o3_base.heads_dim = 64;
    o3_base.mlp_hidden_dims = {256};
    o3_base.dense_steps = {1, 2, 3};
    o3_base.use_layer_norm = true;
    o3_base.lowrank_rank = 16;
    o3_base.use_neural_pair_jastrow = true;
    o3_base.pair_jastrow_ctx_dim = 16;
    o3_base.pair_jastrow_hidden_dim = 48;
    o3_base.jastrow = JastrowKind::kSimpleEE;
    o3_base.feature_layer.rescale_inputs = true;

    NodusFormerConfig o3_dv = o3_base;
    o3_dv.attn_mode = "dense_v";
    verify_multiref_case<double>(ctx, o3_24e, o3_dv, 2, 1e-11, 1e-10, "O3-24e-R16-dv-F64", true,
                                 false);
    verify_multiref_case<float>(ctx, o3_24e, o3_dv, 2, 2e-4, 2e-3, "O3-24e-R16-dv-F32", true,
                                false);

    NodusFormerConfig o3_dv_all = o3_dv;
    o3_dv_all.use_attn_out_proj = true;
    o3_dv_all.use_det_weights = true;
    o3_dv_all.envelope_sigma_min = 0.05;
    verify_multiref_se_cache<double>(ctx, o3_24e, o3_dv_all, "O3-R16-dense_v-F64");
    verify_multiref_se_cache<float>(ctx, o3_24e, o3_dv_all, "O3-R16-dense_v-F32");
    auto dv_small_rank = o3_dv_all;
    dv_small_rank.lowrank_rank = 8;
    verify_multiref_se_cache<float>(ctx, o3_24e, dv_small_rank, "O3-R8-dense_v-F32");
    verify_multiref_case<double>(ctx, o3_24e, o3_dv_all, 2, 1e-11, 1e-10, "O3-24e-R16-dv+all-F64",
                                 true, true);
    verify_multiref_case<float>(ctx, o3_24e, o3_dv_all, 2, 2e-4, 2e-3, "O3-24e-R16-dv+all-F32",
                                true, true);

    NodusFormerConfig o3_hyb_r24 = o3_dv_all;
    auto local = o3_dv_all;
    local.attn_mode = "hybrid";
    local.pair_jastrow_cutoff = 3.5;
    verify_multiref_case<double>(ctx, o3_24e, local, 2, 1e-11, 1e-10, "O3-local-R16-F64",
                                 true, true);
    {
      ferminet::cuda::ScopedMatmulPrecision production(
          ctx, ferminet::cuda::MatmulPrecision::kDefaultFp32);
      verify_multiref_case<float>(ctx, o3_24e, local, 2, 2e-4, 2e-3, "O3-local-R16-F32",
                                  true, true);
      // Unequal spin sectors and a partial 64-row tile in both sectors.
      auto ion = o3_24e;
      ion.nspins = {12, 11};
      verify_multiref_case<float>(ctx, ion, local, 3, 2e-4, 2e-3, "O3+-23e-structured-F32",
                                  true, true);
    }
    verify_multiref_se_cache<double>(ctx, o3_24e, local, "O3-local-R16-F64");
    verify_multiref_se_cache<float>(ctx, o3_24e, local, "O3-local-R16-F32");
    o3_hyb_r24.attn_mode = "hybrid";
    o3_hyb_r24.lowrank_rank = 24;
    verify_multiref_se_cache<double>(ctx, o3_24e, o3_hyb_r24, "O3-R24-hybrid-F64");
    verify_multiref_se_cache<float>(ctx, o3_24e, o3_hyb_r24, "O3-R24-hybrid-F32");
    verify_multiref_case<double>(ctx, o3_24e, o3_hyb_r24, 2, 1e-11, 1e-10, "O3-24e-R24-hyb+all-F64",
                                 true, true);
    verify_multiref_case<float>(ctx, o3_24e, o3_hyb_r24, 2, 2e-4, 2e-3, "O3-24e-R24-hyb+all-F32",
                                true, true);

    // Wide open-shell CH3 (9e, 5+4, d_a=256, R=16)
    verify_multiref_case<double>(ctx, ch3_open, o3_dv_all, 3, 1e-11, 1e-10, "CH3-9e-R16-dv+all-F64",
                                 true, false);
    verify_multiref_case<float>(ctx, ch3_open, o3_dv_all, 3, 2e-4, 2e-3, "CH3-9e-R16-dv+all-F32",
                                true, false);

    // Specialized QK32/V32 (S1/S3) & QK48/V48 (S2) fused attention + zero-transpose dense_v:
    auto make_scaled_cfg = [](std::size_t w, std::size_t H, std::size_t hd, std::size_t qk,
                              bool use_wo, std::size_t dets = 4) {
      NodusFormerConfig c;
      c.attn_mode = "dense_v";
      c.determinants = dets;
      c.num_layers = 2;
      c.embed_dim = w;
      c.num_heads = H;
      c.qk_dim = qk;
      c.heads_dim = hd;
      c.mlp_hidden_dims = {w};
      c.dense_steps = {1};
      c.use_layer_norm = true;
      c.lowrank_rank = 16;
      c.use_attn_out_proj = use_wo;
      c.use_neural_pair_jastrow = true;
      c.pair_jastrow_ctx_dim = 16;
      c.pair_jastrow_hidden_dim = 48;
      c.jastrow = JastrowKind::kSimpleEE;
      c.feature_layer.rescale_inputs = true;
      return c;
    };

    const auto cfg_s1 = make_scaled_cfg(64, 2, 32, 32, false);
    verify_multiref_case<double>(ctx, o3_24e, cfg_s1, 2, 1e-11, 1e-10, "O3-S1-QK32-F64", true, true);
    verify_multiref_case<float>(ctx, o3_24e, cfg_s1, 2, 2e-4, 2e-3, "O3-S1-QK32-F32", true, true);
    {
      ferminet::cuda::ScopedMatmulPrecision prod(ctx, ferminet::cuda::MatmulPrecision::kDefaultFp32);
      verify_multiref_case<float>(ctx, o3_24e, cfg_s1, 2, 2e-4, 2e-3, "O3-S1-QK32-TC", true, true);
    }

    const auto cfg_s2 = make_scaled_cfg(96, 2, 48, 48, true);
    verify_multiref_case<double>(ctx, o3_24e, cfg_s2, 2, 1e-11, 1e-10, "O3-S2-QK48+Wo-F64", true, true);
    verify_multiref_case<float>(ctx, o3_24e, cfg_s2, 2, 2e-4, 2e-3, "O3-S2-QK48+Wo-F32", true, true);
    {
      ferminet::cuda::ScopedMatmulPrecision prod(ctx, ferminet::cuda::MatmulPrecision::kDefaultFp32);
      verify_multiref_case<float>(ctx, o3_24e, cfg_s2, 2, 2e-4, 2e-3, "O3-S2-QK48+Wo-TC", true, true);
    }

    const auto cfg_s3 = make_scaled_cfg(128, 4, 32, 32, false);
    verify_multiref_case<double>(ctx, ch3_open, cfg_s3, 3, 1e-11, 1e-10, "CH3-S3-QK32-H4-F64", true, false);
    {
      ferminet::cuda::ScopedMatmulPrecision prod(ctx, ferminet::cuda::MatmulPrecision::kDefaultFp32);
      verify_multiref_case<float>(ctx, ch3_open, cfg_s3, 3, 2e-4, 2e-3, "CH3-S3-QK32-H4-TC", true, false);
    }

    // 42e Benzene (C6H6) exercises `32 < ne <= 48` (`kMaxNe = 48`) zero-transpose FP32 dense_v + QK48!
    SystemSpec c6h6_42e;
    c6h6_42e.ndim = 3;
    c6h6_42e.atoms = {
        Atom("C", 6, {0.0, 2.63144860, 0.0}),
        Atom("C", 6, {-2.27890135, 1.31572431, 0.0}),
        Atom("C", 6, {-2.27890135, -1.31572431, 0.0}),
        Atom("C", 6, {0.0, -2.63144860, 0.0}),
        Atom("C", 6, {2.27890135, -1.31572431, 0.0}),
        Atom("C", 6, {2.27890135, 1.31572431, 0.0}),
        Atom("H", 1, {-4.04725653, 2.33668464, 0.0}),
        Atom("H", 1, {-4.04725653, -2.33668464, 0.0}),
        Atom("H", 1, {0.0, -4.67336930, 0.0}),
        Atom("H", 1, {4.04725653, -2.33668464, 0.0}),
        Atom("H", 1, {4.04725653, 2.33668464, 0.0}),
        Atom("H", 1, {0.0, 4.67336930, 0.0}),
    };
    c6h6_42e.nspins = {21, 21};
    const auto cfg_c6h6_s2 = make_scaled_cfg(96, 2, 48, 48, false, 4);
    verify_multiref_case<double>(ctx, c6h6_42e, cfg_c6h6_s2, 2, 1e-11, 1e-10, "C6H6-42e-S2-QK48-F64",
                                 false, false);
    {
      ferminet::cuda::ScopedMatmulPrecision prod(ctx, ferminet::cuda::MatmulPrecision::kDefaultFp32);
      verify_multiref_case<float>(ctx, c6h6_42e, cfg_c6h6_s2, 2, 5e-4, 5e-3, "C6H6-42e-S2-QK48-TC",
                                  false, false);

      // Multi-CTA warp-race regression test (`ne=42 > 32`, `R=16`, `B=64` => 256 CTAs in `block_slogdet_inv_bt_lap_inplace_kernel`)
      const std::size_t B_race = 64;
      const std::size_t D_c6 = 3 * c6h6_42e.num_electrons();
      NodusFormerWavefunction cpu_r(c6h6_42e, cfg_c6h6_s2, 733);
      GpuNodusFormer<float> wf_r(ctx, cpu_r);
      wf_r.set_workspace_budget(2ull << 30);
      auto h_R_r = cast_vec<float>(make_walkers(c6h6_42e, B_race, 9001));
      DeviceBuffer<float> d_R_r(B_race * D_c6), d_s1(B_race), d_l1(B_race), d_g1(B_race * D_c6),
          d_lap1(B_race), d_lap2(B_race);
      d_R_r.upload(h_R_r.data(), B_race * D_c6, ctx.stream());
      wf_r.eval_jet_batch(ctx, B_race, d_R_r.data(), d_s1.data(), d_l1.data(), d_g1.data(), d_lap1.data());
      wf_r.eval_jet_batch(ctx, B_race, d_R_r.data(), d_s1.data(), d_l1.data(), d_g1.data(), d_lap2.data());
      const auto lap1 = download_as_double(ctx, d_lap1);
      const auto lap2 = download_as_double(ctx, d_lap2);
      const double rep_diff = max_rel_or_abs_diff(lap1.data(), lap2.data(), B_race);
      std::printf("[RACE-REG C6H6-42e-R16 B=64 F32] max_repeat_diff=%.2e\n", rep_diff);
      CHECK_COND(rep_diff < 5e-3, "C6H6-42e-R16 B=64 repeat determinism");
    }
  }

  // 11e) Cyclic multi-det SCF orbital-MSE pretraining (`kdet_scf = 4`, `K = 6` -> `k % 4`)
  {
    NodusFormerConfig c_md = small_base;
    c_md.determinants = 6;
    c_md.attn_mode = "dense_v";
    c_md.use_attn_out_proj = true;
    c_md.envelope_sigma_min = 0.05;
    const std::size_t B = 4, kdet_scf = 4;
    const std::size_t N = h2o.num_electrons(), D = 3 * N;
    const std::size_t na = h2o.n_alpha(), nb = h2o.n_beta();
    core::Arena arena(64 * 1024 * 1024);

    auto run_md_pretrain = [&](auto tag_t, double tol_l, double tol_g, const char* lbl) {
      using T = decltype(tag_t);
      NodusFormerWavefunction cpu_wf(h2o, c_md, 419);
      perturb_multiref_params(cpu_wf, 421);
      const std::size_t P = cpu_wf.num_params();
      std::vector<double> params(cpu_wf.params_data(), cpu_wf.params_data() + P);
      std::vector<double> h_R = make_walkers(h2o, B, 433);
      std::vector<double> h_ta(B * kdet_scf * na * na, 0.0);
      std::vector<double> h_tb(B * kdet_scf * nb * nb, 0.0);
      core::PCG64 rng(443);
      rng.fill_normal(h_ta.data(), h_ta.size(), 0.0, 0.5);
      rng.fill_normal(h_tb.data(), h_tb.size(), 0.0, 0.5);
      if constexpr (std::is_same_v<T, float>) {
        quantize_to_fp32(params);
        cpu_wf.set_params(params.data());
        quantize_to_fp32(h_R);
        quantize_to_fp32(h_ta);
        quantize_to_fp32(h_tb);
      }
      GpuNodusFormer<T> gpu_wf(ctx, cpu_wf);
      gpu_wf.set_chunk_sizes(3, 3, 3);
      const auto h_R_T = cast_vec<T>(h_R);
      const auto h_ta_T = cast_vec<T>(h_ta);
      const auto h_tb_T = cast_vec<T>(h_tb);
      DeviceBuffer<T> d_R(B * D), d_ta(h_ta_T.size()), d_tb(h_tb_T.size()), d_grad(P);
      d_R.upload(h_R_T.data(), B * D, ctx.stream());
      d_ta.upload(h_ta_T.data(), h_ta_T.size(), ctx.stream());
      d_tb.upload(h_tb_T.data(), h_tb_T.size(), ctx.stream());

      const double gpu_loss = gpu_wf.eval_orbitals_mse_grad_multidet_batch(
          ctx, B, d_R.data(), kdet_scf, d_ta.data(), d_tb.data(), d_grad.data());
      const auto gpu_grad = download_as_double(ctx, d_grad);

      std::vector<double> cpu_grad(P, 0.0);
      double cpu_loss = 0.0;
      const std::size_t K = c_md.determinants;
      const double inv_scale = 1.0 / static_cast<double>(B * K * N * N);
      for (std::size_t b = 0; b < B; ++b) {
        std::vector<core::Tensor<double>> orbs_out;
        std::vector<double> dp(P, 0.0);
        cpu_wf.eval_orbitals_vjp(
            core::ConstMatrixView(h_R.data() + b * D, N, 3), orbs_out,
            [&](const std::vector<core::Tensor<double>>& orbs,
                std::vector<core::Tensor<double>>& d_orbs) {
              d_orbs.resize(1);
              d_orbs[0].resize({K, N, N}, true);
              const double* o_ptr = orbs[0].data();
              double* do_ptr = d_orbs[0].data();
              for (std::size_t k = 0; k < K; ++k) {
                const std::size_t kd = k % kdet_scf;
                for (std::size_t i = 0; i < N; ++i) {
                  for (std::size_t j = 0; j < N; ++j) {
                    double tgt = 0.0;
                    if (i < na && j < na) tgt = h_ta[((b * kdet_scf + kd) * na + i) * na + j];
                    else if (i >= na && j >= na)
                      tgt = h_tb[((b * kdet_scf + kd) * nb + (i - na)) * nb + (j - na)];
                    const std::size_t idx = (k * N + i) * N + j;
                    const double diff = o_ptr[idx] - tgt;
                    cpu_loss += diff * diff * inv_scale;
                    do_ptr[idx] = 2.0 * diff * inv_scale;
                  }
                }
              }
            },
            dp.data(), arena);
        core::linalg::axpy(P, 1.0, dp.data(), cpu_grad.data());
      }
      const double e_l = std::abs(gpu_loss - cpu_loss) / std::max(1.0, std::abs(cpu_loss));
      const double e_g = max_rel_or_abs_diff(gpu_grad.data(), cpu_grad.data(), P);
      std::printf("[MULTIREF pretrain-multidet %-4s] loss=%.2e grad=%.2e\n", lbl, e_l, e_g);
      CHECK_COND(e_l < tol_l, std::string("MultiDetPretrain-") + lbl + " loss");
      CHECK_COND(e_g < tol_g, std::string("MultiDetPretrain-") + lbl + " grad");
    };
    run_md_pretrain(double{}, 1e-13, 1e-12, "F64");
    run_md_pretrain(float{}, 5e-5, 5e-4, "F32");
  }

  // 11f) NodusFormer v2 switches: A1 core_resolved RBF, A2 use_l0_residual (d_g==d_a & d_g!=d_a),
  //      A3 use_mb_jastrow(48) (Token-Major & Plane-Major), and combined Benzene-S1 shape!
  {
    // A1: pair_rbf_profile = "core_resolved" vs "legacy"
    {
      NodusFormerConfig c_leg = small_base;
      NodusFormerConfig c_core = small_base;
      c_core.pair_rbf_profile = "core_resolved";
      NodusFormerWavefunction wf_leg(h2o, c_leg, 501);
      NodusFormerWavefunction wf_core(h2o, c_core, 501);
      wf_core.set_params(wf_leg.params_data());
      GpuNodusFormer<double> g_leg(ctx, wf_leg), g_core(ctx, wf_core);
      const std::size_t B = 4, D = 3 * h2o.num_electrons();
      auto h_R = make_walkers(h2o, B, 503);
      // Place electrons 0 and 1 near core separation (~0.18 bohr) so core_resolved differs strongly.
      h_R[3] = h_R[0] + 0.12;
      h_R[4] = h_R[1] - 0.10;
      h_R[5] = h_R[2] + 0.08;
      DeviceBuffer<double> d_R(B * D), s0(B), l0(B), s1(B), l1(B);
      d_R.upload(h_R.data(), B * D, ctx.stream());
      g_leg.eval_log_psi_batch(ctx, B, d_R.data(), s0.data(), l0.data());
      g_core.eval_log_psi_batch(ctx, B, d_R.data(), s1.data(), l1.data());
      const auto hl0 = download_as_double(ctx, l0), hl1 = download_as_double(ctx, l1);
      CHECK_COND(max_rel_or_abs_diff(hl0.data(), hl1.data(), B) > 1e-4,
                 "v2 A1 core_resolved must differ from legacy on GPU");

      verify_multiref_case<double>(ctx, h2o, c_core, 6, 1e-12, 1e-11, "V2-A1-coreRBF-F64", true, true);
      verify_multiref_case<float>(ctx, h2o, c_core, 6, 2e-4, 3e-3, "V2-A1-coreRBF-F32", true, true);
    }

    // A2: use_l0_residual = true (both d_g == d_a identity skip and d_g != d_a res_w projection)
    {
      NodusFormerConfig c_id = small_base;  // embed_dim=32, num_heads=2, heads_dim=16 -> d_g==d_a==32
      c_id.use_l0_residual = true;
      verify_multiref_case<double>(ctx, h2o, c_id, 6, 1e-12, 1e-11, "V2-A2-L0res-id-F64", true, true);
      verify_multiref_case<float>(ctx, h2o, c_id, 6, 2e-4, 3e-3, "V2-A2-L0res-id-F32", true, true);

      NodusFormerConfig c_proj = small_base;
      c_proj.embed_dim = 24;
      c_proj.mlp_hidden_dims = {24};  // d_g=24 != d_a=32 -> res_w projection
      c_proj.use_l0_residual = true;
      c_proj.use_attn_out_proj = true;
      verify_multiref_case<double>(ctx, h2o, c_proj, 6, 1e-12, 1e-11, "V2-A2-L0res-proj-F64", true, true);
      verify_multiref_case<float>(ctx, h2o, c_proj, 6, 2e-4, 3e-3, "V2-A2-L0res-proj-F32", true, true);

      NodusFormerConfig c_proj_noln = c_proj;
      c_proj_noln.use_layer_norm = false;
      verify_multiref_case<double>(ctx, h2o, c_proj_noln, 4, 1e-12, 1e-11, "V2-A2-L0res-noLN-F64", true, false);
    }

    // A3: use_mb_jastrow = true (mb_jastrow_hidden_dim = 48, Token-Major & Plane-Major)
    {
      NodusFormerConfig c_mbj = small_base;
      c_mbj.use_mb_jastrow = true;
      c_mbj.mb_jastrow_hidden_dim = 48;
      verify_multiref_case<double>(ctx, h2o, c_mbj, 6, 1e-12, 1e-11, "V2-A3-MBJ48-TM-F64", true, true);
      verify_multiref_case<float>(ctx, h2o, c_mbj, 6, 2e-4, 3e-3, "V2-A3-MBJ48-TM-F32", true, true);

      NodusFormerConfig c_mbj_pm = c_mbj;
      c_mbj_pm.envelope.kind = EnvelopeKind::kDiagonal;
      verify_multiref_case<double>(ctx, h2o, c_mbj_pm, 4, 1e-12, 1e-11, "V2-A3-MBJ48-PM-F64", true, false);
    }

    // Combined NodusFormer v2 Benzene-S1 config shape (dense_q + A1 + A2 + A3 + smin=0.05 + bias_orbitals)
    {
      NodusFormerConfig c_s1;
      c_s1.determinants = 4;
      c_s1.num_layers = 4;
      c_s1.embed_dim = 64;
      c_s1.num_heads = 2;
      c_s1.heads_dim = 32;
      c_s1.qk_dim = 8;
      c_s1.mlp_hidden_dims = {64};
      c_s1.dense_steps = {1, 2, 3};
      c_s1.use_layer_norm = true;
      c_s1.lowrank_rank = 16;
      c_s1.bias_orbitals = true;
      c_s1.attn_mode = "dense_q";
      c_s1.envelope_sigma_min = 0.05;
      c_s1.use_neural_pair_jastrow = true;
      c_s1.pair_jastrow_scale = 0.5;
      c_s1.jastrow = JastrowKind::kSimpleEE;
      c_s1.feature_layer.rescale_inputs = true;
      c_s1.pair_rbf_profile = "core_resolved";
      c_s1.use_l0_residual = true;
      c_s1.use_mb_jastrow = true;
      c_s1.mb_jastrow_hidden_dim = 48;
      verify_multiref_case<double>(ctx, h2o, c_s1, 6, 1e-11, 1e-10, "V2-Combined-S1-F64", true, true);
      verify_multiref_case<float>(ctx, h2o, c_s1, 6, 2e-4, 3e-3, "V2-Combined-S1-F32", true, true);
      {
        ferminet::cuda::ScopedMatmulPrecision production(
            ctx, ferminet::cuda::MatmulPrecision::kDefaultFp32);
        verify_multiref_case<float>(ctx, h2o, c_s1, 4, 2e-4, 3e-3, "V2-Combined-S1-TC", true, false);
      }
    }
  }

  // Exact determinant gauge recentering (including linear envelope pi scaling) & det_diagnostics:
  {
    NodusFormerConfig c_g;
    c_g.num_layers = 2;
    c_g.embed_dim = 32;
    c_g.mlp_hidden_dims = {32};
    c_g.num_heads = 2;
    c_g.heads_dim = 32;
    c_g.qk_dim = 32;
    c_g.dense_steps = {1};
    c_g.lowrank_rank = 4;
    c_g.determinants = 6;
    c_g.attn_mode = "dense_v";
    c_g.use_det_weights = true;
    c_g.envelope_sigma_min = 0.05;
    c_g.feature_layer.rescale_inputs = true;
    const std::size_t B = 16;
    const std::size_t N = h2o.num_electrons();
    const std::size_t D = 3 * N;

    auto run_gauge_test = [&](auto tag_t, double tol_log, double tol_jet, const char* lbl) {
      using T = decltype(tag_t);
      NodusFormerWavefunction cpu_wf(h2o, c_g, 521);
      perturb_multiref_params(cpu_wf, 523);
      const std::size_t P = cpu_wf.num_params();
      std::vector<double> params(cpu_wf.params_data(), cpu_wf.params_data() + P);
      // Inflate det 0's env_1e/pi & env_lr/pi by 1.8x to mimic pure EK-SPRING runaway
      const auto& lay = cpu_wf.layout();
      const std::size_t na = lay.env_1e_spec.natoms;
      const std::size_t K = c_g.determinants;
      const std::size_t R = c_g.lowrank_rank;
      for (std::size_t ch = 0; ch < lay.active_spin_counts.size(); ++ch) {
        const std::size_t off1 = lay.env_1e_spec.channels[ch].off_pi;
        for (std::size_t a = 0; a < na; ++a)
          for (std::size_t m = 0; m < N; ++m) params[off1 + (a * K + 0) * N + m] *= 1.8;
        const std::size_t offr = lay.env_lr_spec.channels[ch].off_pi;
        for (std::size_t a = 0; a < na; ++a)
          for (std::size_t r = 0; r < R; ++r) params[offr + (a * K + 0) * R + r] *= 1.8;
      }
      const double pi0_before =
          std::abs(params[lay.env_1e_spec.channels[0].off_pi]);
      cpu_wf.set_params(params.data());
      GpuNodusFormer<T> gpu_wf(ctx, cpu_wf);
      const auto h_R = cast_vec<T>(make_walkers(h2o, B, 541));
      DeviceBuffer<T> d_R(B * D), d_s(B), d_l(B), d_g(B * D), d_lap(B);
      d_R.upload(h_R.data(), B * D, ctx.stream());

      gpu_wf.eval_jet_batch(ctx, B, d_R.data(), d_s.data(), d_l.data(), d_g.data(), d_lap.data());
      const auto l0 = download_as_double(ctx, d_l);
      const auto g0 = download_as_double(ctx, d_g);
      const auto lap0 = download_as_double(ctx, d_lap);
      const auto diag0 = gpu_wf.det_diagnostics(ctx);
      CHECK_COND(diag0.num_walkers == B && diag0.num_dets == K, std::string("Gauge-") + lbl + " diag0 dims");

      // Exact gauge recentering (floor=0, hold_alpha_zero=false) must preserve Psi up to global const!
      const auto plan = gpu_wf.recenter_det_gauge(ctx, 0.0, false, 0.0);
      CHECK_COND(plan.applied && plan.scale_env_1e && plan.scale_env_lr,
                 std::string("Gauge-") + lbl + " applied + env_pi");
      // #13 fix #1: det_diagnostics() immediately after recenter (BEFORE next eval_jet_batch)
      // must already match the shifted raw log-dets!
      const auto diag_imm = gpu_wf.det_diagnostics(ctx);
      gpu_wf.eval_jet_batch(ctx, B, d_R.data(), d_s.data(), d_l.data(), d_g.data(), d_lap.data());
      const auto l1 = download_as_double(ctx, d_l);
      const auto g1 = download_as_double(ctx, d_g);
      const auto lap1 = download_as_double(ctx, d_lap);
      const auto diag1 = gpu_wf.det_diagnostics(ctx);
      const double err_imm_ld = max_rel_or_abs_diff(
          diag_imm.det_median_logdets.data(), diag1.det_median_logdets.data(), K);
      const double err_imm_keff = std::abs(diag_imm.k_eff_walker - diag1.k_eff_walker);
      CHECK_COND(err_imm_ld < tol_jet && err_imm_keff < 1e-3,
                 std::string("Gauge-") + lbl + " immediate post-recenter det_diagnostics parity");
      std::vector<double> p1(P);
      gpu_wf.download_params(ctx, p1.data());
      const double pi0_after = std::abs(p1[lay.env_1e_spec.channels[0].off_pi]);

      double shift = 0.0;
      for (std::size_t b = 0; b < B; ++b) shift += (l1[b] - l0[b]);
      shift /= static_cast<double>(B);
      double err_l = 0.0;
      for (std::size_t b = 0; b < B; ++b) err_l = std::max(err_l, std::abs((l1[b] - l0[b]) - shift));
      const double err_g = max_rel_or_abs_diff(g1.data(), g0.data(), B * D);
      const double err_lap = max_rel_or_abs_diff(lap1.data(), lap0.data(), B);
      double raw_spread0 = *std::max_element(diag0.det_median_logdets.begin(), diag0.det_median_logdets.end()) -
                           *std::min_element(diag0.det_median_logdets.begin(), diag0.det_median_logdets.end());
      double raw_spread1 = *std::max_element(diag1.det_median_logdets.begin(), diag1.det_median_logdets.end()) -
                           *std::min_element(diag1.det_median_logdets.begin(), diag1.det_median_logdets.end());
      std::printf("[DET-GAUGE %s] dlog=%.2e dgrad=%.2e dlap=%.2e imm_ld=%.2e | spread %.2f->%.2f | env_pi0 %.3f->%.3f\n",
                  lbl, err_l, err_g, err_lap, err_imm_ld, raw_spread0, raw_spread1, pi0_before, pi0_after);
      CHECK_COND(err_l < tol_log, std::string("Gauge-") + lbl + " log invariance");
      CHECK_COND(err_g < tol_jet, std::string("Gauge-") + lbl + " grad invariance");
      CHECK_COND(err_lap < tol_jet, std::string("Gauge-") + lbl + " lap invariance");
      CHECK_COND(raw_spread1 < 0.2 * raw_spread0 && pi0_after < pi0_before,
                 std::string("Gauge-") + lbl + " spread & env_pi shrunk");

      // #13 fix #3: EMA buffer (mode=1) computes its own amax + applies floor/pull cleanly.
      {
        std::vector<T> h_ema = cast_vec<T>(p1);
        for (std::size_t k = 0; k < K; ++k) {
          h_ema[lay.off_det_log_weights + k] = static_cast<T>(2.5 - 1.2 * static_cast<double>(k));
        }
        DeviceBuffer<T> d_ema(P);
        d_ema.upload(h_ema.data(), P, ctx.stream());
        auto plan_ema = plan;
        plan_ema.floor = -3.0;
        plan_ema.pull = 0.0;
        gpu_wf.apply_det_gauge_to_buffer(ctx, d_ema.data(), plan_ema, /*mode=*/1);
        const auto ema_after = download_as_double(ctx, d_ema);
        double ema_max = -1e300, ema_min = 1e300;
        for (std::size_t k = 0; k < K; ++k) {
          const double v = ema_after[lay.off_det_log_weights + k];
          ema_max = std::max(ema_max, v);
          ema_min = std::min(ema_min, v);
        }
        CHECK_COND(std::abs(ema_max) < tol_jet && ema_min >= -3.0 - tol_jet,
                   std::string("Gauge-") + lbl + " EMA mode=1 own amax & floor");
      }

      // Warmup mode: hold_alpha_zero=true resets alpha to 0 and keeps all dets active
      const auto plan_w = gpu_wf.recenter_det_gauge(ctx, -3.0, true, 0.1);
      CHECK_COND(plan_w.applied, std::string("Gauge-") + lbl + " warmup applied");
      gpu_wf.eval_jet_batch(ctx, B, d_R.data(), d_s.data(), d_l.data(), d_g.data(), d_lap.data());
      const auto diag_w = gpu_wf.det_diagnostics(ctx);
      double max_abs_alpha = 0.0;
      for (double a : diag_w.det_log_weights) max_abs_alpha = std::max(max_abs_alpha, std::abs(a));
      CHECK_COND(max_abs_alpha < 1e-12 && diag_w.active_dets == K,
                 std::string("Gauge-") + lbl + " warmup alpha=0 & all active");
    };
    run_gauge_test(double{}, 1e-11, 1e-10, "F64");
    run_gauge_test(float{}, 5e-5, 5e-4, "F32");

    // DET-GAUGE with normalize_envelope_pi=true + bias_orbitals=true:
    // must NOT scale env_pi, and MUST scale both orbital_1e.w and orbital_1e.b!
    {
      NodusFormerConfig c_gn = c_g;
      c_gn.normalize_envelope_pi = true;
      c_gn.zora_envelope_init = true;
      c_gn.bias_orbitals = true;
      NodusFormerWavefunction cpu_wf(h2o, c_gn, 557);
      perturb_multiref_params(cpu_wf, 563);
      const std::size_t P = cpu_wf.num_params();
      const auto& lay = cpu_wf.layout();
      const std::size_t K = c_gn.determinants;
      // Set non-zero orbital_1e biases so missing bias scaling would break gauge invariance!
      {
        std::vector<double> p0(cpu_wf.params_data(), cpu_wf.params_data() + P);
        for (const auto& o1 : lay.orbital_1e) {
          if (o1.has_bias) {
            for (std::size_t j = 0; j < K * N; ++j) {
              p0[o1.off_b + j] = 0.25 * std::sin(0.7 * static_cast<double>(j) + 0.3);
            }
          }
        }
        cpu_wf.set_params(p0.data());
      }
      const double pi0_before = cpu_wf.params_data()[lay.env_1e_spec.channels[0].off_pi];
      GpuNodusFormer<double> gpu_wf(ctx, cpu_wf);
      const auto h_R = make_walkers(h2o, B, 569);
      DeviceBuffer<double> d_R(B * D), d_s(B), d_l(B), d_g(B * D), d_lap(B);
      d_R.upload(h_R.data(), B * D, ctx.stream());
      gpu_wf.eval_jet_batch(ctx, B, d_R.data(), d_s.data(), d_l.data(), d_g.data(), d_lap.data());
      const auto l0 = download_as_double(ctx, d_l);
      const auto g0 = download_as_double(ctx, d_g);
      const auto lap0 = download_as_double(ctx, d_lap);
      const auto plan = gpu_wf.recenter_det_gauge(ctx, 0.0, false, 0.0);
      CHECK_COND(plan.applied && !plan.scale_env_1e && !plan.scale_env_lr,
                 "Gauge-PiNorm-F64 applied without scaling env_pi");
      const auto diag_imm = gpu_wf.det_diagnostics(ctx);
      gpu_wf.eval_jet_batch(ctx, B, d_R.data(), d_s.data(), d_l.data(), d_g.data(), d_lap.data());
      const auto l1 = download_as_double(ctx, d_l);
      const auto g1 = download_as_double(ctx, d_g);
      const auto lap1 = download_as_double(ctx, d_lap);
      const auto diag1 = gpu_wf.det_diagnostics(ctx);
      std::vector<double> p1(P);
      gpu_wf.download_params(ctx, p1.data());
      const double pi0_after = p1[lay.env_1e_spec.channels[0].off_pi];
      double shift = 0.0;
      for (std::size_t b = 0; b < B; ++b) shift += (l1[b] - l0[b]);
      shift /= static_cast<double>(B);
      double err_l = 0.0;
      for (std::size_t b = 0; b < B; ++b) err_l = std::max(err_l, std::abs((l1[b] - l0[b]) - shift));
      const double err_g = max_rel_or_abs_diff(g1.data(), g0.data(), B * D);
      const double err_lap = max_rel_or_abs_diff(lap1.data(), lap0.data(), B);
      const double err_imm = max_rel_or_abs_diff(
          diag_imm.det_median_logdets.data(), diag1.det_median_logdets.data(), K);
      std::printf("[DET-GAUGE-PINORM F64] dlog=%.2e dgrad=%.2e dlap=%.2e imm_ld=%.2e | pi0_diff=%.1e\n",
                  err_l, err_g, err_lap, err_imm, std::abs(pi0_after - pi0_before));
      CHECK_COND(pi0_after == pi0_before, "Gauge-PiNorm-F64 env_pi unchanged");
      CHECK_COND(err_l < 1e-11 && err_g < 1e-10 && err_lap < 1e-10 && err_imm < 1e-10,
                 "Gauge-PiNorm-F64 exact invariance & immediate det_diagnostics");
    }

    // DET-GAUGE with normalize_lowrank_heads=true:
    // (a) + normalize_envelope_pi=true  => no scalable factor in P@V => must cleanly abort (`applied=false`)!
    // (b) + normalize_envelope_pi=false => must scale env_lr/pi by full s_k, leave olr & lv untouched, and stay gauge-invariant!
    {
      NodusFormerConfig c_lr_abort = c_g;
      c_lr_abort.normalize_envelope_pi = true;
      c_lr_abort.normalize_lowrank_heads = true;
      NodusFormerWavefunction cpu_ab(h2o, c_lr_abort, 571);
      perturb_multiref_params(cpu_ab, 577);
      const std::size_t P_ab = cpu_ab.num_params();
      std::vector<double> p_ab0(cpu_ab.params_data(), cpu_ab.params_data() + P_ab);
      GpuNodusFormer<double> gpu_ab(ctx, cpu_ab);
      const auto h_R = make_walkers(h2o, B, 587);
      DeviceBuffer<double> d_R(B * D), d_s(B), d_l(B), d_g(B * D), d_lap(B);
      d_R.upload(h_R.data(), B * D, ctx.stream());
      gpu_ab.eval_jet_batch(ctx, B, d_R.data(), d_s.data(), d_l.data(), d_g.data(), d_lap.data());
      const auto plan_ab = gpu_ab.recenter_det_gauge(ctx, 0.0, false, 0.0);
      std::vector<double> p_ab1(P_ab);
      gpu_ab.download_params(ctx, p_ab1.data());
      CHECK_COND(!plan_ab.applied && !plan_ab.scale_lr_heads && !plan_ab.scale_env_lr,
                 "Gauge-LrNorm+PiNorm-F64 must abort cleanly");
      CHECK_COND(max_rel_or_abs_diff(p_ab1.data(), p_ab0.data(), P_ab) == 0.0,
                 "Gauge-LrNorm+PiNorm-F64 params unchanged on abort");

      NodusFormerConfig c_lr_ok = c_g;
      c_lr_ok.normalize_envelope_pi = false;
      c_lr_ok.normalize_lowrank_heads = true;
      NodusFormerWavefunction cpu_ok(h2o, c_lr_ok, 593);
      perturb_multiref_params(cpu_ok, 599);
      const std::size_t P_ok = cpu_ok.num_params();
      const auto& lay_ok = cpu_ok.layout();
      const std::size_t K_ok = c_lr_ok.determinants;
      std::vector<double> p_ok0(cpu_ok.params_data(), cpu_ok.params_data() + P_ok);
      GpuNodusFormer<double> gpu_ok(ctx, cpu_ok);
      gpu_ok.eval_jet_batch(ctx, B, d_R.data(), d_s.data(), d_l.data(), d_g.data(), d_lap.data());
      const auto l0 = download_as_double(ctx, d_l);
      const auto g0 = download_as_double(ctx, d_g);
      const auto lap0 = download_as_double(ctx, d_lap);
      const auto plan_ok = gpu_ok.recenter_det_gauge(ctx, 0.0, false, 0.0);
      CHECK_COND(plan_ok.applied && !plan_ok.scale_lr_heads && plan_ok.scale_env_lr,
                 "Gauge-LrNorm-Only-F64 applied via env_lr without scaling olr/lv");
      const auto diag_imm = gpu_ok.det_diagnostics(ctx);
      gpu_ok.eval_jet_batch(ctx, B, d_R.data(), d_s.data(), d_l.data(), d_g.data(), d_lap.data());
      const auto l1 = download_as_double(ctx, d_l);
      const auto g1 = download_as_double(ctx, d_g);
      const auto lap1 = download_as_double(ctx, d_lap);
      const auto diag1 = gpu_ok.det_diagnostics(ctx);
      std::vector<double> p_ok1(P_ok);
      gpu_ok.download_params(ctx, p_ok1.data());
      double olr_diff = 0.0;
      for (const auto& olr : lay_ok.orbital_lr) {
        olr_diff = std::max(
            olr_diff, max_rel_or_abs_diff(p_ok1.data() + olr.off_w, p_ok0.data() + olr.off_w,
                                          olr.in_dim * olr.out_dim));
      }
      const double lv_diff = max_rel_or_abs_diff(p_ok1.data() + lay_ok.off_lowrank_v,
                                                 p_ok0.data() + lay_ok.off_lowrank_v,
                                                 K_ok * c_lr_ok.lowrank_rank * N);
      double shift = 0.0;
      for (std::size_t b = 0; b < B; ++b) shift += (l1[b] - l0[b]);
      shift /= static_cast<double>(B);
      double err_l = 0.0;
      for (std::size_t b = 0; b < B; ++b) err_l = std::max(err_l, std::abs((l1[b] - l0[b]) - shift));
      const double err_g = max_rel_or_abs_diff(g1.data(), g0.data(), B * D);
      const double err_lap = max_rel_or_abs_diff(lap1.data(), lap0.data(), B);
      const double err_imm = max_rel_or_abs_diff(
          diag_imm.det_median_logdets.data(), diag1.det_median_logdets.data(), K_ok);
      std::printf(
          "[DET-GAUGE-LRNORM F64] abort_ok=1 | dlog=%.2e dgrad=%.2e dlap=%.2e imm_ld=%.2e | "
          "olr_diff=%.1e lv_diff=%.1e\n",
          err_l, err_g, err_lap, err_imm, olr_diff, lv_diff);
      CHECK_COND(olr_diff == 0.0 && lv_diff == 0.0, "Gauge-LrNorm-Only-F64 olr & lv unchanged");
      CHECK_COND(err_l < 1e-11 && err_g < 1e-10 && err_lap < 1e-10 && err_imm < 1e-10,
                 "Gauge-LrNorm-Only-F64 exact invariance & immediate det_diagnostics");
    }
  }

  // 11f) MR-NodusFormer v2 P0 Regression Suite:
  //      P0-1 analytic J_eN (OBC + metric), P0-2 fast valgrad ZORA, P0-3 normalize_envelope_pi +
  //      zora_envelope_init (incl. incremental SE-MH & pretrain MSE), P0-4 lowrank_v_kfac_kronecker.
  {
    // P0-A: normalize_envelope_pi + zora_envelope_init standalone (exercises incremental SE-MH path!)
    NodusFormerConfig c_pi = small_base;
    c_pi.attn_mode = "dense_v";
    c_pi.use_attn_out_proj = true;
    c_pi.use_det_weights = true;
    c_pi.envelope_sigma_min = 0.05;
    c_pi.normalize_envelope_pi = true;
    c_pi.zora_envelope_init = true;
    c_pi.lowrank_rank = 4;
    verify_multiref_case<double>(ctx, h2o, c_pi, 6, 1e-12, 1e-11, "H2O-P0-pi_norm-F64", true, true);
    verify_multiref_case<float>(ctx, h2o, c_pi, 6, 2e-4, 3e-3, "H2O-P0-pi_norm-F32", true, true);

    // P0-B: All 5 P0 flags + zora_features combined (fast OBC ZORA valgrad, J_eN OBC+metric,
    //       pi_norm VJP + pretrain MSE, lowrank_v_kfac_kronecker exact CPU-GPU KFAC Kronecker stats,
    //       JetTape reuse, SE-MH fallback, and CUDA Graph param-mutation replay).
    NodusFormerConfig c_p0 = c_pi;
    c_p0.feature_layer.zora_features = true;
    c_p0.use_en_jastrow = true;
    c_p0.en_jastrow_init_cusp_frac = 0.5;
    c_p0.lowrank_v_kfac_kronecker = true;
    verify_multiref_case<double>(ctx, h2o, c_p0, 6, 1e-12, 1e-11, "H2O-P0-ALL-F64", true, true);
    verify_multiref_case<float>(ctx, h2o, c_p0, 6, 3e-4, 4e-3, "H2O-P0-ALL-F32", true, true);

    // P0-C: Open-shell multi-state (Li 2+1, states=2, active state=1) with all P0 flags.
    NodusFormerConfig c_p0_ms = c_p0;
    c_p0_ms.states = 2;
    c_p0_ms.state_scale = {0.15, -0.35};
    verify_multiref_case<double>(ctx, li_open, c_p0_ms, 5, 1e-12, 1e-11, "Li-P0-ALL-s1-F64", true,
                                 false, 1);

    // P0-D: Production C6H6 S1-v2b shape (42e, L=4, d_g=80, H=2, qk=32, hd=32, R=16, dets=16, P=380042)
    SystemSpec c6h6_p0;
    c6h6_p0.ndim = 3;
    c6h6_p0.atoms = {
        Atom("C", 6, {0.0, 2.63144860, 0.0}),
        Atom("C", 6, {-2.27890135, 1.31572431, 0.0}),
        Atom("C", 6, {-2.27890135, -1.31572431, 0.0}),
        Atom("C", 6, {0.0, -2.63144860, 0.0}),
        Atom("C", 6, {2.27890135, -1.31572431, 0.0}),
        Atom("C", 6, {2.27890135, 1.31572431, 0.0}),
        Atom("H", 1, {-4.04725653, 2.33668464, 0.0}),
        Atom("H", 1, {-4.04725653, -2.33668464, 0.0}),
        Atom("H", 1, {0.0, -4.67336930, 0.0}),
        Atom("H", 1, {4.04725653, -2.33668464, 0.0}),
        Atom("H", 1, {4.04725653, 2.33668464, 0.0}),
        Atom("H", 1, {0.0, 4.67336930, 0.0}),
    };
    c6h6_p0.nspins = {21, 21};
    NodusFormerConfig c_s1v2b;
    c_s1v2b.attn_mode = "dense_v";
    c_s1v2b.determinants = 16;
    c_s1v2b.num_layers = 4;
    c_s1v2b.embed_dim = 80;
    c_s1v2b.num_heads = 2;
    c_s1v2b.heads_dim = 32;
    c_s1v2b.qk_dim = 32;
    c_s1v2b.mlp_hidden_dims = {80};
    c_s1v2b.dense_steps = {1, 2, 3};
    c_s1v2b.use_layer_norm = true;
    c_s1v2b.bias_orbitals = true;
    c_s1v2b.lowrank_rank = 16;
    c_s1v2b.use_attn_out_proj = true;
    c_s1v2b.use_det_weights = true;
    c_s1v2b.envelope_sigma_min = 0.05;
    c_s1v2b.use_neural_pair_jastrow = true;
    c_s1v2b.pair_jastrow_ctx_dim = 16;
    c_s1v2b.pair_jastrow_hidden_dim = 48;
    c_s1v2b.jastrow = JastrowKind::kSimpleEE;
    c_s1v2b.feature_layer.rescale_inputs = true;
    c_s1v2b.feature_layer.zora_features = true;
    c_s1v2b.use_en_jastrow = true;
    c_s1v2b.en_jastrow_init_cusp_frac = 0.5;
    c_s1v2b.normalize_envelope_pi = true;
    c_s1v2b.zora_envelope_init = true;
    c_s1v2b.lowrank_v_kfac_kronecker = true;
    verify_multiref_case<double>(ctx, c6h6_p0, c_s1v2b, 2, 1e-11, 1e-10, "C6H6-S1v2b-P0-F64", true,
                                 false);
    {
      ferminet::cuda::ScopedMatmulPrecision prod(ctx, ferminet::cuda::MatmulPrecision::kDefaultFp32);
      verify_multiref_case<float>(ctx, c6h6_p0, c_s1v2b, 2, 5e-4, 5e-3, "C6H6-S1v2b-P0-TC", true,
                                  false);
    }

    // P0-E: MR-NodusFormer v2-S2 (`d_g=96, d_a=96, H=2, hd=qk=48, o_w=T, R=24|32, K=24`)
    //       Exercises warp-32 `fused_spin_ec_lowrank_traces_r_kernel<T, 24|32>` + `AccumC` `d_a>=96`
    //       `direct_o_add` + `prepare_tape` headroom + odd/unequal spin partition (`CH3` 5+4).
    NodusFormerConfig c_s2r32 = c_s1v2b;
    c_s2r32.determinants = 24;
    c_s2r32.embed_dim = 96;
    c_s2r32.mlp_hidden_dims = {96};
    c_s2r32.heads_dim = 48;
    c_s2r32.qk_dim = 48;
    c_s2r32.lowrank_rank = 32;
    c_s2r32.bias_orbitals = false;
    c_s2r32.lowrank_v_kfac_kronecker = false;
    {
      NodusFormerWavefunction chk_p(c6h6_p0, c_s2r32, 17);
      CHECK_COND(chk_p.num_params() == 779058, "C6H6 S2-v2-R32 exact param count (779,058)");
    }
    verify_multiref_case<double>(ctx, c6h6_p0, c_s2r32, 2, 1e-11, 1e-10, "C6H6-S2v2-R32-F64", true,
                                 false);
    {
      ferminet::cuda::ScopedMatmulPrecision prod(ctx, ferminet::cuda::MatmulPrecision::kDefaultFp32);
      verify_multiref_case<float>(ctx, c6h6_p0, c_s2r32, 2, 5e-4, 5e-3, "C6H6-S2v2-R32-TC", true,
                                  false);

      // Multi-CTA determinism check (`ne=42, R=32, K=24, B=32` => 768 CTAs in R=32 Slater + traces)
      const std::size_t B_r32 = 32;
      const std::size_t D_c6 = 3 * c6h6_p0.num_electrons();
      NodusFormerWavefunction cpu_r32(c6h6_p0, c_s2r32, 811);
      GpuNodusFormer<float> wf_r32(ctx, cpu_r32);
      auto h_R_r32 = cast_vec<float>(make_walkers(c6h6_p0, B_r32, 9103));
      DeviceBuffer<float> d_R_r32(B_r32 * D_c6), d_s(B_r32), d_l(B_r32), d_g(B_r32 * D_c6),
          d_lap1(B_r32), d_lap2(B_r32);
      d_R_r32.upload(h_R_r32.data(), B_r32 * D_c6, ctx.stream());
      wf_r32.eval_jet_batch(ctx, B_r32, d_R_r32.data(), d_s.data(), d_l.data(), d_g.data(),
                            d_lap1.data());
      wf_r32.eval_jet_batch(ctx, B_r32, d_R_r32.data(), d_s.data(), d_l.data(), d_g.data(),
                            d_lap2.data());
      const auto lap1 = download_as_double(ctx, d_lap1);
      const auto lap2 = download_as_double(ctx, d_lap2);
      const double rep_diff = max_rel_or_abs_diff(lap1.data(), lap2.data(), B_r32);
      std::printf("[RACE-REG C6H6-S2v2-R32 K=24 B=32 F32] max_repeat_diff=%.2e\n", rep_diff);
      CHECK_COND(rep_diff < 5e-3, "C6H6-S2v2-R32 K=24 B=32 repeat determinism");
    }

    // R=24 non-power-of-2 rank + d_a=96 AccumC direct_o_add + CUDA Graph param-mutation replay
    NodusFormerConfig c_s2r24 = c_s2r32;
    c_s2r24.num_layers = 2;
    c_s2r24.dense_steps = {1};
    c_s2r24.determinants = 6;
    c_s2r24.lowrank_rank = 24;
    verify_multiref_case<double>(ctx, c6h6_p0, c_s2r24, 2, 1e-11, 1e-10, "C6H6-S2v2-R24-F64", true,
                                 true);
    {
      ferminet::cuda::ScopedMatmulPrecision prod(ctx, ferminet::cuda::MatmulPrecision::kDefaultFp32);
      verify_multiref_case<float>(ctx, c6h6_p0, c_s2r24, 2, 1.5e-3, 5e-3, "C6H6-S2v2-R24-TC", true,
                                  true);
    }

    // Odd-electron unequal-spin (`CH3` 9e = 5+4) with d_a=96 AccumC + R=24/32 spin_ec traces
    NodusFormerConfig c_ch3_r32 = c_s2r24;
    c_ch3_r32.lowrank_rank = 32;
    verify_multiref_case<double>(ctx, ch3_open, c_s2r24, 3, 1e-11, 1e-10, "CH3-9e-da96-R24-F64",
                                 true, true);
    {
      ferminet::cuda::ScopedMatmulPrecision prod(ctx, ferminet::cuda::MatmulPrecision::kDefaultFp32);
      verify_multiref_case<float>(ctx, ch3_open, c_ch3_r32, 3, 5e-4, 5e-3, "CH3-9e-da96-R32-TC",
                                  true, true);
    }

    // P0-F: Scale-Locked Bilinear Backflow (`normalize_lowrank_heads=true`)
    //       Covers incremental SE-MH (`c_lr_se`), Kronecker `orbital_lr` + `lowrank_v` KFAC (`c_lr_all`),
    //       CUDA Graph param-mutation replay, and production `C6H6 S2-v2-R32` (`P=779,058`) F64 + TC!
    NodusFormerConfig c_lr_se = c_pi;
    c_lr_se.normalize_lowrank_heads = true;
    verify_multiref_case<double>(ctx, h2o, c_lr_se, 6, 1e-12, 1e-11, "H2O-P0-lrnorm-F64", true, true);
    verify_multiref_case<float>(ctx, h2o, c_lr_se, 6, 2e-4, 3e-3, "H2O-P0-lrnorm-F32", true, true);

    NodusFormerConfig c_lr_all = c_p0;
    c_lr_all.normalize_lowrank_heads = true;
    verify_multiref_case<double>(ctx, h2o, c_lr_all, 6, 1e-12, 1e-11, "H2O-P0-lrnorm-ALL-F64", true,
                                 true);
    verify_multiref_case<float>(ctx, h2o, c_lr_all, 6, 3e-4, 4e-3, "H2O-P0-lrnorm-ALL-F32", true,
                                true);

    NodusFormerConfig c_s2r32_lr = c_s2r32;
    c_s2r32_lr.normalize_lowrank_heads = true;
    verify_multiref_case<double>(ctx, c6h6_p0, c_s2r32_lr, 2, 1e-11, 1e-10,
                                 "C6H6-S2v2-R32-LRN-F64", true, false);
    {
      ferminet::cuda::ScopedMatmulPrecision prod(ctx, ferminet::cuda::MatmulPrecision::kDefaultFp32);
      verify_multiref_case<float>(ctx, c6h6_p0, c_s2r32_lr, 2, 5e-4, 1e-2,
                                  "C6H6-S2v2-R32-LRN-TC", true, false);
    }
  }
}

}  // namespace

static void run_o3_jet(CudaContext& ctx, bool benchmark) {
  SystemSpec sys;
  sys.ndim = 3;
  sys.atoms = {Atom("O", 8, {0.0, 0.0, 0.0}), Atom("O", 8, {2.054, 0.0, 1.258}),
               Atom("O", 8, {-2.054, 0.0, 1.258})};
  sys.nspins = {12, 12};
  NodusFormerConfig cfg;
  cfg.determinants = 4;
  cfg.qk_dim = 8;
  cfg.lowrank_rank = 16;
  cfg.attn_mode = "hybrid";
  cfg.use_attn_out_proj = true;
  cfg.use_det_weights = true;
  cfg.envelope_sigma_min = 0.05;
  cfg.pair_jastrow_cutoff = 3.5;
  cfg.jastrow = JastrowKind::kSimpleEE;
  cfg.feature_layer.rescale_inputs = true;
  NodusFormerWavefunction cpu(sys, cfg, 42);
  GpuNodusFormer<float> gpu(ctx, cpu);
  constexpr std::size_t B = 128;
  if (const char* size = std::getenv("NF_JET_CHUNK"); benchmark && size) {
    gpu.set_chunk_sizes(0, std::stoul(size), 0);
  }
  const auto D = sys.coord_dim();
  auto x = cast_vec<float>(make_walkers(sys, B, 42));
  DeviceBuffer<float> r(x.size()), result(B * (D + 3));
  r.upload(x.data(), x.size(), ctx.stream());
  auto run = [&] {
    float* y = result.data();
    gpu.eval_jet_batch(ctx, B, r.data(), y, y + B, y + 2 * B, y + (D + 2) * B);
  };
  if (!benchmark) {
    // Compare the automatic derivative chunk against the original 16-walker projection.
    // Exercise calibration, capture and replay before changing the chunk cap.
    for (int i = 0; i < 3; ++i) run();
    const auto actual = download_as_double(ctx, result);
    gpu.set_chunk_sizes(0, 16, 0);
    run();
    const auto ref = download_as_double(ctx, result);
    CHECK_COND(std::equal(ref.begin(), ref.begin() + B, actual.begin()), "O3 Jet signs across chunks");
    auto relative_l2 = [&](std::size_t first, std::size_t end) {
      double err = 0.0, norm = 0.0;
      for (auto i = first; i < end; ++i) {
        const double delta = actual[i] - ref[i];
        err += delta * delta;
        norm += ref[i] * ref[i];
      }
      return std::sqrt(err / norm);
    };
    CHECK_COND(relative_l2(B, 2 * B) < 1e-4, "O3 Jet log amplitude across chunks");
    CHECK_COND(relative_l2(2 * B, (D + 2) * B) < 1e-4, "O3 Jet gradient across chunks");
    CHECK_COND(relative_l2((D + 2) * B, ref.size()) < 1e-4, "O3 Jet Laplacian across chunks");
    return;
  }
  for (int i = 0; i < 10; ++i) run();
  cudaEvent_t start, stop;
  FERMINET_CUDA_CHECK(cudaEventCreate(&start));
  FERMINET_CUDA_CHECK(cudaEventCreate(&stop));
  std::vector<float> times;
  for (int trial = 0; trial < 5; ++trial) {
    FERMINET_CUDA_CHECK(cudaEventRecord(start, ctx.stream()));
    for (int i = 0; i < 10; ++i) run();
    FERMINET_CUDA_CHECK(cudaEventRecord(stop, ctx.stream()));
    FERMINET_CUDA_CHECK(cudaEventSynchronize(stop));
    float ms = 0;
    FERMINET_CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
    times.push_back(ms / 10);
  }
  FERMINET_CUDA_CHECK(cudaEventDestroy(start));
  FERMINET_CUDA_CHECK(cudaEventDestroy(stop));
  std::sort(times.begin(), times.end());
  const auto values = download_as_double(ctx, result);
  CHECK_COND(std::all_of(values.begin(), values.end(), [](double v) { return std::isfinite(v); }),
             "O3 nonfinite Jet");
  std::printf("O3 Jet B=%zu P=%zu chunk=%zu min=%.4f median=%.4f max=%.4f ms\n", B,
              cpu.num_params(), gpu.last_chunk_sizes()[1], times.front(), times[2], times.back());
  if (const char* path = std::getenv("NF_JET_DUMP")) {
    std::ofstream out(path, std::ios::binary);
    out.write(reinterpret_cast<const char*>(values.data()), values.size() * sizeof(double));
    CHECK_COND(out.good(), "O3 dump");
  }
}

void verify_pr55_densev_fast_suite(CudaContext& ctx) {
  auto make_cluster_spec = [](std::size_t n_alpha, std::size_t n_beta) {
    SystemSpec sys;
    sys.ndim = 3;
    sys.nspins = {static_cast<int>(n_alpha), static_cast<int>(n_beta)};
    const std::size_t ne = n_alpha + n_beta;
    if (ne == 1) {
      sys.atoms.emplace_back("H", 1, std::array<double, 3>{0.0, 0.0, 0.0});
      return sys;
    }
    const std::size_t na = std::max<std::size_t>(1, (ne + 5) / 6);
    constexpr double kTwoPi = 6.28318530717958647692;
    const double rad = 2.2 + 0.18 * static_cast<double>(na);
    std::size_t z_rem = ne;
    for (std::size_t a = 0; a < na; ++a) {
      const std::size_t left = na - a;
      const int z = static_cast<int>(std::max<std::size_t>(1, (z_rem + left - 1) / left));
      z_rem = (z_rem > static_cast<std::size_t>(z)) ? (z_rem - static_cast<std::size_t>(z)) : 0;
      const double ang = kTwoPi * static_cast<double>(a) / static_cast<double>(na);
      const double zz = (a % 2 == 0) ? 0.35 : -0.35;
      sys.atoms.emplace_back(z >= 6 ? "C" : "He", z,
                             std::array<double, 3>{rad * std::cos(ang), rad * std::sin(ang), zz});
    }
    return sys;
  };

  auto check_parity_pair = [&](const SystemSpec& sys, const NodusFormerConfig& cfg, std::size_t B,
                               std::uint64_t seed, const char* label, bool run_f64, bool run_f32,
                               bool check_vjp) {
    const std::size_t N = sys.num_electrons(), D = 3 * N;
    const std::vector<double> h_R = make_walkers(sys, B, seed);
    core::Arena arena(256 * 1024 * 1024);
    NodusFormerWavefunction cpu_wf(sys, cfg, 701 + seed % 97);
    const std::size_t n_p = cpu_wf.num_params();
    std::vector<double> weights(B, 1.0 / static_cast<double>(B));

    if (run_f64) {
      std::vector<double> cl(B), cg(B * D), clap(B), cdp(n_p, 0.0);
      for (std::size_t b = 0; b < B; ++b) {
        const JetEvalResult jr = cpu_wf.eval_jet(
            core::ConstMatrixView(h_R.data() + b * D, N, 3), cg.data() + b * D, nullptr, arena);
        cl[b] = jr.psi.log_abs;
        clap[b] = jr.lap_log_abs;
        if (check_vjp) {
          std::vector<double> dp_b(n_p, 0.0);
          cpu_wf.eval_param_grad(core::ConstMatrixView(h_R.data() + b * D, N, 3), dp_b.data(),
                                 nullptr, arena);
          for (std::size_t p = 0; p < n_p; ++p) cdp[p] += weights[b] * dp_b[p];
        }
      }
      GpuNodusFormer<double> wf64(ctx, cpu_wf);
      DeviceBuffer<double> d_R(B * D), d_s(B), d_l(B), d_g(B * D), d_lap(B);
      DeviceBuffer<double> d_sv(B), d_lv(B), d_gv(B * D), d_w(B), d_dp(n_p);
      d_R.upload(h_R.data(), B * D, ctx.stream());
      d_w.upload(weights.data(), B, ctx.stream());
      for (int rep = 0; rep < 3; ++rep) {
        wf64.eval_jet_batch(ctx, B, d_R.data(), d_s.data(), d_l.data(), d_g.data(), d_lap.data());
      }
      wf64.eval_val_grad_batch(ctx, B, d_R.data(), d_sv.data(), d_lv.data(), d_gv.data());
      double edp = 0.0;
      if (check_vjp) {
        wf64.eval_param_grad_batch_view(ctx, B, d_R.data(), d_w.data(), d_dp.data(),
                                        DeviceMatrixView<double>{});
        const auto st = wf64.checkpoint_stats();
        CHECK_COND(st.reused_walkers == B && st.replayed_backbones == 0 &&
                       st.refactored_matrices == 0,
                   std::string("PR55-F64-") + label + " JetTape reuse");
        const auto gdp = download_as_double(ctx, d_dp);
        edp = max_rel_or_abs_diff(gdp.data(), cdp.data(), n_p);
      }
      const auto gl = download_as_double(ctx, d_l);
      const auto gg = download_as_double(ctx, d_g);
      const auto glap = download_as_double(ctx, d_lap);
      const auto gvg = download_as_double(ctx, d_gv);
      const double el = max_rel_or_abs_diff(gl.data(), cl.data(), B);
      const double eg = max_rel_or_abs_diff(gg.data(), cg.data(), B * D);
      const double elap = max_rel_or_abs_diff(glap.data(), clap.data(), B);
      const double evg = max_rel_or_abs_diff(gvg.data(), cg.data(), B * D);
      std::printf("[PR55-EDGE F64 %-20s] log=%.2e grad=%.2e lap=%.2e vg=%.2e dp=%.2e\n", label, el,
                  eg, elap, evg, edp);
      CHECK_COND(el < 1e-11, std::string("PR55-F64-") + label + " log");
      CHECK_COND(eg < 1e-10, std::string("PR55-F64-") + label + " grad");
      CHECK_COND(elap < 1e-10, std::string("PR55-F64-") + label + " lap");
      CHECK_COND(evg < 1e-10, std::string("PR55-F64-") + label + " val_grad");
      if (check_vjp) CHECK_COND(edp < 1e-10, std::string("PR55-F64-") + label + " param_grad");
    }

    if (run_f32) {
      NodusFormerWavefunction cpu_q = cpu_wf;
      std::vector<double> pq(cpu_q.params_data(), cpu_q.params_data() + n_p);
      quantize_to_fp32(pq);
      cpu_q.set_params(pq.data());
      std::vector<double> rq = h_R;
      quantize_to_fp32(rq);
      std::vector<double> wq = weights;
      quantize_to_fp32(wq);
      std::vector<double> clq(B), cgq(B * D), clapq(B), cdpq(n_p, 0.0);
      for (std::size_t b = 0; b < B; ++b) {
        const JetEvalResult jr = cpu_q.eval_jet(
            core::ConstMatrixView(rq.data() + b * D, N, 3), cgq.data() + b * D, nullptr, arena);
        clq[b] = jr.psi.log_abs;
        clapq[b] = jr.lap_log_abs;
        if (check_vjp) {
          std::vector<double> dp_b(n_p, 0.0);
          cpu_q.eval_param_grad(core::ConstMatrixView(rq.data() + b * D, N, 3), dp_b.data(),
                                nullptr, arena);
          for (std::size_t p = 0; p < n_p; ++p) cdpq[p] += wq[b] * dp_b[p];
        }
      }
      GpuNodusFormer<float> wf32(ctx, cpu_q);
      const auto rq_f = cast_vec<float>(rq);
      const auto w_f = cast_vec<float>(wq);
      DeviceBuffer<float> d_R(B * D), d_s(B), d_l(B), d_g(B * D), d_lap(B), d_w(B), d_dp(n_p);
      d_R.upload(rq_f.data(), B * D, ctx.stream());
      d_w.upload(w_f.data(), B, ctx.stream());
      for (int rep = 0; rep < 3; ++rep) {
        wf32.eval_jet_batch(ctx, B, d_R.data(), d_s.data(), d_l.data(), d_g.data(), d_lap.data());
      }
      double edp = 0.0;
      if (check_vjp) {
        wf32.eval_param_grad_batch_view(ctx, B, d_R.data(), d_w.data(), d_dp.data(),
                                        DeviceMatrixView<float>{});
        const auto st = wf32.checkpoint_stats();
        CHECK_COND(st.reused_walkers == B && st.replayed_backbones == 0 &&
                       st.refactored_matrices == 0,
                   std::string("PR55-F32-") + label + " JetTape reuse");
        const auto gdp = download_as_double(ctx, d_dp);
        edp = max_rel_or_abs_diff(gdp.data(), cdpq.data(), n_p);
      }
      const auto gl = download_as_double(ctx, d_l);
      const auto gg = download_as_double(ctx, d_g);
      const auto glap = download_as_double(ctx, d_lap);
      const double el = max_rel_or_abs_diff(gl.data(), clq.data(), B);
      const double eg = max_rel_or_abs_diff(gg.data(), cgq.data(), B * D);
      const double elap = max_rel_or_abs_diff(glap.data(), clapq.data(), B);
      std::printf("[PR55-EDGE F32 %-20s] log=%.2e grad=%.2e lap=%.2e dp=%.2e\n", label, el, eg,
                  elap, edp);
      CHECK_COND(el < 5e-4, std::string("PR55-F32-") + label + " log");
      CHECK_COND(eg < 5e-3, std::string("PR55-F32-") + label + " grad");
      CHECK_COND(elap < 5e-3, std::string("PR55-F32-") + label + " lap");
      if (check_vjp) CHECK_COND(edp < 5e-3, std::string("PR55-F32-") + label + " param_grad");
    }
  };

  // 1) Thin-1e (d_g=64) + Fat-MB (H=4, d_a=96 & 128, Wo=true/false) + dense_v/hybrid + NF-v2
  //    A1/A2/A3 + R=32 on Benzene (42e): exercises cooperative MaxQk=16 scores/attention, 4-kernel
  //    tiled cuBLAS dense_v (ne > 32, hd <= 32), cvec_fp32/cvec_fp64 (C=96/128), TC beta=1 Wo,
  //    spin-packed orbital_lr, res_w (d_g != d_a), JetTape VJP reuse, and CUDA graph replay!
  {
    SystemSpec bz;
    bz.ndim = 3;
    bz.nspins = {21, 21};
    constexpr double kPi = 3.14159265358979323846;
    for (int i = 0; i < 6; ++i) {
      const double a = i * kPi / 3.0;
      bz.atoms.emplace_back("C", 6,
                            std::array<double, 3>{2.636 * std::cos(a), 2.636 * std::sin(a), 0.0});
    }
    for (int i = 0; i < 6; ++i) {
      const double a = i * kPi / 3.0;
      bz.atoms.emplace_back("H", 1,
                            std::array<double, 3>{4.687 * std::cos(a), 4.687 * std::sin(a), 0.0});
    }
    const std::size_t B = 4;
    const std::size_t N = bz.num_electrons(), D = 3 * N;
    const std::vector<double> h_R = make_walkers(bz, B, 20261218ULL);
    core::Arena arena(256 * 1024 * 1024);

    struct ThinFatCase {
      const char* label;
      const char* mode;
      std::size_t hd;
      std::size_t qk;
      bool wo;
    };
    const ThinFatCase cases[] = {
        {"bz42-dv96-Wo", "dense_v", 24, 16, true},
        {"bz42-hyb96-Wo", "hybrid", 24, 16, true},
        {"bz42-dv128-Wo", "dense_v", 32, 16, true},
        {"bz42-dv128-noWo", "dense_v", 32, 8, false},
    };

    for (const auto& tc : cases) {
      NodusFormerConfig cfg;
      cfg.determinants = 8;
      cfg.num_layers = 4;
      cfg.embed_dim = 64;
      cfg.num_heads = 4;
      cfg.heads_dim = tc.hd;
      cfg.qk_dim = tc.qk;
      cfg.mlp_hidden_dims = {64};
      cfg.dense_steps = {1, 2, 3};
      cfg.use_layer_norm = true;
      cfg.lowrank_rank = 32;
      cfg.bias_orbitals = true;
      cfg.envelope.kind = EnvelopeKind::kIsotropic;
      cfg.envelope_sigma_min = 0.05;
      cfg.jastrow = JastrowKind::kSimpleEE;
      cfg.use_neural_pair_jastrow = true;
      cfg.pair_jastrow_ctx_dim = 16;
      cfg.pair_jastrow_hidden_dim = 48;
      cfg.pair_jastrow_scale = 0.5;
      cfg.pair_jastrow_r0 = 3.5;
      cfg.pair_rbf_profile = "core_resolved";
      cfg.use_l0_residual = true;
      cfg.use_mb_jastrow = true;
      cfg.mb_jastrow_hidden_dim = 48;
      cfg.attn_mode = tc.mode;
      cfg.use_attn_out_proj = tc.wo;
      cfg.feature_layer.rescale_inputs = true;

      NodusFormerWavefunction cpu_wf(bz, cfg, 701);
      const std::size_t n_p = cpu_wf.num_params();
      std::vector<double> cl(B), cg(B * D), clap(B), cdp(n_p, 0.0);
      std::vector<double> weights(B, 0.25);
      for (std::size_t b = 0; b < B; ++b) {
        const JetEvalResult jr = cpu_wf.eval_jet(
            core::ConstMatrixView(h_R.data() + b * D, N, 3), cg.data() + b * D, nullptr, arena);
        cl[b] = jr.psi.log_abs;
        clap[b] = jr.lap_log_abs;
        std::vector<double> dp_b(n_p, 0.0);
        cpu_wf.eval_param_grad(core::ConstMatrixView(h_R.data() + b * D, N, 3), dp_b.data(),
                               nullptr, arena);
        for (std::size_t p = 0; p < n_p; ++p) cdp[p] += weights[b] * dp_b[p];
      }

      // FP64: Jet (3x for graph replay), val_grad, and JetTape-reused VJP param_grad
      {
        GpuNodusFormer<double> wf64(ctx, cpu_wf);
        DeviceBuffer<double> d_R(B * D), d_s(B), d_l(B), d_g(B * D), d_lap(B);
        DeviceBuffer<double> d_sv(B), d_lv(B), d_gv(B * D), d_w(B), d_dp(n_p);
        d_R.upload(h_R.data(), B * D, ctx.stream());
        d_w.upload(weights.data(), B, ctx.stream());
        for (int rep = 0; rep < 3; ++rep) {
          wf64.eval_jet_batch(ctx, B, d_R.data(), d_s.data(), d_l.data(), d_g.data(), d_lap.data());
        }
        wf64.eval_val_grad_batch(ctx, B, d_R.data(), d_sv.data(), d_lv.data(), d_gv.data());
        wf64.eval_param_grad_batch_view(ctx, B, d_R.data(), d_w.data(), d_dp.data(),
                                        DeviceMatrixView<double>{});
        const auto st = wf64.checkpoint_stats();
        CHECK_COND(st.reused_walkers == B && st.replayed_backbones == 0 &&
                       st.refactored_matrices == 0,
                   std::string("Thin1eFatMb-F64-") + tc.label + " JetTape reuse");
        const auto gl = download_as_double(ctx, d_l);
        const auto gg = download_as_double(ctx, d_g);
        const auto glap = download_as_double(ctx, d_lap);
        const auto gvg = download_as_double(ctx, d_gv);
        const auto gdp = download_as_double(ctx, d_dp);
        const double el = max_rel_or_abs_diff(gl.data(), cl.data(), B);
        const double eg = max_rel_or_abs_diff(gg.data(), cg.data(), B * D);
        const double elap = max_rel_or_abs_diff(glap.data(), clap.data(), B);
        const double evg = max_rel_or_abs_diff(gvg.data(), cg.data(), B * D);
        const double edp = max_rel_or_abs_diff(gdp.data(), cdp.data(), n_p);
        std::printf("[THIN1E-FATMB F64 %-16s] log=%.2e grad=%.2e lap=%.2e vg=%.2e dp=%.2e\n",
                    tc.label, el, eg, elap, evg, edp);
        CHECK_COND(el < 1e-11, std::string("Thin1eFatMb-F64-") + tc.label + " log");
        CHECK_COND(eg < 1e-10, std::string("Thin1eFatMb-F64-") + tc.label + " grad");
        CHECK_COND(elap < 1e-10, std::string("Thin1eFatMb-F64-") + tc.label + " lap");
        CHECK_COND(evg < 1e-10, std::string("Thin1eFatMb-F64-") + tc.label + " val_grad");
        CHECK_COND(edp < 1e-10, std::string("Thin1eFatMb-F64-") + tc.label + " param_grad");
      }

      // FP32: Jet (3x for graph replay) & JetTape-reused VJP parity vs quantized CPU reference
      {
        NodusFormerWavefunction cpu_q = cpu_wf;
        std::vector<double> pq(cpu_q.params_data(), cpu_q.params_data() + n_p);
        quantize_to_fp32(pq);
        cpu_q.set_params(pq.data());
        std::vector<double> rq = h_R;
        quantize_to_fp32(rq);
        std::vector<double> wq = weights;
        quantize_to_fp32(wq);
        std::vector<double> clq(B), cgq(B * D), clapq(B), cdpq(n_p, 0.0);
        for (std::size_t b = 0; b < B; ++b) {
          const JetEvalResult jr = cpu_q.eval_jet(
              core::ConstMatrixView(rq.data() + b * D, N, 3), cgq.data() + b * D, nullptr, arena);
          clq[b] = jr.psi.log_abs;
          clapq[b] = jr.lap_log_abs;
          std::vector<double> dp_b(n_p, 0.0);
          cpu_q.eval_param_grad(core::ConstMatrixView(rq.data() + b * D, N, 3), dp_b.data(),
                                nullptr, arena);
          for (std::size_t p = 0; p < n_p; ++p) cdpq[p] += wq[b] * dp_b[p];
        }
        GpuNodusFormer<float> wf32(ctx, cpu_q);
        const auto rq_f = cast_vec<float>(rq);
        const auto w_f = cast_vec<float>(wq);
        DeviceBuffer<float> d_R(B * D), d_s(B), d_l(B), d_g(B * D), d_lap(B), d_w(B), d_dp(n_p);
        d_R.upload(rq_f.data(), B * D, ctx.stream());
        d_w.upload(w_f.data(), B, ctx.stream());
        for (int rep = 0; rep < 3; ++rep) {
          wf32.eval_jet_batch(ctx, B, d_R.data(), d_s.data(), d_l.data(), d_g.data(), d_lap.data());
        }
        wf32.eval_param_grad_batch_view(ctx, B, d_R.data(), d_w.data(), d_dp.data(),
                                        DeviceMatrixView<float>{});
        const auto st = wf32.checkpoint_stats();
        CHECK_COND(st.reused_walkers == B && st.replayed_backbones == 0 &&
                       st.refactored_matrices == 0,
                   std::string("Thin1eFatMb-F32-") + tc.label + " JetTape reuse");
        const auto gl = download_as_double(ctx, d_l);
        const auto gg = download_as_double(ctx, d_g);
        const auto glap = download_as_double(ctx, d_lap);
        const auto gdp = download_as_double(ctx, d_dp);
        const double el = max_rel_or_abs_diff(gl.data(), clq.data(), B);
        const double eg = max_rel_or_abs_diff(gg.data(), cgq.data(), B * D);
        const double elap = max_rel_or_abs_diff(glap.data(), clapq.data(), B);
        const double edp = max_rel_or_abs_diff(gdp.data(), cdpq.data(), n_p);
        std::printf("[THIN1E-FATMB F32 %-16s] log=%.2e grad=%.2e lap=%.2e dp=%.2e\n", tc.label, el,
                    eg, elap, edp);
        CHECK_COND(el < 5e-4, std::string("Thin1eFatMb-F32-") + tc.label + " log");
        CHECK_COND(eg < 5e-3, std::string("Thin1eFatMb-F32-") + tc.label + " grad");
        CHECK_COND(elap < 5e-3, std::string("Thin1eFatMb-F32-") + tc.label + " lap");
        CHECK_COND(edp < 5e-3, std::string("Thin1eFatMb-F32-") + tc.label + " param_grad");

        // On bz42-dv128-Wo, also explicitly verify cached vs cold VJP/KFAC/SPRING checkpoint reuse
        // and MatmulPrecision::{kDefaultFp32, kTensorTf32} (exercising SM90 linear_tc<float> skip).
        if (std::string(tc.label) == "bz42-dv128-Wo") {
          verify_checkpoint_case<float>(ctx, bz, cfg, 2, 5e-3, "bz42-dv128-qk16-tiled-F32");
          for (const auto mode :
               {MatmulPrecision::kDefaultFp32, MatmulPrecision::kTensorTf32}) {
            ferminet::cuda::ScopedMatmulPrecision prec_guard(ctx, mode);
            const char* mtag = (mode == MatmulPrecision::kDefaultFp32) ? "DefaultF32" : "TF32";
            // TF32 uses 10-bit mantissa (~1e-3 per GEMM); on 42e Benzene (21x21 Slater cond ~150x)
            // grad/lap errors scale linearly with the ~600x TF32-vs-FP32 mantissa ratio.
            const double tol_l = (mode == MatmulPrecision::kDefaultFp32) ? 5e-4 : 1e-2;
            const double tol_g = (mode == MatmulPrecision::kDefaultFp32) ? 5e-3 : 1.0;
            const double tol_lap = (mode == MatmulPrecision::kDefaultFp32) ? 5e-3 : 1.5;
            wf32.eval_jet_batch(ctx, 2, d_R.data(), d_s.data(), d_l.data(), d_g.data(),
                                d_lap.data());
            const auto ml = download_as_double(ctx, d_l);
            const auto mg = download_as_double(ctx, d_g);
            const auto mlap = download_as_double(ctx, d_lap);
            const double mel = max_rel_or_abs_diff(ml.data(), clq.data(), 2);
            const double meg = max_rel_or_abs_diff(mg.data(), cgq.data(), 2 * D);
            const double melap = max_rel_or_abs_diff(mlap.data(), clapq.data(), 2);
            std::printf("[THIN1E-FATMB %-10s bz42-dv128-Wo] log=%.2e grad=%.2e lap=%.2e\n", mtag,
                        mel, meg, melap);
            CHECK_COND(mel < tol_l, std::string("Thin1eFatMb-") + mtag + " log");
            CHECK_COND(meg < tol_g, std::string("Thin1eFatMb-") + mtag + " grad");
            CHECK_COND(melap < tol_lap, std::string("Thin1eFatMb-") + mtag + " lap");
          }
        }
      }
    }
  }

  // 2) Targeted PR #55 kernel coverage on fast H2O (10e):
  //    - ExactQk=false, MaxQk=16 (qk_dim=12 -> tags 142, 145, dense_v scores tag 147 qk<16)
  //    - hybrid hd=32, qk_dim=16 (tag 143) with both overwrite=false (wo=false) and wo=true
  //    - UseNorm=false with C=96 (WriteSpinEc=true) and C=128 (WriteSpinEc=false)
  //    - C=256 UseNorm=true (verifying c256 SMEM WAR barrier under racecheck)
  {
    SystemSpec h2o;
    h2o.ndim = 3;
    h2o.atoms = {
        Atom("O", 8, {0.0, 0.0, 0.0}),
        Atom("H", 1, {1.430, 1.107, 0.0}),
        Atom("H", 1, {-1.430, 1.107, 0.0}),
    };
    h2o.nspins = {5, 5};

    auto make_h2o_cfg = [](const char* mode, std::size_t hd, std::size_t qk, bool wo, bool use_ln,
                           bool use_mbj, bool use_l0_res, std::size_t dets = 4) {
      NodusFormerConfig cfg;
      cfg.determinants = dets;
      cfg.num_layers = 3;
      cfg.embed_dim = 64;
      cfg.num_heads = 4;
      cfg.heads_dim = hd;
      cfg.qk_dim = qk;
      cfg.mlp_hidden_dims = {64};
      cfg.dense_steps = {1, 2};
      cfg.use_layer_norm = use_ln;
      cfg.lowrank_rank = 16;
      cfg.bias_orbitals = true;
      cfg.envelope.kind = EnvelopeKind::kIsotropic;
      cfg.envelope_sigma_min = 0.05;
      cfg.jastrow = JastrowKind::kSimpleEE;
      cfg.use_neural_pair_jastrow = true;
      cfg.pair_jastrow_ctx_dim = 8;
      cfg.pair_jastrow_hidden_dim = 16;
      cfg.use_l0_residual = use_l0_res;
      cfg.use_mb_jastrow = use_mbj;
      cfg.mb_jastrow_hidden_dim = 16;
      cfg.attn_mode = mode;
      cfg.use_attn_out_proj = wo;
      cfg.feature_layer.rescale_inputs = true;
      return cfg;
    };

    const auto c_qk12 = make_h2o_cfg("hybrid", 24, 12, false, true, false, false);
    verify_multiref_case<double>(ctx, h2o, c_qk12, 3, 1e-11, 1e-10, "H2O-hyb96-qk12-noWo-F64",
                                 true, true);
    verify_multiref_case<float>(ctx, h2o, c_qk12, 3, 3e-4, 3e-3, "H2O-hyb96-qk12-noWo-F32", true,
                                true);

    const auto c_hyb128_nowo = make_h2o_cfg("hybrid", 32, 16, false, true, false, false);
    verify_multiref_case<double>(ctx, h2o, c_hyb128_nowo, 3, 1e-11, 1e-10,
                                 "H2O-hyb128-qk16-noWo-F64", true, true);
    verify_multiref_case<float>(ctx, h2o, c_hyb128_nowo, 3, 3e-4, 3e-3, "H2O-hyb128-qk16-noWo-F32",
                                true, true);

    const auto c_hyb128_wo = make_h2o_cfg("hybrid", 32, 16, true, true, true, true);
    verify_multiref_case<double>(ctx, h2o, c_hyb128_wo, 3, 1e-11, 1e-10, "H2O-hyb128-qk16-Wo-F64",
                                 true, false);
    verify_multiref_case<float>(ctx, h2o, c_hyb128_wo, 3, 3e-4, 3e-3, "H2O-hyb128-qk16-Wo-F32",
                                true, false);
    {
      ferminet::cuda::ScopedMatmulPrecision tf32_guard(ctx, MatmulPrecision::kTensorTf32);
      verify_multiref_case<float>(ctx, h2o, c_hyb128_wo, 3, 5e-3, 8e-2, "H2O-hyb128-qk16-Wo-TF32",
                                  false, false);
    }

    const auto c_noln_96 = make_h2o_cfg("dense_v", 24, 16, true, false, false, false);
    verify_multiref_case<double>(ctx, h2o, c_noln_96, 3, 1e-11, 1e-10, "H2O-dv96-noLN-F64", true,
                                 false);
    verify_multiref_case<float>(ctx, h2o, c_noln_96, 3, 3e-4, 3e-3, "H2O-dv96-noLN-F32", true,
                                false);

    const auto c_noln_128 = make_h2o_cfg("dense_v", 32, 16, false, false, true, true);
    verify_multiref_case<double>(ctx, h2o, c_noln_128, 3, 1e-11, 1e-10, "H2O-dv128-noLN-F64", true,
                                 false);
    verify_multiref_case<float>(ctx, h2o, c_noln_128, 3, 3e-4, 3e-3, "H2O-dv128-noLN-F32", true,
                                false);

    const auto c_c256 = make_h2o_cfg("dense_v", 64, 16, false, true, false, true, 2);
    verify_multiref_case<double>(ctx, h2o, c_c256, 2, 1e-11, 1e-10, "H2O-dv256-LN-F64", true,
                                 false);
    verify_multiref_case<float>(ctx, h2o, c_c256, 2, 5e-4, 5e-3, "H2O-dv256-LN-F32", true, false);
  }

  // 3) Edge shapes: odd ne=33 (D=99 odd tail in cvec_fp64 + tiled FP32 dense_v + cached VJP reuse),
  //    ne=1 (n_upairs=0, D=3 odd tail, qk=12 hybrid), and spin-polarized ne=9 ({9, 0}).
  {
    const SystemSpec sys33 = make_cluster_spec(17, 16);
    NodusFormerConfig cfg33;
    cfg33.determinants = 2;
    cfg33.num_layers = 3;
    cfg33.embed_dim = 64;
    cfg33.num_heads = 4;
    cfg33.heads_dim = 24;
    cfg33.qk_dim = 16;
    cfg33.mlp_hidden_dims = {64};
    cfg33.dense_steps = {1, 2};
    cfg33.use_layer_norm = true;
    cfg33.lowrank_rank = 16;
    cfg33.bias_orbitals = true;
    cfg33.envelope.kind = EnvelopeKind::kIsotropic;
    cfg33.envelope_sigma_min = 0.05;
    cfg33.jastrow = JastrowKind::kSimpleEE;
    cfg33.attn_mode = "dense_v";
    cfg33.use_attn_out_proj = true;
    cfg33.feature_layer.rescale_inputs = true;
    check_parity_pair(sys33, cfg33, 2, 20261233ULL, "ne33-dv96-oddD", true, true, true);
    verify_checkpoint_case<float>(ctx, sys33, cfg33, 2, 5e-3, "ne33-dv96-qk16-tiled-F32");

    const SystemSpec sys1 = make_cluster_spec(1, 0);
    NodusFormerConfig cfg1 = cfg33;
    cfg1.lowrank_rank = 4;
    cfg1.qk_dim = 12;
    cfg1.attn_mode = "hybrid";
    cfg1.use_attn_out_proj = false;
    check_parity_pair(sys1, cfg1, 4, 20261201ULL, "ne1-hyb96-qk12", true, true, true);

    const SystemSpec sys9 = make_cluster_spec(9, 0);
    NodusFormerConfig cfg9 = cfg33;
    check_parity_pair(sys9, cfg9, 3, 20261209ULL, "ne9-pol-dv96", true, true, true);
  }

  // 4) FP64 dense_v >48 KB opt-in dynamic SMEM & monotonic SMEM-shrink regression:
  //    At ne=56, hd=32, qk=16 in FP64: coop_smem = 52736 B > 49152 B and vl_smem = 57344 B > 49152 B.
  //    Constructing and running a smaller ne=53 (coop_smem=50048 B, vl_smem=54272 B) or ne=50
  //    (vl_smem=51200 B) model must NOT shrink cudaFuncAttributeMaxDynamicSharedMemorySize and break
  //    subsequent CUDA graph replay or eager launches of the larger ne=56 model.
  {
    const SystemSpec sys56 = make_cluster_spec(28, 28);
    const SystemSpec sys53 = make_cluster_spec(27, 26);
    const SystemSpec sys50 = make_cluster_spec(25, 25);

    auto run_smem_shrink_test = [&](const SystemSpec& sys_small, bool wo, const char* label) {
      NodusFormerConfig cfg;
      cfg.determinants = 2;
      cfg.num_layers = 2;
      cfg.embed_dim = 64;
      cfg.num_heads = 4;
      cfg.heads_dim = 32;
      cfg.qk_dim = 16;
      cfg.mlp_hidden_dims = {64};
      cfg.dense_steps = {1};
      cfg.use_layer_norm = true;
      cfg.lowrank_rank = 16;
      cfg.bias_orbitals = true;
      cfg.envelope.kind = EnvelopeKind::kIsotropic;
      cfg.envelope_sigma_min = 0.05;
      cfg.jastrow = JastrowKind::kSimpleEE;
      cfg.attn_mode = "dense_v";
      cfg.use_attn_out_proj = wo;
      cfg.feature_layer.rescale_inputs = true;

      const std::size_t B = 2;
      const std::size_t N_big = sys56.num_electrons(), D_big = 3 * N_big;
      const std::size_t N_sm = sys_small.num_electrons(), D_sm = 3 * N_sm;
      const std::vector<double> h_R_big = make_walkers(sys56, B, 20261256ULL + (wo ? 0 : 100));
      const std::vector<double> h_R_sm = make_walkers(sys_small, B, 20261250ULL + (wo ? 0 : 100));
      core::Arena arena(256 * 1024 * 1024);

      NodusFormerWavefunction cpu_big(sys56, cfg, 901);
      NodusFormerWavefunction cpu_sm(sys_small, cfg, 902);
      std::vector<double> cl_big(B), cg_big(B * D_big), clap_big(B);
      std::vector<double> cl_sm(B), cg_sm(B * D_sm), clap_sm(B);
      for (std::size_t b = 0; b < B; ++b) {
        const JetEvalResult jb = cpu_big.eval_jet(
            core::ConstMatrixView(h_R_big.data() + b * D_big, N_big, 3), cg_big.data() + b * D_big,
            nullptr, arena);
        cl_big[b] = jb.psi.log_abs;
        clap_big[b] = jb.lap_log_abs;
        const JetEvalResult js = cpu_sm.eval_jet(
            core::ConstMatrixView(h_R_sm.data() + b * D_sm, N_sm, 3), cg_sm.data() + b * D_sm,
            nullptr, arena);
        cl_sm[b] = js.psi.log_abs;
        clap_sm[b] = js.lap_log_abs;
      }

      // 1) Construct big (ne=56) and capture+replay CUDA graph (>48 KB dynamic SMEM).
      GpuNodusFormer<double> wf_big(ctx, cpu_big);
      DeviceBuffer<double> d_R_big(B * D_big), d_s_big(B), d_l_big(B), d_g_big(B * D_big),
          d_lap_big(B);
      d_R_big.upload(h_R_big.data(), B * D_big, ctx.stream());
      for (int rep = 0; rep < 3; ++rep) {
        wf_big.eval_jet_batch(ctx, B, d_R_big.data(), d_s_big.data(), d_l_big.data(),
                              d_g_big.data(), d_lap_big.data());
      }

      // 2) Construct & run smaller model (ne=53 or ne=50, also >48 KB but strictly smaller SMEM).
      GpuNodusFormer<double> wf_sm(ctx, cpu_sm);
      DeviceBuffer<double> d_R_sm(B * D_sm), d_s_sm(B), d_l_sm(B), d_g_sm(B * D_sm), d_lap_sm(B);
      d_R_sm.upload(h_R_sm.data(), B * D_sm, ctx.stream());
      for (int rep = 0; rep < 3; ++rep) {
        wf_sm.eval_jet_batch(ctx, B, d_R_sm.data(), d_s_sm.data(), d_l_sm.data(), d_g_sm.data(),
                             d_lap_sm.data());
      }
      const auto gl_sm = download_as_double(ctx, d_l_sm);
      const auto gg_sm = download_as_double(ctx, d_g_sm);
      const auto glap_sm = download_as_double(ctx, d_lap_sm);
      const double el_sm = max_rel_or_abs_diff(gl_sm.data(), cl_sm.data(), B);
      const double eg_sm = max_rel_or_abs_diff(gg_sm.data(), cg_sm.data(), B * D_sm);
      const double elap_sm = max_rel_or_abs_diff(glap_sm.data(), clap_sm.data(), B);

      // 3) Replay ne=56 cached graph AND run an eager uncached launch on a distinct buffer.
      wf_big.eval_jet_batch(ctx, B, d_R_big.data(), d_s_big.data(), d_l_big.data(), d_g_big.data(),
                            d_lap_big.data());
      const auto gl_rep = download_as_double(ctx, d_l_big);
      const auto gg_rep = download_as_double(ctx, d_g_big);
      const auto glap_rep = download_as_double(ctx, d_lap_big);

      DeviceBuffer<double> d_R_big2(B * D_big), d_s_big2(B), d_l_big2(B), d_g_big2(B * D_big),
          d_lap_big2(B);
      d_R_big2.upload(h_R_big.data(), B * D_big, ctx.stream());
      wf_big.eval_jet_batch(ctx, B, d_R_big2.data(), d_s_big2.data(), d_l_big2.data(),
                            d_g_big2.data(), d_lap_big2.data());
      const auto gl_eag = download_as_double(ctx, d_l_big2);
      const auto gg_eag = download_as_double(ctx, d_g_big2);
      const auto glap_eag = download_as_double(ctx, d_lap_big2);

      const double el_rep = max_rel_or_abs_diff(gl_rep.data(), cl_big.data(), B);
      const double eg_rep = max_rel_or_abs_diff(gg_rep.data(), cg_big.data(), B * D_big);
      const double elap_rep = max_rel_or_abs_diff(glap_rep.data(), clap_big.data(), B);
      const double el_eag = max_rel_or_abs_diff(gl_eag.data(), cl_big.data(), B);
      const double eg_eag = max_rel_or_abs_diff(gg_eag.data(), cg_big.data(), B * D_big);
      const double elap_eag = max_rel_or_abs_diff(glap_eag.data(), clap_big.data(), B);

      std::printf(
          "[PR55-SMEM F64 %-18s] small(l=%.2e g=%.2e lap=%.2e) "
          "replay(l=%.2e g=%.2e lap=%.2e) eager(l=%.2e g=%.2e lap=%.2e)\n",
          label, el_sm, eg_sm, elap_sm, el_rep, eg_rep, elap_rep, el_eag, eg_eag, elap_eag);
      CHECK_COND(el_sm < 1e-11 && eg_sm < 1e-10 && elap_sm < 1e-10,
                 std::string("PR55-SMEM-") + label + " small parity");
      CHECK_COND(el_rep < 1e-11 && eg_rep < 1e-10 && elap_rep < 1e-10,
                 std::string("PR55-SMEM-") + label + " ne56 graph replay after smaller model");
      CHECK_COND(el_eag < 1e-11 && eg_eag < 1e-10 && elap_eag < 1e-10,
                 std::string("PR55-SMEM-") + label + " ne56 eager after smaller model");
    };

    run_smem_shrink_test(sys53, true, "ne56-vs-ne53-Wo");
    run_smem_shrink_test(sys50, false, "ne56-vs-ne50-noWo");
  }
}

int main(int argc, char** argv) {
  if (ferminet::cuda::device_count() <= 0) {
    std::puts("SKIP: no CUDA GPU");
    return 0;
  }
  if (argc == 2 && std::string(argv[1]) == "--bench-o3-jet") {
    CudaContext ctx;
    ctx.set_matmul_precision(ferminet::cuda::MatmulPrecision::kDefaultFp32);
    run_o3_jet(ctx, true);
    return g_failures ? 1 : 0;
  }
  // Exercise the incremental implementation even for small regression fixtures.
  setenv("FERMINET_SE_FULL_FORWARD", "0", 1);
  bool multiref_only = false;
  bool pr55_only = false;
  for (int i = 1; i < argc; ++i) {
    if (std::string(argv[i]) == "--multiref-only") multiref_only = true;
    if (std::string(argv[i]) == "--pr55-only") pr55_only = true;
  }
  if (pr55_only) {
    CudaContext ctx;
    verify_pr55_densev_fast_suite(ctx);
    if (g_failures > 0) {
      std::cerr << "FAILED: " << g_failures << " check(s) failed!\n";
      return 1;
    }
    std::cout << "ALL CUDA PR55 DENSE-V FAST TESTS PASSED!\n";
    return 0;
  }
  CudaContext ctx;
  const auto precision = ctx.matmul_precision();
  ctx.set_matmul_precision(ferminet::cuda::MatmulPrecision::kDefaultFp32);
  run_o3_jet(ctx, false);
  ctx.set_matmul_precision(precision);
  if (multiref_only) {
    verify_multiref_attention_suite(ctx);
    if (g_failures > 0) {
      std::cerr << "FAILED: " << g_failures << " check(s) failed!\n";
      return 1;
    }
    std::cout << "ALL CUDA MULTIREF NODUSFORMER TESTS PASSED!\n";
    return 0;
  }
  check_large_singular_slater(ctx);

  // 1) Exact JAX FP64 golden verification (FP64 + FP32)
  {
    GoldenCase tc;
    tc.name = "nodusformer_li";
    tc.cfg.attn_mode = "dense_q";
    tc.sys.ndim = 3;
    tc.sys.atoms = {Atom("Li", 3, {0.0, 0.0, 0.0})};
    tc.sys.nspins = {2, 1};
    tc.cfg.determinants = 4;
    tc.cfg.num_layers = 4;
    tc.cfg.embed_dim = 32;
    tc.cfg.num_heads = 4;
    tc.cfg.heads_dim = 8;
    tc.cfg.qk_dim = 4;
    tc.cfg.mlp_hidden_dims = {32};
    tc.cfg.dense_steps = {1, 3};
    tc.cfg.use_layer_norm = true;
    tc.cfg.lowrank_rank = 4;
    tc.cfg.use_neural_pair_jastrow = true;
    tc.cfg.pair_jastrow_ctx_dim = 8;
    tc.cfg.pair_jastrow_hidden_dim = 16;
    tc.cfg.jastrow = JastrowKind::kSimpleEE;
    tc.cfg.feature_layer.rescale_inputs = true;
    tc.tol_f64 = 1e-11;
    tc.tol_f32 = 5e-4;
    run_golden_case_gpu(ctx, tc);
  }
  {
    GoldenCase tc;
    tc.name = "nodusformer_be_noln_nonj";
    tc.cfg.attn_mode = "dense_q";
    tc.sys.ndim = 3;
    tc.sys.atoms = {Atom("Be", 4, {0.0, 0.0, 0.0})};
    tc.sys.nspins = {2, 2};
    tc.cfg.determinants = 4;
    tc.cfg.num_layers = 3;
    tc.cfg.embed_dim = 24;
    tc.cfg.num_heads = 2;
    tc.cfg.heads_dim = 8;
    tc.cfg.qk_dim = 4;
    tc.cfg.mlp_hidden_dims = {24};
    tc.cfg.dense_steps = {1, 2};
    tc.cfg.use_layer_norm = false;
    tc.cfg.lowrank_rank = 3;
    tc.cfg.use_neural_pair_jastrow = false;
    tc.cfg.jastrow = JastrowKind::kNone;
    tc.cfg.bias_orbitals = true;
    tc.cfg.feature_layer.rescale_inputs = false;
    tc.tol_f64 = 1e-11;
    tc.tol_f32 = 5e-4;
    run_golden_case_gpu(ctx, tc);
  }
  {
    GoldenCase tc;
    tc.name = "nodusformer_ch4";
    tc.cfg.attn_mode = "dense_q";
    tc.sys.ndim = 3;
    tc.sys.atoms = {
        Atom("C", 6, {0.0, 0.0, 0.0}),
        Atom("H", 1, {1.18886, 1.18886, 1.18886}),
        Atom("H", 1, {-1.18886, -1.18886, 1.18886}),
        Atom("H", 1, {1.18886, -1.18886, -1.18886}),
        Atom("H", 1, {-1.18886, 1.18886, -1.18886}),
    };
    tc.sys.nspins = {5, 5};
    tc.cfg.determinants = 4;
    tc.cfg.num_layers = 4;
    tc.cfg.embed_dim = 48;
    tc.cfg.num_heads = 4;
    tc.cfg.heads_dim = 8;
    tc.cfg.qk_dim = 4;
    tc.cfg.mlp_hidden_dims = {48};
    tc.cfg.dense_steps = {1, 3};
    tc.cfg.use_layer_norm = true;
    tc.cfg.lowrank_rank = 6;
    tc.cfg.use_neural_pair_jastrow = true;
    tc.cfg.pair_jastrow_ctx_dim = 8;
    tc.cfg.pair_jastrow_hidden_dim = 24;
    tc.cfg.jastrow = JastrowKind::kSimpleEE;
    tc.cfg.feature_layer.rescale_inputs = true;
    tc.tol_f64 = 1e-10;
    tc.tol_f32 = 2e-3;
    run_golden_case_gpu(ctx, tc);
  }
  {
    GoldenCase tc;
    tc.name = "nodusformer_h2o_prod";
    tc.sys.ndim = 3;
    tc.sys.atoms = {
        Atom("O", 8, {0.0, 0.0, 0.0}),
        Atom("H", 1, {0.0, 1.43042809, 1.10715266}),
        Atom("H", 1, {0.0, -1.43042809, 1.10715266}),
    };
    tc.sys.nspins = {5, 5};
    tc.cfg = NodusFormerConfig{};
    tc.cfg.attn_mode = "dense_q";
    tc.cfg.qk_dim = 8;
    tc.cfg.determinants = 8;
    tc.cfg.embed_dim = 64;
    tc.cfg.heads_dim = 16;
    tc.cfg.mlp_hidden_dims = {64};
    tc.cfg.dense_steps = {1, 3};
    tc.cfg.lowrank_rank = 8;
    tc.tol_f64 = 1e-10;
    tc.tol_f32 = 2e-3;
    run_golden_case_gpu(ctx, tc);
  }

  // 2) Full multi-chunk SPRING O + KFAC stats + HF orbital MSE VJP + metric_chol_LT
  {
    SystemSpec ch4;
    ch4.ndim = 3;
    const double d = 1.188;
    ch4.atoms = {
        Atom("C", 6, {0.0, 0.0, 0.0}),
        Atom("H", 1, {+d, +d, +d}),
        Atom("H", 1, {+d, -d, -d}),
        Atom("H", 1, {-d, +d, -d}),
        Atom("H", 1, {-d, -d, +d}),
    };
    ch4.nspins = {5, 5};

    NodusFormerConfig cfg;
    cfg.attn_mode = "dense_q";
    cfg.determinants = 4;
    cfg.num_layers = 4;
    cfg.embed_dim = 32;
    cfg.num_heads = 4;
    cfg.heads_dim = 8;
    cfg.qk_dim = 4;
    cfg.mlp_hidden_dims = {32};
    cfg.dense_steps = {1, 3};
    cfg.use_layer_norm = true;
    cfg.lowrank_rank = 6;
    cfg.use_neural_pair_jastrow = true;
    cfg.pair_jastrow_ctx_dim = 8;
    cfg.pair_jastrow_hidden_dim = 16;
    cfg.jastrow = JastrowKind::kSimpleEE;
    cfg.feature_layer.rescale_inputs = true;

    verify_spring_kfac_pretrain_metric<double>(ctx, ch4, cfg, 24, 1e-10, "CH4-F64");
    verify_spring_kfac_pretrain_metric<float>(ctx, ch4, cfg, 24, 3e-3, "CH4-F32");
  }

  // 3) Large-electron (ne = 40 > 32) block-LU + Jet + val_grad + KFAC parity check
  {
    SystemSpec ar2_40e;
    ar2_40e.ndim = 3;
    ar2_40e.atoms = {
        Atom("Ca", 20, {0.0, 0.0, -1.8}),
        Atom("Ca", 20, {0.0, 0.0, +1.8}),
    };
    ar2_40e.nspins = {20, 20};

    NodusFormerConfig cfg;
    cfg.attn_mode = "dense_q";
    cfg.determinants = 2;
    cfg.num_layers = 2;
    cfg.embed_dim = 32;
    cfg.num_heads = 2;
    cfg.heads_dim = 8;
    cfg.qk_dim = 4;
    cfg.mlp_hidden_dims = {32};
    cfg.dense_steps = {1};
    cfg.use_layer_norm = true;
    cfg.lowrank_rank = 4;
    cfg.use_neural_pair_jastrow = true;
    cfg.pair_jastrow_ctx_dim = 8;
    cfg.pair_jastrow_hidden_dim = 16;
    cfg.jastrow = JastrowKind::kSimpleEE;
    cfg.feature_layer.rescale_inputs = true;

    verify_spring_kfac_pretrain_metric<double>(ctx, ar2_40e, cfg, 4, 1e-9, "Ca2-40e-F64");
    verify_spring_kfac_pretrain_metric<float>(ctx, ar2_40e, cfg, 4, 5e-3, "Ca2-40e-F32");
    verify_fp32_projection_replay(ctx, ar2_40e, cfg);

    cfg.lowrank_rank = 16;
    verify_spring_kfac_pretrain_metric<float>(ctx, ar2_40e, cfg, 4, 5e-3, "Ca2-40e-F32-rank16");
    cfg.determinants = 5;  // Exercise a four-determinant tile and a one-determinant tail.
    verify_spring_kfac_pretrain_metric<double>(ctx, ar2_40e, cfg, 4, 1e-9, "Ca2-40e-F64-tiled");
  }

  // 4) Single-electron batched ratio parity (tiny4, small_slater, lemma, Ne=60, singular recovery, edge configs)
  {
    // 4a. Carbon ccECP valence (ne=4, open-shell 3,1, rank=16 -> tiny4 Slater path)
    SystemSpec c_ccecp;
    c_ccecp.ndim = 3;
    c_ccecp.atoms = {Atom("C", 4, {0.0, 0.0, 0.0})};
    c_ccecp.nspins = {3, 1};
    NodusFormerConfig cfg_4;
    cfg_4.attn_mode = "dense_q";
    cfg_4.determinants = 8;
    cfg_4.num_layers = 4;
    cfg_4.embed_dim = 64;
    cfg_4.num_heads = 4;
    cfg_4.heads_dim = 16;
    cfg_4.qk_dim = 8;
    cfg_4.mlp_hidden_dims = {64};
    cfg_4.dense_steps = {1, 3};
    cfg_4.lowrank_rank = 16;
    cfg_4.use_layer_norm = true;
    cfg_4.use_neural_pair_jastrow = true;
    cfg_4.pair_jastrow_ctx_dim = 16;
    cfg_4.pair_jastrow_hidden_dim = 32;
    cfg_4.jastrow = JastrowKind::kSimpleEE;
    cfg_4.feature_layer.rescale_inputs = true;
    verify_single_electron_batch<double>(ctx, c_ccecp, cfg_4, 16, 4, 12, 1e-11, "c_ccecp-4e-F64");
    verify_single_electron_batch<float>(ctx, c_ccecp, cfg_4, 16, 4, 12, 1e-4, "c_ccecp-4e-F32");

    // 4b. Open-shell multi-atom (ne=7, 4+3, rank=8 -> small_slater path 4 < ne <= rank+1)
    SystemSpec ch3_open;
    ch3_open.ndim = 3;
    ch3_open.atoms = {
        Atom("C", 4, {0.0, 0.0, 0.0}),
        Atom("H", 1, {2.0, 0.0, 0.0}),
        Atom("H", 1, {-1.0, 1.73, 0.0}),
        Atom("H", 1, {-1.0, -1.73, 0.0}),
    };
    ch3_open.nspins = {4, 3};
    NodusFormerConfig cfg_7 = cfg_4;
    cfg_7.determinants = 4;
    cfg_7.lowrank_rank = 8;
    verify_single_electron_batch<double>(ctx, ch3_open, cfg_7, 10, 5, 10, 1e-11, "open7e-small-F64");
    verify_single_electron_batch<float>(ctx, ch3_open, cfg_7, 10, 5, 10, 1e-4, "open7e-small-F32");

    // 4c. Medium use_lemma (ne=20, 10+10, rank=4 -> general rank lemma + walker-tiled dense_attn)
    SystemSpec m20;
    m20.ndim = 3;
    for (int a = 0; a < 5; ++a) {
      const double ang = 2.0 * 3.141592653589793 * a / 5.0;
      m20.atoms.emplace_back("C", 4, std::array<double, 3>{2.8 * std::cos(ang), 2.8 * std::sin(ang), 0.0});
    }
    m20.nspins = {10, 10};
    NodusFormerConfig cfg_20 = cfg_4;
    cfg_20.determinants = 4;
    cfg_20.lowrank_rank = 4;
    verify_single_electron_batch<double>(ctx, m20, cfg_20, 8, 6, 8, 1e-11, "med20e-lemma-F64");
    verify_single_electron_batch<float>(ctx, m20, cfg_20, 8, 6, 8, 1e-4, "med20e-lemma-F32");

    // 4d. Edge configs: noLN + noNJ + kNone + bias_orbitals + 0 dense_steps, and excited state (k_base > 0)
    NodusFormerConfig cfg_edge = cfg_20;
    cfg_edge.use_layer_norm = false;
    cfg_edge.use_neural_pair_jastrow = false;
    cfg_edge.jastrow = JastrowKind::kNone;
    cfg_edge.bias_orbitals = true;
    cfg_edge.dense_steps.reset();
    verify_single_electron_batch<float>(ctx, m20, cfg_edge, 6, 4, 6, 1e-4, "edge-noLN-autoDense-F32");
    cfg_edge.dense_steps = std::vector<std::size_t>{};
    verify_single_electron_batch<double>(ctx, m20, cfg_edge, 6, 4, 6, 1e-11, "edge-noLN-noDense-F64");
    verify_single_electron_batch<float>(ctx, m20, cfg_edge, 6, 4, 6, 1e-4, "edge-noLN-noDense-F32");

    NodusFormerConfig cfg_exc = cfg_20;
    cfg_exc.states = 2;
    cfg_exc.state_scale = {0.25, -0.75};
    cfg_exc.determinants = 4;
    cfg_exc.qk_dim = 4;
    cfg_exc.heads_dim = 8;
    cfg_exc.pair_jastrow_ctx_dim = 8;
    cfg_exc.pair_jastrow_hidden_dim = 16;
    verify_single_electron_batch<double>(ctx, m20, cfg_exc, 6, 4, 6, 1e-11, "exc-state1-grouped-F64", false, 1);
    verify_single_electron_batch<float>(ctx, m20, cfg_exc, 6, 4, 6, 1e-4, "exc-state1-grouped-F32", false, 1);

    // 4e. Large Ne=60 multi-atom (rank=16, qk=8, v=16) + exact singular base Slater recovery!
    SystemSpec c12h12_60;
    c12h12_60.ndim = 3;
    for (int a = 0; a < 12; ++a) {
      const double ang = 2.0 * 3.141592653589793 * a / 12.0;
      c12h12_60.atoms.emplace_back("C", 4, std::array<double, 3>{5.2 * std::cos(ang), 5.2 * std::sin(ang), 0.0});
      c12h12_60.atoms.emplace_back("H", 1, std::array<double, 3>{7.2 * std::cos(ang), 7.2 * std::sin(ang), 0.0});
    }
    c12h12_60.nspins = {30, 30};
    NodusFormerConfig cfg_60 = cfg_4;
    cfg_60.determinants = 4;
    cfg_60.lowrank_rank = 16;
    verify_single_electron_batch<double>(ctx, c12h12_60, cfg_60, 4, 6, 12, 1e-11, "c12h12-60e-r16-F64");
    verify_single_electron_batch<float>(ctx, c12h12_60, cfg_60, 4, 6, 12, 1e-4, "c12h12-60e-r16-F32");
    verify_single_electron_batch<double>(ctx, c12h12_60, cfg_60, 3, 4, 8, 1e-11, "c12h12-60e-sing-F64", true);
    verify_single_electron_batch<float>(ctx, c12h12_60, cfg_60, 3, 4, 8, 1e-4, "c12h12-60e-sing-F32", true);

    // 4f. Stage 1 regression: large lowrank_rank=40 SMEM pre-check fallback parity (L4/T4 safe!).
    SystemSpec m44;
    m44.ndim = 3;
    for (int a = 0; a < 11; ++a) {
      const double ang = 2.0 * 3.141592653589793 * a / 11.0;
      m44.atoms.emplace_back("C", 4, std::array<double, 3>{4.2 * std::cos(ang), 4.2 * std::sin(ang), 0.0});
    }
    m44.nspins = {22, 22};
    NodusFormerConfig cfg_r40 = cfg_20;
    cfg_r40.determinants = 2;
    cfg_r40.lowrank_rank = 40;
    verify_single_electron_batch<double>(ctx, m44, cfg_r40, 2, 2, 4, 1e-11, "m44-rank40-fb-F64");
    verify_single_electron_batch<float>(ctx, m44, cfg_r40, 2, 2, 4, 1e-4, "m44-rank40-fb-F32");
  }

  // 5) Track B1 fast eval_val_grad 60e parity, CUDA Graph replay, singular DGETRI & edge cases
  verify_valgrad_fast_suite(ctx);

  // 6) Stage 3b Lean JetTape reuse across Track B2 HM/TM/tiled/noLN/cross-stream paths
  verify_checkpoint_reuse_suite(ctx);

  // 7) Wide head-dim (`heads_dim > 16`: 24, 32, 48, 64, 96) cooperative Attention Jet parity
  //    (Token-Major + Plane-Major + ne=1 + Lean JetTape reuse across `grid.z` slabs & `saved_out0`).
  {
    SystemSpec ne2_20e;
    ne2_20e.ndim = 3;
    ne2_20e.atoms = {
        Atom("Ne", 10, {0.0, 0.0, -1.5}),
        Atom("Ne", 10, {0.0, 0.0, +1.5}),
    };
    ne2_20e.nspins = {10, 10};

    auto check_wide_hd_impl = [&](auto tag_type, const SystemSpec& sys_in, std::size_t qk,
                                  std::size_t hd, EnvelopeKind env_kind, double tol,
                                  const char* prec, const char* layout_tag) {
      using T = decltype(tag_type);
      NodusFormerConfig cfg;
      cfg.determinants = 4;
      cfg.num_layers = 4;
      cfg.embed_dim = 32;
      cfg.num_heads = 2;
      cfg.qk_dim = qk;
      cfg.heads_dim = hd;
      cfg.mlp_hidden_dims = {32};
      cfg.dense_steps = {1, 3};
      cfg.use_layer_norm = true;
      cfg.lowrank_rank = (sys_in.num_electrons() == 1) ? 1 : 4;
      cfg.use_neural_pair_jastrow = false;
      cfg.jastrow = JastrowKind::kNone;
      cfg.envelope.kind = env_kind;

      const std::size_t B = 4;
      const std::size_t N = sys_in.num_electrons();
      const std::size_t D = 3 * N;
      core::Arena arena(32 * 1024 * 1024);

      NodusFormerWavefunction cpu_wf(sys_in, cfg, 42);
      std::vector<double> params(cpu_wf.params_data(),
                                 cpu_wf.params_data() + cpu_wf.num_params());
      std::vector<double> h_R = make_walkers(sys_in, B, 2026);
      if constexpr (std::is_same_v<T, float>) {
        quantize_to_fp32(params);
        cpu_wf.set_params(params.data());
        quantize_to_fp32(h_R);
      }
      GpuNodusFormer<T> gpu_wf(ctx, cpu_wf);
      const auto h_R_T = cast_vec<T>(h_R);
      DeviceBuffer<T> d_R(B * D), d_s(B), d_l(B), d_g(B * D), d_lap(B);
      d_R.upload(h_R_T.data(), B * D, ctx.stream());
      gpu_wf.eval_jet_batch(ctx, B, d_R.data(), d_s.data(), d_l.data(), d_g.data(), d_lap.data());
      const auto gl = download_as_double(ctx, d_l);
      const auto gg = download_as_double(ctx, d_g);
      const auto glap = download_as_double(ctx, d_lap);

      std::vector<double> cl(B), cg(B * D), clap(B);
      for (std::size_t b = 0; b < B; ++b) {
        const JetEvalResult jr =
            cpu_wf.eval_jet(core::ConstMatrixView(h_R.data() + b * D, N, 3), cg.data() + b * D,
                            nullptr, arena);
        cl[b] = jr.psi.log_abs;
        clap[b] = jr.lap_log_abs;
      }
      const double el = max_rel_or_abs_diff(gl.data(), cl.data(), B);
      const double eg = max_rel_or_abs_diff(gg.data(), cg.data(), B * D);
      const double elap = max_rel_or_abs_diff(glap.data(), clap.data(), B);
      std::printf("[GPU-WIDE %s %s qk=%zu hd=%3zu] log=%.2e grad=%.2e lap=%.2e\n",
                  prec, layout_tag, qk, hd, el, eg, elap);
      const std::string tag = std::string("Wide-") + prec + "-" + layout_tag + "-qk" +
                              std::to_string(qk) + "-hd" + std::to_string(hd);
      CHECK_COND(el < tol, tag + " log");
      CHECK_COND(eg < tol, tag + " grad");
      CHECK_COND(elap < tol, tag + " lap");
    };

    // Token-Major (`kIsotropic`) wide cooperative parity across all slab & remainder paths:
    for (const auto& [qk, hd] : std::vector<std::pair<std::size_t, std::size_t>>{
             {6, 24}, {8, 32}, {8, 48}, {8, 64}, {8, 96}}) {
      check_wide_hd_impl(double{}, ne2_20e, qk, hd, EnvelopeKind::kIsotropic, 1e-10, "F64", "TM");
      check_wide_hd_impl(float{}, ne2_20e, qk, hd, EnvelopeKind::kIsotropic, 5e-3, "F32", "TM");
    }

    // Plane-Major (`kDiagonal` envelope disables TM) wide cooperative parity including `grid.z > 1`:
    for (const auto& [qk, hd] : std::vector<std::pair<std::size_t, std::size_t>>{
             {8, 32}, {8, 96}}) {
      check_wide_hd_impl(double{}, ne2_20e, qk, hd, EnvelopeKind::kDiagonal, 1e-10, "F64", "PM");
      check_wide_hd_impl(float{}, ne2_20e, qk, hd, EnvelopeKind::kDiagonal, 5e-3, "F32", "PM");
    }

    // Edge case: `ne == 1` (`n_upairs == 0`, zero pair bias) on wide `hd = 32`:
    {
      SystemSpec h_1e;
      h_1e.ndim = 3;
      h_1e.atoms = {Atom("H", 1, {0.0, 0.0, 0.0})};
      h_1e.nspins = {1, 0};
      check_wide_hd_impl(double{}, h_1e, 8, 32, EnvelopeKind::kIsotropic, 1e-10, "F64", "1e-TM");
      check_wide_hd_impl(float{}, h_1e, 8, 32, EnvelopeKind::kIsotropic, 5e-3, "F32", "1e-TM");
    }

    // Lean JetTape checkpoint reuse (`replay=0, LU=0`) on wide `hd = 32` (LN + noLN `saved_out0`)
    // and `hd = 96` (`grid.z == 2`, verifying `blockIdx.z == 0` guard on `saved_probs` + multi-slab
    // `saved_out0` and Plane-Major `saved_probs`):
    {
      NodusFormerConfig cfg_w;
      cfg_w.determinants = 4;
      cfg_w.num_layers = 4;
      cfg_w.embed_dim = 32;
      cfg_w.num_heads = 2;
      cfg_w.qk_dim = 8;
      cfg_w.heads_dim = 32;
      cfg_w.mlp_hidden_dims = {32};
      cfg_w.dense_steps = {1, 3};
      cfg_w.use_layer_norm = true;
      cfg_w.lowrank_rank = 4;
      cfg_w.use_neural_pair_jastrow = false;
      cfg_w.jastrow = JastrowKind::kNone;

      verify_checkpoint_case<float>(ctx, ne2_20e, cfg_w, 4, 5e-3, "20e-wide-hd32-TM-F32");
      verify_checkpoint_case<double>(ctx, ne2_20e, cfg_w, 4, 1e-10, "20e-wide-hd32-TM-F64");

      NodusFormerConfig cfg_w_noln = cfg_w;
      cfg_w_noln.use_layer_norm = false;
      verify_checkpoint_case<float>(ctx, ne2_20e, cfg_w_noln, 4, 5e-3, "20e-wide-hd32-noLN-F32");
      verify_checkpoint_case<double>(ctx, ne2_20e, cfg_w_noln, 4, 1e-10, "20e-wide-hd32-noLN-F64");

      NodusFormerConfig cfg_w96 = cfg_w;
      cfg_w96.heads_dim = 96;
      cfg_w96.use_layer_norm = false;
      verify_checkpoint_case<float>(ctx, ne2_20e, cfg_w96, 4, 5e-3, "20e-wide-hd96-gz2-F32");
      verify_checkpoint_case<double>(ctx, ne2_20e, cfg_w96, 4, 1e-10, "20e-wide-hd96-gz2-F64");

      NodusFormerConfig cfg_w96_pm = cfg_w96;
      cfg_w96_pm.use_layer_norm = true;
      cfg_w96_pm.envelope.kind = EnvelopeKind::kDiagonal;
      verify_checkpoint_case<double>(ctx, ne2_20e, cfg_w96_pm, 4, 1e-10, "20e-wide-hd96-PM-F64");
    }
  }

  // 8) Production default `H=4, qk_dim=8, heads_dim=64 (d_a=256), dense_steps=(1,2,3), k=8, r=16`
  //    parity across compact L0 + compact dense attn + split 3x-FP16 (kBM=32/64, FuseOlr) +
  //    Ozaki-II 16-mod FP64 + wide hd=64 attn bwd + JetTape + noLN + metric_chol_LT!
  {
    ferminet::cuda::ScopedMatmulPrecision production(
        ctx, ferminet::cuda::MatmulPrecision::kDefaultFp32);
    SystemSpec ch4_10e;
    ch4_10e.ndim = 3;
    ch4_10e.atoms = {
        Atom("C", 6, {0.0, 0.0, 0.0}),
        Atom("H", 1, {+1.19, +1.19, +1.19}),
        Atom("H", 1, {+1.19, -1.19, -1.19}),
        Atom("H", 1, {-1.19, +1.19, -1.19}),
        Atom("H", 1, {-1.19, -1.19, +1.19}),
    };
    ch4_10e.nspins = {5, 5};

    SystemSpec c2h4_16e;
    c2h4_16e.ndim = 3;
    c2h4_16e.atoms = {
        Atom("C", 6, {0.0, 0.0, -1.26}),
        Atom("C", 6, {0.0, 0.0, +1.26}),
        Atom("H", 1, {0.0, +1.75, -2.32}),
        Atom("H", 1, {0.0, -1.75, -2.32}),
        Atom("H", 1, {0.0, +1.75, +2.32}),
        Atom("H", 1, {0.0, -1.75, +2.32}),
    };
    c2h4_16e.nspins = {8, 8};

    auto check_prod_c256 = [&](const SystemSpec& sys_in, bool use_ln, bool use_nj, bool with_metric,
                               const char* label) {
      NodusFormerConfig cfg;
      cfg.attn_mode = "dense_q";
      cfg.determinants = 8;
      cfg.num_layers = 4;
      cfg.embed_dim = 256;
      cfg.num_heads = 4;
      cfg.qk_dim = 8;
      cfg.heads_dim = 64;
      cfg.mlp_hidden_dims = {256};
      cfg.dense_steps = {1, 2, 3};
      cfg.use_layer_norm = use_ln;
      cfg.lowrank_rank = 16;
      cfg.use_neural_pair_jastrow = use_nj;
      cfg.jastrow = JastrowKind::kSimpleEE;

      const std::size_t B = 4;
      const std::size_t N = sys_in.num_electrons();
      const std::size_t D = 3 * N;
      core::Arena arena(128 * 1024 * 1024);
      NodusFormerWavefunction cpu_wf(sys_in, cfg, 73);
      std::vector<double> h_R = make_walkers(sys_in, B, 20261209ULL);
      std::vector<double> h_M;
      if (with_metric) {
        h_M.assign(B * N * 9, 0.0);
        for (std::size_t b = 0; b < B; ++b) {
          for (std::size_t e = 0; e < N; ++e) {
            double* L = h_M.data() + (b * N + e) * 9;
            L[0] = 1.05; L[4] = 0.96; L[8] = 1.02;
            L[1] = 0.04; L[2] = -0.03; L[5] = 0.02;
          }
        }
      }

      std::vector<double> cl(B), cg(B * D), clap(B);
      for (std::size_t b = 0; b < B; ++b) {
        const double* mb = with_metric ? (h_M.data() + b * N * 9) : nullptr;
        const JetEvalResult jr =
            cpu_wf.eval_jet(core::ConstMatrixView(h_R.data() + b * D, N, 3), cg.data() + b * D,
                            nullptr, arena, mb);
        cl[b] = jr.psi.log_abs;
        clap[b] = jr.lap_log_abs;
      }

      // FP64 check (< 1e-11 vs CPU!)
      {
        GpuNodusFormer<double> wf64(ctx, cpu_wf);
        DeviceBuffer<double> d_R(B * D), d_s(B), d_l(B), d_g(B * D), d_lap(B);
        DeviceBuffer<double> d_M(with_metric ? B * N * 9 : 1);
        d_R.upload(h_R.data(), B * D, ctx.stream());
        if (with_metric) d_M.upload(h_M.data(), B * N * 9, ctx.stream());
        wf64.eval_jet_batch(ctx, B, d_R.data(), d_s.data(), d_l.data(), d_g.data(), d_lap.data(),
                            with_metric ? d_M.data() : nullptr);
        const auto gl = download_as_double(ctx, d_l);
        const auto gg = download_as_double(ctx, d_g);
        const auto glap = download_as_double(ctx, d_lap);
        const double el = max_rel_or_abs_diff(gl.data(), cl.data(), B);
        const double eg = max_rel_or_abs_diff(gg.data(), cg.data(), B * D);
        const double elap = max_rel_or_abs_diff(glap.data(), clap.data(), B);
        std::printf("[GPU-PROD-C256 F64 %-16s] log=%.2e grad=%.2e lap=%.2e\n", label, el, eg, elap);
        CHECK_COND(el < 1e-11, std::string("ProdC256-F64-") + label + " log");
        CHECK_COND(eg < 1e-10, std::string("ProdC256-F64-") + label + " grad");
        CHECK_COND(elap < 1e-10, std::string("ProdC256-F64-") + label + " lap");
      }

      // FP32 check (split 3x-FP16 + FuseOlr!)
      {
        NodusFormerWavefunction cpu_q = cpu_wf;
        std::vector<double> pq(cpu_q.params_data(), cpu_q.params_data() + cpu_q.num_params());
        quantize_to_fp32(pq);
        cpu_q.set_params(pq.data());
        std::vector<double> rq = h_R;
        quantize_to_fp32(rq);
        std::vector<double> mq = h_M;
        if (with_metric) quantize_to_fp32(mq);
        std::vector<double> clq(B), cgq(B * D), clapq(B);
        for (std::size_t b = 0; b < B; ++b) {
          const double* mb = with_metric ? (mq.data() + b * N * 9) : nullptr;
          const JetEvalResult jr =
              cpu_q.eval_jet(core::ConstMatrixView(rq.data() + b * D, N, 3), cgq.data() + b * D,
                             nullptr, arena, mb);
          clq[b] = jr.psi.log_abs;
          clapq[b] = jr.lap_log_abs;
        }
        GpuNodusFormer<float> wf32(ctx, cpu_q);
        const auto rq_f = cast_vec<float>(rq);
        DeviceBuffer<float> d_R(B * D), d_s(B), d_l(B), d_g(B * D), d_lap(B);
        DeviceBuffer<float> d_M(with_metric ? B * N * 9 : 1);
        d_R.upload(rq_f.data(), B * D, ctx.stream());
        if (with_metric) {
          const auto mq_f = cast_vec<float>(mq);
          d_M.upload(mq_f.data(), B * N * 9, ctx.stream());
        }
        wf32.eval_jet_batch(ctx, B, d_R.data(), d_s.data(), d_l.data(), d_g.data(), d_lap.data(),
                            with_metric ? d_M.data() : nullptr);
        const auto gl = download_as_double(ctx, d_l);
        const auto gg = download_as_double(ctx, d_g);
        const auto glap = download_as_double(ctx, d_lap);
        const double el = max_rel_or_abs_diff(gl.data(), clq.data(), B);
        const double eg = max_rel_or_abs_diff(gg.data(), cgq.data(), B * D);
        const double elap = max_rel_or_abs_diff(glap.data(), clapq.data(), B);
        std::printf("[GPU-PROD-C256 F32 %-16s] log=%.2e grad=%.2e lap=%.2e\n", label, el, eg, elap);
        CHECK_COND(el < 5e-4, std::string("ProdC256-F32-") + label + " log");
        CHECK_COND(eg < 5e-3, std::string("ProdC256-F32-") + label + " grad");
        CHECK_COND(elap < 5e-3, std::string("ProdC256-F32-") + label + " lap");
      }

      // JetTape + wide hd=64 attn bwd check (when !with_metric)
      if (!with_metric) {
        verify_checkpoint_case<double>(ctx, sys_in, cfg, B, 1e-10,
                                       std::string("prod-c256-") + label + "-F64");
        verify_checkpoint_case<float>(ctx, sys_in, cfg, B, 5e-3,
                                      std::string("prod-c256-") + label + "-F32");
      }
    };

    check_prod_c256(ch4_10e, true, true, false, "CH4-LN-NJ");
    check_prod_c256(ch4_10e, false, false, true, "CH4-noLN-M");
    check_prod_c256(c2h4_16e, true, true, false, "C2H4-LN-NJ");

    // 8b) PR #30 default `det=16, rank=16, hd=64, dense=(1,2,3)` (`N_olr=256 FuseOlr + FuseWqa`),
    //     `bias_orbitals=true`, `CUDA Graph` replay + weight-update safety, `C_ccecp 4e`, and
    //     explicit `NaN` propagation in BOTH FP32 (`3x-FP16`) and FP64 (`Ozaki-II`).
    auto check_v2_features = [&](const SystemSpec& sys_in, bool bias_orb, const char* label) {
      NodusFormerConfig cfg;  // PR #30 defaults: det=16, rank=16, hd=64, dense=(1,2,3)
      cfg.attn_mode = "dense_q";
      cfg.qk_dim = 8;
      cfg.lowrank_rank = 16;
      cfg.bias_orbitals = bias_orb;
      const std::size_t B = 4;
      const std::size_t N = sys_in.num_electrons();
      const std::size_t D = 3 * N;
      core::Arena arena(128 * 1024 * 1024);
      NodusFormerWavefunction cpu_wf(sys_in, cfg, 91);
      std::vector<double> h_R = make_walkers(sys_in, B, 20261210ULL);
      std::vector<double> cl(B), cg(B * D), clap(B);
      for (std::size_t b = 0; b < B; ++b) {
        const JetEvalResult jr =
            cpu_wf.eval_jet(core::ConstMatrixView(h_R.data() + b * D, N, 3), cg.data() + b * D,
                            nullptr, arena);
        cl[b] = jr.psi.log_abs;
        clap[b] = jr.lap_log_abs;
      }

      // FP64: 3 calls (eager -> capture -> graph replay) + weight update under graph replay!
      {
        GpuNodusFormer<double> wf64(ctx, cpu_wf);
        DeviceBuffer<double> d_R(B * D), d_s(B), d_l(B), d_g(B * D), d_lap(B);
        d_R.upload(h_R.data(), B * D, ctx.stream());
        for (int rep = 0; rep < 3; ++rep) {
          wf64.eval_jet_batch(ctx, B, d_R.data(), d_s.data(), d_l.data(), d_g.data(), d_lap.data());
        }
        const auto gl = download_as_double(ctx, d_l);
        const auto gg = download_as_double(ctx, d_g);
        const auto glap = download_as_double(ctx, d_lap);
        const double el = max_rel_or_abs_diff(gl.data(), cl.data(), B);
        const double eg = max_rel_or_abs_diff(gg.data(), cg.data(), B * D);
        const double elap = max_rel_or_abs_diff(glap.data(), clap.data(), B);
        std::printf("[GPU-V2-DEF16 F64 %-16s] log=%.2e grad=%.2e lap=%.2e\n", label, el, eg, elap);
        CHECK_COND(el < 1e-11, std::string("V2Def16-F64-") + label + " log");
        CHECK_COND(eg < 1e-10, std::string("V2Def16-F64-") + label + " grad");
        CHECK_COND(elap < 1e-10, std::string("V2Def16-F64-") + label + " lap");

        // Verify NaN coordinate propagates as NaN (never silently zeroed by Ozaki-II!)
        std::vector<double> h_R_nan = h_R;
        h_R_nan[0] = std::numeric_limits<double>::quiet_NaN();
        d_R.upload(h_R_nan.data(), B * D, ctx.stream());
        wf64.eval_jet_batch(ctx, B, d_R.data(), d_s.data(), d_l.data(), d_g.data(), d_lap.data());
        const auto nl = download_as_double(ctx, d_l);
        const auto nlap = download_as_double(ctx, d_lap);
        CHECK_COND(std::isnan(nl[0]) && std::isnan(nlap[0]),
                   std::string("V2Def16-F64-") + label + " NaN propagation");
        CHECK_COND(std::isfinite(nl[1]) && std::isfinite(nlap[1]),
                   std::string("V2Def16-F64-") + label + " finite walker unaffected");
      }

      // FP32: 3 calls (graph replay) + weight update parity + NaN propagation!
      {
        NodusFormerWavefunction cpu_q = cpu_wf;
        std::vector<double> pq(cpu_q.params_data(), cpu_q.params_data() + cpu_q.num_params());
        quantize_to_fp32(pq);
        cpu_q.set_params(pq.data());
        std::vector<double> rq = h_R;
        quantize_to_fp32(rq);
        std::vector<double> clq(B), cgq(B * D), clapq(B);
        for (std::size_t b = 0; b < B; ++b) {
          const JetEvalResult jr =
              cpu_q.eval_jet(core::ConstMatrixView(rq.data() + b * D, N, 3), cgq.data() + b * D,
                             nullptr, arena);
          clq[b] = jr.psi.log_abs;
          clapq[b] = jr.lap_log_abs;
        }
        GpuNodusFormer<float> wf32(ctx, cpu_q);
        const auto rq_f = cast_vec<float>(rq);
        DeviceBuffer<float> d_R(B * D), d_s(B), d_l(B), d_g(B * D), d_lap(B);
        d_R.upload(rq_f.data(), B * D, ctx.stream());
        for (int rep = 0; rep < 3; ++rep) {
          wf32.eval_jet_batch(ctx, B, d_R.data(), d_s.data(), d_l.data(), d_g.data(), d_lap.data());
        }
        const auto gl = download_as_double(ctx, d_l);
        const auto gg = download_as_double(ctx, d_g);
        const auto glap = download_as_double(ctx, d_lap);
        const double el = max_rel_or_abs_diff(gl.data(), clq.data(), B);
        const double eg = max_rel_or_abs_diff(gg.data(), cgq.data(), B * D);
        const double elap = max_rel_or_abs_diff(glap.data(), clapq.data(), B);
        std::printf("[GPU-V2-DEF16 F32 %-16s] log=%.2e grad=%.2e lap=%.2e\n", label, el, eg, elap);
        CHECK_COND(el < 5e-4, std::string("V2Def16-F32-") + label + " log");
        CHECK_COND(eg < 5e-3, std::string("V2Def16-F32-") + label + " grad");
        CHECK_COND(elap < 5e-3, std::string("V2Def16-F32-") + label + " lap");

        // Parameter update under active CUDA Graph must immediately reflect updated weights!
        std::vector<double> pq2 = pq;
        for (std::size_t k = 0; k < pq2.size(); k += 17) pq2[k] += 0.02;
        quantize_to_fp32(pq2);
        cpu_q.set_params(pq2.data());
        wf32.upload_params(ctx, pq2.data());
        wf32.eval_jet_batch(ctx, B, d_R.data(), d_s.data(), d_l.data(), d_g.data(), d_lap.data());
        const auto gl2 = download_as_double(ctx, d_l);
        const JetEvalResult jr2 =
            cpu_q.eval_jet(core::ConstMatrixView(rq.data(), N, 3), cgq.data(), nullptr, arena);
        const double el2 = max_rel_or_abs_diff(&gl2[0], &jr2.psi.log_abs, 1);
        CHECK_COND(el2 < 5e-4, std::string("V2Def16-F32-") + label + " graph param-update parity");

        // NaN propagation in 3x-FP16 TC path
        std::vector<float> rq_nan = rq_f;
        rq_nan[0] = std::numeric_limits<float>::quiet_NaN();
        d_R.upload(rq_nan.data(), B * D, ctx.stream());
        wf32.eval_jet_batch(ctx, B, d_R.data(), d_s.data(), d_l.data(), d_g.data(), d_lap.data());
        const auto nl = download_as_double(ctx, d_l);
        const auto nlap = download_as_double(ctx, d_lap);
        CHECK_COND(std::isnan(nl[0]) && std::isnan(nlap[0]),
                   std::string("V2Def16-F32-") + label + " NaN propagation");
        CHECK_COND(std::isfinite(nl[1]) && std::isfinite(nlap[1]),
                   std::string("V2Def16-F32-") + label + " finite walker unaffected");
      }
    };

    SystemSpec c_4e;
    c_4e.ndim = 3;
    c_4e.nspins = {2, 2};
    c_4e.atoms = {Atom("C", 4, {0.0, 0.0, 0.0})};
    check_v2_features(c2h4_16e, false, "C2H4-def16");
    check_v2_features(c2h4_16e, true, "C2H4-def16-bias");
    check_v2_features(c_4e, false, "C4e-def16");

    // 10) Review regressions:
    //  10a) Wide attention backward (`heads_dim=64, qk_dim=16, ne=16`) exercises `attn_bwd_wide_c64`
    //       with `tile_n * qk_dim = 256 > 128` threads/CTA (verifies stride loop over sh_k/sh_q).
    {
      NodusFormerConfig cfg_q16;
      cfg_q16.determinants = 4;
      cfg_q16.num_layers = 2;
      cfg_q16.embed_dim = 64;
      cfg_q16.num_heads = 2;
      cfg_q16.qk_dim = 16;
      cfg_q16.heads_dim = 64;
      cfg_q16.mlp_hidden_dims = {64};
      cfg_q16.dense_steps = {1};
      cfg_q16.use_layer_norm = true;
      cfg_q16.lowrank_rank = 8;
      cfg_q16.use_neural_pair_jastrow = false;
      cfg_q16.jastrow = JastrowKind::kNone;
      const std::size_t B = 4, N = c2h4_16e.num_electrons(), D = 3 * N;
      core::Arena arena(64 * 1024 * 1024);
      auto check_q16_vjp = [&](auto tag_t, double tol, const char* lbl) {
        using T = decltype(tag_t);
        NodusFormerWavefunction cpu_wf(c2h4_16e, cfg_q16, 409);
        std::vector<double> p(cpu_wf.params_data(), cpu_wf.params_data() + cpu_wf.num_params());
        std::vector<double> r = make_walkers(c2h4_16e, B, 919);
        if constexpr (std::is_same_v<T, float>) {
          quantize_to_fp32(p);
          cpu_wf.set_params(p.data());
          quantize_to_fp32(r);
        }
        GpuNodusFormer<T> gpu_wf(ctx, cpu_wf);
        const std::size_t P = cpu_wf.num_params();
        const auto r_t = cast_vec<T>(r);
        const std::vector<T> w_t(B, T(1));
        DeviceBuffer<T> d_R(B * D), d_w(B), d_g(P);
        d_R.upload(r_t.data(), B * D, ctx.stream());
        d_w.upload(w_t.data(), B, ctx.stream());
        gpu_wf.eval_param_grad_batch(ctx, B, d_R.data(), d_w.data(), d_g.data());
        const auto g_gpu = download_as_double(ctx, d_g);
        std::vector<double> g_cpu(P, 0.0), tmp(P, 0.0);
        for (std::size_t b = 0; b < B; ++b) {
          std::fill(tmp.begin(), tmp.end(), 0.0);
          cpu_wf.eval_param_grad(core::ConstMatrixView(r.data() + b * D, N, 3), tmp.data(),
                                 nullptr, arena, nullptr);
          core::linalg::axpy(P, 1.0, tmp.data(), g_cpu.data());
        }
        const double err = max_rel_or_abs_diff(g_gpu.data(), g_cpu.data(), P);
        std::printf("[REVIEW-WIDE-QK16 %s] param_grad=%.2e\n", lbl, err);
        CHECK_COND(err < tol, std::string("ReviewWideQk16-") + lbl + " param_grad");
      };
      check_q16_vjp(double{}, 1e-10, "F64");
      check_q16_vjp(float{}, 5e-3, "F32");
    }

    //  10b) JetGraphOwnerCache must invalidate/re-key when `set_state_scale()` changes!
    {
      NodusFormerConfig cfg_sc;
      cfg_sc.determinants = 4;
      cfg_sc.num_layers = 2;
      cfg_sc.embed_dim = 64;
      cfg_sc.num_heads = 2;
      cfg_sc.qk_dim = 8;
      cfg_sc.heads_dim = 64;
      cfg_sc.mlp_hidden_dims = {64};
      cfg_sc.dense_steps = {1};
      cfg_sc.use_layer_norm = true;
      cfg_sc.lowrank_rank = 8;
      cfg_sc.states = 1;
      cfg_sc.state_scale = {0.0};
      const std::size_t B = 4, N = c2h4_16e.num_electrons(), D = 3 * N;
      core::Arena arena(64 * 1024 * 1024);
      NodusFormerWavefunction cpu_wf(c2h4_16e, cfg_sc, 503);
      std::vector<double> r = make_walkers(c2h4_16e, B, 929);
      GpuNodusFormer<double> gpu_wf(ctx, cpu_wf);
      DeviceBuffer<double> d_R(B * D), d_s(B), d_l(B), d_g(B * D), d_lap(B);
      d_R.upload(r.data(), B * D, ctx.stream());
      // Warm & capture CUDA Graph with state_scale = 0.0
      for (int it = 0; it < 3; ++it) {
        gpu_wf.eval_jet_batch(ctx, B, d_R.data(), d_s.data(), d_l.data(), d_g.data(), d_lap.data());
      }
      const auto lap_ref = download_as_double(ctx, d_lap);
      for (const std::size_t budget : {1u, 0u}) {
        gpu_wf.set_workspace_budget(budget);
        for (int it = 0; it < 3; ++it) {
          gpu_wf.eval_jet_batch(ctx, B, d_R.data(), d_s.data(), d_l.data(), d_g.data(), d_lap.data());
          CHECK_COND(gpu_wf.last_chunk_sizes()[1] == (budget ? 1 : B), "Jet graph workspace cap");
        }
        const auto lap = download_as_double(ctx, d_lap);
        CHECK_COND(max_rel_or_abs_diff(lap.data(), lap_ref.data(), B) < 1e-10,
                   "Jet graph workspace change affected Laplacian");
      }
      // Change state_scale and verify graph cache immediately picks up the new scale
      cfg_sc.state_scale = {0.75};
      NodusFormerWavefunction cpu_ref(c2h4_16e, cfg_sc, 503);
      cpu_ref.set_params(cpu_wf.params_data());
      gpu_wf.set_state_scale({0.75});
      gpu_wf.eval_jet_batch(ctx, B, d_R.data(), d_s.data(), d_l.data(), d_g.data(), d_lap.data());
      const auto gl = download_as_double(ctx, d_l);
      std::vector<double> cl(B), cg(B * D);
      for (std::size_t b = 0; b < B; ++b) {
        const JetEvalResult jr = cpu_ref.eval_jet(
            core::ConstMatrixView(r.data() + b * D, N, 3), cg.data() + b * D, nullptr, arena);
        cl[b] = jr.psi.log_abs;
      }
      const double esc = max_rel_or_abs_diff(gl.data(), cl.data(), B);
      std::printf("[REVIEW-JETGRAPH-SCALE F64] log=%.2e\n", esc);
      CHECK_COND(esc < 1e-11, "ReviewJetGraphScale-F64 log");
    }

    // 11) General `linear_tc` non-c256 shapes (FP32 `3x-FP16` & FP64 `Ozaki-II`):
    //     aligned `d_a=128`, unaligned/padded `d_a=66, d_g=70`, and wide `K>512` (`d_a=576`).
    {
      auto check_general_tc_shape = [&](std::size_t H, std::size_t qk_dim, std::size_t heads_dim,
                                        std::size_t embed_dim, std::size_t det, std::size_t rank,
                                        std::size_t B, const char* label) {
        NodusFormerConfig cfg_tc;
        cfg_tc.determinants = det;
        cfg_tc.num_layers = 2;
        cfg_tc.embed_dim = embed_dim;
        cfg_tc.num_heads = H;
        cfg_tc.qk_dim = qk_dim;
        cfg_tc.heads_dim = heads_dim;
        cfg_tc.mlp_hidden_dims = {embed_dim};
        cfg_tc.dense_steps = {1};
        cfg_tc.use_layer_norm = true;
        cfg_tc.lowrank_rank = rank;
        cfg_tc.use_neural_pair_jastrow = false;
        cfg_tc.jastrow = JastrowKind::kNone;
        const std::size_t N = c2h4_16e.num_electrons(), D = 3 * N;
        core::Arena arena(128 * 1024 * 1024);
        NodusFormerWavefunction cpu_wf(c2h4_16e, cfg_tc, 613);
        const std::vector<double> h_R = make_walkers(c2h4_16e, B, 20261211ULL);
        std::vector<double> cl(B), cg(B * D), clap(B);
        for (std::size_t b = 0; b < B; ++b) {
          const JetEvalResult jr = cpu_wf.eval_jet(
              core::ConstMatrixView(h_R.data() + b * D, N, 3), cg.data() + b * D, nullptr, arena);
          cl[b] = jr.psi.log_abs;
          clap[b] = jr.lap_log_abs;
        }
        // FP64 parity + NaN propagation
        {
          GpuNodusFormer<double> wf64(ctx, cpu_wf);
          DeviceBuffer<double> d_R(B * D), d_s(B), d_l(B), d_g(B * D), d_lap(B);
          d_R.upload(h_R.data(), B * D, ctx.stream());
          wf64.eval_jet_batch(ctx, B, d_R.data(), d_s.data(), d_l.data(), d_g.data(), d_lap.data());
          const auto gl = download_as_double(ctx, d_l);
          const auto gg = download_as_double(ctx, d_g);
          const auto glap = download_as_double(ctx, d_lap);
          const double el = max_rel_or_abs_diff(gl.data(), cl.data(), B);
          const double eg = max_rel_or_abs_diff(gg.data(), cg.data(), B * D);
          const double elap = max_rel_or_abs_diff(glap.data(), clap.data(), B);
          std::printf("[GENERAL-TC F64 %-12s] log=%.2e grad=%.2e lap=%.2e\n", label, el, eg, elap);
          CHECK_COND(el < 1e-11, std::string("GeneralTC-F64-") + label + " log");
          CHECK_COND(eg < 1e-10, std::string("GeneralTC-F64-") + label + " grad");
          CHECK_COND(elap < 1e-10, std::string("GeneralTC-F64-") + label + " lap");

          std::vector<double> r_nan = h_R;
          r_nan[0] = std::numeric_limits<double>::quiet_NaN();
          d_R.upload(r_nan.data(), B * D, ctx.stream());
          wf64.eval_jet_batch(ctx, B, d_R.data(), d_s.data(), d_l.data(), d_g.data(), d_lap.data());
          const auto nl = download_as_double(ctx, d_l);
          const auto nlap = download_as_double(ctx, d_lap);
          CHECK_COND(std::isnan(nl[0]) && std::isnan(nlap[0]),
                     std::string("GeneralTC-F64-") + label + " NaN propagation");
          CHECK_COND(std::isfinite(nl[1]) && std::isfinite(nlap[1]),
                     std::string("GeneralTC-F64-") + label + " finite walker unaffected");
        }
        // FP32 parity + NaN propagation
        {
          NodusFormerWavefunction cpu_q = cpu_wf;
          std::vector<double> pq(cpu_q.params_data(), cpu_q.params_data() + cpu_q.num_params());
          quantize_to_fp32(pq);
          cpu_q.set_params(pq.data());
          std::vector<double> rq = h_R;
          quantize_to_fp32(rq);
          std::vector<double> clq(B), cgq(B * D), clapq(B);
          for (std::size_t b = 0; b < B; ++b) {
            const JetEvalResult jr = cpu_q.eval_jet(
                core::ConstMatrixView(rq.data() + b * D, N, 3), cgq.data() + b * D, nullptr,
                arena);
            clq[b] = jr.psi.log_abs;
            clapq[b] = jr.lap_log_abs;
          }
          GpuNodusFormer<float> wf32(ctx, cpu_q);
          const auto rq_f = cast_vec<float>(rq);
          DeviceBuffer<float> d_R(B * D), d_s(B), d_l(B), d_g(B * D), d_lap(B);
          d_R.upload(rq_f.data(), B * D, ctx.stream());
          wf32.eval_jet_batch(ctx, B, d_R.data(), d_s.data(), d_l.data(), d_g.data(), d_lap.data());
          const auto gl = download_as_double(ctx, d_l);
          const auto gg = download_as_double(ctx, d_g);
          const auto glap = download_as_double(ctx, d_lap);
          const double el = max_rel_or_abs_diff(gl.data(), clq.data(), B);
          const double eg = max_rel_or_abs_diff(gg.data(), cgq.data(), B * D);
          const double elap = max_rel_or_abs_diff(glap.data(), clapq.data(), B);
          std::printf("[GENERAL-TC F32 %-12s] log=%.2e grad=%.2e lap=%.2e\n", label, el, eg, elap);
          CHECK_COND(el < 5e-4, std::string("GeneralTC-F32-") + label + " log");
          CHECK_COND(eg < 5e-3, std::string("GeneralTC-F32-") + label + " grad");
          CHECK_COND(elap < 5e-3, std::string("GeneralTC-F32-") + label + " lap");

          std::vector<float> rq_nan = rq_f;
          rq_nan[0] = std::numeric_limits<float>::quiet_NaN();
          d_R.upload(rq_nan.data(), B * D, ctx.stream());
          wf32.eval_jet_batch(ctx, B, d_R.data(), d_s.data(), d_l.data(), d_g.data(), d_lap.data());
          const auto nl = download_as_double(ctx, d_l);
          const auto nlap = download_as_double(ctx, d_lap);
          CHECK_COND(std::isnan(nl[0]) && std::isnan(nlap[0]),
                     std::string("GeneralTC-F32-") + label + " NaN propagation");
          CHECK_COND(std::isfinite(nl[1]) && std::isfinite(nlap[1]),
                     std::string("GeneralTC-F32-") + label + " finite walker unaffected");
        }
      };
      check_general_tc_shape(4, 8, 32, 128, 8, 16, 4, "H4-hd32-d128");
      check_general_tc_shape(3, 6, 22, 70, 4, 16, 4, "H3-hd22-d66");
      check_general_tc_shape(8, 8, 72, 576, 4, 8, 2, "H8-hd72-d576");
    }
  }
  verify_multiref_attention_suite(ctx);
  verify_pr55_densev_fast_suite(ctx);

  // Verify Antithetic Determinant Mitosis (exact psi preservation for eps=0, quadratic O(eps^2)
  // cancellation for eps>0, dead-det revival, and CPU/GPU parity across unnormalized & RMS-normed heads):
  {
    SystemSpec mol;
    mol.ndim = 3;
    mol.nspins = {5, 5};
    mol.atoms = {
        Atom("O", 8, {0.0, 0.0, 0.0}),
        Atom("H", 1, {0.0, 1.43, 1.11}),
        Atom("H", 1, {0.0, -1.43, 1.11}),
    };
    const std::size_t B = 8;
    const std::size_t D = 3 * mol.num_electrons();
    const auto R_f64 = make_walkers(mol, B, 20261219ULL);

    for (bool use_norm : {false, true}) {
      NodusFormerConfig cfg;
      cfg.num_layers = 2;
      cfg.embed_dim = 16;
      cfg.num_heads = 2;
      cfg.heads_dim = 8;
      cfg.qk_dim = 8;
      cfg.mlp_hidden_dims = {16};
      cfg.dense_steps = {1};
      cfg.lowrank_rank = 8;
      cfg.determinants = 6;
      cfg.bias_orbitals = true;
      cfg.use_det_weights = true;
      cfg.use_attn_out_proj = true;
      cfg.use_l0_residual = true;
      cfg.use_mb_jastrow = true;
      cfg.mb_jastrow_hidden_dim = 16;
      cfg.envelope_sigma_min = 0.05;
      cfg.normalize_envelope_pi = use_norm;
      cfg.normalize_lowrank_heads = use_norm;

      NodusFormerWavefunction wf_base(mol, cfg, 777);
      std::vector<double> p0(wf_base.num_params());
      wf_base.get_params(p0.data());
      const std::size_t off_a = wf_base.layout().off_det_log_weights;
      // Make dets 4 & 5 dead (`alpha = -60.0`) while dets 0..3 stay healthy:
      p0[off_a + 0] = 0.4;
      p0[off_a + 1] = 0.1;
      p0[off_a + 2] = 0.0;
      p0[off_a + 3] = -0.2;
      p0[off_a + 4] = -60.0;
      p0[off_a + 5] = -60.0;
      wf_base.set_params(p0.data());

      DeviceBuffer<double> d_R(B * D), d_s0(B), d_l0(B), d_g0(B * D), d_lap0(B);
      DeviceBuffer<double> d_s1(B), d_l1(B), d_g1(B * D), d_lap1(B);
      d_R.upload(R_f64.data(), B * D, ctx.stream());

      auto eval_mitosis_diff = [&](double eps, bool check_revival, double& max_dg_out,
                                   double& max_dlap_out) -> double {
        GpuNodusFormer<double> wf_gpu(ctx, wf_base);
        wf_gpu.eval_jet_batch(ctx, B, d_R.data(), d_s0.data(), d_l0.data(), d_g0.data(), d_lap0.data());
        const auto d_before = wf_gpu.det_diagnostics(ctx);
        if (check_revival) {
          CHECK_COND(d_before.num_walkers == B && d_before.active_dets <= 4 && d_before.active_dets >= 1,
                     "Mitosis pre-state must have valid walkers and >=2 dead dets");
        }
        const auto plan = wf_gpu.mitosis_dead_dets(ctx, 2.0e-3, eps, 2, 12345ULL);
        CHECK_COND(plan.applied && plan.children.size() == 2,
                   "Mitosis must revive both dead dets (4 & 5)");
        const auto d_imm = wf_gpu.det_diagnostics(ctx);
        CHECK_COND(d_imm.num_walkers == 0,
                   "Mitosis must invalidate stale last_raw_logdets_ diagnostic cache");
        wf_gpu.eval_jet_batch(ctx, B, d_R.data(), d_s1.data(), d_l1.data(), d_g1.data(), d_lap1.data());
        const auto d_after = wf_gpu.det_diagnostics(ctx);
        if (check_revival) {
          CHECK_COND(d_after.active_dets == 6,
                     "Mitosis must bring all 6/6 determinants back to active");
          CHECK_COND(d_after.k_eff_global > d_before.k_eff_global + 0.5,
                     "Mitosis must substantially increase K_eff_global");
        }
        const auto s0 = download_as_double(ctx, d_s0);
        const auto l0 = download_as_double(ctx, d_l0);
        const auto g0 = download_as_double(ctx, d_g0);
        const auto lap0 = download_as_double(ctx, d_lap0);
        const auto s1 = download_as_double(ctx, d_s1);
        const auto l1 = download_as_double(ctx, d_l1);
        const auto g1 = download_as_double(ctx, d_g1);
        const auto lap1 = download_as_double(ctx, d_lap1);
        // Zero-mean re-centering of alpha shifts log|psi| by a walker-independent constant C,
        // leaving the physical state psi(R) / ||psi||, grad log|psi|, and lap log|psi| invariant:
        double mean_dl = 0.0;
        for (std::size_t b = 0; b < B; ++b) mean_dl += (l1[b] - l0[b]);
        mean_dl /= static_cast<double>(B);
        double max_dl_rel = 0.0;
        double max_dg = 0.0;
        double max_dlap = 0.0;
        double lap_scale = 1.0;
        for (std::size_t b = 0; b < B; ++b) {
          CHECK_COND(s0[b] == s1[b], "Mitosis must preserve wavefunction sign");
          max_dl_rel = std::max(max_dl_rel, std::abs((l1[b] - l0[b]) - mean_dl));
          max_dlap = std::max(max_dlap, std::abs(lap1[b] - lap0[b]));
          lap_scale = std::max(lap_scale, std::abs(lap0[b]));
        }
        double grad_scale = 1.0;
        for (std::size_t i = 0; i < B * D; ++i) {
          max_dg = std::max(max_dg, std::abs(g1[i] - g0[i]));
          grad_scale = std::max(grad_scale, std::abs(g0[i]));
        }
        max_dg_out = max_dg / grad_scale;
        max_dlap_out = max_dlap / lap_scale;
        // Verify CPU parity on identical plan:
        NodusFormerWavefunction wf_cpu = wf_base;
        wf_cpu.apply_det_mitosis(plan);
        std::vector<double> p_gpu(wf_base.num_params()), p_cpu(wf_base.num_params());
        wf_gpu.download_params(ctx, p_gpu.data());
        wf_cpu.get_params(p_cpu.data());
        double p_diff = 0.0;
        for (std::size_t idx = 0; idx < p_gpu.size(); ++idx) {
          p_diff = std::max(p_diff, std::abs(p_gpu[idx] - p_cpu[idx]));
        }
        CHECK_COND(p_diff < 1.0e-14,
                   "CPU vs GPU det_mitosis parameter parity");
        return max_dl_rel;
      };

      double dg0 = 0.0, dg1 = 0.0, dg2 = 0.0;
      double lap_err0 = 0.0, lap_e1 = 0.0, lap_e2 = 0.0;
      const double err0 = eval_mitosis_diff(0.0, true, dg0, lap_err0);
      const double err_e1 = eval_mitosis_diff(0.02, true, dg1, lap_e1);
      const double err_e2 = eval_mitosis_diff(0.01, false, dg2, lap_e2);
      const double ratio = err_e2 / std::max(err_e1, 1.0e-15);
      const double g_ratio = dg2 / std::max(dg1, 1.0e-15);
      const double lap_ratio = lap_e2 / std::max(lap_e1, 1.0e-15);
      std::printf("[DET-MITOSIS norm=%d] log_rel(0)=%.2e log_rel(0.02)=%.2e ratio=%.3f | grad(0)=%.2e g_ratio=%.3f | lap(0)=%.2e lap_ratio=%.3f\n",
                  use_norm ? 1 : 0, err0, err_e1, ratio, dg0, g_ratio, lap_err0, lap_ratio);
      CHECK_COND(err0 < 1.0e-12 && dg0 < 1.0e-12 && lap_err0 < 1.0e-11,
                 "Det mitosis eps=0 must be exact psi, grad & Laplacian identity");
      CHECK_COND(err_e1 < 1.0e-2, "Det mitosis eps=0.02 must preserve relative log|psi| tightly");
      CHECK_COND(ratio < 0.30 && g_ratio < 0.30 && lap_ratio < 0.30,
                 "Antithetic mitosis error must scale quadratically O(eps^2) (~0.25x for eps/2)");
    }

    // Verify pure-gauge (`floor == 0.0`) `mode=1` live-mean EMA/anchor centering parity with
    // `mode=0` and covariant/curvature buffer transport (`mode = -1, -2, -3`):
    {
      NodusFormerConfig gcfg;
      gcfg.num_layers = 2;
      gcfg.embed_dim = 16;
      gcfg.num_heads = 2;
      gcfg.heads_dim = 8;
      gcfg.qk_dim = 8;
      gcfg.mlp_hidden_dims = {16};
      gcfg.dense_steps = {1};
      gcfg.lowrank_rank = 6;
      gcfg.determinants = 4;
      gcfg.bias_orbitals = true;
      gcfg.use_det_weights = true;

      NodusFormerWavefunction wf_cpu(mol, gcfg, 31415);
      const std::size_t P = wf_cpu.num_params();
      const auto& lay = wf_cpu.layout();
      const std::size_t K = gcfg.determinants;
      const std::size_t ne = mol.num_electrons();
      const std::size_t R = gcfg.lowrank_rank;
      std::vector<double> p_init(P);
      wf_cpu.get_params(p_init.data());
      // Scale det 0 orbital_1e & orbital_lr up by 1.35x so delta_0 > 0, and mark det 3 dead:
      for (const auto& o1 : lay.orbital_1e) {
        for (std::size_t r = 0; r < gcfg.embed_dim; ++r) {
          for (std::size_t m = 0; m < ne; ++m) {
            p_init[o1.off_w + r * (K * ne) + 0 * ne + m] *= 1.35;
          }
        }
        for (std::size_t m = 0; m < ne; ++m) p_init[o1.off_b + 0 * ne + m] *= 1.35;
      }
      for (const auto& olr : lay.orbital_lr) {
        for (std::size_t r = 0; r < lay.many_body_dim; ++r) {
          for (std::size_t m = 0; m < R; ++m) {
            p_init[olr.off_w + r * (K * R) + 0 * R + m] *= 1.35;
          }
        }
      }
      // Live dets 0..2 zero-mean centered `{+0.4, -0.1, -0.3}`, dead det 3 at `-40.0`:
      p_init[lay.off_det_log_weights + 0] = 0.4;
      p_init[lay.off_det_log_weights + 1] = -0.1;
      p_init[lay.off_det_log_weights + 2] = -0.3;
      p_init[lay.off_det_log_weights + 3] = -40.0;
      wf_cpu.set_params(p_init.data());

      GpuNodusFormer<double> wf_gpu(ctx, wf_cpu);
      DeviceBuffer<double> d_R(B * D), d_s(B), d_l(B), d_g(B * D), d_lap(B);
      d_R.upload(R_f64.data(), B * D, ctx.stream());
      wf_gpu.eval_jet_batch(ctx, B, d_R.data(), d_s.data(), d_l.data(), d_g.data(), d_lap.data());

      DeviceBuffer<double> d_ema(P), d_mu(P), d_nu(P), d_ek(P);
      d_ema.upload(p_init.data(), P, ctx.stream());
      std::vector<double> ones(P, 2.5);
      d_mu.upload(ones.data(), P, ctx.stream());
      d_nu.upload(ones.data(), P, ctx.stream());
      d_ek.upload(ones.data(), P, ctx.stream());

      const auto gplan = wf_gpu.recenter_det_gauge(ctx, /*floor=*/0.0, /*hold_alpha_zero=*/false, 0.0);
      CHECK_COND(gplan.applied, "Pure-gauge recenter_det_gauge must apply");
      wf_gpu.apply_det_gauge_to_buffer_f64(ctx, d_ema.data(), gplan, /*mode=*/1);
      wf_gpu.apply_det_gauge_to_buffer_f64(ctx, d_mu.data(), gplan, /*mode=*/-1);
      wf_gpu.apply_det_gauge_to_buffer_f64(ctx, d_nu.data(), gplan, /*mode=*/-2);
      wf_gpu.apply_det_gauge_to_buffer_f64(ctx, d_ek.data(), gplan, /*mode=*/-3);

      std::vector<double> p_post(P), ema_post(P), mu_post(P), nu_post(P), ek_post(P);
      wf_gpu.download_params(ctx, p_post.data());
      d_ema.download(ema_post.data(), P, ctx.stream());
      d_mu.download(mu_post.data(), P, ctx.stream());
      d_nu.download(nu_post.data(), P, ctx.stream());
      d_ek.download(ek_post.data(), P, ctx.stream());
      ctx.synchronize();

      double max_ema_diff = 0.0;
      for (std::size_t i = 0; i < P; ++i) {
        max_ema_diff = std::max(max_ema_diff, std::abs(p_post[i] - ema_post[i]));
      }
      CHECK_COND(max_ema_diff < 1.0e-13,
                 "mode=1 EMA/anchor buffer must match mode=0 live-mean alpha centering in pure gauge");

      // Verify covariant `c_b^{-1}`, `c_b^{-2}`, and mode=-3 Kronecker non-touch:
      const double c_o1_0 = gplan.scale_env_1e ? gplan.sqrt_s_k[0] : gplan.s_k[0];
      const double c_lr_0 = gplan.scale_env_lr ? gplan.cbrt_s_k[0] : gplan.sqrt_s_k[0];
      CHECK_COND(std::abs(mu_post[lay.orbital_1e[0].off_w] - 2.5 / c_o1_0) < 1.0e-12,
                 "mode=-1 scales orbital_1e gradient moment by c_b^{-1}");
      CHECK_COND(std::abs(nu_post[lay.orbital_1e[0].off_w] - 2.5 / (c_o1_0 * c_o1_0)) < 1.0e-12,
                 "mode=-2 scales orbital_1e 2nd moment by c_b^{-2}");
      CHECK_COND(std::abs(ek_post[lay.orbital_1e[0].off_w] - 2.5) == 0.0 &&
                 std::abs(ek_post[lay.orbital_lr[0].off_w] - 2.5) == 0.0,
                 "mode=-3 leaves joint Kronecker orbital_1e/orbital_lr slices untouched");
      CHECK_COND(std::abs(ek_post[lay.off_lowrank_v] - 2.5 / (c_lr_0 * c_lr_0)) < 1.0e-12,
                 "mode=-3 scales lowrank_v curvature by c_lr^{-2}");
    }
  }

  // 70-atom ZORA feature parity test (`I >= 64` must use exact `z_scale[I]`, not fallback 1.0)
  {
    std::cout << "\n--- 70-atom ZORA feature parity (GpuNodusFormer<double>) ---\n";
    SystemSpec sys;
    sys.ndim = 3;
    for (int a = 0; a < 70; ++a) {
      const double ang = 0.27 * static_cast<double>(a);
      const double rad = 1.9 + 0.09 * static_cast<double>(a);
      const double charge = (a >= 64) ? (7.0 + static_cast<double>(a - 64)) : 1.0;
      sys.atoms.push_back(Atom(a >= 64 ? "N" : "H", static_cast<int>(charge),
                               {rad * std::cos(ang), rad * std::sin(ang),
                                0.2 * ((a & 1) ? 1.0 : -1.0)},
                               charge));
    }
    sys.nspins = {2, 2};
    NodusFormerConfig cfg;
    cfg.determinants = 2;
    cfg.num_layers = 2;
    cfg.embed_dim = 16;
    cfg.num_heads = 2;
    cfg.heads_dim = 8;
    cfg.qk_dim = 4;
    cfg.mlp_hidden_dims = {16};
    cfg.dense_steps = {1};
    cfg.lowrank_rank = 4;
    cfg.feature_layer.zora_features = true;
    cfg.jastrow = JastrowKind::kSimpleEE;

    NodusFormerWavefunction cpu_wf(sys, cfg, 7099ULL);
    GpuNodusFormer<double> gpu_wf(ctx, cpu_wf);

    const std::size_t B = 4;
    const std::size_t ne = sys.num_electrons();
    const std::size_t D = 3 * ne;
    const std::size_t P = cpu_wf.num_params();
    core::PCG64 rng(7099ULL);
    std::vector<double> R(B * D);
    for (std::size_t b = 0; b < B; ++b) {
      for (std::size_t i = 0; i < ne; ++i) {
        const auto& at = sys.atoms[65 + (i % 4)];
        double g[3];
        rng.fill_normal(g, 3, 0.0, 0.35);
        R[b * D + 3 * i + 0] = at.coords[0] + g[0];
        R[b * D + 3 * i + 1] = at.coords[1] + g[1];
        R[b * D + 3 * i + 2] = at.coords[2] + g[2];
      }
    }

    DeviceBuffer<double> d_R(B * D), d_s(B), d_l(B), d_g(B * D), d_lap(B);
    DeviceBuffer<double> d_s_vg(B), d_l_vg(B), d_g_vg(B * D), d_pg(P);
    std::vector<double> h_w(B, 1.0 / static_cast<double>(B));
    DeviceBuffer<double> d_w(B);
    d_R.upload(R.data(), B * D, ctx.stream());
    d_w.upload(h_w.data(), B, ctx.stream());

    gpu_wf.eval_val_grad_batch(ctx, B, d_R.data(), d_s_vg.data(), d_l_vg.data(), d_g_vg.data());
    gpu_wf.eval_jet_batch(ctx, B, d_R.data(), d_s.data(), d_l.data(), d_g.data(), d_lap.data());
    gpu_wf.eval_param_grad_batch(ctx, B, d_R.data(), d_w.data(), d_pg.data());

    const auto gpu_l_vg = download_as_double(ctx, d_l_vg);
    const auto gpu_g_vg = download_as_double(ctx, d_g_vg);
    const auto gpu_l = download_as_double(ctx, d_l);
    const auto gpu_g = download_as_double(ctx, d_g);
    const auto gpu_lap = download_as_double(ctx, d_lap);
    const auto gpu_pg = download_as_double(ctx, d_pg);

    core::Arena arena(16 * 1024 * 1024);
    std::vector<double> cpu_l(B), cpu_g(B * D), cpu_lap(B), cpu_pg(P, 0.0), tmp_pg(P, 0.0);
    for (std::size_t b = 0; b < B; ++b) {
      core::ConstMatrixView Rb(R.data() + b * D, ne, 3);
      const auto jr = cpu_wf.eval_jet(Rb, cpu_g.data() + b * D, nullptr, arena);
      cpu_l[b] = jr.psi.log_abs;
      cpu_lap[b] = jr.lap_log_abs;
      std::fill(tmp_pg.begin(), tmp_pg.end(), 0.0);
      cpu_wf.eval_param_grad(Rb, tmp_pg.data(), nullptr, arena, nullptr);
      core::linalg::axpy(P, h_w[b], tmp_pg.data(), cpu_pg.data());
    }

    const double e_l_vg = max_rel_or_abs_diff(gpu_l_vg.data(), cpu_l.data(), B);
    const double e_g_vg = max_rel_or_abs_diff(gpu_g_vg.data(), cpu_g.data(), B * D);
    const double e_l = max_rel_or_abs_diff(gpu_l.data(), cpu_l.data(), B);
    const double e_g = max_rel_or_abs_diff(gpu_g.data(), cpu_g.data(), B * D);
    const double e_lap = max_rel_or_abs_diff(gpu_lap.data(), cpu_lap.data(), B);
    const double e_pg = max_rel_or_abs_diff(gpu_pg.data(), cpu_pg.data(), P);
    std::printf("  [70-atom ZORA NF] vg_log=%.2e vg_g=%.2e jet_log=%.2e jet_g=%.2e jet_lap=%.2e pg=%.2e\n",
                e_l_vg, e_g_vg, e_l, e_g, e_lap, e_pg);
    CHECK_COND(e_l_vg < 1e-11 && e_g_vg < 1e-11 && e_l < 1e-11 && e_g < 1e-11 &&
                   e_lap < 1e-10 && e_pg < 1e-11,
               "70-atom ZORA GpuNodusFormer parity failed");
  }

  // Global-scratch attention fallback (1 warp > opt-in SMEM: qk_dim=80, heads_dim=80, ne=6, FP64)
  // must use capture-safe DeviceArena memory so CudaGraphCapture + replay succeeds with CPU parity.
  {
    SystemSpec sys;
    sys.ndim = 3;
    sys.atoms = {Atom("C", 6, {0.0, 0.0, 0.0})};
    sys.nspins = {3, 3};

    NodusFormerConfig cfg;
    cfg.num_layers = 2;
    cfg.dense_steps = std::vector<std::size_t>{1};
    cfg.attn_mode = "dense_q";
    cfg.num_heads = 1;
    cfg.heads_dim = 80;
    cfg.qk_dim = 80;
    cfg.embed_dim = 80;
    cfg.mlp_hidden_dims = {80};
    cfg.lowrank_rank = 4;
    cfg.determinants = 1;
    cfg.use_neural_pair_jastrow = false;

    NodusFormerWavefunction cpu_wf(sys, cfg, 8080ULL);
    GpuNodusFormer<double> gpu_wf(ctx, cpu_wf);

    const std::size_t B = 2;
    const std::size_t ne = sys.num_electrons();
    const std::size_t D = 3 * ne;
    core::PCG64 rng(8080ULL);
    std::vector<double> R(B * D);
    rng.fill_normal(R.data(), B * D, 0.0, 0.5);

    DeviceBuffer<double> d_R(B * D), d_s(B), d_l(B), d_g(B * D), d_lap(B);
    d_R.upload(R.data(), B * D, ctx.stream());

    // Warmup + internal capture + explicit outer CudaGraphCapture + replay.
    gpu_wf.eval_jet_batch(ctx, B, d_R.data(), d_s.data(), d_l.data(), d_g.data(), d_lap.data());
    gpu_wf.eval_jet_batch(ctx, B, d_R.data(), d_s.data(), d_l.data(), d_g.data(), d_lap.data());
    CudaGraphHandle graph;
    {
      CudaGraphCapture cap(ctx.stream(), cudaStreamCaptureModeThreadLocal);
      gpu_wf.eval_jet_batch(ctx, B, d_R.data(), d_s.data(), d_l.data(), d_g.data(), d_lap.data());
      graph = cap.finish();
    }
    cudaGraphExec_t exec = graph.instantiate();
    FERMINET_CUDA_CHECK(cudaGraphLaunch(exec, ctx.stream()));
    ctx.synchronize();
    (void)cudaGraphExecDestroy(exec);

    const auto gpu_l = download_as_double(ctx, d_l);
    const auto gpu_g = download_as_double(ctx, d_g);
    const auto gpu_lap = download_as_double(ctx, d_lap);

    core::Arena arena(8 * 1024 * 1024);
    std::vector<double> cpu_l(B), cpu_g(B * D), cpu_lap(B);
    for (std::size_t b = 0; b < B; ++b) {
      const auto jr = cpu_wf.eval_jet(core::ConstMatrixView(R.data() + b * D, ne, 3),
                                      cpu_g.data() + b * D, nullptr, arena);
      cpu_l[b] = jr.psi.log_abs;
      cpu_lap[b] = jr.lap_log_abs;
    }
    const double el = max_rel_or_abs_diff(gpu_l.data(), cpu_l.data(), B);
    const double eg = max_rel_or_abs_diff(gpu_g.data(), cpu_g.data(), B * D);
    const double elap = max_rel_or_abs_diff(gpu_lap.data(), cpu_lap.data(), B);
    std::printf("  [global_scr CudaGraphCapture qk80/ne6 F64] log=%.2e grad=%.2e lap=%.2e\n",
                el, eg, elap);
    CHECK_COND(el < 1e-11 && eg < 1e-10 && elap < 1e-9,
               "global_scr CudaGraphCapture parity failed");
  }

  if (g_failures > 0) {
    std::cerr << "FAILED: " << g_failures << " check(s) failed!\n";
    return 1;
  }
  std::cout << "ALL CUDA NODUSFORMER PARITY, KFAC, SPRING, PRETRAIN & METRIC TESTS PASSED!\n";
  return 0;
}
