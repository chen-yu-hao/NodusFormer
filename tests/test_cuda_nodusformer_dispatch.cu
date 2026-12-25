#include <cstdio>
#include <limits>
#include <stdexcept>
#include <vector>

#include "ferminet/cuda/net.hpp"
#include "src/cuda/net_nodusformer_attn_fast.cuh"
#include "src/cuda/net_nodusformer_se.cuh"
#include "src/cuda/net_tape.cuh"

using namespace ferminet::cuda;

template <typename T>
void check_tape(CudaContext& ctx) {
  std::vector<T> x(9, T(0)), w(505, T(1));
  w[0] = std::numeric_limits<T>::quiet_NaN();
  DeviceBuffer<T> saved_x(x.size()), saved_w(w.size()), current_x(x.size()), current_w(w.size());
  DeviceBuffer<int> flag(1);
  saved_x.upload(x.data(), x.size(), ctx.stream());
  saved_w.upload(w.data(), w.size(), ctx.stream());
  auto check = [&](bool expected) {
    current_x.upload(x.data(), x.size(), ctx.stream());
    current_w.upload(w.data(), w.size(), ctx.stream());
    if (detail::tape_inputs_match(ctx, saved_x, current_x.data(), saved_w, current_w.data(), flag) != expected)
      throw std::runtime_error("incorrect tape match");
  };
  check(true);
  x.back() = -T(0);
  check(false);
  x.back() = T(0);
  w.back() += std::numeric_limits<T>::epsilon();
  check(false);
  w.back() = T(1);
  check(true);
}

// Compare the streamed and materialized Jacobians before the nonlinear layer.
void check_projected_v(CudaContext& ctx) {
  using namespace nf_attn_fast;
  constexpr int B = 2, N = 24, D = 3 * N, rows = B * N, C = 256;
  constexpr int n = rows * C;
  constexpr int pairs = B * 4 * N * N;
  DeviceBuffer<float> data(34 * n + 4 * pairs + rows * (D + 1) + 7 * pairs + 10 * n);
  std::vector<float> h(data.size());
  for (std::size_t i = 0; i < h.size(); ++i) {
    h[i] = static_cast<float>(static_cast<int>((i * 73 + i / 31) % 257) - 128) / 512;
  }
  data.upload(h.data(), h.size(), ctx.stream());
  const float* p = data.data();
  auto take = [&](int size) {
    const float* start = p;
    p += size;
    return start;
  };
  ProjectedV<float> f{take(pairs), take(3 * pairs), take(rows),   take(rows * D), take(n),
                      take(n),     take(4 * n),     take(12 * n), take(4 * n),    take(12 * n)};
  const float* s = take(pairs);
  const float* dq = take(3 * pairs);
  const float* dk = take(3 * pairs);
  ConstDeviceJetView<float> local(take(5 * n), B, 3, N, C);
  const float* v = take(n);
  const float* o = take(n);
  const float* diag = take(3 * n);
  DeviceBuffer<float> dense(n * (D + 2)), lap(2 * n), scales(2 * rows * D);
  DeviceBuffer<__half> encoded(4 * D * n);
  lap.zero(ctx.stream());
  detail_attn::assemble_l0_proj_compact_c256_kernel<float><<<rows, 128, 0, ctx.stream()>>>(
      B, N, f.s, f.gamma, f.norm, f.alpha, f.v, f.dv, f.o, f.diagonal, f.value, f.lap, dense.data(), nullptr);
  FERMINET_CUDA_LAUNCH_CHECK();
  auto run = [&](auto tag) {
    constexpr bool streamed = decltype(tag)::value;
    const int offset = streamed ? 1 : 0;
    auto* hi = encoded.data() + offset * 2 * D * n;
    detail_dense_v::dense_v_fused_sv_grad_encode_c256_f2_kernel<N, true, streamed>
        <<<dim3(B, D), 128, (4 * N * N + 8 * N + 32) * sizeof(float), ctx.stream()>>>(
            B, N, 13, 4, 64, s, dq, dk, streamed ? nullptr : dense.data(), local, v, o, diag, lap.data() + offset * n,
            nullptr, hi, hi + D * n, scales.data() + offset * rows * D, f);
    FERMINET_CUDA_LAUNCH_CHECK();
  };
  run(std::false_type{});
  run(std::true_type{});
  std::vector<float> l(2 * n), sc(2 * rows * D);
  std::vector<__half> bits(encoded.size());
  lap.download(l.data(), l.size(), ctx.stream());
  scales.download(sc.data(), sc.size(), ctx.stream());
  encoded.download(bits.data(), bits.size(), ctx.stream());
  ctx.synchronize();
  if (std::memcmp(bits.data(), bits.data() + 2 * D * n, 2 * D * n * sizeof(__half)) ||
      std::memcmp(sc.data(), sc.data() + rows * D, rows * D * sizeof(float)))
    throw std::runtime_error("structured Dense-V derivative differs from materialized input");
  // The Laplacian cross terms are accumulated by independent coordinate blocks.
  for (int i = 0; i < n; ++i) {
    if (!(std::abs(l[i] - l[i + n]) < 2e-5f))
      throw std::runtime_error("structured Dense-V Laplacian mismatch");
  }
}

int main() {
  CudaDeviceProps device;
  device.name = "NVIDIA L4";
  ferminet::net::NodusFormerConfig cfg;
  cfg.attn_mode = "hybrid";
  if (nf_se::prefer_full_forward<float>(device, cfg, 128, 512) ||
      nf_se::prefer_full_forward<float>(device, cfg, 128, 384) ||
      !nf_se::prefer_full_forward<float>(device, cfg, 127, 508) ||
      !nf_se::prefer_full_forward<float>(device, cfg, 128, 128) ||
      !nf_se::prefer_full_forward<double>(device, cfg, 128, 512))
    throw std::runtime_error("unexpected L4 hybrid trial dispatch");
  device.name = "NVIDIA GeForce RTX 4090";
  if (!nf_se::prefer_full_forward<float>(device, cfg, 128, 512) ||
      nf_se::prefer_full_forward<float>(device, cfg, 1024, 4096))
    throw std::runtime_error("unexpected default hybrid trial dispatch");

  if (ferminet::cuda::device_count() <= 0) {
    std::puts("SKIP: no CUDA GPU");
    return 0;
  }

  CudaContext ctx;
  if (nf_attn_fast::can_use_exact_tc_c256<float>(ctx))
    throw std::runtime_error("pedantic FP32 must not dispatch split FP16");
  ctx.set_matmul_precision(MatmulPrecision::kDefaultFp32);
  if (nf_attn_fast::can_use_exact_tc_c256<float>(ctx) != (ctx.props().major >= 8))
    throw std::runtime_error("unexpected default FP32 dispatch");
  check_tape<float>(ctx);
  check_tape<double>(ctx);
  check_projected_v(ctx);
}
