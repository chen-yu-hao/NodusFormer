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
    if (detail::tape_inputs_match(ctx, saved_x, current_x.data(), saved_w, current_w.data(), flag)
        != expected) throw std::runtime_error("incorrect tape match");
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

  CudaContext ctx;
  if (nf_attn_fast::can_use_exact_tc_c256<float>(ctx))
    throw std::runtime_error("pedantic FP32 must not dispatch split FP16");
  ctx.set_matmul_precision(MatmulPrecision::kDefaultFp32);
  if (nf_attn_fast::can_use_exact_tc_c256<float>(ctx) != (ctx.props().major >= 8))
    throw std::runtime_error("unexpected default FP32 dispatch");
  check_tape<float>(ctx);
  check_tape<double>(ctx);
}
