#include "ferminet/cuda/net.hpp"
#include "src/cuda/net_common.cuh"
#include "src/cuda/net_tape.cuh"

#include <functional>

namespace ferminet::cuda {
namespace {
inline unsigned grid(std::size_t count) {
  return (count + 127) / 128;
}

template <class T>
__global__ void expand_local(DeviceJetView<T> local, DeviceJetView<T> full) {
  std::size_t t = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (t >= full.total_size())
    return;
  const auto b = t / full.walker_stride(), p = (t / full.flat_dim()) % full.num_planes();
  const auto c = t % full.flat_dim(), i = c / full.channels();
  if (p == 0)
    full.data()[t] = local.val_ptr(b)[c];
  else if (p == full.num_planes() - 1)
    full.data()[t] = local.lap_ptr(b)[c];
  else
    full.data()[t] = (p - 1) / 3 == i ? local.grad_ptr(b, (p - 1) % 3)[c] : T(0);
}

// Each score depends on two electron coordinates. Keep just the two sets of
// three derivatives, combining coincident indices before taking their norm.
template <class T>
struct Score {
  T value, qi[3], kj[3], lap;
};

template <class T>
__global__ void project_scores(DeviceJetView<T> qk, int n, int heads, int dim, std::size_t batch, Score<T>* scores) {
  const std::size_t row = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (row >= batch * heads * n * n)
    return;
  const std::size_t b = row / (heads * n * n);
  int j = row % n, i = row / n % n, h = row / (n * n) % heads, w = dim * heads;
  const T* values = qk.coord_dim() ? qk.val_ptr(b) : qk.data() + b * n * 2 * w;
  int q = 2 * w * i + h * dim, k = 2 * w * j + w + h * dim;
  T scale = T(1) / sqrt(T(dim));
  Score<T> s{};
  for (int c = 0; c < dim; ++c, ++q, ++k) {
    T x = values[q], y = values[k];
    s.value += x * y;
    if (qk.coord_dim()) {
      s.lap += qk.lap_ptr(b)[q] * y + x * qk.lap_ptr(b)[k];
      for (int a = 0; a < 3; ++a) {
        T dx = qk.grad_ptr(b, a)[q], dy = qk.grad_ptr(b, a)[k];
        s.qi[a] += dx * y;
        s.kj[a] += x * dy;
        if (i == j)
          s.lap += T(2) * dx * dy;
      }
    }
  }
  s.value *= scale;
  s.lap *= scale;
  for (int a = 0; a < 3; ++a) {
    s.qi[a] *= scale;
    s.kj[a] *= scale;
    if (i == j) {
      s.qi[a] += s.kj[a];
      s.kj[a] = 0;
    }
    s.lap += s.qi[a] * s.qi[a] + s.kj[a] * s.kj[a];
  }
  scores[row] = s;
}

template <class T>
__global__ void normalize_scores(Score<T>* scores, int n, int rows) {
  int row = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (row >= rows)
    return;
  auto s = scores + row * n;
  T shift = s[0].value;
  for (int j = 1; j < n; ++j)
    shift = max(shift, s[j].value);
  T z = 0;
  for (int j = 0; j < n; ++j) {
    s[j].value = exp(s[j].value - shift);
    z += s[j].value;
  }
  for (int j = 0; j < n; ++j)
    s[j].value /= z;
}

template <class T>
__global__ void attend_value(const Score<T>* scores,
                             DeviceJetView<T> v,
                             DeviceJetView<T> out,
                             int dim,
                             int n,
                             std::size_t batch) {
  const std::size_t index = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  const int w = v.channels();
  if (index >= batch * n * w)
    return;
  const std::size_t b = index / (n * w);
  const int t = index % (n * w), i = t / w, c = t % w;
  auto s = scores + ((b * (w / dim) + c / dim) * n + i) * n;
  const T* vx = v.coord_dim() ? v.val_ptr(b) : v.data() + b * n * w;
  T* y = out.coord_dim() ? out.val_ptr(b) : out.data() + b * n * w;
  T value = 0;
  for (int j = 0; j < n; ++j)
    value += s[j].value * vx[j * w + c];
  y[t] = value;
}

template <class T>
__global__ void attend_grad(const Score<T>* scores,
                            DeviceJetView<T> v,
                            DeviceJetView<T> out,
                            int dim,
                            int n,
                            std::size_t batch,
                            bool local_values) {
  std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= batch * out.coord_dim() * out.flat_dim())
    return;
  const std::size_t b = idx / (out.coord_dim() * out.flat_dim());
  int t = idx % out.flat_dim(), d = (idx / out.flat_dim()) % out.coord_dim();
  int w = v.channels(), i = t / w, c = t % w;
  auto s = scores + ((b * (w / dim) + c / dim) * n + i) * n;
  T g = 0;
  // In the first layer only the differentiated key contributes off the diagonal.
  const bool single_key = local_values && d / 3 != i;
  const int first = single_key ? d / 3 : 0;
  const int last = single_key ? first + 1 : n;
  for (int j = first; j < last; ++j) {
    T ds = (d / 3 == i ? s[j].qi[d % 3] : T(0)) + (d / 3 == j ? s[j].kj[d % 3] : T(0));
    g += s[j].value * (v.grad_ptr(b, d)[j * w + c] + ds * (v.val_ptr(b)[j * w + c] - out.val_ptr(b)[t]));
  }
  out.grad_ptr(b, d)[t] = g;
}

constexpr int kGradTile = 32;
constexpr int kGradWarps = 8;

// One CTA owns a tile of query electrons and channels for one coordinate and head.
// The warps share a key tile, while each output retains its serial key accumulation.
template <class T>
__global__ void attend_grad_tiled(const Score<T>* scores, DeviceJetView<T> v, DeviceJetView<T> out, int dim, int n) {
  __shared__ T values[kGradTile][kGradTile];
  __shared__ T gradients[kGradTile][kGradTile];
  const int lane = threadIdx.x, warp = threadIdx.y;
  const int channel_tiles = (dim + kGradTile - 1) / kGradTile;
  const int head = blockIdx.z / channel_tiles;
  const int within_head = (blockIdx.z % channel_tiles) * kGradTile + lane;
  const int c = head * dim + within_head, w = v.channels();
  const int first_query = blockIdx.y * kGradTile;
  const auto b = blockIdx.x / out.coord_dim();
  const int d = blockIdx.x % out.coord_dim(), electron = d / 3, axis = d % 3;
  const T* value = v.val_ptr(b);
  const T* grad = v.grad_ptr(b, d);
  const T* output = out.val_ptr(b);
  const Score<T>* head_scores = scores + (b * (w / dim) + head) * n * n;
  constexpr int slots = kGradTile / kGradWarps;
  T sums[slots]{};
  for (int first_key = 0; first_key < n; first_key += kGradTile) {
    const int keys = min(kGradTile, n - first_key);
    if (first_key)
      __syncthreads();
    for (int k = warp; k < keys; k += kGradWarps) {
      const auto index = std::size_t(first_key + k) * w + c;
      values[k][lane] = within_head < dim ? value[index] : T(0);
      gradients[k][lane] = within_head < dim ? grad[index] : T(0);
    }
    __syncthreads();
#pragma unroll
    for (int slot = 0; slot < slots; ++slot) {
      const int i = first_query + slot * kGradWarps + warp;
      if (i >= n)
        continue;
      T weight = 0, derivative = 0;
      if (lane < keys) {
        const int j = first_key + lane;
        const auto& score = head_scores[std::size_t(i) * n + j];
        weight = score.value;
        derivative = (electron == i ? score.qi[axis] : T(0)) + (electron == j ? score.kj[axis] : T(0));
      }
      const T y = within_head < dim ? output[std::size_t(i) * w + c] : T(0);
      for (int k = 0; k < keys; ++k) {
        const T p = __shfl_sync(0xffffffff, weight, k);
        const T ds = __shfl_sync(0xffffffff, derivative, k);
        sums[slot] += p * (gradients[k][lane] + ds * (values[k][lane] - y));
      }
    }
  }
#pragma unroll
  for (int slot = 0; slot < slots; ++slot) {
    const int i = first_query + slot * kGradWarps + warp;
    if (i < n && within_head < dim)
      out.grad_ptr(b, d)[std::size_t(i) * w + c] = sums[slot];
  }
}

template <class T>
__global__ void attend_lap(const Score<T>* scores,
                           DeviceJetView<T> v,
                           DeviceJetView<T> out,
                           int dim,
                           int n,
                           std::size_t batch) {
  const std::size_t index = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  const int w = v.channels();
  if (index >= batch * n * w)
    return;
  const std::size_t b = index / (n * w);
  const int t = index % (n * w), i = t / w, c = t % w;
  auto s = scores + ((b * (w / dim) + c / dim) * n + i) * n;
  T lap = 0;
  for (int j = 0; j < n; ++j) {
    int k = j * w + c;
    T term = v.lap_ptr(b)[k] + s[j].lap * (v.val_ptr(b)[k] - out.val_ptr(b)[t]);
    for (int a = 0; a < 3; ++a) {
      term += 2 * s[j].qi[a] * (v.grad_ptr(b, 3 * i + a)[k] - out.grad_ptr(b, 3 * i + a)[t]);
      term += 2 * s[j].kj[a] * (v.grad_ptr(b, 3 * j + a)[k] - out.grad_ptr(b, 3 * j + a)[t]);
    }
    lap += s[j].value * term;
  }
  out.lap_ptr(b)[t] = lap;
}

template <class T>
__global__ void score_vjp(const Score<T>* scores,
                          const T* v,
                          const T* y,
                          const T* dy,
                          int n,
                          int heads,
                          int dim,
                          std::size_t batch,
                          T* ds) {
  int t = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (t >= batch * n * n * heads)
    return;
  const std::size_t b = t / (heads * n * n);
  int j = t % n, i = t / n % n, h = t / (n * n) % heads, w = heads * dim;
  v += b * n * w;
  y += b * n * w;
  dy += b * n * w;
  T val = 0;
  for (int c = h * dim; c < (h + 1) * dim; ++c)
    val += dy[i * w + c] * (v[j * w + c] - y[i * w + c]);
  ds[t] = val * scores[t].value / sqrt(T(dim));
}

template <class T>
__global__ void attention_vjp(const Score<T>* s,
                              const T* ds,
                              const T* qk,
                              const T* dy,
                              int n,
                              int w,
                              int dim,
                              std::size_t batch,
                              T* dqk,
                              T* dv) {
  int t = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (t >= batch * n * w)
    return;
  const std::size_t b = t / (n * w);
  int i = t / w % n, c = t % w, h = c / dim;
  ds += b * (w / dim) * n * n;
  s += b * (w / dim) * n * n;
  qk += b * 2 * n * w;
  dy += b * n * w;
  dqk += b * 2 * n * w;
  T gq = 0, gk = 0, gv = 0;
  for (int j = 0; j < n; ++j) {
    int ij = (h * n + i) * n + j, ji = (h * n + j) * n + i;
    gq += ds[ij] * qk[2 * w * j + w + c];
    gk += ds[ji] * qk[2 * w * j + c];
    gv += s[ji].value * dy[j * w + c];
  }
  dqk[2 * w * i + c] = gq;
  dqk[2 * w * i + w + c] = gk;
  dv[t] = gv;
}

template <class T>
__global__ void abs_sigma(const T* raw, T* transformed, int count) {
  int k = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (k < count)
    transformed[k] = abs(raw[k]);
}
template <class T>
__global__ void sigma_vjp(const T* raw, DeviceMatrixView<T> gradient, std::size_t offset, std::size_t count) {
  const std::size_t k = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (k < gradient.rows() * count && raw[k % count] < 0)
    gradient.row_ptr(k / count)[offset + k % count] *= T(-1);
}
template <class T>
__global__ void accumulate_params(ConstDeviceMatrixView<T> rows, const T* weights, T* result) {
  const std::size_t k = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (k >= rows.cols())
    return;
  T sum = 0;
  for (std::size_t b = 0; b < rows.rows(); ++b)
    sum += rows.row_ptr(b)[k] * (weights ? weights[b] : T(1));
  result[k] += sum;
}
}  // namespace

namespace detail {
namespace {
constexpr int kTile = 16;

// Each output follows the same FP32 FMA sequence for every possible walker chunk.
__global__ void lapnet_linear_tiles(ConstDeviceJetView<float> x,
                                    ConstDeviceMatrixView<float> weights,
                                    const float* bias,
                                    DeviceJetView<float> y,
                                    std::size_t column_tiles) {
  __shared__ float lhs[kTile][kTile], rhs[kTile][kTile];
  const int tx = threadIdx.x, ty = threadIdx.y;
  const std::size_t row = (blockIdx.x / column_tiles) * kTile + ty;
  const std::size_t col = (blockIdx.x % column_tiles) * kTile + tx;
  const std::size_t rows = x.total_size() / x.channels();
  float sum = 0;
  for (std::size_t k = 0; k < x.channels(); k += kTile) {
    lhs[ty][tx] = row < rows && k + tx < x.channels() ? x.data()[row * x.channels() + k + tx] : 0;
    rhs[ty][tx] = k + ty < weights.rows() && col < weights.cols() ? weights(k + ty, col) : 0;
    __syncthreads();
#pragma unroll
    for (int j = 0; j < kTile; ++j)
      sum = fmaf(lhs[ty][j], rhs[j][tx], sum);
    __syncthreads();
  }
  if (row < rows && col < y.channels()) {
    const bool value_plane = (row / x.num_tokens()) % x.num_planes() == 0;
    y.data()[row * y.channels() + col] = bias && value_plane ? sum + bias[col] : sum;
  }
}
}  // namespace

template <typename T>
void lapnet_linear_jet(CudaContext& ctx,
                       ConstDeviceJetView<T> x,
                       ConstDeviceMatrixView<T> weights,
                       const T* bias,
                       DeviceJetView<T> y) {
  if constexpr (std::is_same_v<T, float>) {
    if (ctx.matmul_precision() != MatmulPrecision::kTensorTf32 && !y.empty()) {
      const auto rows = x.total_size() / x.channels();
      const auto cols = (y.channels() + kTile - 1) / kTile;
      const auto blocks = ((rows + kTile - 1) / kTile) * cols;
      lapnet_linear_tiles<<<static_cast<unsigned int>(blocks), dim3(kTile, kTile), 0, ctx.stream()>>>(x, weights, bias,
                                                                                                      y, cols);
      FERMINET_CUDA_LAUNCH_CHECK();
      return;
    }
  }
  cuda_linear_jet<T>(ctx, x, weights, bias, y);
}
template void lapnet_linear_jet<float>(CudaContext&,
                                       ConstDeviceJetView<float>,
                                       ConstDeviceMatrixView<float>,
                                       const float*,
                                       DeviceJetView<float>);
template void lapnet_linear_jet<double>(CudaContext&,
                                        ConstDeviceJetView<double>,
                                        ConstDeviceMatrixView<double>,
                                        const double*,
                                        DeviceJetView<double>);
}  // namespace detail

template <class T>
GpuLapNet<T>::GpuLapNet(CudaContext& ctx, const net::LapNetWavefunction& cpu)
    : cpu_(cpu), d_params_(cpu.num_params()), atoms_(cpu.atoms_.size()), spins_(cpu.system().num_electrons()) {
  std::vector<double> params(num_params());
  cpu.get_params(params.data());
  upload_params(ctx, params.data());
  detail::upload_fp64_array(ctx, cpu.atoms_.data(), atoms_.data(), atoms_.size());
  auto spin = cpu.system().canonical_spins();
  detail::upload_fp64_array(ctx, spin.data(), spins_.data(), spin.size());
  if (!cpu_.features_.z_scale.empty()) {
    d_z_scales_.upload(cpu_.features_.z_scale.data(), cpu_.features_.z_scale.size(), ctx.stream());
    ctx.synchronize();
  }
}
template <class T>
void GpuLapNet<T>::upload_params(CudaContext& ctx, const double* p) {
  detail::upload_fp64_array(ctx, p, d_params_.data(), num_params());
}
template <class T>
void GpuLapNet<T>::download_params(CudaContext& ctx, double* p) const {
  detail::download_fp64_array(ctx, d_params_.data(), p, num_params());
}

template <class T>
struct GpuLapNet<T>::Evaluation {
  using Jet = DeviceJetView<T>;
  using Mat = DeviceMatrixView<T>;
  struct Node {
    Jet x;
    Mat adj;
  };
  CudaContext& ctx;
  const GpuLapNet& gpu;
  const net::LapNetWavefunction& cpu;
  const T* params;
  int n;
  bool record;
  std::size_t batch;
  Mat jac;
  DeviceKfacStats<T>* stats;
  detail::BackwardTape tape;
  T *ae{}, *rae{}, *ee{}, *ree{};
  Jet ae_local{}, rae_local{};

  std::size_t count;
  T* aggregate;
  Evaluation(CudaContext& c,
             const GpuLapNet& g,
             const T* p,
             std::size_t walkers,
             std::size_t total,
             bool rec,
             Mat scores = {},
             DeviceKfacStats<T>* k = nullptr,
             T* grad = nullptr)
      : ctx(c),
        gpu(g),
        cpu(g.cpu_),
        params(p),
        n(cpu.sys_.num_electrons()),
        record(rec),
        batch(total),
        jac(scores),
        stats(k),
        count(walkers),
        aggregate(grad) {}
  Node alloc(int width, int d) {
    // The primal tape uses contiguous [B*N,C] matrices; derivative Jets are [B,D+2,N,C].
    return {make_device_arena_jet<T>(ctx.arena(), d ? count : 1, d, d ? n : count * n, width, d == 0, ctx.stream()),
            record ? make_device_arena_matrix<T>(ctx.arena(), count * n, width, true, ctx.stream()) : Mat{}};
  }
  Mat val(Node node) { return {node.x.data(), count * n, node.x.channels()}; }
  Node linear(Node x, std::size_t id) {
    const auto b = cpu.blocks_[id];
    Node y = alloc(b.out_dim, x.x.coord_dim());
    ConstDeviceMatrixView<T> w(params + b.offset, b.in_dim, b.out_dim);
    const T* bias = b.has_bias ? params + b.bias_offset : nullptr;
    if constexpr (std::is_same_v<T, float>) {
      detail::lapnet_linear_jet<T>(ctx, x.x, w, bias, y.x);
    } else if (x.x.coord_dim() == 0) {
      // The contiguous primal tape never consumes the placeholder Laplacian plane.
      blas::gemm<T>(ctx, val(x), w, val(y));
      if (bias)
        cuda_add_bias_jet<T>(ctx, bias, y.x);
    } else {
      cuda_linear_jet<T>(ctx, x.x, w, bias, y.x);
    }
    if (record)
      tape.record([=] {
        detail::linear_vjp_chunked<T>(ctx, count, batch, n, val(x), w, y.adj, x.adj,
                                      aggregate ? Mat(aggregate + b.offset, b.in_dim, b.out_dim) : Mat{},
                                      aggregate && b.has_bias ? aggregate + b.bias_offset : nullptr, true, true, stats,
                                      id, b.has_bias, jac, b.offset, b.bias_offset);
      });
    return y;
  }
  Node norm(Node x, std::size_t id) {
    if (!cpu.cfg_.use_layer_norm)
      return x;
    Node y = alloc(cpu.width_, x.x.coord_dim());
    auto s = cpu.blocks_[id].offset, b = cpu.blocks_[id + 1].offset;
    cuda_layernorm_jet<T>(ctx, x.x, params + s, params + b, 1e-6, y.x);
    if (record)
      tape.record([=] {
        detail::layernorm_vjp_walkers<T>(ctx, count, n, val(x), y.adj, x.adj, params, b, s, 1e-6, aggregate, jac, true);
      });
    return y;
  }
  Node residual(Node x, Node update, bool tanh) {
    Node y = x.x.coord_dim() ? x : alloc(cpu.width_, x.x.coord_dim());
    if (tanh)
      cuda_tanh_jet<T>(ctx, update.x, update.x);
    cuda_add_jet<T>(ctx, x.x, update.x, y.x);
    if (record)
      tape.record([=] {
        blas::axpy<T>(ctx, y.adj.size(), 1, y.adj.data(), x.adj.data());
        if (tanh)
          cuda_tanh_vjp_from_output<T>(ctx, update.x.data(), y.adj.data(), update.adj.data(), y.adj.size(), true);
        else
          blas::axpy<T>(ctx, y.adj.size(), 1, y.adj.data(), update.adj.data());
      });
    return y;
  }
  Node attention(Node qk, Node v, bool local_values) {
    int h = cpu.cfg_.num_heads, f = cpu.cfg_.heads_dim, m = h * n * n;
    const std::size_t scores = count * m;
    Node y = alloc(cpu.width_, v.x.coord_dim());
    auto s = ctx.arena().template alloc<Score<T>>(scores);
    project_scores<<<grid(scores), 128, 0, ctx.stream()>>>(qk.x, n, h, f, count, s);
    FERMINET_CUDA_LAUNCH_CHECK();
    normalize_scores<<<grid(count * n * h), 128, 0, ctx.stream()>>>(s, n, count * n * h);
    FERMINET_CUDA_LAUNCH_CHECK();
    attend_value<<<grid(count * n * cpu.width_), 128, 0, ctx.stream()>>>(s, v.x, y.x, f, n, count);
    FERMINET_CUDA_LAUNCH_CHECK();
    if (v.x.coord_dim()) {
      if (!local_values && std::is_same_v<T, float> && f >= kGradTile && n >= kGradWarps) {
        const dim3 blocks(count * y.x.coord_dim(), (n + kGradTile - 1) / kGradTile,
                          h * ((f + kGradTile - 1) / kGradTile));
        attend_grad_tiled<<<blocks, dim3(kGradTile, kGradWarps), 0, ctx.stream()>>>(s, v.x, y.x, f, n);
        FERMINET_CUDA_LAUNCH_CHECK();
      } else {
        attend_grad<<<grid(count * y.x.flat_dim() * y.x.coord_dim()), 128, 0, ctx.stream()>>>(s, v.x, y.x, f, n, count,
                                                                                              local_values);
        FERMINET_CUDA_LAUNCH_CHECK();
      }
      attend_lap<<<grid(count * n * cpu.width_), 128, 0, ctx.stream()>>>(s, v.x, y.x, f, n, count);
      FERMINET_CUDA_LAUNCH_CHECK();
    }
    if (record)
      tape.record([=] {
        auto ds = ctx.arena().template alloc<T>(scores);
        score_vjp<<<grid(scores), 128, 0, ctx.stream()>>>(s, v.x.data(), y.x.data(), y.adj.data(), n, h, f, count, ds);
        FERMINET_CUDA_LAUNCH_CHECK();
        attention_vjp<<<grid(count * n * h * f), 128, 0, ctx.stream()>>>(s, ds, qk.x.data(), y.adj.data(), n, h * f, f,
                                                                         count, qk.adj.data(), v.adj.data());
        FERMINET_CUDA_LAUNCH_CHECK();
      });
    return y;
  }
  Node forward(const T* r, bool jet, const T* metric = nullptr) {
    auto fp = detail::GpuFeatureParams::from_spec(cpu.features_, gpu.d_z_scales_.data());
    int na = cpu.sys_.num_atoms(), fin = cpu.features_.d1_in;
    Node input = alloc(fin + 1, jet ? 3 : 0);
    if (jet) {
      Node features = alloc(fin, 3);
      ae_local = make_device_arena_jet<T>(ctx.arena(), count * n, 3, na, 3);
      rae_local = make_device_arena_jet<T>(ctx.arena(), count * n, 3, na, 1);
      detail::cuda_build_one_electron_feature_jet_batch<T>(ctx, count, fp, r, gpu.atoms_.data(), metric, features.x,
                                                           ae_local, rae_local);
      detail::cuda_append_spins_jet_batch<T>(ctx, features.x, gpu.spins_.data(), input.x);
    } else {
      ae = ctx.arena().template alloc<T>(count * n * na * 3);
      rae = ctx.arena().template alloc<T>(count * n * na);
      ee = ctx.arena().template alloc<T>(count * n * n * 3);
      ree = ctx.arena().template alloc<T>(count * n * n);
      auto f = ctx.arena().template alloc<T>(count * n * fin);
      detail::cuda_build_raw_coords_batch<T>(ctx, count, n, na, r, gpu.atoms_.data(), ae, rae, ee, ree);
      detail::cuda_eval_input_features_primal_batch<T>(ctx, count, fp, ae, rae, nullptr, nullptr, f, nullptr);
      detail::cuda_append_spins_primal_batch<T>(ctx, count, n, fin, f, gpu.spins_.data(), input.x.data());
    }
    Node local = linear(input, cpu.input_), dense = local;
    if (jet) {
      dense = alloc(cpu.width_, 3 * n);
      expand_local<<<grid(dense.x.total_size()), 128, 0, ctx.stream()>>>(local.x, dense.x);
      FERMINET_CUDA_LAUNCH_CHECK();
    }
    for (const auto& l : cpu.layers_) {
      // During coordinate differentiation both residual streams update their
      // persistent storage in place. Only the parameter VJP keeps a tape.
      const auto layer_start = ctx.arena().save();
      // Keep the FP32 primal projection shape stable near determinant nodes.
      const bool first = &l == &cpu.layers_.front();
      const bool project_local = jet && std::is_same_v<T, double> && first;
      Node qk = linear(norm(local, l.qk_norm), l.qk);
      Node v = linear(norm(project_local ? local : dense, l.value_norm), l.value);
      if (project_local) {
        Node full = alloc(cpu.width_, 3 * n);
        expand_local<<<grid(full.x.total_size()), 128, 0, ctx.stream()>>>(v.x, full.x);
        FERMINET_CUDA_LAUNCH_CHECK();
        v = full;
      }
      dense = residual(dense, linear(attention(qk, v, first), l.output), false);
      dense = residual(dense, linear(norm(dense, l.post_norm), l.update), true);
      for (auto id : l.local)
        local = residual(local, linear(local, id), true);
      if (jet)
        ctx.arena().restore(layer_start);
    }
    return dense;
  }
  void reverse() {
    tape.backward();
    if (cpu.cfg_.abs_isotropic)
      for (auto& ch : cpu.envelope_.channels) {
        auto size = cpu.blocks_[ch.blk_sigma].size;
        Mat gradients = aggregate ? Mat(aggregate, 1, gpu.num_params()) : jac;
        sigma_vjp<<<grid(gradients.rows() * size), 128, 0, ctx.stream()>>>(gpu.d_params() + ch.off_sigma, gradients,
                                                                           ch.off_sigma, size);
        FERMINET_CUDA_LAUNCH_CHECK();
      }
  }
};

template <class T>
const T* GpuLapNet<T>::evaluation_params(CudaContext& ctx) const {
  if (!cpu_.cfg_.abs_isotropic)
    return d_params();
  auto p = ctx.arena().template alloc<T>(num_params());
  FERMINET_CUDA_CHECK(cudaMemcpyAsync(p, d_params(), num_params() * sizeof(T), cudaMemcpyDeviceToDevice, ctx.stream()));
  for (const auto& ch : cpu_.envelope_.channels) {
    auto size = cpu_.blocks_[ch.blk_sigma].size;
    abs_sigma<<<grid(size), 128, 0, ctx.stream()>>>(d_params() + ch.off_sigma, p + ch.off_sigma, size);
    FERMINET_CUDA_LAUNCH_CHECK();
  }
  return p;
}

template <class T>
void GpuLapNet<T>::eval_log_psi_batch(CudaContext& ctx, std::size_t b, const T* r, T* sign, T* log) const {
  DeviceArenaScope outer(ctx.arena());
  const auto params = evaluation_params(ctx);
  this->walker_chunks(ctx, b, this->log_psi_chunk_size_, this->Forward, 0, [&](std::size_t i, std::size_t count) {
    DeviceArenaScope scope(ctx.arena());
    Evaluation e(ctx, *this, params, count, b, false);
    auto y = e.forward(r + i * 3 * e.n, false);
    detail::cuda_eval_orbitals_and_slater_primal_batch<T>(ctx, count, cpu_.orbitals_, cpu_.envelope_, cpu_.jastrow_,
                                                          params, nullptr, 0, e.val(y), e.ae, e.rae, e.ee, e.ree,
                                                          sign ? sign + i : nullptr, log ? log + i : nullptr);
  });
}

template <class T>
void GpuLapNet<T>::eval_jet_batch(CudaContext& ctx,
                                  std::size_t b,
                                  const T* r,
                                  T* sign,
                                  T* log,
                                  T* grad,
                                  T* lap,
                                  const T* metric) const {
  DeviceArenaScope outer(ctx.arena());
  const auto params = evaluation_params(ctx);
  this->walker_chunks(ctx, b, this->jet_chunk_size_, this->Jet, metric != nullptr,
                      [&](std::size_t i, std::size_t count) {
                        DeviceArenaScope scope(ctx.arena());
                        Evaluation e(ctx, *this, params, count, b, false);
                        auto pos = r + i * 3 * e.n, m = metric ? metric + i * 9 * e.n : nullptr;
                        auto y = e.forward(pos, true, m);
                        detail::cuda_eval_orbitals_and_slater_jet_batch<T>(
                            ctx, count, cpu_.orbitals_, cpu_.envelope_, cpu_.jastrow_, params, nullptr, 0, y.x,
                            e.ae_local, e.rae_local, pos, m, sign ? sign + i : nullptr, log ? log + i : nullptr,
                            grad ? grad + i * 3 * e.n : nullptr, lap ? lap + i : nullptr, 0, std::is_same_v<T, float>);
                      });
}

template <class T>
void GpuLapNet<T>::eval_param_grad_batch_view(CudaContext& ctx,
                                              std::size_t b,
                                              const T* r,
                                              const T* weights,
                                              T* dp,
                                              DeviceMatrixView<T> out,
                                              DeviceKfacStats<T>* stats,
                                              T* sign,
                                              T* log) const {
  if (stats) {
    if (stats->num_blocks() != cpu_.blocks_.size())
      stats->init(cpu_.blocks_);
    stats->zero_async(ctx);
  }
  if (dp)
    FERMINET_CUDA_CHECK(cudaMemsetAsync(dp, 0, num_params() * sizeof(T), ctx.stream()));
  DeviceArenaScope outer(ctx.arena());
  const auto params = evaluation_params(ctx);
  this->walker_chunks(
      ctx, b, this->vjp_chunk_size_, this->Vjp, this->vjp_mode(stats, out, dp), [&](std::size_t i, std::size_t count) {
        DeviceArenaScope scope(ctx.arena());
        auto rows = out.empty() ? make_device_arena_matrix<T>(ctx.arena(), count, num_params())
                                : out.submatrix(i, 0, count, num_params());
        FERMINET_CUDA_CHECK(
            cudaMemset2DAsync(rows.data(), rows.ld() * sizeof(T), 0, num_params() * sizeof(T), count, ctx.stream()));
        Evaluation e(ctx, *this, params, count, b, true, rows, stats);
        auto y = e.forward(r + i * 3 * e.n, false);
        detail::cuda_eval_orbitals_and_slater_vjp_batch<T>(
            ctx, count, b, cpu_.orbitals_, cpu_.envelope_, cpu_.jastrow_, params, nullptr, 0, e.val(y), e.ae, e.rae,
            e.ee, e.ree, nullptr, y.adj, nullptr, rows, stats, sign ? sign + i : nullptr, log ? log + i : nullptr);
        e.reverse();
        if (stats)
          detail::accumulate_kfac_diagonals_from_spring_O<T>(ctx, count, b, rows, *stats);
        if (dp) {
          accumulate_params<T><<<grid(num_params()), 128, 0, ctx.stream()>>>(rows, weights ? weights + i : nullptr, dp);
          FERMINET_CUDA_LAUNCH_CHECK();
        }
      });
}

template <class T>
double GpuLapNet<T>::eval_orbitals_mse_grad_batch(CudaContext& ctx,
                                                  std::size_t b,
                                                  const T* r,
                                                  const T* alpha,
                                                  const T* beta,
                                                  T* dp) const {
  double loss = 0;
  if (dp)
    FERMINET_CUDA_CHECK(cudaMemsetAsync(dp, 0, num_params() * sizeof(T), ctx.stream()));
  DeviceArenaScope outer(ctx.arena());
  const auto params = evaluation_params(ctx);
  this->walker_chunks(
      ctx, b, this->vjp_chunk_size_, this->Pretrain, dp != nullptr, [&](std::size_t i, std::size_t count) {
        DeviceArenaScope scope(ctx.arena());
        auto chunk_grad = dp ? ctx.arena().template alloc_zero<T>(num_params(), ctx.stream()) : nullptr;
        Evaluation e(ctx, *this, params, count, b, dp != nullptr, {}, nullptr, chunk_grad);
        auto y = e.forward(r + i * 3 * e.n, false);
        auto a = system().n_alpha(), d = system().n_beta();
        loss += detail::cuda_eval_orbitals_mse_vjp_batch<T>(
            ctx, count, b, cpu_.orbitals_, cpu_.envelope_, cpu_.jastrow_, params, nullptr, e.val(y), e.ae, e.rae, e.ee,
            e.ree, alpha ? alpha + i * a * a : nullptr, beta ? beta + i * d * d : nullptr, y.adj, chunk_grad);
        if (dp) {
          e.reverse();
          blas::axpy<T>(ctx, num_params(), 1, chunk_grad, dp);
        }
      });
  return loss;
}

template class GpuLapNet<float>;
template class GpuLapNet<double>;
}  // namespace ferminet::cuda
