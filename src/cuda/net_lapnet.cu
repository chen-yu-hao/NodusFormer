#include "ferminet/cuda/net.hpp"
#include "src/cuda/net_common.cuh"

#include <functional>

namespace ferminet::cuda {
namespace {
inline unsigned grid(std::size_t count) { return (count + 127) / 128; }

template <class T>
__global__ void expand_local(DeviceJetView<T> local, DeviceJetView<T> full) {
  std::size_t t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= full.total_size()) return;
  const auto p = t / full.flat_dim(), c = t % full.flat_dim(), i = c / full.channels();
  if (p == 0)
    full.data()[t] = local.data()[c];
  else if (p == full.num_planes() - 1)
    full.data()[t] = local.lap_ptr(0)[c];
  else
    full.data()[t] = (p - 1) / 3 == i ? local.grad_ptr(0, (p - 1) % 3)[c] : T(0);
}

// Each score depends on two electron coordinates. Keep just the two sets of
// three derivatives, combining coincident indices before taking their norm.
template <class T>
struct Score {
  T value, qi[3], kj[3], lap;
};

template <class T>
__global__ void project_scores(DeviceJetView<T> qk, int n, int heads, int dim, Score<T>* scores) {
  int row = blockIdx.x * blockDim.x + threadIdx.x;
  if (row >= n * n * heads) return;
  int j = row % n, i = row / n % n, h = row / (n * n), w = dim * heads;
  int q = 2 * w * i + h * dim, k = 2 * w * j + w + h * dim;
  T scale = T(1) / sqrt(T(dim));
  Score<T> s{};
  for (int c = 0; c < dim; ++c, ++q, ++k) {
    T x = qk.data()[q], y = qk.data()[k];
    s.value += x * y;
    if (qk.coord_dim()) {
      s.lap += qk.lap_ptr(0)[q] * y + x * qk.lap_ptr(0)[k];
      for (int a = 0; a < 3; ++a) {
        T dx = qk.grad_ptr(0, a)[q], dy = qk.grad_ptr(0, a)[k];
        s.qi[a] += dx * y;
        s.kj[a] += x * dy;
        if (i == j) s.lap += T(2) * dx * dy;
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
  int row = blockIdx.x * blockDim.x + threadIdx.x;
  if (row >= rows) return;
  auto s = scores + row * n;
  T shift = s[0].value;
  for (int j = 1; j < n; ++j) shift = max(shift, s[j].value);
  T z = 0;
  for (int j = 0; j < n; ++j) {
    s[j].value = exp(s[j].value - shift);
    z += s[j].value;
  }
  for (int j = 0; j < n; ++j) s[j].value /= z;
}

template <class T>
__global__ void attend_value(const Score<T>* scores, DeviceJetView<T> v, DeviceJetView<T> out, int dim) {
  int t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= out.flat_dim()) return;
  int w = v.channels(), n = v.num_tokens(), i = t / w, c = t % w;
  auto s = scores + ((c / dim) * n + i) * n;
  T y = 0;
  for (int j = 0; j < n; ++j) y += s[j].value * v.data()[j * w + c];
  out.data()[t] = y;
}

template <class T>
__global__ void attend_grad(const Score<T>* scores, DeviceJetView<T> v, DeviceJetView<T> out, int dim) {
  std::size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= out.coord_dim() * out.flat_dim()) return;
  int t = idx % out.flat_dim(), d = idx / out.flat_dim(), w = v.channels(), n = v.num_tokens(),
      i = t / w, c = t % w;
  auto s = scores + ((c / dim) * n + i) * n;
  T g = 0;
  for (int j = 0; j < n; ++j) {
    T ds = (d / 3 == i ? s[j].qi[d % 3] : T(0)) + (d / 3 == j ? s[j].kj[d % 3] : T(0));
    g += s[j].value * (v.grad_ptr(0, d)[j * w + c] + ds * (v.data()[j * w + c] - out.data()[t]));
  }
  out.grad_ptr(0, d)[t] = g;
}

template <class T>
__global__ void attend_lap(const Score<T>* scores, DeviceJetView<T> v, DeviceJetView<T> out, int dim) {
  int t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= out.flat_dim()) return;
  int w = v.channels(), n = v.num_tokens(), i = t / w, c = t % w;
  auto s = scores + ((c / dim) * n + i) * n;
  T lap = 0;
  for (int j = 0; j < n; ++j) {
    int k = j * w + c;
    T term = v.lap_ptr(0)[k] + s[j].lap * (v.data()[k] - out.data()[t]);
    for (int a = 0; a < 3; ++a) {
      term += 2 * s[j].qi[a] * (v.grad_ptr(0, 3 * i + a)[k] - out.grad_ptr(0, 3 * i + a)[t]);
      term += 2 * s[j].kj[a] * (v.grad_ptr(0, 3 * j + a)[k] - out.grad_ptr(0, 3 * j + a)[t]);
    }
    lap += s[j].value * term;
  }
  out.lap_ptr(0)[t] = lap;
}

template <class T>
__global__ void score_vjp(const Score<T>* scores, const T* v, const T* y, const T* dy, int n, int heads,
                          int dim, T* ds) {
  int t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= n * n * heads) return;
  int j = t % n, i = t / n % n, h = t / (n * n), w = heads * dim;
  T val = 0;
  for (int c = h * dim; c < (h + 1) * dim; ++c) val += dy[i * w + c] * (v[j * w + c] - y[i * w + c]);
  ds[t] = val * scores[t].value / sqrt(T(dim));
}

template <class T>
__global__ void attention_vjp(const Score<T>* s, const T* ds, const T* qk, const T* dy, int n, int w,
                              int dim, T* dqk, T* dv) {
  int t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= n * w) return;
  int i = t / w, c = t % w, h = c / dim;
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
  int k = blockIdx.x * blockDim.x + threadIdx.x;
  if (k < count) transformed[k] = abs(raw[k]);
}
template <class T>
__global__ void sigma_vjp(const T* raw, T* gradient, int count) {
  int k = blockIdx.x * blockDim.x + threadIdx.x;
  if (k < count && raw[k] < 0) gradient[k] = -gradient[k];
}
template <class T>
__global__ void accumulate_params(const T* row, const T* weight, T* result, int count) {
  int k = blockIdx.x * blockDim.x + threadIdx.x;
  if (k < count) result[k] += row[k] * (weight ? *weight : T(1));
}
}  // namespace

template <class T>
GpuLapNet<T>::GpuLapNet(CudaContext& ctx, const net::LapNetWavefunction& cpu)
    : cpu_(cpu),
      d_params_(cpu.num_params()),
      atoms_(cpu.atoms_.size()),
      spins_(cpu.system().num_electrons()) {
  std::vector<double> params(num_params());
  cpu.get_params(params.data());
  upload_params(ctx, params.data());
  detail::upload_fp64_array(ctx, cpu.atoms_.data(), atoms_.data(), atoms_.size());
  auto spin = cpu.system().canonical_spins();
  detail::upload_fp64_array(ctx, spin.data(), spins_.data(), spin.size());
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
  std::vector<std::function<void()>> tape;
  T *ae{}, *rae{}, *ee{}, *ree{};
  Jet ae_local{}, rae_local{};

  Evaluation(CudaContext& c, const GpuLapNet& g, std::size_t b, bool rec, Mat row = {},
             DeviceKfacStats<T>* k = nullptr)
      : ctx(c),
        gpu(g),
        cpu(g.cpu_),
        params(g.d_params()),
        n(cpu.sys_.num_electrons()),
        record(rec),
        batch(b),
        jac(row),
        stats(k) {
    if (cpu.cfg_.abs_isotropic) {
      auto p = ctx.arena().template alloc<T>(gpu.num_params());
      FERMINET_CUDA_CHECK(cudaMemcpyAsync(p, params, gpu.num_params() * sizeof(T),
                                          cudaMemcpyDeviceToDevice, ctx.stream()));
      for (auto& ch : cpu.envelope_.channels) {
        auto count = cpu.blocks_[ch.blk_sigma].size;
        abs_sigma<<<grid(count), 128, 0, ctx.stream()>>>(params + ch.off_sigma, p + ch.off_sigma,
                                                         int(count));
      }
      params = p;
    }
  }
  Node alloc(int width, int d) {
    return {make_device_arena_jet<T>(ctx.arena(), 1, d, n, width, true, ctx.stream()),
            record ? make_device_arena_matrix<T>(ctx.arena(), n, width, true, ctx.stream()) : Mat{}};
  }
  Mat val(Node node) { return {node.x.data(), std::size_t(n), node.x.channels()}; }
  Node linear(Node x, std::size_t id) {
    const auto b = cpu.blocks_[id];
    Node y = alloc(b.out_dim, x.x.coord_dim());
    ConstDeviceMatrixView<T> w(params + b.offset, b.in_dim, b.out_dim);
    cuda_linear_jet<T>(ctx, x.x, w, b.has_bias ? params + b.bias_offset : nullptr, y.x);
    if (record)
      tape.emplace_back([=] {
        detail::linear_vjp_chunked<T>(ctx, 1, batch, n, val(x), w, y.adj, x.adj, {}, nullptr, true, true,
                                      stats, id, b.has_bias, jac, b.offset, b.bias_offset);
      });
    return y;
  }
  Node norm(Node x, std::size_t id) {
    if (!cpu.cfg_.use_layer_norm) return x;
    Node y = alloc(cpu.width_, x.x.coord_dim());
    auto s = cpu.blocks_[id].offset, b = cpu.blocks_[id + 1].offset;
    cuda_layernorm_jet<T>(ctx, x.x, params + s, params + b, 1e-6, y.x);
    if (record)
      tape.emplace_back([=] {
        cuda_layernorm_vjp<T>(ctx, val(x), params + s, 1e-6, y.adj, x.adj, jac.data() + s,
                              jac.data() + b, true, true);
      });
    return y;
  }
  Node residual(Node x, Node update, bool tanh) {
    Node y = alloc(cpu.width_, x.x.coord_dim());
    if (tanh) cuda_tanh_jet<T>(ctx, update.x, update.x);
    cuda_add_jet<T>(ctx, x.x, update.x, y.x);
    if (record)
      tape.emplace_back([=] {
        blas::axpy<T>(ctx, y.adj.size(), 1, y.adj.data(), x.adj.data());
        if (tanh)
          cuda_tanh_vjp_from_output<T>(ctx, update.x.data(), y.adj.data(), update.adj.data(),
                                       y.adj.size(), true);
        else
          blas::axpy<T>(ctx, y.adj.size(), 1, y.adj.data(), update.adj.data());
      });
    return y;
  }
  Node attention(Node qk, Node v) {
    int h = cpu.cfg_.num_heads, f = cpu.cfg_.heads_dim, m = h * n * n;
    Node y = alloc(cpu.width_, v.x.coord_dim());
    auto s = ctx.arena().template alloc<Score<T>>(m);
    project_scores<<<grid(m), 128, 0, ctx.stream()>>>(qk.x, n, h, f, s);
    normalize_scores<<<grid(n * h), 128, 0, ctx.stream()>>>(s, n, n * h);
    attend_value<<<grid(y.x.flat_dim()), 128, 0, ctx.stream()>>>(s, v.x, y.x, f);
    if (v.x.coord_dim()) {
      attend_grad<<<grid(y.x.flat_dim() * y.x.coord_dim()), 128, 0, ctx.stream()>>>(s, v.x, y.x, f);
      attend_lap<<<grid(y.x.flat_dim()), 128, 0, ctx.stream()>>>(s, v.x, y.x, f);
    }
    if (record)
      tape.emplace_back([=] {
        auto ds = ctx.arena().template alloc<T>(m);
        score_vjp<<<grid(m), 128, 0, ctx.stream()>>>(s, v.x.data(), y.x.data(), y.adj.data(), n, h, f,
                                                     ds);
        attention_vjp<<<grid(n * h * f), 128, 0, ctx.stream()>>>(s, ds, qk.x.data(), y.adj.data(), n,
                                                                 h * f, f, qk.adj.data(), v.adj.data());
      });
    return y;
  }
  Node forward(const T* r, bool jet, const T* metric = nullptr) {
    auto fp = detail::GpuFeatureParams::from_spec(cpu.features_);
    int na = cpu.sys_.num_atoms(), fin = cpu.features_.d1_in;
    Node input = alloc(fin + 1, jet ? 3 : 0);
    if (jet) {
      Node features = alloc(fin, 3);
      ae_local = make_device_arena_jet<T>(ctx.arena(), n, 3, na, 3);
      rae_local = make_device_arena_jet<T>(ctx.arena(), n, 3, na, 1);
      detail::cuda_build_one_electron_feature_jet_batch<T>(ctx, 1, fp, r, gpu.atoms_.data(), metric,
                                                           features.x, ae_local, rae_local);
      detail::cuda_append_spins_jet_batch<T>(ctx, features.x, gpu.spins_.data(), input.x);
    } else {
      ae = ctx.arena().template alloc<T>(n * na * 3);
      rae = ctx.arena().template alloc<T>(n * na);
      ee = ctx.arena().template alloc<T>(n * n * 3);
      ree = ctx.arena().template alloc<T>(n * n);
      auto f = ctx.arena().template alloc<T>(n * fin);
      detail::cuda_build_raw_coords_batch<T>(ctx, 1, n, na, r, gpu.atoms_.data(), ae, rae, ee, ree);
      detail::cuda_eval_input_features_primal_batch<T>(ctx, 1, fp, ae, rae, nullptr, nullptr, f,
                                                       nullptr);
      detail::cuda_append_spins_primal_batch<T>(ctx, 1, n, fin, f, gpu.spins_.data(), input.x.data());
    }
    Node local = linear(input, cpu.input_), dense = local;
    if (jet) {
      dense = alloc(cpu.width_, 3 * n);
      expand_local<<<grid(dense.x.total_size()), 128, 0, ctx.stream()>>>(local.x, dense.x);
    }
    for (const auto& l : cpu.layers_) {
      Node qk = linear(norm(local, l.qk_norm), l.qk);
      Node v = linear(norm(dense, l.value_norm), l.value);
      dense = residual(dense, linear(attention(qk, v), l.output), false);
      dense = residual(dense, linear(norm(dense, l.post_norm), l.update), true);
      for (auto id : l.local) local = residual(local, linear(local, id), true);
    }
    return dense;
  }
  void reverse() {
    for (auto it = tape.rbegin(); it != tape.rend(); ++it) (*it)();
    if (cpu.cfg_.abs_isotropic)
      for (auto& ch : cpu.envelope_.channels) {
        auto count = cpu.blocks_[ch.blk_sigma].size;
        sigma_vjp<<<grid(count), 128, 0, ctx.stream()>>>(gpu.d_params() + ch.off_sigma,
                                                         jac.data() + ch.off_sigma, int(count));
      }
  }
};

template <class T>
void GpuLapNet<T>::eval_log_psi_batch(CudaContext& ctx, std::size_t b, const T* r, T* sign,
                                      T* log) const {
  for (std::size_t i = 0; i < b; ++i) {
    DeviceArenaScope scope(ctx.arena());
    Evaluation e(ctx, *this, b, false);
    auto y = e.forward(r + i * 3 * e.n, false);
    detail::cuda_eval_orbitals_and_slater_primal_batch<T>(
        ctx, 1, cpu_.orbitals_, cpu_.envelope_, cpu_.jastrow_, e.params, nullptr, 0, e.val(y), e.ae,
        e.rae, e.ee, e.ree, sign ? sign + i : nullptr, log ? log + i : nullptr);
  }
}

template <class T>
void GpuLapNet<T>::eval_jet_batch(CudaContext& ctx, std::size_t b, const T* r, T* sign, T* log, T* grad,
                                  T* lap, const T* metric) const {
  for (std::size_t i = 0; i < b; ++i) {
    DeviceArenaScope scope(ctx.arena());
    Evaluation e(ctx, *this, b, false);
    auto pos = r + i * 3 * e.n, m = metric ? metric + i * 9 * e.n : nullptr;
    auto y = e.forward(pos, true, m);
    detail::cuda_eval_orbitals_and_slater_jet_batch<T>(
        ctx, 1, cpu_.orbitals_, cpu_.envelope_, cpu_.jastrow_, e.params, nullptr, 0, y.x, e.ae_local,
        e.rae_local, pos, m, sign ? sign + i : nullptr, log ? log + i : nullptr,
        grad ? grad + i * 3 * e.n : nullptr, lap ? lap + i : nullptr);
  }
}

template <class T>
void GpuLapNet<T>::eval_param_grad_batch_view(CudaContext& ctx, std::size_t b, const T* r,
                                              const T* weights, T* dp, DeviceMatrixView<T> out,
                                              DeviceKfacStats<T>* stats, T* sign, T* log) const {
  if (stats) {
    if (stats->num_blocks() != cpu_.blocks_.size()) stats->init(cpu_.blocks_);
    stats->zero_async(ctx);
  }
  if (dp) FERMINET_CUDA_CHECK(cudaMemsetAsync(dp, 0, num_params() * sizeof(T), ctx.stream()));
  for (std::size_t i = 0; i < b; ++i) {
    DeviceArenaScope scope(ctx.arena());
    auto row = out.empty() ? make_device_arena_matrix<T>(ctx.arena(), 1, num_params())
                           : out.submatrix(i, 0, 1, num_params());
    FERMINET_CUDA_CHECK(cudaMemsetAsync(row.data(), 0, num_params() * sizeof(T), ctx.stream()));
    Evaluation e(ctx, *this, b, true, row, stats);
    auto y = e.forward(r + i * 3 * e.n, false);
    detail::cuda_eval_orbitals_and_slater_vjp_batch<T>(
        ctx, 1, b, cpu_.orbitals_, cpu_.envelope_, cpu_.jastrow_, e.params, nullptr, 0, e.val(y), e.ae,
        e.rae, e.ee, e.ree, nullptr, y.adj, nullptr, row, stats, sign ? sign + i : nullptr,
        log ? log + i : nullptr);
    e.reverse();
    if (stats) detail::accumulate_kfac_diagonals_from_spring_O<T>(ctx, 1, b, row, *stats);
    if (dp)
      accumulate_params<<<grid(num_params()), 128, 0, ctx.stream()>>>(
          row.data(), weights ? weights + i : nullptr, dp, int(num_params()));
  }
}

template <class T>
double GpuLapNet<T>::eval_orbitals_mse_grad_batch(CudaContext& ctx, std::size_t b, const T* r,
                                                  const T* alpha, const T* beta, T* dp) const {
  double loss = 0;
  if (dp) FERMINET_CUDA_CHECK(cudaMemsetAsync(dp, 0, num_params() * sizeof(T), ctx.stream()));
  for (std::size_t i = 0; i < b; ++i) {
    DeviceArenaScope scope(ctx.arena());
    auto row = make_device_arena_matrix<T>(ctx.arena(), 1, num_params(), true, ctx.stream());
    Evaluation e(ctx, *this, b, dp != nullptr, row);
    auto y = e.forward(r + i * 3 * e.n, false);
    auto a = system().n_alpha(), d = system().n_beta();
    loss += detail::cuda_eval_orbitals_mse_vjp_batch<T>(
        ctx, 1, b, cpu_.orbitals_, cpu_.envelope_, cpu_.jastrow_, e.params, nullptr, e.val(y), e.ae,
        e.rae, e.ee, e.ree, alpha ? alpha + i * a * a : nullptr, beta ? beta + i * d * d : nullptr,
        y.adj, dp ? row.data() : nullptr);
    if (dp) {
      e.reverse();
      blas::axpy<T>(ctx, num_params(), 1, row.data(), dp);
    }
  }
  return loss;
}
template class GpuLapNet<float>;
template class GpuLapNet<double>;
}  // namespace ferminet::cuda
