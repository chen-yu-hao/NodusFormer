#include "opt_common.cuh"

namespace ferminet::cuda::opt {

namespace {
__global__ void pi_adjusted_2d_f64_kernel(const double* A,
                                          std::size_t d_a,
                                          const double* G,
                                          std::size_t d_g,
                                          double tilde_gamma,
                                          double* A_hat,
                                          double* G_hat) {
  __shared__ double smem[8];
  __shared__ double s_scalars[4];  // [n_a, n_g]

  double tr_a_loc = 0.0;
  for (std::size_t i = threadIdx.x; i < d_a; i += blockDim.x) {
    tr_a_loc += A[i * d_a + i];
  }
  const double tr_a = block_sum_f64(tr_a_loc, smem);
  __syncthreads();

  double tr_g_loc = 0.0;
  for (std::size_t i = threadIdx.x; i < d_g; i += blockDim.x) {
    tr_g_loc += G[i * d_g + i];
  }
  const double tr_g = block_sum_f64(tr_g_loc, smem);
  if (threadIdx.x == 0) {
    s_scalars[0] = (d_a > 0) ? (tr_a / static_cast<double>(d_a)) : 0.0;
    s_scalars[1] = (d_g > 0) ? (tr_g / static_cast<double>(d_g)) : 0.0;
  }
  __syncthreads();

  const double n_a = s_scalars[0];
  const double n_g = s_scalars[1];
  const double d_safe = fmax(tilde_gamma, 1.0e-30);
  const std::size_t sz_a = d_a * d_a;
  const std::size_t sz_g = d_g * d_g;

  if (n_a <= 0.0 || n_g <= 0.0) {
    const double c_k = std::sqrt(d_safe);
    for (std::size_t idx = threadIdx.x; idx < sz_a; idx += blockDim.x) {
      A_hat[idx] = ((idx / d_a) == (idx % d_a)) ? c_k : 0.0;
    }
    for (std::size_t idx = threadIdx.x; idx < sz_g; idx += blockDim.x) {
      G_hat[idx] = ((idx / d_g) == (idx % d_g)) ? c_k : 0.0;
    }
    return;
  }

  const int num_non_scalars = (d_a > 1 ? 1 : 0) + (d_g > 1 ? 1 : 0);
  if (num_non_scalars == 0) {
    if (threadIdx.x == 0) {
      const double c_k = std::sqrt(n_a * n_g + d_safe);
      if (d_a > 0) A_hat[0] = c_k;
      if (d_g > 0) G_hat[0] = c_k;
    }
    return;
  }

  const double c_k = std::exp(0.5 * (std::log(n_a) + std::log(n_g)));
  double d_hat = std::sqrt(d_safe) / c_k;
  if (num_non_scalars == 1) {
    d_hat = d_safe / (c_k * c_k);
  }

  if (d_a == 1) {
    if (threadIdx.x == 0) A_hat[0] = c_k;
  } else {
    const double scale_a = c_k / n_a;
    const double diag_add = c_k * d_hat;
    for (std::size_t idx = threadIdx.x; idx < sz_a; idx += blockDim.x) {
      const std::size_t r = idx / d_a;
      const std::size_t c = idx % d_a;
      double val = 0.5 * (A[r * d_a + c] + A[c * d_a + r]) * scale_a;
      if (r == c) val += diag_add;
      A_hat[idx] = val;
    }
  }

  if (d_g == 1) {
    if (threadIdx.x == 0) G_hat[0] = c_k;
  } else {
    const double scale_g = c_k / n_g;
    const double diag_add = c_k * d_hat;
    for (std::size_t idx = threadIdx.x; idx < sz_g; idx += blockDim.x) {
      const std::size_t r = idx / d_g;
      const std::size_t c = idx % d_g;
      double val = 0.5 * (G[r * d_g + c] + G[c * d_g + r]) * scale_g;
      if (r == c) val += diag_add;
      G_hat[idx] = val;
    }
  }
}
__global__ void diag_mean_f64_kernel(const double* M, std::size_t n, double* mean_out) {
  __shared__ double smem[8];
  double loc = 0.0;
  for (std::size_t i = threadIdx.x; i < n; i += blockDim.x) {
    loc += M[i * n + i];
  }
  const double sum = block_sum_f64(loc, smem);
  if (threadIdx.x == 0) {
    *mean_out = (n > 0) ? (sum / static_cast<double>(n)) : 0.0;
  }
}

}  // namespace

// =============================================================================
// 2. GpuKfacStats<T> & GpuKfacOptimizer<T>
// =============================================================================

template <typename T>
GpuKfacStats<T>::GpuKfacStats(CudaContext& ctx,
                              const std::vector<ParamBlockMeta>& blocks,
                              std::size_t num_params) {
  init(ctx, blocks, num_params);
}

template <typename T>
void GpuKfacStats<T>::init(CudaContext& ctx,
                           const std::vector<ParamBlockMeta>& blocks,
                           std::size_t /*num_params*/) {
  blocks_ = blocks;
  bufs_.clear();
  bufs_.resize(blocks_.size());
  for (std::size_t bi = 0; bi < blocks_.size(); ++bi) {
    const ParamBlockMeta& m = blocks_[bi];
    BlockBuffers& bb = bufs_[bi];
    if (m.kfac_type == ParamBlockType::DenseKronecker ||
        m.kfac_type == ParamBlockType::RepeatedDenseKronecker) {
      bb.d_a = m.in_dim + (m.has_bias ? 1 : 0);
      bb.d_g = m.out_dim;
      bb.n_sub = 1;
      bb.buf_a.resize(bb.d_a * bb.d_a, true, ctx.stream());
      bb.buf_g.resize(bb.d_g * bb.d_g, true, ctx.stream());
    } else if (m.kfac_type == ParamBlockType::QmcBlockedDense) {
      bb.d_a = 3;
      bb.d_g = m.out_dim;
      bb.n_sub = std::max<std::size_t>(m.repeat_count, 1);
      bb.buf_a.resize(bb.n_sub * bb.d_a * bb.d_a, true, ctx.stream());
      bb.buf_g.resize(bb.n_sub * bb.d_g * bb.d_g, true, ctx.stream());
    } else {
      bb.buf_diag.resize(m.size, true, ctx.stream());
    }
  }
}

template <typename T>
void GpuKfacStats<T>::zero_batch(CudaContext& ctx) {
  for (auto& bb : bufs_) {
    bb.buf_a.zero(ctx.stream());
    bb.buf_g.zero(ctx.stream());
    bb.buf_diag.zero(ctx.stream());
  }
}

template <typename T>
DeviceMatrixView<T> GpuKfacStats<T>::dense_A_view(std::size_t bi) {
  BlockBuffers& bb = bufs_.at(bi);
  return bb.buf_a.matrix_view(bb.d_a, bb.d_a);
}

template <typename T>
DeviceMatrixView<T> GpuKfacStats<T>::dense_G_view(std::size_t bi) {
  BlockBuffers& bb = bufs_.at(bi);
  return bb.buf_g.matrix_view(bb.d_g, bb.d_g);
}

template <typename T>
DeviceMatrixView<T> GpuKfacStats<T>::qmc_atom_A_view(std::size_t bi, std::size_t atom_j) {
  BlockBuffers& bb = bufs_.at(bi);
  assert(atom_j < bb.n_sub);
  return DeviceMatrixView<T>(bb.buf_a.data() + atom_j * bb.d_a * bb.d_a, bb.d_a, bb.d_a);
}

template <typename T>
DeviceMatrixView<T> GpuKfacStats<T>::qmc_atom_G_view(std::size_t bi, std::size_t atom_j) {
  BlockBuffers& bb = bufs_.at(bi);
  assert(atom_j < bb.n_sub);
  return DeviceMatrixView<T>(bb.buf_g.data() + atom_j * bb.d_g * bb.d_g, bb.d_g, bb.d_g);
}

template <typename T>
T* GpuKfacStats<T>::diag_ptr(std::size_t bi) {
  return bufs_.at(bi).buf_diag.data();
}

template <typename T>
void GpuKfacStats<T>::accumulate_diagonal_from_scores(CudaContext& ctx,
                                                      std::size_t bi,
                                                      ConstDeviceMatrixView<T> d_scores_b_x_sz,
                                                      bool normalize_by_batch) {
  BlockBuffers& bb = bufs_.at(bi);
  if (d_scores_b_x_sz.empty() || bb.buf_diag.empty()) return;
  const double scale =
      normalize_by_batch ? (1.0 / static_cast<double>(d_scores_b_x_sz.rows())) : 1.0;
  const unsigned int blk =
      static_cast<unsigned int>((d_scores_b_x_sz.cols() + kBlockThreads - 1) / kBlockThreads);
  accum_diag_from_scores_kernel<T>
      <<<blk, kBlockThreads, 0, ctx.stream()>>>(d_scores_b_x_sz, bb.buf_diag.data(), scale);
      FERMINET_CUDA_LAUNCH_CHECK();
}

template <typename T>
std::vector<GpuKfacBlockInput<T>> GpuKfacStats<T>::views(double scale) const {
  std::vector<GpuKfacBlockInput<T>> out(blocks_.size());
  for (std::size_t bi = 0; bi < blocks_.size(); ++bi) {
    const ParamBlockMeta& m = blocks_[bi];
    const BlockBuffers& bb = bufs_[bi];
    GpuKfacBlockInput<T>& v = out[bi];
    v.batch_scale = scale;
    if (m.kfac_type == ParamBlockType::DenseKronecker ||
        m.kfac_type == ParamBlockType::RepeatedDenseKronecker) {
      v.d_A = bb.buf_a.data();
      v.d_G = bb.buf_g.data();
    } else if (m.kfac_type == ParamBlockType::QmcBlockedDense) {
      v.d_A = bb.buf_a.data();
      v.d_G = bb.buf_g.data();
      v.sub_A.resize(bb.n_sub);
      v.sub_G.resize(bb.n_sub);
      for (std::size_t j = 0; j < bb.n_sub; ++j) {
        v.sub_A[j] = bb.buf_a.data() + j * bb.d_a * bb.d_a;
        v.sub_G[j] = bb.buf_g.data() + j * bb.d_g * bb.d_g;
      }
    } else {
      v.d_diag = bb.buf_diag.data();
    }
  }
  return out;
}

template <typename T>
GpuKfacOptimizer<T>::GpuKfacOptimizer(ferminet::opt::KfacConfig cfg,
                                      const std::vector<ParamBlockMeta>& blocks,
                                      std::size_t num_params,
                                      CudaContext* init_ctx)
    : cfg_(cfg), blocks_(blocks), num_params_(num_params) {
  if (num_params_ > 0 || init_ctx != nullptr) {
    validate_blocks_against_num_params(blocks_, num_params_, "GpuKfacOptimizer");
  }
  if (init_ctx != nullptr) {
    init(*init_ctx, blocks_, num_params_);
  }
}

template <typename T>
GpuKfacOptimizer<T>::GpuKfacOptimizer(const ferminet::opt::FermiNetConfig& full_cfg,
                                      const std::vector<ParamBlockMeta>& blocks,
                                      std::size_t num_params,
                                      CudaContext* init_ctx)
    : blocks_(blocks), num_params_(num_params) {
  ferminet::opt::FermiNetConfig synced = full_cfg;
  synced.sync_subconfigs();
  cfg_ = synced.optim.kfac;
  if (num_params_ > 0 || init_ctx != nullptr) {
    validate_blocks_against_num_params(blocks_, num_params_, "GpuKfacOptimizer");
  }
  if (init_ctx != nullptr) {
    init(*init_ctx, blocks_, num_params_);
  }
}

template <typename T>
void GpuKfacOptimizer<T>::init(CudaContext& ctx,
                               const std::vector<ParamBlockMeta>& blocks,
                               std::size_t num_params) {
  validate_blocks_against_num_params(blocks, num_params, "GpuKfacOptimizer::init");
  blocks_ = blocks;
  num_params_ = num_params;
  step_ = 0;
  data_seen_ = 0;
  inverses_ready_ = false;

  states_.clear();
  states_.resize(blocks_.size());
  std::vector<std::uint8_t> h_cov(num_params, 0);

  auto mark_range = [&](std::size_t off, std::size_t len) {
    const std::size_t end = std::min(off + len, num_params);
    for (std::size_t idx = off; idx < end; ++idx) h_cov[idx] = 1;
  };

  for (std::size_t bi = 0; bi < blocks_.size(); ++bi) {
    const ParamBlockMeta& m = blocks_[bi];
    BlockStateGpu& st = states_[bi];
    st.meta = m;
    if (m.kfac_type == ParamBlockType::DenseKronecker ||
        m.kfac_type == ParamBlockType::RepeatedDenseKronecker) {
      const std::size_t d_a = m.in_dim + (m.has_bias ? 1 : 0);
      const std::size_t d_g = m.out_dim;
      st.kron.resize(1);
      SubKroneckerGpu& sk = st.kron[0];
      sk.d_a = d_a;
      sk.d_g = d_g;
      sk.d_ema_a.resize(d_a * d_a, true, ctx.stream());
      sk.d_ema_g.resize(d_g * d_g, true, ctx.stream());
      sk.d_inv_a_scaled.resize(d_a * d_a, true, ctx.stream());
      const std::size_t g_cap = prefer_chol_solve_g(d_a, d_g) ? (d_g * d_g + 1) : (d_g * d_g);
      sk.d_inv_g_scaled.resize(g_cap, true, ctx.stream());
      sk.d_inv_g_scaled.resize(d_g * d_g, false, ctx.stream());
      mark_range(m.offset, m.in_dim * m.out_dim);
      if (m.has_bias) mark_range(m.bias_offset, m.out_dim);
    } else if (m.kfac_type == ParamBlockType::QmcBlockedDense) {
      const std::size_t n_atoms = std::max<std::size_t>(m.repeat_count, 1);
      const std::size_t d_a = 3;
      const std::size_t d_g = m.out_dim;
      const std::size_t g_cap = prefer_chol_solve_g(d_a, d_g) ? (d_g * d_g + 1) : (d_g * d_g);
      st.kron.resize(n_atoms);
      for (std::size_t j = 0; j < n_atoms; ++j) {
        SubKroneckerGpu& sk = st.kron[j];
        sk.d_a = d_a;
        sk.d_g = d_g;
        sk.d_ema_a.resize(d_a * d_a, true, ctx.stream());
        sk.d_ema_g.resize(d_g * d_g, true, ctx.stream());
        sk.d_inv_a_scaled.resize(d_a * d_a, true, ctx.stream());
        sk.d_inv_g_scaled.resize(g_cap, true, ctx.stream());
        sk.d_inv_g_scaled.resize(d_g * d_g, false, ctx.stream());
      }
      mark_range(m.offset, m.size);
    } else {
      st.d_ema_diag.resize(m.size, true, ctx.stream());
      st.d_inv_diag.resize(m.size, true, ctx.stream());
      mark_range(m.offset, m.size);
    }
  }

  d_covered_mask_.upload(h_cov.data(), num_params, ctx.stream());
  ctx.synchronize();
  d_velocities_.resize(num_params, true, ctx.stream());
  d_pgrad_.resize(num_params, true, ctx.stream());
  d_scalars_.resize(4, false, ctx.stream());
  d_info_.resize(2, false, ctx.stream());
  initialized_ = true;
  eigenbases_ready_ = false;
  rebuild_cached_descriptors(ctx);
}

template <typename T>
GpuKfacOptimizer<T> GpuKfacOptimizer<T>::clone(CudaContext& ctx) const {
  GpuKfacOptimizer result(cfg_, blocks_, num_params_, &ctx);
  auto copy = [&](const auto& src, auto& dest) {
    dest.resize(src.size());
    if (src.size()) FERMINET_CUDA_CHECK(cudaMemcpyAsync(dest.data(), src.data(),
        src.size() * sizeof(*src.data()), cudaMemcpyDeviceToDevice, ctx.stream()));
  };
  result.step_ = step_;
  result.data_seen_ = data_seen_;
  result.inverses_ready_ = inverses_ready_;
  result.eigenbases_ready_ = eigenbases_ready_;
  result.has_centered_diag_ = has_centered_diag_;
  result.centered_marginal_mode_ = centered_marginal_mode_;
  result.last_identity_weight_ = last_identity_weight_;
  copy(d_velocities_, result.d_velocities_);
  for (std::size_t i = 0; i < states_.size(); ++i) {
    const auto& src = states_[i];
    auto& dst = result.states_[i];
    dst.weight_diag = src.weight_diag;
    copy(src.d_ema_diag, dst.d_ema_diag);
    copy(src.d_inv_diag, dst.d_inv_diag);
    for (std::size_t j = 0; j < src.kron.size(); ++j) {
      const auto& a = src.kron[j];
      auto& b = dst.kron[j];
      b.weight_a = a.weight_a;
      b.weight_g = a.weight_g;
      copy(a.d_ema_a, b.d_ema_a); copy(a.d_ema_g, b.d_ema_g);
      copy(a.d_inv_a_scaled, b.d_inv_a_scaled); copy(a.d_inv_g_scaled, b.d_inv_g_scaled);
      copy(a.d_eig_q_a, b.d_eig_q_a); copy(a.d_eig_q_g, b.d_eig_q_g);
      copy(a.d_eig_s_a, b.d_eig_s_a); copy(a.d_eig_s_g, b.d_eig_s_g);
    }
  }
  result.rebuild_cached_descriptors(ctx);
  copy(d_kron_eig_means_, result.d_kron_eig_means_);
  if (result.eigenbases_ready_) {
    result.refresh_kron_eig_ptrs(ctx);
  }
  return result;
}

namespace {

template <typename T>
struct WmaUpdateItem {
  double* ema;
  const T* stat;
  const T* diag_mean;  // optional: if non-null, subtracts `2 * diag_mean[i]^2` for centered Fisher `2*Var(O)`
  std::size_t sz;
  double eta_old;
  double eta_new_scaled;
};

struct WmaTileItem {
  std::uint32_t item_idx;
  std::uint32_t elem_off;
  std::uint32_t elem_cnt;
};

template <typename T>
__global__ void wma_update_batched_tiled_kernel(const WmaUpdateItem<T>* items,
                                                const WmaTileItem* tiles,
                                                std::size_t num_tiles) {
  const std::size_t tid = static_cast<std::size_t>(blockIdx.x);
  if (tid >= num_tiles) return;
  const WmaTileItem t = tiles[tid];
  const WmaUpdateItem<T> it = items[t.item_idx];
  const std::size_t base = static_cast<std::size_t>(t.elem_off);
  const std::size_t cnt = static_cast<std::size_t>(t.elem_cnt);
  double* ema = it.ema + base;
  const T* stat = it.stat + base;
  const T* dmean = (it.diag_mean != nullptr) ? (it.diag_mean + base) : nullptr;
  const double eo = it.eta_old;
  const double en = it.eta_new_scaled;
  for (std::size_t i = threadIdx.x; i < cnt; i += blockDim.x) {
    double s = static_cast<double>(stat[i]);
    if (dmean != nullptr) {
      const double mu = static_cast<double>(dmean[i]);
      s = fmax(s - 2.0 * mu * mu, 0.0);
    }
    ema[i] = fma(eo, ema[i], en * s);
  }
}

}  // namespace

template <typename T>
void GpuKfacOptimizer<T>::update_ema(CudaContext& ctx,
                                     const std::vector<GpuKfacBlockInput<T>>& block_inputs,
                                     double cov_ema_decay) {
  if (!initialized_) {
    init(ctx, blocks_, num_params_);
  }
  if (block_inputs.empty()) return;
  if (block_inputs.size() != states_.size()) {
    throw std::invalid_argument("GpuKfacOptimizer::update_ema: block_inputs size mismatch");
  }

  std::vector<WmaUpdateItem<T>> h_items;
  h_items.reserve(2 * states_.size());
  auto add_wma = [&](double& weight, DeviceBuffer<double>& d_ema, const T* d_stat,
                     std::size_t sz, double bscale, const T* d_mean = nullptr) {
    if (d_stat == nullptr || sz == 0) return;
    weight = cov_ema_decay * weight + 1.0;
    const double safe_w = std::max(weight, 1.0e-30);
    const double eta_old = 1.0 - (1.0 / safe_w);
    const double eta_new_scaled = bscale / safe_w;
    h_items.push_back(WmaUpdateItem<T>{d_ema.data(), d_stat, d_mean, sz, eta_old, eta_new_scaled});
  };

  const std::size_t nb = states_.size();
  for (std::size_t bi = 0; bi < nb; ++bi) {
    BlockStateGpu& st = states_[bi];
    const GpuKfacBlockInput<T>& inp = block_inputs[bi];
    if (st.meta.kfac_type == ParamBlockType::DenseKronecker ||
        st.meta.kfac_type == ParamBlockType::RepeatedDenseKronecker) {
      SubKroneckerGpu& sk = st.kron[0];
      add_wma(sk.weight_a, sk.d_ema_a, inp.d_A, sk.d_a * sk.d_a, inp.batch_scale);
      add_wma(sk.weight_g, sk.d_ema_g, inp.d_G, sk.d_g * sk.d_g, inp.batch_scale);
    } else if (st.meta.kfac_type == ParamBlockType::QmcBlockedDense) {
      if ((!inp.sub_A.empty() && inp.sub_A.size() != st.kron.size()) ||
          (!inp.sub_G.empty() && inp.sub_G.size() != st.kron.size())) {
        throw std::invalid_argument("GpuKfacOptimizer::update_ema: QMC sub-block count mismatch");
      }
      for (std::size_t j = 0; j < st.kron.size(); ++j) {
        SubKroneckerGpu& sk = st.kron[j];
        const T* ptr_a = (j < inp.sub_A.size() && inp.sub_A[j] != nullptr)
                             ? inp.sub_A[j]
                             : (inp.d_A != nullptr ? inp.d_A + j * sk.d_a * sk.d_a : nullptr);
        const T* ptr_g = (j < inp.sub_G.size() && inp.sub_G[j] != nullptr)
                             ? inp.sub_G[j]
                             : (inp.d_G != nullptr ? inp.d_G + j * sk.d_g * sk.d_g : nullptr);
        add_wma(sk.weight_a, sk.d_ema_a, ptr_a, sk.d_a * sk.d_a, inp.batch_scale);
        add_wma(sk.weight_g, sk.d_ema_g, ptr_g, sk.d_g * sk.d_g, inp.batch_scale);
      }
    } else {
      const T* d_mean = cfg_.center_diag ? inp.d_diag_sum : nullptr;
      if (d_mean != nullptr && inp.d_diag != nullptr && st.meta.size > 0) {
        has_centered_diag_ = true;
      }
      add_wma(st.weight_diag, st.d_ema_diag, inp.d_diag, st.meta.size, inp.batch_scale, d_mean);
    }
  }
  if (h_items.empty()) return;

  constexpr std::size_t kWmaTile = 4096;
  std::vector<WmaTileItem> h_tiles;
  h_tiles.reserve(h_items.size() * 4);
  for (std::size_t idx = 0; idx < h_items.size(); ++idx) {
    const std::size_t sz = h_items[idx].sz;
    for (std::size_t off = 0; off < sz; off += kWmaTile) {
      const std::size_t cnt = std::min(kWmaTile, sz - off);
      h_tiles.push_back(WmaTileItem{static_cast<std::uint32_t>(idx),
                                    static_cast<std::uint32_t>(off),
                                    static_cast<std::uint32_t>(cnt)});
    }
  }

  DeviceArenaScope scope(ctx.arena());
  const std::size_t items_bytes = ((h_items.size() * sizeof(WmaUpdateItem<T>) + 15) / 16) * 16;
  const std::size_t tiles_bytes = ((h_tiles.size() * sizeof(WmaTileItem) + 15) / 16) * 16;
  const std::size_t tot_bytes = items_bytes + tiles_bytes;
  std::uint8_t* h_stg = ctx.staging_ptr<std::uint8_t>(tot_bytes);
  std::uint8_t* d_buf = ctx.arena().alloc<std::uint8_t>(tot_bytes);
  std::memcpy(h_stg, h_items.data(), h_items.size() * sizeof(WmaUpdateItem<T>));
  std::memcpy(h_stg + items_bytes, h_tiles.data(), h_tiles.size() * sizeof(WmaTileItem));
  FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_buf, h_stg, tot_bytes, cudaMemcpyHostToDevice, ctx.stream()));
  ctx.synchronize();

  auto* d_items = reinterpret_cast<const WmaUpdateItem<T>*>(d_buf);
  auto* d_tiles = reinterpret_cast<const WmaTileItem*>(d_buf + items_bytes);
  wma_update_batched_tiled_kernel<T>
      <<<static_cast<unsigned int>(h_tiles.size()), kBlockThreads, 0, ctx.stream()>>>(
          d_items, d_tiles, h_tiles.size());
      FERMINET_CUDA_LAUNCH_CHECK();
}

template <typename T>
void GpuKfacOptimizer<T>::update_inverses(CudaContext& ctx, double identity_weight) {
  if (!initialized_) {
    init(ctx, blocks_, num_params_);
  }
  const double id_safe = std::max(identity_weight, 1.0e-30);
  last_identity_weight_ = id_safe;

  // Asynchronous pipelined native-T (`SpotrfBatched`+`StrsmBatched` for `float`, `DpotrfBatched`+`DtrsmBatched`
  // for `double`) batched Cholesky inversion across all Kronecker factors, with automatic per-factor
  // FP64 `invert_psd_scaled_fp64_on_gpu` (`Dsyevd`) fallback if any factor fails Cholesky or pivot check:
  struct PendingMat {
    SubKroneckerGpu* sk = nullptr;
    bool is_a = true;
    bool chol_only = false;
    std::size_t n = 0;
    double inv_sqrt_s = 1.0;
    T* d_chol = nullptr;
    T* d_X = nullptr;
  };

  DeviceArenaScope scope(ctx.arena());
  std::vector<PendingMat> mats;
  for (auto& st : states_) {
    if (!st.kron.empty()) {
      const double inv_sqrt_s = 1.0 / std::sqrt(st.meta.fixed_scale());
      for (auto& sk : st.kron) {
        if (sk.d_a == 0 || sk.d_g == 0) continue;
        const bool g_chol_only = prefer_chol_solve_g(sk.d_a, sk.d_g);
        mats.push_back(PendingMat{&sk, true, false, sk.d_a, inv_sqrt_s, nullptr, nullptr});
        mats.push_back(PendingMat{&sk, false, g_chol_only, sk.d_g, inv_sqrt_s, nullptr, nullptr});
      }
    } else if (st.meta.size > 0) {
      const unsigned int blk =
          static_cast<unsigned int>((st.meta.size + kBlockThreads - 1) / kBlockThreads);
      compute_diag_inv_kernel<T><<<blk, kBlockThreads, 0, ctx.stream()>>>(
          st.d_ema_diag.data(), st.d_inv_diag.data(), st.meta.size, st.meta.fixed_scale(), id_safe);
      FERMINET_CUDA_LAUNCH_CHECK();
    }
  }

  if (!mats.empty()) {
    const std::size_t nm = mats.size();
    const std::size_t num_pairs = nm / 2;
    int* d_oks = ctx.arena().alloc<int>(nm);

    // 1. Launch ALL `pi_adjusted_2d_batched_kernel<T>` pairs in ONE single kernel launch.
    //    When `mg.chol_only` (`d_g >= 4 * d_a && d_g >= 1024`), factor `U` (`G_hat = U^T U`) directly
    //    into `sk.d_inv_g_scaled` (tagged via `size() == d_g * d_g + 1`), skipping dense `[d_g, d_g]`
    //    `d_chol` + `d_X` arena allocations and skipping `2x trsm(d_g, d_g)`!
    std::vector<PiPairDesc<T>> h_pairs(num_pairs);
    for (std::size_t p = 0; p < num_pairs; ++p) {
      PendingMat& ma = mats[2 * p];
      PendingMat& mg = mats[2 * p + 1];
      SubKroneckerGpu& sk = *ma.sk;
      const double s = 1.0 / (ma.inv_sqrt_s * ma.inv_sqrt_s);
      ma.d_chol = ctx.arena().alloc<T>(ma.n * ma.n);
      if (mg.chol_only) {
        sk.d_inv_g_scaled.resize(mg.n * mg.n + 1, false, ctx.stream());
        mg.d_chol = sk.d_inv_g_scaled.data();
      } else {
        mg.d_chol = ctx.arena().alloc<T>(mg.n * mg.n);
      }
      h_pairs[p] = PiPairDesc<T>{sk.d_ema_a.data(), sk.d_ema_g.data(), ma.n, mg.n,
                                 id_safe / s, ma.d_chol, mg.d_chol};
    }

    // Group factors by `(n, chol_only)` on CPU first so we upload ALL metadata in ONE pinned H2D copy:
    struct DimGroup {
      std::size_t n = 0;
      bool chol_only = false;
      std::vector<std::size_t> indices;
    };
    std::vector<DimGroup> groups;
    std::vector<std::size_t> ones_indices;
    std::vector<bool> handled(nm, false);
    std::size_t total_grp_elems = 0;
    for (std::size_t idx = 0; idx < nm; ++idx) {
      if (handled[idx]) continue;
      const std::size_t n = mats[idx].n;
      const bool chol_only = mats[idx].chol_only;
      if (n == 1) {
        handled[idx] = true;
        ones_indices.push_back(idx);
        continue;
      }
      DimGroup dg;
      dg.n = n;
      dg.chol_only = chol_only;
      for (std::size_t k = idx; k < nm; ++k) {
        if (!handled[k] && mats[k].n == n && mats[k].chol_only == chol_only) {
          handled[k] = true;
          dg.indices.push_back(k);
        }
      }
      total_grp_elems += dg.indices.size();
      groups.push_back(std::move(dg));
    }

    // Pack `h_pairs` + all group arrays (`chol_ptrs`, `x_ptrs`, `out_ptrs`, `diags`, `orig_idx`)
    // into pinned staging for a SINGLE asynchronous H2D transfer!
    const std::size_t pairs_bytes = ((num_pairs * sizeof(PiPairDesc<T>) + 15) / 16) * 16;
    const std::size_t ptrs_bytes = ((total_grp_elems * sizeof(T*) + 15) / 16) * 16;
    const std::size_t diags_bytes = ((total_grp_elems * sizeof(T) + 15) / 16) * 16;
    const std::size_t idx_bytes = ((total_grp_elems * sizeof(std::size_t) + 15) / 16) * 16;
    const std::size_t total_meta_bytes =
        pairs_bytes + 3 * ptrs_bytes + diags_bytes + idx_bytes;

    std::uint8_t* h_meta = ctx.staging_ptr<std::uint8_t>(std::max<std::size_t>(total_meta_bytes, 16));
    std::uint8_t* d_meta = ctx.arena().alloc<std::uint8_t>(std::max<std::size_t>(total_meta_bytes, 16));

    std::memcpy(h_meta, h_pairs.data(), num_pairs * sizeof(PiPairDesc<T>));
    auto* h_chol_all = reinterpret_cast<T**>(h_meta + pairs_bytes);
    auto* h_x_all = reinterpret_cast<T**>(h_meta + pairs_bytes + ptrs_bytes);
    auto* h_out_all = reinterpret_cast<T**>(h_meta + pairs_bytes + 2 * ptrs_bytes);
    auto* h_diag_all = reinterpret_cast<T*>(h_meta + pairs_bytes + 3 * ptrs_bytes);
    auto* h_orig_all = reinterpret_cast<std::size_t*>(h_meta + pairs_bytes + 3 * ptrs_bytes + diags_bytes);

    auto* d_pairs = reinterpret_cast<PiPairDesc<T>*>(d_meta);
    auto* d_chol_all = reinterpret_cast<T**>(d_meta + pairs_bytes);
    auto* d_x_all = reinterpret_cast<T**>(d_meta + pairs_bytes + ptrs_bytes);
    auto* d_out_all = reinterpret_cast<T**>(d_meta + pairs_bytes + 2 * ptrs_bytes);
    auto* d_diag_all = reinterpret_cast<T*>(d_meta + pairs_bytes + 3 * ptrs_bytes);
    auto* d_orig_all = reinterpret_cast<std::size_t*>(d_meta + pairs_bytes + 3 * ptrs_bytes + diags_bytes);

    std::size_t cursor = 0;
    for (const auto& dg : groups) {
      const std::size_t nn = dg.n * dg.n;
      for (std::size_t g = 0; g < dg.indices.size(); ++g) {
        PendingMat& pm = mats[dg.indices[g]];
        DeviceBuffer<T>& out_buf = pm.is_a ? pm.sk->d_inv_a_scaled : pm.sk->d_inv_g_scaled;
        if (dg.chol_only) {
          pm.d_X = nullptr;
        } else {
          out_buf.resize(nn, false, ctx.stream());
          pm.d_X = ctx.arena().alloc<T>(nn);
        }
        h_chol_all[cursor + g] = pm.d_chol;
        h_x_all[cursor + g] = pm.d_X;
        h_out_all[cursor + g] = out_buf.data();
        h_diag_all[cursor + g] = static_cast<T>(pm.inv_sqrt_s);
        h_orig_all[cursor + g] = dg.indices[g];
      }
      cursor += dg.indices.size();
    }

    FERMINET_CUDA_CHECK(
        cudaMemcpyAsync(d_meta, h_meta, total_meta_bytes, cudaMemcpyHostToDevice, ctx.stream()));
    ctx.synchronize();

    double* d_pair_scales = ctx.arena().alloc<double>(4 * num_pairs);
    pi_adjusted_2d_batched_kernel<T>
        <<<static_cast<unsigned int>(num_pairs), kBlockThreads, 0, ctx.stream()>>>(
            d_pairs, num_pairs, d_pair_scales);
        FERMINET_CUDA_LAUNCH_CHECK();
    for (std::size_t idx = 0; idx < nm; ++idx) {
      const PendingMat& pm = mats[idx];
      if (pm.n > kSmallBatchCholMaxN) {
        const std::size_t p = idx / 2;
        const double* src_f64 = pm.is_a ? pm.sk->d_ema_a.data() : pm.sk->d_ema_g.data();
        const unsigned int ntiles = static_cast<unsigned int>((pm.n + 31) / 32);
        pi_symmetrize_scale_large_tiled_kernel<T>
            <<<dim3(ntiles, ntiles), dim3(32, 8), 0, ctx.stream()>>>(
                src_f64, pm.n, d_pair_scales + 4 * p + (pm.is_a ? 0 : 2), pm.d_chol);
            FERMINET_CUDA_LAUNCH_CHECK();
      }
    }

    fill_const_kernel<int>
        <<<static_cast<unsigned int>((nm + kBlockThreads - 1) / kBlockThreads), kBlockThreads, 0,
           ctx.stream()>>>(d_oks, nm, 1);
        FERMINET_CUDA_LAUNCH_CHECK();
    for (std::size_t idx : ones_indices) {
      PendingMat& pm = mats[idx];
      DeviceBuffer<T>& out_buf = pm.is_a ? pm.sk->d_inv_a_scaled : pm.sk->d_inv_g_scaled;
      out_buf.resize(1, false, ctx.stream());
      invert_1x1_scaled_kernel<T, T>
          <<<1, 1, 0, ctx.stream()>>>(pm.d_chol, out_buf.data(), pm.inv_sqrt_s);
          FERMINET_CUDA_LAUNCH_CHECK();
    }

    // 2. Execute grouped Cholesky + TRSM in native `T`:
    //    - Small matrices (`n <= 128`): single-launch batched `potrfBatched` + `trsmBatched`.
    //    - Large matrices (`n > 128`, e.g. `orbital_1e` `1600..4800`): full multi-SM `potrf` + `trsm`!
    int* d_all_infos = (total_grp_elems > 0) ? ctx.arena().alloc<int>(total_grp_elems) : nullptr;
    cursor = 0;
    for (const auto& dg : groups) {
      const std::size_t n = dg.n;
      const std::size_t bsz = dg.indices.size();
      const std::size_t nn = n * n;
      const int ni = static_cast<int>(n);
      const unsigned int blk = static_cast<unsigned int>((nn + kBlockThreads - 1) / kBlockThreads);

      T** d_chol_array = d_chol_all + cursor;
      T** d_x_array = d_x_all + cursor;
      T** d_out_array = d_out_all + cursor;
      T* d_diags = d_diag_all + cursor;
      std::size_t* d_orig_idx = d_orig_all + cursor;
      int* d_grp_infos = d_all_infos + cursor;
      cursor += bsz;

      if (!dg.chol_only) {
        set_scaled_identity_batched_kernel<T>
            <<<dim3(blk, static_cast<unsigned int>(bsz)), kBlockThreads, 0, ctx.stream()>>>(
                d_x_array, d_diags, n, bsz);
            FERMINET_CUDA_LAUNCH_CHECK();
      }

      if (n <= kSmallBatchCholMaxN) {
        if constexpr (std::is_same_v<T, float>) {
          FERMINET_CUSOLVER_CHECK(cusolverDnSpotrfBatched(
              ctx.cusolver(), CUBLAS_FILL_MODE_UPPER, ni, d_chol_array, ni, d_grp_infos,
              static_cast<int>(bsz)));
          check_chol_lower_batched_kernel<float>
              <<<static_cast<unsigned int>(bsz), kBlockThreads, 0, ctx.stream()>>>(
                  d_chol_array, n, 1.0e-5f, d_grp_infos, d_orig_idx, d_oks, bsz);
              FERMINET_CUDA_LAUNCH_CHECK();
          const float one = 1.0f;
          FERMINET_CUBLAS_CHECK(cublasStrsmBatched(
              ctx.cublas(), CUBLAS_SIDE_RIGHT, CUBLAS_FILL_MODE_UPPER, CUBLAS_OP_N,
              CUBLAS_DIAG_NON_UNIT, ni, ni, &one, const_cast<const float* const*>(d_chol_array), ni,
              d_x_array, ni, static_cast<int>(bsz)));
          FERMINET_CUBLAS_CHECK(cublasStrsmBatched(
              ctx.cublas(), CUBLAS_SIDE_RIGHT, CUBLAS_FILL_MODE_UPPER, CUBLAS_OP_T,
              CUBLAS_DIAG_NON_UNIT, ni, ni, &one, const_cast<const float* const*>(d_chol_array), ni,
              d_x_array, ni, static_cast<int>(bsz)));
        } else {
          FERMINET_CUSOLVER_CHECK(cusolverDnDpotrfBatched(
              ctx.cusolver(), CUBLAS_FILL_MODE_UPPER, ni, d_chol_array, ni, d_grp_infos,
              static_cast<int>(bsz)));
          check_chol_lower_batched_kernel<double>
              <<<static_cast<unsigned int>(bsz), kBlockThreads, 0, ctx.stream()>>>(
                  d_chol_array, n, 1.0e-30, d_grp_infos, d_orig_idx, d_oks, bsz);
              FERMINET_CUDA_LAUNCH_CHECK();
          const double one = 1.0;
          FERMINET_CUBLAS_CHECK(cublasDtrsmBatched(
              ctx.cublas(), CUBLAS_SIDE_RIGHT, CUBLAS_FILL_MODE_UPPER, CUBLAS_OP_N,
              CUBLAS_DIAG_NON_UNIT, ni, ni, &one, const_cast<const double* const*>(d_chol_array),
              ni, d_x_array, ni, static_cast<int>(bsz)));
          FERMINET_CUBLAS_CHECK(cublasDtrsmBatched(
              ctx.cublas(), CUBLAS_SIDE_RIGHT, CUBLAS_FILL_MODE_UPPER, CUBLAS_OP_T,
              CUBLAS_DIAG_NON_UNIT, ni, ni, &one, const_cast<const double* const*>(d_chol_array),
              ni, d_x_array, ni, static_cast<int>(bsz)));
        }

        symmetrize_cast_batched_kernel<T, T>
            <<<dim3(blk, static_cast<unsigned int>(bsz)), kBlockThreads, 0, ctx.stream()>>>(
                const_cast<const T* const*>(d_x_array), d_out_array, n, bsz);
            FERMINET_CUDA_LAUNCH_CHECK();
      } else {
        DeviceArenaScope work_scope(ctx.arena());
        int lwork = 0;
        const T* const* x_check_ptrs =
            dg.chol_only ? nullptr : const_cast<const T* const*>(d_x_array);
        if constexpr (std::is_same_v<T, float>) {
          FERMINET_CUSOLVER_CHECK(cusolverDnSpotrf_bufferSize(
              ctx.cusolver(), CUBLAS_FILL_MODE_UPPER, ni, mats[dg.indices[0]].d_chol, ni, &lwork));
          float* d_work = ctx.arena().alloc<float>(static_cast<std::size_t>(std::max(lwork, 1)));
          const float one = 1.0f;
          for (std::size_t g = 0; g < bsz; ++g) {
            PendingMat& pm = mats[dg.indices[g]];
            FERMINET_CUSOLVER_CHECK(cusolverDnSpotrf(ctx.cusolver(), CUBLAS_FILL_MODE_UPPER, ni,
                                                     pm.d_chol, ni, d_work, lwork,
                                                     d_grp_infos + g));
            if (!dg.chol_only) {
              FERMINET_CUBLAS_CHECK(cublasStrsm(ctx.cublas(), CUBLAS_SIDE_RIGHT,
                                                CUBLAS_FILL_MODE_UPPER, CUBLAS_OP_N,
                                                CUBLAS_DIAG_NON_UNIT, ni, ni, &one, pm.d_chol, ni,
                                                pm.d_X, ni));
              FERMINET_CUBLAS_CHECK(cublasStrsm(ctx.cublas(), CUBLAS_SIDE_RIGHT,
                                                CUBLAS_FILL_MODE_UPPER, CUBLAS_OP_T,
                                                CUBLAS_DIAG_NON_UNIT, ni, ni, &one, pm.d_chol, ni,
                                                pm.d_X, ni));
            }
          }
          const unsigned int chk_blks = std::min<unsigned int>(blk, 512u);
          check_chol_lower_large_batched_kernel<float>
              <<<dim3(chk_blks, static_cast<unsigned int>(bsz)), kBlockThreads, 0, ctx.stream()>>>(
                  d_chol_array, x_check_ptrs, n, 1.0e-12f,
                  d_grp_infos, d_orig_idx, d_oks, bsz);
              FERMINET_CUDA_LAUNCH_CHECK();
        } else {
          FERMINET_CUSOLVER_CHECK(cusolverDnDpotrf_bufferSize(
              ctx.cusolver(), CUBLAS_FILL_MODE_UPPER, ni, mats[dg.indices[0]].d_chol, ni, &lwork));
          double* d_work = ctx.arena().alloc<double>(static_cast<std::size_t>(std::max(lwork, 1)));
          const double one = 1.0;
          for (std::size_t g = 0; g < bsz; ++g) {
            PendingMat& pm = mats[dg.indices[g]];
            FERMINET_CUSOLVER_CHECK(cusolverDnDpotrf(ctx.cusolver(), CUBLAS_FILL_MODE_UPPER, ni,
                                                     pm.d_chol, ni, d_work, lwork,
                                                     d_grp_infos + g));
            if (!dg.chol_only) {
              FERMINET_CUBLAS_CHECK(cublasDtrsm(ctx.cublas(), CUBLAS_SIDE_RIGHT,
                                                CUBLAS_FILL_MODE_UPPER, CUBLAS_OP_N,
                                                CUBLAS_DIAG_NON_UNIT, ni, ni, &one, pm.d_chol, ni,
                                                pm.d_X, ni));
              FERMINET_CUBLAS_CHECK(cublasDtrsm(ctx.cublas(), CUBLAS_SIDE_RIGHT,
                                                CUBLAS_FILL_MODE_UPPER, CUBLAS_OP_T,
                                                CUBLAS_DIAG_NON_UNIT, ni, ni, &one, pm.d_chol, ni,
                                                pm.d_X, ni));
            }
          }
          const unsigned int chk_blks = std::min<unsigned int>(blk, 512u);
          check_chol_lower_large_batched_kernel<double>
              <<<dim3(chk_blks, static_cast<unsigned int>(bsz)), kBlockThreads, 0, ctx.stream()>>>(
                  d_chol_array, x_check_ptrs, n, 1.0e-30,
                  d_grp_infos, d_orig_idx, d_oks, bsz);
              FERMINET_CUDA_LAUNCH_CHECK();
        }

        if (!dg.chol_only) {
          const unsigned int ntiles = static_cast<unsigned int>((n + 31) / 32);
          symmetrize_cast_large_tiled_kernel<T, T>
              <<<dim3(ntiles, ntiles, static_cast<unsigned int>(bsz)), dim3(32, 8), 0,
                 ctx.stream()>>>(const_cast<const T* const*>(d_x_array), d_out_array, n, bsz);
              FERMINET_CUDA_LAUNCH_CHECK();
        }
      }
    }

    // 3. Single batch check of `d_oks[0..nm-1]`:
    //    - For large FP32 Kronecker factors (`n > 128`, e.g. `orbital_1e` `3200x3200` / `4800x4800`),
    //      if FP32 Gram accumulation introduced tiny negative rounding eigenvalues (`Spotrf` `info > 0`),
    //      rescue via adaptive geometric diagonal-jitter multi-SM `Spotrf` + `Strsm` (~20-100 ms instead
    //      of multi-second FP64 `Dsyevd`!).
    //    - Otherwise fall back to exact FP64 `invert_psd_scaled_fp64_on_gpu`.
    std::vector<int> h_oks_vec(nm, 1);
    {
      int* h_oks_stg = ctx.staging_ptr<int>(nm);
      FERMINET_CUDA_CHECK(
          cudaMemcpyAsync(h_oks_stg, d_oks, nm * sizeof(int), cudaMemcpyDeviceToHost, ctx.stream()));
      ctx.synchronize();
      std::memcpy(h_oks_vec.data(), h_oks_stg, nm * sizeof(int));
    }
    for (std::size_t idx = 0; idx < nm; ++idx) {
      if (h_oks_vec[idx] != 1) {
        const std::size_t p = idx / 2;
        PendingMat& ma = mats[2 * p];
        PendingMat& mg = mats[2 * p + 1];
        PendingMat& pm = mats[idx];
        SubKroneckerGpu& sk = *ma.sk;
        DeviceBuffer<T>& out_buf = pm.is_a ? pm.sk->d_inv_a_scaled : pm.sk->d_inv_g_scaled;

        if constexpr (std::is_same_v<T, float>) {
          if (pm.n > kSmallBatchCholMaxN) {
            DeviceArenaScope rescue_scope(ctx.arena());
            const double* src_f64 = pm.is_a ? sk.d_ema_a.data() : sk.d_ema_g.data();
            double* d_sc_tmp = ctx.arena().alloc<double>(3);
            FERMINET_CUDA_CHECK(cudaMemcpyAsync(
                d_sc_tmp, d_pair_scales + 4 * p + (pm.is_a ? 0 : 2), 2 * sizeof(double),
                cudaMemcpyDeviceToDevice, ctx.stream()));
            diag_mean_f64_kernel<<<1, kBlockThreads, 0, ctx.stream()>>>(src_f64, pm.n, d_sc_tmp + 2);
            FERMINET_CUDA_LAUNCH_CHECK();
            double h_sc[3] = {0.0, 0.0, 0.0};
            FERMINET_CUDA_CHECK(cudaMemcpyAsync(h_sc, d_sc_tmp, 3 * sizeof(double),
                                                cudaMemcpyDeviceToHost, ctx.stream()));
            ctx.synchronize();

            const double scale_m = h_sc[0];
            const double diag_m = h_sc[1];
            const double mean_eig = std::max({scale_m * std::max(h_sc[2], 0.0) + diag_m, diag_m, 1.0e-12});
            const int ni = static_cast<int>(pm.n);
            const std::size_t nn = pm.n * pm.n;
            const unsigned int blk_nn = static_cast<unsigned int>((nn + kBlockThreads - 1) / kBlockThreads);
            const unsigned int ntiles = static_cast<unsigned int>((pm.n + 31) / 32);
            if (d_info_.size() < 2) d_info_.resize(2, false, ctx.stream());

            int lwork = 0;
            FERMINET_CUSOLVER_CHECK(cusolverDnSpotrf_bufferSize(
                ctx.cusolver(), CUBLAS_FILL_MODE_UPPER, ni, pm.d_chol, ni, &lwork));
            float* d_work = ctx.arena().alloc<float>(static_cast<std::size_t>(std::max(lwork, 1)));

            // Jump first rescue jitter above FP32 `syrk` nullspace rounding noise
            // (`~ eps_fp32 * tr(G_hat) = 1.2e-7 * n * mean_eig`, up to `~2e-6 * n * mean_eig`
            // when a single determinant dominates) so rank-deficient `3200^2`/`4800^2` factors
            // succeed on the first rescue `Spotrf` instead of 4 failed geometric steps:
            const double rel_j0 = std::max(1.0e-3, 2.5e-6 * static_cast<double>(pm.n));
            const double rel_jitters[4] = {
                rel_j0,
                std::min(10.0 * rel_j0, 1.0),
                std::min(100.0 * rel_j0, 1.0),
                1.0,
            };
            bool rescued = false;
            double prev_j = 0.0;
            for (double rel_j : rel_jitters) {
              if (rel_j <= prev_j) continue;
              prev_j = rel_j;
              const double h_try[2] = {scale_m, diag_m + rel_j * mean_eig};
              FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_sc_tmp, h_try, 2 * sizeof(double),
                                                  cudaMemcpyHostToDevice, ctx.stream()));
              pi_symmetrize_scale_large_tiled_kernel<float>
                  <<<dim3(ntiles, ntiles), dim3(32, 8), 0, ctx.stream()>>>(
                      src_f64, pm.n, d_sc_tmp, pm.d_chol);
                  FERMINET_CUDA_LAUNCH_CHECK();
              FERMINET_CUSOLVER_CHECK(cusolverDnSpotrf(ctx.cusolver(), CUBLAS_FILL_MODE_UPPER, ni,
                                                       pm.d_chol, ni, d_work, lwork,
                                                       d_info_.data()));
              if (pm.chol_only) {
                fill_const_kernel<int><<<1, 1, 0, ctx.stream()>>>(d_info_.data() + 1, 1, 1);
                FERMINET_CUDA_LAUNCH_CHECK();
                check_chol_lower_single_large_kernel<float>
                    <<<std::min<unsigned int>(blk_nn, 512u), kBlockThreads, 0, ctx.stream()>>>(
                        pm.d_chol, pm.n, 1.0e-12f, d_info_.data(), d_info_.data() + 1);
                    FERMINET_CUDA_LAUNCH_CHECK();
                int h_res[2] = {-1, 0};
                FERMINET_CUDA_CHECK(cudaMemcpyAsync(h_res, d_info_.data(), 2 * sizeof(int),
                                                    cudaMemcpyDeviceToHost, ctx.stream()));
                ctx.synchronize();
                if (h_res[0] == 0 && h_res[1] == 1) {
                  rescued = true;
                  break;
                }
                continue;
              }

              int h_info = -1;
              FERMINET_CUDA_CHECK(cudaMemcpyAsync(&h_info, d_info_.data(), sizeof(int),
                                                  cudaMemcpyDeviceToHost, ctx.stream()));
              ctx.synchronize();
              if (h_info != 0) continue;

              set_scaled_identity_single_kernel<float>
                  <<<blk_nn, kBlockThreads, 0, ctx.stream()>>>(
                      pm.d_X, pm.n, static_cast<float>(pm.inv_sqrt_s));
                  FERMINET_CUDA_LAUNCH_CHECK();
              const float one = 1.0f;
              FERMINET_CUBLAS_CHECK(cublasStrsm(ctx.cublas(), CUBLAS_SIDE_RIGHT,
                                                CUBLAS_FILL_MODE_UPPER, CUBLAS_OP_N,
                                                CUBLAS_DIAG_NON_UNIT, ni, ni, &one, pm.d_chol, ni,
                                                pm.d_X, ni));
              FERMINET_CUBLAS_CHECK(cublasStrsm(ctx.cublas(), CUBLAS_SIDE_RIGHT,
                                                CUBLAS_FILL_MODE_UPPER, CUBLAS_OP_T,
                                                CUBLAS_DIAG_NON_UNIT, ni, ni, &one, pm.d_chol, ni,
                                                pm.d_X, ni));
              fill_const_kernel<int><<<1, 1, 0, ctx.stream()>>>(d_info_.data() + 1, 1, 1);
              FERMINET_CUDA_LAUNCH_CHECK();
              check_array_finite_multi_cta_kernel<float>
                  <<<std::min<unsigned int>(blk_nn, 512u), kBlockThreads, 0, ctx.stream()>>>(
                      pm.d_X, nn, d_info_.data() + 1);
                  FERMINET_CUDA_LAUNCH_CHECK();
              int h_fin = 0;
              FERMINET_CUDA_CHECK(cudaMemcpyAsync(&h_fin, d_info_.data() + 1, sizeof(int),
                                                  cudaMemcpyDeviceToHost, ctx.stream()));
              ctx.synchronize();
              if (h_fin == 1) {
                symmetrize_cast_single_large_tiled_kernel<float, float>
                    <<<dim3(ntiles, ntiles), dim3(32, 8), 0, ctx.stream()>>>(
                        pm.d_X, out_buf.data(), pm.n);
                    FERMINET_CUDA_LAUNCH_CHECK();
                rescued = true;
                break;
              }
            }
            if (rescued) continue;
          }
        }

        DeviceArenaScope fb_scope(ctx.arena());
        double* d_hat_f64 = ctx.arena().alloc<double>(pm.n * pm.n);
        if (pm.n > kSmallBatchCholMaxN) {
          const double* src_f64 = pm.is_a ? sk.d_ema_a.data() : sk.d_ema_g.data();
          const unsigned int ntiles = static_cast<unsigned int>((pm.n + 31) / 32);
          pi_symmetrize_scale_large_tiled_kernel<double>
              <<<dim3(ntiles, ntiles), dim3(32, 8), 0, ctx.stream()>>>(
                  src_f64, pm.n, d_pair_scales + 4 * p + (pm.is_a ? 0 : 2), d_hat_f64);
              FERMINET_CUDA_LAUNCH_CHECK();
        } else {
          const double s = 1.0 / (ma.inv_sqrt_s * ma.inv_sqrt_s);
          double* d_other_f64 = ctx.arena().alloc<double>((pm.is_a ? mg.n : ma.n) * (pm.is_a ? mg.n : ma.n));
          pi_adjusted_2d_f64_kernel<<<1, kBlockThreads, 0, ctx.stream()>>>(
              sk.d_ema_a.data(), ma.n, sk.d_ema_g.data(), mg.n, id_safe / s,
              pm.is_a ? d_hat_f64 : d_other_f64, pm.is_a ? d_other_f64 : d_hat_f64);
          FERMINET_CUDA_LAUNCH_CHECK();
        }
        invert_psd_scaled_fp64_on_gpu<T>(ctx, d_hat_f64, pm.n, pm.inv_sqrt_s, out_buf, d_info_);
      }
    }
  }
  inverses_ready_ = true;
}

template <typename T>
void GpuKfacOptimizer<T>::apply_inverse(CudaContext& ctx, const T* d_grad_in, T* d_precond_out) {
  assert(inverses_ready_);
  if (num_params_ == 0) return;

  const double id_safe = std::max(last_identity_weight_, 1.0e-30);
  const unsigned int full_blk =
      static_cast<unsigned int>((num_params_ + kBlockThreads - 1) / kBlockThreads);
  apply_uncovered_inv_kernel<T><<<full_blk, kBlockThreads, 0, ctx.stream()>>>(
      d_grad_in, d_precond_out, d_covered_mask_.data(), num_params_, static_cast<T>(1.0 / id_safe));
  FERMINET_CUDA_LAUNCH_CHECK();

  for (const auto& st : states_) {
    const ParamBlockMeta& m = st.meta;
    if (m.kfac_type == ParamBlockType::DenseKronecker ||
        m.kfac_type == ParamBlockType::RepeatedDenseKronecker) {
      const SubKroneckerGpu& sk = st.kron[0];
      if (sk.d_a == 0 || sk.d_g == 0) continue;
      const bool g_is_chol = (sk.d_inv_g_scaled.size() == sk.d_g * sk.d_g + 1);
      const double inv_sqrt_s = 1.0 / std::sqrt(m.fixed_scale());
      DeviceArenaScope scope(ctx.arena());
      if (!m.has_bias) {
        if (g_is_chol) {
          T* d_dst = (d_grad_in == d_precond_out) ? ctx.arena().alloc<T>(sk.d_a * sk.d_g)
                                                  : (d_precond_out + m.offset);
          blas::gemm<T>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kNoTrans, sk.d_a, sk.d_g,
                        sk.d_a, T(1), sk.d_inv_a_scaled.data(), sk.d_a, d_grad_in + m.offset,
                        sk.d_g, T(0), d_dst, sk.d_g);
          solve_chol_upper_right_inplace<T>(ctx, sk.d_inv_g_scaled.data(), sk.d_g, sk.d_a,
                                            inv_sqrt_s, d_dst);
          if (d_dst != d_precond_out + m.offset) {
            FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_precond_out + m.offset, d_dst,
                                                sk.d_a * sk.d_g * sizeof(T),
                                                cudaMemcpyDeviceToDevice, ctx.stream()));
          }
        } else {
          T* d_tmp = ctx.arena().alloc<T>(sk.d_a * sk.d_g);
          blas::gemm<T>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kNoTrans, sk.d_a, sk.d_g,
                        sk.d_a, T(1), sk.d_inv_a_scaled.data(), sk.d_a, d_grad_in + m.offset,
                        sk.d_g, T(0), d_tmp, sk.d_g);
          blas::gemm<T>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kTrans, sk.d_a, sk.d_g,
                        sk.d_g, T(1), d_tmp, sk.d_g, sk.d_inv_g_scaled.data(), sk.d_g, T(0),
                        d_precond_out + m.offset, sk.d_g);
        }
      } else {
        const std::size_t tot = sk.d_a * sk.d_g;
        const unsigned int blk = static_cast<unsigned int>((tot + kBlockThreads - 1) / kBlockThreads);
        T* d_Gtheta = ctx.arena().alloc<T>(tot);
        T* d_Ptheta = ctx.arena().alloc<T>(tot);
        pack_dense_with_bias_kernel<T><<<blk, kBlockThreads, 0, ctx.stream()>>>(
            d_grad_in, m.offset, m.bias_offset, m.in_dim, m.out_dim, d_Gtheta);
        FERMINET_CUDA_LAUNCH_CHECK();
        if (g_is_chol) {
          blas::gemm<T>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kNoTrans, sk.d_a, sk.d_g,
                        sk.d_a, T(1), sk.d_inv_a_scaled.data(), sk.d_a, d_Gtheta, sk.d_g, T(0),
                        d_Ptheta, sk.d_g);
          solve_chol_upper_right_inplace<T>(ctx, sk.d_inv_g_scaled.data(), sk.d_g, sk.d_a,
                                            inv_sqrt_s, d_Ptheta);
        } else {
          T* d_tmp = ctx.arena().alloc<T>(tot);
          blas::gemm<T>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kNoTrans, sk.d_a, sk.d_g,
                        sk.d_a, T(1), sk.d_inv_a_scaled.data(), sk.d_a, d_Gtheta, sk.d_g, T(0),
                        d_tmp, sk.d_g);
          blas::gemm<T>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kTrans, sk.d_a, sk.d_g,
                        sk.d_g, T(1), d_tmp, sk.d_g, sk.d_inv_g_scaled.data(), sk.d_g, T(0),
                        d_Ptheta, sk.d_g);
        }
        unpack_dense_with_bias_kernel<T><<<blk, kBlockThreads, 0, ctx.stream()>>>(
            d_Ptheta, m.offset, m.bias_offset, m.in_dim, m.out_dim, d_precond_out);
        FERMINET_CUDA_LAUNCH_CHECK();
      }
    } else if (m.kfac_type == ParamBlockType::QmcBlockedDense) {
      const std::size_t n_atoms = st.kron.size();
      const std::size_t n_orb = m.out_dim / 3;
      const double inv_sqrt_s = 1.0 / std::sqrt(m.fixed_scale());
      for (std::size_t j = 0; j < n_atoms; ++j) {
        const SubKroneckerGpu& sk = st.kron[j];
        const std::size_t tot = sk.d_a * sk.d_g;
        if (tot == 0) continue;
        const bool g_is_chol = (sk.d_inv_g_scaled.size() == sk.d_g * sk.d_g + 1);
        DeviceArenaScope scope(ctx.arena());
        const unsigned int blk = static_cast<unsigned int>((tot + kBlockThreads - 1) / kBlockThreads);
        T* d_Sin = ctx.arena().alloc<T>(tot);
        T* d_Sout = ctx.arena().alloc<T>(tot);
        pack_qmc_atom_kernel<T><<<blk, kBlockThreads, 0, ctx.stream()>>>(
            d_grad_in, m.offset, n_atoms, j, n_orb, d_Sin);
        FERMINET_CUDA_LAUNCH_CHECK();
        if (g_is_chol) {
          blas::gemm<T>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kNoTrans, sk.d_a, sk.d_g,
                        sk.d_a, T(1), sk.d_inv_a_scaled.data(), sk.d_a, d_Sin, sk.d_g, T(0), d_Sout,
                        sk.d_g);
          solve_chol_upper_right_inplace<T>(ctx, sk.d_inv_g_scaled.data(), sk.d_g, sk.d_a,
                                            inv_sqrt_s, d_Sout);
        } else {
          T* d_tmp = ctx.arena().alloc<T>(tot);
          blas::gemm<T>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kNoTrans, sk.d_a, sk.d_g,
                        sk.d_a, T(1), sk.d_inv_a_scaled.data(), sk.d_a, d_Sin, sk.d_g, T(0), d_tmp,
                        sk.d_g);
          blas::gemm<T>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kTrans, sk.d_a, sk.d_g,
                        sk.d_g, T(1), d_tmp, sk.d_g, sk.d_inv_g_scaled.data(), sk.d_g, T(0), d_Sout,
                        sk.d_g);
        }
        unpack_qmc_atom_kernel<T><<<blk, kBlockThreads, 0, ctx.stream()>>>(
            d_Sout, m.offset, n_atoms, j, n_orb, d_precond_out);
        FERMINET_CUDA_LAUNCH_CHECK();
      }
    } else if (m.size > 0) {
      const std::size_t len = std::min(m.size, num_params_ > m.offset ? num_params_ - m.offset : 0);
      if (len > 0) {
        const unsigned int blk = static_cast<unsigned int>((len + kBlockThreads - 1) / kBlockThreads);
        apply_diag_block_kernel<T><<<blk, kBlockThreads, 0, ctx.stream()>>>(
            d_grad_in, st.d_inv_diag.data(), d_precond_out, m.offset, len);
        FERMINET_CUDA_LAUNCH_CHECK();
      }
    }
  }
}

template <typename T>
ferminet::opt::OptimizerStepStats GpuKfacOptimizer<T>::step(
    CudaContext& ctx,
    T* d_params_inout,
    const T* d_grad,
    const std::vector<GpuKfacBlockInput<T>>& block_inputs,
    std::size_t batch_walkers,
    double loss_re,
    double variance) {
  if (!initialized_) {
    init(ctx, blocks_, num_params_);
  } else if (d_velocities_.size() != num_params_) {
    throw std::invalid_argument("GpuKfacOptimizer::step: num_params mismatch");
  }

  const double lr_t = cfg_.lr.eval(step_);
  const double damp = cfg_.damping;
  const double id_weight = damp + cfg_.l2_reg;

  if (!block_inputs.empty() && batch_walkers > 0 &&
      (step_ % std::max(cfg_.cov_update_every, 1) == 0)) {
    update_ema(ctx, block_inputs, cfg_.cov_ema_decay);
  }

  if (!inverses_ready_ || step_ == 0 || (step_ % std::max(cfg_.invert_every, 1) == 0)) {
    update_inverses(ctx, id_weight);
  }

  apply_inverse(ctx, d_grad, d_pgrad_.data());

  double metrics[3] = {0.0, 1.0, 0.0};
  if (num_params_ > 0) {
    DeviceArenaScope scope(ctx.arena());
    const unsigned int nb = calc_reduce_blocks(num_params_);
    double* d_part = ctx.arena().alloc<double>(nb);
    compute_clip<true>(ctx, num_params_, d_pgrad_.data(), d_grad, cfg_.norm_constraint,
                       lr_t, d_scalars_.data(), d_part);
    kfac_momentum_update_partials_kernel<T><<<nb, kBlockThreads, 0, ctx.stream()>>>(
        d_params_inout, d_velocities_.data(), d_pgrad_.data(), num_params_, -lr_t,
        d_scalars_.data() + 1, cfg_.momentum, d_part);
    FERMINET_CUDA_LAUNCH_CHECK();
    launch_reduce_finalize_f64(ctx, d_part, nb, 1, d_scalars_.data());
    d_scalars_.download(metrics, 3, ctx.stream());
    ctx.synchronize();
  }

  data_seen_ += batch_walkers;

  ferminet::opt::OptimizerStepStats stats;
  stats.step = step_;
  stats.loss_re = loss_re;
  stats.variance = variance;
  stats.learning_rate = lr_t;
  stats.damping = damp;
  stats.momentum = cfg_.momentum;
  stats.trust_scale = metrics[1];
  stats.norm_constraint = cfg_.norm_constraint;
  stats.precond_norm_sq = metrics[2];
  stats.step_norm = std::sqrt(std::max(metrics[0], 0.0));

  ++step_;
  return stats;
}

template <typename T>
void GpuKfacOptimizer<T>::download_velocities(CudaContext& ctx, double* host_vel_out) const {
  if (num_params_ == 0) return;
  if constexpr (std::is_same_v<T, double>) {
    d_velocities_.download(host_vel_out, num_params_, ctx.stream());
    ctx.synchronize();
  } else {
    std::vector<float> tmp(num_params_);
    d_velocities_.download(tmp.data(), num_params_, ctx.stream());
    ctx.synchronize();
    for (std::size_t j = 0; j < num_params_; ++j) host_vel_out[j] = static_cast<double>(tmp[j]);
  }
}

template <typename T>
void GpuKfacOptimizer<T>::upload_velocities(CudaContext& ctx, const double* host_vel_in) {
  if (num_params_ == 0) return;
  if constexpr (std::is_same_v<T, double>) {
    d_velocities_.upload(host_vel_in, num_params_, ctx.stream());
  } else {
    std::vector<float> tmp(num_params_);
    for (std::size_t j = 0; j < num_params_; ++j) tmp[j] = static_cast<float>(host_vel_in[j]);
    d_velocities_.upload(tmp.data(), num_params_, ctx.stream());
  }
}

template <typename T>
void GpuKfacOptimizer<T>::reset_velocity(CudaContext& ctx) {
  if (num_params_ > 0 && d_velocities_.size() == num_params_) {
    FERMINET_CUDA_CHECK(
        cudaMemsetAsync(d_velocities_.data(), 0, num_params_ * sizeof(T), ctx.stream()));
  }
}

namespace {

// -----------------------------------------------------------------------------
// Batched Kronecker Pack/Unpack & EKFAC Eigenbasis Kernels (EK-SPRING v2 & K-SPRING)
// -----------------------------------------------------------------------------

template <typename T>
__global__ void pack_dense_batch_kernel(ConstDeviceMatrixView<T> O_m_x_p,
                                        std::size_t w_off,
                                        std::size_t b_off,
                                        bool has_bias,
                                        std::size_t d_in,
                                        std::size_t d_out,
                                        T* mat_out_m_x_da_x_dg) {
  const std::size_t m = blockIdx.y;
  const std::size_t d_a = d_in + (has_bias ? 1 : 0);
  const std::size_t tot = d_a * d_out;
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (m >= O_m_x_p.rows() || idx >= tot) return;
  const T* row = O_m_x_p.row_ptr(m);
  const std::size_t w_sz = d_in * d_out;
  T* dst = mat_out_m_x_da_x_dg + m * tot;
  if (idx < w_sz) {
    dst[idx] = row[w_off + idx];
  } else {
    dst[idx] = row[b_off + (idx - w_sz)];
  }
}

template <typename T>
__global__ void unpack_dense_batch_kernel(const T* mat_in_m_x_da_x_dg,
                                          std::size_t M,
                                          std::size_t w_off,
                                          std::size_t b_off,
                                          bool has_bias,
                                          std::size_t d_in,
                                          std::size_t d_out,
                                          DeviceMatrixView<T> Z_m_x_p) {
  const std::size_t m = blockIdx.y;
  const std::size_t d_a = d_in + (has_bias ? 1 : 0);
  const std::size_t tot = d_a * d_out;
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (m >= M || idx >= tot) return;
  const T* src = mat_in_m_x_da_x_dg + m * tot;
  T* row = Z_m_x_p.row_ptr(m);
  const std::size_t w_sz = d_in * d_out;
  if (idx < w_sz) {
    row[w_off + idx] = src[idx];
  } else {
    row[b_off + (idx - w_sz)] = src[idx];
  }
}

template <typename T>
__global__ void pack_qmc_atom_batch_kernel(ConstDeviceMatrixView<T> O_m_x_p,
                                           std::size_t offset,
                                           std::size_t n_atoms,
                                           std::size_t atom_j,
                                           std::size_t n_orb,
                                           T* s_out_m_x_3_x_3norb) {
  const std::size_t m_row = blockIdx.y;
  const std::size_t d_g = 3 * n_orb;
  const std::size_t tot = 3 * d_g;
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (m_row >= O_m_x_p.rows() || idx >= tot) return;
  const std::size_t k = idx / d_g;
  const std::size_t col = idx % d_g;
  const std::size_t m = col / n_orb;
  const std::size_t orb = col % n_orb;
  const T* row = O_m_x_p.row_ptr(m_row);
  s_out_m_x_3_x_3norb[m_row * tot + idx] =
      row[offset + ((k * 3 + m) * n_atoms + atom_j) * n_orb + orb];
}

template <typename T>
__global__ void unpack_qmc_atom_batch_kernel(const T* s_in_m_x_3_x_3norb,
                                             std::size_t M,
                                             std::size_t offset,
                                             std::size_t n_atoms,
                                             std::size_t atom_j,
                                             std::size_t n_orb,
                                             DeviceMatrixView<T> Z_m_x_p) {
  const std::size_t m_row = blockIdx.y;
  const std::size_t d_g = 3 * n_orb;
  const std::size_t tot = 3 * d_g;
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (m_row >= M || idx >= tot) return;
  const std::size_t k = idx / d_g;
  const std::size_t col = idx % d_g;
  const std::size_t m = col / n_orb;
  const std::size_t orb = col % n_orb;
  T* row = Z_m_x_p.row_ptr(m_row);
  row[offset + ((k * 3 + m) * n_atoms + atom_j) * n_orb + orb] =
      s_in_m_x_3_x_3norb[m_row * tot + idx];
}

template <typename T>
__global__ void apply_uncovered_batch_kernel(ConstDeviceMatrixView<T> O_in,
                                             DeviceMatrixView<T> Z_out,
                                             const std::uint8_t* covered_mask,
                                             T inv_uncov) {
  const std::size_t m = blockIdx.y;
  const std::size_t j = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (m >= O_in.rows() || j >= O_in.cols()) return;
  if (covered_mask[j] == 0) {
    Z_out(m, j) = inv_uncov * O_in(m, j);
  }
}

template <typename T>
__global__ void apply_diag_batch_kernel(ConstDeviceMatrixView<T> O_in,
                                        const T* inv_diag,
                                        DeviceMatrixView<T> Z_out,
                                        std::size_t offset,
                                        std::size_t len) {
  const std::size_t m = blockIdx.y;
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (m >= O_in.rows() || idx >= len) return;
  Z_out(m, offset + idx) = inv_diag[idx] * O_in(m, offset + idx);
}

template <typename T>
__global__ void copy_matrix_kernel(ConstDeviceMatrixView<T> src, DeviceMatrixView<T> dst) {
  const std::size_t m = blockIdx.y;
  const std::size_t j = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (m < src.rows() && j < src.cols()) {
    dst(m, j) = src(m, j);
  }
}

template <typename T>
__global__ void apply_damped_diag_fwd_kernel(const T* vec_in,
                                             const double* ema_diag,
                                             T* fv_out,
                                             std::size_t offset,
                                             std::size_t len,
                                             double s_scale,
                                             double id_w) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < len) {
    const double d = s_scale * ema_diag[idx] + id_w;
    fv_out[offset + idx] = static_cast<T>(d * static_cast<double>(vec_in[offset + idx]));
  }
}

__global__ void symmetrize_f64_inplace_kernel(const double* src, double* dst, std::size_t n) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= n * n) return;
  const std::size_t r = idx / n;
  const std::size_t c = idx % n;
  dst[idx] = 0.5 * (src[r * n + c] + src[c * n + r]);
}

__global__ void clamp_nonneg_f64_kernel(double* x, std::size_t n) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < n) {
    x[idx] = (isfinite(x[idx]) && x[idx] > 0.0) ? x[idx] : 0.0;
  }
}

__global__ void vec_mean_nonneg_f64_kernel(const double* s, std::size_t n, double* mean_out) {
  __shared__ double smem[8];
  double loc = 0.0;
  for (std::size_t i = threadIdx.x; i < n; i += blockDim.x) {
    loc += fmax(s[i], 0.0);
  }
  const double sum = block_sum_f64(loc, smem);
  if (threadIdx.x == 0) {
    mean_out[0] = (n > 0) ? (sum / static_cast<double>(n)) : 0.0;
  }
}

__global__ void calibrate_ekfac_floor_f64_kernel(const double* ekfac_hat,
                                                 const double* kfac_diag,
                                                 double* out,
                                                 std::size_t n) {
  const std::size_t j = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (j < n) {
    out[j] = fmax(ekfac_hat[j], kfac_diag[j]);
  }
}

template <typename T>
__global__ void flip_matrix_col_signs_kernel(T* mat, std::size_t n, const T* col_signs) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= n * n) return;
  const std::size_t c = idx % n;
  mat[idx] *= col_signs[c];
}

}  // namespace

template <typename T>
void GpuKfacOptimizer<T>::apply_inverse_batch(CudaContext& ctx,
                                              ConstDeviceMatrixView<T> d_O_in,
                                              DeviceMatrixView<T> d_Z_out) {
  assert(inverses_ready_);
  const std::size_t M = d_O_in.rows();
  if (M == 0 || num_params_ == 0) return;

  const double id_safe = std::max(last_identity_weight_, 1.0e-30);
  {
    const unsigned int x_blk =
        static_cast<unsigned int>((num_params_ + kBlockThreads - 1) / kBlockThreads);
    const dim3 grid(x_blk, static_cast<unsigned int>(M));
    apply_uncovered_batch_kernel<T><<<grid, kBlockThreads, 0, ctx.stream()>>>(
        d_O_in, d_Z_out, d_covered_mask_.data(), static_cast<T>(1.0 / id_safe));
    FERMINET_CUDA_LAUNCH_CHECK();
  }

  for (const auto& st : states_) {
    const ParamBlockMeta& m = st.meta;
    if (m.kfac_type == ParamBlockType::DenseKronecker ||
        m.kfac_type == ParamBlockType::RepeatedDenseKronecker) {
      const SubKroneckerGpu& sk = st.kron[0];
      if (sk.d_a == 0 || sk.d_g == 0) continue;
      const bool g_is_chol = (sk.d_inv_g_scaled.size() == sk.d_g * sk.d_g + 1);
      const double inv_sqrt_s = 1.0 / std::sqrt(m.fixed_scale());
      DeviceArenaScope scope(ctx.arena());
      const std::size_t tot = sk.d_a * sk.d_g;
      T* d_Gtheta = ctx.arena().alloc<T>(M * tot);
      T* d_Ptheta = ctx.arena().alloc<T>(M * tot);
      const unsigned int x_blk = static_cast<unsigned int>((tot + kBlockThreads - 1) / kBlockThreads);
      const dim3 grid(x_blk, static_cast<unsigned int>(M));
      pack_dense_batch_kernel<T><<<grid, kBlockThreads, 0, ctx.stream()>>>(
          d_O_in, m.offset, m.bias_offset, m.has_bias, m.in_dim, m.out_dim, d_Gtheta);
      FERMINET_CUDA_LAUNCH_CHECK();
      // 1. Right-apply `s^{-1/2} * G_hat^{-1}` across all `M * d_a` rows:
      T* d_mid = nullptr;
      if (g_is_chol) {
        solve_chol_upper_right_inplace<T>(ctx, sk.d_inv_g_scaled.data(), sk.d_g, M * sk.d_a,
                                          inv_sqrt_s, d_Gtheta);
        d_mid = d_Gtheta;
      } else {
        T* d_tmp = ctx.arena().alloc<T>(M * tot);
        blas::gemm<T>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kTrans, M * sk.d_a, sk.d_g,
                      sk.d_g, T(1), d_Gtheta, sk.d_g, sk.d_inv_g_scaled.data(), sk.d_g, T(0), d_tmp,
                      sk.d_g);
        d_mid = d_tmp;
      }
      // 2. Left-multiply each `[d_a, d_g]` by `inv_a` in ONE strided-batched GEMM:
      blas::gemm_strided_batched<T>(
          ctx, blas::Transpose::kNoTrans, blas::Transpose::kNoTrans, sk.d_a, sk.d_g, sk.d_a, T(1),
          sk.d_inv_a_scaled.data(), sk.d_a, 0LL, d_mid, sk.d_g, static_cast<long long>(tot), T(0),
          d_Ptheta, sk.d_g, static_cast<long long>(tot), M);
      unpack_dense_batch_kernel<T><<<grid, kBlockThreads, 0, ctx.stream()>>>(
          d_Ptheta, M, m.offset, m.bias_offset, m.has_bias, m.in_dim, m.out_dim, d_Z_out);
      FERMINET_CUDA_LAUNCH_CHECK();
    } else if (m.kfac_type == ParamBlockType::QmcBlockedDense) {
      const std::size_t n_atoms = st.kron.size();
      const std::size_t n_orb = m.out_dim / 3;
      const double inv_sqrt_s = 1.0 / std::sqrt(m.fixed_scale());
      for (std::size_t j = 0; j < n_atoms; ++j) {
        const SubKroneckerGpu& sk = st.kron[j];
        const std::size_t tot = sk.d_a * sk.d_g;
        if (tot == 0) continue;
        const bool g_is_chol = (sk.d_inv_g_scaled.size() == sk.d_g * sk.d_g + 1);
        DeviceArenaScope scope(ctx.arena());
        T* d_Sin = ctx.arena().alloc<T>(M * tot);
        T* d_Sout = ctx.arena().alloc<T>(M * tot);
        const unsigned int x_blk = static_cast<unsigned int>((tot + kBlockThreads - 1) / kBlockThreads);
        const dim3 grid(x_blk, static_cast<unsigned int>(M));
        pack_qmc_atom_batch_kernel<T><<<grid, kBlockThreads, 0, ctx.stream()>>>(
            d_O_in, m.offset, n_atoms, j, n_orb, d_Sin);
        FERMINET_CUDA_LAUNCH_CHECK();
        T* d_mid = nullptr;
        if (g_is_chol) {
          solve_chol_upper_right_inplace<T>(ctx, sk.d_inv_g_scaled.data(), sk.d_g, M * sk.d_a,
                                            inv_sqrt_s, d_Sin);
          d_mid = d_Sin;
        } else {
          T* d_tmp = ctx.arena().alloc<T>(M * tot);
          blas::gemm<T>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kTrans, M * sk.d_a, sk.d_g,
                        sk.d_g, T(1), d_Sin, sk.d_g, sk.d_inv_g_scaled.data(), sk.d_g, T(0), d_tmp,
                        sk.d_g);
          d_mid = d_tmp;
        }
        blas::gemm_strided_batched<T>(
            ctx, blas::Transpose::kNoTrans, blas::Transpose::kNoTrans, sk.d_a, sk.d_g, sk.d_a, T(1),
            sk.d_inv_a_scaled.data(), sk.d_a, 0LL, d_mid, sk.d_g, static_cast<long long>(tot), T(0),
            d_Sout, sk.d_g, static_cast<long long>(tot), M);
        unpack_qmc_atom_batch_kernel<T><<<grid, kBlockThreads, 0, ctx.stream()>>>(
            d_Sout, M, m.offset, n_atoms, j, n_orb, d_Z_out);
        FERMINET_CUDA_LAUNCH_CHECK();
      }
    } else if (m.size > 0) {
      const std::size_t len = std::min(m.size, num_params_ > m.offset ? num_params_ - m.offset : 0);
      if (len > 0) {
        const unsigned int x_blk = static_cast<unsigned int>((len + kBlockThreads - 1) / kBlockThreads);
        const dim3 grid(x_blk, static_cast<unsigned int>(M));
        apply_diag_batch_kernel<T><<<grid, kBlockThreads, 0, ctx.stream()>>>(
            d_O_in, st.d_inv_diag.data(), d_Z_out, m.offset, len);
        FERMINET_CUDA_LAUNCH_CHECK();
      }
    }
  }
}

template <typename T>
void GpuKfacOptimizer<T>::apply_damped_forward(CudaContext& ctx,
                                               const T* d_vec_in,
                                               T* d_fv_out,
                                               double identity_weight) const {
  if (num_params_ == 0) return;
  const unsigned int full_blk =
      static_cast<unsigned int>((num_params_ + kBlockThreads - 1) / kBlockThreads);
  apply_uncovered_inv_kernel<T><<<full_blk, kBlockThreads, 0, ctx.stream()>>>(
      d_vec_in, d_fv_out, d_covered_mask_.data(), num_params_, static_cast<T>(identity_weight));
  FERMINET_CUDA_LAUNCH_CHECK();

  for (const auto& st : states_) {
    const ParamBlockMeta& m = st.meta;
    const double s = m.fixed_scale();
    if (m.kfac_type == ParamBlockType::DenseKronecker ||
        m.kfac_type == ParamBlockType::RepeatedDenseKronecker) {
      const SubKroneckerGpu& sk = st.kron[0];
      if (sk.d_a == 0 || sk.d_g == 0) continue;
      DeviceArenaScope scope(ctx.arena());
      const std::size_t tot = sk.d_a * sk.d_g;
      const unsigned int blk_a = static_cast<unsigned int>((sk.d_a * sk.d_a + kBlockThreads - 1) / kBlockThreads);
      const unsigned int blk_g = static_cast<unsigned int>((sk.d_g * sk.d_g + kBlockThreads - 1) / kBlockThreads);
      const unsigned int blk_t = static_cast<unsigned int>((tot + kBlockThreads - 1) / kBlockThreads);
      T* d_A_t = ctx.arena().alloc<T>(sk.d_a * sk.d_a);
      T* d_G_t = ctx.arena().alloc<T>(sk.d_g * sk.d_g);
      cast_vec_kernel<double, T><<<blk_a, kBlockThreads, 0, ctx.stream()>>>(sk.d_ema_a.data(), d_A_t, sk.d_a * sk.d_a);
      FERMINET_CUDA_LAUNCH_CHECK();
      cast_vec_kernel<double, T><<<blk_g, kBlockThreads, 0, ctx.stream()>>>(sk.d_ema_g.data(), d_G_t, sk.d_g * sk.d_g);
      FERMINET_CUDA_LAUNCH_CHECK();

      T* d_V = ctx.arena().alloc<T>(tot);
      T* d_tmp = ctx.arena().alloc<T>(tot);
      T* d_Out = ctx.arena().alloc<T>(tot);
      if (!m.has_bias) {
        FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_V, d_vec_in + m.offset, tot * sizeof(T),
                                            cudaMemcpyDeviceToDevice, ctx.stream()));
      } else {
        pack_dense_with_bias_kernel<T><<<blk_t, kBlockThreads, 0, ctx.stream()>>>(
            d_vec_in, m.offset, m.bias_offset, m.in_dim, m.out_dim, d_V);
        FERMINET_CUDA_LAUNCH_CHECK();
      }
      FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_Out, d_V, tot * sizeof(T), cudaMemcpyDeviceToDevice, ctx.stream()));
      blas::gemm<T>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kNoTrans, sk.d_a, sk.d_g,
                    sk.d_a, static_cast<T>(s), d_A_t, sk.d_a, d_V, sk.d_g, T(0), d_tmp, sk.d_g);
      blas::gemm<T>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kTrans, sk.d_a, sk.d_g,
                    sk.d_g, T(1), d_tmp, sk.d_g, d_G_t, sk.d_g, static_cast<T>(identity_weight),
                    d_Out, sk.d_g);
      if (!m.has_bias) {
        FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_fv_out + m.offset, d_Out, tot * sizeof(T),
                                            cudaMemcpyDeviceToDevice, ctx.stream()));
      } else {
        unpack_dense_with_bias_kernel<T><<<blk_t, kBlockThreads, 0, ctx.stream()>>>(
            d_Out, m.offset, m.bias_offset, m.in_dim, m.out_dim, d_fv_out);
        FERMINET_CUDA_LAUNCH_CHECK();
      }
    } else if (m.kfac_type == ParamBlockType::QmcBlockedDense) {
      const std::size_t n_atoms = st.kron.size();
      const std::size_t n_orb = m.out_dim / 3;
      for (std::size_t j = 0; j < n_atoms; ++j) {
        const SubKroneckerGpu& sk = st.kron[j];
        const std::size_t tot = sk.d_a * sk.d_g;
        if (tot == 0) continue;
        DeviceArenaScope scope(ctx.arena());
        const unsigned int blk_a = static_cast<unsigned int>((sk.d_a * sk.d_a + kBlockThreads - 1) / kBlockThreads);
        const unsigned int blk_g = static_cast<unsigned int>((sk.d_g * sk.d_g + kBlockThreads - 1) / kBlockThreads);
        const unsigned int blk_t = static_cast<unsigned int>((tot + kBlockThreads - 1) / kBlockThreads);
        T* d_A_t = ctx.arena().alloc<T>(sk.d_a * sk.d_a);
        T* d_G_t = ctx.arena().alloc<T>(sk.d_g * sk.d_g);
        cast_vec_kernel<double, T><<<blk_a, kBlockThreads, 0, ctx.stream()>>>(sk.d_ema_a.data(), d_A_t, sk.d_a * sk.d_a);
        FERMINET_CUDA_LAUNCH_CHECK();
        cast_vec_kernel<double, T><<<blk_g, kBlockThreads, 0, ctx.stream()>>>(sk.d_ema_g.data(), d_G_t, sk.d_g * sk.d_g);
        FERMINET_CUDA_LAUNCH_CHECK();
        T* d_V = ctx.arena().alloc<T>(tot);
        T* d_tmp = ctx.arena().alloc<T>(tot);
        T* d_Out = ctx.arena().alloc<T>(tot);
        pack_qmc_atom_kernel<T><<<blk_t, kBlockThreads, 0, ctx.stream()>>>(
            d_vec_in, m.offset, n_atoms, j, n_orb, d_V);
        FERMINET_CUDA_LAUNCH_CHECK();
        FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_Out, d_V, tot * sizeof(T), cudaMemcpyDeviceToDevice, ctx.stream()));
        blas::gemm<T>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kNoTrans, sk.d_a, sk.d_g,
                      sk.d_a, static_cast<T>(s), d_A_t, sk.d_a, d_V, sk.d_g, T(0), d_tmp, sk.d_g);
        blas::gemm<T>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kTrans, sk.d_a, sk.d_g,
                      sk.d_g, T(1), d_tmp, sk.d_g, d_G_t, sk.d_g, static_cast<T>(identity_weight),
                      d_Out, sk.d_g);
        unpack_qmc_atom_kernel<T><<<blk_t, kBlockThreads, 0, ctx.stream()>>>(
            d_Out, m.offset, n_atoms, j, n_orb, d_fv_out);
        FERMINET_CUDA_LAUNCH_CHECK();
      }
    } else if (m.size > 0) {
      const std::size_t len = std::min(m.size, num_params_ > m.offset ? num_params_ - m.offset : 0);
      if (len > 0) {
        const unsigned int blk = static_cast<unsigned int>((len + kBlockThreads - 1) / kBlockThreads);
        apply_damped_diag_fwd_kernel<T><<<blk, kBlockThreads, 0, ctx.stream()>>>(
            d_vec_in, st.d_ema_diag.data(), d_fv_out, m.offset, len, s, identity_weight);
        FERMINET_CUDA_LAUNCH_CHECK();
      }
    }
  }
}

namespace {

// Offsets are shape-dependent; only the arena base addresses change at each projection.
template <typename T>
__global__ void projection_pointers_kernel(const std::size_t* offsets, std::size_t count,
                                            std::size_t stride, const T* in, T* tmp, T* out,
                                            T* out2, T** ptrs) {
  const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= count) return;
  const std::size_t off = offsets[i];
  ptrs[i] = const_cast<T*>(in + off);
  ptrs[count + i] = tmp + off;
  ptrs[2 * count + i] = (out2 && off >= stride) ? out2 + (off - stride) : out + off;
}

template <typename T>
T** projection_pointers(CudaContext& ctx, const DeviceBuffer<std::size_t>& offsets,
                        std::size_t stride, const T* in, T* tmp, T* out, T* out2 = nullptr) {
  const std::size_t n = offsets.size() / 3;
  const std::size_t count = out2 ? 2 * n : n;
  T** ptrs = ctx.arena().alloc<T*>(3 * count);
  projection_pointers_kernel<<<(count + 255) / 256, 256, 0, ctx.stream()>>>(
      offsets.data() + (out2 ? n : 0), count, stride, in, tmp, out, out2, ptrs);
  FERMINET_CUDA_LAUNCH_CHECK();
  return ptrs;
}

template <typename Task>
__global__ void eig_1x1_batched_kernel(const Task* items, std::size_t count) {
  const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= count) return;
  const auto it = items[i];
  const double raw = it.d_ema[0];
  const double clamped = (isfinite(raw) && raw > 0.0) ? raw : 0.0;
  it.d_q_out[0] = 1;
  it.d_s_out[0] = clamped;
  it.d_mean_out[0] = clamped;
}

#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12060)
/// Scale the negative diagonal sentinel separating padding from physical eigenvalues.
template <typename Task>
__global__ void compute_eig_scales_batched_f64_kernel(const Task* tasks,
                                                      std::size_t bsz,
                                                      double* scales_out) {
  __shared__ double smem[8];
  const std::size_t b = static_cast<std::size_t>(blockIdx.x);
  if (b >= bsz) return;
  const std::size_t n = tasks[b].n;
  const double* src = tasks[b].d_ema;
  double tr_loc = 0.0;
  double mx_loc = 0.0;
  for (std::size_t i = threadIdx.x; i < n; i += blockDim.x) {
    const double d = src[i * n + i];
    if (isfinite(d)) {
      if (d > 0.0) tr_loc += d;
      const double ad = fabs(d);
      if (ad > mx_loc) mx_loc = ad;
    }
  }
  const double tr = block_sum_f64(tr_loc, smem);
  for (int off = 16; off > 0; off >>= 1) {
    mx_loc = fmax(mx_loc, __shfl_xor_sync(kFullWarpMask, mx_loc, off));
  }
  const int lane = threadIdx.x & 31;
  const int wid = threadIdx.x >> 5;
  __syncthreads();
  if (lane == 0) smem[wid] = mx_loc;
  __syncthreads();
  if (threadIdx.x == 0) {
    double gmx = smem[0];
    const int nw = blockDim.x >> 5;
    for (int w = 1; w < nw; ++w) gmx = fmax(gmx, smem[w]);
    const double mean_d = (n > 0) ? (tr / static_cast<double>(n)) : 0.0;
    scales_out[b] = fmax(fmax(mean_d, gmx), 1.0e-30);
  }
}

/// Bucket-padded symmetric pack (`n <= n_pad`): embeds `A` (`n x n`) in top-left and `-10*scale*I`
/// on the remaining diagonal `[n..n_pad)` so ALL matrices in a size bucket run in ONE `XsyevBatched`!
template <typename Task>
__global__ void symmetrize_pack_batched_f64_kernel(const Task* tasks,
                                                   const double* scales,
                                                   double* packed_out,
                                                   std::size_t n_pad,
                                                   std::size_t bsz) {
  const std::size_t b = static_cast<std::size_t>(blockIdx.y);
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t nn = n_pad * n_pad;
  if (b >= bsz || idx >= nn) return;
  const std::size_t n = tasks[b].n;
  const std::size_t r = idx / n_pad;
  const std::size_t c = idx % n_pad;
  if (r < n && c < n) {
    const double* src = tasks[b].d_ema;
    packed_out[b * nn + idx] = 0.5 * (src[r * n + c] + src[c * n + r]);
  } else if (r == c) {
    packed_out[b * nn + idx] = -10.0 * scales[b];
  } else {
    packed_out[b * nn + idx] = 0.0;
  }
}

template <typename DstT, typename Task>
__global__ void unpack_eig_q_batched_kernel(const double* packed_cm,
                                            const Task* tasks,
                                            std::size_t n_pad,
                                            std::size_t bsz) {
  const std::size_t b = static_cast<std::size_t>(blockIdx.y);
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (b >= bsz) return;
  const std::size_t n = tasks[b].n;
  if (idx >= n * n) return;
  const std::size_t pad = n_pad - n;
  const std::size_t r = idx / n;
  const std::size_t c = idx % n;
  const std::size_t nn_pad = n_pad * n_pad;
  // Col-major column `(c + pad)` at `packed_cm[b * nn_pad + (c + pad) * n_pad + r]` -> row-major `(r, c)`.
  tasks[b].d_q_out[idx] = static_cast<DstT>(packed_cm[b * nn_pad + (c + pad) * n_pad + r]);
}

template <typename Task>
__global__ void unpack_eig_s_and_means_batched_kernel(const double* packed_w,
                                                      const double* scales,
                                                      const int* infos,
                                                      const Task* tasks,
                                                      int* fail_flags_out,
                                                      std::size_t n_pad,
                                                      std::size_t bsz) {
  __shared__ double smem[8];
  __shared__ int s_bad;
  const std::size_t b = static_cast<std::size_t>(blockIdx.x);
  if (b >= bsz) return;
  const std::size_t n = tasks[b].n;
  const std::size_t pad = n_pad - n;
  const double* w_all = packed_w + b * n_pad;
  const double* w_src = w_all + pad;
  if (threadIdx.x == 0) {
    int bad = (infos != nullptr && infos[b] != 0) ? 1 : 0;
    // Verify padded sentinel eigenvalues (-10 * scale) stayed strictly bracketed and separated:
    if (bad == 0 && pad > 0) {
      const double s = scales[b];
      const double w0 = static_cast<double>(w_all[0]);
      const double wp_last = static_cast<double>(w_all[pad - 1]);
      const double wr_first = (n > 0) ? static_cast<double>(w_src[0]) : 0.0;
      if (!isfinite(w0) || !isfinite(wp_last) || !isfinite(wr_first) ||
          w0 < -15.0 * s || wp_last >= -5.0 * s || (n > 0 && wr_first <= -5.0 * s)) {
        bad = 1;
      }
    }
    // For tiny rank-deficient matrices (e.g. `n <= 32` with >=2 degenerate zero eigenvalues),
    // fall back to `syevd_device<double>` to match LAPACK Householder/D&C nullspace basis!
    if (bad == 0 && n >= 2 && n <= 32) {
      const double w1 = static_cast<double>(w_src[1]);
      const double wmax = fmax(static_cast<double>(w_src[n - 1]), 1.0e-30);
      if (w1 <= 1.0e-6 * wmax) bad = 1;
    }
    s_bad = bad;
  }
  __syncthreads();

  double* s_dst = tasks[b].d_s_out;
  double sum_loc = 0.0;
  for (std::size_t i = threadIdx.x; i < n; i += blockDim.x) {
    const double raw = w_src[i];
    if (!isfinite(raw)) {
      atomicOr(&s_bad, 1);
      s_dst[i] = 0.0;
    } else {
      const double v = (raw > 0.0) ? raw : 0.0;
      s_dst[i] = v;
      sum_loc += v;
    }
  }
  const double tot = block_sum_f64(sum_loc, smem);
  if (threadIdx.x == 0) {
    tasks[b].d_mean_out[0] = (n > 0) ? (tot / static_cast<double>(n)) : 0.0;
    if (fail_flags_out != nullptr) {
      fail_flags_out[b] = s_bad;
    }
  }
}
#endif

template <typename KronDesc>
__global__ void compute_kron_eig_means_from_s_kernel(const KronDesc* descs,
                                                     std::size_t num_kron,
                                                     double* means_2x_out) {
  __shared__ double smem[8];
  const std::size_t k = static_cast<std::size_t>(blockIdx.x);
  if (k >= num_kron) return;
  const KronDesc d = descs[k];
  double ta = 0.0;
  for (std::size_t i = threadIdx.x; i < d.d_a; i += blockDim.x) ta += fmax(d.d_eig_s_a[i], 0.0);
  const double sa = block_sum_f64(ta, smem);
  __syncthreads();
  double tg = 0.0;
  for (std::size_t i = threadIdx.x; i < d.d_g; i += blockDim.x) tg += fmax(d.d_eig_s_g[i], 0.0);
  const double sg = block_sum_f64(tg, smem);
  if (threadIdx.x == 0) {
    means_2x_out[2 * k + 0] = (d.d_a > 0) ? (sa / static_cast<double>(d.d_a)) : 0.0;
    means_2x_out[2 * k + 1] = (d.d_g > 0) ? (sg / static_cast<double>(d.d_g)) : 0.0;
  }
}

template <typename KronDesc, typename DiagDesc, typename TileDesc>
__global__ void extract_kfac_diag_tiled_kernel(const KronDesc* kron_descs,
                                               const DiagDesc* diag_descs,
                                               const double* eig_means_2x,
                                               bool centered_marginal,
                                               const TileDesc* tiles,
                                               std::size_t num_tiles,
                                               double* kfac_diag_out) {
  const std::size_t tid = static_cast<std::size_t>(blockIdx.x);
  if (tid >= num_tiles) return;
  const TileDesc t = tiles[tid];
  const std::size_t base = static_cast<std::size_t>(t.elem_off);
  const std::size_t cnt = static_cast<std::size_t>(t.elem_cnt);
  if (t.kind == 0u) {
    const KronDesc d = kron_descs[t.item_idx];
    const std::size_t dg = d.d_g;
    double s = d.scale;
    if (centered_marginal) {
      const double ta = static_cast<double>(d.d_a) * fmax(eig_means_2x[2 * t.item_idx + 0], 0.0);
      const double tg = static_cast<double>(d.d_g) * fmax(eig_means_2x[2 * t.item_idx + 1], 0.0);
      const double tr_c = sqrt(ta * tg);
      s = (tr_c > 1.0e-30) ? (1.0 / tr_c) : 0.0;
    }
    const double* sa = d.d_eig_s_a;
    const double* sg = d.d_eig_s_g;
    for (std::size_t i = threadIdx.x; i < cnt; i += blockDim.x) {
      const std::size_t idx = base + i;
      const std::size_t r = idx / dg;
      const std::size_t c = idx % dg;
      const std::size_t p_idx = kron_sub_param_index(d, idx);
      kfac_diag_out[p_idx] = s * fmax(sa[r], 0.0) * fmax(sg[c], 0.0);
    }
  } else {
    const DiagDesc dd = diag_descs[t.item_idx];
    const double s = centered_marginal ? 1.0 : dd.scale;
    const double* ema = dd.d_ema_diag + base;
    double* dst = kfac_diag_out + dd.offset + base;
    for (std::size_t i = threadIdx.x; i < cnt; i += blockDim.x) {
      dst[i] = s * fmax(ema[i], 0.0);
    }
  }
}

/// Precompute 4 scalars `[scale_a, add_a, scale_g, add_g]` per Kronecker sub-block (`scale_a < 0`
/// sentinel encodes constant `m_pi = add_a`) in 1 tiny launch (< 2 us).
template <typename KronDesc>
__global__ void compute_kron_pi_coeffs_kernel(const KronDesc* descs,
                                              const double* eig_means_2x,
                                              std::size_t num_kron,
                                              double id_w,
                                              bool centered_marginal,
                                              double* pi_coeffs_4x_out) {
  const std::size_t k = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (k >= num_kron) return;
  const KronDesc d = descs[k];
  const double n_a = eig_means_2x[2 * k + 0];
  const double n_g = eig_means_2x[2 * k + 1];

  if (centered_marginal) {
    const double ta = static_cast<double>(d.d_a) * fmax(n_a, 0.0);
    const double tg = static_cast<double>(d.d_g) * fmax(n_g, 0.0);
    const double tr_c = sqrt(ta * tg);
    if (d.d_a <= 1 || d.d_g <= 1 || tr_c <= 1.0e-30) {
      pi_coeffs_4x_out[4 * k + 0] = -1.0;
      pi_coeffs_4x_out[4 * k + 1] = id_w;
      pi_coeffs_4x_out[4 * k + 2] = 0.0;
      pi_coeffs_4x_out[4 * k + 3] = 0.0;
      return;
    }
    const double inv_sqrt_t = 1.0 / sqrt(tr_c);
    const double pi_c = sqrt(static_cast<double>(d.d_g) / static_cast<double>(d.d_a));
    const double sqrt_lam = sqrt(fmax(id_w, 1.0e-30));
    pi_coeffs_4x_out[4 * k + 0] = inv_sqrt_t;
    pi_coeffs_4x_out[4 * k + 1] = pi_c * sqrt_lam;
    pi_coeffs_4x_out[4 * k + 2] = inv_sqrt_t;
    pi_coeffs_4x_out[4 * k + 3] = (1.0 / pi_c) * sqrt_lam;
    return;
  }

  const double scale = d.scale;

  if (scale <= 1.0e-30) {
    pi_coeffs_4x_out[4 * k + 0] = -1.0;
    pi_coeffs_4x_out[4 * k + 1] = id_w;
    pi_coeffs_4x_out[4 * k + 2] = 0.0;
    pi_coeffs_4x_out[4 * k + 3] = 0.0;
    return;
  }
  const double d_safe = fmax(id_w / scale, 1.0e-30);
  if (n_a <= 0.0 || n_g <= 0.0) {
    pi_coeffs_4x_out[4 * k + 0] = -1.0;
    pi_coeffs_4x_out[4 * k + 1] = scale * d_safe;
    pi_coeffs_4x_out[4 * k + 2] = 0.0;
    pi_coeffs_4x_out[4 * k + 3] = 0.0;
    return;
  }
  const int num_non_scalars = (d.d_a > 1 ? 1 : 0) + (d.d_g > 1 ? 1 : 0);
  if (num_non_scalars == 0) {
    pi_coeffs_4x_out[4 * k + 0] = -1.0;
    pi_coeffs_4x_out[4 * k + 1] = scale * (n_a * n_g + d_safe);
    pi_coeffs_4x_out[4 * k + 2] = 0.0;
    pi_coeffs_4x_out[4 * k + 3] = 0.0;
    return;
  }
  const double c_k = exp(0.5 * (log(n_a) + log(n_g)));
  double d_hat = sqrt(d_safe) / c_k;
  if (num_non_scalars == 1) d_hat = d_safe / (c_k * c_k);
  pi_coeffs_4x_out[4 * k + 0] = (d.d_a == 1) ? 0.0 : (c_k / n_a);
  pi_coeffs_4x_out[4 * k + 1] = (d.d_a == 1) ? c_k : (c_k * d_hat);
  pi_coeffs_4x_out[4 * k + 2] = (d.d_g == 1) ? 0.0 : (c_k / n_g);
  pi_coeffs_4x_out[4 * k + 3] = (d.d_g == 1) ? c_k : (c_k * d_hat);
}

template <typename KronDesc, typename DiagDesc, typename TileDesc>
__global__ void compute_m_cross_tiled_kernel(const KronDesc* kron_descs,
                                             const DiagDesc* diag_descs,
                                             const double* pi_coeffs_4x,
                                             const TileDesc* tiles,
                                             std::size_t num_tiles,
                                             const double* kfac_diag,
                                             double id_w,
                                             const double* cal_ratios_opt,
                                             bool centered_marginal,
                                             double* m_cross_out) {
  const std::size_t tid = static_cast<std::size_t>(blockIdx.x);
  if (tid >= num_tiles) return;
  const TileDesc t = tiles[tid];
  const std::size_t base = static_cast<std::size_t>(t.elem_off);
  const std::size_t cnt = static_cast<std::size_t>(t.elem_cnt);
  if (t.kind != 0u) {
    if (centered_marginal) return;
    const DiagDesc dd = diag_descs[t.item_idx];
    const double s = dd.scale;
    const double* ema = dd.d_ema_diag + base;
    for (std::size_t i = threadIdx.x; i < cnt; i += blockDim.x) {
      const std::size_t p_idx = dd.offset + base + i;
      const double mpi = s * fmax(ema[i], 0.0) + id_w;
      m_cross_out[p_idx] = fmax(mpi - kfac_diag[p_idx], id_w);
    }
    return;
  }
  const std::size_t k = t.item_idx;
  const KronDesc d = kron_descs[k];
  const double sc_a = pi_coeffs_4x[4 * k + 0];
  const double add_a = pi_coeffs_4x[4 * k + 1];
  const double sc_g = pi_coeffs_4x[4 * k + 2];
  const double add_g = pi_coeffs_4x[4 * k + 3];
  const double inv_r =
      (!centered_marginal && cal_ratios_opt != nullptr) ? cal_ratios_opt[d.cal_idx] : -1.0;
  const double pi_scale = (inv_r >= 0.0) ? sqrt(inv_r) : 1.0;

  if (sc_a < 0.0) {
    const double mpi = add_a;
    for (std::size_t i = threadIdx.x; i < cnt; i += blockDim.x) {
      const std::size_t p_idx = kron_sub_param_index(d, base + i);
      const double raw = fmax(mpi - kfac_diag[p_idx], id_w);
      m_cross_out[p_idx] = pi_scale * fmax(raw - id_w, 0.0) + id_w;
    }
    return;
  }

  const std::size_t dg = d.d_g;
  const double scale = d.scale;
  const double* sa = d.d_eig_s_a;
  const double* sg = d.d_eig_s_g;
  for (std::size_t i = threadIdx.x; i < cnt; i += blockDim.x) {
    const std::size_t idx = base + i;
    const std::size_t r = idx / dg;
    const std::size_t c = idx % dg;
    const double va = (d.d_a == 1) ? add_a : (fmax(sa[r], 0.0) * sc_a + add_a);
    const double vg = (d.d_g == 1) ? add_g : (fmax(sg[c], 0.0) * sc_g + add_g);
    const double mpi = scale * va * vg;
    const std::size_t p_idx = kron_sub_param_index(d, idx);
    const double raw = fmax(mpi - kfac_diag[p_idx], id_w);
    m_cross_out[p_idx] = pi_scale * fmax(raw - id_w, 0.0) + id_w;
  }
}

template <typename CalDesc, typename TileDesc>
__global__ void calibrate_ekfac_trace_sum_tiled_kernel(const CalDesc* cal_blocks,
                                                       const TileDesc* tiles,
                                                       std::size_t num_tiles,
                                                       const double* ekfac_hat,
                                                       const double* kfac_diag,
                                                       double* tile_partials_2x) {
  __shared__ double smem[8];
  const std::size_t tid = static_cast<std::size_t>(blockIdx.x);
  if (tid >= num_tiles) return;
  const TileDesc t = tiles[tid];
  const CalDesc cb = cal_blocks[t.item_idx];
  const std::size_t base = static_cast<std::size_t>(t.elem_off);
  const std::size_t cnt = static_cast<std::size_t>(t.elem_cnt);
  double tr_k = 0.0;
  double tr_e = 0.0;
  for (std::size_t i = threadIdx.x; i < cnt; i += blockDim.x) {
    const std::size_t idx = base + i;
    const std::size_t p_idx = (idx < cb.l1) ? (cb.o1 + idx) : (cb.o2 + (idx - cb.l1));
    tr_k += kfac_diag[p_idx];
    tr_e += ekfac_hat[p_idx];
  }
  const double sum_k = block_sum_f64(tr_k, smem);
  __syncthreads();
  const double sum_e = block_sum_f64(tr_e, smem);
  if (threadIdx.x == 0) {
    tile_partials_2x[2 * tid + 0] = sum_k;
    tile_partials_2x[2 * tid + 1] = sum_e;
  }
}

template <typename CalDesc, typename TileDesc>
__global__ void calibrate_ekfac_finalize_ratios_kernel(const CalDesc* cal_blocks,
                                                       std::size_t num_blocks,
                                                       const TileDesc* tiles,
                                                       std::size_t num_tiles,
                                                       const double* tile_partials_2x,
                                                       bool centered_shrink,
                                                       double* ratios_out) {
  const std::size_t b = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (b >= num_blocks) return;
  const CalDesc cb = cal_blocks[b];
  if (centered_shrink) {
    if (cb.is_kron == 0 || cb.l1 + cb.l2 == 0) {
      ratios_out[b] = -1.0;
      return;
    }
  } else if (cb.l1 + cb.l2 <= 1) {
    ratios_out[b] = -1.0;
    return;
  }
  double tr_k = 0.0;
  double tr_e = 0.0;
  // Tiles are sorted by `item_idx`; binary search start of block `b`:
  std::size_t lo = 0, hi = num_tiles;
  while (lo < hi) {
    const std::size_t mid = lo + ((hi - lo) >> 1);
    if (tiles[mid].item_idx < b) lo = mid + 1;
    else hi = mid;
  }
  for (std::size_t ti = lo; ti < num_tiles && tiles[ti].item_idx == b; ++ti) {
    tr_k += tile_partials_2x[2 * ti + 0];
    tr_e += tile_partials_2x[2 * ti + 1];
  }
  if (centered_shrink) {
    ratios_out[b] = (tr_k > 1.0e-30 && tr_e > 0.0) ? (tr_e / tr_k) : -1.0;
  } else {
    const bool safe = (tr_e > 1.0e-12 * fmax(tr_k, 1.0));
    ratios_out[b] = safe ? (tr_k / fmax(tr_e, 1.0e-30)) : -1.0;
  }
}

template <typename CalDesc, typename TileDesc>
__global__ void calibrate_ekfac_trace_apply_tiled_kernel(const CalDesc* cal_blocks,
                                                         const TileDesc* tiles,
                                                         std::size_t num_tiles,
                                                         const double* ratios,
                                                         const double* ekfac_hat,
                                                         const double* kfac_diag,
                                                         bool centered_shrink,
                                                         double shrink_tau,
                                                         bool has_centered_diag,
                                                         double* out) {
  const std::size_t tid = static_cast<std::size_t>(blockIdx.x);
  if (tid >= num_tiles) return;
  const TileDesc t = tiles[tid];
  const CalDesc cb = cal_blocks[t.item_idx];
  const double r = ratios[t.item_idx];
  const std::size_t base = static_cast<std::size_t>(t.elem_off);
  const std::size_t cnt = static_cast<std::size_t>(t.elem_cnt);
  if (centered_shrink) {
    if (cb.is_kron != 0) {
      for (std::size_t i = threadIdx.x; i < cnt; i += blockDim.x) {
        const std::size_t idx = base + i;
        const std::size_t p_idx = (idx < cb.l1) ? (cb.o1 + idx) : (cb.o2 + (idx - cb.l1));
        const double ek = ekfac_hat[p_idx];
        out[p_idx] = (r >= 0.0) ? ((1.0 - shrink_tau) * ek + shrink_tau * (kfac_diag[p_idx] * r)) : ek;
      }
    } else {
      for (std::size_t i = threadIdx.x; i < cnt; i += blockDim.x) {
        const std::size_t idx = base + i;
        const std::size_t p_idx = (idx < cb.l1) ? (cb.o1 + idx) : (cb.o2 + (idx - cb.l1));
        const double ek = ekfac_hat[p_idx];
        const double kf = kfac_diag[p_idx];
        out[p_idx] = (has_centered_diag && kf > 0.0) ? (0.5 * ek + 0.5 * (0.5 * kf)) : ek;
      }
    }
    return;
  }
  if (r >= 0.0) {
    for (std::size_t i = threadIdx.x; i < cnt; i += blockDim.x) {
      const std::size_t idx = base + i;
      const std::size_t p_idx = (idx < cb.l1) ? (cb.o1 + idx) : (cb.o2 + (idx - cb.l1));
      out[p_idx] = ekfac_hat[p_idx] * r;
    }
  } else {
    for (std::size_t i = threadIdx.x; i < cnt; i += blockDim.x) {
      const std::size_t idx = base + i;
      const std::size_t p_idx = (idx < cb.l1) ? (cb.o1 + idx) : (cb.o2 + (idx - cb.l1));
      out[p_idx] = kfac_diag[p_idx];
    }
  }
}

template <typename T, typename KronDesc, typename TileDesc>
__global__ void pack_kron_1or2_vecs_tiled_kernel(const KronDesc* kron_descs,
                                                 const TileDesc* tiles,
                                                 std::size_t num_tiles,
                                                 const T* v1_in,
                                                 const T* v2_in,
                                                 std::size_t total_kron,
                                                 T* packed_out) {
  const std::size_t tid = static_cast<std::size_t>(blockIdx.x);
  if (tid >= num_tiles) return;
  const TileDesc t = tiles[tid];
  if (t.kind != 0u) return;
  const KronDesc d = kron_descs[t.item_idx];
  const std::size_t base = static_cast<std::size_t>(t.elem_off);
  const std::size_t cnt = static_cast<std::size_t>(t.elem_cnt);
  T* dst1 = packed_out + d.packed_off + base;
  T* dst2 = (v2_in != nullptr) ? (packed_out + total_kron + d.packed_off + base) : nullptr;
  for (std::size_t i = threadIdx.x; i < cnt; i += blockDim.x) {
    const std::size_t p_idx = kron_sub_param_index(d, base + i);
    dst1[i] = v1_in[p_idx];
    if (dst2 != nullptr) dst2[i] = v2_in[p_idx];
  }
}

template <typename T, typename KronDesc, typename TileDesc>
__global__ void unpack_kron_1or2_vecs_tiled_kernel(const KronDesc* kron_descs,
                                                   const TileDesc* tiles,
                                                   std::size_t num_tiles,
                                                   const T* packed_in,
                                                   std::size_t total_kron,
                                                   T* u1_out,
                                                   T* u2_out) {
  const std::size_t tid = static_cast<std::size_t>(blockIdx.x);
  if (tid >= num_tiles) return;
  const TileDesc t = tiles[tid];
  if (t.kind != 0u) return;
  const KronDesc d = kron_descs[t.item_idx];
  const std::size_t base = static_cast<std::size_t>(t.elem_off);
  const std::size_t cnt = static_cast<std::size_t>(t.elem_cnt);
  const T* src1 = packed_in + d.packed_off + base;
  const T* src2 = (u2_out != nullptr) ? (packed_in + total_kron + d.packed_off + base) : nullptr;
  for (std::size_t i = threadIdx.x; i < cnt; i += blockDim.x) {
    const std::size_t p_idx = kron_sub_param_index(d, base + i);
    u1_out[p_idx] = src1[i];
    if (src2 != nullptr) u2_out[p_idx] = src2[i];
  }
}

template <typename T>
__global__ void gather_nonkron_1or2_vecs_kernel(const std::uint32_t* nonkron_indices,
                                                std::size_t nnk,
                                                const T* v1_in,
                                                const T* v2_in,
                                                T* dst1_nk,
                                                T* dst2_nk) {
  const std::size_t q = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (q >= nnk) return;
  const std::size_t p_idx = static_cast<std::size_t>(nonkron_indices[q]);
  dst1_nk[q] = v1_in[p_idx];
  if (dst2_nk != nullptr) dst2_nk[q] = v2_in[p_idx];
}

/// Pack a single Kronecker sub-block (`[M, P]`) directly into `[d_a, M, d_g]` AMG layout so BOTH
/// `Q_A^T * V` (`[d_a, M*d_g]`) and `tmp * Q_G` (`[d_a*M, d_g]`) run as single huge dense GEMMs!
template <typename T, typename KronDesc>
__global__ void pack_kron_amg_batch_kernel(ConstDeviceMatrixView<T> O_in,
                                           KronDesc sd,
                                           T* V_amg_out) {
  const std::size_t M = O_in.rows();
  const std::size_t m = blockIdx.y;
  const std::size_t tot = sd.d_a * sd.d_g;
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (m >= M || idx >= tot) return;
  const std::size_t a = idx / sd.d_g;
  const std::size_t g = idx % sd.d_g;
  const std::size_t p_idx = kron_sub_param_index(sd, idx);
  V_amg_out[(a * M + m) * sd.d_g + g] = O_in(m, p_idx);
}

template <typename T, typename KronDesc>
__global__ void unpack_kron_amg_batch_kernel(const T* U_amg_in,
                                             std::size_t M,
                                             KronDesc sd,
                                             DeviceMatrixView<T> U_out) {
  const std::size_t m = blockIdx.y;
  const std::size_t tot = sd.d_a * sd.d_g;
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (m >= M || idx >= tot) return;
  const std::size_t a = idx / sd.d_g;
  const std::size_t g = idx % sd.d_g;
  const std::size_t p_idx = kron_sub_param_index(sd, idx);
  U_out(m, p_idx) = U_amg_in[(a * M + m) * sd.d_g + g];
}

/// Pack/unpack a whole shape-group of `bsz` Kronecker sub-blocks sharing `(d_a, d_g)` in 1 launch!
template <typename T, typename KronDesc>
__global__ void pack_kron_group_amg_batch_kernel(ConstDeviceMatrixView<T> O_in,
                                                 const KronDesc* kron_descs,
                                                 const std::uint32_t* sub_indices,
                                                 std::size_t bsz,
                                                 std::size_t d_a,
                                                 std::size_t d_g,
                                                 T* V_amg_out) {
  const std::size_t M = O_in.rows();
  const std::size_t m = blockIdx.y;
  const std::size_t sub_tot = d_a * d_g;
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (m >= M || idx >= bsz * sub_tot) return;
  const std::size_t bi = idx / sub_tot;
  const std::size_t rem = idx % sub_tot;
  const std::size_t a = rem / d_g;
  const std::size_t g = rem % d_g;
  const KronDesc sd = kron_descs[sub_indices[bi]];
  const std::size_t p_idx = kron_sub_param_index(sd, rem);
  V_amg_out[bi * (M * sub_tot) + (a * M + m) * d_g + g] = O_in(m, p_idx);
}

template <typename T, typename KronDesc>
__global__ void unpack_kron_group_amg_batch_kernel(const T* U_amg_in,
                                                   std::size_t M,
                                                   const KronDesc* kron_descs,
                                                   const std::uint32_t* sub_indices,
                                                   std::size_t bsz,
                                                   std::size_t d_a,
                                                   std::size_t d_g,
                                                   DeviceMatrixView<T> U_out) {
  const std::size_t m = blockIdx.y;
  const std::size_t sub_tot = d_a * d_g;
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (m >= M || idx >= bsz * sub_tot) return;
  const std::size_t bi = idx / sub_tot;
  const std::size_t rem = idx % sub_tot;
  const std::size_t a = rem / d_g;
  const std::size_t g = rem % d_g;
  const KronDesc sd = kron_descs[sub_indices[bi]];
  const std::size_t p_idx = kron_sub_param_index(sd, rem);
  U_out(m, p_idx) = U_amg_in[bi * (M * sub_tot) + (a * M + m) * d_g + g];
}

}  // namespace

template <typename T>
void GpuKfacOptimizer<T>::rebuild_cached_descriptors(CudaContext& ctx) {
  eig_tasks_.clear();
  eig_groups_.clear();
  d_eig_tasks_.resize(0);
  eigenbasis_stats_ = {};
  host_kron_descs_.clear();
  host_diag_descs_.clear();
  host_cal_blocks_.clear();
  kron_shape_groups_.clear();
  host_nonkron_indices_.clear();
  total_kron_elems_ = 0;

  std::vector<std::uint8_t> is_kron_param(num_params_, 0);
  std::vector<std::uint8_t> covered_cnt(num_params_, 0);
  blocks_disjoint_ = true;

  auto touch_param = [&](std::size_t p_idx, bool as_kron) {
    if (p_idx >= num_params_) {
      blocks_disjoint_ = false;
      return;
    }
    if (covered_cnt[p_idx] > 0) blocks_disjoint_ = false;
    covered_cnt[p_idx] = 1;
    if (as_kron) is_kron_param[p_idx] = 1;
  };

  for (std::size_t bi = 0; bi < states_.size(); ++bi) {
    const auto& st = states_[bi];
    const ParamBlockMeta& m = st.meta;
    const double s = centered_marginal_mode_ ? 1.0 : m.fixed_scale();

    if (m.kfac_type == ParamBlockType::DenseKronecker ||
        m.kfac_type == ParamBlockType::RepeatedDenseKronecker) {
      const SubKroneckerGpu& sk = st.kron[0];
      const std::size_t l1 = std::min(m.in_dim * m.out_dim,
                                      num_params_ > m.offset ? num_params_ - m.offset : 0);
      const std::size_t l2 =
          m.has_bias ? std::min(m.out_dim, num_params_ > m.bias_offset ? num_params_ - m.bias_offset : 0) : 0;
      const std::size_t cal_idx = host_cal_blocks_.size();
      host_cal_blocks_.push_back(CalBlockDesc{m.offset, l1, m.has_bias ? m.bias_offset : 0, l2, 1});
      if (sk.d_a > 0 && sk.d_g > 0) {
        KronSubDesc d;
        d.d_a = sk.d_a;
        d.d_g = sk.d_g;
        d.w_off = m.offset;
        d.b_off = m.has_bias ? m.bias_offset : 0;
        d.in_dim = m.in_dim;
        d.out_dim = m.out_dim;
        d.packed_off = total_kron_elems_;
        d.block_idx = bi;
        d.cal_idx = cal_idx;
        d.scale = s;
        d.has_bias = m.has_bias ? 1 : 0;
        d.is_qmc = 0;
        host_kron_descs_.push_back(d);
        const std::size_t tot = sk.d_a * sk.d_g;
        total_kron_elems_ += tot;
        const std::size_t w_sz = m.in_dim * m.out_dim;
        for (std::size_t i = 0; i < w_sz; ++i) touch_param(m.offset + i, true);
        if (m.has_bias) {
          for (std::size_t i = 0; i < m.out_dim; ++i) touch_param(m.bias_offset + i, true);
        }
      }
    } else if (m.kfac_type == ParamBlockType::QmcBlockedDense) {
      const std::size_t len = std::min(m.size, num_params_ > m.offset ? num_params_ - m.offset : 0);
      const std::size_t cal_idx = host_cal_blocks_.size();
      if (len > 0) host_cal_blocks_.push_back(CalBlockDesc{m.offset, len, 0, 0, 1});
      const std::size_t n_atoms = st.kron.size();
      const std::size_t n_orb = m.out_dim / 3;
      for (std::size_t j = 0; j < n_atoms; ++j) {
        const SubKroneckerGpu& sk = st.kron[j];
        if (sk.d_a == 0 || sk.d_g == 0) continue;
        KronSubDesc d;
        d.d_a = sk.d_a;
        d.d_g = sk.d_g;
        d.w_off = m.offset;
        d.in_dim = 3;
        d.out_dim = m.out_dim;
        d.n_atoms = n_atoms;
        d.atom_j = j;
        d.n_orb = n_orb;
        d.packed_off = total_kron_elems_;
        d.block_idx = bi;
        d.cal_idx = cal_idx;
        d.scale = s;
        d.has_bias = 0;
        d.is_qmc = 1;
        host_kron_descs_.push_back(d);
        total_kron_elems_ += sk.d_a * sk.d_g;
      }
      for (std::size_t i = 0; i < len; ++i) touch_param(m.offset + i, true);
    } else if (m.size > 0) {
      const std::size_t len = std::min(m.size, num_params_ > m.offset ? num_params_ - m.offset : 0);
      if (len > 0) {
        host_cal_blocks_.push_back(CalBlockDesc{m.offset, len, 0, 0, 0});
        DiagBlockDesc dd;
        dd.offset = m.offset;
        dd.len = len;
        dd.block_idx = bi;
        dd.scale = s;
        dd.d_ema_diag = st.d_ema_diag.data();
        host_diag_descs_.push_back(dd);
        for (std::size_t i = 0; i < len; ++i) touch_param(m.offset + i, false);
      }
    }
  }

  for (std::size_t j = 0; j < num_params_; ++j) {
    if (!is_kron_param[j]) {
      host_nonkron_indices_.push_back(static_cast<std::uint32_t>(j));
    }
  }
  if (total_kron_elems_ + host_nonkron_indices_.size() != num_params_) {
    blocks_disjoint_ = false;
  }

  // Group Kronecker sub-blocks by identical `(d_a, d_g)` shape for batched GEMMs:
  std::vector<bool> grouped(host_kron_descs_.size(), false);
  for (std::size_t i = 0; i < host_kron_descs_.size(); ++i) {
    if (grouped[i]) continue;
    KronShapeGroup grp;
    grp.d_a = host_kron_descs_[i].d_a;
    grp.d_g = host_kron_descs_[i].d_g;
    for (std::size_t k = i; k < host_kron_descs_.size(); ++k) {
      if (!grouped[k] && host_kron_descs_[k].d_a == grp.d_a && host_kron_descs_[k].d_g == grp.d_g) {
        grouped[k] = true;
        grp.sub_indices.push_back(k);
      }
    }
    kron_shape_groups_.push_back(std::move(grp));
  }

  // Build load-balanced 4096-element tiles for param kernels & calibration kernels:
  constexpr std::size_t kTileSize = 4096;
  std::vector<BlockTileDesc> h_param_tiles;
  for (std::size_t k = 0; k < host_kron_descs_.size(); ++k) {
    const std::size_t tot = host_kron_descs_[k].d_a * host_kron_descs_[k].d_g;
    for (std::size_t off = 0; off < tot; off += kTileSize) {
      h_param_tiles.push_back(BlockTileDesc{
          static_cast<std::uint32_t>(k), static_cast<std::uint32_t>(off),
          static_cast<std::uint32_t>(std::min(kTileSize, tot - off)), 0u});
    }
  }
  for (std::size_t d = 0; d < host_diag_descs_.size(); ++d) {
    const std::size_t len = host_diag_descs_[d].len;
    for (std::size_t off = 0; off < len; off += kTileSize) {
      h_param_tiles.push_back(BlockTileDesc{
          static_cast<std::uint32_t>(d), static_cast<std::uint32_t>(off),
          static_cast<std::uint32_t>(std::min(kTileSize, len - off)), 1u});
    }
  }

  std::vector<BlockTileDesc> h_cal_tiles;
  for (std::size_t b = 0; b < host_cal_blocks_.size(); ++b) {
    const std::size_t tot = host_cal_blocks_[b].l1 + host_cal_blocks_[b].l2;
    for (std::size_t off = 0; off < tot; off += kTileSize) {
      h_cal_tiles.push_back(BlockTileDesc{
          static_cast<std::uint32_t>(b), static_cast<std::uint32_t>(off),
          static_cast<std::uint32_t>(std::min(kTileSize, tot - off)), 0u});
    }
  }

  if (!host_kron_descs_.empty()) {
    d_kron_descs_.upload(host_kron_descs_.data(), host_kron_descs_.size(), ctx.stream());
    d_kron_eig_means_.resize(2 * host_kron_descs_.size(), true, ctx.stream());
    d_kron_pi_coeffs_.resize(4 * host_kron_descs_.size(), false, ctx.stream());
  } else {
    d_kron_descs_.resize(0);
    d_kron_eig_means_.resize(0);
    d_kron_pi_coeffs_.resize(0);
  }
  if (!host_diag_descs_.empty()) {
    d_diag_descs_.upload(host_diag_descs_.data(), host_diag_descs_.size(), ctx.stream());
  } else {
    d_diag_descs_.resize(0);
  }
  if (!host_cal_blocks_.empty()) {
    d_cal_blocks_.upload(host_cal_blocks_.data(), host_cal_blocks_.size(), ctx.stream());
    d_cal_traces_.resize(2 * host_cal_blocks_.size(), false, ctx.stream());
    d_cal_ratios_.resize(host_cal_blocks_.size(), false, ctx.stream());
  } else {
    d_cal_blocks_.resize(0);
    d_cal_traces_.resize(0);
    d_cal_ratios_.resize(0);
  }
  // upload() only grows buffers. A smaller reinitialized optimizer must
  // not launch tiles left over from the previous parameter layout.
  d_param_tiles_.resize(h_param_tiles.size());
  d_param_tiles_.upload(h_param_tiles.data(), h_param_tiles.size(), ctx.stream());
  d_cal_tiles_.resize(h_cal_tiles.size());
  d_cal_tiles_.upload(h_cal_tiles.data(), h_cal_tiles.size(), ctx.stream());
  if (!host_nonkron_indices_.empty()) {
    d_nonkron_indices_.upload(host_nonkron_indices_.data(), host_nonkron_indices_.size(), ctx.stream());
  } else {
    d_nonkron_indices_.resize(0);
  }
  kron_eig_ptrs_dirty_ = true;
}

template <typename T>
void GpuKfacOptimizer<T>::refresh_kron_eig_ptrs(CudaContext& ctx) {
  if (!kron_eig_ptrs_dirty_) return;
  if (host_kron_descs_.empty()) {
    kron_eig_ptrs_dirty_ = false;
    return;
  }
  std::size_t k = 0;
  for (std::size_t bi = 0; bi < states_.size(); ++bi) {
    const auto& st = states_[bi];
    for (const auto& sk : st.kron) {
      if (sk.d_a == 0 || sk.d_g == 0) continue;
      host_kron_descs_[k].d_eig_q_a = sk.d_eig_q_a.data();
      host_kron_descs_[k].d_eig_q_g = sk.d_eig_q_g.data();
      host_kron_descs_[k].d_eig_s_a = sk.d_eig_s_a.data();
      host_kron_descs_[k].d_eig_s_g = sk.d_eig_s_g.data();
      ++k;
    }
  }
  d_kron_descs_.upload(host_kron_descs_.data(), host_kron_descs_.size(), ctx.stream());

  // Also upload persistent group-ordered `Q_A` / `Q_G` pointer tables (2x replicated for 2-vec batch!):
  std::vector<std::size_t> offsets;
  offsets.reserve(3 * host_kron_descs_.size());
  for (const auto& grp : kron_shape_groups_) {
    for (const auto si : grp.sub_indices) offsets.push_back(host_kron_descs_[si].packed_off);
  }
  std::vector<T*> h_qa_ptrs;
  std::vector<T*> h_qg_ptrs;
  h_qa_ptrs.reserve(2 * host_kron_descs_.size());
  h_qg_ptrs.reserve(2 * host_kron_descs_.size());
  for (const auto& grp : kron_shape_groups_) {
    for (int rep = 0; rep < 2; ++rep) {
      for (std::size_t si : grp.sub_indices) {
        offsets.push_back(rep * total_kron_elems_ + host_kron_descs_[si].packed_off);
        h_qa_ptrs.push_back(const_cast<T*>(host_kron_descs_[si].d_eig_q_a));
        h_qg_ptrs.push_back(const_cast<T*>(host_kron_descs_[si].d_eig_q_g));
      }
    }
  }
  d_projection_offsets_.resize(offsets.size());
  d_projection_offsets_.upload(offsets.data(), offsets.size(), ctx.stream());
  d_batched_qa_ptrs_.upload(h_qa_ptrs.data(), h_qa_ptrs.size(), ctx.stream());
  d_batched_qg_ptrs_.upload(h_qg_ptrs.data(), h_qg_ptrs.size(), ctx.stream());
  kron_eig_ptrs_dirty_ = false;
}

template <typename T>
void GpuKfacOptimizer<T>::set_centered_marginal_mode(CudaContext& ctx, bool enabled) {
  if (centered_marginal_mode_ == enabled) return;
  centered_marginal_mode_ = enabled;
  if (initialized_) {
    rebuild_cached_descriptors(ctx);
    if (eigenbases_ready_) refresh_kron_eig_ptrs(ctx);
  }
}

template <typename T>
void GpuKfacOptimizer<T>::update_kron_pi_coeffs(CudaContext& ctx, double id_w) const {
  if (host_kron_descs_.empty()) return;
  const std::size_t nk = host_kron_descs_.size();
  const unsigned int blk = static_cast<unsigned int>((nk + kBlockThreads - 1) / kBlockThreads);
  compute_kron_pi_coeffs_kernel<KronSubDesc><<<blk, kBlockThreads, 0, ctx.stream()>>>(
      d_kron_descs_.data(), d_kron_eig_means_.data(), nk, id_w, centered_marginal_mode_,
      d_kron_pi_coeffs_.data());
  FERMINET_CUDA_LAUNCH_CHECK();
}

template <typename T>
void GpuKfacOptimizer<T>::update_eigenbases(CudaContext& ctx) {
  if (!initialized_) {
    init(ctx, blocks_, num_params_);
  }

  auto& tasks = eig_tasks_;
  auto& groups = eig_groups_;
  // Storage addresses are stable until init()/clone() rebuilds the descriptors.
  // Cache only the factor locations and shapes, never the numerical EMA values.
  if (d_eig_tasks_.empty() && !host_kron_descs_.empty()) {
    tasks.clear();
    groups.clear();
    tasks.reserve(2 * host_kron_descs_.size());
    std::size_t k_sub = 0;
    for (auto& st : states_) {
      for (auto& sk : st.kron) {
        if (sk.d_a == 0 || sk.d_g == 0) continue;
        sk.d_eig_q_a.resize(sk.d_a * sk.d_a, false, ctx.stream());
        sk.d_eig_s_a.resize(sk.d_a, false, ctx.stream());
        sk.d_eig_q_g.resize(sk.d_g * sk.d_g, false, ctx.stream());
        sk.d_eig_s_g.resize(sk.d_g, false, ctx.stream());
        tasks.push_back(EigTask{sk.d_ema_a.data(), sk.d_a, sk.d_eig_q_a.data(),
                                sk.d_eig_s_a.data(), d_kron_eig_means_.data() + 2 * k_sub + 0});
        tasks.push_back(EigTask{sk.d_ema_g.data(), sk.d_g, sk.d_eig_q_g.data(),
                                sk.d_eig_s_g.data(), d_kron_eig_means_.data() + 2 * k_sub + 1});
        ++k_sub;
      }
    }
    auto bucket_key_of = [](std::size_t n) -> std::size_t {
      if (n == 1) return 1;
      if (n <= 64) return 64;
      if (n <= 128) return 128;
      if (n <= 256) return 256;  // keep aligned 256x256 matrices separate from odd 257x257!
      if (n <= 264) return 264;
      if (n <= 392) return 392;
      if (n <= 520) return 520;
      return n;  // large matrices (`> 520`): exact size
    };
    std::stable_sort(tasks.begin(), tasks.end(), [&](const EigTask& a, const EigTask& b) {
      return bucket_key_of(a.n) < bucket_key_of(b.n);
    });
    for (std::size_t i = 0; i < tasks.size(); ++i) {
      const auto n = tasks[i].n;
      if (n == 1) continue;
      if (groups.empty() || bucket_key_of(n) != bucket_key_of(groups.back().n_pad)) {
        groups.push_back({i, 0, n});
      }
      ++groups.back().count;
      groups.back().n_pad = std::max(groups.back().n_pad, n);
    }
    d_eig_tasks_.upload(tasks.data(), tasks.size(), ctx.stream());
    ++eigenbasis_stats_.plan_uploads;
  }
  refresh_kron_eig_ptrs(ctx);
  const std::size_t ones = groups.empty() ? tasks.size() : groups.front().start;
  if (ones > 0) {
    const unsigned int blk = static_cast<unsigned int>((ones + kBlockThreads - 1) / kBlockThreads);
    eig_1x1_batched_kernel<<<blk, kBlockThreads, 0, ctx.stream()>>>(d_eig_tasks_.data(), ones);
    FERMINET_CUDA_LAUNCH_CHECK();
  }

  std::vector<std::size_t> gt1_indices;
  gt1_indices.reserve(tasks.size() > ones ? (tasks.size() - ones) : 0);
  for (std::size_t i = ones; i < tasks.size(); ++i) {
    if (tasks[i].n > 1) gt1_indices.push_back(i);
  }

  const bool use_multi_gpu = [&]() noexcept {
    if (mgpu_pool_ == nullptr || mgpu_parallel_for_ == nullptr || mgpu_rank_count_ == nullptr ||
        mgpu_ctxs_ == nullptr || mgpu_comm_ == nullptr || mgpu_can_p2p_ == nullptr) {
      return false;
    }
    const std::size_t G = mgpu_ctxs_->size();
    if (G <= 1 || gt1_indices.size() < 2) return false;
    if (mgpu_rank_count_(mgpu_pool_) != static_cast<int>(G)) return false;
    for (std::size_t g = 0; g < G; ++g) {
      if ((*mgpu_ctxs_)[g] == nullptr) return false;
    }
    if ((*mgpu_ctxs_)[0]->device_id() != ctx.device_id()) return false;
    return true;
  }();

  if (use_multi_gpu) {
    const std::size_t G = mgpu_ctxs_->size();
    std::stable_sort(gt1_indices.begin(), gt1_indices.end(), [&](std::size_t a, std::size_t b) {
      const double na = static_cast<double>(tasks[a].n);
      const double nb = static_cast<double>(tasks[b].n);
      return (na * na * na) > (nb * nb * nb);
    });

    std::vector<double> gpu_cost(G, 0.0);
    std::vector<std::vector<std::size_t>> gpu_tasks(G);
    for (std::size_t ti : gt1_indices) {
      std::size_t best_g = 0;
      for (std::size_t g = 1; g < G; ++g) {
        if (gpu_cost[g] < gpu_cost[best_g]) best_g = g;
      }
      const double n = static_cast<double>(tasks[ti].n);
      gpu_cost[best_g] += n * n * n;
      gpu_tasks[best_g].push_back(ti);
    }

    const int leader_dev = ctx.device_id();
    ctx.bind_device();

    std::vector<std::uint8_t> use_p2p(G, 1);
    bool any_host_staging = false;
    for (std::size_t g = 1; g < G; ++g) {
      if (gpu_tasks[g].empty()) continue;
      const int gi = static_cast<int>(g);
      use_p2p[g] = (mgpu_can_p2p_(mgpu_comm_, 0, gi) && mgpu_can_p2p_(mgpu_comm_, gi, 0)) ? 1u : 0u;
      if (!use_p2p[g]) any_host_staging = true;
    }

    struct TaskHostLayout {
      std::size_t ema_off = 0;
      std::size_t s_off = 0;
      std::size_t q_off = 0;
      std::size_t mean_off = 0;
    };
    std::vector<std::vector<TaskHostLayout>> host_layouts(G);
    if (any_host_staging) {
      if (mgpu_host_staging_.size() < G) {
        mgpu_host_staging_.resize(G);
      }
      auto align16 = [](std::size_t b) noexcept -> std::size_t {
        return (b + 15u) & ~std::size_t(15u);
      };
      for (std::size_t g = 1; g < G; ++g) {
        if (gpu_tasks[g].empty() || use_p2p[g]) continue;
        host_layouts[g].resize(gpu_tasks[g].size());
        std::size_t cursor = 0;
        for (std::size_t k = 0; k < gpu_tasks[g].size(); ++k) {
          const std::size_t n = tasks[gpu_tasks[g][k]].n;
          host_layouts[g][k].ema_off = cursor;
          cursor = align16(cursor + n * n * sizeof(double));
        }
        for (std::size_t k = 0; k < gpu_tasks[g].size(); ++k) {
          const std::size_t n = tasks[gpu_tasks[g][k]].n;
          host_layouts[g][k].s_off = cursor;
          cursor = align16(cursor + n * sizeof(double));
          host_layouts[g][k].q_off = cursor;
          cursor = align16(cursor + n * n * sizeof(T));
          host_layouts[g][k].mean_off = cursor;
          cursor = align16(cursor + sizeof(double));
        }
        mgpu_host_staging_[g].resize(cursor);
        std::uint8_t* h_base = mgpu_host_staging_[g].data();
        for (std::size_t k = 0; k < gpu_tasks[g].size(); ++k) {
          const EigTask& tk = tasks[gpu_tasks[g][k]];
          FERMINET_CUDA_CHECK(cudaMemcpyAsync(
              h_base + host_layouts[g][k].ema_off, tk.d_ema, tk.n * tk.n * sizeof(double),
              cudaMemcpyDeviceToHost, ctx.stream()));
        }
      }
    }

    CudaEventHandle leader_ready_ev;
    leader_ready_ev.record(ctx.stream());
    std::vector<CudaEventHandle> replica_done_evs(G);

    mgpu_parallel_for_(mgpu_pool_, [&](int rank) {
      if (rank < 0 || static_cast<std::size_t>(rank) >= G) return;
      const std::size_t g = static_cast<std::size_t>(rank);
      const auto& rank_tasks = gpu_tasks[g];
      if (rank_tasks.empty()) return;

      if (g == 0) {
        ctx.bind_device();
        for (std::size_t ti : rank_tasks) {
          const EigTask& tk = tasks[ti];
          const std::size_t n = tk.n;
          const std::size_t nn = n * n;
          const unsigned int blk_nn =
              static_cast<unsigned int>((nn + kBlockThreads - 1) / kBlockThreads);
          const unsigned int blk_n =
              static_cast<unsigned int>((n + kBlockThreads - 1) / kBlockThreads);
          DeviceArenaScope scope(ctx.arena());
          double* d_sym = ctx.arena().alloc<double>(nn);
          double* d_q_f64 = ctx.arena().alloc<double>(nn);
          symmetrize_f64_inplace_kernel<<<blk_nn, kBlockThreads, 0, ctx.stream()>>>(
              tk.d_ema, d_sym, n);
          FERMINET_CUDA_LAUNCH_CHECK();
          const int info = blas::syevd_device<double>(
              ctx, ConstDeviceMatrixView<double>(d_sym, n, n, n), tk.d_s_out,
              DeviceMatrixView<double>(d_q_f64, n, n, n));
          if (info != 0) {
            throw std::runtime_error("KFAC multi-GPU eigensolve failed on rank 0: n=" +
                                     std::to_string(n) + ", info=" + std::to_string(info));
          }
          clamp_nonneg_f64_kernel<<<blk_n, kBlockThreads, 0, ctx.stream()>>>(tk.d_s_out, n);
          FERMINET_CUDA_LAUNCH_CHECK();
          cast_vec_kernel<double, T><<<blk_nn, kBlockThreads, 0, ctx.stream()>>>(
              d_q_f64, tk.d_q_out, nn);
          FERMINET_CUDA_LAUNCH_CHECK();
          vec_mean_nonneg_f64_kernel<<<1, kBlockThreads, 0, ctx.stream()>>>(
              tk.d_s_out, n, tk.d_mean_out);
          FERMINET_CUDA_LAUNCH_CHECK();
        }
        return;
      }

      CudaContext& ctx_g = *(*mgpu_ctxs_)[g];
      const int dev_g = ctx_g.device_id();
      ctx_g.bind_device();
      const bool p2p = (use_p2p[g] != 0u);
      if (p2p) {
        FERMINET_CUDA_CHECK(cudaStreamWaitEvent(ctx_g.stream(), leader_ready_ev.get(), 0));
      } else {
        leader_ready_ev.synchronize();
      }
      std::uint8_t* h_base = p2p ? nullptr : mgpu_host_staging_[g].data();

      for (std::size_t k = 0; k < rank_tasks.size(); ++k) {
        const EigTask& tk = tasks[rank_tasks[k]];
        const std::size_t n = tk.n;
        const std::size_t nn = n * n;
        const unsigned int blk_nn =
            static_cast<unsigned int>((nn + kBlockThreads - 1) / kBlockThreads);
        const unsigned int blk_n =
            static_cast<unsigned int>((n + kBlockThreads - 1) / kBlockThreads);

        DeviceArenaScope scope(ctx_g.arena());
        double* d_ema_g = ctx_g.arena().alloc<double>(nn);
        double* d_sym_g = ctx_g.arena().alloc<double>(nn);
        double* d_q_f64_g = ctx_g.arena().alloc<double>(nn);
        double* d_s_g = ctx_g.arena().alloc<double>(n);
        T* d_q_t_g = ctx_g.arena().alloc<T>(nn);
        double* d_mean_g = ctx_g.arena().alloc<double>(1);

        if (p2p) {
          FERMINET_CUDA_CHECK(cudaMemcpyPeerAsync(
              d_ema_g, dev_g, tk.d_ema, leader_dev, nn * sizeof(double), ctx_g.stream()));
        } else {
          FERMINET_CUDA_CHECK(cudaMemcpyAsync(
              d_ema_g, h_base + host_layouts[g][k].ema_off, nn * sizeof(double),
              cudaMemcpyHostToDevice, ctx_g.stream()));
        }

        symmetrize_f64_inplace_kernel<<<blk_nn, kBlockThreads, 0, ctx_g.stream()>>>(
            d_ema_g, d_sym_g, n);
        FERMINET_CUDA_LAUNCH_CHECK();
        const int info = blas::syevd_device<double>(
            ctx_g, ConstDeviceMatrixView<double>(d_sym_g, n, n, n), d_s_g,
            DeviceMatrixView<double>(d_q_f64_g, n, n, n));
        if (info != 0) {
          throw std::runtime_error("KFAC multi-GPU eigensolve failed on rank " +
                                   std::to_string(rank) + ": n=" + std::to_string(n) +
                                   ", info=" + std::to_string(info));
        }
        clamp_nonneg_f64_kernel<<<blk_n, kBlockThreads, 0, ctx_g.stream()>>>(d_s_g, n);
        FERMINET_CUDA_LAUNCH_CHECK();
        cast_vec_kernel<double, T><<<blk_nn, kBlockThreads, 0, ctx_g.stream()>>>(
            d_q_f64_g, d_q_t_g, nn);
        FERMINET_CUDA_LAUNCH_CHECK();
        vec_mean_nonneg_f64_kernel<<<1, kBlockThreads, 0, ctx_g.stream()>>>(
            d_s_g, n, d_mean_g);
        FERMINET_CUDA_LAUNCH_CHECK();

        if (p2p) {
          FERMINET_CUDA_CHECK(cudaMemcpyPeerAsync(
              tk.d_s_out, leader_dev, d_s_g, dev_g, n * sizeof(double), ctx_g.stream()));
          FERMINET_CUDA_CHECK(cudaMemcpyPeerAsync(
              tk.d_q_out, leader_dev, d_q_t_g, dev_g, nn * sizeof(T), ctx_g.stream()));
          FERMINET_CUDA_CHECK(cudaMemcpyPeerAsync(
              tk.d_mean_out, leader_dev, d_mean_g, dev_g, sizeof(double), ctx_g.stream()));
        } else {
          const auto& lay = host_layouts[g][k];
          FERMINET_CUDA_CHECK(cudaMemcpyAsync(
              h_base + lay.s_off, d_s_g, n * sizeof(double), cudaMemcpyDeviceToHost,
              ctx_g.stream()));
          FERMINET_CUDA_CHECK(cudaMemcpyAsync(
              h_base + lay.q_off, d_q_t_g, nn * sizeof(T), cudaMemcpyDeviceToHost,
              ctx_g.stream()));
          FERMINET_CUDA_CHECK(cudaMemcpyAsync(
              h_base + lay.mean_off, d_mean_g, sizeof(double), cudaMemcpyDeviceToHost,
              ctx_g.stream()));
        }
      }

      if (p2p) {
        replica_done_evs[g].record(ctx_g.stream());
      } else {
        ctx_g.synchronize();
      }
    });

    ctx.bind_device();
    for (std::size_t g = 1; g < G; ++g) {
      if (gpu_tasks[g].empty()) continue;
      if (use_p2p[g]) {
        FERMINET_CUDA_CHECK(cudaStreamWaitEvent(ctx.stream(), replica_done_evs[g].get(), 0));
      } else {
        const std::uint8_t* h_base = mgpu_host_staging_[g].data();
        for (std::size_t k = 0; k < gpu_tasks[g].size(); ++k) {
          const EigTask& tk = tasks[gpu_tasks[g][k]];
          const auto& lay = host_layouts[g][k];
          FERMINET_CUDA_CHECK(cudaMemcpyAsync(
              tk.d_s_out, h_base + lay.s_off, tk.n * sizeof(double), cudaMemcpyHostToDevice,
              ctx.stream()));
          FERMINET_CUDA_CHECK(cudaMemcpyAsync(
              tk.d_q_out, h_base + lay.q_off, tk.n * tk.n * sizeof(T), cudaMemcpyHostToDevice,
              ctx.stream()));
          FERMINET_CUDA_CHECK(cudaMemcpyAsync(
              tk.d_mean_out, h_base + lay.mean_off, sizeof(double), cudaMemcpyHostToDevice,
              ctx.stream()));
        }
      }
    }
    if (any_host_staging) {
      ctx.synchronize();
    }
    ++eigenbasis_stats_.multi_gpu_eig_dispatches;
  } else {

  auto fallback_single_f64 = [&](const EigTask& tk) {
    DeviceArenaScope scope(ctx.arena());
    const std::size_t n = tk.n;
    const std::size_t nn = n * n;
    const unsigned int blk_nn = static_cast<unsigned int>((nn + kBlockThreads - 1) / kBlockThreads);
    const unsigned int blk_n = static_cast<unsigned int>((n + kBlockThreads - 1) / kBlockThreads);
    double* d_sym = ctx.arena().alloc<double>(nn);
    double* d_q_f64 = ctx.arena().alloc<double>(nn);
    symmetrize_f64_inplace_kernel<<<blk_nn, kBlockThreads, 0, ctx.stream()>>>(tk.d_ema, d_sym, n);
    FERMINET_CUDA_LAUNCH_CHECK();
    const int info = blas::syevd_device<double>(ctx, ConstDeviceMatrixView<double>(d_sym, n, n, n),
                                                 tk.d_s_out, DeviceMatrixView<double>(d_q_f64, n, n, n));
    if (info != 0) {
      throw std::runtime_error("KFAC eigensolve failed: n=" + std::to_string(n) +
                               ", info=" + std::to_string(info));
    }
    clamp_nonneg_f64_kernel<<<blk_n, kBlockThreads, 0, ctx.stream()>>>(tk.d_s_out, n);
    FERMINET_CUDA_LAUNCH_CHECK();
    cast_vec_kernel<double, T><<<blk_nn, kBlockThreads, 0, ctx.stream()>>>(d_q_f64, tk.d_q_out, nn);
    FERMINET_CUDA_LAUNCH_CHECK();
  };

#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12060)
  if (!groups.empty()) {
    cusolverDnParams_t syev_params = nullptr;
    FERMINET_CUSOLVER_CHECK(cusolverDnCreateParams(&syev_params));
    DeviceArenaScope all_fail_scope(ctx.arena());
    const auto n_solve = tasks.size() - ones;
    int* d_all_fails = ctx.arena().alloc<int>(n_solve);

    for (const auto& grp : groups) {
      const std::size_t n_pad = grp.n_pad;
      const std::size_t nn_pad = n_pad * n_pad;
      // Chunk large batches to bound cuSOLVER scratch memory (~<= 256 MiB):
      const std::size_t max_chunk = (n_pad >= 512) ? 8 : ((n_pad >= 200) ? 64 : 128);
      for (std::size_t off = 0; off < grp.count; off += max_chunk) {
        const std::size_t bsz = std::min(max_chunk, grp.count - off);
        const auto* d_tasks = d_eig_tasks_.data() + grp.start + off;
        DeviceArenaScope scope(ctx.arena());
        int* d_infos = ctx.arena().alloc<int>(bsz);
        double* d_scales = ctx.arena().alloc<double>(bsz);
        compute_eig_scales_batched_f64_kernel
            <<<static_cast<unsigned int>(bsz), kBlockThreads, 0, ctx.stream()>>>(
                d_tasks, bsz, d_scales);
            FERMINET_CUDA_LAUNCH_CHECK();

        const unsigned int blk_nn = static_cast<unsigned int>((nn_pad + kBlockThreads - 1) / kBlockThreads);
        const dim3 grid_nn(blk_nn, static_cast<unsigned int>(bsz));

        // Always eigensolve KFAC covariances in IEEE FP64 (`CUDA_R_64F`) for BOTH `T=double` and
        // `T=float`: real NodusFormer KFAC blocks are ill-conditioned (`cond >> 1e7`), so FP32
        // eigensolves swamp tail eigenvalues and rotate near-degenerate eigenbases. Cast `Q` to
        // `T` only during unpack!
        double* d_A = ctx.arena().alloc<double>(bsz * nn_pad);
        double* d_W = ctx.arena().alloc<double>(bsz * n_pad);
        symmetrize_pack_batched_f64_kernel<<<grid_nn, kBlockThreads, 0, ctx.stream()>>>(
            d_tasks, d_scales, d_A, n_pad, bsz);
        FERMINET_CUDA_LAUNCH_CHECK();

        std::size_t dev_bytes = 0, host_bytes = 0;
        FERMINET_CUSOLVER_CHECK(cusolverDnXsyevBatched_bufferSize(
            ctx.cusolver(), syev_params, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_UPPER,
            static_cast<std::int64_t>(n_pad), CUDA_R_64F, d_A, static_cast<std::int64_t>(n_pad),
            CUDA_R_64F, d_W, CUDA_R_64F, &dev_bytes, &host_bytes,
            static_cast<std::int64_t>(bsz)));
        void* d_work = (dev_bytes > 0) ? ctx.arena().allocate_bytes(dev_bytes) : nullptr;
        std::vector<std::uint8_t> h_work(host_bytes);
        FERMINET_CUSOLVER_CHECK(cusolverDnXsyevBatched(
            ctx.cusolver(), syev_params, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_UPPER,
            static_cast<std::int64_t>(n_pad), CUDA_R_64F, d_A, static_cast<std::int64_t>(n_pad),
            CUDA_R_64F, d_W, CUDA_R_64F, d_work, dev_bytes,
            host_bytes > 0 ? h_work.data() : nullptr, host_bytes, d_infos,
            static_cast<std::int64_t>(bsz)));

        eigenbasis_stats_.batched_matrices += bsz;
        unpack_eig_q_batched_kernel<T>
            <<<grid_nn, kBlockThreads, 0, ctx.stream()>>>(d_A, d_tasks, n_pad, bsz);
            FERMINET_CUDA_LAUNCH_CHECK();
        unpack_eig_s_and_means_batched_kernel
            <<<static_cast<unsigned int>(bsz), kBlockThreads, 0, ctx.stream()>>>(
                d_W, d_scales, d_infos, d_tasks, d_all_fails + (grp.start - ones + off), n_pad, bsz);
            FERMINET_CUDA_LAUNCH_CHECK();
      }
    }
    FERMINET_CUSOLVER_CHECK(cusolverDnDestroyParams(syev_params));

    // One status download across all buckets. Do not retain the shared staging
    // pointer across fallbacks, which may themselves borrow the staging buffer.
    int* h_fails = ctx.staging_ptr<int>(n_solve);
    FERMINET_CUDA_CHECK(cudaMemcpyAsync(h_fails, d_all_fails, n_solve * sizeof(int),
                                        cudaMemcpyDeviceToHost, ctx.stream()));
    ctx.synchronize();
    ++eigenbasis_stats_.status_downloads;
    std::vector<std::size_t> failed;
    for (std::size_t i = 0; i < n_solve; ++i) {
      if (h_fails[i] != 0) failed.push_back(ones + i);
    }
    for (const auto i : failed) fallback_single_f64(tasks[i]);
    eigenbasis_stats_.fallback_matrices += failed.size();
    if (!failed.empty()) {
      compute_kron_eig_means_from_s_kernel<KronSubDesc>
          <<<static_cast<unsigned int>(host_kron_descs_.size()), kBlockThreads, 0, ctx.stream()>>>(
              d_kron_descs_.data(), host_kron_descs_.size(), d_kron_eig_means_.data());
          FERMINET_CUDA_LAUNCH_CHECK();
    }
  }
#else
  // Before CUDA 12.6 there is no XsyevBatched. Optionally solve small
  // factors with FP64 LAPACK, amortizing both stream fences across a batch.
  const bool host_eigh = env_flag_override("FERMINET_EKFAC_HOST_EIGH", false);
  for (const auto& grp : groups) {
    if (!host_eigh || grp.n_pad > 512) {
      for (std::size_t b = 0; b < grp.count; ++b) fallback_single_f64(tasks[grp.start + b]);
      continue;
    }
    const std::size_t stride = grp.n_pad * (grp.n_pad + 1);
    const std::size_t cap = (32u << 20) / (stride * sizeof(double));
    for (std::size_t off = 0; off < grp.count; off += cap) {
      const auto count = std::min(cap, grp.count - off);
      double* h = ctx.staging_ptr<double>(stride * count);
      for (std::size_t b = 0; b < count; ++b) {
        const auto& tk = tasks[grp.start + off + b];
        FERMINET_CUDA_CHECK(cudaMemcpyAsync(h + b * stride, tk.d_ema, tk.n * tk.n * sizeof(double),
                                            cudaMemcpyDeviceToHost, ctx.stream()));
      }
      ctx.synchronize();
      for (std::size_t b = 0; b < count; ++b) {
        const auto& tk = tasks[grp.start + off + b];
        const auto n = tk.n;
        double* a = h + b * stride;
        for (std::size_t i = 0; i < n; ++i) {
          for (std::size_t j = 0; j < i; ++j) {
            a[i * n + j] = a[j * n + i] = 0.5 * (a[i * n + j] + a[j * n + i]);
          }
        }
        const int info = core::linalg::eigh_symmetric(core::ConstMatrixView(a, n, n), a + n * n,
                                                      core::MatrixView<double>(a, n, n));
        if (info != 0) throw std::runtime_error("KFAC LAPACK eigensolve failed, info=" +
                                                std::to_string(info));
      }
      DeviceArenaScope scope(ctx.arena());
      double* d_q = ctx.arena().alloc<double>(grp.n_pad * grp.n_pad);
      for (std::size_t b = 0; b < count; ++b) {
        const auto& tk = tasks[grp.start + off + b];
        const auto n = tk.n;
        const double* a = h + b * stride;
        FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_q, a, n * n * sizeof(double),
                                            cudaMemcpyHostToDevice, ctx.stream()));
        FERMINET_CUDA_CHECK(cudaMemcpyAsync(tk.d_s_out, a + n * n, n * sizeof(double),
                                            cudaMemcpyHostToDevice, ctx.stream()));
        cast_vec_kernel<double, T><<<(n * n + 255) / 256, 256, 0, ctx.stream()>>>(d_q, tk.d_q_out, n * n);
        FERMINET_CUDA_LAUNCH_CHECK();
        clamp_nonneg_f64_kernel<<<(n + 255) / 256, 256, 0, ctx.stream()>>>(tk.d_s_out, n);
        FERMINET_CUDA_LAUNCH_CHECK();
      }
      ctx.synchronize();
    }
  }
  if (!host_kron_descs_.empty()) {
    compute_kron_eig_means_from_s_kernel<KronSubDesc>
        <<<static_cast<unsigned int>(host_kron_descs_.size()), kBlockThreads, 0, ctx.stream()>>>(
            d_kron_descs_.data(), host_kron_descs_.size(), d_kron_eig_means_.data());
        FERMINET_CUDA_LAUNCH_CHECK();
  }
#endif
  }

  eigenbases_ready_ = true;
  ++eigenbasis_stats_.refreshes;
}

template <typename T>
void GpuKfacOptimizer<T>::extract_kfac_diag(CudaContext& ctx, double* d_kfac_diag_out) const {
  assert(eigenbases_ready_);
  if (num_params_ == 0) return;
  FERMINET_CUDA_CHECK(cudaMemsetAsync(d_kfac_diag_out, 0, num_params_ * sizeof(double), ctx.stream()));
  if (d_param_tiles_.empty()) return;
  extract_kfac_diag_tiled_kernel<KronSubDesc, DiagBlockDesc, BlockTileDesc>
      <<<static_cast<unsigned int>(d_param_tiles_.size()), kBlockThreads, 0, ctx.stream()>>>(
          d_kron_descs_.data(), d_diag_descs_.data(), d_kron_eig_means_.data(),
          centered_marginal_mode_, d_param_tiles_.data(), d_param_tiles_.size(), d_kfac_diag_out);
      FERMINET_CUDA_LAUNCH_CHECK();
}

template <typename T>
void GpuKfacOptimizer<T>::compute_pi_damping_cross(CudaContext& ctx,
                                                   const double* d_kfac_diag,
                                                   double identity_weight,
                                                   double* d_m_cross_out,
                                                   bool use_centered_ratios) const {
  assert(eigenbases_ready_);
  if (num_params_ == 0) return;
  const double id_w = std::max(identity_weight, 1.0e-30);
  const unsigned int full_blk =
      static_cast<unsigned int>((num_params_ + kBlockThreads - 1) / kBlockThreads);
  // Diagonal / ScaleShift / uncovered parameters all have `m_pi - kfac_diag == id_w`:
  fill_const_kernel<double><<<full_blk, kBlockThreads, 0, ctx.stream()>>>(d_m_cross_out, num_params_, id_w);
  FERMINET_CUDA_LAUNCH_CHECK();
  if (d_param_tiles_.empty()) return;

  if (!host_kron_descs_.empty()) {
    update_kron_pi_coeffs(ctx, id_w);
  }
  const double* cal_ratios_opt =
      (!centered_marginal_mode_ && use_centered_ratios && !d_cal_ratios_.empty())
          ? d_cal_ratios_.data()
          : nullptr;
  compute_m_cross_tiled_kernel<KronSubDesc, DiagBlockDesc, BlockTileDesc>
      <<<static_cast<unsigned int>(d_param_tiles_.size()), kBlockThreads, 0, ctx.stream()>>>(
          d_kron_descs_.data(), d_diag_descs_.data(), d_kron_pi_coeffs_.data(),
          d_param_tiles_.data(), d_param_tiles_.size(), d_kfac_diag, id_w, cal_ratios_opt,
          centered_marginal_mode_, d_m_cross_out);
      FERMINET_CUDA_LAUNCH_CHECK();
}

template <typename T>
void GpuKfacOptimizer<T>::calibrate_ekfac_diag(CudaContext& ctx,
                                               const double* d_ekfac_hat,
                                               const double* d_kfac_diag,
                                               ferminet::opt::EkfacMode mode,
                                               double* d_calibrated_out,
                                               double shrink_tau) const {
  if (num_params_ == 0) return;
  if (mode == ferminet::opt::EkfacMode::Raw) {
    if (d_calibrated_out != d_ekfac_hat) {
      FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_calibrated_out, d_ekfac_hat,
                                          num_params_ * sizeof(double), cudaMemcpyDeviceToDevice,
                                          ctx.stream()));
    }
    return;
  }
  const unsigned int full_blk =
      static_cast<unsigned int>((num_params_ + kBlockThreads - 1) / kBlockThreads);
  if (mode == ferminet::opt::EkfacMode::FloorKfac) {
    calibrate_ekfac_floor_f64_kernel<<<full_blk, kBlockThreads, 0, ctx.stream()>>>(
        d_ekfac_hat, d_kfac_diag, d_calibrated_out, num_params_);
    FERMINET_CUDA_LAUNCH_CHECK();
    return;
  }

  const bool centered_shrink = (mode == ferminet::opt::EkfacMode::CenteredShrink);
  const double tau = std::clamp(shrink_tau, 0.0, 1.0);
  // Initialize uncovered params: `ekfac_hat` for `CenteredShrink`, `kfac_diag` for `TraceMatched`.
  const double* d_init_src = centered_shrink ? d_ekfac_hat : d_kfac_diag;
  if (d_calibrated_out != d_init_src) {
    FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_calibrated_out, d_init_src, num_params_ * sizeof(double),
                                        cudaMemcpyDeviceToDevice, ctx.stream()));
  }
  if (d_cal_tiles_.empty() || host_cal_blocks_.empty()) return;

  DeviceArenaScope scope(ctx.arena());
  const std::size_t n_tiles = d_cal_tiles_.size();
  const std::size_t n_blks = host_cal_blocks_.size();
  double* d_tile_partials = ctx.arena().alloc<double>(2 * n_tiles);
  calibrate_ekfac_trace_sum_tiled_kernel<CalBlockDesc, BlockTileDesc>
      <<<static_cast<unsigned int>(n_tiles), kBlockThreads, 0, ctx.stream()>>>(
          d_cal_blocks_.data(), d_cal_tiles_.data(), n_tiles, d_ekfac_hat, d_kfac_diag,
          d_tile_partials);
      FERMINET_CUDA_LAUNCH_CHECK();
  const unsigned int nb_grid = static_cast<unsigned int>((n_blks + kBlockThreads - 1) / kBlockThreads);
  calibrate_ekfac_finalize_ratios_kernel<CalBlockDesc, BlockTileDesc>
      <<<nb_grid, kBlockThreads, 0, ctx.stream()>>>(
          d_cal_blocks_.data(), n_blks, d_cal_tiles_.data(), n_tiles, d_tile_partials,
          centered_shrink, d_cal_ratios_.data());
      FERMINET_CUDA_LAUNCH_CHECK();
  calibrate_ekfac_trace_apply_tiled_kernel<CalBlockDesc, BlockTileDesc>
      <<<static_cast<unsigned int>(n_tiles), kBlockThreads, 0, ctx.stream()>>>(
          d_cal_blocks_.data(), d_cal_tiles_.data(), n_tiles, d_cal_ratios_.data(), d_ekfac_hat,
          d_kfac_diag, centered_shrink, tau, has_centered_diag_, d_calibrated_out);
      FERMINET_CUDA_LAUNCH_CHECK();
}

template <typename T>
void GpuKfacOptimizer<T>::project_2vecs_to_eigenbasis(CudaContext& ctx,
                                                      const T* d_v1_in,
                                                      const T* d_v2_in,
                                                      T* d_u1_out,
                                                      T* d_u2_out) const {
  assert(eigenbases_ready_);
  if (num_params_ == 0) return;
  const bool two = (d_v2_in != nullptr && d_u2_out != nullptr);
  if (d_u1_out != d_v1_in) {
    FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_u1_out, d_v1_in, num_params_ * sizeof(T),
                                        cudaMemcpyDeviceToDevice, ctx.stream()));
  }
  if (two && d_u2_out != d_v2_in) {
    FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_u2_out, d_v2_in, num_params_ * sizeof(T),
                                        cudaMemcpyDeviceToDevice, ctx.stream()));
  }
  if (total_kron_elems_ == 0 || host_kron_descs_.empty()) return;

  DeviceArenaScope scope(ctx.arena());
  const std::size_t nvecs = two ? 2 : 1;
  T* d_V = ctx.arena().alloc<T>(nvecs * total_kron_elems_);
  T* d_tmp = ctx.arena().alloc<T>(nvecs * total_kron_elems_);
  T* d_U = ctx.arena().alloc<T>(nvecs * total_kron_elems_);

  // 1. Pack ALL Kronecker sub-blocks for 1 or 2 vectors in ONE single kernel launch:
  pack_kron_1or2_vecs_tiled_kernel<T, KronSubDesc, BlockTileDesc>
      <<<static_cast<unsigned int>(d_param_tiles_.size()), kBlockThreads, 0, ctx.stream()>>>(
          d_kron_descs_.data(), d_param_tiles_.data(), d_param_tiles_.size(), d_v1_in,
          two ? d_v2_in : nullptr, total_kron_elems_, d_V);
      FERMINET_CUDA_LAUNCH_CHECK();

  auto** d_v_arr = projection_pointers(ctx, d_projection_offsets_, total_kron_elems_,
                                       d_V, d_tmp, d_U, two ? d_U + total_kron_elems_ : nullptr);
  auto** d_t_arr = d_v_arr + nvecs * host_kron_descs_.size();
  auto** d_u_arr = d_t_arr + nvecs * host_kron_descs_.size();

  // 3. Execute grouped batched GEMMs: `tmp = Q_A^T * V`, `U = tmp * Q_G`
  std::size_t grp_off = 0;
  std::size_t q_off = 0;
  for (const auto& grp : kron_shape_groups_) {
    const std::size_t bsz = nvecs * grp.sub_indices.size();
    const T* const* qa = reinterpret_cast<const T* const*>(d_batched_qa_ptrs_.data() + q_off);
    const T* const* qg = reinterpret_cast<const T* const*>(d_batched_qg_ptrs_.data() + q_off);
    if (bsz == 1) {
      const KronSubDesc& sd = host_kron_descs_[grp.sub_indices[0]];
      blas::gemm<T>(ctx, blas::Transpose::kTrans, blas::Transpose::kNoTrans, grp.d_a, grp.d_g,
                    grp.d_a, T(1), sd.d_eig_q_a, grp.d_a, d_V + sd.packed_off, grp.d_g, T(0),
                    d_tmp + sd.packed_off, grp.d_g);
      blas::gemm<T>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kNoTrans, grp.d_a, grp.d_g,
                    grp.d_g, T(1), d_tmp + sd.packed_off, grp.d_g, sd.d_eig_q_g, grp.d_g, T(0),
                    d_U + sd.packed_off, grp.d_g);
    } else {
      cublas_gemm_batched_rowmajor<T>(ctx, blas::Transpose::kTrans, blas::Transpose::kNoTrans,
                                      grp.d_a, grp.d_g, grp.d_a, T(1), qa, grp.d_a,
                                      d_v_arr + grp_off, grp.d_g, T(0), d_t_arr + grp_off, grp.d_g,
                                      bsz);
      cublas_gemm_batched_rowmajor<T>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kNoTrans,
                                      grp.d_a, grp.d_g, grp.d_g, T(1), d_t_arr + grp_off, grp.d_g,
                                      qg, grp.d_g, T(0), d_u_arr + grp_off, grp.d_g, bsz);
    }
    grp_off += bsz;
    q_off += 2 * grp.sub_indices.size();
  }

  // 4. Unpack ALL Kronecker sub-blocks in ONE single kernel launch:
  unpack_kron_1or2_vecs_tiled_kernel<T, KronSubDesc, BlockTileDesc>
      <<<static_cast<unsigned int>(d_param_tiles_.size()), kBlockThreads, 0, ctx.stream()>>>(
          d_kron_descs_.data(), d_param_tiles_.data(), d_param_tiles_.size(), d_U,
          total_kron_elems_, d_u1_out, two ? d_u2_out : nullptr);
      FERMINET_CUDA_LAUNCH_CHECK();
}

template <typename T>
void GpuKfacOptimizer<T>::project_2vecs_to_packed_eigenbasis(CudaContext& ctx,
                                                             const T* d_v1_in,
                                                             const T* d_v2_in,
                                                             T* d_u1_packed_out,
                                                             T* d_u2_packed_out) const {
  assert(eigenbases_ready_);
  if (num_params_ == 0) return;
  const bool two = (d_v2_in != nullptr && d_u2_packed_out != nullptr);
  const std::size_t nnk = host_nonkron_indices_.size();
  if (nnk > 0) {
    const unsigned int nk_blk = static_cast<unsigned int>((nnk + kBlockThreads - 1) / kBlockThreads);
    gather_nonkron_1or2_vecs_kernel<T><<<nk_blk, kBlockThreads, 0, ctx.stream()>>>(
        d_nonkron_indices_.data(), nnk, d_v1_in, two ? d_v2_in : nullptr,
        d_u1_packed_out + total_kron_elems_,
        two ? (d_u2_packed_out + total_kron_elems_) : nullptr);
    FERMINET_CUDA_LAUNCH_CHECK();
  }
  if (total_kron_elems_ == 0 || host_kron_descs_.empty()) return;

  DeviceArenaScope scope(ctx.arena());
  const std::size_t nvecs = two ? 2 : 1;
  T* d_V = ctx.arena().alloc<T>(nvecs * total_kron_elems_);
  T* d_tmp = ctx.arena().alloc<T>(nvecs * total_kron_elems_);

  pack_kron_1or2_vecs_tiled_kernel<T, KronSubDesc, BlockTileDesc>
      <<<static_cast<unsigned int>(d_param_tiles_.size()), kBlockThreads, 0, ctx.stream()>>>(
          d_kron_descs_.data(), d_param_tiles_.data(), d_param_tiles_.size(), d_v1_in,
          two ? d_v2_in : nullptr, total_kron_elems_, d_V);
      FERMINET_CUDA_LAUNCH_CHECK();

  auto** d_v_arr = projection_pointers(ctx, d_projection_offsets_, total_kron_elems_,
                                       d_V, d_tmp, d_u1_packed_out, two ? d_u2_packed_out : nullptr);
  auto** d_t_arr = d_v_arr + nvecs * host_kron_descs_.size();
  auto** d_u_arr = d_t_arr + nvecs * host_kron_descs_.size();

  std::size_t grp_off = 0;
  std::size_t q_off = 0;
  for (const auto& grp : kron_shape_groups_) {
    const std::size_t bsz = nvecs * grp.sub_indices.size();
    const T* const* qa = reinterpret_cast<const T* const*>(d_batched_qa_ptrs_.data() + q_off);
    const T* const* qg = reinterpret_cast<const T* const*>(d_batched_qg_ptrs_.data() + q_off);
    if (bsz == 1) {
      const KronSubDesc& sd = host_kron_descs_[grp.sub_indices[0]];
      blas::gemm<T>(ctx, blas::Transpose::kTrans, blas::Transpose::kNoTrans, grp.d_a, grp.d_g,
                    grp.d_a, T(1), sd.d_eig_q_a, grp.d_a, d_V + sd.packed_off, grp.d_g, T(0),
                    d_tmp + sd.packed_off, grp.d_g);
      blas::gemm<T>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kNoTrans, grp.d_a, grp.d_g,
                    grp.d_g, T(1), d_tmp + sd.packed_off, grp.d_g, sd.d_eig_q_g, grp.d_g, T(0),
                    d_u1_packed_out + sd.packed_off, grp.d_g);
    } else {
      cublas_gemm_batched_rowmajor<T>(ctx, blas::Transpose::kTrans, blas::Transpose::kNoTrans,
                                      grp.d_a, grp.d_g, grp.d_a, T(1), qa, grp.d_a,
                                      d_v_arr + grp_off, grp.d_g, T(0), d_t_arr + grp_off, grp.d_g,
                                      bsz);
      cublas_gemm_batched_rowmajor<T>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kNoTrans,
                                      grp.d_a, grp.d_g, grp.d_g, T(1), d_t_arr + grp_off, grp.d_g,
                                      qg, grp.d_g, T(0), d_u_arr + grp_off, grp.d_g, bsz);
    }
    grp_off += bsz;
    q_off += 2 * grp.sub_indices.size();
  }
}

template <typename T>
void GpuKfacOptimizer<T>::project_to_eigenbasis(CudaContext& ctx,
                                                const T* d_v_in,
                                                T* d_u_out) const {
  project_2vecs_to_eigenbasis(ctx, d_v_in, nullptr, d_u_out, nullptr);
}

template <typename T>
void GpuKfacOptimizer<T>::project_batch_to_eigenbasis(CudaContext& ctx,
                                                      ConstDeviceMatrixView<T> d_O_in,
                                                      DeviceMatrixView<T> d_U_out) const {
  assert(eigenbases_ready_);
  const std::size_t M = d_O_in.rows();
  if (M == 0 || num_params_ == 0) return;

  if (d_U_out.data() != d_O_in.data()) {
    const unsigned int x_blk =
        static_cast<unsigned int>((num_params_ + kBlockThreads - 1) / kBlockThreads);
    const dim3 grid(x_blk, static_cast<unsigned int>(M));
    copy_matrix_kernel<T><<<grid, kBlockThreads, 0, ctx.stream()>>>(d_O_in, d_U_out);
    FERMINET_CUDA_LAUNCH_CHECK();
  }
  if (host_kron_descs_.empty()) return;

  // AMG 3D layout `[d_a, M, d_g]`:
  //   1) `tmp = Q_A^T * V_amg` (`[d_a, M*d_g] = [d_a, d_a] * [d_a, M*d_g]`) — 1 single large GEMM!
  //   2) `U_amg = tmp * Q_G`   (`[d_a*M, d_g] = [d_a*M, d_g] * [d_g, d_g]`) — 1 single large GEMM!
  // Small same-shape groups (e.g. `QmcBlockedDense` atoms) run as batched GEMMs in 1 launch.
  std::size_t q_off = 0;
  for (const auto& grp : kron_shape_groups_) {
    const std::size_t bsz = grp.sub_indices.size();
    const std::size_t sub_tot = grp.d_a * grp.d_g;
    if (sub_tot == 0) {
      q_off += 2 * bsz;
      continue;
    }
    const std::size_t grp_bytes = bsz * M * sub_tot * sizeof(T);
    if (bsz > 1 && grp_bytes <= (64ULL << 20)) {
      DeviceArenaScope scope(ctx.arena());
      T* d_V = ctx.arena().alloc<T>(bsz * M * sub_tot);
      T* d_tmp = ctx.arena().alloc<T>(bsz * M * sub_tot);
      const std::size_t idx_bytes = ((bsz * sizeof(std::uint32_t) + 15) / 16) * 16;
      const std::size_t ptr_bytes = ((bsz * sizeof(T*) + 15) / 16) * 16;
      auto* h_buf = ctx.staging_ptr<std::uint8_t>(idx_bytes + 2 * ptr_bytes);
      auto* d_buf = ctx.arena().alloc<std::uint8_t>(idx_bytes + 2 * ptr_bytes);
      auto* h_si = reinterpret_cast<std::uint32_t*>(h_buf);
      auto** h_v_arr = reinterpret_cast<T**>(h_buf + idx_bytes);
      auto** h_t_arr = reinterpret_cast<T**>(h_buf + idx_bytes + ptr_bytes);
      for (std::size_t bi = 0; bi < bsz; ++bi) {
        h_si[bi] = static_cast<std::uint32_t>(grp.sub_indices[bi]);
        h_v_arr[bi] = d_V + bi * (M * sub_tot);
        h_t_arr[bi] = d_tmp + bi * (M * sub_tot);
      }
      FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_buf, h_buf, idx_bytes + 2 * ptr_bytes,
                                          cudaMemcpyHostToDevice, ctx.stream()));
      ctx.synchronize();
      const auto* d_si = reinterpret_cast<const std::uint32_t*>(d_buf);
      auto* const* d_v_arr = reinterpret_cast<T* const*>(d_buf + idx_bytes);
      auto* const* d_t_arr = reinterpret_cast<T* const*>(d_buf + idx_bytes + ptr_bytes);
      const T* const* qa = reinterpret_cast<const T* const*>(d_batched_qa_ptrs_.data() + q_off);
      const T* const* qg = reinterpret_cast<const T* const*>(d_batched_qg_ptrs_.data() + q_off);

      const unsigned int x_blk =
          static_cast<unsigned int>((bsz * sub_tot + kBlockThreads - 1) / kBlockThreads);
      const dim3 grid(x_blk, static_cast<unsigned int>(M));
      pack_kron_group_amg_batch_kernel<T, KronSubDesc><<<grid, kBlockThreads, 0, ctx.stream()>>>(
          d_O_in, d_kron_descs_.data(), d_si, bsz, grp.d_a, grp.d_g, d_V);
      FERMINET_CUDA_LAUNCH_CHECK();
      cublas_gemm_batched_rowmajor<T>(ctx, blas::Transpose::kTrans, blas::Transpose::kNoTrans,
                                      grp.d_a, M * grp.d_g, grp.d_a, T(1), qa, grp.d_a, d_v_arr,
                                      M * grp.d_g, T(0), d_t_arr, M * grp.d_g, bsz);
      cublas_gemm_batched_rowmajor<T>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kNoTrans,
                                      grp.d_a * M, grp.d_g, grp.d_g, T(1), d_t_arr, grp.d_g, qg,
                                      grp.d_g, T(0), d_v_arr, grp.d_g, bsz);
      unpack_kron_group_amg_batch_kernel<T, KronSubDesc><<<grid, kBlockThreads, 0, ctx.stream()>>>(
          d_V, M, d_kron_descs_.data(), d_si, bsz, grp.d_a, grp.d_g, d_U_out);
      FERMINET_CUDA_LAUNCH_CHECK();
    } else {
      for (std::size_t si : grp.sub_indices) {
        const KronSubDesc& sd = host_kron_descs_[si];
        DeviceArenaScope scope(ctx.arena());
        T* d_V = ctx.arena().alloc<T>(M * sub_tot);
        T* d_tmp = ctx.arena().alloc<T>(M * sub_tot);
        const unsigned int x_blk =
            static_cast<unsigned int>((sub_tot + kBlockThreads - 1) / kBlockThreads);
        const dim3 grid(x_blk, static_cast<unsigned int>(M));
        pack_kron_amg_batch_kernel<T, KronSubDesc>
            <<<grid, kBlockThreads, 0, ctx.stream()>>>(d_O_in, sd, d_V);
            FERMINET_CUDA_LAUNCH_CHECK();
        kron_amg_gemm_pair<T>(ctx, sd.d_a, sd.d_g, M, sd.d_eig_q_a, sd.d_eig_q_g, d_V, d_tmp);
        unpack_kron_amg_batch_kernel<T, KronSubDesc>
            <<<grid, kBlockThreads, 0, ctx.stream()>>>(d_V, M, sd, d_U_out);
            FERMINET_CUDA_LAUNCH_CHECK();
      }
    }
    q_off += 2 * bsz;
  }
}

template <typename T>
void GpuKfacOptimizer<T>::lift_from_packed_eigenbasis(CudaContext& ctx,
                                                      const T* d_u_kron_packed,
                                                      T* d_v_global_out) const {
  assert(eigenbases_ready_);
  if (total_kron_elems_ == 0 || host_kron_descs_.empty()) return;

  DeviceArenaScope scope(ctx.arena());
  T* d_tmp = ctx.arena().alloc<T>(total_kron_elems_);
  T* d_V = ctx.arena().alloc<T>(total_kron_elems_);

  auto** d_u_arr = projection_pointers(ctx, d_projection_offsets_, total_kron_elems_,
                                       d_u_kron_packed, d_tmp, d_V);
  auto** d_t_arr = d_u_arr + host_kron_descs_.size();
  auto** d_v_arr = d_t_arr + host_kron_descs_.size();

  std::size_t grp_off = 0;
  std::size_t q_off = 0;
  for (const auto& grp : kron_shape_groups_) {
    const std::size_t bsz = grp.sub_indices.size();
    const T* const* qa = reinterpret_cast<const T* const*>(d_batched_qa_ptrs_.data() + q_off);
    const T* const* qg = reinterpret_cast<const T* const*>(d_batched_qg_ptrs_.data() + q_off);
    if (bsz == 1) {
      const KronSubDesc& sd = host_kron_descs_[grp.sub_indices[0]];
      blas::gemm<T>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kNoTrans, grp.d_a, grp.d_g,
                    grp.d_a, T(1), sd.d_eig_q_a, grp.d_a, d_u_kron_packed + sd.packed_off, grp.d_g,
                    T(0), d_tmp + sd.packed_off, grp.d_g);
      blas::gemm<T>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kTrans, grp.d_a, grp.d_g,
                    grp.d_g, T(1), d_tmp + sd.packed_off, grp.d_g, sd.d_eig_q_g, grp.d_g, T(0),
                    d_V + sd.packed_off, grp.d_g);
    } else {
      cublas_gemm_batched_rowmajor<T>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kNoTrans,
                                      grp.d_a, grp.d_g, grp.d_a, T(1), qa, grp.d_a,
                                      d_u_arr + grp_off, grp.d_g, T(0), d_t_arr + grp_off, grp.d_g,
                                      bsz);
      cublas_gemm_batched_rowmajor<T>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kTrans,
                                      grp.d_a, grp.d_g, grp.d_g, T(1), d_t_arr + grp_off, grp.d_g,
                                      qg, grp.d_g, T(0), d_v_arr + grp_off, grp.d_g, bsz);
    }
    grp_off += bsz;
    q_off += 2 * bsz;
  }

  unpack_kron_1or2_vecs_tiled_kernel<T, KronSubDesc, BlockTileDesc>
      <<<static_cast<unsigned int>(d_param_tiles_.size()), kBlockThreads, 0, ctx.stream()>>>(
          d_kron_descs_.data(), d_param_tiles_.data(), d_param_tiles_.size(), d_V,
          total_kron_elems_, d_v_global_out, nullptr);
      FERMINET_CUDA_LAUNCH_CHECK();
}

template <typename T>
void GpuKfacOptimizer<T>::lift_from_eigenbasis(CudaContext& ctx,
                                               const T* d_u_in,
                                               T* d_v_out) const {
  assert(eigenbases_ready_);
  if (num_params_ == 0) return;
  if (d_v_out != d_u_in) {
    FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_v_out, d_u_in, num_params_ * sizeof(T),
                                        cudaMemcpyDeviceToDevice, ctx.stream()));
  }
  if (total_kron_elems_ == 0 || host_kron_descs_.empty()) return;

  DeviceArenaScope scope(ctx.arena());
  T* d_U = ctx.arena().alloc<T>(total_kron_elems_);
  T* d_tmp = ctx.arena().alloc<T>(total_kron_elems_);
  T* d_V = ctx.arena().alloc<T>(total_kron_elems_);

  pack_kron_1or2_vecs_tiled_kernel<T, KronSubDesc, BlockTileDesc>
      <<<static_cast<unsigned int>(d_param_tiles_.size()), kBlockThreads, 0, ctx.stream()>>>(
          d_kron_descs_.data(), d_param_tiles_.data(), d_param_tiles_.size(), d_u_in, nullptr,
          total_kron_elems_, d_U);
      FERMINET_CUDA_LAUNCH_CHECK();

  auto** d_u_arr = projection_pointers(ctx, d_projection_offsets_, total_kron_elems_,
                                       d_U, d_tmp, d_V);
  auto** d_t_arr = d_u_arr + host_kron_descs_.size();
  auto** d_v_arr = d_t_arr + host_kron_descs_.size();

  // Execute grouped batched GEMMs: `tmp = Q_A * U`, `V = tmp * Q_G^T`
  std::size_t grp_off = 0;
  std::size_t q_off = 0;
  for (const auto& grp : kron_shape_groups_) {
    const std::size_t bsz = grp.sub_indices.size();
    const T* const* qa = reinterpret_cast<const T* const*>(d_batched_qa_ptrs_.data() + q_off);
    const T* const* qg = reinterpret_cast<const T* const*>(d_batched_qg_ptrs_.data() + q_off);
    if (bsz == 1) {
      const KronSubDesc& sd = host_kron_descs_[grp.sub_indices[0]];
      blas::gemm<T>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kNoTrans, grp.d_a, grp.d_g,
                    grp.d_a, T(1), sd.d_eig_q_a, grp.d_a, d_U + sd.packed_off, grp.d_g, T(0),
                    d_tmp + sd.packed_off, grp.d_g);
      blas::gemm<T>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kTrans, grp.d_a, grp.d_g,
                    grp.d_g, T(1), d_tmp + sd.packed_off, grp.d_g, sd.d_eig_q_g, grp.d_g, T(0),
                    d_V + sd.packed_off, grp.d_g);
    } else {
      cublas_gemm_batched_rowmajor<T>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kNoTrans,
                                      grp.d_a, grp.d_g, grp.d_a, T(1), qa, grp.d_a,
                                      d_u_arr + grp_off, grp.d_g, T(0), d_t_arr + grp_off, grp.d_g,
                                      bsz);
      cublas_gemm_batched_rowmajor<T>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kTrans,
                                      grp.d_a, grp.d_g, grp.d_g, T(1), d_t_arr + grp_off, grp.d_g,
                                      qg, grp.d_g, T(0), d_v_arr + grp_off, grp.d_g, bsz);
    }
    grp_off += bsz;
    q_off += 2 * bsz;
  }

  unpack_kron_1or2_vecs_tiled_kernel<T, KronSubDesc, BlockTileDesc>
      <<<static_cast<unsigned int>(d_param_tiles_.size()), kBlockThreads, 0, ctx.stream()>>>(
          d_kron_descs_.data(), d_param_tiles_.data(), d_param_tiles_.size(), d_V,
          total_kron_elems_, d_v_out, nullptr);
      FERMINET_CUDA_LAUNCH_CHECK();
}

template <typename T>
void GpuKfacOptimizer<T>::flip_eigenbasis_signs_for_test(CudaContext& ctx,
                                                         std::size_t block_idx,
                                                         std::uint64_t seed) {
  if (!eigenbases_ready_ || block_idx >= states_.size()) return;
  core::PCG64 rng(seed);
  for (auto& sk : states_[block_idx].kron) {
    if (sk.d_a > 0) {
      std::vector<T> sa(sk.d_a);
      for (std::size_t c = 0; c < sk.d_a; ++c) sa[c] = (rng.next_u64() & 1ULL) ? T(1) : T(-1);
      DeviceBuffer<T> d_sa;
      d_sa.upload(sa.data(), sk.d_a, ctx.stream());
      const unsigned int blk = static_cast<unsigned int>((sk.d_a * sk.d_a + kBlockThreads - 1) / kBlockThreads);
      flip_matrix_col_signs_kernel<T><<<blk, kBlockThreads, 0, ctx.stream()>>>(sk.d_eig_q_a.data(), sk.d_a, d_sa.data());
      FERMINET_CUDA_LAUNCH_CHECK();
    }
    if (sk.d_g > 0) {
      std::vector<T> sg(sk.d_g);
      for (std::size_t c = 0; c < sk.d_g; ++c) sg[c] = (rng.next_u64() & 1ULL) ? T(1) : T(-1);
      DeviceBuffer<T> d_sg;
      d_sg.upload(sg.data(), sk.d_g, ctx.stream());
      const unsigned int blk = static_cast<unsigned int>((sk.d_g * sk.d_g + kBlockThreads - 1) / kBlockThreads);
      flip_matrix_col_signs_kernel<T><<<blk, kBlockThreads, 0, ctx.stream()>>>(sk.d_eig_q_g.data(), sk.d_g, d_sg.data());
      FERMINET_CUDA_LAUNCH_CHECK();
    }
  }
  ctx.synchronize();
}

template <typename T>
void GpuKfacOptimizer<T>::update_ema_from_centered_scores(CudaContext& ctx,
                                                          ConstDeviceMatrixView<T> d_O_sub_r_x_p,
                                                          double cov_ema_decay) {
  if (!initialized_) {
    init(ctx, blocks_, num_params_);
  }
  const std::size_t r = d_O_sub_r_x_p.rows();
  if (d_O_sub_r_x_p.cols() != num_params_) {
    throw std::invalid_argument("GpuKfacOptimizer::update_ema_from_centered_scores: num_params mismatch");
  }
  if (r == 0) return;

  const double inv_r = 1.0 / static_cast<double>(r);
  const double inv_sqrt_rm1 =
      1.0 / std::sqrt(static_cast<double>(std::max<std::size_t>(r > 1 ? (r - 1) : 1, 1)));
  const T inv_sqrt_t = static_cast<T>(inv_sqrt_rm1);

  std::size_t max_blk_elems = 0;
  std::size_t total_a_elems = 0;
  std::size_t total_g_elems = 0;
  std::size_t total_diag_elems = 0;

  struct CkParent {
    std::size_t block_idx = 0;
    std::size_t sub0 = 0;
    std::size_t n_sub = 0;
    std::size_t d_a = 0;
    std::size_t d_g = 0;
    std::size_t a_off = 0;
    std::size_t g_off = 0;
  };
  std::vector<CkParent> parents;
  {
    std::size_t si = 0;
    while (si < host_kron_descs_.size()) {
      std::size_t sj = si + 1;
      while (sj < host_kron_descs_.size() &&
             host_kron_descs_[sj].block_idx == host_kron_descs_[si].block_idx &&
             host_kron_descs_[sj].d_a == host_kron_descs_[si].d_a &&
             host_kron_descs_[sj].d_g == host_kron_descs_[si].d_g) {
        ++sj;
      }
      const std::size_t n_sub = sj - si;
      const std::size_t d_a = host_kron_descs_[si].d_a;
      const std::size_t d_g = host_kron_descs_[si].d_g;
      parents.push_back(CkParent{host_kron_descs_[si].block_idx, si, n_sub, d_a, d_g,
                                 total_a_elems, total_g_elems});
      max_blk_elems = std::max(max_blk_elems, n_sub * d_a * d_g);
      total_a_elems += n_sub * d_a * d_a;
      total_g_elems += n_sub * d_g * d_g;
      si = sj;
    }
  }
  std::vector<std::size_t> diag_offs(host_diag_descs_.size(), 0);
  for (std::size_t di = 0; di < host_diag_descs_.size(); ++di) {
    diag_offs[di] = total_diag_elems;
    total_diag_elems += host_diag_descs_[di].len;
  }

  DeviceArenaScope scope(ctx.arena());
  T* d_V_buf = (max_blk_elems > 0) ? ctx.arena().alloc<T>(r * max_blk_elems) : nullptr;
  T* d_ca_all = (total_a_elems > 0) ? ctx.arena().alloc<T>(total_a_elems) : nullptr;
  T* d_cg_all = (total_g_elems > 0) ? ctx.arena().alloc<T>(total_g_elems) : nullptr;
  T* d_diag_all = (total_diag_elems > 0) ? ctx.arena().alloc<T>(total_diag_elems) : nullptr;

  std::vector<GpuKfacBlockInput<T>> ck_inputs(states_.size());
  for (const auto& p : parents) {
    const std::size_t tot_blk = p.n_sub * p.d_a * p.d_g;
    const unsigned int blk_ctas =
        static_cast<unsigned int>((tot_blk + kBlockThreads - 1) / kBlockThreads);
    center_scale_pack_kron_amg_kernel<T, KronSubDesc><<<blk_ctas, kBlockThreads, 0, ctx.stream()>>>(
        d_O_sub_r_x_p, d_kron_descs_.data(), p.sub0, p.n_sub, p.d_a, p.d_g, inv_r, inv_sqrt_t,
        d_V_buf);
    FERMINET_CUDA_LAUNCH_CHECK();
    for (std::size_t s = 0; s < p.n_sub; ++s) {
      const T* d_Vs = d_V_buf + s * (r * p.d_a * p.d_g);
      T* d_ca = d_ca_all + p.a_off + s * (p.d_a * p.d_a);
      T* d_cg = d_cg_all + p.g_off + s * (p.d_g * p.d_g);
      blas::gemm<T>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kTrans, p.d_a, p.d_a,
                    r * p.d_g, T(1), d_Vs, r * p.d_g, d_Vs, r * p.d_g, T(0), d_ca, p.d_a);
      blas::gemm<T>(ctx, blas::Transpose::kTrans, blas::Transpose::kNoTrans, p.d_g, p.d_g,
                    p.d_a * r, T(1), d_Vs, p.d_g, d_Vs, p.d_g, T(0), d_cg, p.d_g);
    }
    ck_inputs[p.block_idx].d_A = d_ca_all + p.a_off;
    ck_inputs[p.block_idx].d_G = d_cg_all + p.g_off;
    ck_inputs[p.block_idx].batch_scale = 1.0;
  }
  for (std::size_t di = 0; di < host_diag_descs_.size(); ++di) {
    const auto& dd = host_diag_descs_[di];
    T* d_out = d_diag_all + diag_offs[di];
    const unsigned int d_blk =
        static_cast<unsigned int>((dd.len + kBlockThreads - 1) / kBlockThreads);
    centered_diag_sq_from_osub_kernel<T, DiagBlockDesc><<<d_blk, kBlockThreads, 0, ctx.stream()>>>(
        d_O_sub_r_x_p, d_diag_descs_.data(), di, inv_r, inv_sqrt_rm1, d_out);
    FERMINET_CUDA_LAUNCH_CHECK();
    ck_inputs[dd.block_idx].d_diag = d_out;
    ck_inputs[dd.block_idx].batch_scale = 1.0;
  }

  update_ema(ctx, ck_inputs, cov_ema_decay);
}

namespace {

__global__ void scale_f64_span_kernel(double* __restrict__ buf,
                                      std::size_t count,
                                      double scale) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < count) {
    buf[idx] *= scale;
  }
}

__global__ void diag_det_cols_scale_f64_kernel(std::size_t rows,
                                               std::size_t K_det,
                                               std::size_t cols_per_det,
                                               const double* __restrict__ det_scales,
                                               double* __restrict__ diag_buf) {
  const std::size_t cols = K_det * cols_per_det;
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= rows * cols) return;
  const std::size_t col = idx % cols;
  const std::size_t k = col / cols_per_det;
  diag_buf[idx] *= det_scales[k];
}

__global__ void kron_g_trace_ratio_kernel(const double* __restrict__ g_mat,
                                          std::size_t dg,
                                          std::size_t cols_per_det,
                                          const double* __restrict__ det_inv_c,
                                          double* __restrict__ tr_out2) {
  const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= dg) return;
  const double g_ii = g_mat[i * dg + i];
  if (isfinite(g_ii) && g_ii > 0.0) {
    const double d = det_inv_c[i / cols_per_det];
    atomicAdd(&tr_out2[0], g_ii);
    atomicAdd(&tr_out2[1], g_ii * d * d);
  }
}

__global__ void kron_g_congruent_scale_kernel(double* __restrict__ g_mat,
                                              std::size_t dg,
                                              std::size_t cols_per_det,
                                              const double* __restrict__ det_inv_c) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= dg * dg) return;
  const std::size_t i = idx / dg;
  const std::size_t j = idx % dg;
  g_mat[idx] *= det_inv_c[i / cols_per_det] * det_inv_c[j / cols_per_det];
}

}  // namespace

void scale_f64_span_cuda(CudaContext& ctx, double* d_buf, std::size_t count, double scale) {
  if (d_buf == nullptr || count == 0 || scale == 1.0) return;
  scale_f64_span_kernel<<<static_cast<unsigned int>((count + kBlockThreads - 1) / kBlockThreads),
                          kBlockThreads, 0, ctx.stream()>>>(d_buf, count, scale);
  FERMINET_CUDA_LAUNCH_CHECK();
}

template <typename T>
void GpuKfacOptimizer<T>::rescale_diag_block_det_cols(CudaContext& ctx,
                                                      std::size_t block_idx,
                                                      std::size_t rows,
                                                      std::size_t K,
                                                      std::size_t cols_per_det,
                                                      const double* h_det_inv_c2) {
  if (!initialized_ || block_idx >= states_.size() || rows == 0 || K == 0 ||
      cols_per_det == 0 || h_det_inv_c2 == nullptr) {
    return;
  }
  BlockStateGpu& st = states_[block_idx];
  const std::size_t total = rows * K * cols_per_det;
  if (st.d_ema_diag.size() != total) return;
  DeviceArenaScope scope(ctx.arena());
  double* d_sc = ctx.arena().alloc<double>(K);
  FERMINET_CUDA_CHECK(
      cudaMemcpyAsync(d_sc, h_det_inv_c2, K * sizeof(double), cudaMemcpyHostToDevice, ctx.stream()));
  diag_det_cols_scale_f64_kernel
      <<<static_cast<unsigned int>((total + kBlockThreads - 1) / kBlockThreads), kBlockThreads, 0,
         ctx.stream()>>>(rows, K, cols_per_det, d_sc, st.d_ema_diag.data());
      FERMINET_CUDA_LAUNCH_CHECK();
  inverses_ready_ = false;
}

template <typename T>
double GpuKfacOptimizer<T>::rescale_kron_g_det_cols(CudaContext& ctx,
                                                    std::size_t block_idx,
                                                    std::size_t K,
                                                    std::size_t cols_per_det,
                                                    const double* h_det_inv_c,
                                                    bool invalidate_eig) {
  if (!initialized_ || block_idx >= states_.size() || K == 0 || cols_per_det == 0 ||
      h_det_inv_c == nullptr) {
    return 1.0;
  }
  BlockStateGpu& st = states_[block_idx];
  if (st.kron.empty()) return 1.0;
  SubKroneckerGpu& sk = st.kron[0];
  const std::size_t dg = K * cols_per_det;
  if (sk.d_g != dg || sk.d_ema_g.size() < dg * dg) return 1.0;

  DeviceArenaScope scope(ctx.arena());
  double* d_inv_c = ctx.arena().alloc<double>(K);
  double* d_tr = ctx.arena().alloc<double>(2);
  FERMINET_CUDA_CHECK(
      cudaMemcpyAsync(d_inv_c, h_det_inv_c, K * sizeof(double), cudaMemcpyHostToDevice, ctx.stream()));
  FERMINET_CUDA_CHECK(cudaMemsetAsync(d_tr, 0, 2 * sizeof(double), ctx.stream()));
  kron_g_trace_ratio_kernel
      <<<static_cast<unsigned int>((dg + kBlockThreads - 1) / kBlockThreads), kBlockThreads, 0,
         ctx.stream()>>>(sk.d_ema_g.data(), dg, cols_per_det, d_inv_c, d_tr);
      FERMINET_CUDA_LAUNCH_CHECK();
  const std::size_t total = dg * dg;
  kron_g_congruent_scale_kernel
      <<<static_cast<unsigned int>((total + kBlockThreads - 1) / kBlockThreads), kBlockThreads, 0,
         ctx.stream()>>>(sk.d_ema_g.data(), dg, cols_per_det, d_inv_c);
      FERMINET_CUDA_LAUNCH_CHECK();
  double h_tr[2] = {0.0, 0.0};
  FERMINET_CUDA_CHECK(
      cudaMemcpyAsync(h_tr, d_tr, 2 * sizeof(double), cudaMemcpyDeviceToHost, ctx.stream()));
  ctx.synchronize();
  inverses_ready_ = false;
  if (invalidate_eig) eigenbases_ready_ = false;
  if (h_tr[0] > 1.0e-300) {
    const double ratio = h_tr[1] / h_tr[0];
    if (std::isfinite(ratio) && ratio > 0.0) return ratio;
  }
  return 1.0;
}

template <typename T>
void GpuKfacOptimizer<T>::rescale_kron_block_scalars(CudaContext& ctx,
                                                     std::size_t block_idx,
                                                     double scale_a,
                                                     double scale_g,
                                                     bool invalidate_eig) {
  if (!initialized_ || block_idx >= states_.size()) return;
  BlockStateGpu& st = states_[block_idx];
  if (st.kron.empty()) return;
  SubKroneckerGpu& sk = st.kron[0];
  if (sk.d_a > 0 && sk.d_ema_a.size() >= sk.d_a * sk.d_a && scale_a != 1.0) {
    scale_f64_span_cuda(ctx, sk.d_ema_a.data(), sk.d_a * sk.d_a, scale_a);
    inverses_ready_ = false;
    if (invalidate_eig) eigenbases_ready_ = false;
  }
  if (sk.d_g > 0 && sk.d_ema_g.size() >= sk.d_g * sk.d_g && scale_g != 1.0) {
    scale_f64_span_cuda(ctx, sk.d_ema_g.data(), sk.d_g * sk.d_g, scale_g);
    inverses_ready_ = false;
    if (invalidate_eig) eigenbases_ready_ = false;
  }
}

template <typename T>
std::vector<double> GpuKfacOptimizer<T>::download_block_ema_diag(CudaContext& ctx,
                                                                 std::size_t block_idx) const {
  if (!initialized_ || block_idx >= states_.size()) return {};
  const auto& buf = states_[block_idx].d_ema_diag;
  if (buf.empty()) return {};
  std::vector<double> out(buf.size());
  buf.download(out.data(), out.size(), ctx.stream());
  ctx.synchronize();
  return out;
}

template <typename T>
std::vector<double> GpuKfacOptimizer<T>::download_block_ema_a(CudaContext& ctx,
                                                              std::size_t block_idx,
                                                              std::size_t sub_idx) const {
  if (!initialized_ || block_idx >= states_.size() || sub_idx >= states_[block_idx].kron.size()) {
    return {};
  }
  const auto& buf = states_[block_idx].kron[sub_idx].d_ema_a;
  if (buf.empty()) return {};
  std::vector<double> out(buf.size());
  buf.download(out.data(), out.size(), ctx.stream());
  ctx.synchronize();
  return out;
}

template <typename T>
std::vector<double> GpuKfacOptimizer<T>::download_block_ema_g(CudaContext& ctx,
                                                              std::size_t block_idx,
                                                              std::size_t sub_idx) const {
  if (!initialized_ || block_idx >= states_.size() || sub_idx >= states_[block_idx].kron.size()) {
    return {};
  }
  const auto& buf = states_[block_idx].kron[sub_idx].d_ema_g;
  if (buf.empty()) return {};
  std::vector<double> out(buf.size());
  buf.download(out.data(), out.size(), ctx.stream());
  ctx.synchronize();
  return out;
}

template <typename T>
std::vector<double> GpuKfacOptimizer<T>::download_block_eig_s_a(CudaContext& ctx,
                                                                std::size_t block_idx,
                                                                std::size_t sub_idx) const {
  if (!initialized_ || block_idx >= states_.size() || sub_idx >= states_[block_idx].kron.size()) {
    return {};
  }
  const auto& buf = states_[block_idx].kron[sub_idx].d_eig_s_a;
  if (buf.empty()) return {};
  ctx.bind_device();
  std::vector<double> out(buf.size());
  buf.download(out.data(), out.size(), ctx.stream());
  ctx.synchronize();
  return out;
}

template <typename T>
std::vector<double> GpuKfacOptimizer<T>::download_block_eig_s_g(CudaContext& ctx,
                                                                std::size_t block_idx,
                                                                std::size_t sub_idx) const {
  if (!initialized_ || block_idx >= states_.size() || sub_idx >= states_[block_idx].kron.size()) {
    return {};
  }
  const auto& buf = states_[block_idx].kron[sub_idx].d_eig_s_g;
  if (buf.empty()) return {};
  ctx.bind_device();
  std::vector<double> out(buf.size());
  buf.download(out.data(), out.size(), ctx.stream());
  ctx.synchronize();
  return out;
}

template <typename T>
std::vector<T> GpuKfacOptimizer<T>::download_block_eig_q_a(CudaContext& ctx,
                                                           std::size_t block_idx,
                                                           std::size_t sub_idx) const {
  if (!initialized_ || block_idx >= states_.size() || sub_idx >= states_[block_idx].kron.size()) {
    return {};
  }
  const auto& buf = states_[block_idx].kron[sub_idx].d_eig_q_a;
  if (buf.empty()) return {};
  ctx.bind_device();
  std::vector<T> out(buf.size());
  buf.download(out.data(), out.size(), ctx.stream());
  ctx.synchronize();
  return out;
}

template <typename T>
std::vector<T> GpuKfacOptimizer<T>::download_block_eig_q_g(CudaContext& ctx,
                                                           std::size_t block_idx,
                                                           std::size_t sub_idx) const {
  if (!initialized_ || block_idx >= states_.size() || sub_idx >= states_[block_idx].kron.size()) {
    return {};
  }
  const auto& buf = states_[block_idx].kron[sub_idx].d_eig_q_g;
  if (buf.empty()) return {};
  ctx.bind_device();
  std::vector<T> out(buf.size());
  buf.download(out.data(), out.size(), ctx.stream());
  ctx.synchronize();
  return out;
}

template <typename T>
std::vector<double> GpuKfacOptimizer<T>::download_kron_eig_means(CudaContext& ctx) const {
  if (!initialized_ || d_kron_eig_means_.empty()) return {};
  ctx.bind_device();
  std::vector<double> out(d_kron_eig_means_.size());
  d_kron_eig_means_.download(out.data(), out.size(), ctx.stream());
  ctx.synchronize();
  return out;
}

template class GpuKfacStats<float>;
template class GpuKfacStats<double>;

template class GpuKfacOptimizer<float>;
template class GpuKfacOptimizer<double>;

}  // namespace ferminet::cuda::opt
