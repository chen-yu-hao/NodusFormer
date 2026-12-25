#include "opt_common.cuh"

namespace ferminet::cuda::opt {

namespace {
template <typename T>
__global__ void adam_step_partials_kernel(T* params,
                                          const T* grad,
                                          double* mu,
                                          double* nu,
                                          std::size_t n,
                                          const double* clip,
                                          double b1,
                                          double b2,
                                          double inv_bc1,
                                          double inv_bc2,
                                          double eps,
                                          double eps_root,
                                          double lr_t,
                                          double* step_sq_partials) {
  __shared__ double smem[8];
  const double one_m_b1 = 1.0 - b1;
  const double one_m_b2 = 1.0 - b2;
  double local_sq = 0.0;

  const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
  for (std::size_t j = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       j < n;
       j += stride) {
    const double gj = (clip ? *clip : 1.0) * static_cast<double>(grad[j]);
    const double mj = b1 * mu[j] + one_m_b1 * gj;
    const double vj = b2 * nu[j] + one_m_b2 * gj * gj;
    mu[j] = mj;
    nu[j] = vj;

    const double m_hat = mj * inv_bc1;
    const double v_hat = vj * inv_bc2;
    const double pj = static_cast<double>(params[j]);
    const double u_j = m_hat / (std::sqrt(v_hat + eps_root) + eps);
    const double upd = -lr_t * u_j;
    const T p_new = static_cast<T>(pj + upd);
    const double actual_upd = static_cast<double>(p_new) - pj;
    params[j] = p_new;
    local_sq = fma(actual_upd, actual_upd, local_sq);
  }

  const double bsum = block_sum_f64(local_sq, smem);
  if (threadIdx.x == 0) {
    step_sq_partials[blockIdx.x] = bsum;
  }
}

template <typename T>
__global__ void lamb_adam_direction_kernel(const T* grad,
                                           double* mu,
                                           double* nu,
                                           double* u_out,
                                           std::size_t n,
                                           const double* clip,
                                           double b1,
                                           double b2,
                                           double inv_bc1,
                                           double inv_bc2,
                                           double eps) {
  const double one_m_b1 = 1.0 - b1;
  const double one_m_b2 = 1.0 - b2;
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= n) return;
  const double gj = (clip ? *clip : 1.0) * static_cast<double>(grad[idx]);
  const double mj = b1 * mu[idx] + one_m_b1 * gj;
  const double vj = b2 * nu[idx] + one_m_b2 * gj * gj;
  mu[idx] = mj;
  nu[idx] = vj;
  const double m_hat = mj * inv_bc1;
  const double v_hat = vj * inv_bc2;
  u_out[idx] = m_hat / (std::sqrt(v_hat) + eps);
}

template <typename T, typename SpanT>
__global__ void lamb_leaf_trust_ratios_kernel(const T* params,
                                              const double* u,
                                              const SpanT* leaves,
                                              std::size_t num_leaves,
                                              double* leaf_ratios_out) {
  __shared__ double smem[8];
  const std::size_t leaf_id = blockIdx.x;
  if (leaf_id >= num_leaves) return;
  const std::size_t off = leaves[leaf_id].offset;
  const std::size_t len = leaves[leaf_id].length;

  double p_sq = 0.0;
  double u_sq = 0.0;
  for (std::size_t i = threadIdx.x; i < len; i += blockDim.x) {
    const double pv = static_cast<double>(params[off + i]);
    const double uv = u[off + i];
    p_sq = fma(pv, pv, p_sq);
    u_sq = fma(uv, uv, u_sq);
  }
  const double p_tot = block_sum_f64(p_sq, smem);
  __syncthreads();
  const double u_tot = block_sum_f64(u_sq, smem);
  if (threadIdx.x == 0) {
    const double p_norm = std::sqrt(p_tot);
    const double u_norm = std::sqrt(u_tot);
    leaf_ratios_out[leaf_id] = (p_norm == 0.0 || u_norm == 0.0) ? 1.0 : (p_norm / u_norm);
  }
}

template <typename T>
__global__ void lamb_apply_update_partials_kernel(T* params,
                                                  const double* u,
                                                  const int* param_leaf_idx,
                                                  const double* leaf_ratios,
                                                  std::size_t n,
                                                  double lr_t,
                                                  double* step_sq_partials) {
  __shared__ double smem[8];
  double local_sq = 0.0;
  const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
  for (std::size_t j = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       j < n;
       j += stride) {
    const int lid = param_leaf_idx[j];
    const double ratio = (lid >= 0) ? leaf_ratios[lid] : 1.0;
    const double pj = static_cast<double>(params[j]);
    const double upd = -lr_t * ratio * u[j];
    const T p_new = static_cast<T>(pj + upd);
    const double actual = static_cast<double>(p_new) - pj;
    params[j] = p_new;
    local_sq = fma(actual, actual, local_sq);
  }
  const double bsum = block_sum_f64(local_sq, smem);
  if (threadIdx.x == 0) {
    step_sq_partials[blockIdx.x] = bsum;
  }
}

// -----------------------------------------------------------------------------
// 2. KFAC Kernels (FP64 WMA, FP64 Pi-Adjusted Damping, FP64 Inverse, Pack/Unpack)
// -----------------------------------------------------------------------------

}  // namespace

// =============================================================================
// 1. GpuAdamOptimizer<T> & GpuLambOptimizer<T>
// =============================================================================

template <typename T>
GpuAdamOptimizer<T>::GpuAdamOptimizer(ferminet::opt::AdamConfig cfg,
                                      std::size_t num_params,
                                      double max_grad_norm)
    : cfg_(cfg), max_grad_norm_(max_grad_norm), num_params_(num_params) {}

template <typename T>
GpuAdamOptimizer<T>::GpuAdamOptimizer(const ferminet::opt::FermiNetConfig& full_cfg,
                                      std::size_t num_params,
                                      double max_grad_norm)
    : max_grad_norm_(max_grad_norm), num_params_(num_params) {
  ferminet::opt::FermiNetConfig synced = full_cfg;
  synced.sync_subconfigs();
  cfg_ = synced.optim.adam;
}

template <typename T>
void GpuAdamOptimizer<T>::init(CudaContext& ctx, std::size_t num_params) {
  step_ = 0;
  num_params_ = num_params;
  d_mu_.resize(num_params, true, ctx.stream());
  d_nu_.resize(num_params, true, ctx.stream());
  d_scalars_.resize(4, false, ctx.stream());
}

template <typename T>
ferminet::opt::OptimizerStepStats GpuAdamOptimizer<T>::step(CudaContext& ctx,
                                                            T* d_params_inout,
                                                            const T* d_grad,
                                                            std::size_t num_params,
                                                            double loss_re,
                                                            double variance) {
  if (d_mu_.size() > 0 && (d_mu_.size() != num_params || d_nu_.size() != num_params)) {
    throw std::invalid_argument("GpuAdamOptimizer::step: num_params mismatch");
  }
  if (d_mu_.size() != num_params || d_nu_.size() != num_params) {
    if (num_params_ > 0 && num_params != num_params_) {
      throw std::invalid_argument("GpuAdamOptimizer::step: num_params mismatch");
    }
    init(ctx, num_params);
  }

  const std::int64_t t = step_;
  const double lr_t = cfg_.lr.eval(t);

  const double count_inc = static_cast<double>(t + 1);
  const double inv_bc1 = 1.0 / (1.0 - std::pow(cfg_.b1, count_inc));
  const double inv_bc2 = 1.0 / (1.0 - std::pow(cfg_.b2, count_inc));

  double stats[2] = {0.0, 1.0};
  if (num_params > 0) {
    DeviceArenaScope scope(ctx.arena());
    const unsigned int nb = calc_reduce_blocks(num_params);
    double* d_part = ctx.arena().alloc<double>(nb);
    const bool clip = max_grad_norm_ > 0.0;
    if (clip) {
      compute_clip<false, T>(ctx, num_params, d_grad, nullptr, max_grad_norm_, lr_t,
                             d_scalars_.data(), d_part);
    }
    adam_step_partials_kernel<T><<<nb, kBlockThreads, 0, ctx.stream()>>>(
        d_params_inout, d_grad, d_mu_.data(), d_nu_.data(), num_params,
        clip ? d_scalars_.data() + 1 : nullptr, cfg_.b1, cfg_.b2,
        inv_bc1, inv_bc2, cfg_.eps, cfg_.eps_root, lr_t, d_part);
    FERMINET_CUDA_LAUNCH_CHECK();
    launch_reduce_finalize_f64(ctx, d_part, nb, 1, d_scalars_.data());
    d_scalars_.download(stats, clip ? 2 : 1, ctx.stream());
    ctx.synchronize();
  }

  ferminet::opt::OptimizerStepStats st;
  st.step = t;
  st.loss_re = loss_re;
  st.variance = variance;
  st.learning_rate = lr_t;
  st.trust_scale = stats[1];
  st.step_norm = std::sqrt(std::max(stats[0], 0.0));

  ++step_;
  return st;
}

template <typename T>
void GpuAdamOptimizer<T>::upload_state(CudaContext& ctx, const ferminet::opt::AdamState& state) {
  step_ = state.step;
  num_params_ = state.mu.size();
  d_mu_.upload(state.mu.data(), num_params_, ctx.stream());
  d_nu_.upload(state.nu.data(), num_params_, ctx.stream());
  d_scalars_.resize(4, false, ctx.stream());
  ctx.synchronize();
}

template <typename T>
ferminet::opt::AdamState GpuAdamOptimizer<T>::download_state(CudaContext& ctx) const {
  ferminet::opt::AdamState st;
  st.step = step_;
  st.mu.resize(num_params_, 0.0);
  st.nu.resize(num_params_, 0.0);
  if (num_params_ > 0) {
    d_mu_.download(st.mu.data(), num_params_, ctx.stream());
    d_nu_.download(st.nu.data(), num_params_, ctx.stream());
    ctx.synchronize();
  }
  return st;
}

// -----------------------------------------------------------------------------
// GpuLambOptimizer<T>
// -----------------------------------------------------------------------------

template <typename T>
GpuLambOptimizer<T>::GpuLambOptimizer(ferminet::opt::LambConfig cfg,
                                      std::vector<ParamBlockMeta> blocks,
                                      std::size_t num_params)
    : cfg_(cfg), blocks_(std::move(blocks)), num_params_(num_params) {}

template <typename T>
GpuLambOptimizer<T>::GpuLambOptimizer(const ferminet::opt::FermiNetConfig& full_cfg,
                                      std::vector<ParamBlockMeta> blocks,
                                      std::size_t num_params)
    : blocks_(std::move(blocks)), num_params_(num_params) {
  ferminet::opt::FermiNetConfig synced = full_cfg;
  synced.sync_subconfigs();
  cfg_ = synced.optim.lamb;
}

template <typename T>
void GpuLambOptimizer<T>::rebuild_leaves(std::size_t num_params) {
  host_leaves_.clear();
  std::vector<int> p_leaf(num_params, -1);

  auto add_leaf = [&](std::size_t off, std::size_t len) {
    if (len == 0 || off >= num_params) return;
    const std::size_t real_len = std::min(len, num_params - off);
    const int lid = static_cast<int>(host_leaves_.size());
    host_leaves_.push_back(GpuLeafSpan{off, real_len});
    for (std::size_t j = 0; j < real_len; ++j) {
      p_leaf[off + j] = lid;
    }
  };

  if (blocks_.empty()) {
    add_leaf(0, num_params);
  } else {
    for (const auto& blk : blocks_) {
      if (blk.has_bias && blk.in_dim > 0 && blk.out_dim > 0) {
        add_leaf(blk.offset, blk.in_dim * blk.out_dim);
        add_leaf(blk.bias_offset, blk.out_dim);
      } else {
        add_leaf(blk.offset, blk.size);
      }
    }
    std::size_t idx = 0;
    while (idx < num_params) {
      if (p_leaf[idx] >= 0) {
        ++idx;
        continue;
      }
      const std::size_t start = idx;
      while (idx < num_params && p_leaf[idx] < 0) ++idx;
      add_leaf(start, idx - start);
    }
  }

  d_leaves_.upload(host_leaves_.data(), host_leaves_.size());
  d_param_leaf_idx_.upload(p_leaf.data(), p_leaf.size());
  d_leaf_ratios_.resize(std::max<std::size_t>(host_leaves_.size(), 1), true);
}

template <typename T>
void GpuLambOptimizer<T>::init(CudaContext& ctx, std::size_t num_params) {
  step_ = 0;
  num_params_ = num_params;
  d_mu_.resize(num_params, true, ctx.stream());
  d_nu_.resize(num_params, true, ctx.stream());
  d_u_.resize(num_params, true, ctx.stream());
  d_scalars_.resize(4, false, ctx.stream());
  rebuild_leaves(num_params);
}

template <typename T>
ferminet::opt::OptimizerStepStats GpuLambOptimizer<T>::step(CudaContext& ctx,
                                                            T* d_params_inout,
                                                            const T* d_grad,
                                                            std::size_t num_params,
                                                            double loss_re,
                                                            double variance) {
  if (d_mu_.size() > 0 &&
      (d_mu_.size() != num_params || d_param_leaf_idx_.size() != num_params)) {
    throw std::invalid_argument("GpuLambOptimizer::step: num_params mismatch");
  }
  if (d_mu_.size() != num_params || d_param_leaf_idx_.size() != num_params) {
    if (num_params_ > 0 && num_params != num_params_) {
      throw std::invalid_argument("GpuLambOptimizer::step: num_params mismatch");
    }
    init(ctx, num_params);
  }

  const std::int64_t t = step_;
  const double lr_t = cfg_.lr.eval(t);

  const double count_inc = static_cast<double>(t + 1);
  const double inv_bc1 = 1.0 / (1.0 - std::pow(cfg_.b1, count_inc));
  const double inv_bc2 = 1.0 / (1.0 - std::pow(cfg_.b2, count_inc));

  double stats[2] = {0.0, 1.0};
  if (num_params > 0) {
    DeviceArenaScope scope(ctx.arena());
    const unsigned int nb = calc_reduce_blocks(num_params);
    double* d_part = ctx.arena().alloc<double>(nb);
    const bool clip = cfg_.global_grad_clip > 0.0;
    if (clip) {
      compute_clip<false, T>(ctx, num_params, d_grad, nullptr, cfg_.global_grad_clip, lr_t,
                             d_scalars_.data(), d_part);
    }
    const unsigned int full_blk =
        static_cast<unsigned int>((num_params + kBlockThreads - 1) / kBlockThreads);
    lamb_adam_direction_kernel<T><<<full_blk, kBlockThreads, 0, ctx.stream()>>>(
        d_grad, d_mu_.data(), d_nu_.data(), d_u_.data(), num_params,
        clip ? d_scalars_.data() + 1 : nullptr, cfg_.b1, cfg_.b2,
        inv_bc1, inv_bc2, cfg_.eps);
    FERMINET_CUDA_LAUNCH_CHECK();

    if (!host_leaves_.empty()) {
      lamb_leaf_trust_ratios_kernel<T, GpuLeafSpan>
          <<<static_cast<unsigned int>(host_leaves_.size()), kBlockThreads, 0, ctx.stream()>>>(
              d_params_inout, d_u_.data(), d_leaves_.data(), host_leaves_.size(),
              d_leaf_ratios_.data());
          FERMINET_CUDA_LAUNCH_CHECK();
    }

    lamb_apply_update_partials_kernel<T><<<nb, kBlockThreads, 0, ctx.stream()>>>(
        d_params_inout, d_u_.data(), d_param_leaf_idx_.data(), d_leaf_ratios_.data(), num_params,
        lr_t, d_part);
    FERMINET_CUDA_LAUNCH_CHECK();
    launch_reduce_finalize_f64(ctx, d_part, nb, 1, d_scalars_.data());
    d_scalars_.download(stats, clip ? 2 : 1, ctx.stream());
    ctx.synchronize();
  }

  ferminet::opt::OptimizerStepStats st;
  st.step = t;
  st.loss_re = loss_re;
  st.variance = variance;
  st.learning_rate = lr_t;
  st.trust_scale = stats[1];
  st.step_norm = std::sqrt(std::max(stats[0], 0.0));

  ++step_;
  return st;
}

template <typename T>
void GpuLambOptimizer<T>::upload_state(CudaContext& ctx, const ferminet::opt::AdamState& state) {
  init(ctx, state.mu.size());
  step_ = state.step;
  d_mu_.upload(state.mu.data(), num_params_, ctx.stream());
  d_nu_.upload(state.nu.data(), num_params_, ctx.stream());
  ctx.synchronize();
}

template <typename T>
ferminet::opt::AdamState GpuLambOptimizer<T>::download_state(CudaContext& ctx) const {
  ferminet::opt::AdamState st;
  st.step = step_;
  st.mu.resize(num_params_, 0.0);
  st.nu.resize(num_params_, 0.0);
  if (num_params_ > 0) {
    d_mu_.download(st.mu.data(), num_params_, ctx.stream());
    d_nu_.download(st.nu.data(), num_params_, ctx.stream());
    ctx.synchronize();
  }
  return st;
}


template class GpuAdamOptimizer<float>;
template class GpuAdamOptimizer<double>;

template class GpuLambOptimizer<float>;
template class GpuLambOptimizer<double>;

}  // namespace ferminet::cuda::opt
