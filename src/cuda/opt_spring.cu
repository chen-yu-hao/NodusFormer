#include "opt_common.cuh"

namespace ferminet::cuda::opt {

namespace {
__global__ void check_chol_lower_f32_single_kernel(const float* chol_lower,
                                                   std::size_t n,
                                                   float min_pivot,
                                                   const int* d_cusolver_info,
                                                   int* d_ok_out) {
  __shared__ int s_bad;
  __shared__ float s_min_d[8];
  __shared__ float s_max_d[8];
  if (threadIdx.x == 0) {
    s_bad = (*d_cusolver_info != 0) ? 1 : 0;
  }
  __syncthreads();
  if (s_bad != 0) {
    if (threadIdx.x == 0) *d_ok_out = 0;
    return;
  }
  float loc_min = 1.0e38f;
  float loc_max = 0.0f;
  const std::size_t tot = n * n;
  for (std::size_t idx = threadIdx.x; idx < tot; idx += blockDim.x) {
    const std::size_t r = idx / n;
    const std::size_t c = idx % n;
    if (r >= c) {
      const float v = chol_lower[idx];
      if (!isfinite(v) || (r == c && v < min_pivot)) {
        s_bad = 1;
        break;
      }
      if (r == c) {
        loc_min = fminf(loc_min, v);
        loc_max = fmaxf(loc_max, v);
      }
    }
  }
  for (int offset = 16; offset > 0; offset >>= 1) {
    loc_min = fminf(loc_min, __shfl_xor_sync(kFullWarpMask, loc_min, offset));
    loc_max = fmaxf(loc_max, __shfl_xor_sync(kFullWarpMask, loc_max, offset));
  }
  const int lane = threadIdx.x & 31;
  const int wid = threadIdx.x >> 5;
  if (lane == 0 && wid < 8) {
    s_min_d[wid] = loc_min;
    s_max_d[wid] = loc_max;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    const int nw = static_cast<int>(blockDim.x >> 5);
    float gmin = s_min_d[0];
    float gmax = s_max_d[0];
    for (int w = 1; w < nw; ++w) {
      gmin = fminf(gmin, s_min_d[w]);
      gmax = fmaxf(gmax, s_max_d[w]);
    }
    if (!(gmin > 0.0f) || gmin < 5.0e-4f * gmax) s_bad = 1;
    *d_ok_out = (s_bad == 0) ? 1 : 0;
  }
}

__global__ void add_f32_to_f64_kernel(const float* delta_f32, double* x_f64, std::size_t n) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < n) x_f64[idx] += static_cast<double>(delta_f32[idx]);
}

__global__ void spring_d_raw_partials_kernel(const double* f_eff,
                                             double* d_raw_out,
                                             std::size_t P,
                                             bool use_rel,
                                             double inv_f_mean,
                                             double eps,
                                             double beta,
                                             double* d_raw_sum_partials) {
  __shared__ double smem[8];
  double loc = 0.0;
  const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
  for (std::size_t j = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       j < P;
       j += stride) {
    const double f_rel = use_rel ? (f_eff[j] * inv_f_mean) : 1.0;
    const double dj = std::pow(f_rel + eps, beta);
    d_raw_out[j] = dj;
    loc += dj;
  }
  const double bsum = block_sum_f64(loc, smem);
  if (threadIdx.x == 0) {
    d_raw_sum_partials[blockIdx.x] = bsum;
  }
}

__global__ void apply_complex_gauge_to_obar_f64_kernel(double* o_bar_phi_f64,
                                                       const double* sol_f64_3col,
                                                       std::size_t M,
                                                       double neg_lam_a0,
                                                       double neg_lam_a1) {
  const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < M) {
    o_bar_phi_f64[i] += neg_lam_a0 * sol_f64_3col[3 * i + 1] +
                        neg_lam_a1 * sol_f64_3col[3 * i + 2];
  }
}

}  // namespace

// =============================================================================
// 3. GpuSpringOptimizer<T> (VRAM-Resident P-SPRING / minSR with FP64 Gram Solve)
// =============================================================================
#include "opt_robust_adaptive.cuh"
#include "opt_round2.cuh"

std::vector<double> compute_history_geodesic_weights_host(std::size_t H_cur,
                                                          const double* cum_fs_ages,
                                                          double gamma,
                                                          double sigma_fs) {
  return round2_detail::compute_history_geodesic_weights_host(H_cur, cum_fs_ages, gamma, sigma_fs);
}

double eval_two_way_damping_host(double lambda_0,
                                 double energy_var,
                                 const ferminet::opt::Round2OptConfig& r2,
                                 ferminet::opt::Round2AdaptiveState& st,
                                 bool hold_rprog_unity) noexcept {
  return round2_detail::eval_two_way_damping_host(lambda_0, energy_var, r2, st, hold_rprog_unity);
}

double eval_snr_trust_region_nc_host(std::int64_t step,
                                     double base_nc,
                                     const ferminet::opt::Round2OptConfig& r2,
                                     ferminet::opt::Round2AdaptiveState& st) noexcept {
  return round2_detail::eval_snr_trust_region_nc_host(step, base_nc, r2, st);
}

void update_snr_trust_region_host(double cos_t,
                                  double kappa_oos,
                                  double r_spike,
                                  const ferminet::opt::Round2OptConfig& r2,
                                  ferminet::opt::Round2AdaptiveState& st) noexcept {
  round2_detail::update_snr_trust_region_host(cos_t, kappa_oos, r_spike, r2, st);
}

template <typename T>
GpuSpringOptimizer<T>::GpuSpringOptimizer(ferminet::opt::SpringConfig cfg,
                                          std::vector<ParamBlockMeta> blocks)
    : cfg_(cfg), blocks_(std::move(blocks)) {}

template <typename T>
GpuSpringOptimizer<T>::GpuSpringOptimizer(const ferminet::opt::FermiNetConfig& full_cfg,
                                          std::vector<ParamBlockMeta> blocks)
    : blocks_(std::move(blocks)) {
  ferminet::opt::FermiNetConfig synced = full_cfg;
  synced.sync_subconfigs();
  cfg_ = synced.optim.spring;
}

template <typename T>
void GpuSpringOptimizer<T>::init(CudaContext& ctx, std::size_t num_params, const T* d_init_params) {
  validate_blocks_against_num_params(blocks_, num_params, "GpuSpringOptimizer::init");
  if (initialized_ && num_params != num_params_) {
    throw std::invalid_argument(
        "GpuSpringOptimizer::init: num_params mismatch after initialization");
  }
  step_ = 0;
  num_params_ = num_params;
  adaptive_var_ = ferminet::opt::AdaptiveVarState{};
  r2_state_ = ferminet::opt::Round2AdaptiveState{};
  prime_mu_ = -1.0;
  last_ms_lambda_ = 0.0;

  d_phi_.resize(num_params, true, ctx.stream());
  d_diag_ema_.resize(num_params, true, ctx.stream());
  d_ema_backup_.resize(num_params, true, ctx.stream());

  const std::vector<double> h_wd = ferminet::opt::build_weight_decay_mask(blocks_, num_params);
  if constexpr (std::is_same_v<T, double>) {
    d_wd_mask_.upload(h_wd.data(), num_params, ctx.stream());
    ctx.synchronize();
  } else {
    std::vector<float> h_wd_f32(num_params);
    for (std::size_t j = 0; j < num_params; ++j) h_wd_f32[j] = static_cast<float>(h_wd[j]);
    d_wd_mask_.upload(h_wd_f32.data(), num_params, ctx.stream());
    ctx.synchronize();
  }

  if (cfg_.weight_decay_mode == ferminet::opt::WeightDecayMode::NullspaceAnchor &&
      d_init_params != nullptr && num_params > 0) {
    d_anchor_params_.resize(num_params, false, ctx.stream());
    FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_anchor_params_.data(), d_init_params,
                                        num_params * sizeof(T), cudaMemcpyDeviceToDevice,
                                        ctx.stream()));
  } else {
    d_anchor_params_.resize(0);
  }

  precond_leaves_.clear();
  for (const auto& blk : blocks_) {
    if (blk.has_bias && blk.in_dim > 0 && blk.out_dim > 0) {
      const std::size_t w_sz = blk.in_dim * blk.out_dim;
      if (blk.offset + w_sz <= num_params && w_sz > 0) {
        precond_leaves_.push_back(GpuLeafSpan{blk.offset, w_sz});
      }
      if (blk.bias_offset + blk.out_dim <= num_params && blk.out_dim > 0) {
        precond_leaves_.push_back(GpuLeafSpan{blk.bias_offset, blk.out_dim});
      }
    } else if (blk.size > 0 && blk.offset + blk.size <= num_params) {
      precond_leaves_.push_back(GpuLeafSpan{blk.offset, blk.size});
    }
  }
  if (!precond_leaves_.empty()) {
    d_precond_leaves_.upload(precond_leaves_.data(), precond_leaves_.size(), ctx.stream());
  }

  d_mu_.resize(num_params, false, ctx.stream());
  d_batch_diag_.resize(num_params, false, ctx.stream());
  d_f_eff_.resize(num_params, false, ctx.stream());
  d_D_.resize(num_params, false, ctx.stream());
  d_D_inv_sqrt_.resize(num_params, false, ctx.stream());
  d_work_p1_.resize(num_params, false, ctx.stream());
  d_work_p2_.resize(num_params, false, ctx.stream());
  d_backproj_pk_.resize(2 * num_params, false, ctx.stream());
  d_scalars_.resize(8, false, ctx.stream());
  d_info_.resize(4, false, ctx.stream());
  initialized_ = true;
}

template <typename T>
void GpuSpringOptimizer<T>::clip_local_energy_on_device(CudaContext& ctx,
                                                        const T* d_local_energy,
                                                        const T* d_walker_weights,
                                                        std::size_t B,
                                                        double& mean_re_out,
                                                        double& variance_out) {
  d_weights_b_.resize(B, false, ctx.stream());
  d_eps_bar_b_.resize(B, false, ctx.stream());
  if (B == 0) {
    mean_re_out = 0.0;
    variance_out = 0.0;
    return;
  }

  if (!cfg_.clip_from_median || cfg_.clip_local_energy <= 0.0) {
    clip_local_energy_mean_tv_kernel<T><<<1, kBlockThreads, 0, ctx.stream()>>>(
        d_local_energy, d_walker_weights, B, cfg_.clip_local_energy, cfg_.center_at_clipped_energy,
        d_weights_b_.data(), d_eps_bar_b_.data(), d_scalars_.data());
    FERMINET_CUDA_LAUNCH_CHECK();
    double h_st[2]{0.0, 0.0};
    d_scalars_.download(h_st, 2, ctx.stream());
    ctx.synchronize();
    mean_re_out = h_st[0];
    variance_out = h_st[1];
    return;
  }

  // Exact median clipping (`B <= 4096` -> `<= 32 KB` host/device transfer, bit-exact tie-breaking):
  std::vector<T> h_el_t(B);
  FERMINET_CUDA_CHECK(cudaMemcpyAsync(h_el_t.data(), d_local_energy, B * sizeof(T),
                                      cudaMemcpyDeviceToHost, ctx.stream()));
  std::vector<double> h_w(B, 1.0);
  if (d_walker_weights != nullptr) {
    std::vector<T> h_wt(B);
    FERMINET_CUDA_CHECK(cudaMemcpyAsync(h_wt.data(), d_walker_weights, B * sizeof(T),
                                        cudaMemcpyDeviceToHost, ctx.stream()));
    ctx.synchronize();
    for (std::size_t i = 0; i < B; ++i) h_w[i] = static_cast<double>(h_wt[i]);
  } else {
    ctx.synchronize();
  }
  std::vector<double> h_el(B);
  for (std::size_t i = 0; i < B; ++i) h_el[i] = static_cast<double>(h_el_t[i]);

  const ferminet::opt::LocalEnergyClipResult clip = ferminet::opt::clip_and_center_local_energies(
      h_el.data(), nullptr, B, false, cfg_.clip_local_energy, true, cfg_.center_at_clipped_energy,
      d_walker_weights != nullptr ? h_w.data() : nullptr);
  mean_re_out = clip.mean_re;
  variance_out = clip.variance;

  if constexpr (std::is_same_v<T, double>) {
    d_weights_b_.upload(clip.weights.data(), B, ctx.stream());
    d_eps_bar_b_.upload(clip.eps_bar.data(), B, ctx.stream());
  } else {
    std::vector<float> w_f(B), eps_f(B);
    for (std::size_t i = 0; i < B; ++i) {
      w_f[i] = static_cast<float>(clip.weights[i]);
      eps_f[i] = static_cast<float>(clip.eps_bar[i]);
    }
    d_weights_b_.upload(w_f.data(), B, ctx.stream());
    d_eps_bar_b_.upload(eps_f.data(), B, ctx.stream());
  }
}

template <typename T>
ferminet::opt::OptimizerStepStats GpuSpringOptimizer<T>::finish_gram_and_update(
    CudaContext& ctx,
    T* d_params_inout,
    std::size_t B,
    std::size_t P,
    double loss_re,
    double variance,
    double eff_lr,
    double mu_t,
    double gram_trace,
    bool need_o_prev,
    bool use_gauge,
    std::function<void(const T* d_vec_p, T* d_out_b)> multiply_o_bar_fn,
    std::function<void(ConstDeviceMatrixView<T> d_vecs_b_x_k, DeviceMatrixView<T> d_out_p_x_k)>
        multiply_o_tilde_T_fn,
    const T* d_raw_local_energy,
    ConstDeviceMatrixView<T> d_O_tilde_opt,
    std::function<void(const double* d_ps_q, const double* d_ps_wshift)> recompute_ema_fn) {
  const std::int64_t t = step_;
  const auto adaptive_var_backup = adaptive_var_;
  const auto r2_state_backup = r2_state_;
  const double prime_mu_backup = prime_mu_;
  const double last_ms_lambda_backup = last_ms_lambda_;
  const auto sgdr =
      ferminet::opt::eval_sgdr_schedule(t, cfg_.robust.total_iterations, cfg_.robust);
  const double nc_eff = (nc_override_ > 0.0) ? nc_override_ : cfg_.norm_constraint;

  d_G_f64_.resize(B * B, false, ctx.stream());
  d_G_chol_f64_.resize(B * B, false, ctx.stream());
  d_rhs_f64_.resize(2 * B, false, ctx.stream());
  d_dual_bk_.resize(3 * B, false, ctx.stream());
  d_o_bar_phi_f64_.resize(B, false, ctx.stream());

  const unsigned int bb_blk =
      static_cast<unsigned int>((B * B + kBlockThreads - 1) / kBlockThreads);
  const unsigned int b_blk = static_cast<unsigned int>((B + kBlockThreads - 1) / kBlockThreads);
  const unsigned int p_blk = static_cast<unsigned int>((P + kBlockThreads - 1) / kBlockThreads);

  // ---------------------------------------------------------------------------
  // #1. Optional PS-Clip / Huber-IRLS Joint Score+Energy Robust Weighting
  //     Exact algebraic re-centering `O_tilde^(p~) = (I - u u^T) Q O_tilde` in O(B^2).
  // ---------------------------------------------------------------------------
  DeviceArenaScope robust_scope(ctx.arena());
  double ps_clip_ess_ratio = 1.0;
  bool ps_clip_reweighted = false;
  double* d_ps_q = nullptr;
  double* d_ps_u = nullptr;
  const T* d_mu_active = d_mu_.data();

  if (cfg_.robust.ps_clip && B > 0) {
    double* d_gdiag = ctx.arena().alloc<double>(B);
    robust_detail::extract_gram_diag_f64_kernel<T>
        <<<b_blk, kBlockThreads, 0, ctx.stream()>>>(d_G_t_.data(), B, d_gdiag);
        FERMINET_CUDA_LAUNCH_CHECK();

    std::vector<double> h_gdiag(B, 0.0);
    std::vector<T> h_wt(B), h_el_t(B);
    FERMINET_CUDA_CHECK(cudaMemcpyAsync(h_gdiag.data(), d_gdiag, B * sizeof(double),
                                        cudaMemcpyDeviceToHost, ctx.stream()));
    FERMINET_CUDA_CHECK(cudaMemcpyAsync(h_wt.data(), d_weights_b_.data(), B * sizeof(T),
                                        cudaMemcpyDeviceToHost, ctx.stream()));
    if (d_raw_local_energy != nullptr) {
      FERMINET_CUDA_CHECK(cudaMemcpyAsync(h_el_t.data(), d_raw_local_energy, B * sizeof(T),
                                          cudaMemcpyDeviceToHost, ctx.stream()));
    } else {
      FERMINET_CUDA_CHECK(cudaMemcpyAsync(h_el_t.data(), d_eps_bar_b_.data(), B * sizeof(T),
                                          cudaMemcpyDeviceToHost, ctx.stream()));
    }
    ctx.synchronize();

    std::vector<double> h_p(B, 0.0), h_s(B, 0.0), h_el(B, 0.0);
    for (std::size_t b = 0; b < B; ++b) {
      h_p[b] = static_cast<double>(h_wt[b]);
      h_s[b] = (h_p[b] > 1.0e-30 && h_gdiag[b] > 0.0) ? std::sqrt(h_gdiag[b] / h_p[b]) : 0.0;
      if (d_raw_local_energy != nullptr) {
        h_el[b] = static_cast<double>(h_el_t[b]);
      } else {
        h_el[b] = (h_p[b] > 1.0e-30) ? (static_cast<double>(h_el_t[b]) / std::sqrt(h_p[b])) : 0.0;
      }
    }

    const auto ps = robust_detail::compute_ps_clip_weights_host(
        h_p.data(), h_s.data(), h_el.data(), B, cfg_.robust.ps_clip_c_o, cfg_.robust.ps_clip_c_e,
        cfg_.robust.ps_clip_ess_min);
    ps_clip_ess_ratio = ps.ess_ratio;

    if (ps.any_downweighted) {
      ps_clip_reweighted = true;
      d_ps_q = ctx.arena().alloc<double>(B);
      d_ps_u = ctx.arena().alloc<double>(B);
      double* d_ps_wshift = ctx.arena().alloc<double>(B);
      FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_ps_q, ps.q.data(), B * sizeof(double),
                                          cudaMemcpyHostToDevice, ctx.stream()));
      FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_ps_u, ps.u.data(), B * sizeof(double),
                                          cudaMemcpyHostToDevice, ctx.stream()));
      FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_ps_wshift, ps.w_shift.data(), B * sizeof(double),
                                          cudaMemcpyHostToDevice, ctx.stream()));
      ctx.synchronize();

      // Promote pure symmetrized Gram `G_c` into `d_G_f64_` first:
      symmetrize_promote_gram_f64_kernel<T><<<bb_blk, kBlockThreads, 0, ctx.stream()>>>(
          d_G_t_.data(), d_G_f64_.data(), d_G_chol_f64_.data(), B, 0.0);
      FERMINET_CUDA_LAUNCH_CHECK();

      // Update gauge vector `mu_O^(p~) = mu_O + D^{1/2} O_tilde^T w_shift` & `h_re += G_c w_shift`:
      if (use_gauge) {
        double* d_gc_wshift = ctx.arena().alloc<double>(B);
        blas::gemv<double>(ctx, blas::Transpose::kNoTrans, B, B, 1.0, d_G_f64_.data(), B,
                           d_ps_wshift, 0.0, d_gc_wshift);
        robust_detail::add_f64_to_t_vec_kernel<T><<<b_blk, kBlockThreads, 0, ctx.stream()>>>(
            d_proj_bk_.data() + B, d_gc_wshift, B, d_proj_bk_.data() + B);
        FERMINET_CUDA_LAUNCH_CHECK();

        T* d_wshift_t = ctx.arena().alloc<T>(B);
        T* d_ot_wshift = ctx.arena().alloc<T>(P);
        T* d_mu_eff = ctx.arena().alloc<T>(P);
        cast_vec_kernel<double, T>
            <<<b_blk, kBlockThreads, 0, ctx.stream()>>>(d_ps_wshift, d_wshift_t, B);
            FERMINET_CUDA_LAUNCH_CHECK();
        multiply_o_tilde_T_fn(ConstDeviceMatrixView<T>(d_wshift_t, 1, B, B),
                              DeviceMatrixView<T>(d_ot_wshift, 1, P, P));
        robust_detail::ps_clip_update_mu_gauge_kernel<T>
            <<<p_blk, kBlockThreads, 0, ctx.stream()>>>(d_mu_.data(), d_D_.data(), d_ot_wshift, P,
                                                        d_mu_eff);
            FERMINET_CUDA_LAUNCH_CHECK();
        d_mu_active = d_mu_eff;
      }

      // Exact O(B^2) Gram re-centering: `G^(p~) = (I - u u^T) Q G Q (I - u u^T)`:
      robust_detail::launch_ps_clip_scale_gram_f64(ctx, d_G_f64_.data(), d_ps_q, B);
      double* d_gqu = ctx.arena().alloc<double>(B);
      double* d_utgqu = ctx.arena().alloc<double>(1);
      blas::gemv<double>(ctx, blas::Transpose::kNoTrans, B, B, 1.0, d_G_f64_.data(), B, d_ps_u,
                         0.0, d_gqu);
      {
        const unsigned int nb_b = calc_reduce_blocks(B);
        double* d_part_b = ctx.arena().alloc<double>(nb_b);
        dot_partials_f64_kernel<double>
            <<<nb_b, kBlockThreads, 0, ctx.stream()>>>(d_ps_u, d_gqu, B, d_part_b);
            FERMINET_CUDA_LAUNCH_CHECK();
        launch_reduce_finalize_f64(ctx, d_part_b, nb_b, 1,
                                                                          d_utgqu);
      }
      robust_detail::launch_ps_clip_recenter_gram_f64(ctx, d_G_f64_.data(), nullptr, d_ps_u, d_gqu,
                                                      d_utgqu, B, 0.0);

      // Update `gram_trace` consistently for `TraceScaled` damping:
      double h_utgqu = 0.0;
      FERMINET_CUDA_CHECK(cudaMemcpyAsync(&h_utgqu, d_utgqu, sizeof(double), cudaMemcpyDeviceToHost,
                                          ctx.stream()));
      ctx.synchronize();
      double tr_q = 0.0;
      for (std::size_t b = 0; b < B; ++b) tr_q += ps.q[b] * ps.q[b] * h_gdiag[b];
      gram_trace = std::max(tr_q - h_utgqu, 0.0);

      // Transform `o_prev` and `h_re` by `(I - u u^T) Q`:
      if (need_o_prev) {
        robust_detail::ps_clip_apply_proj_q_vec_kernel<T><<<1, kBlockThreads, 0, ctx.stream()>>>(
            d_proj_bk_.data(), d_ps_q, d_ps_u, B, d_proj_bk_.data());
        FERMINET_CUDA_LAUNCH_CHECK();
      }
      if (use_gauge) {
        robust_detail::ps_clip_apply_proj_q_vec_kernel<T><<<1, kBlockThreads, 0, ctx.stream()>>>(
            d_proj_bk_.data() + B, d_ps_q, d_ps_u, B, d_proj_bk_.data() + B);
        FERMINET_CUDA_LAUNCH_CHECK();
      }

      // Feed `p_tilde` consistently to `eps_bar` (strictly preserves exact zero-variance!):
      if (d_raw_local_energy != nullptr) {
        std::vector<double> h_eps_new;
        double mean_ps = 0.0, var_ps = 0.0;
        robust_detail::compute_reweighted_eps_bar_host(
            h_el.data(), ps.p_tilde.data(), B, cfg_.clip_local_energy, cfg_.clip_from_median,
            cfg_.center_at_clipped_energy, h_eps_new, mean_ps, var_ps);
        if constexpr (std::is_same_v<T, double>) {
          d_eps_bar_b_.upload(h_eps_new.data(), B, ctx.stream());
        } else {
          std::vector<float> h_eps_f(B);
          for (std::size_t b = 0; b < B; ++b) h_eps_f[b] = static_cast<float>(h_eps_new[b]);
          d_eps_bar_b_.upload(h_eps_f.data(), B, ctx.stream());
        }
        ctx.synchronize();
      } else {
        robust_detail::ps_clip_apply_proj_q_vec_kernel<T><<<1, kBlockThreads, 0, ctx.stream()>>>(
            d_eps_bar_b_.data(), d_ps_q, d_ps_u, B, d_eps_bar_b_.data());
        FERMINET_CUDA_LAUNCH_CHECK();
      }

      // Protect persistent diagonal Fisher EMA from rank-1 nodal score spikes:
      if (recompute_ema_fn) {
        recompute_ema_fn(d_ps_q, d_ps_wshift);
      } else if (!d_O_tilde_opt.empty() && P > 0) {
        robust_detail::ps_clip_recompute_spring_ema_kernel<T>
            <<<p_blk, kBlockThreads, 0, ctx.stream()>>>(
                d_O_tilde_opt, d_D_.data(), d_ps_q, d_ps_wshift, cfg_.precond.ema_decay,
                d_ema_backup_.data(), d_diag_ema_.data());
            FERMINET_CUDA_LAUNCH_CHECK();
      }
    }
  }

  auto eff_mul_o_bar = [&](const T* d_vec_p, T* d_out_b) {
    multiply_o_bar_fn(d_vec_p, d_out_b);
    if (ps_clip_reweighted) {
      robust_detail::ps_clip_apply_proj_q_vec_kernel<T>
          <<<1, kBlockThreads, 0, ctx.stream()>>>(d_out_b, d_ps_q, d_ps_u, B, d_out_b);
          FERMINET_CUDA_LAUNCH_CHECK();
    }
  };
  auto eff_mul_otilde_T = [&](ConstDeviceMatrixView<T> vecs_kb, DeviceMatrixView<T> out_kp) {
    if (!ps_clip_reweighted) {
      multiply_o_tilde_T_fn(vecs_kb, out_kp);
      return;
    }
    DeviceArenaScope map_scope(ctx.arena());
    const std::size_t k = vecs_kb.rows();
    T* d_mapped = ctx.arena().alloc<T>(k * B);
    DeviceMatrixView<T> mapped_v(d_mapped, k, B, B);
    robust_detail::ps_clip_apply_q_proj_T_rows_kernel<T>
        <<<static_cast<unsigned int>(k), kBlockThreads, 0, ctx.stream()>>>(vecs_kb, d_ps_q, d_ps_u,
                                                                           mapped_v);
        FERMINET_CUDA_LAUNCH_CHECK();
    multiply_o_tilde_T_fn(ConstDeviceMatrixView<T>(d_mapped, k, B, B), out_kp);
  };

  // Persistent `AdaptiveVarState` fix (honors optional CS-LM-TR damping override & Round-2 #R3):
  const double gram_trace_mean =
      ferminet::opt::compute_intensive_gram_trace_mean(gram_trace, B, false);
  const bool bypass_ratchet =
      cfg_.round2.two_way_damping &&
      (cfg_.damping.mode == ferminet::opt::DampingMode::Adaptive);
  const double damping_sched = ferminet::opt::compute_damping(
      cfg_.damping, t, gram_trace_mean, variance, bypass_ratchet ? nullptr : &adaptive_var_);
  const double damping_base =
      (damping_override_ > 0.0)
          ? damping_override_
          : (cfg_.round2.two_way_damping
                 ? round2_detail::eval_two_way_damping_host(damping_sched, variance, cfg_.round2,
                                                            r2_state_)
                 : damping_sched);
  double lambda_safe = std::max(damping_base, 1.0e-30);
  double damping_reported = damping_base;

  // ---------------------------------------------------------------------------
  // FP64-Stabilized `[B, B]` Dual Gram Solve + Optional #3 PRIME-SR & MS-SR
  // ---------------------------------------------------------------------------
  const bool use_ms_sr = cfg_.robust.ms_sr && B > 0;
  const bool use_prime = cfg_.robust.prime_momentum && B > 0;
  const bool force_eigh = use_ms_sr || use_prime;

  if (!ps_clip_reweighted) {
    symmetrize_promote_gram_f64_kernel<T><<<bb_blk, kBlockThreads, 0, ctx.stream()>>>(
        d_G_t_.data(), d_G_f64_.data(), d_G_chol_f64_.data(), B, lambda_safe);
    FERMINET_CUDA_LAUNCH_CHECK();
  } else if (!force_eigh) {
    robust_detail::launch_copy_add_diag_f64(ctx, 
        d_G_f64_.data(), d_G_chol_f64_.data(), B, lambda_safe);
  }

  const std::size_t k_rhs = use_gauge ? 2 : 1;
  bool used_cholesky = false;
  bool used_f32_cholesky = false;
  DeviceArenaScope chol_f32_scope(ctx.arena());
  float* d_G_chol_f32 = nullptr;

  double prime_rho_range = 0.0;
  double prime_cos_theta = 0.0;
  double prime_d_eff = 0.0;
  double ms_sr_lambda_bar = 0.0;

  auto solve_f32_refined_f64 = [&](double* d_b_inout, std::size_t nrhs) {
    ScopedHighPrecisionMatmul hp_mm(ctx);
    DeviceArenaScope ref_scope(ctx.arena());
    const std::size_t tot_rhs = B * nrhs;
    const unsigned int rhs_blk =
        static_cast<unsigned int>((tot_rhs + kBlockThreads - 1) / kBlockThreads);
    const int bi = static_cast<int>(B);
    const int kr = static_cast<int>(nrhs);
    double* d_x = ctx.arena().alloc_zero<double>(tot_rhs, ctx.stream());
    double* d_r = ctx.arena().alloc<double>(tot_rhs);
    float* d_d_f32 = ctx.arena().alloc<float>(tot_rhs);
    const float one_f = 1.0f;

    for (int it = 0; it < 3; ++it) {
      FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_r, d_b_inout, tot_rhs * sizeof(double),
                                          cudaMemcpyDeviceToDevice, ctx.stream()));
      if (it > 0) {
        blas::gemm<double>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kNoTrans, B, nrhs, B,
                           -1.0, d_G_chol_f64_.data(), B, d_x, nrhs, 1.0, d_r, nrhs);
      }
      cast_vec_kernel<double, float>
          <<<rhs_blk, kBlockThreads, 0, ctx.stream()>>>(d_r, d_d_f32, tot_rhs);
          FERMINET_CUDA_LAUNCH_CHECK();
      FERMINET_CUBLAS_CHECK(cublasStrsm(ctx.cublas(), CUBLAS_SIDE_RIGHT, CUBLAS_FILL_MODE_UPPER,
                                        CUBLAS_OP_N, CUBLAS_DIAG_NON_UNIT, kr, bi, &one_f,
                                        d_G_chol_f32, bi, d_d_f32, kr));
      FERMINET_CUBLAS_CHECK(cublasStrsm(ctx.cublas(), CUBLAS_SIDE_RIGHT, CUBLAS_FILL_MODE_UPPER,
                                        CUBLAS_OP_T, CUBLAS_DIAG_NON_UNIT, kr, bi, &one_f,
                                        d_G_chol_f32, bi, d_d_f32, kr));
      add_f32_to_f64_kernel<<<rhs_blk, kBlockThreads, 0, ctx.stream()>>>(d_d_f32, d_x, tot_rhs);
      FERMINET_CUDA_LAUNCH_CHECK();
    }
    FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_b_inout, d_x, tot_rhs * sizeof(double),
                                        cudaMemcpyDeviceToDevice, ctx.stream()));
  };

  if (force_eigh) {
    // FP64 eigenspace `G_c = V diag(sigma) V^T` (shared by PRIME-SR, MS-SR, gauge, WD, FS-SGLD):
    d_eigvals_f64_.resize(B, false, ctx.stream());
    blas::syevd_device<double>(ctx, ConstDeviceMatrixView<double>(d_G_f64_.data(), B, B, B),
                               d_eigvals_f64_.data(),
                               DeviceMatrixView<double>(d_G_chol_f64_.data(), B, B, B));
    std::vector<double> h_sigma(B, 0.0);
    d_eigvals_f64_.download(h_sigma.data(), B, ctx.stream());
    ctx.synchronize();
    for (double& sv : h_sigma) sv = (std::isfinite(sv) && sv > 0.0) ? sv : 0.0;

    if (use_prime) {
      if (prime_mu_ < 0.0) {
        prime_mu_ = std::clamp(mu_t, 0.0, cfg_.robust.prime_mu_max);
      }
      DeviceArenaScope pr_scope(ctx.arena());
      double prev_d_norm_sq = 0.0;
      double h_dots[3]{0.0, 0.0, 0.0};
      std::vector<double> h_vt_oprev(B, 0.0);
      if (P > 0 && need_o_prev) {
        const unsigned int nb_p = calc_reduce_blocks(P);
        double* d_part_p = ctx.arena().alloc<double>(2 * nb_p);
        spring_phi_norms_partials_kernel<T>
            <<<nb_p, kBlockThreads, 0, ctx.stream()>>>(d_phi_.data(), d_D_.data(), P, d_part_p);
            FERMINET_CUDA_LAUNCH_CHECK();
        launch_reduce_finalize_f64(ctx, d_part_p, nb_p, 1,
                                                                          d_scalars_.data());
        robust_detail::vec_pair_dots_f64_kernel<T, T><<<1, kBlockThreads, 0, ctx.stream()>>>(
            d_proj_bk_.data(), d_eps_bar_b_.data(), B, d_scalars_.data() + 1);
        FERMINET_CUDA_LAUNCH_CHECK();

        double* d_oprev_f64 = ctx.arena().alloc<double>(B);
        double* d_vt_oprev = ctx.arena().alloc<double>(B);
        cast_vec_kernel<T, double>
            <<<b_blk, kBlockThreads, 0, ctx.stream()>>>(d_proj_bk_.data(), d_oprev_f64, B);
            FERMINET_CUDA_LAUNCH_CHECK();
        blas::gemv<double>(ctx, blas::Transpose::kTrans, B, B, 1.0, d_G_chol_f64_.data(), B,
                           d_oprev_f64, 0.0, d_vt_oprev);
        double h_pr[4]{0.0, 0.0, 0.0, 0.0};
        d_scalars_.download(h_pr, 4, ctx.stream());
        FERMINET_CUDA_CHECK(cudaMemcpyAsync(h_vt_oprev.data(), d_vt_oprev, B * sizeof(double),
                                            cudaMemcpyDeviceToHost, ctx.stream()));
        ctx.synchronize();
        prev_d_norm_sq = h_pr[0];
        h_dots[0] = h_pr[1];
        h_dots[1] = h_pr[2];
        h_dots[2] = h_pr[3];
      }
      double lam_ref = lambda_safe;
      if (use_ms_sr) {
        if (last_ms_lambda_ > 0.0) {
          lam_ref = last_ms_lambda_;
        } else {
          const auto sh0 = robust_detail::build_ms_sr_shifts_host(
              h_sigma, cfg_.robust.ms_sr_k, cfg_.robust.ms_sr_lambda_min, lambda_safe);
          lam_ref = sh0[sh0.size() / 2];
        }
      }
      const auto pr = robust_detail::compute_prime_sr_momentum_host(
          h_sigma, h_vt_oprev, prev_d_norm_sq, h_dots[0], h_dots[1], h_dots[2], lam_ref, prime_mu_,
          cfg_.robust);
      mu_t = pr.mu_new;
      prime_mu_ = pr.mu_new;
      prime_rho_range = pr.rho_range;
      prime_cos_theta = pr.cos_theta;
      prime_d_eff = pr.d_eff;
      need_o_prev = need_o_prev && (mu_t != 0.0);
    }

    build_dual_rhs_f64_kernel<T><<<b_blk, kBlockThreads, 0, ctx.stream()>>>(
        d_eps_bar_b_.data(), d_proj_bk_.data(), d_proj_bk_.data() + B, B, mu_t, need_o_prev,
        use_gauge, d_rhs_f64_.data());
    FERMINET_CUDA_LAUNCH_CHECK();

    if (use_ms_sr) {
      DeviceArenaScope ms_scope(ctx.arena());
      double* d_rhs_c = ctx.arena().alloc<double>(B);
      if (use_gauge) {
        robust_detail::launch_extract_strided_f64(ctx, 
            d_rhs_f64_.data(), B, 2, 0, d_rhs_c);
      } else {
        FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_rhs_c, d_rhs_f64_.data(), B * sizeof(double),
                                            cudaMemcpyDeviceToDevice, ctx.stream()));
      }
      const auto ms = robust_detail::run_ms_sr_eigenspace_f64(
          ctx, d_G_chol_f64_.data(), d_eigvals_f64_.data(), h_sigma, d_rhs_c, B, lambda_safe,
          cfg_.robust, d_rhs_f64_.data(), use_gauge ? 2 : 1);
      lambda_safe = ms.lambda_bar;
      damping_reported = ms.lambda_bar;
      last_ms_lambda_ = ms.lambda_bar;
      ms_sr_lambda_bar = ms.lambda_bar;

      if (use_gauge) {
        double* d_h_col = ctx.arena().alloc<double>(B);
        double* d_vt_h = ctx.arena().alloc<double>(B);
        double* d_Vs = ctx.arena().alloc<double>(B * B);
        robust_detail::launch_extract_strided_f64(ctx, 
            d_rhs_f64_.data(), B, 2, 1, d_h_col);
        launch_scale_eigvecs_inv_f64(ctx, 
            d_G_chol_f64_.data(), d_eigvals_f64_.data(), d_Vs, B, 1.0, 0.0, lambda_safe);
        blas::gemv<double>(ctx, blas::Transpose::kTrans, B, B, 1.0, d_G_chol_f64_.data(), B,
                           d_h_col, 0.0, d_vt_h);
        blas::gemv<double>(ctx, blas::Transpose::kNoTrans, B, B, 1.0, d_Vs, B, d_vt_h, 0.0,
                           d_h_col);
        robust_detail::launch_scatter_strided_f64(ctx, 
            d_h_col, B, 2, 1, d_rhs_f64_.data());
      }
    } else {
      DeviceArenaScope eig_scope(ctx.arena());
      double* d_vt_rhs = ctx.arena().alloc<double>(B * k_rhs);
      double* d_Vs = ctx.arena().alloc<double>(B * B);
      launch_scale_eigvecs_inv_f64(ctx, 
          d_G_chol_f64_.data(), d_eigvals_f64_.data(), d_Vs, B, 1.0, 0.0, lambda_safe);
      blas::gemm<double>(ctx, blas::Transpose::kTrans, blas::Transpose::kNoTrans, B, k_rhs, B, 1.0,
                         d_G_chol_f64_.data(), B, d_rhs_f64_.data(), k_rhs, 0.0, d_vt_rhs, k_rhs);
      blas::gemm<double>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kNoTrans, B, k_rhs, B,
                         1.0, d_Vs, B, d_vt_rhs, k_rhs, 0.0, d_rhs_f64_.data(), k_rhs);
    }
  } else {
    build_dual_rhs_f64_kernel<T><<<b_blk, kBlockThreads, 0, ctx.stream()>>>(
        d_eps_bar_b_.data(), d_proj_bk_.data(), d_proj_bk_.data() + B, B, mu_t, need_o_prev,
        use_gauge, d_rhs_f64_.data());
    FERMINET_CUDA_LAUNCH_CHECK();

    if constexpr (std::is_same_v<T, float>) {
      if (cfg_.gram.solver == ferminet::opt::SolverType::Cholesky && B >= 128) {
        d_G_chol_f32 = ctx.arena().alloc<float>(B * B);
        cast_vec_kernel<double, float><<<bb_blk, kBlockThreads, 0, ctx.stream()>>>(
            d_G_chol_f64_.data(), d_G_chol_f32, B * B);
        FERMINET_CUDA_LAUNCH_CHECK();
        {
          DeviceArenaScope work_s(ctx.arena());
          const int bi = static_cast<int>(B);
          int lwork = 0;
          FERMINET_CUSOLVER_CHECK(cusolverDnSpotrf_bufferSize(
              ctx.cusolver(), CUBLAS_FILL_MODE_UPPER, bi, d_G_chol_f32, bi, &lwork));
          float* d_work = ctx.arena().alloc<float>(static_cast<std::size_t>(std::max(lwork, 1)));
          FERMINET_CUSOLVER_CHECK(cusolverDnSpotrf(ctx.cusolver(), CUBLAS_FILL_MODE_UPPER, bi,
                                                   d_G_chol_f32, bi, d_work, lwork, d_info_.data()));
        }
        const float min_piv_f32 = static_cast<float>(0.5 * std::sqrt(lambda_safe));
        check_chol_lower_f32_single_kernel<<<1, kBlockThreads, 0, ctx.stream()>>>(
            d_G_chol_f32, B, min_piv_f32, d_info_.data(), d_info_.data() + 1);
        FERMINET_CUDA_LAUNCH_CHECK();
        int h_ok = 0;
        FERMINET_CUDA_CHECK(cudaMemcpyAsync(&h_ok, d_info_.data() + 1, sizeof(int),
                                            cudaMemcpyDeviceToHost, ctx.stream()));
        ctx.synchronize();
        if (h_ok == 1) {
          used_cholesky = true;
          used_f32_cholesky = true;
          solve_f32_refined_f64(d_rhs_f64_.data(), k_rhs);
        }
      }
    }

    if (!used_cholesky && cfg_.gram.solver == ferminet::opt::SolverType::Cholesky) {
      DeviceArenaScope scope(ctx.arena());
      const int bi = static_cast<int>(B);
      int lwork = 0;
      FERMINET_CUSOLVER_CHECK(cusolverDnDpotrf_bufferSize(
          ctx.cusolver(), CUBLAS_FILL_MODE_UPPER, bi, d_G_chol_f64_.data(), bi, &lwork));
      double* d_work = ctx.arena().alloc<double>(static_cast<std::size_t>(std::max(lwork, 1)));
      FERMINET_CUSOLVER_CHECK(cusolverDnDpotrf(ctx.cusolver(), CUBLAS_FILL_MODE_UPPER, bi,
                                               d_G_chol_f64_.data(), bi, d_work, lwork,
                                               d_info_.data()));
      const double min_pivot = 0.5 * std::sqrt(lambda_safe);
      launch_check_chol_lower_f64(ctx, 
          d_G_chol_f64_.data(), B, min_pivot, d_info_.data(), d_info_.data() + 1);
      int h_ok = 0;
      FERMINET_CUDA_CHECK(cudaMemcpyAsync(&h_ok, d_info_.data() + 1, sizeof(int),
                                          cudaMemcpyDeviceToHost, ctx.stream()));
      ctx.synchronize();
      if (h_ok == 1) {
        used_cholesky = true;
        const double one = 1.0;
        const int kr = static_cast<int>(k_rhs);
        if (k_rhs == 1) {
          FERMINET_CUSOLVER_CHECK(cusolverDnDpotrs(ctx.cusolver(), CUBLAS_FILL_MODE_UPPER, bi, 1,
                                                   d_G_chol_f64_.data(), bi, d_rhs_f64_.data(), bi,
                                                   d_info_.data()));
        } else {
          FERMINET_CUBLAS_CHECK(cublasDtrsm(ctx.cublas(), CUBLAS_SIDE_RIGHT, CUBLAS_FILL_MODE_UPPER,
                                            CUBLAS_OP_N, CUBLAS_DIAG_NON_UNIT, kr, bi, &one,
                                            d_G_chol_f64_.data(), bi, d_rhs_f64_.data(), kr));
          FERMINET_CUBLAS_CHECK(cublasDtrsm(ctx.cublas(), CUBLAS_SIDE_RIGHT, CUBLAS_FILL_MODE_UPPER,
                                            CUBLAS_OP_T, CUBLAS_DIAG_NON_UNIT, kr, bi, &one,
                                            d_G_chol_f64_.data(), bi, d_rhs_f64_.data(), kr));
        }
      }
    }

    if (!used_cholesky) {
      d_eigvals_f64_.resize(B, false, ctx.stream());
      blas::syevd_device<double>(ctx, ConstDeviceMatrixView<double>(d_G_f64_.data(), B, B, B),
                                 d_eigvals_f64_.data(),
                                 DeviceMatrixView<double>(d_G_chol_f64_.data(), B, B, B));
      DeviceArenaScope scope(ctx.arena());
      double* d_vt_rhs = ctx.arena().alloc<double>(B * k_rhs);
      double* d_Vs = ctx.arena().alloc<double>(B * B);
      launch_scale_eigvecs_inv_f64(ctx, 
          d_G_chol_f64_.data(), d_eigvals_f64_.data(), d_Vs, B, 1.0, 0.0, lambda_safe);
      blas::gemm<double>(ctx, blas::Transpose::kTrans, blas::Transpose::kNoTrans, B, k_rhs, B, 1.0,
                         d_G_chol_f64_.data(), B, d_rhs_f64_.data(), k_rhs, 0.0, d_vt_rhs, k_rhs);
      blas::gemm<double>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kNoTrans, B, k_rhs, B,
                         1.0, d_Vs, B, d_vt_rhs, k_rhs, 0.0, d_rhs_f64_.data(), k_rhs);
    }
  }

  // Extract FP64 `dual_c` column & cast `[dual_c, u_re]` to contiguous planes `[0..B)`, `[B..2B)`:
  double u_re_re = 0.0;
  {
    DeviceArenaScope scope(ctx.arena());
    double* d_c_col_f64 = ctx.arena().alloc<double>(B);
    extract_dual_sol_and_cast_kernel<T><<<1, kBlockThreads, 0, ctx.stream()>>>(
        d_rhs_f64_.data(), B, use_gauge, d_c_col_f64, d_dual_bk_.data(), d_dual_bk_.data() + B,
        d_scalars_.data());
    FERMINET_CUDA_LAUNCH_CHECK();

    // Exact FP64 `o_bar_phi = mu_t * o_prev + G_c * dual_c` (avoids FP32 cancellation!):
    blas::gemv<double>(ctx, blas::Transpose::kNoTrans, B, B, 1.0, d_G_f64_.data(), B, d_c_col_f64,
                       0.0, d_o_bar_phi_f64_.data());
    if (need_o_prev) {
      add_mu_oprev_f64_kernel<T><<<b_blk, kBlockThreads, 0, ctx.stream()>>>(
          d_o_bar_phi_f64_.data(), d_proj_bk_.data(), B, mu_t);
      FERMINET_CUDA_LAUNCH_CHECK();
    }
    if (use_gauge) {
      d_scalars_.download(&u_re_re, 1, ctx.stream());
    }
  }

  // ---------------------------------------------------------------------------
  // #4. Optional FS-SGLD: draw z ~ N(0, I_B), solve c_noise = (G_c + lam I)^{-1} z
  //     reusing existing factor, and merge into the SINGLE `O_tilde^T` lift below!
  // ---------------------------------------------------------------------------
  double fs_noise_radius = 0.0;
  if (cfg_.robust.fs_sgld && sgdr.sigma_fs > 0.0 && nc_eff > 0.0 && B > 0) {
    fs_noise_radius = sgdr.sigma_fs * std::sqrt(nc_eff);
    if (cfg_.robust.fs_sgld_max_radius > 0.0) {
      fs_noise_radius = std::min(fs_noise_radius, cfg_.robust.fs_sgld_max_radius);
    }
  }
  const bool do_fs_sgld = (fs_noise_radius > 1.0e-15);
  double* d_z_noise_f64 = nullptr;
  double* d_c_noise_f64 = nullptr;
  if (do_fs_sgld) {
    d_z_noise_f64 = ctx.arena().alloc<double>(B);
    d_c_noise_f64 = ctx.arena().alloc<double>(B);
    double* h_z = ctx.staging_ptr<double>(B);
    core::PCG64 noise_rng = core::PCG64::for_walker(
        cfg_.robust.fs_sgld_seed ^ (rng_seed_ * 0x9E3779B97F4A7C15ULL),
        static_cast<std::uint64_t>(t), 0x561DULL);
    for (std::size_t b = 0; b < B; ++b) h_z[b] = noise_rng.normal();
    FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_z_noise_f64, h_z, B * sizeof(double),
                                        cudaMemcpyHostToDevice, ctx.stream()));
    ctx.synchronize();
    FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_c_noise_f64, d_z_noise_f64, B * sizeof(double),
                                        cudaMemcpyDeviceToDevice, ctx.stream()));
    const int bi = static_cast<int>(B);
    if (used_f32_cholesky) {
      solve_f32_refined_f64(d_c_noise_f64, 1);
    } else if (used_cholesky) {
      FERMINET_CUSOLVER_CHECK(cusolverDnDpotrs(ctx.cusolver(), CUBLAS_FILL_MODE_UPPER, bi, 1,
                                               d_G_chol_f64_.data(), bi, d_c_noise_f64, bi,
                                               d_info_.data()));
    } else {
      DeviceArenaScope n_scope(ctx.arena());
      double* d_vt_z = ctx.arena().alloc<double>(B);
      double* d_Vs = ctx.arena().alloc<double>(B * B);
      launch_scale_eigvecs_inv_f64(ctx, 
          d_G_chol_f64_.data(), d_eigvals_f64_.data(), d_Vs, B, 1.0, 0.0, lambda_safe);
      blas::gemv<double>(ctx, blas::Transpose::kTrans, B, B, 1.0, d_G_chol_f64_.data(), B,
                         d_c_noise_f64, 0.0, d_vt_z);
      blas::gemv<double>(ctx, blas::Transpose::kNoTrans, B, B, 1.0, d_Vs, B, d_vt_z, 0.0,
                         d_c_noise_f64);
    }
    cast_vec_kernel<double, T>
        <<<b_blk, kBlockThreads, 0, ctx.stream()>>>(d_c_noise_f64, d_dual_bk_.data() + k_rhs * B, B);
        FERMINET_CUDA_LAUNCH_CHECK();
  }

  // Back-project `[dual_c, (u_re), (c_noise)]` in ONE single pass over `O_tilde`!
  const std::size_t n_lift = k_rhs + (do_fs_sgld ? 1 : 0);
  d_backproj_pk_.resize(P * std::max<std::size_t>(n_lift, 2), false, ctx.stream());
  eff_mul_otilde_T(ConstDeviceMatrixView<T>(d_dual_bk_.data(), n_lift, B, B),
                   DeviceMatrixView<T>(d_backproj_pk_.data(), n_lift, P, P));

  // Assemble `phi_new` (`d_work_p1_`) and gauge vector `vg_re` (`d_work_p2_`):
  double gauge_denom = 1.0;
  double gauge_alpha_norm_sq = 0.0;
  {
    DeviceArenaScope scope(ctx.arena());
    const unsigned int nb = calc_reduce_blocks(P);
    double* d_part = ctx.arena().alloc<double>(2 * nb);
    spring_assemble_phi_and_gauge_partials_kernel<T><<<nb, kBlockThreads, 0, ctx.stream()>>>(
        d_phi_.data(), d_D_inv_sqrt_.data(), d_mu_active, d_backproj_pk_.data(),
        d_backproj_pk_.data() + P, P, mu_t, use_gauge, d_work_p1_.data(), d_work_p2_.data(), d_part);
    FERMINET_CUDA_LAUNCH_CHECK();
    if (use_gauge) {
      launch_reduce_finalize_f64(ctx, d_part, nb, 2,
                                                                        d_scalars_.data());
      double h_gm[2]{0.0, 0.0};  // [z_re_re, mu_dot_phi]
      d_scalars_.download(h_gm, 2, ctx.stream());
      ctx.synchronize();
      gauge_denom = std::max(lambda_safe / cfg_.gram.mean_score_weight + lambda_safe * u_re_re +
                                 h_gm[0],
                             1.0e-30);
      const double alpha = h_gm[1] / gauge_denom;
      gauge_alpha_norm_sq = alpha * alpha;
      blas::axpy<T>(ctx, P, static_cast<T>(-alpha), d_work_p2_.data(), d_work_p1_.data());
      apply_gauge_to_obar_f64_kernel<T><<<b_blk, kBlockThreads, 0, ctx.stream()>>>(
          d_o_bar_phi_f64_.data(), d_rhs_f64_.data(), B, -lambda_safe * alpha);
      FERMINET_CUDA_LAUNCH_CHECK();
    }
  }

  // Finish FS-SGLD noise vector `xi_t` (+ gauge lock) & exact O(B) FS norm `||O_bar xi_t||_2`:
  T* d_xi_noise = nullptr;
  double fs_noise_scale = 0.0;
  double actual_fs_sgld_radius = 0.0;
  if (do_fs_sgld && P > 0) {
    d_xi_noise = ctx.arena().alloc<T>(P);
    robust_detail::spring_scale_noise_xi_kernel<T><<<p_blk, kBlockThreads, 0, ctx.stream()>>>(
        d_D_inv_sqrt_.data(), d_backproj_pk_.data() + k_rhs * P, P, d_xi_noise);
    FERMINET_CUDA_LAUNCH_CHECK();
    double alpha_noise = 0.0;
    if (use_gauge) {
      const double mu_dot_xi = dot_fp64_to_host<T>(ctx, P, d_mu_active, d_xi_noise, d_scalars_);
      alpha_noise = mu_dot_xi / gauge_denom;
      blas::axpy<T>(ctx, P, static_cast<T>(-alpha_noise), d_work_p2_.data(), d_xi_noise);
    }
    robust_detail::launch_spring_noise_obar_norm_f64(
        ctx, d_z_noise_f64, d_c_noise_f64, use_gauge ? d_rhs_f64_.data() : nullptr, B, lambda_safe,
        use_gauge, -lambda_safe * alpha_noise, d_scalars_.data());
    double xi_obar_sq = 0.0;
    d_scalars_.download(&xi_obar_sq, 1, ctx.stream());
    ctx.synchronize();
    const double xi_obar_norm = std::sqrt(std::max(xi_obar_sq, 0.0));
    if (std::isfinite(xi_obar_norm) && xi_obar_norm > 1.0e-30) {
      fs_noise_scale = fs_noise_radius / xi_obar_norm;
      actual_fs_sgld_radius = fs_noise_radius;
    }
  }

  // Dual trust-region norms `(fs_norm_sq, precond_norm_sq, phi_norm_sq)` in FP64:
  double fs_norm_sq = 0.0, precond_norm_sq = 0.0, phi_norm_sq = 0.0;
  {
    DeviceArenaScope scope(ctx.arena());
    const unsigned int nb_b = calc_reduce_blocks(B);
    const unsigned int nb_p = calc_reduce_blocks(P);
    double* d_part_b = ctx.arena().alloc<double>(nb_b);
    double* d_part_p = ctx.arena().alloc<double>(2 * nb_p);
    dot_partials_f64_kernel<double>
        <<<nb_b, kBlockThreads, 0, ctx.stream()>>>(d_o_bar_phi_f64_.data(), nullptr, B, d_part_b);
        FERMINET_CUDA_LAUNCH_CHECK();
    spring_phi_norms_partials_kernel<T>
        <<<nb_p, kBlockThreads, 0, ctx.stream()>>>(d_work_p1_.data(), d_D_.data(), P, d_part_p);
        FERMINET_CUDA_LAUNCH_CHECK();
    launch_reduce_finalize_f64(ctx, d_part_b, nb_b, 1,
                                                                      d_scalars_.data());
    launch_reduce_finalize_f64(ctx, d_part_p, nb_p, 2,
                                                                      d_scalars_.data() + 1);
    double h_norms[3]{0.0, 0.0, 0.0};
    d_scalars_.download(h_norms, 3, ctx.stream());
    ctx.synchronize();
    fs_norm_sq = h_norms[0];
    precond_norm_sq = h_norms[1];
    phi_norm_sq = h_norms[2];
  }

  const ferminet::opt::TrustRegionResult tr = ferminet::opt::compute_trust_region_scale(
      eff_lr, nc_eff, cfg_.trust_region_metric, fs_norm_sq, precond_norm_sq,
      phi_norm_sq);

  // Optional Decoupled / Nullspace Weight Decay (reusing already-factored FP64 `(G_c + lam I)`!):
  DeviceArenaScope wd_scope(ctx.arena());
  T* d_v_wd = nullptr;
  double wd_coeff = 0.0;
  if (cfg_.weight_decay > 0.0 && cfg_.weight_decay_mode != ferminet::opt::WeightDecayMode::None) {
    wd_coeff = std::min(eff_lr * cfg_.weight_decay, 0.5);
    T* d_w_wd = ctx.arena().alloc<T>(P);
    d_v_wd = ctx.arena().alloc<T>(P);
    if (cfg_.weight_decay_mode == ferminet::opt::WeightDecayMode::NullspaceSpherical) {
      build_spherical_isotropy_target_gpu<T>(ctx, d_params_inout, blocks_, P, d_w_wd);
    } else {
      const bool use_anchor =
          (cfg_.weight_decay_mode == ferminet::opt::WeightDecayMode::NullspaceAnchor &&
           d_anchor_params_.size() == P);
      build_wd_target_kernel<T><<<p_blk, kBlockThreads, 0, ctx.stream()>>>(
          d_params_inout, d_wd_mask_.data(), d_anchor_params_.data(), use_anchor, P, d_w_wd);
      FERMINET_CUDA_LAUNCH_CHECK();
    }

    if (cfg_.weight_decay_mode == ferminet::opt::WeightDecayMode::Decoupled) {
      FERMINET_CUDA_CHECK(
          cudaMemcpyAsync(d_v_wd, d_w_wd, P * sizeof(T), cudaMemcpyDeviceToDevice, ctx.stream()));
    } else {
      T* d_qw_t = ctx.arena().alloc<T>(B);
      double* d_cw_f64 = ctx.arena().alloc<double>(B);
      T* d_cw_t = ctx.arena().alloc<T>(B);
      T* d_ot_cw = ctx.arena().alloc<T>(P);
      eff_mul_o_bar(d_w_wd, d_qw_t);

      cast_vec_kernel<T, double><<<b_blk, kBlockThreads, 0, ctx.stream()>>>(d_qw_t, d_cw_f64, B);
      FERMINET_CUDA_LAUNCH_CHECK();
      const int bi = static_cast<int>(B);
      if (used_f32_cholesky) {
        solve_f32_refined_f64(d_cw_f64, 1);
      } else if (used_cholesky) {
        FERMINET_CUSOLVER_CHECK(cusolverDnDpotrs(ctx.cusolver(), CUBLAS_FILL_MODE_UPPER, bi, 1,
                                                 d_G_chol_f64_.data(), bi, d_cw_f64, bi,
                                                 d_info_.data()));
      } else {
        double* d_vt_q = ctx.arena().alloc<double>(B);
        double* d_Vs = ctx.arena().alloc<double>(B * B);
        launch_scale_eigvecs_inv_f64(ctx, 
            d_G_chol_f64_.data(), d_eigvals_f64_.data(), d_Vs, B, 1.0, 0.0, lambda_safe);
        blas::gemv<double>(ctx, blas::Transpose::kTrans, B, B, 1.0, d_G_chol_f64_.data(), B,
                           d_cw_f64, 0.0, d_vt_q);
        blas::gemv<double>(ctx, blas::Transpose::kNoTrans, B, B, 1.0, d_Vs, B, d_vt_q, 0.0,
                           d_cw_f64);
      }
      cast_vec_kernel<double, T><<<b_blk, kBlockThreads, 0, ctx.stream()>>>(d_cw_f64, d_cw_t, B);
      FERMINET_CUDA_LAUNCH_CHECK();
      eff_mul_otilde_T(ConstDeviceMatrixView<T>(d_cw_t, 1, B, B),
                       DeviceMatrixView<T>(d_ot_cw, 1, P, P));
      compute_nullspace_sub_kernel<T><<<p_blk, kBlockThreads, 0, ctx.stream()>>>(
          d_w_wd, d_D_inv_sqrt_.data(), d_ot_cw, P, d_v_wd);
      FERMINET_CUDA_LAUNCH_CHECK();
      if (use_gauge) {
        const double rhs_wd = dot_fp64_to_host<T>(ctx, P, d_mu_active, d_v_wd, d_scalars_);
        const double alpha_wd = rhs_wd / gauge_denom;
        blas::axpy<T>(ctx, P, static_cast<T>(-alpha_wd), d_work_p2_.data(), d_v_wd);
      }
    }
  }

  // NaN Rollback Guard:
  int h_bad = (!std::isfinite(loss_re) || !std::isfinite(tr.step_norm)) ? 1 : 0;
  if (h_bad == 0 && P > 0) {
    FERMINET_CUDA_CHECK(cudaMemsetAsync(d_info_.data(), 0, sizeof(int), ctx.stream()));
    const unsigned int nb = calc_reduce_blocks(P);
    check_all_finite_kernel<T>
        <<<nb, kBlockThreads, 0, ctx.stream()>>>(d_work_p1_.data(), P, d_info_.data());
        FERMINET_CUDA_LAUNCH_CHECK();
    if (d_v_wd != nullptr) {
      check_all_finite_kernel<T>
          <<<nb, kBlockThreads, 0, ctx.stream()>>>(d_v_wd, P, d_info_.data());
          FERMINET_CUDA_LAUNCH_CHECK();
    }
    if (d_xi_noise != nullptr && fs_noise_scale != 0.0) {
      check_all_finite_kernel<T>
          <<<nb, kBlockThreads, 0, ctx.stream()>>>(d_xi_noise, P, d_info_.data());
          FERMINET_CUDA_LAUNCH_CHECK();
    }
    FERMINET_CUDA_CHECK(
        cudaMemcpyAsync(&h_bad, d_info_.data(), sizeof(int), cudaMemcpyDeviceToHost, ctx.stream()));
    ctx.synchronize();
  }

  ferminet::opt::OptimizerStepStats stats;
  stats.step = t;
  stats.loss_re = loss_re;
  stats.variance = variance;
  stats.learning_rate = eff_lr;
  stats.damping = damping_reported;
  stats.momentum = mu_t;
  stats.trust_scale = tr.trust_scale;
  stats.norm_constraint = nc_eff;
  stats.step_norm = tr.step_norm;
  stats.fs_norm_sq = fs_norm_sq;
  stats.precond_norm_sq = precond_norm_sq;
  stats.phi_norm_sq = phi_norm_sq;
  stats.gram_trace_mean = gram_trace_mean;
  stats.gauge_alpha_norm_sq = gauge_alpha_norm_sq;
  stats.ps_clip_ess_ratio = ps_clip_ess_ratio;
  stats.prime_rho_range = prime_rho_range;
  stats.prime_cos_theta = prime_cos_theta;
  stats.prime_d_eff = prime_d_eff;
  stats.ms_sr_lambda_bar = ms_sr_lambda_bar;
  stats.fs_sgld_radius = actual_fs_sgld_radius;
  stats.r2_r_spike = r2_state_.initialized ? r2_state_.last_r_spike : 1.0;
  stats.r2_r_prog = r2_state_.initialized ? r2_state_.last_r_prog : 1.0;

  if (h_bad == 0) {
    const double scale_1 = -eff_lr * tr.trust_scale;
    const double mom_scale = cfg_.constrain_momentum ? tr.trust_scale : 1.0;
    if (d_xi_noise != nullptr && fs_noise_scale != 0.0) {
      robust_detail::spring_apply_step_with_noise_kernel<T>
          <<<p_blk, kBlockThreads, 0, ctx.stream()>>>(d_params_inout, d_phi_.data(),
                                                      d_work_p1_.data(), d_v_wd, d_xi_noise, P,
                                                      scale_1, wd_coeff, fs_noise_scale, mom_scale);
          FERMINET_CUDA_LAUNCH_CHECK();
    } else {
      spring_apply_step_kernel<T><<<p_blk, kBlockThreads, 0, ctx.stream()>>>(
          d_params_inout, d_phi_.data(), d_work_p1_.data(), d_v_wd, P, scale_1, wd_coeff,
          mom_scale);
      FERMINET_CUDA_LAUNCH_CHECK();
    }
  } else {
    FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_diag_ema_.data(), d_ema_backup_.data(),
                                        P * sizeof(double), cudaMemcpyDeviceToDevice,
                                        ctx.stream()));
    adaptive_var_ = adaptive_var_backup;
    r2_state_ = r2_state_backup;
    prime_mu_ = prime_mu_backup;
    last_ms_lambda_ = last_ms_lambda_backup;
    stats.nan_rolled_back = true;
  }

  ++step_;
  return stats;
}

template <typename T>
ferminet::opt::OptimizerStepStats GpuSpringOptimizer<T>::step_from_centered_energy_inplace(
    CudaContext& ctx,
    T* d_params_inout,
    DeviceMatrixView<T> d_O_inout,
    const T* d_eps_bar,
    double loss_re,
    double variance,
    const T* d_walker_weights,
    const T* d_raw_local_energy) {
  const std::size_t B = d_O_inout.rows();
  const std::size_t P = d_O_inout.cols();
  if (!initialized_) {
    if (num_params_ > 0 && P != num_params_) {
      throw std::invalid_argument("GpuSpringOptimizer: num_params mismatch");
    }
    init(ctx, P, d_params_inout);
  } else if (num_params_ != P || d_phi_.size() != P) {
    throw std::invalid_argument("GpuSpringOptimizer: num_params mismatch");
  }
  if (B == 0 || P == 0) return ferminet::opt::OptimizerStepStats{};

  const std::int64_t t = step_;
  const auto sgdr =
      ferminet::opt::eval_sgdr_schedule(t, cfg_.robust.total_iterations, cfg_.robust);
  const double eff_lr = cfg_.lr.eval(t) * cfg_.step_scale * sgdr.lr_mult;
  const double mu_t = cfg_.momentum.eval(t);
  const bool need_o_prev = (mu_t != 0.0) || (cfg_.robust.prime_momentum && t > 0);
  const bool use_gauge = (cfg_.gram.mean_score_weight > 0.0);

  if (d_eps_bar != d_eps_bar_b_.data()) {
    d_eps_bar_b_.resize(B, false, ctx.stream());
    FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_eps_bar_b_.data(), d_eps_bar, B * sizeof(T),
                                        cudaMemcpyDeviceToDevice, ctx.stream()));
  }
  if (d_weights_b_.size() != B || d_walker_weights == nullptr ||
      d_walker_weights != d_weights_b_.data()) {
    d_weights_b_.resize(B, false, ctx.stream());
    init_normalized_weights_kernel<T>
        <<<1, kBlockThreads, 0, ctx.stream()>>>(d_walker_weights, d_weights_b_.data(), B);
        FERMINET_CUDA_LAUNCH_CHECK();
  }
  d_sqrt_weights_b_.resize(B, false, ctx.stream());
  if constexpr (std::is_same_v<T, double>) {
    d_w_ratio_b_.resize(B, false, ctx.stream());
  }
  precompute_walker_weight_tables_kernel<T><<<1, kBlockThreads, 0, ctx.stream()>>>(
      d_weights_b_.data(), d_sqrt_weights_b_.data(),
      std::is_same_v<T, double> ? d_w_ratio_b_.data() : nullptr, B);
  FERMINET_CUDA_LAUNCH_CHECK();

  // 1. Coalesced column stats & `m2` + FP64 EMA update:
  const double gamma_f = cfg_.precond.ema_decay;
  const double bias_corr = std::max(1.0 - std::pow(gamma_f, static_cast<double>(t + 1)), 1.0e-8);
  const unsigned int p_blk = static_cast<unsigned int>((P + kBlockThreads - 1) / kBlockThreads);
  spring_col_stats_ema_kernel<T><<<p_blk, kBlockThreads, 0, ctx.stream()>>>(
      d_O_inout, d_weights_b_.data(), d_w_ratio_b_.data(), gamma_f, 1.0 / bias_corr, d_mu_.data(),
      d_batch_diag_.data(), d_diag_ema_.data(), d_ema_backup_.data(), d_f_eff_.data());
  FERMINET_CUDA_LAUNCH_CHECK();

  if (cfg_.precond.per_leaf_rms && !precond_leaves_.empty()) {
    spring_per_leaf_rms_kernel<GpuLeafSpan>
        <<<static_cast<unsigned int>(precond_leaves_.size()), kBlockThreads, 0, ctx.stream()>>>(
            d_f_eff_.data(), d_precond_leaves_.data(), precond_leaves_.size());
        FERMINET_CUDA_LAUNCH_CHECK();
  }

  // 2. Diagonal preconditioner `(D, D^{-1/2})`, `gram_trace`, `d_sqrt_prev`, `m_tilde`:
  double gram_trace = 0.0;
  {
    DeviceArenaScope scope(ctx.arena());
    const unsigned int nb = calc_reduce_blocks(P);
    double* d_part = ctx.arena().alloc<double>(nb);
    double inv_d_mean = 1.0;
    const double* d_src_for_precond = d_f_eff_.data();

    // Exact FP64 sum of `f_eff` when normalizing:
    if (cfg_.precond.beta != 0.0 && cfg_.precond.normalize) {
      double* d_draw = ctx.arena().alloc<double>(P);
      spring_d_raw_partials_kernel<<<nb, kBlockThreads, 0, ctx.stream()>>>(
          d_f_eff_.data(), d_draw, P, true, 1.0, 0.0, 1.0, d_part);
      FERMINET_CUDA_LAUNCH_CHECK();
      launch_reduce_finalize_f64(ctx, d_part, nb, 1,
                                                                        d_scalars_.data());
      double f_sum = 0.0;
      d_scalars_.download(&f_sum, 1, ctx.stream());
      ctx.synchronize();
      const double f_mean = f_sum / static_cast<double>(P);
      const bool use_rel = (f_mean > 1.0e-30);
      const double inv_f_mean = use_rel ? (1.0 / f_mean) : 1.0;

      spring_d_raw_partials_kernel<<<nb, kBlockThreads, 0, ctx.stream()>>>(
          d_f_eff_.data(), d_draw, P, use_rel, inv_f_mean, cfg_.precond.eps, cfg_.precond.beta,
          d_part);
      FERMINET_CUDA_LAUNCH_CHECK();
      launch_reduce_finalize_f64(ctx, d_part, nb, 1,
                                                                        d_scalars_.data());
      double d_raw_sum = 0.0;
      d_scalars_.download(&d_raw_sum, 1, ctx.stream());
      ctx.synchronize();
      inv_d_mean = 1.0 / std::max(d_raw_sum / static_cast<double>(P), 1.0e-30);
      d_src_for_precond = d_draw;
    }

    spring_finalize_precond_partials_kernel<T><<<nb, kBlockThreads, 0, ctx.stream()>>>(
        d_src_for_precond, d_batch_diag_.data(), d_phi_.data(), d_mu_.data(), P, cfg_.precond.beta,
        cfg_.precond.normalize, inv_d_mean, cfg_.precond.eps, need_o_prev, use_gauge, d_D_.data(),
        d_D_inv_sqrt_.data(), d_work_p1_.data(), d_work_p2_.data(), d_part);
    FERMINET_CUDA_LAUNCH_CHECK();
    launch_reduce_finalize_f64(ctx, d_part, nb, 1,
                                                                      d_scalars_.data());
    d_scalars_.download(&gram_trace, 1, ctx.stream());
    ctx.synchronize();
  }

  // 3. Center & scale `d_O_inout` IN-PLACE into `O_tilde` (`0` extra `[B, P]` VRAM!):
  {
    const dim3 grid(p_blk, static_cast<unsigned int>(B));
    spring_center_scale_otilde_kernel<T><<<grid, kBlockThreads, 0, ctx.stream()>>>(
        d_O_inout, d_sqrt_weights_b_.data(), d_mu_.data(), d_D_inv_sqrt_.data(), d_O_inout);
    FERMINET_CUDA_LAUNCH_CHECK();
  }

  // 4. Project `o_prev = O_tilde * d_sqrt_prev` (`[0..B)`) and `h_re = O_tilde * m_tilde` (`[B..2B)`)
  //    in ONE single high-occupancy coalesced pass over `O_tilde` (avoids `cublasSgemv(OP_T)` 1-SM stall!):
  d_proj_bk_.resize(2 * B, true, ctx.stream());
  if (need_o_prev || use_gauge) {
    launch_row_dots_2vec<T>(ctx, d_O_inout, need_o_prev ? d_work_p1_.data() : nullptr,
                            use_gauge ? d_work_p2_.data() : nullptr, T(0),
                            need_o_prev ? d_proj_bk_.data() : nullptr,
                            use_gauge ? (d_proj_bk_.data() + B) : nullptr);
  }

  // 5. `[B, B]` Gram `d_G_t_ = O_tilde * O_tilde^T` via Split-K / `syrk`:
  d_G_t_.resize(B * B, false, ctx.stream());
  launch_gram_syrk_fast<T>(ctx, d_O_inout.data(), B, P, d_O_inout.ld(), T(0), d_G_t_.data());

  auto mul_o_bar = [&](const T* d_vec_p, T* d_out_b) {
    DeviceArenaScope scope(ctx.arena());
    T* d_tmp = ctx.arena().alloc<T>(P);
    mul_sqrt_vec_kernel<T><<<p_blk, kBlockThreads, 0, ctx.stream()>>>(d_D_.data(), d_vec_p, d_tmp, P);
    FERMINET_CUDA_LAUNCH_CHECK();
    launch_row_dots_2vec<T>(ctx, d_O_inout, d_tmp, nullptr, T(0), d_out_b, nullptr);
  };

  auto mul_otilde_T = [&](ConstDeviceMatrixView<T> vecs_kb, DeviceMatrixView<T> out_kp) {
    // Single-pass coalesced transpose back-projection for 1, 2, or 3 vectors simultaneously!
    const bool has1 = (vecs_kb.rows() >= 2);
    const bool has2 = (vecs_kb.rows() >= 3);
    if (has2) {
      robust_detail::col_dots_1to3_kernel<T><<<p_blk, kBlockThreads, 0, ctx.stream()>>>(
          d_O_inout, vecs_kb.row_ptr(0), vecs_kb.row_ptr(1), vecs_kb.row_ptr(2), out_kp.row_ptr(0),
          out_kp.row_ptr(1), out_kp.row_ptr(2));
      FERMINET_CUDA_LAUNCH_CHECK();
    } else {
      col_dots_1or2_kernel<T><<<p_blk, kBlockThreads, 0, ctx.stream()>>>(
          d_O_inout, vecs_kb.row_ptr(0), has1 ? vecs_kb.row_ptr(1) : nullptr, out_kp.row_ptr(0),
          has1 ? out_kp.row_ptr(1) : nullptr);
      FERMINET_CUDA_LAUNCH_CHECK();
    }
  };

  return finish_gram_and_update(
      ctx, d_params_inout, B, P, loss_re, variance, eff_lr, mu_t, gram_trace, need_o_prev,
      use_gauge, mul_o_bar, mul_otilde_T, d_raw_local_energy,
      ConstDeviceMatrixView<T>(d_O_inout.data(), B, P, d_O_inout.ld()));
}

template <typename T>
ferminet::opt::OptimizerStepStats GpuSpringOptimizer<T>::step_inplace(
    CudaContext& ctx,
    T* d_params_inout,
    DeviceMatrixView<T> d_O_inout,
    const T* d_local_energy,
    const T* d_walker_weights) {
  const std::size_t B = d_O_inout.rows();
  const std::size_t P = d_O_inout.cols();
  if (!initialized_) {
    if (num_params_ > 0 && P != num_params_) {
      throw std::invalid_argument("GpuSpringOptimizer: num_params mismatch");
    }
    init(ctx, P, d_params_inout);
  } else if (num_params_ != P || d_phi_.size() != P) {
    throw std::invalid_argument("GpuSpringOptimizer: num_params mismatch");
  }
  double mean_re = 0.0, variance = 0.0;
  clip_local_energy_on_device(ctx, d_local_energy, d_walker_weights, B, mean_re, variance);
  return step_from_centered_energy_inplace(ctx, d_params_inout, d_O_inout, d_eps_bar_b_.data(),
                                           mean_re, variance, d_weights_b_.data(), d_local_energy);
}

template <typename T>
ferminet::opt::OptimizerStepStats GpuSpringOptimizer<T>::step(
    CudaContext& ctx,
    T* d_params_inout,
    ConstDeviceMatrixView<T> d_O,
    const T* d_local_energy,
    const T* d_walker_weights) {
  const std::size_t B = d_O.rows();
  const std::size_t P = d_O.cols();
  const std::size_t total_bytes = B * P * sizeof(T);
  constexpr std::size_t kMaxDenseScratchBytes = 4ULL * 1024ULL * 1024ULL * 1024ULL;  // 4 GiB

  if (total_bytes <= kMaxDenseScratchBytes) {
    d_O_tilde_scratch_.resize(B * P, false, ctx.stream());
    if (d_O.is_contiguous()) {
      FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_O_tilde_scratch_.data(), d_O.data(), total_bytes,
                                          cudaMemcpyDeviceToDevice, ctx.stream()));
    } else {
      FERMINET_CUDA_CHECK(cudaMemcpy2DAsync(
          d_O_tilde_scratch_.data(), P * sizeof(T), d_O.data(), d_O.ld() * sizeof(T),
          P * sizeof(T), B, cudaMemcpyDeviceToDevice, ctx.stream()));
    }
    return step_inplace(ctx, d_params_inout, d_O_tilde_scratch_.matrix_view(B, P), d_local_energy,
                        d_walker_weights);
  }

  // Large `[B, P]` non-destructive path: stream column shards directly from `d_O`!
  const std::size_t shard_cols =
      std::max<std::size_t>(65536, (1ULL << 30) / std::max<std::size_t>(B * sizeof(T), 1));
  return step_column_sharded(
      ctx, d_params_inout, B, P,
      [&](CudaContext& c, std::size_t c0, std::size_t nc, DeviceMatrixView<T> dst) {
        FERMINET_CUDA_CHECK(cudaMemcpy2DAsync(dst.data(), dst.ld() * sizeof(T), d_O.data() + c0,
                                              d_O.ld() * sizeof(T), nc * sizeof(T), B,
                                              cudaMemcpyDeviceToDevice, c.stream()));
      },
      d_local_energy, d_walker_weights, shard_cols);
}

template <typename T>
ferminet::opt::OptimizerStepStats GpuSpringOptimizer<T>::step_column_sharded(
    CudaContext& ctx,
    T* d_params_inout,
    std::size_t B,
    std::size_t P,
    const GpuScoreColumnShardFn<T>& shard_fn,
    const T* d_local_energy,
    const T* d_walker_weights,
    std::size_t shard_cols) {
  if (!initialized_) {
    if (num_params_ > 0 && P != num_params_) {
      throw std::invalid_argument("GpuSpringOptimizer: num_params mismatch");
    }
    init(ctx, P, d_params_inout);
  } else if (num_params_ != P || d_phi_.size() != P) {
    throw std::invalid_argument("GpuSpringOptimizer: num_params mismatch");
  }
  if (B == 0 || P == 0) return ferminet::opt::OptimizerStepStats{};

  double mean_re = 0.0, variance = 0.0;
  clip_local_energy_on_device(ctx, d_local_energy, d_walker_weights, B, mean_re, variance);
  d_sqrt_weights_b_.resize(B, false, ctx.stream());
  if constexpr (std::is_same_v<T, double>) {
    d_w_ratio_b_.resize(B, false, ctx.stream());
  }
  precompute_walker_weight_tables_kernel<T><<<1, kBlockThreads, 0, ctx.stream()>>>(
      d_weights_b_.data(), d_sqrt_weights_b_.data(),
      std::is_same_v<T, double> ? d_w_ratio_b_.data() : nullptr, B);
  FERMINET_CUDA_LAUNCH_CHECK();

  const std::int64_t t = step_;
  const auto sgdr =
      ferminet::opt::eval_sgdr_schedule(t, cfg_.robust.total_iterations, cfg_.robust);
  const double eff_lr = cfg_.lr.eval(t) * cfg_.step_scale * sgdr.lr_mult;
  const double mu_t = cfg_.momentum.eval(t);
  const bool need_o_prev = (mu_t != 0.0) || (cfg_.robust.prime_momentum && t > 0);
  const bool use_gauge = (cfg_.gram.mean_score_weight > 0.0);

  const std::size_t sc = std::min(std::max<std::size_t>(shard_cols, 1), P);
  DeviceBuffer<T> d_slab(B * sc, false, ctx.stream());

  // Pass 1: per-shard Welford stats + EMA update
  const double gamma_f = cfg_.precond.ema_decay;
  const double bias_corr = std::max(1.0 - std::pow(gamma_f, static_cast<double>(t + 1)), 1.0e-8);
  for (std::size_t c0 = 0; c0 < P; c0 += sc) {
    const std::size_t nc = std::min(sc, P - c0);
    DeviceMatrixView<T> sub(d_slab.data(), B, nc, nc);
    shard_fn(ctx, c0, nc, sub);
    const unsigned int c_blk = static_cast<unsigned int>((nc + kBlockThreads - 1) / kBlockThreads);
    spring_col_stats_ema_kernel<T><<<c_blk, kBlockThreads, 0, ctx.stream()>>>(
        sub, d_weights_b_.data(), d_w_ratio_b_.data(), gamma_f, 1.0 / bias_corr, d_mu_.data() + c0,
        d_batch_diag_.data() + c0, d_diag_ema_.data() + c0, d_ema_backup_.data() + c0,
        d_f_eff_.data() + c0);
    FERMINET_CUDA_LAUNCH_CHECK();
  }

  if (cfg_.precond.per_leaf_rms && !precond_leaves_.empty()) {
    spring_per_leaf_rms_kernel<GpuLeafSpan>
        <<<static_cast<unsigned int>(precond_leaves_.size()), kBlockThreads, 0, ctx.stream()>>>(
            d_f_eff_.data(), d_precond_leaves_.data(), precond_leaves_.size());
        FERMINET_CUDA_LAUNCH_CHECK();
  }

  double gram_trace = 0.0;
  {
    DeviceArenaScope scope(ctx.arena());
    const unsigned int nb = calc_reduce_blocks(P);
    double* d_part = ctx.arena().alloc<double>(nb);
    double inv_d_mean = 1.0;
    const double* d_src_for_precond = d_f_eff_.data();

    if (cfg_.precond.beta != 0.0 && cfg_.precond.normalize) {
      double* d_draw = ctx.arena().alloc<double>(P);
      spring_d_raw_partials_kernel<<<nb, kBlockThreads, 0, ctx.stream()>>>(
          d_f_eff_.data(), d_draw, P, true, 1.0, 0.0, 1.0, d_part);
      FERMINET_CUDA_LAUNCH_CHECK();
      launch_reduce_finalize_f64(ctx, d_part, nb, 1,
                                                                        d_scalars_.data());
      double f_sum = 0.0;
      d_scalars_.download(&f_sum, 1, ctx.stream());
      ctx.synchronize();
      const double f_mean = f_sum / static_cast<double>(P);
      const bool use_rel = (f_mean > 1.0e-30);
      const double inv_f_mean = use_rel ? (1.0 / f_mean) : 1.0;

      spring_d_raw_partials_kernel<<<nb, kBlockThreads, 0, ctx.stream()>>>(
          d_f_eff_.data(), d_draw, P, use_rel, inv_f_mean, cfg_.precond.eps, cfg_.precond.beta,
          d_part);
      FERMINET_CUDA_LAUNCH_CHECK();
      launch_reduce_finalize_f64(ctx, d_part, nb, 1,
                                                                        d_scalars_.data());
      double d_raw_sum = 0.0;
      d_scalars_.download(&d_raw_sum, 1, ctx.stream());
      ctx.synchronize();
      inv_d_mean = 1.0 / std::max(d_raw_sum / static_cast<double>(P), 1.0e-30);
      d_src_for_precond = d_draw;
    }

    spring_finalize_precond_partials_kernel<T><<<nb, kBlockThreads, 0, ctx.stream()>>>(
        d_src_for_precond, d_batch_diag_.data(), d_phi_.data(), d_mu_.data(), P, cfg_.precond.beta,
        cfg_.precond.normalize, inv_d_mean, cfg_.precond.eps, need_o_prev, use_gauge, d_D_.data(),
        d_D_inv_sqrt_.data(), d_work_p1_.data(), d_work_p2_.data(), d_part);
    FERMINET_CUDA_LAUNCH_CHECK();
    launch_reduce_finalize_f64(ctx, d_part, nb, 1,
                                                                      d_scalars_.data());
    d_scalars_.download(&gram_trace, 1, ctx.stream());
    ctx.synchronize();
  }

  // Pass 2: accumulate `[B, B]` `syrk` & `[o_prev, h_re]` across shards
  d_proj_bk_.resize(2 * B, true, ctx.stream());
  d_G_t_.resize(B * B, true, ctx.stream());

  const bool single_shard = (sc >= P);
  for (std::size_t c0 = 0; c0 < P; c0 += sc) {
    const std::size_t nc = std::min(sc, P - c0);
    DeviceMatrixView<T> sub(d_slab.data(), B, nc, nc);
    if (!single_shard) {
      shard_fn(ctx, c0, nc, sub);
    }
    const unsigned int c_blk = static_cast<unsigned int>((nc + kBlockThreads - 1) / kBlockThreads);
    const dim3 grid(c_blk, static_cast<unsigned int>(B));
    spring_center_scale_otilde_kernel<T><<<grid, kBlockThreads, 0, ctx.stream()>>>(
        sub, d_sqrt_weights_b_.data(), d_mu_.data() + c0, d_D_inv_sqrt_.data() + c0, sub);
    FERMINET_CUDA_LAUNCH_CHECK();

    const T beta = (c0 == 0) ? T(0) : T(1);
    if (need_o_prev || use_gauge) {
      launch_row_dots_2vec<T>(ctx, sub, need_o_prev ? (d_work_p1_.data() + c0) : nullptr,
                              use_gauge ? (d_work_p2_.data() + c0) : nullptr, beta,
                              need_o_prev ? d_proj_bk_.data() : nullptr,
                              use_gauge ? (d_proj_bk_.data() + B) : nullptr);
    }

    launch_gram_syrk_fast<T>(ctx, sub.data(), B, nc, nc, beta, d_G_t_.data());
  }

  auto mul_o_bar = [&](const T* d_vec_p, T* d_out_b) {
    for (std::size_t c0 = 0; c0 < P; c0 += sc) {
      const std::size_t nc = std::min(sc, P - c0);
      DeviceMatrixView<T> sub(d_slab.data(), B, nc, nc);
      if (!single_shard) {
        shard_fn(ctx, c0, nc, sub);
        const unsigned int c_blk =
            static_cast<unsigned int>((nc + kBlockThreads - 1) / kBlockThreads);
        const dim3 grid(c_blk, static_cast<unsigned int>(B));
        spring_center_scale_otilde_kernel<T><<<grid, kBlockThreads, 0, ctx.stream()>>>(
            sub, d_sqrt_weights_b_.data(), d_mu_.data() + c0, d_D_inv_sqrt_.data() + c0, sub);
        FERMINET_CUDA_LAUNCH_CHECK();
      }
      DeviceArenaScope scope(ctx.arena());
      T* d_tmp = ctx.arena().alloc<T>(nc);
      const unsigned int c_blk = static_cast<unsigned int>((nc + kBlockThreads - 1) / kBlockThreads);
      mul_sqrt_vec_kernel<T>
          <<<c_blk, kBlockThreads, 0, ctx.stream()>>>(d_D_.data() + c0, d_vec_p + c0, d_tmp, nc);
          FERMINET_CUDA_LAUNCH_CHECK();
      launch_row_dots_2vec<T>(ctx, sub, d_tmp, nullptr, (c0 == 0) ? T(0) : T(1), d_out_b, nullptr);
    }
  };

  auto mul_otilde_T = [&](ConstDeviceMatrixView<T> vecs_kb, DeviceMatrixView<T> out_kp) {
    const bool has1 = (vecs_kb.rows() >= 2);
    const bool has2 = (vecs_kb.rows() >= 3);
    for (std::size_t c0 = 0; c0 < P; c0 += sc) {
      const std::size_t nc = std::min(sc, P - c0);
      DeviceMatrixView<T> sub(d_slab.data(), B, nc, nc);
      const unsigned int c_blk = static_cast<unsigned int>((nc + kBlockThreads - 1) / kBlockThreads);
      if (!single_shard) {
        shard_fn(ctx, c0, nc, sub);
        const dim3 grid(c_blk, static_cast<unsigned int>(B));
        spring_center_scale_otilde_kernel<T><<<grid, kBlockThreads, 0, ctx.stream()>>>(
            sub, d_sqrt_weights_b_.data(), d_mu_.data() + c0, d_D_inv_sqrt_.data() + c0, sub);
        FERMINET_CUDA_LAUNCH_CHECK();
      }
      if (has2) {
        robust_detail::col_dots_1to3_kernel<T><<<c_blk, kBlockThreads, 0, ctx.stream()>>>(
            sub, vecs_kb.row_ptr(0), vecs_kb.row_ptr(1), vecs_kb.row_ptr(2),
            out_kp.row_ptr(0) + c0, out_kp.row_ptr(1) + c0, out_kp.row_ptr(2) + c0);
        FERMINET_CUDA_LAUNCH_CHECK();
      } else {
        col_dots_1or2_kernel<T><<<c_blk, kBlockThreads, 0, ctx.stream()>>>(
            sub, vecs_kb.row_ptr(0), has1 ? vecs_kb.row_ptr(1) : nullptr, out_kp.row_ptr(0) + c0,
            has1 ? (out_kp.row_ptr(1) + c0) : nullptr);
        FERMINET_CUDA_LAUNCH_CHECK();
      }
    }
  };

  auto recompute_ema_sharded = [&](const double* d_ps_q_in, const double* d_ps_wshift_in) {
    for (std::size_t c0 = 0; c0 < P; c0 += sc) {
      const std::size_t nc = std::min(sc, P - c0);
      DeviceMatrixView<T> sub(d_slab.data(), B, nc, nc);
      const unsigned int c_blk = static_cast<unsigned int>((nc + kBlockThreads - 1) / kBlockThreads);
      if (!single_shard) {
        shard_fn(ctx, c0, nc, sub);
        const dim3 grid(c_blk, static_cast<unsigned int>(B));
        spring_center_scale_otilde_kernel<T><<<grid, kBlockThreads, 0, ctx.stream()>>>(
            sub, d_sqrt_weights_b_.data(), d_mu_.data() + c0, d_D_inv_sqrt_.data() + c0, sub);
        FERMINET_CUDA_LAUNCH_CHECK();
      }
      robust_detail::ps_clip_recompute_spring_ema_kernel<T>
          <<<c_blk, kBlockThreads, 0, ctx.stream()>>>(
              ConstDeviceMatrixView<T>(sub.data(), B, nc, nc), d_D_.data() + c0, d_ps_q_in,
              d_ps_wshift_in, cfg_.precond.ema_decay, d_ema_backup_.data() + c0,
              d_diag_ema_.data() + c0);
          FERMINET_CUDA_LAUNCH_CHECK();
    }
  };

  return finish_gram_and_update(ctx, d_params_inout, B, P, mean_re, variance, eff_lr, mu_t,
                                gram_trace, need_o_prev, use_gauge, mul_o_bar, mul_otilde_T,
                                d_local_energy, ConstDeviceMatrixView<T>{}, recompute_ema_sharded);
}

template <typename T>
ferminet::opt::OptimizerStepStats GpuSpringOptimizer<T>::step_complex_inplace(
    CudaContext& ctx,
    T* d_params_inout,
    DeviceMatrixView<T> d_O_re_inout,
    DeviceMatrixView<T> d_O_im_inout,
    const T* d_local_energy_re,
    const T* d_local_energy_im,
    const T* d_walker_weights) {
  const std::size_t B = d_O_re_inout.rows();
  const std::size_t M = 2 * B;
  const std::size_t P = d_O_re_inout.cols();
  if (d_O_im_inout.rows() != B || d_O_im_inout.cols() != P) {
    throw std::invalid_argument("GpuSpringOptimizer::step_complex_inplace: imaginary score matrix shape mismatch");
  }

  if (!initialized_) {
    if (num_params_ > 0 && P != num_params_) {
      throw std::invalid_argument("GpuSpringOptimizer: num_params mismatch");
    }
    init(ctx, P, d_params_inout);
  } else if (num_params_ != P || d_phi_.size() != P) {
    throw std::invalid_argument("GpuSpringOptimizer: num_params mismatch");
  }
  if (B == 0 || P == 0) return ferminet::opt::OptimizerStepStats{};

  // 1. Download `[B]` complex local energies & clip with independent real/imag medians (`spring.py`):
  std::vector<T> h_er_t(B), h_ei_t(B);
  FERMINET_CUDA_CHECK(cudaMemcpyAsync(h_er_t.data(), d_local_energy_re, B * sizeof(T),
                                      cudaMemcpyDeviceToHost, ctx.stream()));
  FERMINET_CUDA_CHECK(cudaMemcpyAsync(h_ei_t.data(), d_local_energy_im, B * sizeof(T),
                                      cudaMemcpyDeviceToHost, ctx.stream()));
  std::vector<double> h_w(B, 1.0);
  if (d_walker_weights != nullptr) {
    std::vector<T> h_wt(B);
    FERMINET_CUDA_CHECK(cudaMemcpyAsync(h_wt.data(), d_walker_weights, B * sizeof(T),
                                        cudaMemcpyDeviceToHost, ctx.stream()));
    ctx.synchronize();
    for (std::size_t i = 0; i < B; ++i) h_w[i] = static_cast<double>(h_wt[i]);
  } else {
    ctx.synchronize();
  }
  std::vector<double> h_er(B), h_ei(B);
  for (std::size_t i = 0; i < B; ++i) {
    h_er[i] = static_cast<double>(h_er_t[i]);
    h_ei[i] = static_cast<double>(h_ei_t[i]);
  }

  const ferminet::opt::LocalEnergyClipResult clip = ferminet::opt::clip_and_center_local_energies(
      h_er.data(), h_ei.data(), B, /*is_complex=*/true,
      cfg_.clip_local_energy, cfg_.clip_from_median, cfg_.center_at_clipped_energy,
      d_walker_weights != nullptr ? h_w.data() : nullptr);

  d_weights_b_.resize(B, false, ctx.stream());
  d_eps_bar_b_.resize(M, false, ctx.stream());
  if constexpr (std::is_same_v<T, double>) {
    d_weights_b_.upload(clip.weights.data(), B, ctx.stream());
    d_eps_bar_b_.upload(clip.eps_bar.data(), M, ctx.stream());
  } else {
    std::vector<float> wf(B), ef(M);
    for (std::size_t i = 0; i < B; ++i) wf[i] = static_cast<float>(clip.weights[i]);
    for (std::size_t i = 0; i < M; ++i) ef[i] = static_cast<float>(clip.eps_bar[i]);
    d_weights_b_.upload(wf.data(), B, ctx.stream());
    d_eps_bar_b_.upload(ef.data(), M, ctx.stream());
  }

  d_sqrt_weights_b_.resize(B, false, ctx.stream());
  if constexpr (std::is_same_v<T, double>) {
    d_w_ratio_b_.resize(B, false, ctx.stream());
  }
  precompute_walker_weight_tables_kernel<T><<<1, kBlockThreads, 0, ctx.stream()>>>(
      d_weights_b_.data(), d_sqrt_weights_b_.data(),
      std::is_same_v<T, double> ? d_w_ratio_b_.data() : nullptr, B);
  FERMINET_CUDA_LAUNCH_CHECK();

  const std::int64_t t = step_;
  const double eff_lr = cfg_.lr.eval(t) * cfg_.step_scale;
  const double mu_t = cfg_.momentum.eval(t);
  const bool need_o_prev = (mu_t != 0.0);
  const bool use_gauge = (cfg_.gram.mean_score_weight > 0.0);

  DeviceArenaScope outer_scope(ctx.arena());
  T* d_mu_im = ctx.arena().alloc<T>(P);

  // 2. Column stats (`mu_re`, `mu_im`, `m2 = m2_re + m2_im`) + FP64 EMA update:
  const double gamma_f = cfg_.precond.ema_decay;
  const double bias_corr = std::max(1.0 - std::pow(gamma_f, static_cast<double>(t + 1)), 1.0e-8);
  const unsigned int p_blk = static_cast<unsigned int>((P + kBlockThreads - 1) / kBlockThreads);
  spring_col_stats_ema_complex_kernel<T><<<p_blk, kBlockThreads, 0, ctx.stream()>>>(
      d_O_re_inout, d_O_im_inout, d_weights_b_.data(), d_w_ratio_b_.data(),
      gamma_f, 1.0 / bias_corr, d_mu_.data(), d_mu_im,
      d_batch_diag_.data(), d_diag_ema_.data(), d_ema_backup_.data(), d_f_eff_.data());
  FERMINET_CUDA_LAUNCH_CHECK();

  if (cfg_.precond.per_leaf_rms && !precond_leaves_.empty()) {
    spring_per_leaf_rms_kernel<GpuLeafSpan>
        <<<static_cast<unsigned int>(precond_leaves_.size()), kBlockThreads, 0, ctx.stream()>>>(
            d_f_eff_.data(), d_precond_leaves_.data(), precond_leaves_.size());
        FERMINET_CUDA_LAUNCH_CHECK();
  }

  // 3. Diagonal preconditioner `(D_t, D_t^{-1/2})` & `gram_trace`:
  double gram_trace = 0.0;
  {
    DeviceArenaScope scope(ctx.arena());
    const unsigned int nb = calc_reduce_blocks(P);
    double* d_part = ctx.arena().alloc<double>(nb);
    double inv_d_mean = 1.0;
    const double* d_src_for_precond = d_f_eff_.data();

    if (cfg_.precond.beta != 0.0 && cfg_.precond.normalize) {
      double* d_draw = ctx.arena().alloc<double>(P);
      spring_d_raw_partials_kernel<<<nb, kBlockThreads, 0, ctx.stream()>>>(
          d_f_eff_.data(), d_draw, P, true, 1.0, 0.0, 1.0, d_part);
      FERMINET_CUDA_LAUNCH_CHECK();
      launch_reduce_finalize_f64(ctx, 
          d_part, nb, 1, d_scalars_.data());
      double f_sum = 0.0;
      d_scalars_.download(&f_sum, 1, ctx.stream());
      ctx.synchronize();
      const double f_mean = f_sum / static_cast<double>(P);
      const bool use_rel = (f_mean > 1.0e-30);
      const double inv_f_mean = use_rel ? (1.0 / f_mean) : 1.0;

      spring_d_raw_partials_kernel<<<nb, kBlockThreads, 0, ctx.stream()>>>(
          d_f_eff_.data(), d_draw, P, use_rel, inv_f_mean, cfg_.precond.eps, cfg_.precond.beta,
          d_part);
      FERMINET_CUDA_LAUNCH_CHECK();
      launch_reduce_finalize_f64(ctx, 
          d_part, nb, 1, d_scalars_.data());
      double d_raw_sum = 0.0;
      d_scalars_.download(&d_raw_sum, 1, ctx.stream());
      ctx.synchronize();
      inv_d_mean = 1.0 / std::max(d_raw_sum / static_cast<double>(P), 1.0e-30);
      d_src_for_precond = d_draw;
    }

    spring_finalize_precond_partials_kernel<T><<<nb, kBlockThreads, 0, ctx.stream()>>>(
        d_src_for_precond, d_batch_diag_.data(), d_phi_.data(), d_mu_.data(), P, cfg_.precond.beta,
        cfg_.precond.normalize, inv_d_mean, cfg_.precond.eps, need_o_prev, use_gauge, d_D_.data(),
        d_D_inv_sqrt_.data(), d_work_p1_.data(), d_work_p2_.data(), d_part);
    FERMINET_CUDA_LAUNCH_CHECK();
    launch_reduce_finalize_f64(ctx, 
        d_part, nb, 1, d_scalars_.data());
    d_scalars_.download(&gram_trace, 1, ctx.stream());
    ctx.synchronize();
  }

  T* d_m_tilde_im = use_gauge ? ctx.arena().alloc<T>(P) : nullptr;
  if (use_gauge) {
    mul_vec_elem_kernel<T><<<p_blk, kBlockThreads, 0, ctx.stream()>>>(
        d_D_inv_sqrt_.data(), d_mu_im, d_m_tilde_im, P);
    FERMINET_CUDA_LAUNCH_CHECK();
  }

  // 4. Center & scale `d_O_re_inout` and `d_O_im_inout` IN-PLACE, then stack into `[M, P]` `O_tilde`:
  {
    const dim3 grid(p_blk, static_cast<unsigned int>(B));
    spring_center_scale_otilde_kernel<T><<<grid, kBlockThreads, 0, ctx.stream()>>>(
        d_O_re_inout, d_sqrt_weights_b_.data(), d_mu_.data(), d_D_inv_sqrt_.data(), d_O_re_inout);
    FERMINET_CUDA_LAUNCH_CHECK();
    spring_center_scale_otilde_kernel<T><<<grid, kBlockThreads, 0, ctx.stream()>>>(
        d_O_im_inout, d_sqrt_weights_b_.data(), d_mu_im, d_D_inv_sqrt_.data(), d_O_im_inout);
    FERMINET_CUDA_LAUNCH_CHECK();
  }

  d_O_tilde_scratch_.resize(M * P, false, ctx.stream());
  if (d_O_re_inout.is_contiguous()) {
    FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_O_tilde_scratch_.data(), d_O_re_inout.data(),
                                        B * P * sizeof(T), cudaMemcpyDeviceToDevice, ctx.stream()));
  } else {
    FERMINET_CUDA_CHECK(cudaMemcpy2DAsync(
        d_O_tilde_scratch_.data(), P * sizeof(T), d_O_re_inout.data(), d_O_re_inout.ld() * sizeof(T),
        P * sizeof(T), B, cudaMemcpyDeviceToDevice, ctx.stream()));
  }
  if (d_O_im_inout.is_contiguous()) {
    FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_O_tilde_scratch_.data() + B * P, d_O_im_inout.data(),
                                        B * P * sizeof(T), cudaMemcpyDeviceToDevice, ctx.stream()));
  } else {
    FERMINET_CUDA_CHECK(cudaMemcpy2DAsync(
        d_O_tilde_scratch_.data() + B * P, P * sizeof(T), d_O_im_inout.data(),
        d_O_im_inout.ld() * sizeof(T), P * sizeof(T), B, cudaMemcpyDeviceToDevice, ctx.stream()));
  }
  ConstDeviceMatrixView<T> O_tilde_mp(d_O_tilde_scratch_.data(), M, P, P);

  // 5. Row projections `o_prev`, `h_re`, `h_im` (`[M]`):
  T* d_o_prev_m = need_o_prev ? ctx.arena().alloc<T>(M) : nullptr;
  T* d_h_re_m = use_gauge ? ctx.arena().alloc<T>(M) : nullptr;
  T* d_h_im_m = use_gauge ? ctx.arena().alloc<T>(M) : nullptr;
  if (need_o_prev || use_gauge) {
    launch_row_dots_2vec<T>(ctx, O_tilde_mp, need_o_prev ? d_work_p1_.data() : nullptr,
                            use_gauge ? d_work_p2_.data() : nullptr, T(0), d_o_prev_m, d_h_re_m);
  }
  if (use_gauge) {
    launch_row_dots_2vec<T>(ctx, O_tilde_mp, d_m_tilde_im, nullptr, T(0), d_h_im_m, nullptr);
  }

  // 6. `[M, M]` Gram `G_c = O_tilde * O_tilde^T`:
  d_G_t_.resize(M * M, false, ctx.stream());
  launch_gram_syrk_fast<T>(ctx, O_tilde_mp.data(), M, P, P, T(0), d_G_t_.data());

  const std::size_t k_rhs = use_gauge ? 3 : 1;
  d_G_f64_.resize(M * M, false, ctx.stream());
  d_G_chol_f64_.resize(M * M, false, ctx.stream());
  d_rhs_f64_.resize(M * k_rhs, false, ctx.stream());
  d_o_bar_phi_f64_.resize(M, false, ctx.stream());

  // 6B. Optional #1 PS-Clip / Huber-IRLS Joint Score+Energy Robust Weighting for Complex SPRING:
  //     Block-diagonal re-centering `P_{2B} = diag((I - u u^T) Q, (I - u u^T) Q)` in O(B^2).
  double ps_clip_ess_ratio = 1.0;
  bool ps_clip_reweighted = false;
  double* d_ps_q = nullptr;
  double* d_ps_u = nullptr;
  const T* d_mu_re_active = d_mu_.data();
  const T* d_mu_im_active = d_mu_im;

  auto apply_p2b = [&](const T* src_2b, T* dst_2b) {
    robust_detail::ps_clip_apply_proj_q_vec_kernel<T><<<1, kBlockThreads, 0, ctx.stream()>>>(
        src_2b, d_ps_q, d_ps_u, B, dst_2b);
    FERMINET_CUDA_LAUNCH_CHECK();
    robust_detail::ps_clip_apply_proj_q_vec_kernel<T><<<1, kBlockThreads, 0, ctx.stream()>>>(
        src_2b + B, d_ps_q, d_ps_u, B, dst_2b + B);
    FERMINET_CUDA_LAUNCH_CHECK();
  };
  auto apply_p2b_T = [&](const T* src_2b, T* dst_2b) {
    robust_detail::ps_clip_apply_q_proj_T_rows_kernel<T><<<1, kBlockThreads, 0, ctx.stream()>>>(
        ConstDeviceMatrixView<T>(src_2b, 1, B, B), d_ps_q, d_ps_u,
        DeviceMatrixView<T>(dst_2b, 1, B, B));
    FERMINET_CUDA_LAUNCH_CHECK();
    robust_detail::ps_clip_apply_q_proj_T_rows_kernel<T><<<1, kBlockThreads, 0, ctx.stream()>>>(
        ConstDeviceMatrixView<T>(src_2b + B, 1, B, B), d_ps_q, d_ps_u,
        DeviceMatrixView<T>(dst_2b + B, 1, B, B));
    FERMINET_CUDA_LAUNCH_CHECK();
  };

  if (cfg_.robust.ps_clip && B > 0) {
    const unsigned int m_blk = static_cast<unsigned int>((M + kBlockThreads - 1) / kBlockThreads);
    const unsigned int mm_blk =
        static_cast<unsigned int>((M * M + kBlockThreads - 1) / kBlockThreads);
    const unsigned int b_blk = static_cast<unsigned int>((B + kBlockThreads - 1) / kBlockThreads);

    double* d_gdiag = ctx.arena().alloc<double>(M);
    robust_detail::extract_gram_diag_f64_kernel<T>
        <<<m_blk, kBlockThreads, 0, ctx.stream()>>>(d_G_t_.data(), M, d_gdiag);
        FERMINET_CUDA_LAUNCH_CHECK();
    std::vector<double> h_gdiag(M, 0.0);
    FERMINET_CUDA_CHECK(cudaMemcpyAsync(h_gdiag.data(), d_gdiag, M * sizeof(double),
                                        cudaMemcpyDeviceToHost, ctx.stream()));
    ctx.synchronize();

    std::vector<double> h_s(B, 0.0);
    for (std::size_t b = 0; b < B; ++b) {
      const double pb = clip.weights[b];
      const double g_sum = h_gdiag[b] + h_gdiag[B + b];
      h_s[b] = (pb > 1.0e-30 && g_sum > 0.0) ? std::sqrt(g_sum / pb) : 0.0;
    }

    const auto ps = robust_detail::compute_ps_clip_weights_host(
        clip.weights.data(), h_s.data(), h_er.data(), B, cfg_.robust.ps_clip_c_o,
        cfg_.robust.ps_clip_c_e, cfg_.robust.ps_clip_ess_min, h_ei.data());
    ps_clip_ess_ratio = ps.ess_ratio;

    if (ps.any_downweighted) {
      ps_clip_reweighted = true;
      d_ps_q = ctx.arena().alloc<double>(B);
      d_ps_u = ctx.arena().alloc<double>(B);
      double* d_ps_wshift = ctx.arena().alloc<double>(B);
      FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_ps_q, ps.q.data(), B * sizeof(double),
                                          cudaMemcpyHostToDevice, ctx.stream()));
      FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_ps_u, ps.u.data(), B * sizeof(double),
                                          cudaMemcpyHostToDevice, ctx.stream()));
      FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_ps_wshift, ps.w_shift.data(), B * sizeof(double),
                                          cudaMemcpyHostToDevice, ctx.stream()));
      ctx.synchronize();

      // Promote pure symmetrized complex Gram `G_c` (`[2B, 2B]`) into `d_G_f64_`:
      symmetrize_promote_gram_f64_kernel<T><<<mm_blk, kBlockThreads, 0, ctx.stream()>>>(
          d_G_t_.data(), d_G_f64_.data(), d_G_chol_f64_.data(), M, 0.0);
      FERMINET_CUDA_LAUNCH_CHECK();

      // Update complex gauge vectors `(mu_re, mu_im)` and `(h_re, h_im)` before P_{2B}:
      if (use_gauge) {
        double* d_w_re_2b = ctx.arena().alloc<double>(M);
        double* d_w_im_2b = ctx.arena().alloc<double>(M);
        double* d_gc_wre = ctx.arena().alloc<double>(M);
        double* d_gc_wim = ctx.arena().alloc<double>(M);
        robust_detail::launch_ps_clip_pack_wshift_complex_f64(ctx, d_ps_wshift, B, d_w_re_2b,
                                                             d_w_im_2b);
        blas::gemv<double>(ctx, blas::Transpose::kNoTrans, M, M, 1.0, d_G_f64_.data(), M,
                           d_w_re_2b, 0.0, d_gc_wre);
        blas::gemv<double>(ctx, blas::Transpose::kNoTrans, M, M, 1.0, d_G_f64_.data(), M,
                           d_w_im_2b, 0.0, d_gc_wim);
        robust_detail::add_f64_to_t_vec_kernel<T>
            <<<m_blk, kBlockThreads, 0, ctx.stream()>>>(d_h_re_m, d_gc_wre, M, d_h_re_m);
            FERMINET_CUDA_LAUNCH_CHECK();
        robust_detail::add_f64_to_t_vec_kernel<T>
            <<<m_blk, kBlockThreads, 0, ctx.stream()>>>(d_h_im_m, d_gc_wim, M, d_h_im_m);
            FERMINET_CUDA_LAUNCH_CHECK();

        T* d_wshift_t = ctx.arena().alloc<T>(B);
        T* d_ot_ws_re = ctx.arena().alloc<T>(P);
        T* d_ot_ws_im = ctx.arena().alloc<T>(P);
        T* d_mu_re_eff = ctx.arena().alloc<T>(P);
        T* d_mu_im_eff = ctx.arena().alloc<T>(P);
        cast_vec_kernel<double, T>
            <<<b_blk, kBlockThreads, 0, ctx.stream()>>>(d_ps_wshift, d_wshift_t, B);
            FERMINET_CUDA_LAUNCH_CHECK();
        col_dots_1or2_kernel<T><<<p_blk, kBlockThreads, 0, ctx.stream()>>>(
            ConstDeviceMatrixView<T>(O_tilde_mp.data(), B, P, P), d_wshift_t, nullptr, d_ot_ws_re,
            nullptr);
        FERMINET_CUDA_LAUNCH_CHECK();
        col_dots_1or2_kernel<T><<<p_blk, kBlockThreads, 0, ctx.stream()>>>(
            ConstDeviceMatrixView<T>(O_tilde_mp.data() + B * P, B, P, P), d_wshift_t, nullptr,
            d_ot_ws_im, nullptr);
        FERMINET_CUDA_LAUNCH_CHECK();
        robust_detail::ps_clip_update_mu_gauge_kernel<T><<<p_blk, kBlockThreads, 0, ctx.stream()>>>(
            d_mu_.data(), d_D_.data(), d_ot_ws_re, P, d_mu_re_eff);
        FERMINET_CUDA_LAUNCH_CHECK();
        robust_detail::ps_clip_update_mu_gauge_kernel<T><<<p_blk, kBlockThreads, 0, ctx.stream()>>>(
            d_mu_im, d_D_.data(), d_ot_ws_im, P, d_mu_im_eff);
        FERMINET_CUDA_LAUNCH_CHECK();
        d_mu_re_active = d_mu_re_eff;
        d_mu_im_active = d_mu_im_eff;
      }

      // Exact O(B^2) complex Gram re-centering: `G^(p~) = (I - U U^T) diag(Q,Q) G diag(Q,Q) (I - U U^T)`:
      robust_detail::launch_ps_clip_scale_gram_complex_f64(ctx, d_G_f64_.data(), d_ps_q, B);
      double* d_U_m2 = ctx.arena().alloc<double>(M * 2);
      double* d_GU_m2 = ctx.arena().alloc<double>(M * 2);
      double* d_UtGU_22 = ctx.arena().alloc<double>(4);
      robust_detail::launch_ps_clip_build_u_complex_f64(ctx, d_ps_u, B, d_U_m2);
      blas::gemm<double>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kNoTrans, M, 2, M, 1.0,
                         d_G_f64_.data(), M, d_U_m2, 2, 0.0, d_GU_m2, 2);
      blas::gemm<double>(ctx, blas::Transpose::kTrans, blas::Transpose::kNoTrans, 2, 2, M, 1.0,
                         d_U_m2, 2, d_GU_m2, 2, 0.0, d_UtGU_22, 2);
      robust_detail::launch_ps_clip_recenter_gram_complex_f64(ctx, d_G_f64_.data(), nullptr, d_ps_u,
                                                              d_GU_m2, d_UtGU_22, B, 0.0);

      double h_utgu[4]{0.0, 0.0, 0.0, 0.0};
      FERMINET_CUDA_CHECK(cudaMemcpyAsync(h_utgu, d_UtGU_22, 4 * sizeof(double),
                                          cudaMemcpyDeviceToHost, ctx.stream()));
      ctx.synchronize();
      double tr_q = 0.0;
      for (std::size_t b = 0; b < B; ++b) {
        tr_q += ps.q[b] * ps.q[b] * (h_gdiag[b] + h_gdiag[B + b]);
      }
      gram_trace = std::max(tr_q - h_utgu[0] - h_utgu[3], 0.0);

      // Transform `o_prev`, `h_re`, `h_im` by `P_{2B}`:
      if (need_o_prev) apply_p2b(d_o_prev_m, d_o_prev_m);
      if (use_gauge) {
        apply_p2b(d_h_re_m, d_h_re_m);
        apply_p2b(d_h_im_m, d_h_im_m);
      }

      // Feed `p_tilde` consistently to complex `eps_bar` (strictly preserves zero-variance!):
      const ferminet::opt::LocalEnergyClipResult clip_ps =
          ferminet::opt::clip_and_center_local_energies(
              h_er.data(), h_ei.data(), B, /*is_complex=*/true, cfg_.clip_local_energy,
              cfg_.clip_from_median, cfg_.center_at_clipped_energy, ps.p_tilde.data());
      if constexpr (std::is_same_v<T, double>) {
        d_eps_bar_b_.upload(clip_ps.eps_bar.data(), M, ctx.stream());
      } else {
        std::vector<float> ef(M);
        for (std::size_t i = 0; i < M; ++i) ef[i] = static_cast<float>(clip_ps.eps_bar[i]);
        d_eps_bar_b_.upload(ef.data(), M, ctx.stream());
        ctx.synchronize();
      }

      // Recompute clean Huber-IRLS complex diagonal Fisher EMA:
      robust_detail::ps_clip_recompute_spring_complex_ema_kernel<T>
          <<<p_blk, kBlockThreads, 0, ctx.stream()>>>(O_tilde_mp, B, d_D_.data(), d_ps_q,
                                                      d_ps_wshift, gamma_f, d_ema_backup_.data(),
                                                      d_diag_ema_.data());
          FERMINET_CUDA_LAUNCH_CHECK();
    }
  }

  const auto adaptive_var_backup = adaptive_var_;
  const double gram_trace_mean =
      ferminet::opt::compute_intensive_gram_trace_mean(gram_trace, M, /*is_complex=*/true);
  const double damping =
      ferminet::opt::compute_damping(cfg_.damping, t, gram_trace_mean, clip.variance, &adaptive_var_);
  const double lambda_safe = std::max(damping, 1.0e-30);

  // 7. FP64 `[M, M]` Dual Gram Solve (`k_rhs = 1` or `3`):
  {
    const unsigned int mm_blk = static_cast<unsigned int>((M * M + kBlockThreads - 1) / kBlockThreads);
    if (!ps_clip_reweighted) {
      symmetrize_promote_gram_f64_kernel<T><<<mm_blk, kBlockThreads, 0, ctx.stream()>>>(
          d_G_t_.data(), d_G_f64_.data(), d_G_chol_f64_.data(), M, lambda_safe);
      FERMINET_CUDA_LAUNCH_CHECK();
    } else {
      robust_detail::launch_copy_add_diag_f64(ctx, 
          d_G_f64_.data(), d_G_chol_f64_.data(), M, lambda_safe);
    }

    const unsigned int m_blk = static_cast<unsigned int>((M + kBlockThreads - 1) / kBlockThreads);
    build_dual_rhs_complex_f64_kernel<T><<<m_blk, kBlockThreads, 0, ctx.stream()>>>(
        d_eps_bar_b_.data(), d_o_prev_m, d_h_re_m, d_h_im_m, M, mu_t, need_o_prev, use_gauge,
        d_rhs_f64_.data());
    FERMINET_CUDA_LAUNCH_CHECK();
  }

  bool used_cholesky = false;
  if (cfg_.gram.solver == ferminet::opt::SolverType::Cholesky) {
    DeviceArenaScope scope(ctx.arena());
    const int mi = static_cast<int>(M);
    int lwork = 0;
    FERMINET_CUSOLVER_CHECK(cusolverDnDpotrf_bufferSize(
        ctx.cusolver(), CUBLAS_FILL_MODE_UPPER, mi, d_G_chol_f64_.data(), mi, &lwork));
    double* d_work = ctx.arena().alloc<double>(static_cast<std::size_t>(std::max(lwork, 1)));
    FERMINET_CUSOLVER_CHECK(cusolverDnDpotrf(ctx.cusolver(), CUBLAS_FILL_MODE_UPPER, mi,
                                             d_G_chol_f64_.data(), mi, d_work, lwork,
                                             d_info_.data()));
    const double min_pivot = 0.5 * std::sqrt(lambda_safe);
    launch_check_chol_lower_f64(ctx, 
        d_G_chol_f64_.data(), M, min_pivot, d_info_.data(), d_info_.data() + 1);
    int h_ok = 0;
    FERMINET_CUDA_CHECK(cudaMemcpyAsync(&h_ok, d_info_.data() + 1, sizeof(int),
                                        cudaMemcpyDeviceToHost, ctx.stream()));
    ctx.synchronize();
    if (h_ok == 1) {
      used_cholesky = true;
      const double one = 1.0;
      const int kr = static_cast<int>(k_rhs);
      if (k_rhs == 1) {
        FERMINET_CUSOLVER_CHECK(cusolverDnDpotrs(ctx.cusolver(), CUBLAS_FILL_MODE_UPPER, mi, 1,
                                                 d_G_chol_f64_.data(), mi, d_rhs_f64_.data(), mi,
                                                 d_info_.data()));
      } else {
        FERMINET_CUBLAS_CHECK(cublasDtrsm(ctx.cublas(), CUBLAS_SIDE_RIGHT, CUBLAS_FILL_MODE_UPPER,
                                          CUBLAS_OP_N, CUBLAS_DIAG_NON_UNIT, kr, mi, &one,
                                          d_G_chol_f64_.data(), mi, d_rhs_f64_.data(), kr));
        FERMINET_CUBLAS_CHECK(cublasDtrsm(ctx.cublas(), CUBLAS_SIDE_RIGHT, CUBLAS_FILL_MODE_UPPER,
                                          CUBLAS_OP_T, CUBLAS_DIAG_NON_UNIT, kr, mi, &one,
                                          d_G_chol_f64_.data(), mi, d_rhs_f64_.data(), kr));
      }
    }
  }

  if (!used_cholesky) {
    d_eigvals_f64_.resize(M, false, ctx.stream());
    blas::syevd_device<double>(ctx, ConstDeviceMatrixView<double>(d_G_f64_.data(), M, M, M),
                               d_eigvals_f64_.data(),
                               DeviceMatrixView<double>(d_G_chol_f64_.data(), M, M, M));
    DeviceArenaScope scope(ctx.arena());
    double* d_vt_rhs = ctx.arena().alloc<double>(M * k_rhs);
    double* d_Vs = ctx.arena().alloc<double>(M * M);
    launch_scale_eigvecs_inv_f64(ctx, 
        d_G_chol_f64_.data(), d_eigvals_f64_.data(), d_Vs, M, 1.0, 0.0, lambda_safe);
    blas::gemm<double>(ctx, blas::Transpose::kTrans, blas::Transpose::kNoTrans, M, k_rhs, M, 1.0,
                       d_G_chol_f64_.data(), M, d_rhs_f64_.data(), k_rhs, 0.0, d_vt_rhs, k_rhs);
    blas::gemm<double>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kNoTrans, M, k_rhs, M, 1.0,
                       d_Vs, M, d_vt_rhs, k_rhs, 0.0, d_rhs_f64_.data(), k_rhs);
  }

  double u_dots[3]{0.0, 0.0, 0.0};
  T* d_dual_c_t = ctx.arena().alloc<T>(M);
  T* d_u_re_t = use_gauge ? ctx.arena().alloc<T>(M) : nullptr;
  T* d_u_im_t = use_gauge ? ctx.arena().alloc<T>(M) : nullptr;
  {
    DeviceArenaScope scope(ctx.arena());
    double* d_c_col_f64 = ctx.arena().alloc<double>(M);
    extract_dual_sol_complex_kernel<T><<<1, kBlockThreads, 0, ctx.stream()>>>(
        d_rhs_f64_.data(), M, use_gauge, d_c_col_f64, d_dual_c_t, d_u_re_t, d_u_im_t,
        d_scalars_.data());
    FERMINET_CUDA_LAUNCH_CHECK();
    blas::gemv<double>(ctx, blas::Transpose::kNoTrans, M, M, 1.0, d_G_f64_.data(), M, d_c_col_f64,
                       0.0, d_o_bar_phi_f64_.data());
    if (need_o_prev) {
      const unsigned int m_blk = static_cast<unsigned int>((M + kBlockThreads - 1) / kBlockThreads);
      add_mu_oprev_f64_kernel<T><<<m_blk, kBlockThreads, 0, ctx.stream()>>>(
          d_o_bar_phi_f64_.data(), d_o_prev_m, M, mu_t);
      FERMINET_CUDA_LAUNCH_CHECK();
    }
    if (use_gauge) {
      d_scalars_.download(u_dots, 3, ctx.stream());
    }
  }

  // 8. Back-project `ot_c = O_tilde^T * dual_c` (and `ot_ur`, `ot_ui` if `use_gauge`):
  T* d_ot_c = ctx.arena().alloc<T>(P);
  T* d_ot_ur = use_gauge ? ctx.arena().alloc<T>(P) : nullptr;
  T* d_ot_ui = use_gauge ? ctx.arena().alloc<T>(P) : nullptr;
  if (ps_clip_reweighted) {
    apply_p2b_T(d_dual_c_t, d_dual_c_t);
    if (use_gauge) {
      apply_p2b_T(d_u_re_t, d_u_re_t);
      apply_p2b_T(d_u_im_t, d_u_im_t);
    }
  }
  col_dots_1or2_kernel<T><<<p_blk, kBlockThreads, 0, ctx.stream()>>>(
      O_tilde_mp, d_dual_c_t, use_gauge ? d_u_re_t : nullptr, d_ot_c, d_ot_ur);
  FERMINET_CUDA_LAUNCH_CHECK();
  if (use_gauge) {
    col_dots_1or2_kernel<T><<<p_blk, kBlockThreads, 0, ctx.stream()>>>(
        O_tilde_mp, d_u_im_t, nullptr, d_ot_ui, nullptr);
    FERMINET_CUDA_LAUNCH_CHECK();
  }

  // 9. Assemble `phi_new` (`d_work_p1_`) + complex `2 x 2` SMW gauge lock:
  T* d_vg_im = use_gauge ? ctx.arena().alloc<T>(P) : nullptr;
  double c2x2_00 = 1.0, c2x2_01 = 0.0, c2x2_11 = 1.0, c2x2_det = 1.0;
  double gauge_alpha_norm_sq = 0.0;
  {
    DeviceArenaScope scope(ctx.arena());
    const unsigned int nb = calc_reduce_blocks(P);
    double* d_part = ctx.arena().alloc<double>(5 * nb);
    assemble_phi_and_complex_gauge_partials_kernel<T><<<nb, kBlockThreads, 0, ctx.stream()>>>(
        d_phi_.data(), d_D_inv_sqrt_.data(), d_mu_re_active, d_mu_im_active, d_ot_c, d_ot_ur,
        d_ot_ui, P, mu_t, use_gauge, d_work_p1_.data(), d_work_p2_.data(), d_vg_im, d_part);
    FERMINET_CUDA_LAUNCH_CHECK();
    if (use_gauge) {
      launch_reduce_finalize_f64(ctx, 
          d_part, nb, 5, d_scalars_.data());
      double h_gm[5]{0.0, 0.0, 0.0, 0.0, 0.0};
      d_scalars_.download(h_gm, 5, ctx.stream());
      ctx.synchronize();
      const double ridge = lambda_safe / cfg_.gram.mean_score_weight;
      c2x2_00 = ridge + lambda_safe * u_dots[0] + h_gm[0];
      c2x2_01 = lambda_safe * u_dots[1] + h_gm[1];
      c2x2_11 = ridge + lambda_safe * u_dots[2] + h_gm[2];
      c2x2_det = std::max(c2x2_00 * c2x2_11 - c2x2_01 * c2x2_01, 1.0e-60);
      const double alpha0 = (c2x2_11 * h_gm[3] - c2x2_01 * h_gm[4]) / c2x2_det;
      const double alpha1 = (-c2x2_01 * h_gm[3] + c2x2_00 * h_gm[4]) / c2x2_det;
      gauge_alpha_norm_sq = alpha0 * alpha0 + alpha1 * alpha1;
      blas::axpy<T>(ctx, P, static_cast<T>(-alpha0), d_work_p2_.data(), d_work_p1_.data());
      blas::axpy<T>(ctx, P, static_cast<T>(-alpha1), d_vg_im, d_work_p1_.data());
      const unsigned int m_blk = static_cast<unsigned int>((M + kBlockThreads - 1) / kBlockThreads);
      apply_complex_gauge_to_obar_f64_kernel<<<m_blk, kBlockThreads, 0, ctx.stream()>>>(
          d_o_bar_phi_f64_.data(), d_rhs_f64_.data(), M, -lambda_safe * alpha0,
          -lambda_safe * alpha1);
      FERMINET_CUDA_LAUNCH_CHECK();
    }
  }

  // 10. Dual trust-region norms:
  double fs_norm_sq = 0.0, precond_norm_sq = 0.0, phi_norm_sq = 0.0;
  {
    DeviceArenaScope scope(ctx.arena());
    const unsigned int nb_m = calc_reduce_blocks(M);
    const unsigned int nb_p = calc_reduce_blocks(P);
    double* d_part_m = ctx.arena().alloc<double>(nb_m);
    double* d_part_p = ctx.arena().alloc<double>(2 * nb_p);
    dot_partials_f64_kernel<double>
        <<<nb_m, kBlockThreads, 0, ctx.stream()>>>(d_o_bar_phi_f64_.data(), nullptr, M, d_part_m);
        FERMINET_CUDA_LAUNCH_CHECK();
    spring_phi_norms_partials_kernel<T>
        <<<nb_p, kBlockThreads, 0, ctx.stream()>>>(d_work_p1_.data(), d_D_.data(), P, d_part_p);
        FERMINET_CUDA_LAUNCH_CHECK();
    launch_reduce_finalize_f64(ctx, 
        d_part_m, nb_m, 1, d_scalars_.data());
    launch_reduce_finalize_f64(ctx, 
        d_part_p, nb_p, 2, d_scalars_.data() + 1);
    double h_norms[3]{0.0, 0.0, 0.0};
    d_scalars_.download(h_norms, 3, ctx.stream());
    ctx.synchronize();
    fs_norm_sq = h_norms[0];
    precond_norm_sq = h_norms[1];
    phi_norm_sq = h_norms[2];
  }

  const ferminet::opt::TrustRegionResult tr = ferminet::opt::compute_trust_region_scale(
      eff_lr, cfg_.norm_constraint, cfg_.trust_region_metric, fs_norm_sq, precond_norm_sq,
      phi_norm_sq);

  // 11. Optional Decoupled / Nullspace / Spherical Weight Decay:
  T* d_v_wd = nullptr;
  double wd_coeff = 0.0;
  if (cfg_.weight_decay > 0.0 && cfg_.weight_decay_mode != ferminet::opt::WeightDecayMode::None) {
    wd_coeff = std::min(eff_lr * cfg_.weight_decay, 0.5);
    T* d_w_wd = ctx.arena().alloc<T>(P);
    d_v_wd = ctx.arena().alloc<T>(P);
    if (cfg_.weight_decay_mode == ferminet::opt::WeightDecayMode::NullspaceSpherical) {
      build_spherical_isotropy_target_gpu<T>(ctx, d_params_inout, blocks_, P, d_w_wd);
    } else {
      const bool use_anchor =
          (cfg_.weight_decay_mode == ferminet::opt::WeightDecayMode::NullspaceAnchor &&
           d_anchor_params_.size() == P);
      build_wd_target_kernel<T><<<p_blk, kBlockThreads, 0, ctx.stream()>>>(
          d_params_inout, d_wd_mask_.data(), d_anchor_params_.data(), use_anchor, P, d_w_wd);
      FERMINET_CUDA_LAUNCH_CHECK();
    }

    if (cfg_.weight_decay_mode == ferminet::opt::WeightDecayMode::Decoupled) {
      FERMINET_CUDA_CHECK(
          cudaMemcpyAsync(d_v_wd, d_w_wd, P * sizeof(T), cudaMemcpyDeviceToDevice, ctx.stream()));
    } else {
      T* d_tmp_p = ctx.arena().alloc<T>(P);
      T* d_qw_t = ctx.arena().alloc<T>(M);
      double* d_cw_f64 = ctx.arena().alloc<double>(M);
      T* d_cw_t = ctx.arena().alloc<T>(M);
      T* d_ot_cw = ctx.arena().alloc<T>(P);
      mul_sqrt_vec_kernel<T>
          <<<p_blk, kBlockThreads, 0, ctx.stream()>>>(d_D_.data(), d_w_wd, d_tmp_p, P);
          FERMINET_CUDA_LAUNCH_CHECK();
      launch_row_dots_2vec<T>(ctx, O_tilde_mp, d_tmp_p, nullptr, T(0), d_qw_t, nullptr);
      if (ps_clip_reweighted) apply_p2b(d_qw_t, d_qw_t);

      const unsigned int m_blk = static_cast<unsigned int>((M + kBlockThreads - 1) / kBlockThreads);
      cast_vec_kernel<T, double><<<m_blk, kBlockThreads, 0, ctx.stream()>>>(d_qw_t, d_cw_f64, M);
      FERMINET_CUDA_LAUNCH_CHECK();
      const int mi = static_cast<int>(M);
      if (used_cholesky) {
        FERMINET_CUSOLVER_CHECK(cusolverDnDpotrs(ctx.cusolver(), CUBLAS_FILL_MODE_UPPER, mi, 1,
                                                 d_G_chol_f64_.data(), mi, d_cw_f64, mi,
                                                 d_info_.data()));
      } else {
        double* d_vt_q = ctx.arena().alloc<double>(M);
        double* d_Vs = ctx.arena().alloc<double>(M * M);
        launch_scale_eigvecs_inv_f64(ctx, 
            d_G_chol_f64_.data(), d_eigvals_f64_.data(), d_Vs, M, 1.0, 0.0, lambda_safe);
        blas::gemv<double>(ctx, blas::Transpose::kTrans, M, M, 1.0, d_G_chol_f64_.data(), M,
                           d_cw_f64, 0.0, d_vt_q);
        blas::gemv<double>(ctx, blas::Transpose::kNoTrans, M, M, 1.0, d_Vs, M, d_vt_q, 0.0,
                           d_cw_f64);
      }
      cast_vec_kernel<double, T><<<m_blk, kBlockThreads, 0, ctx.stream()>>>(d_cw_f64, d_cw_t, M);
      FERMINET_CUDA_LAUNCH_CHECK();
      if (ps_clip_reweighted) apply_p2b_T(d_cw_t, d_cw_t);
      col_dots_1or2_kernel<T><<<p_blk, kBlockThreads, 0, ctx.stream()>>>(
          O_tilde_mp, d_cw_t, nullptr, d_ot_cw, nullptr);
      FERMINET_CUDA_LAUNCH_CHECK();
      compute_nullspace_sub_kernel<T><<<p_blk, kBlockThreads, 0, ctx.stream()>>>(
          d_w_wd, d_D_inv_sqrt_.data(), d_ot_cw, P, d_v_wd);
      FERMINET_CUDA_LAUNCH_CHECK();
      if (use_gauge) {
        const double rhs0 = dot_fp64_to_host<T>(ctx, P, d_mu_re_active, d_v_wd, d_scalars_);
        const double rhs1 = dot_fp64_to_host<T>(ctx, P, d_mu_im_active, d_v_wd, d_scalars_);
        const double a0 = (c2x2_11 * rhs0 - c2x2_01 * rhs1) / c2x2_det;
        const double a1 = (-c2x2_01 * rhs0 + c2x2_00 * rhs1) / c2x2_det;
        blas::axpy<T>(ctx, P, static_cast<T>(-a0), d_work_p2_.data(), d_v_wd);
        blas::axpy<T>(ctx, P, static_cast<T>(-a1), d_vg_im, d_v_wd);
      }
    }
  }

  // 12. NaN Rollback Guard & Parameter Update:
  int h_bad = (!std::isfinite(clip.mean_re) || !std::isfinite(clip.mean_im) ||
               !std::isfinite(tr.step_norm))
                  ? 1
                  : 0;
  if (h_bad == 0 && P > 0) {
    FERMINET_CUDA_CHECK(cudaMemsetAsync(d_info_.data(), 0, sizeof(int), ctx.stream()));
    const unsigned int nb = calc_reduce_blocks(P);
    check_all_finite_kernel<T>
        <<<nb, kBlockThreads, 0, ctx.stream()>>>(d_work_p1_.data(), P, d_info_.data());
        FERMINET_CUDA_LAUNCH_CHECK();
    if (d_v_wd != nullptr) {
      check_all_finite_kernel<T>
          <<<nb, kBlockThreads, 0, ctx.stream()>>>(d_v_wd, P, d_info_.data());
          FERMINET_CUDA_LAUNCH_CHECK();
    }
    FERMINET_CUDA_CHECK(
        cudaMemcpyAsync(&h_bad, d_info_.data(), sizeof(int), cudaMemcpyDeviceToHost, ctx.stream()));
    ctx.synchronize();
  }

  ferminet::opt::OptimizerStepStats stats;
  stats.step = t;
  stats.loss_re = clip.mean_re;
  stats.loss_im = clip.mean_im;
  stats.variance = clip.variance;
  stats.learning_rate = eff_lr;
  stats.damping = damping;
  stats.momentum = mu_t;
  stats.trust_scale = tr.trust_scale;
  stats.norm_constraint = cfg_.norm_constraint;
  stats.step_norm = tr.step_norm;
  stats.fs_norm_sq = fs_norm_sq;
  stats.precond_norm_sq = precond_norm_sq;
  stats.phi_norm_sq = phi_norm_sq;
  stats.gram_trace_mean = gram_trace_mean;
  stats.gauge_alpha_norm_sq = gauge_alpha_norm_sq;
  stats.ps_clip_ess_ratio = ps_clip_ess_ratio;

  if (h_bad == 0) {
    const double scale_1 = -eff_lr * tr.trust_scale;
    const double mom_scale = cfg_.constrain_momentum ? tr.trust_scale : 1.0;
    spring_apply_step_kernel<T><<<p_blk, kBlockThreads, 0, ctx.stream()>>>(
        d_params_inout, d_phi_.data(), d_work_p1_.data(), d_v_wd, P, scale_1, wd_coeff, mom_scale);
    FERMINET_CUDA_LAUNCH_CHECK();
  } else {
    FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_diag_ema_.data(), d_ema_backup_.data(),
                                        P * sizeof(double), cudaMemcpyDeviceToDevice,
                                        ctx.stream()));
    adaptive_var_ = adaptive_var_backup;
    stats.nan_rolled_back = true;
  }

  ++step_;
  return stats;
}

template <typename T>
ferminet::opt::OptimizerStepStats GpuSpringOptimizer<T>::step_complex(
    CudaContext& ctx,
    T* d_params_inout,
    ConstDeviceMatrixView<T> d_O_re,
    ConstDeviceMatrixView<T> d_O_im,
    const T* d_local_energy_re,
    const T* d_local_energy_im,
    const T* d_walker_weights) {
  const std::size_t B = d_O_re.rows();
  const std::size_t P = d_O_re.cols();
  assert(d_O_im.rows() == B && d_O_im.cols() == P);
  DeviceBuffer<T> d_re_tmp(B * P, false, ctx.stream());
  DeviceBuffer<T> d_im_tmp(B * P, false, ctx.stream());
  if (B * P > 0) {
    if (d_O_re.is_contiguous()) {
      FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_re_tmp.data(), d_O_re.data(), B * P * sizeof(T),
                                          cudaMemcpyDeviceToDevice, ctx.stream()));
    } else {
      FERMINET_CUDA_CHECK(cudaMemcpy2DAsync(d_re_tmp.data(), P * sizeof(T), d_O_re.data(),
                                            d_O_re.ld() * sizeof(T), P * sizeof(T), B,
                                            cudaMemcpyDeviceToDevice, ctx.stream()));
    }
    if (d_O_im.is_contiguous()) {
      FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_im_tmp.data(), d_O_im.data(), B * P * sizeof(T),
                                          cudaMemcpyDeviceToDevice, ctx.stream()));
    } else {
      FERMINET_CUDA_CHECK(cudaMemcpy2DAsync(d_im_tmp.data(), P * sizeof(T), d_O_im.data(),
                                            d_O_im.ld() * sizeof(T), P * sizeof(T), B,
                                            cudaMemcpyDeviceToDevice, ctx.stream()));
    }
  }
  return step_complex_inplace(ctx, d_params_inout, d_re_tmp.matrix_view(B, P),
                              d_im_tmp.matrix_view(B, P), d_local_energy_re, d_local_energy_im,
                              d_walker_weights);
}

template <typename T>
void GpuSpringOptimizer<T>::reset_velocity(CudaContext& ctx) {
  if (num_params_ > 0 && d_phi_.size() == num_params_) {
    FERMINET_CUDA_CHECK(cudaMemsetAsync(d_phi_.data(), 0, num_params_ * sizeof(T), ctx.stream()));
  }
  prime_mu_ = -1.0;
  pending_prime_mu_ = -1.0;
  has_pending_prime_mu_ = false;
}

namespace {

__global__ void scale_eig_rhs_f64_kernel(const double* vt_rhs,
                                         const double* eigs,
                                         double* out,
                                         std::size_t B,
                                         std::size_t nrhs,
                                         double lam) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= B * nrhs) return;
  const std::size_t row = idx / nrhs;
  const double ev = fmax(eigs[row], 0.0);
  out[idx] = vt_rhs[idx] / fmax(ev + lam, 1.0e-30);
}

template <typename T>
__global__ void spring_grad_and_precond_kernel(const T* ot_eps,
                                               const T* d_vec,
                                               const T* d_inv_sqrt,
                                               std::size_t P,
                                               T* g_1x_out,
                                               T* precond_grad_out) {
  const std::size_t j = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (j >= P) return;
  const double oe = static_cast<double>(ot_eps[j]);
  if (g_1x_out != nullptr) {
    g_1x_out[j] = static_cast<T>(sqrt(fmax(static_cast<double>(d_vec[j]), 0.0)) * oe);
  }
  if (precond_grad_out != nullptr) {
    precond_grad_out[j] = static_cast<T>(static_cast<double>(d_inv_sqrt[j]) * oe);
  }
}

template <typename T>
__global__ void scale_rows_by_sqrt_d_kernel(const T* d_vec,
                                            ConstDeviceMatrixView<T> V_kp,
                                            DeviceMatrixView<T> out_kp) {
  const std::size_t j = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t r = blockIdx.y;
  if (r >= V_kp.rows() || j >= V_kp.cols()) return;
  const double sd = sqrt(fmax(static_cast<double>(d_vec[j]), 0.0));
  out_kp(r, j) = static_cast<T>(sd * static_cast<double>(V_kp(r, j)));
}

}  // namespace

template <typename T>
std::vector<SecondOrderCandidateOut> GpuSpringOptimizer<T>::prepare_and_generate_candidates_inplace(
    CudaContext& ctx,
    const T* d_params,
    DeviceMatrixView<T> d_O_inout,
    const T* d_eps_bar,
    double loss_re,
    double variance,
    const T* d_walker_weights,
    const std::vector<SecondOrderCandidateSpec>& specs,
    T* const* d_deltas_out,
    T* const* d_phis_out,
    T* d_precond_grad_out,
    T* d_g_1x_out,
    const T* d_raw_local_energy) {
  const std::size_t B = d_O_inout.rows();
  const std::size_t P = d_O_inout.cols();
  const std::size_t M = specs.size();
  std::vector<SecondOrderCandidateOut> results(M);
  has_pending_prime_mu_ = false;
  pending_prime_mu_ = -1.0;
  if (!initialized_) {
    if (num_params_ > 0 && P != num_params_) {
      throw std::invalid_argument("GpuSpringOptimizer: num_params mismatch");
    }
    init(ctx, P, d_params);
  } else if (num_params_ != P || d_phi_.size() != P) {
    throw std::invalid_argument("GpuSpringOptimizer: num_params mismatch");
  }
  if (B == 0 || P == 0) return results;

  const std::int64_t t = step_;
  const auto sgdr =
      ferminet::opt::eval_sgdr_schedule(t, cfg_.robust.total_iterations, cfg_.robust);
  const double eff_lr = cfg_.lr.eval(t) * cfg_.step_scale * sgdr.lr_mult;
  double mu_t = cfg_.momentum.eval(t);
  const bool use_prime = cfg_.robust.prime_momentum && B > 0;
  const bool any_spec_mom = std::any_of(specs.begin(), specs.end(),
                                        [](const SecondOrderCandidateSpec& s) {
                                          return s.include_momentum;
                                        });
  const bool any_mom = any_spec_mom && (mu_t != 0.0 || (use_prime && t > 0));
  const bool use_gauge = (cfg_.gram.mean_score_weight > 0.0);

  if (d_eps_bar != d_eps_bar_b_.data()) {
    d_eps_bar_b_.resize(B, false, ctx.stream());
    FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_eps_bar_b_.data(), d_eps_bar, B * sizeof(T),
                                        cudaMemcpyDeviceToDevice, ctx.stream()));
  }
  if (d_weights_b_.size() != B || d_walker_weights == nullptr ||
      d_walker_weights != d_weights_b_.data()) {
    d_weights_b_.resize(B, false, ctx.stream());
    init_normalized_weights_kernel<T>
        <<<1, kBlockThreads, 0, ctx.stream()>>>(d_walker_weights, d_weights_b_.data(), B);
        FERMINET_CUDA_LAUNCH_CHECK();
  }
  d_sqrt_weights_b_.resize(B, false, ctx.stream());
  if constexpr (std::is_same_v<T, double>) {
    d_w_ratio_b_.resize(B, false, ctx.stream());
  }
  precompute_walker_weight_tables_kernel<T><<<1, kBlockThreads, 0, ctx.stream()>>>(
      d_weights_b_.data(), d_sqrt_weights_b_.data(),
      std::is_same_v<T, double> ? d_w_ratio_b_.data() : nullptr, B);
  FERMINET_CUDA_LAUNCH_CHECK();

  // 1. Coalesced column stats + FP64 diagonal Fisher EMA (saved in `d_ema_backup_`):
  const double gamma_f = cfg_.precond.ema_decay;
  const double bias_corr = std::max(1.0 - std::pow(gamma_f, static_cast<double>(t + 1)), 1.0e-8);
  const unsigned int p_blk = static_cast<unsigned int>((P + kBlockThreads - 1) / kBlockThreads);
  const unsigned int b_blk = static_cast<unsigned int>((B + kBlockThreads - 1) / kBlockThreads);
  spring_col_stats_ema_kernel<T><<<p_blk, kBlockThreads, 0, ctx.stream()>>>(
      d_O_inout, d_weights_b_.data(), d_w_ratio_b_.data(), gamma_f, 1.0 / bias_corr, d_mu_.data(),
      d_batch_diag_.data(), d_diag_ema_.data(), d_ema_backup_.data(), d_f_eff_.data());
  FERMINET_CUDA_LAUNCH_CHECK();

  if (cfg_.precond.per_leaf_rms && !precond_leaves_.empty()) {
    spring_per_leaf_rms_kernel<GpuLeafSpan>
        <<<static_cast<unsigned int>(precond_leaves_.size()), kBlockThreads, 0, ctx.stream()>>>(
            d_f_eff_.data(), d_precond_leaves_.data(), precond_leaves_.size());
        FERMINET_CUDA_LAUNCH_CHECK();
  }

  // 2. Diagonal preconditioner `(D, D^{-1/2})`, `gram_trace`, `d_sqrt_prev`, `m_tilde`:
  double gram_trace = 0.0;
  {
    DeviceArenaScope scope(ctx.arena());
    const unsigned int nb = calc_reduce_blocks(P);
    double* d_part = ctx.arena().alloc<double>(nb);
    double inv_d_mean = 1.0;
    const double* d_src_for_precond = d_f_eff_.data();

    if (cfg_.precond.beta != 0.0 && cfg_.precond.normalize) {
      double* d_draw = ctx.arena().alloc<double>(P);
      spring_d_raw_partials_kernel<<<nb, kBlockThreads, 0, ctx.stream()>>>(
          d_f_eff_.data(), d_draw, P, true, 1.0, 0.0, 1.0, d_part);
      FERMINET_CUDA_LAUNCH_CHECK();
      launch_reduce_finalize_f64(ctx, d_part, nb, 1,
                                                                        d_scalars_.data());
      double f_sum = 0.0;
      d_scalars_.download(&f_sum, 1, ctx.stream());
      ctx.synchronize();
      const double f_mean = f_sum / static_cast<double>(P);
      const bool use_rel = (f_mean > 1.0e-30);
      const double inv_f_mean = use_rel ? (1.0 / f_mean) : 1.0;

      spring_d_raw_partials_kernel<<<nb, kBlockThreads, 0, ctx.stream()>>>(
          d_f_eff_.data(), d_draw, P, use_rel, inv_f_mean, cfg_.precond.eps, cfg_.precond.beta,
          d_part);
      FERMINET_CUDA_LAUNCH_CHECK();
      launch_reduce_finalize_f64(ctx, d_part, nb, 1,
                                                                        d_scalars_.data());
      double d_raw_sum = 0.0;
      d_scalars_.download(&d_raw_sum, 1, ctx.stream());
      ctx.synchronize();
      inv_d_mean = 1.0 / std::max(d_raw_sum / static_cast<double>(P), 1.0e-30);
      d_src_for_precond = d_draw;
    }

    spring_finalize_precond_partials_kernel<T><<<nb, kBlockThreads, 0, ctx.stream()>>>(
        d_src_for_precond, d_batch_diag_.data(), d_phi_.data(), d_mu_.data(), P, cfg_.precond.beta,
        cfg_.precond.normalize, inv_d_mean, cfg_.precond.eps, any_mom, use_gauge, d_D_.data(),
        d_D_inv_sqrt_.data(), d_work_p1_.data(), d_work_p2_.data(), d_part);
    FERMINET_CUDA_LAUNCH_CHECK();
    launch_reduce_finalize_f64(ctx, d_part, nb, 1,
                                                                      d_scalars_.data());
    d_scalars_.download(&gram_trace, 1, ctx.stream());
    ctx.synchronize();
  }
  double gram_trace_mean = ferminet::opt::compute_intensive_gram_trace_mean(gram_trace, B, false);

  // 3. Center & scale `d_O_inout` IN-PLACE into `O_tilde`:
  {
    const dim3 grid(p_blk, static_cast<unsigned int>(B));
    spring_center_scale_otilde_kernel<T><<<grid, kBlockThreads, 0, ctx.stream()>>>(
        d_O_inout, d_sqrt_weights_b_.data(), d_mu_.data(), d_D_inv_sqrt_.data(), d_O_inout);
    FERMINET_CUDA_LAUNCH_CHECK();
  }

  // 4. Project `o_prev = O_tilde * d_sqrt_prev` and `h_re = O_tilde * m_tilde`:
  d_proj_bk_.resize(2 * B, true, ctx.stream());
  if (any_mom || use_gauge) {
    launch_row_dots_2vec<T>(ctx, d_O_inout, any_mom ? d_work_p1_.data() : nullptr,
                            use_gauge ? d_work_p2_.data() : nullptr, T(0),
                            any_mom ? d_proj_bk_.data() : nullptr,
                            use_gauge ? (d_proj_bk_.data() + B) : nullptr);
  }

  // 5. Compute `g_1x = O_bar^T * eps_bar = D^{1/2} O_tilde^T * eps_bar` & optional `D^{-1} g_1x`:
  DeviceArenaScope cand_scope(ctx.arena());
  T* d_g_1x = (d_g_1x_out != nullptr) ? d_g_1x_out : ctx.arena().alloc<T>(P);
  {
    DeviceArenaScope g_scope(ctx.arena());
    T* d_ot_eps = ctx.arena().alloc<T>(P);
    col_dots_1or2_kernel<T><<<p_blk, kBlockThreads, 0, ctx.stream()>>>(
        d_O_inout, d_eps_bar_b_.data(), nullptr, d_ot_eps, nullptr);
    FERMINET_CUDA_LAUNCH_CHECK();
    spring_grad_and_precond_kernel<T><<<p_blk, kBlockThreads, 0, ctx.stream()>>>(
        d_ot_eps, d_D_.data(), d_D_inv_sqrt_.data(), P, d_g_1x, d_precond_grad_out);
    FERMINET_CUDA_LAUNCH_CHECK();
  }

  if (M == 0) return results;

  // 6. `[B, B]` Gram `G_c = O_tilde * O_tilde^T` + ONE FP64 eigendecomposition `G_c = V diag(sigma) V^T`:
  d_G_t_.resize(B * B, false, ctx.stream());
  launch_gram_syrk_fast<T>(ctx, d_O_inout.data(), B, P, d_O_inout.ld(), T(0), d_G_t_.data());

  d_G_f64_.resize(B * B, false, ctx.stream());
  d_G_chol_f64_.resize(B * B, false, ctx.stream());
  d_eigvals_f64_.resize(B, false, ctx.stream());
  d_rhs_f64_.resize(2 * B, false, ctx.stream());
  d_dual_bk_.resize(2 * B, false, ctx.stream());
  d_o_bar_phi_f64_.resize(B, false, ctx.stream());
  d_backproj_pk_.resize(2 * P, false, ctx.stream());

  // Optional #1 PS-Clip / Huber-IRLS algebraic O(B^2) re-centering (keeps `d_O_inout` untouched
  // so SLM's `apply_o_bar_basis` stays exact on base weights `p_b`!):
  const unsigned int bb_blk = static_cast<unsigned int>((B * B + kBlockThreads - 1) / kBlockThreads);
  double ps_clip_ess_ratio = 1.0;
  bool ps_clip_reweighted = false;
  double* d_ps_q = nullptr;
  double* d_ps_u = nullptr;
  const T* d_mu_active = d_mu_.data();

  if (cfg_.robust.ps_clip && B > 0) {
    double* d_gdiag = ctx.arena().alloc<double>(B);
    robust_detail::extract_gram_diag_f64_kernel<T>
        <<<b_blk, kBlockThreads, 0, ctx.stream()>>>(d_G_t_.data(), B, d_gdiag);
        FERMINET_CUDA_LAUNCH_CHECK();
    std::vector<double> h_gdiag(B, 0.0);
    std::vector<T> h_wt(B), h_el_t(B);
    FERMINET_CUDA_CHECK(cudaMemcpyAsync(h_gdiag.data(), d_gdiag, B * sizeof(double),
                                        cudaMemcpyDeviceToHost, ctx.stream()));
    FERMINET_CUDA_CHECK(cudaMemcpyAsync(h_wt.data(), d_weights_b_.data(), B * sizeof(T),
                                        cudaMemcpyDeviceToHost, ctx.stream()));
    if (d_raw_local_energy != nullptr) {
      FERMINET_CUDA_CHECK(cudaMemcpyAsync(h_el_t.data(), d_raw_local_energy, B * sizeof(T),
                                          cudaMemcpyDeviceToHost, ctx.stream()));
    } else {
      FERMINET_CUDA_CHECK(cudaMemcpyAsync(h_el_t.data(), d_eps_bar_b_.data(), B * sizeof(T),
                                          cudaMemcpyDeviceToHost, ctx.stream()));
    }
    ctx.synchronize();

    std::vector<double> h_p(B, 0.0), h_s(B, 0.0), h_el(B, 0.0);
    for (std::size_t b = 0; b < B; ++b) {
      h_p[b] = static_cast<double>(h_wt[b]);
      h_s[b] = (h_p[b] > 1.0e-30 && h_gdiag[b] > 0.0) ? std::sqrt(h_gdiag[b] / h_p[b]) : 0.0;
      if (d_raw_local_energy != nullptr) {
        h_el[b] = static_cast<double>(h_el_t[b]);
      } else {
        h_el[b] = (h_p[b] > 1.0e-30) ? (static_cast<double>(h_el_t[b]) / std::sqrt(h_p[b])) : 0.0;
      }
    }

    const auto ps = robust_detail::compute_ps_clip_weights_host(
        h_p.data(), h_s.data(), h_el.data(), B, cfg_.robust.ps_clip_c_o, cfg_.robust.ps_clip_c_e,
        cfg_.robust.ps_clip_ess_min);
    ps_clip_ess_ratio = ps.ess_ratio;

    if (ps.any_downweighted) {
      ps_clip_reweighted = true;
      d_ps_q = ctx.arena().alloc<double>(B);
      d_ps_u = ctx.arena().alloc<double>(B);
      double* d_ps_wshift = ctx.arena().alloc<double>(B);
      FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_ps_q, ps.q.data(), B * sizeof(double),
                                          cudaMemcpyHostToDevice, ctx.stream()));
      FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_ps_u, ps.u.data(), B * sizeof(double),
                                          cudaMemcpyHostToDevice, ctx.stream()));
      FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_ps_wshift, ps.w_shift.data(), B * sizeof(double),
                                          cudaMemcpyHostToDevice, ctx.stream()));
      ctx.synchronize();

      symmetrize_promote_gram_f64_kernel<T><<<bb_blk, kBlockThreads, 0, ctx.stream()>>>(
          d_G_t_.data(), d_G_f64_.data(), d_G_chol_f64_.data(), B, 0.0);
      FERMINET_CUDA_LAUNCH_CHECK();

      if (use_gauge) {
        T* d_mu_eff = ctx.arena().alloc<T>(P);
        DeviceArenaScope gm_scope(ctx.arena());
        double* d_gc_wshift = ctx.arena().alloc<double>(B);
        blas::gemv<double>(ctx, blas::Transpose::kNoTrans, B, B, 1.0, d_G_f64_.data(), B,
                           d_ps_wshift, 0.0, d_gc_wshift);
        robust_detail::add_f64_to_t_vec_kernel<T><<<b_blk, kBlockThreads, 0, ctx.stream()>>>(
            d_proj_bk_.data() + B, d_gc_wshift, B, d_proj_bk_.data() + B);
        FERMINET_CUDA_LAUNCH_CHECK();

        T* d_wshift_t = ctx.arena().alloc<T>(B);
        T* d_ot_wshift = ctx.arena().alloc<T>(P);
        cast_vec_kernel<double, T>
            <<<b_blk, kBlockThreads, 0, ctx.stream()>>>(d_ps_wshift, d_wshift_t, B);
            FERMINET_CUDA_LAUNCH_CHECK();
        col_dots_1or2_kernel<T><<<p_blk, kBlockThreads, 0, ctx.stream()>>>(
            d_O_inout, d_wshift_t, nullptr, d_ot_wshift, nullptr);
        FERMINET_CUDA_LAUNCH_CHECK();
        robust_detail::ps_clip_update_mu_gauge_kernel<T>
            <<<p_blk, kBlockThreads, 0, ctx.stream()>>>(d_mu_.data(), d_D_.data(), d_ot_wshift, P,
                                                        d_mu_eff);
            FERMINET_CUDA_LAUNCH_CHECK();
        d_mu_active = d_mu_eff;
      }

      robust_detail::launch_ps_clip_scale_gram_f64(ctx, d_G_f64_.data(), d_ps_q, B);
      {
        DeviceArenaScope rc_scope(ctx.arena());
        double* d_gqu = ctx.arena().alloc<double>(B);
        double* d_utgqu = ctx.arena().alloc<double>(1);
        blas::gemv<double>(ctx, blas::Transpose::kNoTrans, B, B, 1.0, d_G_f64_.data(), B, d_ps_u,
                           0.0, d_gqu);
        const unsigned int nb_b = calc_reduce_blocks(B);
        double* d_part_b = ctx.arena().alloc<double>(nb_b);
        dot_partials_f64_kernel<double>
            <<<nb_b, kBlockThreads, 0, ctx.stream()>>>(d_ps_u, d_gqu, B, d_part_b);
            FERMINET_CUDA_LAUNCH_CHECK();
        launch_reduce_finalize_f64(ctx, d_part_b, nb_b, 1,
                                                                          d_utgqu);
        robust_detail::launch_ps_clip_recenter_gram_f64(ctx, d_G_f64_.data(), nullptr, d_ps_u, d_gqu,
                                                        d_utgqu, B, 0.0);
        double h_utgqu = 0.0;
        FERMINET_CUDA_CHECK(cudaMemcpyAsync(&h_utgqu, d_utgqu, sizeof(double),
                                            cudaMemcpyDeviceToHost, ctx.stream()));
        ctx.synchronize();
        double tr_q = 0.0;
        for (std::size_t b = 0; b < B; ++b) tr_q += ps.q[b] * ps.q[b] * h_gdiag[b];
        gram_trace = std::max(tr_q - h_utgqu, 0.0);
        gram_trace_mean = ferminet::opt::compute_intensive_gram_trace_mean(gram_trace, B, false);
      }

      if (any_mom) {
        robust_detail::ps_clip_apply_proj_q_vec_kernel<T><<<1, kBlockThreads, 0, ctx.stream()>>>(
            d_proj_bk_.data(), d_ps_q, d_ps_u, B, d_proj_bk_.data());
        FERMINET_CUDA_LAUNCH_CHECK();
      }
      if (use_gauge) {
        robust_detail::ps_clip_apply_proj_q_vec_kernel<T><<<1, kBlockThreads, 0, ctx.stream()>>>(
            d_proj_bk_.data() + B, d_ps_q, d_ps_u, B, d_proj_bk_.data() + B);
        FERMINET_CUDA_LAUNCH_CHECK();
      }

      if (d_raw_local_energy != nullptr) {
        std::vector<double> h_eps_new;
        double mean_ps = 0.0, var_ps = 0.0;
        robust_detail::compute_reweighted_eps_bar_host(
            h_el.data(), ps.p_tilde.data(), B, cfg_.clip_local_energy, cfg_.clip_from_median,
            cfg_.center_at_clipped_energy, h_eps_new, mean_ps, var_ps);
        if constexpr (std::is_same_v<T, double>) {
          d_eps_bar_b_.upload(h_eps_new.data(), B, ctx.stream());
        } else {
          std::vector<float> h_eps_f(B);
          for (std::size_t b = 0; b < B; ++b) h_eps_f[b] = static_cast<float>(h_eps_new[b]);
          d_eps_bar_b_.upload(h_eps_f.data(), B, ctx.stream());
        }
        ctx.synchronize();
      } else {
        robust_detail::ps_clip_apply_proj_q_vec_kernel<T><<<1, kBlockThreads, 0, ctx.stream()>>>(
            d_eps_bar_b_.data(), d_ps_q, d_ps_u, B, d_eps_bar_b_.data());
        FERMINET_CUDA_LAUNCH_CHECK();
      }

      if (P > 0) {
        robust_detail::ps_clip_recompute_spring_ema_kernel<T>
            <<<p_blk, kBlockThreads, 0, ctx.stream()>>>(
                ConstDeviceMatrixView<T>(d_O_inout.data(), B, P, d_O_inout.ld()), d_D_.data(),
                d_ps_q, d_ps_wshift, cfg_.precond.ema_decay, d_ema_backup_.data(),
                d_diag_ema_.data());
            FERMINET_CUDA_LAUNCH_CHECK();
      }
    }
  }

  if (!ps_clip_reweighted) {
    symmetrize_promote_gram_f64_kernel<T><<<bb_blk, kBlockThreads, 0, ctx.stream()>>>(
        d_G_t_.data(), d_G_f64_.data(), d_G_chol_f64_.data(), B, 0.0);
    FERMINET_CUDA_LAUNCH_CHECK();
  }
  blas::syevd_device<double>(ctx, ConstDeviceMatrixView<double>(d_G_f64_.data(), B, B, B),
                             d_eigvals_f64_.data(),
                             DeviceMatrixView<double>(d_G_chol_f64_.data(), B, B, B));

  // Optional #3 PRIME-SR adaptive momentum (reuses the already-computed FP64 eigendecomposition;
  // stored in `pending_prime_mu_` so `reject_step()` preserves `prime_mu_` bit-for-bit!):
  double prime_rho_range = 0.0;
  double prime_cos_theta = 0.0;
  double prime_d_eff = 0.0;
  if (use_prime && any_spec_mom) {
    std::vector<double> h_sigma(B, 0.0);
    d_eigvals_f64_.download(h_sigma.data(), B, ctx.stream());
    ctx.synchronize();
    for (double& sv : h_sigma) sv = (std::isfinite(sv) && sv > 0.0) ? sv : 0.0;

    const double base_prime_mu =
        (prime_mu_ < 0.0) ? std::clamp(mu_t, 0.0, cfg_.robust.prime_mu_max) : prime_mu_;
    double prev_d_norm_sq = 0.0;
    double h_dots[3]{0.0, 0.0, 0.0};
    std::vector<double> h_vt_oprev(B, 0.0);
    if (P > 0 && any_mom) {
      DeviceArenaScope pr_scope(ctx.arena());
      const unsigned int nb_p = calc_reduce_blocks(P);
      double* d_part_p = ctx.arena().alloc<double>(2 * nb_p);
      spring_phi_norms_partials_kernel<T>
          <<<nb_p, kBlockThreads, 0, ctx.stream()>>>(d_phi_.data(), d_D_.data(), P, d_part_p);
          FERMINET_CUDA_LAUNCH_CHECK();
      launch_reduce_finalize_f64(ctx, d_part_p, nb_p, 1,
                                                                        d_scalars_.data());
      robust_detail::vec_pair_dots_f64_kernel<T, T><<<1, kBlockThreads, 0, ctx.stream()>>>(
          d_proj_bk_.data(), d_eps_bar_b_.data(), B, d_scalars_.data() + 1);
      FERMINET_CUDA_LAUNCH_CHECK();
      double* d_oprev_f64 = ctx.arena().alloc<double>(B);
      double* d_vt_oprev = ctx.arena().alloc<double>(B);
      cast_vec_kernel<T, double>
          <<<b_blk, kBlockThreads, 0, ctx.stream()>>>(d_proj_bk_.data(), d_oprev_f64, B);
          FERMINET_CUDA_LAUNCH_CHECK();
      blas::gemv<double>(ctx, blas::Transpose::kTrans, B, B, 1.0, d_G_chol_f64_.data(), B,
                         d_oprev_f64, 0.0, d_vt_oprev);
      double h_pr[4]{0.0, 0.0, 0.0, 0.0};
      d_scalars_.download(h_pr, 4, ctx.stream());
      FERMINET_CUDA_CHECK(cudaMemcpyAsync(h_vt_oprev.data(), d_vt_oprev, B * sizeof(double),
                                          cudaMemcpyDeviceToHost, ctx.stream()));
      ctx.synchronize();
      prev_d_norm_sq = h_pr[0];
      h_dots[0] = h_pr[1];
      h_dots[1] = h_pr[2];
      h_dots[2] = h_pr[3];
    }
    const double lam_ref =
        (cfg_.robust.ms_sr && last_ms_lambda_ > 0.0)
            ? last_ms_lambda_
            : std::max(specs[M / 2].damping, 1.0e-30);
    const auto pr = robust_detail::compute_prime_sr_momentum_host(
        h_sigma, h_vt_oprev, prev_d_norm_sq, h_dots[0], h_dots[1], h_dots[2], lam_ref,
        base_prime_mu, cfg_.robust);
    mu_t = pr.mu_new;
    pending_prime_mu_ = pr.mu_new;
    has_pending_prime_mu_ = true;
    prime_rho_range = pr.rho_range;
    prime_cos_theta = pr.cos_theta;
    prime_d_eff = pr.d_eff;
  }

  // Optional WD target vector (shared across candidates that enable WD):
  const bool need_any_wd =
      (cfg_.weight_decay > 0.0 && cfg_.weight_decay_mode != ferminet::opt::WeightDecayMode::None &&
       std::any_of(specs.begin(), specs.end(), [](const SecondOrderCandidateSpec& s) { return s.apply_wd; }));
  T* d_w_wd = nullptr;
  double* d_vt_qwd_f64 = nullptr;
  const double wd_coeff_base = need_any_wd ? std::min(eff_lr * cfg_.weight_decay, 0.5) : 0.0;
  if (need_any_wd) {
    d_w_wd = ctx.arena().alloc<T>(P);
    if (cfg_.weight_decay_mode == ferminet::opt::WeightDecayMode::NullspaceSpherical) {
      build_spherical_isotropy_target_gpu<T>(ctx, d_params, blocks_, P, d_w_wd);
    } else {
      const bool use_anchor =
          (cfg_.weight_decay_mode == ferminet::opt::WeightDecayMode::NullspaceAnchor &&
           d_anchor_params_.size() == P);
      build_wd_target_kernel<T><<<p_blk, kBlockThreads, 0, ctx.stream()>>>(
          d_params, d_wd_mask_.data(), d_anchor_params_.data(), use_anchor, P, d_w_wd);
      FERMINET_CUDA_LAUNCH_CHECK();
    }
    if (cfg_.weight_decay_mode != ferminet::opt::WeightDecayMode::Decoupled) {
      // Allocate `d_vt_qwd_f64` in outer `cand_scope` BEFORE opening `wd_prep_scope` so it persists
      // across the candidate loop below!
      d_vt_qwd_f64 = ctx.arena().alloc<double>(B);
      DeviceArenaScope wd_prep_scope(ctx.arena());
      T* d_tmp_p = ctx.arena().alloc<T>(P);
      T* d_qw_t = ctx.arena().alloc<T>(B);
      double* d_qw_f64 = ctx.arena().alloc<double>(B);
      mul_sqrt_vec_kernel<T><<<p_blk, kBlockThreads, 0, ctx.stream()>>>(d_D_.data(), d_w_wd, d_tmp_p, P);
      FERMINET_CUDA_LAUNCH_CHECK();
      launch_row_dots_2vec<T>(ctx, d_O_inout, d_tmp_p, nullptr, T(0), d_qw_t, nullptr);
      if (ps_clip_reweighted) {
        robust_detail::ps_clip_apply_proj_q_vec_kernel<T><<<1, kBlockThreads, 0, ctx.stream()>>>(
            d_qw_t, d_ps_q, d_ps_u, B, d_qw_t);
        FERMINET_CUDA_LAUNCH_CHECK();
      }
      cast_vec_kernel<T, double><<<b_blk, kBlockThreads, 0, ctx.stream()>>>(d_qw_t, d_qw_f64, B);
      FERMINET_CUDA_LAUNCH_CHECK();
      blas::gemv<double>(ctx, blas::Transpose::kTrans, B, B, 1.0, d_G_chol_f64_.data(), B,
                         d_qw_f64, 0.0, d_vt_qwd_f64);
    }
  }

  const std::size_t k_rhs = use_gauge ? 2 : 1;
  double* d_vt_rhs = ctx.arena().alloc<double>(B * k_rhs);
  double* d_vt_scaled = ctx.arena().alloc<double>(B * k_rhs);
  double* d_c_col_f64 = ctx.arena().alloc<double>(B);
  T* d_v_wd = need_any_wd ? ctx.arena().alloc<T>(P) : nullptr;

  for (std::size_t m = 0; m < M; ++m) {
    const SecondOrderCandidateSpec& spec = specs[m];
    const double lam_m = std::max(spec.damping, 1.0e-30);
    const double mu_m = spec.include_momentum ? mu_t : 0.0;
    const bool need_oprev_m = (mu_m != 0.0);

    build_dual_rhs_f64_kernel<T><<<b_blk, kBlockThreads, 0, ctx.stream()>>>(
        d_eps_bar_b_.data(), d_proj_bk_.data(), d_proj_bk_.data() + B, B, mu_m, need_oprev_m,
        use_gauge, d_rhs_f64_.data());
    FERMINET_CUDA_LAUNCH_CHECK();

    // Fast O(B^2 k_rhs) spectral solve using the already-computed FP64 eigenbasis:
    blas::gemm<double>(ctx, blas::Transpose::kTrans, blas::Transpose::kNoTrans, B, k_rhs, B, 1.0,
                       d_G_chol_f64_.data(), B, d_rhs_f64_.data(), k_rhs, 0.0, d_vt_rhs, k_rhs);
    {
      const unsigned int rk_blk =
          static_cast<unsigned int>((B * k_rhs + kBlockThreads - 1) / kBlockThreads);
      scale_eig_rhs_f64_kernel<<<rk_blk, kBlockThreads, 0, ctx.stream()>>>(
          d_vt_rhs, d_eigvals_f64_.data(), d_vt_scaled, B, k_rhs, lam_m);
      FERMINET_CUDA_LAUNCH_CHECK();
    }
    blas::gemm<double>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kNoTrans, B, k_rhs, B, 1.0,
                       d_G_chol_f64_.data(), B, d_vt_scaled, k_rhs, 0.0, d_rhs_f64_.data(), k_rhs);

    double u_re_re = 0.0;
    extract_dual_sol_and_cast_kernel<T><<<1, kBlockThreads, 0, ctx.stream()>>>(
        d_rhs_f64_.data(), B, use_gauge, d_c_col_f64, d_dual_bk_.data(), d_dual_bk_.data() + B,
        d_scalars_.data());
    FERMINET_CUDA_LAUNCH_CHECK();
    blas::gemv<double>(ctx, blas::Transpose::kNoTrans, B, B, 1.0, d_G_f64_.data(), B, d_c_col_f64,
                       0.0, d_o_bar_phi_f64_.data());
    if (need_oprev_m) {
      add_mu_oprev_f64_kernel<T><<<b_blk, kBlockThreads, 0, ctx.stream()>>>(
          d_o_bar_phi_f64_.data(), d_proj_bk_.data(), B, mu_m);
      FERMINET_CUDA_LAUNCH_CHECK();
    }
    if (use_gauge) {
      d_scalars_.download(&u_re_re, 1, ctx.stream());
    }

    // Back-project `[dual_c, u_re]` through `O_tilde^(p~)^T`:
    if (ps_clip_reweighted) {
      DeviceArenaScope bp_ps_scope(ctx.arena());
      T* d_dual_bp = ctx.arena().alloc<T>(k_rhs * B);
      robust_detail::ps_clip_apply_q_proj_T_rows_kernel<T>
          <<<static_cast<unsigned int>(k_rhs), kBlockThreads, 0, ctx.stream()>>>(
              ConstDeviceMatrixView<T>(d_dual_bk_.data(), k_rhs, B, B), d_ps_q, d_ps_u,
              DeviceMatrixView<T>(d_dual_bp, k_rhs, B, B));
          FERMINET_CUDA_LAUNCH_CHECK();
      col_dots_1or2_kernel<T><<<p_blk, kBlockThreads, 0, ctx.stream()>>>(
          d_O_inout, d_dual_bp, use_gauge ? (d_dual_bp + B) : nullptr,
          d_backproj_pk_.data(), use_gauge ? (d_backproj_pk_.data() + P) : nullptr);
      FERMINET_CUDA_LAUNCH_CHECK();
    } else {
      col_dots_1or2_kernel<T><<<p_blk, kBlockThreads, 0, ctx.stream()>>>(
          d_O_inout, d_dual_bk_.data(), use_gauge ? (d_dual_bk_.data() + B) : nullptr,
          d_backproj_pk_.data(), use_gauge ? (d_backproj_pk_.data() + P) : nullptr);
      FERMINET_CUDA_LAUNCH_CHECK();
    }

    double gauge_denom = 1.0;
    double gauge_alpha_norm_sq = 0.0;
    {
      DeviceArenaScope g_scope(ctx.arena());
      const unsigned int nb = calc_reduce_blocks(P);
      double* d_part = ctx.arena().alloc<double>(2 * nb);
      spring_assemble_phi_and_gauge_partials_kernel<T><<<nb, kBlockThreads, 0, ctx.stream()>>>(
          d_phi_.data(), d_D_inv_sqrt_.data(), d_mu_active, d_backproj_pk_.data(),
          d_backproj_pk_.data() + P, P, mu_m, use_gauge, d_work_p1_.data(), d_work_p2_.data(),
          d_part);
      FERMINET_CUDA_LAUNCH_CHECK();
      if (use_gauge) {
        launch_reduce_finalize_f64(ctx, d_part, nb, 2,
                                                                          d_scalars_.data());
        double h_gm[2]{0.0, 0.0};
        d_scalars_.download(h_gm, 2, ctx.stream());
        ctx.synchronize();
        gauge_denom = std::max(lam_m / cfg_.gram.mean_score_weight + lam_m * u_re_re + h_gm[0],
                               1.0e-30);
        const double alpha = h_gm[1] / gauge_denom;
        gauge_alpha_norm_sq = alpha * alpha;
        blas::axpy<T>(ctx, P, static_cast<T>(-alpha), d_work_p2_.data(), d_work_p1_.data());
        apply_gauge_to_obar_f64_kernel<T><<<b_blk, kBlockThreads, 0, ctx.stream()>>>(
            d_o_bar_phi_f64_.data(), d_rhs_f64_.data(), B, -lam_m * alpha);
        FERMINET_CUDA_LAUNCH_CHECK();
      }
    }

    double fs_norm_sq = 0.0, precond_norm_sq = 0.0, phi_norm_sq = 0.0;
    {
      DeviceArenaScope n_scope(ctx.arena());
      const unsigned int nb_b = calc_reduce_blocks(B);
      const unsigned int nb_p = calc_reduce_blocks(P);
      double* d_part_b = ctx.arena().alloc<double>(nb_b);
      double* d_part_p = ctx.arena().alloc<double>(2 * nb_p);
      dot_partials_f64_kernel<double>
          <<<nb_b, kBlockThreads, 0, ctx.stream()>>>(d_o_bar_phi_f64_.data(), nullptr, B, d_part_b);
          FERMINET_CUDA_LAUNCH_CHECK();
      spring_phi_norms_partials_kernel<T>
          <<<nb_p, kBlockThreads, 0, ctx.stream()>>>(d_work_p1_.data(), d_D_.data(), P, d_part_p);
          FERMINET_CUDA_LAUNCH_CHECK();
      launch_reduce_finalize_f64(ctx, d_part_b, nb_b, 1,
                                                                        d_scalars_.data());
      launch_reduce_finalize_f64(ctx, d_part_p, nb_p, 2,
                                                                        d_scalars_.data() + 1);
      double h_norms[3]{0.0, 0.0, 0.0};
      d_scalars_.download(h_norms, 3, ctx.stream());
      ctx.synchronize();
      fs_norm_sq = h_norms[0];
      precond_norm_sq = h_norms[1];
      phi_norm_sq = h_norms[2];
    }

    const ferminet::opt::TrustRegionResult tr = ferminet::opt::compute_trust_region_scale(
        eff_lr, spec.nc, cfg_.trust_region_metric, fs_norm_sq, precond_norm_sq, phi_norm_sq);

    const bool use_wd_m = need_any_wd && spec.apply_wd && (wd_coeff_base > 0.0);
    if (use_wd_m) {
      if (cfg_.weight_decay_mode == ferminet::opt::WeightDecayMode::Decoupled) {
        FERMINET_CUDA_CHECK(
            cudaMemcpyAsync(d_v_wd, d_w_wd, P * sizeof(T), cudaMemcpyDeviceToDevice, ctx.stream()));
      } else {
        DeviceArenaScope wd_m_scope(ctx.arena());
        double* d_z_wd = ctx.arena().alloc<double>(B);
        double* d_cw_f64 = ctx.arena().alloc<double>(B);
        T* d_cw_t = ctx.arena().alloc<T>(B);
        T* d_ot_cw = ctx.arena().alloc<T>(P);
        scale_eig_rhs_f64_kernel<<<b_blk, kBlockThreads, 0, ctx.stream()>>>(
            d_vt_qwd_f64, d_eigvals_f64_.data(), d_z_wd, B, 1, lam_m);
        FERMINET_CUDA_LAUNCH_CHECK();
        blas::gemv<double>(ctx, blas::Transpose::kNoTrans, B, B, 1.0, d_G_chol_f64_.data(), B,
                           d_z_wd, 0.0, d_cw_f64);
        cast_vec_kernel<double, T><<<b_blk, kBlockThreads, 0, ctx.stream()>>>(d_cw_f64, d_cw_t, B);
        FERMINET_CUDA_LAUNCH_CHECK();
        const T* d_cw_bp = d_cw_t;
        if (ps_clip_reweighted) {
          T* d_cw_mapped = ctx.arena().alloc<T>(B);
          robust_detail::ps_clip_apply_q_proj_T_rows_kernel<T><<<1, kBlockThreads, 0, ctx.stream()>>>(
              ConstDeviceMatrixView<T>(d_cw_t, 1, B, B), d_ps_q, d_ps_u,
              DeviceMatrixView<T>(d_cw_mapped, 1, B, B));
          FERMINET_CUDA_LAUNCH_CHECK();
          d_cw_bp = d_cw_mapped;
        }
        col_dots_1or2_kernel<T><<<p_blk, kBlockThreads, 0, ctx.stream()>>>(
            d_O_inout, d_cw_bp, nullptr, d_ot_cw, nullptr);
        FERMINET_CUDA_LAUNCH_CHECK();
        compute_nullspace_sub_kernel<T><<<p_blk, kBlockThreads, 0, ctx.stream()>>>(
            d_w_wd, d_D_inv_sqrt_.data(), d_ot_cw, P, d_v_wd);
        FERMINET_CUDA_LAUNCH_CHECK();
        if (use_gauge) {
          const double rhs_wd = dot_fp64_to_host<T>(ctx, P, d_mu_active, d_v_wd, d_scalars_);
          const double alpha_wd = rhs_wd / gauge_denom;
          blas::axpy<T>(ctx, P, static_cast<T>(-alpha_wd), d_work_p2_.data(), d_v_wd);
        }
      }
    }

    const double scale_1 = -eff_lr * tr.trust_scale;
    const double mom_scale = cfg_.constrain_momentum ? tr.trust_scale : 1.0;
    const double vel_scale =
        cfg_.constrain_momentum ? std::min(1.0, spec.scale_mult * mom_scale) : mom_scale;
    T* d_phi_dst = (d_phis_out != nullptr) ? d_phis_out[m] : nullptr;
    spring_write_candidate_kernel<T><<<p_blk, kBlockThreads, 0, ctx.stream()>>>(
        d_work_p1_.data(), use_wd_m ? d_v_wd : nullptr, P, scale_1,
        use_wd_m ? wd_coeff_base : 0.0, spec.scale_mult, vel_scale, d_deltas_out[m], d_phi_dst);
    FERMINET_CUDA_LAUNCH_CHECK();

    int h_bad = (!std::isfinite(loss_re) || !std::isfinite(tr.step_norm)) ? 1 : 0;
    if (h_bad == 0 && P > 0) {
      FERMINET_CUDA_CHECK(cudaMemsetAsync(d_info_.data(), 0, sizeof(int), ctx.stream()));
      const unsigned int nb_fin = calc_reduce_blocks(P);
      check_all_finite_kernel<T>
          <<<nb_fin, kBlockThreads, 0, ctx.stream()>>>(d_deltas_out[m], P, d_info_.data());
          FERMINET_CUDA_LAUNCH_CHECK();
      FERMINET_CUDA_CHECK(
          cudaMemcpyAsync(&h_bad, d_info_.data(), sizeof(int), cudaMemcpyDeviceToHost, ctx.stream()));
      ctx.synchronize();
    }
    const bool fin_ok = (h_bad == 0);
    const double g_dot_d =
        fin_ok ? dot_fp64_to_host<T>(ctx, P, d_g_1x, d_deltas_out[m], d_scalars_) : 0.0;

    SecondOrderCandidateOut& out = results[m];
    out.valid = fin_ok && std::isfinite(g_dot_d);
    out.grad_dot_delta_1x = g_dot_d;
    out.stats.step = t;
    out.stats.loss_re = loss_re;
    out.stats.variance = variance;
    out.stats.learning_rate = eff_lr;
    out.stats.damping = lam_m;
    out.stats.momentum = mu_m;
    out.stats.trust_scale = tr.trust_scale * spec.scale_mult;
    out.stats.norm_constraint = spec.nc;
    out.stats.step_norm = tr.step_norm * std::abs(spec.scale_mult);
    out.stats.fs_norm_sq = fs_norm_sq;
    out.stats.precond_norm_sq = precond_norm_sq;
    out.stats.phi_norm_sq = phi_norm_sq;
    out.stats.gram_trace_mean = gram_trace_mean;
    out.stats.gauge_alpha_norm_sq = gauge_alpha_norm_sq;
    out.stats.ps_clip_ess_ratio = ps_clip_ess_ratio;
    out.stats.prime_rho_range = prime_rho_range;
    out.stats.prime_cos_theta = prime_cos_theta;
    out.stats.prime_d_eff = prime_d_eff;
    out.stats.nan_rolled_back = !out.valid;
  }

  return results;
}

template <typename T>
void GpuSpringOptimizer<T>::apply_o_bar_basis(CudaContext& ctx,
                                              ConstDeviceMatrixView<T> d_O_tilde,
                                              ConstDeviceMatrixView<T> d_V_k_x_p,
                                              DeviceMatrixView<T> d_Y_b_x_k) const {
  const std::size_t B = d_O_tilde.rows();
  const std::size_t P = d_O_tilde.cols();
  const std::size_t k = d_V_k_x_p.rows();
  if (B == 0 || P == 0 || k == 0) return;
  DeviceArenaScope scope(ctx.arena());
  T* d_scaled_v = ctx.arena().alloc<T>(k * P);
  DeviceMatrixView<T> scaled_v(d_scaled_v, k, P, P);
  const unsigned int p_blk = static_cast<unsigned int>((P + kBlockThreads - 1) / kBlockThreads);
  const dim3 grid(p_blk, static_cast<unsigned int>(k));
  scale_rows_by_sqrt_d_kernel<T><<<grid, kBlockThreads, 0, ctx.stream()>>>(
      d_D_.data(), d_V_k_x_p, scaled_v);
  FERMINET_CUDA_LAUNCH_CHECK();
  blas::gemm<T>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kTrans, B, k, P, T(1),
                d_O_tilde.data(), d_O_tilde.ld(), d_scaled_v, P, T(0), d_Y_b_x_k.data(),
                d_Y_b_x_k.ld());
}

template <typename T>
void GpuSpringOptimizer<T>::commit_candidate(CudaContext& ctx,
                                             T* d_params_inout,
                                             const T* d_delta,
                                             const T* d_phi_next,
                                             double velocity_damp_if_null,
                                             bool advance_step) {
  const std::size_t P = num_params_;
  if (P > 0 && d_delta != nullptr) {
    blas::axpy<T>(ctx, P, T(1), d_delta, d_params_inout);
  }
  if (P > 0) {
    if (d_phi_next != nullptr) {
      FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_phi_.data(), d_phi_next, P * sizeof(T),
                                          cudaMemcpyDeviceToDevice, ctx.stream()));
      if (has_pending_prime_mu_) prime_mu_ = pending_prime_mu_;
    } else if (velocity_damp_if_null == 0.0) {
      FERMINET_CUDA_CHECK(cudaMemsetAsync(d_phi_.data(), 0, P * sizeof(T), ctx.stream()));
      prime_mu_ = -1.0;
    } else if (velocity_damp_if_null != 1.0) {
      blas::scal<T>(ctx, P, static_cast<T>(velocity_damp_if_null), d_phi_.data());
      if (has_pending_prime_mu_) prime_mu_ = pending_prime_mu_;
    } else if (has_pending_prime_mu_) {
      prime_mu_ = pending_prime_mu_;
    }
  }
  has_pending_prime_mu_ = false;
  pending_prime_mu_ = -1.0;
  if (advance_step) ++step_;
}

template <typename T>
void GpuSpringOptimizer<T>::reject_step(CudaContext& ctx, bool rollback_ema, bool advance_step) {
  if (rollback_ema && num_params_ > 0 && d_diag_ema_.size() == num_params_ &&
      d_ema_backup_.size() == num_params_) {
    FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_diag_ema_.data(), d_ema_backup_.data(),
                                        num_params_ * sizeof(double), cudaMemcpyDeviceToDevice,
                                        ctx.stream()));
  }
  has_pending_prime_mu_ = false;
  pending_prime_mu_ = -1.0;
  if (advance_step) ++step_;
}

template <typename T>
void GpuSpringOptimizer<T>::upload_state(CudaContext& ctx,
                                         const ferminet::opt::SpringState& host_state) {
  const std::size_t P = host_state.phi.size();
  init(ctx, P, nullptr);
  step_ = host_state.step;
  adaptive_var_ = host_state.adaptive_var;
  r2_state_ = ferminet::opt::Round2AdaptiveState{};
  prime_mu_ = host_state.prime_mu;
  pending_prime_mu_ = -1.0;
  has_pending_prime_mu_ = false;
  last_ms_lambda_ = host_state.last_ms_lambda;
  d_diag_ema_.upload(host_state.diag_fisher_ema.data(), P, ctx.stream());
  if constexpr (std::is_same_v<T, double>) {
    d_phi_.upload(host_state.phi.data(), P, ctx.stream());
    if (!host_state.anchor_params.empty()) {
      d_anchor_params_.upload(host_state.anchor_params.data(), host_state.anchor_params.size(),
                              ctx.stream());
    }
    ctx.synchronize();
  } else {
    std::vector<float> tmp(P);
    for (std::size_t j = 0; j < P; ++j) tmp[j] = static_cast<float>(host_state.phi[j]);
    d_phi_.upload(tmp.data(), P, ctx.stream());
    ctx.synchronize();
    if (!host_state.anchor_params.empty()) {
      tmp.resize(host_state.anchor_params.size());
      for (std::size_t j = 0; j < tmp.size(); ++j) {
        tmp[j] = static_cast<float>(host_state.anchor_params[j]);
      }
      d_anchor_params_.upload(tmp.data(), tmp.size(), ctx.stream());
      ctx.synchronize();
    }
  }
}

template <typename T>
ferminet::opt::SpringState GpuSpringOptimizer<T>::download_state(CudaContext& ctx) const {
  ferminet::opt::SpringState st;
  st.step = step_;
  st.adaptive_var = adaptive_var_;
  st.prime_mu = prime_mu_;
  st.last_ms_lambda = last_ms_lambda_;
  st.phi.resize(num_params_, 0.0);
  st.diag_fisher_ema.resize(num_params_, 0.0);
  if (num_params_ > 0) {
    d_diag_ema_.download(st.diag_fisher_ema.data(), num_params_, ctx.stream());
    if constexpr (std::is_same_v<T, double>) {
      d_phi_.download(st.phi.data(), num_params_, ctx.stream());
      if (!d_anchor_params_.empty()) {
        st.anchor_params.resize(d_anchor_params_.size());
        d_anchor_params_.download(st.anchor_params.data(), d_anchor_params_.size(), ctx.stream());
      }
      ctx.synchronize();
    } else {
      std::vector<float> tmp(num_params_);
      d_phi_.download(tmp.data(), num_params_, ctx.stream());
      ctx.synchronize();
      for (std::size_t j = 0; j < num_params_; ++j) st.phi[j] = static_cast<double>(tmp[j]);
      if (!d_anchor_params_.empty()) {
        tmp.resize(d_anchor_params_.size());
        d_anchor_params_.download(tmp.data(), tmp.size(), ctx.stream());
        ctx.synchronize();
        st.anchor_params.resize(tmp.size());
        for (std::size_t j = 0; j < tmp.size(); ++j) {
          st.anchor_params[j] = static_cast<double>(tmp[j]);
        }
      }
    }
  }
  return st;
}


template class GpuSpringOptimizer<float>;
template class GpuSpringOptimizer<double>;

}  // namespace ferminet::cuda::opt
