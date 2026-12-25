#include "src/cuda/net_nodusformer_internal.cuh"
#include "src/cuda/net_nodusformer_jastrow_fast.cuh"
#include "src/cuda/net_nodusformer_valgrad_fast.cuh"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <type_traits>
#include <vector>

namespace ferminet::cuda {

namespace {
using namespace detail_nf;
template <typename T>
__global__ void nf_orb_mse_loss_cot_warp_kernel(std::size_t B_c,
                                                std::size_t K_state,
                                                std::size_t K_det,
                                                std::size_t ne,
                                                std::size_t na,
                                                std::size_t nb,
                                                double inv_denom,
                                                const T* full_A,
                                                const T* target_alpha,
                                                const T* target_beta,
                                                T* cot_A_out,
                                                double* loss_b_out,
                                                std::size_t kdet_scf = 1) {
  const std::size_t b = (static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x) / 32;
  const int lane = threadIdx.x & 31;
  if (b >= B_c)
    return;

  const std::size_t k_tot = K_state * K_det;
  const std::size_t nn = ne * ne;
  const std::size_t total_items = k_tot * nn;
  const std::size_t w_base = b * total_items;

  double l_acc = 0.0;
  for (std::size_t idx = lane; idx < total_items; idx += 32) {
    const std::size_t ij = idx % nn;
    const std::size_t sk = idx / nn;
    const std::size_t s = sk / K_det;
    const std::size_t k = sk % K_det;
    const std::size_t i = ij / ne;
    const std::size_t j = ij % ne;
    const std::size_t t_idx = (b * K_state + s) * kdet_scf + (k % kdet_scf);

    double t_val = 0.0;
    if (i < na && j < na && target_alpha != nullptr) {
      t_val = static_cast<double>(target_alpha[t_idx * na * na + i * na + j]);
    } else if (i >= na && j >= na && nb > 0 && target_beta != nullptr) {
      t_val = static_cast<double>(target_beta[t_idx * nb * nb + (i - na) * nb + (j - na)]);
    }
    const double diff = static_cast<double>(full_A[w_base + idx]) - t_val;
    l_acc += diff * diff * inv_denom;
    if (cot_A_out != nullptr) {
      cot_A_out[w_base + idx] = static_cast<T>(2.0 * diff * inv_denom);
    }
  }
  const double l_sum = warp_sum_nf<double>(l_acc);
  if (lane == 0)
    loss_b_out[b] = l_sum;
}

}  // namespace

template <typename T>
double GpuNodusFormer<T>::eval_orbitals_mse_grad_chunk(CudaContext& ctx,
                                                       std::size_t B_c,
                                                       std::size_t B_total,
                                                       const T* d_R_c,
                                                       const T* d_target_alpha_c,
                                                       const T* d_target_beta_c,
                                                       T* d_grad_params_acc,
                                                       std::size_t kdet_scf) const {
  DeviceArenaScope scope(ctx.arena());
  const std::size_t ne = sys_.num_electrons();
  const std::size_t na = sys_.num_atoms();
  const std::size_t npairs = ne * ne;
  const std::size_t d_in = lay_.feat_spec.d1_in + 1;
  const std::size_t d_g = cfg_.embed_dim;
  const std::size_t d_a = lay_.many_body_dim;
  const std::size_t d_qk = cfg_.num_heads * cfg_.qk_dim;
  const std::size_t H = cfg_.num_heads;
  const std::size_t k_tot = lay_.k_tot;
  const std::size_t rank = cfg_.lowrank_rank;
  const std::size_t n_dense = lay_.dense_steps.size();
  const T inv_sqrt_qk = static_cast<T>(1.0 / std::sqrt(static_cast<double>(cfg_.qk_dim)));
  const T* P = d_params_.data();
  const bool need_grad = (d_grad_params_acc != nullptr);
  const bool use_pg_attn_fwd_fast =
      ((cfg_.qk_dim == 32 && cfg_.heads_dim == 32) || (cfg_.qk_dim == 48 && cfg_.heads_dim == 48) ||
       (cfg_.qk_dim == 64 && cfg_.heads_dim == 64)) &&
      nf_valgrad_fast::can_use_attn_fwd_smem<T>(ctx, ne, cfg_.qk_dim, cfg_.heads_dim);

  const std::size_t n_upairs = (ne * (ne - 1)) / 2;
  T* d_ae = (na > 0) ? ctx.arena().alloc<T>(B_c * ne * na * 3) : nullptr;
  T* d_r_ae = (na > 0) ? ctx.arena().alloc<T>(B_c * ne * na) : nullptr;
  if (na > 0) {
    detail_nf::launch_build_raw_ae_only<T>(ctx, B_c, ne, na, d_R_c, d_atoms_.data(), d_ae, d_r_ae);
  }

  DeviceMatrixView<T> feat = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, d_in);
  detail_nf::launch_build_1e_feat_with_spin_primal<T>(
      ctx, B_c, detail::GpuFeatureParams::from_spec(lay_.feat_spec, d_z_scales_.data()), d_ae, d_r_ae, d_spins_.data(),
      feat.data());

  DeviceMatrixView<T> pair_f_u =
      (n_upairs > 0) ? make_device_arena_matrix<T>(ctx.arena(), B_c * n_upairs, kPairFeatDim) : DeviceMatrixView<T>{};
  if (n_upairs > 0) {
    nf_jastrow_fast::launch_build_upair_rbf_primal_fast<T>(ctx, B_c, ne, n_upairs, d_R_c, d_spins_.data(),
                                                           pair_f_u.data(), nullptr, cfg_.use_core_rbf());
  }

  detail_nf::NodusBackboneState<T> bb_st;
  detail_nf::nf_forward_backbone<T>(*this, ctx, B_c, /*reuse=*/false, /*offset=*/0, feat, pair_f_u, bb_st,
                                    use_pg_attn_fwd_fast);
  auto& g_cur = bb_st.g_cur;
  auto& a_cur = bb_st.a_cur;
  const std::size_t n_ch = lay_.active_spin_counts.size();
  std::vector<DeviceMatrixView<T>> g_ch_v(n_ch), a_ch_v(n_ch), o1_lin(n_ch), olr_lin(n_ch);
  T* full_A = ctx.arena().alloc<T>(B_c * k_tot * ne * ne);
  T* plr = ctx.arena().alloc<T>(B_c * k_tot * ne * rank);
  const T* P_env_mse = detail_nf::build_eff_params_if_needed<T>(ctx, ctx.arena(), cfg_, lay_, num_params_, P);
  const bool use_lr_norm_mse = detail_nf::needs_nf_lr_head_norm(cfg_, lay_);
  double* d_lv_inv_r_mse = nullptr;
  std::vector<double*> d_olr_inv_r_mse(n_ch, nullptr);
  if (use_lr_norm_mse && need_grad) {
    d_lv_inv_r_mse = ctx.arena().alloc<double>(k_tot);
    detail_nf::launch_transform_lv_det_rms_norm<T>(ctx, k_tot, rank, ne, P + lay_.off_lowrank_v, nullptr,
                                                   d_lv_inv_r_mse);
    for (std::size_t ch = 0; ch < n_ch; ++ch) {
      d_olr_inv_r_mse[ch] = ctx.arena().alloc<double>(k_tot);
      detail_nf::launch_transform_olr_det_rms_norm<T>(ctx, d_a, k_tot, rank, P + lay_.orbital_lr[ch].off_w, nullptr,
                                                      d_olr_inv_r_mse[ch]);
    }
  }
  {
    ScopedHighPrecisionMatmul hp_guard(ctx);
    for (std::size_t ch = 0; ch < n_ch; ++ch) {
      const std::size_t ns = lay_.active_spin_counts[ch];
      const std::size_t s0 = lay_.active_spin_offsets[ch];
      const std::size_t m1 = k_tot * ne;
      const std::size_t mr = k_tot * rank;

      g_ch_v[ch] = make_device_arena_matrix<T>(ctx.arena(), B_c * ns, d_g);
      detail_nf::launch_gather_spin_rows<T>(ctx, B_c, ne, ns, s0, d_g, g_cur.data(), g_ch_v[ch].data());
      o1_lin[ch] = make_device_arena_matrix<T>(ctx.arena(), B_c * ns, m1);
      const auto& o1 = lay_.orbital_1e[ch];
      blas::gemm<T>(ctx, g_ch_v[ch], ConstDeviceMatrixView<T>(P + o1.off_w, d_g, m1), o1_lin[ch]);
      DeviceMatrixView<T> env1 = make_device_arena_matrix<T>(ctx.arena(), B_c * ns, m1);
      detail::cuda_eval_envelope_channel_primal_batch<T>(ctx, B_c, ne, s0, lay_.env_1e_spec, ch, P_env_mse,
                                                         d_kpoints_.data(), d_ae, d_r_ae, env1);
      detail_nf::launch_scatter_orb_env<T>(ctx, B_c, ne, ns, s0, k_tot, ne, o1_lin[ch].data(),
                                           o1.has_bias ? (P + o1.off_b) : nullptr, env1.data(), o1_lin[ch].data(),
                                           full_A);

      a_ch_v[ch] = make_device_arena_matrix<T>(ctx.arena(), B_c * ns, d_a);
      detail_nf::launch_gather_spin_rows<T>(ctx, B_c, ne, ns, s0, d_a, a_cur.data(), a_ch_v[ch].data());
      olr_lin[ch] = make_device_arena_matrix<T>(ctx.arena(), B_c * ns, mr);
      const auto& olr = lay_.orbital_lr[ch];
      blas::gemm<T>(ctx, a_ch_v[ch], ConstDeviceMatrixView<T>(P_env_mse + olr.off_w, d_a, mr), olr_lin[ch]);
      DeviceMatrixView<T> envr = make_device_arena_matrix<T>(ctx.arena(), B_c * ns, mr);
      detail::cuda_eval_envelope_channel_primal_batch<T>(ctx, B_c, ne, s0, lay_.env_lr_spec, ch, P_env_mse,
                                                         d_kpoints_.data(), d_ae, d_r_ae, envr);
      detail_nf::launch_scatter_orb_env<T>(ctx, B_c, ne, ns, s0, k_tot, rank, olr_lin[ch].data(), nullptr, envr.data(),
                                           nullptr, plr);
    }
  }

  detail_nf::launch_assemble_lowrank_A<T>(ctx, B_c, k_tot, ne, rank, nullptr, plr, P_env_mse + lay_.off_lowrank_v,
                                          full_A);

  const double inv_denom = 1.0 / static_cast<double>(B_total * lay_.num_states * cfg_.determinants * ne * ne);
  T* cot_A = need_grad ? ctx.arena().alloc<T>(B_c * k_tot * ne * ne) : nullptr;
  double* d_loss_b = ctx.arena().alloc<double>(B_c);
  nf_orb_mse_loss_cot_warp_kernel<T><<<static_cast<unsigned int>((B_c * 32 + 127) / 128), 128, 0, ctx.stream()>>>(
      B_c, lay_.num_states, cfg_.determinants, ne, sys_.n_alpha(), sys_.n_beta(), inv_denom, full_A, d_target_alpha_c,
      d_target_beta_c, cot_A, d_loss_b, kdet_scf);
  FERMINET_CUDA_LAUNCH_CHECK();

  if (need_grad) {
    DeviceMatrixView<T> dg_cur = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, d_g);
    DeviceMatrixView<T> da_cur = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, d_a);
    FERMINET_CUDA_CHECK(cudaMemsetAsync(dg_cur.data(), 0, dg_cur.size() * sizeof(T), ctx.stream()));
    FERMINET_CUDA_CHECK(cudaMemsetAsync(da_cur.data(), 0, da_cur.size() * sizeof(T), ctx.stream()));

    T* dP = ctx.arena().alloc<T>(B_c * k_tot * ne * rank);
    detail_nf::launch_lowrank_dP<T>(ctx, B_c, k_tot, ne, rank, cot_A, P_env_mse + lay_.off_lowrank_v, dP);

    const std::size_t M_mats = B_c * k_tot;
    const std::size_t sz_v = k_tot * rank * ne;
    T* dV_b = ctx.arena().alloc<T>(B_c * sz_v);
    blas::gemm_strided_batched<T>(ctx, blas::Transpose::kTrans, blas::Transpose::kNoTrans, rank, ne, ne, T(1), plr,
                                  rank, static_cast<long long>(ne * rank), cot_A, ne, static_cast<long long>(ne * ne),
                                  T(0), dV_b, ne, static_cast<long long>(rank * ne), M_mats);
    if (use_lr_norm_mse) {
      detail_nf::launch_apply_lv_det_rms_norm_vjp_per_walker<T>(ctx, B_c, k_tot, rank, ne, P + lay_.off_lowrank_v,
                                                                d_lv_inv_r_mse, dV_b);
    }
    detail::commit_per_walker_param_block<T>(ctx, B_c, B_total, dV_b, lay_.off_lowrank_v, sz_v, nullptr,
                                             d_grad_params_acc, {}, nullptr, lay_.blk_lowrank_v);

    for (std::size_t ch = 0; ch < n_ch; ++ch) {
      const std::size_t ns = lay_.active_spin_counts[ch];
      const std::size_t s0 = lay_.active_spin_offsets[ch];
      const std::size_t m1 = k_tot * ne;
      const std::size_t mr = k_tot * rank;

      DeviceMatrixView<T> dY1 = make_device_arena_matrix<T>(ctx.arena(), B_c * ns, m1);
      detail_nf::launch_gather_dorb_channel<T>(ctx, B_c, ne, ns, s0, k_tot, ne, cot_A, dY1.data());
      DeviceMatrixView<T> dX1 = make_device_arena_matrix<T>(ctx.arena(), B_c * ns, m1);
      detail_nf::eval_nf_envelope_channel_vjp<T>(ctx, B_c, B_total, ne, s0, cfg_, lay_.env_1e_spec, ch, P,
                                                 d_kpoints_.data(), d_ae, d_r_ae, o1_lin[ch], dY1, dX1,
                                                 d_grad_params_acc, {}, nullptr, nullptr);
      DeviceMatrixView<T> dg_ch = make_device_arena_matrix<T>(ctx.arena(), B_c * ns, d_g);
      const auto& o1 = lay_.orbital_1e[ch];
      cuda_linear_vjp_batched<T>(ctx, g_ch_v[ch], B_c, ns, ConstDeviceMatrixView<T>(P + o1.off_w, d_g, m1), dX1, dg_ch,
                                 DeviceMatrixView<T>(d_grad_params_acc + o1.off_w, d_g, m1),
                                 o1.has_bias ? (d_grad_params_acc + o1.off_b) : nullptr, true, false);
      detail_nf::launch_scatter_add_spin_dx<T>(ctx, B_c, ne, ns, s0, d_g, dg_ch.data(), dg_cur.data());

      DeviceMatrixView<T> dYr = make_device_arena_matrix<T>(ctx.arena(), B_c * ns, mr);
      detail_nf::launch_gather_dorb_channel<T>(ctx, B_c, ne, ns, s0, k_tot, rank, dP, dYr.data());
      DeviceMatrixView<T> dXr = make_device_arena_matrix<T>(ctx.arena(), B_c * ns, mr);
      detail_nf::eval_nf_envelope_channel_vjp<T>(ctx, B_c, B_total, ne, s0, cfg_, lay_.env_lr_spec, ch, P,
                                                 d_kpoints_.data(), d_ae, d_r_ae, olr_lin[ch], dYr, dXr,
                                                 d_grad_params_acc, {}, nullptr, nullptr);
      DeviceMatrixView<T> da_ch = make_device_arena_matrix<T>(ctx.arena(), B_c * ns, d_a);
      const auto& olr = lay_.orbital_lr[ch];
      if (use_lr_norm_mse) {
        DeviceArenaScope olr_mse_scope(ctx.arena());
        DeviceMatrixView<T> dW_eff = make_device_arena_matrix<T>(ctx.arena(), d_a, mr);
        cuda_linear_vjp_batched<T>(ctx, a_ch_v[ch], B_c, ns, ConstDeviceMatrixView<T>(P_env_mse + olr.off_w, d_a, mr),
                                   dXr, da_ch, dW_eff, nullptr, /*accumulate_params=*/false, false);
        detail_nf::launch_apply_olr_det_rms_norm_vjp_accum<T>(ctx, d_a, k_tot, rank, P + olr.off_w, d_olr_inv_r_mse[ch],
                                                              dW_eff.data(), d_grad_params_acc + olr.off_w);
      } else {
        cuda_linear_vjp_batched<T>(ctx, a_ch_v[ch], B_c, ns, ConstDeviceMatrixView<T>(P + olr.off_w, d_a, mr), dXr,
                                   da_ch, DeviceMatrixView<T>(d_grad_params_acc + olr.off_w, d_a, mr), nullptr, true,
                                   false);
      }
      detail_nf::launch_scatter_add_spin_dx<T>(ctx, B_c, ne, ns, s0, d_a, da_ch.data(), da_cur.data());
    }

    detail_nf::nf_backward_backbone<T>(*this, ctx, B_c, B_total, feat, pair_f_u, bb_st, dg_cur, da_cur,
                                       d_grad_params_acc, nullptr, {}, nullptr);
  }

  double* h_loss = ctx.staging_ptr<double>(B_c);
  FERMINET_CUDA_CHECK(cudaMemcpyAsync(h_loss, d_loss_b, B_c * sizeof(double), cudaMemcpyDeviceToHost, ctx.stream()));
  ctx.synchronize();
  double chunk_loss = 0.0;
  for (std::size_t b = 0; b < B_c; ++b)
    chunk_loss += h_loss[b];
  return chunk_loss;
}

template <typename T>
double GpuNodusFormer<T>::eval_orbitals_mse_grad_multidet_batch(CudaContext& ctx,
                                                                std::size_t B,
                                                                const T* d_R,
                                                                std::size_t kdet_scf,
                                                                const T* d_target_alpha,
                                                                const T* d_target_beta,
                                                                T* d_grad_params_out) const {
  if (d_grad_params_out != nullptr && num_params_ > 0) {
    FERMINET_CUDA_CHECK(cudaMemsetAsync(d_grad_params_out, 0, num_params_ * sizeof(T), ctx.stream()));
  }
  if (B == 0)
    return 0.0;
  const std::size_t D = 3 * sys_.num_electrons();
  const std::size_t K_state = lay_.num_states;
  const std::size_t eff_kdet = (kdet_scf > 1) ? kdet_scf : 1;
  const std::size_t t_stride = K_state * eff_kdet;
  const std::size_t na = sys_.n_alpha();
  const std::size_t nb = sys_.n_beta();
  const std::size_t chunk = this->vjp_chunk_size_;
  double total_loss = 0.0;
  this->walker_chunks(
      ctx, B, chunk, this->Pretrain, d_grad_params_out != nullptr, [&](std::size_t b0, std::size_t B_c) {
        const T* ta_c = (d_target_alpha && na > 0) ? (d_target_alpha + b0 * t_stride * na * na) : nullptr;
        const T* tb_c = (d_target_beta && nb > 0) ? (d_target_beta + b0 * t_stride * nb * nb) : nullptr;
        total_loss += eval_orbitals_mse_grad_chunk(ctx, B_c, B, d_R + b0 * D, ta_c, tb_c, d_grad_params_out, eff_kdet);
      });
  return total_loss;
}

template <typename T>
double GpuNodusFormer<T>::eval_orbitals_mse_grad_batch(CudaContext& ctx,
                                                       std::size_t B,
                                                       const T* d_R,
                                                       const T* d_target_alpha,
                                                       const T* d_target_beta,
                                                       T* d_grad_params_out) const {
  return eval_orbitals_mse_grad_multidet_batch(ctx, B, d_R, 1, d_target_alpha, d_target_beta, d_grad_params_out);
}

#define NF_INSTANTIATE_MSE(T)                                                                                          \
  template double GpuNodusFormer<T>::eval_orbitals_mse_grad_chunk(CudaContext&, std::size_t, std::size_t, const T*,    \
                                                                  const T*, const T*, T*, std::size_t) const;          \
  template double GpuNodusFormer<T>::eval_orbitals_mse_grad_multidet_batch(CudaContext&, std::size_t, const T*,        \
                                                                           std::size_t, const T*, const T*, T*) const; \
  template double GpuNodusFormer<T>::eval_orbitals_mse_grad_batch(CudaContext&, std::size_t, const T*, const T*,       \
                                                                  const T*, T*) const;
NF_INSTANTIATE_MSE(float)
NF_INSTANTIATE_MSE(double)
#undef NF_INSTANTIATE_MSE

}  // namespace ferminet::cuda
