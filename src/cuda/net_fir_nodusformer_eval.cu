#include "src/cuda/net_fir_nodusformer_internal.cuh"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace ferminet::cuda {

namespace {
using namespace detail_fir;
template <typename T>
__global__ __launch_bounds__(256) void pack_dqk_vec128_kernel(std::size_t rows,
                                                              unsigned int d_qk_vec,
                                                              const T* __restrict__ dq_in,
                                                              const T* __restrict__ dk_in,
                                                              T* __restrict__ dqk_out) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t tot = rows * static_cast<std::size_t>(d_qk_vec);
  if (idx >= tot) return;
  const std::size_t r = idx / d_qk_vec;
  const unsigned int cv = static_cast<unsigned int>(idx - r * d_qk_vec);
  const std::size_t dst_r = r * (2u * static_cast<std::size_t>(d_qk_vec));
  if constexpr (std::is_same_v<T, float>) {
    reinterpret_cast<float4*>(dqk_out)[dst_r + cv] = reinterpret_cast<const float4*>(dq_in)[idx];
    reinterpret_cast<float4*>(dqk_out)[dst_r + d_qk_vec + cv] =
        reinterpret_cast<const float4*>(dk_in)[idx];
  } else {
    reinterpret_cast<double2*>(dqk_out)[dst_r + cv] = reinterpret_cast<const double2*>(dq_in)[idx];
    reinterpret_cast<double2*>(dqk_out)[dst_r + d_qk_vec + cv] =
        reinterpret_cast<const double2*>(dk_in)[idx];
  }
}

template <typename T>
__global__ void pack_dqk_scalar_kernel(std::size_t rows,
                                       std::size_t d_qk,
                                       const T* __restrict__ dq_in,
                                       const T* __restrict__ dk_in,
                                       T* __restrict__ dqk_out) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= rows * d_qk) return;
  const std::size_t r = idx / d_qk;
  const std::size_t c = idx - r * d_qk;
  dqk_out[r * (2 * d_qk) + c] = dq_in[idx];
  dqk_out[r * (2 * d_qk) + d_qk + c] = dk_in[idx];
}

template <typename T>
inline void launch_pack_dqk(CudaContext& ctx,
                            const T* dq_in,
                            const T* dk_in,
                            std::size_t rows,
                            std::size_t d_qk,
                            T* dqk_out) {
  if (rows == 0 || d_qk == 0) return;
  constexpr std::size_t kVec = std::is_same_v<T, float> ? 4 : 2;
  if ((d_qk % kVec) == 0 && is_aligned16(dq_in) && is_aligned16(dk_in) && is_aligned16(dqk_out)) {
    const unsigned int d_v = static_cast<unsigned int>(d_qk / kVec);
    const std::size_t tot = rows * d_v;
    pack_dqk_vec128_kernel<T><<<static_cast<unsigned int>((tot + 255) / 256), 256, 0, ctx.stream()>>>(
        rows, d_v, dq_in, dk_in, dqk_out);
    FERMINET_CUDA_LAUNCH_CHECK();
  } else {
    pack_dqk_scalar_kernel<T>
        <<<static_cast<unsigned int>((rows * d_qk + 255) / 256), 256, 0, ctx.stream()>>>(
            rows, d_qk, dq_in, dk_in, dqk_out);
    FERMINET_CUDA_LAUNCH_CHECK();
  }
}

template <typename T>
__global__ void dense_1e_feat_coord_vjp_kernel(std::size_t B_c,
                                               std::size_t ne,
                                               std::size_t na,
                                               bool rescale_inputs,
                                               bool zora_features,
                                               const T* __restrict__ d_R,
                                               const T* __restrict__ d_atoms,
                                               const T* __restrict__ d_z_scales,
                                               const T* __restrict__ d_metric,
                                               const T* __restrict__ dfeat,
                                               T* __restrict__ grad_r_acc) {
  const std::size_t bi = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (bi >= B_c * ne) return;

  const int d_atom = zora_features ? 8 : 4;
  const std::size_t d_in = na * static_cast<std::size_t>(d_atom) + 1;
  const T* df_i = dfeat + bi * d_in;
  const T* ri = d_R + bi * 3;

  T u_grad[3][3];
  if (!d_metric) {
#pragma unroll
    for (int d = 0; d < 3; ++d) {
#pragma unroll
      for (int a = 0; a < 3; ++a) u_grad[d][a] = (d == a) ? T(1) : T(0);
    }
  } else {
    const T* Li = d_metric + bi * 9;
#pragma unroll
    for (int d = 0; d < 3; ++d) {
#pragma unroll
      for (int a = 0; a < 3; ++a) u_grad[d][a] = Li[a * 3 + d];
    }
  }

  T g0 = T(0), g1 = T(0), g2 = T(0);
  for (std::size_t m = 0; m < na; ++m) {
    const T* am = d_atoms + m * 3;
    const T u_val[3] = {ri[0] - am[0], ri[1] - am[1], ri[2] - am[2]};
    T r_v = T(0), r_g[3]{}, r_l = T(0);
    T f5[5][8];
    const T zs = (zora_features && d_z_scales != nullptr) ? d_z_scales[m] : T(1);
    fir_math::eval_obc_1e_atom_5p<T>(rescale_inputs, zora_features, zs, u_val, u_grad, r_v, r_g,
                                     r_l, f5);
    const T* dfm = df_i + m * static_cast<std::size_t>(d_atom);
    for (int a = 0; a < d_atom; ++a) {
      const T df = dfm[a];
      g0 = fir_math::fma_t(df, f5[1][a], g0);
      g1 = fir_math::fma_t(df, f5[2][a], g1);
      g2 = fir_math::fma_t(df, f5[3][a], g2);
    }
  }
  grad_r_acc[bi * 3 + 0] += g0;
  grad_r_acc[bi * 3 + 1] += g1;
  grad_r_acc[bi * 3 + 2] += g2;
}

}  // namespace

template <typename T>
void GpuFirNodusFormer<T>::eval_log_psi_chunk_impl(CudaContext& ctx,
                                                   DeviceArena& arena,
                                                   std::size_t B_c,
                                                   const T* d_R_c,
                                                   T* d_sign_c,
                                                   T* d_log_abs_c) const {
  if (B_c == 0) return;
  DeviceArenaScope scope(arena);

  const std::size_t ne = sys_.num_electrons();
  const std::size_t na = sys_.num_atoms();
  const std::size_t d_in = lay_.feat_spec.d1_in + 1;
  const std::size_t d_atom = lay_.feat_spec.cfg.zora_features ? 8 : 4;
  const std::size_t d_g = cfg_.embed_dim;
  const std::size_t d_a = lay_.many_body_dim;
  const std::size_t H = cfg_.num_heads;
  const std::size_t d_qk = H * cfg_.qk_dim;
  const std::size_t k_tot = lay_.k_tot;
  const std::size_t K_det = cfg_.determinants;
  const std::size_t s_idx = (this->active_state() < lay_.num_states) ? this->active_state() : 0;
  const std::size_t k_start = s_idx * K_det;
  const double s_scale = (s_idx < cfg_.state_scale.size()) ? cfg_.state_scale[s_idx] : 0.0;
  const std::size_t rank = cfg_.lowrank_rank;
  const std::size_t n_dense = lay_.dense_steps.size();
  const T inv_sqrt_qk = static_cast<T>(1.0 / std::sqrt(static_cast<double>(cfg_.qk_dim)));
  const T* P = d_params_.data();
  const T* z_ptr = d_z_scales_.empty() ? nullptr : d_z_scales_.data();

  const bool need_sep_jas = lay_.nj.enabled && !lay_.share_ee_jastrow_graph;
  const auto rc = detail_fir::get_runtime_caps(this, ee_nbr_cap_, ee_upair_cap_, en_nbr_cap_, jas_upair_cap_,
                                   graph_can_overflow_);
  auto g = fir_nbr::build_fixed_cap_graphs<T>(
      ctx, arena, B_c, ne, na, rc.ee_nbr, rc.ee_upair, rc.en_nbr, rc.jas_upair, cfg_.ee_cutoff,
      cfg_.en_cutoff, lay_.effective_jastrow_cutoff, need_sep_jas, /*need_rev_slot=*/false, d_R_c,
      d_atoms_.data(), const_cast<int*>(d_overflow_flag_.data()));

  // Raw `ae` (only if Diagonal/Full envelope) and `r_ae` for envelopes
  const bool need_ae_vec = (lay_.env_1e_spec.cfg.kind == net::EnvelopeKind::kDiagonal ||
                            lay_.env_1e_spec.cfg.kind == net::EnvelopeKind::kFull ||
                            lay_.env_lr_spec.cfg.kind == net::EnvelopeKind::kDiagonal ||
                            lay_.env_lr_spec.cfg.kind == net::EnvelopeKind::kFull);
  T* d_ae = (na > 0 && need_ae_vec) ? arena.alloc<T>(B_c * ne * na * 3) : nullptr;
  T* d_r_ae = (na > 0) ? arena.alloc<T>(B_c * ne * na) : nullptr;
  if (na > 0) {
    fir_nbr::build_raw_ae_kernel<T>
        <<<static_cast<unsigned int>((B_c * ne * na + 255) / 256), 256, 0, ctx.stream()>>>(
            B_c, ne, na, d_R_c, d_atoms_.data(), d_ae, d_r_ae);
    FERMINET_CUDA_LAUNCH_CHECK();
  }

  // Active-edge unordered pair RBFs + cutoff `c_val_u` + single fused `B_u_all` GEMM
  const std::size_t n_attn = 1 + n_dense;
  const std::size_t B_stride = n_attn * H;
  T* pair_f_ee_u = (rc.ee_upair > 0) ? arena.alloc<T>(B_c * rc.ee_upair * fir_math::kPairFeatDim)
                                     : nullptr;
  T* c_val_ee_u = (rc.ee_upair > 0) ? arena.alloc<T>(B_c * rc.ee_upair) : nullptr;
  T* B_u_all = (rc.ee_upair > 0) ? arena.alloc<T>(B_c * rc.ee_upair * B_stride) : nullptr;
  if (rc.ee_upair > 0) {
    fir_nbr::build_active_upair_rbf_fixed_cap_kernel<T>
        <<<static_cast<unsigned int>((B_c * rc.ee_upair * fir_math::kPairFeatDim + 255) / 256), 256,
           0, ctx.stream()>>>(B_c, ne, rc.ee_upair, static_cast<T>(cfg_.ee_cutoff), d_R_c,
                              d_spins_.data(), g.ee_edge_cnt, g.ee_upair_ab, pair_f_ee_u, nullptr,
                              c_val_ee_u);
    FERMINET_CUDA_LAUNCH_CHECK();
    DeviceArenaScope pw_scope(arena);
    ScopedHighPrecisionMatmul pw_hp(ctx);
    T* W_cat = fir_attn::build_pair_w_cat<T>(ctx, arena, lay_, H, P);
    blas::gemm<T>(ctx, ConstDeviceMatrixView<T>(pair_f_ee_u, B_c * rc.ee_upair, fir_math::kPairFeatDim),
                  ConstDeviceMatrixView<T>(W_cat, fir_math::kPairFeatDim, B_stride),
                  DeviceMatrixView<T>(B_u_all, B_c * rc.ee_upair, B_stride));
  }

  T* pair_f_jas_u = pair_f_ee_u;
  if (need_sep_jas && rc.jas_upair > 0) {
    pair_f_jas_u = arena.alloc<T>(B_c * rc.jas_upair * fir_math::kPairFeatDim);
    fir_nbr::build_active_upair_rbf_fixed_cap_kernel<T>
        <<<static_cast<unsigned int>((B_c * rc.jas_upair * fir_math::kPairFeatDim + 255) / 256),
           256, 0, ctx.stream()>>>(B_c, ne, rc.jas_upair,
                                   static_cast<T>(lay_.effective_jastrow_cutoff), d_R_c,
                                   d_spins_.data(), g.jas_edge_cnt, g.jas_upair_ab, pair_f_jas_u,
                                   nullptr, nullptr);
    FERMINET_CUDA_LAUNCH_CHECK();
  }

  // 1e input embedding `g0` (`en_cutoff > 0` sparse vs dense)
  DeviceMatrixView<T> g0 = make_device_arena_matrix<T>(arena, B_c * ne, d_g);
  {
    DeviceArenaScope emb_scope(arena);
    if (g.has_en_cutoff) {
      T* f_en = (rc.en_nbr > 0) ? arena.alloc<T>(B_c * ne * rc.en_nbr * d_atom) : nullptr;
      if (rc.en_nbr > 0) {
        fir_nbr::eval_en_feat_fixed_cap_kernel<T>
            <<<static_cast<unsigned int>((B_c * ne * rc.en_nbr + 255) / 256), 256, 0,
               ctx.stream()>>>(B_c, ne, rc.en_nbr, lay_.feat_spec.cfg.rescale_inputs,
                               lay_.feat_spec.cfg.zora_features, static_cast<T>(cfg_.en_cutoff),
                               d_R_c, d_atoms_.data(), z_ptr, nullptr, g.en_nbr_cnt, g.en_nbr_idx,
                               f_en, nullptr);
        FERMINET_CUDA_LAUNCH_CHECK();
      }
      fir_nbr::sparse_embed_primal_fixed_cap_kernel<T>
          <<<static_cast<unsigned int>((B_c * ne * d_g + 255) / 256), 256, 0, ctx.stream()>>>(
              B_c, ne, rc.en_nbr, d_atom, lay_.feat_spec.d1_in, d_g, d_spins_.data(), g.en_nbr_cnt,
              g.en_nbr_idx, f_en, P + lay_.embed.off_w, g0.data());
      FERMINET_CUDA_LAUNCH_CHECK();
    } else {
      DeviceMatrixView<T> feat = make_device_arena_matrix<T>(arena, B_c * ne, d_in);
      fir_nbr::build_dense_1e_feat_primal_kernel<T>
          <<<static_cast<unsigned int>((B_c * ne + 255) / 256), 256, 0, ctx.stream()>>>(
              B_c, ne, na, lay_.feat_spec.cfg.rescale_inputs, lay_.feat_spec.cfg.zora_features,
              d_R_c, d_atoms_.data(), d_spins_.data(), z_ptr, feat.data());
      FERMINET_CUDA_LAUNCH_CHECK();
      blas::gemm<T>(ctx, feat, ConstDeviceMatrixView<T>(P + lay_.embed.off_w, d_in, d_g), g0);
    }
  }

  // Fast-Slow Loop Backbone (`t = 0 .. L-1`)
  DeviceMatrixView<T> g_cur = make_device_arena_matrix<T>(arena, B_c * ne, d_g);
  DeviceMatrixView<T> a_cur = make_device_arena_matrix<T>(arena, B_c * ne, d_a);
  {
    DeviceArenaScope bb_scope(arena);
    const bool pack_qk = (d_qk > 0 && d_qk < 64);
    DeviceMatrixView<T> qk_buf =
        pack_qk ? make_device_arena_matrix<T>(arena, B_c * ne, 2 * d_qk) : DeviceMatrixView<T>{};
    DeviceMatrixView<T> q_mat = make_device_arena_matrix<T>(arena, B_c * ne, d_qk);
    DeviceMatrixView<T> k_mat = make_device_arena_matrix<T>(arena, B_c * ne, d_qk);
    DeviceMatrixView<T> v_mat = make_device_arena_matrix<T>(arena, B_c * ne, d_a);
    DeviceMatrixView<T> tmp_a = make_device_arena_matrix<T>(arena, B_c * ne, d_a);

    std::size_t d_idx = 0;
    for (std::size_t t = 0; t < cfg_.num_layers; ++t) {
      DeviceMatrixView<T> g_in = (t == 0) ? g0 : g_cur;
      const std::size_t n_mlp = lay_.mlp[t].size();
      if (n_mlp == 0 && t == 0) {
        FERMINET_CUDA_CHECK(cudaMemcpyAsync(g_cur.data(), g0.data(), g_cur.size() * sizeof(T),
                                            cudaMemcpyDeviceToDevice, ctx.stream()));
      }
      {
        DeviceArenaScope mlp_scope(arena);
        DeviceMatrixView<T> z = g_in;
        for (std::size_t p = 0; p < n_mlp; ++p) {
          const auto& mr = lay_.mlp[t][p];
          DeviceMatrixView<T> zn = make_device_arena_matrix<T>(arena, B_c * ne, mr.out_dim);
          blas::gemm<T>(ctx, z, ConstDeviceMatrixView<T>(P + mr.off_w, mr.in_dim, mr.out_dim), zn);
          if (p + 1 < n_mlp) {
            detail_fir::launch_tanh_add_bias<T>(ctx, B_c * ne, mr.out_dim, P + mr.off_b, zn.data());
            z = zn;
          } else {
            const T* gs_ptr = (t > 0) ? (P + lay_.g0_scale[t - 1].off) : nullptr;
            const T* ns_ptr = cfg_.use_layer_norm ? (P + lay_.norm_g[t].off) : nullptr;
            detail_fir::launch_fused_tanh_res_g0_rmsnorm_primal<T>(ctx, g_in.data(), zn.data(), P + mr.off_b,
                                                       g0.data(), gs_ptr, ns_ptr, nullptr, nullptr,
                                                       g_cur.data(), B_c * ne, d_g);
          }
        }
      }

      if (t == 0) {
        const auto& a0 = lay_.attn_l0;
        if (pack_qk) {
          DeviceArenaScope wqk_sc(arena);
          auto w_qk = detail_fir::pack_w_qk<T>(ctx, arena, P + a0.q_w.off_w, P + a0.k_w.off_w, d_g, d_qk);
          blas::gemm<T>(ctx, g_cur, w_qk, qk_buf);
          detail_fir::launch_split_qk<T>(ctx, qk_buf.data(), B_c * ne, d_qk, inv_sqrt_qk, q_mat.data(),
                             k_mat.data());
        } else {
          blas::gemm<T>(ctx, g_cur, ConstDeviceMatrixView<T>(P + a0.q_w.off_w, d_g, d_qk), q_mat,
                        inv_sqrt_qk, T(0));
          blas::gemm<T>(ctx, g_cur, ConstDeviceMatrixView<T>(P + a0.k_w.off_w, d_g, d_qk), k_mat);
        }
        blas::gemm<T>(ctx, g_cur, ConstDeviceMatrixView<T>(P + a0.v_w.off_w, d_g, d_a), v_mat);
        fir_attn::launch_fir_attn_primal_fixed_cap<T>(
            ctx, g, H, cfg_.qk_dim, cfg_.heads_dim, B_stride, 0, false, q_mat.data(), k_mat.data(),
            v_mat.data(), B_u_all, c_val_ee_u, a_cur.data());
        if (cfg_.use_layer_norm) {
          detail_fir::launch_rmsnorm_primal<T>(ctx, a_cur.data(), P + lay_.norm_a0.off, a_cur.data(), B_c * ne,
                                   d_a);
        }
      } else if (d_idx < n_dense && lay_.dense_steps[d_idx] == t) {
        const auto& da = lay_.dense_attn[d_idx];
        if (pack_qk) {
          DeviceArenaScope wqk_sc(arena);
          auto w_qk = detail_fir::pack_w_qk<T>(ctx, arena, P + da.q_w.off_w, P + da.k_w.off_w, d_g, d_qk);
          blas::gemm<T>(ctx, g_cur, w_qk, qk_buf);
          detail_fir::launch_split_qk<T>(ctx, qk_buf.data(), B_c * ne, d_qk, inv_sqrt_qk, q_mat.data(),
                             k_mat.data());
        } else {
          blas::gemm<T>(ctx, g_cur, ConstDeviceMatrixView<T>(P + da.q_w.off_w, d_g, d_qk), q_mat,
                        inv_sqrt_qk, T(0));
          blas::gemm<T>(ctx, g_cur, ConstDeviceMatrixView<T>(P + da.k_w.off_w, d_g, d_qk), k_mat);
        }
        blas::gemm<T>(ctx, a_cur, ConstDeviceMatrixView<T>(P + da.q_w_a.off_w, d_a, d_qk), q_mat,
                      inv_sqrt_qk, T(1));
        blas::gemm<T>(ctx, g_cur, ConstDeviceMatrixView<T>(P + da.v_w.off_w, d_g, d_a), v_mat);
        fir_attn::launch_fir_attn_primal_fixed_cap<T>(
            ctx, g, H, cfg_.qk_dim, cfg_.heads_dim, B_stride, (1 + d_idx) * H, true, q_mat.data(),
            k_mat.data(), v_mat.data(), B_u_all, c_val_ee_u, a_cur.data());

        const auto& dm = lay_.dense_mlp[d_idx];
        blas::gemm<T>(ctx, g_cur, ConstDeviceMatrixView<T>(P + dm.w_ga.off_w, d_g, d_a), tmp_a);
        blas::gemm<T>(ctx, a_cur, ConstDeviceMatrixView<T>(P + dm.w_aa.off_w, d_a, d_a), tmp_a,
                      T(1), T(1));
        const T* ns_a = cfg_.use_layer_norm ? (P + lay_.dense_norm_a[d_idx].off) : nullptr;
        detail_fir::launch_fused_tanh_res_g0_rmsnorm_primal<T>(ctx, a_cur.data(), tmp_a.data(), P + dm.off_b_a,
                                                   nullptr, nullptr, ns_a, nullptr, nullptr,
                                                   a_cur.data(), B_c * ne, d_a);
        ++d_idx;
      }
    }
  }

  // Active-state low-rank Slater determinants (`A = A_1e + P @ V`, FP64-promoted LU)
  const std::size_t M_mats = B_c * K_det;
  double* signs_k = arena.alloc<double>(M_mats);
  double* logdets_k = arena.alloc<double>(M_mats);
  {
    ScopedHighPrecisionMatmul hp_guard(ctx);
    DeviceArenaScope orb_scope(arena);
    T* full_A = arena.alloc<T>(M_mats * ne * ne);
    T* plr = arena.alloc<T>(M_mats * ne * rank);
    const std::size_t n_ch = lay_.active_spin_counts.size();
    const bool fast_env_lr = (lay_.env_lr_spec.cfg.kind == net::EnvelopeKind::kIsotropic ||
                              lay_.env_lr_spec.cfg.kind == net::EnvelopeKind::kNull);
    const bool fast_env_1e = (lay_.env_1e_spec.cfg.kind == net::EnvelopeKind::kIsotropic ||
                              lay_.env_1e_spec.cfg.kind == net::EnvelopeKind::kNull);
    const T* v_act = P + lay_.off_lowrank_v + k_start * rank * ne;
    for (std::size_t ch = 0; ch < n_ch; ++ch) {
      const std::size_t ns = lay_.active_spin_counts[ch];
      const std::size_t s0 = lay_.active_spin_offsets[ch];
      const std::size_t m1 = k_tot * ne;
      const std::size_t mr = k_tot * rank;
      const std::size_t m1_act = K_det * ne;
      const std::size_t mr_act = K_det * rank;

      {
        DeviceArenaScope lr_scope(arena);
        DeviceMatrixView<T> a_ch = make_device_arena_matrix<T>(arena, B_c * ns, d_a);
        fir_slater::gather_spin_rows_kernel<T>
            <<<static_cast<unsigned int>((a_ch.size() + 255) / 256), 256, 0, ctx.stream()>>>(
                B_c, ne, ns, s0, d_a, a_cur.data(), a_ch.data());
        FERMINET_CUDA_LAUNCH_CHECK();
        const auto& olr_ref = lay_.orbital_lr[ch];
        if (fast_env_lr) {
          DeviceMatrixView<T> olr = make_device_arena_matrix<T>(arena, B_c * ns, mr_act);
          blas::gemm<T>(ctx, a_ch,
                        ConstDeviceMatrixView<T>(P + olr_ref.off_w + k_start * rank, d_a, mr_act, mr),
                        olr);
          fir_nbr::launch_fir_iso_env_plr_primal<T>(ctx, B_c, ne, s0, lay_.env_lr_spec, ch, k_tot,
                                                    k_start, K_det, rank, mr_act,
                                                    cfg_.envelope_cutoff, P, d_r_ae, olr.data(),
                                                    nullptr, plr);
        } else {
          DeviceMatrixView<T> olr = make_device_arena_matrix<T>(arena, B_c * ns, mr);
          blas::gemm<T>(ctx, a_ch, ConstDeviceMatrixView<T>(P + olr_ref.off_w, d_a, mr), olr);
          DeviceMatrixView<T> envr = make_device_arena_matrix<T>(arena, B_c * ns, mr);
          fir_nbr::eval_fir_envelope_primal<T>(ctx, arena, B_c, ne, s0, lay_.env_lr_spec, ch,
                                               cfg_.envelope_cutoff, P, d_ae, d_r_ae, envr);
          fir_slater::scatter_orb_env_slice_kernel<T>
              <<<static_cast<unsigned int>((B_c * ns * mr + 255) / 256), 256, 0, ctx.stream()>>>(
                  B_c, ne, ns, s0, k_tot, k_start, K_det, rank, olr.data(), nullptr, envr.data(),
                  nullptr, plr);
          FERMINET_CUDA_LAUNCH_CHECK();
        }
      }
      {
        DeviceArenaScope e1_scope(arena);
        DeviceMatrixView<T> g_ch = make_device_arena_matrix<T>(arena, B_c * ns, d_g);
        fir_slater::gather_spin_rows_kernel<T>
            <<<static_cast<unsigned int>((g_ch.size() + 255) / 256), 256, 0, ctx.stream()>>>(
                B_c, ne, ns, s0, d_g, g_cur.data(), g_ch.data());
        FERMINET_CUDA_LAUNCH_CHECK();
        const auto& o1_ref = lay_.orbital_1e[ch];
        if (fast_env_1e) {
          DeviceMatrixView<T> o1 = make_device_arena_matrix<T>(arena, B_c * ns, m1_act);
          blas::gemm<T>(ctx, g_ch,
                        ConstDeviceMatrixView<T>(P + o1_ref.off_w + k_start * ne, d_g, m1_act, m1),
                        o1);
          fir_nbr::launch_fir_iso_env_1e_and_lowrank_A_primal<T>(
              ctx, B_c, ne, s0, lay_.env_1e_spec, ch, k_tot, k_start, K_det, rank, m1_act,
              cfg_.envelope_cutoff, P, o1_ref.has_bias ? (P + o1_ref.off_b) : nullptr, d_r_ae,
              o1.data(), plr, v_act, nullptr, nullptr, full_A);
        } else {
          DeviceMatrixView<T> o1 = make_device_arena_matrix<T>(arena, B_c * ns, m1);
          blas::gemm<T>(ctx, g_ch, ConstDeviceMatrixView<T>(P + o1_ref.off_w, d_g, m1), o1);
          DeviceMatrixView<T> env1 = make_device_arena_matrix<T>(arena, B_c * ns, m1);
          fir_nbr::eval_fir_envelope_primal<T>(ctx, arena, B_c, ne, s0, lay_.env_1e_spec, ch,
                                               cfg_.envelope_cutoff, P, d_ae, d_r_ae, env1);
          fir_slater::scatter_orb_env_slice_kernel<T>
              <<<static_cast<unsigned int>((B_c * ns * m1 + 255) / 256), 256, 0, ctx.stream()>>>(
                  B_c, ne, ns, s0, k_tot, k_start, K_det, ne, o1.data(),
                  o1_ref.has_bias ? (P + o1_ref.off_b) : nullptr, env1.data(), nullptr, full_A);
          FERMINET_CUDA_LAUNCH_CHECK();
        }
      }
    }

    if (!fast_env_1e) {
      fir_slater::assemble_lowrank_A_kernel<T>
          <<<static_cast<unsigned int>((M_mats * ne * ne + 255) / 256), 256, 0, ctx.stream()>>>(
              B_c, K_det, ne, rank, plr, v_act, full_A);
      FERMINET_CUDA_LAUNCH_CHECK();
    }
    fir_slater::launch_fir_slogdet_and_inv<T>(ctx, arena, M_mats, ne, full_A, signs_k, logdets_k,
                                              nullptr);
  }

  // Three-term post-determinant Jastrows
  const auto jp = detail::GpuJastrowParams::from_spec(lay_.jas_spec);
  T* j_simple = (jp.enabled && ne >= 2) ? arena.alloc<T>(B_c) : nullptr;
  if (j_simple != nullptr) {
    fir_jas::launch_fir_simple_ee_primal_and_vjp<T>(
        ctx, arena, B_c, B_c, jp, P, d_R_c, j_simple, false, nullptr, nullptr, {}, nullptr);
  }
  T* j_neural = lay_.nj.enabled ? arena.alloc<T>(B_c) : nullptr;
  if (j_neural != nullptr) {
    fir_jas::launch_fir_nj_fixed_cap<T>(ctx, arena, g, cfg_, lay_, P, d_R_c, d_spins_.data(),
                                        nullptr, pair_f_jas_u, nullptr, g_cur, j_neural, false, {},
                                        nullptr);
  }
  T* j_reg = lay_.reg.enabled ? arena.alloc<T>(B_c) : nullptr;
  if (j_reg != nullptr) {
    fir_jas::launch_fir_reg_jastrow_primal_or_val_grad<T>(
        ctx, arena, B_c, ne, cfg_, lay_, P, d_spins_.data(), g_cur, a_cur, j_reg, false, {}, {});
  }

  fir_slater::combine_logsumexp_primal_kernel<T>
      <<<static_cast<unsigned int>((B_c + 255) / 256), 256, 0, ctx.stream()>>>(
          B_c, K_det, s_scale, signs_k, logdets_k, j_simple, j_neural, j_reg, d_sign_c,
          d_log_abs_c, nullptr);
  FERMINET_CUDA_LAUNCH_CHECK();
}

template <typename T>
void GpuFirNodusFormer<T>::eval_log_psi_chunk_exact_csr(CudaContext& ctx,
                                                        DeviceArena& arena,
                                                        std::size_t B_c,
                                                        const T* d_R_c,
                                                        T* d_sign_c,
                                                        T* d_log_abs_c) const {
  if (B_c == 0) return;
  DeviceArenaScope scope(arena);

  const std::size_t ne = sys_.num_electrons();
  const std::size_t na = sys_.num_atoms();
  const std::size_t d_in = lay_.feat_spec.d1_in + 1;
  const std::size_t d_atom = lay_.feat_spec.cfg.zora_features ? 8 : 4;
  const std::size_t d_g = cfg_.embed_dim;
  const std::size_t d_a = lay_.many_body_dim;
  const std::size_t H = cfg_.num_heads;
  const std::size_t d_qk = H * cfg_.qk_dim;
  const std::size_t k_tot = lay_.k_tot;
  const std::size_t K_det = cfg_.determinants;
  const std::size_t s_idx = (this->active_state() < lay_.num_states) ? this->active_state() : 0;
  const std::size_t k_start = s_idx * K_det;
  const double s_scale = (s_idx < cfg_.state_scale.size()) ? cfg_.state_scale[s_idx] : 0.0;
  const std::size_t rank = cfg_.lowrank_rank;
  const std::size_t n_dense = lay_.dense_steps.size();
  const T inv_sqrt_qk = static_cast<T>(1.0 / std::sqrt(static_cast<double>(cfg_.qk_dim)));
  const T* P = d_params_.data();
  const T* z_ptr = d_z_scales_.empty() ? nullptr : d_z_scales_.data();

  const bool need_sep_jas = lay_.nj.enabled && !lay_.share_ee_jastrow_graph;
  const bool probe_wc = (this->walker_bytes_[this->Forward][0] == 0 && B_c == 1);
  auto g = fir_nbr::build_exact_csr_graphs<T>(
      ctx, arena, B_c, ne, na, ee_nbr_cap_, ee_upair_cap_, en_nbr_cap_, jas_upair_cap_,
      cfg_.ee_cutoff, cfg_.en_cutoff, lay_.effective_jastrow_cutoff, need_sep_jas, d_R_c,
      d_atoms_.data(), probe_wc);

  const bool need_ae_vec = (lay_.env_1e_spec.cfg.kind == net::EnvelopeKind::kDiagonal ||
                            lay_.env_1e_spec.cfg.kind == net::EnvelopeKind::kFull ||
                            lay_.env_lr_spec.cfg.kind == net::EnvelopeKind::kDiagonal ||
                            lay_.env_lr_spec.cfg.kind == net::EnvelopeKind::kFull);
  T* d_ae = (na > 0 && need_ae_vec) ? arena.alloc<T>(B_c * ne * na * 3) : nullptr;
  T* d_r_ae = (na > 0) ? arena.alloc<T>(B_c * ne * na) : nullptr;
  if (na > 0) {
    fir_nbr::build_raw_ae_kernel<T>
        <<<static_cast<unsigned int>((B_c * ne * na + 255) / 256), 256, 0, ctx.stream()>>>(
            B_c, ne, na, d_R_c, d_atoms_.data(), d_ae, d_r_ae);
    FERMINET_CUDA_LAUNCH_CHECK();
  }

  const std::size_t B_stride = (1 + n_dense) * H;
  T* pair_f_ee_u =
      (g.E_u_alloc > 0) ? arena.alloc<T>(g.E_u_alloc * fir_math::kPairFeatDim) : nullptr;
  T* c_val_ee_u = (g.E_u_alloc > 0) ? arena.alloc<T>(g.E_u_alloc) : nullptr;
  T* B_u_all = (g.E_u_alloc > 0) ? arena.alloc<T>(g.E_u_alloc * B_stride) : nullptr;
  if (g.E_u_total > 0) {
    fir_nbr::build_active_upair_rbf_csr_kernel<T>
        <<<static_cast<unsigned int>((g.E_u_total * fir_math::kPairFeatDim + 255) / 256), 256, 0,
           ctx.stream()>>>(g.E_u_total, ne, static_cast<T>(cfg_.ee_cutoff), d_R_c, d_spins_.data(),
                           g.ee_upair_w, g.ee_upair_ab, pair_f_ee_u, nullptr, c_val_ee_u);
    FERMINET_CUDA_LAUNCH_CHECK();
    DeviceArenaScope pw_scope(arena);
    ScopedHighPrecisionMatmul pw_hp(ctx);
    T* W_cat = fir_attn::build_pair_w_cat<T>(ctx, arena, lay_, H, P);
    blas::gemm<T>(ctx, ConstDeviceMatrixView<T>(pair_f_ee_u, g.E_u_total, fir_math::kPairFeatDim),
                  ConstDeviceMatrixView<T>(W_cat, fir_math::kPairFeatDim, B_stride),
                  DeviceMatrixView<T>(B_u_all, g.E_u_total, B_stride));
  }

  T* pair_f_jas_u = pair_f_ee_u;
  if (need_sep_jas && g.E_jas_u_alloc > 0) {
    pair_f_jas_u = arena.alloc<T>(g.E_jas_u_alloc * fir_math::kPairFeatDim);
    if (g.E_jas_u_total > 0) {
      fir_nbr::build_active_upair_rbf_csr_kernel<T>
          <<<static_cast<unsigned int>((g.E_jas_u_total * fir_math::kPairFeatDim + 255) / 256),
             256, 0, ctx.stream()>>>(g.E_jas_u_total, ne,
                                     static_cast<T>(lay_.effective_jastrow_cutoff), d_R_c,
                                     d_spins_.data(), g.jas_upair_w, g.jas_upair_ab, pair_f_jas_u,
                                     nullptr, nullptr);
      FERMINET_CUDA_LAUNCH_CHECK();
    }
  }

  DeviceMatrixView<T> g0 = make_device_arena_matrix<T>(arena, B_c * ne, d_g);
  {
    DeviceArenaScope emb_scope(arena);
    if (g.has_en_cutoff) {
      T* f_en = (g.E_en_alloc > 0) ? arena.alloc<T>(g.E_en_alloc * d_atom) : nullptr;
      if (g.E_en_total > 0) {
        fir_nbr::eval_en_feat_csr_kernel<T>
            <<<static_cast<unsigned int>((g.E_en_total + 255) / 256), 256, 0, ctx.stream()>>>(
                g.E_en_total, lay_.feat_spec.cfg.rescale_inputs, lay_.feat_spec.cfg.zora_features,
                static_cast<T>(cfg_.en_cutoff), d_R_c, d_atoms_.data(), z_ptr, nullptr,
                g.en_edge_bi, g.en_col_idx, f_en, nullptr, nullptr);
        FERMINET_CUDA_LAUNCH_CHECK();
      }
      fir_nbr::sparse_embed_primal_csr_kernel<T>
          <<<static_cast<unsigned int>((B_c * ne * d_g + 255) / 256), 256, 0, ctx.stream()>>>(
              B_c, ne, d_atom, lay_.feat_spec.d1_in, d_g, d_spins_.data(), g.en_row_ptr,
              g.en_col_idx, f_en, P + lay_.embed.off_w, g0.data());
      FERMINET_CUDA_LAUNCH_CHECK();
    } else {
      DeviceMatrixView<T> feat = make_device_arena_matrix<T>(arena, B_c * ne, d_in);
      fir_nbr::build_dense_1e_feat_primal_kernel<T>
          <<<static_cast<unsigned int>((B_c * ne + 255) / 256), 256, 0, ctx.stream()>>>(
              B_c, ne, na, lay_.feat_spec.cfg.rescale_inputs, lay_.feat_spec.cfg.zora_features,
              d_R_c, d_atoms_.data(), d_spins_.data(), z_ptr, feat.data());
      FERMINET_CUDA_LAUNCH_CHECK();
      blas::gemm<T>(ctx, feat, ConstDeviceMatrixView<T>(P + lay_.embed.off_w, d_in, d_g), g0);
    }
  }

  DeviceMatrixView<T> g_cur = make_device_arena_matrix<T>(arena, B_c * ne, d_g);
  DeviceMatrixView<T> a_cur = make_device_arena_matrix<T>(arena, B_c * ne, d_a);
  {
    DeviceArenaScope bb_scope(arena);
    const bool pack_qk = (d_qk > 0 && d_qk < 64);
    DeviceMatrixView<T> qk_buf =
        pack_qk ? make_device_arena_matrix<T>(arena, B_c * ne, 2 * d_qk) : DeviceMatrixView<T>{};
    DeviceMatrixView<T> q_mat = make_device_arena_matrix<T>(arena, B_c * ne, d_qk);
    DeviceMatrixView<T> k_mat = make_device_arena_matrix<T>(arena, B_c * ne, d_qk);
    DeviceMatrixView<T> v_mat = make_device_arena_matrix<T>(arena, B_c * ne, d_a);
    DeviceMatrixView<T> tmp_a = make_device_arena_matrix<T>(arena, B_c * ne, d_a);

    std::size_t d_idx = 0;
    for (std::size_t t = 0; t < cfg_.num_layers; ++t) {
      DeviceMatrixView<T> g_in = (t == 0) ? g0 : g_cur;
      const std::size_t n_mlp = lay_.mlp[t].size();
      if (n_mlp == 0 && t == 0) {
        FERMINET_CUDA_CHECK(cudaMemcpyAsync(g_cur.data(), g0.data(), g_cur.size() * sizeof(T),
                                            cudaMemcpyDeviceToDevice, ctx.stream()));
      }
      {
        DeviceArenaScope mlp_scope(arena);
        DeviceMatrixView<T> z = g_in;
        for (std::size_t p = 0; p < n_mlp; ++p) {
          const auto& mr = lay_.mlp[t][p];
          DeviceMatrixView<T> zn = make_device_arena_matrix<T>(arena, B_c * ne, mr.out_dim);
          blas::gemm<T>(ctx, z, ConstDeviceMatrixView<T>(P + mr.off_w, mr.in_dim, mr.out_dim), zn);
          if (p + 1 < n_mlp) {
            detail_fir::launch_tanh_add_bias<T>(ctx, B_c * ne, mr.out_dim, P + mr.off_b, zn.data());
            z = zn;
          } else {
            const T* gs_ptr = (t > 0) ? (P + lay_.g0_scale[t - 1].off) : nullptr;
            const T* ns_ptr = cfg_.use_layer_norm ? (P + lay_.norm_g[t].off) : nullptr;
            detail_fir::launch_fused_tanh_res_g0_rmsnorm_primal<T>(ctx, g_in.data(), zn.data(), P + mr.off_b,
                                                       g0.data(), gs_ptr, ns_ptr, nullptr, nullptr,
                                                       g_cur.data(), B_c * ne, d_g);
          }
        }
      }

      if (t == 0) {
        const auto& a0 = lay_.attn_l0;
        if (pack_qk) {
          DeviceArenaScope wqk_sc(arena);
          auto w_qk = detail_fir::pack_w_qk<T>(ctx, arena, P + a0.q_w.off_w, P + a0.k_w.off_w, d_g, d_qk);
          blas::gemm<T>(ctx, g_cur, w_qk, qk_buf);
          detail_fir::launch_split_qk<T>(ctx, qk_buf.data(), B_c * ne, d_qk, inv_sqrt_qk, q_mat.data(),
                             k_mat.data());
        } else {
          blas::gemm<T>(ctx, g_cur, ConstDeviceMatrixView<T>(P + a0.q_w.off_w, d_g, d_qk), q_mat,
                        inv_sqrt_qk, T(0));
          blas::gemm<T>(ctx, g_cur, ConstDeviceMatrixView<T>(P + a0.k_w.off_w, d_g, d_qk), k_mat);
        }
        blas::gemm<T>(ctx, g_cur, ConstDeviceMatrixView<T>(P + a0.v_w.off_w, d_g, d_a), v_mat);
        fir_attn::launch_fir_attn_primal_csr<T>(
            ctx, g, H, cfg_.qk_dim, cfg_.heads_dim, B_stride, 0, false, q_mat.data(), k_mat.data(),
            v_mat.data(), B_u_all, c_val_ee_u, a_cur.data());
        if (cfg_.use_layer_norm) {
          detail_fir::launch_rmsnorm_primal<T>(ctx, a_cur.data(), P + lay_.norm_a0.off, a_cur.data(), B_c * ne,
                                   d_a);
        }
      } else if (d_idx < n_dense && lay_.dense_steps[d_idx] == t) {
        const auto& da = lay_.dense_attn[d_idx];
        if (pack_qk) {
          DeviceArenaScope wqk_sc(arena);
          auto w_qk = detail_fir::pack_w_qk<T>(ctx, arena, P + da.q_w.off_w, P + da.k_w.off_w, d_g, d_qk);
          blas::gemm<T>(ctx, g_cur, w_qk, qk_buf);
          detail_fir::launch_split_qk<T>(ctx, qk_buf.data(), B_c * ne, d_qk, inv_sqrt_qk, q_mat.data(),
                             k_mat.data());
        } else {
          blas::gemm<T>(ctx, g_cur, ConstDeviceMatrixView<T>(P + da.q_w.off_w, d_g, d_qk), q_mat,
                        inv_sqrt_qk, T(0));
          blas::gemm<T>(ctx, g_cur, ConstDeviceMatrixView<T>(P + da.k_w.off_w, d_g, d_qk), k_mat);
        }
        blas::gemm<T>(ctx, a_cur, ConstDeviceMatrixView<T>(P + da.q_w_a.off_w, d_a, d_qk), q_mat,
                      inv_sqrt_qk, T(1));
        blas::gemm<T>(ctx, g_cur, ConstDeviceMatrixView<T>(P + da.v_w.off_w, d_g, d_a), v_mat);
        fir_attn::launch_fir_attn_primal_csr<T>(
            ctx, g, H, cfg_.qk_dim, cfg_.heads_dim, B_stride, (1 + d_idx) * H, true, q_mat.data(),
            k_mat.data(), v_mat.data(), B_u_all, c_val_ee_u, a_cur.data());

        const auto& dm = lay_.dense_mlp[d_idx];
        blas::gemm<T>(ctx, g_cur, ConstDeviceMatrixView<T>(P + dm.w_ga.off_w, d_g, d_a), tmp_a);
        blas::gemm<T>(ctx, a_cur, ConstDeviceMatrixView<T>(P + dm.w_aa.off_w, d_a, d_a), tmp_a,
                      T(1), T(1));
        const T* ns_a = cfg_.use_layer_norm ? (P + lay_.dense_norm_a[d_idx].off) : nullptr;
        detail_fir::launch_fused_tanh_res_g0_rmsnorm_primal<T>(ctx, a_cur.data(), tmp_a.data(), P + dm.off_b_a,
                                                   nullptr, nullptr, ns_a, nullptr, nullptr,
                                                   a_cur.data(), B_c * ne, d_a);
        ++d_idx;
      }
    }
  }

  const std::size_t M_mats = B_c * K_det;
  double* signs_k = arena.alloc<double>(M_mats);
  double* logdets_k = arena.alloc<double>(M_mats);
  {
    ScopedHighPrecisionMatmul hp_guard(ctx);
    DeviceArenaScope orb_scope(arena);
    T* full_A = arena.alloc<T>(M_mats * ne * ne);
    T* plr = arena.alloc<T>(M_mats * ne * rank);
    const std::size_t n_ch = lay_.active_spin_counts.size();
    const bool fast_env_lr = (lay_.env_lr_spec.cfg.kind == net::EnvelopeKind::kIsotropic ||
                              lay_.env_lr_spec.cfg.kind == net::EnvelopeKind::kNull);
    const bool fast_env_1e = (lay_.env_1e_spec.cfg.kind == net::EnvelopeKind::kIsotropic ||
                              lay_.env_1e_spec.cfg.kind == net::EnvelopeKind::kNull);
    const T* v_act = P + lay_.off_lowrank_v + k_start * rank * ne;
    for (std::size_t ch = 0; ch < n_ch; ++ch) {
      const std::size_t ns = lay_.active_spin_counts[ch];
      const std::size_t s0 = lay_.active_spin_offsets[ch];
      const std::size_t m1 = k_tot * ne;
      const std::size_t mr = k_tot * rank;
      const std::size_t m1_act = K_det * ne;
      const std::size_t mr_act = K_det * rank;

      {
        DeviceArenaScope lr_scope(arena);
        DeviceMatrixView<T> a_ch = make_device_arena_matrix<T>(arena, B_c * ns, d_a);
        fir_slater::gather_spin_rows_kernel<T>
            <<<static_cast<unsigned int>((a_ch.size() + 255) / 256), 256, 0, ctx.stream()>>>(
                B_c, ne, ns, s0, d_a, a_cur.data(), a_ch.data());
        FERMINET_CUDA_LAUNCH_CHECK();
        const auto& olr_ref = lay_.orbital_lr[ch];
        if (fast_env_lr) {
          DeviceMatrixView<T> olr = make_device_arena_matrix<T>(arena, B_c * ns, mr_act);
          blas::gemm<T>(ctx, a_ch,
                        ConstDeviceMatrixView<T>(P + olr_ref.off_w + k_start * rank, d_a, mr_act, mr),
                        olr);
          fir_nbr::launch_fir_iso_env_plr_primal<T>(ctx, B_c, ne, s0, lay_.env_lr_spec, ch, k_tot,
                                                    k_start, K_det, rank, mr_act,
                                                    cfg_.envelope_cutoff, P, d_r_ae, olr.data(),
                                                    nullptr, plr);
        } else {
          DeviceMatrixView<T> olr = make_device_arena_matrix<T>(arena, B_c * ns, mr);
          blas::gemm<T>(ctx, a_ch, ConstDeviceMatrixView<T>(P + olr_ref.off_w, d_a, mr), olr);
          DeviceMatrixView<T> envr = make_device_arena_matrix<T>(arena, B_c * ns, mr);
          fir_nbr::eval_fir_envelope_primal<T>(ctx, arena, B_c, ne, s0, lay_.env_lr_spec, ch,
                                               cfg_.envelope_cutoff, P, d_ae, d_r_ae, envr);
          fir_slater::scatter_orb_env_slice_kernel<T>
              <<<static_cast<unsigned int>((B_c * ns * mr + 255) / 256), 256, 0, ctx.stream()>>>(
                  B_c, ne, ns, s0, k_tot, k_start, K_det, rank, olr.data(), nullptr, envr.data(),
                  nullptr, plr);
          FERMINET_CUDA_LAUNCH_CHECK();
        }
      }
      {
        DeviceArenaScope e1_scope(arena);
        DeviceMatrixView<T> g_ch = make_device_arena_matrix<T>(arena, B_c * ns, d_g);
        fir_slater::gather_spin_rows_kernel<T>
            <<<static_cast<unsigned int>((g_ch.size() + 255) / 256), 256, 0, ctx.stream()>>>(
                B_c, ne, ns, s0, d_g, g_cur.data(), g_ch.data());
        FERMINET_CUDA_LAUNCH_CHECK();
        const auto& o1_ref = lay_.orbital_1e[ch];
        if (fast_env_1e) {
          DeviceMatrixView<T> o1 = make_device_arena_matrix<T>(arena, B_c * ns, m1_act);
          blas::gemm<T>(ctx, g_ch,
                        ConstDeviceMatrixView<T>(P + o1_ref.off_w + k_start * ne, d_g, m1_act, m1),
                        o1);
          fir_nbr::launch_fir_iso_env_1e_and_lowrank_A_primal<T>(
              ctx, B_c, ne, s0, lay_.env_1e_spec, ch, k_tot, k_start, K_det, rank, m1_act,
              cfg_.envelope_cutoff, P, o1_ref.has_bias ? (P + o1_ref.off_b) : nullptr, d_r_ae,
              o1.data(), plr, v_act, nullptr, nullptr, full_A);
        } else {
          DeviceMatrixView<T> o1 = make_device_arena_matrix<T>(arena, B_c * ns, m1);
          blas::gemm<T>(ctx, g_ch, ConstDeviceMatrixView<T>(P + o1_ref.off_w, d_g, m1), o1);
          DeviceMatrixView<T> env1 = make_device_arena_matrix<T>(arena, B_c * ns, m1);
          fir_nbr::eval_fir_envelope_primal<T>(ctx, arena, B_c, ne, s0, lay_.env_1e_spec, ch,
                                               cfg_.envelope_cutoff, P, d_ae, d_r_ae, env1);
          fir_slater::scatter_orb_env_slice_kernel<T>
              <<<static_cast<unsigned int>((B_c * ns * m1 + 255) / 256), 256, 0, ctx.stream()>>>(
                  B_c, ne, ns, s0, k_tot, k_start, K_det, ne, o1.data(),
                  o1_ref.has_bias ? (P + o1_ref.off_b) : nullptr, env1.data(), nullptr, full_A);
          FERMINET_CUDA_LAUNCH_CHECK();
        }
      }
    }

    if (!fast_env_1e) {
      fir_slater::assemble_lowrank_A_kernel<T>
          <<<static_cast<unsigned int>((M_mats * ne * ne + 255) / 256), 256, 0, ctx.stream()>>>(
              B_c, K_det, ne, rank, plr, v_act, full_A);
      FERMINET_CUDA_LAUNCH_CHECK();
    }
    fir_slater::launch_fir_slogdet_and_inv<T>(ctx, arena, M_mats, ne, full_A, signs_k, logdets_k,
                                              nullptr);
  }

  const auto jp = detail::GpuJastrowParams::from_spec(lay_.jas_spec);
  T* j_simple = (jp.enabled && ne >= 2) ? arena.alloc<T>(B_c) : nullptr;
  if (j_simple != nullptr) {
    fir_jas::launch_fir_simple_ee_primal_and_vjp<T>(
        ctx, arena, B_c, B_c, jp, P, d_R_c, j_simple, false, nullptr, nullptr, {}, nullptr);
  }
  T* j_neural = lay_.nj.enabled ? arena.alloc<T>(B_c) : nullptr;
  if (j_neural != nullptr) {
    fir_jas::launch_fir_nj_csr<T>(ctx, arena, g, cfg_, lay_, P, d_R_c, d_spins_.data(), nullptr,
                                  pair_f_jas_u, nullptr, g_cur, j_neural, false, {}, nullptr);
  }
  T* j_reg = lay_.reg.enabled ? arena.alloc<T>(B_c) : nullptr;
  if (j_reg != nullptr) {
    fir_jas::launch_fir_reg_jastrow_primal_or_val_grad<T>(
        ctx, arena, B_c, ne, cfg_, lay_, P, d_spins_.data(), g_cur, a_cur, j_reg, false, {}, {});
  }

  fir_slater::combine_logsumexp_primal_kernel<T>
      <<<static_cast<unsigned int>((B_c + 255) / 256), 256, 0, ctx.stream()>>>(
          B_c, K_det, s_scale, signs_k, logdets_k, j_simple, j_neural, j_reg, d_sign_c,
          d_log_abs_c, nullptr);
  FERMINET_CUDA_LAUNCH_CHECK();
}

template <typename T>
void GpuFirNodusFormer<T>::eval_log_psi_chunk(CudaContext& ctx,
                                              std::size_t B_c,
                                              const T* d_R_c,
                                              T* d_sign_c,
                                              T* d_log_abs_c) const {
  if (B_c == 0) return;

  cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
  FERMINET_CUDA_CHECK(cudaStreamIsCapturing(ctx.stream(), &cap_status));
  if (cap_status != cudaStreamCaptureStatusNone) {
    detail_fir::run_with_capture_safe_caps(this, ee_nbr_cap_, ee_upair_cap_, en_nbr_cap_, jas_upair_cap_,
                               graph_can_overflow_, [&]() {
                                 eval_log_psi_chunk_impl(ctx, ctx.arena(), B_c, d_R_c, d_sign_c,
                                                         d_log_abs_c);
                               });
    return;
  }

  const std::size_t D = sys_.coord_dim();
  const std::size_t s_idx = (this->active_state() < lay_.num_states) ? this->active_state() : 0;
  const double s_scale = (s_idx < cfg_.state_scale.size()) ? cfg_.state_scale[s_idx] : 0.0;
  const MatmulPrecision prec = ctx.matmul_precision();

  int b_idx = -1;
  for (int b = 0; b < kNumLogPsiBuckets; ++b) {
    const auto& bk = log_psi_buckets_[b];
    if (bk.bc == B_c && bk.stream == ctx.stream() && bk.prec == prec && bk.state == s_idx &&
        bk.scale == s_scale && bk.arena != nullptr) {
      b_idx = b;
      break;
    }
  }

  if (b_idx < 0) {
    int victim = 0;
    for (int b = 0; b < kNumLogPsiBuckets; ++b) {
      if (log_psi_buckets_[b].bc == 0) {
        victim = b;
        break;
      }
      if (log_psi_buckets_[b].last_use < log_psi_buckets_[victim].last_use) {
        victim = b;
      }
    }
    auto& bk = log_psi_buckets_[victim];
    const auto bytes_per_walker = this->walker_bytes_[this->Forward][0];
    const std::size_t bk_reusable = bk.arena ? bk.arena->reusable_bytes() : 0;
    const auto avail = bk_reusable + ctx.free_and_total_vram().first / 4;
    const auto graph_budget =
        this->workspace_budget_ ? std::min(this->workspace_budget_, avail) : avail;
    if (bytes_per_walker && B_c > graph_budget / bytes_per_walker) {
      eval_log_psi_chunk_impl(ctx, ctx.arena(), B_c, d_R_c, d_sign_c, d_log_abs_c);
      return;
    }
    // The victim's graphs / arena may still be in flight on another stream: drain before reuse.
    const bool drop_oversized_arena =
        (bk.arena != nullptr && bk.bc != B_c && bk.arena->total_capacity_bytes() > (128ULL << 20));
    if (bk.bc != 0 && bk.stream != nullptr && (bk.stream != ctx.stream() || drop_oversized_arena)) {
      FERMINET_CUDA_CHECK(cudaDeviceSynchronize());
    }
    for (int i = 0; i < kNumDirectSlots; ++i) {
      if (bk.direct_slots[i].exec != nullptr) {
        (void)cudaGraphExecDestroy(bk.direct_slots[i].exec);
        bk.direct_slots[i].exec = nullptr;
      }
      bk.direct_slots[i].r_ptr = nullptr;
      bk.direct_slots[i].s_ptr = nullptr;
      bk.direct_slots[i].l_ptr = nullptr;
    }
    if (bk.staging_exec != nullptr) {
      (void)cudaGraphExecDestroy(bk.staging_exec);
      bk.staging_exec = nullptr;
    }
    if (drop_oversized_arena) bk.arena.reset();
    if (!bk.arena) bk.arena = std::make_unique<DeviceArena>();
    bk.stream = ctx.stream();
    bk.prec = prec;
    bk.bc = B_c;
    bk.state = s_idx;
    bk.scale = s_scale;
    bk.last_use = ++log_psi_lru_tick_;
    eval_log_psi_chunk_impl(ctx, *bk.arena, B_c, d_R_c, d_sign_c, d_log_abs_c);
    return;
  }

  auto& bk = log_psi_buckets_[b_idx];
  bk.last_use = ++log_psi_lru_tick_;

  for (int i = 0; i < kNumDirectSlots; ++i) {
    const auto& slot = bk.direct_slots[i];
    if (slot.exec != nullptr && slot.r_ptr == d_R_c && slot.s_ptr == d_sign_c &&
        slot.l_ptr == d_log_abs_c) {
      FERMINET_CUDA_CHECK(cudaGraphLaunch(slot.exec, ctx.stream()));
      return;
    }
  }

  for (int i = 0; i < kNumDirectSlots; ++i) {
    auto& slot = bk.direct_slots[i];
    if (slot.exec == nullptr) {
      CudaGraphHandle graph;
      {
        CudaGraphCapture cap(ctx.stream(), cudaStreamCaptureModeThreadLocal);
        eval_log_psi_chunk_impl(ctx, *bk.arena, B_c, d_R_c, d_sign_c, d_log_abs_c);
        graph = cap.finish();
      }
      slot.exec = graph.instantiate();
      slot.r_ptr = d_R_c;
      slot.s_ptr = d_sign_c;
      slot.l_ptr = d_log_abs_c;
      FERMINET_CUDA_CHECK(cudaGraphLaunch(slot.exec, ctx.stream()));
      return;
    }
  }

  if (bk.staging_exec == nullptr) {
    bk.staging_R.resize(B_c * D, false, ctx.stream());
    bk.staging_sign.resize(B_c, false, ctx.stream());
    bk.staging_log.resize(B_c, false, ctx.stream());
    CudaGraphHandle graph;
    {
      CudaGraphCapture cap(ctx.stream(), cudaStreamCaptureModeThreadLocal);
      eval_log_psi_chunk_impl(ctx, *bk.arena, B_c, bk.staging_R.data(), bk.staging_sign.data(),
                              bk.staging_log.data());
      graph = cap.finish();
    }
    bk.staging_exec = graph.instantiate();
  }
  FERMINET_CUDA_CHECK(cudaMemcpyAsync(bk.staging_R.data(), d_R_c, B_c * D * sizeof(T),
                                      cudaMemcpyDeviceToDevice, ctx.stream()));
  FERMINET_CUDA_CHECK(cudaGraphLaunch(bk.staging_exec, ctx.stream()));
  if (d_sign_c != nullptr) {
    FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_sign_c, bk.staging_sign.data(), B_c * sizeof(T),
                                        cudaMemcpyDeviceToDevice, ctx.stream()));
  }
  if (d_log_abs_c != nullptr) {
    FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_log_abs_c, bk.staging_log.data(), B_c * sizeof(T),
                                        cudaMemcpyDeviceToDevice, ctx.stream()));
  }
}

template <typename T>
void GpuFirNodusFormer<T>::eval_log_psi_batch(CudaContext& ctx,
                                              std::size_t B,
                                              const T* d_R,
                                              T* d_sign,
                                              T* d_log_abs) const {
  ctx.bind_device();
  if (B == 0) return;
  const std::size_t ne = sys_.num_electrons();
  const std::size_t na = sys_.num_atoms();
  const std::size_t D = sys_.coord_dim();
  const bool need_sep_jas = lay_.nj.enabled && !lay_.share_ee_jastrow_graph;
  const auto rc = detail_fir::ensure_tuned_runtime_caps<T>(
      this, ctx, B, ne, na, ee_nbr_cap_, ee_upair_cap_, en_nbr_cap_, jas_upair_cap_,
      graph_can_overflow_, cfg_.ee_cutoff, cfg_.en_cutoff, lay_.effective_jastrow_cutoff,
      need_sep_jas, d_R, d_atoms_.data());

  const std::size_t lp_cap = this->log_psi_chunk_size();
  const std::size_t base_cap = (lp_cap > 0) ? lp_cap : 4096;
  const std::size_t auto_cap =
      std::is_same_v<T, double>
          ? ((ne >= 180) ? 64 : ((ne >= 100) ? 128 : ((ne >= 80) ? 256 : base_cap)))
          : ((ne >= 250) ? 256 : ((ne >= 150) ? 512 : ((ne >= 80) ? 1024 : base_cap)));
  std::size_t chunk = std::min(base_cap, auto_cap);
  const std::size_t lp_bytes = this->walker_bytes_[this->Forward][0];
  const bool calibrating = (lp_bytes == 0);
  cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
  FERMINET_CUDA_CHECK(cudaStreamIsCapturing(ctx.stream(), &capture));
  if (capture == cudaStreamCaptureStatusNone && tape_.reusable_bytes() > 0) {
    const std::size_t free_v = ctx.free_and_total_vram().first;
    if (free_v < (1536ULL << 20) ||
        (calibrating && tape_.batch == 0 && free_v < (3ULL << 30))) {
      FERMINET_CUDA_CHECK(cudaDeviceSynchronize());
      tape_.release();
    }
  }
  if (!calibrating && capture == cudaStreamCaptureStatusNone) {
    std::size_t reusable = 0;
    for (const auto& b : log_psi_buckets_) {
      if (b.bc == chunk && b.arena != nullptr) {
        reusable = std::max(reusable, b.arena->reusable_bytes());
      }
    }
    const std::size_t graph_avail = ctx.free_and_total_vram().first + reusable;
    const std::size_t graph_budget =
        this->workspace_budget_ ? std::min(this->workspace_budget_, graph_avail / 3)
                                : (graph_avail / 3);
    if (chunk * lp_bytes > graph_budget) {
      chunk = std::max<std::size_t>(1, graph_budget / lp_bytes);
    }
  }

  // Batch-level deferred overflow detection: run ALL chunks asynchronously back-to-back with ZERO
  // inter-chunk host syncs, then do a SINGLE D2H readback + sync at the end only if `can_overflow`.
  const bool check_ovf = (rc.can_overflow && capture == cudaStreamCaptureStatusNone);
  struct ChunkSpan {
    std::size_t b0;
    std::size_t B_c;
  };
  std::vector<ChunkSpan> ovf_chunks;
  if (check_ovf) {
    const std::size_t est = calibrating
                                ? B
                                : std::min<std::size_t>(
                                      B, (B + std::max<std::size_t>(1, chunk) - 1) /
                                                 std::max<std::size_t>(1, chunk) +
                                             4);
    ovf_chunks.reserve(est);
    if (d_chunk_overflow_flags_.size() < B) {
      d_chunk_overflow_flags_.resize(B, false, ctx.stream());
    }
  }

  this->walker_chunks(ctx, B, chunk, this->Forward, 0, [&](std::size_t b0, std::size_t B_c) {
    T* s_c = (d_sign != nullptr) ? (d_sign + b0) : nullptr;
    T* l_c = (d_log_abs != nullptr) ? (d_log_abs + b0) : nullptr;
    if (capture == cudaStreamCaptureStatusNone &&
        (calibrating || B_c < this->last_chunks_[this->Forward])) {
      DeviceArenaScope tail_scope(ctx.arena());
      eval_log_psi_chunk_impl(ctx, ctx.arena(), B_c, d_R + b0 * D, s_c, l_c);
    } else {
      eval_log_psi_chunk(ctx, B_c, d_R + b0 * D, s_c, l_c);
    }
    if (check_ovf) {
      const std::size_t ci = ovf_chunks.size();
      ovf_chunks.push_back(ChunkSpan{b0, B_c});
      FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_chunk_overflow_flags_.data() + ci,
                                          d_overflow_flag_.data(), sizeof(int),
                                          cudaMemcpyDeviceToDevice, ctx.stream()));
    }
  });

  if (check_ovf && !ovf_chunks.empty()) {
    const std::size_t n_chk = ovf_chunks.size();
    if (h_chunk_overflow_flags_.size() < n_chk) h_chunk_overflow_flags_.resize(n_chk);
    FERMINET_CUDA_CHECK(cudaMemcpyAsync(h_chunk_overflow_flags_.data(),
                                        d_chunk_overflow_flags_.data(), n_chk * sizeof(int),
                                        cudaMemcpyDeviceToHost, ctx.stream()));
    ctx.synchronize();
    bool any_ovf = false;
    for (std::size_t ci = 0; ci < n_chk; ++ci) {
      if (h_chunk_overflow_flags_[ci] != 0) {
        any_ovf = true;
        ++overflow_fallback_count_;
        const auto& sp = ovf_chunks[ci];
        T* s_c = (d_sign != nullptr) ? (d_sign + sp.b0) : nullptr;
        T* l_c = (d_log_abs != nullptr) ? (d_log_abs + sp.b0) : nullptr;
        eval_log_psi_chunk_exact_csr(ctx, ctx.arena(), sp.B_c, d_R + sp.b0 * D, s_c, l_c);
      }
    }
    if (any_ovf) {
      const bool has_en = (cfg_.en_cutoff > 0.0 && na > 0);
      if (detail_fir::maybe_expand_runtime_caps(this, ne, na, has_en, need_sep_jas, ee_nbr_cap_, ee_upair_cap_,
                                    en_nbr_cap_, jas_upair_cap_, graph_can_overflow_)) {
        invalidate_graphs(true);
        this->walker_bytes_[this->Forward][0] = 0;
        this->walker_bytes_[this->Jet][2] = 0;
        this->walker_bytes_[this->Jet][3] = 0;
      }
    }
  }
}

// =============================================================================
// 2. First-Order Value + Coordinate Gradient (`eval_val_grad` Fixed-Cap & CSR)
// =============================================================================

template <typename T>
void GpuFirNodusFormer<T>::eval_val_grad_chunk_impl(CudaContext& ctx,
                                                    DeviceArena& arena,
                                                    std::size_t B_c,
                                                    const T* d_R_c,
                                                    T* d_sign_c,
                                                    T* d_log_abs_c,
                                                    T* d_grad_c,
                                                    const T* d_metric_c) const {
  if (B_c == 0) return;
  if (d_grad_c == nullptr) {
    eval_log_psi_chunk_impl(ctx, arena, B_c, d_R_c, d_sign_c, d_log_abs_c);
    return;
  }

  DeviceArenaScope scope(arena);
  const std::size_t ne = sys_.num_electrons();
  const std::size_t na = sys_.num_atoms();
  const std::size_t D = 3 * ne;
  const std::size_t d_in = lay_.feat_spec.d1_in + 1;
  const std::size_t d_atom = lay_.feat_spec.cfg.zora_features ? 8 : 4;
  const std::size_t d_g = cfg_.embed_dim;
  const std::size_t d_a = lay_.many_body_dim;
  const std::size_t H = cfg_.num_heads;
  const std::size_t d_qk = H * cfg_.qk_dim;
  const std::size_t k_tot = lay_.k_tot;
  const std::size_t K_det = cfg_.determinants;
  const std::size_t s_idx = (this->active_state() < lay_.num_states) ? this->active_state() : 0;
  const std::size_t k_start = s_idx * K_det;
  const double s_scale = (s_idx < cfg_.state_scale.size()) ? cfg_.state_scale[s_idx] : 0.0;
  const std::size_t rank = cfg_.lowrank_rank;
  const std::size_t n_dense = lay_.dense_steps.size();
  const T inv_sqrt_qk = static_cast<T>(1.0 / std::sqrt(static_cast<double>(cfg_.qk_dim)));
  const T* P = d_params_.data();
  const T* z_ptr = d_z_scales_.empty() ? nullptr : d_z_scales_.data();

  FERMINET_CUDA_CHECK(cudaMemsetAsync(d_grad_c, 0, B_c * D * sizeof(T), ctx.stream()));

  const bool need_sep_jas = lay_.nj.enabled && !lay_.share_ee_jastrow_graph;
  const auto rc = detail_fir::get_runtime_caps(this, ee_nbr_cap_, ee_upair_cap_, en_nbr_cap_, jas_upair_cap_,
                                   graph_can_overflow_);
  auto g = fir_nbr::build_fixed_cap_graphs<T>(
      ctx, arena, B_c, ne, na, rc.ee_nbr, rc.ee_upair, rc.en_nbr, rc.jas_upair, cfg_.ee_cutoff,
      cfg_.en_cutoff, lay_.effective_jastrow_cutoff, need_sep_jas, /*need_rev_slot=*/true, d_R_c,
      d_atoms_.data(), const_cast<int*>(d_overflow_flag_.data()));

  // Build local 5-plane `ae_loc_5p` / `rae_loc_5p` AND raw `d_ae` (only if Diagonal/Full) / `d_r_ae`
  const bool need_ae_vec = (lay_.env_1e_spec.cfg.kind == net::EnvelopeKind::kDiagonal ||
                            lay_.env_1e_spec.cfg.kind == net::EnvelopeKind::kFull ||
                            lay_.env_lr_spec.cfg.kind == net::EnvelopeKind::kDiagonal ||
                            lay_.env_lr_spec.cfg.kind == net::EnvelopeKind::kFull);
  DeviceJetView<T> ae_loc_5p =
      (na > 0 && need_ae_vec) ? make_device_arena_jet<T>(arena, B_c * ne, 3, na, 3)
                              : DeviceJetView<T>{};
  DeviceJetView<T> rae_loc_5p =
      (na > 0) ? make_device_arena_jet<T>(arena, B_c * ne, 3, na, 1) : DeviceJetView<T>{};
  T* d_ae = (na > 0 && need_ae_vec) ? arena.alloc<T>(B_c * ne * na * 3) : nullptr;
  T* d_r_ae = (na > 0) ? arena.alloc<T>(B_c * ne * na) : nullptr;
  if (na > 0) {
    fir_nbr::build_ae_rae_loc_5p_kernel<T>
        <<<static_cast<unsigned int>((B_c * ne * na + 255) / 256), 256, 0, ctx.stream()>>>(
            B_c, ne, na, d_R_c, d_atoms_.data(), d_metric_c, ae_loc_5p, rae_loc_5p, d_ae, d_r_ae);
    FERMINET_CUDA_LAUNCH_CHECK();
  }

  // Active-edge unordered pair RBFs + `pair_d1_u` + `c_val_u` + `B_u_all`
  const std::size_t B_stride = (1 + n_dense) * H;
  T* pair_f_ee_u = (rc.ee_upair > 0) ? arena.alloc<T>(B_c * rc.ee_upair * fir_math::kPairFeatDim)
                                     : nullptr;
  T* pair_d1_ee_u =
      (rc.ee_upair > 0) ? arena.alloc<T>(B_c * rc.ee_upair * fir_math::kNumRbfPerSpin) : nullptr;
  T* c_val_ee_u = (rc.ee_upair > 0) ? arena.alloc<T>(B_c * rc.ee_upair) : nullptr;
  T* B_u_all = (rc.ee_upair > 0) ? arena.alloc<T>(B_c * rc.ee_upair * B_stride) : nullptr;
  T* pair_w_cat = (rc.ee_upair > 0) ? fir_attn::build_pair_w_cat<T>(ctx, arena, lay_, H, P) : nullptr;
  if (rc.ee_upair > 0) {
    fir_nbr::build_active_upair_rbf_fixed_cap_kernel<T>
        <<<static_cast<unsigned int>((B_c * rc.ee_upair * fir_math::kPairFeatDim + 255) / 256), 256,
           0, ctx.stream()>>>(B_c, ne, rc.ee_upair, static_cast<T>(cfg_.ee_cutoff), d_R_c,
                              d_spins_.data(), g.ee_edge_cnt, g.ee_upair_ab, pair_f_ee_u,
                              pair_d1_ee_u, c_val_ee_u);
    FERMINET_CUDA_LAUNCH_CHECK();
    {
      ScopedHighPrecisionMatmul pw_hp(ctx);
      blas::gemm<T>(ctx,
                    ConstDeviceMatrixView<T>(pair_f_ee_u, B_c * rc.ee_upair, fir_math::kPairFeatDim),
                    ConstDeviceMatrixView<T>(pair_w_cat, fir_math::kPairFeatDim, B_stride),
                    DeviceMatrixView<T>(B_u_all, B_c * rc.ee_upair, B_stride));
    }
  }

  T* pair_f_jas_u = pair_f_ee_u;
  T* pair_d1_jas_u = pair_d1_ee_u;
  if (need_sep_jas && rc.jas_upair > 0) {
    pair_f_jas_u = arena.alloc<T>(B_c * rc.jas_upair * fir_math::kPairFeatDim);
    pair_d1_jas_u = arena.alloc<T>(B_c * rc.jas_upair * fir_math::kNumRbfPerSpin);
    fir_nbr::build_active_upair_rbf_fixed_cap_kernel<T>
        <<<static_cast<unsigned int>((B_c * rc.jas_upair * fir_math::kPairFeatDim + 255) / 256),
           256, 0, ctx.stream()>>>(B_c, ne, rc.jas_upair,
                                   static_cast<T>(lay_.effective_jastrow_cutoff), d_R_c,
                                   d_spins_.data(), g.jas_edge_cnt, g.jas_upair_ab, pair_f_jas_u,
                                   pair_d1_jas_u, nullptr);
    FERMINET_CUDA_LAUNCH_CHECK();
  }

  // 1e input embedding `g0` + saved `f_en_grad` (if sparse)
  T* f_en_grad = (g.has_en_cutoff && rc.en_nbr > 0)
                     ? arena.alloc<T>(B_c * ne * rc.en_nbr * 3 * d_atom)
                     : nullptr;
  DeviceMatrixView<T> g0 = make_device_arena_matrix<T>(arena, B_c * ne, d_g);
  {
    DeviceArenaScope emb_scope(arena);
    if (g.has_en_cutoff) {
      T* f_en_val = (rc.en_nbr > 0) ? arena.alloc<T>(B_c * ne * rc.en_nbr * d_atom) : nullptr;
      if (rc.en_nbr > 0) {
        fir_nbr::eval_en_feat_fixed_cap_kernel<T>
            <<<static_cast<unsigned int>((B_c * ne * rc.en_nbr + 255) / 256), 256, 0,
               ctx.stream()>>>(B_c, ne, rc.en_nbr, lay_.feat_spec.cfg.rescale_inputs,
                               lay_.feat_spec.cfg.zora_features, static_cast<T>(cfg_.en_cutoff),
                               d_R_c, d_atoms_.data(), z_ptr, d_metric_c, g.en_nbr_cnt, g.en_nbr_idx,
                               f_en_val, f_en_grad);
        FERMINET_CUDA_LAUNCH_CHECK();
      }
      fir_nbr::sparse_embed_primal_fixed_cap_kernel<T>
          <<<static_cast<unsigned int>((B_c * ne * d_g + 255) / 256), 256, 0, ctx.stream()>>>(
              B_c, ne, rc.en_nbr, d_atom, lay_.feat_spec.d1_in, d_g, d_spins_.data(), g.en_nbr_cnt,
              g.en_nbr_idx, f_en_val, P + lay_.embed.off_w, g0.data());
      FERMINET_CUDA_LAUNCH_CHECK();
    } else {
      DeviceMatrixView<T> feat = make_device_arena_matrix<T>(arena, B_c * ne, d_in);
      fir_nbr::build_dense_1e_feat_primal_kernel<T>
          <<<static_cast<unsigned int>((B_c * ne + 255) / 256), 256, 0, ctx.stream()>>>(
              B_c, ne, na, lay_.feat_spec.cfg.rescale_inputs, lay_.feat_spec.cfg.zora_features,
              d_R_c, d_atoms_.data(), d_spins_.data(), z_ptr, feat.data());
      FERMINET_CUDA_LAUNCH_CHECK();
      blas::gemm<T>(ctx, feat, ConstDeviceMatrixView<T>(P + lay_.embed.off_w, d_in, d_g), g0);
    }
  }

  // Forward Backbone saving activations for coordinate VJP
  const std::size_t L = cfg_.num_layers;
  const bool pack_qk = (d_qk > 0 && d_qk < 64);
  DeviceMatrixView<T> qk_buf =
      pack_qk ? make_device_arena_matrix<T>(arena, B_c * ne, 2 * d_qk) : DeviceMatrixView<T>{};
  ConstDeviceMatrixView<T> w_qk_l0{};
  std::vector<ConstDeviceMatrixView<T>> w_qk_dense(n_dense);

  std::vector<std::vector<DeviceMatrixView<T>>> mlp_y(L);
  std::vector<DeviceMatrixView<T>> g_prenorm(L), g_post(L);
  DeviceMatrixView<T> q0 = make_device_arena_matrix<T>(arena, B_c * ne, d_qk);
  DeviceMatrixView<T> k0 = make_device_arena_matrix<T>(arena, B_c * ne, d_qk);
  DeviceMatrixView<T> v0 = make_device_arena_matrix<T>(arena, B_c * ne, d_a);
  T* alpha_self0 = arena.alloc<T>(B_c * ne * H);
  T* alpha_edge0 = (rc.ee_nbr > 0) ? arena.alloc<T>(B_c * ne * rc.ee_nbr * H) : nullptr;
  DeviceMatrixView<T> a0_prenorm = make_device_arena_matrix<T>(arena, B_c * ne, d_a);

  std::vector<DeviceMatrixView<T>> dq_mat(n_dense), dk_mat(n_dense), dv_mat(n_dense);
  std::vector<T*> d_alpha_self(n_dense, nullptr), d_alpha_edge(n_dense, nullptr);
  std::vector<DeviceMatrixView<T>> dm_tanh(n_dense), da_prenorm(n_dense);

  DeviceMatrixView<T> a_cur = make_device_arena_matrix<T>(arena, B_c * ne, d_a);
  DeviceMatrixView<T> tmp_a = make_device_arena_matrix<T>(arena, B_c * ne, d_a);

  std::size_t d_idx = 0;
  for (std::size_t t = 0; t < L; ++t) {
    DeviceMatrixView<T> g_in = (t == 0) ? g0 : g_post[t - 1];
    const std::size_t n_mlp = lay_.mlp[t].size();
    mlp_y[t].resize(n_mlp);
    g_prenorm[t] = make_device_arena_matrix<T>(arena, B_c * ne, d_g);
    g_post[t] = cfg_.use_layer_norm ? make_device_arena_matrix<T>(arena, B_c * ne, d_g) : g_prenorm[t];

    if (n_mlp == 0) {
      FERMINET_CUDA_CHECK(cudaMemcpyAsync(g_post[t].data(), g_in.data(), g_in.size() * sizeof(T),
                                          cudaMemcpyDeviceToDevice, ctx.stream()));
    } else {
      DeviceMatrixView<T> z = g_in;
      for (std::size_t p = 0; p < n_mlp; ++p) {
        const auto& mr = lay_.mlp[t][p];
        mlp_y[t][p] = make_device_arena_matrix<T>(arena, B_c * ne, mr.out_dim);
        blas::gemm<T>(ctx, z, ConstDeviceMatrixView<T>(P + mr.off_w, mr.in_dim, mr.out_dim),
                      mlp_y[t][p]);
        if (p + 1 < n_mlp) {
          detail_fir::launch_tanh_add_bias<T>(ctx, B_c * ne, mr.out_dim, P + mr.off_b, mlp_y[t][p].data());
          z = mlp_y[t][p];
        } else {
          const T* gs_ptr = (t > 0) ? (P + lay_.g0_scale[t - 1].off) : nullptr;
          const T* ns_ptr = cfg_.use_layer_norm ? (P + lay_.norm_g[t].off) : nullptr;
          detail_fir::launch_fused_tanh_res_g0_rmsnorm_primal<T>(
              ctx, g_in.data(), mlp_y[t][p].data(), P + mr.off_b, g0.data(), gs_ptr, ns_ptr,
              mlp_y[t][p].data(), g_prenorm[t].data(), g_post[t].data(), B_c * ne, d_g);
        }
      }
    }

    if (t == 0) {
      const auto& a0 = lay_.attn_l0;
      if (pack_qk) {
        w_qk_l0 = detail_fir::pack_w_qk<T>(ctx, arena, P + a0.q_w.off_w, P + a0.k_w.off_w, d_g, d_qk);
        blas::gemm<T>(ctx, g_post[0], w_qk_l0, qk_buf);
        detail_fir::launch_split_qk<T>(ctx, qk_buf.data(), B_c * ne, d_qk, inv_sqrt_qk, q0.data(), k0.data());
      } else {
        blas::gemm<T>(ctx, g_post[0], ConstDeviceMatrixView<T>(P + a0.q_w.off_w, d_g, d_qk), q0,
                      inv_sqrt_qk, T(0));
        blas::gemm<T>(ctx, g_post[0], ConstDeviceMatrixView<T>(P + a0.k_w.off_w, d_g, d_qk), k0);
      }
      blas::gemm<T>(ctx, g_post[0], ConstDeviceMatrixView<T>(P + a0.v_w.off_w, d_g, d_a), v0);
      fir_attn::launch_fir_attn_primal_fixed_cap<T>(
          ctx, g, H, cfg_.qk_dim, cfg_.heads_dim, B_stride, 0, false, q0.data(), k0.data(),
          v0.data(), B_u_all, c_val_ee_u, a0_prenorm.data(), alpha_self0, alpha_edge0, nullptr);
      if (cfg_.use_layer_norm) {
        detail_fir::launch_rmsnorm_primal<T>(ctx, a0_prenorm.data(), P + lay_.norm_a0.off, a_cur.data(),
                                 B_c * ne, d_a);
      } else {
        FERMINET_CUDA_CHECK(cudaMemcpyAsync(a_cur.data(), a0_prenorm.data(),
                                            a_cur.size() * sizeof(T), cudaMemcpyDeviceToDevice,
                                            ctx.stream()));
      }
    } else if (d_idx < n_dense && lay_.dense_steps[d_idx] == t) {
      const auto& da = lay_.dense_attn[d_idx];
      dq_mat[d_idx] = make_device_arena_matrix<T>(arena, B_c * ne, d_qk);
      dk_mat[d_idx] = make_device_arena_matrix<T>(arena, B_c * ne, d_qk);
      dv_mat[d_idx] = make_device_arena_matrix<T>(arena, B_c * ne, d_a);
      d_alpha_self[d_idx] = arena.alloc<T>(B_c * ne * H);
      d_alpha_edge[d_idx] = (rc.ee_nbr > 0) ? arena.alloc<T>(B_c * ne * rc.ee_nbr * H) : nullptr;
      dm_tanh[d_idx] = make_device_arena_matrix<T>(arena, B_c * ne, d_a);
      da_prenorm[d_idx] = make_device_arena_matrix<T>(arena, B_c * ne, d_a);

      if (pack_qk) {
        w_qk_dense[d_idx] = detail_fir::pack_w_qk<T>(ctx, arena, P + da.q_w.off_w, P + da.k_w.off_w, d_g, d_qk);
        blas::gemm<T>(ctx, g_post[t], w_qk_dense[d_idx], qk_buf);
        detail_fir::launch_split_qk<T>(ctx, qk_buf.data(), B_c * ne, d_qk, inv_sqrt_qk, dq_mat[d_idx].data(),
                           dk_mat[d_idx].data());
      } else {
        blas::gemm<T>(ctx, g_post[t], ConstDeviceMatrixView<T>(P + da.q_w.off_w, d_g, d_qk),
                      dq_mat[d_idx], inv_sqrt_qk, T(0));
        blas::gemm<T>(ctx, g_post[t], ConstDeviceMatrixView<T>(P + da.k_w.off_w, d_g, d_qk),
                      dk_mat[d_idx]);
      }
      blas::gemm<T>(ctx, a_cur, ConstDeviceMatrixView<T>(P + da.q_w_a.off_w, d_a, d_qk),
                    dq_mat[d_idx], inv_sqrt_qk, T(1));
      blas::gemm<T>(ctx, g_post[t], ConstDeviceMatrixView<T>(P + da.v_w.off_w, d_g, d_a),
                    dv_mat[d_idx]);
      fir_attn::launch_fir_attn_primal_fixed_cap<T>(
          ctx, g, H, cfg_.qk_dim, cfg_.heads_dim, B_stride, (1 + d_idx) * H, true,
          dq_mat[d_idx].data(), dk_mat[d_idx].data(), dv_mat[d_idx].data(), B_u_all, c_val_ee_u,
          a_cur.data(), d_alpha_self[d_idx], d_alpha_edge[d_idx], nullptr);

      const auto& dm = lay_.dense_mlp[d_idx];
      blas::gemm<T>(ctx, g_post[t], ConstDeviceMatrixView<T>(P + dm.w_ga.off_w, d_g, d_a), tmp_a);
      blas::gemm<T>(ctx, a_cur, ConstDeviceMatrixView<T>(P + dm.w_aa.off_w, d_a, d_a), tmp_a, T(1),
                    T(1));
      const T* ns_a = cfg_.use_layer_norm ? (P + lay_.dense_norm_a[d_idx].off) : nullptr;
      detail_fir::launch_fused_tanh_res_g0_rmsnorm_primal<T>(
          ctx, a_cur.data(), tmp_a.data(), P + dm.off_b_a, nullptr, nullptr, ns_a,
          dm_tanh[d_idx].data(), da_prenorm[d_idx].data(), a_cur.data(), B_c * ne, d_a);
      ++d_idx;
    }
  }
  DeviceMatrixView<T> g_final = g_post[L - 1];

  // Active-state orbitals, envelopes, low-rank Slater LU+inv + Three-Term Jastrow coord VJP
  const std::size_t n_ch = lay_.active_spin_counts.size();
  const std::size_t M_mats = B_c * K_det;
  DeviceMatrixView<T> dg_cur = make_device_arena_matrix<T>(arena, B_c * ne, d_g);
  DeviceMatrixView<T> da_cur = make_device_arena_matrix<T>(arena, B_c * ne, d_a);
  FERMINET_CUDA_CHECK(cudaMemsetAsync(dg_cur.data(), 0, dg_cur.size() * sizeof(T), ctx.stream()));
  FERMINET_CUDA_CHECK(cudaMemsetAsync(da_cur.data(), 0, da_cur.size() * sizeof(T), ctx.stream()));

  {
    ScopedHighPrecisionMatmul hp_guard(ctx);
    DeviceArenaScope sl_scope(arena);
    std::vector<DeviceMatrixView<T>> o1_pre_env(n_ch), olr_lin(n_ch);
    std::vector<DeviceMatrixView<T>> env1_saved(n_ch), envr_saved(n_ch);
    std::vector<T*> env1_coord(n_ch, nullptr), envr_coord(n_ch, nullptr);
    const bool iso_lr = (lay_.env_lr_spec.cfg.kind == net::EnvelopeKind::kIsotropic);
    const bool iso_1e = (lay_.env_1e_spec.cfg.kind == net::EnvelopeKind::kIsotropic);
    const bool fast_env_lr = (iso_lr || lay_.env_lr_spec.cfg.kind == net::EnvelopeKind::kNull);
    const bool fast_env_1e = (iso_1e || lay_.env_1e_spec.cfg.kind == net::EnvelopeKind::kNull);
    const std::size_t env_coord_bytes =
        3 * B_c * K_det * ne * ((iso_1e ? ne : 0) + ((iso_lr && rank > 0) ? rank : 0)) * sizeof(T);
    const bool use_env_coord =
        (na > 0) && (env_coord_bytes > 0) && (env_coord_bytes <= (1ULL << 30));
    const T* v_act = P + lay_.off_lowrank_v + k_start * rank * ne;
    T* full_A = arena.alloc<T>(M_mats * ne * ne);
    T* plr = arena.alloc<T>(M_mats * ne * rank);
    for (std::size_t ch = 0; ch < n_ch; ++ch) {
      const std::size_t ns = lay_.active_spin_counts[ch];
      const std::size_t s0 = lay_.active_spin_offsets[ch];
      const std::size_t m1 = k_tot * ne;
      const std::size_t mr = k_tot * rank;
      const std::size_t m1_act = K_det * ne;
      const std::size_t mr_act = K_det * rank;

      const auto& olr_ref = lay_.orbital_lr[ch];
      if (fast_env_lr) {
        olr_lin[ch] = make_device_arena_matrix<T>(arena, B_c * ns, mr_act);
        if (iso_lr) {
          envr_saved[ch] = make_device_arena_matrix<T>(arena, B_c * ns, mr_act);
          if (use_env_coord && rank > 0) envr_coord[ch] = arena.alloc<T>(B_c * ns * 3 * mr_act);
        }
        DeviceArenaScope lr_tmp(arena);
        DeviceMatrixView<T> a_ch = make_device_arena_matrix<T>(arena, B_c * ns, d_a);
        fir_slater::gather_spin_rows_kernel<T>
            <<<static_cast<unsigned int>((a_ch.size() + 255) / 256), 256, 0, ctx.stream()>>>(
                B_c, ne, ns, s0, d_a, a_cur.data(), a_ch.data());
        FERMINET_CUDA_LAUNCH_CHECK();
        blas::gemm<T>(ctx, a_ch,
                      ConstDeviceMatrixView<T>(P + olr_ref.off_w + k_start * rank, d_a, mr_act, mr),
                      olr_lin[ch]);
        fir_nbr::launch_fir_iso_env_plr_primal<T>(
            ctx, B_c, ne, s0, lay_.env_lr_spec, ch, k_tot, k_start, K_det, rank, mr_act,
            cfg_.envelope_cutoff, P, d_r_ae, olr_lin[ch].data(),
            envr_saved[ch].empty() ? nullptr : envr_saved[ch].data(), plr,
            envr_coord[ch] ? ConstDeviceJetView<T>(rae_loc_5p) : ConstDeviceJetView<T>{},
            envr_coord[ch]);
      } else {
        olr_lin[ch] = make_device_arena_matrix<T>(arena, B_c * ns, mr);
        DeviceArenaScope lr_tmp(arena);
        DeviceMatrixView<T> a_ch = make_device_arena_matrix<T>(arena, B_c * ns, d_a);
        fir_slater::gather_spin_rows_kernel<T>
            <<<static_cast<unsigned int>((a_ch.size() + 255) / 256), 256, 0, ctx.stream()>>>(
                B_c, ne, ns, s0, d_a, a_cur.data(), a_ch.data());
        FERMINET_CUDA_LAUNCH_CHECK();
        blas::gemm<T>(ctx, a_ch, ConstDeviceMatrixView<T>(P + olr_ref.off_w, d_a, mr), olr_lin[ch]);
        DeviceMatrixView<T> envr = make_device_arena_matrix<T>(arena, B_c * ns, mr);
        fir_nbr::eval_fir_envelope_primal<T>(ctx, arena, B_c, ne, s0, lay_.env_lr_spec, ch,
                                             cfg_.envelope_cutoff, P, d_ae, d_r_ae, envr);
        fir_slater::scatter_orb_env_slice_kernel<T>
            <<<static_cast<unsigned int>((B_c * ns * mr + 255) / 256), 256, 0, ctx.stream()>>>(
                B_c, ne, ns, s0, k_tot, k_start, K_det, rank, olr_lin[ch].data(), nullptr,
                envr.data(), nullptr, plr);
        FERMINET_CUDA_LAUNCH_CHECK();
      }

      const auto& o1_ref = lay_.orbital_1e[ch];
      if (fast_env_1e) {
        o1_pre_env[ch] = make_device_arena_matrix<T>(arena, B_c * ns, m1_act);
        if (iso_1e) {
          env1_saved[ch] = make_device_arena_matrix<T>(arena, B_c * ns, m1_act);
          if (use_env_coord) env1_coord[ch] = arena.alloc<T>(B_c * ns * 3 * m1_act);
        }
        DeviceArenaScope e1_tmp(arena);
        DeviceMatrixView<T> g_ch = make_device_arena_matrix<T>(arena, B_c * ns, d_g);
        fir_slater::gather_spin_rows_kernel<T>
            <<<static_cast<unsigned int>((g_ch.size() + 255) / 256), 256, 0, ctx.stream()>>>(
                B_c, ne, ns, s0, d_g, g_final.data(), g_ch.data());
        FERMINET_CUDA_LAUNCH_CHECK();
        blas::gemm<T>(ctx, g_ch,
                      ConstDeviceMatrixView<T>(P + o1_ref.off_w + k_start * ne, d_g, m1_act, m1),
                      o1_pre_env[ch]);
        fir_nbr::launch_fir_iso_env_1e_and_lowrank_A_primal<T>(
            ctx, B_c, ne, s0, lay_.env_1e_spec, ch, k_tot, k_start, K_det, rank, m1_act,
            cfg_.envelope_cutoff, P, o1_ref.has_bias ? (P + o1_ref.off_b) : nullptr, d_r_ae,
            o1_pre_env[ch].data(), plr, v_act, o1_pre_env[ch].data(),
            env1_saved[ch].empty() ? nullptr : env1_saved[ch].data(), full_A,
            env1_coord[ch] ? ConstDeviceJetView<T>(rae_loc_5p) : ConstDeviceJetView<T>{},
            env1_coord[ch]);
      } else {
        o1_pre_env[ch] = make_device_arena_matrix<T>(arena, B_c * ns, m1);
        DeviceArenaScope e1_tmp(arena);
        DeviceMatrixView<T> g_ch = make_device_arena_matrix<T>(arena, B_c * ns, d_g);
        fir_slater::gather_spin_rows_kernel<T>
            <<<static_cast<unsigned int>((g_ch.size() + 255) / 256), 256, 0, ctx.stream()>>>(
                B_c, ne, ns, s0, d_g, g_final.data(), g_ch.data());
        FERMINET_CUDA_LAUNCH_CHECK();
        blas::gemm<T>(ctx, g_ch, ConstDeviceMatrixView<T>(P + o1_ref.off_w, d_g, m1),
                      o1_pre_env[ch]);
        DeviceMatrixView<T> env1 = make_device_arena_matrix<T>(arena, B_c * ns, m1);
        fir_nbr::eval_fir_envelope_primal<T>(ctx, arena, B_c, ne, s0, lay_.env_1e_spec, ch,
                                             cfg_.envelope_cutoff, P, d_ae, d_r_ae, env1);
        fir_slater::scatter_orb_env_slice_kernel<T>
            <<<static_cast<unsigned int>((B_c * ns * m1 + 255) / 256), 256, 0, ctx.stream()>>>(
                B_c, ne, ns, s0, k_tot, k_start, K_det, ne, o1_pre_env[ch].data(),
                o1_ref.has_bias ? (P + o1_ref.off_b) : nullptr, env1.data(), o1_pre_env[ch].data(),
                full_A);
        FERMINET_CUDA_LAUNCH_CHECK();
      }
    }

    if (!fast_env_1e) {
      fir_slater::assemble_lowrank_A_kernel<T>
          <<<static_cast<unsigned int>((M_mats * ne * ne + 255) / 256), 256, 0, ctx.stream()>>>(
              B_c, K_det, ne, rank, plr, v_act, full_A);
      FERMINET_CUDA_LAUNCH_CHECK();
    }

    double* signs_k = arena.alloc<double>(M_mats);
    double* logdets_k = arena.alloc<double>(M_mats);
    double* det_weights = arena.alloc<double>(M_mats);
    fir_slater::launch_fir_slogdet_invT_inplace<T>(ctx, arena, M_mats, ne, full_A, signs_k,
                                                   logdets_k);

    const auto jp = detail::GpuJastrowParams::from_spec(lay_.jas_spec);
    T* j_simple = (jp.enabled && ne >= 2) ? arena.alloc_zero<T>(B_c, ctx.stream()) : nullptr;
    if (j_simple != nullptr) {
      detail::cuda_eval_jastrow_jet_accum_batch<T>(ctx, B_c, jp, P, d_R_c, d_metric_c, j_simple,
                                                   d_grad_c, nullptr);
    }
    T* j_neural = lay_.nj.enabled ? arena.alloc<T>(B_c) : nullptr;
    if (j_neural != nullptr) {
      fir_jas::launch_fir_nj_fixed_cap<T>(ctx, arena, g, cfg_, lay_, P, d_R_c, d_spins_.data(),
                                          d_metric_c, pair_f_jas_u, pair_d1_jas_u, g_final,
                                          j_neural, true, dg_cur, d_grad_c);
    }
    T* j_reg = lay_.reg.enabled ? arena.alloc<T>(B_c) : nullptr;
    if (j_reg != nullptr) {
      fir_jas::launch_fir_reg_jastrow_primal_or_val_grad<T>(
          ctx, arena, B_c, ne, cfg_, lay_, P, d_spins_.data(), g_final, a_cur, j_reg, true, dg_cur,
          da_cur);
    }

    fir_slater::combine_logsumexp_primal_kernel<T>
        <<<static_cast<unsigned int>((B_c + 255) / 256), 256, 0, ctx.stream()>>>(
            B_c, K_det, s_scale, signs_k, logdets_k, j_simple, j_neural, j_reg, d_sign_c,
            d_log_abs_c, det_weights);
    FERMINET_CUDA_LAUNCH_CHECK();

    T* dP = (rank > 0) ? arena.alloc<T>(M_mats * ne * rank) : nullptr;
    if (rank > 0) {
      fir_slater::launch_fir_lowrank_dP_from_invT<T>(ctx, B_c, K_det, ne, rank, full_A, det_weights,
                                                     nullptr, v_act, dP);
    }

    for (std::size_t ch = 0; ch < n_ch; ++ch) {
      const std::size_t ns = lay_.active_spin_counts[ch];
      const std::size_t s0 = lay_.active_spin_offsets[ch];
      const std::size_t m1 = k_tot * ne;
      const std::size_t mr = k_tot * rank;
      const std::size_t m1_act = K_det * ne;
      const std::size_t mr_act = K_det * rank;

      {
        DeviceArenaScope e1_bwd(arena);
        DeviceMatrixView<T> dg_ch = make_device_arena_matrix<T>(arena, B_c * ns, d_g);
        if (fast_env_1e) {
          DeviceMatrixView<T> dX1 = env1_saved[ch].empty()
                                        ? make_device_arena_matrix<T>(arena, B_c * ns, m1_act)
                                        : env1_saved[ch];
          fir_nbr::launch_fir_iso_env_coord_vjp_from_dM<T>(
              ctx, B_c, ne, s0, lay_.env_1e_spec, ch, K_det, ne, k_start * ne, m1,
              cfg_.envelope_cutoff, P, rae_loc_5p, o1_pre_env[ch].data(),
              env1_saved[ch].empty() ? nullptr : env1_saved[ch].data(), full_A, det_weights,
              dX1.data(), d_grad_c, env1_coord[ch]);
          blas::gemm<T>(ctx, dX1,
                        ConstDeviceMatrixView<T>(P + lay_.orbital_1e[ch].off_w + k_start * ne, d_g,
                                                 m1_act, m1),
                        dg_ch, T(1), T(0), blas::Transpose::kNoTrans, blas::Transpose::kTrans);
        } else {
          DeviceMatrixView<T> dY1 = make_device_arena_matrix<T>(arena, B_c * ns, m1);
          DeviceMatrixView<T> dX1 = make_device_arena_matrix<T>(arena, B_c * ns, m1);
          fir_slater::launch_fir_gather_dorb_from_invT<T>(
              ctx, B_c, ne, ns, s0, k_tot, k_start, K_det, ne, full_A, det_weights, nullptr,
              dY1.data());
          fir_nbr::eval_fir_envelope_coord_vjp<T>(ctx, arena, B_c, ne, s0, lay_.env_1e_spec, ch,
                                                  cfg_.envelope_cutoff, P, ae_loc_5p, rae_loc_5p,
                                                  o1_pre_env[ch].data(), dY1.data(), dX1.data(),
                                                  d_grad_c);
          blas::gemm<T>(ctx, dX1, ConstDeviceMatrixView<T>(P + lay_.orbital_1e[ch].off_w, d_g, m1),
                        dg_ch, T(1), T(0), blas::Transpose::kNoTrans, blas::Transpose::kTrans);
        }
        fir_slater::scatter_add_spin_rows_kernel<T>
            <<<static_cast<unsigned int>((dg_ch.size() + 255) / 256), 256, 0, ctx.stream()>>>(
                B_c, ne, ns, s0, d_g, dg_ch.data(), dg_cur.data());
        FERMINET_CUDA_LAUNCH_CHECK();
      }

      if (rank > 0) {
        DeviceArenaScope lr_bwd(arena);
        DeviceMatrixView<T> da_ch = make_device_arena_matrix<T>(arena, B_c * ns, d_a);
        if (fast_env_lr) {
          DeviceMatrixView<T> dXr = envr_saved[ch].empty()
                                        ? make_device_arena_matrix<T>(arena, B_c * ns, mr_act)
                                        : envr_saved[ch];
          fir_nbr::launch_fir_iso_env_coord_vjp_from_dM<T>(
              ctx, B_c, ne, s0, lay_.env_lr_spec, ch, K_det, rank, k_start * rank, mr,
              cfg_.envelope_cutoff, P, rae_loc_5p, olr_lin[ch].data(),
              envr_saved[ch].empty() ? nullptr : envr_saved[ch].data(), dP, nullptr, dXr.data(),
              d_grad_c, envr_coord[ch]);
          blas::gemm<T>(ctx, dXr,
                        ConstDeviceMatrixView<T>(P + lay_.orbital_lr[ch].off_w + k_start * rank,
                                                 d_a, mr_act, mr),
                        da_ch, T(1), T(0), blas::Transpose::kNoTrans, blas::Transpose::kTrans);
        } else {
          DeviceMatrixView<T> dYr = make_device_arena_matrix<T>(arena, B_c * ns, mr);
          DeviceMatrixView<T> dXr = make_device_arena_matrix<T>(arena, B_c * ns, mr);
          fir_slater::launch_fir_gather_dorb_from_invT<T>(
              ctx, B_c, ne, ns, s0, k_tot, k_start, K_det, rank, dP, nullptr, nullptr, dYr.data());
          fir_nbr::eval_fir_envelope_coord_vjp<T>(ctx, arena, B_c, ne, s0, lay_.env_lr_spec, ch,
                                                  cfg_.envelope_cutoff, P, ae_loc_5p, rae_loc_5p,
                                                  olr_lin[ch].data(), dYr.data(), dXr.data(),
                                                  d_grad_c);
          blas::gemm<T>(ctx, dXr, ConstDeviceMatrixView<T>(P + lay_.orbital_lr[ch].off_w, d_a, mr),
                        da_ch, T(1), T(0), blas::Transpose::kNoTrans, blas::Transpose::kTrans);
        }
        fir_slater::scatter_add_spin_rows_kernel<T>
            <<<static_cast<unsigned int>((da_ch.size() + 255) / 256), 256, 0, ctx.stream()>>>(
                B_c, ne, ns, s0, d_a, da_ch.data(), da_cur.data());
        FERMINET_CUDA_LAUNCH_CHECK();
      }
    }
  }

  // Reverse-mode Backbone Coordinate VJP
  T* dB_u_all = (rc.ee_upair > 0) ? arena.alloc<T>(B_c * rc.ee_upair * B_stride) : nullptr;
  T* dc_u = (rc.ee_upair > 0) ? arena.alloc<T>(B_c * rc.ee_upair) : nullptr;
  if (rc.ee_upair > 0) {
    FERMINET_CUDA_CHECK(
        cudaMemsetAsync(dB_u_all, 0, B_c * rc.ee_upair * B_stride * sizeof(T), ctx.stream()));
    FERMINET_CUDA_CHECK(cudaMemsetAsync(dc_u, 0, B_c * rc.ee_upair * sizeof(T), ctx.stream()));
  }

  DeviceMatrixView<T> dg0 = make_device_arena_matrix<T>(arena, B_c * ne, d_g);
  FERMINET_CUDA_CHECK(cudaMemsetAsync(dg0.data(), 0, dg0.size() * sizeof(T), ctx.stream()));
  DeviceMatrixView<T> dQ_tmp = make_device_arena_matrix<T>(arena, B_c * ne, d_qk);
  DeviceMatrixView<T> dK_tmp = make_device_arena_matrix<T>(arena, B_c * ne, d_qk);
  DeviceMatrixView<T> dV_tmp = make_device_arena_matrix<T>(arena, B_c * ne, d_a);
  DeviceMatrixView<T> da_tmp = make_device_arena_matrix<T>(arena, B_c * ne, d_a);
  DeviceMatrixView<T> dz_a = make_device_arena_matrix<T>(arena, B_c * ne, d_a);
  DeviceMatrixView<T> dg_in = make_device_arena_matrix<T>(arena, B_c * ne, d_g);

  std::size_t rev_d = n_dense;
  for (std::size_t t = L; t-- > 0;) {
    if (rev_d > 0 && lay_.dense_steps[rev_d - 1] == t) {
      --rev_d;
      const auto& da = lay_.dense_attn[rev_d];
      const auto& dm = lay_.dense_mlp[rev_d];

      const T* ns_a = cfg_.use_layer_norm ? (P + lay_.dense_norm_a[rev_d].off) : nullptr;
      detail_fir::launch_fused_rmsnorm_tanh_res_g0_vjp<T>(
          ctx, da_prenorm[rev_d].data(), ns_a, da_cur.data(), dm_tanh[rev_d].data(), nullptr,
          nullptr, nullptr, nullptr, dz_a.data(), da_cur.data(), nullptr, B_c * ne, d_a);
      blas::gemm<T>(ctx, dz_a, ConstDeviceMatrixView<T>(P + dm.w_ga.off_w, d_g, d_a), dg_cur, T(1),
                    T(1), blas::Transpose::kNoTrans, blas::Transpose::kTrans);
      blas::gemm<T>(ctx, dz_a, ConstDeviceMatrixView<T>(P + dm.w_aa.off_w, d_a, d_a), da_cur, T(1),
                    T(1), blas::Transpose::kNoTrans, blas::Transpose::kTrans);

      fir_attn::launch_fir_attn_vjp_fixed_cap<T>(
          ctx, arena, g, H, cfg_.qk_dim, cfg_.heads_dim, B_stride, (1 + rev_d) * H,
          dq_mat[rev_d].data(), dk_mat[rev_d].data(), dv_mat[rev_d].data(), da_cur.data(),
          d_alpha_self[rev_d], d_alpha_edge[rev_d], nullptr, dQ_tmp.data(),
          dK_tmp.data(), dV_tmp.data(), dB_u_all, dc_u, c_val_ee_u);
      if (pack_qk) {
        launch_pack_dqk<T>(ctx, dQ_tmp.data(), dK_tmp.data(), B_c * ne, d_qk, qk_buf.data());
        blas::gemm<T>(ctx, qk_buf, w_qk_dense[rev_d], dg_cur, T(1), T(1),
                      blas::Transpose::kNoTrans, blas::Transpose::kTrans);
      } else {
        blas::gemm<T>(ctx, dQ_tmp, ConstDeviceMatrixView<T>(P + da.q_w.off_w, d_g, d_qk), dg_cur,
                      T(1), T(1), blas::Transpose::kNoTrans, blas::Transpose::kTrans);
        blas::gemm<T>(ctx, dK_tmp, ConstDeviceMatrixView<T>(P + da.k_w.off_w, d_g, d_qk), dg_cur,
                      T(1), T(1), blas::Transpose::kNoTrans, blas::Transpose::kTrans);
      }
      blas::gemm<T>(ctx, dV_tmp, ConstDeviceMatrixView<T>(P + da.v_w.off_w, d_g, d_a), dg_cur,
                    T(1), T(1), blas::Transpose::kNoTrans, blas::Transpose::kTrans);
      blas::gemm<T>(ctx, dQ_tmp, ConstDeviceMatrixView<T>(P + da.q_w_a.off_w, d_a, d_qk), da_cur,
                    T(1), T(1), blas::Transpose::kNoTrans, blas::Transpose::kTrans);
    } else if (t == 0) {
      DeviceMatrixView<T> da_pre = da_cur;
      if (cfg_.use_layer_norm) {
        detail_fir::launch_fused_rmsnorm_tanh_res_g0_vjp<T>(
            ctx, a0_prenorm.data(), P + lay_.norm_a0.off, da_cur.data(), nullptr, nullptr, nullptr,
            nullptr, nullptr, nullptr, da_tmp.data(), nullptr, B_c * ne, d_a);
        da_pre = da_tmp;
      }
      const auto& a0 = lay_.attn_l0;
      fir_attn::launch_fir_attn_vjp_fixed_cap<T>(
          ctx, arena, g, H, cfg_.qk_dim, cfg_.heads_dim, B_stride, 0, q0.data(), k0.data(),
          v0.data(), da_pre.data(), alpha_self0, alpha_edge0, nullptr, dQ_tmp.data(),
          dK_tmp.data(), dV_tmp.data(), dB_u_all, dc_u, c_val_ee_u);
      if (pack_qk) {
        launch_pack_dqk<T>(ctx, dQ_tmp.data(), dK_tmp.data(), B_c * ne, d_qk, qk_buf.data());
        blas::gemm<T>(ctx, qk_buf, w_qk_l0, dg_cur, T(1), T(1), blas::Transpose::kNoTrans,
                      blas::Transpose::kTrans);
      } else {
        blas::gemm<T>(ctx, dQ_tmp, ConstDeviceMatrixView<T>(P + a0.q_w.off_w, d_g, d_qk), dg_cur,
                      T(1), T(1), blas::Transpose::kNoTrans, blas::Transpose::kTrans);
        blas::gemm<T>(ctx, dK_tmp, ConstDeviceMatrixView<T>(P + a0.k_w.off_w, d_g, d_qk), dg_cur,
                      T(1), T(1), blas::Transpose::kNoTrans, blas::Transpose::kTrans);
      }
      blas::gemm<T>(ctx, dV_tmp, ConstDeviceMatrixView<T>(P + a0.v_w.off_w, d_g, d_a), dg_cur,
                    T(1), T(1), blas::Transpose::kNoTrans, blas::Transpose::kTrans);
    }

    const std::size_t n_mlp = lay_.mlp[t].size();
    if (n_mlp == 0) continue;
    DeviceArenaScope mlp_vjp_scope(arena);
    DeviceMatrixView<T> dz = make_device_arena_matrix<T>(arena, B_c * ne, d_g);
    const T* ns_g = cfg_.use_layer_norm ? (P + lay_.norm_g[t].off) : nullptr;
    const T* gs_ptr = (t > 0) ? (P + lay_.g0_scale[t - 1].off) : nullptr;
    detail_fir::launch_fused_rmsnorm_tanh_res_g0_vjp<T>(
        ctx, g_prenorm[t].data(), ns_g, dg_cur.data(), mlp_y[t][n_mlp - 1].data(), nullptr, nullptr,
        gs_ptr, nullptr, dz.data(), dg_in.data(), dg0.data(), B_c * ne, d_g);

    for (std::size_t p = n_mlp; p-- > 0;) {
      const auto& mr = lay_.mlp[t][p];
      if (p == 0) {
        blas::gemm<T>(ctx, dz, ConstDeviceMatrixView<T>(P + mr.off_w, mr.in_dim, mr.out_dim), dg_in,
                      T(1), T(1), blas::Transpose::kNoTrans, blas::Transpose::kTrans);
      } else {
        DeviceMatrixView<T> dx = make_device_arena_matrix<T>(arena, B_c * ne, mr.in_dim);
        blas::gemm<T>(ctx, dz, ConstDeviceMatrixView<T>(P + mr.off_w, mr.in_dim, mr.out_dim), dx,
                      T(1), T(0), blas::Transpose::kNoTrans, blas::Transpose::kTrans);
        detail_fir::launch_tanh_vjp_inplace<T>(ctx, mlp_y[t][p - 1].data(), dx.data(), dx.size());
        dz = dx;
      }
    }
    std::swap(dg_cur, dg_in);
  }

  detail_fir::launch_add_vec_inplace<T>(ctx, dg0.size(), dg_cur.data(), dg0.data());

  // 1e input coordinate VJP
  if (na > 0) {
    if (g.has_en_cutoff) {
      if (rc.en_nbr > 0) {
        fir_nbr::sparse_embed_coord_vjp_fixed_cap_kernel<T>
            <<<static_cast<unsigned int>((B_c * ne * 32 + 127) / 128), 128, 0, ctx.stream()>>>(
                B_c, ne, rc.en_nbr, d_atom, d_g, g.en_nbr_cnt, g.en_nbr_idx, f_en_grad,
                P + lay_.embed.off_w, dg0.data(), d_grad_c);
        FERMINET_CUDA_LAUNCH_CHECK();
      }
    } else {
      DeviceArenaScope df_scope(arena);
      DeviceMatrixView<T> dfeat = make_device_arena_matrix<T>(arena, B_c * ne, d_in);
      blas::gemm<T>(ctx, dg0, ConstDeviceMatrixView<T>(P + lay_.embed.off_w, d_in, d_g), dfeat,
                    T(1), T(0), blas::Transpose::kNoTrans, blas::Transpose::kTrans);
      dense_1e_feat_coord_vjp_kernel<T>
          <<<static_cast<unsigned int>((B_c * ne + 255) / 256), 256, 0, ctx.stream()>>>(
              B_c, ne, na, lay_.feat_spec.cfg.rescale_inputs, lay_.feat_spec.cfg.zora_features,
              d_R_c, d_atoms_.data(), z_ptr, d_metric_c, dfeat.data(), d_grad_c);
      FERMINET_CUDA_LAUNCH_CHECK();
    }
  }

  // Attention Pair RBF + Cutoff coordinate VJP
  if (rc.ee_upair > 0) {
    DeviceArenaScope pv_scope(arena);
    const std::size_t M_up = B_c * rc.ee_upair;
    DeviceMatrixView<T> d_pair_f = make_device_arena_matrix<T>(arena, M_up, fir_math::kPairFeatDim);
    blas::gemm<T>(ctx, ConstDeviceMatrixView<T>(dB_u_all, M_up, B_stride),
                  ConstDeviceMatrixView<T>(pair_w_cat, fir_math::kPairFeatDim, B_stride), d_pair_f,
                  T(1), T(0), blas::Transpose::kNoTrans, blas::Transpose::kTrans);
    T* d_u_sc = arena.alloc<T>(M_up);
    fir_attn::pair_u_scalar_fixed_cap_kernel<T>
        <<<static_cast<unsigned int>((M_up + 255) / 256), 256, 0, ctx.stream()>>>(
            B_c, ne, rc.ee_upair, static_cast<T>(cfg_.ee_cutoff), d_R_c, d_spins_.data(),
            g.ee_edge_cnt, g.ee_upair_ab, d_pair_f.data(), pair_d1_ee_u, dc_u, d_u_sc);
    FERMINET_CUDA_LAUNCH_CHECK();
    fir_attn::accum_ee_pair_coord_grad_fixed_cap_kernel<T>
        <<<static_cast<unsigned int>((B_c * ne + 255) / 256), 256, 0, ctx.stream()>>>(
            B_c, ne, rc.ee_nbr, rc.ee_upair, g.ee_nbr_cnt, g.ee_nbr_idx, g.ee_nbr_to_upair, d_R_c,
            d_metric_c, d_u_sc, d_grad_c);
FERMINET_CUDA_LAUNCH_CHECK();
  }
}

template <typename T>
void GpuFirNodusFormer<T>::eval_val_grad_chunk_exact_csr(CudaContext& ctx,
                                                         DeviceArena& arena,
                                                         std::size_t B_c,
                                                         const T* d_R_c,
                                                         T* d_sign_c,
                                                         T* d_log_abs_c,
                                                         T* d_grad_c,
                                                         const T* d_metric_c) const {
  if (B_c == 0) return;
  if (d_grad_c == nullptr) {
    eval_log_psi_chunk_exact_csr(ctx, arena, B_c, d_R_c, d_sign_c, d_log_abs_c);
    return;
  }

  DeviceArenaScope scope(arena);
  const std::size_t ne = sys_.num_electrons();
  const std::size_t na = sys_.num_atoms();
  const std::size_t D = 3 * ne;
  const std::size_t d_in = lay_.feat_spec.d1_in + 1;
  const std::size_t d_atom = lay_.feat_spec.cfg.zora_features ? 8 : 4;
  const std::size_t d_g = cfg_.embed_dim;
  const std::size_t d_a = lay_.many_body_dim;
  const std::size_t H = cfg_.num_heads;
  const std::size_t d_qk = H * cfg_.qk_dim;
  const std::size_t k_tot = lay_.k_tot;
  const std::size_t K_det = cfg_.determinants;
  const std::size_t s_idx = (this->active_state() < lay_.num_states) ? this->active_state() : 0;
  const std::size_t k_start = s_idx * K_det;
  const double s_scale = (s_idx < cfg_.state_scale.size()) ? cfg_.state_scale[s_idx] : 0.0;
  const std::size_t rank = cfg_.lowrank_rank;
  const std::size_t n_dense = lay_.dense_steps.size();
  const T inv_sqrt_qk = static_cast<T>(1.0 / std::sqrt(static_cast<double>(cfg_.qk_dim)));
  const T* P = d_params_.data();
  const T* z_ptr = d_z_scales_.empty() ? nullptr : d_z_scales_.data();

  FERMINET_CUDA_CHECK(cudaMemsetAsync(d_grad_c, 0, B_c * D * sizeof(T), ctx.stream()));

  const bool need_sep_jas = lay_.nj.enabled && !lay_.share_ee_jastrow_graph;
  const unsigned vg_mode = 2u + (d_metric_c != nullptr ? 1u : 0u);
  const bool probe_wc = (this->walker_bytes_[this->Jet][vg_mode] == 0 && B_c == 1);
  auto g = fir_nbr::build_exact_csr_graphs<T>(
      ctx, arena, B_c, ne, na, ee_nbr_cap_, ee_upair_cap_, en_nbr_cap_, jas_upair_cap_,
      cfg_.ee_cutoff, cfg_.en_cutoff, lay_.effective_jastrow_cutoff, need_sep_jas, d_R_c,
      d_atoms_.data(), probe_wc);

  const bool need_ae_vec = (lay_.env_1e_spec.cfg.kind == net::EnvelopeKind::kDiagonal ||
                            lay_.env_1e_spec.cfg.kind == net::EnvelopeKind::kFull ||
                            lay_.env_lr_spec.cfg.kind == net::EnvelopeKind::kDiagonal ||
                            lay_.env_lr_spec.cfg.kind == net::EnvelopeKind::kFull);
  DeviceJetView<T> ae_loc_5p =
      (na > 0 && need_ae_vec) ? make_device_arena_jet<T>(arena, B_c * ne, 3, na, 3)
                              : DeviceJetView<T>{};
  DeviceJetView<T> rae_loc_5p =
      (na > 0) ? make_device_arena_jet<T>(arena, B_c * ne, 3, na, 1) : DeviceJetView<T>{};
  T* d_ae = (na > 0 && need_ae_vec) ? arena.alloc<T>(B_c * ne * na * 3) : nullptr;
  T* d_r_ae = (na > 0) ? arena.alloc<T>(B_c * ne * na) : nullptr;
  if (na > 0) {
    fir_nbr::build_ae_rae_loc_5p_kernel<T>
        <<<static_cast<unsigned int>((B_c * ne * na + 255) / 256), 256, 0, ctx.stream()>>>(
            B_c, ne, na, d_R_c, d_atoms_.data(), d_metric_c, ae_loc_5p, rae_loc_5p, d_ae, d_r_ae);
    FERMINET_CUDA_LAUNCH_CHECK();
  }

  const std::size_t B_stride = (1 + n_dense) * H;
  T* pair_f_ee_u =
      (g.E_u_alloc > 0) ? arena.alloc<T>(g.E_u_alloc * fir_math::kPairFeatDim) : nullptr;
  T* pair_d1_ee_u =
      (g.E_u_alloc > 0) ? arena.alloc<T>(g.E_u_alloc * fir_math::kNumRbfPerSpin) : nullptr;
  T* c_val_ee_u = (g.E_u_alloc > 0) ? arena.alloc<T>(g.E_u_alloc) : nullptr;
  T* B_u_all = (g.E_u_alloc > 0) ? arena.alloc<T>(g.E_u_alloc * B_stride) : nullptr;
  T* pair_w_cat = (g.E_u_total > 0) ? fir_attn::build_pair_w_cat<T>(ctx, arena, lay_, H, P) : nullptr;
  if (g.E_u_total > 0) {
    fir_nbr::build_active_upair_rbf_csr_kernel<T>
        <<<static_cast<unsigned int>((g.E_u_total * fir_math::kPairFeatDim + 255) / 256), 256, 0,
           ctx.stream()>>>(g.E_u_total, ne, static_cast<T>(cfg_.ee_cutoff), d_R_c, d_spins_.data(),
                           g.ee_upair_w, g.ee_upair_ab, pair_f_ee_u, pair_d1_ee_u, c_val_ee_u);
    FERMINET_CUDA_LAUNCH_CHECK();
    {
      ScopedHighPrecisionMatmul pw_hp(ctx);
      blas::gemm<T>(ctx, ConstDeviceMatrixView<T>(pair_f_ee_u, g.E_u_total, fir_math::kPairFeatDim),
                    ConstDeviceMatrixView<T>(pair_w_cat, fir_math::kPairFeatDim, B_stride),
                    DeviceMatrixView<T>(B_u_all, g.E_u_total, B_stride));
    }
  }

  T* pair_f_jas_u = pair_f_ee_u;
  T* pair_d1_jas_u = pair_d1_ee_u;
  if (need_sep_jas && g.E_jas_u_alloc > 0) {
    pair_f_jas_u = arena.alloc<T>(g.E_jas_u_alloc * fir_math::kPairFeatDim);
    pair_d1_jas_u = arena.alloc<T>(g.E_jas_u_alloc * fir_math::kNumRbfPerSpin);
    if (g.E_jas_u_total > 0) {
      fir_nbr::build_active_upair_rbf_csr_kernel<T>
          <<<static_cast<unsigned int>((g.E_jas_u_total * fir_math::kPairFeatDim + 255) / 256),
             256, 0, ctx.stream()>>>(g.E_jas_u_total, ne,
                                     static_cast<T>(lay_.effective_jastrow_cutoff), d_R_c,
                                     d_spins_.data(), g.jas_upair_w, g.jas_upair_ab, pair_f_jas_u,
                                     pair_d1_jas_u, nullptr);
      FERMINET_CUDA_LAUNCH_CHECK();
    }
  }

  T* f_en_grad =
      (g.has_en_cutoff && g.E_en_alloc > 0) ? arena.alloc<T>(g.E_en_alloc * 3 * d_atom) : nullptr;
  DeviceMatrixView<T> g0 = make_device_arena_matrix<T>(arena, B_c * ne, d_g);
  {
    DeviceArenaScope emb_scope(arena);
    if (g.has_en_cutoff) {
      T* f_en_val = (g.E_en_alloc > 0) ? arena.alloc<T>(g.E_en_alloc * d_atom) : nullptr;
      if (g.E_en_total > 0) {
        fir_nbr::eval_en_feat_csr_kernel<T>
            <<<static_cast<unsigned int>((g.E_en_total + 255) / 256), 256, 0, ctx.stream()>>>(
                g.E_en_total, lay_.feat_spec.cfg.rescale_inputs, lay_.feat_spec.cfg.zora_features,
                static_cast<T>(cfg_.en_cutoff), d_R_c, d_atoms_.data(), z_ptr, d_metric_c,
                g.en_edge_bi, g.en_col_idx, f_en_val, f_en_grad, nullptr);
        FERMINET_CUDA_LAUNCH_CHECK();
      }
      fir_nbr::sparse_embed_primal_csr_kernel<T>
          <<<static_cast<unsigned int>((B_c * ne * d_g + 255) / 256), 256, 0, ctx.stream()>>>(
              B_c, ne, d_atom, lay_.feat_spec.d1_in, d_g, d_spins_.data(), g.en_row_ptr,
              g.en_col_idx, f_en_val, P + lay_.embed.off_w, g0.data());
      FERMINET_CUDA_LAUNCH_CHECK();
    } else {
      DeviceMatrixView<T> feat = make_device_arena_matrix<T>(arena, B_c * ne, d_in);
      fir_nbr::build_dense_1e_feat_primal_kernel<T>
          <<<static_cast<unsigned int>((B_c * ne + 255) / 256), 256, 0, ctx.stream()>>>(
              B_c, ne, na, lay_.feat_spec.cfg.rescale_inputs, lay_.feat_spec.cfg.zora_features,
              d_R_c, d_atoms_.data(), d_spins_.data(), z_ptr, feat.data());
      FERMINET_CUDA_LAUNCH_CHECK();
      blas::gemm<T>(ctx, feat, ConstDeviceMatrixView<T>(P + lay_.embed.off_w, d_in, d_g), g0);
    }
  }

  const std::size_t L = cfg_.num_layers;
  std::vector<std::vector<DeviceMatrixView<T>>> mlp_y(L);
  std::vector<DeviceMatrixView<T>> g_prenorm(L), g_post(L);
  const bool pack_qk = (d_qk > 0 && d_qk < 64);
  DeviceMatrixView<T> qk_buf =
      pack_qk ? make_device_arena_matrix<T>(arena, B_c * ne, 2 * d_qk) : DeviceMatrixView<T>{};
  ConstDeviceMatrixView<T> w_qk_l0{};
  std::vector<ConstDeviceMatrixView<T>> w_qk_dense(n_dense);

  DeviceMatrixView<T> q0 = make_device_arena_matrix<T>(arena, B_c * ne, d_qk);
  DeviceMatrixView<T> k0 = make_device_arena_matrix<T>(arena, B_c * ne, d_qk);
  DeviceMatrixView<T> v0 = make_device_arena_matrix<T>(arena, B_c * ne, d_a);
  T* alpha_self0 = arena.alloc<T>(B_c * ne * H);
  T* alpha_edge0 = (g.E_dir_alloc > 0) ? arena.alloc<T>(g.E_dir_alloc * H) : nullptr;
  DeviceMatrixView<T> a0_prenorm = make_device_arena_matrix<T>(arena, B_c * ne, d_a);

  std::vector<DeviceMatrixView<T>> dq_mat(n_dense), dk_mat(n_dense), dv_mat(n_dense);
  std::vector<T*> d_alpha_self(n_dense, nullptr), d_alpha_edge(n_dense, nullptr);
  std::vector<DeviceMatrixView<T>> dm_tanh(n_dense), da_prenorm(n_dense);

  DeviceMatrixView<T> a_cur = make_device_arena_matrix<T>(arena, B_c * ne, d_a);
  DeviceMatrixView<T> tmp_a = make_device_arena_matrix<T>(arena, B_c * ne, d_a);

  std::size_t d_idx = 0;
  for (std::size_t t = 0; t < L; ++t) {
    DeviceMatrixView<T> g_in = (t == 0) ? g0 : g_post[t - 1];
    const std::size_t n_mlp = lay_.mlp[t].size();
    mlp_y[t].resize(n_mlp);
    g_prenorm[t] = make_device_arena_matrix<T>(arena, B_c * ne, d_g);
    g_post[t] = cfg_.use_layer_norm ? make_device_arena_matrix<T>(arena, B_c * ne, d_g) : g_prenorm[t];

    if (n_mlp == 0) {
      FERMINET_CUDA_CHECK(cudaMemcpyAsync(g_post[t].data(), g_in.data(), g_in.size() * sizeof(T),
                                          cudaMemcpyDeviceToDevice, ctx.stream()));
    } else {
      DeviceMatrixView<T> z = g_in;
      for (std::size_t p = 0; p < n_mlp; ++p) {
        const auto& mr = lay_.mlp[t][p];
        mlp_y[t][p] = make_device_arena_matrix<T>(arena, B_c * ne, mr.out_dim);
        blas::gemm<T>(ctx, z, ConstDeviceMatrixView<T>(P + mr.off_w, mr.in_dim, mr.out_dim),
                      mlp_y[t][p]);
        if (p + 1 < n_mlp) {
          detail_fir::launch_tanh_add_bias<T>(ctx, B_c * ne, mr.out_dim, P + mr.off_b, mlp_y[t][p].data());
          z = mlp_y[t][p];
        } else {
          const T* gs_ptr = (t > 0) ? (P + lay_.g0_scale[t - 1].off) : nullptr;
          const T* ns_ptr = cfg_.use_layer_norm ? (P + lay_.norm_g[t].off) : nullptr;
          detail_fir::launch_fused_tanh_res_g0_rmsnorm_primal<T>(
              ctx, g_in.data(), mlp_y[t][p].data(), P + mr.off_b, g0.data(), gs_ptr, ns_ptr,
              mlp_y[t][p].data(), g_prenorm[t].data(), g_post[t].data(), B_c * ne, d_g);
        }
      }
    }

    if (t == 0) {
      const auto& a0 = lay_.attn_l0;
      if (pack_qk) {
        w_qk_l0 = detail_fir::pack_w_qk<T>(ctx, arena, P + a0.q_w.off_w, P + a0.k_w.off_w, d_g, d_qk);
        blas::gemm<T>(ctx, g_post[0], w_qk_l0, qk_buf);
        detail_fir::launch_split_qk<T>(ctx, qk_buf.data(), B_c * ne, d_qk, inv_sqrt_qk, q0.data(), k0.data());
      } else {
        blas::gemm<T>(ctx, g_post[0], ConstDeviceMatrixView<T>(P + a0.q_w.off_w, d_g, d_qk), q0,
                      inv_sqrt_qk, T(0));
        blas::gemm<T>(ctx, g_post[0], ConstDeviceMatrixView<T>(P + a0.k_w.off_w, d_g, d_qk), k0);
      }
      blas::gemm<T>(ctx, g_post[0], ConstDeviceMatrixView<T>(P + a0.v_w.off_w, d_g, d_a), v0);
      fir_attn::launch_fir_attn_primal_csr<T>(
          ctx, g, H, cfg_.qk_dim, cfg_.heads_dim, B_stride, 0, false, q0.data(), k0.data(),
          v0.data(), B_u_all, c_val_ee_u, a0_prenorm.data(), alpha_self0, alpha_edge0, nullptr);
      if (cfg_.use_layer_norm) {
        detail_fir::launch_rmsnorm_primal<T>(ctx, a0_prenorm.data(), P + lay_.norm_a0.off, a_cur.data(),
                                 B_c * ne, d_a);
      } else {
        FERMINET_CUDA_CHECK(cudaMemcpyAsync(a_cur.data(), a0_prenorm.data(),
                                            a_cur.size() * sizeof(T), cudaMemcpyDeviceToDevice,
                                            ctx.stream()));
      }
    } else if (d_idx < n_dense && lay_.dense_steps[d_idx] == t) {
      const auto& da = lay_.dense_attn[d_idx];
      dq_mat[d_idx] = make_device_arena_matrix<T>(arena, B_c * ne, d_qk);
      dk_mat[d_idx] = make_device_arena_matrix<T>(arena, B_c * ne, d_qk);
      dv_mat[d_idx] = make_device_arena_matrix<T>(arena, B_c * ne, d_a);
      d_alpha_self[d_idx] = arena.alloc<T>(B_c * ne * H);
      d_alpha_edge[d_idx] = (g.E_dir_alloc > 0) ? arena.alloc<T>(g.E_dir_alloc * H) : nullptr;
      dm_tanh[d_idx] = make_device_arena_matrix<T>(arena, B_c * ne, d_a);
      da_prenorm[d_idx] = make_device_arena_matrix<T>(arena, B_c * ne, d_a);

      if (pack_qk) {
        w_qk_dense[d_idx] = detail_fir::pack_w_qk<T>(ctx, arena, P + da.q_w.off_w, P + da.k_w.off_w, d_g, d_qk);
        blas::gemm<T>(ctx, g_post[t], w_qk_dense[d_idx], qk_buf);
        detail_fir::launch_split_qk<T>(ctx, qk_buf.data(), B_c * ne, d_qk, inv_sqrt_qk, dq_mat[d_idx].data(),
                           dk_mat[d_idx].data());
      } else {
        blas::gemm<T>(ctx, g_post[t], ConstDeviceMatrixView<T>(P + da.q_w.off_w, d_g, d_qk),
                      dq_mat[d_idx], inv_sqrt_qk, T(0));
        blas::gemm<T>(ctx, g_post[t], ConstDeviceMatrixView<T>(P + da.k_w.off_w, d_g, d_qk),
                      dk_mat[d_idx]);
      }
      blas::gemm<T>(ctx, a_cur, ConstDeviceMatrixView<T>(P + da.q_w_a.off_w, d_a, d_qk),
                    dq_mat[d_idx], inv_sqrt_qk, T(1));
      blas::gemm<T>(ctx, g_post[t], ConstDeviceMatrixView<T>(P + da.v_w.off_w, d_g, d_a),
                    dv_mat[d_idx]);
      fir_attn::launch_fir_attn_primal_csr<T>(
          ctx, g, H, cfg_.qk_dim, cfg_.heads_dim, B_stride, (1 + d_idx) * H, true,
          dq_mat[d_idx].data(), dk_mat[d_idx].data(), dv_mat[d_idx].data(), B_u_all, c_val_ee_u,
          a_cur.data(), d_alpha_self[d_idx], d_alpha_edge[d_idx], nullptr);

      const auto& dm = lay_.dense_mlp[d_idx];
      blas::gemm<T>(ctx, g_post[t], ConstDeviceMatrixView<T>(P + dm.w_ga.off_w, d_g, d_a), tmp_a);
      blas::gemm<T>(ctx, a_cur, ConstDeviceMatrixView<T>(P + dm.w_aa.off_w, d_a, d_a), tmp_a, T(1),
                    T(1));
      const T* ns_a = cfg_.use_layer_norm ? (P + lay_.dense_norm_a[d_idx].off) : nullptr;
      detail_fir::launch_fused_tanh_res_g0_rmsnorm_primal<T>(
          ctx, a_cur.data(), tmp_a.data(), P + dm.off_b_a, nullptr, nullptr, ns_a,
          dm_tanh[d_idx].data(), da_prenorm[d_idx].data(), a_cur.data(), B_c * ne, d_a);
      ++d_idx;
    }
  }
  DeviceMatrixView<T> g_final = g_post[L - 1];

  const std::size_t n_ch = lay_.active_spin_counts.size();
  const std::size_t M_mats = B_c * K_det;
  DeviceMatrixView<T> dg_cur = make_device_arena_matrix<T>(arena, B_c * ne, d_g);
  DeviceMatrixView<T> da_cur = make_device_arena_matrix<T>(arena, B_c * ne, d_a);
  FERMINET_CUDA_CHECK(cudaMemsetAsync(dg_cur.data(), 0, dg_cur.size() * sizeof(T), ctx.stream()));
  FERMINET_CUDA_CHECK(cudaMemsetAsync(da_cur.data(), 0, da_cur.size() * sizeof(T), ctx.stream()));

  {
    ScopedHighPrecisionMatmul hp_guard(ctx);
    DeviceArenaScope sl_scope(arena);
    std::vector<DeviceMatrixView<T>> o1_pre_env(n_ch), olr_lin(n_ch);
    std::vector<DeviceMatrixView<T>> env1_saved(n_ch), envr_saved(n_ch);
    std::vector<T*> env1_coord(n_ch, nullptr), envr_coord(n_ch, nullptr);
    const bool iso_lr = (lay_.env_lr_spec.cfg.kind == net::EnvelopeKind::kIsotropic);
    const bool iso_1e = (lay_.env_1e_spec.cfg.kind == net::EnvelopeKind::kIsotropic);
    const bool fast_env_lr = (iso_lr || lay_.env_lr_spec.cfg.kind == net::EnvelopeKind::kNull);
    const bool fast_env_1e = (iso_1e || lay_.env_1e_spec.cfg.kind == net::EnvelopeKind::kNull);
    const std::size_t env_coord_bytes =
        3 * B_c * K_det * ne * ((iso_1e ? ne : 0) + ((iso_lr && rank > 0) ? rank : 0)) * sizeof(T);
    const bool use_env_coord =
        (na > 0) && (env_coord_bytes > 0) && (env_coord_bytes <= (1ULL << 30));
    const T* v_act = P + lay_.off_lowrank_v + k_start * rank * ne;
    T* full_A = arena.alloc<T>(M_mats * ne * ne);
    T* plr = arena.alloc<T>(M_mats * ne * rank);
    for (std::size_t ch = 0; ch < n_ch; ++ch) {
      const std::size_t ns = lay_.active_spin_counts[ch];
      const std::size_t s0 = lay_.active_spin_offsets[ch];
      const std::size_t m1 = k_tot * ne;
      const std::size_t mr = k_tot * rank;
      const std::size_t m1_act = K_det * ne;
      const std::size_t mr_act = K_det * rank;

      const auto& olr_ref = lay_.orbital_lr[ch];
      if (fast_env_lr) {
        olr_lin[ch] = make_device_arena_matrix<T>(arena, B_c * ns, mr_act);
        if (iso_lr) {
          envr_saved[ch] = make_device_arena_matrix<T>(arena, B_c * ns, mr_act);
          if (use_env_coord && rank > 0) envr_coord[ch] = arena.alloc<T>(B_c * ns * 3 * mr_act);
        }
        DeviceArenaScope lr_tmp(arena);
        DeviceMatrixView<T> a_ch = make_device_arena_matrix<T>(arena, B_c * ns, d_a);
        fir_slater::gather_spin_rows_kernel<T>
            <<<static_cast<unsigned int>((a_ch.size() + 255) / 256), 256, 0, ctx.stream()>>>(
                B_c, ne, ns, s0, d_a, a_cur.data(), a_ch.data());
        FERMINET_CUDA_LAUNCH_CHECK();
        blas::gemm<T>(ctx, a_ch,
                      ConstDeviceMatrixView<T>(P + olr_ref.off_w + k_start * rank, d_a, mr_act, mr),
                      olr_lin[ch]);
        fir_nbr::launch_fir_iso_env_plr_primal<T>(
            ctx, B_c, ne, s0, lay_.env_lr_spec, ch, k_tot, k_start, K_det, rank, mr_act,
            cfg_.envelope_cutoff, P, d_r_ae, olr_lin[ch].data(),
            envr_saved[ch].empty() ? nullptr : envr_saved[ch].data(), plr,
            envr_coord[ch] ? ConstDeviceJetView<T>(rae_loc_5p) : ConstDeviceJetView<T>{},
            envr_coord[ch]);
      } else {
        olr_lin[ch] = make_device_arena_matrix<T>(arena, B_c * ns, mr);
        DeviceArenaScope lr_tmp(arena);
        DeviceMatrixView<T> a_ch = make_device_arena_matrix<T>(arena, B_c * ns, d_a);
        fir_slater::gather_spin_rows_kernel<T>
            <<<static_cast<unsigned int>((a_ch.size() + 255) / 256), 256, 0, ctx.stream()>>>(
                B_c, ne, ns, s0, d_a, a_cur.data(), a_ch.data());
        FERMINET_CUDA_LAUNCH_CHECK();
        blas::gemm<T>(ctx, a_ch, ConstDeviceMatrixView<T>(P + olr_ref.off_w, d_a, mr), olr_lin[ch]);
        DeviceMatrixView<T> envr = make_device_arena_matrix<T>(arena, B_c * ns, mr);
        fir_nbr::eval_fir_envelope_primal<T>(ctx, arena, B_c, ne, s0, lay_.env_lr_spec, ch,
                                             cfg_.envelope_cutoff, P, d_ae, d_r_ae, envr);
        fir_slater::scatter_orb_env_slice_kernel<T>
            <<<static_cast<unsigned int>((B_c * ns * mr + 255) / 256), 256, 0, ctx.stream()>>>(
                B_c, ne, ns, s0, k_tot, k_start, K_det, rank, olr_lin[ch].data(), nullptr,
                envr.data(), nullptr, plr);
        FERMINET_CUDA_LAUNCH_CHECK();
      }

      const auto& o1_ref = lay_.orbital_1e[ch];
      if (fast_env_1e) {
        o1_pre_env[ch] = make_device_arena_matrix<T>(arena, B_c * ns, m1_act);
        if (iso_1e) {
          env1_saved[ch] = make_device_arena_matrix<T>(arena, B_c * ns, m1_act);
          if (use_env_coord) env1_coord[ch] = arena.alloc<T>(B_c * ns * 3 * m1_act);
        }
        DeviceArenaScope e1_tmp(arena);
        DeviceMatrixView<T> g_ch = make_device_arena_matrix<T>(arena, B_c * ns, d_g);
        fir_slater::gather_spin_rows_kernel<T>
            <<<static_cast<unsigned int>((g_ch.size() + 255) / 256), 256, 0, ctx.stream()>>>(
                B_c, ne, ns, s0, d_g, g_final.data(), g_ch.data());
        FERMINET_CUDA_LAUNCH_CHECK();
        blas::gemm<T>(ctx, g_ch,
                      ConstDeviceMatrixView<T>(P + o1_ref.off_w + k_start * ne, d_g, m1_act, m1),
                      o1_pre_env[ch]);
        fir_nbr::launch_fir_iso_env_1e_and_lowrank_A_primal<T>(
            ctx, B_c, ne, s0, lay_.env_1e_spec, ch, k_tot, k_start, K_det, rank, m1_act,
            cfg_.envelope_cutoff, P, o1_ref.has_bias ? (P + o1_ref.off_b) : nullptr, d_r_ae,
            o1_pre_env[ch].data(), plr, v_act, o1_pre_env[ch].data(),
            env1_saved[ch].empty() ? nullptr : env1_saved[ch].data(), full_A,
            env1_coord[ch] ? ConstDeviceJetView<T>(rae_loc_5p) : ConstDeviceJetView<T>{},
            env1_coord[ch]);
      } else {
        o1_pre_env[ch] = make_device_arena_matrix<T>(arena, B_c * ns, m1);
        DeviceArenaScope e1_tmp(arena);
        DeviceMatrixView<T> g_ch = make_device_arena_matrix<T>(arena, B_c * ns, d_g);
        fir_slater::gather_spin_rows_kernel<T>
            <<<static_cast<unsigned int>((g_ch.size() + 255) / 256), 256, 0, ctx.stream()>>>(
                B_c, ne, ns, s0, d_g, g_final.data(), g_ch.data());
        FERMINET_CUDA_LAUNCH_CHECK();
        blas::gemm<T>(ctx, g_ch, ConstDeviceMatrixView<T>(P + o1_ref.off_w, d_g, m1),
                      o1_pre_env[ch]);
        DeviceMatrixView<T> env1 = make_device_arena_matrix<T>(arena, B_c * ns, m1);
        fir_nbr::eval_fir_envelope_primal<T>(ctx, arena, B_c, ne, s0, lay_.env_1e_spec, ch,
                                             cfg_.envelope_cutoff, P, d_ae, d_r_ae, env1);
        fir_slater::scatter_orb_env_slice_kernel<T>
            <<<static_cast<unsigned int>((B_c * ns * m1 + 255) / 256), 256, 0, ctx.stream()>>>(
                B_c, ne, ns, s0, k_tot, k_start, K_det, ne, o1_pre_env[ch].data(),
                o1_ref.has_bias ? (P + o1_ref.off_b) : nullptr, env1.data(), o1_pre_env[ch].data(),
                full_A);
        FERMINET_CUDA_LAUNCH_CHECK();
      }
    }

    if (!fast_env_1e) {
      fir_slater::assemble_lowrank_A_kernel<T>
          <<<static_cast<unsigned int>((M_mats * ne * ne + 255) / 256), 256, 0, ctx.stream()>>>(
              B_c, K_det, ne, rank, plr, v_act, full_A);
      FERMINET_CUDA_LAUNCH_CHECK();
    }

    double* signs_k = arena.alloc<double>(M_mats);
    double* logdets_k = arena.alloc<double>(M_mats);
    double* det_weights = arena.alloc<double>(M_mats);
    fir_slater::launch_fir_slogdet_invT_inplace<T>(ctx, arena, M_mats, ne, full_A, signs_k,
                                                   logdets_k);

    const auto jp = detail::GpuJastrowParams::from_spec(lay_.jas_spec);
    T* j_simple = (jp.enabled && ne >= 2) ? arena.alloc_zero<T>(B_c, ctx.stream()) : nullptr;
    if (j_simple != nullptr) {
      detail::cuda_eval_jastrow_jet_accum_batch<T>(ctx, B_c, jp, P, d_R_c, d_metric_c, j_simple,
                                                   d_grad_c, nullptr);
    }
    T* j_neural = lay_.nj.enabled ? arena.alloc<T>(B_c) : nullptr;
    if (j_neural != nullptr) {
      fir_jas::launch_fir_nj_csr<T>(ctx, arena, g, cfg_, lay_, P, d_R_c, d_spins_.data(),
                                    d_metric_c, pair_f_jas_u, pair_d1_jas_u, g_final, j_neural,
                                    true, dg_cur, d_grad_c);
    }
    T* j_reg = lay_.reg.enabled ? arena.alloc<T>(B_c) : nullptr;
    if (j_reg != nullptr) {
      fir_jas::launch_fir_reg_jastrow_primal_or_val_grad<T>(
          ctx, arena, B_c, ne, cfg_, lay_, P, d_spins_.data(), g_final, a_cur, j_reg, true, dg_cur,
          da_cur);
    }

    fir_slater::combine_logsumexp_primal_kernel<T>
        <<<static_cast<unsigned int>((B_c + 255) / 256), 256, 0, ctx.stream()>>>(
            B_c, K_det, s_scale, signs_k, logdets_k, j_simple, j_neural, j_reg, d_sign_c,
            d_log_abs_c, det_weights);
    FERMINET_CUDA_LAUNCH_CHECK();

    T* dP = (rank > 0) ? arena.alloc<T>(M_mats * ne * rank) : nullptr;
    if (rank > 0) {
      fir_slater::launch_fir_lowrank_dP_from_invT<T>(ctx, B_c, K_det, ne, rank, full_A, det_weights,
                                                     nullptr, v_act, dP);
    }

    for (std::size_t ch = 0; ch < n_ch; ++ch) {
      const std::size_t ns = lay_.active_spin_counts[ch];
      const std::size_t s0 = lay_.active_spin_offsets[ch];
      const std::size_t m1 = k_tot * ne;
      const std::size_t mr = k_tot * rank;
      const std::size_t m1_act = K_det * ne;
      const std::size_t mr_act = K_det * rank;

      {
        DeviceArenaScope e1_bwd(arena);
        DeviceMatrixView<T> dg_ch = make_device_arena_matrix<T>(arena, B_c * ns, d_g);
        if (fast_env_1e) {
          DeviceMatrixView<T> dX1 = env1_saved[ch].empty()
                                        ? make_device_arena_matrix<T>(arena, B_c * ns, m1_act)
                                        : env1_saved[ch];
          fir_nbr::launch_fir_iso_env_coord_vjp_from_dM<T>(
              ctx, B_c, ne, s0, lay_.env_1e_spec, ch, K_det, ne, k_start * ne, m1,
              cfg_.envelope_cutoff, P, rae_loc_5p, o1_pre_env[ch].data(),
              env1_saved[ch].empty() ? nullptr : env1_saved[ch].data(), full_A, det_weights,
              dX1.data(), d_grad_c, env1_coord[ch]);
          blas::gemm<T>(ctx, dX1,
                        ConstDeviceMatrixView<T>(P + lay_.orbital_1e[ch].off_w + k_start * ne, d_g,
                                                 m1_act, m1),
                        dg_ch, T(1), T(0), blas::Transpose::kNoTrans, blas::Transpose::kTrans);
        } else {
          DeviceMatrixView<T> dY1 = make_device_arena_matrix<T>(arena, B_c * ns, m1);
          DeviceMatrixView<T> dX1 = make_device_arena_matrix<T>(arena, B_c * ns, m1);
          fir_slater::launch_fir_gather_dorb_from_invT<T>(
              ctx, B_c, ne, ns, s0, k_tot, k_start, K_det, ne, full_A, det_weights, nullptr,
              dY1.data());
          fir_nbr::eval_fir_envelope_coord_vjp<T>(ctx, arena, B_c, ne, s0, lay_.env_1e_spec, ch,
                                                  cfg_.envelope_cutoff, P, ae_loc_5p, rae_loc_5p,
                                                  o1_pre_env[ch].data(), dY1.data(), dX1.data(),
                                                  d_grad_c);
          blas::gemm<T>(ctx, dX1, ConstDeviceMatrixView<T>(P + lay_.orbital_1e[ch].off_w, d_g, m1),
                        dg_ch, T(1), T(0), blas::Transpose::kNoTrans, blas::Transpose::kTrans);
        }
        fir_slater::scatter_add_spin_rows_kernel<T>
            <<<static_cast<unsigned int>((dg_ch.size() + 255) / 256), 256, 0, ctx.stream()>>>(
                B_c, ne, ns, s0, d_g, dg_ch.data(), dg_cur.data());
        FERMINET_CUDA_LAUNCH_CHECK();
      }

      if (rank > 0) {
        DeviceArenaScope lr_bwd(arena);
        DeviceMatrixView<T> da_ch = make_device_arena_matrix<T>(arena, B_c * ns, d_a);
        if (fast_env_lr) {
          DeviceMatrixView<T> dXr = envr_saved[ch].empty()
                                        ? make_device_arena_matrix<T>(arena, B_c * ns, mr_act)
                                        : envr_saved[ch];
          fir_nbr::launch_fir_iso_env_coord_vjp_from_dM<T>(
              ctx, B_c, ne, s0, lay_.env_lr_spec, ch, K_det, rank, k_start * rank, mr,
              cfg_.envelope_cutoff, P, rae_loc_5p, olr_lin[ch].data(),
              envr_saved[ch].empty() ? nullptr : envr_saved[ch].data(), dP, nullptr, dXr.data(),
              d_grad_c, envr_coord[ch]);
          blas::gemm<T>(ctx, dXr,
                        ConstDeviceMatrixView<T>(P + lay_.orbital_lr[ch].off_w + k_start * rank,
                                                 d_a, mr_act, mr),
                        da_ch, T(1), T(0), blas::Transpose::kNoTrans, blas::Transpose::kTrans);
        } else {
          DeviceMatrixView<T> dYr = make_device_arena_matrix<T>(arena, B_c * ns, mr);
          DeviceMatrixView<T> dXr = make_device_arena_matrix<T>(arena, B_c * ns, mr);
          fir_slater::launch_fir_gather_dorb_from_invT<T>(
              ctx, B_c, ne, ns, s0, k_tot, k_start, K_det, rank, dP, nullptr, nullptr, dYr.data());
          fir_nbr::eval_fir_envelope_coord_vjp<T>(ctx, arena, B_c, ne, s0, lay_.env_lr_spec, ch,
                                                  cfg_.envelope_cutoff, P, ae_loc_5p, rae_loc_5p,
                                                  olr_lin[ch].data(), dYr.data(), dXr.data(),
                                                  d_grad_c);
          blas::gemm<T>(ctx, dXr, ConstDeviceMatrixView<T>(P + lay_.orbital_lr[ch].off_w, d_a, mr),
                        da_ch, T(1), T(0), blas::Transpose::kNoTrans, blas::Transpose::kTrans);
        }
        fir_slater::scatter_add_spin_rows_kernel<T>
            <<<static_cast<unsigned int>((da_ch.size() + 255) / 256), 256, 0, ctx.stream()>>>(
                B_c, ne, ns, s0, d_a, da_ch.data(), da_cur.data());
        FERMINET_CUDA_LAUNCH_CHECK();
      }
    }
  }

  T* dB_u_all = (g.E_u_alloc > 0) ? arena.alloc<T>(g.E_u_alloc * B_stride) : nullptr;
  T* dc_u = (g.E_u_alloc > 0) ? arena.alloc<T>(g.E_u_alloc) : nullptr;
  if (g.E_u_total > 0) {
    FERMINET_CUDA_CHECK(
        cudaMemsetAsync(dB_u_all, 0, g.E_u_total * B_stride * sizeof(T), ctx.stream()));
    FERMINET_CUDA_CHECK(cudaMemsetAsync(dc_u, 0, g.E_u_total * sizeof(T), ctx.stream()));
  }

  DeviceMatrixView<T> dg0 = make_device_arena_matrix<T>(arena, B_c * ne, d_g);
  FERMINET_CUDA_CHECK(cudaMemsetAsync(dg0.data(), 0, dg0.size() * sizeof(T), ctx.stream()));
  DeviceMatrixView<T> dQ_tmp = make_device_arena_matrix<T>(arena, B_c * ne, d_qk);
  DeviceMatrixView<T> dK_tmp = make_device_arena_matrix<T>(arena, B_c * ne, d_qk);
  DeviceMatrixView<T> dV_tmp = make_device_arena_matrix<T>(arena, B_c * ne, d_a);
  DeviceMatrixView<T> da_tmp = make_device_arena_matrix<T>(arena, B_c * ne, d_a);
  DeviceMatrixView<T> dz_a = make_device_arena_matrix<T>(arena, B_c * ne, d_a);
  DeviceMatrixView<T> dg_in = make_device_arena_matrix<T>(arena, B_c * ne, d_g);

  std::size_t rev_d = n_dense;
  for (std::size_t t = L; t-- > 0;) {
    if (rev_d > 0 && lay_.dense_steps[rev_d - 1] == t) {
      --rev_d;
      const auto& da = lay_.dense_attn[rev_d];
      const auto& dm = lay_.dense_mlp[rev_d];

      const T* ns_a = cfg_.use_layer_norm ? (P + lay_.dense_norm_a[rev_d].off) : nullptr;
      detail_fir::launch_fused_rmsnorm_tanh_res_g0_vjp<T>(
          ctx, da_prenorm[rev_d].data(), ns_a, da_cur.data(), dm_tanh[rev_d].data(), nullptr,
          nullptr, nullptr, nullptr, dz_a.data(), da_cur.data(), nullptr, B_c * ne, d_a);
      blas::gemm<T>(ctx, dz_a, ConstDeviceMatrixView<T>(P + dm.w_ga.off_w, d_g, d_a), dg_cur, T(1),
                    T(1), blas::Transpose::kNoTrans, blas::Transpose::kTrans);
      blas::gemm<T>(ctx, dz_a, ConstDeviceMatrixView<T>(P + dm.w_aa.off_w, d_a, d_a), da_cur, T(1),
                    T(1), blas::Transpose::kNoTrans, blas::Transpose::kTrans);

      fir_attn::launch_fir_attn_vjp_csr<T>(
          ctx, arena, g, H, cfg_.qk_dim, cfg_.heads_dim, B_stride, (1 + rev_d) * H,
          dq_mat[rev_d].data(), dk_mat[rev_d].data(), dv_mat[rev_d].data(), da_cur.data(),
          d_alpha_self[rev_d], d_alpha_edge[rev_d], nullptr, dQ_tmp.data(),
          dK_tmp.data(), dV_tmp.data(), nullptr, dB_u_all, dc_u, c_val_ee_u);
      if (pack_qk) {
        launch_pack_dqk<T>(ctx, dQ_tmp.data(), dK_tmp.data(), B_c * ne, d_qk, qk_buf.data());
        blas::gemm<T>(ctx, qk_buf, w_qk_dense[rev_d], dg_cur, T(1), T(1),
                      blas::Transpose::kNoTrans, blas::Transpose::kTrans);
      } else {
        blas::gemm<T>(ctx, dQ_tmp, ConstDeviceMatrixView<T>(P + da.q_w.off_w, d_g, d_qk), dg_cur,
                      T(1), T(1), blas::Transpose::kNoTrans, blas::Transpose::kTrans);
        blas::gemm<T>(ctx, dK_tmp, ConstDeviceMatrixView<T>(P + da.k_w.off_w, d_g, d_qk), dg_cur,
                      T(1), T(1), blas::Transpose::kNoTrans, blas::Transpose::kTrans);
      }
      blas::gemm<T>(ctx, dV_tmp, ConstDeviceMatrixView<T>(P + da.v_w.off_w, d_g, d_a), dg_cur,
                    T(1), T(1), blas::Transpose::kNoTrans, blas::Transpose::kTrans);
      blas::gemm<T>(ctx, dQ_tmp, ConstDeviceMatrixView<T>(P + da.q_w_a.off_w, d_a, d_qk), da_cur,
                    T(1), T(1), blas::Transpose::kNoTrans, blas::Transpose::kTrans);
    } else if (t == 0) {
      DeviceMatrixView<T> da_pre = da_cur;
      if (cfg_.use_layer_norm) {
        detail_fir::launch_fused_rmsnorm_tanh_res_g0_vjp<T>(
            ctx, a0_prenorm.data(), P + lay_.norm_a0.off, da_cur.data(), nullptr, nullptr, nullptr,
            nullptr, nullptr, nullptr, da_tmp.data(), nullptr, B_c * ne, d_a);
        da_pre = da_tmp;
      }
      const auto& a0 = lay_.attn_l0;
      fir_attn::launch_fir_attn_vjp_csr<T>(
          ctx, arena, g, H, cfg_.qk_dim, cfg_.heads_dim, B_stride, 0, q0.data(), k0.data(),
          v0.data(), da_pre.data(), alpha_self0, alpha_edge0, nullptr, dQ_tmp.data(),
          dK_tmp.data(), dV_tmp.data(), nullptr, dB_u_all, dc_u, c_val_ee_u);
      if (pack_qk) {
        launch_pack_dqk<T>(ctx, dQ_tmp.data(), dK_tmp.data(), B_c * ne, d_qk, qk_buf.data());
        blas::gemm<T>(ctx, qk_buf, w_qk_l0, dg_cur, T(1), T(1), blas::Transpose::kNoTrans,
                      blas::Transpose::kTrans);
      } else {
        blas::gemm<T>(ctx, dQ_tmp, ConstDeviceMatrixView<T>(P + a0.q_w.off_w, d_g, d_qk), dg_cur,
                      T(1), T(1), blas::Transpose::kNoTrans, blas::Transpose::kTrans);
        blas::gemm<T>(ctx, dK_tmp, ConstDeviceMatrixView<T>(P + a0.k_w.off_w, d_g, d_qk), dg_cur,
                      T(1), T(1), blas::Transpose::kNoTrans, blas::Transpose::kTrans);
      }
      blas::gemm<T>(ctx, dV_tmp, ConstDeviceMatrixView<T>(P + a0.v_w.off_w, d_g, d_a), dg_cur,
                    T(1), T(1), blas::Transpose::kNoTrans, blas::Transpose::kTrans);
    }

    const std::size_t n_mlp = lay_.mlp[t].size();
    if (n_mlp == 0) continue;
    DeviceArenaScope mlp_vjp_scope(arena);
    DeviceMatrixView<T> dz = make_device_arena_matrix<T>(arena, B_c * ne, d_g);
    const T* ns_g = cfg_.use_layer_norm ? (P + lay_.norm_g[t].off) : nullptr;
    const T* gs_ptr = (t > 0) ? (P + lay_.g0_scale[t - 1].off) : nullptr;
    detail_fir::launch_fused_rmsnorm_tanh_res_g0_vjp<T>(
        ctx, g_prenorm[t].data(), ns_g, dg_cur.data(), mlp_y[t][n_mlp - 1].data(), nullptr, nullptr,
        gs_ptr, nullptr, dz.data(), dg_in.data(), dg0.data(), B_c * ne, d_g);

    for (std::size_t p = n_mlp; p-- > 0;) {
      const auto& mr = lay_.mlp[t][p];
      if (p == 0) {
        blas::gemm<T>(ctx, dz, ConstDeviceMatrixView<T>(P + mr.off_w, mr.in_dim, mr.out_dim), dg_in,
                      T(1), T(1), blas::Transpose::kNoTrans, blas::Transpose::kTrans);
      } else {
        DeviceMatrixView<T> dx = make_device_arena_matrix<T>(arena, B_c * ne, mr.in_dim);
        blas::gemm<T>(ctx, dz, ConstDeviceMatrixView<T>(P + mr.off_w, mr.in_dim, mr.out_dim), dx,
                      T(1), T(0), blas::Transpose::kNoTrans, blas::Transpose::kTrans);
        detail_fir::launch_tanh_vjp_inplace<T>(ctx, mlp_y[t][p - 1].data(), dx.data(), dx.size());
        dz = dx;
      }
    }
    std::swap(dg_cur, dg_in);
  }

  detail_fir::launch_add_vec_inplace<T>(ctx, dg0.size(), dg_cur.data(), dg0.data());

  if (na > 0) {
    if (g.has_en_cutoff) {
      if (g.E_en_total > 0) {
        fir_nbr::sparse_embed_coord_vjp_csr_kernel<T>
            <<<static_cast<unsigned int>((B_c * ne * 32 + 127) / 128), 128, 0, ctx.stream()>>>(
                B_c, ne, d_atom, d_g, g.en_row_ptr, g.en_col_idx, f_en_grad, P + lay_.embed.off_w,
                dg0.data(), d_grad_c);
        FERMINET_CUDA_LAUNCH_CHECK();
      }
    } else {
      DeviceArenaScope df_scope(arena);
      DeviceMatrixView<T> dfeat = make_device_arena_matrix<T>(arena, B_c * ne, d_in);
      blas::gemm<T>(ctx, dg0, ConstDeviceMatrixView<T>(P + lay_.embed.off_w, d_in, d_g), dfeat,
                    T(1), T(0), blas::Transpose::kNoTrans, blas::Transpose::kTrans);
      dense_1e_feat_coord_vjp_kernel<T>
          <<<static_cast<unsigned int>((B_c * ne + 255) / 256), 256, 0, ctx.stream()>>>(
              B_c, ne, na, lay_.feat_spec.cfg.rescale_inputs, lay_.feat_spec.cfg.zora_features,
              d_R_c, d_atoms_.data(), z_ptr, d_metric_c, dfeat.data(), d_grad_c);
      FERMINET_CUDA_LAUNCH_CHECK();
    }
  }

  if (g.E_u_total > 0) {
    DeviceArenaScope pv_scope(arena);
    T* dp_buf = arena.alloc<T>(g.E_u_alloc * fir_math::kPairFeatDim);
    DeviceMatrixView<T> d_pair_f(dp_buf, g.E_u_total, fir_math::kPairFeatDim);
    blas::gemm<T>(ctx, ConstDeviceMatrixView<T>(dB_u_all, g.E_u_total, B_stride),
                  ConstDeviceMatrixView<T>(pair_w_cat, fir_math::kPairFeatDim, B_stride), d_pair_f,
                  T(1), T(0), blas::Transpose::kNoTrans, blas::Transpose::kTrans);
    T* d_u_sc = arena.alloc<T>(g.E_u_alloc);
    fir_attn::pair_u_scalar_csr_kernel<T>
        <<<static_cast<unsigned int>((g.E_u_total + 255) / 256), 256, 0, ctx.stream()>>>(
            g.E_u_total, ne, static_cast<T>(cfg_.ee_cutoff), d_R_c, d_spins_.data(), g.ee_upair_w,
            g.ee_upair_ab, d_pair_f.data(), pair_d1_ee_u, dc_u, d_u_sc);
    FERMINET_CUDA_LAUNCH_CHECK();
    fir_attn::accum_pair_coord_grad_csr_kernel<T>
        <<<static_cast<unsigned int>((B_c * ne + 255) / 256), 256, 0, ctx.stream()>>>(
            B_c, ne, g.ee_row_ptr, g.ee_col_idx, g.ee_edge_to_upair, d_R_c, d_metric_c, d_u_sc,
            d_grad_c);
FERMINET_CUDA_LAUNCH_CHECK();
  }
}

template <typename T>
void GpuFirNodusFormer<T>::eval_val_grad_chunk(CudaContext& ctx,
                                               std::size_t B_c,
                                               const T* d_R_c,
                                               T* d_sign_c,
                                               T* d_log_abs_c,
                                               T* d_grad_c,
                                               const T* d_metric_c) const {
  if (d_grad_c == nullptr) {
    eval_log_psi_chunk(ctx, B_c, d_R_c, d_sign_c, d_log_abs_c);
    return;
  }
  if (B_c == 0) return;

  cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
  FERMINET_CUDA_CHECK(cudaStreamIsCapturing(ctx.stream(), &cap_status));
  if (cap_status != cudaStreamCaptureStatusNone) {
    detail_fir::run_with_capture_safe_caps(this, ee_nbr_cap_, ee_upair_cap_, en_nbr_cap_, jas_upair_cap_,
                               graph_can_overflow_, [&]() {
                                 eval_val_grad_chunk_impl(ctx, ctx.arena(), B_c, d_R_c, d_sign_c,
                                                          d_log_abs_c, d_grad_c, d_metric_c);
                               });
    return;
  }

  if (d_metric_c != nullptr) {
    eval_val_grad_chunk_impl(ctx, ctx.arena(), B_c, d_R_c, d_sign_c, d_log_abs_c, d_grad_c,
                             d_metric_c);
    return;
  }

  const std::size_t s_idx = (this->active_state() < lay_.num_states) ? this->active_state() : 0;
  const double s_scale = (s_idx < cfg_.state_scale.size()) ? cfg_.state_scale[s_idx] : 0.0;
  const MatmulPrecision prec = ctx.matmul_precision();
  const bool key_match = (val_grad_graph_stream_ == ctx.stream() && val_grad_graph_prec_ == prec &&
                          val_grad_graph_bc_ == B_c && val_grad_graph_state_ == s_idx &&
                          val_grad_graph_scale_ == s_scale && val_grad_graph_arena_ != nullptr);

  if (!key_match) {
    const auto vg_bytes = this->walker_bytes_[this->Jet][2];
    const std::size_t vg_reusable =
        val_grad_graph_arena_ ? val_grad_graph_arena_->reusable_bytes() : 0;
    const auto avail = vg_reusable + ctx.free_and_total_vram().first / 3;
    const auto graph_budget =
        this->workspace_budget_ ? std::min(this->workspace_budget_, avail) : avail;
    if (vg_bytes && B_c > graph_budget / vg_bytes) {
      eval_val_grad_chunk_impl(ctx, ctx.arena(), B_c, d_R_c, d_sign_c, d_log_abs_c, d_grad_c,
                               nullptr);
      return;
    }
    // Previous val_grad graphs / arena may still be in flight on another stream: drain before reuse.
    const bool drop_oversized_arena =
        (val_grad_graph_arena_ != nullptr && val_grad_graph_bc_ != B_c &&
         val_grad_graph_arena_->total_capacity_bytes() > (128ULL << 20));
    if (val_grad_graph_bc_ != 0 && val_grad_graph_stream_ != nullptr &&
        (val_grad_graph_stream_ != ctx.stream() || drop_oversized_arena)) {
      FERMINET_CUDA_CHECK(cudaDeviceSynchronize());
    }
    for (int i = 0; i < kNumDirectSlots; ++i) {
      if (val_grad_direct_slots_[i].exec != nullptr) {
        (void)cudaGraphExecDestroy(val_grad_direct_slots_[i].exec);
        val_grad_direct_slots_[i].exec = nullptr;
      }
      val_grad_direct_slots_[i].r_ptr = nullptr;
      val_grad_direct_slots_[i].s_ptr = nullptr;
      val_grad_direct_slots_[i].l_ptr = nullptr;
      val_grad_direct_slots_[i].g_ptr = nullptr;
    }
    if (drop_oversized_arena) val_grad_graph_arena_.reset();
    if (!val_grad_graph_arena_) val_grad_graph_arena_ = std::make_unique<DeviceArena>();
    val_grad_graph_stream_ = ctx.stream();
    val_grad_graph_prec_ = prec;
    val_grad_graph_bc_ = B_c;
    val_grad_graph_state_ = s_idx;
    val_grad_graph_scale_ = s_scale;
    eval_val_grad_chunk_impl(ctx, *val_grad_graph_arena_, B_c, d_R_c, d_sign_c, d_log_abs_c,
                             d_grad_c, nullptr);
    return;
  }

  for (int i = 0; i < kNumDirectSlots - 1; ++i) {
    const auto& slot = val_grad_direct_slots_[i];
    if (slot.exec != nullptr && slot.r_ptr == d_R_c && slot.s_ptr == d_sign_c &&
        slot.l_ptr == d_log_abs_c && slot.g_ptr == d_grad_c) {
      FERMINET_CUDA_CHECK(cudaGraphLaunch(slot.exec, ctx.stream()));
      return;
    }
  }

  for (int i = 0; i < kNumDirectSlots - 1; ++i) {
    auto& slot = val_grad_direct_slots_[i];
    if (slot.exec == nullptr) {
      CudaGraphHandle graph;
      {
        CudaGraphCapture cap(ctx.stream(), cudaStreamCaptureModeThreadLocal);
        eval_val_grad_chunk_impl(ctx, *val_grad_graph_arena_, B_c, d_R_c, d_sign_c, d_log_abs_c,
                                 d_grad_c, nullptr);
        graph = cap.finish();
      }
      slot.exec = graph.instantiate();
      slot.r_ptr = d_R_c;
      slot.s_ptr = d_sign_c;
      slot.l_ptr = d_log_abs_c;
      slot.g_ptr = d_grad_c;
      FERMINET_CUDA_CHECK(cudaGraphLaunch(slot.exec, ctx.stream()));
      return;
    }
  }

  auto& slot = val_grad_direct_slots_[kNumDirectSlots - 1];
  DeviceArenaScope staging_scope(*val_grad_graph_arena_);
  const std::size_t coords = B_c * sys_.coord_dim();
  T* r = val_grad_graph_arena_->template alloc<T>(2 * coords + 2 * B_c);
  T* grad = r + coords;
  T* sign = grad + coords;
  T* log_abs = sign + B_c;
  FERMINET_CUDA_CHECK(cudaMemcpyAsync(r, d_R_c, coords * sizeof(T), cudaMemcpyDeviceToDevice,
                                      ctx.stream()));
  if (slot.r_ptr != r) {
    if (slot.exec != nullptr) {
      (void)cudaGraphExecDestroy(slot.exec);
      slot.exec = nullptr;
    }
    eval_val_grad_chunk_impl(ctx, *val_grad_graph_arena_, B_c, r, sign, log_abs, grad, nullptr);
    slot.r_ptr = r;
  } else {
    if (slot.exec == nullptr) {
      CudaGraphHandle graph;
      {
        CudaGraphCapture cap(ctx.stream(), cudaStreamCaptureModeThreadLocal);
        eval_val_grad_chunk_impl(ctx, *val_grad_graph_arena_, B_c, r, sign, log_abs, grad, nullptr);
        graph = cap.finish();
      }
      slot.exec = graph.instantiate();
    }
    FERMINET_CUDA_CHECK(cudaGraphLaunch(slot.exec, ctx.stream()));
  }
  if (d_sign_c != nullptr) {
    FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_sign_c, sign, B_c * sizeof(T), cudaMemcpyDeviceToDevice,
                                        ctx.stream()));
  }
  if (d_log_abs_c != nullptr) {
    FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_log_abs_c, log_abs, B_c * sizeof(T),
                                        cudaMemcpyDeviceToDevice, ctx.stream()));
  }
  FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_grad_c, grad, coords * sizeof(T), cudaMemcpyDeviceToDevice,
                                      ctx.stream()));
}

template <typename T>
void GpuFirNodusFormer<T>::eval_val_grad_batch(CudaContext& ctx,
                                               std::size_t B,
                                               const T* d_R,
                                               T* d_sign,
                                               T* d_log_abs,
                                               T* d_grad_r,
                                               const T* d_metric_chol_LT) const {
  ctx.bind_device();
  if (B == 0) return;
  if (d_grad_r == nullptr) {
    eval_log_psi_batch(ctx, B, d_R, d_sign, d_log_abs);
    return;
  }
  const std::size_t D = sys_.coord_dim();
  const std::size_t ne = sys_.num_electrons();
  const std::size_t na = sys_.num_atoms();
  const bool need_sep_jas = lay_.nj.enabled && !lay_.share_ee_jastrow_graph;
  const auto rc = detail_fir::ensure_tuned_runtime_caps<T>(
      this, ctx, B, ne, na, ee_nbr_cap_, ee_upair_cap_, en_nbr_cap_, jas_upair_cap_,
      graph_can_overflow_, cfg_.ee_cutoff, cfg_.en_cutoff, lay_.effective_jastrow_cutoff,
      need_sep_jas, d_R, d_atoms_.data());

  const std::size_t coord_cap = this->coordinate_chunk_size();
  const std::size_t base_cap = (coord_cap > 0) ? coord_cap : 256;
  const std::size_t auto_cap =
      std::is_same_v<T, float>
          ? ((ne >= 250) ? 32 : ((ne >= 150) ? 64 : ((ne >= 80) ? 128 : base_cap)))
          : ((ne >= 250) ? 16 : ((ne >= 180) ? 32 : ((ne >= 120) ? 64 : ((ne >= 80) ? 128 : base_cap))));
  std::size_t chunk = std::min(base_cap, auto_cap);
  const unsigned vg_mode = 2u + (d_metric_chol_LT != nullptr ? 1u : 0u);
  const std::size_t vg_bytes = this->walker_bytes_[this->Jet][vg_mode];
  const bool calibrating = (vg_bytes == 0);
  cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
  FERMINET_CUDA_CHECK(cudaStreamIsCapturing(ctx.stream(), &capture));
  if (capture == cudaStreamCaptureStatusNone && tape_.reusable_bytes() > 0) {
    const std::size_t free_v = ctx.free_and_total_vram().first;
    if (free_v < (1536ULL << 20) ||
        (calibrating && tape_.batch == 0 && free_v < (3ULL << 30))) {
      FERMINET_CUDA_CHECK(cudaDeviceSynchronize());
      tape_.release();
    }
  }
  if (!calibrating && capture == cudaStreamCaptureStatusNone) {
    const std::size_t vg_reusable =
        val_grad_graph_arena_ ? val_grad_graph_arena_->reusable_bytes() : 0;
    const std::size_t graph_avail = ctx.free_and_total_vram().first + vg_reusable;
    const std::size_t graph_budget =
        this->workspace_budget_ ? std::min(this->workspace_budget_, graph_avail / 3)
                                : (graph_avail / 3);
    if (chunk * vg_bytes > graph_budget) {
      chunk = std::max<std::size_t>(1, graph_budget / vg_bytes);
    }
  }

  // Batch-level deferred overflow detection: ZERO inter-chunk host syncs!
  const bool check_ovf = (rc.can_overflow && capture == cudaStreamCaptureStatusNone);
  struct ChunkSpan {
    std::size_t b0;
    std::size_t B_c;
  };
  std::vector<ChunkSpan> ovf_chunks;
  if (check_ovf) {
    const std::size_t est = calibrating
                                ? B
                                : std::min<std::size_t>(
                                      B, (B + std::max<std::size_t>(1, chunk) - 1) /
                                                 std::max<std::size_t>(1, chunk) +
                                             4);
    ovf_chunks.reserve(est);
    if (d_chunk_overflow_flags_.size() < B) {
      d_chunk_overflow_flags_.resize(B, false, ctx.stream());
    }
  }

  this->walker_chunks(ctx, B, chunk, this->Jet, vg_mode, [&](std::size_t b0, std::size_t B_c) {
    T* s_c = (d_sign != nullptr) ? (d_sign + b0) : nullptr;
    T* l_c = (d_log_abs != nullptr) ? (d_log_abs + b0) : nullptr;
    T* g_c = d_grad_r + b0 * D;
    const T* m_c = d_metric_chol_LT ? (d_metric_chol_LT + b0 * ne * 9) : nullptr;
    if (capture == cudaStreamCaptureStatusNone &&
        (calibrating || B_c < this->last_chunks_[this->Jet])) {
      DeviceArenaScope tail_scope(ctx.arena());
      eval_val_grad_chunk_impl(ctx, ctx.arena(), B_c, d_R + b0 * D, s_c, l_c, g_c, m_c);
    } else {
      eval_val_grad_chunk(ctx, B_c, d_R + b0 * D, s_c, l_c, g_c, m_c);
    }
    if (check_ovf) {
      const std::size_t ci = ovf_chunks.size();
      ovf_chunks.push_back(ChunkSpan{b0, B_c});
      FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_chunk_overflow_flags_.data() + ci,
                                          d_overflow_flag_.data(), sizeof(int),
                                          cudaMemcpyDeviceToDevice, ctx.stream()));
    }
  });

  if (check_ovf && !ovf_chunks.empty()) {
    const std::size_t n_chk = ovf_chunks.size();
    if (h_chunk_overflow_flags_.size() < n_chk) h_chunk_overflow_flags_.resize(n_chk);
    FERMINET_CUDA_CHECK(cudaMemcpyAsync(h_chunk_overflow_flags_.data(),
                                        d_chunk_overflow_flags_.data(), n_chk * sizeof(int),
                                        cudaMemcpyDeviceToHost, ctx.stream()));
    ctx.synchronize();
    bool any_ovf = false;
    for (std::size_t ci = 0; ci < n_chk; ++ci) {
      if (h_chunk_overflow_flags_[ci] != 0) {
        any_ovf = true;
        ++overflow_fallback_count_;
        const auto& sp = ovf_chunks[ci];
        T* s_c = (d_sign != nullptr) ? (d_sign + sp.b0) : nullptr;
        T* l_c = (d_log_abs != nullptr) ? (d_log_abs + sp.b0) : nullptr;
        T* g_c = d_grad_r + sp.b0 * D;
        const T* m_c = d_metric_chol_LT ? (d_metric_chol_LT + sp.b0 * ne * 9) : nullptr;
        eval_val_grad_chunk_exact_csr(ctx, ctx.arena(), sp.B_c, d_R + sp.b0 * D, s_c, l_c, g_c,
                                      m_c);
      }
    }
    if (any_ovf) {
      const bool has_en = (cfg_.en_cutoff > 0.0 && na > 0);
      if (detail_fir::maybe_expand_runtime_caps(this, ne, na, has_en, need_sep_jas, ee_nbr_cap_, ee_upair_cap_,
                                    en_nbr_cap_, jas_upair_cap_, graph_can_overflow_)) {
        invalidate_graphs(true);
        this->walker_bytes_[this->Forward][0] = 0;
        this->walker_bytes_[this->Jet][2] = 0;
        this->walker_bytes_[this->Jet][3] = 0;
      }
    }
  }
}

// =============================================================================
// 3. Analytical 1-Hop Sparse Forward-Laplacian Jet + JetTape (`eval_jet_*`)
// =============================================================================



#define FIR_INSTANTIATE_EVAL(T) \
  template void GpuFirNodusFormer<T>::eval_log_psi_chunk_impl(CudaContext&, DeviceArena&, std::size_t, const T*, T*, T*) const; \
  template void GpuFirNodusFormer<T>::eval_log_psi_chunk_exact_csr(CudaContext&, DeviceArena&, std::size_t, const T*, T*, T*) const; \
  template void GpuFirNodusFormer<T>::eval_log_psi_chunk(CudaContext&, std::size_t, const T*, T*, T*) const; \
  template void GpuFirNodusFormer<T>::eval_log_psi_batch(CudaContext&, std::size_t, const T*, T*, T*) const; \
  template void GpuFirNodusFormer<T>::eval_val_grad_chunk_impl(CudaContext&, DeviceArena&, std::size_t, const T*, T*, T*, T*, const T*) const; \
  template void GpuFirNodusFormer<T>::eval_val_grad_chunk_exact_csr(CudaContext&, DeviceArena&, std::size_t, const T*, T*, T*, T*, const T*) const; \
  template void GpuFirNodusFormer<T>::eval_val_grad_chunk(CudaContext&, std::size_t, const T*, T*, T*, T*, const T*) const; \
  template void GpuFirNodusFormer<T>::eval_val_grad_batch(CudaContext&, std::size_t, const T*, T*, T*, T*, const T*) const;
FIR_INSTANTIATE_EVAL(float)
FIR_INSTANTIATE_EVAL(double)
#undef FIR_INSTANTIATE_EVAL

}  // namespace ferminet::cuda
