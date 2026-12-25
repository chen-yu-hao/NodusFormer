#include "src/cuda/net_nodusformer_internal.cuh"
#include "src/cuda/net_nodusformer_attn_fast.cuh"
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
__global__ void apply_olr_det_rms_norm_vjp_per_walker_kernel(std::size_t B_c,
                                                             std::size_t d_a,
                                                             std::size_t k_tot,
                                                             std::size_t rank,
                                                             const T* __restrict__ raw_w,
                                                             const double* __restrict__ inv_r_k,
                                                             T* __restrict__ spring_olr_base,
                                                             std::size_t spring_ld) {
  const std::size_t bk = (static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x) / 32;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const std::size_t n = d_a * rank;
  if (bk >= B_c * k_tot || n == 0)
    return;
  const std::size_t b = bk / k_tot;
  const std::size_t k = bk % k_tot;
  const std::size_t mr = k_tot * rank;
  T* g_b = spring_olr_base + b * spring_ld;
  const double inv_r = inv_r_k[k];
  const double s = (0.2 / sqrt(static_cast<double>(d_a))) * inv_r;
  double dot = 0.0;
  for (std::size_t t = static_cast<std::size_t>(lane); t < n; t += 32) {
    const std::size_t i = t / rank;
    const std::size_t r = t % rank;
    const std::size_t idx = i * mr + k * rank + r;
    dot += static_cast<double>(g_b[idx]) * (static_cast<double>(raw_w[idx]) * inv_r);
  }
  constexpr unsigned int kFullMask = 0xffffffffu;
  for (int off = 16; off > 0; off >>= 1) {
    dot += __shfl_xor_sync(kFullMask, dot, off);
  }
  const double c = dot / static_cast<double>(n);
  for (std::size_t t = static_cast<std::size_t>(lane); t < n; t += 32) {
    const std::size_t i = t / rank;
    const std::size_t r = t % rank;
    const std::size_t idx = i * mr + k * rank + r;
    const double u = static_cast<double>(raw_w[idx]) * inv_r;
    g_b[idx] = static_cast<T>(s * (static_cast<double>(g_b[idx]) - c * u));
  }
}

template <typename T>
__global__ void scale_olr_kfac_g_kernel(std::size_t d_a,
                                        std::size_t k_tot,
                                        std::size_t rank,
                                        const double* __restrict__ inv_r_k,
                                        T* __restrict__ g_mat,
                                        std::size_t g_ld) {
  const std::size_t mr = k_tot * rank;
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= mr * mr || d_a == 0 || rank == 0)
    return;
  const std::size_t p = idx / mr;
  const std::size_t q = idx % mr;
  const double target = 0.2 / sqrt(static_cast<double>(d_a));
  const double sc = (target * inv_r_k[p / rank]) * (target * inv_r_k[q / rank]);
  T& val = g_mat[p * g_ld + q];
  val = static_cast<T>(static_cast<double>(val) * sc);
}

template <typename T>
__global__ void scale_lv_kron_kfac_g_kernel(std::size_t k,
                                            std::size_t rank,
                                            std::size_t ne,
                                            const double* __restrict__ inv_r_k,
                                            T* __restrict__ g_mat,
                                            std::size_t g_ld) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= ne * ne || rank == 0)
    return;
  const std::size_t p = idx / ne;
  const std::size_t q = idx % ne;
  const double s = (1.0 / sqrt(static_cast<double>(rank))) * inv_r_k[k];
  T& val = g_mat[p * g_ld + q];
  val = static_cast<T>(static_cast<double>(val) * (s * s));
}

template <typename T>
const T* get_eff_olr_ptr(CudaContext& ctx,
                         DeviceArena& arena,
                         const net::NodusFormerConfig& cfg,
                         const net::NodusFormerWavefunction::Layout& lay,
                         std::size_t ch,
                         const T* P,
                         double** inv_r_out = nullptr) {
  if (inv_r_out)
    *inv_r_out = nullptr;
  if (ch >= lay.orbital_lr.size())
    return nullptr;
  const auto& olr = lay.orbital_lr[ch];
  if (!detail_nf::needs_nf_lr_head_norm(cfg, lay) || lay.many_body_dim == 0)
    return P + olr.off_w;
  const std::size_t d_a = lay.many_body_dim;
  const std::size_t k_tot = lay.k_tot;
  const std::size_t rank = cfg.lowrank_rank;
  const std::size_t cnt = d_a * k_tot * rank;
  T* eff = arena.alloc<T>(cnt);
  double* d_inv_r = inv_r_out ? arena.alloc<double>(k_tot) : nullptr;
  detail_nf::launch_transform_olr_det_rms_norm<T>(ctx, d_a, k_tot, rank, P + olr.off_w, eff, d_inv_r);
  if (inv_r_out)
    *inv_r_out = d_inv_r;
  return eff;
}

template <typename T>
__global__ void eval_en_jastrow_vjp_per_walker_kernel(std::size_t B_c,
                                                      std::size_t ne,
                                                      std::size_t na,
                                                      const T* __restrict__ en_params,
                                                      const T* __restrict__ d_r_ae,
                                                      T* __restrict__ d_en_b_out) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= B_c * na || na == 0)
    return;
  const std::size_t b = idx / na;
  const std::size_t I = idx % na;
  constexpr double eps2 =
      net::NodusFormerWavefunction::kEnJastrowAlphaEps * net::NodusFormerWavefunction::kEnJastrowAlphaEps;
  const double cI = static_cast<double>(en_params[I]);
  const double alpI = static_cast<double>(en_params[na + I]);
  const double aI = sqrt(alpI * alpI + eps2);
  const double a2 = aI * aI;
  const double c_alp = cI * alpI;
  double dc = 0.0;
  double dalp = 0.0;
  for (std::size_t i = 0; i < ne; ++i) {
    const double r = static_cast<double>(d_r_ae[(b * ne + i) * na + I]);
    const double inv_apr = 1.0 / (aI + r);
    dc += a2 * inv_apr;
    dalp += c_alp * (aI + 2.0 * r) * (inv_apr * inv_apr);
  }
  d_en_b_out[b * (2 * na) + I] = static_cast<T>(dc);
  d_en_b_out[b * (2 * na) + na + I] = static_cast<T>(dalp);
}

template <typename T>
__global__ void transpose_bkm_to_kbm_kernel(std::size_t B_c,
                                            std::size_t k_tot,
                                            std::size_t mat_elems,
                                            const T* __restrict__ src_b_k_m,
                                            T* __restrict__ dst_k_b_m) {
  const std::size_t total = B_c * k_tot * mat_elems;
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total)
    return;
  const std::size_t elem = idx % mat_elems;
  const std::size_t bk = idx / mat_elems;
  const std::size_t k = bk % k_tot;
  const std::size_t b = bk / k_tot;
  dst_k_b_m[(k * B_c + b) * mat_elems + elem] = src_b_k_m[idx];
}

template <typename T>
__global__ void det_weights_vjp_from_tape_kernel(std::size_t B_c,
                                                 std::size_t k_tot,
                                                 std::size_t K_det,
                                                 std::size_t state_idx,
                                                 const double* __restrict__ tape_weights,
                                                 T* __restrict__ dw_out) {
  const std::size_t b = (static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x) / 32;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  if (b >= B_c)
    return;
  const std::size_t k_base = state_idx * K_det;
  const std::size_t row0 = b * k_tot;
  double loc_abs = 0.0;
  for (std::size_t k = static_cast<std::size_t>(lane); k < K_det; k += 32) {
    loc_abs += fabs(tape_weights[row0 + k_base + k]);
  }
  const bool valid = (warp_sum_nf<double>(loc_abs) > 0.0);
  const double inv_K = (K_det > 0) ? (1.0 / static_cast<double>(K_det)) : 0.0;
  for (std::size_t k = static_cast<std::size_t>(lane); k < k_tot; k += 32) {
    const bool active = (k >= k_base && k < k_base + K_det);
    dw_out[row0 + k] = (active && valid) ? static_cast<T>(tape_weights[row0 + k] - inv_K) : T(0);
  }
}

template <typename T>
__global__ void combine_logsumexp_multistate_vjp_warp_kernel(std::size_t B_c,
                                                             std::size_t k_tot,
                                                             std::size_t K_det,
                                                             std::size_t ne,
                                                             const double* signs_k,
                                                             const double* logdets_k,
                                                             const T* ainv_k,
                                                             const T* state_coeffs,
                                                             std::size_t state_coeff_stride,
                                                             const T* walker_weights,
                                                             T* dA_out,
                                                             const T* det_log_weights = nullptr,
                                                             T* d_det_w_out = nullptr) {
  const std::size_t m = blockIdx.x;
  const std::size_t b = m / k_tot;
  const std::size_t k_idx = m % k_tot;
  const int lane = threadIdx.x & 31;
  if (b >= B_c || K_det == 0)
    return;

  const std::size_t s_m = k_idx / K_det;
  const std::size_t k_base = s_m * K_det;
  const std::size_t k0 = b * k_tot + k_base;
  double w_bar = 0.0;
  if (det_log_weights != nullptr) {
    double w_loc = 0.0;
    for (std::size_t k = lane; k < K_det; k += 32) {
      w_loc += static_cast<double>(det_log_weights[k_base + k]);
    }
    w_bar = warp_sum_nf<double>(w_loc) / static_cast<double>(K_det);
  }
  double loc_max = -INFINITY;
  for (std::size_t k = lane; k < K_det; k += 32) {
    const double raw_ld = logdets_k[k0 + k];
    const double eff_ld = (det_log_weights != nullptr && isfinite(raw_ld))
                              ? (raw_ld + (static_cast<double>(det_log_weights[k_base + k]) - w_bar))
                              : raw_ld;
    if (eff_ld > loc_max)
      loc_max = eff_ld;
  }
  const double max_ld = warp_max_nf<double>(loc_max);

  double loc_sum = 0.0;
  if (isfinite(max_ld)) {
    for (std::size_t k = lane; k < K_det; k += 32) {
      const double raw_ld = logdets_k[k0 + k];
      if (isfinite(raw_ld)) {
        const double eff_ld = (det_log_weights != nullptr)
                                  ? (raw_ld + (static_cast<double>(det_log_weights[k_base + k]) - w_bar))
                                  : raw_ld;
        loc_sum += signs_k[k0 + k] * exp(eff_ld - max_ld);
      }
    }
  }
  const double sum_s = warp_sum_nf<double>(loc_sum);

  const double c_sb = static_cast<double>(state_coeffs[s_m * state_coeff_stride + b]);
  const double ww = walker_weights ? static_cast<double>(walker_weights[b]) : 1.0;
  const double inv_sum = (sum_s != 0.0 && isfinite(max_ld)) ? (1.0 / sum_s) : 0.0;
  const double eff_ld_m = (det_log_weights != nullptr && isfinite(logdets_k[m]))
                              ? (logdets_k[m] + (static_cast<double>(det_log_weights[k_idx]) - w_bar))
                              : logdets_k[m];
  const double wk_unit =
      (inv_sum != 0.0 && isfinite(logdets_k[m])) ? (signs_k[m] * exp(eff_ld_m - max_ld) * inv_sum) : 0.0;
  if (d_det_w_out != nullptr && threadIdx.x == 0 && blockIdx.y == 0 && blockIdx.z == 0) {
    d_det_w_out[m] = (inv_sum != 0.0) ? static_cast<T>(c_sb * (wk_unit - 1.0 / static_cast<double>(K_det))) : T(0);
  }
  const double wk = wk_unit * c_sb * ww;
  const std::size_t row0 = blockIdx.y * 32, col0 = blockIdx.z * 32;
  const T* inverse = ainv_k + m * ne * ne;
  T* adjoint = dA_out + m * ne * ne;
  __shared__ T tile[32][33];
  for (unsigned row = threadIdx.x / 32; row < 32; row += 4) {
    if (row0 + row < ne && col0 + lane < ne)
      tile[row][lane] = inverse[(row0 + row) * ne + col0 + lane];
  }
  __syncthreads();
  for (unsigned row = threadIdx.x / 32; row < 32; row += 4) {
    if (col0 + row < ne && row0 + lane < ne)
      adjoint[(col0 + row) * ne + row0 + lane] =
          wk != 0.0 ? static_cast<T>(wk * static_cast<double>(tile[lane][row])) : T(0);
  }
}

template <typename T>
__global__ void reduce_state_coeffs_sum_kernel(std::size_t B_c,
                                               std::size_t num_states,
                                               const T* __restrict__ state_coeffs,
                                               std::size_t state_coeff_stride,
                                               const T* __restrict__ walker_weights,
                                               T* __restrict__ u_sum_out,
                                               T* __restrict__ uw_out) {
  const std::size_t b = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (b >= B_c)
    return;
  double s_acc = 0.0;
  for (std::size_t s = 0; s < num_states; ++s) {
    s_acc += static_cast<double>(state_coeffs[s * state_coeff_stride + b]);
  }
  const double w = walker_weights ? static_cast<double>(walker_weights[b]) : 1.0;
  if (u_sum_out)
    u_sum_out[b] = static_cast<T>(s_acc);
  if (uw_out)
    uw_out[b] = static_cast<T>(s_acc * w);
}

template <typename T>
__global__ void scale_simple_jastrow_spring_O_kernel(std::size_t B_c,
                                                     bool is_spatial,
                                                     std::size_t off_iso,
                                                     std::size_t off_anti,
                                                     std::size_t off_par,
                                                     const T* __restrict__ u_sum,
                                                     DeviceMatrixView<T> spring_dO) {
  const std::size_t b = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (b >= B_c)
    return;
  const T u = u_sum[b];
  T* row = spring_dO.row_ptr(b);
  if (is_spatial) {
    if (off_iso < spring_dO.cols())
      row[off_iso] *= u;
  } else {
    if (off_anti < spring_dO.cols())
      row[off_anti] *= u;
    if (off_par < spring_dO.cols())
      row[off_par] *= u;
  }
}

template <typename T>
__global__ void scale_rows_by_walker_kernel(std::size_t B_c,
                                            std::size_t width,
                                            const T* __restrict__ u_sum,
                                            T* __restrict__ mat_b_x_w) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= B_c * width)
    return;
  const std::size_t b = idx / width;
  mat_b_x_w[idx] *= u_sum[b];
}

template <typename T>
__global__ void fill_mb_dz_kernel(std::size_t B_c,
                                  std::size_t ne,
                                  const T* __restrict__ walker_weights,
                                  T* __restrict__ dz_out) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= B_c * ne)
    return;
  const std::size_t b = idx / ne;
  dz_out[idx] = walker_weights ? walker_weights[b] : T(1);
}

template <typename T>
__global__ void nj_dpctx_to_du_kernel(std::size_t B_c,
                                      std::size_t ne,
                                      std::size_t d_u,
                                      const T* u_ctx,
                                      const T* dpctx,
                                      T* du_out) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= B_c * ne * d_u)
    return;
  const std::size_t c = idx % d_u;
  std::size_t rem = idx / d_u;
  const std::size_t i = rem % ne;
  const std::size_t b = rem / ne;
  const std::size_t pair_in = kPairFeatDim + 2 * d_u;
  const T ui = u_ctx[(b * ne + i) * d_u + c];
  T acc = T(0);
  for (std::size_t j = 0; j < ne; ++j) {
    if (j == i)
      continue;
    const T uj = u_ctx[(b * ne + j) * d_u + c];
    const std::size_t p_ij = (b * ne + i) * ne + j;
    const T ds_ij = dpctx[p_ij * pair_in + kPairFeatDim + c];
    const T dq_ij = dpctx[p_ij * pair_in + kPairFeatDim + d_u + c];
    acc += T(0.5) * ds_ij + dq_ij * (ui - uj);
    const std::size_t p_ji = (b * ne + j) * ne + i;
    const T ds_ji = dpctx[p_ji * pair_in + kPairFeatDim + c];
    const T dq_ji = dpctx[p_ji * pair_in + kPairFeatDim + d_u + c];
    acc += T(0.5) * ds_ji - dq_ji * (uj - ui);
  }
  du_out[idx] = acc;
}

template <typename T>
__global__ void checkpoint_slater_adjoint(std::size_t ne,
                                          std::size_t K,
                                          std::size_t count,
                                          const T* inverse,
                                          const double* weights,
                                          const T* walker_weights,
                                          T* dA) {
  const auto i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= count)
    return;
  const auto m = i / (ne * ne);
  const auto ij = i % (ne * ne);
  const double w = weights[m] * (walker_weights ? static_cast<double>(walker_weights[m / K]) : 1.0);
  dA[i] = (w == 0.0) ? T(0) : static_cast<T>(w * static_cast<double>(inverse[m * ne * ne + (ij % ne) * ne + ij / ne]));
}

}  // namespace

namespace detail_nf {

template <typename T>
void nf_forward_backbone(const GpuNodusFormer<T>& wf,
                         CudaContext& ctx,
                         std::size_t B_c,
                         bool reuse,
                         std::size_t offset,
                         DeviceMatrixView<T> feat,
                         ConstDeviceMatrixView<T> pair_f_u,
                         NodusBackboneState<T>& st,
                         bool use_pg_attn_fwd_fast) {
  const auto& sys_ = detail::NodusFormerAccess::sys(wf);
  const auto& cfg_ = detail::NodusFormerAccess::cfg(wf);
  const auto& lay_ = detail::NodusFormerAccess::lay(wf);
  const auto& d_params_ = detail::NodusFormerAccess::d_params(wf);
  auto& tape_ = detail::NodusFormerAccess::tape(wf);
  auto& checkpoint_stats_ = detail::NodusFormerAccess::stats(wf);
  const std::size_t ne = sys_.num_electrons();
  const std::size_t npairs = ne * ne;
  const std::size_t n_upairs = (ne * (ne - 1)) / 2;
  const std::size_t d_in = lay_.feat_spec.d1_in + 1;
  const std::size_t d_g = cfg_.embed_dim;
  const std::size_t d_a = lay_.many_body_dim;
  const std::size_t d_qk = cfg_.num_heads * cfg_.qk_dim;
  const std::size_t H = cfg_.num_heads;
  const std::size_t n_dense = lay_.dense_steps.size();
  const T inv_sqrt_qk = static_cast<T>(1.0 / std::sqrt(static_cast<double>(cfg_.qk_dim)));
  const T* P = d_params_.data();
  auto view = [&](DeviceBuffer<T>& buf, std::size_t rows, std::size_t cols) {
    return DeviceMatrixView<T>(buf.data() + offset * rows * cols, B_c * rows, cols);
  };
  auto& g0 = st.g0;
  auto& mlp_x = st.mlp_x;
  auto& mlp_y = st.mlp_y;
  auto& g_prenorm = st.g_prenorm;
  auto& g_post = st.g_post;
  auto& q0 = st.q0;
  auto& k0 = st.k0;
  auto& v0 = st.v0;
  auto& a0_attn_out = st.a0_attn_out;
  auto& a0_prenorm = st.a0_prenorm;
  auto& a_cur = st.a_cur;
  auto& p0_probs = st.p0_probs;
  auto& da_in = st.da_in;
  auto& dq_mat = st.dq_mat;
  auto& dk_mat = st.dk_mat;
  auto& dv_mat = st.dv_mat;
  auto& dp_probs = st.dp_probs;
  auto& da_attn_out = st.da_attn_out;
  auto& da_after_attn = st.da_after_attn;
  auto& dm_tanh = st.dm_tanh;
  auto& da_prenorm = st.da_prenorm;
  auto& g_cur = st.g_cur;

  g0 = reuse ? view(tape_.g0, ne, d_g) : make_device_arena_matrix<T>(ctx.arena(), B_c * ne, d_g);
  if (!reuse) {
    blas::gemm<T>(ctx, feat, ConstDeviceMatrixView<T>(P + lay_.embed.off_w, d_in, d_g), g0);
  }

  // Saved forward activations (reused zero-copy from `tape_` when `reuse == true`, else computed
  // in an inner arena scope so temporary `b_u_all` & `tmp_a` pop right after the forward pass).
  mlp_x.resize(cfg_.num_layers);
  mlp_y.resize(cfg_.num_layers);
  g_prenorm.resize(cfg_.num_layers);
  g_post.resize(cfg_.num_layers);
  da_in.resize(n_dense);
  dq_mat.resize(n_dense);
  dk_mat.resize(n_dense);
  dv_mat.resize(n_dense);
  dp_probs.assign(n_dense, nullptr);
  da_attn_out.resize(n_dense);
  da_after_attn.resize(n_dense);
  dm_tanh.resize(n_dense);
  da_prenorm.resize(n_dense);

  g_cur = g0;
  if (reuse) {
    checkpoint_stats_.reused_walkers += B_c;
    for (std::size_t t = 0; t < cfg_.num_layers; ++t) {
      auto& saved = tape_.layers[t];
      const std::size_t n_mlp = lay_.mlp[t].size();
      mlp_x[t].resize(n_mlp);
      mlp_y[t].resize(n_mlp);
      g_post[t] = view(saved.post, ne, d_g);
      g_prenorm[t] = cfg_.use_layer_norm ? view(saved.pre, ne, d_g) : g_post[t];
      DeviceMatrixView<T> z = g_cur;
      for (std::size_t p = 0; p < n_mlp; ++p) {
        mlp_x[t][p] = z;
        mlp_y[t][p] = view(saved.mlp[p], ne, lay_.mlp[t][p].out_dim);
        z = mlp_y[t][p];
      }
      g_cur = g_post[t];
    }
    if (cfg_.num_layers > 0) {
      auto& l0 = tape_.attention[0];
      q0 = view(l0.q, ne, d_qk);
      k0 = view(l0.k, ne, d_qk);
      v0 = view(l0.v, ne, d_a);
      p0_probs = l0.probabilities.data() + offset * H * npairs;
      if (lay_.attn_l0.has_out_proj)
        a0_attn_out = view(l0.attn_out, ne, d_a);
      a0_prenorm = cfg_.use_layer_norm ? view(l0.attended, ne, d_a) : view(l0.post, ne, d_a);
      a_cur = view(tape_.attention.back().post, ne, d_a);
      for (std::size_t d = 0; d < n_dense; ++d) {
        auto& saved = tape_.attention[d + 1];
        da_in[d] = view(tape_.attention[d].post, ne, d_a);
        dq_mat[d] = view(saved.q, ne, d_qk);
        dk_mat[d] = view(saved.k, ne, d_qk);
        dv_mat[d] = view(saved.v, ne, d_a);
        dp_probs[d] = saved.probabilities.data() + offset * H * npairs;
        if (lay_.dense_attn[d].has_out_proj)
          da_attn_out[d] = view(saved.attn_out, ne, d_a);
        da_after_attn[d] = view(saved.attended, ne, d_a);
        dm_tanh[d] = view(saved.tanh, ne, d_a);
        da_prenorm[d] = cfg_.use_layer_norm ? view(saved.pre, ne, d_a) : view(saved.post, ne, d_a);
      }
    } else {
      a_cur = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, d_a);
    }
  } else {
    checkpoint_stats_.replayed_backbones += B_c;
    for (std::size_t t = 0; t < cfg_.num_layers; ++t) {
      const std::size_t n_mlp = lay_.mlp[t].size();
      mlp_x[t].resize(n_mlp);
      mlp_y[t].resize(n_mlp);
      g_prenorm[t] = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, d_g);
      g_post[t] = cfg_.use_layer_norm ? make_device_arena_matrix<T>(ctx.arena(), B_c * ne, d_g) : g_prenorm[t];
      for (std::size_t p = 0; p < n_mlp; ++p) {
        mlp_y[t][p] = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, lay_.mlp[t][p].out_dim);
      }
    }

    q0 = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, d_qk);
    k0 = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, d_qk);
    v0 = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, d_a);
    p0_probs = (cfg_.num_layers > 0) ? ctx.arena().alloc<T>(B_c * H * npairs) : nullptr;
    if (cfg_.num_layers > 0 && lay_.attn_l0.has_out_proj) {
      a0_attn_out = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, d_a);
    }
    a0_prenorm = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, d_a);
    a_cur = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, d_a);

    for (std::size_t d = 0; d < n_dense; ++d) {
      da_in[d] = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, d_a);
      dq_mat[d] = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, d_qk);
      dk_mat[d] = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, d_qk);
      dv_mat[d] = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, d_a);
      dp_probs[d] = ctx.arena().alloc<T>(B_c * H * npairs);
      if (lay_.dense_attn[d].has_out_proj) {
        da_attn_out[d] = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, d_a);
      }
      da_after_attn[d] = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, d_a);
      dm_tanh[d] = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, d_a);
      da_prenorm[d] = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, d_a);
    }

    const unsigned int rn_blks = static_cast<unsigned int>((B_c * ne * 32 + 127) / 128);
    const unsigned int attn_warp_blks = static_cast<unsigned int>((B_c * H * ne + 3) / 4);
    const std::size_t smem_attn_p = 4 * ne * sizeof(T);

    DeviceArenaScope fwd_tmp_scope(ctx.arena());
    std::size_t h_tot = 0;
    const T* b_u_all_ptr = nullptr;
    if (n_upairs > 0 && cfg_.num_layers > 0) {
      const T* pair_w_cat = detail_nf::build_packed_pair_weights<T>(ctx, ctx.arena(), lay_, H, P, h_tot);
      DeviceMatrixView<T> b_u_all = make_device_arena_matrix<T>(ctx.arena(), B_c * n_upairs, h_tot);
      blas::gemm<T>(ctx, pair_f_u, ConstDeviceMatrixView<T>(pair_w_cat, kPairFeatDim, h_tot), b_u_all);
      b_u_all_ptr = b_u_all.data();
    } else if (cfg_.num_layers > 0) {
      h_tot = H * (1 + n_dense);
    }
    DeviceMatrixView<T> tmp_a =
        (n_dense > 0) ? make_device_arena_matrix<T>(ctx.arena(), B_c * ne, d_a) : DeviceMatrixView<T>{};

    std::size_t d_idx = 0;
    for (std::size_t t = 0; t < cfg_.num_layers; ++t) {
      const std::size_t n_mlp = lay_.mlp[t].size();
      DeviceMatrixView<T> z = g_cur;
      for (std::size_t p = 0; p < n_mlp; ++p) {
        mlp_x[t][p] = z;
        const auto& mr = lay_.mlp[t][p];
        DeviceMatrixView<T> zn = mlp_y[t][p];
        blas::gemm<T>(ctx, z, ConstDeviceMatrixView<T>(P + mr.off_w, mr.in_dim, mr.out_dim), zn);
        if (p + 1 < n_mlp) {
          detail_nf::launch_tanh_bias_nf<T>(ctx, zn.data(), P + mr.off_b, zn.data(), B_c * ne, mr.out_dim);
          z = zn;
        } else {
          const T* gs_ptr = (t > 0) ? (P + lay_.g0_scale[t - 1].off) : nullptr;
          const T* ns_ptr = cfg_.use_layer_norm ? (P + lay_.norm_g[t].off) : nullptr;
          detail_nf::launch_fused_tanh_res_g0_rmsnorm_primal_warp<T>(
              ctx, g_cur.data(), zn.data(), P + mr.off_b, g0.data(), gs_ptr, ns_ptr, zn.data(), g_prenorm[t].data(),
              g_post[t].data(), B_c * ne, d_g);
        }
      }
      g_cur = g_post[t];

      if (t == 0) {
        const auto& a0 = lay_.attn_l0;
        blas::gemm<T>(ctx, g_cur, ConstDeviceMatrixView<T>(P + a0.q_w.off_w, d_g, d_qk), q0, inv_sqrt_qk, T(0));
        blas::gemm<T>(ctx, g_cur, ConstDeviceMatrixView<T>(P + a0.k_w.off_w, d_g, d_qk), k0);
        blas::gemm<T>(ctx, g_cur, ConstDeviceMatrixView<T>(P + a0.v_w.off_w, d_g, d_a), v0);
        T* l0_dst = a0.has_out_proj ? a0_attn_out.data() : a0_prenorm.data();
        if (use_pg_attn_fwd_fast) {
          nf_valgrad_fast::launch_attn_fwd_smem<T>(ctx, B_c, ne, H, cfg_.qk_dim, cfg_.heads_dim, q0.data(), k0.data(),
                                                   v0.data(), d_qk, d_qk, d_a, b_u_all_ptr, h_tot, 0, l0_dst, false,
                                                   p0_probs,
                                                   /*bias_head_major=*/false);
        } else {
          detail_nf::launch_biased_attention_primal_strided<T>(ctx, true, smem_attn_p, B_c, ne, H, cfg_.qk_dim,
                                                               cfg_.heads_dim, q0.data(), k0.data(), v0.data(),
                                                               b_u_all_ptr, h_tot, 0, l0_dst, false, p0_probs);
        }
        if (a0.has_out_proj) {
          blas::gemm<T>(ctx, a0_attn_out, ConstDeviceMatrixView<T>(P + a0.o_w.off_w, d_a, d_a), a0_prenorm);
        }
        if (cfg_.use_l0_residual) {
          if (a0.has_res_proj) {
            blas::gemm<T>(ctx, g_cur, ConstDeviceMatrixView<T>(P + a0.res_w.off_w, d_g, d_a), a0_prenorm, T(1), T(1));
          } else {
            blas::axpy<T>(ctx, a0_prenorm.size(), T(1), g_cur.data(), a0_prenorm.data());
          }
        }
        if (cfg_.use_layer_norm) {
          detail_nf::launch_rmsnorm_primal_warp<T>(ctx, a0_prenorm.data(), P + lay_.norm_a0.off, a_cur.data(), B_c * ne,
                                                   d_a);
        } else {
          FERMINET_CUDA_CHECK(cudaMemcpyAsync(a_cur.data(), a0_prenorm.data(), a_cur.size() * sizeof(T),
                                              cudaMemcpyDeviceToDevice, ctx.stream()));
        }
      } else if (d_idx < n_dense && lay_.dense_steps[d_idx] == t) {
        FERMINET_CUDA_CHECK(cudaMemcpyAsync(da_in[d_idx].data(), a_cur.data(), a_cur.size() * sizeof(T),
                                            cudaMemcpyDeviceToDevice, ctx.stream()));
        const auto& da = lay_.dense_attn[d_idx];
        blas::gemm<T>(ctx, g_cur, ConstDeviceMatrixView<T>(P + da.q_w.off_w, d_g, d_qk), dq_mat[d_idx], inv_sqrt_qk,
                      T(0));
        if (!da.is_dense_v) {
          blas::gemm<T>(ctx, da_in[d_idx], ConstDeviceMatrixView<T>(P + da.q_w_a.off_w, d_a, d_qk), dq_mat[d_idx],
                        inv_sqrt_qk, T(1));
        }
        blas::gemm<T>(ctx, g_cur, ConstDeviceMatrixView<T>(P + da.k_w.off_w, d_g, d_qk), dk_mat[d_idx]);
        blas::gemm<T>(ctx, g_cur, ConstDeviceMatrixView<T>(P + da.v_w.off_w, d_g, d_a), dv_mat[d_idx]);
        if (da.is_dense_v) {
          blas::gemm<T>(ctx, da_in[d_idx], ConstDeviceMatrixView<T>(P + da.v_w_a.off_w, d_a, d_a), dv_mat[d_idx], T(1),
                        T(1));
        }

        FERMINET_CUDA_CHECK(cudaMemcpyAsync(da_after_attn[d_idx].data(), da_in[d_idx].data(), a_cur.size() * sizeof(T),
                                            cudaMemcpyDeviceToDevice, ctx.stream()));
        if (da.has_out_proj) {
          if (use_pg_attn_fwd_fast) {
            nf_valgrad_fast::launch_attn_fwd_smem<T>(ctx, B_c, ne, H, cfg_.qk_dim, cfg_.heads_dim, dq_mat[d_idx].data(),
                                                     dk_mat[d_idx].data(), dv_mat[d_idx].data(), d_qk, d_qk, d_a,
                                                     b_u_all_ptr, h_tot, (1 + d_idx) * H, da_attn_out[d_idx].data(),
                                                     false, dp_probs[d_idx],
                                                     /*bias_head_major=*/false);
          } else {
            detail_nf::launch_biased_attention_primal_strided<T>(
                ctx, true, smem_attn_p, B_c, ne, H, cfg_.qk_dim, cfg_.heads_dim, dq_mat[d_idx].data(),
                dk_mat[d_idx].data(), dv_mat[d_idx].data(), b_u_all_ptr, h_tot, (1 + d_idx) * H,
                da_attn_out[d_idx].data(), false, dp_probs[d_idx]);
          }
          blas::gemm<T>(ctx, da_attn_out[d_idx], ConstDeviceMatrixView<T>(P + da.o_w.off_w, d_a, d_a),
                        da_after_attn[d_idx], T(1), T(1));
        } else {
          if (use_pg_attn_fwd_fast) {
            nf_valgrad_fast::launch_attn_fwd_smem<T>(ctx, B_c, ne, H, cfg_.qk_dim, cfg_.heads_dim, dq_mat[d_idx].data(),
                                                     dk_mat[d_idx].data(), dv_mat[d_idx].data(), d_qk, d_qk, d_a,
                                                     b_u_all_ptr, h_tot, (1 + d_idx) * H, da_after_attn[d_idx].data(),
                                                     true, dp_probs[d_idx],
                                                     /*bias_head_major=*/false);
          } else {
            detail_nf::launch_biased_attention_primal_strided<T>(
                ctx, true, smem_attn_p, B_c, ne, H, cfg_.qk_dim, cfg_.heads_dim, dq_mat[d_idx].data(),
                dk_mat[d_idx].data(), dv_mat[d_idx].data(), b_u_all_ptr, h_tot, (1 + d_idx) * H,
                da_after_attn[d_idx].data(), true, dp_probs[d_idx]);
          }
        }

        const auto& dm = lay_.dense_mlp[d_idx];
        blas::gemm<T>(ctx, g_cur, ConstDeviceMatrixView<T>(P + dm.w_ga.off_w, d_g, d_a), tmp_a);
        blas::gemm<T>(ctx, da_after_attn[d_idx], ConstDeviceMatrixView<T>(P + dm.w_aa.off_w, d_a, d_a), tmp_a, T(1),
                      T(1));
        const T* ns_a = cfg_.use_layer_norm ? (P + lay_.dense_norm_a[d_idx].off) : nullptr;
        detail_nf::launch_fused_tanh_res_g0_rmsnorm_primal_warp<T>(
            ctx, da_after_attn[d_idx].data(), tmp_a.data(), P + dm.off_b_a, nullptr, nullptr, ns_a,
            dm_tanh[d_idx].data(), da_prenorm[d_idx].data(), a_cur.data(), B_c * ne, d_a);
        ++d_idx;
      }
    }
  }
}

template <typename T>
void nf_backward_backbone(const GpuNodusFormer<T>& wf,
                          CudaContext& ctx,
                          std::size_t B_c,
                          std::size_t B_total,
                          DeviceMatrixView<T> feat,
                          ConstDeviceMatrixView<T> pair_f_u,
                          const NodusBackboneState<T>& st,
                          DeviceMatrixView<T> dg_cur,
                          DeviceMatrixView<T> da_cur,
                          T* eff_grad_acc,
                          DeviceKfacStats<T>* kfac_stats,
                          DeviceMatrixView<T> spring_buf,
                          const T* linear_walker_weights) {
  const auto& sys_ = detail::NodusFormerAccess::sys(wf);
  const auto& cfg_ = detail::NodusFormerAccess::cfg(wf);
  const auto& lay_ = detail::NodusFormerAccess::lay(wf);
  const auto& d_params_ = detail::NodusFormerAccess::d_params(wf);
  const std::size_t ne = sys_.num_electrons();
  const std::size_t npairs = ne * ne;
  const std::size_t n_upairs = (ne * (ne - 1)) / 2;
  const std::size_t d_in = lay_.feat_spec.d1_in + 1;
  const std::size_t d_g = cfg_.embed_dim;
  const std::size_t d_a = lay_.many_body_dim;
  const std::size_t d_qk = cfg_.num_heads * cfg_.qk_dim;
  const std::size_t H = cfg_.num_heads;
  const std::size_t n_dense = lay_.dense_steps.size();
  const T inv_sqrt_qk = static_cast<T>(1.0 / std::sqrt(static_cast<double>(cfg_.qk_dim)));
  const T* P = d_params_.data();
  const auto& g0 = st.g0;
  const auto& mlp_x = st.mlp_x;
  const auto& mlp_y = st.mlp_y;
  const auto& g_prenorm = st.g_prenorm;
  const auto& g_post = st.g_post;
  const auto& q0 = st.q0;
  const auto& k0 = st.k0;
  const auto& v0 = st.v0;
  const auto& a0_attn_out = st.a0_attn_out;
  const auto& a0_prenorm = st.a0_prenorm;
  const auto& p0_probs = st.p0_probs;
  const auto& da_in = st.da_in;
  const auto& dq_mat = st.dq_mat;
  const auto& dk_mat = st.dk_mat;
  const auto& dv_mat = st.dv_mat;
  const auto& dp_probs = st.dp_probs;
  const auto& da_attn_out = st.da_attn_out;
  const auto& da_after_attn = st.da_after_attn;
  const auto& dm_tanh = st.dm_tanh;
  const auto& da_prenorm = st.da_prenorm;

  DeviceMatrixView<T> dg0_acc = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, d_g);
  FERMINET_CUDA_CHECK(cudaMemsetAsync(dg0_acc.data(), 0, dg0_acc.size() * sizeof(T), ctx.stream()));
  DeviceMatrixView<T> dQ = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, d_qk);
  DeviceMatrixView<T> dK = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, d_qk);
  DeviceMatrixView<T> dV = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, d_a);
  const bool use_fast_attn_bwd = nf_valgrad_fast::can_use_attn_bwd_smem<T>(ctx, ne, cfg_.qk_dim, cfg_.heads_dim);
  const bool use_wide_attn_bwd =
      !use_fast_attn_bwd && nf_attn_fast::can_use_attn_bwd_wide_c64<T>(ctx, ne, cfg_.qk_dim, cfg_.heads_dim);
  const bool need_dB_ordered = (!use_fast_attn_bwd && !use_wide_attn_bwd) || (kfac_stats != nullptr);
  DeviceMatrixView<T> dB =
      need_dB_ordered ? make_device_arena_matrix<T>(ctx.arena(), B_c * npairs, H) : DeviceMatrixView<T>{};
  DeviceMatrixView<T> dB_sym_u = ((use_fast_attn_bwd || use_wide_attn_bwd) && n_upairs > 0)
                                     ? make_device_arena_matrix<T>(ctx.arena(), B_c * n_upairs, H)
                                     : DeviceMatrixView<T>{};
  DeviceMatrixView<T> d_tmp_a = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, d_a);
  DeviceMatrixView<T> d_tmp_g = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, d_g);
  auto run_attn_bwd = [&](ConstDeviceMatrixView<T> Q_m, ConstDeviceMatrixView<T> K_m, ConstDeviceMatrixView<T> V_m,
                          const T* probs_m, ConstDeviceMatrixView<T> dO_m) {
    if (use_fast_attn_bwd) {
      nf_valgrad_fast::launch_attn_bwd_smem<T>(ctx, B_c, ne, H, cfg_.qk_dim, cfg_.heads_dim, Q_m.data(), K_m.data(),
                                               V_m.data(), d_qk, d_qk, d_a, probs_m, dO_m.data(), inv_sqrt_qk,
                                               dQ.data(), dK.data(), dV.data(), d_qk, d_qk, d_a,
                                               (n_upairs > 0) ? dB_sym_u.data() : nullptr, H, 0,
                                               /*bias_head_major=*/false, need_dB_ordered ? dB.data() : nullptr);
    } else if (use_wide_attn_bwd) {
      nf_attn_fast::launch_attn_bwd_wide_c64<T>(ctx, B_c, ne, H, cfg_.qk_dim, Q_m.data(), K_m.data(), V_m.data(),
                                                probs_m, dO_m.data(), inv_sqrt_qk, dQ.data(), dK.data(), dV.data(),
                                                (n_upairs > 0) ? dB_sym_u.data() : nullptr,
                                                need_dB_ordered ? dB.data() : nullptr);
    } else {
      detail_nf::launch_biased_attention_vjp<T>(ctx, B_c, ne, H, cfg_.qk_dim, cfg_.heads_dim, Q_m.data(), K_m.data(),
                                                V_m.data(), probs_m, dO_m.data(), inv_sqrt_qk, dB.data(), dQ.data(),
                                                dK.data(), dV.data());
    }
  };

  // Precompute exact shared KFAC input Gram from unordered `pair_f_u` ONCE across all attention layers (`2x` faster!):
  const T kfac_scale_chunk =
      (B_total > 0) ? static_cast<T>(static_cast<double>(B_c) / static_cast<double>(B_total)) : T(1);
  DeviceMatrixView<T> pair_f_gram{};
  if (kfac_stats != nullptr && B_total > 0 && npairs > 0) {
    pair_f_gram = make_device_arena_matrix<T>(ctx.arena(), kPairFeatDim, kPairFeatDim);
    nf_jastrow_fast::launch_pair_rbf_upair_kfac_gram_fast<T>(ctx, B_c, B_total, ne, n_upairs, pair_f_u, pair_f_gram);
  }
  auto linear_vjp_precomp_A = [&](std::size_t num_tokens, ConstDeviceMatrixView<T> X, ConstDeviceMatrixView<T> W,
                                  ConstDeviceMatrixView<T> dY, DeviceMatrixView<T> dX, DeviceMatrixView<T> dW,
                                  bool accum_dx, std::size_t blk_idx, std::size_t off_w,
                                  ConstDeviceMatrixView<T> shared_A) {
    if (kfac_stats != nullptr && !shared_A.empty() && blk_idx < kfac_stats->num_blocks() &&
        (*kfac_stats)[blk_idx].has_kronecker()) {
      auto& kp = (*kfac_stats)[blk_idx].kron[0];
      blas::axpy<T>(ctx, shared_A.size(), T(1), shared_A.data(), kp.A_view().data());
      cuda_linear_vjp_batched<T>(ctx, X, B_c, num_tokens, W, dY, dX, dW, nullptr, true, accum_dx, {}, kp.G_view(),
                                 false, spring_buf, off_w, false, 0, kfac_scale_chunk, linear_walker_weights);
    } else {
      detail::linear_vjp_chunked<T>(ctx, B_c, B_total, num_tokens, X, W, dY, dX, dW, nullptr, true, accum_dx,
                                    kfac_stats, blk_idx, false, spring_buf, off_w, 0, linear_walker_weights);
    }
  };

  std::size_t rev_d = n_dense;
  for (std::size_t ti = cfg_.num_layers; ti-- > 0;) {
    if (rev_d > 0 && lay_.dense_steps[rev_d - 1] == ti) {
      DeviceArenaScope attn_bwd_scope(ctx.arena());
      const std::size_t d = --rev_d;
      DeviceMatrixView<T> g_post_gram{};
      if (kfac_stats != nullptr && B_total > 0 && ne > 0) {
        g_post_gram = make_device_arena_matrix<T>(ctx.arena(), d_g, d_g);
        const T inv_bn = kfac_scale_chunk / static_cast<T>(B_c * ne);
        blas::gemm<T>(ctx, g_post[ti], g_post[ti], g_post_gram, inv_bn, T(0), blas::Transpose::kTrans,
                      blas::Transpose::kNoTrans);
      }
      if (cfg_.use_layer_norm) {
        detail_nf::eval_rmsnorm_vjp_helper<T>(ctx, B_c, B_total, ne, d_a, lay_.dense_norm_a[d], P, da_prenorm[d],
                                              da_cur, d_tmp_a, linear_walker_weights, eff_grad_acc, spring_buf,
                                              kfac_stats);
        std::swap(da_cur, d_tmp_a);
      }
      cuda_tanh_vjp_from_output<T>(ctx, dm_tanh[d].data(), da_cur.data(), d_tmp_a.data(), d_tmp_a.size(), false);
      const auto& dm = lay_.dense_mlp[d];
      detail::linear_vjp_chunked<T>(
          ctx, B_c, B_total, ne, g_post[ti], ConstDeviceMatrixView<T>(P + dm.w_ga.off_w, d_g, d_a), d_tmp_a, dg_cur,
          eff_grad_acc ? DeviceMatrixView<T>(eff_grad_acc + dm.w_ga.off_w, d_g, d_a) : DeviceMatrixView<T>{},
          eff_grad_acc ? (eff_grad_acc + dm.off_b_a) : nullptr, true, true, kfac_stats, dm.w_ga.blk_idx, true,
          spring_buf, dm.w_ga.off_w, dm.off_b_a, linear_walker_weights);
      detail::linear_vjp_chunked<T>(
          ctx, B_c, B_total, ne, da_after_attn[d], ConstDeviceMatrixView<T>(P + dm.w_aa.off_w, d_a, d_a), d_tmp_a,
          da_cur, eff_grad_acc ? DeviceMatrixView<T>(eff_grad_acc + dm.w_aa.off_w, d_a, d_a) : DeviceMatrixView<T>{},
          nullptr, true, true, kfac_stats, dm.w_aa.blk_idx, false, spring_buf, dm.w_aa.off_w, 0, linear_walker_weights);

      const auto& da = lay_.dense_attn[d];
      if (da.has_out_proj) {
        DeviceMatrixView<T> d_attn_o = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, d_a);
        detail::linear_vjp_chunked<T>(
            ctx, B_c, B_total, ne, da_attn_out[d], ConstDeviceMatrixView<T>(P + da.o_w.off_w, d_a, d_a), da_cur,
            d_attn_o, eff_grad_acc ? DeviceMatrixView<T>(eff_grad_acc + da.o_w.off_w, d_a, d_a) : DeviceMatrixView<T>{},
            nullptr, true, false, kfac_stats, da.o_w.blk_idx, false, spring_buf, da.o_w.off_w, 0,
            linear_walker_weights);
        run_attn_bwd(dq_mat[d], dk_mat[d], dv_mat[d], dp_probs[d], d_attn_o);
      } else {
        run_attn_bwd(dq_mat[d], dk_mat[d], dv_mat[d], dp_probs[d], da_cur);
      }

      linear_vjp_precomp_A(
          ne, g_post[ti], ConstDeviceMatrixView<T>(P + da.q_w.off_w, d_g, d_qk), dQ, dg_cur,
          eff_grad_acc ? DeviceMatrixView<T>(eff_grad_acc + da.q_w.off_w, d_g, d_qk) : DeviceMatrixView<T>{}, true,
          da.q_w.blk_idx, da.q_w.off_w, g_post_gram);
      if (!da.is_dense_v) {
        detail::linear_vjp_chunked<T>(
            ctx, B_c, B_total, ne, da_in[d], ConstDeviceMatrixView<T>(P + da.q_w_a.off_w, d_a, d_qk), dQ, da_cur,
            eff_grad_acc ? DeviceMatrixView<T>(eff_grad_acc + da.q_w_a.off_w, d_a, d_qk) : DeviceMatrixView<T>{},
            nullptr, true, true, kfac_stats, da.q_w_a.blk_idx, false, spring_buf, da.q_w_a.off_w, 0,
            linear_walker_weights);
      }
      linear_vjp_precomp_A(
          ne, g_post[ti], ConstDeviceMatrixView<T>(P + da.k_w.off_w, d_g, d_qk), dK, dg_cur,
          eff_grad_acc ? DeviceMatrixView<T>(eff_grad_acc + da.k_w.off_w, d_g, d_qk) : DeviceMatrixView<T>{}, true,
          da.k_w.blk_idx, da.k_w.off_w, g_post_gram);
      linear_vjp_precomp_A(
          ne, g_post[ti], ConstDeviceMatrixView<T>(P + da.v_w.off_w, d_g, d_a), dV, dg_cur,
          eff_grad_acc ? DeviceMatrixView<T>(eff_grad_acc + da.v_w.off_w, d_g, d_a) : DeviceMatrixView<T>{}, true,
          da.v_w.blk_idx, da.v_w.off_w, g_post_gram);
      if (da.is_dense_v) {
        detail::linear_vjp_chunked<T>(
            ctx, B_c, B_total, ne, da_in[d], ConstDeviceMatrixView<T>(P + da.v_w_a.off_w, d_a, d_a), dV, da_cur,
            eff_grad_acc ? DeviceMatrixView<T>(eff_grad_acc + da.v_w_a.off_w, d_a, d_a) : DeviceMatrixView<T>{},
            nullptr, true, true, kfac_stats, da.v_w_a.blk_idx, false, spring_buf, da.v_w_a.off_w, 0,
            linear_walker_weights);
      }
      nf_jastrow_fast::launch_pair_w_upair_vjp_kfac_fast<T>(
          ctx, ctx.arena(), B_c, B_total, ne, n_upairs, H, pair_f_u,
          ConstDeviceMatrixView<T>(P + da.pair_w.off_w, kPairFeatDim, H), dB,
          eff_grad_acc ? DeviceMatrixView<T>(eff_grad_acc + da.pair_w.off_w, kPairFeatDim, H) : DeviceMatrixView<T>{},
          kfac_stats, da.pair_w.blk_idx, pair_f_gram, spring_buf, da.pair_w.off_w, linear_walker_weights, dB_sym_u);
    } else if (ti == 0) {
      DeviceArenaScope attn_bwd_scope(ctx.arena());
      DeviceMatrixView<T> g_post_gram{};
      if (kfac_stats != nullptr && B_total > 0 && ne > 0) {
        g_post_gram = make_device_arena_matrix<T>(ctx.arena(), d_g, d_g);
        const T inv_bn = kfac_scale_chunk / static_cast<T>(B_c * ne);
        blas::gemm<T>(ctx, g_post[0], g_post[0], g_post_gram, inv_bn, T(0), blas::Transpose::kTrans,
                      blas::Transpose::kNoTrans);
      }
      if (cfg_.use_layer_norm) {
        detail_nf::eval_rmsnorm_vjp_helper<T>(ctx, B_c, B_total, ne, d_a, lay_.norm_a0, P, a0_prenorm, da_cur, d_tmp_a,
                                              linear_walker_weights, eff_grad_acc, spring_buf, kfac_stats);
        std::swap(da_cur, d_tmp_a);
      }
      const auto& a0 = lay_.attn_l0;
      if (cfg_.use_l0_residual) {
        if (a0.has_res_proj) {
          linear_vjp_precomp_A(
              ne, g_post[0], ConstDeviceMatrixView<T>(P + a0.res_w.off_w, d_g, d_a), da_cur, dg_cur,
              eff_grad_acc ? DeviceMatrixView<T>(eff_grad_acc + a0.res_w.off_w, d_g, d_a) : DeviceMatrixView<T>{}, true,
              a0.res_w.blk_idx, a0.res_w.off_w, g_post_gram);
        } else {
          blas::axpy<T>(ctx, dg_cur.size(), T(1), da_cur.data(), dg_cur.data());
        }
      }
      if (a0.has_out_proj) {
        detail::linear_vjp_chunked<T>(
            ctx, B_c, B_total, ne, a0_attn_out, ConstDeviceMatrixView<T>(P + a0.o_w.off_w, d_a, d_a), da_cur, d_tmp_a,
            eff_grad_acc ? DeviceMatrixView<T>(eff_grad_acc + a0.o_w.off_w, d_a, d_a) : DeviceMatrixView<T>{}, nullptr,
            true, false, kfac_stats, a0.o_w.blk_idx, false, spring_buf, a0.o_w.off_w, 0, linear_walker_weights);
        std::swap(da_cur, d_tmp_a);
      }
      run_attn_bwd(q0, k0, v0, p0_probs, da_cur);
      linear_vjp_precomp_A(
          ne, g_post[0], ConstDeviceMatrixView<T>(P + a0.q_w.off_w, d_g, d_qk), dQ, dg_cur,
          eff_grad_acc ? DeviceMatrixView<T>(eff_grad_acc + a0.q_w.off_w, d_g, d_qk) : DeviceMatrixView<T>{}, true,
          a0.q_w.blk_idx, a0.q_w.off_w, g_post_gram);
      linear_vjp_precomp_A(
          ne, g_post[0], ConstDeviceMatrixView<T>(P + a0.k_w.off_w, d_g, d_qk), dK, dg_cur,
          eff_grad_acc ? DeviceMatrixView<T>(eff_grad_acc + a0.k_w.off_w, d_g, d_qk) : DeviceMatrixView<T>{}, true,
          a0.k_w.blk_idx, a0.k_w.off_w, g_post_gram);
      linear_vjp_precomp_A(
          ne, g_post[0], ConstDeviceMatrixView<T>(P + a0.v_w.off_w, d_g, d_a), dV, dg_cur,
          eff_grad_acc ? DeviceMatrixView<T>(eff_grad_acc + a0.v_w.off_w, d_g, d_a) : DeviceMatrixView<T>{}, true,
          a0.v_w.blk_idx, a0.v_w.off_w, g_post_gram);
      nf_jastrow_fast::launch_pair_w_upair_vjp_kfac_fast<T>(
          ctx, ctx.arena(), B_c, B_total, ne, n_upairs, H, pair_f_u,
          ConstDeviceMatrixView<T>(P + a0.pair_w.off_w, kPairFeatDim, H), dB,
          eff_grad_acc ? DeviceMatrixView<T>(eff_grad_acc + a0.pair_w.off_w, kPairFeatDim, H) : DeviceMatrixView<T>{},
          kfac_stats, a0.pair_w.blk_idx, pair_f_gram, spring_buf, a0.pair_w.off_w, linear_walker_weights, dB_sym_u);
    }

    if (cfg_.use_layer_norm) {
      detail_nf::eval_rmsnorm_vjp_helper<T>(ctx, B_c, B_total, ne, d_g, lay_.norm_g[ti], P, g_prenorm[ti], dg_cur,
                                            d_tmp_g, linear_walker_weights, eff_grad_acc, spring_buf, kfac_stats);
      std::swap(dg_cur, d_tmp_g);
    }

    if (ti > 0) {
      DeviceArenaScope gs_scope(ctx.arena());
      const auto& gsr = lay_.g0_scale[ti - 1];
      T* dgs_tok = ctx.arena().alloc<T>(B_c * ne * d_g);
      detail_nf::launch_g0_scale_vjp<T>(ctx, B_c, ne, d_g, g0.data(), P + gsr.off, dg_cur.data(), dg0_acc.data(),
                                        dgs_tok);
      T* dgs_b = ctx.arena().alloc<T>(B_c * d_g);
      detail_nf::launch_reduce_scale_per_walker<T>(ctx, B_c, ne, d_g, dgs_tok, dgs_b);
      detail::commit_per_walker_param_block<T>(ctx, B_c, B_total, dgs_b, gsr.off, d_g, linear_walker_weights,
                                               eff_grad_acc, spring_buf, kfac_stats, gsr.blk_idx);
    }

    {
      DeviceArenaScope mlp_bwd_scope(ctx.arena());
      DeviceMatrixView<T> dz = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, d_g);
      FERMINET_CUDA_CHECK(
          cudaMemcpyAsync(dz.data(), dg_cur.data(), dg_cur.size() * sizeof(T), cudaMemcpyDeviceToDevice, ctx.stream()));
      for (std::size_t pi = lay_.mlp[ti].size(); pi-- > 0;) {
        const auto& mr = lay_.mlp[ti][pi];
        cuda_tanh_vjp_from_output<T>(ctx, mlp_y[ti][pi].data(), dz.data(), dz.data(), dz.size(), false);
        DeviceMatrixView<T> dz_prev =
            (pi == 0) ? dg_cur : make_device_arena_matrix<T>(ctx.arena(), B_c * ne, mr.in_dim);
        detail::linear_vjp_chunked<T>(
            ctx, B_c, B_total, ne, mlp_x[ti][pi], ConstDeviceMatrixView<T>(P + mr.off_w, mr.in_dim, mr.out_dim), dz,
            dz_prev,
            eff_grad_acc ? DeviceMatrixView<T>(eff_grad_acc + mr.off_w, mr.in_dim, mr.out_dim) : DeviceMatrixView<T>{},
            eff_grad_acc ? (eff_grad_acc + mr.off_b) : nullptr, true, (pi == 0), kfac_stats, mr.blk_idx, true,
            spring_buf, mr.off_w, mr.off_b, linear_walker_weights);
        dz = dz_prev;
      }
    }
  }

  blas::axpy<T>(ctx, dg_cur.size(), T(1), dg0_acc.data(), dg_cur.data());
  detail::linear_vjp_chunked<T>(
      ctx, B_c, B_total, ne, feat, ConstDeviceMatrixView<T>(P + lay_.embed.off_w, d_in, d_g), dg_cur, {},
      eff_grad_acc ? DeviceMatrixView<T>(eff_grad_acc + lay_.embed.off_w, d_in, d_g) : DeviceMatrixView<T>{}, nullptr,
      true, false, kfac_stats, lay_.embed.blk_idx, false, spring_buf, lay_.embed.off_w, 0, linear_walker_weights);
}

template void nf_forward_backbone<float>(const GpuNodusFormer<float>&,
                                         CudaContext&,
                                         std::size_t,
                                         bool,
                                         std::size_t,
                                         DeviceMatrixView<float>,
                                         ConstDeviceMatrixView<float>,
                                         NodusBackboneState<float>&,
                                         bool);
template void nf_forward_backbone<double>(const GpuNodusFormer<double>&,
                                          CudaContext&,
                                          std::size_t,
                                          bool,
                                          std::size_t,
                                          DeviceMatrixView<double>,
                                          ConstDeviceMatrixView<double>,
                                          NodusBackboneState<double>&,
                                          bool);
template void nf_backward_backbone<float>(const GpuNodusFormer<float>&,
                                          CudaContext&,
                                          std::size_t,
                                          std::size_t,
                                          DeviceMatrixView<float>,
                                          ConstDeviceMatrixView<float>,
                                          const NodusBackboneState<float>&,
                                          DeviceMatrixView<float>,
                                          DeviceMatrixView<float>,
                                          float*,
                                          DeviceKfacStats<float>*,
                                          DeviceMatrixView<float>,
                                          const float*);
template void nf_backward_backbone<double>(const GpuNodusFormer<double>&,
                                           CudaContext&,
                                           std::size_t,
                                           std::size_t,
                                           DeviceMatrixView<double>,
                                           ConstDeviceMatrixView<double>,
                                           const NodusBackboneState<double>&,
                                           DeviceMatrixView<double>,
                                           DeviceMatrixView<double>,
                                           double*,
                                           DeviceKfacStats<double>*,
                                           DeviceMatrixView<double>,
                                           const double*);

}  // namespace detail_nf

template <typename T>
void GpuNodusFormer<T>::eval_param_grad_chunk(CudaContext& ctx,
                                              std::size_t B_c,
                                              std::size_t B_total,
                                              const T* d_R_c,
                                              const T* d_weights_c,
                                              T* d_grad_params_acc,
                                              bool first_chunk,
                                              DeviceMatrixView<T> d_spring_O_c,
                                              DeviceKfacStats<T>* kfac_stats,
                                              T* d_sign_c,
                                              T* d_log_abs_c,
                                              bool reuse,
                                              std::size_t offset,
                                              const T* d_state_coeffs_c,
                                              std::size_t state_coeff_stride) const {
  (void)first_chunk;
  const MatmulPrecision dmma_mode =
      (std::is_same_v<T, double> && ctx.matmul_precision() == MatmulPrecision::kPedanticFp32 && ctx.props().major >= 8)
          ? MatmulPrecision::kDefaultFp32
          : ctx.matmul_precision();
  ScopedMatmulPrecision fp64_dmma_vjp_guard(ctx, dmma_mode);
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
  const bool use_pg_attn_fwd_fast =
      ((cfg_.qk_dim == 32 && cfg_.heads_dim == 32) || (cfg_.qk_dim == 48 && cfg_.heads_dim == 48) ||
       (cfg_.qk_dim == 64 && cfg_.heads_dim == 64)) &&
      nf_valgrad_fast::can_use_attn_fwd_smem<T>(ctx, ne, cfg_.qk_dim, cfg_.heads_dim);
  auto view = [&](DeviceBuffer<T>& buf, std::size_t rows, std::size_t cols) {
    return DeviceMatrixView<T>(buf.data() + offset * rows * cols, B_c * rows, cols);
  };

  const bool has_caller_spring = !d_spring_O_c.empty();
  DeviceMatrixView<T> spring_buf = d_spring_O_c;
  if (has_caller_spring) {
    FERMINET_CUDA_CHECK(cudaMemsetAsync(spring_buf.data(), 0, spring_buf.size() * sizeof(T), ctx.stream()));
  }

  const bool unit_seed_kfac_only = (!has_caller_spring && kfac_stats != nullptr);
  const bool use_unit_seed_then_contract = (has_caller_spring && d_weights_c != nullptr);
  const T* slater_weights = (has_caller_spring || unit_seed_kfac_only) ? nullptr : d_weights_c;
  const T* linear_walker_weights = unit_seed_kfac_only ? d_weights_c : nullptr;
  T* eff_grad_acc = use_unit_seed_then_contract ? nullptr : d_grad_params_acc;
  const bool multi_state_vjp = (d_state_coeffs_c != nullptr);
  T* d_ms_u_sum = nullptr;
  T* d_ms_uw_sum = nullptr;
  if (multi_state_vjp) {
    d_ms_u_sum = ctx.arena().alloc<T>(B_c);
    d_ms_uw_sum = ctx.arena().alloc<T>(B_c);
    reduce_state_coeffs_sum_kernel<T><<<static_cast<unsigned int>((B_c + 255) / 256), 256, 0, ctx.stream()>>>(
        B_c, lay_.num_states, d_state_coeffs_c, state_coeff_stride, d_weights_c, d_ms_u_sum, d_ms_uw_sum);
    FERMINET_CUDA_LAUNCH_CHECK();
  }
  const T* jastrow_seed =
      multi_state_vjp ? ((has_caller_spring || unit_seed_kfac_only) ? d_ms_u_sum : d_ms_uw_sum) : slater_weights;

  const std::size_t n_upairs = (ne * (ne - 1)) / 2;
  T* d_ae = (na > 0) ? ctx.arena().alloc<T>(B_c * ne * na * 3) : nullptr;
  T* d_r_ae = (na > 0) ? ctx.arena().alloc<T>(B_c * ne * na) : nullptr;
  if (na > 0) {
    detail_nf::launch_build_raw_ae_only<T>(ctx, B_c, ne, na, d_R_c, d_atoms_.data(), d_ae, d_r_ae);
  }

  DeviceMatrixView<T> feat =
      reuse ? view(tape_.features, ne, d_in) : make_device_arena_matrix<T>(ctx.arena(), B_c * ne, d_in);
  if (!reuse) {
    detail_nf::launch_build_1e_feat_with_spin_primal<T>(
        ctx, B_c, detail::GpuFeatureParams::from_spec(lay_.feat_spec, d_z_scales_.data()), d_ae, d_r_ae,
        d_spins_.data(), feat.data());
  }

  DeviceMatrixView<T> pair_f_u =
      (n_upairs > 0) ? make_device_arena_matrix<T>(ctx.arena(), B_c * n_upairs, kPairFeatDim) : DeviceMatrixView<T>{};
  if (n_upairs > 0) {
    const std::size_t def_smem = ctx.props().shared_mem_per_block;
    const std::size_t rbf_smem = (4 * ne) * sizeof(T);
    if (rbf_smem <= def_smem && B_c <= 65535) {
      const std::size_t rbf_pb = std::min<std::size_t>(std::max<std::size_t>(1, (512 + B_c - 1) / B_c),
                                                       std::max<std::size_t>(1, (ne + 15) / 16));
      const dim3 rbf_grid(static_cast<unsigned int>(rbf_pb), static_cast<unsigned int>(B_c));
      if (cfg_.use_core_rbf()) {
        nf_valgrad_fast::valgrad_build_upair_rbf_smem_kernel<T, false, true><<<rbf_grid, 256, rbf_smem, ctx.stream()>>>(
            B_c, static_cast<unsigned int>(ne), static_cast<unsigned int>(n_upairs), d_R_c, d_spins_.data(),
            pair_f_u.data(), nullptr);
        FERMINET_CUDA_LAUNCH_CHECK();
      } else {
        nf_valgrad_fast::valgrad_build_upair_rbf_smem_kernel<T, false, false>
            <<<rbf_grid, 256, rbf_smem, ctx.stream()>>>(B_c, static_cast<unsigned int>(ne),
                                                        static_cast<unsigned int>(n_upairs), d_R_c, d_spins_.data(),
                                                        pair_f_u.data(), nullptr);
        FERMINET_CUDA_LAUNCH_CHECK();
      }
    } else {
      nf_jastrow_fast::launch_build_upair_rbf_primal_fast<T>(ctx, B_c, ne, n_upairs, d_R_c, d_spins_.data(),
                                                             pair_f_u.data(), nullptr, cfg_.use_core_rbf());
    }
  }

  NodusBackboneState<T> bb_st;
  detail_nf::nf_forward_backbone<T>(*this, ctx, B_c, reuse, offset, feat, pair_f_u, bb_st, use_pg_attn_fwd_fast);
  auto& g0 = bb_st.g0;
  auto& mlp_x = bb_st.mlp_x;
  auto& mlp_y = bb_st.mlp_y;
  auto& g_prenorm = bb_st.g_prenorm;
  auto& g_post = bb_st.g_post;
  auto& q0 = bb_st.q0;
  auto& k0 = bb_st.k0;
  auto& v0 = bb_st.v0;
  auto& a0_attn_out = bb_st.a0_attn_out;
  auto& a0_prenorm = bb_st.a0_prenorm;
  auto& a_cur = bb_st.a_cur;
  auto& p0_probs = bb_st.p0_probs;
  auto& da_in = bb_st.da_in;
  auto& dq_mat = bb_st.dq_mat;
  auto& dk_mat = bb_st.dk_mat;
  auto& dv_mat = bb_st.dv_mat;
  auto& dp_probs = bb_st.dp_probs;
  auto& da_attn_out = bb_st.da_attn_out;
  auto& da_after_attn = bb_st.da_after_attn;
  auto& dm_tanh = bb_st.dm_tanh;
  auto& da_prenorm = bb_st.da_prenorm;
  auto& g_cur = bb_st.g_cur;
  // Allocate `dg_cur` & `da_cur` before scoped Jastrow & Determinant forward+VJP blocks!
  DeviceMatrixView<T> dg_cur = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, d_g);
  DeviceMatrixView<T> da_cur = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, d_a);
  FERMINET_CUDA_CHECK(cudaMemsetAsync(dg_cur.data(), 0, dg_cur.size() * sizeof(T), ctx.stream()));
  FERMINET_CUDA_CHECK(cudaMemsetAsync(da_cur.data(), 0, da_cur.size() * sizeof(T), ctx.stream()));

  T* j_simple = nullptr;
  if (lay_.jas_spec.kind == net::JastrowKind::kSimpleEE) {
    if (!reuse && d_log_abs_c != nullptr)
      j_simple = ctx.arena().alloc<T>(B_c);
    const auto jp_vjp = detail::GpuJastrowParams::from_spec(lay_.jas_spec);
    const T* jas_w = multi_state_vjp ? d_ms_uw_sum : (unit_seed_kfac_only ? d_weights_c : slater_weights);
    nf_jastrow_fast::launch_simple_jastrow_upair_primal_and_vjp_fast<T>(ctx, ctx.arena(), B_c, B_total, jp_vjp, P,
                                                                        d_R_c, j_simple, /*do_vjp=*/true, jas_w,
                                                                        eff_grad_acc, spring_buf, kfac_stats);
    if (multi_state_vjp && !spring_buf.empty()) {
      scale_simple_jastrow_spring_O_kernel<T><<<static_cast<unsigned int>((B_c + 255) / 256), 256, 0, ctx.stream()>>>(
          B_c, jp_vjp.enabled == 2, jp_vjp.off_ee_iso, jp_vjp.off_ee_anti, jp_vjp.off_ee_par, d_ms_u_sum, spring_buf);
      FERMINET_CUDA_LAUNCH_CHECK();
    }
  }
  if (lay_.has_en_jastrow && na > 0) {
    DeviceArenaScope en_vjp_scope(ctx.arena());
    T* d_en_b = ctx.arena().alloc<T>(B_c * 2 * na);
    eval_en_jastrow_vjp_per_walker_kernel<T>
        <<<static_cast<unsigned int>((B_c * na + 255) / 256), 256, 0, ctx.stream()>>>(
            B_c, ne, na, P + lay_.off_en_jastrow, d_r_ae, d_en_b);
    FERMINET_CUDA_LAUNCH_CHECK();
    if (multi_state_vjp) {
      scale_rows_by_walker_kernel<T><<<static_cast<unsigned int>((B_c * 2 * na + 255) / 256), 256, 0, ctx.stream()>>>(
          B_c, 2 * na, d_ms_u_sum, d_en_b);
      FERMINET_CUDA_LAUNCH_CHECK();
    }
    detail::commit_per_walker_param_block<T>(ctx, B_c, B_total, d_en_b, lay_.off_en_jastrow, 2 * na,
                                             use_unit_seed_then_contract ? nullptr : d_weights_c, eff_grad_acc,
                                             spring_buf, kfac_stats, lay_.blk_en_jastrow);
  }

  T* j_mb = (!reuse && lay_.mbj.enabled && d_log_abs_c != nullptr) ? ctx.arena().alloc<T>(B_c) : nullptr;
  if (lay_.mbj.enabled) {
    DeviceArenaScope mb_vjp_scope(ctx.arena());
    const std::size_t d_h = cfg_.mb_jastrow_hidden_dim;
    DeviceMatrixView<T> h_mb = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, d_h);
    blas::gemm<T>(ctx, a_cur, ConstDeviceMatrixView<T>(P + lay_.mbj.w1.off_w, d_a, d_h), h_mb);
    detail_nf::launch_tanh_bias_nf<T>(ctx, h_mb.data(), P + lay_.mbj.off_b1, h_mb.data(), B_c * ne, d_h);
    if (j_mb != nullptr) {
      detail_nf::launch_mb_jastrow_sum_primal<T>(ctx, true, B_c, ne, d_h, h_mb.data(), nullptr, P + lay_.mbj.w2.off_w,
                                                 j_mb);
    }
    DeviceMatrixView<T> dz_mb = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, 1);
    fill_mb_dz_kernel<T><<<static_cast<unsigned int>((B_c * ne + 255) / 256), 256, 0, ctx.stream()>>>(
        B_c, ne, jastrow_seed, dz_mb.data());
    FERMINET_CUDA_LAUNCH_CHECK();
    DeviceMatrixView<T> dh_mb = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, d_h);
    detail::linear_vjp_chunked<T>(
        ctx, B_c, B_total, ne, h_mb, ConstDeviceMatrixView<T>(P + lay_.mbj.w2.off_w, d_h, 1), dz_mb, dh_mb,
        eff_grad_acc ? DeviceMatrixView<T>(eff_grad_acc + lay_.mbj.w2.off_w, d_h, 1) : DeviceMatrixView<T>{}, nullptr,
        true, false, kfac_stats, lay_.mbj.w2.blk_idx, false, spring_buf, lay_.mbj.w2.off_w, 0, linear_walker_weights);
    cuda_tanh_vjp_from_output<T>(ctx, h_mb.data(), dh_mb.data(), dh_mb.data(), dh_mb.size(), false);
    detail::linear_vjp_chunked<T>(
        ctx, B_c, B_total, ne, a_cur, ConstDeviceMatrixView<T>(P + lay_.mbj.w1.off_w, d_a, d_h), dh_mb, da_cur,
        eff_grad_acc ? DeviceMatrixView<T>(eff_grad_acc + lay_.mbj.w1.off_w, d_a, d_h) : DeviceMatrixView<T>{},
        eff_grad_acc ? (eff_grad_acc + lay_.mbj.off_b1) : nullptr, true, /*accum_dx=*/true, kfac_stats,
        lay_.mbj.w1.blk_idx, true, spring_buf, lay_.mbj.w1.off_w, lay_.mbj.off_b1, linear_walker_weights);
  }

  T* j_neural = (!reuse && lay_.nj.enabled && d_log_abs_c != nullptr) ? ctx.arena().alloc<T>(B_c) : nullptr;
  if (lay_.nj.enabled) {
    DeviceArenaScope nj_vjp_scope(ctx.arena());
    const std::size_t d_u = cfg_.pair_jastrow_ctx_dim;
    const std::size_t d_h = cfg_.pair_jastrow_hidden_dim;
    const net::PairDamping<T> damping(cfg_.pair_jastrow_r0, cfg_.pair_jastrow_cutoff);
    DeviceMatrixView<T> nj_u, nj_pctx_u, nj_h_u;
    T* j_neural_tmp = nullptr;
    T* nj_dz_u = nullptr;
    DeviceMatrixView<T> precomp_nj_u = (reuse && n_upairs > 0) ? view(tape_.nj_u, ne, d_u) : DeviceMatrixView<T>{};
    nf_jastrow_fast::launch_nj_upair_forward_for_vjp_fast<T>(
        ctx, ctx.arena(), B_c, ne, n_upairs, d_g, d_u, d_h, static_cast<T>(cfg_.pair_jastrow_scale), damping, d_R_c,
        pair_f_u, g_cur, P, lay_.nj.w_u.off_w, lay_.nj.w1.off_w, lay_.nj.off_b1, lay_.nj.w2.off_w, jastrow_seed, nj_u,
        nj_pctx_u, nj_h_u, j_neural_tmp, nj_dz_u, precomp_nj_u,
        /*need_j_out=*/(j_neural != nullptr));
    if (j_neural != nullptr && j_neural_tmp != nullptr) {
      FERMINET_CUDA_CHECK(
          cudaMemcpyAsync(j_neural, j_neural_tmp, B_c * sizeof(T), cudaMemcpyDeviceToDevice, ctx.stream()));
    }
    nf_jastrow_fast::launch_nj_upair_vjp_kfac_fast<T>(
        ctx, ctx.arena(), B_c, B_total, ne, n_upairs, d_g, d_u, d_h, g_cur, nj_u, nj_pctx_u, nj_h_u, nj_dz_u, P,
        lay_.nj.w1.off_w, lay_.nj.off_b1, lay_.nj.w1.blk_idx, lay_.nj.w2.off_w, lay_.nj.w2.blk_idx, lay_.nj.w_u.off_w,
        lay_.nj.w_u.blk_idx, eff_grad_acc, dg_cur, kfac_stats, spring_buf, linear_walker_weights);
  }

  // Scoped Orbital + Low-Rank Determinant Forward & Backward (`full_A`, `ainv_k`, `o1_lin`, etc.
  // all freed right after `dg_cur`/`da_cur` receive orbital gradients!)
  {
    DeviceArenaScope det_vjp_scope(ctx.arena());
    const std::size_t n_ch = lay_.active_spin_counts.size();
    std::vector<DeviceMatrixView<T>> g_ch_v(n_ch), a_ch_v(n_ch), o1_lin(n_ch), olr_lin(n_ch);
    T* full_A = ctx.arena().alloc<T>(B_c * k_tot * ne * ne);
    T* plr = (reuse && rank > 0) ? (tape_.plr.data() + offset * k_tot * ne * rank)
                                 : ctx.arena().alloc<T>(B_c * k_tot * ne * rank);
    const T* P_env_vjp =
        reuse ? P : detail_nf::build_eff_params_if_needed<T>(ctx, ctx.arena(), cfg_, lay_, num_params_, P);
    const bool use_lr_norm = detail_nf::needs_nf_lr_head_norm(cfg_, lay_);
    double* d_lv_inv_r = nullptr;
    const T* v_eff_vjp = detail_nf::get_eff_lv_ptr<T>(ctx, ctx.arena(), cfg_, lay_, P, &d_lv_inv_r);
    std::vector<const T*> w_olr_eff(n_ch, nullptr);
    std::vector<double*> d_olr_inv_r(n_ch, nullptr);
    for (std::size_t ch = 0; ch < n_ch; ++ch) {
      w_olr_eff[ch] = get_eff_olr_ptr<T>(ctx, ctx.arena(), cfg_, lay_, ch, P, &d_olr_inv_r[ch]);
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
        a_ch_v[ch] = make_device_arena_matrix<T>(ctx.arena(), B_c * ns, d_a);
        detail_nf::launch_gather_spin_rows<T>(ctx, B_c, ne, ns, s0, d_a, a_cur.data(), a_ch_v[ch].data());
        if (reuse) {
          o1_lin[ch] = view(tape_.orbitals[ch], ns, m1);
          olr_lin[ch] = (rank > 0) ? view(tape_.lowrank[ch], ns, mr) : DeviceMatrixView<T>{};
          continue;
        }
        o1_lin[ch] = make_device_arena_matrix<T>(ctx.arena(), B_c * ns, m1);
        const auto& o1 = lay_.orbital_1e[ch];
        blas::gemm<T>(ctx, g_ch_v[ch], ConstDeviceMatrixView<T>(P + o1.off_w, d_g, m1), o1_lin[ch]);
        {
          DeviceArenaScope env_scope(ctx.arena());
          DeviceMatrixView<T> env1 = make_device_arena_matrix<T>(ctx.arena(), B_c * ns, m1);
          detail::cuda_eval_envelope_channel_primal_batch<T>(ctx, B_c, ne, s0, lay_.env_1e_spec, ch, P_env_vjp,
                                                             d_kpoints_.data(), d_ae, d_r_ae, env1);
          detail_nf::launch_scatter_orb_env<T>(ctx, B_c, ne, ns, s0, k_tot, ne, o1_lin[ch].data(),
                                               o1.has_bias ? (P + o1.off_b) : nullptr, env1.data(), o1_lin[ch].data(),
                                               full_A);
        }

        olr_lin[ch] = make_device_arena_matrix<T>(ctx.arena(), B_c * ns, mr);
        blas::gemm<T>(ctx, a_ch_v[ch], ConstDeviceMatrixView<T>(w_olr_eff[ch], d_a, mr), olr_lin[ch]);
        {
          DeviceArenaScope env_scope(ctx.arena());
          DeviceMatrixView<T> envr = make_device_arena_matrix<T>(ctx.arena(), B_c * ns, mr);
          detail::cuda_eval_envelope_channel_primal_batch<T>(ctx, B_c, ne, s0, lay_.env_lr_spec, ch, P_env_vjp,
                                                             d_kpoints_.data(), d_ae, d_r_ae, envr);
          detail_nf::launch_scatter_orb_env<T>(ctx, B_c, ne, ns, s0, k_tot, rank, olr_lin[ch].data(), nullptr,
                                               envr.data(), nullptr, plr);
        }
      }
    }

    if (!reuse) {
      detail_nf::launch_assemble_lowrank_A<T>(ctx, B_c, k_tot, ne, rank, nullptr, plr, v_eff_vjp, full_A);
    }

    const std::size_t M_mats = B_c * k_tot;
    const std::size_t s_idx_vjp = (this->active_state() < lay_.num_states) ? this->active_state() : 0;
    const T* det_log_w_vjp = lay_.has_det_weights ? (P + lay_.off_det_log_weights) : nullptr;
    T* d_det_w_b = lay_.has_det_weights ? ctx.arena().alloc<T>(M_mats) : nullptr;
    T* dA = full_A;  // Reuse `full_A` in-place after `ainv_k` is computed!
    if (reuse) {
      const std::size_t count = M_mats * ne * ne;
      if (count > 0) {
        checkpoint_slater_adjoint<T><<<static_cast<unsigned int>((count + 255) / 256), 256, 0, ctx.stream()>>>(
            ne, k_tot, count, tape_.inverse.data() + offset * k_tot * ne * ne, tape_.weights.data() + offset * k_tot,
            slater_weights, dA);
        FERMINET_CUDA_LAUNCH_CHECK();
      }
      if (lay_.has_det_weights) {
        det_weights_vjp_from_tape_kernel<T>
            <<<static_cast<unsigned int>((B_c * 32 + 127) / 128), 128, 0, ctx.stream()>>>(
                B_c, k_tot, cfg_.determinants, s_idx_vjp, tape_.weights.data() + offset * k_tot, d_det_w_b);
        FERMINET_CUDA_LAUNCH_CHECK();
      }
      if (d_sign_c != nullptr) {
        FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_sign_c, tape_.slater_sign.data() + offset, B_c * sizeof(T),
                                            cudaMemcpyDeviceToDevice, ctx.stream()));
      }
      if (d_log_abs_c != nullptr) {
        FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_log_abs_c, tape_.slater_log.data() + offset, B_c * sizeof(T),
                                            cudaMemcpyDeviceToDevice, ctx.stream()));
      }
    } else {
      checkpoint_stats_.refactored_matrices += M_mats;
      DeviceArenaScope inv_scope(ctx.arena());
      double* signs_k = ctx.arena().alloc<double>(M_mats);
      double* logdets_k = ctx.arena().alloc<double>(M_mats);
      T* ainv_k = ctx.arena().alloc<T>(M_mats * ne * ne);
      detail_nf::launch_nf_slogdet_and_inv<T>(ctx, ctx.arena(), M_mats, ne, full_A, signs_k, logdets_k, ainv_k);

      const double s_scale = (s_idx_vjp < cfg_.state_scale.size()) ? cfg_.state_scale[s_idx_vjp] : 0.0;
      if (multi_state_vjp) {
        combine_logsumexp_multistate_vjp_warp_kernel<T>
            <<<dim3(M_mats, (ne + 31) / 32, (ne + 31) / 32), 128, 0, ctx.stream()>>>(
                B_c, k_tot, cfg_.determinants, ne, signs_k, logdets_k, ainv_k, d_state_coeffs_c, state_coeff_stride,
                slater_weights, dA, det_log_w_vjp, d_det_w_b);
        FERMINET_CUDA_LAUNCH_CHECK();
      } else {
        detail_nf::launch_combine_logsumexp_primal_vjp_warp<T>(
            ctx, true, B_c, k_tot, cfg_.determinants, ne, signs_k, logdets_k, ainv_k, j_simple, j_neural, s_scale,
            slater_weights, d_sign_c, d_log_abs_c, dA, s_idx_vjp, det_log_w_vjp, d_det_w_b);
        if (j_mb != nullptr) {
          blas::axpy<T>(ctx, B_c, T(1), j_mb, d_log_abs_c);
        }
        if (lay_.has_en_jastrow && d_log_abs_c != nullptr && na > 0) {
          detail_nf::launch_eval_en_jastrow_primal_accum<T>(ctx, B_c, ne, na, P + lay_.off_en_jastrow, d_r_ae,
                                                            d_log_abs_c);
        }
      }
    }
    if (lay_.has_det_weights) {
      detail::commit_per_walker_param_block<T>(ctx, B_c, B_total, d_det_w_b, lay_.off_det_log_weights, k_tot,
                                               use_unit_seed_then_contract ? nullptr : d_weights_c, eff_grad_acc,
                                               spring_buf, kfac_stats, lay_.blk_det_log_weights);
    }

    T* dP = ctx.arena().alloc<T>(B_c * k_tot * ne * rank);
    if (rank > 0) {
      if (!nf_valgrad_fast::launch_lowrank_dP_smem<T>(ctx, M_mats, k_tot, ne, rank, dA, nullptr, v_eff_vjp, dP)) {
        detail_nf::launch_lowrank_dP<T>(ctx, B_c, k_tot, ne, rank, dA, v_eff_vjp, dP);
      }
    }

    {
      DeviceArenaScope dv_scope(ctx.arena());
      const std::size_t sz_v = k_tot * rank * ne;
      T* dV_b = ctx.arena().alloc<T>(B_c * sz_v);
      blas::gemm_strided_batched<T>(ctx, blas::Transpose::kTrans, blas::Transpose::kNoTrans, rank, ne, ne, T(1), plr,
                                    rank, static_cast<long long>(ne * rank), dA, ne, static_cast<long long>(ne * ne),
                                    T(0), dV_b, ne, static_cast<long long>(rank * ne), M_mats);
      if (use_lr_norm) {
        detail_nf::launch_apply_lv_det_rms_norm_vjp_per_walker<T>(ctx, B_c, k_tot, rank, ne, P + lay_.off_lowrank_v,
                                                                  d_lv_inv_r, dV_b);
      }
      detail::commit_per_walker_param_block<T>(ctx, B_c, B_total, dV_b, lay_.off_lowrank_v, sz_v, linear_walker_weights,
                                               eff_grad_acc, spring_buf,
                                               lay_.lowrank_v_kronecker ? nullptr : kfac_stats, lay_.blk_lowrank_v);
    }
    if (lay_.lowrank_v_kronecker && kfac_stats != nullptr && rank > 0 && B_total > 0 && ne > 0 && k_tot > 0) {
      bool any_lr_kron = false;
      for (std::size_t k = 0; k < k_tot; ++k) {
        const std::size_t blk_k = lay_.blk_lowrank_v_kron[k];
        if (blk_k < kfac_stats->num_blocks() && (*kfac_stats)[blk_k].has_kronecker()) {
          any_lr_kron = true;
          break;
        }
      }
      if (any_lr_kron) {
        const T inv_bn = static_cast<T>(1.0 / static_cast<double>(B_total * ne));
        const T two_inv_bn = static_cast<T>(2.0 / static_cast<double>(B_total * ne));
        {
          DeviceArenaScope a_scope(ctx.arena());
          const std::size_t p_tot = B_c * k_tot * ne * rank;
          T* p_k_all = ctx.arena().alloc<T>(p_tot);
          T* a_all = ctx.arena().alloc<T>(k_tot * rank * rank);
          transpose_bkm_to_kbm_kernel<T><<<static_cast<unsigned int>((p_tot + 255) / 256), 256, 0, ctx.stream()>>>(
              B_c, k_tot, ne * rank, plr, p_k_all);
          FERMINET_CUDA_LAUNCH_CHECK();
          blas::gemm_strided_batched<T>(ctx, blas::Transpose::kTrans, blas::Transpose::kNoTrans, rank, rank, B_c * ne,
                                        inv_bn, p_k_all, rank, static_cast<long long>(B_c * ne * rank), p_k_all, rank,
                                        static_cast<long long>(B_c * ne * rank), T(0), a_all, rank,
                                        static_cast<long long>(rank * rank), k_tot);
          for (std::size_t k = 0; k < k_tot; ++k) {
            const std::size_t blk_k = lay_.blk_lowrank_v_kron[k];
            if (blk_k >= kfac_stats->num_blocks() || !(*kfac_stats)[blk_k].has_kronecker()) {
              continue;
            }
            blas::axpy<T>(ctx, rank * rank, T(1), a_all + k * rank * rank, (*kfac_stats)[blk_k].d_A_ptr(0));
          }
        }
        {
          DeviceArenaScope g_scope(ctx.arena());
          const std::size_t da_tot = B_c * k_tot * ne * ne;
          T* da_k_all = ctx.arena().alloc<T>(da_tot);
          T* g_all = ctx.arena().alloc<T>(k_tot * ne * ne);
          transpose_bkm_to_kbm_kernel<T><<<static_cast<unsigned int>((da_tot + 255) / 256), 256, 0, ctx.stream()>>>(
              B_c, k_tot, ne * ne, dA, da_k_all);
          FERMINET_CUDA_LAUNCH_CHECK();
          blas::gemm_strided_batched<T>(ctx, blas::Transpose::kTrans, blas::Transpose::kNoTrans, ne, ne, B_c * ne,
                                        two_inv_bn, da_k_all, ne, static_cast<long long>(B_c * ne * ne), da_k_all, ne,
                                        static_cast<long long>(B_c * ne * ne), T(0), g_all, ne,
                                        static_cast<long long>(ne * ne), k_tot);
          for (std::size_t k = 0; k < k_tot; ++k) {
            const std::size_t blk_k = lay_.blk_lowrank_v_kron[k];
            if (blk_k >= kfac_stats->num_blocks() || !(*kfac_stats)[blk_k].has_kronecker()) {
              continue;
            }
            blas::axpy<T>(ctx, ne * ne, T(1), g_all + k * ne * ne, (*kfac_stats)[blk_k].d_G_ptr(0));
          }
        }
      }
    }

    for (std::size_t ch = 0; ch < n_ch; ++ch) {
      DeviceArenaScope ch_bwd_scope(ctx.arena());
      const std::size_t ns = lay_.active_spin_counts[ch];
      const std::size_t s0 = lay_.active_spin_offsets[ch];
      const std::size_t m1 = k_tot * ne;
      const std::size_t mr = k_tot * rank;

      DeviceMatrixView<T> dY1 = make_device_arena_matrix<T>(ctx.arena(), B_c * ns, m1);
      detail_nf::launch_gather_dorb_channel<T>(ctx, B_c, ne, ns, s0, k_tot, ne, dA, dY1.data());
      DeviceMatrixView<T> dX1 = make_device_arena_matrix<T>(ctx.arena(), B_c * ns, m1);
      detail_nf::eval_nf_envelope_channel_vjp<T>(ctx, B_c, B_total, ne, s0, cfg_, lay_.env_1e_spec, ch, P,
                                                 d_kpoints_.data(), d_ae, d_r_ae, o1_lin[ch], dY1, dX1, eff_grad_acc,
                                                 spring_buf, kfac_stats, linear_walker_weights);
      DeviceMatrixView<T> dg_ch = make_device_arena_matrix<T>(ctx.arena(), B_c * ns, d_g);
      const auto& o1 = lay_.orbital_1e[ch];
      detail::linear_vjp_chunked<T>(
          ctx, B_c, B_total, ns, g_ch_v[ch], ConstDeviceMatrixView<T>(P + o1.off_w, d_g, m1), dX1, dg_ch,
          eff_grad_acc ? DeviceMatrixView<T>(eff_grad_acc + o1.off_w, d_g, m1) : DeviceMatrixView<T>{},
          (eff_grad_acc && o1.has_bias) ? (eff_grad_acc + o1.off_b) : nullptr, true, false, kfac_stats, o1.blk_idx,
          o1.has_bias, spring_buf, o1.off_w, o1.off_b, linear_walker_weights);
      detail_nf::launch_scatter_add_spin_dx<T>(ctx, B_c, ne, ns, s0, d_g, dg_ch.data(), dg_cur.data());

      DeviceMatrixView<T> dYr = make_device_arena_matrix<T>(ctx.arena(), B_c * ns, mr);
      detail_nf::launch_gather_dorb_channel<T>(ctx, B_c, ne, ns, s0, k_tot, rank, dP, dYr.data());
      DeviceMatrixView<T> dXr = make_device_arena_matrix<T>(ctx.arena(), B_c * ns, mr);
      detail_nf::eval_nf_envelope_channel_vjp<T>(ctx, B_c, B_total, ne, s0, cfg_, lay_.env_lr_spec, ch, P,
                                                 d_kpoints_.data(), d_ae, d_r_ae, olr_lin[ch], dYr, dXr, eff_grad_acc,
                                                 spring_buf, kfac_stats, linear_walker_weights);
      DeviceMatrixView<T> da_ch = make_device_arena_matrix<T>(ctx.arena(), B_c * ns, d_a);
      const auto& olr = lay_.orbital_lr[ch];
      if (use_lr_norm) {
        DeviceArenaScope olr_bwd_scope(ctx.arena());
        DeviceMatrixView<T> dW_eff =
            eff_grad_acc ? make_device_arena_matrix<T>(ctx.arena(), d_a, mr) : DeviceMatrixView<T>{};
        detail::linear_vjp_chunked<T>(ctx, B_c, B_total, ns, a_ch_v[ch],
                                      ConstDeviceMatrixView<T>(w_olr_eff[ch], d_a, mr), dXr, da_ch, dW_eff, nullptr,
                                      /*accumulate_params=*/false, /*accumulate_dx=*/false, kfac_stats, olr.blk_idx,
                                      false, spring_buf, olr.off_w, 0, linear_walker_weights);
        if (eff_grad_acc != nullptr) {
          detail_nf::launch_apply_olr_det_rms_norm_vjp_accum<T>(ctx, d_a, k_tot, rank, P + olr.off_w, d_olr_inv_r[ch],
                                                                dW_eff.data(), eff_grad_acc + olr.off_w);
        }
        if (!spring_buf.empty()) {
          apply_olr_det_rms_norm_vjp_per_walker_kernel<T>
              <<<static_cast<unsigned int>((B_c * k_tot + 3) / 4), 128, 0, ctx.stream()>>>(
                  B_c, d_a, k_tot, rank, P + olr.off_w, d_olr_inv_r[ch], spring_buf.data() + olr.off_w,
                  spring_buf.ld());
          FERMINET_CUDA_LAUNCH_CHECK();
        }
      } else {
        detail::linear_vjp_chunked<T>(
            ctx, B_c, B_total, ns, a_ch_v[ch], ConstDeviceMatrixView<T>(P + olr.off_w, d_a, mr), dXr, da_ch,
            eff_grad_acc ? DeviceMatrixView<T>(eff_grad_acc + olr.off_w, d_a, mr) : DeviceMatrixView<T>{}, nullptr,
            true, false, kfac_stats, olr.blk_idx, false, spring_buf, olr.off_w, 0, linear_walker_weights);
      }
      detail_nf::launch_scatter_add_spin_dx<T>(ctx, B_c, ne, ns, s0, d_a, da_ch.data(), da_cur.data());
    }
  }

  detail_nf::nf_backward_backbone<T>(*this, ctx, B_c, B_total, feat, pair_f_u, bb_st, dg_cur, da_cur, eff_grad_acc,
                                     kfac_stats, spring_buf, linear_walker_weights);
  if (kfac_stats != nullptr && !spring_buf.empty()) {
    detail::accumulate_kfac_diagonals_from_spring_O<T>(ctx, B_c, B_total, spring_buf, *kfac_stats);
  }
  if (use_unit_seed_then_contract && d_grad_params_acc != nullptr) {
    blas::gemv<T>(ctx, blas::Transpose::kTrans, B_c, num_params_, T(1), spring_buf.data(), spring_buf.ld(), d_weights_c,
                  T(1), d_grad_params_acc);
  }
}

template <typename T>
void GpuNodusFormer<T>::eval_param_grad_batch_view(CudaContext& ctx,
                                                   std::size_t B,
                                                   const T* d_R,
                                                   const T* d_walker_weights,
                                                   T* d_grad_params_out,
                                                   DeviceMatrixView<T> d_spring_O_out,
                                                   DeviceKfacStats<T>* kfac_stats,
                                                   T* d_sign_out,
                                                   T* d_log_abs_out) const {
  eval_param_grad_batch_view_impl(ctx, B, d_R, nullptr, d_walker_weights, d_grad_params_out, d_spring_O_out, kfac_stats,
                                  d_sign_out, d_log_abs_out);
}

template <typename T>
void GpuNodusFormer<T>::eval_states_param_grad_batch_view(CudaContext& ctx,
                                                          std::size_t B,
                                                          const T* d_R,
                                                          const T* d_state_coeffs_s_x_b,
                                                          const T* d_walker_weights,
                                                          T* d_grad_params_out,
                                                          DeviceMatrixView<T> d_spring_O_out,
                                                          DeviceKfacStats<T>* kfac_stats) const {
  eval_param_grad_batch_view_impl(ctx, B, d_R, d_state_coeffs_s_x_b, d_walker_weights, d_grad_params_out,
                                  d_spring_O_out, kfac_stats, nullptr, nullptr);
}

template <typename T>
void GpuNodusFormer<T>::eval_param_grad_batch_view_impl(CudaContext& ctx,
                                                        std::size_t B,
                                                        const T* d_R,
                                                        const T* d_state_coeffs_s_x_b,
                                                        const T* d_walker_weights,
                                                        T* d_grad_params_out,
                                                        DeviceMatrixView<T> d_spring_O_out,
                                                        DeviceKfacStats<T>* kfac_stats,
                                                        T* d_sign_out,
                                                        T* d_log_abs_out) const {
  const bool multi_state = (d_state_coeffs_s_x_b != nullptr);
  const bool reuse = (!multi_state && B > 0) ? matches_tape(ctx, B, d_R) : false;
  if (d_grad_params_out != nullptr && num_params_ > 0) {
    FERMINET_CUDA_CHECK(cudaMemsetAsync(d_grad_params_out, 0, num_params_ * sizeof(T), ctx.stream()));
  }
  if (kfac_stats != nullptr) {
    kfac_stats->init(blocks_);
    kfac_stats->zero_async(ctx);
  }
  if (B == 0)
    return;

  const std::size_t D = 3 * sys_.num_electrons();
  const std::size_t chunk = this->vjp_chunk_size_;
  this->walker_chunks(
      ctx, B, chunk, this->Vjp, this->vjp_mode(kfac_stats, d_spring_O_out, d_grad_params_out, reuse),
      [&](std::size_t b0, std::size_t B_c) {
        const T* w_c = d_walker_weights ? (d_walker_weights + b0) : nullptr;
        T* s_c = d_sign_out ? (d_sign_out + b0) : nullptr;
        T* l_c = d_log_abs_out ? (d_log_abs_out + b0) : nullptr;
        DeviceMatrixView<T> sp_c = d_spring_O_out.empty()
                                       ? DeviceMatrixView<T>{}
                                       : DeviceMatrixView<T>(d_spring_O_out.data() + b0 * d_spring_O_out.ld(), B_c,
                                                             d_spring_O_out.cols(), d_spring_O_out.ld());
        eval_param_grad_chunk(ctx, B_c, B, d_R + b0 * D, w_c, d_grad_params_out, b0 == 0, sp_c, kfac_stats, s_c, l_c,
                              reuse, b0, multi_state ? (d_state_coeffs_s_x_b + b0) : nullptr, multi_state ? B : 0);
      });

  if (kfac_stats != nullptr && detail_nf::needs_nf_lr_head_norm(cfg_, lay_)) {
    DeviceArenaScope kfac_lr_scope(ctx.arena());
    const std::size_t k_tot = lay_.k_tot;
    const std::size_t rank = cfg_.lowrank_rank;
    const std::size_t d_a = lay_.many_body_dim;
    const std::size_t ne = sys_.num_electrons();
    const std::size_t mr = k_tot * rank;
    const T* P = d_params_.data();
    double* d_inv_r = ctx.arena().alloc<double>(k_tot);
    for (std::size_t ch = 0; ch < lay_.orbital_lr.size(); ++ch) {
      const auto& olr = lay_.orbital_lr[ch];
      if (olr.blk_idx >= kfac_stats->num_blocks() || !(*kfac_stats)[olr.blk_idx].has_kronecker()) {
        continue;
      }
      detail_nf::launch_transform_olr_det_rms_norm<T>(ctx, d_a, k_tot, rank, P + olr.off_w, nullptr, d_inv_r);
      auto g_view = (*kfac_stats)[olr.blk_idx].kron[0].G_view();
      scale_olr_kfac_g_kernel<T><<<static_cast<unsigned int>((mr * mr + 255) / 256), 256, 0, ctx.stream()>>>(
          d_a, k_tot, rank, d_inv_r, g_view.data(), g_view.ld());
      FERMINET_CUDA_LAUNCH_CHECK();
    }
    if (lay_.lowrank_v_kronecker) {
      bool any_lv_kron = false;
      for (std::size_t k = 0; k < k_tot; ++k) {
        const std::size_t blk_k = lay_.blk_lowrank_v_kron[k];
        if (blk_k < kfac_stats->num_blocks() && (*kfac_stats)[blk_k].has_kronecker()) {
          any_lv_kron = true;
          break;
        }
      }
      if (any_lv_kron) {
        detail_nf::launch_transform_lv_det_rms_norm<T>(ctx, k_tot, rank, ne, P + lay_.off_lowrank_v, nullptr, d_inv_r);
        for (std::size_t k = 0; k < k_tot; ++k) {
          const std::size_t blk_k = lay_.blk_lowrank_v_kron[k];
          if (blk_k >= kfac_stats->num_blocks() || !(*kfac_stats)[blk_k].has_kronecker()) {
            continue;
          }
          auto g_view = (*kfac_stats)[blk_k].kron[0].G_view();
          scale_lv_kron_kfac_g_kernel<T><<<static_cast<unsigned int>((ne * ne + 255) / 256), 256, 0, ctx.stream()>>>(
              k, rank, ne, d_inv_r, g_view.data(), g_view.ld());
          FERMINET_CUDA_LAUNCH_CHECK();
        }
      }
    }
  }
}

#define NF_INSTANTIATE_VJP(T)                                                                                          \
  template void GpuNodusFormer<T>::eval_param_grad_chunk(CudaContext&, std::size_t, std::size_t, const T*, const T*,   \
                                                         T*, bool, DeviceMatrixView<T>, DeviceKfacStats<T>*, T*, T*,   \
                                                         bool, std::size_t, const T*, std::size_t) const;              \
  template void GpuNodusFormer<T>::eval_param_grad_batch_view(CudaContext&, std::size_t, const T*, const T*, T*,       \
                                                              DeviceMatrixView<T>, DeviceKfacStats<T>*, T*, T*) const; \
  template void GpuNodusFormer<T>::eval_states_param_grad_batch_view(                                                  \
      CudaContext&, std::size_t, const T*, const T*, const T*, T*, DeviceMatrixView<T>, DeviceKfacStats<T>*) const;    \
  template void GpuNodusFormer<T>::eval_param_grad_batch_view_impl(                                                    \
      CudaContext&, std::size_t, const T*, const T*, const T*, T*, DeviceMatrixView<T>, DeviceKfacStats<T>*, T*, T*)   \
      const;
NF_INSTANTIATE_VJP(float)
NF_INSTANTIATE_VJP(double)
#undef NF_INSTANTIATE_VJP

}  // namespace ferminet::cuda
