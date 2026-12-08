#include "src/cuda/net_common.cuh"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace ferminet::cuda {

// =============================================================================
// DeviceKfacStats<T> Implementation
// =============================================================================

template <typename T>
void DeviceKfacStats<T>::init(const std::vector<ParamBlockMeta>& blocks) {
  if (blocks_.size() == blocks.size()) {
    bool same = true;
    for (std::size_t bi = 0; bi < blocks.size(); ++bi) {
      const ParamBlockMeta& a = blocks_[bi].meta;
      const ParamBlockMeta& b = blocks[bi];
      if (a.offset != b.offset || a.size != b.size || a.kfac_type != b.kfac_type ||
          a.in_dim != b.in_dim || a.out_dim != b.out_dim || a.has_bias != b.has_bias ||
          a.repeat_count != b.repeat_count || a.shape != b.shape) {
        same = false;
        break;
      }
    }
    if (same) return;
  }

  blocks_.clear();
  blocks_.resize(blocks.size());
  for (std::size_t bi = 0; bi < blocks.size(); ++bi) {
    const ParamBlockMeta& m = blocks[bi];
    DeviceKfacBlockStats<T>& st = blocks_[bi];
    st.meta = m;
    if (m.kfac_type == ParamBlockType::DenseKronecker ||
        m.kfac_type == ParamBlockType::RepeatedDenseKronecker) {
      const std::size_t d_a = m.in_dim + (m.has_bias ? 1 : 0);
      const std::size_t d_g = m.out_dim;
      st.kron.resize(1);
      st.kron[0].d_a = d_a;
      st.kron[0].d_g = d_g;
      st.kron[0].d_A.resize(d_a * d_a);
      st.kron[0].d_G.resize(d_g * d_g);
    } else if (m.kfac_type == ParamBlockType::QmcBlockedDense) {
      const std::size_t n_atoms =
          (m.shape.size() >= 3) ? m.shape[2] : std::max<std::size_t>(m.repeat_count, 1);
      const std::size_t d_a = 3;
      const std::size_t d_g = m.out_dim;
      st.kron.resize(n_atoms);
      for (std::size_t j = 0; j < n_atoms; ++j) {
        st.kron[j].d_a = d_a;
        st.kron[j].d_g = d_g;
        st.kron[j].d_A.resize(d_a * d_a);
        st.kron[j].d_G.resize(d_g * d_g);
      }
    } else {
      st.d_diag.resize(m.size);
      st.d_diag_sum.resize(m.size);
    }
  }
}

template <typename T>
void DeviceKfacStats<T>::zero_async(CudaContext& ctx) {
  for (auto& st : blocks_) {
    for (auto& kp : st.kron) {
      kp.d_A.zero(ctx.stream());
      kp.d_G.zero(ctx.stream());
    }
    if (!st.d_diag.empty()) st.d_diag.zero(ctx.stream());
    if (!st.d_diag_sum.empty()) st.d_diag_sum.zero(ctx.stream());
  }
}

template class DeviceKfacStats<float>;
template class DeviceKfacStats<double>;

namespace detail {

namespace {

constexpr double kTwoPi = 6.283185307179586476925286766559;
constexpr double kCuspPar3D = 0.25;
constexpr double kCuspAnti3D = 0.50;

template <typename T>
__global__ void add_const_scalar_kernel(T delta, T* vec, std::size_t n) {
  const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) vec[i] += delta;
}

template <typename T>
__global__ void copy_submat_to_O_kernel(const T* src,
                                        std::size_t B_c,
                                        std::size_t cols,
                                        DeviceMatrixView<T> spring_dO,
                                        std::size_t col_off) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= B_c * cols) return;
  const std::size_t b = idx / cols;
  const std::size_t c = idx % cols;
  spring_dO(b, col_off + c) = src[idx];
}

template <typename T>
__global__ void accum_kfac_diag_from_O_small_kernel(ConstDeviceMatrixView<T> O_c,
                                                    std::size_t param_offset,
                                                    std::size_t param_size,
                                                    double inv_b_total,
                                                    T* diag_sq_acc,
                                                    T* diag_sum_acc) {
  const std::size_t i = static_cast<std::size_t>(blockIdx.x);
  if (i >= param_size) return;

  const int tid = static_cast<int>(threadIdx.x);
  const std::size_t B_c = O_c.rows();
  const std::size_t col = param_offset + i;

  T sum_sq = T(0);
  T sum_val = T(0);
  for (std::size_t b = static_cast<std::size_t>(tid); b < B_c; b += 256) {
    const T g = O_c(b, col);
    if constexpr (std::is_same_v<T, float>) {
      sum_sq = fmaf(g, g, sum_sq);
    } else {
      sum_sq = fma(g, g, sum_sq);
    }
    sum_val += g;
  }
  for (int off = 16; off > 0; off >>= 1) {
    sum_sq += __shfl_xor_sync(0xffffffffu, sum_sq, off);
    sum_val += __shfl_xor_sync(0xffffffffu, sum_val, off);
  }
  __shared__ T s_sq[8];
  __shared__ T s_val[8];
  if ((tid & 31) == 0) {
    s_sq[tid >> 5] = sum_sq;
    s_val[tid >> 5] = sum_val;
  }
  __syncthreads();
  if (tid == 0) {
    double tot_sq = 0.0;
    double tot_val = 0.0;
    for (int w = 0; w < 8; ++w) {
      tot_sq += static_cast<double>(s_sq[w]);
      tot_val += static_cast<double>(s_val[w]);
    }
    diag_sq_acc[i] =
        static_cast<T>(static_cast<double>(diag_sq_acc[i]) + (2.0 * inv_b_total) * tot_sq);
    if (diag_sum_acc != nullptr) {
      diag_sum_acc[i] =
          static_cast<T>(static_cast<double>(diag_sum_acc[i]) + inv_b_total * tot_val);
    }
  }
}

template <typename T>
__global__ void accum_kfac_diag_from_O_tiled_kernel(ConstDeviceMatrixView<T> O_c,
                                                    std::size_t param_offset,
                                                    std::size_t param_size,
                                                    double inv_b_total,
                                                    T* diag_sq_acc,
                                                    T* diag_sum_acc) {
  const int tx = static_cast<int>(threadIdx.x);
  const int ty = static_cast<int>(threadIdx.y);
  const std::size_t i = static_cast<std::size_t>(blockIdx.x) * 32 + static_cast<std::size_t>(tx);

  __shared__ T s_sq[8][33];
  __shared__ T s_val[8][33];

  T sum_sq = T(0);
  T sum_val = T(0);
  if (i < param_size) {
    const std::size_t B_c = O_c.rows();
    const std::size_t col = param_offset + i;
    for (std::size_t b = static_cast<std::size_t>(ty); b < B_c; b += 8) {
      const T g = O_c(b, col);
      if constexpr (std::is_same_v<T, float>) {
        sum_sq = fmaf(g, g, sum_sq);
      } else {
        sum_sq = fma(g, g, sum_sq);
      }
      sum_val += g;
    }
  }
  s_sq[ty][tx] = sum_sq;
  s_val[ty][tx] = sum_val;
  __syncthreads();

  if (ty == 0 && i < param_size) {
    double tot_sq = 0.0;
    double tot_val = 0.0;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
      tot_sq += static_cast<double>(s_sq[w][tx]);
      tot_val += static_cast<double>(s_val[w][tx]);
    }
    diag_sq_acc[i] =
        static_cast<T>(static_cast<double>(diag_sq_acc[i]) + (2.0 * inv_b_total) * tot_sq);
    if (diag_sum_acc != nullptr) {
      diag_sum_acc[i] =
          static_cast<T>(static_cast<double>(diag_sum_acc[i]) + inv_b_total * tot_val);
    }
  }
}

template <typename T>
inline void launch_accum_kfac_diag_from_O(cudaStream_t stream,
                                          ConstDeviceMatrixView<T> O_c,
                                          std::size_t param_offset,
                                          std::size_t param_size,
                                          double inv_b_total,
                                          T* diag_sq_acc,
                                          T* diag_sum_acc) {
  if (param_size == 0 || O_c.rows() == 0) return;
  if (param_size < 32) {
    accum_kfac_diag_from_O_small_kernel<T><<<static_cast<unsigned int>(param_size), 256, 0, stream>>>(
        O_c, param_offset, param_size, inv_b_total, diag_sq_acc, diag_sum_acc);
  } else {
    const unsigned int n_tiles = static_cast<unsigned int>((param_size + 31) / 32);
    accum_kfac_diag_from_O_tiled_kernel<T><<<n_tiles, dim3(32, 8), 0, stream>>>(
        O_c, param_offset, param_size, inv_b_total, diag_sq_acc, diag_sum_acc);
  }
}

// =============================================================================
// Device Math Helpers for OBC & PBC 5-Plane Feature & Jastrow Jets
// =============================================================================

__device__ __forceinline__ void rescale_scale_and_derivs_dev(double r,
                                                             double& s,
                                                             double& ds,
                                                             double& d2s) {
  if (r < 1e-4) {
    const double r2 = r * r;
    const double r3 = r2 * r;
    const double r4 = r2 * r2;
    const double r5 = r4 * r;
    const double r6 = r3 * r3;
    s = 1.0 - 0.5 * r + (1.0 / 3.0) * r2 - 0.25 * r3 + 0.2 * r4 - (1.0 / 6.0) * r5 +
        (1.0 / 7.0) * r6;
    ds = -0.5 + (2.0 / 3.0) * r - 0.75 * r2 + 0.8 * r3 - (5.0 / 6.0) * r4 + (6.0 / 7.0) * r5;
    d2s = (2.0 / 3.0) - 1.5 * r + 2.4 * r2 - (10.0 / 3.0) * r3 + (30.0 / 7.0) * r4;
  } else {
    const double lp = log1p(r);
    const double inv_r = 1.0 / r;
    const double inv_1pr = 1.0 / (1.0 + r);
    s = lp * inv_r;
    ds = (inv_1pr - s) * inv_r;
    d2s = (2.0 * lp * inv_r - (2.0 + 3.0 * r) * inv_1pr * inv_1pr) * inv_r * inv_r;
  }
}

__device__ __forceinline__ double pbc_periodic_norm_3d_dev(const double metric[9],
                                                           const double s[3]) {
  double a[3], b[3];
#pragma unroll
  for (int m = 0; m < 3; ++m) {
    double sn = 0.0, cs = 0.0;
    sincos(kTwoPi * s[m], &sn, &cs);
    a[m] = 1.0 - cs;
    b[m] = sn;
  }
  double q = 0.0;
#pragma unroll
  for (int m = 0; m < 3; ++m) {
#pragma unroll
    for (int n = 0; n < 3; ++n) {
      q += metric[3 * m + n] * (a[m] * a[n] + b[m] * b[n]);
    }
  }
  return (1.0 / kTwoPi) * sqrt(fmax(q, 0.0));
}

/// Exact 5-plane (`coord_dim = 3`) 3D Euclidean norm jet `r = ||u||_2`.
__device__ __forceinline__ void l2_norm_3d_5p_dev(const double u_val[3],
                                                  const double u_grad[3][3],
                                                  const double u_lap[3],
                                                  double& r_val,
                                                  double r_grad[3],
                                                  double& r_lap) {
  const double r2 = u_val[0] * u_val[0] + u_val[1] * u_val[1] + u_val[2] * u_val[2];
  const double r = sqrt(r2);
  r_val = r;
  if (r <= 1e-30) {
    r_grad[0] = 0.0;
    r_grad[1] = 0.0;
    r_grad[2] = 0.0;
    r_lap = 0.0;
    return;
  }
  const double inv_r = 1.0 / r;
  double gu_frob2 = 0.0;
  double gr_norm2 = 0.0;
#pragma unroll
  for (int d = 0; d < 3; ++d) {
    const double g0 = u_grad[d][0], g1 = u_grad[d][1], g2 = u_grad[d][2];
    gu_frob2 += g0 * g0 + g1 * g1 + g2 * g2;
    const double grd = (u_val[0] * g0 + u_val[1] * g1 + u_val[2] * g2) * inv_r;
    r_grad[d] = grd;
    gr_norm2 += grd * grd;
  }
  const double u_dot_lap = u_val[0] * u_lap[0] + u_val[1] * u_lap[1] + u_val[2] * u_lap[2];
  r_lap = (gu_frob2 + u_dot_lap - gr_norm2) * inv_r;
}

/// Evaluate OBC pair 5-plane jet `feat[5][4]` (`[r_or_log1p, u_or_scaled[0..2]]`).
__device__ __forceinline__ void eval_obc_pair_5p_dev(const double u_val[3],
                                                     const double u_grad[3][3],
                                                     const double u_lap[3],
                                                     double r_val,
                                                     const double r_grad[3],
                                                     double r_lap,
                                                     bool rescale_inputs,
                                                     double feat[5][4]) {
  if (!rescale_inputs) {
    feat[0][0] = r_val;
    feat[0][1] = u_val[0];
    feat[0][2] = u_val[1];
    feat[0][3] = u_val[2];
#pragma unroll
    for (int d = 0; d < 3; ++d) {
      feat[1 + d][0] = r_grad[d];
      feat[1 + d][1] = u_grad[d][0];
      feat[1 + d][2] = u_grad[d][1];
      feat[1 + d][3] = u_grad[d][2];
    }
    feat[4][0] = r_lap;
    feat[4][1] = u_lap[0];
    feat[4][2] = u_lap[1];
    feat[4][3] = u_lap[2];
    return;
  }

  const double inv_1pr = 1.0 / (1.0 + r_val);
  const double inv_1pr2 = inv_1pr * inv_1pr;
  double s = 0.0, ds = 0.0, d2s = 0.0;
  rescale_scale_and_derivs_dev(r_val, s, ds, d2s);

  const double gr_norm2 = r_grad[0] * r_grad[0] + r_grad[1] * r_grad[1] + r_grad[2] * r_grad[2];
  feat[0][0] = log1p(r_val);
  feat[1][0] = inv_1pr * r_grad[0];
  feat[2][0] = inv_1pr * r_grad[1];
  feat[3][0] = inv_1pr * r_grad[2];
  feat[4][0] = inv_1pr * r_lap - inv_1pr2 * gr_norm2;

  const double gs0 = ds * r_grad[0];
  const double gs1 = ds * r_grad[1];
  const double gs2 = ds * r_grad[2];
  const double lap_s = ds * r_lap + d2s * gr_norm2;

#pragma unroll
  for (int a = 0; a < 3; ++a) {
    feat[0][1 + a] = u_val[a] * s;
    const double gu0 = u_grad[0][a], gu1 = u_grad[1][a], gu2 = u_grad[2][a];
    feat[1][1 + a] = gu0 * s + u_val[a] * gs0;
    feat[2][1 + a] = gu1 * s + u_val[a] * gs1;
    feat[3][1 + a] = gu2 * s + u_val[a] * gs2;
    const double dot_gu_gs = gu0 * gs0 + gu1 * gs1 + gu2 * gs2;
    feat[4][1 + a] = u_lap[a] * s + u_val[a] * lap_s + 2.0 * dot_gu_gs;
  }
}

/// Evaluate PBC pair 5-plane jet `feat[5][7]` (`7` channels if `include_dist` else `6`).
__device__ __forceinline__ void eval_pbc_pair_5p_dev(const double inv_lattice[9],
                                                     const double metric[9],
                                                     const double u_val[3],
                                                     const double u_grad[3][3],
                                                     const double u_lap[3],
                                                     bool include_dist,
                                                     bool rescale_dist,
                                                     double feat[5][7]) {
  double s_val[3];
  double s_grad[3][3];
  double s_lap[3];
#pragma unroll
  for (int m = 0; m < 3; ++m) {
    const double b0 = inv_lattice[3 * m + 0];
    const double b1 = inv_lattice[3 * m + 1];
    const double b2 = inv_lattice[3 * m + 2];
    s_val[m] = b0 * u_val[0] + b1 * u_val[1] + b2 * u_val[2];
#pragma unroll
    for (int d = 0; d < 3; ++d) {
      s_grad[d][m] = b0 * u_grad[d][0] + b1 * u_grad[d][1] + b2 * u_grad[d][2];
    }
    s_lap[m] = b0 * u_lap[0] + b1 * u_lap[1] + b2 * u_lap[2];
  }

  double sin_v[3], cos_v[3];
#pragma unroll
  for (int m = 0; m < 3; ++m) {
    sincos(kTwoPi * s_val[m], &sin_v[m], &cos_v[m]);
  }

  const int off = include_dist ? 1 : 0;
  const double k2 = kTwoPi * kTwoPi;

#pragma unroll
  for (int m = 0; m < 3; ++m) {
    const double sg0 = s_grad[0][m], sg1 = s_grad[1][m], sg2 = s_grad[2][m];
    const double sg_norm2 = sg0 * sg0 + sg1 * sg1 + sg2 * sg2;

    feat[0][off + m] = sin_v[m];
    feat[1][off + m] = kTwoPi * cos_v[m] * sg0;
    feat[2][off + m] = kTwoPi * cos_v[m] * sg1;
    feat[3][off + m] = kTwoPi * cos_v[m] * sg2;
    feat[4][off + m] = kTwoPi * cos_v[m] * s_lap[m] - k2 * sin_v[m] * sg_norm2;

    feat[0][off + 3 + m] = cos_v[m];
    feat[1][off + 3 + m] = -kTwoPi * sin_v[m] * sg0;
    feat[2][off + 3 + m] = -kTwoPi * sin_v[m] * sg1;
    feat[3][off + 3 + m] = -kTwoPi * sin_v[m] * sg2;
    feat[4][off + 3 + m] = -kTwoPi * sin_v[m] * s_lap[m] - k2 * cos_v[m] * sg_norm2;
  }

  if (!include_dist) return;

  double a_val[3], b_val[3], a_grad[3][3], b_grad[3][3], a_lap[3], b_lap[3];
#pragma unroll
  for (int m = 0; m < 3; ++m) {
    a_val[m] = 1.0 - cos_v[m];
    b_val[m] = sin_v[m];
#pragma unroll
    for (int d = 0; d < 3; ++d) {
      b_grad[d][m] = feat[1 + d][off + m];
      a_grad[d][m] = -feat[1 + d][off + 3 + m];
    }
    b_lap[m] = feat[4][off + m];
    a_lap[m] = -feat[4][off + 3 + m];
  }

  double Q_val = 0.0;
  double Q_grad[3]{0.0, 0.0, 0.0};
  double Q_lap = 0.0;
#pragma unroll
  for (int m = 0; m < 3; ++m) {
#pragma unroll
    for (int n = 0; n < 3; ++n) {
      const double Mmn = metric[3 * m + n];
      Q_val += Mmn * (a_val[m] * a_val[n] + b_val[m] * b_val[n]);
      double grad_dot = 0.0;
#pragma unroll
      for (int d = 0; d < 3; ++d) {
        Q_grad[d] += 2.0 * Mmn * (a_val[m] * a_grad[d][n] + b_val[m] * b_grad[d][n]);
        grad_dot += a_grad[d][m] * a_grad[d][n] + b_grad[d][m] * b_grad[d][n];
      }
      Q_lap += 2.0 * Mmn * (a_val[m] * a_lap[n] + b_val[m] * b_lap[n] + grad_dot);
    }
  }

  const double sqrt_Q = sqrt(fmax(Q_val, 0.0));
  const double inv_2pi = 1.0 / kTwoPi;
  const double rho = inv_2pi * sqrt_Q;
  double rho_grad[3]{0.0, 0.0, 0.0};
  double rho_lap = 0.0;
  if (sqrt_Q > 1e-30) {
    const double inv_2sqrtQ = 0.5 / sqrt_Q;
#pragma unroll
    for (int d = 0; d < 3; ++d) rho_grad[d] = inv_2pi * inv_2sqrtQ * Q_grad[d];
    const double qg_norm2 = Q_grad[0] * Q_grad[0] + Q_grad[1] * Q_grad[1] + Q_grad[2] * Q_grad[2];
    rho_lap = inv_2pi * (inv_2sqrtQ * Q_lap - (0.25 / (Q_val * sqrt_Q)) * qg_norm2);
  }

  if (!rescale_dist) {
    feat[0][0] = rho;
    feat[1][0] = rho_grad[0];
    feat[2][0] = rho_grad[1];
    feat[3][0] = rho_grad[2];
    feat[4][0] = rho_lap;
  } else {
    const double inv_1pr = 1.0 / (1.0 + rho);
    const double rg_norm2 =
        rho_grad[0] * rho_grad[0] + rho_grad[1] * rho_grad[1] + rho_grad[2] * rho_grad[2];
    feat[0][0] = log1p(rho);
    feat[1][0] = inv_1pr * rho_grad[0];
    feat[2][0] = inv_1pr * rho_grad[1];
    feat[3][0] = inv_1pr * rho_grad[2];
    feat[4][0] = inv_1pr * rho_lap - (inv_1pr * inv_1pr) * rg_norm2;
  }
}

__device__ __forceinline__ bool chol3x3_and_inv_t_dev(const double M[9],
                                                      double C[9],
                                                      double C_inv_T[9]) {
#pragma unroll
  for (int i = 0; i < 9; ++i) {
    C[i] = 0.0;
    C_inv_T[i] = 0.0;
  }
  if (M[0] <= 1e-28) return false;
  const double l00 = sqrt(M[0]);
  const double l10 = M[3] / l00;
  const double l20 = M[6] / l00;

  const double d1 = M[4] - l10 * l10;
  if (d1 <= 1e-28) return false;
  const double l11 = sqrt(d1);
  const double l21 = (M[7] - l20 * l10) / l11;

  const double d2 = M[8] - l20 * l20 - l21 * l21;
  if (d2 <= 1e-28) return false;
  const double l22 = sqrt(d2);

  C[0] = l00;
  C[3] = l10;
  C[4] = l11;
  C[6] = l20;
  C[7] = l21;
  C[8] = l22;

  const double i00 = 1.0 / l00;
  const double i11 = 1.0 / l11;
  const double i22 = 1.0 / l22;
  const double i10 = -l10 * i00 * i11;
  const double i21 = -l21 * i11 * i22;
  const double i20 = -(l20 * i00 + l21 * i10) * i22;

  C_inv_T[0] = i00;
  C_inv_T[1] = i10;
  C_inv_T[2] = i20;
  C_inv_T[4] = i11;
  C_inv_T[5] = i21;
  C_inv_T[8] = i22;
  return true;
}

// =============================================================================
// Raw Coords & Primal Input Feature Kernels
// =============================================================================

template <typename T>
__global__ void build_raw_ae_kernel(std::size_t B_c,
                                    std::size_t nelec,
                                    std::size_t natoms,
                                    const T* R,
                                    const T* atoms,
                                    T* ae_out,
                                    T* r_ae_out) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t total = B_c * nelec * natoms;
  if (idx >= total) return;

  const std::size_t I = idx % natoms;
  const std::size_t bi = idx / natoms;
  const std::size_t i = bi % nelec;
  const std::size_t b = bi / nelec;

  const T* ri = R + (b * nelec + i) * 3;
  const T* aI = atoms + I * 3;
  if constexpr (std::is_same_v<T, float>) {
    const float dx = ri[0] - aI[0];
    const float dy = ri[1] - aI[1];
    const float dz = ri[2] - aI[2];
    ae_out[idx * 3 + 0] = dx;
    ae_out[idx * 3 + 1] = dy;
    ae_out[idx * 3 + 2] = dz;
    r_ae_out[idx] = sqrtf(dx * dx + dy * dy + dz * dz);
  } else {
    const double dx = ri[0] - aI[0];
    const double dy = ri[1] - aI[1];
    const double dz = ri[2] - aI[2];
    ae_out[idx * 3 + 0] = dx;
    ae_out[idx * 3 + 1] = dy;
    ae_out[idx * 3 + 2] = dz;
    r_ae_out[idx] = sqrt(dx * dx + dy * dy + dz * dz);
  }
}

template <typename T>
__global__ void build_raw_ee_kernel(std::size_t B_c,
                                    std::size_t nelec,
                                    const T* R,
                                    T* ee_out,
                                    T* r_ee_out) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t npairs = nelec * nelec;
  const std::size_t total = B_c * npairs;
  if (idx >= total) return;

  const std::size_t p = idx % npairs;
  const std::size_t b = idx / npairs;
  const std::size_t i = p / nelec;
  const std::size_t j = p % nelec;

  if (i == j) {
    ee_out[idx * 3 + 0] = T(0);
    ee_out[idx * 3 + 1] = T(0);
    ee_out[idx * 3 + 2] = T(0);
    r_ee_out[idx] = T(0);
    return;
  }

  // JAX convention: `ee(i, j) = R(j) - R(i)`!
  const T* ri = R + (b * nelec + i) * 3;
  const T* rj = R + (b * nelec + j) * 3;
  if constexpr (std::is_same_v<T, float>) {
    const float vx = rj[0] - ri[0];
    const float vy = rj[1] - ri[1];
    const float vz = rj[2] - ri[2];
    ee_out[idx * 3 + 0] = vx;
    ee_out[idx * 3 + 1] = vy;
    ee_out[idx * 3 + 2] = vz;
    r_ee_out[idx] = sqrtf(vx * vx + vy * vy + vz * vz);
  } else {
    const double vx = rj[0] - ri[0];
    const double vy = rj[1] - ri[1];
    const double vz = rj[2] - ri[2];
    ee_out[idx * 3 + 0] = vx;
    ee_out[idx * 3 + 1] = vy;
    ee_out[idx * 3 + 2] = vz;
    r_ee_out[idx] = sqrt(vx * vx + vy * vy + vz * vz);
  }
}

template <typename T>
__global__ void eval_h1_primal_kernel(std::size_t B_c,
                                      GpuFeatureParams fp,
                                      const T* ae,
                                      const T* r_ae,
                                      T* h1_out) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t ne = static_cast<std::size_t>(fp.nelec);
  const std::size_t na = static_cast<std::size_t>(fp.natoms);
  const std::size_t total = B_c * ne * na;
  if (idx >= total) return;

  const std::size_t I = idx % na;
  const std::size_t bi = idx / na;
  const double ux = static_cast<double>(ae[idx * 3 + 0]);
  const double uy = static_cast<double>(ae[idx * 3 + 1]);
  const double uz = static_cast<double>(ae[idx * 3 + 2]);

  if (fp.kind == 0) {
    const double r = static_cast<double>(r_ae[idx]);
    const std::size_t stride_i = fp.zora_features ? 8 : 4;
    T* dst = h1_out + bi * static_cast<std::size_t>(fp.d1_in) + stride_i * I;
    if (!fp.rescale_inputs) {
      dst[0] = static_cast<T>(r);
      dst[1] = static_cast<T>(ux);
      dst[2] = static_cast<T>(uy);
      dst[3] = static_cast<T>(uz);
    } else {
      double s = 0.0, ds = 0.0, d2s = 0.0;
      rescale_scale_and_derivs_dev(r, s, ds, d2s);
      dst[0] = static_cast<T>(log1p(r));
      dst[1] = static_cast<T>(ux * s);
      dst[2] = static_cast<T>(uy * s);
      dst[3] = static_cast<T>(uz * s);
    }
    if (fp.zora_features) {
      const double z = (I < 64) ? fp.z_scale[I] : 1.0;
      const double zr = z * r;
      const double g = z / (1.0 + zr);
      dst[4] = static_cast<T>(log1p(zr));
      dst[5] = static_cast<T>(ux * g);
      dst[6] = static_cast<T>(uy * g);
      dst[7] = static_cast<T>(uz * g);
    }
  } else {
    const std::size_t stride_a = fp.include_r_ae ? 7 : 6;
    T* dst = h1_out + bi * static_cast<std::size_t>(fp.d1_in) + stride_a * I;
    double s_frac[3];
#pragma unroll
    for (int m = 0; m < 3; ++m) {
      s_frac[m] = fp.inv_lattice[3 * m + 0] * ux + fp.inv_lattice[3 * m + 1] * uy +
                  fp.inv_lattice[3 * m + 2] * uz;
    }
    const std::size_t off = fp.include_r_ae ? 1 : 0;
    if (fp.include_r_ae) {
      const double rho = pbc_periodic_norm_3d_dev(fp.metric, s_frac);
      dst[0] = static_cast<T>(fp.rescale_inputs ? log1p(rho) : rho);
    }
#pragma unroll
    for (int m = 0; m < 3; ++m) {
      double sn = 0.0, cs = 0.0;
      sincos(kTwoPi * s_frac[m], &sn, &cs);
      dst[off + m] = static_cast<T>(sn);
      dst[off + 3 + m] = static_cast<T>(cs);
    }
  }
}

template <typename T>
__global__ void eval_h2_primal_kernel(std::size_t B_c,
                                      GpuFeatureParams fp,
                                      const T* ee,
                                      const T* r_ee,
                                      T* h2_out) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t ne = static_cast<std::size_t>(fp.nelec);
  const std::size_t npairs = ne * ne;
  const std::size_t total = B_c * npairs;
  if (idx >= total) return;

  const std::size_t p = idx % npairs;
  const std::size_t i = p / ne;
  const std::size_t j = p % ne;
  T* dst = h2_out + idx * static_cast<std::size_t>(fp.d2_in);

  if (fp.kind == 0) {
    if (i == j) {
      dst[0] = T(0);
      dst[1] = T(0);
      dst[2] = T(0);
      dst[3] = T(0);
      return;
    }
    const double r = static_cast<double>(r_ee[idx]);
    const double vx = static_cast<double>(ee[idx * 3 + 0]);
    const double vy = static_cast<double>(ee[idx * 3 + 1]);
    const double vz = static_cast<double>(ee[idx * 3 + 2]);
    if (!fp.rescale_inputs) {
      dst[0] = static_cast<T>(r);
      dst[1] = static_cast<T>(vx);
      dst[2] = static_cast<T>(vy);
      dst[3] = static_cast<T>(vz);
    } else {
      double s = 0.0, ds = 0.0, d2s = 0.0;
      rescale_scale_and_derivs_dev(r, s, ds, d2s);
      dst[0] = static_cast<T>(log1p(r));
      dst[1] = static_cast<T>(vx * s);
      dst[2] = static_cast<T>(vy * s);
      dst[3] = static_cast<T>(vz * s);
    }
  } else {
    if (i == j) {
      dst[0] = T(0);
      dst[1] = T(0);
      dst[2] = T(0);
      dst[3] = T(0);
      dst[4] = T(1);
      dst[5] = T(1);
      dst[6] = T(1);
      return;
    }
    const double vx = static_cast<double>(ee[idx * 3 + 0]);
    const double vy = static_cast<double>(ee[idx * 3 + 1]);
    const double vz = static_cast<double>(ee[idx * 3 + 2]);
    double s_frac[3];
#pragma unroll
    for (int m = 0; m < 3; ++m) {
      s_frac[m] = fp.inv_lattice[3 * m + 0] * vx + fp.inv_lattice[3 * m + 1] * vy +
                  fp.inv_lattice[3 * m + 2] * vz;
    }
    dst[0] = static_cast<T>(pbc_periodic_norm_3d_dev(fp.metric, s_frac));
#pragma unroll
    for (int m = 0; m < 3; ++m) {
      double sn = 0.0, cs = 0.0;
      sincos(kTwoPi * s_frac[m], &sn, &cs);
      dst[1 + m] = static_cast<T>(sn);
      dst[4 + m] = static_cast<T>(cs);
    }
  }
}

template <typename T>
__global__ void append_spins_primal_kernel(std::size_t B_c,
                                           std::size_t ne,
                                           std::size_t d1_in,
                                           const T* ae_feat,
                                           const T* spins,
                                           T* feat_out) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t d_out = d1_in + 1;
  const std::size_t total = B_c * ne * d_out;
  if (idx >= total) return;

  const std::size_t c = idx % d_out;
  const std::size_t bi = idx / d_out;
  const std::size_t i = bi % ne;
  feat_out[idx] = (c < d1_in) ? ae_feat[bi * d1_in + c] : spins[i];
}

// =============================================================================
// 1e & 2e Forward-Laplacian Feature Jet Kernels
// =============================================================================

template <typename T>
__global__ void build_one_electron_feature_jet_kernel(std::size_t B_c,
                                                      GpuFeatureParams fp,
                                                      const T* R,
                                                      const T* atoms,
                                                      const T* metric_chol_LT,
                                                      DeviceJetView<T> h1_jet,
                                                      DeviceJetView<T> ae_loc_5p,
                                                      DeviceJetView<T> rae_loc_5p) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t ne = static_cast<std::size_t>(fp.nelec);
  const std::size_t na = static_cast<std::size_t>(fp.natoms);
  const std::size_t total = B_c * ne * na;
  if (idx >= total) return;

  const std::size_t I = idx % na;
  const std::size_t bi = idx / na;
  const std::size_t i = bi % ne;
  const std::size_t b = bi / ne;

  const T* ri = R + bi * 3;
  const T* aI = atoms + I * 3;

  double u_val[3];
  double u_grad[3][3];
  const double u_lap[3]{0.0, 0.0, 0.0};

#pragma unroll
  for (int a = 0; a < 3; ++a) {
    u_val[a] = static_cast<double>(ri[a]) - static_cast<double>(aI[a]);
    if (metric_chol_LT == nullptr) {
#pragma unroll
      for (int d = 0; d < 3; ++d) u_grad[d][a] = (d == a) ? 1.0 : 0.0;
    } else {
      const T* Li = metric_chol_LT + bi * 9;
#pragma unroll
      for (int d = 0; d < 3; ++d) u_grad[d][a] = static_cast<double>(Li[3 * a + d]);
    }
  }

  double r_val = 0.0;
  double r_grad[3]{0.0, 0.0, 0.0};
  double r_lap = 0.0;
  l2_norm_3d_5p_dev(u_val, u_grad, u_lap, r_val, r_grad, r_lap);

  // Store 5-plane local `ae_loc` (`[B_c * N_e, 5, N_a, 3]`) and `rae_loc` (`[B_c * N_e, 5, N_a, 1]`):
  if (!ae_loc_5p.empty()) {
    for (int a = 0; a < 3; ++a) {
      ae_loc_5p.val_ptr(bi)[I * 3 + a] = static_cast<T>(u_val[a]);
      ae_loc_5p.grad_ptr(bi, 0)[I * 3 + a] = static_cast<T>(u_grad[0][a]);
      ae_loc_5p.grad_ptr(bi, 1)[I * 3 + a] = static_cast<T>(u_grad[1][a]);
      ae_loc_5p.grad_ptr(bi, 2)[I * 3 + a] = static_cast<T>(u_grad[2][a]);
      ae_loc_5p.lap_ptr(bi)[I * 3 + a] = T(0);
    }
  }
  if (!rae_loc_5p.empty()) {
    rae_loc_5p.val_ptr(bi)[I] = static_cast<T>(r_val);
    rae_loc_5p.grad_ptr(bi, 0)[I] = static_cast<T>(r_grad[0]);
    rae_loc_5p.grad_ptr(bi, 1)[I] = static_cast<T>(r_grad[1]);
    rae_loc_5p.grad_ptr(bi, 2)[I] = static_cast<T>(r_grad[2]);
    rae_loc_5p.lap_ptr(bi)[I] = static_cast<T>(r_lap);
  }

  if (h1_jet.empty() || fp.d1_in == 0) return;

  double feat[5][8];
  const std::size_t atom_feat_dim =
      (fp.kind == 0) ? (fp.zora_features ? 8 : 4) : (fp.include_r_ae ? 7 : 6);
  if (fp.kind == 0) {
    double f4[5][4];
    eval_obc_pair_5p_dev(u_val, u_grad, u_lap, r_val, r_grad, r_lap, fp.rescale_inputs != 0, f4);
#pragma unroll
    for (int p = 0; p < 5; ++p) {
#pragma unroll
      for (int c = 0; c < 4; ++c) feat[p][c] = f4[p][c];
    }
    if (fp.zora_features) {
      const double z = (I < 64) ? fp.z_scale[I] : 1.0;
      const double zr = z * r_val;
      const double g = z / (1.0 + zr);
      const double dg = -g * g;
      const double d2g = 2.0 * g * g * g;
      const double gr_norm2 = r_grad[0] * r_grad[0] + r_grad[1] * r_grad[1] + r_grad[2] * r_grad[2];
      feat[0][4] = log1p(zr);
      feat[1][4] = g * r_grad[0];
      feat[2][4] = g * r_grad[1];
      feat[3][4] = g * r_grad[2];
      feat[4][4] = g * r_lap + dg * gr_norm2;
      const double gg0 = dg * r_grad[0];
      const double gg1 = dg * r_grad[1];
      const double gg2 = dg * r_grad[2];
      const double lap_g = dg * r_lap + d2g * gr_norm2;
#pragma unroll
      for (int a = 0; a < 3; ++a) {
        feat[0][5 + a] = u_val[a] * g;
        const double gu0 = u_grad[0][a], gu1 = u_grad[1][a], gu2 = u_grad[2][a];
        feat[1][5 + a] = gu0 * g + u_val[a] * gg0;
        feat[2][5 + a] = gu1 * g + u_val[a] * gg1;
        feat[3][5 + a] = gu2 * g + u_val[a] * gg2;
        feat[4][5 + a] = u_lap[a] * g + u_val[a] * lap_g + 2.0 * (gu0 * gg0 + gu1 * gg1 + gu2 * gg2);
      }
    }
  } else {
    double f7[5][7];
    eval_pbc_pair_5p_dev(fp.inv_lattice, fp.metric, u_val, u_grad, u_lap, fp.include_r_ae != 0,
                         fp.rescale_inputs != 0, f7);
#pragma unroll
    for (int p = 0; p < 5; ++p) {
#pragma unroll
      for (int c = 0; c < 7; ++c) feat[p][c] = f7[p][c];
    }
  }

  const std::size_t d1 = static_cast<std::size_t>(fp.d1_in);
  const std::size_t row_col = i * d1 + I * atom_feat_dim;
  const std::size_t grad_offset = h1_jet.coord_dim() == 3 ? 0 : 3 * i;
  for (std::size_t c = 0; c < atom_feat_dim; ++c) {
    h1_jet.val_ptr(b)[row_col + c] = static_cast<T>(feat[0][c]);
    h1_jet.grad_ptr(b, grad_offset + 0)[row_col + c] = static_cast<T>(feat[1][c]);
    h1_jet.grad_ptr(b, grad_offset + 1)[row_col + c] = static_cast<T>(feat[2][c]);
    h1_jet.grad_ptr(b, grad_offset + 2)[row_col + c] = static_cast<T>(feat[3][c]);
    h1_jet.lap_ptr(b)[row_col + c] = static_cast<T>(feat[4][c]);
  }
}

template <typename T>
__global__ void append_spins_jet_kernel(ConstDeviceJetView<T> ae_jet,
                                        const T* spins,
                                        DeviceJetView<T> feat_jet) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t B = feat_jet.batch_size();
  const std::size_t planes = feat_jet.num_planes();
  const std::size_t ne = feat_jet.num_tokens();
  const std::size_t d_out = feat_jet.channels();
  const std::size_t d_in = d_out - 1;
  const std::size_t total = B * planes * ne * d_out;
  if (idx >= total) return;

  const std::size_t c = idx % d_out;
  std::size_t rem = idx / d_out;
  const std::size_t i = rem % ne;
  rem /= ne;
  const std::size_t p = rem % planes;
  const std::size_t b = rem / planes;

  if (c < d_in) {
    feat_jet.data()[idx] = ae_jet.data()[((b * planes + p) * ne + i) * d_in + c];
  } else {
    feat_jet.data()[idx] = (p == 0) ? spins[i] : T(0);
  }
}

template <typename T>
__global__ void build_two_electron_rel_feature_jet_kernel(std::size_t B_c,
                                                          GpuFeatureParams fp,
                                                          const T* R,
                                                          const T* metric_chol_LT,
                                                          DeviceJetView<T> ee_rel_5p,
                                                          GpuPairMetricMap* pair_maps_out) {
  const std::size_t m = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t ne = static_cast<std::size_t>(fp.nelec);
  const std::size_t npairs = ne * ne;
  const std::size_t total = B_c * npairs;
  if (m >= total) return;

  const std::size_t p = m % npairs;
  const std::size_t b = m / npairs;
  const std::size_t i = p / ne;
  const std::size_t j = p % ne;
  const std::size_t C = static_cast<std::size_t>(fp.d2_in);

  if (i == j) {
    for (std::size_t pl = 0; pl < 5; ++pl) {
      T* ptr = ee_rel_5p.walker_ptr(m) + pl * C;
      for (std::size_t c = 0; c < C; ++c) ptr[c] = T(0);
    }
    if (fp.kind == 1) {
      ee_rel_5p.val_ptr(m)[4] = T(1);
      ee_rel_5p.val_ptr(m)[5] = T(1);
      ee_rel_5p.val_ptr(m)[6] = T(1);
    }
    if (pair_maps_out != nullptr) {
      pair_maps_out[m].fallback_zero = 1;
    }
    return;
  }

  const T* ri = R + (b * ne + i) * 3;
  const T* rj = R + (b * ne + j) * 3;
  double u_val[3] = {static_cast<double>(rj[0]) - static_cast<double>(ri[0]),
                     static_cast<double>(rj[1]) - static_cast<double>(ri[1]),
                     static_cast<double>(rj[2]) - static_cast<double>(ri[2])};
  double u_grad[3][3]{};
  const double u_lap[3]{0.0, 0.0, 0.0};

  if (metric_chol_LT == nullptr) {
    u_grad[0][0] = 1.0;
    u_grad[1][1] = 1.0;
    u_grad[2][2] = 1.0;
  } else {
    GpuPairMetricMap pm{};
    const T* Li = metric_chol_LT + (b * ne + i) * 9;
    const T* Lj = metric_chol_LT + (b * ne + j) * 9;
#pragma unroll
    for (int a = 0; a < 3; ++a) {
#pragma unroll
      for (int col = 0; col < 3; ++col) {
        pm.Li_T[3 * col + a] = static_cast<double>(Li[3 * a + col]);
        pm.Lj_T[3 * col + a] = static_cast<double>(Lj[3 * a + col]);
      }
    }
    double Mij[9];
#pragma unroll
    for (int a = 0; a < 3; ++a) {
#pragma unroll
      for (int col = 0; col < 3; ++col) {
        double s = 0.0;
#pragma unroll
        for (int k = 0; k < 3; ++k) {
          const double lia = static_cast<double>(Li[3 * a + k]);
          const double lic = static_cast<double>(Li[3 * col + k]);
          const double lja = static_cast<double>(Lj[3 * a + k]);
          const double ljc = static_cast<double>(Lj[3 * col + k]);
          s += lia * lic + lja * ljc;
        }
        Mij[3 * a + col] = s;
      }
    }
    double Cij[9];
    if (chol3x3_and_inv_t_dev(Mij, Cij, pm.C_inv_T)) {
      pm.fallback_zero = 0;
#pragma unroll
      for (int a = 0; a < 3; ++a) {
#pragma unroll
        for (int d = 0; d < 3; ++d) u_grad[d][a] = Cij[3 * a + d];
      }
    } else {
      pm.fallback_zero = 1;
    }
    if (pair_maps_out != nullptr) pair_maps_out[m] = pm;
  }

  double feat[5][7];
  if (fp.kind == 0) {
    double r_val = 0.0, r_grad[3]{}, r_lap = 0.0;
    l2_norm_3d_5p_dev(u_val, u_grad, u_lap, r_val, r_grad, r_lap);
    double f4[5][4];
    eval_obc_pair_5p_dev(u_val, u_grad, u_lap, r_val, r_grad, r_lap, fp.rescale_inputs != 0, f4);
#pragma unroll
    for (int pl = 0; pl < 5; ++pl) {
#pragma unroll
      for (int c = 0; c < 4; ++c) feat[pl][c] = f4[pl][c];
    }
  } else {
    // Note: in JAX PBC feature layer, `rescale_inputs` rescales `r_ae` only, NOT `r_ee`!
    eval_pbc_pair_5p_dev(fp.inv_lattice, fp.metric, u_val, u_grad, u_lap, true, false, feat);
  }

  for (std::size_t c = 0; c < C; ++c) {
    ee_rel_5p.val_ptr(m)[c] = static_cast<T>(feat[0][c]);
    ee_rel_5p.grad_ptr(m, 0)[c] = static_cast<T>(feat[1][c]);
    ee_rel_5p.grad_ptr(m, 1)[c] = static_cast<T>(feat[2][c]);
    ee_rel_5p.grad_ptr(m, 2)[c] = static_cast<T>(feat[3][c]);
    ee_rel_5p.lap_ptr(m)[c] = static_cast<T>(feat[4][c]);
  }
}

template <typename T>
__global__ void scatter_rel_5p_to_full_ee_jet_kernel(std::size_t B_c,
                                                     std::size_t ne,
                                                     ConstDeviceJetView<T> ee_rel_5p,
                                                     const GpuPairMetricMap* pair_maps,
                                                     bool has_custom_metric,
                                                     DeviceJetView<T> ee_full_out) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t npairs = ne * ne;
  const std::size_t C = ee_rel_5p.channels();
  const std::size_t total = B_c * npairs * C;
  if (idx >= total) return;

  const std::size_t c = idx % C;
  const std::size_t m = idx / C;
  const std::size_t p = m % npairs;
  const std::size_t b = m / npairs;
  const std::size_t i = p / ne;
  const std::size_t j = p % ne;

  ee_full_out.val_ptr(b)[p * C + c] = ee_rel_5p.val_ptr(m)[c];
  if (i == j) return;

  const double gz0 = static_cast<double>(ee_rel_5p.grad_ptr(m, 0)[c]);
  const double gz1 = static_cast<double>(ee_rel_5p.grad_ptr(m, 1)[c]);
  const double gz2 = static_cast<double>(ee_rel_5p.grad_ptr(m, 2)[c]);
  const double lp = static_cast<double>(ee_rel_5p.lap_ptr(m)[c]);

  if (!has_custom_metric) {
    ee_full_out.grad_ptr(b, 3 * j + 0)[p * C + c] = static_cast<T>(gz0);
    ee_full_out.grad_ptr(b, 3 * j + 1)[p * C + c] = static_cast<T>(gz1);
    ee_full_out.grad_ptr(b, 3 * j + 2)[p * C + c] = static_cast<T>(gz2);
    ee_full_out.grad_ptr(b, 3 * i + 0)[p * C + c] = static_cast<T>(-gz0);
    ee_full_out.grad_ptr(b, 3 * i + 1)[p * C + c] = static_cast<T>(-gz1);
    ee_full_out.grad_ptr(b, 3 * i + 2)[p * C + c] = static_cast<T>(-gz2);
    ee_full_out.lap_ptr(b)[p * C + c] = static_cast<T>(2.0 * lp);
  } else {
    const GpuPairMetricMap& pm = pair_maps[m];
    if (pm.fallback_zero) return;
    const double gd0 = pm.C_inv_T[0] * gz0 + pm.C_inv_T[1] * gz1 + pm.C_inv_T[2] * gz2;
    const double gd1 = pm.C_inv_T[4] * gz1 + pm.C_inv_T[5] * gz2;
    const double gd2 = pm.C_inv_T[8] * gz2;
#pragma unroll
    for (int a = 0; a < 3; ++a) {
      ee_full_out.grad_ptr(b, 3 * j + a)[p * C + c] = static_cast<T>(
          pm.Lj_T[3 * a + 0] * gd0 + pm.Lj_T[3 * a + 1] * gd1 + pm.Lj_T[3 * a + 2] * gd2);
      ee_full_out.grad_ptr(b, 3 * i + a)[p * C + c] = static_cast<T>(
          -(pm.Li_T[3 * a + 0] * gd0 + pm.Li_T[3 * a + 1] * gd1 + pm.Li_T[3 * a + 2] * gd2));
    }
    ee_full_out.lap_ptr(b)[p * C + c] = static_cast<T>(lp);
  }
}

// =============================================================================
// GPU Jastrow Kernels (`SimpleEE`, OBC & PBC)
// =============================================================================

template <typename T>
__global__ void eval_jastrow_primal_kernel(std::size_t B_c,
                                           GpuJastrowParams jp,
                                           const T* params,
                                           const T* ee,
                                           const T* r_ee,
                                           T* j_val_out) {
  const std::size_t b = static_cast<std::size_t>(blockIdx.x);
  if (b >= B_c) return;
  const int tid = static_cast<int>(threadIdx.x);
  if (!jp.enabled) {
    if (tid == 0) j_val_out[b] = T(0);
    return;
  }

  if constexpr (std::is_same_v<T, float>) {
    if (!jp.pbc_enabled && jp.enabled == 1) {
      const float a_anti_f = fabsf(params[jp.off_ee_anti]);
      const float a_par_f = fabsf(params[jp.off_ee_par]);
      const float num_par_f = -0.25f * a_par_f * a_par_f;
      const float num_anti_f = -0.50f * a_anti_f * a_anti_f;
      const int ne = jp.nelec;
      const int na = jp.n_alpha;
      const std::size_t npairs = static_cast<std::size_t>(ne * ne);
      float j_loc_f = 0.0f;
      for (std::size_t p = static_cast<std::size_t>(tid); p < npairs; p += 128) {
        const int i = static_cast<int>(p / static_cast<std::size_t>(ne));
        const int j = static_cast<int>(p % static_cast<std::size_t>(ne));
        if (j <= i) continue;
        const float r = r_ee[b * npairs + p];
        j_loc_f += ((j < na) == (i < na)) ? (num_par_f / (a_par_f + r))
                                          : (num_anti_f / (a_anti_f + r));
      }
      for (int off = 16; off > 0; off >>= 1) {
        j_loc_f += __shfl_xor_sync(0xffffffffu, j_loc_f, off);
      }
      __shared__ float s_wf[4];
      if ((tid & 31) == 0) s_wf[tid >> 5] = j_loc_f;
      __syncthreads();
      if (tid == 0) j_val_out[b] = s_wf[0] + s_wf[1] + s_wf[2] + s_wf[3];
      return;
    }
  }

  const bool is_spatial = (jp.enabled == 2);
  const double a_iso = is_spatial ? fabs(static_cast<double>(params[jp.off_ee_iso])) : 0.0;
  const double a_anti = is_spatial ? a_iso : fabs(static_cast<double>(params[jp.off_ee_anti]));
  const double a_par = is_spatial ? a_iso : fabs(static_cast<double>(params[jp.off_ee_par]));
  const double c_par = is_spatial ? jp.spatial_cusp : kCuspPar3D;
  const double c_anti = is_spatial ? jp.spatial_cusp : kCuspAnti3D;
  const double num_par = -c_par * a_par * a_par;
  const double num_anti = -c_anti * a_anti * a_anti;
  const int ne = jp.nelec;
  const int na = jp.n_alpha;
  const std::size_t npairs = static_cast<std::size_t>(ne * ne);

  double j_loc = 0.0;
  for (std::size_t p = static_cast<std::size_t>(tid); p < npairs; p += 128) {
    const int i = static_cast<int>(p / static_cast<std::size_t>(ne));
    const int j = static_cast<int>(p % static_cast<std::size_t>(ne));
    if (j <= i) continue;
    const std::size_t idx = b * npairs + p;
    double r = 0.0;
    if (!jp.pbc_enabled) {
      r = static_cast<double>(r_ee[idx]);
    } else {
      const double vx = static_cast<double>(ee[idx * 3 + 0]);
      const double vy = static_cast<double>(ee[idx * 3 + 1]);
      const double vz = static_cast<double>(ee[idx * 3 + 2]);
      double s[3];
#pragma unroll
      for (int m = 0; m < 3; ++m) {
        s[m] = jp.inv_lattice[3 * m + 0] * vx + jp.inv_lattice[3 * m + 1] * vy +
               jp.inv_lattice[3 * m + 2] * vz;
      }
      r = pbc_periodic_norm_3d_dev(jp.metric, s);
    }
    if ((j < na) == (i < na)) {
      j_loc += num_par / (a_par + r);
    } else {
      j_loc += num_anti / (a_anti + r);
    }
  }
  for (int off = 16; off > 0; off >>= 1) {
    j_loc += __shfl_xor_sync(0xffffffffu, j_loc, off);
  }
  __shared__ double s_w[4];
  if ((tid & 31) == 0) s_w[tid >> 5] = j_loc;
  __syncthreads();
  if (tid == 0) {
    j_val_out[b] = static_cast<T>(s_w[0] + s_w[1] + s_w[2] + s_w[3]);
  }
}

template <typename T>
__device__ __forceinline__ void jas_atomic_add(T* addr, T val) {
  if constexpr (std::is_same_v<T, float>) {
    atomicAdd(addr, val);
  } else {
#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ >= 600)
    atomicAdd(addr, val);
#else
    unsigned long long int* address_as_ull = reinterpret_cast<unsigned long long int*>(addr);
    unsigned long long int old = *address_as_ull, assumed;
    do {
      assumed = old;
      old = atomicCAS(address_as_ull, assumed,
                      __double_as_longlong(val + __longlong_as_double(assumed)));
    } while (assumed != old);
#endif
  }
}

__device__ __forceinline__ void unpack_upair_jas_fast_dev(std::size_t p,
                                                          std::size_t ne,
                                                          std::size_t& i_out,
                                                          std::size_t& j_out) {
  const std::size_t n_up = (ne * (ne - 1)) >> 1;
  const std::size_t q = n_up - 1 - p;
  const float s = sqrtf(static_cast<float>((q << 3) + 1));
  std::size_t k = static_cast<std::size_t>(fmaxf((s - 1.0f) * 0.5f, 0.0f));
  while (((k + 1) * (k + 2)) >> 1 <= q) ++k;
  while ((k * (k + 1)) >> 1 > q) --k;
  const std::size_t i = ne - 2 - k;
  const std::size_t row_start = (i * (2 * ne - 1 - i)) >> 1;
  i_out = i;
  j_out = p - row_start + i + 1;
}

template <typename T>
__global__ void eval_jastrow_jet_accum_kernel(std::size_t B_c,
                                              GpuJastrowParams jp,
                                              const T* params,
                                              const T* R,
                                              const T* metric_chol_LT,
                                              T* log_abs_inout,
                                              T* grad_r_inout,
                                              T* lap_r_inout,
                                              bool use_smem) {
  const std::size_t b = static_cast<std::size_t>(blockIdx.y);
  const int ne = jp.nelec;
  if (b >= B_c || !jp.enabled || ne < 2) return;
  const int tid = static_cast<int>(threadIdx.x);
  const std::size_t ne_sz = static_cast<std::size_t>(ne);
  const int na = jp.n_alpha;
  const std::size_t D = 3 * ne_sz;
  const std::size_t n_upairs = (ne_sz * (ne_sz - 1)) >> 1;
  const std::size_t pb = static_cast<std::size_t>(blockIdx.x);
  const std::size_t n_pb = static_cast<std::size_t>(gridDim.x);
  const std::size_t pair_start = pb * 128 + static_cast<std::size_t>(tid);
  const std::size_t pair_stride = n_pb * 128;

  extern __shared__ unsigned char jas_smem_raw[];
  T* grad_smem = reinterpret_cast<T*>(jas_smem_raw);
  __shared__ double s_val[4];
  __shared__ double s_lap[4];

  const bool need_grad = (grad_r_inout != nullptr);
  const bool need_lap = (lap_r_inout != nullptr);
  const bool use_buf = need_grad && use_smem;
  if (use_buf) {
    for (std::size_t d = static_cast<std::size_t>(tid); d < D; d += 128) {
      grad_smem[d] = T(0);
    }
  }
  __syncthreads();

  if constexpr (std::is_same_v<T, float>) {
    if (!jp.pbc_enabled && metric_chol_LT == nullptr && jp.enabled == 1) {
      const float a_anti_f = fabsf(params[jp.off_ee_anti]);
      const float a_par_f = fabsf(params[jp.off_ee_par]);
      const float ca2_par = 0.25f * a_par_f * a_par_f;
      const float ca2_anti = 0.50f * a_anti_f * a_anti_f;

      double j_val_d = 0.0;
      double j_lap_d = 0.0;
      float* gr_out_f = need_grad ? (grad_r_inout + b * D) : nullptr;
      for (std::size_t up = pair_start; up < n_upairs; up += pair_stride) {
        std::size_t iu = 0, ju = 0;
        unpack_upair_jas_fast_dev(up, ne_sz, iu, ju);
        const int i = static_cast<int>(iu);
        const int j = static_cast<int>(ju);

        const float* ri = R + (b * ne_sz + iu) * 3;
        const float* rj = R + (b * ne_sz + ju) * 3;
        const float ux = rj[0] - ri[0];
        const float uy = rj[1] - ri[1];
        const float uz = rj[2] - ri[2];
        const float r = sqrtf(ux * ux + uy * uy + uz * uz);
        const bool same_spin = ((j < na) == (i < na));
        const float alpha = same_spin ? a_par_f : a_anti_f;
        const float ca2 = same_spin ? ca2_par : ca2_anti;
        const float inv_apr = 1.0f / (alpha + r);
        j_val_d -= static_cast<double>(ca2 * inv_apr);
        if (need_grad || need_lap) {
          const float inv_r = (r > 1.0e-20f) ? (1.0f / r) : 0.0f;
          const float inv_apr2 = inv_apr * inv_apr;
          const float df = ca2 * inv_apr2;
          if (need_lap && r > 1.0e-20f) {
            const float d2f = -2.0f * ca2 * inv_apr2 * inv_apr;
            j_lap_d += static_cast<double>(2.0f * (df * 2.0f * inv_r + d2f));
          }
          if (need_grad && r > 1.0e-20f) {
            const float s = df * inv_r;
            const float gz0 = s * ux, gz1 = s * uy, gz2 = s * uz;
            if (use_buf) {
              atomicAdd(&grad_smem[3 * ju + 0], gz0);
              atomicAdd(&grad_smem[3 * ju + 1], gz1);
              atomicAdd(&grad_smem[3 * ju + 2], gz2);
              atomicAdd(&grad_smem[3 * iu + 0], -gz0);
              atomicAdd(&grad_smem[3 * iu + 1], -gz1);
              atomicAdd(&grad_smem[3 * iu + 2], -gz2);
            } else {
              atomicAdd(&gr_out_f[3 * ju + 0], gz0);
              atomicAdd(&gr_out_f[3 * ju + 1], gz1);
              atomicAdd(&gr_out_f[3 * ju + 2], gz2);
              atomicAdd(&gr_out_f[3 * iu + 0], -gz0);
              atomicAdd(&gr_out_f[3 * iu + 1], -gz1);
              atomicAdd(&gr_out_f[3 * iu + 2], -gz2);
            }
          }
        }
      }
      for (int off = 16; off > 0; off >>= 1) {
        j_val_d += __shfl_xor_sync(0xffffffffu, j_val_d, off);
        j_lap_d += __shfl_xor_sync(0xffffffffu, j_lap_d, off);
      }
      if ((tid & 31) == 0) {
        s_val[tid >> 5] = j_val_d;
        s_lap[tid >> 5] = j_lap_d;
      }
      __syncthreads();
      if (tid == 0) {
        const float tot_val = static_cast<float>(s_val[0] + s_val[1] + s_val[2] + s_val[3]);
        const float tot_lap = static_cast<float>(s_lap[0] + s_lap[1] + s_lap[2] + s_lap[3]);
        if (n_pb == 1) {
          if (log_abs_inout != nullptr) log_abs_inout[b] += tot_val;
          if (lap_r_inout != nullptr) lap_r_inout[b] += tot_lap;
        } else {
          if (log_abs_inout != nullptr && tot_val != 0.0f) atomicAdd(&log_abs_inout[b], tot_val);
          if (lap_r_inout != nullptr && tot_lap != 0.0f) atomicAdd(&lap_r_inout[b], tot_lap);
        }
      }
      if (use_buf) {
        if (n_pb == 1) {
          for (std::size_t d = static_cast<std::size_t>(tid); d < D; d += 128) {
            gr_out_f[d] += grad_smem[d];
          }
        } else {
          for (std::size_t d = static_cast<std::size_t>(tid); d < D; d += 128) {
            const float gv = grad_smem[d];
            if (gv != 0.0f) atomicAdd(&gr_out_f[d], gv);
          }
        }
      }
      return;
    }
  }

  const bool is_spatial = (jp.enabled == 2);
  const double a_iso = is_spatial ? fabs(static_cast<double>(params[jp.off_ee_iso])) : 0.0;
  const double a_anti = is_spatial ? a_iso : fabs(static_cast<double>(params[jp.off_ee_anti]));
  const double a_par = is_spatial ? a_iso : fabs(static_cast<double>(params[jp.off_ee_par]));

  double j_val = 0.0;
  double j_lap = 0.0;
  T* gr_out = need_grad ? (grad_r_inout + b * D) : nullptr;

  for (std::size_t up = pair_start; up < n_upairs; up += pair_stride) {
    std::size_t iu = 0, ju = 0;
    unpack_upair_jas_fast_dev(up, ne_sz, iu, ju);
    const int i = static_cast<int>(iu);
    const int j = static_cast<int>(ju);
    const bool i_up = (i < na);
    const T* ri = R + (b * ne_sz + iu) * 3;
    const T* rj = R + (b * ne_sz + ju) * 3;
    const double u_val[3] = {static_cast<double>(rj[0]) - static_cast<double>(ri[0]),
                             static_cast<double>(rj[1]) - static_cast<double>(ri[1]),
                             static_cast<double>(rj[2]) - static_cast<double>(ri[2])};
    double u_grad[3][3]{};
    const double u_lap[3]{0.0, 0.0, 0.0};
    GpuPairMetricMap pm{};
    bool custom_metric = false;

    if (metric_chol_LT == nullptr) {
      u_grad[0][0] = 1.0;
      u_grad[1][1] = 1.0;
      u_grad[2][2] = 1.0;
    } else {
      custom_metric = true;
      const T* Li = metric_chol_LT + (b * ne_sz + iu) * 9;
      const T* Lj = metric_chol_LT + (b * ne_sz + ju) * 9;
#pragma unroll
      for (int a = 0; a < 3; ++a) {
#pragma unroll
        for (int col = 0; col < 3; ++col) {
          pm.Li_T[3 * col + a] = static_cast<double>(Li[3 * a + col]);
          pm.Lj_T[3 * col + a] = static_cast<double>(Lj[3 * a + col]);
        }
      }
      double Mij[9];
#pragma unroll
      for (int a = 0; a < 3; ++a) {
#pragma unroll
        for (int col = 0; col < 3; ++col) {
          double s = 0.0;
#pragma unroll
          for (int k = 0; k < 3; ++k) {
            s += static_cast<double>(Li[3 * a + k]) * static_cast<double>(Li[3 * col + k]) +
                 static_cast<double>(Lj[3 * a + k]) * static_cast<double>(Lj[3 * col + k]);
          }
          Mij[3 * a + col] = s;
        }
      }
      double Cij[9];
      if (chol3x3_and_inv_t_dev(Mij, Cij, pm.C_inv_T)) {
#pragma unroll
        for (int a = 0; a < 3; ++a) {
#pragma unroll
          for (int d = 0; d < 3; ++d) u_grad[d][a] = Cij[3 * a + d];
        }
      } else {
        pm.fallback_zero = 1;
      }
    }

    double r = 0.0, gr[3]{0.0, 0.0, 0.0}, lap_r = 0.0;
    if (!jp.pbc_enabled) {
      l2_norm_3d_5p_dev(u_val, u_grad, u_lap, r, gr, lap_r);
    } else {
      double f7[5][7];
      eval_pbc_pair_5p_dev(jp.inv_lattice, jp.metric, u_val, u_grad, u_lap, true, false, f7);
      r = f7[0][0];
      gr[0] = f7[1][0];
      gr[1] = f7[2][0];
      gr[2] = f7[3][0];
      lap_r = f7[4][0];
    }

    const bool same_spin = ((j < na) == i_up);
    const double alpha = is_spatial ? a_iso : (same_spin ? a_par : a_anti);
    const double cusp = is_spatial ? jp.spatial_cusp : (same_spin ? kCuspPar3D : kCuspAnti3D);
    const double inv_apr = 1.0 / (alpha + r);
    const double inv_apr2 = inv_apr * inv_apr;
    const double ca2 = cusp * alpha * alpha;
    const double f_val = -ca2 * inv_apr;
    const double df = ca2 * inv_apr2;
    const double d2f = -2.0 * ca2 * inv_apr2 * inv_apr;

    j_val += f_val;
    const double gz0 = df * gr[0];
    const double gz1 = df * gr[1];
    const double gz2 = df * gr[2];
    const double gr_norm2 = gr[0] * gr[0] + gr[1] * gr[1] + gr[2] * gr[2];
    const double lap_z = df * lap_r + d2f * gr_norm2;

    auto add_grad = [&](std::size_t idx, double delta) {
      const T d_t = static_cast<T>(delta);
      if (use_buf) {
        jas_atomic_add(&grad_smem[idx], d_t);
      } else if (gr_out != nullptr) {
        jas_atomic_add(&gr_out[idx], d_t);
      }
    };

    if (!custom_metric) {
      if (need_grad) {
        add_grad(3 * ju + 0, gz0);
        add_grad(3 * ju + 1, gz1);
        add_grad(3 * ju + 2, gz2);
        add_grad(3 * iu + 0, -gz0);
        add_grad(3 * iu + 1, -gz1);
        add_grad(3 * iu + 2, -gz2);
      }
      j_lap += 2.0 * lap_z;
    } else if (!pm.fallback_zero) {
      if (need_grad) {
        const double gd0 = pm.C_inv_T[0] * gz0 + pm.C_inv_T[1] * gz1 + pm.C_inv_T[2] * gz2;
        const double gd1 = pm.C_inv_T[4] * gz1 + pm.C_inv_T[5] * gz2;
        const double gd2 = pm.C_inv_T[8] * gz2;
#pragma unroll
        for (int a = 0; a < 3; ++a) {
          add_grad(3 * ju + static_cast<std::size_t>(a),
                   pm.Lj_T[3 * a + 0] * gd0 + pm.Lj_T[3 * a + 1] * gd1 + pm.Lj_T[3 * a + 2] * gd2);
          add_grad(3 * iu + static_cast<std::size_t>(a),
                   -(pm.Li_T[3 * a + 0] * gd0 + pm.Li_T[3 * a + 1] * gd1 + pm.Li_T[3 * a + 2] * gd2));
        }
      }
      j_lap += lap_z;
    }
  }

  for (int off = 16; off > 0; off >>= 1) {
    j_val += __shfl_xor_sync(0xffffffffu, j_val, off);
    j_lap += __shfl_xor_sync(0xffffffffu, j_lap, off);
  }
  if ((tid & 31) == 0) {
    s_val[tid >> 5] = j_val;
    s_lap[tid >> 5] = j_lap;
  }
  __syncthreads();

  if (tid == 0) {
    const double tot_val = s_val[0] + s_val[1] + s_val[2] + s_val[3];
    const double tot_lap = s_lap[0] + s_lap[1] + s_lap[2] + s_lap[3];
    if (n_pb == 1) {
      if (log_abs_inout != nullptr) {
        log_abs_inout[b] = static_cast<T>(static_cast<double>(log_abs_inout[b]) + tot_val);
      }
      if (lap_r_inout != nullptr) {
        lap_r_inout[b] = static_cast<T>(static_cast<double>(lap_r_inout[b]) + tot_lap);
      }
    } else {
      if (log_abs_inout != nullptr && tot_val != 0.0) {
        jas_atomic_add(&log_abs_inout[b], static_cast<T>(tot_val));
      }
      if (lap_r_inout != nullptr && tot_lap != 0.0) {
        jas_atomic_add(&lap_r_inout[b], static_cast<T>(tot_lap));
      }
    }
  }
  if (use_buf && gr_out != nullptr) {
    if (n_pb == 1) {
      for (std::size_t d = static_cast<std::size_t>(tid); d < D; d += 128) {
        gr_out[d] = static_cast<T>(static_cast<double>(gr_out[d]) + static_cast<double>(grad_smem[d]));
      }
    } else {
      for (std::size_t d = static_cast<std::size_t>(tid); d < D; d += 128) {
        const T gv = grad_smem[d];
        if (gv != T(0)) jas_atomic_add(&gr_out[d], gv);
      }
    }
  }
}

template <typename T>
__global__ void eval_jastrow_per_walker_vjp_kernel(std::size_t B_c,
                                                   GpuJastrowParams jp,
                                                   const T* params,
                                                   const T* ee,
                                                   const T* r_ee,
                                                   T* dj_anti_b,
                                                   T* dj_par_b,
                                                   DeviceMatrixView<T> spring_dO) {
  const std::size_t b = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (b >= B_c) return;

  if constexpr (std::is_same_v<T, float>) {
    if (!jp.pbc_enabled && jp.enabled == 1) {
      auto sgn_abs_f = [](float x) -> float { return (x > 0.0f) ? 1.0f : ((x < 0.0f) ? -1.0f : 0.0f); };
      const float raw_anti_f = params[jp.off_ee_anti];
      const float raw_par_f = params[jp.off_ee_par];
      const float a_anti_f = fabsf(raw_anti_f);
      const float a_par_f = fabsf(raw_par_f);
      const float s_anti_f = sgn_abs_f(raw_anti_f);
      const float s_par_f = sgn_abs_f(raw_par_f);
      const int ne = jp.nelec;
      const int na = jp.n_alpha;
      const std::size_t npairs = static_cast<std::size_t>(ne * ne);
      float dj_anti_f = 0.0f;
      float dj_par_f = 0.0f;
      for (int i = 0; i < ne; ++i) {
        const bool i_up = (i < na);
        for (int j = i + 1; j < ne; ++j) {
          const float r = r_ee[b * npairs + static_cast<std::size_t>(i * ne + j)];
          if ((j < na) == i_up) {
            const float inv = 1.0f / (a_par_f + r);
            dj_par_f += -0.25f * s_par_f * a_par_f * (a_par_f + 2.0f * r) * inv * inv;
          } else {
            const float inv = 1.0f / (a_anti_f + r);
            dj_anti_f += -0.50f * s_anti_f * a_anti_f * (a_anti_f + 2.0f * r) * inv * inv;
          }
        }
      }
      dj_anti_b[b] = dj_anti_f;
      dj_par_b[b] = dj_par_f;
      if (!spring_dO.empty()) {
        spring_dO(b, jp.off_ee_anti) = dj_anti_f;
        spring_dO(b, jp.off_ee_par) = dj_par_f;
      }
      return;
    }
  }

  auto sgn_abs_d = [](double x) -> double { return (x > 0.0) ? 1.0 : ((x < 0.0) ? -1.0 : 0.0); };
  const bool is_spatial = (jp.enabled == 2);
  const double raw_iso = is_spatial ? static_cast<double>(params[jp.off_ee_iso]) : 0.0;
  const double raw_anti = is_spatial ? 0.0 : static_cast<double>(params[jp.off_ee_anti]);
  const double raw_par = is_spatial ? 0.0 : static_cast<double>(params[jp.off_ee_par]);
  const double a_iso = fabs(raw_iso);
  const double a_anti = fabs(raw_anti);
  const double a_par = fabs(raw_par);
  const double s_iso = sgn_abs_d(raw_iso);
  const double s_anti = sgn_abs_d(raw_anti);
  const double s_par = sgn_abs_d(raw_par);
  const int ne = jp.nelec;
  const int na = jp.n_alpha;
  const std::size_t npairs = static_cast<std::size_t>(ne * ne);

  double dj_anti = 0.0;
  double dj_par = 0.0;
  for (int i = 0; i < ne; ++i) {
    const bool i_up = (i < na);
    for (int j = i + 1; j < ne; ++j) {
      const std::size_t idx = b * npairs + static_cast<std::size_t>(i * ne + j);
      double r = 0.0;
      if (!jp.pbc_enabled) {
        r = static_cast<double>(r_ee[idx]);
      } else {
        const double vx = static_cast<double>(ee[idx * 3 + 0]);
        const double vy = static_cast<double>(ee[idx * 3 + 1]);
        const double vz = static_cast<double>(ee[idx * 3 + 2]);
        double s[3];
#pragma unroll
        for (int m = 0; m < 3; ++m) {
          s[m] = jp.inv_lattice[3 * m + 0] * vx + jp.inv_lattice[3 * m + 1] * vy +
                 jp.inv_lattice[3 * m + 2] * vz;
        }
        r = pbc_periodic_norm_3d_dev(jp.metric, s);
      }
      if (is_spatial) {
        const double inv = 1.0 / (a_iso + r);
        dj_anti += -jp.spatial_cusp * s_iso * a_iso * (a_iso + 2.0 * r) * inv * inv;
      } else if ((j < na) == i_up) {
        const double inv = 1.0 / (a_par + r);
        dj_par += -kCuspPar3D * s_par * a_par * (a_par + 2.0 * r) * inv * inv;
      } else {
        const double inv = 1.0 / (a_anti + r);
        dj_anti += -kCuspAnti3D * s_anti * a_anti * (a_anti + 2.0 * r) * inv * inv;
      }
    }
  }

  dj_anti_b[b] = static_cast<T>(dj_anti);
  dj_par_b[b] = static_cast<T>(dj_par);
  if (!spring_dO.empty()) {
    if (is_spatial) {
      spring_dO(b, jp.off_ee_iso) = static_cast<T>(dj_anti);
    } else {
      spring_dO(b, jp.off_ee_anti) = static_cast<T>(dj_anti);
      spring_dO(b, jp.off_ee_par) = static_cast<T>(dj_par);
    }
  }
}


}  // namespace

// =============================================================================
// Public Detail Host Launchers
// =============================================================================

template <typename T>
void upload_fp64_array(CudaContext& ctx, const double* h_src, T* d_dst, std::size_t n) {
  if (n == 0) return;
  if constexpr (std::is_same_v<T, double>) {
    FERMINET_CUDA_CHECK(
        cudaMemcpyAsync(d_dst, h_src, n * sizeof(double), cudaMemcpyHostToDevice, ctx.stream()));
  } else {
    std::vector<T> tmp(n);
    for (std::size_t i = 0; i < n; ++i) tmp[i] = static_cast<T>(h_src[i]);
    FERMINET_CUDA_CHECK(
        cudaMemcpyAsync(d_dst, tmp.data(), n * sizeof(T), cudaMemcpyHostToDevice, ctx.stream()));
  }
  ctx.synchronize();
}

template <typename T>
void download_fp64_array(CudaContext& ctx, const T* d_src, double* h_dst, std::size_t n) {
  if (n == 0) return;
  if constexpr (std::is_same_v<T, double>) {
    FERMINET_CUDA_CHECK(
        cudaMemcpyAsync(h_dst, d_src, n * sizeof(double), cudaMemcpyDeviceToHost, ctx.stream()));
    ctx.synchronize();
  } else {
    std::vector<T> tmp(n);
    FERMINET_CUDA_CHECK(
        cudaMemcpyAsync(tmp.data(), d_src, n * sizeof(T), cudaMemcpyDeviceToHost, ctx.stream()));
    ctx.synchronize();
    for (std::size_t i = 0; i < n; ++i) h_dst[i] = static_cast<double>(tmp[i]);
  }
}

template <typename T>
void add_constant_scalar_batch(CudaContext& ctx, T delta, T* d_vec, std::size_t n) {
  if (n == 0 || delta == T(0) || d_vec == nullptr) return;
  add_const_scalar_kernel<T>
      <<<static_cast<unsigned int>((n + 255) / 256), 256, 0, ctx.stream()>>>(delta, d_vec, n);
}

template <typename T>
void linear_vjp_chunked(CudaContext& ctx,
                        std::size_t B_c,
                        std::size_t B_total,
                        std::size_t num_tokens,
                        ConstDeviceMatrixView<T> X,
                        ConstDeviceMatrixView<T> W,
                        ConstDeviceMatrixView<T> dY,
                        DeviceMatrixView<T> dX,
                        DeviceMatrixView<T> dW,
                        T* d_db,
                        bool accumulate_params,
                        bool accumulate_dx,
                        DeviceKfacStats<T>* kfac_stats,
                        std::size_t blk_idx,
                        bool has_bias,
                        DeviceMatrixView<T> spring_dO,
                        std::size_t off_w,
                        std::size_t off_b,
                        const T* d_walker_weights) {
  if (B_c == 0 || num_tokens == 0) return;

  if (kfac_stats == nullptr || blk_idx >= kfac_stats->num_blocks() ||
      !(*kfac_stats)[blk_idx].has_kronecker()) {
    cuda_linear_vjp_batched<T>(ctx, X, B_c, num_tokens, W, dY, dX, dW, d_db, accumulate_params,
                               accumulate_dx, {}, {}, false, spring_dO, off_w, has_bias, off_b,
                               T(1), d_walker_weights);
    return;
  }

  auto& kp = (*kfac_stats)[blk_idx].kron[0];
  const T kfac_scale =
      (B_total > 0) ? static_cast<T>(static_cast<double>(B_c) / static_cast<double>(B_total))
                    : T(1);
  cuda_linear_vjp_batched<T>(ctx, X, B_c, num_tokens, W, dY, dX, dW, d_db, accumulate_params,
                             accumulate_dx, kp.A_view(), kp.G_view(), has_bias, spring_dO, off_w,
                             has_bias, off_b, kfac_scale, d_walker_weights);
}

template <typename T>
void accumulate_kfac_diagonals_from_spring_O(CudaContext& ctx,
                                             std::size_t B_c,
                                             std::size_t B_total,
                                             ConstDeviceMatrixView<T> spring_O_c,
                                             DeviceKfacStats<T>& kfac_stats) {
  if (B_c == 0 || B_total == 0 || spring_O_c.empty()) return;
  const double inv_b = 1.0 / static_cast<double>(B_total);
  for (auto& st : kfac_stats.blocks()) {
    if (!st.has_diagonal() || st.meta.size == 0) continue;
    const std::size_t sz = st.meta.size;
    launch_accum_kfac_diag_from_O<T>(
        ctx.stream(), spring_O_c, st.meta.offset, sz, inv_b, st.d_diag.data(), st.d_diag_sum.data());
  }
}

template <typename T>
void commit_per_walker_param_block(CudaContext& ctx,
                                   std::size_t B_c,
                                   std::size_t B_total,
                                   const T* d_per_w,
                                   std::size_t param_offset,
                                   std::size_t param_size,
                                   const T* d_walker_weights,
                                   T* d_grad_params_acc,
                                   DeviceMatrixView<T> spring_dO,
                                   DeviceKfacStats<T>* kfac_stats,
                                   std::size_t blk_idx) {
  if (B_c == 0 || param_size == 0 || d_per_w == nullptr) return;
  if (!spring_dO.empty()) {
    copy_submat_to_O_kernel<T>
        <<<static_cast<unsigned int>((B_c * param_size + 255) / 256), 256, 0, ctx.stream()>>>(
            d_per_w, B_c, param_size, spring_dO, param_offset);
  }
  if (spring_dO.empty() && kfac_stats != nullptr && blk_idx < kfac_stats->num_blocks() &&
      (*kfac_stats)[blk_idx].has_diagonal() && B_total > 0) {
    auto& st = (*kfac_stats)[blk_idx];
    const double inv_b = 1.0 / static_cast<double>(B_total);
    ConstDeviceMatrixView<T> pw_view(d_per_w, B_c, param_size, param_size);
    launch_accum_kfac_diag_from_O<T>(
        ctx.stream(), pw_view, 0, param_size, inv_b, st.d_diag.data(), st.d_diag_sum.data());
  }
  if (d_grad_params_acc != nullptr) {
    const T* w_ptr = (d_walker_weights != nullptr) ? d_walker_weights : ctx.ones_ptr<T>(B_c);
    blas::gemv<T>(ctx, blas::Transpose::kTrans, B_c, param_size, T(1), d_per_w, param_size, w_ptr,
                  T(1), d_grad_params_acc + param_offset);
  }
}

template <typename T>
void cuda_build_raw_coords_batch(CudaContext& ctx,
                                 std::size_t B_c,
                                 std::size_t nelec,
                                 std::size_t natoms,
                                 const T* d_R_b_x_3ne,
                                 const T* d_atoms_na_x_3,
                                 T* d_ae_out,
                                 T* d_r_ae_out,
                                 T* d_ee_out,
                                 T* d_r_ee_out) {
  if (B_c == 0 || nelec == 0) return;
  if (natoms > 0 && d_ae_out != nullptr && d_r_ae_out != nullptr) {
    const std::size_t tot_ae = B_c * nelec * natoms;
    build_raw_ae_kernel<T>
        <<<static_cast<unsigned int>((tot_ae + 255) / 256), 256, 0, ctx.stream()>>>(
            B_c, nelec, natoms, d_R_b_x_3ne, d_atoms_na_x_3, d_ae_out, d_r_ae_out);
  }
  if (d_ee_out != nullptr && d_r_ee_out != nullptr) {
    const std::size_t tot_ee = B_c * nelec * nelec;
    build_raw_ee_kernel<T>
        <<<static_cast<unsigned int>((tot_ee + 255) / 256), 256, 0, ctx.stream()>>>(
            B_c, nelec, d_R_b_x_3ne, d_ee_out, d_r_ee_out);
  }
}

template <typename T>
void cuda_eval_input_features_primal_batch(CudaContext& ctx,
                                           std::size_t B_c,
                                           const GpuFeatureParams& fp,
                                           const T* d_ae,
                                           const T* d_r_ae,
                                           const T* d_ee,
                                           const T* d_r_ee,
                                           T* d_h1_bt_out,
                                           T* d_h2_bpair_out) {
  if (B_c == 0) return;
  if (d_h1_bt_out != nullptr && fp.natoms > 0 && fp.d1_in > 0) {
    const std::size_t tot = B_c * static_cast<std::size_t>(fp.nelec * fp.natoms);
    eval_h1_primal_kernel<T>
        <<<static_cast<unsigned int>((tot + 255) / 256), 256, 0, ctx.stream()>>>(
            B_c, fp, d_ae, d_r_ae, d_h1_bt_out);
  }
  if (d_h2_bpair_out != nullptr && fp.d2_in > 0) {
    const std::size_t tot = B_c * static_cast<std::size_t>(fp.nelec * fp.nelec);
    eval_h2_primal_kernel<T>
        <<<static_cast<unsigned int>((tot + 255) / 256), 256, 0, ctx.stream()>>>(
            B_c, fp, d_ee, d_r_ee, d_h2_bpair_out);
  }
}

template <typename T>
void cuda_append_spins_primal_batch(CudaContext& ctx,
                                    std::size_t B_c,
                                    std::size_t nelec,
                                    std::size_t d1_in,
                                    const T* d_ae_feat_bt,
                                    const T* d_spins_ne,
                                    T* d_feat_bt_out) {
  if (B_c == 0 || nelec == 0) return;
  const std::size_t tot = B_c * nelec * (d1_in + 1);
  append_spins_primal_kernel<T>
      <<<static_cast<unsigned int>((tot + 255) / 256), 256, 0, ctx.stream()>>>(
          B_c, nelec, d1_in, d_ae_feat_bt, d_spins_ne, d_feat_bt_out);
}

template <typename T>
void cuda_build_one_electron_feature_jet_batch(CudaContext& ctx,
                                               std::size_t B_c,
                                               const GpuFeatureParams& fp,
                                               const T* d_R_b_x_3ne,
                                               const T* d_atoms_na_x_3,
                                               const T* d_metric_chol_LT,
                                               DeviceJetView<T> h1_jet_out,
                                               DeviceJetView<T> ae_loc_5p_out,
                                               DeviceJetView<T> rae_loc_5p_out) {
  if (B_c == 0) return;
  if (!h1_jet_out.empty()) {
    FERMINET_CUDA_CHECK(
        cudaMemsetAsync(h1_jet_out.data(), 0, h1_jet_out.total_size() * sizeof(T), ctx.stream()));
  }
  if (fp.natoms == 0) return;
  const std::size_t tot = B_c * static_cast<std::size_t>(fp.nelec * fp.natoms);
  build_one_electron_feature_jet_kernel<T>
      <<<static_cast<unsigned int>((tot + 255) / 256), 256, 0, ctx.stream()>>>(
          B_c, fp, d_R_b_x_3ne, d_atoms_na_x_3, d_metric_chol_LT, h1_jet_out, ae_loc_5p_out,
          rae_loc_5p_out);
}

template <typename T>
void cuda_append_spins_jet_batch(CudaContext& ctx,
                                 ConstDeviceJetView<T> ae_feat_jet,
                                 const T* d_spins_ne,
                                 DeviceJetView<T> feat_jet_out) {
  if (feat_jet_out.empty()) return;
  const std::size_t tot = feat_jet_out.total_size();
  append_spins_jet_kernel<T>
      <<<static_cast<unsigned int>((tot + 255) / 256), 256, 0, ctx.stream()>>>(
          ae_feat_jet, d_spins_ne, feat_jet_out);
}

template <typename T>
void cuda_build_two_electron_rel_feature_jet_batch(CudaContext& ctx,
                                                   std::size_t B_c,
                                                   const GpuFeatureParams& fp,
                                                   const T* d_R_b_x_3ne,
                                                   const T* d_metric_chol_LT,
                                                   DeviceJetView<T> ee_rel_5p_out,
                                                   GpuPairMetricMap* d_pair_maps_out) {
  if (B_c == 0 || ee_rel_5p_out.empty()) return;
  const std::size_t tot = B_c * static_cast<std::size_t>(fp.nelec * fp.nelec);
  build_two_electron_rel_feature_jet_kernel<T>
      <<<static_cast<unsigned int>((tot + 255) / 256), 256, 0, ctx.stream()>>>(
          B_c, fp, d_R_b_x_3ne, d_metric_chol_LT, ee_rel_5p_out, d_pair_maps_out);
}

template <typename T>
void cuda_build_two_electron_full_feature_jet_batch(CudaContext& ctx,
                                                    std::size_t B_c,
                                                    const GpuFeatureParams& fp,
                                                    const T* d_R_b_x_3ne,
                                                    const T* d_metric_chol_LT,
                                                    DeviceJetView<T> ee_full_jet_out) {
  if (B_c == 0 || ee_full_jet_out.empty()) return;
  DeviceArenaScope scope(ctx.arena());
  const std::size_t ne = static_cast<std::size_t>(fp.nelec);
  const std::size_t npairs = ne * ne;
  DeviceJetView<T> ee_rel_5p =
      make_device_arena_jet<T>(ctx.arena(), B_c * npairs, 3, 1, static_cast<std::size_t>(fp.d2_in));
  GpuPairMetricMap* d_maps =
      (d_metric_chol_LT != nullptr) ? ctx.arena().alloc<GpuPairMetricMap>(B_c * npairs) : nullptr;
  cuda_build_two_electron_rel_feature_jet_batch<T>(ctx, B_c, fp, d_R_b_x_3ne, d_metric_chol_LT,
                                                   ee_rel_5p, d_maps);

  FERMINET_CUDA_CHECK(cudaMemsetAsync(ee_full_jet_out.data(), 0,
                                      ee_full_jet_out.total_size() * sizeof(T), ctx.stream()));
  const std::size_t tot = B_c * npairs * static_cast<std::size_t>(fp.d2_in);
  scatter_rel_5p_to_full_ee_jet_kernel<T>
      <<<static_cast<unsigned int>((tot + 255) / 256), 256, 0, ctx.stream()>>>(
          B_c, ne, ee_rel_5p, d_maps, d_metric_chol_LT != nullptr, ee_full_jet_out);
}

template <typename T>
void cuda_eval_jastrow_primal_batch(CudaContext& ctx,
                                    std::size_t B_c,
                                    const GpuJastrowParams& jp,
                                    const T* d_params,
                                    const T* d_ee,
                                    const T* d_r_ee,
                                    T* d_j_val_out) {
  if (B_c == 0 || d_j_val_out == nullptr) return;
  if (!jp.enabled) {
    FERMINET_CUDA_CHECK(cudaMemsetAsync(d_j_val_out, 0, B_c * sizeof(T), ctx.stream()));
    return;
  }
  eval_jastrow_primal_kernel<T>
      <<<static_cast<unsigned int>(B_c), 128, 0, ctx.stream()>>>(
          B_c, jp, d_params, d_ee, d_r_ee, d_j_val_out);
}

template <typename T>
void cuda_eval_jastrow_jet_accum_batch(CudaContext& ctx,
                                       std::size_t B_c,
                                       const GpuJastrowParams& jp,
                                       const T* d_params,
                                       const T* d_R_b_x_3ne,
                                       const T* d_metric_chol_LT,
                                       T* d_log_abs_inout,
                                       T* d_grad_r_inout,
                                       T* d_lap_r_inout) {
  if (B_c == 0 || !jp.enabled || jp.nelec < 2) return;
  const std::size_t ne_sz = static_cast<std::size_t>(jp.nelec);
  const std::size_t D = 3 * ne_sz;
  const std::size_t n_upairs = (ne_sz * (ne_sz - 1)) >> 1;

  const std::size_t max_pb = std::max<std::size_t>(1, (n_upairs + 7) / 8);
  const std::size_t target_pb = (432 + B_c - 1) / B_c;
  const std::size_t work_pb = (n_upairs + 1023) / 1024;
  const std::size_t pair_blocks =
      std::min(max_pb, std::max(std::size_t{1}, std::max(target_pb, work_pb)));

  const std::size_t want_smem = (d_grad_r_inout != nullptr) ? (D * sizeof(T)) : 0;
  const std::size_t max_optin_smem =
      (ctx.props().shared_mem_per_block_optin > 64)
          ? (ctx.props().shared_mem_per_block_optin - 64)
          : (48 * 1024 - 64);
  const std::size_t default_smem =
      (ctx.props().shared_mem_per_block > 64)
          ? (ctx.props().shared_mem_per_block - 64)
          : (48 * 1024 - 64);
  const bool use_smem = (d_grad_r_inout != nullptr) && (want_smem <= max_optin_smem);
  const std::size_t smem_bytes = use_smem ? want_smem : 0;
  if (use_smem && smem_bytes > default_smem) {
    FERMINET_CUDA_CHECK(cudaFuncSetAttribute(
        eval_jastrow_jet_accum_kernel<T>, cudaFuncAttributeMaxDynamicSharedMemorySize,
        static_cast<int>(smem_bytes)));
  }

  constexpr std::size_t kMaxGridY = 32768;
  for (std::size_t b0 = 0; b0 < B_c; b0 += kMaxGridY) {
    const std::size_t b_sub = std::min<std::size_t>(kMaxGridY, B_c - b0);
    const dim3 grid(static_cast<unsigned int>(pair_blocks), static_cast<unsigned int>(b_sub));
    eval_jastrow_jet_accum_kernel<T><<<grid, 128, smem_bytes, ctx.stream()>>>(
        b_sub, jp, d_params, d_R_b_x_3ne + b0 * D,
        (d_metric_chol_LT != nullptr) ? (d_metric_chol_LT + b0 * ne_sz * 9) : nullptr,
        (d_log_abs_inout != nullptr) ? (d_log_abs_inout + b0) : nullptr,
        (d_grad_r_inout != nullptr) ? (d_grad_r_inout + b0 * D) : nullptr,
        (d_lap_r_inout != nullptr) ? (d_lap_r_inout + b0) : nullptr,
        use_smem);
  }
}

template <typename T>
void cuda_eval_jastrow_vjp_batch(CudaContext& ctx,
                                 std::size_t B_c,
                                 const GpuJastrowParams& jp,
                                 const T* d_params,
                                 const T* d_ee,
                                 const T* d_r_ee,
                                 const T* d_upstream_dlog,
                                 T* d_grad_params_acc,
                                 DeviceMatrixView<T> spring_dO,
                                 std::size_t B_total,
                                 DeviceKfacStats<T>* kfac_stats) {
  if (B_c == 0 || !jp.enabled) return;
  DeviceArenaScope scope(ctx.arena());
  T* d_dj_anti = ctx.arena().alloc<T>(B_c);
  T* d_dj_par = ctx.arena().alloc<T>(B_c);
  eval_jastrow_per_walker_vjp_kernel<T>
      <<<static_cast<unsigned int>((B_c + 255) / 256), 256, 0, ctx.stream()>>>(
          B_c, jp, d_params, d_ee, d_r_ee, d_dj_anti, d_dj_par, spring_dO);
  const std::size_t b_tot = (B_total > 0) ? B_total : B_c;
  if (jp.enabled == 2) {
    commit_per_walker_param_block<T>(ctx, B_c, b_tot, d_dj_anti, jp.off_ee_iso, 1, d_upstream_dlog,
                                     d_grad_params_acc, {}, kfac_stats,
                                     static_cast<std::size_t>(-1));
  } else {
    commit_per_walker_param_block<T>(ctx, B_c, b_tot, d_dj_anti, jp.off_ee_anti, 1,
                                     d_upstream_dlog, d_grad_params_acc, {}, kfac_stats,
                                     spring_dO.empty() ? jp.blk_ee_anti
                                                       : static_cast<std::size_t>(-1));
    commit_per_walker_param_block<T>(ctx, B_c, b_tot, d_dj_par, jp.off_ee_par, 1, d_upstream_dlog,
                                     d_grad_params_acc, {}, kfac_stats,
                                     spring_dO.empty() ? jp.blk_ee_par
                                                       : static_cast<std::size_t>(-1));
  }
}

#define FERMINET_INSTANTIATE_NET_FEAT_JAS(T)                                                       \
  template void upload_fp64_array<T>(CudaContext&, const double*, T*, std::size_t);                \
  template void download_fp64_array<T>(CudaContext&, const T*, double*, std::size_t);              \
  template void add_constant_scalar_batch<T>(CudaContext&, T, T*, std::size_t);                    \
  template void linear_vjp_chunked<T>(                                                             \
      CudaContext&, std::size_t, std::size_t, std::size_t, ConstDeviceMatrixView<T>,               \
      ConstDeviceMatrixView<T>, ConstDeviceMatrixView<T>, DeviceMatrixView<T>,                     \
      DeviceMatrixView<T>, T*, bool, bool, DeviceKfacStats<T>*, std::size_t, bool,                 \
      DeviceMatrixView<T>, std::size_t, std::size_t, const T*);                                    \
  template void accumulate_kfac_diagonals_from_spring_O<T>(                                        \
      CudaContext&, std::size_t, std::size_t, ConstDeviceMatrixView<T>, DeviceKfacStats<T>&);      \
  template void commit_per_walker_param_block<T>(                                                  \
      CudaContext&, std::size_t, std::size_t, const T*, std::size_t, std::size_t, const T*, T*,    \
      DeviceMatrixView<T>, DeviceKfacStats<T>*, std::size_t);                                      \
  template void cuda_build_raw_coords_batch<T>(CudaContext&, std::size_t, std::size_t,             \
                                               std::size_t, const T*, const T*, T*, T*, T*, T*);   \
  template void cuda_eval_input_features_primal_batch<T>(                                          \
      CudaContext&, std::size_t, const GpuFeatureParams&, const T*, const T*, const T*, const T*,  \
      T*, T*);                                                                                     \
  template void cuda_append_spins_primal_batch<T>(CudaContext&, std::size_t, std::size_t,          \
                                                  std::size_t, const T*, const T*, T*);            \
  template void cuda_build_one_electron_feature_jet_batch<T>(                                      \
      CudaContext&, std::size_t, const GpuFeatureParams&, const T*, const T*, const T*,            \
      DeviceJetView<T>, DeviceJetView<T>, DeviceJetView<T>);                                       \
  template void cuda_append_spins_jet_batch<T>(CudaContext&, ConstDeviceJetView<T>, const T*,      \
                                               DeviceJetView<T>);                                  \
  template void cuda_build_two_electron_rel_feature_jet_batch<T>(                                  \
      CudaContext&, std::size_t, const GpuFeatureParams&, const T*, const T*, DeviceJetView<T>,    \
      GpuPairMetricMap*);                                                                          \
  template void cuda_build_two_electron_full_feature_jet_batch<T>(                                 \
      CudaContext&, std::size_t, const GpuFeatureParams&, const T*, const T*, DeviceJetView<T>);   \
  template void cuda_eval_jastrow_primal_batch<T>(                                                 \
      CudaContext&, std::size_t, const GpuJastrowParams&, const T*, const T*, const T*, T*);       \
  template void cuda_eval_jastrow_jet_accum_batch<T>(                                              \
      CudaContext&, std::size_t, const GpuJastrowParams&, const T*, const T*, const T*, T*, T*,    \
      T*);                                                                                         \
  template void cuda_eval_jastrow_vjp_batch<T>(                                                    \
      CudaContext&, std::size_t, const GpuJastrowParams&, const T*, const T*, const T*, const T*,  \
      T*, DeviceMatrixView<T>, std::size_t, DeviceKfacStats<T>*);

FERMINET_INSTANTIATE_NET_FEAT_JAS(float)
FERMINET_INSTANTIATE_NET_FEAT_JAS(double)

#undef FERMINET_INSTANTIATE_NET_FEAT_JAS

}  // namespace detail
}  // namespace ferminet::cuda
