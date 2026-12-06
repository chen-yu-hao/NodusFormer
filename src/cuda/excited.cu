#include "ferminet/cuda/excited.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstring>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <type_traits>

#include "ferminet/core/linalg.hpp"
#include "ferminet/cuda/kernels.hpp"

namespace ferminet::cuda {

namespace {

constexpr unsigned int kThreads = 256;
constexpr double kNegInf = -std::numeric_limits<double>::infinity();

template <typename SrcT, typename DstT>
__global__ void cast_array_ex_kernel(std::size_t n, const SrcT* src, DstT* dst) {
  const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) {
    dst[i] = static_cast<DstT>(src[i]);
  }
}

template <typename SrcT, typename DstT>
void cast_array_ex(CudaContext& ctx, std::size_t n, const SrcT* d_src, DstT* d_dst) {
  if (n == 0) return;
  if constexpr (std::is_same_v<SrcT, DstT>) {
    if (d_src != d_dst) {
      FERMINET_CUDA_CHECK(
          cudaMemcpyAsync(d_dst, d_src, n * sizeof(DstT), cudaMemcpyDeviceToDevice, ctx.stream()));
    }
  } else {
    const unsigned int blocks = static_cast<unsigned int>((n + kThreads - 1) / kThreads);
    cast_array_ex_kernel<SrcT, DstT><<<blocks, kThreads, 0, ctx.stream()>>>(n, d_src, d_dst);
  }
}

__device__ __forceinline__ double warp_sum_f64_ex(double v) {
  for (int offset = 16; offset > 0; offset >>= 1) {
    v += __shfl_down_sync(0xffffffffu, v, offset);
  }
  return v;
}

__device__ __forceinline__ double int_pow_f64_dev(double x, int p) {
  if (p <= 0) return 1.0;
  if (p == 1) return x;
  if (p == 2) return x * x;
  if (p == 3) return x * x * x;
  double res = 1.0;
  double base = x;
  int e = p;
  while (e > 0) {
    if (e & 1) res *= base;
    base *= base;
    e >>= 1;
  }
  return res;
}

template <typename T>
__global__ void slice_spin_coords_ex_kernel(std::size_t B,
                                            int ne,
                                            int e_offset,
                                            int n_spin,
                                            const T* R_b_x_d,
                                            T* pts_out) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t total = B * static_cast<std::size_t>(n_spin) * 3ULL;
  if (idx >= total) return;
  const std::size_t k = idx % 3ULL;
  const std::size_t pt = idx / 3ULL;
  const std::size_t i = pt % static_cast<std::size_t>(n_spin);
  const std::size_t b = pt / static_cast<std::size_t>(n_spin);
  pts_out[idx] = R_b_x_d[(b * static_cast<std::size_t>(ne) +
                          static_cast<std::size_t>(e_offset) + i) *
                             3ULL +
                         k];
}

template <typename T>
__global__ void eval_cshell_radial_f64_kernel(std::size_t num_points,
                                              int n_cshell,
                                              const T* pts_x_3,
                                              const double* atom_coords_3a,
                                              const int* cshell_atom,
                                              const int* csr_row_ptr,
                                              const double* csr_exps,
                                              const double* csr_coeffs,
                                              double* rad_out) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t total = num_points * static_cast<std::size_t>(n_cshell);
  if (idx >= total) return;

  const int cs = static_cast<int>(idx % static_cast<std::size_t>(n_cshell));
  const std::size_t pt = idx / static_cast<std::size_t>(n_cshell);
  const int a = cshell_atom[cs];
  const double dx = static_cast<double>(pts_x_3[3 * pt + 0]) - atom_coords_3a[3 * a + 0];
  const double dy = static_cast<double>(pts_x_3[3 * pt + 1]) - atom_coords_3a[3 * a + 1];
  const double dz = static_cast<double>(pts_x_3[3 * pt + 2]) - atom_coords_3a[3 * a + 2];
  const double r2 = dx * dx + dy * dy + dz * dz;

  double sum = 0.0;
  const int beg = csr_row_ptr[cs];
  const int end = csr_row_ptr[cs + 1];
  for (int k = beg; k < end; ++k) {
    const double arg = csr_exps[k] * r2;
    if (arg < 700.0) {
      sum += csr_coeffs[k] * exp(-arg);
    }
  }
  rad_out[idx] = sum;
}

template <typename T>
__global__ void eval_ao_cart_from_rad_f64_kernel(std::size_t num_points,
                                                 int n_cshell,
                                                 int n_ao_cart,
                                                 const T* pts_x_3,
                                                 const double* atom_coords_3a,
                                                 const double* rad_vals,
                                                 const int* ao_cshell,
                                                 const int* ao_atom,
                                                 const int* ao_ix,
                                                 const int* ao_iy,
                                                 const int* ao_iz,
                                                 double* ao_cart_out) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t total = num_points * static_cast<std::size_t>(n_ao_cart);
  if (idx >= total) return;

  const int c = static_cast<int>(idx % static_cast<std::size_t>(n_ao_cart));
  const std::size_t pt = idx / static_cast<std::size_t>(n_ao_cart);
  const int a = ao_atom[c];
  const int cs = ao_cshell[c];
  const double dx = static_cast<double>(pts_x_3[3 * pt + 0]) - atom_coords_3a[3 * a + 0];
  const double dy = static_cast<double>(pts_x_3[3 * pt + 1]) - atom_coords_3a[3 * a + 1];
  const double dz = static_cast<double>(pts_x_3[3 * pt + 2]) - atom_coords_3a[3 * a + 2];

  const double mx = int_pow_f64_dev(dx, ao_ix[c]);
  const double my = int_pow_f64_dev(dy, ao_iy[c]);
  const double mz = int_pow_f64_dev(dz, ao_iz[c]);
  ao_cart_out[idx] =
      mx * my * mz * rad_vals[pt * static_cast<std::size_t>(n_cshell) + static_cast<std::size_t>(cs)];
}

__global__ void gather_uniq_mo_into_jet_f64_kernel(std::size_t B,
                                                   int n_spin,
                                                   int n_used,
                                                   int n_uniq,
                                                   const double* mo_b_ns_nused,
                                                   const int* uniq_occ_u_ns,
                                                   DeviceJetView<double> jet_out) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t mat_sz = static_cast<std::size_t>(n_spin * n_spin);
  const std::size_t total = B * static_cast<std::size_t>(n_uniq) * mat_sz;
  if (idx >= total) return;

  const std::size_t elem = idx % mat_sz;
  const std::size_t mat_id = idx / mat_sz;
  const int i = static_cast<int>(elem / static_cast<std::size_t>(n_spin));
  const int j = static_cast<int>(elem % static_cast<std::size_t>(n_spin));
  const int u = static_cast<int>(mat_id % static_cast<std::size_t>(n_uniq));
  const std::size_t b = mat_id / static_cast<std::size_t>(n_uniq);

  const int mo_col = uniq_occ_u_ns[u * n_spin + j];
  const double val =
      mo_b_ns_nused[(b * static_cast<std::size_t>(n_spin) + static_cast<std::size_t>(i)) *
                        static_cast<std::size_t>(n_used) +
                    static_cast<std::size_t>(mo_col)];
  jet_out.val_ptr(mat_id)[elem] = val;
}

/// Fallback partial-pivoting FP64 `slogdet` kernel when `n_spin > 32`.
__global__ void slogdet_large_matrix_f64_kernel(std::size_t n_mats,
                                                int N,
                                                DeviceJetView<double> jet_in,
                                                double* work_mats,
                                                double* signs_out,
                                                double* logabs_out) {
  const std::size_t m = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (m >= n_mats) return;

  double* A = work_mats + m * static_cast<std::size_t>(N * N);
  const double* src = jet_in.val_ptr(m);
  for (int idx = 0; idx < N * N; ++idx) A[idx] = src[idx];

  double sgn = 1.0;
  double lad = 0.0;
  for (int k = 0; k < N; ++k) {
    int piv = k;
    double best = fabs(A[k * N + k]);
    for (int i = k + 1; i < N; ++i) {
      const double v = fabs(A[i * N + k]);
      if (v > best) {
        best = v;
        piv = i;
      }
    }
    if (!(best > 0.0) || !isfinite(best)) {
      signs_out[m] = 0.0;
      logabs_out[m] = -INFINITY;
      return;
    }
    if (piv != k) {
      sgn = -sgn;
      for (int j = k; j < N; ++j) {
        const double tmp = A[k * N + j];
        A[k * N + j] = A[piv * N + j];
        A[piv * N + j] = tmp;
      }
    }
    const double diag = A[k * N + k];
    if (diag < 0.0) sgn = -sgn;
    lad += log(best);
    const double inv_d = 1.0 / diag;
    for (int i = k + 1; i < N; ++i) {
      const double f = A[i * N + k] * inv_d;
      for (int j = k + 1; j < N; ++j) {
        A[i * N + j] -= f * A[k * N + j];
      }
    }
  }
  signs_out[m] = sgn;
  logabs_out[m] = lad;
}

template <typename T>
__global__ void combine_ci_dets_logsumexp_kernel(std::size_t B,
                                                 std::size_t n_det,
                                                 int n_uniq_a,
                                                 int n_uniq_b,
                                                 bool has_alpha,
                                                 bool has_beta,
                                                 const double* sa_all,
                                                 const double* la_all,
                                                 const double* sb_all,
                                                 const double* lb_all,
                                                 const int* det_a_map,
                                                 const int* det_b_map,
                                                 const double* ci_signs,
                                                 const double* log_abs_ci,
                                                 double log_norm_const,
                                                 T* sign_out,
                                                 T* log_abs_out) {
  const std::size_t b = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (b >= B) return;

  double l_max = -INFINITY;
  for (std::size_t d = 0; d < n_det; ++d) {
    const double sa = has_alpha ? sa_all[b * static_cast<std::size_t>(n_uniq_a) + det_a_map[d]] : 1.0;
    const double la = has_alpha ? la_all[b * static_cast<std::size_t>(n_uniq_a) + det_a_map[d]] : 0.0;
    const double sb = has_beta ? sb_all[b * static_cast<std::size_t>(n_uniq_b) + det_b_map[d]] : 1.0;
    const double lb = has_beta ? lb_all[b * static_cast<std::size_t>(n_uniq_b) + det_b_map[d]] : 0.0;
    const double s_tot = ci_signs[d] * sa * sb;
    const double l_tot = log_abs_ci[d] + la + lb;
    if (s_tot != 0.0 && isfinite(l_tot) && l_tot > l_max) {
      l_max = l_tot;
    }
  }

  if (!isfinite(l_max)) {
    if (sign_out != nullptr) sign_out[b] = T(0);
    if (log_abs_out != nullptr) log_abs_out[b] = static_cast<T>(-INFINITY);
    return;
  }

  double sum_scaled = 0.0;
  for (std::size_t d = 0; d < n_det; ++d) {
    const double sa = has_alpha ? sa_all[b * static_cast<std::size_t>(n_uniq_a) + det_a_map[d]] : 1.0;
    const double la = has_alpha ? la_all[b * static_cast<std::size_t>(n_uniq_a) + det_a_map[d]] : 0.0;
    const double sb = has_beta ? sb_all[b * static_cast<std::size_t>(n_uniq_b) + det_b_map[d]] : 1.0;
    const double lb = has_beta ? lb_all[b * static_cast<std::size_t>(n_uniq_b) + det_b_map[d]] : 0.0;
    const double s_tot = ci_signs[d] * sa * sb;
    const double l_tot = log_abs_ci[d] + la + lb;
    if (s_tot != 0.0 && isfinite(l_tot)) {
      sum_scaled += s_tot * exp(l_tot - l_max);
    }
  }

  const double abs_sum = fabs(sum_scaled);
  if (!(abs_sum > 0.0) || !isfinite(abs_sum)) {
    if (sign_out != nullptr) sign_out[b] = T(0);
    if (log_abs_out != nullptr) log_abs_out[b] = static_cast<T>(-INFINITY);
    return;
  }

  if (sign_out != nullptr) {
    sign_out[b] = (sum_scaled >= 0.0) ? T(1) : T(-1);
  }
  if (log_abs_out != nullptr) {
    log_abs_out[b] = static_cast<T>(l_max + log(abs_sum) + log_norm_const);
  }
}

}  // namespace

// =============================================================================
// 1. `GpuRefWavefunction<T>` & `GpuAnchorCache<T>`
// =============================================================================

template <typename T>
struct GpuRefWavefunction<T>::Impl {
  int n_atoms = 0;
  int n_cshell = 0;
  int n_ao_cart = 0;
  int n_used_alpha = 0;
  int n_used_beta = 0;
  int n_uniq_alpha = 0;
  int n_uniq_beta = 0;

  DeviceBuffer<double> d_atom_coords;
  DeviceBuffer<int> d_cshell_atom;
  DeviceBuffer<int> d_csr_row_ptr;
  DeviceBuffer<double> d_csr_exps;
  DeviceBuffer<double> d_csr_coeffs;

  DeviceBuffer<int> d_ao_cshell;
  DeviceBuffer<int> d_ao_atom;
  DeviceBuffer<int> d_ao_ix;
  DeviceBuffer<int> d_ao_iy;
  DeviceBuffer<int> d_ao_iz;

  DeviceBuffer<double> d_cart_to_mo_alpha;
  DeviceBuffer<double> d_cart_to_mo_beta;
  DeviceBuffer<double> d_dom_c2mo_alpha;
  DeviceBuffer<double> d_dom_c2mo_beta;

  DeviceBuffer<int> d_uniq_occ_alpha;
  DeviceBuffer<int> d_uniq_occ_beta;
  DeviceBuffer<int> d_det_alpha_map;
  DeviceBuffer<int> d_det_beta_map;
  DeviceBuffer<double> d_ci_signs;
  DeviceBuffer<double> d_log_abs_ci;
};

template <typename T>
GpuRefWavefunction<T>::GpuRefWavefunction(const SystemSpec& sys, vmc::RefWavefunctionParams ref_params)
    : sys_(sys), ref_(std::move(ref_params)), impl_(std::make_unique<Impl>()) {
  if (sys_.ndim != 3) {
    throw std::invalid_argument("GpuRefWavefunction requires 3D SystemSpec");
  }
  if (static_cast<int>(sys_.num_electrons()) != ref_.n_alpha + ref_.n_beta) {
    throw std::invalid_argument("GpuRefWavefunction: electron count mismatch with RefWavefunctionParams");
  }
  upload_tables();
}

template <typename T>
GpuRefWavefunction<T>::~GpuRefWavefunction() = default;

template <typename T>
GpuRefWavefunction<T>::GpuRefWavefunction(GpuRefWavefunction&&) noexcept = default;

template <typename T>
GpuRefWavefunction<T>& GpuRefWavefunction<T>::operator=(GpuRefWavefunction&&) noexcept = default;

template <typename T>
void GpuRefWavefunction<T>::upload_tables() {
  const auto& ao = ref_.ao_params;
  impl_->n_atoms =
      (ao.atom_coords.rank() >= 1 && !ao.atom_coords.empty()) ? static_cast<int>(ao.atom_coords.dim(0)) : 0;
  const std::size_t n_uprim = ao.uprim_exp.size();
  impl_->n_cshell =
      (ao.rad_contraction.rank() == 2) ? static_cast<int>(ao.rad_contraction.dim(1)) : 0;
  impl_->n_ao_cart = static_cast<int>(ao.n_ao_cart);

  if (!ao.atom_coords.empty()) {
    impl_->d_atom_coords.upload(ao.atom_coords.data(), ao.atom_coords.size());
  }

  std::vector<int> h_cshell_atom(static_cast<std::size_t>(impl_->n_cshell), 0);
  for (std::size_t c = 0; c < ao.n_ao_cart; ++c) {
    const int cs = ao.ao_cshell[c];
    if (cs >= 0 && cs < impl_->n_cshell) {
      h_cshell_atom[static_cast<std::size_t>(cs)] = ao.ao_atom[c];
    }
  }
  std::vector<int> h_csr_ptr(static_cast<std::size_t>(impl_->n_cshell + 1), 0);
  std::vector<double> h_csr_exps;
  std::vector<double> h_csr_coeffs;
  for (int cs = 0; cs < impl_->n_cshell; ++cs) {
    h_csr_ptr[static_cast<std::size_t>(cs)] = static_cast<int>(h_csr_exps.size());
    for (std::size_t p = 0; p < n_uprim; ++p) {
      const double w = ao.rad_contraction(p, static_cast<std::size_t>(cs));
      if (w != 0.0) {
        h_csr_exps.push_back(ao.uprim_exp[p]);
        h_csr_coeffs.push_back(w);
        h_cshell_atom[static_cast<std::size_t>(cs)] = ao.uprim_atom[p];
      }
    }
  }
  h_csr_ptr[static_cast<std::size_t>(impl_->n_cshell)] = static_cast<int>(h_csr_exps.size());

  if (!h_cshell_atom.empty()) impl_->d_cshell_atom.upload(h_cshell_atom.data(), h_cshell_atom.size());
  impl_->d_csr_row_ptr.upload(h_csr_ptr.data(), h_csr_ptr.size());
  if (!h_csr_exps.empty()) impl_->d_csr_exps.upload(h_csr_exps.data(), h_csr_exps.size());
  if (!h_csr_coeffs.empty()) impl_->d_csr_coeffs.upload(h_csr_coeffs.data(), h_csr_coeffs.size());

  std::vector<int> h_ao_ix(ao.n_ao_cart, 0), h_ao_iy(ao.n_ao_cart, 0), h_ao_iz(ao.n_ao_cart, 0);
  for (std::size_t c = 0; c < ao.n_ao_cart; ++c) {
    const int m = ao.ao_mono[c];
    h_ao_ix[c] = ao.ix_arr[static_cast<std::size_t>(m)];
    h_ao_iy[c] = ao.iy_arr[static_cast<std::size_t>(m)];
    h_ao_iz[c] = ao.iz_arr[static_cast<std::size_t>(m)];
  }
  if (!ao.ao_cshell.empty()) impl_->d_ao_cshell.upload(ao.ao_cshell.data(), ao.ao_cshell.size());
  if (!ao.ao_atom.empty()) impl_->d_ao_atom.upload(ao.ao_atom.data(), ao.ao_atom.size());
  if (!h_ao_ix.empty()) {
    impl_->d_ao_ix.upload(h_ao_ix.data(), h_ao_ix.size());
    impl_->d_ao_iy.upload(h_ao_iy.data(), h_ao_iy.size());
    impl_->d_ao_iz.upload(h_ao_iz.data(), h_ao_iz.size());
  }

  impl_->n_used_alpha =
      (ref_.cart_to_mo_alpha.rank() == 2) ? static_cast<int>(ref_.cart_to_mo_alpha.dim(1)) : 0;
  impl_->n_used_beta =
      (ref_.cart_to_mo_beta.rank() == 2) ? static_cast<int>(ref_.cart_to_mo_beta.dim(1)) : 0;
  if (!ref_.cart_to_mo_alpha.empty()) {
    impl_->d_cart_to_mo_alpha.upload(ref_.cart_to_mo_alpha.data(), ref_.cart_to_mo_alpha.size());
  }
  if (!ref_.cart_to_mo_beta.empty()) {
    impl_->d_cart_to_mo_beta.upload(ref_.cart_to_mo_beta.data(), ref_.cart_to_mo_beta.size());
  }

  impl_->n_uniq_alpha =
      (ref_.uniq_occ_alpha.rank() == 2) ? static_cast<int>(ref_.uniq_occ_alpha.dim(0)) : 0;
  impl_->n_uniq_beta =
      (ref_.uniq_occ_beta.rank() == 2) ? static_cast<int>(ref_.uniq_occ_beta.dim(0)) : 0;
  if (!ref_.uniq_occ_alpha.empty()) {
    impl_->d_uniq_occ_alpha.upload(ref_.uniq_occ_alpha.data(), ref_.uniq_occ_alpha.size());
  }
  if (!ref_.uniq_occ_beta.empty()) {
    impl_->d_uniq_occ_beta.upload(ref_.uniq_occ_beta.data(), ref_.uniq_occ_beta.size());
  }

  if (!ref_.det_alpha_map.empty()) {
    impl_->d_det_alpha_map.upload(ref_.det_alpha_map.data(), ref_.det_alpha_map.size());
  }
  if (!ref_.det_beta_map.empty()) {
    impl_->d_det_beta_map.upload(ref_.det_beta_map.data(), ref_.det_beta_map.size());
  }
  if (!ref_.ci_signs.empty()) impl_->d_ci_signs.upload(ref_.ci_signs.data(), ref_.ci_signs.size());
  if (!ref_.log_abs_ci.empty()) {
    impl_->d_log_abs_ci.upload(ref_.log_abs_ci.data(), ref_.log_abs_ci.size());
  }

  // Dominant determinant (`argmax_d |c_d|`) MO projection matrices for Stage-1a orbital pretraining
  if (ref_.n_det > 0) {
    std::size_t dom_d = 0;
    double best_la = kNegInf;
    for (std::size_t d = 0; d < ref_.n_det; ++d) {
      if (ref_.log_abs_ci[d] > best_la) {
        best_la = ref_.log_abs_ci[d];
        dom_d = d;
      }
    }
    if (ref_.n_alpha > 0 && impl_->n_ao_cart > 0) {
      const int ua = ref_.det_alpha_map[dom_d];
      std::vector<double> h_dom_a(static_cast<std::size_t>(impl_->n_ao_cart * ref_.n_alpha), 0.0);
      for (int c = 0; c < impl_->n_ao_cart; ++c) {
        for (int j = 0; j < ref_.n_alpha; ++j) {
          const int col = ref_.uniq_occ_alpha(static_cast<std::size_t>(ua), static_cast<std::size_t>(j));
          h_dom_a[static_cast<std::size_t>(c * ref_.n_alpha + j)] =
              ref_.cart_to_mo_alpha(static_cast<std::size_t>(c), static_cast<std::size_t>(col));
        }
      }
      impl_->d_dom_c2mo_alpha.upload(h_dom_a.data(), h_dom_a.size());
    }
    if (ref_.n_beta > 0 && impl_->n_ao_cart > 0) {
      const int ub = ref_.det_beta_map[dom_d];
      std::vector<double> h_dom_b(static_cast<std::size_t>(impl_->n_ao_cart * ref_.n_beta), 0.0);
      for (int c = 0; c < impl_->n_ao_cart; ++c) {
        for (int j = 0; j < ref_.n_beta; ++j) {
          const int col = ref_.uniq_occ_beta(static_cast<std::size_t>(ub), static_cast<std::size_t>(j));
          h_dom_b[static_cast<std::size_t>(c * ref_.n_beta + j)] =
              ref_.cart_to_mo_beta(static_cast<std::size_t>(c), static_cast<std::size_t>(col));
        }
      }
      impl_->d_dom_c2mo_beta.upload(h_dom_b.data(), h_dom_b.size());
    }
  }
}

template <typename T>
void GpuRefWavefunction<T>::eval_ao_raw_cart_batch(CudaContext& ctx,
                                                   std::size_t num_points,
                                                   const T* d_pts_x_3,
                                                   double* d_ao_cart_f64_out) const {
  if (num_points == 0 || impl_->n_ao_cart == 0) return;
  if (impl_->n_cshell == 0) {
    FERMINET_CUDA_CHECK(cudaMemsetAsync(
        d_ao_cart_f64_out, 0, num_points * static_cast<std::size_t>(impl_->n_ao_cart) * sizeof(double),
        ctx.stream()));
    return;
  }

  DeviceArenaScope scope(ctx.arena());
  const std::size_t n_rad = num_points * static_cast<std::size_t>(impl_->n_cshell);
  double* d_rad = ctx.arena().alloc<double>(n_rad);

  const unsigned int r_blocks = static_cast<unsigned int>((n_rad + kThreads - 1) / kThreads);
  eval_cshell_radial_f64_kernel<T><<<r_blocks, kThreads, 0, ctx.stream()>>>(
      num_points, impl_->n_cshell, d_pts_x_3, impl_->d_atom_coords.data(),
      impl_->d_cshell_atom.data(), impl_->d_csr_row_ptr.data(), impl_->d_csr_exps.data(),
      impl_->d_csr_coeffs.data(), d_rad);

  const std::size_t n_cart_tot = num_points * static_cast<std::size_t>(impl_->n_ao_cart);
  const unsigned int c_blocks = static_cast<unsigned int>((n_cart_tot + kThreads - 1) / kThreads);
  eval_ao_cart_from_rad_f64_kernel<T><<<c_blocks, kThreads, 0, ctx.stream()>>>(
      num_points, impl_->n_cshell, impl_->n_ao_cart, d_pts_x_3, impl_->d_atom_coords.data(),
      d_rad, impl_->d_ao_cshell.data(), impl_->d_ao_atom.data(), impl_->d_ao_ix.data(),
      impl_->d_ao_iy.data(), impl_->d_ao_iz.data(), d_ao_cart_f64_out);
}

template <typename T>
void GpuRefWavefunction<T>::eval_dominant_det_orbitals_batch(CudaContext& ctx,
                                                             std::size_t batch_size,
                                                             const T* d_R_b_x_d,
                                                             T* d_target_alpha_out,
                                                             T* d_target_beta_out) const {
  if (batch_size == 0) return;
  const int ne = static_cast<int>(num_electrons());
  DeviceArenaScope scope(ctx.arena());

  auto eval_spin = [&](int e_offset, int n_spin, const double* d_dom_c2mo, T* d_out) {
    if (n_spin <= 0 || d_out == nullptr) return;
    const std::size_t n_pts = batch_size * static_cast<std::size_t>(n_spin);
    T* d_pts = ctx.arena().alloc<T>(n_pts * 3ULL);
    double* d_ao_cart = ctx.arena().alloc<double>(n_pts * static_cast<std::size_t>(impl_->n_ao_cart));
    double* d_mo_f64 =
        std::is_same_v<T, double>
            ? reinterpret_cast<double*>(d_out)
            : ctx.arena().alloc<double>(n_pts * static_cast<std::size_t>(n_spin));

    const unsigned int s_blocks = static_cast<unsigned int>((n_pts * 3ULL + kThreads - 1) / kThreads);
    slice_spin_coords_ex_kernel<T><<<s_blocks, kThreads, 0, ctx.stream()>>>(
        batch_size, ne, e_offset, n_spin, d_R_b_x_d, d_pts);

    eval_ao_raw_cart_batch(ctx, n_pts, d_pts, d_ao_cart);

    blas::gemm<double>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kNoTrans,
                       n_pts, static_cast<std::size_t>(n_spin), static_cast<std::size_t>(impl_->n_ao_cart),
                       1.0, d_ao_cart, static_cast<std::size_t>(impl_->n_ao_cart),
                       d_dom_c2mo, static_cast<std::size_t>(n_spin),
                       0.0, d_mo_f64, static_cast<std::size_t>(n_spin));

    if constexpr (!std::is_same_v<T, double>) {
      cast_array_ex<double, T>(ctx, n_pts * static_cast<std::size_t>(n_spin), d_mo_f64, d_out);
    }
  };

  eval_spin(0, ref_.n_alpha, impl_->d_dom_c2mo_alpha.data(), d_target_alpha_out);
  eval_spin(ref_.n_alpha, ref_.n_beta, impl_->d_dom_c2mo_beta.data(), d_target_beta_out);
}

template <typename T>
void GpuRefWavefunction<T>::eval_log_psi_batch(CudaContext& ctx,
                                               std::size_t batch_size,
                                               const T* d_R_b_x_d,
                                               T* d_sign_out,
                                               T* d_log_abs_out) const {
  if (batch_size == 0) return;
  if (ref_.n_det == 0) {
    if (d_sign_out != nullptr) {
      FERMINET_CUDA_CHECK(cudaMemsetAsync(d_sign_out, 0, batch_size * sizeof(T), ctx.stream()));
    }
    if (d_log_abs_out != nullptr) {
      DeviceArenaScope scope(ctx.arena());
      std::vector<T> h_neg(batch_size, static_cast<T>(-INFINITY));
      FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_log_abs_out, h_neg.data(), batch_size * sizeof(T),
                                          cudaMemcpyHostToDevice, ctx.stream()));
      ctx.synchronize();
    }
    return;
  }

  const int ne = static_cast<int>(num_electrons());
  const std::size_t D = coord_dim();
  constexpr std::size_t kChunk = 2048;

  for (std::size_t b0 = 0; b0 < batch_size; b0 += kChunk) {
    const std::size_t bc = std::min(kChunk, batch_size - b0);
    DeviceArenaScope scope(ctx.arena());

    auto eval_spin_slogdets = [&](int e_offset, int n_spin, int n_used, int n_uniq,
                                  const double* d_c2mo, const int* d_uniq_occ,
                                  double*& d_s_out, double*& d_la_out) {
      if (n_spin <= 0 || n_uniq <= 0) {
        d_s_out = nullptr;
        d_la_out = nullptr;
        return;
      }
      const std::size_t n_pts = bc * static_cast<std::size_t>(n_spin);
      T* d_pts = ctx.arena().alloc<T>(n_pts * 3ULL);
      double* d_ao_cart = ctx.arena().alloc<double>(n_pts * static_cast<std::size_t>(impl_->n_ao_cart));
      double* d_mo = ctx.arena().alloc<double>(n_pts * static_cast<std::size_t>(n_used));

      const unsigned int s_blocks = static_cast<unsigned int>((n_pts * 3ULL + kThreads - 1) / kThreads);
      slice_spin_coords_ex_kernel<T><<<s_blocks, kThreads, 0, ctx.stream()>>>(
          bc, ne, e_offset, n_spin, d_R_b_x_d + b0 * D, d_pts);

      eval_ao_raw_cart_batch(ctx, n_pts, d_pts, d_ao_cart);

      blas::gemm<double>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kNoTrans,
                         n_pts, static_cast<std::size_t>(n_used), static_cast<std::size_t>(impl_->n_ao_cart),
                         1.0, d_ao_cart, static_cast<std::size_t>(impl_->n_ao_cart),
                         d_c2mo, static_cast<std::size_t>(n_used),
                         0.0, d_mo, static_cast<std::size_t>(n_used));

      const std::size_t n_mats = bc * static_cast<std::size_t>(n_uniq);
      const std::size_t mat_sz = static_cast<std::size_t>(n_spin * n_spin);
      DeviceJetView<double> jet =
          make_device_arena_jet<double>(ctx.arena(), n_mats, 0, 1, mat_sz, true, ctx.stream());

      const std::size_t total_gather = n_mats * mat_sz;
      const unsigned int g_blocks = static_cast<unsigned int>((total_gather + kThreads - 1) / kThreads);
      gather_uniq_mo_into_jet_f64_kernel<<<g_blocks, kThreads, 0, ctx.stream()>>>(
          bc, n_spin, n_used, n_uniq, d_mo, d_uniq_occ, jet);

      d_s_out = ctx.arena().alloc<double>(n_mats);
      d_la_out = ctx.arena().alloc<double>(n_mats);
      if (n_spin <= 32) {
        cuda_slater_per_matrix_fp64<double>(ctx, jet, static_cast<std::size_t>(n_spin),
                                            d_s_out, d_la_out, nullptr, nullptr, nullptr);
      } else {
        double* d_work = ctx.arena().alloc<double>(n_mats * mat_sz);
        const unsigned int m_blocks = static_cast<unsigned int>((n_mats + kThreads - 1) / kThreads);
        slogdet_large_matrix_f64_kernel<<<m_blocks, kThreads, 0, ctx.stream()>>>(
            n_mats, n_spin, jet, d_work, d_s_out, d_la_out);
      }
    };

    double* d_sa = nullptr;
    double* d_la = nullptr;
    double* d_sb = nullptr;
    double* d_lb = nullptr;
    eval_spin_slogdets(0, ref_.n_alpha, impl_->n_used_alpha, impl_->n_uniq_alpha,
                       impl_->d_cart_to_mo_alpha.data(), impl_->d_uniq_occ_alpha.data(), d_sa, d_la);
    eval_spin_slogdets(ref_.n_alpha, ref_.n_beta, impl_->n_used_beta, impl_->n_uniq_beta,
                       impl_->d_cart_to_mo_beta.data(), impl_->d_uniq_occ_beta.data(), d_sb, d_lb);

    const unsigned int b_blocks = static_cast<unsigned int>((bc + kThreads - 1) / kThreads);
    combine_ci_dets_logsumexp_kernel<T><<<b_blocks, kThreads, 0, ctx.stream()>>>(
        bc, ref_.n_det, impl_->n_uniq_alpha, impl_->n_uniq_beta,
        d_sa != nullptr, d_sb != nullptr, d_sa, d_la, d_sb, d_lb,
        impl_->d_det_alpha_map.data(), impl_->d_det_beta_map.data(),
        impl_->d_ci_signs.data(), impl_->d_log_abs_ci.data(), ref_.log_norm_const,
        (d_sign_out != nullptr) ? (d_sign_out + b0) : nullptr,
        (d_log_abs_out != nullptr) ? (d_log_abs_out + b0) : nullptr);
  }
}

template <typename T>
GpuAnchorCache<T> GpuAnchorCache<T>::from_host(CudaContext& ctx, const vmc::AnchorCache& host_cache) {
  GpuAnchorCache<T> out;
  out.n_cache = host_cache.signs.size();
  out.coord_dim = (out.n_cache > 0) ? (host_cache.positions.size() / out.n_cache) : 0;
  out.acceptance_rate = host_cache.acceptance_rate;
  out.method = host_cache.method;
  if (out.n_cache == 0) return out;

  std::vector<T> h_pos(host_cache.positions.size());
  for (std::size_t i = 0; i < h_pos.size(); ++i) h_pos[i] = static_cast<T>(host_cache.positions.data()[i]);
  std::vector<T> h_s(out.n_cache);
  std::vector<T> h_la(out.n_cache);
  for (std::size_t i = 0; i < out.n_cache; ++i) {
    h_s[i] = static_cast<T>(host_cache.signs[i]);
    h_la[i] = static_cast<T>(host_cache.log_abs_phi[i]);
  }
  out.d_positions.upload(h_pos.data(), h_pos.size(), ctx.stream());
  out.d_signs.upload(h_s.data(), h_s.size(), ctx.stream());
  out.d_log_abs_phi.upload(h_la.data(), h_la.size(), ctx.stream());
  ctx.synchronize();
  return out;
}

template <typename T>
vmc::AnchorCache GpuAnchorCache<T>::to_host(CudaContext& ctx, std::size_t num_electrons) const {
  vmc::AnchorCache out;
  out.acceptance_rate = acceptance_rate;
  out.method = method;
  if (n_cache == 0) return out;
  const std::size_t nd = (num_electrons > 0) ? (coord_dim / num_electrons) : 3;
  out.positions.resize({n_cache, num_electrons, nd}, false);
  out.signs.resize(n_cache);
  out.log_abs_phi.resize(n_cache);

  std::vector<T> h_pos(n_cache * coord_dim);
  std::vector<T> h_s(n_cache);
  std::vector<T> h_la(n_cache);
  d_positions.download(h_pos.data(), h_pos.size(), ctx.stream());
  d_signs.download(h_s.data(), h_s.size(), ctx.stream());
  d_log_abs_phi.download(h_la.data(), h_la.size(), ctx.stream());
  ctx.synchronize();

  for (std::size_t i = 0; i < h_pos.size(); ++i) {
    out.positions.data()[i] = static_cast<double>(h_pos[i]);
  }
  for (std::size_t i = 0; i < n_cache; ++i) {
    out.signs[i] = static_cast<double>(h_s[i]);
    out.log_abs_phi[i] = static_cast<double>(h_la[i]);
  }
  return out;
}

namespace {

template <typename T>
std::vector<T> init_walkers_around_atoms_host(const SystemSpec& sys,
                                              std::size_t n_walkers,
                                              std::uint64_t seed) {
  const std::size_t ne = sys.num_electrons();
  const std::size_t D = sys.coord_dim();
  std::vector<T> h_R(n_walkers * D, T(0));
  core::PCG64 rng(seed, 0xA1C0CAULL);

  std::vector<std::size_t> e_atom(ne, 0);
  if (!sys.atoms.empty()) {
    std::vector<double> rem(sys.atoms.size());
    for (std::size_t a = 0; a < sys.atoms.size(); ++a) {
      rem[a] = std::max(1.0, sys.atoms[a].charge);
    }
    for (std::size_t i = 0; i < ne; ++i) {
      std::size_t best = 0;
      for (std::size_t a = 1; a < rem.size(); ++a) {
        if (rem[a] > rem[best]) best = a;
      }
      e_atom[i] = best;
      rem[best] = std::max(0.25, rem[best] - 1.0);
    }
  }

  for (std::size_t w = 0; w < n_walkers; ++w) {
    for (std::size_t i = 0; i < ne; ++i) {
      double cx = 0.0, cy = 0.0, cz = 0.0;
      if (!sys.atoms.empty()) {
        const auto& c = sys.atoms[e_atom[i]].coords;
        cx = c[0]; cy = c[1]; cz = c[2];
      }
      h_R[(w * ne + i) * 3 + 0] = static_cast<T>(cx + 0.8 * rng.normal());
      h_R[(w * ne + i) * 3 + 1] = static_cast<T>(cy + 0.8 * rng.normal());
      h_R[(w * ne + i) * 3 + 2] = static_cast<T>(cz + 0.8 * rng.normal());
    }
  }
  return h_R;
}

}  // namespace

template <typename T>
GpuAnchorCache<T> sample_gpu_anchor_cache(CudaContext& ctx,
                                          const SystemSpec& sys,
                                          const GpuLogPsiBatchFn<T>& phi_log_psi_fn,
                                          std::size_t n_cache,
                                          std::uint64_t seed,
                                          std::size_t n_walkers,
                                          int burn_in_steps,
                                          int thin_steps,
                                          double step_size,
                                          bool use_harmonic_nuclear_scale,
                                          const std::string& method_label) {
  if (n_cache == 0) return GpuAnchorCache<T>{};
  const std::size_t W = std::max<std::size_t>(16, n_walkers);
  const std::size_t D = sys.coord_dim();

  GpuSamplerOptions sopts;
  sopts.sampler.kernel = vmc::SamplerKernel::kRwmh;
  sopts.sampler.steps = 1;
  sopts.sampler.blocks = 1;
  sopts.sampler.adapt_mode = vmc::AdaptMode::kRobbinsMonro;
  sopts.sampler.target_pmove = 0.50;
  sopts.sampler.scale.use_nuclear_scale = (use_harmonic_nuclear_scale && !sys.atoms.empty());
  sopts.sampler.scale.scale_mode = vmc::ScaleMode::kHarmonic;
  GpuSampler<T> sampler(sys, sopts);

  GpuSamplerState<T> sstate;
  sstate.init(W, D, step_size, 0.0, 0.50);

  const std::vector<T> h_init = init_walkers_around_atoms_host<T>(sys, W, seed ^ 0x55AA11ULL);
  DeviceBuffer<T> d_walkers(W * D);
  d_walkers.upload(h_init.data(), h_init.size(), ctx.stream());
  sampler.wrap_to_cell_batch(ctx, W, d_walkers.data());

  std::uint64_t step_counter = 0;
  for (int b = 0; b < std::max(0, burn_in_steps); ++b) {
    sampler.step(ctx, W, d_walkers.data(), sstate, phi_log_psi_fn, GpuJetBatchFn<T>{},
                 seed ^ 0xB111ULL, step_counter++, /*should_adapt=*/true, /*reuse_cached_psi=*/(b > 0));
  }

  GpuAnchorCache<T> out;
  out.n_cache = n_cache;
  out.coord_dim = D;
  out.method = method_label;
  out.d_positions.resize(n_cache * D, false, ctx.stream());
  out.d_signs.resize(n_cache, false, ctx.stream());
  out.d_log_abs_phi.resize(n_cache, false, ctx.stream());

  const int n_thin = std::max(1, thin_steps);
  std::size_t collected = 0;
  double acc_sum = 0.0;
  std::size_t acc_cnt = 0;

  while (collected < n_cache) {
    for (int t = 0; t < n_thin; ++t) {
      const auto diag = sampler.step(
          ctx, W, d_walkers.data(), sstate, phi_log_psi_fn, GpuJetBatchFn<T>{},
          seed ^ 0xC222ULL, step_counter++, /*should_adapt=*/false, /*reuse_cached_psi=*/true);
      acc_sum += diag.pmove;
      ++acc_cnt;
    }
    const std::size_t take = std::min(W, n_cache - collected);
    FERMINET_CUDA_CHECK(cudaMemcpyAsync(
        out.d_positions.data() + collected * D, d_walkers.data(), take * D * sizeof(T),
        cudaMemcpyDeviceToDevice, ctx.stream()));
    FERMINET_CUDA_CHECK(cudaMemcpyAsync(
        out.d_signs.data() + collected, sstate.d_sign.data(), take * sizeof(T),
        cudaMemcpyDeviceToDevice, ctx.stream()));
    FERMINET_CUDA_CHECK(cudaMemcpyAsync(
        out.d_log_abs_phi.data() + collected, sstate.d_log_abs.data(), take * sizeof(T),
        cudaMemcpyDeviceToDevice, ctx.stream()));
    collected += take;
  }
  ctx.synchronize();
  out.acceptance_rate = (acc_cnt > 0) ? (acc_sum / static_cast<double>(acc_cnt)) : 1.0;
  return out;
}

// =============================================================================
// 2. Stage-1 Two-Stage GPU Excited-State Pretraining & Jastrow Positivity Clamp
// =============================================================================

namespace {

template <typename T>
__global__ void clamp_min_range_kernel(T* params, std::size_t offset, std::size_t count, T min_val) {
  const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < count) {
    const T v = params[offset + i];
    if (!(v >= min_val)) {
      params[offset + i] = min_val;
    }
  }
}

template <typename T>
__global__ void gather_cache_minibatch_kernel(std::size_t B_sub,
                                              std::size_t D,
                                              const int* indices,
                                              const T* cache_pos,
                                              const T* cache_signs,
                                              const T* cache_la,
                                              T* batch_pos_out,
                                              T* batch_signs_out,
                                              T* batch_la_out) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t total = B_sub * D;
  if (idx < total) {
    const std::size_t m = idx / D;
    const std::size_t d = idx % D;
    const std::size_t src = static_cast<std::size_t>(indices[m]);
    batch_pos_out[idx] = cache_pos[src * D + d];
    if (d == 0) {
      if (batch_signs_out != nullptr) batch_signs_out[m] = cache_signs[src];
      if (batch_la_out != nullptr) batch_la_out[m] = cache_la[src];
    }
  }
}

template <typename T>
__global__ void check_array_finite_and_norm_kernel(std::size_t n,
                                                   const T* arr,
                                                   int* any_bad_out,
                                                   double* norm_sq_out) {
  const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  double sq = 0.0;
  if (i < n) {
    const double v = static_cast<double>(arr[i]);
    if (!isfinite(v)) {
      atomicExch(any_bad_out, 1);
    } else {
      sq = v * v;
    }
  }
  const double wsq = warp_sum_f64_ex(sq);
  if ((threadIdx.x & 31) == 0 && wsq > 0.0) {
    atomicAdd(norm_sq_out, wsq);
  }
}

__device__ __forceinline__ void asinh_exp_val_and_deriv_dev(double x, double& val, double& deriv) {
  if (x > 25.0) {
    val = x + 0.69314718055994530942;  // x + ln(2)
    deriv = 1.0;
  } else if (x < -30.0) {
    const double ex = exp(x);
    val = ex;
    deriv = ex;
  } else {
    const double ex = exp(x);
    const double root = hypot(1.0, ex);
    val = asinh(ex);
    deriv = ex / root;
  }
}

template <typename T>
__global__ void pretrain_ref_wf_pass1_kernel(std::size_t B,
                                             const T* s_psi,
                                             const T* la_psi,
                                             const T* s_ref,
                                             const T* la_ref,
                                             double* d_diff,
                                             int* d_fin,
                                             double* d_shift_max_bits,
                                             int* d_n_fin) {
  const std::size_t m = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (m >= B) return;
  const double sp = static_cast<double>(s_psi[m]);
  const double sr = static_cast<double>(s_ref[m]);
  const double d = static_cast<double>(la_psi[m]) - static_cast<double>(la_ref[m]);
  if (sp != 0.0 && sr != 0.0 && isfinite(d)) {
    d_fin[m] = 1;
    d_diff[m] = d;
    atomicAdd(d_n_fin, 1);
    // Atomic max on IEEE-754 double via ordered uint64 key
    unsigned long long* addr = reinterpret_cast<unsigned long long*>(d_shift_max_bits);
    unsigned long long old = *addr, assumed;
    do {
      assumed = old;
      const double cur = __longlong_as_double(static_cast<long long>(assumed));
      if (cur >= d) break;
      old = atomicCAS(addr, assumed, static_cast<unsigned long long>(__double_as_longlong(d)));
    } while (assumed != old);
  } else {
    d_fin[m] = 0;
    d_diff[m] = 0.0;
  }
}

template <typename T>
__global__ void pretrain_ref_wf_pass2_kernel(std::size_t B,
                                             const T* s_psi,
                                             const T* s_ref,
                                             const double* d_diff,
                                             const int* d_fin,
                                             const double* d_shift_ptr,
                                             double* d_u_out,
                                             double* d_u_sum,
                                             double* d_u2_sum) {
  const std::size_t m = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  double u = 0.0;
  if (m < B && d_fin[m] != 0) {
    const double sm = static_cast<double>(s_psi[m]) * static_cast<double>(s_ref[m]);
    const double z = fmin(fmax(d_diff[m] - (*d_shift_ptr), -80.0), 0.0);
    u = sm * exp(z);
    d_u_out[m] = u;
  } else if (m < B) {
    d_u_out[m] = 0.0;
  }
  const double wu = warp_sum_f64_ex(u);
  const double wu2 = warp_sum_f64_ex(u * u);
  if ((threadIdx.x & 31) == 0) {
    if (wu != 0.0) atomicAdd(d_u_sum, wu);
    if (wu2 != 0.0) atomicAdd(d_u2_sum, wu2);
  }
}

template <typename T>
__global__ void pretrain_ref_wf_pass3_kernel(std::size_t B,
                                             double log_c,
                                             const T* s_psi,
                                             const T* s_ref,
                                             const double* d_diff,
                                             const int* d_fin,
                                             const int* d_n_fin,
                                             const double* d_shift_ptr,
                                             const double* d_u,
                                             const double* d_u_sum,
                                             const double* d_u2_sum,
                                             T* d_dl_dla_out,
                                             double* d_asinh_loss_sum,
                                             double* d_grad_log_c_sum) {
  const std::size_t m = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const double inv_b = 1.0 / static_cast<double>(B);
  const double u_mean = (*d_u_sum) * inv_b;
  const double u2_mean = (*d_u2_sum) * inv_b;
  const double denom_cs = u2_mean + 1.0e-30;
  const double inv_nfin = 1.0 / static_cast<double>(max(*d_n_fin, 1));
  constexpr double kAsinh1 = 0.88137358701954302523;  // asinh(1.0)

  double loc_loss = 0.0;
  double loc_gc = 0.0;

  if (m < B) {
    if (d_fin[m] == 0) {
      d_dl_dla_out[m] = T(0);
    } else {
      const double sm = static_cast<double>(s_psi[m]) * static_cast<double>(s_ref[m]);
      double ae_val = 0.0, ae_der = 0.0;
      asinh_exp_val_and_deriv_dev(d_diff[m] - log_c, ae_val, ae_der);
      const double ay = sm * ae_val;
      const double resid = ay - kAsinh1;
      loc_loss = inv_nfin * resid * resid;
      const double g_asinh = 2.0 * inv_nfin * resid * sm * ae_der;

      double g_fid = 0.0;
      const double z = d_diff[m] - (*d_shift_ptr);
      if (z > -80.0 && z < 0.0) {
        const double dloss_du =
            -(u_mean / (static_cast<double>(B) * denom_cs * denom_cs)) *
            (denom_cs - u_mean * d_u[m]);
        g_fid = dloss_du * d_u[m];
      }
      d_dl_dla_out[m] = static_cast<T>(g_asinh + g_fid);
      loc_gc = -g_asinh;
    }
  }

  const double wl = warp_sum_f64_ex(loc_loss);
  const double wgc = warp_sum_f64_ex(loc_gc);
  if ((threadIdx.x & 31) == 0) {
    if (wl != 0.0) atomicAdd(d_asinh_loss_sum, wl);
    if (wgc != 0.0) atomicAdd(d_grad_log_c_sum, wgc);
  }
}

}  // namespace

template <typename T>
void clamp_jastrow_params_cuda(CudaContext& ctx, GpuWavefunction<T>& wf, double min_alpha) {
  if (wf.num_params() == 0) return;
  const T mv = static_cast<T>(min_alpha);
  for (const auto& blk : wf.param_blocks()) {
    if (blk.name.find("jastrow") != std::string::npos && blk.size > 0) {
      const unsigned int blocks = static_cast<unsigned int>((blk.size + kThreads - 1) / kThreads);
      clamp_min_range_kernel<T><<<blocks, kThreads, 0, ctx.stream()>>>(
          wf.d_params(), blk.offset, blk.size, mv);
    }
  }
}

template <typename T>
double pretrain_orbitals_from_ref_cuda(CudaContext& ctx,
                                       GpuWavefunction<T>& wf,
                                       const GpuRefWavefunction<T>& ref_wf,
                                       const GpuAnchorCache<T>& target_cache,
                                       std::uint64_t seed,
                                       int iterations,
                                       std::size_t batch_size,
                                       double learning_rate,
                                       double max_grad_norm) {
  const std::size_t n_c = target_cache.n_cache;
  const std::size_t P = wf.num_params();
  if (n_c == 0 || iterations <= 0 || P == 0) return 0.0;

  clamp_jastrow_params_cuda(ctx, wf, 1.0e-2);

  const std::size_t bsz = std::min(std::max<std::size_t>(1, batch_size), n_c);
  const std::size_t D = wf.system().coord_dim();
  const std::size_t na = wf.system().n_alpha();
  const std::size_t nb = wf.system().n_beta();
  const std::size_t ns = std::max<std::size_t>(1, wf.num_states());

  DeviceBuffer<int> d_idx(bsz);
  DeviceBuffer<T> d_R_b(bsz * D);
  DeviceBuffer<T> d_ta(na > 0 ? bsz * ns * na * na : 0, true, ctx.stream());
  DeviceBuffer<T> d_tb(nb > 0 ? bsz * ns * nb * nb : 0, true, ctx.stream());
  DeviceBuffer<T> d_ta1(na > 0 ? bsz * na * na : 0);
  DeviceBuffer<T> d_tb1(nb > 0 ? bsz * nb * nb : 0);
  DeviceBuffer<T> d_grad(P, true, ctx.stream());
  DeviceBuffer<T> d_backup(P);

  FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_backup.data(), wf.d_params(), P * sizeof(T),
                                      cudaMemcpyDeviceToDevice, ctx.stream()));

  ferminet::opt::AdamConfig acfg;
  acfg.lr = {learning_rate, 0.0, 1.0};
  acfg.b1 = 0.9;
  acfg.b2 = 0.999;
  acfg.eps = 1.0e-8;
  opt::GpuAdamOptimizer<T> adam(acfg, P, max_grad_norm);
  adam.init(ctx, P);

  core::PCG64 rng(seed, 0x51A6E1AULL);
  std::vector<int> h_idx(bsz);
  double last_mse = 0.0;

  for (int it = 0; it < iterations; ++it) {
    for (std::size_t m = 0; m < bsz; ++m) {
      h_idx[m] = static_cast<int>(rng.bounded_u64(n_c));
    }
    d_idx.upload(h_idx.data(), bsz, ctx.stream());

    const unsigned int g_blocks = static_cast<unsigned int>((bsz * D + kThreads - 1) / kThreads);
    gather_cache_minibatch_kernel<T><<<g_blocks, kThreads, 0, ctx.stream()>>>(
        bsz, D, d_idx.data(), target_cache.d_positions.data(), nullptr, nullptr,
        d_R_b.data(), nullptr, nullptr);

    T* ta_dom = (na > 0) ? ((ns == 1) ? d_ta.data() : d_ta1.data()) : nullptr;
    T* tb_dom = (nb > 0) ? ((ns == 1) ? d_tb.data() : d_tb1.data()) : nullptr;
    ref_wf.eval_dominant_det_orbitals_batch(ctx, bsz, d_R_b.data(), ta_dom, tb_dom);

    if (ns > 1) {
      for (std::size_t s = 0; s < ns; ++s) {
        if (na > 0) {
          FERMINET_CUDA_CHECK(cudaMemcpy2DAsync(
              d_ta.data() + s * na * na, ns * na * na * sizeof(T),
              d_ta1.data(), na * na * sizeof(T), na * na * sizeof(T), bsz,
              cudaMemcpyDeviceToDevice, ctx.stream()));
        }
        if (nb > 0) {
          FERMINET_CUDA_CHECK(cudaMemcpy2DAsync(
              d_tb.data() + s * nb * nb, ns * nb * nb * sizeof(T),
              d_tb1.data(), nb * nb * sizeof(T), nb * nb * sizeof(T), bsz,
              cudaMemcpyDeviceToDevice, ctx.stream()));
        }
      }
    }

    const double mse = wf.eval_orbitals_mse_grad_batch(
        ctx, bsz, d_R_b.data(), na > 0 ? d_ta.data() : nullptr,
        nb > 0 ? d_tb.data() : nullptr, d_grad.data());

    DeviceArenaScope scope(ctx.arena());
    int* d_bad = ctx.arena().alloc_zero<int>(1, ctx.stream());
    double* d_nsq = ctx.arena().alloc_zero<double>(1, ctx.stream());
    const unsigned int p_blocks = static_cast<unsigned int>((P + kThreads - 1) / kThreads);
    check_array_finite_and_norm_kernel<T><<<p_blocks, kThreads, 0, ctx.stream()>>>(
        P, d_grad.data(), d_bad, d_nsq);

    int h_bad = 0;
    FERMINET_CUDA_CHECK(cudaMemcpyAsync(&h_bad, d_bad, sizeof(int), cudaMemcpyDeviceToHost, ctx.stream()));
    ctx.synchronize();

    if (!std::isfinite(mse) || h_bad != 0) {
      FERMINET_CUDA_CHECK(cudaMemcpyAsync(wf.d_params(), d_backup.data(), P * sizeof(T),
                                          cudaMemcpyDeviceToDevice, ctx.stream()));
      ctx.synchronize();
      continue;
    }

    FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_backup.data(), wf.d_params(), P * sizeof(T),
                                        cudaMemcpyDeviceToDevice, ctx.stream()));
    adam.step(ctx, wf.d_params(), d_grad.data(), P, mse, 0.0);
    clamp_jastrow_params_cuda(ctx, wf, 1.0e-2);
    last_mse = mse;
  }
  ctx.synchronize();
  return last_mse;
}

template <typename T>
double pretrain_to_reference_wf_cuda(CudaContext& ctx,
                                     GpuWavefunction<T>& wf,
                                     const GpuAnchorCache<T>& target_cache,
                                     std::uint64_t seed,
                                     int iterations,
                                     std::size_t batch_size,
                                     double learning_rate,
                                     double max_grad_norm) {
  const std::size_t n_c = target_cache.n_cache;
  const std::size_t P = wf.num_params();
  if (n_c == 0) return 0.0;

  clamp_jastrow_params_cuda(ctx, wf, 1.0e-2);

  const std::size_t bsz = std::min(std::max<std::size_t>(1, batch_size), n_c);
  const std::size_t D = wf.system().coord_dim();

  // Initialize `log_c = median(ln|psi| - ln|Phi|)` on initial subset
  const std::size_t n_init = std::min<std::size_t>(bsz, n_c);
  double log_c = 0.0;
  {
    DeviceArenaScope scope(ctx.arena());
    T* d_s_init = ctx.arena().alloc<T>(n_init);
    T* d_la_init = ctx.arena().alloc<T>(n_init);
    wf.eval_log_psi_batch(ctx, n_init, target_cache.d_positions.data(), d_s_init, d_la_init);
    std::vector<T> h_la_psi(n_init), h_la_ref(n_init);
    FERMINET_CUDA_CHECK(cudaMemcpyAsync(h_la_psi.data(), d_la_init, n_init * sizeof(T),
                                        cudaMemcpyDeviceToHost, ctx.stream()));
    FERMINET_CUDA_CHECK(cudaMemcpyAsync(h_la_ref.data(), target_cache.d_log_abs_phi.data(),
                                        n_init * sizeof(T), cudaMemcpyDeviceToHost, ctx.stream()));
    ctx.synchronize();
    std::vector<double> diffs;
    diffs.reserve(n_init);
    for (std::size_t i = 0; i < n_init; ++i) {
      const double d = static_cast<double>(h_la_psi[i]) - static_cast<double>(h_la_ref[i]);
      if (std::isfinite(d)) diffs.push_back(d);
    }
    if (!diffs.empty()) log_c = vmc::exact_quantile(std::move(diffs), 0.5);
  }

  if (iterations <= 0 || P == 0) return 0.0;

  DeviceBuffer<int> d_idx(bsz);
  DeviceBuffer<T> d_R_b(bsz * D);
  DeviceBuffer<T> d_s_ref(bsz);
  DeviceBuffer<T> d_la_ref(bsz);
  DeviceBuffer<T> d_s_psi(bsz);
  DeviceBuffer<T> d_la_psi(bsz);
  DeviceBuffer<T> d_w_b(bsz);
  DeviceBuffer<T> d_grad(P, true, ctx.stream());
  DeviceBuffer<T> d_backup(P);

  FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_backup.data(), wf.d_params(), P * sizeof(T),
                                      cudaMemcpyDeviceToDevice, ctx.stream()));

  ferminet::opt::AdamConfig acfg;
  acfg.lr = {learning_rate, 0.0, 1.0};
  acfg.b1 = 0.9;
  acfg.b2 = 0.999;
  acfg.eps = 1.0e-8;
  opt::GpuAdamOptimizer<T> adam(acfg, P, max_grad_norm);
  adam.init(ctx, P);

  double c_m = 0.0, c_v = 0.0, c_b1_pow = 1.0, c_b2_pow = 1.0;
  core::PCG64 rng(seed, 0x51A6E1BULL);
  std::vector<int> h_idx(bsz);
  double last_fid = 0.0;

  for (int it = 0; it < iterations; ++it) {
    if (bsz < n_c) {
      for (std::size_t m = 0; m < bsz; ++m) h_idx[m] = static_cast<int>(rng.bounded_u64(n_c));
    } else {
      std::iota(h_idx.begin(), h_idx.end(), 0);
    }
    d_idx.upload(h_idx.data(), bsz, ctx.stream());

    const unsigned int g_blocks = static_cast<unsigned int>((bsz * D + kThreads - 1) / kThreads);
    gather_cache_minibatch_kernel<T><<<g_blocks, kThreads, 0, ctx.stream()>>>(
        bsz, D, d_idx.data(), target_cache.d_positions.data(), target_cache.d_signs.data(),
        target_cache.d_log_abs_phi.data(), d_R_b.data(), d_s_ref.data(), d_la_ref.data());

    wf.eval_log_psi_batch(ctx, bsz, d_R_b.data(), d_s_psi.data(), d_la_psi.data());

    DeviceArenaScope scope(ctx.arena());
    double* d_diff = ctx.arena().alloc<double>(bsz);
    double* d_u = ctx.arena().alloc<double>(bsz);
    int* d_fin = ctx.arena().alloc<int>(bsz);
    int* d_n_fin = ctx.arena().alloc_zero<int>(1, ctx.stream());
    // `[shift, u_sum, u2_sum, asinh_loss, grad_log_c, grad_norm_sq]`
    double* d_sc = ctx.arena().alloc_zero<double>(6, ctx.stream());
    const double init_shift = -1.0e30;
    FERMINET_CUDA_CHECK(
        cudaMemcpyAsync(d_sc + 0, &init_shift, sizeof(double), cudaMemcpyHostToDevice, ctx.stream()));

    const unsigned int b_blocks = static_cast<unsigned int>((bsz + kThreads - 1) / kThreads);
    pretrain_ref_wf_pass1_kernel<T><<<b_blocks, kThreads, 0, ctx.stream()>>>(
        bsz, d_s_psi.data(), d_la_psi.data(), d_s_ref.data(), d_la_ref.data(),
        d_diff, d_fin, d_sc + 0, d_n_fin);

    pretrain_ref_wf_pass2_kernel<T><<<b_blocks, kThreads, 0, ctx.stream()>>>(
        bsz, d_s_psi.data(), d_s_ref.data(), d_diff, d_fin, d_sc + 0, d_u, d_sc + 1, d_sc + 2);

    pretrain_ref_wf_pass3_kernel<T><<<b_blocks, kThreads, 0, ctx.stream()>>>(
        bsz, log_c, d_s_psi.data(), d_s_ref.data(), d_diff, d_fin, d_n_fin,
        d_sc + 0, d_u, d_sc + 1, d_sc + 2, d_w_b.data(), d_sc + 3, d_sc + 4);

    wf.eval_param_grad_batch(ctx, bsz, d_R_b.data(), d_w_b.data(), d_grad.data());

    int* d_bad = ctx.arena().alloc_zero<int>(1, ctx.stream());
    const unsigned int p_blocks = static_cast<unsigned int>((P + kThreads - 1) / kThreads);
    check_array_finite_and_norm_kernel<T><<<p_blocks, kThreads, 0, ctx.stream()>>>(
        P, d_grad.data(), d_bad, d_sc + 5);

    double h_sc[6] = {0.0};
    int h_bad = 0;
    FERMINET_CUDA_CHECK(
        cudaMemcpyAsync(h_sc, d_sc, 6 * sizeof(double), cudaMemcpyDeviceToHost, ctx.stream()));
    FERMINET_CUDA_CHECK(
        cudaMemcpyAsync(&h_bad, d_bad, sizeof(int), cudaMemcpyDeviceToHost, ctx.stream()));
    ctx.synchronize();

    const double u_mean = h_sc[1] / static_cast<double>(bsz);
    const double u2_mean = h_sc[2] / static_cast<double>(bsz);
    const double step_fid = (u_mean * u_mean) / (u2_mean + 1.0e-30);
    const double total_loss = h_sc[3] + 0.5 * (1.0 - step_fid);
    double grad_log_c = h_sc[4];

    if (h_bad != 0 || !std::isfinite(step_fid) || !std::isfinite(total_loss) ||
        !std::isfinite(grad_log_c)) {
      FERMINET_CUDA_CHECK(cudaMemcpyAsync(wf.d_params(), d_backup.data(), P * sizeof(T),
                                          cudaMemcpyDeviceToDevice, ctx.stream()));
      ctx.synchronize();
      continue;
    }

    FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_backup.data(), wf.d_params(), P * sizeof(T),
                                        cudaMemcpyDeviceToDevice, ctx.stream()));
    adam.step(ctx, wf.d_params(), d_grad.data(), P, total_loss, 0.0);
    clamp_jastrow_params_cuda(ctx, wf, 1.0e-2);

    if (max_grad_norm > 0.0 && std::abs(grad_log_c) > max_grad_norm) {
      grad_log_c = std::copysign(max_grad_norm, grad_log_c);
    }
    c_b1_pow *= 0.9;
    c_b2_pow *= 0.999;
    c_m = 0.9 * c_m + 0.1 * grad_log_c;
    c_v = 0.999 * c_v + 0.001 * grad_log_c * grad_log_c;
    const double mh = c_m / (1.0 - c_b1_pow);
    const double vh = c_v / (1.0 - c_b2_pow);
    log_c -= learning_rate * mh / (std::sqrt(vh) + 1.0e-8);
    last_fid = step_fid;
  }
  ctx.synchronize();
  return last_fid;
}

// =============================================================================
// 3. `GpuSymmetryProjectedWavefunction<T>`, `<S^2>` & Rydberg Extent on GPU
// =============================================================================

namespace {

template <typename T>
__global__ void transform_positions_batch_kernel(std::size_t B,
                                                 int ne,
                                                 std::size_t n_ops,
                                                 const T* R_in,
                                                 const double* mats_9g,
                                                 const double* origs_3g,
                                                 bool shared_origin,
                                                 T* R_rot_out) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t total_e = n_ops * B * static_cast<std::size_t>(ne);
  if (idx >= total_e) return;

  const int e = static_cast<int>(idx % static_cast<std::size_t>(ne));
  const std::size_t wb = idx / static_cast<std::size_t>(ne);
  const std::size_t b = wb % B;
  const std::size_t g = wb / B;

  const double* M = mats_9g + 9ULL * g;
  const double* orig = shared_origin ? origs_3g : (origs_3g + 3ULL * g);
  const T* r_src = R_in + (b * static_cast<std::size_t>(ne) + static_cast<std::size_t>(e)) * 3ULL;
  T* r_dst = R_rot_out + idx * 3ULL;

  const double dx = static_cast<double>(r_src[0]) - orig[0];
  const double dy = static_cast<double>(r_src[1]) - orig[1];
  const double dz = static_cast<double>(r_src[2]) - orig[2];

  r_dst[0] = static_cast<T>(orig[0] + M[0] * dx + M[1] * dy + M[2] * dz);
  r_dst[1] = static_cast<T>(orig[1] + M[3] * dx + M[4] * dy + M[5] * dz);
  r_dst[2] = static_cast<T>(orig[2] + M[6] * dx + M[7] * dy + M[8] * dz);
}

template <typename T>
__global__ void transform_metric_chol_batch_kernel(std::size_t B,
                                                   int ne,
                                                   std::size_t n_ops,
                                                   const T* chol_in,
                                                   const double* mats_9g,
                                                   T* chol_out) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t total_e = n_ops * B * static_cast<std::size_t>(ne);
  if (idx >= total_e) return;

  const int e = static_cast<int>(idx % static_cast<std::size_t>(ne));
  const std::size_t wb = idx / static_cast<std::size_t>(ne);
  const std::size_t b = wb % B;
  const std::size_t g = wb / B;

  const double* M = mats_9g + 9ULL * g;
  const T* Le = chol_in + (b * static_cast<std::size_t>(ne) + static_cast<std::size_t>(e)) * 9ULL;
  T* Lpe = chol_out + idx * 9ULL;

  for (int r = 0; r < 3; ++r) {
    for (int c = 0; c < 3; ++c) {
      const double v = M[3 * r + 0] * static_cast<double>(Le[0 + c]) +
                       M[3 * r + 1] * static_cast<double>(Le[3 + c]) +
                       M[3 * r + 2] * static_cast<double>(Le[6 + c]);
      Lpe[3 * r + c] = static_cast<T>(v);
    }
  }
}

template <typename T>
__global__ void symm_proj_combine_primal_and_vjp_weights_kernel(std::size_t B,
                                                                std::size_t n_terms,
                                                                const double* coeffs_m,
                                                                const T* all_s,
                                                                const T* all_la,
                                                                const T* upstream_w,
                                                                T* sign_out,
                                                                T* log_abs_out,
                                                                T* term_weights_out) {
  const std::size_t b = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (b >= B) return;

  double shift = -1.0e30;
  bool any_valid = false;
  for (std::size_t m = 0; m < n_terms; ++m) {
    const double cm = coeffs_m[m];
    const double sm = static_cast<double>(all_s[m * B + b]);
    const double lm = static_cast<double>(all_la[m * B + b]);
    if (cm != 0.0 && sm != 0.0 && isfinite(lm)) {
      shift = any_valid ? fmax(shift, lm) : lm;
      any_valid = true;
    }
  }

  if (!any_valid) {
    if (sign_out != nullptr) sign_out[b] = T(1);
    if (log_abs_out != nullptr) log_abs_out[b] = static_cast<T>(-INFINITY);
    if (term_weights_out != nullptr) {
      for (std::size_t m = 0; m < n_terms; ++m) term_weights_out[m * B + b] = T(0);
    }
    return;
  }

  double w_sum = 0.0;
  for (std::size_t m = 0; m < n_terms; ++m) {
    const double cm = coeffs_m[m];
    const double sm = static_cast<double>(all_s[m * B + b]);
    const double lm = static_cast<double>(all_la[m * B + b]);
    if (cm != 0.0 && sm != 0.0 && isfinite(lm)) {
      w_sum += cm * sm * exp(lm - shift);
    }
  }

  const double abs_sum = fabs(w_sum);
  if (sign_out != nullptr) sign_out[b] = (w_sum < 0.0) ? T(-1) : T(1);
  if (log_abs_out != nullptr) {
    log_abs_out[b] = (abs_sum > 0.0) ? static_cast<T>(shift + log(abs_sum)) : static_cast<T>(-INFINITY);
  }

  if (term_weights_out != nullptr) {
    const double up = (upstream_w != nullptr) ? static_cast<double>(upstream_w[b]) : 1.0;
    for (std::size_t m = 0; m < n_terms; ++m) {
      double alpha_m = 0.0;
      if (abs_sum > 0.0) {
        const double cm = coeffs_m[m];
        const double sm = static_cast<double>(all_s[m * B + b]);
        const double lm = static_cast<double>(all_la[m * B + b]);
        if (cm != 0.0 && sm != 0.0 && isfinite(lm)) {
          alpha_m = (cm * sm * exp(lm - shift)) / w_sum;
        }
      }
      term_weights_out[m * B + b] = static_cast<T>(up * alpha_m);
    }
  }
}

template <typename T>
__global__ void symm_proj_combine_jet_kernel(std::size_t B,
                                             int ne,
                                             std::size_t n_terms,
                                             bool has_metric_chol,
                                             const double* mats_9m,
                                             const double* coeffs_m,
                                             const T* all_s,
                                             const T* all_la,
                                             const T* all_grad,
                                             const T* all_lap,
                                             T* sign_out,
                                             T* log_abs_out,
                                             T* grad_out,
                                             T* lap_out) {
  const std::size_t b = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (b >= B) return;
  const int D = 3 * ne;

  double shift = -1.0e30;
  bool any_valid = false;
  for (std::size_t m = 0; m < n_terms; ++m) {
    const double cm = coeffs_m[m];
    const double sm = static_cast<double>(all_s[m * B + b]);
    const double lm = static_cast<double>(all_la[m * B + b]);
    if (cm != 0.0 && sm != 0.0 && isfinite(lm)) {
      shift = any_valid ? fmax(shift, lm) : lm;
      any_valid = true;
    }
  }

  if (!any_valid) {
    if (sign_out != nullptr) sign_out[b] = T(1);
    if (log_abs_out != nullptr) log_abs_out[b] = static_cast<T>(-INFINITY);
    if (grad_out != nullptr) {
      for (int d = 0; d < D; ++d) grad_out[b * static_cast<std::size_t>(D) + d] = T(0);
    }
    if (lap_out != nullptr) lap_out[b] = T(0);
    return;
  }

  double w_sum = 0.0;
  for (std::size_t m = 0; m < n_terms; ++m) {
    const double cm = coeffs_m[m];
    const double sm = static_cast<double>(all_s[m * B + b]);
    const double lm = static_cast<double>(all_la[m * B + b]);
    if (cm != 0.0 && sm != 0.0 && isfinite(lm)) {
      w_sum += cm * sm * exp(lm - shift);
    }
  }

  const double abs_sum = fabs(w_sum);
  if (sign_out != nullptr) sign_out[b] = (w_sum < 0.0) ? T(-1) : T(1);
  if (log_abs_out != nullptr) {
    log_abs_out[b] = (abs_sum > 0.0) ? static_cast<T>(shift + log(abs_sum)) : static_cast<T>(-INFINITY);
  }
  if (!(abs_sum > 0.0)) {
    if (grad_out != nullptr) {
      for (int d = 0; d < D; ++d) grad_out[b * static_cast<std::size_t>(D) + d] = T(0);
    }
    if (lap_out != nullptr) lap_out[b] = T(0);
    return;
  }

  // Compute `gbar_d = sum_m alpha_m * g_{m, d}` on the fly per coordinate `d`
  double lap_acc = 0.0;
  for (std::size_t m = 0; m < n_terms; ++m) {
    const double cm = coeffs_m[m];
    const double sm = static_cast<double>(all_s[m * B + b]);
    const double lm = static_cast<double>(all_la[m * B + b]);
    if (cm != 0.0 && sm != 0.0 && isfinite(lm)) {
      const double alpha_m = (cm * sm * exp(lm - shift)) / w_sum;
      lap_acc += alpha_m * static_cast<double>(all_lap[m * B + b]);
    }
  }

  for (int e = 0; e < ne; ++e) {
    double gbar[3] = {0.0, 0.0, 0.0};
    for (std::size_t m = 0; m < n_terms; ++m) {
      const double cm = coeffs_m[m];
      const double sm = static_cast<double>(all_s[m * B + b]);
      const double lm = static_cast<double>(all_la[m * B + b]);
      if (!(cm != 0.0 && sm != 0.0 && isfinite(lm))) continue;
      const double alpha_m = (cm * sm * exp(lm - shift)) / w_sum;
      const T* gr = all_grad + (m * B + b) * static_cast<std::size_t>(D) + 3 * e;
      const double gx = static_cast<double>(gr[0]);
      const double gy = static_cast<double>(gr[1]);
      const double gz = static_cast<double>(gr[2]);
      if (!has_metric_chol) {
        const double* M = mats_9m + 9ULL * m;
        gbar[0] += alpha_m * (M[0] * gx + M[3] * gy + M[6] * gz);
        gbar[1] += alpha_m * (M[1] * gx + M[4] * gy + M[7] * gz);
        gbar[2] += alpha_m * (M[2] * gx + M[5] * gy + M[8] * gz);
      } else {
        gbar[0] += alpha_m * gx;
        gbar[1] += alpha_m * gy;
        gbar[2] += alpha_m * gz;
      }
    }

    if (grad_out != nullptr) {
      grad_out[b * static_cast<std::size_t>(D) + 3 * e + 0] = static_cast<T>(gbar[0]);
      grad_out[b * static_cast<std::size_t>(D) + 3 * e + 1] = static_cast<T>(gbar[1]);
      grad_out[b * static_cast<std::size_t>(D) + 3 * e + 2] = static_cast<T>(gbar[2]);
    }

    if (lap_out != nullptr) {
      for (std::size_t m = 0; m < n_terms; ++m) {
        const double cm = coeffs_m[m];
        const double sm = static_cast<double>(all_s[m * B + b]);
        const double lm = static_cast<double>(all_la[m * B + b]);
        if (!(cm != 0.0 && sm != 0.0 && isfinite(lm))) continue;
        const double alpha_m = (cm * sm * exp(lm - shift)) / w_sum;
        const T* gr = all_grad + (m * B + b) * static_cast<std::size_t>(D) + 3 * e;
        const double gx = static_cast<double>(gr[0]);
        const double gy = static_cast<double>(gr[1]);
        const double gz = static_cast<double>(gr[2]);
        double rx = gx, ry = gy, rz = gz;
        if (!has_metric_chol) {
          const double* M = mats_9m + 9ULL * m;
          rx = M[0] * gx + M[3] * gy + M[6] * gz;
          ry = M[1] * gx + M[4] * gy + M[7] * gz;
          rz = M[2] * gx + M[5] * gy + M[8] * gz;
        }
        const double dx = rx - gbar[0];
        const double dy = ry - gbar[1];
        const double dz = rz - gbar[2];
        lap_acc += alpha_m * (dx * dx + dy * dy + dz * dz);
      }
    }
  }

  if (lap_out != nullptr) lap_out[b] = static_cast<T>(lap_acc);
}

}  // namespace

template <typename T>
GpuSymmetryProjectedWavefunction<T>::GpuSymmetryProjectedWavefunction(
    std::shared_ptr<GpuWavefunction<T>> inner,
    std::vector<net::SymmetryTerm> terms,
    std::array<double, 3> origin)
    : inner_(std::move(inner)), terms_(std::move(terms)), origin_(origin) {
  if (!inner_) {
    throw std::invalid_argument("GpuSymmetryProjectedWavefunction requires non-null inner wavefunction");
  }
  if (terms_.empty()) {
    throw std::invalid_argument("GpuSymmetryProjectedWavefunction requires non-empty terms");
  }
  std::vector<double> h_mats(9 * terms_.size());
  std::vector<double> h_coeffs(terms_.size());
  for (std::size_t m = 0; m < terms_.size(); ++m) {
    std::memcpy(h_mats.data() + 9 * m, terms_[m].matrix.data(), 9 * sizeof(double));
    h_coeffs[m] = terms_[m].coeff;
  }
  d_mats_9m_.upload(h_mats.data(), h_mats.size());
  d_coeffs_m_.upload(h_coeffs.data(), h_coeffs.size());
  d_origin_3_.upload(origin_.data(), 3);
}

template <typename T>
void GpuSymmetryProjectedWavefunction<T>::eval_log_psi_batch(CudaContext& ctx,
                                                             std::size_t B,
                                                             const T* d_R,
                                                             T* d_sign,
                                                             T* d_log_abs) const {
  if (B == 0) return;
  const std::size_t nt = terms_.size();
  const int ne = static_cast<int>(system().num_electrons());
  const std::size_t D = system().coord_dim();

  DeviceArenaScope scope(ctx.arena());
  T* d_R_rot = ctx.arena().alloc<T>(nt * B * D);
  T* d_all_s = ctx.arena().alloc<T>(nt * B);
  T* d_all_la = ctx.arena().alloc<T>(nt * B);

  const std::size_t tot_e = nt * B * static_cast<std::size_t>(ne);
  transform_positions_batch_kernel<T>
      <<<static_cast<unsigned int>((tot_e + kThreads - 1) / kThreads), kThreads, 0, ctx.stream()>>>(
          B, ne, nt, d_R, d_mats_9m_.data(), d_origin_3_.data(), /*shared_origin=*/true, d_R_rot);

  inner_->eval_log_psi_batch(ctx, nt * B, d_R_rot, d_all_s, d_all_la);

  symm_proj_combine_primal_and_vjp_weights_kernel<T>
      <<<static_cast<unsigned int>((B + kThreads - 1) / kThreads), kThreads, 0, ctx.stream()>>>(
          B, nt, d_coeffs_m_.data(), d_all_s, d_all_la, nullptr, d_sign, d_log_abs, nullptr);
}

template <typename T>
void GpuSymmetryProjectedWavefunction<T>::eval_jet_batch(CudaContext& ctx,
                                                         std::size_t B,
                                                         const T* d_R,
                                                         T* d_sign,
                                                         T* d_log_abs,
                                                         T* d_grad_r,
                                                         T* d_lap_r,
                                                         const T* d_metric_chol_LT) const {
  if (B == 0) return;
  const std::size_t nt = terms_.size();
  const int ne = static_cast<int>(system().num_electrons());
  const std::size_t D = system().coord_dim();

  DeviceArenaScope scope(ctx.arena());
  T* d_R_rot = ctx.arena().alloc<T>(nt * B * D);
  T* d_chol_rot =
      (d_metric_chol_LT != nullptr) ? ctx.arena().alloc<T>(nt * B * static_cast<std::size_t>(ne) * 9ULL)
                                    : nullptr;
  T* d_all_s = ctx.arena().alloc<T>(nt * B);
  T* d_all_la = ctx.arena().alloc<T>(nt * B);
  T* d_all_g = ctx.arena().alloc<T>(nt * B * D);
  T* d_all_lap = ctx.arena().alloc<T>(nt * B);

  const std::size_t tot_e = nt * B * static_cast<std::size_t>(ne);
  const unsigned int e_blocks = static_cast<unsigned int>((tot_e + kThreads - 1) / kThreads);
  transform_positions_batch_kernel<T><<<e_blocks, kThreads, 0, ctx.stream()>>>(
      B, ne, nt, d_R, d_mats_9m_.data(), d_origin_3_.data(), /*shared_origin=*/true, d_R_rot);
  if (d_metric_chol_LT != nullptr) {
    transform_metric_chol_batch_kernel<T><<<e_blocks, kThreads, 0, ctx.stream()>>>(
        B, ne, nt, d_metric_chol_LT, d_mats_9m_.data(), d_chol_rot);
  }

  inner_->eval_jet_batch(ctx, nt * B, d_R_rot, d_all_s, d_all_la, d_all_g, d_all_lap, d_chol_rot);

  symm_proj_combine_jet_kernel<T>
      <<<static_cast<unsigned int>((B + kThreads - 1) / kThreads), kThreads, 0, ctx.stream()>>>(
          B, ne, nt, d_metric_chol_LT != nullptr, d_mats_9m_.data(), d_coeffs_m_.data(),
          d_all_s, d_all_la, d_all_g, d_all_lap, d_sign, d_log_abs, d_grad_r, d_lap_r);
}

template <typename T>
void GpuSymmetryProjectedWavefunction<T>::eval_param_grad_batch_view(
    CudaContext& ctx,
    std::size_t B,
    const T* d_R,
    const T* d_walker_weights,
    T* d_grad_params_out,
    DeviceMatrixView<T> d_spring_O_out,
    DeviceKfacStats<T>* kfac_stats,
    T* d_sign_out,
    T* d_log_abs_out) const {
  if (B == 0) return;
  const std::size_t nt = terms_.size();
  const int ne = static_cast<int>(system().num_electrons());
  const std::size_t D = system().coord_dim();
  const std::size_t P = num_params();

  DeviceArenaScope scope(ctx.arena());
  T* d_R_rot = ctx.arena().alloc<T>(nt * B * D);
  T* d_all_s = ctx.arena().alloc<T>(nt * B);
  T* d_all_la = ctx.arena().alloc<T>(nt * B);
  T* d_term_w = ctx.arena().alloc<T>(nt * B);
  T* d_unit_w = !d_spring_O_out.empty() ? ctx.arena().alloc<T>(nt * B) : nullptr;

  const std::size_t tot_e = nt * B * static_cast<std::size_t>(ne);
  transform_positions_batch_kernel<T>
      <<<static_cast<unsigned int>((tot_e + kThreads - 1) / kThreads), kThreads, 0, ctx.stream()>>>(
          B, ne, nt, d_R, d_mats_9m_.data(), d_origin_3_.data(), /*shared_origin=*/true, d_R_rot);

  inner_->eval_log_psi_batch(ctx, nt * B, d_R_rot, d_all_s, d_all_la);

  const unsigned int b_blocks = static_cast<unsigned int>((B + kThreads - 1) / kThreads);
  symm_proj_combine_primal_and_vjp_weights_kernel<T><<<b_blocks, kThreads, 0, ctx.stream()>>>(
      B, nt, d_coeffs_m_.data(), d_all_s, d_all_la, d_walker_weights,
      d_sign_out, d_log_abs_out, d_term_w);
  if (d_unit_w != nullptr) {
    symm_proj_combine_primal_and_vjp_weights_kernel<T><<<b_blocks, kThreads, 0, ctx.stream()>>>(
        B, nt, d_coeffs_m_.data(), d_all_s, d_all_la, nullptr, nullptr, nullptr, d_unit_w);
  }

  if (kfac_stats != nullptr && d_spring_O_out.empty()) {
    // Register KFAC on `m = 0` (`B` walkers), then accumulate `m = 1..nt-1` parameter gradients
    inner_->eval_param_grad_batch(ctx, B, d_R_rot, d_term_w, d_grad_params_out, nullptr, kfac_stats);
    if (d_grad_params_out != nullptr && P > 0 && nt > 1) {
      T* d_tmp_g = ctx.arena().alloc<T>(P);
      inner_->eval_param_grad_batch(ctx, (nt - 1) * B, d_R_rot + B * D, d_term_w + B, d_tmp_g,
                                    nullptr, nullptr);
      blas::axpy<T>(ctx, P, T(1), d_tmp_g, d_grad_params_out);
    }
  } else if (d_spring_O_out.empty()) {
    inner_->eval_param_grad_batch(ctx, nt * B, d_R_rot, d_term_w, d_grad_params_out, nullptr, nullptr);
  } else {
    // Populate `d_spring_O_out` (`[B, P]`) + optional `d_grad_params_out` + optional `kfac_stats`
    if (d_grad_params_out != nullptr && P > 0) {
      FERMINET_CUDA_CHECK(cudaMemsetAsync(d_grad_params_out, 0, P * sizeof(T), ctx.stream()));
    }
    for (std::size_t b = 0; b < B; ++b) {
      FERMINET_CUDA_CHECK(
          cudaMemsetAsync(d_spring_O_out.row_ptr(b), 0, P * sizeof(T), ctx.stream()));
    }
    T* d_tmp_g = (d_grad_params_out != nullptr && P > 0) ? ctx.arena().alloc<T>(P) : nullptr;
    DeviceMatrixView<T> o_tmp = make_device_arena_matrix<T>(ctx.arena(), B, P, false, ctx.stream());
    for (std::size_t m = 0; m < nt; ++m) {
      inner_->eval_param_grad_batch_view(ctx, B, d_R_rot + m * B * D, d_term_w + m * B, d_tmp_g,
                                         o_tmp, (m == 0) ? kfac_stats : nullptr);
      if (d_tmp_g != nullptr) blas::axpy<T>(ctx, P, T(1), d_tmp_g, d_grad_params_out);
      // Scale row `b` of `o_tmp` by `d_unit_w[m * B + b]` and add to `d_spring_O_out`
      std::vector<T> h_uw(B);
      FERMINET_CUDA_CHECK(cudaMemcpyAsync(h_uw.data(), d_unit_w + m * B, B * sizeof(T),
                                          cudaMemcpyDeviceToHost, ctx.stream()));
      ctx.synchronize();
      for (std::size_t b = 0; b < B; ++b) {
        if (h_uw[b] != T(0)) {
          blas::axpy<T>(ctx, P, h_uw[b], o_tmp.row_ptr(b), d_spring_O_out.row_ptr(b));
        }
      }
    }
  }
}

namespace {

template <typename T>
__global__ void build_s2_swap_batch_kernel(std::size_t B,
                                           int ne,
                                           int n_up,
                                           std::size_t pair_offset,
                                           std::size_t pair_count,
                                           const T* R_in,
                                           T* R_swap_out) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int D = 3 * ne;
  const std::size_t total = pair_count * B * static_cast<std::size_t>(D);
  if (idx >= total) return;

  const int d = static_cast<int>(idx % static_cast<std::size_t>(D));
  const std::size_t wb = idx / static_cast<std::size_t>(D);
  const std::size_t b = wb % B;
  const std::size_t p_local = wb / B;
  const std::size_t p_glob = pair_offset + p_local;

  const int n_dn = ne - n_up;
  const int ia = static_cast<int>(p_glob / static_cast<std::size_t>(n_dn));
  const int ib = n_up + static_cast<int>(p_glob % static_cast<std::size_t>(n_dn));

  const int e = d / 3;
  const int k = d % 3;
  int src_e = e;
  if (e == ia) src_e = ib;
  else if (e == ib) src_e = ia;

  R_swap_out[idx] = R_in[(b * static_cast<std::size_t>(ne) + static_cast<std::size_t>(src_e)) * 3ULL + k];
}

template <typename T>
__global__ void accum_s2_pair_ratios_kernel(std::size_t B,
                                            std::size_t pair_count,
                                            double clip,
                                            const T* denom_s,
                                            const T* denom_la,
                                            const T* num_s,
                                            const T* num_la,
                                            double* s2_acc_inout) {
  const std::size_t b = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (b >= B) return;

  const double sd = static_cast<double>(denom_s[b]);
  const double ld = static_cast<double>(denom_la[b]);
  if (sd == 0.0 || !isfinite(ld)) return;

  double sub = 0.0;
  for (std::size_t p = 0; p < pair_count; ++p) {
    const double sn = static_cast<double>(num_s[p * B + b]);
    const double ln = static_cast<double>(num_la[p * B + b]);
    if (sn != 0.0 && isfinite(ln)) {
      double dlog = ln - ld;
      if (clip > 0.0) dlog = fmin(fmax(dlog, -clip), clip);
      sub += (sn * sd) * exp(dlog);
    }
  }
  s2_acc_inout[b] -= sub;
}

template <typename T>
__global__ void reduce_s2_and_write_kernel(std::size_t B,
                                           const double* s2_f64,
                                           T* s2_out,
                                           double* sum_out) {
  const std::size_t b = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  double v = 0.0;
  if (b < B) {
    v = s2_f64[b];
    if (s2_out != nullptr) s2_out[b] = static_cast<T>(v);
  }
  const double w = warp_sum_f64_ex(v);
  if ((threadIdx.x & 31) == 0 && w != 0.0) {
    atomicAdd(sum_out, w);
  }
}

template <typename T>
__global__ void rydberg_walker_extent_kernel(std::size_t B,
                                             int ne,
                                             double ox,
                                             double oy,
                                             double oz,
                                             const T* R_in,
                                             double* sum_r2_out,
                                             double* r_max_out) {
  const std::size_t b = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (b >= B) return;

  double sr2 = 0.0;
  double rmx = 0.0;
  const T* row = R_in + b * static_cast<std::size_t>(3 * ne);
  for (int i = 0; i < ne; ++i) {
    const double dx = static_cast<double>(row[3 * i + 0]) - ox;
    const double dy = static_cast<double>(row[3 * i + 1]) - oy;
    const double dz = static_cast<double>(row[3 * i + 2]) - oz;
    const double r2 = dx * dx + dy * dy + dz * dz;
    sr2 += r2;
    const double r = sqrt(r2);
    if (r > rmx) rmx = r;
  }
  sum_r2_out[b] = sr2;
  r_max_out[b] = rmx;
}

}  // namespace

template <typename T>
double eval_s2_local_batch_cuda(CudaContext& ctx,
                                const SystemSpec& sys,
                                const GpuLogPsiBatchFn<T>& log_psi_fn,
                                std::size_t B,
                                const T* d_R_b_x_d,
                                const T* d_denom_sign,
                                const T* d_denom_log_abs,
                                T* d_s2_local_out,
                                double log_ratio_clip) {
  if (B == 0) return 0.0;
  const int n_up = sys.nspins[0];
  const int n_dn = sys.nspins[1];
  const int ne = n_up + n_dn;
  if (ne <= 0) return 0.0;

  const double na = static_cast<double>(std::max(n_up, n_dn));
  const double nb = static_cast<double>(std::min(n_up, n_dn));
  const double ms = 0.5 * (na - nb);
  const double s2_diag = (ne == 1) ? 0.75 : (ms * (ms + 1.0) + nb);

  DeviceArenaScope scope(ctx.arena());
  double* d_s2_f64 = ctx.arena().alloc<double>(B);
  std::vector<double> h_init(B, s2_diag);
  FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_s2_f64, h_init.data(), B * sizeof(double),
                                      cudaMemcpyHostToDevice, ctx.stream()));

  if (n_up > 0 && n_dn > 0) {
    const T* den_s = d_denom_sign;
    const T* den_la = d_denom_log_abs;
    if (den_s == nullptr || den_la == nullptr) {
      T* tmp_s = ctx.arena().alloc<T>(B);
      T* tmp_la = ctx.arena().alloc<T>(B);
      log_psi_fn(ctx, B, d_R_b_x_d, tmp_s, tmp_la);
      den_s = tmp_s;
      den_la = tmp_la;
    }

    const std::size_t n_pairs = static_cast<std::size_t>(n_up) * static_cast<std::size_t>(n_dn);
    const std::size_t p_chunk =
        std::max<std::size_t>(1, std::min<std::size_t>(n_pairs, 32768 / B));
    const std::size_t D = static_cast<std::size_t>(3 * ne);
    T* d_R_swap = ctx.arena().alloc<T>(p_chunk * B * D);
    T* d_num_s = ctx.arena().alloc<T>(p_chunk * B);
    T* d_num_la = ctx.arena().alloc<T>(p_chunk * B);

    for (std::size_t p0 = 0; p0 < n_pairs; p0 += p_chunk) {
      const std::size_t pc = std::min(p_chunk, n_pairs - p0);
      const std::size_t tot = pc * B * D;
      build_s2_swap_batch_kernel<T>
          <<<static_cast<unsigned int>((tot + kThreads - 1) / kThreads), kThreads, 0, ctx.stream()>>>(
              B, ne, n_up, p0, pc, d_R_b_x_d, d_R_swap);

      log_psi_fn(ctx, pc * B, d_R_swap, d_num_s, d_num_la);

      accum_s2_pair_ratios_kernel<T>
          <<<static_cast<unsigned int>((B + kThreads - 1) / kThreads), kThreads, 0, ctx.stream()>>>(
              B, pc, log_ratio_clip, den_s, den_la, d_num_s, d_num_la, d_s2_f64);
    }
  }

  double* d_sum = ctx.arena().alloc_zero<double>(1, ctx.stream());
  reduce_s2_and_write_kernel<T>
      <<<static_cast<unsigned int>((B + kThreads - 1) / kThreads), kThreads, 0, ctx.stream()>>>(
          B, d_s2_f64, d_s2_local_out, d_sum);

  double h_sum = 0.0;
  FERMINET_CUDA_CHECK(cudaMemcpyAsync(&h_sum, d_sum, sizeof(double), cudaMemcpyDeviceToHost, ctx.stream()));
  ctx.synchronize();
  return h_sum / static_cast<double>(B);
}

template <typename T>
vmc::RydbergExtentStats eval_rydberg_extent_stats_cuda(CudaContext& ctx,
                                                       const SystemSpec& sys,
                                                       std::size_t B,
                                                       const T* d_R_b_x_d) {
  vmc::RydbergExtentStats st{};
  if (B == 0 || sys.num_electrons() == 0) return st;

  const auto orig = vmc::nuclear_center_of_charge(sys);
  DeviceArenaScope scope(ctx.arena());
  double* d_sr2 = ctx.arena().alloc<double>(B);
  double* d_rmx = ctx.arena().alloc<double>(B);

  rydberg_walker_extent_kernel<T>
      <<<static_cast<unsigned int>((B + kThreads - 1) / kThreads), kThreads, 0, ctx.stream()>>>(
          B, static_cast<int>(sys.num_electrons()), orig[0], orig[1], orig[2],
          d_R_b_x_d, d_sr2, d_rmx);

  std::vector<double> h_sr2(B), h_rmx(B);
  FERMINET_CUDA_CHECK(
      cudaMemcpyAsync(h_sr2.data(), d_sr2, B * sizeof(double), cudaMemcpyDeviceToHost, ctx.stream()));
  FERMINET_CUDA_CHECK(
      cudaMemcpyAsync(h_rmx.data(), d_rmx, B * sizeof(double), cudaMemcpyDeviceToHost, ctx.stream()));
  ctx.synchronize();

  double s_sr2 = 0.0, s_rmx = 0.0;
  for (std::size_t b = 0; b < B; ++b) {
    s_sr2 += h_sr2[b];
    s_rmx += h_rmx[b];
  }
  st.mean_sum_r2 = s_sr2 / static_cast<double>(B);
  st.mean_r_max = s_rmx / static_cast<double>(B);
  st.p95_r_max = vmc::exact_quantile(h_rmx, 0.95);

  const int n_blk = static_cast<int>(std::min<std::size_t>(32, B));
  if (n_blk >= 2) {
    const std::size_t blk_sz = B / static_cast<std::size_t>(n_blk);
    const int nb = static_cast<int>(B / blk_sz);
    double var_b = 0.0;
    for (int k = 0; k < nb; ++k) {
      double bm = 0.0;
      for (std::size_t i = 0; i < blk_sz; ++i) {
        bm += h_sr2[static_cast<std::size_t>(k) * blk_sz + i];
      }
      bm /= static_cast<double>(blk_sz);
      const double df = bm - st.mean_sum_r2;
      var_b += df * df;
    }
    st.se_sum_r2 = std::sqrt(var_b / static_cast<double>(nb * (nb - 1)));
  }
  return st;
}

// =============================================================================
// 4. Stage-2 100% VRAM-Resident Basis-Anchored & Max-Min Excited-State Evaluators
// =============================================================================

namespace {

template <typename T>
__global__ void find_max_valid_log_kernel(std::size_t n,
                                          const T* signs,
                                          const T* log_abs,
                                          double* lmax_bits_out,
                                          int* any_fin_out) {
  const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const double s = static_cast<double>(signs[i]);
  const double la = static_cast<double>(log_abs[i]);
  if (s != 0.0 && isfinite(la)) {
    atomicExch(any_fin_out, 1);
    unsigned long long* addr = reinterpret_cast<unsigned long long*>(lmax_bits_out);
    unsigned long long old = *addr, assumed;
    do {
      assumed = old;
      const double cur = __longlong_as_double(static_cast<long long>(assumed));
      if (cur >= la) break;
      old = atomicCAS(addr, assumed, static_cast<unsigned long long>(__double_as_longlong(la)));
    } while (assumed != old);
  }
}

template <typename T>
__global__ void build_shifted_signed_exp_kernel(std::size_t n,
                                                const T* signs,
                                                const T* log_abs,
                                                const double* lmax_ptr,
                                                double* u_out) {
  const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const double s = static_cast<double>(signs[i]);
  const double la = static_cast<double>(log_abs[i]);
  if (s != 0.0 && isfinite(la)) {
    const double z = la - (*lmax_ptr);
    u_out[i] = (z > -740.0) ? (s * exp(z)) : 0.0;
  } else {
    u_out[i] = 0.0;
  }
}

template <typename T>
__global__ void ratio_signs_logs_kernel(std::size_t n,
                                        const T* num_s,
                                        const T* num_la,
                                        const T* den_s,
                                        const T* den_la,
                                        double* out_s,
                                        double* out_la) {
  const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const double sn = static_cast<double>(num_s[i]);
  const double ln = static_cast<double>(num_la[i]);
  const double sd = static_cast<double>(den_s[i]);
  const double ld = static_cast<double>(den_la[i]);
  if (sn != 0.0 && sd != 0.0 && isfinite(ln) && isfinite(ld)) {
    out_s[i] = sn * sd;
    out_la[i] = ln - ld;
  } else {
    out_s[i] = 0.0;
    out_la[i] = -INFINITY;
  }
}

template <typename T>
__global__ void compute_local_fidelity_kernel(std::size_t B,
                                              double s_aj,
                                              double la_aj,
                                              const T* s_phi_main,
                                              const T* la_phi_main,
                                              const T* s_psi_main,
                                              const T* la_psi_main,
                                              double* pj_out) {
  const std::size_t b = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (b >= B) return;
  double pj = 0.0;
  if (s_aj != 0.0 && isfinite(la_aj)) {
    const double sph = static_cast<double>(s_phi_main[b]);
    const double lph = static_cast<double>(la_phi_main[b]);
    const double sps = static_cast<double>(s_psi_main[b]);
    const double lps = static_cast<double>(la_psi_main[b]);
    if (sph != 0.0 && sps != 0.0 && isfinite(lph) && isfinite(lps)) {
      const double lp = fmin(fmax(la_aj + lph - lps, -300.0), 300.0);
      pj = (s_aj * sph * sps) * exp(lp);
    }
  }
  pj_out[b] = pj;
}

template <typename T>
__global__ void axpy_mixed_to_t_kernel(std::size_t n,
                                       double alpha,
                                       const double* x_f64,
                                       T* y_inout) {
  const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) {
    y_inout[i] = static_cast<T>(static_cast<double>(y_inout[i]) + alpha * x_f64[i]);
  }
}

template <typename T>
__global__ void add_scaled_inplace_t_kernel(std::size_t n, double alpha, const T* x, T* y_inout) {
  const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) {
    y_inout[i] = static_cast<T>(static_cast<double>(y_inout[i]) + alpha * static_cast<double>(x[i]));
  }
}

template <typename T>
__global__ void symm_raw_ratio_kernel(std::size_t B,
                                      std::size_t g,
                                      double target_c,
                                      double clip_log_ratio,
                                      double clip_abs_max,
                                      const T* s_base,
                                      const T* la_base,
                                      const T* s_rot_all,
                                      const T* la_rot_all,
                                      double* o_raw_out,
                                      int* fin_mask_out) {
  const std::size_t b = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (b >= B) return;
  const double sb = static_cast<double>(s_base[b]);
  const double lb = static_cast<double>(la_base[b]);
  const double sg = static_cast<double>(s_rot_all[g * B + b]);
  const double lg = static_cast<double>(la_rot_all[g * B + b]);

  if (sb != 0.0 && sg != 0.0 && isfinite(lb) && isfinite(lg)) {
    double dlog = lg - lb;
    if (clip_log_ratio > 0.0) dlog = fmin(fmax(dlog, -clip_log_ratio), clip_log_ratio);
    else dlog = fmin(fmax(dlog, -300.0), 300.0);
    double val = (sb * sg) * exp(dlog);
    if (clip_abs_max > 0.0) val = fmin(fmax(val, -clip_abs_max), clip_abs_max);
    o_raw_out[b] = val;
    fin_mask_out[b] = 1;
  } else {
    o_raw_out[b] = target_c;
    fin_mask_out[b] = 0;
  }
}

template <typename T>
__global__ void symm_accumulate_half_grad_weights_kernel(std::size_t B,
                                                         std::size_t g,
                                                         double target_c,
                                                         double mean_g,
                                                         double msd_g,
                                                         double wm_eff,
                                                         double wv_eff,
                                                         const double* o_eff_b,
                                                         T* live_w_inout,
                                                         T* rot_w_all_out) {
  const std::size_t b = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (b >= B) return;
  const double inv_b = 1.0 / static_cast<double>(B);
  const double ob = o_eff_b[b];
  const double diff_m = mean_g - target_c;
  const double diff_c = ob - target_c;
  const double c_bg = 0.5 * (wm_eff * diff_m + wv_eff * diff_c) * ob;
  const double d_bg = wm_eff * diff_m * (ob - mean_g) + 0.5 * wv_eff * (diff_c * diff_c - msd_g);

  live_w_inout[b] = static_cast<T>(static_cast<double>(live_w_inout[b]) + (d_bg - c_bg) * inv_b);
  rot_w_all_out[g * B + b] = static_cast<T>(c_bg * inv_b);
}

}  // namespace

template <typename T>
std::pair<double, double> clipped_signed_logmeanexp_cuda(CudaContext& ctx,
                                                         const T* d_signs,
                                                         const T* d_log_abs,
                                                         std::size_t n,
                                                         double clip_scale,
                                                         bool clip_from_median) {
  if (n == 0) return {0.0, kNegInf};
  DeviceArenaScope scope(ctx.arena());
  double* d_lmax = ctx.arena().alloc<double>(1);
  int* d_any = ctx.arena().alloc_zero<int>(1, ctx.stream());
  const double init_lmax = -1.0e300;
  FERMINET_CUDA_CHECK(
      cudaMemcpyAsync(d_lmax, &init_lmax, sizeof(double), cudaMemcpyHostToDevice, ctx.stream()));

  const unsigned int blocks = static_cast<unsigned int>((n + kThreads - 1) / kThreads);
  find_max_valid_log_kernel<T><<<blocks, kThreads, 0, ctx.stream()>>>(
      n, d_signs, d_log_abs, d_lmax, d_any);

  int h_any = 0;
  double h_lmax = init_lmax;
  FERMINET_CUDA_CHECK(cudaMemcpyAsync(&h_any, d_any, sizeof(int), cudaMemcpyDeviceToHost, ctx.stream()));
  FERMINET_CUDA_CHECK(
      cudaMemcpyAsync(&h_lmax, d_lmax, sizeof(double), cudaMemcpyDeviceToHost, ctx.stream()));
  ctx.synchronize();
  if (h_any == 0 || !std::isfinite(h_lmax)) return {0.0, kNegInf};

  double* d_u = ctx.arena().alloc<double>(n);
  build_shifted_signed_exp_kernel<T><<<blocks, kThreads, 0, ctx.stream()>>>(
      n, d_signs, d_log_abs, d_lmax, d_u);

  GpuLossClipConfig ccfg;
  ccfg.clip_local_energy = clip_scale;
  ccfg.clip_from_median = clip_from_median;
  ccfg.center_at_clipped_energy = true;
  ccfg.use_p95_cap = true;
  const GpuLossClipper<double> clipper(ccfg);
  const GpuLossStats st = clipper.clip_and_weight(ctx, n, d_u);

  const double u_mean = (clip_scale > 0.0) ? st.clipped_energy_mean : st.energy_mean;
  const double abs_m = std::abs(u_mean);
  if (!(abs_m > 0.0) || !std::isfinite(abs_m)) return {0.0, kNegInf};
  return {(u_mean >= 0.0) ? 1.0 : -1.0, h_lmax + std::log(abs_m)};
}

template <typename T>
GpuAnchorSpec<T> GpuAnchorSpec<T>::from_ref_wf(CudaContext&,
                                               std::shared_ptr<const GpuRefWavefunction<T>> ref_wf,
                                               double penalty_lambda,
                                               GpuAnchorCache<T> cache,
                                               std::string name,
                                               std::optional<double> ref_energy,
                                               double fidelity_prior) {
  if (!ref_wf) throw std::invalid_argument("GpuAnchorSpec::from_ref_wf: null ref_wf");
  GpuAnchorSpec<T> sp;
  sp.name = std::move(name);
  sp.penalty_lambda = penalty_lambda;
  sp.phi_log_psi_fn = [ref_wf](CudaContext& c, std::size_t B, const T* d_R, T* d_s, T* d_la) {
    ref_wf->eval_log_psi_batch(c, B, d_R, d_s, d_la);
  };
  sp.cache = std::move(cache);
  sp.ref_energy = ref_energy;
  sp.anchor_fidelity_prior = fidelity_prior;
  return sp;
}

template <typename T>
GpuAnchorSpec<T> GpuAnchorSpec<T>::from_frozen_nn(CudaContext&,
                                                  std::shared_ptr<const GpuWavefunction<T>> frozen_wf,
                                                  double penalty_lambda,
                                                  GpuAnchorCache<T> cache,
                                                  std::string name,
                                                  std::optional<double> ref_energy,
                                                  double fidelity_prior) {
  if (!frozen_wf) throw std::invalid_argument("GpuAnchorSpec::from_frozen_nn: null frozen_wf");
  GpuAnchorSpec<T> sp;
  sp.name = std::move(name);
  sp.penalty_lambda = penalty_lambda;
  sp.phi_log_psi_fn = [frozen_wf](CudaContext& c, std::size_t B, const T* d_R, T* d_s, T* d_la) {
    frozen_wf->eval_log_psi_batch(c, B, d_R, d_s, d_la);
  };
  sp.cache = std::move(cache);
  sp.ref_energy = ref_energy;
  sp.anchor_fidelity_prior = fidelity_prior;
  return sp;
}

template <typename T>
GpuBasisAnchoredEvaluator<T>::GpuBasisAnchoredEvaluator(std::vector<GpuAnchorSpec<T>> anchors,
                                                        GpuBasisAnchoredLossConfig cfg)
    : anchors_(std::move(anchors)), cfg_(std::move(cfg)) {
  if (cfg_.symmetry_config.has_value() && cfg_.symmetry_config->n_ops() > 0) {
    const auto& sc = *cfg_.symmetry_config;
    const std::size_t G = sc.n_ops();
    std::vector<double> h_mats(9 * G);
    std::vector<double> h_origs(3 * G);
    for (std::size_t g = 0; g < G; ++g) {
      const auto m = sc.ops[g].orthogonal_matrix();
      const auto o = sc.ops[g].resolved_origin(sc.origin);
      std::memcpy(h_mats.data() + 9 * g, m.data(), 9 * sizeof(double));
      std::memcpy(h_origs.data() + 3 * g, o.data(), 3 * sizeof(double));
    }
    d_symm_mats_9g_.upload(h_mats.data(), h_mats.size());
    d_symm_origs_3g_.upload(h_origs.data(), h_origs.size());
  }
}

template <typename T>
GpuBasisAnchoredAuxData GpuBasisAnchoredEvaluator<T>::evaluate(
    CudaContext& ctx,
    const GpuWavefunction<T>& wf,
    const GpuLocalEnergy<T>& ham,
    std::size_t B,
    const T* d_R_b_x_d,
    std::uint64_t base_seed,
    std::uint64_t step_idx,
    T* d_E_L_out,
    T* d_grad_params_out,
    DeviceKfacStats<T>* kfac_stats) const {
  const std::size_t k_anc = anchors_.size();
  const std::size_t n_symm = cfg_.symmetry_config.has_value() ? cfg_.symmetry_config->n_ops() : 0;
  const std::size_t P = wf.num_params();
  const int ne = static_cast<int>(wf.system().num_electrons());
  const std::size_t D = wf.system().coord_dim();

  GpuBasisAnchoredAuxData aux;
  aux.fidelities.assign(k_anc, 0.0);
  aux.symm_mean.assign(n_symm, 0.0);
  aux.symm_err.assign(n_symm, 0.0);
  aux.symm_var.assign(n_symm, 0.0);
  aux.symm_target_msd.assign(n_symm, 0.0);
  if (B == 0) return aux;

  DeviceArenaScope scope(ctx.arena());
  T* d_el = (d_E_L_out != nullptr) ? d_E_L_out : ctx.arena().alloc<T>(B);
  T* d_s_psi = ctx.arena().alloc<T>(B);
  T* d_la_psi = ctx.arena().alloc<T>(B);

  const GpuJetBatchFn<T> jet_fn = [&wf](CudaContext& c, std::size_t b_cnt, const T* d_r, T* d_s,
                                        T* d_la, T* d_g, T* d_lap, const T* d_chol) {
    wf.eval_jet_batch(c, b_cnt, d_r, d_s, d_la, d_g, d_lap, d_chol);
  };
  const GpuLogPsiBatchFn<T> log_fn = [&wf](CudaContext& c, std::size_t b_cnt, const T* d_r, T* d_s,
                                           T* d_la) {
    wf.eval_log_psi_batch(c, b_cnt, d_r, d_s, d_la);
  };

  ham.eval_batch(ctx, B, d_R_b_x_d, jet_fn, log_fn, base_seed ^ 0xE1E1ULL, step_idx, d_el, d_s_psi,
                 d_la_psi);

  if (cfg_.spin_energy > 0.0) {
    T* d_s2_loc = ctx.arena().alloc<T>(B);
    aux.s2 = eval_s2_local_batch_cuda<T>(ctx, wf.system(), log_fn, B, d_R_b_x_d, d_s_psi, d_la_psi,
                                         d_s2_loc);
    add_scaled_inplace_t_kernel<T>
        <<<static_cast<unsigned int>((B + kThreads - 1) / kThreads), kThreads, 0, ctx.stream()>>>(
            B, cfg_.spin_energy, d_s2_loc, d_el);
  }

  const bool need_grad_or_kfac = (d_grad_params_out != nullptr || kfac_stats != nullptr);
  T* d_live_w = need_grad_or_kfac ? ctx.arena().alloc_zero<T>(B, ctx.stream()) : nullptr;

  GpuLossClipConfig e_ccfg;
  e_ccfg.clip_local_energy = cfg_.clip_local_energy;
  e_ccfg.clip_from_median = cfg_.clip_from_median;
  e_ccfg.center_at_clipped_energy = cfg_.center_at_clipped_energy;
  e_ccfg.use_p95_cap = false;
  const GpuLossClipper<T> e_clipper(e_ccfg);
  const GpuLossStats e_st = e_clipper.clip_and_weight(ctx, B, d_el, d_live_w);

  aux.energy = e_st.energy_mean;
  aux.variance = e_st.energy_var;
  aux.clipped_energy = e_st.clipped_energy_mean;

  // 2. Basis-anchored orthogonality penalties (`k_anc >= 0`)
  double pen_loss = 0.0;
  GpuLossClipConfig ov_ccfg;
  ov_ccfg.clip_local_energy = cfg_.clip_overlap;
  ov_ccfg.clip_from_median = cfg_.clip_from_median;
  ov_ccfg.center_at_clipped_energy = true;
  ov_ccfg.use_p95_cap = true;
  const GpuLossClipper<double> ov_clipper(ov_ccfg);

  for (std::size_t j = 0; j < k_anc; ++j) {
    const auto& anc = anchors_[j];
    const std::size_t n_c = anc.cache.n_cache;
    if (n_c == 0 || !anc.phi_log_psi_fn) continue;

    DeviceArenaScope anc_scope(ctx.arena());
    const std::size_t m_sub = std::min(std::max<std::size_t>(1, cfg_.anchor_batch_size), n_c);
    std::vector<int> h_idx(m_sub);
    if (m_sub < n_c) {
      core::PCG64 anc_rng = core::PCG64::for_walker(base_seed ^ 0xA2C0ULL, step_idx, j);
      for (std::size_t m = 0; m < m_sub; ++m) h_idx[m] = static_cast<int>(anc_rng.bounded_u64(n_c));
    } else {
      std::iota(h_idx.begin(), h_idx.end(), 0);
    }
    int* d_idx = ctx.arena().alloc<int>(m_sub);
    FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_idx, h_idx.data(), m_sub * sizeof(int),
                                        cudaMemcpyHostToDevice, ctx.stream()));

    T* d_R_anc = ctx.arena().alloc<T>(m_sub * D);
    T* d_s_anc_phi = ctx.arena().alloc<T>(m_sub);
    T* d_la_anc_phi = ctx.arena().alloc<T>(m_sub);
    gather_cache_minibatch_kernel<T>
        <<<static_cast<unsigned int>((m_sub * D + kThreads - 1) / kThreads), kThreads, 0,
           ctx.stream()>>>(m_sub, D, d_idx, anc.cache.d_positions.data(), anc.cache.d_signs.data(),
                           anc.cache.d_log_abs_phi.data(), d_R_anc, d_s_anc_phi, d_la_anc_phi);

    T* d_s_anc_psi = ctx.arena().alloc<T>(m_sub);
    T* d_la_anc_psi = ctx.arena().alloc<T>(m_sub);
    wf.eval_log_psi_batch(ctx, m_sub, d_R_anc, d_s_anc_psi, d_la_anc_psi);

    double* d_s_r2 = ctx.arena().alloc<double>(m_sub);
    double* d_la_r2 = ctx.arena().alloc<double>(m_sub);
    ratio_signs_logs_kernel<T>
        <<<static_cast<unsigned int>((m_sub + kThreads - 1) / kThreads), kThreads, 0, ctx.stream()>>>(
            m_sub, d_s_anc_psi, d_la_anc_psi, d_s_anc_phi, d_la_anc_phi, d_s_r2, d_la_r2);

    const auto [s_aj, la_aj] = clipped_signed_logmeanexp_cuda<double>(
        ctx, d_s_r2, d_la_r2, m_sub, cfg_.clip_overlap, cfg_.clip_from_median);

    T* d_s_phi_main = ctx.arena().alloc<T>(B);
    T* d_la_phi_main = ctx.arena().alloc<T>(B);
    anc.phi_log_psi_fn(ctx, B, d_R_b_x_d, d_s_phi_main, d_la_phi_main);

    double* d_pj = ctx.arena().alloc<double>(B);
    compute_local_fidelity_kernel<T>
        <<<static_cast<unsigned int>((B + kThreads - 1) / kThreads), kThreads, 0, ctx.stream()>>>(
            B, s_aj, la_aj, d_s_phi_main, d_la_phi_main, d_s_psi, d_la_psi, d_pj);

    double* d_pj_w = (d_live_w != nullptr) ? ctx.arena().alloc<double>(B) : nullptr;
    const GpuLossStats pj_st = ov_clipper.clip_and_weight(ctx, B, d_pj, d_pj_w);
    aux.fidelities[j] = pj_st.energy_mean;
    pen_loss += anc.penalty_lambda * pj_st.energy_mean;

    if (d_live_w != nullptr) {
      axpy_mixed_to_t_kernel<T>
          <<<static_cast<unsigned int>((B + kThreads - 1) / kThreads), kThreads, 0, ctx.stream()>>>(
              B, anc.penalty_lambda, d_pj_w, d_live_w);
    }
  }
  aux.penalty_loss = pen_loss;

  // 3. Point-Group Symmetry Constraints (`n_symm >= 0`)
  T* d_R_rot = nullptr;
  T* d_rot_w = nullptr;
  if (n_symm > 0) {
    const auto& scfg = *cfg_.symmetry_config;
    const auto base_wm = scfg.resolved_mean_weights();
    const auto base_wv = scfg.resolved_var_weights();

    d_R_rot = ctx.arena().alloc<T>(n_symm * B * D);
    T* d_s_rot = ctx.arena().alloc<T>(n_symm * B);
    T* d_la_rot = ctx.arena().alloc<T>(n_symm * B);
    if (d_live_w != nullptr) d_rot_w = ctx.arena().alloc_zero<T>(n_symm * B, ctx.stream());

    const std::size_t tot_e = n_symm * B * static_cast<std::size_t>(ne);
    transform_positions_batch_kernel<T>
        <<<static_cast<unsigned int>((tot_e + kThreads - 1) / kThreads), kThreads, 0, ctx.stream()>>>(
            B, ne, n_symm, d_R_b_x_d, d_symm_mats_9g_.data(), d_symm_origs_3g_.data(),
            /*shared_origin=*/false, d_R_rot);

    wf.eval_log_psi_batch(ctx, n_symm * B, d_R_rot, d_s_rot, d_la_rot);

    std::vector<std::vector<double>> o_eff_host(n_symm, std::vector<double>(B, 0.0));
    double* d_o_raw = ctx.arena().alloc<double>(B);
    int* d_fin = ctx.arena().alloc<int>(B);
    std::vector<int> h_fin(B);

    for (std::size_t g = 0; g < n_symm; ++g) {
      const double target_c = scfg.ops[g].target;
      symm_raw_ratio_kernel<T>
          <<<static_cast<unsigned int>((B + kThreads - 1) / kThreads), kThreads, 0, ctx.stream()>>>(
              B, g, target_c, scfg.clip_log_ratio, scfg.clip_symm_abs_max,
              d_s_psi, d_la_psi, d_s_rot, d_la_rot, d_o_raw, d_fin);

      FERMINET_CUDA_CHECK(cudaMemcpyAsync(o_eff_host[g].data(), d_o_raw, B * sizeof(double),
                                          cudaMemcpyDeviceToHost, ctx.stream()));
      FERMINET_CUDA_CHECK(cudaMemcpyAsync(h_fin.data(), d_fin, B * sizeof(int),
                                          cudaMemcpyDeviceToHost, ctx.stream()));
      ctx.synchronize();

      auto& o_vec = o_eff_host[g];
      if (scfg.clip_symm_ratio > 0.0) {
        if (scfg.clip_from_median) {
          std::vector<double> safe(B, 0.0);
          for (std::size_t i = 0; i < B; ++i) safe[i] = (h_fin[i] != 0) ? o_vec[i] : 0.0;
          const double center = vmc::exact_quantile(safe, 0.5);
          std::vector<double> abs_dev(B, 0.0);
          double tv = 0.0;
          for (std::size_t i = 0; i < B; ++i) {
            abs_dev[i] = (h_fin[i] != 0) ? std::abs(o_vec[i] - center) : 0.0;
            tv += abs_dev[i];
          }
          tv /= static_cast<double>(B);
          const double p95 = vmc::exact_quantile(abs_dev, 0.95);
          const double width = (p95 > 0.0) ? std::min(tv, 2.0 * p95) : tv;
          const double lo = center - scfg.clip_symm_ratio * width;
          const double hi = center + scfg.clip_symm_ratio * width;
          for (std::size_t i = 0; i < B; ++i) o_vec[i] = std::clamp(o_vec[i], lo, hi);
        } else {
          double s = 0.0;
          std::size_t nf = 0;
          for (std::size_t i = 0; i < B; ++i) {
            if (h_fin[i] != 0) {
              s += o_vec[i];
              ++nf;
            }
          }
          const double den = static_cast<double>(std::max<std::size_t>(nf, 1));
          const double center = s / den;
          double w = 0.0;
          for (std::size_t i = 0; i < B; ++i) {
            if (h_fin[i] != 0) w += std::abs(o_vec[i] - center);
          }
          w /= den;
          const double lo = center - scfg.clip_symm_ratio * w;
          const double hi = center + scfg.clip_symm_ratio * w;
          for (std::size_t i = 0; i < B; ++i) o_vec[i] = std::clamp(o_vec[i], lo, hi);
        }
      }

      double mean_g = 0.0;
      for (double v : o_vec) mean_g += v;
      mean_g /= static_cast<double>(B);

      double var_g = 0.0, msd_g = 0.0;
      for (double v : o_vec) {
        const double dm = v - mean_g;
        const double dc = v - target_c;
        var_g += dm * dm;
        msd_g += dc * dc;
      }
      var_g /= static_cast<double>(B);
      msd_g /= static_cast<double>(B);

      aux.symm_mean[g] = mean_g;
      aux.symm_err[g] = std::abs(mean_g - target_c);
      aux.symm_var[g] = var_g;
      aux.symm_target_msd[g] = msd_g;
    }

    std::vector<double> wm_eff = base_wm;
    std::vector<double> wv_eff = base_wv;
    if (scfg.equalize_residuals) {
      double max_res = 0.0;
      for (std::size_t g = 0; g < n_symm; ++g) max_res = std::max(max_res, aux.symm_err[g]);
      if (max_res > 1.0e-12) {
        for (std::size_t g = 0; g < n_symm; ++g) {
          const double sc = aux.symm_err[g] / max_res;
          wm_eff[g] *= sc;
          wv_eff[g] *= sc;
        }
      }
    }

    double symm_loss = 0.0;
    for (std::size_t g = 0; g < n_symm; ++g) {
      const double dm = aux.symm_mean[g] - scfg.ops[g].target;
      symm_loss += 0.5 * wm_eff[g] * (dm * dm) + 0.5 * wv_eff[g] * aux.symm_target_msd[g];

      if (d_live_w != nullptr) {
        FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_o_raw, o_eff_host[g].data(), B * sizeof(double),
                                            cudaMemcpyHostToDevice, ctx.stream()));
        symm_accumulate_half_grad_weights_kernel<T>
            <<<static_cast<unsigned int>((B + kThreads - 1) / kThreads), kThreads, 0,
               ctx.stream()>>>(B, g, scfg.ops[g].target, aux.symm_mean[g], aux.symm_target_msd[g],
                               wm_eff[g], wv_eff[g], d_o_raw, d_live_w, d_rot_w);
      }
    }
    aux.symm_loss = symm_loss;
  }

  aux.loss = aux.energy + aux.penalty_loss + aux.symm_loss;

  if (need_grad_or_kfac) {
    // 1) Live `|psi_theta|^2` batch VJP + KFAC curvature registration:
    wf.eval_param_grad_batch(ctx, B, d_R_b_x_d, d_live_w, d_grad_params_out, nullptr, kfac_stats);

    // 2) Symmetry-rotated `g R_b` batch VJP (`kfac_stats = nullptr` so Fisher curvature stays unpolluted!):
    if (n_symm > 0 && d_grad_params_out != nullptr && P > 0) {
      T* d_rot_grad = ctx.arena().alloc<T>(P);
      wf.eval_param_grad_batch(ctx, n_symm * B, d_R_rot, d_rot_w, d_rot_grad, nullptr, nullptr);
      blas::axpy<T>(ctx, P, T(1), d_rot_grad, d_grad_params_out);
    }
  }

  return aux;
}

template <typename T>
GpuMaxMinEvaluator<T>::GpuMaxMinEvaluator(std::vector<GpuAnchorSpec<T>> subspace_refs,
                                          std::vector<double> lambdas,
                                          vmc::MaxMinLossConfig cfg)
    : refs_(std::move(subspace_refs)), lambdas_(std::move(lambdas)), cfg_(cfg) {
  if (refs_.size() <= lambdas_.size() || lambdas_.empty()) {
    throw std::invalid_argument("GpuMaxMinEvaluator requires P > k >= 1");
  }
}

template <typename T>
vmc::MaxMinAuxData GpuMaxMinEvaluator<T>::evaluate(CudaContext& ctx,
                                                   const GpuWavefunction<T>& wf,
                                                   const GpuLocalEnergy<T>& ham,
                                                   std::size_t B,
                                                   const T* d_R_b_x_d,
                                                   core::ConstMatrixView u_rot_p_x_k,
                                                   std::uint64_t base_seed,
                                                   std::uint64_t step_idx,
                                                   T* d_E_L_out,
                                                   T* d_grad_params_out,
                                                   DeviceKfacStats<T>* kfac_stats) const {
  const std::size_t P_sub = refs_.size();
  const std::size_t k_dim = lambdas_.size();
  const std::size_t D = wf.system().coord_dim();

  if (u_rot_p_x_k.rows() != P_sub || u_rot_p_x_k.cols() != k_dim) {
    throw std::invalid_argument("GpuMaxMinEvaluator: u_rot shape mismatch with (P, k)");
  }

  vmc::MaxMinAuxData aux;
  aux.fidelities.assign(k_dim, 0.0);
  aux.overlap_matrix.resize({P_sub, P_sub}, true);
  aux.overlap_matrix_raw.resize({P_sub, P_sub}, true);
  aux.hamiltonian_overlap_matrix.resize({P_sub, P_sub}, true);
  if (B == 0) return aux;
  aux.local_energy.resize({B}, true);
  aux.local_fidelities.resize({B, k_dim}, true);

  DeviceArenaScope scope(ctx.arena());
  T* d_el = (d_E_L_out != nullptr) ? d_E_L_out : ctx.arena().alloc<T>(B);
  T* d_s_psi = ctx.arena().alloc<T>(B);
  T* d_la_psi = ctx.arena().alloc<T>(B);

  const GpuJetBatchFn<T> jet_fn = [&wf](CudaContext& c, std::size_t b_cnt, const T* d_r, T* d_s,
                                        T* d_la, T* d_g, T* d_lap, const T* d_chol) {
    wf.eval_jet_batch(c, b_cnt, d_r, d_s, d_la, d_g, d_lap, d_chol);
  };
  const GpuLogPsiBatchFn<T> log_fn = [&wf](CudaContext& c, std::size_t b_cnt, const T* d_r, T* d_s,
                                           T* d_la) {
    wf.eval_log_psi_batch(c, b_cnt, d_r, d_s, d_la);
  };

  ham.eval_batch(ctx, B, d_R_b_x_d, jet_fn, log_fn, base_seed ^ 0xE2E2ULL, step_idx, d_el, d_s_psi,
                 d_la_psi);

  std::vector<T> h_el_t(B), h_s_psi(B), h_la_psi(B);
  FERMINET_CUDA_CHECK(
      cudaMemcpyAsync(h_el_t.data(), d_el, B * sizeof(T), cudaMemcpyDeviceToHost, ctx.stream()));
  FERMINET_CUDA_CHECK(
      cudaMemcpyAsync(h_s_psi.data(), d_s_psi, B * sizeof(T), cudaMemcpyDeviceToHost, ctx.stream()));
  FERMINET_CUDA_CHECK(cudaMemcpyAsync(h_la_psi.data(), d_la_psi, B * sizeof(T),
                                      cudaMemcpyDeviceToHost, ctx.stream()));
  ctx.synchronize();

  const double inv_b = 1.0 / static_cast<double>(B);
  double mean_e = 0.0;
  for (std::size_t n = 0; n < B; ++n) {
    aux.local_energy[n] = static_cast<double>(h_el_t[n]);
    mean_e += inv_b * aux.local_energy[n];
  }
  double var_e = 0.0;
  for (std::size_t n = 0; n < B; ++n) {
    const double df = aux.local_energy[n] - mean_e;
    var_e += inv_b * df * df;
  }
  aux.energy = mean_e;
  aux.variance = var_e;

  core::Tensor<double> s_r_main({B, P_sub}, true);
  core::Tensor<double> la_r_main({B, P_sub}, false);
  la_r_main.fill(kNegInf);

  std::vector<double> sign_a(P_sub, 0.0);
  std::vector<double> la_a(P_sub, kNegInf);
  double l_a_max = kNegInf;

  for (std::size_t p = 0; p < P_sub; ++p) {
    const auto& ref = refs_[p];
    DeviceArenaScope p_scope(ctx.arena());

    // `Phi_p(R_n)` on main walkers
    T* d_sph = ctx.arena().alloc<T>(B);
    T* d_lph = ctx.arena().alloc<T>(B);
    ref.phi_log_psi_fn(ctx, B, d_R_b_x_d, d_sph, d_lph);
    std::vector<T> h_sph(B), h_lph(B);
    FERMINET_CUDA_CHECK(
        cudaMemcpyAsync(h_sph.data(), d_sph, B * sizeof(T), cudaMemcpyDeviceToHost, ctx.stream()));
    FERMINET_CUDA_CHECK(
        cudaMemcpyAsync(h_lph.data(), d_lph, B * sizeof(T), cudaMemcpyDeviceToHost, ctx.stream()));
    ctx.synchronize();
    for (std::size_t n = 0; n < B; ++n) {
      const double sp = static_cast<double>(h_s_psi[n]);
      const double lp = static_cast<double>(h_la_psi[n]);
      const double sh = static_cast<double>(h_sph[n]);
      const double lh = static_cast<double>(h_lph[n]);
      if (sp != 0.0 && sh != 0.0 && std::isfinite(lp) && std::isfinite(lh)) {
        s_r_main(n, p) = sh * sp;
        la_r_main(n, p) = lh - lp;
      }
    }

    // `a_p = E_{|Phi_p|^2}[psi_theta / Phi_p]` on mini-batch of `ref.cache`
    const std::size_t n_c = ref.cache.n_cache;
    const std::size_t m_sub = std::min(std::max<std::size_t>(1, cfg_.anchor_batch_size), n_c);
    std::vector<int> h_idx(m_sub);
    if (m_sub < n_c) {
      core::PCG64 anc_rng = core::PCG64::for_walker(base_seed ^ 0xFA11ULL, step_idx, p);
      for (std::size_t m = 0; m < m_sub; ++m) h_idx[m] = static_cast<int>(anc_rng.bounded_u64(n_c));
    } else {
      std::iota(h_idx.begin(), h_idx.end(), 0);
    }
    int* d_idx = ctx.arena().alloc<int>(m_sub);
    FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_idx, h_idx.data(), m_sub * sizeof(int),
                                        cudaMemcpyHostToDevice, ctx.stream()));

    T* d_R_anc = ctx.arena().alloc<T>(m_sub * D);
    T* d_s_anc_phi = ctx.arena().alloc<T>(m_sub);
    T* d_la_anc_phi = ctx.arena().alloc<T>(m_sub);
    gather_cache_minibatch_kernel<T>
        <<<static_cast<unsigned int>((m_sub * D + kThreads - 1) / kThreads), kThreads, 0,
           ctx.stream()>>>(m_sub, D, d_idx, ref.cache.d_positions.data(), ref.cache.d_signs.data(),
                           ref.cache.d_log_abs_phi.data(), d_R_anc, d_s_anc_phi, d_la_anc_phi);

    T* d_s_anc_psi = ctx.arena().alloc<T>(m_sub);
    T* d_la_anc_psi = ctx.arena().alloc<T>(m_sub);
    wf.eval_log_psi_batch(ctx, m_sub, d_R_anc, d_s_anc_psi, d_la_anc_psi);

    double* d_s_r2 = ctx.arena().alloc<double>(m_sub);
    double* d_la_r2 = ctx.arena().alloc<double>(m_sub);
    ratio_signs_logs_kernel<T>
        <<<static_cast<unsigned int>((m_sub + kThreads - 1) / kThreads), kThreads, 0, ctx.stream()>>>(
            m_sub, d_s_anc_psi, d_la_anc_psi, d_s_anc_phi, d_la_anc_phi, d_s_r2, d_la_r2);

    const auto [sa_p, laa_p] = clipped_signed_logmeanexp_cuda<double>(
        ctx, d_s_r2, d_la_r2, m_sub, cfg_.clip_overlap, cfg_.clip_from_median);
    sign_a[p] = sa_p;
    la_a[p] = laa_p;
    if (sa_p != 0.0 && std::isfinite(laa_p) && laa_p > l_a_max) l_a_max = laa_p;
  }

  const double l_a_safe = std::isfinite(l_a_max) ? l_a_max : 0.0;
  std::vector<double> a_hat(P_sub, 0.0);
  for (std::size_t p = 0; p < P_sub; ++p) {
    if (sign_a[p] != 0.0 && std::isfinite(la_a[p])) {
      a_hat[p] = sign_a[p] * std::exp(std::clamp(la_a[p] - l_a_safe, -300.0, 300.0));
    }
  }

  core::Tensor<double> r_hat({B, P_sub}, true);
  for (std::size_t n = 0; n < B; ++n) {
    for (std::size_t p = 0; p < P_sub; ++p) {
      const double lr_sh = la_r_main(n, p) + l_a_safe;
      if (s_r_main(n, p) != 0.0 && std::isfinite(lr_sh)) {
        r_hat(n, p) = s_r_main(n, p) * std::exp(std::clamp(lr_sh, -300.0, 300.0));
      }
    }
  }

  std::vector<double> a_tilde(k_dim, 0.0);
  core::linalg::gemv(core::linalg::Transpose::kTrans, u_rot_p_x_k, a_hat.data(), a_tilde.data());
  core::Tensor<double> r_tilde({B, k_dim}, true);
  core::linalg::gemm(r_hat.matrix_view(), u_rot_p_x_k, r_tilde.matrix_view());

  double pen_loss = 0.0;
  for (std::size_t j = 0; j < k_dim; ++j) {
    double fj = 0.0;
    for (std::size_t n = 0; n < B; ++n) {
      const double pj = r_tilde(n, j) * a_tilde[j];
      aux.local_fidelities(n, j) = pj;
      fj += inv_b * pj;
    }
    aux.fidelities[j] = fj;
    pen_loss += lambdas_[j] * fj;
  }
  aux.penalty_loss = pen_loss;
  aux.loss = mean_e + pen_loss;

  std::vector<double> b_raw(P_sub, 0.0);
  for (std::size_t n = 0; n < B; ++n) {
    for (std::size_t p = 0; p < P_sub; ++p) b_raw[p] += inv_b * r_hat(n, p);
  }
  for (std::size_t p = 0; p < P_sub; ++p) {
    for (std::size_t q = 0; q < P_sub; ++q) {
      aux.overlap_matrix_raw(p, q) = 0.5 * (b_raw[p] * a_hat[q] + a_hat[p] * b_raw[q]);
    }
  }

  std::vector<double> col_buf(B, 0.0), diff_buf(B, 0.0);
  if (cfg_.clip_overlap > 0.0) {
    std::vector<double> b_clip(P_sub, 0.0);
    for (std::size_t p = 0; p < P_sub; ++p) {
      for (std::size_t n = 0; n < B; ++n) col_buf[n] = r_hat(n, p);
      b_clip[p] = vmc::clip_local_values(col_buf.data(), B, b_raw[p], cfg_.clip_overlap,
                                         cfg_.clip_from_median, true, diff_buf.data(), nullptr, true);
    }
    for (std::size_t p = 0; p < P_sub; ++p) {
      for (std::size_t q = 0; q < P_sub; ++q) {
        aux.overlap_matrix(p, q) = 0.5 * (b_clip[p] * a_hat[q] + a_hat[p] * b_clip[q]);
      }
    }
  } else {
    aux.overlap_matrix = aux.overlap_matrix_raw;
  }

  std::vector<double> e_diff(B, 0.0);
  if (cfg_.clip_local_energy > 0.0) {
    aux.clipped_energy = vmc::clip_local_values(
        aux.local_energy.data(), B, mean_e, cfg_.clip_local_energy,
        cfg_.clip_from_median, cfg_.center_at_clipped_energy, e_diff.data());
  } else {
    aux.clipped_energy = mean_e;
    for (std::size_t n = 0; n < B; ++n) e_diff[n] = aux.local_energy[n] - mean_e;
  }

  std::vector<double> h_vec(P_sub, 0.0);
  for (std::size_t p = 0; p < P_sub; ++p) {
    double hr_mean = 0.0;
    for (std::size_t n = 0; n < B; ++n) {
      col_buf[n] = r_hat(n, p) * e_diff[n];
      hr_mean += inv_b * col_buf[n];
    }
    if (cfg_.clip_overlap > 0.0) {
      h_vec[p] = vmc::clip_local_values(col_buf.data(), B, hr_mean, cfg_.clip_overlap,
                                        cfg_.clip_from_median, true, diff_buf.data(), nullptr, true);
    } else {
      h_vec[p] = hr_mean;
    }
  }
  for (std::size_t p = 0; p < P_sub; ++p) {
    for (std::size_t q = 0; q < P_sub; ++q) {
      aux.hamiltonian_overlap_matrix(p, q) = a_hat[p] * h_vec[q];
    }
  }

  if (d_grad_params_out != nullptr || kfac_stats != nullptr) {
    std::vector<double> total_diff = e_diff;
    for (std::size_t j = 0; j < k_dim; ++j) {
      for (std::size_t n = 0; n < B; ++n) col_buf[n] = aux.local_fidelities(n, j);
      if (cfg_.clip_overlap > 0.0) {
        vmc::clip_local_values(col_buf.data(), B, aux.fidelities[j], cfg_.clip_overlap,
                               cfg_.clip_from_median, true, diff_buf.data(), nullptr, true);
      } else {
        for (std::size_t n = 0; n < B; ++n) diff_buf[n] = col_buf[n] - aux.fidelities[j];
      }
      for (std::size_t n = 0; n < B; ++n) total_diff[n] += lambdas_[j] * diff_buf[n];
    }
    std::vector<T> h_w(B);
    for (std::size_t n = 0; n < B; ++n) h_w[n] = static_cast<T>(inv_b * total_diff[n]);
    T* d_w = ctx.arena().alloc<T>(B);
    FERMINET_CUDA_CHECK(
        cudaMemcpyAsync(d_w, h_w.data(), B * sizeof(T), cudaMemcpyHostToDevice, ctx.stream()));
    wf.eval_param_grad_batch(ctx, B, d_R_b_x_d, d_w, d_grad_params_out, nullptr, kfac_stats);
  }
  return aux;
}

// =============================================================================
// 5. Multi-State GPU Excited-State Wrappers (`NES-VMC` & `vmc_overlap`)
// =============================================================================

namespace {

SystemSpec make_gpu_meta_system_spec(const SystemSpec& base, std::size_t n_states) {
  SystemSpec meta = base;
  meta.nspins[0] = static_cast<int>(n_states) * base.nspins[0];
  meta.nspins[1] = static_cast<int>(n_states) * base.nspins[1];
  return meta;
}

constexpr int kMaxMetaStates = 16;

/// Small `S x S` (`S <= 16`) in-register FP64 Gauss-Jordan LU `slogdet` + inverse.
__device__ __forceinline__ bool small_slogdet_and_inv_f64_dev(int S,
                                                              const double* M_in,
                                                              double* M_inv_out,
                                                              double& sign_out,
                                                              double& logabsdet_out) {
  double A[kMaxMetaStates * kMaxMetaStates];
  double Inv[kMaxMetaStates * kMaxMetaStates];
  for (int r = 0; r < S; ++r) {
    for (int c = 0; c < S; ++c) {
      A[r * S + c] = M_in[r * S + c];
      Inv[r * S + c] = (r == c) ? 1.0 : 0.0;
    }
  }

  double sgn = 1.0;
  double lad = 0.0;
  for (int k = 0; k < S; ++k) {
    int piv = k;
    double best = fabs(A[k * S + k]);
    for (int i = k + 1; i < S; ++i) {
      const double v = fabs(A[i * S + k]);
      if (v > best) {
        best = v;
        piv = i;
      }
    }
    if (!(best > 0.0) || !isfinite(best)) {
      sign_out = 0.0;
      logabsdet_out = -INFINITY;
      return false;
    }
    if (piv != k) {
      sgn = -sgn;
      for (int c = 0; c < S; ++c) {
        double t1 = A[k * S + c]; A[k * S + c] = A[piv * S + c]; A[piv * S + c] = t1;
        double t2 = Inv[k * S + c]; Inv[k * S + c] = Inv[piv * S + c]; Inv[piv * S + c] = t2;
      }
    }
    const double diag = A[k * S + k];
    if (diag < 0.0) sgn = -sgn;
    lad += log(best);
    const double inv_d = 1.0 / diag;
    for (int c = 0; c < S; ++c) {
      A[k * S + c] *= inv_d;
      Inv[k * S + c] *= inv_d;
    }
    for (int r = 0; r < S; ++r) {
      if (r == k) continue;
      const double f = A[r * S + k];
      if (f == 0.0) continue;
      for (int c = 0; c < S; ++c) {
        A[r * S + c] -= f * A[k * S + c];
        Inv[r * S + c] -= f * Inv[k * S + c];
      }
    }
  }
  if (M_inv_out != nullptr) {
    for (int idx = 0; idx < S * S; ++idx) M_inv_out[idx] = Inv[idx];
  }
  sign_out = sgn;
  logabsdet_out = lad;
  return true;
}

/// Slice replica `j` (`[B, D1]`) out of `[B, S * D1]` walkers (`d_R_concat`).
template <typename T>
__global__ void slice_replica_coords_kernel(std::size_t B,
                                            std::size_t S,
                                            std::size_t D1,
                                            std::size_t j,
                                            const T* R_concat,
                                            T* R_j_out) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t total = B * D1;
  if (idx >= total) return;
  const std::size_t b = idx / D1;
  const std::size_t d = idx % D1;
  R_j_out[idx] = R_concat[(b * S + j) * D1 + d];
}

template <typename T>
__global__ void total_ansatz_primal_and_cofactors_kernel(std::size_t B,
                                                         int S,
                                                         const T* s_ji_s_s_b,
                                                         const T* la_ji_s_s_b,
                                                         const T* upstream_w,
                                                         T* sign_out,
                                                         T* log_abs_out,
                                                         T* w_ji_s_s_b_out) {
  const std::size_t b = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (b >= B) return;

  double l_max = -INFINITY;
  for (int j = 0; j < S; ++j) {
    for (int i = 0; i < S; ++i) {
      const std::size_t off = (static_cast<std::size_t>(j * S + i)) * B + b;
      const double s = static_cast<double>(s_ji_s_s_b[off]);
      const double la = static_cast<double>(la_ji_s_s_b[off]);
      if (s != 0.0 && isfinite(la) && la > l_max) l_max = la;
    }
  }

  if (!isfinite(l_max)) {
    if (sign_out != nullptr) sign_out[b] = T(0);
    if (log_abs_out != nullptr) log_abs_out[b] = static_cast<T>(-INFINITY);
    if (w_ji_s_s_b_out != nullptr) {
      for (int idx = 0; idx < S * S; ++idx) {
        w_ji_s_s_b_out[static_cast<std::size_t>(idx) * B + b] = T(0);
      }
    }
    return;
  }

  double M[kMaxMetaStates * kMaxMetaStates];
  double M_inv[kMaxMetaStates * kMaxMetaStates];
  for (int j = 0; j < S; ++j) {
    for (int i = 0; i < S; ++i) {
      const std::size_t off = (static_cast<std::size_t>(j * S + i)) * B + b;
      const double s = static_cast<double>(s_ji_s_s_b[off]);
      const double la = static_cast<double>(la_ji_s_s_b[off]);
      M[j * S + i] = (s != 0.0 && isfinite(la)) ? (s * exp(la - l_max)) : 0.0;
    }
  }

  double sgn = 0.0, lad = -INFINITY;
  const bool ok = small_slogdet_and_inv_f64_dev(
      S, M, (w_ji_s_s_b_out != nullptr) ? M_inv : nullptr, sgn, lad);
  if (!ok) {
    if (sign_out != nullptr) sign_out[b] = T(0);
    if (log_abs_out != nullptr) log_abs_out[b] = static_cast<T>(-INFINITY);
    if (w_ji_s_s_b_out != nullptr) {
      for (int idx = 0; idx < S * S; ++idx) {
        w_ji_s_s_b_out[static_cast<std::size_t>(idx) * B + b] = T(0);
      }
    }
    return;
  }

  if (sign_out != nullptr) sign_out[b] = static_cast<T>(sgn);
  if (log_abs_out != nullptr) log_abs_out[b] = static_cast<T>(lad + static_cast<double>(S) * l_max);

  if (w_ji_s_s_b_out != nullptr) {
    const double up = (upstream_w != nullptr) ? static_cast<double>(upstream_w[b]) : 1.0;
    for (int j = 0; j < S; ++j) {
      for (int i = 0; i < S; ++i) {
        const double w_ji = M_inv[i * S + j] * M[j * S + i];
        w_ji_s_s_b_out[static_cast<std::size_t>(j * S + i) * B + b] = static_cast<T>(up * w_ji);
      }
    }
  }
}

template <typename T>
__global__ void total_ansatz_jet_combine_kernel(std::size_t B,
                                                int S,
                                                int D1,
                                                const T* s_ji_s_s_b,
                                                const T* la_ji_s_s_b,
                                                const T* g_ji_s_s_b_d1,
                                                const T* lap_ji_s_s_b,
                                                T* sign_out,
                                                T* log_abs_out,
                                                T* grad_r_out,
                                                T* lap_r_out) {
  const std::size_t b = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (b >= B) return;

  double l_max = -INFINITY;
  for (int j = 0; j < S; ++j) {
    for (int i = 0; i < S; ++i) {
      const std::size_t off = static_cast<std::size_t>(j * S + i) * B + b;
      const double s = static_cast<double>(s_ji_s_s_b[off]);
      const double la = static_cast<double>(la_ji_s_s_b[off]);
      if (s != 0.0 && isfinite(la) && la > l_max) l_max = la;
    }
  }

  if (!isfinite(l_max)) {
    if (sign_out != nullptr) sign_out[b] = T(0);
    if (log_abs_out != nullptr) log_abs_out[b] = static_cast<T>(-INFINITY);
    if (grad_r_out != nullptr) {
      for (int d = 0; d < S * D1; ++d) grad_r_out[b * static_cast<std::size_t>(S * D1) + d] = T(0);
    }
    if (lap_r_out != nullptr) lap_r_out[b] = T(0);
    return;
  }

  double M[kMaxMetaStates * kMaxMetaStates];
  double M_inv[kMaxMetaStates * kMaxMetaStates];
  for (int j = 0; j < S; ++j) {
    for (int i = 0; i < S; ++i) {
      const std::size_t off = static_cast<std::size_t>(j * S + i) * B + b;
      const double s = static_cast<double>(s_ji_s_s_b[off]);
      const double la = static_cast<double>(la_ji_s_s_b[off]);
      M[j * S + i] = (s != 0.0 && isfinite(la)) ? (s * exp(la - l_max)) : 0.0;
    }
  }

  double sgn = 0.0, lad = -INFINITY;
  if (!small_slogdet_and_inv_f64_dev(S, M, M_inv, sgn, lad)) {
    if (sign_out != nullptr) sign_out[b] = T(0);
    if (log_abs_out != nullptr) log_abs_out[b] = static_cast<T>(-INFINITY);
    if (grad_r_out != nullptr) {
      for (int d = 0; d < S * D1; ++d) grad_r_out[b * static_cast<std::size_t>(S * D1) + d] = T(0);
    }
    if (lap_r_out != nullptr) lap_r_out[b] = T(0);
    return;
  }

  if (sign_out != nullptr) sign_out[b] = static_cast<T>(sgn);
  if (log_abs_out != nullptr) log_abs_out[b] = static_cast<T>(lad + static_cast<double>(S) * l_max);

  double total_lap = 0.0;
  for (int j = 0; j < S; ++j) {
    for (int i = 0; i < S; ++i) {
      const double w_ji = M_inv[i * S + j] * M[j * S + i];
      if (w_ji != 0.0) {
        total_lap += w_ji * static_cast<double>(lap_ji_s_s_b[static_cast<std::size_t>(j * S + i) * B + b]);
      }
    }
    for (int d = 0; d < D1; ++d) {
      double gbar = 0.0;
      for (int i = 0; i < S; ++i) {
        const double w_ji = M_inv[i * S + j] * M[j * S + i];
        if (w_ji != 0.0) {
          const double gval = static_cast<double>(
              g_ji_s_s_b_d1[(static_cast<std::size_t>(j * S + i) * B + b) *
                                static_cast<std::size_t>(D1) +
                            static_cast<std::size_t>(d)]);
          gbar += w_ji * gval;
        }
      }
      if (grad_r_out != nullptr) {
        grad_r_out[(b * static_cast<std::size_t>(S) + static_cast<std::size_t>(j)) *
                       static_cast<std::size_t>(D1) +
                   static_cast<std::size_t>(d)] = static_cast<T>(gbar);
      }
      if (lap_r_out != nullptr) {
        for (int i = 0; i < S; ++i) {
          const double w_ji = M_inv[i * S + j] * M[j * S + i];
          if (w_ji != 0.0) {
            const double gval = static_cast<double>(
                g_ji_s_s_b_d1[(static_cast<std::size_t>(j * S + i) * B + b) *
                                  static_cast<std::size_t>(D1) +
                              static_cast<std::size_t>(d)]);
            const double diff = gval - gbar;
            total_lap += w_ji * diff * diff;
          }
        }
      }
    }
  }
  if (lap_r_out != nullptr) lap_r_out[b] = static_cast<T>(total_lap);
}

template <typename T>
__global__ void state_trace_combine_kernel(std::size_t B,
                                           int S,
                                           int D1,
                                           const T* s_jj_s_b,
                                           const T* la_jj_s_b,
                                           const T* g_jj_s_b_d1,
                                           const T* lap_jj_s_b,
                                           T* sign_out,
                                           T* log_abs_out,
                                           T* grad_r_out,
                                           T* lap_r_out) {
  const std::size_t b = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (b >= B) return;

  double sgn = 1.0;
  double lsum = 0.0;
  double laps = 0.0;
  for (int j = 0; j < S; ++j) {
    sgn *= static_cast<double>(s_jj_s_b[static_cast<std::size_t>(j) * B + b]);
    lsum += static_cast<double>(la_jj_s_b[static_cast<std::size_t>(j) * B + b]);
    if (lap_jj_s_b != nullptr) {
      laps += static_cast<double>(lap_jj_s_b[static_cast<std::size_t>(j) * B + b]);
    }
    if (grad_r_out != nullptr && g_jj_s_b_d1 != nullptr) {
      for (int d = 0; d < D1; ++d) {
        grad_r_out[(b * static_cast<std::size_t>(S) + static_cast<std::size_t>(j)) *
                       static_cast<std::size_t>(D1) +
                   static_cast<std::size_t>(d)] =
            g_jj_s_b_d1[(static_cast<std::size_t>(j) * B + b) * static_cast<std::size_t>(D1) +
                        static_cast<std::size_t>(d)];
      }
    }
  }
  if (sign_out != nullptr) sign_out[b] = static_cast<T>(sgn);
  if (log_abs_out != nullptr) log_abs_out[b] = static_cast<T>(lsum);
  if (lap_r_out != nullptr) lap_r_out[b] = static_cast<T>(laps);
}

template <typename T>
__global__ void solve_nes_local_energy_matrix_kernel(std::size_t B,
                                                     int S,
                                                     const T* s_ji_s_s_b,
                                                     const T* la_ji_s_s_b,
                                                     const T* el_ji_s_s_b,
                                                     T* trace_el_out,
                                                     T* E_mat_b_s_s_out,
                                                     double* diag_sum_s_out) {
  const std::size_t b = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (b >= B) return;

  double l_max = -INFINITY;
  for (int j = 0; j < S; ++j) {
    for (int i = 0; i < S; ++i) {
      const std::size_t off = static_cast<std::size_t>(j * S + i) * B + b;
      const double s = static_cast<double>(s_ji_s_s_b[off]);
      const double la = static_cast<double>(la_ji_s_s_b[off]);
      if (s != 0.0 && isfinite(la) && la > l_max) l_max = la;
    }
  }
  if (!isfinite(l_max)) l_max = 0.0;

  double Psi[kMaxMetaStates * kMaxMetaStates];
  double HPsi[kMaxMetaStates * kMaxMetaStates];
  double Psi_inv[kMaxMetaStates * kMaxMetaStates];
  for (int j = 0; j < S; ++j) {
    for (int i = 0; i < S; ++i) {
      const std::size_t off = static_cast<std::size_t>(j * S + i) * B + b;
      const double s = static_cast<double>(s_ji_s_s_b[off]);
      const double la = static_cast<double>(la_ji_s_s_b[off]);
      const double el = static_cast<double>(el_ji_s_s_b[off]);
      const double p = (s != 0.0 && isfinite(la)) ? (s * exp(la - l_max)) : 0.0;
      Psi[j * S + i] = p;
      HPsi[j * S + i] = isfinite(el) ? (el * p) : 0.0;
    }
  }

  double sgn = 0.0, lad = 0.0;
  const bool ok = small_slogdet_and_inv_f64_dev(S, Psi, Psi_inv, sgn, lad);
  double tr = 0.0;
  for (int r = 0; r < S; ++r) {
    for (int c = 0; c < S; ++c) {
      double val = 0.0;
      if (ok) {
        for (int k = 0; k < S; ++k) val += Psi_inv[r * S + k] * HPsi[k * S + c];
      }
      if (E_mat_b_s_s_out != nullptr) {
        E_mat_b_s_s_out[(b * static_cast<std::size_t>(S) + static_cast<std::size_t>(r)) *
                            static_cast<std::size_t>(S) +
                        static_cast<std::size_t>(c)] = static_cast<T>(val);
      }
      if (r == c) {
        tr += val;
        if (isfinite(val)) atomicAdd(diag_sum_s_out + r, val);
      }
    }
  }
  if (trace_el_out != nullptr) trace_el_out[b] = static_cast<T>(tr);
}

}  // namespace

template <typename T>
GpuTotalAnsatzWavefunction<T>::GpuTotalAnsatzWavefunction(std::shared_ptr<GpuWavefunction<T>> inner)
    : inner_(std::move(inner)),
      n_states_(inner_ ? inner_->num_states() : 0),
      meta_sys_(inner_ ? make_gpu_meta_system_spec(inner_->system(), inner_->num_states())
                       : SystemSpec{}) {
  if (!inner_ || n_states_ == 0 || n_states_ > static_cast<std::size_t>(kMaxMetaStates)) {
    throw std::invalid_argument("GpuTotalAnsatzWavefunction requires 1 <= num_states <= 16");
  }
}

template <typename T>
void GpuTotalAnsatzWavefunction<T>::eval_log_psi_batch(CudaContext& ctx,
                                                       std::size_t B,
                                                       const T* d_R_concat,
                                                       T* d_sign,
                                                       T* d_log_abs) const {
  if (B == 0) return;
  const std::size_t S = n_states_;
  const std::size_t D1 = inner_->system().coord_dim();

  DeviceArenaScope scope(ctx.arena());
  T* d_R_j = ctx.arena().alloc<T>(B * D1);
  T* d_s_ji = ctx.arena().alloc<T>(S * S * B);
  T* d_la_ji = ctx.arena().alloc<T>(S * S * B);

  for (std::size_t j = 0; j < S; ++j) {
    slice_replica_coords_kernel<T>
        <<<static_cast<unsigned int>((B * D1 + kThreads - 1) / kThreads), kThreads, 0,
           ctx.stream()>>>(B, S, D1, j, d_R_concat, d_R_j);
    inner_->eval_states_log_psi_batch(ctx, B, d_R_j, d_s_ji + j * S * B, d_la_ji + j * S * B);
  }

  total_ansatz_primal_and_cofactors_kernel<T>
      <<<static_cast<unsigned int>((B + kThreads - 1) / kThreads), kThreads, 0, ctx.stream()>>>(
          B, static_cast<int>(S), d_s_ji, d_la_ji, nullptr, d_sign, d_log_abs, nullptr);
}

template <typename T>
void GpuTotalAnsatzWavefunction<T>::eval_jet_batch(CudaContext& ctx,
                                                   std::size_t B,
                                                   const T* d_R_concat,
                                                   T* d_sign,
                                                   T* d_log_abs,
                                                   T* d_grad_r,
                                                   T* d_lap_r,
                                                   const T* d_metric_chol_LT) const {
  if (B == 0) return;
  const std::size_t S = n_states_;
  const std::size_t ne1 = inner_->system().num_electrons();
  const std::size_t D1 = inner_->system().coord_dim();

  DeviceArenaScope scope(ctx.arena());
  T* d_R_j = ctx.arena().alloc<T>(B * D1);
  T* d_chol_j = (d_metric_chol_LT != nullptr) ? ctx.arena().alloc<T>(B * ne1 * 9ULL) : nullptr;
  T* d_s_ji = ctx.arena().alloc<T>(S * S * B);
  T* d_la_ji = ctx.arena().alloc<T>(S * S * B);
  T* d_g_ji = ctx.arena().alloc<T>(S * S * B * D1);
  T* d_lap_ji = ctx.arena().alloc<T>(S * S * B);

  for (std::size_t j = 0; j < S; ++j) {
    slice_replica_coords_kernel<T>
        <<<static_cast<unsigned int>((B * D1 + kThreads - 1) / kThreads), kThreads, 0,
           ctx.stream()>>>(B, S, D1, j, d_R_concat, d_R_j);
    if (d_metric_chol_LT != nullptr) {
      slice_replica_coords_kernel<T>
          <<<static_cast<unsigned int>((B * ne1 * 9ULL + kThreads - 1) / kThreads), kThreads, 0,
             ctx.stream()>>>(B, S, ne1 * 9ULL, j, d_metric_chol_LT, d_chol_j);
    }
    inner_->eval_states_jet_batch(ctx, B, d_R_j, d_s_ji + j * S * B, d_la_ji + j * S * B,
                                  d_g_ji + j * S * B * D1, d_lap_ji + j * S * B, d_chol_j);
  }

  total_ansatz_jet_combine_kernel<T>
      <<<static_cast<unsigned int>((B + kThreads - 1) / kThreads), kThreads, 0, ctx.stream()>>>(
          B, static_cast<int>(S), static_cast<int>(D1), d_s_ji, d_la_ji, d_g_ji, d_lap_ji,
          d_sign, d_log_abs, d_grad_r, d_lap_r);
}

template <typename T>
void GpuTotalAnsatzWavefunction<T>::eval_param_grad_batch_view(
    CudaContext& ctx,
    std::size_t B,
    const T* d_R_concat,
    const T* d_walker_weights,
    T* d_grad_params_out,
    DeviceMatrixView<T> d_spring_O_out,
    DeviceKfacStats<T>* kfac_stats,
    T* d_sign_out,
    T* d_log_abs_out) const {
  if (B == 0) return;
  const std::size_t S = n_states_;
  const std::size_t D1 = inner_->system().coord_dim();
  const std::size_t P = num_params();

  DeviceArenaScope scope(ctx.arena());
  T* d_R_reps = ctx.arena().alloc<T>(S * B * D1);
  T* d_s_ji = ctx.arena().alloc<T>(S * S * B);
  T* d_la_ji = ctx.arena().alloc<T>(S * S * B);
  T* d_w_ji = ctx.arena().alloc<T>(S * S * B);
  T* d_unit_w = !d_spring_O_out.empty() ? ctx.arena().alloc<T>(S * S * B) : nullptr;

  for (std::size_t j = 0; j < S; ++j) {
    T* R_j = d_R_reps + j * B * D1;
    slice_replica_coords_kernel<T>
        <<<static_cast<unsigned int>((B * D1 + kThreads - 1) / kThreads), kThreads, 0,
           ctx.stream()>>>(B, S, D1, j, d_R_concat, R_j);
    inner_->eval_states_log_psi_batch(ctx, B, R_j, d_s_ji + j * S * B, d_la_ji + j * S * B);
  }

  const unsigned int b_blocks = static_cast<unsigned int>((B + kThreads - 1) / kThreads);
  total_ansatz_primal_and_cofactors_kernel<T><<<b_blocks, kThreads, 0, ctx.stream()>>>(
      B, static_cast<int>(S), d_s_ji, d_la_ji, d_walker_weights, d_sign_out, d_log_abs_out, d_w_ji);
  if (d_unit_w != nullptr) {
    total_ansatz_primal_and_cofactors_kernel<T><<<b_blocks, kThreads, 0, ctx.stream()>>>(
        B, static_cast<int>(S), d_s_ji, d_la_ji, nullptr, nullptr, nullptr, d_unit_w);
  }

  if (d_grad_params_out != nullptr && P > 0) {
    FERMINET_CUDA_CHECK(cudaMemsetAsync(d_grad_params_out, 0, P * sizeof(T), ctx.stream()));
  }
  if (!d_spring_O_out.empty()) {
    for (std::size_t b = 0; b < B; ++b) {
      FERMINET_CUDA_CHECK(cudaMemsetAsync(d_spring_O_out.row_ptr(b), 0, P * sizeof(T), ctx.stream()));
    }
  }

  T* d_tmp_g = (d_grad_params_out != nullptr && P > 0) ? ctx.arena().alloc<T>(P) : nullptr;
  DeviceMatrixView<T> o_tmp =
      !d_spring_O_out.empty() ? make_device_arena_matrix<T>(ctx.arena(), B, P, false, ctx.stream())
                              : DeviceMatrixView<T>{};

  for (std::size_t j = 0; j < S; ++j) {
    const T* R_j = d_R_reps + j * B * D1;
    for (std::size_t i = 0; i < S; ++i) {
      typename GpuWavefunction<T>::ScopedActiveState guard(*inner_, i);
      const T* w_slice = d_w_ji + (j * S + i) * B;
      inner_->eval_param_grad_batch_view(
          ctx, B, R_j, w_slice, d_tmp_g, o_tmp, (j == 0 && i == 0) ? kfac_stats : nullptr);
      if (d_tmp_g != nullptr) blas::axpy<T>(ctx, P, T(1), d_tmp_g, d_grad_params_out);
      if (!d_spring_O_out.empty()) {
        std::vector<T> h_uw(B);
        FERMINET_CUDA_CHECK(cudaMemcpyAsync(h_uw.data(), d_unit_w + (j * S + i) * B, B * sizeof(T),
                                            cudaMemcpyDeviceToHost, ctx.stream()));
        ctx.synchronize();
        for (std::size_t b = 0; b < B; ++b) {
          if (h_uw[b] != T(0)) {
            blas::axpy<T>(ctx, P, h_uw[b], o_tmp.row_ptr(b), d_spring_O_out.row_ptr(b));
          }
        }
      }
    }
  }
}

template <typename T>
GpuStateTraceWavefunction<T>::GpuStateTraceWavefunction(std::shared_ptr<GpuWavefunction<T>> inner)
    : inner_(std::move(inner)),
      n_states_(inner_ ? inner_->num_states() : 0),
      meta_sys_(inner_ ? make_gpu_meta_system_spec(inner_->system(), inner_->num_states())
                       : SystemSpec{}) {
  if (!inner_ || n_states_ == 0 || n_states_ > static_cast<std::size_t>(kMaxMetaStates)) {
    throw std::invalid_argument("GpuStateTraceWavefunction requires 1 <= num_states <= 16");
  }
}

template <typename T>
void GpuStateTraceWavefunction<T>::eval_log_psi_batch(CudaContext& ctx,
                                                      std::size_t B,
                                                      const T* d_R_concat,
                                                      T* d_sign,
                                                      T* d_log_abs) const {
  if (B == 0) return;
  const std::size_t S = n_states_;
  const std::size_t D1 = inner_->system().coord_dim();

  DeviceArenaScope scope(ctx.arena());
  T* d_R_j = ctx.arena().alloc<T>(B * D1);
  T* d_s_jj = ctx.arena().alloc<T>(S * B);
  T* d_la_jj = ctx.arena().alloc<T>(S * B);

  for (std::size_t j = 0; j < S; ++j) {
    slice_replica_coords_kernel<T>
        <<<static_cast<unsigned int>((B * D1 + kThreads - 1) / kThreads), kThreads, 0,
           ctx.stream()>>>(B, S, D1, j, d_R_concat, d_R_j);
    typename GpuWavefunction<T>::ScopedActiveState guard(*inner_, j);
    inner_->eval_log_psi_batch(ctx, B, d_R_j, d_s_jj + j * B, d_la_jj + j * B);
  }

  state_trace_combine_kernel<T>
      <<<static_cast<unsigned int>((B + kThreads - 1) / kThreads), kThreads, 0, ctx.stream()>>>(
          B, static_cast<int>(S), static_cast<int>(D1), d_s_jj, d_la_jj, nullptr, nullptr,
          d_sign, d_log_abs, nullptr, nullptr);
}

template <typename T>
void GpuStateTraceWavefunction<T>::eval_jet_batch(CudaContext& ctx,
                                                  std::size_t B,
                                                  const T* d_R_concat,
                                                  T* d_sign,
                                                  T* d_log_abs,
                                                  T* d_grad_r,
                                                  T* d_lap_r,
                                                  const T* d_metric_chol_LT) const {
  if (B == 0) return;
  const std::size_t S = n_states_;
  const std::size_t ne1 = inner_->system().num_electrons();
  const std::size_t D1 = inner_->system().coord_dim();

  DeviceArenaScope scope(ctx.arena());
  T* d_R_j = ctx.arena().alloc<T>(B * D1);
  T* d_chol_j = (d_metric_chol_LT != nullptr) ? ctx.arena().alloc<T>(B * ne1 * 9ULL) : nullptr;
  T* d_s_jj = ctx.arena().alloc<T>(S * B);
  T* d_la_jj = ctx.arena().alloc<T>(S * B);
  T* d_g_jj = ctx.arena().alloc<T>(S * B * D1);
  T* d_lap_jj = ctx.arena().alloc<T>(S * B);

  for (std::size_t j = 0; j < S; ++j) {
    slice_replica_coords_kernel<T>
        <<<static_cast<unsigned int>((B * D1 + kThreads - 1) / kThreads), kThreads, 0,
           ctx.stream()>>>(B, S, D1, j, d_R_concat, d_R_j);
    if (d_metric_chol_LT != nullptr) {
      slice_replica_coords_kernel<T>
          <<<static_cast<unsigned int>((B * ne1 * 9ULL + kThreads - 1) / kThreads), kThreads, 0,
             ctx.stream()>>>(B, S, ne1 * 9ULL, j, d_metric_chol_LT, d_chol_j);
    }
    typename GpuWavefunction<T>::ScopedActiveState guard(*inner_, j);
    inner_->eval_jet_batch(ctx, B, d_R_j, d_s_jj + j * B, d_la_jj + j * B,
                           d_g_jj + j * B * D1, d_lap_jj + j * B, d_chol_j);
  }

  state_trace_combine_kernel<T>
      <<<static_cast<unsigned int>((B + kThreads - 1) / kThreads), kThreads, 0, ctx.stream()>>>(
          B, static_cast<int>(S), static_cast<int>(D1), d_s_jj, d_la_jj, d_g_jj, d_lap_jj,
          d_sign, d_log_abs, d_grad_r, d_lap_r);
}

template <typename T>
void GpuStateTraceWavefunction<T>::eval_param_grad_batch_view(
    CudaContext& ctx,
    std::size_t B,
    const T* d_R_concat,
    const T* d_walker_weights,
    T* d_grad_params_out,
    DeviceMatrixView<T> d_spring_O_out,
    DeviceKfacStats<T>* kfac_stats,
    T* d_sign_out,
    T* d_log_abs_out) const {
  if (B == 0) return;
  const std::size_t S = n_states_;
  const std::size_t D1 = inner_->system().coord_dim();
  const std::size_t P = num_params();

  DeviceArenaScope scope(ctx.arena());
  T* d_R_j = ctx.arena().alloc<T>(B * D1);
  T* d_s_jj = (d_sign_out != nullptr || d_log_abs_out != nullptr) ? ctx.arena().alloc<T>(S * B) : nullptr;
  T* d_la_jj = (d_sign_out != nullptr || d_log_abs_out != nullptr) ? ctx.arena().alloc<T>(S * B) : nullptr;
  T* d_tmp_g = (d_grad_params_out != nullptr && P > 0) ? ctx.arena().alloc<T>(P) : nullptr;
  DeviceMatrixView<T> o_tmp =
      !d_spring_O_out.empty() ? make_device_arena_matrix<T>(ctx.arena(), B, P, false, ctx.stream())
                              : DeviceMatrixView<T>{};

  if (d_grad_params_out != nullptr && P > 0) {
    FERMINET_CUDA_CHECK(cudaMemsetAsync(d_grad_params_out, 0, P * sizeof(T), ctx.stream()));
  }
  if (!d_spring_O_out.empty()) {
    for (std::size_t b = 0; b < B; ++b) {
      FERMINET_CUDA_CHECK(cudaMemsetAsync(d_spring_O_out.row_ptr(b), 0, P * sizeof(T), ctx.stream()));
    }
  }

  for (std::size_t j = 0; j < S; ++j) {
    slice_replica_coords_kernel<T>
        <<<static_cast<unsigned int>((B * D1 + kThreads - 1) / kThreads), kThreads, 0,
           ctx.stream()>>>(B, S, D1, j, d_R_concat, d_R_j);
    typename GpuWavefunction<T>::ScopedActiveState guard(*inner_, j);
    inner_->eval_param_grad_batch_view(
        ctx, B, d_R_j, d_walker_weights, d_tmp_g, o_tmp, (j == 0) ? kfac_stats : nullptr,
        (d_s_jj != nullptr) ? (d_s_jj + j * B) : nullptr,
        (d_la_jj != nullptr) ? (d_la_jj + j * B) : nullptr);
    if (d_tmp_g != nullptr) blas::axpy<T>(ctx, P, T(1), d_tmp_g, d_grad_params_out);
    if (!d_spring_O_out.empty()) {
      for (std::size_t b = 0; b < B; ++b) {
        blas::axpy<T>(ctx, P, T(1), o_tmp.row_ptr(b), d_spring_O_out.row_ptr(b));
      }
    }
  }

  if (d_s_jj != nullptr) {
    state_trace_combine_kernel<T>
        <<<static_cast<unsigned int>((B + kThreads - 1) / kThreads), kThreads, 0, ctx.stream()>>>(
            B, static_cast<int>(S), static_cast<int>(D1), d_s_jj, d_la_jj, nullptr, nullptr,
            d_sign_out, d_log_abs_out, nullptr, nullptr);
  }
}

template <typename T>
GpuMultiStateEnergyStats eval_multistate_local_energy_cuda(CudaContext& ctx,
                                                           const GpuWavefunction<T>& base_wf,
                                                           const GpuLocalEnergy<T>& single_state_ham,
                                                           std::size_t B,
                                                           const T* d_R_b_x_sd,
                                                           std::uint64_t base_seed,
                                                           std::uint64_t step_idx,
                                                           T* d_trace_E_L_out,
                                                           T* d_E_mat_b_x_s_x_s_out) {
  const std::size_t S = base_wf.num_states();
  GpuMultiStateEnergyStats stats;
  stats.state_energies.assign(S, 0.0);
  if (B == 0 || S == 0) return stats;

  const std::size_t D1 = base_wf.system().coord_dim();
  DeviceArenaScope scope(ctx.arena());
  T* d_R_j = ctx.arena().alloc<T>(B * D1);
  T* d_s_ji = ctx.arena().alloc<T>(S * S * B);
  T* d_la_ji = ctx.arena().alloc<T>(S * S * B);
  T* d_el_ji = ctx.arena().alloc<T>(S * S * B);

  for (std::size_t j = 0; j < S; ++j) {
    slice_replica_coords_kernel<T>
        <<<static_cast<unsigned int>((B * D1 + kThreads - 1) / kThreads), kThreads, 0,
           ctx.stream()>>>(B, S, D1, j, d_R_b_x_sd, d_R_j);

    for (std::size_t i = 0; i < S; ++i) {
      typename GpuWavefunction<T>::ScopedActiveState guard(base_wf, i);
      const GpuJetBatchFn<T> jet_fn = [&base_wf](CudaContext& c, std::size_t bc, const T* dr,
                                                 T* ds, T* dla, T* dg, T* dlap, const T* dchol) {
        base_wf.eval_jet_batch(c, bc, dr, ds, dla, dg, dlap, dchol);
      };
      const GpuLogPsiBatchFn<T> log_fn = [&base_wf](CudaContext& c, std::size_t bc, const T* dr,
                                                    T* ds, T* dla) {
        base_wf.eval_log_psi_batch(c, bc, dr, ds, dla);
      };
      // IMPORTANT: pass identical `(base_seed, step_idx * S + j)` across all `i = 0..S-1` so any
      // NonlocalECP quadrature uses the SAME SO(3) rotation per configuration `R^{(j)}`!
      const std::size_t off = (j * S + i) * B;
      single_state_ham.eval_batch(ctx, B, d_R_j, jet_fn, log_fn, base_seed ^ 0x4E55ULL,
                                  step_idx * S + j, d_el_ji + off, d_s_ji + off, d_la_ji + off);
    }
  }

  double* d_diag_sum = ctx.arena().alloc_zero<double>(S, ctx.stream());
  solve_nes_local_energy_matrix_kernel<T>
      <<<static_cast<unsigned int>((B + kThreads - 1) / kThreads), kThreads, 0, ctx.stream()>>>(
          B, static_cast<int>(S), d_s_ji, d_la_ji, d_el_ji,
          d_trace_E_L_out, d_E_mat_b_x_s_x_s_out, d_diag_sum);

  std::vector<double> h_diag(S, 0.0);
  FERMINET_CUDA_CHECK(cudaMemcpyAsync(h_diag.data(), d_diag_sum, S * sizeof(double),
                                      cudaMemcpyDeviceToHost, ctx.stream()));
  ctx.synchronize();

  double tr_mean = 0.0;
  for (std::size_t s = 0; s < S; ++s) {
    stats.state_energies[s] = h_diag[s] / static_cast<double>(B);
    tr_mean += stats.state_energies[s];
  }
  stats.trace_mean = tr_mean;
  return stats;
}

template <typename T>
GpuEnergyOverlapAuxData GpuEnergyOverlapEvaluator<T>::evaluate(
    CudaContext& ctx,
    const GpuWavefunction<T>& base_wf,
    const GpuLocalEnergy<T>& single_state_ham,
    std::size_t B,
    const T* d_R_b_x_sd,
    std::uint64_t base_seed,
    std::uint64_t step_idx,
    T* d_trace_E_L_out,
    T* d_grad_params_out,
    DeviceKfacStats<T>* kfac_stats) const {
  const std::size_t S = base_wf.num_states();
  const std::size_t D1 = base_wf.system().coord_dim();
  const std::size_t P = base_wf.num_params();

  GpuEnergyOverlapAuxData aux;
  aux.state_energies.assign(S, 0.0);
  aux.state_variances.assign(S, 0.0);
  aux.mean_s_ij.resize({S, S}, true);
  if (B == 0 || S == 0) return aux;

  std::vector<double> w_arr = cfg_.overlap_weights;
  if (w_arr.empty()) {
    w_arr.resize(S);
    double wsum = 0.0;
    for (std::size_t i = 0; i < S; ++i) {
      w_arr[i] = 1.0 / (1.0 + static_cast<double>(i));
      wsum += w_arr[i];
    }
    for (std::size_t i = 0; i < S; ++i) w_arr[i] /= wsum;
  }

  DeviceArenaScope scope(ctx.arena());
  T* d_R_reps = ctx.arena().alloc<T>(S * B * D1);
  T* d_el_diag = ctx.arena().alloc<T>(S * B);
  T* d_s_ji = ctx.arena().alloc<T>(S * S * B);
  T* d_la_ji = ctx.arena().alloc<T>(S * S * B);

  for (std::size_t j = 0; j < S; ++j) {
    T* R_j = d_R_reps + j * B * D1;
    slice_replica_coords_kernel<T>
        <<<static_cast<unsigned int>((B * D1 + kThreads - 1) / kThreads), kThreads, 0,
           ctx.stream()>>>(B, S, D1, j, d_R_b_x_sd, R_j);

    // Diagonal local energy `(H psi_j)(R^{(j)}) / psi_j(R^{(j)})`
    {
      typename GpuWavefunction<T>::ScopedActiveState guard(base_wf, j);
      const GpuJetBatchFn<T> jet_fn = [&base_wf](CudaContext& c, std::size_t bc, const T* dr,
                                                 T* ds, T* dla, T* dg, T* dlap, const T* dchol) {
        base_wf.eval_jet_batch(c, bc, dr, ds, dla, dg, dlap, dchol);
      };
      const GpuLogPsiBatchFn<T> log_fn = [&base_wf](CudaContext& c, std::size_t bc, const T* dr,
                                                    T* ds, T* dla) {
        base_wf.eval_log_psi_batch(c, bc, dr, ds, dla);
      };
      single_state_ham.eval_batch(ctx, B, R_j, jet_fn, log_fn, base_seed ^ 0x7711ULL,
                                  step_idx * S + j, d_el_diag + j * B);
    }

    // All `i = 0..S-1` log_psi on `R^{(j)}`
    base_wf.eval_states_log_psi_batch(ctx, B, R_j, d_s_ji + j * S * B, d_la_ji + j * S * B);
  }

  std::vector<T> h_el(S * B), h_s(S * S * B), h_la(S * S * B);
  FERMINET_CUDA_CHECK(
      cudaMemcpyAsync(h_el.data(), d_el_diag, S * B * sizeof(T), cudaMemcpyDeviceToHost, ctx.stream()));
  FERMINET_CUDA_CHECK(cudaMemcpyAsync(h_s.data(), d_s_ji, S * S * B * sizeof(T),
                                      cudaMemcpyDeviceToHost, ctx.stream()));
  FERMINET_CUDA_CHECK(cudaMemcpyAsync(h_la.data(), d_la_ji, S * S * B * sizeof(T),
                                      cudaMemcpyDeviceToHost, ctx.stream()));
  ctx.synchronize();

  const double inv_b = 1.0 / static_cast<double>(B);
  core::Tensor<double> el_bs({B, S}, true);
  core::Tensor<double> sij_local({B, S, S}, true);

  for (std::size_t b = 0; b < B; ++b) {
    double tr_b = 0.0;
    for (std::size_t i = 0; i < S; ++i) {
      el_bs(b, i) = static_cast<double>(h_el[i * B + b]);
      tr_b += el_bs(b, i);
      const double sd = static_cast<double>(h_s[(i * S + i) * B + b]);
      const double ld = static_cast<double>(h_la[(i * S + i) * B + b]);
      for (std::size_t j = 0; j < S; ++j) {
        const double sj = static_cast<double>(h_s[(i * S + j) * B + b]);
        const double lj = static_cast<double>(h_la[(i * S + j) * B + b]);
        double val = 0.0;
        if (sd != 0.0 && sj != 0.0 && std::isfinite(ld) && std::isfinite(lj)) {
          val = (sj * sd) * std::exp(std::clamp(lj - ld, -300.0, 300.0));
        }
        sij_local(b, i, j) = val;
      }
    }
    if (d_trace_E_L_out != nullptr) {
      h_el[b] = static_cast<T>(tr_b);
    }
  }
  if (d_trace_E_L_out != nullptr) {
    FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_trace_E_L_out, h_el.data(), B * sizeof(T),
                                        cudaMemcpyHostToDevice, ctx.stream()));
  }

  double weighted_e = 0.0;
  for (std::size_t i = 0; i < S; ++i) {
    double se = 0.0;
    for (std::size_t b = 0; b < B; ++b) se += el_bs(b, i);
    const double mi = se * inv_b;
    aux.state_energies[i] = mi;
    weighted_e += mi * w_arr[i];
    double sv = 0.0;
    for (std::size_t b = 0; b < B; ++b) {
      const double df = el_bs(b, i) - mi;
      sv += df * df;
    }
    aux.state_variances[i] = sv * inv_b;
  }

  for (std::size_t i = 0; i < S; ++i) {
    for (std::size_t j = 0; j < S; ++j) {
      double ss = 0.0;
      for (std::size_t b = 0; b < B; ++b) ss += sij_local(b, i, j);
      aux.mean_s_ij(i, j) = ss * inv_b;
    }
  }

  double total_ov = 0.0;
  for (std::size_t i = 0; i < S; ++i) {
    for (std::size_t j = i + 1; j < S; ++j) {
      total_ov += aux.mean_s_ij(i, j) * aux.mean_s_ij(j, i);
    }
  }
  aux.penalty_loss = cfg_.overlap_penalty * total_ov;
  aux.loss = weighted_e + aux.penalty_loss;
  aux.weighted_clipped_energy = weighted_e;

  if (d_grad_params_out == nullptr && kfac_stats == nullptr) return aux;

  core::Tensor<double> energy_diff({B, S}, true);
  if (cfg_.clip_local_energy > 0.0) {
    double w_clip_e = 0.0;
    std::vector<double> col_in(B), col_diff(B);
    for (std::size_t j = 0; j < S; ++j) {
      for (std::size_t b = 0; b < B; ++b) col_in[b] = el_bs(b, j);
      const double cj = vmc::clip_local_values(
          col_in.data(), B, aux.state_energies[j], cfg_.clip_local_energy,
          cfg_.clip_from_median, cfg_.center_at_clipped_energy, col_diff.data());
      w_clip_e += cj * w_arr[j];
      for (std::size_t b = 0; b < B; ++b) energy_diff(b, j) = col_diff[b];
    }
    aux.weighted_clipped_energy = w_clip_e;
  } else {
    for (std::size_t b = 0; b < B; ++b) {
      for (std::size_t j = 0; j < S; ++j) energy_diff(b, j) = el_bs(b, j) - aux.state_energies[j];
    }
  }

  core::Tensor<double> ov_diff_mat({B, S, S}, true);
  core::Tensor<double> clipped_ov_center({S, S}, true);
  if (cfg_.clip_local_energy > 0.0) {
    std::vector<double> col_in(B), col_diff(B);
    for (std::size_t i = 0; i < S; ++i) {
      for (std::size_t j = 0; j < S; ++j) {
        for (std::size_t b = 0; b < B; ++b) col_in[b] = sij_local(b, i, j);
        clipped_ov_center(i, j) = vmc::clip_local_values(
            col_in.data(), B, aux.mean_s_ij(i, j), cfg_.clip_local_energy,
            cfg_.clip_from_median, cfg_.center_at_clipped_energy, col_diff.data());
        for (std::size_t b = 0; b < B; ++b) ov_diff_mat(b, i, j) = col_diff[b];
      }
    }
  } else {
    for (std::size_t b = 0; b < B; ++b) {
      for (std::size_t i = 0; i < S; ++i) {
        for (std::size_t j = 0; j < S; ++j) {
          ov_diff_mat(b, i, j) = sij_local(b, i, j) - aux.mean_s_ij(i, j);
        }
      }
    }
  }

  if (d_grad_params_out != nullptr && P > 0) {
    FERMINET_CUDA_CHECK(cudaMemsetAsync(d_grad_params_out, 0, P * sizeof(T), ctx.stream()));
  }
  T* d_w_j = ctx.arena().alloc<T>(B);
  T* d_tmp_g = (d_grad_params_out != nullptr && P > 0) ? ctx.arena().alloc<T>(P) : nullptr;
  std::vector<T> h_wj(B);

  for (std::size_t j = 0; j < S; ++j) {
    for (std::size_t b = 0; b < B; ++b) {
      double ov_j = 0.0;
      for (std::size_t i = 0; i < j; ++i) {
        const double factor_ij =
            (cfg_.clip_local_energy > 0.0) ? clipped_ov_center(i, j) : sij_local(b, i, j);
        ov_j += 2.0 * factor_ij * ov_diff_mat(b, j, i);
      }
      const double tang = w_arr[j] * energy_diff(b, j) + cfg_.overlap_penalty * ov_j;
      h_wj[b] = static_cast<T>(inv_b * tang);
    }
    FERMINET_CUDA_CHECK(
        cudaMemcpyAsync(d_w_j, h_wj.data(), B * sizeof(T), cudaMemcpyHostToDevice, ctx.stream()));

    typename GpuWavefunction<T>::ScopedActiveState guard(base_wf, j);
    base_wf.eval_param_grad_batch(ctx, B, d_R_reps + j * B * D1, d_w_j, d_tmp_g, nullptr,
                                  (j == 0) ? kfac_stats : nullptr);
    if (d_tmp_g != nullptr) blas::axpy<T>(ctx, P, T(1), d_tmp_g, d_grad_params_out);
  }
  ctx.synchronize();
  return aux;
}

// =============================================================================
// 6. Stage-3 GPU Post-Convergence Guiding, `<S^2>` & Rydberg Diagnostics
// =============================================================================

namespace {

template <typename T>
__global__ void guiding_log_psi_kernel(std::size_t B,
                                       double log_w,
                                       const T* s_psi,
                                       const T* la_psi,
                                       const T* s_phi,
                                       const T* la_phi,
                                       T* out_sign,
                                       T* out_la) {
  const std::size_t b = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (b >= B) return;
  const double sp = static_cast<double>(s_psi[b]);
  const double lp = static_cast<double>(la_psi[b]);
  const double sh = static_cast<double>(s_phi[b]);
  const double lh = static_cast<double>(la_phi[b]);

  const double t1 = (sp != 0.0 && isfinite(lp)) ? (2.0 * lp) : (-INFINITY);
  const double t2 = (sh != 0.0 && isfinite(lh)) ? (log_w + 2.0 * lh) : (-INFINITY);
  if (!isfinite(t1) && !isfinite(t2)) {
    if (out_sign != nullptr) out_sign[b] = T(0);
    if (out_la != nullptr) out_la[b] = static_cast<T>(-INFINITY);
    return;
  }
  const double m = fmax(t1, t2);
  const double s = (isfinite(t1) ? exp(t1 - m) : 0.0) + (isfinite(t2) ? exp(t2 - m) : 0.0);
  if (out_sign != nullptr) out_sign[b] = T(1);
  if (out_la != nullptr) out_la[b] = static_cast<T>(0.5 * (m + log(s)));
}

inline double logaddexp2_host(double a, double b) noexcept {
  if (!std::isfinite(a)) return b;
  if (!std::isfinite(b)) return a;
  const double m = std::max(a, b);
  return m + std::log(std::exp(a - m) + std::exp(b - m));
}

template <typename T>
DeviceBuffer<T> sample_gpu_chain_from_init(CudaContext& ctx,
                                           const SystemSpec& sys,
                                           const GpuLogPsiBatchFn<T>& log_fn,
                                           std::size_t n_samples,
                                           std::size_t n_walkers,
                                           const T* d_init_w_x_d,
                                           std::uint64_t seed,
                                           int burn_in_steps,
                                           int thin_steps,
                                           double step_size) {
  const std::size_t D = sys.coord_dim();
  DeviceBuffer<T> d_w(n_walkers * D);
  FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_w.data(), d_init_w_x_d, n_walkers * D * sizeof(T),
                                      cudaMemcpyDeviceToDevice, ctx.stream()));

  GpuSamplerOptions sopts;
  sopts.sampler.kernel = vmc::SamplerKernel::kRwmh;
  sopts.sampler.steps = 1;
  sopts.sampler.blocks = 1;
  sopts.sampler.adapt_mode = vmc::AdaptMode::kRobbinsMonro;
  sopts.sampler.target_pmove = 0.50;
  sopts.sampler.scale.use_nuclear_scale = !sys.atoms.empty();
  sopts.sampler.scale.scale_mode = vmc::ScaleMode::kHarmonic;
  GpuSampler<T> sampler(sys, sopts);

  GpuSamplerState<T> sstate;
  sstate.init(n_walkers, D, step_size, 0.0, 0.50);

  std::uint64_t sc = 0;
  for (int b = 0; b < std::max(0, burn_in_steps); ++b) {
    sampler.step(ctx, n_walkers, d_w.data(), sstate, log_fn, GpuJetBatchFn<T>{},
                 seed ^ 0x1010ULL, sc++, /*should_adapt=*/true, /*reuse_cached_psi=*/(b > 0));
  }

  DeviceBuffer<T> d_out(n_samples * D);
  const int n_thin = std::max(1, thin_steps);
  std::size_t cur = 0;
  while (cur < n_samples) {
    for (int t = 0; t < n_thin; ++t) {
      sampler.step(ctx, n_walkers, d_w.data(), sstate, log_fn, GpuJetBatchFn<T>{},
                   seed ^ 0x2020ULL, sc++, /*should_adapt=*/false, /*reuse_cached_psi=*/true);
    }
    const std::size_t take = std::min(n_walkers, n_samples - cur);
    FERMINET_CUDA_CHECK(cudaMemcpyAsync(
        d_out.data() + cur * D, d_w.data(), take * D * sizeof(T),
        cudaMemcpyDeviceToDevice, ctx.stream()));
    cur += take;
  }
  ctx.synchronize();
  return d_out;
}

}  // namespace

template <typename T>
GpuPostConvergenceReport evaluate_post_convergence_diagnostics_cuda(
    CudaContext& ctx,
    const GpuWavefunction<T>& wf,
    const GpuLocalEnergy<T>& ham,
    std::size_t init_batch_size,
    const T* d_init_walkers_b_x_d,
    const std::vector<GpuAnchorSpec<T>>& anchors,
    std::uint64_t seed,
    std::size_t n_energy_samples,
    std::size_t n_guide_samples,
    int burn_in_steps,
    int thin_steps,
    double step_size,
    const std::optional<vmc::PointGroupSymmetryConfig>& symmetry_config) {
  GpuPostConvergenceReport out;
  const SystemSpec& sys = wf.system();
  const std::size_t ne = sys.num_electrons();
  const std::size_t D = sys.coord_dim();
  if (init_batch_size == 0 || n_energy_samples == 0) return out;

  const GpuLogPsiBatchFn<T> psi_log_fn = [&wf](CudaContext& c, std::size_t bc, const T* dr,
                                               T* ds, T* dla) {
    wf.eval_log_psi_batch(c, bc, dr, ds, dla);
  };
  const GpuJetBatchFn<T> psi_jet_fn = [&wf](CudaContext& c, std::size_t bc, const T* dr, T* ds,
                                            T* dla, T* dg, T* dlap, const T* dchol) {
    wf.eval_jet_batch(c, bc, dr, ds, dla, dg, dlap, dchol);
  };

  // 1. Sample `n_energy_samples` thinned walkers from `|wf|^2` on GPU
  const std::size_t nw_e = std::min<std::size_t>(init_batch_size, std::max<std::size_t>(16, n_energy_samples));
  DeviceBuffer<T> d_psi_samples = sample_gpu_chain_from_init<T>(
      ctx, sys, psi_log_fn, n_energy_samples, nw_e, d_init_walkers_b_x_d,
      seed ^ 0xE001ULL, burn_in_steps, thin_steps, step_size);

  // 2. Evaluate `E_L`, `<S^2>`, Rydberg extent, and point-group symmetry diagnostics on GPU
  DeviceBuffer<T> d_el(n_energy_samples);
  DeviceBuffer<T> d_s_psi(n_energy_samples);
  DeviceBuffer<T> d_la_psi(n_energy_samples);
  ham.eval_batch(ctx, n_energy_samples, d_psi_samples.data(), psi_jet_fn, psi_log_fn,
                 seed ^ 0xE002ULL, 0ULL, d_el.data(), d_s_psi.data(), d_la_psi.data());

  std::vector<T> h_el_t(n_energy_samples), h_s_psi_t(n_energy_samples), h_la_psi_t(n_energy_samples);
  d_el.download(h_el_t.data(), n_energy_samples, ctx.stream());
  d_s_psi.download(h_s_psi_t.data(), n_energy_samples, ctx.stream());
  d_la_psi.download(h_la_psi_t.data(), n_energy_samples, ctx.stream());
  ctx.synchronize();

  // Signed log-domain Flyvbjerg-Petersen blocking on `E_L`
  std::vector<double> e_signs(n_energy_samples, 0.0), e_la(n_energy_samples, kNegInf);
  for (std::size_t i = 0; i < n_energy_samples; ++i) {
    const double ev = static_cast<double>(h_el_t[i]);
    if (ev != 0.0 && std::isfinite(ev)) {
      e_signs[i] = (ev > 0.0) ? 1.0 : -1.0;
      e_la[i] = std::log(std::abs(ev));
    }
  }
  out.report.final_energy = vmc::blocking_estimate_log_domain(e_signs.data(), e_la.data(), n_energy_samples);
  out.s2_mean = eval_s2_local_batch_cuda<T>(ctx, sys, psi_log_fn, n_energy_samples,
                                            d_psi_samples.data(), d_s_psi.data(), d_la_psi.data());
  out.report.rydberg_extent =
      eval_rydberg_extent_stats_cuda<T>(ctx, sys, n_energy_samples, d_psi_samples.data());

  if (symmetry_config.has_value() && symmetry_config->n_ops() > 0) {
    const auto& scfg = *symmetry_config;
    const std::size_t G = scfg.n_ops();
    std::vector<double> h_mats(9 * G), h_origs(3 * G);
    for (std::size_t g = 0; g < G; ++g) {
      const auto m = scfg.ops[g].orthogonal_matrix();
      const auto o = scfg.ops[g].resolved_origin(scfg.origin);
      std::memcpy(h_mats.data() + 9 * g, m.data(), 9 * sizeof(double));
      std::memcpy(h_origs.data() + 3 * g, o.data(), 3 * sizeof(double));
    }
    DeviceBuffer<double> d_m(9 * G), d_o(3 * G);
    d_m.upload(h_mats.data(), h_mats.size(), ctx.stream());
    d_o.upload(h_origs.data(), h_origs.size(), ctx.stream());

    DeviceBuffer<T> d_R_rot(G * n_energy_samples * D);
    DeviceBuffer<T> d_s_rot(G * n_energy_samples);
    DeviceBuffer<T> d_la_rot(G * n_energy_samples);
    const std::size_t tot_e = G * n_energy_samples * ne;
    transform_positions_batch_kernel<T>
        <<<static_cast<unsigned int>((tot_e + kThreads - 1) / kThreads), kThreads, 0, ctx.stream()>>>(
            n_energy_samples, static_cast<int>(ne), G, d_psi_samples.data(),
            d_m.data(), d_o.data(), /*shared_origin=*/false, d_R_rot.data());
    wf.eval_log_psi_batch(ctx, G * n_energy_samples, d_R_rot.data(), d_s_rot.data(), d_la_rot.data());

    std::vector<T> h_sr(G * n_energy_samples), h_lar(G * n_energy_samples);
    d_s_rot.download(h_sr.data(), h_sr.size(), ctx.stream());
    d_la_rot.download(h_lar.data(), h_lar.size(), ctx.stream());
    ctx.synchronize();

    vmc::PointGroupSymmetryReport srep;
    srep.point_group = scfg.point_group;
    srep.irrep = scfg.irrep;
    const int blk_sz = std::max(1, static_cast<int>(n_energy_samples / 32));
    for (std::size_t g = 0; g < G; ++g) {
      std::vector<double> o_val(n_energy_samples, -scfg.ops[g].target);
      std::vector<double> o_s(n_energy_samples, 0.0), o_la(n_energy_samples, kNegInf);
      for (std::size_t i = 0; i < n_energy_samples; ++i) {
        const double sb = static_cast<double>(h_s_psi_t[i]);
        const double lb = static_cast<double>(h_la_psi_t[i]);
        const double sg = static_cast<double>(h_sr[g * n_energy_samples + i]);
        const double lg = static_cast<double>(h_lar[g * n_energy_samples + i]);
        if (sb != 0.0 && sg != 0.0 && std::isfinite(lb) && std::isfinite(lg)) {
          double dlog = lg - lb;
          if (scfg.clip_log_ratio > 0.0) dlog = std::clamp(dlog, -scfg.clip_log_ratio, scfg.clip_log_ratio);
          else dlog = std::clamp(dlog, -300.0, 300.0);
          o_val[i] = (sb * sg) * std::exp(dlog);
          o_s[i] = sb * sg;
          o_la[i] = dlog;
        }
      }
      const auto est = vmc::blocking_estimate_log_domain(o_s.data(), o_la.data(), n_energy_samples, blk_sz, 2);
      double mean_o = 0.0;
      for (double v : o_val) mean_o += v;
      mean_o /= static_cast<double>(n_energy_samples);
      double var_o = 0.0, msd_o = 0.0;
      for (double v : o_val) {
        const double dm = v - mean_o;
        const double dc = v - scfg.ops[g].target;
        var_o += dm * dm;
        msd_o += dc * dc;
      }
      var_o /= static_cast<double>(n_energy_samples);
      msd_o /= static_cast<double>(n_energy_samples);

      vmc::PointGroupOpDiagnostic od;
      od.name = scfg.ops[g].name;
      od.target = scfg.ops[g].target;
      od.mean = mean_o;
      od.std_err = std::isfinite(est.std_err) ? est.std_err : std::sqrt(var_o / static_cast<double>(n_energy_samples));
      od.abs_err = std::abs(mean_o - scfg.ops[g].target);
      od.variance = var_o;
      od.target_msd = msd_o;
      srep.max_abs_err = std::max(srep.max_abs_err, od.abs_err);
      srep.max_target_msd = std::max(srep.max_target_msd, od.target_msd);
      srep.ops.push_back(std::move(od));
    }
    out.report.symmetry_report = std::move(srep);
  }

  // 3. Per-anchor Guided Overlap, Multiplier `mu_j^2`, and `delta_E_j` in VRAM
  bool all_have_delta_e = !anchors.empty();
  double sum_delta_e = 0.0;
  double sum_delta_e_var = 0.0;

  for (std::size_t j = 0; j < anchors.size(); ++j) {
    const auto& anc = anchors[j];
    if (!anc.phi_log_psi_fn || anc.cache.n_cache == 0 || n_guide_samples == 0) continue;

    vmc::AnchorDiagnostic ad;
    ad.name = anc.name;
    ad.penalty_lambda = anc.penalty_lambda;

    // Calibrate `log_w = 2 * median_pooled(ln|psi| - ln|Phi_j|)`
    const std::size_t n_cal = std::min<std::size_t>({n_energy_samples, anc.cache.n_cache, 512ULL});
    double log_w = 0.0;
    {
      DeviceArenaScope cscope(ctx.arena());
      T* d_sph1 = ctx.arena().alloc<T>(n_cal);
      T* d_lph1 = ctx.arena().alloc<T>(n_cal);
      T* d_sps2 = ctx.arena().alloc<T>(n_cal);
      T* d_lps2 = ctx.arena().alloc<T>(n_cal);
      anc.phi_log_psi_fn(ctx, n_cal, d_psi_samples.data(), d_sph1, d_lph1);
      wf.eval_log_psi_batch(ctx, n_cal, anc.cache.d_positions.data(), d_sps2, d_lps2);

      std::vector<T> h_lph1(n_cal), h_lps2(n_cal), h_lph2(n_cal);
      FERMINET_CUDA_CHECK(
          cudaMemcpyAsync(h_lph1.data(), d_lph1, n_cal * sizeof(T), cudaMemcpyDeviceToHost, ctx.stream()));
      FERMINET_CUDA_CHECK(
          cudaMemcpyAsync(h_lps2.data(), d_lps2, n_cal * sizeof(T), cudaMemcpyDeviceToHost, ctx.stream()));
      FERMINET_CUDA_CHECK(cudaMemcpyAsync(h_lph2.data(), anc.cache.d_log_abs_phi.data(),
                                          n_cal * sizeof(T), cudaMemcpyDeviceToHost, ctx.stream()));
      ctx.synchronize();
      std::vector<double> pooled;
      pooled.reserve(2 * n_cal);
      for (std::size_t i = 0; i < n_cal; ++i) {
        const double d1 = static_cast<double>(h_la_psi_t[i]) - static_cast<double>(h_lph1[i]);
        const double d2 = static_cast<double>(h_lps2[i]) - static_cast<double>(h_lph2[i]);
        if (std::isfinite(d1)) pooled.push_back(d1);
        if (std::isfinite(d2)) pooled.push_back(d2);
      }
      if (!pooled.empty()) log_w = 2.0 * vmc::exact_quantile(std::move(pooled), 0.5);
    }
    ad.guiding_log_w = log_w;

    const GpuLogPsiBatchFn<T> guide_log_fn =
        [&wf, &anc, log_w](CudaContext& c, std::size_t bc, const T* dr, T* ds_out, T* dla_out) {
          DeviceArenaScope gscope(c.arena());
          T* s_ps = c.arena().alloc<T>(bc);
          T* l_ps = c.arena().alloc<T>(bc);
          T* s_ph = c.arena().alloc<T>(bc);
          T* l_ph = c.arena().alloc<T>(bc);
          wf.eval_log_psi_batch(c, bc, dr, s_ps, l_ps);
          anc.phi_log_psi_fn(c, bc, dr, s_ph, l_ph);
          guiding_log_psi_kernel<T>
              <<<static_cast<unsigned int>((bc + kThreads - 1) / kThreads), kThreads, 0, c.stream()>>>(
                  bc, log_w, s_ps, l_ps, s_ph, l_ph, ds_out, dla_out);
        };

    // Mixed `50% psi + 50% Phi_j` initial walkers in VRAM
    const std::size_t nw_g = std::min<std::size_t>({std::max<std::size_t>(16, init_batch_size),
                                                    n_energy_samples, anc.cache.n_cache, n_guide_samples});
    const std::size_t nw_half = nw_g / 2;
    DeviceBuffer<T> d_ginit(nw_g * D);
    FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_ginit.data(), d_psi_samples.data(), nw_half * D * sizeof(T),
                                        cudaMemcpyDeviceToDevice, ctx.stream()));
    FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_ginit.data() + nw_half * D, anc.cache.d_positions.data(),
                                        (nw_g - nw_half) * D * sizeof(T),
                                        cudaMemcpyDeviceToDevice, ctx.stream()));

    DeviceBuffer<T> d_g1 = sample_gpu_chain_from_init<T>(
        ctx, sys, guide_log_fn, n_guide_samples, nw_g, d_ginit.data(),
        seed ^ (0x6100ULL + j), burn_in_steps, thin_steps, step_size);
    DeviceBuffer<T> d_g2 = sample_gpu_chain_from_init<T>(
        ctx, sys, guide_log_fn, n_guide_samples, nw_g, d_ginit.data(),
        seed ^ (0x7200ULL + j), burn_in_steps, thin_steps, step_size);

    auto eval_guided_chain = [&](const DeviceBuffer<T>& d_gs, std::uint64_t eseed, bool want_el,
                                 std::vector<double>& s_ov, std::vector<double>& la_ov,
                                 std::vector<double>& s_hov, std::vector<double>& la_hov,
                                 std::vector<double>& lw_psi, std::vector<double>& lw_phi) {
      DeviceArenaScope escope(ctx.arena());
      T* d_sp = ctx.arena().alloc<T>(n_guide_samples);
      T* d_lp = ctx.arena().alloc<T>(n_guide_samples);
      T* d_sh = ctx.arena().alloc<T>(n_guide_samples);
      T* d_lh = ctx.arena().alloc<T>(n_guide_samples);
      T* d_gel = want_el ? ctx.arena().alloc<T>(n_guide_samples) : nullptr;

      if (want_el) {
        ham.eval_batch(ctx, n_guide_samples, d_gs.data(), psi_jet_fn, psi_log_fn,
                       eseed, 0ULL, d_gel, d_sp, d_lp);
      } else {
        wf.eval_log_psi_batch(ctx, n_guide_samples, d_gs.data(), d_sp, d_lp);
      }
      anc.phi_log_psi_fn(ctx, n_guide_samples, d_gs.data(), d_sh, d_lh);

      std::vector<T> h_sp(n_guide_samples), h_lp(n_guide_samples), h_sh(n_guide_samples), h_lh(n_guide_samples);
      std::vector<T> h_gel(want_el ? n_guide_samples : 0);
      FERMINET_CUDA_CHECK(cudaMemcpyAsync(h_sp.data(), d_sp, n_guide_samples * sizeof(T),
                                          cudaMemcpyDeviceToHost, ctx.stream()));
      FERMINET_CUDA_CHECK(cudaMemcpyAsync(h_lp.data(), d_lp, n_guide_samples * sizeof(T),
                                          cudaMemcpyDeviceToHost, ctx.stream()));
      FERMINET_CUDA_CHECK(cudaMemcpyAsync(h_sh.data(), d_sh, n_guide_samples * sizeof(T),
                                          cudaMemcpyDeviceToHost, ctx.stream()));
      FERMINET_CUDA_CHECK(cudaMemcpyAsync(h_lh.data(), d_lh, n_guide_samples * sizeof(T),
                                          cudaMemcpyDeviceToHost, ctx.stream()));
      if (want_el) {
        FERMINET_CUDA_CHECK(cudaMemcpyAsync(h_gel.data(), d_gel, n_guide_samples * sizeof(T),
                                            cudaMemcpyDeviceToHost, ctx.stream()));
      }
      ctx.synchronize();

      s_ov.assign(n_guide_samples, 0.0);
      la_ov.assign(n_guide_samples, kNegInf);
      s_hov.assign(n_guide_samples, 0.0);
      la_hov.assign(n_guide_samples, kNegInf);
      lw_psi.assign(n_guide_samples, kNegInf);
      lw_phi.assign(n_guide_samples, kNegInf);

      const double e_star = out.report.final_energy.value;
      for (std::size_t m = 0; m < n_guide_samples; ++m) {
        const double sp = static_cast<double>(h_sp[m]);
        const double lp = static_cast<double>(h_lp[m]);
        const double sh = static_cast<double>(h_sh[m]);
        const double lh = static_cast<double>(h_lh[m]);
        const double t1 = (sp != 0.0 && std::isfinite(lp)) ? (2.0 * lp) : kNegInf;
        const double t2 = (sh != 0.0 && std::isfinite(lh)) ? (log_w + 2.0 * lh) : kNegInf;
        const double l_rho = logaddexp2_host(t1, t2);
        if (!std::isfinite(l_rho)) continue;
        if (std::isfinite(t1)) lw_psi[m] = t1 - l_rho;
        if (sh != 0.0 && std::isfinite(lh)) lw_phi[m] = 2.0 * lh - l_rho;
        if (sp != 0.0 && sh != 0.0 && std::isfinite(lp) && std::isfinite(lh)) {
          s_ov[m] = sp * sh;
          la_ov[m] = lp + lh - l_rho;
          if (want_el) {
            const double de = static_cast<double>(h_gel[m]) - e_star;
            if (de != 0.0 && std::isfinite(de)) {
              s_hov[m] = sp * sh * ((de > 0.0) ? 1.0 : -1.0);
              la_hov[m] = lp + lh + std::log(std::abs(de)) - l_rho;
            }
          }
        }
      }
    };

    std::vector<double> s_ov1, la_ov1, s_hov1, la_hov1, lw_psi1, lw_phi1;
    std::vector<double> s_ov2, la_ov2, s_hov2, la_hov2, lw_psi2, lw_phi2;
    eval_guided_chain(d_g1, seed ^ (0x8100ULL + j), /*want_el=*/true,
                      s_ov1, la_ov1, s_hov1, la_hov1, lw_psi1, lw_phi1);
    eval_guided_chain(d_g2, seed ^ (0x9200ULL + j), /*want_el=*/true,
                      s_ov2, la_ov2, s_hov2, la_hov2, lw_psi2, lw_phi2);

    ad.overlap.ratio_psi_chain =
        vmc::blocking_ratio_log_domain(s_ov1.data(), la_ov1.data(), lw_psi1.data(), n_guide_samples, 32);
    ad.overlap.ratio_phi_chain =
        vmc::blocking_ratio_log_domain(s_ov2.data(), la_ov2.data(), lw_phi2.data(), n_guide_samples, 32);
    ad.overlap.fidelity =
        vmc::product_of_independent_estimates(ad.overlap.ratio_psi_chain, ad.overlap.ratio_phi_chain);
    ad.overlap.signed_overlap_proxy =
        ad.overlap.ratio_phi_chain.sign * std::sqrt(std::max(ad.overlap.fidelity.value, 0.0));

    ad.multiplier.factor_psi_chain =
        vmc::blocking_ratio_log_domain(s_hov1.data(), la_hov1.data(), lw_psi1.data(), n_guide_samples, 32);
    ad.multiplier.factor_phi_chain =
        vmc::blocking_ratio_log_domain(s_hov2.data(), la_hov2.data(), lw_phi2.data(), n_guide_samples, 32);
    ad.multiplier.mu_squared =
        vmc::product_of_independent_estimates(ad.multiplier.factor_psi_chain, ad.multiplier.factor_phi_chain);
    const double mu_abs = std::sqrt(std::max(ad.multiplier.mu_squared.value, 0.0));
    ad.multiplier.mu_estimate = ad.multiplier.factor_phi_chain.sign * mu_abs;
    ad.multiplier.mu_std_err =
        (mu_abs > 1.0e-12) ? (ad.multiplier.mu_squared.std_err / (2.0 * mu_abs))
                           : std::sqrt(std::max(ad.multiplier.mu_squared.std_err, 0.0));

    if (anc.ref_energy.has_value()) {
      const double denom = out.report.final_energy.value - *anc.ref_energy;
      if (std::abs(denom) > 1.0e-8 && std::isfinite(ad.multiplier.mu_squared.value)) {
        const double mu2_pos = std::max(ad.multiplier.mu_squared.value, 0.0);
        const double f_anc = std::clamp(anc.anchor_fidelity_prior, 0.0, 1.0);
        const double de_j = -f_anc * mu2_pos / denom;
        const double de_se = f_anc * ad.multiplier.mu_squared.std_err / std::abs(denom);
        ad.delta_E_j = de_j;
        ad.delta_E_j_se = de_se;
        sum_delta_e += de_j;
        if (std::isfinite(de_se)) sum_delta_e_var += de_se * de_se;
      } else {
        all_have_delta_e = false;
      }
    } else {
      all_have_delta_e = false;
    }

    out.report.anchor_diagnostics.push_back(std::move(ad));
  }

  if (all_have_delta_e && !out.report.anchor_diagnostics.empty()) {
    out.report.total_delta_E_shift = sum_delta_e;
    out.report.total_delta_E_shift_se = std::sqrt(sum_delta_e_var);
    out.report.bias_corrected_energy = out.report.final_energy.value - sum_delta_e;
  }

  return out;
}

// =============================================================================
// Explicit Template Instantiations (`float` & `double`)
// =============================================================================

#define FERMINET_INSTANTIATE_CUDA_EXCITED(T)                                                      \
  template class GpuRefWavefunction<T>;                                                           \
  template struct GpuAnchorCache<T>;                                                              \
  template GpuAnchorCache<T> sample_gpu_anchor_cache<T>(                                          \
      CudaContext&, const SystemSpec&, const GpuLogPsiBatchFn<T>&, std::size_t, std::uint64_t,    \
      std::size_t, int, int, double, bool, const std::string&);                                   \
  template void clamp_jastrow_params_cuda<T>(CudaContext&, GpuWavefunction<T>&, double);          \
  template double pretrain_orbitals_from_ref_cuda<T>(                                             \
      CudaContext&, GpuWavefunction<T>&, const GpuRefWavefunction<T>&, const GpuAnchorCache<T>&,  \
      std::uint64_t, int, std::size_t, double, double);                                           \
  template double pretrain_to_reference_wf_cuda<T>(                                               \
      CudaContext&, GpuWavefunction<T>&, const GpuAnchorCache<T>&, std::uint64_t, int,            \
      std::size_t, double, double);                                                               \
  template class GpuSymmetryProjectedWavefunction<T>;                                             \
  template double eval_s2_local_batch_cuda<T>(                                                    \
      CudaContext&, const SystemSpec&, const GpuLogPsiBatchFn<T>&, std::size_t, const T*,         \
      const T*, const T*, T*, double);                                                            \
  template vmc::RydbergExtentStats eval_rydberg_extent_stats_cuda<T>(                             \
      CudaContext&, const SystemSpec&, std::size_t, const T*);                                    \
  template std::pair<double, double> clipped_signed_logmeanexp_cuda<T>(                           \
      CudaContext&, const T*, const T*, std::size_t, double, bool);                               \
  template struct GpuAnchorSpec<T>;                                                               \
  template class GpuBasisAnchoredEvaluator<T>;                                                    \
  template class GpuMaxMinEvaluator<T>;                                                           \
  template class GpuTotalAnsatzWavefunction<T>;                                                   \
  template class GpuStateTraceWavefunction<T>;                                                    \
  template GpuMultiStateEnergyStats eval_multistate_local_energy_cuda<T>(                         \
      CudaContext&, const GpuWavefunction<T>&, const GpuLocalEnergy<T>&, std::size_t, const T*,   \
      std::uint64_t, std::uint64_t, T*, T*);                                                      \
  template class GpuEnergyOverlapEvaluator<T>;                                                    \
  template GpuPostConvergenceReport evaluate_post_convergence_diagnostics_cuda<T>(                \
      CudaContext&, const GpuWavefunction<T>&, const GpuLocalEnergy<T>&, std::size_t, const T*,   \
      const std::vector<GpuAnchorSpec<T>>&, std::uint64_t, std::size_t, std::size_t, int, int,    \
      double, const std::optional<vmc::PointGroupSymmetryConfig>&);

FERMINET_INSTANTIATE_CUDA_EXCITED(float)
FERMINET_INSTANTIATE_CUDA_EXCITED(double)

#undef FERMINET_INSTANTIATE_CUDA_EXCITED

}  // namespace ferminet::cuda
