#include "ferminet/net/nodusformer.hpp"
#include "ferminet/net/pair_damping.hpp"
#include "ferminet/net/pair_rbf.hpp"

#include <algorithm>
#include <cassert>
#include <cctype>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_set>

#include "ferminet/core/jet.hpp"
#include "ferminet/core/linalg.hpp"
#include "ferminet/core/rng.hpp"
#include "ferminet/core/vjp.hpp"

namespace ferminet::net {

namespace {

constexpr double kRmsNormEps = 1e-5;
constexpr std::size_t kNumRbfPerSpin = kNfNumRbfPerSpin;  // 16
constexpr std::size_t kPairFeatDim = kNfPairFeatDim;      // 32

inline bool envelope_uses_signed_sigma(EnvelopeKind kind) noexcept {
  return kind == EnvelopeKind::kIsotropic || kind == EnvelopeKind::kBottleneck;
}

inline bool envelope_uses_pi_norm(EnvelopeKind kind) noexcept {
  return kind == EnvelopeKind::kIsotropic || kind == EnvelopeKind::kBottleneck;
}

inline std::size_t envelope_pi_cols(const EnvelopeSpec& spec, const EnvelopeChannelMeta& cm) noexcept {
  return (spec.cfg.kind == EnvelopeKind::kBottleneck) ? spec.cfg.bottleneck_nenv : cm.out_dim;
}

inline void apply_pi_rms_norm_cols(std::size_t na,
                                   std::size_t n_cols,
                                   const double* raw_pi,
                                   double* eff_pi) noexcept {
  if (na == 0 || n_cols == 0) return;
  const double inv_na = 1.0 / static_cast<double>(na);
  constexpr double eps = NodusFormerWavefunction::kEnvelopePiNormEps;
  for (std::size_t m = 0; m < n_cols; ++m) {
    double ms = 0.0;
    for (std::size_t I = 0; I < na; ++I) {
      const double v = raw_pi[I * n_cols + m];
      ms += v * v;
    }
    const double s = 1.0 / std::sqrt(ms * inv_na + eps);
    for (std::size_t I = 0; I < na; ++I) {
      eff_pi[I * n_cols + m] = raw_pi[I * n_cols + m] * s;
    }
  }
}

inline void apply_pi_rms_norm_vjp_cols(std::size_t na,
                                       std::size_t n_cols,
                                       const double* raw_pi,
                                       const double* g_eff,
                                       double* g_raw) noexcept {
  if (na == 0 || n_cols == 0) return;
  const double inv_na = 1.0 / static_cast<double>(na);
  constexpr double eps = NodusFormerWavefunction::kEnvelopePiNormEps;
  for (std::size_t m = 0; m < n_cols; ++m) {
    double ms = 0.0;
    for (std::size_t I = 0; I < na; ++I) {
      const double v = raw_pi[I * n_cols + m];
      ms += v * v;
    }
    const double s = 1.0 / std::sqrt(ms * inv_na + eps);
    double dot = 0.0;
    for (std::size_t I = 0; I < na; ++I) {
      const double pi_eff = raw_pi[I * n_cols + m] * s;
      dot += g_eff[I * n_cols + m] * pi_eff;
    }
    const double c = dot * inv_na;
    for (std::size_t I = 0; I < na; ++I) {
      const double pi_eff = raw_pi[I * n_cols + m] * s;
      g_raw[I * n_cols + m] = s * (g_eff[I * n_cols + m] - c * pi_eff);
    }
  }
}

inline double olr_det_target_rms(std::size_t d_a) noexcept {
  return (d_a > 0) ? (0.2 / std::sqrt(static_cast<double>(d_a))) : 0.2;
}

inline double lv_det_target_rms(std::size_t rank) noexcept {
  return (rank > 0) ? (1.0 / std::sqrt(static_cast<double>(rank))) : 1.0;
}

inline void apply_olr_det_rms_norm(std::size_t d_a,
                                   std::size_t k_tot,
                                   std::size_t rank,
                                   const double* raw_w,
                                   double* eff_w) noexcept {
  if (d_a == 0 || k_tot == 0 || rank == 0) return;
  const std::size_t mr = k_tot * rank;
  const double inv_n = 1.0 / static_cast<double>(d_a * rank);
  const double target = olr_det_target_rms(d_a);
  constexpr double eps = NodusFormerWavefunction::kLowrankHeadNormEps;
  for (std::size_t k = 0; k < k_tot; ++k) {
    double ms = 0.0;
    for (std::size_t i = 0; i < d_a; ++i) {
      const double* row = raw_w + i * mr + k * rank;
      for (std::size_t r = 0; r < rank; ++r) ms += row[r] * row[r];
    }
    const double s = target / std::sqrt(ms * inv_n + eps);
    for (std::size_t i = 0; i < d_a; ++i) {
      const double* src = raw_w + i * mr + k * rank;
      double* dst = eff_w + i * mr + k * rank;
      for (std::size_t r = 0; r < rank; ++r) dst[r] = src[r] * s;
    }
  }
}

inline void apply_olr_det_rms_norm_vjp_accum(std::size_t d_a,
                                             std::size_t k_tot,
                                             std::size_t rank,
                                             const double* raw_w,
                                             const double* g_eff,
                                             double* g_raw_accum,
                                             double* s_out = nullptr) noexcept {
  if (d_a == 0 || k_tot == 0 || rank == 0) return;
  const std::size_t mr = k_tot * rank;
  const double inv_n = 1.0 / static_cast<double>(d_a * rank);
  const double target = olr_det_target_rms(d_a);
  constexpr double eps = NodusFormerWavefunction::kLowrankHeadNormEps;
  for (std::size_t k = 0; k < k_tot; ++k) {
    double ms = 0.0;
    for (std::size_t i = 0; i < d_a; ++i) {
      const double* row = raw_w + i * mr + k * rank;
      for (std::size_t r = 0; r < rank; ++r) ms += row[r] * row[r];
    }
    const double inv_r = 1.0 / std::sqrt(ms * inv_n + eps);
    const double s = target * inv_r;
    if (s_out) s_out[k] = s;
    if (!g_raw_accum) continue;
    double dot = 0.0;
    for (std::size_t i = 0; i < d_a; ++i) {
      const double* r_row = raw_w + i * mr + k * rank;
      const double* g_row = g_eff + i * mr + k * rank;
      for (std::size_t r = 0; r < rank; ++r) dot += g_row[r] * (r_row[r] * inv_r);
    }
    const double c = dot * inv_n;
    for (std::size_t i = 0; i < d_a; ++i) {
      const double* r_row = raw_w + i * mr + k * rank;
      const double* g_row = g_eff + i * mr + k * rank;
      double* out_row = g_raw_accum + i * mr + k * rank;
      for (std::size_t r = 0; r < rank; ++r) {
        const double u = r_row[r] * inv_r;
        out_row[r] += s * (g_row[r] - c * u);
      }
    }
  }
}

inline void apply_lv_det_rms_norm(std::size_t k_tot,
                                  std::size_t rank,
                                  std::size_t ne,
                                  const double* raw_v,
                                  double* eff_v) noexcept {
  const std::size_t n = rank * ne;
  if (k_tot == 0 || n == 0) return;
  const double inv_n = 1.0 / static_cast<double>(n);
  const double target = lv_det_target_rms(rank);
  constexpr double eps = NodusFormerWavefunction::kLowrankHeadNormEps;
  for (std::size_t k = 0; k < k_tot; ++k) {
    const double* src = raw_v + k * n;
    double* dst = eff_v + k * n;
    double ms = 0.0;
    for (std::size_t j = 0; j < n; ++j) ms += src[j] * src[j];
    const double s = target / std::sqrt(ms * inv_n + eps);
    for (std::size_t j = 0; j < n; ++j) dst[j] = src[j] * s;
  }
}

inline void apply_lv_det_rms_norm_vjp_inplace(std::size_t k_tot,
                                              std::size_t rank,
                                              std::size_t ne,
                                              const double* raw_v,
                                              double* g_inout,
                                              double* s_out = nullptr) noexcept {
  const std::size_t n = rank * ne;
  if (k_tot == 0 || n == 0) return;
  const double inv_n = 1.0 / static_cast<double>(n);
  const double target = lv_det_target_rms(rank);
  constexpr double eps = NodusFormerWavefunction::kLowrankHeadNormEps;
  for (std::size_t k = 0; k < k_tot; ++k) {
    const double* src = raw_v + k * n;
    double* g = g_inout + k * n;
    double ms = 0.0;
    for (std::size_t j = 0; j < n; ++j) ms += src[j] * src[j];
    const double inv_r = 1.0 / std::sqrt(ms * inv_n + eps);
    const double s = target * inv_r;
    if (s_out) s_out[k] = s;
    double dot = 0.0;
    for (std::size_t j = 0; j < n; ++j) dot += g[j] * (src[j] * inv_r);
    const double c = dot * inv_n;
    for (std::size_t j = 0; j < n; ++j) {
      const double u = src[j] * inv_r;
      g[j] = s * (g[j] - c * u);
    }
  }
}

inline double eval_en_jastrow_primal(std::size_t N,
                                     std::size_t na,
                                     const double* en_params,
                                     core::ConstMatrixView r_ae) noexcept {
  if (N == 0 || na == 0) return 0.0;
  const double* c_arr = en_params;
  const double* alp_arr = en_params + na;
  constexpr double eps2 = NodusFormerWavefunction::kEnJastrowAlphaEps *
                          NodusFormerWavefunction::kEnJastrowAlphaEps;
  double sum = 0.0;
  for (std::size_t I = 0; I < na; ++I) {
    const double cI = c_arr[I];
    const double aI = std::sqrt(alp_arr[I] * alp_arr[I] + eps2);
    const double ca2 = cI * aI * aI;
    for (std::size_t i = 0; i < N; ++i) {
      sum += ca2 / (aI + r_ae(i, I));
    }
  }
  return sum;
}

inline void eval_en_jastrow_jet_accum(std::size_t N,
                                      std::size_t na,
                                      const double* en_params,
                                      const core::jet::JetView<double>* rae_locs,
                                      bool has_metric,
                                      double* j_grad,
                                      double& j_val,
                                      double& j_lap) noexcept {
  if (N == 0 || na == 0) return;
  const double* c_arr = en_params;
  const double* alp_arr = en_params + na;
  constexpr double eps2 = NodusFormerWavefunction::kEnJastrowAlphaEps *
                          NodusFormerWavefunction::kEnJastrowAlphaEps;
  constexpr double kTiny = 1e-30;
  for (std::size_t I = 0; I < na; ++I) {
    const double cI = c_arr[I];
    const double aI = std::sqrt(alp_arr[I] * alp_arr[I] + eps2);
    const double ca2 = cI * aI * aI;
    for (std::size_t i = 0; i < N; ++i) {
      const double r = rae_locs[i].val_matrix()(I, 0);
      const double inv_apr = 1.0 / (aI + r);
      j_val += ca2 * inv_apr;
      if (r > kTiny) {
        const double g0 = rae_locs[i].grad_matrix(0)(I, 0);
        const double g1 = rae_locs[i].grad_matrix(1)(I, 0);
        const double g2 = rae_locs[i].grad_matrix(2)(I, 0);
        const double f1 = -ca2 * inv_apr * inv_apr;
        j_grad[i * 3 + 0] += f1 * g0;
        j_grad[i * 3 + 1] += f1 * g1;
        j_grad[i * 3 + 2] += f1 * g2;
        const double inv_apr3 = inv_apr * inv_apr * inv_apr;
        if (!has_metric) {
          j_lap += (-2.0 * ca2 * aI * inv_apr3) / r;
        } else {
          const double r_lap = rae_locs[i].lap_matrix()(I, 0);
          const double gr2 = g0 * g0 + g1 * g1 + g2 * g2;
          j_lap += -ca2 * inv_apr3 * (aI * r_lap + (r * r_lap - 2.0 * gr2));
        }
      }
    }
  }
}

inline void eval_en_jastrow_vjp(std::size_t N,
                                std::size_t na,
                                std::size_t off_en,
                                std::size_t blk_en,
                                const double* en_params,
                                core::ConstMatrixView r_ae,
                                double* dp,
                                KfacBlockAccumulator* kfac_s,
                                core::Arena& arena) noexcept {
  if (N == 0 || na == 0) return;
  core::ArenaScope scope(arena);
  const double* c_arr = en_params;
  const double* alp_arr = en_params + na;
  constexpr double eps2 = NodusFormerWavefunction::kEnJastrowAlphaEps *
                          NodusFormerWavefunction::kEnJastrowAlphaEps;
  double* den_local = kfac_s ? arena.alloc<double>(2 * na) : nullptr;
  for (std::size_t I = 0; I < na; ++I) {
    const double cI = c_arr[I];
    const double alpI = alp_arr[I];
    const double aI = std::sqrt(alpI * alpI + eps2);
    const double a2 = aI * aI;
    const double c_alp = cI * alpI;
    double dc = 0.0;
    double dalp = 0.0;
    for (std::size_t i = 0; i < N; ++i) {
      const double r = r_ae(i, I);
      const double inv_apr = 1.0 / (aI + r);
      dc += a2 * inv_apr;
      dalp += c_alp * (aI + 2.0 * r) * (inv_apr * inv_apr);
    }
    if (dp) {
      dp[off_en + I] += dc;
      dp[off_en + na + I] += dalp;
    }
    if (den_local) {
      den_local[I] = dc;
      den_local[na + I] = dalp;
    }
  }
  if (den_local && kfac_s) {
    kfac_s->accumulate_diagonal(blk_en, den_local, nullptr, 2 * na);
  }
}

inline double eval_sigma_eff(double s, double sigma_min) noexcept {
  if (sigma_min <= 0.0) return s;
  constexpr double beta = NodusFormerWavefunction::kEnvelopeSigmaSoftplusBeta;
  const double x = beta * (s - sigma_min);
  const double sp = (x > 0.0) ? (x + std::log1p(std::exp(-x))) : std::log1p(std::exp(x));
  return sigma_min + sp / beta;
}

inline double eval_sigma_eff_deriv(double s, double sigma_min) noexcept {
  if (sigma_min <= 0.0) return 1.0;
  constexpr double beta = NodusFormerWavefunction::kEnvelopeSigmaSoftplusBeta;
  const double x = beta * (s - sigma_min);
  if (x >= 0.0) {
    const double ex = std::exp(-x);
    return 1.0 / (1.0 + ex);
  }
  const double ex = std::exp(x);
  return ex / (1.0 + ex);
}

class EnvParamTransformKfacProxy final : public KfacBlockAccumulator {
 public:
  EnvParamTransformKfacProxy(KfacBlockAccumulator* inner,
                             bool scale_sigma,
                             std::size_t blk_sigma,
                             const double* raw_sigma,
                             double sigma_min,
                             bool norm_pi,
                             std::size_t blk_pi,
                             const double* raw_pi,
                             std::size_t na,
                             std::size_t pi_cols,
                             core::Arena& arena) noexcept
      : inner_(inner),
        scale_sigma_(scale_sigma),
        blk_sigma_(blk_sigma),
        raw_sigma_(raw_sigma),
        sigma_min_(sigma_min),
        norm_pi_(norm_pi),
        blk_pi_(blk_pi),
        raw_pi_(raw_pi),
        na_(na),
        pi_cols_(pi_cols),
        arena_(arena) {}

  void accumulate_dense(std::size_t block_idx,
                        core::ConstMatrixView A,
                        bool append_one,
                        core::ConstMatrixView G_re,
                        core::ConstMatrixView G_im) override {
    inner_->accumulate_dense(block_idx, A, append_one, G_re, G_im);
  }

  void accumulate_qmc_blocked_dense(std::size_t block_idx,
                                    std::size_t atom_idx,
                                    core::ConstMatrixView ae_atom,
                                    core::ConstMatrixView dY_re,
                                    core::ConstMatrixView dY_im = {}) override {
    inner_->accumulate_qmc_blocked_dense(block_idx, atom_idx, ae_atom, dY_re, dY_im);
  }

  void accumulate_diagonal(std::size_t block_idx,
                           const double* grad_re,
                           const double* grad_im,
                           std::size_t size) override {
    if (scale_sigma_ && block_idx == blk_sigma_) {
      core::ArenaScope scope(arena_);
      double* scaled_re = grad_re ? arena_.alloc<double>(size) : nullptr;
      double* scaled_im = grad_im ? arena_.alloc<double>(size) : nullptr;
      for (std::size_t i = 0; i < size; ++i) {
        const double deriv = eval_sigma_eff_deriv(raw_sigma_[i], sigma_min_);
        if (scaled_re) scaled_re[i] = grad_re[i] * deriv;
        if (scaled_im) scaled_im[i] = grad_im[i] * deriv;
      }
      inner_->accumulate_diagonal(block_idx, scaled_re, scaled_im, size);
      return;
    }
    if (norm_pi_ && block_idx == blk_pi_ && size == na_ * pi_cols_) {
      core::ArenaScope scope(arena_);
      double* proj_re = grad_re ? arena_.alloc<double>(size) : nullptr;
      double* proj_im = grad_im ? arena_.alloc<double>(size) : nullptr;
      if (proj_re) apply_pi_rms_norm_vjp_cols(na_, pi_cols_, raw_pi_, grad_re, proj_re);
      if (proj_im) apply_pi_rms_norm_vjp_cols(na_, pi_cols_, raw_pi_, grad_im, proj_im);
      inner_->accumulate_diagonal(block_idx, proj_re, proj_im, size);
      return;
    }
    inner_->accumulate_diagonal(block_idx, grad_re, grad_im, size);
  }

 private:
  KfacBlockAccumulator* inner_;
  bool scale_sigma_;
  std::size_t blk_sigma_;
  const double* raw_sigma_;
  double sigma_min_;
  bool norm_pi_;
  std::size_t blk_pi_;
  const double* raw_pi_;
  std::size_t na_;
  std::size_t pi_cols_;
  core::Arena& arena_;
};

// Evaluate 16 smooth C^infinity RBF values (and optionally d1, d2 wrt u = r^2).
inline void eval_rbf_16(double u, bool core_rbf, double* vals, double* d1 = nullptr, double* d2 = nullptr) noexcept {
  if (core_rbf) {
    for (int k = 0; k < static_cast<int>(kNumRbfPerSpin); ++k) {
      eval_rbf_single_hd<double, true>(k, u, vals[k], d1 ? &d1[k] : nullptr, d2 ? &d2[k] : nullptr);
    }
  } else {
    for (int k = 0; k < static_cast<int>(kNumRbfPerSpin); ++k) {
      eval_rbf_single_hd<double, false>(k, u, vals[k], d1 ? &d1[k] : nullptr, d2 ? &d2[k] : nullptr);
    }
  }
}

// Primal RMSNorm: y = scale * x * rsqrt(mean(x^2) + eps)
void apply_rmsnorm_primal(core::ConstMatrixView X,
                          const double* scale,
                          core::MatrixView<double> Y) noexcept {
  const std::size_t T = X.rows();
  const std::size_t C = X.cols();
  const double inv_c = 1.0 / static_cast<double>(C);
  for (std::size_t t = 0; t < T; ++t) {
    const double* xr = X.row_ptr(t);
    double* yr = Y.row_ptr(t);
    double ms = 0.0;
    for (std::size_t c = 0; c < C; ++c) ms += xr[c] * xr[c];
    const double s = 1.0 / std::sqrt(ms * inv_c + kRmsNormEps);
    for (std::size_t c = 0; c < C; ++c) yr[c] = scale[c] * xr[c] * s;
  }
}

// Exact Forward-Laplacian RMSNorm for any JetView (5-plane 1e or full (3N+2)-plane).
// Supports in-place `X.data() == Y.data()` and computes `sum_ag` in a single cache-friendly pass!
void apply_rmsnorm_jet(core::jet::ConstJetView X,
                       const double* scale,
                       core::jet::JetView<double> Y,
                       core::Arena& arena) noexcept {
  core::ArenaScope scope(arena);
  const std::size_t D = X.coord_dim();
  const std::size_t T = X.num_tokens();
  const std::size_t C = X.channels();
  const double inv_c = 1.0 / static_cast<double>(C);

  double* y_unit = arena.alloc<double>(C);
  double* sum_ag = arena.alloc<double>(C);

  for (std::size_t t = 0; t < T; ++t) {
    const double* x = X.val_matrix().row_ptr(t);
    const double* lx = X.lap_matrix().row_ptr(t);
    double* y_out = Y.val_matrix().row_ptr(t);
    double* ly_out = Y.lap_matrix().row_ptr(t);

    double ms = 0.0;
    for (std::size_t c = 0; c < C; ++c) ms += x[c] * x[c];
    const double s = 1.0 / std::sqrt(ms * inv_c + kRmsNormEps);

    double beta = 0.0;
    for (std::size_t c = 0; c < C; ++c) {
      const double yu = x[c] * s;
      y_unit[c] = yu;
      y_out[c] = scale[c] * yu;
      beta += yu * lx[c];
      sum_ag[c] = 0.0;
    }
    beta *= inv_c;

    double sum_quad = 0.0;
    for (std::size_t k = 0; k < D; ++k) {
      const double* gk = X.grad_matrix(k).row_ptr(t);
      double a = 0.0;
      double g2 = 0.0;
      for (std::size_t c = 0; c < C; ++c) {
        a += y_unit[c] * gk[c];
        g2 += gk[c] * gk[c];
      }
      a *= inv_c;
      g2 *= inv_c;
      sum_quad += 3.0 * a * a - g2;

      double* dyk = Y.grad_matrix(k).row_ptr(t);
      for (std::size_t c = 0; c < C; ++c) {
        const double g = gk[c];
        sum_ag[c] += a * g;
        dyk[c] = scale[c] * s * (g - y_unit[c] * a);
      }
    }

    const double s2 = s * s;
    for (std::size_t c = 0; c < C; ++c) {
      const double lu =
          s * (lx[c] - y_unit[c] * beta) + s2 * (y_unit[c] * sum_quad - 2.0 * sum_ag[c]);
      ly_out[c] = scale[c] * lu;
    }
  }
}

// Reverse-mode VJP of RMSNorm: y = scale * (x * s), s = rsqrt(mean(x^2) + eps)
void apply_rmsnorm_vjp(core::ConstMatrixView X,
                       const double* scale,
                       core::ConstMatrixView dY,
                       core::MatrixView<double> dX,
                       double* dscale,
                       bool accumulate_dx,
                       KfacBlockAccumulator* kfac_acc,
                       std::size_t blk_scale,
                       core::Arena& arena) noexcept {
  core::ArenaScope scope(arena);
  const std::size_t T = X.rows();
  const std::size_t C = X.cols();
  const double inv_c = 1.0 / static_cast<double>(C);
  double* ds_local = kfac_acc ? arena.alloc<double>(C) : nullptr;
  if (ds_local) std::memset(ds_local, 0, C * sizeof(double));

  for (std::size_t t = 0; t < T; ++t) {
    const double* xr = X.row_ptr(t);
    const double* dyr = dY.row_ptr(t);
    double* dxr = dX.row_ptr(t);

    double ms = 0.0;
    for (std::size_t c = 0; c < C; ++c) ms += xr[c] * xr[c];
    const double s = 1.0 / std::sqrt(ms * inv_c + kRmsNormEps);

    double dot = 0.0;
    for (std::size_t c = 0; c < C; ++c) {
      const double yu = xr[c] * s;
      const double ds = dyr[c] * yu;
      if (dscale) dscale[c] += ds;
      if (ds_local) ds_local[c] += ds;
      dot += (dyr[c] * scale[c]) * yu;
    }
    const double coeff = dot * inv_c;
    for (std::size_t c = 0; c < C; ++c) {
      const double yu = xr[c] * s;
      const double val = s * (dyr[c] * scale[c] - yu * coeff);
      dxr[c] = accumulate_dx ? (dxr[c] + val) : val;
    }
  }
  if (kfac_acc) {
    kfac_acc->accumulate_diagonal(blk_scale, ds_local, nullptr, C);
  }
}

// Primal pair-biased multi-head attention:
// Q: [N, H * qk_dim] (pre-scaled by 1/sqrt(qk_dim)), K: [N, H * qk_dim],
// V: [N, H * v_dim], bias: [N * N, H], out: [N, H * v_dim] (overwritten or accumulated).
void eval_biased_attention_primal(core::ConstMatrixView Q,
                                  core::ConstMatrixView K,
                                  core::ConstMatrixView V,
                                  core::ConstMatrixView bias,
                                  std::size_t H,
                                  std::size_t qk_dim,
                                  std::size_t v_dim,
                                  core::MatrixView<double> out,
                                  bool accum_out,
                                  double* probs_h_n_n_out,
                                  core::Arena& arena,
                                  const double* accepted_logits = nullptr,
                                  double* saved_logits = nullptr,
                                  std::size_t electron = 0) noexcept {
  core::ArenaScope scope(arena);
  const std::size_t N = Q.rows();
  const std::size_t d_v = H * v_dim;
  if (!accum_out) {
    for (std::size_t i = 0; i < N; ++i) std::memset(out.row_ptr(i), 0, d_v * sizeof(double));
  }
  double* logits = arena.alloc<double>(N);
  for (std::size_t h = 0; h < H; ++h) {
    const std::size_t qh0 = h * qk_dim;
    const std::size_t vh0 = h * v_dim;
    for (std::size_t i = 0; i < N; ++i) {
      const double* qi = Q.row_ptr(i) + qh0;
      // A changed key affects every softmax row. Restore the unchanged logits, then
      // replace the whole moved query row or just the moved key column.
      const auto offset = (h * N + i) * N;
      const bool column_only = accepted_logits && i != electron;
      if (column_only) std::copy_n(accepted_logits + offset, N, logits);
      const auto begin = column_only ? electron : 0;
      const auto end = column_only ? electron + 1 : N;
      for (std::size_t j = begin; j < end; ++j) {
        const double* kj = K.row_ptr(j) + qh0;
        const auto pair = accepted_logits ? (column_only ? i : j) : i * N + j;
        double dot = bias(pair, h);
        for (std::size_t m = 0; m < qk_dim; ++m) dot += qi[m] * kj[m];
        logits[j] = dot;
      }
      if (saved_logits) {
        if (!accepted_logits) {
          std::copy_n(logits, N, saved_logits + offset);
        } else if (column_only) {
          saved_logits[(2 * h + 1) * N + i] = logits[electron];
        } else {
          std::copy_n(logits, N, saved_logits + 2 * h * N);
        }
      }
      const double max_z = *std::max_element(logits, logits + N);
      double sum_e = 0.0;
      for (std::size_t j = 0; j < N; ++j) {
        logits[j] = std::exp(logits[j] - max_z);
        sum_e += logits[j];
      }
      const double inv_s = 1.0 / sum_e;
      double* oi = out.row_ptr(i) + vh0;
      for (std::size_t j = 0; j < N; ++j) {
        const double p = logits[j] * inv_s;
        if (probs_h_n_n_out) probs_h_n_n_out[(h * N + i) * N + j] = p;
        const double* vj = V.row_ptr(j) + vh0;
        for (std::size_t d = 0; d < v_dim; ++d) oi[d] += p * vj[d];
      }
    }
  }
}

// Reverse-mode VJP of pair-biased multi-head attention from cached softmax probs P [H, N, N].
// Accumulates into dQ, dK, dV, dBias (which must be zeroed or valid prior to call).
void eval_biased_attention_vjp(core::ConstMatrixView Q,
                               core::ConstMatrixView K,
                               core::ConstMatrixView V,
                               const double* P_h_n_n,
                               core::ConstMatrixView dOut,
                               std::size_t H,
                               std::size_t qk_dim,
                               std::size_t v_dim,
                               core::MatrixView<double> dQ,
                               core::MatrixView<double> dK,
                               core::MatrixView<double> dV,
                               core::MatrixView<double> dBias,
                               core::Arena& arena) noexcept {
  core::ArenaScope scope(arena);
  const std::size_t N = Q.rows();
  double* dP = arena.alloc<double>(N);
  for (std::size_t h = 0; h < H; ++h) {
    const std::size_t qh0 = h * qk_dim;
    const std::size_t vh0 = h * v_dim;
    for (std::size_t i = 0; i < N; ++i) {
      const double* p_row = P_h_n_n + (h * N + i) * N;
      const double* doi = dOut.row_ptr(i) + vh0;
      double dot_p = 0.0;
      for (std::size_t j = 0; j < N; ++j) {
        const double* vj = V.row_ptr(j) + vh0;
        double dp = 0.0;
        for (std::size_t d = 0; d < v_dim; ++d) {
          dp += doi[d] * vj[d];
          dV(j, vh0 + d) += p_row[j] * doi[d];
        }
        dP[j] = dp;
        dot_p += p_row[j] * dp;
      }
      const double* qi = Q.row_ptr(i) + qh0;
      double* dqi = dQ.row_ptr(i) + qh0;
      for (std::size_t j = 0; j < N; ++j) {
        const double dz = p_row[j] * (dP[j] - dot_p);
        dBias(i * N + j, h) += dz;
        const double* kj = K.row_ptr(j) + qh0;
        double* dkj = dK.row_ptr(j) + qh0;
        for (std::size_t m = 0; m < qk_dim; ++m) {
          dqi[m] += dz * kj[m];
          dkj[m] += dz * qi[m];
        }
      }
    }
  }
}

// Pair metric derivatives for v = R[j] - R[i]:
// Returns J_i[c][a] = d v_a / d r~_{i, c}, J_j[c][a] = d v_a / d r~_{j, c}.
inline void get_pair_jacobians(std::size_t i,
                               std::size_t j,
                               const double* metric_chol_LT,
                               double Ji[3][3],
                               double Jj[3][3]) noexcept {
  if (!metric_chol_LT) {
    for (int c = 0; c < 3; ++c) {
      for (int a = 0; a < 3; ++a) {
        Ji[c][a] = (c == a) ? -1.0 : 0.0;
        Jj[c][a] = (c == a) ? 1.0 : 0.0;
      }
    }
  } else {
    // metric_chol_LT stores N_e blocks of 3x3 row-major L_e where (L_e)_{a, c} = d r_{e, a} / d r~_{e, c}
    const double* Li = metric_chol_LT + i * 9;
    const double* Lj = metric_chol_LT + j * 9;
    for (int c = 0; c < 3; ++c) {
      for (int a = 0; a < 3; ++a) {
        Ji[c][a] = -Li[a * 3 + c];
        Jj[c][a] = Lj[a * 3 + c];
      }
    }
  }
}

// Evaluate 8-plane (coord_dim = 6: planes 0..2 = electron i, planes 3..5 = electron j)
// pair-sparse smooth RBF features [N*N, 32] exploiting unordered pair symmetry `i < j` (2x fewer exp/pow!).
void build_pair_rbf_8plane_jet(core::ConstMatrixView R_ne3,
                               const std::vector<double>& spins,
                               const double* metric_chol_LT,
                               bool core_rbf,
                               core::jet::JetView<double> pair_rbf_8p) noexcept {
  const std::size_t N = R_ne3.rows();
  pair_rbf_8p.set_zero();
  double vals[kNumRbfPerSpin], d1[kNumRbfPerSpin], d2[kNumRbfPerSpin];
  double Ji[3][3], Jj[3][3];

  for (std::size_t i = 0; i < N; ++i) {
    for (std::size_t j = i + 1; j < N; ++j) {
      const std::size_t p_ij = i * N + j;
      const std::size_t p_ji = j * N + i;
      const double vx = R_ne3(j, 0) - R_ne3(i, 0);
      const double vy = R_ne3(j, 1) - R_ne3(i, 1);
      const double vz = R_ne3(j, 2) - R_ne3(i, 2);
      const double v[3] = {vx, vy, vz};
      const double u = vx * vx + vy * vy + vz * vz;
      eval_rbf_16(u, core_rbf, vals, d1, d2);

      get_pair_jacobians(i, j, metric_chol_LT, Ji, Jj);
      double du_i[3] = {0.0, 0.0, 0.0};
      double du_j[3] = {0.0, 0.0, 0.0};
      double du_lap = 0.0;
      double du_sq = 0.0;
      for (int c = 0; c < 3; ++c) {
        double gi = 0.0, gj = 0.0;
        for (int a = 0; a < 3; ++a) {
          gi += v[a] * Ji[c][a];
          gj += v[a] * Jj[c][a];
          du_lap += 2.0 * (Ji[c][a] * Ji[c][a] + Jj[c][a] * Jj[c][a]);
        }
        du_i[c] = 2.0 * gi;
        du_j[c] = 2.0 * gj;
        du_sq += du_i[c] * du_i[c] + du_j[c] * du_j[c];
      }

      const std::size_t ch_off = (spins[i] * spins[j] > 0.0) ? 0 : kNumRbfPerSpin;
      double* vp_ij = pair_rbf_8p.val_matrix().row_ptr(p_ij) + ch_off;
      double* lp_ij = pair_rbf_8p.lap_matrix().row_ptr(p_ij) + ch_off;
      double* vp_ji = pair_rbf_8p.val_matrix().row_ptr(p_ji) + ch_off;
      double* lp_ji = pair_rbf_8p.lap_matrix().row_ptr(p_ji) + ch_off;
      for (std::size_t m = 0; m < kNumRbfPerSpin; ++m) {
        const double vm = vals[m];
        const double lm = d1[m] * du_lap + d2[m] * du_sq;
        vp_ij[m] = vm;
        vp_ji[m] = vm;
        lp_ij[m] = lm;
        lp_ji[m] = lm;
      }
      for (int c = 0; c < 3; ++c) {
        double* gip_ij = pair_rbf_8p.grad_matrix(static_cast<std::size_t>(c)).row_ptr(p_ij) + ch_off;
        double* gjp_ij = pair_rbf_8p.grad_matrix(static_cast<std::size_t>(3 + c)).row_ptr(p_ij) + ch_off;
        double* gip_ji = pair_rbf_8p.grad_matrix(static_cast<std::size_t>(c)).row_ptr(p_ji) + ch_off;
        double* gjp_ji = pair_rbf_8p.grad_matrix(static_cast<std::size_t>(3 + c)).row_ptr(p_ji) + ch_off;
        for (std::size_t m = 0; m < kNumRbfPerSpin; ++m) {
          const double gi_m = du_i[c] * d1[m];
          const double gj_m = du_j[c] * d1[m];
          gip_ij[m] = gi_m;
          gjp_ij[m] = gj_m;
          gip_ji[m] = gj_m;
          gjp_ji[m] = gi_m;
        }
      }
    }
  }
}

// Sparse-qk (5-plane q, k, v) + pair-sparse (8-plane b) multi-head attention Forward-Laplacian
// into full (3N+2)-plane output `out` [N, H * v_dim]. Exact port of `_sparse_qk_bias_attention_forward_laplacian`.
void sparse_qk_bias_attention_jet(core::jet::ConstJetView q_5p,
                                  core::jet::ConstJetView k_5p,
                                  core::jet::ConstJetView v_5p,
                                  core::jet::ConstJetView b_8p,
                                  std::size_t H,
                                  std::size_t qk_dim,
                                  std::size_t v_dim,
                                  core::jet::JetView<double> out,
                                  core::Arena& arena) noexcept {
  core::ArenaScope scope(arena);
  const std::size_t N = q_5p.num_tokens();
  out.set_zero();

  double* s_arr = arena.alloc<double>(N);
  double* dqk = arena.alloc<double>(3 * N);
  double* qdk = arena.alloc<double>(3 * N);
  double* dqk_c = arena.alloc<double>(3 * N);
  double* lz = arena.alloc<double>(N);
  double* inner = arena.alloc<double>(N);
  double* ls = arena.alloc<double>(N);
  double* o_row = arena.alloc<double>(v_dim);

  for (std::size_t h = 0; h < H; ++h) {
    const std::size_t qh0 = h * qk_dim;
    const std::size_t vh0 = h * v_dim;

    for (std::size_t i = 0; i < N; ++i) {
      const double* qix = q_5p.val_matrix().row_ptr(i) + qh0;
      const double* qil = q_5p.lap_matrix().row_ptr(i) + qh0;
      const double* qig[3] = {
          q_5p.grad_matrix(0).row_ptr(i) + qh0,
          q_5p.grad_matrix(1).row_ptr(i) + qh0,
          q_5p.grad_matrix(2).row_ptr(i) + qh0,
      };

      // Logits z_ij & softmax s_ij
      double max_z = -1e300;
      for (std::size_t j = 0; j < N; ++j) {
        const double* kjx = k_5p.val_matrix().row_ptr(j) + qh0;
        double z = b_8p.val_matrix()(i * N + j, h);
        for (std::size_t m = 0; m < qk_dim; ++m) z += qix[m] * kjx[m];
        s_arr[j] = z;
        if (z > max_z) max_z = z;
      }
      double sum_e = 0.0;
      for (std::size_t j = 0; j < N; ++j) {
        s_arr[j] = std::exp(s_arr[j] - max_z);
        sum_e += s_arr[j];
      }
      const double inv_sum = 1.0 / sum_e;
      for (std::size_t j = 0; j < N; ++j) s_arr[j] *= inv_sum;

      // Primal output o_i
      std::memset(o_row, 0, v_dim * sizeof(double));
      for (std::size_t j = 0; j < N; ++j) {
        const double sij = s_arr[j];
        const double* vjx = v_5p.val_matrix().row_ptr(j) + vh0;
        for (std::size_t d = 0; d < v_dim; ++d) o_row[d] += sij * vjx[d];
      }
      std::memcpy(out.val_matrix().row_ptr(i) + vh0, o_row, v_dim * sizeof(double));

      // dqk[c, j] (e == i), qdk[c, j] (e == j), and lz[j]
      for (std::size_t j = 0; j < N; ++j) {
        const std::size_t p = i * N + j;
        const double* kjx = k_5p.val_matrix().row_ptr(j) + qh0;
        const double* kjl = k_5p.lap_matrix().row_ptr(j) + qh0;
        double lzj = b_8p.lap_matrix()(p, h);
        for (std::size_t m = 0; m < qk_dim; ++m) lzj += qil[m] * kjx[m] + qix[m] * kjl[m];

        for (int c = 0; c < 3; ++c) {
          const double* kjg = k_5p.grad_matrix(static_cast<std::size_t>(c)).row_ptr(j) + qh0;
          double d_q = b_8p.grad_matrix(static_cast<std::size_t>(c))(p, h);
          double d_k = b_8p.grad_matrix(static_cast<std::size_t>(3 + c))(p, h);
          for (std::size_t m = 0; m < qk_dim; ++m) {
            d_q += qig[c][m] * kjx[m];
            d_k += qix[m] * kjg[m];
            if (j == i) lzj += 2.0 * qig[c][m] * kjg[m];
          }
          dqk[c * N + j] = d_q;
          qdk[c * N + j] = d_k;
        }
        lz[j] = lzj;
      }

      // Center dqk along j: dqk_c = dqk - sum_m s_im dqk_im
      for (int c = 0; c < 3; ++c) {
        double mean_dq = 0.0;
        for (std::size_t j = 0; j < N; ++j) mean_dq += s_arr[j] * dqk[c * N + j];
        for (std::size_t j = 0; j < N; ++j) dqk_c[c * N + j] = dqk[c * N + j] - mean_dq;
      }

      // Softmax quadratic term d_quad & ls
      double sum_s2_qdk2 = 0.0;
      for (std::size_t j = 0; j < N; ++j) {
        const double q2 = qdk[0 * N + j] * qdk[0 * N + j] +
                          qdk[1 * N + j] * qdk[1 * N + j] +
                          qdk[2 * N + j] * qdk[2 * N + j];
        sum_s2_qdk2 += s_arr[j] * s_arr[j] * q2;
      }
      const double s_ii = s_arr[i];
      double mean_inner = 0.0;
      for (std::size_t j = 0; j < N; ++j) {
        const double q2 = qdk[0 * N + j] * qdk[0 * N + j] +
                          qdk[1 * N + j] * qdk[1 * N + j] +
                          qdk[2 * N + j] * qdk[2 * N + j];
        const double dqc2 = dqk_c[0 * N + j] * dqk_c[0 * N + j] +
                            dqk_c[1 * N + j] * dqk_c[1 * N + j] +
                            dqk_c[2 * N + j] * dqk_c[2 * N + j];
        double cross = 0.0;
        for (int c = 0; c < 3; ++c) {
          cross += dqk_c[c * N + j] * (-s_ii * qdk[c * N + i]);
          if (j == i) cross += dqk_c[c * N + i] * qdk[c * N + i];
        }
        const double dq = (1.0 - 2.0 * s_arr[j]) * q2 + sum_s2_qdk2 + dqc2 + 2.0 * cross;
        inner[j] = lz[j] + dq;
        mean_inner += s_arr[j] * inner[j];
      }
      for (std::size_t j = 0; j < N; ++j) ls[j] = s_arr[j] * (inner[j] - mean_inner);

      // First derivative do[e*3+c, i, h, d]
      for (std::size_t e = 0; e < N; ++e) {
        const double* vex = v_5p.val_matrix().row_ptr(e) + vh0;
        const double sie = s_arr[e];
        for (int c = 0; c < 3; ++c) {
          const double s_q = sie * qdk[c * N + e];
          const double* veg = v_5p.grad_matrix(static_cast<std::size_t>(c)).row_ptr(e) + vh0;
          double* dst = out.grad_matrix(e * 3 + static_cast<std::size_t>(c)).row_ptr(i) + vh0;
          for (std::size_t d = 0; d < v_dim; ++d) {
            dst[d] += s_q * (vex[d] - o_row[d]) + sie * veg[d];
          }
        }
      }
      // Diagonal e == i contribution from dqk_c
      for (int c = 0; c < 3; ++c) {
        double* dst = out.grad_matrix(i * 3 + static_cast<std::size_t>(c)).row_ptr(i) + vh0;
        for (std::size_t j = 0; j < N; ++j) {
          const double w = s_arr[j] * dqk_c[c * N + j];
          const double* vjx = v_5p.val_matrix().row_ptr(j) + vh0;
          for (std::size_t d = 0; d < v_dim; ++d) dst[d] += w * vjx[d];
        }
      }

      // Laplacian lo[i, h, d]
      double* l_dst = out.lap_matrix().row_ptr(i) + vh0;
      for (std::size_t j = 0; j < N; ++j) {
        const double sij = s_arr[j];
        const double lsj = ls[j];
        const double* vjx = v_5p.val_matrix().row_ptr(j) + vh0;
        const double* vjl = v_5p.lap_matrix().row_ptr(j) + vh0;
        for (std::size_t d = 0; d < v_dim; ++d) l_dst[d] += lsj * vjx[d] + sij * vjl[d];
        for (int c = 0; c < 3; ++c) {
          double c_diag = (1.0 - sij) * qdk[c * N + j];
          if (j == i) c_diag += dqk_c[c * N + i];
          const double w2 = 2.0 * sij * c_diag;
          const double* vjg = v_5p.grad_matrix(static_cast<std::size_t>(c)).row_ptr(j) + vh0;
          for (std::size_t d = 0; d < v_dim; ++d) l_dst[d] += w2 * vjg[d];
        }
      }
    }
  }
}

// Sparse-QK (5-plane q, k) + pair-sparse (8-plane b) + Dense-V (full (3N+2)-plane v)
// multi-head attention Forward-Laplacian into full (3N+2)-plane output `out` [N, H * v_dim].
// Exact O(H N^2 (d_qk + d_v) + 3 H N^3 d_v) with ZERO (3N, H, N, N) allocation!
void sparse_qk_dense_v_bias_attention_jet(core::jet::ConstJetView q_5p,
                                          core::jet::ConstJetView k_5p,
                                          core::jet::ConstJetView v_full,
                                          core::jet::ConstJetView b_8p,
                                          std::size_t H,
                                          std::size_t qk_dim,
                                          std::size_t v_dim,
                                          core::jet::JetView<double> out,
                                          core::Arena& arena) noexcept {
  core::ArenaScope scope(arena);
  const std::size_t N = q_5p.num_tokens();
  out.set_zero();

  double* s_arr = arena.alloc<double>(N);
  double* dqk = arena.alloc<double>(3 * N);
  double* qdk = arena.alloc<double>(3 * N);
  double* dqk_c = arena.alloc<double>(3 * N);
  double* lz = arena.alloc<double>(N);
  double* inner = arena.alloc<double>(N);
  double* ls = arena.alloc<double>(N);
  double* o_row = arena.alloc<double>(v_dim);
  double* do_q_diag = arena.alloc<double>(3 * v_dim);
  double* s_dv_vec = arena.alloc<double>(v_dim);
  double* cross_q = arena.alloc<double>(v_dim);
  double* cross_k = arena.alloc<double>(v_dim);

  for (std::size_t h = 0; h < H; ++h) {
    const std::size_t qh0 = h * qk_dim;
    const std::size_t vh0 = h * v_dim;

    for (std::size_t i = 0; i < N; ++i) {
      const double* qix = q_5p.val_matrix().row_ptr(i) + qh0;
      const double* qil = q_5p.lap_matrix().row_ptr(i) + qh0;
      const double* qig[3] = {
          q_5p.grad_matrix(0).row_ptr(i) + qh0,
          q_5p.grad_matrix(1).row_ptr(i) + qh0,
          q_5p.grad_matrix(2).row_ptr(i) + qh0,
      };

      // 1. Logits z_ij & softmax s_ij
      double max_z = -1e300;
      for (std::size_t j = 0; j < N; ++j) {
        const double* kjx = k_5p.val_matrix().row_ptr(j) + qh0;
        double z = b_8p.val_matrix()(i * N + j, h);
        for (std::size_t m = 0; m < qk_dim; ++m) z += qix[m] * kjx[m];
        s_arr[j] = z;
        if (z > max_z) max_z = z;
      }
      double sum_e = 0.0;
      for (std::size_t j = 0; j < N; ++j) {
        s_arr[j] = std::exp(s_arr[j] - max_z);
        sum_e += s_arr[j];
      }
      const double inv_sum = 1.0 / sum_e;
      for (std::size_t j = 0; j < N; ++j) s_arr[j] *= inv_sum;

      // 2. Primal output o_i = sum_j s_ij * v_j
      std::memset(o_row, 0, v_dim * sizeof(double));
      for (std::size_t j = 0; j < N; ++j) {
        const double sij = s_arr[j];
        const double* vjx = v_full.val_matrix().row_ptr(j) + vh0;
        for (std::size_t d = 0; d < v_dim; ++d) o_row[d] += sij * vjx[d];
      }
      std::memcpy(out.val_matrix().row_ptr(i) + vh0, o_row, v_dim * sizeof(double));

      // 3. Sparse logit Jet: dqk (e == i), qdk (e == j), lz, dqk_c, ls
      for (std::size_t j = 0; j < N; ++j) {
        const std::size_t p = i * N + j;
        const double* kjx = k_5p.val_matrix().row_ptr(j) + qh0;
        const double* kjl = k_5p.lap_matrix().row_ptr(j) + qh0;
        double lzj = b_8p.lap_matrix()(p, h);
        for (std::size_t m = 0; m < qk_dim; ++m) lzj += qil[m] * kjx[m] + qix[m] * kjl[m];

        for (int c = 0; c < 3; ++c) {
          const double* kjg = k_5p.grad_matrix(static_cast<std::size_t>(c)).row_ptr(j) + qh0;
          double d_q = b_8p.grad_matrix(static_cast<std::size_t>(c))(p, h);
          double d_k = b_8p.grad_matrix(static_cast<std::size_t>(3 + c))(p, h);
          for (std::size_t m = 0; m < qk_dim; ++m) {
            d_q += qig[c][m] * kjx[m];
            d_k += qix[m] * kjg[m];
            if (j == i) lzj += 2.0 * qig[c][m] * kjg[m];
          }
          dqk[c * N + j] = d_q;
          qdk[c * N + j] = d_k;
        }
        lz[j] = lzj;
      }

      for (int c = 0; c < 3; ++c) {
        double mean_dq = 0.0;
        for (std::size_t j = 0; j < N; ++j) mean_dq += s_arr[j] * dqk[c * N + j];
        for (std::size_t j = 0; j < N; ++j) dqk_c[c * N + j] = dqk[c * N + j] - mean_dq;
      }

      double sum_s2_qdk2 = 0.0;
      for (std::size_t j = 0; j < N; ++j) {
        const double q2 = qdk[0 * N + j] * qdk[0 * N + j] +
                          qdk[1 * N + j] * qdk[1 * N + j] +
                          qdk[2 * N + j] * qdk[2 * N + j];
        sum_s2_qdk2 += s_arr[j] * s_arr[j] * q2;
      }
      const double s_ii = s_arr[i];
      double mean_inner = 0.0;
      for (std::size_t j = 0; j < N; ++j) {
        const double q2 = qdk[0 * N + j] * qdk[0 * N + j] +
                          qdk[1 * N + j] * qdk[1 * N + j] +
                          qdk[2 * N + j] * qdk[2 * N + j];
        const double dqc2 = dqk_c[0 * N + j] * dqk_c[0 * N + j] +
                            dqk_c[1 * N + j] * dqk_c[1 * N + j] +
                            dqk_c[2 * N + j] * dqk_c[2 * N + j];
        double cross = 0.0;
        for (int c = 0; c < 3; ++c) {
          cross += dqk_c[c * N + j] * (-s_ii * qdk[c * N + i]);
          if (j == i) cross += dqk_c[c * N + i] * qdk[c * N + i];
        }
        const double dq = (1.0 - 2.0 * s_arr[j]) * q2 + sum_s2_qdk2 + dqc2 + 2.0 * cross;
        inner[j] = lz[j] + dq;
        mean_inner += s_arr[j] * inner[j];
      }
      for (std::size_t j = 0; j < N; ++j) ls[j] = s_arr[j] * (inner[j] - mean_inner);

      // 4. Diagonal e == i query contribution `do_q_diag` and `cross_q`
      std::memset(do_q_diag, 0, 3 * v_dim * sizeof(double));
      std::memset(cross_q, 0, v_dim * sizeof(double));
      for (int c = 0; c < 3; ++c) {
        const std::size_t ic = i * 3 + static_cast<std::size_t>(c);
        double* dqd_c = do_q_diag + c * v_dim;
        for (std::size_t j = 0; j < N; ++j) {
          const double w = s_arr[j] * dqk_c[c * N + j];
          const double* vjx = v_full.val_matrix().row_ptr(j) + vh0;
          const double* vjg_ic = v_full.grad_matrix(ic).row_ptr(j) + vh0;
          for (std::size_t d = 0; d < v_dim; ++d) {
            dqd_c[d] += w * vjx[d];
            cross_q[d] += w * vjg_ic[d];
          }
        }
      }

      // 5. Full Jacobian `do[e*3+c, i, h, d]` and `cross_k[d]` using `s_dv` BEFORE adding `do_k`/`do_q_diag`
      std::memset(cross_k, 0, v_dim * sizeof(double));
      for (std::size_t e = 0; e < N; ++e) {
        const double sie = s_arr[e];
        const double* vex = v_full.val_matrix().row_ptr(e) + vh0;
        for (int c = 0; c < 3; ++c) {
          const std::size_t ec = e * 3 + static_cast<std::size_t>(c);
          const double s_q = sie * qdk[c * N + e];
          std::memset(s_dv_vec, 0, v_dim * sizeof(double));
          for (std::size_t j = 0; j < N; ++j) {
            const double sij = s_arr[j];
            const double* vjg = v_full.grad_matrix(ec).row_ptr(j) + vh0;
            for (std::size_t d = 0; d < v_dim; ++d) s_dv_vec[d] += sij * vjg[d];
          }
          const double* veg_e = v_full.grad_matrix(ec).row_ptr(e) + vh0;
          double* dst = out.grad_matrix(ec).row_ptr(i) + vh0;
          const double* dqd_c = (e == i) ? (do_q_diag + c * v_dim) : nullptr;
          for (std::size_t d = 0; d < v_dim; ++d) {
            cross_k[d] += s_q * (veg_e[d] - s_dv_vec[d]);
            double g_val = s_dv_vec[d] + s_q * (vex[d] - o_row[d]);
            if (dqd_c) g_val += dqd_c[d];
            dst[d] = g_val;
          }
        }
      }

      // 6. Exact Laplacian `lo[i, h, d]`
      double* l_dst = out.lap_matrix().row_ptr(i) + vh0;
      for (std::size_t d = 0; d < v_dim; ++d) l_dst[d] = 2.0 * (cross_q[d] + cross_k[d]);
      for (std::size_t j = 0; j < N; ++j) {
        const double sij = s_arr[j];
        const double lsj = ls[j];
        const double* vjx = v_full.val_matrix().row_ptr(j) + vh0;
        const double* vjl = v_full.lap_matrix().row_ptr(j) + vh0;
        for (std::size_t d = 0; d < v_dim; ++d) l_dst[d] += lsj * vjx[d] + sij * vjl[d];
      }
    }
  }
}

// Factored dense-q (full (3N+2)-plane q) + 1e-sparse k, v (5-plane) + pair-sparse b (8-plane)
// attention Forward-Laplacian, accumulating into `out` [N, H * v_dim].
// Exact port of `_factored_dense_q_bias_attention_forward_laplacian` (O(H N^2 (d_qk^2 + d_qk d_v))).
void factored_dense_q_bias_attention_jet_accum(core::jet::ConstJetView q_full,
                                               core::jet::ConstJetView k_5p,
                                               core::jet::ConstJetView v_5p,
                                               core::jet::ConstJetView b_8p,
                                               std::size_t H,
                                               std::size_t qk_dim,
                                               std::size_t v_dim,
                                               core::jet::JetView<double> out,
                                               core::Arena& arena) noexcept {
  core::ArenaScope scope(arena);
  const std::size_t N = q_full.num_tokens();
  const std::size_t D = 3 * N;

  double* s_arr = arena.alloc<double>(N);
  double* o_row = arena.alloc<double>(v_dim);
  double* k_bar = arena.alloc<double>(qk_dim);
  double* m_cov = arena.alloc<double>(qk_dim * v_dim);
  double* g_cov = arena.alloc<double>(qk_dim * qk_dim);
  double* b_j = arena.alloc<double>(3 * N);
  double* a_c = arena.alloc<double>(3 * N);
  double* u_bar = arena.alloc<double>(qk_dim);
  double* c_coeff = arena.alloc<double>(qk_dim);
  double* c_q_diag = arena.alloc<double>(3 * N);
  double* inner_rem = arena.alloc<double>(N);
  double* ls_rem = arena.alloc<double>(N);
  double* c_q_i = arena.alloc<double>(3 * N);

  for (std::size_t h = 0; h < H; ++h) {
    const std::size_t qh0 = h * qk_dim;
    const std::size_t vh0 = h * v_dim;

    for (std::size_t i = 0; i < N; ++i) {
      const double* qix = q_full.val_matrix().row_ptr(i) + qh0;
      const double* qil = q_full.lap_matrix().row_ptr(i) + qh0;

      // 1. Logits & softmax
      double max_z = -1e300;
      for (std::size_t j = 0; j < N; ++j) {
        const double* kjx = k_5p.val_matrix().row_ptr(j) + qh0;
        double z = b_8p.val_matrix()(i * N + j, h);
        for (std::size_t m = 0; m < qk_dim; ++m) z += qix[m] * kjx[m];
        s_arr[j] = z;
        if (z > max_z) max_z = z;
      }
      double sum_e = 0.0;
      for (std::size_t j = 0; j < N; ++j) {
        s_arr[j] = std::exp(s_arr[j] - max_z);
        sum_e += s_arr[j];
      }
      const double inv_s = 1.0 / sum_e;
      for (std::size_t j = 0; j < N; ++j) s_arr[j] *= inv_s;

      // 2. o_row, k_bar, m_cov[m, d] = sum_j s_ij k_jm v_jd - k_bar_m o_d
      std::memset(o_row, 0, v_dim * sizeof(double));
      std::memset(k_bar, 0, qk_dim * sizeof(double));
      std::memset(m_cov, 0, qk_dim * v_dim * sizeof(double));
      for (std::size_t j = 0; j < N; ++j) {
        const double sij = s_arr[j];
        const double* kjx = k_5p.val_matrix().row_ptr(j) + qh0;
        const double* vjx = v_5p.val_matrix().row_ptr(j) + vh0;
        for (std::size_t d = 0; d < v_dim; ++d) o_row[d] += sij * vjx[d];
        for (std::size_t m = 0; m < qk_dim; ++m) {
          const double sk = sij * kjx[m];
          k_bar[m] += sk;
          double* mc_m = m_cov + m * v_dim;
          for (std::size_t d = 0; d < v_dim; ++d) mc_m[d] += sk * vjx[d];
        }
      }
      for (std::size_t m = 0; m < qk_dim; ++m) {
        double* mc_m = m_cov + m * v_dim;
        for (std::size_t d = 0; d < v_dim; ++d) mc_m[d] -= k_bar[m] * o_row[d];
      }
      double* out_v = out.val_matrix().row_ptr(i) + vh0;
      for (std::size_t d = 0; d < v_dim; ++d) out_v[d] += o_row[d];

      // 3. b_j_term[c, j] = q_i . dk_j[c] + b.g_j[c, i, j], and a_c[c, j] = b.g_i - sum_m s b.g_i
      for (int c = 0; c < 3; ++c) {
        double mean_bi = 0.0;
        for (std::size_t j = 0; j < N; ++j) {
          const std::size_t p = i * N + j;
          const double* kjg = k_5p.grad_matrix(static_cast<std::size_t>(c)).row_ptr(j) + qh0;
          double bj = b_8p.grad_matrix(static_cast<std::size_t>(3 + c))(p, h);
          for (std::size_t m = 0; m < qk_dim; ++m) bj += qix[m] * kjg[m];
          b_j[c * N + j] = bj;
          const double bi = b_8p.grad_matrix(static_cast<std::size_t>(c))(p, h);
          a_c[c * N + j] = bi;
          mean_bi += s_arr[j] * bi;
        }
        for (std::size_t j = 0; j < N; ++j) a_c[c * N + j] -= mean_bi;
      }

      // 4. First derivative do[e*3+c, i, h, d] += q_jac[e*3+c, i] @ m_cov + kv + b_diag
      for (std::size_t e = 0; e < N; ++e) {
        const double sie = s_arr[e];
        const double* vex = v_5p.val_matrix().row_ptr(e) + vh0;
        for (int c = 0; c < 3; ++c) {
          const std::size_t ec = e * 3 + static_cast<std::size_t>(c);
          const double* qg = q_full.grad_matrix(ec).row_ptr(i) + qh0;
          const double* veg = v_5p.grad_matrix(static_cast<std::size_t>(c)).row_ptr(e) + vh0;
          const double s_sm = sie * b_j[c * N + e];
          double* dst = out.grad_matrix(ec).row_ptr(i) + vh0;
          for (std::size_t d = 0; d < v_dim; ++d) {
            double acc = s_sm * (vex[d] - o_row[d]) + sie * veg[d];
            for (std::size_t m = 0; m < qk_dim; ++m) acc += qg[m] * m_cov[m * v_dim + d];
            dst[d] += acc;
          }
        }
      }
      // Diagonal e == i contribution from a_c
      for (int c = 0; c < 3; ++c) {
        double* dst = out.grad_matrix(i * 3 + static_cast<std::size_t>(c)).row_ptr(i) + vh0;
        for (std::size_t j = 0; j < N; ++j) {
          const double w = s_arr[j] * a_c[c * N + j];
          const double* vjx = v_5p.val_matrix().row_ptr(j) + vh0;
          for (std::size_t d = 0; d < v_dim; ++d) dst[d] += w * vjx[d];
        }
      }

      // 5. g_cov[m, n] = sum_{ec} q_jac[ec, i, m] * q_jac[ec, i, n]
      std::memset(g_cov, 0, qk_dim * qk_dim * sizeof(double));
      for (std::size_t ec = 0; ec < D; ++ec) {
        const double* qg = q_full.grad_matrix(ec).row_ptr(i) + qh0;
        for (std::size_t m = 0; m < qk_dim; ++m) {
          const double qgm = qg[m];
          double* gc_m = g_cov + m * qk_dim;
          for (std::size_t n = 0; n < qk_dim; ++n) gc_m[n] += qgm * qg[n];
        }
      }

      // 6. u_bar[m] = sum_{e,c} s_small[c, e] * q_jac[e*3+c, i, m], c_coeff -> lo_linear_k
      std::memset(u_bar, 0, qk_dim * sizeof(double));
      for (std::size_t e = 0; e < N; ++e) {
        for (int c = 0; c < 3; ++c) {
          const double s_sm = s_arr[e] * b_j[c * N + e];
          const double* qg = q_full.grad_matrix(e * 3 + static_cast<std::size_t>(c)).row_ptr(i) + qh0;
          for (std::size_t m = 0; m < qk_dim; ++m) u_bar[m] += s_sm * qg[m];
        }
      }
      for (std::size_t m = 0; m < qk_dim; ++m) {
        double gk_m = 0.0;
        for (std::size_t n = 0; n < qk_dim; ++n) gk_m += g_cov[m * qk_dim + n] * k_bar[n];
        c_coeff[m] = qil[m] - 2.0 * gk_m - 2.0 * u_bar[m];
      }
      double* l_dst = out.lap_matrix().row_ptr(i) + vh0;
      for (std::size_t d = 0; d < v_dim; ++d) {
        double acc = 0.0;
        for (std::size_t m = 0; m < qk_dim; ++m) acc += c_coeff[m] * m_cov[m * v_dim + d];
        l_dst[d] += acc;
      }

      // 7. c_q_diag[c, j] & c_q_i[c, j] & inner_rem[j]
      double qgi_kbar[3] = {0.0, 0.0, 0.0};
      for (int c = 0; c < 3; ++c) {
        const double* qgi = q_full.grad_matrix(i * 3 + static_cast<std::size_t>(c)).row_ptr(i) + qh0;
        for (std::size_t m = 0; m < qk_dim; ++m) qgi_kbar[c] += qgi[m] * k_bar[m];
      }

      const double s_ii = s_arr[i];
      double mean_ir = 0.0;
      for (std::size_t j = 0; j < N; ++j) {
        const std::size_t p = i * N + j;
        const double* kjx = k_5p.val_matrix().row_ptr(j) + qh0;
        const double* kjl = k_5p.lap_matrix().row_ptr(j) + qh0;

        double q_kl = 0.0;
        double g_k2 = 0.0;
        for (std::size_t m = 0; m < qk_dim; ++m) {
          q_kl += qix[m] * kjl[m];
          double gk = 0.0;
          for (std::size_t n = 0; n < qk_dim; ++n) gk += g_cov[m * qk_dim + n] * kjx[n];
          g_k2 += kjx[m] * gk;
        }

        double qg_kj = 0.0;
        double bj_sq = 0.0;
        double bj_cqd = 0.0;
        double ac_sq = 0.0;
        double ac_cqi = 0.0;
        double ac_bii = 0.0;
        for (int c = 0; c < 3; ++c) {
          const double* qgj = q_full.grad_matrix(j * 3 + static_cast<std::size_t>(c)).row_ptr(i) + qh0;
          const double* qgi = q_full.grad_matrix(i * 3 + static_cast<std::size_t>(c)).row_ptr(i) + qh0;
          const double* kjg = k_5p.grad_matrix(static_cast<std::size_t>(c)).row_ptr(j) + qh0;
          double cqd = 0.0;
          double cqi = -qgi_kbar[c];
          for (std::size_t m = 0; m < qk_dim; ++m) {
            qg_kj += qgj[m] * kjg[m];
            cqd += qgj[m] * (kjx[m] - k_bar[m]);
            cqi += qgi[m] * kjx[m];
          }
          c_q_diag[c * N + j] = cqd;
          c_q_i[c * N + j] = cqi;
          const double bj = b_j[c * N + j];
          const double ac = a_c[c * N + j];
          const double bii = b_j[c * N + i];
          bj_sq += bj * bj;
          bj_cqd += bj * cqd;
          ac_sq += ac * ac;
          ac_cqi += ac * cqi;
          ac_bii += ac * (-s_ii * bii);
          if (j == i) ac_bii += ac * bii;
        }

        inner_rem[j] = q_kl + 2.0 * qg_kj + g_k2 + 2.0 * bj_cqd +
                       (1.0 - 2.0 * s_arr[j]) * bj_sq +
                       b_8p.lap_matrix()(p, h) + ac_sq + 2.0 * ac_cqi + 2.0 * ac_bii;
        mean_ir += s_arr[j] * inner_rem[j];
      }

      for (std::size_t j = 0; j < N; ++j) ls_rem[j] = s_arr[j] * (inner_rem[j] - mean_ir);

      for (std::size_t j = 0; j < N; ++j) {
        const double sij = s_arr[j];
        const double lsj = ls_rem[j];
        const double* vjx = v_5p.val_matrix().row_ptr(j) + vh0;
        const double* vjl = v_5p.lap_matrix().row_ptr(j) + vh0;
        for (std::size_t d = 0; d < v_dim; ++d) l_dst[d] += lsj * vjx[d] + sij * vjl[d];
        for (int c = 0; c < 3; ++c) {
          double cd = c_q_diag[c * N + j] + (1.0 - sij) * b_j[c * N + j];
          if (j == i) cd += a_c[c * N + i];
          const double w2 = 2.0 * sij * cd;
          const double* vjg = v_5p.grad_matrix(static_cast<std::size_t>(c)).row_ptr(j) + vh0;
          for (std::size_t d = 0; d < v_dim; ++d) l_dst[d] += w2 * vjg[d];
        }
      }
    }
  }
}

// Compute 5-plane isotropic/general envelope for a single electron and multiply in-place
// into a 5-plane orbital Jet `orb_5p` (`[1, D_out]` or token `i_local` of `[n_spin, D_out]`).
void eval_envelope_5plane_and_mul(const EnvelopeSpec& spec,
                                  std::size_t ch_idx,
                                  const double* theta,
                                  std::size_t i_local,
                                  core::jet::ConstJetView ae_loc_5p,
                                  core::jet::ConstJetView rae_loc_5p,
                                  core::jet::JetView<double> orb_5p,
                                  core::Arena& arena) {
  core::ArenaScope scope(arena);
  const std::size_t D_out = spec.channels[ch_idx].out_dim;
  // Build a 1-token 5-plane temporary initialized to 1, fuse envelope, then multiply!
  // Actually for 1-token 5-plane: `fuse_envelope_electron_jet_sparse` works on (D+2)-plane where
  // D = 3 and i_global = 0! Let's verify: D = 3, i_local = 0, i_global = 0 -> exact 5-plane!
  core::jet::JetView<double> env_5p = core::jet::make_arena_jet(arena, 3, 1, D_out, true);
  for (std::size_t m = 0; m < D_out; ++m) env_5p.val_ptr()[m] = 1.0;
  fuse_envelope_electron_jet_sparse(
      spec, ch_idx, theta, /*i_local=*/0, /*i_global=*/0,
      ae_loc_5p, rae_loc_5p, /*complex_interleaved=*/false, env_5p, arena);

  double* ox = orb_5p.val_matrix().row_ptr(i_local);
  double* ol = orb_5p.lap_matrix().row_ptr(i_local);
  double* og[3] = {
      orb_5p.grad_matrix(0).row_ptr(i_local),
      orb_5p.grad_matrix(1).row_ptr(i_local),
      orb_5p.grad_matrix(2).row_ptr(i_local),
  };
  const double* ex = env_5p.val_ptr();
  const double* el = env_5p.lap_ptr();
  const double* eg[3] = {env_5p.grad_ptr(0), env_5p.grad_ptr(1), env_5p.grad_ptr(2)};

  for (std::size_t m = 0; m < D_out; ++m) {
    const double a = ox[m];
    const double b = ex[m];
    double gdot = 0.0;
    for (int c = 0; c < 3; ++c) {
      gdot += og[c][m] * eg[c][m];
      og[c][m] = og[c][m] * b + a * eg[c][m];
    }
    ox[m] = a * b;
    ol[m] = ol[m] * b + a * el[m] + 2.0 * gdot;
  }
}

}  // namespace

// =============================================================================
// Constructor: Strict JAX Alphabetical PyTree Parameter Layout
// =============================================================================

NodusFormerWavefunction::NodusFormerWavefunction(SystemSpec sys,
                                                 NodusFormerConfig cfg,
                                                 std::uint64_t init_seed)
    : sys_(std::move(sys)), cfg_(std::move(cfg)) {
  if (sys_.num_electrons() == 0) {
    throw std::invalid_argument("NodusFormerWavefunction: System has zero electrons");
  }
  if (sys_.ndim != 3) {
    throw std::invalid_argument("NodusFormerWavefunction: Only ndim == 3 is supported");
  }
  if (sys_.pbc.enabled) {
    throw std::invalid_argument("NodusFormerWavefunction: PBC (lattice) is not supported");
  }
  if (cfg_.feature_layer.kind != FeatureLayerKind::kStandard) {
    throw std::invalid_argument(
        "NodusFormerWavefunction: only kStandard OBC features are supported");
  }
  if (cfg_.num_layers < 1) {
    throw std::invalid_argument("NodusFormerWavefunction: num_layers must be >= 1");
  }
  if (cfg_.determinants < 1) {
    throw std::invalid_argument("NodusFormerWavefunction: determinants must be >= 1");
  }
  if (cfg_.lowrank_rank < 1) {
    throw std::invalid_argument("NodusFormerWavefunction: lowrank_rank must be >= 1");
  }
  if (cfg_.embed_dim < 1 || cfg_.num_heads < 1 || cfg_.heads_dim < 1 || cfg_.qk_dim < 1) {
    throw std::invalid_argument(
        "NodusFormerWavefunction: embed_dim, num_heads, heads_dim, and qk_dim must all be >= 1");
  }
  for (std::size_t width : cfg_.mlp_hidden_dims) {
    if (width < 1) {
      throw std::invalid_argument(
          "NodusFormerWavefunction: mlp_hidden_dims entries must all be >= 1");
    }
  }
  if (cfg_.use_neural_pair_jastrow &&
      (cfg_.pair_jastrow_ctx_dim < 1 || cfg_.pair_jastrow_hidden_dim < 1)) {
    throw std::invalid_argument(
        "NodusFormerWavefunction: pair Jastrow context and hidden dimensions must be >= 1");
  }
  if (!std::isfinite(cfg_.pair_jastrow_scale)) {
    throw std::invalid_argument("NodusFormerWavefunction: pair_jastrow_scale must be finite");
  }
  if (!std::isfinite(cfg_.pair_jastrow_cutoff) || cfg_.pair_jastrow_cutoff < 0.0) {
    throw std::invalid_argument("pair_jastrow_cutoff must be finite and >= 0");
  }
  if (!std::isfinite(cfg_.pair_jastrow_r0) || cfg_.pair_jastrow_r0 <= 0.0) {
    throw std::invalid_argument("NodusFormerWavefunction: pair_jastrow_r0 must be > 0");
  }
  if (cfg_.jastrow == JastrowKind::kSpatialEE) {
    throw std::invalid_argument(
        "NodusFormerWavefunction: spatial_ee Jastrow is unsupported; use simple_ee or none");
  }
  if (EnvelopeSpec::stage_for(cfg_.envelope.kind) != EnvelopeApplyStage::kPreDeterminant ||
      cfg_.envelope.kind == EnvelopeKind::kPbcMultiwave) {
    throw std::invalid_argument(
        "NodusFormerWavefunction: requires an OBC PRE_DETERMINANT envelope");
  }
  std::transform(cfg_.attn_mode.begin(), cfg_.attn_mode.end(), cfg_.attn_mode.begin(),
                 [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
  if (cfg_.attn_mode != "dense_q" && cfg_.attn_mode != "dense_v" && cfg_.attn_mode != "hybrid") {
    throw std::invalid_argument(
        "NodusFormerWavefunction: attn_mode must be 'dense_q', 'dense_v', or 'hybrid'; got '" +
        cfg_.attn_mode + "'");
  }
  if (!std::isfinite(cfg_.envelope_sigma_min) || cfg_.envelope_sigma_min < 0.0) {
    throw std::invalid_argument(
        "NodusFormerWavefunction: envelope_sigma_min must be finite and >= 0");
  }
  std::transform(cfg_.pair_rbf_profile.begin(), cfg_.pair_rbf_profile.end(),
                 cfg_.pair_rbf_profile.begin(),
                 [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
  if (cfg_.pair_rbf_profile != "legacy" && cfg_.pair_rbf_profile != "core_resolved") {
    throw std::invalid_argument(
        "NodusFormerWavefunction: pair_rbf_profile must be 'legacy' or 'core_resolved'; got '" +
        cfg_.pair_rbf_profile + "'");
  }
  if (cfg_.mb_jastrow_hidden_dim < 1) {
    throw std::invalid_argument("NodusFormerWavefunction: mb_jastrow_hidden_dim must be >= 1");
  }
  if (!std::isfinite(cfg_.en_jastrow_init_cusp_frac)) {
    throw std::invalid_argument(
        "NodusFormerWavefunction: en_jastrow_init_cusp_frac must be finite");
  }

  atoms_tensor_ = sys_.atom_coords_tensor();
  spins_ = sys_.canonical_spins();
  num_states_ = (cfg_.states > 0) ? cfg_.states : 1;

  const std::size_t ne = sys_.num_electrons();
  const std::size_t k_tot = cfg_.determinants * num_states_;
  const std::size_t R = cfg_.lowrank_rank;
  const std::size_t d_g = cfg_.embed_dim;
  const std::size_t d_a = cfg_.num_heads * cfg_.heads_dim;
  const std::size_t d_qk = cfg_.num_heads * cfg_.qk_dim;

  lay_.num_states = num_states_;
  lay_.k_tot = k_tot;
  lay_.many_body_dim = d_a;
  lay_.feat_spec = FeatureLayerSpec::from_system(sys_, cfg_.feature_layer);

  // Active spin channels
  std::size_t off_s = 0;
  for (int sc : sys_.nspins) {
    if (sc > 0) {
      lay_.active_spin_counts.push_back(static_cast<std::size_t>(sc));
      lay_.active_spin_offsets.push_back(off_s);
      off_s += static_cast<std::size_t>(sc);
    }
  }

  // Resolve dense_steps (deduplicated, preserving order)
  auto raw_dense = cfg_.dense_steps.value_or(std::vector<std::size_t>{});
  if (!cfg_.dense_steps && cfg_.num_layers > 1) {
    for (std::size_t s = 1; s < cfg_.num_layers; ++s) {
      raw_dense.push_back(s);
    }
  }
  std::unordered_set<std::size_t> seen_ds;
  for (std::size_t s : raw_dense) {
    if (s == 0 || s >= cfg_.num_layers) {
      throw std::invalid_argument("NodusFormerWavefunction: dense_steps must satisfy 0 < s < num_layers");
    }
    if (seen_ds.insert(s).second) lay_.dense_steps.push_back(s);
  }
  cfg_.dense_steps = lay_.dense_steps;

  core::PCG64 rng(init_seed);
  std::size_t cur_offset = 0;

  auto alloc_linear = [&](const std::string& name,
                          std::size_t in_d,
                          std::size_t out_d,
                          std::size_t repeat_cnt,
                          bool bias,
                          double w_scale,
                          double b_std,
                          LinearRef& ref) {
    ref.in_dim = in_d;
    ref.out_dim = out_d;
    ref.has_bias = bias;
    const std::size_t sz_b = bias ? out_d : 0;
    const std::size_t sz_w = in_d * out_d;
    if (bias) {
      ref.off_b = cur_offset;
      const std::size_t b0 = theta_.size();
      theta_.resize(b0 + sz_b, 0.0);
      if (b_std > 0.0) rng.fill_normal(theta_.data() + b0, sz_b, 0.0, b_std);
      cur_offset += sz_b;
    }
    ref.off_w = cur_offset;
    const std::size_t w0 = theta_.size();
    theta_.resize(w0 + sz_w);
    rng.fill_normal(theta_.data() + w0, sz_w, 0.0,
                    w_scale / std::sqrt(static_cast<double>(in_d)));
    cur_offset += sz_w;

    ref.blk_idx = blocks_.size();
    ParamBlockMeta b;
    b.name = name;
    b.offset = ref.off_w;
    b.size = sz_w + sz_b;
    b.in_dim = in_d;
    b.out_dim = out_d;
    b.repeat_count = repeat_cnt;
    b.has_bias = bias;
    b.bias_offset = ref.off_b;
    b.weight_decay = true;
    b.kfac_type = ParamBlockType::RepeatedDenseKronecker;
    b.shape = {in_d, out_d};
    blocks_.push_back(std::move(b));
  };

  auto alloc_scale = [&](const std::string& name, std::size_t dim, double init_val, ScaleRef& ref) {
    ref.dim = dim;
    ref.off = cur_offset;
    ref.blk_idx = blocks_.size();
    ParamBlockMeta b;
    b.name = name;
    b.offset = cur_offset;
    b.size = dim;
    b.weight_decay = false;
    b.kfac_type = ParamBlockType::ScaleShiftDiagonal;
    b.shape = {dim};
    blocks_.push_back(std::move(b));
    theta_.insert(theta_.end(), dim, init_val);
    cur_offset += dim;
  };

  // =========================================================================
  // STRICT JAX ALPHABETICAL PYTREE LEAF ORDER
  // =========================================================================
  const std::size_t n_ch = lay_.active_spin_counts.size();

  // 0. `det_log_weights` (optional, gauge-safe zero-mean centered per state)
  lay_.has_det_weights = cfg_.use_det_weights;
  if (cfg_.use_det_weights) {
    lay_.off_det_log_weights = cur_offset;
    lay_.blk_det_log_weights = blocks_.size();
    ParamBlockMeta b;
    b.name = "det_log_weights";
    b.offset = cur_offset;
    b.size = k_tot;
    b.weight_decay = false;
    b.kfac_type = ParamBlockType::Diagonal;
    b.shape = {k_tot};
    blocks_.push_back(std::move(b));
    theta_.insert(theta_.end(), k_tot, 0.0);
    cur_offset += k_tot;
  }

  // 0b. `en_jastrow` (optional analytic 1e electron-nuclear Padé cusp Jastrow: `[2, N_a]`)
  lay_.has_en_jastrow = cfg_.use_en_jastrow && (sys_.num_atoms() > 0);
  if (lay_.has_en_jastrow) {
    const std::size_t na_e = sys_.num_atoms();
    lay_.off_en_jastrow = cur_offset;
    lay_.blk_en_jastrow = blocks_.size();
    ParamBlockMeta b;
    b.name = "en_jastrow";
    b.offset = cur_offset;
    b.size = 2 * na_e;
    b.weight_decay = false;
    b.kfac_type = ParamBlockType::Diagonal;
    b.shape = {2, na_e};
    blocks_.push_back(std::move(b));
    for (std::size_t I = 0; I < na_e; ++I) {
      theta_.push_back(cfg_.en_jastrow_init_cusp_frac * sys_.atoms[I].charge);
    }
    for (std::size_t I = 0; I < na_e; ++I) {
      theta_.push_back(2.0 / std::max(2.0, sys_.atoms[I].charge));
    }
    cur_offset += 2 * na_e;
  }

  // 1. `envelope_1e`
  {
    const std::size_t blk_start = blocks_.size();
    std::vector<std::size_t> dims_1e(n_ch, k_tot * ne);
    lay_.env_1e_spec = EnvelopeSpec::build(
        sys_, cfg_.envelope, d_g, lay_.active_spin_counts, dims_1e,
        cur_offset, blocks_, theta_);
    for (std::size_t i = blk_start; i < blocks_.size(); ++i) {
      if (blocks_[i].name.rfind("envelope/", 0) == 0) {
        blocks_[i].name.replace(0, 9, "envelope_1e/");
      }
    }
    if (cfg_.zora_envelope_init && cfg_.envelope.kind == EnvelopeKind::kIsotropic &&
        sys_.num_atoms() > 0 && !lay_.env_1e_spec.channels.empty()) {
      const std::size_t na_e = sys_.num_atoms();
      const double n_shell_max =
          (ne <= 2) ? 1.0 : ((ne <= 10) ? 2.0 : ((ne <= 28) ? 3.0 : 4.0));
      const double inv_sqrt_na = 1.0 / std::sqrt(static_cast<double>(na_e));
      for (std::size_t ch = 0; ch < lay_.env_1e_spec.channels.size(); ++ch) {
        const auto& ec = lay_.env_1e_spec.channels[ch];
        const std::size_t nenv = ec.out_dim;
        for (std::size_t a = 0; a < na_e; ++a) {
          const double z_a = std::max(sys_.atoms[a].charge, 1.0);
          const double sig_outer =
              std::max((z_a - static_cast<double>(ne) + 1.0) / n_shell_max, 1.0);
          double* sig_row = theta_.data() + ec.off_sigma + a * nenv;
          if (ne == 1) {
            if (nenv > 1) {
              for (std::size_t k = 0; k < nenv; ++k) {
                const double t = static_cast<double>(k) / static_cast<double>(nenv - 1);
                sig_row[k] = z_a * (0.35 * std::pow(1.2 / 0.35, t));
              }
            } else if (nenv == 1) {
              sig_row[0] = z_a;
            }
          } else if (nenv % ne == 0) {
            std::vector<double> orb_row;
            orb_row.reserve(ne);
            for (std::size_t s_cnt : lay_.active_spin_counts) {
              if (s_cnt <= 1) {
                orb_row.push_back(z_a);
              } else {
                for (std::size_t k = 0; k < s_cnt; ++k) {
                  const double t = static_cast<double>(k) / static_cast<double>(s_cnt - 1);
                  orb_row.push_back(z_a * std::pow(sig_outer / z_a, t));
                }
              }
            }
            for (std::size_t m = 0; m < nenv; ++m) sig_row[m] = orb_row[m % ne];
          } else {
            for (std::size_t m = 0; m < nenv; ++m) {
              const double t =
                  (nenv > 1) ? (static_cast<double>(m) / static_cast<double>(nenv - 1)) : 0.0;
              sig_row[m] = z_a * std::pow(sig_outer / z_a, t);
            }
          }
          if (ne > 1) {
            double* pi_row = theta_.data() + ec.off_pi + a * nenv;
            for (std::size_t m = 0; m < nenv; ++m) {
              pi_row[m] = std::pow(sig_row[m], 1.5) * inv_sqrt_na;
            }
          }
        }
      }
    }
  }

  // 2. `envelope_lr`
  {
    const std::size_t blk_start = blocks_.size();
    std::vector<std::size_t> dims_lr(n_ch, k_tot * R);
    lay_.env_lr_spec = EnvelopeSpec::build(
        sys_, cfg_.envelope, d_a, lay_.active_spin_counts, dims_lr,
        cur_offset, blocks_, theta_);
    for (std::size_t i = blk_start; i < blocks_.size(); ++i) {
      if (blocks_[i].name.rfind("envelope/", 0) == 0) {
        blocks_[i].name.replace(0, 9, "envelope_lr/");
      }
    }
  }

  // 3. `jastrow`
  lay_.jas_spec = JastrowSpec::build(sys_, cfg_.jastrow, cur_offset, blocks_, theta_);

  // 4. `layers`:
  //   4a. `layers/attn_l0/{k_w, [o_w], pair_w, q_w, [res_w], v_w}`
  lay_.attn_l0.has_out_proj = cfg_.use_attn_out_proj;
  lay_.attn_l0.has_res_proj = cfg_.use_l0_residual && (d_g != d_a);
  alloc_linear("layers/attn_l0/k_w", d_g, d_qk, ne, false, 1.0, 0.0, lay_.attn_l0.k_w);
  if (cfg_.use_attn_out_proj) {
    alloc_linear("layers/attn_l0/o_w", d_a, d_a, ne, false, 1.0, 0.0, lay_.attn_l0.o_w);
  }
  alloc_linear("layers/attn_l0/pair_w", kPairFeatDim, cfg_.num_heads, ne * ne, false, 0.1, 0.0,
               lay_.attn_l0.pair_w);
  alloc_linear("layers/attn_l0/q_w", d_g, d_qk, ne, false, 1.0, 0.0, lay_.attn_l0.q_w);
  if (lay_.attn_l0.has_res_proj) {
    alloc_linear("layers/attn_l0/res_w", d_g, d_a, ne, false, 1.0, 0.0, lay_.attn_l0.res_w);
  }
  alloc_linear("layers/attn_l0/v_w", d_g, d_a, ne, false, 1.0, 0.0, lay_.attn_l0.v_w);

  //   4b. `layers/dense_attn/{d}/...`
  //       dense_q: `{k_w, [o_w], pair_w, q_w, q_w_a, v_w}`
  //       dense_v: `{k_w, [o_w], pair_w, q_w, v_w, v_w_a}`
  const std::size_t n_dense = lay_.dense_steps.size();
  const double sc_dv = 1.0 / std::sqrt(2.0);
  lay_.dense_attn.resize(n_dense);
  for (std::size_t d = 0; d < n_dense; ++d) {
    const std::string pfx = "layers/dense_attn/" + std::to_string(d) + "/";
    const bool is_dv = (cfg_.attn_mode == "dense_v") ||
                       (cfg_.attn_mode == "hybrid" && (n_dense == 1 || d + 1 < n_dense));
    DenseAttnRef& da = lay_.dense_attn[d];
    da.is_dense_v = is_dv;
    da.has_out_proj = cfg_.use_attn_out_proj;
    alloc_linear(pfx + "k_w", d_g, d_qk, ne, false, 1.0, 0.0, da.k_w);
    if (cfg_.use_attn_out_proj) {
      alloc_linear(pfx + "o_w", d_a, d_a, ne, false, 1.0, 0.0, da.o_w);
    }
    alloc_linear(pfx + "pair_w", kPairFeatDim, cfg_.num_heads, ne * ne, false, 0.1, 0.0,
                 da.pair_w);
    alloc_linear(pfx + "q_w", d_g, d_qk, ne, false, 1.0, 0.0, da.q_w);
    if (!is_dv) {
      alloc_linear(pfx + "q_w_a", d_a, d_qk, ne, false, 1.0, 0.0, da.q_w_a);
      alloc_linear(pfx + "v_w", d_g, d_a, ne, false, 1.0, 0.0, da.v_w);
    } else {
      alloc_linear(pfx + "v_w", d_g, d_a, ne, false, sc_dv, 0.0, da.v_w);
      alloc_linear(pfx + "v_w_a", d_a, d_a, ne, false, sc_dv, 0.0, da.v_w_a);
    }
  }

  //   4c. `layers/dense_mlp/{d}/{b_a, w_aa, w_ga}` (EXACT alphabetical order!)
  const double sc = 1.0 / std::sqrt(2.0);
  lay_.dense_mlp.resize(n_dense);
  for (std::size_t d = 0; d < n_dense; ++d) {
    const std::string pfx = "layers/dense_mlp/" + std::to_string(d) + "/";
    // `b_a` first in flat theta (zeros)
    const std::size_t off_ba = cur_offset;
    lay_.dense_mlp[d].off_b_a = off_ba;
    theta_.insert(theta_.end(), d_a, 0.0);
    cur_offset += d_a;

    // `w_aa` second (no bias)
    alloc_linear(pfx + "w_aa", d_a, d_a, ne, false, sc, 0.0, lay_.dense_mlp[d].w_aa);

    // `w_ga` third, paired with `b_a` in KFAC!
    LinearRef& wga = lay_.dense_mlp[d].w_ga;
    wga.in_dim = d_g;
    wga.out_dim = d_a;
    wga.has_bias = true;
    wga.off_b = off_ba;
    wga.off_w = cur_offset;
    const std::size_t sz_w = d_g * d_a;
    const std::size_t w0 = theta_.size();
    theta_.resize(w0 + sz_w);
    rng.fill_normal(theta_.data() + w0, sz_w, 0.0, sc / std::sqrt(static_cast<double>(d_g)));
    cur_offset += sz_w;
    wga.blk_idx = blocks_.size();
    {
      ParamBlockMeta b;
      b.name = pfx + "w_ga";
      b.offset = wga.off_w;
      b.size = sz_w + d_a;
      b.in_dim = d_g;
      b.out_dim = d_a;
      b.repeat_count = ne;
      b.has_bias = true;
      b.bias_offset = off_ba;
      b.weight_decay = true;
      b.kfac_type = ParamBlockType::RepeatedDenseKronecker;
      b.shape = {d_g, d_a};
      blocks_.push_back(std::move(b));
    }
  }

  //   4d. `layers/dense_norm_a/{d}/scale`
  if (cfg_.use_layer_norm && n_dense > 0) {
    lay_.dense_norm_a.resize(n_dense);
    for (std::size_t d = 0; d < n_dense; ++d) {
      alloc_scale("layers/dense_norm_a/" + std::to_string(d) + "/scale",
                  d_a, 1.0, lay_.dense_norm_a[d]);
    }
  }

  //   4e. `layers/embed`
  alloc_linear("layers/embed", lay_.feat_spec.d1_in + 1, d_g, ne, false, 1.0, 0.0, lay_.embed);

  //   4f. `layers/g0_scale/{t-1}`
  if (cfg_.num_layers > 1) {
    lay_.g0_scale.resize(cfg_.num_layers - 1);
    for (std::size_t t = 1; t < cfg_.num_layers; ++t) {
      alloc_scale("layers/g0_scale/" + std::to_string(t - 1), d_g, 0.1, lay_.g0_scale[t - 1]);
    }
  }

  //   4g. `layers/mlp/{t}/{p}/{b, w}`
  lay_.mlp.resize(cfg_.num_layers);
  for (std::size_t t = 0; t < cfg_.num_layers; ++t) {
    const std::size_t n_mlp = cfg_.mlp_hidden_dims.size() + 1;
    lay_.mlp[t].resize(n_mlp);
    for (std::size_t p = 0; p < n_mlp; ++p) {
      const std::size_t din = (p == 0) ? d_g : cfg_.mlp_hidden_dims[p - 1];
      const std::size_t dout = (p < cfg_.mlp_hidden_dims.size()) ? cfg_.mlp_hidden_dims[p] : d_g;
      alloc_linear("layers/mlp/" + std::to_string(t) + "/" + std::to_string(p),
                   din, dout, ne, true, 1.0, 1.0, lay_.mlp[t][p]);
    }
  }

  //   4h. `layers/norm_a0/scale` & `layers/norm_g/{t}/scale`
  if (cfg_.use_layer_norm) {
    alloc_scale("layers/norm_a0/scale", d_a, 1.0, lay_.norm_a0);
    lay_.norm_g.resize(cfg_.num_layers);
    for (std::size_t t = 0; t < cfg_.num_layers; ++t) {
      alloc_scale("layers/norm_g/" + std::to_string(t) + "/scale", d_g, 1.0, lay_.norm_g[t]);
    }
  }

  // 5. `lowrank_v` (`(k_tot, R, N)`, Diagonal or K per-det RepeatedDenseKronecker blocks)
  {
    const std::size_t sz_v = k_tot * R * ne;
    lay_.off_lowrank_v = cur_offset;
    lay_.blk_lowrank_v = blocks_.size();
    lay_.lowrank_v_kronecker = cfg_.lowrank_v_kfac_kronecker;
    const std::size_t v0 = theta_.size();
    theta_.resize(v0 + sz_v);
    rng.fill_normal(theta_.data() + v0, sz_v, 0.0, 1.0 / std::sqrt(static_cast<double>(R)));
    cur_offset += sz_v;
    if (!cfg_.lowrank_v_kfac_kronecker) {
      ParamBlockMeta b;
      b.name = "lowrank_v";
      b.offset = lay_.off_lowrank_v;
      b.size = sz_v;
      b.weight_decay = true;
      b.kfac_type = ParamBlockType::Diagonal;
      b.shape = {k_tot, R, ne};
      blocks_.push_back(std::move(b));
    } else {
      lay_.blk_lowrank_v_kron.resize(k_tot);
      const std::size_t sz_k = R * ne;
      for (std::size_t k = 0; k < k_tot; ++k) {
        lay_.blk_lowrank_v_kron[k] = blocks_.size();
        ParamBlockMeta b;
        b.name = "lowrank_v/" + std::to_string(k);
        b.offset = lay_.off_lowrank_v + k * sz_k;
        b.size = sz_k;
        b.in_dim = R;
        b.out_dim = ne;
        b.repeat_count = ne;
        b.has_bias = false;
        b.bias_offset = 0;
        b.weight_decay = true;
        b.kfac_type = ParamBlockType::RepeatedDenseKronecker;
        b.shape = {R, ne};
        blocks_.push_back(std::move(b));
      }
    }
  }

  // 5b. `mb_jastrow/{b1, w1, w2}` (optional O(N^2)-Jet permutation-invariant many-body Jastrow)
  lay_.mbj.enabled = cfg_.use_mb_jastrow;
  if (cfg_.use_mb_jastrow) {
    const std::size_t d_h = cfg_.mb_jastrow_hidden_dim;
    alloc_linear("mb_jastrow/w1", d_a, d_h, ne, true, 1.0, 0.0, lay_.mbj.w1);
    lay_.mbj.off_b1 = lay_.mbj.w1.off_b;
    alloc_linear("mb_jastrow/w2", d_h, 1, ne, false, 0.05, 0.0, lay_.mbj.w2);
  }

  // 6. `neural_jastrow/{b1, w1, w2, w_u}` (if enabled)
  lay_.nj.enabled = cfg_.use_neural_pair_jastrow;
  if (cfg_.use_neural_pair_jastrow) {
    const std::size_t d_u = cfg_.pair_jastrow_ctx_dim;
    const std::size_t d_h = cfg_.pair_jastrow_hidden_dim;
    const std::size_t pair_in = kPairFeatDim + 2 * d_u;

    // `b1` (zeros) + `w1` paired as bias+weight block
    alloc_linear("neural_jastrow/w1", pair_in, d_h, ne * ne, true, 1.0, 0.0, lay_.nj.w1);
    lay_.nj.off_b1 = lay_.nj.w1.off_b;
    // `w2` (0.05x init)
    alloc_linear("neural_jastrow/w2", d_h, 1, ne * ne, false, 0.05, 0.0, lay_.nj.w2);
    // `w_u`
    alloc_linear("neural_jastrow/w_u", d_g, d_u, ne, false, 1.0, 0.0, lay_.nj.w_u);
  }

  // 7. `orbital_1e/{c}/[b, w]`
  lay_.orbital_1e.resize(n_ch);
  for (std::size_t c = 0; c < n_ch; ++c) {
    alloc_linear("orbital_1e/" + std::to_string(c), d_g, k_tot * ne,
                 lay_.active_spin_counts[c], cfg_.bias_orbitals, 1.0, 1.0, lay_.orbital_1e[c]);
  }

  // 8. `orbital_lr/{c}/w` (0.2x init)
  lay_.orbital_lr.resize(n_ch);
  for (std::size_t c = 0; c < n_ch; ++c) {
    alloc_linear("orbital_lr/" + std::to_string(c), d_a, k_tot * R,
                 lay_.active_spin_counts[c], false, 0.2, 0.0, lay_.orbital_lr[c]);
  }

  assert(cur_offset == theta_.size());
  use_sigma_floor_ = (cfg_.envelope_sigma_min > 0.0) &&
                     envelope_uses_signed_sigma(cfg_.envelope.kind);
  use_pi_norm_ = cfg_.normalize_envelope_pi && (sys_.num_atoms() > 0) &&
                 envelope_uses_pi_norm(cfg_.envelope.kind);
  use_lr_head_norm_ = cfg_.normalize_lowrank_heads && (cfg_.lowrank_rank > 0) && (lay_.k_tot > 0) &&
                      (lay_.many_body_dim > 0) && (sys_.num_electrons() > 0);
  refresh_theta_eval();
}

void NodusFormerWavefunction::refresh_theta_eval() {
  if (!use_sigma_floor_ && !use_pi_norm_ && !use_lr_head_norm_) {
    theta_eval_.clear();
    return;
  }
  theta_eval_ = theta_;
  auto apply_transforms = [&](const EnvelopeSpec& spec) {
    for (const auto& cm : spec.channels) {
      if (use_sigma_floor_) {
        const std::size_t sz = blocks_[cm.blk_sigma].size;
        double* dst = theta_eval_.data() + cm.off_sigma;
        const double* src = theta_.data() + cm.off_sigma;
        for (std::size_t k = 0; k < sz; ++k) {
          dst[k] = eval_sigma_eff(src[k], cfg_.envelope_sigma_min);
        }
      }
      if (use_pi_norm_) {
        const std::size_t n_cols = envelope_pi_cols(spec, cm);
        apply_pi_rms_norm_cols(spec.natoms, n_cols, theta_.data() + cm.off_pi,
                               theta_eval_.data() + cm.off_pi);
      }
    }
  };
  apply_transforms(lay_.env_1e_spec);
  apply_transforms(lay_.env_lr_spec);
  if (use_lr_head_norm_) {
    for (const auto& olr : lay_.orbital_lr) {
      apply_olr_det_rms_norm(lay_.many_body_dim, lay_.k_tot, cfg_.lowrank_rank,
                             theta_.data() + olr.off_w, theta_eval_.data() + olr.off_w);
    }
    apply_lv_det_rms_norm(lay_.k_tot, cfg_.lowrank_rank, sys_.num_electrons(),
                          theta_.data() + lay_.off_lowrank_v,
                          theta_eval_.data() + lay_.off_lowrank_v);
  }
}

void NodusFormerWavefunction::set_spins(std::vector<double> spins) {
  if (spins.size() != sys_.num_electrons()) {
    throw std::invalid_argument("NodusFormerWavefunction::set_spins: length mismatch");
  }
  spins_ = std::move(spins);
  ++param_version_;
}

void NodusFormerWavefunction::get_params(double* out) const {
  std::memcpy(out, theta_.data(), theta_.size() * sizeof(double));
}

void NodusFormerWavefunction::set_params(const double* in) {
  std::memcpy(theta_.data(), in, theta_.size() * sizeof(double));
  refresh_theta_eval();
  ++param_version_;
}

// =============================================================================
// Primal Evaluation (`eval_orbitals`, `eval_log_psi`, `eval_states_log_psi`)
// =============================================================================

namespace {
struct ElectronPair {
  double rbf[kNumRbfPerSpin];
  double neural_jastrow;
};

// Column-major upper triangle, excluding the diagonal.
std::size_t pair_index(std::size_t i, std::size_t j) {
  if (i > j) std::swap(i, j);
  return j * (j - 1) / 2 + i;
}
}  // namespace

struct NodusFormerWavefunction::ElectronState : SingleElectronState {
  const NodusFormerWavefunction* owner = nullptr;
  std::uint64_t version = 0;
  std::vector<double> layers;  // [layer, electron, embed_dim]
  std::vector<ElectronPair> pairs;
  std::vector<double> layer0_logits;  // [head, query, key] before softmax
  long double neural_sum = 0;
};

struct NodusFormerWavefunction::StreamUpdate {
  const ElectronState* base;
  std::size_t electron;
  double* save;  // All rows during initialization, only the moved rows during acceptance.
  ElectronPair* pairs;  // Full triangle during initialization, incident pairs during trial.
  long double& neural_sum;
  double* save_logits;  // Full at initialization, one row and column per head on acceptance.
};

void NodusFormerWavefunction::eval_backbone_primal(const RawCoordFeatures& raw,
                                                   core::MatrixView<double> g_out,
                                                   core::MatrixView<double> a_out,
                                                   core::Arena& arena, const StreamUpdate* update) const {
  core::ArenaScope scope(arena);
  const std::size_t N = sys_.num_electrons();
  const std::size_t d_g = cfg_.embed_dim;
  const std::size_t d_a = lay_.many_body_dim;
  const std::size_t d_qk = cfg_.num_heads * cfg_.qk_dim;
  const double inv_sqrt_qk = 1.0 / std::sqrt(static_cast<double>(cfg_.qk_dim));

  // 1e features + spin
  core::MatrixView<double> ae_f = core::make_arena_matrix<double>(arena, N, lay_.feat_spec.d1_in, false);
  eval_input_features_primal(lay_.feat_spec, raw, ae_f, core::TensorView<double>{});

  const std::size_t d_in = lay_.feat_spec.d1_in + 1;
  core::MatrixView<double> feat = core::make_arena_matrix<double>(arena, N, d_in, false);
  for (std::size_t i = 0; i < N; ++i) {
    std::memcpy(feat.row_ptr(i), ae_f.row_ptr(i), lay_.feat_spec.d1_in * sizeof(double));
    feat(i, lay_.feat_spec.d1_in) = spins_[i];
  }

  const bool trial = update && update->base;
  const std::size_t first = trial ? update->electron : 0;
  const std::size_t rows = trial ? 1 : N;
  auto g_rows = core::MatrixView<double>(g_out.row_ptr(first), rows, d_g);
  auto g0 = core::make_arena_matrix<double>(arena, rows, d_g, false);
  core::linalg::gemm(core::ConstMatrixView(feat.row_ptr(first), rows, d_in),
                     core::ConstMatrixView(theta_.data() + lay_.embed.off_w, d_in, d_g), g0);
  std::copy_n(g0.data(), rows * d_g, g_rows.data());

  // Pair RBF features [N*N, 32]
  core::MatrixView<double> pair_f = core::make_arena_matrix<double>(arena, N * N, kPairFeatDim, true);
  for (std::size_t j = 1; j < N; ++j) {
    for (std::size_t i = 0; i < j; ++i) {
      const auto p = pair_index(i, j);
      const bool incident = trial && (i == first || j == first);
      double* dst = pair_f.row_ptr(i * N + j) +
                    (spins_[i] * spins_[j] > 0.0 ? 0 : kNumRbfPerSpin);
      if (trial && !incident) {
        std::copy_n(update->base->pairs[p].rbf, kNumRbfPerSpin, dst);
      } else {
        const double* ee = &raw.ee(i, j, 0);
        eval_rbf_16(ee[0] * ee[0] + ee[1] * ee[1] + ee[2] * ee[2], cfg_.use_core_rbf(), dst);
        if (update) {
          const auto row = trial ? (first == i ? j - 1 : i) : p;
          std::copy_n(dst, kNumRbfPerSpin, update->pairs[row].rbf);
        }
      }
      std::copy_n(pair_f.row_ptr(i * N + j), kPairFeatDim, pair_f.row_ptr(j * N + i));
    }
  }

  core::MatrixView<double> q_buf = core::make_arena_matrix<double>(arena, N, d_qk, false);
  core::MatrixView<double> k_buf = core::make_arena_matrix<double>(arena, N, d_qk, false);
  core::MatrixView<double> v_buf = core::make_arena_matrix<double>(arena, N, d_a, false);
  core::MatrixView<double> b_buf = core::make_arena_matrix<double>(arena, N * N, cfg_.num_heads, false);
  core::MatrixView<double> tmp_a = core::make_arena_matrix<double>(arena, N, d_a, false);

  std::size_t d_idx = 0;
  for (std::size_t t = 0; t < cfg_.num_layers; ++t) {
    // 1e MLP residual + g0 injection + RMSNorm
    core::MatrixView<double> z = g_rows;
    for (const LinearRef& mr : lay_.mlp[t]) {
      core::MatrixView<double> zn = core::make_arena_matrix<double>(arena, rows, mr.out_dim, false);
      core::linalg::gemm(z, core::ConstMatrixView(theta_.data() + mr.off_w, mr.in_dim, mr.out_dim), zn);
      const double* bv = theta_.data() + mr.off_b;
      for (std::size_t i = 0; i < rows; ++i) {
        double* row = zn.row_ptr(i);
        for (std::size_t c = 0; c < mr.out_dim; ++c) row[c] = std::tanh(row[c] + bv[c]);
      }
      z = zn;
    }
    if (t == 0) {
      for (std::size_t i = 0; i < rows * d_g; ++i) g_rows.data()[i] += z.data()[i];
    } else {
      const double* gs = theta_.data() + lay_.g0_scale[t - 1].off;
      for (std::size_t i = 0; i < rows; ++i) {
        double* gr = g_rows.row_ptr(i);
        const double* zr = z.row_ptr(i);
        const double* g0r = g0.row_ptr(i);
        for (std::size_t c = 0; c < d_g; ++c) gr[c] += zr[c] + gs[c] * g0r[c];
      }
    }
    if (cfg_.use_layer_norm) {
      apply_rmsnorm_primal(g_rows, theta_.data() + lay_.norm_g[t].off, g_rows);
    }

    if (update && update->save) {
      std::copy_n(g_rows.data(), rows * d_g, update->save + t * rows * d_g);
    }
    if (trial) {
      const double* accepted = update->base->layers.data() + t * N * d_g;
      std::copy_n(accepted, first * d_g, g_out.data());
      const std::size_t after = (first + 1) * d_g;
      std::copy_n(accepted + after, N * d_g - after, g_out.data() + after);
    }

    if (t == 0) {
      const AttnL0Ref& a0 = lay_.attn_l0;
      core::linalg::gemm(g_out, core::ConstMatrixView(theta_.data() + a0.q_w.off_w, d_g, d_qk), q_buf);
      core::linalg::scal(N * d_qk, inv_sqrt_qk, q_buf.data());
      core::linalg::gemm(g_out, core::ConstMatrixView(theta_.data() + a0.k_w.off_w, d_g, d_qk), k_buf);
      core::linalg::gemm(g_out, core::ConstMatrixView(theta_.data() + a0.v_w.off_w, d_g, d_a), v_buf);
      // The pair bias is symmetric. One projection supplies both incident directions.
      const auto pair_begin = trial ? first * N : 0;
      const auto pair_count = trial ? N : N * N;
      core::MatrixView<double> bias(b_buf.data(), pair_count, cfg_.num_heads);
      core::linalg::gemm(core::ConstMatrixView(pair_f.row_ptr(pair_begin), pair_count, kPairFeatDim),
                         core::ConstMatrixView(theta_.data() + a0.pair_w.off_w, kPairFeatDim, cfg_.num_heads),
                         bias);
      eval_biased_attention_primal(q_buf, k_buf, v_buf, bias, cfg_.num_heads, cfg_.qk_dim, cfg_.heads_dim,
                                   a0.has_out_proj ? tmp_a : a_out, /*accum_out=*/false, nullptr, arena,
                                   trial ? update->base->layer0_logits.data() : nullptr,
                                   update ? update->save_logits : nullptr, first);
      if (a0.has_out_proj) {
        core::linalg::gemm(tmp_a, core::ConstMatrixView(theta_.data() + a0.o_w.off_w, d_a, d_a), a_out);
      }
      if (cfg_.use_l0_residual) {
        if (a0.has_res_proj) {
          core::linalg::gemm(core::linalg::Transpose::kNoTrans, core::linalg::Transpose::kNoTrans,
                             N, d_a, d_g, 1.0, g_out.data(), d_g,
                             theta_.data() + a0.res_w.off_w, d_a, 1.0, a_out.data(), d_a);
        } else {
          for (std::size_t idx = 0; idx < N * d_a; ++idx) a_out.data()[idx] += g_out.data()[idx];
        }
      }
      if (cfg_.use_layer_norm) {
        apply_rmsnorm_primal(a_out, theta_.data() + lay_.norm_a0.off, a_out);
      }
    } else if (d_idx < lay_.dense_steps.size() && lay_.dense_steps[d_idx] == t) {
      const DenseAttnRef& da = lay_.dense_attn[d_idx];
      core::linalg::gemm(g_out, core::ConstMatrixView(theta_.data() + da.q_w.off_w, d_g, d_qk), q_buf);
      if (!da.is_dense_v) {
        core::linalg::gemm(core::linalg::Transpose::kNoTrans, core::linalg::Transpose::kNoTrans,
                           N, d_qk, d_a, 1.0, a_out.data(), d_a, theta_.data() + da.q_w_a.off_w, d_qk,
                           1.0, q_buf.data(), d_qk);
      }
      core::linalg::scal(N * d_qk, inv_sqrt_qk, q_buf.data());
      core::linalg::gemm(g_out, core::ConstMatrixView(theta_.data() + da.k_w.off_w, d_g, d_qk), k_buf);
      core::linalg::gemm(g_out, core::ConstMatrixView(theta_.data() + da.v_w.off_w, d_g, d_a), v_buf);
      if (da.is_dense_v) {
        core::linalg::gemm(core::linalg::Transpose::kNoTrans, core::linalg::Transpose::kNoTrans,
                           N, d_a, d_a, 1.0, a_out.data(), d_a, theta_.data() + da.v_w_a.off_w, d_a,
                           1.0, v_buf.data(), d_a);
      }
      core::linalg::gemm(pair_f, core::ConstMatrixView(theta_.data() + da.pair_w.off_w, kPairFeatDim, cfg_.num_heads), b_buf);
      if (da.has_out_proj) {
        eval_biased_attention_primal(q_buf, k_buf, v_buf, b_buf, cfg_.num_heads, cfg_.qk_dim, cfg_.heads_dim,
                                     tmp_a, /*accum_out=*/false, nullptr, arena);
        core::linalg::gemm(core::linalg::Transpose::kNoTrans, core::linalg::Transpose::kNoTrans,
                           N, d_a, d_a, 1.0, tmp_a.data(), d_a, theta_.data() + da.o_w.off_w, d_a,
                           1.0, a_out.data(), d_a);
      } else {
        eval_biased_attention_primal(q_buf, k_buf, v_buf, b_buf, cfg_.num_heads, cfg_.qk_dim, cfg_.heads_dim,
                                     a_out, /*accum_out=*/true, nullptr, arena);
      }

      // Fused dense MLP: a = a + tanh(g @ w_ga + b_a + a @ w_aa)
      const DenseMlpRef& dm = lay_.dense_mlp[d_idx];
      core::linalg::gemm(g_out, core::ConstMatrixView(theta_.data() + dm.w_ga.off_w, d_g, d_a), tmp_a);
      core::linalg::gemm(core::linalg::Transpose::kNoTrans, core::linalg::Transpose::kNoTrans,
                         N, d_a, d_a, 1.0, a_out.data(), d_a, theta_.data() + dm.w_aa.off_w, d_a,
                         1.0, tmp_a.data(), d_a);
      const double* ba = theta_.data() + dm.off_b_a;
      for (std::size_t i = 0; i < N; ++i) {
        double* ar = a_out.row_ptr(i);
        const double* tr = tmp_a.row_ptr(i);
        for (std::size_t c = 0; c < d_a; ++c) ar[c] += std::tanh(tr[c] + ba[c]);
      }
      if (cfg_.use_layer_norm) {
        apply_rmsnorm_primal(a_out, theta_.data() + lay_.dense_norm_a[d_idx].off, a_out);
      }
      ++d_idx;
    }
  }
}

void NodusFormerWavefunction::eval_factors_primal(const RawCoordFeatures& raw,
                                                  core::MatrixView<double> g_out,
                                                  core::TensorView<double> a1e_k_n_n,
                                                  core::TensorView<double> plr_k_n_r,
                                                  core::Arena& arena, const StreamUpdate* update,
                                                  double* j_mb_out) const {
  core::ArenaScope scope(arena);
  const std::size_t N = sys_.num_electrons();
  const std::size_t na = sys_.num_atoms();
  const std::size_t k_tot = lay_.k_tot;
  const std::size_t R = cfg_.lowrank_rank;
  const std::size_t d_g = cfg_.embed_dim;
  const std::size_t d_a = lay_.many_body_dim;

  core::MatrixView<double> a_mat = core::make_arena_matrix<double>(arena, N, d_a, false);
  eval_backbone_primal(raw, g_out, a_mat, arena, update);
  if (j_mb_out != nullptr) {
    double j_mb = 0.0;
    if (lay_.mbj.enabled) {
      const std::size_t d_h = cfg_.mb_jastrow_hidden_dim;
      core::MatrixView<double> h_mb = core::make_arena_matrix<double>(arena, N, d_h, false);
      core::linalg::gemm(a_mat, core::ConstMatrixView(theta_.data() + lay_.mbj.w1.off_w, d_a, d_h),
                         h_mb);
      const double* b1 = theta_.data() + lay_.mbj.off_b1;
      const double* w2 = theta_.data() + lay_.mbj.w2.off_w;
      for (std::size_t i = 0; i < N; ++i) {
        const double* hr = h_mb.row_ptr(i);
        for (std::size_t c = 0; c < d_h; ++c) j_mb += w2[c] * std::tanh(hr[c] + b1[c]);
      }
    }
    *j_mb_out = j_mb;
  }

  for (std::size_t ch = 0; ch < lay_.active_spin_counts.size(); ++ch) {
    const std::size_t ns = lay_.active_spin_counts[ch];
    const std::size_t s0 = lay_.active_spin_offsets[ch];

    core::ConstTensorView ae_ch(raw.ae.data() + s0 * na * 3, {ns, na, 3});
    core::ConstMatrixView rae_ch(raw.r_ae.data() + s0 * na, ns, na);

    // 1e orbitals
    const double* env_theta = eval_theta_data();
    const std::size_t m1 = k_tot * N;
    core::MatrixView<double> env1 = core::make_arena_matrix<double>(arena, ns, m1, false);
    eval_envelope_channel_primal(lay_.env_1e_spec, ch, env_theta, ae_ch, rae_ch, env1, arena);

    const LinearRef& o1 = lay_.orbital_1e[ch];
    core::MatrixView<double> o1_mat = core::make_arena_matrix<double>(arena, ns, m1, false);
    core::linalg::gemm(core::ConstMatrixView(g_out.row_ptr(s0), ns, d_g),
                       core::ConstMatrixView(theta_.data() + o1.off_w, d_g, m1), o1_mat);
    const double* b1 = o1.has_bias ? (theta_.data() + o1.off_b) : nullptr;
    for (std::size_t i = 0; i < ns; ++i) {
      for (std::size_t k = 0; k < k_tot; ++k) {
        for (std::size_t j = 0; j < N; ++j) {
          const std::size_t col = k * N + j;
          const double lin = o1_mat(i, col) + (b1 ? b1[col] : 0.0);
          a1e_k_n_n(k, s0 + i, j) = lin * env1(i, col);
        }
      }
    }

    // low-rank factor P: [k_tot, N, R]
    const std::size_t mr = k_tot * R;
    core::MatrixView<double> envr = core::make_arena_matrix<double>(arena, ns, mr, false);
    eval_envelope_channel_primal(lay_.env_lr_spec, ch, env_theta, ae_ch, rae_ch, envr, arena);

    const LinearRef& olr = lay_.orbital_lr[ch];
    core::MatrixView<double> olr_mat = core::make_arena_matrix<double>(arena, ns, mr, false);
    core::linalg::gemm(core::ConstMatrixView(a_mat.row_ptr(s0), ns, d_a),
                       core::ConstMatrixView(env_theta + olr.off_w, d_a, mr), olr_mat);
    for (std::size_t i = 0; i < ns; ++i) {
      for (std::size_t k = 0; k < k_tot; ++k) {
        for (std::size_t r = 0; r < R; ++r) {
          const std::size_t col = k * R + r;
          plr_k_n_r(k, s0 + i, r) = olr_mat(i, col) * envr(i, col);
        }
      }
    }
  }
}

double NodusFormerWavefunction::eval_neural_jastrow_primal(const RawCoordFeatures& raw,
                                                           core::ConstMatrixView g,
                                                           core::Arena& arena, const StreamUpdate* update) const {
  if (!lay_.nj.enabled) return 0.0;
  core::ArenaScope scope(arena);
  const std::size_t N = sys_.num_electrons();
  const std::size_t d_g = cfg_.embed_dim;
  const std::size_t d_u = cfg_.pair_jastrow_ctx_dim;
  const std::size_t d_h = cfg_.pair_jastrow_hidden_dim;
  const std::size_t pair_in = kPairFeatDim + 2 * d_u;
  const net::PairDamping<double> damping(cfg_.pair_jastrow_r0, cfg_.pair_jastrow_cutoff);

  if (N < 2) return 0.0;
  const bool trial = update && update->base;
  const std::size_t count = trial ? N - 1 : N * (N - 1) / 2;
  // The two passes use identical compact rows for the MLP input and its damped output.
  auto for_each_pair = [&](auto&& visit) {
    if (trial) {
      for (std::size_t row = 0; row < count; ++row) {
        visit(row, update->electron, row + (row >= update->electron));
      }
    } else {
      for (std::size_t j = 1; j < N; ++j)
        for (std::size_t i = 0; i < j; ++i) visit(pair_index(i, j), i, j);
    }
  };
  core::MatrixView<double> u_ctx = core::make_arena_matrix<double>(arena, N, d_u, false);
  core::linalg::gemm(g, core::ConstMatrixView(theta_.data() + lay_.nj.w_u.off_w, d_g, d_u), u_ctx);

  auto pctx = core::make_arena_matrix<double>(arena, count, pair_in, true);
  for_each_pair([&](std::size_t row, std::size_t i, std::size_t j) {
    double* dst = pctx.row_ptr(row);
    const auto off = spins_[i] * spins_[j] > 0.0 ? 0 : kNumRbfPerSpin;
    if (update) {
      std::copy_n(update->pairs[row].rbf, kNumRbfPerSpin, dst + off);
    } else {
      const double* ee = &raw.ee(i, j, 0);
      eval_rbf_16(ee[0] * ee[0] + ee[1] * ee[1] + ee[2] * ee[2], cfg_.use_core_rbf(), dst + off);
    }
    for (std::size_t c = 0; c < d_u; ++c) {
      dst[kPairFeatDim + c] = 0.5 * (u_ctx(i, c) + u_ctx(j, c));
      const double diff = u_ctx(i, c) - u_ctx(j, c);
      dst[kPairFeatDim + d_u + c] = 0.5 * diff * diff;
    }
  });

  core::MatrixView<double> h_mat = core::make_arena_matrix<double>(arena, count, d_h, false);
  core::linalg::gemm(pctx, core::ConstMatrixView(theta_.data() + lay_.nj.w1.off_w, pair_in, d_h), h_mat);
  const double* b1 = theta_.data() + lay_.nj.off_b1;
  for (std::size_t p = 0; p < count; ++p) {
    double* hr = h_mat.row_ptr(p);
    for (std::size_t c = 0; c < d_h; ++c) hr[c] = std::tanh(hr[c] + b1[c]);
  }

  core::MatrixView<double> z_mat = core::make_arena_matrix<double>(arena, count, 1, false);
  core::linalg::gemm(h_mat, core::ConstMatrixView(theta_.data() + lay_.nj.w2.off_w, d_h, 1), z_mat);

  long double sum = trial ? update->base->neural_sum : 0;
  for_each_pair([&](std::size_t row, std::size_t i, std::size_t j) {
    const double* ee = &raw.ee(i, j, 0);
    const double u_sq = ee[0] * ee[0] + ee[1] * ee[1] + ee[2] * ee[2];
    const double contribution = damping.value(cfg_.pair_jastrow_scale, u_sq) *
                                std::tanh(z_mat(row, 0));
    if (trial) sum -= update->base->pairs[pair_index(i, j)].neural_jastrow;
    sum += contribution;
    if (update) update->pairs[row].neural_jastrow = contribution;
  });
  if (update) update->neural_sum = sum;
  return static_cast<double>(sum);
}

std::vector<core::Tensor<double>> NodusFormerWavefunction::eval_orbitals(
    core::ConstMatrixView R, core::Arena& arena) const {
  core::ArenaScope scope(arena);
  const std::size_t N = sys_.num_electrons();
  const std::size_t k_tot = lay_.k_tot;
  const std::size_t rank = cfg_.lowrank_rank;
  core::ConstMatrixView R_ne3(R.data(), N, 3);
  RawCoordFeatures raw = construct_raw_coord_features(R_ne3, atoms_tensor_.matrix_view(), arena);

  core::MatrixView<double> g_mat = core::make_arena_matrix<double>(arena, N, cfg_.embed_dim, false);
  core::TensorView<double> a1e(arena.alloc<double>(k_tot * N * N), {k_tot, N, N});
  core::TensorView<double> plr(arena.alloc<double>(k_tot * N * rank), {k_tot, N, rank});
  eval_factors_primal(raw, g_mat, a1e, plr, arena);

  core::Tensor<double> out({k_tot, N, N});
  std::memcpy(out.data(), a1e.data(), k_tot * N * N * sizeof(double));
  const double* v_ptr = eval_theta_data() + lay_.off_lowrank_v;
  for (std::size_t k = 0; k < k_tot; ++k) {
    core::linalg::gemm(core::linalg::Transpose::kNoTrans, core::linalg::Transpose::kNoTrans,
                       N, N, rank, 1.0,
                       plr.data() + k * N * rank, rank,
                       v_ptr + k * rank * N, N,
                       1.0, out.data() + k * N * N, N);
  }
  return {std::move(out)};
}

void NodusFormerWavefunction::eval_states_log_psi(core::ConstMatrixView R,
                                                  PsiVal* states_out,
                                                  core::Arena& arena) const {
  eval_states_primal(R, states_out, arena, nullptr);
}

void NodusFormerWavefunction::eval_states_primal(core::ConstMatrixView R, PsiVal* states_out,
                                                 core::Arena& arena, const StreamUpdate* update) const {
  core::ArenaScope scope(arena);
  const std::size_t N = sys_.num_electrons();
  const std::size_t k_tot = lay_.k_tot;
  const std::size_t rank = cfg_.lowrank_rank;
  core::ConstMatrixView R_ne3(R.data(), N, 3);
  RawCoordFeatures raw = construct_raw_coord_features(R_ne3, atoms_tensor_.matrix_view(), arena);

  core::MatrixView<double> g_mat = core::make_arena_matrix<double>(arena, N, cfg_.embed_dim, false);
  core::TensorView<double> a1e(arena.alloc<double>(k_tot * N * N), {k_tot, N, N});
  core::TensorView<double> plr(arena.alloc<double>(k_tot * N * rank), {k_tot, N, rank});
  double j_mb = 0.0;
  eval_factors_primal(raw, g_mat, a1e, plr, arena, update, &j_mb);

  const double* v_ptr = eval_theta_data() + lay_.off_lowrank_v;
  core::MatrixView<double> mat_k = core::make_arena_matrix<double>(arena, N, N, false);
  double* signs_k = arena.alloc<double>(k_tot);
  double* logdets_k = arena.alloc<double>(k_tot);

  for (std::size_t k = 0; k < k_tot; ++k) {
    std::memcpy(mat_k.data(), a1e.data() + k * N * N, N * N * sizeof(double));
    core::linalg::gemm(core::linalg::Transpose::kNoTrans, core::linalg::Transpose::kNoTrans,
                       N, N, rank, 1.0,
                       plr.data() + k * N * rank, rank,
                       v_ptr + k * rank * N, N,
                       1.0, mat_k.data(), N);
    const auto sd = core::linalg::slogdet(mat_k, &arena);
    signs_k[k] = (std::isfinite(sd.sign) && std::isfinite(sd.logabsdet)) ? sd.sign : 0.0;
    logdets_k[k] = (signs_k[k] == 0.0) ? -std::numeric_limits<double>::infinity() : sd.logabsdet;
  }

  double j_total = j_mb;
  if (lay_.jas_spec.kind == JastrowKind::kSimpleEE) {
    j_total += eval_jastrow_primal(lay_.jas_spec, theta_.data(), raw);
  }
  if (lay_.has_en_jastrow) {
    j_total += eval_en_jastrow_primal(N, sys_.num_atoms(), theta_.data() + lay_.off_en_jastrow,
                                      raw.r_ae);
  }
  if (lay_.nj.enabled) {
    j_total += eval_neural_jastrow_primal(raw, g_mat, arena, update);
  }

  const std::size_t K = cfg_.determinants;
  double* eff_ld = arena.alloc<double>(K);
  for (std::size_t s = 0; s < num_states_; ++s) {
    const std::size_t k0 = s * K;
    double mean_w = 0.0;
    if (lay_.has_det_weights) {
      const double* dw = theta_.data() + lay_.off_det_log_weights + k0;
      for (std::size_t k = 0; k < K; ++k) mean_w += dw[k];
      mean_w /= static_cast<double>(K);
      for (std::size_t k = 0; k < K; ++k) eff_ld[k] = logdets_k[k0 + k] + (dw[k] - mean_w);
    } else {
      for (std::size_t k = 0; k < K; ++k) eff_ld[k] = logdets_k[k0 + k];
    }
    double max_ld = -std::numeric_limits<double>::infinity();
    for (std::size_t k = 0; k < K; ++k) {
      if (signs_k[k0 + k] == 0.0) continue;
      if (eff_ld[k] > max_ld) max_ld = eff_ld[k];
    }
    double sum = 0.0;
    if (std::isfinite(max_ld)) {
      for (std::size_t k = 0; k < K; ++k) {
        if (signs_k[k0 + k] == 0.0) continue;
        sum += signs_k[k0 + k] * std::exp(eff_ld[k] - max_ld);
      }
    }
    if (!std::isfinite(sum)) sum = 0.0;
    double sign = (sum > 0.0) ? 1.0 : ((sum < 0.0) ? -1.0 : 0.0);
    double log_out = (sum == 0.0) ? -std::numeric_limits<double>::infinity()
                                  : (std::log(std::abs(sum)) + max_ld);
    log_out += j_total;
    if (s < cfg_.state_scale.size()) log_out += cfg_.state_scale[s];
    states_out[s] = PsiVal{sign, log_out, false};
  }
}

std::unique_ptr<SingleElectronState> NodusFormerWavefunction::init_single_electron(
    core::ConstMatrixView R, core::Arena& arena) const {
  if (num_states_ != 1) throw std::logic_error("Single-electron state requires one wavefunction state");
  auto state = std::make_unique<ElectronState>();
  const auto ne = sys_.num_electrons();
  state->positions.resize({ne, 3}, false);
  for (std::size_t i = 0; i < R.rows(); ++i) {
    std::copy_n(R.row_ptr(i), R.cols(), state->positions.data() + i * R.cols());
  }
  state->layers.resize(cfg_.num_layers * ne * cfg_.embed_dim);
  state->pairs.assign(ne * (ne - 1) / 2, ElectronPair{});
  state->layer0_logits.resize(cfg_.num_heads * ne * ne);
  state->neural_sum = 0;
  state->owner = this;
  state->version = param_version_;
  const StreamUpdate update{nullptr, 0, state->layers.data(), state->pairs.data(),
                            state->neural_sum, state->layer0_logits.data()};
  eval_states_primal(state->positions.matrix_view(), &state->current_psi, arena, &update);
  return state;
}

PsiVal NodusFormerWavefunction::eval_trial(const ElectronState& state, std::size_t electron,
                                           const double* position, ElectronState* commit,
                                           core::Arena& arena) const {
  core::ArenaScope scope(arena);
  auto trial = core::make_arena_matrix<double>(arena, sys_.num_electrons(), 3, false);
  std::copy_n(state.positions.data(), trial.size(), trial.data());
  std::copy_n(position, 3, trial.row_ptr(electron));
  const auto ne = sys_.num_electrons();
  const auto width = cfg_.embed_dim;
  auto* pairs = arena.alloc_zero<ElectronPair>(ne - 1);
  auto* rows = commit ? arena.alloc<double>(cfg_.num_layers * width) : nullptr;
  long double neural_sum = 0;
  double* logits = commit ? arena.alloc<double>(cfg_.num_heads * 2 * ne) : nullptr;
  const StreamUpdate update{&state, electron, rows, pairs, neural_sum, logits};
  PsiVal psi;
  eval_states_primal(trial, &psi, arena, &update);
  if (commit) {
    for (std::size_t t = 0; t < cfg_.num_layers; ++t) {
      std::copy_n(rows + t * width, width, commit->layers.data() + (t * ne + electron) * width);
    }
    for (std::size_t row = 0; row + 1 < ne; ++row) {
      const auto other = row + (row >= electron);
      commit->pairs[pair_index(electron, other)] = pairs[row];
    }
    for (std::size_t h = 0; h < cfg_.num_heads; ++h) {
      double* head = commit->layer0_logits.data() + h * ne * ne;
      const double* row = logits + 2 * h * ne;
      std::copy_n(row, ne, head + electron * ne);
      for (std::size_t i = 0; i < ne; ++i) {
        if (i != electron) head[i * ne + electron] = row[ne + i];
      }
    }
    long double exact_neural_sum = 0;
    for (const auto& p : commit->pairs) exact_neural_sum += p.neural_jastrow;
    commit->neural_sum = exact_neural_sum;
    std::copy_n(position, 3, commit->positions.matrix_view().row_ptr(electron));
    commit->current_psi = psi;
  }
  return psi;
}

PsiVal NodusFormerWavefunction::ratio_single_electron(const SingleElectronState& base,
                                                      std::size_t electron, const double* position,
                                                      core::Arena& arena) const {
  const auto* state = dynamic_cast<const ElectronState*>(&base);
  if (!supports_single_electron() || state == nullptr) {
    return Wavefunction::ratio_single_electron(base, electron, position, arena);
  }
  if (state->owner != this || state->version != param_version_) {
    core::ArenaScope scope(arena);
    const auto ne = sys_.num_electrons();
    auto trial = core::make_arena_matrix<double>(arena, ne, 3, false);
    std::copy_n(state->positions.data(), trial.size(), trial.data());
    const PsiVal den = eval_log_psi(trial, arena);
    std::copy_n(position, 3, trial.row_ptr(electron));
    const PsiVal num = eval_log_psi(trial, arena);
    return PsiVal::ratio(num, den);
  }
  return PsiVal::ratio(eval_trial(*state, electron, position, nullptr, arena), state->current_psi);
}

void NodusFormerWavefunction::accept_single_electron(SingleElectronState& base, std::size_t electron,
                                                     const double* position, core::Arena& arena) const {
  auto* state = dynamic_cast<ElectronState*>(&base);
  if (!supports_single_electron() || state == nullptr) {
    Wavefunction::accept_single_electron(base, electron, position, arena);
    return;
  }
  if (state->owner != this || state->version != param_version_) {
    const auto ne = sys_.num_electrons();
    std::copy_n(position, 3, state->positions.matrix_view().row_ptr(electron));
    state->layers.resize(cfg_.num_layers * ne * cfg_.embed_dim);
    state->pairs.assign(ne * (ne - 1) / 2, ElectronPair{});
    state->layer0_logits.resize(cfg_.num_heads * ne * ne);
    state->neural_sum = 0;
    state->owner = this;
    state->version = param_version_;
    const StreamUpdate update{nullptr, 0, state->layers.data(), state->pairs.data(),
                              state->neural_sum, state->layer0_logits.data()};
    eval_states_primal(state->positions.matrix_view(), &state->current_psi, arena, &update);
    return;
  }
  eval_trial(*state, electron, position, state, arena);
}

PsiVal NodusFormerWavefunction::eval_log_psi(core::ConstMatrixView R, core::Arena& arena) const {
  assert(num_states_ == 1);
  PsiVal out;
  eval_states_log_psi(R, &out, arena);
  return out;
}

// =============================================================================
// Analytical Forward-Laplacian (`eval_states_jet`, `eval_jet`)
// =============================================================================

void NodusFormerWavefunction::eval_states_jet(core::ConstMatrixView R,
                                              JetEvalResult* jets_out,
                                              core::MatrixView<double> grad_log_abs_s_x_d,
                                              core::MatrixView<double> grad_phase_s_x_d,
                                              core::Arena& arena,
                                              const double* metric_chol_LT) const {
  (void)grad_phase_s_x_d;
  core::ArenaScope scope(arena);
  const std::size_t N = sys_.num_electrons();
  const std::size_t na = sys_.num_atoms();
  const std::size_t D = 3 * N;
  const std::size_t d_g = cfg_.embed_dim;
  const std::size_t d_a = lay_.many_body_dim;
  const std::size_t d_qk = cfg_.num_heads * cfg_.qk_dim;
  const std::size_t k_tot = lay_.k_tot;
  const std::size_t rank = cfg_.lowrank_rank;
  const double inv_sqrt_qk = 1.0 / std::sqrt(static_cast<double>(cfg_.qk_dim));
  core::ConstMatrixView R_ne3(R.data(), N, 3);

  // 1. Build 1e feature Jet and extract exact 5-plane (`coord_dim = 3`) 1e-sparse representation!
  std::vector<core::jet::JetView<double>> ae_locs(N);
  std::vector<core::jet::JetView<double>> rae_locs(N);
  for (std::size_t i = 0; i < N; ++i) {
    ae_locs[i] = core::jet::make_arena_jet(arena, 3, na, 3, false);
    rae_locs[i] = core::jet::make_arena_jet(arena, 3, na, 1, false);
  }
  core::jet::JetView<double> ae_feat_full =
      core::jet::make_arena_jet(arena, D, N, lay_.feat_spec.d1_in, false);
  build_one_electron_feature_jet(
      lay_.feat_spec, R_ne3, atoms_tensor_.matrix_view(), metric_chol_LT,
      ae_feat_full, ae_locs.data(), rae_locs.data(), arena);

  const std::size_t d_in = lay_.feat_spec.d1_in + 1;
  core::jet::JetView<double> feat_5p = core::jet::make_arena_jet(arena, 3, N, d_in, true);
  for (std::size_t i = 0; i < N; ++i) {
    std::memcpy(feat_5p.val_matrix().row_ptr(i), ae_feat_full.val_matrix().row_ptr(i),
                lay_.feat_spec.d1_in * sizeof(double));
    feat_5p.val_matrix()(i, lay_.feat_spec.d1_in) = spins_[i];
    std::memcpy(feat_5p.lap_matrix().row_ptr(i), ae_feat_full.lap_matrix().row_ptr(i),
                lay_.feat_spec.d1_in * sizeof(double));
    for (int c = 0; c < 3; ++c) {
      std::memcpy(feat_5p.grad_matrix(static_cast<std::size_t>(c)).row_ptr(i),
                  ae_feat_full.grad_matrix(i * 3 + static_cast<std::size_t>(c)).row_ptr(i),
                  lay_.feat_spec.d1_in * sizeof(double));
    }
  }

  // g0_5p = feat_5p @ embed
  core::jet::JetView<double> g0_5p = core::jet::make_arena_jet(arena, 3, N, d_g, false);
  core::jet::linear_jet(feat_5p,
                        core::ConstMatrixView(theta_.data() + lay_.embed.off_w, d_in, d_g),
                        nullptr, g0_5p);
  core::jet::JetView<double> g_5p = core::jet::make_arena_jet(arena, 3, N, d_g, false);
  core::jet::copy_jet(g0_5p, g_5p);

  // 2. Pair-sparse 8-plane smooth RBF features [N*N, 32]
  core::jet::JetView<double> pair_rbf_8p =
      core::jet::make_arena_jet(arena, 6, N * N, kPairFeatDim, false);
  build_pair_rbf_8plane_jet(R_ne3, spins_, metric_chol_LT, cfg_.use_core_rbf(), pair_rbf_8p);

  // 3. Fast-1e / Slow-many-body Loop Transformer
  core::jet::JetView<double> a_full = core::jet::make_arena_jet(arena, D, N, d_a, true);
  core::jet::JetView<double> q_5p = core::jet::make_arena_jet(arena, 3, N, d_qk, false);
  core::jet::JetView<double> k_5p = core::jet::make_arena_jet(arena, 3, N, d_qk, false);
  core::jet::JetView<double> v_5p = core::jet::make_arena_jet(arena, 3, N, d_a, false);
  core::jet::JetView<double> b_8p = core::jet::make_arena_jet(arena, 6, N * N, cfg_.num_heads, false);
  core::jet::JetView<double> q_full = core::jet::make_arena_jet(arena, D, N, d_qk, false);
  core::jet::JetView<double> hg_5p = core::jet::make_arena_jet(arena, 3, N, d_a, false);
  core::jet::JetView<double> ha_full = core::jet::make_arena_jet(arena, D, N, d_a, false);
  bool need_attn_out_full = lay_.attn_l0.has_out_proj;
  for (const auto& da_ref : lay_.dense_attn) {
    if (da_ref.is_dense_v || da_ref.has_out_proj) need_attn_out_full = true;
  }
  core::jet::JetView<double> attn_out_full =
      need_attn_out_full ? core::jet::make_arena_jet(arena, D, N, d_a, false)
                         : core::jet::JetView<double>{};

  std::size_t d_idx = 0;
  for (std::size_t t = 0; t < cfg_.num_layers; ++t) {
    // 1e MLP in 5 planes
    core::jet::JetView<double> z_5p = g_5p;
    for (const LinearRef& mr : lay_.mlp[t]) {
      core::jet::JetView<double> zn = core::jet::make_arena_jet(arena, 3, N, mr.out_dim, false);
      core::jet::linear_jet(z_5p,
                            core::ConstMatrixView(theta_.data() + mr.off_w, mr.in_dim, mr.out_dim),
                            theta_.data() + mr.off_b, zn);
      core::jet::tanh_jet(zn, zn);
      z_5p = zn;
    }
    core::jet::axpy_jet(1.0, z_5p, g_5p);
    if (t > 0) {
      const double* gs = theta_.data() + lay_.g0_scale[t - 1].off;
      for (std::size_t pl = 0; pl < 5; ++pl) {
        double* dst = g_5p.data() + pl * g_5p.flat_dim();
        const double* src = g0_5p.data() + pl * g0_5p.flat_dim();
        for (std::size_t i = 0; i < N; ++i) {
          for (std::size_t c = 0; c < d_g; ++c) dst[i * d_g + c] += gs[c] * src[i * d_g + c];
        }
      }
    }
    if (cfg_.use_layer_norm) {
      apply_rmsnorm_jet(g_5p, theta_.data() + lay_.norm_g[t].off, g_5p, arena);
    }

    if (t == 0) {
      const AttnL0Ref& a0 = lay_.attn_l0;
      core::jet::linear_jet(g_5p, core::ConstMatrixView(theta_.data() + a0.q_w.off_w, d_g, d_qk), nullptr, q_5p);
      core::jet::scale_jet(inv_sqrt_qk, q_5p);
      core::jet::linear_jet(g_5p, core::ConstMatrixView(theta_.data() + a0.k_w.off_w, d_g, d_qk), nullptr, k_5p);
      core::jet::linear_jet(g_5p, core::ConstMatrixView(theta_.data() + a0.v_w.off_w, d_g, d_a), nullptr, v_5p);
      core::jet::linear_jet(pair_rbf_8p,
                            core::ConstMatrixView(theta_.data() + a0.pair_w.off_w, kPairFeatDim, cfg_.num_heads),
                            nullptr, b_8p);
      if (a0.has_out_proj) {
        sparse_qk_bias_attention_jet(q_5p, k_5p, v_5p, b_8p,
                                     cfg_.num_heads, cfg_.qk_dim, cfg_.heads_dim, attn_out_full, arena);
        core::jet::linear_jet(attn_out_full,
                              core::ConstMatrixView(theta_.data() + a0.o_w.off_w, d_a, d_a),
                              nullptr, a_full);
      } else {
        sparse_qk_bias_attention_jet(q_5p, k_5p, v_5p, b_8p,
                                     cfg_.num_heads, cfg_.qk_dim, cfg_.heads_dim, a_full, arena);
      }
      if (cfg_.use_l0_residual) {
        core::jet::JetView<double> res_5p = g_5p;
        if (a0.has_res_proj) {
          res_5p = core::jet::make_arena_jet(arena, 3, N, d_a, false);
          core::jet::linear_jet(g_5p,
                                core::ConstMatrixView(theta_.data() + a0.res_w.off_w, d_g, d_a),
                                nullptr, res_5p);
        }
        for (std::size_t i = 0; i < N; ++i) {
          double* av = a_full.val_matrix().row_ptr(i);
          double* al = a_full.lap_matrix().row_ptr(i);
          const double* rv = res_5p.val_matrix().row_ptr(i);
          const double* rl = res_5p.lap_matrix().row_ptr(i);
          for (std::size_t c = 0; c < d_a; ++c) {
            av[c] += rv[c];
            al[c] += rl[c];
          }
          for (int c3 = 0; c3 < 3; ++c3) {
            double* ag = a_full.grad_matrix(i * 3 + static_cast<std::size_t>(c3)).row_ptr(i);
            const double* rg = res_5p.grad_matrix(static_cast<std::size_t>(c3)).row_ptr(i);
            for (std::size_t c = 0; c < d_a; ++c) ag[c] += rg[c];
          }
        }
      }
      if (cfg_.use_layer_norm) {
        apply_rmsnorm_jet(a_full, theta_.data() + lay_.norm_a0.off, a_full, arena);
      }
    } else if (d_idx < lay_.dense_steps.size() && lay_.dense_steps[d_idx] == t) {
      const DenseAttnRef& da = lay_.dense_attn[d_idx];
      core::jet::linear_jet(g_5p, core::ConstMatrixView(theta_.data() + da.q_w.off_w, d_g, d_qk), nullptr, q_5p);
      core::jet::linear_jet(g_5p, core::ConstMatrixView(theta_.data() + da.k_w.off_w, d_g, d_qk), nullptr, k_5p);
      core::jet::linear_jet(g_5p, core::ConstMatrixView(theta_.data() + da.v_w.off_w, d_g, d_a), nullptr, v_5p);
      core::jet::linear_jet(pair_rbf_8p,
                            core::ConstMatrixView(theta_.data() + da.pair_w.off_w, kPairFeatDim, cfg_.num_heads),
                            nullptr, b_8p);
      if (!da.is_dense_v) {
        core::jet::linear_jet(a_full, core::ConstMatrixView(theta_.data() + da.q_w_a.off_w, d_a, d_qk), nullptr, q_full);
        // Sparse-dense add: q_full += q_5p
        for (std::size_t i = 0; i < N; ++i) {
          double* qv = q_full.val_matrix().row_ptr(i);
          double* ql = q_full.lap_matrix().row_ptr(i);
          const double* qsv = q_5p.val_matrix().row_ptr(i);
          const double* qsl = q_5p.lap_matrix().row_ptr(i);
          for (std::size_t c = 0; c < d_qk; ++c) {
            qv[c] += qsv[c];
            ql[c] += qsl[c];
          }
          for (int c3 = 0; c3 < 3; ++c3) {
            double* qg = q_full.grad_matrix(i * 3 + static_cast<std::size_t>(c3)).row_ptr(i);
            const double* qsg = q_5p.grad_matrix(static_cast<std::size_t>(c3)).row_ptr(i);
            for (std::size_t c = 0; c < d_qk; ++c) qg[c] += qsg[c];
          }
        }
        core::jet::scale_jet(inv_sqrt_qk, q_full);
        if (da.has_out_proj) {
          attn_out_full.set_zero();
          factored_dense_q_bias_attention_jet_accum(
              q_full, k_5p, v_5p, b_8p, cfg_.num_heads, cfg_.qk_dim, cfg_.heads_dim, attn_out_full, arena);
          core::jet::linear_jet(attn_out_full,
                                core::ConstMatrixView(theta_.data() + da.o_w.off_w, d_a, d_a),
                                nullptr, ha_full);
          core::jet::axpy_jet(1.0, ha_full, a_full);
        } else {
          factored_dense_q_bias_attention_jet_accum(
              q_full, k_5p, v_5p, b_8p, cfg_.num_heads, cfg_.qk_dim, cfg_.heads_dim, a_full, arena);
        }
      } else {
        core::jet::scale_jet(inv_sqrt_qk, q_5p);
        // Dense value V = a @ v_w_a + g @ v_w (reuse ha_full as v_full)
        core::jet::linear_jet(a_full, core::ConstMatrixView(theta_.data() + da.v_w_a.off_w, d_a, d_a), nullptr, ha_full);
        for (std::size_t i = 0; i < N; ++i) {
          double* vv = ha_full.val_matrix().row_ptr(i);
          double* vl = ha_full.lap_matrix().row_ptr(i);
          const double* vsv = v_5p.val_matrix().row_ptr(i);
          const double* vsl = v_5p.lap_matrix().row_ptr(i);
          for (std::size_t c = 0; c < d_a; ++c) {
            vv[c] += vsv[c];
            vl[c] += vsl[c];
          }
          for (int c3 = 0; c3 < 3; ++c3) {
            double* vg = ha_full.grad_matrix(i * 3 + static_cast<std::size_t>(c3)).row_ptr(i);
            const double* vsg = v_5p.grad_matrix(static_cast<std::size_t>(c3)).row_ptr(i);
            for (std::size_t c = 0; c < d_a; ++c) vg[c] += vsg[c];
          }
        }
        sparse_qk_dense_v_bias_attention_jet(
            q_5p, k_5p, ha_full, b_8p, cfg_.num_heads, cfg_.qk_dim, cfg_.heads_dim, attn_out_full, arena);
        if (da.has_out_proj) {
          core::jet::linear_jet(attn_out_full,
                                core::ConstMatrixView(theta_.data() + da.o_w.off_w, d_a, d_a),
                                nullptr, ha_full);
          core::jet::axpy_jet(1.0, ha_full, a_full);
        } else {
          core::jet::axpy_jet(1.0, attn_out_full, a_full);
        }
      }

      // Fused dense MLP: a += tanh(g @ w_ga + b_a + a @ w_aa) in a single pass + in-place RMSNorm!
      const DenseMlpRef& dm = lay_.dense_mlp[d_idx];
      core::jet::linear_jet(g_5p, core::ConstMatrixView(theta_.data() + dm.w_ga.off_w, d_g, d_a),
                            theta_.data() + dm.off_b_a, hg_5p);
      core::jet::linear_jet(a_full, core::ConstMatrixView(theta_.data() + dm.w_aa.off_w, d_a, d_a),
                            nullptr, ha_full);
      double* dt_buf = arena.alloc<double>(d_a);
      double* d2t_buf = arena.alloc<double>(d_a);
      double* g2_buf = arena.alloc<double>(d_a);
      for (std::size_t i = 0; i < N; ++i) {
        const double* hv = ha_full.val_matrix().row_ptr(i);
        const double* hl = ha_full.lap_matrix().row_ptr(i);
        const double* gsv = hg_5p.val_matrix().row_ptr(i);
        const double* gsl = hg_5p.lap_matrix().row_ptr(i);
        double* av = a_full.val_matrix().row_ptr(i);
        double* al = a_full.lap_matrix().row_ptr(i);
        for (std::size_t c = 0; c < d_a; ++c) {
          const double tv = std::tanh(hv[c] + gsv[c]);
          const double dt = 1.0 - tv * tv;
          dt_buf[c] = dt;
          d2t_buf[c] = -2.0 * tv * dt;
          g2_buf[c] = 0.0;
          av[c] += tv;
        }
        for (std::size_t ec = 0; ec < D; ++ec) {
          const double* hg = ha_full.grad_matrix(ec).row_ptr(i);
          double* ag = a_full.grad_matrix(ec).row_ptr(i);
          if (ec >= i * 3 && ec < i * 3 + 3) {
            const double* gsg = hg_5p.grad_matrix(ec - i * 3).row_ptr(i);
            for (std::size_t c = 0; c < d_a; ++c) {
              const double g = hg[c] + gsg[c];
              g2_buf[c] += g * g;
              ag[c] += dt_buf[c] * g;
            }
          } else {
            for (std::size_t c = 0; c < d_a; ++c) {
              const double g = hg[c];
              g2_buf[c] += g * g;
              ag[c] += dt_buf[c] * g;
            }
          }
        }
        for (std::size_t c = 0; c < d_a; ++c) {
          al[c] += dt_buf[c] * (hl[c] + gsl[c]) + d2t_buf[c] * g2_buf[c];
        }
      }
      if (cfg_.use_layer_norm) {
        apply_rmsnorm_jet(a_full, theta_.data() + lay_.dense_norm_a[d_idx].off, a_full, arena);
      }
      ++d_idx;
    }
  }

  // 4. Orbital factors: A_1e (5-plane [k_tot, N, N]) and P_lr (full (3N+2)-plane [k_tot, N, R])
  double* a1e_val = arena.alloc<double>(k_tot * N * N);
  double* a1e_grad = arena.alloc<double>(3 * k_tot * N * N);  // [c, k, i, j]
  double* a1e_lap = arena.alloc<double>(k_tot * N * N);

  double* plr_val = arena.alloc<double>(k_tot * N * rank);
  double* plr_grad = arena.alloc<double>(D * k_tot * N * rank);  // [ec, k, i, r]
  double* plr_lap = arena.alloc<double>(k_tot * N * rank);

  for (std::size_t ch = 0; ch < lay_.active_spin_counts.size(); ++ch) {
    const std::size_t ns = lay_.active_spin_counts[ch];
    const std::size_t s0 = lay_.active_spin_offsets[ch];
    const std::size_t m1 = k_tot * N;
    const std::size_t mr = k_tot * rank;

    // Slice g_5p[s0 : s0+ns] -> 5-plane orbital_1e
    core::jet::JetView<double> g_ch = core::jet::make_arena_jet(arena, 3, ns, d_g, false);
    for (std::size_t pl = 0; pl < 5; ++pl) {
      std::memcpy(g_ch.data() + pl * g_ch.flat_dim(),
                  g_5p.data() + pl * g_5p.flat_dim() + s0 * d_g, ns * d_g * sizeof(double));
    }
    const double* env_theta = eval_theta_data();
    const LinearRef& o1 = lay_.orbital_1e[ch];
    core::jet::JetView<double> o1_5p = core::jet::make_arena_jet(arena, 3, ns, m1, false);
    core::jet::linear_jet(g_ch, core::ConstMatrixView(theta_.data() + o1.off_w, d_g, m1),
                          o1.has_bias ? (theta_.data() + o1.off_b) : nullptr, o1_5p);
    for (std::size_t il = 0; il < ns; ++il) {
      eval_envelope_5plane_and_mul(lay_.env_1e_spec, ch, env_theta, il,
                                   ae_locs[s0 + il], rae_locs[s0 + il], o1_5p, arena);
      for (std::size_t k = 0; k < k_tot; ++k) {
        const std::size_t dst_off = (k * N + (s0 + il)) * N;
        std::memcpy(a1e_val + dst_off, o1_5p.val_matrix().row_ptr(il) + k * N, N * sizeof(double));
        std::memcpy(a1e_lap + dst_off, o1_5p.lap_matrix().row_ptr(il) + k * N, N * sizeof(double));
        for (int c = 0; c < 3; ++c) {
          std::memcpy(a1e_grad + (static_cast<std::size_t>(c) * k_tot + k) * N * N + (s0 + il) * N,
                      o1_5p.grad_matrix(static_cast<std::size_t>(c)).row_ptr(il) + k * N,
                      N * sizeof(double));
        }
      }
    }

    // Slice a_full[s0 : s0+ns] -> full (3N+2)-plane orbital_lr + sparse envelope fusion!
    core::jet::JetView<double> a_ch = core::jet::make_arena_jet(arena, D, ns, d_a, false);
    for (std::size_t pl = 0; pl < D + 2; ++pl) {
      std::memcpy(a_ch.data() + pl * a_ch.flat_dim(),
                  a_full.data() + pl * a_full.flat_dim() + s0 * d_a, ns * d_a * sizeof(double));
    }
    const LinearRef& olr = lay_.orbital_lr[ch];
    core::jet::JetView<double> p_ch = core::jet::make_arena_jet(arena, D, ns, mr, false);
    core::jet::linear_jet(a_ch, core::ConstMatrixView(env_theta + olr.off_w, d_a, mr), nullptr, p_ch);
    for (std::size_t il = 0; il < ns; ++il) {
      fuse_envelope_electron_jet_sparse(
          lay_.env_lr_spec, ch, env_theta, il, s0 + il,
          ae_locs[s0 + il], rae_locs[s0 + il], /*complex_interleaved=*/false, p_ch, arena);
      for (std::size_t k = 0; k < k_tot; ++k) {
        const std::size_t dst_off = (k * N + (s0 + il)) * rank;
        std::memcpy(plr_val + dst_off, p_ch.val_matrix().row_ptr(il) + k * rank, rank * sizeof(double));
        std::memcpy(plr_lap + dst_off, p_ch.lap_matrix().row_ptr(il) + k * rank, rank * sizeof(double));
        for (std::size_t ec = 0; ec < D; ++ec) {
          std::memcpy(plr_grad + ((ec * k_tot + k) * N + (s0 + il)) * rank,
                      p_ch.grad_matrix(ec).row_ptr(il) + k * rank, rank * sizeof(double));
        }
      }
    }
  }

  // 5. True O(K N^3 + 3 K N^2 R^2) Low-Rank slogdet Forward-Laplacian!
  const double* v_ptr = eval_theta_data() + lay_.off_lowrank_v;
  double* signs_k = arena.alloc<double>(k_tot);
  double* logdets_k = arena.alloc<double>(k_tot);
  double* dlog_k = arena.alloc<double>(k_tot * D);  // [k, ec]
  double* llog_k = arena.alloc<double>(k_tot);

  core::MatrixView<double> mat_k = core::make_arena_matrix<double>(arena, N, N, false);
  core::MatrixView<double> minv_k = core::make_arena_matrix<double>(arena, N, N, false);
  core::MatrixView<double> bmat_k = core::make_arena_matrix<double>(arena, rank, N, false);
  core::MatrixView<double> h_all = core::make_arena_matrix<double>(arena, D, N, false);
  core::MatrixView<double> dp_pack = core::make_arena_matrix<double>(arena, N, D * rank, false);
  core::MatrixView<double> c_all = core::make_arena_matrix<double>(arena, rank, D * rank, false);
  double* hp_vec = arena.alloc<double>(rank);

  for (std::size_t k = 0; k < k_tot; ++k) {
    const double* a0_k = a1e_val + k * N * N;
    const double* l0_k = a1e_lap + k * N * N;
    const double* p0_k = plr_val + k * N * rank;
    const double* lp_k = plr_lap + k * N * rank;
    const double* v_k = v_ptr + k * rank * N;

    std::memcpy(mat_k.data(), a0_k, N * N * sizeof(double));
    core::linalg::gemm(core::linalg::Transpose::kNoTrans, core::linalg::Transpose::kNoTrans,
                       N, N, rank, 1.0, p0_k, rank, v_k, N, 1.0, mat_k.data(), N);

    const auto sd = core::linalg::slogdet_and_inv(mat_k, minv_k, &arena);
    signs_k[k] = sd.sign;
    logdets_k[k] = sd.logabsdet;
    if (sd.sign == 0.0 || !std::isfinite(sd.sign) || !std::isfinite(sd.logabsdet)) {
      // A singular determinant has zero mixture weight. Do not use the
      // partial LU contents left in minv_k for Forward-Laplacian terms.
      signs_k[k] = 0.0;
      logdets_k[k] = -std::numeric_limits<double>::infinity();
      std::memset(dlog_k + k * D, 0, D * sizeof(double));
      llog_k[k] = 0.0;
      continue;
    }

    // B = V @ A^{-1} : [R, N]
    core::linalg::gemm(core::ConstMatrixView(v_k, rank, N), minv_k, bmat_k);

    // Tr(A^{-1} lap(A))
    double tr_lap = 0.0;
    for (std::size_t i = 0; i < N; ++i) {
      for (std::size_t j = 0; j < N; ++j) tr_lap += minv_k(j, i) * l0_k[i * N + j];
      for (std::size_t r = 0; r < rank; ++r) tr_lap += bmat_k(r, i) * lp_k[i * rank + r];
    }

    // Batched BLAS-3 `H_c = G_c @ A^{-1}` (`[N, N] x [N, N]`, 3 GEMMs instead of 3N GEMVs!)
    for (int c = 0; c < 3; ++c) {
      const double* gc = a1e_grad + (static_cast<std::size_t>(c) * k_tot + k) * N * N;
      core::linalg::gemm(core::linalg::Transpose::kNoTrans, core::linalg::Transpose::kNoTrans,
                         N, N, N, 1.0, gc, N, minv_k.data(), N, 0.0,
                         h_all.data() + static_cast<std::size_t>(c) * N * N, N);
    }
    // Single BLAS-3 `C_all = B @ dP_pack` (`[R, N] x [N, D*R]` instead of 3N tiny `[R,R]` GEMMs!)
    for (std::size_t ec = 0; ec < D; ++ec) {
      const double* dp_ec = plr_grad + (ec * k_tot + k) * N * rank;
      for (std::size_t i = 0; i < N; ++i) {
        std::memcpy(dp_pack.row_ptr(i) + ec * rank, dp_ec + i * rank, rank * sizeof(double));
      }
    }
    core::linalg::gemm(core::linalg::Transpose::kNoTrans, core::linalg::Transpose::kNoTrans,
                       rank, D * rank, N, 1.0, bmat_k.data(), N, dp_pack.data(), D * rank, 0.0,
                       c_all.data(), D * rank);

    double q11 = 0.0, q22 = 0.0, q12 = 0.0;
    for (std::size_t e = 0; e < N; ++e) {
      for (int c = 0; c < 3; ++c) {
        const std::size_t ec = e * 3 + static_cast<std::size_t>(c);
        const double* h_vec = h_all.data() + (static_cast<std::size_t>(c) * N + e) * N;
        const double* dp_ec = plr_grad + (ec * k_tot + k) * N * rank;

        const double t1 = h_vec[e];
        q11 += t1 * t1;

        double t2 = 0.0;
        for (std::size_t r = 0; r < rank; ++r) {
          const double* cr = c_all.row_ptr(r) + ec * rank;
          t2 += cr[r];
          for (std::size_t s = 0; s < rank; ++s) {
            q22 += cr[s] * c_all(s, ec * rank + r);
          }
        }
        dlog_k[k * D + ec] = t1 + t2;

        std::memset(hp_vec, 0, rank * sizeof(double));
        for (std::size_t i = 0; i < N; ++i) {
          const double hi = h_vec[i];
          const double* dpi = dp_ec + i * rank;
          for (std::size_t r = 0; r < rank; ++r) hp_vec[r] += hi * dpi[r];
        }
        double cross = 0.0;
        for (std::size_t r = 0; r < rank; ++r) cross += hp_vec[r] * bmat_k(r, e);
        q12 += 2.0 * cross;
      }
    }
    llog_k[k] = tr_lap - (q11 + q22 + q12);
  }

  // 6. Post-determinant Jastrows (analytic simple_ee + bounded short-range neural pair Jastrow)
  double j_val = 0.0;
  double j_lap = 0.0;
  double* j_grad = arena.alloc<double>(D);
  std::memset(j_grad, 0, D * sizeof(double));

  if (lay_.jas_spec.kind == JastrowKind::kSimpleEE) {
    const auto [jv, jl] = eval_jastrow_jet_accum(
        lay_.jas_spec, theta_.data(), R_ne3, metric_chol_LT, j_grad, arena);
    j_val += jv;
    j_lap += jl;
  }
  if (lay_.has_en_jastrow) {
    eval_en_jastrow_jet_accum(N, na, theta_.data() + lay_.off_en_jastrow, rae_locs.data(),
                              metric_chol_LT != nullptr, j_grad, j_val, j_lap);
  }

  if (lay_.mbj.enabled) {
    const std::size_t d_h = cfg_.mb_jastrow_hidden_dim;
    core::jet::JetView<double> h_mb = core::jet::make_arena_jet(arena, D, N, d_h, false);
    core::jet::linear_jet(a_full,
                          core::ConstMatrixView(theta_.data() + lay_.mbj.w1.off_w, d_a, d_h),
                          theta_.data() + lay_.mbj.off_b1, h_mb);
    core::jet::tanh_jet(h_mb, h_mb);
    core::jet::JetView<double> z_mb = core::jet::make_arena_jet(arena, D, N, 1, false);
    core::jet::linear_jet(h_mb,
                          core::ConstMatrixView(theta_.data() + lay_.mbj.w2.off_w, d_h, 1),
                          nullptr, z_mb);
    for (std::size_t i = 0; i < N; ++i) {
      j_val += z_mb.val_matrix()(i, 0);
      j_lap += z_mb.lap_matrix()(i, 0);
      for (std::size_t ec = 0; ec < D; ++ec) {
        j_grad[ec] += z_mb.grad_matrix(ec)(i, 0);
      }
    }
  }

  if (lay_.nj.enabled && N >= 2) {
    const std::size_t d_u = cfg_.pair_jastrow_ctx_dim;
    const std::size_t d_h = cfg_.pair_jastrow_hidden_dim;
    const std::size_t pair_in = kPairFeatDim + 2 * d_u;
    const std::size_t n_upairs = (N * (N - 1)) / 2;
    const net::PairDamping<double> damping(cfg_.pair_jastrow_r0, cfg_.pair_jastrow_cutoff);

    // u_5p = g_5p @ w_u (5-plane!)
    core::jet::JetView<double> u_5p = core::jet::make_arena_jet(arena, 3, N, d_u, false);
    core::jet::linear_jet(g_5p, core::ConstMatrixView(theta_.data() + lay_.nj.w_u.off_w, d_g, d_u),
                          nullptr, u_5p);

    // Unordered pairs `i < j` (2x fewer rows in linear/tanh/sum, exact by symmetry!)
    core::jet::JetView<double> pctx_8p = core::jet::make_arena_jet(arena, 6, n_upairs, pair_in, false);
    std::size_t up = 0;
    for (std::size_t i = 0; i < N; ++i) {
      const double* uix = u_5p.val_matrix().row_ptr(i);
      const double* uil = u_5p.lap_matrix().row_ptr(i);
      const double* uig[3] = {u_5p.grad_matrix(0).row_ptr(i),
                              u_5p.grad_matrix(1).row_ptr(i),
                              u_5p.grad_matrix(2).row_ptr(i)};
      for (std::size_t j = i + 1; j < N; ++j, ++up) {
        const std::size_t p = i * N + j;
        const double* ujx = u_5p.val_matrix().row_ptr(j);
        const double* ujl = u_5p.lap_matrix().row_ptr(j);
        const double* ujg[3] = {u_5p.grad_matrix(0).row_ptr(j),
                                u_5p.grad_matrix(1).row_ptr(j),
                                u_5p.grad_matrix(2).row_ptr(j)};
        for (std::size_t pl = 0; pl < 8; ++pl) {
          std::memcpy(pctx_8p.data() + pl * pctx_8p.flat_dim() + up * pair_in,
                      pair_rbf_8p.data() + pl * pair_rbf_8p.flat_dim() + p * kPairFeatDim,
                      kPairFeatDim * sizeof(double));
        }
        double* vp = pctx_8p.val_matrix().row_ptr(up) + kPairFeatDim;
        double* lp = pctx_8p.lap_matrix().row_ptr(up) + kPairFeatDim;
        for (std::size_t c = 0; c < d_u; ++c) {
          const double diff = uix[c] - ujx[c];
          vp[c] = 0.5 * (uix[c] + ujx[c]);
          vp[d_u + c] = 0.5 * diff * diff;
          double uig2 = 0.0, ujg2 = 0.0;
          for (int a = 0; a < 3; ++a) {
            uig2 += uig[a][c] * uig[a][c];
            ujg2 += ujg[a][c] * ujg[a][c];
            pctx_8p.grad_matrix(static_cast<std::size_t>(a))(up, kPairFeatDim + c) = 0.5 * uig[a][c];
            pctx_8p.grad_matrix(static_cast<std::size_t>(3 + a))(up, kPairFeatDim + c) = 0.5 * ujg[a][c];
            pctx_8p.grad_matrix(static_cast<std::size_t>(a))(up, kPairFeatDim + d_u + c) = diff * uig[a][c];
            pctx_8p.grad_matrix(static_cast<std::size_t>(3 + a))(up, kPairFeatDim + d_u + c) = -diff * ujg[a][c];
          }
          lp[c] = 0.5 * (uil[c] + ujl[c]);
          lp[d_u + c] = diff * (uil[c] - ujl[c]) + uig2 + ujg2;
        }
      }
    }

    // MLP in 8 planes on unordered pairs only (`2x` faster!)
    core::jet::JetView<double> h_8p = core::jet::make_arena_jet(arena, 6, n_upairs, d_h, false);
    core::jet::linear_jet(pctx_8p, core::ConstMatrixView(theta_.data() + lay_.nj.w1.off_w, pair_in, d_h),
                          theta_.data() + lay_.nj.off_b1, h_8p);
    core::jet::tanh_jet(h_8p, h_8p);

    core::jet::JetView<double> z_8p = core::jet::make_arena_jet(arena, 6, n_upairs, 1, false);
    core::jet::linear_jet(h_8p, core::ConstMatrixView(theta_.data() + lay_.nj.w2.off_w, d_h, 1),
                          nullptr, z_8p);

    // Damped tanh pair sum: sum_{i < j} (s / (1 + alpha u)) * tanh(z_ij)
    double Ji[3][3], Jj[3][3];
    up = 0;
    for (std::size_t i = 0; i < N; ++i) {
      for (std::size_t j = i + 1; j < N; ++j, ++up) {
        const double v[3] = {R_ne3(j, 0) - R_ne3(i, 0),
                             R_ne3(j, 1) - R_ne3(i, 1),
                             R_ne3(j, 2) - R_ne3(i, 2)};
        const double u_sq = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
        const auto radial = damping.eval(cfg_.pair_jastrow_scale, u_sq);
        const double gd = radial.value;
        const double g1 = radial.first;
        const double g2 = radial.second;

        get_pair_jacobians(i, j, metric_chol_LT, Ji, Jj);
        double du_i[3] = {0.0, 0.0, 0.0}, du_j[3] = {0.0, 0.0, 0.0};
        double du_lap = 0.0, du_sq = 0.0;
        for (int c = 0; c < 3; ++c) {
          double gi = 0.0, gj = 0.0;
          for (int a = 0; a < 3; ++a) {
            gi += v[a] * Ji[c][a];
            gj += v[a] * Jj[c][a];
            du_lap += 2.0 * (Ji[c][a] * Ji[c][a] + Jj[c][a] * Jj[c][a]);
          }
          du_i[c] = 2.0 * gi;
          du_j[c] = 2.0 * gj;
          du_sq += du_i[c] * du_i[c] + du_j[c] * du_j[c];
        }
        const double g_lap = g1 * du_lap + g2 * du_sq;

        const double tv = std::tanh(z_8p.val_matrix()(up, 0));
        const double t1 = 1.0 - tv * tv;
        const double t2 = -2.0 * tv * t1;
        double z_g2 = 0.0;
        double g_t_dot = 0.0;
        for (int c = 0; c < 3; ++c) {
          const double gji = g1 * du_i[c];
          const double gjj = g1 * du_j[c];
          const double zji = z_8p.grad_matrix(static_cast<std::size_t>(c))(up, 0);
          const double zjj = z_8p.grad_matrix(static_cast<std::size_t>(3 + c))(up, 0);
          const double tji = t1 * zji;
          const double tjj = t1 * zjj;
          z_g2 += zji * zji + zjj * zjj;
          g_t_dot += gji * tji + gjj * tjj;
          j_grad[i * 3 + static_cast<std::size_t>(c)] += (gji * tv + gd * tji);
          j_grad[j * 3 + static_cast<std::size_t>(c)] += (gjj * tv + gd * tjj);
        }
        const double t_lap = t1 * z_8p.lap_matrix()(up, 0) + t2 * z_g2;
        j_val += gd * tv;
        j_lap += (g_lap * tv + gd * t_lap + 2.0 * g_t_dot);
      }
    }
  }

  // 7. Combine K determinants per state via exact logsumexp Forward-Laplacian
  const std::size_t K = cfg_.determinants;
  double* w_k = arena.alloc<double>(K);
  double* eff_ld = arena.alloc<double>(K);
  for (std::size_t s = 0; s < num_states_; ++s) {
    const std::size_t k0 = s * K;
    if (lay_.has_det_weights) {
      const double* dw = theta_.data() + lay_.off_det_log_weights + k0;
      double mean_w = 0.0;
      for (std::size_t k = 0; k < K; ++k) mean_w += dw[k];
      mean_w /= static_cast<double>(K);
      for (std::size_t k = 0; k < K; ++k) eff_ld[k] = logdets_k[k0 + k] + (dw[k] - mean_w);
    } else {
      for (std::size_t k = 0; k < K; ++k) eff_ld[k] = logdets_k[k0 + k];
    }
    double max_ld = -std::numeric_limits<double>::infinity();
    for (std::size_t k = 0; k < K; ++k) {
      if (signs_k[k0 + k] == 0.0) continue;
      if (eff_ld[k] > max_ld) max_ld = eff_ld[k];
    }
    double sum_s = 0.0;
    if (std::isfinite(max_ld)) {
      for (std::size_t k = 0; k < K; ++k) {
        if (signs_k[k0 + k] == 0.0) continue;
        sum_s += signs_k[k0 + k] * std::exp(eff_ld[k] - max_ld);
      }
    }
    if (!std::isfinite(sum_s)) sum_s = 0.0;
    double sign = (sum_s > 0.0) ? 1.0 : ((sum_s < 0.0) ? -1.0 : 0.0);
    double log_out = (sum_s == 0.0) ? -std::numeric_limits<double>::infinity()
                                    : (std::log(std::abs(sum_s)) + max_ld);
    double* g_out = grad_log_abs_s_x_d.row_ptr(s);
    std::memset(g_out, 0, D * sizeof(double));
    double lap_det = 0.0;

    if (sum_s != 0.0 && std::isfinite(max_ld)) {
      const double inv_sum = 1.0 / sum_s;
      for (std::size_t k = 0; k < K; ++k) {
        if (signs_k[k0 + k] == 0.0) {
          w_k[k] = 0.0;
          continue;
        }
        w_k[k] = signs_k[k0 + k] * std::exp(eff_ld[k] - max_ld) * inv_sum;
      }
      double sum_w_g2 = 0.0;
      for (std::size_t k = 0; k < K; ++k) {
        if (signs_k[k0 + k] == 0.0) continue;
        const double wk = w_k[k];
        const double* dk = dlog_k + (k0 + k) * D;
        double gk2 = 0.0;
        for (std::size_t ec = 0; ec < D; ++ec) {
          g_out[ec] += wk * dk[ec];
          gk2 += dk[ec] * dk[ec];
        }
        lap_det += wk * llog_k[k0 + k];
        sum_w_g2 += wk * gk2;
      }
      double g_tot2 = 0.0;
      for (std::size_t ec = 0; ec < D; ++ec) g_tot2 += g_out[ec] * g_out[ec];
      lap_det += sum_w_g2 - g_tot2;
    }

    log_out += j_val;
    if (s < cfg_.state_scale.size()) log_out += cfg_.state_scale[s];
    for (std::size_t ec = 0; ec < D; ++ec) g_out[ec] += j_grad[ec];

    jets_out[s].psi = PsiVal{sign, log_out, false};
    jets_out[s].lap_log_abs = lap_det + j_lap;
    jets_out[s].lap_phase = 0.0;
  }
}

JetEvalResult NodusFormerWavefunction::eval_jet(core::ConstMatrixView R,
                                                double* grad_log_abs_out,
                                                double* grad_phase_out,
                                                core::Arena& arena,
                                                const double* metric_chol_LT) const {
  assert(num_states_ == 1);
  JetEvalResult res;
  core::MatrixView<double> g_mat(grad_log_abs_out, 1, 3 * sys_.num_electrons());
  core::MatrixView<double> gp_mat(grad_phase_out, grad_phase_out ? 1 : 0, 3 * sys_.num_electrons());
  eval_states_jet(R, &res, g_mat, gp_mat, arena, metric_chol_LT);
  return res;
}

// =============================================================================
// Single-Pass Reverse-Mode VJP + KFAC Statistics
// =============================================================================

void NodusFormerWavefunction::run_vjp_impl(
    core::ConstMatrixView R,
    bool orbitals_mode,
    std::vector<core::Tensor<double>>* orbitals_out,
    const std::function<void(const std::vector<core::Tensor<double>>&,
                             std::vector<core::Tensor<double>>&)>& make_orb_cot,
    PsiVal* states_out,
    core::MatrixView<double> dtheta_s_x_p,
    double* dtheta_orb_acc,
    KfacBlockAccumulator* kfac_acc,
    core::Arena& arena) const {
  core::ArenaScope scope(arena);
  const std::size_t N = sys_.num_electrons();
  const std::size_t na = sys_.num_atoms();
  const std::size_t d_g = cfg_.embed_dim;
  const std::size_t d_a = lay_.many_body_dim;
  const std::size_t d_qk = cfg_.num_heads * cfg_.qk_dim;
  const std::size_t k_tot = lay_.k_tot;
  const std::size_t rank = cfg_.lowrank_rank;
  const std::size_t n_dense = lay_.dense_steps.size();
  const double inv_sqrt_qk = 1.0 / std::sqrt(static_cast<double>(cfg_.qk_dim));

  core::ConstMatrixView R_ne3(R.data(), N, 3);
  RawCoordFeatures raw = construct_raw_coord_features(R_ne3, atoms_tensor_.matrix_view(), arena);

  // ---------------- FORWARD PASS WITH ACTIVATION TAPE ----------------
  core::MatrixView<double> ae_f = core::make_arena_matrix<double>(arena, N, lay_.feat_spec.d1_in, false);
  eval_input_features_primal(lay_.feat_spec, raw, ae_f, core::TensorView<double>{});
  const std::size_t d_in = lay_.feat_spec.d1_in + 1;
  core::MatrixView<double> feat = core::make_arena_matrix<double>(arena, N, d_in, false);
  for (std::size_t i = 0; i < N; ++i) {
    std::memcpy(feat.row_ptr(i), ae_f.row_ptr(i), lay_.feat_spec.d1_in * sizeof(double));
    feat(i, lay_.feat_spec.d1_in) = spins_[i];
  }

  core::MatrixView<double> pair_f = core::make_arena_matrix<double>(arena, N * N, kPairFeatDim, true);
  double rbf16[kNumRbfPerSpin];
  for (std::size_t i = 0; i < N; ++i) {
    for (std::size_t j = 0; j < N; ++j) {
      if (i == j) continue;
      const double* ee = &raw.ee(i, j, 0);
      const double u_sq = ee[0] * ee[0] + ee[1] * ee[1] + ee[2] * ee[2];
      eval_rbf_16(u_sq, cfg_.use_core_rbf(), rbf16);
      const std::size_t off = (spins_[i] * spins_[j] > 0.0) ? 0 : kNumRbfPerSpin;
      std::memcpy(pair_f.row_ptr(i * N + j) + off, rbf16, kNumRbfPerSpin * sizeof(double));
    }
  }

  core::MatrixView<double> g0 = core::make_arena_matrix<double>(arena, N, d_g, false);
  core::linalg::gemm(feat, core::ConstMatrixView(theta_.data() + lay_.embed.off_w, d_in, d_g), g0);

  // Saved tapes per layer
  std::vector<core::MatrixView<double>> g_in_t(cfg_.num_layers);
  std::vector<std::vector<core::MatrixView<double>>> mlp_x(cfg_.num_layers);
  std::vector<std::vector<core::MatrixView<double>>> mlp_y(cfg_.num_layers);
  std::vector<core::MatrixView<double>> g_prenorm(cfg_.num_layers);
  std::vector<core::MatrixView<double>> g_post(cfg_.num_layers);

  // L0 attention tape
  core::MatrixView<double> q0 = core::make_arena_matrix<double>(arena, N, d_qk, false);
  core::MatrixView<double> k0 = core::make_arena_matrix<double>(arena, N, d_qk, false);
  core::MatrixView<double> v0 = core::make_arena_matrix<double>(arena, N, d_a, false);
  core::MatrixView<double> b0 = core::make_arena_matrix<double>(arena, N * N, cfg_.num_heads, false);
  double* p0_probs = arena.alloc<double>(cfg_.num_heads * N * N);
  core::MatrixView<double> a0_attn_out = lay_.attn_l0.has_out_proj
      ? core::make_arena_matrix<double>(arena, N, d_a, false)
      : core::MatrixView<double>{};
  core::MatrixView<double> a0_prenorm = core::make_arena_matrix<double>(arena, N, d_a, false);
  core::MatrixView<double> a_cur = core::make_arena_matrix<double>(arena, N, d_a, false);

  // Dense step tapes
  std::vector<core::MatrixView<double>> da_in(n_dense);
  std::vector<core::MatrixView<double>> dq_mat(n_dense), dk_mat(n_dense), dv_mat(n_dense), db_mat(n_dense);
  std::vector<double*> dp_probs(n_dense);
  std::vector<core::MatrixView<double>> da_attn_out(n_dense);
  std::vector<core::MatrixView<double>> da_after_attn(n_dense);
  std::vector<core::MatrixView<double>> dm_tanh(n_dense);
  std::vector<core::MatrixView<double>> da_prenorm(n_dense);

  core::MatrixView<double> g_cur = g0;
  std::size_t d_idx = 0;
  for (std::size_t t = 0; t < cfg_.num_layers; ++t) {
    g_in_t[t] = g_cur;
    const std::size_t n_mlp = lay_.mlp[t].size();
    mlp_x[t].resize(n_mlp);
    mlp_y[t].resize(n_mlp);
    core::MatrixView<double> z = g_cur;
    for (std::size_t p = 0; p < n_mlp; ++p) {
      mlp_x[t][p] = z;
      const LinearRef& mr = lay_.mlp[t][p];
      core::MatrixView<double> zn = core::make_arena_matrix<double>(arena, N, mr.out_dim, false);
      core::linalg::gemm(z, core::ConstMatrixView(theta_.data() + mr.off_w, mr.in_dim, mr.out_dim), zn);
      const double* bv = theta_.data() + mr.off_b;
      for (std::size_t i = 0; i < N; ++i) {
        double* r = zn.row_ptr(i);
        for (std::size_t c = 0; c < mr.out_dim; ++c) r[c] = std::tanh(r[c] + bv[c]);
      }
      mlp_y[t][p] = zn;
      z = zn;
    }

    g_prenorm[t] = core::make_arena_matrix<double>(arena, N, d_g, false);
    if (t == 0) {
      for (std::size_t i = 0; i < N * d_g; ++i) g_prenorm[t].data()[i] = g_cur.data()[i] + z.data()[i];
    } else {
      const double* gs = theta_.data() + lay_.g0_scale[t - 1].off;
      for (std::size_t i = 0; i < N; ++i) {
        for (std::size_t c = 0; c < d_g; ++c) {
          g_prenorm[t](i, c) = g_cur(i, c) + z(i, c) + gs[c] * g0(i, c);
        }
      }
    }
    if (cfg_.use_layer_norm) {
      g_post[t] = core::make_arena_matrix<double>(arena, N, d_g, false);
      apply_rmsnorm_primal(g_prenorm[t], theta_.data() + lay_.norm_g[t].off, g_post[t]);
    } else {
      g_post[t] = g_prenorm[t];
    }
    g_cur = g_post[t];

    if (t == 0) {
      const AttnL0Ref& a0 = lay_.attn_l0;
      core::linalg::gemm(g_cur, core::ConstMatrixView(theta_.data() + a0.q_w.off_w, d_g, d_qk), q0);
      core::linalg::scal(N * d_qk, inv_sqrt_qk, q0.data());
      core::linalg::gemm(g_cur, core::ConstMatrixView(theta_.data() + a0.k_w.off_w, d_g, d_qk), k0);
      core::linalg::gemm(g_cur, core::ConstMatrixView(theta_.data() + a0.v_w.off_w, d_g, d_a), v0);
      core::linalg::gemm(pair_f, core::ConstMatrixView(theta_.data() + a0.pair_w.off_w, kPairFeatDim, cfg_.num_heads), b0);
      if (a0.has_out_proj) {
        eval_biased_attention_primal(q0, k0, v0, b0, cfg_.num_heads, cfg_.qk_dim, cfg_.heads_dim,
                                     a0_attn_out, /*accum_out=*/false, p0_probs, arena);
        core::linalg::gemm(a0_attn_out, core::ConstMatrixView(theta_.data() + a0.o_w.off_w, d_a, d_a), a0_prenorm);
      } else {
        eval_biased_attention_primal(q0, k0, v0, b0, cfg_.num_heads, cfg_.qk_dim, cfg_.heads_dim,
                                     a0_prenorm, /*accum_out=*/false, p0_probs, arena);
      }
      if (cfg_.use_l0_residual) {
        if (a0.has_res_proj) {
          core::linalg::gemm(core::linalg::Transpose::kNoTrans, core::linalg::Transpose::kNoTrans,
                             N, d_a, d_g, 1.0, g_cur.data(), d_g,
                             theta_.data() + a0.res_w.off_w, d_a, 1.0, a0_prenorm.data(), d_a);
        } else {
          for (std::size_t idx = 0; idx < N * d_a; ++idx) {
            a0_prenorm.data()[idx] += g_cur.data()[idx];
          }
        }
      }
      if (cfg_.use_layer_norm) {
        apply_rmsnorm_primal(a0_prenorm, theta_.data() + lay_.norm_a0.off, a_cur);
      } else {
        std::memcpy(a_cur.data(), a0_prenorm.data(), N * d_a * sizeof(double));
      }
    } else if (d_idx < n_dense && lay_.dense_steps[d_idx] == t) {
      da_in[d_idx] = core::make_arena_matrix<double>(arena, N, d_a, false);
      std::memcpy(da_in[d_idx].data(), a_cur.data(), N * d_a * sizeof(double));

      const DenseAttnRef& da = lay_.dense_attn[d_idx];
      dq_mat[d_idx] = core::make_arena_matrix<double>(arena, N, d_qk, false);
      dk_mat[d_idx] = core::make_arena_matrix<double>(arena, N, d_qk, false);
      dv_mat[d_idx] = core::make_arena_matrix<double>(arena, N, d_a, false);
      db_mat[d_idx] = core::make_arena_matrix<double>(arena, N * N, cfg_.num_heads, false);
      dp_probs[d_idx] = arena.alloc<double>(cfg_.num_heads * N * N);

      core::linalg::gemm(g_cur, core::ConstMatrixView(theta_.data() + da.q_w.off_w, d_g, d_qk), dq_mat[d_idx]);
      if (!da.is_dense_v) {
        core::linalg::gemm(core::linalg::Transpose::kNoTrans, core::linalg::Transpose::kNoTrans,
                           N, d_qk, d_a, 1.0, da_in[d_idx].data(), d_a, theta_.data() + da.q_w_a.off_w, d_qk,
                           1.0, dq_mat[d_idx].data(), d_qk);
      }
      core::linalg::scal(N * d_qk, inv_sqrt_qk, dq_mat[d_idx].data());
      core::linalg::gemm(g_cur, core::ConstMatrixView(theta_.data() + da.k_w.off_w, d_g, d_qk), dk_mat[d_idx]);
      core::linalg::gemm(g_cur, core::ConstMatrixView(theta_.data() + da.v_w.off_w, d_g, d_a), dv_mat[d_idx]);
      if (da.is_dense_v) {
        core::linalg::gemm(core::linalg::Transpose::kNoTrans, core::linalg::Transpose::kNoTrans,
                           N, d_a, d_a, 1.0, da_in[d_idx].data(), d_a, theta_.data() + da.v_w_a.off_w, d_a,
                           1.0, dv_mat[d_idx].data(), d_a);
      }
      core::linalg::gemm(pair_f, core::ConstMatrixView(theta_.data() + da.pair_w.off_w, kPairFeatDim, cfg_.num_heads), db_mat[d_idx]);

      da_after_attn[d_idx] = core::make_arena_matrix<double>(arena, N, d_a, false);
      std::memcpy(da_after_attn[d_idx].data(), da_in[d_idx].data(), N * d_a * sizeof(double));
      if (da.has_out_proj) {
        da_attn_out[d_idx] = core::make_arena_matrix<double>(arena, N, d_a, false);
        eval_biased_attention_primal(dq_mat[d_idx], dk_mat[d_idx], dv_mat[d_idx], db_mat[d_idx],
                                     cfg_.num_heads, cfg_.qk_dim, cfg_.heads_dim,
                                     da_attn_out[d_idx], /*accum_out=*/false, dp_probs[d_idx], arena);
        core::linalg::gemm(core::linalg::Transpose::kNoTrans, core::linalg::Transpose::kNoTrans,
                           N, d_a, d_a, 1.0, da_attn_out[d_idx].data(), d_a,
                           theta_.data() + da.o_w.off_w, d_a,
                           1.0, da_after_attn[d_idx].data(), d_a);
      } else {
        eval_biased_attention_primal(dq_mat[d_idx], dk_mat[d_idx], dv_mat[d_idx], db_mat[d_idx],
                                     cfg_.num_heads, cfg_.qk_dim, cfg_.heads_dim,
                                     da_after_attn[d_idx], /*accum_out=*/true, dp_probs[d_idx], arena);
      }

      const DenseMlpRef& dm = lay_.dense_mlp[d_idx];
      dm_tanh[d_idx] = core::make_arena_matrix<double>(arena, N, d_a, false);
      core::linalg::gemm(g_cur, core::ConstMatrixView(theta_.data() + dm.w_ga.off_w, d_g, d_a), dm_tanh[d_idx]);
      core::linalg::gemm(core::linalg::Transpose::kNoTrans, core::linalg::Transpose::kNoTrans,
                         N, d_a, d_a, 1.0, da_after_attn[d_idx].data(), d_a, theta_.data() + dm.w_aa.off_w, d_a,
                         1.0, dm_tanh[d_idx].data(), d_a);
      const double* ba = theta_.data() + dm.off_b_a;
      da_prenorm[d_idx] = core::make_arena_matrix<double>(arena, N, d_a, false);
      for (std::size_t i = 0; i < N; ++i) {
        for (std::size_t c = 0; c < d_a; ++c) {
          const double tv = std::tanh(dm_tanh[d_idx](i, c) + ba[c]);
          dm_tanh[d_idx](i, c) = tv;
          da_prenorm[d_idx](i, c) = da_after_attn[d_idx](i, c) + tv;
        }
      }
      if (cfg_.use_layer_norm) {
        apply_rmsnorm_primal(da_prenorm[d_idx], theta_.data() + lay_.dense_norm_a[d_idx].off, a_cur);
      } else {
        std::memcpy(a_cur.data(), da_prenorm[d_idx].data(), N * d_a * sizeof(double));
      }
      ++d_idx;
    }
  }

  // Orbital heads forward + cache pre-envelope linear outputs & envelopes
  const std::size_t n_ch = lay_.active_spin_counts.size();
  std::vector<core::MatrixView<double>> o1_lin(n_ch), env1_ch(n_ch), olr_lin(n_ch), envr_ch(n_ch);
  core::TensorView<double> a1e(arena.alloc<double>(k_tot * N * N), {k_tot, N, N});
  core::TensorView<double> plr(arena.alloc<double>(k_tot * N * rank), {k_tot, N, rank});

  for (std::size_t ch = 0; ch < n_ch; ++ch) {
    const std::size_t ns = lay_.active_spin_counts[ch];
    const std::size_t s0 = lay_.active_spin_offsets[ch];
    const std::size_t m1 = k_tot * N;
    const std::size_t mr = k_tot * rank;
    core::ConstTensorView ae_ch(raw.ae.data() + s0 * na * 3, {ns, na, 3});
    core::ConstMatrixView rae_ch(raw.r_ae.data() + s0 * na, ns, na);

    const double* env_theta = eval_theta_data();
    env1_ch[ch] = core::make_arena_matrix<double>(arena, ns, m1, false);
    eval_envelope_channel_primal(lay_.env_1e_spec, ch, env_theta, ae_ch, rae_ch, env1_ch[ch], arena);
    o1_lin[ch] = core::make_arena_matrix<double>(arena, ns, m1, false);
    const LinearRef& o1 = lay_.orbital_1e[ch];
    core::linalg::gemm(core::ConstMatrixView(g_cur.row_ptr(s0), ns, d_g),
                       core::ConstMatrixView(theta_.data() + o1.off_w, d_g, m1), o1_lin[ch]);
    const double* b1 = o1.has_bias ? (theta_.data() + o1.off_b) : nullptr;
    for (std::size_t i = 0; i < ns; ++i) {
      for (std::size_t k = 0; k < k_tot; ++k) {
        for (std::size_t j = 0; j < N; ++j) {
          const std::size_t col = k * N + j;
          if (b1) o1_lin[ch](i, col) += b1[col];
          a1e(k, s0 + i, j) = o1_lin[ch](i, col) * env1_ch[ch](i, col);
        }
      }
    }

    envr_ch[ch] = core::make_arena_matrix<double>(arena, ns, mr, false);
    eval_envelope_channel_primal(lay_.env_lr_spec, ch, env_theta, ae_ch, rae_ch, envr_ch[ch], arena);
    olr_lin[ch] = core::make_arena_matrix<double>(arena, ns, mr, false);
    const LinearRef& olr = lay_.orbital_lr[ch];
    core::linalg::gemm(core::ConstMatrixView(a_cur.row_ptr(s0), ns, d_a),
                       core::ConstMatrixView(env_theta + olr.off_w, d_a, mr), olr_lin[ch]);
    for (std::size_t i = 0; i < ns; ++i) {
      for (std::size_t k = 0; k < k_tot; ++k) {
        for (std::size_t r = 0; r < rank; ++r) {
          const std::size_t col = k * rank + r;
          plr(k, s0 + i, r) = olr_lin[ch](i, col) * envr_ch[ch](i, col);
        }
      }
    }
  }

  // Full matrices A = A_1e + P @ V
  const double* v_ptr = eval_theta_data() + lay_.off_lowrank_v;
  core::Tensor<double> full_orb({k_tot, N, N});
  std::memcpy(full_orb.data(), a1e.data(), k_tot * N * N * sizeof(double));
  for (std::size_t k = 0; k < k_tot; ++k) {
    core::linalg::gemm(core::linalg::Transpose::kNoTrans, core::linalg::Transpose::kNoTrans,
                       N, N, rank, 1.0, plr.data() + k * N * rank, rank,
                       v_ptr + k * rank * N, N, 1.0, full_orb.data() + k * N * N, N);
  }

  // Many-body neural Jastrow forward tape (only needed in log_psi mode)
  core::MatrixView<double> mb_h;
  double mb_val = 0.0;
  if (!orbitals_mode && lay_.mbj.enabled) {
    const std::size_t d_h = cfg_.mb_jastrow_hidden_dim;
    mb_h = core::make_arena_matrix<double>(arena, N, d_h, false);
    core::linalg::gemm(a_cur, core::ConstMatrixView(theta_.data() + lay_.mbj.w1.off_w, d_a, d_h),
                       mb_h);
    const double* b1 = theta_.data() + lay_.mbj.off_b1;
    const double* w2 = theta_.data() + lay_.mbj.w2.off_w;
    for (std::size_t i = 0; i < N; ++i) {
      for (std::size_t c = 0; c < d_h; ++c) {
        const double tv = std::tanh(mb_h(i, c) + b1[c]);
        mb_h(i, c) = tv;
        mb_val += w2[c] * tv;
      }
    }
  }

  // Neural pair Jastrow forward tape (only needed in log_psi mode)
  core::MatrixView<double> nj_u, nj_pctx, nj_h, nj_z;
  double nj_val = 0.0;
  if (!orbitals_mode && lay_.nj.enabled) {
    const std::size_t d_u = cfg_.pair_jastrow_ctx_dim;
    const std::size_t d_h = cfg_.pair_jastrow_hidden_dim;
    const std::size_t pair_in = kPairFeatDim + 2 * d_u;
    const net::PairDamping<double> damping(cfg_.pair_jastrow_r0, cfg_.pair_jastrow_cutoff);
    nj_u = core::make_arena_matrix<double>(arena, N, d_u, false);
    core::linalg::gemm(g_cur, core::ConstMatrixView(theta_.data() + lay_.nj.w_u.off_w, d_g, d_u), nj_u);
    nj_pctx = core::make_arena_matrix<double>(arena, N * N, pair_in, true);
    for (std::size_t i = 0; i < N; ++i) {
      for (std::size_t j = 0; j < N; ++j) {
        if (i == j) continue;
        const std::size_t p = i * N + j;
        std::memcpy(nj_pctx.row_ptr(p), pair_f.row_ptr(p), kPairFeatDim * sizeof(double));
        for (std::size_t c = 0; c < d_u; ++c) {
          nj_pctx(p, kPairFeatDim + c) = 0.5 * (nj_u(i, c) + nj_u(j, c));
          const double diff = nj_u(i, c) - nj_u(j, c);
          nj_pctx(p, kPairFeatDim + d_u + c) = 0.5 * diff * diff;
        }
      }
    }
    nj_h = core::make_arena_matrix<double>(arena, N * N, d_h, false);
    core::linalg::gemm(nj_pctx, core::ConstMatrixView(theta_.data() + lay_.nj.w1.off_w, pair_in, d_h), nj_h);
    const double* b1 = theta_.data() + lay_.nj.off_b1;
    for (std::size_t p = 0; p < N * N; ++p) {
      for (std::size_t c = 0; c < d_h; ++c) nj_h(p, c) = std::tanh(nj_h(p, c) + b1[c]);
    }
    nj_z = core::make_arena_matrix<double>(arena, N * N, 1, false);
    core::linalg::gemm(nj_h, core::ConstMatrixView(theta_.data() + lay_.nj.w2.off_w, d_h, 1), nj_z);
    for (std::size_t i = 0; i < N; ++i) {
      for (std::size_t j = 0; j < N; ++j) {
        if (i == j) continue;
        const double* ee = &raw.ee(i, j, 0);
        const double u_sq = ee[0] * ee[0] + ee[1] * ee[1] + ee[2] * ee[2];
        nj_val += 0.5 * (damping.value(cfg_.pair_jastrow_scale, u_sq)) * std::tanh(nj_z(i * N + j, 0));
      }
    }
  }

  // Helper to run backward pass given `dA_k_n_n` [k_tot, N, N] (and optional post-det Jastrow)
  auto run_backward = [&](const double* dA_k_n_n,
                          bool include_jastrows,
                          double* dp,
                          KfacBlockAccumulator* kfac_s) {
    core::ArenaScope bscope(arena);
    core::MatrixView<double> dg_cur = core::make_arena_matrix<double>(arena, N, d_g, true);
    core::MatrixView<double> da_cur = core::make_arena_matrix<double>(arena, N, d_a, true);

    // 1. Post-det Jastrows backward
    if (include_jastrows) {
      if (lay_.jas_spec.kind == JastrowKind::kSimpleEE) {
        eval_jastrow_vjp(lay_.jas_spec, theta_.data(), raw,
                         /*d_log_abs=*/1.0, dp, kfac_s);
      }
      if (lay_.mbj.enabled) {
        const std::size_t d_h = cfg_.mb_jastrow_hidden_dim;
        core::MatrixView<double> dz_mb = core::make_arena_matrix<double>(arena, N, 1, false);
        for (std::size_t i = 0; i < N; ++i) dz_mb(i, 0) = 1.0;
        core::MatrixView<double> dh_mb = core::make_arena_matrix<double>(arena, N, d_h, false);
        core::vjp::linear_vjp(mb_h,
                              core::ConstMatrixView(theta_.data() + lay_.mbj.w2.off_w, d_h, 1),
                              dz_mb, dh_mb,
                              core::MatrixView<double>(dp + lay_.mbj.w2.off_w, d_h, 1),
                              nullptr, /*accum_p=*/true, /*accum_dx=*/false, kfac_s, lay_.mbj.w2.blk_idx);
        core::vjp::tanh_vjp_from_output(mb_h.data(), dh_mb.data(), dh_mb.data(), N * d_h, false);
        core::vjp::linear_vjp(a_cur,
                              core::ConstMatrixView(theta_.data() + lay_.mbj.w1.off_w, d_a, d_h),
                              dh_mb, da_cur,
                              core::MatrixView<double>(dp + lay_.mbj.w1.off_w, d_a, d_h),
                              dp + lay_.mbj.off_b1, /*accum_p=*/true, /*accum_dx=*/true, kfac_s, lay_.mbj.w1.blk_idx);
      }
      if (lay_.has_en_jastrow) {
        eval_en_jastrow_vjp(N, na, lay_.off_en_jastrow, lay_.blk_en_jastrow,
                            theta_.data() + lay_.off_en_jastrow, raw.r_ae, dp, kfac_s, arena);
      }
      if (lay_.nj.enabled) {
        const std::size_t d_u = cfg_.pair_jastrow_ctx_dim;
        const std::size_t d_h = cfg_.pair_jastrow_hidden_dim;
        const std::size_t pair_in = kPairFeatDim + 2 * d_u;
        const net::PairDamping<double> damping(cfg_.pair_jastrow_r0, cfg_.pair_jastrow_cutoff);

        core::MatrixView<double> dz = core::make_arena_matrix<double>(arena, N * N, 1, true);
        for (std::size_t i = 0; i < N; ++i) {
          for (std::size_t j = 0; j < N; ++j) {
            if (i == j) continue;
            const std::size_t p = i * N + j;
            const double* ee = &raw.ee(i, j, 0);
            const double u_sq = ee[0] * ee[0] + ee[1] * ee[1] + ee[2] * ee[2];
            const double gd = damping.value(cfg_.pair_jastrow_scale, u_sq);
            const double tv = std::tanh(nj_z(p, 0));
            dz(p, 0) = 0.5 * gd * (1.0 - tv * tv);
          }
        }
        core::MatrixView<double> dh = core::make_arena_matrix<double>(arena, N * N, d_h, false);
        core::vjp::linear_vjp(nj_h,
                              core::ConstMatrixView(theta_.data() + lay_.nj.w2.off_w, d_h, 1),
                              dz, dh,
                              core::MatrixView<double>(dp + lay_.nj.w2.off_w, d_h, 1),
                              nullptr, /*accum_p=*/true, /*accum_dx=*/false, kfac_s, lay_.nj.w2.blk_idx);
        core::vjp::tanh_vjp_from_output(nj_h.data(), dh.data(), dh.data(), N * N * d_h, false);

        core::MatrixView<double> dpctx = core::make_arena_matrix<double>(arena, N * N, pair_in, false);
        core::vjp::linear_vjp(nj_pctx,
                              core::ConstMatrixView(theta_.data() + lay_.nj.w1.off_w, pair_in, d_h),
                              dh, dpctx,
                              core::MatrixView<double>(dp + lay_.nj.w1.off_w, pair_in, d_h),
                              dp + lay_.nj.off_b1, /*accum_p=*/true, /*accum_dx=*/false, kfac_s, lay_.nj.w1.blk_idx);

        core::MatrixView<double> du = core::make_arena_matrix<double>(arena, N, d_u, true);
        for (std::size_t i = 0; i < N; ++i) {
          for (std::size_t j = 0; j < N; ++j) {
            if (i == j) continue;
            const std::size_t p = i * N + j;
            for (std::size_t c = 0; c < d_u; ++c) {
              const double ds = dpctx(p, kPairFeatDim + c);
              const double dq = dpctx(p, kPairFeatDim + d_u + c);
              const double diff = nj_u(i, c) - nj_u(j, c);
              du(i, c) += 0.5 * ds + dq * diff;
              du(j, c) += 0.5 * ds - dq * diff;
            }
          }
        }
        core::vjp::linear_vjp(g_cur,
                              core::ConstMatrixView(theta_.data() + lay_.nj.w_u.off_w, d_g, d_u),
                              du, dg_cur,
                              core::MatrixView<double>(dp + lay_.nj.w_u.off_w, d_g, d_u),
                              nullptr, /*accum_p=*/true, /*accum_dx=*/true, kfac_s, lay_.nj.w_u.blk_idx);
      }
    }

    // 2. Low-rank orbital head backward: A = A_1e + P @ V
    // dA_1e = dA, dP_k = dA_k @ V_k^T, dV_k = P_k^T @ dA_k
    double* dP_k_n_r = arena.alloc<double>(k_tot * N * rank);
    const bool use_diag_kfac_v = (kfac_s != nullptr) && !lay_.lowrank_v_kronecker;
    const bool need_dv_local = use_diag_kfac_v || use_lr_head_norm_;
    double* dV_local = need_dv_local ? arena.alloc<double>(k_tot * rank * N) : nullptr;
    if (dV_local) std::memset(dV_local, 0, k_tot * rank * N * sizeof(double));
    for (std::size_t k = 0; k < k_tot; ++k) {
      const double* dAk = dA_k_n_n + k * N * N;
      const double* Pk = plr.data() + k * N * rank;
      const double* Vk = v_ptr + k * rank * N;
      // dP_k = dA_k @ V_k^T
      core::linalg::gemm(core::linalg::Transpose::kNoTrans, core::linalg::Transpose::kTrans,
                         N, rank, N, 1.0, dAk, N, Vk, N, 0.0, dP_k_n_r + k * N * rank, rank);
      // dV_k += P_k^T @ dA_k
      if (dV_local) {
        core::linalg::gemm(core::linalg::Transpose::kTrans, core::linalg::Transpose::kNoTrans,
                           rank, N, N, 1.0, Pk, rank, dAk, N, 0.0, dV_local + k * rank * N, N);
      } else {
        core::linalg::gemm(core::linalg::Transpose::kTrans, core::linalg::Transpose::kNoTrans,
                           rank, N, N, 1.0, Pk, rank, dAk, N, 1.0,
                           dp + lay_.off_lowrank_v + k * rank * N, N);
        if (kfac_s && lay_.lowrank_v_kronecker) {
          kfac_s->accumulate_dense(lay_.blk_lowrank_v_kron[k],
                                   core::ConstMatrixView(Pk, N, rank), false,
                                   core::ConstMatrixView(dAk, N, N));
        }
      }
    }
    if (dV_local) {
      double* s_v_k = (use_lr_head_norm_ && kfac_s && lay_.lowrank_v_kronecker)
                          ? arena.alloc<double>(k_tot)
                          : nullptr;
      if (use_lr_head_norm_) {
        apply_lv_det_rms_norm_vjp_inplace(k_tot, rank, N, theta_.data() + lay_.off_lowrank_v,
                                          dV_local, s_v_k);
      }
      if (dp) {
        for (std::size_t idx = 0; idx < k_tot * rank * N; ++idx) {
          dp[lay_.off_lowrank_v + idx] += dV_local[idx];
        }
      }
      if (use_diag_kfac_v) {
        kfac_s->accumulate_diagonal(lay_.blk_lowrank_v, dV_local, nullptr, k_tot * rank * N);
      } else if (kfac_s && lay_.lowrank_v_kronecker) {
        core::MatrixView<double> dAk_sc = core::make_arena_matrix<double>(arena, N, N, false);
        for (std::size_t k = 0; k < k_tot; ++k) {
          const double* dAk = dA_k_n_n + k * N * N;
          const double* Pk = plr.data() + k * N * rank;
          const double sk = s_v_k ? s_v_k[k] : 1.0;
          for (std::size_t idx = 0; idx < N * N; ++idx) dAk_sc.data()[idx] = dAk[idx] * sk;
          kfac_s->accumulate_dense(lay_.blk_lowrank_v_kron[k],
                                   core::ConstMatrixView(Pk, N, rank), false, dAk_sc);
        }
      }
    }

    // Per-channel envelope + orbital_1e / orbital_lr VJP
    const double* env_theta = eval_theta_data();
    auto run_env_vjp = [&](const EnvelopeSpec& espec,
                           std::size_t ch,
                           core::ConstTensorView ae_ch,
                           core::ConstMatrixView rae_ch,
                           core::ConstMatrixView x_pre,
                           core::ConstMatrixView dY,
                           core::MatrixView<double> dX) {
      if (!use_sigma_floor_ && !use_pi_norm_) {
        eval_envelope_channel_vjp(espec, ch, env_theta, ae_ch, rae_ch,
                                  x_pre, dY, core::ConstMatrixView{}, /*complex=*/false,
                                  dX, core::MatrixView<double>{}, dp, nullptr, kfac_s, arena);
        return;
      }
      core::ArenaScope escope(arena);
      const EnvelopeChannelMeta& cm = espec.channels[ch];
      const std::size_t sz_sig = use_sigma_floor_ ? blocks_[cm.blk_sigma].size : 0;
      const std::size_t pi_cols = use_pi_norm_ ? envelope_pi_cols(espec, cm) : 0;
      const std::size_t sz_pi = use_pi_norm_ ? (espec.natoms * pi_cols) : 0;
      double* prev_sig = (dp && use_sigma_floor_) ? arena.alloc<double>(sz_sig) : nullptr;
      double* prev_pi = (dp && use_pi_norm_) ? arena.alloc<double>(sz_pi) : nullptr;
      if (prev_sig) std::memcpy(prev_sig, dp + cm.off_sigma, sz_sig * sizeof(double));
      if (prev_pi) std::memcpy(prev_pi, dp + cm.off_pi, sz_pi * sizeof(double));
      EnvParamTransformKfacProxy proxy(
          kfac_s, use_sigma_floor_, cm.blk_sigma,
          use_sigma_floor_ ? (theta_.data() + cm.off_sigma) : nullptr, cfg_.envelope_sigma_min,
          use_pi_norm_, cm.blk_pi, use_pi_norm_ ? (theta_.data() + cm.off_pi) : nullptr,
          espec.natoms, pi_cols, arena);
      eval_envelope_channel_vjp(espec, ch, env_theta, ae_ch, rae_ch,
                                x_pre, dY, core::ConstMatrixView{}, /*complex=*/false,
                                dX, core::MatrixView<double>{}, dp, nullptr,
                                kfac_s ? static_cast<KfacBlockAccumulator*>(&proxy) : nullptr, arena);
      if (prev_sig) {
        const double* raw_sig = theta_.data() + cm.off_sigma;
        for (std::size_t idx = 0; idx < sz_sig; ++idx) {
          const double delta = dp[cm.off_sigma + idx] - prev_sig[idx];
          dp[cm.off_sigma + idx] =
              prev_sig[idx] + delta * eval_sigma_eff_deriv(raw_sig[idx], cfg_.envelope_sigma_min);
        }
      }
      if (prev_pi) {
        double* delta_eff = arena.alloc<double>(sz_pi);
        double* delta_raw = arena.alloc<double>(sz_pi);
        for (std::size_t idx = 0; idx < sz_pi; ++idx) {
          delta_eff[idx] = dp[cm.off_pi + idx] - prev_pi[idx];
        }
        apply_pi_rms_norm_vjp_cols(espec.natoms, pi_cols, theta_.data() + cm.off_pi,
                                   delta_eff, delta_raw);
        for (std::size_t idx = 0; idx < sz_pi; ++idx) {
          dp[cm.off_pi + idx] = prev_pi[idx] + delta_raw[idx];
        }
      }
    };

    for (std::size_t ch = 0; ch < n_ch; ++ch) {
      const std::size_t ns = lay_.active_spin_counts[ch];
      const std::size_t s0 = lay_.active_spin_offsets[ch];
      const std::size_t m1 = k_tot * N;
      const std::size_t mr = k_tot * rank;
      core::ConstTensorView ae_ch(raw.ae.data() + s0 * na * 3, {ns, na, 3});
      core::ConstMatrixView rae_ch(raw.r_ae.data() + s0 * na, ns, na);

      // 1e channel
      core::MatrixView<double> dY1 = core::make_arena_matrix<double>(arena, ns, m1, false);
      for (std::size_t i = 0; i < ns; ++i) {
        for (std::size_t k = 0; k < k_tot; ++k) {
          std::memcpy(dY1.row_ptr(i) + k * N, dA_k_n_n + (k * N + (s0 + i)) * N, N * sizeof(double));
        }
      }
      core::MatrixView<double> dX1 = core::make_arena_matrix<double>(arena, ns, m1, false);
      run_env_vjp(lay_.env_1e_spec, ch, ae_ch, rae_ch, o1_lin[ch], dY1, dX1);
      const LinearRef& o1 = lay_.orbital_1e[ch];
      core::vjp::linear_vjp(core::ConstMatrixView(g_cur.row_ptr(s0), ns, d_g),
                            core::ConstMatrixView(theta_.data() + o1.off_w, d_g, m1),
                            dX1, core::MatrixView<double>(dg_cur.row_ptr(s0), ns, d_g),
                            core::MatrixView<double>(dp + o1.off_w, d_g, m1),
                            o1.has_bias ? (dp + o1.off_b) : nullptr,
                            true, /*accum_dx=*/true, kfac_s, o1.blk_idx);

      // lr channel
      core::MatrixView<double> dYr = core::make_arena_matrix<double>(arena, ns, mr, false);
      for (std::size_t i = 0; i < ns; ++i) {
        for (std::size_t k = 0; k < k_tot; ++k) {
          std::memcpy(dYr.row_ptr(i) + k * rank, dP_k_n_r + (k * N + (s0 + i)) * rank, rank * sizeof(double));
        }
      }
      core::MatrixView<double> dXr = core::make_arena_matrix<double>(arena, ns, mr, false);
      run_env_vjp(lay_.env_lr_spec, ch, ae_ch, rae_ch, olr_lin[ch], dYr, dXr);
      const LinearRef& olr = lay_.orbital_lr[ch];
      if (use_lr_head_norm_) {
        core::ArenaScope olr_vjp_scope(arena);
        core::MatrixView<double> dW_eff = core::make_arena_matrix<double>(arena, d_a, mr, false);
        core::vjp::linear_vjp(core::ConstMatrixView(a_cur.row_ptr(s0), ns, d_a),
                              core::ConstMatrixView(env_theta + olr.off_w, d_a, mr),
                              dXr, core::MatrixView<double>(da_cur.row_ptr(s0), ns, d_a),
                              dW_eff, nullptr, /*accumulate_params=*/false, /*accum_dx=*/true,
                              nullptr, olr.blk_idx);
        double* s_olr_k = kfac_s ? arena.alloc<double>(k_tot) : nullptr;
        apply_olr_det_rms_norm_vjp_accum(d_a, k_tot, rank, theta_.data() + olr.off_w,
                                         dW_eff.data(), dp ? (dp + olr.off_w) : nullptr, s_olr_k);
        if (kfac_s) {
          core::MatrixView<double> dXr_sc = core::make_arena_matrix<double>(arena, ns, mr, false);
          for (std::size_t i = 0; i < ns; ++i) {
            const double* src = dXr.row_ptr(i);
            double* dst = dXr_sc.row_ptr(i);
            for (std::size_t k = 0; k < k_tot; ++k) {
              const double sk = s_olr_k[k];
              for (std::size_t r = 0; r < rank; ++r) dst[k * rank + r] = src[k * rank + r] * sk;
            }
          }
          kfac_s->accumulate_dense(olr.blk_idx, core::ConstMatrixView(a_cur.row_ptr(s0), ns, d_a),
                                   false, dXr_sc);
        }
      } else {
        core::vjp::linear_vjp(core::ConstMatrixView(a_cur.row_ptr(s0), ns, d_a),
                              core::ConstMatrixView(theta_.data() + olr.off_w, d_a, mr),
                              dXr, core::MatrixView<double>(da_cur.row_ptr(s0), ns, d_a),
                              core::MatrixView<double>(dp + olr.off_w, d_a, mr),
                              nullptr, true, /*accum_dx=*/true, kfac_s, olr.blk_idx);
      }
    }

    // 3. Backbone backward (t = num_layers - 1 .. 0)
    core::MatrixView<double> dg0_acc = core::make_arena_matrix<double>(arena, N, d_g, true);
    core::MatrixView<double> dQ = core::make_arena_matrix<double>(arena, N, d_qk, false);
    core::MatrixView<double> dK = core::make_arena_matrix<double>(arena, N, d_qk, false);
    core::MatrixView<double> dV = core::make_arena_matrix<double>(arena, N, d_a, false);
    core::MatrixView<double> dB = core::make_arena_matrix<double>(arena, N * N, cfg_.num_heads, false);
    core::MatrixView<double> d_tmp_a = core::make_arena_matrix<double>(arena, N, d_a, false);
    core::MatrixView<double> d_tmp_g = core::make_arena_matrix<double>(arena, N, d_g, false);

    std::size_t rev_d = n_dense;
    for (std::size_t ti = cfg_.num_layers; ti-- > 0;) {
      if (rev_d > 0 && lay_.dense_steps[rev_d - 1] == ti) {
        const std::size_t d = --rev_d;
        // dense_norm_a backward
        if (cfg_.use_layer_norm) {
          apply_rmsnorm_vjp(da_prenorm[d], theta_.data() + lay_.dense_norm_a[d].off,
                            da_cur, d_tmp_a, dp + lay_.dense_norm_a[d].off,
                            false, kfac_s, lay_.dense_norm_a[d].blk_idx, arena);
          std::memcpy(da_cur.data(), d_tmp_a.data(), N * d_a * sizeof(double));
        }
        // Fused dense MLP backward: a = a_after_attn + tanh(g @ w_ga + b_a + a_after_attn @ w_aa)
        core::vjp::tanh_vjp_from_output(dm_tanh[d].data(), da_cur.data(), d_tmp_a.data(), N * d_a, false);
        const DenseMlpRef& dm = lay_.dense_mlp[d];
        core::vjp::linear_vjp(g_post[ti], core::ConstMatrixView(theta_.data() + dm.w_ga.off_w, d_g, d_a),
                              d_tmp_a, dg_cur,
                              core::MatrixView<double>(dp + dm.w_ga.off_w, d_g, d_a),
                              dp + dm.off_b_a, true, /*accum_dx=*/true, kfac_s, dm.w_ga.blk_idx);
        core::vjp::linear_vjp(da_after_attn[d], core::ConstMatrixView(theta_.data() + dm.w_aa.off_w, d_a, d_a),
                              d_tmp_a, da_cur,
                              core::MatrixView<double>(dp + dm.w_aa.off_w, d_a, d_a),
                              nullptr, true, /*accum_dx=*/true, kfac_s, dm.w_aa.blk_idx);

        // Dense attention backward
        const DenseAttnRef& da = lay_.dense_attn[d];
        core::ConstMatrixView d_attn_out = da_cur;
        if (da.has_out_proj) {
          core::vjp::linear_vjp(da_attn_out[d],
                                core::ConstMatrixView(theta_.data() + da.o_w.off_w, d_a, d_a),
                                da_cur, d_tmp_a,
                                core::MatrixView<double>(dp + da.o_w.off_w, d_a, d_a),
                                nullptr, true, /*accum_dx=*/false, kfac_s, da.o_w.blk_idx);
          d_attn_out = d_tmp_a;
        }
        std::memset(dQ.data(), 0, N * d_qk * sizeof(double));
        std::memset(dK.data(), 0, N * d_qk * sizeof(double));
        std::memset(dV.data(), 0, N * d_a * sizeof(double));
        std::memset(dB.data(), 0, N * N * cfg_.num_heads * sizeof(double));
        eval_biased_attention_vjp(dq_mat[d], dk_mat[d], dv_mat[d], dp_probs[d], d_attn_out,
                                  cfg_.num_heads, cfg_.qk_dim, cfg_.heads_dim,
                                  dQ, dK, dV, dB, arena);
        core::linalg::scal(N * d_qk, inv_sqrt_qk, dQ.data());
        core::vjp::linear_vjp(g_post[ti], core::ConstMatrixView(theta_.data() + da.q_w.off_w, d_g, d_qk),
                              dQ, dg_cur, core::MatrixView<double>(dp + da.q_w.off_w, d_g, d_qk),
                              nullptr, true, true, kfac_s, da.q_w.blk_idx);
        if (!da.is_dense_v) {
          core::vjp::linear_vjp(da_in[d], core::ConstMatrixView(theta_.data() + da.q_w_a.off_w, d_a, d_qk),
                                dQ, da_cur, core::MatrixView<double>(dp + da.q_w_a.off_w, d_a, d_qk),
                                nullptr, true, true, kfac_s, da.q_w_a.blk_idx);
        }
        core::vjp::linear_vjp(g_post[ti], core::ConstMatrixView(theta_.data() + da.k_w.off_w, d_g, d_qk),
                              dK, dg_cur, core::MatrixView<double>(dp + da.k_w.off_w, d_g, d_qk),
                              nullptr, true, true, kfac_s, da.k_w.blk_idx);
        core::vjp::linear_vjp(g_post[ti], core::ConstMatrixView(theta_.data() + da.v_w.off_w, d_g, d_a),
                              dV, dg_cur, core::MatrixView<double>(dp + da.v_w.off_w, d_g, d_a),
                              nullptr, true, true, kfac_s, da.v_w.blk_idx);
        if (da.is_dense_v) {
          core::vjp::linear_vjp(da_in[d], core::ConstMatrixView(theta_.data() + da.v_w_a.off_w, d_a, d_a),
                                dV, da_cur, core::MatrixView<double>(dp + da.v_w_a.off_w, d_a, d_a),
                                nullptr, true, true, kfac_s, da.v_w_a.blk_idx);
        }
        core::vjp::linear_vjp(pair_f, core::ConstMatrixView(theta_.data() + da.pair_w.off_w, kPairFeatDim, cfg_.num_heads),
                              dB, core::MatrixView<double>{},
                              core::MatrixView<double>(dp + da.pair_w.off_w, kPairFeatDim, cfg_.num_heads),
                              nullptr, true, false, kfac_s, da.pair_w.blk_idx);
      } else if (ti == 0) {
        // norm_a0 + L0 attention backward
        if (cfg_.use_layer_norm) {
          apply_rmsnorm_vjp(a0_prenorm, theta_.data() + lay_.norm_a0.off,
                            da_cur, d_tmp_a, dp + lay_.norm_a0.off,
                            false, kfac_s, lay_.norm_a0.blk_idx, arena);
          std::memcpy(da_cur.data(), d_tmp_a.data(), N * d_a * sizeof(double));
        }
        const AttnL0Ref& a0 = lay_.attn_l0;
        if (cfg_.use_l0_residual) {
          if (a0.has_res_proj) {
            core::vjp::linear_vjp(g_post[0],
                                  core::ConstMatrixView(theta_.data() + a0.res_w.off_w, d_g, d_a),
                                  da_cur, dg_cur,
                                  core::MatrixView<double>(dp + a0.res_w.off_w, d_g, d_a),
                                  nullptr, true, /*accum_dx=*/true, kfac_s, a0.res_w.blk_idx);
          } else {
            for (std::size_t idx = 0; idx < N * d_a; ++idx) {
              dg_cur.data()[idx] += da_cur.data()[idx];
            }
          }
        }
        core::ConstMatrixView d_a0_out = da_cur;
        if (a0.has_out_proj) {
          core::vjp::linear_vjp(a0_attn_out,
                                core::ConstMatrixView(theta_.data() + a0.o_w.off_w, d_a, d_a),
                                da_cur, d_tmp_a,
                                core::MatrixView<double>(dp + a0.o_w.off_w, d_a, d_a),
                                nullptr, true, /*accum_dx=*/false, kfac_s, a0.o_w.blk_idx);
          d_a0_out = d_tmp_a;
        }
        std::memset(dQ.data(), 0, N * d_qk * sizeof(double));
        std::memset(dK.data(), 0, N * d_qk * sizeof(double));
        std::memset(dV.data(), 0, N * d_a * sizeof(double));
        std::memset(dB.data(), 0, N * N * cfg_.num_heads * sizeof(double));
        eval_biased_attention_vjp(q0, k0, v0, p0_probs, d_a0_out,
                                  cfg_.num_heads, cfg_.qk_dim, cfg_.heads_dim,
                                  dQ, dK, dV, dB, arena);
        core::linalg::scal(N * d_qk, inv_sqrt_qk, dQ.data());
        core::vjp::linear_vjp(g_post[0], core::ConstMatrixView(theta_.data() + a0.q_w.off_w, d_g, d_qk),
                              dQ, dg_cur, core::MatrixView<double>(dp + a0.q_w.off_w, d_g, d_qk),
                              nullptr, true, true, kfac_s, a0.q_w.blk_idx);
        core::vjp::linear_vjp(g_post[0], core::ConstMatrixView(theta_.data() + a0.k_w.off_w, d_g, d_qk),
                              dK, dg_cur, core::MatrixView<double>(dp + a0.k_w.off_w, d_g, d_qk),
                              nullptr, true, true, kfac_s, a0.k_w.blk_idx);
        core::vjp::linear_vjp(g_post[0], core::ConstMatrixView(theta_.data() + a0.v_w.off_w, d_g, d_a),
                              dV, dg_cur, core::MatrixView<double>(dp + a0.v_w.off_w, d_g, d_a),
                              nullptr, true, true, kfac_s, a0.v_w.blk_idx);
        core::vjp::linear_vjp(pair_f, core::ConstMatrixView(theta_.data() + a0.pair_w.off_w, kPairFeatDim, cfg_.num_heads),
                              dB, core::MatrixView<double>{},
                              core::MatrixView<double>(dp + a0.pair_w.off_w, kPairFeatDim, cfg_.num_heads),
                              nullptr, true, false, kfac_s, a0.pair_w.blk_idx);
      }

      // norm_g[ti] backward
      if (cfg_.use_layer_norm) {
        apply_rmsnorm_vjp(g_prenorm[ti], theta_.data() + lay_.norm_g[ti].off,
                          dg_cur, d_tmp_g, dp + lay_.norm_g[ti].off,
                          false, kfac_s, lay_.norm_g[ti].blk_idx, arena);
        std::memcpy(dg_cur.data(), d_tmp_g.data(), N * d_g * sizeof(double));
      }

      // g0_scale[ti - 1] backward
      if (ti > 0) {
        const ScaleRef& gsr = lay_.g0_scale[ti - 1];
        const double* gs = theta_.data() + gsr.off;
        double* dgs_local = kfac_s ? arena.alloc<double>(d_g) : nullptr;
        if (dgs_local) std::memset(dgs_local, 0, d_g * sizeof(double));
        for (std::size_t i = 0; i < N; ++i) {
          for (std::size_t c = 0; c < d_g; ++c) {
            const double dg_ic = dg_cur(i, c);
            const double ds = dg_ic * g0(i, c);
            dp[gsr.off + c] += ds;
            if (dgs_local) dgs_local[c] += ds;
            dg0_acc(i, c) += dg_ic * gs[c];
          }
        }
        if (kfac_s) kfac_s->accumulate_diagonal(gsr.blk_idx, dgs_local, nullptr, d_g);
      }

      // 1e MLP[ti] backward (residual: dg_cur passes through + dz_mlp)
      core::MatrixView<double> dz = core::make_arena_matrix<double>(arena, N, d_g, false);
      std::memcpy(dz.data(), dg_cur.data(), N * d_g * sizeof(double));
      for (std::size_t pi = lay_.mlp[ti].size(); pi-- > 0;) {
        const LinearRef& mr = lay_.mlp[ti][pi];
        core::vjp::tanh_vjp_from_output(mlp_y[ti][pi].data(), dz.data(), dz.data(), N * mr.out_dim, false);
        core::MatrixView<double> dz_prev = (pi == 0)
            ? dg_cur
            : core::make_arena_matrix<double>(arena, N, mr.in_dim, false);
        core::vjp::linear_vjp(mlp_x[ti][pi],
                              core::ConstMatrixView(theta_.data() + mr.off_w, mr.in_dim, mr.out_dim),
                              dz, dz_prev,
                              core::MatrixView<double>(dp + mr.off_w, mr.in_dim, mr.out_dim),
                              dp + mr.off_b, true, /*accum_dx=*/(pi == 0), kfac_s, mr.blk_idx);
        dz = dz_prev;
      }
    }

    // Add accumulated g0 gradient & backprop through embed
    for (std::size_t i = 0; i < N * d_g; ++i) dg_cur.data()[i] += dg0_acc.data()[i];
    core::vjp::linear_vjp(feat, core::ConstMatrixView(theta_.data() + lay_.embed.off_w, d_in, d_g),
                          dg_cur, core::MatrixView<double>{},
                          core::MatrixView<double>(dp + lay_.embed.off_w, d_in, d_g),
                          nullptr, true, false, kfac_s, lay_.embed.blk_idx);
  };

  if (orbitals_mode) {
    orbitals_out->clear();
    orbitals_out->push_back(std::move(full_orb));
    if (!make_orb_cot || dtheta_orb_acc == nullptr) return;
    std::vector<core::Tensor<double>> cot;
    cot.emplace_back(std::vector<std::size_t>{k_tot, N, N});
    make_orb_cot(*orbitals_out, cot);
    run_backward(cot[0].data(), /*include_jastrows=*/false, dtheta_orb_acc, nullptr);
    return;
  }

  // Log-psi mode: compute slogdet + A^{-1} for all k_tot matrices
  double* signs_k = arena.alloc<double>(k_tot);
  double* logdets_k = arena.alloc<double>(k_tot);
  double* ainv_k = arena.alloc<double>(k_tot * N * N);
  for (std::size_t k = 0; k < k_tot; ++k) {
    core::ConstMatrixView Ak(full_orb.data() + k * N * N, N, N);
    core::MatrixView<double> Invk(ainv_k + k * N * N, N, N);
    const auto sd = core::linalg::slogdet_and_inv(Ak, Invk, &arena);
    signs_k[k] = (std::isfinite(sd.sign) && std::isfinite(sd.logabsdet)) ? sd.sign : 0.0;
    logdets_k[k] = (signs_k[k] == 0.0) ? -std::numeric_limits<double>::infinity() : sd.logabsdet;
  }

  double j_total = nj_val + mb_val;
  if (lay_.jas_spec.kind == JastrowKind::kSimpleEE) {
    j_total += eval_jastrow_primal(lay_.jas_spec, theta_.data(), raw);
  }
  if (lay_.has_en_jastrow) {
    j_total += eval_en_jastrow_primal(N, na, theta_.data() + lay_.off_en_jastrow, raw.r_ae);
  }

  const std::size_t K = cfg_.determinants;
  const std::size_t P = theta_.size();
  double* dA_buf = arena.alloc<double>(k_tot * N * N);
  double* eff_ld = arena.alloc<double>(K);
  double* dw_local = lay_.has_det_weights ? arena.alloc<double>(k_tot) : nullptr;

  for (std::size_t s = 0; s < num_states_; ++s) {
    const std::size_t k0 = s * K;
    if (lay_.has_det_weights) {
      const double* dw = theta_.data() + lay_.off_det_log_weights + k0;
      double mean_w = 0.0;
      for (std::size_t k = 0; k < K; ++k) mean_w += dw[k];
      mean_w /= static_cast<double>(K);
      for (std::size_t k = 0; k < K; ++k) eff_ld[k] = logdets_k[k0 + k] + (dw[k] - mean_w);
    } else {
      for (std::size_t k = 0; k < K; ++k) eff_ld[k] = logdets_k[k0 + k];
    }
    double max_ld = -std::numeric_limits<double>::infinity();
    for (std::size_t k = 0; k < K; ++k) {
      if (signs_k[k0 + k] == 0.0) continue;
      if (eff_ld[k] > max_ld) max_ld = eff_ld[k];
    }
    double sum = 0.0;
    if (std::isfinite(max_ld)) {
      for (std::size_t k = 0; k < K; ++k) {
        if (signs_k[k0 + k] == 0.0) continue;
        sum += signs_k[k0 + k] * std::exp(eff_ld[k] - max_ld);
      }
    }
    if (!std::isfinite(sum)) sum = 0.0;
    double sign = (sum > 0.0) ? 1.0 : ((sum < 0.0) ? -1.0 : 0.0);
    double log_out = (sum == 0.0) ? -std::numeric_limits<double>::infinity()
                                  : (std::log(std::abs(sum)) + max_ld);
    log_out += j_total;
    if (s < cfg_.state_scale.size()) log_out += cfg_.state_scale[s];
    states_out[s] = PsiVal{sign, log_out, false};

    double* dp_s = dtheta_s_x_p.row_ptr(s);
    std::memset(dp_s, 0, P * sizeof(double));
    std::memset(dA_buf, 0, k_tot * N * N * sizeof(double));
    if (dw_local) std::memset(dw_local, 0, k_tot * sizeof(double));

    if (sum != 0.0 && std::isfinite(max_ld)) {
      const double inv_sum = 1.0 / sum;
      const double inv_k = 1.0 / static_cast<double>(K);
      for (std::size_t k = 0; k < K; ++k) {
        const bool is_singular = (signs_k[k0 + k] == 0.0);
        const double wk = is_singular
                              ? 0.0
                              : (signs_k[k0 + k] * std::exp(eff_ld[k] - max_ld) * inv_sum);
        if (dw_local) {
          const double dwk = wk - inv_k;
          dw_local[k0 + k] = dwk;
          dp_s[lay_.off_det_log_weights + k0 + k] += dwk;
        }
        if (is_singular) continue;
        const double* inv_mat = ainv_k + (k0 + k) * N * N;
        double* dA_k = dA_buf + (k0 + k) * N * N;
        // d(log|det A|) / dA = A^{-T}
        for (std::size_t i = 0; i < N; ++i) {
          for (std::size_t j = 0; j < N; ++j) dA_k[i * N + j] = wk * inv_mat[j * N + i];
        }
      }
    }
    if (dw_local && kfac_acc) {
      kfac_acc->accumulate_diagonal(lay_.blk_det_log_weights, dw_local, nullptr, k_tot);
    }
    run_backward(dA_buf, /*include_jastrows=*/true, dp_s, kfac_acc);
  }
}

void NodusFormerWavefunction::eval_orbitals_vjp(
    core::ConstMatrixView R,
    std::vector<core::Tensor<double>>& orbitals_out,
    const std::function<void(const std::vector<core::Tensor<double>>&,
                             std::vector<core::Tensor<double>>&)>& make_cotangent,
    double* dtheta_acc,
    core::Arena& arena) const {
  run_vjp_impl(R, /*orbitals_mode=*/true, &orbitals_out, make_cotangent,
               nullptr, core::MatrixView<double>{}, dtheta_acc, nullptr, arena);
}

void NodusFormerWavefunction::eval_states_param_grad(core::ConstMatrixView R,
                                                     PsiVal* states_out,
                                                     core::MatrixView<double> dtheta_log_abs_s_x_p,
                                                     core::MatrixView<double> dtheta_phase_s_x_p,
                                                     core::Arena& arena,
                                                     KfacBlockAccumulator* kfac_acc) const {
  (void)dtheta_phase_s_x_p;
  run_vjp_impl(R, /*orbitals_mode=*/false, nullptr, {},
               states_out, dtheta_log_abs_s_x_p, nullptr, kfac_acc, arena);
}

PsiVal NodusFormerWavefunction::eval_param_grad(core::ConstMatrixView R,
                                                double* dtheta_log_abs_out,
                                                double* dtheta_phase_out,
                                                core::Arena& arena,
                                                KfacBlockAccumulator* kfac_acc) const {
  assert(num_states_ == 1);
  (void)dtheta_phase_out;
  PsiVal out;
  core::MatrixView<double> d_mat(dtheta_log_abs_out, 1, theta_.size());
  eval_states_param_grad(R, &out, d_mat, core::MatrixView<double>{}, arena, kfac_acc);
  return out;
}

NodusFormerWavefunction::DetMitosisPlan NodusFormerWavefunction::plan_det_mitosis(
    const std::vector<double>& det_mean_probs,
    double min_prob,
    double noise_scale,
    int max_per_event,
    std::uint64_t rng_seed) {
  DetMitosisPlan plan;
  const std::size_t K = det_mean_probs.size();
  if (K < 2 || max_per_event < 1 || !(min_prob > 0.0 && min_prob < 1.0)) return plan;

  std::vector<std::size_t> dead;
  std::vector<std::size_t> healthy;
  const double parent_thresh = std::max(2.5 * min_prob, 1.0 / (2.0 * static_cast<double>(K)));
  for (std::size_t k = 0; k < K; ++k) {
    const double pk = det_mean_probs[k];
    if (!std::isfinite(pk)) continue;
    if (pk < min_prob) {
      dead.push_back(k);
    } else if (pk >= parent_thresh) {
      healthy.push_back(k);
    }
  }
  if (dead.empty() || healthy.empty()) return plan;

  std::stable_sort(dead.begin(), dead.end(), [&](std::size_t a, std::size_t b) {
    return det_mean_probs[a] < det_mean_probs[b];
  });
  std::stable_sort(healthy.begin(), healthy.end(), [&](std::size_t a, std::size_t b) {
    return det_mean_probs[a] > det_mean_probs[b];
  });

  const std::size_t n_pairs = std::min<std::size_t>(
      {dead.size(), healthy.size(), static_cast<std::size_t>(max_per_event)});
  plan.parents.assign(healthy.begin(), healthy.begin() + static_cast<std::ptrdiff_t>(n_pairs));
  plan.children.assign(dead.begin(), dead.begin() + static_cast<std::ptrdiff_t>(n_pairs));
  plan.noise_scale = std::max(noise_scale, 0.0);
  plan.rng_seed = rng_seed;
  plan.applied = (n_pairs > 0);
  return plan;
}

namespace {

template <typename BufT>
void copy_det_cols(BufT* buf,
                   std::size_t off,
                   std::size_t rows,
                   std::size_t K,
                   std::size_t M,
                   std::size_t kp,
                   std::size_t kd) {
  if (buf == nullptr || rows == 0 || M == 0 || K == 0) return;
  const std::size_t stride = K * M;
  for (std::size_t r = 0; r < rows; ++r) {
    BufT* row = buf + off + r * stride;
    // Copy `kd <- kp` across primary params (mode 0), EMA/anchor (mode 1), symmetric velocity
    // (`v_d <- v_p`, mode 2, preserving CoM momentum with zero relative kick), and diagonal
    // curvature/2nd-moment EMA (mode 3/4, without shrinking parent `kp`).
    for (std::size_t m = 0; m < M; ++m) row[kd * M + m] = row[kp * M + m];
  }
}

template <typename BufT>
void apply_env_mitosis(const EnvelopeSpec& spec,
                       const std::vector<ParamBlockMeta>& blocks,
                       BufT* buf,
                       std::size_t K,
                       std::size_t M,
                       std::size_t kp,
                       std::size_t kd,
                       bool diagonal_blocks_only) {
  if (spec.stage != EnvelopeApplyStage::kPreDeterminant || K == 0 || M == 0) return;
  const std::size_t D_out = K * M;
  const auto kind = spec.cfg.kind;
  if (kind == EnvelopeKind::kNull) return;
  for (const auto& cm : spec.channels) {
    if (cm.out_dim != D_out) continue;
    auto handle_blk = [&](std::size_t blk_idx, std::size_t off) {
      if (blk_idx >= blocks.size()) return;
      if (diagonal_blocks_only && blocks[blk_idx].kfac_type != ParamBlockType::Diagonal &&
          blocks[blk_idx].kfac_type != ParamBlockType::ScaleShiftDiagonal) {
        return;
      }
      const std::size_t sz = blocks[blk_idx].size;
      if (sz == 0 || (sz % D_out) != 0) return;
      copy_det_cols(buf, off, sz / D_out, K, M, kp, kd);
    };
    if (kind == EnvelopeKind::kBottleneck) {
      // `pi` and `sigma` are shared across dets; only projection `w` (`[nenv, K*M]`) is per-det.
      handle_blk(cm.blk_w, cm.off_w);
    } else if (kind == EnvelopeKind::kPbcMultiwave) {
      handle_blk(cm.blk_sigma, cm.off_sigma);
    } else {
      handle_blk(cm.blk_pi, cm.off_pi);
      handle_blk(cm.blk_sigma, cm.off_sigma);
    }
  }
}

template <typename BufT>
void apply_antithetic_ortho_noise_det_cols(BufT* buf,
                                           std::size_t off,
                                           std::size_t rows,
                                           std::size_t K,
                                           std::size_t M,
                                           std::size_t kp,
                                           std::size_t kd,
                                           double noise_scale,
                                           bool preserve_col_norm,
                                           core::PCG64& rng) {
  if (buf == nullptr || rows < 2 || M == 0 || K == 0 || !(noise_scale > 0.0)) return;
  const std::size_t stride = K * M;
  const double inv_hypot =
      preserve_col_norm ? (1.0 / std::sqrt(1.0 + noise_scale * noise_scale)) : 1.0;
  std::vector<double> wm(rows);
  std::vector<double> zm(rows);
  // Orthogonalize and RMS-scale `zm` against `wm` independently for each orbital/rank column `m`
  // so tight core columns cannot drown diffuse valence columns and `<dz_{:,m}, W_{:,m}> == 0`
  // holds columnwise (and therefore `<dW, W>_F == 0` globally).
  for (std::size_t m = 0; m < M; ++m) {
    double norm_w2 = 0.0;
    for (std::size_t r = 0; r < rows; ++r) {
      const double v = static_cast<double>(buf[off + r * stride + kp * M + m]);
      wm[r] = v;
      norm_w2 += v * v;
    }
    rng.fill_normal(zm.data(), rows, 0.0, 1.0);
    if (!(norm_w2 > 1.0e-30)) continue;
    double dot = 0.0;
    for (std::size_t r = 0; r < rows; ++r) dot += zm[r] * wm[r];
    const double proj = dot / norm_w2;
    double norm_z2 = 0.0;
    for (std::size_t r = 0; r < rows; ++r) {
      zm[r] -= proj * wm[r];
      norm_z2 += zm[r] * zm[r];
    }
    if (!(norm_z2 > 1.0e-30)) continue;
    const double scale = noise_scale * std::sqrt(norm_w2 / norm_z2);
    for (std::size_t r = 0; r < rows; ++r) {
      const double dz = scale * zm[r];
      const double v0 = wm[r];
      buf[off + r * stride + kp * M + m] = static_cast<BufT>((v0 - dz) * inv_hypot);
      buf[off + r * stride + kd * M + m] = static_cast<BufT>((v0 + dz) * inv_hypot);
    }
  }
}

template <typename BufT>
void apply_det_mitosis_impl(const SystemSpec& sys,
                            const NodusFormerConfig& cfg,
                            const NodusFormerWavefunction::Layout& lay,
                            const std::vector<ParamBlockMeta>& blocks,
                            BufT* buf,
                            const NodusFormerWavefunction::DetMitosisPlan& plan,
                            int mode) {
  if (!plan.applied || buf == nullptr || lay.num_states != 1 || !lay.has_det_weights) return;
  const std::size_t K = cfg.determinants;
  const std::size_t ne = sys.num_electrons();
  const std::size_t rank = cfg.lowrank_rank;
  const std::size_t d_g = cfg.embed_dim;
  const std::size_t d_a = lay.many_body_dim;
  if (K < 2 || ne == 0 || plan.parents.size() != plan.children.size()) return;

  const bool is_vel = (mode == 2);
  const bool is_ekfac_curv = (mode == 3);
  const bool is_param_curv = (mode == 4);
  const bool is_any_curv = is_ekfac_curv || is_param_curv;
  const bool add_noise = (mode == 0 && plan.noise_scale > 0.0);
  const bool norm_lr_heads =
      cfg.normalize_lowrank_heads && (rank > 0) && (d_a > 0) && (ne > 0);
  core::PCG64 rng(plan.rng_seed ^ 0xA17174E71CULL);

  for (std::size_t pi = 0; pi < plan.parents.size(); ++pi) {
    const std::size_t kp = plan.parents[pi];
    const std::size_t kd = plan.children[pi];
    if (kp >= K || kd >= K || kp == kd) continue;

    apply_env_mitosis(lay.env_1e_spec, blocks, buf, K, ne, kp, kd, is_ekfac_curv);
    if (rank > 0) {
      apply_env_mitosis(lay.env_lr_spec, blocks, buf, K, rank, kp, kd, is_ekfac_curv);
    }

    // In `mode == 3` (`ekfac_diag_ema`), `orbital_1e` (including bias row) and `orbital_lr`
    // are stored in the joint `(Q_A x Q_G)` Kronecker eigenbasis where columns index sorted
    // eigenvalues of `G`, NOT determinant `k`. Never overwrite Kronecker eigenbasis slots.
    if (!is_ekfac_curv) {
      for (std::size_t ch = 0; ch < lay.orbital_1e.size(); ++ch) {
        const auto& o1 = lay.orbital_1e[ch];
        copy_det_cols(buf, o1.off_w, d_g, K, ne, kp, kd);
        if (o1.has_bias) {
          copy_det_cols(buf, o1.off_b, 1, K, ne, kp, kd);
        }
        if (add_noise && rank == 0) {
          apply_antithetic_ortho_noise_det_cols(buf, o1.off_w, d_g, K, ne, kp, kd,
                                                plan.noise_scale, /*preserve_col_norm=*/false, rng);
        }
      }
    }

    if (rank > 0) {
      if (!is_ekfac_curv) {
        for (std::size_t ch = 0; ch < lay.orbital_lr.size(); ++ch) {
          const auto& olr = lay.orbital_lr[ch];
          copy_det_cols(buf, olr.off_w, d_a, K, rank, kp, kd);
          if (add_noise) {
            apply_antithetic_ortho_noise_det_cols(buf, olr.off_w, d_a, K, rank, kp, kd,
                                                  plan.noise_scale, norm_lr_heads, rng);
          }
        }
      }
      if (!is_ekfac_curv || !cfg.lowrank_v_kfac_kronecker) {
        const std::size_t sz_v = rank * ne;
        BufT* v_base = buf + lay.off_lowrank_v;
        for (std::size_t j = 0; j < sz_v; ++j) v_base[kd * sz_v + j] = v_base[kp * sz_v + j];
      }
    }

    BufT* alpha = buf + lay.off_det_log_weights;
    if (is_vel) {
      alpha[kp] = BufT(0);
      alpha[kd] = BufT(0);
    } else if (is_any_curv) {
      // Conservative 1.0x curvature copy (`kd <- kp`): prevents child overshoot without eroding parent.
      alpha[kd] = alpha[kp];
    } else {
      const double a_split = static_cast<double>(alpha[kp]) - std::log(2.0);
      alpha[kp] = static_cast<BufT>(a_split);
      alpha[kd] = static_cast<BufT>(a_split);
    }
  }

  if (!is_vel && !is_any_curv) {
    // Zero-mean center `det_log_weights` (gauge-invariant, keeps `det_weights_wd` balanced):
    BufT* alpha = buf + lay.off_det_log_weights;
    double mean_a = 0.0;
    for (std::size_t k = 0; k < K; ++k) mean_a += static_cast<double>(alpha[k]);
    mean_a /= static_cast<double>(K);
    if (std::isfinite(mean_a)) {
      for (std::size_t k = 0; k < K; ++k) {
        alpha[k] = static_cast<BufT>(static_cast<double>(alpha[k]) - mean_a);
      }
    }
  }
}

}  // namespace

void NodusFormerWavefunction::apply_det_mitosis_f64(const SystemSpec& sys,
                                                    const NodusFormerConfig& cfg,
                                                    const Layout& lay,
                                                    const std::vector<ParamBlockMeta>& blocks,
                                                    double* buf,
                                                    const DetMitosisPlan& plan,
                                                    int mode) {
  apply_det_mitosis_impl<double>(sys, cfg, lay, blocks, buf, plan, mode);
}

void NodusFormerWavefunction::apply_det_mitosis_f32(const SystemSpec& sys,
                                                    const NodusFormerConfig& cfg,
                                                    const Layout& lay,
                                                    const std::vector<ParamBlockMeta>& blocks,
                                                    float* buf,
                                                    const DetMitosisPlan& plan,
                                                    int mode) {
  apply_det_mitosis_impl<float>(sys, cfg, lay, blocks, buf, plan, mode);
}

void NodusFormerWavefunction::apply_det_mitosis(const DetMitosisPlan& plan) {
  if (!plan.applied) return;
  apply_det_mitosis_impl<double>(sys_, cfg_, lay_, blocks_, theta_.data(), plan, /*mode=*/0);
  refresh_theta_eval();
  ++param_version_;
}

}  // namespace ferminet::net
