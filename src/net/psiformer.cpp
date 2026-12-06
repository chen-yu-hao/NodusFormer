#include "ferminet/net/psiformer.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>

#include "ferminet/core/linalg.hpp"
#include "ferminet/core/vjp.hpp"

namespace ferminet::net {

namespace {

constexpr double kLayerNormEps = 1e-5;

void apply_layernorm_primal_inplace(core::MatrixView<double> X,
                                    const double* gamma,
                                    const double* beta) noexcept {
  const std::size_t T = X.rows();
  const std::size_t C = X.cols();
  const double inv_c = 1.0 / static_cast<double>(C);
  for (std::size_t t = 0; t < T; ++t) {
    double* row = X.row_ptr(t);
    double mean = 0.0;
    for (std::size_t c = 0; c < C; ++c) mean += row[c];
    mean *= inv_c;
    double var = 0.0;
    for (std::size_t c = 0; c < C; ++c) {
      const double u = row[c] - mean;
      var += u * u;
    }
    var *= inv_c;
    const double inv_std = 1.0 / std::sqrt(var + kLayerNormEps);
    for (std::size_t c = 0; c < C; ++c) {
      row[c] = gamma[c] * (row[c] - mean) * inv_std + beta[c];
    }
  }
}

void apply_norm_kind_primal_inplace(int norm_kind,
                                    core::MatrixView<double> X,
                                    const double* gamma,
                                    const double* beta) noexcept {
  if (norm_kind == 0) return;
  if (norm_kind == 1) {
    apply_layernorm_primal_inplace(X, gamma, beta);
    return;
  }
  const std::size_t T = X.rows();
  const std::size_t C = X.cols();
  const double inv_c = 1.0 / static_cast<double>(C);
  for (std::size_t t = 0; t < T; ++t) {
    double* row = X.row_ptr(t);
    double ms = 0.0;
    for (std::size_t c = 0; c < C; ++c) ms += row[c] * row[c];
    ms *= inv_c;
    const double inv_rms = 1.0 / std::sqrt(ms + kLayerNormEps);
    for (std::size_t c = 0; c < C; ++c) row[c] = gamma[c] * row[c] * inv_rms;
  }
}

std::string lower_copy_pf(std::string s) {
  for (char& c : s) {
    if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
  }
  return s;
}

/// Evaluate self-attention primal (`make_multi_head_attention`) on `[N_e, d_attn]`.
void eval_self_attention_primal(core::ConstMatrixView X,
                                core::ConstMatrixView W_q,
                                core::ConstMatrixView W_k,
                                core::ConstMatrixView W_v,
                                core::ConstMatrixView W_out,
                                std::size_t num_heads,
                                std::size_t head_dim,
                                core::MatrixView<double> out,
                                core::Arena& arena) {
  core::ArenaScope scope(arena);
  const std::size_t T = X.rows();
  const std::size_t d_attn = num_heads * head_dim;
  const double scale = 1.0 / std::sqrt(static_cast<double>(head_dim));

  core::MatrixView<double> Q = core::make_arena_matrix<double>(arena, T, d_attn, false);
  core::MatrixView<double> K = core::make_arena_matrix<double>(arena, T, d_attn, false);
  core::MatrixView<double> V = core::make_arena_matrix<double>(arena, T, d_attn, false);
  core::MatrixView<double> attn_cat = core::make_arena_matrix<double>(arena, T, d_attn, true);

  core::linalg::gemm(X, W_q, Q);
  core::linalg::gemm(X, W_k, K);
  core::linalg::gemm(X, W_v, V);

  double* logits = arena.alloc<double>(T);
  for (std::size_t h = 0; h < num_heads; ++h) {
    const std::size_t h0 = h * head_dim;
    for (std::size_t t = 0; t < T; ++t) {
      const double* qt = Q.row_ptr(t) + h0;
      double max_s = -1e300;
      for (std::size_t s = 0; s < T; ++s) {
        const double* ks = K.row_ptr(s) + h0;
        double dot = 0.0;
        for (std::size_t d = 0; d < head_dim; ++d) dot += qt[d] * ks[d];
        logits[s] = dot * scale;
        if (logits[s] > max_s) max_s = logits[s];
      }
      double sum_e = 0.0;
      for (std::size_t s = 0; s < T; ++s) {
        logits[s] = std::exp(logits[s] - max_s);
        sum_e += logits[s];
      }
      const double inv_sum = 1.0 / sum_e;
      double* out_th = attn_cat.row_ptr(t) + h0;
      for (std::size_t s = 0; s < T; ++s) {
        const double w = logits[s] * inv_sum;
        const double* vs = V.row_ptr(s) + h0;
        for (std::size_t d = 0; d < head_dim; ++d) out_th[d] += w * vs[d];
      }
    }
  }

  core::linalg::gemm(attn_cat, W_out, out);
}

class PsiformerSingleElectronState final : public SingleElectronState {
 public:
  core::Tensor<double> x0;        ///< `[N_e, d_attn]`
  core::Tensor<double> q0;        ///< `[N_e, d_attn]`
  core::Tensor<double> k0;        ///< `[N_e, d_attn]`
  core::Tensor<double> v0;        ///< `[N_e, d_attn]`
  core::Tensor<double> logits0;   ///< `[H, N_e, N_e]`
  std::vector<core::Tensor<double>> env_base;
  std::vector<PsiVal> denom_states;
};

}  // namespace

PsiformerWavefunction::PsiformerWavefunction(SystemSpec sys,
                                             PsiformerConfig cfg,
                                             std::uint64_t init_seed)
    : sys_(std::move(sys)), cfg_(std::move(cfg)) {
  if (sys_.num_electrons() == 0) {
    throw std::invalid_argument("PsiformerWavefunction: System has zero electrons");
  }
  if (sys_.ndim != 3) {
    throw std::invalid_argument("PsiformerWavefunction: Only ndim == 3 is supported");
  }
  if (EnvelopeSpec::stage_for(cfg_.envelope.kind) == EnvelopeApplyStage::kPreOrbital &&
      cfg_.bias_orbitals) {
    throw std::invalid_argument("Cannot bias orbitals w/STO envelope.");
  }

  if (cfg_.residual_init_scale < 0.0) {
    throw std::invalid_argument("PsiformerWavefunction: residual_init_scale must be >= 0");
  }
  const std::string nt = lower_copy_pf(cfg_.norm_type);
  if (nt.empty()) {
    norm_kind_ = cfg_.use_layer_norm ? 1 : 0;
  } else if (nt == "none") {
    norm_kind_ = 0;
  } else if (nt == "layer") {
    norm_kind_ = 1;
  } else if (nt == "rms") {
    norm_kind_ = 2;
  } else {
    throw std::invalid_argument("PsiformerWavefunction: unknown norm_type '" + cfg_.norm_type + "'");
  }
  const std::string np = lower_copy_pf(cfg_.norm_position);
  if (np == "post" || np.empty()) {
    pre_norm_ = false;
    post_norm_ = (norm_kind_ != 0);
  } else if (np == "pre") {
    pre_norm_ = (norm_kind_ != 0);
    post_norm_ = false;
  } else {
    throw std::invalid_argument("PsiformerWavefunction: unknown norm_position '" + cfg_.norm_position + "'");
  }
  use_final_norm_ = (norm_kind_ != 0) && cfg_.final_norm;

  atoms_tensor_ = sys_.atom_coords_tensor();
  spins_ = sys_.canonical_spins();
  d_attn_ = cfg_.num_heads * cfg_.heads_dim;
  feat_spec_ = FeatureLayerSpec::from_system(sys_, cfg_.feature_layer);

  // Psiformer ALWAYS forces `full_det = true` (`psiformer.py:415`):
  orb_spec_ = make_orbital_det_spec(
      sys_, d_attn_, cfg_.determinants, cfg_.states,
      /*full_det=*/true, cfg_.bias_orbitals, cfg_.complex_output);

  std::vector<std::size_t> spin_orb_dims;
  for (const auto& hm : orb_spec_.heads) spin_orb_dims.push_back(hm.m_orb);

  // Allocate flat `theta_` in STRICT JAX ALPHABETICAL PYTREE ORDER:
  //   1. `envelope`
  //   2. `jastrow`
  //   3. `layers/attention/{l}/{attn_output, k_w, q_w, v_w}`
  //   4. `layers/embed`
  //   5. `layers/ln/{l}/{0,1}/{offset, scale}` (if `use_layer_norm`)
  //   6. `layers/mlp/{l}/{p}/{b, w}`
  //   7. `orbital`
  core::PCG64 rng(init_seed);
  std::size_t cur_offset = 0;
  const std::size_t ne = sys_.num_electrons();

  env_spec_ = EnvelopeSpec::build(
      sys_, cfg_.envelope, d_attn_, orb_spec_.active_spin_counts, spin_orb_dims,
      cur_offset, blocks_, theta_);

  if (cfg_.zora_envelope_init && cfg_.envelope.kind == EnvelopeKind::kIsotropic &&
      sys_.num_atoms() > 0 && !env_spec_.channels.empty()) {
    const std::size_t na_e = sys_.num_atoms();
    const double n_shell_max =
        (ne <= 2) ? 1.0 : ((ne <= 10) ? 2.0 : ((ne <= 28) ? 3.0 : 4.0));
    const double inv_sqrt_na = 1.0 / std::sqrt(static_cast<double>(na_e));
    for (std::size_t ch = 0; ch < env_spec_.channels.size(); ++ch) {
      const auto& ec = env_spec_.channels[ch];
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
          for (std::size_t s_cnt : orb_spec_.active_spin_counts) {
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
            const double t = (nenv > 1) ? (static_cast<double>(m) / static_cast<double>(nenv - 1)) : 0.0;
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

  jas_spec_ = JastrowSpec::build(sys_, cfg_.jastrow, cur_offset, blocks_, theta_);

  auto alloc_linear = [&](const std::string& name,
                          std::size_t in_d,
                          std::size_t out_d,
                          bool bias,
                          LinearRef& ref,
                          double w_scale_post = 1.0,
                          bool zero_bias = false) {
    ref.in_dim = in_d;
    ref.out_dim = out_d;
    ref.has_bias = bias;
    const std::size_t sz_b = bias ? out_d : 0;
    const std::size_t sz_w = in_d * out_d;
    if (bias) {
      ref.off_b = cur_offset;
      const std::size_t b0 = theta_.size();
      theta_.resize(b0 + sz_b, 0.0);
      if (!zero_bias) {
        rng.fill_normal(theta_.data() + b0, sz_b, 0.0, 1.0);
      }
      cur_offset += sz_b;
    }
    ref.off_w = cur_offset;
    const std::size_t w0 = theta_.size();
    theta_.resize(w0 + sz_w);
    rng.fill_normal(theta_.data() + w0, sz_w, 0.0,
                    w_scale_post / std::sqrt(static_cast<double>(in_d)));
    cur_offset += sz_w;

    ref.blk_idx = blocks_.size();
    ParamBlockMeta b;
    b.name = name;
    b.offset = ref.off_w;
    b.size = sz_w + sz_b;
    b.in_dim = in_d;
    b.out_dim = out_d;
    b.repeat_count = ne;
    b.has_bias = bias;
    b.bias_offset = ref.off_b;
    b.weight_decay = true;
    b.kfac_type = ParamBlockType::RepeatedDenseKronecker;
    b.shape = {in_d, out_d};
    blocks_.push_back(std::move(b));
  };

  // 3. `layers/attention`:
  const bool res_scaled = (cfg_.residual_init_scale != 1.0);
  attn_refs_.resize(cfg_.num_layers);
  for (std::size_t l = 0; l < cfg_.num_layers; ++l) {
    const std::string pfx = "layers/attention/" + std::to_string(l) + "/";
    alloc_linear(pfx + "attn_output", d_attn_, d_attn_, false, attn_refs_[l].attn_output,
                 cfg_.residual_init_scale, false);
    alloc_linear(pfx + "k_w", d_attn_, d_attn_, false, attn_refs_[l].k_w);
    alloc_linear(pfx + "q_w", d_attn_, d_attn_, false, attn_refs_[l].q_w);
    alloc_linear(pfx + "v_w", d_attn_, d_attn_, false, attn_refs_[l].v_w);
  }

  // 4. `layers/embed` (`d1_in + 1 -> d_attn`, bias-free):
  alloc_linear("layers/embed", feat_spec_.d1_in + 1, d_attn_, false, embed_ref_);

  // 5. `layers/final_ln` & `layers/ln` (only if `norm_kind_ != 0`):
  if (norm_kind_ != 0) {
    auto alloc_ln_sub = [&](const std::string& pfx, LayerNormRef& lnr) {
      lnr.has_offset = (norm_kind_ == 1);
      if (lnr.has_offset) {
        // Alphabetical: `offset` (`0.0`) BEFORE `scale` (`1.0`)!
        lnr.off_offset = cur_offset;
        lnr.blk_offset = blocks_.size();
        ParamBlockMeta b;
        b.name = pfx + "offset";
        b.offset = cur_offset;
        b.size = d_attn_;
        b.weight_decay = false;
        b.kfac_type = ParamBlockType::ScaleShiftDiagonal;
        b.shape = {d_attn_};
        blocks_.push_back(std::move(b));
        theta_.insert(theta_.end(), d_attn_, 0.0);
        cur_offset += d_attn_;
      }
      lnr.off_scale = cur_offset;
      lnr.blk_scale = blocks_.size();
      {
        ParamBlockMeta b;
        b.name = pfx + "scale";
        b.offset = cur_offset;
        b.size = d_attn_;
        b.weight_decay = false;
        b.kfac_type = ParamBlockType::ScaleShiftDiagonal;
        b.shape = {d_attn_};
        blocks_.push_back(std::move(b));
        theta_.insert(theta_.end(), d_attn_, 1.0);
        cur_offset += d_attn_;
      }
    };
    if (use_final_norm_) {
      alloc_ln_sub("layers/final_ln/", final_ln_ref_);
    }
    ln_refs_.resize(cfg_.num_layers);
    for (std::size_t l = 0; l < cfg_.num_layers; ++l) {
      alloc_ln_sub("layers/ln/" + std::to_string(l) + "/0/", ln_refs_[l].first);
      alloc_ln_sub("layers/ln/" + std::to_string(l) + "/1/", ln_refs_[l].second);
    }
  }

  // 6. `layers/mlp`:
  mlp_refs_.resize(cfg_.num_layers);
  for (std::size_t l = 0; l < cfg_.num_layers; ++l) {
    const std::size_t n_mlp = cfg_.mlp_hidden_dims.size() + 1;
    mlp_refs_[l].resize(n_mlp);
    for (std::size_t p = 0; p < n_mlp; ++p) {
      const std::size_t din = (p == 0) ? d_attn_ : cfg_.mlp_hidden_dims[p - 1];
      const std::size_t dout = (p < cfg_.mlp_hidden_dims.size()) ? cfg_.mlp_hidden_dims[p] : d_attn_;
      const bool is_last = (p + 1 == n_mlp);
      const std::string name = "layers/mlp/" + std::to_string(l) + "/" + std::to_string(p);
      alloc_linear(name, din, dout, true, mlp_refs_[l][p],
                   is_last ? cfg_.residual_init_scale : 1.0,
                   is_last && res_scaled);
    }
  }

  // 7. `orbital`:
  orb_spec_.append_orbital_params(cur_offset, blocks_, theta_, rng);
  assert(cur_offset == theta_.size());
}

void PsiformerWavefunction::set_spins(std::vector<double> spins) {
  if (spins.size() != sys_.num_electrons()) {
    throw std::invalid_argument("PsiformerWavefunction::set_spins: length mismatch");
  }
  spins_ = std::move(spins);
}

void PsiformerWavefunction::get_params(double* out) const {
  std::memcpy(out, theta_.data(), theta_.size() * sizeof(double));
}

void PsiformerWavefunction::set_params(const double* in) {
  std::memcpy(theta_.data(), in, theta_.size() * sizeof(double));
}

void PsiformerWavefunction::eval_equivariant_primal(const RawCoordFeatures& raw,
                                                    core::MatrixView<double> h_to_orb_out,
                                                    core::Arena& arena) const {
  core::ArenaScope scope(arena);
  const std::size_t ne = sys_.num_electrons();
  const std::size_t d_feat = feat_spec_.d1_in + 1;

  core::MatrixView<double> ae_feat = core::make_arena_matrix<double>(arena, ne, feat_spec_.d1_in, false);
  eval_input_features_primal(feat_spec_, raw, ae_feat, core::TensorView<double>{});

  core::MatrixView<double> feat = core::make_arena_matrix<double>(arena, ne, d_feat, false);
  for (std::size_t i = 0; i < ne; ++i) {
    std::memcpy(feat.row_ptr(i), ae_feat.row_ptr(i), feat_spec_.d1_in * sizeof(double));
    feat(i, feat_spec_.d1_in) = spins_[i];
  }

  core::MatrixView<double> x = h_to_orb_out;
  core::linalg::gemm(
      feat, core::ConstMatrixView(theta_.data() + embed_ref_.off_w, d_feat, d_attn_), x);

  core::MatrixView<double> attn_out = core::make_arena_matrix<double>(arena, ne, d_attn_, false);
  core::MatrixView<double> h_sub =
      pre_norm_ ? core::make_arena_matrix<double>(arena, ne, d_attn_, false) : core::MatrixView<double>{};
  for (std::size_t l = 0; l < cfg_.num_layers; ++l) {
    core::MatrixView<double> attn_in = x;
    if (pre_norm_) {
      std::memcpy(h_sub.data(), x.data(), ne * d_attn_ * sizeof(double));
      const LayerNormRef& l0 = ln_refs_[l].first;
      apply_norm_kind_primal_inplace(
          norm_kind_, h_sub, theta_.data() + l0.off_scale,
          l0.has_offset ? (theta_.data() + l0.off_offset) : nullptr);
      attn_in = h_sub;
    }
    const AttentionRef& ar = attn_refs_[l];
    eval_self_attention_primal(
        attn_in,
        core::ConstMatrixView(theta_.data() + ar.q_w.off_w, d_attn_, d_attn_),
        core::ConstMatrixView(theta_.data() + ar.k_w.off_w, d_attn_, d_attn_),
        core::ConstMatrixView(theta_.data() + ar.v_w.off_w, d_attn_, d_attn_),
        core::ConstMatrixView(theta_.data() + ar.attn_output.off_w, d_attn_, d_attn_),
        cfg_.num_heads, cfg_.heads_dim, attn_out, arena);

    core::linalg::axpy(ne * d_attn_, 1.0, attn_out.data(), x.data());
    if (post_norm_) {
      const LayerNormRef& l0 = ln_refs_[l].first;
      apply_norm_kind_primal_inplace(
          norm_kind_, x, theta_.data() + l0.off_scale,
          l0.has_offset ? (theta_.data() + l0.off_offset) : nullptr);
    }

    core::MatrixView<double> z = x;
    if (pre_norm_) {
      std::memcpy(h_sub.data(), x.data(), ne * d_attn_ * sizeof(double));
      const LayerNormRef& l1 = ln_refs_[l].second;
      apply_norm_kind_primal_inplace(
          norm_kind_, h_sub, theta_.data() + l1.off_scale,
          l1.has_offset ? (theta_.data() + l1.off_offset) : nullptr);
      z = h_sub;
    }
    const std::size_t n_mlp = mlp_refs_[l].size();
    for (std::size_t p = 0; p < n_mlp; ++p) {
      const LinearRef& mr = mlp_refs_[l][p];
      core::MatrixView<double> z_nxt = core::make_arena_matrix<double>(arena, ne, mr.out_dim, false);
      core::linalg::gemm(
          z, core::ConstMatrixView(theta_.data() + mr.off_w, mr.in_dim, mr.out_dim), z_nxt);
      const double* b = theta_.data() + mr.off_b;
      const bool omit_tanh = cfg_.mlp_linear_out && (p + 1 == n_mlp);
      for (std::size_t i = 0; i < ne; ++i) {
        double* row = z_nxt.row_ptr(i);
        if (omit_tanh) {
          for (std::size_t m = 0; m < mr.out_dim; ++m) row[m] += b[m];
        } else {
          for (std::size_t m = 0; m < mr.out_dim; ++m) row[m] = std::tanh(row[m] + b[m]);
        }
      }
      z = z_nxt;
    }

    core::linalg::axpy(ne * d_attn_, 1.0, z.data(), x.data());
    if (post_norm_) {
      const LayerNormRef& l1 = ln_refs_[l].second;
      apply_norm_kind_primal_inplace(
          norm_kind_, x, theta_.data() + l1.off_scale,
          l1.has_offset ? (theta_.data() + l1.off_offset) : nullptr);
    }
  }
  if (use_final_norm_) {
    apply_norm_kind_primal_inplace(
        norm_kind_, x, theta_.data() + final_ln_ref_.off_scale,
        final_ln_ref_.has_offset ? (theta_.data() + final_ln_ref_.off_offset) : nullptr);
  }
}

std::vector<core::Tensor<double>> PsiformerWavefunction::eval_orbitals(core::ConstMatrixView R,
                                                                       core::Arena& arena) const {
  core::ArenaScope scope(arena);
  const std::size_t ne = sys_.num_electrons();
  assert(R.size() == 3 * ne);
  core::ConstMatrixView R_ne3(R.data(), ne, 3);
  const RawCoordFeatures raw = construct_raw_coord_features(R_ne3, atoms_tensor_.matrix_view(), arena);
  core::MatrixView<double> h_to_orb = core::make_arena_matrix<double>(arena, ne, d_attn_, false);
  eval_equivariant_primal(raw, h_to_orb, arena);
  return eval_orbital_matrices(
      orb_spec_, env_spec_, jas_spec_, theta_.data(), h_to_orb, raw, arena);
}

void PsiformerWavefunction::eval_states_log_psi(core::ConstMatrixView R,
                                                PsiVal* states_out,
                                                core::Arena& arena) const {
  core::ArenaScope scope(arena);
  const std::size_t ne = sys_.num_electrons();
  assert(R.size() == 3 * ne);
  core::ConstMatrixView R_ne3(R.data(), ne, 3);
  const RawCoordFeatures raw = construct_raw_coord_features(R_ne3, atoms_tensor_.matrix_view(), arena);
  core::MatrixView<double> h_to_orb = core::make_arena_matrix<double>(arena, ne, d_attn_, false);
  eval_equivariant_primal(raw, h_to_orb, arena);
  const double* sscale = cfg_.state_scale.empty() ? nullptr : cfg_.state_scale.data();
  eval_states_from_features_primal(
      orb_spec_, env_spec_, jas_spec_, theta_.data(), sscale, h_to_orb, raw, states_out, arena);
}

PsiVal PsiformerWavefunction::eval_log_psi(core::ConstMatrixView R, core::Arena& arena) const {
  if (orb_spec_.num_states == 1) {
    PsiVal pv{};
    eval_states_log_psi(R, &pv, arena);
    return pv;
  }
  core::ArenaScope scope(arena);
  PsiVal* all = arena.alloc<PsiVal>(orb_spec_.num_states);
  eval_states_log_psi(R, all, arena);
  return all[0];
}

void PsiformerWavefunction::eval_states_jet(core::ConstMatrixView R,
                                            JetEvalResult* jets_out,
                                            core::MatrixView<double> grad_log_abs_s_x_d,
                                            core::MatrixView<double> grad_phase_s_x_d,
                                            core::Arena& arena,
                                            const double* metric_chol_LT) const {
  core::ArenaScope scope(arena);
  const std::size_t ne = sys_.num_electrons();
  const std::size_t na = sys_.num_atoms();
  const std::size_t D = 3 * ne;
  assert(R.size() == D);
  core::ConstMatrixView R_ne3(R.data(), ne, 3);

  std::vector<core::jet::JetView<double>> ae_locs(ne);
  std::vector<core::jet::JetView<double>> rae_locs(ne);
  for (std::size_t i = 0; i < ne; ++i) {
    ae_locs[i] = core::jet::make_arena_jet(arena, 3, na, 3, false);
    rae_locs[i] = core::jet::make_arena_jet(arena, 3, na, 1, false);
  }

  core::jet::JetView<double> ae_feat_jet =
      core::jet::make_arena_jet(arena, D, ne, feat_spec_.d1_in, false);
  build_one_electron_feature_jet(
      feat_spec_, R_ne3, atoms_tensor_.matrix_view(), metric_chol_LT,
      ae_feat_jet, ae_locs.data(), rae_locs.data(), arena);

  // Concatenate constant `spins[:, None]` (`grad = 0, lap = 0`):
  core::jet::JetView<double> spin_jet = core::jet::make_arena_jet(arena, D, ne, 1, true);
  for (std::size_t i = 0; i < ne; ++i) spin_jet.val_matrix()(i, 0) = spins_[i];

  core::jet::ConstJetView in_parts[2] = {ae_feat_jet, spin_jet};
  const std::size_t d_feat = feat_spec_.d1_in + 1;
  core::jet::JetView<double> feat_jet = core::jet::make_arena_jet(arena, D, ne, d_feat, false);
  core::jet::concat_channels_jet(in_parts, 2, feat_jet);

  // Input linear embedding (`no bias, no activation`):
  core::jet::JetView<double> x_jet = core::jet::make_arena_jet(arena, D, ne, d_attn_, false);
  core::jet::linear_jet(
      feat_jet, core::ConstMatrixView(theta_.data() + embed_ref_.off_w, d_feat, d_attn_),
      nullptr, x_jet);

  core::jet::JetView<double> attn_jet = core::jet::make_arena_jet(arena, D, ne, d_attn_, false);
  core::jet::JetView<double> ln_tmp =
      (norm_kind_ != 0) ? core::jet::make_arena_jet(arena, D, ne, d_attn_, false)
                        : core::jet::JetView<double>{};

  auto apply_norm_j = [&](const LayerNormRef& lnr,
                          core::jet::ConstJetView in_j,
                          core::jet::JetView<double> out_j) {
    if (norm_kind_ == 1) {
      core::jet::layernorm_jet(in_j, theta_.data() + lnr.off_scale,
                               theta_.data() + lnr.off_offset, kLayerNormEps, out_j);
    } else if (norm_kind_ == 2) {
      core::jet::rmsnorm_jet(in_j, theta_.data() + lnr.off_scale, kLayerNormEps, out_j);
    }
  };

  for (std::size_t l = 0; l < cfg_.num_layers; ++l) {
    core::jet::JetView<double> attn_in = x_jet;
    if (pre_norm_) {
      apply_norm_j(ln_refs_[l].first, x_jet, ln_tmp);
      attn_in = ln_tmp;
    }
    const AttentionRef& ar = attn_refs_[l];
    core::jet::attention_jet(
        attn_in, attn_in, attn_in,
        core::ConstMatrixView(theta_.data() + ar.q_w.off_w, d_attn_, d_attn_),
        core::ConstMatrixView(theta_.data() + ar.k_w.off_w, d_attn_, d_attn_),
        core::ConstMatrixView(theta_.data() + ar.v_w.off_w, d_attn_, d_attn_),
        core::ConstMatrixView(theta_.data() + ar.attn_output.off_w, d_attn_, d_attn_),
        cfg_.num_heads, cfg_.heads_dim, attn_jet, &arena);

    core::jet::axpy_jet(1.0, attn_jet, x_jet);
    if (post_norm_) {
      apply_norm_j(ln_refs_[l].first, x_jet, ln_tmp);
      core::jet::copy_jet(ln_tmp, x_jet);
    }

    core::jet::JetView<double> z_jet = x_jet;
    if (pre_norm_) {
      apply_norm_j(ln_refs_[l].second, x_jet, ln_tmp);
      z_jet = ln_tmp;
    }
    const std::size_t n_mlp = mlp_refs_[l].size();
    for (std::size_t p = 0; p < n_mlp; ++p) {
      const LinearRef& mr = mlp_refs_[l][p];
      core::jet::JetView<double> z_nxt = core::jet::make_arena_jet(arena, D, ne, mr.out_dim, false);
      core::jet::linear_jet(
          z_jet, core::ConstMatrixView(theta_.data() + mr.off_w, mr.in_dim, mr.out_dim),
          theta_.data() + mr.off_b, z_nxt);
      if (!(cfg_.mlp_linear_out && (p + 1 == n_mlp))) {
        core::jet::tanh_jet(z_nxt, z_nxt);
      }
      z_jet = z_nxt;
    }

    core::jet::axpy_jet(1.0, z_jet, x_jet);
    if (post_norm_) {
      apply_norm_j(ln_refs_[l].second, x_jet, ln_tmp);
      core::jet::copy_jet(ln_tmp, x_jet);
    }
  }
  if (use_final_norm_) {
    apply_norm_j(final_ln_ref_, x_jet, ln_tmp);
    core::jet::copy_jet(ln_tmp, x_jet);
  }

  const double* sscale = cfg_.state_scale.empty() ? nullptr : cfg_.state_scale.data();
  eval_states_from_features_jet(
      orb_spec_, env_spec_, jas_spec_, theta_.data(), sscale,
      x_jet, ae_locs.data(), rae_locs.data(),
      R_ne3, metric_chol_LT, jets_out, grad_log_abs_s_x_d, grad_phase_s_x_d, arena);
}

JetEvalResult PsiformerWavefunction::eval_jet(core::ConstMatrixView R,
                                              double* grad_log_abs_out,
                                              double* grad_phase_out,
                                              core::Arena& arena,
                                              const double* metric_chol_LT) const {
  const std::size_t D = sys_.coord_dim();
  if (orb_spec_.num_states == 1) {
    JetEvalResult res{};
    core::MatrixView<double> g_re =
        (grad_log_abs_out != nullptr) ? core::MatrixView<double>(grad_log_abs_out, 1, D)
                                      : core::MatrixView<double>{};
    core::MatrixView<double> g_im =
        (grad_phase_out != nullptr) ? core::MatrixView<double>(grad_phase_out, 1, D)
                                    : core::MatrixView<double>{};
    eval_states_jet(R, &res, g_re, g_im, arena, metric_chol_LT);
    return res;
  }
  core::ArenaScope scope(arena);
  std::vector<JetEvalResult> all(orb_spec_.num_states);
  core::MatrixView<double> g_re =
      (grad_log_abs_out != nullptr) ? core::make_arena_matrix<double>(arena, orb_spec_.num_states, D, false)
                                    : core::MatrixView<double>{};
  core::MatrixView<double> g_im =
      (grad_phase_out != nullptr) ? core::make_arena_matrix<double>(arena, orb_spec_.num_states, D, false)
                                  : core::MatrixView<double>{};
  eval_states_jet(R, all.data(), g_re, g_im, arena, metric_chol_LT);
  if (grad_log_abs_out != nullptr) std::memcpy(grad_log_abs_out, g_re.row_ptr(0), D * sizeof(double));
  if (grad_phase_out != nullptr) std::memcpy(grad_phase_out, g_im.row_ptr(0), D * sizeof(double));
  return all[0];
}

void PsiformerWavefunction::run_stream_vjp_impl(
    core::ConstMatrixView R,
    core::Arena& arena,
    const std::function<void(core::ConstMatrixView x_final,
                             const RawCoordFeatures& raw,
                             const BackpropStreamFn& backprop_fn)>& head_fn) const {
  core::ArenaScope outer_scope(arena);
  const std::size_t ne = sys_.num_electrons();
  const std::size_t d_feat = feat_spec_.d1_in + 1;
  assert(R.size() == 3 * ne);

  core::ConstMatrixView R_ne3 =
      (R.rows() == ne && R.cols() == 3 && R.is_contiguous())
          ? R
          : [&]() {
              if (R.is_contiguous()) return core::ConstMatrixView(R.data(), ne, 3);
              core::MatrixView<double> cp = core::make_arena_matrix<double>(arena, ne, 3, false);
              for (std::size_t i = 0; i < R.rows(); ++i) {
                std::memcpy(cp.data() + i * R.cols(), R.row_ptr(i), R.cols() * sizeof(double));
              }
              return core::ConstMatrixView(cp);
            }();
  const RawCoordFeatures raw = construct_raw_coord_features(R_ne3, atoms_tensor_.matrix_view(), arena);

  // Forward pass caching activations per layer:
  struct BlockCache {
    core::MatrixView<double> x_before_attn;
    core::MatrixView<double> attn_in;
    core::MatrixView<double> post_attn_res;
    core::MatrixView<double> x_before_mlp;
    core::MatrixView<double> mlp_in;
    std::vector<core::MatrixView<double>> mlp_acts;
    core::MatrixView<double> post_mlp_res;
  };

  core::MatrixView<double> ae_feat = core::make_arena_matrix<double>(arena, ne, feat_spec_.d1_in, false);
  eval_input_features_primal(feat_spec_, raw, ae_feat, core::TensorView<double>{});

  core::MatrixView<double> feat = core::make_arena_matrix<double>(arena, ne, d_feat, false);
  for (std::size_t i = 0; i < ne; ++i) {
    std::memcpy(feat.row_ptr(i), ae_feat.row_ptr(i), feat_spec_.d1_in * sizeof(double));
    feat(i, feat_spec_.d1_in) = spins_[i];
  }

  core::MatrixView<double> x = core::make_arena_matrix<double>(arena, ne, d_attn_, false);
  core::linalg::gemm(
      feat, core::ConstMatrixView(theta_.data() + embed_ref_.off_w, d_feat, d_attn_), x);

  std::vector<BlockCache> caches(cfg_.num_layers);
  for (std::size_t l = 0; l < cfg_.num_layers; ++l) {
    BlockCache& bc = caches[l];
    bc.x_before_attn = x;
    if (pre_norm_) {
      bc.attn_in = core::make_arena_matrix<double>(arena, ne, d_attn_, false);
      std::memcpy(bc.attn_in.data(), x.data(), ne * d_attn_ * sizeof(double));
      const LayerNormRef& l0 = ln_refs_[l].first;
      apply_norm_kind_primal_inplace(
          norm_kind_, bc.attn_in, theta_.data() + l0.off_scale,
          l0.has_offset ? (theta_.data() + l0.off_offset) : nullptr);
    } else {
      bc.attn_in = x;
    }

    const AttentionRef& ar = attn_refs_[l];
    core::MatrixView<double> attn_out = core::make_arena_matrix<double>(arena, ne, d_attn_, false);
    eval_self_attention_primal(
        bc.attn_in,
        core::ConstMatrixView(theta_.data() + ar.q_w.off_w, d_attn_, d_attn_),
        core::ConstMatrixView(theta_.data() + ar.k_w.off_w, d_attn_, d_attn_),
        core::ConstMatrixView(theta_.data() + ar.v_w.off_w, d_attn_, d_attn_),
        core::ConstMatrixView(theta_.data() + ar.attn_output.off_w, d_attn_, d_attn_),
        cfg_.num_heads, cfg_.heads_dim, attn_out, arena);

    bc.post_attn_res = core::make_arena_matrix<double>(arena, ne, d_attn_, false);
    for (std::size_t idx = 0; idx < ne * d_attn_; ++idx) {
      bc.post_attn_res.data()[idx] = x.data()[idx] + attn_out.data()[idx];
    }

    if (post_norm_) {
      bc.x_before_mlp = core::make_arena_matrix<double>(arena, ne, d_attn_, false);
      std::memcpy(bc.x_before_mlp.data(), bc.post_attn_res.data(), ne * d_attn_ * sizeof(double));
      const LayerNormRef& l0 = ln_refs_[l].first;
      apply_norm_kind_primal_inplace(
          norm_kind_, bc.x_before_mlp, theta_.data() + l0.off_scale,
          l0.has_offset ? (theta_.data() + l0.off_offset) : nullptr);
    } else {
      bc.x_before_mlp = bc.post_attn_res;
    }

    if (pre_norm_) {
      bc.mlp_in = core::make_arena_matrix<double>(arena, ne, d_attn_, false);
      std::memcpy(bc.mlp_in.data(), bc.x_before_mlp.data(), ne * d_attn_ * sizeof(double));
      const LayerNormRef& l1 = ln_refs_[l].second;
      apply_norm_kind_primal_inplace(
          norm_kind_, bc.mlp_in, theta_.data() + l1.off_scale,
          l1.has_offset ? (theta_.data() + l1.off_offset) : nullptr);
    } else {
      bc.mlp_in = bc.x_before_mlp;
    }

    const std::size_t n_mlp = mlp_refs_[l].size();
    bc.mlp_acts.resize(n_mlp);
    core::MatrixView<double> z = bc.mlp_in;
    for (std::size_t p = 0; p < n_mlp; ++p) {
      const LinearRef& mr = mlp_refs_[l][p];
      bc.mlp_acts[p] = core::make_arena_matrix<double>(arena, ne, mr.out_dim, false);
      core::linalg::gemm(
          z, core::ConstMatrixView(theta_.data() + mr.off_w, mr.in_dim, mr.out_dim), bc.mlp_acts[p]);
      const double* b = theta_.data() + mr.off_b;
      const bool omit_tanh = cfg_.mlp_linear_out && (p + 1 == n_mlp);
      for (std::size_t i = 0; i < ne; ++i) {
        double* row = bc.mlp_acts[p].row_ptr(i);
        if (omit_tanh) {
          for (std::size_t m = 0; m < mr.out_dim; ++m) row[m] += b[m];
        } else {
          for (std::size_t m = 0; m < mr.out_dim; ++m) row[m] = std::tanh(row[m] + b[m]);
        }
      }
      z = bc.mlp_acts[p];
    }

    bc.post_mlp_res = core::make_arena_matrix<double>(arena, ne, d_attn_, false);
    for (std::size_t idx = 0; idx < ne * d_attn_; ++idx) {
      bc.post_mlp_res.data()[idx] = bc.x_before_mlp.data()[idx] + z.data()[idx];
    }

    if (post_norm_) {
      x = core::make_arena_matrix<double>(arena, ne, d_attn_, false);
      std::memcpy(x.data(), bc.post_mlp_res.data(), ne * d_attn_ * sizeof(double));
      const LayerNormRef& l1 = ln_refs_[l].second;
      apply_norm_kind_primal_inplace(
          norm_kind_, x, theta_.data() + l1.off_scale,
          l1.has_offset ? (theta_.data() + l1.off_offset) : nullptr);
    } else {
      x = bc.post_mlp_res;
    }
  }

  core::MatrixView<double> pre_final_x = x;
  if (use_final_norm_) {
    x = core::make_arena_matrix<double>(arena, ne, d_attn_, false);
    std::memcpy(x.data(), pre_final_x.data(), ne * d_attn_ * sizeof(double));
    apply_norm_kind_primal_inplace(
        norm_kind_, x, theta_.data() + final_ln_ref_.off_scale,
        final_ln_ref_.has_offset ? (theta_.data() + final_ln_ref_.off_offset) : nullptr);
  }

  const BackpropStreamFn backprop_fn = [&](core::ConstMatrixView dx_init_re,
                                           core::ConstMatrixView dx_init_im,
                                           bool cplx,
                                           double* dp_re,
                                           double* dp_im,
                                           KfacBlockAccumulator* kfac_s) {
    core::ArenaScope bwd_scope(arena);
    core::MatrixView<double> dx_re = core::make_arena_matrix<double>(arena, ne, d_attn_, false);
    std::memcpy(dx_re.data(), dx_init_re.data(), ne * d_attn_ * sizeof(double));
    core::MatrixView<double> dx_im{};
    if (cplx) {
      dx_im = core::make_arena_matrix<double>(arena, ne, d_attn_, false);
      std::memcpy(dx_im.data(), dx_init_im.data(), ne * d_attn_ * sizeof(double));
    }

    auto bwd_ln = [&](const LayerNormRef& lnr,
                      core::ConstMatrixView ln_in,
                      core::MatrixView<double>& dy_re,
                      core::MatrixView<double>& dy_im) {
      const double* gamma = theta_.data() + lnr.off_scale;
      double* dg_r = arena.alloc_zero<double>(d_attn_);
      double* db_r = lnr.has_offset ? arena.alloc_zero<double>(d_attn_) : nullptr;
      core::MatrixView<double> din_r = core::make_arena_matrix<double>(arena, ne, d_attn_, false);
      if (norm_kind_ == 1) {
        core::vjp::layernorm_vjp(ln_in, gamma, kLayerNormEps, dy_re, din_r, dg_r, db_r, false, false);
      } else {
        core::vjp::rmsnorm_vjp(ln_in, gamma, kLayerNormEps, dy_re, din_r, dg_r, false, false);
      }
      if (dp_re != nullptr) {
        if (lnr.has_offset) core::linalg::axpy(d_attn_, 1.0, db_r, dp_re + lnr.off_offset);
        core::linalg::axpy(d_attn_, 1.0, dg_r, dp_re + lnr.off_scale);
      }

      double* dg_i = nullptr;
      double* db_i = nullptr;
      core::MatrixView<double> din_i{};
      if (cplx) {
        dg_i = arena.alloc_zero<double>(d_attn_);
        db_i = lnr.has_offset ? arena.alloc_zero<double>(d_attn_) : nullptr;
        din_i = core::make_arena_matrix<double>(arena, ne, d_attn_, false);
        if (norm_kind_ == 1) {
          core::vjp::layernorm_vjp(ln_in, gamma, kLayerNormEps, dy_im, din_i, dg_i, db_i, false, false);
        } else {
          core::vjp::rmsnorm_vjp(ln_in, gamma, kLayerNormEps, dy_im, din_i, dg_i, false, false);
        }
        if (dp_im != nullptr) {
          if (lnr.has_offset) core::linalg::axpy(d_attn_, 1.0, db_i, dp_im + lnr.off_offset);
          core::linalg::axpy(d_attn_, 1.0, dg_i, dp_im + lnr.off_scale);
        }
      }
      if (kfac_s != nullptr) {
        if (lnr.has_offset) kfac_s->accumulate_diagonal(lnr.blk_offset, db_r, db_i, d_attn_);
        kfac_s->accumulate_diagonal(lnr.blk_scale, dg_r, dg_i, d_attn_);
      }
      dy_re = din_r;
      dy_im = din_i;
    };

    if (use_final_norm_) {
      bwd_ln(final_ln_ref_, pre_final_x, dx_re, dx_im);
    }

    for (std::size_t ll = cfg_.num_layers; ll > 0; --ll) {
      const std::size_t l = ll - 1;
      const BlockCache& bc = caches[l];

      if (post_norm_) {
        bwd_ln(ln_refs_[l].second, bc.post_mlp_res, dx_re, dx_im);
      }

      core::MatrixView<double> dx_skip_re = core::make_arena_matrix<double>(arena, ne, d_attn_, false);
      std::memcpy(dx_skip_re.data(), dx_re.data(), ne * d_attn_ * sizeof(double));
      core::MatrixView<double> dx_skip_im{};
      if (cplx) {
        dx_skip_im = core::make_arena_matrix<double>(arena, ne, d_attn_, false);
        std::memcpy(dx_skip_im.data(), dx_im.data(), ne * d_attn_ * sizeof(double));
      }

      core::MatrixView<double> dz_re = dx_re;
      core::MatrixView<double> dz_im = dx_im;
      const std::size_t n_mlp = mlp_refs_[l].size();
      for (std::size_t pp = n_mlp; pp > 0; --pp) {
        const std::size_t p = pp - 1;
        const LinearRef& mr = mlp_refs_[l][p];
        const bool omit_tanh = cfg_.mlp_linear_out && (p + 1 == n_mlp);
        core::ConstMatrixView z_in = (p == 0) ? bc.mlp_in : bc.mlp_acts[p - 1];
        core::ConstMatrixView z_out = bc.mlp_acts[p];

        core::MatrixView<double> dpre_r = core::make_arena_matrix<double>(arena, ne, mr.out_dim, false);
        if (omit_tanh) {
          std::memcpy(dpre_r.data(), dz_re.data(), ne * mr.out_dim * sizeof(double));
        } else {
          core::vjp::tanh_vjp_from_output(z_out.data(), dz_re.data(), dpre_r.data(), ne * mr.out_dim, false);
        }

        core::MatrixView<double> dz_prev_r = core::make_arena_matrix<double>(arena, ne, mr.in_dim, false);
        core::ConstMatrixView W(theta_.data() + mr.off_w, mr.in_dim, mr.out_dim);
        core::MatrixView<double> dW_r =
            (dp_re != nullptr) ? core::MatrixView<double>(dp_re + mr.off_w, mr.in_dim, mr.out_dim)
                               : core::MatrixView<double>{};
        double* db_r = (dp_re != nullptr) ? (dp_re + mr.off_b) : nullptr;
        core::vjp::linear_vjp(z_in, W, dpre_r, dz_prev_r, dW_r, db_r, true, false);

        core::MatrixView<double> dpre_i{}, dz_prev_i{};
        if (cplx) {
          dpre_i = core::make_arena_matrix<double>(arena, ne, mr.out_dim, false);
          if (omit_tanh) {
            std::memcpy(dpre_i.data(), dz_im.data(), ne * mr.out_dim * sizeof(double));
          } else {
            core::vjp::tanh_vjp_from_output(z_out.data(), dz_im.data(), dpre_i.data(), ne * mr.out_dim, false);
          }
          dz_prev_i = core::make_arena_matrix<double>(arena, ne, mr.in_dim, false);
          core::MatrixView<double> dW_i =
              (dp_im != nullptr) ? core::MatrixView<double>(dp_im + mr.off_w, mr.in_dim, mr.out_dim)
                                 : core::MatrixView<double>{};
          double* db_i = (dp_im != nullptr) ? (dp_im + mr.off_b) : nullptr;
          core::vjp::linear_vjp(z_in, W, dpre_i, dz_prev_i, dW_i, db_i, true, false);
        }
        if (kfac_s != nullptr) {
          kfac_s->accumulate_dense(mr.blk_idx, z_in, true, dpre_r, dpre_i);
        }
        dz_re = dz_prev_r;
        dz_im = dz_prev_i;
      }

      if (pre_norm_) {
        bwd_ln(ln_refs_[l].second, bc.x_before_mlp, dz_re, dz_im);
      }
      core::linalg::axpy(ne * d_attn_, 1.0, dz_re.data(), dx_skip_re.data());
      if (cplx) core::linalg::axpy(ne * d_attn_, 1.0, dz_im.data(), dx_skip_im.data());
      dx_re = dx_skip_re;
      dx_im = dx_skip_im;

      if (post_norm_) {
        bwd_ln(ln_refs_[l].first, bc.post_attn_res, dx_re, dx_im);
      }

      const AttentionRef& ar = attn_refs_[l];
      core::ConstMatrixView Wq(theta_.data() + ar.q_w.off_w, d_attn_, d_attn_);
      core::ConstMatrixView Wk(theta_.data() + ar.k_w.off_w, d_attn_, d_attn_);
      core::ConstMatrixView Wv(theta_.data() + ar.v_w.off_w, d_attn_, d_attn_);
      core::ConstMatrixView Wo(theta_.data() + ar.attn_output.off_w, d_attn_, d_attn_);

      core::MatrixView<double> dx_attn_skip_r = core::make_arena_matrix<double>(arena, ne, d_attn_, false);
      std::memcpy(dx_attn_skip_r.data(), dx_re.data(), ne * d_attn_ * sizeof(double));

      core::MatrixView<double> dWq_r = (dp_re != nullptr) ? core::MatrixView<double>(dp_re + ar.q_w.off_w, d_attn_, d_attn_) : core::MatrixView<double>{};
      core::MatrixView<double> dWk_r = (dp_re != nullptr) ? core::MatrixView<double>(dp_re + ar.k_w.off_w, d_attn_, d_attn_) : core::MatrixView<double>{};
      core::MatrixView<double> dWv_r = (dp_re != nullptr) ? core::MatrixView<double>(dp_re + ar.v_w.off_w, d_attn_, d_attn_) : core::MatrixView<double>{};
      core::MatrixView<double> dWo_r = (dp_re != nullptr) ? core::MatrixView<double>(dp_re + ar.attn_output.off_w, d_attn_, d_attn_) : core::MatrixView<double>{};

      if (!cplx) {
        core::MatrixView<double> dattn_in_r = core::make_arena_matrix<double>(arena, ne, d_attn_, true);
        core::vjp::attention_vjp(
            bc.attn_in, bc.attn_in, bc.attn_in, Wq, Wk, Wv, Wo, dx_re,
            cfg_.num_heads, cfg_.heads_dim,
            dattn_in_r, dattn_in_r, dattn_in_r,
            dWq_r, dWk_r, dWv_r, dWo_r,
            &arena, /*accumulate_params=*/true, /*accumulate_dx=*/true,
            kfac_s, ar.q_w.blk_idx, ar.k_w.blk_idx, ar.v_w.blk_idx, ar.attn_output.blk_idx);
        core::MatrixView<double> dummy_im{};
        if (pre_norm_) {
          bwd_ln(ln_refs_[l].first, bc.x_before_attn, dattn_in_r, dummy_im);
        }
        core::linalg::axpy(ne * d_attn_, 1.0, dattn_in_r.data(), dx_attn_skip_r.data());
        dx_re = dx_attn_skip_r;
      } else {
        core::MatrixView<double> Q = core::make_arena_matrix<double>(arena, ne, d_attn_, false);
        core::MatrixView<double> K = core::make_arena_matrix<double>(arena, ne, d_attn_, false);
        core::MatrixView<double> V = core::make_arena_matrix<double>(arena, ne, d_attn_, false);
        core::linalg::gemm(bc.attn_in, Wq, Q);
        core::linalg::gemm(bc.attn_in, Wk, K);
        core::linalg::gemm(bc.attn_in, Wv, V);

        core::MatrixView<double> attn_cat = core::make_arena_matrix<double>(arena, ne, d_attn_, true);
        const double scale = 1.0 / std::sqrt(static_cast<double>(cfg_.heads_dim));
        double* lrow = arena.alloc<double>(ne);
        for (std::size_t h = 0; h < cfg_.num_heads; ++h) {
          const std::size_t h0 = h * cfg_.heads_dim;
          for (std::size_t t = 0; t < ne; ++t) {
            double max_s = -1e300;
            for (std::size_t u = 0; u < ne; ++u) {
              double dot = 0.0;
              for (std::size_t d = 0; d < cfg_.heads_dim; ++d) dot += Q(t, h0 + d) * K(u, h0 + d);
              lrow[u] = dot * scale;
              if (lrow[u] > max_s) max_s = lrow[u];
            }
            double sum_e = 0.0;
            for (std::size_t u = 0; u < ne; ++u) {
              lrow[u] = std::exp(lrow[u] - max_s);
              sum_e += lrow[u];
            }
            const double inv_sum = 1.0 / sum_e;
            for (std::size_t u = 0; u < ne; ++u) {
              const double w = lrow[u] * inv_sum;
              for (std::size_t d = 0; d < cfg_.heads_dim; ++d) attn_cat(t, h0 + d) += w * V(u, h0 + d);
            }
          }
        }

        core::MatrixView<double> dcat_r = core::make_arena_matrix<double>(arena, ne, d_attn_, false);
        core::MatrixView<double> dcat_i = core::make_arena_matrix<double>(arena, ne, d_attn_, false);
        core::MatrixView<double> dWo_i = (dp_im != nullptr) ? core::MatrixView<double>(dp_im + ar.attn_output.off_w, d_attn_, d_attn_) : core::MatrixView<double>{};
        core::vjp::linear_vjp(attn_cat, Wo, dx_re, dcat_r, dWo_r, nullptr, true, false);
        core::vjp::linear_vjp(attn_cat, Wo, dx_im, dcat_i, dWo_i, nullptr, true, false);
        if (kfac_s != nullptr) kfac_s->accumulate_dense(ar.attn_output.blk_idx, attn_cat, false, dx_re, dx_im);

        core::MatrixView<double> dQ_r = core::make_arena_matrix<double>(arena, ne, d_attn_, false);
        core::MatrixView<double> dK_r = core::make_arena_matrix<double>(arena, ne, d_attn_, false);
        core::MatrixView<double> dV_r = core::make_arena_matrix<double>(arena, ne, d_attn_, false);
        core::vjp::scaled_dot_product_attention_vjp(
            Q, K, V, dcat_r, cfg_.num_heads, cfg_.heads_dim, dQ_r, dK_r, dV_r, &arena, 0.0, false);

        core::MatrixView<double> dQ_i = core::make_arena_matrix<double>(arena, ne, d_attn_, false);
        core::MatrixView<double> dK_i = core::make_arena_matrix<double>(arena, ne, d_attn_, false);
        core::MatrixView<double> dV_i = core::make_arena_matrix<double>(arena, ne, d_attn_, false);
        core::vjp::scaled_dot_product_attention_vjp(
            Q, K, V, dcat_i, cfg_.num_heads, cfg_.heads_dim, dQ_i, dK_i, dV_i, &arena, 0.0, false);

        core::MatrixView<double> dx_attn_skip_i = core::make_arena_matrix<double>(arena, ne, d_attn_, false);
        std::memcpy(dx_attn_skip_i.data(), dx_im.data(), ne * d_attn_ * sizeof(double));
        core::MatrixView<double> dattn_in_r = core::make_arena_matrix<double>(arena, ne, d_attn_, true);
        core::MatrixView<double> dattn_in_i = core::make_arena_matrix<double>(arena, ne, d_attn_, true);
        core::MatrixView<double> dWq_i = (dp_im != nullptr) ? core::MatrixView<double>(dp_im + ar.q_w.off_w, d_attn_, d_attn_) : core::MatrixView<double>{};
        core::MatrixView<double> dWk_i = (dp_im != nullptr) ? core::MatrixView<double>(dp_im + ar.k_w.off_w, d_attn_, d_attn_) : core::MatrixView<double>{};
        core::MatrixView<double> dWv_i = (dp_im != nullptr) ? core::MatrixView<double>(dp_im + ar.v_w.off_w, d_attn_, d_attn_) : core::MatrixView<double>{};

        core::vjp::linear_vjp(bc.attn_in, Wq, dQ_r, dattn_in_r, dWq_r, nullptr, true, true);
        core::vjp::linear_vjp(bc.attn_in, Wk, dK_r, dattn_in_r, dWk_r, nullptr, true, true);
        core::vjp::linear_vjp(bc.attn_in, Wv, dV_r, dattn_in_r, dWv_r, nullptr, true, true);

        core::vjp::linear_vjp(bc.attn_in, Wq, dQ_i, dattn_in_i, dWq_i, nullptr, true, true);
        core::vjp::linear_vjp(bc.attn_in, Wk, dK_i, dattn_in_i, dWk_i, nullptr, true, true);
        core::vjp::linear_vjp(bc.attn_in, Wv, dV_i, dattn_in_i, dWv_i, nullptr, true, true);

        if (kfac_s != nullptr) {
          kfac_s->accumulate_dense(ar.q_w.blk_idx, bc.attn_in, false, dQ_r, dQ_i);
          kfac_s->accumulate_dense(ar.k_w.blk_idx, bc.attn_in, false, dK_r, dK_i);
          kfac_s->accumulate_dense(ar.v_w.blk_idx, bc.attn_in, false, dV_r, dV_i);
        }
        if (pre_norm_) {
          bwd_ln(ln_refs_[l].first, bc.x_before_attn, dattn_in_r, dattn_in_i);
        }
        core::linalg::axpy(ne * d_attn_, 1.0, dattn_in_r.data(), dx_attn_skip_r.data());
        core::linalg::axpy(ne * d_attn_, 1.0, dattn_in_i.data(), dx_attn_skip_i.data());
        dx_re = dx_attn_skip_r;
        dx_im = dx_attn_skip_i;
      }
    }

    // 5. `embed` linear layer backward:
    core::ConstMatrixView W_emb(theta_.data() + embed_ref_.off_w, d_feat, d_attn_);
    core::MatrixView<double> dW_emb_r =
        (dp_re != nullptr) ? core::MatrixView<double>(dp_re + embed_ref_.off_w, d_feat, d_attn_)
                           : core::MatrixView<double>{};
    core::MatrixView<double> dfeat_unused{};
    core::vjp::linear_vjp(feat, W_emb, dx_re, dfeat_unused, dW_emb_r, nullptr, true, false);
    if (cplx) {
      core::MatrixView<double> dW_emb_i =
          (dp_im != nullptr) ? core::MatrixView<double>(dp_im + embed_ref_.off_w, d_feat, d_attn_)
                             : core::MatrixView<double>{};
      core::vjp::linear_vjp(feat, W_emb, dx_im, dfeat_unused, dW_emb_i, nullptr, true, false);
    }
    if (kfac_s != nullptr) {
      kfac_s->accumulate_dense(embed_ref_.blk_idx, feat, false, dx_re, dx_im);
    }
  };

  head_fn(x, raw, backprop_fn);
}

void PsiformerWavefunction::eval_states_param_grad(core::ConstMatrixView R,
                                                   PsiVal* states_out,
                                                   core::MatrixView<double> dtheta_log_abs_s_x_p,
                                                   core::MatrixView<double> dtheta_phase_s_x_p,
                                                   core::Arena& arena,
                                                   KfacBlockAccumulator* kfac_acc) const {
  if (!dtheta_log_abs_s_x_p.empty()) dtheta_log_abs_s_x_p.set_zero();
  if (!dtheta_phase_s_x_p.empty()) dtheta_phase_s_x_p.set_zero();

  const std::size_t ne = sys_.num_electrons();
  const bool cplx = cfg_.complex_output;
  const double* sscale = cfg_.state_scale.empty() ? nullptr : cfg_.state_scale.data();

  run_stream_vjp_impl(R, arena, [&](core::ConstMatrixView x_final,
                                    const RawCoordFeatures& raw,
                                    const BackpropStreamFn& backprop_fn) {
    for (std::size_t s = 0; s < orb_spec_.num_states; ++s) {
      core::ArenaScope state_scope(arena);
      double* dp_re = dtheta_log_abs_s_x_p.empty() ? nullptr : dtheta_log_abs_s_x_p.row_ptr(s);
      double* dp_im = dtheta_phase_s_x_p.empty() ? nullptr : dtheta_phase_s_x_p.row_ptr(s);
      KfacBlockAccumulator* kfac_s = (s == 0) ? kfac_acc : nullptr;

      core::MatrixView<double> dx_re = core::make_arena_matrix<double>(arena, ne, d_attn_, true);
      core::MatrixView<double> dx_im =
          cplx ? core::make_arena_matrix<double>(arena, ne, d_attn_, true)
               : core::MatrixView<double>{};

      states_out[s] = eval_state_from_features_vjp(
          orb_spec_, env_spec_, jas_spec_, s, theta_.data(), sscale,
          x_final, raw, dx_re, dx_im, dp_re, dp_im, kfac_s, arena);
      backprop_fn(dx_re, dx_im, cplx, dp_re, dp_im, kfac_s);
    }
  });
}

void PsiformerWavefunction::eval_orbitals_vjp(
    core::ConstMatrixView R,
    std::vector<core::Tensor<double>>& orbitals_out,
    const std::function<void(const std::vector<core::Tensor<double>>&,
                             std::vector<core::Tensor<double>>&)>& make_cotangent,
    double* dtheta_acc,
    core::Arena& arena) const {
  if (dtheta_acc == nullptr || !make_cotangent) {
    orbitals_out = eval_orbitals(R, arena);
    return;
  }
  const std::size_t ne = sys_.num_electrons();
  run_stream_vjp_impl(R, arena, [&](core::ConstMatrixView x_final,
                                    const RawCoordFeatures& raw,
                                    const BackpropStreamFn& backprop_fn) {
    core::ArenaScope scope(arena);
    core::MatrixView<double> dx = core::make_arena_matrix<double>(arena, ne, d_attn_, true);
    eval_orbital_matrices_vjp(orb_spec_, env_spec_, jas_spec_, theta_.data(),
                              x_final, raw, orbitals_out, make_cotangent,
                              dx, dtheta_acc, arena);
    backprop_fn(dx, core::ConstMatrixView{}, false, dtheta_acc, nullptr, nullptr);
  });
}

PsiVal PsiformerWavefunction::eval_param_grad(core::ConstMatrixView R,
                                              double* dtheta_log_abs_out,
                                              double* dtheta_phase_out,
                                              core::Arena& arena,
                                              KfacBlockAccumulator* kfac_acc) const {
  const std::size_t P = theta_.size();
  if (orb_spec_.num_states == 1) {
    PsiVal pv{};
    core::MatrixView<double> dp_re =
        (dtheta_log_abs_out != nullptr) ? core::MatrixView<double>(dtheta_log_abs_out, 1, P)
                                        : core::MatrixView<double>{};
    core::MatrixView<double> dp_im =
        (dtheta_phase_out != nullptr) ? core::MatrixView<double>(dtheta_phase_out, 1, P)
                                      : core::MatrixView<double>{};
    eval_states_param_grad(R, &pv, dp_re, dp_im, arena, kfac_acc);
    return pv;
  }
  core::ArenaScope scope(arena);
  std::vector<PsiVal> pvs(orb_spec_.num_states);
  core::MatrixView<double> dp_re =
      (dtheta_log_abs_out != nullptr) ? core::make_arena_matrix<double>(arena, orb_spec_.num_states, P, true)
                                      : core::MatrixView<double>{};
  core::MatrixView<double> dp_im =
      (dtheta_phase_out != nullptr) ? core::make_arena_matrix<double>(arena, orb_spec_.num_states, P, true)
                                    : core::MatrixView<double>{};
  eval_states_param_grad(R, pvs.data(), dp_re, dp_im, arena, kfac_acc);
  if (dtheta_log_abs_out != nullptr) std::memcpy(dtheta_log_abs_out, dp_re.row_ptr(0), P * sizeof(double));
  if (dtheta_phase_out != nullptr) std::memcpy(dtheta_phase_out, dp_im.row_ptr(0), P * sizeof(double));
  return pvs[0];
}

// -----------------------------------------------------------------------------
// Exact `O(N_e)` Layer-0 Incremental Single-Electron Evaluator (`single_electron.py`)
// -----------------------------------------------------------------------------

std::unique_ptr<SingleElectronState> PsiformerWavefunction::init_single_electron(
    core::ConstMatrixView R, core::Arena& arena) const {
  if (!supports_single_electron()) {
    return Wavefunction::init_single_electron(R, arena);
  }
  core::ArenaScope scope(arena);
  const std::size_t ne = sys_.num_electrons();
  const std::size_t nch = orb_spec_.active_spin_counts.size();
  const std::size_t d_feat = feat_spec_.d1_in + 1;
  const std::size_t H = cfg_.num_heads;
  const std::size_t dh = cfg_.heads_dim;
  const double scale = 1.0 / std::sqrt(static_cast<double>(dh));
  assert(R.size() == 3 * ne);

  auto st = std::make_unique<PsiformerSingleElectronState>();
  st->positions.resize({ne, 3}, false);
  for (std::size_t i = 0; i < R.rows(); ++i) {
    std::memcpy(st->positions.data() + i * R.cols(), R.row_ptr(i), R.cols() * sizeof(double));
  }
  core::ConstMatrixView R_ne3 = st->positions.matrix_view();
  const RawCoordFeatures raw = construct_raw_coord_features(R_ne3, atoms_tensor_.matrix_view(), arena);

  core::MatrixView<double> ae_feat = core::make_arena_matrix<double>(arena, ne, feat_spec_.d1_in, false);
  eval_input_features_primal(feat_spec_, raw, ae_feat, core::TensorView<double>{});

  core::MatrixView<double> feat = core::make_arena_matrix<double>(arena, ne, d_feat, false);
  for (std::size_t i = 0; i < ne; ++i) {
    std::memcpy(feat.row_ptr(i), ae_feat.row_ptr(i), feat_spec_.d1_in * sizeof(double));
    feat(i, feat_spec_.d1_in) = spins_[i];
  }

  st->x0.resize({ne, d_attn_}, false);
  core::linalg::gemm(
      feat, core::ConstMatrixView(theta_.data() + embed_ref_.off_w, d_feat, d_attn_),
      st->x0.matrix_view());

  const AttentionRef& a0 = attn_refs_[0];
  st->q0.resize({ne, d_attn_}, false);
  st->k0.resize({ne, d_attn_}, false);
  st->v0.resize({ne, d_attn_}, false);
  core::linalg::gemm(st->x0.matrix_view(), core::ConstMatrixView(theta_.data() + a0.q_w.off_w, d_attn_, d_attn_), st->q0.matrix_view());
  core::linalg::gemm(st->x0.matrix_view(), core::ConstMatrixView(theta_.data() + a0.k_w.off_w, d_attn_, d_attn_), st->k0.matrix_view());
  core::linalg::gemm(st->x0.matrix_view(), core::ConstMatrixView(theta_.data() + a0.v_w.off_w, d_attn_, d_attn_), st->v0.matrix_view());

  st->logits0.resize({H, ne, ne}, false);
  core::MatrixView<double> attn0 = core::make_arena_matrix<double>(arena, ne, d_attn_, true);
  double* probs = arena.alloc<double>(ne);
  for (std::size_t h = 0; h < H; ++h) {
    const std::size_t h0 = h * dh;
    for (std::size_t t = 0; t < ne; ++t) {
      double max_s = -1e300;
      for (std::size_t u = 0; u < ne; ++u) {
        double dot = 0.0;
        for (std::size_t d = 0; d < dh; ++d) dot += st->q0(t, h0 + d) * st->k0(u, h0 + d);
        const double lval = dot * scale;
        st->logits0(h, t, u) = lval;
        if (lval > max_s) max_s = lval;
      }
      double sum_e = 0.0;
      for (std::size_t u = 0; u < ne; ++u) {
        probs[u] = std::exp(st->logits0(h, t, u) - max_s);
        sum_e += probs[u];
      }
      const double inv_sum = 1.0 / sum_e;
      for (std::size_t u = 0; u < ne; ++u) {
        const double w = probs[u] * inv_sum;
        for (std::size_t d = 0; d < dh; ++d) attn0(t, h0 + d) += w * st->v0(u, h0 + d);
      }
    }
  }

  core::MatrixView<double> x = core::make_arena_matrix<double>(arena, ne, d_attn_, false);
  std::memcpy(x.data(), st->x0.data(), ne * d_attn_ * sizeof(double));
  core::linalg::gemm(
      attn0, core::ConstMatrixView(theta_.data() + a0.attn_output.off_w, d_attn_, d_attn_),
      x, 1.0, 1.0);

  auto finish_mlp_and_ln = [&](std::size_t l, core::MatrixView<double> x_cur) {
    if (post_norm_) {
      apply_layernorm_primal_inplace(
          x_cur, theta_.data() + ln_refs_[l].first.off_scale, theta_.data() + ln_refs_[l].first.off_offset);
    }
    core::MatrixView<double> z = x_cur;
    for (const LinearRef& mr : mlp_refs_[l]) {
      core::MatrixView<double> z_nxt = core::make_arena_matrix<double>(arena, ne, mr.out_dim, false);
      core::linalg::gemm(z, core::ConstMatrixView(theta_.data() + mr.off_w, mr.in_dim, mr.out_dim), z_nxt);
      const double* b = theta_.data() + mr.off_b;
      for (std::size_t i = 0; i < ne; ++i) {
        double* row = z_nxt.row_ptr(i);
        for (std::size_t m = 0; m < mr.out_dim; ++m) row[m] = std::tanh(row[m] + b[m]);
      }
      z = z_nxt;
    }
    core::linalg::axpy(ne * d_attn_, 1.0, z.data(), x_cur.data());
    if (post_norm_) {
      apply_layernorm_primal_inplace(
          x_cur, theta_.data() + ln_refs_[l].second.off_scale, theta_.data() + ln_refs_[l].second.off_offset);
    }
  };

  finish_mlp_and_ln(0, x);
  core::MatrixView<double> attn_tmp = core::make_arena_matrix<double>(arena, ne, d_attn_, false);
  for (std::size_t l = 1; l < cfg_.num_layers; ++l) {
    const AttentionRef& ar = attn_refs_[l];
    eval_self_attention_primal(
        x,
        core::ConstMatrixView(theta_.data() + ar.q_w.off_w, d_attn_, d_attn_),
        core::ConstMatrixView(theta_.data() + ar.k_w.off_w, d_attn_, d_attn_),
        core::ConstMatrixView(theta_.data() + ar.v_w.off_w, d_attn_, d_attn_),
        core::ConstMatrixView(theta_.data() + ar.attn_output.off_w, d_attn_, d_attn_),
        H, dh, attn_tmp, arena);
    core::linalg::axpy(ne * d_attn_, 1.0, attn_tmp.data(), x.data());
    finish_mlp_and_ln(l, x);
  }

  if (env_spec_.stage == EnvelopeApplyStage::kPreOrbital) {
    st->env_base.resize(1);
    st->env_base[0].resize({ne, d_attn_}, false);
    eval_envelope_channel_primal(
        env_spec_, 0, theta_.data(), raw.ae, raw.r_ae, st->env_base[0].matrix_view(), arena);
  } else {
    st->env_base.resize(nch);
    for (std::size_t c = 0; c < nch; ++c) {
      const LinearHeadMeta& hm = orb_spec_.heads[c];
      st->env_base[c].resize({hm.n_elec_ch, hm.m_orb}, false);
      core::ConstTensorView ae_c(
          raw.ae.data() + hm.row_offset * env_spec_.natoms * 3,
          {hm.n_elec_ch, env_spec_.natoms, 3});
      core::ConstMatrixView rae_c = raw.r_ae.row_slice(hm.row_offset, hm.n_elec_ch);
      eval_envelope_channel_primal(
          env_spec_, c, theta_.data(), ae_c, rae_c, st->env_base[c].matrix_view(), arena);
    }
  }

  st->denom_states.resize(orb_spec_.num_states);
  eval_base_denom_from_features(
      orb_spec_, env_spec_, theta_.data(), x, st->env_base, st->denom_states.data(), arena);

  const double j_val = eval_jastrow_primal(jas_spec_, theta_.data(), raw);
  const double sscale0 = cfg_.state_scale.empty() ? 0.0 : cfg_.state_scale[0];
  st->current_psi = st->denom_states[0];
  if (std::isfinite(st->current_psi.log_abs)) {
    st->current_psi.log_abs += j_val + sscale0;
  }
  return st;
}

void PsiformerWavefunction::ratios_states_single_electron_batch(
    const SingleElectronState& base_state,
    std::size_t elec_idx,
    core::ConstMatrixView new_positions,
    PsiVal* ratios_nq_x_s_out,
    core::Arena& arena) const {
  const std::size_t nq = new_positions.rows();
  if (nq == 0) return;

  const auto* st = dynamic_cast<const PsiformerSingleElectronState*>(&base_state);
  if (!supports_single_electron() || st == nullptr) {
    const std::size_t ne = sys_.num_electrons();
    core::ArenaScope scope(arena);
    core::MatrixView<double> r_trial = core::make_arena_matrix<double>(arena, ne, 3, false);
    std::vector<PsiVal> base_states(orb_spec_.num_states);
    eval_states_log_psi(base_state.positions.matrix_view(), base_states.data(), arena);
    std::vector<PsiVal> new_states(orb_spec_.num_states);
    for (std::size_t q = 0; q < nq; ++q) {
      std::memcpy(r_trial.data(), base_state.positions.data(), ne * 3 * sizeof(double));
      std::memcpy(r_trial.row_ptr(elec_idx), new_positions.row_ptr(q), 3 * sizeof(double));
      eval_states_log_psi(r_trial, new_states.data(), arena);
      for (std::size_t s = 0; s < orb_spec_.num_states; ++s) {
        ratios_nq_x_s_out[q * orb_spec_.num_states + s] = PsiVal::ratio(new_states[s], base_states[s]);
      }
    }
    return;
  }

  core::ArenaScope outer_scope(arena);
  const std::size_t ne = sys_.num_electrons();
  const std::size_t na_atoms = sys_.num_atoms();
  const std::size_t d_feat = feat_spec_.d1_in + 1;
  const std::size_t H = cfg_.num_heads;
  const std::size_t dh = cfg_.heads_dim;
  const double scale = 1.0 / std::sqrt(static_cast<double>(dh));
  core::ConstMatrixView R_base = st->positions.matrix_view();
  const double* r_e_old = R_base.row_ptr(elec_idx);

  // 1. Evaluate 1e features + spin ONLY for moved electron `elec_idx` (`[nq, d_feat]`):
  core::MatrixView<double> ae_e_all = core::make_arena_matrix<double>(arena, nq * na_atoms, 3, false);
  core::MatrixView<double> rae_e_all = core::make_arena_matrix<double>(arena, nq, std::max<std::size_t>(na_atoms, 1), false);
  core::MatrixView<double> feat_e_q = core::make_arena_matrix<double>(arena, nq, d_feat, false);
  for (std::size_t q = 0; q < nq; ++q) {
    core::MatrixView<double> ae_q = ae_e_all.row_slice(q * na_atoms, na_atoms);
    eval_input_features_single_electron(
        feat_spec_, new_positions.row_ptr(q), R_base, atoms_tensor_.matrix_view(), elec_idx,
        ae_q, rae_e_all.row_ptr(q), feat_e_q.row_ptr(q),
        core::MatrixView<double>{}, core::MatrixView<double>{});
    feat_e_q(q, feat_spec_.d1_in) = spins_[elec_idx];
  }

  // 2. Project `x0_e, q0_e, k0_e, v0_e` ONLY for moved electron (`[nq, d_attn]`):
  const AttentionRef& a0 = attn_refs_[0];
  core::MatrixView<double> x0_e = core::make_arena_matrix<double>(arena, nq, d_attn_, false);
  core::MatrixView<double> q0_e = core::make_arena_matrix<double>(arena, nq, d_attn_, false);
  core::MatrixView<double> k0_e = core::make_arena_matrix<double>(arena, nq, d_attn_, false);
  core::MatrixView<double> v0_e = core::make_arena_matrix<double>(arena, nq, d_attn_, false);

  core::linalg::gemm(feat_e_q, core::ConstMatrixView(theta_.data() + embed_ref_.off_w, d_feat, d_attn_), x0_e);
  core::linalg::gemm(x0_e, core::ConstMatrixView(theta_.data() + a0.q_w.off_w, d_attn_, d_attn_), q0_e);
  core::linalg::gemm(x0_e, core::ConstMatrixView(theta_.data() + a0.k_w.off_w, d_attn_, d_attn_), k0_e);
  core::linalg::gemm(x0_e, core::ConstMatrixView(theta_.data() + a0.v_w.off_w, d_attn_, d_attn_), v0_e);

  // 3. Layer-0 incremental attention update (`row e` and `col e` of `logits0`, copy-free `v0`!):
  core::MatrixView<double> attn0_q = core::make_arena_matrix<double>(arena, nq * ne, d_attn_, true);
  double* lrow = arena.alloc<double>(ne);
  double* dv_e = arena.alloc<double>(d_attn_);

  for (std::size_t q = 0; q < nq; ++q) {
    for (std::size_t m = 0; m < d_attn_; ++m) {
      dv_e[m] = v0_e(q, m) - st->v0(elec_idx, m);
    }
    for (std::size_t h = 0; h < H; ++h) {
      const std::size_t h0 = h * dh;
      const double* q_eh = q0_e.row_ptr(q) + h0;
      const double* k_eh = k0_e.row_ptr(q) + h0;
      const double* dv_eh = dv_e + h0;

      for (std::size_t t = 0; t < ne; ++t) {
        double max_s = -1e300;
        if (t == elec_idx) {
          for (std::size_t u = 0; u < ne; ++u) {
            const double* k_uh = (u == elec_idx) ? k_eh : (st->k0.matrix_view().row_ptr(u) + h0);
            double dot = 0.0;
            for (std::size_t d = 0; d < dh; ++d) dot += q_eh[d] * k_uh[d];
            lrow[u] = dot * scale;
            if (lrow[u] > max_s) max_s = lrow[u];
          }
        } else {
          const double* q_th = st->q0.matrix_view().row_ptr(t) + h0;
          for (std::size_t u = 0; u < ne; ++u) {
            if (u == elec_idx) {
              double dot = 0.0;
              for (std::size_t d = 0; d < dh; ++d) dot += q_th[d] * k_eh[d];
              lrow[u] = dot * scale;
            } else {
              lrow[u] = st->logits0(h, t, u);
            }
            if (lrow[u] > max_s) max_s = lrow[u];
          }
        }

        double sum_e = 0.0;
        for (std::size_t u = 0; u < ne; ++u) {
          lrow[u] = std::exp(lrow[u] - max_s);
          sum_e += lrow[u];
        }
        const double inv_sum = 1.0 / sum_e;
        double* out_th = attn0_q.row_ptr(q * ne + t) + h0;
        for (std::size_t u = 0; u < ne; ++u) {
          const double w = lrow[u] * inv_sum;
          const double* v_uh = st->v0.matrix_view().row_ptr(u) + h0;
          for (std::size_t d = 0; d < dh; ++d) out_th[d] += w * v_uh[d];
        }
        const double w_e = lrow[elec_idx] * inv_sum;
        for (std::size_t d = 0; d < dh; ++d) out_th[d] += w_e * dv_eh[d];
      }
    }
  }

  core::MatrixView<double> x_q = core::make_arena_matrix<double>(arena, nq * ne, d_attn_, false);
  for (std::size_t q = 0; q < nq; ++q) {
    for (std::size_t i = 0; i < ne; ++i) {
      const double* src = (i == elec_idx) ? x0_e.row_ptr(q) : st->x0.matrix_view().row_ptr(i);
      std::memcpy(x_q.row_ptr(q * ne + i), src, d_attn_ * sizeof(double));
    }
  }
  // Batched `(nq * ne, d_attn)` output projection + residual!
  core::linalg::gemm(
      attn0_q, core::ConstMatrixView(theta_.data() + a0.attn_output.off_w, d_attn_, d_attn_),
      x_q, 1.0, 1.0);

  auto apply_mlp_ln_batched = [&](std::size_t l, core::MatrixView<double> xm) {
    if (post_norm_) {
      apply_layernorm_primal_inplace(
          xm, theta_.data() + ln_refs_[l].first.off_scale, theta_.data() + ln_refs_[l].first.off_offset);
    }
    core::MatrixView<double> z = xm;
    for (const LinearRef& mr : mlp_refs_[l]) {
      core::MatrixView<double> z_nxt = core::make_arena_matrix<double>(arena, nq * ne, mr.out_dim, false);
      core::linalg::gemm(z, core::ConstMatrixView(theta_.data() + mr.off_w, mr.in_dim, mr.out_dim), z_nxt);
      const double* b = theta_.data() + mr.off_b;
      for (std::size_t r = 0; r < nq * ne; ++r) {
        double* row = z_nxt.row_ptr(r);
        for (std::size_t m = 0; m < mr.out_dim; ++m) row[m] = std::tanh(row[m] + b[m]);
      }
      z = z_nxt;
    }
    core::linalg::axpy(nq * ne * d_attn_, 1.0, z.data(), xm.data());
    if (post_norm_) {
      apply_layernorm_primal_inplace(
          xm, theta_.data() + ln_refs_[l].second.off_scale, theta_.data() + ln_refs_[l].second.off_offset);
    }
  };

  apply_mlp_ln_batched(0, x_q);

  // 4. Layers `1 .. num_layers - 1`:
  core::MatrixView<double> attn_tmp = core::make_arena_matrix<double>(arena, ne, d_attn_, false);
  for (std::size_t l = 1; l < cfg_.num_layers; ++l) {
    const AttentionRef& ar = attn_refs_[l];
    core::ConstMatrixView Wq(theta_.data() + ar.q_w.off_w, d_attn_, d_attn_);
    core::ConstMatrixView Wk(theta_.data() + ar.k_w.off_w, d_attn_, d_attn_);
    core::ConstMatrixView Wv(theta_.data() + ar.v_w.off_w, d_attn_, d_attn_);
    core::ConstMatrixView Wo(theta_.data() + ar.attn_output.off_w, d_attn_, d_attn_);
    for (std::size_t q = 0; q < nq; ++q) {
      core::MatrixView<double> x1 = x_q.row_slice(q * ne, ne);
      eval_self_attention_primal(x1, Wq, Wk, Wv, Wo, H, dh, attn_tmp, arena);
      core::linalg::axpy(ne * d_attn_, 1.0, attn_tmp.data(), x1.data());
    }
    apply_mlp_ln_batched(l, x_q);
  }

  // 5. Zero-copy envelope + determinant + Jastrow ratio per candidate `q`:
  for (std::size_t q = 0; q < nq; ++q) {
    core::ConstMatrixView x_1 = x_q.row_slice(q * ne, ne);
    core::ConstMatrixView ae_e_q = ae_e_all.row_slice(q * na_atoms, na_atoms);
    eval_single_electron_ratios_from_features(
        orb_spec_, env_spec_, jas_spec_, theta_.data(),
        x_1, st->env_base, elec_idx, ae_e_q, rae_e_all.row_ptr(q),
        new_positions.row_ptr(q), r_e_old, R_base,
        st->denom_states.data(), ratios_nq_x_s_out + q * orb_spec_.num_states, arena);
  }
}

PsiVal PsiformerWavefunction::ratio_single_electron(const SingleElectronState& state,
                                                    std::size_t elec_idx,
                                                    const double* new_pos,
                                                    core::Arena& arena) const {
  core::ArenaScope scope(arena);
  std::vector<PsiVal> out(orb_spec_.num_states);
  ratios_states_single_electron_batch(
      state, elec_idx, core::ConstMatrixView(new_pos, 1, 3), out.data(), arena);
  return out[0];
}

void PsiformerWavefunction::ratios_single_electron_batch(const SingleElectronState& state,
                                                         std::size_t elec_idx,
                                                         core::ConstMatrixView new_positions,
                                                         PsiVal* ratios_out,
                                                         core::Arena& arena) const {
  const std::size_t nq = new_positions.rows();
  if (orb_spec_.num_states == 1) {
    ratios_states_single_electron_batch(state, elec_idx, new_positions, ratios_out, arena);
    return;
  }
  core::ArenaScope scope(arena);
  std::vector<PsiVal> all(nq * orb_spec_.num_states);
  ratios_states_single_electron_batch(state, elec_idx, new_positions, all.data(), arena);
  for (std::size_t q = 0; q < nq; ++q) {
    ratios_out[q] = all[q * orb_spec_.num_states];
  }
}

void PsiformerWavefunction::accept_single_electron(SingleElectronState& base_state,
                                                   std::size_t elec_idx,
                                                   const double* new_pos,
                                                   core::Arena& arena) const {
  auto* st = dynamic_cast<PsiformerSingleElectronState*>(&base_state);
  if (!supports_single_electron() || st == nullptr) {
    Wavefunction::accept_single_electron(base_state, elec_idx, new_pos, arena);
    return;
  }

  // Incremental `O(N_e)` update of `x0, q0, k0, v0, logits0, env_base`:
  core::ArenaScope scope(arena);
  const std::size_t ne = sys_.num_electrons();
  const std::size_t na_atoms = sys_.num_atoms();
  const std::size_t nch = orb_spec_.active_spin_counts.size();
  const std::size_t d_feat = feat_spec_.d1_in + 1;
  const std::size_t H = cfg_.num_heads;
  const std::size_t dh = cfg_.heads_dim;
  const double scale = 1.0 / std::sqrt(static_cast<double>(dh));

  std::memcpy(st->positions.matrix_view().row_ptr(elec_idx), new_pos, 3 * sizeof(double));
  core::ConstMatrixView R_cur = st->positions.matrix_view();

  core::MatrixView<double> ae_e = core::make_arena_matrix<double>(arena, na_atoms, 3, false);
  double* rae_e = arena.alloc<double>(std::max<std::size_t>(na_atoms, 1));
  double* feat_e = arena.alloc<double>(d_feat);
  eval_input_features_single_electron(
      feat_spec_, new_pos, R_cur, atoms_tensor_.matrix_view(), elec_idx,
      ae_e, rae_e, feat_e, core::MatrixView<double>{}, core::MatrixView<double>{});
  feat_e[feat_spec_.d1_in] = spins_[elec_idx];

  double* x0_e = st->x0.matrix_view().row_ptr(elec_idx);
  double* q0_e = st->q0.matrix_view().row_ptr(elec_idx);
  double* k0_e = st->k0.matrix_view().row_ptr(elec_idx);
  double* v0_e = st->v0.matrix_view().row_ptr(elec_idx);

  core::linalg::gemv(core::linalg::Transpose::kTrans,
                     core::ConstMatrixView(theta_.data() + embed_ref_.off_w, d_feat, d_attn_),
                     feat_e, x0_e, 1.0, 0.0);
  const AttentionRef& a0 = attn_refs_[0];
  core::linalg::gemv(core::linalg::Transpose::kTrans,
                     core::ConstMatrixView(theta_.data() + a0.q_w.off_w, d_attn_, d_attn_),
                     x0_e, q0_e, 1.0, 0.0);
  core::linalg::gemv(core::linalg::Transpose::kTrans,
                     core::ConstMatrixView(theta_.data() + a0.k_w.off_w, d_attn_, d_attn_),
                     x0_e, k0_e, 1.0, 0.0);
  core::linalg::gemv(core::linalg::Transpose::kTrans,
                     core::ConstMatrixView(theta_.data() + a0.v_w.off_w, d_attn_, d_attn_),
                     x0_e, v0_e, 1.0, 0.0);

  for (std::size_t h = 0; h < H; ++h) {
    const std::size_t h0 = h * dh;
    for (std::size_t u = 0; u < ne; ++u) {
      double dot_r = 0.0, dot_c = 0.0;
      for (std::size_t d = 0; d < dh; ++d) {
        dot_r += q0_e[h0 + d] * st->k0(u, h0 + d);
        dot_c += st->q0(u, h0 + d) * k0_e[h0 + d];
      }
      st->logits0(h, elec_idx, u) = dot_r * scale;
      st->logits0(h, u, elec_idx) = dot_c * scale;
    }
  }

  if (env_spec_.stage == EnvelopeApplyStage::kPreOrbital) {
    eval_envelope_single_electron_row(
        env_spec_, 0, theta_.data(), ae_e, rae_e,
        st->env_base[0].matrix_view().row_ptr(elec_idx), arena);
  } else if (env_spec_.cfg.kind != EnvelopeKind::kNull) {
    const std::size_t ch_e = (nch == 1 || elec_idx < sys_.n_alpha()) ? 0 : 1;
    const LinearHeadMeta& hm = orb_spec_.heads[ch_e];
    eval_envelope_single_electron_row(
        env_spec_, ch_e, theta_.data(), ae_e, rae_e,
        st->env_base[ch_e].matrix_view().row_ptr(elec_idx - hm.row_offset), arena);
  }

  // Recompute `denom_states` and `current_psi` from updated `x0, logits0, v0, env_base`:
  core::MatrixView<double> attn0 = core::make_arena_matrix<double>(arena, ne, d_attn_, true);
  double* probs = arena.alloc<double>(ne);
  for (std::size_t h = 0; h < H; ++h) {
    const std::size_t h0 = h * dh;
    for (std::size_t t = 0; t < ne; ++t) {
      double max_s = -1e300;
      for (std::size_t u = 0; u < ne; ++u) {
        if (st->logits0(h, t, u) > max_s) max_s = st->logits0(h, t, u);
      }
      double sum_e = 0.0;
      for (std::size_t u = 0; u < ne; ++u) {
        probs[u] = std::exp(st->logits0(h, t, u) - max_s);
        sum_e += probs[u];
      }
      const double inv_sum = 1.0 / sum_e;
      for (std::size_t u = 0; u < ne; ++u) {
        const double w = probs[u] * inv_sum;
        for (std::size_t d = 0; d < dh; ++d) attn0(t, h0 + d) += w * st->v0(u, h0 + d);
      }
    }
  }

  core::MatrixView<double> x = core::make_arena_matrix<double>(arena, ne, d_attn_, false);
  std::memcpy(x.data(), st->x0.data(), ne * d_attn_ * sizeof(double));
  core::linalg::gemm(
      attn0, core::ConstMatrixView(theta_.data() + a0.attn_output.off_w, d_attn_, d_attn_),
      x, 1.0, 1.0);

  auto finish_mlp_and_ln = [&](std::size_t l, core::MatrixView<double> x_cur) {
    if (post_norm_) {
      apply_layernorm_primal_inplace(
          x_cur, theta_.data() + ln_refs_[l].first.off_scale, theta_.data() + ln_refs_[l].first.off_offset);
    }
    core::MatrixView<double> z = x_cur;
    for (const LinearRef& mr : mlp_refs_[l]) {
      core::MatrixView<double> z_nxt = core::make_arena_matrix<double>(arena, ne, mr.out_dim, false);
      core::linalg::gemm(z, core::ConstMatrixView(theta_.data() + mr.off_w, mr.in_dim, mr.out_dim), z_nxt);
      const double* b = theta_.data() + mr.off_b;
      for (std::size_t i = 0; i < ne; ++i) {
        double* row = z_nxt.row_ptr(i);
        for (std::size_t m = 0; m < mr.out_dim; ++m) row[m] = std::tanh(row[m] + b[m]);
      }
      z = z_nxt;
    }
    core::linalg::axpy(ne * d_attn_, 1.0, z.data(), x_cur.data());
    if (post_norm_) {
      apply_layernorm_primal_inplace(
          x_cur, theta_.data() + ln_refs_[l].second.off_scale, theta_.data() + ln_refs_[l].second.off_offset);
    }
  };

  finish_mlp_and_ln(0, x);
  core::MatrixView<double> attn_tmp = core::make_arena_matrix<double>(arena, ne, d_attn_, false);
  for (std::size_t l = 1; l < cfg_.num_layers; ++l) {
    const AttentionRef& ar = attn_refs_[l];
    eval_self_attention_primal(
        x,
        core::ConstMatrixView(theta_.data() + ar.q_w.off_w, d_attn_, d_attn_),
        core::ConstMatrixView(theta_.data() + ar.k_w.off_w, d_attn_, d_attn_),
        core::ConstMatrixView(theta_.data() + ar.v_w.off_w, d_attn_, d_attn_),
        core::ConstMatrixView(theta_.data() + ar.attn_output.off_w, d_attn_, d_attn_),
        H, dh, attn_tmp, arena);
    core::linalg::axpy(ne * d_attn_, 1.0, attn_tmp.data(), x.data());
    finish_mlp_and_ln(l, x);
  }

  eval_base_denom_from_features(
      orb_spec_, env_spec_, theta_.data(), x, st->env_base, st->denom_states.data(), arena);
  const RawCoordFeatures raw_new =
      construct_raw_coord_features(R_cur, atoms_tensor_.matrix_view(), arena);
  const double j_val = eval_jastrow_primal(jas_spec_, theta_.data(), raw_new);
  const double sscale0 = cfg_.state_scale.empty() ? 0.0 : cfg_.state_scale[0];
  st->current_psi = st->denom_states[0];
  if (std::isfinite(st->current_psi.log_abs)) {
    st->current_psi.log_abs += j_val + sscale0;
  }
}

}  // namespace ferminet::net
