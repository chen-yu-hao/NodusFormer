// Molecular LapNet port of ByteDance JAQMC, commit 55bcc03c (Apache-2.0).
#include "ferminet/net/lapnet.hpp"

#include <algorithm>
#include <cmath>
#include <functional>

#include "layer_primitives.hpp"

namespace ferminet::net {
using core::ConstMatrixView;
using core::MatrixView;
using Jet = core::jet::JetView<double>;

LapNetWavefunction::LapNetWavefunction(SystemSpec sys, LapNetConfig cfg, std::uint64_t seed)
    : sys_(std::move(sys)), cfg_(cfg), atoms_(sys_.atom_coords_tensor()) {
  if (sys_.ndim != 3 || sys_.pbc.enabled || !sys_.num_electrons() || cfg.num_layers < 1 || cfg.num_heads < 1 ||
      cfg.heads_dim < 1 || cfg.num_local_updates < 0 || cfg.determinants < 1)
    throw std::invalid_argument("Invalid molecular LapNet system or dimensions");
  width_ = std::size_t(cfg.num_heads) * cfg.heads_dim;
  FeatureLayerConfig f;
  f.rescale_inputs = cfg.rescale_inputs;
  features_ = FeatureLayerSpec::from_system(sys_, f);
  orbitals_ = make_orbital_det_spec(sys_, width_, cfg.determinants, 0, true, cfg.bias_orbitals, false);
  std::vector<std::size_t> dims;
  for (const auto& head : orbitals_.heads)
    dims.push_back(head.m_orb);
  std::size_t offset = 0;
  if (cfg.envelope.kind != EnvelopeKind::kIsotropic && cfg.envelope.kind != EnvelopeKind::kDiagonal &&
      cfg.envelope.kind != EnvelopeKind::kNull)
    throw std::invalid_argument("Unsupported molecular LapNet envelope");
  cfg_.abs_isotropic = cfg.abs_isotropic && cfg.envelope.kind == EnvelopeKind::kIsotropic;
  envelope_ =
      EnvelopeSpec::build(sys_, cfg.envelope, width_, orbitals_.active_spin_counts, dims, offset, blocks_, theta_);
  jastrow_ = JastrowSpec::build(sys_, cfg.jastrow, offset, blocks_, theta_);
  if (cfg.jastrow == JastrowKind::kSimpleEE) {
    theta_[jastrow_.off_ee_anti] = cfg.jastrow_alpha_init;
    theta_[jastrow_.off_ee_par] = cfg.jastrow_alpha_init;
  }
  core::PCG64 rng(seed);
  auto dense = [&](std::string name, std::size_t in, std::size_t out, bool bias) {
    ParamBlockMeta b;
    b.name = std::move(name);
    b.in_dim = in;
    b.out_dim = out;
    b.repeat_count = sys_.num_electrons();
    b.has_bias = bias;
    b.offset = theta_.size();
    b.bias_offset = b.offset + in * out;
    b.size = in * out + (bias ? out : 0);
    b.weight_decay = true;
    b.kfac_type = ParamBlockType::RepeatedDenseKronecker;
    b.shape = {in, out};
    theta_.resize(b.offset + b.size);
    rng.fill_normal(theta_.data() + b.offset, in * out, 0., 1. / std::sqrt(double(in)));
    if (bias)
      rng.fill_normal(theta_.data() + b.bias_offset, out);
    blocks_.push_back(b);
    return blocks_.size() - 1;
  };
  auto norm = [&](const std::string& name) {
    const auto first = blocks_.size();
    for (const std::string leaf : {"scale", "bias"}) {
      ParamBlockMeta b;
      b.name = name + "/" + leaf;
      b.offset = theta_.size();
      b.size = width_;
      b.shape = {width_};
      b.kfac_type = ParamBlockType::ScaleShiftDiagonal;
      theta_.insert(theta_.end(), width_, leaf == "scale" ? 1. : 0.);
      blocks_.push_back(b);
    }
    return first;
  };
  input_ = dense("input_projection", features_.d1_in + 1, width_, cfg.use_input_bias);
  for (int i = 0; i < cfg.num_layers; ++i) {
    const auto name = "layers_" + std::to_string(i) + "/";
    auto layer_dense = [&](const std::string& suffix, std::size_t out) {
      return dense(name + suffix, width_, out, cfg.use_backbone_bias);
    };
    Layer layer;
    layer.qk = layer_dense("qk_projection", 2 * width_);
    layer.value = layer_dense("value_projection", width_);
    layer.output = layer_dense("output_projection", width_);
    layer.update = layer_dense("value_update", width_);
    if (i + 1 < cfg.num_layers)
      for (int j = 0; j < cfg.num_local_updates; ++j)
        layer.local.push_back(layer_dense("qk_update_layers_" + std::to_string(j), width_));
    if (cfg.use_layer_norm) {
      layer.qk_norm = norm(name + "qk_layernorm");
      layer.value_norm = norm(name + "value_layernorm");
      layer.post_norm = norm(name + "post_attention_layernorm");
    }
    layers_.push_back(layer);
  }
  offset = theta_.size();
  orbitals_.append_orbital_params(offset, blocks_, theta_, rng);
  if (cfg_.abs_isotropic)
    for (const auto& ch : envelope_.channels)
      sigma_sign_.insert(sigma_sign_.end(), blocks_[ch.blk_sigma].size, 1.);
}

void LapNetWavefunction::get_params(double* out) const {
  std::copy(theta_.begin(), theta_.end(), out);
  if (!cfg_.abs_isotropic)
    return;
  std::size_t j = 0;
  for (const auto& ch : envelope_.channels)
    for (std::size_t k = 0; k < blocks_[ch.blk_sigma].size; ++k)
      out[ch.off_sigma + k] *= sigma_sign_[j++];
}

void LapNetWavefunction::set_params(const double* in) {
  std::copy_n(in, theta_.size(), theta_.begin());
  if (!cfg_.abs_isotropic)
    return;
  std::size_t j = 0;
  for (const auto& ch : envelope_.channels)
    for (std::size_t k = 0; k < blocks_[ch.blk_sigma].size; ++k) {
      double& x = theta_[ch.off_sigma + k];
      sigma_sign_[j++] = x < 0 ? -1. : 1.;
      x = std::abs(x);
    }
}

// Q_i and K_j each depend on just three coordinates. Accumulate the jet of
// sum_j exp(score_ij) V_j and its normalizer using these six active lanes.
// V has a dense Jacobian after the first attention layer.
static void lapnet_attention(Jet q, Jet k, Jet v, std::size_t heads, std::size_t width, Jet out) {
  const auto n = q.num_tokens(), d = v.coord_dim();
  const double scale = 1. / std::sqrt(double(width));
  std::vector<double> scores(n), dz(d);
  for (std::size_t i = 0; i < n; ++i) {
    for (std::size_t h = 0; h < heads; ++h) {
      const auto a = i * heads * width + h * width;
      for (std::size_t j = 0; j < n; ++j) {
        const auto b = j * heads * width + h * width;
        scores[j] = scale * core::linalg::dot(width, q.val_ptr() + a, k.val_ptr() + b);
      }
      const double shift = *std::max_element(scores.begin(), scores.end());
      double z = 0., lap_z = 0.;
      std::fill(dz.begin(), dz.end(), 0.);
      for (std::size_t j = 0; j < n; ++j) {
        const auto b = j * heads * width + h * width;
        const double weight = std::exp(scores[j] - shift);
        z += weight;
        core::linalg::axpy(width, weight, v.val_ptr() + b, out.val_ptr() + a);
        if (!d)
          continue;
        double lap_score = scale * (core::linalg::dot(width, q.lap_ptr() + a, k.val_ptr() + b) +
                                    core::linalg::dot(width, q.val_ptr() + a, k.lap_ptr() + b));
        for (std::size_t xyz = 0; xyz < 3; ++xyz) {
          const auto di = 3 * i + xyz, dj = 3 * j + xyz;
          const auto* gq = q.grad_ptr(xyz) + a;
          const auto* gk = k.grad_ptr(xyz) + b;
          double qi = scale * core::linalg::dot(width, gq, k.val_ptr() + b);
          double kj = scale * core::linalg::dot(width, q.val_ptr() + a, gk);
          if (i == j) {
            lap_score += 2 * scale * core::linalg::dot(width, gq, gk);
            qi += kj;
            kj = 0.;
          }
          lap_score += qi * qi + kj * kj;
          dz[di] += weight * qi;
          dz[dj] += weight * kj;
          core::linalg::axpy(width, weight * qi, v.val_ptr() + b, out.grad_ptr(di) + a);
          core::linalg::axpy(width, weight * kj, v.val_ptr() + b, out.grad_ptr(dj) + a);
          core::linalg::axpy(width, 2 * weight * qi, v.grad_ptr(di) + b, out.lap_ptr() + a);
          core::linalg::axpy(width, 2 * weight * kj, v.grad_ptr(dj) + b, out.lap_ptr() + a);
        }
        lap_z += weight * lap_score;
        core::linalg::axpy(width, weight * lap_score, v.val_ptr() + b, out.lap_ptr() + a);
        core::linalg::axpy(width, weight, v.lap_ptr() + b, out.lap_ptr() + a);
        for (std::size_t t = 0; t < d; ++t)
          core::linalg::axpy(width, weight, v.grad_ptr(t) + b, out.grad_ptr(t) + a);
      }
      for (std::size_t c = a; c < a + width; ++c) {
        out.val_ptr()[c] /= z;
        out.lap_ptr()[c] -= out.val_ptr()[c] * lap_z;
        for (std::size_t t = 0; t < d; ++t) {
          double& g = out.grad_ptr(t)[c];
          g = (g - out.val_ptr()[c] * dz[t]) / z;
          out.lap_ptr()[c] -= 2 * g * dz[t];
        }
        out.lap_ptr()[c] /= z;
      }
    }
  }
}

// The backbone is evaluated in the same order for values, spatial jets and
// parameter VJPs. Backward closures are recorded only for a parameter VJP.
struct LapNetWavefunction::Evaluation {
  struct Node {
    Jet x;
    MatrixView<double> adj;
  };
  const LapNetWavefunction& net;
  core::Arena& arena;
  std::size_t d, ne;
  double* dp;
  KfacBlockAccumulator* kfac;
  detail::BackwardTape backward;

  Node alloc(std::size_t channels, std::size_t coord_dim) {
    return {core::jet::make_arena_jet(arena, coord_dim, ne, channels, true),
            dp ? core::make_arena_matrix<double>(arena, ne, channels, true) : MatrixView<double>{}};
  }
  Node linear(Node x, std::size_t id) {
    const auto& b = net.blocks_[id];
    Node y = alloc(b.out_dim, x.x.coord_dim());
    ConstMatrixView w(net.theta_.data() + b.offset, b.in_dim, b.out_dim);
    core::jet::linear_jet(x.x, w, b.has_bias ? net.theta_.data() + b.bias_offset : nullptr, y.x);
    if (dp)
      backward.push([=, &b] {
        core::vjp::linear_vjp(x.x.val_matrix(), w, y.adj, x.adj, {dp + b.offset, b.in_dim, b.out_dim},
                              b.has_bias ? dp + b.bias_offset : nullptr, true, true, kfac, id);
      });
    return y;
  }
  Node normalize(Node x, std::size_t id) {
    if (!net.cfg_.use_layer_norm)
      return x;
    const auto s = net.blocks_[id].offset, b = net.blocks_[id + 1].offset;
    Node y = alloc(net.width_, x.x.coord_dim());
    const double* gamma = net.theta_.data() + s;
    core::jet::layernorm_jet(x.x, gamma, net.theta_.data() + b, 1e-6, y.x);
    if (dp)
      backward.push([=] {
        core::vjp::layernorm_vjp(x.x.val_matrix(), gamma, 1e-6, y.adj, x.adj, dp + s, dp + b, true, true);
        if (kfac) {
          kfac->accumulate_diagonal(id, dp + s, nullptr, net.width_);
          kfac->accumulate_diagonal(id + 1, dp + b, nullptr, net.width_);
        }
      });
    return y;
  }
  Node residual(Node x, Node update, bool activate) {
    Node y = alloc(net.width_, x.x.coord_dim());
    if (activate)
      core::jet::tanh_jet(update.x, update.x);
    core::jet::copy_jet(x.x, y.x);
    core::jet::axpy_jet(1., update.x, y.x);
    if (dp)
      backward.push([=] {
        core::linalg::axpy(y.adj.size(), 1., y.adj.data(), x.adj.data());
        if (activate)
          core::vjp::tanh_vjp_from_output(update.x.val_ptr(), y.adj.data(), update.adj.data(), y.adj.size(), true);
        else
          core::linalg::axpy(y.adj.size(), 1., y.adj.data(), update.adj.data());
      });
    return y;
  }
  Node attend(Node qk, Node v) {
    const auto w = net.width_;
    Node q = alloc(w, qk.x.coord_dim()), k = alloc(w, qk.x.coord_dim());
    Node out = alloc(w, v.x.coord_dim());
    for (std::size_t row = 0; row < q.x.num_planes() * ne; ++row) {
      std::copy_n(qk.x.data() + row * 2 * w, w, q.x.data() + row * w);
      std::copy_n(qk.x.data() + row * 2 * w + w, w, k.x.data() + row * w);
    }
    lapnet_attention(q.x, k.x, v.x, net.cfg_.num_heads, net.cfg_.heads_dim, out.x);
    if (dp)
      backward.push([=] {
        core::vjp::scaled_dot_product_attention_vjp(q.x.val_matrix(), k.x.val_matrix(), v.x.val_matrix(), out.adj,
                                                    net.cfg_.num_heads, net.cfg_.heads_dim, q.adj, k.adj, v.adj,
                                                    &arena);
        for (std::size_t i = 0; i < ne; ++i) {
          std::copy_n(q.adj.row_ptr(i), w, qk.adj.row_ptr(i));
          std::copy_n(k.adj.row_ptr(i), w, qk.adj.row_ptr(i) + w);
        }
      });
    return out;
  }
  Node run(Node input) {
    Node local = linear(input, net.input_), dense = local;
    // Only V becomes many-electron dependent. Expand its initial Jacobian
    // once, preserving the three local derivative lanes for the entire Q/K stream.
    if (d) {
      dense = alloc(net.width_, d);
      std::copy_n(local.x.val_ptr(), local.x.flat_dim(), dense.x.val_ptr());
      std::copy_n(local.x.lap_ptr(), local.x.flat_dim(), dense.x.lap_ptr());
      for (std::size_t i = 0; i < ne; ++i)
        for (std::size_t xyz = 0; xyz < 3; ++xyz)
          std::copy_n(local.x.grad_matrix(xyz).row_ptr(i), net.width_, dense.x.grad_matrix(3 * i + xyz).row_ptr(i));
    }
    for (const auto& layer : net.layers_) {
      Node qk = linear(normalize(local, layer.qk_norm), layer.qk);
      Node v = linear(normalize(dense, layer.value_norm), layer.value);
      dense = residual(dense, linear(attend(qk, v), layer.output), false);
      dense = residual(dense, linear(normalize(dense, layer.post_norm), layer.update), true);
      for (auto id : layer.local)
        local = residual(local, linear(local, id), true);
    }
    return dense;
  }
  Node primal_input(const RawCoordFeatures& raw) {
    Node input = alloc(net.features_.d1_in + 1, 0);
    auto matrix = input.x.val_matrix();
    MatrixView<double> feat(matrix.data(), ne, net.features_.d1_in, matrix.cols());
    eval_input_features_primal(net.features_, raw, feat, {});
    const auto spins = net.sys_.canonical_spins();
    for (std::size_t i = 0; i < ne; ++i)
      matrix(i, net.features_.d1_in) = spins[i];
    return input;
  }
};

PsiVal LapNetWavefunction::eval_log_psi(ConstMatrixView r, core::Arena& arena) const {
  core::ArenaScope scope(arena);
  const auto ne = sys_.num_electrons();
  auto raw = construct_raw_coord_features({r.data(), ne, 3}, atoms_.matrix_view(), arena);
  Evaluation eval{*this, arena, 0, ne, nullptr, nullptr, {}};
  auto h = eval.run(eval.primal_input(raw));
  PsiVal val;
  eval_states_from_features_primal(orbitals_, envelope_, jastrow_, theta_.data(), nullptr, h.x.val_matrix(), raw, &val,
                                   arena);
  return val;
}

PsiVal LapNetWavefunction::eval_param_grad(ConstMatrixView r,
                                           double* dp,
                                           double* phase,
                                           core::Arena& arena,
                                           KfacBlockAccumulator* kfac) const {
  core::ArenaScope scope(arena);
  if (phase)
    std::fill_n(phase, num_params(), 0.);
  if (!dp && !kfac)
    return eval_log_psi(r, arena);
  if (!dp)
    dp = arena.alloc<double>(num_params());
  std::fill_n(dp, num_params(), 0.);
  const auto ne = sys_.num_electrons();
  auto raw = construct_raw_coord_features({r.data(), ne, 3}, atoms_.matrix_view(), arena);
  Evaluation eval{*this, arena, 0, ne, dp, kfac, {}};
  auto h = eval.run(eval.primal_input(raw));
  auto val = eval_state_from_features_vjp(orbitals_, envelope_, jastrow_, 0, theta_.data(), nullptr, h.x.val_matrix(),
                                          raw, h.adj, {}, dp, nullptr, kfac, arena);
  eval.backward.run_reverse();
  if (cfg_.abs_isotropic) {
    std::size_t j = 0;
    for (const auto& ch : envelope_.channels)
      for (std::size_t k = 0; k < blocks_[ch.blk_sigma].size; ++k)
        dp[ch.off_sigma + k] *= sigma_sign_[j++];
  }
  return val;
}

JetEvalResult LapNetWavefunction::eval_jet(ConstMatrixView r,
                                           double* grad,
                                           double* phase,
                                           core::Arena& arena,
                                           const double* metric) const {
  core::ArenaScope scope(arena);
  const auto ne = sys_.num_electrons(), na = sys_.num_atoms(), d = ne * 3;
  ConstMatrixView coords(r.data(), ne, 3);
  Evaluation eval{*this, arena, d, ne, nullptr, nullptr, {}};
  auto feat = eval.alloc(features_.d1_in, d);
  auto input = eval.alloc(features_.d1_in + 1, 3);
  std::vector<Jet> ae(ne), rae(ne);
  const auto spins = sys_.canonical_spins();
  for (std::size_t i = 0; i < ne; ++i) {
    ae[i] = core::jet::make_arena_jet(arena, 3, na, 3, false);
    rae[i] = core::jet::make_arena_jet(arena, 3, na, 1, false);
  }
  build_one_electron_feature_jet(features_, coords, atoms_.matrix_view(), metric, feat.x, ae.data(), rae.data(), arena);
  for (std::size_t i = 0; i < ne; ++i) {
    std::copy_n(feat.x.val_matrix().row_ptr(i), features_.d1_in, input.x.val_matrix().row_ptr(i));
    std::copy_n(feat.x.lap_matrix().row_ptr(i), features_.d1_in, input.x.lap_matrix().row_ptr(i));
    for (std::size_t xyz = 0; xyz < 3; ++xyz)
      std::copy_n(feat.x.grad_matrix(3 * i + xyz).row_ptr(i), features_.d1_in, input.x.grad_matrix(xyz).row_ptr(i));
    input.x.val_matrix()(i, features_.d1_in) = spins[i];
  }
  auto h = eval.run(input);
  JetEvalResult result;
  eval_states_from_features_jet(orbitals_, envelope_, jastrow_, theta_.data(), nullptr, h.x, ae.data(), rae.data(),
                                coords, metric, &result, grad ? MatrixView<double>(grad, 1, d) : MatrixView<double>{},
                                {}, arena);
  if (phase)
    std::fill_n(phase, d, 0.);
  return result;
}
}  // namespace ferminet::net
