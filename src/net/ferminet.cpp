#include "ferminet/net/ferminet.hpp"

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

constexpr double kInvSqrt2 = 0.70710678118654752440084436210485;

void split_spin_pairs_primal(core::ConstTensorView arr,
                             std::size_t na,
                             std::size_t nb,
                             core::MatrixView<double> par_out,
                             core::MatrixView<double> anti_out) noexcept {
  const std::size_t C = arr.dim(2);
  std::size_t rp = 0;
  for (std::size_t i = 0; i < na; ++i) {
    for (std::size_t j = 0; j < na; ++j) {
      std::memcpy(par_out.row_ptr(rp++), &arr(i, j, 0), C * sizeof(double));
    }
  }
  for (std::size_t i = na; i < na + nb; ++i) {
    for (std::size_t j = na; j < na + nb; ++j) {
      std::memcpy(par_out.row_ptr(rp++), &arr(i, j, 0), C * sizeof(double));
    }
  }

  std::size_t ra = 0;
  for (std::size_t i = 0; i < na; ++i) {
    for (std::size_t j = na; j < na + nb; ++j) {
      std::memcpy(anti_out.row_ptr(ra++), &arr(i, j, 0), C * sizeof(double));
    }
  }
  for (std::size_t i = na; i < na + nb; ++i) {
    for (std::size_t j = 0; j < na; ++j) {
      std::memcpy(anti_out.row_ptr(ra++), &arr(i, j, 0), C * sizeof(double));
    }
  }
}

void combine_spin_pairs_primal(core::ConstMatrixView par_in,
                               core::ConstMatrixView anti_in,
                               std::size_t na,
                               std::size_t nb,
                               core::TensorView<double> arr_out) noexcept {
  const std::size_t C = arr_out.dim(2);
  std::size_t rp = 0;
  for (std::size_t i = 0; i < na; ++i) {
    for (std::size_t j = 0; j < na; ++j) {
      std::memcpy(&arr_out(i, j, 0), par_in.row_ptr(rp++), C * sizeof(double));
    }
  }
  for (std::size_t i = na; i < na + nb; ++i) {
    for (std::size_t j = na; j < na + nb; ++j) {
      std::memcpy(&arr_out(i, j, 0), par_in.row_ptr(rp++), C * sizeof(double));
    }
  }

  std::size_t ra = 0;
  for (std::size_t i = 0; i < na; ++i) {
    for (std::size_t j = na; j < na + nb; ++j) {
      std::memcpy(&arr_out(i, j, 0), anti_in.row_ptr(ra++), C * sizeof(double));
    }
  }
  for (std::size_t i = na; i < na + nb; ++i) {
    for (std::size_t j = 0; j < na; ++j) {
      std::memcpy(&arr_out(i, j, 0), anti_in.row_ptr(ra++), C * sizeof(double));
    }
  }
}

void split_spin_pairs_jet(core::jet::ConstJetView arr_jet,
                          std::size_t na,
                          std::size_t nb,
                          core::jet::JetView<double> par_jet,
                          core::jet::JetView<double> anti_jet) noexcept {
  const std::size_t ne = na + nb;
  const std::size_t C = arr_jet.channels();
  const std::size_t planes = arr_jet.num_planes();
  const std::size_t n_par = na * na + nb * nb;
  const std::size_t n_anti = 2 * na * nb;
  for (std::size_t p = 0; p < planes; ++p) {
    core::ConstTensorView src(arr_jet.data() + p * ne * ne * C, {ne, ne, C});
    core::MatrixView<double> dp(par_jet.data() + p * n_par * C, n_par, C);
    core::MatrixView<double> da(anti_jet.data() + p * n_anti * C, n_anti, C);
    split_spin_pairs_primal(src, na, nb, dp, da);
  }
}

void combine_spin_pairs_jet(core::jet::ConstJetView par_jet,
                            core::jet::ConstJetView anti_jet,
                            std::size_t na,
                            std::size_t nb,
                            core::jet::JetView<double> arr_jet) noexcept {
  const std::size_t ne = na + nb;
  const std::size_t C = arr_jet.channels();
  const std::size_t planes = arr_jet.num_planes();
  const std::size_t n_par = na * na + nb * nb;
  const std::size_t n_anti = 2 * na * nb;
  for (std::size_t p = 0; p < planes; ++p) {
    core::ConstMatrixView sp(par_jet.data() + p * n_par * C, n_par, C);
    core::ConstMatrixView sa(anti_jet.data() + p * n_anti * C, n_anti, C);
    core::TensorView<double> dst(arr_jet.data() + p * ne * ne * C, {ne, ne, C});
    combine_spin_pairs_primal(sp, sa, na, nb, dst);
  }
}

void construct_symmetric_features_primal(core::ConstMatrixView h1,
                                         core::ConstTensorView h2_emb,
                                         const std::vector<std::size_t>& spin_counts,
                                         const std::vector<std::size_t>& spin_offsets,
                                         core::ConstMatrixView h_aux,
                                         core::MatrixView<double> f_out) noexcept {
  const std::size_t ne = h1.rows();
  const std::size_t d1 = h1.cols();
  const std::size_t d2 = h2_emb.dim(2);
  const std::size_t nch = spin_counts.size();
  const std::size_t daux = h_aux.empty() ? 0 : h_aux.cols();
  assert(f_out.rows() == ne && f_out.cols() == (nch + 1) * d1 + nch * d2 + daux);

  f_out.set_zero();
  for (std::size_t i = 0; i < ne; ++i) {
    std::memcpy(f_out.row_ptr(i), h1.row_ptr(i), d1 * sizeof(double));
  }

  for (std::size_t c = 0; c < nch; ++c) {
    const std::size_t r0 = spin_offsets[c];
    const std::size_t nc = spin_counts[c];
    const double inv_nc = 1.0 / static_cast<double>(nc);
    const std::size_t col0 = (1 + c) * d1;
    double* g1_row0 = f_out.row_ptr(0) + col0;
    for (std::size_t j = r0; j < r0 + nc; ++j) {
      const double* hj = h1.row_ptr(j);
      for (std::size_t m = 0; m < d1; ++m) g1_row0[m] += inv_nc * hj[m];
    }
    for (std::size_t i = 1; i < ne; ++i) {
      std::memcpy(f_out.row_ptr(i) + col0, g1_row0, d1 * sizeof(double));
    }
  }

  for (std::size_t c = 0; c < nch; ++c) {
    const std::size_t r0 = spin_offsets[c];
    const std::size_t nc = spin_counts[c];
    const double inv_nc = 1.0 / static_cast<double>(nc);
    const std::size_t col0 = (1 + nch) * d1 + c * d2;
    for (std::size_t j = r0; j < r0 + nc; ++j) {
      for (std::size_t i = 0; i < ne; ++i) {
        const double* h2_ji = &h2_emb(j, i, 0);
        double* dst = f_out.row_ptr(i) + col0;
        for (std::size_t m = 0; m < d2; ++m) dst[m] += inv_nc * h2_ji[m];
      }
    }
  }

  if (daux > 0) {
    const std::size_t col0 = (1 + nch) * d1 + nch * d2;
    for (std::size_t i = 0; i < ne; ++i) {
      std::memcpy(f_out.row_ptr(i) + col0, h_aux.row_ptr(i), daux * sizeof(double));
    }
  }
}

void construct_symmetric_features_vjp(core::ConstMatrixView df,
                                      const std::vector<std::size_t>& spin_counts,
                                      const std::vector<std::size_t>& spin_offsets,
                                      std::size_t d1,
                                      std::size_t d2,
                                      core::MatrixView<double> dh1_out,
                                      core::TensorView<double> dh2_emb_out,
                                      core::MatrixView<double> dh_aux_out) noexcept {
  const std::size_t ne = df.rows();
  const std::size_t nch = spin_counts.size();

  dh1_out.set_zero();
  dh2_emb_out.set_zero();
  if (!dh_aux_out.empty()) dh_aux_out.set_zero();

  for (std::size_t i = 0; i < ne; ++i) {
    const double* df_row = df.row_ptr(i);
    double* dh1_row = dh1_out.row_ptr(i);
    for (std::size_t m = 0; m < d1; ++m) dh1_row[m] += df_row[m];
  }

  for (std::size_t c = 0; c < nch; ++c) {
    const std::size_t r0 = spin_offsets[c];
    const std::size_t nc = spin_counts[c];
    const double inv_nc = 1.0 / static_cast<double>(nc);
    const std::size_t col_g1 = (1 + c) * d1;
    const std::size_t col_g2 = (1 + nch) * d1 + c * d2;

    for (std::size_t i = 0; i < ne; ++i) {
      const double* dg1_i = df.row_ptr(i) + col_g1;
      for (std::size_t j = r0; j < r0 + nc; ++j) {
        double* dh1_j = dh1_out.row_ptr(j);
        for (std::size_t m = 0; m < d1; ++m) dh1_j[m] += inv_nc * dg1_i[m];
      }
    }

    for (std::size_t j = r0; j < r0 + nc; ++j) {
      for (std::size_t i = 0; i < ne; ++i) {
        const double* dg2_i = df.row_ptr(i) + col_g2;
        double* dh2_ji = &dh2_emb_out(j, i, 0);
        for (std::size_t m = 0; m < d2; ++m) dh2_ji[m] += inv_nc * dg2_i[m];
      }
    }
  }

  if (!dh_aux_out.empty()) {
    const std::size_t daux = dh_aux_out.cols();
    const std::size_t col0 = (1 + nch) * d1 + nch * d2;
    for (std::size_t i = 0; i < ne; ++i) {
      std::memcpy(dh_aux_out.row_ptr(i), df.row_ptr(i) + col0, daux * sizeof(double));
    }
  }
}

class FermiNetSingleElectronState final : public SingleElectronState {
 public:
  core::Tensor<double> h1_0_base;    ///< `[N_e, d1_0]`
  core::Tensor<double> pre0_base;    ///< `[N_e, d1_out_0]`
  /// `g2_bases[l][c]` has shape `[N_e, d2_l]` (`l = 0 .. L-1`, plus `L` if `use_last_layer`).
  std::vector<std::vector<core::Tensor<double>>> g2_bases;
  std::vector<core::Tensor<double>> env_base;
  std::vector<PsiVal> denom_states;  ///< Jastrow-free base `PsiVal` per state
};

}  // namespace

FermiNetWavefunction::FermiNetWavefunction(SystemSpec sys,
                                           FermiNetConfig cfg,
                                           std::uint64_t init_seed)
    : sys_(std::move(sys)), cfg_(std::move(cfg)) {
  if (sys_.num_electrons() == 0) {
    throw std::invalid_argument("FermiNetWavefunction: System has zero electrons");
  }
  if (sys_.ndim != 3) {
    throw std::invalid_argument("FermiNetWavefunction: Only ndim == 3 is supported");
  }
  if (EnvelopeSpec::stage_for(cfg_.envelope.kind) == EnvelopeApplyStage::kPreOrbital &&
      cfg_.bias_orbitals) {
    throw std::invalid_argument("Cannot bias orbitals w/STO envelope.");
  }

  const std::size_t num_layers = cfg_.hidden_dims.size();
  const std::size_t num_convs = cfg_.use_last_layer ? (num_layers + 1) : num_layers;

  if (!cfg_.schnet_electron_electron_convolutions.empty() &&
      cfg_.schnet_electron_electron_convolutions.size() != num_convs) {
    throw std::invalid_argument("Inconsistent schnet_electron_electron_convolutions length");
  }
  const bool any_ei = (cfg_.nuclear_embedding_dim > 0) ||
                      !cfg_.electron_nuclear_aux_dims.empty() ||
                      !cfg_.schnet_electron_nuclear_convolutions.empty();
  const bool all_ei = (cfg_.nuclear_embedding_dim > 0) &&
                      !cfg_.electron_nuclear_aux_dims.empty() &&
                      !cfg_.schnet_electron_nuclear_convolutions.empty();
  if (any_ei != all_ei) {
    throw std::invalid_argument("All three electron-nuclear SchNet options must be set together");
  }
  if (all_ei) {
    if (cfg_.electron_nuclear_aux_dims.size() + 1 < num_convs) {
      throw std::invalid_argument("Too few layers in electron_nuclear_aux_dims");
    }
    if (cfg_.schnet_electron_nuclear_convolutions.size() != num_convs) {
      throw std::invalid_argument("Inconsistent schnet_electron_nuclear_convolutions length");
    }
  }

  atoms_tensor_ = sys_.atom_coords_tensor();
  charges_vec_ = sys_.atom_charges();
  feat_spec_ = FeatureLayerSpec::from_system(sys_, cfg_.feature_layer);

  const std::size_t nch = sys_.num_active_spin_channels();
  auto nfeatures = [&](std::size_t out1, std::size_t out2, std::size_t aux) {
    return (nch + 1) * out1 + nch * out2 + aux;
  };

  std::size_t dims_one_in = feat_spec_.d1_in;
  std::size_t dims_two_in = feat_spec_.d2_in;
  std::size_t dims_ei_in = (sys_.num_atoms() > 0) ? (feat_spec_.d1_in / sys_.num_atoms()) : 0;

  stream_layers_.resize(num_convs);
  for (std::size_t l = 0; l < num_layers; ++l) {
    StreamLayerRef& sl = stream_layers_[l];
    sl.has_single = true;
    sl.has_double = (l + 1 < num_layers) || cfg_.use_last_layer;
    sl.has_electron_ion = all_ei && sl.has_double;
    sl.d1_in = dims_one_in;
    sl.d2_in = dims_two_in;
    sl.dei_in = dims_ei_in;

    if (!cfg_.schnet_electron_electron_convolutions.empty()) {
      sl.schnet_ee.enabled = true;
      sl.schnet_ee.d1_in = dims_one_in;
      sl.schnet_ee.d2_in = dims_two_in;
      sl.schnet_ee.emb_dim = cfg_.schnet_electron_electron_convolutions[l];
      sl.d2_emb = sl.schnet_ee.emb_dim;
    } else {
      sl.d2_emb = dims_two_in;
    }

    if (all_ei) {
      sl.schnet_nuc.enabled = true;
      sl.schnet_nuc.ei_dim = dims_ei_in;
      sl.schnet_nuc.nuc_dim = cfg_.nuclear_embedding_dim;
      sl.schnet_nuc.emb_dim = cfg_.schnet_electron_nuclear_convolutions[l];
      sl.daux = sl.schnet_nuc.emb_dim;
    } else {
      sl.daux = 0;
    }

    sl.d1_sym_in = nfeatures(dims_one_in, sl.d2_emb, sl.daux);
    sl.d1_out = cfg_.hidden_dims[l].first;
    sl.d2_out = cfg_.hidden_dims[l].second;
    if (sl.has_electron_ion) {
      sl.dei_out = cfg_.electron_nuclear_aux_dims[l];
      dims_ei_in = sl.dei_out;
    }
    dims_one_in = sl.d1_out;
    dims_two_in = sl.d2_out;
  }

  std::size_t d_orb_in = dims_one_in;
  if (cfg_.use_last_layer) {
    StreamLayerRef& sl = stream_layers_[num_layers];
    sl.d1_in = dims_one_in;
    sl.d2_in = dims_two_in;
    sl.dei_in = dims_ei_in;
    if (!cfg_.schnet_electron_electron_convolutions.empty()) {
      sl.schnet_ee.enabled = true;
      sl.schnet_ee.d1_in = dims_one_in;
      sl.schnet_ee.d2_in = dims_two_in;
      sl.schnet_ee.emb_dim = cfg_.schnet_electron_electron_convolutions.back();
      sl.d2_emb = sl.schnet_ee.emb_dim;
    } else {
      sl.d2_emb = dims_two_in;
    }
    if (all_ei) {
      sl.schnet_nuc.enabled = true;
      sl.schnet_nuc.ei_dim = dims_ei_in;
      sl.schnet_nuc.nuc_dim = cfg_.nuclear_embedding_dim;
      sl.schnet_nuc.emb_dim = cfg_.schnet_electron_nuclear_convolutions.back();
      sl.daux = sl.schnet_nuc.emb_dim;
    }
    d_orb_in = nfeatures(dims_one_in, sl.d2_emb, sl.daux);
  }

  orb_spec_ = make_orbital_det_spec(
      sys_, d_orb_in, cfg_.determinants, cfg_.states,
      cfg_.full_det, cfg_.bias_orbitals, cfg_.complex_output);

  std::vector<std::size_t> spin_orb_dims;
  for (const auto& hm : orb_spec_.heads) spin_orb_dims.push_back(hm.m_orb);

  core::PCG64 rng(init_seed);
  std::size_t cur_offset = 0;

  env_spec_ = EnvelopeSpec::build(
      sys_, cfg_.envelope, d_orb_in, orb_spec_.active_spin_counts, spin_orb_dims,
      cur_offset, blocks_, theta_);

  jas_spec_ = JastrowSpec::build(sys_, cfg_.jastrow, cur_offset, blocks_, theta_);

  auto alloc_linear = [&](const std::string& base_name,
                          std::size_t in_d,
                          std::size_t out_d,
                          bool bias,
                          std::size_t rep_count,
                          ParamBlockType kfac_kind,
                          LinearLayerRef& ref) {
    ref.in_dim = in_d;
    ref.out_dim = out_d;
    ref.has_bias = bias;
    const std::size_t sz_b = bias ? out_d : 0;
    const std::size_t sz_w = in_d * out_d;

    if (bias) {
      ref.off_b = cur_offset;
      const std::size_t b0 = theta_.size();
      theta_.resize(b0 + sz_b);
      rng.fill_normal(theta_.data() + b0, sz_b, 0.0, 1.0);
      cur_offset += sz_b;
    }
    ref.off_w = cur_offset;
    const std::size_t w0 = theta_.size();
    theta_.resize(w0 + sz_w);
    rng.fill_normal(theta_.data() + w0, sz_w, 0.0, 1.0 / std::sqrt(static_cast<double>(in_d)));
    cur_offset += sz_w;

    ref.blk_idx = blocks_.size();
    ParamBlockMeta b;
    b.name = base_name;
    b.offset = ref.off_w;
    b.size = sz_w + sz_b;
    b.in_dim = in_d;
    b.out_dim = out_d;
    b.repeat_count = rep_count;
    b.has_bias = bias;
    b.bias_offset = ref.off_b;
    b.weight_decay = true;
    b.kfac_type = kfac_kind;
    b.shape = {in_d, out_d};
    blocks_.push_back(std::move(b));
  };

  const std::size_t ne = sys_.num_electrons();
  const std::size_t na = sys_.n_alpha();
  const std::size_t nb = sys_.n_beta();

  if (all_ei) {
    has_nuclear_emb_ = true;
    alloc_linear("layers/nuclear", 1, cfg_.nuclear_embedding_dim, true,
                 sys_.num_atoms(), ParamBlockType::RepeatedDenseKronecker, nuclear_layer_);
  }

  for (std::size_t l = 0; l < num_convs; ++l) {
    StreamLayerRef& sl = stream_layers_[l];
    const std::string pfx = "layers/streams/" + std::to_string(l) + "/";

    if (sl.has_double) {
      if (!cfg_.separate_spin_channels) {
        sl.doubles.resize(1);
        alloc_linear(pfx + "double", sl.d2_in, sl.d2_out, true,
                     ne * ne, ParamBlockType::RepeatedDenseKronecker, sl.doubles[0]);
      } else {
        sl.doubles.resize(2);
        alloc_linear(pfx + "double/0", sl.d2_in, sl.d2_out, true,
                     na * na + nb * nb, ParamBlockType::RepeatedDenseKronecker, sl.doubles[0]);
        alloc_linear(pfx + "double/1", sl.d2_in, sl.d2_out, true,
                     2 * na * nb, ParamBlockType::RepeatedDenseKronecker, sl.doubles[1]);
      }
    }

    if (sl.has_electron_ion) {
      alloc_linear(pfx + "electron_ion", sl.dei_in, sl.dei_out, true,
                   ne * sys_.num_atoms(), ParamBlockType::RepeatedDenseKronecker, sl.electron_ion);
    }

    if (sl.schnet_ee.enabled) {
      if (!cfg_.separate_spin_channels) {
        sl.schnet_ee.double_proj.resize(1);
        alloc_linear(pfx + "schnet/double/0", sl.schnet_ee.d2_in, sl.schnet_ee.emb_dim, false,
                     ne * ne, ParamBlockType::RepeatedDenseKronecker, sl.schnet_ee.double_proj[0]);
      } else {
        sl.schnet_ee.double_proj.resize(2);
        alloc_linear(pfx + "schnet/double/0", sl.schnet_ee.d2_in, sl.schnet_ee.emb_dim, false,
                     na * na + nb * nb, ParamBlockType::RepeatedDenseKronecker, sl.schnet_ee.double_proj[0]);
        alloc_linear(pfx + "schnet/double/1", sl.schnet_ee.d2_in, sl.schnet_ee.emb_dim, false,
                     2 * na * nb, ParamBlockType::RepeatedDenseKronecker, sl.schnet_ee.double_proj[1]);
      }
      alloc_linear(pfx + "schnet/single", sl.schnet_ee.d1_in, sl.schnet_ee.emb_dim, false,
                   ne, ParamBlockType::RepeatedDenseKronecker, sl.schnet_ee.single_proj);
    }

    if (sl.schnet_nuc.enabled) {
      alloc_linear(pfx + "schnet_nuclear/electron_ion_embedding",
                   sl.schnet_nuc.ei_dim, sl.schnet_nuc.emb_dim, false,
                   ne * sys_.num_atoms(), ParamBlockType::RepeatedDenseKronecker, sl.schnet_nuc.ei_proj);
      alloc_linear(pfx + "schnet_nuclear/ion_embedding",
                   sl.schnet_nuc.nuc_dim, sl.schnet_nuc.emb_dim, false,
                   sys_.num_atoms(), ParamBlockType::RepeatedDenseKronecker, sl.schnet_nuc.ion_proj);
    }

    if (sl.has_single) {
      alloc_linear(pfx + "single", sl.d1_sym_in, sl.d1_out, true,
                   ne, ParamBlockType::RepeatedDenseKronecker, sl.single);
    }
  }

  orb_spec_.append_orbital_params(cur_offset, blocks_, theta_, rng);
  assert(cur_offset == theta_.size());

  se_supported_ = cfg_.schnet_electron_electron_convolutions.empty() && !all_ei && !cfg_.hidden_dims.empty();
}

void FermiNetWavefunction::get_params(double* out) const {
  std::memcpy(out, theta_.data(), theta_.size() * sizeof(double));
}

void FermiNetWavefunction::set_params(const double* in) {
  std::memcpy(theta_.data(), in, theta_.size() * sizeof(double));
}

void FermiNetWavefunction::eval_equivariant_primal(const RawCoordFeatures& raw,
                                                   core::MatrixView<double> h_to_orb_out,
                                                   core::Arena& arena) const {
  core::ArenaScope scope(arena);
  const std::size_t ne = sys_.num_electrons();
  const std::size_t na_atoms = sys_.num_atoms();
  const std::size_t na_spin = sys_.n_alpha();
  const std::size_t nb_spin = sys_.n_beta();
  const std::size_t num_layers = cfg_.hidden_dims.size();

  core::MatrixView<double> h1 = core::make_arena_matrix<double>(arena, ne, feat_spec_.d1_in, false);
  core::TensorView<double> ee_feat = core::make_arena_tensor<double>(arena, {ne, ne, feat_spec_.d2_in}, false);
  eval_input_features_primal(feat_spec_, raw, h1, ee_feat);

  core::TensorView<double> h2_full = ee_feat;
  core::MatrixView<double> h2_par{};
  core::MatrixView<double> h2_anti{};
  if (cfg_.separate_spin_channels) {
    h2_par = core::make_arena_matrix<double>(arena, na_spin * na_spin + nb_spin * nb_spin, feat_spec_.d2_in, false);
    h2_anti = core::make_arena_matrix<double>(arena, 2 * na_spin * nb_spin, feat_spec_.d2_in, false);
    split_spin_pairs_primal(ee_feat, na_spin, nb_spin, h2_par, h2_anti);
  }

  core::MatrixView<double> nuc_emb{};
  core::MatrixView<double> h_ei{};
  if (has_nuclear_emb_) {
    nuc_emb = core::make_arena_matrix<double>(arena, na_atoms, cfg_.nuclear_embedding_dim, false);
    core::ConstMatrixView z_col(charges_vec_.data(), na_atoms, 1);
    core::ConstMatrixView W_nuc(theta_.data() + nuclear_layer_.off_w, 1, cfg_.nuclear_embedding_dim);
    core::linalg::gemm(z_col, W_nuc, nuc_emb);
    const double* b_nuc = theta_.data() + nuclear_layer_.off_b;
    for (std::size_t I = 0; I < na_atoms; ++I) {
      for (std::size_t c = 0; c < cfg_.nuclear_embedding_dim; ++c) nuc_emb(I, c) += b_nuc[c];
    }
    const std::size_t dei0 = feat_spec_.d1_in / na_atoms;
    h_ei = core::make_arena_matrix<double>(arena, ne * na_atoms, dei0, false);
    std::memcpy(h_ei.data(), h1.data(), ne * feat_spec_.d1_in * sizeof(double));
  }

  auto eval_ee_conv = [&](const StreamLayerRef& sl) -> core::TensorView<double> {
    if (sl.schnet_ee.enabled) {
      const std::size_t demb = sl.schnet_ee.emb_dim;
      core::MatrixView<double> e1 = core::make_arena_matrix<double>(arena, ne, demb, false);
      core::linalg::gemm(h1, core::ConstMatrixView(theta_.data() + sl.schnet_ee.single_proj.off_w, sl.d1_in, demb), e1);
      core::TensorView<double> e2 = core::make_arena_tensor<double>(arena, {ne, ne, demb}, false);
      if (!cfg_.separate_spin_channels) {
        core::linalg::gemm(
            h2_full.flatten_to_matrix(ne * ne, sl.d2_in),
            core::ConstMatrixView(theta_.data() + sl.schnet_ee.double_proj[0].off_w, sl.d2_in, demb),
            e2.flatten_to_matrix(ne * ne, demb));
      } else {
        core::MatrixView<double> e2p = core::make_arena_matrix<double>(arena, h2_par.rows(), demb, false);
        core::MatrixView<double> e2a = core::make_arena_matrix<double>(arena, h2_anti.rows(), demb, false);
        core::linalg::gemm(h2_par, core::ConstMatrixView(theta_.data() + sl.schnet_ee.double_proj[0].off_w, sl.d2_in, demb), e2p);
        core::linalg::gemm(h2_anti, core::ConstMatrixView(theta_.data() + sl.schnet_ee.double_proj[1].off_w, sl.d2_in, demb), e2a);
        combine_spin_pairs_primal(e2p, e2a, na_spin, nb_spin, e2);
      }
      for (std::size_t j = 0; j < ne; ++j) {
        for (std::size_t i = 0; i < ne; ++i) {
          for (std::size_t m = 0; m < demb; ++m) e2(j, i, m) *= e1(i, m);
        }
      }
      return e2;
    }
    if (cfg_.separate_spin_channels) {
      core::TensorView<double> comb = core::make_arena_tensor<double>(arena, {ne, ne, sl.d2_in}, false);
      combine_spin_pairs_primal(h2_par, h2_anti, na_spin, nb_spin, comb);
      return comb;
    }
    return h2_full;
  };

  auto eval_enuc_conv = [&](const StreamLayerRef& sl) -> core::MatrixView<double> {
    if (!sl.schnet_nuc.enabled) return core::MatrixView<double>{};
    const std::size_t demb = sl.schnet_nuc.emb_dim;
    core::MatrixView<double> ei_p = core::make_arena_matrix<double>(arena, ne * na_atoms, demb, false);
    core::MatrixView<double> ion_p = core::make_arena_matrix<double>(arena, na_atoms, demb, false);
    core::linalg::gemm(h_ei, core::ConstMatrixView(theta_.data() + sl.schnet_nuc.ei_proj.off_w, sl.dei_in, demb), ei_p);
    core::linalg::gemm(nuc_emb, core::ConstMatrixView(theta_.data() + sl.schnet_nuc.ion_proj.off_w, sl.schnet_nuc.nuc_dim, demb), ion_p);
    core::MatrixView<double> aux = core::make_arena_matrix<double>(arena, ne, demb, true);
    for (std::size_t i = 0; i < ne; ++i) {
      for (std::size_t I = 0; I < na_atoms; ++I) {
        const double* e_row = ei_p.row_ptr(i * na_atoms + I);
        const double* n_row = ion_p.row_ptr(I);
        double* a_row = aux.row_ptr(i);
        for (std::size_t m = 0; m < demb; ++m) a_row[m] += e_row[m] * n_row[m];
      }
    }
    return aux;
  };

  auto apply_tanh_res = [&](core::ConstMatrixView prev, const LinearLayerRef& lr) {
    const std::size_t rows = prev.rows();
    core::MatrixView<double> nxt = core::make_arena_matrix<double>(arena, rows, lr.out_dim, false);
    core::linalg::gemm(prev, core::ConstMatrixView(theta_.data() + lr.off_w, lr.in_dim, lr.out_dim), nxt);
    const double* b = theta_.data() + lr.off_b;
    const bool same = (prev.cols() == lr.out_dim);
    for (std::size_t r = 0; r < rows; ++r) {
      double* nr = nxt.row_ptr(r);
      const double* pr = prev.row_ptr(r);
      for (std::size_t c = 0; c < lr.out_dim; ++c) {
        const double t = std::tanh(nr[c] + b[c]);
        nr[c] = same ? ((pr[c] + t) * kInvSqrt2) : t;
      }
    }
    return nxt;
  };

  for (std::size_t l = 0; l < num_layers; ++l) {
    const StreamLayerRef& sl = stream_layers_[l];
    core::TensorView<double> h2_emb = eval_ee_conv(sl);
    core::MatrixView<double> h_aux = eval_enuc_conv(sl);
    core::MatrixView<double> f_sym = core::make_arena_matrix<double>(arena, ne, sl.d1_sym_in, false);
    construct_symmetric_features_primal(
        h1, h2_emb, orb_spec_.active_spin_counts, orb_spec_.active_spin_offsets, h_aux, f_sym);

    core::MatrixView<double> h1_next = core::make_arena_matrix<double>(arena, ne, sl.d1_out, false);
    core::linalg::gemm(f_sym, core::ConstMatrixView(theta_.data() + sl.single.off_w, sl.d1_sym_in, sl.d1_out), h1_next);
    const double* b1 = theta_.data() + sl.single.off_b;
    const bool same1 = (sl.d1_in == sl.d1_out);
    for (std::size_t i = 0; i < ne; ++i) {
      for (std::size_t c = 0; c < sl.d1_out; ++c) {
        const double t = std::tanh(h1_next(i, c) + b1[c]);
        h1_next(i, c) = same1 ? ((h1(i, c) + t) * kInvSqrt2) : t;
      }
    }
    h1 = h1_next;

    if (sl.has_double) {
      if (!cfg_.separate_spin_channels) {
        core::MatrixView<double> h2_nxt =
            apply_tanh_res(h2_full.flatten_to_matrix(ne * ne, sl.d2_in), sl.doubles[0]);
        h2_full = core::TensorView<double>(h2_nxt.data(), {ne, ne, sl.d2_out});
      } else {
        h2_par = apply_tanh_res(h2_par, sl.doubles[0]);
        h2_anti = apply_tanh_res(h2_anti, sl.doubles[1]);
      }
    }

    if (sl.has_electron_ion) {
      core::MatrixView<double> hei_nxt =
          core::make_arena_matrix<double>(arena, ne * na_atoms, sl.dei_out, false);
      core::linalg::gemm(
          h_ei,
          core::ConstMatrixView(theta_.data() + sl.electron_ion.off_w, sl.dei_in, sl.dei_out),
          hei_nxt);
      const double* bei = theta_.data() + sl.electron_ion.off_b;
      for (std::size_t r = 0; r < ne * na_atoms; ++r) {
        for (std::size_t c = 0; c < sl.dei_out; ++c) hei_nxt(r, c) += bei[c];
      }
      h_ei = hei_nxt;
    }
  }

  if (cfg_.use_last_layer) {
    const StreamLayerRef& sl = stream_layers_[num_layers];
    core::TensorView<double> h2_emb = eval_ee_conv(sl);
    core::MatrixView<double> h_aux = eval_enuc_conv(sl);
    construct_symmetric_features_primal(
        h1, h2_emb, orb_spec_.active_spin_counts, orb_spec_.active_spin_offsets, h_aux, h_to_orb_out);
  } else {
    for (std::size_t i = 0; i < ne; ++i) {
      std::memcpy(h_to_orb_out.row_ptr(i), h1.row_ptr(i), h1.cols() * sizeof(double));
    }
  }
}

void FermiNetWavefunction::eval_equivariant_jet(core::ConstMatrixView R_ne3,
                                                const double* metric_chol_LT,
                                                core::jet::JetView<double> h_to_orb_jet_out,
                                                core::jet::JetView<double>* ae_local_jets_out,
                                                core::jet::JetView<double>* rae_local_jets_out,
                                                core::Arena& arena) const {
  core::ArenaScope scope(arena);
  const std::size_t ne = sys_.num_electrons();
  const std::size_t na_atoms = sys_.num_atoms();
  const std::size_t na_spin = sys_.n_alpha();
  const std::size_t nb_spin = sys_.n_beta();
  const std::size_t D = 3 * ne;
  const std::size_t num_layers = cfg_.hidden_dims.size();
  const std::size_t nch = orb_spec_.active_spin_counts.size();

  core::jet::JetView<double> h1_jet =
      core::jet::make_arena_jet(arena, D, ne, feat_spec_.d1_in, false);
  build_one_electron_feature_jet(
      feat_spec_, R_ne3, atoms_tensor_.matrix_view(), metric_chol_LT,
      h1_jet, ae_local_jets_out, rae_local_jets_out, arena);

  const bool use_rel_5p = cfg_.schnet_electron_electron_convolutions.empty();
  const std::size_t d2_coord_dim = use_rel_5p ? 3 : D;
  const std::size_t npairs = ne * ne;

  PairRelMetricMap* pair_maps = nullptr;
  core::jet::JetView<double> h2_jet =
      core::jet::make_arena_jet(arena, d2_coord_dim, npairs, feat_spec_.d2_in, false);
  if (use_rel_5p) {
    pair_maps = arena.alloc<PairRelMetricMap>(npairs);
    for (std::size_t p = 0; p < npairs; ++p) pair_maps[p] = PairRelMetricMap{};
    build_two_electron_rel_feature_jet(feat_spec_, R_ne3, metric_chol_LT, h2_jet, pair_maps, arena);
  } else {
    build_two_electron_full_feature_jet(feat_spec_, R_ne3, metric_chol_LT, h2_jet, arena);
  }

  core::jet::JetView<double> h2_par_jet{};
  core::jet::JetView<double> h2_anti_jet{};
  if (cfg_.separate_spin_channels) {
    h2_par_jet = core::jet::make_arena_jet(
        arena, d2_coord_dim, na_spin * na_spin + nb_spin * nb_spin, feat_spec_.d2_in, false);
    h2_anti_jet = core::jet::make_arena_jet(
        arena, d2_coord_dim, 2 * na_spin * nb_spin, feat_spec_.d2_in, false);
    split_spin_pairs_jet(h2_jet, na_spin, nb_spin, h2_par_jet, h2_anti_jet);
  }

  core::MatrixView<double> nuc_emb{};
  core::jet::JetView<double> hei_jet{};
  if (has_nuclear_emb_) {
    nuc_emb = core::make_arena_matrix<double>(arena, na_atoms, cfg_.nuclear_embedding_dim, false);
    core::linalg::gemm(
        core::ConstMatrixView(charges_vec_.data(), na_atoms, 1),
        core::ConstMatrixView(theta_.data() + nuclear_layer_.off_w, 1, cfg_.nuclear_embedding_dim),
        nuc_emb);
    const double* b_nuc = theta_.data() + nuclear_layer_.off_b;
    for (std::size_t I = 0; I < na_atoms; ++I) {
      for (std::size_t c = 0; c < cfg_.nuclear_embedding_dim; ++c) nuc_emb(I, c) += b_nuc[c];
    }
    const std::size_t dei0 = feat_spec_.d1_in / na_atoms;
    hei_jet = h1_jet.reshape_tokens(ne * na_atoms, dei0);
  }

  auto build_symmetric_jet = [&](const StreamLayerRef& sl, core::jet::JetView<double> f_sym_out) {
    std::vector<core::jet::ConstJetView> parts;
    parts.reserve(1 + 2 * nch + 1);
    parts.push_back(h1_jet);

    for (std::size_t c = 0; c < nch; ++c) {
      core::jet::JetView<double> g1_1 = core::jet::make_arena_jet(arena, D, 1, sl.d1_in, false);
      core::jet::mean_tokens_jet(
          h1_jet, orb_spec_.active_spin_offsets[c],
          orb_spec_.active_spin_offsets[c] + orb_spec_.active_spin_counts[c], g1_1);
      core::jet::JetView<double> g1_tile = core::jet::make_arena_jet(arena, D, ne, sl.d1_in, false);
      for (std::size_t p = 0; p < D + 2; ++p) {
        const double* src = g1_1.data() + p * sl.d1_in;
        double* dst = g1_tile.data() + p * ne * sl.d1_in;
        for (std::size_t i = 0; i < ne; ++i) {
          std::memcpy(dst + i * sl.d1_in, src, sl.d1_in * sizeof(double));
        }
      }
      parts.push_back(g1_tile);
    }

    if (use_rel_5p) {
      core::jet::JetView<double> h2_comb_5p = h2_jet;
      if (cfg_.separate_spin_channels) {
        h2_comb_5p = core::jet::make_arena_jet(arena, 3, npairs, sl.d2_in, false);
        combine_spin_pairs_jet(h2_par_jet, h2_anti_jet, na_spin, nb_spin, h2_comb_5p);
      }
      for (std::size_t c = 0; c < nch; ++c) {
        core::jet::JetView<double> g2_c = core::jet::make_arena_jet(arena, D, ne, sl.d2_in, false);
        reduce_and_scatter_rel_h2_jet(
            h2_comb_5p, pair_maps, metric_chol_LT != nullptr, ne,
            orb_spec_.active_spin_offsets[c],
            orb_spec_.active_spin_offsets[c] + orb_spec_.active_spin_counts[c],
            g2_c);
        parts.push_back(g2_c);
      }
    } else {
      const std::size_t demb = sl.schnet_ee.emb_dim;
      core::jet::JetView<double> e1 = core::jet::make_arena_jet(arena, D, ne, demb, false);
      core::jet::linear_jet(
          h1_jet,
          core::ConstMatrixView(theta_.data() + sl.schnet_ee.single_proj.off_w, sl.d1_in, demb),
          nullptr, e1);
      core::jet::JetView<double> e2 = core::jet::make_arena_jet(arena, D, npairs, demb, false);
      if (!cfg_.separate_spin_channels) {
        core::jet::linear_jet(
            h2_jet,
            core::ConstMatrixView(theta_.data() + sl.schnet_ee.double_proj[0].off_w, sl.d2_in, demb),
            nullptr, e2);
      } else {
        core::jet::JetView<double> e2p =
            core::jet::make_arena_jet(arena, D, h2_par_jet.num_tokens(), demb, false);
        core::jet::JetView<double> e2a =
            core::jet::make_arena_jet(arena, D, h2_anti_jet.num_tokens(), demb, false);
        core::jet::linear_jet(
            h2_par_jet,
            core::ConstMatrixView(theta_.data() + sl.schnet_ee.double_proj[0].off_w, sl.d2_in, demb),
            nullptr, e2p);
        core::jet::linear_jet(
            h2_anti_jet,
            core::ConstMatrixView(theta_.data() + sl.schnet_ee.double_proj[1].off_w, sl.d2_in, demb),
            nullptr, e2a);
        combine_spin_pairs_jet(e2p, e2a, na_spin, nb_spin, e2);
      }
      core::jet::JetView<double> e1_tile = core::jet::make_arena_jet(arena, D, npairs, demb, false);
      for (std::size_t p = 0; p < D + 2; ++p) {
        const double* sp = e1.data() + p * ne * demb;
        double* dp = e1_tile.data() + p * npairs * demb;
        for (std::size_t j = 0; j < ne; ++j) {
          std::memcpy(dp + j * ne * demb, sp, ne * demb * sizeof(double));
        }
      }
      core::jet::mul_jet(e1_tile, e2, e2);

      for (std::size_t c = 0; c < nch; ++c) {
        const std::size_t r0 = orb_spec_.active_spin_offsets[c];
        const std::size_t nc = orb_spec_.active_spin_counts[c];
        const double inv_nc = 1.0 / static_cast<double>(nc);
        core::jet::JetView<double> g2_c = core::jet::make_arena_jet(arena, D, ne, demb, true);
        for (std::size_t p = 0; p < D + 2; ++p) {
          const double* sp = e2.data() + p * npairs * demb;
          double* dp = g2_c.data() + p * ne * demb;
          for (std::size_t j = r0; j < r0 + nc; ++j) {
            core::linalg::axpy(ne * demb, inv_nc, sp + j * ne * demb, dp);
          }
        }
        parts.push_back(g2_c);
      }
    }

    if (sl.schnet_nuc.enabled) {
      const std::size_t demb = sl.schnet_nuc.emb_dim;
      core::jet::JetView<double> ei_p =
          core::jet::make_arena_jet(arena, D, ne * na_atoms, demb, false);
      core::jet::linear_jet(
          hei_jet,
          core::ConstMatrixView(theta_.data() + sl.schnet_nuc.ei_proj.off_w, sl.dei_in, demb),
          nullptr, ei_p);
      core::MatrixView<double> ion_p = core::make_arena_matrix<double>(arena, na_atoms, demb, false);
      core::linalg::gemm(
          nuc_emb,
          core::ConstMatrixView(theta_.data() + sl.schnet_nuc.ion_proj.off_w, sl.schnet_nuc.nuc_dim, demb),
          ion_p);
      core::jet::JetView<double> aux_j = core::jet::make_arena_jet(arena, D, ne, demb, true);
      for (std::size_t p = 0; p < D + 2; ++p) {
        const double* sp = ei_p.data() + p * ne * na_atoms * demb;
        double* dp = aux_j.data() + p * ne * demb;
        for (std::size_t i = 0; i < ne; ++i) {
          for (std::size_t I = 0; I < na_atoms; ++I) {
            const double* er = sp + (i * na_atoms + I) * demb;
            const double* nr = ion_p.row_ptr(I);
            for (std::size_t m = 0; m < demb; ++m) dp[i * demb + m] += er[m] * nr[m];
          }
        }
      }
      parts.push_back(aux_j);
    }

    core::jet::concat_channels_jet(parts.data(), parts.size(), f_sym_out);
  };

  auto apply_double_jet = [&](core::jet::ConstJetView prev, const LinearLayerRef& lr) {
    core::jet::JetView<double> nxt =
        core::jet::make_arena_jet(arena, prev.coord_dim(), prev.num_tokens(), lr.out_dim, false);
    core::jet::linear_jet(
        prev, core::ConstMatrixView(theta_.data() + lr.off_w, lr.in_dim, lr.out_dim),
        theta_.data() + lr.off_b, nxt);
    core::jet::tanh_jet(nxt, nxt);
    if (prev.channels() == lr.out_dim) {
      core::jet::axpy_jet(1.0, prev, nxt);
      core::jet::scale_jet(kInvSqrt2, nxt);
    }
    return nxt;
  };

  for (std::size_t l = 0; l < num_layers; ++l) {
    const StreamLayerRef& sl = stream_layers_[l];
    core::jet::JetView<double> f_sym = core::jet::make_arena_jet(arena, D, ne, sl.d1_sym_in, false);
    build_symmetric_jet(sl, f_sym);

    core::jet::JetView<double> h1_next = core::jet::make_arena_jet(arena, D, ne, sl.d1_out, false);
    core::jet::linear_jet(
        f_sym, core::ConstMatrixView(theta_.data() + sl.single.off_w, sl.d1_sym_in, sl.d1_out),
        theta_.data() + sl.single.off_b, h1_next);
    core::jet::tanh_jet(h1_next, h1_next);
    if (sl.d1_in == sl.d1_out) {
      core::jet::axpy_jet(1.0, h1_jet, h1_next);
      core::jet::scale_jet(kInvSqrt2, h1_next);
    }
    h1_jet = h1_next;

    if (sl.has_double) {
      if (!cfg_.separate_spin_channels) {
        h2_jet = apply_double_jet(h2_jet, sl.doubles[0]);
      } else {
        h2_par_jet = apply_double_jet(h2_par_jet, sl.doubles[0]);
        h2_anti_jet = apply_double_jet(h2_anti_jet, sl.doubles[1]);
      }
    }

    if (sl.has_electron_ion) {
      core::jet::JetView<double> hei_nxt =
          core::jet::make_arena_jet(arena, D, ne * na_atoms, sl.dei_out, false);
      core::jet::linear_jet(
          hei_jet,
          core::ConstMatrixView(theta_.data() + sl.electron_ion.off_w, sl.dei_in, sl.dei_out),
          theta_.data() + sl.electron_ion.off_b, hei_nxt);
      hei_jet = hei_nxt;
    }
  }

  if (cfg_.use_last_layer) {
    build_symmetric_jet(stream_layers_[num_layers], h_to_orb_jet_out);
  } else {
    core::jet::copy_jet(h1_jet, h_to_orb_jet_out);
  }
}

std::vector<core::Tensor<double>> FermiNetWavefunction::eval_orbitals(core::ConstMatrixView R,
                                                                      core::Arena& arena) const {
  core::ArenaScope scope(arena);
  const std::size_t ne = sys_.num_electrons();
  assert(R.size() == 3 * ne);
  core::ConstMatrixView R_ne3(R.data(), ne, 3);
  const RawCoordFeatures raw = construct_raw_coord_features(R_ne3, atoms_tensor_.matrix_view(), arena);
  core::MatrixView<double> h_to_orb = core::make_arena_matrix<double>(arena, ne, orb_spec_.d_orb_in, false);
  eval_equivariant_primal(raw, h_to_orb, arena);
  return eval_orbital_matrices(
      orb_spec_, env_spec_, jas_spec_, theta_.data(), h_to_orb, raw, arena);
}

void FermiNetWavefunction::eval_states_log_psi(core::ConstMatrixView R,
                                               PsiVal* states_out,
                                               core::Arena& arena) const {
  core::ArenaScope scope(arena);
  const std::size_t ne = sys_.num_electrons();
  assert(R.size() == 3 * ne);
  core::ConstMatrixView R_ne3(R.data(), ne, 3);
  const RawCoordFeatures raw = construct_raw_coord_features(R_ne3, atoms_tensor_.matrix_view(), arena);
  core::MatrixView<double> h_to_orb = core::make_arena_matrix<double>(arena, ne, orb_spec_.d_orb_in, false);
  eval_equivariant_primal(raw, h_to_orb, arena);
  const double* sscale = cfg_.state_scale.empty() ? nullptr : cfg_.state_scale.data();
  eval_states_from_features_primal(
      orb_spec_, env_spec_, jas_spec_, theta_.data(), sscale, h_to_orb, raw, states_out, arena);
}

PsiVal FermiNetWavefunction::eval_log_psi(core::ConstMatrixView R, core::Arena& arena) const {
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

void FermiNetWavefunction::eval_states_jet(core::ConstMatrixView R,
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

  core::jet::JetView<double> h_to_orb_jet =
      core::jet::make_arena_jet(arena, D, ne, orb_spec_.d_orb_in, false);
  eval_equivariant_jet(
      R_ne3, metric_chol_LT, h_to_orb_jet, ae_locs.data(), rae_locs.data(), arena);

  const double* sscale = cfg_.state_scale.empty() ? nullptr : cfg_.state_scale.data();
  eval_states_from_features_jet(
      orb_spec_, env_spec_, jas_spec_, theta_.data(), sscale,
      h_to_orb_jet, ae_locs.data(), rae_locs.data(),
      R_ne3, metric_chol_LT, jets_out, grad_log_abs_s_x_d, grad_phase_s_x_d, arena);
}

JetEvalResult FermiNetWavefunction::eval_jet(core::ConstMatrixView R,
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

void FermiNetWavefunction::run_stream_vjp_impl(
    core::ConstMatrixView R,
    core::Arena& arena,
    const std::function<void(core::ConstMatrixView h_to_orb,
                             const RawCoordFeatures& raw,
                             const BackpropStreamFn& backprop_fn)>& head_fn) const {
  core::ArenaScope outer_scope(arena);
  const std::size_t ne = sys_.num_electrons();
  const std::size_t na_atoms = sys_.num_atoms();
  const std::size_t na_spin = sys_.n_alpha();
  const std::size_t nb_spin = sys_.n_beta();
  const std::size_t num_layers = cfg_.hidden_dims.size();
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

  // Forward pass with cached activations for reverse-mode VJP:
  struct LayerCache {
    core::MatrixView<double> h1_in;
    core::TensorView<double> h2_full_in;
    core::MatrixView<double> h2_par_in;
    core::MatrixView<double> h2_anti_in;
    core::MatrixView<double> h_ei_in;

    core::MatrixView<double> e1_schnet;
    core::TensorView<double> e2_schnet;
    core::MatrixView<double> ei_p_schnet;
    core::MatrixView<double> ion_p_schnet;

    core::MatrixView<double> f_sym;
    core::MatrixView<double> h1_tanh;
    core::MatrixView<double> h2_full_tanh;
    core::MatrixView<double> h2_par_tanh;
    core::MatrixView<double> h2_anti_tanh;
  };

  std::vector<LayerCache> caches(stream_layers_.size());

  core::MatrixView<double> h1 = core::make_arena_matrix<double>(arena, ne, feat_spec_.d1_in, false);
  core::TensorView<double> ee_feat = core::make_arena_tensor<double>(arena, {ne, ne, feat_spec_.d2_in}, false);
  eval_input_features_primal(feat_spec_, raw, h1, ee_feat);

  core::TensorView<double> h2_full = ee_feat;
  core::MatrixView<double> h2_par{};
  core::MatrixView<double> h2_anti{};
  if (cfg_.separate_spin_channels) {
    h2_par = core::make_arena_matrix<double>(arena, na_spin * na_spin + nb_spin * nb_spin, feat_spec_.d2_in, false);
    h2_anti = core::make_arena_matrix<double>(arena, 2 * na_spin * nb_spin, feat_spec_.d2_in, false);
    split_spin_pairs_primal(ee_feat, na_spin, nb_spin, h2_par, h2_anti);
  }

  core::MatrixView<double> nuc_emb{};
  core::MatrixView<double> h_ei{};
  if (has_nuclear_emb_) {
    nuc_emb = core::make_arena_matrix<double>(arena, na_atoms, cfg_.nuclear_embedding_dim, false);
    core::linalg::gemm(
        core::ConstMatrixView(charges_vec_.data(), na_atoms, 1),
        core::ConstMatrixView(theta_.data() + nuclear_layer_.off_w, 1, cfg_.nuclear_embedding_dim),
        nuc_emb);
    const double* b_nuc = theta_.data() + nuclear_layer_.off_b;
    for (std::size_t I = 0; I < na_atoms; ++I) {
      for (std::size_t c = 0; c < cfg_.nuclear_embedding_dim; ++c) nuc_emb(I, c) += b_nuc[c];
    }
    const std::size_t dei0 = feat_spec_.d1_in / na_atoms;
    h_ei = core::make_arena_matrix<double>(arena, ne * na_atoms, dei0, false);
    std::memcpy(h_ei.data(), h1.data(), ne * feat_spec_.d1_in * sizeof(double));
  }

  auto forward_convs = [&](std::size_t l, LayerCache& lc, core::MatrixView<double> f_sym_out) {
    const StreamLayerRef& sl = stream_layers_[l];
    lc.h1_in = h1;
    lc.h2_full_in = h2_full;
    lc.h2_par_in = h2_par;
    lc.h2_anti_in = h2_anti;
    lc.h_ei_in = h_ei;

    core::TensorView<double> h2_emb;
    if (sl.schnet_ee.enabled) {
      const std::size_t demb = sl.schnet_ee.emb_dim;
      lc.e1_schnet = core::make_arena_matrix<double>(arena, ne, demb, false);
      core::linalg::gemm(h1, core::ConstMatrixView(theta_.data() + sl.schnet_ee.single_proj.off_w, sl.d1_in, demb), lc.e1_schnet);
      lc.e2_schnet = core::make_arena_tensor<double>(arena, {ne, ne, demb}, false);
      if (!cfg_.separate_spin_channels) {
        core::linalg::gemm(
            h2_full.flatten_to_matrix(ne * ne, sl.d2_in),
            core::ConstMatrixView(theta_.data() + sl.schnet_ee.double_proj[0].off_w, sl.d2_in, demb),
            lc.e2_schnet.flatten_to_matrix(ne * ne, demb));
      } else {
        core::MatrixView<double> e2p = core::make_arena_matrix<double>(arena, h2_par.rows(), demb, false);
        core::MatrixView<double> e2a = core::make_arena_matrix<double>(arena, h2_anti.rows(), demb, false);
        core::linalg::gemm(h2_par, core::ConstMatrixView(theta_.data() + sl.schnet_ee.double_proj[0].off_w, sl.d2_in, demb), e2p);
        core::linalg::gemm(h2_anti, core::ConstMatrixView(theta_.data() + sl.schnet_ee.double_proj[1].off_w, sl.d2_in, demb), e2a);
        combine_spin_pairs_primal(e2p, e2a, na_spin, nb_spin, lc.e2_schnet);
      }
      h2_emb = core::make_arena_tensor<double>(arena, {ne, ne, demb}, false);
      for (std::size_t j = 0; j < ne; ++j) {
        for (std::size_t i = 0; i < ne; ++i) {
          for (std::size_t m = 0; m < demb; ++m) {
            h2_emb(j, i, m) = lc.e1_schnet(i, m) * lc.e2_schnet(j, i, m);
          }
        }
      }
    } else if (cfg_.separate_spin_channels) {
      h2_emb = core::make_arena_tensor<double>(arena, {ne, ne, sl.d2_in}, false);
      combine_spin_pairs_primal(h2_par, h2_anti, na_spin, nb_spin, h2_emb);
    } else {
      h2_emb = h2_full;
    }

    core::MatrixView<double> h_aux{};
    if (sl.schnet_nuc.enabled) {
      const std::size_t demb = sl.schnet_nuc.emb_dim;
      lc.ei_p_schnet = core::make_arena_matrix<double>(arena, ne * na_atoms, demb, false);
      lc.ion_p_schnet = core::make_arena_matrix<double>(arena, na_atoms, demb, false);
      core::linalg::gemm(h_ei, core::ConstMatrixView(theta_.data() + sl.schnet_nuc.ei_proj.off_w, sl.dei_in, demb), lc.ei_p_schnet);
      core::linalg::gemm(nuc_emb, core::ConstMatrixView(theta_.data() + sl.schnet_nuc.ion_proj.off_w, sl.schnet_nuc.nuc_dim, demb), lc.ion_p_schnet);
      h_aux = core::make_arena_matrix<double>(arena, ne, demb, true);
      for (std::size_t i = 0; i < ne; ++i) {
        for (std::size_t I = 0; I < na_atoms; ++I) {
          for (std::size_t m = 0; m < demb; ++m) {
            h_aux(i, m) += lc.ei_p_schnet(i * na_atoms + I, m) * lc.ion_p_schnet(I, m);
          }
        }
      }
    }

    construct_symmetric_features_primal(
        h1, h2_emb, orb_spec_.active_spin_counts, orb_spec_.active_spin_offsets, h_aux, f_sym_out);
  };

  for (std::size_t l = 0; l < num_layers; ++l) {
    const StreamLayerRef& sl = stream_layers_[l];
    LayerCache& lc = caches[l];
    lc.f_sym = core::make_arena_matrix<double>(arena, ne, sl.d1_sym_in, false);
    forward_convs(l, lc, lc.f_sym);

    lc.h1_tanh = core::make_arena_matrix<double>(arena, ne, sl.d1_out, false);
    core::linalg::gemm(lc.f_sym, core::ConstMatrixView(theta_.data() + sl.single.off_w, sl.d1_sym_in, sl.d1_out), lc.h1_tanh);
    const double* b1 = theta_.data() + sl.single.off_b;
    core::MatrixView<double> h1_next = core::make_arena_matrix<double>(arena, ne, sl.d1_out, false);
    for (std::size_t i = 0; i < ne; ++i) {
      for (std::size_t c = 0; c < sl.d1_out; ++c) {
        const double t = std::tanh(lc.h1_tanh(i, c) + b1[c]);
        lc.h1_tanh(i, c) = t;
        h1_next(i, c) = (sl.d1_in == sl.d1_out) ? ((h1(i, c) + t) * kInvSqrt2) : t;
      }
    }
    h1 = h1_next;

    if (sl.has_double) {
      auto fwd_d = [&](core::ConstMatrixView prev, const LinearLayerRef& lr, core::MatrixView<double>& tanh_cache) {
        const std::size_t rows = prev.rows();
        tanh_cache = core::make_arena_matrix<double>(arena, rows, lr.out_dim, false);
        core::linalg::gemm(prev, core::ConstMatrixView(theta_.data() + lr.off_w, lr.in_dim, lr.out_dim), tanh_cache);
        const double* b = theta_.data() + lr.off_b;
        core::MatrixView<double> nxt = core::make_arena_matrix<double>(arena, rows, lr.out_dim, false);
        const bool same = (prev.cols() == lr.out_dim);
        for (std::size_t r = 0; r < rows; ++r) {
          for (std::size_t c = 0; c < lr.out_dim; ++c) {
            const double t = std::tanh(tanh_cache(r, c) + b[c]);
            tanh_cache(r, c) = t;
            nxt(r, c) = same ? ((prev(r, c) + t) * kInvSqrt2) : t;
          }
        }
        return nxt;
      };

      if (!cfg_.separate_spin_channels) {
        core::MatrixView<double> nxt =
            fwd_d(h2_full.flatten_to_matrix(ne * ne, sl.d2_in), sl.doubles[0], lc.h2_full_tanh);
        h2_full = core::TensorView<double>(nxt.data(), {ne, ne, sl.d2_out});
      } else {
        h2_par = fwd_d(h2_par, sl.doubles[0], lc.h2_par_tanh);
        h2_anti = fwd_d(h2_anti, sl.doubles[1], lc.h2_anti_tanh);
      }
    }

    if (sl.has_electron_ion) {
      core::MatrixView<double> hei_nxt =
          core::make_arena_matrix<double>(arena, ne * na_atoms, sl.dei_out, false);
      core::linalg::gemm(
          h_ei, core::ConstMatrixView(theta_.data() + sl.electron_ion.off_w, sl.dei_in, sl.dei_out), hei_nxt);
      const double* bei = theta_.data() + sl.electron_ion.off_b;
      for (std::size_t r = 0; r < ne * na_atoms; ++r) {
        for (std::size_t c = 0; c < sl.dei_out; ++c) hei_nxt(r, c) += bei[c];
      }
      h_ei = hei_nxt;
    }
  }

  core::MatrixView<double> h_to_orb = core::make_arena_matrix<double>(arena, ne, orb_spec_.d_orb_in, false);
  if (cfg_.use_last_layer) {
    forward_convs(num_layers, caches[num_layers], h_to_orb);
  } else {
    std::memcpy(h_to_orb.data(), h1.data(), ne * orb_spec_.d_orb_in * sizeof(double));
  }

  const BackpropStreamFn backprop_fn = [&](core::ConstMatrixView dh_orb_re,
                                           core::ConstMatrixView dh_orb_im,
                                           bool cplx,
                                           double* dp_re,
                                           double* dp_im,
                                           KfacBlockAccumulator* kfac_s) {
    core::ArenaScope bwd_scope(arena);
    auto run_linear_re_im_vjp = [&](const LinearLayerRef& lr,
                                    core::ConstMatrixView X,
                                    core::ConstMatrixView dY_re,
                                    core::ConstMatrixView dY_im,
                                    core::MatrixView<double> dX_re,
                                    core::MatrixView<double> dX_im,
                                    bool accum_dx) {
      core::ConstMatrixView W(theta_.data() + lr.off_w, lr.in_dim, lr.out_dim);
      core::MatrixView<double> dW_r =
          (dp_re != nullptr) ? core::MatrixView<double>(dp_re + lr.off_w, lr.in_dim, lr.out_dim)
                             : core::MatrixView<double>{};
      double* db_r = (lr.has_bias && dp_re != nullptr) ? (dp_re + lr.off_b) : nullptr;
      core::vjp::linear_vjp(X, W, dY_re, dX_re, dW_r, db_r, true, accum_dx);
      if (cplx) {
        core::MatrixView<double> dW_i =
            (dp_im != nullptr) ? core::MatrixView<double>(dp_im + lr.off_w, lr.in_dim, lr.out_dim)
                               : core::MatrixView<double>{};
        double* db_i = (lr.has_bias && dp_im != nullptr) ? (dp_im + lr.off_b) : nullptr;
        core::vjp::linear_vjp(X, W, dY_im, dX_im, dW_i, db_i, true, accum_dx);
      }
      if (kfac_s != nullptr) {
        kfac_s->accumulate_dense(lr.blk_idx, X, lr.has_bias, dY_re, dY_im);
      }
    };

    core::MatrixView<double> dh1_re, dh1_im;
    core::TensorView<double> dh2_full_re, dh2_full_im;
    core::MatrixView<double> dh2_par_re, dh2_par_im;
    core::MatrixView<double> dh2_anti_re, dh2_anti_im;
    core::MatrixView<double> dhei_re, dhei_im;
    core::MatrixView<double> dnuc_re, dnuc_im;
    if (has_nuclear_emb_) {
      dnuc_re = core::make_arena_matrix<double>(arena, na_atoms, cfg_.nuclear_embedding_dim, true);
      if (cplx) dnuc_im = core::make_arena_matrix<double>(arena, na_atoms, cfg_.nuclear_embedding_dim, true);
    }

    auto backward_convs = [&](std::size_t l,
                              core::ConstMatrixView df_re,
                              core::ConstMatrixView df_im,
                              core::MatrixView<double>& dh1_acc_re,
                              core::MatrixView<double>& dh1_acc_im,
                              core::TensorView<double>& dh2_acc_re,
                              core::TensorView<double>& dh2_acc_im,
                              core::MatrixView<double>& dh2p_acc_re,
                              core::MatrixView<double>& dh2p_acc_im,
                              core::MatrixView<double>& dh2a_acc_re,
                              core::MatrixView<double>& dh2a_acc_im,
                              core::MatrixView<double>& dhei_acc_re,
                              core::MatrixView<double>& dhei_acc_im) {
      const StreamLayerRef& sl = stream_layers_[l];
      const LayerCache& lc = caches[l];

      core::MatrixView<double> dh1_sym_r = core::make_arena_matrix<double>(arena, ne, sl.d1_in, true);
      core::TensorView<double> dh2_emb_r = core::make_arena_tensor<double>(arena, {ne, ne, sl.d2_emb}, true);
      core::MatrixView<double> dh_aux_r =
          (sl.daux > 0) ? core::make_arena_matrix<double>(arena, ne, sl.daux, true)
                        : core::MatrixView<double>{};
      construct_symmetric_features_vjp(
          df_re, orb_spec_.active_spin_counts, orb_spec_.active_spin_offsets,
          sl.d1_in, sl.d2_emb, dh1_sym_r, dh2_emb_r, dh_aux_r);

      core::MatrixView<double> dh1_sym_i{};
      core::TensorView<double> dh2_emb_i{};
      core::MatrixView<double> dh_aux_i{};
      if (cplx) {
        dh1_sym_i = core::make_arena_matrix<double>(arena, ne, sl.d1_in, true);
        dh2_emb_i = core::make_arena_tensor<double>(arena, {ne, ne, sl.d2_emb}, true);
        if (sl.daux > 0) dh_aux_i = core::make_arena_matrix<double>(arena, ne, sl.daux, true);
        construct_symmetric_features_vjp(
            df_im, orb_spec_.active_spin_counts, orb_spec_.active_spin_offsets,
            sl.d1_in, sl.d2_emb, dh1_sym_i, dh2_emb_i, dh_aux_i);
      }

      core::linalg::axpy(ne * sl.d1_in, 1.0, dh1_sym_r.data(), dh1_acc_re.data());
      if (cplx) core::linalg::axpy(ne * sl.d1_in, 1.0, dh1_sym_i.data(), dh1_acc_im.data());

      // Backprop `schnet_nuc`:
      if (sl.schnet_nuc.enabled) {
        const std::size_t demb = sl.schnet_nuc.emb_dim;
        core::MatrixView<double> dei_p_r = core::make_arena_matrix<double>(arena, ne * na_atoms, demb, true);
        core::MatrixView<double> dion_p_r = core::make_arena_matrix<double>(arena, na_atoms, demb, true);
        core::MatrixView<double> dei_p_i =
            cplx ? core::make_arena_matrix<double>(arena, ne * na_atoms, demb, true) : core::MatrixView<double>{};
        core::MatrixView<double> dion_p_i =
            cplx ? core::make_arena_matrix<double>(arena, na_atoms, demb, true) : core::MatrixView<double>{};

        for (std::size_t i = 0; i < ne; ++i) {
          for (std::size_t I = 0; I < na_atoms; ++I) {
            for (std::size_t m = 0; m < demb; ++m) {
              dei_p_r(i * na_atoms + I, m) += dh_aux_r(i, m) * lc.ion_p_schnet(I, m);
              dion_p_r(I, m) += dh_aux_r(i, m) * lc.ei_p_schnet(i * na_atoms + I, m);
              if (cplx) {
                dei_p_i(i * na_atoms + I, m) += dh_aux_i(i, m) * lc.ion_p_schnet(I, m);
                dion_p_i(I, m) += dh_aux_i(i, m) * lc.ei_p_schnet(i * na_atoms + I, m);
              }
            }
          }
        }
        run_linear_re_im_vjp(sl.schnet_nuc.ei_proj, lc.h_ei_in, dei_p_r, dei_p_i, dhei_acc_re, dhei_acc_im, true);
        run_linear_re_im_vjp(sl.schnet_nuc.ion_proj, nuc_emb, dion_p_r, dion_p_i, dnuc_re, dnuc_im, true);
      }

      // Backprop `schnet_ee` or direct `h2`:
      if (sl.schnet_ee.enabled) {
        const std::size_t demb = sl.schnet_ee.emb_dim;
        core::MatrixView<double> de1_r = core::make_arena_matrix<double>(arena, ne, demb, true);
        core::TensorView<double> de2_r = core::make_arena_tensor<double>(arena, {ne, ne, demb}, true);
        core::MatrixView<double> de1_i =
            cplx ? core::make_arena_matrix<double>(arena, ne, demb, true) : core::MatrixView<double>{};
        core::TensorView<double> de2_i =
            cplx ? core::make_arena_tensor<double>(arena, {ne, ne, demb}, true) : core::TensorView<double>{};

        for (std::size_t j = 0; j < ne; ++j) {
          for (std::size_t i = 0; i < ne; ++i) {
            for (std::size_t m = 0; m < demb; ++m) {
              de1_r(i, m) += dh2_emb_r(j, i, m) * lc.e2_schnet(j, i, m);
              de2_r(j, i, m) = dh2_emb_r(j, i, m) * lc.e1_schnet(i, m);
              if (cplx) {
                de1_i(i, m) += dh2_emb_i(j, i, m) * lc.e2_schnet(j, i, m);
                de2_i(j, i, m) = dh2_emb_i(j, i, m) * lc.e1_schnet(i, m);
              }
            }
          }
        }
        run_linear_re_im_vjp(sl.schnet_ee.single_proj, lc.h1_in, de1_r, de1_i, dh1_acc_re, dh1_acc_im, true);
        if (!cfg_.separate_spin_channels) {
          run_linear_re_im_vjp(
              sl.schnet_ee.double_proj[0],
              lc.h2_full_in.flatten_to_matrix(ne * ne, sl.d2_in),
              de2_r.flatten_to_matrix(ne * ne, demb),
              cplx ? de2_i.flatten_to_matrix(ne * ne, demb) : core::ConstMatrixView{},
              dh2_acc_re.flatten_to_matrix(ne * ne, sl.d2_in),
              cplx ? dh2_acc_im.flatten_to_matrix(ne * ne, sl.d2_in) : core::MatrixView<double>{},
              true);
        } else {
          core::MatrixView<double> de2p_r = core::make_arena_matrix<double>(arena, lc.h2_par_in.rows(), demb, false);
          core::MatrixView<double> de2a_r = core::make_arena_matrix<double>(arena, lc.h2_anti_in.rows(), demb, false);
          split_spin_pairs_primal(de2_r, na_spin, nb_spin, de2p_r, de2a_r);
          core::MatrixView<double> de2p_i{}, de2a_i{};
          if (cplx) {
            de2p_i = core::make_arena_matrix<double>(arena, lc.h2_par_in.rows(), demb, false);
            de2a_i = core::make_arena_matrix<double>(arena, lc.h2_anti_in.rows(), demb, false);
            split_spin_pairs_primal(de2_i, na_spin, nb_spin, de2p_i, de2a_i);
          }
          run_linear_re_im_vjp(sl.schnet_ee.double_proj[0], lc.h2_par_in, de2p_r, de2p_i, dh2p_acc_re, dh2p_acc_im, true);
          run_linear_re_im_vjp(sl.schnet_ee.double_proj[1], lc.h2_anti_in, de2a_r, de2a_i, dh2a_acc_re, dh2a_acc_im, true);
        }
      } else if (!cfg_.separate_spin_channels) {
        core::linalg::axpy(ne * ne * sl.d2_in, 1.0, dh2_emb_r.data(), dh2_acc_re.data());
        if (cplx) core::linalg::axpy(ne * ne * sl.d2_in, 1.0, dh2_emb_i.data(), dh2_acc_im.data());
      } else {
        core::MatrixView<double> dp_tmp_r = core::make_arena_matrix<double>(arena, dh2p_acc_re.rows(), sl.d2_in, false);
        core::MatrixView<double> da_tmp_r = core::make_arena_matrix<double>(arena, dh2a_acc_re.rows(), sl.d2_in, false);
        split_spin_pairs_primal(dh2_emb_r, na_spin, nb_spin, dp_tmp_r, da_tmp_r);
        core::linalg::axpy(dp_tmp_r.size(), 1.0, dp_tmp_r.data(), dh2p_acc_re.data());
        core::linalg::axpy(da_tmp_r.size(), 1.0, da_tmp_r.data(), dh2a_acc_re.data());
        if (cplx) {
          core::MatrixView<double> dp_tmp_i = core::make_arena_matrix<double>(arena, dh2p_acc_im.rows(), sl.d2_in, false);
          core::MatrixView<double> da_tmp_i = core::make_arena_matrix<double>(arena, dh2a_acc_im.rows(), sl.d2_in, false);
          split_spin_pairs_primal(dh2_emb_i, na_spin, nb_spin, dp_tmp_i, da_tmp_i);
          core::linalg::axpy(dp_tmp_i.size(), 1.0, dp_tmp_i.data(), dh2p_acc_im.data());
          core::linalg::axpy(da_tmp_i.size(), 1.0, da_tmp_i.data(), dh2a_acc_im.data());
        }
      }
    };

    const std::size_t d1_final = cfg_.hidden_dims.back().first;
    const std::size_t d2_final =
        cfg_.use_last_layer ? cfg_.hidden_dims.back().second
                            : ((num_layers >= 2) ? cfg_.hidden_dims[num_layers - 2].second : feat_spec_.d2_in);
    const std::size_t dei_final =
        has_nuclear_emb_ ? stream_layers_[cfg_.use_last_layer ? num_layers : (num_layers - 1)].dei_in : 0;

    dh1_re = core::make_arena_matrix<double>(arena, ne, d1_final, true);
    if (cplx) dh1_im = core::make_arena_matrix<double>(arena, ne, d1_final, true);

    if (!cfg_.separate_spin_channels) {
      dh2_full_re = core::make_arena_tensor<double>(arena, {ne, ne, d2_final}, true);
      if (cplx) dh2_full_im = core::make_arena_tensor<double>(arena, {ne, ne, d2_final}, true);
    } else {
      dh2_par_re = core::make_arena_matrix<double>(arena, na_spin * na_spin + nb_spin * nb_spin, d2_final, true);
      dh2_anti_re = core::make_arena_matrix<double>(arena, 2 * na_spin * nb_spin, d2_final, true);
      if (cplx) {
        dh2_par_im = core::make_arena_matrix<double>(arena, na_spin * na_spin + nb_spin * nb_spin, d2_final, true);
        dh2_anti_im = core::make_arena_matrix<double>(arena, 2 * na_spin * nb_spin, d2_final, true);
      }
    }
    if (has_nuclear_emb_ && dei_final > 0) {
      dhei_re = core::make_arena_matrix<double>(arena, ne * na_atoms, dei_final, true);
      if (cplx) dhei_im = core::make_arena_matrix<double>(arena, ne * na_atoms, dei_final, true);
    }

    if (cfg_.use_last_layer) {
      backward_convs(
          num_layers, dh_orb_re, dh_orb_im,
          dh1_re, dh1_im, dh2_full_re, dh2_full_im,
          dh2_par_re, dh2_par_im, dh2_anti_re, dh2_anti_im,
          dhei_re, dhei_im);
    } else {
      std::memcpy(dh1_re.data(), dh_orb_re.data(), ne * d1_final * sizeof(double));
      if (cplx) std::memcpy(dh1_im.data(), dh_orb_im.data(), ne * d1_final * sizeof(double));
    }

    // Reverse loop over `l = num_layers - 1 .. 0`:
    for (std::size_t ll = num_layers; ll > 0; --ll) {
      const std::size_t l = ll - 1;
      const StreamLayerRef& sl = stream_layers_[l];
      const LayerCache& lc = caches[l];

      core::MatrixView<double> dh1_prev_r = core::make_arena_matrix<double>(arena, ne, sl.d1_in, true);
      core::MatrixView<double> dh1_prev_i =
          cplx ? core::make_arena_matrix<double>(arena, ne, sl.d1_in, true) : core::MatrixView<double>{};

      // 1. Electron-ion stream backward:
      core::MatrixView<double> dhei_prev_r{}, dhei_prev_i{};
      if (has_nuclear_emb_) {
        dhei_prev_r = core::make_arena_matrix<double>(arena, ne * na_atoms, sl.dei_in, true);
        if (cplx) dhei_prev_i = core::make_arena_matrix<double>(arena, ne * na_atoms, sl.dei_in, true);
        if (sl.has_electron_ion) {
          run_linear_re_im_vjp(sl.electron_ion, lc.h_ei_in, dhei_re, dhei_im, dhei_prev_r, dhei_prev_i, false);
        } else {
          std::memcpy(dhei_prev_r.data(), dhei_re.data(), dhei_re.size() * sizeof(double));
          if (cplx) std::memcpy(dhei_prev_i.data(), dhei_im.data(), dhei_im.size() * sizeof(double));
        }
      }

      // 2. Double-electron stream backward:
      core::TensorView<double> dh2_prev_r{}, dh2_prev_i{};
      core::MatrixView<double> dh2p_prev_r{}, dh2p_prev_i{}, dh2a_prev_r{}, dh2a_prev_i{};

      auto bwd_tanh_res = [&](const LinearLayerRef& lr,
                              core::ConstMatrixView prev,
                              core::ConstMatrixView tanh_out,
                              core::ConstMatrixView dout_r,
                              core::ConstMatrixView dout_i,
                              core::MatrixView<double> dprev_r,
                              core::MatrixView<double> dprev_i) {
        const std::size_t rows = prev.rows();
        const bool same = (prev.cols() == lr.out_dim);
        core::MatrixView<double> dt_r = core::make_arena_matrix<double>(arena, rows, lr.out_dim, false);
        core::MatrixView<double> dpre_r = core::make_arena_matrix<double>(arena, rows, lr.out_dim, false);
        for (std::size_t idx = 0; idx < rows * lr.out_dim; ++idx) {
          dt_r.data()[idx] = same ? (dout_r.data()[idx] * kInvSqrt2) : dout_r.data()[idx];
          if (same) dprev_r.data()[idx] = dout_r.data()[idx] * kInvSqrt2;
        }
        core::vjp::tanh_vjp_from_output(tanh_out.data(), dt_r.data(), dpre_r.data(), rows * lr.out_dim, false);

        core::MatrixView<double> dpre_i{};
        if (cplx) {
          core::MatrixView<double> dt_i = core::make_arena_matrix<double>(arena, rows, lr.out_dim, false);
          dpre_i = core::make_arena_matrix<double>(arena, rows, lr.out_dim, false);
          for (std::size_t idx = 0; idx < rows * lr.out_dim; ++idx) {
            dt_i.data()[idx] = same ? (dout_i.data()[idx] * kInvSqrt2) : dout_i.data()[idx];
            if (same) dprev_i.data()[idx] = dout_i.data()[idx] * kInvSqrt2;
          }
          core::vjp::tanh_vjp_from_output(tanh_out.data(), dt_i.data(), dpre_i.data(), rows * lr.out_dim, false);
        }
        run_linear_re_im_vjp(lr, prev, dpre_r, dpre_i, dprev_r, dprev_i, same);
      };

      if (!cfg_.separate_spin_channels) {
        dh2_prev_r = core::make_arena_tensor<double>(arena, {ne, ne, sl.d2_in}, true);
        if (cplx) dh2_prev_i = core::make_arena_tensor<double>(arena, {ne, ne, sl.d2_in}, true);
        if (sl.has_double) {
          bwd_tanh_res(
              sl.doubles[0],
              lc.h2_full_in.flatten_to_matrix(ne * ne, sl.d2_in),
              lc.h2_full_tanh,
              dh2_full_re.flatten_to_matrix(ne * ne, sl.d2_out),
              cplx ? dh2_full_im.flatten_to_matrix(ne * ne, sl.d2_out) : core::ConstMatrixView{},
              dh2_prev_r.flatten_to_matrix(ne * ne, sl.d2_in),
              cplx ? dh2_prev_i.flatten_to_matrix(ne * ne, sl.d2_in) : core::MatrixView<double>{});
        }
      } else {
        dh2p_prev_r = core::make_arena_matrix<double>(arena, lc.h2_par_in.rows(), sl.d2_in, true);
        dh2a_prev_r = core::make_arena_matrix<double>(arena, lc.h2_anti_in.rows(), sl.d2_in, true);
        if (cplx) {
          dh2p_prev_i = core::make_arena_matrix<double>(arena, lc.h2_par_in.rows(), sl.d2_in, true);
          dh2a_prev_i = core::make_arena_matrix<double>(arena, lc.h2_anti_in.rows(), sl.d2_in, true);
        }
        if (sl.has_double) {
          bwd_tanh_res(sl.doubles[0], lc.h2_par_in, lc.h2_par_tanh, dh2_par_re, dh2_par_im, dh2p_prev_r, dh2p_prev_i);
          bwd_tanh_res(sl.doubles[1], lc.h2_anti_in, lc.h2_anti_tanh, dh2_anti_re, dh2_anti_im, dh2a_prev_r, dh2a_prev_i);
        }
      }

      // 3. Single-electron stream backward:
      const bool same1 = (sl.d1_in == sl.d1_out);
      core::MatrixView<double> dt1_r = core::make_arena_matrix<double>(arena, ne, sl.d1_out, false);
      core::MatrixView<double> dpre1_r = core::make_arena_matrix<double>(arena, ne, sl.d1_out, false);
      for (std::size_t idx = 0; idx < ne * sl.d1_out; ++idx) {
        dt1_r.data()[idx] = same1 ? (dh1_re.data()[idx] * kInvSqrt2) : dh1_re.data()[idx];
        if (same1) dh1_prev_r.data()[idx] = dh1_re.data()[idx] * kInvSqrt2;
      }
      core::vjp::tanh_vjp_from_output(lc.h1_tanh.data(), dt1_r.data(), dpre1_r.data(), ne * sl.d1_out, false);

      core::MatrixView<double> dpre1_i{};
      if (cplx) {
        core::MatrixView<double> dt1_i = core::make_arena_matrix<double>(arena, ne, sl.d1_out, false);
        dpre1_i = core::make_arena_matrix<double>(arena, ne, sl.d1_out, false);
        for (std::size_t idx = 0; idx < ne * sl.d1_out; ++idx) {
          dt1_i.data()[idx] = same1 ? (dh1_im.data()[idx] * kInvSqrt2) : dh1_im.data()[idx];
          if (same1) dh1_prev_i.data()[idx] = dh1_im.data()[idx] * kInvSqrt2;
        }
        core::vjp::tanh_vjp_from_output(lc.h1_tanh.data(), dt1_i.data(), dpre1_i.data(), ne * sl.d1_out, false);
      }

      core::MatrixView<double> df_sym_r = core::make_arena_matrix<double>(arena, ne, sl.d1_sym_in, false);
      core::MatrixView<double> df_sym_i =
          cplx ? core::make_arena_matrix<double>(arena, ne, sl.d1_sym_in, false) : core::MatrixView<double>{};
      run_linear_re_im_vjp(sl.single, lc.f_sym, dpre1_r, dpre1_i, df_sym_r, df_sym_i, false);

      // 4. Symmetric features + SchNet convs backward:
      backward_convs(
          l, df_sym_r, df_sym_i,
          dh1_prev_r, dh1_prev_i, dh2_prev_r, dh2_prev_i,
          dh2p_prev_r, dh2p_prev_i, dh2a_prev_r, dh2a_prev_i,
          dhei_prev_r, dhei_prev_i);

      dh1_re = dh1_prev_r;
      dh1_im = dh1_prev_i;
      dh2_full_re = dh2_prev_r;
      dh2_full_im = dh2_prev_i;
      dh2_par_re = dh2p_prev_r;
      dh2_par_im = dh2p_prev_i;
      dh2_anti_re = dh2a_prev_r;
      dh2_anti_im = dh2a_prev_i;
      dhei_re = dhei_prev_r;
      dhei_im = dhei_prev_i;
    }

    if (has_nuclear_emb_) {
      core::ConstMatrixView z_col(charges_vec_.data(), na_atoms, 1);
      core::MatrixView<double> dz_unused{};
      run_linear_re_im_vjp(nuclear_layer_, z_col, dnuc_re, dnuc_im, dz_unused, dz_unused, false);
    }
  };

  head_fn(h_to_orb, raw, backprop_fn);
}

void FermiNetWavefunction::eval_states_param_grad(core::ConstMatrixView R,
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

  run_stream_vjp_impl(R, arena, [&](core::ConstMatrixView h_to_orb,
                                    const RawCoordFeatures& raw,
                                    const BackpropStreamFn& backprop_fn) {
    for (std::size_t s = 0; s < orb_spec_.num_states; ++s) {
      core::ArenaScope state_scope(arena);
      double* dp_re = dtheta_log_abs_s_x_p.empty() ? nullptr : dtheta_log_abs_s_x_p.row_ptr(s);
      double* dp_im = dtheta_phase_s_x_p.empty() ? nullptr : dtheta_phase_s_x_p.row_ptr(s);
      KfacBlockAccumulator* kfac_s = (s == 0) ? kfac_acc : nullptr;

      core::MatrixView<double> dh_orb_re =
          core::make_arena_matrix<double>(arena, ne, orb_spec_.d_orb_in, true);
      core::MatrixView<double> dh_orb_im =
          cplx ? core::make_arena_matrix<double>(arena, ne, orb_spec_.d_orb_in, true)
               : core::MatrixView<double>{};

      states_out[s] = eval_state_from_features_vjp(
          orb_spec_, env_spec_, jas_spec_, s, theta_.data(), sscale,
          h_to_orb, raw, dh_orb_re, dh_orb_im, dp_re, dp_im, kfac_s, arena);
      backprop_fn(dh_orb_re, dh_orb_im, cplx, dp_re, dp_im, kfac_s);
    }
  });
}

void FermiNetWavefunction::eval_orbitals_vjp(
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
  run_stream_vjp_impl(R, arena, [&](core::ConstMatrixView h_to_orb,
                                    const RawCoordFeatures& raw,
                                    const BackpropStreamFn& backprop_fn) {
    core::ArenaScope scope(arena);
    core::MatrixView<double> dh_orb =
        core::make_arena_matrix<double>(arena, ne, orb_spec_.d_orb_in, true);
    eval_orbital_matrices_vjp(orb_spec_, env_spec_, jas_spec_, theta_.data(),
                              h_to_orb, raw, orbitals_out, make_cotangent,
                              dh_orb, dtheta_acc, arena);
    backprop_fn(dh_orb, core::ConstMatrixView{}, false, dtheta_acc, nullptr, nullptr);
  });
}

PsiVal FermiNetWavefunction::eval_param_grad(core::ConstMatrixView R,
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
// Exact `O(N_e)` Incremental Single-Electron Evaluator (`single_electron.py`)
// -----------------------------------------------------------------------------

std::unique_ptr<SingleElectronState> FermiNetWavefunction::init_single_electron(
    core::ConstMatrixView R, core::Arena& arena) const {
  if (!se_supported_) {
    return Wavefunction::init_single_electron(R, arena);
  }
  core::ArenaScope scope(arena);
  const std::size_t ne = sys_.num_electrons();
  const std::size_t na_spin = sys_.n_alpha();
  const std::size_t nb_spin = sys_.n_beta();
  const std::size_t nch = orb_spec_.active_spin_counts.size();
  const std::size_t num_layers = cfg_.hidden_dims.size();
  assert(R.size() == 3 * ne);

  auto st = std::make_unique<FermiNetSingleElectronState>();
  st->positions.resize({ne, 3}, false);
  for (std::size_t i = 0; i < R.rows(); ++i) {
    std::memcpy(st->positions.data() + i * R.cols(), R.row_ptr(i), R.cols() * sizeof(double));
  }
  core::ConstMatrixView R_ne3 = st->positions.matrix_view();
  const RawCoordFeatures raw = construct_raw_coord_features(R_ne3, atoms_tensor_.matrix_view(), arena);

  st->h1_0_base.resize({ne, feat_spec_.d1_in}, false);
  core::TensorView<double> h2 = core::make_arena_tensor<double>(arena, {ne, ne, feat_spec_.d2_in}, false);
  eval_input_features_primal(feat_spec_, raw, st->h1_0_base.matrix_view(), h2);

  core::MatrixView<double> h1 = core::make_arena_matrix<double>(arena, ne, feat_spec_.d1_in, false);
  std::memcpy(h1.data(), st->h1_0_base.data(), ne * feat_spec_.d1_in * sizeof(double));

  const std::size_t num_convs = cfg_.use_last_layer ? (num_layers + 1) : num_layers;
  st->g2_bases.resize(num_convs, std::vector<core::Tensor<double>>(nch));

  auto compute_g2_base = [&](core::ConstTensorView h2_cur, std::size_t l_idx) {
    for (std::size_t c = 0; c < nch; ++c) {
      const std::size_t r0 = orb_spec_.active_spin_offsets[c];
      const std::size_t nc = orb_spec_.active_spin_counts[c];
      const std::size_t d2 = h2_cur.dim(2);
      const double inv_nc = 1.0 / static_cast<double>(nc);
      st->g2_bases[l_idx][c].resize({ne, d2}, true);
      for (std::size_t j = r0; j < r0 + nc; ++j) {
        for (std::size_t i = 0; i < ne; ++i) {
          const double* src = &h2_cur(j, i, 0);
          double* dst = st->g2_bases[l_idx][c].matrix_view().row_ptr(i);
          for (std::size_t m = 0; m < d2; ++m) dst[m] += inv_nc * src[m];
        }
      }
    }
  };

  for (std::size_t l = 0; l < num_layers; ++l) {
    const StreamLayerRef& sl = stream_layers_[l];
    compute_g2_base(h2, l);

    // Split-weight 1e linear layer: `W_single = [W_self; W_g1[0..nch-1]; W_g2]`
    const std::size_t d1 = sl.d1_in;
    const std::size_t d2 = sl.d2_in;
    const std::size_t d1_out = sl.d1_out;
    core::ConstMatrixView W_full(theta_.data() + sl.single.off_w, sl.d1_sym_in, d1_out);
    core::ConstMatrixView W_self = W_full.row_slice(0, d1);
    core::ConstMatrixView W_g2 = W_full.row_slice((1 + nch) * d1, nch * d2);

    core::MatrixView<double> g2_cat = core::make_arena_matrix<double>(arena, ne, nch * d2, false);
    for (std::size_t c = 0; c < nch; ++c) {
      for (std::size_t i = 0; i < ne; ++i) {
        std::memcpy(g2_cat.row_ptr(i) + c * d2,
                    st->g2_bases[l][c].matrix_view().row_ptr(i),
                    d2 * sizeof(double));
      }
    }

    core::MatrixView<double> pre = core::make_arena_matrix<double>(arena, ne, d1_out, false);
    core::linalg::gemm(h1, W_self, pre, 1.0, 0.0);
    core::linalg::gemm(g2_cat, W_g2, pre, 1.0, 1.0);

    double* mean_contrib = arena.alloc_zero<double>(d1_out);
    const double* b1 = theta_.data() + sl.single.off_b;
    std::memcpy(mean_contrib, b1, d1_out * sizeof(double));
    for (std::size_t c = 0; c < nch; ++c) {
      const std::size_t r0 = orb_spec_.active_spin_offsets[c];
      const std::size_t nc = orb_spec_.active_spin_counts[c];
      const double inv_nc = 1.0 / static_cast<double>(nc);
      double* g1_mean = arena.alloc_zero<double>(d1);
      for (std::size_t j = r0; j < r0 + nc; ++j) {
        core::linalg::axpy(d1, inv_nc, h1.row_ptr(j), g1_mean);
      }
      core::ConstMatrixView W_g1c = W_full.row_slice((1 + c) * d1, d1);
      core::linalg::gemv(core::linalg::Transpose::kTrans, W_g1c, g1_mean, mean_contrib, 1.0, 1.0);
    }
    for (std::size_t i = 0; i < ne; ++i) {
      core::linalg::axpy(d1_out, 1.0, mean_contrib, pre.row_ptr(i));
    }
    if (l == 0) {
      st->pre0_base.resize({ne, d1_out}, false);
      std::memcpy(st->pre0_base.data(), pre.data(), ne * d1_out * sizeof(double));
    }

    core::MatrixView<double> h1_next = core::make_arena_matrix<double>(arena, ne, d1_out, false);
    const bool same1 = (d1 == d1_out);
    for (std::size_t i = 0; i < ne; ++i) {
      for (std::size_t m = 0; m < d1_out; ++m) {
        const double t = std::tanh(pre(i, m));
        h1_next(i, m) = same1 ? ((h1(i, m) + t) * kInvSqrt2) : t;
      }
    }
    h1 = h1_next;

    if (sl.has_double) {
      const std::size_t d2_out = sl.d2_out;
      const bool same2 = (d2 == d2_out);
      if (!cfg_.separate_spin_channels) {
        core::MatrixView<double> nxt = core::make_arena_matrix<double>(arena, ne * ne, d2_out, false);
        core::linalg::gemm(
            h2.flatten_to_matrix(ne * ne, d2),
            core::ConstMatrixView(theta_.data() + sl.doubles[0].off_w, d2, d2_out),
            nxt);
        const double* b2 = theta_.data() + sl.doubles[0].off_b;
        for (std::size_t p = 0; p < ne * ne; ++p) {
          for (std::size_t m = 0; m < d2_out; ++m) {
            const double t = std::tanh(nxt(p, m) + b2[m]);
            nxt(p, m) = same2 ? ((h2.data()[p * d2 + m] + t) * kInvSqrt2) : t;
          }
        }
        h2 = core::TensorView<double>(nxt.data(), {ne, ne, d2_out});
      } else {
        core::MatrixView<double> hp = core::make_arena_matrix<double>(arena, na_spin * na_spin + nb_spin * nb_spin, d2, false);
        core::MatrixView<double> ha = core::make_arena_matrix<double>(arena, 2 * na_spin * nb_spin, d2, false);
        split_spin_pairs_primal(h2, na_spin, nb_spin, hp, ha);
        auto run_ch = [&](core::ConstMatrixView prev, const LinearLayerRef& lr) {
          core::MatrixView<double> nxt = core::make_arena_matrix<double>(arena, prev.rows(), d2_out, false);
          core::linalg::gemm(prev, core::ConstMatrixView(theta_.data() + lr.off_w, d2, d2_out), nxt);
          const double* b2 = theta_.data() + lr.off_b;
          for (std::size_t r = 0; r < prev.rows(); ++r) {
            for (std::size_t m = 0; m < d2_out; ++m) {
              const double t = std::tanh(nxt(r, m) + b2[m]);
              nxt(r, m) = same2 ? ((prev(r, m) + t) * kInvSqrt2) : t;
            }
          }
          return nxt;
        };
        core::MatrixView<double> yp = run_ch(hp, sl.doubles[0]);
        core::MatrixView<double> ya = run_ch(ha, sl.doubles[1]);
        core::TensorView<double> h2_nxt = core::make_arena_tensor<double>(arena, {ne, ne, d2_out}, false);
        combine_spin_pairs_primal(yp, ya, na_spin, nb_spin, h2_nxt);
        h2 = h2_nxt;
      }
    }
  }

  core::MatrixView<double> h_to_orb = core::make_arena_matrix<double>(arena, ne, orb_spec_.d_orb_in, false);
  if (cfg_.use_last_layer) {
    compute_g2_base(h2, num_layers);
    construct_symmetric_features_primal(
        h1, h2, orb_spec_.active_spin_counts, orb_spec_.active_spin_offsets,
        core::ConstMatrixView{}, h_to_orb);
  } else {
    std::memcpy(h_to_orb.data(), h1.data(), ne * orb_spec_.d_orb_in * sizeof(double));
  }

  // Precompute `env_base`:
  if (env_spec_.stage == EnvelopeApplyStage::kPreOrbital) {
    st->env_base.resize(1);
    st->env_base[0].resize({ne, orb_spec_.d_orb_in}, false);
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
      orb_spec_, env_spec_, theta_.data(), h_to_orb, st->env_base, st->denom_states.data(), arena);

  const double j_val = eval_jastrow_primal(jas_spec_, theta_.data(), raw);
  const double sscale0 = cfg_.state_scale.empty() ? 0.0 : cfg_.state_scale[0];
  st->current_psi = st->denom_states[0];
  if (std::isfinite(st->current_psi.log_abs)) {
    st->current_psi.log_abs += j_val + sscale0;
  }
  return st;
}

void FermiNetWavefunction::ratios_states_single_electron_batch(
    const SingleElectronState& base_state,
    std::size_t elec_idx,
    core::ConstMatrixView new_positions,
    PsiVal* ratios_nq_x_s_out,
    core::Arena& arena) const {
  const std::size_t nq = new_positions.rows();
  if (nq == 0) return;

  const auto* st = dynamic_cast<const FermiNetSingleElectronState*>(&base_state);
  if (!se_supported_ || st == nullptr) {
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
  const std::size_t na_spin = sys_.n_alpha();
  const std::size_t nch = orb_spec_.active_spin_counts.size();
  const std::size_t num_layers = cfg_.hidden_dims.size();
  const std::size_t num_convs = cfg_.use_last_layer ? (num_layers + 1) : num_layers;
  const std::size_t n_double = cfg_.use_last_layer ? num_layers : (num_layers - 1);

  core::ConstMatrixView R_base = st->positions.matrix_view();
  const double* r_e_old = R_base.row_ptr(elec_idx);
  const std::size_t ch_e = (nch == 1 || elec_idx < na_spin) ? 0 : 1;
  const double inv_n_che = 1.0 / static_cast<double>(orb_spec_.active_spin_counts[ch_e]);
  const bool e_is_up = (elec_idx < na_spin);

  auto apply_h2_vec = [&](core::ConstMatrixView prev_vec, const StreamLayerRef& sl) {
    const std::size_t rows = prev_vec.rows();  // `ne` or `2*ne*nq`
    const std::size_t d2_in = sl.d2_in;
    const std::size_t d2_out = sl.d2_out;
    const bool same = (d2_in == d2_out);
    core::MatrixView<double> nxt = core::make_arena_matrix<double>(arena, rows, d2_out, false);
    if (!cfg_.separate_spin_channels) {
      core::linalg::gemm(
          prev_vec,
          core::ConstMatrixView(theta_.data() + sl.doubles[0].off_w, d2_in, d2_out),
          nxt);
      const double* b = theta_.data() + sl.doubles[0].off_b;
      for (std::size_t r = 0; r < rows; ++r) {
        for (std::size_t m = 0; m < d2_out; ++m) {
          const double t = std::tanh(nxt(r, m) + b[m]);
          nxt(r, m) = same ? ((prev_vec(r, m) + t) * kInvSqrt2) : t;
        }
      }
    } else {
      core::MatrixView<double> yp = core::make_arena_matrix<double>(arena, rows, d2_out, false);
      core::MatrixView<double> ya = core::make_arena_matrix<double>(arena, rows, d2_out, false);
      core::linalg::gemm(prev_vec, core::ConstMatrixView(theta_.data() + sl.doubles[0].off_w, d2_in, d2_out), yp);
      core::linalg::gemm(prev_vec, core::ConstMatrixView(theta_.data() + sl.doubles[1].off_w, d2_in, d2_out), ya);
      const double* bp = theta_.data() + sl.doubles[0].off_b;
      const double* ba = theta_.data() + sl.doubles[1].off_b;
      for (std::size_t r = 0; r < rows; ++r) {
        const std::size_t j = r % ne;
        const bool same_spin = ((j < na_spin) == e_is_up);
        const double* y_src = same_spin ? yp.row_ptr(r) : ya.row_ptr(r);
        const double* b_src = same_spin ? bp : ba;
        for (std::size_t m = 0; m < d2_out; ++m) {
          const double t = std::tanh(y_src[m] + b_src[m]);
          nxt(r, m) = same ? ((prev_vec(r, m) + t) * kInvSqrt2) : t;
        }
      }
    }
    return nxt;
  };

  // 1. Recompute old row `elec_idx` of `h2` ONCE across all `N_q` candidates (`O(N_e)`):
  std::vector<core::MatrixView<double>> h2_row_old(num_convs);
  {
    core::MatrixView<double> ae_dummy = core::make_arena_matrix<double>(arena, na_atoms, 3, false);
    double* rae_dummy = arena.alloc<double>(std::max<std::size_t>(na_atoms, 1));
    double* feat_dummy = arena.alloc<double>(std::max<std::size_t>(feat_spec_.d1_in, 1));
    core::MatrixView<double> ee_r0 = core::make_arena_matrix<double>(arena, ne, feat_spec_.d2_in, false);
    core::MatrixView<double> ee_c0 = core::make_arena_matrix<double>(arena, ne, feat_spec_.d2_in, false);
    eval_input_features_single_electron(
        feat_spec_, r_e_old, R_base, atoms_tensor_.matrix_view(), elec_idx,
        ae_dummy, rae_dummy, feat_dummy, ee_r0, ee_c0);
    h2_row_old[0] = ee_r0;
    for (std::size_t l = 0; l < n_double; ++l) {
      h2_row_old[l + 1] = apply_h2_vec(h2_row_old[l], stream_layers_[l]);
    }
  }

  // 2. Evaluate single-electron input features across all `q = 0 .. nq - 1`:
  const std::size_t d1_0 = feat_spec_.d1_in;
  const std::size_t d2_0 = feat_spec_.d2_in;
  core::MatrixView<double> ae_e_all = core::make_arena_matrix<double>(arena, nq * na_atoms, 3, false);
  core::MatrixView<double> rae_e_all = core::make_arena_matrix<double>(arena, nq, std::max<std::size_t>(na_atoms, 1), false);
  core::MatrixView<double> feat_e_all = core::make_arena_matrix<double>(arena, nq, d1_0, false);
  // Stack `[row_0..row_{nq-1}, col_0..col_{nq-1}]` (`[2 * nq * ne, d2_0]`) so 2e GEMMs batch across `2*nq`!
  core::MatrixView<double> h2_rc_q = core::make_arena_matrix<double>(arena, 2 * nq * ne, d2_0, false);

  for (std::size_t q = 0; q < nq; ++q) {
    core::MatrixView<double> ae_q = ae_e_all.row_slice(q * na_atoms, na_atoms);
    core::MatrixView<double> r_q = h2_rc_q.row_slice((2 * q + 0) * ne, ne);
    core::MatrixView<double> c_q = h2_rc_q.row_slice((2 * q + 1) * ne, ne);
    eval_input_features_single_electron(
        feat_spec_, new_positions.row_ptr(q), R_base, atoms_tensor_.matrix_view(), elec_idx,
        ae_q, rae_e_all.row_ptr(q), feat_e_all.row_ptr(q), r_q, c_q);
  }

  auto update_g2_cat_batch = [&](std::size_t l_idx,
                                 core::ConstMatrixView h2_rc_cur,
                                 core::MatrixView<double> g2_cat_out) {
    const std::size_t d2 = h2_rc_cur.cols();
    for (std::size_t q = 0; q < nq; ++q) {
      core::ConstMatrixView h2_r_new = h2_rc_cur.row_slice((2 * q + 0) * ne, ne);
      core::ConstMatrixView h2_c_new = h2_rc_cur.row_slice((2 * q + 1) * ne, ne);

      for (std::size_t c = 0; c < nch; ++c) {
        const auto& g_base = st->g2_bases[l_idx][c].matrix_view();
        for (std::size_t i = 0; i < ne; ++i) {
          double* dst = g2_cat_out.row_ptr(q * ne + i) + c * d2;
          if (i == elec_idx) {
            // Overwrite `g2[c][e]` with mean of new column `e` over spin channel `c`:
            const std::size_t r0 = orb_spec_.active_spin_offsets[c];
            const std::size_t nc = orb_spec_.active_spin_counts[c];
            const double inv_nc = 1.0 / static_cast<double>(nc);
            std::memset(dst, 0, d2 * sizeof(double));
            for (std::size_t j = r0; j < r0 + nc; ++j) {
              const double* col_j = h2_c_new.row_ptr(j);
              for (std::size_t m = 0; m < d2; ++m) dst[m] += inv_nc * col_j[m];
            }
          } else if (c == ch_e) {
            const double* b_row = g_base.row_ptr(i);
            const double* r_new = h2_r_new.row_ptr(i);
            const double* r_old = h2_row_old[l_idx].row_ptr(i);
            for (std::size_t m = 0; m < d2; ++m) {
              dst[m] = b_row[m] + (r_new[m] - r_old[m]) * inv_n_che;
            }
          } else {
            std::memcpy(dst, g_base.row_ptr(i), d2 * sizeof(double));
          }
        }
      }
    }
  };

  // 3. Layer 0 exact incremental `pre0` update (`O(nq * ne * d2_0 * d1_out_0)`):
  const StreamLayerRef& sl0 = stream_layers_[0];
  const std::size_t d1_out0 = sl0.d1_out;
  core::ConstMatrixView W0_full(theta_.data() + sl0.single.off_w, sl0.d1_sym_in, d1_out0);
  core::ConstMatrixView W0_self = W0_full.row_slice(0, d1_0);
  core::ConstMatrixView W0_g1_e = W0_full.row_slice((1 + ch_e) * d1_0, d1_0);
  core::ConstMatrixView W0_g2 = W0_full.row_slice((1 + nch) * d1_0, nch * d2_0);

  core::MatrixView<double> g2_0_cat = core::make_arena_matrix<double>(arena, nq * ne, nch * d2_0, false);
  update_g2_cat_batch(0, h2_rc_q, g2_0_cat);
  // Subtract `g2_bases[0]` in-place to get `delta_g2_0`:
  for (std::size_t q = 0; q < nq; ++q) {
    for (std::size_t c = 0; c < nch; ++c) {
      const auto& g_base = st->g2_bases[0][c].matrix_view();
      for (std::size_t i = 0; i < ne; ++i) {
        double* dst = g2_0_cat.row_ptr(q * ne + i) + c * d2_0;
        const double* b_row = g_base.row_ptr(i);
        for (std::size_t m = 0; m < d2_0; ++m) dst[m] -= b_row[m];
      }
    }
  }

  core::MatrixView<double> pre0_q = core::make_arena_matrix<double>(arena, nq * ne, d1_out0, false);
  core::linalg::gemm(g2_0_cat, W0_g2, pre0_q, 1.0, 0.0);

  core::MatrixView<double> delta_h1_e = core::make_arena_matrix<double>(arena, nq, d1_0, false);
  const double* h1_0_old_e = st->h1_0_base.matrix_view().row_ptr(elec_idx);
  for (std::size_t q = 0; q < nq; ++q) {
    for (std::size_t m = 0; m < d1_0; ++m) {
      delta_h1_e(q, m) = feat_e_all(q, m) - h1_0_old_e[m];
    }
  }
  core::MatrixView<double> delta_self = core::make_arena_matrix<double>(arena, nq, d1_out0, false);
  core::MatrixView<double> dg1_q = core::make_arena_matrix<double>(arena, nq, d1_out0, false);
  core::linalg::gemm(delta_h1_e, W0_self, delta_self, 1.0, 0.0);
  core::linalg::gemm(delta_h1_e, W0_g1_e, dg1_q, inv_n_che, 0.0);

  core::MatrixView<double> h1_q = core::make_arena_matrix<double>(arena, nq * ne, d1_out0, false);
  const bool same0 = (d1_0 == d1_out0);
  for (std::size_t q = 0; q < nq; ++q) {
    const double* dg1 = dg1_q.row_ptr(q);
    for (std::size_t i = 0; i < ne; ++i) {
      const double* pb = st->pre0_base.matrix_view().row_ptr(i);
      double* p_row = pre0_q.row_ptr(q * ne + i);
      double* h_row = h1_q.row_ptr(q * ne + i);
      const double* h0_prev =
          (i == elec_idx) ? feat_e_all.row_ptr(q) : st->h1_0_base.matrix_view().row_ptr(i);
      for (std::size_t m = 0; m < d1_out0; ++m) {
        double pval = pb[m] + dg1[m] + p_row[m];
        if (i == elec_idx) pval += delta_self(q, m);
        const double t = std::tanh(pval);
        h_row[m] = same0 ? ((h0_prev[m] + t) * kInvSqrt2) : t;
      }
    }
  }

  // 4. Layers `1 .. num_layers - 1` as flat batched GEMMs over `nq * ne` (`h1`) and `2 * nq * ne` (`h2_rc`):
  for (std::size_t l = 1; l < num_layers; ++l) {
    h2_rc_q = apply_h2_vec(h2_rc_q, stream_layers_[l - 1]);
    const StreamLayerRef& sl = stream_layers_[l];
    const std::size_t d1 = sl.d1_in;
    const std::size_t d2 = sl.d2_in;
    const std::size_t d1_out = sl.d1_out;

    core::MatrixView<double> g2_cat = core::make_arena_matrix<double>(arena, nq * ne, nch * d2, false);
    update_g2_cat_batch(l, h2_rc_q, g2_cat);

    core::ConstMatrixView W_full(theta_.data() + sl.single.off_w, sl.d1_sym_in, d1_out);
    core::ConstMatrixView W_self = W_full.row_slice(0, d1);
    core::ConstMatrixView W_g2 = W_full.row_slice((1 + nch) * d1, nch * d2);

    core::MatrixView<double> pre = core::make_arena_matrix<double>(arena, nq * ne, d1_out, false);
    core::linalg::gemm(h1_q, W_self, pre, 1.0, 0.0);
    core::linalg::gemm(g2_cat, W_g2, pre, 1.0, 1.0);

    const double* b1 = theta_.data() + sl.single.off_b;
    double* g1_mean = arena.alloc<double>(d1);
    double* mean_contrib = arena.alloc<double>(d1_out);

    core::MatrixView<double> h1_next = core::make_arena_matrix<double>(arena, nq * ne, d1_out, false);
    const bool same1 = (d1 == d1_out);
    for (std::size_t q = 0; q < nq; ++q) {
      std::memcpy(mean_contrib, b1, d1_out * sizeof(double));
      for (std::size_t c = 0; c < nch; ++c) {
        const std::size_t r0 = orb_spec_.active_spin_offsets[c];
        const std::size_t nc = orb_spec_.active_spin_counts[c];
        const double inv_nc = 1.0 / static_cast<double>(nc);
        std::memset(g1_mean, 0, d1 * sizeof(double));
        for (std::size_t j = r0; j < r0 + nc; ++j) {
          core::linalg::axpy(d1, inv_nc, h1_q.row_ptr(q * ne + j), g1_mean);
        }
        core::ConstMatrixView W_g1c = W_full.row_slice((1 + c) * d1, d1);
        core::linalg::gemv(core::linalg::Transpose::kTrans, W_g1c, g1_mean, mean_contrib, 1.0, 1.0);
      }
      for (std::size_t i = 0; i < ne; ++i) {
        double* pr = pre.row_ptr(q * ne + i);
        const double* hp = h1_q.row_ptr(q * ne + i);
        double* hn = h1_next.row_ptr(q * ne + i);
        for (std::size_t m = 0; m < d1_out; ++m) {
          const double t = std::tanh(pr[m] + mean_contrib[m]);
          hn[m] = same1 ? ((hp[m] + t) * kInvSqrt2) : t;
        }
      }
    }
    h1_q = h1_next;
  }

  core::MatrixView<double> h_to_orb_q = h1_q;
  if (cfg_.use_last_layer) {
    h2_rc_q = apply_h2_vec(h2_rc_q, stream_layers_[num_layers - 1]);
    const StreamLayerRef& sl_last = stream_layers_[num_layers];
    const std::size_t d1 = sl_last.d1_in;
    const std::size_t d2 = sl_last.d2_in;
    core::MatrixView<double> g2_last = core::make_arena_matrix<double>(arena, nq * ne, nch * d2, false);
    update_g2_cat_batch(num_layers, h2_rc_q, g2_last);

    h_to_orb_q = core::make_arena_matrix<double>(arena, nq * ne, orb_spec_.d_orb_in, false);
    double* g1_mean = arena.alloc<double>(nch * d1);
    for (std::size_t q = 0; q < nq; ++q) {
      std::memset(g1_mean, 0, nch * d1 * sizeof(double));
      for (std::size_t c = 0; c < nch; ++c) {
        const std::size_t r0 = orb_spec_.active_spin_offsets[c];
        const std::size_t nc = orb_spec_.active_spin_counts[c];
        const double inv_nc = 1.0 / static_cast<double>(nc);
        for (std::size_t j = r0; j < r0 + nc; ++j) {
          core::linalg::axpy(d1, inv_nc, h1_q.row_ptr(q * ne + j), g1_mean + c * d1);
        }
      }
      for (std::size_t i = 0; i < ne; ++i) {
        double* dst = h_to_orb_q.row_ptr(q * ne + i);
        std::memcpy(dst, h1_q.row_ptr(q * ne + i), d1 * sizeof(double));
        std::memcpy(dst + d1, g1_mean, nch * d1 * sizeof(double));
        std::memcpy(dst + (1 + nch) * d1, g2_last.row_ptr(q * ne + i), nch * d2 * sizeof(double));
      }
    }
  }

  // 5. Zero-copy envelope + determinant + Jastrow ratio per quadrature point `q`:
  for (std::size_t q = 0; q < nq; ++q) {
    core::ConstMatrixView h_orb_1 = h_to_orb_q.row_slice(q * ne, ne);
    core::ConstMatrixView ae_e_q = ae_e_all.row_slice(q * na_atoms, na_atoms);
    eval_single_electron_ratios_from_features(
        orb_spec_, env_spec_, jas_spec_, theta_.data(),
        h_orb_1, st->env_base, elec_idx, ae_e_q, rae_e_all.row_ptr(q),
        new_positions.row_ptr(q), r_e_old, R_base,
        st->denom_states.data(), ratios_nq_x_s_out + q * orb_spec_.num_states, arena);
  }
}

PsiVal FermiNetWavefunction::ratio_single_electron(const SingleElectronState& state,
                                                   std::size_t elec_idx,
                                                   const double* new_pos,
                                                   core::Arena& arena) const {
  core::ArenaScope scope(arena);
  std::vector<PsiVal> out(orb_spec_.num_states);
  ratios_states_single_electron_batch(
      state, elec_idx, core::ConstMatrixView(new_pos, 1, 3), out.data(), arena);
  return out[0];
}

void FermiNetWavefunction::ratios_single_electron_batch(const SingleElectronState& state,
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

void FermiNetWavefunction::accept_single_electron(SingleElectronState& base_state,
                                                  std::size_t elec_idx,
                                                  const double* new_pos,
                                                  core::Arena& arena) const {
  auto* st = dynamic_cast<FermiNetSingleElectronState*>(&base_state);
  if (!se_supported_ || st == nullptr) {
    Wavefunction::accept_single_electron(base_state, elec_idx, new_pos, arena);
    return;
  }

  // Incremental `O(N_e)` state commit (`h1_0_base`, `g2_bases`, `pre0_base`, `env_base`, `denom_states`)!
  core::ArenaScope scope(arena);
  const std::size_t ne = sys_.num_electrons();
  const std::size_t na_atoms = sys_.num_atoms();
  const std::size_t na_spin = sys_.n_alpha();
  const std::size_t nch = orb_spec_.active_spin_counts.size();
  const std::size_t num_layers = cfg_.hidden_dims.size();
  const std::size_t n_double = cfg_.use_last_layer ? num_layers : (num_layers - 1);

  core::ConstMatrixView R_old = st->positions.matrix_view();
  double r_e_old[3] = {R_old(elec_idx, 0), R_old(elec_idx, 1), R_old(elec_idx, 2)};
  const std::size_t ch_e = (nch == 1 || elec_idx < na_spin) ? 0 : 1;
  const double inv_n_che = 1.0 / static_cast<double>(orb_spec_.active_spin_counts[ch_e]);
  const bool e_is_up = (elec_idx < na_spin);

  auto apply_h2_vec = [&](core::ConstMatrixView prev_vec, const StreamLayerRef& sl) {
    const std::size_t rows = prev_vec.rows();
    const std::size_t d2_in = sl.d2_in;
    const std::size_t d2_out = sl.d2_out;
    const bool same = (d2_in == d2_out);
    core::MatrixView<double> nxt = core::make_arena_matrix<double>(arena, rows, d2_out, false);
    if (!cfg_.separate_spin_channels) {
      core::linalg::gemm(prev_vec, core::ConstMatrixView(theta_.data() + sl.doubles[0].off_w, d2_in, d2_out), nxt);
      const double* b = theta_.data() + sl.doubles[0].off_b;
      for (std::size_t r = 0; r < rows; ++r) {
        for (std::size_t m = 0; m < d2_out; ++m) {
          const double t = std::tanh(nxt(r, m) + b[m]);
          nxt(r, m) = same ? ((prev_vec(r, m) + t) * kInvSqrt2) : t;
        }
      }
    } else {
      core::MatrixView<double> yp = core::make_arena_matrix<double>(arena, rows, d2_out, false);
      core::MatrixView<double> ya = core::make_arena_matrix<double>(arena, rows, d2_out, false);
      core::linalg::gemm(prev_vec, core::ConstMatrixView(theta_.data() + sl.doubles[0].off_w, d2_in, d2_out), yp);
      core::linalg::gemm(prev_vec, core::ConstMatrixView(theta_.data() + sl.doubles[1].off_w, d2_in, d2_out), ya);
      const double* bp = theta_.data() + sl.doubles[0].off_b;
      const double* ba = theta_.data() + sl.doubles[1].off_b;
      for (std::size_t r = 0; r < rows; ++r) {
        const std::size_t j = r % ne;
        const bool same_spin = ((j < na_spin) == e_is_up);
        const double* y_src = same_spin ? yp.row_ptr(r) : ya.row_ptr(r);
        const double* b_src = same_spin ? bp : ba;
        for (std::size_t m = 0; m < d2_out; ++m) {
          const double t = std::tanh(y_src[m] + b_src[m]);
          nxt(r, m) = same ? ((prev_vec(r, m) + t) * kInvSqrt2) : t;
        }
      }
    }
    return nxt;
  };

  // Recompute old row `e` and new row/col `e`:
  core::MatrixView<double> ae_dummy = core::make_arena_matrix<double>(arena, na_atoms, 3, false);
  double* rae_dummy = arena.alloc<double>(std::max<std::size_t>(na_atoms, 1));
  double* feat_dummy = arena.alloc<double>(std::max<std::size_t>(feat_spec_.d1_in, 1));
  core::MatrixView<double> ee_r_old = core::make_arena_matrix<double>(arena, ne, feat_spec_.d2_in, false);
  core::MatrixView<double> ee_c_old = core::make_arena_matrix<double>(arena, ne, feat_spec_.d2_in, false);
  eval_input_features_single_electron(
      feat_spec_, r_e_old, R_old, atoms_tensor_.matrix_view(), elec_idx,
      ae_dummy, rae_dummy, feat_dummy, ee_r_old, ee_c_old);

  core::MatrixView<double> ae_new = core::make_arena_matrix<double>(arena, na_atoms, 3, false);
  double* rae_new = arena.alloc<double>(std::max<std::size_t>(na_atoms, 1));
  double* feat_new = arena.alloc<double>(std::max<std::size_t>(feat_spec_.d1_in, 1));
  core::MatrixView<double> h2_rc_new = core::make_arena_matrix<double>(arena, 2 * ne, feat_spec_.d2_in, false);
  eval_input_features_single_electron(
      feat_spec_, new_pos, R_old, atoms_tensor_.matrix_view(), elec_idx,
      ae_new, rae_new, feat_new,
      h2_rc_new.row_slice(0, ne), h2_rc_new.row_slice(ne, ne));

  // Update `positions` in-place:
  std::memcpy(st->positions.matrix_view().row_ptr(elec_idx), new_pos, 3 * sizeof(double));

  // Save `delta_h1_e` and `delta_g2_0` to update `pre0_base` in-place:
  const std::size_t d1_0 = feat_spec_.d1_in;
  const std::size_t d2_0 = feat_spec_.d2_in;
  double* delta_h1_e = arena.alloc<double>(d1_0);
  for (std::size_t m = 0; m < d1_0; ++m) {
    delta_h1_e[m] = feat_new[m] - st->h1_0_base(elec_idx, m);
    st->h1_0_base(elec_idx, m) = feat_new[m];
  }

  core::MatrixView<double> delta_g2_0 = core::make_arena_matrix<double>(arena, ne, nch * d2_0, false);

  auto commit_g2_level = [&](std::size_t l_idx,
                             core::ConstMatrixView r_old,
                             core::ConstMatrixView rc_new,
                             core::MatrixView<double> dg2_0_out) {
    const std::size_t d2 = rc_new.cols();
    core::ConstMatrixView r_new = rc_new.row_slice(0, ne);
    core::ConstMatrixView c_new = rc_new.row_slice(ne, ne);
    for (std::size_t c = 0; c < nch; ++c) {
      auto g_mat = st->g2_bases[l_idx][c].matrix_view();
      for (std::size_t i = 0; i < ne; ++i) {
        double* g_row = g_mat.row_ptr(i);
        if (i == elec_idx) {
          const std::size_t r0 = orb_spec_.active_spin_offsets[c];
          const std::size_t nc = orb_spec_.active_spin_counts[c];
          const double inv_nc = 1.0 / static_cast<double>(nc);
          for (std::size_t m = 0; m < d2; ++m) {
            double sum = 0.0;
            for (std::size_t j = r0; j < r0 + nc; ++j) sum += inv_nc * c_new(j, m);
            if (!dg2_0_out.empty()) dg2_0_out(i, c * d2 + m) = sum - g_row[m];
            g_row[m] = sum;
          }
        } else if (c == ch_e) {
          for (std::size_t m = 0; m < d2; ++m) {
            const double dg = (r_new(i, m) - r_old(i, m)) * inv_n_che;
            if (!dg2_0_out.empty()) dg2_0_out(i, c * d2 + m) = dg;
            g_row[m] += dg;
          }
        } else if (!dg2_0_out.empty()) {
          for (std::size_t m = 0; m < d2; ++m) dg2_0_out(i, c * d2 + m) = 0.0;
        }
      }
    }
  };

  commit_g2_level(0, ee_r_old, h2_rc_new, delta_g2_0);
  core::MatrixView<double> r_old_cur = ee_r_old;
  core::MatrixView<double> rc_new_cur = h2_rc_new;
  for (std::size_t l = 0; l < n_double; ++l) {
    r_old_cur = apply_h2_vec(r_old_cur, stream_layers_[l]);
    rc_new_cur = apply_h2_vec(rc_new_cur, stream_layers_[l]);
    commit_g2_level(l + 1, r_old_cur, rc_new_cur, core::MatrixView<double>{});
  }

  // Update `pre0_base` in-place:
  const StreamLayerRef& sl0 = stream_layers_[0];
  const std::size_t d1_out0 = sl0.d1_out;
  core::ConstMatrixView W0_full(theta_.data() + sl0.single.off_w, sl0.d1_sym_in, d1_out0);
  core::linalg::gemm(delta_g2_0, W0_full.row_slice((1 + nch) * d1_0, nch * d2_0),
                     st->pre0_base.matrix_view(), 1.0, 1.0);
  double* dg1_0 = arena.alloc<double>(d1_out0);
  double* dself_0 = arena.alloc<double>(d1_out0);
  core::linalg::gemv(core::linalg::Transpose::kTrans, W0_full.row_slice((1 + ch_e) * d1_0, d1_0),
                     delta_h1_e, dg1_0, inv_n_che, 0.0);
  core::linalg::gemv(core::linalg::Transpose::kTrans, W0_full.row_slice(0, d1_0),
                     delta_h1_e, dself_0, 1.0, 0.0);
  for (std::size_t i = 0; i < ne; ++i) {
    double* pr = st->pre0_base.matrix_view().row_ptr(i);
    for (std::size_t m = 0; m < d1_out0; ++m) pr[m] += dg1_0[m];
  }
  core::linalg::axpy(d1_out0, 1.0, dself_0, st->pre0_base.matrix_view().row_ptr(elec_idx));

  // Update `env_base` row `elec_idx` in `O(1)`!
  if (env_spec_.stage == EnvelopeApplyStage::kPreOrbital) {
    eval_envelope_single_electron_row(
        env_spec_, 0, theta_.data(), ae_new, rae_new,
        st->env_base[0].matrix_view().row_ptr(elec_idx), arena);
  } else if (env_spec_.cfg.kind != EnvelopeKind::kNull) {
    const LinearHeadMeta& hm = orb_spec_.heads[ch_e];
    eval_envelope_single_electron_row(
        env_spec_, ch_e, theta_.data(), ae_new, rae_new,
        st->env_base[ch_e].matrix_view().row_ptr(elec_idx - hm.row_offset), arena);
  }

  // Propagate 1e layers `0 .. num_layers - 1` from updated `pre0_base` + `g2_bases` to refresh `denom_states`:
  core::MatrixView<double> h1 = core::make_arena_matrix<double>(arena, ne, d1_out0, false);
  const bool same0 = (d1_0 == d1_out0);
  for (std::size_t i = 0; i < ne; ++i) {
    for (std::size_t m = 0; m < d1_out0; ++m) {
      const double t = std::tanh(st->pre0_base(i, m));
      h1(i, m) = same0 ? ((st->h1_0_base(i, m) + t) * kInvSqrt2) : t;
    }
  }
  for (std::size_t l = 1; l < num_layers; ++l) {
    const StreamLayerRef& sl = stream_layers_[l];
    const std::size_t d1 = sl.d1_in, d2 = sl.d2_in, d1_out = sl.d1_out;
    core::ConstMatrixView W_full(theta_.data() + sl.single.off_w, sl.d1_sym_in, d1_out);
    core::MatrixView<double> g2_cat = core::make_arena_matrix<double>(arena, ne, nch * d2, false);
    for (std::size_t c = 0; c < nch; ++c) {
      for (std::size_t i = 0; i < ne; ++i) {
        std::memcpy(g2_cat.row_ptr(i) + c * d2, st->g2_bases[l][c].matrix_view().row_ptr(i), d2 * sizeof(double));
      }
    }
    core::MatrixView<double> pre = core::make_arena_matrix<double>(arena, ne, d1_out, false);
    core::linalg::gemm(h1, W_full.row_slice(0, d1), pre, 1.0, 0.0);
    core::linalg::gemm(g2_cat, W_full.row_slice((1 + nch) * d1, nch * d2), pre, 1.0, 1.0);
    double* mean_contrib = arena.alloc<double>(d1_out);
    std::memcpy(mean_contrib, theta_.data() + sl.single.off_b, d1_out * sizeof(double));
    double* g1_mean = arena.alloc<double>(d1);
    for (std::size_t c = 0; c < nch; ++c) {
      const std::size_t r0 = orb_spec_.active_spin_offsets[c];
      const std::size_t nc = orb_spec_.active_spin_counts[c];
      const double inv_nc = 1.0 / static_cast<double>(nc);
      std::memset(g1_mean, 0, d1 * sizeof(double));
      for (std::size_t j = r0; j < r0 + nc; ++j) core::linalg::axpy(d1, inv_nc, h1.row_ptr(j), g1_mean);
      core::linalg::gemv(core::linalg::Transpose::kTrans, W_full.row_slice((1 + c) * d1, d1), g1_mean, mean_contrib, 1.0, 1.0);
    }
    core::MatrixView<double> h1_next = core::make_arena_matrix<double>(arena, ne, d1_out, false);
    const bool same1 = (d1 == d1_out);
    for (std::size_t i = 0; i < ne; ++i) {
      for (std::size_t m = 0; m < d1_out; ++m) {
        const double t = std::tanh(pre(i, m) + mean_contrib[m]);
        h1_next(i, m) = same1 ? ((h1(i, m) + t) * kInvSqrt2) : t;
      }
    }
    h1 = h1_next;
  }

  core::MatrixView<double> h_to_orb = h1;
  if (cfg_.use_last_layer) {
    const std::size_t d1 = stream_layers_[num_layers].d1_in;
    const std::size_t d2 = stream_layers_[num_layers].d2_in;
    h_to_orb = core::make_arena_matrix<double>(arena, ne, orb_spec_.d_orb_in, false);
    double* g1_mean = arena.alloc_zero<double>(nch * d1);
    for (std::size_t c = 0; c < nch; ++c) {
      const std::size_t r0 = orb_spec_.active_spin_offsets[c];
      const std::size_t nc = orb_spec_.active_spin_counts[c];
      const double inv_nc = 1.0 / static_cast<double>(nc);
      for (std::size_t j = r0; j < r0 + nc; ++j) core::linalg::axpy(d1, inv_nc, h1.row_ptr(j), g1_mean + c * d1);
    }
    for (std::size_t i = 0; i < ne; ++i) {
      double* dst = h_to_orb.row_ptr(i);
      std::memcpy(dst, h1.row_ptr(i), d1 * sizeof(double));
      std::memcpy(dst + d1, g1_mean, nch * d1 * sizeof(double));
      for (std::size_t c = 0; c < nch; ++c) {
        std::memcpy(dst + (1 + nch) * d1 + c * d2,
                    st->g2_bases[num_layers][c].matrix_view().row_ptr(i),
                    d2 * sizeof(double));
      }
    }
  }

  eval_base_denom_from_features(
      orb_spec_, env_spec_, theta_.data(), h_to_orb, st->env_base, st->denom_states.data(), arena);
  const RawCoordFeatures raw_new =
      construct_raw_coord_features(st->positions.matrix_view(), atoms_tensor_.matrix_view(), arena);
  const double j_val = eval_jastrow_primal(jas_spec_, theta_.data(), raw_new);
  const double sscale0 = cfg_.state_scale.empty() ? 0.0 : cfg_.state_scale[0];
  st->current_psi = st->denom_states[0];
  if (std::isfinite(st->current_psi.log_abs)) {
    st->current_psi.log_abs += j_val + sscale0;
  }
}

}  // namespace ferminet::net
