#pragma once

#include "ferminet/net/orbital_det.hpp"

namespace ferminet::cuda { template<class T> class GpuLapNet; }

namespace ferminet::net {

// Molecular LapNet, matching bytedance/jaqmc 55bcc03c (standard precision).
struct LapNetConfig {
  int num_layers = 4, num_heads = 4, heads_dim = 64, num_local_updates = 2;
  int determinants = 16;
  bool use_layer_norm = false, use_input_bias = true, use_backbone_bias = true;
  bool bias_orbitals = false, rescale_inputs = true, abs_isotropic = true;
  EnvelopeConfig envelope{};
  double jastrow_alpha_init = 1.;
  JastrowKind jastrow = JastrowKind::kSimpleEE;
};

class LapNetWavefunction final : public Wavefunction {
 public:
  LapNetWavefunction(SystemSpec sys, LapNetConfig cfg = {}, std::uint64_t seed = 42);
  const SystemSpec& system() const noexcept override { return sys_; }
  std::size_t num_params() const noexcept override { return theta_.size(); }
  const std::vector<ParamBlockMeta>& param_blocks() const noexcept override { return blocks_; }
  void get_params(double* out) const override;
  void set_params(const double* in) override;
  PsiVal eval_log_psi(core::ConstMatrixView, core::Arena&) const override;
  JetEvalResult eval_jet(core::ConstMatrixView, double*, double*, core::Arena&,
                         const double* = nullptr) const override;
  PsiVal eval_param_grad(core::ConstMatrixView, double*, double*, core::Arena&,
                         KfacBlockAccumulator* = nullptr) const override;

 private:
  template<class T> friend class ferminet::cuda::GpuLapNet;
  struct Layer {
    std::size_t qk, value, output, update;
    std::vector<std::size_t> local;
    std::size_t qk_norm{}, value_norm{}, post_norm{};
  };
  struct Evaluation;
  SystemSpec sys_;
  LapNetConfig cfg_;
  core::Tensor<double> atoms_;
  FeatureLayerSpec features_;
  OrbitalDetSpec orbitals_;
  EnvelopeSpec envelope_;
  JastrowSpec jastrow_;
  std::vector<ParamBlockMeta> blocks_;
  std::vector<double> theta_, sigma_sign_;
  std::size_t width_, input_;
  std::vector<Layer> layers_;
};
}  // namespace ferminet::net
