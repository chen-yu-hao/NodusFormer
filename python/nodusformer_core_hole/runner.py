# Copyright 2026 NodusFormer Contributors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""High-level configuration and runner helpers for core-hole NN-VMC on CPU and CUDA."""

from __future__ import annotations

from typing import Any, Optional

from nodusformer_core_hole.delta_scf import NodusCoreHoleBundle


def _import_ferminet_cpp() -> Any:
  try:
    import ferminet_cpp  # type: ignore[import-not-found]
  except ImportError as exc:
    raise ImportError(
        "Could not import NodusFormer C++/CUDA extension 'ferminet_cpp'. "
        "Ensure <build_dir>/python is on PYTHONPATH."
    ) from exc
  return ferminet_cpp


def build_core_hole_config(
    bundle: NodusCoreHoleBundle,
    *,
    lam: float = 200.0,
    lam_init: float = 0.0,
    ramp_steps: int = 0,
    estimator: str = "quadrature",
    num_electrons: int = 3,
    num_radial: int = 4,
    num_angular: int = 6,
    sample_electrons: int = 1,
    ht_eps: float = 0.01,
    quadrature_scale: float = 2.0,
    num_samples: int = 16,
    antithetic: bool = True,
    hole_spin: int = 1,
    batch_size: int = 1024,
    iterations: int = 2000,
    pretrain_iterations: int = 200,
    burn_in: int = 100,
    network_type: str = "nodusformer",
    optimizer: str = "spring",
    learning_rate: float = 0.05,
    mcmc_steps: int = 10,
    save_path: str = "",
) -> Any:
  """Builds a validated ``ferminet_cpp.FermiNetConfig`` for core-hole NN-VMC.

  Defaults to NodusFormer's fast unbiased Horvitz-Thompson quadrature estimator
  (``HT 4x6``: ``estimator='quadrature'``, ``num_radial=4``, ``num_angular=6``,
  ``sample_electrons=1``, ``ht_eps=0.01``).
  """
  fcpp = _import_ferminet_cpp()
  cfg = fcpp.FermiNetConfig()
  cfg.set_system(bundle.system)
  cfg.batch_size = int(batch_size)
  cfg.set("network.network_type", str(network_type))
  cfg.set("optim.optimizer", str(optimizer))
  cfg.set("optim.iterations", int(iterations))
  cfg.set("optim.lr.rate", float(learning_rate))
  cfg.set("pretrain.iterations", int(pretrain_iterations))
  cfg.set("pretrain.method", "hf")
  cfg.set("mcmc.burn_in", int(burn_in))
  cfg.set("mcmc.steps", int(mcmc_steps))
  if save_path:
    cfg.set("log.save_path", str(save_path))

  # Core-hole projector configuration
  cfg.set("optim.core_hole.enabled", True)
  cfg.set("optim.core_hole.atom", int(bundle.orbital.atom_index))
  cfg.set("optim.core_hole.spin", int(hole_spin))
  cfg.set("optim.core_hole.basis", str(bundle.basis_name))
  cfg.set("optim.core_hole.chi_source", str(bundle.chi_source))
  cfg.set("optim.core_hole.lam", float(lam))
  cfg.set("optim.core_hole.lam_init", float(lam_init))
  cfg.set("optim.core_hole.ramp_steps", int(ramp_steps))
  cfg.set("optim.core_hole.estimator", str(estimator))
  cfg.set("optim.core_hole.num_electrons", int(num_electrons))
  cfg.set("optim.core_hole.num_radial", int(num_radial))
  cfg.set("optim.core_hole.num_angular", int(num_angular))
  cfg.set("optim.core_hole.sample_electrons", int(sample_electrons))
  cfg.set("optim.core_hole.ht_eps", float(ht_eps))
  cfg.set("optim.core_hole.quadrature_scale", float(quadrature_scale))
  cfg.set("optim.core_hole.num_samples", int(num_samples))
  cfg.set("optim.core_hole.antithetic", bool(antithetic))
  cfg.validate()
  return cfg


def attach_core_hole_bundle(
    trainer: Any,
    bundle: NodusCoreHoleBundle,
    *,
    attach_pretrain_scf: bool = True,
) -> None:
  """Attaches ``bundle.orbital`` (and optionally Delta-SCF ``scf_wf``) to a CPU or GPU trainer."""
  trainer.set_core_hole(bundle.orbital)
  if attach_pretrain_scf and bundle.scf_wf is not None:
    trainer.set_scf(bundle.scf_wf)


def run_core_hole_vmc(
    bundle: NodusCoreHoleBundle,
    cfg: Any,
    *,
    use_cuda: bool = True,
    precision: str = "fp32",
    device_id: int = 0,
    seed: int = 42,
    threads: int = 0,
    verbose: bool = True,
    write_outputs: bool = False,
    print_every: int = 10,
    attach_pretrain_scf: bool = True,
    num_steps: Optional[int] = None,
) -> tuple[Any, dict[str, Any]]:
  """Creates, initializes, pretrains, burns in, and runs a core-hole VMC trainer."""
  fcpp = _import_ferminet_cpp()
  if use_cuda and fcpp.has_cuda_support():
    trainer = fcpp.GpuTrainer(
        cfg,
        precision=precision,
        device_id=device_id,
        seed=seed,
        verbose=verbose,
        write_outputs=write_outputs,
        print_every=print_every,
    )
  else:
    trainer = fcpp.Trainer(
        cfg,
        seed=seed,
        threads=threads,
        verbose=verbose,
        write_outputs=write_outputs,
        print_every=print_every,
    )
  attach_core_hole_bundle(trainer, bundle, attach_pretrain_scf=attach_pretrain_scf)
  trainer.initialize()
  trainer.pretrain()
  trainer.burn_in()
  history = trainer.run(-1 if num_steps is None else int(num_steps))
  return trainer, history
