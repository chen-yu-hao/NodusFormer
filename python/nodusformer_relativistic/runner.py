"""High-level helper wiring PySCF ZORA / SO-ECP SCF into `ferminet_cpp` Trainers."""

from __future__ import annotations

import json
from typing import Optional, Sequence, Union

import numpy as np

from nodusformer._bindings import import_ferminet_cpp

from .scf import run_so_ecp_scf, run_zora_scf
from .so_ecp import parse_pyscf_so_ecp, pyscf_mol_to_system_spec


def configure_relativistic_trainer(
    cfg: fc.FermiNetConfig,
    *,
    pyscf_mol: Optional[pyscf.gto.Mole] = None,
    backend: str = "auto",
    precision: str = "fp64",
    device_id: int = 0,
    seed: int = 42,
    verbose: bool = True,
    write_outputs: bool = False,
    grid_level: Optional[int] = None,
    center: Optional[Sequence[float]] = None,
) -> Union[fc.Trainer, fc.GpuTrainer]:
  """Builds a CPU `Trainer` or CUDA `GpuTrainer` wired with PySCF SCF & SO-ECP.

  When `pyscf_mol` is provided:
    - Syncs `cfg`'s `system` (`molecule`, `electrons`) from `pyscf_mol`.
    - For `hamiltonian == 'so_ecp'`, parses `pyscf_mol._ecp` into exact
      `SOECPAtomSpec` entries and solves 2c-SO-ECP GHF (`target_mj` / `parity`)
      for pretraining when `pretrain.iterations > 0`.
    - For `hamiltonian == 'zora_so'` (or `zora` with `spin_orbit=True`), solves
      2c-ZORA GHF (`target_mj` / `parity`) for pretraining.
    - For scalar `hamiltonian == 'zora'`, solves 1c-ZORA RHF/UHF for pretraining.
  """
  fc = import_ferminet_cpp()
  if pyscf_mol is not None:
    if not getattr(pyscf_mol, "_built", False):
      pyscf_mol.build()
    sys_full = pyscf_mol_to_system_spec(pyscf_mol, use_effective_charges=False)
    cfg.set_system(sys_full)

  cfg_dict = json.loads(cfg.to_json())
  sys_dict = cfg_dict.get("system", {})
  rel_dict = sys_dict.get("relativistic", {})
  ham = str(rel_dict.get("hamiltonian", "none")).lower()
  spin_orbit = bool(rel_dict.get("spin_orbit", False)) or ham in ("zora_so", "so_ecp")
  pretrain_iters = int(cfg_dict.get("pretrain", {}).get("iterations", 0))

  so_ecp_specs = None
  scf_wf = None
  ghf_spec = None

  if pyscf_mol is not None:
    parity = int(sys_dict.get("parity", 0))
    has_mj = bool(rel_dict.get("has_target_mj", False))
    target_mj = float(rel_dict.get("target_mj", 0.0)) if has_mj else None
    sym_center = center
    if sym_center is None and pyscf_mol.natm == 1:
      sym_center = np.asarray(pyscf_mol.atom_coord(0), dtype=np.float64).tolist()

    if ham == "so_ecp":
      so_ecp_specs = parse_pyscf_so_ecp(pyscf_mol)
      if pretrain_iters > 0:
        ghf_spec, _, _ = run_so_ecp_scf(
            pyscf_mol, parity=parity, target_mj=target_mj, center=sym_center
        )
    elif ham in ("zora", "zora_so"):
      if pretrain_iters > 0:
        c_light = float(rel_dict.get("speed_of_light", 137.035999084))
        z_pot = str(rel_dict.get("zora_potential", "nuclear"))
        so_scr = str(rel_dict.get("so_screening", "none"))
        target_obj, _, _ = run_zora_scf(
            pyscf_mol,
            speed_of_light=c_light,
            zora_potential=z_pot,
            spin_orbit=spin_orbit,
            so_screening=so_scr,
            parity=parity,
            target_mj=target_mj,
            center=sym_center,
            grid_level=grid_level,
        )
        if spin_orbit:
          ghf_spec = target_obj
        else:
          scf_wf = target_obj

  eff_backend = backend.lower()
  if eff_backend == "auto":
    eff_backend = (
        "cuda"
        if (fc.has_cuda_support() and fc.cuda_device_count() > 0)
        else "cpu"
    )

  if eff_backend == "cuda":
    if not fc.has_cuda_support():
      raise RuntimeError("CUDA support is not compiled into `ferminet_cpp`.")
    trainer: Union[fc.Trainer, fc.GpuTrainer] = fc.GpuTrainer(
        cfg,
        precision=precision,
        device_id=device_id,
        seed=seed,
        verbose=verbose,
        write_outputs=write_outputs,
    )
  elif eff_backend == "cpu":
    trainer = fc.Trainer(
        cfg,
        seed=seed,
        verbose=verbose,
        write_outputs=write_outputs,
    )
  else:
    raise ValueError(
        f"Unknown backend {backend!r}; expected 'auto', 'cuda', or 'cpu'."
    )

  if so_ecp_specs:
    trainer.set_custom_so_ecp(so_ecp_specs)
  if ghf_spec is not None:
    trainer.set_spinor_ghf(ghf_spec)
  if scf_wf is not None:
    trainer.set_scf(scf_wf)

  return trainer
