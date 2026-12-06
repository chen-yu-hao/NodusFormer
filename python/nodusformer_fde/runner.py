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

"""Bridge between PySCF FDE preparation and NodusFormer's C++/CUDA ferminet_cpp engine."""

from __future__ import annotations

import dataclasses
import inspect
import json
from typing import Any, Optional, Sequence

import numpy as np
from pyscf import dft
from pyscf import gto

from nodusformer_fde.fde_advanced import FDEPolarizableData
from nodusformer_fde.fde_advanced import PseudobondCappedFDESystem
from nodusformer_fde.fde_advanced import SpinPolarizedFDEBundle
from nodusformer_fde.fde_advanced import build_pseudobond_capped_fde_system
from nodusformer_fde.fde_advanced import build_spin_polarized_fde_from_pyscf
from nodusformer_fde.fde_advanced import run_self_consistent_fat_vmc
from nodusformer_fde.fde_pyscf import FDEGridMetadata
from nodusformer_fde.fde_pyscf import FDEPotentialData
from nodusformer_fde.fde_pyscf import build_fde_grid_from_pyscf
from nodusformer_fde.fde_pyscf import compute_auto_box
from nodusformer_fde.fde_pyscf import compute_linearized_fde_const_energy
from nodusformer_fde.fde_smooth import FDESmoothPotentialData
from nodusformer_fde.fde_smooth import build_smooth_fde_from_pyscf


def _import_ferminet_cpp() -> Any:
  """Imports NodusFormer's C++/CUDA pybind11 extension ``ferminet_cpp``."""
  try:
    import ferminet_cpp  # type: ignore[import-not-found]
  except ImportError as exc:
    raise ImportError(
        "Could not import NodusFormer C++/CUDA extension 'ferminet_cpp'. "
        "Ensure build_cuda/python is on PYTHONPATH."
    ) from exc
  return ferminet_cpp


@dataclasses.dataclass
class NodusFDESystemBundle:
  """Structured bundle connecting PySCF FDE preparation to NodusFormer C++/CUDA.

  Supports both attribute access (``bundle.system_A``, ``bundle.fde_spec``,
  ``bundle.scf_wf_A``, ``bundle.metadata``, ``bundle.const_terms``) and 5-tuple
  unpacking ``(system_A, fde_spec, scf_wf_A, metadata, const_terms) = bundle``.

  Attributes:
    system_A: ``ferminet_cpp.SystemSpec`` containing ONLY active subsystem A
      nuclei (in Bohr) and active electron spin counts ``nelec_A``.
    fde_spec: ``ferminet_cpp.FDEPotentialSpec`` holding the 3D embedding grid
      (trilinear or ``C^2`` cubic B-spline + ``erf+Dip+u_sr`` + ``16^3`` macro),
      optional spin-polarized beta grid, optional Mutual Thole + CP polarizable
      sites, and optional ``const_energy`` offset.
    scf_wf_A: ``ferminet_cpp.ScfWavefunction`` evaluating localized ``mo_A``
      (restricted or unrestricted ``(mo_A_alpha, mo_A_beta)``) at active
      subsystem A electron positions.
    metadata: ``FDEGridMetadata`` diagnostic and 1-RDM bundle from PySCF (or
      ``None`` for specialized open-shell / pseudobond bundles).
    const_terms: Dictionary of linearized non-double-counted FDE constant energy
      terms from ``compute_linearized_fde_const_energy`` (empty ``{}`` when not
      requested).
    ao_basis_super: ``ferminet_cpp.AOBasis`` for ``super_mol`` (or ``mol_A_capped``).
    fde_data: Pure-NumPy ``FDEPotentialData`` mirror of ``fde_spec``.
    smooth_data: Optional ``FDESmoothPotentialData`` mirror for ``C^2`` smooth FDE.
    polarizable_data: Optional ``FDEPolarizableData`` for Mutual Thole PE + CP.
    spin_bundle: Optional ``SpinPolarizedFDEBundle`` for open-shell UKS FDE.
    pseudobond_system: Optional ``PseudobondCappedFDESystem`` for ``C_cap`` FDE.
    custom_ecps: Optional dict mapping custom atom symbols (e.g. ``"C_cap"``) to
      ``ferminet_cpp.ECPAtomSpec`` instances.
  """

  system_A: Any
  fde_spec: Any
  scf_wf_A: Any
  metadata: Optional[FDEGridMetadata]
  const_terms: dict[str, float]
  ao_basis_super: Any = None
  fde_data: Optional[FDEPotentialData] = None
  smooth_data: Optional[FDESmoothPotentialData] = None
  polarizable_data: Optional[FDEPolarizableData] = None
  spin_bundle: Optional[SpinPolarizedFDEBundle] = None
  pseudobond_system: Optional[PseudobondCappedFDESystem] = None
  custom_ecps: Optional[dict[str, Any]] = None

  def __iter__(self):
    yield self.system_A
    yield self.fde_spec
    yield self.scf_wf_A
    yield self.metadata
    yield self.const_terms

  def __len__(self) -> int:
    return 5

  def __getitem__(self, idx: int) -> Any:
    return (
        self.system_A,
        self.fde_spec,
        self.scf_wf_A,
        self.metadata,
        self.const_terms,
    )[idx]


def extract_pyscf_shells(mol: gto.Mole) -> list[dict[str, Any]]:
  """Extracts shell parameters from a PySCF ``gto.Mole`` in Bohr."""
  if not getattr(mol, "_built", False):
    mol.build()

  is_cart = bool(getattr(mol, "cart", False))
  shells: list[dict[str, Any]] = []
  for ib in range(mol.nbas):
    ia = int(mol.bas_atom(ib))
    center_bohr = np.ascontiguousarray(mol.atom_coord(ia), dtype=np.float64)
    l = int(mol.bas_angular(ib))
    n_prim = int(mol.bas_nprim(ib))
    n_ctr = int(mol.bas_nctr(ib))
    exponents = np.ascontiguousarray(mol.bas_exp(ib), dtype=np.float64)
    ctr_coeffs = np.ascontiguousarray(mol.bas_ctr_coeff(ib), dtype=np.float64)
    ptr_coeff = int(mol._bas[ib, gto.PTR_COEFF])
    bas_env_coeffs = np.ascontiguousarray(
        mol._env[ptr_coeff : ptr_coeff + n_prim * n_ctr].reshape(n_ctr, n_prim).T,
        dtype=np.float64,
    )
    shells.append({
        "atom_idx": ia,
        "center_bohr": center_bohr,
        "l": l,
        "n_prim": n_prim,
        "n_ctr": n_ctr,
        "exponents": exponents,
        "ctr_coeffs": ctr_coeffs,
        "bas_env_coeffs": bas_env_coeffs,
        "is_cartesian": is_cart,
    })
  return shells


def _probe_add_shell_convention(fcpp: Any) -> str:
  """Detects ``ferminet_cpp.AOBasis`` shell-coefficient convention once at runtime."""
  cached = getattr(_probe_add_shell_convention, "_cached", None)
  if cached is not None:
    return cached

  ref_mol = gto.M(atom="H 0 0 0", basis="6-31g", unit="Bohr", verbose=0)
  sh0 = extract_pyscf_shells(ref_mol)[0]
  pt = np.array([[0.35, -0.25, 0.50]], dtype=np.float64)
  ref_val = float(ref_mol.eval_gto("GTOval_sph", pt)[0, 0])

  ang_s = 1.0 / np.sqrt(4.0 * np.pi)
  candidates = {
      "ctr_raw": sh0["ctr_coeffs"],
      "bas_env": sh0["bas_env_coeffs"],
      "fully_norm": sh0["bas_env_coeffs"] * ang_s,
  }

  best_mode = "bas_env"
  best_err = float("inf")
  for mode, _ in candidates.items():
    try:
      basis = _construct_ao_basis_with_mode(fcpp, [sh0], False, mode)
      ao_val = float(np.asarray(basis.eval_ao(pt))[0, 0])
      err = abs(ao_val - ref_val)
      if err < best_err:
        best_err = err
        best_mode = mode
    except Exception:  # pylint: disable=broad-except
      continue

  if best_err > 1e-10:
    raise RuntimeError(
        f"Failed to match ferminet_cpp.AOBasis against PySCF eval_gto "
        f"(best error {best_err:.3e} with mode {best_mode!r})."
    )
  setattr(_probe_add_shell_convention, "_cached", best_mode)
  return best_mode


def _call_add_shell(
    basis: Any,
    center_bohr: np.ndarray,
    l: int,
    exponents: np.ndarray,
    coeffs_2d: np.ndarray,
    is_cartesian: bool,
    atom_idx: int = 0,
) -> None:
  """Invokes ``basis.add_shell(...)`` accommodating minor pybind11 signature variants."""
  center_list = [float(center_bohr[0]), float(center_bohr[1]), float(center_bohr[2])]
  exp_arr = np.ascontiguousarray(exponents, dtype=np.float64)
  _, n_ctr = coeffs_2d.shape
  coeff_2d = np.ascontiguousarray(coeffs_2d, dtype=np.float64)
  coeff_1d = np.ascontiguousarray(coeffs_2d.reshape(-1), dtype=np.float64)

  for args in (
      (center_list, int(l), exp_arr, coeff_2d, bool(is_cartesian)),
      (center_list, int(l), exp_arr, coeff_2d),
      (int(atom_idx), center_list, int(l), exp_arr, coeff_2d, bool(is_cartesian)),
  ):
    try:
      basis.add_shell(*args)
      return
    except TypeError:
      continue
    except ValueError:
      break

  for ic in range(n_ctr):
    c_col = np.ascontiguousarray(coeff_2d[:, ic], dtype=np.float64)
    added = False
    for args in (
        (center_list, int(l), exp_arr, c_col, bool(is_cartesian)),
        (center_list, int(l), exp_arr, c_col),
        (int(atom_idx), center_list, int(l), exp_arr, c_col, bool(is_cartesian)),
    ):
      try:
        basis.add_shell(*args)
        added = True
        break
      except TypeError:
        continue
    if not added:
      basis.add_shell(center_list, int(l), exp_arr, coeff_1d, int(n_ctr), bool(is_cartesian))
      return


def _construct_ao_basis_with_mode(
    fcpp: Any,
    shells: Sequence[dict[str, Any]],
    is_cartesian: bool,
    coeff_mode: str,
) -> Any:
  """Builds ``ferminet_cpp.AOBasis`` from extracted shell dicts under ``coeff_mode``."""
  try:
    basis = fcpp.AOBasis(cartesian=bool(is_cartesian))
  except TypeError:
    try:
      basis = fcpp.AOBasis(bool(is_cartesian))
    except TypeError:
      basis = fcpp.AOBasis()

  for sh in shells:
    l = int(sh["l"])
    if coeff_mode == "ctr_raw":
      coeffs = sh["ctr_coeffs"]
    elif coeff_mode == "bas_env":
      coeffs = sh["bas_env_coeffs"]
    elif coeff_mode == "fully_norm":
      if l == 0:
        ang = 1.0 / np.sqrt(4.0 * np.pi)
      elif l == 1:
        ang = np.sqrt(3.0 / (4.0 * np.pi))
      else:
        ang = 1.0
      coeffs = sh["bas_env_coeffs"] * ang
    else:
      raise ValueError(f"Unknown coeff_mode: {coeff_mode!r}")

    _call_add_shell(
        basis,
        sh["center_bohr"],
        l,
        sh["exponents"],
        coeffs,
        is_cartesian,
        atom_idx=int(sh["atom_idx"]),
    )
  return basis


def pyscf_mol_to_nodus_ao_basis(mol: gto.Mole) -> Any:
  """Converts an arbitrary PySCF ``gto.Mole`` into a ``ferminet_cpp.AOBasis``."""
  if not getattr(mol, "_built", False):
    mol.build()
  fcpp = _import_ferminet_cpp()
  shells = extract_pyscf_shells(mol)
  is_cart = bool(getattr(mol, "cart", False))
  basis = fcpp.AOBasis(cartesian=is_cart)
  for sh in shells:
    center_list = [
        float(sh["center_bohr"][0]),
        float(sh["center_bohr"][1]),
        float(sh["center_bohr"][2]),
    ]
    basis.add_shell(
        center_list,
        int(sh["l"]),
        sh["exponents"],
        sh["bas_env_coeffs"],
        cartesian=is_cart,
        coeff_mode="bas_env",
        atom_idx=int(sh["atom_idx"]),
    )

  nao_cpp = int(basis.nao() if callable(getattr(basis, "nao", None)) else basis.nao)
  nao_expected = int(mol.nao_cart() if is_cart else mol.nao_nr())
  if nao_cpp != nao_expected:
    raise RuntimeError(
        f"Constructed AOBasis has nao={nao_cpp}, expected {nao_expected} from PySCF."
    )
  return basis


def build_nodus_system_spec(
    mol: gto.Mole,
    atom_idx_A: Sequence[int],
    nelec_A: tuple[int, int],
    *,
    symbol_overrides: Optional[dict[int, str]] = None,
) -> Any:
  """Builds ``ferminet_cpp.SystemSpec`` for active subsystem A in Bohr."""
  if not getattr(mol, "_built", False):
    mol.build()
  fcpp = _import_ferminet_cpp()

  atoms_A = []
  for ia in atom_idx_A:
    ia_int = int(ia)
    pure_sym = str(mol.atom_pure_symbol(ia_int))
    sym = (
        str(symbol_overrides[ia_int])
        if symbol_overrides is not None and ia_int in symbol_overrides
        else pure_sym
    )
    coord = np.asarray(mol.atom_coord(ia_int), dtype=np.float64)
    z_charge = float(mol.atom_charge(ia_int))
    z_nuc = int(gto.charge(pure_sym))
    n_core = max(0, int(round(z_nuc - z_charge)))
    atoms_A.append(
        fcpp.Atom(
            sym,
            z_nuc,
            [float(coord[0]), float(coord[1]), float(coord[2])],
            z_charge,
            n_core,
        )
    )
  return fcpp.SystemSpec(atoms_A, [int(nelec_A[0]), int(nelec_A[1])])


def attach_polarizable_to_fde_spec(
    fde_spec: Any,
    pol_data: FDEPolarizableData,
) -> Any:
  """Attaches Mutual Thole PE + Casimir-Polder parameters to ``fde_spec``."""
  n_pol = int(pol_data.pol_alpha.shape[0])
  pol_coords = np.ascontiguousarray(pol_data.pol_coords, dtype=np.float64).reshape((n_pol, 3))
  pol_alpha = np.ascontiguousarray(pol_data.pol_alpha, dtype=np.float64).reshape((n_pol,))
  pol_mu = np.ascontiguousarray(pol_data.pol_mu_induced_mean, dtype=np.float64).reshape((n_pol, 3))
  pol_e_mean = (
      np.ascontiguousarray(pol_data.pol_E_mean, dtype=np.float64).reshape((n_pol, 3))
      if pol_data.pol_E_mean is not None
      else None
  )
  r_atoms_A = (
      np.ascontiguousarray(pol_data.r_atoms_A, dtype=np.float64).reshape((-1, 3))
      if pol_data.r_atoms_A is not None
      else None
  )
  z_atoms_A = (
      np.ascontiguousarray(pol_data.z_atoms_A, dtype=np.float64).reshape((-1,))
      if pol_data.z_atoms_A is not None
      else None
  )
  fde_spec.set_polarizable(
      pol_coords=pol_coords,
      pol_alpha=pol_alpha,
      pol_mu_induced_mean=pol_mu,
      pol_E_mean=pol_e_mean,
      pol_thole_a=float(pol_data.pol_thole_a),
      pol_cp_factor=float(pol_data.pol_cp_factor),
      pol_self_energy=float(pol_data.pol_self_energy),
      r_atoms_A=r_atoms_A,
      z_atoms_A=z_atoms_A,
  )
  return fde_spec


def make_nodus_smooth_fde_spec(
    smooth_data: FDESmoothPotentialData,
    *,
    n_alpha: int = -1,
    const_energy: Optional[float] = None,
    polarizable: Optional[FDEPolarizableData] = None,
) -> Any:
  """Constructs a ``C^2`` smooth ``ferminet_cpp.FDEPotentialSpec.from_smooth(...)``."""
  fcpp = _import_ferminet_cpp()
  bs_alpha = np.ascontiguousarray(smooth_data.bspline_coeffs_3d, dtype=np.float64)
  bs_beta = (
      np.ascontiguousarray(smooth_data.bspline_coeffs_beta_3d, dtype=np.float64)
      if smooth_data.bspline_coeffs_beta_3d is not None
      else None
  )
  origin_arr = np.ascontiguousarray(smooth_data.box_origin, dtype=np.float64)
  spacings_arr = np.ascontiguousarray(smooth_data.spacings, dtype=np.float64)

  n_near = int(smooth_data.near_Z_B.shape[0])
  if n_near > 0:
    near_r = np.ascontiguousarray(smooth_data.near_r_B, dtype=np.float64).reshape((n_near, 3))
    near_z = np.ascontiguousarray(smooth_data.near_Z_B, dtype=np.float64).reshape((n_near,))
    near_q = np.ascontiguousarray(smooth_data.near_q_cons, dtype=np.float64).reshape((n_near,))
    near_mu = (
        np.ascontiguousarray(smooth_data.near_mu_cons, dtype=np.float64).reshape((n_near, 3))
        if smooth_data.near_mu_cons is not None and smooth_data.near_mu_cons.size > 0
        else None
    )
  else:
    near_r = None
    near_z = None
    near_q = None
    near_mu = None

  # Extract unpadded [0, R_core] knots (C++ FDEEvaluator adds Catmull-Rom padding internally!)
  cs = smooth_data.core_splines
  if (
      n_near > 0
      and cs is not None
      and cs.u_sr_table is not None
      and cs.u_sr_table.shape[0] > 0
      and cs.n_knots > 0
  ):
    if cs.u_sr_table.shape[1] == cs.n_knots + 3:
      u_sr_unpadded = np.ascontiguousarray(
          cs.u_sr_table[:, 1 : 1 + cs.n_knots], dtype=np.float64
      )
    elif cs.u_sr_table.shape[1] == cs.n_knots:
      u_sr_unpadded = np.ascontiguousarray(cs.u_sr_table, dtype=np.float64)
    else:
      raise ValueError(
          f"Unexpected core_splines.u_sr_table shape {cs.u_sr_table.shape} for n_knots={cs.n_knots}"
      )
    near_sp_idx = np.ascontiguousarray(cs.species_idx, dtype=np.int32).reshape((n_near,))
    u_sr_rc = np.ascontiguousarray(cs.species_r_core, dtype=np.float64)
  else:
    u_sr_unpadded = None
    near_sp_idx = None
    u_sr_rc = None

  has_macro = (
      smooth_data.macro_v_3d is not None
      and smooth_data.macro_v_3d.size > 0
      and np.any(smooth_data.macro_v_3d != 0.0)
  )
  macro_v = (
      np.ascontiguousarray(smooth_data.macro_v_3d, dtype=np.float64) if has_macro else None
  )
  macro_orig = (
      np.ascontiguousarray(smooth_data.macro_origin, dtype=np.float64) if has_macro else None
  )
  macro_sp = (
      np.ascontiguousarray(smooth_data.macro_spacings, dtype=np.float64) if has_macro else None
  )

  c_val = float(smooth_data.const_energy if const_energy is None else const_energy)
  spec = fcpp.FDEPotentialSpec.from_smooth(
      bspline_coeffs_3d=bs_alpha,
      box_origin=origin_arr,
      spacings=spacings_arr,
      near_r_B=near_r,
      near_Z_B=near_z,
      near_q_cons=near_q,
      near_mu_cons=near_mu,
      omega_split=float(smooth_data.omega_split),
      taper_margin_bohr=float(smooth_data.taper_margin_bohr),
      near_species_idx=near_sp_idx,
      u_sr_table=u_sr_unpadded,
      u_sr_r_cut=u_sr_rc,
      u_sr_table_beta=None,
      macro_v_3d=macro_v,
      macro_origin=macro_orig,
      macro_spacings=macro_sp,
      bspline_coeffs_beta_3d=bs_beta,
      n_alpha=int(n_alpha),
      const_energy=c_val,
  )
  if polarizable is not None:
    attach_polarizable_to_fde_spec(spec, polarizable)
  return spec


def make_nodus_fde_potential_spec(
    v_emb_3d: np.ndarray | FDEPotentialData | FDESmoothPotentialData,
    box_origin: Optional[np.ndarray] = None,
    spacings: Optional[np.ndarray] = None,
    r_atoms_B: Optional[np.ndarray] = None,
    q_eff_B: Optional[np.ndarray] = None,
    const_energy: Optional[float] = None,
    *,
    v_emb_beta_3d: Optional[np.ndarray] = None,
    n_alpha: int = -1,
    polarizable: Optional[FDEPolarizableData] = None,
) -> Any:
  """Constructs a validated ``ferminet_cpp.FDEPotentialSpec`` (legacy or smooth)."""
  if isinstance(v_emb_3d, FDESmoothPotentialData):
    return make_nodus_smooth_fde_spec(
        v_emb_3d,
        n_alpha=n_alpha,
        const_energy=const_energy,
        polarizable=polarizable,
    )

  if isinstance(v_emb_3d, FDEPotentialData):
    d = v_emb_3d
    v_arr = np.ascontiguousarray(d.v_emb_3d, dtype=np.float64)
    origin_arr = np.ascontiguousarray(d.box_origin, dtype=np.float64)
    spacings_arr = np.ascontiguousarray(d.spacings, dtype=np.float64)
    q_arr = np.ascontiguousarray(d.q_eff_B, dtype=np.float64).reshape(-1)
    r_arr = np.ascontiguousarray(d.r_atoms_B, dtype=np.float64).reshape((q_arr.shape[0], 3))
    c_val = float(d.const_energy if const_energy is None else const_energy)
    beta_use = v_emb_beta_3d if v_emb_beta_3d is not None else d.v_emb_beta_3d
  else:
    if box_origin is None or spacings is None or r_atoms_B is None or q_eff_B is None:
      raise ValueError(
          "box_origin, spacings, r_atoms_B, and q_eff_B are required when passing raw v_emb_3d."
      )
    v_arr = np.ascontiguousarray(v_emb_3d, dtype=np.float64)
    origin_arr = np.ascontiguousarray(box_origin, dtype=np.float64)
    spacings_arr = np.ascontiguousarray(spacings, dtype=np.float64)
    q_arr = np.ascontiguousarray(q_eff_B, dtype=np.float64).reshape(-1)
    r_arr = np.ascontiguousarray(r_atoms_B, dtype=np.float64).reshape((q_arr.shape[0], 3))
    c_val = 0.0 if const_energy is None else float(const_energy)
    beta_use = v_emb_beta_3d

  fcpp = _import_ferminet_cpp()
  beta_arr = (
      np.ascontiguousarray(beta_use, dtype=np.float64) if beta_use is not None else None
  )
  spec = fcpp.FDEPotentialSpec(
      v_arr,
      origin_arr,
      spacings_arr,
      r_arr,
      q_arr,
      c_val,
      v_emb_beta_3d=beta_arr,
      n_alpha=int(n_alpha),
  )
  if polarizable is not None:
    attach_polarizable_to_fde_spec(spec, polarizable)
  return spec


def _resolve_const_energy_flag(
    include_const_energy: bool | str | None,
    const_terms: dict[str, float],
) -> float:
  if include_const_energy is False or include_const_energy is None:
    return 0.0
  if include_const_energy is True or include_const_energy == "fixed_env":
    return float(const_terms["const_energy_fixed_env"])
  if include_const_energy == "with_env":
    return float(const_terms["const_energy_with_env"])
  raise ValueError(
      f"Invalid include_const_energy={include_const_energy!r}; expected "
      "False, True, 'fixed_env', or 'with_env'."
  )


def build_nodus_fde_system(
    super_mol: gto.Mole,
    atom_idx_A: Sequence[int],
    *,
    box_origin: Optional[np.ndarray] = None,
    box_lengths: Optional[np.ndarray] = None,
    box_padding: float = 6.0,
    grid_shape: tuple[int, int, int] = (80, 80, 80),
    xc_code: str = "PBE,PBE",
    ke_code: str = "GGA_K_REVAPBE,",
    xc_scf: Optional[str] = None,
    xc_nad: Optional[str] = None,
    pop_threshold: float = 0.5,
    pop_method: str = "mulliken",
    far_field_charges: str = "conserved",
    chunk_size: int = 8000,
    mf: Optional[dft.rks.RKS] = None,
    ablation_mode: str = "full",
    divergence_method: str = "analytical",
    es_method: str = "int1e_grids",
    auxbasis: Optional[str | dict[str, Any]] = None,
    density_fit: bool | str = "auto",
    rks_level_shift: float = 0.0,
    max_chunk_mem_mb: float = 512.0,
    use_gpu4pyscf: bool = False,
    gpu_id: Optional[int] = None,
    near_ao_cutoff_bohr: Optional[float] = 5.5,
    near_es_cutoff_bohr: Optional[float] = 5.5,
    use_smooth: bool = False,
    omega_split: float = 1.2,
    taper_margin_bohr: float = 0.60,
    polarizable_data: Optional[FDEPolarizableData] = None,
    include_const_energy: bool | str = False,
    const_grid_level: int = 3,
    compute_const_terms: bool = True,
) -> NodusFDESystemBundle:
  """Runs PySCF FDE setup and constructs NodusFormer C++/CUDA FDE objects."""
  if not getattr(super_mol, "_built", False):
    super_mol.build()

  if box_origin is None or box_lengths is None:
    auto_origin, auto_lengths = compute_auto_box(
        super_mol, atom_idx_A, padding=box_padding
    )
    use_origin = auto_origin if box_origin is None else np.asarray(box_origin, dtype=np.float64)
    use_lengths = auto_lengths if box_lengths is None else np.asarray(box_lengths, dtype=np.float64)
  else:
    use_origin = np.asarray(box_origin, dtype=np.float64)
    use_lengths = np.asarray(box_lengths, dtype=np.float64)

  if use_smooth:
    smooth_data, metadata, const_terms_sm = build_smooth_fde_from_pyscf(
        super_mol,
        atom_idx_A,
        box_origin=use_origin,
        box_lengths=use_lengths,
        grid_shape=grid_shape,
        xc_scf=xc_scf if xc_scf is not None else xc_code,
        xc_nad=xc_nad if xc_nad is not None else ("PBE,PBE" if xc_scf is not None else xc_code),
        ke_nad=ke_code,
        omega_split=omega_split,
        taper_margin_bohr=taper_margin_bohr,
        near_ao_cutoff_bohr=near_ao_cutoff_bohr,
        es_method=es_method,
        mf=mf,
        use_gpu4pyscf=use_gpu4pyscf,
        gpu_id=gpu_id,
        include_const_energy=include_const_energy,
    )
    mo_A = metadata.mo_A
    v_emb_3d = metadata.v_es_B_3d + metadata.v_nad_xc_3d + metadata.v_nad_ke_3d
    origin_np = smooth_data.box_origin
    spacings_np = smooth_data.spacings
    r_atoms_B = smooth_data.r_atoms_B_all
    q_eff_B = smooth_data.q_cons_B_all
    const_terms = const_terms_sm if (compute_const_terms or include_const_energy) else {}
    const_energy_val = _resolve_const_energy_flag(include_const_energy, const_terms_sm)
    smooth_data.const_energy = const_energy_val
    fde_data = FDEPotentialData(
        v_emb_3d=v_emb_3d,
        box_origin=origin_np,
        spacings=spacings_np,
        r_atoms_B=r_atoms_B,
        q_eff_B=q_eff_B,
        const_energy=const_energy_val,
        mu_eff_B=metadata.mu_b_cons,
        z_atoms_B=metadata.z_atoms_B,
    )
  else:
    (
        mo_A,
        v_emb_3d,
        origin_np,
        spacings_np,
        r_atoms_B,
        q_eff_B,
        metadata,
    ) = build_fde_grid_from_pyscf(
        mol=super_mol,
        atom_idx_A=atom_idx_A,
        box_origin=use_origin,
        box_lengths=use_lengths,
        grid_shape=grid_shape,
        xc_code=xc_code,
        ke_code=ke_code,
        pop_threshold=pop_threshold,
        pop_method=pop_method,
        far_field_charges=far_field_charges,
        chunk_size=chunk_size,
        mf=mf,
        return_metadata=True,
        ablation_mode=ablation_mode,
        divergence_method=divergence_method,
        es_method=es_method,
        auxbasis=auxbasis,
        density_fit=density_fit,
        rks_level_shift=rks_level_shift,
        max_chunk_mem_mb=max_chunk_mem_mb,
        use_gpu4pyscf=use_gpu4pyscf,
        gpu_id=gpu_id,
        xc_scf=xc_scf,
        xc_nad=xc_nad,
        near_ao_cutoff_bohr=near_ao_cutoff_bohr,
        near_es_cutoff_bohr=near_es_cutoff_bohr,
    )

    fde_data = FDEPotentialData(
        v_emb_3d=v_emb_3d,
        box_origin=origin_np,
        spacings=spacings_np,
        r_atoms_B=r_atoms_B,
        q_eff_B=q_eff_B,
        const_energy=0.0,
        mu_eff_B=metadata.mu_b_cons,
        z_atoms_B=metadata.z_atoms_B,
    )

    need_const = bool(compute_const_terms) or bool(include_const_energy)
    if need_const:
      const_terms = compute_linearized_fde_const_energy(
          super_mol,
          metadata,
          fde_data,
          xc_code=metadata.xc_nad if xc_nad is not None or xc_scf is not None else xc_code,
          ke_code=ke_code,
          grid_level=const_grid_level,
          density_fit=density_fit,
          max_chunk_mem_mb=max_chunk_mem_mb,
      )
    else:
      const_terms = {}

    const_energy_val = _resolve_const_energy_flag(include_const_energy, const_terms)
    fde_data.const_energy = const_energy_val
    smooth_data = None

  fcpp = _import_ferminet_cpp()
  system_A = build_nodus_system_spec(super_mol, metadata.atom_idx_A, metadata.nelec_A)
  ao_basis_super = pyscf_mol_to_nodus_ao_basis(super_mol)
  mo_A_contig = np.ascontiguousarray(mo_A, dtype=np.float64)
  scf_wf_A = fcpp.ScfWavefunction(system_A, ao_basis_super, mo_A_contig)

  if smooth_data is not None:
    fde_spec = make_nodus_smooth_fde_spec(
        smooth_data,
        const_energy=const_energy_val,
        polarizable=polarizable_data,
    )
  else:
    fde_spec = make_nodus_fde_potential_spec(
        fde_data,
        const_energy=const_energy_val,
        polarizable=polarizable_data,
    )

  return NodusFDESystemBundle(
      system_A=system_A,
      fde_spec=fde_spec,
      scf_wf_A=scf_wf_A,
      metadata=metadata,
      const_terms=const_terms,
      ao_basis_super=ao_basis_super,
      fde_data=fde_data,
      smooth_data=smooth_data,
      polarizable_data=polarizable_data,
  )


def build_nodus_smooth_fde_system(
    super_mol: gto.Mole,
    atom_idx_A: Sequence[int],
    *,
    box_padding: float = 6.0,
    grid_shape: tuple[int, int, int] = (48, 48, 48),
    xc_scf: str = "PBE0",
    xc_nad: str = "PBE,PBE",
    ke_code: str = "GGA_K_REVAPBE,",
    omega_split: float = 1.2,
    taper_margin_bohr: float = 0.60,
    es_method: str = "auto",
    polarizable_data: Optional[FDEPolarizableData] = None,
    include_const_energy: bool | str = False,
    **kwargs: Any,
) -> NodusFDESystemBundle:
  """Builds a Tier-1 smooth ``C^2`` B-spline + ``erf+Dip+u_sr`` + ``16^3`` macro FDE system."""
  return build_nodus_fde_system(
      super_mol,
      atom_idx_A,
      box_padding=box_padding,
      grid_shape=grid_shape,
      xc_scf=xc_scf,
      xc_nad=xc_nad,
      ke_code=ke_code,
      use_smooth=True,
      omega_split=omega_split,
      taper_margin_bohr=taper_margin_bohr,
      es_method=es_method,
      polarizable_data=polarizable_data,
      include_const_energy=include_const_energy,
      **kwargs,
  )


def build_nodus_spin_polarized_fde_system(
    super_mol: gto.Mole,
    atom_idx_A: Sequence[int],
    *,
    box_origin: Optional[np.ndarray] = None,
    box_lengths: Optional[np.ndarray] = None,
    box_padding: float = 6.0,
    grid_shape: tuple[int, int, int] = (40, 40, 40),
    xc_scf: str = "PBE0",
    xc_nad: str = "PBE,PBE",
    ke_nad: str = "GGA_K_REVAPBE,",
    pop_threshold: float = 0.5,
    divergence_method: str = "analytical",
    es_method: str = "auto",
    use_smooth: bool = True,
    omega_split: float = 1.2,
    taper_margin_bohr: float = 0.60,
    const_energy: float = 0.0,
    polarizable_data: Optional[FDEPolarizableData] = None,
    mf: Optional[Any] = None,
) -> NodusFDESystemBundle:
  """Builds an Open-Shell Spin-Polarized UKS FDE system for NodusFormer C++/CUDA."""
  if not getattr(super_mol, "_built", False):
    super_mol.build()

  (mo_A_alpha, mo_A_beta), _, nspins_A, spin_bundle = build_spin_polarized_fde_from_pyscf(
      super_mol,
      atom_idx_A,
      box_origin=box_origin,
      box_lengths=box_lengths,
      box_padding=box_padding,
      grid_shape=grid_shape,
      xc_scf=xc_scf,
      xc_nad=xc_nad,
      ke_nad=ke_nad,
      pop_threshold=pop_threshold,
      divergence_method=divergence_method,
      es_method=es_method,
      mf=mf,
      build_smooth=use_smooth,
      omega_split=omega_split,
      taper_margin_bohr=taper_margin_bohr,
      return_metadata=True,
  )

  fcpp = _import_ferminet_cpp()
  system_A = build_nodus_system_spec(super_mol, spin_bundle.atom_idx_A, nspins_A)
  ao_basis_super = pyscf_mol_to_nodus_ao_basis(super_mol)
  scf_wf_A = fcpp.ScfWavefunction(
      system_A,
      ao_basis_super,
      np.ascontiguousarray(mo_A_alpha, dtype=np.float64),
      np.ascontiguousarray(mo_A_beta, dtype=np.float64),
  )

  spin_bundle.fde_data.const_energy = float(const_energy)
  if use_smooth and spin_bundle.smooth_data is not None:
    spin_bundle.smooth_data.const_energy = float(const_energy)
    fde_spec = make_nodus_smooth_fde_spec(
        spin_bundle.smooth_data,
        n_alpha=int(nspins_A[0]),
        const_energy=float(const_energy),
        polarizable=polarizable_data,
    )
  else:
    fde_spec = make_nodus_fde_potential_spec(
        spin_bundle.fde_data,
        n_alpha=int(nspins_A[0]),
        const_energy=float(const_energy),
        polarizable=polarizable_data,
    )

  return NodusFDESystemBundle(
      system_A=system_A,
      fde_spec=fde_spec,
      scf_wf_A=scf_wf_A,
      metadata=None,
      const_terms={"const_energy_fixed_env": float(const_energy)},
      ao_basis_super=ao_basis_super,
      fde_data=spin_bundle.fde_data,
      smooth_data=spin_bundle.smooth_data,
      polarizable_data=polarizable_data,
      spin_bundle=spin_bundle,
  )


def make_nodus_c_cap_ecp_spec(symbol: str = "C_cap") -> Any:
  """Creates the calibrated 1-valence-electron ``C_cap`` spherical ``ECPAtomSpec``."""
  fcpp = _import_ferminet_cpp()
  return fcpp.ECPAtomSpec.make_link_atom_c_cap(
      symbol=str(symbol),
      core_electrons=2,
      ul_n=2,
      ul_alpha=1.55,
      ul_coeff=-0.92,
      s_n=2,
      s_alpha=2.75,
      s_coeff=11.80,
  )


def build_nodus_pseudobond_capped_system(
    super_mol: gto.Mole,
    atom_idx_A: Sequence[int],
    severed_bonds: Sequence[tuple[int, int]],
    *,
    active_charge: int = 0,
    active_spin: int = 0,
    active_basis: Optional[str | dict[str, Any]] = None,
    box_padding: float = 5.5,
    grid_shape: tuple[int, int, int] = (32, 32, 32),
    xc_scf: str = "PBE,PBE",
    xc_nad: str = "PBE,PBE",
    ke_nad: str = "GGA_K_REVAPBE,",
    covalent_host_cutoff_bohr: float = 2.4,
    use_smooth: bool = True,
    include_const_energy: bool = True,
    cap_symbol: str = "C_cap",
) -> NodusFDESystemBundle:
  """Builds a Tier-3 ``C_cap`` covalent link-atom + spherical ECP + FDE bundle."""
  pb = build_pseudobond_capped_fde_system(
      super_mol,
      atom_idx_A,
      severed_bonds,
      active_charge=active_charge,
      active_spin=active_spin,
      active_basis=active_basis,
      box_padding=box_padding,
      grid_shape=grid_shape,
      xc_scf=xc_scf,
      xc_nad=xc_nad,
      ke_nad=ke_nad,
      covalent_host_cutoff_bohr=covalent_host_cutoff_bohr,
      build_smooth=use_smooth,
  )

  n_real_A = len(atom_idx_A)
  n_tot_capped = pb.mol_A_capped.natm
  sym_overrides = {
      ia: str(cap_symbol) for ia in range(n_real_A, n_tot_capped)
  }

  fcpp = _import_ferminet_cpp()
  system_A = build_nodus_system_spec(
      pb.mol_A_capped,
      range(n_tot_capped),
      pb.nelec_A_capped,
      symbol_overrides=sym_overrides,
  )
  ao_basis_capped = pyscf_mol_to_nodus_ao_basis(pb.mol_A_capped)
  scf_wf_A = fcpp.ScfWavefunction(
      system_A,
      ao_basis_capped,
      np.ascontiguousarray(pb.mo_A_capped, dtype=np.float64),
  )

  c_val = float(pb.const_energy) if include_const_energy else 0.0
  if use_smooth and pb.smooth_data is not None:
    pb.smooth_data.const_energy = c_val
    fde_spec = make_nodus_smooth_fde_spec(pb.smooth_data, const_energy=c_val)
  else:
    pb.fde_data.const_energy = c_val
    fde_spec = make_nodus_fde_potential_spec(pb.fde_data, const_energy=c_val)

  custom_ecps = {str(cap_symbol): make_nodus_c_cap_ecp_spec(symbol=str(cap_symbol))}
  return NodusFDESystemBundle(
      system_A=system_A,
      fde_spec=fde_spec,
      scf_wf_A=scf_wf_A,
      metadata=None,
      const_terms={"const_energy_with_env": float(pb.const_energy)},
      ao_basis_super=ao_basis_capped,
      fde_data=pb.fde_data,
      smooth_data=pb.smooth_data,
      pseudobond_system=pb,
      custom_ecps=custom_ecps,
  )


def run_nodus_self_consistent_fat_vmc(
    mol_A: gto.Mole,
    mol_B: gto.Mole,
    trainer: Any,
    *,
    n_macro_cycles: int = 2,
    steps_per_macro: int = 40,
    pretrain_steps: int = 60,
    burn_in_steps: int = 30,
    re_burn_in_steps: int = 10,
    xc_scf: str = "PBE0",
    xc_nad: str = "PBE,PBE",
    ke_nad: str = "GGA_K_REVAPBE,",
    use_vv10: bool = True,
    use_smooth: bool = True,
    grid_shape: tuple[int, int, int] = (32, 32, 32),
    box_padding: float = 5.0,
    dm_damp: float = 0.25,
    initialize_trainer: bool = True,
) -> dict[str, Any]:
  """Runs 2-macro-cycle ``GpuTrainer <-> FaT-PBE0`` relaxation with ``.update_fde``."""
  if not getattr(mol_A, "_built", False):
    mol_A.build()
  fcpp = _import_ferminet_cpp()
  system_A = build_nodus_system_spec(mol_A, range(mol_A.natm), mol_A.nelec)
  ao_basis_A = pyscf_mol_to_nodus_ao_basis(mol_A)

  def _scf_builder(mo_A: np.ndarray) -> Any:
    return fcpp.ScfWavefunction(
        system_A, ao_basis_A, np.ascontiguousarray(mo_A, dtype=np.float64)
    )

  return run_self_consistent_fat_vmc(
      mol_A=mol_A,
      mol_B=mol_B,
      trainer=trainer,
      make_fde_spec_fn=make_nodus_fde_potential_spec,
      n_macro_cycles=n_macro_cycles,
      steps_per_macro=steps_per_macro,
      pretrain_steps=pretrain_steps,
      burn_in_steps=burn_in_steps,
      re_burn_in_steps=re_burn_in_steps,
      xc_scf=xc_scf,
      xc_nad=xc_nad,
      ke_nad=ke_nad,
      use_vv10=use_vv10,
      use_smooth=use_smooth,
      grid_shape=grid_shape,
      box_padding=box_padding,
      dm_damp=dm_damp,
      initialize_trainer=initialize_trainer,
      scf_wf_builder=_scf_builder,
  )


def build_nodus_config_for_subsystem_A(
    bundle: NodusFDESystemBundle,
    *,
    batch_size: int = 1024,
    network_type: str = "ferminet",
    hidden_dims: Sequence[tuple[int, int]] = ((64, 16), (64, 16)),
    psiformer_layers: int = 2,
    psiformer_heads: int = 4,
    psiformer_heads_dim: int = 32,
    psiformer_mlp_dims: Sequence[int] = (128,),
    determinants: int = 4,
    envelope: str = "isotropic",
    jastrow: str = "default",
    optimizer: str = "kfac",
    lr: float = 0.02,
    pretrain_iterations: int = 100,
    burn_in: int = 50,
    mcmc_steps: int = 10,
    iterations: int = 100,
    overrides: Optional[dict[str, Any]] = None,
) -> Any:
  """Builds a ``ferminet_cpp.FermiNetConfig`` configured for active subsystem A."""
  fcpp = _import_ferminet_cpp()
  sys_A = bundle.system_A

  mol_json = []
  for atom in sys_A.atoms:
    coords = list(atom.coords)
    mol_json.append({
        "symbol": str(atom.symbol),
        "atomic_number": int(atom.atomic_number),
        "charge": float(atom.charge),
        "core_electrons": int(atom.core_electrons),
        "coords": [float(coords[0]), float(coords[1]), float(coords[2])],
    })

  cfg_dict: dict[str, Any] = {
      "batch_size": int(batch_size),
      "system": {
          "electrons": [int(sys_A.nspins[0]), int(sys_A.nspins[1])],
          "ndim": 3,
          "units": "bohr",
          "molecule": mol_json,
      },
      "mcmc": {
          "burn_in": int(burn_in),
          "steps": int(mcmc_steps),
          "init_width": 0.8,
          "move_width": 0.15,
          "kernel": "rwmh",
      },
      "network": {
          "network_type": str(network_type),
          "determinants": int(determinants),
          "full_det": True,
          "envelope": str(envelope),
          "jastrow": str(jastrow),
          "ferminet": {
              "hidden_dims": [[int(h[0]), int(h[1])] for h in hidden_dims],
          },
          "psiformer": {
              "num_layers": int(psiformer_layers),
              "num_heads": int(psiformer_heads),
              "heads_dim": int(psiformer_heads_dim),
              "mlp_hidden_dims": [int(d) for d in psiformer_mlp_dims],
              "use_layer_norm": True,
          },
      },
      "pretrain": {
          "method": "hf",
          "iterations": int(pretrain_iterations),
      },
      "optim": {
          "optimizer": str(optimizer),
          "iterations": int(iterations),
          "clip_median": True,
          "lr": {"rate": float(lr), "decay": 1.0, "delay": 10000.0},
      },
  }
  cfg = fcpp.FermiNetConfig.from_json(json.dumps(cfg_dict))
  if overrides:
    for k, v in overrides.items():
      cfg.set(str(k), v)
  cfg.validate()
  return cfg


def configure_trainer_with_fde(
    trainer: Any,
    bundle: NodusFDESystemBundle,
    *,
    use_localized_scf: bool = True,
) -> Any:
  """Attaches localized ``ScfWavefunction``, custom ECPs, and ``FDEPotentialSpec`` to ``trainer``."""
  if use_localized_scf and bundle.scf_wf_A is not None:
    trainer.set_scf(bundle.scf_wf_A)
  if bundle.custom_ecps:
    if hasattr(trainer, "set_custom_ecps"):
      trainer.set_custom_ecps(bundle.custom_ecps)
    elif hasattr(trainer, "set_custom_ecp"):
      for sym, ecp_spec in bundle.custom_ecps.items():
        trainer.set_custom_ecp(sym, ecp_spec)
  if hasattr(trainer, "set_fde"):
    trainer.set_fde(bundle.fde_spec)
  elif hasattr(trainer, "set_fde_spec"):
    trainer.set_fde_spec(bundle.fde_spec)
  else:
    members = [name for name, _ in inspect.getmembers(trainer)]
    raise AttributeError(
        f"Trainer {type(trainer).__name__} has neither set_fde nor set_fde_spec "
        f"(available: {members})."
    )
  return trainer
