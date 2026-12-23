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

"""Pure NumPy + PySCF Frozen Density Embedding (FDE) preparation (Tier 1).

Provides zero-JAX real-space FDE potential generation with:
  * Charge- and dipole-conserving environment multipole redistribution
    (``q_b_cons``, ``mu_b_cons``) eliminating mixed-basis BSSE fake-cation leaks,
  * Non-double-counted ``compute_linearized_fde_const_energy`` (eliminating
    Pipek-Mezey ``+Delta T_orth^B`` kinetic double-counting and using consistent
    Becke-grid integration-by-parts for ``int_rhoA_vnad``),
  * Decoupled ``xc_scf`` (supporting hybrid/range-separated ``"PBE0"``,
    ``"CAM-B3LYP"``, ``"wB97X"``) vs semilocal ``xc_nad="PBE,PBE"``, with
    ``divergence_method="analytical"`` as default,
  * Fast two-zone electrostatics (``"gpu_int3c1e"``, Chebyshev-accelerated
    ``"df_aux"``, ``"auto"``) and near-AO GGA spatial screening
    (``near_ao_cutoff_bohr=5.5``),
  * Bottom-up monomer Freeze-and-Thaw ``run_monomer_fat_pyscf(..., xc_scf="PBE0",
    use_vv10=True)`` with exact non-local VV10 dispersion folded into the 3D grid.
"""

from __future__ import annotations

import dataclasses
import logging
import math
import os
import subprocess
import sys
import tempfile
from typing import Any, Optional, Sequence

import numpy as np

logger = logging.getLogger(__name__)


@dataclasses.dataclass
class FDEPotentialData:
  """Pure NumPy container for Frozen Density Embedding potential data.

  Attributes:
    v_emb_3d: 3D uniform Cartesian grid of embedding potential values with
      ``indexing="ij"`` C-contiguous layout and shape ``(Nx, Ny, Nz)``.
    box_origin: Cartesian origin ``(x0, y0, z0)`` of the grid in Bohr, shape
      ``(3,)``.
    spacings: Grid spacings ``(dx, dy, dz)`` in Bohr along each axis, shape
      ``(3,)``.
    r_atoms_B: Environment (subsystem B) nuclear coordinates in Bohr, shape
      ``(N_atom_B, 3)``.
    q_eff_B: Effective far-field charges on environment atoms in atomic units,
      shape ``(N_atom_B,)``.
    const_energy: Constant subsystem-independent energy offset in Hartree.
    mu_eff_B: Optional conserved atomic dipoles on environment B atoms in atomic
      units, shape ``(N_atom_B, 3)``.
    z_atoms_B: Optional nuclear charges on environment B atoms, shape
      ``(N_atom_B,)``.
    v_emb_beta_3d: Optional spin-beta 3D embedding grid ``(Nx, Ny, Nz)`` for
      open-shell UKS FDE (when ``None``, spin-alpha and spin-beta share
      ``v_emb_3d``).
  """

  v_emb_3d: np.ndarray
  box_origin: np.ndarray
  spacings: np.ndarray
  r_atoms_B: np.ndarray
  q_eff_B: np.ndarray
  const_energy: float = 0.0
  mu_eff_B: Optional[np.ndarray] = None
  z_atoms_B: Optional[np.ndarray] = None
  v_emb_beta_3d: Optional[np.ndarray] = None


@dataclasses.dataclass
class FDEGridMetadata:
  """Diagnostic and structural metadata from PySCF FDE preparation.

  Attributes:
    mo_A: Localized active-region occupied MO coefficients, shape
      ``(nao, n_occ_A)`` (or alpha MOs for open-shell).
    mo_B: Localized environment occupied MO coefficients, shape
      ``(nao, n_occ_B)``.
    dm_A: Total 1-RDM of subsystem A, shape ``(nao_A_or_sup, nao_A_or_sup)``.
    dm_B: Total 1-RDM of subsystem B, shape ``(nao_B_or_sup, nao_B_or_sup)``.
    atom_idx_A: Tuple of atom indices belonging to active subsystem A.
    atom_idx_B: Tuple of atom indices belonging to environment subsystem B.
    nelec_A: Active electron counts ``(n_alpha_A, n_beta_A)``.
    pop_on_A: Orbital populations on subsystem A for localized occupied orbitals.
    e_tot_dft: Supermolecule (or monomer FaT) Kohn-Sham DFT total energy in Ha.
    v_es_B_3d: Environment electrostatic potential ``v_nuc,B + v_H[rho_B]`` on
      the 3D grid, shape ``(Nx, Ny, Nz)``.
    v_nad_xc_3d: Non-additive exchange-correlation (+ optional VV10) potential on
      the 3D grid, shape ``(Nx, Ny, Nz)``.
    v_nad_ke_3d: Non-additive kinetic potential on the 3D grid, shape
      ``(Nx, Ny, Nz)``.
    ablation_mode: Embedding potential mode (``"full"``, ``"vrho_only"``, or
      ``"electrostatic_only"``).
    divergence_method: GGA divergence evaluation mode (``"analytical"`` or
      ``"finite_difference"``).
    es_method: Environment Hartree evaluation mode.
    q_b_cons: Charge-conserving redistributed charges on B atoms, ``(N_B,)``.
    mu_b_cons: Dipole-conserving redistributed atomic dipoles on B, ``(N_B, 3)``.
    q_b_raw: Raw Mulliken net charges on B atoms prior to BSSE redistribution.
    z_atoms_B: Nuclear charges of B atoms, ``(N_B,)``.
    partition_method: ``"supermolecule_pm"`` or ``"monomer_fat"``.
    xc_scf: XC functional used for SCF density generation.
    xc_nad: Semilocal XC functional used for non-additive ``v_nad_xc``.
    use_vv10: Whether non-local VV10 dispersion was folded into ``v_nad_xc_3d``.
    e_vv10_nad: Non-additive VV10 dispersion energy on Becke grid (Ha).
    int_rhoA_vv10: ``int rho_A(r) v_vv10_nad(r) d^3r`` on Becke grid (Ha).
    v_vv10_nad_3d: Optional 3D grid array of non-additive VV10 potential.
    mol_A: Optional monomer ``gto.Mole`` when ``partition_method="monomer_fat"``.
    mol_B: Optional monomer ``gto.Mole`` when ``partition_method="monomer_fat"``.
  """

  mo_A: np.ndarray
  mo_B: np.ndarray
  dm_A: np.ndarray
  dm_B: np.ndarray
  atom_idx_A: tuple[int, ...]
  atom_idx_B: tuple[int, ...]
  nelec_A: tuple[int, int]
  pop_on_A: np.ndarray
  e_tot_dft: float
  v_es_B_3d: np.ndarray
  v_nad_xc_3d: np.ndarray
  v_nad_ke_3d: np.ndarray
  ablation_mode: str = "full"
  divergence_method: str = "analytical"
  es_method: str = "int1e_grids"
  q_b_cons: Optional[np.ndarray] = None
  mu_b_cons: Optional[np.ndarray] = None
  q_b_raw: Optional[np.ndarray] = None
  z_atoms_B: Optional[np.ndarray] = None
  partition_method: str = "supermolecule_pm"
  xc_scf: str = "PBE,PBE"
  xc_nad: str = "PBE,PBE"
  use_vv10: bool = False
  e_vv10_nad: float = 0.0
  int_rhoA_vv10: float = 0.0
  v_vv10_nad_3d: Optional[np.ndarray] = None
  mol_A: Optional[gto.Mole] = None
  mol_B: Optional[gto.Mole] = None


def _validate_atom_indices(mol: gto.Mole, atom_idx_A: Sequence[int]) -> tuple[int, ...]:
  """Validates and normalizes active subsystem atom indices."""
  idx_tuple = tuple(int(i) for i in atom_idx_A)
  if not idx_tuple:
    raise ValueError("atom_idx_A must be non-empty.")
  if len(set(idx_tuple)) != len(idx_tuple):
    raise ValueError(f"atom_idx_A contains duplicate atom indices: {idx_tuple}.")
  for idx in idx_tuple:
    if idx < 0 or idx >= mol.natm:
      raise ValueError(
          f"Atom index {idx} out of bounds for molecule with {mol.natm} atoms."
      )
  return idx_tuple


def compute_auto_box(
    mol: gto.Mole,
    atom_idx_A: Sequence[int],
    padding: float = 6.0,
) -> tuple[np.ndarray, np.ndarray]:
  """Computes a Cartesian bounding box in Bohr around subsystem A atoms."""
  if not getattr(mol, "_built", False):
    mol.build()
  idx_A = _validate_atom_indices(mol, atom_idx_A)
  padding_val = float(padding)
  if not np.isfinite(padding_val) or padding_val <= 0.0:
    raise ValueError(f"padding must be finite and positive, got {padding!r}.")

  coords_A = np.stack(
      [np.asarray(mol.atom_coord(i), dtype=np.float64) for i in idx_A],
      axis=0,
  )
  box_origin = np.ascontiguousarray(
      np.min(coords_A, axis=0) - padding_val, dtype=np.float64
  )
  box_max = np.max(coords_A, axis=0) + padding_val
  box_lengths = np.ascontiguousarray(box_max - box_origin, dtype=np.float64)
  return box_origin, box_lengths


def compute_conserved_multipoles_B(
    mol: gto.Mole,
    dm_B: np.ndarray,
    atom_idx_A: Sequence[int],
    atom_idx_B: Sequence[int],
) -> dict[str, Any]:
  """Computes charge- and dipole-conserving redistributed multipoles on B atoms.

  Under mixed diffuse/compact basis sets (e.g. ``aug-cc-pVDZ`` on solute A +
  ``6-31G*`` on solvent B), Pipek-Mezey localized ``mo_B`` orbitals borrow AOs
  centered on subsystem A, causing raw Mulliken ``q_b_raw`` to leak net positive
  charge ``Q_leak = sum_{u in A, v} dm_B[u,v] S[v,u]``. Redistributing each A
  atom's leaked population ``pop_a`` and electronic dipole ``d_a`` onto B atoms
  with weights ``w_{ab} propto |R_a - R_b|^{-4}`` guarantees BOTH:
    * ``sum_b q_b_cons == Z_B_tot - Tr(dm_B S) == Q_B_exact``, and
    * ``sum_b (q_b_cons R_b + mu_b_cons) == Dipole_B_exact``
  to machine precision (~1e-15).
  """
  if not getattr(mol, "_built", False):
    mol.build()
  idx_A = tuple(int(i) for i in atom_idx_A)
  idx_B = tuple(int(i) for i in atom_idx_B)
  if not idx_B:
    z0 = np.zeros((0,), dtype=np.float64)
    m0 = np.zeros((0, 3), dtype=np.float64)
    return {
        "q_b_cons": z0,
        "mu_b_cons": m0,
        "q_b_raw": z0.copy(),
        "mu_b_raw": m0.copy(),
        "q_leak_on_A": 0.0,
        "q_B_exact": 0.0,
        "dipole_B_exact": np.zeros((3,), dtype=np.float64),
    }

  dm_B_arr = np.asarray(dm_B, dtype=np.float64)
  aoslice = mol.aoslice_by_atom()
  ovlp = np.asarray(mol.intor_symmetric("int1e_ovlp"), dtype=np.float64)
  with mol.with_common_orig((0.0, 0.0, 0.0)):
    r_ints = np.asarray(mol.intor_symmetric("int1e_r", comp=3), dtype=np.float64)

  coords_B = np.stack(
      [np.asarray(mol.atom_coord(ib), dtype=np.float64) for ib in idx_B], axis=0
  )
  z_B = np.array([float(mol.atom_charge(ib)) for ib in idx_B], dtype=np.float64)

  q_raw = np.zeros(len(idx_B), dtype=np.float64)
  mu_raw = np.zeros((len(idx_B), 3), dtype=np.float64)
  for k, ib in enumerate(idx_B):
    p0, p1 = int(aoslice[ib, 2]), int(aoslice[ib, 3])
    pop_b = float(np.einsum("uv,vu->", dm_B_arr[p0:p1, :], ovlp[:, p0:p1]))
    q_raw[k] = z_B[k] - pop_b
    er_b = (
        np.einsum("uv,xvu->x", dm_B_arr[p0:p1, :], r_ints[:, :, p0:p1])
        - pop_b * coords_B[k]
    )
    mu_raw[k] = -er_b

  q_cons = q_raw.copy()
  mu_cons = mu_raw.copy()
  q_leak_total = 0.0

  if idx_A and np.any(dm_B_arr != 0.0):
    coords_A = np.stack(
        [np.asarray(mol.atom_coord(ia), dtype=np.float64) for ia in idx_A], axis=0
    )
    dist2_ab = np.sum((coords_A[:, None, :] - coords_B[None, :, :]) ** 2, axis=-1)
    inv_r4 = 1.0 / np.maximum(dist2_ab**2, 1e-12)
    w_ab = inv_r4 / np.sum(inv_r4, axis=-1, keepdims=True)

    for m, ia in enumerate(idx_A):
      p0, p1 = int(aoslice[ia, 2]), int(aoslice[ia, 3])
      pop_a = float(np.einsum("uv,vu->", dm_B_arr[p0:p1, :], ovlp[:, p0:p1]))
      d_a = -np.einsum("uv,xvu->x", dm_B_arr[p0:p1, :], r_ints[:, :, p0:p1])
      q_leak_total += pop_a
      q_cons -= w_ab[m] * pop_a
      mu_cons += w_ab[m, :, None] * (d_a[None, :] + pop_a * coords_B)

  n_elec_B = float(np.einsum("uv,vu->", dm_B_arr, ovlp))
  q_B_exact = float(np.sum(z_B)) - n_elec_B
  dipole_B_exact = np.einsum("b,bx->x", z_B, coords_B) - np.einsum(
      "uv,xvu->x", dm_B_arr, r_ints
  )
  return {
      "q_b_cons": np.ascontiguousarray(q_cons, dtype=np.float64),
      "mu_b_cons": np.ascontiguousarray(mu_cons, dtype=np.float64),
      "q_b_raw": np.ascontiguousarray(q_raw, dtype=np.float64),
      "mu_b_raw": np.ascontiguousarray(mu_raw, dtype=np.float64),
      "q_leak_on_A": float(q_leak_total),
      "q_B_exact": float(q_B_exact),
      "dipole_B_exact": np.ascontiguousarray(dipole_B_exact, dtype=np.float64),
  }


def eval_rho_with_hessian(
    ao2: np.ndarray,
    dm: np.ndarray,
) -> np.ndarray:
  """Evaluates closed-shell density, gradient, and full 6-component Hessian."""
  ao2_arr = np.asarray(ao2, dtype=np.float64)
  if ao2_arr.ndim != 3 or ao2_arr.shape[0] < 10:
    raise ValueError(
        f"ao2 must have shape (10, N_pts, nao) from eval_ao(..., deriv=2), got {ao2_arr.shape}."
    )
  dm_sym = 0.5 * (np.asarray(dm, dtype=np.float64) + np.asarray(dm, dtype=np.float64).T)
  n_pts = ao2_arr.shape[1]

  c0 = ao2_arr[0] @ dm_sym
  cx = ao2_arr[1] @ dm_sym
  cy = ao2_arr[2] @ dm_sym
  cz = ao2_arr[3] @ dm_sym

  out = np.empty((10, n_pts), dtype=np.float64)
  out[0] = np.maximum(np.einsum("pi,pi->p", ao2_arr[0], c0), 0.0)
  out[1] = 2.0 * np.einsum("pi,pi->p", ao2_arr[1], c0)
  out[2] = 2.0 * np.einsum("pi,pi->p", ao2_arr[2], c0)
  out[3] = 2.0 * np.einsum("pi,pi->p", ao2_arr[3], c0)
  out[4] = 2.0 * (np.einsum("pi,pi->p", ao2_arr[4], c0) + np.einsum("pi,pi->p", ao2_arr[1], cx))
  out[5] = 2.0 * (np.einsum("pi,pi->p", ao2_arr[5], c0) + np.einsum("pi,pi->p", ao2_arr[1], cy))
  out[6] = 2.0 * (np.einsum("pi,pi->p", ao2_arr[6], c0) + np.einsum("pi,pi->p", ao2_arr[1], cz))
  out[7] = 2.0 * (np.einsum("pi,pi->p", ao2_arr[7], c0) + np.einsum("pi,pi->p", ao2_arr[2], cy))
  out[8] = 2.0 * (np.einsum("pi,pi->p", ao2_arr[8], c0) + np.einsum("pi,pi->p", ao2_arr[2], cz))
  out[9] = 2.0 * (np.einsum("pi,pi->p", ao2_arr[9], c0) + np.einsum("pi,pi->p", ao2_arr[3], cz))
  return out


def gga_pointwise_potential(
    ni: numint.NumInt,
    code: str,
    rho_4d_or_6d: Optional[np.ndarray],
    grid_shape: Optional[tuple[int, int, int]] = None,
    spacings: Optional[np.ndarray] = None,
    include_divergence: bool = True,
    divergence_method: str = "finite_difference",
    mol: Optional[gto.Mole] = None,
    dm: Optional[np.ndarray] = None,
    coords: Optional[np.ndarray] = None,
    chunk_size: int = 8000,
) -> np.ndarray:
  """Evaluates a local multiplicative LDA/GGA potential in real space."""
  if divergence_method not in ("finite_difference", "analytical"):
    raise ValueError(
        f"Unknown divergence_method {divergence_method!r}; expected "
        "'finite_difference' or 'analytical'."
    )

  xctype = ni._xc_type(code) if hasattr(ni, "_xc_type") else "GGA"

  shape_3d: Optional[tuple[int, int, int]] = None
  if grid_shape is not None:
    if len(grid_shape) != 3 or any(int(n) < 1 for n in grid_shape):
      raise ValueError(f"Invalid grid_shape: {grid_shape!r}.")
    shape_3d = (int(grid_shape[0]), int(grid_shape[1]), int(grid_shape[2]))

  if xctype == "HF":
    if shape_3d is not None:
      n_pts = shape_3d[0] * shape_3d[1] * shape_3d[2]
    elif coords is not None:
      n_pts = int(np.asarray(coords).shape[0])
    elif rho_4d_or_6d is not None:
      r_tmp = np.asarray(rho_4d_or_6d)
      n_pts = int(r_tmp.shape[-1])
    else:
      raise ValueError("Cannot infer number of grid points for HF potential.")
    return np.zeros(n_pts, dtype=np.float64)

  if xctype == "LDA":
    if rho_4d_or_6d is None:
      if mol is None or dm is None or coords is None:
        raise ValueError(
            "LDA potential requires either rho_4d_or_6d or (mol, dm, coords)."
        )
      coords_arr = np.asarray(coords, dtype=np.float64)
      ao0 = ni.eval_ao(mol, coords_arr, deriv=0)
      rho_0 = np.asarray(ni.eval_rho(mol, ao0, dm, xctype="LDA"), dtype=np.float64)
    else:
      rho_arr = np.asarray(rho_4d_or_6d, dtype=np.float64)
      rho_0 = rho_arr[0] if rho_arr.ndim == 2 else rho_arr
    if shape_3d is not None and rho_0.shape != (shape_3d[0] * shape_3d[1] * shape_3d[2],):
      raise ValueError(
          f"Expected density length {shape_3d[0] * shape_3d[1] * shape_3d[2]} "
          f"for grid_shape {shape_3d}, got {rho_0.shape}."
      )
    _, vxc, _, _ = ni.eval_xc(code, rho_0, spin=0, deriv=1)
    return np.ascontiguousarray(np.asarray(vxc[0], dtype=np.float64).ravel(), dtype=np.float64)

  if xctype != "GGA":
    raise ValueError(
        f"Unsupported functional type {xctype!r} for code {code!r}; "
        "only LDA and GGA functionals are supported."
    )

  if not include_divergence:
    if rho_4d_or_6d is None:
      if mol is None or dm is None or coords is None:
        raise ValueError(
            "GGA potential requires rho_4d_or_6d or (mol, dm, coords)."
        )
      coords_arr = np.asarray(coords, dtype=np.float64)
      ao1 = ni.eval_ao(mol, coords_arr, deriv=1)
      rho_4 = np.asarray(ni.eval_rho(mol, ao1, dm, xctype="GGA"), dtype=np.float64)
    else:
      rho_arr = np.asarray(rho_4d_or_6d, dtype=np.float64)
      if rho_arr.ndim != 2 or rho_arr.shape[0] < 4:
        raise ValueError(
            f"GGA functional requires rho array of shape (>=4, N), got {rho_arr.shape}."
        )
      rho_4 = rho_arr[:4]
    if shape_3d is not None and rho_4.shape[1] != shape_3d[0] * shape_3d[1] * shape_3d[2]:
      raise ValueError(
          f"GGA rho length {rho_4.shape[1]} does not match grid_shape {shape_3d}."
      )
    _, vxc, _, _ = ni.eval_xc(code, rho_4, spin=0, deriv=1)
    return np.ascontiguousarray(np.asarray(vxc[0], dtype=np.float64).ravel(), dtype=np.float64)

  if divergence_method == "analytical":
    rho10: Optional[np.ndarray] = None
    if rho_4d_or_6d is not None:
      rho_arr = np.asarray(rho_4d_or_6d, dtype=np.float64)
      if rho_arr.ndim == 2 and rho_arr.shape[0] >= 10:
        rho10 = rho_arr[:10]
    if rho10 is None:
      if mol is None or dm is None or coords is None:
        raise ValueError(
            "divergence_method='analytical' requires either a 10-row density+gradient+Hessian "
            "array [rho, dx, dy, dz, dxx, dxy, dxz, dyy, dyz, dzz] in rho_4d_or_6d, "
            "or (mol, dm, coords) so exact AO 2nd derivatives can be evaluated."
        )
      coords_arr = np.asarray(coords, dtype=np.float64)
      if coords_arr.ndim != 2 or coords_arr.shape[1] != 3:
        raise ValueError(f"coords must have shape (N, 3), got {coords_arr.shape}.")
      n_pts = coords_arr.shape[0]
      step = max(int(chunk_size), 64)
      v_out = np.empty(n_pts, dtype=np.float64)
      for s in range(0, n_pts, step):
        e = min(s + step, n_pts)
        ao2_blk = ni.eval_ao(mol, coords_arr[s:e], deriv=2)
        r10_blk = eval_rho_with_hessian(ao2_blk, dm)
        v_out[s:e] = _gga_analytical_from_rho10(ni, code, r10_blk)
      if shape_3d is not None and n_pts != shape_3d[0] * shape_3d[1] * shape_3d[2]:
        raise ValueError(
            f"coords length {n_pts} does not match grid_shape {shape_3d}."
        )
      return v_out

    if shape_3d is not None and rho10.shape[1] != shape_3d[0] * shape_3d[1] * shape_3d[2]:
      raise ValueError(
          f"rho10 length {rho10.shape[1]} does not match grid_shape {shape_3d}."
      )
    return _gga_analytical_from_rho10(ni, code, rho10)

  if shape_3d is None:
    raise ValueError("grid_shape is required for divergence_method='finite_difference'.")
  if spacings is None:
    raise ValueError("spacings is required for divergence_method='finite_difference'.")
  spacings_arr = np.asarray(spacings, dtype=np.float64)
  if (
      spacings_arr.shape != (3,)
      or not np.all(np.isfinite(spacings_arr))
      or np.any(spacings_arr <= 0.0)
  ):
    raise ValueError(f"spacings must be positive shape-(3,) array, got {spacings!r}.")

  n_grids = shape_3d[0] * shape_3d[1] * shape_3d[2]
  if rho_4d_or_6d is None:
    if mol is None or dm is None or coords is None:
      raise ValueError(
          "rho_4d_or_6d or (mol, dm, coords) is required for finite_difference."
      )
    ao1 = ni.eval_ao(mol, np.asarray(coords, dtype=np.float64), deriv=1)
    rho_arr = np.asarray(ni.eval_rho(mol, ao1, dm, xctype="GGA"), dtype=np.float64)
  else:
    rho_arr = np.asarray(rho_4d_or_6d, dtype=np.float64)

  if rho_arr.ndim != 2 or rho_arr.shape[0] < 4 or rho_arr.shape[1] != n_grids:
    raise ValueError(
        f"GGA functional requires rho_4d of shape (>=4, {n_grids}), got {rho_arr.shape}."
    )

  _, vxc, _, _ = ni.eval_xc(code, rho_arr[:4], spin=0, deriv=1)
  vrho = np.asarray(vxc[0], dtype=np.float64).reshape(shape_3d)
  if len(vxc) < 2 or vxc[1] is None:
    return np.ascontiguousarray(vrho.ravel(), dtype=np.float64)

  vsigma = np.asarray(vxc[1], dtype=np.float64).reshape(shape_3d)
  grad_rho = rho_arr[1:4].reshape((3,) + shape_3d)
  div_term = sum(
      np.gradient(
          2.0 * vsigma * grad_rho[d],
          float(spacings_arr[d]),
          axis=d,
          edge_order=2 if shape_3d[d] >= 3 else 1,
      )
      for d in range(3)
  )
  return np.ascontiguousarray((vrho - div_term).ravel(), dtype=np.float64)


def _gga_analytical_from_rho10(
    ni: numint.NumInt,
    code: str,
    rho10: np.ndarray,
) -> np.ndarray:
  """Evaluates exact GGA potential from 10-row ``[rho, grad, hess]`` array."""
  rho4 = np.array(rho10[:4], dtype=np.float64, copy=True)
  rho4[0] = np.maximum(rho4[0], 0.0)
  _, vxc, fxc, _ = ni.eval_xc(code, rho4, spin=0, deriv=2)
  vrho = np.asarray(vxc[0], dtype=np.float64).ravel()
  if len(vxc) < 2 or vxc[1] is None:
    return np.ascontiguousarray(vrho, dtype=np.float64)

  vsigma = np.asarray(vxc[1], dtype=np.float64).ravel()
  v2rhosigma = np.asarray(fxc[1], dtype=np.float64).ravel()
  v2sigma2 = np.asarray(fxc[2], dtype=np.float64).ravel()

  gx, gy, gz = rho10[1], rho10[2], rho10[3]
  hxx, hxy, hxz = rho10[4], rho10[5], rho10[6]
  hyy, hyz, hzz = rho10[7], rho10[8], rho10[9]

  sigma = gx * gx + gy * gy + gz * gz
  lap_rho = hxx + hyy + hzz
  grad_hess_grad = (
      gx * gx * hxx
      + gy * gy * hyy
      + gz * gz * hzz
      + 2.0 * (gx * gy * hxy + gx * gz * hxz + gy * gz * hyz)
  )
  div_vsigma_grad = (
      vsigma * lap_rho
      + v2rhosigma * sigma
      + 2.0 * v2sigma2 * grad_hess_grad
  )
  vacuum_mask = rho4[0] < 1e-15
  if np.any(vacuum_mask):
    div_vsigma_grad = np.where(vacuum_mask, 0.0, div_vsigma_grad)
    vrho = np.where(vacuum_mask, 0.0, vrho)
  return np.ascontiguousarray(vrho - 2.0 * div_vsigma_grad, dtype=np.float64)


def _effective_grid_chunk_size(
    chunk_size: int,
    nao: int,
    max_chunk_mem_mb: float,
) -> int:
  """Caps grid chunk size so ``(chunk, nao, nao)`` float64 tensors stay bounded."""
  mem_bytes = float(max_chunk_mem_mb) * (1024.0**2)
  max_by_mem = max(64, int(mem_bytes // max(8 * int(nao) * int(nao), 1)))
  return min(int(chunk_size), max_by_mem)


def build_submol_for_atoms(
    mol: gto.Mole,
    keep_atoms: Sequence[int],
) -> tuple[gto.Mole, np.ndarray]:
  """Builds a shell-sliced sub-Mole retaining only shells centered on ``keep_atoms``."""
  from pyscf import gto

  if not getattr(mol, "_built", False):
    mol.build()
  keep_set = set(int(i) for i in keep_atoms)
  aoslice = mol.aoslice_by_atom()
  ao_idx: list[int] = []
  for ia in sorted(keep_set):
    ao_idx.extend(range(int(aoslice[ia, 2]), int(aoslice[ia, 3])))

  sub = gto.Mole()
  sub.verbose = 0
  sub.output = None
  sub.cart = mol.cart
  sub._atm = mol._atm.copy()
  kept_bas = [b for b in mol._bas if int(b[gto.ATOM_OF]) in keep_set]
  sub._bas = (
      np.array(kept_bas, dtype=np.int32).reshape(-1, 8)
      if kept_bas
      else np.zeros((0, 8), dtype=np.int32)
  )
  sub._env = mol._env.copy()
  sub._built = True
  return sub, np.array(ao_idx, dtype=np.int64)


def _dist_points_to_box(
    pts: np.ndarray,
    box_orig: np.ndarray,
    box_max: np.ndarray,
) -> np.ndarray:
  """Minimum Euclidean distance from each point in ``pts`` to ``[box_orig, box_max]``."""
  return np.linalg.norm(
      np.maximum(0.0, np.maximum(box_orig[None, :] - pts, pts - box_max[None, :])),
      axis=-1,
  )


def _chebyshev_lobatto_1d(n: int, a: float, b: float) -> tuple[np.ndarray, np.ndarray]:
  k = np.arange(n, dtype=np.float64)
  x = 0.5 * (a + b) - 0.5 * (b - a) * np.cos(k * math.pi / (n - 1))
  w = np.ones(n, dtype=np.float64)
  w[0] = 0.5
  w[-1] = 0.5
  w *= (-1.0) ** k
  return x, w


def _barycentric_interp_matrix(
    x_nodes: np.ndarray,
    w_bary: np.ndarray,
    x_eval: np.ndarray,
) -> np.ndarray:
  diff = x_eval[:, None] - x_nodes[None, :]
  exact = np.abs(diff) < 1e-14
  num = w_bary[None, :] / np.where(exact, 1.0, diff)
  mat = num / np.sum(num, axis=-1, keepdims=True)
  if np.any(exact):
    rows, cols = np.where(exact)
    mat[rows, :] = 0.0
    mat[rows, cols] = 1.0
  return mat


def _fit_df_auxiliary_density(
    mol: gto.Mole,
    dm: np.ndarray,
    auxbasis: Optional[str | dict[str, Any]] = None,
) -> tuple[gto.Mole, np.ndarray]:
  """Fits a symmetric 1-RDM onto an RI-J auxiliary basis under Coulomb metric."""
  import pyscf.lib
  from pyscf import df
  import scipy.linalg

  if auxbasis is None:
    auxbasis_use = df.addons.make_auxbasis(mol, mp2fit=False)
  else:
    auxbasis_use = auxbasis
  auxmol = df.addons.make_auxmol(mol, auxbasis_use)

  dm_sym = 0.5 * (np.asarray(dm, dtype=np.float64) + np.asarray(dm, dtype=np.float64).T)
  dm_double = dm_sym * 2.0
  dm_double[np.diag_indices_from(dm_double)] *= 0.5
  dm_tril = pyscf.lib.pack_tril(dm_double)

  naux = auxmol.nao_nr()
  rhs = np.zeros(naux, dtype=np.float64)
  ao_loc_aux = auxmol.ao_loc_nr()
  nbas_mol = mol.nbas
  pmol = mol + auxmol
  step_bas = 16
  for b0 in range(0, auxmol.nbas, step_bas):
    b1 = min(b0 + step_bas, auxmol.nbas)
    shls_slice = (0, nbas_mol, 0, nbas_mol, nbas_mol + b0, nbas_mol + b1)
    buf = pmol.intor("int3c2e", aosym="s2ij", shls_slice=shls_slice)
    p0, p1 = int(ao_loc_aux[b0]), int(ao_loc_aux[b1])
    rhs[p0:p1] = dm_tril @ buf

  int2c = np.asarray(auxmol.intor("int2c2e", aosym="s1"), dtype=np.float64)
  try:
    c_aux = scipy.linalg.cho_solve(scipy.linalg.cho_factor(int2c, lower=True), rhs)
  except scipy.linalg.LinAlgError:
    c_aux, _, _, _ = scipy.linalg.lstsq(int2c, rhs, cond=1e-12)
  return auxmol, np.ascontiguousarray(c_aux, dtype=np.float64)


def _eval_df_hartree_two_zone(
    auxmol: gto.Mole,
    c_aux: np.ndarray,
    coords: np.ndarray,
    axes: Sequence[np.ndarray],
    box_origin: np.ndarray,
    box_max: np.ndarray,
    near_es_cutoff_bohr: Optional[float] = 5.5,
    cheb_order: int = 10,
    chunk_size: int = 16384,
) -> np.ndarray:
  """Evaluates RI-J Hartree potential with exact near-zone + Chebyshev far-zone."""
  from pyscf import gto

  n_grids = coords.shape[0]
  if near_es_cutoff_bohr is None or near_es_cutoff_bohr <= 0.0 or auxmol.natm == 0:
    v_h = np.zeros(n_grids, dtype=np.float64)
    for s in range(0, n_grids, chunk_size):
      e = min(s + chunk_size, n_grids)
      v_h[s:e] = (
          gto.mole.intor_cross("int2c2e", gto.fakemol_for_charges(coords[s:e]), auxmol)
          @ c_aux
      )
    return v_h

  atom_coords = np.stack(
      [np.asarray(auxmol.atom_coord(i), dtype=np.float64) for i in range(auxmol.natm)],
      axis=0,
  )
  d_box = _dist_points_to_box(atom_coords, box_origin, box_max)
  near_atoms = [i for i in range(auxmol.natm) if d_box[i] <= float(near_es_cutoff_bohr)]
  far_atoms = [i for i in range(auxmol.natm) if d_box[i] > float(near_es_cutoff_bohr)]

  if not far_atoms:
    v_h = np.zeros(n_grids, dtype=np.float64)
    for s in range(0, n_grids, chunk_size):
      e = min(s + chunk_size, n_grids)
      v_h[s:e] = (
          gto.mole.intor_cross("int2c2e", gto.fakemol_for_charges(coords[s:e]), auxmol)
          @ c_aux
      )
    return v_h

  v_h = np.zeros(n_grids, dtype=np.float64)
  if near_atoms:
    aux_near, idx_near = build_submol_for_atoms(auxmol, near_atoms)
    c_near = np.ascontiguousarray(c_aux[idx_near], dtype=np.float64)
    for s in range(0, n_grids, chunk_size):
      e = min(s + chunk_size, n_grids)
      v_h[s:e] = (
          gto.mole.intor_cross("int2c2e", gto.fakemol_for_charges(coords[s:e]), aux_near)
          @ c_near
      )

  aux_far, idx_far = build_submol_for_atoms(auxmol, far_atoms)
  c_far = np.ascontiguousarray(c_aux[idx_far], dtype=np.float64)
  cheb_axes, interp_mats = [], []
  for d in range(3):
    xn, wb = _chebyshev_lobatto_1d(int(cheb_order), float(box_origin[d]), float(box_max[d]))
    cheb_axes.append(xn)
    interp_mats.append(_barycentric_interp_matrix(xn, wb, np.asarray(axes[d], dtype=np.float64)))
  cx, cy, cz = np.meshgrid(*cheb_axes, indexing="ij")
  cheb_pts = np.ascontiguousarray(
      np.stack([cx.ravel(), cy.ravel(), cz.ravel()], axis=-1), dtype=np.float64
  )
  vh_far_cheb = (
      gto.mole.intor_cross("int2c2e", gto.fakemol_for_charges(cheb_pts), aux_far) @ c_far
  ).reshape((cheb_order, cheb_order, cheb_order))
  v_h += np.einsum(
      "ia,jb,kc,abc->ijk",
      interp_mats[0],
      interp_mats[1],
      interp_mats[2],
      vh_far_cheb,
      optimize=True,
  ).ravel()
  return v_h


_GPU_INT3C1E_SUBPROCESS_SCRIPT = """
import sys
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import cupy as cp
from pyscf import gto
from gpu4pyscf.gto.int3c1e import int1e_grids

mol_path, in_npz, out_npz = sys.argv[1:4]
with open(mol_path, "r", encoding="utf-8") as f:
    mol = gto.loads(f.read())
data = np.load(in_npz)
dm_gpu = cp.asarray(data["dm"], dtype=np.float64)
n_sets = int(data["n_sets"])

out_dict = {}
for k in range(n_sets):
    pts = np.asarray(data[f"pts_{k}"], dtype=np.float64)
    n = pts.shape[0]
    res = np.empty(n, dtype=np.float64)
    chunk = 131072
    for s in range(0, n, chunk):
        e = min(s + chunk, n)
        v_g = int1e_grids(mol, pts[s:e], dm=dm_gpu)
        res[s:e] = cp.asnumpy(v_g) if hasattr(v_g, "get") else np.asarray(v_g)
    out_dict[f"vh_{k}"] = res
cp.cuda.Stream.null.synchronize()
np.savez(out_npz, **out_dict)
"""


def eval_exact_int1e_grids_gpu(
    mol: gto.Mole,
    dm: np.ndarray,
    pts_list: Sequence[np.ndarray],
    gpu_id: Optional[int] = None,
    gpu_python: Optional[str] = None,
) -> list[np.ndarray]:
  """Evaluates exact 3-center Coulomb ``int rho(r')/|r-r'| dr'`` via ``gpu4pyscf``."""
  if not getattr(mol, "_built", False):
    mol.build()
  if not gpu_python:
    gpu_python = os.environ.get("GPU4PYSCF_PYTHON") or sys.executable
  with tempfile.TemporaryDirectory() as tmpdir:
    mol_path = os.path.join(tmpdir, "mol.json")
    in_npz = os.path.join(tmpdir, "in.npz")
    out_npz = os.path.join(tmpdir, "out.npz")
    with open(mol_path, "w", encoding="utf-8") as f:
      f.write(mol.dumps())
    payload: dict[str, Any] = {
        "dm": np.ascontiguousarray(dm, dtype=np.float64),
        "n_sets": np.array(len(pts_list), dtype=np.int64),
    }
    for k, pts in enumerate(pts_list):
      payload[f"pts_{k}"] = np.ascontiguousarray(pts, dtype=np.float64)
    np.savez(in_npz, **payload)

    env = dict(os.environ)
    if gpu_id is not None:
      env["CUDA_VISIBLE_DEVICES"] = str(int(gpu_id))
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    subprocess.run(
        [gpu_python, "-c", _GPU_INT3C1E_SUBPROCESS_SCRIPT, mol_path, in_npz, out_npz],
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )
    with np.load(out_npz) as res:
      return [
          np.ascontiguousarray(res[f"vh_{k}"], dtype=np.float64)
          for k in range(len(pts_list))
      ]


def _run_cpu_rks(
    mol: gto.Mole,
    xc_code: str,
    use_df: bool,
    rks_level_shift: float = 0.0,
) -> dft.rks.RKS:
  """Runs CPU restricted Kohn-Sham DFT with automatic damped/level-shift retry."""
  from pyscf import dft

  mf = dft.RKS(mol, xc=xc_code)
  if use_df:
    mf = mf.density_fit()
  mf.chkfile = False
  if rks_level_shift > 0.0:
    mf.level_shift = float(rks_level_shift)
  mf.run()
  if not mf.converged:
    retry_shift = max(float(rks_level_shift), 0.3)
    logger.warning(
        "Supermolecule RKS did not converge; retrying with level_shift=%.2f, "
        "damp=0.5, max_cycle=150.",
        retry_shift,
    )
    mf = dft.RKS(mol, xc=xc_code)
    if use_df:
      mf = mf.density_fit()
    mf.chkfile = False
    mf.level_shift = retry_shift
    mf.damp = 0.5
    mf.max_cycle = 150
    mf.run()
    if not mf.converged:
      logger.warning("Supermolecule RKS retry did not fully converge.")
  return mf


_GPU4PYSCF_SUBPROCESS_SCRIPT = """
import sys
import tempfile
import numpy as np
import pyscf.lib
from pyscf import gto
from gpu4pyscf.dft import rks

pyscf.lib.param.TMPDIR = tempfile.gettempdir()
mol_path, out_path, xc_code, shift_str = sys.argv[1:5]
level_shift = float(shift_str)
with open(mol_path, "r", encoding="utf-8") as f:
    mol = gto.loads(f.read())

mf = rks.RKS(mol, xc=xc_code).density_fit()
mf.chkfile = None
if level_shift > 0.0:
    mf.level_shift = level_shift
mf.run()
if not mf.converged:
    mf = rks.RKS(mol, xc=xc_code).density_fit()
    mf.chkfile = None
    mf.level_shift = max(level_shift, 0.3)
    mf.damp = 0.5
    mf.max_cycle = 150
    mf.run()

mo_coeff = mf.mo_coeff.get() if hasattr(mf.mo_coeff, "get") else mf.mo_coeff
mo_occ = mf.mo_occ.get() if hasattr(mf.mo_occ, "get") else mf.mo_occ
mo_energy = mf.mo_energy.get() if hasattr(mf.mo_energy, "get") else mf.mo_energy
np.savez(
    out_path,
    mo_coeff=np.asarray(mo_coeff, dtype=np.float64),
    mo_occ=np.asarray(mo_occ, dtype=np.float64),
    mo_energy=np.asarray(mo_energy, dtype=np.float64),
    e_tot=np.array(float(mf.e_tot), dtype=np.float64),
    converged=np.array(bool(mf.converged)),
)
"""


def run_gpu4pyscf_rks(
    mol: gto.Mole,
    xc_code: str = "PBE,PBE",
    level_shift: float = 0.0,
    gpu_id: Optional[int] = None,
    gpu_python: Optional[str] = None,
) -> dft.rks.RKS:
  """Runs density-fitted RKS via ``gpu4pyscf`` subprocess with CPU fallback."""
  from pyscf import dft

  if not getattr(mol, "_built", False):
    mol.build()
  if not gpu_python:
    gpu_python = os.environ.get("GPU4PYSCF_PYTHON") or sys.executable

  try:
    with tempfile.TemporaryDirectory() as tmpdir:
      mol_path = os.path.join(tmpdir, "mol.json")
      out_path = os.path.join(tmpdir, "rks_out.npz")
      with open(mol_path, "w", encoding="utf-8") as f:
        f.write(mol.dumps())
      env = dict(os.environ)
      if gpu_id is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(int(gpu_id))
      env["PYTHONDONTWRITEBYTECODE"] = "1"
      subprocess.run(
          [
              gpu_python,
              "-c",
              _GPU4PYSCF_SUBPROCESS_SCRIPT,
              mol_path,
              out_path,
              str(xc_code),
              str(float(level_shift)),
          ],
          env=env,
          check=True,
          capture_output=True,
          text=True,
      )
      with np.load(out_path) as data:
        mo_coeff = np.asarray(data["mo_coeff"], dtype=np.float64)
        mo_occ = np.asarray(data["mo_occ"], dtype=np.float64)
        mo_energy = np.asarray(data["mo_energy"], dtype=np.float64)
        e_tot = float(data["e_tot"])
        converged = bool(data["converged"])

    mf = dft.RKS(mol, xc=xc_code)
    mf.chkfile = False
    mf.mo_coeff = mo_coeff
    mf.mo_occ = mo_occ
    mf.mo_energy = mo_energy
    mf.e_tot = e_tot
    mf.converged = converged
    if not mf.converged:
      logger.warning("gpu4pyscf RKS calculation did not fully converge.")
    return mf
  except Exception as exc:  # pylint: disable=broad-except
    logger.warning(
        "gpu4pyscf RKS failed (%s); falling back to CPU density_fit() RKS.",
        exc,
    )
    return _run_cpu_rks(
        mol,
        xc_code=xc_code,
        use_df=True,
        rks_level_shift=float(level_shift),
    )


def _resolve_xc_scf_and_nad(
    ni: numint.NumInt,
    xc_code: str,
    xc_scf: Optional[str],
    xc_nad: Optional[str],
) -> tuple[str, str]:
  """Resolves SCF functional ``xc_scf`` and semilocal non-additive ``xc_nad``."""
  scf_use = str(xc_scf) if xc_scf is not None else str(xc_code)
  if xc_nad is not None:
    nad_use = str(xc_nad)
  else:
    hyb = float(ni.hybrid_coeff(xc_code)) if hasattr(ni, "hybrid_coeff") else 0.0
    rsh = ni.rsh_coeff(xc_code) if hasattr(ni, "rsh_coeff") else (0.0, 0.0, 0.0)
    is_hybrid = (abs(hyb) > 1e-12) or any(abs(float(x)) > 1e-12 for x in rsh)
    nad_use = "PBE,PBE" if is_hybrid else str(xc_code)
  return scf_use, nad_use


def build_fde_grid_from_pyscf(
    mol: gto.Mole,
    atom_idx_A: Sequence[int],
    box_origin: np.ndarray,
    box_lengths: np.ndarray,
    grid_shape: tuple[int, int, int] = (80, 80, 80),
    xc_code: str = "PBE,PBE",
    ke_code: str = "GGA_K_REVAPBE,",
    pop_threshold: float = 0.5,
    pop_method: str = "mulliken",
    far_field_charges: str = "conserved",
    chunk_size: int = 8000,
    mf: Optional[dft.rks.RKS] = None,
    return_metadata: bool = False,
    ablation_mode: str = "full",
    divergence_method: str = "analytical",
    es_method: str = "int1e_grids",
    auxbasis: Optional[str | dict[str, Any]] = None,
    density_fit: bool | str = "auto",
    rks_level_shift: float = 0.0,
    max_chunk_mem_mb: float = 512.0,
    use_gpu4pyscf: bool = False,
    gpu_id: Optional[int] = None,
    xc_scf: Optional[str] = None,
    xc_nad: Optional[str] = None,
    near_ao_cutoff_bohr: Optional[float] = 5.5,
    near_es_cutoff_bohr: Optional[float] = 5.5,
) -> (
    tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]
    | tuple[
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        FDEGridMetadata,
    ]
):
  """Runs supermolecule KS-DFT + Pipek-Mezey localization and builds 3D FDE grid."""
  import pyscf.lib
  from pyscf import dft
  from pyscf import gto
  from pyscf import lo
  from pyscf.dft import numint

  if not pyscf.lib.param.TMPDIR:
    pyscf.lib.param.TMPDIR = tempfile.gettempdir()
  if not getattr(mol, "_built", False):
    mol.build()

  if mol.spin != 0:
    raise ValueError(
        f"Closed-shell supermolecule (mol.spin == 0) required, got spin={mol.spin}."
    )
  if mol.nelectron <= 0 or mol.nelectron % 2 != 0:
    raise ValueError(
        f"Supermolecule must have a positive even electron count, got {mol.nelectron}."
    )

  atom_idx_A_tuple = _validate_atom_indices(mol, atom_idx_A)
  set_A = set(atom_idx_A_tuple)
  atom_idx_B_tuple = tuple(i for i in range(mol.natm) if i not in set_A)

  if len(grid_shape) != 3 or any(int(n) < 3 for n in grid_shape):
    raise ValueError(
        f"grid_shape must have length 3 with >= 3 points per axis, got {grid_shape!r}."
    )
  shape_3d = (int(grid_shape[0]), int(grid_shape[1]), int(grid_shape[2]))

  box_origin_np = np.ascontiguousarray(box_origin, dtype=np.float64)
  box_lengths_np = np.ascontiguousarray(box_lengths, dtype=np.float64)
  if box_origin_np.shape != (3,) or not np.all(np.isfinite(box_origin_np)):
    raise ValueError(f"box_origin must be finite shape-(3,) array, got {box_origin!r}.")
  if (
      box_lengths_np.shape != (3,)
      or not np.all(np.isfinite(box_lengths_np))
      or np.any(box_lengths_np <= 0.0)
  ):
    raise ValueError(
        f"box_lengths must be finite positive shape-(3,) array, got {box_lengths!r}."
    )

  if pop_method not in ("mulliken", "subblock"):
    raise ValueError(
        f"Unknown pop_method {pop_method!r}; expected 'mulliken' or 'subblock'."
    )
  if far_field_charges not in ("conserved", "mulliken_conserved", "mulliken_net", "nuclear"):
    raise ValueError(
        f"Unknown far_field_charges {far_field_charges!r}; expected "
        "'conserved', 'mulliken_net', or 'nuclear'."
    )
  if ablation_mode not in ("full", "vrho_only", "electrostatic_only"):
    raise ValueError(
        f"Unknown ablation_mode {ablation_mode!r}; expected 'full', "
        "'vrho_only', or 'electrostatic_only'."
    )
  if divergence_method not in ("finite_difference", "analytical"):
    raise ValueError(
        f"Unknown divergence_method {divergence_method!r}; expected "
        "'finite_difference' or 'analytical'."
    )
  if es_method not in ("int1e_grids", "df_aux", "df_cheb", "gpu_int3c1e", "auto"):
    raise ValueError(
        f"Unknown es_method {es_method!r}; expected 'int1e_grids', 'df_aux', "
        "'df_cheb', 'gpu_int3c1e', or 'auto'."
    )
  if not isinstance(density_fit, bool) and density_fit != "auto":
    raise ValueError(f"density_fit must be bool or 'auto', got {density_fit!r}.")

  level_shift_val = float(rks_level_shift)
  if not np.isfinite(level_shift_val) or level_shift_val < 0.0:
    raise ValueError(
        f"rks_level_shift must be finite and >= 0, got {rks_level_shift!r}."
    )
  max_mem_val = float(max_chunk_mem_mb)
  if not np.isfinite(max_mem_val) or max_mem_val <= 0.0:
    raise ValueError(
        f"max_chunk_mem_mb must be finite and positive, got {max_chunk_mem_mb!r}."
    )
  chunk_size_int = int(chunk_size)
  if chunk_size_int <= 0:
    raise ValueError(f"chunk_size must be positive, got {chunk_size!r}.")

  ni = numint.NumInt()
  xc_scf_use, xc_nad_use = _resolve_xc_scf_and_nad(ni, xc_code, xc_scf, xc_nad)

  nao = mol.nao_nr()
  resolved_es_method = (
      ("df_aux" if nao >= 240 else "int1e_grids")
      if es_method == "auto"
      else ("df_aux" if es_method == "df_cheb" else es_method)
  )
  eff_chunk_size = (
      _effective_grid_chunk_size(chunk_size_int, nao, max_mem_val)
      if resolved_es_method == "int1e_grids"
      else min(chunk_size_int, max(64, int((max_mem_val * 1024.0**2) // max(80 * nao, 1))))
  )

  # 1. Supermolecule restricted Kohn-Sham DFT (supports hybrid xc_scf!)
  if mf is None:
    if use_gpu4pyscf:
      mf = run_gpu4pyscf_rks(
          mol,
          xc_code=xc_scf_use,
          level_shift=level_shift_val,
          gpu_id=gpu_id,
      )
    else:
      use_df = (density_fit is True) or (density_fit == "auto" and nao >= 180)
      mf = _run_cpu_rks(
          mol,
          xc_code=xc_scf_use,
          use_df=use_df,
          rks_level_shift=level_shift_val,
      )
  elif getattr(mf, "mo_coeff", None) is None:
    mf.chkfile = False
    if level_shift_val > 0.0:
      mf.level_shift = level_shift_val
    mf.run()
    if not mf.converged:
      mf.level_shift = max(level_shift_val, 0.3)
      mf.damp = 0.5
      mf.max_cycle = 150
      mf.run()
  else:
    if xc_scf is None and getattr(mf, "xc", None):
      xc_scf_use = str(mf.xc)

  mo_coeff = np.asarray(mf.mo_coeff, dtype=np.float64)
  mo_occ = np.asarray(mf.mo_occ, dtype=np.float64)
  if mo_coeff.ndim != 2 or mo_occ.ndim != 1:
    raise ValueError(
        "Restricted closed-shell mean-field object with 2D mo_coeff and 1D mo_occ "
        "is required."
    )
  occ_orb = mo_coeff[:, mo_occ > 0]
  e_tot_dft = float(mf.e_tot)

  # 2. Pipek-Mezey orbital localization with atomic-projection symmetry breaking
  if occ_orb.shape[1] > 1:
    pm = lo.PM(mol, occ_orb)
    c_init = occ_orb @ pm.init_guess_by_atomic()
    loc_orb = np.asarray(pm.kernel(c_init), dtype=np.float64)
  else:
    loc_orb = occ_orb.copy()

  aoslice = mol.aoslice_by_atom()
  mask_ao_A = np.zeros(nao, dtype=bool)
  for ia in atom_idx_A_tuple:
    p0, p1 = int(aoslice[ia, 2]), int(aoslice[ia, 3])
    mask_ao_A[p0:p1] = True

  ovlp = np.asarray(mol.intor_symmetric("int1e_ovlp"), dtype=np.float64)
  if pop_method == "mulliken":
    s_loc = ovlp @ loc_orb
    pop_on_A = np.einsum("ui,ui->i", loc_orb[mask_ao_A], s_loc[mask_ao_A])
  else:
    ovlp_AA = ovlp[np.ix_(mask_ao_A, mask_ao_A)]
    pop_on_A = np.einsum("ui,uv,vi->i", loc_orb[mask_ao_A], ovlp_AA, loc_orb[mask_ao_A])
  pop_on_A = np.ascontiguousarray(pop_on_A, dtype=np.float64)

  idx_orb_A = np.where(pop_on_A >= pop_threshold)[0]
  idx_orb_B = np.where(pop_on_A < pop_threshold)[0]
  if idx_orb_A.size == 0:
    raise ValueError(
        f"No localized occupied orbitals satisfied pop_on_A >= {pop_threshold} "
        f"(max population on A was {float(np.max(pop_on_A)):.4f})."
    )

  mo_A = np.ascontiguousarray(loc_orb[:, idx_orb_A], dtype=np.float64)
  mo_B = np.ascontiguousarray(loc_orb[:, idx_orb_B], dtype=np.float64)
  dm_A = np.ascontiguousarray(2.0 * (mo_A @ mo_A.T), dtype=np.float64)
  dm_B = np.ascontiguousarray(2.0 * (mo_B @ mo_B.T), dtype=np.float64)
  n_occ_A = int(mo_A.shape[1])
  nelec_A = (n_occ_A, n_occ_A)

  # 3. Uniform 3D Cartesian grid around active subsystem A (indexing="ij")
  box_max_np = box_origin_np + box_lengths_np
  axes = [
      np.linspace(
          box_origin_np[d],
          box_max_np[d],
          shape_3d[d],
          dtype=np.float64,
      )
      for d in range(3)
  ]
  spacings_np = np.ascontiguousarray(
      [axes[d][1] - axes[d][0] for d in range(3)], dtype=np.float64
  )
  gx, gy, gz = np.meshgrid(*axes, indexing="ij")
  coords = np.ascontiguousarray(
      np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=-1), dtype=np.float64
  )
  n_grids = coords.shape[0]

  # 4. Electrostatic and non-additive DFT embedding potentials
  if not atom_idx_B_tuple:
    v_es_B_3d = np.zeros(shape_3d, dtype=np.float64)
    v_nad_xc_3d = np.zeros(shape_3d, dtype=np.float64)
    v_nad_ke_3d = np.zeros(shape_3d, dtype=np.float64)
    v_emb_3d = np.zeros(shape_3d, dtype=np.float64)
    r_atoms_B = np.zeros((0, 3), dtype=np.float64)
    q_eff_B = np.zeros((0,), dtype=np.float64)
    q_b_cons = np.zeros((0,), dtype=np.float64)
    mu_b_cons = np.zeros((0, 3), dtype=np.float64)
    q_b_raw = np.zeros((0,), dtype=np.float64)
    z_atoms_B = np.zeros((0,), dtype=np.float64)
  else:
    r_atoms_B = np.ascontiguousarray(
        np.stack(
            [np.asarray(mol.atom_coord(ib), dtype=np.float64) for ib in atom_idx_B_tuple],
            axis=0,
        ),
        dtype=np.float64,
    )
    z_atoms_B = np.ascontiguousarray(
        [float(mol.atom_charge(ib)) for ib in atom_idx_B_tuple], dtype=np.float64
    )

    mp_info = compute_conserved_multipoles_B(mol, dm_B, atom_idx_A_tuple, atom_idx_B_tuple)
    q_b_cons = mp_info["q_b_cons"]
    mu_b_cons = mp_info["mu_b_cons"]
    q_b_raw = mp_info["q_b_raw"]

    # Environment nuclear attraction
    v_es_B = np.zeros(n_grids, dtype=np.float64)
    for s in range(0, n_grids, max(eff_chunk_size, 8192)):
      e = min(s + max(eff_chunk_size, 8192), n_grids)
      coords_chunk = coords[s:e]
      v_nuc_chunk = np.zeros(e - s, dtype=np.float64)
      for r_b, z_b in zip(r_atoms_B, z_atoms_B):
        dist = np.linalg.norm(coords_chunk - r_b[None, :], axis=-1)
        v_nuc_chunk -= z_b / np.maximum(dist, 1e-8)
      v_es_B[s:e] = v_nuc_chunk

    # Environment electronic Hartree repulsion
    has_dm_B = mo_B.shape[1] > 0
    if has_dm_B:
      if resolved_es_method == "gpu_int3c1e":
        try:
          (v_h_grid,) = eval_exact_int1e_grids_gpu(mol, dm_B, [coords], gpu_id=gpu_id)
          v_es_B += v_h_grid
        except Exception as exc:  # pylint: disable=broad-except
          logger.warning(
              "gpu_int3c1e failed (%s); falling back to two-zone df_aux.", exc
          )
          resolved_es_method = "df_aux"
          auxmol_B, c_aux_B = _fit_df_auxiliary_density(mol, dm_B, auxbasis=auxbasis)
          v_es_B += _eval_df_hartree_two_zone(
              auxmol_B,
              c_aux_B,
              coords,
              axes,
              box_origin_np,
              box_max_np,
              near_es_cutoff_bohr=near_es_cutoff_bohr,
              chunk_size=max(eff_chunk_size, 8192),
          )
      elif resolved_es_method == "df_aux":
        auxmol_B, c_aux_B = _fit_df_auxiliary_density(mol, dm_B, auxbasis=auxbasis)
        v_es_B += _eval_df_hartree_two_zone(
            auxmol_B,
            c_aux_B,
            coords,
            axes,
            box_origin_np,
            box_max_np,
            near_es_cutoff_bohr=near_es_cutoff_bohr,
            chunk_size=max(eff_chunk_size, 8192),
        )
      else:
        dm_B_flat = dm_B.ravel()
        for s in range(0, n_grids, eff_chunk_size):
          e = min(s + eff_chunk_size, n_grids)
          ints = mol.intor("int1e_grids", grids=coords[s:e])
          v_es_B[s:e] += ints.reshape(e - s, -1) @ dm_B_flat

    # Screened near-AO non-additive GGA potentials
    compute_nad_grid = ablation_mode != "electrostatic_only"
    inc_div = ablation_mode == "full"
    use_analytical_div = compute_nad_grid and inc_div and (divergence_method == "analytical")

    if compute_nad_grid:
      if near_ao_cutoff_bohr is not None and near_ao_cutoff_bohr > 0.0:
        d_box_B = _dist_points_to_box(r_atoms_B, box_origin_np, box_max_np)
        near_nad_atoms = sorted(
            set_A
            | {
                int(atom_idx_B_tuple[k])
                for k in np.where(d_box_B <= float(near_ao_cutoff_bohr))[0]
            }
        )
      else:
        near_nad_atoms = list(range(mol.natm))

      if len(near_nad_atoms) < mol.natm:
        mol_nad, idx_ao_nad = build_submol_for_atoms(mol, near_nad_atoms)
        dm_A_nad = np.ascontiguousarray(dm_A[np.ix_(idx_ao_nad, idx_ao_nad)], dtype=np.float64)
        dm_B_nad = np.ascontiguousarray(dm_B[np.ix_(idx_ao_nad, idx_ao_nad)], dtype=np.float64)
      else:
        mol_nad = mol
        dm_A_nad = dm_A
        dm_B_nad = dm_B
      dm_tot_nad = dm_A_nad + dm_B_nad

      n_rho_rows = 10 if use_analytical_div else 4
      rho_tot = np.zeros((n_rho_rows, n_grids), dtype=np.float64)
      rho_A = np.zeros((n_rho_rows, n_grids), dtype=np.float64)
      nad_chunk = min(
          max(chunk_size_int, 8192),
          max(256, int((max_mem_val * 1024.0**2) // max(80 * max(mol_nad.nao_nr(), 1), 1))),
      )
      for s in range(0, n_grids, nad_chunk):
        e = min(s + nad_chunk, n_grids)
        coords_chunk = coords[s:e]
        if use_analytical_div:
          ao2_chunk = ni.eval_ao(mol_nad, coords_chunk, deriv=2)
          r10_A = eval_rho_with_hessian(ao2_chunk, dm_A_nad)
          r10_B = eval_rho_with_hessian(ao2_chunk, dm_B_nad)
          rho_A[:, s:e] = r10_A
          rho_tot[:, s:e] = r10_A + r10_B
        else:
          ao_chunk = ni.eval_ao(mol_nad, coords_chunk, deriv=1)
          rho_tot[:, s:e] = ni.eval_rho(mol_nad, ao_chunk, dm_tot_nad, xctype="GGA")
          rho_A[:, s:e] = ni.eval_rho(mol_nad, ao_chunk, dm_A_nad, xctype="GGA")

      v_nad_xc = gga_pointwise_potential(
          ni,
          xc_nad_use,
          rho_tot,
          shape_3d,
          spacings_np,
          include_divergence=inc_div,
          divergence_method=divergence_method,
      ) - gga_pointwise_potential(
          ni,
          xc_nad_use,
          rho_A,
          shape_3d,
          spacings_np,
          include_divergence=inc_div,
          divergence_method=divergence_method,
      )
      v_nad_ke = gga_pointwise_potential(
          ni,
          ke_code,
          rho_tot,
          shape_3d,
          spacings_np,
          include_divergence=inc_div,
          divergence_method=divergence_method,
      ) - gga_pointwise_potential(
          ni,
          ke_code,
          rho_A,
          shape_3d,
          spacings_np,
          include_divergence=inc_div,
          divergence_method=divergence_method,
      )
      v_nad_xc_3d = np.ascontiguousarray(v_nad_xc.reshape(shape_3d), dtype=np.float64)
      v_nad_ke_3d = np.ascontiguousarray(v_nad_ke.reshape(shape_3d), dtype=np.float64)
    else:
      v_nad_xc_3d = np.zeros(shape_3d, dtype=np.float64)
      v_nad_ke_3d = np.zeros(shape_3d, dtype=np.float64)

    v_es_B_3d = np.ascontiguousarray(v_es_B.reshape(shape_3d), dtype=np.float64)
    v_emb_3d = np.ascontiguousarray(
        v_es_B_3d + v_nad_xc_3d + v_nad_ke_3d, dtype=np.float64
    )

    if far_field_charges in ("conserved", "mulliken_conserved"):
      q_eff_B = q_b_cons.copy()
    elif far_field_charges == "mulliken_net":
      q_eff_B = q_b_raw.copy()
    else:
      q_eff_B = np.ascontiguousarray(z_atoms_B.copy(), dtype=np.float64)

  result = (
      mo_A,
      v_emb_3d,
      box_origin_np,
      spacings_np,
      r_atoms_B,
      q_eff_B,
  )
  if not return_metadata:
    return result

  metadata = FDEGridMetadata(
      mo_A=mo_A,
      mo_B=mo_B,
      dm_A=dm_A,
      dm_B=dm_B,
      atom_idx_A=atom_idx_A_tuple,
      atom_idx_B=atom_idx_B_tuple,
      nelec_A=nelec_A,
      pop_on_A=pop_on_A,
      e_tot_dft=e_tot_dft,
      v_es_B_3d=v_es_B_3d,
      v_nad_xc_3d=v_nad_xc_3d,
      v_nad_ke_3d=v_nad_ke_3d,
      ablation_mode=ablation_mode,
      divergence_method=divergence_method,
      es_method=resolved_es_method,
      q_b_cons=q_b_cons,
      mu_b_cons=mu_b_cons,
      q_b_raw=q_b_raw,
      z_atoms_B=z_atoms_B,
      partition_method="supermolecule_pm",
      xc_scf=xc_scf_use,
      xc_nad=xc_nad_use,
  )
  return result + (metadata,)


def eval_v_emb_numpy(
    r_elec_A: np.ndarray,
    v_emb_3d: np.ndarray,
    box_origin: np.ndarray,
    spacings: np.ndarray,
    r_atoms_B: np.ndarray,
    q_eff_B: np.ndarray,
) -> float | np.ndarray:
  """Evaluates FDE embedding potential summed over active A electrons in pure NumPy."""
  grid = np.ascontiguousarray(v_emb_3d, dtype=np.float64)
  if grid.ndim != 3 or any(n < 3 for n in grid.shape):
    raise ValueError(
        f"v_emb_3d must have 3 dimensions with each >= 3, got {grid.shape}."
    )
  origin = np.asarray(box_origin, dtype=np.float64)
  sp = np.asarray(spacings, dtype=np.float64)
  if origin.shape != (3,) or sp.shape != (3,) or np.any(sp <= 0.0):
    raise ValueError(
        f"box_origin {origin.shape} and spacings {sp.shape} must be valid shape-(3,) arrays."
    )
  q_b = np.asarray(q_eff_B, dtype=np.float64)
  r_b = np.asarray(r_atoms_B, dtype=np.float64)
  if q_b.ndim != 1:
    raise ValueError(f"q_eff_B must be 1D, got {q_b.shape}.")
  if r_b.size == 0 and q_b.shape[0] == 0:
    r_b = r_b.reshape((0, 3))
  if r_b.shape != (q_b.shape[0], 3):
    raise ValueError(
        f"r_atoms_B shape {r_b.shape} does not match q_eff_B shape {q_b.shape}."
    )

  pos = np.asarray(r_elec_A, dtype=np.float64)
  is_scalar = False
  if pos.ndim == 1:
    if pos.shape[0] % 3 != 0:
      raise ValueError(f"1D r_elec_A length must be divisible by 3, got {pos.shape}.")
    is_scalar = True
    pts_batch = pos.reshape((1, -1, 3))
  elif pos.ndim == 2:
    if pos.shape[1] == 3:
      is_scalar = True
      pts_batch = pos.reshape((1, pos.shape[0], 3))
    elif pos.shape[1] % 3 == 0:
      pts_batch = pos.reshape((pos.shape[0], pos.shape[1] // 3, 3))
    else:
      raise ValueError(
          f"2D r_elec_A must have shape (N_A, 3) or (B, 3 * N_A), got {pos.shape}."
      )
  elif pos.ndim == 3 and pos.shape[2] == 3:
    pts_batch = pos
  else:
    raise ValueError(
        f"r_elec_A must have shape (N_A, 3), (3*N_A,), (B, N_A, 3), or (B, 3*N_A), got {pos.shape}."
    )

  batch_size, n_elec, _ = pts_batch.shape
  if n_elec == 0 or batch_size == 0:
    return 0.0 if is_scalar else np.zeros(batch_size, dtype=np.float64)

  flat_pts = pts_batch.reshape((-1, 3))
  idx_float = (flat_pts - origin[None, :]) / sp[None, :]
  nx, ny, nz = grid.shape
  upper = np.array([nx - 2.0, ny - 2.0, nz - 2.0], dtype=np.float64)
  in_box = np.all((idx_float >= 1.0) & (idx_float <= upper[None, :]), axis=-1)

  ix0 = np.clip(np.floor(idx_float[:, 0]).astype(np.int64), 0, nx - 2)
  iy0 = np.clip(np.floor(idx_float[:, 1]).astype(np.int64), 0, ny - 2)
  iz0 = np.clip(np.floor(idx_float[:, 2]).astype(np.int64), 0, nz - 2)
  tx = np.clip(idx_float[:, 0] - ix0, 0.0, 1.0)
  ty = np.clip(idx_float[:, 1] - iy0, 0.0, 1.0)
  tz = np.clip(idx_float[:, 2] - iz0, 0.0, 1.0)

  c000 = grid[ix0, iy0, iz0]
  c001 = grid[ix0, iy0, iz0 + 1]
  c010 = grid[ix0, iy0 + 1, iz0]
  c011 = grid[ix0, iy0 + 1, iz0 + 1]
  c100 = grid[ix0 + 1, iy0, iz0]
  c101 = grid[ix0 + 1, iy0, iz0 + 1]
  c110 = grid[ix0 + 1, iy0 + 1, iz0]
  c111 = grid[ix0 + 1, iy0 + 1, iz0 + 1]

  c00 = c000 * (1.0 - tz) + c001 * tz
  c01 = c010 * (1.0 - tz) + c011 * tz
  c10 = c100 * (1.0 - tz) + c101 * tz
  c11 = c110 * (1.0 - tz) + c111 * tz
  c0 = c00 * (1.0 - ty) + c01 * ty
  c1 = c10 * (1.0 - ty) + c11 * ty
  v_grid = c0 * (1.0 - tx) + c1 * tx

  if q_b.shape[0] == 0:
    v_far = np.zeros_like(v_grid)
  else:
    diff = flat_pts[:, None, :] - r_b[None, :, :]
    dist_b = np.sqrt(np.sum(diff * diff, axis=-1) + 1e-16)
    v_far = -np.sum(q_b[None, :] / np.maximum(dist_b, 1e-6), axis=-1)

  v_point = np.where(in_box, v_grid, v_far).reshape((batch_size, n_elec))
  v_sum = np.sum(v_point, axis=-1)
  if is_scalar:
    return float(v_sum[0])
  return np.ascontiguousarray(v_sum, dtype=np.float64)


def _eval_semilocal_chunk_energy_and_pot(
    ni: numint.NumInt,
    code: str,
    xctype: str,
    rho_4d: np.ndarray,
    weights: np.ndarray,
    need_pot: bool = False,
) -> tuple[float, Optional[np.ndarray], Optional[np.ndarray]]:
  """Evaluates semilocal LDA/GGA energy (+ optional vrho, vsigma) on a Becke block."""
  if xctype == "HF":
    n = len(weights)
    z = np.zeros(n, dtype=np.float64) if need_pot else None
    return 0.0, z, z
  rho_in = rho_4d[0] if xctype == "LDA" else rho_4d[:4]
  exc, vxc, _, _ = ni.eval_xc(code, rho_in, spin=0, deriv=1 if need_pot else 0)
  e_val = float(np.dot(rho_4d[0] * weights, np.asarray(exc, dtype=np.float64)))
  if not need_pot:
    return e_val, None, None
  vrho = np.asarray(vxc[0], dtype=np.float64).ravel()
  if xctype == "LDA" or len(vxc) < 2 or vxc[1] is None:
    vsigma = np.zeros_like(vrho)
  else:
    vsigma = np.asarray(vxc[1], dtype=np.float64).ravel()
  return e_val, vrho, vsigma


def _make_ghost_B_submol(
    mol: gto.Mole,
    atom_idx_A: Sequence[int],
    n_elec_A: int,
) -> gto.Mole:
  """Clones ``mol`` with ``X-`` ghost atoms on B so ``energy_nuc == E_nn^AA``."""
  from pyscf import gto

  set_A = set(int(i) for i in atom_idx_A)
  atom_specs = []
  basis_dict: dict[str, Any] = {}
  mol_basis = getattr(mol, "_basis", {})
  for i in range(mol.natm):
    orig_sym = mol.atom_symbol(i)
    pure_sym = mol.atom_pure_symbol(i)
    coord = tuple(float(x) for x in mol.atom_coord(i, unit="Bohr"))
    lbl = f"{pure_sym}{i}" if i in set_A else f"X-{pure_sym}{i}"
    atom_specs.append((lbl, coord))
    if orig_sym in mol_basis:
      basis_dict[lbl] = mol_basis[orig_sym]
    elif pure_sym in mol_basis:
      basis_dict[lbl] = mol_basis[pure_sym]
    else:
      basis_dict[lbl] = gto.basis.load(mol.basis, pure_sym)
  z_sum_A = int(round(sum(float(mol.atom_charge(i)) for i in set_A)))
  return gto.M(
      atom=atom_specs,
      basis=basis_dict,
      unit="Bohr",
      cart=bool(getattr(mol, "cart", False)),
      charge=z_sum_A - int(n_elec_A),
      spin=0,
      verbose=0,
  )


def compute_linearized_fde_const_energy(
    mol: gto.Mole,
    metadata: FDEGridMetadata,
    fde_data: Optional[Any] = None,
    *,
    box_origin: Optional[np.ndarray] = None,
    spacings: Optional[np.ndarray] = None,
    xc_code: Optional[str] = None,
    ke_code: str = "GGA_K_REVAPBE,",
    grid_level: int = 3,
    include_nad: Optional[bool] = None,
    density_fit: bool | str = "auto",
    max_chunk_mem_mb: float = 512.0,
    eliminate_orth_ke_double_count: bool = True,
) -> dict[str, float]:
  """Computes exact non-double-counted first-order linearized FDE offset terms.

  Eliminates BOTH bugs present in naive Pipek-Mezey FDE constant offsets:
    1. Consistent Becke-grid ``int_rhoA_vnad`` via exact GGA integration-by-parts
       on the same Becke quadrature as ``e_nad_xc`` and ``e_nad_ke`` (removing
       ~4.1 mHa finite-box Riemann discretization bias).
    2. Elimination of Pipek-Mezey ``+Delta T_orth^B`` kinetic double-counting:
       when ``metadata.partition_method == "supermolecule_pm"`` and ``use_nad``
       is True, ``dm_B`` originates from PM-localized orbitals already orthogonal
       to ``mo_A``, so ``Tr(T dm_B) = T_s[rho_B] + Delta T_orth^B``. Solving the
       non-orthogonal embedded Kohn-Sham reference ``dm_A_emb`` on the near-zone
       supermolecule subspace yields the exact non-double-counted subtractive
       offset ``const_energy_with_env = E_KS^sup[dm_tot] - E_KS^A[dm_A_emb]
       - Tr(dm_A_emb V_emb)``.
  """
  import pyscf.lib
  from pyscf import dft
  from pyscf import gto
  from pyscf import scf
  from pyscf.dft import numint

  if not pyscf.lib.param.TMPDIR:
    pyscf.lib.param.TMPDIR = tempfile.gettempdir()
  if not getattr(mol, "_built", False):
    mol.build()

  # Optional fde_data / box_origin validation kept for backward compatibility
  if fde_data is None and (box_origin is not None or spacings is not None):
    if box_origin is None or spacings is None:
      raise ValueError(
          "Provide both box_origin and spacings when passing explicit box kwargs."
      )

  ni = numint.NumInt()
  xc_nad_default = getattr(metadata, "xc_nad", "PBE,PBE")
  xc_use = xc_nad_default if xc_code is None else str(xc_code)
  _, xc_use = _resolve_xc_scf_and_nad(ni, xc_use, None, None)

  if include_nad is None:
    use_nad = getattr(metadata, "ablation_mode", "full") != "electrostatic_only"
  else:
    use_nad = bool(include_nad)

  idx_A = tuple(int(i) for i in metadata.atom_idx_A)
  idx_B = tuple(int(i) for i in metadata.atom_idx_B)
  if not idx_B:
    return {
        "e_nn_AB": 0.0,
        "e_ne_AB": 0.0,
        "e_ks_B": 0.0,
        "e_ks_B_raw_pm": 0.0,
        "delta_t_orth_B": 0.0,
        "e_nad_xc": 0.0,
        "e_nad_ke": 0.0,
        "int_rhoA_vnad": 0.0,
        "const_energy_with_env": 0.0,
        "const_energy_fixed_env": 0.0,
    }

  # Monomer Freeze-and-Thaw metadata path (dm_A on mol_A, dm_B on mol_B)
  if (
      getattr(metadata, "partition_method", "supermolecule_pm") == "monomer_fat"
      and metadata.mol_A is not None
      and metadata.mol_B is not None
  ):
    return _compute_monomer_fat_const_energy(
        mol,
        metadata.mol_A,
        metadata.mol_B,
        metadata,
        xc_nad=xc_use,
        ke_nad=ke_code,
        grid_level=grid_level,
        use_nad=use_nad,
    )

  coords_A = np.stack(
      [np.asarray(mol.atom_coord(ia), dtype=np.float64) for ia in idx_A],
      axis=0,
  )
  z_A = np.array([float(mol.atom_charge(ia)) for ia in idx_A], dtype=np.float64)
  coords_B = np.stack(
      [np.asarray(mol.atom_coord(ib), dtype=np.float64) for ib in idx_B],
      axis=0,
  )
  z_B = np.array([float(mol.atom_charge(ib)) for ib in idx_B], dtype=np.float64)

  dist_AB = np.linalg.norm(coords_A[:, None, :] - coords_B[None, :, :], axis=-1)
  e_nn_AB = float(np.sum((z_A[:, None] * z_B[None, :]) / dist_AB))

  if len(idx_B) >= 2:
    iu, ju = np.triu_indices(len(idx_B), k=1)
    dist_BB = np.linalg.norm(coords_B[iu] - coords_B[ju], axis=-1)
    e_nn_BB = float(np.sum((z_B[iu] * z_B[ju]) / dist_BB))
  else:
    e_nn_BB = 0.0

  dm_A = np.asarray(metadata.dm_A, dtype=np.float64)
  dm_B = np.asarray(metadata.dm_B, dtype=np.float64)
  has_dm_B = bool(np.any(dm_B != 0.0))
  nao = mol.nao_nr()

  if not has_dm_B:
    return {
        "e_nn_AB": float(e_nn_AB),
        "e_ne_AB": 0.0,
        "e_ks_B": float(e_nn_BB),
        "e_ks_B_raw_pm": float(e_nn_BB),
        "delta_t_orth_B": 0.0,
        "e_nad_xc": 0.0,
        "e_nad_ke": 0.0,
        "int_rhoA_vnad": 0.0,
        "const_energy_with_env": float(e_nn_BB + e_nn_AB),
        "const_energy_fixed_env": float(e_nn_AB),
    }

  kin_ao = np.asarray(mol.intor_symmetric("int1e_kin"), dtype=np.float64)
  t_B_pm = float(np.einsum("ij,ji->", kin_ao, dm_B))

  mol_B_nuc = mol.copy()
  mol_B_nuc._atm = mol._atm.copy()
  mol_B_nuc._env = mol._env.copy()
  for ia in idx_A:
    mol_B_nuc._atm[ia, gto.CHARGE_OF] = 0
    if mol_B_nuc._atm[ia, gto.NUC_MOD_OF] == gto.NUC_FRAC_CHARGE:
      mol_B_nuc._env[mol_B_nuc._atm[ia, gto.PTR_FRAC_CHARGE]] = 0.0
  v_nuc_B_ao = np.asarray(mol_B_nuc.intor_symmetric("int1e_nuc"), dtype=np.float64)
  v_nuc_BB = float(np.einsum("ij,ji->", v_nuc_B_ao, dm_B))
  v_nuc_tot_ao = np.asarray(mol.intor_symmetric("int1e_nuc"), dtype=np.float64)
  v_nuc_A_ao = v_nuc_tot_ao - v_nuc_B_ao
  e_ne_AB = float(np.einsum("ij,ji->", v_nuc_A_ao, dm_B))

  use_df = (density_fit is True) or (density_fit == "auto" and nao >= 180)
  if use_df:
    mf_df = dft.RKS(mol, xc=xc_use).density_fit()
    vj_B, _ = mf_df.get_jk(mol, dm_B, with_j=True, with_k=False)
  else:
    vj_B, _ = scf.hf.get_jk(mol, dm_B, with_j=True, with_k=False)
  vj_B_ao = np.asarray(vj_B, dtype=np.float64)
  e_hartree_B = 0.5 * float(np.einsum("ij,ji->", vj_B_ao, dm_B))

  grids = dft.gen_grid.Grids(mol)
  grids.level = int(grid_level)
  grids.build()

  xctype_xc = ni._xc_type(xc_use) if hasattr(ni, "_xc_type") else "GGA"
  xctype_ke = ni._xc_type(ke_code) if hasattr(ni, "_xc_type") else "GGA"
  inc_div = getattr(metadata, "ablation_mode", "full") == "full"

  e_xc_B = 0.0
  e_xc_tot = 0.0
  e_xc_A = 0.0
  e_ke_tot = 0.0
  e_ke_A = 0.0
  e_ke_B = 0.0
  int_rhoA_vnad = 0.0

  for ao, mask, weight, _ in ni.block_loop(mol, grids, nao, deriv=1):
    rho_B_blk = np.asarray(
        ni.eval_rho(mol, ao, dm_B, mask, xctype="GGA"), dtype=np.float64
    )
    eb_xc, _, _ = _eval_semilocal_chunk_energy_and_pot(
        ni, xc_use, xctype_xc, rho_B_blk, weight, need_pot=False
    )
    e_xc_B += eb_xc
    if use_nad:
      rho_A_blk = np.asarray(
          ni.eval_rho(mol, ao, dm_A, mask, xctype="GGA"), dtype=np.float64
      )
      rho_tot_blk = rho_A_blk + rho_B_blk

      et_xc, vr_xc_tot, vs_xc_tot = _eval_semilocal_chunk_energy_and_pot(
          ni, xc_use, xctype_xc, rho_tot_blk, weight, need_pot=True
      )
      ea_xc, vr_xc_A, vs_xc_A = _eval_semilocal_chunk_energy_and_pot(
          ni, xc_use, xctype_xc, rho_A_blk, weight, need_pot=True
      )
      et_ke, vr_ke_tot, vs_ke_tot = _eval_semilocal_chunk_energy_and_pot(
          ni, ke_code, xctype_ke, rho_tot_blk, weight, need_pot=True
      )
      ea_ke, vr_ke_A, vs_ke_A = _eval_semilocal_chunk_energy_and_pot(
          ni, ke_code, xctype_ke, rho_A_blk, weight, need_pot=True
      )
      eb_ke, _, _ = _eval_semilocal_chunk_energy_and_pot(
          ni, ke_code, xctype_ke, rho_B_blk, weight, need_pot=False
      )
      e_xc_tot += et_xc
      e_xc_A += ea_xc
      e_ke_tot += et_ke
      e_ke_A += ea_ke
      e_ke_B += eb_ke

      assert vr_xc_tot is not None and vr_xc_A is not None
      assert vr_ke_tot is not None and vr_ke_A is not None
      assert vs_xc_tot is not None and vs_xc_A is not None
      assert vs_ke_tot is not None and vs_ke_A is not None

      dv_rho = (vr_xc_tot - vr_xc_A) + (vr_ke_tot - vr_ke_A)
      int_blk = np.dot(weight, rho_A_blk[0] * dv_rho)
      if inc_div:
        vs_tot = vs_xc_tot + vs_ke_tot
        vs_A = vs_xc_A + vs_ke_A
        grad_dot = 2.0 * (
            vs_tot * np.einsum("dg,dg->g", rho_A_blk[1:4], rho_tot_blk[1:4])
            - vs_A * np.einsum("dg,dg->g", rho_A_blk[1:4], rho_A_blk[1:4])
        )
        int_blk += np.dot(weight, grad_dot)
      int_rhoA_vnad += float(int_blk)

  if use_nad:
    e_nad_xc = float(e_xc_tot - e_xc_A - e_xc_B)
    e_nad_ke = float(e_ke_tot - e_ke_A - e_ke_B)
  else:
    e_nad_xc = 0.0
    e_nad_ke = 0.0

  e_vv10_nad = float(getattr(metadata, "e_vv10_nad", 0.0)) if use_nad else 0.0
  int_rhoA_vv10 = float(getattr(metadata, "int_rhoA_vv10", 0.0)) if use_nad else 0.0
  e_nad_xc_total = e_nad_xc + e_vv10_nad
  int_rhoA_vnad_total = int_rhoA_vnad + int_rhoA_vv10

  e_ks_B_raw_pm = float(t_B_pm + v_nuc_BB + e_hartree_B + e_xc_B + e_nn_BB)
  const_energy_fixed_env = float(
      e_nn_AB + e_ne_AB + e_nad_xc_total + e_nad_ke - int_rhoA_vnad_total
  )

  delta_t_orth_B = 0.0
  if (
      use_nad
      and inc_div
      and eliminate_orth_ke_double_count
      and getattr(metadata, "partition_method", "supermolecule_pm") == "supermolecule_pm"
  ):
    delta_t_orth_B = _estimate_pm_orth_ke_double_count(
        mol=mol,
        idx_A=idx_A,
        idx_B=idx_B,
        dm_A=dm_A,
        dm_B=dm_B,
        xc_nad=xc_use,
        ke_nad=ke_code,
        grid_level=min(int(grid_level), 3),
        use_df=use_df,
    )

  e_ks_B = float(e_ks_B_raw_pm - delta_t_orth_B)
  const_energy_with_env = float(e_ks_B + const_energy_fixed_env)
  return {
      "e_nn_AB": float(e_nn_AB),
      "e_ne_AB": float(e_ne_AB),
      "e_ks_B": e_ks_B,
      "e_ks_B_raw_pm": e_ks_B_raw_pm,
      "delta_t_orth_B": float(delta_t_orth_B),
      "e_nad_xc": float(e_nad_xc_total),
      "e_nad_ke": float(e_nad_ke),
      "int_rhoA_vnad": float(int_rhoA_vnad_total),
      "const_energy_with_env": const_energy_with_env,
      "const_energy_fixed_env": const_energy_fixed_env,
  }


def _estimate_pm_orth_ke_double_count(
    mol: gto.Mole,
    idx_A: tuple[int, ...],
    idx_B: tuple[int, ...],
    dm_A: np.ndarray,
    dm_B: np.ndarray,
    xc_nad: str,
    ke_nad: str,
    grid_level: int = 3,
    use_df: bool = False,
) -> float:
  """Computes the exact PM kinetic double-counting correction via near-zone RKS.

  In top-down Pipek-Mezey FDE, ``dm_tot = dm_A + dm_B`` has exact supermolecule
  kinetic energy ``Tr(T dm_tot) = T_s[rho_A] + T_s[rho_B] + T_s^nad[rho_A, rho_B]``.
  Adding ``e_nad_ke`` on top of ``Tr(T dm_B)`` overcounts ``const_energy_with_env``
  by ``(E_KS^B[dm_B] + E_es^AB + E_nad - int rho_A v_nad) - (E_KS^sup[dm_tot] -
  E_KS^A[dm_A_emb] - Tr(dm_A_emb V_emb)) = Delta T_orth^B + E_nad^ke_err``.
  """
  from pyscf import dft
  from pyscf import gto
  from pyscf import scf
  from pyscf.dft import numint

  coords_A = np.stack([np.asarray(mol.atom_coord(ia), dtype=np.float64) for ia in idx_A], axis=0)
  coords_B = np.stack([np.asarray(mol.atom_coord(ib), dtype=np.float64) for ib in idx_B], axis=0)
  min_dist_B = np.min(np.linalg.norm(coords_B[:, None, :] - coords_A[None, :, :], axis=-1), axis=-1)

  # Screen to atoms within 7.0 Bohr of subsystem A when supermolecule is huge
  if mol.nao_nr() > 220:
    near_B = [idx_B[k] for k in np.where(min_dist_B <= 7.0)[0]]
    if not near_B:
      return 0.0
    keep_atoms = sorted(set(idx_A) | set(near_B))
    # Build compact molecule containing only keep_atoms
    atom_specs = [(mol.atom_symbol(i), mol.atom_coord(i, unit="Bohr")) for i in keep_atoms]
    basis_map = {}
    aos = mol.aoslice_by_atom()
    ao_keep: list[int] = []
    new_idx_A: list[int] = []
    new_idx_B: list[int] = []
    set_A = set(idx_A)
    for new_i, orig_i in enumerate(keep_atoms):
      lbl = f"{mol.atom_pure_symbol(orig_i)}{new_i}"
      atom_specs[new_i] = (lbl, atom_specs[new_i][1])
      basis_map[lbl] = mol._basis[mol.atom_symbol(orig_i)] if mol.atom_symbol(orig_i) in getattr(mol, "_basis", {}) else mol.basis
      ao_keep.extend(range(int(aos[orig_i, 2]), int(aos[orig_i, 3])))
      if orig_i in set_A:
        new_idx_A.append(new_i)
      else:
        new_idx_B.append(new_i)
    sub_mol = gto.M(atom=atom_specs, basis=basis_map, unit="Bohr", spin=0, verbose=0)
    idx_arr = np.array(ao_keep, dtype=np.int64)
    dm_A_sub = np.ascontiguousarray(dm_A[np.ix_(idx_arr, idx_arr)], dtype=np.float64)
    dm_B_sub = np.ascontiguousarray(dm_B[np.ix_(idx_arr, idx_arr)], dtype=np.float64)
    idx_A_sub = tuple(new_idx_A)
    idx_B_sub = tuple(new_idx_B)
  else:
    sub_mol = mol
    dm_A_sub = dm_A
    dm_B_sub = dm_B
    idx_A_sub = idx_A
    idx_B_sub = idx_B

  ovlp = np.asarray(sub_mol.intor_symmetric("int1e_ovlp"), dtype=np.float64)
  n_elec_A = int(round(float(np.einsum("ij,ji->", dm_A_sub, ovlp))))
  if n_elec_A <= 0 or n_elec_A % 2 != 0:
    return 0.0

  ni = numint.NumInt()
  grids = dft.gen_grid.Grids(sub_mol)
  grids.level = int(grid_level)
  grids.build()

  dm_tot_sub = dm_A_sub + dm_B_sub
  kin = np.asarray(sub_mol.intor_symmetric("int1e_kin"), dtype=np.float64)
  mol_B_nuc = sub_mol.copy()
  mol_B_nuc._atm = sub_mol._atm.copy()
  mol_B_nuc._env = sub_mol._env.copy()
  for ia in idx_A_sub:
    mol_B_nuc._atm[ia, gto.CHARGE_OF] = 0
  v_nuc_B = np.asarray(mol_B_nuc.intor_symmetric("int1e_nuc"), dtype=np.float64)
  v_nuc_tot = np.asarray(sub_mol.intor_symmetric("int1e_nuc"), dtype=np.float64)
  v_nuc_A = v_nuc_tot - v_nuc_B

  if use_df and sub_mol.nao_nr() >= 180:
    mf_jk = dft.RKS(sub_mol, xc=xc_nad).density_fit()
    vj_A0, _ = mf_jk.get_jk(sub_mol, dm_A_sub, with_j=True, with_k=False)
    vj_B, _ = mf_jk.get_jk(sub_mol, dm_B_sub, with_j=True, with_k=False)
  else:
    vj_A0, _ = scf.hf.get_jk(sub_mol, dm_A_sub, with_j=True, with_k=False)
    vj_B, _ = scf.hf.get_jk(sub_mol, dm_B_sub, with_j=True, with_k=False)

  _, e_xc_tot, v_xc_tot = ni.nr_rks(sub_mol, grids, xc_nad, dm_tot_sub)
  _, e_xc_A0, v_xc_A0 = ni.nr_rks(sub_mol, grids, xc_nad, dm_A_sub)
  _, e_xc_B, _ = ni.nr_rks(sub_mol, grids, xc_nad, dm_B_sub)
  _, e_ke_tot, v_ke_tot = ni.nr_rks(sub_mol, grids, ke_nad, dm_tot_sub)
  _, e_ke_A0, v_ke_A0 = ni.nr_rks(sub_mol, grids, ke_nad, dm_A_sub)
  _, e_ke_B, _ = ni.nr_rks(sub_mol, grids, ke_nad, dm_B_sub)

  v_nad_ao = (v_xc_tot - v_xc_A0) + (v_ke_tot - v_ke_A0)
  v_emb_ao = v_nuc_B + vj_B + v_nad_ao

  mol_emb = _make_ghost_B_submol(sub_mol, idx_A_sub, n_elec_A)
  mf_emb = dft.RKS(mol_emb, xc=xc_nad)
  if use_df and sub_mol.nao_nr() >= 180:
    mf_emb = mf_emb.density_fit()
  mf_emb.chkfile = False
  mf_emb.grids = grids
  mf_emb.conv_tol = 1e-9
  mf_emb.max_cycle = 80
  h_core_A = kin + v_nuc_A + v_emb_ao
  mf_emb.get_hcore = lambda *args: h_core_A
  mf_emb.kernel(dm_A_sub)
  if not mf_emb.converged:
    mf_emb.level_shift = 0.3
    mf_emb.damp = 0.4
    mf_emb.kernel(dm_A_sub)

  e_tot_sup_sub = (
      float(np.einsum("ij,ji->", kin + v_nuc_tot + 0.5 * (vj_A0 + vj_B), dm_tot_sub))
      + float(e_xc_tot)
      + float(sub_mol.energy_nuc())
  )
  # Compare naive PM const_with_env on sub_mol vs exact subtractive const_with_env:
  cA = np.stack([np.asarray(sub_mol.atom_coord(ia), dtype=np.float64) for ia in idx_A_sub], axis=0)
  zA = np.array([float(sub_mol.atom_charge(ia)) for ia in idx_A_sub], dtype=np.float64)
  cB = np.stack([np.asarray(sub_mol.atom_coord(ib), dtype=np.float64) for ib in idx_B_sub], axis=0)
  zB = np.array([float(sub_mol.atom_charge(ib)) for ib in idx_B_sub], dtype=np.float64)
  e_nn_AB_s = float(np.sum((zA[:, None] * zB[None, :]) / np.linalg.norm(cA[:, None, :] - cB[None, :, :], axis=-1)))
  if len(idx_B_sub) >= 2:
    iu, ju = np.triu_indices(len(idx_B_sub), k=1)
    e_nn_BB_s = float(np.sum((zB[iu] * zB[ju]) / np.linalg.norm(cB[iu] - cB[ju], axis=-1)))
  else:
    e_nn_BB_s = 0.0

  e_ks_B_pm_s = (
      float(np.einsum("ij,ji->", kin + v_nuc_B + 0.5 * vj_B, dm_B_sub))
      + float(e_xc_B)
      + e_nn_BB_s
  )
  e_ne_AB_s = float(np.einsum("ij,ji->", v_nuc_A, dm_B_sub))
  e_nad_s = float((e_xc_tot - e_xc_A0 - e_xc_B) + (e_ke_tot - e_ke_A0 - e_ke_B))
  int_vnad_s = float(np.einsum("ij,ji->", dm_A_sub, v_nad_ao))
  const_pm_s = e_ks_B_pm_s + e_nn_AB_s + e_ne_AB_s + e_nad_s - int_vnad_s

  const_sub_s = float(e_tot_sup_sub - float(mf_emb.e_tot))
  return float(const_pm_s - const_sub_s)


def _compute_monomer_fat_const_energy(
    super_mol: gto.Mole,
    mol_A: gto.Mole,
    mol_B: gto.Mole,
    metadata: FDEGridMetadata,
    *,
    xc_nad: str = "PBE,PBE",
    ke_nad: str = "GGA_K_REVAPBE,",
    grid_level: int = 3,
    use_nad: bool = True,
) -> dict[str, float]:
  """Computes exact non-double-counted constant energy for Monomer Freeze-and-Thaw."""
  from pyscf import dft
  from pyscf.dft import numint

  ni = numint.NumInt()
  grids = dft.gen_grid.Grids(super_mol)
  grids.level = int(grid_level)
  grids.build()

  coords = np.asarray(grids.coords, dtype=np.float64)
  weights = np.asarray(grids.weights, dtype=np.float64)
  ao_A = np.asarray(ni.eval_ao(mol_A, coords, deriv=1), dtype=np.float64)
  ao_B = np.asarray(ni.eval_ao(mol_B, coords, deriv=1), dtype=np.float64)

  dm_A = np.asarray(metadata.dm_A, dtype=np.float64)
  dm_B = np.asarray(metadata.dm_B, dtype=np.float64)
  rho_A = np.asarray(ni.eval_rho(mol_A, ao_A, dm_A, xctype="GGA"), dtype=np.float64)
  rho_B = np.asarray(ni.eval_rho(mol_B, ao_B, dm_B, xctype="GGA"), dtype=np.float64)
  rho_tot = rho_A + rho_B

  cA = mol_A.atom_coords()
  zA = mol_A.atom_charges().astype(np.float64)
  cB = mol_B.atom_coords()
  zB = mol_B.atom_charges().astype(np.float64)
  e_nn_AB = float(np.sum((zA[:, None] * zB[None, :]) / np.linalg.norm(cA[:, None, :] - cB[None, :, :], axis=-1)))

  v_nuc_A_on_B = np.zeros((mol_B.nao_nr(), mol_B.nao_nr()), dtype=np.float64)
  for ia in range(mol_A.natm):
    za = float(mol_A.atom_charge(ia))
    if za == 0.0:
      continue
    mol_B.set_rinv_origin(mol_A.atom_coord(ia))
    v_nuc_A_on_B -= za * mol_B.intor_symmetric("int1e_rinv")
  e_ne_AB = float(np.einsum("ij,ji->", v_nuc_A_on_B, dm_B))

  mf_B_eval = dft.RKS(mol_B, xc=metadata.xc_scf)
  mf_B_eval.chkfile = False
  e_ks_B = float(mf_B_eval.energy_tot(dm=dm_B))

  if use_nad:
    exc_tot, vxc_tot, _, _ = ni.eval_xc(xc_nad, rho_tot, spin=0, deriv=1)
    exc_A, vxc_A, _, _ = ni.eval_xc(xc_nad, rho_A, spin=0, deriv=1)
    exc_B, _, _, _ = ni.eval_xc(xc_nad, rho_B, spin=0, deriv=0)

    eke_tot, vke_tot, _, _ = ni.eval_xc(ke_nad, rho_tot, spin=0, deriv=1)
    eke_A, vke_A, _, _ = ni.eval_xc(ke_nad, rho_A, spin=0, deriv=1)
    eke_B, _, _, _ = ni.eval_xc(ke_nad, rho_B, spin=0, deriv=0)

    e_nad_xc = float(np.dot(weights, rho_tot[0] * exc_tot - rho_A[0] * exc_A - rho_B[0] * exc_B))
    e_nad_ke = float(np.dot(weights, rho_tot[0] * eke_tot - rho_A[0] * eke_A - rho_B[0] * eke_B))

    dv_rho = (vxc_tot[0] - vxc_A[0]) + (vke_tot[0] - vke_A[0])
    vs_tot = vxc_tot[1] + vke_tot[1]
    vs_A = vxc_A[1] + vke_A[1]
    int_rhoA_vnad = float(
        np.dot(
            weights,
            rho_A[0] * dv_rho
            + 2.0
            * (
                vs_tot * np.einsum("dg,dg->g", rho_A[1:4], rho_tot[1:4])
                - vs_A * np.einsum("dg,dg->g", rho_A[1:4], rho_A[1:4])
            ),
        )
    )
    e_nad_xc += float(metadata.e_vv10_nad)
    int_rhoA_vnad += float(metadata.int_rhoA_vv10)
  else:
    e_nad_xc = 0.0
    e_nad_ke = 0.0
    int_rhoA_vnad = 0.0

  const_fixed = float(e_nn_AB + e_ne_AB + e_nad_xc + e_nad_ke - int_rhoA_vnad)
  const_with_env = float(e_ks_B + const_fixed)
  return {
      "e_nn_AB": e_nn_AB,
      "e_ne_AB": e_ne_AB,
      "e_ks_B": e_ks_B,
      "e_ks_B_raw_pm": e_ks_B,
      "delta_t_orth_B": 0.0,
      "e_nad_xc": e_nad_xc,
      "e_nad_ke": e_nad_ke,
      "int_rhoA_vnad": int_rhoA_vnad,
      "const_energy_with_env": const_with_env,
      "const_energy_fixed_env": const_fixed,
  }


def _eval_vv10_nad_grid_and_becke(
    mol_A: gto.Mole,
    dm_A: np.ndarray,
    mol_B: gto.Mole,
    dm_B: np.ndarray,
    super_mol: gto.Mole,
    box_coords: np.ndarray,
    grid_shape: tuple[int, int, int],
    spacings: np.ndarray,
    rho_A_box_4d: np.ndarray,
    rho_tot_box_4d: np.ndarray,
    vv10_grid_level: int = 1,
    nlc_pars: tuple[float, float] = (5.9, 0.0093),
    chunk_size: int = 16384,
) -> tuple[np.ndarray, float, float, np.ndarray]:
  """Evaluates VV10 non-additive potential on the 3D box AND Becke energy/AO matrix."""
  from pyscf import dft
  from pyscf.dft import numint
  from pyscf.dft.numint import _vv10nlc

  ni = numint.NumInt()
  vv_grids = dft.gen_grid.Grids(super_mol)
  vv_grids.level = int(vv10_grid_level)
  vv_grids.build()

  vv_coords_raw = np.asarray(vv_grids.coords, dtype=np.float64)
  vv_weights_raw = np.asarray(vv_grids.weights, dtype=np.float64)
  ao_A_vv = np.asarray(ni.eval_ao(mol_A, vv_coords_raw, deriv=1), dtype=np.float64)
  ao_B_vv = np.asarray(ni.eval_ao(mol_B, vv_coords_raw, deriv=1), dtype=np.float64)

  rho_A_vv = np.asarray(ni.eval_rho(mol_A, ao_A_vv, dm_A, xctype="GGA"), dtype=np.float64)
  rho_B_vv = np.asarray(ni.eval_rho(mol_B, ao_B_vv, dm_B, xctype="GGA"), dtype=np.float64)
  rho_tot_vv = rho_A_vv + rho_B_vv

  keep_tot = rho_tot_vv[0] > 1e-10
  keep_A = rho_A_vv[0] > 1e-10
  keep_B = rho_B_vv[0] > 1e-10

  e_tot_b, v_tot_b = _vv10nlc(
      rho_tot_vv, vv_coords_raw, rho_tot_vv[:, keep_tot], vv_weights_raw[keep_tot], vv_coords_raw[keep_tot], nlc_pars
  )
  e_A_b, v_A_b = _vv10nlc(
      rho_A_vv, vv_coords_raw, rho_A_vv[:, keep_A], vv_weights_raw[keep_A], vv_coords_raw[keep_A], nlc_pars
  )
  e_B_b, _ = _vv10nlc(
      rho_B_vv, vv_coords_raw, rho_B_vv[:, keep_B], vv_weights_raw[keep_B], vv_coords_raw[keep_B], nlc_pars
  )

  e_vv10_nad = float(
      np.dot(rho_tot_vv[0] * vv_weights_raw, e_tot_b)
      - np.dot(rho_A_vv[0] * vv_weights_raw, e_A_b)
      - np.dot(rho_B_vv[0] * vv_weights_raw, e_B_b)
  )
  dv_rho_b = v_tot_b[0] - v_A_b[0]
  vec_grad_b = 2.0 * (v_tot_b[1][None, :] * rho_tot_vv[1:4] - v_A_b[1][None, :] * rho_A_vv[1:4])
  wv = np.empty((4, len(vv_weights_raw)), dtype=np.float64)
  wv[0] = 0.5 * vv_weights_raw * dv_rho_b
  wv[1:4] = vv_weights_raw[None, :] * vec_grad_b
  aow = (
      ao_A_vv[0] * wv[0, :, None]
      + ao_A_vv[1] * wv[1, :, None]
      + ao_A_vv[2] * wv[2, :, None]
      + ao_A_vv[3] * wv[3, :, None]
  )
  vmat_vv = ao_A_vv[0].T @ aow
  v_vv10_ao = vmat_vv + vmat_vv.T
  int_rhoA_vv10 = float(np.einsum("ij,ji->", v_vv10_ao, dm_A))

  # Evaluate smooth real-space multiplicative v_disp^nad,VV10(r) on the 3D box grid
  n_box = box_coords.shape[0]
  vrho_tot_box = np.zeros(n_box, dtype=np.float64)
  vsigma_tot_box = np.zeros(n_box, dtype=np.float64)
  vrho_A_box = np.zeros(n_box, dtype=np.float64)
  vsigma_A_box = np.zeros(n_box, dtype=np.float64)

  rt_src = np.ascontiguousarray(rho_tot_vv[:, keep_tot], dtype=np.float64)
  wt_src = np.ascontiguousarray(vv_weights_raw[keep_tot], dtype=np.float64)
  ct_src = np.ascontiguousarray(vv_coords_raw[keep_tot], dtype=np.float64)

  ra_src = np.ascontiguousarray(rho_A_vv[:, keep_A], dtype=np.float64)
  wa_src = np.ascontiguousarray(vv_weights_raw[keep_A], dtype=np.float64)
  ca_src = np.ascontiguousarray(vv_coords_raw[keep_A], dtype=np.float64)

  for s in range(0, n_box, chunk_size):
    e = min(s + chunk_size, n_box)
    _, (vrt, vst) = _vv10nlc(
        np.ascontiguousarray(rho_tot_box_4d[:, s:e]),
        box_coords[s:e],
        rt_src,
        wt_src,
        ct_src,
        nlc_pars,
    )
    _, (vra, vsa) = _vv10nlc(
        np.ascontiguousarray(rho_A_box_4d[:, s:e]),
        box_coords[s:e],
        ra_src,
        wa_src,
        ca_src,
        nlc_pars,
    )
    vrho_tot_box[s:e] = vrt
    vsigma_tot_box[s:e] = vst
    vrho_A_box[s:e] = vra
    vsigma_A_box[s:e] = vsa

  def _div_vv10(vr: np.ndarray, vs: np.ndarray, rho4: np.ndarray) -> np.ndarray:
    vr_3d = vr.reshape(grid_shape)
    vs_3d = vs.reshape(grid_shape)
    gr_3d = rho4[1:4].reshape((3,) + grid_shape)
    div_term = sum(
        np.gradient(
            2.0 * vs_3d * gr_3d[d],
            float(spacings[d]),
            axis=d,
            edge_order=2 if grid_shape[d] >= 3 else 1,
        )
        for d in range(3)
    )
    return vr_3d - div_term

  v_vv10_3d = np.ascontiguousarray(
      _div_vv10(vrho_tot_box, vsigma_tot_box, rho_tot_box_4d)
      - _div_vv10(vrho_A_box, vsigma_A_box, rho_A_box_4d),
      dtype=np.float64,
  )
  return v_vv10_3d, e_vv10_nad, int_rhoA_vv10, np.ascontiguousarray(v_vv10_ao, dtype=np.float64)


def run_monomer_fat_pyscf(
    mol_A: gto.Mole,
    mol_B: gto.Mole,
    *,
    box_origin: Optional[np.ndarray] = None,
    box_lengths: Optional[np.ndarray] = None,
    box_padding: float = 6.0,
    grid_shape: tuple[int, int, int] = (48, 48, 48),
    xc_scf: str = "PBE0",
    xc_nad: str = "PBE,PBE",
    ke_nad: str = "GGA_K_REVAPBE,",
    use_vv10: bool = True,
    vv10_pars: tuple[float, float] = (5.9, 0.0093),
    max_macro: int = 8,
    conv_tol: float = 1e-6,
    damp: float = 0.3,
    becke_level: int = 3,
    vv10_grid_level: int = 1,
    divergence_method: str = "analytical",
    es_method: str = "auto",
    near_ao_cutoff_bohr: Optional[float] = 5.5,
    dm_A_fixed: Optional[np.ndarray] = None,
    dm_B_init: Optional[np.ndarray] = None,
    include_const_energy: bool | str = "with_env",
) -> dict[str, Any]:
  """Runs Bottom-Up Monomer Freeze-and-Thaw FDE (``FaT-PBE0 + VV10``).

  Eliminates mixed-basis BSSE fake-cation charge leaks by construction
  (``sum_b q_b_cons == Q_B_exact`` with zero AO borrowing across monomers),
  eliminates Pipek-Mezey ``Delta T_orth^B`` kinetic double-counting, mitigates
  GGA self-interaction delocalization via hybrid ``xc_scf="PBE0"``, and bakes
  the exact non-local VV10 dispersion potential ``v_disp^{nad,VV10}(r)`` into
  ``v_emb_3d`` at zero runtime VMC cost.
  """
  import pyscf.lib
  from pyscf import dft
  from pyscf import gto
  from pyscf.dft import numint
  from pyscf.scf import jk

  if not pyscf.lib.param.TMPDIR:
    pyscf.lib.param.TMPDIR = tempfile.gettempdir()
  if not getattr(mol_A, "_built", False):
    mol_A.build()
  if not getattr(mol_B, "_built", False):
    mol_B.build()

  # Assemble combined geometry Mole for Becke grid and bounding box
  atoms_combined = [
      (mol_A.atom_pure_symbol(i), tuple(mol_A.atom_coord(i, unit="Bohr")))
      for i in range(mol_A.natm)
  ] + [
      (mol_B.atom_pure_symbol(j), tuple(mol_B.atom_coord(j, unit="Bohr")))
      for j in range(mol_B.natm)
  ]
  super_geom = gto.M(
      atom=atoms_combined,
      basis="sto-3g",
      unit="Bohr",
      charge=int(mol_A.charge) + int(mol_B.charge),
      spin=int(mol_A.spin) + int(mol_B.spin),
      verbose=0,
  )
  atom_idx_A = tuple(range(mol_A.natm))
  atom_idx_B = tuple(range(mol_A.natm, mol_A.natm + mol_B.natm))

  if box_origin is None or box_lengths is None:
    auto_orig, auto_len = compute_auto_box(super_geom, atom_idx_A, padding=box_padding)
    origin_np = auto_orig if box_origin is None else np.ascontiguousarray(box_origin, dtype=np.float64)
    lengths_np = auto_len if box_lengths is None else np.ascontiguousarray(box_lengths, dtype=np.float64)
  else:
    origin_np = np.ascontiguousarray(box_origin, dtype=np.float64)
    lengths_np = np.ascontiguousarray(box_lengths, dtype=np.float64)

  ni = numint.NumInt()
  grids = dft.gen_grid.Grids(super_geom)
  grids.level = int(becke_level)
  grids.build()
  b_coords = np.asarray(grids.coords, dtype=np.float64)
  b_weights = np.asarray(grids.weights, dtype=np.float64)
  ao_A_b = np.asarray(ni.eval_ao(mol_A, b_coords, deriv=1), dtype=np.float64)
  ao_B_b = np.asarray(ni.eval_ao(mol_B, b_coords, deriv=1), dtype=np.float64)

  hcore_A0 = np.asarray(
      mol_A.intor_symmetric("int1e_kin")
      + mol_A.intor_symmetric("int1e_nuc")
      + (mol_A.intor_symmetric("ECPscalar") if mol_A.has_ecp() else 0.0),
      dtype=np.float64,
  )
  hcore_B0 = np.asarray(
      mol_B.intor_symmetric("int1e_kin")
      + mol_B.intor_symmetric("int1e_nuc")
      + (mol_B.intor_symmetric("ECPscalar") if mol_B.has_ecp() else 0.0),
      dtype=np.float64,
  )

  def _cross_nuc(m_tgt: gto.Mole, m_src: gto.Mole) -> np.ndarray:
    out = np.zeros((m_tgt.nao_nr(), m_tgt.nao_nr()), dtype=np.float64)
    for j in range(m_src.natm):
      zj = float(m_src.atom_charge(j))
      if zj == 0.0:
        continue
      m_tgt.set_rinv_origin(m_src.atom_coord(j))
      out -= zj * m_tgt.intor_symmetric("int1e_rinv")
    return out

  v_nuc_B_on_A = _cross_nuc(mol_A, mol_B)
  v_nuc_A_on_B = _cross_nuc(mol_B, mol_A)

  def _gga_nad_vmat(ao_t: np.ndarray, rho_t: np.ndarray, rho_o: np.ndarray) -> np.ndarray:
    rho_tot_g = rho_t + rho_o
    _, vxc_tot, _, _ = ni.eval_xc(xc_nad, rho_tot_g, spin=0, deriv=1)
    _, vxc_t, _, _ = ni.eval_xc(xc_nad, rho_t, spin=0, deriv=1)
    _, vke_tot, _, _ = ni.eval_xc(ke_nad, rho_tot_g, spin=0, deriv=1)
    _, vke_t, _, _ = ni.eval_xc(ke_nad, rho_t, spin=0, deriv=1)
    dv_rho = (vxc_tot[0] - vxc_t[0]) + (vke_tot[0] - vke_t[0])
    vs_tot = vxc_tot[1] + vke_tot[1]
    vs_t = vxc_t[1] + vke_t[1]
    vec_grad = 2.0 * (vs_tot[None, :] * rho_tot_g[1:4] - vs_t[None, :] * rho_t[1:4])
    wv = np.empty((4, len(b_weights)), dtype=np.float64)
    wv[0] = 0.5 * b_weights * dv_rho
    wv[1:4] = b_weights[None, :] * vec_grad
    aow = (
        ao_t[0] * wv[0, :, None]
        + ao_t[1] * wv[1, :, None]
        + ao_t[2] * wv[2, :, None]
        + ao_t[3] * wv[3, :, None]
    )
    vmat = ao_t[0].T @ aow
    return vmat + vmat.T

  def _solve_monomer_A(v_emb_ao_a: np.ndarray, dm_init: Optional[np.ndarray]) -> tuple[Any, np.ndarray]:
    if mol_A.spin == 0:
      mf_a = dft.RKS(mol_A, xc=xc_scf)
      mf_a.chkfile = False
      mf_a.get_hcore = lambda *args: hcore_A0 + v_emb_ao_a
      mf_a.run(dm_init)
      if not mf_a.converged:
        mf_a.level_shift = 0.3
        mf_a.damp = 0.4
        mf_a.run(dm_init)
      return mf_a, np.asarray(mf_a.make_rdm1(), dtype=np.float64)
    mf_a = dft.UKS(mol_A, xc=xc_scf)
    mf_a.chkfile = False
    mf_a.get_hcore = lambda *args: hcore_A0 + v_emb_ao_a
    mf_a.run()
    dm_u = np.asarray(mf_a.make_rdm1(), dtype=np.float64)
    return mf_a, dm_u[0] + dm_u[1]

  # Initial densities
  mf_A_last = None
  if dm_A_fixed is not None:
    dm_A = np.asarray(dm_A_fixed, dtype=np.float64).copy()
  else:
    mf_A_last, dm_A = _solve_monomer_A(np.zeros_like(hcore_A0), None)

  if dm_B_init is not None:
    dm_B = np.asarray(dm_B_init, dtype=np.float64).copy()
    mf_B_last = dft.RKS(mol_B, xc=xc_scf)
    mf_B_last.chkfile = False
  else:
    mf_B_last = dft.RKS(mol_B, xc=xc_scf)
    mf_B_last.chkfile = False
    mf_B_last.run()
    dm_B = np.asarray(mf_B_last.make_rdm1(), dtype=np.float64)

  # Freeze-and-Thaw macro-cycles
  n_macro_done = 0
  for _ in range(max(1, int(max_macro))):
    n_macro_done += 1
    # Relax B in field of dm_A
    for _ in range(5):
      rho_A_g = np.asarray(ni.eval_rho(mol_A, ao_A_b, dm_A, xctype="GGA"), dtype=np.float64)
      rho_B_g = np.asarray(ni.eval_rho(mol_B, ao_B_b, dm_B, xctype="GGA"), dtype=np.float64)
      vj_A_on_B = jk.get_jk(
          (mol_B, mol_B, mol_A, mol_A), dm_A, scripts="ijkl,lk->ij", intor="int2e"
      )
      v_emb_B = v_nuc_A_on_B + vj_A_on_B + _gga_nad_vmat(ao_B_b, rho_B_g, rho_A_g)
      mf_B = dft.RKS(mol_B, xc=xc_scf)
      mf_B.chkfile = False
      mf_B.get_hcore = lambda *args, h=hcore_B0 + v_emb_B: h
      mf_B.run(dm_B)
      dm_B_next = np.asarray(mf_B.make_rdm1(), dtype=np.float64)
      diff_b = float(np.max(np.abs(dm_B_next - dm_B)))
      dm_B = (1.0 - damp) * dm_B_next + damp * dm_B
      mf_B_last = mf_B
      if diff_b < conv_tol * 0.5:
        dm_B = dm_B_next
        break

    if dm_A_fixed is not None:
      break

    rho_A_g = np.asarray(ni.eval_rho(mol_A, ao_A_b, dm_A, xctype="GGA"), dtype=np.float64)
    rho_B_g = np.asarray(ni.eval_rho(mol_B, ao_B_b, dm_B, xctype="GGA"), dtype=np.float64)
    vj_B_on_A = jk.get_jk(
        (mol_A, mol_A, mol_B, mol_B), dm_B, scripts="ijkl,lk->ij", intor="int2e"
    )
    v_emb_A_ao = v_nuc_B_on_A + vj_B_on_A + _gga_nad_vmat(ao_A_b, rho_A_g, rho_B_g)
    mf_A_last, dm_A_next = _solve_monomer_A(v_emb_A_ao, dm_A)
    err_macro = float(np.max(np.abs(dm_A_next - dm_A)))
    dm_A = (1.0 - damp) * dm_A_next + damp * dm_A
    if err_macro < conv_tol:
      dm_A = dm_A_next
      break

  # Build final exact AO embedding matrix on A + 3D Cartesian grid
  rho_A_g = np.asarray(ni.eval_rho(mol_A, ao_A_b, dm_A, xctype="GGA"), dtype=np.float64)
  rho_B_g = np.asarray(ni.eval_rho(mol_B, ao_B_b, dm_B, xctype="GGA"), dtype=np.float64)
  vj_B_on_A = jk.get_jk(
      (mol_A, mol_A, mol_B, mol_B), dm_B, scripts="ijkl,lk->ij", intor="int2e"
  )
  v_emb_ao = v_nuc_B_on_A + vj_B_on_A + _gga_nad_vmat(ao_A_b, rho_A_g, rho_B_g)
  if mf_A_last is None:
    mf_A_last, _ = _solve_monomer_A(v_emb_ao, None)

  shape_3d = (int(grid_shape[0]), int(grid_shape[1]), int(grid_shape[2]))
  box_max_np = origin_np + lengths_np
  axes = [
      np.linspace(origin_np[d], box_max_np[d], shape_3d[d], dtype=np.float64)
      for d in range(3)
  ]
  spacings_np = np.ascontiguousarray(
      [axes[d][1] - axes[d][0] for d in range(3)], dtype=np.float64
  )
  gx, gy, gz = np.meshgrid(*axes, indexing="ij")
  coords = np.ascontiguousarray(
      np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=-1), dtype=np.float64
  )
  n_grids = coords.shape[0]

  r_atoms_B = np.ascontiguousarray(mol_B.atom_coords(), dtype=np.float64)
  z_atoms_B = np.ascontiguousarray(mol_B.atom_charges().astype(np.float64), dtype=np.float64)

  # Strict monomer basis: zero BSSE leak onto A! Compute conserved q & mu on B:
  mp_B = compute_conserved_multipoles_B(
      mol_B, dm_B, (), tuple(range(mol_B.natm))
  )
  q_b_cons = mp_B["q_b_cons"]
  mu_b_cons = mp_B["mu_b_cons"]

  v_es_B = np.zeros(n_grids, dtype=np.float64)
  for s in range(0, n_grids, 16384):
    e = min(s + 16384, n_grids)
    for rb, zb in zip(r_atoms_B, z_atoms_B):
      v_es_B[s:e] -= zb / np.maximum(np.linalg.norm(coords[s:e] - rb[None, :], axis=-1), 1e-8)

  resolved_es = ("df_aux" if mol_B.nao_nr() >= 180 else "int1e_grids") if es_method == "auto" else es_method
  if resolved_es == "gpu_int3c1e":
    try:
      (vh_B,) = eval_exact_int1e_grids_gpu(mol_B, dm_B, [coords])
      v_es_B += vh_B
    except Exception:  # pylint: disable=broad-except
      aux_B, c_aux_B = _fit_df_auxiliary_density(mol_B, dm_B)
      v_es_B += _eval_df_hartree_two_zone(aux_B, c_aux_B, coords, axes, origin_np, box_max_np)
  elif resolved_es in ("df_aux", "df_cheb"):
    aux_B, c_aux_B = _fit_df_auxiliary_density(mol_B, dm_B)
    v_es_B += _eval_df_hartree_two_zone(aux_B, c_aux_B, coords, axes, origin_np, box_max_np)
  else:
    dm_B_flat = dm_B.ravel()
    step = _effective_grid_chunk_size(8192, mol_B.nao_nr(), 512.0)
    for s in range(0, n_grids, step):
      e = min(s + step, n_grids)
      v_es_B[s:e] += mol_B.intor("int1e_grids", grids=coords[s:e]).reshape(e - s, -1) @ dm_B_flat

  # Near-AO screened B density + full monomer A density on 3D grid
  if near_ao_cutoff_bohr is not None and near_ao_cutoff_bohr > 0.0:
    d_box_B = _dist_points_to_box(r_atoms_B, origin_np, box_max_np)
    near_B_idx = [k for k in range(mol_B.natm) if d_box_B[k] <= float(near_ao_cutoff_bohr)]
  else:
    near_B_idx = list(range(mol_B.natm))

  if 0 < len(near_B_idx) < mol_B.natm:
    mol_B_nad, idx_ao_B_nad = build_submol_for_atoms(mol_B, near_B_idx)
    dm_B_nad = np.ascontiguousarray(dm_B[np.ix_(idx_ao_B_nad, idx_ao_B_nad)], dtype=np.float64)
  else:
    mol_B_nad = mol_B
    dm_B_nad = dm_B

  use_an = divergence_method == "analytical"
  n_rows = 10 if use_an else 4
  rho_A_box = np.zeros((n_rows, n_grids), dtype=np.float64)
  rho_B_box = np.zeros((n_rows, n_grids), dtype=np.float64)
  for s in range(0, n_grids, 16384):
    e = min(s + 16384, n_grids)
    if use_an:
      ao2_a = ni.eval_ao(mol_A, coords[s:e], deriv=2)
      rho_A_box[:, s:e] = eval_rho_with_hessian(ao2_a, dm_A)
      if len(near_B_idx) > 0:
        ao2_b = ni.eval_ao(mol_B_nad, coords[s:e], deriv=2)
        rho_B_box[:, s:e] = eval_rho_with_hessian(ao2_b, dm_B_nad)
    else:
      ao1_a = ni.eval_ao(mol_A, coords[s:e], deriv=1)
      rho_A_box[:, s:e] = ni.eval_rho(mol_A, ao1_a, dm_A, xctype="GGA")
      if len(near_B_idx) > 0:
        ao1_b = ni.eval_ao(mol_B_nad, coords[s:e], deriv=1)
        rho_B_box[:, s:e] = ni.eval_rho(mol_B_nad, ao1_b, dm_B_nad, xctype="GGA")

  rho_tot_box = rho_A_box + rho_B_box
  v_nad_xc_flat = gga_pointwise_potential(
      ni, xc_nad, rho_tot_box, shape_3d, spacings_np, divergence_method=divergence_method
  ) - gga_pointwise_potential(
      ni, xc_nad, rho_A_box, shape_3d, spacings_np, divergence_method=divergence_method
  )
  v_nad_ke_flat = gga_pointwise_potential(
      ni, ke_nad, rho_tot_box, shape_3d, spacings_np, divergence_method=divergence_method
  ) - gga_pointwise_potential(
      ni, ke_nad, rho_A_box, shape_3d, spacings_np, divergence_method=divergence_method
  )

  v_es_B_3d = np.ascontiguousarray(v_es_B.reshape(shape_3d), dtype=np.float64)
  v_nad_xc_3d = np.ascontiguousarray(v_nad_xc_flat.reshape(shape_3d), dtype=np.float64)
  v_nad_ke_3d = np.ascontiguousarray(v_nad_ke_flat.reshape(shape_3d), dtype=np.float64)

  e_vv10_nad = 0.0
  int_rhoA_vv10 = 0.0
  v_vv10_3d: Optional[np.ndarray] = None
  v_vv10_ao = np.zeros_like(hcore_A0)
  if use_vv10:
    v_vv10_3d, e_vv10_nad, int_rhoA_vv10, v_vv10_ao = _eval_vv10_nad_grid_and_becke(
        mol_A,
        dm_A,
        mol_B,
        dm_B,
        super_geom,
        coords,
        shape_3d,
        spacings_np,
        rho_A_box[:4],
        rho_tot_box[:4],
        vv10_grid_level=vv10_grid_level,
        nlc_pars=vv10_pars,
    )
    v_nad_xc_3d = np.ascontiguousarray(v_nad_xc_3d + v_vv10_3d, dtype=np.float64)
    v_emb_ao = np.ascontiguousarray(v_emb_ao + v_vv10_ao, dtype=np.float64)

  v_emb_3d = np.ascontiguousarray(v_es_B_3d + v_nad_xc_3d + v_nad_ke_3d, dtype=np.float64)

  if mol_A.spin == 0:
    mo_occ_mask = np.asarray(mf_A_last.mo_occ) > 0
    mo_A = np.ascontiguousarray(np.asarray(mf_A_last.mo_coeff, dtype=np.float64)[:, mo_occ_mask])
    nelec_A = (int(mo_A.shape[1]), int(mo_A.shape[1]))
  else:
    mo_A = np.ascontiguousarray(np.asarray(mf_A_last.mo_coeff[0], dtype=np.float64)[:, mf_A_last.mo_occ[0] > 0])
    nelec_A = mol_A.nelec

  mo_B_occ = (
      np.ascontiguousarray(np.asarray(mf_B_last.mo_coeff, dtype=np.float64)[:, mf_B_last.mo_occ > 0])
      if getattr(mf_B_last, "mo_coeff", None) is not None
      else np.zeros((mol_B.nao_nr(), mol_B.nelectron // 2), dtype=np.float64)
  )

  metadata = FDEGridMetadata(
      mo_A=mo_A,
      mo_B=mo_B_occ,
      dm_A=dm_A,
      dm_B=dm_B,
      atom_idx_A=atom_idx_A,
      atom_idx_B=atom_idx_B,
      nelec_A=(int(nelec_A[0]), int(nelec_A[1])),
      pop_on_A=np.ones(mo_A.shape[1], dtype=np.float64),
      e_tot_dft=float(getattr(mf_A_last, "e_tot", 0.0)),
      v_es_B_3d=v_es_B_3d,
      v_nad_xc_3d=v_nad_xc_3d,
      v_nad_ke_3d=v_nad_ke_3d,
      ablation_mode="full",
      divergence_method=divergence_method,
      es_method=resolved_es,
      q_b_cons=q_b_cons,
      mu_b_cons=mu_b_cons,
      q_b_raw=q_b_cons.copy(),
      z_atoms_B=z_atoms_B,
      partition_method="monomer_fat",
      xc_scf=xc_scf,
      xc_nad=xc_nad,
      use_vv10=bool(use_vv10),
      e_vv10_nad=float(e_vv10_nad),
      int_rhoA_vv10=float(int_rhoA_vv10),
      v_vv10_nad_3d=v_vv10_3d,
      mol_A=mol_A,
      mol_B=mol_B,
  )

  const_terms = _compute_monomer_fat_const_energy(
      super_geom,
      mol_A,
      mol_B,
      metadata,
      xc_nad=xc_nad,
      ke_nad=ke_nad,
      grid_level=becke_level,
      use_nad=True,
  )
  if include_const_energy is False or include_const_energy is None:
    c_val = 0.0
  elif include_const_energy is True or include_const_energy == "fixed_env":
    c_val = float(const_terms["const_energy_fixed_env"])
  elif include_const_energy == "with_env":
    c_val = float(const_terms["const_energy_with_env"])
  else:
    raise ValueError(f"Invalid include_const_energy={include_const_energy!r}")

  fde_data = FDEPotentialData(
      v_emb_3d=v_emb_3d,
      box_origin=origin_np,
      spacings=spacings_np,
      r_atoms_B=r_atoms_B,
      q_eff_B=q_b_cons,
      const_energy=c_val,
      mu_eff_B=mu_b_cons,
      z_atoms_B=z_atoms_B,
  )
  return {
      "fde_data": fde_data,
      "metadata": metadata,
      "const_terms": const_terms,
      "hcore_fde": np.ascontiguousarray(hcore_A0 + v_emb_ao, dtype=np.float64),
      "v_emb_ao": np.ascontiguousarray(v_emb_ao, dtype=np.float64),
      "dm_A": dm_A,
      "dm_B": dm_B,
      "mo_A": mo_A,
      "mf_A": mf_A_last,
      "n_macro_cycles": n_macro_done,
      "super_geom": super_geom,
  }


def build_monomer_fde_hcore(
    mol_A: gto.Mole,
    fde_data: Any,
    grid_level: int = 3,
    chunk_size: int = 16384,
) -> tuple[np.ndarray, np.ndarray]:
  """Builds monomer A effective core Hamiltonian ``h_core^A + V_emb^{AA}``."""
  import pyscf.lib
  from pyscf import dft
  from pyscf.dft import numint

  if not pyscf.lib.param.TMPDIR:
    pyscf.lib.param.TMPDIR = tempfile.gettempdir()
  if not getattr(mol_A, "_built", False):
    mol_A.build()

  chunk_size_int = int(chunk_size)
  if chunk_size_int <= 0:
    raise ValueError(f"chunk_size must be positive, got {chunk_size!r}.")

  grids = dft.gen_grid.Grids(mol_A)
  grids.level = int(grid_level)
  grids.build()

  coords = np.asarray(grids.coords, dtype=np.float64)
  weights = np.asarray(grids.weights, dtype=np.float64)
  n_grids = coords.shape[0]

  # Support both FDEPotentialData and FDESmoothPotentialData transparently!
  if hasattr(fde_data, "bspline_coeffs_3d"):
    from nodusformer_fde.fde_smooth import eval_v_emb_smooth_numpy  # pylint: disable=import-outside-toplevel

    v_emb_grid = np.zeros(n_grids, dtype=np.float64)
    block_len = min(chunk_size_int, max(n_grids, 1))
    for s in range(0, n_grids, block_len):
      e = min(s + block_len, n_grids)
      v_emb_grid[s:e] = eval_v_emb_smooth_numpy(coords[s:e, None, :], fde_data)
  else:
    v_emb_3d = np.asarray(fde_data.v_emb_3d, dtype=np.float64)
    box_origin = np.asarray(fde_data.box_origin, dtype=np.float64)
    spacings = np.asarray(fde_data.spacings, dtype=np.float64)
    r_atoms_B = np.asarray(fde_data.r_atoms_B, dtype=np.float64)
    q_eff_B = np.asarray(fde_data.q_eff_B, dtype=np.float64)

    v_emb_grid = np.zeros(n_grids, dtype=np.float64)
    block_len = min(chunk_size_int, max(n_grids, 1))
    for s in range(0, n_grids, block_len):
      e = min(s + block_len, n_grids)
      pts_3d = coords[s:e, None, :]
      v_emb_grid[s:e] = eval_v_emb_numpy(
          pts_3d, v_emb_3d, box_origin, spacings, r_atoms_B, q_eff_B
      )

  ni = numint.NumInt()
  nao_A = mol_A.nao_nr()
  v_emb_ao = np.zeros((nao_A, nao_A), dtype=np.float64)
  block_len = min(chunk_size_int, max(n_grids, 1))
  for s in range(0, n_grids, block_len):
    e = min(s + block_len, n_grids)
    ao_chunk = np.asarray(ni.eval_ao(mol_A, coords[s:e], deriv=0), dtype=np.float64)
    wv = weights[s:e] * v_emb_grid[s:e]
    v_emb_ao += (ao_chunk * wv[:, None]).T @ ao_chunk
  v_emb_ao = np.ascontiguousarray(0.5 * (v_emb_ao + v_emb_ao.T), dtype=np.float64)

  hcore_base = (
      np.asarray(mol_A.intor_symmetric("int1e_kin"), dtype=np.float64)
      + np.asarray(mol_A.intor_symmetric("int1e_nuc"), dtype=np.float64)
      + (
          np.asarray(mol_A.intor_symmetric("ECPscalar"), dtype=np.float64)
          if mol_A.has_ecp()
          else 0.0
      )
  )
  hcore_fde = np.ascontiguousarray(hcore_base + v_emb_ao, dtype=np.float64)
  return hcore_fde, v_emb_ao
