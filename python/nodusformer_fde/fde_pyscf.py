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

"""Pure NumPy + PySCF Frozen Density Embedding (FDE) preparation.

Provides zero-JAX real-space FDE potential generation, exact analytical and
finite-difference GGA functional derivatives, Pipek-Mezey atomic-projection
orbital localization, RI-J auxiliary-basis Hartree acceleration, linearized
non-double-counted constant energy offsets, and standalone NumPy trilinear
interpolation with Mulliken far-field asymptotics.
"""

from __future__ import annotations

import dataclasses
import logging
import os
import subprocess
import sys
import tempfile
from typing import Any, Optional, Sequence

import numpy as np
import pyscf.lib
from pyscf import df
from pyscf import dft
from pyscf import gto
from pyscf import lo
from pyscf import scf
from pyscf.dft import numint
import scipy.linalg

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
  """

  v_emb_3d: np.ndarray
  box_origin: np.ndarray
  spacings: np.ndarray
  r_atoms_B: np.ndarray
  q_eff_B: np.ndarray
  const_energy: float = 0.0


@dataclasses.dataclass
class FDEGridMetadata:
  """Diagnostic and structural metadata from PySCF FDE preparation.

  Attributes:
    mo_A: Localized active-region occupied MO coefficients, shape
      ``(nao, n_occ_A)``.
    mo_B: Localized environment occupied MO coefficients, shape
      ``(nao, n_occ_B)``.
    dm_A: Closed-shell 1-RDM of subsystem A, shape ``(nao, nao)``.
    dm_B: Closed-shell 1-RDM of subsystem B, shape ``(nao, nao)``.
    atom_idx_A: Tuple of atom indices belonging to active subsystem A.
    atom_idx_B: Tuple of atom indices belonging to environment subsystem B.
    nelec_A: Active electron counts ``(n_alpha_A, n_beta_A) = (n_occ_A, n_occ_A)``.
    pop_on_A: Orbital populations on subsystem A for all localized occupied
      orbitals, shape ``(n_occ,)``.
    e_tot_dft: Supermolecule Kohn-Sham DFT total energy in Hartree.
    v_es_B_3d: Environment electrostatic potential ``v_nuc,B + v_H[rho_B]`` on
      the 3D grid, shape ``(Nx, Ny, Nz)``.
    v_nad_xc_3d: Non-additive exchange-correlation potential on the 3D grid,
      shape ``(Nx, Ny, Nz)``.
    v_nad_ke_3d: Non-additive kinetic potential on the 3D grid, shape
      ``(Nx, Ny, Nz)``.
    ablation_mode: Embedding potential mode (``"full"``, ``"vrho_only"``, or
      ``"electrostatic_only"``).
    divergence_method: GGA divergence evaluation mode (``"finite_difference"``
      or ``"analytical"``).
    es_method: Environment Hartree evaluation mode (``"int1e_grids"`` or
      ``"df_aux"``).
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
  divergence_method: str = "finite_difference"
  es_method: str = "int1e_grids"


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
  """Computes a Cartesian bounding box in Bohr around subsystem A atoms.

  Args:
    mol: PySCF molecule object. ``mol.atom_coord(i)`` is always returned in Bohr
      regardless of ``mol.unit``.
    atom_idx_A: Sequence of atom indices belonging to active subsystem A.
    padding: Margin in Bohr added on each side of the atomic bounding box.

  Returns:
    Tuple ``(box_origin, box_lengths)`` of C-contiguous shape ``(3,)`` float64
    arrays in Bohr.
  """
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


def eval_rho_with_hessian(
    ao2: np.ndarray,
    dm: np.ndarray,
) -> np.ndarray:
  """Evaluates closed-shell density, gradient, and full 6-component Hessian.

  Args:
    ao2: AO values and 1st/2nd derivatives from ``ni.eval_ao(mol, coords, deriv=2)``,
      shape ``(10, N_pts, nao)`` ordered ``[0, x, y, z, xx, xy, xz, yy, yz, zz]``.
    dm: Closed-shell 1-RDM of shape ``(nao, nao)``.

  Returns:
    Float64 array of shape ``(10, N_pts)`` ordered
    ``[rho, dx, dy, dz, dxx, dxy, dxz, dyy, dyz, dzz]``.
  """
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
  """Evaluates a local multiplicative LDA/GGA potential in real space.

  For closed-shell GGA functionals ``E[rho] = int f(rho, sigma) d^3r`` with
  ``sigma = |grad rho|^2``, PySCF's ``ni.eval_xc(..., spin=0)`` defines
  ``vrho = df/drho`` and ``vsigma = df/dsigma``. Integrating ``delta E`` by
  parts gives the exact real-space functional derivative:
    ``v(r) = delta E / delta rho(r) = v_rho(r) - 2 * div(v_sigma(r) * grad_rho(r))``.

  Supports two GGA divergence evaluators:
    * ``divergence_method="finite_difference"``: Evaluates ``np.gradient(2 * vsigma * grad_rho[d],
      spacings[d], axis=d, edge_order=2)`` on the 3D ``indexing="ij"`` Cartesian grid.
    * ``divergence_method="analytical"``: Grid-free exact chain rule using 2nd
      derivatives of ``rho`` (either passed directly as ``(10, N)`` in
      ``rho_4d_or_6d`` or evaluated analytically from ``(mol, dm, coords)`` via
      ``ni.eval_ao(mol, coords, deriv=2)``) and ``ni.eval_xc(code, rho_4d, spin=0, deriv=2)``:
        ``div(v_sigma grad_rho) = v_sigma lap_rho + v_{rho,sigma} |grad_rho|^2
                                  + 2 v_{sigma,sigma} grad_rho^T (Hess rho) grad_rho``.
      Completely immune to finite-spacing Cartesian grid spikes near environment nuclei.

  Args:
    ni: PySCF ``NumInt`` instance.
    code: Libxc/PySCF functional string (e.g. ``"PBE,PBE"`` or ``"GGA_K_REVAPBE,"``).
    rho_4d_or_6d: Closed-shell density array:
      - ``(N,)`` or ``(>=1, N)`` for LDA,
      - ``(>=4, N)`` containing ``[rho, dx, dy, dz, ...]`` for GGA
        ``finite_difference`` (or ``include_divergence=False``),
      - ``(10, N)`` containing ``[rho, dx, dy, dz, dxx, dxy, dxz, dyy, dyz, dzz]``
        for GGA ``analytical`` when ``(mol, dm, coords)`` are not supplied,
      - or ``None`` when ``(mol, dm, coords)`` are provided for ``analytical``.
    grid_shape: 3D grid dimensions ``(Nx, Ny, Nz)`` (required for
      ``divergence_method="finite_difference"``).
    spacings: Uniform grid spacings ``(dx, dy, dz)`` in Bohr, shape ``(3,)``
      (required for ``divergence_method="finite_difference"``).
    include_divergence: If False, returns ``v_rho(r)`` without subtracting
      ``2 * div(v_sigma * grad_rho)`` (for ``vrho_only`` ablation).
    divergence_method: ``"finite_difference"`` (default) or ``"analytical"``.
    mol: Optional PySCF ``Mole`` for ``divergence_method="analytical"``.
    dm: Optional closed-shell 1-RDM ``(nao, nao)`` for ``divergence_method="analytical"``.
    coords: Optional evaluation points ``(N, 3)`` in Bohr for
      ``divergence_method="analytical"``.
    chunk_size: Batch size when evaluating ``ao2`` from ``(mol, dm, coords)``.

  Returns:
    C-contiguous 1D float64 array ``v(r)`` of shape ``(N,)``.
  """
  if divergence_method not in ("finite_difference", "analytical"):
    raise ValueError(
        f"Unknown divergence_method {divergence_method!r}; expected "
        "'finite_difference' or 'analytical'."
    )

  xctype = ni._xc_type(code) if hasattr(ni, "_xc_type") else "GGA"

  # Determine point count N when grid_shape is provided vs arbitrary coords.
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

  # Case A: No divergence needed (vrho_only ablation)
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

  # Case B: Analytical grid-free GGA divergence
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

  # Case C: Finite-difference GGA divergence on uniform 3D Cartesian grid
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
  # Mask ultra-deep vacuum points (rho < 1e-15) where 2nd derivatives of sigma
  # carry zero physical weight and could amplify floating-point underflow.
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


def _fit_df_auxiliary_density(
    mol: gto.Mole,
    dm: np.ndarray,
    auxbasis: Optional[str | dict[str, Any]] = None,
) -> tuple[gto.Mole, np.ndarray]:
  """Fits a symmetric 1-RDM onto an RI-J auxiliary basis under Coulomb metric.

  Computes ``c_aux = (P|Q)^{-1} sum_{uv} (uv|Q) dm_{uv}`` using memory-bounded
  shell slices over ``auxmol`` so ``O(nao^2 * naux)`` never allocates in full.
  """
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


def _run_cpu_rks(
    mol: gto.Mole,
    xc_code: str,
    use_df: bool,
    rks_level_shift: float = 0.0,
) -> dft.rks.RKS:
  """Runs CPU restricted Kohn-Sham DFT with automatic damped/level-shift retry."""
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
np.savez(
    out_path,
    mo_coeff=np.asarray(mo_coeff, dtype=np.float64),
    mo_occ=np.asarray(mo_occ, dtype=np.float64),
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
        e_tot = float(data["e_tot"])
        converged = bool(data["converged"])

    mf = dft.RKS(mol, xc=xc_code)
    mf.chkfile = False
    mf.mo_coeff = mo_coeff
    mf.mo_occ = mo_occ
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
    far_field_charges: str = "mulliken_net",
    chunk_size: int = 8000,
    mf: Optional[dft.rks.RKS] = None,
    return_metadata: bool = False,
    ablation_mode: str = "full",
    divergence_method: str = "finite_difference",
    es_method: str = "int1e_grids",
    auxbasis: Optional[str | dict[str, Any]] = None,
    density_fit: bool | str = "auto",
    rks_level_shift: float = 0.0,
    max_chunk_mem_mb: float = 512.0,
    use_gpu4pyscf: bool = False,
    gpu_id: Optional[int] = None,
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
  """Runs supermolecule KS-DFT + Pipek-Mezey localization and builds 3D FDE grid.

  All returned arrays are C-contiguous ``np.float64`` NumPy arrays (zero JAX
  imports or device side effects).

  Args:
    mol: Closed-shell PySCF ``gto.Mole`` representing the A+B supermolecule.
    atom_idx_A: Atom indices belonging to active subsystem A.
    box_origin: Origin ``(x0, y0, z0)`` in Bohr of the 3D embedding box.
    box_lengths: Side lengths ``(Lx, Ly, Lz)`` in Bohr of the 3D embedding box.
    grid_shape: Number of uniform grid points ``(Nx, Ny, Nz)`` along each axis
      (each ``>= 3``).
    xc_code: Exchange-correlation functional code for supermolecule RKS and
      non-additive XC potential.
    ke_code: Kinetic energy functional code for non-additive Pauli kinetic
      potential.
    pop_threshold: Orbital population threshold on subsystem A used to assign
      localized occupied orbitals to subsystem A (``>= pop_threshold``).
    pop_method: Orbital population definition, either ``"mulliken"`` (default,
      ``sum_A + sum_B == 1``) or ``"subblock"`` (``C_A^T S_AA C_A``).
    far_field_charges: Effective point charges on B atoms for far-field
      asymptotics outside the box: ``"mulliken_net"`` (default, net Mulliken
      charge ``Z_B - pop_B(dm_B)``) or ``"nuclear"`` (bare ``Z_B``).
    chunk_size: Number of 3D grid points processed per batch.
    mf: Optional pre-converged restricted Kohn-Sham object on ``mol``.
    return_metadata: If True, appends ``FDEGridMetadata`` as the 7th tuple item.
    ablation_mode: One of ``"full"`` (default), ``"vrho_only"`` (omits
      ``-2 * div(v_sigma * grad_rho)``), or ``"electrostatic_only"``
      (``v_nad_xc = v_nad_ke = 0``).
    divergence_method: ``"finite_difference"`` (default) or ``"analytical"``
      (exact grid-free AO 2nd-derivative GGA divergence).
    es_method: Environment electronic Hartree repulsion evaluator on the 3D
      grid: ``"int1e_grids"`` (exact 3-center grid integrals, default) or
      ``"df_aux"`` (fast RI-J auxiliary-basis Coulomb expansion for large
      solvation shells ``N >= 32``). Also supports ``"auto"`` (selects
      ``"df_aux"`` when ``mol.nao_nr() >= 240``).
    auxbasis: Optional auxiliary basis specification for ``es_method="df_aux"``.
    density_fit: ``True``, ``False``, or ``"auto"`` (enables ``mf.density_fit()``
      when ``mol.nao_nr() >= 180``).
    rks_level_shift: Optional level shift (Hartree) for supermolecule RKS.
    max_chunk_mem_mb: Memory cap in MiB used to bound effective ``chunk_size``
      when ``mol.nao_nr()`` is large.
    use_gpu4pyscf: If True and ``mf is None``, runs DF-RKS via ``gpu4pyscf``
      subprocess (with clean fallback to CPU ``density_fit()``).
    gpu_id: Optional CUDA device index passed to ``run_gpu4pyscf_rks``.

  Returns:
    6-tuple ``(mo_A, v_emb_3d, box_origin, spacings, r_atoms_B, q_eff_B)`` of
    C-contiguous ``np.float64`` arrays when ``return_metadata=False``, or
    7-tuple appending ``FDEGridMetadata`` when ``return_metadata=True``.
  """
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
  if far_field_charges not in ("mulliken_net", "nuclear"):
    raise ValueError(
        f"Unknown far_field_charges {far_field_charges!r}; "
        "expected 'mulliken_net' or 'nuclear'."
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
  if es_method not in ("int1e_grids", "df_aux", "auto"):
    raise ValueError(
        f"Unknown es_method {es_method!r}; expected 'int1e_grids', 'df_aux', or 'auto'."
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

  nao = mol.nao_nr()
  resolved_es_method = (
      ("df_aux" if nao >= 240 else "int1e_grids")
      if es_method == "auto"
      else es_method
  )
  eff_chunk_size = (
      _effective_grid_chunk_size(chunk_size_int, nao, max_mem_val)
      if resolved_es_method == "int1e_grids"
      else min(chunk_size_int, max(64, int((max_mem_val * 1024.0**2) // max(80 * nao, 1))))
  )

  # 1. Supermolecule restricted Kohn-Sham DFT
  if mf is None:
    if use_gpu4pyscf:
      mf = run_gpu4pyscf_rks(
          mol,
          xc_code=xc_code,
          level_shift=level_shift_val,
          gpu_id=gpu_id,
      )
    else:
      use_df = (density_fit is True) or (density_fit == "auto" and nao >= 180)
      mf = _run_cpu_rks(
          mol,
          xc_code=xc_code,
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
    # Pre-apply projected-AO rotation so symmetric homodimers (e.g. He...He,
    # H2O...H2O) break inversion/reflection symmetry cleanly instead of stalling
    # at canonical delocalized saddle points.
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
  dm_tot = dm_A + dm_B
  n_occ_A = int(mo_A.shape[1])
  nelec_A = (n_occ_A, n_occ_A)

  # 3. Uniform 3D Cartesian grid around active subsystem A (indexing="ij")
  axes = [
      np.linspace(
          box_origin_np[d],
          box_origin_np[d] + box_lengths_np[d],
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
  else:
    r_atoms_B = np.ascontiguousarray(
        np.stack(
            [np.asarray(mol.atom_coord(ib), dtype=np.float64) for ib in atom_idx_B_tuple],
            axis=0,
        ),
        dtype=np.float64,
    )
    z_atoms_B = np.array(
        [float(mol.atom_charge(ib)) for ib in atom_idx_B_tuple], dtype=np.float64
    )

    ni = numint.NumInt()
    v_es_B = np.zeros(n_grids, dtype=np.float64)
    compute_nad_grid = ablation_mode != "electrostatic_only"
    inc_div = ablation_mode == "full"
    use_analytical_div = compute_nad_grid and inc_div and (divergence_method == "analytical")

    n_rho_rows = 10 if use_analytical_div else 4
    rho_tot = np.zeros((n_rho_rows, n_grids), dtype=np.float64) if compute_nad_grid else None
    rho_A = np.zeros((n_rho_rows, n_grids), dtype=np.float64) if compute_nad_grid else None

    has_dm_B = mo_B.shape[1] > 0
    dm_B_flat = dm_B.ravel()
    auxmol_B: Optional[gto.Mole] = None
    c_aux_B: Optional[np.ndarray] = None
    if has_dm_B and resolved_es_method == "df_aux":
      auxmol_B, c_aux_B = _fit_df_auxiliary_density(mol, dm_B, auxbasis=auxbasis)

    for s in range(0, n_grids, eff_chunk_size):
      e = min(s + eff_chunk_size, n_grids)
      coords_chunk = coords[s:e]

      # Environment nuclear attraction: -sum_{I in B} Z_I / max(|r - R_I|, 1e-8)
      v_nuc_chunk = np.zeros(e - s, dtype=np.float64)
      for r_b, z_b in zip(r_atoms_B, z_atoms_B):
        dist = np.linalg.norm(coords_chunk - r_b[None, :], axis=-1)
        v_nuc_chunk -= z_b / np.maximum(dist, 1e-8)
      v_es_B[s:e] = v_nuc_chunk

      # Environment electronic Hartree repulsion: int rho_B(r') / |r - r'| d^3r'
      if has_dm_B:
        if resolved_es_method == "df_aux":
          assert auxmol_B is not None and c_aux_B is not None
          fakemol = gto.fakemol_for_charges(coords_chunk)
          v_es_B[s:e] += gto.mole.intor_cross("int2c2e", fakemol, auxmol_B) @ c_aux_B
        else:
          ints = mol.intor("int1e_grids", grids=coords_chunk)
          v_es_B[s:e] += ints.reshape(e - s, -1) @ dm_B_flat

      # Supermolecule and active-region densities (+ gradients and optional Hessians)
      if compute_nad_grid:
        assert rho_tot is not None and rho_A is not None
        if use_analytical_div:
          ao2_chunk = ni.eval_ao(mol, coords_chunk, deriv=2)
          r10_A = eval_rho_with_hessian(ao2_chunk, dm_A)
          r10_B = eval_rho_with_hessian(ao2_chunk, dm_B)
          rho_A[:, s:e] = r10_A
          rho_tot[:, s:e] = r10_A + r10_B
        else:
          ao_chunk = ni.eval_ao(mol, coords_chunk, deriv=1)
          rho_tot[:, s:e] = ni.eval_rho(mol, ao_chunk, dm_tot, xctype="GGA")
          rho_A[:, s:e] = ni.eval_rho(mol, ao_chunk, dm_A, xctype="GGA")

    if compute_nad_grid:
      assert rho_tot is not None and rho_A is not None
      v_nad_xc = gga_pointwise_potential(
          ni,
          xc_code,
          rho_tot,
          shape_3d,
          spacings_np,
          include_divergence=inc_div,
          divergence_method=divergence_method,
      ) - gga_pointwise_potential(
          ni,
          xc_code,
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

    if far_field_charges == "mulliken_net":
      q_eff_list = []
      for ib in atom_idx_B_tuple:
        p0, p1 = int(aoslice[ib, 2]), int(aoslice[ib, 3])
        elec_pop_ib = float(np.einsum("uv,vu->", dm_B[p0:p1, :], ovlp[:, p0:p1]))
        q_eff_list.append(float(mol.atom_charge(ib)) - elec_pop_ib)
      q_eff_B = np.ascontiguousarray(q_eff_list, dtype=np.float64)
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
  """Evaluates FDE embedding potential summed over active A electrons in pure NumPy.

  Matches C++/CUDA ``FDEEvaluator`` and ``ferminet.fde_jax.eval_v_emb_jax`` to
  machine precision:
    * Inside the interior margin ``[1.0, N_d - 2.0]`` along all 3 axes ``d``,
      uses exact 8-corner trilinear interpolation on ``v_emb_3d`` (``indexing="ij"``).
    * Outside ``[1.0, N_d - 2.0]``, falls back to the smooth far-field point-charge
      asymptote ``-sum_B q_eff_B / max(sqrt(|r - R_B|^2 + 1e-16), 1e-6)``.

  Args:
    r_elec_A: Single-walker coordinates of shape ``(N_A, 3)`` or ``(3 * N_A,)``
      (returns ``float``), or batched walker coordinates of shape
      ``(B, N_A, 3)`` or ``(B, 3 * N_A)`` when ``N_A > 1`` / explicit 3D batch
      (note: a 2D array of shape ``(K, 3)`` is treated as a single walker with
      ``K`` electrons, matching ``eval_v_emb_jax``; pass ``(B, N_A, 3)`` or
      ``(B, 3 * N_A)`` with ``3 * N_A != 3`` for batched walkers).
    v_emb_3d: 3D embedding potential grid ``(Nx, Ny, Nz)``.
    box_origin: Grid origin ``(3,)`` in Bohr.
    spacings: Grid spacings ``(3,)`` in Bohr.
    r_atoms_B: Environment nuclear coordinates ``(N_B, 3)`` in Bohr.
    q_eff_B: Effective far-field environment charges ``(N_B,)``.

  Returns:
    Scalar ``float`` for single-walker input, or 1D ``np.float64`` array of
    shape ``(B,)`` for batched walker input.
  """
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
      # Matches eval_v_emb_jax: (N_A, 3) -> scalar sum over N_A electrons
      is_scalar = True
      pts_batch = pos.reshape((1, pos.shape[0], 3))
    elif pos.shape[1] % 3 == 0:
      # Batched walkers (B, 3 * N_A) with N_A != 1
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

  # Exact 8-corner trilinear interpolation on clamped interior cell [0, N_d - 2]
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


def _eval_semilocal_chunk_energy(
    ni: numint.NumInt,
    code: str,
    xctype: str,
    rho_4d: np.ndarray,
    weights: np.ndarray,
) -> float:
  """Evaluates semilocal LDA/GGA energy contribution on one Becke grid block."""
  if xctype == "HF":
    return 0.0
  rho_in = rho_4d[0] if xctype == "LDA" else rho_4d[:4]
  exc, _, _, _ = ni.eval_xc(code, rho_in, spin=0, deriv=0)
  return float(np.dot(rho_4d[0] * weights, np.asarray(exc, dtype=np.float64)))


def compute_linearized_fde_const_energy(
    mol: gto.Mole,
    metadata: FDEGridMetadata,
    fde_data: Optional[Any] = None,
    *,
    box_origin: Optional[np.ndarray] = None,
    spacings: Optional[np.ndarray] = None,
    xc_code: str = "PBE,PBE",
    ke_code: str = "GGA_K_REVAPBE,",
    grid_level: int = 3,
    include_nad: Optional[bool] = None,
    density_fit: bool | str = "auto",
    max_chunk_mem_mb: float = 512.0,
) -> dict[str, float]:
  """Computes exact non-double-counted first-order linearized FDE offset terms.

  Evaluates (in Hartree):
    * ``e_nn_AB``: Inter-subsystem nuclear repulsion ``sum_{a in A, b in B} Z_a Z_b / |R_a - R_b|``.
    * ``e_ne_AB``: Interaction of active A nuclei with frozen B electron density
      ``-sum_{a in A} Z_a int rho_B(r) / |r - R_a| d^3r``.
    * ``e_ks_B``: Kohn-Sham energy of frozen subsystem B
      ``T_B + V_nuc_BB + 0.5 * E_Hartree[dm_B] + E_xc[rho_B] + E_nn_BB``.
    * ``e_nad_xc``, ``e_nad_ke``: Non-additive XC and kinetic energies on a
      PySCF Becke grid (zero when ``include_nad`` is False or
      ``metadata.ablation_mode == "electrostatic_only"``).
    * ``int_rhoA_vnad``: ``int rho_A^{(0)}(r) (v_nad_xc(r) + v_nad_ke(r)) d^3r``
      integrated consistently on the 3D embedding box grid.
    * ``const_energy_fixed_env``:
      ``e_nn_AB + e_ne_AB + e_nad_xc + e_nad_ke - int_rhoA_vnad``.
    * ``const_energy_with_env``:
      ``e_ks_B + e_nn_AB + e_ne_AB + e_nad_xc + e_nad_ke - int_rhoA_vnad``.

  Args:
    mol: Supermolecule PySCF ``gto.Mole``.
    metadata: ``FDEGridMetadata`` returned by ``build_fde_grid_from_pyscf``.
    fde_data: Optional ``FDEPotentialData`` or ``ferminet_cpp.FDEPotentialSpec``
      providing ``.box_origin`` and ``.spacings``. Alternatively pass
      ``box_origin`` and ``spacings`` as keyword arguments.
    box_origin: Grid origin ``(3,)`` in Bohr if ``fde_data`` is omitted.
    spacings: Grid spacings ``(3,)`` in Bohr if ``fde_data`` is omitted.
    xc_code: Exchange-correlation functional code.
    ke_code: Kinetic energy functional code.
    grid_level: PySCF Becke grid level.
    include_nad: Whether to include non-additive XC/KE terms. Defaults to
      ``metadata.ablation_mode != "electrostatic_only"``.
    density_fit: ``True``, ``False``, or ``"auto"`` (uses DF Coulomb ``J[dm_B]``
      when ``mol.nao_nr() >= 180``).
    max_chunk_mem_mb: Memory cap in MiB for 3D box AO evaluation chunks.

  Returns:
    Dictionary of float64 energy terms in Hartree.
  """
  if not pyscf.lib.param.TMPDIR:
    pyscf.lib.param.TMPDIR = tempfile.gettempdir()
  if not getattr(mol, "_built", False):
    mol.build()

  if fde_data is not None:
    origin_src = getattr(fde_data, "box_origin")
    spacings_src = getattr(fde_data, "spacings")
  else:
    if box_origin is None or spacings is None:
      raise ValueError(
          "Provide either fde_data (with .box_origin and .spacings) or explicit "
          "box_origin and spacings keyword arguments."
      )
    origin_src = box_origin
    spacings_src = spacings

  box_origin_np = np.asarray(origin_src, dtype=np.float64)
  spacings_np = np.asarray(spacings_src, dtype=np.float64)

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
        "e_nad_xc": 0.0,
        "e_nad_ke": 0.0,
        "int_rhoA_vnad": 0.0,
        "const_energy_with_env": 0.0,
        "const_energy_fixed_env": 0.0,
    }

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
  ni = numint.NumInt()

  if has_dm_B:
    t_B = float(np.einsum("ij,ji->", mol.intor_symmetric("int1e_kin"), dm_B))

    mol_B_nuc = mol.copy()
    mol_B_nuc._atm = mol._atm.copy()
    mol_B_nuc._env = mol._env.copy()
    for ia in idx_A:
      mol_B_nuc._atm[ia, gto.CHARGE_OF] = 0
      if mol_B_nuc._atm[ia, gto.NUC_MOD_OF] == gto.NUC_FRAC_CHARGE:
        mol_B_nuc._env[mol_B_nuc._atm[ia, gto.PTR_FRAC_CHARGE]] = 0.0
    v_nuc_B_ao = mol_B_nuc.intor_symmetric("int1e_nuc")
    v_nuc_BB = float(np.einsum("ij,ji->", v_nuc_B_ao, dm_B))
    v_nuc_A_ao = mol.intor_symmetric("int1e_nuc") - v_nuc_B_ao
    e_ne_AB = float(np.einsum("ij,ji->", v_nuc_A_ao, dm_B))

    use_df = (density_fit is True) or (density_fit == "auto" and nao >= 180)
    if use_df:
      mf_df = dft.RKS(mol, xc=xc_code).density_fit()
      vj_B, _ = mf_df.get_jk(mol, dm_B, with_j=True, with_k=False)
    else:
      vj_B, _ = scf.hf.get_jk(mol, dm_B, with_j=True, with_k=False)
    e_hartree_B = 0.5 * float(
        np.einsum("ij,ji->", np.asarray(vj_B, dtype=np.float64), dm_B)
    )

    grids = dft.gen_grid.Grids(mol)
    grids.level = int(grid_level)
    grids.build()

    xctype_xc = ni._xc_type(xc_code) if hasattr(ni, "_xc_type") else "GGA"
    xctype_ke = ni._xc_type(ke_code) if hasattr(ni, "_xc_type") else "GGA"
    if xctype_xc not in ("LDA", "GGA", "HF") or (
        use_nad and xctype_ke not in ("LDA", "GGA", "HF")
    ):
      dm_tot = dm_A + dm_B
      e_xc_B = 0.0 if xctype_xc == "HF" else float(ni.nr_rks(mol, grids, xc_code, dm_B)[1])
      if use_nad:
        e_xc_tot = 0.0 if xctype_xc == "HF" else float(ni.nr_rks(mol, grids, xc_code, dm_tot)[1])
        e_xc_A = 0.0 if xctype_xc == "HF" else float(ni.nr_rks(mol, grids, xc_code, dm_A)[1])
        e_nad_xc = e_xc_tot - e_xc_A - e_xc_B
        if xctype_ke == "HF":
          e_nad_ke = 0.0
        else:
          e_ke_tot = float(ni.nr_rks(mol, grids, ke_code, dm_tot)[1])
          e_ke_A = float(ni.nr_rks(mol, grids, ke_code, dm_A)[1])
          e_ke_B = float(ni.nr_rks(mol, grids, ke_code, dm_B)[1])
          e_nad_ke = e_ke_tot - e_ke_A - e_ke_B
      else:
        e_nad_xc = 0.0
        e_nad_ke = 0.0
    else:
      e_xc_B = 0.0
      e_xc_tot = 0.0
      e_xc_A = 0.0
      e_ke_tot = 0.0
      e_ke_A = 0.0
      e_ke_B = 0.0
      for ao, mask, weight, _ in ni.block_loop(mol, grids, nao, deriv=1):
        rho_B_blk = np.asarray(
            ni.eval_rho(mol, ao, dm_B, mask, xctype="GGA"), dtype=np.float64
        )
        e_xc_B += _eval_semilocal_chunk_energy(
            ni, xc_code, xctype_xc, rho_B_blk, weight
        )
        if use_nad:
          rho_A_blk = np.asarray(
              ni.eval_rho(mol, ao, dm_A, mask, xctype="GGA"), dtype=np.float64
          )
          rho_tot_blk = rho_A_blk + rho_B_blk
          e_xc_tot += _eval_semilocal_chunk_energy(
              ni, xc_code, xctype_xc, rho_tot_blk, weight
          )
          e_xc_A += _eval_semilocal_chunk_energy(
              ni, xc_code, xctype_xc, rho_A_blk, weight
          )
          e_ke_tot += _eval_semilocal_chunk_energy(
              ni, ke_code, xctype_ke, rho_tot_blk, weight
          )
          e_ke_A += _eval_semilocal_chunk_energy(
              ni, ke_code, xctype_ke, rho_A_blk, weight
          )
          e_ke_B += _eval_semilocal_chunk_energy(
              ni, ke_code, xctype_ke, rho_B_blk, weight
          )
      if use_nad:
        e_nad_xc = e_xc_tot - e_xc_A - e_xc_B
        e_nad_ke = e_ke_tot - e_ke_A - e_ke_B
      else:
        e_nad_xc = 0.0
        e_nad_ke = 0.0

    e_ks_B = float(t_B + v_nuc_BB + e_hartree_B + e_xc_B + e_nn_BB)
  else:
    e_ne_AB = 0.0
    e_ks_B = float(e_nn_BB)
    e_nad_xc = 0.0
    e_nad_ke = 0.0

  if not use_nad:
    int_rhoA_vnad = 0.0
  else:
    v_nad_3d = np.asarray(metadata.v_nad_xc_3d, dtype=np.float64) + np.asarray(
        metadata.v_nad_ke_3d, dtype=np.float64
    )
    if not np.any(v_nad_3d != 0.0):
      int_rhoA_vnad = 0.0
    else:
      shape_3d = v_nad_3d.shape
      axes = [
          box_origin_np[d] + np.arange(shape_3d[d], dtype=np.float64) * spacings_np[d]
          for d in range(3)
      ]
      gx, gy, gz = np.meshgrid(*axes, indexing="ij")
      box_coords = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=-1)
      n_box = box_coords.shape[0]
      eff_chunk = _effective_grid_chunk_size(8000, nao, max_chunk_mem_mb)
      rho_A_box = np.zeros(n_box, dtype=np.float64)
      for s in range(0, n_box, eff_chunk):
        e = min(s + eff_chunk, n_box)
        ao_chunk = ni.eval_ao(mol, box_coords[s:e], deriv=0)
        rho_A_box[s:e] = ni.eval_rho(mol, ao_chunk, dm_A, xctype="LDA")
      dv = float(np.prod(spacings_np))
      int_rhoA_vnad = float(np.sum(rho_A_box * v_nad_3d.ravel()) * dv)

  const_energy_fixed_env = float(
      e_nn_AB + e_ne_AB + e_nad_xc + e_nad_ke - int_rhoA_vnad
  )
  const_energy_with_env = float(e_ks_B + const_energy_fixed_env)
  return {
      "e_nn_AB": float(e_nn_AB),
      "e_ne_AB": float(e_ne_AB),
      "e_ks_B": float(e_ks_B),
      "e_nad_xc": float(e_nad_xc),
      "e_nad_ke": float(e_nad_ke),
      "int_rhoA_vnad": float(int_rhoA_vnad),
      "const_energy_with_env": const_energy_with_env,
      "const_energy_fixed_env": const_energy_fixed_env,
  }


def build_monomer_fde_hcore(
    mol_A: gto.Mole,
    fde_data: Any,
    grid_level: int = 3,
    chunk_size: int = 16384,
) -> tuple[np.ndarray, np.ndarray]:
  """Builds monomer A effective core Hamiltonian ``h_core^A + V_emb^{AA}``.

  Evaluates single-electron ``v_emb(r_g)`` via ``eval_v_emb_numpy`` at Becke
  grid points on ``mol_A`` and integrates
  ``V_{mu,nu}^{emb} = sum_g w_g chi_mu(r_g) v_emb(r_g) chi_nu(r_g)``
  symmetrically in pure NumPy.

  Args:
    mol_A: Isolated active subsystem PySCF ``gto.Mole``.
    fde_data: ``FDEPotentialData`` holding ``v_emb_3d``, ``box_origin``,
      ``spacings``, ``r_atoms_B``, ``q_eff_B``.
    grid_level: PySCF Becke grid level on ``mol_A``.
    chunk_size: Grid batch size for chunked potential and AO evaluation.

  Returns:
    Tuple ``(hcore_fde, v_emb_ao)`` of C-contiguous float64 arrays with shape
    ``(mol_A.nao_nr(), mol_A.nao_nr())``.
  """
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

  v_emb_3d = np.asarray(fde_data.v_emb_3d, dtype=np.float64)
  box_origin = np.asarray(fde_data.box_origin, dtype=np.float64)
  spacings = np.asarray(fde_data.spacings, dtype=np.float64)
  r_atoms_B = np.asarray(fde_data.r_atoms_B, dtype=np.float64)
  q_eff_B = np.asarray(fde_data.q_eff_B, dtype=np.float64)

  # Evaluate single-electron v_emb across Becke grid points as (N_pts, 1, 3)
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
  for s in range(0, n_grids, block_len):
    e = min(s + block_len, n_grids)
    ao_chunk = np.asarray(ni.eval_ao(mol_A, coords[s:e], deriv=0), dtype=np.float64)
    wv = weights[s:e] * v_emb_grid[s:e]
    v_emb_ao += (ao_chunk * wv[:, None]).T @ ao_chunk
  v_emb_ao = np.ascontiguousarray(0.5 * (v_emb_ao + v_emb_ao.T), dtype=np.float64)

  hcore_base = np.asarray(
      mol_A.intor_symmetric("int1e_kin"), dtype=np.float64
  ) + np.asarray(mol_A.intor_symmetric("int1e_nuc"), dtype=np.float64)
  hcore_fde = np.ascontiguousarray(hcore_base + v_emb_ao, dtype=np.float64)
  return hcore_fde, v_emb_ao
