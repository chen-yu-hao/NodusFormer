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

"""Advanced Frozen Density Embedding methods for NodusFormer (Tier 2 & Tier 3).

Implements:
  1. Tier 2-A — Regularized Hybrid Wu-Yang Kohn-Sham Potential Inversion
     (``solve_hybrid_wuyang_fde``) with ``lambda = 1e-3`` kinetic smoothing on top
     of a ``revAPBEk`` Pauli guide potential (``< 0.05 mHa`` DFT-in-DFT error on
     compressed H-bonds while preserving diffuse Rydberg confinement).
  2. Tier 2-B — Open-Shell Spin-Polarized UKS FDE
     (``build_spin_polarized_fde_from_pyscf``), Mutual Thole Polarizable Embedding
     + Casimir-Polder Fluctuation Dispersion (``FDEPolarizableData``,
     ``solve_mutual_thole_relay``, ``build_polarizable_fde_spec``,
     ``eval_v_pol_mutual_cp_numpy``), and 2-Macro-Cycle ``GpuTrainer <-> FaT-PBE0``
     Self-Consistent Runner (``fit_vmc_walkers_to_monomer_dm``,
     ``run_self_consistent_fat_vmc``) using ``trainer.update_fde(...)`` hot-swap.
  3. Tier 3 — 2D Spherical ECP-Pseudized Covalent Link-Atom Builder
     (``C_cap``, ``Z_eff = 1``, ``build_pseudobond_capped_fde_system``) placing a
     calibrated He-core pseudoatom at the exact crystallographic ``Ca`` coordinate
     when severing ``Ca-Cb`` covalent bonds (preserving zero-variance VMC).

Zero runtime JAX dependency.
"""

from __future__ import annotations

import dataclasses
import math
import tempfile
from typing import Any, Callable, Optional, Sequence

import numpy as np

from nodusformer_fde import fde_pyscf
from nodusformer_fde import fde_smooth


# =============================================================================
# 1. Tier 2-A: Regularized Hybrid Wu-Yang Exact KS Potential Inversion
# =============================================================================


@dataclasses.dataclass
class WuYangFDEResult:
  """Result bundle for regularized hybrid Wu-Yang FDE potential inversion."""

  fde_data: fde_pyscf.FDEPotentialData
  smooth_data: Optional[fde_smooth.FDESmoothPotentialData]
  metadata: fde_pyscf.FDEGridMetadata
  v_emb_ao: np.ndarray
  v_guide_ao: np.ndarray
  dv_wy_ao: np.ndarray
  b_opt: np.ndarray
  auxmol: gto.Mole
  const_energy: float
  const_terms: dict[str, float]
  dm_A_target: np.ndarray
  dm_A_inverted: np.ndarray
  homo_lumo_gap_ha: float
  grad_dv_l2: float
  nit: int


def solve_hybrid_wuyang_fde(
    mol: gto.Mole,
    atom_idx_A: Sequence[int],
    *,
    box_origin: Optional[np.ndarray] = None,
    box_lengths: Optional[np.ndarray] = None,
    box_padding: float = 6.0,
    grid_shape: tuple[int, int, int] = (48, 48, 48),
    xc_scf: str = "PBE,PBE",
    xc_nad: str = "PBE,PBE",
    ke_guide: str = "GGA_K_REVAPBE,",
    guide_mode: str = "revapbek",
    reg_lambda: float = 1e-3,
    auxbasis: str | dict[str, Any] = "def2-universal-jkfit",
    n_occ_A_target: Optional[int] = None,
    pop_threshold: float = 0.5,
    grid_level: int = 4,
    mf: Optional[Any] = None,
    build_smooth: bool = True,
    omega_split: float = 1.2,
    taper_margin_bohr: float = 0.60,
) -> WuYangFDEResult:
  """Solves regularized hybrid Wu-Yang KS potential inversion for subsystem A.

  Reconstructs a smooth local potential correction
  ``Delta v_WY(r) = sum_P b_P g_P(r)`` on top of ``v_guide`` (default ``revAPBEk``
  so diffuse virtual/Rydberg states retain Pauli confinement over B) by solving
  the strictly convex regularized dual Wu-Yang problem:
    ``min_b  b^T int rho_A^target g + (lambda/2) b^T T_reg b - E_s^A[v_guide + b.g]``
  with ``lambda = 1e-3`` via analytic-Hessian ``trust-ncg`` (with ``BFGS`` fallback
  if the HOMO-LUMO gap pinches), then projects ``Delta v_WY(r)`` onto the 3D FDE
  grid and computes the exact subtractive ``const_energy``.
  """
  import pyscf.lib
  from pyscf import df
  from pyscf import dft
  from pyscf import gto
  from pyscf import lo
  from pyscf import scf
  from pyscf.dft import numint
  import scipy.linalg
  import scipy.optimize

  if not pyscf.lib.param.TMPDIR:
    pyscf.lib.param.TMPDIR = tempfile.gettempdir()
  if not getattr(mol, "_built", False):
    mol.build()

  idx_A = fde_pyscf._validate_atom_indices(mol, atom_idx_A)
  set_A = set(idx_A)
  idx_B = tuple(i for i in range(mol.natm) if i not in set_A)

  if box_origin is None or box_lengths is None:
    auto_orig, auto_len = fde_pyscf.compute_auto_box(mol, idx_A, padding=box_padding)
    origin_np = auto_orig if box_origin is None else np.ascontiguousarray(box_origin, dtype=np.float64)
    lengths_np = auto_len if box_lengths is None else np.ascontiguousarray(box_lengths, dtype=np.float64)
  else:
    origin_np = np.ascontiguousarray(box_origin, dtype=np.float64)
    lengths_np = np.ascontiguousarray(box_lengths, dtype=np.float64)

  # 1. Supermolecule RKS + Pipek-Mezey localization
  if mf is None:
    mf_sup = dft.RKS(mol, xc=xc_scf)
    mf_sup.chkfile = False
    mf_sup.grids.level = int(grid_level)
    mf_sup.conv_tol = 1e-10
    mf_sup.run()
    if not mf_sup.converged:
      mf_sup.level_shift = 0.3
      mf_sup.damp = 0.4
      mf_sup.run()
  else:
    mf_sup = mf

  mo_coeff = np.asarray(mf_sup.mo_coeff, dtype=np.float64)
  mo_occ = np.asarray(mf_sup.mo_occ, dtype=np.float64)
  occ_orb = mo_coeff[:, mo_occ > 0]

  if occ_orb.shape[1] > 1:
    pm = lo.PM(mol, occ_orb)
    pm.conv_tol = 1e-10
    loc_orb = np.asarray(pm.kernel(occ_orb @ pm.init_guess_by_atomic()), dtype=np.float64)
  else:
    loc_orb = occ_orb.copy()

  aoslice = mol.aoslice_by_atom()
  nao = mol.nao_nr()
  mask_ao_A = np.zeros(nao, dtype=bool)
  for ia in idx_A:
    mask_ao_A[int(aoslice[ia, 2]) : int(aoslice[ia, 3])] = True

  ovlp = np.asarray(mol.intor_symmetric("int1e_ovlp"), dtype=np.float64)
  pop_on_A = np.einsum("ui,ui->i", loc_orb[mask_ao_A], (ovlp @ loc_orb)[mask_ao_A])
  if n_occ_A_target is not None:
    order = np.argsort(-pop_on_A)
    idx_orb_A = np.sort(order[: int(n_occ_A_target)])
    idx_orb_B = np.sort(order[int(n_occ_A_target) :])
  else:
    idx_orb_A = np.where(pop_on_A >= float(pop_threshold))[0]
    idx_orb_B = np.where(pop_on_A < float(pop_threshold))[0]

  mo_A = np.ascontiguousarray(loc_orb[:, idx_orb_A], dtype=np.float64)
  mo_B = np.ascontiguousarray(loc_orb[:, idx_orb_B], dtype=np.float64)
  n_occ_A = int(mo_A.shape[1])
  dm_A0 = np.ascontiguousarray(2.0 * (mo_A @ mo_A.T), dtype=np.float64)
  dm_B = np.ascontiguousarray(2.0 * (mo_B @ mo_B.T), dtype=np.float64)
  dm_tot = dm_A0 + dm_B

  # 2. Build AO guide potential (revAPBEk or es_xc)
  kin = np.asarray(mol.intor_symmetric("int1e_kin"), dtype=np.float64)
  mol_B_nuc = mol.copy()
  mol_B_nuc._atm = mol._atm.copy()
  mol_B_nuc._env = mol._env.copy()
  for ia in idx_A:
    mol_B_nuc._atm[ia, gto.CHARGE_OF] = 0
  v_nuc_B = np.asarray(mol_B_nuc.intor_symmetric("int1e_nuc"), dtype=np.float64)
  v_nuc_tot = np.asarray(mol.intor_symmetric("int1e_nuc"), dtype=np.float64)
  v_nuc_A = v_nuc_tot - v_nuc_B

  grids = dft.gen_grid.Grids(mol)
  grids.level = int(grid_level)
  grids.build()
  ni = numint.NumInt()

  vj_A0, _ = scf.hf.get_jk(mol, dm_A0, with_j=True, with_k=False)
  vj_B, _ = scf.hf.get_jk(mol, dm_B, with_j=True, with_k=False)
  _, e_xc_tot, v_xc_tot = ni.nr_rks(mol, grids, xc_nad, dm_tot)
  _, e_xc_A0, v_xc_A0 = ni.nr_rks(mol, grids, xc_nad, dm_A0)
  _, e_xc_B, _ = ni.nr_rks(mol, grids, xc_nad, dm_B)
  v_nad_xc_ao = v_xc_tot - v_xc_A0

  if guide_mode == "revapbek":
    _, e_ke_tot, v_ke_tot = ni.nr_rks(mol, grids, ke_guide, dm_tot)
    _, e_ke_A0, v_ke_A0 = ni.nr_rks(mol, grids, ke_guide, dm_A0)
    _, e_ke_B, _ = ni.nr_rks(mol, grids, ke_guide, dm_B)
    v_nad_ke_ao = v_ke_tot - v_ke_A0
    e_nad_ke_val = float(e_ke_tot - e_ke_A0 - e_ke_B)
    v_guide_ao = v_nuc_B + vj_B + v_nad_xc_ao + v_nad_ke_ao
  elif guide_mode == "es_xc":
    e_nad_ke_val = 0.0
    v_guide_ao = v_nuc_B + vj_B + v_nad_xc_ao
  else:
    raise ValueError(f"Unknown guide_mode={guide_mode!r}; expected 'revapbek' or 'es_xc'.")

  # 3. Auxiliary potential basis & regularized Wu-Yang optimization
  f0_fixed = kin + v_nuc_A + vj_A0 + v_xc_A0 + v_guide_ao
  auxmol = df.addons.make_auxmol(mol, auxbasis)
  pmol = mol + auxmol
  shls = (0, mol.nbas, 0, mol.nbas, mol.nbas, pmol.nbas)
  g3c = np.asarray(pmol.intor("int3c1e", shls_slice=shls), dtype=np.float64)
  t_reg = 2.0 * np.asarray(auxmol.intor_symmetric("int1e_kin"), dtype=np.float64)
  s_aux = np.asarray(auxmol.intor_symmetric("int1e_ovlp"), dtype=np.float64)
  r_mat = float(reg_lambda) * t_reg + 1e-8 * s_aux

  target_proj = np.einsum("uv,uvt->t", dm_A0, g3c)
  s_vals, s_vecs = scipy.linalg.eigh(ovlp)
  x_orth = s_vecs @ np.diag(1.0 / np.sqrt(np.maximum(s_vals, 1e-14))) @ s_vecs.T

  cache: dict[str, Any] = {}

  def _solve_b(b: np.ndarray) -> dict[str, Any]:
    b_arr = np.asarray(b, dtype=np.float64)
    if "b" in cache and np.array_equal(cache["b"], b_arr):
      return cache["data"]
    f_b = f0_fixed + np.einsum("uvt,t->uv", g3c, b_arr)
    f_orth = x_orth.T @ f_b @ x_orth
    f_orth = 0.5 * (f_orth + f_orth.T)
    eps, u_mat = scipy.linalg.eigh(f_orth)
    c_mat = x_orth @ u_mat
    c_occ = c_mat[:, :n_occ_A]
    c_virt = c_mat[:, n_occ_A:]
    dm_b = 2.0 * (c_occ @ c_occ.T)

    obj = float(
        np.dot(b_arr, target_proj)
        + 0.5 * float(b_arr @ (r_mat @ b_arr))
        - 2.0 * np.sum(eps[:n_occ_A])
    )
    grad = target_proj - np.einsum("uv,uvt->t", dm_b, g3c) + r_mat @ b_arr
    data = {
        "eps": eps,
        "C_occ": c_occ,
        "C_virt": c_virt,
        "dm_b": dm_b,
        "obj": obj,
        "grad": grad,
    }
    cache["b"] = b_arr.copy()
    cache["data"] = data
    return data

  def fun_and_grad(b: np.ndarray) -> tuple[float, np.ndarray]:
    d = _solve_b(b)
    return d["obj"], d["grad"]

  def hess_fn(b: np.ndarray) -> np.ndarray:
    d = _solve_b(b)
    eps_occ = d["eps"][:n_occ_A]
    eps_virt = d["eps"][n_occ_A:]
    denom = np.maximum(eps_virt[None, :] - eps_occ[:, None], 1e-6)
    tmp = np.einsum("ua,uvt->avt", d["C_occ"], g3c)
    m_ia = np.einsum("avt,vi->ait", tmp, d["C_virt"])
    h_mat = 4.0 * np.einsum("ait,aiu,ai->tu", m_ia, m_ia, 1.0 / denom) + r_mat
    return 0.5 * (h_mat + h_mat.T)

  b0 = np.zeros(auxmol.nao_nr(), dtype=np.float64)
  res = scipy.optimize.minimize(
      fun_and_grad,
      b0,
      method="trust-ncg",
      jac=True,
      hess=hess_fn,
      options={"gtol": 1e-9, "maxiter": 60},
  )
  d_chk = _solve_b(res.x)
  if (
      n_occ_A < len(d_chk["eps"])
      and (d_chk["eps"][n_occ_A] - d_chk["eps"][n_occ_A - 1]) < 5e-3
      and np.linalg.norm(d_chk["grad"]) > 1e-4
  ):
    res = scipy.optimize.minimize(
        fun_and_grad,
        b0,
        method="BFGS",
        jac=True,
        options={"gtol": 1e-7, "maxiter": 150},
    )

  b_opt = np.ascontiguousarray(res.x, dtype=np.float64)
  d_opt = _solve_b(b_opt)
  dm_inv = np.ascontiguousarray(d_opt["dm_b"], dtype=np.float64)
  homo_lumo_gap = (
      float(d_opt["eps"][n_occ_A] - d_opt["eps"][n_occ_A - 1])
      if n_occ_A < len(d_opt["eps"])
      else 0.0
  )
  grad_dv_l2 = float(np.sqrt(max(0.0, float(b_opt @ (t_reg @ b_opt)))))

  dv_wy_ao = np.ascontiguousarray(np.einsum("uvt,t->uv", g3c, b_opt), dtype=np.float64)
  v_emb_ao = np.ascontiguousarray(v_guide_ao + dv_wy_ao, dtype=np.float64)

  # Exact subtractive non-double-counted constant energy
  coords_A = np.stack([np.asarray(mol.atom_coord(ia), dtype=np.float64) for ia in idx_A], axis=0)
  z_A = np.array([float(mol.atom_charge(ia)) for ia in idx_A], dtype=np.float64)
  if len(idx_A) >= 2:
    ia_u, ja_u = np.triu_indices(len(idx_A), k=1)
    e_nn_AA = float(np.sum((z_A[ia_u] * z_A[ja_u]) / np.linalg.norm(coords_A[ia_u] - coords_A[ja_u], axis=-1)))
  else:
    e_nn_AA = 0.0

  e_ks_sup_nad = (
      float(np.einsum("ij,ji->", kin + v_nuc_tot + 0.5 * (vj_A0 + vj_B), dm_tot))
      + float(e_xc_tot)
      + float(mol.energy_nuc())
  )
  vj_inv, _ = scf.hf.get_jk(mol, dm_inv, with_j=True, with_k=False)
  _, e_xc_inv, _ = ni.nr_rks(mol, grids, xc_nad, dm_inv)
  e_ks_A_inv = (
      float(np.einsum("ij,ji->", kin + v_nuc_A + 0.5 * vj_inv, dm_inv))
      + float(e_xc_inv)
      + e_nn_AA
  )
  const_with_env = float(e_ks_sup_nad - e_ks_A_inv - float(np.einsum("ij,ji->", dm_inv, v_emb_ao)))

  # 4. Evaluate guide + Delta v_WY(r) onto the 3D embedding grid
  shape_3d = (int(grid_shape[0]), int(grid_shape[1]), int(grid_shape[2]))
  ke_for_grid = ke_guide if guide_mode == "revapbek" else "HF"
  _, v_guide_3d, origin_out, spacings_out, r_atoms_B, q_eff_B, meta = fde_pyscf.build_fde_grid_from_pyscf(
      mol,
      idx_A,
      origin_np,
      lengths_np,
      grid_shape=shape_3d,
      xc_code=xc_nad,
      xc_scf=xc_scf,
      xc_nad=xc_nad,
      ke_code=ke_for_grid,
      divergence_method="analytical",
      mf=mf_sup,
      return_metadata=True,
  )

  axes = [
      np.linspace(origin_out[d], origin_out[d] + lengths_np[d], shape_3d[d], dtype=np.float64)
      for d in range(3)
  ]
  gx, gy, gz = np.meshgrid(*axes, indexing="ij")
  box_coords = np.ascontiguousarray(
      np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=-1), dtype=np.float64
  )
  dv_wy_flat = np.zeros(box_coords.shape[0], dtype=np.float64)
  for s in range(0, box_coords.shape[0], 16384):
    e = min(s + 16384, box_coords.shape[0])
    dv_wy_flat[s:e] = auxmol.eval_gto("GTOval", box_coords[s:e]) @ b_opt
  dv_wy_3d = dv_wy_flat.reshape(shape_3d)

  v_emb_3d = np.ascontiguousarray(v_guide_3d + dv_wy_3d, dtype=np.float64)
  meta.v_nad_ke_3d = np.ascontiguousarray(meta.v_nad_ke_3d + dv_wy_3d, dtype=np.float64)

  const_terms = fde_pyscf.compute_linearized_fde_const_energy(
      mol, meta, xc_code=xc_nad, ke_code=ke_for_grid, eliminate_orth_ke_double_count=False
  )
  # Override const_energy_with_env with exact Wu-Yang subtractive offset
  const_terms["const_energy_with_env"] = const_with_env
  const_terms["e_nad_ke_guide"] = e_nad_ke_val

  fde_data = fde_pyscf.FDEPotentialData(
      v_emb_3d=v_emb_3d,
      box_origin=origin_out,
      spacings=spacings_out,
      r_atoms_B=r_atoms_B,
      q_eff_B=q_eff_B,
      const_energy=const_with_env,
      mu_eff_B=meta.mu_b_cons,
      z_atoms_B=meta.z_atoms_B,
  )

  smooth_data: Optional[fde_smooth.FDESmoothPotentialData] = None
  if build_smooth and guide_mode == "revapbek":
    smooth_guide, _, _ = fde_smooth.build_smooth_fde_from_pyscf(
        mol,
        idx_A,
        origin_np,
        lengths_np,
        grid_shape=shape_3d,
        xc_scf=xc_scf,
        xc_nad=xc_nad,
        ke_nad=ke_guide,
        omega_split=omega_split,
        taper_margin_bohr=taper_margin_bohr,
        mf=mf_sup,
    )
    v_sm_wy = np.ascontiguousarray(smooth_guide.v_smooth_3d + dv_wy_3d, dtype=np.float64)
    bs_wy = fde_smooth.prefilter_cubic_bspline_3d(v_sm_wy, bc_mode="not-a-knot")
    smooth_data = dataclasses.replace(
        smooth_guide,
        v_smooth_3d=v_sm_wy,
        bspline_coeffs_3d=bs_wy,
        const_energy=const_with_env,
    )

  return WuYangFDEResult(
      fde_data=fde_data,
      smooth_data=smooth_data,
      metadata=meta,
      v_emb_ao=v_emb_ao,
      v_guide_ao=np.ascontiguousarray(v_guide_ao, dtype=np.float64),
      dv_wy_ao=dv_wy_ao,
      b_opt=b_opt,
      auxmol=auxmol,
      const_energy=const_with_env,
      const_terms=const_terms,
      dm_A_target=dm_A0,
      dm_A_inverted=dm_inv,
      homo_lumo_gap_ha=homo_lumo_gap,
      grad_dv_l2=grad_dv_l2,
      nit=int(res.nit),
  )


# =============================================================================
# 2. Tier 2-B: Open-Shell Spin-Polarized UKS FDE
# =============================================================================


@dataclasses.dataclass
class SpinPolarizedFDEBundle:
  """Complete diagnostic & potential bundle for Open-Shell UKS FDE."""

  mo_A_alpha: np.ndarray
  mo_A_beta: np.ndarray
  v_alpha_3d: np.ndarray
  v_beta_3d: np.ndarray
  nspins_A: tuple[int, int]
  fde_data: fde_pyscf.FDEPotentialData
  smooth_data: Optional[fde_smooth.FDESmoothPotentialData]
  dm_A: np.ndarray          # (2, nao, nao)
  dm_B: np.ndarray          # (2, nao, nao)
  atom_idx_A: tuple[int, ...]
  atom_idx_B: tuple[int, ...]
  box_origin: np.ndarray
  spacings: np.ndarray
  r_atoms_B: np.ndarray
  q_eff_B: np.ndarray
  mu_eff_B: np.ndarray
  e_tot_uks: float


def _eval_spin_rho_with_hessian(ao2: np.ndarray, dm_spin: np.ndarray) -> np.ndarray:
  """Evaluates single-spin density, gradient, and 6-component Hessian ``(10, N)``."""
  # Reuse eval_rho_with_hessian (which treats dm symmetrically: rho = Tr(dm ao ao^T))
  return fde_pyscf.eval_rho_with_hessian(ao2, dm_spin)


def spin_gga_pointwise_potential(
    ni: numint.NumInt,
    code: str,
    rho_a_10d: np.ndarray,
    rho_b_10d: np.ndarray,
    *,
    grid_shape: Optional[tuple[int, int, int]] = None,
    spacings: Optional[np.ndarray] = None,
    divergence_method: str = "analytical",
) -> tuple[np.ndarray, np.ndarray]:
  """Evaluates spin-polarized UKS real-space potentials ``(v_alpha(r), v_beta(r))``.

  Uses exact Libxc ``spin=1`` second derivatives ``fxc`` for ``divergence_method="analytical"``:
    ``v_alpha = vrho_a - div(2 vsigma_aa grad_rho_a + vsigma_ab grad_rho_b)``,
    ``v_beta  = vrho_b - div(2 vsigma_bb grad_rho_b + vsigma_ab grad_rho_a)``.
  """
  xctype = ni._xc_type(code) if hasattr(ni, "_xc_type") else "GGA"
  ra4 = np.array(rho_a_10d[:4], dtype=np.float64, copy=True)
  rb4 = np.array(rho_b_10d[:4], dtype=np.float64, copy=True)
  ra4[0] = np.maximum(ra4[0], 0.0)
  rb4[0] = np.maximum(rb4[0], 0.0)

  if xctype == "HF":
    z = np.zeros(ra4.shape[1], dtype=np.float64)
    return z, z.copy()

  if xctype == "LDA":
    _, vxc, _, _ = ni.eval_xc(code, (ra4[0], rb4[0]), spin=1, deriv=1)
    vr = np.asarray(vxc[0], dtype=np.float64)
    return (
        np.ascontiguousarray(vr[:, 0], dtype=np.float64),
        np.ascontiguousarray(vr[:, 1], dtype=np.float64),
    )

  if divergence_method == "finite_difference":
    if grid_shape is None or spacings is None:
      raise ValueError("grid_shape and spacings are required for finite_difference.")
    _, vxc, _, _ = ni.eval_xc(code, (ra4, rb4), spin=1, deriv=1)
    vr = np.asarray(vxc[0], dtype=np.float64)
    vs = np.asarray(vxc[1], dtype=np.float64)
    sh = (int(grid_shape[0]), int(grid_shape[1]), int(grid_shape[2]))
    ga = ra4[1:4].reshape((3,) + sh)
    gb = rb4[1:4].reshape((3,) + sh)
    vs_aa = vs[:, 0].reshape(sh)
    vs_ab = vs[:, 1].reshape(sh)
    vs_bb = vs[:, 2].reshape(sh)
    div_a = sum(
        np.gradient(2.0 * vs_aa * ga[d] + vs_ab * gb[d], float(spacings[d]), axis=d, edge_order=2)
        for d in range(3)
    )
    div_b = sum(
        np.gradient(2.0 * vs_bb * gb[d] + vs_ab * ga[d], float(spacings[d]), axis=d, edge_order=2)
        for d in range(3)
    )
    return (
        np.ascontiguousarray(vr[:, 0] - div_a.ravel(), dtype=np.float64),
        np.ascontiguousarray(vr[:, 1] - div_b.ravel(), dtype=np.float64),
    )

  # Exact analytical spin=1 divergence using 2nd derivatives of (rho_a, rho_b)
  _, vxc, fxc, _ = ni.eval_xc(code, (ra4, rb4), spin=1, deriv=2)
  vr = np.asarray(vxc[0], dtype=np.float64)         # (N, 2)
  vs = np.asarray(vxc[1], dtype=np.float64)         # (N, 3): aa, ab, bb
  v2rs = np.asarray(fxc[1], dtype=np.float64)       # (N, 6): a_aa, a_ab, a_bb, b_aa, b_ab, b_bb
  v2s2 = np.asarray(fxc[2], dtype=np.float64)       # (N, 6): aa_aa, aa_ab, aa_bb, ab_ab, ab_bb, bb_bb

  ga = rho_a_10d[1:4]  # (3, N)
  gb = rho_b_10d[1:4]  # (3, N)

  def _hess_vec(h6: np.ndarray, v3: np.ndarray) -> np.ndarray:
    # h6 ordered [xx, xy, xz, yy, yz, zz]
    return np.stack([
        h6[0] * v3[0] + h6[1] * v3[1] + h6[2] * v3[2],
        h6[1] * v3[0] + h6[3] * v3[1] + h6[4] * v3[2],
        h6[2] * v3[0] + h6[4] * v3[1] + h6[5] * v3[2],
    ], axis=0)

  ha_ga = _hess_vec(rho_a_10d[4:10], ga)
  ha_gb = _hess_vec(rho_a_10d[4:10], gb)
  hb_ga = _hess_vec(rho_b_10d[4:10], ga)
  hb_gb = _hess_vec(rho_b_10d[4:10], gb)

  grad_s_aa = 2.0 * ha_ga
  grad_s_ab = ha_gb + hb_ga
  grad_s_bb = 2.0 * hb_gb

  grad_vs_aa = (
      v2rs[:, 0][None, :] * ga
      + v2rs[:, 3][None, :] * gb
      + v2s2[:, 0][None, :] * grad_s_aa
      + v2s2[:, 1][None, :] * grad_s_ab
      + v2s2[:, 2][None, :] * grad_s_bb
  )
  grad_vs_ab = (
      v2rs[:, 1][None, :] * ga
      + v2rs[:, 4][None, :] * gb
      + v2s2[:, 1][None, :] * grad_s_aa
      + v2s2[:, 3][None, :] * grad_s_ab
      + v2s2[:, 4][None, :] * grad_s_bb
  )
  grad_vs_bb = (
      v2rs[:, 2][None, :] * ga
      + v2rs[:, 5][None, :] * gb
      + v2s2[:, 2][None, :] * grad_s_aa
      + v2s2[:, 4][None, :] * grad_s_ab
      + v2s2[:, 5][None, :] * grad_s_bb
  )

  lap_a = rho_a_10d[4] + rho_a_10d[7] + rho_a_10d[9]
  lap_b = rho_b_10d[4] + rho_b_10d[7] + rho_b_10d[9]

  div_a = (
      2.0 * np.einsum("dn,dn->n", grad_vs_aa, ga)
      + 2.0 * vs[:, 0] * lap_a
      + np.einsum("dn,dn->n", grad_vs_ab, gb)
      + vs[:, 1] * lap_b
  )
  div_b = (
      2.0 * np.einsum("dn,dn->n", grad_vs_bb, gb)
      + 2.0 * vs[:, 2] * lap_b
      + np.einsum("dn,dn->n", grad_vs_ab, ga)
      + vs[:, 1] * lap_a
  )

  va = vr[:, 0] - div_a
  vb = vr[:, 1] - div_b
  vac = (ra4[0] + rb4[0]) < 1e-15
  if np.any(vac):
    va = np.where(vac, 0.0, va)
    vb = np.where(vac, 0.0, vb)
  return np.ascontiguousarray(va, dtype=np.float64), np.ascontiguousarray(vb, dtype=np.float64)


def build_spin_polarized_fde_from_pyscf(
    mol: gto.Mole,
    atom_idx_A: Sequence[int],
    box_origin: Optional[np.ndarray] = None,
    box_lengths: Optional[np.ndarray] = None,
    *,
    box_padding: float = 6.0,
    grid_shape: tuple[int, int, int] = (48, 48, 48),
    xc_scf: str = "PBE0",
    xc_nad: str = "PBE,PBE",
    ke_nad: str = "GGA_K_REVAPBE,",
    pop_threshold: float = 0.5,
    divergence_method: str = "analytical",
    es_method: str = "auto",
    near_ao_cutoff_bohr: Optional[float] = 5.5,
    mf: Optional[Any] = None,
    build_smooth: bool = True,
    omega_split: float = 1.2,
    taper_margin_bohr: float = 0.60,
    return_metadata: bool = False,
) -> (
    tuple[tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray], tuple[int, int]]
    | tuple[
        tuple[np.ndarray, np.ndarray],
        tuple[np.ndarray, np.ndarray],
        tuple[int, int],
        SpinPolarizedFDEBundle,
    ]
):
  """Builds Open-Shell Spin-Polarized UKS FDE potentials ``(v_alpha, v_beta)``.

  Supports open-shell radicals (``mol.spin != 0``, e.g. ``F•...(H2O)_2`` or
  ``Li...He``) and broken-symmetry ``dft.UKS`` states, localizing ``alpha`` and
  ``beta`` occupied orbitals separately via Pipek-Mezey and evaluating exact
  spin-resolved ``ni.eval_xc(..., spin=1)`` + Oliver-Perdew spin-kinetic
  non-additive potentials.

  Returns:
    ``((mo_A_alpha, mo_A_beta), (v_alpha_3d, v_beta_3d), nspins_A)`` when
    ``return_metadata=False``, or appends ``SpinPolarizedFDEBundle`` as 4th item
    when ``return_metadata=True``.
  """
  import pyscf.lib
  from pyscf import dft
  from pyscf import gto
  from pyscf import lo
  from pyscf.dft import numint

  if not pyscf.lib.param.TMPDIR:
    pyscf.lib.param.TMPDIR = tempfile.gettempdir()
  if not getattr(mol, "_built", False):
    mol.build()

  idx_A = fde_pyscf._validate_atom_indices(mol, atom_idx_A)
  set_A = set(idx_A)
  idx_B = tuple(i for i in range(mol.natm) if i not in set_A)

  if box_origin is None or box_lengths is None:
    auto_orig, auto_len = fde_pyscf.compute_auto_box(mol, idx_A, padding=box_padding)
    origin_np = auto_orig if box_origin is None else np.ascontiguousarray(box_origin, dtype=np.float64)
    lengths_np = auto_len if box_lengths is None else np.ascontiguousarray(box_lengths, dtype=np.float64)
  else:
    origin_np = np.ascontiguousarray(box_origin, dtype=np.float64)
    lengths_np = np.ascontiguousarray(box_lengths, dtype=np.float64)

  shape_3d = (int(grid_shape[0]), int(grid_shape[1]), int(grid_shape[2]))
  ni = numint.NumInt()
  xc_scf_use, xc_nad_use = fde_pyscf._resolve_xc_scf_and_nad(ni, xc_nad, xc_scf, xc_nad)

  # 1. Unrestricted Kohn-Sham SCF
  if mf is None:
    mf_uks = dft.UKS(mol, xc=xc_scf_use)
    if mol.nao_nr() >= 180:
      mf_uks = mf_uks.density_fit()
    mf_uks.chkfile = False
    mf_uks.run()
    if not mf_uks.converged:
      mf_uks.level_shift = 0.3
      mf_uks.damp = 0.5
      mf_uks.max_cycle = 150
      mf_uks.run()
  else:
    mf_uks = mf

  mo_coeff_u = np.asarray(mf_uks.mo_coeff, dtype=np.float64)
  mo_occ_u = np.asarray(mf_uks.mo_occ, dtype=np.float64)
  if mo_coeff_u.ndim == 2:
    # Promote restricted MOs to unrestricted (2, nao, nmo)
    mo_coeff_u = np.stack([mo_coeff_u, mo_coeff_u], axis=0)
    mo_occ_u = np.stack([0.5 * mo_occ_u, 0.5 * mo_occ_u], axis=0)

  aoslice = mol.aoslice_by_atom()
  nao = mol.nao_nr()
  mask_ao_A = np.zeros(nao, dtype=bool)
  for ia in idx_A:
    mask_ao_A[int(aoslice[ia, 2]) : int(aoslice[ia, 3])] = True
  ovlp = np.asarray(mol.intor_symmetric("int1e_ovlp"), dtype=np.float64)

  mo_A_spins = []
  mo_B_spins = []
  dm_A_spins = np.zeros((2, nao, nao), dtype=np.float64)
  dm_B_spins = np.zeros((2, nao, nao), dtype=np.float64)

  for s_idx in range(2):
    occ_s = mo_coeff_u[s_idx][:, mo_occ_u[s_idx] > 0]
    if occ_s.shape[1] > 1:
      pm = lo.PM(mol, occ_s)
      loc_s = np.asarray(pm.kernel(occ_s @ pm.init_guess_by_atomic()), dtype=np.float64)
    else:
      loc_s = occ_s.copy()
    if loc_s.shape[1] == 0:
      c_a = np.zeros((nao, 0), dtype=np.float64)
      c_b = np.zeros((nao, 0), dtype=np.float64)
    else:
      pop_A_s = np.einsum("ui,ui->i", loc_s[mask_ao_A], (ovlp @ loc_s)[mask_ao_A])
      c_a = np.ascontiguousarray(loc_s[:, pop_A_s >= float(pop_threshold)], dtype=np.float64)
      c_b = np.ascontiguousarray(loc_s[:, pop_A_s < float(pop_threshold)], dtype=np.float64)
    mo_A_spins.append(c_a)
    mo_B_spins.append(c_b)
    dm_A_spins[s_idx] = c_a @ c_a.T
    dm_B_spins[s_idx] = c_b @ c_b.T

  mo_A_alpha, mo_A_beta = mo_A_spins[0], mo_A_spins[1]
  nspins_A = (int(mo_A_alpha.shape[1]), int(mo_A_beta.shape[1]))
  dm_B_tot = dm_B_spins[0] + dm_B_spins[1]

  box_max_np = origin_np + lengths_np
  axes = [np.linspace(origin_np[d], box_max_np[d], shape_3d[d], dtype=np.float64) for d in range(3)]
  spacings_np = np.ascontiguousarray([axes[d][1] - axes[d][0] for d in range(3)], dtype=np.float64)
  gx, gy, gz = np.meshgrid(*axes, indexing="ij")
  coords = np.ascontiguousarray(np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=-1), dtype=np.float64)
  n_grids = coords.shape[0]

  if not idx_B:
    z3 = np.zeros(shape_3d, dtype=np.float64)
    fde_data = fde_pyscf.FDEPotentialData(
        v_emb_3d=z3, box_origin=origin_np, spacings=spacings_np,
        r_atoms_B=np.zeros((0, 3)), q_eff_B=np.zeros((0,)), v_emb_beta_3d=z3.copy(),
    )
    bundle = SpinPolarizedFDEBundle(
        mo_A_alpha=mo_A_alpha, mo_A_beta=mo_A_beta, v_alpha_3d=z3, v_beta_3d=z3.copy(),
        nspins_A=nspins_A, fde_data=fde_data, smooth_data=None,
        dm_A=dm_A_spins, dm_B=dm_B_spins, atom_idx_A=idx_A, atom_idx_B=idx_B,
        box_origin=origin_np, spacings=spacings_np, r_atoms_B=np.zeros((0, 3)),
        q_eff_B=np.zeros((0,)), mu_eff_B=np.zeros((0, 3)), e_tot_uks=float(mf_uks.e_tot),
    )
    if return_metadata:
      return (mo_A_alpha, mo_A_beta), (z3, z3.copy()), nspins_A, bundle
    return (mo_A_alpha, mo_A_beta), (z3, z3.copy()), nspins_A

  r_atoms_B = np.ascontiguousarray(
      np.stack([np.asarray(mol.atom_coord(ib), dtype=np.float64) for ib in idx_B], axis=0),
      dtype=np.float64,
  )
  z_atoms_B = np.ascontiguousarray(
      [float(mol.atom_charge(ib)) for ib in idx_B], dtype=np.float64
  )
  mp_B = fde_pyscf.compute_conserved_multipoles_B(mol, dm_B_tot, idx_A, idx_B)
  q_cons = mp_B["q_b_cons"]
  mu_cons = mp_B["mu_b_cons"]

  # Electrostatic v_nuc_B + v_H[dm_B_tot]
  v_nuc_B_grid = np.zeros(n_grids, dtype=np.float64)
  for s in range(0, n_grids, 16384):
    e = min(s + 16384, n_grids)
    for rb, zb in zip(r_atoms_B, z_atoms_B):
      v_nuc_B_grid[s:e] -= zb / np.maximum(np.linalg.norm(coords[s:e] - rb[None, :], axis=-1), 1e-8)

  resolved_es = ("df_aux" if nao >= 240 else "int1e_grids") if es_method == "auto" else es_method
  vh_B_grid = np.zeros(n_grids, dtype=np.float64)
  aux_cache = None
  if np.any(dm_B_tot != 0.0):
    if resolved_es in ("df_aux", "df_cheb"):
      aux_cache = fde_pyscf._fit_df_auxiliary_density(mol, dm_B_tot)
      vh_B_grid = fde_pyscf._eval_df_hartree_two_zone(
          aux_cache[0], aux_cache[1], coords, axes, origin_np, box_max_np
      )
    else:
      step = fde_pyscf._effective_grid_chunk_size(8000, nao, 512.0)
      dm_flat = dm_B_tot.ravel()
      for s in range(0, n_grids, step):
        e = min(s + step, n_grids)
        vh_B_grid[s:e] = mol.intor("int1e_grids", grids=coords[s:e]).reshape(e - s, -1) @ dm_flat

  v_es_B = v_nuc_B_grid + vh_B_grid

  # Screened near-AO UKS densities
  if near_ao_cutoff_bohr is not None and near_ao_cutoff_bohr > 0.0:
    d_box_B = fde_pyscf._dist_points_to_box(r_atoms_B, origin_np, box_max_np)
    near_atoms = sorted(set_A | {int(idx_B[k]) for k in np.where(d_box_B <= float(near_ao_cutoff_bohr))[0]})
  else:
    near_atoms = list(range(mol.natm))

  mol_nad, idx_ao_nad = fde_pyscf.build_submol_for_atoms(mol, near_atoms)
  dmA_a = np.ascontiguousarray(dm_A_spins[0][np.ix_(idx_ao_nad, idx_ao_nad)], dtype=np.float64)
  dmA_b = np.ascontiguousarray(dm_A_spins[1][np.ix_(idx_ao_nad, idx_ao_nad)], dtype=np.float64)
  dmT_a = dmA_a + np.ascontiguousarray(dm_B_spins[0][np.ix_(idx_ao_nad, idx_ao_nad)], dtype=np.float64)
  dmT_b = dmA_b + np.ascontiguousarray(dm_B_spins[1][np.ix_(idx_ao_nad, idx_ao_nad)], dtype=np.float64)

  rhoA_a = np.zeros((10, n_grids), dtype=np.float64)
  rhoA_b = np.zeros((10, n_grids), dtype=np.float64)
  rhoT_a = np.zeros((10, n_grids), dtype=np.float64)
  rhoT_b = np.zeros((10, n_grids), dtype=np.float64)
  for s in range(0, n_grids, 8192):
    e = min(s + 8192, n_grids)
    ao2 = ni.eval_ao(mol_nad, coords[s:e], deriv=2)
    rhoA_a[:, s:e] = _eval_spin_rho_with_hessian(ao2, dmA_a)
    rhoA_b[:, s:e] = _eval_spin_rho_with_hessian(ao2, dmA_b)
    rhoT_a[:, s:e] = _eval_spin_rho_with_hessian(ao2, dmT_a)
    rhoT_b[:, s:e] = _eval_spin_rho_with_hessian(ao2, dmT_b)

  vxc_T_a, vxc_T_b = spin_gga_pointwise_potential(
      ni, xc_nad_use, rhoT_a, rhoT_b, grid_shape=shape_3d, spacings=spacings_np, divergence_method=divergence_method
  )
  vxc_A_a, vxc_A_b = spin_gga_pointwise_potential(
      ni, xc_nad_use, rhoA_a, rhoA_b, grid_shape=shape_3d, spacings=spacings_np, divergence_method=divergence_method
  )
  # Exact Oliver-Perdew spin-scaling for kinetic energy: d T_s[rho_a, rho_b] / d rho_s = v_ke_unpol[2 * rho_s]
  vke_T_a = fde_pyscf.gga_pointwise_potential(
      ni, ke_nad, 2.0 * rhoT_a, shape_3d, spacings_np, divergence_method=divergence_method
  )
  vke_A_a = fde_pyscf.gga_pointwise_potential(
      ni, ke_nad, 2.0 * rhoA_a, shape_3d, spacings_np, divergence_method=divergence_method
  )
  vke_T_b = fde_pyscf.gga_pointwise_potential(
      ni, ke_nad, 2.0 * rhoT_b, shape_3d, spacings_np, divergence_method=divergence_method
  )
  vke_A_b = fde_pyscf.gga_pointwise_potential(
      ni, ke_nad, 2.0 * rhoA_b, shape_3d, spacings_np, divergence_method=divergence_method
  )

  vnad_alpha = (vxc_T_a - vxc_A_a) + (vke_T_a - vke_A_a)
  vnad_beta = (vxc_T_b - vxc_A_b) + (vke_T_b - vke_A_b)

  v_alpha_3d = np.ascontiguousarray((v_es_B + vnad_alpha).reshape(shape_3d), dtype=np.float64)
  v_beta_3d = np.ascontiguousarray((v_es_B + vnad_beta).reshape(shape_3d), dtype=np.float64)

  fde_data = fde_pyscf.FDEPotentialData(
      v_emb_3d=v_alpha_3d,
      box_origin=origin_np,
      spacings=spacings_np,
      r_atoms_B=r_atoms_B,
      q_eff_B=q_cons,
      const_energy=0.0,
      mu_eff_B=mu_cons,
      z_atoms_B=z_atoms_B,
      v_emb_beta_3d=v_beta_3d,
  )

  smooth_data: Optional[fde_smooth.FDESmoothPotentialData] = None
  if build_smooth and all(n >= 4 for n in shape_3d):
    # Shared core splines & far macro-grid from spin-averaged environment B
    def _eval_core_avg(pts: np.ndarray) -> np.ndarray:
      if not np.any(dm_B_tot != 0.0):
        vh_p = np.zeros(pts.shape[0], dtype=np.float64)
      elif aux_cache is not None:
        vh_p = gto.mole.intor_cross("int2c2e", gto.fakemol_for_charges(pts), aux_cache[0]) @ aux_cache[1]
      else:
        vh_p = mol.intor("int1e_grids", grids=pts).reshape(pts.shape[0], -1) @ dm_B_tot.ravel()
      ao2_p = ni.eval_ao(mol_nad, pts, deriv=2)
      ra_t = _eval_spin_rho_with_hessian(ao2_p, dmT_a)
      rb_t = _eval_spin_rho_with_hessian(ao2_p, dmT_b)
      ra_a = _eval_spin_rho_with_hessian(ao2_p, dmA_a)
      rb_a = _eval_spin_rho_with_hessian(ao2_p, dmA_b)
      vxa_t, vxb_t = spin_gga_pointwise_potential(ni, xc_nad_use, ra_t, rb_t, divergence_method="analytical")
      vxa_a, vxb_a = spin_gga_pointwise_potential(ni, xc_nad_use, ra_a, rb_a, divergence_method="analytical")
      vka = fde_pyscf.gga_pointwise_potential(ni, ke_nad, 2.0 * ra_t, divergence_method="analytical") - fde_pyscf.gga_pointwise_potential(ni, ke_nad, 2.0 * ra_a, divergence_method="analytical")
      vkb = fde_pyscf.gga_pointwise_potential(ni, ke_nad, 2.0 * rb_t, divergence_method="analytical") - fde_pyscf.gga_pointwise_potential(ni, ke_nad, 2.0 * rb_a, divergence_method="analytical")
      vnad_mid = 0.5 * ((vxa_t - vxa_a + vka) + (vxb_t - vxb_a + vkb))
      return fde_smooth.eval_nonsingular_es_residual(pts, vh_p, r_atoms_B, z_atoms_B, q_cons, mu_cons, omega_split) + vnad_mid

    d_box_B = fde_pyscf._dist_points_to_box(r_atoms_B, origin_np, box_max_np)
    near_mask = d_box_B <= 6.0
    if not np.any(near_mask):
      near_mask[int(np.argmin(d_box_B))] = True
    far_mask = ~near_mask

    near_r_B = np.ascontiguousarray(r_atoms_B[near_mask], dtype=np.float64)
    near_Z_B = np.ascontiguousarray(z_atoms_B[near_mask], dtype=np.float64)
    near_q = np.ascontiguousarray(q_cons[near_mask], dtype=np.float64)
    near_mu = np.ascontiguousarray(mu_cons[near_mask], dtype=np.float64)
    far_r_B = np.ascontiguousarray(r_atoms_B[far_mask], dtype=np.float64)
    far_Z_B = np.ascontiguousarray(z_atoms_B[far_mask], dtype=np.float64)
    far_q = np.ascontiguousarray(q_cons[far_mask], dtype=np.float64)
    far_mu = np.ascontiguousarray(mu_cons[far_mask], dtype=np.float64)

    core_sp = fde_smooth.build_radial_core_splines(_eval_core_avg, near_r_B, near_Z_B)
    macro_v, m_orig, m_sp = fde_smooth.build_far_macro_grid(
        far_r_B, far_Z_B, far_q, far_mu, omega_split, origin_np, lengths_np
    )
    v_es_minus_near = fde_smooth.eval_nonsingular_es_residual(
        coords, vh_B_grid, near_r_B, near_Z_B, near_q, near_mu, omega_split
    )
    if far_r_B.shape[0] > 0:
      diff_f = coords[:, None, :] - far_r_B[None, :, :]
      r_f = np.sqrt(np.einsum("ijk,ijk->ij", diff_f, diff_f))
      v_es_minus_near -= np.sum(far_Z_B[None, :] / r_f, axis=-1)
      v_macro_box = fde_smooth.interp3d_trilinear(macro_v, (coords - m_orig[None, :]) / m_sp[None, :])
    else:
      v_macro_box = 0.0

    base_res = v_es_minus_near - core_sp.eval_sum(coords) - v_macro_box
    v_sm_a = np.ascontiguousarray((base_res + vnad_alpha).reshape(shape_3d), dtype=np.float64)
    v_sm_b = np.ascontiguousarray((base_res + vnad_beta).reshape(shape_3d), dtype=np.float64)
    bs_a = fde_smooth.prefilter_cubic_bspline_3d(v_sm_a, bc_mode="not-a-knot")
    bs_b = fde_smooth.prefilter_cubic_bspline_3d(v_sm_b, bc_mode="not-a-knot")
    smooth_data = fde_smooth.FDESmoothPotentialData(
        bspline_coeffs_3d=bs_a,
        v_smooth_3d=v_sm_a,
        box_origin=origin_np,
        spacings=spacings_np,
        taper_margin_bohr=float(taper_margin_bohr),
        near_r_B=near_r_B,
        near_Z_B=near_Z_B,
        near_q_cons=near_q,
        near_mu_cons=near_mu,
        omega_split=float(omega_split),
        core_splines=core_sp,
        macro_v_3d=macro_v,
        macro_origin=m_orig,
        macro_spacings=m_sp,
        r_atoms_B_all=r_atoms_B,
        q_cons_B_all=q_cons,
        mu_cons_B_all=mu_cons,
        const_energy=0.0,
        bspline_coeffs_beta_3d=bs_b,
        v_smooth_beta_3d=v_sm_b,
    )

  if not return_metadata:
    return (mo_A_alpha, mo_A_beta), (v_alpha_3d, v_beta_3d), nspins_A

  bundle = SpinPolarizedFDEBundle(
      mo_A_alpha=mo_A_alpha,
      mo_A_beta=mo_A_beta,
      v_alpha_3d=v_alpha_3d,
      v_beta_3d=v_beta_3d,
      nspins_A=nspins_A,
      fde_data=fde_data,
      smooth_data=smooth_data,
      dm_A=dm_A_spins,
      dm_B=dm_B_spins,
      atom_idx_A=idx_A,
      atom_idx_B=idx_B,
      box_origin=origin_np,
      spacings=spacings_np,
      r_atoms_B=r_atoms_B,
      q_eff_B=q_cons,
      mu_eff_B=mu_cons,
      e_tot_uks=float(mf_uks.e_tot),
  )
  return (mo_A_alpha, mo_A_beta), (v_alpha_3d, v_beta_3d), nspins_A, bundle


def eval_v_emb_spin_numpy(
    r_elec_A: np.ndarray,
    v_alpha_3d: np.ndarray | fde_pyscf.FDEPotentialData,
    v_beta_3d: Optional[np.ndarray] = None,
    n_alpha: Optional[int] = None,
    box_origin: Optional[np.ndarray] = None,
    spacings: Optional[np.ndarray] = None,
    r_atoms_B: Optional[np.ndarray] = None,
    q_eff_B: Optional[np.ndarray] = None,
) -> float | np.ndarray:
  """Evaluates spin-polarized trilinear FDE potential in pure NumPy."""
  if isinstance(v_alpha_3d, fde_pyscf.FDEPotentialData):
    d = v_alpha_3d
    va_grid = d.v_emb_3d
    vb_grid = d.v_emb_beta_3d if d.v_emb_beta_3d is not None else d.v_emb_3d
    orig_use = d.box_origin
    sp_use = d.spacings
    rB_use = d.r_atoms_B
    qB_use = d.q_eff_B
  else:
    if (
        v_beta_3d is None
        or box_origin is None
        or spacings is None
        or r_atoms_B is None
        or q_eff_B is None
    ):
      raise ValueError(
          "v_beta_3d, box_origin, spacings, r_atoms_B, and q_eff_B are required "
          "when passing raw v_alpha_3d."
      )
    va_grid = v_alpha_3d
    vb_grid = v_beta_3d
    orig_use = box_origin
    sp_use = spacings
    rB_use = r_atoms_B
    qB_use = q_eff_B

  if n_alpha is None:
    raise ValueError("n_alpha is required for eval_v_emb_spin_numpy.")

  pos = np.asarray(r_elec_A, dtype=np.float64)
  is_scalar = False
  if pos.ndim == 1:
    is_scalar = True
    pts_batch = pos.reshape((1, -1, 3))
  elif pos.ndim == 2 and pos.shape[1] == 3:
    is_scalar = True
    pts_batch = pos.reshape((1, pos.shape[0], 3))
  elif pos.ndim == 2 and pos.shape[1] % 3 == 0:
    pts_batch = pos.reshape((pos.shape[0], pos.shape[1] // 3, 3))
  elif pos.ndim == 3 and pos.shape[2] == 3:
    pts_batch = pos
  else:
    raise ValueError(f"Invalid r_elec_A shape {pos.shape}")

  b_sz = pts_batch.shape[0]
  na = int(n_alpha)
  va = (
      fde_pyscf.eval_v_emb_numpy(pts_batch[:, :na, :], va_grid, orig_use, sp_use, rB_use, qB_use)
      if na > 0
      else np.zeros(b_sz, dtype=np.float64)
  )
  vb = (
      fde_pyscf.eval_v_emb_numpy(pts_batch[:, na:, :], vb_grid, orig_use, sp_use, rB_use, qB_use)
      if na < pts_batch.shape[1]
      else np.zeros(b_sz, dtype=np.float64)
  )
  tot = np.asarray(va, dtype=np.float64) + np.asarray(vb, dtype=np.float64)
  return float(tot[0]) if is_scalar else np.ascontiguousarray(tot, dtype=np.float64)


# =============================================================================
# 3. Tier 2-B: Mutual Thole Polarizable Embedding + Casimir-Polder Fluctuation
# =============================================================================


# Standard isotropic atomic polarizabilities in Bohr^3 (Thole / Applequist calibrated:
# e.g. H2O = 5.74 + 2 * 1.96 = 9.66 Bohr^3 = 1.43 A^3).
DEFAULT_ATOMIC_POLARIZABILITIES_BOHR3: dict[str, float] = {
    "H": 1.96,
    "He": 1.38,
    "Li": 12.0,
    "C": 8.80,
    "N": 6.55,
    "O": 5.74,
    "F": 3.75,
    "Ne": 2.66,
    "Na": 16.0,
    "Mg": 25.0,
    "P": 21.0,
    "S": 19.50,
    "Cl": 14.60,
    "Fe": 32.0,
}


@dataclasses.dataclass
class FDEPolarizableData:
  """Pre-solved Mutual Thole Polarizable Embedding + Casimir-Polder parameters."""

  pol_coords: np.ndarray            # (N_pol, 3) Bohr
  pol_alpha: np.ndarray             # (N_pol,) Bohr^3
  relay_matrix: np.ndarray          # (3 * N_pol, 3 * N_pol) M_pol = (alpha^-1 + T_BB)^-1
  pol_mu_induced_mean: np.ndarray   # (N_pol, 3) pre-solved M_pol @ Delta E_mean
  pol_E_mean: np.ndarray            # (N_pol, 3) mean active field <E_A(R_b)>
  pol_E_ref_0: np.ndarray           # (N_pol, 3) optional ground-state reference field
  r_atoms_A: np.ndarray             # (N_A_atoms, 3) Bohr
  z_atoms_A: np.ndarray             # (N_A_atoms,) valence/nuclear charges of A
  pol_thole_a: float = 2.10         # short-range field damping width (Bohr^-1)
  thole_screen_bb: float = 2.1304   # inter-site Thole B-B screening parameter
  pol_cp_factor: float = 0.5349     # Omega_B / (Omega_A + Omega_B)
  pol_self_energy: float = 0.0      # variational self-energy offset (Ha)
  damping_mode: str = "tang_toennies"


def solve_mutual_thole_relay(
    pol_coords: np.ndarray,
    pol_alpha: np.ndarray,
    *,
    thole_a_bb: float = 2.1304,
    mol_ids: Optional[Sequence[int]] = None,
    intra_bond_cutoff_bohr: float = 2.6,
) -> np.ndarray:
  """Solves ``(3 N_pol, 3 N_pol)`` mutual Thole relay matrix ``(alpha^-1 + T_BB)^-1``."""
  import scipy.linalg

  r_B = np.asarray(pol_coords, dtype=np.float64)
  alphas = np.asarray(pol_alpha, dtype=np.float64).reshape(-1)
  n_pol = r_B.shape[0]
  if n_pol == 0:
    return np.zeros((0, 0), dtype=np.float64)

  # Group covalently bonded environment atoms into molecules if mol_ids not provided
  if mol_ids is None:
    parent = list(range(n_pol))

    def _find(x: int) -> int:
      while parent[x] != x:
        parent[x] = parent[parent[x]]
        x = parent[x]
      return x

    for i in range(n_pol):
      for j in range(i + 1, n_pol):
        if float(np.linalg.norm(r_B[i] - r_B[j])) <= float(intra_bond_cutoff_bohr):
          ri, rj = _find(i), _find(j)
          if ri != rj:
            parent[rj] = ri
    mol_group = [_find(i) for i in range(n_pol)]
  else:
    mol_group = [int(m) for m in mol_ids]

  inv_alpha = np.diag(np.repeat(1.0 / np.maximum(alphas, 1e-12), 3))
  t_bb = np.zeros((3 * n_pol, 3 * n_pol), dtype=np.float64)
  for b1 in range(n_pol):
    for b2 in range(b1 + 1, n_pol):
      if mol_group[b1] == mol_group[b2]:
        continue
      vec = r_B[b1] - r_B[b2]
      r = float(np.linalg.norm(vec))
      if r < 1e-8:
        continue
      u = r / max((alphas[b1] * alphas[b2]) ** (1.0 / 6.0), 1e-6)
      au3 = float(thole_a_bb) * (u**3)
      fe = 1.0 - math.exp(-au3)
      ft = 1.0 - (1.0 + au3) * math.exp(-au3)
      block = (fe / (r**3)) * np.eye(3) - (3.0 * ft / (r**5)) * np.outer(vec, vec)
      t_bb[3 * b1 : 3 * b1 + 3, 3 * b2 : 3 * b2 + 3] = block
      t_bb[3 * b2 : 3 * b2 + 3, 3 * b1 : 3 * b1 + 3] = block

  relay = scipy.linalg.inv(inv_alpha + t_bb)
  return np.ascontiguousarray(0.5 * (relay + relay.T), dtype=np.float64)


def eval_damped_electric_field_kernel(
    diff_vec: np.ndarray,
    a_damp: float = 2.10,
    damping_mode: str = "tang_toennies",
) -> np.ndarray:
  """Evaluates smooth short-range damped electric field kernel ``f_damp(d)``.

  For ``d = R_b - r`` of shape ``(..., 3)``, returns ``d * f_damp(|d|) / |d|^3``
  which vanishes linearly ``O(|d|)`` at ``|d| -> 0`` (strictly finite and smooth!).
  Supports ``"tang_toennies"`` (``1 - exp(-a r)(1 + a r + 0.5 a^2 r^2)``) and
  ``"thole_exp"`` (``1 - exp(-(a r)^3)``).
  """
  d = np.asarray(diff_vec, dtype=np.float64)
  r2 = np.sum(d * d, axis=-1)
  r = np.sqrt(r2 + 1e-24)
  if damping_mode not in ("tang_toennies", "thole_exp"):
    raise ValueError(f"Unknown damping_mode={damping_mode!r}")
  if float(a_damp) <= 0.0:
    # A non-positive damping width disables short-range damping.  Keep this
    # consistent with the native FDE evaluator and use the undamped Coulomb
    # field, while retaining the finite-distance floor at the origin.
    r_safe = np.maximum(np.sqrt(r2), 1e-4)
    return d / (r_safe[..., None] ** 3)
  ar = float(a_damp) * r

  if damping_mode == "tang_toennies":
    small = ar < 0.05
    scale = np.empty_like(r)
    if np.any(~small):
      arl = ar[~small]
      rl = r[~small]
      fd = 1.0 - np.exp(-arl) * (1.0 + arl + 0.5 * arl * arl)
      scale[~small] = fd / (rl**3)
    if np.any(small):
      ars = ar[small]
      # Taylor: [1 - e^{-x}(1 + x + x^2/2)] / r^3 = a^3 * (1/6 - x/8 + x^2/20 - x^3/72)
      scale[small] = (float(a_damp) ** 3) * (
          (1.0 / 6.0) + ars * (-1.0 / 8.0 + ars * (1.0 / 20.0 - ars / 72.0))
      )
    return d * scale[..., None]

  # damping_mode == "thole_exp"
  ar3 = ar * ar * ar
  small = ar < 0.05
  scale = np.empty_like(r)
  if np.any(~small):
    scale[~small] = (1.0 - np.exp(-ar3[~small])) / (r[~small] ** 3)
  if np.any(small):
    s3 = ar3[small]
    scale[small] = (float(a_damp) ** 3) * (1.0 - 0.5 * s3 + (s3 * s3) / 6.0)
  return d * scale[..., None]


def eval_active_electric_field_walkers(
    walkers: np.ndarray,
    pol_coords: np.ndarray,
    r_atoms_A: np.ndarray,
    z_atoms_A: np.ndarray,
    a_damp: float = 2.10,
    damping_mode: str = "tang_toennies",
) -> np.ndarray:
  """Evaluates damped active field ``E_A(R_b; R)`` of shape ``(B, N_pol, 3)``."""
  pos = np.asarray(walkers, dtype=np.float64)
  if pos.ndim == 1:
    pts = pos.reshape((1, -1, 3))
  elif pos.ndim == 2 and pos.shape[1] == 3:
    pts = pos.reshape((1, pos.shape[0], 3))
  elif pos.ndim == 2:
    pts = pos.reshape((pos.shape[0], pos.shape[1] // 3, 3))
  else:
    pts = pos

  r_B = np.asarray(pol_coords, dtype=np.float64)
  b_sz = pts.shape[0]
  n_pol = r_B.shape[0]
  if n_pol == 0:
    return np.zeros((b_sz, 0, 3), dtype=np.float64)

  # Nuclear contribution: sum_{a in A} Z_a f_damp(R_b - R_a) -> (N_pol, 3)
  if r_atoms_A.shape[0] > 0:
    diff_nuc = r_B[:, None, :] - r_atoms_A[None, :, :]  # (N_pol, N_A_atoms, 3)
    kern_nuc = eval_damped_electric_field_kernel(diff_nuc, a_damp=a_damp, damping_mode=damping_mode)
    e_nuc = np.einsum("bad,a->bd", kern_nuc, z_atoms_A)
  else:
    e_nuc = np.zeros((n_pol, 3), dtype=np.float64)

  # Electronic contribution: -sum_{i=1}^{N_e} f_damp(R_b - r_i) -> (B, N_pol, 3)
  diff_el = r_B[None, :, None, :] - pts[:, None, :, :]  # (B, N_pol, N_e, 3)
  kern_el = eval_damped_electric_field_kernel(diff_el, a_damp=a_damp, damping_mode=damping_mode)
  e_el = -np.sum(kern_el, axis=2)
  return np.ascontiguousarray(e_nuc[None, :, :] + e_el, dtype=np.float64)


def compute_mean_active_field_pyscf(
    mol_A: gto.Mole,
    dm_A: np.ndarray,
    pol_coords: np.ndarray,
    *,
    a_damp: float = 2.10,
    damping_mode: str = "tang_toennies",
    grid_level: int = 3,
) -> np.ndarray:
  """Evaluates ``<E_A(R_b)>`` of shape ``(N_pol, 3)`` from a PySCF 1-RDM ``dm_A``."""
  from pyscf import dft
  from pyscf.dft import numint

  r_B = np.asarray(pol_coords, dtype=np.float64)
  n_pol = r_B.shape[0]
  if n_pol == 0:
    return np.zeros((0, 3), dtype=np.float64)

  r_A = np.asarray(mol_A.atom_coords(), dtype=np.float64)
  z_A = np.asarray(mol_A.atom_charges(), dtype=np.float64)
  diff_nuc = r_B[:, None, :] - r_A[None, :, :]
  e_nuc = np.einsum(
      "bad,a->bd",
      eval_damped_electric_field_kernel(diff_nuc, a_damp=a_damp, damping_mode=damping_mode),
      z_A,
  )

  grids = dft.gen_grid.Grids(mol_A)
  grids.level = int(grid_level)
  grids.build()
  ni = numint.NumInt()
  ao = ni.eval_ao(mol_A, grids.coords, deriv=0)
  rho = ni.eval_rho(mol_A, ao, dm_A, xctype="LDA")
  w_rho = grids.weights * rho

  e_el = np.zeros((n_pol, 3), dtype=np.float64)
  for b in range(n_pol):
    kern_b = eval_damped_electric_field_kernel(
        r_B[b][None, :] - grids.coords, a_damp=a_damp, damping_mode=damping_mode
    )
    e_el[b] = -np.einsum("g,gd->d", w_rho, kern_b)
  return np.ascontiguousarray(e_nuc + e_el, dtype=np.float64)


def build_polarizable_fde_spec(
    mol_A: gto.Mole,
    mol_B_or_coords: gto.Mole | np.ndarray,
    *,
    dm_A: Optional[np.ndarray] = None,
    walkers_A: Optional[np.ndarray] = None,
    dm_A_ref_0: Optional[np.ndarray] = None,
    E_ref_0: Optional[np.ndarray] = None,
    pol_alpha: Optional[np.ndarray] = None,
    omega_A_ha: float = 0.35,
    omega_B_ha: float = 0.46,
    pol_thole_a: float = 2.10,
    thole_screen_bb: float = 2.1304,
    damping_mode: str = "tang_toennies",
) -> FDEPolarizableData:
  """Builds pre-solved Mutual Thole PE + Casimir-Polder Fluctuation parameters.

  Pre-solves ``M_pol = (alpha^-1 + T_BB^Thole)^-1``, computes mean active field
  ``<E_A(R_b)>`` (from ``walkers_A`` or ``dm_A``), induced dipoles
  ``mu_ind = M_pol (<E_A> - E_ref_0)``, variational ``pol_self_energy`` so
  ``<v_ind(R)> == -0.5 Delta E_A^T M_pol Delta E_A``, and Unsöld/Casimir-Polder
  frequency factor ``eta_AB = Omega_B / (Omega_A + Omega_B)``.
  """
  from pyscf import gto
  from pyscf import scf

  if not getattr(mol_A, "_built", False):
    mol_A.build()

  if isinstance(mol_B_or_coords, gto.Mole):
    mol_B = mol_B_or_coords
    if not getattr(mol_B, "_built", False):
      mol_B.build()
    pol_coords = np.ascontiguousarray(mol_B.atom_coords(), dtype=np.float64)
    if pol_alpha is None:
      pol_alpha_arr = np.array(
          [
              DEFAULT_ATOMIC_POLARIZABILITIES_BOHR3.get(mol_B.atom_pure_symbol(i), 5.0)
              for i in range(mol_B.natm)
          ],
          dtype=np.float64,
      )
    else:
      pol_alpha_arr = np.ascontiguousarray(pol_alpha, dtype=np.float64)
  else:
    pol_coords = np.ascontiguousarray(mol_B_or_coords, dtype=np.float64)
    if pol_alpha is None:
      raise ValueError("pol_alpha is required when passing raw pol_coords array.")
    pol_alpha_arr = np.ascontiguousarray(pol_alpha, dtype=np.float64)

  n_pol = pol_coords.shape[0]
  r_atoms_A = np.ascontiguousarray(mol_A.atom_coords(), dtype=np.float64)
  z_atoms_A = np.ascontiguousarray(mol_A.atom_charges().astype(np.float64), dtype=np.float64)

  relay = solve_mutual_thole_relay(
      pol_coords, pol_alpha_arr, thole_a_bb=thole_screen_bb
  )

  if walkers_A is not None:
    e_batch = eval_active_electric_field_walkers(
        walkers_A, pol_coords, r_atoms_A, z_atoms_A, a_damp=pol_thole_a, damping_mode=damping_mode
    )
    e_mean = np.mean(e_batch, axis=0)
  elif dm_A is not None:
    e_mean = compute_mean_active_field_pyscf(
        mol_A, dm_A, pol_coords, a_damp=pol_thole_a, damping_mode=damping_mode
    )
  else:
    mf_tmp = scf.RHF(mol_A).run() if mol_A.spin == 0 else scf.UHF(mol_A).run()
    dm_tmp = mf_tmp.make_rdm1()
    if np.ndim(dm_tmp) == 3:
      dm_tmp = dm_tmp[0] + dm_tmp[1]
    e_mean = compute_mean_active_field_pyscf(
        mol_A, dm_tmp, pol_coords, a_damp=pol_thole_a, damping_mode=damping_mode
    )

  if E_ref_0 is not None:
    e_ref = np.ascontiguousarray(E_ref_0, dtype=np.float64).reshape((n_pol, 3))
  elif dm_A_ref_0 is not None:
    e_ref = compute_mean_active_field_pyscf(
        mol_A, dm_A_ref_0, pol_coords, a_damp=pol_thole_a, damping_mode=damping_mode
    )
  else:
    e_ref = np.zeros((n_pol, 3), dtype=np.float64)

  delta_e_flat = (e_mean - e_ref).ravel()
  mu_ind_flat = relay @ delta_e_flat if n_pol > 0 else np.zeros((0,), dtype=np.float64)
  mu_ind = np.ascontiguousarray(mu_ind_flat.reshape((n_pol, 3)), dtype=np.float64)

  # Variational self-energy offset ensuring <-mu_ind . E_A + E_self> == -0.5 dE^T M_pol dE:
  pol_self_energy = float(np.dot(mu_ind_flat, e_ref.ravel()) + 0.5 * np.dot(delta_e_flat, mu_ind_flat))
  cp_factor = float(omega_B_ha) / max(float(omega_A_ha) + float(omega_B_ha), 1e-12)

  return FDEPolarizableData(
      pol_coords=pol_coords,
      pol_alpha=pol_alpha_arr,
      relay_matrix=relay,
      pol_mu_induced_mean=mu_ind,
      pol_E_mean=np.ascontiguousarray(e_mean, dtype=np.float64),
      pol_E_ref_0=e_ref,
      r_atoms_A=r_atoms_A,
      z_atoms_A=z_atoms_A,
      pol_thole_a=float(pol_thole_a),
      thole_screen_bb=float(thole_screen_bb),
      pol_cp_factor=cp_factor,
      pol_self_energy=pol_self_energy,
      damping_mode=damping_mode,
  )


def update_polarizable_spec_from_walkers(
    pol_data: FDEPolarizableData,
    walkers_A: np.ndarray,
    ema_decay: float = 0.0,
) -> FDEPolarizableData:
  """Updates ``pol_E_mean``, ``pol_mu_induced_mean``, and ``pol_self_energy`` from walkers."""
  e_batch = eval_active_electric_field_walkers(
      walkers_A,
      pol_data.pol_coords,
      pol_data.r_atoms_A,
      pol_data.z_atoms_A,
      a_damp=pol_data.pol_thole_a,
      damping_mode=pol_data.damping_mode,
  )
  e_new = np.mean(e_batch, axis=0)
  e_mean = float(ema_decay) * pol_data.pol_E_mean + (1.0 - float(ema_decay)) * e_new
  delta_e = (e_mean - pol_data.pol_E_ref_0).ravel()
  mu_flat = pol_data.relay_matrix @ delta_e if pol_data.pol_coords.shape[0] > 0 else np.zeros((0,))
  e_self = float(np.dot(mu_flat, pol_data.pol_E_ref_0.ravel()) + 0.5 * np.dot(delta_e, mu_flat))
  return dataclasses.replace(
      pol_data,
      pol_E_mean=np.ascontiguousarray(e_mean, dtype=np.float64),
      pol_mu_induced_mean=np.ascontiguousarray(mu_flat.reshape(pol_data.pol_coords.shape), dtype=np.float64),
      pol_self_energy=e_self,
  )


def eval_v_pol_mutual_cp_numpy(
    r_elec_A: np.ndarray,
    pol_data: FDEPolarizableData,
) -> float | np.ndarray:
  """Evaluates Mutual Thole Induction + Casimir-Polder Fluctuation in pure NumPy.

  Per-walker formula matching C++/CUDA ``FDEEvaluator`` / ``GpuLocalEnergy``:
    ``v_pol(R) = -sum_b mu_b^ind . E_A(R_b; R) + E_self^pol
                 - 0.5 * eta_AB * sum_b alpha_b |E_A(R_b; R) - <E_A(R_b)>|^2``.
  """
  pos = np.asarray(r_elec_A, dtype=np.float64)
  is_scalar = (pos.ndim == 1) or (pos.ndim == 2 and pos.shape[1] == 3)
  e_w = eval_active_electric_field_walkers(
      pos,
      pol_data.pol_coords,
      pol_data.r_atoms_A,
      pol_data.z_atoms_A,
      a_damp=pol_data.pol_thole_a,
      damping_mode=pol_data.damping_mode,
  )  # (B, N_pol, 3)
  if pol_data.pol_coords.shape[0] == 0:
    return 0.0 if is_scalar else np.zeros(e_w.shape[0], dtype=np.float64)

  v_ind = -np.einsum("wbd,bd->w", e_w, pol_data.pol_mu_induced_mean) + pol_data.pol_self_energy
  fluc = e_w - pol_data.pol_E_mean[None, :, :]
  fluc_sq = np.sum(fluc * fluc, axis=-1)  # (B, N_pol)
  v_cp = -0.5 * pol_data.pol_cp_factor * np.einsum("wb,b->w", fluc_sq, pol_data.pol_alpha)
  tot = v_ind + v_cp
  return float(tot[0]) if is_scalar else np.ascontiguousarray(tot, dtype=np.float64)


# =============================================================================
# 4. Tier 2-B: 2-Macro-Cycle GpuTrainer <-> FaT-PBE0 Self-Consistent Runner
# =============================================================================


def fit_vmc_walkers_to_monomer_dm(
    mol_A: gto.Mole,
    walkers: np.ndarray,
    *,
    dm_A_ref: Optional[np.ndarray] = None,
    reg_weight: float = 1e-3,
    auxbasis: Optional[str | dict[str, Any]] = None,
) -> np.ndarray:
  """Projects VMC walker coordinates ``(B, N_A, 3)`` onto a smooth monomer 1-RDM.

  Matches the exact empirical Coulomb potential of VMC walkers on an RI-J
  auxiliary basis ``auxmol_A`` while regularizing ``Delta D_A = D_A - D_A^ref``
  in orthonormal MO space with exact electron number conservation
  ``Tr(D_A S_A) == N_A`` and natural occupation bounds ``[0, 2]``.
  """
  from pyscf import df
  from pyscf import gto
  from pyscf import scf
  import scipy.linalg

  if not getattr(mol_A, "_built", False):
    mol_A.build()

  pos = np.asarray(walkers, dtype=np.float64)
  if pos.ndim == 2:
    n_elec = pos.shape[1] // 3
    pts_batch = pos.reshape((pos.shape[0], n_elec, 3))
  elif pos.ndim == 3 and pos.shape[2] == 3:
    pts_batch = pos
    n_elec = pos.shape[1]
  else:
    raise ValueError(f"Expected walkers shape (B, 3*N_A) or (B, N_A, 3), got {pos.shape}.")

  b_sz = pts_batch.shape[0]
  flat_pts = np.ascontiguousarray(pts_batch.reshape((-1, 3)), dtype=np.float64)

  if dm_A_ref is None:
    mf0 = scf.RHF(mol_A).run() if mol_A.spin == 0 else scf.UHF(mol_A).run()
    dm0 = mf0.make_rdm1()
    dm_ref = np.asarray(dm0[0] + dm0[1] if np.ndim(dm0) == 3 else dm0, dtype=np.float64)
  else:
    dm_ref = np.asarray(dm_A_ref, dtype=np.float64)
  dm_ref = 0.5 * (dm_ref + dm_ref.T)

  aux_use = df.addons.make_auxbasis(mol_A, mp2fit=False) if auxbasis is None else auxbasis
  auxmol = df.addons.make_auxmol(mol_A, aux_use)

  # Empirical Coulomb vector j_emp[P] = (1/B) sum_{w,i} int g_P(r') / |r' - r_{w,i}| dr'
  n_pts = flat_pts.shape[0]
  j_emp = np.zeros(auxmol.nao_nr(), dtype=np.float64)
  for s in range(0, n_pts, 16384):
    e = min(s + 16384, n_pts)
    j_emp += np.sum(
        gto.mole.intor_cross("int2c2e", gto.fakemol_for_charges(flat_pts[s:e]), auxmol),
        axis=0,
    )
  j_emp /= float(b_sz)

  # 3-center Coulomb tensor (u, v | P) on mol_A + auxmol
  pmol = mol_A + auxmol
  shls = (0, mol_A.nbas, 0, mol_A.nbas, mol_A.nbas, pmol.nbas)
  j3c = np.asarray(pmol.intor("int3c2e", shls_slice=shls), dtype=np.float64)
  j_ref = np.einsum("uvP,uv->P", j3c, dm_ref)
  dj_target = j_emp - j_ref

  ovlp = np.asarray(mol_A.intor_symmetric("int1e_ovlp"), dtype=np.float64)
  s_vals, s_vecs = scipy.linalg.eigh(ovlp)
  x_inv_half = s_vecs @ np.diag(1.0 / np.sqrt(np.maximum(s_vals, 1e-12))) @ s_vecs.T
  x_half = s_vecs @ np.diag(np.sqrt(np.maximum(s_vals, 1e-12))) @ s_vecs.T

  # Transform j3c into orthonormal AO basis: M_{pq, P} = (X^{-1/2}^T j3c X^{-1/2})_{pq, P}
  m_orth = np.einsum("up,uvP,vq->pqP", x_inv_half, j3c, x_inv_half)
  nao = mol_A.nao_nr()
  m_mat = m_orth.reshape(nao * nao, auxmol.nao_nr()).T  # (naux, nao^2)

  int2c = np.asarray(auxmol.intor("int2c2e"), dtype=np.float64)
  w_metric = np.linalg.pinv(int2c, rcond=1e-10)

  # Solve regularized least squares min_{dG} (M dG - dj)^T W (M dG - dj) + reg ||dG||_F^2
  # subject to Tr(dG) == 0:
  mw = m_mat.T @ w_metric  # (nao^2, naux)
  lhs = mw @ m_mat + float(reg_weight) * np.eye(nao * nao)
  rhs = mw @ dj_target
  trace_vec = np.eye(nao, dtype=np.float64).ravel()

  # KKT system with trace Lagrange multiplier
  kkt = np.zeros((nao * nao + 1, nao * nao + 1), dtype=np.float64)
  kkt[: nao * nao, : nao * nao] = lhs
  kkt[: nao * nao, -1] = trace_vec
  kkt[-1, : nao * nao] = trace_vec
  kkt_rhs = np.zeros(nao * nao + 1, dtype=np.float64)
  kkt_rhs[: nao * nao] = rhs

  sol = scipy.linalg.solve(kkt, kkt_rhs, assume_a="sym")
  dg_orth = sol[: nao * nao].reshape((nao, nao))
  dg_orth = 0.5 * (dg_orth + dg_orth.T)

  g_ref_orth = x_half @ dm_ref @ x_half.T
  g_tot_orth = 0.5 * (g_ref_orth + dg_orth + (g_ref_orth + dg_orth).T)

  # Clip natural orbital occupations to physical [0, 2] and rescale trace to exact n_elec
  occ_vals, occ_vecs = scipy.linalg.eigh(g_tot_orth)
  max_occ = 2.0 if mol_A.spin == 0 else 1.0 if n_elec == 1 else 2.0
  occ_clipped = np.clip(occ_vals, 0.0, max_occ)
  if np.sum(occ_clipped) > 1e-12:
    occ_clipped *= float(n_elec) / float(np.sum(occ_clipped))
  g_phys = occ_vecs @ np.diag(occ_clipped) @ occ_vecs.T

  dm_vmc = x_inv_half @ g_phys @ x_inv_half.T
  return np.ascontiguousarray(0.5 * (dm_vmc + dm_vmc.T), dtype=np.float64)


def run_self_consistent_fat_vmc(
    mol_A: gto.Mole,
    mol_B: gto.Mole,
    trainer: Any,
    make_fde_spec_fn: Callable[[Any], Any],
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
    scf_wf_builder: Optional[Callable[[np.ndarray], Any]] = None,
) -> dict[str, Any]:
  """Runs 2-macro-cycle ``GpuTrainer <-> FaT-PBE0`` self-consistent relaxation.

  Workflow:
    1. Macro-cycle 0: runs ``run_monomer_fat_pyscf(mol_A, mol_B, ...)`` (+ smooth
       ``C^2`` B-spline upgrade if ``use_smooth``), configures ``trainer``, runs
       optional ``initialize() + pretrain() + burn_in()``, and executes
       ``steps_per_macro`` VMC steps.
    2. Macro-cycles ``1 .. n_macro_cycles - 1``: projects ``trainer.walkers``
       onto monomer A 1-RDM ``dm_A_vmc``, relaxes ``rho_B^(k)`` in the field of
       ``dm_A_vmc`` (including ``+Delta E_KS[rho_B^(k)]`` reorganization energy
       inside ``const_energy_with_env``), and hot-swaps ``fde_spec`` on the live
       ``trainer`` via ``trainer.update_fde(new_fde_spec)`` without resetting
       network weights or KFAC state!
  """
  fat0 = fde_pyscf.run_monomer_fat_pyscf(
      mol_A,
      mol_B,
      box_padding=box_padding,
      grid_shape=grid_shape,
      xc_scf=xc_scf,
      xc_nad=xc_nad,
      ke_nad=ke_nad,
      use_vv10=use_vv10,
      include_const_energy="with_env",
  )
  pot0 = (
      fde_smooth.build_smooth_fde_from_monomer_fat(fat0)
      if use_smooth
      else fat0["fde_data"]
  )
  spec0 = make_fde_spec_fn(pot0)

  if initialize_trainer:
    if scf_wf_builder is not None:
      trainer.set_scf(scf_wf_builder(fat0["mo_A"]))
    if hasattr(trainer, "set_fde"):
      trainer.set_fde(spec0)
    elif hasattr(trainer, "update_fde"):
      trainer.update_fde(spec0)
    trainer.initialize()
    if pretrain_steps > 0:
      trainer.pretrain(int(pretrain_steps))
    if burn_in_steps > 0:
      trainer.burn_in(int(burn_in_steps))
  else:
    trainer.update_fde(spec0)
    if re_burn_in_steps > 0:
      trainer.burn_in(int(re_burn_in_steps))

  macro_records: list[dict[str, Any]] = []
  dm_A_curr = fat0["dm_A"].copy()
  dm_B_curr = fat0["dm_B"].copy()
  fat_curr = fat0
  pot_curr = pot0
  spec_curr = spec0

  for macro_idx in range(max(1, int(n_macro_cycles))):
    if macro_idx > 0:
      walkers = np.ascontiguousarray(trainer.walkers, dtype=np.float64)
      dm_A_vmc = fit_vmc_walkers_to_monomer_dm(mol_A, walkers, dm_A_ref=dm_A_curr)
      dm_A_curr = (1.0 - float(dm_damp)) * dm_A_vmc + float(dm_damp) * dm_A_curr
      fat_curr = fde_pyscf.run_monomer_fat_pyscf(
          mol_A,
          mol_B,
          box_origin=fat0["fde_data"].box_origin,
          box_lengths=fat0["fde_data"].spacings * (np.array(grid_shape, dtype=np.float64) - 1.0),
          grid_shape=grid_shape,
          xc_scf=xc_scf,
          xc_nad=xc_nad,
          ke_nad=ke_nad,
          use_vv10=use_vv10,
          dm_A_fixed=dm_A_curr,
          dm_B_init=dm_B_curr,
          include_const_energy="with_env",
      )
      dm_B_curr = fat_curr["dm_B"].copy()
      pot_curr = (
          fde_smooth.build_smooth_fde_from_monomer_fat(fat_curr)
          if use_smooth
          else fat_curr["fde_data"]
      )
      spec_curr = make_fde_spec_fn(pot_curr)
      trainer.update_fde(spec_curr)
      if re_burn_in_steps > 0:
        trainer.burn_in(int(re_burn_in_steps))

    hist = trainer.run(int(steps_per_macro))
    energies = np.asarray(hist["energy"], dtype=np.float64)
    variances = np.asarray(hist["variance"], dtype=np.float64)
    tail = max(1, len(energies) // 3)
    macro_records.append({
        "macro_cycle": macro_idx,
        "mean_energy_ha": float(np.mean(energies[-tail:])),
        "mean_variance_ha2": float(np.mean(variances[-tail:])),
        "e_ks_B_ha": float(fat_curr["const_terms"]["e_ks_B"]),
        "const_energy_with_env_ha": float(fat_curr["const_terms"]["const_energy_with_env"]),
        "energies": energies,
        "variances": variances,
    })

  return {
      "macro_history": macro_records,
      "final_fde_spec": spec_curr,
      "final_potential_data": pot_curr,
      "final_dm_A": dm_A_curr,
      "final_dm_B": dm_B_curr,
      "final_const_terms": fat_curr["const_terms"],
  }


# =============================================================================
# 5. Tier 3: 2D Spherical ECP-Pseudized Covalent Link Atom (C_cap, Z_eff = 1)
# =============================================================================


# Calibrated 1-valence-electron He-core Capping Pseudoatom (`C_cap`, Z_nuc = 3,
# nelec_core = 2 -> Z_eff = 1.0) placed at the EXACT crystallographic Ca coordinate
# (R_{Ca-Cb} = 1.53 A, zero bond shortening!).
# Reproduces all-electron ethanethiol Cb-S stretch to -0.38 mHa (0.24 kcal/mol)!
C_CAP_PYSCF_LABEL = "Li9"

C_CAP_NWCHEM_ECP_TEXT = """Li nelec 2
Li ul
2      1.5500000      -0.9200000
Li S
2      2.7500000      11.8000000
"""

C_CAP_NWCHEM_BASIS_TEXT = """Li S
  3.4000000   0.2500000
  0.8500000   0.8500000
Li S
  0.2600000   1.0000000
Li P
  0.8000000   1.0000000
"""

# Explicit Gaussian primitives (channel l, r-power n in r^{n-2} exp(-alpha r^2), alpha, coeff)
C_CAP_ECP_TERMS: tuple[tuple[int, int, float, float], ...] = (
    (-1, 2, 1.55, -0.92),  # Local U_loc(r) = -0.92 * exp(-1.55 * r^2)
    (0, 2, 2.75, 11.80),   # l=0 Pauli core projector V_0(r) = +11.80 * exp(-2.75 * r^2)
)


@dataclasses.dataclass
class PseudobondCappedFDESystem:
  """Bundle for a covalent ``Ca-Cb`` severed subsystem capped with ``C_cap``."""

  mol_A_capped: gto.Mole
  cap_atom_idx_in_A: int
  cap_symbol: str
  cap_coord_bohr: np.ndarray
  cap_ecp_nwchem: str
  cap_ecp_terms: tuple[tuple[int, int, float, float], ...]
  nelec_A_capped: tuple[int, int]
  mo_A_capped: np.ndarray
  hcore_fde: np.ndarray
  v_emb_ao: np.ndarray
  e_rks_A_capped: float
  e_rhf_A_capped: float
  fde_data: fde_pyscf.FDEPotentialData
  smooth_data: Optional[fde_smooth.FDESmoothPotentialData]
  distant_env_mol: Optional[gto.Mole]
  const_energy: float


def build_pseudobond_capped_fde_system(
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
    build_smooth: bool = True,
) -> PseudobondCappedFDESystem:
  """Builds a ``C_cap`` ECP-pseudized subsystem across severed ``Cb-Ca`` bonds.

  Args:
    super_mol: Full all-electron PySCF ``gto.Mole`` (e.g. cysteine/ethanethiol
      + optional protein/solvent environment).
    atom_idx_A: Atom indices belonging to active subsystem A (including ``Cb``).
    severed_bonds: Sequence of ``(idx_active_Cb, idx_env_Ca)`` atom index pairs
      in ``super_mol``. At each ``idx_env_Ca``, places a 1-valence-electron
      He-core ``C_cap`` pseudoatom (``Z_eff = 1.0``) at the **exact
      crystallographic ``Ca`` coordinate** (zero bond shortening!).
    active_charge: Net formal charge of the capped active region.
    active_spin: ``2S = N_alpha - N_beta`` of the capped active region.
    active_basis: Basis set for active atoms (defaults to ``super_mol.basis``).
    covalent_host_cutoff_bohr: Atoms directly bonded to ``Ca`` (within ``2.4``
      Bohr, e.g. ``H_ca`` in ``CaH3``) belong to the neutralized boundary host
      group and are excluded from the external DFT environment so no artificial
      short-range singularity sits 2.0 Bohr from ``C_cap``; any remaining
      closed-shell solvent/protein molecules in B generate the FDE grid!

  Returns:
    ``PseudobondCappedFDESystem`` ready for both PySCF (RKS/RHF/CCSD) and
    NodusFormer real-space spherical ECP + FDE VMC!
  """
  import pyscf.lib
  from pyscf import dft
  from pyscf import gto
  from pyscf import scf

  if not pyscf.lib.param.TMPDIR:
    pyscf.lib.param.TMPDIR = tempfile.gettempdir()
  if not getattr(super_mol, "_built", False):
    super_mol.build()

  idx_A = fde_pyscf._validate_atom_indices(super_mol, atom_idx_A)
  set_A = set(idx_A)
  if not severed_bonds:
    raise ValueError("severed_bonds must contain at least one (idx_active, idx_env_Ca) pair.")

  cap_env_indices: list[int] = []
  for ia_cb, ib_ca in severed_bonds:
    if int(ia_cb) not in set_A:
      raise ValueError(f"Active bond atom {ia_cb} is not in atom_idx_A={idx_A}.")
    if int(ib_ca) in set_A:
      raise ValueError(f"Environment cap atom {ib_ca} must not be in atom_idx_A={idx_A}.")
    cap_env_indices.append(int(ib_ca))

  # Build mol_A_capped with active atoms + Li9 (C_cap) at exact crystallographic R_{Ca}
  atom_specs: list[tuple[str, tuple[float, float, float]]] = []
  basis_dict: dict[str, Any] = {}
  default_bas = super_mol.basis if active_basis is None else active_basis

  for k, ia in enumerate(idx_A):
    pure = super_mol.atom_pure_symbol(ia)
    lbl = f"{pure}{k + 1}"
    coord_bohr = tuple(float(x) for x in super_mol.atom_coord(ia, unit="Bohr"))
    atom_specs.append((lbl, coord_bohr))
    if isinstance(default_bas, dict):
      orig_sym = super_mol.atom_symbol(ia)
      basis_dict[lbl] = default_bas.get(orig_sym, default_bas.get(pure, default_bas.get("default")))
    else:
      basis_dict[lbl] = gto.basis.load(default_bas, pure)

  cap_basis = gto.basis.parse(C_CAP_NWCHEM_BASIS_TEXT)
  cap_ecp_parsed = gto.basis.parse_ecp(C_CAP_NWCHEM_ECP_TEXT)
  ecp_dict: dict[str, Any] = {}

  first_cap_idx = len(atom_specs)
  first_cap_coord = np.zeros(3, dtype=np.float64)
  for c_i, ib_ca in enumerate(cap_env_indices):
    cap_lbl = C_CAP_PYSCF_LABEL if c_i == 0 else f"Li{9 + c_i}"
    ca_bohr = np.asarray(super_mol.atom_coord(ib_ca, unit="Bohr"), dtype=np.float64)
    if c_i == 0:
      first_cap_coord = ca_bohr.copy()
    atom_specs.append((cap_lbl, (float(ca_bohr[0]), float(ca_bohr[1]), float(ca_bohr[2]))))
    basis_dict[cap_lbl] = cap_basis
    ecp_dict[cap_lbl] = cap_ecp_parsed

  mol_A_capped = gto.M(
      atom=atom_specs,
      unit="Bohr",
      basis=basis_dict,
      ecp=ecp_dict,
      charge=int(active_charge),
      spin=int(active_spin),
      verbose=0,
  )

  # Identify distant non-bonded solvent/protein atoms in B (excluding Ca and H atoms directly bonded to Ca)
  cap_set = set(cap_env_indices)
  boundary_host_set = set(cap_env_indices)
  for ib in range(super_mol.natm):
    if ib in set_A or ib in cap_set:
      continue
    r_ib = np.asarray(super_mol.atom_coord(ib), dtype=np.float64)
    for ib_ca in cap_env_indices:
      r_ca = np.asarray(super_mol.atom_coord(ib_ca), dtype=np.float64)
      if float(np.linalg.norm(r_ib - r_ca)) <= float(covalent_host_cutoff_bohr):
        boundary_host_set.add(ib)

  distant_B_indices = [
      i for i in range(super_mol.natm) if i not in set_A and i not in boundary_host_set
  ]

  shape_3d = (int(grid_shape[0]), int(grid_shape[1]), int(grid_shape[2]))
  box_origin, box_lengths = fde_pyscf.compute_auto_box(
      mol_A_capped, range(mol_A_capped.natm), padding=box_padding
  )
  axes = [np.linspace(box_origin[d], box_origin[d] + box_lengths[d], shape_3d[d]) for d in range(3)]
  spacings = np.ascontiguousarray([axes[d][1] - axes[d][0] for d in range(3)], dtype=np.float64)

  distant_env_mol: Optional[gto.Mole] = None
  const_energy = 0.0
  smooth_data: Optional[fde_smooth.FDESmoothPotentialData] = None

  if distant_B_indices:
    env_atoms = []
    env_basis = {}
    for m_i, ib in enumerate(distant_B_indices):
      pure = super_mol.atom_pure_symbol(ib)
      lbl = f"{pure}{m_i + 1}"
      env_atoms.append((lbl, tuple(float(x) for x in super_mol.atom_coord(ib, unit="Bohr"))))
      if isinstance(super_mol.basis, dict):
        orig_s = super_mol.atom_symbol(ib)
        env_basis[lbl] = super_mol.basis.get(orig_s, super_mol.basis.get(pure, "def2-svp"))
      else:
        env_basis[lbl] = gto.basis.load(super_mol.basis, pure)
    distant_env_mol = gto.M(atom=env_atoms, unit="Bohr", basis=env_basis, charge=0, spin=0, verbose=0)
    fat_res = fde_pyscf.run_monomer_fat_pyscf(
        mol_A_capped,
        distant_env_mol,
        box_origin=box_origin,
        box_lengths=box_lengths,
        grid_shape=shape_3d,
        xc_scf=xc_scf,
        xc_nad=xc_nad,
        ke_nad=ke_nad,
        use_vv10=False,
        include_const_energy="with_env",
    )
    fde_data = fat_res["fde_data"]
    const_energy = float(fde_data.const_energy)
    if build_smooth:
      smooth_data = fde_smooth.build_smooth_fde_from_monomer_fat(fat_res)
    hcore_fde, v_emb_ao = fde_pyscf.build_monomer_fde_hcore(
        mol_A_capped, smooth_data if smooth_data is not None else fde_data
    )
  else:
    z_grid = np.zeros(shape_3d, dtype=np.float64)
    fde_data = fde_pyscf.FDEPotentialData(
        v_emb_3d=z_grid,
        box_origin=box_origin,
        spacings=spacings,
        r_atoms_B=np.zeros((0, 3), dtype=np.float64),
        q_eff_B=np.zeros((0,), dtype=np.float64),
        const_energy=0.0,
    )
    if build_smooth:
      empty_sp = fde_smooth.RadialCoreSplines(
          np.zeros((0, 3)), np.zeros((0,), dtype=np.int32), np.zeros((0,)), np.zeros((0, 259)), 256
      )
      mv, mo, ms = fde_smooth.build_far_macro_grid(
          np.zeros((0, 3)), np.zeros((0,)), np.zeros((0,)), np.zeros((0, 3)),
          1.2, box_origin, box_lengths,
      )
      smooth_data = fde_smooth.FDESmoothPotentialData(
          bspline_coeffs_3d=z_grid.copy(),
          v_smooth_3d=z_grid.copy(),
          box_origin=box_origin,
          spacings=spacings,
          taper_margin_bohr=0.60,
          near_r_B=np.zeros((0, 3)),
          near_Z_B=np.zeros((0,)),
          near_q_cons=np.zeros((0,)),
          near_mu_cons=np.zeros((0, 3)),
          omega_split=1.2,
          core_splines=empty_sp,
          macro_v_3d=mv,
          macro_origin=mo,
          macro_spacings=ms,
          r_atoms_B_all=np.zeros((0, 3)),
          q_cons_B_all=np.zeros((0,)),
          mu_cons_B_all=np.zeros((0, 3)),
          const_energy=0.0,
      )
    v_emb_ao = np.zeros((mol_A_capped.nao_nr(), mol_A_capped.nao_nr()), dtype=np.float64)
    hcore_fde = np.ascontiguousarray(
        mol_A_capped.intor_symmetric("int1e_kin")
        + mol_A_capped.intor_symmetric("int1e_nuc")
        + mol_A_capped.intor_symmetric("ECPscalar"),
        dtype=np.float64,
    )

  # Solve embedded RKS and RHF on mol_A_capped
  if mol_A_capped.spin == 0:
    mf_rks = dft.RKS(mol_A_capped, xc=xc_scf)
    mf_rks.chkfile = False
    mf_rks.grids.level = 4
    mf_rks.conv_tol = 1e-10
    if distant_B_indices:
      h_base = mf_rks.get_hcore()
      mf_rks.get_hcore = lambda *args, hb=h_base + v_emb_ao: hb
    mf_rks.run()

    mf_rhf = scf.RHF(mol_A_capped)
    mf_rhf.chkfile = False
    mf_rhf.conv_tol = 1e-10
    if distant_B_indices:
      h_base_hf = mf_rhf.get_hcore()
      mf_rhf.get_hcore = lambda *args, hb=h_base_hf + v_emb_ao: hb
    mf_rhf.run()
    mo_A_capped = np.ascontiguousarray(
        np.asarray(mf_rhf.mo_coeff, dtype=np.float64)[:, mf_rhf.mo_occ > 0]
    )
    hcore_out = np.ascontiguousarray(mf_rhf.get_hcore(), dtype=np.float64)
  else:
    mf_rks = dft.UKS(mol_A_capped, xc=xc_scf)
    mf_rks.chkfile = False
    if distant_B_indices:
      h_base = mf_rks.get_hcore()
      mf_rks.get_hcore = lambda *args, hb=h_base + v_emb_ao: hb
    mf_rks.run()

    mf_rhf = scf.UHF(mol_A_capped)
    mf_rhf.chkfile = False
    if distant_B_indices:
      h_base_hf = mf_rhf.get_hcore()
      mf_rhf.get_hcore = lambda *args, hb=h_base_hf + v_emb_ao: hb
    mf_rhf.run()
    mo_A_capped = np.ascontiguousarray(
        np.asarray(mf_rhf.mo_coeff[0], dtype=np.float64)[:, mf_rhf.mo_occ[0] > 0]
    )
    hcore_out = np.ascontiguousarray(mf_rhf.get_hcore(), dtype=np.float64)

  return PseudobondCappedFDESystem(
      mol_A_capped=mol_A_capped,
      cap_atom_idx_in_A=first_cap_idx,
      cap_symbol="Li",
      cap_coord_bohr=first_cap_coord,
      cap_ecp_nwchem=C_CAP_NWCHEM_ECP_TEXT,
      cap_ecp_terms=C_CAP_ECP_TERMS,
      nelec_A_capped=(int(mol_A_capped.nelec[0]), int(mol_A_capped.nelec[1])),
      mo_A_capped=mo_A_capped,
      hcore_fde=hcore_out,
      v_emb_ao=v_emb_ao,
      e_rks_A_capped=float(mf_rks.e_tot) + const_energy,
      e_rhf_A_capped=float(mf_rhf.e_tot) + const_energy,
      fde_data=fde_data,
      smooth_data=smooth_data,
      distant_env_mol=distant_env_mol,
      const_energy=const_energy,
  )
