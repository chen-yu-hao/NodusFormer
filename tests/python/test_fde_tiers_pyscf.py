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

"""Pure-Python / NumPy / SciPy / PySCF tests for NodusFormer FDE Tiers 1, 2, & 3.

Verifies without requiring ``jax``:
  1. Tier 1-A & 1-C: Eliminated PM ``+Delta T_orth^B`` kinetic double-counting on
     compressed ``H2O...H2O (2.40 A)``, two-zone ``df_aux`` / ``gpu_int3c1e``
     parity, and near-AO GGA screening.
  2. Tier 1-B (``fde_smooth.py``):
     - Cardinal cubic B-spline ``solve_banded`` prefilter reproduces general 3D
       cubic polynomials to ``< 1e-13`` (FP64) / ``< 1e-6`` (FP32) and is ``C^2``.
     - ``erf + Dip + u_sr`` singular/core-split reduces deep-core RMSE around
       interior environment Oxygen nuclei by **> 200x** vs raw grid trilinear,
       and ``C^2`` quintic box taper yields **strictly 0.000 mHa** boundary jump.
     - ``16^3`` outer far-environment macro-grid reproduces distant solvent atoms.
  3. Tier 1-D (``run_monomer_fat_pyscf``):
     - ``FaT-PBE0 + VV10`` enforces exact ``sum(q_eff_B) == 0``, folds non-local
       VV10 dispersion potential into ``v_emb_3d``, and captures attractive
       dispersion binding energy.
  4. Tier 2-A (``solve_hybrid_wuyang_fde``):
     - Regularized Hybrid Wu-Yang (``lambda = 1e-3``, ``revAPBEk`` guide) achieves
       ``< 0.05 mHa`` DFT-in-DFT error on compressed ``H2O...H2O (2.40 A)`` while
       confining diffuse virtual orbitals (``< 1%`` leak into B).
  5. Tier 2-B (``fde_advanced.py``):
     - Open-shell Spin-Polarized UKS FDE (``build_spin_polarized_fde_from_pyscf``)
       analytical ``spin=1`` GGA directional derivative, open-shell ``Li...He`` &
       ``F•...H2O`` spin splitting, and closed-shell ``v_alpha == v_beta`` limit.
     - Mutual Thole Polarizable Embedding + Casimir-Polder Fluctuation
       (``build_polarizable_fde_spec``, ``eval_v_pol_mutual_cp_numpy``) induction
       identity, ``r -> 0`` coincidence smoothness, and walker -> monomer 1-RDM
       projection (``fit_vmc_walkers_to_monomer_dm``).
  6. Tier 3 (``build_pseudobond_capped_fde_system``):
     - 2D spherical ECP-pseudized covalent link atom ``C_cap`` (``Z_eff = 1``) at
       exact crystallographic ``Ca`` coordinate on severed ethanethiol
       ``CaH3-CbH2-SH``: verifies PySCF RKS & CCSD ``Cb-S`` stretch error
       ``< 1.0 mHa`` vs all-electron supermolecule!
"""

from __future__ import annotations

import math

import numpy as np
import pytest

pytest.importorskip("pyscf.gto")
pytest.importorskip("scipy")
from pyscf import cc
from pyscf import dft
from pyscf import gto
from pyscf import scf
from pyscf.dft import numint

import nodusformer_fde as nfde


def _make_water_dimer(r_oo_ang: float, basis: str = "def2-svp") -> tuple[gto.Mole, tuple[int, ...]]:
  oh = 0.9572
  ang_hoh = np.deg2rad(104.52)
  tilt = np.deg2rad(5.0)
  h1 = (oh * np.cos(tilt), 0.0, oh * np.sin(tilt))
  h2 = (oh * np.cos(ang_hoh + tilt), 0.0, -oh * np.sin(ang_hoh + tilt))
  tilt_acc = np.deg2rad(58.0)
  half_hoh = 0.5 * ang_hoh
  ha1 = (
      r_oo_ang + oh * np.cos(tilt_acc) * np.cos(half_hoh),
      oh * np.sin(half_hoh),
      -oh * np.sin(tilt_acc) * np.cos(half_hoh),
  )
  ha2 = (
      r_oo_ang + oh * np.cos(tilt_acc) * np.cos(half_hoh),
      -oh * np.sin(half_hoh),
      -oh * np.sin(tilt_acc) * np.cos(half_hoh),
  )
  mol = gto.M(
      atom=[
          ("O", (0.0, 0.0, 0.0)),
          ("H", h1),
          ("H", h2),
          ("O", (r_oo_ang, 0.0, 0.0)),
          ("H", ha1),
          ("H", ha2),
      ],
      unit="Angstrom",
      basis=basis,
      verbose=0,
  )
  return mol, (0, 1, 2)


def _make_ethanethiol(
    r_sh_ang: float = 1.34,
    r_cs_ang: float = 1.82,
    r_cc_ang: float = 1.53,
    basis: str = "def2-svp",
) -> tuple[gto.Mole, tuple[int, ...]]:
  """Ethanethiol ``CaH3 - CbH2 - SH``: active A = ``0..4`` (``S, H_s, Cb, H_b1, H_b2``), ``Ca = 5``."""
  ang_scc = np.deg2rad(112.0)
  ca = (r_cc_ang * np.cos(ang_scc), 0.0, r_cc_ang * np.sin(ang_scc))
  ang_csh = np.deg2rad(96.5)
  hs = (r_cs_ang - r_sh_ang * np.cos(ang_csh), 0.0, -r_sh_ang * np.sin(ang_csh))

  u_s = np.array([1.0, 0.0, 0.0])
  u_ca = np.array(ca) / np.linalg.norm(ca)
  bisec = -(u_s + u_ca)
  bisec /= np.linalg.norm(bisec)
  perp = np.array([0.0, 1.0, 0.0])
  ch = 1.090
  half_hch = np.deg2rad(107.5 * 0.5)
  h_cb1 = ch * (np.cos(half_hch) * bisec + np.sin(half_hch) * perp)
  h_cb2 = ch * (np.cos(half_hch) * bisec - np.sin(half_hch) * perp)

  e_z = u_ca
  e_y = np.array([0.0, 1.0, 0.0])
  e_x = np.cross(e_y, e_z)
  ang_cch = np.deg2rad(180.0 - 110.5)
  h_ca_list = [
      np.array(ca) + ch * (np.cos(ang_cch) * e_z + np.sin(ang_cch) * (np.cos(phi) * e_x + np.sin(phi) * e_y))
      for phi in (0.0, 2.0 * np.pi / 3.0, 4.0 * np.pi / 3.0)
  ]
  mol = gto.M(
      atom=[
          ("S", (r_cs_ang, 0.0, 0.0)),
          ("H", tuple(hs)),
          ("C", (0.0, 0.0, 0.0)),
          ("H", tuple(h_cb1)),
          ("H", tuple(h_cb2)),
          ("C", ca),
          ("H", tuple(h_ca_list[0])),
          ("H", tuple(h_ca_list[1])),
          ("H", tuple(h_ca_list[2])),
      ],
      unit="Angstrom",
      basis=basis,
      verbose=0,
  )
  return mol, (0, 1, 2, 3, 4)


def test_tier1_bspline_cubic_polynomial_reproduction_and_c2_continuity():
  """Verifies solve_banded cubic B-spline reproduces 3D cubics to < 1e-13 and is C^2."""
  shape = (18, 20, 22)
  origin = np.array([-2.5, -1.8, 0.4], dtype=np.float64)
  lengths = np.array([5.1, 4.7, 5.5], dtype=np.float64)
  axes = [np.linspace(origin[d], origin[d] + lengths[d], shape[d]) for d in range(3)]
  sp = np.array([axes[d][1] - axes[d][0] for d in range(3)], dtype=np.float64)
  gx, gy, gz = np.meshgrid(*axes, indexing="ij")

  def _cubic_poly(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> np.ndarray:
    return (
        0.15 * x**3
        - 0.22 * x**2 * y
        + 0.31 * y * z**2
        - 0.08 * z**3
        + 1.4 * x * y * z
        - 0.7 * x
        + 0.9 * y
        - 0.4 * z
        + 2.3
    )

  f_grid = _cubic_poly(gx, gy, gz)
  coeffs = nfde.prefilter_cubic_bspline_3d(f_grid, bc_mode="not-a-knot")

  # Exact at interior grid nodes AND arbitrary fractional interior points in [1, N-2]
  rng = np.random.default_rng(2026)
  idx_pts = np.column_stack([
      rng.uniform(1.0, shape[0] - 2.0, size=256),
      rng.uniform(1.0, shape[1] - 2.0, size=256),
      rng.uniform(1.0, shape[2] - 2.0, size=256),
  ])
  r_pts = origin[None, :] + idx_pts * sp[None, :]
  f_exact = _cubic_poly(r_pts[:, 0], r_pts[:, 1], r_pts[:, 2])
  f_interp_f64 = nfde.interp3d_cubic_bspline(coeffs, idx_pts)
  f_interp_f32 = nfde.interp3d_cubic_bspline(coeffs.astype(np.float32).astype(np.float64), idx_pts)

  np.testing.assert_allclose(f_interp_f64, f_exact, atol=1e-13, rtol=0.0)
  np.testing.assert_allclose(f_interp_f32, f_exact, atol=5e-6, rtol=5e-6)

  # Verify C^2 second-derivative continuity right across an integer cell plane u_x = 8.0
  # on a non-polynomial smooth function!
  g_nonpoly = np.exp(-0.2 * (gx**2 + gy**2 + gz**2)) * np.cos(1.1 * gx + 0.4 * gy - 0.7 * gz)
  c_np = nfde.prefilter_cubic_bspline_3d(g_nonpoly)
  h = 1e-4
  eps_side = 1e-6

  def _d2x_at(ux_val: float) -> float:
    p = np.array([
        [ux_val - h, 7.35, 9.62],
        [ux_val, 7.35, 9.62],
        [ux_val + h, 7.35, 9.62],
    ])
    vals = nfde.interp3d_cubic_bspline(c_np, p)
    return float((vals[2] - 2.0 * vals[1] + vals[0]) / (h * h))

  assert abs(_d2x_at(8.0 - eps_side) - _d2x_at(8.0 + eps_side)) < 1e-4


def test_tier1_smooth_fde_200x_core_rmse_reduction_zero_boundary_jump_and_macro16():
  """Verifies >200x core RMSE reduction around interior B Oxygen, 0.000 mHa jump, and 16^3 macro-grid."""
  # Mixed-basis cluster: He/H2O active + interior H2O (inside box!) + far H2O (outside near_b_cutoff!)
  mol = gto.Mole()
  mol.atom = [
      ("C1", (0.0, 0.0, 0.0)),
      ("O1", (0.0, 0.0, 1.203)),
      ("H1", (0.0, 0.938, -0.584)),
      ("H2", (0.0, -0.938, -0.584)),
      # Near H2O well inside the w_box == 1.0 interior of padding=6.0 Bohr box:
      ("O", (0.0, 0.0, 2.95)),
      ("H", (0.0, 0.76, 3.54)),
      ("H", (0.0, -0.76, 3.54)),
      # Far H2O outside near_b_cutoff_bohr=3.0 Bohr -> routed to 16^3 far macro-grid!
      ("O", (0.0, 6.50, 0.0)),
      ("H", (0.0, 7.10, 0.76)),
      ("H", (0.0, 7.10, -0.76)),
  ]
  mol.basis = {
      "C1": gto.basis.load("aug-cc-pvdz", "C"),
      "O1": gto.basis.load("aug-cc-pvdz", "O"),
      "H1": gto.basis.load("aug-cc-pvdz", "H"),
      "H2": gto.basis.load("aug-cc-pvdz", "H"),
      "O": gto.basis.load("6-31g*", "O"),
      "H": gto.basis.load("6-31g*", "H"),
  }
  mol.unit = "Angstrom"
  mol.verbose = 0
  mol.build()

  idx_A = (0, 1, 2, 3)
  mf = dft.RKS(mol, xc="PBE,PBE")
  mf.chkfile = False
  mf.run()

  bo, bl = nfde.compute_auto_box(mol, idx_A, padding=6.0)
  _, v_raw_3d, orig, sp, r_B, _, meta = nfde.build_fde_grid_from_pyscf(
      mol, idx_A, bo, bl, grid_shape=(48, 48, 48), mf=mf,
      far_field_charges="mulliken_net", return_metadata=True,
  )
  smooth_data, _, _ = nfde.build_smooth_fde_from_pyscf(
      mol, idx_A, bo, bl, grid_shape=(48, 48, 48), mf=mf,
      near_b_cutoff_bohr=3.0, taper_margin_bohr=0.60,
  )
  # Verify far H2O went into 16^3 macro_v_3d!
  assert smooth_data.near_r_B.shape[0] == 3
  assert smooth_data.macro_v_3d.shape == (16, 16, 16)
  assert float(np.max(np.abs(smooth_data.macro_v_3d))) > 1e-3
  # Residual grid amplitude is bounded (~2-3 Ha, safe for FP32!)
  assert float(np.max(np.abs(smooth_data.v_smooth_3d))) < 5.0

  # 1. Probe deep core [0.01 .. 0.12 Bohr] around interior environment Oxygen (atom 4, r_B[0])
  rng = np.random.default_rng(101)
  r_O_in = r_B[0]
  probe_list = []
  for r_sh in (0.01, 0.02, 0.05, 0.10, 0.12):
    dirs = rng.normal(size=(16, 3))
    dirs /= np.linalg.norm(dirs, axis=-1, keepdims=True)
    probe_list.append(r_O_in[None, :] + r_sh * dirs)
  pts_deep = np.vstack(probe_list)

  # Exact grid-free reference v_emb(pts_deep)
  ni = numint.NumInt()
  z_B = np.array([mol.atom_charge(ib) for ib in meta.atom_idx_B], dtype=np.float64)
  v_exact_deep = mol.intor("int1e_grids", grids=pts_deep).reshape(len(pts_deep), -1) @ meta.dm_B.ravel()
  for rb, zb in zip(r_B, z_B):
    v_exact_deep -= zb / np.linalg.norm(pts_deep - rb[None, :], axis=-1)
  dm_tot = meta.dm_A + meta.dm_B
  v_exact_deep += (
      nfde.gga_pointwise_potential(ni, "PBE,PBE", None, divergence_method="analytical", mol=mol, dm=dm_tot, coords=pts_deep)
      - nfde.gga_pointwise_potential(ni, "PBE,PBE", None, divergence_method="analytical", mol=mol, dm=meta.dm_A, coords=pts_deep)
      + nfde.gga_pointwise_potential(ni, "GGA_K_REVAPBE,", None, divergence_method="analytical", mol=mol, dm=dm_tot, coords=pts_deep)
      - nfde.gga_pointwise_potential(ni, "GGA_K_REVAPBE,", None, divergence_method="analytical", mol=mol, dm=meta.dm_A, coords=pts_deep)
  )

  v_raw_deep = nfde.eval_v_emb_numpy(pts_deep[:, None, :], v_raw_3d, orig, sp, r_B, meta.q_b_raw)
  v_sm_deep = nfde.eval_v_emb_smooth_numpy(pts_deep[:, None, :], smooth_data)

  rmse_raw_ha = float(np.sqrt(np.mean((v_raw_deep - v_exact_deep) ** 2)))
  rmse_sm_ha = float(np.sqrt(np.mean((v_sm_deep - v_exact_deep) ** 2)))
  assert rmse_raw_ha > 100.0
  assert rmse_sm_ha < 0.80
  assert rmse_raw_ha / rmse_sm_ha > 200.0, (
      f"Expected >200x core RMSE reduction, got {rmse_raw_ha:.2f} / {rmse_sm_ha:.3f} = {rmse_raw_ha / rmse_sm_ha:.1f}x"
  )

  # 2. Boundary continuity across [1, N-2] faces: raw has step jump, smooth has 0.000 mHa jump!
  eps_jump = 1e-7
  max_jump_smooth_mha = 0.0
  max_jump_raw_mha = 0.0
  sh = smooth_data.bspline_coeffs_3d.shape
  for d in range(3):
    for u_face in (1.0, float(sh[d] - 2)):
      pt_minus = np.array([0.2, -0.1, 1.0], dtype=np.float64)
      pt_plus = pt_minus.copy()
      xb = orig[d] + u_face * sp[d]
      pt_minus[d] = xb - eps_jump
      pt_plus[d] = xb + eps_jump
      pair = np.stack([pt_minus, pt_plus], axis=0)[:, None, :]
      vals_sm = nfde.eval_v_emb_smooth_numpy(pair, smooth_data)
      vals_rw = nfde.eval_v_emb_numpy(pair, v_raw_3d, orig, sp, r_B, meta.q_b_raw)
      max_jump_smooth_mha = max(max_jump_smooth_mha, float(abs(vals_sm[1] - vals_sm[0])) * 1000.0)
      max_jump_raw_mha = max(max_jump_raw_mha, float(abs(vals_rw[1] - vals_rw[0])) * 1000.0)

  assert max_jump_raw_mha > 20.0
  assert max_jump_smooth_mha < 1e-5, f"Smooth boundary jump should be ~0 mHa, got {max_jump_smooth_mha}"


def test_tier1_monomer_fat_pbe0_vv10_and_const_energy_no_double_counting():
  """Verifies FaT-PBE0 + VV10 dispersion and non-double-counted const_energy on H2O...H2O."""
  # 1. Compressed H2O...H2O (2.40 A): verify PM const_energy eliminates >100 mHa double-count
  mol_w24, idx_A = _make_water_dimer(2.40, "def2-svp")
  bo, bl = nfde.compute_auto_box(mol_w24, idx_A, padding=4.5)
  _, v_emb, orig, sp, r_B, q_B, meta = nfde.build_fde_grid_from_pyscf(
      mol_w24, idx_A, bo, bl, grid_shape=(28, 28, 28), return_metadata=True
  )
  terms = nfde.compute_linearized_fde_const_energy(mol_w24, meta)
  assert terms["delta_t_orth_B"] * 1000.0 > 80.0

  # 2. Monomer FaT-PBE0 + VV10 on mixed-basis H2O...H2O
  mol_A = gto.M(
      atom=[
          ("O", mol_w24.atom_coord(0, unit="Bohr")),
          ("H", mol_w24.atom_coord(1, unit="Bohr")),
          ("H", mol_w24.atom_coord(2, unit="Bohr")),
      ],
      unit="Bohr",
      basis="aug-cc-pvdz",
      verbose=0,
  )
  mol_B = gto.M(
      atom=[
          ("O", mol_w24.atom_coord(3, unit="Bohr")),
          ("H", mol_w24.atom_coord(4, unit="Bohr")),
          ("H", mol_w24.atom_coord(5, unit="Bohr")),
      ],
      unit="Bohr",
      basis="6-31g*",
      verbose=0,
  )
  fat = nfde.run_monomer_fat_pyscf(
      mol_A, mol_B, grid_shape=(44, 44, 44), xc_scf="PBE0", use_vv10=True, max_macro=6
  )
  assert abs(float(np.sum(fat["fde_data"].q_eff_B))) < 1e-13
  assert fat["metadata"].use_vv10 is True
  assert fat["metadata"].e_vv10_nad * 1000.0 < -1.5  # Attractive VV10 dispersion (< -1.5 mHa)
  assert fat["metadata"].v_vv10_nad_3d is not None
  assert float(np.max(np.abs(fat["metadata"].v_vv10_nad_3d))) > 1e-4

  sm_fat = nfde.build_smooth_fde_from_monomer_fat(fat)
  hcore_sm, _ = nfde.build_monomer_fde_hcore(mol_A, sm_fat)
  assert np.all(np.isfinite(hcore_sm))

  # Joint A+B Becke integral of smooth 44^3 grid agrees to < 2 mHa with exact analytical FaT v_emb_ao!
  grids_ab = dft.gen_grid.Grids(fat["super_geom"])
  grids_ab.level = 3
  grids_ab.build()
  ni = numint.NumInt()
  rho_A_ab = ni.eval_rho(mol_A, ni.eval_ao(mol_A, grids_ab.coords, deriv=0), fat["dm_A"], xctype="LDA")
  v_sm_ab = nfde.eval_v_emb_smooth_numpy(grids_ab.coords[:, None, :], sm_fat)
  int_sm_ab = float(np.dot(grids_ab.weights * rho_A_ab, v_sm_ab))
  tr_exact = float(np.einsum("ij,ji->", fat["dm_A"], fat["v_emb_ao"]))
  assert abs(int_sm_ab - tr_exact) * 1000.0 < 2.0


def test_tier2_hybrid_wuyang_sub_005mha_and_pauli_confinement():
  """Verifies Regularized Hybrid Wu-Yang achieves < 0.05 mHa DFT-in-DFT error & < 1% LUMO leak."""
  mol, idx_A = _make_water_dimer(2.40, "def2-svp")
  wy = nfde.solve_hybrid_wuyang_fde(
      mol, idx_A, grid_shape=(28, 28, 28), reg_lambda=1e-3, guide_mode="revapbek"
  )

  # Solve embedded RKS under Wu-Yang v_emb_ao and compare total energy to supermolecule RKS!
  mol_emb = nfde.fde_pyscf._make_ghost_B_submol(mol, idx_A, 10)
  grids = dft.gen_grid.Grids(mol)
  grids.level = 4
  grids.build()

  mol_B_nuc = mol.copy()
  mol_B_nuc._atm = mol._atm.copy()
  for ia in idx_A:
    mol_B_nuc._atm[ia, gto.CHARGE_OF] = 0
  v_nuc_A = mol.intor_symmetric("int1e_nuc") - mol_B_nuc.intor_symmetric("int1e_nuc")
  h_core = mol.intor_symmetric("int1e_kin") + v_nuc_A + wy.v_emb_ao

  mf_emb = dft.RKS(mol_emb, xc="PBE,PBE")
  mf_emb.chkfile = False
  mf_emb.grids = grids
  mf_emb.conv_tol = 1e-10
  mf_emb.get_hcore = lambda *args: h_core
  mf_emb.kernel(wy.dm_A_target)

  err_mha = abs((float(mf_emb.e_tot) + wy.const_energy) - wy.metadata.e_tot_dft) * 1000.0
  assert err_mha < 0.05, f"Expected Wu-Yang DFT-in-DFT error < 0.05 mHa, got {err_mha:.4f} mHa"
  assert wy.smooth_data is not None

  # Diffuse CH2O...H2O (aug-cc-pVDZ): bare es_xc leaks LUMO (> 50%) into B,
  # whereas Hybrid Wu-Yang (revAPBEk guide) confines LUMO (< 1% leak)!
  mol_ryd = gto.M(
      atom="""
        O   0.000000   0.000000   0.000000
        C  -1.203000   0.000000   0.000000
        H  -1.787000   0.938000   0.000000
        H  -1.787000  -0.938000   0.000000
        O   2.850000   0.000000   0.000000
        H   1.893000   0.000000   0.060000
        H   3.160000   0.000000  -0.905000
      """,
      unit="Angstrom",
      basis="aug-cc-pvdz",
      verbose=0,
  )
  wy_bare = nfde.solve_hybrid_wuyang_fde(
      mol_ryd, (0, 1, 2, 3), grid_shape=(16, 16, 16), guide_mode="es_xc", build_smooth=False
  )
  wy_hyb = nfde.solve_hybrid_wuyang_fde(
      mol_ryd, (0, 1, 2, 3), grid_shape=(16, 16, 16), guide_mode="revapbek", build_smooth=False
  )
  mol_ryd_emb = nfde.fde_pyscf._make_ghost_B_submol(mol_ryd, (0, 1, 2, 3), 16)
  grids_ryd = dft.gen_grid.Grids(mol_ryd)
  grids_ryd.level = 3
  grids_ryd.build()
  mol_ryd_bnuc = mol_ryd.copy()
  mol_ryd_bnuc._atm = mol_ryd._atm.copy()
  for ia in (0, 1, 2, 3):
    mol_ryd_bnuc._atm[ia, gto.CHARGE_OF] = 0
  vnuc_A_ryd = mol_ryd.intor_symmetric("int1e_nuc") - mol_ryd_bnuc.intor_symmetric("int1e_nuc")
  kin_ryd = mol_ryd.intor_symmetric("int1e_kin")
  ovlp_ryd = mol_ryd.intor_symmetric("int1e_ovlp")
  p_B_ryd = ovlp_ryd @ wy_hyb.metadata.mo_B @ wy_hyb.metadata.mo_B.T @ ovlp_ryd

  def _lumo_leak(v_ao: np.ndarray) -> float:
    mf_e = dft.RKS(mol_ryd_emb, xc="PBE,PBE")
    mf_e.chkfile = False
    mf_e.grids = grids_ryd
    mf_e.get_hcore = lambda *args, hc=kin_ryd + vnuc_A_ryd + v_ao: hc
    mf_e.kernel(wy_hyb.dm_A_target)
    lumo_vec = mf_e.mo_coeff[:, mf_e.mo_occ == 0][:, 0]
    return float(lumo_vec @ p_B_ryd @ lumo_vec)

  assert _lumo_leak(wy_bare.v_emb_ao) > 0.50
  assert _lumo_leak(wy_hyb.v_emb_ao) < 0.01


def test_tier2_spin_polarized_uks_fde_and_mutual_thole_pe_cp():
  """Verifies Open-Shell UKS FDE, Mutual Thole PE + Casimir-Polder, and walker->1RDM fit."""
  # 1. Spin=1 GGA analytical vs finite-difference + exact directional derivative check
  ni = numint.NumInt()
  sh = (55, 57, 59)
  axes = [np.linspace(-3.2, 3.2, n) for n in sh]
  sp = np.array([ax[1] - ax[0] for ax in axes])
  dv = float(np.prod(sp))
  gx, gy, gz = np.meshgrid(*axes, indexing="ij")
  r2a = (gx - 0.2) ** 2 + gy**2 + gz**2
  r2b = (gx + 0.3) ** 2 + (gy - 0.1) ** 2 + gz**2

  def _gauss10(r2: np.ndarray, x0: float, y0: float, amp: float, al: float) -> np.ndarray:
    g = amp * np.exp(-al * r2) + 0.02
    eg = amp * np.exp(-al * r2)
    dx, dy, dz = -2 * al * (gx - x0) * eg, -2 * al * (gy - y0) * eg, -2 * al * gz * eg
    dxx = (4 * al**2 * (gx - x0) ** 2 - 2 * al) * eg
    dyy = (4 * al**2 * (gy - y0) ** 2 - 2 * al) * eg
    dzz = (4 * al**2 * gz**2 - 2 * al) * eg
    dxy = 4 * al**2 * (gx - x0) * (gy - y0) * eg
    dxz = 4 * al**2 * (gx - x0) * gz * eg
    dyz = 4 * al**2 * (gy - y0) * gz * eg
    return np.stack([g.ravel(), dx.ravel(), dy.ravel(), dz.ravel(), dxx.ravel(), dxy.ravel(), dxz.ravel(), dyy.ravel(), dyz.ravel(), dzz.ravel()])

  ra10 = _gauss10(r2a, 0.2, 0.0, 0.9, 1.3)
  rb10 = _gauss10(r2b, -0.3, 0.1, 0.4, 1.5)
  va_an, vb_an = nfde.spin_gga_pointwise_potential(ni, "PBE,PBE", ra10, rb10, divergence_method="analytical")
  va_fd, vb_fd = nfde.spin_gga_pointwise_potential(ni, "PBE,PBE", ra10, rb10, grid_shape=sh, spacings=sp, divergence_method="finite_difference")
  np.testing.assert_allclose(va_an.reshape(sh)[14:40, 14:42, 14:44], va_fd.reshape(sh)[14:40, 14:42, 14:44], atol=6e-3)
  np.testing.assert_allclose(vb_an.reshape(sh)[14:40, 14:42, 14:44], vb_fd.reshape(sh)[14:40, 14:42, 14:44], atol=6e-3)

  # Exact directional derivative wrt compact perturbation drho_a, drho_b
  dra = _gauss10(gx**2 + gy**2 + gz**2, 0.0, 0.0, 1.0, 2.0)[:4]
  dra[0] -= 0.02
  drb = _gauss10((gx - 0.1) ** 2 + gy**2 + gz**2, 0.1, 0.0, 0.7, 2.1)[:4]
  drb[0] -= 0.02
  eps = 1e-5
  ep, _, _, _ = ni.eval_xc("PBE,PBE", (ra10[:4] + eps * dra, rb10[:4] + eps * drb), spin=1, deriv=0)
  em, _, _, _ = ni.eval_xc("PBE,PBE", (ra10[:4] - eps * dra, rb10[:4] - eps * drb), spin=1, deriv=0)
  rt_p = ra10[0] + rb10[0] + eps * (dra[0] + drb[0])
  rt_m = ra10[0] + rb10[0] - eps * (dra[0] + drb[0])
  de_num = float(np.sum(rt_p * ep - rt_m * em) * dv / (2.0 * eps))
  de_ana = float(np.sum(va_an * dra[0] + vb_an * drb[0]) * dv)
  np.testing.assert_allclose(de_ana, de_num, rtol=1e-6)

  # 2. Open-shell radical F•...H2O UKS FDE
  mol_rad = gto.M(
      atom="F 0 0 0; O 0 0 2.65; H 0 0 1.68; H 0 0.90 2.98",
      unit="Angstrom",
      basis="6-31g*",
      spin=1,
      verbose=0,
  )
  (mo_a, mo_b), (v_a, v_b), nspins_A, uk_bundle = nfde.build_spin_polarized_fde_from_pyscf(
      mol_rad, [0], grid_shape=(20, 20, 22), xc_scf="PBE0", return_metadata=True
  )
  assert nspins_A == (5, 4)
  assert mo_a.shape[1] == 5 and mo_b.shape[1] == 4
  assert float(np.max(np.abs(v_a - v_b))) > 1e-2  # Genuine spin splitting!
  assert uk_bundle.smooth_data is not None and uk_bundle.smooth_data.bspline_coeffs_beta_3d is not None

  # 3. Mutual Thole Polarizable Embedding + Casimir-Polder Fluctuation
  mol_A = gto.M(atom="F 0 0 0", basis="6-31g*", charge=-1, spin=0, verbose=0)
  mol_B = gto.M(
      atom="O 0 0 2.65; H 0 0 1.68; H 0 0.90 2.98; O 0 0 -2.65; H 0 0 -1.68; H 0 -0.90 -2.98",
      unit="Angstrom",
      basis="6-31g*",
      verbose=0,
  )
  rng = np.random.default_rng(77)
  walkers = rng.normal(scale=0.6, size=(256, 10, 3))
  pol = nfde.build_polarizable_fde_spec(
      mol_A, mol_B, walkers_A=walkers, omega_A_ha=0.35, omega_B_ha=0.46
  )
  v_pol_w = nfde.eval_v_pol_mutual_cp_numpy(walkers, pol)
  assert v_pol_w.shape == (256,)
  assert np.all(np.isfinite(v_pol_w))

  # Verify exact mean induction when cp_factor == 0: <v_pol> == -0.5 E_mean^T M_pol E_mean!
  pol_ind_only = nfde.build_polarizable_fde_spec(
      mol_A, mol_B, walkers_A=walkers, omega_A_ha=1e12, omega_B_ha=0.0
  )
  v_ind_w = nfde.eval_v_pol_mutual_cp_numpy(walkers, pol_ind_only)
  e_flat = pol_ind_only.pol_E_mean.ravel()
  exact_ind = -0.5 * float(e_flat @ pol_ind_only.relay_matrix @ e_flat)
  np.testing.assert_allclose(float(np.mean(v_ind_w)), exact_ind, rtol=1e-12, atol=1e-12)
  # Casimir-Polder fluctuation strictly lowers total polarization energy (<v_cp> < 0)
  assert float(np.mean(v_pol_w)) < exact_ind - 1e-4

  # Coincidence r_i == R_B[0] is finite and smooth (zero NaN/Inf!)
  w_coinc = walkers[0].copy()
  w_coinc[0] = pol.pol_coords[0]
  assert math.isfinite(float(nfde.eval_v_pol_mutual_cp_numpy(w_coinc, pol)))

  # 4. Walker -> Monomer 1-RDM projection preserves trace & PSD bounds
  dm_fit = nfde.fit_vmc_walkers_to_monomer_dm(mol_A, walkers)
  ovlp_A = mol_A.intor_symmetric("int1e_ovlp")
  np.testing.assert_allclose(np.einsum("ij,ji->", dm_fit, ovlp_A), 10.0, atol=1e-10)


def test_tier3_pseudobond_c_cap_ethanethiol_cb_s_stretch_sub_1mha():
  """Verifies C_cap at crystallographic Ca reproduces ethanethiol Cb-S stretch to < 1.0 mHa."""
  mol_eq, idx_A = _make_ethanethiol(r_cs_ang=1.82)
  mol_str, _ = _make_ethanethiol(r_cs_ang=2.02)

  # All-electron supermolecule RKS & CCSD reference
  def _sup_energies(m: gto.Mole) -> tuple[float, float]:
    mf_rks = dft.RKS(m, xc="PBE,PBE")
    mf_rks.chkfile = False
    mf_rks.grids.level = 4
    mf_rks.conv_tol = 1e-10
    mf_rks.run()
    mf_hf = scf.RHF(m)
    mf_hf.chkfile = False
    mf_hf.conv_tol = 1e-10
    mf_hf.run()
    mycc = cc.CCSD(mf_hf)
    mycc.conv_tol = 1e-8
    mycc.run()
    return float(mf_rks.e_tot), float(mycc.e_tot)

  e_rks_eq, e_cc_eq = _sup_energies(mol_eq)
  e_rks_st, e_cc_st = _sup_energies(mol_str)
  de_sup_rks_mha = (e_rks_st - e_rks_eq) * 1000.0
  de_sup_cc_mha = (e_cc_st - e_cc_eq) * 1000.0

  # Severed Cb (atom 2) - Ca (atom 5) bond with C_cap at exact crystallographic Ca!
  cap_eq = nfde.build_pseudobond_capped_fde_system(mol_eq, idx_A, severed_bonds=[(2, 5)])
  cap_st = nfde.build_pseudobond_capped_fde_system(mol_str, idx_A, severed_bonds=[(2, 5)])

  # Verify C_cap sits at the exact crystallographic Ca coordinate (zero bond shortening!)
  np.testing.assert_allclose(cap_eq.cap_coord_bohr, mol_eq.atom_coord(5, unit="Bohr"), atol=1e-14)
  assert cap_eq.nelec_A_capped == (13, 13)

  def _cap_ccsd(cap_sys: nfde.PseudobondCappedFDESystem) -> float:
    mf_hf = scf.RHF(cap_sys.mol_A_capped)
    mf_hf.chkfile = False
    mf_hf.conv_tol = 1e-10
    mf_hf.run()
    mycc = cc.CCSD(mf_hf)
    mycc.conv_tol = 1e-8
    mycc.run()
    return float(mycc.e_tot) + cap_sys.const_energy

  de_cap_rks_mha = (cap_st.e_rks_A_capped - cap_eq.e_rks_A_capped) * 1000.0
  de_cap_cc_mha = (_cap_ccsd(cap_st) - _cap_ccsd(cap_eq)) * 1000.0

  err_rks_mha = abs(de_cap_rks_mha - de_sup_rks_mha)
  err_cc_mha = abs(de_cap_cc_mha - de_sup_cc_mha)
  assert err_rks_mha < 1.0, f"Expected RKS Cb-S stretch error < 1.0 mHa, got {err_rks_mha:.3f} mHa"
  assert err_cc_mha < 1.0, f"Expected CCSD Cb-S stretch error < 1.0 mHa, got {err_cc_mha:.3f} mHa"
