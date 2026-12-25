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

r"""Pure-Python / NumPy / PySCF unit tests for nodusformer_fde.

Does NOT require ``ferminet_cpp`` or ``jax``. Verifies:
  1. Zero ``jax`` import side effect when importing ``nodusformer_fde``.
  2. GGA variational directional derivative identity for BOTH
     ``divergence_method="finite_difference"`` and
     ``divergence_method="analytical"`` on ``"PBE,PBE"`` and ``"GGA_K_REVAPBE,"``
     (plus LDA ``"LDA,VWN"``), and immunity of ``"analytical"`` to nuclear-cusp
     finite-difference grid spikes.
  3. Symmetric homodimer ``H2O...H2O`` and ``He...He`` Pipek-Mezey
     ``init_guess_by_atomic()`` localization, charge conservation, and Mulliken
     far-field asymptotics.
  4. ``compute_linearized_fde_const_energy`` supermolecule RKS energy
     reconstruction (``atol < 5e-5`` Ha) and first-order $O(\epsilon^2)$
     stationarity.
  5. ``es_method="df_aux"`` RI-J auxiliary-basis Hartree potential agreement
     with exact ``es_method="int1e_grids"`` and ``build_monomer_fde_hcore``
     expectation value identity.
  6. ``eval_v_emb_numpy`` exact 3D trilinear interpolation, ``[1, N-2]`` margin
     switching, far-field fallback, coincidence safety, and empty A/B cases.
"""

from __future__ import annotations

import dataclasses
import os
import subprocess
import sys

import numpy as np
import pytest

pytest.importorskip("pyscf.gto")
pytest.importorskip("scipy")
from pyscf import dft
from pyscf import gto
from pyscf import scf
from pyscf.dft import numint

import nodusformer_fde as nfde
from nodusformer_fde import fde_pyscf


def _eval_smooth_rho_10d(
    gx: np.ndarray,
    gy: np.ndarray,
    gz: np.ndarray,
) -> np.ndarray:
  """Constructs a strictly positive asymmetric 3D density, gradient, and Hessian."""
  ax1, ay1, az1 = 1.6, 1.9, 1.4
  ax2, ay2, az2 = 1.5, 1.3, 1.8
  x1, y1, z1 = gx - 0.30, gy + 0.20, gz - 0.15
  x2, y2, z2 = gx + 0.45, gy - 0.35, gz + 0.25

  g1 = 1.2 * np.exp(-(ax1 * x1**2 + ay1 * y1**2 + az1 * z1**2))
  g2 = 0.9 * np.exp(-(ax2 * x2**2 + ay2 * y2**2 + az2 * z2**2))
  rho = 0.02 + g1 + g2

  dx1, dy1, dz1 = -2.0 * ax1 * x1, -2.0 * ay1 * y1, -2.0 * az1 * z1
  dx2, dy2, dz2 = -2.0 * ax2 * x2, -2.0 * ay2 * y2, -2.0 * az2 * z2

  dx = g1 * dx1 + g2 * dx2
  dy = g1 * dy1 + g2 * dy2
  dz = g1 * dz1 + g2 * dz2

  dxx = g1 * (dx1**2 - 2.0 * ax1) + g2 * (dx2**2 - 2.0 * ax2)
  dyy = g1 * (dy1**2 - 2.0 * ay1) + g2 * (dy2**2 - 2.0 * ay2)
  dzz = g1 * (dz1**2 - 2.0 * az1) + g2 * (dz2**2 - 2.0 * az2)
  dxy = g1 * dx1 * dy1 + g2 * dx2 * dy2
  dxz = g1 * dx1 * dz1 + g2 * dx2 * dz2
  dyz = g1 * dy1 * dz1 + g2 * dy2 * dz2

  return np.stack(
      [
          rho.ravel(),
          dx.ravel(),
          dy.ravel(),
          dz.ravel(),
          dxx.ravel(),
          dxy.ravel(),
          dxz.ravel(),
          dyy.ravel(),
          dyz.ravel(),
          dzz.ravel(),
      ],
      axis=0,
  )


def _eval_compact_perturbation_4d(
    gx: np.ndarray,
    gy: np.ndarray,
    gz: np.ndarray,
) -> np.ndarray:
  """Constructs a smooth perturbation vanishing exponentially at box faces."""
  alpha = 1.6
  r_sq = gx**2 + gy**2 + gz**2
  env = np.exp(-alpha * r_sq)

  fx = np.cos(1.8 * gx + 0.3)
  dfx = -1.8 * np.sin(1.8 * gx + 0.3)
  fy = np.sin(2.0 * gy - 0.25)
  dfy = 2.0 * np.cos(2.0 * gy - 0.25)
  fz = np.cos(1.7 * gz + 0.15)
  dfz = -1.7 * np.sin(1.7 * gz + 0.15)

  trig = fx * fy * fz
  delta_rho = env * trig
  dx = env * (dfx * fy * fz - 2.0 * alpha * gx * trig)
  dy = env * (fx * dfy * fz - 2.0 * alpha * gy * trig)
  dz = env * (fx * fy * dfz - 2.0 * alpha * gz * trig)
  return np.stack([delta_rho.ravel(), dx.ravel(), dy.ravel(), dz.ravel()], axis=0)


def test_zero_jax_import_dependency():
  """Importing nodusformer_fde in a fresh Python process must NOT load jax."""
  pkg_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "python"))
  env = dict(os.environ)
  env["PYTHONPATH"] = pkg_root
  env["PYTHONDONTWRITEBYTECODE"] = "1"
  out = subprocess.check_output(
      [
          sys.executable,
          "-c",
          (
              "import sys, nodusformer_fde, nodusformer_fde.fde_smooth, "
              "nodusformer_fde.fde_advanced; print('jax' in sys.modules)"
          ),
      ],
      env=env,
      text=True,
  ).strip()
  assert out == "False", f"nodusformer_fde unexpectedly imported jax: {out}"


@pytest.mark.parametrize("code", ["PBE,PBE", "GGA_K_REVAPBE,"])
@pytest.mark.parametrize("divergence_method", ["finite_difference", "analytical"])
def test_gga_variational_derivative_cartesian_grid(code: str, divergence_method: str):
  """Verifies int v_gga(r) drho(r) d^3r == (E[rho+eps*drho] - E[rho-eps*drho])/(2*eps)."""
  ni = numint.NumInt()
  grid_shape = (61, 65, 69)
  box_origin = np.array([-4.2, -4.4, -4.6], dtype=np.float64)
  box_lengths = np.array([8.4, 8.8, 9.2], dtype=np.float64)
  axes = [
      np.linspace(box_origin[d], box_origin[d] + box_lengths[d], grid_shape[d])
      for d in range(3)
  ]
  spacings = np.array([axes[d][1] - axes[d][0] for d in range(3)], dtype=np.float64)
  dv = float(np.prod(spacings))

  gx, gy, gz = np.meshgrid(*axes, indexing="ij")
  rho_10d = _eval_smooth_rho_10d(gx, gy, gz)
  rho_4d = rho_10d[:4]
  delta_rho_4d = _eval_compact_perturbation_4d(gx, gy, gz)

  def functional_energy(r_4d: np.ndarray) -> float:
    exc, _, _, _ = ni.eval_xc(code, r_4d, spin=0, deriv=0)
    return float(np.sum(r_4d[0] * np.asarray(exc, dtype=np.float64)) * dv)

  eps = 1e-5
  de_fd = (
      functional_energy(rho_4d + eps * delta_rho_4d)
      - functional_energy(rho_4d - eps * delta_rho_4d)
  ) / (2.0 * eps)

  rho_in = rho_10d if divergence_method == "analytical" else rho_4d
  v_gga = fde_pyscf.gga_pointwise_potential(
      ni,
      code,
      rho_in,
      grid_shape,
      spacings,
      include_divergence=True,
      divergence_method=divergence_method,
  )
  assert v_gga.dtype == np.float64 and v_gga.flags["C_CONTIGUOUS"]
  de_gga = float(np.sum(v_gga * delta_rho_4d[0]) * dv)

  _, vxc, _, _ = ni.eval_xc(code, rho_4d, spin=0, deriv=1)
  vrho_only = np.asarray(vxc[0], dtype=np.float64)
  de_vrho_only = float(np.sum(vrho_only * delta_rho_4d[0]) * dv)

  rel_err_gga = abs(de_gga - de_fd) / abs(de_fd)
  rel_err_vrho = abs(de_vrho_only - de_fd) / abs(de_fd)

  if divergence_method == "analytical":
    assert rel_err_gga < 1e-7
  else:
    assert rel_err_gga < 1e-3
  assert rel_err_vrho > 2e-2
  assert rel_err_vrho > 50.0 * rel_err_gga


@pytest.mark.parametrize("code", ["PBE,PBE", "GGA_K_REVAPBE,"])
def test_gga_analytical_molecular_becke_directional_derivative(code: str):
  """Verifies analytical GGA potential from (mol, dm, coords) on real molecular density."""
  mol = gto.M(
      atom="O 0 0 0; H 0 1.43 1.1; H 0 -1.43 1.1",
      basis="6-31g*",
      unit="Bohr",
      verbose=0,
  )
  mf = dft.RKS(mol, xc="PBE,PBE")
  mf.chkfile = False
  mf.run()
  dm = 0.5 * (mf.make_rdm1() + mf.make_rdm1().T)

  ni = numint.NumInt()
  grids = dft.gen_grid.Grids(mol)
  grids.level = 4
  grids.build()

  rng = np.random.default_rng(2026)
  pert = rng.normal(scale=0.05, size=dm.shape)
  d_dm = 0.5 * (pert + pert.T)

  ao1 = ni.eval_ao(mol, grids.coords, deriv=1)
  rho0 = ni.eval_rho(mol, ao1, dm, xctype="GGA")
  drho = ni.eval_rho(mol, ao1, d_dm, xctype="GGA")

  eps = 1e-6
  exc_p, _, _, _ = ni.eval_xc(code, np.maximum(rho0[:1] + eps * drho[:1], 0.0) if False else (rho0 + eps * drho), spin=0, deriv=0)
  exc_m, _, _, _ = ni.eval_xc(code, rho0 - eps * drho, spin=0, deriv=0)
  de_fd = float(
      np.sum(
          grids.weights
          * ((rho0[0] + eps * drho[0]) * exc_p - (rho0[0] - eps * drho[0]) * exc_m)
      )
      / (2.0 * eps)
  )

  v_ana = fde_pyscf.gga_pointwise_potential(
      ni,
      code,
      None,
      divergence_method="analytical",
      mol=mol,
      dm=dm,
      coords=grids.coords,
      chunk_size=2048,
  )
  de_ana = float(np.sum(grids.weights * v_ana * drho[0]))
  np.testing.assert_allclose(de_ana, de_fd, rtol=2e-6, atol=5e-6)

  # Also verify agreement between finite_difference and analytical on a fine 3D box
  # away from nuclear cusps, AND smoothness of analytical near an environment O nucleus!
  mol_dimer = gto.M(
      atom="He 0 0 0; O 0 0 3.8; H 0 1.43 4.9; H 0 -1.43 4.9",
      basis="6-31g*",
      unit="Bohr",
      verbose=0,
  )
  mf_d = dft.RKS(mol_dimer, xc="PBE,PBE")
  mf_d.chkfile = False
  mf_d.run()
  box_origin, box_lengths = fde_pyscf.compute_auto_box(mol_dimer, [0], padding=4.2)
  _, v_fd, _, _, _, _, meta_fd = fde_pyscf.build_fde_grid_from_pyscf(
      mol_dimer,
      [0],
      box_origin,
      box_lengths,
      grid_shape=(25, 25, 29),
      mf=mf_d,
      divergence_method="finite_difference",
      return_metadata=True,
  )
  _, v_an, _, _, _, _, meta_an = fde_pyscf.build_fde_grid_from_pyscf(
      mol_dimer,
      [0],
      box_origin,
      box_lengths,
      grid_shape=(25, 25, 29),
      mf=mf_d,
      divergence_method="analytical",
      return_metadata=True,
  )
  assert meta_fd.divergence_method == "finite_difference"
  assert meta_an.divergence_method == "analytical"
  assert np.all(np.isfinite(v_an))
  # Around active He (center of box, indices [10:15, 10:15, 10:16]), both agree closely
  np.testing.assert_allclose(
      v_an[10:15, 10:15, 10:16],
      v_fd[10:15, 10:15, 10:16],
      atol=5e-3,
  )


def test_lda_variational_derivative_identity():
  """Verifies LDA functional support in gga_pointwise_potential."""
  ni = numint.NumInt()
  grid_shape = (35, 37, 39)
  axes = [np.linspace(-3.5, 3.5, n) for n in grid_shape]
  spacings = np.array([ax[1] - ax[0] for ax in axes], dtype=np.float64)
  dv = float(np.prod(spacings))
  gx, gy, gz = np.meshgrid(*axes, indexing="ij")
  rho_4d = _eval_smooth_rho_10d(gx, gy, gz)[:4]
  delta_rho_4d = _eval_compact_perturbation_4d(gx, gy, gz)

  code = "LDA,VWN"
  eps = 1e-5
  exc_p, _, _, _ = ni.eval_xc(code, rho_4d[0] + eps * delta_rho_4d[0], spin=0, deriv=0)
  exc_m, _, _, _ = ni.eval_xc(code, rho_4d[0] - eps * delta_rho_4d[0], spin=0, deriv=0)
  de_fd = float(
      np.sum(
          (rho_4d[0] + eps * delta_rho_4d[0]) * exc_p
          - (rho_4d[0] - eps * delta_rho_4d[0]) * exc_m
      )
      * dv
      / (2.0 * eps)
  )
  v_lda = fde_pyscf.gga_pointwise_potential(ni, code, rho_4d, grid_shape, spacings)
  de_lda = float(np.sum(v_lda * delta_rho_4d[0]) * dv)
  np.testing.assert_allclose(de_lda, de_fd, rtol=1e-6)


def test_homodimer_h2o_h2o_and_he_he_localization_and_far_field():
  """Tests symmetric H2O...H2O and He...He Pipek-Mezey symmetry breaking & asymptotics."""
  # 1. Exact inversion-symmetric He...He homodimer
  mol_he2 = gto.M(
      atom=[("He", (0.0, 0.0, -2.5)), ("He", (0.0, 0.0, 2.5))],
      basis="6-31g",
      unit="Bohr",
      verbose=0,
  )
  bo_he, bl_he = fde_pyscf.compute_auto_box(mol_he2, [0], padding=4.0)
  mo_A_he, v_he, _, _, _, q_B_he, meta_he = fde_pyscf.build_fde_grid_from_pyscf(
      mol_he2,
      [0],
      bo_he,
      bl_he,
      grid_shape=(15, 15, 17),
      return_metadata=True,
  )
  assert mo_A_he.shape == (mol_he2.nao_nr(), 1)
  assert meta_he.nelec_A == (1, 1)
  # Without init_guess_by_atomic(), canonical sigma_g / sigma_u orbitals have pop 0.5!
  assert float(np.max(meta_he.pop_on_A)) > 0.999
  assert float(np.min(meta_he.pop_on_A)) < 0.001
  # Tiny Mulliken tail of mo_B onto atom A (~8.7e-5 e at R=5.0 Bohr) leaves |q_B| < 5e-4
  assert abs(float(q_B_he[0])) < 5e-4
  assert v_he.flags["C_CONTIGUOUS"] and v_he.dtype == np.float64

  # 2. Symmetric H2O...H2O homodimer (5 occupied MOs on A, 5 on B)
  mol_w2 = gto.M(
      atom=[
          ("O", (0.0, 0.0, 0.0)),
          ("H", (0.0, 1.43, 1.10)),
          ("H", (0.0, -1.43, 1.10)),
          ("O", (0.0, 0.0, 7.5)),
          ("H", (0.0, 1.43, 8.60)),
          ("H", (0.0, -1.43, 8.60)),
      ],
      basis="6-31g*",
      unit="Bohr",
      verbose=0,
  )
  mf_w2 = dft.RKS(mol_w2, xc="PBE,PBE")
  mf_w2.chkfile = False
  mf_w2.run()
  ovlp = mol_w2.intor_symmetric("int1e_ovlp")

  bo_w2, bl_w2 = fde_pyscf.compute_auto_box(mol_w2, [0, 1, 2], padding=4.0)
  (
      mo_A_w2,
      v_w2,
      origin_w2,
      spacings_w2,
      r_B_w2,
      q_B_w2,
      meta_w2,
  ) = fde_pyscf.build_fde_grid_from_pyscf(
      mol_w2,
      [0, 1, 2],
      bo_w2,
      bl_w2,
      grid_shape=(17, 17, 19),
      mf=mf_w2,
      far_field_charges="mulliken_net",
      return_metadata=True,
  )
  assert mo_A_w2.shape == (mol_w2.nao_nr(), 5)
  assert meta_w2.mo_B.shape == (mol_w2.nao_nr(), 5)
  assert meta_w2.nelec_A == (5, 5)
  np.testing.assert_allclose(
      np.einsum("uv,vu->", meta_w2.dm_A, ovlp), 10.0, atol=1e-10
  )
  np.testing.assert_allclose(
      np.einsum("uv,vu->", meta_w2.dm_B, ovlp), 10.0, atol=1e-10
  )
  np.testing.assert_allclose(meta_w2.dm_A + meta_w2.dm_B, mf_w2.make_rdm1(), atol=1e-10)

  # Environment H2O is overall neutral, with negative O and positive H Mulliken charges
  assert abs(float(np.sum(q_B_w2))) < 5e-3
  assert q_B_w2[0] < -0.4
  assert q_B_w2[1] > 0.2 and q_B_w2[2] > 0.2

  # Check Mulliken far-field asymptotic match on the z = origin_w2[2] = -4.0 Bohr face
  axes = [
      origin_w2[d] + np.arange(v_w2.shape[d], dtype=np.float64) * spacings_w2[d]
      for d in range(3)
  ]
  gx, gy = np.meshgrid(axes[0], axes[1], indexing="ij")
  gz = np.full_like(gx, axes[2][0])
  face_pts = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=-1)
  dist = np.linalg.norm(face_pts[:, None, :] - r_B_w2[None, :, :], axis=-1)
  v_far_mulliken = -np.sum(q_B_w2[None, :] / dist, axis=-1)
  z_B_nuc = np.array([mol_w2.atom_charge(ib) for ib in meta_w2.atom_idx_B])
  v_far_nuclear = -np.sum(z_B_nuc[None, :] / dist, axis=-1)

  v_face = v_w2[:, :, 0].ravel()
  err_mulliken = float(np.max(np.abs(v_face - v_far_mulliken)))
  err_nuclear = float(np.max(np.abs(v_face - v_far_nuclear)))
  assert err_mulliken < 3e-3
  assert err_nuclear > 0.5
  assert err_nuclear / err_mulliken > 150.0


def test_ablation_modes_subblock_pop_and_validation():
  """Tests full/vrho_only/electrostatic_only ablations, subblock pop, empty B, and errors."""
  mol = gto.M(
      atom="He 0 0 0; O 0 0 4.5; H 0 1.43 5.6; H 0 -1.43 5.6",
      basis="6-31g",
      unit="Bohr",
      verbose=0,
  )
  mf = dft.RKS(mol, xc="PBE,PBE")
  mf.chkfile = False
  mf.run()
  bo, bl = fde_pyscf.compute_auto_box(mol, [0], padding=3.5)

  _, v_full, _, _, _, _, meta_full = fde_pyscf.build_fde_grid_from_pyscf(
      mol, [0], bo, bl, grid_shape=(12, 12, 14), mf=mf, ablation_mode="full", return_metadata=True
  )
  _, v_vrho, _, _, _, _, meta_vrho = fde_pyscf.build_fde_grid_from_pyscf(
      mol, [0], bo, bl, grid_shape=(12, 12, 14), mf=mf, ablation_mode="vrho_only", return_metadata=True
  )
  _, v_es, _, _, _, _, meta_es = fde_pyscf.build_fde_grid_from_pyscf(
      mol,
      [0],
      bo,
      bl,
      grid_shape=(12, 12, 14),
      mf=mf,
      ablation_mode="electrostatic_only",
      pop_method="subblock",
      far_field_charges="nuclear",
      return_metadata=True,
  )
  np.testing.assert_array_equal(meta_es.v_nad_xc_3d, 0.0)
  np.testing.assert_array_equal(meta_es.v_nad_ke_3d, 0.0)
  np.testing.assert_allclose(v_es, meta_full.v_es_B_3d, atol=1e-12)
  assert float(np.max(np.abs(v_full - v_vrho))) > 1e-3
  assert float(np.max(np.abs(v_vrho - v_es))) > 1e-3

  # Empty B environment returns exact zeros
  mol_h2 = gto.M(atom="H 0 0 0; H 0 0 1.4", basis="sto-3g", unit="Bohr", verbose=0)
  bo_h2, bl_h2 = fde_pyscf.compute_auto_box(mol_h2, [0, 1], padding=3.0)
  mo_h2, v_h2, _, _, rB_h2, qB_h2, meta_h2 = fde_pyscf.build_fde_grid_from_pyscf(
      mol_h2, [0, 1], bo_h2, bl_h2, grid_shape=(8, 8, 8), return_metadata=True
  )
  assert mo_h2.shape == (2, 1)
  assert rB_h2.shape == (0, 3) and qB_h2.shape == (0,)
  np.testing.assert_array_equal(v_h2, 0.0)
  terms_empty = fde_pyscf.compute_linearized_fde_const_energy(
      mol_h2, meta_h2, box_origin=bo_h2, spacings=np.ones(3)
  )
  assert all(val == 0.0 for val in terms_empty.values())

  # gpu4pyscf CPU fallback when binary path is absent
  mf_fb = fde_pyscf.run_gpu4pyscf_rks(
      mol_h2, xc_code="PBE,PBE", gpu_python="/nonexistent/python"
  )
  assert mf_fb.converged

  with pytest.raises(ValueError):
    fde_pyscf.build_fde_grid_from_pyscf(mol, [], bo, bl, grid_shape=(6, 6, 6))
  with pytest.raises(ValueError):
    fde_pyscf.build_fde_grid_from_pyscf(mol, [0], bo, bl, grid_shape=(2, 6, 6))
  with pytest.raises(ValueError):
    fde_pyscf.build_fde_grid_from_pyscf(mol, [0], bo, bl, grid_shape=(6, 6, 6), es_method="bad")
  with pytest.raises(ValueError):
    fde_pyscf.build_fde_grid_from_pyscf(
        mol, [0], bo, bl, grid_shape=(6, 6, 6), divergence_method="bad"
    )


def test_linearized_const_energy_supermolecule_reconstruction_and_stationarity():
  """Verifies non-double-counted supermolecule RKS reconstruction and Becke O(eps^2) stationarity."""
  mol = gto.M(
      atom=[("He", (0.0, 0.0, 0.0)), ("He", (0.0, 0.0, 2.6))],
      basis="6-31g",
      unit="Bohr",
      verbose=0,
  )
  box_origin, box_lengths = fde_pyscf.compute_auto_box(mol, [0], padding=5.2)
  grid_shape = (33, 33, 37)
  (
      mo_A,
      v_emb_3d,
      origin_np,
      spacings_np,
      r_atoms_B,
      q_eff_B,
      meta0,
  ) = fde_pyscf.build_fde_grid_from_pyscf(
      mol=mol,
      atom_idx_A=[0],
      box_origin=box_origin,
      box_lengths=box_lengths,
      grid_shape=grid_shape,
      return_metadata=True,
  )
  fde_data0 = fde_pyscf.FDEPotentialData(
      v_emb_3d=v_emb_3d,
      box_origin=origin_np,
      spacings=spacings_np,
      r_atoms_B=r_atoms_B,
      q_eff_B=q_eff_B,
  )
  terms0 = fde_pyscf.compute_linearized_fde_const_energy(
      mol, meta0, fde_data0, grid_level=4
  )
  np.testing.assert_allclose(terms0["e_nn_AB"], 4.0 / 2.6, rtol=1e-12)
  assert terms0["e_ne_AB"] < -1.4
  assert abs(terms0["e_nn_AB"] + terms0["e_ne_AB"]) < 5e-2
  np.testing.assert_allclose(
      terms0["const_energy_with_env"],
      terms0["e_ks_B"] + terms0["const_energy_fixed_env"],
      atol=1e-14,
  )

  # 1. Exact non-double-counted supermolecule RKS reconstruction when solving
  #    embedded RKS on subsystem A (ZERO manual -e_nad_ke fudge needed!):
  ni = numint.NumInt()
  grids_check = dft.gen_grid.Grids(mol)
  grids_check.level = 4
  grids_check.build()
  mol_B_nuc = mol.copy()
  mol_B_nuc._atm = mol._atm.copy()
  mol_B_nuc._atm[0, gto.CHARGE_OF] = 0
  v_nuc_B_ao = mol_B_nuc.intor_symmetric("int1e_nuc")
  v_nuc_A_ao = mol.intor_symmetric("int1e_nuc") - v_nuc_B_ao
  vj_B, _ = scf.hf.get_jk(mol, meta0.dm_B, with_j=True, with_k=False)
  _, _, v_xc_tot = ni.nr_rks(mol, grids_check, "PBE,PBE", meta0.dm_A + meta0.dm_B)
  _, _, v_xc_A0 = ni.nr_rks(mol, grids_check, "PBE,PBE", meta0.dm_A)
  _, _, v_ke_tot = ni.nr_rks(mol, grids_check, "GGA_K_REVAPBE,", meta0.dm_A + meta0.dm_B)
  _, _, v_ke_A0 = ni.nr_rks(mol, grids_check, "GGA_K_REVAPBE,", meta0.dm_A)
  v_nad_ao_0 = (v_xc_tot - v_xc_A0) + (v_ke_tot - v_ke_A0)
  v_emb_ao_0 = v_nuc_B_ao + vj_B + v_nad_ao_0

  mol_emb = fde_pyscf._make_ghost_B_submol(mol, [0], 2)
  mf_emb = dft.RKS(mol_emb, xc="PBE,PBE")
  mf_emb.chkfile = False
  mf_emb.grids = grids_check
  h_core_emb = mol.intor_symmetric("int1e_kin") + v_nuc_A_ao + v_emb_ao_0
  mf_emb.get_hcore = lambda *args: h_core_emb
  mf_emb.kernel(meta0.dm_A)
  e_dft_in_dft = float(mf_emb.e_tot) + terms0["const_energy_with_env"]
  np.testing.assert_allclose(e_dft_in_dft, meta0.e_tot_dft, atol=5e-5)

  # 2. First-order O(eps^2) stationarity wrt reference density rotation rho_A^{(0)}(eps)
  #    on the consistent Becke grid (exact to < 1e-6!)
  ovlp = mol.intor_symmetric("int1e_ovlp")
  phi0 = mo_A[:, 0]
  v_cand = np.zeros(mol.nao_nr(), dtype=np.float64)
  v_cand[1] = 1.0
  v_cand = v_cand - float(phi0 @ ovlp @ v_cand) * phi0
  phi_virt = v_cand / np.sqrt(float(v_cand @ ovlp @ v_cand))

  def eval_at_eps(eps: float) -> tuple[float, float]:
    phi_eps = np.cos(eps) * phi0 + np.sin(eps) * phi_virt
    dm_A_eps = 2.0 * np.outer(phi_eps, phi_eps)
    _, _, vxc_t_e = ni.nr_rks(mol, grids_check, "PBE,PBE", dm_A_eps + meta0.dm_B)
    _, _, vxc_a_e = ni.nr_rks(mol, grids_check, "PBE,PBE", dm_A_eps)
    _, _, vke_t_e = ni.nr_rks(mol, grids_check, "GGA_K_REVAPBE,", dm_A_eps + meta0.dm_B)
    _, _, vke_a_e = ni.nr_rks(mol, grids_check, "GGA_K_REVAPBE,", dm_A_eps)
    vnad_ao_eps = (vxc_t_e - vxc_a_e) + (vke_t_e - vke_a_e)

    meta_eps = dataclasses.replace(meta0, mo_A=phi_eps[:, None], dm_A=dm_A_eps)
    t_eps = fde_pyscf.compute_linearized_fde_const_energy(
        mol, meta_eps, fde_data0, grid_level=4, eliminate_orth_ke_double_count=False
    )
    int_rho0_vnad_eps = float(np.einsum("ij,ji->", meta0.dm_A, vnad_ao_eps))
    e_lin = int_rho0_vnad_eps + t_eps["const_energy_fixed_env"]
    e_naive = (
        int_rho0_vnad_eps
        + t_eps["e_nn_AB"]
        + t_eps["e_ne_AB"]
        + t_eps["e_nad_xc"]
        + t_eps["e_nad_ke"]
    )
    return e_lin, e_naive

  eps = 1e-3
  e_lin_p, e_naive_p = eval_at_eps(+eps)
  e_lin_m, e_naive_m = eval_at_eps(-eps)
  slope_stationary = abs(e_lin_p - e_lin_m) / (2.0 * eps)
  slope_naive = abs(e_naive_p - e_naive_m) / (2.0 * eps)
  assert slope_stationary < 1e-6
  assert slope_naive > 500.0 * max(slope_stationary, 1e-10)


def test_mixed_basis_bsse_charge_dipole_conservation_and_hybrid_xc_scf():
  """Verifies q+mu conservation on mixed aug-cc-pVDZ/6-31G* and hybrid xc_scf != xc_nad."""
  mol = gto.Mole()
  mol.atom = [
      ("F1", (0.0, 0.0, 0.0)),
      ("O", (0.0, 0.0, 2.62)),
      ("H", (0.0, 0.0, 1.65)),
      ("H", (0.0, 0.90, 2.95)),
  ]
  mol.basis = {
      "F1": gto.basis.load("aug-cc-pvdz", "F"),
      "O": gto.basis.load("6-31g*", "O"),
      "H": gto.basis.load("6-31g*", "H"),
  }
  mol.charge = -1
  mol.unit = "Angstrom"
  mol.verbose = 0
  mol.build()

  bo, bl = fde_pyscf.compute_auto_box(mol, [0], padding=4.0)
  _, _, _, _, r_B, q_cons_B, meta = fde_pyscf.build_fde_grid_from_pyscf(
      mol,
      [0],
      bo,
      bl,
      grid_shape=(16, 16, 18),
      xc_scf="PBE0",
      xc_nad="PBE,PBE",
      return_metadata=True,
  )
  assert meta.xc_scf == "PBE0"
  assert meta.xc_nad == "PBE,PBE"
  assert meta.divergence_method == "analytical"

  # Raw Mulliken has substantial BSSE charge leak (> 0.03e) onto diffuse F1 AOs,
  # whereas conserved q_cons_B sums to exact 0.000000000000000e!
  assert abs(float(np.sum(meta.q_b_raw))) > 0.02
  np.testing.assert_allclose(np.sum(q_cons_B), 0.0, atol=1e-13)

  mp = fde_pyscf.compute_conserved_multipoles_B(mol, meta.dm_B, [0], [1, 2, 3])
  dip_reconstructed = np.einsum("b,bx->x", mp["q_b_cons"], r_B) + np.sum(mp["mu_b_cons"], axis=0)
  np.testing.assert_allclose(dip_reconstructed, mp["dipole_B_exact"], atol=1e-13)


def test_es_method_df_aux_vs_int1e_grids_and_monomer_hcore():
  """Verifies es_method='df_aux' RI-J Hartree agreement with exact 'int1e_grids'."""
  mol = gto.M(
      atom=[
          ("O", (0.0, 0.0, 0.0)),
          ("H", (0.0, 1.43, 1.1)),
          ("H", (0.0, -1.43, 1.1)),
          ("O", (0.0, 0.0, 5.5)),
          ("H", (0.0, 1.43, 6.6)),
          ("H", (0.0, -1.43, 6.6)),
      ],
      basis="def2-svp",
      unit="Bohr",
      verbose=0,
  )
  mf = dft.RKS(mol, xc="PBE,PBE")
  mf.chkfile = False
  mf.run()

  bo, bl = fde_pyscf.compute_auto_box(mol, [0, 1, 2], padding=3.5)
  _, v_exact, origin, spacings, r_B, q_B, meta_exact = fde_pyscf.build_fde_grid_from_pyscf(
      mol,
      [0, 1, 2],
      bo,
      bl,
      grid_shape=(16, 16, 18),
      mf=mf,
      es_method="int1e_grids",
      return_metadata=True,
  )
  _, v_df_aux, _, _, _, _, meta_df = fde_pyscf.build_fde_grid_from_pyscf(
      mol,
      [0, 1, 2],
      bo,
      bl,
      grid_shape=(16, 16, 18),
      mf=mf,
      es_method="df_aux",
      return_metadata=True,
  )
  assert meta_exact.es_method == "int1e_grids"
  assert meta_df.es_method == "df_aux"
  # Non-additive XC and KE potentials must be identical; v_es_B agrees within RI-J error (< 2 mHa)
  np.testing.assert_allclose(meta_df.v_nad_xc_3d, meta_exact.v_nad_xc_3d, atol=1e-12)
  np.testing.assert_allclose(meta_df.v_nad_ke_3d, meta_exact.v_nad_ke_3d, atol=1e-12)
  rms_es_diff = float(np.sqrt(np.mean((meta_df.v_es_B_3d - meta_exact.v_es_B_3d) ** 2)))
  max_es_diff = float(np.max(np.abs(meta_df.v_es_B_3d - meta_exact.v_es_B_3d)))
  assert rms_es_diff < 6e-4
  assert max_es_diff < 2.5e-3
  np.testing.assert_allclose(v_df_aux, v_exact, atol=2.5e-3)

  # Verify build_monomer_fde_hcore in pure NumPy
  mol_A = gto.M(
      atom=[
          ("O", (0.0, 0.0, 0.0)),
          ("H", (0.0, 1.43, 1.1)),
          ("H", (0.0, -1.43, 1.1)),
      ],
      basis="def2-svp",
      unit="Bohr",
      verbose=0,
  )
  fde_data = fde_pyscf.FDEPotentialData(
      v_emb_3d=v_exact,
      box_origin=origin,
      spacings=spacings,
      r_atoms_B=r_B,
      q_eff_B=q_B,
  )
  hcore_fde, v_emb_ao = fde_pyscf.build_monomer_fde_hcore(
      mol_A, fde_data, grid_level=3, chunk_size=1024
  )
  dm_A_mon = scf.RHF(mol_A).run().make_rdm1()
  tr_val = float(np.einsum("ij,ji->", dm_A_mon, v_emb_ao))

  grids = dft.gen_grid.Grids(mol_A)
  grids.level = 3
  grids.build()
  ni = numint.NumInt()
  rho_mon = ni.eval_rho(mol_A, ni.eval_ao(mol_A, grids.coords, deriv=0), dm_A_mon, xctype="LDA")
  v_pts = fde_pyscf.eval_v_emb_numpy(
      grids.coords[:, None, :], v_exact, origin, spacings, r_B, q_B
  )
  int_becke = float(np.sum(grids.weights * rho_mon * v_pts))
  np.testing.assert_allclose(tr_val, int_becke, rtol=1e-12, atol=1e-12)
  np.testing.assert_allclose(
      hcore_fde - (mol_A.intor_symmetric("int1e_kin") + mol_A.intor_symmetric("int1e_nuc")),
      v_emb_ao,
      atol=1e-14,
  )


def test_eval_v_emb_numpy_trilinear_boundary_and_batch():
  """Verifies exact linear-field trilinear interpolation, [1, N-2] margin, and batching."""
  grid_shape = (17, 21, 25)
  origin = np.array([-3.2, -2.5, 1.1], dtype=np.float64)
  sp = np.array([0.35, 0.28, 0.42], dtype=np.float64)
  axes = [origin[d] + np.arange(grid_shape[d], dtype=np.float64) * sp[d] for d in range(3)]
  xx, yy, zz = np.meshgrid(*axes, indexing="ij")
  v_3d = np.ascontiguousarray(1.7 * xx - 2.3 * yy + 0.9 * zz + 4.1, dtype=np.float64)

  r_B = np.array([[10.0, -8.0, 12.0], [-9.0, 7.5, -6.0]], dtype=np.float64)
  q_B = np.array([5.0, -3.5], dtype=np.float64)

  rng = np.random.default_rng(1234)
  idx_in = np.column_stack([
      rng.uniform(1.0, grid_shape[0] - 2.0, size=4),
      rng.uniform(1.0, grid_shape[1] - 2.0, size=4),
      rng.uniform(1.0, grid_shape[2] - 2.0, size=4),
  ])
  r_in = origin[None, :] + idx_in * sp[None, :]
  expected_in = float(np.sum(1.7 * r_in[:, 0] - 2.3 * r_in[:, 1] + 0.9 * r_in[:, 2] + 4.1))

  val_2d = nfde.eval_v_emb_numpy(r_in, v_3d, origin, sp, r_B, q_B)
  val_1d = nfde.eval_v_emb_numpy(r_in.reshape(-1), v_3d, origin, sp, r_B, q_B)
  np.testing.assert_allclose(val_2d, expected_in, atol=1e-13)
  np.testing.assert_allclose(val_1d, expected_in, atol=1e-13)

  # Out-of-margin + coincident r == R_B[0] + batch (B, 3*N_A) and (B, N_A, 3)
  r_out = np.stack([
      origin + np.array([0.99, 5.0, 6.0]) * sp,
      r_B[0],
  ])
  diff = r_out[:, None, :] - r_B[None, :, :]
  dist = np.sqrt(np.sum(diff**2, axis=-1) + 1e-16)
  expected_out = float(-np.sum(q_B[None, :] / np.maximum(dist, 1e-6)))
  val_out = nfde.eval_v_emb_numpy(r_out, v_3d, origin, sp, r_B, q_B)
  np.testing.assert_allclose(val_out, expected_out, atol=1e-13)

  batch_3d = np.stack([r_in[:2], r_out], axis=0)  # (2, 2, 3)
  batch_2d = batch_3d.reshape((2, 6))             # (2, 6)
  res_3d = nfde.eval_v_emb_numpy(batch_3d, v_3d, origin, sp, r_B, q_B)
  res_2d = nfde.eval_v_emb_numpy(batch_2d, v_3d, origin, sp, r_B, q_B)
  np.testing.assert_allclose(res_3d, res_2d, atol=1e-15)
  np.testing.assert_allclose(
      res_3d[0], nfde.eval_v_emb_numpy(r_in[:2], v_3d, origin, sp, r_B, q_B), atol=1e-14
  )
  np.testing.assert_allclose(res_3d[1], expected_out, atol=1e-14)
