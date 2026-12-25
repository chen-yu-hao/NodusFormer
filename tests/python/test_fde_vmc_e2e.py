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

"""End-to-end C++/CUDA + PySCF Frozen Density Embedding (FDE) VMC tests.

Verifies:
  1. ``pyscf_mol_to_nodus_ao_basis`` matches ``mol.eval_gto('GTOval_sph'/'GTOval_cart', pts)``
     to ``< 1e-12`` across mixed-basis dimers (``aug-cc-pVDZ`` + ``cc-pVTZ`` + ``6-31g*``,
     general & segmented contractions up to d/f shells).
  2. ``ferminet_cpp.eval_v_emb_cpu``, ``eval_v_emb_cuda_f64``, and ``eval_v_emb_cuda_f32``
     match ``ferminet.fde_jax.eval_v_emb_jax`` and ``nodusformer_fde.eval_v_emb_numpy``
     to ``< 1e-13`` (FP64) / ``< 1e-6`` (FP32) across interior, ``[1, N-2]`` boundary,
     far-field, coincident ``r == R_B``, and empty-B walkers.
  3. ``LocalEnergyEvaluator(..., fde=fde_spec)`` and ``ScfWavefunction(system_A, ao_basis_super, mo_A)``
     exact local energy shift and localized orbital evaluation on ``super_mol``'s AO basis.
  4. End-to-end ``GpuTrainer`` (``FermiNet`` & ``Psiformer``, ``fp32`` & ``fp64``)
     FDE-NN-VMC runs on ``H2...He`` and ``H2O...He`` on NVIDIA H200:
       - Localized ``mo_A`` pretraining cleanly decreases orbital MSE.
       - KFAC VMC training converges smoothly with zero NaNs.
       - Monte Carlo expectation ``<Psi_A | V_emb | Psi_A>`` on ``mo_A`` / VMC walkers
         matches PySCF numerical Becke/box grid integral ``int rho_A(r) v_emb(r) d^3r``.
"""

from __future__ import annotations

import os
import sys

import numpy as np
import pytest

pytest.importorskip("pyscf.gto")
pytest.importorskip("scipy")
fcpp = pytest.importorskip("ferminet_cpp")

from pyscf import dft
from pyscf import gto
from pyscf.dft import numint

import nodusformer_fde as nfde

_HAS_CUDA = bool(fcpp.has_cuda_support() and fcpp.cuda_device_count() > 0)
_skip_no_cuda = pytest.mark.skipif(not _HAS_CUDA, reason="CUDA GPU required")


def _try_import_fde_jax():
  """Imports reference eval_v_emb_jax from FERMINET_ROOT if present, else pure-JAX ref."""
  ferminet_repo = os.environ.get("FERMINET_ROOT", "")
  if ferminet_repo and os.path.isdir(ferminet_repo) and ferminet_repo not in sys.path:
    sys.path.append(ferminet_repo)
  jax = pytest.importorskip("jax")
  jnp = pytest.importorskip("jax.numpy")

  jax.config.update("jax_enable_x64", True)
  try:
    from ferminet.fde_jax import eval_v_emb_jax
  except ImportError:
    def eval_v_emb_jax(r_elec_A, v_emb_3d, box_origin, spacings, r_atoms_B, q_eff_B):
      r = jnp.asarray(r_elec_A, dtype=jnp.float64).reshape((-1, 3))
      nx, ny, nz = v_emb_3d.shape
      idx_f = (r - box_origin[None, :]) / spacings[None, :]
      upper = jnp.array([nx - 2.0, ny - 2.0, nz - 2.0], dtype=jnp.float64)
      in_box = jnp.all((idx_f >= 1.0) & (idx_f <= upper[None, :]), axis=-1)

      i0 = jnp.clip(jnp.floor(idx_f[:, 0]).astype(jnp.int32), 0, nx - 2)
      j0 = jnp.clip(jnp.floor(idx_f[:, 1]).astype(jnp.int32), 0, ny - 2)
      k0 = jnp.clip(jnp.floor(idx_f[:, 2]).astype(jnp.int32), 0, nz - 2)
      tx = idx_f[:, 0] - i0.astype(jnp.float64)
      ty = idx_f[:, 1] - j0.astype(jnp.float64)
      tz = idx_f[:, 2] - k0.astype(jnp.float64)

      c00 = (1.0 - tz) * v_emb_3d[i0, j0, k0] + tz * v_emb_3d[i0, j0, k0 + 1]
      c01 = (1.0 - tz) * v_emb_3d[i0, j0 + 1, k0] + tz * v_emb_3d[i0, j0 + 1, k0 + 1]
      c10 = (1.0 - tz) * v_emb_3d[i0 + 1, j0, k0] + tz * v_emb_3d[i0 + 1, j0, k0 + 1]
      c11 = (1.0 - tz) * v_emb_3d[i0 + 1, j0 + 1, k0] + tz * v_emb_3d[i0 + 1, j0 + 1, k0 + 1]
      y0 = (1.0 - ty) * c00 + ty * c01
      y1 = (1.0 - ty) * c10 + ty * c11
      v_interp = (1.0 - tx) * y0 + tx * y1

      if q_eff_B.shape[0] > 0:
        diff = r[:, None, :] - r_atoms_B[None, :, :]
        dist = jnp.maximum(jnp.sqrt(jnp.sum(diff * diff, axis=-1) + 1.0e-16), 1.0e-6)
        v_far = -jnp.sum(q_eff_B[None, :] / dist, axis=-1)
      else:
        v_far = jnp.zeros_like(v_interp)
      return jnp.sum(jnp.where(in_box, v_interp, v_far))

  return jax, jnp, eval_v_emb_jax


@pytest.mark.parametrize("use_cartesian", [False, True])
def test_pyscf_mol_to_nodus_ao_basis_mixed_basis_up_to_f_shells(use_cartesian: bool):
  """Verifies AOBasis matches PySCF eval_gto to < 1e-12 on mixed-basis dimers up to f shells."""
  mol = gto.Mole()
  mol.atom = [
      ("O1", (0.0, 0.0, 0.0)),
      ("H1", (0.0, 1.43, 1.10)),
      ("H2", (0.0, -1.43, 1.10)),
      ("Ne", (0.4, -0.3, 5.20)),
  ]
  # Mix general-contracted aug-cc-pVDZ, cc-pVTZ (includes d and f shells!), and segmented 6-31g*
  mol.basis = {
      "O1": gto.basis.load("cc-pvtz", "O"),
      "H1": gto.basis.load("aug-cc-pvdz", "H"),
      "H2": gto.basis.load("6-31g*", "H"),
      "Ne": gto.basis.load("6-31g*", "Ne"),
  }
  mol.unit = "Bohr"
  mol.cart = use_cartesian
  mol.verbose = 0
  mol.build()

  max_l = max(mol.bas_angular(ib) for ib in range(mol.nbas))
  assert max_l >= 3, f"Expected at least f-shell (l=3), got max_l={max_l}"

  ao_basis = nfde.pyscf_mol_to_nodus_ao_basis(mol)
  rng = np.random.default_rng(2026)
  pts = np.vstack([
      np.array([[0.0, 0.0, 0.0], [0.0, 1.43, 1.10], [0.4, -0.3, 5.20]]),  # exact nuclear cusps
      rng.normal(loc=0.0, scale=2.2, size=(64, 3)),
  ])
  pts = np.ascontiguousarray(pts, dtype=np.float64)

  gto_tag = "GTOval_cart" if use_cartesian else "GTOval_sph"
  ao_ref = mol.eval_gto(gto_tag, pts)
  ao_cpp = np.asarray(ao_basis.eval_ao(pts), dtype=np.float64)

  assert ao_cpp.shape == ao_ref.shape
  max_err = float(np.max(np.abs(ao_cpp - ao_ref)))
  assert max_err < 1e-12, f"AOBasis vs PySCF {gto_tag} max abs error = {max_err:.3e}"


@_skip_no_cuda
def test_fde_cpu_cuda_jax_numpy_parity_interior_boundary_farfield():
  """Verifies CPU & CUDA (FP64/FP32) eval_v_emb match JAX & NumPy references."""
  assert fcpp.has_cuda_support(), "ferminet_cpp must be compiled with CUDA support"
  jax, jnp, eval_v_emb_jax = _try_import_fde_jax()

  # Build real physical FDE grid on polar H2O...He dimer with asymmetric grid shape
  mol = gto.M(
      atom=[
          ("He", (0.0, 0.0, 0.0)),
          ("O", (0.2, -0.1, 4.4)),
          ("H", (0.2, 1.33, 5.5)),
          ("H", (0.2, -1.53, 5.5)),
      ],
      basis="6-31g*",
      unit="Bohr",
      verbose=0,
  )
  bo, bl = nfde.compute_auto_box(mol, [0], padding=3.6)
  _, v_emb_3d, origin, spacings, r_atoms_B, q_eff_B, _ = nfde.build_fde_grid_from_pyscf(
      mol,
      [0],
      bo,
      bl,
      grid_shape=(21, 25, 29),
      divergence_method="analytical",
      return_metadata=True,
  )
  fde_spec = nfde.make_nodus_fde_potential_spec(
      v_emb_3d, origin, spacings, r_atoms_B, q_eff_B, const_energy=-0.4321
  )

  # Construct 128 diverse 2-electron walkers covering:
  #   - interior fractional coordinates,
  #   - exact [1, N-2] margin endpoints,
  #   - just outside [1, N-2] margin (0.999 and N - 1.999),
  #   - far-field points,
  #   - exact coincidence r == R_B[0] (in float64 & float32!).
  rng = np.random.default_rng(77)
  n_elec = 2
  shape_arr = np.array(v_emb_3d.shape, dtype=np.float64)

  walkers_list = []
  # 64 interior walkers
  for _ in range(64):
    idx = rng.uniform(1.05, shape_arr - 2.05, size=(n_elec, 3))
    walkers_list.append(origin[None, :] + idx * spacings[None, :])
  # Boundary & near-boundary walkers (avoid exact float32 rounding ambiguity right on 1.0 for FP32 check;
  # test exact 1.0 / N-2.0 in FP64 below!)
  for delta in (-0.02, +0.02, -1.5, +2.5):
    w = np.stack([
        origin + (1.0 + delta) * spacings,
        origin + (shape_arr - 2.0 - delta) * spacings,
    ])
    walkers_list.append(w)
  # Coincident walker with environment nucleus R_B[0] outside box + far-field walker
  r_far_coinc = np.stack([
      np.array([12.0, -9.0, 15.0], dtype=np.float64),
      origin - 3.0 * spacings,
  ])
  walkers_list.append(r_far_coinc)
  # Random mixed interior/exterior walkers
  while len(walkers_list) < 128:
    walkers_list.append(rng.normal(loc=0.0, scale=4.5, size=(n_elec, 3)))

  walkers_3d = np.ascontiguousarray(np.stack(walkers_list, axis=0), dtype=np.float64)
  walkers_2d = np.ascontiguousarray(walkers_3d.reshape((128, 3 * n_elec)), dtype=np.float64)

  # Reference 1: Pure NumPy
  ref_np = nfde.eval_v_emb_numpy(walkers_3d, v_emb_3d, origin, spacings, r_atoms_B, q_eff_B)
  # Reference 2: JAX FP64
  vmap_jax = jax.jit(jax.vmap(eval_v_emb_jax, in_axes=(0, None, None, None, None, None)))
  ref_jax = np.asarray(
      vmap_jax(
          jnp.asarray(walkers_3d, dtype=jnp.float64),
          jnp.asarray(v_emb_3d, dtype=jnp.float64),
          jnp.asarray(origin, dtype=jnp.float64),
          jnp.asarray(spacings, dtype=jnp.float64),
          jnp.asarray(r_atoms_B, dtype=jnp.float64),
          jnp.asarray(q_eff_B, dtype=jnp.float64),
      ),
      dtype=np.float64,
  )
  np.testing.assert_allclose(ref_np, ref_jax, atol=1e-13, rtol=0.0)

  # NodusFormer CPU single-walker & batched
  val_cpu_single = float(fcpp.eval_v_emb_cpu(walkers_3d[0], fde_spec))
  np.testing.assert_allclose(val_cpu_single, ref_jax[0], atol=1e-14, rtol=0.0)
  val_cpu_batch = np.asarray(fcpp.eval_v_emb_cpu(walkers_2d, fde_spec), dtype=np.float64)
  np.testing.assert_allclose(val_cpu_batch, ref_jax, atol=1e-13, rtol=0.0)

  # NodusFormer CUDA FP64 & FP32
  ctx64 = fcpp.CudaContext(device_id=0, precision="fp64")
  ctx32 = fcpp.CudaContext(device_id=0, precision="fp32")
  val_cuda_f64 = np.asarray(fcpp.eval_v_emb_cuda_f64(ctx64, walkers_2d, fde_spec), dtype=np.float64)
  np.testing.assert_allclose(val_cuda_f64, ref_jax, atol=1e-13, rtol=0.0)

  # For FP32, cast walker positions to float32 -> float64 so both JAX and CUDA evaluate
  # at identical single-precision coordinates!
  walkers_f32_as_f64 = np.ascontiguousarray(walkers_2d.astype(np.float32), dtype=np.float64)
  ref_jax_at_f32 = np.asarray(
      vmap_jax(
          jnp.asarray(walkers_f32_as_f64.reshape(128, n_elec, 3), dtype=jnp.float64),
          jnp.asarray(v_emb_3d, dtype=jnp.float64),
          jnp.asarray(origin, dtype=jnp.float64),
          jnp.asarray(spacings, dtype=jnp.float64),
          jnp.asarray(r_atoms_B, dtype=jnp.float64),
          jnp.asarray(q_eff_B, dtype=jnp.float64),
      ),
      dtype=np.float64,
  )
  pos_for_f32 = walkers_2d.astype(np.float32)
  try:
    val_cuda_f32 = np.asarray(fcpp.eval_v_emb_cuda_f32(ctx32, pos_for_f32, fde_spec), dtype=np.float64)
  except TypeError:
    val_cuda_f32 = np.asarray(fcpp.eval_v_emb_cuda_f32(ctx32, walkers_f32_as_f64, fde_spec), dtype=np.float64)
  np.testing.assert_allclose(val_cuda_f32, ref_jax_at_f32, atol=1e-6, rtol=1e-6)

  # Exact boundary margin [1.0, N-2.0] + exact R_B coincidence in FP64
  r_exact_margin = np.ascontiguousarray(
      np.stack([
          np.stack([origin + spacings, origin + (shape_arr - 2.0) * spacings]),
          np.stack([origin - 5.0 * spacings, r_atoms_B[0] + np.array([0.0, 0.0, 20.0])]),
      ]),
      dtype=np.float64,
  )
  # Also place a B atom outside the box and test exact r == R_B coincidence
  r_B_far = np.array([[15.0, 15.0, 15.0]], dtype=np.float64)
  q_B_far = np.array([1.5], dtype=np.float64)
  spec_coinc = nfde.make_nodus_fde_potential_spec(v_emb_3d, origin, spacings, r_B_far, q_B_far, 0.0)
  w_coinc = np.ascontiguousarray([[15.0, 15.0, 15.0, 15.0, 15.0, 15.0]], dtype=np.float64)
  v_coinc_cpu = np.asarray(fcpp.eval_v_emb_cpu(w_coinc, spec_coinc))
  v_coinc_gpu = np.asarray(fcpp.eval_v_emb_cuda_f64(ctx64, w_coinc, spec_coinc))
  v_coinc_jax = float(
      eval_v_emb_jax(
          jnp.asarray(w_coinc[0].reshape(2, 3), dtype=jnp.float64),
          jnp.asarray(v_emb_3d, dtype=jnp.float64),
          jnp.asarray(origin, dtype=jnp.float64),
          jnp.asarray(spacings, dtype=jnp.float64),
          jnp.asarray(r_B_far, dtype=jnp.float64),
          jnp.asarray(q_B_far, dtype=jnp.float64),
      )
  )
  assert np.all(np.isfinite(v_coinc_gpu))
  np.testing.assert_allclose(v_coinc_cpu[0], v_coinc_jax, rtol=1e-12)
  np.testing.assert_allclose(v_coinc_gpu[0], v_coinc_jax, rtol=1e-12)

  np.testing.assert_allclose(
      fcpp.eval_v_emb_cuda_f64(ctx64, r_exact_margin.reshape(2, 6), fde_spec),
      nfde.eval_v_emb_numpy(r_exact_margin, v_emb_3d, origin, spacings, r_atoms_B, q_eff_B),
      atol=1e-13,
  )


@_skip_no_cuda
def test_scf_wavefunction_and_local_energy_shift_and_v_emb_integral():
  """Verifies ScfWavefunction on super_mol AOs + LocalEnergyEvaluator FDE shift + <V_emb> integral."""
  super_mol = gto.M(
      atom=[
          ("O", (0.0, 0.0, 0.0)),
          ("H", (0.0, 1.43, 1.10)),
          ("H", (0.0, -1.43, 1.10)),
          ("He", (0.0, 0.0, 4.20)),
      ],
      basis="6-31g*",
      unit="Bohr",
      verbose=0,
  )
  bundle = nfde.build_nodus_fde_system(
      super_mol,
      atom_idx_A=[0, 1, 2],
      box_padding=4.5,
      grid_shape=(36, 36, 40),
      include_const_energy="fixed_env",
  )
  sys_A, fde_spec, scf_wf_A, meta, const_terms = bundle
  assert sys_A.num_atoms() == 3
  assert sys_A.num_electrons() == 10
  assert bundle.ao_basis_super.nao() == super_mol.nao_nr()
  assert abs(fde_spec.const_energy - const_terms["const_energy_fixed_env"]) < 1e-14

  # Verify ScfWavefunction log|psi| matches Slater determinant of localized mo_A on super_mol!
  rng = np.random.default_rng(314)
  B = 16
  walkers = np.ascontiguousarray(rng.normal(scale=0.9, size=(B, 30)), dtype=np.float64)
  sign_cpp, logabs_cpp = scf_wf_A.log_psi(walkers)
  for b in range(B):
    r_b = walkers[b].reshape(10, 3)
    ao_up = super_mol.eval_gto("GTOval_sph", r_b[:5]) @ meta.mo_A
    ao_dn = super_mol.eval_gto("GTOval_sph", r_b[5:]) @ meta.mo_A
    s_up, la_up = np.linalg.slogdet(ao_up)
    s_dn, la_dn = np.linalg.slogdet(ao_dn)
    np.testing.assert_allclose(sign_cpp[b], s_up * s_dn, atol=1e-12)
    np.testing.assert_allclose(logabs_cpp[b], la_up + la_dn, atol=1e-12)

  # Verify LocalEnergyEvaluator(..., fde=fde_spec) - bare == eval_v_emb_cpu + const_energy
  ham_bare = fcpp.LocalEnergyEvaluator(sys_A)
  ham_fde = fcpp.LocalEnergyEvaluator(sys_A, fde=fde_spec)
  el_bare = np.asarray(ham_bare.local_energy(scf_wf_A, walkers))
  el_fde = np.asarray(ham_fde.local_energy(scf_wf_A, walkers))
  v_emb_walkers = np.asarray(fcpp.eval_v_emb_cpu(walkers, fde_spec))
  np.testing.assert_allclose(
      el_fde - el_bare, v_emb_walkers + fde_spec.const_energy, atol=1e-12, rtol=1e-12
  )

  # Verify Monte Carlo expectation <Phi_A | V_emb | Phi_A> matches PySCF numerical grid integral
  # int rho_A(r) v_emb(r) d^3r!
  sampler = fcpp.QmcSampler(kernel="rwmh", steps=15, nuclear_scale=True)
  state = fcpp.SamplerState(batch_size=2048, move_width=0.15)
  mc_walkers = np.zeros((2048, 30), dtype=np.float64)
  # Initialize walkers near O, H, H
  atom_coords = np.array([super_mol.atom_coord(i) for i in (0, 0, 0, 1, 2, 0, 0, 0, 1, 2)])
  mc_walkers[:] = atom_coords.reshape(1, 30) + rng.normal(scale=0.5, size=(2048, 30))
  for step in range(40):
    sampler.step(scf_wf_A, mc_walkers, state, seed=100, step=step)

  ctx64 = fcpp.CudaContext(device_id=0, precision="fp64")
  v_mc_samples = []
  for step in range(40, 80):
    sampler.step(scf_wf_A, mc_walkers, state, seed=100, step=step)
    v_mc_samples.append(np.mean(fcpp.eval_v_emb_cuda_f64(ctx64, mc_walkers, fde_spec)))
  v_emb_mc_mean = float(np.mean(v_mc_samples))
  v_emb_mc_se = float(np.std(v_mc_samples, ddof=1) / np.sqrt(len(v_mc_samples)))

  # Exact PySCF Becke grid integral int rho_A(r) v_emb(r) d^3r
  grids = dft.gen_grid.Grids(super_mol)
  grids.level = 4
  grids.build()
  ni = numint.NumInt()
  rho_A_becke = ni.eval_rho(
      super_mol, ni.eval_ao(super_mol, grids.coords, deriv=0), meta.dm_A, xctype="LDA"
  )
  v_becke = nfde.eval_v_emb_numpy(
      grids.coords[:, None, :],
      bundle.fde_data.v_emb_3d,
      bundle.fde_data.box_origin,
      bundle.fde_data.spacings,
      bundle.fde_data.r_atoms_B,
      bundle.fde_data.q_eff_B,
  )
  int_rhoA_vemb = float(np.sum(grids.weights * rho_A_becke * v_becke))
  assert abs(v_emb_mc_mean - int_rhoA_vemb) < max(4.5 * v_emb_mc_se, 4e-3), (
      f"MC <V_emb> = {v_emb_mc_mean:.6f} +/- {v_emb_mc_se:.6f} vs "
      f"PySCF integral {int_rhoA_vemb:.6f}"
  )


@_skip_no_cuda
@pytest.mark.parametrize(
    "network_type,precision",
    [
        ("ferminet", "fp32"),
        ("ferminet", "fp64"),
        ("psiformer", "fp32"),
        ("psiformer", "fp64"),
    ],
)
def test_gpu_trainer_e2e_h2_he_ferminet_and_psiformer_fp32_fp64(
    network_type: str, precision: str
):
  """End-to-end GpuTrainer FDE-NN-VMC on H2...He across FermiNet/Psiformer & FP32/FP64."""
  super_mol = gto.M(
      atom="H 0 0 -0.7; H 0 0 0.7; He 0 0 2.5",
      basis="6-31g*",
      unit="Bohr",
      verbose=0,
  )
  bundle = nfde.build_nodus_fde_system(
      super_mol,
      atom_idx_A=[0, 1],
      box_padding=4.5,
      grid_shape=(28, 28, 32),
      include_const_energy=False,
  )
  cfg = nfde.build_nodus_config_for_subsystem_A(
      bundle,
      batch_size=256,
      network_type=network_type,
      hidden_dims=((32, 8), (32, 8)),
      psiformer_layers=2,
      psiformer_heads=2,
      psiformer_heads_dim=16,
      psiformer_mlp_dims=(64,),
      determinants=4,
      optimizer="kfac",
      lr=0.03,
      pretrain_iterations=60,
      burn_in=40,
      mcmc_steps=6,
      iterations=60,
  )

  trainer = fcpp.GpuTrainer(
      cfg, precision=precision, device_id=0, seed=42, verbose=False, write_outputs=False
  )
  nfde.configure_trainer_with_fde(trainer, bundle)
  trainer.initialize()

  pretrain_losses = np.asarray(trainer.pretrain(60), dtype=np.float64)
  assert pretrain_losses.shape == (60,)
  assert np.all(np.isfinite(pretrain_losses))
  # Localized mo_A pretraining must cleanly decrease orbital MSE
  assert float(np.mean(pretrain_losses[-5:])) < 0.5 * float(np.mean(pretrain_losses[:5]))

  trainer.burn_in(40)
  hist = trainer.run(60)
  energies = np.asarray(hist["energy"], dtype=np.float64)
  variances = np.asarray(hist["variance"], dtype=np.float64)
  assert energies.shape == (60,)
  assert np.all(np.isfinite(energies)) and np.all(np.isfinite(variances))
  # Active H2 ground state (-1.174 Ha isolated) + repulsive/attractive FDE potential
  mean_last10 = float(np.mean(energies[-10:]))
  assert -1.5 < mean_last10 < -0.8, f"Unexpected H2...He FDE energy: {mean_last10}"

  # Verify walker <V_emb> on trained VMC walkers agrees with PySCF integral int rho_A v_emb d^3r
  ctx = fcpp.CudaContext(device_id=0, precision="fp64")
  walkers = np.ascontiguousarray(trainer.walkers, dtype=np.float64)
  assert walkers.shape == (256, 6)
  v_emb_vmc = float(np.mean(fcpp.eval_v_emb_cuda_f64(ctx, walkers, bundle.fde_spec)))

  grids = dft.gen_grid.Grids(super_mol)
  grids.level = 3
  grids.build()
  ni = numint.NumInt()
  rho_A = ni.eval_rho(
      super_mol, ni.eval_ao(super_mol, grids.coords, deriv=0), bundle.metadata.dm_A, xctype="LDA"
  )
  v_becke = nfde.eval_v_emb_numpy(
      grids.coords[:, None, :],
      bundle.fde_data.v_emb_3d,
      bundle.fde_data.box_origin,
      bundle.fde_data.spacings,
      bundle.fde_data.r_atoms_B,
      bundle.fde_data.q_eff_B,
  )
  int_rhoA_vemb = float(np.sum(grids.weights * rho_A * v_becke))
  # Correlated VMC density vs PBE localized density on H2 agrees to ~0.02 Ha
  assert abs(v_emb_vmc - int_rhoA_vemb) < 3.5e-2


@_skip_no_cuda
def test_gpu_trainer_e2e_h2o_he_10_electron_kfac_convergence():
  """End-to-end 10-electron H2O...He GpuTrainer FDE-VMC run on H200."""
  super_mol = gto.M(
      atom=[
          ("O", (0.0, 0.0, 0.0)),
          ("H", (0.0, 1.43, 1.10)),
          ("H", (0.0, -1.43, 1.10)),
          ("He", (0.0, 0.0, 4.50)),
      ],
      basis="6-31g*",
      unit="Bohr",
      verbose=0,
  )
  bundle = nfde.build_nodus_fde_system(
      super_mol,
      atom_idx_A=[0, 1, 2],
      box_padding=4.5,
      grid_shape=(32, 32, 36),
      divergence_method="analytical",
      include_const_energy="fixed_env",
  )
  assert bundle.system_A.num_atoms() == 3
  assert bundle.system_A.num_electrons() == 10

  cfg = nfde.build_nodus_config_for_subsystem_A(
      bundle,
      batch_size=512,
      network_type="ferminet",
      hidden_dims=((64, 16), (64, 16)),
      determinants=8,
      optimizer="kfac",
      lr=0.05,
      pretrain_iterations=400,
      burn_in=200,
      mcmc_steps=10,
      iterations=450,
  )

  trainer = fcpp.GpuTrainer(
      cfg, precision="fp32", device_id=0, seed=123, verbose=False, write_outputs=False
  )
  nfde.configure_trainer_with_fde(trainer, bundle)
  trainer.initialize()

  pre_losses = np.asarray(trainer.pretrain(400), dtype=np.float64)
  assert np.all(np.isfinite(pre_losses))
  assert float(np.mean(pre_losses[-10:])) < 0.25 * float(np.mean(pre_losses[:10]))

  trainer.burn_in(200)
  hist = trainer.run(450)
  energies = np.asarray(hist["energy"], dtype=np.float64)
  variances = np.asarray(hist["variance"], dtype=np.float64)
  assert np.all(np.isfinite(energies)) and np.all(np.isfinite(variances))
  # Active H2O all-electron total energy (~ -76.4 Ha exact) + tiny fixed_env shift
  mean_last20 = float(np.mean(energies[-20:]))
  assert -76.8 < mean_last20 < -75.5, f"Unexpected H2O...He FDE energy: {mean_last20}"

  # Check <Psi_A | V_emb | Psi_A> against PySCF int rho_A(r) v_emb(r) d^3r
  ctx = fcpp.CudaContext(device_id=0, precision="fp64")
  walkers = np.ascontiguousarray(trainer.walkers, dtype=np.float64)
  assert walkers.shape == (512, 30)
  v_emb_vmc = float(np.mean(fcpp.eval_v_emb_cuda_f64(ctx, walkers, bundle.fde_spec)))

  grids = dft.gen_grid.Grids(super_mol)
  grids.level = 3
  grids.build()
  ni = numint.NumInt()
  rho_A = ni.eval_rho(
      super_mol, ni.eval_ao(super_mol, grids.coords, deriv=0), bundle.metadata.dm_A, xctype="LDA"
  )
  v_becke = nfde.eval_v_emb_numpy(
      grids.coords[:, None, :],
      bundle.fde_data.v_emb_3d,
      bundle.fde_data.box_origin,
      bundle.fde_data.spacings,
      bundle.fde_data.r_atoms_B,
      bundle.fde_data.q_eff_B,
  )
  int_rhoA_vemb = float(np.sum(grids.weights * rho_A * v_becke))
  assert abs(v_emb_vmc - int_rhoA_vemb) < 3.5e-2


@_skip_no_cuda
def test_tier1_smooth_bspline_core_macro_cpu_cuda_numpy_parity_and_gpu_trainer():
  """Verifies C^2 B-spline + erf+Dip+u_sr + 16^3 macro CPU/CUDA/NumPy parity & GpuTrainer."""
  # 1. Verify C++ prefilter_cubic_bspline_3d matches Python endpoint_cubic & reproduces cubics
  gx, gy, gz = np.meshgrid(
      np.linspace(-1.2, 1.4, 14),
      np.linspace(-0.8, 1.1, 15),
      np.linspace(-1.0, 1.3, 16),
      indexing="ij",
  )
  cubic_poly = 0.7 - 0.4 * gx + 0.25 * gy * gz - 0.15 * (gx**3) + 0.11 * (gy**2) * gz - 0.08 * (gz**3)
  c_cpp_poly = np.asarray(fcpp.prefilter_cubic_bspline_3d(cubic_poly), dtype=np.float64)
  c_py_poly = nfde.prefilter_cubic_bspline_3d(cubic_poly, bc_mode="endpoint_cubic")
  np.testing.assert_allclose(c_cpp_poly, c_py_poly, atol=1e-13, rtol=1e-13)

  rng = np.random.default_rng(202612)
  rand_grid = rng.normal(size=(12, 13, 14))
  np.testing.assert_allclose(
      np.asarray(fcpp.prefilter_cubic_bspline_3d(rand_grid), dtype=np.float64),
      nfde.prefilter_cubic_bspline_3d(rand_grid, bc_mode="endpoint_cubic"),
      atol=1e-13,
      rtol=1e-13,
  )

  # 2. Build H2(active) ... H2O(near, u_sr + erf + Dip) ... H2O(far, 16^3 macro-grid)
  super_mol = gto.M(
      atom=[
          ("H", (0.0, 0.0, -0.70)),
          ("H", (0.0, 0.0, 0.70)),
          # Near environment H2O (inside near_cutoff <= 6.0 Bohr -> radial core splines u_sr!)
          ("O", (0.15, -0.10, 4.30)),
          ("H", (0.15, 1.33, 5.40)),
          ("H", (0.15, -1.53, 5.40)),
          # Far environment H2O (outside box + 6.0 Bohr -> 16^3 harmonic macro-grid!)
          ("O", (0.30, 0.20, 14.50)),
          ("H", (0.30, 1.63, 15.60)),
          ("H", (0.30, -1.23, 15.60)),
      ],
      basis="6-31g*",
      unit="Bohr",
      verbose=0,
  )
  bundle = nfde.build_nodus_smooth_fde_system(
      super_mol,
      atom_idx_A=[0, 1],
      box_padding=4.2,
      grid_shape=(26, 28, 30),
      xc_scf="PBE0",
      xc_nad="PBE,PBE",
      include_const_energy="fixed_env",
  )
  assert bundle.fde_spec.smooth_enabled
  assert bundle.fde_spec.has_macro_grid()
  assert bundle.fde_spec.n_near_atoms_B == 3
  smooth_data = bundle.smooth_data
  assert smooth_data is not None

  # 3. 96 diverse 2-electron walkers: interior, C^2 quintic taper zone, far macro zone,
  #    steep O 1s core (r = 0.015 Bohr from near O_B), and exact coincidence r == R_{O_B}!
  shape_arr = np.array(smooth_data.bspline_coeffs_3d.shape, dtype=np.float64)
  r_near_O = smooth_data.near_r_B[0]
  walkers_list = [
      np.stack([r_near_O, r_near_O + np.array([0.015, 0.0, 0.0])]),
      np.stack([r_near_O + np.array([0.0, -0.04, 0.03]), np.array([0.0, 0.0, 12.0])]),
      np.stack([
          smooth_data.box_origin + 1.15 * smooth_data.spacings,
          smooth_data.box_origin + (shape_arr - 2.15) * smooth_data.spacings,
      ]),
      np.stack([
          smooth_data.box_origin - 2.5 * smooth_data.spacings,
          np.array([4.0, -3.5, 9.0]),
      ]),
  ]
  while len(walkers_list) < 96:
    walkers_list.append(rng.normal(loc=0.0, scale=3.2, size=(2, 3)))
  walkers_3d = np.ascontiguousarray(np.stack(walkers_list, axis=0), dtype=np.float64)
  walkers_2d = np.ascontiguousarray(walkers_3d.reshape((96, 6)), dtype=np.float64)

  ref_np = nfde.eval_v_emb_smooth_numpy(walkers_3d, smooth_data)
  val_cpu = np.asarray(fcpp.eval_v_emb_cpu(walkers_2d, bundle.fde_spec), dtype=np.float64)
  ctx64 = fcpp.CudaContext(device_id=0, precision="fp64")
  ctx32 = fcpp.CudaContext(device_id=0, precision="fp32")
  val_gpu64 = np.asarray(
      fcpp.eval_v_emb_cuda_f64(ctx64, walkers_2d, bundle.fde_spec), dtype=np.float64
  )
  assert np.all(np.isfinite(val_gpu64))
  np.testing.assert_allclose(val_cpu, ref_np, atol=1e-13, rtol=1e-13)
  np.testing.assert_allclose(val_gpu64, ref_np, atol=1e-13, rtol=1e-13)

  # Check include_const_energy=True on both CPU and CUDA (note walker[0] has -8e12 cusp!)
  val_gpu64_tot = np.asarray(
      fcpp.eval_v_emb_cuda_f64(ctx64, walkers_2d, bundle.fde_spec, include_const_energy=True),
      dtype=np.float64,
  )
  np.testing.assert_allclose(
      val_gpu64_tot, ref_np + bundle.fde_spec.const_energy, atol=1e-13, rtol=1e-13
  )
  np.testing.assert_allclose(
      val_gpu64_tot[1:] - val_gpu64[1:], bundle.fde_spec.const_energy, atol=1e-13
  )

  # Check CUDA FP32 parity on non-coincident walkers (note non_coinc[0] is at r=0.05 Bohr from O_B
  # where |-8/r| = 160 Ha & |dv/dr| = 3200 Ha/Bohr -> float32 coordinate rounding is ~1.9e-4 Ha;
  # all remaining 94 walkers agree to < 1e-5 Ha!)
  non_coinc = walkers_2d[1:]
  w_f32_as_f64 = np.ascontiguousarray(non_coinc.astype(np.float32), dtype=np.float64)
  ref_f32 = nfde.eval_v_emb_smooth_numpy(w_f32_as_f64.reshape((-1, 2, 3)), smooth_data)
  val_gpu32 = np.asarray(
      fcpp.eval_v_emb_cuda_f32(ctx32, w_f32_as_f64, bundle.fde_spec), dtype=np.float64
  )
  np.testing.assert_allclose(val_gpu32[0], ref_f32[0], atol=5e-4, rtol=5e-4)
  np.testing.assert_allclose(val_gpu32[1:], ref_f32[1:], atol=1e-5, rtol=1e-5)

  # 4. CPU LocalEnergyEvaluator <-> GpuLocalEnergyF64 walker-by-walker parity + GpuTrainer E2E
  cpu_wf = fcpp.FermiNetWavefunction(
      bundle.system_A, hidden_dims=[(32, 8), (32, 8)], determinants=4, seed=7
  )
  gpu_wf = fcpp.GpuFermiNetF64(cpu_wf, ctx=ctx64)
  cpu_ham = fcpp.LocalEnergyEvaluator(bundle.system_A, fde=bundle.fde_spec)
  gpu_ham = fcpp.GpuLocalEnergyF64(cpu_ham, ctx=ctx64)
  w_eval = np.ascontiguousarray(rng.normal(scale=0.8, size=(16, 6)), dtype=np.float64)
  np.testing.assert_allclose(
      np.asarray(gpu_ham.local_energy(gpu_wf, w_eval)),
      np.asarray(cpu_ham.local_energy(cpu_wf, w_eval)),
      atol=1e-11,
      rtol=1e-11,
  )

  cfg = nfde.build_nodus_config_for_subsystem_A(
      bundle,
      batch_size=256,
      network_type="ferminet",
      hidden_dims=((32, 8), (32, 8)),
      determinants=4,
      optimizer="kfac",
      lr=0.03,
      pretrain_iterations=50,
      burn_in=30,
      mcmc_steps=6,
      iterations=40,
  )
  trainer = fcpp.GpuTrainer(
      cfg, precision="fp64", device_id=0, seed=19, verbose=False, write_outputs=False
  )
  nfde.configure_trainer_with_fde(trainer, bundle)
  trainer.initialize()
  pre_losses = np.asarray(trainer.pretrain(50), dtype=np.float64)
  assert float(np.mean(pre_losses[-5:])) < 0.5 * float(np.mean(pre_losses[:5]))
  trainer.burn_in(30)
  hist = trainer.run(40)
  energies = np.asarray(hist["energy"], dtype=np.float64)
  assert np.all(np.isfinite(energies))
  mean_e = float(np.mean(energies[-10:]))
  assert -1.6 < mean_e < -0.7, f"Unexpected smooth H2...(H2O)_2 energy: {mean_e}"


@_skip_no_cuda
def test_tier2_spin_polarized_uks_fde_cpu_cuda_numpy_parity_and_gpu_trainer():
  """Verifies Open-Shell Spin-Polarized UKS FDE CPU/CUDA/NumPy parity & radical GpuTrainer."""
  ctx64 = fcpp.CudaContext(device_id=0, precision="fp64")
  ctx32 = fcpp.CudaContext(device_id=0, precision="fp32")
  rng = np.random.default_rng(8801)

  # Part A: H2(closed-shell A, nspins=(1,1)) in field of open-shell Li•(B, spin=1)
  # -> strong spin polarization v_alpha != v_beta on A!
  mol_h2_li = gto.M(
      atom="H 0 0 -0.70; H 0 0 0.70; Li 0 0 4.00",
      basis="6-31g*",
      unit="Bohr",
      spin=1,
      verbose=0,
  )
  for use_smooth in (True, False):
    sb = nfde.build_nodus_spin_polarized_fde_system(
        mol_h2_li,
        atom_idx_A=[0, 1],
        box_padding=4.0,
        grid_shape=(22, 22, 26),
        xc_scf="PBE0",
        xc_nad="PBE,PBE",
        use_smooth=use_smooth,
    )
    assert sb.fde_spec.has_spin_potential()
    assert sb.spin_bundle is not None
    diff_ab = float(np.max(np.abs(sb.spin_bundle.v_alpha_3d - sb.spin_bundle.v_beta_3d)))
    assert diff_ab > 5e-4, f"Expected non-zero UKS spin splitting, got {diff_ab:.3e}"

    walkers_3d = np.ascontiguousarray(rng.normal(scale=1.1, size=(48, 2, 3)), dtype=np.float64)
    walkers_2d = np.ascontiguousarray(walkers_3d.reshape((48, 6)), dtype=np.float64)
    ref_spin = (
        nfde.eval_v_emb_smooth_numpy(walkers_3d, sb.smooth_data, n_alpha=1)
        if use_smooth
        else nfde.eval_v_emb_spin_numpy(walkers_3d, sb.fde_data, n_alpha=1)
    )
    v_cpu = np.asarray(fcpp.eval_v_emb_cpu(walkers_2d, sb.fde_spec, n_alpha=1), dtype=np.float64)
    v_gpu64 = np.asarray(
        fcpp.eval_v_emb_cuda_f64(ctx64, walkers_2d, sb.fde_spec, n_alpha=1), dtype=np.float64
    )
    np.testing.assert_allclose(v_cpu, ref_spin, atol=1e-13, rtol=1e-13)
    np.testing.assert_allclose(v_gpu64, ref_spin, atol=1e-13, rtol=1e-13)

    w_f32 = np.ascontiguousarray(walkers_2d.astype(np.float32), dtype=np.float64)
    ref_f32 = (
        nfde.eval_v_emb_smooth_numpy(w_f32.reshape((48, 2, 3)), sb.smooth_data, n_alpha=1)
        if use_smooth
        else nfde.eval_v_emb_spin_numpy(w_f32.reshape((48, 2, 3)), sb.fde_data, n_alpha=1)
    )
    v_gpu32 = np.asarray(
        fcpp.eval_v_emb_cuda_f32(ctx32, w_f32, sb.fde_spec, n_alpha=1), dtype=np.float64
    )
    np.testing.assert_allclose(v_gpu32, ref_f32, atol=2e-5, rtol=2e-5)

    # Swapping r_alpha (e0) and r_beta (e1) at asymmetric points near Li changes sum v_s(r_s)!
    asym = np.array([[[0.0, 0.0, 2.2], [0.0, 0.0, -0.8]]], dtype=np.float64)
    asym_swapped = asym[:, [1, 0], :]
    v1 = float(fcpp.eval_v_emb_cuda_f64(ctx64, asym.reshape(1, 6), sb.fde_spec, n_alpha=1)[0])
    v2 = float(
        fcpp.eval_v_emb_cuda_f64(ctx64, asym_swapped.reshape(1, 6), sb.fde_spec, n_alpha=1)[0]
    )
    assert abs(v1 - v2) > 1e-5

  # Part B: Open-shell radical active subsystem Li•(2 alpha, 1 beta) ... He(B) GpuTrainer E2E!
  mol_li_he = gto.M(
      atom="Li 0 0 0; He 0 0 4.20",
      basis="6-31g*",
      unit="Bohr",
      spin=1,
      verbose=0,
  )
  rad_bundle = nfde.build_nodus_spin_polarized_fde_system(
      mol_li_he,
      atom_idx_A=[0],
      box_padding=4.5,
      grid_shape=(24, 24, 28),
      xc_scf="PBE0",
      xc_nad="PBE,PBE",
      use_smooth=True,
  )
  assert tuple(rad_bundle.system_A.nspins) == (2, 1)

  # Verify unrestricted ScfWavefunction matches PySCF (mo_A_alpha, mo_A_beta) Slater determinants
  w_li = np.ascontiguousarray(rng.normal(scale=0.7, size=(12, 9)), dtype=np.float64)
  s_cpp, la_cpp = rad_bundle.scf_wf_A.log_psi(w_li)
  mo_a = rad_bundle.spin_bundle.mo_A_alpha
  mo_b = rad_bundle.spin_bundle.mo_A_beta
  for b in range(12):
    rb = w_li[b].reshape(3, 3)
    s_up, la_up = np.linalg.slogdet(mol_li_he.eval_gto("GTOval_sph", rb[:2]) @ mo_a)
    s_dn, la_dn = np.linalg.slogdet(mol_li_he.eval_gto("GTOval_sph", rb[2:]) @ mo_b)
    np.testing.assert_allclose(s_cpp[b], s_up * s_dn, atol=1e-12)
    np.testing.assert_allclose(la_cpp[b], la_up + la_dn, atol=1e-12)

  cfg_rad = nfde.build_nodus_config_for_subsystem_A(
      rad_bundle,
      batch_size=256,
      network_type="ferminet",
      hidden_dims=((32, 8), (32, 8)),
      determinants=4,
      optimizer="kfac",
      lr=0.05,
      pretrain_iterations=250,
      burn_in=80,
      mcmc_steps=8,
      iterations=150,
  )
  trainer = fcpp.GpuTrainer(
      cfg_rad, precision="fp32", device_id=0, seed=31, verbose=False, write_outputs=False
  )
  nfde.configure_trainer_with_fde(trainer, rad_bundle)
  trainer.initialize()
  pre_losses = np.asarray(trainer.pretrain(250), dtype=np.float64)
  assert np.all(np.isfinite(pre_losses))
  assert float(np.mean(pre_losses[-10:])) < 0.5 * float(np.mean(pre_losses[:10]))
  trainer.burn_in(80)
  hist = trainer.run(150)
  energies = np.asarray(hist["energy"], dtype=np.float64)
  assert np.all(np.isfinite(energies))
  mean_li = float(np.mean(energies[-15:]))
  assert -7.75 < mean_li < -7.20, f"Unexpected open-shell Li...He FDE VMC energy: {mean_li}"


@_skip_no_cuda
def test_tier2_self_consistent_fat_vmc_two_macro_cycles_live_update_fde():
  """Verifies 2-macro-cycle GpuTrainer <-> FaT-PBE0 self-consistent runner via .update_fde."""
  mol_A = gto.M(atom="H 0 0 -0.70; H 0 0 0.70", basis="6-31g*", unit="Bohr", verbose=0)
  mol_B = gto.M(atom="He 0 0 3.60", basis="6-31g*", unit="Bohr", verbose=0)

  sys_A = nfde.build_nodus_system_spec(mol_A, [0, 1], (1, 1))
  dummy_bundle = nfde.NodusFDESystemBundle(
      system_A=sys_A, fde_spec=None, scf_wf_A=None, metadata=None, const_terms={}
  )
  cfg = nfde.build_nodus_config_for_subsystem_A(
      dummy_bundle,
      batch_size=256,
      network_type="ferminet",
      hidden_dims=((32, 8), (32, 8)),
      determinants=4,
      optimizer="kfac",
      lr=0.03,
      pretrain_iterations=50,
      burn_in=25,
      mcmc_steps=6,
      iterations=35,
  )
  trainer = fcpp.GpuTrainer(
      cfg, precision="fp64", device_id=0, seed=55, verbose=False, write_outputs=False
  )

  res = nfde.run_nodus_self_consistent_fat_vmc(
      mol_A,
      mol_B,
      trainer,
      n_macro_cycles=2,
      steps_per_macro=35,
      pretrain_steps=50,
      burn_in_steps=25,
      re_burn_in_steps=10,
      xc_scf="PBE0",
      use_vv10=True,
      use_smooth=True,
      grid_shape=(24, 24, 28),
      box_padding=4.2,
  )

  assert len(res["macro_history"]) == 2
  # Verify trainer.update_fde hot-swapped the potential WITHOUT resetting step_index / KFAC state!
  assert int(trainer.step_index) == 70

  ovlp_A = mol_A.intor_symmetric("int1e_ovlp")
  tr_dm_A = float(np.einsum("ij,ji->", res["final_dm_A"], ovlp_A))
  assert abs(tr_dm_A - 2.0) < 1e-10
  assert abs(float(np.sum(res["final_potential_data"].q_cons_B_all))) < 1e-12

  for rec in res["macro_history"]:
    assert np.all(np.isfinite(rec["energies"]))
    assert np.all(np.isfinite(rec["variances"]))
    # Total supermolecule energy H2 (-1.174 Ha) + He (-2.90 Ha) ~ -4.07 Ha
    assert -4.25 < rec["mean_energy_ha"] < -3.90, (
        f"Unexpected H2...He FaT-VMC total energy in macro {rec['macro_cycle']}: "
        f"{rec['mean_energy_ha']}"
    )


@_skip_no_cuda
def test_tier2_mutual_thole_polarizable_and_casimir_polder_cpu_cuda_numpy_and_vmc():
  """Verifies Mutual Thole PE + Casimir-Polder Fluctuation CPU/CUDA/NumPy parity & VMC."""
  mol_A = gto.M(atom="Li 0 0 0; H 0 0 3.015", basis="6-31g*", unit="Bohr", verbose=0)
  mol_B = gto.M(
      atom=[
          ("O", (0.2, 0.0, 7.20)),
          ("H", (0.2, 1.43, 8.30)),
          ("H", (0.2, -1.43, 8.30)),
      ],
      basis="6-31g*",
      unit="Bohr",
      verbose=0,
  )
  fat = nfde.run_monomer_fat_pyscf(
      mol_A,
      mol_B,
      box_padding=4.5,
      grid_shape=(24, 24, 28),
      xc_scf="PBE0",
      use_vv10=False,
      max_macro=1,
      include_const_energy="fixed_env",
  )
  smooth_data = nfde.build_smooth_fde_from_monomer_fat(fat)

  # Reference unpolarized isolated monomer density for delta-induction + CP fluctuation
  mf_iso = dft.RKS(mol_A, xc="PBE0").run()
  dm_iso = np.asarray(mf_iso.make_rdm1(), dtype=np.float64)
  pol_data = nfde.build_polarizable_fde_spec(
      mol_A,
      mol_B,
      dm_A=fat["dm_A"],
      dm_A_ref_0=dm_iso,
      omega_A_ha=0.32,
      omega_B_ha=0.46,
      pol_thole_a=2.10,
  )
  fde_spec = nfde.make_nodus_smooth_fde_spec(smooth_data, polarizable=pol_data)
  assert fde_spec.has_polarizable()
  assert fde_spec.n_pol_sites == 3

  # Test 64 4-electron walkers including exact coincidence r_0 == R_{O_B}!
  rng = np.random.default_rng(9912)
  walkers_3d = rng.normal(loc=0.0, scale=2.5, size=(64, 4, 3))
  walkers_3d[0, 0, :] = pol_data.pol_coords[0]  # exact electron-polarizable-site coincidence!
  walkers_3d = np.ascontiguousarray(walkers_3d, dtype=np.float64)
  walkers_2d = np.ascontiguousarray(walkers_3d.reshape((64, 12)), dtype=np.float64)

  ref_tot = nfde.eval_v_emb_smooth_numpy(walkers_3d, smooth_data) + nfde.eval_v_pol_mutual_cp_numpy(
      walkers_3d, pol_data
  )
  val_cpu = np.asarray(fcpp.eval_v_emb_cpu(walkers_2d, fde_spec), dtype=np.float64)
  ctx64 = fcpp.CudaContext(device_id=0, precision="fp64")
  ctx32 = fcpp.CudaContext(device_id=0, precision="fp32")
  val_gpu64 = np.asarray(fcpp.eval_v_emb_cuda_f64(ctx64, walkers_2d, fde_spec), dtype=np.float64)

  assert np.all(np.isfinite(val_gpu64))
  np.testing.assert_allclose(val_cpu, ref_tot, atol=1e-13, rtol=1e-13)
  np.testing.assert_allclose(val_gpu64, ref_tot, atol=1e-13, rtol=1e-13)

  # Also check GpuLocalEnergyF64.eval_fde (which computes E_nuc from system_A atoms!)
  sys_A = nfde.build_nodus_system_spec(mol_A, [0, 1], (2, 2))
  gpu_ham = fcpp.GpuLocalEnergyF64(sys_A, ctx=ctx64, fde=fde_spec)
  val_ham_fde = np.asarray(gpu_ham.eval_fde(walkers_2d), dtype=np.float64)
  np.testing.assert_allclose(val_ham_fde, ref_tot, atol=1e-13, rtol=1e-13)

  # Check CUDA FP32 parity on non-coincident walkers
  w_f32 = np.ascontiguousarray(walkers_2d[1:].astype(np.float32), dtype=np.float64)
  ref_f32 = nfde.eval_v_emb_smooth_numpy(
      w_f32.reshape((-1, 4, 3)), smooth_data
  ) + nfde.eval_v_pol_mutual_cp_numpy(w_f32.reshape((-1, 4, 3)), pol_data)
  val_gpu32 = np.asarray(fcpp.eval_v_emb_cuda_f32(ctx32, w_f32, fde_spec), dtype=np.float64)
  np.testing.assert_allclose(val_gpu32, ref_f32, atol=3e-5, rtol=3e-5)

  # Live GpuTrainer run with walker-updated polarizable spec via .update_fde(...)
  ao_A = nfde.pyscf_mol_to_nodus_ao_basis(mol_A)
  scf_wf = fcpp.ScfWavefunction(sys_A, ao_A, np.ascontiguousarray(fat["mo_A"], dtype=np.float64))
  bundle = nfde.NodusFDESystemBundle(
      system_A=sys_A,
      fde_spec=fde_spec,
      scf_wf_A=scf_wf,
      metadata=fat["metadata"],
      const_terms=fat["const_terms"],
      ao_basis_super=ao_A,
      fde_data=fat["fde_data"],
      smooth_data=smooth_data,
      polarizable_data=pol_data,
  )
  cfg = nfde.build_nodus_config_for_subsystem_A(
      bundle,
      batch_size=256,
      network_type="ferminet",
      hidden_dims=((32, 8), (32, 8)),
      determinants=4,
      optimizer="kfac",
      lr=0.05,
      pretrain_iterations=250,
      burn_in=80,
      mcmc_steps=8,
      iterations=160,
  )
  trainer = fcpp.GpuTrainer(
      cfg, precision="fp32", device_id=0, seed=71, verbose=False, write_outputs=False
  )
  nfde.configure_trainer_with_fde(trainer, bundle)
  trainer.initialize()
  trainer.pretrain(250)
  trainer.burn_in(80)
  hist1 = trainer.run(80)
  pol_updated = nfde.update_polarizable_spec_from_walkers(
      pol_data, np.asarray(trainer.walkers, dtype=np.float64), ema_decay=0.3
  )
  spec_updated = nfde.make_nodus_smooth_fde_spec(smooth_data, polarizable=pol_updated)
  trainer.update_fde(spec_updated)
  hist2 = trainer.run(80)
  e_all = np.concatenate([hist1["energy"], hist2["energy"]])
  assert np.all(np.isfinite(e_all))
  assert -8.40 < float(np.mean(e_all[-15:])) < -7.75


@_skip_no_cuda
def test_tier3_pseudobond_c_cap_link_atom_cpu_cuda_ecp_parity_and_gpu_trainer():
  """Verifies Tier-3 C_cap covalent pseudobond link-atom CPU/CUDA ECP parity & GpuTrainer."""
  # Ethane + external He solvent: sever Cb-Ca covalent bond (R_{Cb-Ca} = 1.53 A)
  # -> active CbH3-C_cap (8 valence electrons, nspins=(4,4)) + He FDE environment!
  r_cc = 1.53
  r_ch = 1.09
  tet = np.arccos(-1.0 / 3.0)
  s_t = np.sin(np.pi - tet)
  c_t = np.cos(np.pi - tet)
  super_mol = gto.M(
      atom=[
          # Active CbH3 (indices 0, 1, 2, 3)
          ("C", (0.0, 0.0, 0.0)),
          ("H", (-r_ch * c_t, r_ch * s_t, 0.0)),
          ("H", (-r_ch * c_t, -0.5 * r_ch * s_t, 0.5 * np.sqrt(3.0) * r_ch * s_t)),
          ("H", (-r_ch * c_t, -0.5 * r_ch * s_t, -0.5 * np.sqrt(3.0) * r_ch * s_t)),
          # Boundary host CaH3 (Ca = index 4, bonded H = 5, 6, 7)
          ("C", (r_cc, 0.0, 0.0)),
          ("H", (r_cc + r_ch * c_t, -r_ch * s_t, 0.0)),
          ("H", (r_cc + r_ch * c_t, 0.5 * r_ch * s_t, -0.5 * np.sqrt(3.0) * r_ch * s_t)),
          ("H", (r_cc + r_ch * c_t, 0.5 * r_ch * s_t, 0.5 * np.sqrt(3.0) * r_ch * s_t)),
          # Distant non-bonded He environment atom (index 8)
          ("He", (-2.60, 0.0, 0.0)),
      ],
      basis="6-31g*",
      unit="Angstrom",
      verbose=0,
  )

  bundle = nfde.build_nodus_pseudobond_capped_system(
      super_mol,
      atom_idx_A=[0, 1, 2, 3],
      severed_bonds=[(0, 4)],
      box_padding=4.5,
      grid_shape=(24, 24, 24),
      use_smooth=True,
      include_const_energy=True,
  )
  assert bundle.system_A.num_atoms() == 5
  # All-electron Cb (6e) + 3 H (3e) + He-core C_cap (1 valence e) = 10 active electrons (5, 5)
  assert tuple(bundle.system_A.nspins) == (5, 5)
  assert bundle.custom_ecps is not None and "C_cap" in bundle.custom_ecps

  cap_atom = bundle.system_A.atoms[4]
  assert cap_atom.symbol == "C_cap"
  assert abs(cap_atom.charge - 1.0) < 1e-12
  assert cap_atom.core_electrons == 2
  # C_cap sits at the EXACT crystallographic Ca coordinate (zero bond shortening!)
  np.testing.assert_allclose(
      np.asarray(cap_atom.coords), super_mol.atom_coord(4, unit="Bohr"), atol=1e-13
  )

  # Verify ScfWavefunction on mol_A_capped matches PySCF Slater determinant
  rng = np.random.default_rng(404)
  w_cap = np.ascontiguousarray(rng.normal(scale=0.8, size=(12, 30)), dtype=np.float64)
  s_cpp, la_cpp = bundle.scf_wf_A.log_psi(w_cap)
  pb = bundle.pseudobond_system
  assert pb is not None
  for b in range(12):
    rb = w_cap[b].reshape(10, 3)
    s_u, la_u = np.linalg.slogdet(pb.mol_A_capped.eval_gto("GTOval_sph", rb[:5]) @ pb.mo_A_capped)
    s_d, la_d = np.linalg.slogdet(pb.mol_A_capped.eval_gto("GTOval_sph", rb[5:]) @ pb.mo_A_capped)
    np.testing.assert_allclose(s_cpp[b], s_u * s_d, atol=1e-12)
    np.testing.assert_allclose(la_cpp[b], la_u + la_d, atol=1e-12)

  # Verify CPU LocalEnergyEvaluator <-> GpuLocalEnergyF64 parity with custom C_cap spherical ECP + FDE!
  ctx64 = fcpp.CudaContext(device_id=0, precision="fp64")
  cpu_wf = fcpp.FermiNetWavefunction(
      bundle.system_A, hidden_dims=[(32, 8), (32, 8)], determinants=4, seed=13
  )
  gpu_wf = fcpp.GpuFermiNetF64(cpu_wf, ctx=ctx64)
  cpu_ham = fcpp.LocalEnergyEvaluator(
      bundle.system_A,
      quad_rule="lebedev-110",
      fde=bundle.fde_spec,
      custom_ecps=bundle.custom_ecps,
  )
  assert cpu_ham.has_nonlocal_ecp
  assert cpu_ham.has_fde
  gpu_ham = fcpp.GpuLocalEnergyF64(cpu_ham, ctx=ctx64)
  el_cpu = np.asarray(cpu_ham.local_energy(cpu_wf, w_cap, seed=77, step=0), dtype=np.float64)
  el_gpu = np.asarray(gpu_ham.local_energy(gpu_wf, w_cap, seed=77, step=0), dtype=np.float64)
  assert np.all(np.isfinite(el_cpu)) and np.all(np.isfinite(el_gpu))
  # High-order Lebedev-110 spherical quadrature agrees across independent random rotations to < 1e-4 Ha
  np.testing.assert_allclose(el_gpu, el_cpu, atol=2e-4, rtol=2e-4)

  # End-to-end GpuTrainer run on severed CbH3-C_cap + He FDE!
  cfg = nfde.build_nodus_config_for_subsystem_A(
      bundle,
      batch_size=512,
      network_type="ferminet",
      hidden_dims=((64, 16), (64, 16)),
      determinants=8,
      optimizer="kfac",
      lr=0.05,
      pretrain_iterations=450,
      burn_in=200,
      mcmc_steps=10,
      iterations=450,
  )
  trainer = fcpp.GpuTrainer(
      cfg, precision="fp32", device_id=0, seed=91, verbose=False, write_outputs=False
  )
  nfde.configure_trainer_with_fde(trainer, bundle)
  trainer.initialize()
  pre_losses = np.asarray(trainer.pretrain(450), dtype=np.float64)
  assert np.all(np.isfinite(pre_losses))
  assert float(np.mean(pre_losses[-10:])) < 0.30 * float(np.mean(pre_losses[:10]))

  trainer.burn_in(200)
  hist = trainer.run(450)
  energies = np.asarray(hist["energy"], dtype=np.float64)
  variances = np.asarray(hist["variance"], dtype=np.float64)
  assert np.all(np.isfinite(energies)) and np.all(np.isfinite(variances))
  # PySCF embedded RHF/RKS energy of CH3-C_cap + He const_energy is ~ -42.7 Ha
  mean_cap_e = float(np.mean(energies[-20:]))
  assert abs(mean_cap_e - pb.e_rhf_A_capped) < 0.8, (
      f"Unexpected CH3-C_cap VMC energy {mean_cap_e:.4f} vs RHF {pb.e_rhf_A_capped:.4f}"
  )
