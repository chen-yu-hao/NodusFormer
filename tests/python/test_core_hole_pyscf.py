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

"""End-to-end Python test suite for nodusformer_core_hole + ferminet_cpp (CPU & CUDA).

Covers:
  1. PySCF Delta-SCF (cc-pCVTZ with H/He fallback, UHF-SOSCF fallback on CO+ C 1s,
     localized 1s symmetry breaking on N2+, Ne+, H2O+).
  2. Orbital save/load (.npz) round-trip and statistical analysis helpers.
  3. Exact parity of AOBasis/CoreOrbitalSpec.eval_chi vs PySCF mol.eval_gto (< 1e-12)
     and compute_ao_overlap vs PySCF int1e_ovlp (< 1e-12).
  4. Analytic single-determinant exact N_L(R) & CPU-vs-CUDA GpuCoreHoleProjector parity.
  5. End-to-end Python GpuTrainer core-hole smoke test with Delta-SCF pretraining.
  6. Optional cross-check against reference JAX ferminet.core_hole if importable.
"""

from __future__ import annotations

import os
import sys
import tempfile

import numpy as np
import pytest

pytest.importorskip("pyscf.gto")

# Ensure python/ helper package is importable when invoked directly
_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
_PY_DIR = os.path.join(_REPO_ROOT, "python")
if _PY_DIR not in sys.path:
  sys.path.insert(0, _PY_DIR)

fcpp = pytest.importorskip("ferminet_cpp")  # noqa: E402
import nodusformer_core_hole as nch  # noqa: E402


def test_delta_scf_and_localized_orbitals() -> None:
  print("\n=== Python Test 1: PySCF Delta-SCF (Ne+, H2O+, CO+ C1s SOSCF, N2+ localized) ===")
  # 1a. Ne+ cc-pCVTZ
  ne_bundle = nch.build_core_hole_bundle(
      atoms=[("Ne", (0.0, 0.0, 0.0))],
      nspins=(5, 4),
      atom_index=0,
      hole_spin=1,
      basis="cc-pCVTZ",
      chi_source="delta_scf",
  )
  assert ne_bundle.delta_scf_result is not None
  assert ne_bundle.delta_scf_result.converged
  assert abs(ne_bundle.info["chi_norm"] - 1.0) < 1e-10
  assert ne_bundle.delta_scf_result.hole_overlap > 0.99
  assert 865.0 < ne_bundle.delta_scf_result.binding_energy_ev < 875.0
  # Occupied orbitals of the Delta-SCF cation determinant must be orthogonal to chi!
  occ_beta = ne_bundle.delta_scf_result.mo_coeff[1][:, :4]
  occ_n = nch.occupation_in_determinant(ne_bundle.mol, ne_bundle.delta_scf_result.hole_coeff, occ_beta)
  assert occ_n < 1e-14, f"Expected 0 occupation in hole determinant, got {occ_n}"
  print(f"  [OK] Ne+ cc-pCVTZ Delta-SCF BE = {ne_bundle.delta_scf_result.binding_energy_ev:.3f} eV, "
        f"hole_ovlp = {ne_bundle.delta_scf_result.hole_overlap:.5f}")

  # 1b. H2O+ cc-pCVTZ (exercises H fallback cc-pCVTZ -> cc-pVTZ!)
  h2o_atoms = [
      ("O", (0.0, 0.0, 0.0)),
      ("H", (0.0, 1.43042809, 1.10715266)),
      ("H", (0.0, -1.43042809, 1.10715266)),
  ]
  h2o_bundle = nch.build_core_hole_bundle(
      atoms=h2o_atoms,
      nspins=(5, 4),
      atom_index=0,
      hole_spin=1,
      basis="cc-pCVTZ",
      chi_source="delta_scf",
  )
  assert h2o_bundle.delta_scf_result is not None and h2o_bundle.delta_scf_result.converged
  assert 535.0 < h2o_bundle.delta_scf_result.binding_energy_ev < 545.0
  print(f"  [OK] H2O+ cc-pCVTZ (H->cc-pVTZ) Delta-SCF BE = {h2o_bundle.delta_scf_result.binding_energy_ev:.3f} eV")

  # 1c. CO+ C 1s cc-pCVTZ (known to exercise UHF-SOSCF newton fallback when DIIS oscillates!)
  co_atoms = [("C", (0.0, 0.0, 0.0)), ("O", (0.0, 0.0, 2.132))]
  co_bundle = nch.build_core_hole_bundle(
      atoms=co_atoms,
      nspins=(7, 6),
      atom_index=0,
      hole_spin=1,
      basis="cc-pCVTZ",
      chi_source="delta_scf",
  )
  assert co_bundle.delta_scf_result is not None and co_bundle.delta_scf_result.converged
  assert co_bundle.delta_scf_result.hole_overlap > 0.98
  assert 292.0 < co_bundle.delta_scf_result.binding_energy_ev < 302.0
  print(f"  [OK] CO+ C1s cc-pCVTZ Delta-SCF BE = {co_bundle.delta_scf_result.binding_energy_ev:.3f} eV "
        f"(converged={co_bundle.delta_scf_result.converged})")

  # 1d. N2+ cc-pCVDZ localized 1s symmetry breaking
  n2_atoms = [("N", (0.0, 0.0, -1.037)), ("N", (0.0, 0.0, 1.037))]
  n2_bundle = nch.build_core_hole_bundle(
      atoms=n2_atoms,
      nspins=(7, 6),
      atom_index=0,
      hole_spin=1,
      basis="cc-pCVDZ",
      chi_source="delta_scf",
  )
  assert n2_bundle.delta_scf_result is not None and n2_bundle.delta_scf_result.converged
  chi_at_a = abs(n2_bundle.orbital.eval_chi(np.array([0.0, 0.0, -1.037])))
  chi_at_b = abs(n2_bundle.orbital.eval_chi(np.array([0.0, 0.0, 1.037])))
  assert chi_at_a > 5.0 and chi_at_b < 0.05 * chi_at_a, f"Expected localized 1s on atom 0: {chi_at_a} vs {chi_at_b}"
  print(f"  [OK] N2+ localized 1s: |chi(N0)|={chi_at_a:.3f} >> |chi(N1)|={chi_at_b:.3e}")


def test_io_and_analysis() -> None:
  print("\n=== Python Test 2: Orbital .npz I/O & Statistical Analysis ===")
  with tempfile.TemporaryDirectory() as tmpdir:
    chi_path = os.path.join(tmpdir, "ne_chi.npz")
    b1 = nch.build_core_hole_bundle(
        atoms=[("Ne", (0.0, 0.0, 0.0))],
        nspins=(5, 4),
        atom_index=0,
        hole_spin=1,
        basis="cc-pCVDZ",
        chi_source="delta_scf",
        save_chi_path=chi_path,
        fit_proposal=True,
    )
    b2 = nch.build_core_hole_bundle(
        atoms=[("Ne", (0.0, 0.0, 0.0))],
        nspins=(5, 4),
        atom_index=0,
        hole_spin=1,
        basis="cc-pCVDZ",
        chi_source="file",
        chi_file=chi_path,
    )
    assert np.allclose(b1.orbital.coeff, b2.orbital.coeff, atol=1e-14)

  # Reblocking & 1/lambda extrapolation check
  rng = np.random.default_rng(123)
  series = -96.97 + 0.05 * rng.standard_normal(512)
  mean, err, ok = nch.blocked_mean(series)
  assert abs(mean - (-96.97)) < 0.02 and err > 0.0 and ok
  lams = [100.0, 200.0, 400.0]
  vals = [-96.970 + 0.5 / lam for lam in lams]
  errs = [0.001, 0.001, 0.001]
  a, sa, b = nch.extrapolate_inverse_lambda(lams, vals, errs)
  assert abs(a - (-96.970)) < 1e-12 and abs(b - 0.5) < 1e-10 and sa > 0.0
  be, be_err = nch.binding_energy_ev(-96.971, -128.938, 0.0003, 0.0002)
  assert abs(be - (128.938 - 96.971) * nch.HARTREE_TO_EV) < 1e-10 and be_err > 0.0
  print(f"  [OK] .npz round-trip, reblocking (mean={mean:.5f} +/- {err:.5f}), 1/lam fit exact")


def test_gto_overlap_and_exact_projector() -> None:
  print("\n=== Python Test 3: PySCF GTO / Overlap / Exact Determinant / CUDA Parity ===")
  h2o_atoms = [
      ("O", (0.0, 0.0, 0.0)),
      ("H", (0.0, 1.43042809, 1.10715266)),
      ("H", (0.0, -1.43042809, 1.10715266)),
  ]
  bundle = nch.build_core_hole_bundle(
      atoms=h2o_atoms,
      nspins=(5, 4),
      atom_index=0,
      hole_spin=1,
      basis="cc-pCVTZ",
      chi_source="delta_scf",
  )
  # 3a. Overlap matrix S parity vs PySCF int1e_ovlp (includes s, p, d, f spherical shells!)
  s_cpp = fcpp.compute_ao_overlap(bundle.ao_basis)
  s_pyscf = bundle.mol.intor("int1e_ovlp")
  max_s_err = float(np.max(np.abs(s_cpp - s_pyscf)))
  assert max_s_err < 1e-12, f"AO overlap mismatch: {max_s_err}"

  # 3b. CoreOrbitalSpec.eval_chi vs PySCF mol.eval_gto
  rng = np.random.default_rng(42)
  pts = rng.normal(scale=0.6, size=(128, 3))
  chi_cpp = bundle.orbital.eval_chi(pts)
  chi_pyscf = bundle.mol.eval_gto("GTOval_sph", pts) @ bundle.orbital.coeff
  max_chi_err = float(np.max(np.abs(chi_cpp - chi_pyscf)))
  assert max_chi_err < 1e-12, f"chi(r) mismatch: {max_chi_err}"

  # 3c. Exact analytical N_L(R) on Delta-SCF hole determinant == 0 everywhere
  B = 16
  ne = bundle.system.num_electrons()
  walkers = rng.normal(scale=0.5, size=(B, ne * 3))
  n_exact = fcpp.eval_determinant_exact_n_local(bundle.scf_wf, bundle.orbital, walkers, hole_spin=1)
  max_hole_n = float(np.max(np.abs(n_exact)))
  assert max_hole_n < 1e-12, f"Expected exact N_L == 0 for hole determinant, got max {max_hole_n}"

  # 3d. CPU CoreHoleProjector vs CUDA GpuCoreHoleProjectorF64 on cc-pCVTZ (f-shells included!)
  if fcpp.has_cuda_support() and fcpp.cuda_device_count() > 0:
    cpu_wf = fcpp.NodusFormerWavefunction(
        bundle.system, num_layers=2, embed_dim=32, num_heads=2, heads_dim=8, qk_dim=4,
        mlp_hidden_dims=[32], determinants=4, seed=77,
    )
    gpu_wf = fcpp.GpuNodusFormerF64(cpu_wf)
    opts = fcpp.CoreHoleOptions(
        hole_spin=1, num_electrons=3, estimator="quadrature",
        num_radial=4, num_angular=6, sample_electrons=0,
    )
    cpu_proj = fcpp.CoreHoleProjector(bundle.system, bundle.orbital, opts)
    gpu_proj = fcpp.GpuCoreHoleProjectorF64(bundle.system, bundle.orbital, opts)
    # Deterministic identity SO(3) rotations to check exact numerical parity
    rots = np.broadcast_to(np.eye(3, dtype=np.float64), (B, 3, 4, 3, 3)).copy()
    n_cpu, excl_cpu = cpu_proj.eval_batch(cpu_wf, walkers, seed=1, step=0, fixed_rotations=rots)
    n_gpu, excl_gpu = gpu_proj.eval_batch(gpu_wf, walkers, seed=1, step=0, fixed_rotations=rots)
    rel_err = float(np.max(np.abs(n_cpu - n_gpu) / np.maximum(1.0, np.abs(n_cpu))))
    excl_err = float(np.max(np.abs(excl_cpu - excl_gpu)))
    assert rel_err < 1e-11, f"CPU vs GPU F64 cc-pCVTZ mismatch: {rel_err}"
    assert excl_err < 1e-12, f"CPU vs GPU F64 excl mismatch: {excl_err}"
    print(f"  [OK] H2O+ cc-pCVTZ (s/p/d/f): max|S_err|={max_s_err:.2e}, max|chi_err|={max_chi_err:.2e}, "
          f"CPU-vs-GPU-F64 rel_err={rel_err:.2e}")
  else:
    print(f"  [OK] H2O+ cc-pCVTZ: max|S_err|={max_s_err:.2e}, max|chi_err|={max_chi_err:.2e} (no CUDA GPU)")


def test_python_gpu_trainer_smoke() -> None:
  print("\n=== Python Test 4: End-to-End Python GpuTrainer Smoke Test ===")
  bundle = nch.build_core_hole_bundle(
      atoms=[("Ne", (0.0, 0.0, 0.0))],
      nspins=(5, 4),
      atom_index=0,
      hole_spin=1,
      basis="cc-pCVTZ",
      chi_source="delta_scf",
  )
  cfg = nch.build_core_hole_config(
      bundle,
      lam=200.0,
      estimator="quadrature",
      num_electrons=3,
      num_radial=4,
      num_angular=6,
      sample_electrons=1,
      batch_size=32,
      iterations=3,
      pretrain_iterations=5,
      burn_in=2,
      network_type="nodusformer",
      optimizer="spring",
      learning_rate=0.01,
      mcmc_steps=3,
  )
  cfg.set("network.nodusformer.num_layers", 2)
  cfg.set("network.nodusformer.embed_dim", 32)
  cfg.set("network.nodusformer.num_heads", 2)
  cfg.set("network.nodusformer.heads_dim", 8)
  cfg.set("network.nodusformer.qk_dim", 4)
  cfg.set("network.nodusformer.mlp_hidden_dims", "32")
  cfg.set("network.determinants", 4)

  use_cuda = bool(fcpp.has_cuda_support() and fcpp.cuda_device_count() > 0)
  trainer, hist = nch.run_core_hole_vmc(
      bundle, cfg, use_cuda=use_cuda, precision="fp32", seed=42, verbose=False, num_steps=3
  )
  assert trainer.has_core_hole
  assert len(hist["energy"]) == 3
  assert "e_h" in hist and "n_chi" in hist and "max_chi_excl" in hist
  assert np.all(np.isfinite(hist["e_h"])) and np.all(np.isfinite(hist["n_chi"]))
  diag = trainer.evaluate_core_hole()
  assert np.isfinite(diag["e_h"]) and np.isfinite(diag["n_chi"])
  print(f"  [OK] Python run_core_hole_vmc (cuda={use_cuda}): E_H={diag['e_h']:.4f} Ha, "
        f"n_chi={diag['n_chi']:.4e}, max_excl={diag['max_chi_excl']:.2e}")


def test_jax_reference_parity_if_available() -> None:
  """Cross-checks against the JAX ferminet.core_hole reference when present in parent workspace."""
  jax_repo = os.path.abspath(os.path.join(_REPO_ROOT, "..", "ferminet"))
  if not os.path.isdir(os.path.join(jax_repo, "ferminet")):
    print("\n=== Python Test 5: Skipped (JAX reference repo not found) ===")
    return
  try:
    if jax_repo not in sys.path:
      sys.path.insert(0, jax_repo)
    os.environ.setdefault("JAX_PLATFORMS", "cpu")
    import jax
    jax.config.update("jax_enable_x64", True)
    from ferminet import core_hole as jax_ch
  except Exception as exc:  # pylint: disable=broad-except
    print(f"\n=== Python Test 5: Skipped (JAX import unavailable: {exc}) ===")
    return

  print("\n=== Python Test 5: Cross-Check Against Reference JAX ferminet.core_hole ===")
  bundle = nch.build_core_hole_bundle(
      atoms=[("Ne", (0.0, 0.0, 0.0))],
      nspins=(5, 4),
      atom_index=0,
      hole_spin=1,
      basis="cc-pCVTZ",
      chi_source="delta_scf",
  )
  jax_dscf = jax_ch.delta_scf(bundle.mol, atom_index=0, hole_spin=1)
  assert abs(jax_dscf.energy - bundle.delta_scf_result.energy) < 1e-10
  assert np.allclose(jax_dscf.hole_coeff, bundle.delta_scf_result.hole_coeff, atol=1e-10)

  # Quadrature radial nodes, weights, and angular design parity
  jax_orb = jax_ch.CoreOrbital(bundle.mol, jax_dscf.hole_coeff, atom_index=0)
  mr_jax, mr2_jax = jax_ch.orbital_radial_moments(jax_orb)
  mr_cpp, mr2_cpp = bundle.orbital.radial_moments()
  assert abs(mr_jax - mr_cpp) < 1e-10, f"mean_r mismatch: {mr_jax} vs {mr_cpp}"
  assert abs(mr2_jax - mr2_cpp) < 1e-10, f"mean_r2 mismatch: {mr2_jax} vs {mr2_cpp}"

  # Fitted Gaussian mixture proposal parity (Lawson-Hanson NNLS C++ vs scipy.optimize.nnls)
  jax_prop = jax_ch.fit_proposal(jax_orb, power=2.0, num_components=6, broad_weight=0.05)
  cpp_prop = bundle.orbital.fit_proposal(power=2.0, num_components=6, broad_weight=0.05)
  assert np.allclose(jax_prop.sigmas, cpp_prop.sigmas, rtol=1e-9, atol=1e-12)
  assert np.allclose(jax_prop.weights, cpp_prop.weights, rtol=1e-7, atol=1e-8)

  import scipy.special
  beta = 2.0 * 1.5 / mr_cpp
  x_ref, wx_ref = scipy.special.roots_genlaguerre(4, 2.0)
  r_ref = x_ref / beta
  w_ref = wx_ref * np.exp(x_ref) / (beta ** 3) * (4.0 * np.pi / 6.0)
  opts = fcpp.CoreHoleOptions(
      hole_spin=1, num_electrons=3, estimator="quadrature",
      num_radial=4, num_angular=6, quadrature_scale=2.0, sample_electrons=0,
  )
  cpp_proj = fcpp.CoreHoleProjector(bundle.system, bundle.orbital, opts)
  assert np.allclose(r_ref, cpp_proj.rad_r, rtol=1e-10, atol=1e-12)
  assert np.allclose(w_ref, cpp_proj.rad_w, rtol=1e-10, atol=1e-12)
  assert np.allclose(jax_ch._spherical_design(6), fcpp.spherical_design_points(6), atol=1e-14)  # pylint: disable=protected-access
  assert np.allclose(jax_ch._spherical_design(12), fcpp.spherical_design_points(12), atol=1e-14)  # pylint: disable=protected-access

  # Exact mixed-determinant N_L(R) parity between JAX and C++
  mo_mix = jax_dscf.mo_coeff.copy()
  # Mix occupied 2s (col 0) with hole 1s (col 4)
  c_occ0 = mo_mix[1][:, 0].copy()
  c_hole = mo_mix[1][:, 4].copy()
  mo_mix[1][:, 0] = np.cos(0.5) * c_occ0 + np.sin(0.5) * c_hole
  scf_mix = fcpp.ScfWavefunction(bundle.system, bundle.ao_basis, mo_mix[0], mo_mix[1])
  jax_n_exact_fn = jax_ch.determinant_local_projector(
      bundle.mol, mo_mix, (5, 4), jax_dscf.hole_coeff, hole_spin=1
  )
  rng = np.random.default_rng(7)
  walkers = rng.normal(scale=0.45, size=(16, 27))
  n_cpp_exact = fcpp.eval_determinant_exact_n_local(scf_mix, bundle.orbital, walkers, hole_spin=1)
  n_jax_exact = np.asarray([float(jax_n_exact_fn(walkers[i])) for i in range(16)], dtype=np.float64)
  max_det_err = float(np.max(np.abs(n_cpp_exact - n_jax_exact)))
  assert max_det_err < 1e-11, f"JAX vs C++ exact N_L(R) mismatch: {max_det_err}"
  print(f"  [OK] JAX reference parity: <r> diff={abs(mr_jax - mr_cpp):.2e}, "
        f"quad nodes/weights exact, mixed-det max|N_L err|={max_det_err:.2e}")


if __name__ == "__main__":
  test_delta_scf_and_localized_orbitals()
  test_io_and_analysis()
  test_gto_overlap_and_exact_projector()
  test_python_gpu_trainer_smoke()
  test_jax_reference_parity_if_available()
  print("\n[PASS] All Python core-hole PySCF/C++/CUDA/JAX tests passed!")
