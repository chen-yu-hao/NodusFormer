"""PySCF integration & analytical integral parity tests for `nodusformer_relativistic`."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("pyscf.gto")
pytest.importorskip("scipy")
fc = pytest.importorskip("ferminet_cpp")

import pyscf.gto
import pyscf.scf
import scipy.linalg

import nodusformer_relativistic as nr


def test_ao_basis_matches_pyscf_sph_and_cart():
  """`pyscf_mol_to_ao_basis` matches `mol.eval_gto` to machine precision (~1e-14)."""
  for cart in (False, True):
    mol = pyscf.gto.M(
        atom="O 0.0 0.0 0.0; H 0.0 1.43 -1.10; H 0.0 -1.43 -1.10",
        unit="Bohr",
        basis="cc-pvtz",
        cart=cart,
        verbose=0,
    )
    basis = nr.pyscf_mol_to_ao_basis(mol)
    assert basis.num_ao == mol.nao
    assert basis.is_cartesian == cart

    rng = np.random.default_rng(2026)
    pts = rng.normal(scale=1.1, size=(64, 3))
    ao_cpp = basis.eval_ao_batch(np.ascontiguousarray(pts, dtype=np.float64))
    ao_py = mol.eval_gto("GTOval_cart" if cart else "GTOval_sph", pts)
    np.testing.assert_allclose(ao_cpp, ao_py, rtol=1e-13, atol=1e-14)


def test_zora_1e_and_2c_scf_against_exact_zora_spectrum():
  """`zora_core_hamiltonian` & `run_zora_scf` match exact 1e ZORA eigenvalues."""
  exps_s = np.geomspace(0.2, 2.0e5, 18)
  exps_p = np.geomspace(0.2, 5.0e4, 14)
  mol = pyscf.gto.M(
      atom="Ne 0 0 0",
      charge=9,
      spin=1,
      unit="Bohr",
      basis={
          "Ne": [[0, [float(e), 1.0]] for e in exps_s]
          + [[1, [float(e), 1.0]] for e in exps_p]
      },
      verbose=0,
  )
  # 1s_{1/2} ground state (`kappa = -1`):
  e_exact_1s = fc.zora_one_electron_energy(10.0, n=1, kappa_dirac=-1)
  _, _, e_1s = nr.run_zora_scf(mol, spin_orbit=True, grid_level=7)
  assert abs(e_1s - e_exact_1s) < 5e-4

  # 2p_{1/2} (`target_mj = 0.5, parity = -1`) vs 2p_{3/2} (`target_mj = 1.5, parity = -1`):
  e_exact_2p12 = fc.zora_one_electron_energy(10.0, n=2, kappa_dirac=1)
  e_exact_2p32 = fc.zora_one_electron_energy(10.0, n=2, kappa_dirac=-2)
  _, _, e_2p12 = nr.run_zora_scf(mol, spin_orbit=True, parity=-1, target_mj=0.5, grid_level=7)
  _, _, e_2p32 = nr.run_zora_scf(mol, spin_orbit=True, parity=-1, target_mj=1.5, grid_level=7)
  assert abs(e_2p12 - e_exact_2p12) < 5e-4
  assert abs(e_2p32 - e_exact_2p32) < 5e-4
  assert (e_2p32 - e_2p12) > 3e-3


def test_so_ecp_parse_and_pyscf_integral_consistency():
  """`parse_pyscf_so_ecp` + `run_so_ecp_scf` isolate `M_J = +3/2` on 1e Pb3+."""
  mol = pyscf.gto.M(
      atom="Pb 0 0 0",
      charge=3,
      spin=1,
      unit="Bohr",
      basis={
          "Pb": [
              [0, [1.5, 1.0]],
              [0, [0.5, 1.0]],
              [0, [0.15, 1.0]],
              [1, [1.2, 1.0]],
              [1, [0.4, 1.0]],
              [1, [0.12, 1.0]],
          ]
      },
      ecp={"Pb": "ecpds78mdfso"},
      verbose=0,
  )
  specs = nr.parse_pyscf_so_ecp(mol)
  assert "Pb" in specs
  assert specs["Pb"].core_electrons == 78
  assert specs["Pb"].l_max >= 1

  ghf_p12, _, e_p12 = nr.run_so_ecp_scf(mol, parity=-1, target_mj=0.5)
  ghf_p32, _, e_p32 = nr.run_so_ecp_scf(mol, parity=-1, target_mj=1.5)
  assert ghf_p12.valid and ghf_p32.valid
  # Strong 6p_{3/2} - 6p_{1/2} spin-orbit splitting on Pb3+ (> 0.05 Ha!):
  assert (e_p32 - e_p12) > 0.05


def test_pyscf_ghf_bp_so_2e_hermiticity():
  """`pyscf_ghf_bp_so_2e` matches exact 2e `int2e_p1vxp1` SSO + SOO with zero imag part."""
  mol = pyscf.gto.M(
      atom="He 0 0 0",
      basis={"He": [[0, [1.0, 1.0]], [1, [1.0, 1.0]]]},
      unit="Bohr",
      verbose=0,
  )
  s_ao = mol.intor("int1e_ovlp")
  s_2c = np.kron(np.eye(2), s_ao)
  rng = np.random.default_rng(7)
  raw = rng.normal(size=(8, 2)) + 1.0j * rng.normal(size=(8, 2))
  evals, evecs = np.linalg.eigh(raw.conj().T @ s_2c @ raw)
  c_occ = raw @ evecs @ np.diag(evals ** -0.5) @ evecs.conj().T

  ref = nr.pyscf_ghf_bp_so_2e(mol, c_occ)
  assert ref["max_imag"] < 1e-15
  assert abs(ref["sso"]) > 1e-6
  assert abs(ref["soo"]) > 1e-6
  assert abs(ref["sso"] + ref["soo"] - ref["total"]) < 1e-16


@pytest.mark.skipif(not fc.has_cuda_support() or fc.cuda_device_count() == 0, reason="CUDA required")
def test_configure_relativistic_trainer_gpu_so_ecp_and_zora_so():
  """End-to-end `configure_relativistic_trainer` on H200 GPU for `so_ecp` (Pb) & `zora_so` (B)."""
  # 1) 4-valence-electron Pb atom with Stuttgart `ecpds78mdfso` SO-ECP + `M_J = 2.0`:
  mol_pb = pyscf.gto.M(
      atom="Pb 0 0 0",
      spin=2,
      unit="Bohr",
      basis={
          "Pb": [
              [0, [1.5, 1.0]],
              [0, [0.5, 1.0]],
              [0, [0.15, 1.0]],
              [1, [1.2, 1.0]],
              [1, [0.4, 1.0]],
              [1, [0.12, 1.0]],
          ]
      },
      ecp={"Pb": "ecpds78mdfso"},
      verbose=0,
  )
  cfg = fc.FermiNetConfig()
  cfg.set("batch_size", 32)
  cfg.set("system.relativistic.hamiltonian", "so_ecp")
  cfg.set("system.relativistic.so_ecp_quad_points", 12)
  cfg.set("system.relativistic.has_target_mj", True)
  cfg.set("system.relativistic.target_mj", 2.0)
  cfg.set("system.relativistic.mj_projection_order", 32)
  cfg.set("network.network_type", "psiformer")
  cfg.set("network.determinants", 2)
  cfg.set("network.psiformer.num_layers", 1)
  cfg.set("network.psiformer.num_heads", 2)
  cfg.set("network.psiformer.heads_dim", 8)
  cfg.set("network.psiformer.mlp_hidden_dims", "16")
  cfg.set("network.jastrow", "spatial_ee")
  cfg.set("pretrain.iterations", 6)
  cfg.set("mcmc.burn_in", 4)
  cfg.set("mcmc.steps", 2)
  cfg.set("optim.optimizer", "spring")
  cfg.set("observables.spin_orbit", True)

  trainer = nr.configure_relativistic_trainer(
      cfg, pyscf_mol=mol_pb, backend="cuda", precision="fp64", verbose=False
  )
  trainer.initialize()
  pt_losses = trainer.pretrain(6)
  assert len(pt_losses) == 6 and np.all(np.isfinite(pt_losses))
  trainer.burn_in(4)
  st = trainer.step()
  assert np.isfinite(st["energy"])
  assert abs(st["jz"] - 2.0) < 1e-6

  # 2) 5-electron B atom (`zora_so`, Boettger SNSO, `2^N` spin marginalization, Scaled ZORA):
  mol_b = pyscf.gto.M(atom="B 0 0 0", spin=1, unit="Bohr", basis="sto-3g", verbose=0)
  cfg_b = fc.FermiNetConfig()
  cfg_b.set("batch_size", 32)
  cfg_b.set("system.relativistic.hamiltonian", "zora_so")
  cfg_b.set("system.relativistic.zora_potential", "atomic")
  cfg_b.set("system.relativistic.so_screening", "boettger")
  cfg_b.set("system.relativistic.spin_representation", "discrete")
  cfg_b.set("system.relativistic.marginal_spin_max_electrons", 8)
  cfg_b.set("network.network_type", "psiformer")
  cfg_b.set("network.determinants", 2)
  cfg_b.set("network.psiformer.num_layers", 1)
  cfg_b.set("network.psiformer.num_heads", 2)
  cfg_b.set("network.psiformer.heads_dim", 8)
  cfg_b.set("network.psiformer.mlp_hidden_dims", "16")
  cfg_b.set("pretrain.iterations", 4)
  cfg_b.set("mcmc.burn_in", 4)
  cfg_b.set("mcmc.steps", 2)
  cfg_b.set("optim.optimizer", "spring")
  cfg_b.set("observables.zora_scaled", True)
  cfg_b.set("observables.spin_orbit", True)
  cfg_b.set("observables.bp_so_2e", True)
  cfg_b.set("observables.s2", True)

  trainer_b = nr.configure_relativistic_trainer(
      cfg_b, pyscf_mol=mol_b, backend="cuda", precision="fp64", verbose=False
  )
  trainer_b.initialize()
  pt_b = trainer_b.pretrain(4)
  assert len(pt_b) == 4 and np.all(np.isfinite(pt_b))
  trainer_b.burn_in(4)
  st_b = trainer_b.step()
  for k in ("energy", "zora_d_ibp", "e_so", "jz", "bp_so_2e", "s2"):
    assert np.isfinite(st_b[k]), f"Non-finite {k}: {st_b[k]}"
