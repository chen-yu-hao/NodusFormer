# Copyright 2026 NodusFormer Contributors.
# Cross-PR integration tests verifying PRs #1, #2, #3, #4, #5, and #6 together
# across CPU C++17, CUDA GPU (FP32 & FP64), Excited-State VMC, and zero-JAX PySCF FDE.

from __future__ import annotations

import json
import tempfile
import numpy as np
import pytest

fcpp = pytest.importorskip("ferminet_cpp")
pytest.importorskip("pyscf.gto")
pytest.importorskip("scipy")
from pyscf import gto
from nodusformer_fde import (
    build_nodus_config_for_subsystem_A,
    build_nodus_fde_system,
    configure_trainer_with_fde,
)


HAS_CUDA = bool(fcpp.has_cuda_support() and fcpp.cuda_device_count() > 0)


def _make_compact_nodusformer_overrides() -> dict[str, object]:
  return {
      "network.network_type": "nodusformer",
      "network.determinants": 4,
      "network.rescale_inputs": True,
      "network.jastrow": "simple_ee",
      "network.nodusformer.num_layers": 2,
      "network.nodusformer.dense_steps": "1",
      "network.nodusformer.mlp_hidden_dims": "32",
      "network.nodusformer.embed_dim": 32,
      "network.nodusformer.num_heads": 2,
      "network.nodusformer.heads_dim": 8,
      "network.nodusformer.qk_dim": 4,
      "network.nodusformer.lowrank_rank": 4,
      "network.nodusformer.use_layer_norm": True,
      "network.nodusformer.use_neural_pair_jastrow": True,
      "network.nodusformer.pair_jastrow_ctx_dim": 8,
      "network.nodusformer.pair_jastrow_hidden_dim": 16,
  }


def test_json_roundtrip_all_prs():
  """Verifies FermiNetConfig JSON/CLI round-trip across PR #2, #3, and #4 fields."""
  cfg = fcpp.FermiNetConfig.preset("he")
  cfg.batch_size = 128
  for k, v in _make_compact_nodusformer_overrides().items():
    cfg.set(k, v)

  # PR #2: UNR-GHMC + metric_drift + EK-SPRING v2 knobs
  cfg.set("mcmc.kernel", "unr_ghmc")
  cfg.set("mcmc.momentum_persistence", 0.72)
  cfg.set("mcmc.metric_drift", True)
  cfg.set("optim.optimizer", "ekspring")
  cfg.set("optim.ekspring.subsample_size", 32)
  cfg.set("optim.ekspring.use_ekfac", True)
  cfg.set("optim.ekspring.ekfac_mode", "trace_matched")
  cfg.set("optim.ekspring.use_pi_damping", True)
  cfg.set("optim.ekspring.use_oos_trust_region", True)
  cfg.set("optim.ekspring.oos_subsample_size", 32)
  cfg.set("optim.ekspring.oos_fs_scale", 2.1)

  # PR #3: ST-VMC hard projection + soft Hermitian symmetry + S^2
  cfg.set("network.symmetry_projection.enabled", True)
  cfg.set("network.symmetry_projection.group", "inversion")
  cfg.set("network.symmetry_projection.target", 1.0)
  cfg.set("optim.symmetry.enabled", True)
  cfg.set("optim.symmetry.group", "mirror")
  cfg.set("optim.symmetry.axis", 2)
  cfg.set("optim.symmetry.weight", 0.25)
  cfg.set("optim.symmetry.random_so3_weight", 0.1)
  cfg.set("optim.spin_energy", 0.15)
  cfg.set("observables.s2", True)
  cfg.set("observables.symmetry.enabled", True)
  cfg.set("observables.symmetry.group", "inversion")

  cfg.validate()
  j1 = cfg.to_json()
  cfg2 = fcpp.FermiNetConfig.from_json(j1)
  cfg2.validate()
  j2 = cfg2.to_json()
  assert j1 == j2
  parsed = json.loads(j2)
  assert parsed["network"]["network_type"] == "nodusformer"
  assert parsed["network"]["symmetry_projection"]["enabled"] is True
  assert parsed["mcmc"]["kernel"] == "unr_ghmc"
  assert parsed["mcmc"]["metric_drift"] is True
  assert parsed["optim"]["ekspring"]["ekfac_mode"] == "trace_matched"
  assert parsed["optim"]["symmetry"]["enabled"] is True


def test_gen_ph_plus_fde_plus_nodusformer_parity():
  """PR #1 (Gen-PH metric mass + NL ECP) + PR #4 (NodusFormer) + PR #5 (FDE) parity."""
  elems = set(fcpp.builtin_gen_ecp_elements())
  expected = {"C", "N", "O", "F", "Si", "P", "S", "Cl", "Fe", "Cu"}
  assert expected.issubset(elems)
  for sym in expected:
    assert fcpp.is_builtin_gen_ecp_element(sym)
  assert fcpp.is_builtin_gen_ecp_preset("gen_ph_sf6")
  assert fcpp.is_builtin_gen_ecp_preset("gen_ph_sf6_pure")

  # Carbon atom with Gen-PH (4 valence electrons, anisotropic metric mass + s-channel NL)
  sys_full = fcpp.SystemSpec([fcpp.Atom("C", 6, [0.0, 0.0, 0.0])], [2, 2])

  # Non-trivial asymmetric 3D FDE potential grid + far-field environment charge
  nx, ny, nz = 14, 16, 18
  origin = np.array([-3.0, -3.2, -3.4], dtype=np.float64)
  spacings = np.array([0.45, 0.42, 0.40], dtype=np.float64)
  xs = origin[0] + np.arange(nx) * spacings[0]
  ys = origin[1] + np.arange(ny) * spacings[1]
  zs = origin[2] + np.arange(nz) * spacings[2]
  X, Y, Z = np.meshgrid(xs, ys, zs, indexing="ij")
  v_grid = -0.12 * np.exp(-0.25 * ((X - 1.5) ** 2 + Y**2 + Z**2)) + 0.03 * X
  r_B = np.array([[4.5, -0.5, 0.3], [-4.2, 1.0, -0.4]], dtype=np.float64)
  q_B = np.array([0.35, -0.35], dtype=np.float64)
  fde_spec = fcpp.FDEPotentialSpec(v_grid, origin, spacings, r_B, q_B, -0.275)

  ham_bare = fcpp.LocalEnergyEvaluator(sys_full, pp_type="gen_ecp")
  ham_fde = fcpp.LocalEnergyEvaluator(sys_full, pp_type="gen_ecp", fde=fde_spec)
  assert ham_fde.has_metric_mass is True
  assert ham_fde.has_nonlocal_ecp is True
  assert ham_fde.has_fde is True

  eff_sys = ham_fde.effective_system
  cpu_wf = fcpp.NodusFormerWavefunction(
      eff_sys,
      num_layers=2,
      embed_dim=32,
      num_heads=2,
      heads_dim=8,
      qk_dim=4,
      mlp_hidden_dims=[32],
      dense_steps=[1],
      use_layer_norm=True,
      lowrank_rank=4,
      use_neural_pair_jastrow=True,
      pair_jastrow_ctx_dim=8,
      pair_jastrow_hidden_dim=16,
      determinants=4,
      seed=123,
  )

  rng = np.random.default_rng(2026)
  B = 24
  # Mix interior walkers and far-field walkers to exercise both trilinear & Mulliken branches
  walkers = rng.normal(0.0, 1.1, size=(B, 3 * eff_sys.num_electrons())).astype(np.float64)
  walkers[-4:, :3] = np.array([6.0, -5.0, 5.5])

  el_bare_cpu = ham_bare.local_energy(cpu_wf, walkers, seed=77, step=3)
  el_fde_cpu = ham_fde.local_energy(cpu_wf, walkers, seed=77, step=3)
  v_fde_cpu = fcpp.eval_v_emb_cpu(walkers, fde_spec, include_const_energy=True, batch=True)
  np.testing.assert_allclose(el_fde_cpu - el_bare_cpu, v_fde_cpu, rtol=1e-12, atol=1e-12)

  if HAS_CUDA:
    gpu_wf64 = fcpp.GpuNodusFormerF64(cpu_wf)
    gpu_ham_bare64 = fcpp.GpuLocalEnergyF64(ham_bare)
    gpu_ham_fde64 = fcpp.GpuLocalEnergyF64(ham_fde)
    assert gpu_ham_fde64.has_metric_mass is True
    assert gpu_ham_fde64.has_nonlocal_ecp is True
    assert gpu_ham_fde64.has_fde is True
    # Carbon has randomized spherical quadrature (PCG64 on CPU vs Philox on GPU) inside r_cut_NL;
    # with identical GPU seed/step, the FDE shift cancels NL quadrature and matches CPU to < 1e-12:
    el_bare_gpu64 = gpu_ham_bare64.local_energy(gpu_wf64, walkers, seed=77, step=3)
    el_fde_gpu64 = gpu_ham_fde64.local_energy(gpu_wf64, walkers, seed=77, step=3)
    np.testing.assert_allclose(el_fde_gpu64 - el_bare_gpu64, v_fde_cpu, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(el_fde_gpu64, el_fde_cpu, rtol=1e-3, atol=2e-3)

    # Pure-local zero-NL Gen-PH Silicon (4 valence e, has_metric_mass=True, has_nonlocal_ecp=False):
    # deterministic total E_L (kinetic w/ metric_chol_LT + v_ee + gen_erf + FDE) matches to < 1e-12!
    si_sys = fcpp.SystemSpec([fcpp.Atom("Si", 14, [0.0, 0.0, 0.0])], [2, 2])
    si_ham_cpu = fcpp.LocalEnergyEvaluator(si_sys, pp_type="gen_ecp", fde=fde_spec)
    assert si_ham_cpu.has_metric_mass is True
    assert si_ham_cpu.has_nonlocal_ecp is False
    assert si_ham_cpu.has_fde is True
    si_wf_cpu = fcpp.NodusFormerWavefunction(
        si_ham_cpu.effective_system,
        num_layers=2, embed_dim=32, num_heads=2, heads_dim=8, qk_dim=4,
        mlp_hidden_dims=[32], dense_steps=[1], lowrank_rank=4, determinants=4, seed=321,
    )
    si_wf_gpu64 = fcpp.GpuNodusFormerF64(si_wf_cpu)
    si_ham_gpu64 = fcpp.GpuLocalEnergyF64(si_ham_cpu)
    el_si_cpu = si_ham_cpu.local_energy(si_wf_cpu, walkers, seed=77, step=3)
    el_si_gpu64 = si_ham_gpu64.local_energy(si_wf_gpu64, walkers, seed=77, step=3)
    np.testing.assert_allclose(el_si_gpu64, el_si_cpu, rtol=1e-12, atol=1e-12)

    si_wf_gpu32 = fcpp.GpuNodusFormerF32(si_wf_cpu)
    si_ham_gpu32 = fcpp.GpuLocalEnergyF32(si_ham_cpu)
    el_si_gpu32 = si_ham_gpu32.local_energy(si_wf_gpu32, walkers, seed=77, step=3)
    assert np.all(np.isfinite(el_si_gpu32))
    np.testing.assert_allclose(el_si_gpu32, el_si_cpu, rtol=2e-4, atol=2e-4)


@pytest.mark.parametrize("optimizer", ["ekspring", "kspring"])
def test_nodusformer_ekspring_ghmc_st_vmc(optimizer: str):
  """PR #2 (EK-SPRING v2 / K-SPRING + UNR-GHMC) + PR #3 (ST-VMC + S^2) + PR #4 (NodusFormer)."""
  # H2 homonuclear diatomic centered at origin -> inversion + z-mirror symmetric
  cfg = fcpp.FermiNetConfig.preset("h2")
  cfg.batch_size = 64
  for k, v in _make_compact_nodusformer_overrides().items():
    cfg.set(k, v)

  cfg.set("pretrain.method", "hf")
  cfg.set("pretrain.iterations", 10)
  cfg.set("mcmc.kernel", "unr_ghmc")
  cfg.set("mcmc.steps", 4)
  cfg.set("mcmc.burn_in", 6)
  cfg.set("mcmc.momentum_persistence", 0.65)
  cfg.set("mcmc.metric_drift", True)

  # Hard inversion projector (+1 gerade) + soft z-mirror penalty + S^2 singlet penalty
  cfg.set("network.symmetry_projection.enabled", True)
  cfg.set("network.symmetry_projection.group", "inversion")
  cfg.set("network.symmetry_projection.target", 1.0)
  cfg.set("optim.symmetry.enabled", True)
  cfg.set("optim.symmetry.group", "mirror")
  cfg.set("optim.symmetry.axis", 2)
  cfg.set("optim.symmetry.target", 1.0)
  cfg.set("optim.symmetry.weight", 0.1)
  cfg.set("optim.spin_energy", 0.1)
  cfg.set("observables.s2", True)
  cfg.set("observables.symmetry.enabled", True)
  cfg.set("observables.symmetry.group", "inversion")
  cfg.set("observables.symmetry.target", 1.0)

  cfg.set("optim.optimizer", optimizer)
  cfg.set("optim.lr.rate", 0.02)
  if optimizer == "ekspring":
    cfg.set("optim.ekspring.subsample_size", 16)
    cfg.set("optim.ekspring.use_ekfac", True)
    cfg.set("optim.ekspring.ekfac_mode", "trace_matched")
    cfg.set("optim.ekspring.use_pi_damping", True)
    cfg.set("optim.ekspring.use_oos_trust_region", True)
    cfg.set("optim.ekspring.oos_subsample_size", 16)
  else:
    cfg.set("optim.kspring.subsample_size", 16)
  cfg.validate()

  cpu_tr = fcpp.Trainer(cfg, seed=314, threads=4, verbose=False, write_outputs=False)
  cpu_tr.initialize()
  cpu_tr.burn_in(4)
  st_cpu = cpu_tr.step()
  assert np.isfinite(st_cpu["energy"])
  assert np.isfinite(st_cpu["symm_penalty"])
  assert np.isfinite(st_cpu["s2"])
  # Hard inversion projection guarantees <K_inv> == +1 to machine precision
  assert st_cpu["symm_err"] < 1e-9
  assert st_cpu["symm_var"] < 1e-9

  if HAS_CUDA:
    for prec in ("fp64", "fp32"):
      gpu_tr = fcpp.GpuTrainer(cfg, precision=prec, seed=314, verbose=False, write_outputs=False)
      gpu_tr.initialize()
      if prec == "fp64":
        # Exact CPU vs GPU FP64 evaluation parity under NodusFormer + SymmetryProjection
        gpu_tr.walkers = cpu_tr.walkers
        gpu_tr.params = cpu_tr.wavefunction.get_params()
        e_cpu, v_cpu = cpu_tr.evaluate_energy()
        e_gpu, v_gpu = gpu_tr.evaluate_energy()
        assert abs(e_cpu - e_gpu) < 1e-11
        assert abs(v_cpu - v_gpu) < 1e-10

      pre_losses = gpu_tr.pretrain(8)
      assert len(pre_losses) == 8 and np.all(np.isfinite(pre_losses))
      gpu_tr.burn_in(4)
      st_gpu = gpu_tr.step()
      assert np.isfinite(st_gpu["energy"])
      assert np.isfinite(st_gpu["symm_penalty"])
      assert np.isfinite(st_gpu["s2"])
      assert st_gpu["symm_err"] < (1e-9 if prec == "fp64" else 1e-4)
      if optimizer == "ekspring":
        assert np.isfinite(st_gpu["oos_fs_norm"]) and st_gpu["oos_fs_norm"] >= 0.0

      with tempfile.TemporaryDirectory() as tmpd:
        ckpt_path = gpu_tr.save_checkpoint(tmpd)
        assert gpu_tr.restore_checkpoint(ckpt_path)


def test_pyscf_fde_with_nodusformer_ekspring_ghmc():
  """End-to-end PR #2 + #3 + #4 + #5: PySCF FDE + super_mol SCF pretrain + NodusFormer + EK-SPRING v2."""
  # H2 (active A) ... He (frozen environment B)
  super_mol = gto.M(
      atom=[
          ("H", (0.0, 0.0, -0.70)),
          ("H", (0.0, 0.0, +0.70)),
          ("He", (0.0, 0.0, 4.20)),
      ],
      basis="6-31g",
      unit="Bohr",
      verbose=0,
  )
  bundle = build_nodus_fde_system(
      super_mol,
      atom_idx_A=[0, 1],
      grid_shape=(24, 24, 28),
      box_padding=4.0,
      divergence_method="analytical",
      include_const_energy="fixed_env",
  )

  overrides = _make_compact_nodusformer_overrides()
  overrides.update({
      "mcmc.kernel": "unr_ghmc",
      "mcmc.metric_drift": True,
      "optim.ekspring.subsample_size": 16,
      "optim.ekspring.use_ekfac": True,
      "optim.ekspring.use_oos_trust_region": True,
      "observables.s2": True,
      "optim.symmetry.enabled": True,
      "optim.symmetry.group": "mirror",
      "optim.symmetry.axis": 0,
      "optim.symmetry.target": 1.0,
      "optim.symmetry.weight": 0.05,
  })
  cfg = build_nodus_config_for_subsystem_A(
      bundle,
      batch_size=64,
      network_type="nodusformer",
      determinants=4,
      optimizer="ekspring",
      lr=0.02,
      pretrain_iterations=12,
      burn_in=6,
      mcmc_steps=4,
      iterations=4,
      overrides=overrides,
  )

  cpu_tr = fcpp.Trainer(cfg, seed=777, threads=4, verbose=False, write_outputs=False)
  configure_trainer_with_fde(cpu_tr, bundle)
  cpu_losses = cpu_tr.pretrain(12)
  assert len(cpu_losses) == 12 and cpu_losses[-1] < cpu_losses[0]
  cpu_tr.burn_in(6)
  cpu_hist = cpu_tr.run(3)
  assert np.all(np.isfinite(cpu_hist["energy"]))
  assert np.all(np.isfinite(cpu_hist["s2"]))

  if HAS_CUDA:
    for prec in ("fp64", "fp32"):
      gpu_tr = fcpp.GpuTrainer(cfg, precision=prec, seed=777, verbose=False, write_outputs=False)
      configure_trainer_with_fde(gpu_tr, bundle)
      gpu_losses = gpu_tr.pretrain(12)
      assert len(gpu_losses) == 12 and gpu_losses[-1] < gpu_losses[0]
      gpu_tr.burn_in(6)
      gpu_hist = gpu_tr.run(3)
      assert np.all(np.isfinite(gpu_hist["energy"]))
      assert np.all(np.isfinite(gpu_hist["s2"]))


def test_nodusformer_multistate_nes_vmc_ekspring():
  """PR #2 (EK-SPRING v2 + UNR-GHMC) + PR #4 (NodusFormer) + PR #6 (Multi-State NES-VMC)."""
  cfg = fcpp.FermiNetConfig.preset("he")
  cfg.batch_size = 32
  cfg.set("system.states", 2)
  cfg.set("pretrain.method", "none")
  for k, v in _make_compact_nodusformer_overrides().items():
    cfg.set(k, v)
  cfg.set("mcmc.kernel", "unr_ghmc")
  cfg.set("mcmc.steps", 3)
  cfg.set("mcmc.burn_in", 4)
  cfg.set("mcmc.metric_drift", True)
  cfg.set("optim.objective", "vmc")
  cfg.set("optim.optimizer", "ekspring")
  cfg.set("optim.lr.rate", 0.01)
  cfg.set("optim.ekspring.subsample_size", 16)
  cfg.set("optim.ekspring.use_ekfac", True)
  cfg.set("optim.ekspring.use_oos_trust_region", True)
  cfg.set("optim.ekspring.oos_subsample_size", 16)
  cfg.validate()

  cpu_tr = fcpp.Trainer(cfg, seed=909, threads=4, verbose=False, write_outputs=False)
  cpu_tr.initialize()
  cpu_tr.burn_in(3)
  st_cpu = cpu_tr.step()
  assert np.isfinite(st_cpu["energy"])

  if HAS_CUDA:
    for prec in ("fp64", "fp32"):
      gpu_tr = fcpp.GpuTrainer(cfg, precision=prec, seed=909, verbose=False, write_outputs=False)
      gpu_tr.initialize()
      if prec == "fp64":
        gpu_tr.walkers = cpu_tr.walkers
        gpu_tr.params = cpu_tr.wavefunction.get_params()
        e_cpu, _ = cpu_tr.evaluate_energy()
        e_gpu, _ = gpu_tr.evaluate_energy()
        assert abs(e_cpu - e_gpu) < 1e-10
      gpu_tr.burn_in(3)
      st_gpu = gpu_tr.step()
      assert np.isfinite(st_gpu["energy"])


def test_nodusformer_fde_basis_anchored_excited_vmc():
  """PR #4 (NodusFormer) + PR #5 (FDE) + PR #6 (BasisAnchor + PointGroupSymmetry + FP32->FP64 Diagnostics)."""
  cfg = fcpp.FermiNetConfig.preset("h2")
  cfg.batch_size = 48
  cfg.set("pretrain.method", "hf")
  cfg.set("pretrain.iterations", 6)
  for k, v in _make_compact_nodusformer_overrides().items():
    cfg.set(k, v)
  cfg.set("mcmc.kernel", "unr_ghmc")
  cfg.set("mcmc.steps", 3)
  cfg.set("mcmc.burn_in", 4)
  cfg.set("optim.optimizer", "kfac")
  cfg.set("optim.lr.rate", 0.01)
  cfg.set("optim.basis_anchor.enabled", True)
  cfg.set("optim.basis_anchor.anchor_batch_size", 64)
  cfg.set("optim.basis_anchor.pretrain_orbital_iterations", 6)
  cfg.set("optim.basis_anchor.pretrain_iterations", 8)
  cfg.set("optim.basis_anchor.penalty_weights", "5.0")
  cfg.validate()

  sys_spec = cfg.system_spec()
  shells = [
      fcpp.BasisShellSpec.single_primitive(0, 0, 1.2),
      fcpp.BasisShellSpec.single_primitive(1, 0, 1.2),
  ]
  ao_params = fcpp.build_ao_params(sys_spec, shells, is_cart=False)
  mo = np.array([[1.0 / np.sqrt(2.0), 1.0 / np.sqrt(2.0)],
                 [1.0 / np.sqrt(2.0), -1.0 / np.sqrt(2.0)]], dtype=np.float64)
  det_gs = fcpp.canonicalize_determinants([1.0], [[0]], [[0]], 1, 1)
  ref_gs = fcpp.BasisAnchorWavefunction(sys_spec, fcpp.build_ref_params(ao_params, mo, None, det_gs))
  det_ex = fcpp.canonicalize_determinants(
      [1.0 / np.sqrt(2.0), 1.0 / np.sqrt(2.0)], [[0], [1]], [[1], [0]], 1, 1
  )
  ref_ex = fcpp.BasisAnchorWavefunction(sys_spec, fcpp.build_ref_params(ao_params, mo, None, det_ex))

  pg_symm = fcpp.build_d2h_symmetry(sys_spec, "SU+", omega_symm=1.0, omega_symm_var=1.0)
  assert fcpp.verify_nuclear_invariance(sys_spec, pg_symm)

  # Symmetric FDE potential preserving D_{inf h} / D_{2h} symmetry
  nx, ny, nz = 12, 12, 16
  origin = np.array([-3.0, -3.0, -4.0], dtype=np.float64)
  spacings = np.array([6.0 / (nx - 1), 6.0 / (ny - 1), 8.0 / (nz - 1)], dtype=np.float64)
  xs = origin[0] + np.arange(nx) * spacings[0]
  ys = origin[1] + np.arange(ny) * spacings[1]
  zs = origin[2] + np.arange(nz) * spacings[2]
  X, Y, Z = np.meshgrid(xs, ys, zs, indexing="ij")
  v_grid = -0.05 * np.exp(-0.2 * (X**2 + Y**2 + Z**2))
  r_B = np.array([[0.0, 0.0, -5.0], [0.0, 0.0, +5.0]], dtype=np.float64)
  q_B = np.array([0.1, 0.1], dtype=np.float64)
  fde_spec = fcpp.FDEPotentialSpec(v_grid, origin, spacings, r_B, q_B, -0.02)

  cpu_tr = fcpp.Trainer(cfg, seed=515, threads=4, verbose=False, write_outputs=False)
  cpu_tr.set_fde(fde_spec)
  cpu_tr.set_anchor_references([ref_gs])
  cpu_tr.set_point_group_symmetry(pg_symm)
  cpu_tr.initialize()
  cpu_tr.burn_in(3)
  st_cpu = cpu_tr.step()
  assert np.isfinite(st_cpu["energy"])

  if HAS_CUDA:
    gpu_tr = fcpp.GpuTrainer(cfg, precision="fp32", seed=515, verbose=False, write_outputs=False)
    gpu_tr.set_fde(fde_spec)
    gpu_tr.set_anchor_references([ref_gs], pretrain_target_ref=ref_ex)
    gpu_tr.set_point_group_symmetry(pg_symm)
    gpu_tr.initialize()
    pre_losses = gpu_tr.pretrain(6)
    assert len(pre_losses) == 2 and np.all(np.isfinite(pre_losses))
    gpu_tr.burn_in(3)
    st_gpu = gpu_tr.step()
    assert np.isfinite(st_gpu["energy"])
    diag = gpu_tr.evaluate_excited_diagnostics(
        n_energy_samples=128, n_guide_samples=128, promote_fp64=True
    )
    assert np.isfinite(diag["final_energy"])
    assert np.isfinite(diag["s2"])
    assert len(diag["anchors"]) == 1
    assert "symmetry" in diag and np.isfinite(diag["symmetry"]["max_abs_err"])


@pytest.mark.parametrize("optimizer", ["adam", "ekspring"])
def test_scalar_zora_nodusformer_fde_ekspring_cpu_gpu(optimizer: str):
  """Cross-PR #2 + #4 + #5 + #7 + #8: Scalar ZORA + Scaled ZORA + NodusFormer + FDE + Adam/EK-SPRING."""
  cfg = fcpp.FermiNetConfig.preset("he")
  cfg.batch_size = 32
  cfg.set("pretrain.method", "none")
  for k, v in _make_compact_nodusformer_overrides().items():
    cfg.set(k, v)
  cfg.set("network.zora_features", True)
  cfg.set("system.relativistic.hamiltonian", "zora")
  cfg.set("system.relativistic.zora_potential", "screened")
  cfg.set("system.relativistic.nuclear_singularity", True)
  cfg.set("observables.zora_scaled", True)
  cfg.set("observables.s2", True)
  cfg.set("mcmc.kernel", "unr_ghmc")
  cfg.set("mcmc.steps", 3)
  cfg.set("mcmc.burn_in", 4)
  cfg.set("optim.optimizer", optimizer)
  cfg.set("optim.lr.rate", 0.01)
  if optimizer == "ekspring":
    cfg.set("optim.ekspring.subsample_size", 16)
    cfg.set("optim.ekspring.use_ekfac", True)
    cfg.set("optim.ekspring.use_oos_trust_region", True)
    cfg.set("optim.ekspring.oos_subsample_size", 16)
  cfg.validate()

  nx, ny, nz = 10, 10, 10
  origin = np.array([-3.0, -3.0, -3.0], dtype=np.float64)
  spacings = np.array([6.0 / (nx - 1)] * 3, dtype=np.float64)
  xs = origin[0] + np.arange(nx) * spacings[0]
  X, Y, Z = np.meshgrid(xs, xs, xs, indexing="ij")
  v_grid = -0.03 * np.exp(-0.25 * (X**2 + Y**2 + Z**2))
  fde_spec = fcpp.FDEPotentialSpec(
      v_grid, origin, spacings, np.array([[0.0, 0.0, 5.0]]), np.array([0.05]), -0.01
  )

  cpu_tr = fcpp.Trainer(cfg, seed=808, threads=4, verbose=False, write_outputs=False)
  cpu_tr.set_fde(fde_spec)
  cpu_tr.initialize()
  cpu_tr.burn_in(3)

  if HAS_CUDA:
    gpu_tr = fcpp.GpuTrainer(cfg, precision="fp64", seed=808, verbose=False, write_outputs=False)
    gpu_tr.set_fde(fde_spec)
    gpu_tr.initialize()
    gpu_tr.walkers = cpu_tr.walkers
    gpu_tr.params = cpu_tr.wavefunction.get_params()
    e_cpu, v_cpu = cpu_tr.evaluate_energy()
    e_gpu, v_gpu = gpu_tr.evaluate_energy()
    assert abs(e_cpu - e_gpu) < 1e-10
    assert abs(v_cpu - v_gpu) < 1e-9

    gpu_tr.burn_in(3)
    st_gpu = gpu_tr.step()
    assert np.isfinite(st_gpu["energy"])
    assert st_gpu["zora_d_ibp"] > 0.0
    assert np.isfinite(st_gpu["zora_scaled_energy"])
    assert np.isfinite(st_gpu["s2"])

  st_cpu = cpu_tr.step()
  assert np.isfinite(st_cpu["energy"])
  # Verify grad_r_cached_ fix: zora_d_ibp must be strictly positive even under Adam!
  assert st_cpu["zora_d_ibp"] > 0.0
  assert np.isfinite(st_cpu["zora_scaled_energy"])
  assert np.isfinite(st_cpu["s2"])

  if optimizer == "adam":
    cfg_bp = fcpp.FermiNetConfig.preset("he")
    cfg_bp.batch_size = 32
    cfg_bp.set("pretrain.method", "none")
    for k, v in _make_compact_nodusformer_overrides().items():
      cfg_bp.set(k, v)
    cfg_bp.set("observables.breit_pauli", True)
    cfg_bp.set("mcmc.steps", 2)
    cfg_bp.set("mcmc.burn_in", 2)
    cfg_bp.set("optim.optimizer", "adam")
    cfg_bp.validate()
    bp_cpu = fcpp.Trainer(cfg_bp, seed=809, threads=4, verbose=False, write_outputs=False)
    bp_cpu.initialize()
    bp_cpu.burn_in(2)
    st_bp_cpu = bp_cpu.step()
    assert np.isfinite(st_bp_cpu["bp_total"]) and st_bp_cpu["bp_mv"] != 0.0
    if HAS_CUDA:
      bp_gpu = fcpp.GpuTrainer(cfg_bp, precision="fp64", seed=809, verbose=False, write_outputs=False)
      bp_gpu.initialize()
      bp_gpu.burn_in(2)
      st_bp_gpu = bp_gpu.step()
      assert np.isfinite(st_bp_gpu["bp_total"]) and st_bp_gpu["bp_mv"] != 0.0


def test_spinor_zora_so_and_cross_pr_validation_guards():
  """PR #7 (batched KFAC) + PR #8 (2c Spinor ZORA-SOC + Thomson cusp + BP-SO-2e) + config guards."""
  # Verify explicit validation guards for incompatible cross-PR combinations
  bad1 = fcpp.FermiNetConfig.preset("he")
  bad1.set("system.relativistic.hamiltonian", "zora_so")
  bad1.set("network.network_type", "nodusformer")
  with pytest.raises(ValueError, match="spinor"):
    bad1.validate()

  bad2 = fcpp.FermiNetConfig.preset("he")
  bad2.set("system.relativistic.hamiltonian", "zora_so")
  bad2.set("optim.optimizer", "ekspring")
  with pytest.raises(ValueError, match="spinor"):
    bad2.validate()

  bad3 = fcpp.FermiNetConfig.preset("he")
  bad3.set("network.network_type", "nodusformer")
  bad3.set("network.jastrow", "spatial_ee")
  with pytest.raises(ValueError, match="spatial_ee"):
    bad3.validate()

  # End-to-end 2c Spinor ZORA-SOC + Thomson cusp + KFAC on CPU & GPU
  cfg = fcpp.FermiNetConfig.preset("li")
  cfg.batch_size = 24
  cfg.set("pretrain.method", "hf")
  cfg.set("pretrain.iterations", 4)
  cfg.set("network.network_type", "psiformer")
  cfg.set("network.determinants", 2)
  cfg.set("network.jastrow", "simple_ee")
  cfg.set("network.psiformer.num_layers", 1)
  cfg.set("network.psiformer.num_heads", 2)
  cfg.set("network.psiformer.heads_dim", 8)
  cfg.set("network.psiformer.mlp_hidden_dims", "16")
  cfg.set("system.relativistic.hamiltonian", "zora_so")
  cfg.set("system.relativistic.spin_representation", "discrete")
  cfg.set("system.relativistic.nuclear_singularity", True)
  cfg.set("system.relativistic.thomson_cusp", True)
  cfg.set("observables.zora_scaled", True)
  cfg.set("observables.spin_orbit", True)
  cfg.set("observables.bp_so_2e", True)
  cfg.set("observables.s2", True)
  cfg.set("mcmc.steps", 2)
  cfg.set("mcmc.burn_in", 2)
  cfg.set("optim.optimizer", "kfac")
  cfg.set("optim.lr.rate", 0.01)
  cfg.validate()

  cpu_tr = fcpp.Trainer(cfg, seed=606, threads=4, verbose=False, write_outputs=False)
  cpu_pre = cpu_tr.pretrain(4)
  assert len(cpu_pre) == 4 and np.all(np.isfinite(cpu_pre))
  cpu_tr.burn_in(2)

  if HAS_CUDA:
    for prec in ("fp64", "fp32"):
      gpu_tr = fcpp.GpuTrainer(cfg, precision=prec, seed=606, verbose=False, write_outputs=False)
      gpu_tr.initialize()
      if prec == "fp64":
        gpu_tr.walkers = cpu_tr.walkers
        gpu_tr.spins = cpu_tr.spins
        gpu_tr.params = cpu_tr.wavefunction.get_params()
        e_cpu, _ = cpu_tr.evaluate_energy()
        e_gpu, _ = gpu_tr.evaluate_energy()
        assert abs(e_cpu - e_gpu) < 1e-9
      gpu_pre = gpu_tr.pretrain(4)
      assert len(gpu_pre) == 4 and np.all(np.isfinite(gpu_pre))
      gpu_tr.burn_in(2)
      st_gpu = gpu_tr.step()
      assert np.isfinite(st_gpu["energy"])
      assert st_gpu["zora_d_ibp"] > 0.0
      assert np.isfinite(st_gpu["e_so"])
      assert np.isfinite(st_gpu["bp_so_2e"])
      assert np.isfinite(st_gpu["s2"])

  st_cpu = cpu_tr.step()
  assert np.isfinite(st_cpu["energy"])
  assert st_cpu["zora_d_ibp"] > 0.0
  assert np.isfinite(st_cpu["e_so"])
  assert np.isfinite(st_cpu["bp_so_2e"])
  assert np.isfinite(st_cpu["s2"])
