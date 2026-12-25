"""Regression tests for pybind11 bindings safety, API alignment, NodusFormerConfig, and GIL."""
from __future__ import annotations

import threading
import time

import numpy as np
import pytest

fc = pytest.importorskip("ferminet_cpp")


def _make_he_system():
    return fc.SystemSpec([fc.Atom("He", 2, [0.0, 0.0, 0.0])], [1, 1])


def _make_li_system():
    return fc.SystemSpec([fc.Atom("Li", 3, [0.0, 0.0, 0.0])], [2, 1])


def _make_small_nf(sys, seed=42):
    cfg = fc.NodusFormerConfig()
    cfg.num_layers = 1
    cfg.embed_dim = 8
    cfg.num_heads = 1
    cfg.heads_dim = 4
    cfg.qk_dim = 2
    cfg.mlp_hidden_dims = [8]
    cfg.determinants = 2
    cfg.lowrank_rank = 2
    return fc.NodusFormerWavefunction(sys, cfg, seed=seed)


# ---------------------------------------------------------------------------
# P0.1a: FDEPotentialSpec validation & overflow
# ---------------------------------------------------------------------------


def test_fde_spec_shape_validation_and_overflow():
    v = np.zeros((4, 4, 4), dtype=np.float64)
    origin = np.array([0.0, 0.0, 0.0])
    spacings = np.array([0.5, 0.5, 0.5])
    r_b = np.array([[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]])
    q_b = np.array([1.0, 1.0])

    # Constructor: mismatched beta shape
    with pytest.raises(ValueError):
        fc.FDEPotentialSpec(v, origin, spacings, r_b, q_b, v_emb_beta_3d=np.zeros((4, 4, 5)))

    # Constructor: mismatched r_atoms_B / q_eff_B
    with pytest.raises(ValueError):
        fc.FDEPotentialSpec(v, origin, spacings, r_b, np.array([1.0]))

    spec = fc.FDEPotentialSpec(v, origin, spacings, r_b, q_b)
    assert spec.v_emb_3d.shape == (4, 4, 4)

    # Beta setter mismatch
    with pytest.raises(ValueError):
        spec.v_emb_beta_3d = np.zeros((4, 5, 4))
    with pytest.raises(ValueError):
        spec.set_spin_potential(v_emb_beta_3d=np.zeros((4, 5, 4)))
    with pytest.raises(ValueError):
        spec.bspline_coeffs_beta_3d = np.zeros((4, 4, 5))

    # Overflow / negative / >INT_MAX grid_shape
    with pytest.raises(ValueError):
        spec.grid_shape = [-1, 4, 4]
    with pytest.raises(ValueError):
        spec.grid_shape = [1 << 32, 1, 1]
    with pytest.raises(ValueError):
        spec.grid_shape = [2000000, 2000000, 2000000]
    with pytest.raises(ValueError):
        spec.macro_grid_shape = [2000000, 2000000, 2000000]

    # Mutated grid_shape mismatched with v_emb_3d must raise ValueError on getter, not OOB copy
    spec.grid_shape = [5, 5, 5]
    with pytest.raises(ValueError):
        _ = spec.v_emb_3d
    spec.grid_shape = [4, 4, 4]

    # Safe getters when r_atoms_B/q_eff_B/near_r_B/pol_coords temporarily differ
    spec.q_eff_B = np.array([1.0, 2.0, 3.0])
    assert spec.r_atoms_B.shape == (2, 3)
    with pytest.raises(ValueError):
        spec.validate()

    spec2 = fc.FDEPotentialSpec()
    spec2.near_Z_B = np.array([8.0, 1.0])
    assert spec2.near_r_B.shape == (0, 3)

    # Half-specified set_polarizable args must fail
    pol_coords = np.array([[2.0, 0.0, 0.0]])
    pol_alpha = np.array([1.5])
    pol_mu = np.array([[0.1, 0.0, 0.0]])
    with pytest.raises(ValueError):
        spec.set_polarizable(pol_coords, pol_alpha, pol_mu, r_atoms_A=np.zeros((1, 3)))
    with pytest.raises(ValueError):
        spec.set_polarizable(pol_coords, pol_alpha, pol_mu, z_atoms_A=np.array([2.0]))


# ---------------------------------------------------------------------------
# P0.1b: KfacOptimizer.step & SpringOptimizer.step local_energy checks
# ---------------------------------------------------------------------------


def test_cpu_optimizer_step_validation():
    sys_he = _make_he_system()
    wf = _make_small_nf(sys_he)
    wf_other = _make_small_nf(_make_li_system())
    walkers = np.random.default_rng(1).normal(size=(4, sys_he.coord_dim()))

    kfac = fc.KfacOptimizer(wf)
    spring = fc.SpringOptimizer(wf)

    for opt in (kfac, spring):
        # Short 1D local_energy
        with pytest.raises(ValueError):
            opt.step(wf, walkers, np.ones(2))
        # 2D local_energy
        with pytest.raises(ValueError):
            opt.step(wf, walkers, np.ones((2, 2)))
        # Mismatched wavefunction
        walkers_li = np.random.default_rng(2).normal(size=(4, _make_li_system().coord_dim()))
        with pytest.raises(ValueError):
            opt.step(wf_other, walkers_li, np.ones(4))

    # Same num_params, different param_blocks metadata -> SpringOptimizer.step & KfacOptimizer.step must reject
    cfg_alt = fc.NodusFormerConfig()
    cfg_alt.num_layers = 1
    cfg_alt.embed_dim = 8
    cfg_alt.num_heads = 1
    cfg_alt.heads_dim = 4
    cfg_alt.qk_dim = 2
    cfg_alt.mlp_hidden_dims = [8]
    cfg_alt.determinants = 2
    cfg_alt.lowrank_rank = 2
    cfg_alt.lowrank_v_kfac_kronecker = not wf.config.lowrank_v_kfac_kronecker
    wf_same_np_diff_blocks = fc.NodusFormerWavefunction(sys_he, cfg_alt, seed=42)
    assert wf_same_np_diff_blocks.num_params == wf.num_params
    for opt in (kfac, spring):
        with pytest.raises(ValueError):
            opt.step(wf_same_np_diff_blocks, walkers, np.ones(4))


def test_cpu_evaluator_orbitals_and_negative_arg_guards():
    sys_he = _make_he_system()
    sys_li = _make_li_system()
    wf_he = _make_small_nf(sys_he)
    wf_li = _make_small_nf(sys_li)
    ham_he = fc.LocalEnergyEvaluator(sys_he)

    pos_li = np.zeros((2, sys_li.coord_dim()), dtype=np.float64)
    # LocalEnergyEvaluator.{local_energy, breakdown, local_energy_spinor} system mismatch & row checks
    with pytest.raises(ValueError):
        ham_he.local_energy(wf_li, pos_li)
    with pytest.raises(ValueError):
        ham_he.breakdown(wf_li, np.zeros((3, 3), dtype=np.float64))
    with pytest.raises(ValueError):
        ham_he.breakdown(wf_he, np.zeros((1, 3), dtype=np.float64))
    with pytest.raises(ValueError):
        ham_he.breakdown(wf_he, np.zeros((3, 3), dtype=np.float64))

    sp_he = fc.SpinorWavefunction(
        sys_he, backbone="psiformer", determinants=2, num_layers=1, num_heads=1, heads_dim=4, mlp_hidden_dims=[8]
    )
    sp_li = fc.SpinorWavefunction(
        sys_li, backbone="psiformer", determinants=2, num_layers=1, num_heads=1, heads_dim=4, mlp_hidden_dims=[8]
    )
    # Non-relativistic LocalEnergyEvaluator must reject local_energy_spinor
    with pytest.raises(ValueError):
        ham_he.local_energy_spinor(sp_he, np.zeros((2, 6)), np.ones((2, 2)))
    ham_rel_he = fc.LocalEnergyEvaluator(sys_he, relativistic="zora_so", spin_orbit=True)
    with pytest.raises(ValueError):
        ham_rel_he.local_energy_spinor(sp_li, np.zeros((2, 9)), np.ones((2, 3)))

    # CoreHoleProjector.eval_batch system mismatch
    basis_li = fc.AOBasis.sto3g(sys_li)
    orb_li = fc.CoreOrbitalSpec(basis_li, np.eye(basis_li.num_ao)[0], atom_index=0)
    proj_li = fc.CoreHoleProjector(sys_li, orb_li, fc.CoreHoleOptions(hole_spin=1, num_electrons=2))
    with pytest.raises(ValueError):
        proj_li.eval_batch(wf_he, np.zeros((2, sys_he.coord_dim())))

    # .orbitals(R) row-count checks on FermiNet, NodusFormer, FirNodusFormer
    fn_he = fc.FermiNetWavefunction(sys_he, hidden_dims=[(8, 4)], determinants=2)
    fir_he = fc.FirNodusFormerWavefunction(
        sys_he, num_layers=1, embed_dim=8, num_heads=1, heads_dim=4, qk_dim=2,
        mlp_hidden_dims=[8], determinants=2, lowrank_rank=2, num_registers=2, register_dim=4, register_mlp_dim=8
    )
    for w in (fn_he, wf_he, fir_he):
        assert len(w.orbitals(np.zeros((2, 3), dtype=np.float64))) >= 1
        with pytest.raises(ValueError):
            w.orbitals(np.zeros((1, 3), dtype=np.float64))
        with pytest.raises(ValueError):
            w.orbitals(np.zeros((3, 3), dtype=np.float64))

    # Negative integer dimension/count checks on LapNetWavefunction & FirNodusFormerWavefunction
    with pytest.raises(ValueError):
        fc.LapNetWavefunction(sys_he, num_layers=-1)
    with pytest.raises(ValueError):
        fc.LapNetWavefunction(sys_he, num_local_updates=-1)
    with pytest.raises(ValueError):
        fc.FirNodusFormerWavefunction(sys_he, num_layers=-1)
    with pytest.raises(ValueError):
        fc.FirNodusFormerWavefunction(sys_he, mlp_hidden_dims=[-4])
    with pytest.raises(ValueError):
        fc.FirNodusFormerWavefunction(sys_he, dense_steps=[-1])
    with pytest.raises(ValueError):
        fc.FirNodusFormerWavefunction(sys_he, states=-1)

    # Python native preset helpers include 'compact', 'pair_jastrow_cutoff', and 'zora_features'
    from nodusformer import NODUSFORMER_PRESETS, nodusformer_preset_options

    assert "compact" in NODUSFORMER_PRESETS
    compact_opts = nodusformer_preset_options("compact")
    assert "pair_jastrow_cutoff" in compact_opts
    assert "zora_features" in compact_opts


# ---------------------------------------------------------------------------
# P0.1e: None guards
# ---------------------------------------------------------------------------


def test_none_guards_cpu():
    sys_he = _make_he_system()
    cfg = fc.FermiNetConfig.preset("he")
    trainer = fc.Trainer(cfg, verbose=False, write_outputs=False)

    with pytest.raises((TypeError, ValueError)):
        trainer.set_scf(None)
    with pytest.raises(ValueError):
        trainer.set_anchor_references([None])

    ham = fc.LocalEnergyEvaluator(sys_he)
    wf = _make_small_nf(sys_he)
    with pytest.raises((TypeError, ValueError)):
        fc.VmcLossEvaluator(None, wf)
    with pytest.raises((TypeError, ValueError)):
        fc.VmcLossEvaluator(ham, None)


# ---------------------------------------------------------------------------
# Stage 3.1a: NodusFormerConfig & kwargs adapter
# ---------------------------------------------------------------------------


def test_nodusformer_config_and_kwargs_parity():
    sys_he = _make_he_system()
    pos = np.random.default_rng(7).normal(size=(3, sys_he.coord_dim()))

    cfg_default = fc.NodusFormerConfig()
    wf_from_cfg = fc.NodusFormerWavefunction(sys_he, cfg_default, seed=13)
    wf_from_empty_kw = fc.NodusFormerWavefunction(sys_he, seed=13)
    assert wf_from_cfg.num_params == wf_from_empty_kw.num_params
    s1, l1 = wf_from_cfg.log_psi(pos)
    s2, l2 = wf_from_empty_kw.log_psi(pos)
    np.testing.assert_array_equal(s1, s2)
    np.testing.assert_allclose(l1, l2, rtol=1e-12, atol=1e-12)

    cfg = fc.NodusFormerConfig()
    cfg.num_layers = 2
    cfg.embed_dim = 16
    cfg.num_heads = 2
    cfg.heads_dim = 4
    cfg.qk_dim = 4
    cfg.mlp_hidden_dims = [16]
    cfg.dense_steps = [1]
    cfg.determinants = 2
    cfg.lowrank_rank = 2
    cfg.attn_mode = "hybrid"
    cfg.use_attn_out_proj = True
    cfg.use_det_weights = True
    cfg.envelope_sigma_min = 0.05
    cfg.pair_rbf_profile = "core_resolved"
    cfg.use_l0_residual = True
    cfg.use_mb_jastrow = True
    cfg.mb_jastrow_hidden_dim = 12
    cfg.use_en_jastrow = True
    cfg.en_jastrow_init_cusp_frac = 0.5
    cfg.normalize_envelope_pi = True
    cfg.normalize_lowrank_heads = True
    cfg.zora_envelope_init = True
    cfg.lowrank_v_kfac_kronecker = True

    wf_a = fc.NodusFormerWavefunction(sys_he, cfg, seed=99)
    wf_b = fc.NodusFormerWavefunction(
        sys_he,
        seed=99,
        num_layers=2,
        embed_dim=16,
        num_heads=2,
        heads_dim=4,
        qk_dim=4,
        mlp_hidden_dims=[16],
        dense_steps=[1],
        determinants=2,
        lowrank_rank=2,
        attn_mode="hybrid",
        use_attn_out_proj=True,
        use_det_weights=True,
        envelope_sigma_min=0.05,
        pair_rbf_profile="core_resolved",
        use_l0_residual=True,
        use_mb_jastrow=True,
        mb_jastrow_hidden_dim=12,
        use_en_jastrow=True,
        en_jastrow_init_cusp_frac=0.5,
        normalize_envelope_pi=True,
        normalize_lowrank_heads=True,
        zora_envelope_init=True,
        lowrank_v_kfac_kronecker=True,
    )
    assert wf_a.num_params == wf_b.num_params
    assert wf_a.config.attn_mode == "hybrid"
    sa, la, ga, lapa = wf_a.jet(pos)
    sb, lb, gb, lapb = wf_b.jet(pos)
    np.testing.assert_array_equal(sa, sb)
    np.testing.assert_allclose(la, lb, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(ga, gb, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(lapa, lapb, rtol=1e-12, atol=1e-12)

    with pytest.raises(TypeError):
        fc.NodusFormerWavefunction(sys_he, definitely_not_a_valid_kwarg=123)


# ---------------------------------------------------------------------------
# P1.3a: API alignment (jet 4-tuple, param_grad, Trainer.run keys, GIL)
# ---------------------------------------------------------------------------


def test_cpu_jet_param_grad_and_trainer_run_alignment():
    sys_he = _make_he_system()
    wf = _make_small_nf(sys_he)
    pos = np.random.default_rng(11).normal(size=(5, sys_he.coord_dim()))
    sign, logabs = wf.log_psi(pos)

    jsign, jlogabs, jgrad, jlap = wf.jet(pos)
    np.testing.assert_array_equal(jsign, sign)
    np.testing.assert_allclose(jlogabs, logabs, rtol=1e-12, atol=1e-12)
    assert jgrad.shape == (5, sys_he.coord_dim())
    assert jlap.shape == (5,)

    # param_grad contract
    scores = wf.param_grad(pos)
    assert scores.shape == (5, wf.num_params)

    weights = np.array([0.2, -0.5, 0.1, 0.7, -0.3])
    grad_only = wf.param_grad(pos, weights)
    assert grad_only.shape == (wf.num_params,)
    np.testing.assert_allclose(grad_only, weights @ scores, rtol=1e-11, atol=1e-11)

    grad_pair, scores_pair = wf.param_grad(pos, weights, True)
    np.testing.assert_allclose(grad_pair, grad_only, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(scores_pair, scores, rtol=1e-12, atol=1e-12)

    grad_sum = wf.param_grad(pos, None, False)
    np.testing.assert_allclose(grad_sum, scores.sum(axis=0), rtol=1e-11, atol=1e-11)

    grad_sum2, scores2 = wf.param_grad(pos, None, True)
    np.testing.assert_allclose(grad_sum2, grad_sum, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(scores2, scores, rtol=1e-12, atol=1e-12)

    # Trainer.run keys
    cfg = fc.FermiNetConfig.preset("he")
    for k, v in (
        ("batch_size", 8),
        ("network.network_type", "nodusformer"),
        ("network.determinants", 2),
        ("network.nodusformer.num_layers", 1),
        ("network.nodusformer.embed_dim", 8),
        ("network.nodusformer.num_heads", 1),
        ("network.nodusformer.heads_dim", 4),
        ("network.nodusformer.qk_dim", 2),
        ("network.nodusformer.mlp_hidden_dims", [8]),
        ("network.nodusformer.lowrank_rank", 2),
        ("pretrain.method", "none"),
        ("mcmc.burn_in", 0),
        ("mcmc.steps", 1),
        ("optim.optimizer", "adam"),
    ):
        cfg.set(k, v)
    tr = fc.Trainer(cfg, seed=5, threads=1, verbose=False, write_outputs=False)
    tr.initialize()
    hist = tr.run(2)
    assert "step_time_ms" in hist
    assert len(hist["step_time_ms"]) == 2
    assert np.all(hist["step_time_ms"] >= 0.0)


def test_gil_released_multithreaded_cpu_eval():
    sys_he = _make_he_system()
    wf = _make_small_nf(sys_he)
    ham = fc.LocalEnergyEvaluator(sys_he)
    pos = np.random.default_rng(21).normal(size=(16, sys_he.coord_dim()))
    errors = []
    stop_tick = threading.Event()
    ticks = [0]

    def ticker():
        while not stop_tick.is_set():
            ticks[0] += 1
            time.sleep(0.001)

    def worker(seed):
        try:
            for _ in range(5):
                wf.log_psi(pos)
                wf.jet(pos)
                ham.local_energy(wf, pos, seed, 0)
        except Exception as exc:  # pragma: no cover
            errors.append(exc)

    t_tick = threading.Thread(target=ticker)
    threads = [threading.Thread(target=worker, args=(i,)) for i in range(4)]
    t_tick.start()
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    stop_tick.set()
    t_tick.join()
    assert not errors
    assert ticks[0] >= 1


# ---------------------------------------------------------------------------
# CUDA safety & API parity tests (P0.1c, P0.1d, P0.1e, P1.2e, P1.3a, Stage 3.1a)
# ---------------------------------------------------------------------------


def _require_cuda():
    if not fc.has_cuda_support() or fc.cuda_device_count() <= 0:
        pytest.skip("CUDA GPU not available")


def test_cuda_bindings_safety_and_api_alignment():
    _require_cuda()
    sys_he = _make_he_system()
    sys_li = _make_li_system()
    ctx = fc.CudaContext(device_id=0, arena_mb=64, precision="fp32")

    cfg = fc.NodusFormerConfig()
    cfg.num_layers = 1
    cfg.embed_dim = 8
    cfg.num_heads = 1
    cfg.heads_dim = 4
    cfg.qk_dim = 2
    cfg.mlp_hidden_dims = [8]
    cfg.determinants = 2
    cfg.lowrank_rank = 2

    cpu_he = fc.NodusFormerWavefunction(sys_he, cfg, seed=42)
    gpu_he = fc.GpuNodusFormerF32(sys_he, cfg, seed=42, ctx=ctx)
    gpu_he_kw = fc.GpuNodusFormerF32(
        sys_he,
        seed=42,
        ctx=ctx,
        num_layers=1,
        embed_dim=8,
        num_heads=1,
        heads_dim=4,
        qk_dim=2,
        mlp_hidden_dims=[8],
        determinants=2,
        lowrank_rank=2,
    )
    assert gpu_he.num_params == cpu_he.num_params == gpu_he_kw.num_params

    pos = np.random.default_rng(31).normal(size=(4, sys_he.coord_dim()))
    s_cpu, l_cpu, g_cpu, lap_cpu = cpu_he.jet(pos)
    s_gpu, l_gpu, g_gpu, lap_gpu = gpu_he.jet(pos)
    np.testing.assert_array_equal(s_gpu, s_cpu)
    np.testing.assert_allclose(l_gpu, l_cpu, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(g_gpu, g_cpu, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(lap_gpu, lap_cpu, rtol=1e-3, atol=1e-3)

    # param_grad CPU/GPU parity
    scores_gpu = gpu_he.param_grad(pos)
    assert scores_gpu.shape == (4, gpu_he.num_params)
    w = np.array([0.2, -0.3, 0.5, -0.1])
    grad_gpu, scores_gpu2 = gpu_he.param_grad(pos, w, True)
    np.testing.assert_allclose(scores_gpu2, scores_gpu, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(grad_gpu, w @ scores_gpu, rtol=1e-4, atol=1e-4)

    # P0.1d & P1.2e: GpuSpringOptimizer & GpuKfacOptimizer safety + valid F32 step
    gpu_li = fc.GpuNodusFormerF32(sys_li, cfg, seed=42, ctx=ctx)
    pos_li = np.random.default_rng(32).normal(size=(4, sys_li.coord_dim()))
    el = np.array([-2.8, -2.9, -2.7, -2.85])

    spr = fc.GpuSpringOptimizerF32(gpu_he)
    kfac = fc.GpuKfacOptimizerF32(gpu_he)

    # Valid F32 steps (exercises pinned staging upload_from_f64 & ones_ptr)
    st_spr = spr.step(gpu_he, pos, el)
    st_kfac = kfac.step(gpu_he, pos, el)
    assert np.isfinite(st_spr["step_norm"])
    assert np.isfinite(st_kfac["step_norm"])

    # Mismatched wavefunction -> ValueError
    with pytest.raises(ValueError):
        spr.step(gpu_li, pos_li, el)
    with pytest.raises(ValueError):
        kfac.step(gpu_li, pos_li, el)

    # Mismatched local_energy -> ValueError
    with pytest.raises(ValueError):
        spr.step(gpu_he, pos, np.ones(2))
    with pytest.raises(ValueError):
        kfac.step(gpu_he, pos, np.ones((2, 2)))

    # Cross-object system mismatch -> ValueError
    gham_he = fc.GpuLocalEnergyF32(sys_he, ctx=ctx)
    gsmp_he = fc.GpuSamplerF32(sys_he, ctx=ctx)
    with pytest.raises(ValueError):
        gham_he.local_energy(gpu_li, pos_li)
    with pytest.raises(ValueError):
        gsmp_he.step(gpu_li, pos_li.copy())

    # Multi-GPU device_id mismatch + device rebind check if >= 2 GPUs visible
    if fc.cuda_device_count() >= 2:
        el_dev0_before = gham_he.local_energy(gpu_he, pos)
        ctx1 = fc.CudaContext(device_id=1, arena_mb=32, precision="fp32")
        gpu_he_dev1 = fc.GpuNodusFormerF32(sys_he, cfg, seed=42, ctx=ctx1)
        gham_dev1 = fc.GpuLocalEnergyF32(sys_he, ctx=ctx1)
        kfac_dev1 = fc.GpuKfacOptimizerF32(gpu_he_dev1)
        with pytest.raises(ValueError):
            spr.step(gpu_he_dev1, pos, el)
        with pytest.raises(ValueError):
            gham_he.local_energy(gpu_he_dev1, pos)
        # Ensure device_id=0 objects rebind properly after device_id=1 construction/calls
        st_kfac_dev1 = kfac_dev1.step(gpu_he_dev1, pos, el)
        assert np.isfinite(st_kfac_dev1["step_norm"])
        el_dev1 = gham_dev1.local_energy(gpu_he_dev1, pos)
        assert el_dev1.shape == (4,)
        assert np.all(np.isfinite(el_dev1))
        el_dev0_after = gham_he.local_energy(gpu_he, pos)
        np.testing.assert_allclose(el_dev0_after, el_dev0_before, rtol=1e-6, atol=1e-6)

    # P0.1c: GpuRelativisticEngine spin batch size check
    sp_cpu = fc.SpinorWavefunction(
        sys_he, backbone="psiformer", determinants=2, num_layers=1, num_heads=1, heads_dim=4, mlp_hidden_dims=[8]
    )
    sp_gpu = fc.GpuSpinorWavefunctionF32(sp_cpu, ctx=ctx)
    ham_rel = fc.LocalEnergyEvaluator(sys_he, relativistic="zora_so", spin_orbit=True)
    eng_gpu = fc.GpuRelativisticEngineF32(ham_rel, ctx=ctx)
    bad_spins = np.ones((2, sys_he.num_electrons()))
    with pytest.raises(ValueError):
        eng_gpu.zora_so_energy(sp_gpu, pos, bad_spins)
    with pytest.raises(ValueError):
        eng_gpu.so_ecp_energy(sp_gpu, pos, bad_spins)
    with pytest.raises(ValueError):
        eng_gpu.bp_so_2e_observable(sp_gpu, pos, bad_spins)

    # P0.1e: GpuTrainer None guards
    tcfg = fc.FermiNetConfig.preset("he")
    gtr = fc.GpuTrainer(tcfg, precision="fp32", verbose=False, write_outputs=False)
    with pytest.raises((TypeError, ValueError)):
        gtr.set_scf(None)
    with pytest.raises(ValueError):
        gtr.set_anchor_references([None])


def test_cuda_multithreaded_shared_context_parity():
    _require_cuda()
    sys_he = _make_he_system()
    ctx = fc.CudaContext(device_id=0, arena_mb=64, precision="fp64")

    cfg = fc.NodusFormerConfig()
    cfg.num_layers = 1
    cfg.embed_dim = 8
    cfg.num_heads = 1
    cfg.heads_dim = 4
    cfg.qk_dim = 2
    cfg.mlp_hidden_dims = [8]
    cfg.determinants = 2
    cfg.lowrank_rank = 2

    gpu_wf = fc.GpuNodusFormerF64(sys_he, cfg, seed=42, ctx=ctx)
    gpu_ham = fc.GpuLocalEnergyF64(sys_he, ctx=ctx)

    pos_batches = [
        np.random.default_rng(100 + tid).normal(size=(8, sys_he.coord_dim()))
        for tid in range(4)
    ]
    refs = []
    for tid, pos in enumerate(pos_batches):
        s_ref, l_ref = gpu_wf.log_psi(pos)
        js_ref, jl_ref, g_ref, lap_ref = gpu_wf.jet(pos)
        pg_ref = gpu_wf.param_grad(pos)
        el_ref = gpu_ham.local_energy(gpu_wf, pos, seed=10 + tid, step=0)
        np.testing.assert_array_equal(js_ref, s_ref)
        np.testing.assert_allclose(jl_ref, l_ref, rtol=1e-12, atol=1e-12)
        refs.append((s_ref, l_ref, g_ref, lap_ref, pg_ref, el_ref))

    errors = []

    def worker(tid):
        try:
            pos = pos_batches[tid]
            s_ref, l_ref, g_ref, lap_ref, pg_ref, el_ref = refs[tid]
            for _ in range(5):
                s, l = gpu_wf.log_psi(pos)
                js, jl, g, lap = gpu_wf.jet(pos)
                pg = gpu_wf.param_grad(pos)
                el = gpu_ham.local_energy(gpu_wf, pos, seed=10 + tid, step=0)
                np.testing.assert_array_equal(s, s_ref)
                np.testing.assert_array_equal(js, s_ref)
                np.testing.assert_allclose(l, l_ref, rtol=1e-12, atol=1e-12)
                np.testing.assert_allclose(jl, l_ref, rtol=1e-12, atol=1e-12)
                np.testing.assert_allclose(g, g_ref, rtol=1e-12, atol=1e-12)
                np.testing.assert_allclose(lap, lap_ref, rtol=1e-12, atol=1e-12)
                np.testing.assert_allclose(pg, pg_ref, rtol=1e-12, atol=1e-12)
                np.testing.assert_allclose(el, el_ref, rtol=1e-12, atol=1e-12)
        except Exception as exc:  # pragma: no cover
            errors.append((tid, exc))

    threads = [threading.Thread(target=worker, args=(tid,)) for tid in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors, f"Concurrent CUDA shared-context failures: {errors}"
