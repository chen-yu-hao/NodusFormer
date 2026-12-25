"""Check actual native dispatch and the flat checkpoint convention on one lithium system."""
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

fc = pytest.importorskip("ferminet_cpp")

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'python'))
from nodusformer import make_nodusformer, make_nodusformer_local_energy


def test_native_default_and_checkpoint():
    import json

    base = ROOT / 'tests/golden/data/nodusformer_li'
    options = json.loads(base.with_suffix('.json').read_text())['config']['net_kwargs']
    blob = np.fromfile(base.with_suffix('.bin'), dtype='<f8')
    arrays = {}
    for line in base.with_suffix('.idx').read_text().splitlines():
        name, start, count, _, *shape = line.split()
        arrays[name] = blob[int(start):int(start) + int(count)].reshape(tuple(map(int, shape)))

    spins, charges = arrays['spins'], arrays['charges']
    model = make_nodusformer((2, 1), charges, attn_mode='dense_q', **options)
    import ferminet_cpp as fc
    expected = 'cuda' if fc.cuda_device_count() else 'cpu'
    assert model.backend == expected
    get_energy = make_nodusformer_local_energy(model.apply, charges, (2, 1))
    data = SimpleNamespace(positions=arrays['R'], spins=spins, atoms=arrays['atoms'], charges=charges)
    flat = arrays['flat_params']
    e, aux = get_energy(flat, 0, data)
    assert isinstance(model._wf, fc.GpuNodusFormerF32 if expected == 'cuda' else fc.NodusFormerWavefunction)
    assert isinstance(model._ham, fc.GpuLocalEnergyF32 if expected == 'cuda' else fc.LocalEnergyEvaluator)
    assert aux is None
    tol = 5e-4 if expected == 'cuda' else 1e-11
    np.testing.assert_allclose(e, arrays['e_local'], rtol=tol, atol=tol)
    sign, logabs = model.apply({'b': flat[20:], 'a': flat[:20]}, data.positions, spins, data.atoms, charges)
    np.testing.assert_array_equal(sign, arrays['sign'])
    np.testing.assert_allclose(logabs, arrays['log_abs'], rtol=tol, atol=tol)


def test_mutations_and_geometry():
    model = make_nodusformer((1, 1), [2.], device='cpu', num_layers=1, embed_dim=8,
                             mlp_hidden_dims=[8], num_heads=1, heads_dim=4, qk_dim=2,
                             determinants=2, lowrank_rank=2)
    pos = [0.4, 0.2, 0.1, -0.1, 0.6, -0.2]
    atoms = np.zeros((1, 3))
    initial = model.init(7)
    ref = model.local_energy(initial, pos, atoms)
    p = initial.copy()
    p += np.random.default_rng(2).normal(scale=0.01, size=p.shape)
    changed = model.local_energy(p, pos, atoms)
    assert abs(ref - changed) > 1.e-8
    p[:] = initial
    assert model.local_energy(p, pos, atoms) == ref
    atoms[0, 0] = 0.3
    assert abs(model.local_energy(initial, pos, atoms) - ref) > 1.e-8
    atoms[0, 0] = 0.0
    assert model.local_energy(initial, pos, atoms) == ref


def test_explicit_empty_steps_and_walker_validation():
    import pytest
    options = dict(device='cpu', num_layers=2, embed_dim=8, mlp_hidden_dims=[8],
                   num_heads=1, heads_dim=4, qk_dim=2, determinants=2, lowrank_rank=2)
    auto = make_nodusformer((1, 1), [2.], **options).init(7)
    one = make_nodusformer((1, 1), [2.], dense_steps=[1], **options).init(7)
    model = make_nodusformer((1, 1), [2.], dense_steps=[], **options)
    p = model.init(7)
    assert p.size == 3886 and auto.size == one.size == 4054
    atoms = np.zeros((1, 3))
    walkers = np.random.default_rng(8).normal(size=(2, 6))
    for fn in [lambda x, pos: model.local_energy(x, pos, atoms),
               lambda x, pos: model.apply(x, pos, [1., -1.], atoms, [2.])]:
        with pytest.raises(ValueError, match='positions'):
            fn(p, walkers.ravel())
        with pytest.raises(TypeError, match='params'):
            fn(None, walkers)
        fn(p.copy(), walkers)
        with pytest.raises(TypeError, match='params'):
            fn(None, walkers)


def test_sampler_inplace_shape_and_negative_seed():
    import pytest
    import ferminet_cpp as fc

    model = make_nodusformer((1, 1), [2.], device='cpu', num_layers=1, embed_dim=8,
                             mlp_hidden_dims=[8], num_heads=1, heads_dim=4, qk_dim=2,
                             determinants=2, lowrank_rank=2)
    assert model.init(-1).ndim == 1
    assert model.init(np.array([-1, -2], dtype=np.int32)).ndim == 1

    sys_he = fc.SystemSpec([fc.Atom('He', 2, [0.0, 0.0, 0.0])], [1, 1])
    wf = fc.FermiNetWavefunction(sys_he, hidden_dims=[(16, 8)], determinants=2)
    sampler = fc.QmcSampler('rwmh', steps=4)

    orig = np.random.default_rng(0).normal(size=(8, 6)).astype(np.float64)
    pos64 = orig.copy()
    st64 = fc.SamplerState(8, 0.2)
    sampler.step(wf, pos64, st64, seed=42, step=1)
    assert not np.array_equal(pos64, orig)

    pos32 = orig.astype(np.float32)
    st32 = fc.SamplerState(8, 0.2)
    sampler.step(wf, pos32, st32, seed=42, step=1)
    assert not np.array_equal(pos32, orig.astype(np.float32))

    with pytest.raises(ValueError, match='C-contiguous'):
        sampler.step(wf, np.zeros((16, 6), dtype=np.float64)[::2], st64, seed=42, step=2)

    ro = orig.copy()
    ro.flags.writeable = False
    with pytest.raises(ValueError, match='writeable'):
        sampler.step(wf, ro, st64, seed=42, step=2)

    bad_2d = np.zeros((3, 4), dtype=np.float64)
    with pytest.raises(ValueError, match='second dimension'):
        wf.log_psi(bad_2d)
    with pytest.raises(ValueError, match='second dimension'):
        sampler.step(wf, bad_2d, st64, seed=42, step=2)

    adam = fc.AdamOptimizer(4, lr=0.05)
    p32 = np.ones(4, dtype=np.float32)
    adam.step(p32, np.ones(4, dtype=np.float32))
    assert not np.array_equal(p32, np.ones(4, dtype=np.float32))
    p_ro = np.ones(4, dtype=np.float64)
    p_ro.flags.writeable = False
    with pytest.raises(ValueError, match='writeable'):
        adam.step(p_ro, np.ones(4, dtype=np.float64))
    with pytest.raises(ValueError, match='C-contiguous'):
        adam.step(np.ones(8, dtype=np.float64)[::2], np.ones(4, dtype=np.float64))


def test_default_architecture_heads_dim_and_dense_steps():
    default_net = make_nodusformer((1, 1), [2.], device='cpu')
    explicit_net = make_nodusformer(
        (1, 1), [2.], device='cpu', embed_dim=256, num_layers=4, num_heads=4,
        heads_dim=64, qk_dim=64, attn_mode='dense_v', dense_steps=(1, 2, 3), lowrank_rank=32,
    )
    p_def = default_net.init(7)
    p_exp = explicit_net.init(7)
    assert p_def.size == p_exp.size
    np.testing.assert_array_equal(p_def, p_exp)


def test_multiref_native_options_and_config_roundtrip():
    import json
    import ferminet_cpp as fc

    atoms = np.array([[0.0, 0.0, -0.5], [0.0, 0.0, 0.5]], dtype=np.float64)
    pos = np.array([0.4, 0.2, -0.3, -0.2, 0.5, 0.4, 0.1, -0.6, 0.2], dtype=np.float64)
    for mode in ('dense_q', 'dense_v', 'hybrid'):
        net = make_nodusformer(
            (2, 1), [3.0, 1.0], device='cpu',
            num_layers=4, embed_dim=16, mlp_hidden_dims=[16],
            num_heads=2, heads_dim=8, qk_dim=4,
            dense_steps=(1, 2, 3), determinants=4, lowrank_rank=4,
            attn_mode=mode, use_attn_out_proj=True,
            use_det_weights=True, envelope_sigma_min=0.05,
        )
        p = net.init(11)
        e = net.local_energy(p, pos, atoms)
        assert np.isfinite(e), f'non-finite local energy for mode={mode}'

    cfg = fc.FermiNetConfig.preset('c2h4')
    cfg.set('network.network_type', 'nodusformer')
    cfg.set('network.nodusformer.attn_mode', 'dense_v')
    cfg.set('network.nodusformer.use_attn_out_proj', True)
    cfg.set('network.nodusformer.use_det_weights', True)
    cfg.set('network.nodusformer.envelope_sigma_min', 0.05)
    cfg.validate()
    dumped = cfg.to_json()
    parsed = json.loads(dumped)['network']['nodusformer']
    assert parsed['attn_mode'] == 'dense_v'
    assert parsed['use_attn_out_proj'] is True
    assert parsed['use_det_weights'] is True
    assert abs(parsed['envelope_sigma_min'] - 0.05) < 1e-12
    cfg2 = fc.FermiNetConfig.from_json(dumped)
    cfg2.validate()
    assert json.loads(cfg2.to_json())['network']['nodusformer'] == parsed

    # Omitted fields inherit the same defaults as a new network.
    legacy = json.dumps({
        'network': {'network_type': 'nodusformer', 'nodusformer': {'num_layers': 4, 'heads_dim': 64}}
    })
    cfg_leg = fc.FermiNetConfig.from_json(legacy)
    leg_nf = json.loads(cfg_leg.to_json())['network']['nodusformer']
    assert leg_nf['attn_mode'] == 'dense_v'
    assert leg_nf['qk_dim'] == 64
    assert leg_nf['lowrank_rank'] == 32
    assert leg_nf['use_attn_out_proj'] is False
    assert leg_nf['use_det_weights'] is False
    assert leg_nf['envelope_sigma_min'] == 0.0

    # Invalid values must raise ValueError on validate()
    import pytest
    bad_cfg = fc.FermiNetConfig.preset('c2h4')
    bad_cfg.set('network.network_type', 'nodusformer')
    bad_cfg.set('network.nodusformer.attn_mode', 'invalid_mode')
    with pytest.raises(ValueError):
        bad_cfg.validate()
    bad_cfg2 = fc.FermiNetConfig.preset('c2h4')
    bad_cfg2.set('network.network_type', 'nodusformer')
    bad_cfg2.set('network.nodusformer.envelope_sigma_min', -0.01)
    with pytest.raises(ValueError):
        bad_cfg2.validate()


def test_nodusformer_s1_s2_presets_and_param_counts():
    import json
    import pytest
    import ferminet_cpp as fc
    from nodusformer import NODUSFORMER_PRESETS, nodusformer_preset_options

    expected_benzene_np = {
        's1': 329_410,
        's1_hybrid': 329_410,
        's2': 617_026,
        's2_hybrid': 613_954,
        's2_wide': 759_138,
        's2_wide_hybrid': 750_946,
    }
    assert set(NODUSFORMER_PRESETS.keys()) == set(expected_benzene_np.keys()) | {'compact'}

    # Ground-state benzene system preset + S1/S2 architecture presets must match exact param counts.
    bz_cfg = fc.FermiNetConfig.preset('benzene')
    bz_spec = bz_cfg.system_spec()
    assert bz_spec.num_electrons() == 42 and bz_spec.num_atoms() == 12
    assert json.loads(bz_cfg.to_json())['system']['states'] == 0

    bz_charges = [a.charge for a in bz_spec.atoms]
    for tier, exp_np in expected_benzene_np.items():
        cfg = fc.FermiNetConfig.preset('benzene').apply_nodusformer_preset(tier)
        cfg.validate()
        parsed = json.loads(cfg.to_json())
        nc = parsed['network']
        nf = nc['nodusformer']
        opts = nodusformer_preset_options(tier)

        assert nc['network_type'] == 'nodusformer'
        assert nc['determinants'] == opts['determinants']
        assert nc['bias_orbitals'] is True
        assert nf['embed_dim'] == opts['embed_dim']
        assert nf['num_heads'] == opts['num_heads']
        assert nf['heads_dim'] == opts['heads_dim']
        assert nf['qk_dim'] == opts['qk_dim']
        assert nf['lowrank_rank'] == opts['lowrank_rank']
        assert nf['attn_mode'] == opts['attn_mode']
        assert nf['use_attn_out_proj'] is True
        assert nf['pair_rbf_profile'] == 'core_resolved'
        assert nf['use_l0_residual'] is True
        assert nf['use_mb_jastrow'] is True
        assert nf['mb_jastrow_hidden_dim'] == opts['mb_jastrow_hidden_dim']
        assert nf['pair_jastrow_hidden_dim'] == opts['pair_jastrow_hidden_dim']
        assert abs(nf['pair_jastrow_scale'] - 0.5) < 1e-12
        assert abs(nf['envelope_sigma_min'] - 0.05) < 1e-12

        wf = fc.NodusFormerWavefunction(bz_spec, **opts)
        assert wf.num_params == exp_np, f'{tier}: got {wf.num_params}, expected {exp_np}'

        net = make_nodusformer((21, 21), bz_charges, device='cpu', preset=tier)
        assert net.init(42).size == exp_np

    # Convenience methods, aliases, and explicit kwarg override precedence.
    c_s1 = fc.FermiNetConfig.preset('ch4').apply_nodusformer_s1()
    c_s1_alias = fc.FermiNetConfig.preset('ch4').apply_nodusformer_preset('NodusFormer-S1_dv64')
    assert c_s1.to_json() == c_s1_alias.to_json()

    c_s2 = fc.FermiNetConfig.preset('ch4').apply_nodusformer_s2()
    c_s2_alias = fc.FermiNetConfig.preset('ch4').apply_nodusformer_preset('s2-dv96')
    assert c_s2.to_json() == c_s2_alias.to_json()

    assert nodusformer_preset_options('nodusformer-s2-dv128') == nodusformer_preset_options('s2_wide')

    # End-to-end local energy evaluation + override precedence on LiH (CPU).
    atoms_lih = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 3.015]], dtype=np.float64)
    pos_lih = np.array([0.2, 0.1, -0.3, -0.3, 0.4, 0.2, 0.1, -0.2, 2.8, -0.2, 0.3, 3.1], dtype=np.float64)
    for tier in ('s1', 's2'):
        net = make_nodusformer((2, 2), [3.0, 1.0], device='cpu', preset=tier, determinants=2, lowrank_rank=4)
        p = net.init(13)
        e = net.local_energy(p, pos_lih, atoms_lih)
        assert np.isfinite(e), f'non-finite local energy for preset={tier}'

    with pytest.raises(ValueError):
        nodusformer_preset_options('unknown_tier')
    with pytest.raises(ValueError):
        fc.FermiNetConfig.preset('ch4').apply_nodusformer_preset('unknown_tier')

    # Verify CLI preset flags and override precedence when ferminet_cli is built.
    import subprocess
    cli_candidates = [ROOT / d / 'ferminet_cli' for d in ('build', 'build_cuda', 'build_cpu')]
    cli = next((p for p in cli_candidates if p.is_file()), None)
    if cli is not None:
        out_s2 = json.loads(subprocess.check_output(
            [str(cli), '--preset=benzene', '--nodusformer-preset=s2', '--network=nodusformer_s2',
             '--config.network.nodusformer.attn_mode=hybrid', '--dump_config'],
            text=True,
        ))
        assert out_s2['system']['states'] == 0
        assert out_s2['network']['determinants'] == 24
        assert out_s2['network']['nodusformer']['heads_dim'] == 24
        assert out_s2['network']['nodusformer']['attn_mode'] == 'hybrid'
        bad = subprocess.run(
            [str(cli), '--preset=ch4', '--nodusformer-preset=s1', '--network=nodusformer_s2', '--dump_config'],
            capture_output=True, text=True,
        )
        assert bad.returncode != 0


def test_presets_single_source_and_h2o_script_s1(tmp_path):
    import json
    from types import SimpleNamespace
    from nodusformer import NODUSFORMER_PRESETS, nodusformer_preset_options

    for tier in (*NODUSFORMER_PRESETS.keys(), 's1_dv64', 's2_hyb96', 's2_wide'):
        opts = nodusformer_preset_options(tier)
        cfg = fc.FermiNetConfig().apply_nodusformer_preset(tier)
        net_cfg = json.loads(cfg.to_json())['network']
        nf_cfg = net_cfg['nodusformer']
        assert opts['determinants'] == net_cfg['determinants']
        assert opts['mlp_hidden_dims'] == nf_cfg['mlp_hidden_dims']
        assert opts['dense_steps'] == nf_cfg['dense_steps']
        assert opts['embed_dim'] == nf_cfg['embed_dim']
        assert opts['heads_dim'] == nf_cfg['heads_dim']
        assert opts['attn_mode'] == nf_cfg['attn_mode']

    pytest.importorskip('pyscf')
    from pyscf import gto
    import run_h2o_nes8_nfv2_res as h2o_script

    mol = gto.M(atom='O 0 0 0; H 0 0.75 0.5; H 0 -0.75 0.5', basis='sto-3g', unit='Angstrom', verbose=0)
    args = SimpleNamespace(
        res_h=1, res_r=128, res_k=2, states=8, batch_size=32, determinants=16,
        pretrain_iters=10, pretrain_lr=3e-4, pretrain_scf_fraction=0.5,
        train_steps=100, lr=0.05, lr_delay=10000.0, clip_local_energy=5.0,
        ema_decay=0.999, ema_start_step=0, burn_in=10, mcmc_steps=5, move_width=0.06,
    )
    cfg = h2o_script.build_nfv2_res_nes_config(mol, args, tmp_path)
    parsed = json.loads(cfg.to_json())
    s1_nf = json.loads(fc.FermiNetConfig().apply_nodusformer_s1().to_json())['network']['nodusformer']
    assert parsed['network']['nodusformer']['mlp_hidden_dims'] == [48]
    assert parsed['network']['nodusformer'] == s1_nf
    script_text = (ROOT / 'python' / 'run_h2o_nes8_nfv2_res.py').read_text(encoding='utf-8')
    assert 'Path("runs/h2o_nes8_nfv2_res_h1")' in script_text
