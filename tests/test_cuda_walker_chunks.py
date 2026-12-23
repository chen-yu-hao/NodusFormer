"""CUDA scheduler, large Slater matrices and strided multi-walker LapNet parity."""
import sys

import numpy as np

if "pytest" in sys.modules:
    import pytest
    fc = pytest.importorskip("ferminet_cpp")
else:
    import ferminet_cpp as fc


def check(name, ne, args, precision):
    sys = fc.SystemSpec([fc.Atom("Ar", 18, [0, 0, 0]), fc.Atom("Ar", 18, [0, 0, 2.4])],
                        [(ne + 1) // 2, ne // 2])
    cpu = getattr(fc, name + "Wavefunction")(sys, seed=42, **args)
    gpu = getattr(fc, "Gpu" + name + precision)(cpu)
    pos = np.random.default_rng(27).normal(size=(5, 3 * ne))
    weights = np.array([.2, -.7, .5, .9, -.3])

    def evaluate():
        sign, log = gpu.log_psi(pos)
        jsign, jlog, grad, lap = gpu.jet(pos)
        total, scores = gpu.param_grad(pos, weights, True)
        np.testing.assert_array_equal(sign, jsign)
        return sign, log, jlog, grad, lap, total, scores

    gpu.set_chunk_sizes(1, 1, 1)
    ref = evaluate()
    gpu.set_chunk_sizes(3, 3, 3)
    result = evaluate()
    assert tuple(gpu.last_chunk_sizes[:3]) == (3, 3, 3), gpu.last_chunk_sizes
    tol = 3.e-3 if precision == 'F32' else 2.e-8
    np.testing.assert_array_equal(ref[0], result[0])
    for x, y in zip(ref[1:5], result[1:5]):
        np.testing.assert_allclose(x, y, rtol=tol, atol=tol)
    # A 33-electron determinant can amplify FP32 GEMM rounding. Check each
    # score row against its own scale, including the signed weighted sum.
    for x, y in zip(ref[5:], result[5:]):
        scale = np.maximum(1., np.max(np.abs(x), axis=-1))
        assert np.all(np.max(np.abs(x - y), axis=-1) / scale < tol)

    np.testing.assert_allclose(result[-2], weights @ result[-1], rtol=tol, atol=tol)
    if precision == 'F64':
        s, val = cpu.log_psi(pos)
        np.testing.assert_array_equal(s, result[0])
        csign, clog, cgrad, clap = cpu.jet(pos)
        np.testing.assert_array_equal(csign, result[0])
        for got, expected in zip((result[1], *result[2:5], result[-1]),
                                 (val, clog, cgrad, clap, cpu.param_grad(pos))):
            np.testing.assert_allclose(got, expected, rtol=tol, atol=tol)
    gpu.set_workspace_budget(1)
    gpu.log_psi(pos)
    assert gpu.last_chunk_sizes[0] == 1
    print(name, ne, precision, 'passed')


def check_lapnet_fp32_energy():
    spec = fc.FermiNetConfig.preset('ch4').system_spec()
    pos = np.random.default_rng(2348).normal(size=(128, 30))
    gpu = fc.GpuLapNetF32(fc.LapNetWavefunction(spec, seed=42))
    ham = fc.GpuLocalEnergyF32(spec, ctx=gpu.context)
    gpu.set_chunk_sizes(1, 1, 1)
    single = ham.local_energy(gpu, pos)
    gpu.set_chunk_sizes(128, 128, 128)
    batched = ham.local_energy(gpu, pos)
    np.testing.assert_allclose(batched, single, rtol=2e-5, atol=2e-5)
    assert gpu.last_chunk_sizes[1] == 128
    print('LapNet FP32 chunk-stable CH4 energies passed')


def check_large_nodusformer_slater():
    # 110 electrons selects the global-memory Slater path even on an A100.
    centers = np.zeros((11, 3))
    centers[:, 0] = 2.5 * np.arange(len(centers))
    system = fc.SystemSpec([fc.Atom("Ne", 10, xyz.tolist()) for xyz in centers], [55, 55])
    # Each spin channel needs to span 55 electron rows at initialization.
    cpu = fc.NodusFormerWavefunction(system, seed=43, num_layers=1, embed_dim=64,
                                     num_heads=2, heads_dim=8, qk_dim=4, mlp_hidden_dims=[32],
                                     dense_steps=[], determinants=3, lowrank_rank=4)
    gpu = fc.GpuNodusFormerF64(cpu)
    sites = np.tile(np.repeat(centers, 5, axis=0), (2, 1))
    walkers = (sites + np.random.default_rng(43).normal(0, .55, (2, 110, 3))).reshape(2, -1)
    for walker in walkers:
        matrices = cpu.orbitals(walker.reshape(-1, 3))[0]
        assert np.all(np.linalg.matrix_rank(matrices) == matrices.shape[-1])
    reference_sign, reference_log = cpu.log_psi(walkers)
    _, _, reference_grad, _ = cpu.jet(walkers)
    sign, log = gpu.log_psi(walkers)
    grad_sign, grad_log, grad = gpu.val_grad(walkers)
    assert np.all(reference_sign != 0) and np.isfinite(reference_grad).all()
    for gpu_sign, gpu_log in ((sign, log), (grad_sign, grad_log)):
        np.testing.assert_array_equal(gpu_sign, reference_sign)
        np.testing.assert_allclose(gpu_log, reference_log, rtol=0, atol=1e-8)
    np.testing.assert_allclose(grad, reference_grad, rtol=2e-8, atol=2e-8)


def check_ekspring_benchmark():
    cfg = fc.FermiNetConfig.preset('he')
    options = {
        'batch_size': 8, 'network.determinants': 2, 'network.nodusformer.num_layers': 1,
        'network.nodusformer.embed_dim': 8, 'network.nodusformer.mlp_hidden_dims': [8],
        'network.nodusformer.qk_dim': 2, 'network.nodusformer.num_heads': 1,
        'network.nodusformer.heads_dim': 4, 'network.nodusformer.lowrank_rank': 2,
        'pretrain.method': 'none', 'mcmc.burn_in': 0, 'mcmc.steps': 1,
        'optim.optimizer': 'ekspring', 'optim.ekspring.subsample_size': 4,
    }
    for key, value in options.items():
        cfg.set(key, value)
    measured, control = [fc.GpuTrainer(cfg, precision='fp64', seed=91, verbose=False)
                         for _ in range(2)]
    measured.initialize()
    control.initialize()
    initial = control.params.copy()
    for _ in range(3):
        measured.step()
        control.step()
    assert np.max(np.abs(control.params - initial)) > 0
    measured.benchmark(24)  # Cross the eigenbasis refresh at step 25.
    for _ in range(6):
        measured.step()
        control.step()
        np.testing.assert_allclose(measured.params, control.params, rtol=2e-9, atol=2e-9)
    print('EK-SPRING continuation passed')


def check_fir_nodusformer_caps():
    sys = fc.SystemSpec([fc.Atom("Ar", 18, [0, 0, 0]), fc.Atom("Ar", 18, [0, 0, 2.4])], [3, 2])
    cfg = fc.FirNodusFormerConfig()
    cfg.num_layers = 2
    cfg.embed_dim = 16
    cfg.num_heads = 2
    cfg.heads_dim = 4
    cfg.qk_dim = 3
    cfg.mlp_hidden_dims = [16]
    cfg.lowrank_rank = 3
    cfg.determinants = 2
    cfg.ee_cutoff = 6.0
    cfg.en_cutoff = 6.0
    cfg.max_ee_neighbors = 1
    cfg.max_en_neighbors = 1
    cfg.use_register_jastrow = True
    cfg.num_registers = 4
    cfg.register_dim = 4
    cfg.register_mlp_dim = 16
    cpu = fc.FirNodusFormerWavefunction(sys, cfg, seed=42)
    assert cpu.supports_single_electron is True
    assert cpu.config.ee_cutoff == 6.0
    gpu = fc.GpuFirNodusFormerF64(cpu)
    assert gpu.ee_neighbor_cap == 1
    assert gpu.en_neighbor_cap == 1
    gpu.reset_overflow_fallback_count()
    # Tightly clustered electrons force degree > 1 within ee_cutoff=6.0 -> triggers exact-CSR fallback.
    pos = np.random.default_rng(19).normal(scale=0.35, size=(4, 15))
    s_ref, l_ref = cpu.log_psi(pos)
    s_gpu, l_gpu = gpu.log_psi(pos)
    np.testing.assert_array_equal(s_gpu, s_ref)
    np.testing.assert_allclose(l_gpu, l_ref, rtol=2e-8, atol=2e-8)
    assert gpu.overflow_fallback_count >= 1
    gpu.reset_overflow_fallback_count()
    assert gpu.overflow_fallback_count == 0
    print('FiR-NodusFormer caps & overflow fallback passed')


if __name__ == '__main__':
    if not fc.has_cuda_support() or fc.cuda_device_count() <= 0:
        print('SKIP: no CUDA GPU available')
        raise SystemExit(0)
    check_large_nodusformer_slater()
    check_lapnet_fp32_energy()
    check_ekspring_benchmark()
    check_fir_nodusformer_caps()
    for precision in ('F32', 'F64'):
        # Warp attention with a dense residual, strided GA input and a short final chunk.
        check('NodusFormer', 10, dict(num_layers=2, num_heads=4, heads_dim=64, qk_dim=8,
                                       embed_dim=256, mlp_hidden_dims=[256], dense_steps=[1],
                                       use_layer_norm=True, lowrank_rank=8, determinants=2), precision)
        check('FermiNet', 33, dict(hidden_dims=[(48, 8)], determinants=2), precision)
        check('Psiformer', 33, dict(num_layers=1, num_heads=2, heads_dim=24, mlp_hidden_dims=[48],
                                     determinants=2), precision)
        check('LapNet', 5, dict(num_layers=2, num_heads=2, heads_dim=4, determinants=2, use_layer_norm=True), precision)
        check('NodusFormer', 5, dict(num_layers=2, num_heads=2, heads_dim=4, qk_dim=3, embed_dim=16,
                                      mlp_hidden_dims=[16], lowrank_rank=3, determinants=2), precision)
        check('FirNodusFormer', 5, dict(num_layers=2, num_heads=2, heads_dim=4, qk_dim=3, embed_dim=16,
                                        mlp_hidden_dims=[16], lowrank_rank=3, determinants=2,
                                        ee_cutoff=3.5, en_cutoff=6.0, max_ee_neighbors=2,
                                        max_en_neighbors=1, use_register_jastrow=True,
                                        num_registers=4, register_dim=4, register_mlp_dim=16), precision)
