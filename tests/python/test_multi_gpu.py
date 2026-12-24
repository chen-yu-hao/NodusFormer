"""Python binding verification for Phase 1 single-node multi-GPU GpuTrainer."""
from __future__ import annotations

import sys
import tempfile

import numpy as np

if "pytest" in sys.modules:
    import pytest

    fc = pytest.importorskip("ferminet_cpp")
else:
    pytest = None
    import ferminet_cpp as fc


def _skip(reason: str):
    if pytest is not None:
        pytest.skip(reason)
    print(f"SKIP: {reason}")
    return False


def _make_cfg(batch_size: int = 16, optimizer: str = "res", mcmc_steps: int = 0):
    cfg = fc.FermiNetConfig.preset("be")
    for k, v in (
        ("batch_size", batch_size),
        ("network.network_type", "nodusformer"),
        ("network.determinants", 2),
        ("network.nodusformer.num_layers", 2),
        ("network.nodusformer.embed_dim", 16),
        ("network.nodusformer.num_heads", 2),
        ("network.nodusformer.heads_dim", 8),
        ("network.nodusformer.qk_dim", 4),
        ("network.nodusformer.mlp_hidden_dims", [16]),
        ("network.nodusformer.dense_steps", [1]),
        ("network.nodusformer.lowrank_rank", 4),
        ("pretrain.method", "none"),
        ("mcmc.kernel", "rwmh"),
        ("mcmc.burn_in", 0),
        ("mcmc.steps", mcmc_steps),
        ("mcmc.restore_burn_in", 0),
        ("optim.optimizer", optimizer),
        ("optim.restore_warmup_steps", 0),
        ("optim.lr.rate", 0.01),
    ):
        cfg.set(k, v)
    if optimizer == "res":
        cfg.set("optim.res.subsample_size", max(4, batch_size // 2))
        cfg.set("optim.res.oos_subsample_size", max(4, batch_size // 4))
        cfg.set("optim.res.damping", 1e-2)
    return cfg


def test_parse_gpu_device_ids_and_single_gpu_compat():
    if not fc.has_cuda_support():
        return _skip("ferminet_cpp built without CUDA support")

    # Syntax errors always raise ValueError
    for bad in ("", "  ", "abc", "-1", "0,", "0,,1"):
        try:
            fc.parse_gpu_device_ids(bad)
            raise AssertionError(f"Expected ValueError for spec={bad!r}")
        except ValueError:
            pass

    n_dev = fc.cuda_device_count()
    if n_dev <= 0:
        return _skip("no CUDA GPUs visible")

    assert fc.parse_gpu_device_ids("0") == [0]
    assert fc.parse_gpu_device_ids("all") == list(range(n_dev))
    assert fc.parse_gpu_device_ids("ALL") == list(range(n_dev))
    try:
        fc.parse_gpu_device_ids("0,0")
        raise AssertionError("Expected ValueError for duplicate device IDs")
    except ValueError:
        pass

    # Backward-compatible 1-GPU construction (positional + keyword)
    cfg = _make_cfg(batch_size=8, optimizer="adam", mcmc_steps=0)
    tr_pos = fc.GpuTrainer(cfg, "fp64", 0, 42, False, False, 10, 0)
    assert tr_pos.num_devices == 1
    assert tr_pos.device_ids == [0]

    tr_kw = fc.GpuTrainer(cfg, precision="fp64", device_id=0, verbose=False, write_outputs=False)
    assert tr_kw.num_devices == 1
    assert tr_kw.device_ids == [0]
    return True


def test_multi_gpu_parity_checkpoint_and_rejections():
    if not fc.has_cuda_support() or fc.cuda_device_count() < 2:
        return _skip("fewer than 2 CUDA GPUs visible")

    assert fc.parse_gpu_device_ids("0,1") == [0, 1]

    # 1-GPU vs 2-GPU FP64 parity (energy + 1 RES step)
    cfg = _make_cfg(batch_size=16, optimizer="res", mcmc_steps=0)
    tr1 = fc.GpuTrainer(cfg, precision="fp64", device_id=0, seed=101, verbose=False, write_outputs=False)
    tr2 = fc.GpuTrainer(
        cfg, precision="fp64", device_ids=[0, 1], seed=101, verbose=False, write_outputs=False
    )
    assert tr1.num_devices == 1 and tr1.device_ids == [0]
    assert tr2.num_devices == 2 and tr2.device_ids == [0, 1]

    tr1.initialize()
    tr2.initialize()
    p0 = tr1.params.copy()
    w0 = tr1.walkers.copy()
    tr2.params = p0
    tr2.walkers = w0

    e1, v1 = tr1.evaluate_energy()
    e2, v2 = tr2.evaluate_energy()
    assert abs(e1 - e2) < 1e-10, f"eval energy mismatch: {e1} vs {e2}"
    assert abs(v1 - v2) < 1e-10, f"eval var mismatch: {v1} vs {v2}"

    st1 = tr1.step()
    st2 = tr2.step()
    assert abs(st1["energy"] - st2["energy"]) < 1e-10
    assert abs(st1["variance"] - st2["variance"]) < 1e-10
    dp1 = tr1.params - p0
    dp2 = tr2.params - p0
    assert np.max(np.abs(dp1)) > 1e-12
    assert np.max(np.abs(dp1 - dp2)) < 1e-10

    # 2-GPU -> 1-GPU checkpoint restore continuity
    with tempfile.TemporaryDirectory(prefix="ferminet_py_mgpu_") as tmpdir:
        ckpt_path = tr2.save_checkpoint(tmpdir)
        tr1_rest = fc.GpuTrainer(
            cfg, precision="fp64", device_id=0, seed=999, verbose=False, write_outputs=False
        )
        tr1_rest.initialize()
        assert tr1_rest.restore_checkpoint(ckpt_path)
        assert tr1_rest.step_index == tr2.step_index
        np.testing.assert_allclose(tr1_rest.params, tr2.params, rtol=0.0, atol=1e-13)
        np.testing.assert_allclose(tr1_rest.walkers, tr2.walkers, rtol=0.0, atol=1e-13)
        er, vr = tr1_rest.evaluate_energy()
        e2_post, v2_post = tr2.evaluate_energy()
        assert abs(er - e2_post) < 1e-11 and abs(vr - v2_post) < 1e-11

    # Reject duplicate device_ids and unsupported Phase 1 mode (states > 0)
    try:
        fc.GpuTrainer(cfg, precision="fp64", device_ids=[0, 0], verbose=False, write_outputs=False)
        raise AssertionError("Expected ValueError for duplicate device_ids=[0, 0]")
    except ValueError:
        pass

    cfg_exc = _make_cfg(batch_size=16, optimizer="adam", mcmc_steps=0)
    cfg_exc.set("system.states", 2)
    tr_bad = fc.GpuTrainer(
        cfg_exc, precision="fp64", device_ids=[0, 1], verbose=False, write_outputs=False
    )
    try:
        tr_bad.initialize()
        raise AssertionError("Expected ValueError for multi-state on 2 GPUs")
    except ValueError:
        pass

    return True


def main() -> int:
    test_parse_gpu_device_ids_and_single_gpu_compat()
    test_multi_gpu_parity_checkpoint_and_rejections()
    print("[PASS] test_multi_gpu.py completed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
