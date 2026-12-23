"""Compare the native network to a pinned JAQMC evaluation without requiring JAX."""
import json
from pathlib import Path
import sys

import numpy as np

if "pytest" in sys.modules:
    import pytest
    fc = pytest.importorskip("ferminet_cpp")
else:
    import ferminet_cpp as fc


def main(precision=None):
    if precision and (not fc.has_cuda_support() or fc.cuda_device_count() <= 0):
        print("SKIP: no CUDA GPU available")
        raise SystemExit(0)
    ref = json.loads((Path(__file__).parent / "golden/data/lapnet_jaqmc.json").read_text())
    atoms = [fc.Atom(s, z, pos) for s, z, pos in zip(("He", "H"), (2, 1), ref["atoms"])]
    wf = fc.LapNetWavefunction(fc.SystemSpec(atoms, [2, 1]), num_layers=2,
                               num_heads=2, heads_dim=2, determinants=2,
                               use_layer_norm=True, bias_orbitals=True)
    wf.set_params(np.array(ref["theta"]))
    np.testing.assert_array_equal(wf.get_params(), ref["theta"])
    r = np.array(ref["r"])
    walkers = np.stack([r.ravel(), r[[1, 0, 2]].ravel()])
    if precision:
        wf = getattr(fc, "GpuLapNet" + precision)(wf)
    sign, value = wf.log_psi(walkers)
    jsign, jvalue, grad, lap = wf.jet(walkers)
    np.testing.assert_array_equal(jsign, sign)
    if precision:
        weights = np.array([.3, -.7])
        weighted, dp = wf.param_grad(walkers, weights, True)
        tol = 2e-4 if precision == "F32" else 2e-10
        np.testing.assert_allclose(weighted, weights @ dp, rtol=tol, atol=tol)
    else:
        dp = wf.param_grad(walkers)
        tol = 2e-10
    np.testing.assert_array_equal(sign, [ref["sign"], -ref["sign"]])
    for name, got, expected in (("logpsi", value, ref["logpsi"]),
                                ("jet value", jvalue, ref["logpsi"]),
                                ("grad", grad[0], ref["grad"]),
                                ("lap", lap, ref["lap"]),
                                ("dp", dp[0], ref["dp"])):
        print(name, np.max(np.abs(got - expected)))
        np.testing.assert_allclose(got, expected, rtol=tol, atol=tol)


if __name__ == "__main__":
    for mode in sys.argv[1:] or [None]:
        main(mode)
