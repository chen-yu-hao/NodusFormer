"""Regenerate the molecular FP64 fixture with bytedance/jaqmc at 55bcc03c."""
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from jaqmc.app.molecule.data import MoleculeData
from jaqmc.app.molecule.wavefunction.lapnet import LapNetWavefunction

jax.config.update("jax_enable_x64", True)


def native_layout(params):
    """Account for the native orbital head's bias-first layout and atom-major envelope."""
    pieces = []
    for spin in ("_env_up", "_env_down"):
        for leaf in ("pi", "sigma"):
            pieces.append(params["envelope_layer"][spin][leaf].transpose(1, 2, 0))
    for leaf in ("alpha_anti", "alpha_par"):
        pieces.append(params["jastrow_layer"][leaf])
    backbone = params["backbone_layer"]

    def dense(layer):
        pieces.extend((layer["kernel"], layer["bias"]))

    dense(backbone["input_projection"])
    for i in range(2):
        layer = backbone[f"layers_{i}"]
        for name in ("qk_projection", "value_projection", "output_projection", "value_update"):
            dense(layer[name])
        if i == 0:
            for j in range(2):
                dense(layer[f"qk_update_layers_{j}"])
        for name in ("qk_layernorm", "value_layernorm", "post_attention_layernorm"):
            pieces.extend((layer[name]["scale"], layer[name]["bias"]))
    for i in range(2):
        layer = params["orbital_layer"]["SplitChannelDense_0"][f"DenseGeneral_{i}"]
        pieces.extend((layer["bias"], layer["kernel"]))
    return np.concatenate([np.asarray(x).ravel() for x in pieces]).tolist()


def main():
    model = LapNetWavefunction(nspins=(2, 1), ndets=2, num_layers=2, num_heads=2,
                               heads_dim=2, use_layernorm=True, use_orbital_bias=True)
    electrons = jnp.array([[.6, .3, .1], [-.25, .11, .8], [.3, -.4, .7]])
    atoms = jnp.array([[0., 0., 0.], [1.3, 0., 0.]])
    def data(r):
        return MoleculeData(electrons=r, atoms=atoms, charges=jnp.array([2., 1.]))
    params = jax.tree.map(lambda a: a.astype(jnp.float64),
                          model.init(jax.random.key(7), data(electrons))["params"])
    # Distinguish every envelope axis and exercise both signs of abs(sigma).
    for i, spin in enumerate(("_env_up", "_env_down")):
        env = params["envelope_layer"][spin]
        offsets = jnp.arange(12).reshape(3, 2, 2) / 30 + i / 7
        env["pi"] += offsets
        env["sigma"] = (env["sigma"] + offsets) * jnp.where(offsets > .25, -1., 1.)
    def logpsi(p, r):
        return model.apply({"params": p}, data(r))["logpsi"]
    value = model.apply({"params": params}, data(electrons))
    gc, gp = jax.grad(logpsi, (1, 0))(params, electrons)
    lap = jnp.trace(jax.hessian(logpsi, 1)(params, electrons).reshape(9, 9))
    fixture = dict(atoms=atoms.tolist(), r=electrons.tolist(), theta=native_layout(params),
                   sign=float(value["sign_logpsi"]), logpsi=float(value["logpsi"]),
                   grad=gc.ravel().tolist(), lap=float(lap), dp=native_layout(gp))
    (Path(__file__).parent / "data" / "lapnet_jaqmc.json").write_text(json.dumps(fixture) + "\n")


if __name__ == "__main__":
    main()
