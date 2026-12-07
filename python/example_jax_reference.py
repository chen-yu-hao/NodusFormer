"""Evaluate the lithium walker through the explicit JAX/folx reference."""

import jax
import jax.numpy as jnp
from ferminet.networks import FermiNetData
from nodusformer.jax_reference import make_nodusformer, make_nodusformer_local_energy

nspins = (2, 1)
charges = jnp.array([3.0])
walker = FermiNetData(
    positions=jnp.array([0.5, 0.1, 0.2, -0.4, 0.6, 0.1, 0.2, -0.7, 0.3]),
    spins=jnp.array([1.0, 1.0, -1.0]),
    atoms=jnp.zeros((1, 3)),
    charges=charges,
)
net = make_nodusformer(nspins, charges)
init_key, energy_key = jax.random.split(jax.random.PRNGKey(42))
local_energy = make_nodusformer_local_energy(net.apply, charges, nspins)
energy, _ = local_energy(net.init(init_key), energy_key, walker)
print(f"Li local energy (JAX/folx reference) = {float(energy):.6f} Ha")
