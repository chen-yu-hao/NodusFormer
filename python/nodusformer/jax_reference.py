"""Explicit JAX/folx reference API, including JAX transformations and KFAC tags."""

from functools import partial

from ferminet import hamiltonian

from .nodusformer import (
    NodusFormerOptions,
    make_fermi_net,
    make_nodusformer,
    make_nodusformer_layers,
)

make_nodusformer_local_energy = partial(hamiltonian.local_energy, laplacian_method='folx')
