"""NodusFormer: Sub-quartic O(N^3) low-rank backflow neural wavefunction (JAX/folx reference)."""

from nodusformer.nodusformer import (
    NodusFormerOptions,
    make_fermi_net,
    make_nodusformer,
    make_nodusformer_layers,
)

__all__ = [
    'NodusFormerOptions',
    'make_fermi_net',
    'make_nodusformer',
    'make_nodusformer_layers',
]
