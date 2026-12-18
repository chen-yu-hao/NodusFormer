"""NodusFormer and FiR-NodusFormer with native CUDA and C++ CPU execution."""

from .native import (
    NODUSFORMER_PRESETS,
    make_fir_nodusformer,
    make_fir_nodusformer_local_energy,
    make_nodusformer,
    make_nodusformer_local_energy,
    nodusformer_preset_options,
)

make_fermi_net = make_nodusformer

__all__ = [
    'NODUSFORMER_PRESETS',
    'make_fermi_net',
    'make_fir_nodusformer',
    'make_fir_nodusformer_local_energy',
    'make_nodusformer',
    'make_nodusformer_local_energy',
    'nodusformer_preset_options',
]


def __getattr__(name):
    # Existing imports of JAX-specific types and layer builders remain available.
    if name in ('NodusFormerOptions', 'make_nodusformer_layers'):
        from . import jax_reference
        return getattr(jax_reference, name)
    raise AttributeError(name)
