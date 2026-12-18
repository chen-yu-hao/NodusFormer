"""Native NodusFormer and FiR-NodusFormer evaluation on a CUDA device or the CPU."""

from importlib import import_module
from importlib.machinery import PathFinder
from pathlib import Path
import sys
from threading import Lock

import numpy as np


def _bindings():
    try:
        return import_module('ferminet_cpp')
    except ModuleNotFoundError as exc:
        if exc.name != 'ferminet_cpp':
            raise
        root = Path(__file__).resolve().parents[2]
        paths = [str(root / build / 'python') for build in ('build_cuda', 'build', 'build_cpu')]
        spec = PathFinder.find_spec('ferminet_cpp', paths)
        if spec is None:
            raise ImportError(
                'Build the ferminet_cpp_py CMake target for this Python interpreter '
                'and put its build/python directory on PYTHONPATH.'
            ) from exc
        sys.path.append(str(Path(spec.origin).parent))
        return import_module('ferminet_cpp')


def _seed(key):
    # Accept an integer or the two uint32 words of a FermiNet/JAX random key.
    if str(getattr(key, 'dtype', '')).startswith('key<'):
        from jax.random import key_data
        key = key_data(key)
    words = np.asarray(key)
    if words.ndim == 0:
        return int(words) & 0xFFFFFFFFFFFFFFFF
    high, low = words.reshape(2)
    return ((int(high) & 0xFFFFFFFF) << 32) | (int(low) & 0xFFFFFFFF)


def _parameter_leaves(tree):
    if isinstance(tree, dict):
        for name in sorted(tree):
            yield from _parameter_leaves(tree[name])
    elif isinstance(tree, (list, tuple)):
        for item in tree:
            yield from _parameter_leaves(item)
    else:
        yield np.asarray(tree, dtype=np.float64).ravel()


class _NativeNodusFormer:
    def __init__(self, nspins, charges, device, precision, device_id, workspace_mib, options,
                 arch='nodusformer'):
        self._fc = fc = _bindings()
        if device not in ('auto', 'cuda', 'cpu'):
            raise ValueError("device must be 'auto', 'cuda' or 'cpu'")
        if precision not in ('fp32', 'fp64', 'tf32'):
            raise ValueError("precision must be 'fp32', 'fp64' or 'tf32'")
        if arch not in ('nodusformer', 'fir_nodusformer'):
            raise ValueError("arch must be 'nodusformer' or 'fir_nodusformer'")
        if device == 'auto':
            device = 'cuda' if fc.cuda_device_count() else 'cpu'
        self.backend = device
        self.precision = precision if device == 'cuda' else 'fp64'
        self.architecture = arch
        self._cpu_cls_name = (
            'FirNodusFormerWavefunction' if arch == 'fir_nodusformer' else 'NodusFormerWavefunction'
        )
        self._gpu_cls_prefix = (
            'GpuFirNodusFormer' if arch == 'fir_nodusformer' else 'GpuNodusFormer'
        )
        self._ctx = None
        if device == 'cuda':
            if not fc.has_cuda_support():
                raise RuntimeError('CUDA execution requires a CUDA-enabled ferminet_cpp build')
            self._ctx = fc.CudaContext(device_id=device_id, precision=precision)
        self._nspins = tuple(nspins)
        self._charges = np.array(charges, dtype=np.float64, copy=True)
        self._canonical_spins = np.repeat([1., -1.], self._nspins)
        self._workspace_bytes = workspace_mib << 20
        if self._workspace_bytes < 0:
            raise ValueError("workspace_mib must be nonnegative")
        self._options = options
        self._atoms = self._spins = self._wf = self._ham = None
        self._initial_params = self._uploaded = None
        self._lock = Lock()

    def _system(self, atoms):
        if atoms.shape != (len(self._charges), 3):
            raise ValueError('atoms must have shape (number of nuclei, 3)')
        nuclei = [self._fc.Atom.from_atomic_number(round(float(q)), xyz, float(q))
                  for q, xyz in zip(self._charges, atoms)]
        return self._fc.SystemSpec(nuclei, self._nspins)

    def init(self, key=42):
        """Return immutable native parameters in the canonical flat checkpoint order."""
        # Native parameter initialization depends on the molecular composition.
        system = self._system(np.zeros((len(self._charges), 3)))
        wf = getattr(self._fc, self._cpu_cls_name)(system, seed=_seed(key), **self._options)
        params = np.frombuffer(wf.get_params().tobytes(), dtype=np.float64)
        with self._lock:
            self._initial_params = params
        return params

    def _prepare(self, params, atoms, spins, charges):
        if params is None:
            raise TypeError("params must be initialized network parameters")
        if charges is not None and not np.array_equal(charges, self._charges):
            raise ValueError('walker charges must match the network charges')
        atoms = np.asarray(atoms, dtype=np.float64)
        if self._atoms is None or not np.array_equal(self._atoms, atoms):
            fc = self._fc
            system = self._system(atoms)
            wf = getattr(fc, self._cpu_cls_name)(system, **self._options)
            if self._ctx is None:
                ham = fc.LocalEnergyEvaluator(system)
            else:
                if self.precision == 'fp64':
                    wf = getattr(fc, self._gpu_cls_prefix + 'F64')(wf, ctx=self._ctx)
                    ham = fc.GpuLocalEnergyF64(system, ctx=self._ctx)
                else:
                    wf = getattr(fc, self._gpu_cls_prefix + 'F32')(wf, ctx=self._ctx)
                    ham = fc.GpuLocalEnergyF32(system, ctx=self._ctx)
                wf.set_workspace_budget(self._workspace_bytes)
            self._wf, self._ham = wf, ham
            self._atoms = atoms.copy()
            self._spins = self._canonical_spins.copy()
            self._uploaded = None
        if spins is None:
            spins = self._canonical_spins
        if not np.array_equal(spins, self._spins):
            self._wf.set_spins(np.asarray(spins, dtype=np.float64))
            self._spins = np.array(spins, copy=True)
        if params is not self._uploaded:
            flat = (np.concatenate(list(_parameter_leaves(params)))
                    if isinstance(params, (dict, tuple, list)) else params)
            self._wf.set_params(flat)
            # Only the bytes-backed array from init() is safe to cache by identity.
            self._uploaded = params if params is self._initial_params else None

    def _walkers(self, positions):
        positions = np.asarray(positions)
        width = 3 * sum(self._nspins)
        if positions.ndim == 1 and positions.shape == (width,):
            return positions.reshape(1, width), True
        if positions.ndim == 2 and positions.shape[1] == width:
            return positions, False
        raise ValueError(f'positions must have shape ({width},) or (batch, {width})')

    def apply(self, params, positions, spins, atoms, charges):
        positions, single = self._walkers(positions)
        with self._lock:
            self._prepare(params, atoms, spins, charges)
            sign, logabs = self._wf.log_psi(positions)
        return (sign[0], logabs[0]) if single else (sign, logabs)

    def local_energy(self, params, positions, atoms, spins=None, charges=None):
        """Evaluate one flat walker or a batch of walkers for the same molecule."""
        positions, single = self._walkers(positions)
        with self._lock:
            self._prepare(params, atoms, spins, charges)
            values = self._ham.local_energy(self._wf, positions)
        return values[0] if single else values


def _normalize_native_options(precision, options, label):
    if options.pop('ndim', 3) != 3 or options.pop('lattice', None) is not None:
        raise ValueError(f'Native {label} requires an open-boundary 3D system')
    if options.pop('complex_output', False) or options.pop('states', 0):
        raise ValueError('This native local-energy interface takes a real ground-state wavefunction')
    if options.pop('feature_layer', None) is not None:
        raise ValueError('Custom JAX feature layers use nodusformer.jax_reference')
    if options.pop('tf32', False):
        precision = 'tf32'
    if options.get('dense_steps') is None:
        options.pop('dense_steps', None)
    if options.get('envelope') is None:
        options.pop('envelope', None)
    return precision


def _v2_tier_options(
    *,
    determinants,
    embed_dim,
    num_heads,
    heads_dim,
    qk_dim,
    lowrank_rank,
    attn_mode,
    jastrow_hidden_dim,
):
    return {
        'num_layers': 4,
        'embed_dim': embed_dim,
        'mlp_hidden_dims': [embed_dim],
        'num_heads': num_heads,
        'heads_dim': heads_dim,
        'qk_dim': qk_dim,
        'dense_steps': [1, 2, 3],
        'use_layer_norm': True,
        'lowrank_rank': lowrank_rank,
        'use_neural_pair_jastrow': True,
        'pair_jastrow_ctx_dim': 16,
        'pair_jastrow_hidden_dim': jastrow_hidden_dim,
        'pair_jastrow_scale': 0.5,
        'pair_jastrow_r0': 3.5,
        'determinants': determinants,
        'bias_orbitals': True,
        'envelope': 'isotropic',
        'jastrow': 'simple_ee',
        'rescale_inputs': True,
        'attn_mode': attn_mode,
        'use_attn_out_proj': True,
        'use_det_weights': False,
        'envelope_sigma_min': 0.05,
        'pair_rbf_profile': 'core_resolved',
        'use_l0_residual': True,
        'use_mb_jastrow': True,
        'mb_jastrow_hidden_dim': jastrow_hidden_dim,
    }


NODUSFORMER_PRESETS = {
    's1': _v2_tier_options(
        determinants=16, embed_dim=48, num_heads=4, heads_dim=16, qk_dim=16,
        lowrank_rank=32, attn_mode='dense_v', jastrow_hidden_dim=48,
    ),
    's1_hybrid': _v2_tier_options(
        determinants=16, embed_dim=48, num_heads=4, heads_dim=16, qk_dim=16,
        lowrank_rank=32, attn_mode='hybrid', jastrow_hidden_dim=48,
    ),
    's2': _v2_tier_options(
        determinants=24, embed_dim=64, num_heads=4, heads_dim=24, qk_dim=16,
        lowrank_rank=32, attn_mode='dense_v', jastrow_hidden_dim=48,
    ),
    's2_hybrid': _v2_tier_options(
        determinants=24, embed_dim=64, num_heads=4, heads_dim=24, qk_dim=16,
        lowrank_rank=32, attn_mode='hybrid', jastrow_hidden_dim=48,
    ),
    's2_wide': _v2_tier_options(
        determinants=24, embed_dim=64, num_heads=4, heads_dim=32, qk_dim=16,
        lowrank_rank=32, attn_mode='dense_v', jastrow_hidden_dim=64,
    ),
    's2_wide_hybrid': _v2_tier_options(
        determinants=24, embed_dim=64, num_heads=4, heads_dim=32, qk_dim=16,
        lowrank_rank=32, attn_mode='hybrid', jastrow_hidden_dim=64,
    ),
}

_PRESET_ALIASES = {
    's1_dv64': 's1',
    's1_hyb64': 's1_hybrid',
    's2_dv96': 's2',
    's2_hyb96': 's2_hybrid',
    's2_dv128': 's2_wide',
    's2_128': 's2_wide',
    's2_hyb128': 's2_wide_hybrid',
}


def nodusformer_preset_options(preset):
    """Return a copy of the NodusFormerWavefunction keyword options for a named tier preset."""
    key = str(preset).strip().lower().replace('-', '_')
    if key.startswith('nodusformer_'):
        key = key[len('nodusformer_'):]
    key = _PRESET_ALIASES.get(key, key)
    if key not in NODUSFORMER_PRESETS:
        valid = ', '.join(sorted(NODUSFORMER_PRESETS))
        raise ValueError(f"Unknown NodusFormer preset {preset!r}; expected one of: {valid}")
    opts = dict(NODUSFORMER_PRESETS[key])
    opts['mlp_hidden_dims'] = list(opts['mlp_hidden_dims'])
    opts['dense_steps'] = list(opts['dense_steps'])
    return opts


def make_nodusformer(nspins, charges, *, device='auto', precision='fp32', device_id=0,
                     workspace_mib=0, preset=None, **options):
    """Select native CUDA when available, with native FP64 CPU execution otherwise.

    Pass ``preset='s1'`` or ``preset='s2'`` (or ``'s1_hybrid'``, ``'s2_hybrid'``,
    ``'s2_wide'``, ``'s2_wide_hybrid'``) to select a thin-1e / fat-many-body
    NodusFormer v2 architecture preset; explicit keyword arguments override preset fields.
    """
    if preset is not None:
        merged = nodusformer_preset_options(preset)
        merged.update(options)
        options = merged
    precision = _normalize_native_options(precision, options, 'NodusFormer')
    return _NativeNodusFormer(
        nspins, charges, device, precision, device_id, workspace_mib, options, arch='nodusformer'
    )


def make_fir_nodusformer(nspins, charges, *, device='auto', precision='fp32', device_id=0, workspace_mib=0, **options):
    """Build native FiR-NodusFormer (CUDA when available, native FP64 CPU otherwise)."""
    precision = _normalize_native_options(precision, options, 'FiR-NodusFormer')
    return _NativeNodusFormer(
        nspins, charges, device, precision, device_id, workspace_mib, options, arch='fir_nodusformer'
    )


def make_nodusformer_local_energy(f, charges, nspins):
    """Build the native all-electron local energy with the FermiNetData call signature."""
    net = getattr(f, '__self__', None)
    if not isinstance(net, _NativeNodusFormer) or f != net.apply:
        raise TypeError('Pass net.apply from make_nodusformer, or use nodusformer.jax_reference for JAX functions')
    if tuple(nspins) != net._nspins or not np.array_equal(charges, net._charges):
        raise ValueError('Hamiltonian charges and spin counts must match the network')

    def local_energy(params, key, data):
        return net.local_energy(params, data.positions, data.atoms, data.spins, data.charges), None

    return local_energy


def make_fir_nodusformer_local_energy(f, charges, nspins):
    """Build the native all-electron local energy for FiR-NodusFormer with the FermiNetData call signature."""
    net = getattr(f, '__self__', None)
    if not isinstance(net, _NativeNodusFormer) or net.architecture != 'fir_nodusformer' or f != net.apply:
        raise TypeError('Pass net.apply from make_fir_nodusformer')
    if tuple(nspins) != net._nspins or not np.array_equal(charges, net._charges):
        raise ValueError('Hamiltonian charges and spin counts must match the network')

    def local_energy(params, key, data):
        return net.local_energy(params, data.positions, data.atoms, data.spins, data.charges), None

    return local_energy
