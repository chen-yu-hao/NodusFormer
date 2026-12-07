"""Float64 mathematical & KFAC verification suite for JAX NodusFormer."""

import os
import sys

os.environ.setdefault('JAX_PLATFORMS', 'cpu')
os.environ.setdefault('JAX_ENABLE_X64', '1')

from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
PY_ROOT = ROOT / 'python'
FERMINET_ROOT = Path(os.environ.get('FERMINET_ROOT', '/data2/lyl/VMC/ferminet'))
for p in (str(PY_ROOT), str(FERMINET_ROOT)):
  if os.path.isdir(p) and p not in sys.path:
    sys.path.insert(0, p)

import jax
jax.config.update('jax_enable_x64', True)
import jax.numpy as jnp
import kfac_jax
import numpy as np

from ferminet import curvature_tags_and_blocks
from ferminet import hamiltonian
from ferminet import networks
from nodusformer.jax_reference import NodusFormerOptions, make_nodusformer


def test_antisymmetry_and_folx_parity():
  atoms = jnp.array([[0.0, 0.0, -0.7], [0.0, 0.0, 0.7]], dtype=jnp.float64)
  charges = jnp.array([6.0, 6.0], dtype=jnp.float64)
  nspins = (3, 3)
  nelec = sum(nspins)

  net = make_nodusformer(
      nspins,
      charges,
      determinants=4,
      num_layers=4,
      embed_dim=32,
      num_heads=4,
      heads_dim=8,
      qk_dim=4,
      mlp_hidden_dims=(32,),
      dense_steps=(1, 3),
      lowrank_rank=4,
      use_layer_norm=True,
      use_neural_pair_jastrow=True,
      rescale_inputs=True,
  )
  assert isinstance(net.options, NodusFormerOptions)
  params = net.init(jax.random.PRNGKey(17))
  pos = jax.random.normal(jax.random.PRNGKey(29), (nelec * 3,), dtype=jnp.float64)
  spins = jnp.array([1, 1, 1, -1, -1, -1], dtype=jnp.float64)
  data = networks.FermiNetData(
      positions=pos, spins=spins, atoms=atoms, charges=charges
  )

  # 1. Antisymmetry under same-spin swap
  s0, l0 = net.apply(params, pos, spins, atoms, charges)
  pos_r = pos.reshape(nelec, 3)
  pos_swap = pos_r.at[0].set(pos_r[2]).at[2].set(pos_r[0]).reshape(-1)
  s1, l1 = net.apply(params, pos_swap, spins, atoms, charges)
  assert abs(float(s0 + s1)) < 1e-12
  assert abs(float(l0 - l1)) < 1e-12

  # 2. Exact folx vs default (jax.hessian) local energy
  e_def, _ = hamiltonian.local_energy(
      net.apply, charges, nspins, use_scan=False, laplacian_method='default'
  )(params, jax.random.PRNGKey(0), data)
  e_folx, _ = hamiltonian.local_energy(
      net.apply, charges, nspins, use_scan=False, laplacian_method='folx'
  )(params, jax.random.PRNGKey(0), data)
  err = abs(float(e_folx - e_def))
  assert err < 1e-9, f'folx mismatch: {err}'

  # 3. KFAC registration check
  b_pos = jax.random.normal(jax.random.PRNGKey(3), (4, nelec * 3), dtype=jnp.float64)
  b_data = networks.FermiNetData(
      positions=b_pos,
      spins=jnp.broadcast_to(spins, (4, nelec)),
      atoms=jnp.broadcast_to(atoms, (4, 2, 3)),
      charges=jnp.broadcast_to(charges, (4, 2)),
  )

  def fake_loss(p, d):
    _, la = jax.vmap(net.apply, in_axes=(None, 0, 0, 0, 0))(
        p, d.positions, d.spins, d.atoms, d.charges
    )
    kfac_jax.register_normal_predictive_distribution(la[:, None])
    return jnp.mean(la)

  opt = kfac_jax.Optimizer(
      jax.value_and_grad(fake_loss),
      l2_reg=0.0,
      norm_constraint=1e-3,
      learning_rate_schedule=lambda t: jnp.asarray(0.05),
      estimation_mode='fisher_exact',
      multi_device=False,
      auto_register_kwargs=dict(
          graph_patterns=curvature_tags_and_blocks.GRAPH_PATTERNS
      ),
  )
  opt.init(params, jax.random.PRNGKey(5), b_data)
  naive_gt1 = [
      [tuple(s) for s in blk.parameters_shapes]
      for blk in opt._estimator.blocks
      if 'Naive' in type(blk).__name__
      and any(int(np.prod(s)) > 1 for s in blk.parameters_shapes)
  ]
  assert naive_gt1 == [[(4, 4, 6)]], f'Unexpected NaiveDiagonal blocks: {naive_gt1}'
  print(f'[PASS] JAX NodusFormer float64: |folx-def|={err:.2e}, KFAC blocks verified!')


if __name__ == '__main__':
  test_antisymmetry_and_folx_parity()
