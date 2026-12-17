"""Float64 mathematical & KFAC verification suite for JAX NodusFormer."""

import os
import sys

os.environ.setdefault('JAX_PLATFORMS', 'cpu')
os.environ.setdefault('JAX_ENABLE_X64', '1')

from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
PY_ROOT = ROOT / 'python'
FERMINET_ROOT = os.environ.get('FERMINET_ROOT', '')
for p in (str(PY_ROOT), FERMINET_ROOT):
  if p and os.path.isdir(p) and p not in sys.path:
    sys.path.insert(0, p)

import jax
jax.config.update('jax_enable_x64', True)
import jax.numpy as jnp
import kfac_jax
import numpy as np
import pytest

from ferminet import curvature_tags_and_blocks
from ferminet import hamiltonian
from ferminet import networks
from nodusformer.jax_reference import NodusFormerOptions, make_nodusformer
from nodusformer.nodusformer import _logsumexp_from_slogdet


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


def test_multiref_variants_folx_and_native_parity():
  """Verify dense_v, hybrid, use_attn_out_proj, use_det_weights, envelope_sigma_min
  against jax.hessian (default) and native C++ FP64."""
  import ferminet_cpp as fc

  atoms = jnp.array([[0.0, 0.0, -0.7], [0.0, 0.0, 0.7]], dtype=jnp.float64)
  charges = jnp.array([6.0, 6.0], dtype=jnp.float64)
  nspins = (3, 2)
  nelec = sum(nspins)
  pos = jax.random.normal(jax.random.PRNGKey(41), (nelec * 3,), dtype=jnp.float64)
  spins = jnp.array([1, 1, 1, -1, -1], dtype=jnp.float64)
  data = networks.FermiNetData(
      positions=pos, spins=spins, atoms=atoms, charges=charges
  )
  sys_cpp = fc.SystemSpec(
      [fc.Atom('C', 6, [0.0, 0.0, -0.7]), fc.Atom('C', 6, [0.0, 0.0, 0.7])],
      list(nspins),
  )

  cases = [
      dict(
          name='dense_v_no_wo',
          attn_mode='dense_v',
          use_attn_out_proj=False,
          use_det_weights=False,
          envelope_sigma_min=0.0,
          dense_steps=(1, 2, 3),
      ),
      dict(
          name='dense_v_wo_detw_smin',
          attn_mode='dense_v',
          use_attn_out_proj=True,
          use_det_weights=True,
          envelope_sigma_min=0.05,
          dense_steps=(1, 2, 3),
      ),
      dict(
          name='hybrid_wo_detw_smin',
          attn_mode='hybrid',
          use_attn_out_proj=True,
          use_det_weights=True,
          envelope_sigma_min=0.05,
          dense_steps=(1, 2, 3),
      ),
  ]

  for idx, c in enumerate(cases):
    kw = dict(
        determinants=4,
        num_layers=4,
        embed_dim=24,
        num_heads=2,
        heads_dim=8,
        qk_dim=4,
        mlp_hidden_dims=(24,),
        dense_steps=c['dense_steps'],
        lowrank_rank=4,
        use_layer_norm=True,
        use_neural_pair_jastrow=True,
        pair_jastrow_ctx_dim=6,
        pair_jastrow_hidden_dim=12,
        rescale_inputs=True,
        attn_mode=c['attn_mode'],
        use_attn_out_proj=c['use_attn_out_proj'],
        use_det_weights=c['use_det_weights'],
        envelope_sigma_min=c['envelope_sigma_min'],
    )
    net = make_nodusformer(nspins, charges, **kw)
    params = net.init(jax.random.PRNGKey(100 + idx))
    # Mutate det_log_weights and negative envelope sigma to stress both features!
    if c['use_det_weights']:
      params['det_log_weights'] = jnp.array([0.4, -0.7, 0.2, 0.5], dtype=jnp.float64)
    if c['envelope_sigma_min'] > 0.0:
      for k_env in ('envelope_1e', 'envelope_lr'):
        for ch_p in params[k_env]:
          s = ch_p['sigma']
          ch_p['sigma'] = jnp.where(
              (jnp.arange(s.size).reshape(s.shape) % 3) == 0, -1.2, s
          )

    # 1. Exact folx vs jax.hessian local energy
    e_def, _ = hamiltonian.local_energy(
        net.apply, charges, nspins, use_scan=False, laplacian_method='default'
    )(params, jax.random.PRNGKey(0), data)
    e_folx, _ = hamiltonian.local_energy(
        net.apply, charges, nspins, use_scan=False, laplacian_method='folx'
    )(params, jax.random.PRNGKey(0), data)
    err_folx = abs(float(e_folx - e_def))
    assert err_folx < 1e-10, f"{c['name']} folx mismatch: {err_folx}"

    # 2. Exact JAX <-> C++ FP64 flat PyTree parity (log_psi, E_L, dtheta)!
    leaves = jax.tree_util.tree_leaves(params)
    flat_jax = np.concatenate([np.asarray(x, dtype=np.float64).ravel() for x in leaves])
    wf_cpp = fc.NodusFormerWavefunction(
        sys_cpp,
        num_layers=kw['num_layers'],
        embed_dim=kw['embed_dim'],
        num_heads=kw['num_heads'],
        heads_dim=kw['heads_dim'],
        qk_dim=kw['qk_dim'],
        mlp_hidden_dims=list(kw['mlp_hidden_dims']),
        dense_steps=list(kw['dense_steps']),
        use_layer_norm=kw['use_layer_norm'],
        lowrank_rank=kw['lowrank_rank'],
        use_neural_pair_jastrow=kw['use_neural_pair_jastrow'],
        pair_jastrow_ctx_dim=kw['pair_jastrow_ctx_dim'],
        pair_jastrow_hidden_dim=kw['pair_jastrow_hidden_dim'],
        determinants=kw['determinants'],
        rescale_inputs=kw['rescale_inputs'],
        attn_mode=kw['attn_mode'],
        use_attn_out_proj=kw['use_attn_out_proj'],
        use_det_weights=kw['use_det_weights'],
        envelope_sigma_min=kw['envelope_sigma_min'],
    )
    assert wf_cpp.num_params == flat_jax.size, (
        f"{c['name']} param count mismatch: cpp={wf_cpp.num_params} jax={flat_jax.size}"
    )
    wf_cpp.set_params(flat_jax)

    pos_np = np.asarray(pos, dtype=np.float64).reshape(1, -1)
    s_jax, l_jax = net.apply(params, pos, spins, atoms, charges)
    s_cpp, l_cpp = wf_cpp.log_psi(pos_np)
    assert float(s_cpp[0]) == float(s_jax)
    err_log = abs(float(l_cpp[0]) - float(l_jax)) / max(1.0, abs(float(l_jax)))
    assert err_log < 1e-12, f"{c['name']} log_abs mismatch: {err_log}"

    ham_cpp = fc.LocalEnergyEvaluator(sys_cpp)
    e_cpp = float(ham_cpp.local_energy(wf_cpp, pos_np)[0])
    err_el = abs(e_cpp - float(e_def)) / max(1.0, abs(float(e_def)))
    assert err_el < 1e-11, f"{c['name']} E_L mismatch: {err_el}"

    dp_jax_tree = jax.grad(lambda p: net.apply(p, pos, spins, atoms, charges)[1])(params)
    dp_jax = np.concatenate(
        [np.asarray(x, dtype=np.float64).ravel() for x in jax.tree_util.tree_leaves(dp_jax_tree)]
    )
    dp_cpp = wf_cpp.param_grad(pos_np)
    dp_cpp = np.asarray(dp_cpp, dtype=np.float64).ravel()
    err_dp = float(np.max(np.abs(dp_cpp - dp_jax) / np.maximum(1.0, np.abs(dp_jax))))
    assert err_dp < 1e-11, f"{c['name']} dtheta mismatch: {err_dp}"

    print(
        f"[PASS] {c['name']:22s} | P={flat_jax.size:6d} | "
        f"|folx-def|={err_folx:.2e} log={err_log:.2e} E_L={err_el:.2e} dp={err_dp:.2e}"
    )


def test_rejects_invalid_architecture_options():
  """Validate shape-affecting options before JAX builds parameter trees."""
  charges = jnp.array([1.0], dtype=jnp.float64)
  nspins = (1, 0)

  invalid_kwargs = [
      dict(embed_dim=0),
      dict(num_heads=0),
      dict(heads_dim=0),
      dict(qk_dim=0),
      dict(mlp_hidden_dims=(8, 0)),
      dict(pair_jastrow_ctx_dim=0),
      dict(pair_jastrow_hidden_dim=0),
      dict(pair_jastrow_scale=np.nan),
      dict(pair_jastrow_scale=np.inf),
      dict(pair_jastrow_r0=np.nan),
      dict(pair_jastrow_r0=np.inf),
      dict(pair_jastrow_r0=0.0),
  ]
  for kwargs in invalid_kwargs:
    with pytest.raises(ValueError):
      make_nodusformer(nspins, charges, **kwargs)

  # Pair-Jastrow dimensions are irrelevant when the optional branch is disabled.
  net = make_nodusformer(
      nspins,
      charges,
      use_neural_pair_jastrow=False,
      pair_jastrow_ctx_dim=0,
      pair_jastrow_hidden_dim=0,
  )
  assert isinstance(net.options, NodusFormerOptions)


def test_logsumexp_handles_all_singular_determinants():
  """A nodal determinant mixture returns the zero-psi convention, not NaN."""
  sign, logabs = _logsumexp_from_slogdet(
      jnp.zeros((2,), dtype=jnp.float64),
      jnp.full((2,), -jnp.inf, dtype=jnp.float64),
  )
  assert float(sign) == 0.0
  assert bool(jnp.isneginf(logabs))

  # A zero-weight singular determinant must not poison a valid determinant.
  sign, logabs = _logsumexp_from_slogdet(
      jnp.array([0.0, 1.0], dtype=jnp.float64),
      jnp.array([-jnp.inf, 0.0], dtype=jnp.float64),
  )
  assert float(sign) == 1.0
  assert abs(float(logabs)) < 1e-12


if __name__ == '__main__':
  test_antisymmetry_and_folx_parity()
  test_multiref_variants_folx_and_native_parity()
