# Copyright 2026 NodusFormer Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""NodusFormer: Sub-quartic O(N^3) low-rank backflow determinant neural wavefunction.

Standalone JAX + `folx` Forward-Laplacian reference implementation of
**NodusFormer** (formerly prototyped as `nodusformer`).

Architecture
------------
1. **Low-rank electron-indexed backflow determinant** (true O(N^3)):

     A^(k) = A^(k)_1e(g) + P^(k)(a) @ V^(k)

   where ``A^(k)_1e(g)`` in R^{K x N x N} is strictly one-electron sparse,
   ``P^(k)(a)`` in R^{K x N x R} (default ``R = 32``) is a compact dense
   many-body factor multiplied by its one-electron envelope via an analytic
   sparse-envelope rule, and ``V^(k)`` in R^{K x R x N} is a learned orbital
   mixing basis. The analytic Forward-Laplacian rule ``_nodusformer_slogdet``
   evaluates exact gradients and Laplacians in O(K N^3 + 3 K N^2 R^2) FLOPs
   with zero ``(3N, K, N, N)`` tensor allocation.

2. **Fast-Slow Loop Transformer backbone**:
   Runs ``num_layers`` (default 4) cheap one-electron sparse MLP layers with
   initial-embedding ``g0`` input injection and analytic RMSNorm, 1 sparse-qk
   pairwise-biased attention layer at step 0, and ``len(dense_steps)``
   (default 3, at steps 1, 2, and 3) dense-value pairwise-biased attention +
   ``d_a = 256`` (4 heads x 64, ``qk_dim = 64``) fused nonlinear MLP
   updates.

3. **Short-range-damped, bounded O(N^2) neural pair Jastrow**:

     J_neural = 0.5 * sum_{i != j} (s / (1 + r_ij^2 / r0^2)) * tanh(MLP_ij)

   conditioned on smooth C^infinity Gaussian + inverse-power RBFs of
   ``r_ij^2``, spin pair, and symmetric 1e context ``(u_i + u_j)/2``,
   ``(u_i - u_j)^2/2``.

4. **Post-determinant Jastrow**:
   Applies ``simple_ee`` (and ``J_neural``) in log space after ``slogdet``.
"""

from typing import NamedTuple, Optional, Tuple, Union

from absl import logging
import attr
import chex
from ferminet import envelopes
from ferminet import jastrows
from ferminet import network_blocks
from ferminet import networks
from ferminet import psiformer
import folx
from folx import api as folx_api
import jax
import jax.numpy as jnp
import numpy as np


# =============================================================================

# 1. Analytic Forward-Laplacian Primitives (Sparse-Dense Add, Pair RBF & Attn)

# =============================================================================

class _Operand(NamedTuple):
  """Value, Jacobian and Laplacian of an operand of the attention rule.

  kind is one of:
    'const': no dependence on the inputs (jac and lapl are None).
    'electron': row j of the sequence axis depends only on the ndim
      coordinates of electron j; jac has shape (ndim, *x.shape) and
      jac[c, ..., j, :] is the derivative wrt coordinate c of electron j.
    'dense': jac has shape (n_inputs, *x.shape).
  """
  x: jnp.ndarray
  jac: Optional[jnp.ndarray]
  lapl: Optional[jnp.ndarray]
  kind: str


def _as_operand(x, n_inputs: int) -> _Operand:
  """Converts a folx argument into an _Operand, detecting electron sparsity."""
  if not isinstance(x, folx_api.FwdLaplArray):
    return _Operand(x, None, None, 'const')
  jac = x.jacobian
  if jac.x0_idx is not None:
    try:
      idx = np.asarray(jac.x0_idx)
    except jax.errors.TracerArrayConversionError:
      idx = None
    # Arrays are (n, heads, dim); expect idx[c, j, h, d] == ndim * j + c.
    if idx is not None and idx.ndim == 4:
      ndim, n, _, _ = idx.shape
      expected = (ndim * np.arange(n)[None, :, None, None] +
                  np.arange(ndim)[:, None, None, None])
      if ndim * n == n_inputs and np.array_equal(
          idx, np.broadcast_to(expected, idx.shape)):
        return _Operand(x.x, jac.data, x.laplacian, 'electron')
  dense = jac.dense_array
  if dense.shape[0] < n_inputs:
    dense = jnp.pad(
        dense, [(0, n_inputs - dense.shape[0])] + [(0, 0)] * (dense.ndim - 1))
  return _Operand(x.x, dense, x.laplacian, 'dense')


def _logits_jac_lapl(q: _Operand, k: _Operand, n: int):
  """Jacobian and Laplacian of z = einsum('ihd,jhd->hij', q, k).

  Args:
    q: queries, 'dense' (or 'const').
    k: keys, 'electron', 'dense' or 'const'.
    n: number of electrons.

  Returns:
    jac (n_inputs, h, i, j) and lapl (h, i, j).
  """
  assert q.kind in ('const', 'dense')
  jac, lapl = 0.0, 0.0
  if q.kind == 'dense':
    jac = jnp.einsum('cihd,jhd->chij', q.jac, k.x)
    lapl = jnp.einsum('ihd,jhd->hij', q.lapl, k.x)
  if k.kind == 'const':
    return jac, lapl
  lapl = lapl + jnp.einsum('ihd,jhd->hij', q.x, k.lapl)
  if k.kind == 'dense':
    jac = jac + jnp.einsum('ihd,cjhd->chij', q.x, k.jac)
    if q.kind == 'dense':
      lapl = lapl + 2 * jnp.einsum('cihd,cjhd->hij', q.jac, k.jac)
    return jac, lapl
  # k is electron-sparse: d z_hij / d r_{e,c} is non-zero only for e == j.
  ndim = k.jac.shape[0]
  small = jnp.einsum('ihd,cjhd->chij', q.x, k.jac)
  idx = jnp.arange(n)
  if q.kind == 'const':
    jac = jnp.zeros((n, ndim, *small.shape[1:]), dtype=small.dtype)
  else:
    jac = jac.reshape(n, ndim, *small.shape[1:])
  jac = (
      jac.at[idx, :, :, :, idx]
      .add(jnp.moveaxis(small, -1, 0))
      .reshape(n * ndim, *small.shape[1:])
  )
  if q.kind == 'dense':
    q_jac = q.jac.reshape(n, ndim, *q.jac.shape[1:])  # (e, c, i, h, d)
    lapl = lapl + 2 * jnp.einsum('jcihd,cjhd->hij', q_jac, k.jac)
  return jac, lapl


def _weighted_sum_jac_lapl(s: _Operand, v: _Operand, n: int):
  """Jacobian and Laplacian of o = einsum('hij,jhd->ihd', s, v).

  Args:
    s: attention weights, 'dense' (or 'const').
    v: values, 'electron', 'dense' or 'const'.
    n: number of electrons.

  Returns:
    jac (n_inputs, i, h, d) and lapl (i, h, d).
  """
  assert s.kind in ('const', 'dense')
  jac, lapl = 0.0, 0.0
  if s.kind == 'dense':
    jac = jnp.einsum('chij,jhd->cihd', s.jac, v.x)
    lapl = jnp.einsum('hij,jhd->ihd', s.lapl, v.x)
  if v.kind == 'const':
    return jac, lapl
  lapl = lapl + jnp.einsum('hij,jhd->ihd', s.x, v.lapl)
  if v.kind == 'dense':
    jac = jac + jnp.einsum('hij,cjhd->cihd', s.x, v.jac)
    if s.kind == 'dense':
      lapl = lapl + 2 * jnp.einsum('chij,cjhd->ihd', s.jac, v.jac)
    return jac, lapl
  # v is electron-sparse: d o_ihd / d r_{j,c} = s_hij dv_{c,j,h,d}.
  ndim = v.jac.shape[0]
  outer = jnp.einsum('hij,cjhd->jcihd', s.x, v.jac)
  jac = jac + outer.reshape(n * ndim, *outer.shape[2:])
  if s.kind == 'dense':
    s_jac = s.jac.reshape(n, ndim, *s.jac.shape[1:])  # (e, c, h, i, j)
    s_jac = jnp.diagonal(s_jac, axis1=0, axis2=4)  # (c, h, i, j) with e == j
    lapl = lapl + 2 * jnp.einsum('chij,cjhd->ihd', s_jac, v.jac)
  return jac, lapl


class _Operand2D(NamedTuple):
  """2D array operand (n, dim) with detected one-electron sparsity."""
  x: jnp.ndarray
  jac: Optional[jnp.ndarray]
  lapl: Optional[jnp.ndarray]
  x0_idx: Optional[np.ndarray]
  kind: str  # 'const', 'electron', or 'dense'


def _infer_n_inputs(args) -> int:
  n_inputs = 0
  for a in args:
    if isinstance(a, folx_api.FwdLaplArray):
      n_i = (
          a.jacobian.max_n + 1
          if a.jacobian.weak
          else a.jacobian.data.shape[0]
      )
      if n_i > n_inputs:
        n_inputs = n_i
  return n_inputs


def _as_2d_operand(x, n_inputs: int) -> _Operand2D:
  """Converts a 2D (n, dim) folx argument into an _Operand2D."""
  if not isinstance(x, folx_api.FwdLaplArray):
    return _Operand2D(x, None, None, None, 'const')
  jac = x.jacobian
  if jac.x0_idx is not None:
    try:
      idx = np.asarray(jac.x0_idx)
    except jax.errors.TracerArrayConversionError:
      idx = None
    if idx is not None and idx.ndim == 3:
      ndim, n, _ = idx.shape
      expected = (
          ndim * np.arange(n)[None, :, None]
          + np.arange(ndim)[:, None, None]
      )
      if ndim * n == n_inputs and np.array_equal(
          idx, np.broadcast_to(expected, idx.shape)
      ):
        return _Operand2D(x.x, jac.data, x.laplacian, idx, 'electron')
  dense = jac.dense_array
  if dense.shape[0] < n_inputs:
    dense = jnp.pad(
        dense,
        [(0, n_inputs - dense.shape[0])] + [(0, 0)] * (dense.ndim - 1),
    )
  return _Operand2D(x.x, dense, x.laplacian, None, 'dense')


@jax.jit
def _nodusformer_sparse_dense_add(
    x: jnp.ndarray, y: jnp.ndarray
) -> jnp.ndarray:
  """Elementwise x + y avoiding dense materialization of sparse-Jacobian arg."""
  return x + y


def _sparse_dense_add_forward_laplacian(args, kwargs, sparsity_threshold):
  """Analytic Forward Laplacian for adding an electron-sparse and dense array."""
  del kwargs
  if (
      len(args) != 2
      or any(a.ndim != 2 for a in args)
      or args[0].shape != args[1].shape
  ):
    return folx.forward_laplacian(
        lambda x, y: x + y,
        disable_jit=True,
        sparsity_threshold=sparsity_threshold,
    )(*args)
  n_inputs = _infer_n_inputs(args)
  if n_inputs == 0:
    a_x = args[0].x if isinstance(args[0], folx_api.FwdLaplArray) else args[0]
    b_x = args[1].x if isinstance(args[1], folx_api.FwdLaplArray) else args[1]
    return a_x + b_x
  a = _as_2d_operand(args[0], n_inputs)
  b = _as_2d_operand(args[1], n_inputs)
  n, dim = a.x.shape
  out_x = a.x + b.x

  if a.kind == 'const' and b.kind == 'const':
    return out_x
  if a.kind == 'const':
    return folx_api.FwdLaplArray(
        out_x, folx_api.FwdJacobian(b.jac, b.x0_idx), b.lapl
    )
  if b.kind == 'const':
    return folx_api.FwdLaplArray(
        out_x, folx_api.FwdJacobian(a.jac, a.x0_idx), a.lapl
    )
  if a.kind == 'electron' and b.kind == 'electron':
    return folx_api.FwdLaplArray(
        out_x, folx_api.FwdJacobian(a.jac + b.jac, a.x0_idx), a.lapl + b.lapl
    )
  if a.kind == 'electron' and b.kind == 'dense':
    s, d = a, b
  elif b.kind == 'electron' and a.kind == 'dense':
    s, d = b, a
  else:
    return folx_api.FwdLaplArray(
        out_x,
        folx_api.FwdJacobian.from_dense(a.jac + b.jac),
        a.lapl + b.lapl,
    )
  ndim = s.jac.shape[0]
  idx = jnp.arange(n)
  jac = (
      d.jac.reshape(n, ndim, n, dim)
      .at[idx, :, idx, :]
      .add(jnp.moveaxis(s.jac, 0, 1))
      .reshape(n * ndim, n, dim)
  )
  return folx_api.FwdLaplArray(
      out_x, folx_api.FwdJacobian.from_dense(jac), s.lapl + d.lapl
  )


folx.register_function(
    _nodusformer_sparse_dense_add.__name__,
    _sparse_dense_add_forward_laplacian,
)


# Smooth C^infinity pairwise radial basis functions of u = r_ij^2.
# Core radius c = 0.3 a_0 ensures C^infinity smoothness at r_ij = 0 (zero 1/r_ij
# Laplacian singularity -> never interferes with the Kato cusp condition).
_RBF_CORE_C = 0.3
_RBF_SHELL_MUS = (
    0.30, 0.50, 0.75, 1.05, 1.40, 1.80,
    2.30, 2.90, 3.60, 4.40, 5.40, 6.60,
)
_RBF_SHELL_SIGMAS = (
    0.25, 0.28, 0.32, 0.38, 0.45, 0.52,
    0.62, 0.72, 0.85, 1.00, 1.15, 1.35,
)
_RBF_INVPOW_AS = (0.30, 0.50, 1.00)
_RBF_INVPOW_PS = (0.50, 1.00, 0.50)
_NUM_RBF_PER_SPIN = 1 + len(_RBF_SHELL_MUS) + len(_RBF_INVPOW_AS)  # 16


def _rbf_vals_and_derivs(
    u: jnp.ndarray,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
  """Evaluates smooth basis phi_m(u), phi'_m(u), phi''_m(u) for u = r_ij^2."""
  dtype = u.dtype
  c0 = jnp.ones(u.shape + (1,), dtype=dtype)
  z0 = jnp.zeros(u.shape + (1,), dtype=dtype)

  c_sq = jnp.asarray(_RBF_CORE_C ** 2, dtype=dtype)
  s = jnp.sqrt(u + c_sq)[..., None]
  inv_s = 1.0 / s
  s_prime = 0.5 * inv_s
  s_dprime = -0.25 * (inv_s * inv_s * inv_s)

  mus = jnp.asarray(_RBF_SHELL_MUS, dtype=dtype)
  inv_sig2 = jnp.asarray(
      [1.0 / (sig * sig) for sig in _RBF_SHELL_SIGMAS], dtype=dtype
  )
  ds = s - mus
  gauss = jnp.exp(-0.5 * inv_sig2 * (ds * ds))
  f_s = -inv_sig2 * ds * gauss
  f_ss = inv_sig2 * (inv_sig2 * (ds * ds) - 1.0) * gauss
  gauss_d1 = f_s * s_prime
  gauss_d2 = f_ss * (s_prime * s_prime) + f_s * s_dprime

  a_sq = jnp.asarray([a * a for a in _RBF_INVPOW_AS], dtype=dtype)
  ps = jnp.asarray(_RBF_INVPOW_PS, dtype=dtype)
  w = 1.0 / (u[..., None] + a_sq)
  invpow = w ** ps
  invpow_d1 = -ps * invpow * w
  invpow_d2 = ps * (ps + 1.0) * invpow * (w * w)

  vals = jnp.concatenate([c0, gauss, invpow], axis=-1)
  d1 = jnp.concatenate([z0, gauss_d1, invpow_d1], axis=-1)
  d2 = jnp.concatenate([z0, gauss_d2, invpow_d2], axis=-1)
  return vals, d1, d2


def _pair_rbf_impl(ee: jnp.ndarray) -> jnp.ndarray:
  """Smooth C^infinity off-diagonal radial basis of shape (..., n, n, K)."""
  n = ee.shape[-2]
  u = jnp.sum(ee * ee, axis=-1)
  vals, _, _ = _rbf_vals_and_derivs(u)
  off_diag = 1.0 - jnp.eye(n, dtype=ee.dtype)
  return vals * off_diag[..., None]


@jax.jit
def _nodusformer_pair_rbf_features(ee: jnp.ndarray) -> jnp.ndarray:
  """Smooth off-diagonal pairwise RBF features with analytic folx rule."""
  return _pair_rbf_impl(ee)


def _pair_rbf_forward_laplacian(args, kwargs, sparsity_threshold):
  """Analytic Forward Laplacian for smooth off-diagonal pairwise RBFs."""
  del kwargs
  (ee_arg,) = args
  if not isinstance(ee_arg, folx_api.FwdLaplArray):
    return _pair_rbf_impl(ee_arg)
  if ee_arg.ndim >= 1:
    ndim = ee_arg.shape[-1]
    if sparsity_threshold < 2 * ndim:
      logging.warning(
          '_pair_rbf_forward_laplacian called with sparsity_threshold=%s < '
          '2 * ndim (%d); sparsity_threshold >= 2 * ndim is needed to preserve '
          'pair-sparse Forward Laplacians (otherwise r_ee and pairwise '
          'operations may silently densify / fall back to dense).',
          sparsity_threshold,
          2 * ndim,
      )
  if (
      ee_arg.ndim == 3
      and ee_arg.shape[0] == ee_arg.shape[1]
      and ee_arg.jacobian.x0_idx is not None
  ):
    n, _, ndim = ee_arg.shape
    try:
      idx = np.asarray(ee_arg.jacobian.x0_idx)
    except jax.errors.TracerArrayConversionError:
      idx = None
    if idx is not None and idx.shape == (2, n, n, ndim):
      i_grid = np.arange(n)[:, None, None]
      j_grid = np.arange(n)[None, :, None]
      c_grid = np.arange(ndim)[None, None, :]
      exp_i = np.broadcast_to(ndim * i_grid + c_grid, (n, n, ndim))
      exp_j = np.broadcast_to(ndim * j_grid + c_grid, (n, n, ndim))
      j_first = np.array_equal(idx[0], exp_j) and np.array_equal(idx[1], exp_i)
      i_first = np.array_equal(idx[0], exp_i) and np.array_equal(idx[1], exp_j)
      if j_first or i_first:
        j_i = ee_arg.jacobian.data[1 if j_first else 0]
        j_j = ee_arg.jacobian.data[0 if j_first else 1]
        v = ee_arg.x
        v_lapl = ee_arg.laplacian
        u = jnp.sum(v * v, axis=-1)
        vals, d1, d2 = _rbf_vals_and_derivs(u)
        off_diag = 1.0 - jnp.eye(n, dtype=v.dtype)
        vals = vals * off_diag[..., None]
        d1 = d1 * off_diag[..., None]
        d2 = d2 * off_diag[..., None]

        du_lapl = 2.0 * jnp.sum(j_i * j_i + j_j * j_j + v * v_lapl, axis=-1)
        du_sq = 4.0 * jnp.sum((v * v) * (j_i * j_i + j_j * j_j), axis=-1)
        lapl = d1 * du_lapl[..., None] + d2 * du_sq[..., None]

        jac_i = 2.0 * jnp.einsum('ijc,ijm->cijm', v * j_i, d1)
        jac_j = 2.0 * jnp.einsum('ijc,ijm->cijm', v * j_j, d1)
        jac_data = jnp.concatenate([jac_i, jac_j], axis=0)

        diag = (np.arange(n)[:, None] == np.arange(n)[None, :])[None, :, :]
        c_ax = np.arange(ndim)[:, None, None]
        oi = np.where(diag, -1, ndim * np.arange(n)[None, :, None] + c_ax)
        oj = np.where(diag, -1, ndim * np.arange(n)[None, None, :] + c_ax)
        out_x0_idx = np.broadcast_to(
            np.concatenate([oi, oj], axis=0)[..., None].astype(np.int32),
            jac_data.shape,
        )
        return folx_api.FwdLaplArray(
            vals, folx_api.FwdJacobian(jac_data, out_x0_idx), lapl
        )

  return folx.forward_laplacian(
      _pair_rbf_impl,
      disable_jit=True,
      sparsity_threshold=sparsity_threshold,
  )(ee_arg)


folx.register_function(
    _nodusformer_pair_rbf_features.__name__,
    _pair_rbf_forward_laplacian,
)


def _attention_with_bias(
    q: jnp.ndarray, k: jnp.ndarray, v: jnp.ndarray, b: jnp.ndarray
) -> jnp.ndarray:
  """Multi-head softmax(q k^T + b) v, with b of shape (..., n, n, heads)."""
  logits = jnp.einsum('...ihd,...jhd->...hij', q, k) + jnp.moveaxis(b, -1, -3)
  weights = jax.nn.softmax(logits, axis=-1)
  return jnp.einsum('...hij,...jhd->...ihd', weights, v)


@jax.jit
def _nodusformer_attention_bias(
    q: jnp.ndarray, k: jnp.ndarray, v: jnp.ndarray, b: jnp.ndarray
) -> jnp.ndarray:
  """_attention_with_bias under a jit with a unique name for folx dispatch."""
  return _attention_with_bias(q, k, v, b)


class _PairOperand(NamedTuple):
  """Pairwise logit bias operand in (h, i, j) layout."""
  x: jnp.ndarray
  g_i: Optional[jnp.ndarray]  # (ndim, h, i, j) at e == i for kind=='pair'
  g_j: Optional[jnp.ndarray]  # (ndim, h, i, j) at e == j for kind=='pair'
  jac: Optional[jnp.ndarray]  # (n_inputs, h, i, j) for kind=='dense'
  lapl: Optional[jnp.ndarray]
  kind: str  # 'const', 'pair', or 'dense'


def _as_pair_operand(b, n: int, ndim: int, n_inputs: int) -> _PairOperand:
  """Converts a (n, n, heads) folx bias argument into _PairOperand."""
  if not isinstance(b, folx_api.FwdLaplArray):
    return _PairOperand(jnp.moveaxis(b, -1, 0), None, None, None, None, 'const')
  b_x = jnp.moveaxis(b.x, -1, 0)
  b_lapl = jnp.moveaxis(b.laplacian, -1, 0)
  jac = b.jacobian
  if jac.x0_idx is not None:
    try:
      idx = np.asarray(jac.x0_idx)
    except jax.errors.TracerArrayConversionError:
      idx = None
    if idx is not None and idx.ndim == 4 and idx.shape[0] == 2 * ndim:
      diag = (np.arange(n)[:, None] == np.arange(n)[None, :])[None, :, :]
      c_ax = np.arange(ndim)[:, None, None]
      exp_i = np.where(diag, -1, ndim * np.arange(n)[None, :, None] + c_ax)
      exp_j = np.where(diag, -1, ndim * np.arange(n)[None, None, :] + c_ax)
      expected = np.concatenate([exp_i, exp_j], axis=0)[..., None]
      if ndim * n == n_inputs and np.array_equal(
          idx, np.broadcast_to(expected, idx.shape)
      ):
        g_i = jnp.moveaxis(jac.data[:ndim], -1, 1)
        g_j = jnp.moveaxis(jac.data[ndim:], -1, 1)
        return _PairOperand(b_x, g_i, g_j, None, b_lapl, 'pair')
  dense = jac.dense_array
  if dense.shape[0] < n_inputs:
    dense = jnp.pad(
        dense,
        [(0, n_inputs - dense.shape[0])] + [(0, 0)] * (dense.ndim - 1),
    )
  dense = jnp.moveaxis(dense, -1, 1)
  return _PairOperand(b_x, None, None, dense, b_lapl, 'dense')


def _sparse_qk_bias_attention_forward_laplacian(
    q: _Operand, k: _Operand, v: _Operand, b: _PairOperand, n: int
) -> folx_api.FwdLaplArray:
  """O(H N^2 d) Forward Laplacian when q, k are electron-sparse and b is pair."""
  ndim = q.jac.shape[0]
  num_heads, v_dim = v.x.shape[1], v.x.shape[2]
  idx = jnp.arange(n)
  z = jnp.einsum('ihm,jhm->hij', q.x, k.x) + b.x
  s = jax.nn.softmax(z, axis=-1)
  o = jnp.einsum('hij,jhd->ihd', s, v.x)

  dqk = jnp.einsum('cihm,jhm->chij', q.jac, k.x)  # e == i
  qdk = jnp.einsum('ihm,cjhm->chij', q.x, k.jac)  # e == j
  lz = (
      jnp.einsum('ihm,jhm->hij', q.lapl, k.x)
      + jnp.einsum('ihm,jhm->hij', q.x, k.lapl)
  )
  lz = lz.at[:, idx, idx].add(2.0 * jnp.einsum('cihm,cihm->hi', q.jac, k.jac))
  if b.kind == 'pair':
    dqk = dqk + b.g_i
    qdk = qdk + b.g_j
    lz = lz + b.lapl

  dqk_c = dqk - jnp.sum(s * dqk, axis=-1, keepdims=True)
  s_qdk = s * qdk

  s_qdk_sq = jnp.sum(qdk ** 2, axis=0)
  d_quad = (
      (1.0 - 2.0 * s) * s_qdk_sq
      + jnp.sum((s ** 2) * s_qdk_sq, axis=-1, keepdims=True)
      + jnp.sum(dqk_c ** 2, axis=0)
  )
  qdk_ii = qdk[:, :, idx, idx]
  s_ii = s[:, idx, idx]
  d_quad = d_quad + 2.0 * jnp.einsum(
      'chij,chi->hij', dqk_c, -s_ii[None] * qdk_ii
  )
  d_quad = d_quad.at[:, idx, idx].add(
      2.0 * jnp.sum(dqk_c[:, :, idx, idx] * qdk_ii, axis=0)
  )

  inner = lz + d_quad
  ls = s * (inner - jnp.sum(s * inner, axis=-1, keepdims=True))
  do_q_diag = jnp.einsum('chij,jhd->cihd', s * dqk_c, v.x)
  do_k = (
      jnp.einsum('chie,ehd->ecihd', s_qdk, v.x)
      - jnp.einsum('chie,ihd->ecihd', s_qdk, o)
  )

  if v.kind == 'const':
    do = (
        do_k.at[idx, :, idx, :, :]
        .add(jnp.moveaxis(do_q_diag, 0, 1))
        .reshape(n * ndim, n, num_heads, v_dim)
    )
    lo = jnp.einsum('hij,jhd->ihd', ls, v.x)
    return folx_api.FwdLaplArray(o, folx_api.FwdJacobian.from_dense(do), lo)

  if v.kind == 'electron':
    do_kv = do_k + jnp.einsum('hie,cehd->ecihd', s, v.jac)
    do = (
        do_kv.at[idx, :, idx, :, :]
        .add(jnp.moveaxis(do_q_diag, 0, 1))
        .reshape(n * ndim, n, num_heads, v_dim)
    )
    c_diag = (1.0 - s) * qdk
    c_diag = c_diag.at[:, :, idx, idx].add(dqk_c[:, :, idx, idx])
    lo = (
        jnp.einsum('hij,jhd->ihd', ls, v.x)
        + jnp.einsum('hij,jhd->ihd', s, v.lapl)
        + 2.0 * jnp.einsum('chij,cjhd->ihd', s * c_diag, v.jac)
    )
    return folx_api.FwdLaplArray(o, folx_api.FwdJacobian.from_dense(do), lo)

  v_jac = v.jac.reshape(n, ndim, n, num_heads, v_dim)
  s_dv = jnp.einsum('hij,ecjhd->ecihd', s, v_jac)
  do = (
      (s_dv + do_k)
      .at[idx, :, idx, :, :]
      .add(jnp.moveaxis(do_q_diag, 0, 1))
      .reshape(n * ndim, n, num_heads, v_dim)
  )
  v_jac_i = v_jac[idx, :, :, :, :]
  v_jac_e = v_jac[idx, :, idx, :, :]
  cross_q = jnp.einsum('chij,icjhd->ihd', s * dqk_c, v_jac_i)
  cross_k = (
      jnp.einsum('chie,echd->ihd', s_qdk, v_jac_e)
      - jnp.einsum('chie,ecihd->ihd', s_qdk, s_dv)
  )
  lo = (
      jnp.einsum('hij,jhd->ihd', ls, v.x)
      + jnp.einsum('hij,jhd->ihd', s, v.lapl)
      + 2.0 * (cross_q + cross_k)
  )
  return folx_api.FwdLaplArray(o, folx_api.FwdJacobian.from_dense(do), lo)


def _factored_dense_q_bias_attention_forward_laplacian(
    q: _Operand, k: _Operand, v: _Operand, b: _PairOperand, n: int
) -> folx_api.FwdLaplArray:
  """O(H N^2 (d_qk^2 + d_qk d_v)) factored rule for dense q, electron k/v, pair b.

  Never materializes any (3N, H, N, N) tensor while capturing all exact
  first- and second-order cross terms between q, k, v, and pairwise bias b.
  """
  ndim = k.jac.shape[0]
  num_heads, qk_dim = q.x.shape[1], q.x.shape[2]
  v_dim = v.x.shape[2]
  idx = jnp.arange(n)

  z = jnp.einsum('ihm,jhm->hij', q.x, k.x) + b.x
  s = jax.nn.softmax(z, axis=-1)
  o = jnp.einsum('hij,jhd->ihd', s, v.x)

  q_jac = q.jac.reshape(n, ndim, n, num_heads, qk_dim)
  k_bar = jnp.einsum('hij,jhm->ihm', s, k.x)
  kv = jnp.einsum('jhm,jhd->jhmd', k.x, v.x)
  m_cov = (
      jnp.einsum('hij,jhmd->ihmd', s, kv)
      - jnp.einsum('ihm,ihd->ihmd', k_bar, o)
  )

  b_j_term = jnp.einsum('ihm,cjhm->chij', q.x, k.jac)
  if b.kind == 'pair':
    b_j_term = b_j_term + b.g_j
    a_c = b.g_i - jnp.sum(s * b.g_i, axis=-1, keepdims=True)
  else:
    a_c = None
  s_small = s * b_j_term

  do_q = jnp.einsum('cihm,ihmd->cihd', q.jac, m_cov)
  do_kv = (
      jnp.einsum('chie,ehd->ecihd', s_small, v.x)
      - jnp.einsum('chie,ihd->ecihd', s_small, o)
      + jnp.einsum('hie,cehd->ecihd', s, v.jac)
  )
  if a_c is not None:
    do_b_diag = jnp.einsum('chij,jhd->cihd', s * a_c, v.x)
    do_kv = do_kv.at[idx, :, idx, :, :].add(jnp.moveaxis(do_b_diag, 0, 1))
  do = do_q + do_kv.reshape(n * ndim, n, num_heads, v_dim)

  g_cov = jnp.einsum('cihm,cihn->ihmn', q.jac, q.jac)
  k2 = jnp.einsum('jhm,jhn->jhmn', k.x, k.x)
  u_bar = jnp.einsum('chie,ecihm->ihm', s_small, q_jac)
  c_coeff = (
      q.lapl
      - 2.0 * jnp.einsum('ihmn,ihn->ihm', g_cov, k_bar)
      - 2.0 * u_bar
  )
  lo_linear_k = jnp.einsum('ihm,ihmd->ihd', c_coeff, m_cov)

  c_q_diag = (
      jnp.einsum('jcihm,jhm->chij', q_jac, k.x)
      - jnp.einsum('jcihm,ihm->chij', q_jac, k_bar)
  )
  b_j_sq = jnp.sum(b_j_term ** 2, axis=0)
  inner_rem = (
      jnp.einsum('ihm,jhm->hij', q.x, k.lapl)
      + 2.0 * jnp.einsum('jcihm,cjhm->hij', q_jac, k.jac)
      + jnp.einsum('ihmn,jhmn->hij', g_cov, k2)
      + 2.0 * jnp.sum(b_j_term * c_q_diag, axis=0)
      + (1.0 - 2.0 * s) * b_j_sq
  )
  if a_c is not None:
    q_jac_i = q_jac[idx, :, idx, :, :]  # (i, c, h, m)
    c_q_i = (
        jnp.einsum('ichm,jhm->chij', q_jac_i, k.x)
        - jnp.einsum('ichm,ihm->chi', q_jac_i, k_bar)[..., None]
    )
    b_j_ii = b_j_term[:, :, idx, idx]
    s_ii = s[:, idx, idx]
    inner_rem = (
        inner_rem
        + b.lapl
        + jnp.sum(a_c ** 2, axis=0)
        + 2.0 * jnp.sum(a_c * c_q_i, axis=0)
        + 2.0 * jnp.einsum('chij,chi->hij', a_c, -s_ii[None] * b_j_ii)
    )
    inner_rem = inner_rem.at[:, idx, idx].add(
        2.0 * jnp.sum(a_c[:, :, idx, idx] * b_j_ii, axis=0)
    )
  ls_rem = s * (inner_rem - jnp.sum(s * inner_rem, axis=-1, keepdims=True))

  c_diag = c_q_diag + (1.0 - s) * b_j_term
  if a_c is not None:
    c_diag = c_diag.at[:, :, idx, idx].add(a_c[:, :, idx, idx])
  lo = (
      lo_linear_k
      + jnp.einsum('hij,jhd->ihd', ls_rem, v.x)
      + jnp.einsum('hij,jhd->ihd', s, v.lapl)
      + 2.0 * jnp.einsum('chij,cjhd->ihd', s * c_diag, v.jac)
  )
  return folx_api.FwdLaplArray(o, folx_api.FwdJacobian.from_dense(do), lo)


def _logits_jac_lapl_with_bias(
    q: _Operand, k: _Operand, b: _PairOperand, n: int, ndim: int
):
  """Jacobian (n_inputs, h, i, j) and Laplacian (h, i, j) of q.k + b."""
  dz, lz = _logits_jac_lapl(q, k, n)
  if b.kind == 'const':
    return dz, lz
  lz = lz + b.lapl
  if b.kind == 'dense':
    return dz + b.jac, lz
  num_heads = b.x.shape[0]
  idx = jnp.arange(n)
  if q.kind == 'const' and k.kind == 'const':
    dz_r = jnp.zeros((n, ndim, num_heads, n, n), dtype=b.g_i.dtype)
  else:
    dz_r = dz.reshape(n, ndim, num_heads, n, n)
  dz_r = dz_r.at[idx, :, :, idx, :].add(jnp.moveaxis(b.g_i, 2, 0))
  dz_r = dz_r.at[idx, :, :, :, idx].add(jnp.moveaxis(b.g_j, 3, 0))
  return dz_r.reshape(n * ndim, num_heads, n, n), lz


def _attention_bias_forward_laplacian(args, kwargs, sparsity_threshold):
  """Analytic Forward Laplacian for _nodusformer_attention_bias(q, k, v, b)."""
  del kwargs
  if any(a.ndim != 3 for a in args):
    return folx.forward_laplacian(
        _attention_with_bias,
        disable_jit=True,
        sparsity_threshold=sparsity_threshold,
    )(*args)
  n, num_heads, qk_dim = args[0].shape
  v_dim = args[2].shape[-1]
  n_inputs = _infer_n_inputs(args)
  if n_inputs == 0:
    xs = [a.x if isinstance(a, folx_api.FwdLaplArray) else a for a in args]
    return _attention_with_bias(*xs)
  ndim = n_inputs // n if (n > 0 and n_inputs % n == 0) else 3

  q = _as_operand(args[0], n_inputs)
  k = _as_operand(args[1], n_inputs)
  v = _as_operand(args[2], n_inputs)
  b = _as_pair_operand(args[3], n, ndim, n_inputs)

  if (
      q.kind == 'electron'
      and k.kind == 'electron'
      and b.kind in ('const', 'pair')
  ):
    return _sparse_qk_bias_attention_forward_laplacian(q, k, v, b, n)

  if q.kind == 'electron':
    q = _as_operand(
        folx_api.FwdLaplArray(
            args[0].x, args[0].jacobian.as_dense, args[0].laplacian
        ),
        n_inputs,
    )

  if (
      q.kind == 'dense'
      and k.kind == 'electron'
      and v.kind == 'electron'
      and b.kind in ('const', 'pair')
      and n >= 2 * qk_dim
  ):
    return _factored_dense_q_bias_attention_forward_laplacian(q, k, v, b, n)

  z = jnp.einsum('ihd,jhd->hij', q.x, k.x) + b.x
  dz, lz = _logits_jac_lapl_with_bias(q, k, b, n, ndim)
  s = jax.nn.softmax(z, axis=-1)
  o = jnp.einsum('hij,jhd->ihd', s, v.x)

  if q.kind == 'const' and k.kind == 'const' and b.kind == 'const':
    s_op = _Operand(s, None, None, 'const')
    do, lo = _weighted_sum_jac_lapl(s_op, v, n)
    return folx_api.FwdLaplArray(o, folx_api.FwdJacobian.from_dense(do), lo)

  centred = dz - jnp.sum(s * dz, axis=-1, keepdims=True)
  inner = lz + jnp.sum(centred ** 2, axis=0)
  ls = s * (inner - jnp.sum(s * inner, axis=-1, keepdims=True))
  sv = jnp.einsum('hij,jhd->hijd', s, v.x)

  if v.kind == 'const':
    do = jnp.einsum('chij,hijd->cihd', centred, sv)
    lo = jnp.einsum('hij,jhd->ihd', ls, v.x)
    return folx_api.FwdLaplArray(o, folx_api.FwdJacobian.from_dense(do), lo)

  if v.kind == 'electron':
    v_ndim = v.jac.shape[0]
    outer = jnp.einsum('hij,cjhd->jcihd', s, v.jac).reshape(
        n * v_ndim, n, num_heads, v_dim
    )
    do = jnp.einsum('chij,hijd->cihd', centred, sv) + outer
    c_diag = jnp.diagonal(
        centred.reshape(n, v_ndim, num_heads, n, n), axis1=0, axis2=4
    )
    lo = (
        jnp.einsum('hij,jhd->ihd', ls, v.x)
        + jnp.einsum('hij,jhd->ihd', s, v.lapl)
        + 2.0 * jnp.einsum('chij,cjhd->ihd', s * c_diag, v.jac)
    )
    return folx_api.FwdLaplArray(o, folx_api.FwdJacobian.from_dense(do), lo)

  # v.kind == 'dense': fuse s outside the c-contraction to avoid allocating ds.
  do = (
      jnp.einsum('chij,hijd->cihd', centred, sv)
      + jnp.einsum('hij,cjhd->cihd', s, v.jac)
  )
  cv = jnp.einsum('chij,cjhd->hijd', centred, v.jac)
  lo = (
      jnp.einsum('hij,jhd->ihd', ls, v.x)
      + jnp.einsum('hij,jhd->ihd', s, v.lapl)
      + 2.0 * jnp.einsum('hij,hijd->ihd', s, cv)
  )
  return folx_api.FwdLaplArray(o, folx_api.FwdJacobian.from_dense(do), lo)


folx.register_function(
    _nodusformer_attention_bias.__name__,
    _attention_bias_forward_laplacian,
)


# =============================================================================

# 2. Analytic Forward-Laplacian Rules for NodusFormer (RMSNorm, Jastrow, Det)

# =============================================================================

def _extract_row_sparse_idx(x: folx_api.FwdLaplArray, n_inputs: int):
  """Detects if a 2D (n, D) FwdLaplArray has row-wise 1e sparsity (any offset).

  Returns (row_idx, ndim) where row_idx has shape (ndim, n) with entries in
  [0, n_inputs) and each column d shares the exact same x0_idx, or None.
  """
  if not isinstance(x, folx_api.FwdLaplArray) or x.ndim != 2:
    return None
  x0_idx = x.jacobian.x0_idx
  if x0_idx is None:
    return None
  try:
    idx = np.asarray(x0_idx)
  except jax.errors.TracerArrayConversionError:
    return None
  if idx.ndim != 3:
    return None
  ndim, n, _ = idx.shape
  if ndim == 0 or ndim >= n_inputs:
    return None
  if not bool(np.all(idx == idx[:, :, :1])):
    return None
  row_idx = idx[:, :, 0]  # (ndim, n)
  if bool(np.any(row_idx < 0)) or bool(np.any(row_idx >= n_inputs)):
    return None
  if ndim > 1:
    s_idx = np.sort(row_idx, axis=0)
    if bool(np.any(s_idx[:-1] == s_idx[1:])):
      return None
  return row_idx.astype(np.int32), ndim


def _extract_k_n_row_sparse(arr, n_inputs: int):
  """Checks if (K, N, M) FwdLaplArray is 1e row-sparse along axis=1."""
  if not isinstance(arr, folx_api.FwdLaplArray) or arr.ndim != 3:
    return None
  x0_idx = arr.jacobian.x0_idx
  if x0_idx is None:
    return None
  try:
    idx = np.asarray(x0_idx)
  except jax.errors.TracerArrayConversionError:
    return None
  if idx.ndim != 4:
    return None
  ndim, _k, n, _m = idx.shape
  if ndim * n != n_inputs:
    return None
  expected = (
      ndim * np.arange(n)[None, None, :, None]
      + np.arange(ndim)[:, None, None, None]
  )
  if np.array_equal(idx, np.broadcast_to(expected, idx.shape)):
    return ndim
  return None


# --- Rule 1: Analytic RMSNorm along axis=-1 ---


def _rms_norm_impl(x: jnp.ndarray) -> jnp.ndarray:
  ms = jnp.mean(x * x, axis=-1, keepdims=True)
  return x * jax.lax.rsqrt(ms + jnp.asarray(1e-5, dtype=x.dtype))


@jax.jit
def _nodusformer_rms_norm_unit(x: jnp.ndarray) -> jnp.ndarray:
  """Unit RMSNorm along axis=-1 with analytic folx Forward Laplacian."""
  return _rms_norm_impl(x)


def _rms_norm_forward_laplacian(args, kwargs, sparsity_threshold):
  del kwargs
  (x_arg,) = args
  if not isinstance(x_arg, folx_api.FwdLaplArray):
    return _rms_norm_impl(x_arg)

  x0_idx = x_arg.jacobian.x0_idx
  if x0_idx is not None:
    try:
      idx = np.asarray(x0_idx)
    except jax.errors.TracerArrayConversionError:
      idx = None
    if idx is None or not bool(np.all(idx == idx[..., :1])):
      return folx.forward_laplacian(
          _rms_norm_impl,
          disable_jit=True,
          sparsity_threshold=sparsity_threshold,
      )(x_arg)
    if idx.shape[0] > 1:
      s_idx = np.sort(idx[..., 0], axis=0)
      if bool(np.any((s_idx[:-1] == s_idx[1:]) & (s_idx[:-1] >= 0))):
        return folx.forward_laplacian(
            _rms_norm_impl,
            disable_jit=True,
            sparsity_threshold=sparsity_threshold,
        )(x_arg)

  x = x_arg.x
  g = x_arg.jacobian.data  # (K, ..., D)
  l = x_arg.laplacian      # (..., D)

  ms = jnp.mean(x * x, axis=-1, keepdims=True)
  s = jax.lax.rsqrt(ms + jnp.asarray(1e-5, dtype=x.dtype))
  y = x * s

  alpha = jnp.mean(y[None] * g, axis=-1, keepdims=True)
  dy = s[None] * (g - y[None] * alpha)

  beta = jnp.mean(y * l, axis=-1, keepdims=True)
  g_msq = jnp.mean(g * g, axis=-1, keepdims=True)
  sum_quad = jnp.sum(3.0 * (alpha * alpha) - g_msq, axis=0)
  if x.ndim == 2:
    sum_alpha_g = jnp.einsum('ki,kid->id', alpha[..., 0], g)
  else:
    sum_alpha_g = jnp.sum(alpha * g, axis=0)
  ly = s * (l - y * beta) + (s * s) * (y * sum_quad - 2.0 * sum_alpha_g)
  return folx_api.FwdLaplArray(y, folx_api.FwdJacobian(dy, x0_idx), ly)


folx.register_function(
    _nodusformer_rms_norm_unit.__name__, _rms_norm_forward_laplacian
)


def _init_rms_norm(dim: int) -> networks.ParamTree:
  return {'scale': jnp.ones((dim,))}


def _apply_rms_norm(
    norm_params: networks.ParamTree, x: jnp.ndarray
) -> jnp.ndarray:
  # Keep `scale` multiply outside @jax.jit so KFAC registers ScaleAndShift.
  return norm_params['scale'] * _nodusformer_rms_norm_unit(x)  # pyrefly: ignore[bad-index]


# --- Rule 2: General 2D Dense * Row-Sparse Multiply (orbital * envelope) ---


@jax.jit
def _nodusformer_dense_row_sparse_mul(
    x: jnp.ndarray, e: jnp.ndarray
) -> jnp.ndarray:
  """x * e avoiding dense materialization of row-sparse envelope `e`."""
  return x * e


def _dense_row_sparse_mul_fl(args, kwargs, sparsity_threshold):
  del kwargs
  if (
      len(args) != 2
      or any(a.ndim != 2 for a in args)
      or args[0].shape != args[1].shape
  ):
    return folx.forward_laplacian(
        lambda x, e: x * e,
        disable_jit=True,
        sparsity_threshold=sparsity_threshold,
    )(*args)
  n_inputs = _infer_n_inputs(args)
  if n_inputs == 0:
    ax = args[0].x if isinstance(args[0], folx_api.FwdLaplArray) else args[0]
    bx = args[1].x if isinstance(args[1], folx_api.FwdLaplArray) else args[1]
    return ax * bx

  a, b = args
  if not isinstance(a, folx_api.FwdLaplArray) or not isinstance(
      b, folx_api.FwdLaplArray
  ):
    return folx.forward_laplacian(
        lambda x, e: x * e,
        disable_jit=True,
        sparsity_threshold=sparsity_threshold,
    )(*args)

  ra = _extract_row_sparse_idx(a, n_inputs)
  rb = _extract_row_sparse_idx(b, n_inputs)
  if ra is not None and rb is not None and np.array_equal(ra[0], rb[0]):
    y = a.x * b.x
    dy = a.jacobian.data * b.x[None] + a.x[None] * b.jacobian.data
    ly = (
        a.laplacian * b.x
        + a.x * b.laplacian
        + 2.0 * jnp.sum(a.jacobian.data * b.jacobian.data, axis=0)
    )
    return folx_api.FwdLaplArray(
        y, folx_api.FwdJacobian(dy, a.jacobian.x0_idx), ly
    )
  if rb is not None and ra is None:
    d_arr, s_arr, (row_idx, _ndim) = a, b, rb
  elif ra is not None and rb is None:
    d_arr, s_arr, (row_idx, _ndim) = b, a, ra
  else:
    return folx.forward_laplacian(
        lambda x, e: x * e,
        disable_jit=True,
        sparsity_threshold=sparsity_threshold,
    )(*args)

  d_jac = d_arr.jacobian.dense_array
  if d_jac.shape[0] < n_inputs:
    d_jac = jnp.pad(d_jac, [(0, n_inputs - d_jac.shape[0]), (0, 0), (0, 0)])
  n = d_arr.x.shape[0]
  i_grid = jnp.arange(n)[None, :]
  r_idx = jnp.asarray(row_idx)
  y = d_arr.x * s_arr.x
  dy = d_jac * s_arr.x[None]
  dy = dy.at[r_idx, i_grid, :].add(d_arr.x[None] * s_arr.jacobian.data)
  d_jac_diag = d_jac[r_idx, i_grid, :]
  ly = (
      d_arr.laplacian * s_arr.x
      + d_arr.x * s_arr.laplacian
      + 2.0 * jnp.sum(d_jac_diag * s_arr.jacobian.data, axis=0)
  )
  return folx_api.FwdLaplArray(y, folx_api.FwdJacobian.from_dense(dy), ly)


folx.register_function(
    _nodusformer_dense_row_sparse_mul.__name__,
    _dense_row_sparse_mul_fl,
)


# --- Rule 3: O(N^2) Smooth 1e-Context Pairwise Features ---


def _pair_context_impl(
    ee: jnp.ndarray, u: jnp.ndarray, par_mask: jnp.ndarray
) -> jnp.ndarray:
  """Builds symmetric C^infinity off-diagonal pair features (N, N, 2K + 2d_u)."""
  n = ee.shape[0]
  u_sq = jnp.sum(ee * ee, axis=-1)
  rbf_vals, _, _ = _rbf_vals_and_derivs(u_sq)
  off_diag = (1.0 - jnp.eye(n, dtype=ee.dtype))[..., None]
  rbf = rbf_vals * off_diag
  pm = par_mask.astype(ee.dtype)
  am = 1.0 - pm
  u_sum = 0.5 * (u[:, None, :] + u[None, :, :]) * off_diag
  u_diff = u[:, None, :] - u[None, :, :]
  u_diff_sq = 0.5 * (u_diff * u_diff) * off_diag
  return jnp.concatenate([rbf * pm, rbf * am, u_sum, u_diff_sq], axis=-1)


@jax.jit
def _nodusformer_pair_context_features(
    ee: jnp.ndarray, u: jnp.ndarray, par_mask: jnp.ndarray
) -> jnp.ndarray:
  """Symmetric C^infinity pair features (ee RBF + 1e context u) for folx."""
  return _pair_context_impl(ee, u, par_mask)


def _pair_context_forward_laplacian(args, kwargs, sparsity_threshold):
  del kwargs
  ee_arg, u_arg, par_mask_arg = args
  par_mask = (
      par_mask_arg.x
      if isinstance(par_mask_arg, folx_api.FwdLaplArray)
      else par_mask_arg
  )
  if not isinstance(ee_arg, folx_api.FwdLaplArray) and not isinstance(
      u_arg, folx_api.FwdLaplArray
  ):
    return _pair_context_impl(ee_arg, u_arg, par_mask)

  if ee_arg.ndim == 3 and sparsity_threshold < 2 * ee_arg.shape[-1]:
    ndim_w = ee_arg.shape[-1]
    logging.warning(
        'folx sparsity_threshold=%s < 2 * ndim=%d in '
        '_pair_context_forward_laplacian: pair-sparse Forward-Laplacian paths '
        'and r_ee require sparsity_threshold >= 2 * ndim (%d in %dD, 6 in 3D) '
        'or operations will silently densify / fall back to dense.',
        sparsity_threshold,
        2 * ndim_w,
        2 * ndim_w,
        ndim_w,
    )

  if (
      isinstance(ee_arg, folx_api.FwdLaplArray)
      and isinstance(u_arg, folx_api.FwdLaplArray)
      and ee_arg.ndim == 3
      and u_arg.ndim == 2
      and ee_arg.shape[0] == ee_arg.shape[1] == u_arg.shape[0]
      and ee_arg.jacobian.x0_idx is not None
      and u_arg.jacobian.x0_idx is not None
  ):
    n, _, ndim = ee_arg.shape
    d_u = u_arg.shape[1]
    try:
      e_idx = np.asarray(ee_arg.jacobian.x0_idx)
      u_idx = np.asarray(u_arg.jacobian.x0_idx)
    except jax.errors.TracerArrayConversionError:
      e_idx, u_idx = None, None
    if (
        e_idx is not None
        and u_idx is not None
        and e_idx.shape == (2, n, n, ndim)
        and u_idx.shape == (ndim, n, d_u)
    ):
      i_g = np.arange(n)[:, None, None]
      j_g = np.arange(n)[None, :, None]
      c_g = np.arange(ndim)[None, None, :]
      exp_i = np.broadcast_to(ndim * i_g + c_g, (n, n, ndim))
      exp_j = np.broadcast_to(ndim * j_g + c_g, (n, n, ndim))
      j_first = np.array_equal(e_idx[0], exp_j) and np.array_equal(
          e_idx[1], exp_i
      )
      i_first = np.array_equal(e_idx[0], exp_i) and np.array_equal(
          e_idx[1], exp_j
      )
      exp_u = np.broadcast_to(
          ndim * np.arange(n)[None, :, None] + np.arange(ndim)[:, None, None],
          (ndim, n, d_u),
      )
      if (j_first or i_first) and np.array_equal(u_idx, exp_u):
        j_i = ee_arg.jacobian.data[1 if j_first else 0]
        j_j = ee_arg.jacobian.data[0 if j_first else 1]
        v = ee_arg.x
        v_lapl = ee_arg.laplacian
        dtype = v.dtype
        off_diag = 1.0 - jnp.eye(n, dtype=dtype)
        off_d3 = off_diag[..., None]
        off_d4 = off_diag[None, :, :, None]

        # 1) RBF branch (parallel & antiparallel)
        u_sq = jnp.sum(v * v, axis=-1)
        vals, d1, d2 = _rbf_vals_and_derivs(u_sq)
        vals = vals * off_d3
        d1 = d1 * off_d3
        d2 = d2 * off_d3
        du_lapl = 2.0 * jnp.sum(j_i * j_i + j_j * j_j + v * v_lapl, axis=-1)
        du_sq = 4.0 * jnp.sum((v * v) * (j_i * j_i + j_j * j_j), axis=-1)
        rbf_lapl = d1 * du_lapl[..., None] + d2 * du_sq[..., None]
        rbf_ji = 2.0 * jnp.einsum('ijc,ijm->cijm', v * j_i, d1)
        rbf_jj = 2.0 * jnp.einsum('ijc,ijm->cijm', v * j_j, d1)

        pm = par_mask.astype(dtype)
        am = 1.0 - pm
        pm4 = pm[None]
        am4 = am[None]

        # 2) Context sum s_ij = 0.5 * (u_i + u_j) * off_diag
        ux = u_arg.x
        uj = u_arg.jacobian.data
        ul = u_arg.laplacian
        s_val = 0.5 * (ux[:, None, :] + ux[None, :, :]) * off_d3
        s_ji = (0.5 * uj[:, :, None, :]) * off_d4
        s_jj = (0.5 * uj[:, None, :, :]) * off_d4
        s_lapl = 0.5 * (ul[:, None, :] + ul[None, :, :]) * off_d3

        # 3) Context squared diff q_ij = 0.5 * (u_i - u_j)^2 * off_diag
        diff = ux[:, None, :] - ux[None, :, :]
        q_val = 0.5 * (diff * diff) * off_d3
        q_ji = (diff[None] * uj[:, :, None, :]) * off_d4
        q_jj = (-diff[None] * uj[:, None, :, :]) * off_d4
        uj_sq = jnp.sum(uj * uj, axis=0)
        q_lapl = (
            diff * (ul[:, None, :] - ul[None, :, :])
            + uj_sq[:, None, :]
            + uj_sq[None, :, :]
        ) * off_d3

        out_x = jnp.concatenate([vals * pm, vals * am, s_val, q_val], axis=-1)
        out_ji = jnp.concatenate(
            [rbf_ji * pm4, rbf_ji * am4, s_ji, q_ji], axis=-1
        )
        out_jj = jnp.concatenate(
            [rbf_jj * pm4, rbf_jj * am4, s_jj, q_jj], axis=-1
        )
        out_jac = jnp.concatenate([out_ji, out_jj], axis=0)  # (2*ndim, n, n, D)
        out_lapl = jnp.concatenate(
            [rbf_lapl * pm, rbf_lapl * am, s_lapl, q_lapl], axis=-1
        )

        diag = (np.arange(n)[:, None] == np.arange(n)[None, :])[None, :, :]
        c_ax = np.arange(ndim)[:, None, None]
        oi = np.where(diag, -1, ndim * np.arange(n)[None, :, None] + c_ax)
        oj = np.where(diag, -1, ndim * np.arange(n)[None, None, :] + c_ax)
        out_x0_idx = np.broadcast_to(
            np.concatenate([oi, oj], axis=0)[..., None].astype(np.int32),
            out_jac.shape,
        )
        return folx_api.FwdLaplArray(
            out_x, folx_api.FwdJacobian(out_jac, out_x0_idx), out_lapl
        )

  return folx.forward_laplacian(
      _pair_context_impl,
      disable_jit=True,
      sparsity_threshold=sparsity_threshold,
  )(ee_arg, u_arg, par_mask_arg)


folx.register_function(
    _nodusformer_pair_context_features.__name__,
    _pair_context_forward_laplacian,
)


# --- Rule 4: Short-Range-Damped Bounded O(N^2) Pair Sum ---


def _damped_tanh_pair_sum_impl(
    z: jnp.ndarray,
    ee: jnp.ndarray,
    scale: jnp.ndarray,
    r0: jnp.ndarray,
) -> jnp.ndarray:
  """0.5 * sum_{i != j} (scale / (1 + r_ij^2 / r0^2)) * tanh(z[i, j])."""
  n = z.shape[0]
  dtype = z.dtype
  off_diag = 1.0 - jnp.eye(n, dtype=dtype)
  u_sq = jnp.sum(ee * ee, axis=-1)
  r0_c = jnp.asarray(r0, dtype=dtype)
  alpha = jnp.asarray(1.0, dtype=dtype) / (r0_c * r0_c)
  s_val = jnp.asarray(scale, dtype=dtype)
  g = s_val / (1.0 + alpha * u_sq)
  return jnp.asarray(0.5, dtype=dtype) * jnp.sum(g * jnp.tanh(z) * off_diag)


@jax.jit
def _nodusformer_damped_tanh_pair_sum(
    z: jnp.ndarray,
    ee: jnp.ndarray,
    scale: jnp.ndarray,
    r0: jnp.ndarray,
) -> jnp.ndarray:
  """Bounded short-range-damped pair sum with exact O(N^2) sparse folx rule."""
  return _damped_tanh_pair_sum_impl(z, ee, scale, r0)


def _damped_tanh_pair_sum_fl(args, kwargs, sparsity_threshold):
  del kwargs
  z_arg, ee_arg, scale_arg, r0_arg = args
  if (
      not isinstance(z_arg, folx_api.FwdLaplArray)
      and not isinstance(ee_arg, folx_api.FwdLaplArray)
      and not isinstance(scale_arg, folx_api.FwdLaplArray)
      and not isinstance(r0_arg, folx_api.FwdLaplArray)
  ):
    return _damped_tanh_pair_sum_impl(z_arg, ee_arg, scale_arg, r0_arg)

  if ee_arg.ndim == 3 and sparsity_threshold < 2 * ee_arg.shape[-1]:
    ndim_w = ee_arg.shape[-1]
    logging.warning(
        'folx sparsity_threshold=%s < 2 * ndim=%d in '
        '_damped_tanh_pair_sum_fl: pair-sparse Forward-Laplacian paths and '
        'r_ee require sparsity_threshold >= 2 * ndim (%d in %dD, 6 in 3D) or '
        'operations will silently densify / fall back to dense.',
        sparsity_threshold,
        2 * ndim_w,
        2 * ndim_w,
        ndim_w,
    )

  if (
      isinstance(z_arg, folx_api.FwdLaplArray)
      and isinstance(ee_arg, folx_api.FwdLaplArray)
      and not isinstance(scale_arg, folx_api.FwdLaplArray)
      and not isinstance(r0_arg, folx_api.FwdLaplArray)
      and z_arg.ndim == 2
      and ee_arg.ndim == 3
      and z_arg.shape[0] == z_arg.shape[1] == ee_arg.shape[0] == ee_arg.shape[1]
      and z_arg.jacobian.x0_idx is not None
      and ee_arg.jacobian.x0_idx is not None
  ):
    n, _, ndim = ee_arg.shape
    try:
      z_idx = np.asarray(z_arg.jacobian.x0_idx)
      e_idx = np.asarray(ee_arg.jacobian.x0_idx)
    except jax.errors.TracerArrayConversionError:
      z_idx, e_idx = None, None
    if (
        z_idx is not None
        and e_idx is not None
        and z_idx.shape == (2 * ndim, n, n)
        and e_idx.shape == (2, n, n, ndim)
    ):
      diag = (np.arange(n)[:, None] == np.arange(n)[None, :])[None, :, :]
      c_ax = np.arange(ndim)[:, None, None]
      exp_zi = np.where(diag, -1, ndim * np.arange(n)[None, :, None] + c_ax)
      exp_zj = np.where(diag, -1, ndim * np.arange(n)[None, None, :] + c_ax)
      z_ok = np.array_equal(z_idx, np.concatenate([exp_zi, exp_zj], axis=0))

      i_g = np.arange(n)[:, None, None]
      j_g = np.arange(n)[None, :, None]
      c_g = np.arange(ndim)[None, None, :]
      exp_ei = np.broadcast_to(ndim * i_g + c_g, (n, n, ndim))
      exp_ej = np.broadcast_to(ndim * j_g + c_g, (n, n, ndim))
      j_first = np.array_equal(e_idx[0], exp_ej) and np.array_equal(
          e_idx[1], exp_ei
      )
      i_first = np.array_equal(e_idx[0], exp_ei) and np.array_equal(
          e_idx[1], exp_ej
      )

      if z_ok and (j_first or i_first):
        j_i = ee_arg.jacobian.data[1 if j_first else 0]
        j_j = ee_arg.jacobian.data[0 if j_first else 1]
        v = ee_arg.x
        v_lapl = ee_arg.laplacian
        dtype = z_arg.x.dtype
        off_diag = 1.0 - jnp.eye(n, dtype=dtype)
        half = jnp.asarray(0.5, dtype=dtype)

        # Short-range C^infinity envelope g(u) = scale / (1 + alpha * u)
        u_sq = jnp.sum(v * v, axis=-1)
        r0_c = jnp.asarray(r0_arg, dtype=dtype)
        alpha = jnp.asarray(1.0, dtype=dtype) / (r0_c * r0_c)
        s_val = jnp.asarray(scale_arg, dtype=dtype)
        q = 1.0 / (1.0 + alpha * u_sq)
        g = s_val * q
        g1 = -s_val * alpha * (q * q)
        g2 = 2.0 * s_val * (alpha * alpha) * (q * q * q)
        du_lapl = 2.0 * jnp.sum(j_i * j_i + j_j * j_j + v * v_lapl, axis=-1)
        du_sq = 4.0 * jnp.sum((v * v) * (j_i * j_i + j_j * j_j), axis=-1)
        g_lapl = g1 * du_lapl + g2 * du_sq
        g_ji = 2.0 * jnp.moveaxis(v * j_i, -1, 0) * g1[None]
        g_jj = 2.0 * jnp.moveaxis(v * j_j, -1, 0) * g1[None]

        # Bounded tanh(z) readout
        t = jnp.tanh(z_arg.x)
        t1 = 1.0 - t * t
        t2 = -2.0 * t * t1
        z_ji = z_arg.jacobian.data[:ndim]
        z_jj = z_arg.jacobian.data[ndim:]
        t_ji = t1[None] * z_ji
        t_jj = t1[None] * z_jj
        z_grad_sq = jnp.sum(z_ji * z_ji + z_jj * z_jj, axis=0)
        t_lapl = t1 * z_arg.laplacian + t2 * z_grad_sq

        # Exact product rule for p = g * t, summed over off-diagonal i != j
        p_val = g * t
        p_ji = (g_ji * t[None] + g[None] * t_ji) * off_diag[None]
        p_jj = (g_jj * t[None] + g[None] * t_jj) * off_diag[None]
        p_lapl = (
            g_lapl * t
            + g * t_lapl
            + 2.0 * jnp.sum(g_ji * t_ji + g_jj * t_jj, axis=0)
        )
        val = half * jnp.sum(p_val * off_diag)
        lapl = half * jnp.sum(p_lapl * off_diag)
        g_ec = half * (jnp.sum(p_ji, axis=2) + jnp.sum(p_jj, axis=1))
        jac = jnp.moveaxis(g_ec, 0, 1).reshape(n * ndim)
        return folx_api.FwdLaplArray(
            val, folx_api.FwdJacobian.from_dense(jac), lapl
        )

  return folx.forward_laplacian(
      _damped_tanh_pair_sum_impl,
      disable_jit=True,
      sparsity_threshold=sparsity_threshold,
  )(z_arg, ee_arg, scale_arg, r0_arg)


folx.register_function(
    _nodusformer_damped_tanh_pair_sum.__name__,
    _damped_tanh_pair_sum_fl,
)


# --- Rule 5: TRUE O(N^3) Low-Rank slogdet for A = A_1e(g) + P(a) @ V_const ---


def _lowrank_slogdet_impl(
    a_1e: jnp.ndarray, p: jnp.ndarray, v: jnp.ndarray
) -> Tuple[jnp.ndarray, jnp.ndarray]:
  mat = a_1e + jnp.einsum('kir,krj->kij', p, v)
  return network_blocks.slogdet(mat)


@jax.jit
def _nodusformer_slogdet(
    a_1e: jnp.ndarray, p_dense: jnp.ndarray, v_const: jnp.ndarray
) -> Tuple[jnp.ndarray, jnp.ndarray]:
  """slogdet(A_1e + P @ V) with O(K N^3 + 3 K N^2 R^2) folx rule."""
  return _lowrank_slogdet_impl(a_1e, p_dense, v_const)


def _lowrank_slogdet_fl(args, kwargs, sparsity_threshold):
  del kwargs
  a_arg, p_arg, v_arg = args
  n_inputs = _infer_n_inputs(args)
  if n_inputs == 0:
    return _lowrank_slogdet_impl(a_arg, p_arg, v_arg)

  v_is_const = not isinstance(v_arg, folx_api.FwdLaplArray)
  a_ndim = _extract_k_n_row_sparse(a_arg, n_inputs)
  if (
      v_is_const
      and a_ndim is not None
      and isinstance(p_arg, folx_api.FwdLaplArray)
      and a_arg.shape[-1] > 1
      and not jnp.iscomplexobj(a_arg.x)
      and not jnp.iscomplexobj(p_arg.x)
      and not jnp.iscomplexobj(v_arg)
  ):
    k_det, n, _ = a_arg.shape
    r_rank = p_arg.shape[-1]
    ndim = a_ndim

    a0 = a_arg.x              # (K, N, N)
    g = a_arg.jacobian.data   # (ndim, K, N, N)
    l0 = a_arg.laplacian      # (K, N, N)
    p0 = p_arg.x              # (K, N, R)
    dp_raw = p_arg.jacobian.dense_array
    if dp_raw.shape[0] < n_inputs:
      dp_raw = jnp.pad(
          dp_raw, [(0, n_inputs - dp_raw.shape[0]), (0, 0), (0, 0), (0, 0)]
      )
    dp = dp_raw.reshape(n, ndim, k_det, n, r_rank)  # (e, c, K, i, R)
    lp = p_arg.laplacian      # (K, N, R)

    mat = a0 + jnp.einsum('kir,krj->kij', p0, v_arg)
    lu, piv = jax.scipy.linalg.lu_factor(mat)
    diag = jnp.diagonal(lu, axis1=-2, axis2=-1)
    is_singular = jnp.any(
        (diag == jnp.asarray(0.0, dtype=mat.dtype)) | ~jnp.isfinite(diag),
        axis=-1,
    )
    iota = jnp.arange(n, dtype=piv.dtype)[None, :]
    parity = (
        jnp.count_nonzero(piv != iota, axis=-1)
        + jnp.count_nonzero(diag < 0, axis=-1)
    )
    sign = jnp.where(
        is_singular,
        jnp.asarray(0.0, dtype=mat.dtype),
        jnp.asarray(1 - 2 * (parity % 2), dtype=mat.dtype),
    )
    safe_diag = jnp.where(is_singular[..., None], jnp.ones_like(diag), diag)
    logdet = jnp.where(
        is_singular,
        jnp.asarray(-jnp.inf, dtype=mat.dtype),
        jnp.sum(jnp.log(jnp.abs(safe_diag)), axis=-1),
    )
    eye = jnp.broadcast_to(jnp.eye(n, dtype=mat.dtype), mat.shape)
    m_inv = jax.scipy.linalg.lu_solve((lu, piv), eye)  # (K, N, N)
    # A singular determinant has zero weight in the determinant mixture.  Mask
    # its inverse before forming derivatives so LU's undefined/partial inverse
    # cannot propagate NaNs through the Forward-Laplacian rule.
    m_inv = jnp.where(is_singular[:, None, None], jnp.zeros_like(m_inv), m_inv)
    b_mat = jnp.einsum('krj,kji->kri', v_arg, m_inv)  # V @ A^{-1}, (K, R, N)

    # First derivative: d log|det A| / d r_{e,c}
    t1 = jnp.einsum('kje,ckej->eck', m_inv, g)        # (N, ndim, K)
    t2 = jnp.einsum('kri,eckir->eck', b_mat, dp)      # (N, ndim, K)
    d_logdet = (t1 + t2).reshape(n * ndim, k_det)

    # Quadratic trace term: sum_{e,c} Tr((A^{-1} dA)^2)
    q11 = jnp.sum(t1 * t1, axis=(0, 1))
    c_mat = jnp.einsum('kri,eckis->eckrs', b_mat, dp)  # (N, ndim, K, R, R)
    q22 = jnp.einsum('eckrs,ecksr->k', c_mat, c_mat)
    # Cross term: 2 * sum_{e,c} (g_{e,c}^T A^{-1} dP_{e,c}) (V A^{-1}_{:,e})
    h_mat = jnp.einsum('ckej,kji->ecki', g, m_inv)     # O(3 K N^3)
    hp = jnp.einsum('ecki,eckir->eckr', h_mat, dp)     # O(3 K N^2 R)
    q12 = 2.0 * jnp.einsum('eckr,kre->k', hp, b_mat)

    # Laplacian term: Tr(A^{-1} lapl(A)) - Q2
    tr_m_lapl = (
        jnp.einsum('kji,kij->k', m_inv, l0)
        + jnp.einsum('kri,kir->k', b_mat, lp)
    )
    l_logdet = tr_m_lapl - (q11 + q22 + q12)
    return (
        sign,
        folx_api.FwdLaplArray(
            logdet, folx_api.FwdJacobian.from_dense(d_logdet), l_logdet
        ),
    )

  return folx.forward_laplacian(
      _lowrank_slogdet_impl,
      disable_jit=True,
      sparsity_threshold=sparsity_threshold,
  )(*args)


folx.register_function(
    _nodusformer_slogdet.__name__, _lowrank_slogdet_fl
)


# =============================================================================
# 2. Options & Modular Building Blocks
# =============================================================================


@attr.s(auto_attribs=True, kw_only=True)
class NodusFormerOptions(networks.BaseNetworkOptions):
  """Options for the O(N^3) low-rank backflow determinant NodusFormer.

  Attributes:
    num_layers: Number of fast 1e-sparse loop steps (>= 1).
    embed_dim: Width of the one-electron (sparse-Jacobian) stream.
    num_heads: Number of attention heads.
    heads_dim: Value dimension per head; many-body stream width is
      ``num_heads * heads_dim`` (default 4 * 64 = 256).
    qk_dim: Query/key dimension per head (default 64).
    mlp_hidden_dims: Hidden dimensions of each 1e-sparse MLP step.
    dense_steps: Tuple of layer indices (in ``1 .. num_layers - 1``) at which
      pair-biased attention + fused nonlinear MLP run. Defaults to
      ``(1, 2, 3)`` for ``num_layers = 4``.
    use_layer_norm: If true, apply analytic RMSNorm on the 1e and many-body
      streams.
    lowrank_rank: Rank R of the many-body backflow factor ``P^(k) @ V^(k)``.
    use_neural_pair_jastrow: If true, add the short-range-damped
      (``1 / (1 + r_ij^2 / r0^2)``), bounded O(N^2) neural pair Jastrow
      post-determinant.
    pair_jastrow_ctx_dim: Per-electron 1e context width fed into the pair MLP.
    pair_jastrow_hidden_dim: Hidden width of the pair Jastrow MLP.
    pair_jastrow_scale: Bounded per-pair amplitude ``s`` (default 0.2).
    pair_jastrow_r0: Smooth short-range damping radius ``r0`` in Bohr (3.5).
    tf32: If true, use TF32-precision matmuls where appropriate.
  """

  num_layers: int = 4
  embed_dim: int = 256
  num_heads: int = 4
  heads_dim: int = 64
  qk_dim: int = 64
  mlp_hidden_dims: Tuple[int, ...] = (256,)
  dense_steps: Tuple[int, ...] = (1, 2, 3)
  use_layer_norm: bool = True
  lowrank_rank: int = 32
  use_neural_pair_jastrow: bool = True
  pair_jastrow_ctx_dim: int = 16
  pair_jastrow_hidden_dim: int = 48
  pair_jastrow_scale: float = 0.2
  pair_jastrow_r0: float = 3.5
  attn_mode: str = 'dense_v'
  use_attn_out_proj: bool = False
  use_det_weights: bool = False
  envelope_sigma_min: float = 0.0
  tf32: bool = False


_ENVELOPE_SIGMA_SOFTPLUS_BETA = 10.0


def _transform_envelope_params(env_params, sigma_min: float):
  """Smooth positive floor on isotropic/bottleneck envelope sigma."""
  if sigma_min <= 0.0 or 'sigma' not in env_params:
    return env_params
  sigma = env_params['sigma']
  if sigma.ndim != 2:
    return env_params
  beta = _ENVELOPE_SIGMA_SOFTPLUS_BETA
  x = beta * (sigma - sigma_min)
  sigma_eff = sigma_min + jax.nn.softplus(x) / beta
  return {**env_params, 'sigma': sigma_eff}


def _make_pair_feats(ee: jnp.ndarray, spins: jnp.ndarray, dtype) -> jnp.ndarray:
  rbf = _nodusformer_pair_rbf_features(ee)
  same_spin = (spins[:, None] * spins[None, :]) > 0
  par_mask = same_spin.astype(dtype)[..., None]
  anti_mask = (~same_spin).astype(dtype)[..., None]
  return jnp.concatenate([rbf * par_mask, rbf * anti_mask], axis=-1)


def _make_1e_mlp_step(mlp_params, g, prec):
  x = g
  for p in mlp_params:
    x = jnp.tanh(jnp.dot(x, p['w'], precision=prec) + p['b'])
  return x


def _make_bounded_neural_pair_jastrow(
    embed_dim: int,
    ctx_dim: int = 16,
    hidden_dim: int = 48,
    scale: float = 0.2,
    r0: float = 3.5,
    tf32: bool = False,
):
  """Short-range-damped, bounded O(N^2) neural pair Jastrow.

  Uses ``1 / (1 + r_ij^2 / r0^2)`` damping with a strict per-configuration
  magnitude bound of ``0.5 * s * N * (N - 1)`` (at uniform 3D density the
  weighted neighbor sum grows as ``O(N^(1/3))`` per electron / ``O(N^(4/3))``
  total).
  """
  prec = jax.lax.DotAlgorithmPreset.TF32_TF32_F32 if tf32 else None
  pair_in_dim = 2 * _NUM_RBF_PER_SPIN + 2 * ctx_dim

  def dot(x, w):
    return jnp.dot(x, w, precision=prec)

  def init(key: chex.PRNGKey) -> networks.ParamTree:
    k_u, k_w1, k_w2 = jax.random.split(key, 3)
    return {
        'w_u': network_blocks.init_linear_layer(
            k_u, embed_dim, ctx_dim, include_bias=False
        )['w'],
        'w1': network_blocks.init_linear_layer(
            k_w1, pair_in_dim, hidden_dim, include_bias=False
        )['w'],
        'b1': jnp.zeros((hidden_dim,)),
        'w2': 0.05 * network_blocks.init_linear_layer(
            k_w2, hidden_dim, 1, include_bias=False
        )['w'],
    }

  def apply(
      params: networks.ParamTree,
      g: jnp.ndarray,
      ee: jnp.ndarray,
      spins: jnp.ndarray,
  ) -> jnp.ndarray:
    u = dot(g, params['w_u'])  # (N, ctx_dim), strictly 1e-sparse
    same_spin = ((spins[:, None] * spins[None, :]) > 0)[..., None]
    pair_ctx = _nodusformer_pair_context_features(ee, u, same_spin)
    h = jnp.tanh(dot(pair_ctx, params['w1']) + params['b1'])
    z = dot(h, params['w2'])[..., 0]
    return _nodusformer_damped_tanh_pair_sum(
        z,
        ee,
        jnp.asarray(scale, dtype=z.dtype),
        jnp.asarray(r0, dtype=z.dtype),
    )

  return init, apply


def _logsumexp_from_slogdet(
    sign: jnp.ndarray,
    logdet: jnp.ndarray,
    states: int = 0,
    det_log_weights: Optional[jnp.ndarray] = None,
) -> Tuple[jnp.ndarray, jnp.ndarray]:
  """Combines per-determinant (sign, logdet) in log space."""

  def _combine(s_arr, ld_arr, w_arr=None):
    if w_arr is not None:
      ld_arr = ld_arr + (w_arr - jnp.mean(w_arr))
    valid = jnp.isfinite(ld_arr) & jnp.isfinite(s_arr) & (s_arr != 0.0)
    safe_ld = jnp.where(valid, ld_arr, jnp.asarray(0.0, dtype=ld_arr.dtype))
    max_ld = jnp.max(jnp.where(valid, safe_ld, -jnp.inf))
    finite_max = jnp.isfinite(max_ld)
    safe_max = jnp.where(finite_max, max_ld, jnp.asarray(0.0, dtype=ld_arr.dtype))
    scaled = jnp.where(valid & finite_max, safe_ld - safe_max, -jnp.inf)
    safe_s = jnp.where(valid, s_arr, jnp.asarray(0.0, dtype=s_arr.dtype))
    res = jnp.sum(safe_s * jnp.exp(scaled))
    finite_res = jnp.isfinite(res) & (res != 0.0)
    sign = jnp.where(finite_res, jnp.sign(res), jnp.asarray(0.0, dtype=res.dtype))
    # Double-where guard before abs/log so res == 0 (all-singular or exact nodal
    # cancellation) does not emit NaNs in jax.grad or folx Forward-Laplacian.
    safe_res = jnp.where(finite_res, res, jnp.asarray(1.0, dtype=res.dtype))
    logabs = jnp.where(
        finite_res,
        jnp.log(jnp.abs(safe_res)) + safe_max,
        jnp.asarray(-jnp.inf, dtype=ld_arr.dtype),
    )
    return sign, logabs

  if states:
    s_r = sign.reshape(states, -1)
    ld_r = logdet.reshape(states, -1)
    if det_log_weights is not None:
      w_r = det_log_weights.reshape(states, -1)
      return jax.vmap(_combine, in_axes=(0, 0, 0))(s_r, ld_r, w_r)
    return jax.vmap(lambda s_i, ld_i: _combine(s_i, ld_i), in_axes=0)(s_r, ld_r)
  return _combine(sign, logdet, det_log_weights)


def make_nodusformer_layers(
    nspins: Tuple[int, ...],
    natoms: int,
    options: NodusFormerOptions,
) -> Tuple[networks.InitLayersFn, networks.ApplyLayersFn]:
  """Creates the lean fast-1e / slow-many-body Loop Transformer layers."""
  del nspins, natoms
  fast_steps = options.num_layers
  dense_steps = tuple(
      dict.fromkeys(s for s in options.dense_steps if 0 < s < fast_steps)
  )
  embed_dim = options.embed_dim
  num_heads = options.num_heads
  heads_dim = options.heads_dim
  qk_dim = options.qk_dim
  many_body_dim = num_heads * heads_dim
  pair_feat_dim = 2 * _NUM_RBF_PER_SPIN
  attn_mode = options.attn_mode.lower()
  if attn_mode not in ('dense_q', 'dense_v', 'hybrid'):
    raise ValueError(
        f"attn_mode must be 'dense_q', 'dense_v', or 'hybrid', got {options.attn_mode!r}."
    )
  n_dense = len(dense_steps)

  def _is_dense_v(d_idx: int) -> bool:
    return attn_mode == 'dense_v' or (
        attn_mode == 'hybrid' and (n_dense == 1 or d_idx + 1 < n_dense)
    )

  prec = jax.lax.DotAlgorithmPreset.TF32_TF32_F32 if options.tf32 else None
  mlp_init, _ = psiformer.make_mlp()

  def dot(x, w):
    return jnp.dot(x, w, precision=prec)

  def init(key: chex.PRNGKey):
    params = {}
    feature_dims, params['input'] = options.feature_layer.init()
    key, emb_k = jax.random.split(key)
    params['embed'] = network_blocks.init_linear_layer(
        emb_k, feature_dims[0] + 1, embed_dim, include_bias=False
    )['w']

    mlp_list, inj_list, norm_g_list = [], [], []
    init_dtype = jnp.ones(()).dtype
    for t in range(fast_steps):
      key, mk = jax.random.split(key)
      mlp_list.append(mlp_init(mk, options.mlp_hidden_dims, embed_dim))
      if t > 0:
        # Explicit non-weak dtype so JAX does not insert convert_element_type
        # before broadcast_in_dim (which breaks KFAC ScaleAndShiftDiagonal).
        inj_list.append(jnp.full((embed_dim,), 0.1, dtype=init_dtype))
      if options.use_layer_norm:
        norm_g_list.append(_init_rms_norm(embed_dim))
    params['mlp'] = mlp_list
    if inj_list:
      params['g0_scale'] = inj_list
    if options.use_layer_norm:
      params['norm_g'] = norm_g_list

    # L0 sparse-qk attention (q from 1e stream g only).
    key, q0_k, k0_k, v0_k, p0_k = jax.random.split(key, 5)
    attn_l0 = {
        'q_w': network_blocks.init_linear_layer(
            q0_k, embed_dim, num_heads * qk_dim, include_bias=False
        )['w'],
        'k_w': network_blocks.init_linear_layer(
            k0_k, embed_dim, num_heads * qk_dim, include_bias=False
        )['w'],
        'v_w': network_blocks.init_linear_layer(
            v0_k, embed_dim, many_body_dim, include_bias=False
        )['w'],
        'pair_w': 0.1 * network_blocks.init_linear_layer(
            p0_k, pair_feat_dim, num_heads, include_bias=False
        )['w'],
    }
    if options.use_attn_out_proj:
      key, o0_k = jax.random.split(key)
      attn_l0['o_w'] = network_blocks.init_linear_layer(
          o0_k, many_body_dim, many_body_dim, include_bias=False
      )['w']
    params['attn_l0'] = attn_l0
    if options.use_layer_norm:
      params['norm_a0'] = _init_rms_norm(many_body_dim)

    # Slow dense attention + fused nonlinear MLP updates.
    dense_attn, dense_mlp, dense_norm_a = [], [], []
    sc = 1.0 / np.sqrt(2.0)
    for d_idx, _ in enumerate(dense_steps):
      key, q_k, qa_k, k_k, v_k, pw_k, ga_k, aa_k = jax.random.split(key, 8)
      if _is_dense_v(d_idx):
        da_p = {
            'q_w': network_blocks.init_linear_layer(
                q_k, embed_dim, num_heads * qk_dim, include_bias=False
            )['w'],
            'k_w': network_blocks.init_linear_layer(
                k_k, embed_dim, num_heads * qk_dim, include_bias=False
            )['w'],
            'v_w': sc * network_blocks.init_linear_layer(
                v_k, embed_dim, many_body_dim, include_bias=False
            )['w'],
            'v_w_a': sc * network_blocks.init_linear_layer(
                qa_k, many_body_dim, many_body_dim, include_bias=False
            )['w'],
            'pair_w': 0.1 * network_blocks.init_linear_layer(
                pw_k, pair_feat_dim, num_heads, include_bias=False
            )['w'],
        }
      else:
        da_p = {
            'q_w': network_blocks.init_linear_layer(
                q_k, embed_dim, num_heads * qk_dim, include_bias=False
            )['w'],
            'q_w_a': network_blocks.init_linear_layer(
                qa_k, many_body_dim, num_heads * qk_dim, include_bias=False
            )['w'],
            'k_w': network_blocks.init_linear_layer(
                k_k, embed_dim, num_heads * qk_dim, include_bias=False
            )['w'],
            'v_w': network_blocks.init_linear_layer(
                v_k, embed_dim, many_body_dim, include_bias=False
            )['w'],
            'pair_w': 0.1 * network_blocks.init_linear_layer(
                pw_k, pair_feat_dim, num_heads, include_bias=False
            )['w'],
        }
      if options.use_attn_out_proj:
        key, od_k = jax.random.split(key)
        da_p['o_w'] = network_blocks.init_linear_layer(
            od_k, many_body_dim, many_body_dim, include_bias=False
        )['w']
      dense_attn.append(da_p)
      dense_mlp.append({
          'w_ga': sc * network_blocks.init_linear_layer(
              ga_k, embed_dim, many_body_dim, include_bias=False
          )['w'],
          'b_a': jnp.zeros((many_body_dim,)),
          'w_aa': sc * network_blocks.init_linear_layer(
              aa_k, many_body_dim, many_body_dim, include_bias=False
          )['w'],
      })
      if options.use_layer_norm:
        dense_norm_a.append(_init_rms_norm(many_body_dim))

    if dense_attn:
      params['dense_attn'] = dense_attn
      params['dense_mlp'] = dense_mlp
      if options.use_layer_norm:
        params['dense_norm_a'] = dense_norm_a
    return (embed_dim, many_body_dim), params

  def apply(params, *, ae, r_ae, ee, r_ee, spins, charges):
    del charges
    ae_f, _ = options.feature_layer.apply(
        ae=ae, r_ae=r_ae, ee=ee, r_ee=r_ee, **params['input']
    )
    ae_f = jnp.concatenate((ae_f, spins[..., None]), axis=-1)
    g0 = dot(ae_f, params['embed'])
    g = g0
    n = g.shape[0]
    pair_feats = _make_pair_feats(ee, spins, g.dtype)
    split_h = lambda x: x.reshape(n, num_heads, -1)

    a = None
    d_idx = 0
    for t in range(fast_steps):
      g_upd = _make_1e_mlp_step(params['mlp'][t], g, prec)
      g = g + g_upd if t == 0 else g + g_upd + params['g0_scale'][t - 1] * g0
      if options.use_layer_norm:
        g = _apply_rms_norm(params['norm_g'][t], g)

      if t == 0:
        lp0 = params['attn_l0']
        q0 = dot(g, lp0['q_w']) / np.sqrt(qk_dim)
        k0 = dot(g, lp0['k_w'])
        v0 = dot(g, lp0['v_w'])
        b0 = dot(pair_feats, lp0['pair_w'])
        a = _nodusformer_attention_bias(
            split_h(q0), split_h(k0), split_h(v0), b0
        ).reshape(n, many_body_dim)
        if options.use_attn_out_proj:
          a = dot(a, lp0['o_w'])
        if options.use_layer_norm:
          a = _apply_rms_norm(params['norm_a0'], a)
      elif t in dense_steps:
        lp = params['dense_attn'][d_idx]
        if _is_dense_v(d_idx):
          q = dot(g, lp['q_w']) / np.sqrt(qk_dim)
          k = dot(g, lp['k_w'])
          v = _nodusformer_sparse_dense_add(
              dot(g, lp['v_w']), dot(a, lp['v_w_a'])
          )
        else:
          q = _nodusformer_sparse_dense_add(
              dot(g, lp['q_w']), dot(a, lp['q_w_a'])
          ) / np.sqrt(qk_dim)
          k = dot(g, lp['k_w'])
          v = dot(g, lp['v_w'])
        bias = dot(pair_feats, lp['pair_w'])
        attn_out = _nodusformer_attention_bias(
            split_h(q), split_h(k), split_h(v), bias
        ).reshape(n, many_body_dim)
        if options.use_attn_out_proj:
          attn_out = dot(attn_out, lp['o_w'])
        a = a + attn_out
        ap = params['dense_mlp'][d_idx]
        h_g = dot(g, ap['w_ga']) + ap['b_a']
        h_a = dot(a, ap['w_aa'])
        a = a + jnp.tanh(
            _nodusformer_sparse_dense_add(h_g, h_a)
        )
        if options.use_layer_norm:
          a = _apply_rms_norm(params['dense_norm_a'][d_idx], a)
        d_idx += 1
    return g, a

  return init, apply  # pyrefly: ignore[bad-return]


# =============================================================================
# 3. Public Network Factory
# =============================================================================


def make_fermi_net(
    nspins: Tuple[int, ...],
    charges: jnp.ndarray,
    *,
    ndim: int = 3,
    lattice: jnp.ndarray | None = None,
    determinants: int = 16,
    states: int = 0,
    envelope: Optional[envelopes.Envelope] = None,
    feature_layer: Optional[networks.FeatureLayer] = None,
    jastrow: Union[str, jastrows.JastrowType] = jastrows.JastrowType.SIMPLE_EE,
    complex_output: bool = False,
    bias_orbitals: bool = False,
    rescale_inputs: bool = True,
    # NodusFormer-specific kwargs below.
    num_layers: int = 4,
    embed_dim: int = 256,
    num_heads: int = 4,
    heads_dim: int = 64,
    qk_dim: int = 64,
    mlp_hidden_dims: Tuple[int, ...] = (256,),
    dense_steps: Optional[Tuple[int, ...]] = None,
    use_layer_norm: bool = True,
    lowrank_rank: int = 32,
    use_neural_pair_jastrow: bool = True,
    pair_jastrow_ctx_dim: int = 16,
    pair_jastrow_hidden_dim: int = 48,
    pair_jastrow_scale: float = 0.2,
    pair_jastrow_r0: float = 3.5,
    attn_mode: str = 'dense_v',
    use_attn_out_proj: bool = False,
    use_det_weights: bool = False,
    envelope_sigma_min: float = 0.0,
    tf32: bool = False,
) -> networks.Network:
  """Constructs the O(N^3) low-rank backflow determinant NodusFormer.

  Args:
    nspins: Tuple of spin-up and spin-down electron counts.
    charges: (natom,) array of nuclear charges.
    ndim: Spatial dimension (default 3).
    lattice: Optional PBC supercell lattice matrix (not yet supported; raises
      NotImplementedError when not None).
    determinants: Number of full determinants K (default 16).
    states: Number of excited states (0 for ground state).
    envelope: Orbital decay envelope (must have apply_type ==
      EnvelopeType.PRE_DETERMINANT; defaults to isotropic envelope).
    feature_layer: Input feature layer (defaults to FermiNet features).
    jastrow: Post-determinant analytic Jastrow ('default'/'simple_ee'/'none').
    complex_output: Complex output is not yet supported (raises
      NotImplementedError).
    bias_orbitals: Include bias on the 1e orbital projection.
    rescale_inputs: Rescale electron-nuclear inputs as log(|r|).
    num_layers: Number of fast 1e-sparse loop steps (default 4).
    embed_dim: Width of the 1e-sparse stream (default 256).
    num_heads: Number of attention heads (default 4).
    heads_dim: Per-head value dimension; many-body width is
      ``num_heads * heads_dim`` (default 64 -> d_a=256).
    qk_dim: Per-head query/key dimension (default 64).
    mlp_hidden_dims: Hidden layer widths of each 1e MLP step.
    dense_steps: Indices in ``1 .. num_layers - 1`` where pair-biased attention
      and fused MLP updates occur. If None, defaults to
      ``tuple(range(1, num_layers))`` (``(1, 2, 3)`` for ``num_layers = 4``).
      Out-of-range explicit indices raise ValueError.
    use_layer_norm: Apply analytic RMSNorm to 1e and many-body streams.
    lowrank_rank: Rank R of the dense backflow orbital factor ``P @ V``.
    use_neural_pair_jastrow: Include the short-range-damped, bounded O(N^2)
      neural pair Jastrow post-determinant.
    pair_jastrow_ctx_dim: Per-electron 1e context width in the pair Jastrow.
    pair_jastrow_hidden_dim: Hidden width of the pair Jastrow MLP.
    pair_jastrow_scale: Bounded per-pair amplitude ``s`` (default 0.2).
    pair_jastrow_r0: Smooth short-range damping radius ``r0`` in Bohr (3.5).
    tf32: Use TF32 matmul precision where appropriate.

  Returns:
    ``networks.Network`` with ``init``, ``apply``, ``orbitals``, and ``options``.
  """
  if complex_output:
    raise NotImplementedError(
        'nodusformer does not yet support complex_output=True.'
    )
  if lattice is not None:
    raise NotImplementedError(
        'nodusformer does not yet support periodic boundary '
        'conditions (lattice is not None): its pairwise RBF features and '
        'neural pair Jastrow currently use non-periodic Euclidean ee.'
    )
  if num_layers < 1:
    raise ValueError(f'num_layers must be >= 1, got {num_layers}.')
  if embed_dim < 1 or num_heads < 1 or heads_dim < 1 or qk_dim < 1:
    raise ValueError(
        'embed_dim, num_heads, heads_dim, and qk_dim must all be >= 1; '
        f'got embed_dim={embed_dim}, num_heads={num_heads}, '
        f'heads_dim={heads_dim}, qk_dim={qk_dim}.'
    )
  invalid_mlp_dims = [width for width in mlp_hidden_dims if width < 1]
  if invalid_mlp_dims:
    raise ValueError(
        'mlp_hidden_dims entries must all be >= 1; '
        f'got invalid entries {invalid_mlp_dims}.'
    )
  if lowrank_rank < 1:
    raise ValueError(f'lowrank_rank must be >= 1, got {lowrank_rank}.')
  if not np.isfinite(pair_jastrow_scale):
    raise ValueError(
        f'pair_jastrow_scale must be finite, got {pair_jastrow_scale}.'
    )
  if not np.isfinite(pair_jastrow_r0) or pair_jastrow_r0 <= 0.0:
    raise ValueError(
        f'pair_jastrow_r0 must be finite and > 0, got {pair_jastrow_r0}.'
    )
  if use_neural_pair_jastrow and (
      pair_jastrow_ctx_dim < 1 or pair_jastrow_hidden_dim < 1
  ):
    raise ValueError(
        'pair_jastrow_ctx_dim and pair_jastrow_hidden_dim must both be >= 1 '
        f'when use_neural_pair_jastrow=True; got ctx_dim={pair_jastrow_ctx_dim}, '
        f'hidden_dim={pair_jastrow_hidden_dim}.'
    )
  if determinants < 1:
    raise ValueError(f'determinants must be >= 1, got {determinants}.')
  attn_mode_norm = attn_mode.lower()
  if attn_mode_norm not in ('dense_q', 'dense_v', 'hybrid'):
    raise ValueError(
        f"attn_mode must be 'dense_q', 'dense_v', or 'hybrid', got {attn_mode!r}."
    )
  if not np.isfinite(envelope_sigma_min) or envelope_sigma_min < 0.0:
    raise ValueError(
        f'envelope_sigma_min must be finite and >= 0, got {envelope_sigma_min}.'
    )

  if not envelope:
    envelope = envelopes.make_isotropic_envelope()
  if envelope.apply_type != envelopes.EnvelopeType.PRE_DETERMINANT:
    raise ValueError(
        'nodusformer only supports PRE_DETERMINANT envelopes, '
        f'got {envelope.apply_type}.'
    )
  if not feature_layer:
    feature_layer = networks.make_ferminet_features(
        charges.shape[0], nspins, ndim=ndim, rescale_inputs=rescale_inputs
    )
  if isinstance(jastrow, str):
    if jastrow.upper() == 'DEFAULT':
      jastrow = jastrows.JastrowType.SIMPLE_EE
    else:
      jastrow = jastrows.JastrowType[jastrow.upper()]

  if dense_steps is None:
    resolved_dense = tuple(range(1, num_layers))
  else:
    dense_steps_tuple = tuple(dense_steps)
    invalid_steps = [s for s in dense_steps_tuple if not (0 < s < num_layers)]
    if invalid_steps:
      raise ValueError(
          f'dense_steps entries must satisfy 0 < s < num_layers '
          f'(num_layers={num_layers}), got invalid entries {invalid_steps} '
          f'in dense_steps={dense_steps_tuple!r}.'
      )
    resolved_dense = tuple(dict.fromkeys(dense_steps_tuple))

  options = NodusFormerOptions(
      ndim=ndim,
      lattice=lattice,
      determinants=determinants,
      states=states,
      envelope=envelope,
      feature_layer=feature_layer,
      jastrow=jastrow,
      complex_output=complex_output,
      bias_orbitals=bias_orbitals,
      full_det=True,
      rescale_inputs=rescale_inputs,
      num_layers=num_layers,
      embed_dim=embed_dim,
      num_heads=num_heads,
      heads_dim=heads_dim,
      qk_dim=qk_dim,
      mlp_hidden_dims=mlp_hidden_dims,
      dense_steps=resolved_dense,
      use_layer_norm=use_layer_norm,
      lowrank_rank=lowrank_rank,
      use_neural_pair_jastrow=use_neural_pair_jastrow,
      pair_jastrow_ctx_dim=pair_jastrow_ctx_dim,
      pair_jastrow_hidden_dim=pair_jastrow_hidden_dim,
      pair_jastrow_scale=pair_jastrow_scale,
      pair_jastrow_r0=pair_jastrow_r0,
      attn_mode=attn_mode_norm,
      use_attn_out_proj=use_attn_out_proj,
      use_det_weights=use_det_weights,
      envelope_sigma_min=float(envelope_sigma_min),
      tf32=tf32,
  )

  layers_init, layers_apply = make_nodusformer_layers(
      nspins, charges.shape[0], options
  )
  nj_init, nj_apply = (
      _make_bounded_neural_pair_jastrow(
          options.embed_dim,
          ctx_dim=options.pair_jastrow_ctx_dim,
          hidden_dim=options.pair_jastrow_hidden_dim,
          scale=options.pair_jastrow_scale,
          r0=options.pair_jastrow_r0,
          tf32=options.tf32,
      )
      if options.use_neural_pair_jastrow
      else (None, None)
  )
  jastrow_init, jastrow_apply = jastrows.get_jastrow(
      options.jastrow, options.lattice, options.ndim
  )

  active_spin_channels = [spin for spin in nspins if spin > 0]
  active_spin_partitions = network_blocks.array_partitions(active_spin_channels)
  spin_partitions = network_blocks.array_partitions(nspins)
  nelec = int(sum(nspins))
  num_states = max(options.states, 1)
  k_tot = options.determinants * num_states
  r_rank = options.lowrank_rank

  def _split_spins(h):
    parts = jnp.split(h, spin_partitions, axis=0)
    return [x for x, spin in zip(parts, nspins) if spin > 0]

  def init(key: chex.PRNGKey) -> networks.ParamTree:
    params = {}
    key, l_key, nj_key = jax.random.split(key, 3)
    (g_dim, a_dim), params['layers'] = layers_init(l_key)
    nso_1e = [k_tot * nelec for _ in active_spin_channels]
    nso_lr = [k_tot * r_rank for _ in active_spin_channels]

    params['envelope_1e'] = options.envelope.init(
        natom=charges.shape[0], output_dims=nso_1e, ndim=options.ndim
    )
    params['envelope_lr'] = options.envelope.init(
        natom=charges.shape[0], output_dims=nso_lr, ndim=options.ndim
    )
    if jastrow_init is not None:
      params['jastrow'] = jastrow_init()
    if nj_init is not None:
      params['neural_jastrow'] = nj_init(nj_key)

    params['orbital_1e'] = []
    params['orbital_lr'] = []
    for _ in active_spin_channels:
      key, k1, k2 = jax.random.split(key, 3)
      params['orbital_1e'].append(
          network_blocks.init_linear_layer(
              k1, g_dim, k_tot * nelec, include_bias=options.bias_orbitals
          )
      )
      p_lr = network_blocks.init_linear_layer(
          k2, a_dim, k_tot * r_rank, include_bias=False
      )
      p_lr['w'] = 0.2 * p_lr['w']
      params['orbital_lr'].append(p_lr)

    # Constant mixing basis V of shape (k_tot, R, N); unregistered in KFAC, so
    # it falls back to kfac_jax's NaiveDiagonal (batch-summed squared-gradient
    # diagonal approximation (sum_b g_b)^2 / B, regularized by KFAC damping).
    key, v_key = jax.random.split(key)
    v_dtype = jnp.ones(()).dtype
    params['lowrank_v'] = (
        jax.random.normal(v_key, shape=(k_tot, r_rank, nelec), dtype=v_dtype)
        / np.sqrt(float(r_rank))
    )
    if options.use_det_weights:
      params['det_log_weights'] = jnp.zeros((k_tot,), dtype=v_dtype)
    return params

  def _compute_factors(params, pos, spins, atoms, charges):
    ae, ee, r_ae, r_ee = networks.construct_input_features(
        pos, atoms, ndim=options.ndim
    )
    g, a = layers_apply(
        params['layers'],
        ae=ae,
        r_ae=r_ae,
        ee=ee,
        r_ee=r_ee,
        spins=spins,
        charges=charges,
    )
    ae_ch = jnp.split(ae, active_spin_partitions, axis=0)
    rae_ch = jnp.split(r_ae, active_spin_partitions, axis=0)
    ree_ch = jnp.split(r_ee, active_spin_partitions, axis=0)

    # 1e-sparse orbital matrix A_1e: (k_tot, N, N)
    a1e_ch = []
    for i, (h, p, spin) in enumerate(
        zip(_split_spins(g), params['orbital_1e'], active_spin_channels)
    ):
      env = options.envelope.apply(
          ae=ae_ch[i],
          r_ae=rae_ch[i],
          r_ee=ree_ch[i],
          **_transform_envelope_params(
              params['envelope_1e'][i], options.envelope_sigma_min
          ),
      )
      o = network_blocks.linear_layer(h, **p) * env
      a1e_ch.append(
          jnp.transpose(jnp.reshape(o, (spin, k_tot, nelec)), (1, 0, 2))
      )
    a_1e = jnp.concatenate(a1e_ch, axis=1)

    # Dense low-rank factor P: (k_tot, N, R) via analytic sparse-envelope mul
    p_ch = []
    for i, (h, p, spin) in enumerate(
        zip(_split_spins(a), params['orbital_lr'], active_spin_channels)
    ):
      env = options.envelope.apply(
          ae=ae_ch[i],
          r_ae=rae_ch[i],
          r_ee=ree_ch[i],
          **_transform_envelope_params(
              params['envelope_lr'][i], options.envelope_sigma_min
          ),
      )
      o = _nodusformer_dense_row_sparse_mul(
          network_blocks.linear_layer(h, **p), env
      )
      p_ch.append(
          jnp.transpose(jnp.reshape(o, (spin, k_tot, r_rank)), (1, 0, 2))
      )
    p_lr = jnp.concatenate(p_ch, axis=1)

    return a_1e, p_lr, params['lowrank_v'], g, ee

  def orbitals_apply(params, pos, spins, atoms, charges):
    a_1e, p_lr, v_mat, _, _ = _compute_factors(
        params, pos, spins, atoms, charges
    )
    return [a_1e + jnp.einsum('kir,krj->kij', p_lr, v_mat)]

  def network_apply(params, pos, spins, atoms, charges):
    a_1e, p_lr, v_mat, g, ee = _compute_factors(
        params, pos, spins, atoms, charges
    )
    sign_k, logdet_k = _nodusformer_slogdet(a_1e, p_lr, v_mat)
    sign, log_out = _logsumexp_from_slogdet(
        sign_k,
        logdet_k,
        states=options.states,
        det_log_weights=params.get('det_log_weights'),
    )
    if jastrow_apply is not None:
      log_out = log_out + jastrow_apply(ee, params['jastrow'], nspins)
    if nj_apply is not None:
      log_out = log_out + nj_apply(params['neural_jastrow'], g, ee, spins)
    if 'state_scale' in params:
      log_out = log_out + params['state_scale']
    return sign, log_out

  return networks.Network(
      options=options,
      init=init,
      apply=network_apply,  # pyrefly: ignore[bad-argument-type]
      orbitals=orbitals_apply,
  )

make_nodusformer = make_fermi_net
