#!/usr/bin/env python3
"""Generate IEEE-754 float64 golden reference test cases for NodusFormer C++/CUDA parity."""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys
from typing import Any, Dict, List, Tuple

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("JAX_ENABLE_X64", "1")

REPO_ROOT = Path(__file__).resolve().parents[2]
for p in (str(REPO_ROOT / "python"), os.environ.get("FERMINET_ROOT", "")):
  if p and p not in sys.path:
    sys.path.insert(0, p)

import jax
jax.config.update("jax_enable_x64", True)

import folx
import jax.numpy as jnp
import numpy as np

from ferminet import hamiltonian
from ferminet import networks
from nodusformer.jax_reference import make_nodusformer

OUT_DIR = REPO_ROOT / "tests" / "golden" / "data"


def _path_to_str(path: Tuple[Any, ...]) -> str:
  parts: List[str] = []
  for key in path:
    if hasattr(key, "key"):
      parts.append(str(key.key))
    elif hasattr(key, "idx"):
      parts.append(str(key.idx))
    elif hasattr(key, "name"):
      parts.append(str(key.name))
    else:
      parts.append(str(key))
  return "/".join(parts)


class GoldenWriter:
  def __init__(self, case_name: str, config: Dict[str, Any]):
    self.case_name = case_name
    self.config = config
    self.chunks: List[np.ndarray] = []
    self.idx_lines: List[str] = []
    self.param_layout: List[Dict[str, Any]] = []
    self.offset = 0

  def add(self, name: str, arr: Any) -> None:
    a = np.ascontiguousarray(np.asarray(arr, dtype=np.float64))
    flat = a.reshape(-1)
    dims = " ".join(str(d) for d in a.shape)
    self.idx_lines.append(f"{name} {self.offset} {flat.size} {a.ndim}" + (f" {dims}" if dims else ""))
    self.chunks.append(flat)
    self.offset += flat.size

  def write(self, checks: Dict[str, float]) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    blob = np.concatenate(self.chunks) if self.chunks else np.zeros((0,), dtype=np.float64)
    (OUT_DIR / f"{self.case_name}.bin").write_bytes(blob.astype("<f8").tobytes())
    (OUT_DIR / f"{self.case_name}.idx").write_text("\n".join(self.idx_lines) + "\n")
    meta = {
        "case_name": self.case_name,
        "config": self.config,
        "param_layout": self.param_layout,
        "checks": checks,
    }
    (OUT_DIR / f"{self.case_name}.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"[GOLDEN] {self.case_name}: {blob.size} doubles, checks={checks}")


def build_case(
    case_name: str,
    atoms_list: List[List[float]],
    charges_list: List[float],
    nspins: Tuple[int, int],
    net_kwargs: Dict[str, Any],
    seed: int = 123,
    n_walkers: int = 3,
) -> None:
  atoms = jnp.asarray(atoms_list, dtype=jnp.float64)
  charges = jnp.asarray(charges_list, dtype=jnp.float64)
  nelec = sum(nspins)
  spins = jnp.asarray([1.0] * nspins[0] + [-1.0] * nspins[1], dtype=jnp.float64)

  net = make_nodusformer(nspins, charges, attn_mode='dense_q', **net_kwargs)
  key = jax.random.PRNGKey(seed)
  kp, kr = jax.random.split(key)
  params = net.init(kp)

  # Flatten params in strict JAX pytree order
  leaves_with_path, treedef = jax.tree_util.tree_flatten_with_path(params)
  flat_chunks = []
  layout = []
  off = 0
  for path, leaf in leaves_with_path:
    arr = np.ascontiguousarray(np.asarray(leaf, dtype=np.float64))
    layout.append({
        "name": _path_to_str(path),
        "offset": off,
        "size": int(arr.size),
        "shape": list(arr.shape),
    })
    flat_chunks.append(arr.reshape(-1))
    off += int(arr.size)
  flat_params = np.concatenate(flat_chunks)

  # Generate well-separated walker positions around nuclei
  atom_centers = np.repeat(np.asarray(atoms), (nelec // len(atoms_list)) + 1, axis=0)[:nelec]
  rng = np.random.default_rng(seed + 1000)
  R_batch = np.zeros((n_walkers, nelec * 3), dtype=np.float64)
  for w in range(n_walkers):
    R_batch[w] = (atom_centers + 0.65 * rng.standard_normal((nelec, 3))).reshape(-1)

  # Functions for single walker
  def logabs_fn(p, r):
    return net.apply(p, r, spins, atoms, charges)[1]

  def grad_r_fn(p, r):
    return jax.grad(logabs_fn, argnums=1)(p, r)

  def lap_r_fn(p, r):
    h = jax.hessian(logabs_fn, argnums=1)(p, r)
    return jnp.trace(h)

  e_folx_fn = hamiltonian.local_energy(
      net.apply, charges, nspins, use_scan=False, laplacian_method="folx"
  )
  e_def_fn = hamiltonian.local_energy(
      net.apply, charges, nspins, use_scan=False, laplacian_method="default"
  )

  # Evaluate across walkers
  signs = np.zeros((n_walkers,), dtype=np.float64)
  logabs = np.zeros((n_walkers,), dtype=np.float64)
  grad_r = np.zeros((n_walkers, nelec * 3), dtype=np.float64)
  lap_r = np.zeros((n_walkers,), dtype=np.float64)
  e_local = np.zeros((n_walkers,), dtype=np.float64)
  dtheta = np.zeros((n_walkers, flat_params.size), dtype=np.float64)
  orbitals_all = []
  max_folx_err = 0.0

  dlog_dp_fn = jax.grad(logabs_fn, argnums=0)
  for w in range(n_walkers):
    r_w = jnp.asarray(R_batch[w], dtype=jnp.float64)
    s_w, la_w = net.apply(params, r_w, spins, atoms, charges)
    orb_w = net.orbitals(params, r_w, spins, atoms, charges)[0]
    g_w = grad_r_fn(params, r_w)
    l_w = lap_r_fn(params, r_w)
    data_w = networks.FermiNetData(positions=r_w, spins=spins, atoms=atoms, charges=charges)
    ef_w, _ = e_folx_fn(params, jax.random.PRNGKey(w), data_w)
    ed_w, _ = e_def_fn(params, jax.random.PRNGKey(w), data_w)
    max_folx_err = max(max_folx_err, abs(float(ef_w - ed_w)))

    dp_tree = dlog_dp_fn(params, r_w)
    dp_leaves = jax.tree_util.tree_leaves(dp_tree)
    dtheta[w] = np.concatenate([np.asarray(x, dtype=np.float64).reshape(-1) for x in dp_leaves])

    signs[w] = float(s_w)
    logabs[w] = float(la_w)
    grad_r[w] = np.asarray(g_w, dtype=np.float64)
    lap_r[w] = float(l_w)
    e_local[w] = float(ef_w)
    orbitals_all.append(np.asarray(orb_w, dtype=np.float64))

  # Orbital MSE gradient for walker 0 (target = 0.5 * orbs)
  r0 = jnp.asarray(R_batch[0], dtype=jnp.float64)
  target_orb = jnp.asarray(0.5 * orbitals_all[0], dtype=jnp.float64)

  def orb_mse_fn(p):
    o = net.orbitals(p, r0, spins, atoms, charges)[0]
    return jnp.mean((o - target_orb) ** 2)

  orb_mse_val = float(orb_mse_fn(params))
  orb_mse_dp = np.concatenate([
      np.asarray(x, dtype=np.float64).reshape(-1)
      for x in jax.tree_util.tree_leaves(jax.grad(orb_mse_fn)(params))
  ])

  cfg_json = {
      "atoms": atoms_list,
      "charges": charges_list,
      "nspins": list(nspins),
      "n_walkers": n_walkers,
      "net_kwargs": {
          k: (list(v) if isinstance(v, tuple) else v) for k, v in net_kwargs.items()
      },
  }
  gw = GoldenWriter(case_name, cfg_json)
  gw.param_layout = layout
  gw.add("atoms", atoms)
  gw.add("charges", charges)
  gw.add("spins", spins)
  gw.add("R", R_batch)
  gw.add("flat_params", flat_params)
  gw.add("orbitals", np.stack(orbitals_all, axis=0))
  gw.add("sign", signs)
  gw.add("log_abs", logabs)
  gw.add("grad_r", grad_r)
  gw.add("lap_r", lap_r)
  gw.add("e_local", e_local)
  gw.add("dtheta_log_abs", dtheta)
  gw.add("orb_mse_target0", target_orb)
  gw.add("orb_mse_val0", np.array([orb_mse_val]))
  gw.add("orb_mse_grad0", orb_mse_dp)
  gw.write({"max_folx_vs_default_e_local": max_folx_err})


def main() -> None:
  # 1. Li (3e open-shell, compact dims)
  build_case(
      "nodusformer_li",
      atoms_list=[[0.0, 0.0, 0.0]],
      charges_list=[3.0],
      nspins=(2, 1),
      net_kwargs=dict(
          determinants=4,
          num_layers=4,
          embed_dim=32,
          num_heads=4,
          heads_dim=8,
          qk_dim=4,
          mlp_hidden_dims=(32,),
          dense_steps=(1, 3),
          use_layer_norm=True,
          lowrank_rank=4,
          use_neural_pair_jastrow=True,
          pair_jastrow_ctx_dim=8,
          pair_jastrow_hidden_dim=16,
          pair_jastrow_scale=0.2,
          pair_jastrow_r0=3.5,
          jastrow="simple_ee",
          bias_orbitals=False,
          rescale_inputs=True,
      ),
      seed=101,
      n_walkers=3,
  )

  # 2. Be (4e closed-shell, no LN, no neural pair Jastrow, no simple_ee, bias_orbitals=True)
  build_case(
      "nodusformer_be_noln_nonj",
      atoms_list=[[0.0, 0.0, 0.0]],
      charges_list=[4.0],
      nspins=(2, 2),
      net_kwargs=dict(
          determinants=4,
          num_layers=3,
          embed_dim=24,
          num_heads=2,
          heads_dim=8,
          qk_dim=4,
          mlp_hidden_dims=(24,),
          dense_steps=(1, 2),
          use_layer_norm=False,
          lowrank_rank=3,
          use_neural_pair_jastrow=False,
          jastrow="none",
          bias_orbitals=True,
          rescale_inputs=False,
      ),
      seed=202,
      n_walkers=2,
  )

  # 3. CH4 (10e closed-shell, medium dims)
  build_case(
      "nodusformer_ch4",
      atoms_list=[
          [0.0, 0.0, 0.0],
          [1.18886, 1.18886, 1.18886],
          [-1.18886, -1.18886, 1.18886],
          [1.18886, -1.18886, -1.18886],
          [-1.18886, 1.18886, -1.18886],
      ],
      charges_list=[6.0, 1.0, 1.0, 1.0, 1.0],
      nspins=(5, 5),
      net_kwargs=dict(
          determinants=4,
          num_layers=4,
          embed_dim=48,
          num_heads=4,
          heads_dim=8,
          qk_dim=4,
          mlp_hidden_dims=(48,),
          dense_steps=(1, 3),
          use_layer_norm=True,
          lowrank_rank=6,
          use_neural_pair_jastrow=True,
          pair_jastrow_ctx_dim=8,
          pair_jastrow_hidden_dim=24,
          pair_jastrow_scale=0.2,
          pair_jastrow_r0=3.5,
          jastrow="simple_ee",
          bias_orbitals=False,
          rescale_inputs=True,
      ),
      seed=303,
      n_walkers=2,
  )

  # 4. H2O (10e) with full attention/Jastrow defaults & compact embed=64 (keeps git golden < 3 MB)
  build_case(
      "nodusformer_h2o_prod",
      atoms_list=[
          [0.0, 0.0, 0.0],
          [0.0, 1.43042809, 1.10715266],
          [0.0, -1.43042809, 1.10715266],
      ],
      charges_list=[8.0, 1.0, 1.0],
      nspins=(5, 5),
      net_kwargs=dict(
          determinants=8,
          num_layers=4,
          embed_dim=64,
          num_heads=4,
          heads_dim=16,
          qk_dim=8,
          mlp_hidden_dims=(64,),
          dense_steps=(1, 3),
          use_layer_norm=True,
          lowrank_rank=8,
          use_neural_pair_jastrow=True,
          pair_jastrow_ctx_dim=16,
          pair_jastrow_hidden_dim=48,
          pair_jastrow_scale=0.2,
          pair_jastrow_r0=3.5,
          jastrow="simple_ee",
          bias_orbitals=False,
          rescale_inputs=True,
      ),
      seed=404,
      n_walkers=1,
  )


if __name__ == "__main__":
  main()
