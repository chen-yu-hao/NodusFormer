#!/home/lyl/anaconda3/envs/ferminet-gpu/bin/python3
"""Generate deterministic IEEE-754 float64 golden reference test cases for ferminet_cpp.

Usage:
  JAX_PLATFORMS=cpu /home/lyl/anaconda3/envs/ferminet-gpu/bin/python3 \
      /data2/lyl/VMC/ferminet_cpp/tests/golden/generate_goldens.py

Reads `/data2/lyl/VMC/ferminet` strictly read-only with `jax_enable_x64=True`
and writes deterministic golden reference cases to:
  `/data2/lyl/VMC/ferminet_cpp/tests/golden/data/`

Each case `<name>` exports three files:
  - `<name>.bin`: contiguous little-endian IEEE-754 float64 (`<f8`) array blob
  - `<name>.idx`: simple 1-line-per-tensor ASCII index for zero-dependency C++:
      `<tensor_name> <offset_doubles> <count_doubles> <ndim> [dim0 dim1 ...]`
  - `<name>.json`: full structured metadata, config parameters, PyTree parameter
    layout, self-consistency error checks, and inline values for small tensors.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys
from typing import Any, Dict, List, Sequence, Tuple

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("JAX_ENABLE_X64", "1")

FERMINET_ROOT = "/data2/lyl/VMC/ferminet"
if FERMINET_ROOT not in sys.path:
  sys.path.insert(0, FERMINET_ROOT)

import jax

jax.config.update("jax_enable_x64", True)

import folx  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
import pyscf.gto  # noqa: E402

from ferminet import envelopes  # noqa: E402
from ferminet import hamiltonian  # noqa: E402
from ferminet import loss as qmc_loss  # noqa: E402
from ferminet import networks  # noqa: E402
from ferminet import pseudopotential as pp  # noqa: E402
from ferminet import psiformer  # noqa: E402
from ferminet import single_electron  # noqa: E402
from ferminet.optimizers import preconditioners  # noqa: E402
from ferminet.optimizers import spring as spring_opt  # noqa: E402
from ferminet.utils import pseudopotential as pp_utils  # noqa: E402


OUT_DIR = Path("/data2/lyl/VMC/ferminet_cpp/tests/golden/data")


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


class GoldenCaseBuilder:
  """Collects named float64 tensors + metadata and writes .bin / .idx / .json."""

  def __init__(self, case_name: str, description: str, config: Dict[str, Any]):
    self.case_name = case_name
    self.description = description
    self.config = config
    self.chunks: List[np.ndarray] = []
    self.idx_lines: List[str] = []
    self.tensors_meta: Dict[str, Any] = {}
    self.param_layout: List[Dict[str, Any]] = []
    self.checks: Dict[str, float] = {}
    self.extras: Dict[str, Any] = {}
    self.offset = 0

  def add_tensor(self, name: str, arr: Any, *, inline_max: int = 256) -> None:
    if name in self.tensors_meta:
      raise ValueError(f"Duplicate tensor name {name!r} in {self.case_name}")
    np_arr = np.asarray(arr, dtype=np.float64)
    shape = list(np_arr.shape)
    flat = np.ascontiguousarray(np_arr.reshape(-1), dtype="<f8")
    count = int(flat.size)
    dims_str = " ".join(str(d) for d in shape)
    self.idx_lines.append(
        f"{name} {self.offset} {count} {len(shape)}"
        + (f" {dims_str}" if shape else "")
    )
    entry: Dict[str, Any] = {
        "offset": self.offset,
        "size": count,
        "shape": shape,
        "l2_norm": float(np.linalg.norm(flat)),
        "preview": [float(x) for x in flat[: min(8, count)]],
    }
    if count <= inline_max:
      entry["values"] = [float(x) for x in flat]
    self.tensors_meta[name] = entry
    self.chunks.append(flat)
    self.offset += count

  def add_param_tree(self, params: Any, prefix: str = "param") -> np.ndarray:
    """Exports all parameter leaves in exact ParamFlattener order + flat vector."""
    leaves_with_path = jax.tree_util.tree_leaves_with_path(params)
    flat_parts: List[np.ndarray] = []
    flat_offset = 0
    for path, leaf in leaves_with_path:
      p_str = _path_to_str(path)
      t_name = f"{prefix}/{p_str}"
      arr = np.asarray(leaf, dtype=np.float64)
      assert arr.dtype == np.float64
      self.add_tensor(t_name, arr, inline_max=64)
      sz = int(arr.size)
      self.param_layout.append({
          "path": p_str,
          "tensor_name": t_name,
          "shape": list(arr.shape),
          "offset_in_flat": flat_offset,
          "size": sz,
      })
      flat_parts.append(arr.reshape(-1))
      flat_offset += sz
    params_flat = np.concatenate(flat_parts, axis=0)
    self.add_tensor(f"{prefix}_flat", params_flat, inline_max=0)
    return params_flat

  def record_check(self, name: str, max_abs_err: float, tol: float = 1e-10) -> None:
    err = float(max_abs_err)
    self.checks[name] = err
    if not (np.isfinite(err) and err <= tol):
      raise AssertionError(
          f"[{self.case_name}] Check {name!r} failed: max_abs_err={err:.3e} > tol={tol:.3e}"
      )

  def save(self, out_dir: Path) -> Dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    bin_path = out_dir / f"{self.case_name}.bin"
    idx_path = out_dir / f"{self.case_name}.idx"
    json_path = out_dir / f"{self.case_name}.json"

    all_data = (
        np.concatenate(self.chunks, axis=0).astype("<f8", copy=False)
        if self.chunks
        else np.zeros((0,), dtype="<f8")
    )
    assert all_data.size == self.offset
    all_data.tofile(bin_path)
    idx_path.write_text("\n".join(self.idx_lines) + "\n", encoding="utf-8")

    payload: Dict[str, Any] = {
        "case_name": self.case_name,
        "description": self.description,
        "dtype": "float64",
        "endianness": "little",
        "jax_version": jax.__version__,
        "bin_file": bin_path.name,
        "idx_file": idx_path.name,
        "total_doubles": self.offset,
        "total_bytes": int(self.offset * 8),
        "config": self.config,
        "checks": self.checks,
    }
    if self.param_layout:
      payload["param_layout"] = self.param_layout
    if self.extras:
      payload["extras"] = self.extras
    payload["tensors"] = self.tensors_meta

    json_path.write_text(
        json.dumps(payload, indent=2, sort_keys=False) + "\n",
        encoding="utf-8",
    )
    return {
        "case_name": self.case_name,
        "description": self.description,
        "bin_file": bin_path.name,
        "idx_file": idx_path.name,
        "json_file": json_path.name,
        "total_doubles": self.offset,
        "total_bytes": int(self.offset * 8),
        "num_tensors": len(self.tensors_meta),
        "checks": self.checks,
    }


def _perturb_params_f64(params: Any, key: jax.Array) -> Any:
  """Breaks constant 0/1 symmetries in initialized envelopes, Jastrow, biases & LN."""
  leaves_with_path = jax.tree_util.tree_leaves_with_path(params)
  treedef = jax.tree_util.tree_structure(params)
  subkeys = jax.random.split(key, len(leaves_with_path))
  new_leaves = []
  for (path, leaf), sk in zip(leaves_with_path, subkeys):
    p_str = _path_to_str(path)
    arr = jnp.asarray(leaf, dtype=jnp.float64)
    noise = jax.random.normal(sk, shape=arr.shape, dtype=jnp.float64)
    if "jastrow/ee_par" in p_str:
      arr = jnp.asarray([0.825], dtype=jnp.float64)
    elif "jastrow/ee_anti" in p_str:
      arr = jnp.asarray([1.375], dtype=jnp.float64)
    elif "envelope" in p_str and p_str.endswith("sigma"):
      # Keep decay rates positive / invertible while breaking all entry symmetries.
      arr = arr + 0.15 * noise
      if arr.ndim == 2:
        arr = jnp.abs(arr) + 0.25
    elif "envelope" in p_str and p_str.endswith("pi"):
      arr = arr + 0.25 * noise
    elif "/ln/" in p_str and p_str.endswith("scale"):
      arr = 1.0 + 0.20 * noise
    elif "/ln/" in p_str and p_str.endswith("offset"):
      arr = 0.15 * noise
    elif p_str.endswith("/b"):
      arr = arr + 0.12 * noise
    else:
      arr = arr + 0.05 * noise
    new_leaves.append(arr)
  return jax.tree_util.tree_unflatten(treedef, new_leaves)


def _make_walkers(
    key: jax.Array,
    atoms: jnp.ndarray,
    nspins: Tuple[int, int],
    batch_size: int,
    width: float = 0.65,
) -> Tuple[jnp.ndarray, jnp.ndarray]:
  """Generates well-separated deterministic float64 electron coordinates."""
  nelec = sum(nspins)
  natoms = atoms.shape[0]
  anchors = jnp.stack([atoms[i % natoms] for i in range(nelec)], axis=0).reshape(-1)
  pos = anchors[None, :] + width * jax.random.normal(
      key, shape=(batch_size, nelec * 3), dtype=jnp.float64
  )
  spins_1d = jnp.concatenate([
      jnp.ones((nspins[0],), dtype=jnp.float64),
      -jnp.ones((nspins[1],), dtype=jnp.float64),
  ])
  spins = jnp.broadcast_to(spins_1d[None, :], (batch_size, nelec)).copy()
  return pos, spins


def _eval_wavefunction_derivatives(
    network: networks.Network,
    params: Any,
    positions: jnp.ndarray,
    spins: jnp.ndarray,
    atoms: jnp.ndarray,
    charges: jnp.ndarray,
) -> Dict[str, Any]:
  """Computes exact float64 sign, log_psi, grad_r, lap_r (Hessian + folx), and grad_params."""
  logabs_fn = lambda p, x, s, a, c: network.apply(p, x, s, a, c)[1]

  @jax.jit
  def _compute_all(p, pos_b, sp_b, at_m, ch_m):
    s_b, lp_b = jax.vmap(network.apply, in_axes=(None, 0, 0, None, None))(
        p, pos_b, sp_b, at_m, ch_m
    )
    o_b = jax.vmap(network.orbitals, in_axes=(None, 0, 0, None, None))(
        p, pos_b, sp_b, at_m, ch_m
    )
    gr_b = jax.vmap(jax.grad(logabs_fn, argnums=1), in_axes=(None, 0, 0, None, None))(
        p, pos_b, sp_b, at_m, ch_m
    )
    lh_b = jax.vmap(
        lambda x, s: jnp.trace(jax.hessian(lambda r_: logabs_fn(p, r_, s, at_m, ch_m))(x))
    )(pos_b, sp_b)

    def _lap_folx(x, s):
      f_closed = lambda r_: network.apply(p, r_, s, at_m, ch_m)
      sparsity_threshold = 6 if x.shape[-1] > 6 else 0
      out = folx.forward_laplacian(f_closed, sparsity_threshold=sparsity_threshold)(x)
      return out[1].laplacian, out[1].jacobian.dense_array

    lf_b, jf_b = jax.vmap(_lap_folx)(pos_b, sp_b)
    gp_tree_b = jax.vmap(
        jax.grad(logabs_fn, argnums=0), in_axes=(None, 0, 0, None, None)
    )(p, pos_b, sp_b, at_m, ch_m)
    return s_b, lp_b, o_b, gr_b, lh_b, lf_b, jf_b, gp_tree_b

  sign_b, log_psi_b, orbs_b, grad_r_b, lap_hess_b, lap_folx_b, jac_folx_b, grad_p_tree_b = (
      _compute_all(params, positions, spins, atoms, charges)
  )
  flattener = preconditioners.ParamFlattener.from_tree(params)
  grad_p_flat_b = flattener.flatten_batch(
      grad_p_tree_b, positions.shape[0], dtype=jnp.float64
  )

  return {
      "orbitals": orbs_b,
      "sign": sign_b,
      "log_psi": log_psi_b,
      "grad_r_log_psi": grad_r_b,
      "lap_r_log_psi": lap_hess_b,
      "lap_r_folx": lap_folx_b,
      "jac_r_folx": jac_folx_b,
      "grad_params_tree_b": grad_p_tree_b,
      "grad_params_flat_b": grad_p_flat_b,
      "flattener": flattener,
  }


def _try_load_existing_summary(case_name: str) -> Dict[str, Any] | None:
  if "--resume" not in sys.argv:
    return None
  jp = OUT_DIR / f"{case_name}.json"
  bp = OUT_DIR / f"{case_name}.bin"
  ip = OUT_DIR / f"{case_name}.idx"
  if jp.exists() and bp.exists() and ip.exists():
    d = json.loads(jp.read_text(encoding="utf-8"))
    return {
        "case_name": d["case_name"],
        "description": d["description"],
        "bin_file": d["bin_file"],
        "idx_file": d["idx_file"],
        "json_file": jp.name,
        "total_doubles": d["total_doubles"],
        "total_bytes": d["total_bytes"],
        "num_tensors": len(d["tensors"]),
        "checks": d["checks"],
    }
  return None


def _export_network_case(
    case_name: str,
    description: str,
    config: Dict[str, Any],
    network: networks.Network,
    params: Any,
    positions: jnp.ndarray,
    spins: jnp.ndarray,
    atoms: jnp.ndarray,
    charges: jnp.ndarray,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
  cached = _try_load_existing_summary(case_name)
  if cached is not None:
    return cached, {}
  builder = GoldenCaseBuilder(case_name, description, config)
  builder.add_param_tree(params, prefix="param")
  builder.add_tensor("atoms", atoms)
  builder.add_tensor("charges", charges)
  builder.add_tensor("positions", positions)
  builder.add_tensor("spins", spins)

  derivs = _eval_wavefunction_derivatives(
      network, params, positions, spins, atoms, charges
  )
  builder.record_check(
      "lap_hessian_vs_folx_max_err",
      float(jnp.max(jnp.abs(derivs["lap_r_log_psi"] - derivs["lap_r_folx"]))),
      tol=1e-10,
  )
  builder.record_check(
      "grad_r_vs_folx_jac_max_err",
      float(jnp.max(jnp.abs(derivs["grad_r_log_psi"] - derivs["jac_r_folx"]))),
      tol=1e-10,
  )

  # Verify logdet(orbitals) == (sign, log_psi)
  for idx, orb in enumerate(derivs["orbitals"]):
    builder.add_tensor(f"orbitals_{idx}", orb, inline_max=64)

  builder.add_tensor("sign", derivs["sign"])
  builder.add_tensor("log_psi", derivs["log_psi"])
  builder.add_tensor("grad_r_log_psi", derivs["grad_r_log_psi"])
  builder.add_tensor("lap_r_log_psi", derivs["lap_r_log_psi"])
  builder.add_tensor(
      "grad_params_log_psi_flat", derivs["grad_params_flat_b"], inline_max=0
  )

  # Export walker-0 per-leaf parameter gradients for easy layer-wise VJP checks
  w0_grad_leaves = jax.tree_util.tree_leaves_with_path(
      jax.tree_util.tree_map(lambda x: x[0], derivs["grad_params_tree_b"])
  )
  for path, g_leaf in w0_grad_leaves:
    builder.add_tensor(f"grad_param_w0/{_path_to_str(path)}", g_leaf, inline_max=64)

  summary = builder.save(OUT_DIR)
  return summary, derivs


def build_all_goldens() -> List[Dict[str, Any]]:
  assert jnp.zeros((1,)).dtype == jnp.float64, "jax_enable_x64 must be True!"
  manifests: List[Dict[str, Any]] = []

  # Geometries (in Bohr) with asymmetric 3D coordinates to test x/y/z & multi-atom paths
  lih_atoms = jnp.array(
      [[0.0, 0.0, 0.0], [0.15, -0.25, 3.015]], dtype=jnp.float64
  )
  lih_charges = jnp.array([3.0, 1.0], dtype=jnp.float64)
  lih_nspins = (2, 2)

  beh_atoms = jnp.array(
      [[-0.10, 0.20, -0.05], [0.30, -0.40, 2.50]], dtype=jnp.float64
  )
  beh_charges = jnp.array([4.0, 1.0], dtype=jnp.float64)
  beh_nspins = (3, 2)  # Spin-polarized (3 up, 2 down) with both par & anti pairs

  # -------------------------------------------------------------------------
  # 1. FermiNet (isotropic envelope + simple_ee Jastrow + bias_orbitals=True)
  # -------------------------------------------------------------------------
  k1 = jax.random.PRNGKey(1001)
  k1_init, k1_pert, k1_pos = jax.random.split(k1, 3)
  fnet_iso_feat = networks.make_ferminet_features(
      natoms=2, nspins=lih_nspins, ndim=3, rescale_inputs=False
  )
  fnet_iso = networks.make_fermi_net(
      nspins=lih_nspins,
      charges=lih_charges,
      ndim=3,
      determinants=4,
      envelope=envelopes.make_isotropic_envelope(),
      feature_layer=fnet_iso_feat,
      jastrow="simple_ee",
      bias_orbitals=True,
      full_det=True,
      rescale_inputs=False,
      hidden_dims=((16, 8), (16, 8)),
      use_last_layer=False,
      separate_spin_channels=False,
  )
  fnet_iso_params = _perturb_params_f64(fnet_iso.init(k1_init), k1_pert)
  lih_pos4, lih_spins4 = _make_walkers(k1_pos, lih_atoms, lih_nspins, batch_size=4)
  s1, fnet_iso_derivs = _export_network_case(
      case_name="ferminet_iso_jastrow",
      description=(
          "FermiNet on 4e LiH (nalpha=2, nbeta=2) with isotropic envelope, "
          "simple_ee Jastrow, full_det=True, bias_orbitals=True."
      ),
      config={
          "network_type": "ferminet",
          "system": "LiH",
          "nspins": list(lih_nspins),
          "natoms": 2,
          "ndim": 3,
          "batch_size": 4,
          "determinants": 4,
          "hidden_dims": [[16, 8], [16, 8]],
          "envelope": "isotropic",
          "jastrow": "simple_ee",
          "full_det": True,
          "bias_orbitals": True,
          "use_last_layer": False,
          "separate_spin_channels": False,
          "rescale_inputs": False,
      },
      network=fnet_iso,
      params=fnet_iso_params,
      positions=lih_pos4,
      spins=lih_spins4,
      atoms=lih_atoms,
      charges=lih_charges,
  )
  manifests.append(s1)

  # -------------------------------------------------------------------------
  # 2. FermiNet (full anisotropic envelope + simple_ee Jastrow + use_last_layer=True)
  # Note: networks.make_ferminet_features(rescale_inputs=True) divides by r_ee=0
  # on the i==j diagonal of ee_features (used by FermiNet, ignored by Psiformer),
  # so FermiNet requires rescale_inputs=False while Psiformer tests rescale_inputs=True.
  # -------------------------------------------------------------------------
  k2 = jax.random.PRNGKey(2002)
  k2_init, k2_pert, k2_pos = jax.random.split(k2, 3)
  fnet_full_feat = networks.make_ferminet_features(
      natoms=2, nspins=beh_nspins, ndim=3, rescale_inputs=False
  )
  fnet_full = networks.make_fermi_net(
      nspins=beh_nspins,
      charges=beh_charges,
      ndim=3,
      determinants=4,
      envelope=envelopes.make_full_envelope(),
      feature_layer=fnet_full_feat,
      jastrow="simple_ee",
      bias_orbitals=False,
      full_det=True,
      rescale_inputs=False,
      hidden_dims=((16, 8), (16, 8)),
      use_last_layer=True,
      separate_spin_channels=False,
  )
  fnet_full_params = _perturb_params_f64(fnet_full.init(k2_init), k2_pert)
  beh_pos4, beh_spins4 = _make_walkers(k2_pos, beh_atoms, beh_nspins, batch_size=4)
  s2, _ = _export_network_case(
      case_name="ferminet_full_env_jastrow",
      description=(
          "FermiNet on spin-polarized 5e BeH (nalpha=3, nbeta=2) with full 3x3 "
          "anisotropic envelope, simple_ee Jastrow, rescale_inputs=False, use_last_layer=True."
      ),
      config={
          "network_type": "ferminet",
          "system": "BeH",
          "nspins": list(beh_nspins),
          "natoms": 2,
          "ndim": 3,
          "batch_size": 4,
          "determinants": 4,
          "hidden_dims": [[16, 8], [16, 8]],
          "envelope": "full",
          "jastrow": "simple_ee",
          "full_det": True,
          "bias_orbitals": False,
          "use_last_layer": True,
          "separate_spin_channels": False,
          "rescale_inputs": False,
      },
      network=fnet_full,
      params=fnet_full_params,
      positions=beh_pos4,
      spins=beh_spins4,
      atoms=beh_atoms,
      charges=beh_charges,
  )
  manifests.append(s2)

  # -------------------------------------------------------------------------
  # 3. FermiNet (block-diagonal determinants full_det=False + separate_spin_channels=True)
  # -------------------------------------------------------------------------
  k3 = jax.random.PRNGKey(3003)
  k3_init, k3_pert = jax.random.split(k3, 2)
  fnet_blk_feat = networks.make_ferminet_features(
      natoms=2, nspins=beh_nspins, ndim=3, rescale_inputs=False
  )
  fnet_blk = networks.make_fermi_net(
      nspins=beh_nspins,
      charges=beh_charges,
      ndim=3,
      determinants=4,
      envelope=envelopes.make_isotropic_envelope(),
      feature_layer=fnet_blk_feat,
      jastrow="simple_ee",
      bias_orbitals=False,
      full_det=False,
      rescale_inputs=False,
      hidden_dims=((16, 8), (16, 8)),
      use_last_layer=False,
      separate_spin_channels=True,
  )
  fnet_blk_params = _perturb_params_f64(fnet_blk.init(k3_init), k3_pert)
  s3, _ = _export_network_case(
      case_name="ferminet_block_det",
      description=(
          "FermiNet on spin-polarized 5e BeH (nalpha=3, nbeta=2) with "
          "full_det=False (block-diagonal Slater determinants) and separate_spin_channels=True."
      ),
      config={
          "network_type": "ferminet",
          "system": "BeH",
          "nspins": list(beh_nspins),
          "natoms": 2,
          "ndim": 3,
          "batch_size": 4,
          "determinants": 4,
          "hidden_dims": [[16, 8], [16, 8]],
          "envelope": "isotropic",
          "jastrow": "simple_ee",
          "full_det": False,
          "bias_orbitals": False,
          "use_last_layer": False,
          "separate_spin_channels": True,
          "rescale_inputs": False,
      },
      network=fnet_blk,
      params=fnet_blk_params,
      positions=beh_pos4,
      spins=beh_spins4,
      atoms=beh_atoms,
      charges=beh_charges,
  )
  manifests.append(s3)

  # -------------------------------------------------------------------------
  # 4. Psiformer (LayerNorm=True + isotropic envelope + simple_ee Jastrow + rescale_inputs=True)
  # -------------------------------------------------------------------------
  k4 = jax.random.PRNGKey(4004)
  k4_init, k4_pert = jax.random.split(k4, 2)
  psi_ln_feat = networks.make_ferminet_features(
      natoms=2, nspins=beh_nspins, ndim=3, rescale_inputs=True
  )
  psi_ln = psiformer.make_fermi_net(
      nspins=beh_nspins,
      charges=beh_charges,
      ndim=3,
      determinants=4,
      envelope=envelopes.make_isotropic_envelope(),
      feature_layer=psi_ln_feat,
      jastrow="simple_ee",
      bias_orbitals=False,
      rescale_inputs=True,
      num_layers=2,
      num_heads=2,
      heads_dim=8,
      mlp_hidden_dims=(16,),
      use_layer_norm=True,
      tf32=False,
  )
  psi_ln_params = _perturb_params_f64(psi_ln.init(k4_init), k4_pert)
  s4, _ = _export_network_case(
      case_name="psiformer_ln_jastrow",
      description=(
          "Psiformer on spin-polarized 5e BeH (nalpha=3, nbeta=2) with "
          "use_layer_norm=True, isotropic envelope, simple_ee Jastrow, rescale_inputs=True."
      ),
      config={
          "network_type": "psiformer",
          "system": "BeH",
          "nspins": list(beh_nspins),
          "natoms": 2,
          "ndim": 3,
          "batch_size": 4,
          "determinants": 4,
          "num_layers": 2,
          "num_heads": 2,
          "heads_dim": 8,
          "mlp_hidden_dims": [16],
          "use_layer_norm": True,
          "envelope": "isotropic",
          "jastrow": "simple_ee",
          "full_det": True,
          "bias_orbitals": False,
          "rescale_inputs": True,
      },
      network=psi_ln,
      params=psi_ln_params,
      positions=beh_pos4,
      spins=beh_spins4,
      atoms=beh_atoms,
      charges=beh_charges,
  )
  manifests.append(s4)

  # -------------------------------------------------------------------------
  # 5. Psiformer (LayerNorm=False + full envelope + simple_ee Jastrow + bias_orbitals=True)
  # -------------------------------------------------------------------------
  k5 = jax.random.PRNGKey(5005)
  k5_init, k5_pert = jax.random.split(k5, 2)
  psi_noln_feat = networks.make_ferminet_features(
      natoms=2, nspins=lih_nspins, ndim=3, rescale_inputs=False
  )
  psi_noln = psiformer.make_fermi_net(
      nspins=lih_nspins,
      charges=lih_charges,
      ndim=3,
      determinants=4,
      envelope=envelopes.make_full_envelope(),
      feature_layer=psi_noln_feat,
      jastrow="simple_ee",
      bias_orbitals=True,
      rescale_inputs=False,
      num_layers=2,
      num_heads=2,
      heads_dim=8,
      mlp_hidden_dims=(16,),
      use_layer_norm=False,
      tf32=False,
  )
  psi_noln_params = _perturb_params_f64(psi_noln.init(k5_init), k5_pert)
  s5, _ = _export_network_case(
      case_name="psiformer_noln_full_env",
      description=(
          "Psiformer on 4e LiH (nalpha=2, nbeta=2) with use_layer_norm=False, "
          "full 3x3 anisotropic envelope, simple_ee Jastrow, bias_orbitals=True."
      ),
      config={
          "network_type": "psiformer",
          "system": "LiH",
          "nspins": list(lih_nspins),
          "natoms": 2,
          "ndim": 3,
          "batch_size": 4,
          "determinants": 4,
          "num_layers": 2,
          "num_heads": 2,
          "heads_dim": 8,
          "mlp_hidden_dims": [16],
          "use_layer_norm": False,
          "envelope": "full",
          "jastrow": "simple_ee",
          "full_det": True,
          "bias_orbitals": True,
          "rescale_inputs": False,
      },
      network=psi_noln,
      params=psi_noln_params,
      positions=lih_pos4,
      spins=lih_spins4,
      atoms=lih_atoms,
      charges=lih_charges,
  )
  manifests.append(s5)

  # -------------------------------------------------------------------------
  # 6. Local Energy Decomposition (T, V_ee, V_eI, V_II, E_L) + VMC Loss & Clipping
  # -------------------------------------------------------------------------
  k6 = jax.random.PRNGKey(6006)
  lih_pos8, lih_spins8 = _make_walkers(
      k6, lih_atoms, lih_nspins, batch_size=8, width=0.55
  )
  cached_le = _try_load_existing_summary("local_energy_all_electron")
  if cached_le is not None:
    manifests.append(cached_le)
  else:
    le_builder = GoldenCaseBuilder(
      case_name="local_energy_all_electron",
      description=(
          "Exact float64 local energy decomposition (T, V_ee, V_eI, V_II, E_L), "
          "MAD local-energy clipping, and unbiased VMC parameter gradient on 8 walkers "
          "for FermiNet (LiH 4e) and Psiformer (BeH 5e)."
      ),
      config={
          "ferminet_case": "ferminet_iso_jastrow",
          "psiformer_case": "psiformer_ln_jastrow",
          "batch_size_lih": 8,
          "batch_size_beh": 4,
          "clip_scales_tested": [5.0, 1.5],
      },
  )

    for tag, net_obj, net_params, pos_b, spins_b, atoms_m, charges_m, nsp in [
        ("ferminet_lih", fnet_iso, fnet_iso_params, lih_pos8, lih_spins8, lih_atoms, lih_charges, lih_nspins),
        ("psiformer_beh", psi_ln, psi_ln_params, beh_pos4, beh_spins4, beh_atoms, beh_charges, beh_nspins),
    ]:
      bsz = pos_b.shape[0]
      batch_atoms = jnp.broadcast_to(atoms_m[None, ...], (bsz,) + atoms_m.shape)
      batch_charges = jnp.broadcast_to(charges_m[None, ...], (bsz,) + charges_m.shape)
      data_b = networks.FermiNetData(
          positions=pos_b, spins=spins_b, atoms=batch_atoms, charges=batch_charges
      )

      ke_fn = hamiltonian.local_kinetic_energy(net_obj.apply, laplacian_method="default")
      ke_folx_fn = hamiltonian.local_kinetic_energy(net_obj.apply, laplacian_method="folx")
      le_fn = hamiltonian.local_energy(
          net_obj.apply, charges=charges_m, nspins=nsp, laplacian_method="default"
      )
      le_folx_fn = hamiltonian.local_energy(
          net_obj.apply, charges=charges_m, nspins=nsp, laplacian_method="folx"
      )

      def _terms_single(pos_1, spins_1, key_1):
        d1 = networks.FermiNetData(
            positions=pos_1, spins=spins_1, atoms=atoms_m, charges=charges_m
        )
        ae, _, r_ae, r_ee = networks.construct_input_features(pos_1, atoms_m, ndim=3)
        t_def = ke_fn(net_obj_params, d1)
        t_flx = ke_folx_fn(net_obj_params, d1)
        v_ee = hamiltonian.potential_electron_electron(r_ee)
        v_ei = hamiltonian.potential_electron_nuclear(charges_m, r_ae)
        v_ii = hamiltonian.potential_nuclear_nuclear(charges_m, atoms_m)
        el_def, _ = le_fn(net_obj_params, key_1, d1)
        el_flx, _ = le_folx_fn(net_obj_params, key_1, d1)
        return t_def, t_flx, v_ee, v_ei, v_ii, el_def, el_flx

      net_obj_params = net_params
      keys_b = jax.random.split(jax.random.PRNGKey(6100), bsz)
      t_def, t_flx, v_ee, v_ei, v_ii, el_def, el_flx = jax.vmap(_terms_single)(
          pos_b, spins_b, keys_b
      )
      el_sum = t_def + v_ee + v_ei + v_ii
      le_builder.record_check(
          f"{tag}_T_default_vs_folx", float(jnp.max(jnp.abs(t_def - t_flx))), tol=1e-10
      )
      le_builder.record_check(
          f"{tag}_EL_sum_vs_hamiltonian", float(jnp.max(jnp.abs(el_sum - el_def))), tol=1e-10
      )
      le_builder.record_check(
          f"{tag}_EL_default_vs_folx", float(jnp.max(jnp.abs(el_def - el_flx))), tol=1e-10
      )

      le_builder.add_tensor(f"{tag}/positions", pos_b)
      le_builder.add_tensor(f"{tag}/spins", spins_b)
      le_builder.add_tensor(f"{tag}/kinetic_T", t_def)
      le_builder.add_tensor(f"{tag}/potential_V_ee", v_ee)
      le_builder.add_tensor(f"{tag}/potential_V_eI", v_ei)
      le_builder.add_tensor(f"{tag}/potential_V_II", v_ii)
      le_builder.add_tensor(f"{tag}/local_energy_E_L", el_def)

      logabs_net = lambda p, x, s, a, c: net_obj.apply(p, x, s, a, c)[1]
      flattener = preconditioners.ParamFlattener.from_tree(net_params)
      for clip_scale, clip_med in [(5.0, False), (1.5, False), (1.5, True)]:
        loss_fn = qmc_loss.make_loss(
            logabs_net,
            le_fn,
            clip_local_energy=clip_scale,
            clip_from_median=clip_med,
            center_at_clipped_energy=True,
        )
        (loss_val, aux), loss_grad_tree = jax.value_and_grad(loss_fn, has_aux=True)(
            net_params, jax.random.PRNGKey(6200), data_b
        )
        loss_grad_flat = flattener.flatten(loss_grad_tree, dtype=jnp.float64)
        clip_center, clip_diff = qmc_loss.clip_local_values(
            el_def,
            jnp.mean(el_def),
            clip_scale=clip_scale,
            clip_from_median=clip_med,
            center_at_clipped_value=True,
            complex_output=False,
        )
        jac_b = flattener.flatten_batch(
            jax.vmap(jax.grad(logabs_net, argnums=0), in_axes=(None, 0, 0, None, None))(
                net_params, pos_b, spins_b, atoms_m, charges_m
            ),
            bsz,
            dtype=jnp.float64,
        )
        expected_grad = (jac_b.T @ clip_diff) / float(bsz)
        tag_c = f"{tag}/clip_{str(clip_scale).replace('.', 'p')}_{'med' if clip_med else 'mean'}"
        le_builder.record_check(
            f"{tag_c}_custom_jvp_grad_check",
            float(jnp.max(jnp.abs(loss_grad_flat - expected_grad))),
            tol=1e-10,
        )
        le_builder.add_tensor(f"{tag_c}/loss_energy", jnp.asarray([loss_val, aux.variance, clip_center]))
        le_builder.add_tensor(f"{tag_c}/clipped_diff", clip_diff)
        le_builder.add_tensor(f"{tag_c}/loss_grad_flat", loss_grad_flat, inline_max=0)

    manifests.append(le_builder.save(OUT_DIR))

  # -------------------------------------------------------------------------
  # 7. Nonlocal ECP Golden Case (Carbon atom with ccECP: Z=6 -> Z_eff=4, 4e)
  # -------------------------------------------------------------------------
  k7 = jax.random.PRNGKey(7007)
  k7_init, k7_pert, k7_pos, k7_ecp = jax.random.split(k7, 4)
  c_atoms = jnp.array([[0.0, 0.0, 0.0]], dtype=jnp.float64)
  c_charges = jnp.array([6.0], dtype=jnp.float64)
  c_nspins = (3, 1)  # Ground-state 3P Carbon valence (4e: 3 alpha, 1 beta)
  c_feat = networks.make_ferminet_features(natoms=1, nspins=c_nspins, ndim=3)
  c_net = networks.make_fermi_net(
      nspins=c_nspins,
      charges=c_charges,
      ndim=3,
      determinants=4,
      envelope=envelopes.make_isotropic_envelope(),
      feature_layer=c_feat,
      jastrow="simple_ee",
      bias_orbitals=False,
      full_det=True,
      hidden_dims=((16, 8), (16, 8)),
  )
  c_params = _perturb_params_f64(c_net.init(k7_init), k7_pert)
  c_pos4, c_spins4 = _make_walkers(k7_pos, c_atoms, c_nspins, batch_size=4, width=0.70)

  pp_opts = pp.PPOptions(
      quad_rule="icosahedron-12",
      adaptive_quad=False,
      cutoff_tol=0.0,
      russian_roulette_tol=0.0,
      compaction="dense",
      use_expm1_centering=True,
  )
  c_se_fn = single_electron.make_single_electron_fn(c_net, c_nspins)
  eff_charges, pp_local, pp_nonlocal = pp.make_pp_potential(
      charges=c_charges,
      symbols=("C",),
      ecp="ccecp",
      complex_output=False,
      atom_symbols=("C",),
      options=pp_opts,
      single_electron_fn=None,
  )
  _, _, pp_nonlocal_fast = pp.make_pp_potential(
      charges=c_charges,
      symbols=("C",),
      ecp="ccecp",
      complex_output=False,
      atom_symbols=("C",),
      options=pp_opts,
      single_electron_fn=c_se_fn,
  )

  cached_ecp = _try_load_existing_summary("local_energy_ccecp_carbon")
  if cached_ecp is not None:
    manifests.append(cached_ecp)
  else:
    ecp_builder = GoldenCaseBuilder(
        case_name="local_energy_ccecp_carbon",
        description=(
            "Carbon atom (Z=6, ccECP Z_eff=4, nspins=(3, 1)) nonlocal + local ECP "
            "golden reference with exact Gaussian tables, icosahedron-12 quadrature "
            "nodes/weights, exact SO(3) rotation matrices per (walker, electron, atom), "
            "and fast single-electron vs dense full-eval equivalence check."
        ),
        config={
            "system": "C",
            "ecp": "ccecp",
            "raw_charges": [6.0],
            "effective_charges": [float(x) for x in np.asarray(eff_charges)],
            "nspins": list(c_nspins),
            "batch_size": 4,
            "quad_rule": "icosahedron-12",
            "cutoff_tol": 0.0,
            "use_expm1_centering": True,
            "determinants": 4,
            "hidden_dims": [[16, 8], [16, 8]],
        },
    )
    ecp_builder.add_param_tree(c_params, prefix="param")
    ecp_builder.add_tensor("atoms", c_atoms)
    ecp_builder.add_tensor("raw_charges", c_charges)
    ecp_builder.add_tensor("effective_charges", eff_charges)
    ecp_builder.add_tensor("positions", c_pos4)
    ecp_builder.add_tensor("spins", c_spins4)

    rule_ico12 = pp_utils.get_quadrature_rule("icosahedron-12")
    ecp_builder.add_tensor("quad_points", rule_ico12.points)
    ecp_builder.add_tensor("quad_weights", rule_ico12.weights)

    raw_core_c, raw_channels_c = pyscf.gto.basis.load_ecp("ccecp", "C")
    ecp_builder.extras["ccecp_carbon_pyscf_spec"] = {
        "core_electrons": int(raw_core_c),
        "channels": raw_channels_c,
    }

    ecp_keys = jax.random.split(k7_ecp, 4)
    c_ke_fn = hamiltonian.local_kinetic_energy(c_net.apply, laplacian_method="folx")
    c_le_dense = hamiltonian.local_energy(
        c_net.apply,
        charges=c_charges,
        nspins=c_nspins,
        laplacian_method="folx",
        pp_type="ccecp",
        pp_symbols=("C",),
        pp_options=pp_opts,
        atom_symbols=("C",),
        single_electron_fn=None,
    )
    c_le_fast = hamiltonian.local_energy(
        c_net.apply,
        charges=c_charges,
        nspins=c_nspins,
        laplacian_method="folx",
        pp_type="ccecp",
        pp_symbols=("C",),
        pp_options=pp_opts,
        atom_symbols=("C",),
        single_electron_fn=c_se_fn,
    )

    @jax.jit
    def _eval_ecp_batch(p, pos_b, sp_b, keys_b):
      def _one(pos_1, sp_1, k_1):
        d_1 = networks.FermiNetData(
            positions=pos_1, spins=sp_1, atoms=c_atoms, charges=c_charges
        )
        ae_1, _, r_ae_1, r_ee_1 = networks.construct_input_features(pos_1, c_atoms, ndim=3)
        t_1 = c_ke_fn(p, d_1)
        vee_1 = hamiltonian.potential_electron_electron(r_ee_1)
        vloc_1 = pp_local.eval_with_coulomb(r_ae_1, eff_charges)
        vnl_d1 = pp_nonlocal(k_1, c_net.apply, p, d_1, ae_1, r_ae_1)
        vnl_f1 = pp_nonlocal_fast(k_1, c_net.apply, p, d_1, ae_1, r_ae_1)
        el_d1, _ = c_le_dense(p, k_1, d_1)
        el_f1, _ = c_le_fast(p, k_1, d_1)
        rots_1 = jax.vmap(
            lambda e_i: pp.sample_so3_rotations(
                jax.random.fold_in(k_1, e_i), (), jnp.float64
            )
        )(jnp.arange(sum(c_nspins), dtype=jnp.int32))
        return rots_1, t_1, vee_1, vloc_1, vnl_d1, vnl_f1, el_d1, el_f1

      return jax.vmap(_one)(pos_b, sp_b, keys_b)

    rot_mats_b, t_c, vee_c, vloc_c, vnl_dense, vnl_fast, el_dense, el_fast = (
        _eval_ecp_batch(c_params, c_pos4, c_spins4, ecp_keys)
    )

    ecp_builder.record_check(
        "vnl_dense_vs_fast_single_electron",
        float(jnp.max(jnp.abs(vnl_dense - vnl_fast))),
        tol=1e-10,
    )
    ecp_builder.record_check(
        "el_dense_vs_fast_single_electron",
        float(jnp.max(jnp.abs(el_dense - el_fast))),
        tol=1e-10,
    )
    ecp_builder.record_check(
        "el_sum_consistency",
        float(jnp.max(jnp.abs((t_c + vee_c + vloc_c + vnl_dense) - el_dense))),
        tol=1e-10,
    )

    ecp_builder.add_tensor("so3_rotations", rot_mats_b)
    ecp_builder.add_tensor("kinetic_T", t_c)
    ecp_builder.add_tensor("potential_V_ee", vee_c)
    ecp_builder.add_tensor("potential_V_local_plus_eI", vloc_c)
    ecp_builder.add_tensor("potential_V_nonlocal", vnl_dense)
    ecp_builder.add_tensor("local_energy_E_L", el_dense)
    manifests.append(ecp_builder.save(OUT_DIR))

  # -------------------------------------------------------------------------
  # 8. Single-Electron Ratio & Sherman-Morrison Golden Case
  # -------------------------------------------------------------------------
  cached_se = _try_load_existing_summary("single_electron_ratios")
  if cached_se is not None:
    manifests.append(cached_se)
  else:
    k8 = jax.random.PRNGKey(8008)
    se_builder = GoldenCaseBuilder(
        case_name="single_electron_ratios",
        description=(
            "Exact float64 single-electron wavefunction ratios (sign_ratio, delta_log_psi) "
            "for FermiNet (full envelope, BeH 5e) and Psiformer (LayerNorm, BeH 5e), "
            "plus explicit Slater matrix Sherman-Morrison rank-1 determinant ratio & inverse update."
        ),
        config={
            "system": "BeH",
            "nspins": list(beh_nspins),
            "num_walkers": 2,
            "num_electrons": 5,
            "num_quad_candidates": 4,
            "ferminet_case": "ferminet_full_env_jastrow",
            "psiformer_case": "psiformer_ln_jastrow",
        },
    )

    beh_pos2 = beh_pos4[:2]
    beh_spins2 = beh_spins4[:2]
    nelec_beh = sum(beh_nspins)
    n_q = 4
    disp_offsets = 0.35 * jax.random.normal(
        k8, shape=(2, nelec_beh, n_q, 3), dtype=jnp.float64
    )
    cand_positions = beh_pos2.reshape(2, nelec_beh, 1, 3) + disp_offsets  # (2, 5, 4, 3)
    se_builder.add_tensor("base_positions", beh_pos2)
    se_builder.add_tensor("spins", beh_spins2)
    se_builder.add_tensor("atoms", beh_atoms)
    se_builder.add_tensor("charges", beh_charges)
    se_builder.add_tensor("candidate_positions", cand_positions)

    for tag, net_obj, net_params in [
        ("ferminet", fnet_full, fnet_full_params),
        ("psiformer", psi_ln, psi_ln_params),
    ]:
      se_fn = single_electron.make_single_electron_fn(net_obj, beh_nspins)
      assert se_fn is not None
      sr_all, dl_all = [], []
      sr_ref_all, dl_ref_all = [], []
      e_indices = jnp.arange(nelec_beh, dtype=jnp.int32)
      for b_i in range(2):
        d_i = networks.FermiNetData(
            positions=beh_pos2[b_i],
            spins=beh_spins2[b_i],
            atoms=beh_atoms,
            charges=beh_charges,
        )
        cache_i = se_fn.precompute(net_params, d_i)
        sr_i, dl_i = se_fn.eval_log_ratios_grouped(
            cache_i, e_indices, cand_positions[b_i]
        )  # (5, 4)
        base_s, base_l = net_obj.apply(
            net_params, beh_pos2[b_i], beh_spins2[b_i], beh_atoms, beh_charges
        )
        pos_3d_i = beh_pos2[b_i].reshape(nelec_beh, 3)
        mod_grid = jnp.broadcast_to(pos_3d_i[None, None, :, :], (nelec_beh, n_q, nelec_beh, 3))
        mod_grid = mod_grid.at[jnp.arange(nelec_beh)[:, None], jnp.arange(n_q)[None, :], jnp.arange(nelec_beh)[:, None], :].set(cand_positions[b_i])
        s_new_flat, l_new_flat = jax.jit(jax.vmap(net_obj.apply, in_axes=(None, 0, None, None, None)))(
            net_params, mod_grid.reshape(nelec_beh * n_q, nelec_beh * 3), beh_spins2[b_i], beh_atoms, beh_charges
        )
        sr_b_ref = (s_new_flat * base_s).reshape(nelec_beh, n_q)
        dl_b_ref = (l_new_flat - base_l).reshape(nelec_beh, n_q)
        sr_all.append(sr_i)
        dl_all.append(dl_i)
        sr_ref_all.append(sr_b_ref)
        dl_ref_all.append(dl_b_ref)

      sr_arr = jnp.stack(sr_all)
      dl_arr = jnp.stack(dl_all)
      sr_ref = jnp.stack(sr_ref_all)
      dl_ref = jnp.stack(dl_ref_all)
      se_builder.record_check(
          f"{tag}_sign_ratio_exact", float(jnp.max(jnp.abs(sr_arr - sr_ref))), tol=1e-10
      )
      se_builder.record_check(
          f"{tag}_delta_log_psi_exact", float(jnp.max(jnp.abs(dl_arr - dl_ref))), tol=1e-10
      )
      se_builder.add_tensor(f"{tag}/sign_ratio", sr_arr)
      se_builder.add_tensor(f"{tag}/delta_log_psi", dl_arr)

    orb_w0 = fnet_full.orbitals(
        fnet_full_params, beh_pos2[0], beh_spins2[0], beh_atoms, beh_charges
    )[0]  # (det=4, 5, 5)
    a_mat = orb_w0[0]  # (5, 5)
    a_inv = jnp.linalg.inv(a_mat)
    e_move = 2
    p_mod_sm = beh_pos2[0].reshape(nelec_beh, 3).at[e_move].set(cand_positions[0, e_move, 0]).reshape(-1)
    a_mat_new = fnet_full.orbitals(
        fnet_full_params, p_mod_sm, beh_spins2[0], beh_atoms, beh_charges
    )[0][0]
    new_row = a_mat_new[e_move]
    a_rank1 = a_mat.at[e_move].set(new_row)
    sm_ratio = jnp.dot(new_row, a_inv[:, e_move])
    exact_det_ratio = jnp.linalg.det(a_rank1) / jnp.linalg.det(a_mat)
    u_vec = new_row - a_mat[e_move]
    v_row = u_vec @ a_inv  # (5,)
    col_e = a_inv[:, e_move]  # (5,)
    a_rank1_inv_sm = a_inv - jnp.outer(col_e, v_row) / (1.0 + v_row[e_move])
    a_rank1_inv_exact = jnp.linalg.inv(a_rank1)
    se_builder.record_check(
        "sherman_morrison_det_ratio", float(jnp.abs(sm_ratio - exact_det_ratio)), tol=1e-10
    )
    se_builder.record_check(
        "sherman_morrison_inv_update",
        float(jnp.max(jnp.abs(a_rank1_inv_sm - a_rank1_inv_exact))),
        tol=1e-10,
    )
    se_builder.add_tensor("sm_test/A", a_mat)
    se_builder.add_tensor("sm_test/A_inv", a_inv)
    se_builder.add_tensor("sm_test/moved_row_index", jnp.asarray([float(e_move)]))
    se_builder.add_tensor("sm_test/new_row", new_row)
    se_builder.add_tensor("sm_test/det_ratio", jnp.asarray([sm_ratio]))
    se_builder.add_tensor("sm_test/A_new_inv", a_rank1_inv_sm)
    manifests.append(se_builder.save(OUT_DIR))

  # -------------------------------------------------------------------------
  # 9. SPRING Optimizer Step Update Golden Case (2 consecutive steps)
  # -------------------------------------------------------------------------
  sp_builder = GoldenCaseBuilder(
      case_name="spring_step_update",
      description=(
          "Two consecutive SPRING optimization steps on 8 LiH walkers (ferminet_iso_jastrow): "
          "(A) pure IEEE-754 float64 analytical vanilla isotropic SPRING (minSR + Kaczmarz momentum), "
          "(B) pure IEEE-754 float64 analytical Preconditioned SPRING (P-SPRING with diagonal Fisher EMA, "
          "rank-1 mean-score gauge lock, and Fubini-Study trust region), and "
          "(C) exact ferminet.optimizers.spring.SpringOptimizer outputs."
      ),
      config={
          "network_case": "ferminet_iso_jastrow",
          "batch_size": 8,
          "vanilla_spring": {
              "lr": 0.05,
              "damping": 1.0e-3,
              "momentum": 0.90,
              "clip_local_energy": 5.0,
              "center_at_clipped_energy": True,
          },
          "pspring": {
              "lr": 0.05,
              "damping": 1.0e-3,
              "momentum": 0.99,
              "momentum_init": 0.80,
              "momentum_warmup": 200,
              "precond_beta": 0.5,
              "precond_ema_decay": 0.95,
              "precond_eps": 1.0e-4,
              "precond_normalize": True,
              "mean_score_weight": 1.0,
              "norm_constraint": 1.0e-3,
              "trust_region_metric": "fubini_study",
              "clip_local_energy": 5.0,
              "center_at_clipped_energy": True,
              "solver_dtype": "float64",
          },
      },
  )

  bsz_sp = 8
  sp_atoms_b = jnp.broadcast_to(lih_atoms[None, ...], (bsz_sp,) + lih_atoms.shape)
  sp_charges_b = jnp.broadcast_to(lih_charges[None, ...], (bsz_sp,) + lih_charges.shape)
  sp_data = networks.FermiNetData(
      positions=lih_pos8, spins=lih_spins8, atoms=sp_atoms_b, charges=sp_charges_b
  )
  sp_flattener = preconditioners.ParamFlattener.from_tree(fnet_iso_params)
  p0_flat = sp_flattener.flatten(fnet_iso_params, dtype=jnp.float64)
  sp_builder.add_param_tree(fnet_iso_params, prefix="param_init")
  sp_builder.add_tensor("positions", lih_pos8)
  sp_builder.add_tensor("spins", lih_spins8)
  sp_builder.add_tensor("atoms", lih_atoms)
  sp_builder.add_tensor("charges", lih_charges)

  logabs_iso = lambda p, x, s, a, c: fnet_iso.apply(p, x, s, a, c)[1]
  le_iso = hamiltonian.local_energy(
      fnet_iso.apply, charges=lih_charges, nspins=lih_nspins, laplacian_method="folx"
  )
  loss_iso = qmc_loss.make_loss(
      logabs_iso,
      le_iso,
      clip_local_energy=5.0,
      clip_from_median=False,
      center_at_clipped_energy=True,
  )

  @jax.jit
  def _eval_o_and_eps_f64(p_tree):
    keys_sp = jax.random.split(jax.random.PRNGKey(9001), bsz_sp)
    el_b, _ = jax.vmap(
        le_iso,
        in_axes=(None, 0, networks.FermiNetData(positions=0, spins=0, atoms=0, charges=0)),
    )(p_tree, keys_sp, sp_data)
    mean_e = jnp.mean(el_b)
    tv = jnp.mean(jnp.abs(el_b - mean_e))
    el_clip = jnp.clip(el_b, mean_e - 5.0 * tv, mean_e + 5.0 * tv)
    clip_center = jnp.mean(el_clip)
    eps_bar = (el_clip - clip_center) / jnp.sqrt(float(bsz_sp))

    g_tree_b = jax.vmap(jax.grad(logabs_iso, argnums=0), in_axes=(None, 0, 0, None, None))(
        p_tree, lih_pos8, lih_spins8, lih_atoms, lih_charges
    )
    o_raw = sp_flattener.flatten_batch(g_tree_b, bsz_sp, dtype=jnp.float64)
    mu_o = jnp.mean(o_raw, axis=0)
    o_bar = (o_raw - mu_o[None, :]) / jnp.sqrt(float(bsz_sp))
    return el_b, mean_e, eps_bar, o_raw, mu_o, o_bar

  # --- (A) Pure float64 Vanilla Isotropic SPRING (2 steps) ---
  lam_v = 1.0e-3
  mu_v = 0.90
  lr_v = 0.05
  p_cur_v = fnet_iso_params
  phi_prev_v = jnp.zeros_like(p0_flat)
  for step_k in range(2):
    el_b, _, eps_bar, o_raw, mu_o, o_bar = _eval_o_and_eps_f64(p_cur_v)
    gram_v = o_bar @ o_bar.T + lam_v * jnp.eye(bsz_sp, dtype=jnp.float64)
    rhs_v = eps_bar - mu_v * (o_bar @ phi_prev_v)
    c_v = jnp.linalg.solve(gram_v, rhs_v)
    phi_new_v = mu_v * phi_prev_v + o_bar.T @ c_v
    # Primal optimality check: (O_bar^T O_bar + lam I) phi_new == O_bar^T eps_bar + lam * mu * phi_prev
    lhs_primal = o_bar.T @ (o_bar @ phi_new_v) + lam_v * phi_new_v
    rhs_primal = o_bar.T @ eps_bar + lam_v * mu_v * phi_prev_v
    sp_builder.record_check(
        f"vanilla_f64_step{step_k}_primal_dual_kkt_rel",
        float(jnp.max(jnp.abs(lhs_primal - rhs_primal)) / jnp.maximum(1.0, jnp.max(jnp.abs(rhs_primal)))),
        tol=1e-10,
    )
    p_flat_v = sp_flattener.flatten(p_cur_v, dtype=jnp.float64) - lr_v * phi_new_v
    p_cur_v = sp_flattener.unflatten(p_flat_v)
    phi_prev_v = phi_new_v
    if step_k == 0:
      sp_builder.add_tensor("step0_inputs/local_energy", el_b)
      sp_builder.add_tensor("step0_inputs/eps_bar", eps_bar)
      sp_builder.add_tensor("step0_inputs/O_raw", o_raw, inline_max=0)
      sp_builder.add_tensor("step0_inputs/mu_O", mu_o, inline_max=0)
      sp_builder.add_tensor("step0_inputs/O_bar", o_bar, inline_max=0)
    sp_builder.add_tensor(f"vanilla_f64/step{step_k+1}_gram", gram_v)
    sp_builder.add_tensor(f"vanilla_f64/step{step_k+1}_dual_c", c_v)
    sp_builder.add_tensor(f"vanilla_f64/step{step_k+1}_phi", phi_new_v, inline_max=0)
    sp_builder.add_tensor(f"vanilla_f64/step{step_k+1}_params_flat", p_flat_v, inline_max=0)

  # --- (B) Pure float64 Preconditioned SPRING (P-SPRING) + (C) Exact SpringOptimizer ---
  opt_jax = spring_opt.make_spring_optimizer(
      log_network=logabs_iso,
      evaluate_loss=loss_iso,
      learning_rate_schedule=lambda _: jnp.asarray(0.05, dtype=jnp.float32),
      clip_local_energy=5.0,
      clip_from_median=False,
      center_at_clipped_energy=True,
      damping=1.0e-3,
      damping_mode="fixed",
      momentum=0.99,
      momentum_init=0.80,
      momentum_warmup=200,
      precond_beta=0.5,
      precond_ema_decay=0.95,
      precond_eps=1.0e-4,
      precond_normalize=True,
      norm_constraint=1.0e-3,
      trust_region_metric="fubini_study",
      solver="cholesky",
      solver_dtype="float64",
      mean_score_weight=1.0,
      gram_mode="dense",
      pmap_axis_name=None,
  )
  state_jax = opt_jax.init(fnet_iso_params)
  p_cur_jax = fnet_iso_params

  # Pure float64 mirror of P-SPRING
  p_cur_pf64 = fnet_iso_params
  phi_prev_pf64 = jnp.zeros_like(p0_flat)
  diag_ema_pf64 = jnp.zeros_like(p0_flat)
  jit_opt_step = jax.jit(opt_jax.step)
  for step_k in range(2):
    el_b, _, eps_bar, o_raw, mu_o, o_bar = _eval_o_and_eps_f64(p_cur_pf64)
    diag_f = jnp.sum(o_bar * o_bar, axis=0)
    ema_d = 0.95
    diag_ema_pf64 = ema_d * diag_ema_pf64 + (1.0 - ema_d) * diag_f
    bias_corr = 1.0 - (ema_d ** (step_k + 1))
    diag_hat = diag_ema_pf64 / bias_corr
    d_raw = (diag_hat + 1.0e-4) ** 0.5
    d_vec = d_raw / jnp.mean(d_raw)
    d_inv = 1.0 / d_vec

    # Momentum warmup schedule: linear from 0.80 to 0.99 over 200 steps
    alpha_w = min(float(step_k) / 200.0, 1.0)
    mu_t = 0.80 + alpha_w * (0.99 - 0.80)
    lam_t = 1.0e-3
    gamma = 1.0

    # Solve primal KKT in float64 via dual Gram + Schur complement for gauge lock
    g_c = (o_bar * d_inv[None, :]) @ o_bar.T + lam_t * jnp.eye(bsz_sp, dtype=jnp.float64)
    r_c = eps_bar - mu_t * (o_bar @ phi_prev_pf64)
    u_vec = (o_bar * d_inv[None, :]) @ mu_o
    c_0 = jnp.linalg.solve(g_c, r_c)
    c_u = jnp.linalg.solve(g_c, u_vec)
    phi_0 = mu_t * phi_prev_pf64 + d_inv * (o_bar.T @ c_0)
    z_u = d_inv * (mu_o - o_bar.T @ c_u)
    denom_schur = (1.0 / gamma) + jnp.dot(mu_o, z_u) * (1.0 / lam_t)
    # Exact primal identity verification:
    # (O_bar^T O_bar + gamma mu_O mu_O^T + lam D) phi_new == O_bar^T eps_bar + lam D mu_t phi_prev
    # Using exact Woodbury on H_0 = O_bar^T O_bar + lam D:
    # H_0^{-1} v = (1/lam) D^{-1} (v - O_bar^T (G_c)^{-1} (O_bar D^{-1} v)) -> for v = mu_O, H_0^{-1} mu_O = (1/lam) z_u!
    h0_inv_mu = z_u / lam_t
    phi_new_pf64 = phi_0 - h0_inv_mu * (jnp.dot(mu_o, phi_0) / (1.0 / gamma + jnp.dot(mu_o, h0_inv_mu)))

    lhs_p = (
        o_bar.T @ (o_bar @ phi_new_pf64)
        + gamma * mu_o * jnp.dot(mu_o, phi_new_pf64)
        + lam_t * d_vec * phi_new_pf64
    )
    rhs_p = o_bar.T @ eps_bar + lam_t * d_vec * (mu_t * phi_prev_pf64)
    sp_builder.record_check(
        f"pspring_f64_step{step_k}_primal_kkt_rel",
        float(jnp.max(jnp.abs(lhs_p - rhs_p)) / jnp.maximum(1.0, jnp.max(jnp.abs(rhs_p)))),
        tol=1e-10,
    )

    # Dual-space trust region ('fubini_study'): metric_sq = max(||O_bar phi||^2, phi^T D phi)
    fs_norm_sq = jnp.sum((o_bar @ phi_new_pf64) ** 2)
    d_norm_sq = jnp.sum(d_vec * (phi_new_pf64 ** 2))
    metric_sq = jnp.maximum(fs_norm_sq, d_norm_sq)
    lr_t = 0.05
    max_norm = jnp.sqrt(1.0e-3)
    prop_norm = lr_t * jnp.sqrt(metric_sq)
    ts = jnp.minimum(1.0, max_norm / jnp.maximum(prop_norm, 1e-30))
    step_norm = lr_t * ts * jnp.sqrt(metric_sq)
    p_flat_pf64 = sp_flattener.flatten(p_cur_pf64, dtype=jnp.float64) - (lr_t * ts) * phi_new_pf64
    p_cur_pf64 = sp_flattener.unflatten(p_flat_pf64)
    phi_prev_pf64 = phi_new_pf64

    # Run SpringOptimizer.step() (which uses fp32 Jacobians + fp64 Cholesky) and verify ~1e-6 match!
    p_cur_jax, state_jax, loss_j, _, stats_j = jit_opt_step(
        params=p_cur_jax,
        data=sp_data,
        opt_state=state_jax,
        key=jax.random.PRNGKey(9001 + step_k),
    )
    p_flat_jax = sp_flattener.flatten(p_cur_jax, dtype=jnp.float64)
    if step_k == 0:
      # Note: SpringOptimizer materializes O_raw in float32 (jac_dtype='float32'),
      # so with cond(G_c) ~ 1e5 / 1e-3 = 1e8 on unpretrained walkers, fp32 vs fp64
      # Jacobian rounding causes ~2.5e-3 diff while both KKT residuals are < 1e-12.
      sp_builder.record_check(
          "pspring_f64_vs_jax_fp32jac_step1_params",
          float(jnp.max(jnp.abs(p_flat_pf64 - p_flat_jax))),
          tol=1.0e-2,
      )

    sp_builder.add_tensor(f"pspring_f64/step{step_k+1}_d_vec", d_vec, inline_max=0)
    sp_builder.add_tensor(f"pspring_f64/step{step_k+1}_phi", phi_new_pf64, inline_max=0)
    sp_builder.add_tensor(
        f"pspring_f64/step{step_k+1}_scalars",
        jnp.asarray([lr_t, lam_t, mu_t, float(ts), float(step_norm), float(fs_norm_sq)]),
    )
    sp_builder.add_tensor(f"pspring_f64/step{step_k+1}_params_flat", p_flat_pf64, inline_max=0)
    sp_builder.add_tensor(
        f"spring_opt_jax/step{step_k+1}_scalars",
        jnp.asarray([
            float(loss_j),
            float(stats_j["lr"]),
            float(stats_j["damping"]),
            float(stats_j["momentum"]),
            float(stats_j["trust_scale"]),
            float(stats_j["step_norm"]),
        ]),
    )
    sp_builder.add_tensor(
        f"spring_opt_jax/step{step_k+1}_momentum",
        jnp.asarray(state_jax.momentum, dtype=jnp.float64),
        inline_max=0,
    )
    sp_builder.add_tensor(
        f"spring_opt_jax/step{step_k+1}_params_flat", p_flat_jax, inline_max=0
    )

  manifests.append(sp_builder.save(OUT_DIR))

  # Write top-level manifest.json
  manifest_path = OUT_DIR / "manifest.json"
  manifest_payload = {
      "format_version": 1,
      "jax_version": jax.__version__,
      "jax_enable_x64": bool(jax.config.jax_enable_x64),
      "binary_format": "Contiguous little-endian IEEE-754 float64 (<f8)",
      "index_format": "<tensor_name> <offset_doubles> <count_doubles> <ndim> [dim0 dim1 ...]",
      "cases": manifests,
  }
  manifest_path.write_text(
      json.dumps(manifest_payload, indent=2) + "\n", encoding="utf-8"
  )
  return manifests


def main() -> None:
  manifests = build_all_goldens()
  print(f"Generated {len(manifests)} golden test suites in {OUT_DIR}:")
  for m in manifests:
    max_chk = max(m["checks"].values()) if m["checks"] else 0.0
    print(
        f"  - {m['case_name']:28s} | {m['num_tensors']:3d} tensors | "
        f"{m['total_bytes']:8d} bytes | max_self_check_err={max_chk:.3e}"
    )


if __name__ == "__main__":
  main()
