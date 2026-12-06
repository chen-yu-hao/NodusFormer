#!/usr/bin/env python3
"""Head-to-head C++ CUDA (ferminet_cpp) vs JAX CUDA (ferminet + folx) benchmark & parity on RTX 4090."""

from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path
import sys
import tempfile
import time
from typing import Any, Callable, Dict, List

REPO_ROOT = Path(__file__).resolve().parents[2]
FERMINET_ROOT = os.environ.get("FERMINET_JAX_ROOT", str(REPO_ROOT.parent / "ferminet"))
CPP_CUDA_PY = os.environ.get("FERMINET_CPP_CUDA_PY", str(REPO_ROOT / "build_cuda" / "python"))
CACHE = Path(os.environ.get("FERMINET_H2H_CACHE", str(Path(tempfile.gettempdir()) / "h2h_gpu_cache")))

SYSTEMS: Dict[str, Dict[str, Any]] = {
    "He": dict(atoms=[[0.0, 0.0, 0.0]], z=[2], sym=["He"], nspins=(1, 1), pp=""),
    "Be": dict(atoms=[[0.0, 0.0, 0.0]], z=[4], sym=["Be"], nspins=(2, 2), pp=""),
    "C": dict(atoms=[[0.0, 0.0, 0.0]], z=[6], sym=["C"], nspins=(4, 2), pp=""),
    "C_ccecp": dict(atoms=[[0.0, 0.0, 0.0]], z=[6], sym=["C"], nspins=(3, 1), pp="ccecp"),
    "CH4": dict(
        atoms=[[0.0, 0.0, 0.0], [1.18886, 1.18886, 1.18886], [-1.18886, -1.18886, 1.18886],
               [1.18886, -1.18886, -1.18886], [-1.18886, 1.18886, -1.18886]],
        z=[6, 1, 1, 1, 1], sym=["C", "H", "H", "H", "H"], nspins=(5, 5), pp=""),
    "N2": dict(atoms=[[-1.0676745, 0.0, 0.0], [1.0676745, 0.0, 0.0]], z=[7, 7], sym=["N", "N"],
               nspins=(7, 7), pp=""),
    "C2H4": dict(
        atoms=[[0.0, 0.0, -1.265], [0.0, 0.0, +1.265],
               [0.0, +1.745, -2.329], [0.0, -1.745, -2.329],
               [0.0, +1.745, +2.329], [0.0, -1.745, +2.329]],
        z=[6, 6, 1, 1, 1, 1], sym=["C", "C", "H", "H", "H", "H"], nspins=(8, 8), pp=""),
}


def make_walkers_np(spec: Dict[str, Any], batch: int, seed: int = 12345):
  import numpy as np
  rng = np.random.default_rng(seed + batch)
  atoms = np.asarray(spec["atoms"], dtype=np.float64)
  ne = sum(spec["nspins"])
  natoms = atoms.shape[0]
  anchors = np.stack([atoms[i % natoms] for i in range(ne)], axis=0)  # [ne, 3]
  # Well-separated physical electron cloud around nuclei so random walkers avoid exact coalescences
  pos = anchors[None, :, :] + 0.65 * rng.standard_normal((batch, ne, 3))
  return np.ascontiguousarray(pos.reshape(batch, ne * 3), dtype=np.float64)


def median_time(call: Callable[[], Any], reps: int, stateful: bool = False) -> Dict[str, float]:
  import numpy as np
  t0 = time.perf_counter()
  call()
  first = (time.perf_counter() - t0) * 1e3
  extra_warmup = 0.0
  if stateful:
    tw = time.perf_counter()
    call()
    extra_warmup = (time.perf_counter() - tw) * 1e3
  t1 = time.perf_counter()
  call()
  probe = (time.perf_counter() - t1) * 1e3
  eff_reps = 1 if probe > 5000.0 else (2 if probe > 1200.0 else (3 if probe > 250.0 else reps))
  ts = [probe]
  for _ in range(eff_reps - 1):
    t = time.perf_counter()
    call()
    ts.append((time.perf_counter() - t) * 1e3)
  a = np.asarray(ts)
  med = float(np.median(a))
  jit_ms = max(0.0, first - med) + (max(0.0, extra_warmup - med) if stateful and extra_warmup > 2.0 * med else 0.0)
  return dict(first_call_ms=round(first, 2), jit_or_warmup_ms=round(jit_ms, 2),
              median_ms=round(med, 3), min_ms=round(float(a.min()), 3), std_ms=round(float(a.std()), 3),
              reps=int(len(ts)))


def reps_for(stage: str, batch: int) -> int:
  if stage.startswith("train"):
    return 4 if batch <= 1024 else 2
  return 7 if batch <= 1024 else 4


def is_oom(exc: BaseException) -> bool:
  s = str(exc).lower()
  return any(k in s for k in ("resource_exhausted", "out of memory", "oom", "alloc", "cudamalloc"))


# =============================================================================
# JAX CUDA side
# =============================================================================
def run_jax(a: argparse.Namespace) -> List[Dict[str, Any]]:
  os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
  os.environ.setdefault("JAX_DEFAULT_MATMUL_PRECISION", "highest")
  sys.path.insert(0, FERMINET_ROOT)
  import jax
  use_x64 = (a.precision == "fp64")
  jax.config.update("jax_enable_x64", use_x64)
  jax.config.update("jax_default_matmul_precision", "tensorfloat32" if a.precision == "tf32" else "highest")
  import jax.numpy as jnp
  import kfac_jax
  import numpy as np
  import optax
  from ferminet import constants, curvature_tags_and_blocks, envelopes, hamiltonian
  from ferminet import loss as qmc_loss
  from ferminet import mcmc, networks, psiformer, single_electron
  from ferminet import pseudopotential as pp
  from ferminet import samplers as qmc_samplers
  from ferminet import train as fn_train
  from ferminet.optimizers import preconditioners
  from ferminet.optimizers import spring as spring_opt

  dtype = jnp.float64 if use_x64 else jnp.float32
  spec = SYSTEMS[a.system]
  nspins = tuple(spec["nspins"])
  ne = sum(nspins)
  B = a.batch
  natoms = len(spec["atoms"])
  atoms = jnp.asarray(spec["atoms"], dtype=dtype)
  charges = jnp.asarray([float(z) for z in spec["z"]], dtype=dtype)

  if a.arch == "ferminet":
    feat = networks.make_ferminet_features(natoms=natoms, nspins=nspins, ndim=3, rescale_inputs=False)
    net = networks.make_fermi_net(
        nspins=nspins, charges=charges, ndim=3, determinants=16,
        envelope=envelopes.make_isotropic_envelope(), feature_layer=feat, jastrow="simple_ee",
        bias_orbitals=False, full_det=True, rescale_inputs=False,
        hidden_dims=((256, 32), (256, 32), (256, 32), (256, 32)))
  else:
    feat = networks.make_ferminet_features(natoms=natoms, nspins=nspins, ndim=3, rescale_inputs=True)
    net = psiformer.make_fermi_net(
        nspins=nspins, charges=charges, ndim=3, determinants=16,
        envelope=envelopes.make_isotropic_envelope(), feature_layer=feat, jastrow="simple_ee",
        bias_orbitals=False, rescale_inputs=True, num_layers=4, num_heads=4, heads_dim=64,
        mlp_hidden_dims=(256,), use_layer_norm=True, tf32=(a.precision == "tf32"))

  CACHE.mkdir(parents=True, exist_ok=True)
  ref_param_file = CACHE / f"{a.system}_{a.arch}_params.npy"
  params_init = net.init(jax.random.PRNGKey(42))
  flat = preconditioners.ParamFlattener.from_tree(params_init)
  P = flat.total_params
  if use_x64 or not ref_param_file.exists():
    pj_f64 = np.asarray(flat.flatten(params_init, dtype=dtype), dtype=np.float64)
    if use_x64 or not ref_param_file.exists():
      np.save(ref_param_file, pj_f64)
  else:
    pj_f64 = np.load(ref_param_file)
  params = flat.unflatten(jnp.asarray(pj_f64, dtype=dtype))

  pos_np = make_walkers_np(spec, B)
  pos = jnp.asarray(pos_np, dtype=dtype)
  spins1 = jnp.concatenate([jnp.ones((nspins[0],), dtype=dtype), -jnp.ones((nspins[1],), dtype=dtype)])
  spins = jnp.broadcast_to(spins1[None], (B, ne)).copy()
  batoms = jnp.broadcast_to(atoms[None], (B,) + atoms.shape).copy()
  bch = jnp.broadcast_to(charges[None], (B,) + charges.shape).copy()
  data = networks.FermiNetData(positions=pos, spins=spins, atoms=batoms, charges=bch)
  axes = networks.FermiNetData(positions=0, spins=0, atoms=0, charges=0)
  keys = jax.random.split(jax.random.PRNGKey(999), B)
  logabs = lambda p, x, s, at, c: net.apply(p, x, s, at, c)[1]

  rows: List[Dict[str, Any]] = []
  dev_str = str(jax.devices()[0])
  base = dict(side="jax", backend="cuda", device=dev_str, precision=a.precision,
              system=a.system, arch=a.arch, batch=B, nelec=ne, num_params=int(P))

  def rec(stage: str, t: Dict[str, Any], **kw):
    r = dict(base, stage=stage, **t, **kw)
    if "median_ms" in t and t["median_ms"] > 0:
      r["walkers_per_sec"] = round(B / (t["median_ms"] * 1e-3), 1)
    rows.append(r)
    print(json.dumps(r), flush=True)

  def block(x):
    jax.tree_util.tree_map(lambda l: l.block_until_ready() if hasattr(l, "block_until_ready") else l, x)
    return x

  stages = set(a.stages.split(","))
  npar = min(B, 32)
  sgn_par = lp_par = el_par = None

  # ---- (a) Forward
  if "forward" in stages or "parity" in stages:
    try:
      fwd = jax.jit(jax.vmap(net.apply, in_axes=(None, 0, 0, 0, 0)))
      if "forward" in stages:
        rec("forward", median_time(lambda: block(fwd(params, pos, spins, batoms, bch)), reps_for("f", B)))
      if "parity" in stages:
        s_all, l_all = block(fwd(params, pos, spins, batoms, bch))
        sgn_par = np.asarray(s_all[:npar], dtype=np.float64)
        lp_par = np.asarray(l_all[:npar], dtype=np.float64)
      del fwd
    except Exception as exc:
      if "forward" in stages:
        rec("forward", dict(status="OOM" if is_oom(exc) else "ERR", error=str(exc)[:160]))
    gc.collect()
    jax.clear_caches()

  # ---- (b) Local energy
  if "energy" in stages or ("parity" in stages and not spec["pp"]):
    if not spec["pp"]:
      try:
        le_f = hamiltonian.local_energy(net.apply, charges=charges, nspins=nspins, laplacian_method="folx")
        j = jax.jit(jax.vmap(le_f, in_axes=(None, 0, axes)))
        if "energy" in stages:
          rec("local_energy", median_time(lambda: block(j(params, keys, data)), reps_for("e", B)), variant="folx")
        if "parity" in stages:
          el_all = block(j(params, keys, data))[0]
          el_par = np.asarray(el_all[:npar], dtype=np.float64)
        del j, le_f
      except Exception as exc:
        if "energy" in stages:
          rec("local_energy", dict(status="OOM" if is_oom(exc) else "ERR", error=str(exc)[:160]), variant="folx")
      gc.collect()
      jax.clear_caches()
    elif "energy" in stages:
      se_fn = single_electron.make_single_electron_fn(net, nspins)
      for fast in (True, False):
        try:
          opts = pp.PPOptions()
          le = hamiltonian.local_energy(
              net.apply, charges=charges, nspins=nspins, laplacian_method="folx",
              pp_type=spec["pp"], pp_symbols=tuple(dict.fromkeys(spec["sym"])), pp_options=opts,
              atom_symbols=tuple(spec["sym"]), single_electron_fn=se_fn if fast else None)
          j = jax.jit(jax.vmap(le, in_axes=(None, 0, axes)))
          rec("local_energy", median_time(lambda: block(j(params, keys, data)), reps_for("e", B)),
              variant=f"folx+ccecp(fast_se={fast})")
          del j, le
        except Exception as exc:
          rec("local_energy", dict(status="OOM" if is_oom(exc) else "ERR", error=str(exc)[:160]),
              variant=f"folx+ccecp(fast_se={fast})")
        gc.collect()
        jax.clear_caches()

  # ---- Parity reference export (reuses sgn_par, lp_par, el_par from B-sized forward/energy!)
  if "parity" in stages and sgn_par is not None:
    def jet1(x, s):
      out = __import__("folx").forward_laplacian(
          lambda r: net.apply(params, r, s, atoms, charges),
          sparsity_threshold=6 if x.shape[-1] > 6 else 0)(x)
      return out[1].jacobian.dense_array, out[1].laplacian

    g, lap = block(jax.jit(jax.vmap(jet1))(pos[:npar], spins[:npar]))
    extra = dict(grad_r=np.asarray(g, dtype=np.float64), lap_r=np.asarray(lap, dtype=np.float64))
    if el_par is not None:
      extra["e_l"] = el_par
    np.savez(CACHE / f"{a.system}_{a.arch}_{a.precision}_B{B}.npz",
             params_flat=pj_f64, positions=pos_np[:npar],
             sign=sgn_par, log_psi=lp_par, npar=npar, **extra)
    del g, lap
    gc.collect()
    jax.clear_caches()

  # ---- (c) MCMC (10-step RWMH & 10-step UNR-MALA)
  batch_net = jax.vmap(logabs, in_axes=(None, 0, 0, 0, 0))
  if "mcmc" in stages:
    w = jnp.asarray(0.02, dtype=dtype)
    k = jax.random.PRNGKey(7)
    try:
      m10 = jax.jit(mcmc.make_mcmc_step(batch_net, B, steps=10, atoms=None, blocks=1))
      rec("mcmc_rwmh_10steps", median_time(lambda: block(m10(params, data, k, w)), reps_for("m", B)))
      del m10
    except Exception as exc:
      rec("mcmc_rwmh_10steps", dict(status="OOM" if is_oom(exc) else "ERR", error=str(exc)[:160]))
    gc.collect()
    jax.clear_caches()

    if a.mala:
      try:
        sm = qmc_samplers.make_sampler_step(
            logabs, B, kernel="unr_mala", steps=10, atoms=atoms, charges=charges,
            adapt_mode="none", smc_enabled=False, compute_diagnostics=False, pmap_axis_name=None)
        stm = qmc_samplers.init_sampler_state(B, move_width=0.02)
        jsm = jax.jit(sm)
        rec("mcmc_unr_mala_10steps", median_time(lambda: block(jsm(params, data, stm, k)), reps_for("m", B)))
        del jsm, sm, stm
      except Exception as exc:
        rec("mcmc_unr_mala_10steps", dict(status="OOM" if is_oom(exc) else "ERR", error=str(exc)[:160]))
      gc.collect()
      jax.clear_caches()

  # ---- (d) Full training steps
  if "train" in stages and a.optimizers:
    lr_sched = lambda t: jnp.asarray(0.05, dtype=dtype) / (1.0 + t / 10000.0)
    if not spec["pp"]:
      le_f = hamiltonian.local_energy(net.apply, charges=charges, nspins=nspins, laplacian_method="folx")
    else:
      se_fn = single_electron.make_single_electron_fn(net, nspins)
      le_f = hamiltonian.local_energy(
          net.apply, charges=charges, nspins=nspins, laplacian_method="folx",
          pp_type=spec["pp"], pp_symbols=tuple(dict.fromkeys(spec["sym"])), pp_options=pp.PPOptions(),
          atom_symbols=tuple(spec["sym"]), single_electron_fn=se_fn)
    ev_loss = qmc_loss.make_loss(logabs, le_f, clip_local_energy=5.0, clip_from_median=False,
                                 center_at_clipped_energy=True)
    mstep = mcmc.make_mcmc_step(batch_net, B, steps=10, atoms=None, blocks=1)
    rep = kfac_jax.utils.replicate_all_local_devices
    bcast = jax.pmap(lambda x: x)
    width = rep(jnp.asarray(0.02, dtype=dtype))

    for opt_name in [x for x in a.optimizers.split(",") if x]:
      try:
        d = networks.FermiNetData(positions=bcast(pos[None]), spins=bcast(spins[None]),
                                  atoms=rep(batoms), charges=rep(bch))
        p_rep = rep(params)
        skey = kfac_jax.utils.make_different_rng_key_on_all_devices(jax.random.PRNGKey(3))
        if opt_name == "adam":
          tx = optax.adam(learning_rate=lr_sched)
          ost = jax.pmap(tx.init)(p_rep)
          step = fn_train.make_training_step(mstep, fn_train.make_opt_update_step(ev_loss, tx))
        elif opt_name == "kfac":
          tx = kfac_jax.Optimizer(
              jax.value_and_grad(ev_loss, argnums=0, has_aux=True), l2_reg=0.0, norm_constraint=1e-3,
              value_func_has_aux=True, value_func_has_rng=True, learning_rate_schedule=lr_sched,
              curvature_ema=0.95, inverse_update_period=1, min_damping=1e-4, num_burnin_steps=0,
              register_only_generic=False, estimation_mode="fisher_exact", multi_device=True,
              pmap_axis_name=constants.PMAP_AXIS_NAME,
              auto_register_kwargs=dict(graph_patterns=curvature_tags_and_blocks.GRAPH_PATTERNS))
          skey, sub = kfac_jax.utils.p_split(skey)
          ost = tx.init(p_rep, sub, d)
          step = fn_train.make_kfac_training_step(mstep, 1e-3, tx)
        elif opt_name == "spring":
          tx = spring_opt.make_spring_optimizer(
              logabs, ev_loss, lr_sched,
              solver_dtype="float64" if use_x64 else "float32")
          ost = constants.pmap(tx.init)(p_rep)
          step = fn_train.make_spring_legacy_training_step(mstep, tx)
        else:
          raise ValueError(opt_name)
        carry = dict(d=d, p=p_rep, s=ost, k=skey)

        def one():
          carry["k"], sub = kfac_jax.utils.p_split(carry["k"])
          out = step(carry["d"], carry["p"], carry["s"], sub, width)
          carry["d"], carry["p"], carry["s"] = out[0], out[1], out[2]
          block(out[3])
          return out

        rec(f"train_step_{opt_name}", median_time(one, reps_for("train", B), stateful=True),
            mcmc_steps=10, laplacian="folx")
        del step, ost, tx, carry, d, p_rep
      except Exception as exc:
        rec(f"train_step_{opt_name}", dict(status="OOM" if is_oom(exc) else "ERR", error=str(exc)[:160]),
            mcmc_steps=10, laplacian="folx")
      gc.collect()
      jax.clear_caches()
  return rows


# =============================================================================
# C++ CUDA side
# =============================================================================
def make_cpp_config_json(spec: Dict[str, Any], arch: str, batch: int, optimizer: str,
                         mcmc_kernel: str = "legacy") -> str:
  mol = [
      dict(symbol=s, atomic_number=int(z), charge=float(z), core_electrons=0, coords=list(xyz))
      for s, z, xyz in zip(spec["sym"], spec["z"], spec["atoms"])
  ]
  cfg = dict(
      batch_size=int(batch),
      system=dict(electrons=list(spec["nspins"]), ndim=3, charge=0, spin=spec["nspins"][0] - spec["nspins"][1],
                  ecp=spec["pp"], molecule=mol),
      mcmc=dict(burn_in=0, steps=10, move_width=0.02, blocks=1, kernel=mcmc_kernel, adapt_mode="none"),
      network=dict(
          network_type=arch, determinants=16, full_det=True, bias_orbitals=False,
          rescale_inputs=(arch == "psiformer"), jastrow="simple_ee", envelope="isotropic",
          ferminet=dict(hidden_dims=[[256, 32], [256, 32], [256, 32], [256, 32]]),
          psiformer=dict(num_layers=4, num_heads=4, heads_dim=64, use_layer_norm=True),
      ),
      pretrain=dict(method="none", iterations=0),
      optim=dict(optimizer=optimizer, iterations=10, clip_local_energy=5.0, clip_median=False,
                 center_at_clip=True, lr=dict(rate=0.05, decay=1.0, delay=10000.0)),
  )
  return json.dumps(cfg)


def run_cpp(a: argparse.Namespace) -> List[Dict[str, Any]]:
  sys.path.insert(0, CPP_CUDA_PY)
  import numpy as np
  import ferminet_cpp as fc

  spec = SYSTEMS[a.system]
  nspins = tuple(spec["nspins"])
  ne = sum(nspins)
  B = a.batch
  pos_full = make_walkers_np(spec, B)
  pj_path = CACHE / f"{a.system}_{a.arch}_params.npy"
  pj = np.load(pj_path) if pj_path.exists() else None

  atoms = [fc.Atom(s, z, c) for s, z, c in zip(spec["sym"], spec["z"], spec["atoms"])]
  sysm = fc.SystemSpec(atoms, list(nspins))
  is_f64 = (a.precision == "fp64")
  HamCls = fc.GpuLocalEnergyF64 if is_f64 else fc.GpuLocalEnergyF32
  FnCls = fc.GpuFermiNetF64 if is_f64 else fc.GpuFermiNetF32
  PsCls = fc.GpuPsiformerF64 if is_f64 else fc.GpuPsiformerF32
  SmpCls = fc.GpuSamplerF64 if is_f64 else fc.GpuSamplerF32

  ctx = fc.CudaContext(device_id=0, arena_mb=256, precision=a.precision)
  rows: List[Dict[str, Any]] = []
  base = dict(side="cpp", backend="cuda", device=ctx.device_name, precision=a.precision,
              system=a.system, arch=a.arch, batch=B, nelec=ne)
  stages = set(a.stages.split(","))

  # ---- Parity check vs JAX CUDA (and vs JAX FP64 cache when running FP32)
  if "parity" in stages:
    gham = HamCls(sysm, spec["pp"], "", ctx, 0)
    wsys = gham.effective_system if spec["pp"] else sysm
    if a.arch == "ferminet":
      gwf = FnCls(wsys, [(256, 32)] * 4, 16, True, "isotropic", "simple_ee", False, 42, ctx, 0)
    else:
      gwf = PsCls(wsys, 4, 4, 64, [256], True, 16, "isotropic", "simple_ee", True, 42, ctx, 0)
    P = int(gwf.num_params)
    base["num_params"] = P
    cache_file = CACHE / f"{a.system}_{a.arch}_{a.precision}_B{B}.npz"
    parity: Dict[str, Any] = dict(num_params_cpp=P)
    if cache_file.exists():
      c = np.load(cache_file)
      n = int(c["npar"])
      p_ref = c["params_flat"]
      parity["num_params_jax"] = int(p_ref.size)
      if p_ref.size == P:
        gwf.set_params(p_ref)
        pos_n = np.ascontiguousarray(c["positions"][:n], dtype=np.float64)
        s_cpp, lp_cpp, g_cpp, lap_cpp = gwf.jet(pos_n)
        parity["sign_mismatch"] = int(np.sum(s_cpp != c["sign"]))
        parity["max_abs_dlog_psi"] = float(np.max(np.abs(lp_cpp - c["log_psi"])))
        parity["max_rel_dlog_psi"] = float(np.max(np.abs(lp_cpp - c["log_psi"]) / np.maximum(1.0, np.abs(c["log_psi"]))))
        parity["max_abs_dgrad_r"] = float(np.max(np.abs(g_cpp - c["grad_r"])))
        parity["max_rel_dgrad_r"] = float(np.max(np.abs(g_cpp - c["grad_r"]) / np.maximum(1.0, np.abs(c["grad_r"]))))
        parity["max_abs_dlap_r"] = float(np.max(np.abs(lap_cpp - c["lap_r"])))
        parity["max_rel_dlap_r"] = float(np.max(np.abs(lap_cpp - c["lap_r"]) / np.maximum(1.0, np.abs(c["lap_r"]))))
        if "e_l" in c.files:
          el_cpp = gham.local_energy(gwf, pos_n, 1, 0)
          parity["max_abs_dE_L"] = float(np.max(np.abs(el_cpp - c["e_l"])))
          parity["max_rel_dE_L"] = float(np.max(np.abs(el_cpp - c["e_l"]) / np.maximum(1.0, np.abs(c["e_l"]))))
        # Also compare FP32 against FP64 ground truth if cached
        c64_candidates = sorted(CACHE.glob(f"{a.system}_{a.arch}_fp64_B*.npz"))
        if not is_f64 and c64_candidates:
          c64 = np.load(c64_candidates[0])
          n64 = min(n, int(c64["npar"]))
          pos64 = np.ascontiguousarray(c64["positions"][:n64], dtype=np.float64)
          s32, lp32, g32, lap32 = gwf.jet(pos64)
          parity["sign_mismatch_vs_fp64"] = int(np.sum(s32 != c64["sign"][:n64]))
          parity["max_rel_dlog_psi_vs_fp64"] = float(
              np.max(np.abs(lp32 - c64["log_psi"][:n64]) / np.maximum(1.0, np.abs(c64["log_psi"][:n64]))))
          if "e_l" in c64.files:
            el32 = gham.local_energy(gwf, pos64, 1, 0)
            parity["max_rel_dE_L_vs_fp64"] = float(
                np.max(np.abs(el32 - c64["e_l"][:n64]) / np.maximum(1.0, np.abs(c64["e_l"][:n64]))))
    r = dict(base, stage="parity", **parity)
    rows.append(r)
    print(json.dumps(r), flush=True)
    del gwf, gham
    gc.collect()

  def rec(stage: str, t: Dict[str, Any], **kw):
    r = dict(base, stage=stage, **t, **kw)
    if "median_ms" in t and t["median_ms"] > 0:
      r["walkers_per_sec"] = round(B / (t["median_ms"] * 1e-3), 1)
    rows.append(r)
    print(json.dumps(r), flush=True)

  # ---- VRAM-resident forward, local_energy, param_grad, and 10-step RWMH via GpuTrainer.benchmark
  if stages & {"forward", "energy", "mcmc"}:
    cfg = fc.FermiNetConfig.from_json(make_cpp_config_json(spec, a.arch, B, "none", mcmc_kernel="rwmh"))
    tr = fc.GpuTrainer(cfg, precision=a.precision, device_id=0, seed=3, verbose=False, write_outputs=False)
    tr.initialize()
    P = int(tr.num_params)
    base["num_params"] = P
    if pj is not None and pj.size == P:
      tr.params = pj
    # Effective walker dimension (valence electrons for ECP)
    ne_eff = int(tr.system.num_electrons())
    pos_eff = pos_full[:, :ne_eff * 3] if ne_eff != ne else pos_full
    tr.walkers = np.ascontiguousarray(pos_eff, dtype=np.float64)
    rep = tr.benchmark(reps_for("e", B))
    if "forward" in stages:
      rec("forward", dict(first_call_ms=round(rep["log_psi_ms"], 3), jit_or_warmup_ms=0.0,
                          median_ms=round(rep["log_psi_ms"], 3), min_ms=round(rep["log_psi_ms"], 3),
                          std_ms=0.0, reps=reps_for("e", B)))
    if "energy" in stages:
      variant = "jet" if not spec["pp"] else "jet+ccecp"
      rec("local_energy", dict(first_call_ms=round(rep["local_energy_ms"], 3), jit_or_warmup_ms=0.0,
                               median_ms=round(rep["local_energy_ms"], 3), min_ms=round(rep["local_energy_ms"], 3),
                               std_ms=0.0, reps=reps_for("e", B)),
          variant=variant, param_grad_vjp_ms=round(rep["param_grad_ms"], 3))
    if "mcmc" in stages:
      rec("mcmc_rwmh_10steps", dict(first_call_ms=round(rep["mcmc_ms"], 3), jit_or_warmup_ms=0.0,
                                    median_ms=round(rep["mcmc_ms"], 3), min_ms=round(rep["mcmc_ms"], 3),
                                    std_ms=0.0, reps=reps_for("e", B)))
    wsys_eff = tr.system
    del tr
    gc.collect()

    if "mcmc" in stages and a.mala:
      if a.arch == "ferminet":
        gwf_m = FnCls(wsys_eff, [(256, 32)] * 4, 16, True, "isotropic", "simple_ee", False, 42, ctx, 0)
      else:
        gwf_m = PsCls(wsys_eff, 4, 4, 64, [256], True, 16, "isotropic", "simple_ee", True, 42, ctx, 0)
      if pj is not None and pj.size == gwf_m.num_params:
        gwf_m.set_params(pj)
      smp_mala = SmpCls(wsys_eff, "unr_mala", 10, 0.02, True, ctx, 0)
      smp_mala.init_vram_walkers(np.ascontiguousarray(pos_eff, dtype=np.float64))
      rec("mcmc_unr_mala_10steps",
          median_time(lambda: smp_mala.step_vram(gwf_m, 7, 0, False, True), reps_for("m", B)))
      del smp_mala, gwf_m
      gc.collect()

  # ---- Full VRAM-resident training steps
  if "train" in stages and a.optimizers:
    for opt_name in [x for x in a.optimizers.split(",") if x]:
      try:
        cfg = fc.FermiNetConfig.from_json(make_cpp_config_json(spec, a.arch, B, opt_name, mcmc_kernel="legacy"))
        tr = fc.GpuTrainer(cfg, precision=a.precision, device_id=0, seed=3, verbose=False, write_outputs=False)
        tr.initialize()
        P = int(tr.num_params)
        base["num_params"] = P
        if pj is not None and pj.size == P:
          tr.params = pj
        ne_eff = int(tr.system.num_electrons())
        pos_eff = pos_full[:, :ne_eff * 3] if ne_eff != ne else pos_full
        tr.walkers = np.ascontiguousarray(pos_eff, dtype=np.float64)
        br: Dict[str, List[float]] = dict(mcmc=[], energy=[], update=[])

        def one():
          s = tr.step()
          br["mcmc"].append(s["mcmc_time_ms"])
          br["energy"].append(s["energy_time_ms"])
          br["update"].append(s["update_time_ms"])

        t = median_time(one, reps_for("train", B), stateful=True)
        med = {k2: round(float(np.median(v[2:] if len(v) > 2 else v)), 2) for k2, v in br.items()}
        rec(f"train_step_{opt_name}", t, mcmc_steps=10, breakdown_ms=med)
        del tr
      except Exception as exc:
        rec(f"train_step_{opt_name}", dict(status="OOM" if is_oom(exc) else "ERR", error=str(exc)[:160]),
            mcmc_steps=10)
      gc.collect()
  return rows


def main() -> None:
  p = argparse.ArgumentParser()
  p.add_argument("--side", choices=["jax", "cpp"], required=True)
  p.add_argument("--precision", choices=["fp32", "fp64", "tf32"], default="fp32")
  p.add_argument("--system", required=True, choices=list(SYSTEMS))
  p.add_argument("--arch", choices=["ferminet", "psiformer"], default="ferminet")
  p.add_argument("--batch", type=int, default=1024)
  p.add_argument("--stages", default="parity,forward,energy,mcmc,train")
  p.add_argument("--optimizers", default="adam,kfac,spring")
  p.add_argument("--mala", action="store_true", help="Also benchmark 10-step UNR-MALA")
  p.add_argument("--out", default="/data2/lyl/VMC/ferminet_cpp/tests/golden/data/gpu_h2h_rtx4090.jsonl")
  a = p.parse_args()
  t0 = time.time()
  rows = run_jax(a) if a.side == "jax" else run_cpp(a)
  Path(a.out).parent.mkdir(parents=True, exist_ok=True)
  with open(a.out, "a", encoding="utf-8") as f:
    for r in rows:
      r["wall_s"] = round(time.time() - t0, 2)
      f.write(json.dumps(r) + "\n")


if __name__ == "__main__":
  main()
