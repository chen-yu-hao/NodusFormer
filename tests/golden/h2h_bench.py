#!/usr/bin/env python3
"""Pinned head-to-head C++ (ferminet_cpp) vs JAX (ferminet) benchmark + parity.

One process measures one side for one (system, arch, batch) configuration:

  # JAX side runs first. It also writes the shared parameter/walker cache.
  taskset -c 0-55 env JAX_PLATFORMS=cpu python3 h2h_bench.py --side jax --system C --arch ferminet --batch 256
  # C++ side loads the same JAX float64 parameters and walkers.
  taskset -c 0-55 env OMP_NUM_THREADS=56 OMP_PROC_BIND=close OMP_PLACES=cores \
      python3 h2h_bench.py --side cpp --system C --arch ferminet --batch 256

Results are appended as JSON lines to --out. Each record holds /proc/loadavg
before and after the run, because the server is shared.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time
from typing import Any, Callable, Dict, List

REPO_ROOT = Path(__file__).resolve().parents[2]
FERMINET_ROOT = os.environ.get("FERMINET_ROOT", "")
CPP_PY = os.environ.get("FERMINET_CPP_PYTHON_DIR", str(REPO_ROOT / "build" / "python"))
CACHE = REPO_ROOT / "tests" / "golden" / "data" / "h2h_cache"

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
}
PRESET = {"He": "he", "Be": "be", "C": "c", "C_ccecp": "c_ccecp", "CH4": "ch4", "N2": "n2"}


def loadavg() -> List[float]:
  return [float(x) for x in Path("/proc/loadavg").read_text().split()[:3]]


def median_time(call: Callable[[], Any], reps: int, stateful: bool = False) -> Dict[str, float]:
  import numpy as np
  t0 = time.perf_counter()
  call()
  first = (time.perf_counter() - t0) * 1e3
  extra_warmup = 0.0
  if stateful:
    tw = time.perf_counter()
    call()  # absorb any step-0 -> step-1 PmapSharding / optimizer-state re-trace
    extra_warmup = (time.perf_counter() - tw) * 1e3
  t1 = time.perf_counter()
  call()  # pure warmed-up steady-state probe
  probe = (time.perf_counter() - t1) * 1e3
  eff_reps = 1 if probe > 8000.0 else (2 if probe > 1500.0 else (3 if probe > 400.0 else reps))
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
    return 3
  return 7 if batch <= 64 else 5


# =============================================================================
# JAX side
# =============================================================================
def run_jax(a: argparse.Namespace) -> List[Dict[str, Any]]:
  os.environ.setdefault("JAX_PLATFORMS", "cpu")
  if FERMINET_ROOT:
    sys.path.insert(0, FERMINET_ROOT)
  import jax
  jax.config.update("jax_enable_x64", True)
  import jax.numpy as jnp
  import kfac_jax
  import numpy as np
  import optax
  from ferminet import constants, curvature_tags_and_blocks, envelopes, hamiltonian
  from ferminet import loss as qmc_loss
  from ferminet import mcmc, networks, psiformer, single_electron
  from ferminet import samplers as qmc_samplers
  from ferminet import train as fn_train
  from ferminet.optimizers import preconditioners
  from ferminet.optimizers import spring as spring_opt
  from ferminet import pseudopotential as pp

  spec = SYSTEMS[a.system]
  atoms = jnp.asarray(spec["atoms"], dtype=jnp.float64)
  charges = jnp.asarray([float(z) for z in spec["z"]], dtype=jnp.float64)
  nspins = tuple(spec["nspins"])
  ne = sum(nspins)
  B = a.batch
  natoms = atoms.shape[0]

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
        mlp_hidden_dims=(256,), use_layer_norm=True, tf32=False)
  params = net.init(jax.random.PRNGKey(42))
  flat = preconditioners.ParamFlattener.from_tree(params)
  P = flat.total_params
  logabs = lambda p, x, s, at, c: net.apply(p, x, s, at, c)[1]

  anchors = jnp.stack([atoms[i % natoms] for i in range(ne)], axis=0).reshape(-1)
  pos = anchors[None, :] + 0.75 * jax.random.normal(jax.random.PRNGKey(100 + B), (B, ne * 3), dtype=jnp.float64)
  spins1 = jnp.concatenate([jnp.ones((nspins[0],)), -jnp.ones((nspins[1],))]).astype(jnp.float64)
  spins = jnp.broadcast_to(spins1[None], (B, ne)).copy()
  batoms = jnp.broadcast_to(atoms[None], (B,) + atoms.shape).copy()
  bch = jnp.broadcast_to(charges[None], (B,) + charges.shape).copy()
  data = networks.FermiNetData(positions=pos, spins=spins, atoms=batoms, charges=bch)
  axes = networks.FermiNetData(positions=0, spins=0, atoms=0, charges=0)
  keys = jax.random.split(jax.random.PRNGKey(999), B)

  rows: List[Dict[str, Any]] = []
  base = dict(side="jax", system=a.system, arch=a.arch, batch=B, nelec=ne, num_params=int(P))

  def rec(stage, t, **kw):
    r = dict(base, stage=stage, **t, **kw)
    r["walkers_per_sec"] = round(B / (t["median_ms"] * 1e-3), 1)
    rows.append(r)
    print(json.dumps(r), flush=True)

  def block(x):
    jax.tree_util.tree_map(lambda l: l.block_until_ready() if hasattr(l, "block_until_ready") else l, x)
    return x

  stages = set(a.stages.split(","))

  # ---- parity cache (all-electron systems: log_psi, grad, lap; ECP: log_psi)
  CACHE.mkdir(parents=True, exist_ok=True)
  cache_path = CACHE / f"{a.system}_{a.arch}_B{B}.npz"
  fwd = jax.jit(jax.vmap(net.apply, in_axes=(None, 0, 0, 0, 0)))
  sgn, lp = block(fwd(params, pos, spins, batoms, bch))
  npar = min(B, 16)
  extra = {}
  if not spec["pp"]:
    def jet1(x, s):
      out = __import__("folx").forward_laplacian(lambda r: net.apply(params, r, s, atoms, charges),
                                                  sparsity_threshold=6 if x.shape[-1] > 6 else 0)(x)
      return out[1].jacobian.dense_array, out[1].laplacian
    g, lap = block(jax.jit(jax.vmap(jet1))(pos[:npar], spins[:npar]))
    le_f = hamiltonian.local_energy(net.apply, charges=charges, nspins=nspins, laplacian_method="folx")
    el = block(jax.jit(jax.vmap(le_f, in_axes=(None, 0, axes)))(
        params, keys[:npar], jax.tree_util.tree_map(lambda v: v[:npar], data))[0])
    extra = dict(grad_r=np.asarray(g), lap_r=np.asarray(lap), e_l=np.asarray(el))
  np.savez(cache_path, params_flat=np.asarray(flat.flatten(params, dtype=jnp.float64)),
           positions=np.asarray(pos), sign=np.asarray(sgn), log_psi=np.asarray(lp), npar=npar, **extra)

  # ---- (a) forward
  if "forward" in stages:
    rec("forward", median_time(lambda: block(fwd(params, pos, spins, batoms, bch)), reps_for("f", B)))

  # ---- (b) local energy
  if "energy" in stages:
    if not spec["pp"]:
      le_f = hamiltonian.local_energy(net.apply, charges=charges, nspins=nspins, laplacian_method="folx")
      j = jax.jit(jax.vmap(le_f, in_axes=(None, 0, axes)))
      rec("local_energy", median_time(lambda: block(j(params, keys, data)), reps_for("e", B)), variant="folx")
      if B <= 64:
        le_d = hamiltonian.local_energy(net.apply, charges=charges, nspins=nspins, laplacian_method="default")
        jd = jax.jit(jax.vmap(le_d, in_axes=(None, 0, axes)))
        rec("local_energy", median_time(lambda: block(jd(params, keys, data)), 3), variant="default_jvp")
    else:
      se_fn = single_electron.make_single_electron_fn(net, nspins)
      for fast in (True, False):
        opts = pp.PPOptions()  # base_config defaults: icosahedron-12, cutoff 1e-8, 'while'
        le = hamiltonian.local_energy(
            net.apply, charges=charges, nspins=nspins, laplacian_method="folx",
            pp_type=spec["pp"], pp_symbols=tuple(dict.fromkeys(spec["sym"])), pp_options=opts,
            atom_symbols=tuple(spec["sym"]), single_electron_fn=se_fn if fast else None)
        j = jax.jit(jax.vmap(le, in_axes=(None, 0, axes)))
        rec("local_energy", median_time(lambda: block(j(params, keys, data)), reps_for("e", B)),
            variant=f"folx+ccecp(fast_se={fast})")

  # ---- (c) MCMC
  batch_net = jax.vmap(logabs, in_axes=(None, 0, 0, 0, 0))
  if "mcmc" in stages:
    m10 = jax.jit(mcmc.make_mcmc_step(batch_net, B, steps=10, atoms=None, blocks=1))
    w = jnp.asarray(0.02, dtype=jnp.float64)
    k = jax.random.PRNGKey(7)
    rec("mcmc_rwmh_10steps", median_time(lambda: block(m10(params, data, k, w)), reps_for("m", B)))
    if a.system in ("He", "Be", "C") and not spec["pp"]:
      se_fn = single_electron.make_single_electron_fn(net, nspins)
      s = qmc_samplers.make_sampler_step(
          logabs, B, kernel="single_electron", steps=1, atoms=atoms, charges=charges,
          single_electron_fn=se_fn, single_electron_sweeps=1, adapt_mode="none", smc_enabled=False,
          compute_diagnostics=False, pmap_axis_name=None)
      st = qmc_samplers.init_sampler_state(B, move_width=0.02)
      js = jax.jit(s)
      rec("mcmc_single_electron_mtm4_1sweep", median_time(lambda: block(js(params, data, st, k)), reps_for("m", B)))

  # ---- (d) full training steps, using train.py's own pmapped step factories
  if "train" in stages and not spec["pp"]:
    lr_sched = lambda t: 0.05 * jnp.power(1.0 / (1.0 + t / 10000.0), 1.0)
    le_f = hamiltonian.local_energy(net.apply, charges=charges, nspins=nspins, laplacian_method="folx")
    ev_loss = qmc_loss.make_loss(logabs, le_f, clip_local_energy=5.0, clip_from_median=False,
                                 center_at_clipped_energy=True)
    mstep = mcmc.make_mcmc_step(batch_net, B, steps=10, atoms=None, blocks=1)
    rep = lambda x: kfac_jax.utils.replicate_all_local_devices(x)
    bcast = jax.pmap(lambda x: x)
    width = rep(jnp.asarray(0.02))

    def fresh():
      d = networks.FermiNetData(positions=bcast(pos[None]), spins=bcast(spins[None]),
                                atoms=rep(batoms), charges=rep(bch))
      return d, rep(params), kfac_jax.utils.make_different_rng_key_on_all_devices(jax.random.PRNGKey(3))

    for opt_name in a.optimizers.split(","):
      d, p_rep, skey = fresh()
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
        tx = spring_opt.make_spring_optimizer(logabs, ev_loss, lr_sched)  # base_config defaults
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
  return rows


# =============================================================================
# C++ side
# =============================================================================
def run_cpp(a: argparse.Namespace) -> List[Dict[str, Any]]:
  sys.path.insert(0, CPP_PY)
  import numpy as np
  import ferminet_cpp as fc

  spec = SYSTEMS[a.system]
  nspins = tuple(spec["nspins"])
  ne = sum(nspins)
  B = a.batch
  cache = np.load(CACHE / f"{a.system}_{a.arch}_B{B}.npz")
  pos = np.ascontiguousarray(cache["positions"], dtype=np.float64)

  atoms = [fc.Atom(s, z, c) for s, z, c in zip(spec["sym"], spec["z"], spec["atoms"])]
  sysm = fc.SystemSpec(atoms, list(nspins))
  ham = fc.LocalEnergyEvaluator(sysm, spec["pp"])
  wsys = ham.effective_system if spec["pp"] else sysm
  if a.arch == "ferminet":
    wf = fc.FermiNetWavefunction(wsys, hidden_dims=[(256, 32)] * 4, determinants=16, full_det=True,
                                 envelope="isotropic", jastrow="simple_ee", rescale_inputs=False)
  else:
    wf = fc.PsiformerWavefunction(wsys, num_layers=4, num_heads=4, heads_dim=64, mlp_hidden_dims=[256],
                                  use_layer_norm=True, determinants=16, envelope="isotropic",
                                  jastrow="simple_ee", rescale_inputs=True)
  P = wf.num_params
  pj = cache["params_flat"]
  rows: List[Dict[str, Any]] = []
  base = dict(side="cpp", system=a.system, arch=a.arch, batch=B, nelec=ne, num_params=int(P),
              threads=fc.max_threads())

  # ---- parity vs JAX float64 on identical parameters and walkers
  parity: Dict[str, Any] = dict(num_params_jax=int(pj.size), num_params_cpp=int(P))
  if pj.size == P:
    wf.set_params(pj)
    s, l = wf.log_psi(pos)
    parity["max_abs_dlog_psi"] = float(np.max(np.abs(l - cache["log_psi"])))
    parity["sign_mismatch"] = int(np.sum(s != cache["sign"]))
    if "e_l" in cache.files:
      n = int(cache["npar"])
      _, lg, g, lap = wf.jet(pos[:n])
      el = ham.local_energy(wf, pos[:n], 1, 0)
      parity["max_abs_dgrad_r"] = float(np.max(np.abs(g - cache["grad_r"])))
      parity["max_abs_dlap_r"] = float(np.max(np.abs(lap - cache["lap_r"])))
      parity["max_abs_dE_L"] = float(np.max(np.abs(el - cache["e_l"])))
      parity["max_rel_dE_L"] = float(np.max(np.abs(el - cache["e_l"]) / np.maximum(1.0, np.abs(cache["e_l"]))))
  r = dict(base, stage="parity", **parity)
  rows.append(r)
  print(json.dumps(r), flush=True)

  def rec(stage, t, **kw):
    r = dict(base, stage=stage, **t, **kw)
    r["walkers_per_sec"] = round(B / (t["median_ms"] * 1e-3), 1)
    rows.append(r)
    print(json.dumps(r), flush=True)

  stages = set(a.stages.split(","))
  if "forward" in stages:
    rec("forward", median_time(lambda: wf.log_psi(pos), reps_for("f", B)))
  if "energy" in stages:
    variant = "jet" if not spec["pp"] else "jet+ccecp"
    rec("local_energy", median_time(lambda: ham.local_energy(wf, pos, 1, 0), reps_for("e", B)), variant=variant)
  if "mcmc" in stages:
    smp = fc.QmcSampler("rwmh", 10, False)
    st = fc.SamplerState(B, 0.02)
    w = pos.copy()
    rec("mcmc_rwmh_10steps", median_time(lambda: smp.step(wf, w, st, 7, 0), reps_for("m", B)))
    if a.system in ("He", "Be", "C") and not spec["pp"]:
      sse = fc.QmcSampler("single_electron", 1, True)
      st2 = fc.SamplerState(B, 0.02)
      w2 = pos.copy()
      rec("mcmc_single_electron_mtm4_1sweep", median_time(lambda: sse.step(wf, w2, st2, 7, 0), reps_for("m", B)))

  if "train" in stages and not spec["pp"]:
    for opt_name in a.optimizers.split(","):
      cfg = fc.FermiNetConfig.preset(PRESET[a.system])
      for k, v in [("batch_size", B), ("network.network_type", a.arch), ("network.jastrow", "simple_ee"),
                   ("network.rescale_inputs", a.arch == "psiformer"), ("network.determinants", 16),
                   ("optim.optimizer", opt_name), ("mcmc.steps", 10), ("mcmc.kernel", "legacy"),
                   ("mcmc.burn_in", 0), ("pretrain.method", "none")]:
        cfg.set(k, v)
      tr = fc.Trainer(cfg, seed=3, threads=0, verbose=False, write_outputs=False)
      tr.initialize()
      wfp = tr.wavefunction
      if a.arch == "ferminet" or wfp.num_params == pj.size:
        wfp.set_params(pj)
      tr.walkers = pos
      br: Dict[str, List[float]] = dict(mcmc=[], energy=[], update=[])

      def one():
        s = tr.step()
        br["mcmc"].append(s["mcmc_time_ms"])
        br["energy"].append(s["energy_time_ms"])
        br["update"].append(s["update_time_ms"])

      t = median_time(one, reps_for("train", B), stateful=True)
      med = {k2: round(float(np.median(v[2:] if len(v) > 2 else v)), 2) for k2, v in br.items()}
      rec(f"train_step_{opt_name}", t, mcmc_steps=10, num_params_trainer=int(wfp.num_params),
          breakdown_ms=med)
  return rows


def main() -> None:
  p = argparse.ArgumentParser()
  p.add_argument("--side", choices=["jax", "cpp"], required=True)
  p.add_argument("--system", required=True, choices=list(SYSTEMS))
  p.add_argument("--arch", choices=["ferminet", "psiformer"], default="ferminet")
  p.add_argument("--batch", type=int, default=256)
  p.add_argument("--stages", default="forward,energy,mcmc,train")
  p.add_argument("--optimizers", default="adam,kfac,spring")
  p.add_argument("--out", default="tests/golden/data/h2h_results.jsonl")
  a = p.parse_args()
  la0 = loadavg()
  t0 = time.time()
  rows = run_jax(a) if a.side == "jax" else run_cpp(a)
  la1 = loadavg()
  with open(a.out, "a", encoding="utf-8") as f:
    for r in rows:
      r["loadavg_start"] = la0
      r["loadavg_end"] = la1
      r["cpus"] = sorted(os.sched_getaffinity(0)).__len__()
      r["wall_s"] = round(time.time() - t0, 1)
      f.write(json.dumps(r) + "\n")


if __name__ == "__main__":
  main()
