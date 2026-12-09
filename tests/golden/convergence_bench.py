#!/usr/bin/env python3
"""Head-to-head VMC energy convergence vs wall-clock time: C++ vs JAX.

Runs identical architecture (3-layer FermiNet ((64, 16), (64, 16), (64, 16)),
det=4, simple_ee Jastrow, isotropic envelope, float64), batch size B=512,
mcmc.steps=10, and P-SPRING / KFAC / Adam on He (2e) and Be (4e), recording
both training-only wall-clock time and total wall-clock time (including JIT).
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time
from typing import Any, Dict, List

REPO_ROOT = Path(__file__).resolve().parents[2]
FERMINET_ROOT = os.environ.get("FERMINET_ROOT", "")
CPP_PY = os.environ.get("FERMINET_CPP_PYTHON_DIR", str(REPO_ROOT / "build" / "python"))


def loadavg() -> List[float]:
  return [float(x) for x in Path("/proc/loadavg").read_text().split()[:3]]


def run_cpp_conv(system: str, opt_name: str, steps: int, batch: int) -> Dict[str, Any]:
  sys.path.insert(0, CPP_PY)
  import numpy as np
  import ferminet_cpp as fc

  preset = "he" if system == "He" else "be"
  cfg_dict = json.loads(fc.FermiNetConfig.preset(preset).to_json())
  cfg_dict["batch_size"] = batch
  cfg_dict["network"]["network_type"] = "ferminet"
  cfg_dict["network"]["determinants"] = 4
  cfg_dict["network"]["jastrow"] = "simple_ee"
  cfg_dict["network"]["ferminet"]["hidden_dims"] = [[64, 16], [64, 16], [64, 16]]
  cfg_dict["mcmc"]["burn_in"] = 200
  cfg_dict["mcmc"]["move_width"] = 0.2
  cfg_dict["mcmc"]["steps"] = 10
  cfg_dict["mcmc"]["kernel"] = "legacy"
  cfg_dict["pretrain"]["method"] = "none"
  lr0 = 1e-3 if opt_name == "adam" else 0.05
  cfg_dict["optim"]["optimizer"] = opt_name
  cfg = fc.FermiNetConfig.from_json(json.dumps(cfg_dict))
  cfg.set("optim.lr.rate", lr0)
  cfg.set("optim.lr.delay", 1000.0)
  cfg.set("optim.spring.damping", 1e-3)
  cfg.set("optim.spring.norm_constraint", 0.02)

  t_total0 = time.perf_counter()
  tr = fc.Trainer(cfg, seed=42, threads=0, verbose=False, write_outputs=False)
  tr.initialize()
  tr.burn_in(200)
  t_train0 = time.perf_counter()

  trace = []
  energies = []
  for s in range(steps):
    st = tr.step()
    energies.append(float(st["energy"]))
    if (s + 1) in (1, 10, 25, 50, 100, 150, 200, 300, 400) or s == steps - 1:
      w = energies[max(0, len(energies) - 25):]
      trace.append({
          "step": s + 1,
          "wall_train_s": round(time.perf_counter() - t_train0, 3),
          "wall_total_s": round(time.perf_counter() - t_total0, 3),
          "energy": round(float(st["energy"]), 6),
          "rolling25_mean": round(float(np.mean(w)), 6),
          "rolling25_se": round(float(np.std(w) / max(1, len(w)) ** 0.5), 6),
      })
  tail = np.asarray(energies[-50:])
  return {
      "side": "cpp",
      "system": system,
      "optimizer": opt_name,
      "batch": batch,
      "steps": steps,
      "num_params": int(tr.wavefunction.num_params),
      "threads": int(fc.max_threads()),
      "total_wall_s": round(time.perf_counter() - t_total0, 3),
      "train_wall_s": round(time.perf_counter() - t_train0, 3),
      "ms_per_step": round((time.perf_counter() - t_train0) * 1e3 / steps, 2),
      "final50_mean_Ha": round(float(np.mean(tail)), 6),
      "final50_se_Ha": round(float(np.std(tail) / (len(tail) ** 0.5)), 6),
      "trace": trace,
  }


def run_jax_conv(system: str, opt_name: str, steps: int, batch: int) -> Dict[str, Any]:
  os.environ.setdefault("JAX_PLATFORMS", "cpu")
  if FERMINET_ROOT:
    sys.path.insert(0, FERMINET_ROOT)
  import jax
  jax.config.update("jax_enable_x64", True)
  import jax.numpy as jnp
  import kfac_jax
  import numpy as np
  import optax
  from ferminet import constants, curvature_tags_and_blocks, envelopes, hamiltonian, loss as qmc_loss, mcmc, networks, train as fn_train
  from ferminet.optimizers import preconditioners
  from ferminet.optimizers import spring as spring_opt

  z = 2.0 if system == "He" else 4.0
  nspins = (1, 1) if system == "He" else (2, 2)
  ne = sum(nspins)
  atoms = jnp.zeros((1, 3), dtype=jnp.float64)
  charges = jnp.asarray([z], dtype=jnp.float64)

  t_total0 = time.perf_counter()
  feat = networks.make_ferminet_features(natoms=1, nspins=nspins, ndim=3, rescale_inputs=False)
  net = networks.make_fermi_net(
      nspins=nspins, charges=charges, ndim=3, determinants=4,
      envelope=envelopes.make_isotropic_envelope(), feature_layer=feat, jastrow="simple_ee",
      bias_orbitals=False, full_det=True, rescale_inputs=False,
      hidden_dims=((64, 16), (64, 16), (64, 16)))
  key = jax.random.PRNGKey(42)
  key, k_init, k_pos = jax.random.split(key, 3)
  params = net.init(k_init)
  num_params = preconditioners.ParamFlattener.from_tree(params).total_params
  logabs = lambda p, x, s, at, c: net.apply(p, x, s, at, c)[1]
  batch_net = jax.vmap(logabs, in_axes=(None, 0, 0, 0, 0))

  pos = 0.8 * jax.random.normal(k_pos, (batch, ne * 3), dtype=jnp.float64)
  spins1 = jnp.concatenate([jnp.ones((nspins[0],)), -jnp.ones((nspins[1],))]).astype(jnp.float64)
  spins = jnp.broadcast_to(spins1[None], (batch, ne)).copy()
  batoms = jnp.broadcast_to(atoms[None], (batch, 1, 3)).copy()
  bch = jnp.broadcast_to(charges[None], (batch, 1)).copy()
  data = networks.FermiNetData(positions=pos, spins=spins, atoms=batoms, charges=bch)
  mcmc_step = jax.jit(mcmc.make_mcmc_step(batch_net, batch, steps=10, atoms=None, blocks=1))
  width = jnp.asarray(0.2, dtype=jnp.float64)

  # 200 burn-in steps (matching C++ burn_in=200, move_width=0.2)
  for bi in range(200):
    key, sub = jax.random.split(key)
    data, pmove = mcmc_step(params, data, sub, width)
    if (bi + 1) % 20 == 0:
      pmove.block_until_ready()
      width = jnp.where(pmove > 0.55, width * 1.1, jnp.where(pmove < 0.50, width / 1.1, width))
  data.positions.block_until_ready()

  le = hamiltonian.local_energy(net.apply, charges=charges, nspins=nspins, laplacian_method="folx")
  ev_loss = qmc_loss.make_loss(logabs, le, clip_local_energy=5.0, clip_from_median=False,
                               center_at_clipped_energy=True)
  lr_sched = lambda t: (1e-3 if opt_name == "adam" else 0.05) / (1.0 + t / 1000.0)

  if opt_name == "spring":
    sp = spring_opt.make_spring_optimizer(
        logabs, ev_loss, lr_sched, damping=1e-3, norm_constraint=0.02, solver_dtype="float64",
        gram_mode="dense", jac_chunk_size=0, pmap_axis_name=None)
    ost = sp.init(params)

    @jax.jit
    def step_fn(d, p, st, k, w):
      km, kl = jax.random.split(k)
      d, pm = mcmc_step(p, d, km, w)
      p, st, loss_v, aux, _ = sp.step(params=p, data=d, opt_state=st, key=kl)
      return d, p, st, aux.energy, pm
  elif opt_name == "kfac":
    rep = kfac_jax.utils.replicate_all_local_devices
    pmap_put = jax.pmap(lambda x: x)
    tx = kfac_jax.Optimizer(
        jax.value_and_grad(ev_loss, argnums=0, has_aux=True), l2_reg=0.0, norm_constraint=1e-3,
        value_func_has_aux=True, value_func_has_rng=True, learning_rate_schedule=lr_sched,
        curvature_ema=0.95, inverse_update_period=1, min_damping=1e-4, num_burnin_steps=0,
        register_only_generic=False, estimation_mode="fisher_exact", multi_device=True,
        pmap_axis_name=constants.PMAP_AXIS_NAME,
        auto_register_kwargs=dict(graph_patterns=curvature_tags_and_blocks.GRAPH_PATTERNS))
    p_rep = rep(params)
    d_rep = networks.FermiNetData(positions=pmap_put(data.positions[None]),
                                  spins=pmap_put(data.spins[None]),
                                  atoms=rep(data.atoms), charges=rep(data.charges))
    skey = kfac_jax.utils.make_different_rng_key_on_all_devices(key)
    skey, sub = kfac_jax.utils.p_split(skey)
    ost = tx.init(p_rep, sub, d_rep)
    kstep = fn_train.make_kfac_training_step(
        mcmc.make_mcmc_step(batch_net, batch, steps=10, atoms=None, blocks=1), 1e-3, tx)
    w_rep = rep(width)

    trace = []
    energies = []
    t_train0 = None
    for s in range(steps):
      if s == 1:
        t_train0 = time.perf_counter()
      skey, sub = kfac_jax.utils.p_split(skey)
      d_rep, p_rep, ost, _, aux, pm = kstep(d_rep, p_rep, ost, sub, w_rep)
      e_f = float(np.asarray(aux.energy[0]))
      energies.append(e_f)
      if (s + 1) % 20 == 0:
        pm_f = float(np.asarray(pm[0]))
        w_rep = rep(jnp.where(pm_f > 0.55, w_rep[0] * 1.1, jnp.where(pm_f < 0.50, w_rep[0] / 1.1, w_rep[0])))
      if (s + 1) in (1, 10, 25, 50, 100, 150, 200, 300, 400) or s == steps - 1:
        w = energies[max(0, len(energies) - 25):]
        trace.append({
            "step": s + 1,
            "wall_train_s": 0.0 if t_train0 is None else round(time.perf_counter() - t_train0, 3),
            "wall_total_s": round(time.perf_counter() - t_total0, 3),
            "energy": round(e_f, 6),
            "rolling25_mean": round(float(np.mean(w)), 6),
            "rolling25_se": round(float(np.std(w) / max(1, len(w)) ** 0.5), 6),
        })
    t_end = time.perf_counter()
    steady_s = (t_end - t_train0) if t_train0 is not None else (t_end - t_total0)
    tail = np.asarray(energies[-50:])
    return {
        "side": "jax", "system": system, "optimizer": opt_name, "batch": batch, "steps": steps,
        "num_params": int(num_params), "total_wall_s": round(t_end - t_total0, 3),
        "steady_train_wall_s": round(steady_s, 3),
        "ms_per_step": round(steady_s * 1e3 / max(1, steps - 1), 2),
        "final50_mean_Ha": round(float(np.mean(tail)), 6),
        "final50_se_Ha": round(float(np.std(tail) / (len(tail) ** 0.5)), 6),
        "trace": trace,
    }
  elif opt_name == "adam":
    tx = optax.adam(learning_rate=lr_sched)
    ost = tx.init(params)
    vag = jax.value_and_grad(ev_loss, argnums=0, has_aux=True)

    @jax.jit
    def step_fn(d, p, st, k, w):
      km, kl = jax.random.split(k)
      d, pm = mcmc_step(p, d, km, w)
      (loss_v, aux), g = vag(p, kl, d)
      upd, st = tx.update(g, st, p)
      p = optax.apply_updates(p, upd)
      return d, p, st, aux.energy, pm
  else:
    raise ValueError(opt_name)

  # Compile step 0 inside total wall time, separate steady train_wall_s after step 0 if desired
  trace = []
  energies = []
  t_train0 = None
  for s in range(steps):
    if s == 1:
      t_train0 = time.perf_counter()
    key, sub = jax.random.split(key)
    data, params, ost, e_val, pm = step_fn(data, params, ost, sub, width)
    e_f = float(np.asarray(e_val))
    energies.append(e_f)
    if (s + 1) % 20 == 0:
      pm_f = float(np.asarray(pm))
      width = jnp.where(pm_f > 0.55, width * 1.1, jnp.where(pm_f < 0.50, width / 1.1, width))
    if (s + 1) in (1, 10, 25, 50, 100, 150, 200, 300, 400) or s == steps - 1:
      w = energies[max(0, len(energies) - 25):]
      trace.append({
          "step": s + 1,
          "wall_train_s": 0.0 if t_train0 is None else round(time.perf_counter() - t_train0, 3),
          "wall_total_s": round(time.perf_counter() - t_total0, 3),
          "energy": round(e_f, 6),
          "rolling25_mean": round(float(np.mean(w)), 6),
          "rolling25_se": round(float(np.std(w) / max(1, len(w)) ** 0.5), 6),
      })
  t_end = time.perf_counter()
  steady_s = (t_end - t_train0) if t_train0 is not None else (t_end - t_total0)
  tail = np.asarray(energies[-50:])
  return {
      "side": "jax",
      "system": system,
      "optimizer": opt_name,
      "batch": batch,
      "steps": steps,
      "num_params": int(num_params),
      "total_wall_s": round(t_end - t_total0, 3),
      "steady_train_wall_s": round(steady_s, 3),
      "ms_per_step": round(steady_s * 1e3 / max(1, steps - 1), 2),
      "final50_mean_Ha": round(float(np.mean(tail)), 6),
      "final50_se_Ha": round(float(np.std(tail) / (len(tail) ** 0.5)), 6),
      "trace": trace,
  }


def main() -> None:
  p = argparse.ArgumentParser()
  p.add_argument("--side", choices=["cpp", "jax"], required=True)
  p.add_argument("--system", choices=["He", "Be"], default="He")
  p.add_argument("--optimizer", choices=["spring", "adam", "kfac"], default="spring")
  p.add_argument("--steps", type=int, default=300)
  p.add_argument("--batch", type=int, default=512)
  p.add_argument("--out", default="tests/golden/data/convergence_results.jsonl")
  a = p.parse_args()
  la0 = loadavg()
  res = run_cpp_conv(a.system, a.optimizer, a.steps, a.batch) if a.side == "cpp" else run_jax_conv(
      a.system, a.optimizer, a.steps, a.batch)
  res["loadavg_start"] = la0
  res["loadavg_end"] = loadavg()
  res["cpus"] = len(os.sched_getaffinity(0))
  print(json.dumps({k: v for k, v in res.items() if k != "trace"}), flush=True)
  for row in res["trace"]:
    print("  trace:", row, flush=True)
  with open(a.out, "a", encoding="utf-8") as f:
    f.write(json.dumps(res) + "\n")


if __name__ == "__main__":
  main()
