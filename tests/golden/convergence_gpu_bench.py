#!/usr/bin/env python3
"""Head-to-head GPU VMC energy convergence vs wall-clock time: ferminet_cpp CUDA vs JAX CUDA.

Covers He (2e), Li (3e, STO-3G HF pretrain), Be (4e, STO-3G HF pretrain),
C_ccecp (4 valence e, nonlocal ccECP), and CH4 (10e, STO-3G HF pretrain) on RTX 4090.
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
FERMINET_ROOT = os.environ.get("FERMINET_JAX_ROOT", str(REPO_ROOT.parent / "ferminet"))
CPP_CUDA_PY = os.environ.get("FERMINET_CPP_CUDA_PY", str(REPO_ROOT / "build_cuda" / "python"))

CONV_SPECS: Dict[str, Dict[str, Any]] = {
    "He": dict(atoms=[[0.0, 0.0, 0.0]], z=[2], sym=["He"], nspins=(1, 1), pp="",
               hdims=[(64, 16)] * 3, dets=8, pretrain=0, burn_in=200, steps=450, tail=120, exact=-2.903724),
    "Li": dict(atoms=[[0.0, 0.0, 0.0]], z=[3], sym=["Li"], nspins=(2, 1), pp="",
               hdims=[(64, 16)] * 3, dets=8, pretrain=400, burn_in=200, steps=650, tail=150, exact=-7.478060),
    "Be": dict(atoms=[[0.0, 0.0, 0.0]], z=[4], sym=["Be"], nspins=(2, 2), pp="",
               hdims=[(64, 16)] * 3, dets=8, pretrain=300, burn_in=200, steps=550, tail=120, exact=-14.667360),
    "C_ccecp": dict(atoms=[[0.0, 0.0, 0.0]], z=[6], sym=["C"], nspins=(3, 1), pp="ccecp",
                    hdims=[(64, 16)] * 3, dets=8, pretrain=0, burn_in=200, steps=750, tail=120, exact=-5.417510),
    "CH4": dict(
        atoms=[[0.0, 0.0, 0.0], [1.18886, 1.18886, 1.18886], [-1.18886, -1.18886, 1.18886],
               [1.18886, -1.18886, -1.18886], [-1.18886, 1.18886, -1.18886]],
        z=[6, 1, 1, 1, 1], sym=["C", "H", "H", "H", "H"], nspins=(5, 5), pp="",
        hdims=[(128, 16)] * 3, dets=8, pretrain=300, burn_in=100, steps=350, tail=80, exact=-40.514000),
}


def run_cpp_conv(a: argparse.Namespace) -> Dict[str, Any]:
  sys.path.insert(0, CPP_CUDA_PY)
  import numpy as np
  import ferminet_cpp as fc

  sp = CONV_SPECS[a.system]
  steps = a.steps if a.steps > 0 else sp["steps"]
  pre_iters = a.pretrain if a.pretrain >= 0 else sp["pretrain"]
  burn_iters = sp["burn_in"]
  mol = [
      dict(symbol=s, atomic_number=int(z), charge=float(z), core_electrons=0, coords=list(xyz))
      for s, z, xyz in zip(sp["sym"], sp["z"], sp["atoms"])
  ]
  cfg_dict = dict(
      batch_size=int(a.batch),
      system=dict(electrons=list(sp["nspins"]), ndim=3, charge=0,
                  spin=sp["nspins"][0] - sp["nspins"][1], ecp=sp["pp"], molecule=mol),
      mcmc=dict(burn_in=burn_iters, steps=10, move_width=0.25, blocks=1, kernel="rwmh", adapt_mode="legacy"),
      network=dict(
          network_type="ferminet", determinants=sp["dets"], full_det=True, bias_orbitals=False,
          rescale_inputs=False, jastrow="simple_ee", envelope="isotropic",
          ferminet=dict(hidden_dims=[list(h) for h in sp["hdims"]]),
      ),
      pretrain=dict(method="hf" if (pre_iters > 0 and not sp["pp"]) else "none", iterations=pre_iters),
      optim=dict(optimizer=a.optimizer, iterations=steps, clip_local_energy=5.0, clip_median=True,
                 center_at_clip=True, lr=dict(rate=0.05, decay=1.0, delay=1000.0)),
  )
  cfg = fc.FermiNetConfig.from_json(json.dumps(cfg_dict))
  cfg.set("optim.lr.rate", 1e-3 if a.optimizer == "adam" else 0.05)
  cfg.set("optim.lr.delay", 1000.0)
  cfg.set("optim.spring.damping", 1e-3)
  cfg.set("optim.spring.norm_constraint", 0.015 if not sp["pp"] else 0.02)
  cfg.set("optim.kfac.damping", 1e-3)
  cfg.set("optim.kfac.norm_constraint", 1e-3)

  t_total0 = time.perf_counter()
  tr = fc.GpuTrainer(cfg, precision=a.precision, device_id=0, seed=13, verbose=False, write_outputs=False)
  tr.initialize()
  t_pre0 = time.perf_counter()
  if pre_iters > 0 and not sp["pp"]:
    tr.pretrain(pre_iters)
  pretrain_s = time.perf_counter() - t_pre0

  t_bi0 = time.perf_counter()
  tr.burn_in(burn_iters)
  burnin_s = time.perf_counter() - t_bi0

  t_step0 = time.perf_counter()
  st0 = tr.step()
  first_step_s = time.perf_counter() - t_step0
  t_steady0 = time.perf_counter()

  energies = [float(st0["energy"])]
  trace = [{
      "step": 1, "wall_total_s": round(time.perf_counter() - t_total0, 3),
      "wall_steady_s": 0.0, "energy": round(energies[0], 6), "rolling50_mean": round(energies[0], 6),
  }]
  checkpoints = {10, 25, 50, 100, 150, 200, 300, 450, 550, 650, 750, steps}
  for s in range(1, steps):
    st = tr.step()
    energies.append(float(st["energy"]))
    if (s + 1) in checkpoints:
      w = energies[max(0, len(energies) - 50):]
      trace.append({
          "step": s + 1, "wall_total_s": round(time.perf_counter() - t_total0, 3),
          "wall_steady_s": round(time.perf_counter() - t_steady0, 3),
          "energy": round(energies[-1], 6), "rolling50_mean": round(float(np.mean(w)), 6),
      })
  t_end = time.perf_counter()
  steady_s = t_end - t_steady0
  tail_n = min(sp["tail"], len(energies))
  tail = np.asarray(energies[-tail_n:])
  mean_e = float(np.mean(tail))
  return dict(
      side="cpp", backend="cuda", device=tr.device_name, precision=a.precision,
      system=a.system, optimizer=a.optimizer, batch=a.batch, steps=steps, pretrain_iters=pre_iters,
      num_params=int(tr.num_params), exact_Ha=sp["exact"],
      pretrain_wall_s=round(pretrain_s, 3), burnin_wall_s=round(burnin_s, 3),
      first_step_wall_s=round(first_step_s, 3), steady_train_wall_s=round(steady_s, 3),
      total_wall_s=round(t_end - t_total0, 3),
      ms_per_step=round(steady_s * 1e3 / max(1, steps - 1), 2),
      final_mean_Ha=round(mean_e, 6),
      final_se_Ha=round(float(np.std(tail) / (len(tail) ** 0.5)), 6),
      err_mHa=round((mean_e - sp["exact"]) * 1e3, 3),
      trace=trace,
  )


def run_jax_conv(a: argparse.Namespace) -> Dict[str, Any]:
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
  from ferminet import mcmc, networks, single_electron
  from ferminet import pseudopotential as pp
  from ferminet import train as fn_train
  from ferminet.optimizers import preconditioners
  from ferminet.optimizers import spring as spring_opt
  from ferminet.utils import scf as fn_scf
  from ferminet.utils import system as fn_sys

  dtype = jnp.float64 if use_x64 else jnp.float32
  sp = CONV_SPECS[a.system]
  steps = a.steps if a.steps > 0 else sp["steps"]
  pre_iters = a.pretrain if a.pretrain >= 0 else sp["pretrain"]
  burn_iters = sp["burn_in"]
  B = a.batch
  nspins = tuple(sp["nspins"])
  ne = sum(nspins)
  natoms = len(sp["atoms"])
  atoms = jnp.asarray(sp["atoms"], dtype=dtype)
  charges = jnp.asarray([float(z) for z in sp["z"]], dtype=dtype)

  t_total0 = time.perf_counter()
  feat = networks.make_ferminet_features(natoms=natoms, nspins=nspins, ndim=3, rescale_inputs=False)
  net = networks.make_fermi_net(
      nspins=nspins, charges=charges, ndim=3, determinants=sp["dets"],
      envelope=envelopes.make_isotropic_envelope(), feature_layer=feat, jastrow="simple_ee",
      bias_orbitals=False, full_det=True, rescale_inputs=False, hidden_dims=tuple(sp["hdims"]))
  key = jax.random.PRNGKey(13)
  key, k_init, k_pos = jax.random.split(key, 3)
  params = net.init(k_init)
  num_params = preconditioners.ParamFlattener.from_tree(params).total_params
  logabs = lambda p, x, s, at, c: net.apply(p, x, s, at, c)[1]
  batch_net = jax.vmap(logabs, in_axes=(None, 0, 0, 0, 0))
  batch_orb = jax.vmap(net.orbitals, in_axes=(None, 0, 0, 0, 0))

  anchors = jnp.stack([atoms[i % natoms] for i in range(ne)], axis=0).reshape(-1)
  pos = anchors[None, :] + jnp.asarray(0.8, dtype=dtype) * jax.random.normal(k_pos, (B, ne * 3), dtype=dtype)
  spins1 = jnp.concatenate([jnp.ones((nspins[0],), dtype=dtype), -jnp.ones((nspins[1],), dtype=dtype)])
  spins = jnp.broadcast_to(spins1[None], (B, ne)).copy()
  batoms = jnp.broadcast_to(atoms[None], (B,) + atoms.shape).copy()
  bch = jnp.broadcast_to(charges[None], (B,) + charges.shape).copy()

  rep = kfac_jax.utils.replicate_all_local_devices
  pmap_put = jax.pmap(lambda x: x)
  p_rep = rep(params)
  pos_sharded = pmap_put(pos[None])
  batoms_rep = rep(batoms)
  bch_rep = rep(bch)
  skey = kfac_jax.utils.make_different_rng_key_on_all_devices(key)

  # ---- 1. Optional STO-3G Hartree-Fock pretraining
  # Note: upstream ferminet/pretrain.py passes `scf_approx` dynamically into `pmap`, which
  # triggers a JAX 0.9.2 ValueError because `scf.Scf` stores `np.ndarray` (`mo_coeff`) in
  # PyTree `aux_data`. Closing over `scf_approx.eval_orbitals` avoids the JAX 0.9.2 pmap bug
  # while executing the exact upstream orbital-MSE + Adam(3e-4) + 1-step RWMH loop on GPU.
  t_pre0 = time.perf_counter()
  if pre_iters > 0 and not sp["pp"]:
    mol_atoms = [fn_sys.Atom(s, xyz) for s, xyz in zip(sp["sym"], sp["atoms"])]
    scf_approx = fn_scf.Scf(molecule=mol_atoms, nelectrons=nspins, basis="sto-3g", restricted=True)
    scf_approx.run()
    pt_tx = optax.adam(3e-4)
    pt_state = constants.pmap(pt_tx.init)(p_rep)
    pt_mcmc = mcmc.make_mcmc_step(batch_net, batch_per_device=B, steps=1)
    d_pt = networks.FermiNetData(positions=pos_sharded, spins=pmap_put(spins[None]),
                                 atoms=batoms_rep, charges=bch_rep)

    def pt_loss_fn(p, d):
      ta, tb = scf_approx.eval_orbitals(d.positions, nspins)
      ta = ta.astype(dtype)
      tb = tb.astype(dtype)
      dims = ta.shape[:-2]
      na, nb = ta.shape[-2], tb.shape[-2]
      tgt = jnp.concatenate([
          jnp.concatenate([ta, jnp.zeros(dims + (na, nb), dtype=dtype)], axis=-1),
          jnp.concatenate([jnp.zeros(dims + (nb, na), dtype=dtype), tb], axis=-1),
      ], axis=-2)
      orbs = batch_orb(p, d.positions, d.spins, d.atoms, d.charges)
      return constants.pmean(jnp.mean((tgt[:, None, ...] - orbs[0]) ** 2))

    @constants.pmap
    def pt_step(d, p, st, k):
      lv, g = jax.value_and_grad(pt_loss_fn)(p, d)
      g = constants.pmean(g)
      upd, st = pt_tx.update(g, st, p)
      p = optax.apply_updates(p, upd)
      d, pm = pt_mcmc(p, d, k, jnp.asarray(0.02, dtype=dtype))
      return d, p, st, lv, pm

    for _ in range(pre_iters):
      skey, sub = kfac_jax.utils.p_split(skey)
      d_pt, p_rep, pt_state, _, _ = pt_step(d_pt, p_rep, pt_state, sub)
    pos_sharded = d_pt.positions
    pos_sharded.block_until_ready()
  pretrain_s = time.perf_counter() - t_pre0

  # ---- 2. Burn-in
  t_bi0 = time.perf_counter()
  d_rep = networks.FermiNetData(positions=pos_sharded, spins=pmap_put(spins[None]),
                                atoms=batoms_rep, charges=bch_rep)
  mcmc_raw = mcmc.make_mcmc_step(batch_net, B, steps=10, atoms=None, blocks=1)
  mcmc_pmap = constants.pmap(mcmc_raw)
  w_rep = rep(jnp.asarray(0.25, dtype=dtype))
  for bi in range(burn_iters):
    skey, sub = kfac_jax.utils.p_split(skey)
    d_rep, pm = mcmc_pmap(p_rep, d_rep, sub, w_rep)
    if (bi + 1) % 20 == 0:
      pm_f = float(np.asarray(pm[0]))
      w_val = float(np.asarray(w_rep[0]))
      w_val = w_val * 1.1 if pm_f > 0.55 else (w_val / 1.1 if pm_f < 0.50 else w_val)
      w_rep = rep(jnp.asarray(w_val, dtype=dtype))
  d_rep.positions.block_until_ready()
  burnin_s = time.perf_counter() - t_bi0

  # ---- 3. Training loop
  if not sp["pp"]:
    le_f = hamiltonian.local_energy(net.apply, charges=charges, nspins=nspins, laplacian_method="folx")
  else:
    se_fn = single_electron.make_single_electron_fn(net, nspins)
    le_f = hamiltonian.local_energy(
        net.apply, charges=charges, nspins=nspins, laplacian_method="folx",
        pp_type=sp["pp"], pp_symbols=tuple(dict.fromkeys(sp["sym"])), pp_options=pp.PPOptions(),
        atom_symbols=tuple(sp["sym"]), single_electron_fn=se_fn)
  ev_loss = qmc_loss.make_loss(logabs, le_f, clip_local_energy=5.0, clip_from_median=True,
                               center_at_clipped_energy=True)
  lr_sched = lambda t: jnp.asarray(1e-3 if a.optimizer == "adam" else 0.05, dtype=dtype) / (1.0 + t / 1000.0)

  t_step0 = time.perf_counter()
  if a.optimizer == "spring":
    tx = spring_opt.make_spring_optimizer(
        logabs, ev_loss, lr_sched, damping=1e-3,
        norm_constraint=0.015 if not sp["pp"] else 0.02,
        solver_dtype="float64" if use_x64 else "float32")
    ost = constants.pmap(tx.init)(p_rep)
    step_fn = fn_train.make_spring_legacy_training_step(mcmc_raw, tx)
  elif a.optimizer == "kfac":
    tx = kfac_jax.Optimizer(
        jax.value_and_grad(ev_loss, argnums=0, has_aux=True), l2_reg=0.0, norm_constraint=1e-3,
        value_func_has_aux=True, value_func_has_rng=True, learning_rate_schedule=lr_sched,
        curvature_ema=0.95, inverse_update_period=1, min_damping=1e-4, num_burnin_steps=0,
        register_only_generic=False, estimation_mode="fisher_exact", multi_device=True,
        pmap_axis_name=constants.PMAP_AXIS_NAME,
        auto_register_kwargs=dict(graph_patterns=curvature_tags_and_blocks.GRAPH_PATTERNS))
    skey, sub = kfac_jax.utils.p_split(skey)
    ost = tx.init(p_rep, sub, d_rep)
    step_fn = fn_train.make_kfac_training_step(mcmc_raw, 1e-3, tx)
  else:
    tx = optax.adam(learning_rate=lr_sched)
    ost = constants.pmap(tx.init)(p_rep)
    step_fn = fn_train.make_training_step(mcmc_raw, fn_train.make_opt_update_step(ev_loss, tx))

  skey, sub = kfac_jax.utils.p_split(skey)
  out0 = step_fn(d_rep, p_rep, ost, sub, w_rep)
  d_rep, p_rep, ost, aux, pm = out0[0], out0[1], out0[2], out0[4], out0[5]
  e0 = float(np.asarray(aux.energy[0]))
  first_step_s = time.perf_counter() - t_step0
  t_steady0 = time.perf_counter()

  energies = [e0]
  trace = [{
      "step": 1, "wall_total_s": round(time.perf_counter() - t_total0, 3),
      "wall_steady_s": 0.0, "energy": round(e0, 6), "rolling50_mean": round(e0, 6),
  }]
  checkpoints = {10, 25, 50, 100, 150, 200, 300, 450, 550, 650, 750, steps}
  for s in range(1, steps):
    skey, sub = kfac_jax.utils.p_split(skey)
    out = step_fn(d_rep, p_rep, ost, sub, w_rep)
    d_rep, p_rep, ost, aux, pm = out[0], out[1], out[2], out[4], out[5]
    ef = float(np.asarray(aux.energy[0]))
    energies.append(ef)
    if (s + 1) % 20 == 0:
      pm_f = float(np.asarray(pm[0]))
      w_val = float(np.asarray(w_rep[0]))
      w_val = w_val * 1.1 if pm_f > 0.55 else (w_val / 1.1 if pm_f < 0.50 else w_val)
      w_rep = rep(jnp.asarray(w_val, dtype=dtype))
    if (s + 1) in checkpoints:
      w = energies[max(0, len(energies) - 50):]
      trace.append({
          "step": s + 1, "wall_total_s": round(time.perf_counter() - t_total0, 3),
          "wall_steady_s": round(time.perf_counter() - t_steady0, 3),
          "energy": round(ef, 6), "rolling50_mean": round(float(np.mean(w)), 6),
      })
  t_end = time.perf_counter()
  steady_s = t_end - t_steady0
  tail_n = min(sp["tail"], len(energies))
  tail = np.asarray(energies[-tail_n:])
  mean_e = float(np.mean(tail))
  return dict(
      side="jax", backend="cuda", device=str(jax.devices()[0]), precision=a.precision,
      system=a.system, optimizer=a.optimizer, batch=B, steps=steps, pretrain_iters=pre_iters,
      num_params=int(num_params), exact_Ha=sp["exact"],
      pretrain_wall_s=round(pretrain_s, 3), burnin_wall_s=round(burnin_s, 3),
      first_step_wall_s=round(first_step_s, 3), steady_train_wall_s=round(steady_s, 3),
      total_wall_s=round(t_end - t_total0, 3),
      ms_per_step=round(steady_s * 1e3 / max(1, steps - 1), 2),
      final_mean_Ha=round(mean_e, 6),
      final_se_Ha=round(float(np.std(tail) / (len(tail) ** 0.5)), 6),
      err_mHa=round((mean_e - sp["exact"]) * 1e3, 3),
      trace=trace,
  )


def main() -> None:
  p = argparse.ArgumentParser()
  p.add_argument("--side", choices=["cpp", "jax"], required=True)
  p.add_argument("--precision", choices=["fp32", "fp64", "tf32"], default="fp32")
  p.add_argument("--system", choices=list(CONV_SPECS), default="He")
  p.add_argument("--optimizer", choices=["spring", "kfac", "adam"], default="spring")
  p.add_argument("--batch", type=int, default=1024)
  p.add_argument("--steps", type=int, default=0)
  p.add_argument("--pretrain", type=int, default=-1)
  p.add_argument("--out", default="/data2/lyl/VMC/ferminet_cpp/tests/golden/data/gpu_convergence_rtx4090.jsonl")
  a = p.parse_args()
  res = run_cpp_conv(a) if a.side == "cpp" else run_jax_conv(a)
  print(json.dumps({k: v for k, v in res.items() if k != "trace"}), flush=True)
  for row in res["trace"]:
    print("  trace:", row, flush=True)
  Path(a.out).parent.mkdir(parents=True, exist_ok=True)
  with open(a.out, "a", encoding="utf-8") as f:
    f.write(json.dumps(res) + "\n")


if __name__ == "__main__":
  main()
