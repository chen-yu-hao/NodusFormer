#!/home/lyl/anaconda3/envs/ferminet-gpu/bin/python3
"""Clean, reproducible JAX CPU wall-clock baseline benchmarks for ferminet.

Separates first-call XLA JIT compilation overhead from warmed-up steady-state
execution latency (ms/call) and throughput (walkers/sec) across:
  1. Wavefunction forward (`sign`, `log_psi`) — FermiNet & Psiformer
  2. Spatial gradient (`value_and_grad` wrt electron coords) — FermiNet & Psiformer
  3. Local energy (`hamiltonian.local_energy`: `default` JVP loop vs `folx` forward Laplacian)
  4. Nonlocal ECP (`ccecp` on C 4e valence & N2 10e valence: dense/while vs `fast_single_electron`)
  5. MCMC step (all-electron RWMH 10-step, block single-electron sweep, incremental MTM single-electron)
  6. Full VMC training step (`mcmc.steps=10` + local energy + VJP / Gram update: Adam & SPRING)
     plus standalone optimizer step (Adam & SPRING) for exact bottleneck attribution.

Usage:
  JAX_PLATFORMS=cpu /home/lyl/anaconda3/envs/ferminet-gpu/bin/python3 \
      /data2/lyl/VMC/ferminet_cpp/tests/golden/benchmark_jax_baseline.py \
      --dtype float64 \
      --out /data2/lyl/VMC/ferminet_cpp/tests/golden/data/jax_bench_f64.json
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
import json
from typing import Any, Callable, Dict, List, Optional, Tuple

os.environ.setdefault("JAX_PLATFORMS", "cpu")

FERMINET_ROOT = "/data2/lyl/VMC/ferminet"
if FERMINET_ROOT not in sys.path:
  sys.path.insert(0, FERMINET_ROOT)


def _parse_args() -> argparse.Namespace:
  p = argparse.ArgumentParser()
  p.add_argument("--dtype", choices=["float64", "float32"], default="float64")
  p.add_argument(
      "--systems",
      nargs="*",
      default=["He", "Li", "Be", "C", "C_ccecp", "CH4", "N2", "N2_ccecp"],
  )
  p.add_argument("--batches", nargs="*", type=int, default=[64, 256])
  p.add_argument(
      "--mode",
      choices=["full", "f32_compare", "thread_sweep"],
      default="full",
  )
  p.add_argument(
      "--out",
      type=str,
      default="/data2/lyl/VMC/ferminet_cpp/tests/golden/data/jax_bench_f64.json",
  )
  return p.parse_args()


ARGS = _parse_args()

import jax  # noqa: E402

jax.config.update("jax_enable_x64", ARGS.dtype == "float64")

import folx  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import kfac_jax  # noqa: E402
import numpy as np  # noqa: E402
import optax  # noqa: E402
import pyscf  # noqa: E402

from ferminet import envelopes  # noqa: E402
from ferminet import hamiltonian  # noqa: E402
from ferminet import loss as qmc_loss  # noqa: E402
from ferminet import mcmc  # noqa: E402
from ferminet import networks  # noqa: E402
from ferminet import pseudopotential as pp  # noqa: E402
from ferminet import psiformer  # noqa: E402
from ferminet import samplers as qmc_samplers  # noqa: E402
from ferminet import single_electron  # noqa: E402
from ferminet.optimizers import preconditioners  # noqa: E402
from ferminet.optimizers import spring as spring_opt  # noqa: E402


def _block_tree(x: Any) -> Any:
  return jax.tree_util.tree_map(
      lambda leaf: leaf.block_until_ready() if hasattr(leaf, "block_until_ready") else leaf,
      x,
  )


def time_jitted(
    jitted_fn: Callable[..., Any],
    *args: Any,
    batch_size: int,
    max_repeats: int = 12,
) -> Dict[str, float]:
  """Separates first-call JIT compile time from warmed-up steady-state execution."""
  t0 = time.perf_counter()
  out0 = jitted_fn(*args)
  _block_tree(out0)
  first_call_ms = (time.perf_counter() - t0) * 1000.0

  # Second call warms CPU caches / allocator pools and gauges steady-state speed
  t1 = time.perf_counter()
  out1 = jitted_fn(*args)
  _block_tree(out1)
  warm_ms = (time.perf_counter() - t1) * 1000.0

  if warm_ms < 15.0:
    n_rep = max_repeats
  elif warm_ms < 80.0:
    n_rep = min(max_repeats, 8)
  elif warm_ms < 350.0:
    n_rep = min(max_repeats, 5)
  else:
    n_rep = 3

  samples_ms: List[float] = []
  for _ in range(n_rep):
    ts = time.perf_counter()
    out = jitted_fn(*args)
    _block_tree(out)
    samples_ms.append((time.perf_counter() - ts) * 1000.0)

  arr = np.asarray(samples_ms, dtype=np.float64)
  median_ms = float(np.median(arr))
  mean_ms = float(np.mean(arr))
  std_ms = float(np.std(arr))
  min_ms = float(np.min(arr))
  jit_compile_ms = max(0.0, first_call_ms - median_ms)
  walkers_per_sec = float(batch_size) / (median_ms * 1e-3) if median_ms > 0 else 0.0
  return {
      "jit_compile_ms": round(jit_compile_ms, 3),
      "first_call_ms": round(first_call_ms, 3),
      "median_ms": round(median_ms, 4),
      "mean_ms": round(mean_ms, 4),
      "std_ms": round(std_ms, 4),
      "min_ms": round(min_ms, 4),
      "repeats": int(n_rep),
      "walkers_per_sec": round(walkers_per_sec, 2),
  }


SYSTEM_SPECS: Dict[str, Dict[str, Any]] = {
    "He": {
        "atoms": [[0.0, 0.0, 0.0]],
        "charges": [2.0],
        "symbols": ("He",),
        "nspins": (1, 1),
        "use_pp": False,
    },
    "Li": {
        "atoms": [[0.0, 0.0, 0.0]],
        "charges": [3.0],
        "symbols": ("Li",),
        "nspins": (2, 1),
        "use_pp": False,
    },
    "Be": {
        "atoms": [[0.0, 0.0, 0.0]],
        "charges": [4.0],
        "symbols": ("Be",),
        "nspins": (2, 2),
        "use_pp": False,
    },
    "C": {
        "atoms": [[0.0, 0.0, 0.0]],
        "charges": [6.0],
        "symbols": ("C",),
        "nspins": (4, 2),
        "use_pp": False,
    },
    "C_ccecp": {
        "atoms": [[0.0, 0.0, 0.0]],
        "charges": [6.0],
        "symbols": ("C",),
        "nspins": (3, 1),  # 4 valence electrons (He core removed)
        "use_pp": True,
        "pp_type": "ccecp",
        "pp_symbols": ("C",),
    },
    "CH4": {
        "atoms": [
            [0.0, 0.0, 0.0],
            [1.18886, 1.18886, 1.18886],
            [-1.18886, -1.18886, 1.18886],
            [1.18886, -1.18886, -1.18886],
            [-1.18886, 1.18886, -1.18886],
        ],
        "charges": [6.0, 1.0, 1.0, 1.0, 1.0],
        "symbols": ("C", "H", "H", "H", "H"),
        "nspins": (5, 5),
        "use_pp": False,
    },
    "N2": {
        # 1.129978 Angstrom = 2.135349 Bohr bond length
        "atoms": [[-1.0676745, 0.0, 0.0], [1.0676745, 0.0, 0.0]],
        "charges": [7.0, 7.0],
        "symbols": ("N", "N"),
        "nspins": (7, 7),
        "use_pp": False,
    },
    "N2_ccecp": {
        "atoms": [[-1.0676745, 0.0, 0.0], [1.0676745, 0.0, 0.0]],
        "charges": [7.0, 7.0],
        "symbols": ("N", "N"),
        "nspins": (5, 5),  # 10 valence electrons (2 He cores removed)
        "use_pp": True,
        "pp_type": "ccecp",
        "pp_symbols": ("N",),
    },
}


def _build_network(
    arch: str,
    nspins: Tuple[int, int],
    charges: jnp.ndarray,
) -> networks.Network:
  natoms = charges.shape[0]
  if arch == "ferminet":
    feat = networks.make_ferminet_features(
        natoms=natoms, nspins=nspins, ndim=3, rescale_inputs=False
    )
    return networks.make_fermi_net(
        nspins=nspins,
        charges=charges,
        ndim=3,
        determinants=16,
        envelope=envelopes.make_isotropic_envelope(),
        feature_layer=feat,
        jastrow="simple_ee",
        bias_orbitals=False,
        full_det=True,
        rescale_inputs=False,
        hidden_dims=((256, 32), (256, 32), (256, 32), (256, 32)),
        use_last_layer=False,
        separate_spin_channels=False,
    )
  if arch == "psiformer":
    feat = networks.make_ferminet_features(
        natoms=natoms, nspins=nspins, ndim=3, rescale_inputs=True
    )
    return psiformer.make_fermi_net(
        nspins=nspins,
        charges=charges,
        ndim=3,
        determinants=16,
        envelope=envelopes.make_isotropic_envelope(),
        feature_layer=feat,
        jastrow="simple_ee",
        bias_orbitals=False,
        rescale_inputs=True,
        num_layers=4,
        num_heads=4,
        heads_dim=64,
        mlp_hidden_dims=(256,),
        use_layer_norm=True,
        tf32=False,
    )
  raise ValueError(f"Unknown arch={arch}")


def _make_batch_data(
    key: jax.Array,
    atoms: jnp.ndarray,
    charges: jnp.ndarray,
    nspins: Tuple[int, int],
    batch_size: int,
    real_dtype: jnp.dtype,
) -> networks.FermiNetData:
  nelec = sum(nspins)
  natoms = atoms.shape[0]
  anchors = jnp.stack([atoms[i % natoms] for i in range(nelec)], axis=0).reshape(-1)
  pos = anchors[None, :] + 0.75 * jax.random.normal(
      key, shape=(batch_size, nelec * 3), dtype=real_dtype
  )
  spins_1d = jnp.concatenate([
      jnp.ones((nspins[0],), dtype=real_dtype),
      -jnp.ones((nspins[1],), dtype=real_dtype),
  ])
  spins = jnp.broadcast_to(spins_1d[None, :], (batch_size, nelec)).copy()
  batch_atoms = jnp.broadcast_to(atoms[None, ...], (batch_size,) + atoms.shape).copy()
  batch_charges = jnp.broadcast_to(charges[None, ...], (batch_size,) + charges.shape).copy()
  return networks.FermiNetData(
      positions=pos, spins=spins, atoms=batch_atoms, charges=batch_charges
  )


def _env_metadata() -> Dict[str, Any]:
  lscpu_txt = ""
  try:
    lscpu_txt = subprocess.check_output(["lscpu"], text=True)
  except Exception:
    pass
  cpu_model = platform.processor()
  for line in lscpu_txt.splitlines():
    if line.startswith("Model name:"):
      cpu_model = line.split(":", 1)[1].strip()
      break
  return {
      "python_executable": sys.executable,
      "python_version": sys.version.split()[0],
      "jax_version": jax.__version__,
      "jaxlib_version": jax.lib.__version__,
      "optax_version": optax.__version__,
      "folx_version": getattr(folx, "__version__", "installed"),
      "kfac_jax_version": getattr(kfac_jax, "__version__", "installed"),
      "pyscf_version": pyscf.__version__,
      "jax_default_backend": jax.default_backend(),
      "jax_devices": [str(d) for d in jax.devices()],
      "jax_enable_x64": bool(jax.config.jax_enable_x64),
      "dtype": ARGS.dtype,
      "cpu_model": cpu_model,
      "os_cpu_count": os.cpu_count(),
      "XLA_FLAGS": os.environ.get("XLA_FLAGS", ""),
      "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS", ""),
      "MKL_NUM_THREADS": os.environ.get("MKL_NUM_THREADS", ""),
  }


def run_benchmark_suite() -> Dict[str, Any]:
  real_dtype = jnp.float64 if ARGS.dtype == "float64" else jnp.float32
  results: List[Dict[str, Any]] = []
  payload: Dict[str, Any] = {
      "environment": _env_metadata(),
      "mode": ARGS.mode,
      "results": results,
  }
  out_path = Path(ARGS.out)
  out_path.parent.mkdir(parents=True, exist_ok=True)

  def _flush() -> None:
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

  archs = ["ferminet", "psiformer"]
  if ARGS.mode == "thread_sweep":
    archs = ["ferminet"]

  for sys_name in ARGS.systems:
    spec = SYSTEM_SPECS[sys_name]
    atoms = jnp.asarray(spec["atoms"], dtype=real_dtype)
    charges = jnp.asarray(spec["charges"], dtype=real_dtype)
    nspins = tuple(spec["nspins"])
    nelec = sum(nspins)
    use_pp = bool(spec["use_pp"])

    for arch in archs:
      # Skip Psiformer on ECP-only duplicate N2_ccecp only if in f32_compare/thread_sweep
      if ARGS.mode != "full" and use_pp:
        continue

      net = _build_network(arch, nspins, charges)
      params = net.init(jax.random.PRNGKey(42))
      num_params = preconditioners.ParamFlattener.from_tree(params).total_params
      logabs_fn = lambda p, x, s, a, c: net.apply(p, x, s, a, c)[1]
      batch_signed = jax.vmap(net.apply, in_axes=(None, 0, 0, 0, 0))
      batch_logabs = jax.vmap(logabs_fn, in_axes=(None, 0, 0, 0, 0))
      batch_val_grad_r = jax.vmap(
          jax.value_and_grad(logabs_fn, argnums=1), in_axes=(None, 0, 0, 0, 0)
      )

      se_fn = single_electron.make_single_electron_fn(net, nspins)

      for bsz in ARGS.batches:
        data = _make_batch_data(
            jax.random.PRNGKey(100 + bsz), atoms, charges, nspins, bsz, real_dtype
        )
        rng = jax.random.PRNGKey(999)
        keys_b = jax.random.split(rng, bsz)

        row_base = {
            "system": sys_name,
            "nelec": nelec,
            "nspins": list(nspins),
            "natoms": int(atoms.shape[0]),
            "use_pp": use_pp,
            "arch": arch,
            "num_params": int(num_params),
            "batch_size": int(bsz),
            "dtype": ARGS.dtype,
        }

        def _record(stage: str, timing: Dict[str, float], extra: Optional[Dict[str, Any]] = None) -> None:
          rec = {**row_base, "stage": stage, **timing}
          if extra:
            rec.update(extra)
          results.append(rec)
          print(
              f"[{ARGS.dtype}] {sys_name:8s} | {arch:9s} | B={bsz:3d} | "
              f"{stage:32s} | jit={timing['jit_compile_ms']:8.1f} ms | "
              f"steady={timing['median_ms']:8.2f} ms | "
              f"{timing['walkers_per_sec']:8.1f} w/s",
              flush=True,
          )
          _flush()

        # 1. Wavefunction forward (sign + log_psi)
        jit_fwd = jax.jit(
            lambda p, d: batch_signed(p, d.positions, d.spins, d.atoms, d.charges)
        )
        _record("forward_sign_logpsi", time_jitted(jit_fwd, params, data, batch_size=bsz))

        if not use_pp:
          # 2. Spatial gradient (value_and_grad wrt r)
          if ARGS.mode == "full":
            jit_grad_r = jax.jit(
                lambda p, d: batch_val_grad_r(p, d.positions, d.spins, d.atoms, d.charges)
            )
            _record("grad_r_logpsi", time_jitted(jit_grad_r, params, data, batch_size=bsz))

          # 3a. Local energy (folx forward Laplacian)
          le_folx = hamiltonian.local_energy(
              net.apply, charges=charges, nspins=nspins, laplacian_method="folx"
          )
          jit_le_folx = jax.jit(
              jax.vmap(
                  le_folx,
                  in_axes=(None, 0, networks.FermiNetData(positions=0, spins=0, atoms=0, charges=0)),
              )
          )
          _record("local_energy_folx", time_jitted(jit_le_folx, params, keys_b, data, batch_size=bsz))

          # 3b. Local energy (default JVP-grad loop over 3*N_e coordinates)
          if ARGS.mode == "full" and sys_name in ("C", "CH4", "N2") and bsz == 64:
            le_def = hamiltonian.local_energy(
                net.apply, charges=charges, nspins=nspins, laplacian_method="default"
            )
            jit_le_def = jax.jit(
                jax.vmap(
                    le_def,
                    in_axes=(None, 0, networks.FermiNetData(positions=0, spins=0, atoms=0, charges=0)),
                )
            )
            _record("local_energy_default_jvp", time_jitted(jit_le_def, params, keys_b, data, batch_size=bsz))

          # 5. MCMC steps
          if ARGS.mode == "full" and sys_name in ("C", "CH4", "N2"):
            mcmc_all_10 = mcmc.make_mcmc_step(
                batch_logabs, bsz, steps=10, atoms=None, blocks=1
            )
            jit_mcmc_all = jax.jit(mcmc_all_10)
            w_arr = jnp.asarray(0.02, dtype=real_dtype)
            t_mcmc_all = time_jitted(jit_mcmc_all, params, data, rng, w_arr, batch_size=bsz)
            _record("mcmc_all_electron_10steps", t_mcmc_all, {"mcmc_steps": 10})

            if sys_name == "C":
              mcmc_blk_1 = mcmc.make_mcmc_step(
                  batch_logabs, bsz, steps=1, atoms=None, blocks=nelec
              )
              jit_mcmc_blk = jax.jit(mcmc_blk_1)
              _record(
                  "mcmc_single_elec_block_1sweep",
                  time_jitted(jit_mcmc_blk, params, data, rng, w_arr, batch_size=bsz),
                  {"sweeps": 1, "moves_per_walker": nelec},
              )

              samp_se = qmc_samplers.make_sampler_step(
                  logabs_fn,
                  bsz,
                  kernel="single_electron",
                  steps=1,
                  atoms=atoms,
                  charges=charges,
                  single_electron_fn=se_fn,
                  single_electron_sweeps=1,
                  adapt_mode="none",
                  smc_enabled=False,
                  compute_diagnostics=False,
                  pmap_axis_name=None,
              )
              samp_state = qmc_samplers.init_sampler_state(bsz, move_width=0.02)
              jit_samp_se = jax.jit(samp_se)
              _record(
                  "mcmc_single_elec_mtm4_1sweep",
                  time_jitted(jit_samp_se, params, data, samp_state, rng, batch_size=bsz),
                  {"sweeps": 1, "mtm_trials": 4, "moves_per_walker": nelec},
              )

          # 6. Full VMC Training Steps (Adam & SPRING using folx Laplacian)
          if sys_name in ("Be", "C", "CH4", "N2") and not (
              ARGS.mode == "full" and sys_name == "N2" and bsz > 64 and arch == "psiformer"
          ):
            loss_fn = qmc_loss.make_loss(
                logabs_fn,
                le_folx,
                clip_local_energy=5.0,
                clip_from_median=False,
                center_at_clipped_energy=True,
            )
            adam_tx = optax.adam(learning_rate=1.0e-3)
            adam_state = adam_tx.init(params)
            loss_and_grad = jax.value_and_grad(loss_fn, argnums=0, has_aux=True)

            def _adam_opt_only(p, st, d, k):
              (loss_v, aux_v), g = loss_and_grad(p, k, d)
              upd, st_new = adam_tx.update(g, st, p)
              p_new = optax.apply_updates(p, upd)
              return p_new, st_new, loss_v, aux_v.variance

            mcmc_10 = mcmc.make_mcmc_step(batch_logabs, bsz, steps=10, atoms=None, blocks=1)
            w_mcmc = jnp.asarray(0.02, dtype=real_dtype)

            def _adam_full_train_step(d, p, st, k, w):
              k_m, k_l = jax.random.split(k)
              d_new, pmove = mcmc_10(p, d, k_m, w)
              p_new, st_new, loss_v, var_v = _adam_opt_only(p, st, d_new, k_l)
              return d_new, p_new, st_new, loss_v, var_v, pmove

            _record(
                "train_step_adam_folx",
                time_jitted(
                    jax.jit(_adam_full_train_step), data, params, adam_state, rng, w_mcmc, batch_size=bsz
                ),
                {"mcmc_steps": 10},
            )

            # SPRING full training step (run on C, CH4 at B=64,256 and N2 at B=64)
            if not (sys_name == "N2" and bsz > 64):
              sp_opt = spring_opt.make_spring_optimizer(
                  log_network=logabs_fn,
                  evaluate_loss=loss_fn,
                  learning_rate_schedule=lambda _: jnp.asarray(0.05, dtype=jnp.float32),
                  clip_local_energy=5.0,
                  clip_from_median=False,
                  center_at_clipped_energy=True,
                  damping=1.0e-3,
                  solver="cholesky",
                  solver_dtype="float64" if ARGS.dtype == "float64" else "float32",
                  gram_mode="dense",
                  jac_chunk_size=0,
                  pmap_axis_name=None,
              )
              sp_state = sp_opt.init(params)

              def _spring_full_train_step(d, p, st, k, w):
                k_m, k_l = jax.random.split(k)
                d_new, pmove = mcmc_10(p, d, k_m, w)
                p_new, st_new, loss_v, aux_v, _ = sp_opt.step(params=p, data=d_new, opt_state=st, key=k_l)
                return d_new, p_new, st_new, loss_v, aux_v.variance, pmove

              _record(
                  "train_step_spring_folx",
                  time_jitted(
                      jax.jit(_spring_full_train_step), data, params, sp_state, rng, w_mcmc, batch_size=bsz
                  ),
                  {"mcmc_steps": 10},
              )

        else:
          # 4. Nonlocal ECP benchmarks (ccecp, icosahedron-12):
          # Compare fast_single_electron=False vs fast_single_electron=True!
          pp_opts_nl = pp.PPOptions(
              quad_rule="icosahedron-12",
              adaptive_quad=False,
              cutoff_tol=1e-8,
              russian_roulette_tol=0.0,
              compaction="batch_while",
              batch_chunk_size=2048,
              batch_tail_chunk_size=256,
          )
          _, _, pp_nl_full = pp.make_pp_potential(
              charges=charges,
              symbols=spec["pp_symbols"],
              ecp=spec["pp_type"],
              atom_symbols=spec["symbols"],
              options=pp_opts_nl,
              single_electron_fn=None,
          )
          _, _, pp_nl_fast = pp.make_pp_potential(
              charges=charges,
              symbols=spec["pp_symbols"],
              ecp=spec["pp_type"],
              atom_symbols=spec["symbols"],
              options=pp_opts_nl,
              single_electron_fn=se_fn,
          )

          def _eval_ecp_only_full(p, k_b, d):
            ae, _, r_ae, _ = jax.vmap(networks.construct_input_features, in_axes=(0, 0, None))(
                d.positions, d.atoms, 3
            )
            return pp_nl_full.eval_batch(k_b, net.apply, p, d, ae, r_ae)

          def _eval_ecp_only_fast(p, k_b, d):
            ae, _, r_ae, _ = jax.vmap(networks.construct_input_features, in_axes=(0, 0, None))(
                d.positions, d.atoms, 3
            )
            return pp_nl_fast.eval_batch(k_b, net.apply, p, d, ae, r_ae)

          _record(
              "ecp_nonlocal_only_full_eval",
              time_jitted(jax.jit(_eval_ecp_only_full), params, keys_b, data, batch_size=bsz),
              {"quad_rule": "icosahedron-12", "fast_se": False},
          )
          _record(
              "ecp_nonlocal_only_fast_se",
              time_jitted(jax.jit(_eval_ecp_only_fast), params, keys_b, data, batch_size=bsz),
              {"quad_rule": "icosahedron-12", "fast_se": True},
          )

          le_ecp_full = hamiltonian.local_energy(
              net.apply,
              charges=charges,
              nspins=nspins,
              laplacian_method="folx",
              pp_type=spec["pp_type"],
              pp_symbols=spec["pp_symbols"],
              pp_options=pp_opts_nl,
              atom_symbols=spec["symbols"],
              single_electron_fn=None,
          )
          le_ecp_fast = hamiltonian.local_energy(
              net.apply,
              charges=charges,
              nspins=nspins,
              laplacian_method="folx",
              pp_type=spec["pp_type"],
              pp_symbols=spec["pp_symbols"],
              pp_options=pp_opts_nl,
              atom_symbols=spec["symbols"],
              single_electron_fn=se_fn,
          )
          jit_le_ecp_full = jax.jit(le_ecp_full.batch_local_energy)
          jit_le_ecp_fast = jax.jit(le_ecp_fast.batch_local_energy)
          _record(
              "local_energy_folx_ecp_full_eval",
              time_jitted(jit_le_ecp_full, params, keys_b, data, batch_size=bsz),
              {"quad_rule": "icosahedron-12", "fast_se": False},
          )
          _record(
              "local_energy_folx_ecp_fast_se",
              time_jitted(jit_le_ecp_fast, params, keys_b, data, batch_size=bsz),
              {"quad_rule": "icosahedron-12", "fast_se": True},
          )

  _flush()
  return payload


if __name__ == "__main__":
  run_benchmark_suite()
