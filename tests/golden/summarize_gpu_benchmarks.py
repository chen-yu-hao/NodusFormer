#!/usr/bin/env python3
"""Summarize gpu_h2h_rtx4090.jsonl and gpu_convergence_rtx4090.jsonl (plus 3-way vs 56c CPU)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

DATA = Path(__file__).resolve().parent / "data"
SYS_ORDER = ["He", "Be", "C", "C_ccecp", "CH4", "N2", "C2H4"]


def load_jsonl(p: Path) -> List[Dict[str, Any]]:
  if not p.exists():
    return []
  return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]


def main() -> None:
  rows = load_jsonl(DATA / "gpu_h2h_rtx4090.jsonl")
  cpu56 = load_jsonl(DATA / "h2h_pinned_56c.jsonl")
  cpu28 = load_jsonl(DATA / "h2h_pinned_28c.jsonl")

  cpu_wps: Dict[Tuple[str, str, str], Tuple[float, str]] = {}
  for src, tag in [(cpu28, "28c"), (cpu56, "56c")]:
    for r in src:
      if r["side"] == "cpp" and r["batch"] == 256 and r["stage"] != "parity":
        cpu_wps[(r["system"], r["arch"], r["stage"])] = (r["walkers_per_sec"], f"{r['median_ms']:.1f}ms/{tag}")

  print(f"================ GPU H2H ({len(rows)} records) ================")
  for prec in ("fp64", "fp32"):
    par = [r for r in rows if r["stage"] == "parity" and r["precision"] == prec]
    print(f"\n--- Parity [{prec.upper()}] ({len(par)} configs) ---")
    for p in par:
      extra = ""
      if "max_rel_dE_L_vs_fp64" in p:
        extra = f" | vs_fp64: sign={p.get('sign_mismatch_vs_fp64')} rel_dEL={p['max_rel_dE_L_vs_fp64']:.2e}"
      print(f"{p['arch']:9s} | {p['system']:7s} | P={p['num_params']:7d} | sign_err={p.get('sign_mismatch')} | "
            f"rel_dlog={p.get('max_rel_dlog_psi', 0):.2e} | rel_dgrad={p.get('max_rel_dgrad_r', 0):.2e} | "
            f"rel_dlap={p.get('max_rel_dlap_r', 0):.2e} | rel_dEL={p.get('max_rel_dE_L', 0):.2e}{extra}")

  idx: Dict[Tuple[str, str, str, str, int, str], List[Dict[str, Any]]] = {}
  for r in rows:
    if r["stage"] == "parity":
      continue
    k = (r["precision"], r["side"], r["system"], r["arch"], r["batch"], r["stage"])
    idx.setdefault(k, []).append(r)

  for prec in ("fp64", "fp32"):
    print(f"\n--- Throughput [{prec.upper()}] ---")
    keys = sorted(
        {(r["arch"], r["system"], r["batch"], r["stage"])
         for r in rows if r["precision"] == prec and r["stage"] != "parity"},
        key=lambda x: (x[0], SYS_ORDER.index(x[1]), x[2], x[3]),
    )
    for arch, sys_n, b, stg in keys:
      jlist = idx.get((prec, "jax", sys_n, arch, b, stg), [])
      clist = idx.get((prec, "cpp", sys_n, arch, b, stg), [])
      if not clist:
        continue
      c = clist[0]
      c_ms = c.get("median_ms")
      c_str = f"{c_ms:8.2f}ms ({c.get('walkers_per_sec', 0):9.1f} w/s)" if c_ms else f"{c.get('status')}"
      cpu_ref = cpu_wps.get((sys_n, arch, stg))
      cpu_gain = f" | vs_CPU={c.get('walkers_per_sec', 0)/cpu_ref[0]:5.1f}x ({cpu_ref[1]})" if (cpu_ref and c_ms) else ""
      if not jlist:
        print(f"{arch:9s} | {sys_n:7s} | B={b:4d} | {stg:28s} | JAX: (skipped)               | C++: {c_str}{cpu_gain} | {c.get('breakdown_ms', '')}")
        continue
      for j in jlist:
        jv = j.get("variant", "")
        j_ms = j.get("median_ms")
        if j_ms and c_ms:
          sp = j_ms / c_ms
          j_str = f"{j_ms:8.2f}ms (JIT {j.get('jit_or_warmup_ms',0)/1e3:5.1f}s)"
          sp_str = f"GPU_sp={sp:5.2f}x"
        else:
          j_str = f"{j.get('status', 'ERR'):26s}"
          sp_str = "GPU_sp=  OOM!"
        print(f"{arch:9s} | {sys_n:7s} | B={b:4d} | {stg:22s} {jv:18s} | JAX: {j_str} | C++: {c_str} | {sp_str}{cpu_gain} | {c.get('breakdown_ms', '')}")

  conv = load_jsonl(DATA / "gpu_convergence_rtx4090.jsonl")
  print(f"\n================ GPU Convergence ({len(conv)} runs) ================")
  for r in conv:
    print(f"{r['precision']:4s} | {r['system']:7s} | {r['optimizer']:6s} | {r['side']:3s} | B={r['batch']} | "
          f"pre={r['pretrain_wall_s']:5.2f}s | burn={r['burnin_wall_s']:5.2f}s | step1={r['first_step_wall_s']:5.2f}s | "
          f"steady={r['steady_train_wall_s']:6.2f}s ({r['ms_per_step']:6.2f} ms/st) | TOTAL={r['total_wall_s']:6.2f}s | "
          f"<E>={r['final_mean_Ha']:.6f}+/-{r['final_se_Ha']:.6f} Ha (err {r['err_mHa']:+.2f} mHa)")


if __name__ == "__main__":
  main()
