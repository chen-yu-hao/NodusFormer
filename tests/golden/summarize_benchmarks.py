#!/home/lyl/anaconda3/envs/ferminet-gpu/bin/python3
"""Summarize h2h_pinned_28c.jsonl, h2h_pinned_56c.jsonl, and convergence_pinned_28c.jsonl."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

DATA = Path("/data2/lyl/VMC/ferminet_cpp/tests/golden/data")


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
  if not path.exists():
    return []
  return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def summarize_h2h(path: Path, label: str) -> None:
  rows = load_jsonl(path)
  print(f"\n================ {label} ({len(rows)} records) ================")
  by_key: Dict[Tuple[str, str, int, str, str], Dict[str, Any]] = {}
  parities: List[Dict[str, Any]] = []
  loads = []
  for r in rows:
    if "loadavg_start" in r:
      loads.append(r["loadavg_start"][0])
      loads.append(r["loadavg_end"][0])
    if r["stage"] == "parity":
      parities.append(r)
      continue
    var = r.get("variant", "")
    key = (r["system"], r["arch"], r["batch"], r["stage"], var if r["side"] == "jax" else "cpp")
    by_key[(r["side"],) + key] = r

  if loads:
    print(f"1-min loadavg range: [{min(loads):.2f}, {max(loads):.2f}], median={sorted(loads)[len(loads)//2]:.2f}")

  print("\n--- Parity vs JAX float64 ---")
  for p in parities:
    print(f"{p['system']:8s} | {p['arch']:9s} | B={p['batch']:3d} | P={p['num_params']:7d} | "
          f"sign_err={p.get('sign_mismatch')} | dlog={p.get('max_abs_dlog_psi', 0):.2e} | "
          f"dgrad={p.get('max_abs_dgrad_r', 0):.2e} | dlap={p.get('max_abs_dlap_r', 0):.2e} | "
          f"dEL={p.get('max_abs_dE_L', 0):.2e} (rel {p.get('max_rel_dE_L', 0):.2e})")

  # Index (side, sys, arch, B, stage, variant)
  idx: Dict[Tuple[str, str, str, int, str], List[Dict[str, Any]]] = {}
  for r in rows:
    if r["stage"] == "parity":
      continue
    k = (r["side"], r["system"], r["arch"], r["batch"], r["stage"])
    idx.setdefault(k, []).append(r)

  print("\n--- Stage Comparisons (ms/call & C++ speedup) ---")
  seen = sorted({(r["arch"], r["system"], r["batch"], r["stage"]) for r in rows if r["stage"] != "parity"},
                key=lambda x: (x[0], ["He", "Be", "C", "C_ccecp", "CH4", "N2"].index(x[1]), x[2], x[3]))
  for arch, sys_name, b, stg in seen:
    jlist = idx.get(("jax", sys_name, arch, b, stg), [])
    clist = idx.get(("cpp", sys_name, arch, b, stg), [])
    if not jlist or not clist:
      continue
    c = clist[0]
    for j in jlist:
      jv = j.get("variant", "")
      sp = j["median_ms"] / c["median_ms"]
      brk = c.get("breakdown_ms", "")
      print(f"{arch:9s} | {sys_name:7s} | B={b:3d} | {stg:32s} {jv:24s} | "
            f"JAX {j['median_ms']:8.2f} ms (JIT {j['jit_or_warmup_ms']/1e3:5.2f}s) | "
            f"C++ {c['median_ms']:8.2f} ms ({c['walkers_per_sec']:8.1f} w/s) | "
            f"speedup={sp:5.2f}x | {brk}")


def summarize_conv(path: Path) -> None:
  rows = load_jsonl(path)
  print(f"\n================ Convergence ({len(rows)} runs) ================")
  for r in rows:
    steady = r.get("train_wall_s", r.get("steady_train_wall_s"))
    print(f"{r['system']:3s} | {r['optimizer']:6s} | {r['side']:3s} | B={r['batch']} | steps={r['steps']} | "
          f"P={r['num_params']} | total={r['total_wall_s']:6.2f}s | train={steady:6.2f}s | "
          f"{r['ms_per_step']:6.2f} ms/step | <E>_last50 = {r['final50_mean_Ha']:.6f} +/- {r['final50_se_Ha']:.6f} Ha")
    for t in r["trace"]:
      print(f"   step {t['step']:3d}: total={t['wall_total_s']:6.2f}s train={t['wall_train_s']:6.2f}s "
            f"E={t['energy']:.6f} roll25={t['rolling25_mean']:.6f}")


if __name__ == "__main__":
  summarize_h2h(DATA / "h2h_pinned_28c.jsonl", "28-Core Single-Socket (CPUs 28-55)")
  summarize_h2h(DATA / "h2h_pinned_56c.jsonl", "56-Core Dual-Socket (CPUs 0-55)")
  summarize_conv(DATA / "convergence_pinned_28c.jsonl")
