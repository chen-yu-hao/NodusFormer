# Copyright 2026 NodusFormer Contributors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Statistical post-processing for core-hole NN-VMC runs.

Provides Flyvbjerg-Petersen blocking errors (using ``pyblock`` when installed,
or an exact pure-NumPy implementation otherwise), ``train_stats.csv`` summaries,
weighted ``1/lambda`` extrapolation, and binding-energy conversion to eV.
"""

from __future__ import annotations

import csv
import math
from typing import Optional, Sequence, Tuple

import numpy as np

HARTREE_TO_EV = 27.211386245988  # CODATA 2018


def blocked_mean(values: Sequence[float]) -> Tuple[float, float, bool]:
  """Serial-correlation-corrected mean and standard error (Flyvbjerg-Petersen).

  Args:
    values: 1D time series (e.g. per-step batch means ``e_h`` or ``n_chi``).

  Returns:
    ``(mean, stderr, converged)`` where ``converged`` is ``False`` if the series
    is too short to identify an optimal block size (in which case the maximum
    standard error across block levels is returned conservatively).
  """
  x = np.asarray(values, dtype=np.float64)
  x = x[np.isfinite(x)]
  n_total = len(x)
  if n_total < 4:
    return (float(np.mean(x)) if n_total else float("nan")), float("nan"), False

  # Prefer pyblock if installed; otherwise use exact Flyvbjerg-Petersen + Wolff criterion.
  try:
    from pyblock import blocking  # type: ignore[import-not-found]

    stats = blocking.reblock(x)
    opt = blocking.find_optimal_block(n_total, stats)
    if opt and not np.isnan(opt[0]):
      blk = stats[int(opt[0])]
      return float(blk.mean), float(blk.std_err), True
    return float(np.mean(x)), float(max(s.std_err for s in stats)), False
  except ImportError:
    pass

  # Pure-NumPy Flyvbjerg-Petersen iterative pairwise averaging (Wolff/Jonsson optimal block).
  cur = x.copy()
  mean0 = float(np.mean(cur))
  means: list[float] = []
  errs: list[float] = []
  n_blocks_list: list[int] = []
  level = 0
  while len(cur) >= 2:
    nb = len(cur)
    var = float(np.var(cur, ddof=1))
    se = math.sqrt(max(var, 0.0) / nb)
    means.append(float(np.mean(cur)))
    errs.append(se)
    n_blocks_list.append(nb)
    if nb < 4:
      break
    # Pairwise average even prefix
    m = (nb // 2) * 2
    cur = 0.5 * (cur[:m:2] + cur[1:m:2])
    level += 1

  # Wolff / Jonsson criterion: first block k where 2^{3 k} > 2 * n_total * (se_k / se_0)^4
  # (equivalent to pyblock.blocking.find_optimal_block).
  se0 = errs[0]
  if se0 == 0.0:
    return mean0, 0.0, True
  for k, (m_k, se_k) in enumerate(zip(means, errs)):
    if n_blocks_list[k] < 2:
      break
    ratio = se_k / se0
    if (2.0 ** (3 * k)) > 2.0 * n_total * (ratio ** 4):
      return float(m_k), float(se_k), True

  return mean0, float(max(errs)), False


def summarize_stats_csv(csv_path: str, burn_in: int = 0) -> dict[str, float]:
  """Summarizes a NodusFormer ``train_stats.csv`` containing core-hole telemetry."""
  cols: dict[str, list[float]] = {}
  with open(csv_path, "r", encoding="utf-8", newline="") as f:
    reader = csv.DictReader(f)
    if reader.fieldnames is None:
      return {"steps": 0}
    for name in reader.fieldnames:
      cols[name] = []
    for idx, row in enumerate(reader):
      if idx < burn_in:
        continue
      for name, val in row.items():
        if name is None:
          continue
        try:
          cols[name].append(float(val))
        except (TypeError, ValueError):
          cols[name].append(float("nan"))

  steps = len(next(iter(cols.values()))) if cols else 0
  out: dict[str, float] = {"steps": float(steps)}
  for key, col in (("E_lambda", "energy"), ("E_H", "e_h"), ("n", "n_chi")):
    if col in cols and cols[col]:
      mean, err, ok = blocked_mean(cols[col])
      out[key] = mean
      out[f"{key}_err"] = err
      out[f"{key}_blocked"] = float(ok)
  if "step_time_ms" in cols and cols["step_time_ms"]:
    out["step_time_ms"] = float(np.median(cols["step_time_ms"]))
  if "max_chi_excl" in cols and cols["max_chi_excl"]:
    out["max_chi_excl"] = float(np.max(cols["max_chi_excl"]))
  for col in ("var_e_h", "var_lam_n"):
    if col in cols and cols[col]:
      out[col] = float(np.mean(cols[col]))
  return out


def extrapolate_inverse_lambda(
    lams: Sequence[float],
    values: Sequence[float],
    errors: Optional[Sequence[float]] = None,
) -> Tuple[float, float, float]:
  """Weighted linear fit ``value = a + b / lambda``; returns ``(a, sigma_a, b)``."""
  lam_arr = np.asarray(lams, dtype=np.float64)
  if np.any(lam_arr <= 0.0):
    raise ValueError("All lambda values for 1/lambda extrapolation must be strictly positive.")
  x = 1.0 / lam_arr
  y = np.asarray(values, dtype=np.float64)
  if len(x) < 2 or len(y) != len(x):
    raise ValueError("extrapolate_inverse_lambda requires at least 2 (lambda, value) points.")
  if errors is None:
    w = np.ones_like(y)
  else:
    err_arr = np.asarray(errors, dtype=np.float64)
    if np.any(err_arr <= 0.0):
      raise ValueError("Standard errors must be strictly positive.")
    w = 1.0 / (err_arr ** 2)
  sw = np.sqrt(w)
  design = np.stack([np.ones_like(x), x], axis=1)
  q, r = np.linalg.qr(sw[:, None] * design)
  a, b = np.linalg.solve(r, q.T @ (sw * y))
  r_inv = np.linalg.inv(r)
  cov00 = float(np.sum(r_inv[0] ** 2))
  return float(a), float(math.sqrt(max(cov00, 0.0))), float(b)


def binding_energy_ev(
    e_cation: float,
    e_neutral: float,
    e_cation_err: float = 0.0,
    e_neutral_err: float = 0.0,
) -> Tuple[float, float]:
  """Converts ``E(N-1, core-hole) - E(N, neutral)`` (Hartree) to ``(BE, sigma_BE)`` in eV."""
  be = (float(e_cation) - float(e_neutral)) * HARTREE_TO_EV
  err = math.hypot(float(e_cation_err), float(e_neutral_err)) * HARTREE_TO_EV
  return be, err
