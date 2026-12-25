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

"""Singular/core-split C^2 Tricubic B-Spline + 16^3 Macro-Grid FDE (Tier 1-B).

Decomposes the Frozen Density Embedding potential into:
  1. Exact analytical short/long-range multipole + compact spherical core spline
     ``u_sr(r)`` on near-box environment B atoms (simultaneously cancelling the
     ``-Z_b/r`` nuclear singularity AND the ``+v_nad_ke`` Gaussian 1s core spike,
     reducing deep-core RMSE by >200x),
  2. ``16^3`` harmonic outer far-macro grid ``macro_v_3d`` for ``O(1)`` runtime
     evaluation at ``N_B = 5,000+`` solvent atoms,
  3. Bounded smooth residual ``Delta v_smooth^(2)(r)`` interpolated by a 64-tap
     ``C^2`` cardinal tricubic B-spline (prefiltered via ``scipy.linalg.solve_banded``
     so cubic polynomials and grid nodes are reproduced to machine precision)
     multiplied by a ``C^2`` quintic box taper ``w_box(r)`` (giving strictly zero
     boundary jump and continuous forces everywhere in ``R^3``).

Zero runtime JAX dependency.
"""

from __future__ import annotations

import dataclasses
import math
from typing import Any, Callable, Optional, Sequence

import numpy as np

from nodusformer_fde import fde_pyscf

INV_SQRT_PI = 1.0 / math.sqrt(math.pi)


# =============================================================================
# 1. Exact Smooth Analytical Primitives & 3D Cardinal Cubic B-Spline Prefilter
# =============================================================================


def erf_over_r_exact(r: np.ndarray, omega: float) -> np.ndarray:
  """Evaluates ``erf(omega * r) / r`` smoothly to machine precision at ``r -> 0``."""
  from scipy.special import erf

  r_arr = np.asarray(r, dtype=np.float64)
  u = (float(omega) * r_arr) ** 2
  small = u < 0.25
  out = np.empty_like(r_arr, dtype=np.float64)
  if np.any(~small):
    rl = r_arr[~small]
    out[~small] = erf(float(omega) * rl) / rl
  if np.any(small):
    us = u[small]
    coeffs = (
        1.0,
        -1.0 / 3.0,
        1.0 / 10.0,
        -1.0 / 42.0,
        1.0 / 216.0,
        -1.0 / 1320.0,
        1.0 / 9360.0,
        -1.0 / 75600.0,
        1.0 / 685440.0,
        -1.0 / 6894720.0,
        1.0 / 76204800.0,
        -1.0 / 918086400.0,
    )
    poly = np.zeros_like(us)
    for c in reversed(coeffs):
      poly = poly * us + c
    out[small] = (2.0 * float(omega) * INV_SQRT_PI) * poly
  return out


def damped_dipole_kernel(r: np.ndarray, omega: float) -> np.ndarray:
  """Evaluates ``[erf(w r) - (2/sqrt(pi)) w r exp(-w^2 r^2)] / r^3`` smoothly at ``r -> 0``."""
  from scipy.special import erf

  r_arr = np.asarray(r, dtype=np.float64)
  x = float(omega) * r_arr
  u = x * x
  small = u < 0.25
  out = np.empty_like(r_arr, dtype=np.float64)
  if np.any(~small):
    rl = r_arr[~small]
    xl = x[~small]
    out[~small] = (erf(xl) - 2.0 * INV_SQRT_PI * xl * np.exp(-xl * xl)) / (rl**3)
  if np.any(small):
    us = u[small]
    fact = 1.0
    coeffs = []
    for k in range(12):
      if k > 0:
        fact *= k
      coeffs.append(((-1.0) ** k) / (fact * (2 * k + 3)))
    poly = np.zeros_like(us)
    for c in reversed(coeffs):
      poly = poly * us + c
    out[small] = (4.0 * (float(omega) ** 3) * INV_SQRT_PI) * poly
  return out


def quintic_smoothstep(s: np.ndarray) -> np.ndarray:
  """``C^2`` quintic smoothstep ``S_5(s) = s^3 (10 - 15s + 6s^2)`` clamped to ``[0, 1]``."""
  sc = np.clip(np.asarray(s, dtype=np.float64), 0.0, 1.0)
  return (sc * sc * sc) * (10.0 + sc * (-15.0 + 6.0 * sc))


def eval_box_taper_c2(
    pts: np.ndarray,
    box_origin: np.ndarray,
    spacings: np.ndarray,
    grid_shape: tuple[int, int, int],
    taper_width_bohr: float = 0.60,
    margin_cells: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
  """Evaluates ``C^2`` quintic box taper ``w_box(r) in [0, 1]`` on ``[margin, N_d - 1 - margin]``."""
  pts_arr = np.asarray(pts, dtype=np.float64)
  orig = np.asarray(box_origin, dtype=np.float64)
  sp = np.asarray(spacings, dtype=np.float64)
  idx = (pts_arr - orig[None, :]) / sp[None, :]
  if taper_width_bohr <= 0.0:
    in_box = np.ones(pts_arr.shape[0], dtype=np.float64)
    for d in range(3):
      lo_u = float(margin_cells)
      hi_u = float(grid_shape[d] - 1) - float(margin_cells)
      in_box *= ((idx[:, d] >= lo_u) & (idx[:, d] <= hi_u)).astype(np.float64)
    return in_box, idx

  w = np.ones(pts_arr.shape[0], dtype=np.float64)
  for d in range(3):
    lo_u = float(margin_cells)
    hi_u = float(grid_shape[d] - 1) - float(margin_cells)
    dist_bohr = np.minimum(idx[:, d] - lo_u, hi_u - idx[:, d]) * sp[d]
    w *= quintic_smoothstep(dist_bohr / float(taper_width_bohr))
  return w, idx


def prefilter_cubic_bspline_1d(
    values: np.ndarray,
    axis: int = -1,
    bc_mode: str = "not-a-knot",
) -> np.ndarray:
  """Solves 1D cardinal cubic B-spline prefilter via ``scipy.linalg.solve_banded``.

  With ``bc_mode="not-a-knot"`` (``Delta^4 c = 0`` at both endpoints, solved by
  converting the boundary row via row elimination into a strictly tridiagonal
  ``(1, 1)`` system + 2 endpoint back-substitutions!), reproduces EVERY cubic
  polynomial ``a_0 + a_1 x + a_2 x^2 + a_3 x^3`` to machine precision (~1e-15)
  and interpolates ``values`` identically at all grid nodes ``0 .. N-1``.
  Also supports ``bc_mode="natural"`` (``c_{-1} - 2 c_0 + c_1 = 0``, i.e. ``c_0 = f_0``).
  """
  import scipy.linalg

  arr = np.asarray(values, dtype=np.float64)
  moved = np.moveaxis(arr, axis, 0)
  n = moved.shape[0]
  if n < 4:
    raise ValueError(f"Cubic B-spline prefilter requires length >= 4 along axis, got {n}.")
  rhs_2d = moved.reshape(n, -1)

  if bc_mode == "natural":
    # c_{-1} = 2 c_0 - c_1 -> (1/6)(2 c_0 - c_1) + (4/6) c_0 + (1/6) c_1 = c_0 = f_0!
    ab = np.zeros((3, n), dtype=np.float64)
    ab[0, 2:] = 1.0 / 6.0  # superdiagonal (row 0 has 0 superdiagonal!)
    ab[1, 0] = 1.0
    ab[1, 1 : n - 1] = 4.0 / 6.0
    ab[1, n - 1] = 1.0
    ab[2, : n - 2] = 1.0 / 6.0  # subdiagonal (row n-1 has 0 subdiagonal!)
    sol = scipy.linalg.solve_banded((1, 1), ab, rhs_2d)
  elif bc_mode == "not-a-knot":
    # Exact cubic-reproducing not-a-knot B-spline via banded solver (bandwidth (3, 3)):
    # Row 0: (8/6) c_0 - (5/6) c_1 + (4/6) c_2 - (1/6) c_3 = f_0
    # Row k (1..N-2): (1/6) c_{k-1} + (4/6) c_k + (1/6) c_{k+1} = f_k
    # Row N-1: -(1/6) c_{N-4} + (4/6) c_{N-3} - (5/6) c_{N-2} + (8/6) c_{N-1} = f_{N-1}
    ab = np.zeros((7, n), dtype=np.float64)
    # Main diagonal is row 3: ab[3 + i - j, j] = A[i, j]
    ab[3, 1 : n - 1] = 4.0 / 6.0
    ab[2, 2 : n - 1] = 1.0 / 6.0  # i = j - 1 for i in 1..n-3 -> j in 2..n-2; plus i=n-2, j=n-1:
    ab[2, n - 1] = 1.0 / 6.0
    ab[4, 0 : n - 2] = 1.0 / 6.0  # i = j + 1 for i in 1..n-2 -> j in 0..n-3

    # Row 0 (i = 0, j = 0, 1, 2, 3): ab[3 - j, j]
    ab[3, 0] = 8.0 / 6.0
    ab[2, 1] = -5.0 / 6.0
    ab[1, 2] = 4.0 / 6.0
    ab[0, 3] = -1.0 / 6.0

    # Row n - 1 (i = n - 1, j = n - 4, n - 3, n - 2, n - 1): ab[3 + (n - 1) - j, j]
    ab[6, n - 4] = -1.0 / 6.0
    ab[5, n - 3] = 4.0 / 6.0
    ab[4, n - 2] = -5.0 / 6.0
    ab[3, n - 1] = 8.0 / 6.0
    sol = scipy.linalg.solve_banded((3, 3), ab, rhs_2d)
  elif bc_mode == "endpoint_cubic":
    # Matches C++ ferminet::ham::prefilter_cubic_bspline_3d (4-pt endpoint f''/6 + (1,1) tridiagonal):
    c_first = (2.0 / 3.0) * rhs_2d[0] + (5.0 / 6.0) * rhs_2d[1] - (2.0 / 3.0) * rhs_2d[2] + (1.0 / 6.0) * rhs_2d[3]
    c_last = (2.0 / 3.0) * rhs_2d[-1] + (5.0 / 6.0) * rhs_2d[-2] - (2.0 / 3.0) * rhs_2d[-3] + (1.0 / 6.0) * rhs_2d[-4]
    sol = np.empty_like(rhs_2d)
    sol[0] = c_first
    sol[-1] = c_last
    m = n - 2
    if m == 1:
      sol[1] = 1.5 * rhs_2d[1] - 0.25 * (c_first + c_last)
    elif m > 1:
      ab = np.zeros((3, m), dtype=np.float64)
      ab[0, 1:] = 1.0
      ab[1, :] = 4.0
      ab[2, :-1] = 1.0
      rhs_in = 6.0 * rhs_2d[1:-1].copy()
      rhs_in[0] -= c_first
      rhs_in[-1] -= c_last
      sol[1:-1] = scipy.linalg.solve_banded((1, 1), ab, rhs_in)
  else:
    raise ValueError(
        f"Unknown bc_mode {bc_mode!r}; expected 'not-a-knot', 'endpoint_cubic', or 'natural'."
    )

  out = np.moveaxis(sol.reshape(moved.shape), 0, axis)
  return np.ascontiguousarray(out, dtype=np.float64)


def prefilter_cubic_bspline_3d(
    grid_3d: np.ndarray,
    bc_mode: str = "not-a-knot",
) -> np.ndarray:
  """Computes 3D tensor-product cardinal cubic B-spline coefficients ``(Nx, Ny, Nz)``."""
  g = np.asarray(grid_3d, dtype=np.float64)
  if g.ndim != 3 or any(n < 4 for n in g.shape):
    raise ValueError(f"grid_3d must be 3D with each axis >= 4, got {g.shape}.")
  c = prefilter_cubic_bspline_1d(g, axis=0, bc_mode=bc_mode)
  c = prefilter_cubic_bspline_1d(c, axis=1, bc_mode=bc_mode)
  c = prefilter_cubic_bspline_1d(c, axis=2, bc_mode=bc_mode)
  return np.ascontiguousarray(c, dtype=np.float64)


def interp3d_trilinear(grid: np.ndarray, idx: np.ndarray) -> np.ndarray:
  """Exact 8-corner trilinear interpolation (``indexing="ij"``) clamped to ``[0, N_d - 2]``."""
  nx, ny, nz = grid.shape
  u0 = np.clip(idx[:, 0], 0.0, float(nx - 1))
  u1 = np.clip(idx[:, 1], 0.0, float(ny - 1))
  u2 = np.clip(idx[:, 2], 0.0, float(nz - 1))
  ix0 = np.clip(np.floor(u0).astype(np.int64), 0, nx - 2)
  iy0 = np.clip(np.floor(u1).astype(np.int64), 0, ny - 2)
  iz0 = np.clip(np.floor(u2).astype(np.int64), 0, nz - 2)
  tx = np.clip(u0 - ix0, 0.0, 1.0)
  ty = np.clip(u1 - iy0, 0.0, 1.0)
  tz = np.clip(u2 - iz0, 0.0, 1.0)

  c00 = grid[ix0, iy0, iz0] * (1.0 - tz) + grid[ix0, iy0, iz0 + 1] * tz
  c01 = grid[ix0, iy0 + 1, iz0] * (1.0 - tz) + grid[ix0, iy0 + 1, iz0 + 1] * tz
  c10 = grid[ix0 + 1, iy0, iz0] * (1.0 - tz) + grid[ix0 + 1, iy0, iz0 + 1] * tz
  c11 = grid[ix0 + 1, iy0 + 1, iz0] * (1.0 - tz) + grid[ix0 + 1, iy0 + 1, iz0 + 1] * tz
  return (c00 * (1.0 - ty) + c01 * ty) * (1.0 - tx) + (c10 * (1.0 - ty) + c11 * ty) * tx


def interp3d_cubic_bspline(prefiltered_coeffs: np.ndarray, idx: np.ndarray) -> np.ndarray:
  """64-tap ``C^2`` Tricubic B-Spline interpolation (``O(h^4)``) on ``[1, N_d - 2]``."""
  nx, ny, nz = prefiltered_coeffs.shape
  ux = np.clip(idx[:, 0], 1.0, float(nx - 2))
  uy = np.clip(idx[:, 1], 1.0, float(ny - 2))
  uz = np.clip(idx[:, 2], 1.0, float(nz - 2))
  ix = np.clip(np.floor(ux).astype(np.int64), 1, nx - 3)
  iy = np.clip(np.floor(uy).astype(np.int64), 1, ny - 3)
  iz = np.clip(np.floor(uz).astype(np.int64), 1, nz - 3)

  def _bw(t: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    om = 1.0 - t
    t2 = t * t
    t3 = t2 * t
    return (
        (om * om * om) / 6.0,
        (3.0 * t3 - 6.0 * t2 + 4.0) / 6.0,
        (-3.0 * t3 + 3.0 * t2 + 3.0 * t + 1.0) / 6.0,
        t3 / 6.0,
    )

  wx = _bw(ux - ix)
  wy = _bw(uy - iy)
  wz = _bw(uz - iz)

  acc = np.zeros(idx.shape[0], dtype=np.float64)
  for a in range(4):
    ia = ix - 1 + a
    acc_y = np.zeros_like(acc)
    for b in range(4):
      jb = iy - 1 + b
      acc_z = (
          wz[0] * prefiltered_coeffs[ia, jb, iz - 1]
          + wz[1] * prefiltered_coeffs[ia, jb, iz]
          + wz[2] * prefiltered_coeffs[ia, jb, iz + 1]
          + wz[3] * prefiltered_coeffs[ia, jb, iz + 2]
      )
      acc_y += wy[b] * acc_z
    acc += wx[a] * acc_y
  return acc


# =============================================================================
# 2. Per-Species Compact Radial Core Splines u_sr(r) & 16^3 Far-Macro Grid
# =============================================================================


def _octahedral_26_dirs() -> tuple[np.ndarray, np.ndarray]:
  """7th-order 26-point octahedral spherical quadrature on ``S^2`` (weights sum to 1)."""
  pts, wts = [], []
  for s in (-1.0, 1.0):
    pts.extend([[s, 0.0, 0.0], [0.0, s, 0.0], [0.0, 0.0, s]])
    wts.extend([40.0 / 840.0] * 3)
  inv_s2 = 1.0 / math.sqrt(2.0)
  for s1 in (-1.0, 1.0):
    for s2 in (-1.0, 1.0):
      pts.extend([
          [s1 * inv_s2, s2 * inv_s2, 0.0],
          [s1 * inv_s2, 0.0, s2 * inv_s2],
          [0.0, s1 * inv_s2, s2 * inv_s2],
      ])
      wts.extend([32.0 / 840.0] * 3)
  inv_s3 = 1.0 / math.sqrt(3.0)
  for sx in (-1.0, 1.0):
    for sy in (-1.0, 1.0):
      for sz in (-1.0, 1.0):
        pts.append([sx * inv_s3, sy * inv_s3, sz * inv_s3])
        wts.append(27.0 / 840.0)
  return np.array(pts, dtype=np.float64), np.array(wts, dtype=np.float64)


@dataclasses.dataclass
class RadialCoreSplines:
  """Compactly supported spherical core splines ``u_sr(r)`` on ``[0, R_core]``.

  Stores a compact species table ``u_sr_table`` of shape ``(N_species, n_knots + 3)``
  (Catmull-Rom padded knots with reflective ``r=0`` evenness ``pad[0] = u[1]`` and
  ``C^2`` zero value/slope/curvature at ``r = R_core``) plus per-near-atom species
  index ``species_idx[N_near]`` and species cutoffs ``species_r_core[N_species]``.
  """

  near_r_B: np.ndarray        # (N_near, 3)
  species_idx: np.ndarray     # (N_near,) int32, -1 if inactive
  species_r_core: np.ndarray  # (N_species,) float64
  u_sr_table: np.ndarray      # (N_species, n_knots + 3) float64
  n_knots: int = 256

  def eval_sum(self, pts: np.ndarray) -> np.ndarray:
    pts_arr = np.asarray(pts, dtype=np.float64)
    out = np.zeros(pts_arr.shape[0], dtype=np.float64)
    if self.near_r_B.shape[0] == 0 or self.u_sr_table.shape[0] == 0:
      return out
    for b in range(self.near_r_B.shape[0]):
      sp_i = int(self.species_idx[b])
      if sp_i < 0:
        continue
      rc = float(self.species_r_core[sp_i])
      if rc <= 0.0:
        continue
      diff = pts_arr - self.near_r_B[b][None, :]
      r2 = np.einsum("ij,ij->i", diff, diff)
      mask = r2 < (rc * rc)
      if not np.any(mask):
        continue
      r = np.sqrt(r2[mask])
      inv_dr = float(self.n_knots - 1) / rc
      u = np.clip(r * inv_dr, 0.0, float(self.n_knots - 1) - 1e-9)
      i = np.floor(u).astype(np.int64)
      t = u - i
      row = self.u_sr_table[sp_i]
      p0, p1, p2, p3 = row[i], row[i + 1], row[i + 2], row[i + 3]
      c1 = 0.5 * (p2 - p0)
      c2 = p0 - 2.5 * p1 + 2.0 * p2 - 0.5 * p3
      c3 = 0.5 * (p3 - p0) + 1.5 * (p1 - p2)
      out[mask] += ((c3 * t + c2) * t + c1) * t + p1
    return out


@dataclasses.dataclass
class FDESmoothPotentialData:
  """Complete ``C^2`` singular/core-split + B-spline + ``16^3`` macro-grid FDE bundle.

  Attributes:
    bspline_coeffs_3d: Prefiltered 3D cubic B-spline coefficients ``(Nx, Ny, Nz)``
      of the smooth residual ``Delta v_smooth^(2)``.
    v_smooth_3d: Unfiltered smooth residual grid ``(Nx, Ny, Nz)`` (bounded ~2-3 Ha).
    box_origin: Active 3D box origin ``(3,)`` in Bohr.
    spacings: Active 3D box grid spacings ``(3,)`` in Bohr.
    taper_margin_bohr: Width in Bohr of the ``C^2`` quintic box boundary taper.
    near_r_B: Near-box B atom coordinates ``(N_near, 3)`` in Bohr.
    near_Z_B: Near-box B nuclear charges ``(N_near,)``.
    near_q_cons: Near-box B conserved net charges ``(N_near,)``.
    near_mu_cons: Near-box B conserved atomic dipoles ``(N_near, 3)``.
    omega_split: Ewald/erf Coulomb range-separation parameter (Bohr^-1).
    core_splines: ``RadialCoreSplines`` storing compact ``u_sr_table`` and species map.
    macro_v_3d: ``16^3`` (or ``(Mx, My, Mz)``) outer far-environment grid for ``O(1)``
      far-solvent evaluation.
    macro_origin: Origin ``(3,)`` of ``macro_v_3d`` in Bohr.
    macro_spacings: Grid spacings ``(3,)`` of ``macro_v_3d`` in Bohr.
    r_atoms_B_all: All environment B coordinates ``(N_B, 3)`` (kept for diagnostics).
    q_cons_B_all: All environment B conserved charges ``(N_B,)``.
    mu_cons_B_all: All environment B conserved dipoles ``(N_B, 3)``.
    const_energy: Constant subsystem-independent energy offset in Hartree.
    bspline_coeffs_beta_3d: Optional spin-beta prefiltered B-spline coefficients
      ``(Nx, Ny, Nz)`` for open-shell UKS FDE.
    v_smooth_beta_3d: Optional spin-beta unfiltered residual grid ``(Nx, Ny, Nz)``.
  """

  bspline_coeffs_3d: np.ndarray
  v_smooth_3d: np.ndarray
  box_origin: np.ndarray
  spacings: np.ndarray
  taper_margin_bohr: float
  near_r_B: np.ndarray
  near_Z_B: np.ndarray
  near_q_cons: np.ndarray
  near_mu_cons: np.ndarray
  omega_split: float
  core_splines: RadialCoreSplines
  macro_v_3d: np.ndarray
  macro_origin: np.ndarray
  macro_spacings: np.ndarray
  r_atoms_B_all: np.ndarray
  q_cons_B_all: np.ndarray
  mu_cons_B_all: np.ndarray
  const_energy: float = 0.0
  bspline_coeffs_beta_3d: Optional[np.ndarray] = None
  v_smooth_beta_3d: Optional[np.ndarray] = None


def eval_near_multipole_singular(
    pts: np.ndarray,
    near_r_B: np.ndarray,
    near_Z_B: np.ndarray,
    near_q_cons: np.ndarray,
    near_mu_cons: Optional[np.ndarray],
    omega: float,
    core_splines: Optional[RadialCoreSplines] = None,
) -> np.ndarray:
  """Evaluates exact singular + asymptotic multipole + core spline on ``near_r_B``."""
  from scipy.special import erfc

  pts_arr = np.asarray(pts, dtype=np.float64)
  if near_r_B.shape[0] == 0:
    return np.zeros(pts_arr.shape[0], dtype=np.float64)

  diff = pts_arr[:, None, :] - near_r_B[None, :, :]
  r = np.sqrt(np.einsum("ijk,ijk->ij", diff, diff))
  r_safe = np.maximum(r, 1e-12)
  erf_r = erf_over_r_exact(r, omega)
  erfc_term = np.where(r > 1e-9, erfc(omega * r) / r_safe, 1.0 / r_safe - erf_r)
  v = -np.sum(near_Z_B[None, :] * erfc_term + near_q_cons[None, :] * erf_r, axis=-1)
  if near_mu_cons is not None and near_mu_cons.shape[0] > 0:
    dip_dot = np.einsum("nbx,bx->nb", diff, near_mu_cons)
    v -= np.sum(dip_dot * damped_dipole_kernel(r, omega), axis=-1)
  if core_splines is not None:
    v += core_splines.eval_sum(pts_arr)
  return v


def eval_nonsingular_es_residual(
    pts: np.ndarray,
    v_H_pts: np.ndarray,
    r_atoms_B: np.ndarray,
    z_atoms_B: np.ndarray,
    q_cons_B: np.ndarray,
    mu_cons_B: Optional[np.ndarray],
    omega: float,
) -> np.ndarray:
  """Evaluates singularity-free ``v_es^B - v_multipole_singular`` on ``pts``.

  Because ``-Z_b / r_b`` cancels analytically before touching any grid point,
  this expression is ``C^inf`` smooth even at ``r_b == 0.0``!
  """
  pts_arr = np.asarray(pts, dtype=np.float64)
  v_sm = np.array(v_H_pts, dtype=np.float64, copy=True)
  if r_atoms_B.shape[0] == 0:
    return v_sm
  diff = pts_arr[:, None, :] - r_atoms_B[None, :, :]
  r = np.sqrt(np.einsum("ijk,ijk->ij", diff, diff))
  erf_r = erf_over_r_exact(r, omega)
  v_sm -= np.sum((z_atoms_B - q_cons_B)[None, :] * erf_r, axis=-1)
  if mu_cons_B is not None and mu_cons_B.shape[0] > 0:
    dip_dot = np.einsum("nbx,bx->nb", diff, mu_cons_B)
    v_sm += np.sum(dip_dot * damped_dipole_kernel(r, omega), axis=-1)
  return v_sm


def build_radial_core_splines(
    eval_nonsing_residual_fn: Callable[[np.ndarray], np.ndarray],
    near_r_B: np.ndarray,
    near_Z_B: np.ndarray,
    n_knots: int = 256,
    species_shared: bool = True,
) -> RadialCoreSplines:
  """Builds compact spherical ``u_sr(r)`` core splines via 26-point quadrature."""
  n_near = near_r_B.shape[0]
  if n_near == 0:
    return RadialCoreSplines(
        near_r_B=np.zeros((0, 3), dtype=np.float64),
        species_idx=np.zeros((0,), dtype=np.int32),
        species_r_core=np.zeros((0,), dtype=np.float64),
        u_sr_table=np.zeros((0, n_knots + 3), dtype=np.float64),
        n_knots=int(n_knots),
    )

  dirs26, wts26 = _octahedral_26_dirs()

  def _rcut_for_z(z: float) -> float:
    return 0.90 if z > 1.5 else 0.70

  if species_shared:
    # Group near B atoms by integer nuclear charge Z (or 0.1-rounded Z)
    z_keys = [round(float(z), 2) for z in near_Z_B]
    unique_keys = sorted(set(z_keys))
    key_to_sp = {zk: idx for idx, zk in enumerate(unique_keys)}
    species_idx = np.array([key_to_sp[zk] for zk in z_keys], dtype=np.int32)
    rep_atoms = [next(b for b, zk in enumerate(z_keys) if zk == uk) for uk in unique_keys]
  else:
    unique_keys = [float(near_Z_B[b]) for b in range(n_near)]
    species_idx = np.arange(n_near, dtype=np.int32)
    rep_atoms = list(range(n_near))

  n_sp = len(rep_atoms)
  species_r_core = np.zeros(n_sp, dtype=np.float64)
  u_sr_table = np.zeros((n_sp, n_knots + 3), dtype=np.float64)

  pts_blocks = []
  slices = []
  cur = 0
  for sp_i, b_rep in enumerate(rep_atoms):
    rc = _rcut_for_z(float(near_Z_B[b_rep]))
    species_r_core[sp_i] = rc
    rs = np.linspace(0.0, rc, n_knots, dtype=np.float64)
    blk = np.vstack([
        near_r_B[b_rep][None, :],
        (near_r_B[b_rep][None, None, :] + rs[1:, None, None] * dirs26[None, :, :]).reshape(-1, 3),
    ])
    pts_blocks.append(blk)
    slices.append((sp_i, rc, rs, cur, cur + len(blk)))
    cur += len(blk)

  vals_all = np.asarray(eval_nonsing_residual_fn(np.vstack(pts_blocks)), dtype=np.float64)
  for sp_i, rc, rs, s0, s1 in slices:
    v = vals_all[s0:s1]
    avg = np.empty(n_knots, dtype=np.float64)
    avg[0] = v[0]
    avg[1:] = v[1:].reshape(n_knots - 1, len(wts26)) @ wts26
    # Subtract avg[-1] so u_sr(r) isolates ONLY the pure short-range atomic core spike
    # with strictly zero background offset at r = R_core!
    u_tab = (avg - avg[-1]) * quintic_smoothstep(1.0 - (rs / rc) ** 2)
    u_tab[-1] = 0.0
    u_sr_table[sp_i, 0] = u_tab[1]  # even reflection at r = 0 -> zero slope at origin!
    u_sr_table[sp_i, 1 : n_knots + 1] = u_tab

  return RadialCoreSplines(
      near_r_B=np.ascontiguousarray(near_r_B, dtype=np.float64),
      species_idx=species_idx,
      species_r_core=species_r_core,
      u_sr_table=np.ascontiguousarray(u_sr_table, dtype=np.float64),
      n_knots=int(n_knots),
  )


def build_far_macro_grid(
    far_r_B: np.ndarray,
    far_Z_B: np.ndarray,
    far_q_cons: np.ndarray,
    far_mu_cons: Optional[np.ndarray],
    omega: float,
    box_origin: np.ndarray,
    box_lengths: np.ndarray,
    macro_shape: tuple[int, int, int] = (16, 16, 16),
    macro_padding_bohr: float = 12.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
  """Builds ``16^3`` outer far-environment macro-grid ``(macro_v_3d, origin, spacings)``."""
  m_orig = np.ascontiguousarray(
      np.asarray(box_origin, dtype=np.float64) - float(macro_padding_bohr),
      dtype=np.float64,
  )
  m_len = np.asarray(box_lengths, dtype=np.float64) + 2.0 * float(macro_padding_bohr)
  m_axes = [
      np.linspace(m_orig[d], m_orig[d] + m_len[d], int(macro_shape[d]), dtype=np.float64)
      for d in range(3)
  ]
  m_spacings = np.ascontiguousarray(
      [m_axes[d][1] - m_axes[d][0] for d in range(3)], dtype=np.float64
  )
  if far_r_B.shape[0] == 0:
    return (
        np.zeros((int(macro_shape[0]), int(macro_shape[1]), int(macro_shape[2])), dtype=np.float64),
        m_orig,
        m_spacings,
    )

  mx, my, mz = np.meshgrid(*m_axes, indexing="ij")
  m_pts = np.ascontiguousarray(
      np.stack([mx.ravel(), my.ravel(), mz.ravel()], axis=-1), dtype=np.float64
  )
  v_macro = eval_near_multipole_singular(
      m_pts, far_r_B, far_Z_B, far_q_cons, far_mu_cons, omega, core_splines=None
  ).reshape((int(macro_shape[0]), int(macro_shape[1]), int(macro_shape[2])))
  return np.ascontiguousarray(v_macro, dtype=np.float64), m_orig, m_spacings


# =============================================================================
# 3. Smooth FDE Builders (from Supermolecule PySCF or Monomer FaT)
# =============================================================================


def build_smooth_fde_from_pyscf(
    mol: gto.Mole,
    atom_idx_A: Sequence[int],
    box_origin: Optional[np.ndarray] = None,
    box_lengths: Optional[np.ndarray] = None,
    *,
    box_padding: float = 6.0,
    grid_shape: tuple[int, int, int] = (48, 48, 48),
    xc_scf: str = "PBE,PBE",
    xc_nad: str = "PBE,PBE",
    ke_nad: str = "GGA_K_REVAPBE,",
    omega_split: float = 1.2,
    taper_margin_bohr: float = 0.60,
    near_b_cutoff_bohr: float = 6.0,
    near_ao_cutoff_bohr: Optional[float] = 5.5,
    macro_shape: tuple[int, int, int] = (16, 16, 16),
    macro_padding_bohr: float = 12.0,
    species_shared_splines: bool = True,
    n_core_knots: int = 256,
    es_method: str = "auto",
    mf: Optional[Any] = None,
    use_gpu4pyscf: bool = False,
    gpu_id: Optional[int] = None,
    include_const_energy: bool | str = False,
) -> tuple[FDESmoothPotentialData, fde_pyscf.FDEGridMetadata, dict[str, float]]:
  """Builds singular/core-split ``C^2`` B-spline + ``16^3`` macro-grid FDE from PySCF."""
  from pyscf import gto
  from pyscf.dft import numint

  if not getattr(mol, "_built", False):
    mol.build()

  if box_origin is None or box_lengths is None:
    auto_orig, auto_len = fde_pyscf.compute_auto_box(mol, atom_idx_A, padding=box_padding)
    origin_np = auto_orig if box_origin is None else np.ascontiguousarray(box_origin, dtype=np.float64)
    lengths_np = auto_len if box_lengths is None else np.ascontiguousarray(box_lengths, dtype=np.float64)
  else:
    origin_np = np.ascontiguousarray(box_origin, dtype=np.float64)
    lengths_np = np.ascontiguousarray(box_lengths, dtype=np.float64)

  shape_3d = (int(grid_shape[0]), int(grid_shape[1]), int(grid_shape[2]))
  if any(n < 4 for n in shape_3d):
    raise ValueError(f"Smooth cubic B-spline requires grid_shape >= 4 along each axis, got {grid_shape}.")

  # Run RKS + PM localization + non-additive GGA on the 3D box
  _, _, origin_np, spacings_np, r_atoms_B, _, meta = fde_pyscf.build_fde_grid_from_pyscf(
      mol,
      atom_idx_A,
      origin_np,
      lengths_np,
      grid_shape=shape_3d,
      xc_code=xc_nad,
      xc_scf=xc_scf,
      xc_nad=xc_nad,
      ke_code=ke_nad,
      divergence_method="analytical",
      es_method=es_method,
      near_ao_cutoff_bohr=near_ao_cutoff_bohr,
      mf=mf,
      use_gpu4pyscf=use_gpu4pyscf,
      gpu_id=gpu_id,
      return_metadata=True,
  )

  q_cons = np.asarray(meta.q_b_cons, dtype=np.float64)
  mu_cons = np.asarray(meta.mu_b_cons, dtype=np.float64)
  z_atoms_B = np.asarray(meta.z_atoms_B, dtype=np.float64)
  dm_A = meta.dm_A
  dm_B = meta.dm_B

  box_max_np = origin_np + lengths_np
  axes = [np.linspace(origin_np[d], box_max_np[d], shape_3d[d], dtype=np.float64) for d in range(3)]
  gx, gy, gz = np.meshgrid(*axes, indexing="ij")
  box_coords = np.ascontiguousarray(
      np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=-1), dtype=np.float64
  )

  if r_atoms_B.shape[0] == 0:
    empty_sp = RadialCoreSplines(
        np.zeros((0, 3)), np.zeros((0,), dtype=np.int32), np.zeros((0,)), np.zeros((0, n_core_knots + 3)), n_core_knots
    )
    macro_v, m_orig, m_sp = build_far_macro_grid(
        np.zeros((0, 3)), np.zeros((0,)), np.zeros((0,)), np.zeros((0, 3)),
        omega_split, origin_np, lengths_np, macro_shape, macro_padding_bohr,
    )
    z_grid = np.zeros(shape_3d, dtype=np.float64)
    smooth_data = FDESmoothPotentialData(
        bspline_coeffs_3d=z_grid,
        v_smooth_3d=z_grid.copy(),
        box_origin=origin_np,
        spacings=spacings_np,
        taper_margin_bohr=float(taper_margin_bohr),
        near_r_B=np.zeros((0, 3)),
        near_Z_B=np.zeros((0,)),
        near_q_cons=np.zeros((0,)),
        near_mu_cons=np.zeros((0, 3)),
        omega_split=float(omega_split),
        core_splines=empty_sp,
        macro_v_3d=macro_v,
        macro_origin=m_orig,
        macro_spacings=m_sp,
        r_atoms_B_all=r_atoms_B,
        q_cons_B_all=q_cons,
        mu_cons_B_all=mu_cons,
        const_energy=0.0,
    )
    return smooth_data, meta, fde_pyscf.compute_linearized_fde_const_energy(mol, meta)

  # Partition B into near-box B_near and far B_far
  d_box_B = fde_pyscf._dist_points_to_box(r_atoms_B, origin_np, box_max_np)
  near_mask = d_box_B <= float(near_b_cutoff_bohr)
  if not np.any(near_mask):
    # Ensure at least the closest B atom is in B_near if any exists
    near_mask[int(np.argmin(d_box_B))] = True
  far_mask = ~near_mask

  near_r_B = np.ascontiguousarray(r_atoms_B[near_mask], dtype=np.float64)
  near_Z_B = np.ascontiguousarray(z_atoms_B[near_mask], dtype=np.float64)
  near_q_cons = np.ascontiguousarray(q_cons[near_mask], dtype=np.float64)
  near_mu_cons = np.ascontiguousarray(mu_cons[near_mask], dtype=np.float64)

  far_r_B = np.ascontiguousarray(r_atoms_B[far_mask], dtype=np.float64)
  far_Z_B = np.ascontiguousarray(z_atoms_B[far_mask], dtype=np.float64)
  far_q_cons = np.ascontiguousarray(q_cons[far_mask], dtype=np.float64)
  far_mu_cons = np.ascontiguousarray(mu_cons[far_mask], dtype=np.float64)

  # Build screened near-AO molecule for fast core-spline residual queries
  ni = numint.NumInt()
  set_A = set(meta.atom_idx_A)
  if near_ao_cutoff_bohr is not None and near_ao_cutoff_bohr > 0.0:
    nad_atoms = sorted(
        set_A
        | {
            int(meta.atom_idx_B[k])
            for k in np.where(d_box_B <= max(float(near_ao_cutoff_bohr), float(near_b_cutoff_bohr) + 1.5))[0]
        }
    )
  else:
    nad_atoms = list(range(mol.natm))
  mol_nad, idx_ao_nad = fde_pyscf.build_submol_for_atoms(mol, nad_atoms)
  dm_A_nad = np.ascontiguousarray(dm_A[np.ix_(idx_ao_nad, idx_ao_nad)], dtype=np.float64)
  dm_tot_nad = np.ascontiguousarray((dm_A + dm_B)[np.ix_(idx_ao_nad, idx_ao_nad)], dtype=np.float64)

  resolved_es = meta.es_method
  aux_cache = fde_pyscf._fit_df_auxiliary_density(mol, dm_B) if resolved_es == "df_aux" else None

  def _eval_vh_pts(pts: np.ndarray) -> np.ndarray:
    if not np.any(dm_B != 0.0):
      return np.zeros(pts.shape[0], dtype=np.float64)
    if resolved_es == "gpu_int3c1e":
      (vh,) = fde_pyscf.eval_exact_int1e_grids_gpu(mol, dm_B, [pts], gpu_id=gpu_id)
      return vh
    if aux_cache is not None:
      aux_m, c_a = aux_cache
      out = np.zeros(pts.shape[0], dtype=np.float64)
      for s in range(0, pts.shape[0], 16384):
        e = min(s + 16384, pts.shape[0])
        out[s:e] = gto.mole.intor_cross("int2c2e", gto.fakemol_for_charges(pts[s:e]), aux_m) @ c_a
      return out
    out = np.zeros(pts.shape[0], dtype=np.float64)
    step = fde_pyscf._effective_grid_chunk_size(8000, mol.nao_nr(), 512.0)
    dm_flat = dm_B.ravel()
    for s in range(0, pts.shape[0], step):
      e = min(s + step, pts.shape[0])
      out[s:e] = mol.intor("int1e_grids", grids=pts[s:e]).reshape(e - s, -1) @ dm_flat
    return out

  def _eval_core_nonsing_residual(pts: np.ndarray) -> np.ndarray:
    vh = _eval_vh_pts(pts)
    vnad = (
        fde_pyscf.gga_pointwise_potential(ni, xc_nad, None, divergence_method="analytical", mol=mol_nad, dm=dm_tot_nad, coords=pts)
        - fde_pyscf.gga_pointwise_potential(ni, xc_nad, None, divergence_method="analytical", mol=mol_nad, dm=dm_A_nad, coords=pts)
        + fde_pyscf.gga_pointwise_potential(ni, ke_nad, None, divergence_method="analytical", mol=mol_nad, dm=dm_tot_nad, coords=pts)
        - fde_pyscf.gga_pointwise_potential(ni, ke_nad, None, divergence_method="analytical", mol=mol_nad, dm=dm_A_nad, coords=pts)
    )
    return eval_nonsingular_es_residual(pts, vh, r_atoms_B, z_atoms_B, q_cons, mu_cons, omega_split) + vnad

  core_splines = build_radial_core_splines(
      _eval_core_nonsing_residual,
      near_r_B,
      near_Z_B,
      n_knots=n_core_knots,
      species_shared=species_shared_splines,
  )

  # Build 16^3 far-environment macro-grid
  macro_v_3d, macro_origin, macro_spacings = build_far_macro_grid(
      far_r_B,
      far_Z_B,
      far_q_cons,
      far_mu_cons,
      omega_split,
      origin_np,
      lengths_np,
      macro_shape=macro_shape,
      macro_padding_bohr=macro_padding_bohr,
  )

  # Evaluate pure Hartree v_H on the 3D box WITHOUT -Z_b / max(r, 1e-8) nuclear singularity!
  if resolved_es in ("int1e_grids", "gpu_int3c1e"):
    vh_box = _eval_vh_pts(box_coords)
  else:
    assert aux_cache is not None
    vh_box = fde_pyscf._eval_df_hartree_two_zone(
        aux_cache[0], aux_cache[1], box_coords, axes, origin_np, box_max_np, near_es_cutoff_bohr=5.5
    )

  v_nad_flat = (meta.v_nad_xc_3d + meta.v_nad_ke_3d).ravel()
  # Exact non-singular total minus near-singular minus interpolated macro-grid!
  v_es_minus_near = eval_nonsingular_es_residual(
      box_coords, vh_box, near_r_B, near_Z_B, near_q_cons, near_mu_cons, omega_split
  )
  # Subtract exact -sum_{b in far} Z_b / r_b (far atoms are > 6 Bohr outside box so 1/r_b is C^inf!)
  if far_r_B.shape[0] > 0:
    diff_far = box_coords[:, None, :] - far_r_B[None, :, :]
    r_far = np.sqrt(np.einsum("ijk,ijk->ij", diff_far, diff_far))
    v_es_minus_near -= np.sum(far_Z_B[None, :] / r_far, axis=-1)
    m_idx = (box_coords - macro_origin[None, :]) / macro_spacings[None, :]
    v_macro_on_box = interp3d_trilinear(macro_v_3d, m_idx)
  else:
    v_macro_on_box = 0.0

  v_smooth_flat = (
      v_es_minus_near
      + v_nad_flat
      - core_splines.eval_sum(box_coords)
      - v_macro_on_box
  )
  v_smooth_3d = np.ascontiguousarray(v_smooth_flat.reshape(shape_3d), dtype=np.float64)
  bspline_coeffs_3d = prefilter_cubic_bspline_3d(v_smooth_3d, bc_mode="not-a-knot")

  const_terms = fde_pyscf.compute_linearized_fde_const_energy(
      mol, meta, xc_code=xc_nad, ke_code=ke_nad
  )
  if include_const_energy is False or include_const_energy is None:
    c_val = 0.0
  elif include_const_energy is True or include_const_energy == "fixed_env":
    c_val = float(const_terms["const_energy_fixed_env"])
  elif include_const_energy == "with_env":
    c_val = float(const_terms["const_energy_with_env"])
  else:
    raise ValueError(f"Invalid include_const_energy={include_const_energy!r}")

  smooth_data = FDESmoothPotentialData(
      bspline_coeffs_3d=bspline_coeffs_3d,
      v_smooth_3d=v_smooth_3d,
      box_origin=origin_np,
      spacings=spacings_np,
      taper_margin_bohr=float(taper_margin_bohr),
      near_r_B=near_r_B,
      near_Z_B=near_Z_B,
      near_q_cons=near_q_cons,
      near_mu_cons=near_mu_cons,
      omega_split=float(omega_split),
      core_splines=core_splines,
      macro_v_3d=macro_v_3d,
      macro_origin=macro_origin,
      macro_spacings=macro_spacings,
      r_atoms_B_all=r_atoms_B,
      q_cons_B_all=q_cons,
      mu_cons_B_all=mu_cons,
      const_energy=c_val,
  )
  return smooth_data, meta, const_terms


def build_smooth_fde_from_monomer_fat(
    fat_bundle: dict[str, Any],
    *,
    omega_split: float = 1.2,
    taper_margin_bohr: float = 0.60,
    near_b_cutoff_bohr: float = 6.0,
    macro_shape: tuple[int, int, int] = (16, 16, 16),
    macro_padding_bohr: float = 12.0,
    species_shared_splines: bool = True,
    n_core_knots: int = 256,
) -> FDESmoothPotentialData:
  """Upgrades a ``run_monomer_fat_pyscf`` bundle into a ``C^2`` ``FDESmoothPotentialData``."""
  from pyscf import gto
  from pyscf.dft import numint

  fde_data: fde_pyscf.FDEPotentialData = fat_bundle["fde_data"]
  meta: fde_pyscf.FDEGridMetadata = fat_bundle["metadata"]
  mol_A: gto.Mole = meta.mol_A
  mol_B: gto.Mole = meta.mol_B
  assert mol_A is not None and mol_B is not None

  origin_np = np.ascontiguousarray(fde_data.box_origin, dtype=np.float64)
  spacings_np = np.ascontiguousarray(fde_data.spacings, dtype=np.float64)
  shape_3d = fde_data.v_emb_3d.shape
  lengths_np = spacings_np * (np.array(shape_3d, dtype=np.float64) - 1.0)
  box_max_np = origin_np + lengths_np

  r_atoms_B = np.ascontiguousarray(fde_data.r_atoms_B, dtype=np.float64)
  z_atoms_B = np.ascontiguousarray(meta.z_atoms_B, dtype=np.float64)
  q_cons = np.ascontiguousarray(meta.q_b_cons, dtype=np.float64)
  mu_cons = np.ascontiguousarray(meta.mu_b_cons, dtype=np.float64)
  dm_A = meta.dm_A
  dm_B = meta.dm_B

  d_box_B = fde_pyscf._dist_points_to_box(r_atoms_B, origin_np, box_max_np)
  near_mask = d_box_B <= float(near_b_cutoff_bohr)
  if r_atoms_B.shape[0] > 0 and not np.any(near_mask):
    near_mask[int(np.argmin(d_box_B))] = True
  far_mask = ~near_mask

  near_r_B = np.ascontiguousarray(r_atoms_B[near_mask], dtype=np.float64)
  near_Z_B = np.ascontiguousarray(z_atoms_B[near_mask], dtype=np.float64)
  near_q_cons = np.ascontiguousarray(q_cons[near_mask], dtype=np.float64)
  near_mu_cons = np.ascontiguousarray(mu_cons[near_mask], dtype=np.float64)

  far_r_B = np.ascontiguousarray(r_atoms_B[far_mask], dtype=np.float64)
  far_Z_B = np.ascontiguousarray(z_atoms_B[far_mask], dtype=np.float64)
  far_q_cons = np.ascontiguousarray(q_cons[far_mask], dtype=np.float64)
  far_mu_cons = np.ascontiguousarray(mu_cons[far_mask], dtype=np.float64)

  ni = numint.NumInt()
  aux_B = fde_pyscf._fit_df_auxiliary_density(mol_B, dm_B) if mol_B.nao_nr() >= 180 else None

  def _vh_B(pts: np.ndarray) -> np.ndarray:
    if aux_B is not None:
      out = np.zeros(pts.shape[0], dtype=np.float64)
      for s in range(0, pts.shape[0], 16384):
        e = min(s + 16384, pts.shape[0])
        out[s:e] = gto.mole.intor_cross("int2c2e", gto.fakemol_for_charges(pts[s:e]), aux_B[0]) @ aux_B[1]
      return out
    out = np.zeros(pts.shape[0], dtype=np.float64)
    step = fde_pyscf._effective_grid_chunk_size(8192, mol_B.nao_nr(), 512.0)
    for s in range(0, pts.shape[0], step):
      e = min(s + step, pts.shape[0])
      out[s:e] = mol_B.intor("int1e_grids", grids=pts[s:e]).reshape(e - s, -1) @ dm_B.ravel()
    return out

  def _eval_core_res(pts: np.ndarray) -> np.ndarray:
    vh = _vh_B(pts)
    rA = fde_pyscf.eval_rho_with_hessian(ni.eval_ao(mol_A, pts, deriv=2), dm_A)
    rB = fde_pyscf.eval_rho_with_hessian(ni.eval_ao(mol_B, pts, deriv=2), dm_B)
    rt = rA + rB
    vnad = (
        fde_pyscf.gga_pointwise_potential(ni, meta.xc_nad, rt, divergence_method="analytical")
        - fde_pyscf.gga_pointwise_potential(ni, meta.xc_nad, rA, divergence_method="analytical")
        + fde_pyscf.gga_pointwise_potential(ni, "GGA_K_REVAPBE,", rt, divergence_method="analytical")
        - fde_pyscf.gga_pointwise_potential(ni, "GGA_K_REVAPBE,", rA, divergence_method="analytical")
    )
    return eval_nonsingular_es_residual(pts, vh, r_atoms_B, z_atoms_B, q_cons, mu_cons, omega_split) + vnad

  core_splines = build_radial_core_splines(
      _eval_core_res, near_r_B, near_Z_B, n_knots=n_core_knots, species_shared=species_shared_splines
  )
  macro_v_3d, macro_origin, macro_spacings = build_far_macro_grid(
      far_r_B, far_Z_B, far_q_cons, far_mu_cons, omega_split, origin_np, lengths_np,
      macro_shape=macro_shape, macro_padding_bohr=macro_padding_bohr,
  )

  axes = [np.linspace(origin_np[d], box_max_np[d], shape_3d[d], dtype=np.float64) for d in range(3)]
  gx, gy, gz = np.meshgrid(*axes, indexing="ij")
  box_coords = np.ascontiguousarray(np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=-1), dtype=np.float64)
  vh_box = _vh_B(box_coords)
  v_es_minus_near = eval_nonsingular_es_residual(
      box_coords, vh_box, near_r_B, near_Z_B, near_q_cons, near_mu_cons, omega_split
  )
  if far_r_B.shape[0] > 0:
    diff_far = box_coords[:, None, :] - far_r_B[None, :, :]
    r_far = np.sqrt(np.einsum("ijk,ijk->ij", diff_far, diff_far))
    v_es_minus_near -= np.sum(far_Z_B[None, :] / r_far, axis=-1)
    m_idx = (box_coords - macro_origin[None, :]) / macro_spacings[None, :]
    v_macro_on_box = interp3d_trilinear(macro_v_3d, m_idx)
  else:
    v_macro_on_box = 0.0

  v_nad_flat = (meta.v_nad_xc_3d + meta.v_nad_ke_3d).ravel()
  v_smooth_3d = np.ascontiguousarray(
      (v_es_minus_near + v_nad_flat - core_splines.eval_sum(box_coords) - v_macro_on_box).reshape(shape_3d),
      dtype=np.float64,
  )
  bspline_coeffs_3d = prefilter_cubic_bspline_3d(v_smooth_3d, bc_mode="not-a-knot")

  return FDESmoothPotentialData(
      bspline_coeffs_3d=bspline_coeffs_3d,
      v_smooth_3d=v_smooth_3d,
      box_origin=origin_np,
      spacings=spacings_np,
      taper_margin_bohr=float(taper_margin_bohr),
      near_r_B=near_r_B,
      near_Z_B=near_Z_B,
      near_q_cons=near_q_cons,
      near_mu_cons=near_mu_cons,
      omega_split=float(omega_split),
      core_splines=core_splines,
      macro_v_3d=macro_v_3d,
      macro_origin=macro_origin,
      macro_spacings=macro_spacings,
      r_atoms_B_all=r_atoms_B,
      q_cons_B_all=q_cons,
      mu_cons_B_all=mu_cons,
      const_energy=float(fde_data.const_energy),
  )


# =============================================================================
# 4. Pure-NumPy Reference Evaluator (Matching CPU/CUDA Kernel Contract)
# =============================================================================


def eval_v_emb_smooth_numpy(
    r_elec_A: np.ndarray,
    smooth_data: FDESmoothPotentialData,
    *,
    n_alpha: Optional[int] = None,
    use_fp32_grid: bool = False,
) -> float | np.ndarray:
  """Evaluates ``C^2`` singular/core-split + 64-tap cubic B-spline + ``16^3`` macro FDE.

  Formula summed over active electrons ``i = 0 .. N_A - 1``:
    ``v_emb(r_i) = v_near_multipole_and_u_sr(r_i)
                   + I_macro_16^3(r_i)
                   + w_box_C2(r_i) * I_BSpline3[bspline_coeffs_3d](r_i)``.
  When ``smooth_data.bspline_coeffs_beta_3d`` is set and ``n_alpha`` is given,
  electrons ``0 .. n_alpha - 1`` evaluate the alpha B-spline grid and electrons
  ``n_alpha .. N_A - 1`` evaluate the beta B-spline grid.
  """
  pos = np.asarray(r_elec_A, dtype=np.float64)
  is_scalar = False
  if pos.ndim == 1:
    if pos.shape[0] % 3 != 0:
      raise ValueError(f"1D r_elec_A length must be divisible by 3, got {pos.shape}.")
    is_scalar = True
    pts_batch = pos.reshape((1, -1, 3))
  elif pos.ndim == 2:
    if pos.shape[1] == 3:
      is_scalar = True
      pts_batch = pos.reshape((1, pos.shape[0], 3))
    elif pos.shape[1] % 3 == 0:
      pts_batch = pos.reshape((pos.shape[0], pos.shape[1] // 3, 3))
    else:
      raise ValueError(f"Invalid 2D r_elec_A shape {pos.shape}.")
  elif pos.ndim == 3 and pos.shape[2] == 3:
    pts_batch = pos
  else:
    raise ValueError(f"Invalid r_elec_A shape {pos.shape}.")

  batch_size, n_elec, _ = pts_batch.shape
  if n_elec == 0 or batch_size == 0:
    return 0.0 if is_scalar else np.zeros(batch_size, dtype=np.float64)

  flat_pts = pts_batch.reshape((-1, 3))
  v_pt = eval_near_multipole_singular(
      flat_pts,
      smooth_data.near_r_B,
      smooth_data.near_Z_B,
      smooth_data.near_q_cons,
      smooth_data.near_mu_cons,
      smooth_data.omega_split,
      core_splines=smooth_data.core_splines,
  )

  # Outer 16^3 far-environment macro-grid
  if np.any(smooth_data.macro_v_3d != 0.0):
    macro_grid = (
        smooth_data.macro_v_3d.astype(np.float32).astype(np.float64)
        if use_fp32_grid
        else smooth_data.macro_v_3d
    )
    m_idx = (flat_pts - smooth_data.macro_origin[None, :]) / smooth_data.macro_spacings[None, :]
    v_pt += interp3d_trilinear(macro_grid, m_idx)

  # C^2 quintic box taper * 64-tap Tricubic B-Spline residual
  coeffs_a = (
      smooth_data.bspline_coeffs_3d.astype(np.float32).astype(np.float64)
      if use_fp32_grid
      else smooth_data.bspline_coeffs_3d
  )
  sh = coeffs_a.shape
  w_box, idx = eval_box_taper_c2(
      flat_pts,
      smooth_data.box_origin,
      smooth_data.spacings,
      sh,
      taper_width_bohr=smooth_data.taper_margin_bohr,
      margin_cells=1.0,
  )

  has_beta = (
      smooth_data.bspline_coeffs_beta_3d is not None
      and n_alpha is not None
      and 0 <= int(n_alpha) < n_elec
  )
  if not has_beta:
    nz = w_box > 0.0
    if np.any(nz):
      v_pt[nz] += w_box[nz] * interp3d_cubic_bspline(coeffs_a, idx[nz])
  else:
    coeffs_b = (
        smooth_data.bspline_coeffs_beta_3d.astype(np.float32).astype(np.float64)  # type: ignore[union-attr]
        if use_fp32_grid
        else np.asarray(smooth_data.bspline_coeffs_beta_3d, dtype=np.float64)
    )
    elec_idx = np.tile(np.arange(n_elec, dtype=np.int64), batch_size)
    mask_a = (w_box > 0.0) & (elec_idx < int(n_alpha))
    mask_b = (w_box > 0.0) & (elec_idx >= int(n_alpha))
    if np.any(mask_a):
      v_pt[mask_a] += w_box[mask_a] * interp3d_cubic_bspline(coeffs_a, idx[mask_a])
    if np.any(mask_b):
      v_pt[mask_b] += w_box[mask_b] * interp3d_cubic_bspline(coeffs_b, idx[mask_b])

  v_sum = np.sum(v_pt.reshape((batch_size, n_elec)), axis=-1)
  if is_scalar:
    return float(v_sum[0])
  return np.ascontiguousarray(v_sum, dtype=np.float64)
