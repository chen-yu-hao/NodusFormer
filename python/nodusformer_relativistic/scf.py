"""Zero-JAX PySCF 1c/2c ZORA SCF, SO-ECP GHF SCF, and exact 2e BP-SO integrals."""

from __future__ import annotations

import collections
from typing import Dict, Optional, Sequence, Tuple, Union
import warnings

import numpy as np

from nodusformer._bindings import import_ferminet_cpp

from .so_ecp import pyscf_mol_to_ao_basis, pyscf_mol_to_system_spec

SPEED_OF_LIGHT = 137.035999084

_PAULI_MATRICES = np.stack([
    np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128),
    np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=np.complex128),
    np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128),
])

_ZORA_GRID_LEVELS = (3, 5, 7, 9)
_ZORA_GRID_RTOL = 1e-3
_ZORA_GRID_CHUNK = 8192


def _levi_civita() -> np.ndarray:
  eps = np.zeros((3, 3, 3), dtype=np.float64)
  for a, b, c in ((0, 1, 2), (1, 2, 0), (2, 0, 1)):
    eps[a, b, c] = 1.0
    eps[a, c, b] = -1.0
  return eps


def _validate_target_mj(target_mj: float, nelec: Optional[int] = None) -> float:
  mj = float(target_mj)
  two_mj = round(2.0 * mj)
  if abs(2.0 * mj - two_mj) > 1e-8:
    raise ValueError(f"target_mj must be an integer or half-integer, got {target_mj}.")
  if nelec is not None and (two_mj - int(nelec)) % 2 != 0:
    raise ValueError(
        f"target_mj={target_mj} has wrong parity for nelec={nelec} "
        "(2*M_J must have the same parity as nelec)."
    )
  return 0.5 * two_mj


def _parity_sampling_points(npts: int = 64) -> np.ndarray:
  rng = np.random.default_rng(0)
  dirs = rng.normal(size=(npts, 3))
  dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
  radii = 10.0 ** rng.uniform(-3.0, 0.5, size=(npts, 1))
  return dirs * radii


def _ao_jz_matrix_2c(
    mol: pyscf.gto.Mole,
    s1c: np.ndarray,
    center: Optional[Sequence[float]] = None,
) -> np.ndarray:
  orig = (
      np.zeros(3, dtype=np.float64)
      if center is None
      else np.asarray(center, dtype=np.float64)
  )
  with mol.with_common_orig(orig):
    irxp = np.asarray(mol.intor("int1e_cg_irxp"), dtype=np.float64)
  lz_1c = -1.0j * irxp[2]
  jz_2c = np.kron(np.eye(2, dtype=np.complex128), lz_1c) + 0.5 * np.kron(
      np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128), s1c
  )
  return 0.5 * (jz_2c + jz_2c.conj().T)


def _resolve_degeneracies_by_operator(
    e_vals: np.ndarray,
    mo_coeff: np.ndarray,
    op_mat: np.ndarray,
    tol: float = 1e-6,
    descending: bool = False,
) -> np.ndarray:
  c_out = np.array(mo_coeff, dtype=np.complex128, copy=True)
  idx_start = 0
  n_mo = len(e_vals)
  while idx_start < n_mo:
    idx_end = idx_start + 1
    while idx_end < n_mo and abs(e_vals[idx_end] - e_vals[idx_start]) < tol:
      idx_end += 1
    if idx_end - idx_start > 1:
      c_deg = c_out[:, idx_start:idx_end]
      sub = c_deg.conj().T @ op_mat @ c_deg
      sub = 0.5 * (sub + sub.conj().T)
      _, u_deg = np.linalg.eigh(-sub if descending else sub)
      c_out[:, idx_start:idx_end] = c_deg @ u_deg
    idx_start = idx_end
  return c_out


def _select_min_energy_mj_occupation(
    e_vals: np.ndarray,
    mj_vals: np.ndarray,
    nelec: int,
    target_mj: float,
) -> list[int]:
  n_cand = min(len(e_vals), nelec + 24)
  mj_twice = np.round(2.0 * mj_vals[:n_cand]).astype(int)
  target_twice = int(round(2.0 * target_mj))
  dp = {(0, 0): (0.0, ())}
  for i in range(n_cand):
    ndp = dict(dp)
    e_i = float(e_vals[i])
    m_i = int(mj_twice[i])
    for (cnt, sm), (en, idxs) in dp.items():
      if cnt < nelec:
        key = (cnt + 1, sm + m_i)
        cand = (en + e_i, idxs + (i,))
        if key not in ndp or cand[0] < ndp[key][0]:
          ndp[key] = cand
    dp = ndp
  if (nelec, target_twice) not in dp:
    raise ValueError(
        f"Cannot occupy {nelec} spinors with total M_J={target_mj} "
        f"from the lowest {n_cand} basis spinors."
    )
  return list(dp[(nelec, target_twice)][1])


def zora_core_hamiltonian(
    mol: pyscf.gto.Mole,
    charges: Optional[Sequence[float]] = None,
    *,
    speed_of_light: float = SPEED_OF_LIGHT,
    zora_potential: str = "nuclear",
    spin_orbit: bool = False,
    so_screening: str = "none",
    grid_level: Optional[int] = None,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
  """Builds `(h1_1c, h_so_2c)` using `ferminet_cpp.ZoraEvaluator` on Becke grids."""
  import pyscf.dft.gen_grid
  import pyscf.dft.numint

  fc = import_ferminet_cpp()
  if not getattr(mol, "_built", False):
    mol.build()
  if so_screening not in ("none", "boettger"):
    raise ValueError(f"Unknown spin-orbit screening model: {so_screening}")

  sys_spec = pyscf_mol_to_system_spec(mol, use_effective_charges=False)
  if charges is not None:
    if len(charges) != mol.natm:
      raise ValueError(f"Expected {mol.natm} charges, got {len(charges)}.")
    coords_bohr = np.asarray(mol.atom_coords(unit="Bohr"), dtype=np.float64)
    atoms = [
        fc.Atom(
            mol.atom_symbol(ia),
            int(round(float(charges[ia]))),
            coords_bohr[ia].tolist(),
            float(charges[ia]),
            0,
        )
        for ia in range(mol.natm)
    ]
    sys_spec = fc.SystemSpec(atoms, list(mol.nelec))

  zora_eval = fc.ZoraEvaluator(
      sys_spec,
      potential=zora_potential,
      speed_of_light=float(speed_of_light),
      spin_orbit=bool(spin_orbit),
      so_screening=so_screening,
  )

  nao = mol.nao
  t_exact = np.asarray(mol.intor("int1e_kin"), dtype=np.float64)
  t_norm = np.maximum(np.sqrt(np.outer(np.diag(t_exact), np.diag(t_exact))), 1e-30)
  levels = _ZORA_GRID_LEVELS if grid_level is None else (int(grid_level),)

  quad_err = float("inf")
  t_1c = np.zeros((nao, nao), dtype=np.float64)
  m_ab = np.zeros((3, 3, nao, nao), dtype=np.float64)
  used_level = levels[-1]

  for level in levels:
    used_level = level
    grids = pyscf.dft.gen_grid.Grids(mol)
    grids.level = level
    grids.build()
    coords = np.ascontiguousarray(grids.coords, dtype=np.float64)
    weights = np.asarray(grids.weights, dtype=np.float64)

    k_val, w_so = zora_eval.eval_grid_k_and_so(coords)
    k_val = np.where(np.isfinite(k_val), k_val, 0.0)
    w_so = np.where(np.isfinite(w_so), w_so, 0.0)

    t_nr = np.zeros((nao, nao), dtype=np.float64)
    t_1c.fill(0.0)
    m_ab.fill(0.0)
    for start in range(0, len(weights), _ZORA_GRID_CHUNK):
      chunk = slice(start, start + _ZORA_GRID_CHUNK)
      ao1 = np.asarray(
          pyscf.dft.numint.eval_ao(mol, coords[chunk], deriv=1),
          dtype=np.float64,
      )
      grad_ao = ao1[1:4]
      wts = weights[chunk]
      t_nr += 0.5 * np.einsum("g,dgu,dgv->uv", wts, grad_ao, grad_ao)
      t_1c += np.einsum("g,dgu,dgv->uv", wts * k_val[chunk], grad_ao, grad_ao)
      if spin_orbit:
        m_ab += np.einsum(
            "ga,gu,bgv->abuv",
            wts[:, None] * w_so[chunk],
            ao1[0],
            grad_ao,
            optimize=True,
        )
    quad_err = float(np.max(np.abs(t_nr - t_exact) / t_norm))
    if quad_err < _ZORA_GRID_RTOL:
      break

  if quad_err >= _ZORA_GRID_RTOL:
    warnings.warn(
        f"ZORA core Hamiltonian: grid level {used_level} integrates the kinetic "
        f"matrix to relative error {quad_err:.2e} (>= {_ZORA_GRID_RTOL:.1e}).",
        RuntimeWarning,
    )

  t_1c = 0.5 * (t_1c + t_1c.T)
  h1_1c = t_1c + np.asarray(mol.intor("int1e_nuc"), dtype=np.float64)
  if not spin_orbit:
    return h1_1c, None

  h_so_2c = -1.0j * np.einsum(
      "cab,cst,abuv->sutv",
      _levi_civita(),
      _PAULI_MATRICES,
      m_ab,
      optimize=True,
  ).reshape(2 * nao, 2 * nao)
  h_so_2c = 0.5 * (h_so_2c + h_so_2c.conj().T)
  return h1_1c, h_so_2c


def _solve_2c_ghf_from_core(
    mol: pyscf.gto.Mole,
    h1_1c: np.ndarray,
    h_so_2c: np.ndarray,
    *,
    parity: int = 0,
    target_mj: Optional[float] = None,
    center: Optional[Sequence[float]] = None,
) -> Tuple[np.ndarray, float]:
  """Solves 2c GHF `(h1_1c I_2 + h_so_2c)` and returns `(c_ghf, e_tot)`."""
  import pyscf.dft.numint
  import pyscf.scf
  import scipy.linalg

  s1c = np.asarray(mol.intor("int1e_ovlp"), dtype=np.float64)
  nao = mol.nao
  nelec = mol.nelectron
  h1_2c = np.kron(np.eye(2, dtype=np.complex128), h1_1c) + h_so_2c
  s2c = np.kron(np.eye(2, dtype=np.complex128), s1c)
  if target_mj is not None:
    target_mj = _validate_target_mj(target_mj, nelec=nelec)

  if nelec == 1:
    e2, c_ghf = scipy.linalg.eigh(h1_2c, s2c)
    if target_mj is not None:
      jz_2c = _ao_jz_matrix_2c(mol, s1c, center=center)
      c_ghf = _resolve_degeneracies_by_operator(e2, c_ghf, jz_2c)
      mj_vals = np.real(np.einsum("ai,ab,bi->i", c_ghf.conj(), jz_2c, c_ghf))
      mask = np.abs(mj_vals - target_mj) < 1e-2
      if parity in (-1, 1):
        pts = _parity_sampling_points()
        ao_p = np.asarray(pyscf.dft.numint.eval_ao(mol, pts, deriv=0), dtype=np.float64)
        ao_m = np.asarray(pyscf.dft.numint.eval_ao(mol, -pts, deriv=0), dtype=np.float64)
        up_p, dn_p = ao_p @ c_ghf[:nao], ao_p @ c_ghf[nao:]
        up_m, dn_m = ao_m @ c_ghf[:nao], ao_m @ c_ghf[nao:]
        num = np.sum(np.abs(up_p + parity * up_m) ** 2 + np.abs(dn_p + parity * dn_m) ** 2, axis=0)
        den = 2.0 * np.sum(
            np.abs(up_p) ** 2 + np.abs(dn_p) ** 2 + np.abs(up_m) ** 2 + np.abs(dn_m) ** 2,
            axis=0,
        )
        mask = mask & ((num / np.maximum(den, 1e-30)) > 0.9)
      if np.any(mask):
        matching = np.where(mask)[0]
        rest = np.where(~mask)[0]
        order = np.concatenate([matching, rest])
        c_ghf = c_ghf[:, order]
        e2 = e2[order]
    elif parity in (-1, 1):
      pts = _parity_sampling_points()
      ao_p = np.asarray(pyscf.dft.numint.eval_ao(mol, pts, deriv=0), dtype=np.float64)
      ao_m = np.asarray(pyscf.dft.numint.eval_ao(mol, -pts, deriv=0), dtype=np.float64)
      up_p, dn_p = ao_p @ c_ghf[:nao], ao_p @ c_ghf[nao:]
      up_m, dn_m = ao_m @ c_ghf[:nao], ao_m @ c_ghf[nao:]
      num = np.sum(np.abs(up_p + parity * up_m) ** 2 + np.abs(dn_p + parity * dn_m) ** 2, axis=0)
      den = 2.0 * np.sum(
          np.abs(up_p) ** 2 + np.abs(dn_p) ** 2 + np.abs(up_m) ** 2 + np.abs(dn_m) ** 2,
          axis=0,
      )
      match = num / np.maximum(den, 1e-30)
      if np.any(match > 0.9):
        matching = np.where(match > 0.9)[0]
        rest = np.where(match <= 0.9)[0]
        deg = matching[np.abs(e2[matching] - e2[matching[0]]) < 1e-7]
        if len(deg) > 1:
          sz_2c = 0.5 * np.kron(
              np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128), s1c
          )
          c_deg = c_ghf[:, deg]
          sz_sub = c_deg.conj().T @ sz_2c @ c_deg
          sz_sub = 0.5 * (sz_sub + sz_sub.conj().T)
          _, u_deg = np.linalg.eigh(-sz_sub)
          c_ghf[:, deg] = c_deg @ u_deg
        order = np.concatenate([matching, rest])
        c_ghf = c_ghf[:, order]
        e2 = e2[order]
    return c_ghf, float(e2[0] + mol.energy_nuc())

  mf_sph = pyscf.scf.addons.frac_occ(pyscf.scf.RHF(mol))
  mf_sph.get_hcore = lambda *args: h1_1c
  mf_sph.max_cycle = 200
  mf_sph.verbose = 0
  mf_sph.kernel()
  f_avg = mf_sph.get_fock()
  f0_2c = np.kron(np.eye(2, dtype=np.complex128), f_avg) + h_so_2c
  e0, c0 = scipy.linalg.eigh(f0_2c, s2c)
  e_tot = float("nan")

  if target_mj is not None:
    jz_2c = _ao_jz_matrix_2c(mol, s1c, center=center)
    c0 = _resolve_degeneracies_by_operator(e0, c0, jz_2c)
    mj0 = np.real(np.einsum("ai,ab,bi->i", c0.conj(), jz_2c, c0))
    occ_idx0 = _select_min_energy_mj_occupation(e0, mj0, nelec, target_mj)
    sector_counts = collections.Counter(int(round(2.0 * mj0[i])) for i in occ_idx0)
    dm0_mj = c0[:, occ_idx0] @ c0[:, occ_idx0].conj().T

    def _get_occ_mj(mo_energy, mo_coeff):
      c_loc = _resolve_degeneracies_by_operator(mo_energy, mo_coeff, jz_2c, tol=1e-7)
      mj_cur = np.real(np.einsum("ai,ab,bi->i", c_loc.conj(), jz_2c, c_loc))
      mj_2 = np.round(2.0 * mj_cur).astype(int)
      occ = np.zeros(len(mo_energy), dtype=np.float64)
      for sec, need in sector_counts.items():
        cand = [i for i in range(len(mo_energy)) if mj_2[i] == sec]
        cand.sort(key=lambda i: mo_energy[i])
        for i in cand[:need]:
          occ[i] = 1.0
      return occ

    m = pyscf.scf.GHF(mol)
    m.get_hcore = lambda *args: h1_2c
    m.max_cycle = 200
    m.verbose = 0
    orig_eig = m.eig

    def _eig_mj(h, s, *args, **kwargs):
      e_v, c_v = orig_eig(h, s, *args, **kwargs)
      return e_v, _resolve_degeneracies_by_operator(e_v, c_v, jz_2c, tol=1e-7)

    m.eig = _eig_mj
    m.get_occ = _get_occ_mj
    m.kernel(dm0=dm0_mj)
    e_tot = float(np.real(m.e_tot))
    if m.mo_coeff is not None and m.mo_occ is not None:
      c_raw = np.asarray(m.mo_coeff, dtype=np.complex128)
      occ_i = np.where(np.asarray(m.mo_occ) > 0.5)[0]
      virt_i = np.where(np.asarray(m.mo_occ) <= 0.5)[0]
      if len(occ_i) == nelec:
        c_ghf = c_raw[:, np.concatenate([occ_i, virt_i])]
      else:
        rest0 = [i for i in range(c0.shape[1]) if i not in set(occ_idx0)]
        c_ghf = c0[:, list(occ_idx0) + rest0]
    else:
      rest0 = [i for i in range(c0.shape[1]) if i not in set(occ_idx0)]
      c_ghf = c0[:, list(occ_idx0) + rest0]
  else:
    sz_2c = 0.5 * np.kron(
        np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128), s1c
    )
    c0 = _resolve_degeneracies_by_operator(e0, c0, sz_2c, tol=1e-7, descending=True)
    dm0_sph = c0[:, :nelec] @ c0[:, :nelec].conj().T
    candidates = []
    for seed, dm_init in enumerate([dm0_sph, dm0_sph]):
      m = pyscf.scf.GHF(mol)
      m.get_hcore = lambda *args: h1_2c
      m.max_cycle = 200
      m.verbose = 0
      if seed > 0:
        rng = np.random.default_rng(seed)
        noise = 0.03 * (
            rng.normal(size=dm_init.shape) + 1.0j * rng.normal(size=dm_init.shape)
        )
        dm_init = dm_init + noise + noise.conj().T
      m.kernel(dm0=dm_init)
      if m.mo_coeff is not None:
        candidates.append((bool(m.converged), float(np.real(m.e_tot)), m))
    converged = [item for item in candidates if item[0]]
    if converged:
      best = min(converged, key=lambda item: item[1])
      e_tot = best[1]
      c_ghf = np.asarray(best[2].mo_coeff, dtype=np.complex128)
    elif candidates:
      best = min(candidates, key=lambda item: item[1])
      e_tot = best[1]
      c_ghf = np.asarray(best[2].mo_coeff, dtype=np.complex128)
    else:
      c_ghf = c0
  return c_ghf, e_tot


def _build_spinor_ghf_spec(
    mol: pyscf.gto.Mole,
    c_ghf: np.ndarray,
    *,
    use_effective_charges: bool,
) -> fc.SpinorGhfSpec:
  fc = import_ferminet_cpp()
  nao = mol.nao
  nelec = mol.nelectron
  sys_spec = pyscf_mol_to_system_spec(mol, use_effective_charges=use_effective_charges)
  basis = pyscf_mol_to_ao_basis(mol)
  c_occ = np.ascontiguousarray(c_ghf[: 2 * nao, :nelec], dtype=np.complex128)
  return fc.SpinorGhfSpec(
      sys_spec,
      basis,
      np.ascontiguousarray(c_occ.real, dtype=np.float64),
      np.ascontiguousarray(c_occ.imag, dtype=np.float64),
  )


def run_zora_scf(
    mol: pyscf.gto.Mole,
    charges: Optional[Sequence[float]] = None,
    *,
    speed_of_light: float = SPEED_OF_LIGHT,
    zora_potential: str = "nuclear",
    spin_orbit: bool = False,
    so_screening: str = "none",
    restricted: Optional[bool] = None,
    parity: int = 0,
    target_mj: Optional[float] = None,
    center: Optional[Sequence[float]] = None,
    grid_level: Optional[int] = None,
) -> Tuple[Union[fc.ScfWavefunction, fc.SpinorGhfSpec], np.ndarray, float]:
  """Runs 1c-ZORA RHF/UHF (`ScfWavefunction`) or 2c-ZORA GHF (`SpinorGhfSpec`).

  Returns:
    `(target_obj, mo_coeff, e_tot)` where `target_obj` is ready for
    `trainer.set_scf(...)` (scalar ZORA) or `trainer.set_spinor_ghf(...)` (2c `zora_so`).
  """
  import pyscf.dft.numint
  import pyscf.scf
  import scipy.linalg

  fc = import_ferminet_cpp()
  if not getattr(mol, "_built", False):
    mol.build()
  if mol.cart:
    raise ValueError("`run_zora_scf` requires spherical GTOs (`mol.cart == False`).")

  h1_1c, h_so_2c = zora_core_hamiltonian(
      mol,
      charges=charges,
      speed_of_light=speed_of_light,
      zora_potential=zora_potential,
      spin_orbit=spin_orbit,
      so_screening=so_screening,
      grid_level=grid_level,
  )
  s1c = np.asarray(mol.intor("int1e_ovlp"), dtype=np.float64)

  if not spin_orbit:
    na, nb = mol.nelec
    use_rhf = (na == nb) if restricted is None else bool(restricted)
    mf1 = pyscf.scf.RHF(mol) if use_rhf else pyscf.scf.UHF(mol)
    mf1.get_hcore = lambda *args: h1_1c
    mf1.max_cycle = 200
    mf1.verbose = 0
    e_tot = float(np.real(mf1.kernel()))

    if parity in (-1, 1) and mol.nelectron == 1:
      e1, c1 = scipy.linalg.eigh(h1_1c, s1c)
      pts = _parity_sampling_points()
      ao_p = np.asarray(pyscf.dft.numint.eval_ao(mol, pts, deriv=0), dtype=np.float64)
      ao_m = np.asarray(pyscf.dft.numint.eval_ao(mol, -pts, deriv=0), dtype=np.float64)
      mo_p, mo_m = ao_p @ c1, ao_m @ c1
      num = np.sum(np.abs(mo_p + parity * mo_m) ** 2, axis=0)
      den = 2.0 * np.sum(np.abs(mo_p) ** 2 + np.abs(mo_m) ** 2, axis=0)
      match = num / np.maximum(den, 1e-30)
      if np.any(match > 0.9):
        matching = np.where(match > 0.9)[0]
        rest = np.where(match <= 0.9)[0]
        deg = matching[np.abs(e1[matching] - e1[matching[0]]) < 1e-7]
        if len(deg) > 1:
          z_proj = np.sum(pts[:, 2:3] * mo_p[:, deg], axis=0)
          if np.linalg.norm(z_proj) > 1e-12:
            _, u_deg = np.linalg.eigh(-np.outer(z_proj, z_proj))
            c1[:, deg] = c1[:, deg] @ u_deg
        order = np.concatenate([matching, rest])
        c_ord = c1[:, order]
        e_tot = float(e1[order[0]] + mol.energy_nuc())
        mo_coeff = c_ord if use_rhf else np.stack([c_ord, c_ord], axis=0)
      else:
        mo_coeff = np.asarray(mf1.mo_coeff, dtype=np.float64)
    else:
      mo_coeff = np.asarray(mf1.mo_coeff, dtype=np.float64)

    sys_spec = pyscf_mol_to_system_spec(mol, use_effective_charges=False)
    basis = pyscf_mol_to_ao_basis(mol)
    if mo_coeff.ndim == 2:
      c_a = np.ascontiguousarray(mo_coeff[:, : max(na, 0)], dtype=np.float64)
      scf_wf = fc.ScfWavefunction(sys_spec, basis, c_a, None)
    else:
      c_a = np.ascontiguousarray(mo_coeff[0][:, : max(na, 0)], dtype=np.float64)
      c_b = np.ascontiguousarray(mo_coeff[1][:, : max(nb, 0)], dtype=np.float64)
      scf_wf = fc.ScfWavefunction(sys_spec, basis, c_a, c_b)
    return scf_wf, mo_coeff, e_tot

  assert h_so_2c is not None
  c_ghf, e_tot = _solve_2c_ghf_from_core(
      mol, h1_1c, h_so_2c, parity=parity, target_mj=target_mj, center=center
  )
  spec = _build_spinor_ghf_spec(mol, c_ghf, use_effective_charges=False)
  return spec, c_ghf, e_tot


def so_ecp_core_hamiltonian(
    mol: pyscf.gto.Mole,
) -> Tuple[np.ndarray, np.ndarray]:
  """Returns `(h1_1c, h_so_2c)` for a PySCF molecule with `ECPscalar` & `ECPso`."""
  if not getattr(mol, "_built", False):
    mol.build()
  nao = mol.nao
  h1_1c = (
      np.asarray(mol.intor("int1e_kin"), dtype=np.float64)
      + np.asarray(mol.intor("int1e_nuc"), dtype=np.float64)
  )
  if mol.has_ecp():
    h1_1c = h1_1c + np.asarray(mol.intor("ECPscalar"), dtype=np.float64)
  h1_1c = 0.5 * (h1_1c + h1_1c.T)
  if mol.has_ecp_soc():
    s_pauli = 0.5 * _PAULI_MATRICES
    ecpso = np.asarray(mol.intor("ECPso"), dtype=np.float64)
    h_so_2c = np.einsum("sxy,spq->xpyq", -1.0j * s_pauli, ecpso).reshape(
        2 * nao, 2 * nao
    )
    h_so_2c = 0.5 * (h_so_2c + h_so_2c.conj().T)
  else:
    h_so_2c = np.zeros((2 * nao, 2 * nao), dtype=np.complex128)
  return h1_1c, h_so_2c


def run_so_ecp_scf(
    mol: pyscf.gto.Mole,
    *,
    parity: int = 0,
    target_mj: Optional[float] = None,
    center: Optional[Sequence[float]] = None,
) -> Tuple[fc.SpinorGhfSpec, np.ndarray, float]:
  """Runs 2c-SO-ECP GHF (`AREP + SOREP`) and returns `(SpinorGhfSpec, c_ghf, e_tot)`."""
  if not getattr(mol, "_built", False):
    mol.build()
  if mol.cart:
    raise ValueError("`run_so_ecp_scf` requires spherical GTOs (`mol.cart == False`).")

  h1_1c, h_so_2c = so_ecp_core_hamiltonian(mol)
  c_ghf, e_tot = _solve_2c_ghf_from_core(
      mol, h1_1c, h_so_2c, parity=parity, target_mj=target_mj, center=center
  )
  spec = _build_spinor_ghf_spec(mol, c_ghf, use_effective_charges=True)
  return spec, c_ghf, e_tot


def pyscf_ghf_bp_so_2e(
    mol: pyscf.gto.Mole,
    mo_occ: np.ndarray,
    *,
    speed_of_light: float = SPEED_OF_LIGHT,
) -> Dict[str, float]:
  """Exact analytical `<Psi_GHF | H_SSO, H_SOO | Psi_GHF>` via `int2e_p1vxp1`."""
  if not getattr(mol, "_built", False):
    mol.build()
  nao = mol.nao_nr()
  c_arr = np.asarray(mo_occ, dtype=np.complex128)
  if c_arr.ndim == 2:
    c_arr = c_arr.reshape(2, nao, -1)
  elif c_arr.shape[:2] != (2, nao):
    raise ValueError(
        f"Expected mo_occ shape (2, {nao}, nelec) or ({2 * nao}, nelec), got {c_arr.shape}."
    )
  d_mat = np.einsum("smp,tnp->smtn", c_arr.conj(), c_arr)
  g_int = mol.intor("int2e_p1vxp1")
  d_spin = np.einsum("ast,smtn->amn", _PAULI_MATRICES, d_mat)
  d_chg = np.einsum("smsn->mn", d_mat)

  pref_sso = 1.0j / (4.0 * speed_of_light ** 2)
  pref_soo = 1.0j / (2.0 * speed_of_light ** 2)

  sso_j = pref_sso * np.einsum("amn,lg,amnlg->", d_spin, d_chg, g_int)
  a_sso = np.einsum("ast,ultn->aulsn", _PAULI_MATRICES, d_mat)
  sso_k = -pref_sso * np.einsum("smug,aulsn,amnlg->", d_mat, a_sso, g_int)

  soo_j = pref_soo * np.einsum("mn,alg,amnlg->", d_chg, d_spin, g_int)
  b_soo = np.einsum("aut,smtg->asmug", _PAULI_MATRICES, d_mat)
  soo_k = -pref_soo * np.einsum("asmug,ulsn,amnlg->", b_soo, d_mat, g_int)

  sso = sso_j + sso_k
  soo = soo_j + soo_k
  tot = sso + soo
  max_imag = float(
      max(abs(sso_j.imag), abs(sso_k.imag), abs(soo_j.imag), abs(soo_k.imag))
  )
  return {
      "sso_j": float(sso_j.real),
      "sso_k": float(sso_k.real),
      "sso": float(sso.real),
      "soo_j": float(soo_j.real),
      "soo_k": float(soo_k.real),
      "soo": float(soo.real),
      "total": float(tot.real),
      "max_imag": max_imag,
  }
