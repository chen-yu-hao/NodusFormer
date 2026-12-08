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

"""Core-hole Delta-SCF (UHF + MOM / SOSCF) and PySCF -> NodusFormer bridge.

Prepares a normalized localized 1s core orbital ``chi``, optional Delta-SCF
pretraining determinant, and ``ferminet_cpp.CoreOrbitalSpec`` without any JAX
dependency.
"""

from __future__ import annotations

import dataclasses
import logging
import os
from typing import Any, Mapping, Optional, Sequence, Tuple

import numpy as np
import pyscf.gto
import pyscf.scf

HARTREE_TO_EV = 27.211386245988  # CODATA 2018
_REFERENCE_1S_BASIS = "sto-3g"
_logger = logging.getLogger(__name__)


def _import_ferminet_cpp() -> Any:
  try:
    import ferminet_cpp  # type: ignore[import-not-found]
  except ImportError as exc:
    raise ImportError(
        "Could not import NodusFormer C++/CUDA extension 'ferminet_cpp'. "
        "Ensure <build_dir>/python is on PYTHONPATH."
    ) from exc
  return ferminet_cpp


def basis_per_element(symbols: Sequence[str], basis: Any) -> Any:
  """Returns ``basis``, or a per-element dict if some elements lack it.

  Core-valence sets (``cc-pCVXZ``, ``cc-pwCVXZ``) are not defined for H and He;
  for those elements the corresponding valence set (``cc-pVXZ``) is used.
  """
  if not isinstance(basis, str):
    return basis
  per_element: dict[str, str] = {}
  for symbol in set(symbols):
    try:
      pyscf.gto.basis.load(basis, symbol)
      per_element[symbol] = basis
    except Exception:  # pylint: disable=broad-except
      fallback = basis.lower().replace("pwcv", "pv").replace("pcv", "pv")
      if fallback == basis.lower():
        raise
      _logger.info("Basis %s not available for %s; using %s.", basis, symbol, fallback)
      per_element[symbol] = fallback
  if all(b == basis for b in per_element.values()):
    return basis
  return per_element


def _normalize_atom_list(atoms: Any) -> list[tuple[str, tuple[float, float, float]]]:
  """Accepts ``ferminet_cpp.Atom`` objects or ``(symbol, (x, y, z))`` pairs."""
  out: list[tuple[str, tuple[float, float, float]]] = []
  for atom in atoms:
    if hasattr(atom, "symbol") and hasattr(atom, "coords"):
      c = tuple(float(v) for v in atom.coords)
      out.append((str(atom.symbol), (c[0], c[1], c[2])))
    elif isinstance(atom, (tuple, list)) and len(atom) == 2:
      c = tuple(float(v) for v in atom[1])
      out.append((str(atom[0]), (c[0], c[1], c[2])))
    else:
      raise TypeError(f"Unsupported atom entry: {atom!r}")
  return out


def build_pyscf_mol(
    atoms: Sequence[Any],
    nspins: Tuple[int, int],
    basis: Any = "cc-pCVTZ",
    unit: str = "bohr",
    pyscf_mol: Optional[pyscf.gto.Mole] = None,
) -> pyscf.gto.Mole:
  """Builds an all-electron PySCF ``Mole`` (default Bohr) for the QMC system."""
  if pyscf_mol is not None:
    mol = pyscf_mol.copy()
    mol.basis = basis_per_element(
        [mol.atom_pure_symbol(i) for i in range(mol.natm)], basis
    )
    mol.verbose = 0
    mol.build()
    if tuple(mol.nelec) != (int(nspins[0]), int(nspins[1])):
      raise ValueError(f"pyscf_mol has nelec={mol.nelec} but nspins={nspins}.")
    return mol

  atom_pairs = _normalize_atom_list(atoms)
  symbols = [sym for sym, _ in atom_pairs]
  nuclear_charge = sum(int(pyscf.gto.charge(sym)) for sym in symbols)
  mol = pyscf.gto.Mole(
      atom=[[sym, list(xyz)] for sym, xyz in atom_pairs],
      unit=unit,
  )
  mol.basis = basis_per_element(symbols, basis)
  mol.charge = nuclear_charge - (int(nspins[0]) + int(nspins[1]))
  mol.spin = int(nspins[0]) - int(nspins[1])
  mol.verbose = 0
  mol.build()
  return mol


def reference_1s_overlap(mol: pyscf.gto.Mole, atom_index: int) -> np.ndarray:
  """Returns ``<mu | 1s_ref(A)>`` for all AOs ``mu`` of ``mol`` (shape ``(nao,)``).

  ``1s_ref(A)`` is the normalized STO-3G 1s function of atom ``A``, used solely
  to identify 1s character on ``A`` (never as ``chi`` itself).
  """
  symbol = mol.atom_pure_symbol(atom_index)
  z = int(mol.atom_charge(atom_index))
  ref = pyscf.gto.Mole(
      atom=[[symbol, mol.atom_coord(atom_index)]],
      basis={symbol: _REFERENCE_1S_BASIS},
      unit="bohr",
      spin=z % 2,
      verbose=0,
  )
  ref.build()
  s_cross = pyscf.gto.intor_cross("int1e_ovlp", mol, ref)
  return np.asarray(s_cross[:, 0], dtype=np.float64)


def num_core_orbitals(mol: pyscf.gto.Mole) -> int:
  """Number of 1s core orbitals per spin channel (atoms with Z > 2)."""
  return sum(1 for i in range(mol.natm) if mol.atom_charge(i) > 2)


def localized_core_orbital(
    mol: pyscf.gto.Mole,
    mo_coeff: np.ndarray,
    mo_occ: np.ndarray,
    mo_energy: np.ndarray,
    atom_index: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
  """Localizes the 1s orbital of atom ``A`` within the occupied core subspace.

  For symmetric homonuclear molecules (e.g. N2, CO2, C2H2), canonical MOs are
  delocalized 1sigma_g / 1sigma_u combinations; projecting ``1s_ref(A)`` onto the
  occupied core subspace breaks symmetry cleanly and isolates the 1s orbital on
  atom ``A``.
  """
  occ_idx = np.where(mo_occ > 0.5)[0]
  occ_idx = occ_idx[np.argsort(mo_energy[occ_idx], kind="stable")]
  n_core = num_core_orbitals(mol)
  if n_core < 1 or n_core > len(occ_idx):
    raise ValueError(
        f"Cannot identify core orbitals: n_core={n_core}, n_occ={len(occ_idx)}."
    )
  core = mo_coeff[:, occ_idx[:n_core]]
  s_ref = reference_1s_overlap(mol, atom_index)
  v = core.T @ s_ref
  v_norm = float(np.linalg.norm(v))
  if v_norm < 0.5:
    raise ValueError(
        f"Occupied core subspace has little 1s character on atom {atom_index}: "
        f"|P 1s_ref| = {v_norm:.3f}."
    )
  v = v / v_norm
  q, _ = np.linalg.qr(np.column_stack([v, np.eye(n_core)]))
  q = q[:, :n_core]
  q[:, 0] *= np.sign(q[:, 0] @ v)
  rotated = core @ q
  return rotated[:, 0], rotated[:, 1:], mo_coeff[:, occ_idx[n_core:]]


def orbital_norm(mol: pyscf.gto.Mole, coeff: np.ndarray) -> float:
  """Returns ``c^T S c`` in PySCF's AO overlap metric."""
  c = np.asarray(coeff, dtype=np.float64)
  return float(c @ mol.intor("int1e_ovlp") @ c)


def occupation_in_determinant(
    mol: pyscf.gto.Mole,
    chi: np.ndarray,
    occupied: np.ndarray,
) -> float:
  """Analytic ``<N_chi>`` for a single determinant: ``sum_i |c_chi^T S c_i|^2``."""
  s = mol.intor("int1e_ovlp")
  return float(np.sum((np.asarray(chi, dtype=np.float64) @ s @ occupied) ** 2))


def _reference_mol(
    mol: pyscf.gto.Mole,
    hole_spin: int,
    add_electron: bool,
) -> pyscf.gto.Mole:
  ref = mol.copy()
  if add_electron:
    ref.charge = mol.charge - 1
    ref.spin = mol.spin - 1 if hole_spin == 1 else mol.spin + 1
  ref.verbose = 0
  ref.build()
  return ref


def _run_uhf(mol: pyscf.gto.Mole, conv_tol: float, max_cycle: int) -> Any:
  mf = pyscf.scf.UHF(mol)
  mf.conv_tol = conv_tol
  mf.max_cycle = max_cycle
  mf.verbose = 0
  mf.kernel()
  if not mf.converged:
    _logger.warning("Reference UHF for nelec=%s did not converge.", mol.nelec)
  return mf


@dataclasses.dataclass
class DeltaScfResult:
  """Result of a core-hole Delta-SCF (UHF + MOM / SOSCF) calculation.

  ``mo_coeff`` has shape ``(2, nao, nmo)`` reordered so the occupied orbitals of
  each spin occupy the first ``nspins[s]`` columns (Aufbau-compatible for
  NodusFormer pretraining) and, in ``hole_spin``, the localized hole orbital is
  column ``nspins[hole_spin]``.
  """

  mol: pyscf.gto.Mole
  mo_coeff: np.ndarray
  mo_occ: np.ndarray
  mo_energy: np.ndarray
  hole_spin: int
  hole_index: int
  hole_coeff: np.ndarray
  initial_hole_coeff: np.ndarray
  hole_overlap: float
  energy: float
  reference_energy: float
  converged: bool

  @property
  def binding_energy_ev(self) -> float:
    return (self.energy - self.reference_energy) * HARTREE_TO_EV


def delta_scf(
    mol: pyscf.gto.Mole,
    atom_index: int = 0,
    hole_spin: int = 1,
    conv_tol: float = 1e-10,
    max_cycle: int = 200,
) -> DeltaScfResult:
  """Core-hole Delta-SCF using UHF + MOM with automatic UHF-SOSCF fallback.

  1. Run UHF on the N-electron reference (one electron added to ``hole_spin``).
  2. Localize the 1s orbital of ``atom_index`` in the occupied core subspace of
     ``hole_spin`` and vacate it.
  3. Run UHF + MOM on the (N-1)-electron cation; if DIIS oscillates (e.g. CO+
     C 1s), automatically retry with second-order UHF-SOSCF (``mf.newton()``)
     preserving the MOM occupation constraints.
  4. Identify ``chi`` as the unoccupied orbital in ``hole_spin`` with maximal
     overlap with the initial localized 1s hole.
  """
  if mol.charge < 1:
    raise ValueError(
        f"Delta-SCF expects the (N-1)-electron core-hole cation, got charge={mol.charge}."
    )
  ref = _reference_mol(mol, hole_spin, add_electron=True)
  mf_ref = _run_uhf(ref, conv_tol, max_cycle)
  s = int(hole_spin)
  hole0, core_rest, other_occ = localized_core_orbital(
      ref, mf_ref.mo_coeff[s], mf_ref.mo_occ[s], mf_ref.mo_energy[s], atom_index
  )
  virt = mf_ref.mo_coeff[s][:, mf_ref.mo_occ[s] < 0.5]
  occupied = np.column_stack([core_rest, other_occ])
  mo_init = [None, None]
  occ_init = [None, None]
  mo_init[s] = np.column_stack([hole0, occupied, virt])
  occ_init[s] = np.concatenate(
      [[0.0], np.ones(occupied.shape[1]), np.zeros(virt.shape[1])]
  )
  o = 1 - s
  mo_init[o] = mf_ref.mo_coeff[o]
  occ_init[o] = mf_ref.mo_occ[o]
  mo_init_arr = np.asarray(mo_init, dtype=np.float64)
  occ_init_arr = np.asarray(occ_init, dtype=np.float64)

  mf = pyscf.scf.UHF(mol)
  mf.conv_tol = conv_tol
  mf.max_cycle = max_cycle
  mf.verbose = 0
  mf = pyscf.scf.addons.mom_occ(mf, mo_init_arr, occ_init_arr)
  dm0 = mf.make_rdm1(mo_init_arr, occ_init_arr)
  energy = mf.kernel(dm0=dm0)

  if not mf.converged:
    _logger.info(
        "Core-hole Delta-SCF (UHF+MOM) did not converge; retrying with UHF-SOSCF (newton) + MOM."
    )
    mf_soscf = pyscf.scf.UHF(mol)
    mf_soscf.conv_tol = conv_tol
    mf_soscf.max_cycle = max_cycle
    mf_soscf.verbose = 0
    mf_soscf = pyscf.scf.addons.mom_occ(mf_soscf, mo_init_arr, occ_init_arr).newton()
    energy_soscf = mf_soscf.kernel(mo_coeff=mo_init_arr, mo_occ=occ_init_arr)
    if mf_soscf.converged:
      mf = mf_soscf
      energy = energy_soscf

  if not mf.converged:
    _logger.warning("Core-hole Delta-SCF (MOM) did not converge.")

  ovlp = mol.intor("int1e_ovlp")
  mo_coeff = np.asarray(mf.mo_coeff, dtype=np.float64)
  mo_occ = np.asarray(mf.mo_occ, dtype=np.float64)
  mo_energy = np.asarray(mf.mo_energy, dtype=np.float64)
  for spin in range(2):
    if int(round(float(mo_occ[spin].sum()))) != int(mol.nelec[spin]):
      raise RuntimeError("Delta-SCF changed the number of electrons.")

  virt_idx = np.where(mo_occ[s] < 0.5)[0]
  hole_ovlp = (mo_coeff[s][:, virt_idx].T @ ovlp @ hole0) ** 2
  hole_col = int(virt_idx[int(np.argmax(hole_ovlp))])
  hole_overlap = float(np.max(hole_ovlp))
  if hole_overlap < 0.8:
    _logger.warning(
        "Delta-SCF hole has small overlap (%.3f) with initial core hole: SCF may have collapsed.",
        hole_overlap,
    )

  new_coeff, new_occ, new_energy = [], [], []
  for spin in range(2):
    occ_idx = np.where(mo_occ[spin] > 0.5)[0]
    occ_idx = occ_idx[np.argsort(mo_energy[spin][occ_idx], kind="stable")]
    occ_set = set(int(i) for i in occ_idx)
    rest = [i for i in range(mo_occ.shape[1]) if i not in occ_set]
    if spin == s:
      rest = [hole_col] + [i for i in rest if i != hole_col]
    order = np.concatenate([occ_idx, np.asarray(rest, dtype=int)]).astype(int)
    new_coeff.append(mo_coeff[spin][:, order])
    new_occ.append(mo_occ[spin][order])
    new_energy.append(mo_energy[spin][order])

  hole_index = int(mol.nelec[s])
  hole_coeff = new_coeff[s][:, hole_index].copy()
  sign = float(np.sign(hole_coeff @ ovlp @ hole0))
  if sign != 0.0:
    hole_coeff *= sign
  return DeltaScfResult(
      mol=mol,
      mo_coeff=np.asarray(new_coeff, dtype=np.float64),
      mo_occ=np.asarray(new_occ, dtype=np.float64),
      mo_energy=np.asarray(new_energy, dtype=np.float64),
      hole_spin=s,
      hole_index=hole_index,
      hole_coeff=hole_coeff,
      initial_hole_coeff=hole0,
      hole_overlap=hole_overlap,
      energy=float(energy),
      reference_energy=float(mf_ref.e_tot),
      converged=bool(mf.converged),
  )


def neutral_core_orbital(
    mol: pyscf.gto.Mole,
    atom_index: int = 0,
    hole_spin: int = 1,
    conv_tol: float = 1e-10,
    max_cycle: int = 200,
) -> Tuple[np.ndarray, float]:
  """Localized occupied 1s orbital of ``atom_index`` from N-electron UHF."""
  ref = _reference_mol(mol, hole_spin, add_electron=mol.charge > 0)
  mf = _run_uhf(ref, conv_tol, max_cycle)
  s = int(hole_spin)
  hole, _, _ = localized_core_orbital(
      ref, mf.mo_coeff[s], mf.mo_occ[s], mf.mo_energy[s], atom_index
  )
  return np.asarray(hole, dtype=np.float64), float(mf.e_tot)


def save_orbital(
    path: str,
    coeff: np.ndarray,
    basis: str,
    atom_index: int,
    center: Sequence[float],
    source: str = "delta_scf",
    proposal_weights: Optional[np.ndarray] = None,
    proposal_sigmas: Optional[np.ndarray] = None,
    info: Optional[Mapping[str, Any]] = None,
) -> None:
  """Saves ``chi`` and metadata to a ``.npz`` file (compatible with ``core_hole_chi.npz``)."""
  parent = os.path.dirname(os.path.abspath(path))
  if parent:
    os.makedirs(parent, exist_ok=True)
  extra: dict[str, Any] = {}
  if info:
    for k, v in info.items():
      if v is not None:
        extra[f"info_{k}"] = np.asarray(v)
  np.savez(
      path,
      coeff=np.asarray(coeff, dtype=np.float64),
      basis=str(basis),
      atom_index=int(atom_index),
      center=np.asarray(center, dtype=np.float64),
      source=str(source),
      proposal_weights=(
          np.asarray(proposal_weights, dtype=np.float64)
          if proposal_weights is not None
          else np.zeros(0, dtype=np.float64)
      ),
      proposal_sigmas=(
          np.asarray(proposal_sigmas, dtype=np.float64)
          if proposal_sigmas is not None
          else np.zeros(0, dtype=np.float64)
      ),
      **extra,
  )


def load_orbital_coeff(
    path: str,
    mol: pyscf.gto.Mole,
    basis: str,
    atom_index: int,
) -> np.ndarray:
  """Loads ``chi`` saved by ``save_orbital``, verifying basis, AO count, and atom index."""
  with open(path, "rb") as f:
    data = np.load(f, allow_pickle=False)
    coeff = np.asarray(data["coeff"], dtype=np.float64)
    saved_basis = str(data["basis"])
    if coeff.shape != (mol.nao,) or saved_basis.lower() != basis.lower():
      raise ValueError(
          f"chi in {path} ({saved_basis}, nao={coeff.shape}) does not match "
          f"requested basis ({basis}, nao={mol.nao})."
      )
    if int(data["atom_index"]) != int(atom_index):
      raise ValueError(
          f"chi file {path} was generated for atom_index={int(data['atom_index'])}, "
          f"expected {atom_index}."
      )
  return coeff


def pyscf_mol_to_nodus_ao_basis(mol: pyscf.gto.Mole) -> Any:
  """Converts any PySCF ``Mole`` into ``ferminet_cpp.AOBasis`` in exact PySCF AO order.

  Uses ``mol._env`` primitive-normalized contraction weights (``coeff_mode="bas_env"``),
  matching ``mol.eval_gto("GTOval_sph", ...)`` to ``< 1e-12`` across arbitrary
  general/segmented contractions (including ``cc-pCVTZ``, ``cc-pVTZ``, ``STO-3G``).
  """
  if not getattr(mol, "_built", False):
    mol.build()
  fcpp = _import_ferminet_cpp()
  is_cart = bool(getattr(mol, "cart", False))
  basis = fcpp.AOBasis(cartesian=is_cart)
  for ib in range(mol.nbas):
    ia = int(mol.bas_atom(ib))
    center = np.asarray(mol.atom_coord(ia), dtype=np.float64)
    l = int(mol.bas_angular(ib))
    n_prim = int(mol.bas_nprim(ib))
    n_ctr = int(mol.bas_nctr(ib))
    exponents = np.ascontiguousarray(mol.bas_exp(ib), dtype=np.float64)
    ptr_coeff = int(mol._bas[ib, pyscf.gto.PTR_COEFF])
    bas_env_coeffs = np.ascontiguousarray(
        mol._env[ptr_coeff : ptr_coeff + n_prim * n_ctr].reshape(n_ctr, n_prim).T,
        dtype=np.float64,
    )
    basis.add_shell(
        [float(center[0]), float(center[1]), float(center[2])],
        l,
        exponents,
        bas_env_coeffs,
        cartesian=is_cart,
        coeff_mode="bas_env",
        atom_idx=ia,
    )
  nao_expected = int(mol.nao_cart() if is_cart else mol.nao_nr())
  if int(basis.nao()) != nao_expected:
    raise RuntimeError(
        f"Constructed AOBasis has nao={basis.nao()}, expected {nao_expected}."
    )
  return basis


def pyscf_mol_to_system_spec(mol: pyscf.gto.Mole) -> Any:
  """Converts a PySCF ``Mole`` (in Bohr) to ``ferminet_cpp.SystemSpec``."""
  if not getattr(mol, "_built", False):
    mol.build()
  fcpp = _import_ferminet_cpp()
  atoms = []
  for ia in range(mol.natm):
    sym = str(mol.atom_pure_symbol(ia))
    xyz = np.asarray(mol.atom_coord(ia), dtype=np.float64)
    z_nuc = int(pyscf.gto.charge(sym))
    z_eff = float(mol.atom_charge(ia))
    n_core = max(0, int(round(z_nuc - z_eff)))
    atoms.append(
        fcpp.Atom(sym, z_nuc, [float(xyz[0]), float(xyz[1]), float(xyz[2])], z_eff, n_core)
    )
  n_alpha, n_beta = mol.nelec
  return fcpp.SystemSpec(atoms, [int(n_alpha), int(n_beta)])


@dataclasses.dataclass
class NodusCoreHoleBundle:
  """Complete PySCF -> NodusFormer core-hole setup bundle.

  Attributes:
    system: ``ferminet_cpp.SystemSpec`` for the core-hole cation (Bohr).
    ao_basis: ``ferminet_cpp.AOBasis`` matching ``mol``.
    orbital: ``ferminet_cpp.CoreOrbitalSpec`` normalized on ``ao_basis``.
    scf_wf: Optional ``ferminet_cpp.ScfWavefunction`` for Delta-SCF HF pretraining
      (ordered Aufbau-compatible with the hole orbital vacated).
    delta_scf_result: ``DeltaScfResult`` when ``chi_source == "delta_scf"`` (or
      when Delta-SCF pretraining was computed).
    mol: PySCF ``Mole`` for ``chi``.
    basis_name: Basis set name string.
    chi_source: ``"delta_scf"``, ``"neutral_hf"``, or ``"file"``.
    info: Metadata dictionary (Delta-SCF energy, BE in eV, hole overlap, chi norm).
  """

  system: Any
  ao_basis: Any
  orbital: Any
  scf_wf: Any
  delta_scf_result: Optional[DeltaScfResult]
  mol: pyscf.gto.Mole
  basis_name: str
  chi_source: str
  info: dict[str, Any] = dataclasses.field(default_factory=dict)


def build_core_hole_bundle(
    atoms: Sequence[Any],
    nspins: Tuple[int, int],
    atom_index: int = 0,
    hole_spin: int = 1,
    basis: str = "cc-pCVTZ",
    chi_source: str = "delta_scf",
    chi_file: str = "",
    pretrain_basis: Optional[str] = None,
    unit: str = "bohr",
    save_chi_path: Optional[str] = None,
    fit_proposal: bool = False,
) -> NodusCoreHoleBundle:
  """One-call PySCF preparation producing native ``ferminet_cpp`` core-hole objects.

  Args:
    atoms: Sequence of ``ferminet_cpp.Atom`` or ``(symbol, (x, y, z))`` tuples.
    nspins: ``(n_alpha, n_beta)`` for the (N-1)-electron core-hole state.
    atom_index: Target atom index ``A`` hosting the 1s core hole.
    hole_spin: Spin channel of the core hole (``0 = alpha``, ``1 = beta``).
    basis: PySCF basis for ``chi`` (default ``"cc-pCVTZ"``; H/He fall back to ``cc-pVTZ``).
    chi_source: ``"delta_scf"``, ``"neutral_hf"``, or ``"file"``.
    chi_file: Path to ``.npz`` orbital file when ``chi_source == "file"``.
    pretrain_basis: Optional separate basis for the Delta-SCF pretraining
      ``ScfWavefunction`` (defaults to ``basis`` when ``chi_source == "delta_scf"``).
    unit: Input atom coordinate unit (``"bohr"`` or ``"angstrom"``).
    save_chi_path: If provided, persists ``chi`` to this ``.npz`` path.
    fit_proposal: If True, pre-fits the isotropic Gaussian mixture proposal on
      ``CoreOrbitalSpec`` (otherwise C++/CUDA fits lazily when needed).
  """
  fcpp = _import_ferminet_cpp()
  mol = build_pyscf_mol(atoms, nspins, basis=basis, unit=unit)
  system = pyscf_mol_to_system_spec(mol)
  ao_basis = pyscf_mol_to_nodus_ao_basis(mol)

  info: dict[str, Any] = {"basis": basis}
  dscf_res: Optional[DeltaScfResult] = None

  if chi_source == "delta_scf":
    dscf_res = delta_scf(mol, atom_index=atom_index, hole_spin=hole_spin)
    coeff = dscf_res.hole_coeff
    info.update(
        delta_scf_energy=dscf_res.energy,
        reference_energy=dscf_res.reference_energy,
        hole_overlap=dscf_res.hole_overlap,
        delta_scf_converged=dscf_res.converged,
        delta_scf_be_ev=dscf_res.binding_energy_ev,
    )
  elif chi_source == "neutral_hf":
    coeff, e_ref = neutral_core_orbital(mol, atom_index=atom_index, hole_spin=hole_spin)
    info["reference_energy"] = e_ref
  elif chi_source == "file":
    if not chi_file:
      raise ValueError("chi_source='file' requires a non-empty chi_file path.")
    coeff = load_orbital_coeff(chi_file, mol, basis=basis, atom_index=atom_index)
  else:
    raise ValueError(f"Unknown chi_source: {chi_source!r}")

  norm = float(fcpp.compute_orbital_norm(ao_basis, coeff))
  info["chi_norm"] = norm
  if abs(norm - 1.0) > 1e-6:
    raise ValueError(f"Core orbital chi is not normalized: c^T S c = {norm:.8f}")

  center = np.asarray(mol.atom_coord(atom_index), dtype=np.float64)
  orbital = fcpp.CoreOrbitalSpec(
      ao_basis,
      np.ascontiguousarray(coeff, dtype=np.float64),
      int(atom_index),
      [float(center[0]), float(center[1]), float(center[2])],
  )
  mean_r, mean_r2 = orbital.radial_moments()
  orbital.mean_r = float(mean_r)
  orbital.mean_r2 = float(mean_r2)
  info["mean_r"] = float(mean_r)
  info["mean_r2"] = float(mean_r2)

  if fit_proposal:
    orbital.proposal = orbital.fit_proposal()

  # Build Delta-SCF pretraining ScfWavefunction (hole orbital excluded from occupied block).
  scf_wf = None
  if pretrain_basis is not None and pretrain_basis.lower() != basis.lower():
    pre_mol = build_pyscf_mol(atoms, nspins, basis=pretrain_basis, unit=unit)
    pre_basis = pyscf_mol_to_nodus_ao_basis(pre_mol)
    pre_res = delta_scf(pre_mol, atom_index=atom_index, hole_spin=hole_spin)
    scf_wf = fcpp.ScfWavefunction(
        system,
        pre_basis,
        np.ascontiguousarray(pre_res.mo_coeff[0], dtype=np.float64),
        np.ascontiguousarray(pre_res.mo_coeff[1], dtype=np.float64),
    )
  elif dscf_res is not None:
    scf_wf = fcpp.ScfWavefunction(
        system,
        ao_basis,
        np.ascontiguousarray(dscf_res.mo_coeff[0], dtype=np.float64),
        np.ascontiguousarray(dscf_res.mo_coeff[1], dtype=np.float64),
    )
  elif mol.charge >= 1:
    pre_res = delta_scf(mol, atom_index=atom_index, hole_spin=hole_spin)
    scf_wf = fcpp.ScfWavefunction(
        system,
        ao_basis,
        np.ascontiguousarray(pre_res.mo_coeff[0], dtype=np.float64),
        np.ascontiguousarray(pre_res.mo_coeff[1], dtype=np.float64),
    )

  if save_chi_path:
    prop = orbital.proposal
    pw = np.asarray(prop.weights, dtype=np.float64) if len(prop.weights) > 0 else None
    ps = np.asarray(prop.sigmas, dtype=np.float64) if len(prop.sigmas) > 0 else None
    save_orbital(
        save_chi_path,
        coeff=coeff,
        basis=basis,
        atom_index=atom_index,
        center=center,
        source=chi_source,
        proposal_weights=pw,
        proposal_sigmas=ps,
        info=info,
    )

  return NodusCoreHoleBundle(
      system=system,
      ao_basis=ao_basis,
      orbital=orbital,
      scf_wf=scf_wf,
      delta_scf_result=dscf_res,
      mol=mol,
      basis_name=basis,
      chi_source=chi_source,
      info=info,
  )
