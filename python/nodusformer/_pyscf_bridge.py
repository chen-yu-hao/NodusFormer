"""Shared PySCF -> ``ferminet_cpp`` geometry and GTO AO basis bridge."""

from __future__ import annotations

from typing import Any, Mapping, Optional, Sequence

import numpy as np

from nodusformer._bindings import import_ferminet_cpp


def pyscf_mol_to_ao_basis(mol: Any) -> Any:
  """Converts a PySCF ``gto.Mole`` into ``ferminet_cpp.AOBasis`` in exact AO order.

  Uses ``mol._env`` primitive-normalized contraction weights
  (``coeff_mode="bas_env"``), matching ``mol.eval_gto("GTOval_sph", ...)``
  (or ``"GTOval_cart"`` when ``mol.cart=True``) to machine precision.
  """
  from pyscf import gto

  if not getattr(mol, "_built", False):
    mol.build()

  fcpp = import_ferminet_cpp()
  is_cart = bool(getattr(mol, "cart", False))
  basis = fcpp.AOBasis(cartesian=is_cart)

  for ib in range(mol.nbas):
    ia = int(mol.bas_atom(ib))
    center = np.asarray(mol.atom_coord(ia), dtype=np.float64)
    l_val = int(mol.bas_angular(ib))
    n_prim = int(mol.bas_nprim(ib))
    n_ctr = int(mol.bas_nctr(ib))
    exponents = np.ascontiguousarray(mol.bas_exp(ib), dtype=np.float64)
    ptr_coeff = int(mol._bas[ib, gto.PTR_COEFF])
    bas_env_coeffs = np.ascontiguousarray(
        mol._env[ptr_coeff : ptr_coeff + n_prim * n_ctr].reshape(n_ctr, n_prim).T,
        dtype=np.float64,
    )
    basis.add_shell(
        [float(center[0]), float(center[1]), float(center[2])],
        l_val,
        exponents,
        bas_env_coeffs,
        cartesian=is_cart,
        coeff_mode="bas_env",
        atom_idx=ia,
    )

  nao_cpp = int(basis.nao() if callable(getattr(basis, "nao", None)) else basis.nao)
  nao_expected = int(mol.nao_cart() if is_cart else mol.nao_nr())
  if nao_cpp != nao_expected:
    raise RuntimeError(
        f"Constructed AOBasis has nao={nao_cpp}, expected {nao_expected} from PySCF."
    )
  return basis


def pyscf_mol_to_system_spec(
    mol: Any,
    atom_indices: Optional[Sequence[int]] = None,
    *,
    use_effective_charges: bool = True,
    symbol_overrides: Optional[Mapping[int, str]] = None,
    nspins: Optional[Sequence[int]] = None,
) -> Any:
  """Converts a PySCF ``gto.Mole`` (or atom subset, in Bohr) to ``ferminet_cpp.SystemSpec``."""
  from pyscf import gto

  if not getattr(mol, "_built", False):
    mol.build()

  fcpp = import_ferminet_cpp()
  indices = range(mol.natm) if atom_indices is None else [int(i) for i in atom_indices]
  atoms = []
  for ia in indices:
    pure_sym = str(mol.atom_pure_symbol(ia))
    sym = (
        str(symbol_overrides[ia])
        if symbol_overrides is not None and ia in symbol_overrides
        else pure_sym
    )
    xyz = np.asarray(mol.atom_coord(ia), dtype=np.float64)
    z_full = int(gto.charge(pure_sym))
    z_eff = float(mol.atom_charge(ia))
    n_core = max(0, int(round(z_full - z_eff)))
    use_eff = bool(use_effective_charges and (getattr(mol, "has_ecp", lambda: False)() or n_core > 0))
    atoms.append(
        fcpp.Atom(
            sym,
            z_full,
            [float(xyz[0]), float(xyz[1]), float(xyz[2])],
            z_eff if use_eff else float(z_full),
            n_core if use_eff else 0,
        )
    )

  if nspins is None:
    na, nb = mol.nelec
  else:
    na, nb = nspins[0], nspins[1]
  return fcpp.SystemSpec(atoms, [int(na), int(nb)])
