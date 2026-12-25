"""PySCF molecule, GTO basis, and NWChem/PySCF SO-ECP bridges to `ferminet_cpp`."""

from __future__ import annotations

from typing import Any, Dict, Mapping, Optional, Sequence

from nodusformer._bindings import import_ferminet_cpp
from nodusformer._pyscf_bridge import pyscf_mol_to_ao_basis as _bridge_mol_to_ao_basis
from nodusformer._pyscf_bridge import pyscf_mol_to_system_spec as _bridge_mol_to_system_spec


def _strip_digits(symbol: str) -> str:
  return "".join(ch for ch in symbol if not ch.isdigit())


def pyscf_mol_to_system_spec(
    mol: Any,
    *,
    use_effective_charges: bool = False,
) -> Any:
  """Converts a built `pyscf.gto.Mole` into `ferminet_cpp.SystemSpec` (in Bohr)."""
  return _bridge_mol_to_system_spec(mol, use_effective_charges=use_effective_charges)


def pyscf_mol_to_ao_basis(
    mol: Any,
) -> Any:
  """Converts a built `pyscf.gto.Mole` into an exact `ferminet_cpp.AOBasis`."""
  return _bridge_mol_to_ao_basis(mol)


def _resolve_symbol_ecp(symbol: str, spec: Any) -> Optional[list]:
  """Normalises an element ECP specification into PySCF `[nelec_core, blocks]`."""
  import pyscf.gto

  if spec is None or spec == "":
    return None
  if isinstance(spec, str):
    if "nelec" in spec.lower() or "\n" in spec:
      parsed = pyscf.gto.basis.parse_ecp(spec, symbol)
      if not parsed:
        parsed = pyscf.gto.basis.parse_ecp(spec)
      return parsed
    return pyscf.gto.basis.load_ecp(spec, symbol)
  if isinstance(spec, (list, tuple)) and len(spec) == 2:
    return [int(spec[0]), spec[1]]
  raise ValueError(f"Unsupported ECP specification for {symbol!r}: {spec!r}")


def parse_pyscf_so_ecp(
    pyscf_mol: Optional[pyscf.gto.Mole] = None,
    *,
    symbols: Optional[Sequence[str]] = None,
    ecp: Any = None,
    pp_symbols: Optional[Sequence[str]] = None,
) -> Dict[str, fc.SOECPAtomSpec]:
  """Parses PySCF / NWChem SO-ECP definitions into `{symbol: fc.SOECPAtomSpec}`.

  Follows PySCF's `ECPscalar` & `ECPso` radial convention:
  `V(r) = sum_k c_k r^{n_k - 2} exp(-alpha_k r^2)` where `SOECPPrimitive.n`
  stores `n_k = rorder` directly.
  """
  fc = import_ferminet_cpp()
  if pyscf_mol is not None:
    if not getattr(pyscf_mol, "_built", False):
      pyscf_mol.build()
    atom_symbols = [pyscf_mol.atom_symbol(i) for i in range(pyscf_mol.natm)]
    ecp_source = pyscf_mol._ecp if (ecp is None or ecp == "") else ecp  # pylint: disable=protected-access
  elif symbols is not None:
    atom_symbols = list(symbols)
    ecp_source = ecp
  else:
    raise ValueError("Provide either `pyscf_mol` or `symbols` to `parse_pyscf_so_ecp`.")

  pp_filter = set(pp_symbols) if pp_symbols is not None else None
  specs: Dict[str, fc.SOECPAtomSpec] = {}

  for raw_sym in atom_symbols:
    base_sym = _strip_digits(raw_sym)
    if pp_filter is not None and raw_sym not in pp_filter and base_sym not in pp_filter:
      continue
    if base_sym in specs:
      continue

    if isinstance(ecp_source, Mapping):
      raw_spec = ecp_source.get(raw_sym, ecp_source.get(base_sym, None))
      parsed = _resolve_symbol_ecp(base_sym, raw_spec)
    elif isinstance(ecp_source, str) and ecp_source:
      parsed = _resolve_symbol_ecp(base_sym, ecp_source)
    elif ecp_source is None or ecp_source == "":
      parsed = None
    else:
      raise ValueError(f"Unsupported `ecp` container type: {type(ecp_source)}")

    if parsed is None:
      continue

    nelec_core, blocks = int(parsed[0]), parsed[1]
    prims = []
    l_max = 0

    for l_val, by_rorder in blocks:
      l_int = int(l_val)
      if l_int >= 0:
        l_max = max(l_max, l_int)
      for rorder, terms in enumerate(by_rorder):
        n_val = int(rorder)
        for t in terms:
          alpha = float(t[0])
          c_sc = float(t[1]) if len(t) > 1 else 0.0
          c_so = float(t[2]) if len(t) > 2 else 0.0
          if l_int == -1:
            if c_sc != 0.0:
              prims.append(fc.SOECPPrimitive(-1, False, n_val, alpha, c_sc))
          else:
            if c_sc != 0.0:
              prims.append(fc.SOECPPrimitive(l_int, False, n_val, alpha, c_sc))
            if l_int >= 1 and c_so != 0.0:
              prims.append(fc.SOECPPrimitive(l_int, True, n_val, alpha, c_so))

    spec_obj = fc.SOECPAtomSpec()
    spec_obj.symbol = base_sym
    spec_obj.core_electrons = nelec_core
    spec_obj.l_max = l_max
    spec_obj.terms = prims
    specs[base_sym] = spec_obj

  return specs
