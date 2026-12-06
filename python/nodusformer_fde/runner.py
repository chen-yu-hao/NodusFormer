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

"""Bridge between PySCF FDE preparation and NodusFormer's C++/CUDA ferminet_cpp engine."""

from __future__ import annotations

import dataclasses
import inspect
import json
from typing import Any, Optional, Sequence

import numpy as np
from pyscf import dft
from pyscf import gto

from nodusformer_fde.fde_pyscf import FDEGridMetadata
from nodusformer_fde.fde_pyscf import FDEPotentialData
from nodusformer_fde.fde_pyscf import build_fde_grid_from_pyscf
from nodusformer_fde.fde_pyscf import compute_auto_box
from nodusformer_fde.fde_pyscf import compute_linearized_fde_const_energy


def _import_ferminet_cpp() -> Any:
  """Imports NodusFormer's C++/CUDA pybind11 extension ``ferminet_cpp``."""
  try:
    import ferminet_cpp  # type: ignore[import-not-found]
  except ImportError as exc:
    raise ImportError(
        "Could not import NodusFormer C++/CUDA extension 'ferminet_cpp'. "
        "Ensure build_cuda/python is on PYTHONPATH."
    ) from exc
  return ferminet_cpp


@dataclasses.dataclass
class NodusFDESystemBundle:
  """Structured bundle connecting PySCF FDE preparation to NodusFormer C++/CUDA.

   Supports both attribute access (``bundle.system_A``, ``bundle.fde_spec``,
  ``bundle.scf_wf_A``, ``bundle.metadata``, ``bundle.const_terms``) and 5-tuple
  unpacking ``(system_A, fde_spec, scf_wf_A, metadata, const_terms) = bundle``.

  Attributes:
    system_A: ``ferminet_cpp.SystemSpec`` containing ONLY active subsystem A
      nuclei (in Bohr) and active electron spin counts ``nelec_A``.
    fde_spec: ``ferminet_cpp.FDEPotentialSpec`` holding the 3D embedding grid,
      box geometry, far-field B charges, and optional ``const_energy`` offset.
    scf_wf_A: ``ferminet_cpp.ScfWavefunction`` evaluating Pipek-Mezey localized
      ``mo_A`` (shape ``(nao_super, n_occ_A)``) on ``super_mol``'s full AO basis
      at active subsystem A electron positions.
    metadata: ``FDEGridMetadata`` diagnostic and 1-RDM bundle from PySCF.
    const_terms: Dictionary of linearized non-double-counted FDE constant energy
      terms from ``compute_linearized_fde_const_energy`` (empty ``{}`` when not
      requested).
    ao_basis_super: ``ferminet_cpp.AOBasis`` for ``super_mol``.
    fde_data: Pure-NumPy ``FDEPotentialData`` mirror of ``fde_spec``.
  """

  system_A: Any
  fde_spec: Any
  scf_wf_A: Any
  metadata: FDEGridMetadata
  const_terms: dict[str, float]
  ao_basis_super: Any = None
  fde_data: Optional[FDEPotentialData] = None

  def __iter__(self):
    yield self.system_A
    yield self.fde_spec
    yield self.scf_wf_A
    yield self.metadata
    yield self.const_terms

  def __len__(self) -> int:
    return 5

  def __getitem__(self, idx: int) -> Any:
    return (
        self.system_A,
        self.fde_spec,
        self.scf_wf_A,
        self.metadata,
        self.const_terms,
    )[idx]


def extract_pyscf_shells(mol: gto.Mole) -> list[dict[str, Any]]:
  """Extracts shell parameters from a PySCF ``gto.Mole`` in Bohr.

  For each shell ``ib`` in ``0 .. mol.nbas - 1``:
    * ``mol.bas_exp(ib)`` gives primitive exponents ``[n_prim]``.
    * ``mol.bas_ctr_coeff(ib)`` gives ``make_bas_env``-scaled contraction
      coefficients ``[n_prim, n_ctr]`` (still missing ``gto_norm(l, alpha)``).
    * ``mol._env[ptr_coeff : ptr_coeff + n_prim * n_ctr].reshape(n_ctr, n_prim).T``
      equals ``bas_ctr_coeff * gto_norm(l, alpha)[:, None]`` (which is what
      ``ferminet.utils.gto.normalize_primitive_weights`` / ``make_shell_from_bas_env``
      uses, needing only the ``l=0,1`` ``angular_sp_prefactor``).

  Returns:
    List of shell dictionaries with keys ``atom_idx``, ``center_bohr``, ``l``,
    ``n_prim``, ``n_ctr``, ``exponents``, ``ctr_coeffs`` (``mol.bas_ctr_coeff``,
    raw relative to ``gto_norm``), ``bas_env_coeffs`` (``mol._env`` slice of
    shape ``(n_prim, n_ctr)``), and ``is_cartesian``.
  """
  if not getattr(mol, "_built", False):
    mol.build()

  is_cart = bool(getattr(mol, "cart", False))
  shells: list[dict[str, Any]] = []
  for ib in range(mol.nbas):
    ia = int(mol.bas_atom(ib))
    center_bohr = np.ascontiguousarray(mol.atom_coord(ia), dtype=np.float64)
    l = int(mol.bas_angular(ib))
    n_prim = int(mol.bas_nprim(ib))
    n_ctr = int(mol.bas_nctr(ib))
    exponents = np.ascontiguousarray(mol.bas_exp(ib), dtype=np.float64)
    ctr_coeffs = np.ascontiguousarray(mol.bas_ctr_coeff(ib), dtype=np.float64)
    ptr_coeff = int(mol._bas[ib, gto.PTR_COEFF])
    bas_env_coeffs = np.ascontiguousarray(
        mol._env[ptr_coeff : ptr_coeff + n_prim * n_ctr].reshape(n_ctr, n_prim).T,
        dtype=np.float64,
    )
    shells.append({
        "atom_idx": ia,
        "center_bohr": center_bohr,
        "l": l,
        "n_prim": n_prim,
        "n_ctr": n_ctr,
        "exponents": exponents,
        "ctr_coeffs": ctr_coeffs,
        "bas_env_coeffs": bas_env_coeffs,
        "is_cartesian": is_cart,
    })
  return shells


def _probe_add_shell_convention(fcpp: Any) -> str:
  """Detects ``ferminet_cpp.AOBasis`` shell-coefficient convention once at runtime.

  Tests a single 2-primitive contracted s-shell on Hydrogen against
  ``mol.eval_gto`` to distinguish whether ``AOBasis`` expects:
    - ``"bas_env"`` (``mol._env`` primitive-normalized weights, needing ``1/sqrt(4*pi)``),
    - ``"ctr_raw"`` (``mol.bas_ctr_coeff`` raw contraction weights, normalized via
      ``normalize_gto_contraction``), or
    - ``"fully_norm"`` (already multiplied by ``angular_sp_prefactor``).
  """
  cached = getattr(_probe_add_shell_convention, "_cached", None)
  if cached is not None:
    return cached

  ref_mol = gto.M(atom="H 0 0 0", basis="6-31g", unit="Bohr", verbose=0)
  sh0 = extract_pyscf_shells(ref_mol)[0]  # n_prim=3, n_ctr=1, l=0
  pt = np.array([[0.35, -0.25, 0.50]], dtype=np.float64)
  ref_val = float(ref_mol.eval_gto("GTOval_sph", pt)[0, 0])

  ang_s = 1.0 / np.sqrt(4.0 * np.pi)
  candidates = {
      "ctr_raw": sh0["ctr_coeffs"],
      "bas_env": sh0["bas_env_coeffs"],
      "fully_norm": sh0["bas_env_coeffs"] * ang_s,
  }

  best_mode = "bas_env"
  best_err = float("inf")
  for mode, coeff_mat in candidates.items():
    try:
      basis = _construct_ao_basis_with_mode(fcpp, [sh0], False, mode)
      ao_val = float(np.asarray(basis.eval_ao(pt))[0, 0])
      err = abs(ao_val - ref_val)
      if err < best_err:
        best_err = err
        best_mode = mode
    except Exception:  # pylint: disable=broad-except
      continue

  if best_err > 1e-10:
    raise RuntimeError(
        f"Failed to match ferminet_cpp.AOBasis against PySCF eval_gto "
        f"(best error {best_err:.3e} with mode {best_mode!r})."
    )
  setattr(_probe_add_shell_convention, "_cached", best_mode)
  return best_mode


def _call_add_shell(
    basis: Any,
    center_bohr: np.ndarray,
    l: int,
    exponents: np.ndarray,
    coeffs_2d: np.ndarray,
    is_cartesian: bool,
    atom_idx: int = 0,
) -> None:
  """Invokes ``basis.add_shell(...)`` accommodating minor pybind11 signature variants."""
  center_list = [float(center_bohr[0]), float(center_bohr[1]), float(center_bohr[2])]
  exp_arr = np.ascontiguousarray(exponents, dtype=np.float64)
  n_prim, n_ctr = coeffs_2d.shape
  coeff_2d = np.ascontiguousarray(coeffs_2d, dtype=np.float64)
  coeff_1d = np.ascontiguousarray(coeffs_2d.reshape(-1), dtype=np.float64)

  # Try passing 2D (n_prim, n_ctr) first (supports general contractions directly)
  for args in (
      (center_list, int(l), exp_arr, coeff_2d, bool(is_cartesian)),
      (center_list, int(l), exp_arr, coeff_2d),
      (int(atom_idx), center_list, int(l), exp_arr, coeff_2d, bool(is_cartesian)),
  ):
    try:
      basis.add_shell(*args)
      return
    except TypeError:
      continue
    except ValueError:
      # If add_shell expects 1D coefficients per single contraction (n_ctr == 1)
      break

  # Unroll general contractions column-by-column for 1D add_shell(center, l, exps, coeffs_1d, cartesian)
  for ic in range(n_ctr):
    c_col = np.ascontiguousarray(coeff_2d[:, ic], dtype=np.float64)
    added = False
    for args in (
        (center_list, int(l), exp_arr, c_col, bool(is_cartesian)),
        (center_list, int(l), exp_arr, c_col),
        (int(atom_idx), center_list, int(l), exp_arr, c_col, bool(is_cartesian)),
    ):
      try:
        basis.add_shell(*args)
        added = True
        break
      except TypeError:
        continue
    if not added:
      # Final fallback with flattened coeff_1d + explicit n_ctr
      basis.add_shell(center_list, int(l), exp_arr, coeff_1d, int(n_ctr), bool(is_cartesian))
      return


def _construct_ao_basis_with_mode(
    fcpp: Any,
    shells: Sequence[dict[str, Any]],
    is_cartesian: bool,
    coeff_mode: str,
) -> Any:
  """Builds ``ferminet_cpp.AOBasis`` from extracted shell dicts under ``coeff_mode``."""
  try:
    basis = fcpp.AOBasis(cartesian=bool(is_cartesian))
  except TypeError:
    try:
      basis = fcpp.AOBasis(bool(is_cartesian))
    except TypeError:
      basis = fcpp.AOBasis()

  for sh in shells:
    l = int(sh["l"])
    if coeff_mode == "ctr_raw":
      coeffs = sh["ctr_coeffs"]
    elif coeff_mode == "bas_env":
      coeffs = sh["bas_env_coeffs"]
    elif coeff_mode == "fully_norm":
      if l == 0:
        ang = 1.0 / np.sqrt(4.0 * np.pi)
      elif l == 1:
        ang = np.sqrt(3.0 / (4.0 * np.pi))
      else:
        ang = 1.0
      coeffs = sh["bas_env_coeffs"] * ang
    else:
      raise ValueError(f"Unknown coeff_mode: {coeff_mode!r}")

    _call_add_shell(
        basis,
        sh["center_bohr"],
        l,
        sh["exponents"],
        coeffs,
        is_cartesian,
        atom_idx=int(sh["atom_idx"]),
    )
  return basis


def pyscf_mol_to_nodus_ao_basis(mol: gto.Mole) -> Any:
  """Converts an arbitrary PySCF ``gto.Mole`` into a ``ferminet_cpp.AOBasis``.

  Extracts every shell ``(center_bohr, l, exponents, bas_env_coeffs, is_cartesian)``
  directly from ``mol._bas`` / ``mol._env`` using ``coeff_mode="bas_env"``.
  Supports mixed per-atom basis sets, general contractions (e.g. ``cc-pVDZ``,
  ``aug-cc-pVDZ``, ``cc-pVTZ``), segmented contractions (e.g. ``6-31g*``,
  ``def2-TZVP``), angular momenta ``s .. i`` (``l <= 6``), and both spherical
  and Cartesian harmonics, matching ``mol.eval_gto`` to ``< 1e-12``.
  """
  if not getattr(mol, "_built", False):
    mol.build()
  fcpp = _import_ferminet_cpp()
  shells = extract_pyscf_shells(mol)
  is_cart = bool(getattr(mol, "cart", False))
  basis = fcpp.AOBasis(cartesian=is_cart)
  for sh in shells:
    center_list = [
        float(sh["center_bohr"][0]),
        float(sh["center_bohr"][1]),
        float(sh["center_bohr"][2]),
    ]
    basis.add_shell(
        center_list,
        int(sh["l"]),
        sh["exponents"],
        sh["bas_env_coeffs"],
        cartesian=is_cart,
        coeff_mode="bas_env",
        atom_idx=int(sh["atom_idx"]),
    )

  nao_cpp = int(basis.nao() if callable(getattr(basis, "nao", None)) else basis.nao)
  nao_expected = int(mol.nao_cart() if is_cart else mol.nao_nr())
  if nao_cpp != nao_expected:
    raise RuntimeError(
        f"Constructed AOBasis has nao={nao_cpp}, expected {nao_expected} from PySCF."
    )
  return basis


def build_nodus_system_spec(
    mol: gto.Mole,
    atom_idx_A: Sequence[int],
    nelec_A: tuple[int, int],
) -> Any:
  """Builds ``ferminet_cpp.SystemSpec`` for active subsystem A in Bohr."""
  if not getattr(mol, "_built", False):
    mol.build()
  fcpp = _import_ferminet_cpp()

  atoms_A = []
  for ia in atom_idx_A:
    ia_int = int(ia)
    sym = str(mol.atom_pure_symbol(ia_int))
    coord = np.asarray(mol.atom_coord(ia_int), dtype=np.float64)
    z_charge = float(mol.atom_charge(ia_int))
    # All-electron vs ECP core count if present on mol
    z_nuc = int(gto.charge(sym))
    n_core = max(0, int(round(z_nuc - z_charge)))
    atoms_A.append(
        fcpp.Atom(
            sym,
            z_nuc,
            [float(coord[0]), float(coord[1]), float(coord[2])],
            z_charge,
            n_core,
        )
    )
  return fcpp.SystemSpec(atoms_A, [int(nelec_A[0]), int(nelec_A[1])])


def make_nodus_fde_potential_spec(
    v_emb_3d: np.ndarray,
    box_origin: np.ndarray,
    spacings: np.ndarray,
    r_atoms_B: np.ndarray,
    q_eff_B: np.ndarray,
    const_energy: float = 0.0,
) -> Any:
  """Constructs a validated ``ferminet_cpp.FDEPotentialSpec``."""
  fcpp = _import_ferminet_cpp()
  v_arr = np.ascontiguousarray(v_emb_3d, dtype=np.float64)
  origin_arr = np.ascontiguousarray(box_origin, dtype=np.float64)
  spacings_arr = np.ascontiguousarray(spacings, dtype=np.float64)
  q_arr = np.ascontiguousarray(q_eff_B, dtype=np.float64).reshape(-1)
  r_arr = np.ascontiguousarray(r_atoms_B, dtype=np.float64).reshape((q_arr.shape[0], 3))
  return fcpp.FDEPotentialSpec(
      v_arr,
      origin_arr,
      spacings_arr,
      r_arr,
      q_arr,
      float(const_energy),
  )


def build_nodus_fde_system(
    super_mol: gto.Mole,
    atom_idx_A: Sequence[int],
    *,
    box_origin: Optional[np.ndarray] = None,
    box_lengths: Optional[np.ndarray] = None,
    box_padding: float = 6.0,
    grid_shape: tuple[int, int, int] = (80, 80, 80),
    xc_code: str = "PBE,PBE",
    ke_code: str = "GGA_K_REVAPBE,",
    pop_threshold: float = 0.5,
    pop_method: str = "mulliken",
    far_field_charges: str = "mulliken_net",
    chunk_size: int = 8000,
    mf: Optional[dft.rks.RKS] = None,
    ablation_mode: str = "full",
    divergence_method: str = "finite_difference",
    es_method: str = "int1e_grids",
    auxbasis: Optional[str | dict[str, Any]] = None,
    density_fit: bool | str = "auto",
    rks_level_shift: float = 0.0,
    max_chunk_mem_mb: float = 512.0,
    use_gpu4pyscf: bool = False,
    gpu_id: Optional[int] = None,
    include_const_energy: bool | str = False,
    const_grid_level: int = 3,
    compute_const_terms: bool = True,
) -> NodusFDESystemBundle:
  """Runs PySCF FDE setup and constructs NodusFormer C++/CUDA FDE objects.

  Args:
    super_mol: Closed-shell PySCF ``gto.Mole`` for the full A+B supermolecule.
    atom_idx_A: Indices of atoms belonging to active subsystem A.
    box_origin: Optional 3D grid origin in Bohr (computed via ``compute_auto_box``
      if omitted).
    box_lengths: Optional 3D grid lengths in Bohr (computed via ``compute_auto_box``
      if omitted).
    box_padding: Padding margin in Bohr passed to ``compute_auto_box``.
    grid_shape: Uniform Cartesian grid dimensions ``(Nx, Ny, Nz)``.
    xc_code: Exchange-correlation functional code.
    ke_code: Non-additive kinetic energy functional code.
    pop_threshold: Population threshold on A for localized orbital assignment.
    pop_method: ``"mulliken"`` or ``"subblock"``.
    far_field_charges: ``"mulliken_net"`` or ``"nuclear"``.
    chunk_size: Batch size for 3D grid integral evaluation.
    mf: Optional pre-converged RKS object on ``super_mol``.
    ablation_mode: ``"full"``, ``"vrho_only"``, or ``"electrostatic_only"``.
    divergence_method: ``"finite_difference"`` or ``"analytical"``.
    es_method: ``"int1e_grids"``, ``"df_aux"``, or ``"auto"``.
    auxbasis: Optional auxiliary basis for ``es_method="df_aux"``.
    density_fit: ``True``, ``False``, or ``"auto"``.
    rks_level_shift: Optional RKS level shift in Hartree.
    max_chunk_mem_mb: Memory cap in MiB for grid chunks.
    use_gpu4pyscf: Whether to run supermolecule RKS via ``gpu4pyscf`` subprocess.
    gpu_id: Optional CUDA device index for ``gpu4pyscf``.
    include_const_energy: Controls ``fde_spec.const_energy``:
      - ``False``: ``const_energy = 0.0`` (pure electronic + active nuclear VMC
        energy ``<Psi_A | H_A + V_emb | Psi_A>``).
      - ``True`` or ``"fixed_env"``: sets ``const_energy = const_terms["const_energy_fixed_env"]``
        (``e_nn_AB + e_ne_AB + e_nad_xc + e_nad_ke - int_rhoA_vnad``).
      - ``"with_env"``: sets ``const_energy = const_terms["const_energy_with_env"]``
        (adds ``e_ks_B`` so total energy directly approximates supermolecule total energy).
    const_grid_level: Becke grid level for ``compute_linearized_fde_const_energy``.
    compute_const_terms: If True (or if ``include_const_energy`` is truthy),
      populates ``bundle.const_terms``.

  Returns:
    ``NodusFDESystemBundle`` (unpackable as
    ``(system_A, fde_spec, scf_wf_A, metadata, const_terms)``).
  """
  if not getattr(super_mol, "_built", False):
    super_mol.build()

  if box_origin is None or box_lengths is None:
    auto_origin, auto_lengths = compute_auto_box(
        super_mol, atom_idx_A, padding=box_padding
    )
    use_origin = auto_origin if box_origin is None else np.asarray(box_origin, dtype=np.float64)
    use_lengths = auto_lengths if box_lengths is None else np.asarray(box_lengths, dtype=np.float64)
  else:
    use_origin = np.asarray(box_origin, dtype=np.float64)
    use_lengths = np.asarray(box_lengths, dtype=np.float64)

  (
      mo_A,
      v_emb_3d,
      origin_np,
      spacings_np,
      r_atoms_B,
      q_eff_B,
      metadata,
  ) = build_fde_grid_from_pyscf(
      mol=super_mol,
      atom_idx_A=atom_idx_A,
      box_origin=use_origin,
      box_lengths=use_lengths,
      grid_shape=grid_shape,
      xc_code=xc_code,
      ke_code=ke_code,
      pop_threshold=pop_threshold,
      pop_method=pop_method,
      far_field_charges=far_field_charges,
      chunk_size=chunk_size,
      mf=mf,
      return_metadata=True,
      ablation_mode=ablation_mode,
      divergence_method=divergence_method,
      es_method=es_method,
      auxbasis=auxbasis,
      density_fit=density_fit,
      rks_level_shift=rks_level_shift,
      max_chunk_mem_mb=max_chunk_mem_mb,
      use_gpu4pyscf=use_gpu4pyscf,
      gpu_id=gpu_id,
  )

  fde_data = FDEPotentialData(
      v_emb_3d=v_emb_3d,
      box_origin=origin_np,
      spacings=spacings_np,
      r_atoms_B=r_atoms_B,
      q_eff_B=q_eff_B,
      const_energy=0.0,
  )

  need_const = bool(compute_const_terms) or bool(include_const_energy)
  if need_const:
    const_terms = compute_linearized_fde_const_energy(
        super_mol,
        metadata,
        fde_data,
        xc_code=xc_code,
        ke_code=ke_code,
        grid_level=const_grid_level,
        density_fit=density_fit,
        max_chunk_mem_mb=max_chunk_mem_mb,
    )
  else:
    const_terms = {}

  if include_const_energy is False or include_const_energy is None:
    const_energy_val = 0.0
  elif include_const_energy is True or include_const_energy == "fixed_env":
    const_energy_val = float(const_terms["const_energy_fixed_env"])
  elif include_const_energy == "with_env":
    const_energy_val = float(const_terms["const_energy_with_env"])
  else:
    raise ValueError(
        f"Invalid include_const_energy={include_const_energy!r}; expected "
        "False, True, 'fixed_env', or 'with_env'."
    )
  fde_data.const_energy = const_energy_val

  fcpp = _import_ferminet_cpp()
  system_A = build_nodus_system_spec(super_mol, metadata.atom_idx_A, metadata.nelec_A)
  ao_basis_super = pyscf_mol_to_nodus_ao_basis(super_mol)
  mo_A_contig = np.ascontiguousarray(mo_A, dtype=np.float64)
  scf_wf_A = fcpp.ScfWavefunction(system_A, ao_basis_super, mo_A_contig)
  fde_spec = make_nodus_fde_potential_spec(
      v_emb_3d=v_emb_3d,
      box_origin=origin_np,
      spacings=spacings_np,
      r_atoms_B=r_atoms_B,
      q_eff_B=q_eff_B,
      const_energy=const_energy_val,
  )

  return NodusFDESystemBundle(
      system_A=system_A,
      fde_spec=fde_spec,
      scf_wf_A=scf_wf_A,
      metadata=metadata,
      const_terms=const_terms,
      ao_basis_super=ao_basis_super,
      fde_data=fde_data,
  )


def build_nodus_config_for_subsystem_A(
    bundle: NodusFDESystemBundle,
    *,
    batch_size: int = 1024,
    network_type: str = "ferminet",
    hidden_dims: Sequence[tuple[int, int]] = ((64, 16), (64, 16)),
    psiformer_layers: int = 2,
    psiformer_heads: int = 4,
    psiformer_heads_dim: int = 32,
    psiformer_mlp_dims: Sequence[int] = (128,),
    determinants: int = 4,
    envelope: str = "isotropic",
    jastrow: str = "default",
    optimizer: str = "kfac",
    lr: float = 0.02,
    pretrain_iterations: int = 100,
    burn_in: int = 50,
    mcmc_steps: int = 10,
    iterations: int = 100,
    overrides: Optional[dict[str, Any]] = None,
) -> Any:
  """Builds a ``ferminet_cpp.FermiNetConfig`` configured for active subsystem A."""
  fcpp = _import_ferminet_cpp()
  sys_A = bundle.system_A

  mol_json = []
  for atom in sys_A.atoms:
    coords = list(atom.coords)
    mol_json.append({
        "symbol": str(atom.symbol),
        "atomic_number": int(atom.atomic_number),
        "charge": float(atom.charge),
        "core_electrons": int(atom.core_electrons),
        "coords": [float(coords[0]), float(coords[1]), float(coords[2])],
    })

  cfg_dict: dict[str, Any] = {
      "batch_size": int(batch_size),
      "system": {
          "electrons": [int(sys_A.nspins[0]), int(sys_A.nspins[1])],
          "ndim": 3,
          "units": "bohr",
          "molecule": mol_json,
      },
      "mcmc": {
          "burn_in": int(burn_in),
          "steps": int(mcmc_steps),
          "init_width": 0.8,
          "move_width": 0.15,
          "kernel": "rwmh",
      },
      "network": {
          "network_type": str(network_type),
          "determinants": int(determinants),
          "full_det": True,
          "envelope": str(envelope),
          "jastrow": str(jastrow),
          "ferminet": {
              "hidden_dims": [[int(h[0]), int(h[1])] for h in hidden_dims],
          },
          "psiformer": {
              "num_layers": int(psiformer_layers),
              "num_heads": int(psiformer_heads),
              "heads_dim": int(psiformer_heads_dim),
              "mlp_hidden_dims": [int(d) for d in psiformer_mlp_dims],
              "use_layer_norm": True,
          },
      },
      "pretrain": {
          "method": "hf",
          "iterations": int(pretrain_iterations),
      },
      "optim": {
          "optimizer": str(optimizer),
          "iterations": int(iterations),
          "clip_median": True,
          "lr": {"rate": float(lr), "decay": 1.0, "delay": 10000.0},
      },
  }
  cfg = fcpp.FermiNetConfig.from_json(json.dumps(cfg_dict))
  if overrides:
    for k, v in overrides.items():
      cfg.set(str(k), v)
  cfg.validate()
  return cfg


def configure_trainer_with_fde(
    trainer: Any,
    bundle: NodusFDESystemBundle,
    *,
    use_localized_scf: bool = True,
) -> Any:
  """Attaches localized FDE ``ScfWavefunction`` and ``FDEPotentialSpec`` to ``trainer``.

  Must be called prior to ``trainer.initialize()`` on either CPU ``Trainer`` or
  CUDA ``GpuTrainer``.
  """
  if use_localized_scf and bundle.scf_wf_A is not None:
    trainer.set_scf(bundle.scf_wf_A)
  if hasattr(trainer, "set_fde"):
    trainer.set_fde(bundle.fde_spec)
  elif hasattr(trainer, "set_fde_spec"):
    trainer.set_fde_spec(bundle.fde_spec)
  else:
    members = [name for name, _ in inspect.getmembers(trainer)]
    raise AttributeError(
        f"Trainer {type(trainer).__name__} has neither set_fde nor set_fde_spec "
        f"(available: {members})."
    )
  return trainer
