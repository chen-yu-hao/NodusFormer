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

"""NodusFormer Frozen Density Embedding (FDE) package (Tiers 1, 2, & 3).

Pure NumPy + SciPy + PySCF preparation and C++/CUDA ``ferminet_cpp`` integration
with zero runtime JAX dependency.
"""

from nodusformer_fde.fde_advanced import C_CAP_ECP_TERMS
from nodusformer_fde.fde_advanced import C_CAP_NWCHEM_BASIS_TEXT
from nodusformer_fde.fde_advanced import C_CAP_NWCHEM_ECP_TEXT
from nodusformer_fde.fde_advanced import C_CAP_PYSCF_LABEL
from nodusformer_fde.fde_advanced import DEFAULT_ATOMIC_POLARIZABILITIES_BOHR3
from nodusformer_fde.fde_advanced import FDEPolarizableData
from nodusformer_fde.fde_advanced import PseudobondCappedFDESystem
from nodusformer_fde.fde_advanced import SpinPolarizedFDEBundle
from nodusformer_fde.fde_advanced import WuYangFDEResult
from nodusformer_fde.fde_advanced import build_polarizable_fde_spec
from nodusformer_fde.fde_advanced import build_pseudobond_capped_fde_system
from nodusformer_fde.fde_advanced import build_spin_polarized_fde_from_pyscf
from nodusformer_fde.fde_advanced import compute_mean_active_field_pyscf
from nodusformer_fde.fde_advanced import eval_active_electric_field_walkers
from nodusformer_fde.fde_advanced import eval_damped_electric_field_kernel
from nodusformer_fde.fde_advanced import eval_v_emb_spin_numpy
from nodusformer_fde.fde_advanced import eval_v_pol_mutual_cp_numpy
from nodusformer_fde.fde_advanced import fit_vmc_walkers_to_monomer_dm
from nodusformer_fde.fde_advanced import run_self_consistent_fat_vmc
from nodusformer_fde.fde_advanced import solve_hybrid_wuyang_fde
from nodusformer_fde.fde_advanced import solve_mutual_thole_relay
from nodusformer_fde.fde_advanced import spin_gga_pointwise_potential
from nodusformer_fde.fde_advanced import update_polarizable_spec_from_walkers
from nodusformer_fde.fde_pyscf import FDEGridMetadata
from nodusformer_fde.fde_pyscf import FDEPotentialData
from nodusformer_fde.fde_pyscf import build_fde_grid_from_pyscf
from nodusformer_fde.fde_pyscf import build_monomer_fde_hcore
from nodusformer_fde.fde_pyscf import build_submol_for_atoms
from nodusformer_fde.fde_pyscf import compute_auto_box
from nodusformer_fde.fde_pyscf import compute_conserved_multipoles_B
from nodusformer_fde.fde_pyscf import compute_linearized_fde_const_energy
from nodusformer_fde.fde_pyscf import eval_exact_int1e_grids_gpu
from nodusformer_fde.fde_pyscf import eval_rho_with_hessian
from nodusformer_fde.fde_pyscf import eval_v_emb_numpy
from nodusformer_fde.fde_pyscf import gga_pointwise_potential
from nodusformer_fde.fde_pyscf import run_gpu4pyscf_rks
from nodusformer_fde.fde_pyscf import run_monomer_fat_pyscf
from nodusformer_fde.fde_smooth import FDESmoothPotentialData
from nodusformer_fde.fde_smooth import RadialCoreSplines
from nodusformer_fde.fde_smooth import build_far_macro_grid
from nodusformer_fde.fde_smooth import build_radial_core_splines
from nodusformer_fde.fde_smooth import build_smooth_fde_from_monomer_fat
from nodusformer_fde.fde_smooth import build_smooth_fde_from_pyscf
from nodusformer_fde.fde_smooth import damped_dipole_kernel
from nodusformer_fde.fde_smooth import erf_over_r_exact
from nodusformer_fde.fde_smooth import eval_box_taper_c2
from nodusformer_fde.fde_smooth import eval_near_multipole_singular
from nodusformer_fde.fde_smooth import eval_nonsingular_es_residual
from nodusformer_fde.fde_smooth import eval_v_emb_smooth_numpy
from nodusformer_fde.fde_smooth import interp3d_cubic_bspline
from nodusformer_fde.fde_smooth import interp3d_trilinear
from nodusformer_fde.fde_smooth import prefilter_cubic_bspline_1d
from nodusformer_fde.fde_smooth import prefilter_cubic_bspline_3d
from nodusformer_fde.fde_smooth import quintic_smoothstep
from nodusformer_fde.runner import NodusFDESystemBundle
from nodusformer_fde.runner import attach_polarizable_to_fde_spec
from nodusformer_fde.runner import build_nodus_config_for_subsystem_A
from nodusformer_fde.runner import build_nodus_fde_system
from nodusformer_fde.runner import build_nodus_pseudobond_capped_system
from nodusformer_fde.runner import build_nodus_smooth_fde_system
from nodusformer_fde.runner import build_nodus_spin_polarized_fde_system
from nodusformer_fde.runner import build_nodus_system_spec
from nodusformer_fde.runner import configure_trainer_with_fde
from nodusformer_fde.runner import extract_pyscf_shells
from nodusformer_fde.runner import make_nodus_c_cap_ecp_spec
from nodusformer_fde.runner import make_nodus_fde_potential_spec
from nodusformer_fde.runner import make_nodus_smooth_fde_spec
from nodusformer_fde.runner import pyscf_mol_to_nodus_ao_basis
from nodusformer_fde.runner import run_nodus_self_consistent_fat_vmc

__all__ = [
    "C_CAP_ECP_TERMS",
    "C_CAP_NWCHEM_BASIS_TEXT",
    "C_CAP_NWCHEM_ECP_TEXT",
    "C_CAP_PYSCF_LABEL",
    "DEFAULT_ATOMIC_POLARIZABILITIES_BOHR3",
    "FDEGridMetadata",
    "FDEPolarizableData",
    "FDEPotentialData",
    "FDESmoothPotentialData",
    "NodusFDESystemBundle",
    "PseudobondCappedFDESystem",
    "RadialCoreSplines",
    "SpinPolarizedFDEBundle",
    "WuYangFDEResult",
    "attach_polarizable_to_fde_spec",
    "build_far_macro_grid",
    "build_fde_grid_from_pyscf",
    "build_monomer_fde_hcore",
    "build_nodus_config_for_subsystem_A",
    "build_nodus_fde_system",
    "build_nodus_pseudobond_capped_system",
    "build_nodus_smooth_fde_system",
    "build_nodus_spin_polarized_fde_system",
    "build_nodus_system_spec",
    "build_polarizable_fde_spec",
    "build_pseudobond_capped_fde_system",
    "build_radial_core_splines",
    "build_smooth_fde_from_monomer_fat",
    "build_smooth_fde_from_pyscf",
    "build_spin_polarized_fde_from_pyscf",
    "build_submol_for_atoms",
    "compute_auto_box",
    "compute_conserved_multipoles_B",
    "compute_linearized_fde_const_energy",
    "compute_mean_active_field_pyscf",
    "configure_trainer_with_fde",
    "damped_dipole_kernel",
    "erf_over_r_exact",
    "eval_active_electric_field_walkers",
    "eval_box_taper_c2",
    "eval_damped_electric_field_kernel",
    "eval_exact_int1e_grids_gpu",
    "eval_near_multipole_singular",
    "eval_nonsingular_es_residual",
    "eval_rho_with_hessian",
    "eval_v_emb_numpy",
    "eval_v_emb_smooth_numpy",
    "eval_v_emb_spin_numpy",
    "eval_v_pol_mutual_cp_numpy",
    "extract_pyscf_shells",
    "fit_vmc_walkers_to_monomer_dm",
    "gga_pointwise_potential",
    "interp3d_cubic_bspline",
    "interp3d_trilinear",
    "make_nodus_c_cap_ecp_spec",
    "make_nodus_fde_potential_spec",
    "make_nodus_smooth_fde_spec",
    "prefilter_cubic_bspline_1d",
    "prefilter_cubic_bspline_3d",
    "pyscf_mol_to_nodus_ao_basis",
    "quintic_smoothstep",
    "run_gpu4pyscf_rks",
    "run_monomer_fat_pyscf",
    "run_nodus_self_consistent_fat_vmc",
    "run_self_consistent_fat_vmc",
    "solve_hybrid_wuyang_fde",
    "solve_mutual_thole_relay",
    "spin_gga_pointwise_potential",
    "update_polarizable_spec_from_walkers",
]
