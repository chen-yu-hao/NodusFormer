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

"""PySCF Delta-SCF preparation, analysis, and runner helpers for NodusFormer core-hole NN-VMC."""

from nodusformer_core_hole.analysis import HARTREE_TO_EV
from nodusformer_core_hole.analysis import binding_energy_ev
from nodusformer_core_hole.analysis import blocked_mean
from nodusformer_core_hole.analysis import extrapolate_inverse_lambda
from nodusformer_core_hole.analysis import summarize_stats_csv
from nodusformer_core_hole.delta_scf import DeltaScfResult
from nodusformer_core_hole.delta_scf import NodusCoreHoleBundle
from nodusformer_core_hole.delta_scf import basis_per_element
from nodusformer_core_hole.delta_scf import build_core_hole_bundle
from nodusformer_core_hole.delta_scf import build_pyscf_mol
from nodusformer_core_hole.delta_scf import delta_scf
from nodusformer_core_hole.delta_scf import load_orbital_coeff
from nodusformer_core_hole.delta_scf import localized_core_orbital
from nodusformer_core_hole.delta_scf import neutral_core_orbital
from nodusformer_core_hole.delta_scf import num_core_orbitals
from nodusformer_core_hole.delta_scf import occupation_in_determinant
from nodusformer_core_hole.delta_scf import orbital_norm
from nodusformer_core_hole.delta_scf import pyscf_mol_to_nodus_ao_basis
from nodusformer_core_hole.delta_scf import pyscf_mol_to_system_spec
from nodusformer_core_hole.delta_scf import reference_1s_overlap
from nodusformer_core_hole.delta_scf import save_orbital
from nodusformer_core_hole.runner import attach_core_hole_bundle
from nodusformer_core_hole.runner import build_core_hole_config
from nodusformer_core_hole.runner import run_core_hole_vmc

__all__ = [
    "HARTREE_TO_EV",
    "DeltaScfResult",
    "NodusCoreHoleBundle",
    "attach_core_hole_bundle",
    "basis_per_element",
    "binding_energy_ev",
    "blocked_mean",
    "build_core_hole_bundle",
    "build_core_hole_config",
    "build_pyscf_mol",
    "delta_scf",
    "extrapolate_inverse_lambda",
    "load_orbital_coeff",
    "localized_core_orbital",
    "neutral_core_orbital",
    "num_core_orbitals",
    "occupation_in_determinant",
    "orbital_norm",
    "pyscf_mol_to_nodus_ao_basis",
    "pyscf_mol_to_system_spec",
    "reference_1s_overlap",
    "run_core_hole_vmc",
    "save_orbital",
    "summarize_stats_csv",
]
