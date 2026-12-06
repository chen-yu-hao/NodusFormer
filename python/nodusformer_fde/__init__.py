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

"""NodusFormer Frozen Density Embedding (FDE) package.

Pure NumPy + PySCF preparation and C++/CUDA ``ferminet_cpp`` integration with
zero runtime JAX dependency.
"""

from nodusformer_fde.fde_pyscf import FDEGridMetadata
from nodusformer_fde.fde_pyscf import FDEPotentialData
from nodusformer_fde.fde_pyscf import build_fde_grid_from_pyscf
from nodusformer_fde.fde_pyscf import build_monomer_fde_hcore
from nodusformer_fde.fde_pyscf import compute_auto_box
from nodusformer_fde.fde_pyscf import compute_linearized_fde_const_energy
from nodusformer_fde.fde_pyscf import eval_rho_with_hessian
from nodusformer_fde.fde_pyscf import eval_v_emb_numpy
from nodusformer_fde.fde_pyscf import gga_pointwise_potential
from nodusformer_fde.fde_pyscf import run_gpu4pyscf_rks
from nodusformer_fde.runner import NodusFDESystemBundle
from nodusformer_fde.runner import build_nodus_config_for_subsystem_A
from nodusformer_fde.runner import build_nodus_fde_system
from nodusformer_fde.runner import build_nodus_system_spec
from nodusformer_fde.runner import configure_trainer_with_fde
from nodusformer_fde.runner import extract_pyscf_shells
from nodusformer_fde.runner import make_nodus_fde_potential_spec
from nodusformer_fde.runner import pyscf_mol_to_nodus_ao_basis

__all__ = [
    "FDEGridMetadata",
    "FDEPotentialData",
    "NodusFDESystemBundle",
    "build_fde_grid_from_pyscf",
    "build_monomer_fde_hcore",
    "build_nodus_config_for_subsystem_A",
    "build_nodus_fde_system",
    "build_nodus_system_spec",
    "compute_auto_box",
    "compute_linearized_fde_const_energy",
    "configure_trainer_with_fde",
    "eval_rho_with_hessian",
    "eval_v_emb_numpy",
    "extract_pyscf_shells",
    "gga_pointwise_potential",
    "make_nodus_fde_potential_spec",
    "pyscf_mol_to_nodus_ao_basis",
    "run_gpu4pyscf_rks",
]
