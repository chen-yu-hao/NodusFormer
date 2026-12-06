# Relativistic Neural-Network VMC in NodusFormer (`ferminet_cpp`)

NodusFormer implements a complete, zero-JIT **C++17 (AVX-512 + OpenMP + MKL/BLAS)** and **CUDA GPU (`sm_89`/`sm_90`, IEEE `FP64` & `FP32`/`TF32`)** relativistic Variational Monte Carlo stack covering scalar and two-component spinor relativistic Hamiltonians, exact relativistic nuclear cusps and singularities, symmetry projectors, spin-marginalized GPU MCMC, and explicit two-electron Breit–Pauli spin-orbit observables.

---

## 1. Relativistic Hamiltonians & Model Potentials

Configured via `system.relativistic.hamiltonian`:

| Hamiltonian | Mode | Wavefunction | Description |
|---|---|---|---|
| `"zora"` (`spin_orbit=false`) | 1-component scalar | Real/Complex `FermiNet` or `Psiformer` | Scalar Zeroth-Order Regular Approximation $T_{\text{ZORA}} = \mathbf{p}\cdot K(\mathbf{r})\mathbf{p}$, $K(\mathbf{r}) = \frac{c^2}{2c^2 - V_{\text{model}}(\mathbf{r})}$, evaluated in **1 Forward-Laplacian `Jet` pass** via isotropic metric $L_i = \sqrt{K(\mathbf{r}_i)}\,I_3$ |
| `"zora_so"` (or `"zora"` + `spin_orbit=true`) | 2-component spinor | `SpinorWavefunction` / `GpuSpinorWavefunction<T>` | Full two-component ZORA + spin-orbit coupling $H_{\text{ZORA+SOC}} = T_{\text{ZORA}} + \sum_i \boldsymbol{\sigma}_i \cdot (\mathbf{w}_i \times \mathbf{p}_i) + V_{ee} + V_{en} + V_{nn}$ |
| `"so_ecp"` | 2-component valence spinor | `SpinorWavefunction` / `GpuSpinorWavefunction<T>` | Nonlocal relativistic effective core potentials $H_{\text{SO-ECP}} = T_{\text{NR}} + V_{\text{Coul}}^{\text{eff}} + V_{\text{loc}} + V^{\text{AREP}} + V^{\text{SOREP}}$ with Haar-random $SO(3)$ icosahedral (`12`) / Lebedev (`14, 26, 38, 50`) quadrature |

### ZORA Model Potentials (`system.relativistic.zora_potential`)
- `"nuclear"`: Bare nuclear Coulomb potential $V_{\text{nuc}}(\mathbf{r}) = -\sum_A Z_A / |\mathbf{r} - \mathbf{R}_A|$.
- `"screened"`: Thomas–Fermi–Molière 3-exponential neutral-atom screening.
- `"atomic"` ($L_8$-MAPA): Smooth $C^\infty$ Minimum of Atomic Potentials (`p = 8` soft-min) built from the 92-element Salvat 3-Yukawa HelFEM LDA table ($Z = 1\dots 92$, Molière fallback for $Z > 92$), eliminating ZORA gauge non-invariance (`< 1e-12 Ha` monomer core shift in molecules).
- `"atomic_sapa"`: Additive superposition of 3-Yukawa neutral-atom potentials.

### Spin-Orbit Screening (`system.relativistic.so_screening`)
- `"none"`: Unscreened $\mathbf{w}(\mathbf{r}) = \nabla K(\mathbf{r})$.
- `"boettger"`: Boettger / Filatov–Zou–Cremer screened-nuclear-spin-orbit (SNSO) scaling $Q_p(Z_A) = \min(2.34,\, 0.8 Z_A)$ smoothly switched on outside the $1s$ core radius while preserving the exact $r \to 0$ Thomson limit.

### Scaled ZORA (`observables.zora_scaled = true`)
- Zero-extra-pass IBP estimator `zora_d_ibp` $= \sum_i \frac{c^2}{(2c^2 - V_{\text{model}}(\mathbf{r}_i))^2} |\nabla_i \ln\Psi|^2 \ge 0$ and 1-pass Hermitian operator `zora_d` $= \operatorname{Re}[(\hat{D}\Psi)/\Psi]$.
- Post-processing utility `ferminet_cpp.scaled_zora_energy_linearized(energy, zora_d_ibp)` computes $\bar{E}_{\text{scaled}} = \bar{E}/(1 + \bar{D})$ with correlated flyvbjerg-style blocking standard error (exact 1-electron Dirac energy recovery for hydrogenic ions).

---

## 2. Relativistic Nuclear Singularities & ZORA–Thomson Cusps

1. **Exact Weak Nuclear Singularity (`NuclearSingularityWavefunction` / `GpuNuclearSingularityWavefunction<T>`)**:
   $$\Psi(\mathbf{R}) = \left[\prod_{i, A} \left(\frac{r_{iA}}{r_{iA} + \rho_A}\right)^{s_A}\right] \Psi_{\text{smooth}}(\mathbf{R}), \qquad s_A(\ell) = \sqrt{\ell(\ell+1) + 1 - Z_A^2/c^2} - (\ell + 1) \le 0,$$
   with default $\rho_A = \max(0.5,\, 1/Z_A)$ and cancellation-free analytical 3D Euclidean & metric Hessians.
2. **Hyperboloid $s_{1/2}$ & 2nd-Order Padé–Thomson $p_{1/2}$ Cusps (`thomson_cusp = true`, `so_adapted_orbitals = true`)**:
   - Spin-orbit-adapted orbital head $\phi_k(\mathbf{r}_i) = A_k(\mathbf{r}_i) + \sum_A (\boldsymbol{\sigma}_i \cdot \hat{\mathbf{r}}_{iA}) B_{kA}(\mathbf{r}_i)$.
   - Exact $r \to 0$ Thomson cusp cancellation across $Z = 1\dots 92$ with $>100\times$ sub-core local-energy variance reduction on heavy nuclei.
3. **Multi-Scale Relativistic Input Features (`network.zora_features = true`)**:
   - Appends smooth Thomson-scaled coordinates $\mathbf{r}_{iA}/\sqrt{r_{iA}^2 + r_{T,A}^2}$ ($r_{T,A} = Z_A/(2c^2)$) and multi-scale log features $\ln(1 + r_{iA}/\ell_{A,m})$ to the 1-electron stream without cusps at $r_{iA} = 0$.

---

## 3. Two-Component Spinor Architectures & Exact Symmetry Projectors

- **Backbones**: `SpinorPsiformer` (Pre-RMSNorm / Post-LayerNorm self-attention + `mlp_linear_out`, automatic `spin_in_backbone = (N_e <= spin_backbone_max_electrons)`) and `SpinorFermiNet` (spin-equivariant 1e/2e streams + SchNet convolutions).
- **Spin Representations**: `"discrete"` ($s_i \in \{+1, -1\}$, enabling `O(K N^3)` Sherman–Morrison spin-flip ratios and exact $2^N$ spin marginalization for $N_e \le 8$) and `"continuous"` ($s_i \in [0, 2\pi)$).
- **Jastrow Factors**: `"simple_ee"` (dynamical parallel/antiparallel cusps $\frac{1}{4}, \frac{1}{2}$), `"spatial_ee"` ($SO(3)\times SU(2)$-invariant opposite-spin Kato cusp $\frac{1}{2}$ required for $J$-projection), and `"none"`.
- **Exact Symmetry Projectors** (fused into a single batched `[B * |G|, ...]` GPU forward/Jet/VJP pass):
  - `system.relativistic.target_mj` (`mj_projection_order = K`): Cyclic $C_K$ $J_z = M_J$ projector stacking $K \cdot N_{\text{det}}$ phase-twisted determinants.
  - `system.relativistic.j0_projection`: Chiral tetrahedral `"T"` ($|G|=12$, isolates $J=0$ above $J=1,2$), octahedral `"O"` ($|G|=24$, annihilates $J=1,2,3$), and dihedral `"D4_A2"` ($|G|=8$, isolates $|J=1, M_J=0\rangle$ above $J=0,2$).
  - `system.parity` (`+1` or `-1`): Spatial inversion parity $\Psi_P(\mathbf{R}, \mathbf{S}) = \Psi(\mathbf{R}, \mathbf{S}) + P\,\Psi(2\mathbf{c}-\mathbf{R}, \mathbf{S})$.

---

## 4. CUDA GPU Acceleration Architecture

- **Large-$N$ IEEE `FP64` Complex & Real Slater Determinants**: Lifts the $N_e \le 32$ warp-register cap via arbitrary-$N$ LU/pivoting CUDA kernels while keeping all complex `slogdet`, Sherman–Morrison `inv(A)` spin-flip traces, and `logdet_matmul` sums in IEEE `FP64` even when the neural backbone executes in `FP32`/`TF32`.
- **100% VRAM-Resident Spinor MCMC (`GpuSpinorSampler<T>`)**:
  - Exact $2^N$ marginal-$R$ Metropolis + categorical-$S$ Block-Gibbs sampler (`N_e <= marginal_spin_max_electrons`) with zero spin autocorrelation.
  - $O(K N)$ $2\times 2$ Woodbury rank-1/rank-2 single-flip & pair-swap spin Metropolis for general $N_e$ without extra backbone passes.
- **Complex Wirtinger Optimizers (`GpuTrainer<T>`)**:
  - `Adam`, `LAMB`, block-Kronecker complex `KFAC` ($G = G_{\text{re}} + G_{\text{im}}$), and **complex GPU `P-SPRING`** (`GpuSpringOptimizer<T>::step_complex_inplace` solving the $[B, B]$ real+imaginary Gram system $O_{\text{re}} O_{\text{re}}^T + O_{\text{im}} O_{\text{im}}^T + \lambda I$ via cuBLAS/cuSOLVER in `FP64`) + second-half parameter EMA (`optim.ema_decay`).
- **Relativistic Observables on GPU (`GpuRelativisticEngine<T>`)**:
  - `observables.spin_orbit`: `(e_so, sz, lz, jz)`.
  - `observables.bp_so_2e`: Explicit two-electron Breit–Pauli spin-same-orbit + spin-other-orbit `(bp_sso, bp_soo, bp_so_2e)` with optional unbiased Ewald–IBP variance reduction (`bp_so_2e_width > 0`).
  - `observables.breit_pauli`: 1st-order scalar Breit–Pauli `(bp_mv, bp_d1, bp_d2, bp_ssc, bp_oo, bp_total)`.
  - `observables.s2`: Exact $2^N$-marginalized $\langle \hat{S}^2 \rangle$ on spin-free discrete spinors.

### Measured NVIDIA H200 GPU vs `28`-Core AVX-512 CPU Throughput

All benchmarks below use full `4`-layer, `4`-head (`heads_dim = 64`, `16` determinants, `1.66M–1.91M` parameters) `Psiformer` / `SpinorPsiformer` wavefunctions with `P-SPRING` (and `observables.spin_orbit` / `observables.zora_scaled` enabled) and **`0 s` JIT startup**:

| Relativistic Workload (`Psiformer` / `SpinorPsiformer`) | Params | Stage | `28c` Xeon CPU (`w/s`) | **H200 `FP64` (`w/s`)** | **H200 `FP32` (`w/s`)** | **H200 Speedup vs `28c` CPU** |
|---|---:|---|---:|---:|---:|---:|
| **`Ne` Scalar ZORA + Scaled ZORA** (`ne_zora`, $10e$) | `1.66M` | `log_psi` | `13,498` | **`338,140`** | **`358,843`** | **`25.1×` (`FP64`) / `26.6×` (`FP32`)** |
| | | `E_L` (`T_ZORA` + `zora_d_ibp`) | `1,075` | **`8,285`** | **`10,728`** | **`7.7×` (`FP64`) / `10.0×` (`FP32`)** |
| | | `param_grad` (VJP) | `1,855` | **`40,381`** | **`41,434`** | **`21.8×` (`FP64`) / `22.3×` (`FP32`)** |
| | | `P-SPRING` step | `207` | **`2,221`** *(B=256)* | **`2,089`** *(B=1024)* | **`10.7×` (`FP64`) / `10.1×` (`FP32`)** |
| **`B` 2c `ZORA+SOC` ($2^5$ Spin-Marginalized)** (`b_zora_so`, $5e$) | `1.74M` | `log_psi` | `16,126` | **`452,530`** | **`344,868`** | **`28.1×` (`FP64`) / `21.4×` (`FP32`)** |
| | | `mcmc` ($2^5$ Marginal-Gibbs) | `782` | **`3,307`** | **`4,177`** | **`4.2×` (`FP64`) / `5.3×` (`FP32`)** |
| | | `param_grad` (Complex VJP) | `555` | **`2,581`** | **`4,633`** | **`4.7×` (`FP64`) / `8.3×` (`FP32`)** |
| | | Complex `P-SPRING` step | `67` | **`285`** *(B=256)* | **`249`** *(B=1024)* | **`4.3×` (`FP64`) / `3.7×` (`FP32`)** |
| **`Ne` 2c `ZORA+SOC` (Woodbury Spin-MCMC)** (`ne_zora_so`, $10e$) | `1.91M` | `log_psi` | `2,909` | **`250,781`** | **`266,923`** | **`86.2×` (`FP64`) / `91.8×` (`FP32`)** |
| | | `E_L` (`ZORA+SOC`) | `451` | **`6,446`** | **`7,460`** | **`14.3×` (`FP64`) / `16.5×` (`FP32`)** |
| | | `mcmc` (Woodbury + RWMH) | `744` | **`7,067`** | **`7,428`** | **`9.5×` (`FP64`) / `10.0×` (`FP32`)** |
| | | `param_grad` (Complex VJP) | `352` | **`2,303`** | **`3,927`** | **`6.5×` (`FP64`) / `11.2×` (`FP32`)** |
| | | Complex `P-SPRING` step | `66` | **`639`** *(B=256)* | **`418`** *(B=1024)* | **`9.7×` (`FP64`) / `6.3×` (`FP32`)** |
| **`Pb` 2c `SO-ECP` (`crenbl`, 26-pt Lebedev)** ($Z=82$, $14e$ val) | `1.81M` | `log_psi` | `3,555` | **`190,781`** | **`212,313`** | **`53.7×` (`FP64`) / `59.7×` (`FP32`)** |
| | | `E_L` (`AREP + SOREP`) | `24.5` | **`368.4`** | **`425.2`** | **`15.0×` (`FP64`) / `17.4×` (`FP32`)** |
| | | `mcmc` (Woodbury + RWMH) | `604` | **`4,808`** | **`4,996`** | **`8.0×` (`FP64`) / `8.3×` (`FP32`)** |
| | | Complex `P-SPRING` step | `14.7` | **`237.9`** *(B=256)* | **`219.5`** *(B=1024)* | **`16.2×` (`FP64`) / `14.9×` (`FP32`)** |

---

## 5. CLI & Python Quickstart

### Standalone `ferminet_cli`
```bash
# 1. Scalar ZORA + Scaled ZORA on Neon (auto-defaults to FP64 on CUDA)
./build_cuda/ferminet_cli --preset=ne_zora --device=cuda \
  --config.batch_size=1024 --config.optim.optimizer=spring --steps=500

# 2. Two-component ZORA + Spin-Orbit on Boron (2P_{1/2}, M_J = +1/2)
./build_cuda/ferminet_cli --preset=b_zora_so --device=cuda \
  --config.batch_size=1024 --config.system.relativistic.has_target_mj=true \
  --config.system.relativistic.target_mj=0.5 --config.optim.optimizer=spring --steps=500

# 3. Stage-by-stage GPU throughput benchmark
./build_cuda/ferminet_cli --preset=b_zora_so --device=cuda --precision=fp64 \
  --config.batch_size=1024 --benchmark
```

### Python + PySCF Integration (`nodusformer_relativistic`)
```python
import pyscf.gto
import ferminet_cpp as fc
from nodusformer_relativistic import configure_relativistic_trainer

mol = pyscf.gto.M(
    atom="Pb 0 0 0",
    basis="crenbl",
    ecp={"Pb": "crenbl"},
    spin=2,
    verbose=0,
)

cfg = fc.FermiNetConfig()
cfg.set("batch_size", 1024)
cfg.set("system.relativistic.hamiltonian", "so_ecp")
cfg.set("system.relativistic.so_ecp_quad_points", 26)
cfg.set("system.relativistic.has_target_mj", True)
cfg.set("system.relativistic.target_mj", 2.0)
cfg.set("system.relativistic.mj_projection_order", 6)
cfg.set("network.network_type", "psiformer")
cfg.set("network.jastrow", "spatial_ee")
cfg.set("pretrain.iterations", 200)
cfg.set("optim.optimizer", "spring")
cfg.set("observables.spin_orbit", True)

trainer = configure_relativistic_trainer(cfg, pyscf_mol=mol, backend="cuda", precision="fp64")
trainer.initialize()
trainer.pretrain(200)
trainer.burn_in(100)
hist = trainer.run(300)
```
