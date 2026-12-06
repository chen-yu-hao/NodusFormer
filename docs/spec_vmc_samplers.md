# Specification: VMC Samplers, Loss Functions, Pretraining, and Basis-Anchored / Max-Min Excited-State VMC

> **Scope & Provenance**: Complete mathematical and algorithmic specification of `ferminet/mcmc.py`, `ferminet/samplers/*`, `ferminet/loss.py`, `ferminet/pretrain.py`, `ferminet/basis_anchor.py`, `ferminet/overlap_estimators.py`, `ferminet/basis_anchored_vmc.py`, `ferminet/maxmin_anchor.py`, `ferminet/benchmark_basis_anchor.py`, `ferminet/plot_overlap_tails.py`, `scripts/*`, and all corresponding unit tests in `ferminet/tests/` for the C++ rewrite in `/data2/lyl/VMC/ferminet_cpp`.

---

## Table of Contents

1. [Conventions & Shared Data Contracts](#1-conventions--shared-data-contracts)
2. [Legacy Metropolis-Hastings MCMC (`mcmc.py`)](#2-legacy-metropolis-hastings-mcmc-mcmcpy)
3. [Physics-Aware QMC Samplers & SMC Co-Design (`samplers/`)](#3-physics-aware-qmc-samplers--smc-co-design-samplers)
   - 3.1 `SamplerState` & Step-Size Adaptation (`samplers/__init__.py`)
   - 3.2 Nuclear-Adaptive Local Length Scales & Block Masks (`local_scale.py`)
   - 3.3 Multi-Scale Random Walk Metropolis-Hastings (`multiscale_rwmh.py`)
   - 3.4 Nuclear-Adaptive UNR-MALA & Barker Drift-Diffusion (`unr_mala.py`)
   - 3.5 Incremental Single-Electron Multiple-Try Metropolis (`single_electron_mcmc.py`)
   - 3.6 Hybrid Kernel Orchestration (`samplers/__init__.py`)
   - 3.7 Sequential Monte Carlo Reweighting & Systematic Resampling (`smc_reweight.py`)
   - 3.8 Online Mixing Diagnostics & Sokal Autocorrelation (`diagnostics.py`)
4. [VMC Loss Functions & Custom-JVP Gradients (`loss.py`)](#4-vmc-loss-functions--custom-jvp-gradients-losspy)
   - 4.1 Outlier Clipping (`clip_local_values`)
   - 4.2 Standard & Ensemble Determinant-of-Ansätze Energy Loss (`make_loss`)
   - 4.3 Optimizer Interface Conventions: Factor of $1/2$, KFAC, and SPRING/minSR
   - 4.4 Wasserstein QMC Score-Matching Loss (`make_wqmc_loss`)
   - 4.5 Orthogonal-Penalty Excited-State Loss (`make_energy_overlap_loss`)
   - 4.6 Spin ($S^2$) and Symmetry Operator Penalties
5. [Hartree-Fock Pretraining (`pretrain.py`)](#5-hartree-fock-pretraining-pretrainpy)
6. [Gaussian-Basis Multi-Determinant Reference Wavefunctions (`basis_anchor.py`)](#6-gaussian-basis-multi-determinant-reference-wavefunctions-basis_anchorpy)
7. [Log-Domain Overlap, Multiplier & Guiding Estimators (`overlap_estimators.py`)](#7-log-domain-overlap-multiplier--guiding-estimators-overlap_estimatorspy)
8. [Basis-Anchored Excited-State VMC Pipeline (`basis_anchored_vmc.py`)](#8-basis-anchored-excited-state-vmc-pipeline-basis_anchored_vmcpy)
9. [Max-Min Stiefel Subspace Extension (`maxmin_anchor.py`)](#9-maxmin-stiefel-subspace-extension-maxmin_anchorpy)
10. [C++ Architecture & High-Performance Implementation Notes](#10-c-architecture--high-performance-implementation-notes)

---

## 1. Conventions & Shared Data Contracts

1. **Units**: Atomic units ($\hbar = m_e = e = 4\pi\varepsilon_0 = 1$; distances in Bohr, energies in Hartree) throughout all modules.
2. **Electron Ordering & Spins**:
   - Total electrons $N_e = n_\alpha + n_\beta$, spatial dimension $d$ (default $d = 3$), coordinate dimension $D = N_e d$.
   - Single-state walker position vector $x \in \mathbb{R}^{N_e d}$ stores $\alpha$-spin electrons first ($0 \le i < n_\alpha$), followed by $\beta$-spin electrons ($n_\alpha \le i < N_e$).
   - Spin array `spins` has shape $(B, N_e)$ with entries $+1$ ($\alpha$) and $-1$ ($\beta$).
   - Multi-state ensemble/penalty runs (`cfg.system.states = K > 0`) stack $K$ configurations per walker: `positions` has shape $(B, K \cdot N_e d)$ and `spins` has shape $(B, K \cdot N_e)$, whereas `atoms` $(B, N_a, d)$ and `charges` $(B, N_a)$ are shared across states.
3. **Wavefunction Output Convention**:
   - `signed_network(params, pos, spins, atoms, charges) -> (phase_or_sign, log_abs_psi)`:
     - Real wavefunctions (`complex_output = False`): `sign` $\in \{-1, 0, +1\}$, `log_abs_psi` $= \ln|\Psi(x)| \in \mathbb{R}$.
     - Complex wavefunctions (`complex_output = True`): `phase` $= \arg\Psi(x) \in \mathbb{R}$, `log_abs_psi` $= \ln|\Psi(x)| \in \mathbb{R}$, so $\ln\Psi(x) = \ln|\Psi(x)| + i\,\text{phase}(x)$.
   - `logabs_network(params, pos, spins, atoms, charges) -> log_abs_psi`: returns scalar $\ln|\Psi(x)|$.
   - Target Born probability density: $\pi(x) \propto |\Psi(x)|^2 = \exp(2\ln|\Psi(x)|)$, so `lp = 2.0 * log_abs_psi`.
4. **Periodic Boundary Conditions (PBC) Lattice Convention**:
   - Lattice matrix $L \in \mathbb{R}^{d \times d}$ uses **column-vector** convention: column $L_{:, l}$ is the $l$-th supercell lattice vector.
   - Fractional coordinates of row vector $r \in \mathbb{R}^d$: $s = L^{-1} r$ (`einsum('il,...l->...i', inv(L), r)`), mapped back via $r_{\text{prim}} = L (s \bmod 1)$ (Python floor-mod `% 1.0` into $[0, 1)$).
   - Minimum-image displacement of $\Delta r$: $\Delta s = L^{-1}\Delta r$, $\Delta s_{\text{mic}} = \Delta s - \operatorname{round}(\Delta s)$, $\Delta r_{\text{mic}} = L\,\Delta s_{\text{mic}}$.

---

## 2. Legacy Metropolis-Hastings MCMC (`mcmc.py`)

`mcmc.py` operates directly on batched configurations of shape $(B, D)$ (or $(B, K \cdot D)$ when `states = K > 0`).

### 2.1 Helper Functions
- **`map_to_simulation_cell(pos, lattice, rec, ndim)`**:
  Given reciprocal lattice $R_{\text{rec}} = 2\pi L^{-1}$, computes:
  $$s = \left(\frac{R_{\text{rec}}}{2\pi} r\right) \bmod 1.0, \qquad r' = L s$$
- **`_harmonic_mean(x, atoms)`**:
  For $x$ reshaped to $(B, N_e, 1, d)$ and `atoms` of shape $(N_a, d)$:
  $$r_{ia} = \|x_i - R_a\|_2, \qquad h_i(x) = \left(\frac{1}{N_a}\sum_{a=1}^{N_a} \frac{1}{r_{ia}}\right)^{-1}$$
  *(Note: suffers from $O(1/N_a)$ step-size collapse in large molecules and $r_{ia}\to 0$ singularity; superseded by `samplers/local_scale.py`.)*
- **`_log_prob_gaussian(x, mu, sigma)`**:
  For $x, \mu, \sigma$ broadcastable to $(B, N_e, 1, d)$ (with $\sigma$ having trailing dim $1$, shape $(B, N_e, 1, 1)$):
  $$\ln q(x \mid \mu, \sigma) = \sum_{i=1}^{N_e}\sum_{\alpha=1}^{d} -\frac{(x_{i\alpha} - \mu_{i\alpha})^2}{2\sigma_i^2} - d \sum_{i=1}^{N_e} \ln \sigma_i$$
- **`mh_accept(x1, x2, lp_1, lp_2, ratio, key, num_accepts)`**:
  Draws $u \sim \text{Uniform}(0, 1)^B$, accepts walker $b$ iff $\text{ratio}_b > \ln u_b$, updates `(x_new, lp_new)`, and increments `num_accepts += sum(cond)`.

### 2.2 All-Electron Move (`mh_update`)
Given `width` ($w = \text{stddev}$):
1. **Symmetric (`atoms is None`)**:
   - $x_2 = \text{map\_to\_cell}(x_1 + w \varepsilon)$, $\varepsilon \sim \mathcal{N}(0, I_{B \times D})$.
   - $\text{lp}_2 = 2 f(\theta, x_2)$, $\text{ratio} = \text{lp}_2 - \text{lp}_1$.
2. **Asymmetric (`atoms is not None`)**:
   - $h_1 = \text{\_harmonic\_mean}(x_1, \text{atoms})$, $x_2 = \text{map\_to\_cell}(x_1 + w h_1 \varepsilon)$.
   - $\text{lp}_2 = 2 f(\theta, x_2)$, $h_2 = \text{\_harmonic\_mean}(x_2, \text{atoms})$.
   - Forward log-density $\text{lq}_1 = \text{\_log\_prob\_gaussian}(x_1, x_2, w h_1)$ ($= \ln q(x_2 \mid x_1)$ by symmetry of $(x_1 - x_2)^2$).
   - Reverse log-density $\text{lq}_2 = \text{\_log\_prob\_gaussian}(x_2, x_1, w h_2)$ ($= \ln q(x_1 \mid x_2)$).
   - $\text{ratio} = \text{lp}_2 + \text{lq}_2 - \text{lp}_1 - \text{lq}_1$.

### 2.3 Block-Electron Move (`mh_block_update`)
- Only supports `atoms is None` (raises `NotImplementedError` if `atoms is not None`).
- Let $N_{\text{tot}} = D / d$ (equals $K N_e$ if `states = K`). Pads trailing zeros by $\text{pad} = (\text{blocks} - (N_{\text{tot}} \bmod \text{blocks})) \bmod \text{blocks}$ electrons, reshapes to $(B, \text{blocks}, M_{\text{blk}}, d)$, perturbs slice `ii = i % blocks` by $w \varepsilon$, strips padding, applies `map_to_cell`, and accepts with $\text{ratio} = \text{lp}_2 - \text{lp}_1$.

### 2.4 Outer Loop & Legacy Width Adaptation (`make_mcmc_step`, `update_mcmc_width`)
- `make_mcmc_step` runs `nsteps = steps * blocks` substeps (note: `train.py` passes `blocks = cfg.mcmc.blocks * num_states`), computing initial `logprob = 2 * batch_network(...)` once and carrying `lp` across substeps. Returns `(new_data, pmove)` where:
  $$\text{pmove} = \text{pmean}\!\left(\frac{\text{num\_accepts}}{\text{nsteps} \cdot B_{\text{device}}}\right)$$
- **`update_mcmc_width(t, width, adapt_frequency, pmove, pmoves, pmove_max=0.55, pmove_min=0.5)`**:
  - Records `pmoves[t % adapt_frequency] = pmove`.
  - When `t > 0` and `t % adapt_frequency == 0`:
    - If `mean(pmoves) > pmove_max`: `width *= 1.1`
    - Else if `mean(pmoves) < pmove_min`: `width /= 1.1`

---

## 3. Physics-Aware QMC Samplers & SMC Co-Design (`samplers/`)

The `ferminet/samplers/` package provides strictly unbiased, detailed-balance-exact QMC kernels engineered for multi-scale molecules (simultaneous heavy-atom $1s$ cores and diffuse valence shells), fermionic nodal singularities, incremental single-electron Multiple-Try Metropolis, and zero-overhead Sequential Monte Carlo (SMC) reweighting across parameter updates.

### 3.1 `SamplerState` & Step-Size Adaptation (`samplers/__init__.py`)

#### `SamplerState` Struct
All fields are finite `float32` / `int32` / `bool` tensors (single-device shapes shown):

| Field | Shape | Dtype | Initial Value (`init_sampler_state`) | Description |
|---|---|---|---|---|
| `width` | `()` | `float32` | $\max(\text{move\_width}, 10^{-8})$ | Canonical primary proposal length scale $\sigma_0$ ($\tau_0 = \frac{1}{2}\sigma_0^2$) |
| `secondary_width` | `()` | `float32` | `secondary_move_width` if $>0$ else `width` | Proposal width for secondary kernel in `'hybrid'` mode |
| `log_width_avg` | `()` | `float32` | $\ln(\text{width})$ | Smoothed log-width baseline for dual averaging |
| `adapt_h` | `()` | `float32` | $0.0$ | Filtered acceptance-error accumulator |
| `adapt_step` | `()` | `int32` | $0$ | Count of adaptation updates executed |
| `log_psi_prev` | `(B_dev,)` | `float32` | `zeros(B_dev)` | Snapshot of $\ln|\Psi_{\theta_{\text{prev}}}(x)|$ for SMC |
| `has_prev_log_psi` | `()` | `bool` | `False` | True once a finite `log_psi` snapshot is cached |
| `pmove_ema` | `()` | `float32` | `target_pmove` | EMA ($\alpha=0.1$) of reported acceptance rate |
| `ess_ema` | `()` | `float32` | $1.0$ | EMA ($\alpha=0.1$) of SMC $\text{ESS}/B_{\text{total}}$ |

#### Default Target Acceptance Rate
If `target_pmove <= 0`:
- `eff_target_pmove = 0.574` for `kernel in ('unr_mala', 'hybrid')` (optimal Roberts-Rosenthal Langevin scaling).
- `eff_target_pmove = 0.50` for `kernel in ('rwmh', 'multiscale_rwmh', 'single_electron')`.
- In `'hybrid'` mode, the secondary kernel always adapts toward `target_pmove_sec = 0.50`.

#### Primary Width Adaptation (`_adapt_primary_width`)
Executed iff `should_adapt == True` (i.e., `primary_steps_taken > 0`) and `adapt_mode != 'none'`. Let $t = \text{adapt\_step} + 1$, $e_t = \text{pmove}_{\text{primary}} - p_{\text{target}}$, $r = \text{adapt\_rate}$ (default $0.05$), $l_{\min} = \ln\max(w_{\min}, 10^{-8})$, $l_{\max} = \ln\max(w_{\max}, w_{\min})$:

1. **`'dual_averaging'` (Damped PI / Hoffman-Gelman for evolving VMC targets, default)**:
   $$\begin{aligned}
   \eta_t &= \max\!\left(\frac{1}{t + 4},\; 0.15\right), \qquad h_t = (1 - \eta_t) h_{t-1} + \eta_t e_t \\
   g_t &= \min\!\left(20\, r \min(\sqrt{t},\, 2.0),\; 2.5\right), \qquad \Delta_t = \operatorname{clip}(g_t h_t,\, -0.5,\, 0.5) \\
   \ln w_t &= \operatorname{clip}(\bar{\ell}_{t-1} + \Delta_t,\, l_{\min},\, l_{\max}), \qquad w_t = \exp(\ln w_t) \\
   \beta_t &= \max(t^{-0.6},\, 0.15), \qquad \bar{\ell}_t = \operatorname{clip}\!\left((1 - \beta_t)\bar{\ell}_{t-1} + \beta_t \ln w_t,\, l_{\min},\, l_{\max}\right)
   \end{aligned}$$
2. **`'robbins_monro'`**:
   $$g_t = \frac{4 r}{\sqrt{1 + t / 50}}, \quad \Delta_t = \operatorname{clip}(g_t e_t, -0.5, 0.5), \quad \ln w_t = \operatorname{clip}(\ln w_{t-1} + \Delta_t, l_{\min}, l_{\max})$$
   with $w_t = \exp(\ln w_t)$, $\bar{\ell}_t = 0.9\bar{\ell}_{t-1} + 0.1\ln w_t$, $h_t = 0.9 h_{t-1} + 0.1 e_t$.
3. **`'legacy'`**:
   With $\text{tol} = 0.025$: multiplies $w_{t-1}$ by $1.1$ if $e_t > \text{tol}$, by $1/1.1$ if $e_t < -\text{tol}$, else $1.0$, clamped to $[w_{\min}, w_{\max}]$.

#### Secondary Width Adaptation (`_adapt_secondary_width`)
In `'hybrid'` mode (when `n_sec > 0`): uses `'legacy'` rule if `adapt_mode == 'legacy'`, otherwise uses the `'robbins_monro'` update on `secondary_width` with $e_{\text{sec}} = \text{pmove}_{\text{sec}} - 0.50$. When `kernel != 'hybrid'`, `secondary_width = width_new`.

---

### 3.2 Nuclear-Adaptive Local Length Scales & Block Masks (`local_scale.py`)

Eliminates the $1/N_a$ harmonic-mean collapse and nuclear $r \to 0$ singularity.

#### Per-Electron Local Scale $s_i(x)$ (`compute_local_scale`)
- If `not use_nuclear_scale` or `atoms is None` or $N_a = 0$ (or `kernel == 'rwmh'`, which forces `use_nuclear_scale = False`), returns $s_i(x) \equiv 1.0$.
- Otherwise, for each electron $i \in \{1,\dots,N_e\}$ and nucleus $a \in \{1,\dots,N_a\}$ with charge $Z_a$ (`z_safe = max(Z_a, 1.0)`):
  1. Displacement $\Delta r_{ia} = r_i - R_a$ (with `minimum_image_displacement` if `lattice is not None`), $r_{ia}^2 = \|\Delta r_{ia}\|_2^2$.
  2. Core-regularized effective distance ($c_{\text{core}}$ default $3.0$, $\varepsilon_{\text{sq}} = 10^{-12}$):
     $$r_{\text{eff}}(i, a) = \sqrt{r_{ia}^2 + \left(\frac{c_{\text{core}}}{\max(Z_a, 1)}\right)^2 + 10^{-12}}$$
  3. Aggregation across nuclei `scale_mode`:
     - **`'softmin'` (default, $\beta = 10.0$)**: Boltzmann-weighted smooth minimum ($C^\infty$ smooth, strictly in $[\min_a r_{\text{eff}}, \max_a r_{\text{eff}}]$, zero $\ln N_a$ bias):
       $$\omega_{ia} = \frac{\exp(-\beta\, r_{\text{eff}}(i,a))}{\sum_{b=1}^{N_a} \exp(-\beta\, r_{\text{eff}}(i,b))}, \qquad s_i^{\text{raw}}(x) = \sum_{a=1}^{N_a} \omega_{ia}\, r_{\text{eff}}(i, a)$$
     - **`'min'`**: $s_i^{\text{raw}}(x) = \min_{a} r_{\text{eff}}(i, a)$.
     - **`'harmonic'`**: $s_i^{\text{raw}}(x) = \left(\frac{1}{N_a}\sum_{a=1}^{N_a} \frac{1}{r_{\text{eff}}(i,a)}\right)^{-1}$.
  4. Clamping ($0 < s_{\min} \le s_{\max}$, defaults $s_{\min} = 0.45, s_{\max} = 1.3$):
     $$s_i(x) = \operatorname{clip}\!\left(s_i^{\text{raw}}(x),\; s_{\min},\; s_{\max}\right)$$

#### Masked Gaussian Transition Log-Densities
- **`log_prob_gaussian_per_electron(x_target, mu, sigma, lattice)`**:
  With $\Delta_i = \text{mic}(x_{\text{target},i} - \mu_i)$:
  $$\ell_i(x_{\text{target}} \mid \mu, \sigma) = -\frac{\|\Delta_i\|_2^2}{2\sigma_i^2} - d \ln \sigma_i$$
  *(Omits $-\frac{d}{2}\ln(2\pi)$, which cancels identically between forward and reverse transitions over the same active electron mask.)*
- **`log_prob_gaussian_masked(x_target, mu, sigma, active_mask, lattice)`**:
  Sums $\ell_i$ over active electrons $i \in \mathcal{A}$ (`active_mask[i] == True`, or all $N_e$ if `None`).
- **`make_block_masks(nelec, blocks)`**:
  Clamps $B_{\text{eff}} = \min(\max(\text{blocks}, 1), N_e)$ and partitions $\{0, \dots, N_e - 1\}$ via `np.array_split` into $B_{\text{eff}}$ disjoint boolean masks of shape $(B_{\text{eff}}, N_e)$ with zero coordinate padding.

---

### 3.3 Multi-Scale Random Walk Metropolis-Hastings (`multiscale_rwmh.py`)

`run_rwmh_chain` runs `total_substeps = num_steps * eff_blocks` iterations of `rwmh_single_step`:
1. Active mask $\mathcal{A} = \text{block\_masks}[i \bmod B_{\text{eff}}]$ (or all electrons if $B_{\text{eff}} = 1$).
2. Proposal std $\sigma_{1,i} = w \cdot s_i(x_1)$ if `use_nuclear_scale and atoms is not None` else $w$.
3. Draw $\varepsilon \sim \mathcal{N}(0, I_{B \times N_e \times d})$, set $x_{\text{prop}} = x_1 + \sigma_1 \varepsilon$, apply mask $x_2 = \operatorname{where}(\mathcal{A}, x_{\text{prop}}, x_1)$, and wrap `map_to_simulation_cell` if PBC.
4. Evaluate $\text{lp}_2 = 2 \ln|\Psi(x_2)|$ (1 batched forward pass per substep).
5. **Log Hastings Ratio**:
   - Asymmetric: compute $\sigma_{2,i} = w \cdot s_i(x_2)$,
     $$\ln\alpha = \text{lp}_2 + \ln q_{\mathcal{A}}(x_1 \mid x_2, \sigma_2) - \text{lp}_1 - \ln q_{\mathcal{A}}(x_2 \mid x_1, \sigma_1)$$
   - Symmetric: $\ln\alpha = \text{lp}_2 - \text{lp}_1$.
6. **Node-Escape Acceptance Rule**:
   - `valid = isfinite(lp_2) & isfinite(log_q_fwd) & (~isnan(log_q_rev)) & (~isnan(log_ratio))`
   - Note: `log_ratio == +inf` (when $\text{lp}_1 = -\infty$ on a node and $\text{lp}_2$ is finite) is **accepted**, allowing walkers initialized on a nodal surface to escape immediately.

---

### 3.4 Nuclear-Adaptive UNR-MALA & Barker Drift-Diffusion (`unr_mala.py`)

Gradient-informed quantum drift-diffusion sampler with exact asymmetric Metropolis-Hastings correction and **1 reverse-mode `value_and_grad` call per substep**.

#### Quantum Force & Local Time Step
For electron $i$ at walker configuration $x \in \mathbb{R}^{N_e \times d}$:
$$F_i(x) = 2\,\nabla_{r_i} \ln|\Psi(x)| \in \mathbb{R}^d, \qquad \sigma_i(x) = w\, s_i(x), \qquad \tau_i(x) = \frac{1}{2}\sigma_i(x)^2$$

#### Cancellation- and Overflow-Free UNR Damped Drift (`unr_damped_drift`, `unr_damped_velocity`)
Umrigar-Nightingale-Runge (1993) damps the singular nodal/cusp drift $\tau_i F_i$ with parameter $a \ge 0$ (`unr_a`, default $1.0$; $a \le 0$ gives undamped $\tau_i F_i$):
$$v_i^{\text{UNR}}(x) = F_i(x)\,\frac{\sqrt{1 + 2 a \tau_i \|F_i\|^2} - 1}{a \tau_i \|F_i\|^2} = F_i(x)\,\frac{2}{\operatorname{hypot}\!\left(1,\, \sqrt{2 a \tau_i}\,\|F_i\|\right) + 1}$$
To prevent both $0/0$ cancellation at $\|F_i\| \to 0$ and `float32` overflow at $\|F_i\| \sim \text{FLT\_MAX}$ near a node:
1. Rescale $F_i$ by $f_{\max} = \max_\alpha |F_{i\alpha}|$ to compute overflow-free $\|F_i\|_2 = f_{\max}\|\tilde{F}_i\|_2$ and unit direction $\hat{F}_i = \tilde{F}_i / \|\tilde{F}_i\|_2$, and let $r_i = \sqrt{2 a \tau_i}\,\|F_i\|_2$.
2. Dual-branch evaluation (algebraically identical):
   - If $r_i < 10^4$ (**normal branch**):
     $$\text{drift}_i = \frac{2 \tau_i}{\operatorname{hypot}(1, r_i) + 1} F_i, \qquad v_i = \frac{2}{\operatorname{hypot}(1, r_i) + 1} F_i$$
   - If $r_i \ge 10^4$ (**extreme branch**, safe even when $r_i = +\infty$, saturating $\|\text{drift}_i\| \to \sqrt{2\tau_i / a} = \sigma_i / \sqrt{a}$):
     $$\rho_i = \frac{1}{\operatorname{hypot}(1/r_i, 1) + 1/r_i} \xrightarrow{r_i \to \infty} 1, \qquad \text{drift}_i = \sqrt{\frac{2\tau_i}{a}}\,\rho_i \hat{F}_i, \qquad v_i = \sqrt{\frac{2}{a \tau_i}}\,\rho_i \hat{F}_i$$
3. **Reversible Global Whitened Drift Norm Cap (`max_global_drift_norm`, default $R_{\max} = 2.5$)**:
   At collective multi-electron nodal singularities ($N_e \gg 1$), per-electron saturation alone allows $\sum_{i=1}^{N_e} \|\text{drift}_i / \sigma_i\|^2 \sim N_e / a$, creating an $\exp(-O(N_e))$ reverse-Hastings rejection trap. Define the $3N_e$-dimensional whitened drift vector $u_i = \text{drift}_i / \sigma_i = \sqrt{\tau_i / 2}\,v_i$ with global norm $\|u\| = \sqrt{\sum_{i,\alpha} u_{i\alpha}^2}$. If $R_{\max} > 0$:
   $$\gamma(x) = \min\!\left(1,\; \frac{R_{\max}}{\max(\|u\|, 10^{-30})}\right), \qquad \text{drift}_i \leftarrow \gamma(x)\,\text{drift}_i, \qquad v_i \leftarrow \gamma(x)\,v_i$$
   Because $\gamma(x)$ is a deterministic function of state $x$ evaluated identically in both forward ($x_1 \to x_2$) and reverse ($x_2 \to x_1$) transitions, **exact detailed balance holds identically** while remaining a no-op ($\gamma = 1$) in bulk regimes where $\|u\| \le R_{\max}$.

#### Proposal Variants in `unr_mala_single_step`
1. **Standard Gaussian UNR-MALA (`unr_use_barker = False`)**:
   - Forward mean $\mu_1 = x_1 + \text{drift}_1$, draw $\varepsilon \sim \mathcal{N}(0, I)$, set $x_{\text{prop}} = \mu_1 + \sigma_1 \varepsilon$, apply active block mask $\mathcal{A}$ and optional PBC wrap to obtain $x_2$.
   - Evaluate `(log_psi_2, grad_2)` via `val_and_grad_fn` at $x_2$; compute $\text{lp}_2 = 2\ln|\Psi(x_2)|$, $F_2 = 2\nabla_{x_2}\ln|\Psi(x_2)|$, $s_2$, $\sigma_2$, $\tau_2$, $\text{drift}_2$, and $\mu_2 = x_2 + \text{drift}_2$.
   - Forward log-density: in OBC (`lattice is None`), uses cancellation-free $-\frac{1}{2}\sum_{\alpha} \varepsilon_{i\alpha}^2 - d\ln\sigma_{1,i}$ directly; in PBC, uses `log_prob_gaussian_masked(x_2, mu_1, sigma_1, active_mask, lattice)`.
   - Reverse log-density: `log_prob_gaussian_masked(x_1, mu_2, sigma_2, active_mask, lattice)`.
2. **Livingstone-Zanella Skew-Symmetric Barker Proposal (`unr_use_barker = True`)**:
   - Uses damped velocity score $g_1 = v_1(x_1) \in \mathbb{R}^{B \times N_e \times d}$.
   - Draw $z = \sigma_1 \varepsilon$ with $\varepsilon \sim \mathcal{N}(0, I)$, draw $u_{\text{flip}} \sim \text{Uniform}(0, 1)^{B \times N_e \times d}$, set coordinate-wise sign $\xi_{i\alpha} = +1$ if $u_{\text{flip},i\alpha} < \operatorname{sigmoid}(g_{1,i\alpha} z_{i\alpha})$ else $-1$, and propose $x_{\text{prop}} = x_1 + \xi \odot z$.
   - Exact masked Barker log-transition density (`_barker_log_prob_masked`):
     $$\ln q_{\mathcal{A}}^{\text{Barker}}(x_{\text{target}} \mid x_{\text{src}}) = \sum_{i \in \mathcal{A}} \left[ -\frac{\|\Delta_i\|_2^2}{2\sigma_{\text{src},i}^2} - d\ln\sigma_{\text{src},i} - \sum_{\alpha=1}^{d} \operatorname{softplus}\!\left(-g_{\text{src},i\alpha}\,\Delta_{i\alpha}\right) \right]$$
     where $-\operatorname{softplus}(-g\,\Delta) = \ln\operatorname{sigmoid}(g\,\Delta)$.
3. **Accept/Reject & Inner-Loop State Caching**:
   - Rejects any proposal where `~isfinite(lp_2)` or `~all(isfinite(force_2_raw))`.
   - Carries `(data, key, lp, force, s, drift_or_score, num_accepts)` via `jnp.where(cond, ...)` to the next substep—requiring **zero** re-evaluations at $x_1$.
   - Optional `grad_chunk_size > 0` chunks `vmap(value_and_grad)` across walkers (padding incomplete tail chunks by repeating the last valid walker, never zeros) to cap peak activation memory.

---

### 3.5 Incremental Single-Electron Multiple-Try Metropolis (`single_electron_mcmc.py`)

Implements **Multiple-Try Metropolis (MTM, Liu, Liang & Wong 2000)** over single-electron moves $e = 0, \dots, N_e - 1$ (`total_moves = num_sweeps * nelec`).

- **Fallback**: When `single_electron_fn is None` and `not use_mtm_without_se_fn` (or `n_trials < 2`), delegates directly to `multiscale_rwmh.run_rwmh_chain(..., blocks=nelec)`.
- **Incremental MTM (`n_trials = K >= 2`, default $K = 4$)**:
  1. Precompute initial network cache `cache_x = single_electron_fn.precompute_batch(params, data)` once before the loop.
  2. At step `step_i`, select electron $e = \text{step\_i} \bmod N_e$ with current coordinate $x_e \in \mathbb{R}^{B \times d}$ and local proposal std $\sigma_x = w\, s(x_e) \in \mathbb{R}^B$.
  3. **Forward $K$-candidate generation**:
     Draw $y_k = \text{map\_to\_cell}(x_e + \sigma_x \varepsilon_k)$ for $k = 1, \dots, K$, $\varepsilon_k \sim \mathcal{N}(0, I_d)$.
  4. **Batched $O(N)$ incremental forward ratio evaluation**:
     Compute $\Delta\ell_k = \ln|\Psi(x_{-e}, y_k)| - \ln|\Psi(x)|$ for all $K$ candidates simultaneously via `single_electron_fn.eval_log_ratios_grouped_batch(cache_x, w_idx, e_idx_b, y_cand)`.
  5. **Forward MTM weights & categorical selection**:
     Compute candidate local stds $\sigma_{y,k} = w\, s(y_k)$ and reverse Gaussian densities $\ln q(x_e \mid y_k, \sigma_{y,k})$. Define unnormalized log-weights (divided by $\pi(x)$):
     $$\ln \tilde{w}_{\text{fwd},k} = 2\Delta\ell_k + \ln q(x_e \mid y_k, \sigma_{y,k})$$
     Sample index $J \sim \operatorname{Categorical}(\ln \tilde{w}_{\text{fwd}})$ per walker, giving selected candidate $y_J$, $\sigma_{y_J}$, and $\text{lp}_y = \text{lp}_x + 2\Delta\ell_J$.
  6. **Build candidate cache & draw $K-1$ reverse reference points**:
     Form $x^{(y)} = (x_{-e}, y_J)$, compute `cache_y = single_electron_fn.precompute_batch(params, data_y)`, and draw $K - 1$ reverse shadow points:
     $$x^*_j = \text{map\_to\_cell}(y_J + \sigma_{y_J}\varepsilon^*_j), \qquad j = 1, \dots, K - 1$$
  7. **Batched $O(N)$ incremental reverse ratio evaluation**:
     Evaluate $\Delta\ell^*_j = \ln|\Psi(x_{-e}, x^*_j)| - \ln|\Psi(x^{(y)})|$ from `cache_y` via `eval_log_ratios_grouped_batch(cache_y, w_idx, e_idx_b, x_star)`.
     Compute $\sigma_{x^*, j} = w\, s(x^*_j)$ and reverse MTM log-weights (all normalized by $\pi(x)$):
     $$\ln \tilde{w}_{\text{rev}, j} = 2\Delta\ell^*_j + 2\Delta\ell_J + \ln q(y_J \mid x^*_j, \sigma_{x^*,j}) \quad (1 \le j \le K-1), \qquad \ln \tilde{w}_{\text{rev}, K} = \ln q(y_J \mid x_e, \sigma_x)$$
  8. **Exact MTM Acceptance & Cache Carry-Forward**:
     $$\ln\alpha_{\text{MTM}} = \operatorname{logsumexp}_{k=1}^{K}(\ln \tilde{w}_{\text{fwd},k}) - \operatorname{logsumexp}_{j=1}^{K}(\ln \tilde{w}_{\text{rev},j})$$
     Accept iff $\ln u < \ln\alpha_{\text{MTM}}$ (with finiteness guards). Crucially, `_merge_batch_cache(cond, cache_y, cache_x)` selects walker slices of `cache_y` for accepted walkers and `cache_x` for rejected walkers, carrying the valid cache directly into electron $e + 1$ (**1 full precompute amortized over $2K - 1$ trial evaluations**).

---

### 3.6 Hybrid Kernel Orchestration (`samplers/__init__.py`)

When `kernel == 'hybrid'`:
1. Step counts: `(n_mala, n_sec) = (hybrid_mala_steps, hybrid_secondary_steps)`. If `smc_enabled and smc_adaptive_steps`, computes adaptive total $T_{\text{adapt}}$ from `base_tot = max(hybrid_mala_steps + hybrid_secondary_steps, 1)` and splits proportionally:
   $$n_{\text{mala}} = \operatorname{clip}\!\left(\operatorname{round}\!\left(T_{\text{adapt}} \frac{\text{hybrid\_mala\_steps}}{\text{base\_tot}}\right),\; 0,\; T_{\text{adapt}}\right), \qquad n_{\text{sec}} = T_{\text{adapt}} - n_{\text{mala}}$$
2. Runs `n_mala` sweeps of `run_unr_mala_chain` at `width` $\to$ `(data_mid, lp_mid, pmove_primary)`.
3. Runs `n_sec` sweeps of either `run_single_electron_mtm_chain` (`hybrid_secondary_kernel == 'single_electron'`) or `run_rwmh_chain` (`'multiscale_rwmh'`) starting from `(data_mid, lp_mid)` at `secondary_width` $\to$ `(new_data, lp_final, pmove_sec)`.
4. Reported acceptance rate:
   $$\text{pmove}_{\text{report}} = \frac{n_{\text{mala}}\,\text{pmove}_{\text{primary}} + n_{\text{sec}}\,\text{pmove}_{\text{sec}}}{\max(n_{\text{mala}} + n_{\text{sec}}, 1)}$$

---

### 3.7 Sequential Monte Carlo Reweighting & Systematic Resampling (`smc_reweight.py`)

Bridges parameter updates $\theta_{t-1} \to \theta_t$ with **zero extra network evaluations** by comparing the initial evaluation $\ell_b^{(t)} = \ln|\Psi_{\theta_t}(x_b)|$ against `sampler_state.log_psi_prev` ($\ell_b^{(t-1)} = \ln|\Psi_{\theta_{t-1}}(x_b)|$).

#### Moving-Node Singularity & One-Sided Upper Log-Weight Clipping (`compute_smc_weights_and_ess`)
When nodal surfaces shift by $\delta > 0$, walkers within $x_\perp \ll \delta$ of the *old* node suffer $w = |\Psi_t / \Psi_{t-1}|^2 \sim \delta^2 / x_\perp^2$ with $\mathbb{E}_{\pi_{t-1}}[w^2] = +\infty$, whereas walkers hit by the *new* node ($\Psi_t \to 0$) have true weight $w \to 0$ and diverging local energy, so they **must never be floored above zero**:
1. Validity mask: $\text{valid}_b = \operatorname{isfinite}(\ell_b^{(t)}) \land \operatorname{isfinite}(\ell_b^{(t-1)})$. Raw log-weight: $r_b = 2(\ell_b^{(t)} - \ell_b^{(t-1)})$.
2. If `log_weight_clip > 0` (default $C_w = 2.0$, $e^2 \approx 7.39\times$ median):
   - Compute local median of finite $r_b$ (averaged across devices if in `pmap`) $\to m_{\text{med}}$.
   - Apply **strictly one-sided upper cap**: $\tilde{r}_b = \min(r_b - m_{\text{med}},\, C_w)$.
   - (If `log_weight_clip <= 0`, $\tilde{r}_b = r_b$.)
3. Set $\ln w_b = \tilde{r}_b$ where $\text{valid}_b$ else $-\infty$. Subtract global max $M = \max_b \ln w_b$ to form overflow-safe unnormalized weights $u_b = \exp(\ln w_b - M)$ ($0$ if invalid).
4. Let $S_1 = \sum_{b=1}^{B_{\text{tot}}} u_b$, $S_2 = \sum_{b=1}^{B_{\text{tot}}} u_b^2$. When `has_prev_log_psi` is True and $S_1, S_2 > 0$:
   $$w_b^{\text{mean1}} = \frac{B_{\text{tot}}}{S_1}\,u_b \quad (\text{global mean } = 1.0), \qquad \frac{\text{ESS}}{B_{\text{tot}}} = \operatorname{clip}\!\left(\frac{S_1^2}{B_{\text{tot}} S_2},\; \frac{1}{B_{\text{tot}}},\; 1.0\right)$$
   *(Invariant to any global normalization shift $\ln|\Psi_t| \leftarrow \ln|\Psi_t| + C$.)*

#### Exact Systematic Resampling (`_systematic_indices_from_weights`, `maybe_smc_resample`)
Triggered uniformly across all shards when `has_prev_log_psi & (ess_ratio < smc_ess_threshold)` (default threshold $0.5$):
1. Normalize probabilities $p_k = u_k / \sum_j u_j$ for $k = 0, \dots, N-1$, form cumulative sum $\text{CDF}_k = \sum_{j=0}^{k} p_j$, and pin $\text{CDF}_{N-1} = 1.0$.
2. Draw a single shared scalar $u_0 \sim \text{Uniform}(0, 1)$ (broadcast from device 0 if `global_resample=True`) and form stratified grid points for $m = 0, \dots, N-1$:
   $$g_m = \min\!\left(\frac{m + u_0}{N},\; \operatorname{nextafter}(1.0, 0.0)\right)$$
   *(Clamping strictly below $1.0$ guarantees trailing zero-weight nodal walkers with $p_{N-1} = 0$ are **never** selected even if $u_0 = \operatorname{nextafter}(1, 0)$.)*
3. Ancestor indices: $I_m = \operatorname{clip}(\operatorname{searchsorted}_{\text{right}}(\text{CDF}, g_m),\, 0,\, N-1)$, applied simultaneously to `(data, log_psi_curr, force_curr)`.

#### Zero-Step Radon-Nikodym Invariant & Optimizer Weights
- At the end of `sampler_step`:
  $$\text{keep\_prev} = (\text{steps\_taken} == 0) \land (\neg\text{resampled}) \land \text{has\_prev\_log\_psi}$$
  If `keep_prev` is True, `log_psi_prev` is **not** overwritten, so multi-step $0$-rejuvenation SMC accumulates exact Radon-Nikodym weights $|\Psi_{\theta_t}(x) / \Psi_{\theta_{t_0}}(x)|^2$ back to the last rejuvenated/resampled distribution $\pi_{\theta_{t_0}}$.
- If `smc_pass_weights_to_optimizer == True`: returns `ones(B_dev)` if `resampled or steps_taken > 0`, else `weights_mean1` (consumed by `SpringOptimizer`; rejected by `train.py` for non-SPRING optimizers to prevent silent unweighted bias).

#### Log-KL Adaptive Step Scheduler (`compute_adaptive_steps`)
When `adaptive_steps == True` (with bounds $s_{\min} \le s_{\max}$, thresholds $\tau_{\text{lo}} = \text{ess\_threshold}$, $\tau_{\text{hi}} = \text{high\_ess\_threshold}$):
- Under Fubini-Study trust regions, $-\ln(\text{ESS}/B) \approx 4 d_{\text{FS}}^2$ spans orders of magnitude ($10^{-2} \to 10^{-4}$). Define Sterbenz-accurate $\text{KL} = -\operatorname{log1p}(\operatorname{clip}(\text{ESS}/B, 10^{-12}, 1) - 1)$, $\text{KL}_{\text{hi}} = -\ln \tau_{\text{lo}}$, $\text{KL}_{\text{lo}} = -\ln \tau_{\text{hi}}$:
  $$f = \operatorname{clip}\!\left(\frac{\ln \text{KL}_{\text{hi}} - \ln\max(\text{KL}, \text{KL}_{\text{lo}})}{\max(\ln \text{KL}_{\text{hi}} - \ln \text{KL}_{\text{lo}}, 10^{-6})},\; 0,\; 1\right), \qquad n_{\text{steps}} = \begin{cases} s_{\max}, & \text{if resampled} \\ \operatorname{round}(s_{\max} - f\cdot(s_{\max} - s_{\min})), & \text{otherwise} \end{cases}$$

---

### 3.8 Online Mixing Diagnostics & Sokal Autocorrelation (`diagnostics.py`)

1. **Core vs Valence Classification (`compute_core_mask`)**:
   - Let $Z_{\text{safe}, a} = \max(Z_a, 1.0)$. If any nucleus has $Z_a \ge Z_{\text{heavy}}$ (default $3.0$), electron $i$ is **core** iff $\exists a$ with $Z_a \ge 3.0$ and $\sqrt{r_{ia}^2 + 10^{-12}} < 2.0 / Z_{\text{safe}, a}$. If all nuclei have $Z_a < 3.0$ (e.g., H, He), cutoff is $1.0 / Z_{\text{safe}, a}$.
2. **Mean Squared Jump Distance (`compute_msjd`)**:
   - Per-electron squared jump $J_{bi} = \|\text{mic}(r^{\text{after}}_{bi} - r^{\text{before}}_{bi})\|_2^2$ (evaluated from post-SMC pre-MCMC positions to post-MCMC positions).
   - `msjd`: global mean of $J_{bi}$ over $(B_{\text{tot}}, N_e)$; `msjd_core`: global mean over core-masked electrons ($0$ if none); `msjd_valence`: global mean over non-core electrons ($0$ if none).
3. **Online Lag-1 Autocorrelation (`compute_lag1_autocorr`)**:
   - Global Pearson correlation across walkers between $X_b = \ln|\Psi(x_b^{\text{post-SMC}})|$ and $Y_b = \ln|\Psi(x_b^{\text{final}})|$ (masking non-finite pairs, clamped to $[-1, 1]$).
4. **Canonical 9-Key `diagnostics_dict`**:
   `{'pmove', 'width', 'msjd', 'msjd_core', 'msjd_valence', 'lag1_autocorr', 'ess_ratio', 'smc_resampled', 'steps_taken'}` (all scalar `float32`).
5. **Offline Sokal Integrated Autocorrelation Time (`integrated_autocorrelation_time`)**:
   - Given series of shape $(T,)$ or $(T, B)$: centers by global mean, computes unbiased autocovariance $\hat{C}(\tau) = \frac{1}{B}\sum_{b=1}^{B} \frac{1}{T - \tau}\sum_{t=0}^{T-\tau-1} \tilde{X}_{t,b}\tilde{X}_{t+\tau,b}$ via zero-padded real FFT of length $2^{\lceil \log_2(2T-1)\rceil}$, normalizes $\hat{\rho}(\tau) = \hat{C}(\tau)/\hat{C}(0)$, and accumulates $\tau_{\text{int}} = 1 + 2\sum_{\tau=1}^{M} \hat{\rho}(\tau)$ stopping at the first lag $\tau$ where $\tau \ge c_{\text{window}}\,\tau_{\text{int}}$ ($c_{\text{window}} = 5.0$), returning $\max(\tau_{\text{int}}, 1.0)$.

---

## 4. VMC Loss Functions & Custom-JVP Gradients (`loss.py`)

All loss factories return a `LossFn` with signature `(params, key, data) -> (loss_scalar_real, AuxiliaryLossData)`.

### 4.1 Outlier Clipping (`clip_local_values`)
Given local values $v \in \mathbb{R}^{B \times \dots}$, global mean $\bar{v}$, `clip_scale` ($\alpha > 0$), `clip_from_median`, `center_at_clipped_value`, and `complex_output`:
1. **Window Center $c$**:
   - If `clip_from_median == True`: gathers `local_values.real` across all devices and sets $c = \operatorname{median}(\text{all\_local\_values})$ along walker axis (note: for complex outputs, `loss.py` line 125 takes `.real` when `clip_from_median=True`, whereas `clip_from_median=False` uses complex `mean_local_values`).
   - Else: $c = \bar{v}$.
2. **Total-Variation Window Clipping**:
   $$\operatorname{TV}(x, c) = \operatorname{pmean}\!\left(\frac{1}{B}\sum_{b=1}^{B} |x_b - c|\right), \qquad x^{\text{clip}}_b = \operatorname{clip}\!\left(x_b,\; c - \alpha\operatorname{TV}(x, c),\; c + \alpha\operatorname{TV}(x, c)\right)$$
   *(For `complex_output == True`, clips $\operatorname{Re}(v)$ and $\operatorname{Im}(v)$ independently and recombines $v^{\text{clip}} = v_{\text{re}}^{\text{clip}} + i\,v_{\text{im}}^{\text{clip}}$.)*
3. **Gradient Deviation Centering**:
   - `diff_center` $= \operatorname{pmean}(\operatorname{mean}(v^{\text{clip}}))$ if `center_at_clipped_value == True` else $\bar{v}$.
   - `diff` $= v^{\text{clip}} - \text{diff\_center}$ (guarantees $\sum_b \text{diff}_b = 0$ when `center_at_clipped_value == True`).
   - Returns `(diff_center, diff)`.

### 4.2 Standard & Ensemble Determinant-of-Ansätze Energy Loss (`make_loss`)

Used for **both**:
- **Ground-state VMC (`states == 0`, `objective == 'vmc'`)**: $x_b \in \mathbb{R}^{N_e d}$, `network` evaluates $\ln|\Psi_\theta(x_b)|$ (or $\ln\Psi_\theta(x_b)$ if complex), `local_energy` returns scalar $E_L(x_b)$ and `e_l_mat = None`.
- **Excited-State Ensemble / Determinant-of-Ansätze VMC (`states = K > 0`, `objective == 'vmc'`, Pfau et al. 2024)**:
  - Each walker holds $K$ electron configurations $X_b = (x_b^{(1)}, \dots, x_b^{(K)}) \in \mathbb{R}^{K N_e d}$.
  - `networks.make_total_ansatz` forms the $K \times K$ state matrix $\mathbf{\Psi}_{ij}(X_b) = \psi_j(x_b^{(i)})$ and evaluates the meta-Slater determinant $\Psi_{\text{ens}}(X_b) = \det_{1\le i,j \le K}[\psi_j(x_b^{(i)})]$ (invariantly representing the $K$-state subspace without explicit orthogonality hyperparameters).
  - `local_energy` returns the $K \times K$ local energy matrix $(E_L^{\text{mat}})_{ij} = \sum_{k=1}^{K} (\mathbf{\Psi}^{-1})_{ik} (\hat{H}\psi_j)(x_b^{(k)})$ and scalar trace $E_L(X_b) = \operatorname{tr}(E_L^{\text{mat}})$, which `make_loss` minimizes identically to ground-state VMC!

#### Forward Pass (`total_energy`)
$$\bar{E} = \operatorname{pmean}\!\left(\frac{1}{B}\sum_{b=1}^{B} E_L(x_b)\right), \qquad \sigma_E^2 = \operatorname{pmean}\!\left(\frac{1}{B}\sum_{b=1}^{B} |E_L(x_b) - \bar{E}|^2\right)$$
Returns `loss = Re(E_bar)` and `AuxiliaryLossData(energy=E_bar, variance=Re(sigma_E^2), local_energy=e_l, clipped_energy=E_bar, local_energy_mat=e_l_mat)`.

#### Custom JVP (`total_energy_jvp`)
Let $(\bar{E}^{\text{clip}}, \Delta_b)$ be `(aux.energy, e_l - aux.energy)` if `clip_local_energy <= 0`, else `clip_local_values(e_l, aux.energy, ...)`. Let $(\psi_b, \dot{\psi}_b)$ be the primal and JVP tangent of `batch_network` along $(\dot{\theta}, \dot{X})$:
- **Real Wavefunction (`complex_output == False`, $\psi_b = \ln|\Psi_\theta(x_b)| \in \mathbb{R}$)**:
  1. Registers KFAC predictive distribution `register_normal_predictive_distribution(psi_primal[:, None])`.
  2. Outputs tangent:
     $$\dot{\mathcal{L}}_{\text{JVP}} = \frac{1}{B_{\text{dev}}}\sum_{b=1}^{B_{\text{dev}}} \Delta_b\, \dot{\psi}_b$$
- **Complex Wavefunction (`complex_output == True`, $\psi_b = \ln|\Psi_\theta(x_b)| + i\varphi_\theta(x_b) \in \mathbb{C}$, real parameters $\theta$)**:
  Let $\tilde{E}_{L,b} = \Delta_b + \bar{E}^{\text{clip}} \in \mathbb{C}$. Registers `psi_primal.real[:, None]` with KFAC and outputs:
  $$\begin{aligned}
  \dot{\mathcal{L}}_{\text{JVP}} &= \frac{1}{B_{\text{dev}}}\operatorname{Re}\!\left[\sum_{b=1}^{B_{\text{dev}}} \left(\tilde{E}_{L,b}\,\dot{\psi}_b^* + \tilde{E}_{L,b}^*\,\dot{\psi}_b\right) - 2\sum_{b=1}^{B_{\text{dev}}} \bar{E}^{\text{clip}}\operatorname{Re}(\dot{\psi}_b)\right] \\
  &= \frac{2}{B_{\text{dev}}}\sum_{b=1}^{B_{\text{dev}}} \left[\operatorname{Re}(\Delta_b)\operatorname{Re}(\dot{\psi}_b) + \operatorname{Im}(\tilde{E}_{L,b})\operatorname{Im}(\dot{\psi}_b)\right] \quad (\text{when }\bar{E}^{\text{clip}} \in \mathbb{R}; \text{ note exact complex }\bar{E}^{\text{clip}}\text{ shifts }\operatorname{Re}(\bar{E}^{\text{clip}}\dot{\psi}_b)\text{ via `term2`})
  \end{aligned}$$
  *Implementation note for exact bit-for-bit parity with `loss.py` lines 291–299*: compute `term1 = vdot_conj(clipped_el, psi_tangent)` as `dot(clipped_el, conj(psi_tangent)) + dot(conj(clipped_el), psi_tangent)` and `term2 = sum(clipped_energy * psi_tangent.real)`, then `((term1 - 2 * term2).real) / B_dev`. Note that when `clipped_energy` has a nonzero imaginary part, `term2` is complex and `(term1 - 2 * term2).real` equals $\frac{2}{B_{\text{dev}}}\sum_b [\operatorname{Re}(\tilde{E}_{L,b} - \bar{E}^{\text{clip}})\operatorname{Re}(\dot{\psi}_b) + \operatorname{Im}(\tilde{E}_{L,b})\operatorname{Im}(\dot{\psi}_b)]$.

### 4.3 Optimizer Interface Conventions: Factor of $1/2$, KFAC, and SPRING/minSR

> **CRITICAL GRADIENT CONVENTION**:
> The true physical energy gradient is:
> $$\nabla_\theta \langle \hat{H} \rangle = 2\,\mathbb{E}_{x \sim |\Psi_\theta|^2}\!\left[(E_L(x) - \bar{E})\,\nabla_\theta \ln|\Psi_\theta(x)|\right]$$
> However, for real wavefunctions, `loss.py`'s `total_energy_jvp` omits the factor of $2$, so reverse-mode differentiation (`jax.value_and_grad(evaluate_loss)`) returns the **covariance gradient**:
> $$g_{\text{loss}}(\theta) = \frac{1}{B_{\text{dev}}}\sum_{b=1}^{B_{\text{dev}}} \Delta_b\,\nabla_\theta \ln|\Psi_\theta(x_b)| = \frac{1}{2}\nabla_\theta \langle \hat{H} \rangle$$
> *(Note: in multi-device runs, `Adam` explicitly applies `pmean(g_loss)` across devices.)*

How each optimizer consumes this convention (must be preserved in C++!):
1. **Adam**: Steps directly along $-g_{\text{loss}}$ (scale-invariant up to adaptive moment epsilon).
2. **KFAC (`kfac_jax`)**: Registering $\psi_b = \ln|\Psi_\theta(x_b)| \sim \mathcal{N}(\psi_b, 1)$ defines the uncentered empirical Fisher matrix $F_{\text{KFAC}} = \mathbb{E}[\nabla_\theta \ln|\Psi|\,\nabla_\theta \ln|\Psi|^\top]$, which is $\frac{1}{4}$ of the classical probability score Fisher $\mathbb{E}[\nabla_\theta \ln|\Psi|^2\,\nabla_\theta \ln|\Psi|^2{}^\top]$ and equals the uncentered Quantum Geometric Tensor (Fubini-Study metric $S$). Thus $F_{\text{KFAC}}^{-1} g_{\text{loss}} = \frac{1}{2} S^{-1} \nabla_\theta \langle \hat{H} \rangle$, matching FermiNet's standard `lr = 0.05` schedule.
3. **SPRING / P-SPRING / K-SPRING / EK-SPRING (`optimizers/spring.py`)**:
   Does **not** call `jax.grad(total_energy)`; instead it computes `local_energy` directly and extracts per-walker centered score rows $\bar{O}_b = \sqrt{p_b}(O_b - \sum_{b'} p_{b'} O_{b'})$ where $O_b = \nabla_\theta \ln|\Psi_\theta(x_b)|$ and centered clipped energy residuals $\bar{\varepsilon}_b = \sqrt{p_b}(E_{L,b}^{\text{clip}} - \bar{E}^{\text{clip}})$, solving the $B \times B$ Gram system $(\bar{O} D_t^{-1}\bar{O}^\top + \lambda_t I)c = \bar{\varepsilon} - \mu_t \bar{O}\phi_{t-1}$ (with rank-1 mean-score gauge lock $\mu_O = \sum_b p_b O_b$). Here $\bar{O}^\top \bar{\varepsilon} = g_{\text{cov}} = \frac{1}{2}\nabla_\theta\langle\hat{H}\rangle$, so `step_scale = 1.0` matches KFAC's natural-gradient convention $-\eta S^{-1} g_{\text{cov}}$.

---

### 4.4 Wasserstein QMC Score-Matching Loss (`make_wqmc_loss`)

Replaces (or blends via `vmc_weight`) the non-local VMC variance gradient with local spatial score matching against $\nabla_R E_L(R)$:
1. **Forward Pass**: Evaluates $E_L(R_b)$ AND spatial gradient $g_{E,b} = \tanh\!\left(\operatorname{stop\_gradient}(\nabla_{R_b} E_L(R_b))\right) \in \mathbb{R}^D$, stored in `aux.grad_local_energy`.
2. **Custom JVP**:
   - Computes spatial score $s_b(\theta) = \nabla_{R_b} \ln|\Psi_\theta(R_b)| \in \mathbb{R}^D$ and its parameter JVP tangent $\dot{s}_b = \partial_\theta (\nabla_{R_b}\ln|\Psi_\theta(R_b)|)\cdot \dot{\theta} \in \mathbb{R}^D$ (second-order mixed derivative $\nabla_\theta \nabla_R \ln|\Psi|$).
   - **Outlier Score Masking**: Let $\nu_b = \|s_b\|_2$, $m_\nu = \operatorname{median}(\text{all\_gather}(\nu))$, $d_\nu = \operatorname{mean}(|\nu - m_\nu|)$, and boolean mask $M_b = \mathbb{I}[\nu_b < m_\nu + 5 d_\nu]$.
   - Masked & rescaled per-walker tangent:
     $$\dot{q}_b = \frac{B_{\text{dev}}}{\sum_{b'=1}^{B_{\text{dev}}} M_{b'}} M_b \sum_{\alpha=1}^{D} g_{E,b\alpha}\,\dot{s}_{b\alpha} + \mathbb{I}[\text{vmc\_weight} > 10^{-9}]\cdot \text{vmc\_weight}\cdot \Delta_b\,\dot{\psi}_b$$
   - Output tangent: $\dot{\mathcal{L}}_{\text{WQMC}} = \frac{1}{B_{\text{dev}}}\sum_{b=1}^{B_{\text{dev}}} \dot{q}_b$.

---

### 4.5 Orthogonal-Penalty Excited-State Loss (`make_energy_overlap_loss`)

Used when `states = K > 0` and `objective == 'vmc_overlap'` (real wavefunctions only; raises `NotImplementedError` if `complex_output == True`).

- **Sampling & Inputs**:
  - Walkers $X_b = (x_b^{(0)}, \dots, x_b^{(K-1)})$ are sampled from $\prod_{i=0}^{K-1} |\psi_i(x^{(i)})|^2$ via `make_state_trace`.
  - `batch_local_energy` (`state_specific=True`) returns $E_L \in \mathbb{R}^{B \times K}$ where $E_{L,b,i} = (\hat{H}\psi_i)(x_b^{(i)})/\psi_i(x_b^{(i)})$.
  - `batch_network` (`make_state_matrix`) returns `(sign_psi, log_psi)` of shape $(B, K, K)$ where entry $(b, i, j)$ is $\psi_j(x_b^{(i)})$ (**row $i$ = configuration $x_b^{(i)} \sim |\psi_i|^2$, column $j$ = state $\psi_j$**).
  - State weights $w = (w_0, \dots, w_{K-1})$ (default in `train.py`: $w_i \propto \frac{1}{1+i}$, normalized so $\sum_i w_i = 1$) and penalty strength $\lambda_{\text{ov}} = \text{overlap\_penalty}$.
- **Forward Pass (`total_energy_and_overlap`)**:
  $$\begin{aligned}
  \bar{E}_i &= \operatorname{pmean}\!\left(\frac{1}{B}\sum_{b=1}^{B} E_{L,b,i}\right), \qquad E_w = \sum_{i=0}^{K-1} w_i \bar{E}_i \\
  s^{\text{loc}}_{b,i,j} &= \operatorname{sign}(\psi_j(x_b^{(i)}))\operatorname{sign}(\psi_i(x_b^{(i)}))\exp\!\left(\ln|\psi_j(x_b^{(i)})| - \ln|\psi_i(x_b^{(i)})|\right), \qquad S_{ij} = \operatorname{pmean}\!\left(\frac{1}{B}\sum_{b=1}^{B} s^{\text{loc}}_{b,i,j}\right) \\
  \mathcal{L} &= E_w + \lambda_{\text{ov}} \sum_{0 \le i < j < K} S_{ij} S_{ji}
  \end{aligned}$$
- **Custom JVP (`total_energy_and_overlap_jvp`)**:
  1. Energy deviations $\Delta^E \in \mathbb{R}^{B \times K}$ via `clip_local_values` (if `clip_local_energy > 0`) or $E_L - \bar{E}$.
  2. Overlap deviations (`loss.py` lines 626–639, exact behavior):
     - If `clip_local_energy > 0`: `clipped_overlap, raw_ov_diff = clip_local_values(s_ij_local, S, ...)` where `clipped_overlap` has shape $(K, K)$ ($\bar{S}^{\text{clip}}_{ij}$) and `raw_ov_diff` has shape $(B, K, K)$ ($\Delta^S_{b,i,j}$).
     - If `clip_local_energy == 0`: `clipped_overlap = s_ij_local` of shape $(B, K, K)$ and `raw_ov_diff = s_ij_local - S`.
     - Upper-triangular asymmetric contraction (summing over $i < j$, `axis=1`, so state $j$ is penalized against lower states $i < j$ while lower states $i$ are unaffected by $j > i$):
       $$D^{\text{ov}}_{b, j} = 2 \sum_{i=0}^{j-1} (\text{clipped\_overlap})_{(b), i, j}\, \Delta^S_{b, j, i}$$
  3. Diagonal JVP contraction & KFAC registration:
     Let $\dot{\ell}_{b, j} = \dot{\psi}^{\text{log}}_{b, j, j} = \delta\ln|\psi_j(x_b^{(j)})|$. Registers `diag(log_primal)` of shape $(B, K)$ with KFAC and returns:
     $$\dot{\mathcal{L}}_{\text{JVP}} = \frac{1}{B_{\text{dev}}}\sum_{b=1}^{B_{\text{dev}}}\sum_{j=0}^{K-1} \dot{\ell}_{b,j}\left(w_j \Delta^E_{b,j} + \lambda_{\text{ov}} D^{\text{ov}}_{b,j}\right)$$

### 4.6 Spin ($S^2$) and Symmetry Operator Penalties
In `train.py` and `basis_anchored_vmc.py`:
- **Spin Penalty (`spin_energy` $= c_S > 0$)**: Replaces $E_L(x) \leftarrow E_L(x) + c_S S^2_{\text{loc}}(x)$ (or $E_L + c_S \operatorname{tr}(S^2_{\text{mat}})$ and $E_L^{\text{mat}} + c_S S^2_{\text{mat}}$ when `states > 0`), leveraging the Hermiticity of $\hat{S}^2$ so the standard VMC custom JVP differentiates $\langle \hat{H} + c_S \hat{S}^2 \rangle$ unbiasedly!
- **Symmetry Penalty (`symm_weight` $= w_{\text{sym}} > 0$)**: Adds $w_{\text{sym}}\,\text{pen}_{\text{loc}}(x)$ (or $w_{\text{sym}}\operatorname{tr}(\text{pen}_{\text{mat}})$) to $E_L(x)$ identically.

---

## 5. Hartree-Fock Pretraining (`pretrain.py`)

Initializes network orbitals to match restricted/unrestricted PySCF Hartree-Fock (or CISD-ordered/random single-and-double excited determinants when `states > 0`).

### 5.1 PySCF Reference Setup (`get_hf`, `eval_orbitals`)
1. **`get_hf`**:
   - Resolves `gen_ecp` pretrain basis upgrades (`sto-3g`/`sto-6g`/`cc-pvdz` $\to$ `GEN_ECP_PRETRAIN_BASIS`) and sets Gaussian nuclear charge model $\alpha_0^2$ (`mol.set_nuc_mod_`) when `erf_alpha` is present.
   - Runs RHF (`restricted=True`) or UHF (`restricted=False`) via `scf.Scf`, plus `excitations = max(states - 1, 0)` with `excitation_type in ('ordered', 'random')`.
2. **`eval_orbitals(scf_approx, pos, nspins)`**:
   - Evaluates MO matrices `(batch, nelec, nbasis)` for $\alpha$ and $\beta$ channels and slices occupied blocks:
     $$T_\alpha = \text{MO}_\alpha[\dots, :n_\alpha, :n_\alpha] \in \mathbb{R}^{\dots \times n_\alpha \times n_\alpha}, \qquad T_\beta = \text{MO}_\beta[\dots, n_\alpha:, :n_\beta] \in \mathbb{R}^{\dots \times n_\beta \times n_\beta}$$

### 5.2 Pretraining Loss & Step (`make_pretrain_step`, `pretrain_hartree_fock`)
1. **Sampling Distribution (`scf_fraction` $= \alpha_{\text{scf}} \in [0, 1]$)**:
   $$\ln|\Psi_{\text{mix}}(x)| = (1 - \alpha_{\text{scf}})\ln|\Psi_{\text{NN}}(x)| + \alpha_{\text{scf}}\ln|\Psi_{\text{SCF}}(x)|$$
   - For `states == 0`: $\ln|\Psi_{\text{SCF}}(x)| = \text{scf.eval\_slater}(x, \text{electrons})[1]$.
   - For `states = K > 0`: evaluates $(s_{ij}, \ell_{ij})$ across $(K \text{ configs} \times K \text{ states})$, shifts by $M = \max_{i,j}\ell_{ij}$, forms $D_{ij} = s_{ij}\exp(\ell_{ij} - M)$, and returns $\ln|\det D| + K M$.
2. **Orbital Matching MSE Loss (`loss_fn`)**:
   Let network orbitals be $O = [\Phi^{\text{NN}}_\alpha, \Phi^{\text{NN}}_\beta]$ (`full_det=False`, shapes `(B, n_det, n_s, n_s)`) or $O = [\Phi^{\text{NN}}_{\text{full}}]$ (`full_det=True`, shape `(B, n_det, N_e, N_e)`):
   - **`full_det == False`**:
     $$\mathcal{L}_{\text{pre}}(\theta) = \operatorname{pmean}\!\left(\operatorname{mean}_{b,k,i,j}\big|T_{\alpha,b,i,j} - \Phi^{\text{NN}}_{\alpha,b,k,i,j}\big|^2 + \operatorname{mean}_{b,k,i,j}\big|T_{\beta,b,i,j} - \Phi^{\text{NN}}_{\beta,b,k,i,j}\big|^2\right)$$
   - **`full_det == True`**: Forms block-diagonal target $T_{\text{full}} = \operatorname{blkdiag}(T_\alpha, T_\beta) \in \mathbb{R}^{\dots \times N_e \times N_e}$ and computes:
     $$\mathcal{L}_{\text{pre}}(\theta) = \operatorname{pmean}\!\left(\operatorname{mean}_{b,k,i,j}\big|T_{\text{full},b,i,j} - \Phi^{\text{NN}}_{\text{full},b,k,i,j}\big|^2\right)$$
   - **`states = K > 0`**: Reshapes `pos` to `(B, K, N_e*d)`, evaluates `net_orbitals` across all $K$ configurations and reshapes/transposes `(0, 3, 1, 2, 4, 5)` to `(B, n_det, K_config, K_state, n_elec, n_orb)` against `scf_orbitals` of shape `(B, K_config, K_state, n_elec, n_orb)`.
3. **Optimization Loop (`pretrain_hartree_fock`)**:
   - Optimizer: `Adam(lr = 3e-4)`.
   - Per iteration $t = 0, \dots, \text{iterations}-1$ (note order: **parameter update first, then 1 MCMC step at fixed `width = 0.02`**):
     1. Compute `(loss_val, grads) = value_and_grad(loss_fn)(params, data, scf_approx)`, `grads = pmean(grads)`.
     2. Apply Adam update to `params`.
     3. Advance `data, pmove = mcmc_step({'ferminet': params, 'scf': scf_approx}, data, subkey, width=0.02)` (`steps=1`, isotropic all-electron RWMH).

---

## 6. Gaussian-Basis Multi-Determinant Reference Wavefunctions (`basis_anchor.py`)

Evaluates analytically $L^2(\mathbb{R}^{3N_e})$-normalized multi-determinant quantum-chemistry states (RHF/ROHF, CIS, CASCI, SA-CASSCF, FCI, MRCI) in pure floating-point linear algebra (`float64` recommended for $<10^{-10}$ AO accuracy):
$$\Phi(R) = \frac{1}{\sqrt{n_\alpha!\,n_\beta!}} \sum_{d=1}^{N_{\text{det}}} c_d \det\!\left[\phi^{(\alpha)}_{I_{\alpha,d,b}}(r_a)\right]_{a,b=1}^{n_\alpha} \det\!\left[\phi^{(\beta)}_{I_{\beta,d,b}}(r_{n_\alpha + a})\right]_{a,b=1}^{n_\beta}, \qquad \sum_{d=1}^{N_{\text{det}}} c_d^2 = 1$$

### 6.1 Exact Fock-Space Bitstring & Phase Mapping
- **PySCF `cistring` Decoding (`bitstring_to_sorted_orbitals`)**: Inactive core orbitals $\{0, \dots, n_{\text{core}}-1\}$ are doubly occupied; bit $p \in \{0, \dots, n_{\text{cas}}-1\}$ (`(s >> p) & 1 == 1`) occupies spatial orbital $n_{\text{core}} + p$ in strictly ascending order.
- **Zero Cross-Spin Sign Factor**: Because PySCF orders creation operators as $(\prod_{a=1}^{n_\alpha} a^\dagger_{i_a,\alpha})(\prod_{b=1}^{n_\beta} a^\dagger_{j_b,\beta})|0\rangle$ with ascending $i_1 < \dots < i_{n_\alpha}$ and $j_1 < \dots < j_{n_\beta}$, spin-assigned first quantization on $(r_1, \dots, r_{n_\alpha}, r_{n_\alpha+1}, \dots, r_{N_e})$ has **identical** 1- and 2-body matrix elements with **no** configuration-dependent cross-spin sign!
- **Unsorted Determinant Canonicalization (`canonicalize_determinants`)**: Sorts each occupation tuple into ascending order, multiplies $c_d$ by permutation parities $\operatorname{sgn}(\pi_\alpha)\operatorname{sgn}(\pi_\beta)$ (counted via inversion pairs), merges duplicate `(sorted_alpha, sorted_beta)` keys, drops $|c_d| \le \text{tol}$, and normalizes $\|c\|_2 = 1$ (if `normalize_ci=True`).
- **Analytical Normalization Constant**:
  $$\ln \mathcal{N}_{\text{comb}} = -\frac{1}{2}\big(\ln\Gamma(n_\alpha + 1) + \ln\Gamma(n_\beta + 1)\big)$$

### 6.2 Closed-Form Cartesian $\to$ Real Solid Harmonics (`real_solid_harmonic_cart_coeffs`)
- **Cartesian Monomial Order (`cartesian_monomial_powers(l)`)**: Descending lexicographic $(i_x, i_y, l - i_x - i_y)$ for $i_x = l \dots 0$, $i_y = (l - i_x) \dots 0$ (total $(l+1)(l+2)/2$ monomials).
- **PySCF Spherical $m$-Order**:
  - $l = 0$: $[0]$
  - $l = 1$: $[+1, -1, 0]$ corresponding to $(p_x, p_y, p_z)$
  - $l \ge 2$: $[-l, -l+1, \dots, 0, \dots, +l]$
- **Exact Transformation Matrix $C^{(l)} \in \mathbb{R}^{\frac{(l+1)(l+2)}{2} \times (2l+1)}$**:
  For each column $m$ with $|m| = \tilde{m}$:
  $$\text{pref}(l, m) = \frac{\sqrt{\frac{2l+1}{4\pi}\frac{(l-\tilde{m})!}{(l+\tilde{m})!}} \cdot (\sqrt{2})^{\mathbb{I}[m \neq 0]}}{2^l\, l!}$$
  Sum over $k = 0, \dots, \lfloor(l-\tilde{m})/2\rfloor$, $(a, b, c)$ with $a+b+c=k$, and $p \in \{0,\dots,\tilde{m}\}$ (restricted to $p$ even if $m > 0$, $p$ odd if $m < 0$, $p = 0$ if $m = 0$):
  $$\begin{aligned}
  C_{\text{leg}}(l, \tilde{m}, k) &= (-1)^k \binom{l}{k} \frac{(2l - 2k)!}{(l - \tilde{m} - 2k)!}, \qquad M_{r^2}(k; a,b,c) = \frac{k!}{a!\,b!\,c!} \\
  s_{xy}(m, p) &= \begin{cases} (-1)^{p/2}, & m \ge 0 \\ (-1)^{(p-1)/2}, & m < 0 \end{cases}, \qquad C_{xy}(m, p) = \binom{\tilde{m}}{p} s_{xy}(m, p)
  \end{aligned}$$
  accumulating $\text{pref} \cdot C_{\text{leg}} \cdot M_{r^2} \cdot C_{xy}$ into row $(i_x, i_y, i_z) = (2a + \tilde{m} - p,\; 2b + p,\; 2c + l - 2k - \tilde{m})$.
- *Cartesian basis note*: When `mol.cart == True` and $l \le 1$, PySCF's `_libcint_ctr_coeff` omits the angular normalization $\sqrt{(2l+1)/(4\pi)}$, so `build_ao_params` multiplies `ctr` by $\sqrt{(2l+1)/(4\pi)}$ for $l \in \{0, 1\}$.

### 6.3 Deduplicated Pure-Algebraic GTO & Multi-Determinant Evaluation (`eval_ao_jax`, `phi_fn`)
1. **Unique Primitive Deduplication (`build_ao_params`)**:
   - Merges identical `(atom_id, round(alpha, 15 sig figs))` primitives across general contractions (e.g., cc-pVTZ/cc-pVQZ/ANO) into $N_{\text{uprim}}$ unique primitives, storing contraction matrix $W_{\text{rad}} \in \mathbb{R}^{N_{\text{uprim}} \times N_{\text{cshell}}}$ and pre-multiplying `cart2ao` with `mo_coeff[:, used_orbs]` into `cart_to_mo_alpha` $(N_{\text{ao,cart}} \times N_{\text{used},\alpha})$ and `cart_to_mo_beta` $(N_{\text{ao,cart}} \times N_{\text{used},\beta})$.
2. **$C^\infty$-Smooth Cartesian AO Evaluation (`_eval_ao_raw_cart`)**:
   - Computes $\Delta r_{ia} = r_i - R_a$ and $r_{ia}^2 = \sum_\alpha \Delta r_{ia\alpha}^2$ (**no `sqrt`**, so 2nd derivatives / Laplacians are $C^\infty$ smooth at nuclei!).
   - Primitive exponentials $p_{iu} = \exp(-r_{i,\text{atom}(u)}^2 \alpha_u)$, radial shells $R_{\text{sh}} = p W_{\text{rad}}$.
   - Integer power table $[1, \Delta r, \dots, (\Delta r)^{l_{\max}}]$ built by pure multiplication, forming $\chi^{\text{cart}}_{ic} = R_{\text{sh}, i, \text{cshell}(c)} \cdot \Delta x^{i_x} \Delta y^{i_y} \Delta z^{i_z}$.
3. **Unique $\alpha/\beta$ Slater Deduplication & Signed Log-Sum-Exp (`phi_fn`)**:
   - Projects $\text{MO}_\alpha = \chi^{\text{cart}}_{:n_\alpha} C^{\text{cart}\to\text{MO}}_\alpha$ and $\text{MO}_\beta = \chi^{\text{cart}}_{n_\alpha:} C^{\text{cart}\to\text{MO}}_\beta$.
   - Evaluates `slogdet` only on the $N_{u\alpha} \le N_{\text{det}}$ unique $\alpha$-determinants and $N_{u\beta} \le N_{\text{det}}$ unique $\beta$-determinants!
   - Gathers per-determinant signs $s_d = \operatorname{sgn}(c_d) s^{(\alpha)}_{u_\alpha(d)} s^{(\beta)}_{u_\beta(d)}$ and log-magnitudes $\ell_d = \ln|c_d| + \ell^{(\alpha)}_{u_\alpha(d)} + \ell^{(\beta)}_{u_\beta(d)}$.
   - Shift by constant $M = \operatorname{stop\_gradient}(\max_d \ell_d)$, compute $S = \sum_d s_d \exp(\ell_d - M)$, and return:
     $$\operatorname{sign}(\Phi(R)) = \operatorname{sgn}(S), \qquad \ln|\Phi(R)| = M + \ln|S| + \ln\mathcal{N}_{\text{comb}}$$

---

## 7. Log-Domain Overlap, Multiplier & Guiding Estimators (`overlap_estimators.py`)

### 7.1 Pure Log-Domain Statistics & Blocking Error Bars
- **`signed_logmeanexp(signs, log_abs)`**:
  With $M = \operatorname{stop\_gradient}(\max_m \ell_m)$ ($0$ if non-finite) and $\bar{u} = \frac{1}{N}\sum_{m=1}^{N} \mathbb{I}[s_m \neq 0 \land \operatorname{isfinite}(\ell_m)]\,s_m \exp(\ell_m - M)$:
  $$\hat{s} = \operatorname{sgn}(\bar{u}), \qquad \hat{\ell} = M + \ln|\bar{u}|$$
- **Dyadic Flyvbjerg-Petersen Blocking (`blocking_estimate_log_domain`)**:
  For block sizes $L_{\text{blk}} = 1, 2, 4, \dots$ while $N_{\text{blk}} = \lfloor N / L_{\text{blk}} \rfloor \ge \text{min\_blocks}$ (default $16$):
  1. Partition first $N_{\text{blk}} L_{\text{blk}}$ samples into $N_{\text{blk}}$ blocks; compute block log-means $(b_{s,k}, b_{\ell,k})$ via `signed_logmeanexp`.
  2. Shift by $S = \max_k b_{\ell,k}$, set $u_k = b_{s,k}\exp(b_{\ell,k} - S)$, $\bar{u} = \frac{1}{N_{\text{blk}}}\sum_k u_k$, and log standard error:
     $$\ln\text{SE}(N_{\text{blk}}) = S + \frac{1}{2}\ln\!\left(\frac{\sum_{k=1}^{N_{\text{blk}}} (u_k - \bar{u})^2}{N_{\text{blk}}(N_{\text{blk}} - 1)}\right)$$
  3. Select the plateau maximum $\max_{L_{\text{blk}}} \ln\text{SE}(N_{\text{blk}})$.
- **Goodman Unbiased Product SE (`_product_of_independent_estimates`)**:
  For independent estimates $\hat{A} = (s_A, \ell_A, \ell_{\text{SE},A})$ and $\hat{B} = (s_B, \ell_B, \ell_{\text{SE},B})$:
  $$\hat{s}_{AB} = s_A s_B, \quad \hat{\ell}_{AB} = \ell_A + \ell_B, \quad \ln\text{SE}_{AB} = \frac{1}{2}\operatorname{logsumexp}\!\big(2\ell_A + 2\ell_{\text{SE},B},\; 2\ell_B + 2\ell_{\text{SE},A},\; 2\ell_{\text{SE},A} + 2\ell_{\text{SE},B}\big)$$
- **Self-Normalized Ratio Blocking (`_blocking_ratio_log_domain`)**:
  For $\hat{R} = \mathbb{E}[Y]/\mathbb{E}[X]$ ($X > 0$) over $N_{\text{blk}}$ blocks (default $32$): computes block means $(y_k, x_k)$ shifted by $(S_Y, S_X)$, ratio $\tilde{r} = \bar{y}/\bar{x}$, linearized Delta/jackknife variance $v_r = \frac{\sum_{k=1}^{N_{\text{blk}}}(y_k - \tilde{r} x_k)^2}{N_{\text{blk}}(N_{\text{blk}}-1)}$, and $\ln\text{SE}_R = (S_Y - S_X) + \frac{1}{2}\ln v_r$.

### 7.2 Offline Anchor Sampling: MCMC & Exact Single-Determinant HKPV DPP (`sample_anchor_cache`)
For `method == 'auto'`, selects exact i.i.d. `'dpp'` when `ref_params.n_det == 1` and thinned `'mcmc'` when `n_det > 1`:
- **Exact Projection Determinantal Point Process (`_sample_dpp_spin_sector`, Hough-Krishnapur-Peres-Virág)**:
  For a single Slater determinant, $\alpha$ and $\beta$ coordinates factor into independent projection DPPs with kernel $K(r, r') = \sum_{a=1}^{n_{\text{occ}}} \phi_a(r)\phi_a(r')$:
  1. Build a $6 N_a$-component 3D Gaussian mixture proposal $q(r) = \frac{1}{6N_a}\sum_{a=1}^{N_a}\sum_{m=1}^{6} \mathcal{N}(r; R_a, \sigma_m^2 I_3)$ with $\sigma_m$ geomspaced from $\min(0.12, (4\alpha_{\max})^{-1/2})$ to $\max(2.2, 1.15(2\alpha_{\min})^{-1/2})$.
  2. Calibrate rejection envelope $M_{\text{env}} = 1.35 \max_{r \in \text{pilot}} \frac{\|\phi(r)\|_2^2}{q(r)}$ on $24,576$ pilot points + nuclear centers (dynamically bumped by $1.2\times$ if ever exceeded).
  3. Initialize orthonormal subspace basis $Q_w^{(n_{\text{occ}})} = I_{n_{\text{occ}}}$ per walker. For $k_{\text{rem}} = n_{\text{occ}}, \dots, 1$:
     - Rejection-sample $r \sim q(\cdot)$ with acceptance probability $p_{\text{acc}}(r) = \frac{\|\phi(r)^\top Q_w^{(k_{\text{rem}})}\|_2^2}{M_{\text{env}}\,q(r)}$.
     - Update $Q_w^{(k_{\text{rem}}-1)} = Q_w^{(k_{\text{rem}})} V_\perp$, where $V_\perp \in \mathbb{R}^{k_{\text{rem}} \times (k_{\text{rem}}-1)}$ is the SVD nullspace of $v = (Q_w^{(k_{\text{rem}})})^\top \phi(r_{\text{acc}})$.
  4. Randomly permute the $n_{\text{occ}}$ sampled electron coordinates within each spin sector ($\tau_{\text{int}} \equiv 1.0$ exact i.i.d.!).

### 7.3 Two-Chain Fidelity & Multiplier Squared (`estimate_overlap_and_fidelity`, `estimate_multiplier_squared`)
Given independent samples $R^{(1)} \sim |\psi|^2$ and $R^{(2)} \sim |\Phi_j|^2$:
1. **Scale-Invariant Fidelity $F_j = \frac{|\langle \Phi_j | \psi \rangle|^2}{\langle \Phi_j | \Phi_j \rangle \langle \psi | \psi \rangle}$**:
   $$\hat{R}_1 = \mathbb{E}_{R \sim |\psi|^2}\!\left[\frac{\Phi_j(R)}{\psi(R)}\right], \qquad \hat{R}_2 = \mathbb{E}_{R' \sim |\Phi_j|^2}\!\left[\frac{\psi(R')}{\Phi_j(R')}\right], \qquad \hat{F}_j = \hat{R}_1 \cdot \hat{R}_2$$
2. **Scale-Invariant Lagrange Multiplier Squared $\mu_j^2 = \frac{|\langle \Phi_j | \hat{H} - E_{\text{ref}} | \psi \rangle|^2}{\langle \Phi_j | \Phi_j \rangle \langle \psi | \psi \rangle}$**:
   Using Hermiticity of $\hat{H}$ so **only $E_L^\psi(R) = (\hat{H}\psi)(R)/\psi(R)$ is ever needed** (zero Laplacian evaluations on $\Phi_j$!):
   $$\hat{A}_j = \mathbb{E}_{R \sim |\psi|^2}\!\left[\frac{\Phi_j(R)}{\psi(R)}\big(E_L^\psi(R) - E_{\text{ref}}\big)\right], \quad \hat{B}_j = \mathbb{E}_{R' \sim |\Phi_j|^2}\!\left[\frac{\psi(R')}{\Phi_j(R')}\big(E_L^\psi(R') - E_{\text{ref}}\big)\right], \quad \widehat{\mu_j^2} = \hat{A}_j \cdot \hat{B}_j$$
   with signed estimate $\hat{\mu}_j = \operatorname{sgn}(\hat{B}_j)\sqrt{\max(\widehat{\mu_j^2}, 0)}$ and $\text{SE}(\hat{\mu}_j) = \frac{\text{SE}(\widehat{\mu_j^2})}{2|\hat{\mu}_j|}$ (or $\sqrt{\text{SE}(\widehat{\mu_j^2})}$ if $|\hat{\mu}_j| \le 10^{-12}$).

### 7.4 Heavy-Tail Regularization via Guiding Functions (`make_guiding_log_fn`, `estimate_guided_*`)
- **Why Bare Sampling Diverges in Higher Moments (`plot_overlap_tails.py`)**:
  When nodal surfaces $\mathcal{N}_\psi \neq \mathcal{N}_{\Phi_j}$ intersect transversely, distance $x_\perp$ to $\mathcal{N}_\psi$ has density $\propto x_\perp^2$ under $|\psi|^2$, so $t = |\Phi_j / \psi| \propto x_\perp^{-1}$ has Pareto density $p(t) \propto t^{-4}$ ($\mathbb{P}(t \ge T) \propto T^{-3}$, diverging skewness/kurtosis), while $|\Phi_j E_L^\psi / \psi| \propto x_\perp^{-2}$ has CCDF $\propto T^{-3/2}$ (**infinite variance** on bare $|\psi|^2$!).
- **Guiding Density**:
  $$\rho_g(R) = |\psi(R)|^2 + w\,|\Phi_j(R)|^2, \qquad \ln\psi_g(R) = \frac{1}{2}\operatorname{logaddexp}\!\big(2\ln|\psi(R)|,\; \ln w + 2\ln|\Phi_j(R)|\big)$$
- **Compactly Supported Guided Estimators** (on two independent chains $R^{(g,1)}, R^{(g,2)} \sim \rho_g$):
  Define per-sample log-weights $\ell_{w,\psi}(R) = 2\ln|\psi(R)| - \ln\rho_g(R)$, $\ell_{w,\Phi}(R) = 2\ln|\Phi_j(R)| - \ln\rho_g(R)$, overlap integrand $(s_{\text{ov}}, \ell_{\text{ov}}) = (\operatorname{sgn}(\psi\Phi_j),\; \ln|\psi| + \ln|\Phi_j| - \ln\rho_g)$, and Hamiltonian-overlap integrand $(s_{\text{hov}}, \ell_{\text{hov}}) = (\operatorname{sgn}(\psi\Phi_j\Delta E_L),\; \ln|\psi| + \ln|\Phi_j| + \ln|E_L^\psi - E_{\text{ref}}| - \ln\rho_g)$:
  $$\begin{aligned}
  \hat{R}_1^{\text{guide}} &= \frac{\mathbb{E}_{g,1}[s_{\text{ov}} e^{\ell_{\text{ov}}}]}{\mathbb{E}_{g,1}[e^{\ell_{w,\psi}}]}, \qquad \hat{R}_2^{\text{guide}} = \frac{\mathbb{E}_{g,2}[s_{\text{ov}} e^{\ell_{\text{ov}}}]}{\mathbb{E}_{g,2}[e^{\ell_{w,\Phi}}]}, \qquad \hat{F}_j^{\text{guide}} = \hat{R}_1^{\text{guide}} \hat{R}_2^{\text{guide}} \\
  \hat{A}_j^{\text{guide}} &= \frac{\mathbb{E}_{g,1}[s_{\text{hov}} e^{\ell_{\text{hov}}}]}{\mathbb{E}_{g,1}[e^{\ell_{w,\psi}}]}, \qquad \hat{B}_j^{\text{guide}} = \frac{\mathbb{E}_{g,2}[s_{\text{hov}} e^{\ell_{\text{hov}}}]}{\mathbb{E}_{g,2}[e^{\ell_{w,\Phi}}]}, \qquad \widehat{\mu_j^2}^{\text{guide}} = \hat{A}_j^{\text{guide}} \hat{B}_j^{\text{guide}}
  \end{aligned}$$
  By AM-GM, $\frac{|\psi||\Phi_j|}{|\psi|^2 + w|\Phi_j|^2} \le \frac{1}{2\sqrt{w}}$ everywhere in $\mathbb{R}^{3N_e}$, completely eliminating the Pareto tail and guaranteeing finite variance for both $\hat{F}_j^{\text{guide}}$ and $\widehat{\mu_j^2}^{\text{guide}}$!

---

## 8. Basis-Anchored Excited-State VMC Pipeline (`basis_anchored_vmc.py`)

Targets a single excited state $\Psi_k$ with **one** neural network $\psi_\theta$ orthogonalized against $k$ lower-energy anchor wavefunctions $\{\Phi_0, \dots, \Phi_{k-1}\}$ (Gaussian-basis CAS/CIS/RHF states or frozen lower-state neural networks).

### 8.1 Stage 1: Excited-State Reference Pretraining (`pretrain_to_reference_wf`)
Matches both the nodal sign and amplitude of $\psi_\theta$ to $\Phi_k^{\text{ref}}$ on mini-batches $R_m \sim |\Phi_k^{\text{ref}}|^2$ from `target_cache` with a learnable scalar log-scale offset $\ell_c \in \mathbb{R}$ (initialized to $\operatorname{median}(\ln|\psi_{\theta_0}| - \ln|\Phi_k^{\text{ref}}|)$) using Adam (`lr = 3e-3`):
1. Define overflow-free $\operatorname{asinh\_exp}(d) = \operatorname{asinh}(e^d)$:
   $$\operatorname{asinh\_exp}(d) = \begin{cases} d + \operatorname{log1p}\!\left(\sqrt{1 + e^{-2d}}\right), & d \ge 0 \\ \operatorname{arcsinh}(e^d), & d < 0 \end{cases}$$
2. Let $d_m = \ln|\psi_\theta(R_m)| - \ln|\Phi_k^{\text{ref}}(R_m)| - \ell_c$ and $a_m = \operatorname{stop\_grad}(\operatorname{sgn}(\psi_\theta \Phi_k^{\text{ref}}))\operatorname{asinh\_exp}(d_m)$, plus batch Cauchy-Schwarz fidelity $\hat{C}(\theta) = \frac{(\operatorname{mean}_m u_m)^2}{\operatorname{mean}_m(u_m^2) + 10^{-30}}$ where $u_m = \operatorname{stop\_grad}(\operatorname{sgn}(\psi_\theta\Phi_k^{\text{ref}}))\exp(\operatorname{clip}(\Delta\ell_m - \max\Delta\ell, -80, 0))$:
   $$\mathcal{L}_{\text{pre,ref}}(\theta, \ell_c) = \operatorname{mean}_{m \in \text{finite}}\!\big(a_m - \operatorname{arcsinh}(1)\big)^2 + \frac{1}{2}\big(1 - \hat{C}(\theta)\big)$$

### 8.2 Stage 2: Log-Domain Scale-Invariant Anchored Loss (`make_basis_anchored_loss`)
Minimizes $\mathcal{L}(\theta) = E[\psi_\theta] + \sum_{j=0}^{k-1} \lambda_j F_j(\theta)$ on the main $|\psi_\theta|^2$ chain:
1. **P95-Capped Median-TV Robust Clipping (`_robust_clip_local_values`)**:
   - Let $c = \operatorname{median}(x)$, $d_b = |x_b - c|$, $\text{TV} = \operatorname{mean}(d)$, $P_{95} = \operatorname{percentile}_{95}(d)$, and width $W = \min(\text{TV},\, 2 P_{95})$ if $P_{95} > 0$ else $\text{TV}$.
   - Clips $x^{\text{clip}}_b = \operatorname{clip}(x_b,\, c - \alpha W,\, c + \alpha W)$ and centers $\Delta x_b = x^{\text{clip}}_b - \operatorname{mean}(x^{\text{clip}})$.
   *(Preserves sparse $5\text{--}10\%$ charge-transfer overlap regions where MAD $= P_{50} = 0$, while preventing a single $t^{-3}$ nodal spike from blowing up $\text{TV}$!)*
2. **Forward Anchor Factor $A_j$ & Local Fidelity $P_j(R_n)$**:
   - Draw mini-batch $R'_{j,1:\tilde{M}} \sim \text{AnchorCache}_j$. Evaluate $\psi_\theta(R'_{j,m})$ and form log-ratios $(s_{r2,m}, \ell_{r2,m}) = (\operatorname{sgn}(\psi_\theta \Phi_j),\; \ln|\psi_\theta| - \ln|\Phi_j|)$.
   - Compute $(s_{A_j}, \ell_{A_j}) = \text{\_distributed\_clipped\_signed\_logmeanexp}(s_{r2}, \ell_{r2}, \text{clip\_overlap})$ (shifts by median $\ell_{\text{med}}$, clips exponent to $[-80, 40]$, applies `_robust_clip_local_values` to $u_m = s_{r2,m}\exp(\ell_{r2,m} - \ell_{\text{med}})$, and restores $\ell_{A_j} = \ell_{\text{med}} + \ln|\bar{u}^{\text{clip}}|$).
   - On main $|\psi_\theta|^2$ walkers $R_n$, form **strictly scale-invariant** local fidelity in log domain:
     $$s_{P_j,n} = s_{A_j}\operatorname{sgn}(\Phi_j(R_n))\operatorname{sgn}(\psi_\theta(R_n)), \quad \ell_{P_j,n} = \ell_{A_j} + \ln|\Phi_j(R_n)| - \ln|\psi_\theta(R_n)|, \quad P_j(R_n) = s_{P_j,n}\exp(\ell_{P_j,n})$$
     *(Any unnormalized scale $\psi_\theta \to e^C \psi_\theta$ adds $+C$ to $\ell_{A_j}$ and $-C$ to $-\ln|\psi_\theta(R_n)|$, canceling to machine precision even for $C = +220$!)*
   - $\hat{F}_j = \operatorname{pmean}(\operatorname{mean}_n P_j(R_n))$, $\mathcal{L} = \bar{E} + \sum_{j=0}^{k-1} \lambda_j \hat{F}_j$.
3. **Single-Pass Merged Custom JVP**:
   - Clips $E_L$ via `loss.clip_local_values` $\to \Delta E_n$, clips each $P_j$ via `_robust_clip_local_values` $\to \Delta P_{j,n}$, and forms combined weight:
     $$\Delta^{\text{tot}}_n = \Delta E_n + \sum_{j=0}^{k-1} \lambda_j \Delta P_{j,n}$$
   - Executes **one** JVP of $\ln|\psi_\theta|$ on `data.positions` (anchor mini-batches require **zero** backward/JVP pass!), registers KFAC predictive distribution exclusively on $|\psi_\theta|^2$, and returns $\dot{\mathcal{L}}_{\text{JVP}} = \frac{1}{B_{\text{dev}}}\sum_{n=1}^{B_{\text{dev}}} \Delta^{\text{tot}}_n \dot{\psi}_n$.
   - *Why the factor of $2$ in $\nabla_\theta F_j = 2\,\mathbb{E}_{|\psi|^2}[(P_j - F_j)\nabla_\theta\ln|\psi|]$ matches $\Delta^{\text{tot}}_n$ without an extra $2$*: differentiating $F_j = \frac{\langle\psi|\Phi_j\rangle\langle\Phi_j|\psi\rangle}{\langle\psi|\psi\rangle\langle\Phi_j|\Phi_j\rangle}$ wrt $\theta$ gives $\nabla_\theta F_j = 2\,\mathbb{E}_{|\psi|^2}[(P_j - F_j)\nabla_\theta\ln|\psi|]$, which has the **exact same prefactor $2$** as $\nabla_\theta E = 2\,\mathbb{E}_{|\psi|^2}[(E_L - E)\nabla_\theta\ln|\psi|]$, so $\frac{1}{2}\nabla_\theta(E + \sum_j \lambda_j F_j) = \mathbb{E}_{|\psi|^2}[(\Delta E + \sum_j \lambda_j \Delta P_j)\nabla_\theta\ln|\psi|]$!

### 8.3 Stage 3: Post-Convergence Guiding Diagnostics & Variational Error Theory (`evaluate_post_convergence_diagnostics`, `verify_p2_error_theory.py`)
At converged $\theta^*$:
1. **Pooled Log-Weight Calibration (`calibrate_guiding_log_w`)**:
   Pools up to $1024$ walkers from $|\psi_{\theta^*}|^2$ and $1024$ from $|\Phi_j|^2$:
   $$\ln w_j = \ln w_{\text{rel}} + 2\,\operatorname{median}_{\text{pooled}}\!\big(\ln|\psi_{\theta^*}| - \ln|\Phi_j|\big) \qquad (w_{\text{rel}} = 1.0)$$
2. **Variational Bias Diagnostic (`delta_E_shift`)**:
   By the P2 Basis-Anchored Error Theory (`verify_p2_error_theory.py`), high-energy dynamic-correlation / missing-cusp error in $\Phi_j$ ($\sigma_{\text{high}} \chi_{\text{high},j} \perp \Psi_k$) **decouples completely** ($\delta E = 0$ at $\varepsilon_j = \langle\Phi_j|\Psi_k\rangle = 0$ even when $1 - F_j^{\text{anc}} > 50\%$). Leading bias arises solely from target-state leakage $\varepsilon_j$ and is measured a posteriori from the Euler-Lagrange multiplier $\mu_j = \langle \Phi_j | \hat{H} - E_* | \hat{\psi} \rangle$:
   $$\delta E_j = -\frac{F_j^{\text{anc}}\,\widehat{\mu_j^2}^{\text{guide}}}{E[\psi_{\theta^*}] - E_j^{\text{ref}}}, \qquad \delta E_{\text{shift}} = \sum_{j=0}^{k-1} \delta E_j \le 0, \qquad E_{\text{corr}} = E[\psi_{\theta^*}] - \delta E_{\text{shift}}$$
   where $F_j^{\text{anc}} = |\langle \Phi_j | \Psi_j \rangle|^2 \in (0, 1]$ is `anchor_fidelity_prior` (default $1.0$ gives conservative unweighted bound).

---

## 9. Max-Min Stiefel Subspace Extension (`maxmin_anchor.py`)

Eliminates target-state leakage $\varepsilon_j$ and variational bias $\delta E$ automatically—even under severe reference-state mixing or $>45^\circ$ state flipping—by solving the minimax saddle-point problem over an orthonormal $k$-frame $U \in \mathrm{St}(P, k) = \{U \in \mathbb{R}^{P \times k} : U^\top U = I_k\}$ inside a fixed $P$-dimensional orthonormal reference space $\mathcal{B}_P = \operatorname{span}\{\Phi_0, \dots, \Phi_{P-1}\}$ with $P > k$:
$$\max_{U \in \mathrm{St}(P, k)} \;\min_\theta \;\left[ E[\psi_\theta] + \sum_{j=0}^{k-1} \lambda_j F_j(\theta, U) \right], \qquad \tilde{\Phi}_j(U) = \sum_{p=0}^{P-1} U_{pj} \Phi_p$$
*(By Rank-Nullity, $\dim(w_k^\perp) \ge P - 1 \ge k$ where $(w_k)_p = \langle \Phi_p | \Psi_k \rangle$, so a zero-leakage anchor frame $U^* \in \mathrm{St}(P, k)$ with $\langle \tilde{\Phi}_j(U^*) | \Psi_k \rangle = 0\;\forall j < k$ is guaranteed to exist!)*

### 9.1 Stiefel Manifold $\mathrm{St}(P, k)$ Geometry & Retractions
1. **Riemannian Tangent Projection (`project_stiefel_tangent`)**:
   - `'canonical'` (Wen-Yin metric): $\Delta = G - U (G^\top U) = (G U^\top - U G^\top) U$.
   - `'euclidean'`: $\Delta = G - \frac{1}{2} U (U^\top G + G^\top U)$.
   Both satisfy $U^\top \Delta + \Delta^\top U = 0$.
2. **Wen-Yin Cayley Transform Ascent (`stiefel_cayley_ascent`, default)**:
   - Form skew-symmetric $A = \frac{1}{2}\big((G U^\top - U G^\top) - (G U^\top - U G^\top)^\top\big) \in \mathfrak{so}(P)$ and tangent $\Delta = A U$.
   - **Trust-Region Principal-Angle Cap (`max_step_angle` $= \theta_{\max}$)**:
     Let $\omega = \max(\|A\|_2,\, \|\Delta\|_2)$. If $\eta \omega > \theta_{\max}$, clamp $\eta_{\text{eff}} = \theta_{\max} / \omega$ (guarantees max principal angle $2\arctan(\frac{1}{2}\eta_{\text{eff}}\|A\|_2) \le \theta_{\max}$).
   - Solve $P \times P$ linear system:
     $$(I_P - \tfrac{1}{2}\eta_{\text{eff}} A)\, U_{\text{new}} = (I_P + \tfrac{1}{2}\eta_{\text{eff}} A)\, U$$
   - If $\|U_{\text{new}}^\top U_{\text{new}} - I_k\|_F > 10^{-12}$, polish via thin-SVD polar retraction $U_{\text{new}} = W V^\top$ where $U_{\text{new}} = W \Sigma V^\top$ (`stiefel_retract_polar`).
3. **Polar Retraction Ascent (`stiefel_polar_ascent`)**:
   Caps $\eta_{\text{eff}}$ via $\|\Delta\|_2$ and updates $U_{\text{new}} = \operatorname{polar}(U + \eta_{\text{eff}}\Delta)$.
4. **Principal Angles (`subspace_principal_angles(U_1, U_2)`)**:
   $\theta_j = \arccos(\operatorname{clip}(\sigma_j(U_1^\top U_2),\, 0,\, 1))$.

### 9.2 Zero-Resampling Scale-Invariant Subspace Evaluation (`make_maxmin_basis_anchored_loss`)
Offline caches `AnchorCache` are sampled **once** for the $P$ fixed basis states $\{\Phi_0, \dots, \Phi_{P-1}\}$:
1. For each $p \in \{0, \dots, P-1\}$:
   - Evaluate $(s_{a,p}, \ell_{a,p})$ of $a_p = \mathbb{E}_{|\Phi_p|^2}[\psi_\theta / \Phi_p]$ on a mini-batch from $\text{cache}_p$ via `_distributed_clipped_signed_logmeanexp`.
   - Evaluate $(s_{r,n,p}, \ell_{r,n,p}) = (\operatorname{sgn}(\Phi_p(R_n)\psi_\theta(R_n)),\; \ln|\Phi_p(R_n)| - \ln|\psi_\theta(R_n)|)$ on the main $|\psi_\theta|^2$ walkers.
2. **Common Log-Scale Shift Cancellation**:
   Let $L_a = \operatorname{stop\_gradient}(\max_{p:\text{finite}} \ell_{a,p})$ ($0$ if none) and cap $C_{\exp} = 60$ (`float32`) or $300$ (`float64`):
   $$\hat{a}_p = s_{a,p}\exp\!\big(\operatorname{clip}(\ell_{a,p} - L_a,\, -C_{\exp}, C_{\exp})\big) \in [-1, 1], \qquad \hat{r}_{n,p} = s_{r,n,p}\exp\!\big(\operatorname{clip}(\ell_{r,n,p} + L_a,\, -C_{\exp}, C_{\exp})\big)$$
   *(Shifting $\ln|\psi_\theta| \to \ln|\psi_\theta| + C$ shifts $L_a \to L_a + C$, leaving both $\hat{a}_p$ and $\hat{r}_{n,p}$ bit-identical!)*
3. **Rotated Local Fidelities (Zero Anchor Re-Sampling!)**:
   $$\tilde{a} = U^\top \hat{a} \in \mathbb{R}^k, \qquad \tilde{r}_n = U^\top \hat{r}_n \in \mathbb{R}^k, \qquad \tilde{P}_j(R_n; U) = \tilde{r}_{n,j}\,\tilde{a}_j, \qquad \hat{F}_j(U) = \operatorname{pmean}\!\left(\frac{1}{B}\sum_{n=1}^{B} \tilde{P}_j(R_n; U)\right)$$
4. **Scale-Invariant $P \times P$ Matrices for Stiefel $U$-Ascent**:
   - **Overlap Matrix $M \in \mathbb{R}^{P \times P}$**: Let $\bar{b}_p = \operatorname{pmean}(\operatorname{mean}_n \hat{r}_{n,p})$ (or robust clipped mean $\bar{b}_p^{\text{clip}}$ if `clip_overlap > 0`):
     $$M_{\text{raw}} = \frac{1}{2}\big(\bar{b}\,\hat{a}^\top + \hat{a}\,\bar{b}^\top\big), \qquad M_{\text{clip}} = \frac{1}{2}\big(\bar{b}^{\text{clip}}\hat{a}^\top + \hat{a}(\bar{b}^{\text{clip}})^\top\big)$$
   - **Zero-Variance-Centered Euler-Lagrange Matrix $H_{\text{ov}} \in \mathbb{R}^{P \times P}$**:
     Let $\Delta E_n = E_{L,n}^{\text{clip}} - \bar{E}^{\text{clip}}$ (centered at physical energy $E[\psi]$, **not** penalized loss $\mathcal{L}$, obeying the VMC zero-variance principle as $\psi \to \Psi_k$ and eliminating $+2\eta_U\lambda$ simultaneous-GDA anti-damping!), $h_{n,p}^{\text{raw}} = \hat{r}_{n,p}\,\Delta E_n$, and $\bar{h}_p$ its (optionally robust-clipped) mean:
     $$H_{\text{ov}} = \hat{a}\,\bar{h}^\top \in \mathbb{R}^{P \times P} \qquad \Big(H_{\text{ov}}[p, q] \approx \frac{\langle \Phi_p | \psi \rangle \langle \Phi_q | \hat{H} - E[\psi] | \psi \rangle}{\langle \psi | \psi \rangle}\Big)$$

### 9.3 Stiefel Ascent Gradients & Block-Averaged Schedule (`compute_stiefel_u_gradient`, `run_maxmin_basis_anchored_vmc`)
- **Euclidean Ascent Gradient $G_U = \partial \mathcal{L} / \partial U \in \mathbb{R}^{P \times k}$**:
  1. **`mode == 'penalty'`**: $G_U = 2 M_{\text{sym}} U \operatorname{diag}(\lambda_0, \dots, \lambda_{k-1})$.
  2. **`mode == 'euler_lagrange'` (default in VMC)**: $G_U = -2 H_{\text{ov}} U$ (free of $\lambda_j$ noise amplification once $\psi_\theta$ tracks the inner minimizer).
- **Alternating Block-Averaged Schedule**:
  - Holds $U$ fixed during `t < u_warmup_steps` and `t >= iterations - u_freeze_last_steps` (final polishing at frozen $U^*$).
  - Within each `u_update_every` block: skips the first `floor(u_settle_frac * max(u_update_every - 1, 0))` steps while $\psi_\theta$ relaxes, averages $(M_{\text{clip}}, H_{\text{ov}})$ over the remaining steps (or uses EMA with `u_ema_decay`), and applies one Cayley/polar ascent step with decaying rate $\eta_{U, m} = \frac{\eta_{U,0}}{1 + \text{u\_lr\_decay}\cdot m}$.
  - Because `u_rot` is passed inside `MaxMinBatch(data, u_rot)`, updating $U$ triggers **zero JIT/graph recompilation**.

---

## 10. C++ Architecture & High-Performance Implementation Notes

To achieve $10\times\text{--}50\times$ wall-clock speedup over JAX on dual-socket AVX-512 Xeon CPUs (and clean portability to CUDA):

1. **Unified Sampler Engine (`include/ferminet/samplers/`)**:
   - Represent `SamplerState` as a plain C++ struct (`double` or `float` scalars + aligned `Tensor1D` `log_psi_prev`), serialized directly into binary checkpoints.
   - **OpenMP Walker Parallelism**: Partition $B$ walkers across OpenMP threads using deterministic per-walker `PCG64` / `SplitMix64` RNG streams (`rng_for_walker(step, sub_step, walker_id)`) so results are independent of `OMP_NUM_THREADS`.
   - **UNR-MALA Reverse-Mode Gradient Reuse**: Pair `logabs_network` forward evaluation with analytical reverse-mode $\nabla_r \ln|\Psi(r)|$ (much cheaper than the $3N_e$ forward-Laplacian jet, which is only needed once per training step in `local_energy`!). Cache `(lp, force, s, drift)` in thread-local/walker-aligned buffers so accepted/rejected walkers swap pointers or `memcpy` $3N_e$ doubles in L1 cache.
   - **Single-Electron MTM + Sherman-Morrison**: Combine `SingleElectronRatioFn`'s cached $A^{-1}$ Slater inverse with $O(N_e)$ rank-1 determinant ratios for all $K = 4$ forward candidates and $K - 1 = 3$ reverse shadow points in one vectorized AVX-512 kernel.
2. **Loss & Optimizer Zero-Copy Integration (`include/ferminet/vmc/loss.hpp`)**:
   - Compute `clip_local_values` / `_robust_clip_local_values` via `std::nth_element` ($O(B)$ exact median and $P_{95}$ in L1 cache, avoiding $O(B \log B)$ full sorts!).
   - Expose per-walker centered weights $w^{\text{grad}}_b = \frac{1}{B}\Delta^{\text{tot}}_b$ directly to the reverse-mode parameter VJP engine:
     - For **Adam**: accumulate $\sum_b w^{\text{grad}}_b \nabla_\theta \ln|\Psi(x_b)|$ across OpenMP threads into thread-local parameter gradient arenas, followed by SIMD tree reduction.
     - For **SPRING / minSR**: materialize the $B \times P_{\text{params}}$ per-walker Jacobian $O_{b,:} = \nabla_\theta \ln|\Psi(x_b)|$ directly in row-major 64-byte aligned memory so MKL `dsyrk` / `dgemm` forms the $B \times B$ Gram matrix $O O^\top$ in a single BLAS call, and pass `eps_bar` from `clip_local_values` (with exact SMC weights $p_b$ when enabled).
     - For **KFAC**: accumulate per-layer Kronecker factors $A = \frac{1}{B}\sum_b a_b a_b^\top$ and $G = \frac{1}{B}\sum_b g_b g_b^\top$ (where $g_b$ is the backpropagated sensitivity of $\ln|\Psi(x_b)|$ wrt pre-activations—matching `register_normal_predictive_distribution(psi_primal[:, None])` natively without autodiff graph tracing!).
3. **Ultra-Fast C++ Gaussian Basis Anchor Evaluator (`include/ferminet/anchor/basis_anchor.hpp`)**:
   - `basis_anchor.py` is already $20\times\text{--}100\times$ faster than a FermiNet forward pass in JAX (`benchmark_basis_anchor.py`); in C++ with AVX-512 `vexpd` on deduplicated primitives + a single MKL `dgemm` (`ao_cart * cart_to_mo`) + small-matrix ($n_\alpha \le 20$) register-resident LU `slogdet`, evaluating `phi_fn` on $B = 512$ walkers takes $< 100\,\mu\text{s}$, making Stage-2 anchored VMC and Max-Min subspace rotation virtually free alongside the neural network step.
   - Stiefel Cayley updates (`P <= 20`) use LAPACK `dgesv` / `dgesdd` on tiny $(P \times P)$ matrices on the host in $< 5\,\mu\text{s}$.
