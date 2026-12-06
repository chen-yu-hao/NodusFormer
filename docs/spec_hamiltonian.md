# FermiNet C++ Specification: Hamiltonian, Pseudopotentials (ECP / PH / Gen-PH), PBC Ewald, Observables & GTO/SCF

**Source Audit Scope** (100% line-by-line inspection of `/data2/lyl/VMC/ferminet`):
- Core operators: `ferminet/hamiltonian.py`, `ferminet/constants.py`
- Semi-local ECP: `ferminet/pseudopotential.py`, `ferminet/utils/pseudopotential.py`
- Position-dependent mass Pseudo-Hamiltonians: `ferminet/pseudo_hamiltonian.py`, `ferminet/gen_ecp.py`, `ferminet/tools/optimize_gen_ecp.py`
- Periodic boundary conditions: `ferminet/pbc/ewald.py`, `ferminet/pbc/hamiltonian.py`
- Observables & 1-RDM: `ferminet/observables.py`, `ferminet/density.py`
- Basis sets, Hartree-Fock & chemistry utilities: `ferminet/utils/{elements.py,gto.py,scf.py,system.py,units.py}`
- Unit tests verified: `tests/{hamiltonian_test.py,pseudopotential_test.py,pseudo_hamiltonian_test.py,gen_ecp_test.py,excited_test.py}`, `pbc/tests/hamiltonian_test.py`, `utils/tests/{elements_test.py,gto_test.py,scf_test.py,system_test.py,units_test.py}`

All equations are in Hartree atomic units ($\hbar = m_e = e = 4\pi\varepsilon_0 = 1$). Spatial dimension is $d \in \{2, 3\}$ (default $d = 3$; all pseudopotentials require $d = 3$), electron count $N_e = n_\alpha + n_\beta$, total coordinate dimension $D = d \cdot N_e$, and atom count $N_a$.

---

## 1. Wavefunction Convention, Kinetic Energy Operators & Local Energy Assembly (`hamiltonian.py`, `constants.py`)

### 1.1 Wavefunction Representation (`FermiNetLike`)
A wavefunction callable `f(params, positions, spins, atoms, charges)` takes flat single-walker coordinates $\mathbf{R} \in \mathbb{R}^D$ (`positions` reshaped as $(N_e, d)$) and returns a tuple `(sign_or_phase, log_abs_psi)`:
- **Real mode (`complex_output = False`)**:
  $$\Psi(\mathbf{R}) = s(\mathbf{R}) \exp\bigl(\ell(\mathbf{R})\bigr), \quad s \in \{-1, 0, +1\}, \quad \ell = \ln|\Psi(\mathbf{R})| \in \mathbb{R}.$$
- **Complex mode (`complex_output = True`)**:
  $$\Psi(\mathbf{R}) = \exp\bigl(\ell(\mathbf{R}) + i\,\phi(\mathbf{R})\bigr), \quad \phi = \arg\Psi(\mathbf{R}) \in \mathbb{R} \text{ (output 0)}, \quad \ell = \ln|\Psi(\mathbf{R})| \in \mathbb{R} \text{ (output 1)}.$$

For excited-state networks (`states = S > 0`), `positions` has flat shape $(S \cdot D,)$ representing $S$ electron walker configurations $\{\mathbf{R}_0, \dots, \mathbf{R}_{S-1}\}$, and evaluating `f` at a single configuration $\mathbf{R}_j \in \mathbb{R}^D$ returns `(sign_or_phase, log_abs_psi)` each of shape $(S,)$ across ansatz states $i \in \{0, \dots, S-1\}$.

### 1.2 Standard Local Kinetic Energy (`local_kinetic_energy`)
For $\hat{T} = -\frac{1}{2}\sum_{k=1}^{D} \frac{\partial^2}{\partial R_k^2}$:
- **Real wavefunction** ($\ln|\Psi| = \ell$, $\mathbf{g}_r = \nabla_{\mathbf{R}}\ell \in \mathbb{R}^D$):
  $$T_{\mathrm{loc}}(\mathbf{R}) = -\frac{1}{2}\frac{\nabla_{\mathbf{R}}^2 \Psi}{\Psi} = -\frac{1}{2}\left(\nabla_{\mathbf{R}}^2 \ell + \|\mathbf{g}_r\|_2^2\right).$$
- **Complex wavefunction** ($\ln\Psi = \ell + i\phi$, $\mathbf{g}_r = \nabla_{\mathbf{R}}\ell$, $\mathbf{g}_i = \nabla_{\mathbf{R}}\phi$):
  $$T_{\mathrm{loc}}(\mathbf{R}) = -\frac{1}{2}\left(\nabla_{\mathbf{R}}^2 \ell + \|\mathbf{g}_r\|_2^2\right) - \frac{i}{2}\nabla_{\mathbf{R}}^2 \phi + \frac{1}{2}\|\mathbf{g}_i\|_2^2 - i\,(\mathbf{g}_r \cdot \mathbf{g}_i).$$

Two calculation backends are supported via `laplacian_method`:
1. **`'default'` (JVP-of-reverse-grad loop)**:
   - Linearizes $\mathbf{x} \mapsto \nabla_{\mathbf{x}}\ell(\mathbf{x})$ at $\mathbf{R}$ to obtain primal gradient $\mathbf{g}_r$ and Hessian-vector product closure $\mathcal{H}_\ell(\mathbf{v}) = (\nabla^2 \ell)\mathbf{v}$.
   - If `complex_output = True`, also linearizes $\mathbf{x} \mapsto \nabla_{\mathbf{x}}\phi(\mathbf{x})$ to obtain $\mathbf{g}_i$ and $\mathcal{H}_\phi(\mathbf{v}) = (\nabla^2 \phi)\mathbf{v}$.
   - Evaluates diagonal entries $h_k = \mathcal{H}_\ell(\mathbf{e}_k)_k + i\,\mathcal{H}_\phi(\mathbf{e}_k)_k$ for unit basis vectors $\mathbf{e}_k \in \mathbb{R}^D$ ($k = 0, \dots, D-1$):
     - `use_scan = False`: accumulates $\sum_{k=0}^{D-1} h_k$ in-place (`lax.fori_loop`, $O(1)$ loop memory).
     - `use_scan = True`: stacks $[h_0, \dots, h_{D-1}]$ via `lax.scan` so reverse-mode differentiation wrt electron positions $\nabla_{\mathbf{R}} E_L$ (used in Wasserstein QMC / WQMC) is supported.
2. **`'folx'` (Forward-Laplacian Jet Propagation)**:
   - Wraps `f` in forward-Laplacian mode (`sparsity_threshold = 6 if D > 6 else 0`; dense Jacobian is forced for $D \le 6$ i.e. $\le 2$ electrons).
   - Single forward pass returns `(sign_out, log_out)` where each output carries `.x` (primal scalar), `.jacobian.dense_array` ($\nabla_{\mathbf{R}} \in \mathbb{R}^D$), and `.laplacian` ($\nabla_{\mathbf{R}}^2 \in \mathbb{R}$).
   - **Primal & Phase-Gradient Reuse (`local_kinetic_energy_with_value`, `_local_kinetic_energy_with_extras`)**:
     - Under `'folx'`, returns `(kinetic, (denom_sign, denom_log), grad_phase)` from the same pass, eliminating the extra denominator wavefunction call in nonlocal ECP and supplying $\nabla_{\mathbf{R}}\phi$ (`grad_phase`) for the complex Rayleigh-Bessel control variate at zero extra cost.
     - Under `'default'`, returns `(kinetic, None, phase_primal)` when `complex_output and need_grad_phase`.

### 1.3 Excited-State Kinetic & Local Energy Matrices (`states > 0`)
Given $S = \text{states}$ electron configurations $\mathbf{R}_0, \dots, \mathbf{R}_{S-1}$ (`pos_ = reshape(positions, [S, D])`, `spins_ = reshape(spins, [S, N_e])`):
- Define state matrices of shape $(S, S)$ where **row $j$ indexes walker configuration $\mathbf{R}_j$** and **column $i$ indexes ansatz state $\psi_i$**:
  $$S_{ji} = \text{sign\_or\_phase}_i(\mathbf{R}_j), \quad L_{ji} = \ln|\psi_i(\mathbf{R}_j)|, \quad L_{\max} = \max_{j,i} L_{ji}.$$
- Underflow/overflow-stabilized wavefunction matrix:
  $$\Psi_{ji} = \begin{cases} S_{ji} \exp(L_{ji} - L_{\max}), & \text{real}, \\ \exp(L_{ji} + i S_{ji} - L_{\max}), & \text{complex}, \end{cases} \qquad (K\Psi)_{ji} = T_{\mathrm{loc}, ji}\,\Psi_{ji}.$$
- Note: in `folx` mode, `folx.batched_vmap(_folx_single_config, max_batch_size=1)` evaluates one walker configuration at a time to bound peak jet memory.
- **Assembly in `local_energy` (`states > 0`)**:
  - Local potential vector $V_{\mathrm{loc}, j} = V_{\mathrm{loc}}(\mathbf{R}_j)$ has shape $(S,)$.
  - Nonlocal ECP matrix (if active) $V_{\mathrm{nl}, ji} = \frac{(\hat{V}_{\mathrm{nl}}\psi_i)(\mathbf{R}_j)}{\psi_i(\mathbf{R}_j)}$ has shape $(S, S)$ (evaluated with `key` split into $S$ subkeys, reusing `(S_mat, L_mat)` as `out_denom`).
  - **Ensemble / Determinant-of-Ansätze mode (`state_specific = False`)**:
    $$(H\Psi)_{ji} = (K\Psi)_{ji} + \Psi_{ji}\bigl(V_{\mathrm{loc}, j} + V_{\mathrm{nl}, ji}\bigr), \quad E_{\mathrm{mat}} = \Psi^{-1}(H\Psi) \in \mathbb{C}^{S\times S}\text{ or }\mathbb{R}^{S\times S}, \quad E_{\mathrm{total}} = \operatorname{Tr}(E_{\mathrm{mat}}).$$
    Returns `(E_total, E_mat)`.
  - **State-specific / Penalty mode (`state_specific = True`)**:
    $$E_{\mathrm{vec}, j} = T_{\mathrm{loc}, jj} + V_{\mathrm{loc}, j} + V_{\mathrm{nl}, jj} \quad (j = 0, \dots, S-1).$$
    Returns `(E_vec, None)`.

### 1.4 Unified Local Energy Dispatch & Batch Compaction (`local_energy`)
Signature: `e_l(params, key, data) -> (total_energy, energy_mat_or_none)`.
1. **PP Spec Decomposition** (`gen_ecp.split_pp_spec`): partitions per-atom pseudopotentials into 4 tables:
   - `gen_mass_table` (`GenMassTable`: analytic full-mass tensor atoms),
   - `gen_erf_table` (`GenErfLocalTable`: `erf`-screened local atoms),
   - `ph_table` (`PHTable`: tabulated $L^2$ Pseudo-Hamiltonian atoms),
   - `(pp_local, pp_nonlocal)` (`LocalECPTable` + `NonlocalECPTable`: Gaussian semi-local ECP atoms).
2. **Effective Nuclear Charges**:
   $$Z_{\mathrm{eff}, I} = Z_I - N_{\mathrm{core}, I},$$
   subtracting `n_core` for all ECP/Gen-PH atoms and `core_electrons_per_atom` ($= 10$) for legacy PH atoms.
3. **Zero-Double-Counting Local Potential (`_local_potential`)**:
   - Let $\mathcal{C} = \text{atom\_indices}(\text{PH}) \cup \text{atom\_indices}(\text{GenErf})$ be custom smooth-local atoms.
   - Bare $-Z_{\mathrm{eff}, I}/r_{iI}$ is zeroed on $\mathcal{C}$ (both in `en_charges` and in `pp_local_table_no_custom.z_res`), because `eval_ph_local_obc` and `eval_gen_erf_local_obc` include the full screened Coulomb tail internally.
   - Nuclear-nuclear repulsion $V_{II}$ always uses the full $Z_{\mathrm{eff}, I}$ across **all** $N_a$ atoms.
4. **Batch-Level Nonlocal ECP Entrypoint (`_e_l.batch_local_energy`)**:
   - Attached when `states == 0 and use_pp_nonlocal and pp_options.compaction == 'batch_while'`.
   - Signature: `batch_local_energy(params, keys, batched_data, *, max_vmap_batch_size=0) -> (energies, None)` for $B$ walkers (`positions` shape $(B, D)$).
   - Evaluates features and `_local_potential` across $B$ walkers, evaluates `ke` / `ke_with_extras` in chunks of `max_vmap_batch_size` (all $B$ at once if `0`), and invokes `pp_nonlocal.eval_batch(...)`.
5. **Parallel Reductions (`constants.py`)**:
   - `PMAP_AXIS_NAME = 'qmc_pmap_axis'`, `psum`, `pmean`, `all_gather` define cross-worker/cross-device collective sum, mean, and gather operations.

---

## 2. Bare Coulomb Potentials & Periodic Boundary Conditions Ewald Summation (`hamiltonian.py`, `pbc/ewald.py`, `pbc/hamiltonian.py`)

### 2.1 Open Boundary Condition (OBC) Bare Coulomb (`hamiltonian.py`)
Given electron-atom distances $r_{iI} = \|\mathbf{r}_i - \mathbf{R}_I\|_2$ (`r_ae` shape $(N_e, N_a, 1)$) and electron-electron distances $r_{ij} = \|\mathbf{r}_i - \mathbf{r}_j\|_2$ (`r_ee` shape $(N_e, N_e, 1)$):
$$V_{ee} = \sum_{0 \le i < j < N_e} \frac{1}{r_{ij}}, \qquad V_{eI} = -\sum_{i=0}^{N_e-1}\sum_{I=0}^{N_a-1} \frac{Z_{\mathrm{eff}, I}}{r_{iI}}, \qquad V_{II} = \sum_{0 \le I < J < N_a} \frac{Z_{\mathrm{eff}, I} Z_{\mathrm{eff}, J}}{\|\mathbf{R}_I - \mathbf{R}_J\|_2}.$$
$$V_{\mathrm{OBC}} = V_{ee} + V_{eI} + V_{II}.$$

### 2.2 Lattice Conventions, LLL Basis Reduction & Closed-Form Box-QP Pruning
- **Column-Vector Lattice Matrix**: $A = [\mathbf{a}_1 \mid \dots \mid \mathbf{a}_d] \in \mathbb{R}^{d\times d}$ ($d \in \{2, 3\}$), cell volume $\Omega = |\det A|$, reciprocal matrix $B = 2\pi A^{-1}$ (rows of $B$ are reciprocal primitive vectors $\mathbf{b}_a^\top$, so $\mathbf{G}_{\mathbf{m}} = \mathbf{m}^\top B = B^\top \mathbf{m}$ for $\mathbf{m} \in \mathbb{Z}^d$, and real-space lattice vectors are $\mathbf{L}_{\mathbf{n}} = A\mathbf{n}$ for $\mathbf{n} \in \mathbb{Z}^d$).
- **Symmetric Centered-Cell Reduction (`reduce_to_centered_cell`)**:
  $$\mathbf{s} = A^{-1}\mathbf{x} = \frac{1}{2\pi} B\mathbf{x}, \qquad \mathbf{x}_{\mathrm{red}} = A\bigl(\mathbf{s} - \operatorname{round}(\mathbf{s})\bigr), \quad \mathbf{s} - \operatorname{round}(\mathbf{s}) \in [-0.5, 0.5]^d.$$
- **AD-Safe Euclidean Norm (`_safe_norm_and_sq` / `_safe_euclidean_norm`)**:
  $$s = \|\mathbf{v}\|_2^2, \quad \varepsilon = \begin{cases} 10^{-30}, & \text{float64}, \\ 10^{-24}, & \text{float32}, \end{cases} \quad r = \begin{cases} \sqrt{s}, & s > \varepsilon, \\ 0, & s \le \varepsilon \end{cases} \quad (\text{branch-free double-\texttt{where} so }\nabla_{\mathbf{v}}r\big|_{\mathbf{v}=\mathbf{0}} = \mathbf{0}).$$
- **Exact 2D/3D LLL Basis Reduction (`lll_reduce_basis`, $\delta = 0.75$)**:
  - Finds integer unimodular $U \in \mathrm{SL}(d, \mathbb{Z})$ ($\det U = +1$) via iterative Gram-Schmidt orthogonalization ($\mu_{k,j} = \frac{\mathbf{b}_k \cdot \mathbf{b}_j^*}{\|\mathbf{b}_j^*\|^2}$), nearest-integer size reduction ($\mathbf{b}_k \leftarrow \mathbf{b}_k - \lfloor \mu_{k,j} \rceil \mathbf{b}_j$), and Lovász condition $\|\mathbf{b}_k^*\|^2 \ge (\delta - \mu_{k, k-1}^2)\|\mathbf{b}_{k-1}^*\|^2$ (max 256 steps).
  - Enforces $\det U = +1$ by negating the last column of $U$ if $\det U = -1$, and recomputes $A_{\mathrm{LLL}} = A U$ directly from $A$ and integer $U$ (if $U = I_d$, returns `lat` unchanged).
- **Exact Closed-Form Box-QP Lattice Shift Pruning (`compute_pbc_lattice_shifts`)**:
  - Goal: find **all** integer shifts $\mathbf{n} \in \mathbb{Z}^d$ such that $\min_{\mathbf{s} \in [-0.5, 0.5]^d} \|A(\mathbf{s} + \mathbf{n})\|_2 \le R_{\mathrm{cut}}$.
  - Initial exact bounding box: perpendicular plane spacing $d_{\perp, a} = 1 / \|(A^{-1})_{a,:}\|_2$, $M_a = \lfloor R_{\mathrm{cut}} / d_{\perp, a} + 0.5 \rfloor$, $\mathbf{n} \in \prod_{a=1}^d [-M_a, M_a]$.
  - With SPD Gram matrix $G = A^\top A$ and box $[\boldsymbol{\ell}, \mathbf{u}] = [\mathbf{n} - 0.5, \mathbf{n} + 0.5]$, the global minimum $d_{\min}^2(\mathbf{n}) = \min_{\mathbf{y} \in [\boldsymbol{\ell}, \mathbf{u}]} \mathbf{y}^\top G \mathbf{y}$ is evaluated in closed form:
    1. **Interior**: $d_{\min}^2 = 0$ iff $\mathbf{0} \in [\boldsymbol{\ell}, \mathbf{u}]$ ($\mathbf{n} = \mathbf{0}$).
    2. **Six 2D faces ($d=3$)**: for each fixed coordinate $i \in \{0,1,2\}$, remaining indices $f = \{0,1,2\}\setminus\{i\}$, and boundary $y_i \in \{\ell_i, u_i\}$, solve $2\times 2$ system $G_{ff}\mathbf{y}_f = -G_{fi} y_i$; if $\mathbf{y}_f \in [\boldsymbol{\ell}_f, \mathbf{u}_f]$, update $d_{\min}^2 \leftarrow \min(d_{\min}^2, \mathbf{y}^\top G \mathbf{y})$.
    3. **Clamped 1D edges ($12$ edges in 3D, $4$ edges in 2D, covering all corners)**: for each free index $f$ and fixed indices $(a,b)$ on boundaries, clamp $y_f = \operatorname{clip}\bigl(-(G_{fa} y_a + G_{fb} y_b)/G_{ff}, \ell_f, u_f\bigr)$ (in 2D: $\operatorname{clip}(-(G_{fa} y_a)/G_{ff}, \ell_f, u_f)$) and update $d_{\min}^2 \leftarrow \min(d_{\min}^2, \mathbf{y}^\top G \mathbf{y})$.
  - Prunes shifts to $d_{\min}^2 \le (R_{\mathrm{cut}} + 10^{-12})^2$, stable-sorted ascending by $d_{\min}^2$ ($\mathbf{n} = \mathbf{0}$ is guaranteed first).

### 2.3 Ewald Plan, N-Aware Optimal $\gamma$, and Half-Space Reciprocal Vectors (`pbc/ewald.py`)
- **Base Splitting Parameter**:
  $$\gamma_{\mathrm{base}} = \begin{cases} 2.4 / \Omega^{1/2}, & d = 2, \\ 2.8 / \Omega^{1/3}, & d = 3. \end{cases}$$
- **Convergence Mode Selection**:
  - **Converged mode** (`truncation_limit >= 5` or `ewald_tol != None` or `gamma != None`):
    - Lattice is LLL-reduced: $A_{\mathrm{plan}} = A_{\mathrm{LLL}}$, $B_{\mathrm{plan}} = 2\pi A_{\mathrm{plan}}^{-1}$.
    - Effective tolerance:
      $$\tau_{\mathrm{ew}} = \begin{cases} \text{ewald\_tol}, & \text{explicit}, \\ \max\bigl(10^{-15},\; 10^{-13} / \max(1, N_e + N_a)\bigr), & \text{float64 or truncation\_limit} \ge 6, \\ 10^{-12}, & \text{float32 default}. \end{cases}$$
    - Real-space Ewald radius $r_{\mathrm{ew}}(\gamma)$: 25 fixed-point steps starting from $6/\gamma$:
      $$r_{\mathrm{ew}} \leftarrow \frac{1}{\gamma}\sqrt{\max\left(1,\; \ln\max\left(\frac{1}{\tau_{\mathrm{ew}}\max(r_{\mathrm{ew}}, 0.1)},\; 10\right)\right)}.$$
    - Half-space reciprocal vectors $\mathcal{G}_+$ (`compute_pbc_reciprocal_vectors`):
      - Solve $G_{\max}$ via 12 fixed-point steps:
        - 3D: $G^2 \leftarrow \max\bigl(4\gamma^2 \ln\max(\frac{4\pi}{\Omega \tau_{\mathrm{ew}} G^2}, 1),\; 4\gamma^2\bigr)$, $G_{\max} = \sqrt{G^2}$.
        - 2D: $G_{\max} \leftarrow \max\bigl(2\gamma\sqrt{\ln\max(\frac{2\pi}{\Omega \tau_{\mathrm{ew}} G_{\max}}, 1)},\; 2\gamma\bigr)$.
      - Bounding box $m_a = \lceil G_{\max} \|\mathbf{a}_a\|_2 / (2\pi) \rceil$, $\mathbf{m} \in \prod_{a=1}^d [-m_a, m_a]$.
      - **Canonical half-space filter** (represents each $\pm\mathbf{G}$ pair once):
        - 3D: $(m_0 > 0) \lor (m_0 = 0 \land m_1 > 0) \lor (m_0 = 0 \land m_1 = 0 \land m_2 > 0)$.
        - 2D: $(m_0 > 0) \lor (m_0 = 0 \land m_1 > 0)$.
      - Reciprocal vectors $\mathbf{G} = \mathbf{m}^\top B_{\mathrm{plan}}$ ($G = \|\mathbf{G}\|_2$) and **pair-doubled weights**:
        $$w(\mathbf{G}) = \begin{cases} \dfrac{4\pi}{\Omega} \dfrac{\exp(-G^2 / (4\gamma^2))}{G^2}, & d = 3, \\[8pt] \dfrac{2\pi}{\Omega} \dfrac{\operatorname{erfc}(G / (2\gamma))}{G}, & d = 2, \end{cases}$$
        filtered to $w(\mathbf{G}) > \tau_{\mathrm{ew}}$.
    - **N-Aware Optimal $\gamma$ Selection** (when `gamma is None` and $N_{\mathrm{tot}} = N_e + N_a > 0$; for neutral cells with `n_electrons=None`, infers $N_e = \max(\operatorname{round}(\sum Z_{\mathrm{eff}}), 1)$):
      - Let $P_{\mathrm{real}} = \frac{1}{2}N_{\mathrm{tot}}\max(N_{\mathrm{tot}}-1, 1)$, $\alpha_{\mathrm{recip}} = 4.5$, $\gamma_{\mathrm{an}} = \gamma_{\mathrm{base}}\max\bigl(1, (P_{\mathrm{real}} / (\alpha_{\mathrm{recip}} N_{\mathrm{tot}}))^{1/(2d)}\bigr)$.
      - Evaluates 15 log-spaced candidates on $[0.70\gamma_{\mathrm{base}},\; \min(3.5\gamma_{\mathrm{base}}, \max(2.0\gamma_{\mathrm{base}}, 1.7\gamma_{\mathrm{an}}))] \cup \{\gamma_{\mathrm{base}}\}$ and picks $\gamma$ minimizing:
        $$\operatorname{Cost}(\gamma) = P_{\mathrm{real}}\,|\mathcal{L}_{\mathrm{ew}}(\gamma)| + 4.5\,N_{\mathrm{tot}}\,|\mathcal{G}_+(\gamma)|.$$
  - **Explicit small-cube mode** (`truncation_limit < 5` with `ewald_tol=None, gamma=None`): keeps unreduced $A$, $\gamma = \gamma_{\mathrm{base}}$, exact integer cube $[-L, L]^d$ for $\mathcal{L}_{\mathrm{ew}}$ and $\mathcal{G}_+$.

### 2.4 Exact 5-Term Ewald Energy & Disjoint 3-Set Local Fusion (`_eval_ewald_and_local_core`)
Constant plan scalars:
$$g_0 = \begin{cases} \dfrac{\pi}{\Omega \gamma^2}, & d = 3, \\[6pt] \dfrac{2\sqrt{\pi}}{\Omega \gamma}, & d = 2, \end{cases} \qquad M_{\mathrm{real}} = \sum_{\mathbf{L} \in \mathcal{L}_{\mathrm{ew}} \setminus \{\mathbf{0}\}} \frac{\operatorname{erfc}(\gamma \|\mathbf{L}\|_2)}{\|\mathbf{L}\|_2} - \frac{2\gamma}{\sqrt{\pi}}.$$

For each walker configuration:
1. **Reciprocal-Space Structure Factor + Neutralizing Background ($G = 0$)**:
   - Coordinates used for phases $\mathbf{p}_e = X_e G_+^\top \in \mathbb{R}^{N_e \times N_{\mathcal{G}_+}}$, $\mathbf{p}_a = X_a G_+^\top \in \mathbb{R}^{N_a \times N_{\mathcal{G}_+}}$:
     - If absolute `positions` provided: $X_e = \mathbf{R}$, $X_a = \text{atoms}$.
     - Else if $N_a > 0$: relative to atom 0: $X_e = \text{ae}[:, 0, :]$, $X_a = \text{atoms} - \text{atoms}[0]$.
     - Else (jellium / HEG, $N_a = 0$): relative to electron 0: $X_e = \text{ee}[:, 0, :]$.
   - Real structure factors:
     $$S_{e,\mathrm{re}} = \sum_{i=1}^{N_e} \cos(\mathbf{p}_{e,i}), \quad S_{e,\mathrm{im}} = \sum_{i=1}^{N_e} \sin(\mathbf{p}_{e,i}), \quad S_{I,\mathrm{re}} = \sum_{I=1}^{N_a} Z_{\mathrm{eff},I}\cos(\mathbf{p}_{a,I}), \quad S_{I,\mathrm{im}} = \sum_{I=1}^{N_a} Z_{\mathrm{eff},I}\sin(\mathbf{p}_{a,I}),$$
     $$Q_{\mathrm{net}} = \sum_{I=1}^{N_a} Z_{\mathrm{eff},I} - N_e, \qquad E_{\mathrm{recip}} = \sum_{\mathbf{G} \in \mathcal{G}_+} w(\mathbf{G})\bigl[(S_{I,\mathrm{re}} - S_{e,\mathrm{re}})^2 + (S_{I,\mathrm{im}} - S_{e,\mathrm{im}})^2\bigr] - \frac{1}{2} g_0 Q_{\mathrm{net}}^2.$$
2. **Madelung Self-Energy**:
   $$E_{\mathrm{self}} = \frac{1}{2}\left(N_e + \sum_{I=1}^{N_a} Z_{\mathrm{eff},I}^2\right) M_{\mathrm{real}}.$$
3. **Real-Space Electron-Electron ($0 \le i < j < N_e$)**:
   $$\mathbf{d}_{ij} = \operatorname{reduce}(\mathbf{r}_i - \mathbf{r}_j,\; A_{\mathrm{plan}}, B_{\mathrm{plan}}), \qquad E_{ee,\mathrm{real}} = \sum_{0 \le i < j < N_e} \sum_{\mathbf{L} \in \mathcal{L}_{\mathrm{ew}}} \frac{\operatorname{erfc}(\gamma \|\mathbf{d}_{ij} + \mathbf{L}\|_2)}{\|\mathbf{d}_{ij} + \mathbf{L}\|_2}.$$
4. **Real-Space Ion-Ion ($0 \le I < J < N_a$)**:
   $$\mathbf{D}_{IJ} = \operatorname{reduce}(\mathbf{R}_I - \mathbf{R}_J,\; A_{\mathrm{plan}}, B_{\mathrm{plan}}), \qquad E_{II,\mathrm{real}} = \sum_{0 \le I < J < N_a} Z_{\mathrm{eff},I} Z_{\mathrm{eff},J} \sum_{\mathbf{L} \in \mathcal{L}_{\mathrm{ew}}} \frac{\operatorname{erfc}(\gamma \|\mathbf{D}_{IJ} + \mathbf{L}\|_2)}{\|\mathbf{D}_{IJ} + \mathbf{L}\|_2}.$$
5. **Real-Space Electron-Ion + Fused Local Potentials**:
   - Let $\mathbf{d}_{iI,\mathrm{red}} = \operatorname{reduce}(\mathbf{r}_i - \mathbf{R}_I,\; A_{\mathrm{plan}}, B_{\mathrm{plan}})$.
   - Atoms are partitioned into **strictly disjoint** subsets (overlap raises `ValueError`):
     - **4a. All-electron atoms** ($I \notin \text{ECP\_loc} \cup \text{Hooks}$):
       $$E_{ae,\mathrm{AE}} = -\sum_{i, I \in \mathrm{AE}} \sum_{\mathbf{L} \in \mathcal{L}_{\mathrm{ew}}} Z_{\mathrm{eff}, I}\frac{\operatorname{erfc}(\gamma r_{iI\mathbf{L}})}{r_{iI\mathbf{L}}}.$$
     - **4b. Semi-local `LocalECPTable` atoms** (shifts $\mathcal{L}_{\mathrm{loc}}$ for $\max_I r_{\mathrm{cut,loc},I}$ partitioned vs $\mathcal{L}_{\mathrm{ew}}$ into $\mathcal{S}_{\mathrm{common}} = \mathcal{L}_{\mathrm{ew}} \cap \mathcal{L}_{\mathrm{loc}}$, $\mathcal{S}_{\mathrm{ew\_only}} = \mathcal{L}_{\mathrm{ew}} \setminus \mathcal{L}_{\mathrm{loc}}$, $\mathcal{S}_{\mathrm{loc\_only}} = \mathcal{L}_{\mathrm{loc}} \setminus \mathcal{L}_{\mathrm{ew}}$):
       - On $\mathcal{S}_{\mathrm{common}}$: `eval_pbc_ewald_and_local_species` (exact cancellation-free $-Z_{\mathrm{eff}}\operatorname{erfc}(\gamma r)/r + U_{\mathrm{loc}}(r)$, §3.2).
       - On $\mathcal{S}_{\mathrm{ew\_only}}$: $-Z_{\mathrm{eff},I}\operatorname{erfc}(\gamma r)/r$.
       - On $\mathcal{S}_{\mathrm{loc\_only}}$: $U_{I,\mathrm{loc}}(r)$.
     - **4c. `ExtraAELocalHook` instances** (tabulated PH `PHLocalEwaldHook` and `erf`-screened Gen-PH `GenErfLocalSpeciesGroup`, each partitioned with its own $r_{\mathrm{cut}}$ into $(\mathcal{H}_{\mathrm{common}}, \mathcal{H}_{\mathrm{ew\_only}}, \mathcal{H}_{\mathrm{loc\_only}})$):
       - On $\mathcal{H}_{\mathrm{common}}$: `hook.eval_fused(r, r2, gamma)`.
       - On $\mathcal{H}_{\mathrm{ew\_only}}$: $-Z_{\mathrm{eff},I}\operatorname{erfc}(\gamma r)/r$.
       - On $\mathcal{H}_{\mathrm{loc\_only}}$: `hook.eval_local_only(r, r2)`.

Total PBC potential: $V_{\mathrm{PBC}} = E_{\mathrm{recip}} + E_{\mathrm{self}} + E_{ee,\mathrm{real}} + E_{II,\mathrm{real}} + E_{ae,\mathrm{real}}$.
In `pbc/hamiltonian.py`, `ae` is reduced once to `ae_red` using `ewald_plan.lat` / `ewald_plan.rec` and reused by both `potential_energy` (`ae_red_is_lll=True`) and `pp_nonlocal`.

---

## 3. Effective Core Potentials: Local Cusp Cancellation & Nonlocal Spherical Quadrature (`pseudopotential.py`, `utils/pseudopotential.py`)

### 3.1 Radial Gaussian ECP Representation & Exact Cutoff Solver
Each ECP element specifies `n_core` removed core electrons ($Z_{\mathrm{eff}} = Z - n_{\mathrm{core}}$) and radial channels $l \in \{-1, 0, 1, \dots, l_{\max}\}$:
$$U_{I, l}(r) = \sum_{k=1}^{K_{I,l}} A_{I,l,k}\, r^{n_{I,l,k} - 2} \exp\bigl(-B_{I,l,k} r^2\bigr), \qquad B_{I,l,k} > 0, \; n_{I,l,k} \in \mathbb{Z}_{\ge 0},$$
where $l = -1$ is the local potential $U_{I,\mathrm{loc}}(r)$ and $l \ge 0$ are nonlocal radial projectors $V_{I,l}(r)$ (`n_channels` $= L_{\max} = 1 + \max l_{\mathrm{nl}}$; `atom_l_max[a]` records each atom's actual max nonzero $l$).
- Spin-orbit PySCF ECP entries (`[B, A_scalar, A_so]` 3-tuples, e.g. `crenbl`/`crenbs`) use `term[1]` ($A_{\mathrm{scalar}}$).
- **Analytic Cutoff Radius (`_solve_primitive_cutoff`, `_solve_channel_cutoff`)**:
  - For a channel with $M$ nonzero primitives and scale factor $S$ ($S = 1$ for $l=-1$ with `local_cutoff_tol = 1e-12`; $S = 2l+1$ for $l\ge 0$ with `cutoff_tol`, or $10^{-12}$ when `cutoff_tol == 0`), each primitive solves $|A| r^{n-2} e^{-B r^2} = v_{\mathrm{tol}} / (M \cdot S)$:
    - Let $p = n - 2$. If $p > 0$, check peak $r_{\mathrm{peak}} = \sqrt{p / (2B)}$; if peak $\le \tau$, return $0$; else $lo = r_{\mathrm{peak}}$. If $p \le 0$, $lo = 10^{-12}$ (if $p=0$ and $|A|e^{-B\cdot lo^2} \le \tau$, return $0$).
    - Double $hi = \max(2\,lo, 1)$ until value $\le \tau$ (up to $10^6$), then bisect 56 iterations.

### 3.2 Cancellation-Free Local ECP + Coulomb Evaluation (`LocalECPSpeciesGroup`)
Atoms with identical local ECP parameters are grouped into `LocalECPSpeciesGroup` with duplicate exponents $B$ merged in `float64`:
$$Z_{\mathrm{res}} = Z_{\mathrm{eff}} - \sum_{k:\,n_k=1} A_k, \qquad \Delta_{\mathrm{lin}} = \sum_{k:\,n_k=3} A_k - \sum_{k:\,n_k=1} A_k B_k.$$
(Zeroed if $|Z_{\mathrm{res}}| < 10^{-12}\max(1, Z_{\mathrm{eff}})$ and $|\Delta_{\mathrm{lin}}| \le 10^{-15}\max(1, |\sum A_3|)$; both are identically $0$ on cusp-free ccECP and BFD!)

Let $x = B r^2$, threshold $x_{\mathrm{thr}} = 0.25$ (`float64`) or $0.4$ (`float32`), Horner order $M = 12$ (`float64`) or $7$ (`float32`), and $e = \exp(-B r^2)$ (computed **once** per unique exponent $B$):
- $\displaystyle \frac{\phi(r; B)}{r} \equiv \frac{e^{-B r^2}(1 + B r^2) - 1}{r} = \begin{cases} -B^2 r^3 \sum_{k=0}^{M-1} \frac{(-1)^k (k+1)}{(k+2)!} x^k, & x < x_{\mathrm{thr}}, \\ \bigl(e(1 + x) - 1\bigr)/r, & x \ge x_{\mathrm{thr}}. \end{cases}$
- $\displaystyle \frac{\psi_1(r; B)}{r} \equiv \frac{e^{-B r^2} - 1 + B r^2}{r} = \begin{cases} B^2 r^3 \sum_{k=0}^{M-1} \frac{(-1)^k}{(k+2)!} x^k, & x < x_{\mathrm{thr}}, \\ (e - 1 + x)/r, & x \ge x_{\mathrm{thr}}. \end{cases}$
- $\displaystyle r\operatorname{expm1}(-B r^2) = \begin{cases} -B r^3 \sum_{k=0}^{M-1} \frac{(-1)^k}{(k+1)!} x^k, & x < x_{\mathrm{thr}}, \\ r(e - 1), & x \ge x_{\mathrm{thr}}. \end{cases}$
- $\displaystyle \frac{\operatorname{expm1}(-B r^2)}{r} = \begin{cases} -B r \sum_{k=0}^{M-1} \frac{(-1)^k}{(k+1)!} x^k, & x < x_{\mathrm{thr}}, \\ (e - 1)/r, & x \ge x_{\mathrm{thr}}. \end{cases}$
- $\displaystyle \frac{\operatorname{erf}(\gamma r)}{r} = \begin{cases} \frac{2\gamma}{\sqrt{\pi}} \sum_{m=0}^{M-1} \frac{(-1)^m}{m!(2m+1)} (\gamma^2 r^2)^m, & \gamma^2 r^2 < 0.25, \\ \operatorname{erf}(\gamma r) / r, & \gamma^2 r^2 \ge 0.25. \end{cases}$

**OBC Combined $-Z_{\mathrm{eff}}/r + U_{\mathrm{loc}}(r)$ (`eval_coulomb_and_local_ecp`)**:
- Residual $-Z_{\mathrm{res}} / \max(r, r_{\min})$ ($r_{\min} = 10^{-12}$ f64, $10^{-7}$ f32) if $Z_{\mathrm{res}} \ne 0$.
- If `has_cusp_cancel` ($\sum A_1 \ne 0$ and $\sum A_3 \ne 0$), define small-radius mask $B_{\mathrm{cusp},\max} r^2 < x_{\mathrm{thr}}$:
  - Small-$r$ branch: $\Delta_{\mathrm{lin}} r + \sum_B \bigl[c_1 \frac{\phi(r;B)}{r} + (c_3 - c_1 B)\, r\operatorname{expm1}(-B r^2)\bigr]$ (or $c_1\frac{\psi_1}{r}$ / $c_3 r\operatorname{expm1}(-B r^2)$ when $B$ has only $n=1$ or only $n=3$).
  - Large-$r$ branch: $\sum_B \bigl[c_1 \frac{e - 1}{r} + c_3 r e\bigr]$.
- Plus $n = 2$ ($c_2 e$), $n \ge 4$ ($c_n r^{n-2} e$ via binary squaring), $n = 0$ ($c_0 e / r_{\mathrm{safe}}^2$).
- **PBC Fused $-Z_{\mathrm{eff}}\operatorname{erfc}(\gamma r)/r + U_{\mathrm{loc}}(r)$ (`eval_pbc_ewald_and_local_species`)**:
  - Uses identity $-\sum A_1 \frac{\operatorname{erfc}(\gamma r)}{r} + \sum \frac{c_1 e^{-B r^2}}{r} = (\sum A_1)\frac{\operatorname{erf}(\gamma r)}{r} + \sum c_1 \frac{e^{-B r^2} - 1}{r}$:
  - Small-$r$ ($\gamma r < 0.5$ and $B_{\mathrm{cusp},\max} r^2 < x_{\mathrm{thr}}$): $-Z_{\mathrm{res}}\frac{\operatorname{erfc}(\gamma r_{\mathrm{safe}})}{r_{\mathrm{safe}}} + (\sum A_1)\frac{\operatorname{erf}(\gamma r)}{r} + \text{cusp\_small}(r)$.
  - Large-$r$: $-Z_{\mathrm{res}}\frac{\operatorname{erfc}(\gamma r_{\mathrm{safe}})}{r_{\mathrm{safe}}} - (\sum A_1)\frac{\operatorname{erfc}(\gamma r_{\mathrm{safe}})}{r_{\mathrm{safe}}} + \sum_B \bigl(\frac{c_1}{r_{\mathrm{safe}}} + c_3 r\bigr)e$.
- **Float32 Summation Guard (`_compensated_sum_2d`)**: for `float32` arrays with $N_e > 32$ and total elements $\ge 256$, sums rows first and reduces the 1D row-sums with a Dekker-Knuth TwoSum halving tree.

### 3.3 Nonlocal ECP Projection, Spherical Quadrature Library & Rotation Sampling
For each active pair $c = (i, I, \mathbf{L})$ with displacement $\mathbf{d}_c = \mathbf{r}_i - (\mathbf{R}_I - \mathbf{L})$ (`ae_nl`, reduced into LLL cell + periodic shift $\mathbf{L}$ in PBC), distance $r_c = \|\mathbf{d}_c\|_2$, and safe unit vector $\hat{\mathbf{r}}_c = \mathbf{d}_c / r_c$ (fallback $[0, 0, 1]^\top$ if $r_c \le \varepsilon$):

1. **Exact Haar-Uniform $\mathrm{SO}(3)$ Rotation (`sample_so3_rotations`, Shoemake 1992)**:
   - Seed per-pair key via `fold_in(walker_key, orig_pair_id)` where `orig_pair_id = e_idx * N_atom_img + atom_img_idx`.
   - Draw $\mathbf{q} \sim \mathcal{N}(\mathbf{0}, I_4)$, normalize $\hat{\mathbf{q}} = (q_w, q_x, q_y, q_z) = \mathbf{q}/\|\mathbf{q}\|_2$ (fallback $(1,0,0,0)$ if $\|\mathbf{q}\|_2^2 \le \varepsilon$):
     $$Q(\hat{\mathbf{q}}) = \begin{bmatrix}
     1 - 2(q_y^2 + q_z^2) & 2(q_x q_y - q_w q_z) & 2(q_x q_z + q_w q_y) \\
     2(q_x q_y + q_w q_z) & 1 - 2(q_x^2 + q_z^2) & 2(q_y q_z - q_w q_x) \\
     2(q_x q_z - q_w q_y) & 2(q_y q_z + q_w q_x) & 1 - 2(q_x^2 + q_y^2)
     \end{bmatrix} \in \mathrm{SO}(3).$$
2. **Rotated Quadrature Nodes & Moved Electron Coordinates**:
   $$\mathbf{u}_{c,q}' = Q_c \mathbf{u}_q, \qquad \cos\theta_{c,q} = \operatorname{clip}(\hat{\mathbf{r}}_c \cdot \mathbf{u}_{c,q}', -1, 1), \qquad \mathbf{r}_{i, (c,q)}' = \mathbf{r}_i + \bigl(r_c \mathbf{u}_{c,q}' - \mathbf{d}_c\bigr) \quad (q = 1, \dots, N_q).$$
3. **Channel-Fused Bonnet Kernel (`eval_legendre_fused_kernel`)**:
   $$K_{c,q} = w_q \sum_{l=0}^{L_{\max}-1} (2l+1)\, V_{c,l}(r_c)\, P_l(\cos\theta_{c,q}), \qquad P_0(x)=1,\; P_1(x)=x,\; P_l(x) = \frac{(2l-1)x P_{l-1}(x) - (l-1)P_{l-2}(x)}{l}.$$
4. **Verified Spherical Quadrature Rules (`utils/pseudopotential.py`, $\sum_q w_q = 1$)**:

| Canonical Name | $N_q$ | Exact Degree | Symmetry | All $w_q > 0$ | Construction / Notes |
|---|---:|---:|---|---|---|
| `antipodal-2` | 2 | 1 | Antipodal | Yes | $\pm\hat{\mathbf{z}}$, $w = 1/2$ |
| `tetrahedron-4` | 4 | 2 | Chiral $T_d$ | Yes | $(\pm 1, \pm 1, \pm 1)/\sqrt{3}$ (even parity), $w = 1/4$ |
| `lebedev-6` | 6 | 3 | $O_h$ | Yes | Octahedron $A_1$, $w = 1/6$ |
| `icosahedron-12` | 12 | 5 | $I_h$ | Yes | Regular icosahedron $(0, \pm 1, \pm\varphi)/\sqrt{1+\varphi^2}$, $w = 1/12$ (legacy `quad_degree=4`) |
| `lebedev-14` | 14 | 5 | $O_h$ | Yes | $A_1 (1/15) + A_3 (3/40)$ |
| `octahedral-18` | 18 | 5 | $O_h$ | Yes | Mitas-18: $A_1 (1/30) + A_2 (1/15)$ |
| `spherical-24` | 24 | 7 | Chiral $O$ | Yes | McLaren snub cube orbit of $(0.86624681810782056, 0.42251865376111147, 0.2666354015167049)$, $w = 1/24$ |
| `lebedev-26` | 26 | 7 | $O_h$ | Yes | $A_1 (1/21) + A_2 (4/105) + A_3 (9/280)$ |
| `icosahedral-32` | 32 | 9 | $I_h$ | Yes | 12 ico ($5/168$) + 20 dual dodecahedron ($9/280$) |
| `lebedev-38` | 38 | 9 | $O_h$ | Yes | $A_1 + A_3 + PQ(p=0.88807383397711526)$ |
| `lebedev-50` | 50 | 11 | $O_h$ | Yes | $A_1 + A_2 + A_3 + (3/\sqrt{11}, 1/\sqrt{11}, 1/\sqrt{11})$ |
| `icosahedral-62` | 62 | 11 | $I_h$ | Yes | 12 ico + 20 dod + 30 edge midpoints |
| `icosahedral-72` | 72 | 14 | Chiral $I$ | Yes | McLaren 72: 12 ico ($25/2016$) + 60 $I$-orbit ($143/10080$) |
| `lebedev-74` | 74 | 13 | $O_h$ | **No** | Has negative $A_3$ weight $-0.029586038961038959$ |
| `lebedev-86` | 86 | 15 | $O_h$ | Yes | $A_1 + A_3 + PQ + 2\times UUV$ |
| `icosahedral-92` | 92 | 15 | $I_h$ | Yes | 12 ico + 20 dod + 60 mirror $I_h$ orbit |
| `lebedev-110` | 110 | 17 | $O_h$ | Yes | $A_1 + A_3 + PQ + 3\times UUV$ |
| `lebedev-146`..`5810` | 146..5810 | 19..131 | $O_h$ | Yes (exc. 230, 266) | Higher-order Lebedev tables |

- **Per-Atom `'auto'` Core Routing**: `l_max <= 2 -> icosahedron-12`, `l_max == 3 -> spherical-24`, `l_max >= 4 -> icosahedral-32`.
- **2-Tier Radial-Adaptive Quadrature (`adaptive_quad = True`)**: pair magnitude $W_c = \max_{0 \le l < L_{\max}} (2l+1)|V_{c,l}(r_c)|$. Core pairs with $W_c > \max(\text{adaptive\_v\_threshold}, \text{cutoff\_tol})$ use the atom's core rule; outer pairs use `outer_quad_rule` (default `'lebedev-6'`).

### 3.4 Wavefunction Ratios, `expm1` Centering, Russian Roulette, Phase CV & Compaction (`PPOptions`)
1. **Overflow-Guarded Centered Ratio (`_compute_ratio_terms`, `_compute_ratio_from_deltas`)**:
   - Clip $\Delta\ell = \operatorname{clip}(\ell_{\mathrm{num}} - \ell_{\mathrm{denom}}, -\Delta\ell_{\max}, +\Delta\ell_{\max})$ where $\Delta\ell_{\max} = \text{log\_ratio\_clip}$ or $80.0$ (`float32`) / $700.0$ (`float64`).
   - When `centered = use_expm1_centering and (use_phase_cv or rule.degree >= L_max - 1)`, computes $\rho_{c,q} = \Psi(\mathbf{R}_{c,q}')/\Psi(\mathbf{R}) - 1$:
     - Real: $\operatorname{expm1}(\Delta\ell)$ if $s's > 0$; $-1 - \exp(\Delta\ell)$ if $s's < 0$; $-1$ if numerator is node/non-finite.
     - Complex ($\Delta\phi = \phi_{\mathrm{num}} - \phi_{\mathrm{denom}}$): $\bigl[\operatorname{expm1}(\Delta\ell)\cos\Delta\phi - 2\sin^2(\tfrac{1}{2}\Delta\phi)\bigr] + i\exp(\Delta\ell)\sin\Delta\phi$ ($-1$ if non-finite).
     - Pair contribution: $V_{c,0}(r_c) + \sum_{q=1}^{N_q} K_{c,q}\,\rho_{c,q}$ (else uncentered $\sum_q K_{c,q} (\Psi_q/\Psi)$).
2. **Systematic Per-Walker Russian Roulette (`_apply_screening_and_rr_per_walker`, salt `0x5252554C`)**:
   - Active when `russian_roulette_tol = \tau_{\mathrm{RR}} > 0` and `compaction in ('while', 'batch_while')` (auto-disabled in `'scan'`/`'dense'`).
   - Core pairs ($W_p \ge \tau_{\mathrm{RR}}$) always survive with weight $1$. Weak tail pairs ($\text{cutoff\_tol} < W_p < \tau_{\mathrm{RR}}$) have survival probability $p_p = W_p / \tau_{\mathrm{RR}}$ (zeroed on non-tail entries before `cumsum` to preserve `float32` precision!).
   - Draw $u_0 \sim \mathrm{Uniform}[0, 1)$ from `fold_in(walker_key, 0x5252554C)`; tail pair $p$ survives iff $\lfloor C_p + u_0 \rfloor > \lfloor C_{p-1} + u_0 \rfloor$ where $C_p = \sum_{m \le p, m\in\mathrm{tail}} p_m$, with rescaled radial potential $\tilde{V}_{p,l} = V_{p,l}\cdot(\tau_{\mathrm{RR}} / W_p)$. Strictly zero bias at `cutoff_tol = 0.0`.
3. **Complex Rayleigh-Bessel Phase Control Variate (`_compute_phase_cv_correction`)**:
   - Active when `phase_control_variate = True`, `complex_output = True`, and `grad_phase` ($\nabla_{\mathbf{R}}\phi$) is available.
   - Clamped local wavevector $\mathbf{k}_{\mathrm{loc}} = r_c \nabla_{\mathbf{r}_i}\phi \cdot \min(1,\; 64 / \|r_c \nabla_{\mathbf{r}_i}\phi\|_2)$, $k = \|\mathbf{k}_{\mathrm{loc}}\|_2$, $\hat{\mathbf{k}} = \mathbf{k}_{\mathrm{loc}} / k$.
   - Control variate $C_{c,q} = \exp\bigl(i\,\mathbf{k}_{\mathrm{loc}}\cdot(\mathbf{u}_{c,q}' - \hat{\mathbf{r}}_c)\bigr)$ (`centered`: $C_{c,q} - 1 = -2\sin^2(\tfrac{1}{2}\delta\theta) + i\sin\delta\theta$ where $\delta\theta = \mathbf{k}_{\mathrm{loc}}\cdot\mathbf{u}_{c,q}' - \mathbf{k}_{\mathrm{loc}}\cdot\hat{\mathbf{r}}_c$).
   - Exact analytical spherical integral via spherical Bessel functions $j_l(k)$ (`sph_bessel_j_real`: Horner Taylor for $k < \max(2, L_{\max})$ with $M = \lceil 2 k_{\mathrm{thr}}\rceil + 8$ terms; upward recurrence $j_{l+1} = \frac{2l+1}{k} j_l - j_{l-1}$ from $j_0 = \frac{\sin k}{k}, j_1 = \frac{j_0 - \cos k}{k}$ for $k \ge \max(2, L_{\max})$):
     $$I_{\mathrm{CV}, c} = e^{-i\,\mathbf{k}_{\mathrm{loc}}\cdot\hat{\mathbf{r}}_c} \sum_{l=0}^{L_{\max}-1} (2l+1)\, i^l\, V_{c,l}(r_c)\, j_l(k)\, P_l(\hat{\mathbf{r}}_c \cdot \hat{\mathbf{k}}), \qquad V_{\mathrm{pair}, c} = I_{\mathrm{CV}, c} + \sum_{q=1}^{N_q} K_{c,q}\bigl[\text{ratio\_term}_{c,q} - \text{cv\_node}_{c,q}\bigr].$$
4. **Compaction Strategies & `SingleElectronRatioFn` Fast Hook**:
   - Optional top-$k$ pre-filter: `max_atoms_per_electron` keeps top-$k$ atom-images per electron by $W_{i,a}$.
   - O(P) prefix-sum compaction (`_compact_active_indices`) packs active flat indices $[0, \dots, N_{\mathrm{active}}-1]$ into ascending order:
     - `'while'`: per-walker dynamic loop over $\lceil N_{\mathrm{active}} / C_{\mathrm{pairs}} \rceil$ chunks ($C_{\mathrm{pairs}} = \max(1, \text{chunk\_size} // N_q)$).
     - `'batch_while'`: flattens all $B \cdot P_{\mathrm{walker}}$ pairs across the walker batch and runs a **2-stage coarse + fine drain** (`c_big = batch_chunk_size // N_q` with $0\%$ padding for $N_{\mathrm{active}} // c_{\mathrm{big}}$ chunks, followed by `c_small = batch_tail_chunk_size // N_q` for the remainder; auto-collapses to single-stage `c_small` if $B \le 32$ and $P_{\mathrm{tot}} \le 2 c_{\mathrm{big}}$).
     - `'scan'` / `'dense'`: fixed-trip loops for reverse-mode AD wrt electron positions.
   - **`SingleElectronRatioFn` Protocol**: `precompute(params, data)` / `precompute_batch(params, data)` caches invariant 2e streams and inverse Slater matrices $A^{-1}$ (plus optional `denom_sign, denom_log` via `get_denom`), and `eval_log_ratios_grouped[_batch](cache, [walker_idx,] elec_idx, new_pos (C, N_q, 3))` evaluates all $C \times N_q$ single-electron ratios via rank-1 Sherman-Morrison updates instead of full $N_e$-electron network calls.
   - `PPOptions.fast_exact()` preset: `quad_rule='auto', adaptive_quad=True, outer_quad_rule='lebedev-6', adaptive_v_threshold=0.1, cutoff_tol=0.0, local_cutoff_tol=1e-12, russian_roulette_tol=1e-2, compaction='batch_while', batch_chunk_size=2048, batch_tail_chunk_size=256`.

---

## 4. Position-Dependent Effective Mass Pseudo-Hamiltonians & Generalized ECP (`pseudo_hamiltonian.py`, `gen_ecp.py`, `tools/optimize_gen_ecp.py`)

### 4.1 Divergence-Form Kinetic Operator & Exact Normalization Convention
> **CRITICAL CONVENTION NOTE**: Writing the position-dependent effective mass operator in physics notation as $-\frac{1}{2}\sum_i \nabla_i \cdot \bigl(G_i(\mathbf{R}) \nabla_i\bigr) + V_{\mathrm{eff}}(\mathbf{R})$, FermiNet's `pseudo_hamiltonian.py` and `gen_ecp.py` define the per-electron tensor $M_i(\mathbf{R}) \equiv \frac{1}{2} G_i(\mathbf{R}) \in \mathbb{R}^{3\times 3}$ **already absorbing the factor of $1/2$**, so $M_i(\mathbf{R}) \to \frac{1}{2} I_3$ in vacuum ($r \to \infty$):

$$\hat{T}_{\mathrm{PH}} = -\sum_{i=1}^{N_e} \nabla_i \cdot \bigl(M_i(\mathbf{R}) \nabla_i\bigr) = \sum_{i=1}^{N_e}\Bigl[-\sum_{\alpha,\beta=1}^3 M_{i,\alpha\beta}(\mathbf{R})\,\partial_{i,\alpha}\partial_{i,\beta} + \mathbf{b}_i(\mathbf{R}) \cdot \nabla_i\Bigr],$$
where the **analytic divergence drift vector** is:
$$b_{i,\alpha}(\mathbf{R}) = -\sum_{\beta=1}^3 \frac{\partial M_{i,\alpha\beta}(\mathbf{R})}{\partial r_{i,\beta}} \qquad (\mathbf{b}_i = -\nabla_i \cdot M_i).$$

Applying $\hat{T}_{\mathrm{PH}}$ to $\Psi(\mathbf{R}) = \exp(\ell + i\phi)$ (with $\mathbf{g}_{r,i} = \nabla_i \ell$, $\mathbf{g}_{\mathrm{im},i} = \nabla_i \phi$, $\mathbf{g}_{c,i} = \mathbf{g}_{r,i} + i\mathbf{g}_{\mathrm{im},i}$, $H_{r,i} = \nabla_i \nabla_i^\top \ell$, $H_{c,i} = \nabla_i \nabla_i^\top (\ell + i\phi)$):
- **Real**:
  $$\frac{\hat{T}_{\mathrm{PH}}\Psi}{\Psi} = \sum_{i=1}^{N_e} \Bigl[-\operatorname{Tr}(M_i H_{r,i}) - \mathbf{g}_{r,i}^\top M_i \mathbf{g}_{r,i} + \mathbf{b}_i^\top \mathbf{g}_{r,i}\Bigr].$$
- **Complex**:
  $$\frac{\hat{T}_{\mathrm{PH}}\Psi}{\Psi} = \sum_{i=1}^{N_e} \Bigl[-\operatorname{Tr}(M_i H_{c,i}) - \mathbf{g}_{c,i}^\top M_i \mathbf{g}_{c,i} + \mathbf{b}_i^\top \mathbf{g}_{c,i}\Bigr].$$
- **Non-SPD Safety Contract**: if $M_i$ is not strictly positive definite ($\lambda_{\min}(M_i) \le 0$), both `'folx'` (via Cholesky) and `'standard'` (via explicit `eigvalsh(M_i) > 0` check) output `NaN` rather than silently corrupting energies.

### 4.2 Single-Pass Cholesky Forward-Laplacian Algorithm (`ph_kinetic_backend = 'folx'`)
For each electron $i \in \{1, \dots, N_e\}$:
1. Compute lower-triangular $3\times 3$ Cholesky factor $L_i L_i^\top = M_i$.
2. Solve triangular system $L_i \mathbf{u}_i = \mathbf{b}_i$ for $\mathbf{u}_i = L_i^{-1}\mathbf{b}_i \in \mathbb{R}^3$.
3. Define shifted coordinate map $\mathbf{R}(\mathbf{y}) = (\mathbf{r}_1 + L_1 \mathbf{y}_1, \dots, \mathbf{r}_{N_e} + L_{N_e} \mathbf{y}_{N_e})$ and evaluate forward-Laplacian of $\mathbf{y} \mapsto f(\mathbf{R}(\mathbf{y}))$ at $\mathbf{y} = \mathbf{0}$:
   - Transformed gradient: $\tilde{\mathbf{g}}_{r,i} = \nabla_{\mathbf{y}_i}\ell\big|_{\mathbf{y}=\mathbf{0}} = L_i^\top \mathbf{g}_{r,i}$ (and $\tilde{\mathbf{g}}_{\mathrm{im},i} = L_i^\top \mathbf{g}_{\mathrm{im},i}$).
   - Transformed Laplacian: $\Delta_{\mathbf{y}}\ell\big|_{\mathbf{y}=\mathbf{0}} = \sum_{i=1}^{N_e} \operatorname{Tr}(L_i^\top H_{r,i} L_i) = \sum_{i=1}^{N_e} \operatorname{Tr}(M_i H_{r,i})$.
   - Drift contraction with **zero extra gradient pass**: $\sum_i \mathbf{u}_i^\top \tilde{\mathbf{g}}_{r,i} = \sum_i (L_i^{-1}\mathbf{b}_i)^\top (L_i^\top \mathbf{g}_{r,i}) = \sum_i \mathbf{b}_i^\top \mathbf{g}_{r,i}$.
4. **Exact Kinetic Energy Formula (note NO $1/2$ factor here because $M_i = \frac{1}{2}I_3 + \Delta M_i$)**:
   - **Real**:
     $$T_{\mathrm{PH}} = -\bigl(\Delta_{\mathbf{y}}\ell + \|\tilde{\mathbf{g}}_r\|_2^2\bigr) + \mathbf{u} \cdot \tilde{\mathbf{g}}_r.$$
   - **Complex**:
     $$T_{\mathrm{PH}} = -\bigl(\Delta_{\mathbf{y}}\ell + \|\tilde{\mathbf{g}}_r\|_2^2\bigr) + \mathbf{u} \cdot \tilde{\mathbf{g}}_r - i\,\Delta_{\mathbf{y}}\phi + \|\tilde{\mathbf{g}}_{\mathrm{im}}\|_2^2 - 2i\,(\tilde{\mathbf{g}}_r \cdot \tilde{\mathbf{g}}_{\mathrm{im}}) + i\,(\mathbf{u} \cdot \tilde{\mathbf{g}}_{\mathrm{im}}).$$
   - If `need_grad_phase = True`, recovers $\nabla_{\mathbf{r}_i}\phi = L_i^{-\top}\tilde{\mathbf{g}}_{\mathrm{im}, i}$ via $3\times 3$ upper-triangular solve $L_i^\top \mathbf{g}_{\mathrm{im},i} = \tilde{\mathbf{g}}_{\mathrm{im},i}$.

*(Reference `'standard'` backend uses $3N_e$ JVP calls on `linearize(grad)` slicing the $3$-element block $(3e_i : 3e_i+3)$ and dotting with `mass[e_i, :, comp]`, matching `'folx'` to $< 10^{-12}$ in `float64`.)*

### 4.3 Tabulated $L^2$ Pseudo-Hamiltonian (`pseudo_hamiltonian.py`, `pp_type = 'ph'`)
- **Supported Elements (10 Ne-core elements, $N_{\mathrm{core}} = 10$)**:
  `Cr` ($Z_{\mathrm{val}}=14$), `Mn` ($15$), `Fe` ($16$), `Co` ($17$), `Ni` ($18$), `Cu` ($19$), `Zn` ($20$), `P` ($5$), `S` ($6$), `Cl` ($7$). (Pretraining maps `'ph'` to `'ccecp'` + `'ccecp-cc-pVDZ'`.)
- **Tangential Mass Tensor & Drift** ($\mathbf{d}_{ia\mathbf{L}} = \mathbf{r}_i - (\mathbf{R}_a - \mathbf{L})$, $r = \|\mathbf{d}\|_2$, **zero $1/r$ division**):
  $$M_i = \frac{1}{2}I_3 + \sum_{a \in \mathrm{PH}}\sum_{\mathbf{L} \in \mathcal{L}_{L^2}} v_{L^2, a}(r_{ia\mathbf{L}})\bigl(r_{ia\mathbf{L}}^2 I_3 - \mathbf{d}_{ia\mathbf{L}}\mathbf{d}_{ia\mathbf{L}}^\top\bigr), \qquad \mathbf{b}_i = \sum_{a \in \mathrm{PH}}\sum_{\mathbf{L} \in \mathcal{L}_{L^2}} 2\,v_{L^2, a}(r_{ia\mathbf{L}})\,\mathbf{d}_{ia\mathbf{L}}.$$
  - Eigenvalues on isolated atom $a$: radial $m_r(r) = \frac{1}{2}$, tangential $m_\perp(r) = \frac{1}{2} + r^2 v_{L^2,a}(r)$ (adds exact centrifugal energy $+l(l+1) v_{L^2,a}(r)$ to spherical harmonic $Y_{lm}$).
- **Embedded Table Decoding & Smooth $O(1)$ Catmull-Rom Spline (`_decode_all_rv_tables`, `_catmull_rom_eval`)**:
  - `_PH_BLOB_B85` Base85 $\to$ LZMA decompress $\to$ per-element `(loc_res, l2_rv)` reconstructed from 4 `int64` header values + `int32` 4th-differences divided by $10^{12}$ on uniform grid $r_k = k \Delta r$ ($\Delta r = 0.001$ Bohr, $N_{\mathrm{grid}} \le 10001$).
  - Converts $r V$ tables to smooth finite functions at $k \ge 1$: $\tilde{v}_{\mathrm{loc}}(r_k) = (\text{loc\_res}_k - Z_{\mathrm{val}})/r_k$, $v_{L^2}(r_k) = \text{l2\_rv}_k / r_k$; quadratic even-symmetry limit at $r = 0$:
    $$v(0) = \frac{4 v(\Delta r) - v(2\Delta r)}{3}.$$
  - Padded array `pad` of length $N_{\mathrm{grid}} + 3$: ghost index `pad[0] = v[1]` ($r = -\Delta r$ mirror so $v'(0) \equiv 0$), `pad[1 : 1+nk] = v`, and `v_loc_padded` extended beyond `nk` with $-Z_{\mathrm{val}}/r$.
  - **Catmull-Rom Cubic Interpolation**: $u = \operatorname{clip}(r / \Delta r, 0, N_{\mathrm{grid}} - 1 - 10^{-6})$, $i = \lfloor u \rfloor$ (`stop_gradient`), $t = u - i \in [0, 1)$, stencil $(p_0, p_1, p_2, p_3) = \text{pad}[sp, i : i+4]$:
    $$c_0 = p_1, \quad c_1 = \tfrac{1}{2}(p_2 - p_0), \quad c_2 = p_0 - \tfrac{5}{2}p_1 + 2 p_2 - \tfrac{1}{2}p_3, \quad c_3 = \tfrac{1}{2}(p_3 - p_0) + \tfrac{3}{2}(p_1 - p_2),$$
    $$S(r) = ((c_3 t + c_2)t + c_1)t + c_0.$$
  - Local potential: $\tilde{v}_{\mathrm{loc}}(r) = S_{\mathrm{loc}}(r)$ for $r < r_{\mathrm{cut,loc}}$ and $-Z_{\mathrm{val}}/r$ for $r \ge r_{\mathrm{cut,loc}}$; $v_{L^2}(r) = S_{L^2}(r)$ for $r < r_{\mathrm{cut},L^2}$ and $0$ outside.
  - **PBC `PHLocalEwaldHook`**:
    - On $\mathcal{S}_{\mathrm{common}}$: $\tilde{v}_{\mathrm{loc}}(r) + Z_{\mathrm{val}}\frac{\operatorname{erf}(\gamma r)}{r}$ inside $r_{\mathrm{cut,loc}}$ (4-term Maclaurin for $\gamma r \le x_{\mathrm{tiny}}$), $-Z_{\mathrm{val}}\frac{\operatorname{erfc}(\gamma r)}{r}$ outside.
    - On $\mathcal{S}_{\mathrm{loc\_only}}$: $\bigl(\tilde{v}_{\mathrm{loc}}(r) + \frac{Z_{\mathrm{val}}}{r}\bigr)\mathbb{I}[r < r_{\mathrm{cut,loc}}]$.

### 4.4 Generalized Analytic Full-Mass Pseudo-Hamiltonian + Hybrid $\delta$ECP (`gen_ecp.py`, `src/ham/gen_ecp.cpp`)
- **`GenECPElementSpec` Data Schema (`gen_ecp_v1` JSON & Built-in Registries)**:
  - **Built-in 10-Element Registry (`pp_type = "gen_ecp"` / `"gen_ph"`)**: `C, N, O, F` (compact 1-channel $s$ hybrid), `Si, P, S, Cl` (100% pure-local zero-NL, `delta_nl_ecp = ()`), and `Fe, Cu` ($m_r$-locked compact 2-channel hybrid). All 10 strictly SPD ($\lambda_{\min} \ge 0.189$), exact $O(1/r)$ and $O(r)$ cusp cancellation (`0.0`), beating `ccECP` on both atomic (mean `0.860` vs `1.787 mHa`) and molecular (mean `0.488` vs `1.355 mHa`) CCSD(T) benchmarks vs AE X2C1e.
  - **Dedicated Hypervalent $\text{SF}_6$ Presets**:
    - `pp_type = "gen_ph_sf6"` (`S_hybrid` + `F_sf6`, supports both `60e` S-only and `48e` S+6F; `48e` 6-state EOM-EE-CCSD MAD `0.0094 eV`, `CCSD(T)/cc-pV(T+d)Z` 5-pt NPE `3.01 mHa`).
    - `pp_type = "gen_ph_sf6_pure"` (`S_pure_v2` 100% pure-local zero-NL + `F_sf6`; `60e` 6-state EOM-EE-CCSD MAD `0.0243 eV`, `30×` tighter than legacy PH).
  - `symbol: str`, `core_electrons: int`, `z_eff: float`
  - `a_terms: tuple[(p, alpha, coeff), ...]`, `g_terms: tuple[(q, gamma, coeff), ...]` ($p, q \in \mathbb{Z}_{\ge 0}$, $\alpha, \gamma > 0$)
  - `local_ecp: tuple[(n, beta, coeff), ...]` ($n \in \mathbb{Z}_{\ge 0}$, $\beta > 0$)
  - `delta_nl_ecp: tuple[(l, tuple[(n, beta, coeff), ...]), ...]` (empty `()` for pure-local Gen-PH such as `Si, P, S, Cl, S_pure_v2`; compact Gaussian residual projectors for hybrid Gen-PH)
  - `erf_alpha: Optional[float]` (optional GTH-style $\alpha_0 > 0$ smooth Coulomb screening)
- **Full Radial + Tangential SPD Inverse-Mass Tensor & Drift (`eval_gen_ph_mass_and_drift`)**:
  - Let $s = r^2 = \|\mathbf{d}_{iI\mathbf{L}}\|_2^2$ (**zero `sqrt`, zero `1/r`, zero lookup tables**). Group terms sharing exponent $\alpha$ into `GenMassExpGroup(alpha, a_coeffs, g_coeffs)` and evaluate polynomial + derivative $(P(s), P'(s))$ via Horner FMA:
    $$a_I(s) = \sum_g P_{a,g}(s) e^{-\alpha_g s}, \qquad a_I'(s) = \sum_g \bigl(P_{a,g}'(s) - \alpha_g P_{a,g}(s)\bigr) e^{-\alpha_g s},$$
    $$g_I(s) = \sum_g P_{g,g}(s) e^{-\alpha_g s}, \qquad g_I'(s) = \sum_g \bigl(P_{g,g}'(s) - \alpha_g P_{g,g}(s)\bigr) e^{-\alpha_g s}.$$
  - Per-electron mass tensor and analytic drift:
    $$M_i(\mathbf{R}) = \left[\frac{1}{2} + \sum_{I \in \mathrm{GenPH}}\sum_{\mathbf{L}} a_I(s_{iI\mathbf{L}})\right] I_3 + \sum_{I \in \mathrm{GenPH}}\sum_{\mathbf{L}} g_I(s_{iI\mathbf{L}})\,\mathbf{d}_{iI\mathbf{L}}\mathbf{d}_{iI\mathbf{L}}^\top,$$
    $$\mathbf{b}_i(\mathbf{R}) = -\nabla_i \cdot M_i = \sum_{I \in \mathrm{GenPH}}\sum_{\mathbf{L}} \beta_I(s_{iI\mathbf{L}})\,\mathbf{d}_{iI\mathbf{L}}, \qquad \beta_I(s) \equiv -\bigl[2 a_I'(s) + 4 g_I(s) + 2 s\, g_I'(s)\bigr].$$
  - **Single-Atom Eigenvalues & Radial/Centrifugal Action**:
    $$m_\perp(r) = \frac{1}{2} + a_I(r^2) \quad (\times 2), \qquad m_r(r) = \frac{1}{2} + a_I(r^2) + r^2 g_I(r^2) \quad (\times 1).$$
    For $\psi(\mathbf{r}) = R(r) Y_{lm}(\hat{\mathbf{r}})$:
    $$\frac{\hat{T}_{\mathrm{GenPH}}\psi}{\psi} = -\left[m_r(r)\frac{R''(r)}{R(r)} + \left(\frac{2 m_r(r)}{r} + m_r'(r)\right)\frac{R'(r)}{R(r)}\right] + \frac{l(l+1)\,m_\perp(r)}{r^2}.$$
  - **Coexistence with Legacy PH**: if both `GenMassTable` and `legacy_ph_table` are active in the same molecule/solid, adds `(leg_m - 0.5 * I_3)` to `mass` and `leg_b` to `drift`.
  - **Local & Residual Nonlocal Routing**:
    - Standard (`erf_alpha is None`): `local_ecp` + `delta_nl_ecp` pack directly into `[core_electrons, channels]` and route through V3 `LocalECPTable` + V2 `NonlocalECPTable` (with strictly `pp_nonlocal.is_active == False` when `delta_nl_ecp == ()`).
    - GTH-style (`erf_alpha = \alpha_0 > 0`):
      - OBC (`eval_gen_erf_local_obc`): $V_{I,\mathrm{erf}}(r) = -Z_{\mathrm{eff}}\frac{\operatorname{erf}(\alpha_0 r)}{r} + \sum_{(n,\beta,c)} c\, r^{n-2} e^{-\beta r^2}$.
      - PBC (`make_gen_erf_ewald_hooks`): on $\mathcal{H}_{\mathrm{common}}$, evaluates $Z_{\mathrm{eff}}\frac{\operatorname{erf}(\gamma r) - \operatorname{erf}(\alpha_0 r)}{r} + U_{\mathrm{sr}}(r)$ ($C^\infty$ at $r=0$); on $\mathcal{H}_{\mathrm{loc\_only}}$, $+Z_{\mathrm{eff}}\frac{\operatorname{erfc}(\alpha_0 r)}{r} + U_{\mathrm{sr}}(r)$.

### 4.5 16-Digit Analytic PySCF Bridge & Gen-PH Optimizer (`gen_ecp.py`, `tools/optimize_gen_ecp.py`)
- **`PySCFGenECPAnalyticCache` (1D-Factorized Gauss-Hermite 3-Center Integrals)**:
  - For Hartree-Fock pretraining (`attach_gen_ecp_to_scf`), computes exact 1-electron core Hamiltonian:
    $$H_{\mathrm{core}} = T_{\mathrm{kin}} + V_{\mathrm{nuc}} + V_{\mathrm{ECPscalar}} + \Delta T_{\mathrm{GenPH}}, \qquad (\Delta T_{\mathrm{GenPH}})_{\mu\nu} = \sum_{I \in \mathrm{GenPH}} \langle \nabla \chi_\mu \mid \Delta M_I(\mathbf{r} - \mathbf{R}_I) \mid \nabla \chi_\nu \rangle.$$
  - Expands contracted spherical/Cartesian GTOs into unique Cartesian primitives $\chi_a(\mathbf{r}) = (x-A_x)^{l_x}(y-A_y)^{l_y}(z-A_z)^{l_z} e^{-\zeta_a \|\mathbf{r}-\mathbf{A}\|^2}$ (`c_p2ao` transform).
  - For each Gaussian mass exponent $\alpha$ around center $\mathbf{C} = \mathbf{R}_I$, Gaussian product theorem factors 3D integrals into 1D integrals with total exponent $p_{\mathrm{tot}} = \zeta_a + \zeta_b + \alpha$, center $P_u = (\zeta_a A_u + \zeta_b B_u + \alpha C_u)/p_{\mathrm{tot}}$, prefactor $K_{ab} = \exp\bigl(-[\zeta_a\zeta_b\|\mathbf{A}-\mathbf{B}\|^2 + \alpha(\zeta_a\|\mathbf{A}-\mathbf{C}\|^2 + \zeta_b\|\mathbf{B}-\mathbf{C}\|^2)] / p_{\mathrm{tot}}\bigr)$, integrated to machine precision via $n_{\mathrm{GH}} = l_{\max} + p_{\max} + 4$ Gauss-Hermite nodes ($p_{\max} = \max(\deg a,\; \deg g + 1)$) and multinomial expansion $(x_c^2 + y_c^2 + z_c^2)^p = \sum_{k_x+k_y+k_z=p} \frac{p!}{k_x!k_y!k_z!} x_c^{2k_x} y_c^{2k_y} z_c^{2k_z}$.
- **Offline Parameter Optimizer (`tools/optimize_gen_ecp.py`)**:
  - Enforces exact $O(1/r)$ and $O(r)$ cusp cancellation by construction: `local_ecp = [(1, b1, Z_eff), (3, b3, Z_eff * b1), ...]`.
  - Enforces single-atom SPD ($m_r, m_\perp \ge m_{\mathrm{floor}} = 0.18$) and compressed-dimer SPD ($\lambda_{\min}(M_{\mathrm{dimer}}) \ge 0.16$), bounded drift $|\mathbf{b}|$, and soft $|v_{\mathrm{loc}}(0)|$.
  - `make_self_contracted_basis`: re-contracts core/valence GTO shells to the Gen-PH's own uncontracted `SO3` atomic ROHF orbitals to remove ccECP basis contraction bias, then runs 2-stage exact-Hellmann-Feynman ROHF + parallel trust-region `DM-TR-CCSD(T)` fitting (`gen_ecp_v1` JSON output).

---

## 5. Quantum Observables, 1-RDM, GTO Basis Evaluation & SCF/System/Units (`observables.py`, `density.py`, `utils/`)

### 5.1 Quantum Observables (`observables.py`)
`make_observable_fns` wraps single-walker estimators `fn(params, data, state)` with batch `vmap` + `nanmean` (and multi-device `pmean`).

1. **Spin-Squared Operator $\hat{S}^2$ (`make_s2`)**:
   - If $N_e = 1$: returns $0.75$ (or $0.75\,I_S$ for `states = S > 0`).
   - **Fixed-$S_z$ Wavefunctions (`assign_spin = True`, Wang et al., *J. Chem. Phys.* 102, 3477 (1995))**:
     Let $N_a = \max(n_\alpha, n_\beta)$, $N_b = \min(n_\alpha, n_\beta)$, and $S^2_{\mathrm{diag}} = \frac{N_a - N_b}{2}\bigl(\frac{N_a - N_b}{2} + 1\bigr) + N_b$:
     - Ground state (`states == 0`):
       $$S^2_{\mathrm{loc}}(\mathbf{R}) = S^2_{\mathrm{diag}} - \sum_{i_\alpha = 0}^{n_\alpha - 1} \sum_{i_\beta = 0}^{n_\beta - 1} s(\mathbf{R})\,s(\mathbf{R}_{i_\alpha \leftrightarrow i_\beta}) \exp\bigl(\ell(\mathbf{R}_{i_\alpha \leftrightarrow i_\beta}) - \ell(\mathbf{R})\bigr),$$
       where $\mathbf{R}_{i_\alpha \leftrightarrow i_\beta}$ exchanges spatial coordinates $\mathbf{r}_{i_\alpha} \leftrightarrow \mathbf{r}_{n_\alpha + i_\beta}$ while keeping the $\alpha$-spin block first (producing the minus sign).
     - Excited states (`states = S > 0`): builds $(S, S)$ matrix $A = S^2_{\mathrm{diag}}\Psi - \sum_{i_\alpha, i_\beta} \Psi_{\mathrm{swap}}$ (scaled by $e^{-L_{\max}}$) and returns $\Psi^{-1} A$.
   - **Variable-Spin Wavefunctions (`assign_spin = False`, Löwdin 1955, `states == 0` only)**:
     $$S^2_{\mathrm{loc}}(\mathbf{R}, \boldsymbol{\sigma}) = -\frac{N_e(N_e - 4)}{4} + \sum_{0 \le b < a < N_e} s(\mathbf{R}, \boldsymbol{\sigma})\,s(\mathbf{R}, \boldsymbol{\sigma}_{a \leftrightarrow b}) \exp\bigl(\ell(\mathbf{R}, \boldsymbol{\sigma}_{a \leftrightarrow b}) - \ell(\mathbf{R}, \boldsymbol{\sigma})\bigr).$$
2. **Electronic Dipole Operator (`make_dipole`)**:
   - Ground state (`states == 0`): returns raw electron coordinate sum $\boldsymbol{\mu}_e(\mathbf{R}) = \sum_{i=1}^{N_e} \mathbf{r}_i \in \mathbb{R}^3$ (note: physical total dipole $\sum_I Z_{\mathrm{eff},I}\mathbf{R}_I - \langle \boldsymbol{\mu}_e \rangle$ is formed in post-processing).
   - Excited states (`states = S > 0`): for $\mathbf{M}_{j} = \sum_{i=1}^{N_e} \mathbf{r}_{j,i} \in \mathbb{R}^3$, solves $\Psi\,\boldsymbol{\mu}_d = \operatorname{diag}(M_{:, d})\Psi$ for each $d \in \{0,1,2\}$, returning shape $(3, S, S)$.
3. **Nuclear Forces / Virial Status**:
   - `observables.py` in JAX `ferminet` **only** implements `make_s2`, `make_dipole`, and `make_density_matrix`; nuclear force / virial estimators are **not** present in `observables.py` (drift forces $2\nabla_{\mathbf{R}}\ln|\Psi|$ live in `samplers/`, and parameter/symmetry Hellmann-Feynman estimators live in `tools/optimize_gen_ecp.py` & `symmetry.py`).

### 5.2 One-Body Reduced Density Matrix in HF MO Basis (`observables.py`, `density.py`)
Estimates $\rho^\sigma_{qp} = \langle \hat{a}^\dagger_{p\sigma} \hat{a}_{q\sigma} \rangle$ in an unrestricted Hartree-Fock MO basis $\{\phi^\sigma_p\}_{p=0}^{M-1}$ (`restricted=False` in `make_density_matrix`, $d = 3$ required):
1. **Auxiliary $\mathbf{r}'$ MCMC Chain (`DensityState`, `make_rprime_mcmc_step`)**:
   - Samples single-electron coordinates $\mathbf{r}' \in \mathbb{R}^3$ (one 3D vector per walker, or $S$ vectors per walker when `states = S > 0`) from the exact analytical HF marginal density:
     $$p_{\mathrm{HF}}(\mathbf{r}') = \frac{1}{N_{\mathrm{occ}}} \sum_{k \in \mathrm{occ}} \bigl|\phi^{\mathrm{HF}}_k(\mathbf{r}')\bigr|^2, \qquad \text{eff\_log\_psi}(\mathbf{r}') = \frac{1}{2}\ln|p_{\mathrm{HF}}(\mathbf{r}')|.$$
   - Chain state `DensityState(t, positions, probabilities, move_width, pmove, mo_coeff)`: initialized by random resampling of walker electron coordinates with `move_width = 0.1`; runs **1000 burn-in steps** on the first call (`t == 0`) and **1 step** (`cfg.mcmc.steps` sweeps) per subsequent update, adapting `move_width` via `mcmc.update_mcmc_width`.
2. **1-RDM Estimator (`density.get_rho`)**:
   - Evaluates spin channels `idx = (0, n_alpha)` if $n_\beta > 0$ else `(0,)`; let $i_\sigma$ be the representative electron index ($0$ for $\alpha$, $n_\alpha$ for $\beta$) and scale factor $c_\sigma = n_\sigma \cdot (2 // |\text{idx}|)$.
   - Replaces electron $i_\sigma$'s position $\mathbf{r}_{i_\sigma}$ with $\mathbf{r}'$ to form $\mathbf{R}' = \mathbf{R}[\mathbf{r}_{i_\sigma} \leftarrow \mathbf{r}']$:
     - **Ground state (`states == 0`)**:
       $$\hat{\rho}^\sigma_{qp} = c_\sigma \cdot \frac{1}{B}\sum_{b=1}^{B} \phi^\sigma_q(\mathbf{r}'_b)\,\phi^\sigma_p(\mathbf{r}_{b, i_\sigma}) \,\frac{s(\mathbf{R}'_b)\,s(\mathbf{R}_b)\exp\bigl(\ell(\mathbf{R}'_b) - \ell(\mathbf{R}_b)\bigr)}{p_{\mathrm{HF}}(\mathbf{r}'_b)} \qquad \text{shape } (|\text{idx}|, M, M).$$
     - **Excited states (`states = S > 0`)**: absorbs $-\ln p_{\mathrm{HF}}(\mathbf{r}'_{b,s})$ into `numer_logs` before `log_max` stabilization and solves $\Psi(\mathbf{R}_b)^{-1} \bigl[\Psi(\mathbf{R}'_b)\,\phi^\sigma_p(\mathbf{r}_{b, i_\sigma})\,\phi^\sigma_q(\mathbf{r}'_b)\bigr]$, returning shape $(|\text{idx}|, M, M, S, S)$ (note: indices $(p, q)$ on axes $(1, 2)$ are transposed relative to $(q, p)$ in `states == 0`).

### 5.3 GTO Basis Evaluator & PySCF / Hartree-Fock Orbital Bridge (`utils/gto.py`, `utils/scf.py`)
1. **Contracted Spherical GTO Evaluation (`utils/gto.py`, `Mol.eval_gto`)**:
   - Primitive weights $w_i$ in `[L, [alpha_1, w_1], ...]` are pre-normalized via `pyscf.gto.mole.make_bas_env` (`normalize_primitive_weights`) so each contracted GTO square-integrates to $1$; primitives with $|w| \le 10^{-12}$ are dropped.
   - A primitive GTO centered at $\mathbf{R}_A$ ($\mathbf{r}_A = \mathbf{r} - \mathbf{R}_A$, $r_A = \|\mathbf{r}_A\|_2$) is:
     $$\chi^{\mathrm{prim}}(\mathbf{r}) = w \, \exp(-\alpha r_A^2) \, \bigl[r_A^l Y_{lm}(\hat{\mathbf{r}}_A)\bigr].$$
   - **Real Solid Harmonics $r^l Y_{lm}(\mathbf{r})$ (`solid_harmonic`, `solid_harmonic_from_cart`)**:
     Using normalized associated Legendre polynomials $\bar{P}_l^m(\cos\theta) = (-1)^m \sqrt{\frac{2l+1}{4\pi}\frac{(l-m)!}{(l+m)!}} P_l^m(\cos\theta)$ (`jss.lpmn_values(l_max, l_max, cos_theta, True)`), the Condon-Shortley $(-1)^m$ phase is cancelled via `sign = (-1)**m`:
     $$r^l Y_{lm}(\mathbf{r}) = r^l \begin{cases} \sqrt{2}\,(-1)^m \bar{P}_l^{|m|}(\cos\theta)\sin(|m|\phi), & m < 0, \\ \bar{P}_l^0(\cos\theta), & m = 0, \\ \sqrt{2}\,(-1)^m \bar{P}_l^m(\cos\theta)\cos(m\phi), & m > 0. \end{cases}$$
   - **CRITICAL PySCF $m$-Ordering Convention**:
     - $l = 0$ ($s$): $m = [0]$
     - $l = 1$ ($p$): **$m = [+1, -1, 0]$ corresponding to $(p_x, p_y, p_z)$!**
     - $l \ge 2$ ($d, f, g, \dots$): ascending $m = [-l, -l+1, \dots, 0, \dots, +l]$.
   - Contraction sums primitives sharing `cshell_id` (`segment_sum`), broadcasts radial shells to $2l+1$ components via `radial_index`, and multiplies by `angular_index` $(l, m, A)$ to return `ao_values` of shape $(G, N_{\mathrm{AO}})$.
2. **Hartree-Fock / SCF Orbital & Slater Evaluator (`utils/scf.py`, `Scf`)**:
   - Builds `pyscf.gto.Mole` in Bohr with `spin = n_alpha - n_beta` and `charge = sum(Z_nuc - n_core) - (n_alpha + n_beta)`, running `RHF` (`restricted=True`; PySCF auto-dispatches to `ROHF` when `spin != 0`) or `UHF` (`restricted=False`). Requires spherical GTOs (`mol.cart == False`).
   - `eval_mos(positions)` ($(N, 3) \to$ tuple `(mo_a, mo_b)` each $(N, N_{\mathrm{MO}})$): `ao_values @ mo_coeff` (duplicated for $\beta$ if `restricted=True`).
   - `eval_orbitals(pos, nspins)` (`(..., 3*N_e)` $\to$ `(alpha_mat, beta_mat)`):
     - Ground state: `alpha_spin = mos[0][..., :n_alpha, :n_alpha]`, `beta_spin = mos[1][..., n_alpha:, :n_beta]`.
     - Excited states (`excitations > 0`, stacked on axis `-3` giving `(..., 1 + excitations, n_spin, n_spin)`):
       - `excitation_type == 'ordered'` (`get_ordered_excitations`): enumerates all single and double $(i_{\mathrm{occ}} \to i_{\mathrm{unocc}})$ spin-orbital swaps (filtering $\Delta S_z = 0$ when `preserve_spin=True`), sorted ascending by HF eigenvalue difference $\Delta\epsilon$, replacing occupied columns with virtual columns.
       - `excitation_type == 'random'`: freezes noble-gas core `ncore` (for atoms without ECP in period $> 1$) and mixes `n - ncore + 1` active orbitals via i.i.d. $\mathcal{N}(0, 1/(n - n_{\mathrm{core}}))$ matrices.
   - `eval_slater(pos, nspins)`: computes `slogdet` of `alpha_spin` and `beta_spin`, returning `(sign_a * sign_b, logabs_a + logabs_b)`.

### 5.4 Periodic Table, System & Unit Conversion Constants (`utils/{elements.py,system.py,units.py}`)
- **Exact Unit Constants (`units.py`)**:
  $$\text{\texttt{ANGSTROM\_BOHR}} = 0.52917721067, \qquad \text{\texttt{BOHR\_ANGSTROM}} = \frac{1}{0.52917721067} \approx 1.8897261254578281,$$
  $$\text{\texttt{KCAL\_HARTREE}} = 627.509474, \qquad \text{\texttt{HARTREE\_KCAL}} = \frac{1}{627.509474}.$$
  *(Note: PySCF internally uses `0.52917721092`; `system.Atom(..., units='angstrom')` converts using `units.ANGSTROM_BOHR` above.)*
- **`system.Atom`**: stores `symbol: str`, `coords: tuple[float, float, float]` (always converted to Bohr at init), `charge: float` (defaults to `atomic_number`, supports fractional nuclear charges), and `atomic_number: int`.
- **`elements.py` (`Z = 0..118`, `X` through `Og`)**:
  - Main-group ground-state unpaired electron count `spin_config` ($2S = n_\alpha - n_\beta$): `{1: 1, 2: 0, 13: 1, 14: 2, 15: 3, 16: 2, 17: 1, 18: 0}` (with `He` placed in group `18`).
  - Explicit 3d / 4d transition-metal `spin` overrides:
    - Period 4: `Sc:1, Ti:2, V:3, Cr:6, Mn:5, Fe:4, Co:3, Ni:2, Cu:1, Zn:0`.
    - Period 5: `Y:1, Zr:2, Nb:5, Mo:6, Tc:5, Ru:4, Rh:3, Pd:0, Ag:1, Cd:0`.
    - Period 6/7 $d$-block and lanthanides/actinides (`58..71`, `90..103`, `group = -1`) raise `NotImplementedError` if `spin_config` is queried without explicit spin.
  - `nalpha = (Z + spin_config) // 2`, `nbeta = (Z - spin_config) // 2`.

---

## 6. C++ High-Performance Implementation & Acceleration Design (`ferminet_cpp`)

1. **Zero-Overhead Cholesky Jet Seeding for Standard, PH & Gen-PH Kinetic Energy**:
   - With `ferminet_core`'s stacked `(D + 2) x M` forward-Laplacian jet `[val; J (D rows); lap]`, **standard, tabulated PH, and full-mass Gen-PH kinetic energies all execute through the exact same network forward-jet code**:
     - Standard ($M_i = \frac{1}{2}I_3$): initialize coordinate jet Jacobian $J = I_D$, $\Delta\mathbf{R} = \mathbf{0}$, and compute $T = -\frac{1}{2}(\Delta\ell + \|\nabla\ell\|_2^2)$.
     - PH / Gen-PH ($M_i = L_i L_i^\top$): compute $3\times 3$ Cholesky $L_i$ and $\mathbf{u}_i = L_i^{-1}\mathbf{b}_i$ in registers per electron ($O(N_e)$ scalar flops), initialize the $3\times 3$ diagonal blocks of input coordinate Jacobian $J$ to $L_i^\top$ ($\partial r_{i,\beta}/\partial y_{i,\alpha} = L_{i,\beta\alpha}$) with $\Delta_{\mathbf{y}}\mathbf{R} = \mathbf{0}$, run one unchanged forward-jet pass, and evaluate $T_{\mathrm{PH}} = -(\Delta_{\mathbf{y}}\ell + \|\tilde{\mathbf{g}}_r\|_2^2) + \mathbf{u}\cdot\tilde{\mathbf{g}}_r$.
2. **Padding-Free Native C++ Nonlocal ECP Compaction & Sherman-Morrison Batching**:
   - Eliminate XLA's static-chunk padding (`c_big` / `c_small` `while_loop` padding) completely: each walker (or OpenMP batch) appends surviving `(walker_idx, elec_idx, atom_img_idx, rule_id, v_scaled)` tuples into a contiguous `Arena` buffer.
   - Group active pairs by `rule_id` (`12`, `24`, `32`, `6`) and dispatch dynamically across the 112 Xeon cores (`#pragma omp parallel for schedule(dynamic)`), evaluating all $N_q$ sphere points per pair via `SingleElectronRatioFn` + rank-1 `linalg::sherman_morrison` Slater determinant ratios.
3. **AVX-512 + MKL VML Vectorization for Ewald, Local ECP & Gen-PH**:
   - Compute PBC reciprocal phases $X G_+^\top$ with a single `cblas_dgemm`, followed by MKL `vdSinCos` and SIMD reduction ($O((N_e + N_a) N_{\mathcal{G}_+})$).
   - Fuse species-grouped local ECP Taylor/direct branches, Gen-PH shared-exponent Horner polynomials, and Catmull-Rom 4-tap gathers using AVX-512 FMA (`_mm512_fmadd_pd`) and MKL `vdExp` / `vdErfc`.
4. **Singularity-Free Cartesian Solid Harmonics for GTOs**:
   - Implement `Mol::eval_gto` in C++ using recurrence-based Cartesian polynomials mapped through precomputed `[n_cart, 2l+1]` real solid harmonic matrices (with PySCF's `l=1: [px, py, pz]` permutation baked into the static matrix at setup), avoiding `atan2`/`cos`/`lpmn` singularities on the $z$-axis and contracting AO $\to$ MO via `cblas_dgemm`.
