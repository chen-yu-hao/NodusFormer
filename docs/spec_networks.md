# `ferminet_cpp` Neural Wavefunction & Network Architecture Specification

> **Source Audit Scope** (100% line-by-line inspection of read-only `/data2/lyl/VMC/ferminet`):
> - `ferminet/networks.py` (1611 lines) & `ferminet/tests/networks_test.py`, `ferminet/tests/excited_test.py`
> - `ferminet/psiformer.py` (477 lines) & `ferminet/tests/psiformer_test.py`
> - `ferminet/network_blocks.py` (177 lines) & `ferminet/tests/network_blocks_test.py`
> - `ferminet/envelopes.py` (339 lines) & `ferminet/tests/envelopes_test.py`
> - `ferminet/jastrows.py` (159 lines)
> - `ferminet/sto.py` (139 lines)
> - `ferminet/symmetry.py` (812 lines) & `ferminet/tests/symmetry_test.py`
> - `ferminet/single_electron.py` (1343 lines) & `ferminet/tests/single_electron_test.py`
> - `ferminet/pbc/{__init__.py, feature_layer.py, envelopes.py}` & `ferminet/pbc/tests/{features_test.py, hamiltonian_test.py}`

---

## 0. Global Conventions, Data Contracts & Critical Parity Rules

### 0.1 Single-Walker Input Struct (`FermiNetData`)
All networks in `ferminet` are defined in **unbatched (single-walker)** form and batched externally over walkers ($B = N_{\text{walkers}}$). Let $d = \text{ndim}$ (default $3$), $N_e = n_\alpha + n_\beta$ be the total electron count, and $N_a$ be the atom count:

| Field | Unbatched Shape | Batched Shape | Description |
| :--- | :--- | :--- | :--- |
| `positions` | $(N_e \cdot d,)$ | $(B, N_e \cdot d)$ | Flattened Cartesian coordinates $[\mathbf{r}_0, \dots, \mathbf{r}_{N_e-1}]$, reshaped internally to $R \in \mathbb{R}^{N_e \times d}$. |
| `spins` | $(N_e,)$ | $(B, N_e)$ | Scalar spin per electron (conventionally $+1$ for $\alpha$, $-1$ for $\beta$). **Unused** in `FermiNet` (`del spins`), **used** in `Psiformer` (appended to 1e features). |
| `atoms` | $(N_a, d)$ | $(N_a, d)$ or $(B, N_a, d)$ | Nuclear Cartesian coordinates $A \in \mathbb{R}^{N_a \times d}$ (in Bohr). |
| `charges` | $(N_a,)$ | $(N_a,)$ or $(B, N_a)$ | Nuclear charges $Z \in \mathbb{R}^{N_a}$ (used only if `nuclear_embedding_dim > 0` in SchNet mode). |

### 0.2 Spin Partitioning (`nspins` & Active Channels)
- `nspins` $= (n_\alpha, n_\beta)$ fixes positional spin ordering:
  - Indices $0 \le i < n_\alpha$: spin-up ($\alpha$).
  - Indices $n_\alpha \le i < N_e$: spin-down ($\beta$), where $N_e = n_\alpha + n_\beta > 0$.
- `array_partitions(sizes)` (`network_blocks.py:26`): cumulative sums excluding the final total, e.g. `(3, 2) -> [3]`, `(3, 0) -> [3]`, `(3,) -> []`.
- **Spin-polarized support**: Unoccupied spin channels ($n_s = 0$) are **dropped** everywhere:
  $$\text{active\_spin\_channels} = [n_s \text{ for } n_s \in (n_\alpha, n_\beta) \text{ if } n_s > 0], \qquad C_{\text{spin}} = |\text{active\_spin\_channels}| \in \{1, 2\}.$$
  Never allocate empty feature averages, orbital projections, or envelope parameters for an unoccupied spin channel.

### 0.3 Network Return Convention (`(phase_out, log_out)`)
`network.apply(params, pos, spins, atoms, charges)` returns `(phase_out, log_out)`:
- **Ground state (`states == 0`)**: both outputs are scalars `()` per walker.
- **Multi-state (`states == S > 0`)**: both outputs have shape `(S,)` per walker.
- **Real output (`complex_output == False`)**:
  - `phase_out` $= \operatorname{sign}(\Psi) \in \{-1.0, 0.0, +1.0\}$ (real float).
  - `log_out` $= \ln |\Psi| \in \mathbb{R} \cup \{-\infty\}$.
- **Complex output (`complex_output == True`)** — **CRITICAL PARITY RULE**:
  - Despite a stale comment in `network_blocks.py:171`, `logdet_matmul` (`network_blocks.py:173`) returns `phase_out = jnp.angle(result)` — a **real phase angle $\phi \in (-\pi, \pi]$** (dtype `float32`/`float64`, **NOT** a unit-norm complex number $e^{i\phi}$!).
  - Consequently, $\Psi(R) = \exp(\text{log\_out} + i \cdot \text{phase\_out})$. Every downstream consumer (`make_total_ansatz`, `symmetry.py`, `single_electron.py`) assumes `phase_out` is a real angle in radians.
- **Optional inference shift**: If `'state_scale'` is present in `params`, add `log_out = log_out + params['state_scale']` (`networks.py:1604`, `psiformer.py:467`).

### 0.4 Linear Layer, Parameter Tree Schema & PRNG Split Rules (`network_blocks.py:64-105`)
`init_linear_layer(key, in_dim, out_dim, include_bias=True)`:
1. Split PRNG key: `key1, key2 = split(key)`.
2. Weight matrix $W \in \mathbb{R}^{\text{in\_dim} \times \text{out\_dim}}$:
   $$W_{ab} \sim \mathcal{N}\!\left(0, \frac{1}{\text{in\_dim}}\right) \quad \Longleftrightarrow \quad W = \frac{\text{normal}(\text{key}_1, (\text{in\_dim}, \text{out\_dim}))}{\sqrt{\text{float}(\text{in\_dim})}}.$$
3. Bias vector $b \in \mathbb{R}^{\text{out\_dim}}$ (only if `include_bias == True`; key `'b'` omitted otherwise):
   $$b_b \sim \mathcal{N}(0, 1) \quad (\text{standard unit normal, NOT zero-initialized and NOT scaled by } 1/\sqrt{\text{in\_dim}}).$$
4. Forward evaluation: $y = x W + b$ (or $x W$ if `b is None`).
5. **Canonical `params` Tree Layout** (shared by `FermiNet` and `Psiformer` via `make_orbitals`):
   - `params['layers']`:
     - FermiNet: `{'input': {}, ('nuclear': {'w','b'}), 'streams': [{'single': {'w','b'}, ('double': {'w','b'} | [{'w','b'}, {'w','b'}]), ('schnet': ...), ('schnet_nuclear': ...), ('electron_ion': ...)}, ...]}`.
     - Psiformer: `{'input': {}, 'embed': W_embed, 'attention': [{'q_w', 'k_w', 'v_w', 'attn_output'}, ...], 'ln': [[] or [{'scale','offset'}, {'scale','offset'}], ...], 'mlp': [[{'w','b'}, ...], ...]}`.
   - `params['envelope']`: list of $C_{\text{spin}}$ dicts for `PRE_DETERMINANT` envelopes, or a single dict for `PRE_ORBITAL` envelopes (`STO`, `STO_POLY`).
   - `params['jastrow']` (present only if `jastrow != NONE`): `{'ee_par': (1,), 'ee_anti': (1,)}`.
   - `params['orbital']`: list of $C_{\text{spin}}$ linear-layer dicts `[{'w': (d_orb_in, D_lin_0), ('b': ...)}, ...]`.
   - *(Note on JAX PRNG init order: `networks.make_fermi_net.init` splits `key, subkey = split(key, 2)` before `orbitals_init(subkey)`, whereas `psiformer.make_fermi_net.init` passes `key` directly to `orbitals_init(key)`.)*

---

## 1. Raw Coordinate Differences & Input Feature Layers

### 1.1 Raw Coordinate Differences (`networks.construct_input_features`, `networks.py:487-516`)
Given electron coordinates $R \in \mathbb{R}^{N_e \times d}$ (`pos.reshape(N_e, d)`) and nuclear coordinates $A \in \mathbb{R}^{N_a \times d}$:

$$\text{ae}[i, I, :] = \mathbf{r}_i - \mathbf{A}_I \in \mathbb{R}^{N_e \times N_a \times d}$$
$$\text{ee}[i, j, :] = \mathbf{r}_j - \mathbf{r}_i \in \mathbb{R}^{N_e \times N_e \times d}$$

> **CRITICAL SIGN & AXIS CONVENTION**:
> Line 509 computes `ee = reshape(pos, [1, -1, d]) - reshape(pos, [-1, 1, d])`.
> Thus **`ee[row, col] = R[col] - R[row]`** (NOT `R[row] - R[col]`). Later, `construct_symmetric_features` averages `h_two` over **`axis=0` (`row`)**, leaving `col` as the target electron index $i$, for which `ee[row, i] = R[i] - R[row]` points from electron `row` to electron $i$. Flipping the sign of `ee` breaks weight compatibility with JAX checkpoints/goldens!

Distances with diagonal gradient masking:
$$r_{ae}[i, I, 0] = \|\text{ae}[i, I, :]\|_2 \in \mathbb{R}^{N_e \times N_a \times 1}$$
$$r_{ee}[i, j, 0] = \begin{cases} \|\mathbf{r}_j - \mathbf{r}_i\|_2, & i \neq j \\ 0, & i = j \end{cases} \in \mathbb{R}^{N_e \times N_e \times 1}$$
In JAX (`networks.py:514`), $r_{ee}$ is computed via `norm(ee + eye(N_e)[..., None], axis=-1) * (1 - eye(N_e))` so that for $i = j$, value, gradient, and Hessian w.r.t. $R$ are all identically **zero**.

### 1.2 Standard Molecular Feature Layer (`make_ferminet_features`, `networks.py:519-589`)
- Learnable parameters: `{}` (empty).
- Output feature dimensions `(d_1_in, d_2_in)` = `(N_a * (d + 1), d + 1)`.
- **Feature ordering (distance scalar FIRST, vector components SECOND)**:
  - **`rescale_inputs == False`** (default):
    $$\text{ae\_feat\_atom}[i, I, :] = \big[\, r_{ae}[i, I, 0],\; \text{ae}[i, I, 0], \dots, \text{ae}[i, I, d-1] \,\big] \in \mathbb{R}^{d+1}$$
    $$\text{ae\_features}[i, :] = \operatorname{reshape}(\text{ae\_feat\_atom}[i, :, :],\, (N_a(d+1),)) \in \mathbb{R}^{N_e \times N_a(d+1)}$$
    $$\text{ee\_features}[i, j, :] = \big[\, r_{ee}[i, j, 0],\; \text{ee}[i, j, 0], \dots, \text{ee}[i, j, d-1] \,\big] \in \mathbb{R}^{N_e \times N_e \times (d+1)}$$
  - **`rescale_inputs == True`** (logarithmic asymptotic growth $\sim \ln r$):
    Let $\tilde{r} = \ln(1 + r)$ and $s(r) = \frac{\ln(1 + r)}{r}$ (with smooth $r \to 0$ limit $s(0) = 1$, $s'(0) = -1/2$, $s''(0) = 2/3$; on the $i = j$ diagonal of `ee`, `ee_features[i, i, :] = 0` with zero derivatives, matching `apply_single_electron` at `networks.py:577-580`):
    $$\text{ae\_feat\_atom}[i, I, :] = \big[\, \ln(1 + r_{ae}),\; \text{ae} \cdot s(r_{ae}) \,\big], \qquad \text{ee\_features}[i, j, :] = \begin{cases} \big[\, \ln(1 + r_{ee}),\; \text{ee} \cdot s(r_{ee}) \,\big], & i \neq j \\ \mathbf{0}_{d+1}, & i = j. \end{cases}$$

### 1.3 Periodic Boundary Conditions Feature Layer (`pbc/feature_layer.py:29-163`)
Given supercell lattice matrix $L \in \mathbb{R}^{d \times d}$ whose **columns** are the primitive supercell lattice vectors $\{\mathbf{a}_1, \dots, \mathbf{a}_d\}$:
- Precomputed constants:
  $$B = L^{-1} \in \mathbb{R}^{d \times d} \quad (2\pi \text{ omitted}), \qquad M = L^T L \in \mathbb{R}^{d \times d} \quad (\text{metric tensor } M_{mn} = \mathbf{a}_m \cdot \mathbf{a}_n).$$
- Fractional coordinates:
  $$\mathbf{s}_{ae}[i, I, :] = B \, \text{ae}[i, I, :] \in \mathbb{R}^d, \qquad \mathbf{s}_{ee}[i, j, :] = B \, \text{ee}[i, j, :] \in \mathbb{R}^d.$$
- Periodized vector features (**`sin` block FIRST, `cos` block SECOND**):
  $$\mathbf{p}(\mathbf{s}) = \big[\, \sin(2\pi s_0), \dots, \sin(2\pi s_{d-1}),\; \cos(2\pi s_0), \dots, \cos(2\pi s_{d-1}) \,\big] \in \mathbb{R}^{2d}.$$
  *(Note: on the self-diagonal $i = j$, $\mathbf{s}_{ee}[i, i] = \mathbf{0}$, so $\mathbf{p}(\mathbf{0}) = [0,\dots,0,\; 1,\dots,1] \neq \mathbf{0}$!)*
- Orthonormal-projection periodic norm (`periodic_norm`, Cassella et al. 2022):
  For $\mathbf{a}(\mathbf{s}) = 1 - \cos(2\pi \mathbf{s})$ and $\mathbf{b}(\mathbf{s}) = \sin(2\pi \mathbf{s})$:
  $$\|\mathbf{s}\|_{\text{per}} = \frac{1}{2\pi} \sqrt{ \mathbf{a}(\mathbf{s})^T M \mathbf{a}(\mathbf{s}) + \mathbf{b}(\mathbf{s})^T M \mathbf{b}(\mathbf{s}) }.$$
  At short range ($\mathbf{s} \to \mathbf{0}$), $\|\mathbf{s}\|_{\text{per}} = \|L \mathbf{s}\|_2 + O(\|\mathbf{s}\|^3) = \|\mathbf{r}\|_2 + O(r^3)$, preserving exact Kato cusp behavior while remaining $C^\infty$ across cell boundaries.
  - $r_{ae}^{\text{per}}[i, I] = \|\mathbf{s}_{ae}[i, I]\|_{\text{per}}$. If `rescale_inputs == True`: $r_{ae}^{\text{per}} \leftarrow \ln(1 + r_{ae}^{\text{per}})$ (**note**: PBC `rescale_inputs` ONLY rescales $r_{ae}^{\text{per}}$; it does **not** rescale $\mathbf{p}(\mathbf{s}_{ae})$, $r_{ee}^{\text{per}}$, or $\mathbf{p}(\mathbf{s}_{ee})$!).
  - $r_{ee}^{\text{per}}[i, j] = \|\mathbf{s}_{ee}[i, j]\|_{\text{per}}$ for $i \neq j$, and $0$ (with identically zero gradient and Laplacian) for $i = j$.
- Output dimensions & concatenation:
  - `include_r_ae == True` (default): `d_1_in = N_a * (2d + 1)`, `d_2_in = 2d + 1`:
    $$\text{ae\_feat\_atom}[i, I] = [r_{ae}^{\text{per}}[i, I],\; \mathbf{p}(\mathbf{s}_{ae}[i, I])], \qquad \text{ee\_features}[i, j] = [r_{ee}^{\text{per}}[i, j],\; \mathbf{p}(\mathbf{s}_{ee}[i, j])].$$
  - `include_r_ae == False` (homogeneous electron gas / ghost atoms): `d_1_in = N_a * (2d)`, `d_2_in = 2d + 1`:
    $$\text{ae\_feat\_atom}[i, I] = \mathbf{p}(\mathbf{s}_{ae}[i, I]), \qquad \text{ee\_features}[i, j] = [r_{ee}^{\text{per}}[i, j],\; \mathbf{p}(\mathbf{s}_{ee}[i, j])].$$

---

## 2. FermiNet Equivariant Architecture (`networks.py`)

### 2.1 Configuration (`FermiNetOptions`)
Inherits `BaseNetworkOptions`:
- `ndim: int = 3`, `determinants: int = 16`, `states: int = 0`, `full_det: bool = True`, `rescale_inputs: bool = False`, `bias_orbitals: bool = False`, `complex_output: bool = False`, `jastrow = NONE` (note: `'default'` maps to `NONE` in `FermiNet`), `envelope = make_isotropic_envelope()`.
- `hidden_dims: Tuple[Tuple[int, int], ...]` — length $L$ (default 4 in `FermiNetOptions`, 3 in `make_fermi_net` signature `((256, 32), (256, 32), (256, 32))`), where `hidden_dims[l] = (d_1_out[l], d_2_out[l])`.
- `use_last_layer: bool = False` — if `False`, the final layer ($l = L-1$) skips the 2e stream update and feeds $h_1^{(L)}$ directly into orbital shaping; if `True`, layer $L-1$ updates the 2e stream and applies one final `construct_symmetric_features` (`num_convolutions = L + 1` vs `L`).
- `separate_spin_channels: bool = False` — if `True` (requires `len(nspins) == 2`), maintains two separate 2e streams and weight sets for parallel-spin pairs ($\alpha\alpha, \beta\beta$) and antiparallel-spin pairs ($\alpha\beta, \beta\alpha$).
- Optional SchNet-style convolutions (Gerard et al., `arXiv:2205.09438`):
  - `schnet_electron_electron_convolutions: Tuple[int, ...] = ()` (length must equal `num_convolutions` if non-empty).
  - `nuclear_embedding_dim: int = 0`, `electron_nuclear_aux_dims: Tuple[int, ...] = ()` (length $\ge \text{num\_convolutions} - 1$), `schnet_electron_nuclear_convolutions: Tuple[int, ...] = ()` (length `num_convolutions`). Either all three electron-ion options are set or none.

### 2.2 Permutation-Equivariant Feature Aggregation (`construct_symmetric_features`, `networks.py:595-635`)
Given $h_1 \in \mathbb{R}^{N_e \times d_1}$, $h_{2,\text{emb}} \in \mathbb{R}^{N_e \times N_e \times d_2}$, active spin channels $\{c_0, \dots, c_{C_{\text{spin}}-1}\}$ with index ranges $I_c \subset \{0, \dots, N_e-1\}$ of size $n_c > 0$, and optional $h_{\text{aux}} \in \mathbb{R}^{N_e \times d_{\text{aux}}}$:

1. **1e spin-channel means** (tiled to all $N_e$ rows):
   $$g_{1, c} = \frac{1}{n_c} \sum_{j \in I_c} h_1[j, :] \in \mathbb{R}^{d_1}, \qquad \tilde{g}_{1, c}[i, :] = g_{1, c} \;\;\forall i \in \{0, \dots, N_e-1\}.$$
2. **2e spin-channel means** (averaged over **axis 0** $j \in I_c$, preserving **axis 1** $i$):
   $$g_{2, c}[i, :] = \frac{1}{n_c} \sum_{j \in I_c} h_{2,\text{emb}}[j, i, :] \in \mathbb{R}^{N_e \times d_2}.$$
3. **Concatenation** along feature axis 1:
   - If $C_{\text{spin}} = 2$ ($n_\alpha > 0, n_\beta > 0$):
     $$f[i, :] = \big[\, h_1[i, :],\; g_{1,\alpha},\; g_{1,\beta},\; g_{2,\alpha}[i, :],\; g_{2,\beta}[i, :],\; (h_{\text{aux}}[i, :]) \,\big] \in \mathbb{R}^{3 d_1 + 2 d_2 + d_{\text{aux}}}.$$
   - If $C_{\text{spin}} = 1$ (spin-polarized):
     $$f[i, :] = \big[\, h_1[i, :],\; g_{1,0},\; g_{2,0}[i, :],\; (h_{\text{aux}}[i, :]) \,\big] \in \mathbb{R}^{2 d_1 + d_2 + d_{\text{aux}}}.$$
   General width formula: $d_{\text{sym}}(d_1, d_2, d_{\text{aux}}) = (C_{\text{spin}} + 1) d_1 + C_{\text{spin}} d_2 + d_{\text{aux}}$.

### 2.3 Stream Propagation & Residual Rule (`make_fermi_net_layers`, `networks.py:756-1138`)
- **Residual helper**:
  $$\operatorname{res}(x, y) = \begin{cases} \dfrac{x + y}{\sqrt{2}}, & \operatorname{shape}(x) == \operatorname{shape}(y) \\ y, & \text{otherwise.} \end{cases}$$
- **Initialization**:
  - $h_1^{(0)} = \text{ae\_features} \in \mathbb{R}^{N_e \times d_{1,\text{in}}}$.
  - If `separate_spin_channels == False`: $h_2^{(0)} = (\text{ee\_features},)$ of shape $(N_e, N_e, d_{2,\text{in}})$.
  - If `separate_spin_channels == True`: `_split_spin_pairs` splits $(N_e, N_e, d_{2,\text{in}})$ into `h_two = (h2_par, h2_anti)` where:
    - `h2_par` $= [\text{up\_up}.\text{reshape}(n_\alpha^2, d_2);\; \text{down\_down}.\text{reshape}(n_\beta^2, d_2)] \in \mathbb{R}^{(n_\alpha^2 + n_\beta^2) \times d_2}$,
    - `h2_anti` $= [\text{up\_down}.\text{reshape}(n_\alpha n_\beta, d_2);\; \text{down\_up}.\text{reshape}(n_\beta n_\alpha, d_2)] \in \mathbb{R}^{(2 n_\alpha n_\beta) \times d_2}$.
  - If `nuclear_embedding_dim > 0`: $\text{nuc\_emb} = Z[:, \text{None}] W_{\text{nuc}} + b_{\text{nuc}} \in \mathbb{R}^{N_a \times d_{\text{nuc}}}$, $h_{\text{ei}}^{(0)} = \operatorname{reshape}(\text{ae\_features}, (N_e, N_a, d_{1,\text{in}} / N_a))$.
- **For layer $l = 0, \dots, L - 1$**:
  1. **2e convolution / recombination** (`electron_electron_convolution`):
     - Standard (`schnet_electron_electron_convolutions == ()`):
       - `separate_spin_channels == False`: $h_{2,\text{emb}}^{(l)} = h_2^{(l)}[0]$.
       - `separate_spin_channels == True`: $h_{2,\text{emb}}^{(l)} = \text{\_combine\_spin\_pairs}(h_{2,\text{par}}^{(l)}, h_{2,\text{anti}}^{(l)}, \text{nspins}) \in \mathbb{R}^{N_e \times N_e \times d_2}$.
     - SchNet e-e (`schnet_electron_electron_convolutions` non-empty, dim $d_e^{(l)}$, **bias-free**):
       - $E_1 = h_1^{(l)} W_{\text{schnet,single}}^{(l)} \in \mathbb{R}^{N_e \times d_e^{(l)}}$.
       - $E_2 = h_2^{(l)}[0] W_{\text{schnet,double},0}^{(l)}$ (or `_combine_spin_pairs` of channel projections if `separate_spin_channels`), shape $(N_e, N_e, d_e^{(l)})$.
       - **Exact JAX broadcasting (`networks.py:713`)**: `E_1 * E_2` broadcasts $(N_e, d_e^{(l)})$ as $(1, N_e, d_e^{(l)})$, i.e. $h_{2,\text{emb}}^{(l)}[j, i, m] = E_1[i, m] \cdot E_2[j, i, m]$.
  2. **Optional SchNet e-ion convolution**:
     $$h_{\text{aux}}^{(l)}[i, :] = \sum_{I=0}^{N_a-1} \big(h_{\text{ei}}^{(l)}[i, I, :] W_{\text{ei\_emb}}^{(l)}\big) \odot \big(\text{nuc\_emb}[I, :] W_{\text{ion\_emb}}^{(l)}\big) \in \mathbb{R}^{N_e \times d_{\text{aux}}^{(l)}} \quad (\text{bias-free}).$$
  3. **1e stream update**:
     $$f^{(l)} = \operatorname{construct\_symmetric\_features}(h_1^{(l)}, h_{2,\text{emb}}^{(l)}, \text{nspins}, h_{\text{aux}}^{(l)})$$
     $$h_1^{\text{next}} = \tanh\!\big(f^{(l)} W_{\text{single}}^{(l)} + b_{\text{single}}^{(l)}\big), \qquad h_1^{(l+1)} = \operatorname{res}(h_1^{(l)}, h_1^{\text{next}}).$$
  4. **2e stream update** (executed iff $l < L - 1$ or `use_last_layer == True`):
     - For each 2e channel $c \in \{0\}$ (or $\{0, 1\}$ if `separate_spin_channels`):
       $$h_{2,c}^{\text{next}} = \tanh\!\big(h_{2,c}^{(l)} W_{\text{double},c}^{(l)} + b_{\text{double},c}^{(l)}\big), \qquad h_{2,c}^{(l+1)} = \operatorname{res}(h_{2,c}^{(l)}, h_{2,c}^{\text{next}}).$$
     - Note: in `params['layers']['streams'][l]['double']`, when `separate_spin_channels == False` it is a single dict `{'w', 'b'}`; when `True` it is a list of 2 dicts `[{'w', 'b'}, {'w', 'b'}]`; on the last layer when `use_last_layer == False`, `'double'` is omitted from `streams[L-1]`.
  5. **Optional e-ion stream update** (executed iff `electron_nuclear_aux_dims` and ($l < L - 1$ or `use_last_layer`)):
     $$h_{\text{ei}}^{(l+1)} = h_{\text{ei}}^{(l)} W_{\text{electron\_ion}}^{(l)} + b_{\text{electron\_ion}}^{(l)} \quad (\textbf{pure linear: NO } \tanh \textbf{ and NO residual!}).$$
- **Output `h_to_orbitals`**:
  - `use_last_layer == False`: $h_{\text{to\_orbitals}} = h_1^{(L)} \in \mathbb{R}^{N_e \times d_1^{(L-1)}}$.
  - `use_last_layer == True`: applies `streams[L]` convolutions + `construct_symmetric_features` on $(h_1^{(L)}, h_2^{(L)}, h_{\text{ei}}^{(L)})$ to produce $h_{\text{to\_orbitals}} \in \mathbb{R}^{N_e \times d_{\text{sym}}}$.

---

## 3. Psiformer Architecture (`psiformer.py`)

### 3.1 Configuration (`PsiformerOptions`, `psiformer.py:30-50, 335-433`)
- `num_layers: int = 2` ($L$), `num_heads: int = 4` ($H$), `heads_dim: int = 64` ($d_h$), `mlp_hidden_dims: Tuple[int, ...] = (256,)`, `use_layer_norm: bool = False`, `tf32: bool = False`.
- **Forced / default base options in `psiformer.make_fermi_net`**:
  - `full_det = True` (**always forced `True`**).
  - `jastrow = SIMPLE_EE` by default (`'default'` maps to `SIMPLE_EE`, unlike FermiNet's `NONE`!).
  - `envelope = make_isotropic_envelope()` by default.

### 3.2 Input Feature & Embedding Stage (`psiformer.py:267-331`)
Let $d_{\text{attn}} = H \cdot d_h$:
1. Evaluate `ae_features, _ = feature_layer.apply(ae, r_ae, ee, r_ee, **params['layers']['input'])`. **Two-electron features (`ee_features`) are completely unused**; inter-electron correlations arise solely through self-attention, envelopes/determinants, and the `SIMPLE_EE` Jastrow factor!
2. Append scalar electron spin (`spins[:, None]`):
   $$\text{features}[i, :] = \big[\, \text{ae\_features}[i, :],\; \text{spins}[i] \,\big] \in \mathbb{R}^{N_e \times (d_{1,\text{in}} + 1)}.$$
3. Bias-free linear embedding (`params['layers']['embed']` $\in \mathbb{R}^{(d_{1,\text{in}} + 1) \times d_{\text{attn}}}$):
   $$x^{(0)} = \text{features} \, W_{\text{embed}} \in \mathbb{R}^{N_e \times d_{\text{attn}}} \quad (\text{no bias, no activation}).$$

### 3.3 Self-Attention, LayerNorm & MLP Blocks (`psiformer.py:52-236`)
For each layer $l = 0, \dots, L - 1$:

1. **Multi-Head Self-Attention (`make_multi_head_attention`, all 4 matrices bias-free)**:
   - Parameters in `params['layers']['attention'][l]`:
     - `q_w`, `k_w`, `v_w`, `attn_output` $\in \mathbb{R}^{d_{\text{attn}} \times d_{\text{attn}}}$ (`include_bias=False`).
   - Projections reshaped to $(N_e, H, d_h)$:
     $$Q = \operatorname{reshape}(x W_Q, (N_e, H, d_h)), \quad K = \operatorname{reshape}(x W_K, (N_e, H, d_h)), \quad V = \operatorname{reshape}(x W_V, (N_e, H, d_h)).$$
   - Scaled dot-product attention logits of shape $(H, N_e, N_e)$:
     $$\Lambda_{h, i, j} = \frac{1}{\sqrt{d_h}} \sum_{m=0}^{d_h - 1} Q_{i, h, m} K_{j, h, m}.$$
   - Row-wise softmax along key axis $j$:
     $$A_{h, i, j} = \frac{\exp(\Lambda_{h, i, j} - \max_{j'} \Lambda_{h, i, j'})}{\sum_{j'=0}^{N_e - 1} \exp(\Lambda_{h, i, j'} - \max_{j''} \Lambda_{h, i, j''})}.$$
   - Attention-weighted values & output projection:
     $$U_{i, h, m} = \sum_{j=0}^{N_e - 1} A_{h, i, j} V_{j, h, m} \in \mathbb{R}^{N_e \times H \times d_h}, \qquad \operatorname{MHA}(x) = \operatorname{reshape}(U, (N_e, d_{\text{attn}})) \, W_{\text{attn\_output}}.$$

2. **Post-Attention Residual & Optional LayerNorm**:
   - **Unit residual scaling** (weight $1.0$, **NO** $1/\sqrt{2}$ factor):
     $$y = x + \operatorname{MHA}(x).$$
   - If `use_layer_norm == True`, apply **Post-LN** (`params['layers']['ln'][l][0]`):
     $$y \leftarrow \operatorname{LayerNorm}(y;\, \gamma_0^{(l)}, \beta_0^{(l)}).$$

3. **LayerNorm (`make_layer_norm`, `psiformer.py:52-70`)**:
   > **Note**: `ferminet` implements standard **LayerNorm** with mean centering and $\varepsilon = 10^{-5}$ (there is **no** RMSNorm in the codebase).
   For each electron $i \in \{0, \dots, N_e-1\}$ across feature axis $m \in \{0, \dots, d_{\text{attn}}-1\}$:
   $$\mu_i = \frac{1}{d_{\text{attn}}} \sum_{m=0}^{d_{\text{attn}}-1} z_{i, m}, \qquad \sigma_i^2 = \frac{1}{d_{\text{attn}}} \sum_{m=0}^{d_{\text{attn}}-1} (z_{i, m} - \mu_i)^2, \qquad \varepsilon = 10^{-5}$$
   $$\operatorname{LayerNorm}(z)_{i, m} = \gamma_m \frac{z_{i, m} - \mu_i}{\sqrt{\sigma_i^2 + \varepsilon}} + \beta_m$$
   Initialized with `scale` $\gamma = \mathbf{1}_{d_{\text{attn}}}$, `offset` $\beta = \mathbf{0}_{d_{\text{attn}}}$.

4. **MLP Block (`make_mlp`, `psiformer.py:150-175`)**:
   Let `mlp_hidden_dims` $= (m_0, \dots, m_{P-1})$. This defines **$P + 1$ biased linear layers** with dimensions:
   $$(d_{\text{attn}} \to m_0),\; (m_0 \to m_1),\; \dots,\; (m_{P-1} \to d_{\text{attn}}).$$
   > **CRITICAL PARITY RULE (`psiformer.py:171-173`)**: **Every** linear layer in `make_mlp` — **including the final projection $(m_{P-1} \to d_{\text{attn}})$** — has `include_bias=True` and applies $\tanh$!
   $$z^{(0)} = y, \qquad z^{(p+1)} = \tanh\!\big(z^{(p)} W_{\text{mlp}, p}^{(l)} + b_{\text{mlp}, p}^{(l)}\big) \quad \text{for } p = 0, \dots, P, \qquad \operatorname{MLP}(y) = z^{(P+1)}.$$

5. **Post-MLP Residual & Optional LayerNorm**:
   $$x^{(l+1)} = y + \operatorname{MLP}(y), \qquad \text{if } \text{use\_layer\_norm}: \;\; x^{(l+1)} \leftarrow \operatorname{LayerNorm}\!\big(x^{(l+1)};\, \gamma_1^{(l)}, \beta_1^{(l)}\big).$$

Final equivariant output passed to `networks.make_orbitals`: $h_{\text{to\_orbitals}} = x^{(L)} \in \mathbb{R}^{N_e \times d_{\text{attn}}}$.

---

## 4. Orbital Shaping, Envelopes, Jastrow & Slater Determinants

### 4.1 Orbital Projection & Assembly Pipeline (`networks.make_orbitals`, `networks.py:1144-1327`)
Let $S_{\text{eff}} = \max(\text{states}, 1)$, $K = \text{determinants}$, and $K_{\text{tot}} = K \cdot S_{\text{eff}}$.
For each active spin channel $c \in \{0, \dots, C_{\text{spin}}-1\}$ with $n_c > 0$ electrons:
- Column count per determinant: $N_{\text{col}, c} = N_e$ if `full_det == True` else $n_c$.
- Complex-orbital count per electron: $M_{\text{orb}, c} = K_{\text{tot}} \cdot N_{\text{col}, c}$.
- Linear output width: $D_{\text{lin}, c} = 2 M_{\text{orb}, c}$ if `complex_output == True` else $M_{\text{orb}, c}$.

Exact execution order in `orbitals_apply`:
1. **Pre-orbital envelope** (if `envelope.apply_type == PRE_ORBITAL`, i.e. `STO` or `STO_POLY`; forbids `bias_orbitals == True`):
   $$h_{\text{to\_orbitals}} \leftarrow \operatorname{envelope.apply}(\text{ae}, r_{ae}, r_{ee}, \text{**params['envelope']}) \odot h_{\text{to\_orbitals}} \in \mathbb{R}^{N_e \times d_{\text{orb\_in}}}.$$
2. **Split by active spin channels**: $h_{\text{orb}, c} \in \mathbb{R}^{n_c \times d_{\text{orb\_in}}}$ for $c = 0, \dots, C_{\text{spin}}-1$.
3. **Per-spin-channel linear orbital head** (`params['orbital'][c]`, `include_bias=options.bias_orbitals`):
   $$\Phi_{\text{raw}, c} = h_{\text{orb}, c} W_{\text{orb}, c} \; (+ \, b_{\text{orb}, c}) \in \mathbb{R}^{n_c \times D_{\text{lin}, c}}.$$
   *(Even when `full_det == True`, $\alpha$ and $\beta$ channels have **separate** $W_{\text{orb}, \alpha}, W_{\text{orb}, \beta}$ and separate `PRE_DETERMINANT` envelope parameters!)*
4. **Complex packing** (if `complex_output == True`):
   $$\Phi_c = \Phi_{\text{raw}, c}[:, 0::2] + i \, \Phi_{\text{raw}, c}[:, 1::2] \in \mathbb{C}^{n_c \times M_{\text{orb}, c}}.$$
5. **Pre-determinant envelope** (if `envelope.apply_type == PRE_DETERMINANT`):
   Split `ae, r_ae, r_ee` along axis 0 into active spin channels; for each $c$:
   $$\Phi_c \leftarrow \Phi_c \odot \operatorname{envelope.apply}(\text{ae}_c, r_{ae, c}, r_{ee, c}, \text{**params['envelope']}[c]) \quad (\text{shape } (n_c, M_{\text{orb}, c})).$$
6. **Reshape & transpose into determinant blocks**:
   $$\Phi_c \xrightarrow{\text{reshape}} (n_c, K_{\text{tot}}, N_{\text{col}, c}) \xrightarrow{\text{transpose}(1, 0, 2)} A_c \in \mathbb{F}^{K_{\text{tot}} \times n_c \times N_{\text{col}, c}}.$$
   - If `full_det == True`: concatenate active channels along electron row axis 1:
     $$\text{orbitals} = \big[\, \operatorname{concat}([A_0, \dots, A_{C_{\text{spin}}-1}], \text{axis}=1) \,\big], \quad \text{single tensor of shape } (K_{\text{tot}}, N_e, N_e).$$
   - If `full_det == False`: keep list of $C_{\text{spin}}$ block-diagonal tensors $[A_0, (A_1)]$ of shapes $(K_{\text{tot}}, n_c, n_c)$.
7. **Multiplicative Jastrow scaling**:
   If `jastrow != NONE`, scalar $J(R) = \operatorname{jastrow\_apply}(\text{ee}, \text{params['jastrow']}, \text{nspins})$ multiplies every orbital matrix entry by $\exp(J(R) / N_e)$:
   $$A_b \leftarrow A_b \cdot \exp\!\left(\frac{J(R)}{N_e}\right).$$
   Since $\det(e^{J/N_e} A) = e^J \det(A)$ (for `full_det` $N_e \times N_e$, or product of $n_\alpha \times n_\alpha$ and $n_\beta \times n_\beta$ with $n_\alpha + n_\beta = N_e$), this adds $+J(R)$ to $\ln|\Psi(R)|$ while keeping `orbitals_apply` self-contained for HF pretraining.

### 4.2 Determinant Summation in Log-Domain (`slogdet` & `logdet_matmul`, `network_blocks.py:109-177`)
Given sequence `xs` of determinant tensors (length 1 for `full_det`, length $C_{\text{spin}}$ for spin-factored), each of shape $(K, n_b, n_b)$, and optional weights `w` (`None` in both FermiNet and Psiformer, meaning uniform sum $\sum_{k=0}^{K-1} D_k$):

1. **$1 \times 1$ Linear Fast-Path**: Matrices with $n_b = 1$ are **not** converted to log-domain (preventing $\ln(0)$ instabilities on single-electron spin channels):
   $$\text{det1d}_k = \prod_{A \in \text{xs}:\, n_b = 1} A[k, 0, 0] \quad (\text{or } 1 \text{ if no } n_b = 1 \text{ blocks}).$$
2. **$n_b > 1$ `slogdet` Reduction**:
   $$\text{phase\_in}_k = \prod_{A \in \text{xs}:\, n_b > 1} s_k(A), \qquad \text{logdet}_k = \sum_{A \in \text{xs}:\, n_b > 1} \ln|\det A[k]|$$
   (with $\text{phase\_in} = 1, \text{logdet} = 0$ if all blocks have $n_b = 1$; note $s_k(A) \in \{-1, 0, +1\}$ for real, $e^{i\theta_k} \in \mathbb{C}$ for complex).
3. **Log-Sum-Exp Combination**:
   $$L_{\max} = \max_{0 \le k < K} \text{logdet}_k, \qquad \tilde{D}_k = \text{phase\_in}_k \cdot \text{det1d}_k \cdot \exp(\text{logdet}_k - L_{\max}), \qquad Z = \begin{cases} \sum_{k=0}^{K-1} \tilde{D}_k, & w \text{ is None} \\ (\tilde{D} \, w)[0], & \text{otherwise.} \end{cases}$$
   $$\text{phase\_out} = \begin{cases} \operatorname{angle}(Z) \in (-\pi, \pi], & Z \in \mathbb{C} \\ \operatorname{sign}(Z) \in \{-1, 0, +1\}, & Z \in \mathbb{R} \end{cases}, \qquad \text{log\_out} = \ln|Z| + L_{\max}.$$

### 4.3 Excited-State Multi-State Wrappers (`networks.py:1333-1441`)
When `options.states == S > 0`:
- `network.apply` reshapes each orbital tensor $(S \cdot K, n_b, n_b) \to (S, K, n_b, n_b)$ and vmaps `logdet_matmul` over axis 0, returning `(phase_vec, log_vec)` of shape `(S,)`.
- Meta-wrappers taking concatenated $S$-state coordinates `pos` of shape $(S \cdot N_e \cdot d,)$ and `spins` of shape $(S \cdot N_e,)$:
  1. `make_state_matrix(signed_network, S)`: evaluates `signed_network` at each state walker $\mathbf{R}^{(j)}$ ($j = 0, \dots, S-1$), returning `(sign_mat, log_mat)` of shape $(S, S)$ where entry $[j, i]$ (note: `vmap` over input index 0 gives row $j$ = walker $j$, col $i$ = state ansatz $\Psi_i(\mathbf{R}^{(j)})$!).
  2. `make_state_trace(signed_network, S)`: returns scalar $\operatorname{tr}(\text{log\_mat}) = \sum_{j=0}^{S-1} \ln|\Psi_j(\mathbf{R}^{(j)})|$ (used for joint $S$-walker MCMC sampling).
  3. `make_total_ansatz(signed_network, S, complex_output)`: forms the meta-Slater determinant $\det[\Psi_i(\mathbf{R}^{(j)})]$ using shift $L_{\max} = \max_{j,i} \text{log\_mat}_{j,i}$:
     - Real: `(sign_out, log_out) = slogdet(sign_mat * exp(log_mat - L_max))`, `log_out += S * L_max`.
     - Complex: `(s, log_out) = slogdet(exp(log_mat + 1j * sign_mat - L_max))`, `sign_out = angle(s)`, `log_out += S * L_max`.

### 4.4 All Envelope Types (`envelopes.py` & `pbc/envelopes.py`)
Every built-in envelope has `is_single_electron_local = True` (output row $i$ depends ONLY on electron $i$'s nuclear displacements $\text{ae}[i, :, :]$).

Let `_apply_covariance(ae, sigma)` (`envelopes.py:93-101`) denote the tensor contraction:
$$u_{i, I, \beta, m} = \sum_{\alpha=0}^{d-1} \text{ae}[i, I, \alpha] \, \Sigma[\alpha, \beta, I, m] \qquad (\texttt{einsum('iId,dbIm->iIbm', ae, sigma)}).$$

| Label / Factory | `apply_type` | Parameter Shapes & Initial Values | Exact Formula for $\text{env}[i, m]$ ($i \in [0, N)$, $m \in [0, D)$) |
| :--- | :--- | :--- | :--- |
| `ISOTROPIC` | `PRE_DETERMINANT` | List over $c$: `pi`: $(N_a, D_c) = \mathbf{1}$, `sigma`: $(N_a, D_c) = \mathbf{1}$ | $\displaystyle \sum_{I=0}^{N_a-1} \pi_{I,m} \exp\!\big(-\sigma_{I,m} r_{ae}[i,I,0]\big)$ |
| `BOTTLENECK(nenv=16)` | `PRE_DETERMINANT` | List over $c$: `pi`: $(N_a, N_{\text{env}}) = \mathbf{1}$, `sigma`: $(N_a, N_{\text{env}}) = \mathbf{1}$, `w`: $(N_{\text{env}}, D_c) = \frac{1}{N_{\text{env}}}\mathbf{1}$ | $\displaystyle \sum_{b=0}^{N_{\text{env}}-1} \left(\sum_{I=0}^{N_a-1} \pi_{I,b} \exp\!\big(-\sigma_{I,b} r_{ae}[i,I,0]\big)\right) W_{b,m}$ |
| `DIAGONAL` | `PRE_DETERMINANT` | List over $c$: `pi`: $(N_a, D_c) = \mathbf{1}$, `sigma`: $(N_a, d, D_c) = \mathbf{1}$ | $\displaystyle \sum_{I=0}^{N_a-1} \pi_{I,m} \exp\!\left(-\sqrt{\sum_{\alpha=0}^{d-1} (\text{ae}_{i,I,\alpha} \sigma_{I,\alpha,m})^2}\right)$ |
| `FULL` | `PRE_DETERMINANT` | List over $c$: `pi`: $(N_a, D_c) = \mathbf{1}$, `sigma`: $(d, d, N_a, D_c) = I_d \otimes \mathbf{1}_{N_a \times D_c}$ | $\displaystyle \sum_{I=0}^{N_a-1} \pi_{I,m} \exp\!\big(-\|\mathbf{u}_{i,I,:,m}\|_2\big)$ |
| `NULL` | `PRE_DETERMINANT` | List over $c$: `{}` | $\mathbf{1}_{(1,)}$ (broadcast multiplicative identity $1.0$) |
| `STO` | `PRE_ORBITAL` | Single dict ($D = d_{\text{orb\_in}}$): `pi`: $(N_a, D) = \mathbf{0}$, `sigma`: $(d, d, N_a, D) = I_d \otimes \mathbf{1}$, `n`: $(N_a, D) = -50\cdot\mathbf{1}$ | $\displaystyle \sum_{I=0}^{N_a-1} \pi_{I,m} \exp\!\big(-r^{(\Sigma)}_{i,I,m} + e^{n_{I,m}} \ln r^{(\Sigma)}_{i,I,m}\big)$, $r^{(\Sigma)}_{i,I,m} = \|\mathbf{u}_{i,I,:,m}\|_2$ *(Note: `pi` inits to **0**!)* |
| `STO_POLY` | `PRE_ORBITAL` | Single dict ($D = d_{\text{orb\_in}}$): `pi`: $(N_a, D, 5) = \mathbf{0}$, `sigma`: $(d, d, N_a, D) = I_d \otimes \mathbf{1}$ | $\displaystyle \sum_{I=0}^{N_a-1} \exp\!\big(-r^{(\Sigma)}_{i,I,m}\big) \sum_{p=0}^{4} \pi_{I,m,p} \big(r^{(\Sigma)}_{i,I,m}\big)^p$ |
| `pbc.make_multiwave_envelope(kpoints)` | `PRE_DETERMINANT` | List over $c$: `sigma`: $(2 N_k, D_c)$, row 0 $= 1.0$, rows $1..2N_k-1 = 0.0$ | $\displaystyle \sum_{I=0}^{N_a-1} \sum_{q=0}^{N_k-1} \Big[\sigma_{q,m}^2 \cos(\mathbf{k}_q \cdot \text{ae}_{i,I}) + \sigma_{N_k + q, m}^2 \sin(\mathbf{k}_q \cdot \text{ae}_{i,I})\Big]$ |

> **PBC Multiwave Envelope Parity Notes (`pbc/envelopes.py:31-128`)**:
> 1. **`cos` block precedes `sin` block** (`[cos(ae @ K.T), sin(ae @ K.T)]`), **opposite** to `pbc/feature_layer.py` (`[sin, cos]`), and **not** interleaved (`2q, 2q+1`) despite the docstring!
> 2. **Squared weights**: `env = waves @ (sigma ** 2.0)` squares `sigma` elementwise before matrix multiplication!
> 3. **`make_kpoints(lattice, spins, min_kpoints=None, ndim=3)`**:
>    - Sets `min_kpoints = sum(spins)` if `None` (raises `ValueError` if `< sum(spins)`), $G = 2\pi L^{-1}$, `dk = 1 + 1e-5`, `max_k = int(ceil(min_kpoints * dk) ** (1 / ndim))`.
>    - Generates integer tuples $\mathbf{n} \in \{-\text{max\_k}, \dots, \text{max\_k}\}^d$ (axis ordinals sorted by `abs`), maps $\mathbf{k} = \mathbf{n} G^T$, sorts by $\|\mathbf{k}\|_2$ ascending, and keeps full shells $\|\mathbf{k}\|_2 \le \|\mathbf{k}_{\text{min\_kpoints}-1}\|_2 \cdot (1 + 10^{-5})$.

### 4.5 All Jastrow Types (`jastrows.py:1-159`)
`JastrowType` enum has two values:
1. **`JastrowType.NONE`**: no parameters, no operation ($J(R) \equiv 0$).
2. **`JastrowType.SIMPLE_EE`** (`make_simple_ee_jastrow(lattice, ndim)`):
   - Parameters: `{'ee_par': ones((1,)), 'ee_anti': ones((1,))}` $\equiv (\alpha_\parallel, \alpha_\perp)$, initialized to $(1.0, 1.0)$.
   - Pairwise distance $r_{ij}$:
     - OBC (`lattice is None`): Euclidean $\|\mathbf{r}_j - \mathbf{r}_i\|_2$.
     - PBC (`lattice is not None`): periodic norm $\frac{1}{2\pi}\sqrt{\mathbf{a}^T (L^T L) \mathbf{a} + \mathbf{b}^T (L^T L) \mathbf{b}}$ on $\mathbf{s}_{ij} = L^{-1}(\mathbf{r}_j - \mathbf{r}_i)$.
   - Exact $d$-dimensional Kato electron-electron cusp constants:
     $$c_\parallel = \frac{1}{d + 1} \;\; \left(=\frac{1}{4} \text{ for } d=3\right), \qquad c_\perp = \frac{1}{d - 1} \;\; \left(=\frac{1}{2} \text{ for } d=3\right).$$
   - Rational cusp basis function ($f(0) = -c\alpha$, $f'(0^+) = +c$, $\lim_{r\to\infty} f(r) = 0$):
     $$f(r; c, \alpha) = -\frac{c \, \alpha^2}{\alpha + r}.$$
   - Total Jastrow exponent summed over **unique unordered pairs $i < j$**:
     $$J(R) = \sum_{0 \le i < j < n_\alpha} f(r_{ij}; c_\parallel, \alpha_\parallel) \;+\; \sum_{n_\alpha \le i < j < N_e} f(r_{ij}; c_\parallel, \alpha_\parallel) \;+\; \sum_{i=0}^{n_\alpha - 1} \sum_{j=n_\alpha}^{N_e - 1} f(r_{ij}; c_\perp, \alpha_\perp).$$

---

## 5. `sto.py`, `symmetry.py` & `single_electron.py`

### 5.1 `sto.py`: Reverse-Fit STO-6G Constants
Defines `STO_6G_COEFFS`: a static lookup dictionary mapping all 20 elements $Z = 1 \dots 20$ (`H, He, Li, Be, B, C, N, O, F, Ne, Na, Mg, Al, Si, P, S, Cl, Ar, K, Ca`) to valence/core subshell keys (`'1s'`, `'2s'`, `'2p'`, `'3s'`, `'3p'`, `'4s'`, `'4p'`) with float64 pairs $(\zeta, c)$ representing Slater-type orbital exponent $\zeta$ and normalization prefactor $c$.
- *(Source quirk to preserve if ported verbatim: `'Na'` and `'Mg'` have identical entries in `sto.py:89-107`; `sto.py` is currently standalone and not imported by other modules.)*

### 5.2 `symmetry.py`: Hermitian Class-Sum Operators, PSD Penalties & Hard Projectors
Eliminates near-degenerate irrep mixing (including degenerate 2D $E$ and 3D $T$ irreps without gradient heating) via self-inverse conjugacy class-sum operators $K_C = \frac{1}{|C|} \sum_{g \in C} U(g)$, which act by Schur's lemma as scalar $\lambda_\Gamma = \chi^{(\Gamma)}(C) / d_\Gamma$ on every irrep $\Gamma$.

1. **Coordinate Transform & Nuclear Frame Validation**:
   For $M \in O(3)$ and origin $\mathbf{o} \in \mathbb{R}^3$ (default $(0,0,0)$):
   $$\mathbf{r}'_i = (\mathbf{r}_i - \mathbf{o}) M^T + \mathbf{o} \quad \Longleftrightarrow \quad \mathbf{r}'_i = M(\mathbf{r}_i - \mathbf{o}) + \mathbf{o}.$$
   `verify_nuclear_symmetry(atoms, charges, M, origin, tol=1e-4)` checks that every transformed nucleus $(\mathbf{A}_I - \mathbf{o}) M^T + \mathbf{o}$ matches an atom of identical charge within `tol`.

2. **Primitive $3 \times 3$ Orthogonal Generators & `SymmetryOp` Kinds**:
   - `mirror_matrix(axis)`: $I_3$ with entry `[axis, axis] = -1.0` (`kind='involution'`).
   - `inversion_matrix()`: $-I_3$ (`kind='involution'`).
   - `rotation_matrix(axis, angle)`: right-handed Rodrigues matrix around unit $\mathbf{u} = (x, y, z)$. `make_rotation_op(axis, angle, target, weight)`: if $|\sin(\text{angle})| < 10^{-6}$, single-matrix `'involution'`; else 2-matrix `'rotation'` $(C(\theta), C(-\theta))$ representing $K = \frac{1}{2}(U(\theta) + U(-\theta))$.
   - `make_class_sum_op(matrices, target, weight)`: validates self-inverse Hermiticity ($\forall M \in C, \exists M' \in C: \|M^T - M'\|_\infty \le 10^{-6}$).
   - `make_random_so3_op(weight)`: `random_so3_matrix(key)` draws $q \sim \mathcal{N}(0, I_4)$, normalizes $\hat{q} = (w, x, y, z) = q / \max(\|q\|_2, 10^{-12})$, and forms the quaternion rotation $Q \in SO(3)$ enforcing $L = 0$ ($S$-state) via $2(I - \frac{1}{2}(U(Q) + U(Q^T)))$.

3. **Group-Algebra Squared PSD Penalty (`expand_squared_class_op` & `make_symmetry_penalty`)**:
   Expands $(K_C - \lambda I)^2$ analytically in the group algebra (avoiding $1/\Psi^2$ infinite-variance local estimators!):
   $$(K_C - \lambda I)^2 = \lambda^2 I - \frac{2\lambda}{|C|} \sum_{g \in C} U(g) + \frac{1}{|C|^2} \sum_{g \in C} \sum_{h \in C} U(g h) = c_0 I + \sum_{m=1}^{M_{\text{uniq}}} \alpha_m U(g_m).$$
   - `_deduplicate_terms` merges matrices across **all** weighted static operators $\sum_p w_p (K_{C_p} - \lambda_p I)^2$ within `atol=1e-6` (`|coeff| > 1e-12`), so each distinct $g_m R$ is evaluated **only once**!
   - Wavefunction ratio with optional clipping (`log_ratio_clip = 30.0` default):
     $$\Delta l_g = \operatorname{clip}(l_g - l_0, -c_{\text{clip}}, +c_{\text{clip}}), \qquad \rho_g(R) = \frac{\Psi(gR)}{\Psi(R)} = \begin{cases} \exp(\Delta l_g + i(s_g - s_0)), & \text{complex} \\ s_0 s_g \exp(\Delta l_g), & \text{real.} \end{cases}$$
   - Single-state local penalty (`states == 0`):
     $$a_{\text{loc}}(R) = c_0^{\text{tot}} + \sum_{m=1}^{M_{\text{uniq}}} \beta_m \rho_{g_m}(R) \;+\; w_{\text{so3}}\big(2 - \rho_Q(R) - \rho_{Q^T}(R)\big).$$
     Added directly to local energy $E_{\text{eff}}(R) = E_L(R) + w_{\text{symm}} a_{\text{loc}}(R)$ (exact Hellmann-Feynman parameter gradient!).
   - Multi-state local operator matrix (`states == S > 0`): evaluates $(S, S)$ `state_matrix` $\Psi_0$ (shifted by $L_{\max} = \max l_0$), accumulates $\text{Acc} = c_0^{\text{tot}} \Psi_0 + \sum_m \beta_m \Psi_{g_m} + \dots$, and returns $\Psi_0^{-1} \text{Acc} \in \mathbb{F}^{S \times S}$.

4. **Complete $D_{6h}$ Character Table & Projectors (`symmetry.py:257-406`)**:
   Mulliken/QUESTDB convention ($\sigma_v$ through opposite atoms, $\sigma_d$ bisecting bonds; if `primary_axis == 'y'`, $\sigma_x = \sigma_v, \sigma_y = \sigma_d$; if `'x'`, $\sigma_x = \sigma_d, \sigma_y = \sigma_v$, and $\sigma_z = \sigma_h = p_{\text{inv}} \chi_{C_2}/d_\Gamma$):

   | Irrep | $d_\Gamma$ | $\chi_{C_6}$ | $\chi_{C_3}$ | $\chi_{C_2}$ | $\chi_{\sigma_v}$ | $\chi_{\sigma_d}$ | $p_{\text{inv}}$ | 2D $E$ real $(\sigma_v, \sigma_d)$ components `(comp 0, comp 1)` |
   | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
   | `A1g` / `A1u` | 1 | $+1$ | $+1$ | $+1$ | $+1$ / $-1$ | $+1$ / $-1$ | $+1$ / $-1$ | — |
   | `A2g` / `A2u` | 1 | $+1$ | $+1$ | $+1$ | $-1$ / $+1$ | $-1$ / $+1$ | $+1$ / $-1$ | — |
   | `B1g` / `B1u` | 1 | $-1$ | $+1$ | $-1$ | $-1$ / $+1$ | $+1$ / $-1$ | $+1$ / $-1$ | — |
   | `B2g` / `B2u` | 1 | $-1$ | $+1$ | $-1$ | $+1$ / $-1$ | $-1$ / $+1$ | $+1$ / $-1$ | — |
   | `E1g` / `E1u` | 2 | $+1$ | $-1$ | $-2$ | $0$ | $0$ | $+1$ / $-1$ | `((-1, +1), (+1, -1))` |
   | `E2g` | 2 | $-1$ | $-1$ | $+2$ | $0$ | $0$ | $+1$ | `((+1, +1), (-1, -1))` |
   | `E2u` | 2 | $-1$ | $-1$ | $+2$ | $0$ | $0$ | $-1$ | `((-1, -1), (+1, +1))` (`Au`, `B1u`) |

   - Hard projectors (`make_projected_network`): evaluates $\Psi_{\text{proj}}(R) = \sum_m c_m \Psi(g_m R)$ using stop-gradient shift $L_{\text{shift}} = \operatorname{stop\_grad}(\max_{m:\, c_m \neq 0} l_m)$ so analytic spatial gradients and Laplacians remain exact everywhere. Modes: `'c3_a'` $(\frac{1}{3}I + \frac{1}{3}C_3^+ + \frac{1}{3}C_3^-)$, `'c3_e'` $(\frac{2}{3}I - \frac{1}{3}C_3^+ - \frac{1}{3}C_3^-)$, `'d6h:<irrep>'` (up to 24 elements $\frac{d_\Gamma}{24}\sum_{g \in D_{6h}} \chi^{(\Gamma)}(g) U(g)$), `'custom'`.
   - Diagnostics (`make_symmetry_observable` & `summarize_symmetry_stats`): returns `(N_static_ops, 2)` per walker containing $[\operatorname{Re}(k_i),\, |k_i|^2]$ where $k_i(R) = \frac{1}{|C_i|}\sum_{g \in C_i} \rho_g(R)$; reports `err = |E[k_i] - target_i|`, `var = max(0, E[|k_i|^2] - E[k_i]^2)`, and `passed = (max_err < 0.01) and (max_var < 0.01)`.

### 5.3 `single_electron.py`: Exact Incremental Single-Electron Ratio Evaluators
Computes exact $(\text{sign\_ratio\_or\_dphase},\, \Delta\ln|\Psi|)$ when moving a single electron $e \in \{0, \dots, N_e-1\}$ from $\mathbf{r}_e \to \mathbf{r}'_{e,q}$ across $C$ active `(walker, electron)` pairs and $N_q$ quadrature points ($M = C \cdot N_q$ total evaluations, e.g. for non-local ECP spherical quadrature).

1. **Auto-Discovery Rules (`make_single_electron_fn`, `single_electron.py:1283-1343`)**:
   Returns `None` (falling back to full `signed_f`) unless: `options.ndim == 3`, `feature_layer.apply_single_electron is not None`, `envelope.is_single_electron_local == True`, `jastrow in {NONE, SIMPLE_EE}`, and (for FermiNet) all SchNet/auxiliary flags are empty/zero.

2. **FermiNet Incremental Algorithm (`make_ferminet_single_electron_fn`)**:
   - **`precompute` cache** (memory $O(L N_e d_2)$, **no** $O(L N_e^2 d_2)$ tensor stored!):
     `pos_3d`, `atoms`, `h1_0_base` $(N_e, d_1^{(0)})$, `pre0_base` $(N_e, d_1^{(1)})$, `g2_bases` (tuple of $L$ [or $L+1$] tuples of spin-channel means $(N_e, d_2^{(l)})$), `env_base`, and Jastrow-free `(denom_sign, denom_log)`.
   - **Amortized old-row recomputation**: For each active `(walker, e)` pair, recomputes old row `h2[e, :]` across all layers **once** in $O(N_e)$ (shared across all $N_q$ quadrature points!).
   - **$O(N_e)$ 2e propagation & `g2` update**: Propagates only the $2 N_e$ pairs `[h2_row_new; h2_col_new]` (`ee[e, j] = r_j - r'_e` and `ee[j, e] = r'_e - r_j`). Updates `g2`:
     - For $i \neq e$: adds `(h2_row_new[i] - h2_row_old[i]) / n_{spin(e)}` to `g2[spin(e)][i]`.
     - For $i = e$: overwrites `g2[c][e] = mean_{j in ch c} h2_col_new[j]`.
   - **Split-weight 1e linear layer**: Partitions $W_{\text{single}}^{(l)} = [W_{\text{self}};\, W_{g1,0};\, (W_{g1,1});\, W_{g2}]$ so `construct_symmetric_features` is never materialized:
     $$\text{pre}^{(l)} = h_1^{(l)} W_{\text{self}} + g_2^{(l)} W_{g2} + b + \sum_{c=0}^{C_{\text{spin}}-1} \mathbf{1}_{N_e} \big(\bar{h}_{1,c}^{(l)} W_{g1,c}\big).$$
     At Layer 0, `pre0` is updated incrementally in $O(N_e d_2^{(0)} d_1^{(1)})$ from `pre0_base` via $\Delta h_{1,e}^{(0)}$ and $\Delta g_2^{(0)}$!
   - **Zero-copy $O(1)$ envelope & $O(N_e)$ Jastrow delta**: Multiplies unperturbed rows by cached `env_base` and evaluates the envelope **only on moved row $e$**; adds $\Delta J = \sum_{j \neq e} [f(r'_{ej}) - f(r_{ej})]$ directly to $\Delta \ln|\Psi|$.

3. **Psiformer Incremental Algorithm (`make_psiformer_single_electron_fn`)**:
   - **`precompute` cache**: `x0` $(N_e, d_{\text{attn}})$, `q0, k0, v0` $(N_e, H, d_h)$, `logits0` $(H, N_e, N_e)$, `env_base`, `(denom_sign, denom_log)`.
   - **Layer-0 $O(N_e)$ attention update**: Evaluates `x0_e, q0_e, k0_e, v0_e` only for electron $e$; updates row $e$ (`q0_e . k0`), column $e$ (`q0 . k0_e`), and diagonal $(e, e)$ (`q0_e . k0_e`) of `logits0`; computes softmax $W_0$ and forms attention output without copying $V_0$:
     $$\text{attn}_0[t, h, :] = \sum_{T} W_{0}[h, t, T] V_0^{\text{old}}[T, h, :] + W_0[h, t, e] \big(V_0^{\text{new}}[e, h, :] - V_0^{\text{old}}[e, h, :]\big).$$
   - Propagates Layers $1 \dots L-1$ as flat $(C \cdot N_q)$ batched GEMMs, followed by zero-copy envelope and $O(N_e)$ Jastrow delta.

4. **SCF / Hartree-Fock $O(N_s)$ Sherman-Morrison Evaluator (`make_scf_single_electron_fn`)**:
   - **`precompute`**: Evaluates GTO basis `ao` $(N_e, N_{\text{basis}})$, forms $M_\alpha = \text{ao}_{:\alpha} C_\alpha$, $M_\beta = \text{ao}_{\alpha:} C_\beta$, computes `(s_s, l_s) = slogdet(M_s)` and **cofactor matrix** $\text{cofac}_s = (M_s^{-1})^T \in \mathbb{R}^{n_s \times n_s}$.
   - **Slater-node singularity guard**: `valid_s = isfinite(l_s) & (s_s != 0) & all(isfinite(cofac_s))`. If invalid (walker on a node or distant electron), sets `cofac_s = 0`, `denom_sign = 0`, `denom_log = -inf` (zero NaNs!).
   - **`O(N_s)` Matrix Determinant Lemma ratio**: Evaluates GTOs **only** at `new_positions` $(C \cdot N_q, 3)$, projects $\mathbf{v}_s = \text{ao}_{\text{new}} C_s$, and computes the exact determinant ratio via a single dot product:
     $$\frac{\det M'_s}{\det M_s} = \sum_{m=0}^{n_s - 1} v_{s, m} \, \text{cofac}_s[e_{\text{local}}, m], \qquad \Delta\ln|\Psi| = \ln\max(|\text{ratio}|, \text{finfo.tiny}) \;\; (-\infty \text{ if } 0).$$

---

## 6. C++ High-Performance Design & Analytical Forward-Laplacian Jet Specification

To achieve $10\times\text{--}50\times$ speedup over JAX on AVX-512 / MKL hardware (`hpc-core`'s `jet.hpp`), we replace nested AD (`3 N_e` JVP tangents + reverse-mode Hessians) with a **fused analytical Forward-Laplacian Jet** through the entire network.

### 6.1 Contiguous `(D + 2) x M` Jet Representation
Let $D = d \cdot N_e = 3 N_e$. Every intermediate feature tensor $X \in \mathbb{R}^{M}$ (where $M$ flattens electron/pair and channel indices, e.g. $M = N_e \cdot d_1$ or $N_e^2 \cdot d_2$) is stored as a **64-byte-aligned contiguous matrix** $\mathcal{J}(X) \in \mathbb{R}^{(D + 2) \times M}$:
- Row `0`: value $X \in \mathbb{R}^M$
- Rows `1 .. D`: spatial gradient $\nabla_R X \in \mathbb{R}^{D \times M}$ (row $1 + 3k + \alpha$ is $\frac{\partial X}{\partial r_{k,\alpha}}$)
- Row `D + 1`: total spatial Laplacian $\Delta_R X = \sum_{\mu=0}^{D-1} \frac{\partial^2 X}{\partial R_\mu^2} \in \mathbb{R}^M$.

### 6.2 Analytical Jet Seeding at the Feature Layer
1. **Molecular OBC (`construct_input_features` + `make_ferminet_features`, $d = 3$)**:
   - Electron-atom pair $(i, I)$ with $\mathbf{u} = \mathbf{r}_i - \mathbf{A}_I$, $r = \|\mathbf{u}\|_2$, unit vector $\hat{\mathbf{u}} = \mathbf{u} / r$:
     - Non-zero gradients exist **only** for electron $i$'s 3 coordinates ($\mu = 3i + \alpha$, $\alpha \in \{0,1,2\}$):
       $$\nabla_{\mathbf{r}_i} u_\beta = \mathbf{e}_\beta, \quad \Delta_R u_\beta = 0, \qquad \nabla_{\mathbf{r}_i} r = \hat{\mathbf{u}}, \quad \Delta_R r = \frac{d - 1}{r} = \frac{2}{r}.$$
     - If `rescale_inputs == True`, let $\tilde{r} = \ln(1 + r)$ and $\mathbf{w} = \mathbf{u} \frac{\ln(1+r)}{r} = s(r)\mathbf{u}$:
       $$\nabla_{\mathbf{r}_i} \tilde{r} = \frac{\hat{\mathbf{u}}}{1 + r}, \qquad \Delta_R \tilde{r} = \frac{(d - 1) + (d - 2) r}{r (1 + r)^2} = \frac{2 + r}{r(1 + r)^2}$$
       $$\frac{\partial w_\beta}{\partial r_{i,\alpha}} = s(r)\delta_{\alpha\beta} + s'(r)\frac{u_\alpha u_\beta}{r}, \qquad \Delta_R w_\beta = \big(r s''(r) + (d + 1) s'(r)\big) \hat{u}_\beta$$
       where $s'(r) = \frac{1}{r(1+r)} - \frac{\ln(1+r)}{r^2}$, $s''(r) = \frac{2\ln(1+r)}{r^3} - \frac{2 + 3r}{r^2(1+r)^2}$, and for $d = 3$, $r s''(r) + 4 s'(r) = \frac{2 + r}{r(1 + r)^2} - \frac{2\ln(1+r)}{r^2}$ (use 6th-order Taylor series $s(r) \approx 1 - \frac{r}{2} + \frac{r^2}{3} - \frac{r^3}{4}$ for $r < 10^{-5}$ to avoid catastrophic cancellation).
   - Electron-electron pair $(i, j)$ ($i \neq j$) with $\mathbf{v} = \mathbf{r}_j - \mathbf{r}_i$, $r = \|\mathbf{v}\|_2$, $\hat{\mathbf{v}} = \mathbf{v} / r$:
     - Non-zero gradients exist **only** for $\mathbf{r}_j$ ($+$ sign) and $\mathbf{r}_i$ ($-$ sign), doubling the Laplacian!
       $$\nabla_{\mathbf{r}_j} \mathbf{v} = +I_3, \quad \nabla_{\mathbf{r}_i} \mathbf{v} = -I_3, \quad \Delta_R \mathbf{v} = \mathbf{0}$$
       $$\nabla_{\mathbf{r}_j} r = +\hat{\mathbf{v}}, \quad \nabla_{\mathbf{r}_i} r = -\hat{\mathbf{v}}, \quad \Delta_R r = \Delta_{\mathbf{r}_i} r + \Delta_{\mathbf{r}_j} r = \frac{2(d - 1)}{r} = \frac{4}{r}.$$
       *(For `rescale_inputs == True` on $i \neq j$, $\nabla_{\mathbf{r}_j} = -\nabla_{\mathbf{r}_i}$ as above and $\Delta_R = 2 \Delta_{\mathbf{r}_j}$! For $i = j$, value, grad, and lap are all $0$.)*

2. **PBC Periodic Features (`pbc/feature_layer.py`)**:
   Let $\mathbf{s} = B \mathbf{u}$ ($\mathbf{u} = \mathbf{r}_i - \mathbf{A}_I$ with factor $\eta = 1$, or $\mathbf{u} = \mathbf{r}_j - \mathbf{r}_i$ with $\nabla_{\mathbf{r}_j} = -\nabla_{\mathbf{r}_i}$ and Laplacian factor $\eta = 2$). Let $\mathbf{b}_m^T$ denote row $m$ of $B = L^{-1}$, with $\|\mathbf{b}_m\|_2^2 = (B B^T)_{mm}$:
   - $\sin(2\pi s_m)$: $\nabla_{\mathbf{u}} = 2\pi \cos(2\pi s_m) \mathbf{b}_m$, $\Delta_R = -\eta (2\pi)^2 \|\mathbf{b}_m\|_2^2 \sin(2\pi s_m)$.
   - $\cos(2\pi s_m)$: $\nabla_{\mathbf{u}} = -2\pi \sin(2\pi s_m) \mathbf{b}_m$, $\Delta_R = -\eta (2\pi)^2 \|\mathbf{b}_m\|_2^2 \cos(2\pi s_m)$.
   - Periodic norm $\rho = \frac{1}{2\pi}\sqrt{Q(\mathbf{s})}$ where $Q(\mathbf{s}) = \mathbf{a}^T M \mathbf{a} + \mathbf{b}^T M \mathbf{b}$:
     Compute $\frac{\partial Q}{\partial s_m}$ and $\frac{\partial^2 Q}{\partial s_m \partial s_n}$ in fractional space ($d=3$), push to Cartesian via $\nabla_{\mathbf{u}} Q = B^T \nabla_{\mathbf{s}} Q$ and $\Delta_R Q = \eta \operatorname{tr}(B B^T \nabla_{\mathbf{s}}^2 Q)$, then apply scalar chain rule $\nabla \rho = \frac{\nabla Q}{8\pi^2 \rho}$, $\Delta \rho = \frac{\Delta Q}{8\pi^2 \rho} - \frac{\|\nabla Q\|^2}{32\pi^4 \rho^3}$.

### 6.3 Fused Single-GEMM Linear Layers & Split-Weight FermiNet Streams
1. **Linear Jet = ONE `cblas_dgemm`**:
   For $\mathcal{J}(X) \in \mathbb{R}^{N_{\text{rows}} \times (D+2) \times M_{\text{in}}}$ (reshaped to $((N_{\text{rows}}(D+2)) \times M_{\text{in}})$ if layout is `[item, jet_comp, feat]`, or `[jet_comp, item, feat]` $\in \mathbb{R}^{((D+2)N_{\text{rows}}) \times M_{\text{in}}}$):
   $$\mathcal{J}(Y) = \mathcal{J}(X) \, W + \mathbf{e}_0 b^T$$
   computes value $X W + b$, all $D$ directional derivatives $(\partial_\mu X) W$, **and** the exact Laplacian $(\Delta X) W$ in a **single MKL `dgemm` call**!
2. **Zero-Copy `construct_symmetric_features` via Weight Splitting**:
   Never allocate or copy the $(N_e, 3 d_1 + 2 d_2)$ concatenated symmetric feature jet! Partition $W_{\text{single}} = [W_{\text{self}};\, W_{g1,\alpha};\, W_{g1,\beta};\, W_{g2,\alpha};\, W_{g2,\beta}]$, reduce `g1` and `g2` jets in-place across spin blocks, and accumulate into `pre_jet` via `beta=1.0` `dgemm`s.
3. **AVX-512 Elementwise `tanh_jet`**:
   Given $t = \tanh(x)$, $t' = 1 - t^2$, $t'' = -2 t (1 - t^2)$:
   $$y = t, \qquad \nabla y = t' \nabla x, \qquad \Delta y = t' \Delta x + t'' \sum_{\mu=0}^{D-1} (\partial_\mu x)^2.$$
   Note that accumulating $S_m = \sum_{\mu=0}^{D-1} (\partial_\mu x_m)^2$ in registers while scaling $\partial_\mu x_m \leftarrow t'_m \partial_\mu x_m$ touches memory **only once**!

### 6.4 Exact Analytical Forward-Laplacian for Psiformer LayerNorm & Attention
1. **`layernorm_jet` ($z \in \mathbb{R}^{d_{\text{attn}}}$, $\varepsilon = 10^{-5}$)**:
   Let $\hat{z}_m = \frac{z_m - \mu}{\sqrt{\sigma^2 + \varepsilon}}$, $r = (\sigma^2 + \varepsilon)^{-1/2}$, $N = d_{\text{attn}}$. For each coordinate $\mu \in \{0, \dots, D-1\}$:
   - $\dot{z}_\mu = \partial_\mu z$, $\dot{\mu}_\mu = \frac{1}{N}\sum_m \dot{z}_{\mu, m}$, $c_{\mu} = \frac{1}{N}\sum_m \hat{z}_m \dot{z}_{\mu, m}$:
     $$\partial_\mu \hat{z}_m = r \big(\dot{z}_{\mu, m} - \dot{\mu}_\mu - \hat{z}_m c_\mu\big).$$
   - Differentiating once more and summing over $\mu = 0 \dots D-1$, let $\ddot{z} = \Delta z$, $\ddot{\mu} = \frac{1}{N}\sum_m \ddot{z}_m$, $\tilde{c} = \frac{1}{N}\sum_m \hat{z}_m \ddot{z}_m$, and $q = \frac{1}{N}\sum_{\mu, m} (\partial_\mu \hat{z}_m)(\dot{z}_{\mu, m} - \dot{\mu}_\mu - \hat{z}_m c_\mu) = \frac{1}{N r}\sum_{\mu, m} (\partial_\mu \hat{z}_m)^2$:
     $$\Delta \hat{z}_m = r \big(\ddot{z}_m - \ddot{\mu} - \hat{z}_m \tilde{c}\big) - r \hat{z}_m q - 2 r \sum_{\mu=0}^{D-1} c_\mu (\partial_\mu \hat{z}_m), \qquad \mathcal{J}(\text{LN}(z))_m = \gamma_m \mathcal{J}(\hat{z})_m + \beta_m \mathbf{e}_0.$$
2. **`attention_jet` (Scaled Dot-Product Softmax Attention)**:
   - Bilinear product jet $\Lambda = \frac{1}{\sqrt{d_h}} Q K^T$:
     $$\partial_\mu \Lambda_{ij} = \frac{1}{\sqrt{d_h}}(\partial_\mu Q_i \cdot K_j + Q_i \cdot \partial_\mu K_j), \qquad \Delta \Lambda_{ij} = \frac{1}{\sqrt{d_h}}\Big(\Delta Q_i \cdot K_j + Q_i \cdot \Delta K_j + 2 \sum_{\mu=0}^{D-1} \partial_\mu Q_i \cdot \partial_\mu K_j\Big).$$
     *(Notice $\sum_\mu \partial_\mu Q_i \cdot \partial_\mu K_j$ is a single `(N_e, D*d_h) x (D*d_h, N_e)` `dgemm`!)*
   - Row-wise `softmax_jet` $A_{ij} = \operatorname{softmax}_j(\Lambda_{ij})$:
     Let $\bar{g}_{i,\mu} = \sum_j A_{ij} \partial_\mu \Lambda_{ij}$:
     $$\partial_\mu A_{ij} = A_{ij} (\partial_\mu \Lambda_{ij} - \bar{g}_{i,\mu}), \qquad v_{ij} = \sum_{\mu=0}^{D-1} (\partial_\mu \Lambda_{ij} - \bar{g}_{i,\mu})^2, \qquad \bar{\ell}_i = \sum_j A_{ij} (\Delta \Lambda_{ij} + v_{ij})$$
     $$\Delta A_{ij} = A_{ij} \big(\Delta \Lambda_{ij} + v_{ij} - \bar{\ell}_i\big).$$
   - Weighted value jet $U_i = \sum_j A_{ij} V_j$:
     $$\partial_\mu U_i = \sum_j (\partial_\mu A_{ij} V_j + A_{ij} \partial_\mu V_j), \qquad \Delta U_i = \sum_j \Big(\Delta A_{ij} V_j + A_{ij} \Delta V_j + 2 \sum_{\mu=0}^{D-1} \partial_\mu A_{ij} \partial_\mu V_j\Big).$$

### 6.5 $O(N_e)$ Sparse Single-Electron Envelope Jet (Huge Bottleneck Eliminator!)
The pre-determinant orbital tensor $\Phi$ has width $K \cdot N_e$ (e.g. $16 \times 50 = 800$), making a naive dense $(D+2) \times N_e \times K N_e$ envelope jet very expensive.
**Key mathematical property**: Every built-in envelope has `is_single_electron_local == True`: $\text{env}[i, m]$ depends **only on the 3 coordinates $\mathbf{r}_i$ of electron $i$** ($\partial_{\mathbf{r}_k} \text{env}[i, m] \equiv \mathbf{0}$ for all $k \neq i$)!
Therefore, for each electron $i$ and orbital $m$:
- Compute only a **5-component local 3D jet** $(E_{i,m},\, \nabla_{\mathbf{r}_i} E_{i,m} \in \mathbb{R}^3,\, \Delta_{\mathbf{r}_i} E_{i,m} \in \mathbb{R})$ in $O(N_a)$ instead of $(3 N_e + 2)$ components!
- Fuse product $A_{i,m} = \Phi_{i,m} E_{i,m}$ directly:
  - For $k \neq i$: $\nabla_{\mathbf{r}_k} A_{i,m} = E_{i,m} \nabla_{\mathbf{r}_k} \Phi_{i,m}$ (pure scalar scale!).
  - For $k = i$: $\nabla_{\mathbf{r}_i} A_{i,m} = E_{i,m} \nabla_{\mathbf{r}_i} \Phi_{i,m} + \Phi_{i,m} \nabla_{\mathbf{r}_i} E_{i,m}$.
  - Laplacian: $\Delta_R A_{i,m} = E_{i,m} \Delta_R \Phi_{i,m} + \Phi_{i,m} \Delta_{\mathbf{r}_i} E_{i,m} + 2 (\nabla_{\mathbf{r}_i} \Phi_{i,m}) \cdot (\nabla_{\mathbf{r}_i} E_{i,m})$.

This cuts envelope differentiation memory and FLOPs by a factor of **$N_e\times$**!

### 6.6 Analytical $O(N_e^2)$ Jastrow Jet & Multi-Determinant Slater `slogdet` Jet
1. **Direct Additive Jastrow Jet** (bypass $\exp(J/N_e)$ matrix scaling during energy/force evaluation!):
   For $f(r) = -\frac{c \alpha^2}{\alpha + r}$:
   $$f'(r) = \frac{c \alpha^2}{(\alpha + r)^2}, \qquad f''(r) = -\frac{2 c \alpha^2}{(\alpha + r)^3}.$$
   In OBC ($r_{ij} = \|\mathbf{r}_j - \mathbf{r}_i\|_2$, $\hat{\mathbf{v}}_{ij} = (\mathbf{r}_j - \mathbf{r}_i)/r_{ij}$), each pair $i < j$ contributes:
   $$\nabla_{\mathbf{r}_j} J \mathrel{+}= f'(r_{ij}) \hat{\mathbf{v}}_{ij}, \quad \nabla_{\mathbf{r}_i} J \mathrel{-}= f'(r_{ij}) \hat{\mathbf{v}}_{ij}, \quad \Delta_R J \mathrel{+}= 2\!\left(f''(r_{ij}) + \frac{d - 1}{r_{ij}} f'(r_{ij})\right) = \frac{4 c \alpha^3}{r_{ij}(\alpha + r_{ij})^3}$$
   *(notice the algebraic cancellation $f''(r) + \frac{2}{r} f'(r) = \frac{2 c \alpha^3}{r(\alpha + r)^3}$ — exact, branch-free, and positive!).* Then simply add $\nabla_R \ln|\Psi| \mathrel{+}= \nabla_R J$ and $\Delta_R \ln|\Psi| \mathrel{+}= \Delta_R J$!

2. **Slater `slogdet` & Multi-Determinant Log-Sum-Exp Jet**:
   - For each determinant block $A_k \in \mathbb{F}^{n \times n}$, compute LU factorization (`dgetrf` / `zgetrf`) to obtain $(s_k, \ln|\det A_k|)$ and inverse $A_k^{-1}$ (`dgetri` / `zgetri`).
   - Form $B_{k,\mu} = (\partial_\mu A_k) A_k^{-1} \in \mathbb{F}^{n \times n}$ for all $\mu = 0 \dots D-1$ in **one batched `dgemm`** of shape $(D \cdot n, n) \times (n, n)$!
   - Then:
     $$g_{k,\mu} \equiv \partial_\mu \ln\det A_k = \operatorname{tr}(B_{k,\mu}), \qquad \ell_k \equiv \Delta_R \ln\det A_k = \operatorname{tr}\!\big((\Delta_R A_k) A_k^{-1}\big) - \sum_{\mu=0}^{D-1} \sum_{a,b=0}^{n-1} B_{k,\mu,ab} B_{k,\mu,ba}.$$
     *(For spin-factored `full_det=False`, sum $g_k = g_{k,\alpha} + g_{k,\beta}$ and $\ell_k = \ell_{k,\alpha} + \ell_{k,\beta}$, handling $1 \times 1$ blocks via $B_{k,\mu} = \partial_\mu A_k / A_k$ or direct linear combination $\Delta D_k = \dots$ when $A_k \to 0$.)*
   - Combine $K$ determinants with relative weights $\tilde{w}_k = \frac{\tilde{D}_k}{\sum_{k'} \tilde{D}_{k'}}$ ($\sum_k \tilde{w}_k = 1$):
     $$\frac{\nabla_R \Psi_{\text{det}}}{\Psi_{\text{det}}} = \sum_{k=0}^{K-1} \tilde{w}_k \mathbf{g}_k, \qquad \frac{\Delta_R \Psi_{\text{det}}}{\Psi_{\text{det}}} = \sum_{k=0}^{K-1} \tilde{w}_k \big(\ell_k + \|\mathbf{g}_k\|_2^2\big), \qquad \Delta_R \ln\Psi_{\text{det}} = \frac{\Delta_R \Psi_{\text{det}}}{\Psi_{\text{det}}} - \left\|\frac{\nabla_R \Psi_{\text{det}}}{\Psi_{\text{det}}}\right\|_2^2.$$
     - For real wavefunctions: $\nabla_R \ln|\Psi| = \frac{\nabla_R \Psi_{\text{det}}}{\Psi_{\text{det}}} + \nabla_R J$ and $\Delta_R \ln|\Psi| = \Delta_R \ln\Psi_{\text{det}} + \Delta_R J$.
     - For complex wavefunctions ($\ln \Psi = \ln|\Psi| + i\phi$): $\nabla_R \ln|\Psi| = \operatorname{Re}(\nabla_R \ln\Psi)$, $\nabla_R \phi = \operatorname{Im}(\nabla_R \ln\Psi)$, $\Delta_R \ln|\Psi| = \operatorname{Re}(\Delta_R \ln\Psi)$, $\Delta_R \phi = \operatorname{Im}(\Delta_R \ln\Psi)$.
   - **Bonus reuse of $A_k^{-1}$ for Parameter VJP**: Cache $\bar{A}_k = \tilde{w}_k A_k^{-T}$ from the forward pass! During parameter gradient backpropagation ($\nabla_\theta \ln|\Psi|$, needed for Adam/SPRING/KFAC), the determinant VJP costs **zero** extra `dgetrf`/`dgetri` calls!

### 6.7 Parallelism, Memory Arena & Single-Electron MCMC / ECP Notes
- **Walker-level OpenMP + Single-Threaded MKL**: On the 112-core dual-socket Xeon Platinum 8176, parallelize the outer walker loop ($B = 64\text{--}4096$) with `#pragma omp parallel for schedule(static)` while setting `mkl_set_num_threads_local(1)` inside each thread. Give each OpenMP thread a pre-allocated 64-byte-aligned bump `Arena` (`arena.reset()` per walker = zero `malloc`/`free` in the training loop).
- **Single-Electron MCMC vs Non-Local ECP**:
  - For **SCF/HF** wavefunctions (`make_scf_single_electron_fn`), single-electron moves change only 1 row of $M_s$, so Sherman-Morrison updates $(M_s')^{-1} = M_s^{-1} - \frac{(M_s^{-1} \mathbf{e}_i)(\Delta \mathbf{m}_i^T M_s^{-1})}{1 + \Delta \mathbf{m}_i^T M_s^{-1} \mathbf{e}_i}$ in $O(n_s^2)$ and evaluates ratios in $O(n_s)$.
  - For **FermiNet / Psiformer**, moving 1 electron perturbs all $N_e$ rows of $A_k$ slightly via backflow/attention, so determinant evaluation remains $O(K N_e^3)$ LU while the **network stream cost** drops from $O(L N_e^2 d_2)$ to $O(L N_e d_2)$ via the exact incremental cache in Section 5.3!
