# FermiNet C++ Specification: Optimizers, Training Workflow, Checkpointing, Logging & Configuration Schema

> **Scope & Provenance**: Complete 100% line-by-line mathematical and algorithmic specification of `/data2/lyl/VMC/ferminet/ferminet/optimizers/*` (`__init__.py`, `preconditioners.py`, `gram.py`, `rnc.py`, `spring.py`, `kspring.py`, `ekspring.py`), `curvature_tags_and_blocks.py`, `train.py`, `base_config.py`, `checkpoint.py`, `main.py`, `__init__.py`, `setup.py`, `configs/*` (including `configs/excited/*`), `utils/{statistics.py,writers.py,multi_host.py,analysis_tools.py,utils.py}`, plus `kfac_jax` / `optax` internals and all optimizer/training test suites (`spring_optimizer_test.py`, `kspring_optimizer_test.py`, `ekspring_optimizer_test.py`, `rnc_spring_test.py`, `spring_train_integration_test.py`, `train_test.py`, `utils/tests/statistics_test.py`).

---

## 1. Parameter Space, Flattening & Gradient Scaling Conventions

### 1.1 Deterministic Parameter Tree Vectorization (`ParamFlattener`)
Source: `ferminet/optimizers/preconditioners.py:56-123`.

All real-valued network parameters (even when the wavefunction output $\ln\Psi \in \mathbb{C}$ is complex) live in a deterministic hierarchical parameter container (`ParamTree`) with $L$ ordered leaf arrays $\{W_\ell\}_{\ell=0}^{L-1}$, total parameter count
$$P = \sum_{\ell=0}^{L-1} |W_\ell|, \qquad |W_\ell| = \prod_{d} \text{shape}(W_\ell)_d.$$

In C++, parameters MUST be stored in a **single contiguous 64-byte-aligned 1D buffer** $\theta \in \mathbb{R}^P$ (`double*` or `float*` matching parameter precision) with zero-copy `TensorView` descriptors for each leaf:

```cpp
enum class CurvatureBlockKind : uint8_t {
  DenseKronecker,          // DenseTwoKroneckerFactored: (B, d_in) -> (B, d_out)
  RepeatedDenseKronecker,  // RepeatedDenseBlock: (B, M_rep, d_in) -> (B, M_rep, d_out)
  QmcBlockedDense,         // Anisotropic full envelope sigma: einsum("bijk,kmjn->bijmn")
  ScaleAndShiftDiag,       // LayerNorm / affine scale & offset
  NaiveDiagonal,           // Untagged generic 1D/scalar leaves (Jastrow, iso/diag env)
};

struct ParamLeafMeta {
  std::string path;                // Canonical slash-joined path, e.g. "orbital/0/w"
  std::vector<int64_t> shape;      // Original ND shape (row-major C-contiguous)
  size_t offset;                   // Start index in flat R^P buffer
  size_t size;                     // Number of scalar elements
  bool weight_decay_active;        // True iff ndim >= 2 and path excludes envelope/jastrow
  int32_t curvature_block_id;      // Index into CurvatureEstimator::blocks
};
```

- **Flatten / Unflatten Contract**: Row-major (`C`-order) concatenation in deterministic lexicographical tree-traversal order (`jax.tree_util.tree_flatten` sorts dict keys alphabetically at every level). Because $\theta$ is already contiguous in C++, `flatten(params)` and `unflatten(vec)` become $O(1)$ pointer aliasing rather than memory copies.

### 1.2 Structural Weight-Decay Mask & Newton-Schulz Spherical Isotropy Target
Source: `ferminet/optimizers/preconditioners.py:126-234`.

1. **`build_weight_decay_mask(params)`** (`preconditioners.py:126-168`):
   For each leaf $\ell$ with canonical path tokens $T_\ell$ (lowercased) and rank $r_\ell = \text{ndim}(W_\ell)$:
   $$m_\ell = \begin{cases} 1.0, & r_\ell \ge 2 \text{ and } \forall s \in T_\ell:\; (\text{"envelope"} \notin s) \land (\text{"jastrow"} \notin s), \\ 0.0, & \text{otherwise.} \end{cases}$$
   - Active (`1.0`): FermiNet/Psiformer 1e/2e stream weights, attention `q/k/v/out` weights, MLP weights, orbital linear weights.
   - Excluded (`0.0`): All 1D/scalar biases, LayerNorm `scale`/`offset`, envelope $\pi, \sigma$, Jastrow parameters, `state_scale`.

2. **`build_spherical_isotropy_target(params, wd_mask)`** (`preconditioners.py:171-234`, used when `weight_decay_mode == "nullspace_spherical"`):
   Drives each active 2D+ weight matrix toward equal nonzero singular values (**orthogonal/semi-orthogonal conditioning**) purely tangentially along its constant-Frobenius-norm sphere (zero radial shrinkage, zero conflict with determinant scale invariance):
   - Reshape active leaf ($m_\ell = 1$, $r_\ell \ge 2$) to $W \in \mathbb{R}^{m \times n}$ where $m = \text{shape}[0]$, $n = \text{size} / m$.
   - Compute $\|W\|_F^2 = \sum_{i,j} W_{ij}^2$, $\|W\|_F = \sqrt{\max(\|W\|_F^2, 10^{-24})}$.
   - Normalize $\hat{W} = W / \|W\|_F$ ($\|\hat{W}\|_F = 1 \implies \sigma_{\max}(\hat{W}) \le 1 < \sqrt{3}$, guaranteeing global convergence of cubic Newton-Schulz).
   - **1-step cubic Newton-Schulz**:
     $$Y = \begin{cases} \frac{3}{2}\hat{W} - \frac{1}{2}\hat{W}(\hat{W}^T \hat{W}), & m \ge n \quad (\text{cost } O(mn^2)), \\ \frac{3}{2}\hat{W} - \frac{1}{2}(\hat{W}\hat{W}^T)\hat{W}, & m < n \quad (\text{cost } O(m^2 n)). \end{cases}$$
   - Rescale to sphere: $\|Y\|_F = \sqrt{\max(\sum_{i,j} Y_{ij}^2, 10^{-24})}$, $W_{\text{ns}} = \frac{\|W\|_F}{\|Y\|_F} Y$.
   - Project displacement $W - W_{\text{ns}}$ onto tangent plane $T_W \mathbb{S}_F(\|W\|_F)$:
     $$g_{\text{sph}}(W) = \begin{cases} \dfrac{\langle W_{\text{ns}}, W \rangle_F}{\|W\|_F^2} W - W_{\text{ns}}, & \|W\|_F^2 > 10^{-24}, \\ 0, & \|W\|_F^2 \le 10^{-24}. \end{cases}$$
   - **Exact Orthogonality Invariant**: $\langle g_{\text{sph}}(W), W \rangle_F = 0$ identically (verified in `rnc_spring_test.py`). Inactive leaves ($m_\ell = 0$) receive $0$.

### 1.3 Local-Energy Clipping & The Exact Factor-of-2 Gradient Convention
Sources: `ferminet/loss.py:92-151, 280-306`, `ferminet/optimizers/spring.py:179-245`, `ferminet/optimizers/kspring.py:165-215, 703-710`.

> [!IMPORTANT]
> **Critical Scaling Convention Across Optimizers**:
> The physical Rayleigh quotient is $\mathcal{E}(\theta) = \langle E_L \rangle_{|\Psi_\theta|^2}$, whose true Euclidean gradient for a real wavefunction is $\nabla_\theta \mathcal{E} = 2\,\mathrm{Cov}_{|\Psi|^2}(\nabla_\theta \ln|\Psi|, E_L)$, and for a complex wavefunction $\ln\Psi = \ln|\Psi| + i\varphi$ is $\nabla_\theta \mathcal{E} = 2\,\mathrm{Re}\,\mathrm{Cov}_{|\Psi|^2}(\nabla_\theta (\ln\Psi)^*, E_L) = 2\left[\mathrm{Cov}(\nabla_\theta \ln|\Psi|, \mathrm{Re}\,E_L) + \mathrm{Cov}(\nabla_\theta \varphi, \mathrm{Im}\,E_L)\right]$.
>
> **However, `loss.py` and `spring.py` differ by a factor of 2 on complex wavefunctions!** C++ MUST preserve these exact conventions:

| Component | Real Wavefunction (`complex_output = false`) | Complex Wavefunction (`complex_output = true`) |
| :--- | :--- | :--- |
| **`evaluate_loss` JVP (`loss.py:290-305`)** (used by `adam`, `lamb`, `kfac`, `kspring`, `ekspring`) | $g_{\text{loss}} = \frac{1}{B_{\text{tot}}} \sum_{i=1}^{B_{\text{tot}}} (E_{L,i}^{\text{clip}} - \bar{E}^{\text{clip}}) \nabla_\theta \ln|\Psi_i| = \frac{1}{2}\nabla_\theta \mathcal{E}$ (**NO factor of 2**) | $g_{\text{loss}} = \frac{\mathbf{2}}{B_{\text{tot}}} \sum_{i=1}^{B_{\text{tot}}} \big[(\mathrm{Re}\,E_{L,i}^{\text{clip}} - \mathrm{Re}\,\bar{E}^{\text{clip}})\nabla_\theta \mathrm{Re}\ln\Psi_i + \mathrm{Im}\,E_{L,i}^{\text{clip}}\nabla_\theta \mathrm{Im}\ln\Psi_i\big] = \nabla_\theta \mathcal{E}$ (**HAS factor of 2**, and $\mathrm{Im}\,E_{L,i}^{\text{clip}}$ is uncentered in the JVP because $\langle \mathrm{Im}\,E_L \rangle = 0$ for Hermitian $H$!) |
| **`loss.py:125-141` complex median clip quirk** | `clip_center = median(E_L)` if `clip_median` else `mean(E_L)` | When `clip_median = true`, `clip_center = median(Re(E_L))` (purely real, so `Im(clip_center) == 0`!). When `clip_median = false`, `clip_center = mean(E_L)` (complex). Deviation is $\mathrm{TV}_{re} = \mathrm{mean}|\mathrm{Re}(E_L - c)|$, $\mathrm{TV}_{im} = \mathrm{mean}|\mathrm{Im}(E_L - c)|$. |
| **`spring.py:179-245` (`_clip_and_center_local_energies`)** | Weighted covariance $\bar{O}^T \bar{\epsilon} = \sum_i p_i (E_{L,i}^{\text{clip}} - \bar{c})\nabla_\theta \ln|\Psi_i| = \frac{1}{2}\nabla_\theta \mathcal{E}$, scaled by `step_scale = 1.0` | Real and imaginary parts are clipped & centered **independently** with weights $p_i$: $\bar{O}^T \bar{\epsilon} = \mathrm{Cov}_p(O_{re}, \mathrm{Re}\,E_L^{\text{clip}}) + \mathrm{Cov}_p(O_{im}, \mathrm{Im}\,E_L^{\text{clip}}) = \frac{1}{2}\nabla_\theta \mathcal{E}$ (**NO factor of 2**; both `Re` and `Im` have their own weighted median/mean center!). |
| **`kspring.py` & `ekspring.py` (`complex_output = true`)** | $g_{\text{eff}} = g_{\text{loss}}$ | Divides complex `evaluate_loss` gradient by $2$: $g_{\text{eff}} = \frac{1}{2} g_{\text{loss}}$ (`kspring.py:708`, `ekspring.py:1443`) so $g_{\text{eff}}$ matches the $O^T O$ single-covariant QGT convention $\frac{1}{2}\nabla_\theta \mathcal{E}$! |

#### Exact Weighted Clipping & Centering in `spring.py` (`_clip_and_center_local_energies`)
Given global walker count $B_{\text{tot}}$ and optional non-negative SMC/importance weights $w \in \mathbb{R}_{\ge 0}^{B_{\text{tot}}}$:
1. **Normalized Walker Probability Weights $p \in \Delta^{B_{\text{tot}}-1}$**:
   - If unweighted: $p_i = 1 / B_{\text{tot}}$.
   - If weighted: $w'_i = \begin{cases} \max(w_i, 0), & \text{isfinite}(w_i) \\ 0, & \text{otherwise} \end{cases}$, $W = \sum_i w'_i$. If $\text{isfinite}(W) \land (W > 0)$, $p_i = w'_i / W$; else fallback $p_i = 1 / B_{\text{tot}}$.
2. **Weighted Median (`_weighted_median`, `spring.py:136-162`)**:
   Sort $v$ ascending via permutation $\pi$: $v_{\text{sorted}, k} = v_{\pi_k}$, $p_{\text{sorted}, k} = p_{\pi_k}$. Cumulative sum $C_k = \sum_{j \le k} p_{\text{sorted}, j}$. Return $v_{\text{sorted}, k^*}$ at the first index $k^* \in \{0, \dots, B_{\text{tot}}-1\}$ where $C_{k^*} \ge 0.5 C_{B_{\text{tot}}-1}$.
3. **1D Component Clipping (`_clip_1d`)** (applied to $v = E_L$ if real, or separately to $v = \mathrm{Re}(E_L)$ and $v = \mathrm{Im}(E_L)$ if complex):
   - Unclipped mean: $\bar{v} = \sum_i p_i v_i$.
   - If `clip_local_energy > 0`:
     - $\text{center} = \text{weighted\_median}(v, p)$ if `clip_from_median` else $\bar{v}$.
     - Total variation: $\mathrm{TV} = \sum_i p_i |v_i - \text{center}|$.
     - $v^{\text{clip}}_i = \mathrm{clip}(v_i,\; \text{center} - c\,\mathrm{TV},\; \text{center} + c\,\mathrm{TV})$ where $c = \text{clip\_local\_energy}$.
   - Else ($c \le 0$): $v^{\text{clip}}_i = v_i$.
   - Centering reference: $\bar{c} = \sum_i p_i v^{\text{clip}}_i$ if `center_at_clipped_energy` else $\bar{v}$.
   - Weighted energy residual: $\bar{\epsilon}_i = \sqrt{p_i}\,(v^{\text{clip}}_i - \bar{c})$.
   - For complex output, stack $\bar{\epsilon} = [\bar{\epsilon}_{re};\; \bar{\epsilon}_{im}] \in \mathbb{R}^{2 B_{\text{tot}}}$, and report `loss` $= \bar{v}_{re} + i\bar{v}_{im}$ and weighted variance $\mathrm{Var}_p(E_L) = \sum_i p_i \big[(v_{re,i} - \bar{v}_{re})^2 + (v_{im,i} - \bar{v}_{im})^2\big]$.

---

## 2. Schedules (Learning Rate, Momentum, Damping, Blending, Trust Region)

### 2.1 Learning Rate Schedule (`train.py:1399-1401`)
$$\eta(t) = \text{lr.rate} \cdot \left(\frac{1}{1 + t / \text{lr.delay}}\right)^{\text{lr.decay}}, \qquad t \in \{0, 1, 2, \dots\}.$$
Defaults (`base_config.py:70-74`): `rate = 0.05`, `decay = 1.0`, `delay = 10000.0`.

### 2.2 Momentum Linear Warmup (`preconditioners.py:355-372`)
$$\mu_t = \begin{cases} \mu, & T_{\text{warmup}} \le 0, \\ \mu_{\text{init}} + (\mu - \mu_{\text{init}})\,\mathrm{clip}\!\left(\dfrac{t}{T_{\text{warmup}}},\, 0,\, 1\right), & T_{\text{warmup}} > 0. \end{cases}$$
- P-SPRING defaults: $\mu = 0.99$, $\mu_{\text{init}} = 0.8$, $T_{\text{warmup}} = 200$.
- EK-SPRING defaults: $\mu = 0.9$, $\mu_{\text{init}} = 0.8$, $T_{\text{warmup}} = 200$.
- K-SPRING defaults: Heavy-ball `momentum = 0.9` (constant, or 0 at $t=0$ since $v_0 = 0$).

### 2.3 Damping Schedules (`preconditioners.py:375-413`, `spring.py:569-572`, `ekspring.py:1084-1133`)
Let $\text{decay\_fac}(t) = (1 + t / \text{damping\_delay})^{-\text{damping\_decay}}$ (if `damping_delay > 0` and `damping_decay > 0`, else $1.0$).

| Mode | Optimizer Availability | Exact Formula for $\lambda_t$ |
| :--- | :--- | :--- |
| `'fixed'` | SPRING, K-SPRING, EK-SPRING, KFAC | $\lambda_t = \lambda_0$ (**NOTE**: `'fixed'` returns $\lambda_0$ directly without clamping to $[\lambda_{\min}, \lambda_{\max}]$ in `compute_damping`!) |
| `'decay'` | SPRING, K-SPRING, EK-SPRING | $\lambda_t = \mathrm{clip}\big(\lambda_0 \cdot \text{decay\_fac}(t),\; \lambda_{\min},\; \lambda_{\max}\big)$ |
| `'spectral'` | SPRING | $\text{tr}(G_c) = \sum_{j=1}^P f_j D_{t,j}^{-1}$, $M_{\text{ref}} = 512 \times (2 \text{ if complex else } 1)$, $\bar{\tau}_G = \dfrac{\text{tr}(G_c)}{\min(\max(M_{\text{tot}}, 1), M_{\text{ref}})}$, $\lambda_t = \mathrm{clip}\big(\text{spectral\_scale} \cdot \bar{\tau}_G \cdot \text{decay\_fac}(t),\; \lambda_{\min},\; \lambda_{\max}\big)$. *(Capping the denominator at $M_{\text{ref}}=512$ prevents $1/B$ under-damping when scaling to large walker batches $B \gg 512$.)* |
| `'variance'` | SPRING, K-SPRING, EK-SPRING | $\lambda_t = \mathrm{clip}\big(\lambda_0 \sqrt{\max(\mathrm{Var}(E_L), 0)},\; \lambda_{\min},\; \lambda_{\max}\big)$ |
| `'adaptive'` | EK-SPRING (`ekspring.py:1084-1133`) | Maintain $\sigma^2_{\text{cur}} = \max(\mathrm{Var}_{\text{clipped}}(E_L), 10^{-12})$. At $t=0$: $\sigma^2_{\text{ema},1} = \sigma^2_{\text{ref},1} = \sigma^2_{\text{cur}}$; for $t > 0$: $\sigma^2_{\text{ema},t+1} = \beta_{\text{var}}\sigma^2_{\text{ema},t} + (1 - \beta_{\text{var}})\sigma^2_{\text{cur}}$ ($\beta_{\text{var}} = 0.95$), $\sigma^2_{\text{ref},t+1} = \sigma^2_{\text{ref},t}$. Ratio $r_t = \mathrm{clip}(\sigma^2_{\text{ema},t+1} / \max(\sigma^2_{\text{ref},t+1}, 10^{-12}),\; 10^{-4},\; 10^4)$, $\lambda_t = \mathrm{clip}\big(\lambda_0 \sqrt{r_t} \cdot \text{decay\_fac}(t),\; \lambda_{\min},\; \lambda_{\max}\big)$. |

### 2.4 Subspace Blending Schedule $\alpha_t$ (`kspring.py:125-153`, `ekspring.py:203-225`)
Controls convex weight $\alpha_t \in (0, 1)$ on the exact $r$-walker empirical QGT vs $(1 - \alpha_t)$ on KFAC/EKFAC:
$$\alpha_t = \begin{cases} \alpha_0, & \text{mode} = \text{'fixed'}, \\ \alpha_{\min} + (\alpha_0 - \alpha_{\min})\,(1 + t / \text{alpha\_delay})^{-\text{alpha\_decay}}, & \text{mode} = \text{'decay'} \land \text{alpha\_delay} > 0, \\ \alpha_{\min} + (\alpha_0 - \alpha_{\min}) \cdot \frac{1}{2}\Big(1 + \cos\!\big(\pi\,\mathrm{clip}(t / \text{alpha\_delay}, 0, 1)\big)\Big), & \text{mode} = \text{'cosine'} \land \text{alpha\_delay} > 0. \end{cases}$$
Clamped to $\alpha_t \leftarrow \mathrm{clip}(\alpha_t, 10^{-6}, 1 - 10^{-6})$, defining the Woodbury ridge scalar $\rho_t \equiv c_t = \dfrac{1 - \alpha_t}{\alpha_t} > 0$.

### 2.5 Cosine Trust-Region Annealing (`ekspring.py:256-281`)
$$nc_t = \begin{cases} nc_{\text{init}}, & T_{\text{anneal}} \le 0, \\ nc_{\min} + (nc_{\text{init}} - nc_{\min}) \cdot \frac{1}{2}\Big(1 + \cos\!\big(\pi\,\mathrm{clip}(t / T_{\text{anneal}}, 0, 1)\big)\Big), & T_{\text{anneal}} > 0. \end{cases}$$
Defaults in EK-SPRING: $nc_{\text{init}} = 3\times 10^{-3} \to nc_{\min} = 1\times 10^{-3}$ over $T_{\text{anneal}} = 10000$ steps.

---

## 3. First-Order Optimizers (`adam`, `lamb`, `none`)
Source: `ferminet/train.py:1404-1417, 412-473`.

### 3.1 `'none'` (Inference / Pure Sampling Mode)
No parameter update (`optimizer = nullptr`, `opt_state = nullptr`). Each step runs MCMC/sampler + `evaluate_loss(params, key, data)` and returns `(data, params, None, loss, aux_data)`.

### 3.2 `'adam'` (`optax.scale_by_adam` + schedule)
Config (`cfg.optim.adam`): `b1 = 0.9`, `b2 = 0.999`, `eps = 1e-8`, `eps_root = 0.0`.
State: `count` (`int32`, init `0`), first moment $\mu \in \mathbb{R}^P$ (`0`), second moment $\nu \in \mathbb{R}^P$ (`0`).
Given gradient $g = \text{pmean}(\nabla_\theta \text{evaluate\_loss})$ at step $t = \text{count}$:
1. $k = \text{safe\_increment}(\text{count}) = \min(\text{count} + 1, \text{INT32\_MAX})$ (`1`-indexed bias correction!).
2. $\mu \leftarrow b_1 \mu + (1 - b_1) g$, $\quad \nu \leftarrow b_2 \nu + (1 - b_2) (g \odot g)$.
3. $\hat{\mu} = \dfrac{\mu}{1 - b_1^k}$, $\quad \hat{\nu} = \dfrac{\nu}{1 - b_2^k}$.
4. $\Delta\theta = -\eta(t) \dfrac{\hat{\mu}}{\sqrt{\hat{\nu} + \epsilon_{\text{root}}} + \epsilon}$, $\quad \theta \leftarrow \theta + \Delta\theta$.

> [!WARNING]
> Note the subtle step-index alignment in Optax chains (`train.py:1407-1410`): `scale_by_adam` increments its own `count` (`0 -> 1`) for bias correction $1 - b_1^1$, while `scale_by_schedule(learning_rate_schedule)` passes its pre-increment `ScaleByScheduleState.count = 0` to `learning_rate_schedule(0)` on the first step ($t=0$), then increments to `1`.

### 3.3 `'lamb'` (`train.py:1411-1417`)
Hardcoded Optax chain: `clip_by_global_norm(1.0)` $\to$ `scale_by_adam(b1=0.9, b2=0.999, eps=1e-7, eps_root=0.0)` $\to$ `scale_by_trust_ratio(min_norm=0.0, trust_coefficient=1.0, eps=0.0)` $\to$ `scale_by_schedule` $\to$ `scale(-1)`:
1. Global gradient norm clip: $\|g\|_2 = \sqrt{\sum_{j=1}^P g_j^2}$; if $\|g\|_2 > 1.0$, $g \leftarrow g / \|g\|_2$.
2. Compute Adam raw direction $u \in \mathbb{R}^P$ using `eps = 1e-7` (Steps 1–3 of Adam, $u = \hat{\mu} / (\sqrt{\hat{\nu}} + 10^{-7})$).
3. **Per-leaf trust ratio**: For each parameter leaf $W_\ell$ and corresponding slice $u_\ell$:
   $$\|W_\ell\|_2 = \sqrt{\sum_{i \in \ell} W_{\ell,i}^2}, \quad \|u_\ell\|_2 = \sqrt{\sum_{i \in \ell} u_{\ell,i}^2}, \quad r_\ell = \begin{cases} 1.0, & \|W_\ell\|_2 = 0 \lor \|u_\ell\|_2 = 0, \\ \dfrac{\|W_\ell\|_2}{\|u_\ell\|_2}, & \text{otherwise.} \end{cases}$$
4. $\Delta W_\ell = -\eta(t)\, r_\ell\, u_\ell$, $\quad W_\ell \leftarrow W_\ell + \Delta W_\ell$.

---

## 4. KFAC & Native C++ Kronecker-Factored Curvature Engine
Sources: `ferminet/curvature_tags_and_blocks.py:1-283`, `ferminet/train.py:476-523, 1500-1536`, `ferminet/loss.py:295, 301-302`, `ferminet/network_blocks.py:140-177`, `ferminet/envelopes.py:93-102, 221, 268, 300`, and `kfac_jax` (`NormalMeanNegativeLogProbLoss`, `WeightedMovingAverage`, `pi_adjusted_kronecker_factors`, `KroneckerFactored`, `ScaleAndShiftDiagonal`, `NaiveDiagonal`, `Optimizer`).

### 4.1 Exact Predictive Fisher Math (`estimation_mode = 'fisher_exact'`)
In `loss.py`, FermiNet registers:
- **Real wavefunction**: `kfac_jax.register_normal_predictive_distribution(psi_primal[:, None])` (`1` loss tag, default `variance = 0.5`).
- **Complex wavefunction**: `register_normal_predictive_distribution(primal.real[:, None])` and `register_normal_predictive_distribution(primal.imag[:, None])` (`2` loss tags, each with default `variance = 0.5`).

Because `NormalMeanNegativeLogProbLoss` uses $\sigma^2 = 0.5$, its Fisher information with respect to the mean parameter $\mu = \ln\Psi$ is $F_{\mu} = \frac{1}{\sigma^2} I = \mathbf{2}\,I$ (Fisher factor $1/\sigma = \sqrt{2}$). Across both real ($1$ loss index) and complex ($2$ loss indices, where `kfac_jax` averages activation stats $A$ over loss indices and sums tangent stats $G$ over loss indices), **every layer receives the exact factor of 2 on output cotangent statistics $G$ and factor of 1 on input activation statistics $A$**:
$$F_{\text{exact}}(\theta) = \frac{2}{B_{\text{tot}}} \sum_{b=1}^{B_{\text{tot}}} \Big[ (\nabla_\theta \mathrm{Re}\ln\Psi_b)(\nabla_\theta \mathrm{Re}\ln\Psi_b)^T + (\nabla_\theta \mathrm{Im}\ln\Psi_b)(\nabla_\theta \mathrm{Im}\ln\Psi_b)^T \Big].$$
*(For real wavefunctions, the $\mathrm{Im}\ln\Psi_b$ term is absent.)*

### 4.2 Auto-Bias-Corrected Moving Average (`WeightedMovingAverage`)
Every curvature factor $V$ (matrix $A$, matrix $G$, or diagonal vector $d$) maintains a scalar weight $W_k \ge 0$ (initialized to $W_0 = 0, V_0 = 0$) updated each step with `ema_old` $= \gamma_{\text{ema}}$ (`cov_ema_decay = 0.95`) and `ema_new` $= 1.0$:
$$W_{k+1} = \gamma_{\text{ema}} W_k + 1.0, \qquad V_{k+1} = \left(1 - \frac{1}{W_{k+1}}\right) V_k + \frac{1}{W_{k+1}} \bar{S}_k$$
where $\bar{S}_k$ is the multi-device/multi-host mean (`MPI_Allreduce` average) of the batch factor statistic at step $k$.
- At $k = 0$: $W_1 = 1.0 \implies V_1 = \bar{S}_0$ (exact unbiased initialization on the very first step!).
- For constant $\gamma_{\text{ema}} \in [0, 1)$: $W_k = \frac{1 - \gamma_{\text{ema}}^k}{1 - \gamma_{\text{ema}}}$, identical to Adam/SPRING bias-corrected EMA.

### 4.3 Complete Inventory of Curvature Blocks in FermiNet & Psiformer

Let $g^{\text{re}}_{b} = \frac{\partial \mathrm{Re}\ln\Psi(x_b)}{\partial Y_b}$ (and $g^{\text{im}}_b = \frac{\partial \mathrm{Im}\ln\Psi(x_b)}{\partial Y_b}$ if complex) denote the **unit-seed** per-walker output sensitivities of a layer's output $Y_b$. In `kfac_jax`, the Fisher-factor-scaled sensitivity is $\widetilde{dY}^{\text{re}}_b = \sqrt{2}\, g^{\text{re}}_b$ (and $\widetilde{dY}^{\text{im}}_b = \sqrt{2}\, g^{\text{im}}_b$).

#### Block Type 1: `DenseTwoKroneckerFactored` (`(B, d_in) -> (B, d_out)`)
- **Forward op**: $Y = X W + b$ (`has_bias = true`) or $Y = X W$ (`has_bias = false`), $X \in \mathbb{R}^{B \times d_{\text{in}}}$, $W \in \mathbb{R}^{d_{\text{in}} \times d_{\text{out}}}$, $b \in \mathbb{R}^{d_{\text{out}}}$.
- **Combined parameter matrix**: $\Theta = \begin{bmatrix} W \\ b^T \end{bmatrix} \in \mathbb{R}^{\tilde{d}_{\text{in}} \times d_{\text{out}}}$ where $\tilde{d}_{\text{in}} = d_{\text{in}} + \mathbb{I}[\text{has\_bias}]$.
  *(Canonical parameter order check: if bias was listed before weight in parameter tuple, permute the last row/col of $A$ to index 0; in FermiNet `network_blocks.linear_layer`, `w` is always before `b`.)*
- **Augmented input**: $\tilde{X} = [X,\; \mathbf{1}_{B \times 1}] \in \mathbb{R}^{B \times \tilde{d}_{\text{in}}}$ if `has_bias` else $X$.
- **Batch statistics**:
  $$A_{\text{batch}} = \frac{1}{B} \tilde{X}^T \tilde{X} \in \mathbb{R}^{\tilde{d}_{\text{in}} \times \tilde{d}_{\text{in}}}, \qquad G_{\text{batch}} = \frac{2}{B} \Big( (g^{\text{re}})^T g^{\text{re}} + (g^{\text{im}})^T g^{\text{im}} \Big) \in \mathbb{R}^{d_{\text{out}} \times d_{\text{out}}}.$$
- **Block scale**: `fixed_scale` $s = 1.0$.

#### Block Type 2: `RepeatedDenseBlock` (`curvature_tags_and_blocks.py:54-95`)
- **Where matched**: All linear layers broadcast over electrons or electron pairs (`GRAPH_PATTERNS` matches `repeated_dense1/2` with/without bias across arbitrary leading batch+electron axes):
  - FermiNet / Psiformer 1-electron layers & attention `q, k, v, out` & MLP: input $(B, N_e, d_{\text{in}})$, $M_{\text{rep}} = N_e$.
  - FermiNet 2-electron stream layers: input $(B, N_e, N_e, d_{\text{in}})$, $M_{\text{rep}} = N_e^2$.
  - Spin-split orbital linear heads (`orbitals`): input $(B, N_\sigma, d_{\text{in}})$, $M_{\text{rep}} = N_\sigma \in \{N_\alpha, N_\beta\}$ (note: if $N_\beta = 0$ for polarized 1-electron systems like H atom, that head does not exist).
- **Reshape**: Collapse all leading axes $(B, d_1, \dots, d_r, d_{\text{in}}) \to (B \cdot M_{\text{rep}}, d_{\text{in}})$ where $M_{\text{rep}} = \prod_{q=1}^r d_q$. Append $\mathbf{1}_{(B M_{\text{rep}}) \times 1}$ if `has_bias`.
- **Batch statistics**:
  $$A_{\text{batch}} = \frac{1}{B M_{\text{rep}}} \tilde{X}^T \tilde{X} \in \mathbb{R}^{\tilde{d}_{\text{in}} \times \tilde{d}_{\text{in}}}, \qquad G_{\text{batch}} = \frac{2}{B M_{\text{rep}}} \Big( (g^{\text{re}})^T g^{\text{re}} + (g^{\text{im}})^T g^{\text{im}} \Big) \in \mathbb{R}^{d_{\text{out}} \times d_{\text{out}}}.$$
- **Block scale**: `fixed_scale` $s = M_{\text{rep}}$ (`float(x_shape[1])` after collapsing non-batch leading dims, `curvature_tags_and_blocks.py:62-63`).
  *Why $s = M_{\text{rep}}$?* Because summing gradients over $M_{\text{rep}}$ electrons gives curvature scaling as $M_{\text{rep}}$ rather than $1$, while $A$ and $G$ are each normalized by $B M_{\text{rep}}$ so their entries stay $O(1)$!

#### Block Type 3: `QmcBlockedDense` (`curvature_tags_and_blocks.py:97-231`)
- **Where matched**: Only when `cfg.network.full_det` / `envelope` uses `'full'` (`make_full_envelope`, `envelopes.py:93-102`), which applies the anisotropic 3D covariance tensor $\Sigma$ (`sigma`) via:
  $$Y_{b,i,j,m,n} = \sum_{k=1}^3 \text{ae}_{b,i,j,k}\, \Sigma_{k,m,j,n}$$
  where:
  - $\text{ae} \in \mathbb{R}^{B \times N_{\text{spin}} \times N_{\text{atom}} \times 3}$ (`b, i, j, k`: batch $B$, spin-channel electrons $i = N_{\text{spin}}$, atoms $j = N_{\text{atom}}$, Cartesian $k = 3$),
  - $\Sigma \in \mathbb{R}^{3 \times 3 \times N_{\text{atom}} \times N_{\text{orb}}}$ (`k, m, j, n`: $k=3$, $m=3$, $j=N_{\text{atom}}$, $n=N_{\text{orb}}$),
  - $Y \in \mathbb{R}^{B \times N_{\text{spin}} \times N_{\text{atom}} \times 3 \times N_{\text{orb}}}$ (`b, i, j, m, n`).
- **Block-diagonal over atoms $j \in \{0, \dots, N_{\text{atom}}-1\}$**:
  - Rearrange parameter $\Sigma_{k,m,j,n} \mapsto \tilde{\Sigma}_{j, k, (mn)} \in \mathbb{R}^{N_{\text{atom}} \times 3 \times (3 N_{\text{orb}})}$.
  - Normalizer $= B \cdot N_{\text{spin}}$; `fixed_scale` $s = m = 3.0$ (`curvature_tags_and_blocks.py:130`).
  - Per-atom Kronecker factors ($N_{\text{atom}}$ independent blocks):
    $$A_{\text{batch}}[j] = \frac{1}{B N_{\text{spin}}} \sum_{b=1}^B \sum_{i=1}^{N_{\text{spin}}} \text{ae}_{b,i,j,:}\,\text{ae}_{b,i,j,:}^T \in \mathbb{R}^{3 \times 3},$$
    $$G_{\text{batch}}[j] = \frac{2}{B N_{\text{spin}}} \sum_{b=1}^B \sum_{i=1}^{N_{\text{spin}}} \Big( \tilde{g}^{\text{re}}_{b,i,j,:}(\tilde{g}^{\text{re}}_{b,i,j,:})^T + \tilde{g}^{\text{im}}_{b,i,j,:}(\tilde{g}^{\text{im}}_{b,i,j,:})^T \Big) \in \mathbb{R}^{(3 N_{\text{orb}}) \times (3 N_{\text{orb}})}$$
    where $\tilde{g}_{b,i,j,(mn)} = \frac{\partial \ln\Psi_b}{\partial Y_{b,i,j,m,n}}$ flattens $(m, n)$ in row-major order ($3 N_{\text{orb}}$).
  - Note: Other envelope types (`isotropic`, `diagonal`, `abs_isotropic`, `null`, `output`) do NOT match `QmcBlockedDense` because their $\sigma$ is scalar/1D/2D elementwise scaling rather than `einsum('bijk,kmjn->bijmn')`; their parameters fall through to `ScaleAndShiftDiagonal` or `NaiveDiagonal`.

#### Block Type 4: `ScaleAndShiftDiagonal` (Psiformer LayerNorm `scale`, `offset` & affine broadcasts)
- **Forward op**: $Y = X \odot \gamma + \beta$ where leading axis 0 of $X, Y$ is walker batch $B$.
- **Per-walker parameter tangents** (summing over all non-batch broadcast dimensions, e.g. $N_e$):
  $$d\gamma^{\text{re}}_b = \sum_{\text{non-batch }\notin \text{shape}(\gamma)} X_b \odot g^{\text{re}}_b, \qquad d\beta^{\text{re}}_b = \sum_{\text{non-batch }\notin \text{shape}(\beta)} g^{\text{re}}_b.$$
- **Batch diagonal statistics**:
  $$D_{\gamma,\text{batch}} = \frac{2}{B} \sum_{b=1}^B \Big((d\gamma^{\text{re}}_b)^2 + (d\gamma^{\text{im}}_b)^2\Big), \qquad D_{\beta,\text{batch}} = \frac{2}{B} \sum_{b=1}^B \Big((d\beta^{\text{re}}_b)^2 + (d\beta^{\text{im}}_b)^2\Big), \qquad s = 1.0.$$

#### Block Type 5: `NaiveDiagonal` (Generic Untagged Parameters: Envelope $\pi, \sigma$, Jastrow `ee_par`, `ee_anti`)
- **In `kfac_jax` (`NaiveDiagonal`)**: When `register_only_generic=False` (default), parameters not matched by a graph pattern receive a `generic` tag, where `dw` is the **batch-summed** parameter sensitivity $dw^{\text{re}} = \sqrt{2}\sum_{b=1}^B \frac{\partial \mathrm{Re}\ln\Psi_b}{\partial w}$:
  $$D_{w,\text{batch}}^{\text{kfac\_jax}} = \frac{2}{B}\left[ \left(\sum_{b=1}^B \frac{\partial \mathrm{Re}\ln\Psi_b}{\partial w}\right)^{\!2} + \left(\sum_{b=1}^B \frac{\partial \mathrm{Im}\ln\Psi_b}{\partial w}\right)^{\!2} \right], \qquad s = 1.0.$$
- **Native C++ Improvement Option**: Because C++ already computes per-walker gradients for these tiny leaves ($< 500$ scalars total across all envelopes and Jastrows), C++ SHOULD support `kfac_generic_mode` $\in \{\text{"kfac\_jax\_exact"},\; \text{"per\_walker\_diag"}\}$:
  - `"kfac_jax_exact"`: exact formula above (for bit-exact golden regression tests against JAX `kfac_jax`).
  - `"per_walker_diag"`: unbiased per-walker diagonal $\frac{2}{B} \sum_{b=1}^B \big[(\partial_w \mathrm{Re}\ln\Psi_b)^2 + (\partial_w \mathrm{Im}\ln\Psi_b)^2\big]$, avoiding the batch-sum outer-product bias of `NaiveDiagonal`.

### 4.4 Exact $\pi$-Adjusted Kronecker Factored Damping & Matrix Powers
Sources: `kfac_jax.utils.pi_adjusted_kronecker_factors` and `CurvatureBlock.multiply_matpower`.

Let $\gamma_{\text{id}} = \text{l2\_reg} + \text{damping}$ be the total identity weight (`cfg.optim.kfac.l2_reg + cfg.optim.kfac.damping`, default $0 + 0.001 = 0.001$), and let $s = \text{fixed\_scale}$ ($1$, $M_{\text{rep}}$, or $3$).

1. **Rescale identity weight by block `fixed_scale`**:
   $$\tilde{\gamma} = \frac{\gamma_{\text{id}}}{s}.$$
2. **For a 2-factor Kronecker block $(A, G) \in \mathbb{R}^{d_A \times d_A} \times \mathbb{R}^{d_G \times d_G}$** (`DenseTwoKroneckerFactored`, `RepeatedDenseBlock`, or each atom $j$ of `QmcBlockedDense`):
   - Average diagonal norms:
     $$n_A = \frac{\mathrm{tr}(A)}{d_A}, \qquad n_G = \frac{\mathrm{tr}(G)}{d_G}.$$
   - **Zero-norm guard**: If $\min(n_A, n_G) \le 0$:
     $$\hat{A} = \sqrt{\tilde{\gamma}}\, I_{d_A}, \qquad \hat{G} = \sqrt{\tilde{\gamma}}\, I_{d_G}.$$
   - **Regular case** ($\min(n_A, n_G) > 0$, assuming $d_A > 1$ and $d_G > 1$):
     $$c_2 = \sqrt{n_A n_G} = \exp\!\Big(\tfrac{1}{2}(\ln n_A + \ln n_G)\Big), \qquad \hat{d} = \frac{\sqrt{\tilde{\gamma}}}{c_2},$$
     $$\hat{A} = \frac{c_2}{n_A} A + (\hat{d} c_2)\, I_{d_A} = \sqrt{\frac{n_G}{n_A}}\, A + \sqrt{\tilde{\gamma}}\, I_{d_A} \quad \Longleftrightarrow \quad A + \pi \sqrt{\tilde{\gamma}}\, I_{d_A} \text{ with } \pi = \sqrt{\frac{n_A}{n_G}},$$
     *(Note: $(\frac{c_2}{n_A} A + \sqrt{\tilde{\gamma}} I) \otimes (\frac{c_2}{n_G} G + \sqrt{\tilde{\gamma}} I) = (A + \pi\sqrt{\tilde{\gamma}} I) \otimes (G + \pi^{-1}\sqrt{\tilde{\gamma}} I)$ identically because $\frac{c_2}{n_A}\frac{c_2}{n_G} = 1$ and $\frac{c_2}{n_A} = \pi^{-1}$! Special scalar-factor branch if $d_A = 1$ or $d_G = 1$: if one factor is $1\times 1$, `num_non_scalars = 1`, $c_{\text{non\_scalar}} = c_2^2 = n_A n_G$, $\hat{d} = \tilde{\gamma} / (n_A n_G)$, the $1\times 1$ factor gets $c_2 \cdot [1]$ without damping, and the non-scalar factor gets $c_2 (U + \hat{d} I)$; if both are $1\times 1$, both get $\sqrt{n_A n_G + \tilde{\gamma}} \cdot [1]$.)*
3. **Cached Factor Inversion (every `invert_every` steps, default `1`)**:
   - Symmetrize $\hat{A}, \hat{G}$ and invert via Cholesky `dpotrf` + `dpotri` (with PSD eigendecomposition fallback `safe_psd_eigh`: clamp $\lambda_i \leftarrow \max(\lambda_i, 0)$ if Cholesky fails).
   - Store scaled cached inverse factors:
     $$\tilde{A}_{\text{inv}} = s^{-1/2} \hat{A}^{-1}, \qquad \tilde{G}_{\text{inv}} = s^{-1/2} \hat{G}^{-1}.$$
   - Applying $(F_{\text{block}} + \gamma_{\text{id}} I)^{-1}$ to block gradient matrix $\nabla_\Theta \in \mathbb{R}^{\tilde{d}_{\text{in}} \times d_{\text{out}}}$ is two tiny GEMMs:
     $$P_\Theta = \tilde{A}_{\text{inv}}\, \nabla_\Theta\, \tilde{G}_{\text{inv}}^T = s^{-1} \hat{A}^{-1} \nabla_\Theta \hat{G}^{-1}.$$
   - *(Note: `CurvatureBlock.multiply_matpower(..., power=-1, use_cached=True)` multiplies the cached result by `fixed_scale() ** (-1) = s^{-1}`, whereas `_update_cache` only multiplies by `state_dependent_scale ** (-1) = 1`! Verify not to double-divide by $s$: total scaling on $\hat{A}^{-1} \nabla_\Theta \hat{G}^{-1}$ is **once** by $s^{-1}$!)*
4. **For a Diagonal block $D$ (`ScaleAndShiftDiagonal` / `NaiveDiagonal`, $s = 1$)**:
   $$(F_{\text{diag}} + \gamma_{\text{id}} I)^{-1} g = \frac{g}{D + \gamma_{\text{id}}}.$$

### 4.5 Native C++ Single-Backward-Pass Fusion (Zero `kfac_jax`, $2\times$ Faster VJP)
In JAX, `kfac_jax.Optimizer` executes **two separate backward passes** per training step:
1. One `losses_vjp` backward pass with unit/$\sqrt{2}$ seed on $\ln|\Psi|$ to accumulate $(A, G)$, and
2. A second `value_and_grad(evaluate_loss)` backward pass seeded with $\frac{1}{B}(E_{L,b}^{\text{clip}} - \bar{E}^{\text{clip}})$ to accumulate $\nabla_\theta \mathcal{L}$.

**In C++, all activations in FermiNet and Psiformer are strictly per-walker independent!** Therefore, C++ computes **both** exact KFAC $(A_{\text{batch}}, G_{\text{batch}})$ AND exact parameter gradients $\nabla_\theta \mathcal{L}$ in **ONE forward pass + ONE unit-seed backward pass** per walker batch:
1. Run forward pass + local energy $E_L(x_b)$ ($b = 1, \dots, B$), caching forward layer inputs $X_b \in \mathbb{R}^{M_{\text{rep}} \times d_{\text{in}}}$.
2. Compute clipped scalar energy weights $w^{\text{E}}_b = \frac{1}{B_{\text{tot}}}(E_{L,b}^{\text{clip}} - \bar{E}^{\text{clip}})$ (for real; for complex, run unit backward for $\mathrm{Re}\ln\Psi$ and $\mathrm{Im}\ln\Psi$ with $w^{\text{E,re}}_b = \frac{2}{B_{\text{tot}}}(\mathrm{Re}\,E_{L,b}^{\text{clip}} - \mathrm{Re}\,\bar{E}^{\text{clip}})$, $w^{\text{E,im}}_b = \frac{2}{B_{\text{tot}}}\mathrm{Im}\,E_{L,b}^{\text{clip}}$).
3. Run **one** unit-cotangent backward pass $\frac{\partial \ln|\Psi_b|}{\partial Y_b} = g_b \in \mathbb{R}^{M_{\text{rep}} \times d_{\text{out}}}$ from top to bottom. At each linear/envelope/norm layer:
   - **KFAC curvature stats** (if `step % cov_update_every == 0`):
     - $A_{\text{batch}} = \frac{1}{B M_{\text{rep}}} \tilde{X}^T \tilde{X}$ via BLAS `dsyrk` (`CBLASUpper`, `CblasTrans`),
     - $G_{\text{batch}} = \frac{2}{B M_{\text{rep}}} g^T g$ via BLAS `dsyrk`.
   - **Exact energy parameter gradient**:
     - Scale $g^{\text{weighted}}_{b,m,:} = w^{\text{E}}_b\, g_{b,m,:}$ on the fly (an $O(B M_{\text{rep}} d_{\text{out}})$ streaming register scale) and compute $\nabla_\Theta \mathcal{L} = \tilde{X}^T g^{\text{weighted}}$ via BLAS `dgemm`!
   - Propagate the **unweighted** sensitivity $g_b \mapsto g_b W^T$ to the previous layer!

This yields **bit-identical** $(A_{\text{batch}}, G_{\text{batch}}, \nabla_\theta \mathcal{L})$ to JAX `kfac_jax` while eliminating an entire network VJP pass!

### 4.6 Complete KFAC Optimizer Step (`train.py:476-523, 1500-1521`)
Config (`cfg.optim.kfac`): `momentum = 0.0`, `damping = 0.001`, `l2_reg = 0.0`, `norm_constraint = 0.001`, `cov_ema_decay = 0.95`, `invert_every = 1`, `min_damping = 1e-4`.
State: `step_counter` (`0`), `data_seen` (`0`), `velocities` $v \in \mathbb{R}^P$ (`0`), per-block `WeightedMovingAverage` factors + inverse cache.

At step $k = \text{step\_counter}$:
1. Evaluate $\eta_k = \text{learning\_rate\_schedule}(k)$, $\gamma_{\text{id}} = \text{l2\_reg} + \text{damping}$, $\mu = \text{kfac.momentum}$.
2. Single fused forward + local energy + backward pass $\to (\text{loss}, \text{aux}, g, \{A_{\text{batch}}, G_{\text{batch}}\})$. All-reduce (`MPI_Allreduce` mean) $g$ and curvature stats across ranks.
3. Update `WeightedMovingAverage` of all curvature blocks with `ema_old = cov_ema_decay`, `ema_new = 1.0`.
4. If $k \bmod \text{invert\_every} == 0$: recompute $\pi$-adjusted factor inverses $(\tilde{A}_{\text{inv}}, \tilde{G}_{\text{inv}})$ with $\gamma_{\text{id}}$.
5. Precondition gradient blockwise: $p = (F_{\text{KFAC}} + \gamma_{\text{id}} I)^{-1} g$.
6. **KFAC Norm Constraint** (`_maybe_apply_norm_constraint`):
   $$q = \eta_k^2\, \langle p, g \rangle, \qquad \kappa = \min\!\left(1.0,\; \sqrt{\frac{\text{norm\_constraint}}{q}}\right), \qquad \hat{p} = \kappa\, p.$$
7. **Velocity & Parameter Update**:
   $$\Delta\theta = -\eta_k \hat{p} + \mu v, \qquad \theta \leftarrow \theta + \Delta\theta, \qquad v \leftarrow \Delta\theta.$$
8. `data_seen += B_total`, `step_counter += 1`.

---

## 5. Enhanced Preconditioned SPRING & RNC-SPRING (`spring.py`, `preconditioners.py`, `gram.py`, `rnc.py`)

### 5.1 Mathematical Formulation of P-SPRING (`spring.py:424-864`)
Let $O_i \in \mathbb{R}^P$ ($i=1,\dots,B_{\text{tot}}$) denote $\nabla_\theta \ln|\Psi(x_i)|$ for real wavefunctions, or for complex wavefunctions stack $O_{\text{re}, i} = \nabla_\theta \mathrm{Re}\ln\Psi(x_i)$ ($i=1,\dots,B_{\text{tot}}$) followed by $O_{\text{im}, i} = \nabla_\theta \mathrm{Im}\ln\Psi(x_i)$ ($i=1,\dots,B_{\text{tot}}$) for $M_{\text{tot}} = 2 B_{\text{tot}}$ rows.
With walker probabilities $p_i$ ($\sum_{i=1}^{B_{\text{tot}}} p_i = 1$):
- Weighted mean score(s): $\mu_{re} = \sum_{i=1}^{B_{\text{tot}}} p_i O_{\text{re}, i} \in \mathbb{R}^P$ (and $\mu_{im} = \sum_{i=1}^{B_{\text{tot}}} p_i O_{\text{im}, i} \in \mathbb{R}^P$ if complex). Define $M = [\mu_{re}] \in \mathbb{R}^{P \times 1}$ (real, $d_g = 1$) or $M = [\mu_{re}, \mu_{im}] \in \mathbb{R}^{P \times 2}$ (complex, $d_g = 2$).
- Centered weighted Jacobian $\bar{O} \in \mathbb{R}^{M_{\text{tot}} \times P}$:
  $$\bar{O}_{re, i} = \sqrt{p_i}(O_{re, i} - \mu_{re}), \qquad \bar{O}_{im, i} = \sqrt{p_i}(O_{im, i} - \mu_{im}).$$
  Note that $\bar{O}^T \bar{O}$ is the exact centered empirical Quantum Geometric Tensor (Fubini-Study metric), and for $\gamma = 1$, $\bar{O}^T \bar{O} + \gamma M M^T = O_{\text{raw}}^T \mathrm{diag}(p) O_{\text{raw}}$ (uncentered QGT)!

At step $t$, P-SPRING solves the **strictly convex preconditioned Kaczmarz proximal subproblem** for velocity $\phi_t \in \mathbb{R}^P$:
$$\phi_t = \arg\min_{\phi \in \mathbb{R}^P} \left\{ \frac{1}{2}\|\bar{O}\phi - \bar{\epsilon}\|_2^2 + \frac{\gamma}{2}\|M^T \phi\|_2^2 + \frac{\lambda_t}{2}\big\|D_t^{1/2}(\phi - \mu_t \phi_{t-1})\big\|_2^2 \right\}$$
whose exact optimality condition is:
$$\big(\bar{O}^T \bar{O} + \gamma M M^T + \lambda_t D_t\big)\phi_t = \bar{O}^T \bar{\epsilon} + \lambda_t \mu_t D_t \phi_{t-1}.$$

### 5.2 Diagonal Fisher Preconditioner $D_t$ (`preconditioners.py:236-353`)
1. **Batch Diagonal Fisher**:
   $$f_j = (\mathrm{diag}\,\bar{O}^T \bar{O})_j = \sum_{i=1}^{B_{\text{tot}}} p_i (O_{re, ij} - \mu_{re, j})^2 \; \Big[ + \sum_{i=1}^{B_{\text{tot}}} p_i (O_{im, ij} - \mu_{im, j})^2 \Big], \quad j=1,\dots,P.$$
2. **Bias-Corrected EMA** (`precond_ema_decay` $= \gamma_F = 0.95$):
   $$m_{t+1} = \gamma_F m_t + (1 - \gamma_F) f, \qquad \hat{f} = \frac{m_{t+1}}{\max(1 - \gamma_F^{t+1},\; 10^{-8})}.$$
   *(At $t=0$, $1 - \gamma_F^1 = 1 - \gamma_F \implies \hat{f} = f$ identically.)*
3. **Optional Blockwise Leaf Pooling** (`precond_per_leaf = true`, default `false`):
   For each leaf $\ell$ with slice $[s_\ell : e_\ell)$, replace $\hat{f}_{[s_\ell:e_\ell]} \leftarrow \frac{1}{e_\ell - s_\ell} \sum_{j=s_\ell}^{e_\ell-1} \hat{f}_j$.
4. **Factored Power & Mean-1 Normalization** (`precond_power` $= \beta = 0.25$, `precond_eps` $= \epsilon_P = 10^{-8}$, `precond_normalize = true`):
   - Clamp $f_{\text{eff}} = \max(\hat{f}, 0)$.
   - **Fast path**: If $\beta == 0$: $D_t = D_t^{-1} = D_t^{-1/2} = \mathbf{1}_P$ (exact isotropic SPRING).
   - If `precond_normalize == true` (default):
     $$\bar{f} = \frac{1}{P}\sum_{j=1}^P f_{\text{eff}, j}, \qquad f_{\text{rel}} = \begin{cases} f_{\text{eff}} / \bar{f}, & \bar{f} > 10^{-30}, \\ \mathbf{1}_P, & \bar{f} \le 10^{-30}, \end{cases}$$
     $$D_{\text{raw}} = (f_{\text{rel}} + \epsilon_P)^\beta, \qquad \bar{D}_{\text{raw}} = \max\!\left(\frac{1}{P}\sum_{j=1}^P D_{\text{raw}, j},\; 10^{-30}\right), \qquad D_t = \frac{D_{\text{raw}}}{\bar{D}_{\text{raw}}}.$$
     **Crucial Invariant**: $\frac{1}{P}\sum_{j=1}^P D_{t,j} = 1.0$, keeping damping $\lambda_t$ scale-invariant across model sizes!
   - If `precond_normalize == false`: $D_t = (f_{\text{eff}} + \epsilon_P)^\beta$.
   - Return $(D_t,\; D_t^{-1},\; D_t^{-1/2} = \sqrt{D_t^{-1}})$.

### 5.3 Dual $M_{\text{tot}} \times M_{\text{tot}}$ Solve & Schur-Guarded Cholesky (`preconditioners.py:498-644`)
Define the right-preconditioned centered Jacobian $\tilde{O} = \bar{O} D_t^{-1/2} \in \mathbb{R}^{M_{\text{tot}} \times P}$ and the symmetric PSD dual Gram matrix $G_c = \tilde{O}\tilde{O}^T \in \mathbb{R}^{M_{\text{tot}} \times M_{\text{tot}}}$.

#### Centered Kaczmarz Solve ($\gamma = 0$ base solution $\phi_c$)
1. Compute predictive residual in walker space:
   $$o_{\text{prev}} = \tilde{O}(D_t^{1/2} \phi_{t-1}) = \bar{O}\phi_{t-1} \in \mathbb{R}^{M_{\text{tot}}}, \qquad r = \bar{\epsilon} - \mu_t o_{\text{prev}}.$$
2. Symmetrize $G_{\text{sym}} = \frac{1}{2}(G_c + G_c^T)$ in `solver_dtype` (`float64` or `float32`), $\lambda_{\text{safe}} = \max(\lambda_t, 10^{-30})$, and factor $A_{\text{spd}} = G_{\text{sym}} + \lambda_{\text{safe}} I_{M_{\text{tot}}}$:
   - **If `solver == 'cholesky'` (default)**:
     - Compute lower Cholesky factor $L = \mathrm{chol}(G_{\text{sym}} + \lambda_{\text{safe}} I)$ (`LAPACKE_dpotrf`).
     - **Schur-Complement Pivot Guard**: Because $G_{\text{sym}} \succeq 0$ in exact arithmetic implies every Schur complement $\ge \lambda_{\text{safe}}$, every exact diagonal pivot satisfies $L_{ii} \ge \sqrt{\lambda_{\text{safe}}}$. In finite precision (`float32` or ill-conditioned Gram), rounding can make $G_{\text{sym}} + \lambda_{\text{safe}} I$ slightly indefinite or nearly singular without producing NaN, creating catastrophic $1/L_{ii}^2$ spikes! Check:
       $$\text{chol\_ok} = \Big(\forall i,j:\; \mathrm{isfinite}(L_{ij})\Big) \land \Big(\forall i:\; L_{ii} \ge 0.5\sqrt{\lambda_{\text{safe}}}\Big).$$
     - If `chol_ok`, solve $L L^T c = r$ (`LAPACKE_dpotrs`); if $\mathrm{all}(\mathrm{isfinite}(c))$, accept $c$.
     - **Fallback (`!chol_ok` or non-finite solve, or `solver == 'eigh'`)**: Eigendecompose $G_{\text{sym}} = V \mathrm{diag}(\sigma) V^T$ (`LAPACKE_dsyevd`), clamp $\sigma_+ = \max(\sigma, 0)$, and compute $c = V \mathrm{diag}\big((\sigma_+ + \lambda_{\text{safe}})^{-1}\big) V^T r$.
3. Lift dual solution back to parameter space:
   $$\phi_c = \mu_t \phi_{t-1} + D_t^{-1/2} \odot (\tilde{O}^T c).$$

### 5.4 Cancellation-Free Rank-1/Rank-2 SMW Mean-Score Gauge Lock (`rnc.py:151-352`)
Because $\mathbf{1}^T \mathrm{diag}(\sqrt{p}) \bar{O} = 0$, the global log-norm gauge mode $M = [\mu_{re}]$ (or $[\mu_{re}, \mu_{im}]$) lies in $\ker(\bar{O})$ and would otherwise be damped only by $\lambda_t D_t$, allowing $O(1/\lambda_t)$ drift along determinant/envelope log-scale directions. Setting $\gamma = \text{mean\_score\_weight} > 0$ (default $1.0$) locks $M$ via the Sherman-Morrison-Woodbury identity **reusing the already-factored $(G_c + \lambda_t I)$**:

1. **Build `GaugeLockCache` once per step**:
   - Preconditioned gauge columns: $\tilde{M} = D_t^{-1/2} \odot M \in \mathbb{R}^{P \times d_g}$ ($d_g = 1$ real, $2$ complex).
   - Project onto walker space: $H = \tilde{O}\tilde{M} \in \mathbb{R}^{M_{\text{tot}} \times d_g}$.
   - Solve $U = (G_c + \lambda_t I)^{-1} H \in \mathbb{R}^{M_{\text{tot}} \times d_g}$ using `solve_from_factor`.
   - **Cancellation-free residual** $Z = \tilde{M} - \tilde{O}^T U \in \mathbb{R}^{P \times d_g}$:
     Note that $M^T (\bar{O}^T\bar{O} + \lambda_t D_t)^{-1} M = \frac{1}{\lambda_t}\big(\|\tilde{M}\|^2 - H^T U\big)$ suffers catastrophic $O(1) - O(1)$ cancellation when $\lambda_t \ll \|M\|^2$! Using the algebraic identity
     $$\tilde{M}^T \big(I - \tilde{O}^T(G_c + \lambda_t I)^{-1}\tilde{O}\big)\tilde{M} = \|Z\|_2^2 + \lambda_t \|U\|_2^2,$$
     every term is a **sum of squares**!
   - Capacitance matrix:
     - Real ($d_g = 1$): scalar $\mathrm{denom} = \max\!\big(\frac{\lambda_t}{\gamma} + \lambda_t \|u\|_2^2 + \|z\|_2^2,\; 10^{-30}\big)$, parameter correction vector $v_g = D_t^{-1/2} \odot z \in \mathbb{R}^P$.
     - Complex ($d_g = 2$): $2\times 2$ SPD matrix $C_{\text{tot}} = \frac{\lambda_t}{\gamma} I_2 + \lambda_t U^T U + Z^T Z \in \mathbb{R}^{2\times 2}$, $V_g = D_t^{-1/2} \odot Z \in \mathbb{R}^{P \times 2}$.
2. **Apply Gauge Lock** to any centered solution $x_c \in \mathbb{R}^P$ with optional uncentered scalar gauge RHS $b_{\text{gauge}} \in \mathbb{R}^{d_g}$ ($b_{\text{gauge}} = 0$ for $\phi_t$ and weight decay; $b_{\text{gauge}} = \bar{f}_k$ for RNC order $k \ge 2$):
   - Real ($d_g = 1$): $\alpha = (\mu_{re}^T x_c + b_{\text{gauge}}) / \mathrm{denom}$,
     $$x = x_c - \alpha v_g, \qquad \Delta(\bar{O}x) = -(\lambda_t \alpha) u, \qquad \gamma_{\text{res}} = \lambda_t \alpha.$$
   - Complex ($d_g = 2$): Solve $2\times 2$ linear system $C_{\text{tot}} \boldsymbol{\alpha} = M^T x_c + b_{\text{gauge}}$,
     $$x = x_c - V_g \boldsymbol{\alpha}, \qquad \Delta(\bar{O}x) = -U (\lambda_t \boldsymbol{\alpha}), \qquad \boldsymbol{\gamma}_{\text{res}} = \lambda_t \boldsymbol{\alpha}.$$
3. **Exact Batch Fubini-Study Norm (Zero Extra JVP!)**:
   $$\bar{O}\phi_t = \mu_t o_{\text{prev}} + G_c c + \Delta(\bar{O}\phi_t), \qquad \|\phi_t\|_{\text{FS}}^2 = \|\bar{O}\phi_t\|_2^2, \qquad \|\phi_t\|_D^2 = \phi_t^T D_t \phi_t, \qquad \|\phi_t\|_2^2 = \phi_t^T \phi_t.$$
   *(Notice $G_c c = r - \lambda_t c$, or explicit matrix-vector multiply $G_{\text{sym}} c$ in $O(M_{\text{tot}}^2)$.)*

### 5.5 Dual-Space Trust Region & Decoupled Nullspace Weight Decay
1. **Trust-Region Scaling (`compute_trust_region_scale`, `preconditioners.py:416-496`)**:
   With effective step size $\eta_{\text{eff}} = \eta(t) \cdot \text{step\_scale}$ (`step_scale = 1.0`):
   $$\|\phi_t\|_{\mathcal{M}}^2 = \begin{cases} \max\!\big(\|\phi_t\|_{\text{FS}}^2,\; \|\phi_t\|_D^2\big), & \text{metric} = \text{'fubini\_study'} \quad (\text{DEFAULT}), \\ \|\phi_t\|_{\text{FS}}^2 + \|\phi_t\|_D^2, & \text{metric} = \text{'damped\_fubini\_study'}, \\ \|\phi_t\|_{\text{FS}}^2, & \text{metric} = \text{'fubini\_study\_pure'}, \\ \|\phi_t\|_D^2, & \text{metric} = \text{'precond'}, \\ \|\phi_t\|_2^2, & \text{metric} = \text{'euclidean'}, \\ 0 \text{ (unconstrained)}, & \text{metric} = \text{'none'} \lor \text{norm\_constraint} \le 0. \end{cases}$$
   *(Why `max(FS, D)` is default: because $P \gg B$, $\bar{O}$ has a $(P - B)$-dimensional nullspace where $\|\phi\|_{\text{FS}} = 0$; pure FS clipping leaves nullspace momentum $\mu_t \approx 0.99$ unbounded! Taking $\max(\|\phi\|_{\text{FS}}^2, \|\phi\|_D^2)$ bounds both the physical wavefunction change and the $(P - B)$ nullspace parameter step while staying calibration-compatible with classic `1e-3` SR budgets.)*
   $$s_{\text{trust}} = \min\!\left(1.0,\; \sqrt{\frac{\text{norm\_constraint}}{\max(\eta_{\text{eff}}^2 \|\phi_t\|_{\mathcal{M}}^2,\; 10^{-30})}}\right), \qquad \Delta_1 = -(\eta_{\text{eff}} s_{\text{trust}})\,\phi_t.$$
   Momentum write-back: $\phi_{\text{stored}} = s_{\text{trust}} \phi_t$ if `constrain_momentum = true` (default) else $\phi_t$.

2. **Four Weight-Decay Modes (`spring.py:664-738`)** (active when `weight_decay > 0`):
   - Raw target $w_{\text{wd}} \in \mathbb{R}^P$:
     - `'nullspace'` (default) or `'decoupled'`: $w_{\text{wd}} = m_{\text{wd}} \odot \theta$.
     - `'nullspace_anchor'`: $w_{\text{wd}} = m_{\text{wd}} \odot (\theta - \theta_{\text{anchor}})$, where $\theta_{\text{anchor}}$ is captured at `optimizer.init(params)` (e.g., HF-pretrained weights!).
     - `'nullspace_spherical'`: $w_{\text{wd}} = g_{\text{sph}}(\theta)$ from Section 1.2.
   - Projection onto the instantaneous QGT nullspace:
     - If `'decoupled'` (AdamW-style): $v_{\text{wd}} = w_{\text{wd}}$.
     - If `'nullspace'`, `'nullspace_anchor'`, or `'nullspace_spherical'`: compute exact $(\bar{O}^T\bar{O} + \gamma M M^T + \lambda_t D_t)^{-1}(\lambda_t D_t w_{\text{wd}})$ **reusing the cached Cholesky factor and `GaugeLockCache`**:
       $$q_w = \tilde{O}(D_t^{1/2} \odot w_{\text{wd}}), \qquad c_w = (G_c + \lambda_t I)^{-1} q_w, \qquad v_c = w_{\text{wd}} - D_t^{-1/2} \odot (\tilde{O}^T c_w),$$
       then apply `apply_gauge_lock(v_c, gauge_cache)` $\to v_{\text{wd}}$. Along stiff wavefunction directions ($\sigma_k \gg \lambda_t$), $v_{\text{wd}}$ is suppressed by $\frac{\lambda_t}{\sigma_k + \lambda_t} \to 0$ (zero variational energy bias!), while in the $(P - B)$ nullspace ($\sigma_k = 0$), $v_{\text{wd}} = w_{\text{wd}}$ at full strength!
   - Applied **strictly outside** the Kaczmarz momentum buffer $\phi_{\text{stored}}$ and after trust-region / RNC curve assembly:
     $$\Delta\theta \leftarrow \Delta\theta - \min(\eta_{\text{eff}} \cdot \text{weight\_decay},\; 0.5)\, v_{\text{wd}}.$$

3. **NaN Rollback Guard (`spring.py:740-760`)**:
   Check `update_finite = all(isfinite(delta_theta)) && all(isfinite(phi_stored)) && isfinite(loss)`. If `!update_finite`, roll back completely: $\theta_{\text{next}} = \theta$, `state_next` copies `state` except `step = state.step + 1`.

### 5.6 Four Gram Execution Engines in `gram.py` (`gram.py:1-3185`)

| Engine (`gram_mode`) | Memory Footprint | Exact Algorithm & C++ Implementation |
| :--- | :--- | :--- |
| **`'dense'`** | $O(M_{\text{tot}} P + M_{\text{tot}}^2)$ | Evaluate per-walker gradients $O_i$ (all at once if `jacobian_chunk_size == 0`, else in walker chunks of $C$), center by weighted mean $\mu_O = \sum_i p_i O_i$, scale $\tilde{O}_i = \sqrt{p_i}(O_i - \mu_O) D_t^{-1/2}$, compute $G_c = \tilde{O}\tilde{O}^T$ via a single BLAS `dsyrk` (`CblasRowMajor, CblasUpper, CblasNoTrans`), Cholesky solve, lift $\tilde{O}^T c$ via `dgemv`. **Fastest mode on single node when $M_{\text{tot}} P \le 1.5\text{ GB}$!** |
| **`'sharded'`** | $O(M_{\text{tot}} (P/G) + M_{\text{tot}}^2)$ per rank | Multi-GPU / multi-MPI-rank engine ($G$ ranks, $B_{\text{dev}} = B_{\text{tot}}/G$ walkers/rank): chunk walkers in slices of $C$, compute local $(C, P)$ Jacobian, redistribute via `MPI_Alltoall` into parameter-sharded $(G \cdot C, P_{\text{local}})$ where $P_{\text{local}} = \lceil P/G \rceil$ (zero-padded if $P \bmod G \ne 0$). Accumulate local weighted mean/variance via **weighted parallel Chan recurrence** (`_chan_update_local`: $W = W_A + W_B$, $\delta = \mu_B - \mu_A$, $\mu = \mu_A + \frac{W_B}{W}\delta$, $M_2 = M_{2,A} + M_{2,B} + \frac{W_A W_B}{W}\delta^2$). Assemble local Gram contribution $G_{\text{local}} = \tilde{O}_{\text{shard}} \tilde{O}_{\text{shard}}^T$ in column tiles $\le 512\text{ MiB}$, `MPI_Allreduce(SUM)` $G_c \in \mathbb{R}^{M_{\text{tot}}\times M_{\text{tot}}}$, solve locally, back-project $\phi_{\text{local}}$, `MPI_Allgather` $\phi \in \mathbb{R}^P$. |
| **`'streaming'`** | **$O(C \cdot P + M_{\text{tot}}^2)$** (zero $(B, P)$ buffer!) | Exact Gram when $B \cdot P$ exceeds RAM/VRAM (`streaming_max_bytes = 1.5 GB`):<br>• **Pass 1**: Stream walker chunks of size $C$, accumulating exact cancellation-free weighted Chan mean $\mu_O$, diagonal Fisher $f$, $o_{\text{prev}} = \bar{O}\phi_{t-1}$, and (if $\gamma>0$) $H = \tilde{O}\tilde{M}$.<br>• **Pass 2**: Double-loop over upper-triangular chunk pairs $0 \le a \le b < N_{\text{chunks}}$, recomputing $\tilde{O}_a, \tilde{O}_b$ and filling $G_{ab} = \tilde{O}_a \tilde{O}_b^T$, $G_{ba} = G_{ab}^T$.<br>• **Pass 3 (Single-VJP Back-Projection Trick!)**: Using $\bar{O}^T c = \sum_{i=1}^{B_{\text{tot}}} \alpha_i \nabla_\theta \ln|\Psi_i|$ with $\alpha_i = c_i \sqrt{p_i} - p_i \sum_{j=1}^{B_{\text{tot}}} c_j \sqrt{p_j}$ (and separate $\alpha_{re}, \alpha_{im}$ for complex), execute **ONE** chunked weighted VJP pass instead of re-materializing $O$! *(If RNC $K \ge 2$ or nullspace WD requires multiple RHS solves, batch them via `_batched_vjp_backproject`.)* |
| **`'nystrom'`** | $O(R \cdot P + M_{\text{tot}} R)$ ($R = \text{nystrom\_rank} = 256$) | Sub-cubic $O(M_{\text{tot}} R^2)$ randomized Nyström solver (`gram.py:1395-1995`):<br>1. Sample $R = \min(\text{nystrom\_rank}, B_{\text{tot}})$ uniform landmark walkers without replacement (for complex, include both $\text{re}$ and $\text{im}$ rows $\implies R_{\text{tot}} = 2R$).<br>2. Compute centered landmark Jacobian $\tilde{O}_L \in \mathbb{R}^{R_{\text{tot}} \times P}$ (`O(R P)` memory) and stream full-batch cross-Gram $C = \tilde{O}\tilde{O}_L^T \in \mathbb{R}^{M_{\text{tot}} \times R_{\text{tot}}}$, extracting landmark block $W = C[\text{idx}, :] \in \mathbb{R}^{R_{\text{tot}} \times R_{\text{tot}}}$.<br>3. Symmetrize $W$, `eigh(W)` $= V_W \mathrm{diag}(\sigma_W) V_W^T$; keep modes $\sigma_{W,k} > \mathrm{tol}_{\text{rel}} \cdot \max(\sigma_W)$ ($\mathrm{tol}_{\text{rel}} = 10^{-6}$ in fp32/fp64, $10^{-3}$ in bf16). Form $B_{\text{fac}} = C V_{W,\text{kept}} \Sigma_{W,\text{kept}}^{-1/2} \in \mathbb{R}^{M_{\text{tot}} \times r'}$.<br>4. Thin SVD $B_{\text{fac}} = U_k \mathrm{diag}(s_k) V_k^T$ ($\hat{\lambda}_k = s_k^2$, $G_{\text{nys}} = U_k \mathrm{diag}(\hat{\lambda}_k) U_k^T$).<br>5. **Orthogonal Tail Regularization** (`nystrom_diagonal_reg`):<br>   • `'tail_mean'` (default): $\bar{\lambda}_\perp = \dfrac{\max(\mathrm{tr}(G_c) - \sum_{k \in \text{kept}} \hat{\lambda}_k,\; 0)}{\max(M_{\text{tot}} - n_{\text{zero}} - r_{\text{kept}},\; 1)}$ ($n_{\text{zero}} = 1$ real, $2$ complex), $\lambda_\perp = \lambda_t + \bar{\lambda}_\perp$, solving $(G_{\text{nys}} + \lambda_\perp U_\perp U_\perp^T + \lambda_t U_k U_k^T) c = r \implies c = U_k \frac{U_k^T r}{\hat{\lambda}_k + \lambda_t} + \frac{r - U_k(U_k^T r)}{\lambda_\perp}$, followed by **1 step of iterative refinement** (`c += solve(r - A_nys(c))`).<br>   • `'woodbury'`: $\lambda_\perp = \lambda_t$.<br>   • `'projected'`: pure in-subspace solve $c = U_k \frac{U_k^T r}{\hat{\lambda}_k + \lambda_t}$ ($c_\perp = 0$).<br>6. Exact $\|\bar{O}\phi_t\|_2^2$ computed via 1 chunked JVP `_jvp_o_bar_vec`! |
| **`'auto'`** | Adaptive | Resolve per-device row count $M_{\text{dev}} = B_{\text{dev}} \times (2 \text{ if complex else } 1)$: if $M_{\text{dev}} \cdot P \cdot \mathrm{sizeof}(\theta) > \text{streaming\_max\_bytes}$ ($1.5\times 10^9$ B), select `'streaming'`; else if $G > 1$, select `'sharded'`; else select `'dense'`. *(Note: `'nystrom'` + `rnc_order > 1` raises `ValueError` at optimizer construction.)* |

### 5.7 Higher-Order RNC-SPRING (`rnc.py:1-1265`)
When `rnc_order` $= K \in \{2, 3\}$ (gated ON when $t \ge \text{rnc\_warmup\_steps}$), P-SPRING replaces the Euclidean chord $\theta + \Delta_1$ with a $K$-th order **Riemann-Normal-Coordinate (geodesic) polynomial curve** in log-wavefunction manifold coordinates:
$$\theta_K(\alpha) = \theta + \alpha \Delta_1 + \frac{\alpha^2}{2}\Delta_2 + \frac{\alpha^3}{6}\Delta_3, \qquad \alpha \in (0, 1].$$

#### Step 1: Second-Order Geodesic Acceleration $\Delta_2$ ($K \ge 2$)
1. Evaluate directional second derivative along $\Delta_1$ for each walker $i$ via nested forward-mode AD (1D Taylor jet of degree 2 — **zero Laplacian / zero kinetic energy calls!**):
   $$f_{2, i} = \left.\frac{d^2}{ds^2} \ln\Psi(x_i;\; \theta + s\Delta_1)\right|_{s=0} = D^2\ln\Psi_i[\Delta_1, \Delta_1].$$
   *(Stacked $[\mathrm{Re}\,f_2;\; \mathrm{Im}\,f_2] \in \mathbb{R}^{2 B_{\text{tot}}}$ if complex; computed in walker chunks if `jacobian_chunk_size > 0`.)*
2. Separate weighted mean $\bar{f}_2 = \sum_i p_i f_{2, i} \in \mathbb{R}^{d_g}$ and centered weighted vector $\bar{F}_{2, i} = \sqrt{p_i}(f_{2, i} - \bar{f}_2) \in \mathbb{R}^{M_{\text{tot}}}$.
3. Solve $(\bar{O}^T \bar{O} + \gamma M M^T + \lambda_t D_t)\Delta_2^{\text{raw}} = -\bar{O}^T \bar{F}_2 - \gamma M \bar{f}_2$ **reusing `spd_factor` and `gauge_cache`**:
   $$u_2 = (G_c + \lambda_t I)^{-1} \bar{F}_2, \qquad \Delta_{2, c} = -D_t^{-1/2} \odot (\tilde{O}^T u_2), \qquad \Delta_2^{\text{raw}} = \mathrm{apply\_gauge\_lock}(\Delta_{2,c},\; \text{gauge\_cache},\; b_{\text{gauge}} = \bar{f}_2).$$
   Also recover $\bar{O}\Delta_2^{\text{raw}} = -G_c u_2 + \Delta(\bar{O}\Delta_2^{\text{raw}})$ and $M^T \Delta_2^{\text{raw}}$ in $O(M_{\text{tot}}^2)$ with zero extra JVP.
4. **Transtrum-Sethna $D$-Norm Safeguard** (`rnc_max_accel_ratio` $= \rho_2 = 0.5$):
   $$\|\Delta_1\|_D = \sqrt{\Delta_1^T D_t \Delta_1}, \qquad \left\|\tfrac{1}{2}\Delta_2^{\text{raw}}\right\|_D = \tfrac{1}{2}\sqrt{(\Delta_2^{\text{raw}})^T D_t \Delta_2^{\text{raw}}},$$
   $$c_2 = \begin{cases} \min\!\left(1.0,\; \dfrac{\rho_2 \|\Delta_1\|_D}{\max(\|\tfrac{1}{2}\Delta_2^{\text{raw}}\|_D,\; 10^{-30})}\right), & \|\Delta_1\|_D > 10^{-30}, \\ 0.0, & \text{otherwise,} \end{cases} \qquad \Delta_2 = c_2 \Delta_2^{\text{raw}}.$$

#### Step 2: Third-Order Cubic Correction $\Delta_3$ ($K == 3$)
1. Evaluate directional third derivative along the quadratic curve $\gamma_2(s) = \theta + s\Delta_1 + \frac{1}{2}s^2 \Delta_2$ via 3-nested 1D JVPs (degree-3 jet):
   $$f_{3, i} = \left.\frac{d^3}{ds^3} \ln\Psi\!\left(x_i;\; \theta + s\Delta_1 + \tfrac{1}{2}s^2 \Delta_2\right)\right|_{s=0} = D^3\ln\Psi_i[\Delta_1, \Delta_1, \Delta_1] + 3\, D^2\ln\Psi_i[\Delta_1, \Delta_2].$$
2. Split into $\bar{f}_3 = \sum_i p_i f_{3,i}$ and $\bar{F}_{3,i} = \sqrt{p_i}(f_{3,i} - \bar{f}_3)$, and solve $(\bar{O}^T\bar{O} + \gamma M M^T + \lambda_t D_t)\Delta_3^{\text{base}} = -\bar{O}^T \bar{F}_3 - \gamma M \bar{f}_3$ identically to Step 1.3.
3. **Optional Riemannian Tangent-Space Rotation (`rnc_k3_tangent_rotation = true`, default `false`, `rnc.py:705-888`)**:
   Accounts for how the tangent basis $A(\theta) = [\bar{O}(\theta);\; \sqrt{\gamma} M(\theta)^T]$ rotates along $\Delta_1$ when projecting the 2nd-order extrinsic residual $r_2 = \bar{F}_2 + \bar{O}\Delta_2$:
   - Compute reverse-over-forward HVP $r_{\text{rot}} = \left(\left.\frac{d}{ds} A(\theta + s\Delta_1)^T\right|_{s=0}\right)(A\Delta_2 + F_2) \in \mathbb{R}^P$:
     Specifically, with cotangent weights $\alpha_i = \sqrt{p_i}\big[(r_{2,i} - \sum_j \sqrt{p_j} r_{2,j} \sqrt{p_i}) + \gamma_{\text{res},2}\sqrt{p_i}\big]$ (where $r_2 = \bar{F}_2 + c_2 \bar{O}\Delta_2^{\text{raw}}$ and $\gamma_{\text{res},2} = \gamma(c_2 M^T \Delta_2^{\text{raw}} + \bar{f}_2)$), differentiate $\theta \mapsto \sum_i \alpha_i D\ln\Psi_i(\theta)[\Delta_1]$ in reverse mode (1 HVP pass).
   - **Row-Space Projection (Critical!)**: Naive $(\bar{O}^T\bar{O} + \lambda_t D_t)^{-1}(-3 r_{\text{rot}})$ amplifies the $(P - B)$ nullspace component of $r_{\text{rot}}$ by $1/\lambda_t \sim 10^3$! Instead, project $-3 r_{\text{rot}}$ strictly onto $\mathrm{Row}(A)$ in metric $D_t$:
     $$w_{\text{rot}} = D_t^{-1} \odot (-3 r_{\text{rot}}), \quad u_{\text{rot}} = (G_c + \lambda_t I)^{-1}(\tilde{O}(D_t^{1/2}\odot w_{\text{rot}})), \quad v_{\text{rot},c} = D_t^{-1/2}\odot (\tilde{O}^T u_{\text{rot}}),$$
     then add the gauge-row projection via `project_row_with_gauge_cache` (`v_proj = w_rot - apply_gauge_lock(w_rot - v_rot_c)`), giving $\Delta_3^{\text{raw}} = \Delta_3^{\text{base}} + (\bar{O}^T\bar{O} + \gamma M M^T + \lambda_t D_t)^{-1}\Pi_{\mathrm{Row}(A)}[-3 r_{\text{rot}}]$.
4. **Cubic $D$-Norm Safeguard** (`rnc_max_k3_ratio` $= \rho_3 = 0.25$):
   $$c_3 = \min\!\left(1.0,\; \frac{\rho_3 \|\Delta_1\|_D}{\max(\|\tfrac{1}{6}\Delta_3^{\text{raw}}\|_D,\; 10^{-30})}\right), \qquad \Delta_3 = c_3 \Delta_3^{\text{raw}}.$$

#### Step 3: Forward-Only ESS & Manifold-Defect Curve Search (`curve_search_backtrack`, `rnc.py:553-687`)
Evaluates ONLY forward $\ln\Psi(x_i; \theta_K(\alpha))$ (zero gradients, zero local energies!) for up to `rnc_max_backtracks + 1` trials ($\ell = 0, \dots, B_{\max}$, default $B_{\max} = 3$):
1. Start at $\alpha_0 = 1.0$. At trial $\ell$ with step fraction $\alpha_\ell$:
   - Form $\Delta\theta(\alpha_\ell) = \alpha_\ell \Delta_1 + \frac{1}{2}\alpha_\ell^2 \Delta_2 + \frac{1}{6}\alpha_\ell^3 \Delta_3$, evaluate $\ln\Psi(x_i; \theta + \Delta\theta(\alpha_\ell))$.
   - **Normalized Importance-Sampling ESS**: Let $\delta_i = \mathrm{Re}\ln\Psi(x_i; \theta + \Delta\theta(\alpha_\ell)) - \mathrm{Re}\ln\Psi(x_i; \theta)$. Shift $u_i = \exp\!\big(2(\delta_i - \max_j \delta_j)\big)$:
     $$\mathrm{ESS}(\alpha_\ell) = \frac{\big(\sum_i p_i u_i\big)^2}{\max\!\big(\sum_i p_i u_i^2,\; 10^{-30}\big)} \in \left[\min_i p_i,\; 1\right].$$
   - **Manifold Linearization Defect**: With centered weighted actual change $\Delta\bar{f}(\alpha_\ell) = \sqrt{p}\big(\Delta\ln\Psi(\alpha_\ell) - \sum_j p_j \Delta\ln\Psi_j(\alpha_\ell)\big)$ and predicted tangent step $\alpha_\ell \bar{O}\Delta_1$:
     $$\eta_{\text{def}}(\alpha_\ell) = \frac{\|\Delta\bar{f}(\alpha_\ell) - \alpha_\ell \bar{O}\Delta_1\|_2}{\max(\|\alpha_\ell \bar{O}\Delta_1\|_2,\; 10^{-15})}.$$
   - Accept if $\mathrm{isfinite}(\mathrm{ESS}) \land \mathrm{isfinite}(\eta_{\text{def}}) \land (\mathrm{ESS} \ge \text{rnc\_min\_ess}) \land (\eta_{\text{def}} \le \text{rnc\_max\_defect})$ (defaults: `min_ess = 0.85`, `max_defect = 0.5`; threshold $\le 0$ disables that check).
   - Otherwise, if $\alpha_\ell > \alpha_{\min}$ (`rnc_min_step_fraction = 0.125`), shrink $\alpha_{\ell+1} = \max(\alpha_\ell \cdot \beta_{\text{bt}},\; \alpha_{\min})$ (`rnc_backtrack_factor = 0.5`) and repeat; if $\ell == B_{\max}$ and still non-finite, fall back to $\alpha_{\min} \Delta_1$ (pure first-order chord).
   - If accepted with $\alpha^* < 1$ and `constrain_momentum == true`, also attenuate $\phi_{\text{stored}} \leftarrow \alpha^* \phi_{\text{stored}}$.

### 5.8 `SpringState` & `SpringAux` Telemetry (`spring.py:72-129`)
- **`SpringState` persistent fields**:
  - `step` (`int32`, init `0`),
  - `phi` (`R^P`, init `0`: Kaczmarz velocity $\phi_{t-1}$),
  - `diag_fisher_ema` (`R^P`, init `0`: running EMA $m_t$ of diagonal QGT),
  - `anchor_params` (`R^P`, init `flatten(params)` if `weight_decay_mode == 'nullspace_anchor'` else length-0 vector).
- **`SpringAux` wraps `AuxiliaryLossData`** and adds 21 scalar diagnostics:
  `damping`, `momentum`, `learning_rate`, `trust_scale`, `fs_norm_sq`, `precond_norm_sq`, `phi_norm_sq`, `gram_trace_mean`, `rnc_step_fraction`, `rnc_ess`, `rnc_defect`, `rnc_accel_scale`, `rnc_d2_norm_sq`, `rnc_k3_scale`, `rnc_d3_norm_sq`, `rnc_backtracks`, `gauge_alpha_norm_sq`.

---

## 6. Convex Woodbury Kronecker-Preconditioned SPRING (`K-SPRING`, `kspring.py`)
Source: `ferminet/optimizers/kspring.py:1-1402`.

### 6.1 Effective Hybrid Metric & Exact $r \times r$ Woodbury Solve
K-SPRING bridges full-$B$ SPRING ($O(B P)$ memory, $O(B^2 P)$ FLOPs) and KFAC ($O(B)$ forward/backward, no cross-layer correlations) by forming a **convex combination** of the full-model damped KFAC curvature $K_t = F_{\text{KFAC}} + (\lambda_t + \lambda_{\text{L2}}) I_P$ and a **rotating $r$-walker exact empirical QGT** ($r \ll B_{\text{tot}}$, default $r = 128$ vs $B_{\text{tot}} = 4096$):
$$F_{\text{eff}} = (1 - \alpha_t) K_t + \alpha_t \bar{O}_r^T \bar{O}_r \; \big[ + \gamma M_r M_r^T \big], \qquad \alpha_t \in (0, 1).$$

Let $c_t = \dfrac{1 - \alpha_t}{\alpha_t} > 0$. Factoring out $\alpha_t$ gives $F_{\text{eff}}|_{\gamma=0} = \alpha_t \big(c_t K_t + \bar{O}_r^T \bar{O}_r\big)$, whose **exact inverse** via the Sherman-Morrison-Woodbury identity reduces to an $m_{\text{tot}} \times m_{\text{tot}}$ SPD solve ($m_{\text{tot}} = r_{\text{tot}}$ real, $2 r_{\text{tot}}$ complex):
$$F_{\text{eff}}^{-1} g = \frac{1}{1 - \alpha_t}\left( p_{\text{kfac}} - Z_r^T \big(G_K + c_t I_{m_{\text{tot}}}\big)^{-1} (\bar{O}_r p_{\text{kfac}}) \right)$$
where:
- $p_{\text{kfac}} = K_t^{-1} g \in \mathbb{R}^P$ (1 KFAC inverse apply),
- $Z_r = \big(K_t^{-1} \bar{O}_r^T\big)^T \in \mathbb{R}^{m_{\text{tot}} \times P}$ (batched KFAC inverse apply across $m_{\text{tot}}$ rows: for each Kronecker block, reshape all $m_{\text{tot}}$ matrices into a 3D batch and execute two batched GEMMs $\tilde{A}_{\text{inv}} \nabla_\Theta^{(i)} \tilde{G}_{\text{inv}}^T$!),
- $G_K = \bar{O}_r Z_r^T = \bar{O}_r K_t^{-1} \bar{O}_r^T \in \mathbb{R}^{m_{\text{tot}} \times m_{\text{tot}}}$ (`MPI_Allreduce(SUM)` if parameter-distributed, `cblas_dgemm`).

### 6.2 Step-by-Step K-SPRING Execution (`kspring.py:553-1180`)
At step $t = \text{state.step}$:
1. **Schedules**: Compute $\eta_{\text{eff}} = \eta(t) \cdot \text{step\_scale}$, $\alpha_t$ (`compute_alpha`), $c_t = (1 - \alpha_t)/\alpha_t$.
2. **Full-Batch Loss, Gradient & KFAC Curvature Update**:
   - Evaluate `(loss, aux), g_all = value_and_grad(evaluate_loss)(params, key, data)` (`pmean` across devices).
   - Determine $\lambda_t$ (`compute_damping`, using `aux.variance`), set $\gamma_{\text{id}} = \lambda_t + \text{l2\_reg}$.
   - If $t \bmod \text{cov\_update\_every} == 0$ (default `1`): update KFAC `WeightedMovingAverage` curvature blocks on the full $B$-walker batch.
   - If $t \bmod \text{invert\_every} == 0$ (default `5`): update KFAC cached $\pi$-adjusted factor inverses with `identity_weight = gamma_id`.
3. **Rotating Subsample & Per-Sample Centered Jacobian $\bar{O}_r$**:
   - Per-device subsample size $r_{\text{dev}} = \min(B_{\text{dev}},\; \max(1, \lceil \text{subsample\_size} / G \rceil))$, $r_{\text{tot}} = r_{\text{dev}} \cdot G$.
   - Deterministic rotating window: `offset = (t * r_dev) % B_dev`, selecting walkers $x_{\text{sub}} = x[\text{offset} : \text{offset} + r_{\text{dev}}]$ (wrapping around $B_{\text{dev}}$ via modular indexing `(offset + k) % B_dev`).
   - Materialize per-walker gradients $O_r \in \mathbb{R}^{m_{\text{tot}} \times P}$ on $x_{\text{sub}}$, compute subsample mean $M_r = \frac{1}{r_{\text{tot}}} \sum_{i=1}^{r_{\text{tot}}} O_{r,i}$ (`[P, 1]` real or `[P, 2]` complex), and center $\bar{O}_{r,i} = \frac{1}{\sqrt{r_{\text{tot}}}}(O_{r,i} - M_r)$.
4. **Optional Bias-Eliminating Disjoint Gradient (`disjoint_grad = true`, default `false`, `kspring.py:678-715`)**:
   Eliminates the self-coupling bias $\mathbb{E}[(\bar{O}_r^T \bar{O}_r)^{-1} g_{\text{sub}}]$ when $r_{\text{tot}} < B_{\text{tot}}$ with **ZERO extra network passes**:
   - Reconstruct $g_{\text{sub}}$ directly from already-computed $O_r$ and slice `aux.local_energy[sub_idx]` (clipped using full-batch center & TV so the estimator matches `g_all`!).
   - Exact complement gradient on the $B_{\text{tot}} - r_{\text{tot}}$ non-subsampled walkers:
     $$g_{\text{raw}} = \frac{B_{\text{tot}} g_{\text{all}} - g_{\text{sub}}}{B_{\text{tot}} - r_{\text{tot}}}.$$
   - If complex output, rescale $g_{\text{eff}} = \frac{1}{2} g_{\text{raw}}$ (else $g_{\text{eff}} = g_{\text{raw}}$).
5. **Woodbury Solve + Optional Rank-1/2 Gauge Lock**:
   - Compute $Z_r = K_t^{-1} \bar{O}_r^T$, $G_K = \bar{O}_r Z_r$, factor $A_K = G_K + c_t I_{m_{\text{tot}}}$ via `factor_spd_system` (Cholesky + Schur guard + `eigh` fallback).
   - Compute $p_{\text{kfac}} = K_t^{-1} g_{\text{eff}}$, $y_1 = A_K^{-1} (\bar{O}_r p_{\text{kfac}})$, $d_{1,c} = \frac{1}{1 - \alpha_t}(p_{\text{kfac}} - Z_r^T y_1)$.
   - If $\gamma = \text{mean\_score\_weight} > 0$: apply SMW gauge lock on $F_{\text{eff},0} + \gamma M_r M_r^T$ (`_build_kspring_gauge_cache`, solving $q_M = F_{\text{eff},0}^{-1} M_r$ via the same Woodbury factor $A_K$ and forming $(I_{d_g}/\gamma + M_r^T q_M)^{-1}$).
6. **Heavy-Ball Momentum & Dual-Metric Trust Region**:
   - Velocity update: $v_t = \mu v_{t-1} + d_1$ (`momentum = 0.9` default).
   - Exact $F_{\text{eff}}$-norm quadratic form (`trust_region_metric == 'feff'`, default):
     Note that $(1 - \alpha_t) v_t^T K_t v_t$ requires one forward KFAC multiply $K_t v_t$ (`power = +1`), plus $\alpha_t \|\bar{O}_r v_t\|_2^2 [+ \gamma \|M_r^T v_t\|_2^2]$:
     $$\|v_t\|_{F_{\text{eff}}}^2 = (1 - \alpha_t) \langle v_t, K_t v_t \rangle + \alpha_t \|\bar{O}_r v_t\|_2^2 + \gamma \|M_r^T v_t\|_2^2.$$
     *(Other supported metrics: `'fubini_study'` $= \|\bar{O}_r v_t\|_2^2$, `'euclidean'` $= \|v_t\|_2^2$, `'none'`.)*
   - $s_{\text{trust}} = \min\!\big(1.0,\; \sqrt{\text{norm\_constraint} / \max(\eta_{\text{eff}}^2 \|v_t\|_{\mathcal{M}}^2,\; 10^{-30})}\big)$, $\Delta_1 = -(\eta_{\text{eff}} s_{\text{trust}}) v_t$, $v_{\text{stored}} = s_{\text{trust}} v_t$ if `constrain_momentum` else $v_t$.
7. **Zero-Extra-Cholesky RNC $K = 2$ Geodesic Acceleration (`rnc_order == 2`, $t \ge \text{rnc\_warmup\_steps}$)**:
   - Evaluate 2nd directional derivative $f_2 = D^2\ln\Psi(x_{\text{sub}})[\Delta_1, \Delta_1]$ on the **$r$-walker subsample only**!
   - Center $\bar{F}_2 = \frac{1}{\sqrt{r_{\text{tot}}}}(f_2 - \bar{f}_2)$ and apply the exact identity $F_{\text{eff},0}^{-1}(\alpha_t \bar{O}_r^T \bar{F}_2) = Z_r^T (G_K + c_t I)^{-1} \bar{F}_2$:
     $$c_2 = A_K^{-1} \bar{F}_2, \qquad \Delta_{2,c}^{\text{raw}} = -Z_r^T c_2$$
     (**reusing $A_K$ and $Z_r$ with ZERO extra KFAC solves and ZERO extra Cholesky factorizations!** Apply gauge lock if $\gamma > 0$).
   - **Cancellation-Free $O(r^2)$ Norm Formula** (`kspring.py:988-1009`):
     For $\Delta_{2,c}^{\text{raw}} = -Z_r^T c_2$, expanding $(Z_r^T c_2)^T \big((1-\alpha_t)K_t + \alpha_t \bar{O}_r^T\bar{O}_r\big)(Z_r^T c_2)$ yields:
     $$\|\Delta_{2,c}^{\text{raw}}\|_{F_{\text{eff},0}}^2 = \alpha_t \Big(\|G_K c_2\|_2^2 + c_t \max(c_2^T G_K c_2,\; 0)\Big)$$
     which costs $O(m_{\text{tot}}^2)$ and **zero** $O(P)$ KFAC forward multiplies!
   - Clamp $\frac{1}{2}\|\Delta_2\|_{F_{\text{eff}}} \le \text{rnc\_max\_accel\_ratio} \cdot \|\Delta_1\|_{F_{\text{eff}}}$ (`0.5`), run forward-only `curve_search_backtrack` on $x_{\text{sub}}$, and apply optional decoupled/nullspace weight decay outside $v_{\text{stored}}$.

---

## 7. Whitened Predictive-Residual EK-SPRING (`ekspring.py`)
Source: `ferminet/optimizers/ekspring.py:1-2276` (`EkSpringOptimizer` & `ProximalEkSpringOptimizer` subclass).

EK-SPRING combines **Eigenvalue-Corrected KFAC (EKFAC)** with **SPRING's predictive-residual Kaczmarz momentum** in the whitened Kronecker eigenbasis while rigorously eliminating four subtle geometric/stochastic failure modes (**Traps A, B, C** and **Challenge 2**):

### 7.1 Trap A: Lazy Kronecker Eigenbasis $P_k$ + Unbiased EKFAC Diagonal Second Moment $\Lambda_k$
1. **Covariance & Eigenbasis Cadence**:
   - Update KFAC Kronecker factor EMAs $(A, G)$ every `cov_update_every = 5` steps on the full $B$-walker batch.
   - Refresh orthonormal Kronecker eigenvectors $A = Q_A \mathrm{diag}(s_A) Q_A^T$, $G = Q_G \mathrm{diag}(s_G) Q_G^T$ every `eig_update_every = 25` steps (implicitly defining global orthogonal basis $P_k = \mathrm{diag}_\ell(Q_{A,\ell} \otimes Q_{G,\ell}) \in O(P)$; diagonal blocks have $P_{k,\text{diag}} = I$).
2. **Subsample Selection (`subsample_mode`, default `'jittered_stratified'`)**:
   - `'jittered_stratified'`: Partition $[0, B_{\text{dev}})$ into $r_{\text{dev}}$ equal strata $[s_j, e_j)$ ($s_j = \lfloor j B_{\text{dev}} / r_{\text{dev}} \rfloor$) and draw 1 uniform random walker per stratum using `jax.random.fold_in(base_key, step)` — eliminating periodic correlation aliasing while covering the full batch uniformly!
   - `'contiguous'`: Rotating window `(step * r_dev) % B_dev`.
3. **Exact Eigenbasis Variance Tracking (`ekfac_ema_decay` $= \beta_{\text{ek}} = 0.95$)**:
   - Compute centered subsample Jacobian $\bar{O}_r \in \mathbb{R}^{m_{\text{tot}} \times P}$ ($\bar{O}_{r,i} = \frac{1}{\sqrt{r_{\text{tot}}}}(O_{r,i} - \bar{O}_{\text{mean}})$).
   - Project all $m_{\text{tot}}$ rows into the Kronecker eigenbasis via batched $Q_A^T (\cdot) Q_G$:
     $$U_{\text{proj}} = \bar{O}_r P_k \in \mathbb{R}^{m_{\text{tot}} \times P}.$$
   - Because $\bar{O}_r$ already carries $1/\sqrt{r_{\text{tot}}}$, the unbiased empirical eigenvalue estimate is simply the column sum of squares (multi-device averaged via `pmean` over $G$ devices after multiplying by $1$ — specifically `sum_i U_proj[i]^2` summed across global rows and divided by `G` since $\bar{O}_r$ has $1/\sqrt{r_{\text{tot}}}$ per row):
     $$s_{\text{batch}, j} = \sum_{i=1}^{m_{\text{tot}}} U_{\text{proj}, ij}^2, \qquad \Lambda_{\text{ema}, t+1} = \beta_{\text{ek}} \Lambda_{\text{ema}, t} + (1 - \beta_{\text{ek}}) s_{\text{batch}}, \qquad \hat{\Lambda}_t = \frac{\Lambda_{\text{ema}, t+1}}{\max(1 - \beta_{\text{ek}}^{t+1},\; 10^{-12})}.$$
   - Damped diagonal metric in eigenbasis:
     $$m_{\text{diag}} = \max(\hat{\Lambda}_t + \lambda_t + \lambda_{\text{L2}},\; 10^{-12}) \in \mathbb{R}_{>0}^P.$$
     This provides **exact closed-form $M_k^{+1/2}$ and $M_k^{-1/2}$** via $P_k \mathrm{diag}(m_{\text{diag}}^{\pm 1/2}) P_k^T$ with **ZERO $\pi$-adjusted Kronecker product approximation error**!

### 7.2 Trap B: Basis-Invariant Primal Momentum Storage & Whitened Kaczmarz Solve
Storing momentum in eigenbasis coordinates $u_{k-1}$ would corrupt momentum every `eig_update_every` steps because symmetric eigensolvers (`dsyevd`/`eigh`) have arbitrary $\pm 1$ eigenvector sign flips and degenerate-subspace rotations ($Q_{\text{new}} = Q_{\text{old}} S$).
- **Exact Solution**: Always store velocity $v_{k-1} \in \mathbb{R}^P$ in **primal parameter coordinates**! At step $t$, project $v_{k-1}$ into the current whitened coordinates using $P_k^T$ and lift back with the **same** $P_k$. Because $(Q S) D (Q S)^T = Q D Q^T$ for any diagonal sign matrix $S = \mathrm{diag}(\pm 1)$, the round-trip is **100% invariant to eigenvector sign flips**!

#### Exact Whitened Predictive-Residual Kaczmarz Equations (`ekspring.py:1430-1545`)
1. Whitened subsample rows & $m_{\text{tot}} \times m_{\text{tot}}$ Gram matrix:
   $$A_r = U_{\text{proj}} \, \mathrm{diag}(m_{\text{diag}}^{-1/2}) \in \mathbb{R}^{m_{\text{tot}} \times P}, \qquad G_w = A_r A_r^T \in \mathbb{R}^{m_{\text{tot}} \times m_{\text{tot}}}.$$
2. Whitened full-batch gradient & carried velocity:
   $$\tilde{g} = m_{\text{diag}}^{-1/2} \odot (P_k^T g_{\text{eff}}), \qquad u_{\text{prev}} = \begin{cases} 0, & t == 0, \\ m_{\text{diag}}^{+1/2} \odot (P_k^T v_{k-1}), & t > 0. \end{cases}$$
3. **Gain Calibration (`momentum_gain_mode`)**: With ridge $\rho_t = \frac{1 - \alpha_t}{\alpha_t}$ and Kaczmarz decay $\mu_t$:
   $$c_{\text{gain}} \equiv 1 - \mu_{\text{gain}} = \begin{cases} 1.0 + \rho_t (1.0 - \mu_t), & \text{mode} = \text{'calibrated'} \quad (\text{DEFAULT: unit stationary gain } M_k^{-1}g \text{ on } \ker(A_r)!), \\ 1.0 - \mu_t, & \text{mode} = \text{'ema'}, \end{cases}$$
   $$s_g = \frac{c_{\text{gain}}}{\rho_t}.$$
4. **Core $m_{\text{tot}} \times m_{\text{tot}}$ Solve**:
   $$\text{rhs}_1 = s_g (A_r \tilde{g}) + \mu_t (A_r u_{\text{prev}}) \in \mathbb{R}^{m_{\text{tot}}}, \qquad w_1 = \big(G_w + \rho_t I_{m_{\text{tot}}}\big)^{-1} \text{rhs}_1,$$
   $$u_k = \mu_t u_{\text{prev}} + s_g \tilde{g} - A_r^T w_1, \qquad v_{k,\text{raw}} = P_k \big(m_{\text{diag}}^{-1/2} \odot u_k\big) \in \mathbb{R}^P.$$
   *(Optional rank-1/2 SMW gauge lock applied if `mean_score_weight > 0`.)*

### 7.3 Trap C: Decoupled Trust-Region Clipping & Anti-Windup Momentum Write-Back
1. **Cosine-Annealed Budget** $nc_t$ (`norm_constraint = 3e-3` $\to$ `nc_min = 1e-3` over `nc_anneal_steps = 10000`).
2. **Exact $O(P + m_{\text{tot}})$ Metric Norm** (`trust_region_mode`, default `'hybrid_kl'`):
   Note $A_r u_k = \rho_t w_1$ (from $(G_w + \rho_t I)w_1 = A_r(\mu_t u_{\text{prev}} + s_g \tilde{g}) \implies A_r u_k = \text{rhs}_1 - G_w w_1 = \rho_t w_1$)!
   $$q_{\text{metric}} = \begin{cases} (1 - \alpha_t)\|u_k\|_2^2 + \alpha_t \|A_r u_k\|_2^2, & \text{'hybrid\_kl'} \quad (= v_{k,\text{raw}}^T F_{\text{eff}} v_{k,\text{raw}}\text{ identically!}), \\ \|A_r u_k\|_2^2, & \text{'subspace\_kl'}, \\ \|u_k\|_2^2, & \text{'ekfac\_kl'}, \\ 0, & \text{'none'}. \end{cases}$$
3. **Decoupled Step vs Buffer Scaling** (`anti_windup_factor` $= \gamma_{\text{aw}} = 2.5$):
   $$s_k = \min\!\left(1.0,\; \frac{\sqrt{nc_t}}{\max(\eta_t \sqrt{q_{\text{metric}}},\; 10^{-30})}\right), \qquad \Delta_1 = -(\eta_t s_k)\, v_{k,\text{raw}},$$
   $$s_{\text{buf}} = \begin{cases} \min(1.0,\; \gamma_{\text{aw}} s_k), & \text{constrain\_momentum} = \text{true}, \\ 1.0, & \text{constrain\_momentum} = \text{false}, \end{cases} \qquad v_k = s_{\text{buf}}\, v_{k,\text{raw}}.$$
   *(Why $\gamma_{\text{aw}} = 2.5 > 1$: naive `s_buf = s_k` starves Kaczmarz velocity when $s_k \ll 1$ early in optimization, whereas `s_buf = 1` causes runaway windup; $\min(1, 2.5 s_k)$ preserves a healthy velocity reservoir bounded within $2.5\times$ of the step clip!)*

### 7.4 Challenge 2: Zero-Bias Cross-Step Polarized Geodesic Acceleration (`use_geodesic = true`)
Standard single-step RNC evaluates $D^2\ln\Psi[\Delta_1, \Delta_1]$. When $\Delta_1$ contains zero-mean Monte Carlo gradient noise $\xi_k$, the quadratic form $\mathbb{E}[\Gamma(\Delta_1, \Delta_1)] = \Gamma(\bar{\Delta}_1, \bar{\Delta}_1) + \mathbb{E}[\Gamma(\xi_k, \xi_k)]$ acquires a **non-zero deterministic noise bias** $\propto \mathrm{tr}(\Gamma \Sigma_\xi) \ne 0$!
EK-SPRING eliminates this bias by evaluating the **cross-step bilinear second directional derivative** pairing the **previous step's stored velocity** $v_{k-1}$ (conditioned on batch $\mathcal{B}_{k-1}$) with the **current step** $\Delta_1$ (on independent batch $\mathcal{B}_k$), since $\mathbb{E}[\Gamma(\xi_{k-1}, \xi_k)] = 0$:

1. Active when `use_geodesic == true` and $t \ge \max(\text{geodesic\_warmup\_steps}, 1)$ (requires $v_{k-1} \ne 0$, default warmup `100`):
   - Compute $\|v_{k-1}\|_{F_{\text{eff}}} = \sqrt{(1-\alpha_t)\|u_{\text{prev}}\|_2^2 + \alpha_t \|A_r u_{\text{prev}}\|_2^2}$ and current step norm $\|\Delta_1\|_{F_{\text{eff}}} = \eta_t s_k \sqrt{q_{\text{metric}}}$.
   - Form scale-matched prior tangent $\bar{v}_{k-1} = -\dfrac{\|\Delta_1\|_{F_{\text{eff}}}}{\max(\|v_{k-1}\|_{F_{\text{eff}}},\; 10^{-30})} v_{k-1}$.
2. **Polarized Bilinear Directional Derivative** on the $r$-walker subsample (1 forward-over-forward JVP):
   $$f_{2,i} = \left.\frac{\partial^2}{\partial s_1 \partial s_2} \ln\Psi(x_{\text{sub},i};\; \theta + s_1 \bar{v}_{k-1} + s_2 \Delta_1)\right|_{s_1=s_2=0} = D^2\ln\Psi_i[\bar{v}_{k-1}, \Delta_1].$$
3. **Zero-Extra-Factorization Solve**: Center $\bar{F}_2 = \frac{1}{\sqrt{r_{\text{tot}}}}(f_2 - \bar{f}_2)$, solve $c_2 = (G_w + \rho_t I)^{-1} \bar{F}_2$ reusing `spd_factor` of $G_w + \rho_t I$, set $u_2 = -A_r^T c_2$, $v_2^{\text{raw}} = P_k(m_{\text{diag}}^{-1/2} \odot u_2)$.
4. **Norm Ratio Cap & Lightweight $r$-Walker ESS/Defect Guard**:
   - $\|v_2^{\text{raw}}\|_{F_{\text{eff}}}^2 = (1 - \alpha_t)\|u_2\|_2^2 + \alpha_t \|G_w c_2\|_2^2$; clamp $\frac{1}{2}\Delta_2$ so $\frac{1}{2}\|\Delta_2\|_{F_{\text{eff}}} \le \text{geodesic\_max\_ratio} \cdot \|\Delta_1\|_{F_{\text{eff}}}$ (`0.5`).
   - Evaluate forward $\ln\Psi(x_{\text{sub}}; \theta + \Delta_1 + \frac{1}{2}\Delta_2)$ once (or backtrack up to `rnc_max_backtracks`): if subsample $\mathrm{ESS} \ge 0.85$ and defect $\le 0.5$, accept $\Delta\theta = \Delta_1 + \frac{1}{2}\Delta_2$; else drop $\frac{1}{2}\Delta_2$ (or backtrack $\alpha$).
5. **`ProximalEkSpringOptimizer` (`proximal_ekspring`)**: Thin subclass of `EkSpringOptimizer` registered under `cfg.optim.optimizer == 'proximal_ekspring'` with identical state (`EkSpringState`) and proximal trust-region defaults.

---

## 8. Complete Training Workflow, Checkpointing, Logging & Evaluation (`train.py`, `main.py`, `checkpoint.py`, `utils/*`)

### 8.1 Entry Point & Configuration Resolution (`main.py:1-44`, `base_config.py:640-659`)
1. `main.py` parses `--config` (`ml_collections.ConfigDict` Python module + CLI overrides `--config.optim.optimizer=spring`, etc.) and `--use_x64` (default `True` $\implies$ enables double precision `float64` / `complex128` globally before runtime initialization).
2. Calls `cfg = base_config.resolve(cfg)`: if `cfg.system.set_molecule` is callable, invokes `cfg = cfg.system.set_molecule(cfg)` and clears `cfg.system.set_molecule = None`.
3. Dispatches `train.train(cfg)`.

### 8.2 System Setup, ECP / GenECP / Pseudo-Hamiltonian & RNG Seeding (`train.py:678-895`)
1. **Device / MPI Topology**:
   - Check `cfg.batch_size % (num_hosts * local_devices) == 0`.
   - `batch_size_per_device = cfg.batch_size // total_devices`.
   - Effective state count `num_states = max(cfg.system.states, 1)`. Total walker-state batch on each device: `device_batch_size = batch_size_per_device * num_states`.
   - Coordinate dimensionality `ndim = cfg.system.ndim` (default `3`).
2. **PySCF `Mole` & Core-Electron Stripping (`train.py:725-835`)**:
   - If `cfg.system.pyscf_mol` is provided: extract `cfg.system.molecule` (`system.Atom(symbol, coords_bohr)`), `nelectrons = mol.nelec`, `charge = mol.charge`, `spin = mol.spin`, `ecp = mol.ecp`.
   - **Core-electron stripping for electron initialization (`core_electrons` map `{symbol: n_core}`)**:
     - If `bool(cfg.system.ecp)`: build temporary PySCF `Mole` with `mol.ecp = cfg.system.ecp`, `mol.build()`, read `mol.atom_nelec_core(ia)` per atom.
     - Else if `cfg.system.get('gen_ecp')` (`enabled=True` or path/dict set): load GenECP parameter table (`gen_ecp.load_gen_ecp`) and map `Z_core = Z - Z_eff` per species.
     - Else if `cfg.system.get('pseudo_hamiltonian')` (`enabled=True`): load Pseudo-Hamiltonian core counts (`pseudo_hamiltonian.get_core_electrons`).
3. **Deterministic vs Time-Based PRNG Seed (`train.py:712-720`)**:
   - `seed = 23` if `cfg.debug.deterministic` else `int(1e6 * time.time())`, broadcast from rank 0 (`multihost_utils.broadcast_one_to_all`) so all hosts derive synchronized RNG streams (`jax.random.PRNGKey(seed)`).

### 8.3 Exact Electron Position Seeding (`init_electrons`, `train.py:85-239`)
Signature: `init_electrons(key, molecule, electrons, batch_size, init_width, core_electrons={}, max_iter=10_000)` $\to \text{positions} \in \mathbb{R}^{B \times (3 N_e)}$.

1. **Special uniform-background case**: If $\sum_{\text{atom}} (Z_{\text{atom}} - Z_{\text{core}}(\text{atom})) \ne N_\alpha + N_\beta$ (e.g., homogeneous electron gas / charged ion without matching neutral valence sum — wait: note how neutral/ionic check works!):
   - Specifically, compute `total_electrons = sum(atom.charge - core_electrons[atom.symbol])`. If `total_electrons != sum(electrons)`:
     - If `len(molecule) == 1`: assign all `electrons = [n_alpha, n_beta]` to that single atom (`atomic_spin_configs = [electrons]`).
     - Else: log warning and return `normal(key, shape=(batch_size, 3 * sum(electrons))) * init_width` centered at the origin!
2. **Multi-atom neutral valence spin assignment**:
   - Initialize each atom $A$ with its ground-state Hund's-rule valence configuration $(n_{\alpha, A}^{(0)}, n_{\beta, A}^{(0)}) = (n_{\alpha,\text{elem}}(A) - Z_{\text{core}}(A)/2,\; n_{\beta,\text{elem}}(A) - Z_{\text{core}}(A)/2)$ (requires even $Z_{\text{core}}(A)$).
   - If $\sum_A n_{\alpha,A} == N_\alpha \land \sum_A n_{\beta,A} == N_\beta$, accept immediately.
   - Otherwise, run random spin-flip search up to `max_iter = 10_000` iterations:
     - Pick random atom index $a \sim \mathrm{Uniform}\{0, \dots, N_{\text{atom}}-1\}$ (`np.random.randint`, seeded before loop if `deterministic`). Swap $(n_{\alpha,a}, n_{\beta,a}) \leftarrow (n_{\beta,a}, n_{\alpha,a})$.
     - Let $(S_\alpha, S_\beta) = (\sum_A n_{\alpha,A}, \sum_A n_{\beta,A})$. If $(S_\alpha, S_\beta) == (N_\alpha, N_\beta)$, break! If $(S_\alpha, S_\beta) == (N_\beta, N_\alpha)$ (globally reversed), flip every atom $(n_{\alpha,A}, n_{\beta,A}) \leftarrow (n_{\beta,A}, n_{\alpha,A})$ and break!
   - If `iter > max_iter`: log warning and fallback to origin Gaussian `normal * init_width`.
3. **Concatenate α then β Electron Centers + Isotropic Gaussian Jitter**:
   - Concatenate atom coordinates $\mathbf{R}_A$ repeated $n_{\alpha, A}$ times across $A=0,\dots,N_{\text{atom}}-1$ (forming all $N_\alpha$ spin-up centers), followed by $\mathbf{R}_A$ repeated $n_{\beta, A}$ times across $A=0,\dots,N_{\text{atom}}-1$ (forming all $N_\beta$ spin-down centers), giving $\mathbf{R}_0 \in \mathbb{R}^{N_e \times 3}$.
   - Draw $\boldsymbol{\eta} \sim \mathcal{N}(0, I_{B \times N_e \times 3})$ and return $\mathrm{reshape}(\mathbf{R}_0 + \text{init\_width} \cdot \boldsymbol{\eta},\; [B, 3 N_e])$.
4. **Spin Array & Periodic Cell Wrapping (`train.py:1010-1045`)**:
   - `_assign_spin_configuration(nalpha, nbeta, batch_size)`: vector $[+1, \dots, +1 \text{ ($N_\alpha$ times)}, -1, \dots, -1 \text{ ($N_\beta$ times)}] \in \mathbb{Z}^{B \times N_e}$.
   - For excited states (`num_states > 1`), tile `batch_size -> batch_size * num_states`, re-reshaping at network boundary to `[local_devices, batch_per_device, num_states * 3 * N_e]`!
   - If `cfg.system.pbc_lattice is not None`: apply `mcmc.map_to_simulation_cell(pos, lattice, rec)` so all initial walkers lie inside the simulation cell.

### 8.4 Network Construction, Symmetry Projection & Excited-State Wrappers (`train.py:896-995`)
1. Construct `network` via `networks.make_fermi_net(...)` (`network_type == 'ferminet'`) or `psiformer.make_fermi_net(...)` (`network_type == 'psiformer'`), passing `states = cfg.system.states`, `complex_output = cfg.network.complex`, `Determinant = cfg.network.determinants`, `full_det = cfg.network.full_det`, `jastrow = cfg.network.jastrow`, envelope, feature layer (standard molecule vs PBC `make_pbc_feature_layer`), etc.
2. **Optional Point-Group / Spin-Parity Wavefunction Projection (`cfg.network.symmetry_projection`)**:
   If `symmetry_projection.enabled`: wrap `network = symmetry.wrap_network_from_config(network, molecule, electrons, cfg.network.symmetry_projection)` (linearly combines $\Psi(g \cdot x)$ across group operations $g \in G$ weighted by target irrep characters $\chi_\Gamma(g)$ in log-sum-exp form).
3. **Scalar vs Multi-State Ansätze**:
   - Ground state (`cfg.system.states == 0`):
     - `signed_network(params, pos, spins, atoms, charges) -> (sign_or_phase, log|Psi|)`
     - `logabs_network = lambda *args: signed_network(*args)[1]`
     - `log_network = lambda *args: signed_network(*args)[1] + 1j * signed_network(*args)[0]` (when `complex_output = True`).
     - `batch_network = jax.vmap(logabs_network, in_axes=(None, 0, 0, 0, 0))` (for MCMC $|\Psi|^2$).
   - Excited states (`cfg.system.states == K > 0`):
     - If `cfg.optim.objective == 'vmc_overlap'` (penalty method): `signed_network` outputs $K$ state values per walker; `batch_network` uses `networks.make_state_trace(signed_network, K)`.
     - Else (determinant-of-states ensemble method, Pfau et al. 2024): `total_ansatz = networks.make_total_ansatz(signed_network, K, complex_output)` constructs the $K \times K$ meta-Slater determinant $\det[\Psi_s(\mathbf{x}^{(s')})]_{s,s'=1}^K$ over $K$ copies of the $N_e$-electron system!

### 8.5 Checkpointing System (`checkpoint.py:1-206`, `train.py:996-1095, 1930-1955`)
1. **Save Path Creation (`create_save_path`)**:
   If `save_path` empty, generate `ferminet_YYYY_MM_DD_HH:MM:SS` and `mkdir -p`.
2. **Checkpoint Filename Pattern & Discovery (`find_last_checkpoint`)**:
   - Regex `qmcjax_ckpt_([0-9]+)\.npz$`, formatted as `qmcjax_ckpt_%06d.npz` (6 zero-padded digits, e.g. `qmcjax_ckpt_001000.npz`; naturally extends beyond 6 digits when $t \ge 10^6$).
   - Sort matching files in descending lexical/numerical order and return the highest valid (non-corrupt) `.npz` archive.
   - **Priority Order**: Check `save_path` FIRST (for preempted job continuation); if none found in `save_path`, check `restore_path`.
3. **Checkpoint Payload & Restore Logic (`checkpoint.restore`, `train.py:1050-1095`)**:
   - Archive keys:
     - `t`: scalar `int` iteration index of the saved step. Upon restore, **`t_init = int(ckpt['t']) + 1`**!
       *(Special Shared-Pretrain Convention: saving a pretrained checkpoint with `t = -1` causes `restore` to return `t_init = 0`, skipping HF pretraining if `params` are already loaded—wait: in `train.py:1110`, pretraining runs iff `t_init == 0 and pretrain.method == 'hf' and pretrain.iterations > 0`, so to skip pretraining when restoring pretrained weights, users set `pretrain.iterations = 0` or save `t = 0`!)*
     - `data`: `FermiNetData` (`positions`, `spins`, `atoms`, `charges`; take slice `[0]` across replica axis when saving, broadcast/shard across devices on restore; if saved total walker count mismatches `cfg.batch_size`, truncate or tile walkers as supported by `restore(..., batch_size)`).
     - `params`: nested parameter dictionary (unreplicated `[0]` slice saved; replicated to all devices on restore).
     - `opt_state`: serialized PyTree (`opt_state` compatibility check `_is_compatible_pytree(opt_state_ckpt, fresh_opt_state)` compares exact PyTree structure, leaf shapes, and dtypes! If switching optimizers—e.g., KFAC warmstart $\to$ SPRING polish—incompatible `opt_state_ckpt` logs a warning and cleanly initializes a fresh `SpringState` while keeping `params`, `data`, and `mcmc_width`!).
     - `mcmc_width`: scalar/device array (`0.02` default if absent).
     - Optional `sampler_state` (`SamplerState` fields if `mcmc.kernel != 'legacy'`) and `density_state` (if `observables.density` enabled).
4. **Periodic Time-Based Saving (`train.py:1930-1955`)**:
   On host 0 (`jax.process_index() == 0`), save checkpoint whenever:
   - `(time.time() - time_of_last_ckpt > cfg.log.save_frequency * 60)` (`save_frequency` in **minutes**, default `10.0`), OR
   - `t >= cfg.optim.iterations - 1` (final iteration always saved!).
   Writes atomically via temporary file / `zipfile` (`np.savez` into `qmcjax_ckpt_{t:06d}.npz`).

### 8.6 Hartree-Fock Pretraining, Sampler Wiring, Burn-In & Inference Mode (`train.py:1100-1340`)
1. **HF Pretraining (`t_init == 0` and `cfg.pretrain.method == 'hf'` and `cfg.pretrain.iterations > 0`)**:
   - Runs PySCF RHF/UHF (+ CISD if `states > 0`, + `gen_ecp` upgrade if configured).
   - Executes `pretrain.pretrain_hartree_fock(...)` for `cfg.pretrain.iterations` steps (default `1000`) using `Adam(lr=3e-4)` MSE matching against HF orbitals, sampling walkers from `(1 - scf_fraction) * |Psi_net|^2 + scf_fraction * |Phi_HF|^2` with width `0.02`.
2. **Standalone Excited-State Anchor Mode Dispatch (`train.py:1170-1215`)**:
   Before entering the standard VMC loop, `train.py` checks two standalone excited-state drivers:
   - **If `cfg.optim.get('basis_anchor')` has `enabled == True`**: delegates directly to `basis_anchored_vmc.run_basis_anchored_vmc(cfg, ...)` and returns!
     - Pretrains excited state $k$ against CISD/CASCI target $\Phi_k$ orthogonalized against lower anchors $\{\Phi_0, \dots, \Phi_{k-1}\}$, then minimizes $E(\theta) + \sum_{j<k} w_j F_j(\theta)$ using two-chain or guiding-wavefunction $\sqrt{|\Psi|^2 + w|\Phi|^2}$ overlap estimators and P95-capped median-TV clipping.
   - **If `cfg.optim.get('maxmin_anchor')` has `enabled == True`**: delegates directly to `maxmin_anchor.run_maxmin_anchored_vmc(cfg, ...)` and returns!
     - Solves the minimax saddle-point problem $\min_\theta \max_{U \in \mathrm{St}(P, k)} \mathcal{L}(\theta, U)$ over a fixed $P$-dimensional reference subspace ($P \ge k$), alternating $\theta$ descent steps with **Stiefel manifold $U \in \mathrm{St}(P, k)$ Wen-Yin Cayley / polar retraction ascent** on fixed anchor samples (zero anchor re-sampling!).
3. **Sampler Validation & Construction (`train.py:525-675, 1216-1305`)**:
   - **`mcmc.kernel == 'legacy'`**: Validates `smc.enabled == False`, builds `mcmc.make_mcmc_step` (`blocks`, `steps`, `atoms` if `nuclear_scale` / harmonic distance enabled).
   - **`mcmc.kernel in ('rwmh', 'multiscale_rwmh', 'unr_mala', 'single_electron', 'hybrid')`**:
     - Validates `mcmc.blocks == 1` (`blocks > 1` only valid for legacy).
     - If `'single_electron'` or `'hybrid'` with `single_electron_steps > 0`: builds incremental determinant-update `single_electron_ratio_fn` when `states == 0` and `symmetry_projection` is disabled (raises `NotImplementedError` if incremental ratio unavailable without fallback).
     - Builds `qmc_samplers.make_sampler_step(...)` with nuclear-adaptive local step scales (`scale_mode`, `core_scale`), optional UNR-MALA / Barker score drift (`grad_x log|Psi|`), and optional SMC (`smc.enabled`, `ess_threshold`, `resampling`, `log_weight_clip`, `adaptive_steps`).
     - Initializes 9-field `SamplerState` (`log_step_size`, `h_bar` dual-averaging statistic, `step_count`, `prev_log_psi`, `log_weights`, `ess`, `pmove`, `msjd`, `prev_positions`).
4. **Inference Mode Overrides (`cfg.optim.optimizer == 'none'`, `train.py:1245-1340`)**:
   - Forces `adapt_mode = 'none'` (constant step width) and `smc_enabled = False` (strict zero-bias MCMC equilibrium!).
   - If restoring from an optimization checkpoint (`opt_state_ckpt is not None`): resets `t_init = 0` so evaluation runs a full `cfg.optim.iterations` measurement sweep, and if `cfg.system.states > 0`, computes `state_scale = -mean(log_psi_vals)` and injects `params['state_scale'] = state_scale` to prevent meta-determinant overflow/underflow during inference!
5. **Burn-In (`t_init == 0` and `cfg.mcmc.burn_in > 0`, `train.py:1306-1335`)**:
   - Runs `cfg.mcmc.burn_in` pure MCMC/sampler sweeps with **`smc_enabled = False`** and fixed `params`, then initializes `sampler_state.prev_log_psi` on the post-burn-in walker positions so step $t=0$ SMC importance weights start cleanly at $\Delta\ln|\Psi| = 0$!

### 8.7 Effective Hamiltonian Penalties & Loss Dispatch (`train.py:1342-1397`)
1. **Base Local Energy**: `local_energy_fn = hamiltonian.local_energy(...)` (all-electron Coulomb, PBC Ewald, PySCF ECP, GenECP, or Pseudo-Hamiltonian).
2. **Spin Contamination Penalty (`cfg.optim.spin_energy > 0`)**:
   Wraps $E_L^{\text{eff}}(x) = E_L(x) + \lambda_{S^2}\, E_{L, S^2}(x)$ (`loss.make_s2_local_energy_wrapper`), penalizing deviation from target spin multiplicity.
3. **Soft Symmetry Penalty (`cfg.optim.symmetry.enabled` and `cfg.optim.symmetry.weight > 0`)**:
   Wraps $E_L^{\text{eff}}(x) \leftarrow E_L^{\text{eff}}(x) + w_{\text{symm}}\, \mathcal{P}_{\text{symm}}(x)$ where $\mathcal{P}_{\text{symm}}(x) = 1 - \hat{\Pi}_\Gamma \Psi(x) / \Psi(x)$ measures subspace leakage outside target irrep $\Gamma$.
4. **Objective Dispatch (`cfg.optim.objective`)**:
   - `'vmc'` (default): `loss.make_loss(log_network or logabs_network, local_energy_fn, clip_local_energy, clip_from_median, center_at_clipped_energy, complex_output, max_vmap_batch_size)`.
   - `'wqmc'`: `loss.make_wqmc_loss(...)` (Wasserstein QMC score-matching gradient $\tanh(\nabla_{\mathbf{R}} E_L)$ with `median + 5 * MAD` outlier mask; incompatible with `spring`/`kspring`/`ekspring`).
   - `'vmc_overlap'`: `loss.make_energy_overlap_loss(...)` (weighted trace $\sum_s w_s E_s + \lambda_{\text{ov}} \sum_{i<j} |S_{ij}|^2$).

### 8.8 Main Training Loop, `exponentialy_weighted_stats`, Observables & `train_stats.csv` (`train.py:1600-1960`, `utils/*`)

#### Step Loop (`for t in range(t_init, cfg.optim.iterations):`)
1. **Execute Training Step**:
   `(data, params, opt_state, loss, aux_data, pmove)` (or `sampler_state` instead of `mcmc_width`).
2. **Legacy MCMC Width Adaptation** (when `mcmc.kernel == 'legacy'` and `t > 0` and `t % cfg.mcmc.adapt_frequency == 0` and `optimizer != 'none'`):
   `mcmc_width, pmoves = mcmc.update_mcmc_width(t, mcmc_width, adapt_frequency, pmove, pmoves, pmoves_max=0.55, pmoves_min=0.5)`:
   - If $\overline{\text{pmove}} > 0.55$: `mcmc_width *= 1.1`.
   - If $\overline{\text{pmove}} < 0.50$: `mcmc_width /= 1.1`.
3. **NaN Detection & Checkpoint Rollback (`cfg.debug.check_nan`, `train.py:1765-1805`)**:
   - Check `jnp.isnan(loss)`. If NaN:
     - If `cfg.optim.reset_if_nan` and `num_resets < 100`: increment `num_resets`, restore `(t, data, params, opt_state, mcmc_width)` from latest saved checkpoint in `save_path`, and continue!
     - Otherwise: raise `RuntimeError('NaN detected in loss')` and abort cleanly.
4. **Tony Finch Exponentially Weighted Mean & Variance (`utils/statistics.py:34-61`)**:
   Maintains smoothed energy telemetry (`ewmean`, `ewvar`) with decay $\alpha = 0.1$:
   - At first step (`t == t_init`): $\mu_0 = x_0$, $s_0 = 0$.
   - Recurrence (`statistics.exponentialy_weighted_stats`):
     $$\delta = x_t - \mu_{t-1}, \qquad \mu_t = \mu_{t-1} + \alpha \delta, \qquad s_t = (1 - \alpha)\big(s_{t-1} + \alpha \delta^2\big).$$
   *(Confirmed against explicit sum in `utils/tests/statistics_test.py`.)*
5. **Observable Evaluators & `.npy` Binary Stream Files (`train.py:1560-1660, 1810-1915`)**:
   - **`observables.s2`**: Evaluates $\langle \hat{S}^2 \rangle$ scalar (logged in `s2` column) or $K\times K$ matrix (appended per step to `s2_matrix.npy`).
   - **`observables.dipole`**: Evaluates 3D electric dipole vector $\boldsymbol{\mu} = \sum_A Z_{\text{eff},A}\mathbf{R}_A - \sum_i \mathbf{r}_i$ (`dipole_x, dipole_y, dipole_z` columns, or appended to `dipole_matrix.npy` for $K>0$).
   - **`observables.symmetry`**: Evaluates per-irrep weights & projection expectation (`symm_proj` + `symm_<irrep>` columns).
   - **`observables.density`**: Updates 3D histogram/grid density accumulator (`density_state`) and appends to `density_matrix.npy`.
   - **Multi-state energy matrix (`states > 0`)**: Appends $(K, K)$ local-energy matrix to `energy_matrix.npy` via `npy_append_array` / streaming `.npy` header rewrite.
6. **CSV Writer Schema (`utils/writers.py`, `train_stats.csv`)**:
   Written on host 0 (`process_index() == 0`), flushed periodically:
   - **Core columns (ground state, legacy MCMC)**:
     `step`, `energy`, `ewmean`, `ewvar`, `pmove`, `variance`, `mcmc_width` (+ `energy_imag` if `complex_output`).
   - **Additional columns when `mcmc.kernel != 'legacy'`**:
     `mcmc_step_size`, `msjd`, `smc_ess` (when `smc.enabled`).
   - **Additional columns when `optimizer in ('spring', 'kspring', 'ekspring', 'proximal_ekspring')`**:
     - `spring`: `spring_damping`, `spring_momentum`, `spring_lr`, `spring_trust_scale`, `spring_fs_norm_sq`, `spring_precond_norm_sq`, `spring_rnc_alpha`, `spring_rnc_ess`, `spring_rnc_defect`, `spring_rnc_backtracks`.
     - `kspring`: `kspring_damping`, `kspring_alpha`, `kspring_lr`, `kspring_trust_scale`, `kspring_feff_norm_sq`, `kspring_fs_norm_sq`, `kspring_rnc_alpha`, `kspring_rnc_ess`, `kspring_rnc_defect`.
     - `ekspring` / `proximal_ekspring`: `ekspring_damping`, `ekspring_alpha`, `ekspring_momentum`, `ekspring_lr`, `ekspring_clip_scale`, `ekspring_buf_scale`, `ekspring_nc`, `ekspring_metric_sq`, `ekspring_geo_scale`, `ekspring_ess`, `ekspring_defect`.
   - **Excited-state columns (`states == K > 0`)**: `energy_0` ... `energy_{K-1}`, `variance_0` ... `variance_{K-1}` (diagonal entries of auxiliary local energy matrix).
   - **Observable columns**: `s2`, `dipole_x`, `dipole_y`, `dipole_z`, `symm_proj`, `symm_<irrep>`.
7. **Post-Run Statistical Reblocking (`utils/analysis_tools.py:1-75`)**:
   `estimate_stats(df, burn_in)` discards initial `burn_in` rows of `train_stats.csv` and runs Flyvbjerg-Petersen blocking (`pyblock.blocking.reblock`) on `energy` and `variance`, selecting the optimal block length (`optimal_block`) to report autocorrelation-corrected standard error $\sigma_{\bar{E}}$.

---

## 9. Complete Configuration Tree (`base_config.py` & `configs/*`) & C++ Config Architecture

### 9.1 Top-Level & System / Sampler / Network / Logging / Debug Configuration (`base_config.py:1-659`)

| Config Path | Type | Default | Valid Values / Semantics |
| :--- | :--- | :--- | :--- |
| `batch_size` | `int` | `4096` | Total global walker count across all hosts & devices (`batch_size % num_devices == 0`). |
| `config_module` | `str` | `base_config.__name__` | Python module path that constructed the config. |
| `use_x64` | `bool` | `True` (`main.py` flag) | Global `float64`/`complex128` (`True`) vs `float32`/`complex64` (`False`) precision. |
| **System (`cfg.system.*`)** | | | |
| `system.electrons` | `tuple[int, int]` | `(0, 0)` | `(n_alpha, n_beta)` valence spin-up and spin-down electron counts. |
| `system.ndim` | `int` | `3` | Spatial dimension per electron (`3` standard). |
| `system.molecule` | `list[Atom]` | `[]` | List of `Atom(symbol, coords, charge, atomic_number, units='bohr')`. |
| `system.pyscf_mol` | `pyscf.gto.Mole\|None` | `None` | Optional live PySCF `Mole` (overrides `molecule`/`electrons`/`ecp` if provided). |
| `system.charge` | `int` | `0` | Net molecular charge (used when resolving `pyscf_mol` or presets). |
| `system.spin` | `int` | `0` | $2S = N_\alpha - N_\beta$ (used by presets / PySCF). |
| `system.units` | `str` | `'bohr'` | `'bohr'` or `'angstrom'` ($1\text{ \AA} = 1.8897261246257702\text{ Bohr}$). |
| `system.states` | `int` | `0` | `0` for ground state; $K \ge 1$ for $K$-state ensemble / overlap excited states. |
| `system.set_molecule` | `Callable\|None` | `None` | Deferred molecule builder called and cleared by `base_config.resolve(cfg)`. |
| `system.pbc_lattice` | `ndarray(3,3)\|None` | `None` | $3\times 3$ simulation-cell lattice vectors (columns/rows per `pbc` convention) for periodic systems / HEG. |
| `system.ecp` | `dict\|str` | `{}` | PySCF ECP specification (e.g. `'ccecp'` or `{'Cr': 'ccecp'}`). |
| `system.ecp_quadrature_id` | `str\|None` | `'icosahedron_12'` | Spherical quadrature rule for nonlocal ECP angular integration. |
| `system.gen_ecp.*` | `ConfigDict` | `enabled=False` | Generalized neural/analytic ECP (`enabled`, `path`, `species`, `up_to_l`, `quadrature_id`). |
| `system.pseudo_hamiltonian.*` | `ConfigDict` | `enabled=False` | Differential Pseudo-Hamiltonian (`enabled`, `path`, `species` — zero nonlocal quadrature!). |
| `system.make_local_energy_fn` | `str` | `''` | Custom `module.fn` override for Hamiltonian (e.g. `ferminet.pbc.hamiltonian.local_energy`). |
| `system.make_local_energy_kwargs` | `dict` | `{}` | Extra kwargs passed to custom `make_local_energy_fn`. |
| **MCMC (`cfg.mcmc.*`)** | | | |
| `mcmc.burn_in` | `int` | `100` | Initial equilibration sweeps at `t_init == 0` (`smc_enabled = False`). |
| `mcmc.steps` | `int` | `10` | MCMC sweeps per optimization step. |
| `mcmc.init_width` | `float` | `0.8` | Stddev (Bohr) of initial Gaussian electron placement around assigned nuclei. |
| `mcmc.move_width` | `float` | `0.02` | Initial proposal step width (Bohr). |
| `mcmc.adapt_frequency` | `int` | `100` | Step-size adaptation cadence (`legacy` hysteresis window). |
| `mcmc.use_hmc` | `bool` | `False` | Legacy HMC toggle (`NotImplemented` in modern kernels; superseded by `unr_mala`). |
| `mcmc.num_leapfrog_steps` | `int` | `10` | Leapfrog substeps when legacy HMC enabled. |
| `mcmc.init_means` | `ndarray\|None` | `None` | Explicit `(N_e * 3,)` center overrides (deprecated in favor of `init_electrons`). |
| `mcmc.blocks` | `int` | `1` | Electron block count per sweep (`blocks > 1` only for `kernel == 'legacy'`). |
| `mcmc.scale_by_nuclear_distance` | `bool` | `False` | Legacy harmonic nuclear-distance proposal scaling. |
| `mcmc.kernel` | `str` | `'legacy'` | `'legacy'`, `'rwmh'`, `'multiscale_rwmh'`, `'unr_mala'`, `'single_electron'`, `'hybrid'`. |
| `mcmc.adapt_mode` | `str` | `'dual_averaging'` | `'dual_averaging'`, `'robbins_monro'`, `'legacy'`, `'none'`. |
| `mcmc.target_acceptance` | `float\|None` | `None` | Auto-resolves to `0.574` (`unr_mala`/`hybrid`) or `0.50` (`rwmh`/`single_electron`). |
| `mcmc.scale_mode` | `str` | `'softmin'` | Nuclear local scale: `'none'`, `'softmin'`, `'min'`, `'harmonic'`. |
| `mcmc.core_scale` | `float` | `0.5` | Core-radius floor multiplier $c_{\text{core}} / \max(Z_A, 1)$. |
| `mcmc.drift_damping` | `str` | `'unr'` | `'unr'` (Umrigar-Nightingale-Runge), `'barker'` (Livingstone-Zanella), `'tamed'`, `'clipped'`. |
| `mcmc.max_drift_norm` | `float` | `2.5` | Global whitened drift norm cap $R_{\max}$ for MALA. |
| `mcmc.single_electron_steps` | `int` | `0` | Single-electron MTM sweeps per hybrid step. |
| `mcmc.mtm_trials` | `int` | `4` | Candidate proposals $K$ per single-electron MTM move. |
| **SMC (`cfg.smc.*`)** | | | |
| `smc.enabled` | `bool` | `False` | Enable Sequential Monte Carlo importance reweighting across parameter updates. |
| `smc.ess_threshold` | `float` | `0.5` | Relative ESS trigger $\mathrm{ESS}/B < \tau_{\text{ess}}$ for systematic resampling. |
| `smc.resampling` | `str` | `'systematic'` | `'systematic'` (local device) or `'global_systematic'` (cross-device). |
| `smc.log_weight_clip` | `float` | `2.0` | One-sided upper median-centered log-weight cap. |
| `smc.adaptive_steps` | `bool` | `False` | Adapt rejuvenation MCMC steps based on step KL divergence. |
| `smc.min_steps` / `max_steps` | `int` | `2` / `20` | Bounds on adaptive MCMC sweeps when `smc.adaptive_steps == True`. |
| **Network (`cfg.network.*`)** | | | |
| `network.network_type` | `str` | `'ferminet'` | `'ferminet'` or `'psiformer'`. |
| `network.complex` | `bool` | `False` | Complex-valued wavefunction $\ln\Psi \in \mathbb{C}$ (`True`) vs real signed $\ln|\Psi|$ (`False`). |
| `network.determinants` | `int` | `16` | Number of generalized Slater determinants $N_{\text{det}}$. |
| `network.full_det` | `bool` | `True` | Dense $(N_\alpha + N_\beta) \times (N_\alpha + N_\beta)$ determinants (`Always True` in Psiformer). |
| `network.bias_orbitals` | `bool` | `False` | Include additive bias in final orbital linear projection. |
| `network.rescale_inputs` | `bool` | `False` | Rescale $r_{ie}, r_{ee}$ inputs by $\ln(1 + r) / r$. |
| `network.jastrow` | `str` | `'default'` | `'default'` (`'none'` for FermiNet, `'simple_ee'` for Psiformer), `'none'`, `'simple_ee'`. |
| `network.make_feature_layer_fn` | `str` | `''` | Optional PBC feature constructor (e.g. `ferminet.pbc.feature_layer.make_pbc_feature_layer`). |
| `network.make_envelope_fn` | `str` | `''` | Optional envelope override (`isotropic`, `diagonal`, `full`, `abs_isotropic`, `null`, `output`). |
| `network.ferminet.hidden_dims` | `tuple` | `((256,32),)*4` | Tuple of `(one_electron_dim, two_electron_dim)` per interaction layer. |
| `network.ferminet.use_last_layer` | `bool` | `False` | Update 2e stream in final FermiNet layer. |
| `network.ferminet.separate_spin_channels` | `bool` | `False` | Separate same-spin vs opposite-spin 2e channels. |
| `network.ferminet.schnet_electron_electron_convolutions` | `tuple` | `()` | Optional SchNet e-e convolution widths per layer. |
| `network.ferminet.nuclear_embedding_dim` / `electron_nuclear_aux_dims` | `int` / `tuple` | `0` / `()` | Optional SchNet e-n auxiliary convolutions. |
| `network.psiformer.num_layers` | `int` | `4` | Number of self-attention + MLP blocks. |
| `network.psiformer.num_heads` | `int` | `4` | Multi-head attention head count. |
| `network.psiformer.heads_dim` | `int` | `64` | Dimension per attention head ($d_{\text{model}} = \text{num\_heads} \times \text{heads\_dim}$). |
| `network.psiformer.mlp_hidden_dims` | `tuple[int,...]` | `(256,)` | MLP hidden widths inside each Psiformer block. |
| `network.psiformer.use_layer_norm` | `bool` | `True` | Apply LayerNorm (`ScaleAndShiftDiagonal` in KFAC) vs RMSNorm/none. |
| `network.symmetry_projection.*` | `ConfigDict` | `enabled=False` | Hard wavefunction projection (`group`, `irrep`, `spin_flip`, `spin_parity`, `axes`). |
| **Logging, Pretraining, Observables & Debug** | | | |
| `log.stats_frequency` | `int` | `1` | Steps between `train_stats.csv` log writes. |
| `log.save_frequency` | `float` | `10.0` | Minutes between periodic `qmcjax_ckpt_*.npz` saves. |
| `log.save_path` / `restore_path` | `str` | `''` / `''` | Checkpoint output & warm-start directories. |
| `pretrain.method` | `str\|None` | `'hf'` | `'hf'` or `None` (`'none'`). |
| `pretrain.iterations` | `int` | `1000` | HF orbital-matching Adam(`3e-4`) steps at `t_init == 0`. |
| `pretrain.basis` | `str` | `'sto-6g'` | PySCF Gaussian basis set for HF/CISD reference orbitals (`'cc-pvdz'` common with ECPs). |
| `pretrain.scf_fraction` | `float` | `0.0` | Mixture weight $\in [0, 1]$ on $|\Phi_{\text{HF}}|^2$ walkers vs $|\Psi_{\text{net}}|^2$ walkers during pretrain. |
| `pretrain.optimizer` | `str` | `'adam'` | Pretraining optimizer (`'adam'` or `'lamb'`; GPU trainer supports both, CPU uses Adam with `pretrain.lr`). |
| `pretrain.lr` | `float` | `3e-4` | Pretraining learning rate (must be finite and `> 0`). |
| `observables.s2` / `dipole` | `bool` | `False` / `False` | Compute spin-squared $\langle \hat{S}^2 \rangle$ / electric dipole $\langle \hat{\boldsymbol{\mu}} \rangle$. |
| `observables.density` | `bool` | `False` | Accumulate 3D electron density grid (`observables.density_basis`). |
| `observables.symmetry.*` | `ConfigDict` | `enabled=False` | Measure per-irrep symmetry weights during training/inference. |
| `debug.deterministic` | `bool` | `False` | Fix seed to `23` and disable nondeterministic autotuning. |
| `debug.check_nan` | `bool` | `False` | Check `isnan(loss)` on host every step (`reset_if_nan` rollback). |

### 9.2 Complete Optimizer Configuration Sub-Tree (`cfg.optim.*`, `base_config.py:64-398`)

| Config Path | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `optim.objective` | `str` | `'vmc'` | `'vmc'`, `'wqmc'`, `'vmc_overlap'`. |
| `optim.iterations` | `int` | `1000000` | Total optimization / inference steps. |
| `optim.optimizer` | `str` | `'kfac'` | `'none'`, `'adam'`, `'lamb'`, `'kfac'`, `'spring'`, `'kspring'`, `'ekspring'`, `'proximal_ekspring'`. |
| `optim.max_vmap_batch_size` | `int` | `0` | Per-device walker micro-batch cap (`0` = full `device_batch_size`). |
| `optim.clip_local_energy` | `float` | `5.0` | Total-variation clipping window multiplier $c$ (`<= 0` disables). |
| `optim.clip_median` | `bool` | `False` | Center clipping window & TV around median (`True`) vs mean (`False`). |
| `optim.center_at_clip` | `bool` | `True` | Subtract mean of clipped energies (`True`) vs unclipped mean (`False`) in gradient. |
| `optim.reset_if_nan` | `bool` | `False` | Restore latest checkpoint on NaN (`max 100` resets; requires `debug.check_nan=True`). |
| `optim.spin_energy` | `float` | `0.0` | Penalty weight $\lambda_{S^2}$ adding $\lambda_{S^2} \hat{S}^2$ to effective Hamiltonian. |
| `optim.lr.{rate, decay, delay}` | `float` | `0.05, 1.0, 10000.0` | $\eta(t) = \text{rate} \cdot (1 + t/\text{delay})^{-\text{decay}}$. |
| **`optim.adam.*`** | | | `b1=0.9`, `b2=0.999`, `eps=1e-8`, `eps_root=0.0`. |
| **`optim.kfac.*`** | | | `invert_every=1`, `cov_update_every=1`, `damping=0.001`, `cov_ema_decay=0.95`, `momentum=0.0`, `momentum_type='regular'`, `min_damping=1e-4`, `norm_constraint=0.001`, `mean_center=True`, `center_diag=False` (subtracts $2\mathbb{E}[O_i]^2$ on Diagonal/ScaleShift blocks when enabled), `l2_reg=0.0`, `register_only_generic=False`. |
| **`optim.spring.*`** | | | `mu=0.99`, `mu_init=0.8`, `mu_warmup_steps=200`, `damping=1e-3`, `damping_mode='fixed'` (`'fixed'\|'decay'\|'spectral'\|'variance'`), `damping_min=1e-5`, `damping_max=1e-1`, `damping_decay=0.0`, `damping_delay=10000.0`, `spectral_scale=1e-3`, `precond_power=0.25`, `precond_ema_decay=0.95`, `precond_eps=1e-8`, `precond_per_leaf=False`, `precond_normalize=True`, `norm_constraint=1e-3`, `trust_region_metric='fubini_study'`, `constrain_momentum=True`, `gram_mode='auto'` (`'auto'\|'dense'\|'sharded'\|'streaming'\|'nystrom'`), `jacobian_chunk_size=0`, `streaming_max_bytes=1_500_000_000`, `nystrom_rank=256`, `nystrom_diagonal_reg='tail_mean'`, `solver='cholesky'`, `solver_dtype='float64'` (`None` in factory $\to$ `float64` if x64 else `float32`; `'float64'` in `base_config.py`), `step_scale=1.0`, `weight_decay=0.0`, `weight_decay_mode='nullspace'`, `mean_score_weight=1.0`, `rnc_order=1` (`1\|2\|3`), `rnc_max_accel_ratio=0.5`, `rnc_max_k3_ratio=0.25`, `rnc_k3_tangent_rotation=False`, `rnc_min_ess=0.85`, `rnc_max_defect=0.5`, `rnc_max_backtracks=3`, `rnc_backtrack_factor=0.5`, `rnc_min_step_fraction=0.125`, `rnc_warmup_steps=0`. |
| **`optim.kspring.*`** | | | `subsample_size=128`, `alpha=0.8`, `alpha_schedule='fixed'` (`'fixed'\|'decay'\|'cosine'`), `alpha_min=0.2`, `alpha_decay=1.0`, `alpha_delay=10000.0`, `momentum=0.9`, `damping=1e-3`, `damping_mode='fixed'`, `damping_min=1e-5`, `damping_max=1e-1`, `damping_decay=0.0`, `damping_delay=10000.0`, `l2_reg=0.0`, `cov_ema_decay=0.95`, `cov_update_every=1`, `invert_every=5`, `register_only_generic=False`, `norm_constraint=1e-3`, `trust_region_metric='feff'`, `constrain_momentum=True`, `disjoint_grad=False`, `jacobian_chunk_size=0`, `solver='cholesky'`, `solver_dtype='float64'`, `step_scale=1.0`, `weight_decay=0.0`, `weight_decay_mode='nullspace'`, `mean_score_weight=0.0`, `rnc_order=1` (`1\|2`), `rnc_max_accel_ratio=0.5`, `rnc_min_ess=0.85`, `rnc_max_defect=0.5`, `rnc_max_backtracks=3`, `rnc_backtrack_factor=0.5`, `rnc_min_step_fraction=0.125`, `rnc_warmup_steps=0`. |
| **`optim.ekspring.*`** | | | `subsample_size=64`, `subsample_mode='jittered_stratified'` (`'jittered_stratified'\|'contiguous'`), `alpha=0.8`, `alpha_schedule='fixed'`, `alpha_min=0.2`, `alpha_decay=1.0`, `alpha_delay=10000.0`, `mu=0.9`, `mu_init=0.8`, `mu_warmup_steps=200`, `momentum_gain_mode='calibrated'` (`'calibrated'\|'ema'`), `damping=1e-3`, `damping_mode='adaptive'` (`'adaptive'\|'fixed'\|'decay'\|'variance'`), `damping_min=1e-5`, `damping_max=1e-1`, `damping_decay=0.0`, `damping_delay=10000.0`, `var_ema_decay=0.95`, `l2_reg=0.0`, `cov_ema_decay=0.95`, `cov_update_every=5`, `eig_update_every=25`, `ekfac_ema_decay=0.95`, `ekfac_mode='trace_matched'` (`'trace_matched'\|'floor_kfac'\|'raw'\|'centered_shrink'`), `centered_shrink_tau=0.15`, `center_diag=False`, `register_only_generic=False`, `norm_constraint=3e-3`, `nc_min=1e-3`, `nc_anneal_steps=10000`, `trust_region_mode='hybrid_kl'` (`'hybrid_kl'\|'subspace_kl'\|'ekfac_kl'\|'none'`), `constrain_momentum=True`, `anti_windup_factor=2.5`, `disjoint_grad=False`, `jacobian_chunk_size=0`, `solver='cholesky'`, `solver_dtype='float64'`, `step_scale=1.0`, `weight_decay=0.0`, `weight_decay_mode='decoupled'`, `mean_score_weight=0.0`, `use_geodesic=True`, `geodesic_max_ratio=0.5`, `geodesic_warmup_steps=100`, `rnc_min_ess=0.85`, `rnc_max_defect=0.5`, `rnc_max_backtracks=2`, `rnc_backtrack_factor=0.5`, `rnc_min_step_fraction=0.25`. |
| **`optim.res.*`** | | | Universal RES (RNC-EKFAC-SPRING) defaults: `h=16` (`ring_slots`, geodesic Gaussian ring `ring_decay=0.95`, `ring_geodesic_sigma_fs=0.10`, `ring_vram_budget_gib=6.0`), `r=128` (`subsample_mode='contiguous'`), `k=2` (`rnc_order`), `ck_ekfac=True`, `ekfac_mode='centered_shrink'`, `centered_shrink_tau=0.15`, `use_pi_damping=True`, `alpha=0.20`, `damping=5e-4`, `min_damping=1e-4`, `damping_mode='adaptive'`, `damping_decay=1.5`, `damping_delay=5000.0`, `cov_update_every=5`, `eig_update_every=0` (auto `500` when `h>1`, `25` when `h==1`), `cov_warmup_steps=0`, `momentum=0.92` (`init=0.0`, `warmup=200`, `unit_ema`), `norm_constraint=2e-3`, `norm_constraint_min=5e-4`, `norm_constraint_anneal_steps=10000`, `use_oos_trust_region=True`, `oos_fs_scale=2.2`, `geodesic_full_batch_vjp=True`, `geodesic_vjp_batch_size=1024`, `geodesic_self_curvature=True`, `geodesic_compare_tangent=True`, `geodesic_oos_guard=True`, `geodesic_damping=0.1`, `geodesic_warmup_steps=25`, `geodesic_max_ratio=0.5`, `geodesic_clip_mad=5.0`. `apply_res_preset` also sets `optim.lr={0.05, 1.0, 10000.0}`, `optim.clip_median=True`, `optim.ema_decay=0.999`, `optim.ema_start_step=0`. |
| **`optim.wqmc.*`** | | | `huber_delta`, `score_clip`, `grad_clip` (used when `objective == 'wqmc'`). |
| **`optim.vmc_overlap.*`** | | | `weights` (per-state weights), `overlap_penalty` $\lambda_{\text{ov}}$ (used when `objective == 'vmc_overlap'`). |
| **`optim.symmetry.*`** | | | `enabled=False`, `weight=0.0`, `group`, `irrep`, `spin_flip`, `spin_parity`. |
| **`optim.basis_anchor.*`** | | | Standalone single-state basis-anchored VMC (`enabled`, `target_state`, `cas`, `basis`, `penalty_weights`, `estimator='guiding'`, `guiding_weight`, `anchor_batch_size`, `pretrain_iterations`). |
| **`optim.maxmin_anchor.*`** | | | Standalone Stiefel Max-Min subspace VMC (`enabled`, `subspace_dim`, `num_targets`, `stiefel_lr`, `stiefel_steps`, `retraction='cayley'`, `penalty_weight`, `m_clip`, `anchor_batch_size`). |

### 9.3 Inventory of All 20 Benchmark & Preset Config Modules (`ferminet/configs/*`)

1. **Standard Ground / Molecular / Solid Configs (`ferminet/configs/`)**:
   - `atom.py`: Generic atomic config (`cfg.system.atom = 'Li'`, `charge`, `spin`, auto-looks up atomic number & Hund spin via `elements.SYMBOLS`).
   - `diatomic.py`: Generic homonuclear/heteronuclear diatomic along $z$-axis parameterized by `bond_length` and `units`.
   - `ch4.py`, `nh3.py`, `c2h4.py`, `hcl.py`: Standard equilibrium geometries (Bohr/Angstrom) for $\text{CH}_4$, $\text{NH}_3$, $\text{C}_2\text{H}_4$, $\text{HCl}$.
   - `h4.py`: $\text{H}_4$ rectangle parameterized by radius $R$ and angle $\theta$ (strong-correlation conical-intersection benchmark).
   - `hn.py`: Linear hydrogen chain $\text{H}_N$ parameterized by `n_atoms` and `bond_length`.
   - `organic.py`: Predefined dictionary of organic molecules (bicyclobutane,butadiene, benzene, etc.) selected by `molecule_name`.
   - `heg.py`: 3D Homogeneous Electron Gas with BCC/FCC/SC periodic `pbc_lattice` parameterized by Wigner-Seitz radius $r_s$ and `(n_alpha, n_beta)`, wiring `pbc.hamiltonian.local_energy`, `pbc.feature_layer.make_pbc_feature_layer`, and `'isotropic'`/`'null'` envelope (`complex = True` supported).
   - `li_excited.py`: Lithium $K$-state ensemble excited-state benchmark (`system.states = 4`, `psiformer`).
   - `li_wqmc.py`: Lithium Wasserstein QMC benchmark (`optim.objective = 'wqmc'`).
2. **Excited-State Benchmark Suite (`ferminet/configs/excited/`)**:
   - `presets.py`: Composable preset mutators (`apply_psiformer_preset`, `apply_spring_preset`, `apply_kspring_preset`, `apply_ekspring_preset`, `apply_symmetry_preset`, `apply_basis_anchor_preset`, `apply_maxmin_anchor_preset`, `apply_modern_sampler_preset`).
   - `atoms.py`: First/second-row atomic excitation series ($\text{Be}, \text{B}, \text{C}, \text{N}, \text{O}, \text{Ne}, \text{Mg}$).
   - `carbon_dimer.py`: $\text{C}_2$ valence multiplet excitations ($X\,^1\Sigma_g^+$, $a\,^3\Pi_u$, $b\,^3\Sigma_g^-$, $A\,^1\Pi_u$, $c\,^3\Sigma_u^+$, $B\,^1\Delta_g$, $B'\,^1\Sigma_g^+$) with $D_{2h}$ symmetry projection/penalties.
   - `twisted_ethylene.py`: $\text{C}_2\text{H}_4$ torsion angle $\tau \in [0^\circ, 90^\circ]$ ($N, V, Z$ singlet/triplet states, diradical avoided crossing).
   - `double_excitation.py`: Nitrosomethane ($\text{CH}_3\text{NO}$),glyoxal, butadiene genuine doubly-excited dark states.
   - `benzene.py`: $\text{C}_6\text{H}_6$ vertical $\pi \to \pi^*$ singlet/triplet excitations ($D_{2h}$ subgroup irreps).
   - `oscillator.py`: Transition dipole / oscillator strength evaluation pairing two state checkpoints (`--ckpt_i`, `--ckpt_j`).

### 9.4 C++ Configuration Struct & CLI / JSON / Python Interface Design (`ferminet_cpp`)

To support 100% of `base_config.py` and `configs/*` cleanly in C++ without runtime stringly-typed dictionary lookups inside hot loops:

1. **Strongly-Typed Nested POD/Struct Hierarchy (`include/ferminet/config.hpp`)**:
   - Map each config section directly to a strongly-typed C++20 struct with inline member defaults matching `base_config.py` 1-to-1:
     `FermiNetConfig { int64_t batch_size = 4096; bool use_x64 = true; SystemConfig system; McmcConfig mcmc; SmcConfig smc; NetworkConfig network; OptimConfig optim; LogConfig log; PretrainConfig pretrain; ObservablesConfig observables; DebugConfig debug; };`
   - All mode strings (`optimizer`, `gram_mode`, `damping_mode`, `trust_region_metric`, `weight_decay_mode`, `kernel`, `objective`, etc.) parse **once** at startup into `enum class` values with fail-fast validation matching `train.py` and optimizer constructors (`rnc_order in {1,2,3}`, `nystrom + rnc_order>1` error, `wqmc + spring` error, `legacy + smc` error, `batch_size % num_ranks == 0`).
2. **Three-Tier Frontend Compatibility**:
   - **JSON / TOML Serializer (`nlohmann::json`)**: Lossless round-trip `FermiNetConfig::from_json(...)` / `to_json(...)`, saved alongside checkpoints as `config.json` in `save_path`.
   - **CLI Dotted-Key Override Parser**: Supports `--config=path/to/config.json` plus arbitrary `--config.optim.optimizer=spring --config.optim.spring.rnc_order=2 --config.batch_size=4096` overrides identical to `absl.flags` / `ml_collections.config_flags`.
   - **Thin Python Bridge (`pybind11` / export helper)**: Directly converts any resolved JAX `ml_collections.ConfigDict` (after `base_config.resolve(cfg)` and PySCF `Mole` / HF orbital generation) into `FermiNetConfig` + serialized HDF5/NPZ PySCF orbital/ECP tables so all 20 existing Python config modules work unchanged!

---

## 10. Golden Verification Matrix for C++ Optimizers & Training Loop

To verify bit-accurate equivalence (within `1e-11` in `float64` / `1e-5` in `float32`) against `/data2/lyl/VMC/ferminet`:

| Test Target | Exact Reference Behavior to Verify Against JAX Golden Tensors |
| :--- | :--- |
| **`ParamFlattener` & WD Masks** | Lexicographical leaf order; `wd_mask == 1` iff `ndim >= 2` and path excludes `'envelope'`/`'jastrow'`; `<g_sph, W> == 0` to `1e-15`. |
| **Adam & LAMB** | 5-step trajectory on fixed `(params, grads)` matching Optax `scale_by_adam` (`count=1` on step 0 bias correction, `lr(0)` on step 0) and `lamb` (`clip_by_global_norm(1.0)` + `eps=1e-7` + `scale_by_trust_ratio`). |
| **Native C++ KFAC** | Single-backward-pass `(A, G, grad_theta)` matches `kfac_jax` (`variance=0.5 => factor 2 on G`, `fixed_scale = M_rep` for `RepeatedDenseBlock`, `fixed_scale = 3` and $N_{\text{atom}}$ blocks for `QmcBlockedDense`, `pi_adjusted_kronecker_inverse`, `WeightedMovingAverage` auto-bias-correction, `norm_constraint` on $\eta^2 \langle p, g\rangle$). |
| **P-SPRING (`spring.py`)** | Equivalence across `'dense'`, `'sharded'`, `'streaming'` to `< 1e-12` in `float64`; Nyström `'tail_mean'`/`'woodbury'`/`'projected'` + 1-step IR; `mean_score_weight` rank-1 (real) & rank-2 (complex) SMW gauge lock matching dense $(\bar{O}^T\bar{O} + \gamma M M^T + \lambda D)^{-1}$; Schur Cholesky guard triggering `dsyevd` fallback on synthetic near-singular Gram; all 4 nullspace WD modes leaving momentum $\phi_t$ untouched. |
| **RNC-SPRING (`rnc.py`)** | $K=2$ (`f_2`, `Delta_2`, `max_accel_ratio`), $K=3$ (`f_3`, `Delta_3`, `k3_tangent_rotation` row-projected HVP), and `curve_search_backtrack` ESS + manifold defect triggers. |
| **K-SPRING (`kspring.py`)** | Exact $r\times r$ (`2r\times 2r` complex) Woodbury identity matching dense $((1-\alpha)K_t + \alpha \bar{O}_r^T\bar{O}_r)^{-1} g$ to `< 1e-11`; `disjoint_grad` exact match to explicit complement-batch gradient; $O(r^2)$ cancellation-free $\|v_2\|_{F_{\text{eff}}}^2$. |
| **EK-SPRING (`ekspring.py`)** | Exact invariance of step $\Delta\theta$ and stored $v_k$ under arbitrary $\pm 1$ column sign flips of $Q_A, Q_G$; `'calibrated'` unit stationary gain on $\ker(A_r)$; decoupled `s_k` vs `min(1, 2.5 * s_k)` buffer scaling; zero-bias cross-step bilinear $D^2\ln\Psi[\bar{v}_{k-1}, \Delta_1]$. |
| **`train.py` & `checkpoint.py`** | `init_electrons` Hund spin assignment; `qmcjax_ckpt_%06d.npz` round-trip (`t_init = saved_t + 1`) + cross-optimizer warmstart fallback; `exponentialy_weighted_stats(alpha=0.1)`; `train_stats.csv` schema; `optimizer='none'` inference overrides (`adapt_mode='none'`, `smc=False`, `state_scale`). |
