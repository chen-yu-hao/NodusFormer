# RES (RNC-EKFAC-SPRING) Optimizer Guide

**RES** (`optim.optimizer = "res"`) is a first-class second-order geometric VMC optimizer available across both CPU (`Trainer`) and CUDA (`GpuTrainer`, `FP32` / `TF32` / `FP64`) backends. It combines four components in a single $O(R_{\mathrm{tot}}^2 P + R_{\mathrm{tot}}^3)$ Woodbury Cholesky solve ($R_{\mathrm{tot}} = H r \ll P$):

1. **Centered Kronecker-Marginal EKFAC (`ck_ekfac = true`)**: Builds Bessel-centered Kronecker marginals $C_A = \sum_m \bar{O}_m \bar{O}_m^\top$, $C_G = \sum_m \bar{O}_m^\top \bar{O}_m$ directly from centered subsample scores $\bar{O}_m = (O_m - \bar{O}) / \sqrt{\max(r - 1, 1)}$, invariant to constant score shifts ($O \to O + c$) with block trace identity $\mathrm{tr}(K_c) / \mathrm{tr}(\hat{\Lambda}) = 1$ and $\pi$-adjusted cross-damping.
2. **Hybrid Cross-Layer Woodbury QGT (`r = 128`, tunable)**: Combines the structured CK-EKFAC eigenbasis preconditioner $M_k$ with the empirical cross-layer QGT $(1-\alpha) M_k + \alpha \sum_{h=0}^{H_t-1} w_h J_{r, t-h}^\top J_{r, t-h}$ and sign-flip invariant primal-space momentum (`UnitEma`, $\mu = 0.92$).
3. **Geodesic-Decayed Streaming Fisher Ring (`H = 1`, tunable `1..64`)**: At `H = 1`, runs single-step `RES (H = 1)`. Setting `H > 1` (e.g., `H = 16`) accumulates up to $H$ whitened eigenbasis slots (`BF16` Tensor Core storage for `FP32`/`TF32` GPU runs, `FP64` for `FP64` GPU and CPU runs, auto-capped on GPU by `ring_vram_budget_gib`) weighted by normalized exponential age decay $\gamma^h$ and cumulative Fubini–Study distance decay $\exp(-d_{\mathrm{FS},h}^2 / (2\sigma_{\mathrm{FS}}^2))$, with automatic flushing on basis refresh, damping jumps, or diagonal metric drift.
4. **Regularized 2nd-Order Geodesic Step (`K = 2`, tunable `{1, 2}`) + OOS-FS Trust Region**: Computes a **MAD-clipped, Wiener-regularized, $F_{\mathrm{eff}}$-preconditioned 2nd-order geodesic step** using 4-point cross-step polarized finite differences $D^2 \ln|\Psi|[\bar{v}_{k-1}, \Delta_1]$ (default) or opt-in 2-point centered self-curvature finite differences $D^2 \ln|\Psi|[\Delta_1, \Delta_1]$, reuses the existing $(G_w + \rho_t I)$ FP64 Cholesky factorization (with $1/\mathrm{sw}_{\mathrm{cur}}$ Woodbury RHS scaling in the single-slot ring path, or a full-batch VJP solve when `geodesic_full_batch_vjp = true`), and guards acceptance with ESS, linearization-defect, and 10-MAD winsorized out-of-sample Fubini–Study trust-region checks.

All existing optimizers (`kfac`, `spring`, `kspring`, `ekspring`, `lifecycle_ekspring`, `adam`, `lamb`) remain unchanged by default.

---

## Quickstart

### CLI (`ferminet_cli`)

```bash
# 1. Default single-step RES (K=2, r=128, H=1, CK-EKFAC)
ferminet_cli --preset=c2h4 --device=cuda --gpu=0 --precision=fp32 \
  --network=nodusformer --optimizer=res \
  --config.batch_size=4096 --steps=2000

# 2. Multi-slot ring RES (auto eig_update_every: 25 at H=1, 500 at H>1)
ferminet_cli --preset=c2h4 --device=cuda --gpu=0 --precision=fp32 \
  --network=nodusformer --optimizer=res \
  --config.optim.res.r=128 --config.optim.res.H=16 \
  --config.optim.lr.rate=0.012 --config.optim.res.damping=1e-4 \
  --config.optim.res.min_damping=5e-5 --config.optim.res.damping_decay=1.5 \
  --config.batch_size=4096 --steps=2000

# 3. 1st-order tangent ablation (K=1 disables 2nd-order geodesic step)
ferminet_cli --preset=ch4 --device=cuda --gpu=0 --optimizer=res \
  --config.optim.res.K=1 --config.optim.res.r=256 --steps=500
```

### Python (`ferminet_cpp`)

```python
import ferminet_cpp as fc

# Default single-step RES (H = 1, r = 128, K = 2, CK-EKFAC)
cfg = fc.FermiNetConfig.preset("ch4")
cfg.apply_res(H=1, r=128, K=2, ck_ekfac=True)

# Multi-slot ring RES (H = 16); apply_res(H > 1) sets lr=0.012, damping=1e-4, mcmc.steps=5
cfg_h16 = fc.FermiNetConfig.preset("ch4")
cfg_h16.apply_res(H=16, r=128, K=2, ck_ekfac=True)
# Optional passive parameter EMA:
# cfg_h16.set("optim.ema_decay", 0.999)
# cfg_h16.set("optim.ema_start_step", -1)  # -1 = second half; 0 = immediate

# Compatibility alias for H=16 + immediate FP64 EMA (ema_decay=0.999, ema_start_step=0):
# cfg_h16.apply_principled_p1()

# Or tune fields directly via dotted keys (supports K/k/rnc_order, r/subsample_size, H/h/ring_slots, ck_ekfac):
cfg.set("optim.res.r", 256)
cfg.set("optim.res.H", 8)
```

---

## Algorithm & Implementation Notes

### Regularized 2nd-Order Geodesic Step

The $K = 2$ correction is a **MAD-clipped, Wiener-regularized, $F_{\mathrm{eff}}$-preconditioned 2nd-order geodesic step** rather than an unregularized ideal Riemannian geodesic (which would require the exact full-batch Fubini–Study inverse and zero finite-difference/clipping error). Specifically:

- **Finite-difference directional second derivatives**: The default cross-step polarized stencil estimates $D^2 \ln|\Psi|[\bar{v}_{k-1}, \Delta_1]$ with 4-point finite differences, and the opt-in self-curvature mode (`geodesic_self_curvature = true`) estimates $D^2 \ln|\Psi|[\Delta_1, \Delta_1]$ with 2-point centered finite differences reusing cached $\ln|\Psi(\theta)|$ (2× fewer forward passes). Both incur standard finite-difference truncation error (and floating-point cancellation limits in `FP32`).
- **MAD tail clipping (`geodesic_clip_mad`, default `5.0`)**: When `geodesic_full_batch_vjp = true`, per-walker second derivatives $f_{2,i}$ are winsorized to $\mathrm{median}(f_2) \pm c \cdot 1.4826\,\mathrm{MAD}(f_2)$ (falling back to $c \cdot \mathrm{mean}(|f_2 - \mathrm{median}|)$ if $\mathrm{MAD} = 0$) before centering and VJP accumulation. Clipping trades a small heavy-tail bias for numerical stability against outlier walkers; set `geodesic_clip_mad = 0` to disable clipping (e.g., for unbiased analytical tests).
- **Wiener nullspace regularization (`geodesic_damping`, default `0.0`)**: On full-batch VJP geodesic solves, setting $\lambda_{\mathrm{geo}} > 0$ applies per-eigenmode shrinkage $w_j = m_j / (m_j + \lambda_{\mathrm{geo}})$ to the whitened curvature force, suppressing $P \gg B$ nullspace sampling variance at the cost of damping weakly constrained modes.
- **Hybrid $F_{\mathrm{eff}}$ inverse, `1/alpha` geodesic scaling distinction, & norm cap (`geodesic_max_ratio`, default `0.5`)**: The acceleration $\Delta_2$ is solved using the hybrid preconditioner $F_{\mathrm{eff}} = (1-\alpha) M_k + \alpha \hat{F}_{\mathrm{ring}}$ (not the exact full-batch Fubini–Study matrix), scaled so $\|\tfrac{1}{2}\Delta_2\|_{F_{\mathrm{eff}}} \le \mathrm{geodesic\_max\_ratio} \cdot \|\Delta_1\|_{F_{\mathrm{eff}}}$, and checked against ESS and linearization-defect guards (`geodesic_guard`, `geodesic_compare_tangent`, `geodesic_oos_guard`). Note that the two geodesic solve paths intentionally differ by a factor of $1/\alpha$ in **unclamped** $\|\Delta_2\|$:
  - **Default subsample geodesic (`geodesic_full_batch_vjp = false`)**: reuses $(\rho_t I + G_w)^{-1} \bar{F}_2$ directly (with $\rho_t = (1-\alpha)/\alpha$), solving $(\rho_t M_k + \hat{F}_{\mathrm{ring}}) \Delta_2 = -g_{\mathrm{geo,sub}}$, equivalently $F_{\mathrm{eff}} \Delta_2 = -\alpha \, g_{\mathrm{geo,sub}}$ ($\Delta_2 = -\alpha F_{\mathrm{eff}}^{-1} g_{\mathrm{geo,sub}}$). This preserves legacy EK-SPRING v2 and default `RES` behavior.
  - **Opt-in full-batch VJP geodesic (`geodesic_full_batch_vjp = true`)**: applies the full $1/(1-\alpha)$ Woodbury inverse to solve $F_{\mathrm{eff}} \Delta_2 = -g_{\mathrm{geo}}$ ($\Delta_2 = -F_{\mathrm{eff}}^{-1} g_{\mathrm{geo}}$), matching the unscaled Christoffel equation.
  Consequently, toggling `geodesic_full_batch_vjp` changes the unclamped $\|\Delta_2\|$ by $1/\alpha$ ($5\times$ at the default $\alpha = 0.20$; identical at $\alpha = 1.0$) before `geodesic_max_ratio` clipping is applied.

### Streaming Fisher Ring (`H > 1`) Whitening Semantics

When `H > 1`, each historical slot $s$ is stored in the active Kronecker eigenbasis $P_k$ using its **insertion-time** diagonal whitening $m_{\mathrm{diag}, t_s}^{-1/2}$. Retaining insertion-time whitening is a quasi-stationary approximation that avoids per-step $O(H r P)$ re-whitening of the entire ring and enables incremental raw-Gram updates, while weighting older slots by normalized exponential age decay $\gamma^h$ (`ring_decay`) and cumulative Fubini–Study distance decay $\exp(-d_{\mathrm{FS},h}^2 / (2\sigma_{\mathrm{FS}}^2))$ (`ring_geodesic_sigma_fs`).

To bound metric staleness, both CPU and CUDA automatically flush the ring (clearing stale slots before inserting slot `0`) whenever any of the following occur:

1. **Eigenbasis refresh or covariance warmup**: whenever `should_update_eig(t)` refreshes $P_k$, or while `t < cov_warmup_steps`.
2. **Damping / identity-weight jump**: $|\ln(\mathrm{id\_w}_t / \mathrm{id\_w}_{t-1})| > 0.50$ when `ring_geodesic_sigma_fs > 0`, or $> 0.25$ when `ring_geodesic_sigma_fs == 0`.
3. **Diagonal metric (`m_diag`) drift**: before pushing into a non-empty ring, both backends compute
   $$\mathrm{rms\_log\_drift} = \sqrt{\frac{1}{P} \sum_{j=1}^{P} \left(\ln \frac{\max(m_{\mathrm{cur}, j}, 10^{-30})}{\max(m_{\mathrm{ref}, j}, 10^{-30})}\right)^2}$$
   against the FP64 baseline $m_{\mathrm{ref}}$ captured when the ring was last populated/flushed; if non-finite or $> 0.35$, the ring flushes and resets $m_{\mathrm{ref}} \leftarrow m_{\mathrm{cur}}$.
4. **Hard FS threshold, layout/compatibility change, or non-finite OOS rollback**: if `ring_geodesic_sigma_fs == 0` and `last_step_fs_norm > ring_reset_fs_norm > 0`, on shape/compatibility transitions (including CUDA ring disable/re-enable transitions), or on a non-finite OOS trust-region rollback.

### CPU / CUDA Symmetry & Backend Details

Both CPU (`EkSpringOptimizer`) and CUDA (`GpuEkSpringOptimizer<T>`) implement:

- **Full-batch VJP geodesic (`geodesic_full_batch_vjp`)**: CPU evaluates `WavefunctionCurveEvaluator::eval_full_batch_d2_vjp` across `min(B, geodesic_vjp_batch_size)` walkers (or full `B` when `0`) with MAD clipping and Wiener damping, solving $F_{\mathrm{eff}} \Delta_2 = -g_{\mathrm{geo}}$; CUDA runs the matching `geo_vjp_multi_fn` + `geo_vjp_grad_fn` pipeline. (By contrast, the default `geodesic_full_batch_vjp = false` subsample path solves $F_{\mathrm{eff}} \Delta_2 = -\alpha g_{\mathrm{geo,sub}}$ on both backends, giving a $1/\alpha$ unclamped scaling ratio—$5\times$ at $\alpha = 0.20$—prior to `geodesic_max_ratio` clipping; see above.)
- **Disjoint OOS geodesic guard & adaptive FS-TR (`geodesic_oos_guard`, `adaptive_fs_tr`)**: Evaluates `defect1`/`defect2`, `ess1`/`ess2`, and adaptive trust-region updates strictly on the disjoint OOS walker slice.
- **Unified 10-MAD winsorized OOS-TR & safe non-finite handling**: Both backends aggregate per-walker OOS directional derivatives with the same 10-MAD winsorized variance (`robust_winsorized_var(..., 10.0)`). Any non-finite OOS derivative or variance marks the OOS check invalid (`nan_rolled_back = true`) rather than silently zeroing `q_fs_oos` and continuing unguarded, forcing a safe trust-region rollback (`s_k = 0`, `s_buf = 0`, geodesic/weight-decay/SGLD skipped, parameters/EMA/velocity rolled back, ring flushed, and `adaptive_nc` shrunk when `adaptive_fs_tr = true`).
- **Ring `m_diag` drift auto-flush (`> 0.35`)** and **$1/\mathrm{sw}_{\mathrm{cur}}$ single-slot Woodbury RHS scaling**.

Remaining backend implementation differences:

- **OOS directional derivative evaluation**: Explicit-score paths (CPU `O_oos_re` and CUDA callers supplying `d_O_oos_r_x_p`) compute direct score projections $j_{\mathrm{oos}} = O_{\mathrm{oos}} \cdot v_{\mathrm{raw}}$, whereas `GpuTrainer`'s memory-saving CUDA OOS callback (`oos_multi_fn` / `oos_log_psi_fn`) avoids materializing an extra `[r_oos, P]` score matrix by evaluating 2-point centered parameter finite differences $(\ln|\Psi(\theta + h v)| - \ln|\Psi(\theta - h v)|) / (2h)$. Both paths feed $j_{\mathrm{oos}}$ into the same 10-MAD winsorized variance estimator, non-finite rollback guard, and `geodesic_oos_guard` linearization.
- **Legacy subsample second derivative (`geodesic_full_batch_vjp = false`)**: CPU `WavefunctionCurveEvaluator::eval_d2_log_psi` differentiates analytical directional first derivatives $\langle \nabla \ln|\Psi(\theta \pm h u_1)|, v_2 \rangle$, while CUDA (and CPU's `eval_full_batch_d2_vjp`) uses forward-only 2-point / 4-point log-wavefunction finite differences.
- **Ring storage precision**: CPU stores ring slots in `FP64`; CUDA stores ring slots in `BF16` for `FP32`/`TF32` runs and `FP64` for `FP64` runs (auto-capped by `min(ring_vram_budget_gib, free_vram / 3)`).

---

## Configuration Reference (`optim.res.*`)

| Canonical Key | Aliases | Default | Valid Range | Description |
|---|---|---|---|---|
| `optim.res.k` | `K`, `rnc_order`, `use_geodesic` (`bool`) | `2` | `{1, 2}` | Geodesic Taylor order (`2` = 2nd-order geodesic step; `1` = 1st-order tangent step; `use_geodesic` maps `true -> 2`, `false -> 1`) |
| `optim.res.r` | `subsample_size` | `128` | `>= 1` | Subsampled walkers per step for cross-layer Woodbury QGT (clamped to `batch_size` at runtime) |
| `optim.res.h` | `H`, `ring_slots` | `1` | `[1, 64]` | Streaming Fisher ring history depth (`1` = single-step; `> 1` = multi-step ring) |
| `optim.res.ck_ekfac` | `centered_marginal_kfac` | `true` | `bool` | Bessel-centered Kronecker-marginal EKFAC (`CK-EKFAC`) |
| `optim.res.subsample_mode` | — | `"contiguous"` | `"contiguous"` (`"rotating"`), `"jittered_stratified"` (`"stratified"`) | Rotating contiguous walker slice `(step * r) % B` or stratified subsample |
| `optim.res.alpha` | — | `0.20` | `(0, 1]` | Empirical cross-layer QGT blend weight |
| `optim.res.damping` | — | `1e-3` (`1e-4` in `apply_res(H>1)`) | `> 0` | Initial curvature damping $\lambda_0$ |
| `optim.res.min_damping` | — | `5e-4` (`5e-5` in `apply_res(H>1)`) | `>= 0` | Adaptive damping floor |
| `optim.res.damping_mode` | — | `"adaptive"` | `"fixed"`, `"decay"`, `"spectral"`, `"variance"`, `"adaptive"` | Damping schedule mode |
| `optim.res.damping_decay` | — | `0.0` (`1.5` in `apply_res(H>1)`) | `>= 0` | Adaptive damping decay exponent |
| `optim.res.damping_delay` | — | `10000.0` | `> 0` | Adaptive damping delay horizon |
| `optim.res.l2_reg` | — | `0.0` | real | Additional diagonal $L_2$ curvature regularization added to `id_w` |
| `optim.res.use_ekfac` | — | `true` | `bool` | Enable EKFAC eigenbasis diagonal tracking (`false` falls back to KFAC diagonal) |
| `optim.res.ekfac_mode` | — | `"raw"` | `"raw"`, `"floor_kfac"`, `"trace_matched"` | EKFAC diagonal calibration mode (`raw` uses empirical eigenbasis squared-score EMA directly; default for `CK-EKFAC`) |
| `optim.res.use_pi_damping` | — | `true` | `bool` | Centered $\pi$-adjusted Kronecker cross-damping |
| `optim.res.cov_ema_decay` | — | `0.95` | `(0, 1]` | Kronecker factor EMA decay (`ekfac_ema_decay` also defaults to `0.95`, `(0, 1]`) |
| `optim.res.cov_update_every` | — | `5` | `>= 1` | Kronecker marginal EMA update cadence (updates every step during `cov_warmup_steps = 50`, valid `>= 0`) |
| `optim.res.eig_update_every` | — | `0` (auto) | `>= 0` | Eigenbasis refresh interval; `0` auto-selects `25` (`H = 1`) or `500` (`H > 1`), with cold-start refreshes at `{2, 4, 8, 16}` (plus `{32, 64, 128}` when `ck_ekfac = true`) while `t < eig_update_every` |
| `optim.res.momentum` | — | `0.92` | `[0, 1)` | Primal-space momentum $\mu$ (`momentum_init = 0.0`, `momentum_warmup = 200`, `momentum_gain_mode = "unit_ema"` in `{"unit_ema"|"unitema", "calibrated", "ema"}`, `constrain_momentum = true`, `anti_windup_factor = 1.0`) |
| `optim.res.norm_constraint` | — | `1e-3` | `>= 0` | Trust-region radius (`norm_constraint_min = 1e-3`, `norm_constraint_anneal_steps` / alias `norm_anneal_steps = 10000`) |
| `optim.res.use_oos_trust_region` | — | `true` | `bool` | Disjoint out-of-sample 10-MAD winsorized Fubini–Study trust region (`oos_subsample_size = 0` matches `r`; `oos_fs_scale = 2.2`, `> 0`) |
| `optim.res.disjoint_grad` | — | `false` | `bool` | Exclude QGT subsample walkers from gradient estimate (`weight_decay = 0.0`, `weight_decay_mode = "decoupled"`, `mean_score_weight = 0.0`) |
| `optim.res.ring_decay` | — | `0.95` | `(0, 1]` | Geometric age decay $\gamma$ across ring slots |
| `optim.res.ring_geodesic_sigma_fs` | — | `0.10` | `>= 0` | Fubini–Study distance Gaussian decay scale $\sigma_{\mathrm{FS}}$ (`0` disables smooth decay) |
| `optim.res.ring_reset_fs_norm` | — | `0.0` | `>= 0` | Hard ring flush FS-norm threshold when `ring_geodesic_sigma_fs == 0` |
| `optim.res.ring_vram_budget_gib` | — | `6.0` | `>= 0` | GPU ring VRAM budget cap (`min(budget, free_vram / 3)`) |
| `optim.res.geodesic_warmup_steps` | — | `100` | `>= 0` | Minimum optimization step before enabling the 2nd-order geodesic step (effective start: `max(warmup, 0)` with `geodesic_self_curvature = true`, `max(warmup, 1)` in cross-step polarized mode) |
| `optim.res.geodesic_max_ratio` | — | `0.5` | `>= 0` | Cap on geodesic acceleration relative to tangent step: $\|\tfrac{1}{2}\Delta_2\|_{F_{\mathrm{eff}}} \le \mathrm{max\_ratio} \cdot \|\Delta_1\|_{F_{\mathrm{eff}}}$ |
| `optim.res.geodesic_guard` | — | `true` | `bool` | Toggle absolute geodesic ESS/defect guard (`true` sets `min_ess = 0.85, max_defect = 0.5`; `false` sets both to `0.0`) |
| `optim.res.geodesic_full_batch_vjp` | — | `false` | `bool` | Estimate the 2nd-order curvature force across `B` walkers (or `geodesic_vjp_batch_size`) via a reverse-mode VJP, then solve through the full $H$-slot Woodbury $F_{\mathrm{eff}}$ inverse |
| `optim.res.geodesic_vjp_batch_size` | — | `0` | `>= 0` | Walker budget for full-batch VJP geodesic (`0` = full `batch_size`, `> 0` = `min(B, N)`) |
| `optim.res.geodesic_self_curvature` | — | `false` | `bool` | Use 2-point centered FD self-curvature $D^2 \ln|\Psi|[\Delta_1, \Delta_1]$ reusing cached $\ln|\Psi(\theta)|$ (2× fewer forward passes than 4-point cross-step FD, targeting the quadratic remainder of $\theta + \Delta_1 + \tfrac{1}{2}\Delta_2$) |
| `optim.res.geodesic_compare_tangent` | — | `false` | `bool` | Comparative tangent-vs-geodesic guard: compares $\Delta_1 + \tfrac{1}{2}\Delta_2$ against the 1st-order tangent step $\Delta_1$ on ESS and linearization defect, falling back to $\Delta_1$ if the geodesic degrades beyond tolerance (`def2 > 1.05 * def1 + 1e-3`, `ess2 < 0.95 * ess1`, or `ess2 < 0.5`) or fails absolute guard thresholds without improving over $\Delta_1$ |
| `optim.res.geodesic_oos_guard` | — | `false` | `bool` | Evaluate geodesic guard and `adaptive_fs_tr` metrics strictly on the disjoint OOS walker slice (avoids in-sample guard bias) |
| `optim.res.geodesic_clip_mad` | — | `5.0` | `>= 0` | Robust MAD winsorizing factor for per-walker second derivatives before centering/VJP when `geodesic_full_batch_vjp = true` (trades small tail bias for stability; `0` disables clipping) |
| `optim.res.geodesic_damping` | — | `0.0` | `>= 0` | Wiener nullspace regularization $\lambda_{\mathrm{geo}}$ on full-batch VJP geodesic solves ($w_j = m_j / (m_j + \lambda_{\mathrm{geo}})$, suppressing $P \gg B$ nullspace sampling noise; e.g., `0.1` with `geodesic_full_batch_vjp = true`) |
| `optim.res.geodesic_min_fs_norm` | — | `0.0` | `>= 0` | Skip the 2nd-order geodesic evaluation when $\max(\|\Delta_1\|_{F_{\mathrm{eff}}}, \|\Delta_1\|_{\mathrm{OOS}})$ is below this threshold |
| `optim.res.adaptive_fs_tr` | — | `false` | `bool` | Manifold-defect adaptive Fubini–Study trust region, identical update rule for `K = 1` and `K = 2` (`adaptive_fs_nc_min = 5e-4`, `adaptive_fs_nc_max = 2e-2`, `adaptive_fs_target_defect = 0.15`, `adaptive_fs_min_ess = 0.90`, `adaptive_fs_grow = 1.15`, `adaptive_fs_shrink = 0.70`) |

### Opt-In Full-Batch VJP Geodesic & Adaptive FS-TR Example

Example configuration enabling the opt-in full-batch VJP self-curvature geodesic, Wiener nullspace damping, disjoint OOS comparative guard, and adaptive FS trust region (e.g., for large-batch `B = 4096` or cold-start multi-reference runs):

```python
cfg = fc.FermiNetConfig.preset("n2")
cfg.apply_res(H=16, r=128, K=2, ck_ekfac=True)
cfg.set("optim.lr.rate", 0.10)
cfg.set("optim.lr.delay", 500.0)
cfg.set("optim.res.norm_constraint", 2.0e-3)
cfg.set("optim.res.geodesic_full_batch_vjp", True)
cfg.set("optim.res.geodesic_self_curvature", True)
cfg.set("optim.res.geodesic_compare_tangent", True)
cfg.set("optim.res.geodesic_oos_guard", True)
cfg.set("optim.res.geodesic_damping", 0.1)
cfg.set("optim.res.geodesic_warmup_steps", 35)
cfg.set("optim.res.adaptive_fs_tr", True)
cfg.set("optim.res.adaptive_fs_target_defect", 0.14)
cfg.set("optim.res.adaptive_fs_min_ess", 0.94)
```

> **Note**: All opt-in feature toggles (`geodesic_full_batch_vjp`, `geodesic_self_curvature`, `geodesic_compare_tangent`, `geodesic_oos_guard`, `adaptive_fs_tr`) default to `false` (and `geodesic_damping`, `geodesic_min_fs_norm`, `geodesic_vjp_batch_size` default to `0`), preserving default `RES` behavior when disabled. `geodesic_clip_mad` defaults to `5.0` and applies only when `geodesic_full_batch_vjp = true` (set to `0` to disable clipping). Note that `apply_res(H > 1)` sets `optim.lr.rate = 0.012` and `mcmc.steps = 5`; override `optim.lr.*` and `mcmc.steps` explicitly for cold-start or strongly correlated runs.

### Constraints & Checkpoints

- **Supported wavefunctions & objectives**: Real scalar ground-state and multi-state `optim.objective = "vmc"` (`NodusFormer`, `FiR-NodusFormer`, `Psiformer`, `FermiNet`, `LapNet`) without `basis_anchor` / `maxmin_anchor` / explicit symmetry penalties. Not supported with `optim.objective = "wqmc"`, `optim.objective = "vmc_overlap"`, or 2-component complex `spinor` wavefunctions.
- **Ring mutual exclusion**: `optim.res.h > 1` cannot be combined with `optim.round2.history_len > 0`.
- **Checkpoints (`.npz`)**: Bidirectional CPU ↔ GPU compatibility and cross-family migration (`res` ↔ `ekspring`, `H = 1` ↔ `H = 16`). Checkpoints persist `opt/ekspring_velocity`, `opt/ekspring_kfac_diag`, `opt/ekspring_diag_ema`, `opt/ekspring_ekfac_step`, `opt/ekspring_ck_mode`, and `opt/ekspring_adaptive_nc`. Transient Kronecker factor EMAs, eigenbases, and ring slot buffers (including the `m_diag` drift reference) are not serialized: after restore, the ring starts empty and lazily initializes its drift reference on the first step, incompatible uncentered ↔ centered EMAs are reset via `opt/ekspring_ck_mode`, and switching optimizer families queues 10 frozen-parameter curvature warmup steps by default (`optim.restore_warmup_steps = -1`).
