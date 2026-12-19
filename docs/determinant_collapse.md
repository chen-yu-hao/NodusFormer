# Determinant collapse in NodusFormer v2

This note describes the determinant-collapse failure mode seen in the S1/S2
NodusFormer-v2 presets with RES and the exact gauge and antithetic mitosis
safeguards implemented in `ferminet_cpp`.

## The mechanism

For one walker, write the single-state real multi-determinant wavefunction as

\[
 \Psi(R)=e^{J(R)}\sum_{k=1}^K s_k(R)\exp(\ell_k(R)+\alpha_k-\bar\alpha),
 \qquad \ell_k=\log|\det A_k|,
 \qquad \bar\alpha=\frac{1}{K}\sum_{j=1}^K\alpha_j.
\]

Away from a node, the signed responsibility of determinant `k` is

\[
 q_k(R)=\frac{s_k\exp(\ell_k+\alpha_k)}
 {\sum_j s_j\exp(\ell_j+\alpha_j)}.
\]

The score seen by the energy gradient on determinant-specific parameters
`theta_k` is `q_k O_k`, where `O_k = d log|det A_k| / d theta_k`. Consequently
the gradient of a weak determinant is `O(q_k)`, while its diagonal Fisher/QGT
contribution is `O(q_k^2)`. Once `ell_k + alpha_k` falls several log units
below the winner, both the gradient signal and the curvature vanish:
`(F_{kk} + lambda I)^{-1} g_k ~ (q_k / lambda) O_k -> 0`. Adam, KFAC, SR,
SPRING, and RES all share this absorbing boundary. Lowering the learning rate
only delays arrival at the boundary and cannot revive a dead branch.

The scale direction is amplified by electron count. Since

\[
 \det(sA_k)=s^{N_e}\det A_k,
\]

a 15% orbital RMS scale difference at `N_e=42` (Benzene) shifts a determinant
log amplitude by `42 log(1.15) = 5.87`, creating a roughly 354-fold amplitude
advantage before any orbital shape difference is learned.

## Safeguard 1: quotient out the exact scale gauge

`optim.det_gauge_recenter_every` computes a 20% symmetric trimmed batch mean
`bar_ell_k` (10% trimmed from each tail when `n >= 10`), anchors against the
cross-determinant median `m_bar = median_j(bar_ell_j)`, and forms
`delta_k = clamp(bar_ell_k - m_bar, -max_grow, max_shrink)` with

\[
 s_k=\exp(-\delta_k/N_e), \qquad
 A_k\leftarrow s_k A_k, \qquad
 \alpha_k\leftarrow\alpha_k+\delta_k-c.
\]

In pure-gauge mode (`det_log_weight_floor = 0`, outside zero-weight warmup):

* Downward shrinking (`delta_k > 0`, `s_k < 1`) allows up to `s_k >= 0.25`
  (`max_shrink = N_e log 4`) so positive scale outliers collapse immediately.
* Upward amplification (`delta_k < 0`, `s_k > 1`) is capped at
  `|log s_k| <= 0.08` per event and skipped completely (`delta_k = 0`) for
  already collapsed determinants (`bar_ell_k - m_bar < -4.0` or
  `alpha_k < median(alpha) - 5.0`), leaving them for mitosis.
* `det_log_weights` is zero-mean centered across the live determinant set
  `{k : bar_ell_k + alpha_k >= max_j(bar_ell_j + alpha_j) - 6.0}`.

Thus `det(s_k A_k)` shifts `ell_k` by `-delta_k` while `alpha_k` shifts by
`+delta_k - c`. Every determinant term acquires the same walker-independent
additive constant, leaving `Psi / ||Psi||`, `grad log|Psi|`, and the Laplacian
unchanged up to floating-point roundoff across both branches of
`A_k = A_{1e,k} + P_k V_k`.

The CUDA trainer transports all coupled state consistently across a gauge
recentering step (`theta'_b = c_b theta_b`):

* **Primary, EMA, and proximal anchor parameters (`mode = 0, 1`)**: scaled by
  `c_b`, with identical live-determinant zero-mean centering on
  `det_log_weights` when `floor == 0` (preserving `alpha - alpha_anchor` and
  EMA weight parity).
* **Contravariant velocities and `adam_ekspring` step moments (`mode = 2`)**:
  scaled by `c_b` (and `c_b^2` on `adam_ekspring` second moment `nu`), covering
  `ekspring` / `res`, `kspring`, `kfac`, and `spring`.
* **Covariant gradient moments and Fisher curvature**: standalone `adam` and
  `lamb` moments `(mu, nu)` scale by `(c_b^{-1}, c_b^{-2})` (`mode = -1, -2`);
  `spring` diagonal Fisher EMA and `Diagonal` / scalar-per-determinant blocks
  of `d_ekfac_diag_ema_` scale by `c_b^{-2}` (`mode = -2, -3`); joint
  Kronecker output factors `d_ema_g` on `orbital_1e` and `orbital_lr` undergo
  exact congruent rescaling `G'_{ij} = c_{i/M}^{-1} G_{ij} c_{j/M}^{-1}` with
  matching trace-ratio rescaling on their eigenbasis `d_ekfac_diag_ema_` slices,
  and per-determinant Kronecker `lowrank_v/{k}` factors `(A_k, G_k)` scale by
  `((s_k / c_{lr,k})^2, s_k^{-2})`.
* **Whitened RES ring, Round-2 history, and caches**: whenever
  `max_k |log s_k| > 1e-6` (including pure-gauge upward moves `<= 0.08`),
  cached Kronecker eigenbases/inverses are invalidated, the RES history ring
  and Round-2 history buffer are flushed, cached `last_raw_logdets_` are
  shifted by `-delta_k`, and forward/SE/MCMC sampler caches are evicted.

## Safeguard 2: antithetic determinant mitosis

When the batch mean responsibility satisfies `p_bar[k] < det_mitosis_min_prob`,
the trainer pairs dead slots 1-to-1 with the highest-responsibility healthy
parents (`p_bar[j] >= max(2.5 * min_prob, 1 / (2 K))`). It copies all
determinant-specific parameter blocks from parent `p` to child `d` and applies
a **per-column** orthogonal perturbation `dz_{:,m}` with opposite signs to the
active orbital projection (`orbital_lr` when `lowrank_rank > 0`, else
`orbital_1e`):

\[
 W_{p,:,m}\leftarrow \gamma (W_{:,m}-\Delta W_{:,m}), \qquad
 W_{d,:,m}\leftarrow \gamma (W_{:,m}+\Delta W_{:,m}), \qquad
 \langle \Delta W_{:,m},W_{:,m}\rangle=0, \qquad
 \|\Delta W_{:,m}\|_2=\epsilon\|W_{:,m}\|_2,
\]

where `gamma = (1 + eps^2)^{-1/2}` when `normalize_lowrank_heads=true` (exact
per-column norm-preserving rotation on the fixed-RMS sphere) and `gamma = 1`
otherwise. Per-column orthogonalization prevents large-norm core columns from
injecting disproportionate perturbation into diffuse valence columns while
guaranteeing equal parent/child norms and first-order cancellation in the sum
of determinants. Splitting `alpha_p = alpha_d = alpha_p(old) - log(2)` (followed
by gauge-invariant zero-mean centering of `alpha`) preserves the wavefunction,
gradient, and Laplacian up to `O(eps^2)` (plus the `O(p_min)` removal of the
replaced dead slot).

After mitosis:

* **EMA and anchor parameters (`mode = 1`)** receive the noiseless parent-to-child
  copy and `alpha - log(2)` split.
* **Velocities and first moments (`mode = 2`)** copy parent orbital/LR/envelope
  velocities symmetrically (`v_d <- v_p`, preserving center-of-mass momentum
  with zero relative kick) and zero `alpha_p` and `alpha_d` velocities.
* **Curvature and second moments (`mode = 3, 4`)**: `d_ekfac_diag_ema_` copies
  `d <- p` strictly on `Diagonal` parameter-space blocks (never overwriting
  joint `(Q_A x Q_G)` Kronecker eigenbasis columns on `orbital_1e`,
  `orbital_lr`, or Kronecker `lowrank_v`), while parameter-space diagonal
  Fisher / second-moment buffers (`spring`, `adam`, `lamb`, `adam_ekspring`
  `nu`) copy all per-determinant blocks.
* **Eigenbasis, ring, and caches**: Kronecker eigenbases/inverses are
  invalidated for immediate refresh on the next step, the RES ring and Round-2
  history are flushed, stale `last_raw_logdets_` diagnostics are cleared
  (`last_raw_logdets_batch_ = 0`), and forward/SE/MCMC caches are evicted.

Mitosis is a representation continuation step rather than an auxiliary penalty,
leaving the final variational VMC objective unchanged. It applies to
single-state real NodusFormer wavefunctions (`use_det_weights=true`, `K >= 2`).

## Optimizer schedule

For a cold start, either use `lifecycle_ekspring` or reproduce a conservative
early schedule before enabling a deep RES history:

* Begin with `H=1` and refresh the eigensystem every 25--50 steps.
* Keep early damping around `1e-3` (`min_damping=6e-4`) and bound early step
  size with `norm_constraint=2e-4`.
* Enable robust score/local-energy clipping (`c_o=8`, `c_e=6`) and
  CenteredShrink EKFAC (`tau=0.15`).
* Increase to `H=4` or `H=16` only after the early descent phase stabilizes;
  do not start a cold large-electron run with `H=16` and a 500-step stale
  eigensystem.

Validated anti-collapse profile for single-state real NodusFormer with RES:

```text
network.nodusformer.use_det_weights=true
optim.det_gauge_recenter_every=10
optim.det_log_weight_floor=0
optim.det_homeostat_floor=0
optim.det_mitosis_every=100
optim.det_mitosis_min_prob=0.005
optim.det_mitosis_noise=0.02
optim.det_mitosis_max_per_event=4
optim.det_mitosis_stop_step=45000
```

Optional cold-start RES overrides prior to ramping `optim.res.h`:

```text
optim.res.h=1
optim.res.eig_update_every=25
optim.res.damping=1e-3
optim.res.min_damping=6e-4
optim.res.norm_constraint=2e-4
optim.res.norm_constraint_min=2e-4
optim.res.norm_constraint_anneal_steps=1000
optim.robust.ps_clip=true
optim.robust.ps_clip_c_o=8
optim.robust.ps_clip_c_e=6
```

## Architecture options

`normalize_envelope_pi=true` removes a per-determinant envelope amplitude gauge
by RMS-normalizing envelope columns and projecting out the radial VJP; in that
case `recenter_det_gauge` scales `orbital_1e` by full `s_k` and `(orbital_lr,
lowrank_v)` by `sqrt(s_k)`. `normalize_lowrank_heads=true` RMS-normalizes
`orbital_lr` and `lowrank_v` per determinant; when used alone,
`recenter_det_gauge` scales `env_lr/pi` by full `s_k`. Enabling both
`normalize_envelope_pi=true` and `normalize_lowrank_heads=true` simultaneously
leaves no gauge-scalable factor in the `P_k V_k` low-rank branch, so
`recenter_det_gauge` cleanly declines to run (`plan.applied = false`).

## Validation

The CPU and CUDA regression suites cover:

* Exact FP64 and FP32 `recenter_det_gauge` invariance (`Psi / ||Psi||`,
  `grad log|Psi|`, `lap log|Psi|`), `mode=1` live-mean EMA/anchor centering
  parity, covariant/curvature buffer scaling (`c_b^{-1}`, `c_b^{-2}`), and
  clean refusal when both normalizers are enabled.
* Exact `eps=0` identity and `O(eps^2)` quadratic scaling of antithetic
  determinant mitosis, per-column orthogonality `<dz_{:,m}, W_{:,m}> = 0`,
  norm-preserving sphere rotation under `normalize_lowrank_heads`, symmetric
  `mode=2` velocity transport, `mode=3` Kronecker eigenbasis non-corruption,
  diagnostic cache invalidation, and CPU/GPU parity.
* `GpuKfacOptimizer` congruent `G' = D_R^{-1} G D_R^{-1}` and diagonal
  `c_b^{-2}` curvature transport, plus end-to-end `GpuTrainer` and CPU
  `Trainer` stability with `RES` (`ring_count() == 0` flush for
  `0 < max_log_s <= 0.08`, eigenbasis invalidation, and dead-det revival).
