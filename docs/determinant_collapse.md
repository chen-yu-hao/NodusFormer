# Determinant collapse in NodusFormer v2

This note describes the failure mode seen in the S1/S2 NodusFormer-v2
presets with RES and the safeguards implemented on the
`codex/determinant-anticollapse` branch.

## The mechanism

For one walker, write the real multi-determinant state as

\[
 \Psi(R)=e^{J(R)}\sum_{k=1}^K s_k(R)\exp(\ell_k(R)+\alpha_k),
 \qquad \ell_k=\log|\det A_k|.
\]

Away from a node, the responsibility of determinant `k` is

\[
 q_k(R)=\frac{s_k\exp(\ell_k+\alpha_k)}
 {\sum_j s_j\exp(\ell_j+\alpha_j)}.
\]

The score seen by the energy gradient is `q_k O_k`, where
`O_k = d log|det A_k| / d theta_k`. Consequently the gradient of a weak
determinant is `O(q_k)`, while its Fisher/QGT contribution is `O(q_k^2)`.
Once `ell_k + alpha_k` is several log units below the winner, both the
signal and the curvature vanish. Adam, KFAC, SR, and RES all then converge
to the same absorbing boundary. Lowering the learning rate changes when the
boundary is reached but cannot create a gradient at the boundary.

The scale direction is especially dangerous for large systems. Since

\[
 \det(sA_k)=s^{N_e}\det A_k,
\]

a 15% RMS scale difference at `N_e=42` changes a determinant log amplitude by
`42 log(1.15) = 5.87`. This is a roughly 354-fold amplitude advantage before
any shape difference is learned.

## Safeguard 1: quotient out the exact scale gauge

`det_gauge_recenter_every` uses a trimmed batch statistic
`delta_k = median/log-mean(ell_k) - median_k(ell_k)` and sets

\[
 s_k=\exp(-\delta_k/N_e), \qquad
 A_k\leftarrow s_k A_k, \qquad
 \alpha_k\leftarrow\alpha_k+\delta_k-c.
\]

Thus `det(A_k)` contributes `-delta_k` to its log amplitude and the
coefficient contributes `+delta_k`. Every determinant term changes by the
same constant `-c`, so `Psi`, `grad log|Psi|`, and the Laplacian are unchanged
up to floating-point roundoff. The parameter blocks are scaled consistently
across both branches of
`A_k = A_1e,k + P_k V_k`.

The implementation also transports velocity, anchor, EMA, and EKFAC state,
updates the cached log determinants, and invalidates the Slater cache. The
pure-gauge path caps upward amplification and leaves a determinant that is
already dead for mitosis. This avoids the unstable combination of a slow
gauge interval and an alpha-only homeostat.

## Safeguard 2: antithetic determinant mitosis

When the batch mean responsibility satisfies `p_bar[k] < min_prob`, the
trainer pairs the dead slot with a healthy parent. It copies the parent and
applies an orthogonal perturbation `z` with opposite signs,

\[
 W_p\leftarrow W-z, \qquad W_d\leftarrow W+z,
 \qquad \langle z,W\rangle=0.
\]

The two children have equal first-order scale and their first-order changes
cancel in the sum of determinants. With `alpha_p = alpha_d = alpha_p(old) -
log(2)`, the wavefunction changes only at `O(||z||^2)` while the dead slot
gets a distinct direction in parameter space. Velocity is cleared for the
new child, EMA/anchor state is copied, and the EKFAC diagonal is copied for
all determinant-specific parameter blocks. The RES history ring and sampler
cache are flushed after a split.

This is a continuation operation on the representation. It is not an
extra term in the final variational objective, so the final state remains a
variational NodusFormer wavefunction.

## Optimizer schedule

For a cold start, use the lifecycle schedule or reproduce its important
parts before enabling a long RES history.

* Begin with `H=1` and refresh the eigensystem every 25--50 steps.
* Keep the early damping around `1e-3` and use the SNR trust-region floor
  `nc_min=2e-4`, which limits the early OOS Fubini--Study step to about
  `0.031` on the Benzene setup.
* Enable robust score/local-energy clipping (`c_o=8`, `c_e=6`) and
  CenteredShrink EKFAC (`tau=0.15`).
* Increase to `H=4` only after the probe/descent phase. Do not start a fresh
  Benzene run with a cold `H=16` ring and a 500-step stale eigensystem.
* Give determinant coefficients, envelope scales, and low-rank projections
  their own damping multipliers. Do not rescue a dead determinant by
  repeatedly increasing only `alpha_k`.

For a direct RES(H=16) run, the following profile is the validated starting
point. It assumes a single-state real NodusFormer and `use_det_weights=true`.

```text
network.nodusformer.use_det_weights=true
optim.det_gauge_recenter_every=10
optim.det_mitosis_every=100
optim.det_mitosis_min_prob=0.005
optim.det_mitosis_noise=0.02
optim.det_mitosis_max_per_event=4
optim.det_mitosis_stop_step=45000
```

For a new cold RES run, use these additional early-step overrides, then
increase `optim.res.h` only after the first stable phase.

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

If mitosis fires repeatedly and the RES ring is flushed too often, increase
`det_mitosis_every` to 250 or 500 and align it with the eigensystem refresh.
The `det_weights_damping_mult=4` and `det_weights_wd=0.005` settings are a
reasonable second ablation. The alpha-only homeostat should remain disabled.

## Architecture options

`normalize_envelope_pi=true` removes a per-determinant envelope amplitude
gauge by RMS-normalizing the envelope columns and projecting its radial VJP
out. It is a low-risk complement to gauge recentering. Enabling
`normalize_lowrank_heads=true` removes another radial gauge, but enabling both
normalizers leaves no exact scale factor in the low-rank branch, so the gauge
recenter operation deliberately declines to run. Use the normalizers as an
ablation, or use `normalize_envelope_pi` together with the exact gauge and
mitosis profile.

An overlap penalty or a responsibility entropy barrier can be useful during
the first few hundred steps, but neither can revive a branch whose numerical
responsibility is already zero. Such penalties should be annealed to zero.
A more expensive research direction is a branchwise generalized eigenstep
for `H_{kl}=<D_k|H|D_l>` and `S_{kl}=<D_k|D_l>`, followed by ordinary natural
gradient updates of the nonlinear orbital network.

## Validation

The CUDA regression suite includes exact gauge tests and a mitosis test with
six determinants. It checks CPU/GPU parameter parity, exact invariance for
zero perturbation, and quadratic scaling for the antithetic perturbation.
The Benzene controlled run from the shared cold checkpoint reached
`16/16` active determinants, `K_eff=14.14`, and `raw_span=0.087` at step 500
with gauge(10)+mitosis(100). At step 1000 it remained at `15/16`,
`K_eff=12.48`, and `raw_span=0.083`. At step 2000 it reached `16/16`,
`K_eff=12.25`, and `raw_span=0.061`, while the unprotected RES(H=16) control
had already collapsed to one determinant by step 934. The current energy at
step 2000 was `-232.17238 Ha`. Its long-memory energy/variance EMA still
contained early-step history, so that EMA should be re-warmed before using it
for a long damping schedule.
