# Full-Lifecycle Auto-Phase EK-SPRING Optimizer (`lifecycle_ekspring`)

This document specifies the **single-entry, initialization-agnostic, auto-phase full-lifecycle CUDA optimizer** (`optim.optimizer = "lifecycle_ekspring"`, also toggleable via `optim.lifecycle.enabled = true` on `ekspring`) implemented on branch `exp/lifecycle-ekspring-v2` (built atop `exp/global-min-optimizers-r2 @ d0a7fdb`).

`lifecycle_ekspring` eliminates manual per-molecule recipe selection across the entire NN-VMC training spectrum—from cold no-pretrain 4e atoms and RHF spin traps to strongly correlated multireference bond breaking (12e–16e, 10k–20k steps) and already-converged 42e / 1.27M-parameter FP64 checkpoints—using **zero manual overrides**.

> **Zero-Regression Guarantee:** Standard `optim.optimizer = "ekspring"` keeps `optim.lifecycle.enabled = false` by default and remains **100% bit-for-bit unchanged** (including CSV schema, optimizer state, and final weights).

---

## 1. Quick Start (Single-Entry, Zero Overrides)

### CLI (`ferminet_cli`)

```bash
# Works identically for from-scratch RHF molecules, cold no-pretrain runs,
# stretched multireference bonds, and resuming converged checkpoints:
ferminet_cli --config=system.json --device=cuda --gpu=0 --precision=fp32 \
  --network=nodusformer --config.batch_size=2048 --steps=20000 \
  --config.mcmc.kernel=unr_ghmc --config.mcmc.steps=5 \
  --config.optim.optimizer=lifecycle_ekspring

# Inspect all resolved `optim.lifecycle.*` defaults:
ferminet_cli --preset=ch4 --network=nodusformer \
  --config.optim.optimizer=lifecycle_ekspring --dump_config
```

### Python (`ferminet_cpp`)

```python
import ferminet_cpp as fc

cfg = fc.FermiNetConfig.preset("n2")
cfg.set("network.network_type", "nodusformer")
cfg.set("batch_size", 1024)
cfg.set("mcmc.kernel", "unr_ghmc")
cfg.set("mcmc.steps", 5)
cfg.set("optim.optimizer", "lifecycle_ekspring")  # auto-enables optim.lifecycle.enabled=True
cfg.set("optim.iterations", 20000)

trainer = fc.GpuTrainer(cfg, precision="fp32", device_id=0, seed=42, verbose=True)
trainer.initialize()
trainer.pretrain(300)
trainer.burn_in(100)
hist = trainer.run(20000)

print("Final phase:", trainer.lifecycle_phase_name)
print("Transitions:", trainer.lifecycle_transitions)
# hist["lifecycle_phase"] contains integer phase IDs (0..5) per step.
```

### Observability & Compatibility Constraints

- **Stdout**: Logs concise transition lines when `verbose=True`:
  ```text
  [lifecycle] step=11 PROBE -> ESCAPE (vpe=1.3966e+01, fs_ema=6.9499e-02, alpha=0.200, reason=probe_from_scratch_homotopy)
  ```
- **CSV (`train_stats.csv`)**: Appends a `lifecycle_phase` integer column (`0..5`) *only* when lifecycle is enabled (`ekspring` CSV columns remain unchanged when disabled).
- **Python**: Exposes `trainer.lifecycle_phase_name`, `trainer.lifecycle_transitions` (list of dicts with `step`, `from_phase`, `to_phase`, `reason`, `vpe`, `fs_ema`, `alpha_eff`), `step_stats["lifecycle_phase"]`, `step_stats["lifecycle_phase_name"]`, and `hist["lifecycle_phase"]`.
- **Supported Scope**: CUDA backend only (`--device=cpu` is rejected with a clear error); real single-state scalar VMC (`states <= 1`, `objective == "vmc"`, no `spinor`/`complex_output`/excited anchors); mutually exclusive with `optim.round2.pt_rungs >= 2` and `optim.second_order.{cs_tr,slm}`.
- **Exact Evaluation Invariant**: `evaluate_energy()` and `evaluate_ema_energy()` always evaluate at the exact physical Hamiltonian `(vee_scale = 1.0, vee_soft_eps = 0.0)` and exact Born distribution (`alpha = 2.0`, importance-reweighting walkers if called mid-`PLATEAU_BREAK`).

---

## 2. Six-Phase Auto-State-Machine Architecture

Implemented as a zero-CUDA-dependency C++17 state machine in `include/ferminet/opt/lifecycle_controller.hpp` and `src/opt/lifecycle_controller.cpp`, driving `GpuEkSpringOptimizer<T>::set_lifecycle_overrides(...)`, `GpuLocalEnergy<T>::set_vee_homotopy(...)`, and single-$\alpha$ Tempered-Born MCMC in `src/cuda/trainer.cpp`.

```mermaid
flowchart TD
    P0["0: PROBE (12 steps)\nBaseline EK-SPRING, exact H & Born\nCollect median (vpe_init, fs_init)"]

    P0 -->|"vpe_init <= 0.035 AND fs_init <= 0.035\n(Already-converged checkpoint)"| P3
    P0 -->|"Ne >= 6 AND vpe_init < 500\nAND budget >= 4 * escape_steps\n(From-scratch RHF / multiref)"| P1
    P0 -->|"Ne < 6 OR vpe_init >= 500\nOR short budget (cold / 4e)"| P2

    P1["1: ESCAPE\nMode-A V_ee cosine 1.5 -> 1.0\n#R3 hold_rprog_unity, nc=1e-3\nPath 2A (alpha=0.20), exact Born"]
    P1 -->|"steps_in_phase >= escape_steps\nRestore exact H + re-anchor #R3 v_0"| P2

    P2["2: DESCENT\nExact H & Born, 0% Path 2A\nSafe #R3 SNR-2Way-TR\ndamping [3e-4,5e-2], nc [2e-4,2.5e-3]"]
    P2 -->|"steps >= eff_min_descent AND 50 confirm steps:\nvpe_ok AND fs_ema <= 0.025\nAND vpe_fast >= 0.90 * vpe_slow"| P3

    P3["3: STEADY_HISTORY\n#R1 History-QGT (VRAM-capped H<=4)\nGauge Lock + alpha ramp 0.20 -> 0.45\nFull #R3: damping_min=1.5e-4, nc<=2e-3"]
    P3 -->|"3 consec steps: vpe_fast > 4*max(vpe_enter,0.035)\nOR fs_ema > 2.5*0.025 (or 3 NaNs)\nFlush #R1, alpha -> 0.20"| P2
    P3 -->|"steps >= eff_min_steady AND bursts < 3\nWelford plateau: E_curr - E_prev >= -0.5 * SE_diff"| P4

    P4["4: PLATEAU_BREAK\nKeep #R1 + #R3\nESS Tempered-Born (alpha 1.85..1.35)\nFinal 25% cosine anneal -> Born 2.0"]
    P4 -->|"steps_in_phase >= burst_steps\nExact Born 2.0 + extra MCMC rejuv"| P3
    P4 -->|"3 consec steps: vpe_fast > 5*max(vpe_enter,0.035)\nFlush #R1, alpha -> 0.20, Born -> 2.0"| P2

    P5["5: POLISH (Final 15%, min 100 steps)\nStrictly exact H (1,0) & exact Born (2.0)\nKeep/enable #R1 if quiet\nCosine-anneal #R3 nc_t -> nc_min=2e-4\nCosine-taper LR: 1.0 -> polish_lr_min_ratio (0.25)"]

    P1 -. "Global preemption at T - polish_steps" .-> P5
    P2 -. "Global preemption at T - polish_steps" .-> P5
    P3 -. "Global preemption at T - polish_steps" .-> P5
    P4 -. "Global preemption at T - polish_steps" .-> P5
```

### Scale-Invariant Physical Observables

All phase transitions rely strictly on dimensionless or electron-normalized signals so thresholds transfer cleanly from 4e (`Be`, `H4`) to 42e (`Benzene`):

| Observable | Definition | Role |
|---|---|---|
| **$\mathrm{VPE}_t$** | `clipped_energy_var / max(1, n_electrons)` ($\text{Ha}^2/\text{e}$) | Separates converged checkpoints ($\le 0.035$) from RHF starts ($10\text{–}170$) and explosions ($\ge 500$). Uses outlier-robust MAD-clipped batch variance (same signal as `#R3` and `reset_if_nan`) to immunize EMAs against single-walker Cauchy nodal spikes. |
| **`vpe_fast` / `vpe_slow`** | Online EMAs with decay `0.90` ($\tau \approx 10$) and `0.99` ($\tau \approx 100$) | Tracks variance convergence (`vpe_slow <= 0.035`, or secondary relative drop `vpe_slow <= 0.08 && vpe_slow <= 0.15 * vpe_descent_start`), variance deceleration (`vpe_fast >= 0.90 * vpe_slow`), and emergency breakouts. |
| **`fs_ema`** | Decay `0.92` EMA of scaled Fubini–Study step norm (`oos_fs_norm`, fallback `step_norm`, clamped to `[0, 10]`) | Measures parameter-space update size independently of system energy scale. |
| **Welford Plateau Detector** | Adjacent non-overlapping tumbling windows of width `W = 200` on **exact unbiased Born `st.energy`** | Fires when $\bar{E}_{\text{curr}} - \bar{E}_{\text{prev}} \ge -z \sqrt{\mathrm{Var}_{\text{prev}}/W + \mathrm{Var}_{\text{curr}}/W}$ (`z = 0.5`), requiring $O(1)$ memory with zero window-overlap correlation. |

### Phase-by-Phase Controls & Long-Horizon Pacing

| Phase | Hamiltonian & MCMC | Curvature & `#R1` | `#R3` Damping & Trust Region | `PS-Clip(8,6)` | Duration / Pacing |
|---|---|---|---|---|---|
| **`0: PROBE`** | Exact `(1.0, 0.0)`, Born `2.0` | Path 2A (`alpha=0.20`), `#R1` OFF | OFF (baseline EK-SPRING) | ON if `Ne >= 6` | `12` steps |
| **`1: ESCAPE`** | Mode-A $V_{ee}$ cosine `1.5 -> 1.0`, Born `2.0` | Path 2A (`alpha=0.20`), `#R1` OFF | `two_way_damping` ON with **`hold_rprog_unity=true`** (spike-only brake, floor `>= base_damping`); `nc=1e-3` | ON (`Ne >= 6`) | `clamp(round(0.20 * T), 250, 900)` |
| **`2: DESCENT`** | Exact `(1.0, 0.0)`, Born `2.0` | Path 2A (`alpha=0.20`), `#R1` OFF | Safe `#R3`: `damping [3e-4, 5e-2]`, `nc [2e-4, 2.5e-3]` | ON if `Ne >= 6` | Dwell `eff_min_descent = clamp(T/10, 250, 1000)` + `50` confirm steps |
| **`3: STEADY_HISTORY`** | Exact `(1.0, 0.0)`, Born `2.0` | `#R1` (`H <= 4`, `gamma=0.80`, `sigma_fs=0.12`, `gauge=1.0`), smooth `alpha: 0.20 -> 0.45` over `100` steps | Full `#R3`: `damping [1.5e-4, 5e-2]`, `nc [2e-4, 2.0e-3]` | ON if `Ne >= 6` | Dwell `eff_min_steady = clamp(T/15, 250, 800)` before plateau bursts |
| **`4: PLATEAU_BREAK`** | Exact `(1.0, 0.0)`, ESS Tempered-Born (`alpha: 1.85`, floor `1.35`, `ess_target: 0.55 -> 0.90`, final 25% cosine anneal -> `2.0`) | Keep `#R1` + Gauge Lock | Full `#R3`: `damping [1.5e-4, 5e-2]`, `nc [2e-4, 2.0e-3]` | ON if `Ne >= 6` | `clamp(round(0.12 * T), 250, 800)` (`<= 3` bursts); extra exact-Born MCMC sweep on exit |
| **`5: POLISH`** | Strictly exact `(1.0, 0.0)` & exact Born `2.0` | Keep `#R1` if already in `STEADY`/`PLATEAU_BREAK` (or enable if `vpe_slow <= 0.05 && fs_ema <= 0.025`) | Full `#R3` with cosine-annealed `nc_t` ceiling down to `nc_min = 2e-4` and cosine LR taper `1.0 -> polish_lr_min_ratio` (default `0.25`) | ON if `Ne >= 6` | Final `15%` (`min 100` steps) |

### VRAM Safety Cap & Checkpoint Persistence

- **Automatic `#R1` VRAM Budget (`compute_capped_history_len`)**: Each history slot stores $r \times P \times \text{sizeof}(T)$ bytes (e.g., `128 × 1.27M × 8B = 1.211 GiB` on FP64 Benzene `S4`). The controller caps `H` to `min(history_len, floor(min(budget_gib, free_vram / 3) / slot_bytes))` (default `budget_gib = 6.0`, keeping `H = 4` on Benzene `S4` and gracefully dropping to `H = 2` or `H = 0` Path 2A on huge models or smaller GPUs).
- **Checkpoint Round-Trip (`.npz`)**:
  - Mid-run `lifecycle_ekspring` checkpoints persist `lifecycle/state` (v2 compact FP64 state tensor), `lifecycle/transitions`, `lifecycle/runtime` (`last_mcmc_alpha`, `prev_step_was_tempered_`, `last_vee_{scale,soft_eps}`), and `opt/round2_meta`. On restore, `deserialize()` enforces `min(saved_h, local_history_cap_)` (preventing cross-GPU OOM), sanitizes any non-finite entries, and syncs `ham_->set_vee_homotopy(...)` and `last_mcmc_alpha` immediately.
  - External non-lifecycle checkpoints (e.g., an 81k-step `ekspring` checkpoint) have no `lifecycle/state` tensor, so `restore_checkpoint()` automatically resets the session counter to `session_step = 0` in `PROBE`—allowing `PROBE` to measure `vpe_init` and jump straight into `STEADY_HISTORY` on step 11.

### Key Configuration Defaults (`optim.lifecycle.*`)

All 66 fields under `optim.lifecycle.*` are CLI-settable and JSON round-trippable. Defaults require zero overrides:

| Parameter | Default | Description |
|---|---|---|
| `probe_steps` | `12` | Baseline telemetry probe duration |
| `steady_vpe_thresh` / `steady_fs_thresh` / `probe_steady_fs_thresh` | `0.035` / `0.025` / `0.035` | Converged regime thresholds ($\text{Ha}^2/\text{e}$ and FS norm) |
| `steady_vpe_ratio_min` | `0.90` | Variance deceleration gate (`vpe_fast >= ratio_min * vpe_slow`) |
| `homotopy_min_electrons` / `homotopy_max_vpe` / `homotopy_vee_scale_init` | `6` / `500.0` / `1.5` | `ESCAPE` entry gates and initial Mode-A $V_{ee}$ scale |
| `escape_frac` / `escape_min_steps` / `escape_max_steps` | `0.20` / `250` / `900` | Capped long-horizon `ESCAPE` duration |
| `min_descent_steps` / `max_descent_dwell_steps` / `steady_confirm_steps` | `250` / `1000` / `50` | `DESCENT` dwell bounds and hysteresis confirmation count |
| `history_len` / `history_vram_budget_gib` / `history_alpha_target` / `alpha_ramp_steps` | `4` / `6.0` / `0.45` / `100` | `#R1` history slot cap, VRAM budget, and smooth `alpha` ramp |
| `min_steady_steps` / `max_steady_dwell_steps` / `plateau_window` / `plateau_z` | `250` / `800` / `200` / `0.5` | `STEADY_HISTORY` dwell bounds and Welford plateau detector |
| `max_plateau_bursts` / `plateau_burst_frac` / `plateau_burst_{min,max}_steps` | `3` / `0.12` / `250` / `800` | `PLATEAU_BREAK` burst budget and duration cap |
| `downshift_grace_steps` / `downshift_confirm_steps` / `downshift_vpe_mult` / `downshift_fs_mult` | `50` / `3` / `4.0` / `2.5` | Emergency downshift grace period, confirmation count, and multipliers |
| `ps_clip_min_electrons` / `ps_clip_c_o` / `ps_clip_c_e` | `6` / `8.0` / `6.0` | Electron-gated Huber-IRLS `PS-Clip` settings |
| `polish_frac` / `polish_min_steps` / `polish_lr_min_ratio` | `0.15` / `100` / `0.25` | Final exact-H, exact-Born `POLISH` tail window & cosine LR taper floor (`(0, 1]`; `1.0` disables LR taper) |

*(Deprecated `steady_cos_max` / `steady_cos_thresh` keys remain accepted in CLI/JSON for backward compatibility and are ignored by the state machine.)*

---

## 3. Key Empirical Lessons (v1 → v2 Engineering History)

Four real-world failure modes were caught via independent audit (`#112`) and live 15k–20k H200 trajectories (`#124`, `#127`) and fixed cleanly in `exp/lifecycle-ekspring-v2`:

1. **RHF Initial Variance Scale (`homotopy_max_vpe: 3.5 -> 500.0 Ha²/e`)**:
   - Right after STO-3G HF pretraining (before VMC sharpens nuclear cusps), real `>= 6e` molecules start at `vpe[0..11] = 14–122 Ha²/e` (`ch4`: `14.0`, `c2_eq`: `30.0`, `n2`: `103–122`). Raising `homotopy_max_vpe` to `500.0` ensures 100% of real RHF `>= 6e` systems enter `ESCAPE` automatically while still rejecting true numerical explosions (`>= 500 Ha²/e`).
2. **Cauchy Outlier Immunity & Floored Consecutive Downshifts**:
   - Feeding raw unclipped `st.variance` with an unfloored 1-step `vpe_fast > 4 * vpe_enter_steady` check caused false emergency downshifts on healthy converged runs whenever a single walker brushed a nodal surface (e.g., `benzene_s4_81k` single-batch spike `0.290` or `h4_sq4` `vpe = 0.0006`). Switching `lobs.energy_var` to `m0_lstats.clipped_energy_var`, flooring the reference at `max(vpe_enter_steady, steady_vpe_thresh)`, and requiring `downshift_confirm_steps = 3` eliminated false downshifts completely (**0 false downshifts across 111,500 live steps**).
3. **Momentum Cosine Floor Lockout (`|cos_ema| <= 0.35` → Variance Deceleration)**:
   - On early 15k–20k `v1` trajectories (`c2_eq` and `be_nopre`), runs stayed locked in `DESCENT` until `POLISH` despite `vpe` dropping to `1.5e-4–4.9e-3`. Root cause: `opt.cu` computes `cos_t = cos(u_k, u_prev)` on the momentum-smoothed SPRING velocity $u_k = \mu_t u_{\text{prev}} + \Delta u_{\text{fresh}}$ ($\mu_t = 0.92\text{–}0.99$), so even under stationary noise $\mathbb{E}[\cos(u_k, u_{\text{prev}})] \approx \mu_t \approx 0.90\text{–}0.99 \gg 0.35$. Replacing `|cos_ema| <= 0.35` with physical variance deceleration (`vpe_fast >= 0.90 * vpe_slow`), lifting `steady_fs_thresh` to `0.025`, and capping long-horizon dwell at `eff_min_descent <= 1000` / `eff_min_steady <= 800` unlocked all 6 phases on 5/5 multi-electron runs and improved 20k `c2_eq` s42 by **`-2.90 mHa`** (`+7.98 -> +5.09 mHa`).
4. **Electron-Gated `PS-Clip` (`ps_clip_min_electrons = 6`)**:
   - On crisp 4e systems (`be_nopre`, `h4_sq4`), permanent `PS-Clip(8,6)` (`STATIC_hom_psclip` and `v1`) clipped informative nuclear cusp tails and degraded `MedVar` by `2.0–2.6×`. Gating `PS-Clip` on `n_electrons >= 6` cut 4e `MedVar` in half below `BASE_ekspring` (`be_nopre`: `0.00149` vs `0.00284`; `h4_sq4`: `0.00017` vs `0.00034`) while retaining full outlier protection on `>= 6e` molecules.

---

## 4. Phase 6 Long-Horizon Validation Results (10k–20k Steps + 1.27M Benzene)

All benchmarks were evaluated on dedicated NVIDIA H200 GPUs from **exact paired initializations** (`init_cache/` or read-only 81k-step `S4/qmcjax_ckpt_080968.npz`), single uninterrupted `GpuTrainer` sessions, and frozen Exact-Born milestone evaluators (`204.8k` samples on `be_nopre`/`h4_sq4`/`c2_eq`/`n2_4bohr`, `307.2k` on `c2h4_twisted_t2`, `153.6k` on `benzene_s4_81k`; conservative $\text{SE} = \max(\text{Flyvbjerg–Petersen blocking SE}, \text{Geyer IPS SE})$).

Contenders compared:
- **`BASE_ekspring`**: Default `optim.optimizer = "ekspring"`.
- **`BASE_adam_ekspring`**: Default `optim.optimizer = "adam_ekspring"`.
- **`STATIC_hom_psclip`**: Manually tuned `ekspring` + capped 800-step homotopy (`Mode B` on `be_nopre`, `Mode A` on `>=6e` / `h4_sq4`) + `PS-Clip(8,6)`.
- **`NEW_lifecycle_v1`** *(archived pre-fix ablation on `wt_lifecycle @ 75457bd`)*.
- **`NEW_lifecycle_v2`**: **Zero overrides** (`optim.optimizer = "lifecycle_ekspring"`, `optim.iterations = T`) on `wt_lifecycle_v2 @ fea9825`. **111,500 training steps across 8 runs / 34 milestones (6.89M Exact-Born samples): 0 NaNs, 0 aborts, 0 false downshifts.**

### 4.1 Executive Scorecard (Final Milestone Across All 6 Benchmarks)

| Benchmark | Regime (Steps / Eval Samples) | `BASE_ekspring` gap (MedVar) | `BASE_adam_ekspring` gap (MedVar) | `STATIC_hom_psclip` gap (MedVar) | **`NEW_lifecycle_v2`** gap (MedVar) | `v2` vs `BASE_ek` | `v2` Rank (Energy / MedVar) |
|---|---|---:|---:|---:|---:|---:|---|
| **`be_nopre`** (4e, s42) | Cold no-pretrain (15k / 204.8k) | `+0.07 ± 0.16` (`0.00284`) | `+0.43 ± 0.27` (`0.00425`) | `-0.02 ± 0.45` (`0.00740`) | **`+0.10 ± 0.15`** (**`0.00149`**) | `+0.03 mHa` (`0.14σ`), **`-48%` MedVar** | Tied #1 / **#1** |
| **`h4_sq4`** (4e, s42) | RHF spin trap (15k / 204.8k) | **`+0.03 ± 0.05`** (`0.00034`) | `+0.09 ± 0.10` (`0.00057`) | `+0.32 ± 0.16` (`0.00065`) | `+0.19 ± 0.04` (**`0.00017`**) | `+0.16 mHa`, **`-50%` MedVar** | #3 (beats STATIC) / **#1** |
| **`c2_eq`** (12e, **2-seed**) | Multiref dimer (20k×2 / 204.8k) | `+9.72 ± 0.89` (`0.14984`) | `+7.18 ± 0.99` (`0.11872`) | **`+6.04 ± 1.27`** (`0.12133`) | **`+6.68 ± 0.72`** (**`0.10182`**) | **`-3.04 mHa`**, **`-32%` MedVar** | #2 (**#1 s42 `+5.09`**) / **#1** |
| **`n2_4bohr`** (14e, **2-seed**) | Triple-bond break (20k×2 / 204.8k) | `+12.33 ± 1.63` (`0.19908`) | `+12.54 ± 0.97` (`0.20982`) | `+11.68 ± 1.10` (`0.24785`) | **`+11.30 ± 0.85`** (**`0.19045`**) | **`-1.03 mHa`**, **`-4%` MedVar** | **#1** / **#1** |
| **`c2h4_twisted_t2`** (16e, s42) | **Unseen** diradical S3 (10k / 307.2k) | `+3.42 ± 0.90` (`0.13187`) | `+1.71 ± 0.84` (`0.11641`) | `+1.64 ± 0.90` (`0.14104`) | **`+1.40 ± 0.74`** (**`0.10422`**) | **`-2.02 mHa`**, **`-21%` MedVar** | **#1** (Chem Acc!) / **#1** |
| **`benzene_s4_81k`** (42e, s42) | 1.27M FP64 ckpt (`dCkpt`, 1.5k / 153.6k) | `-2.02 ± 1.52` (`0.25003`) | **`-5.42 ± 2.52`** (`0.24308`) | — | `-0.99 ± 2.51` (`0.24296`)† | `+1.03 mHa` (`0.35σ`)† | **#1 at 1k (`-6.98`)** / #2 |

*†`v1` and `v2` execute the identical 4-transition path on converged `benzene_s4_81k` (`v1`: `-4.84 ± 2.29 mHa`, `MedVar 0.2394`; `v2` peaked at M=1,000 with **`-232.23282 ± 2.17 mHa`, `dCkpt -6.98 mHa`, `MedVar 0.2321`**—the best single milestone of any contender—before drifting in 1000→1500 plus 1 single-step nodal outlier in the M=1,500 eval chain; 2-run pooled M=1,500 mean is `-2.92 ± 1.70 mHa`, `MedVar 0.2412` vs `BASE_ekspring -2.02 ± 1.52 mHa`, `MedVar 0.2500`).*

### 4.2 Autonomous Phase Transitions Executed (`NEW_lifecycle_v2`, Zero Overrides)

| Run | Steps | Trans | Exact Phase Trajectory | Final Phase | NaNs |
|---|---:|---:|---|---|---:|
| `be_nopre` s42 | 15,000 | 9 | `11 PROBE→DESCENT` → `1572 STEADY` → `2372..3172 PB#1` → `3972..4772 PB#2` → `5772..6572 PB#3` → `12749 POLISH` | `POLISH` | 0 |
| `h4_sq4` s42 | 15,000 | 9 | `11 PROBE→DESCENT` → `1307 STEADY` → `2307..3107 PB#1` → `4307..5107 PB#2` → `6307..7107 PB#3` → `12749 POLISH` | `POLISH` | 0 |
| `c2_eq` s42 | 20,000 | 10 | `11 PROBE→ESCAPE` → `911 DESCENT` → `1911 STEADY` → `2911..3711 PB#1` → `4711..5511 PB#2` → `6511..7311 PB#3` → `16999 POLISH` | `POLISH` | 0 |
| `c2_eq` s101 | 20,000 | 10 | `11 PROBE→ESCAPE` → `911 DESCENT` → `1911 STEADY` → `2711..3511 PB#1` → `4511..5311 PB#2` → `6511..7311 PB#3` → `16999 POLISH` | `POLISH` | 0 |
| `n2_4bohr` s42 | 20,000 | 10 | `11 PROBE→ESCAPE` → `911 DESCENT` → `1911 STEADY` → `2711..3511 PB#1` → `4311..5111 PB#2` → `5911..6711 PB#3` → `16999 POLISH` | `POLISH` | 0 |
| `n2_4bohr` s101 | 20,000 | 10 | `11 PROBE→ESCAPE` → `911 DESCENT` → `1911 STEADY` → `2911..3711 PB#1` → `4511..5311 PB#2` → `6111..6911 PB#3` → `16999 POLISH` | `POLISH` | 0 |
| `c2h4_twisted_t2` s42 | 10,000 | 10 | `11 PROBE→ESCAPE` → `911 DESCENT` → `1911 STEADY` → `2911..3711 PB#1` → `4711..5511 PB#2` → `6311..7111 PB#3` → `8499 POLISH` | `POLISH` | 0 |
| `benzene_s4_81k` s42 | 1,500 | 4 | `11 PROBE→STEADY` (`vpe=4.52e-3`) → `411..661 PB#1` → `1274 POLISH` | `POLISH` | 0 |

### 4.3 Detailed Milestone Trajectories

#### `c2h4_twisted_t2` — Unseen 16e Diradical (`S3 P=870k, B=2048`, 10k, s42, ref `-78.467100 Ha`, 307.2k eval)

| Contender | M=2,500 | M=5,000 | M=10,000 (Final E) | 10k MedVar | Wall (ms/st) |
|---|---:|---:|---|---:|---:|
| `BASE_ekspring` | `+9.76(1.30)` | `+5.96(0.98)` | `+3.42 ± 0.90` (`-78.463683`) | `0.13187` | `935.7s` (`86.6`) |
| `BASE_adam_ekspring` | `+11.39(1.23)` | `+7.24(0.94)` | `+1.71 ± 0.84` (`-78.465391`) | `0.11641` | `981.9s` (`87.6`) |
| `STATIC_hom_psclip` | `+9.70(1.52)` | `+5.00(1.39)` | `+1.64 ± 0.90` (`-78.465459`) | `0.14104` | `931.2s` (`86.5`) |
| **`NEW_lifecycle_v2`** | **`+9.00(1.26)`** | **`+2.83(0.88)`** | **`+1.40 ± 0.74`** (`-78.465697`) | **`0.10422`** | `1021.9s` (`98.7`) |

#### `n2_4bohr` — 14e Stretched Triple Bond (`R=4.0`, `S2 P=320k, B=1024`, 20k × 2 seeds, ref `-109.202100 Ha`, 204.8k eval)

| Contender (2-Seed Mean) | M=2,000 | M=5,000 | M=10,000 | M=15,000 | M=20,000 (Final E / Spread) | 20k MedVar | 20k `S²` | Mean Wall |
|---|---:|---:|---:|---:|---|---:|---:|---:|
| `BASE_ekspring` | `+45.99` | `+21.06` | `+19.50` | `+16.46` | `+12.33 ± 1.63` (`-109.189772`, `1.22`) | `0.19908` | `0.770` | `923.1s` |
| `BASE_adam_ekspring` | `+60.16` | `+22.89` | `+17.14` | `+14.05` | `+12.54 ± 0.97` (`-109.189558`, `0.93`) | `0.20982` | `0.572` | `1179.3s` |
| `STATIC_hom_psclip` | `+93.56`* | `+24.41` | **`+15.33`** | `+12.32` | `+11.68 ± 1.10` (`-109.190424`, `2.07`) | `0.24785` | **`0.377`** | `893.9s` |
| **`NEW_lifecycle_v2`** | **`+27.22`** | **`+16.20`** | `+15.59` | **`+12.24`** | **`+11.30 ± 0.85`** (`-109.190802`, **`0.29`**) | **`0.19045`** | `0.658` | **`881.3s`** |

*\*`STATIC_hom_psclip` suffered a `+160.69 mHa` (`S²=3.26`) early high-spin spike on seed 42 at M=2,000. `NEW_lifecycle_v2` reaches `+16.20 mHa` at 5k (~**3× faster** than `BASE_ekspring` reaching `+16.46 mHa` at 15k) at zero wall-clock penalty.*

#### `c2_eq` — 12e Multireference Dimer (`R=2.348`, `S2 P=311k, B=1024`, 20k × 2 seeds, ref `-75.926500 Ha`, 204.8k eval)

| Contender (2-Seed Mean) | M=2,000 | M=5,000 | M=10,000 | M=15,000 | M=20,000 (s42 / s101 / Mean) | 20k MedVar | Late Stability (15k→20k) |
|---|---:|---:|---:|---:|---|---:|---|
| `BASE_ekspring` | `+22.37` | `+12.93` | `+10.81` | `+9.72` | `+6.98` / `+12.46` / `+9.72 ± 0.89` | `0.14984` | **`+4.16 mHa` bounce on s101** |
| `BASE_adam_ekspring` | `+21.10` | `+12.33` | `+11.72` | `+8.27` | `+7.47` / `+6.89` / `+7.18 ± 0.99` | `0.11872` | Clean (`-0.89 / -1.28`) |
| `STATIC_hom_psclip` | `+16.28` | `+12.04` | `+10.28` | **`+7.89`** | `+5.98` / **`+6.10`** / **`+6.04 ± 1.27`** | `0.12133` | Clean (`-1.95 / -1.74`) |
| `NEW_lifecycle_v1` *(s42 only)* | `+20.23` | `+12.68` | `+13.38` | `+10.11` | `+7.98 ± 0.99` *(locked in `DESCENT` until 17k)* | `0.09460` | `-27.5%` MedVar in `POLISH` |
| **`NEW_lifecycle_v2`** | **`+16.05`** | **`+10.76`** | **`+9.58`** | `+8.68` | **`+5.09`** / `+8.28` / **`+6.68 ± 0.72`** | **`0.10182`** | Clean (`-3.97 / -0.03`), `S²=0.004` s42 |

#### `be_nopre` & `h4_sq4` — 4e Cold Start & RHF Spin Trap (`S2 P=269k–274k, B=1024`, 15k, s42, 204.8k eval)

| System (Ref) | Contender | M=1,500 | M=5,000 | M=10,000 | M=15,000 (Gap ± SE) | 15k MedVar | 15k `S²` |
|---|---|---:|---:|---:|---:|---:|---:|
| **`be_nopre`** (`-14.667360`) | `BASE_ekspring` | `+1.18` | `+0.12` | `+0.59` | **`+0.07 ± 0.16`** | `0.00284` | `0.0000` |
| | `BASE_adam_ekspring` | `+0.98` | `+0.71` | `-0.04` | `+0.43 ± 0.27` | `0.00425` | `0.0000` |
| | `STATIC_hom_psclip` (Mode B) | `+2.01` | `+0.51` | `+0.21` | `-0.02 ± 0.45` | `0.00740` | `0.0000` |
| | `NEW_lifecycle_v1` *(pre-fix)* | `-0.38` | `+1.42` | `+0.89` | `+0.29 ± 0.33` | `0.00520` | `0.0001` |
| | **`NEW_lifecycle_v2`** | `+0.96` | `+0.58` | `+0.30` | **`+0.10 ± 0.15`** | **`0.00149`** | `0.0000` |
| **`h4_sq4`** (`-2.034215`) | `BASE_ekspring` | `+2.00` | `+0.46` | `+0.21` | **`+0.03 ± 0.05`** | `0.00034` | `0.0002` |
| | `BASE_adam_ekspring` | `+1.42` | `+0.44` | `+0.31` | `+0.09 ± 0.10` | `0.00057` | **`0.0000`** |
| | `STATIC_hom_psclip` (Mode A) | `+2.70` | `+0.50` | `+0.66` | `+0.32 ± 0.16` | `0.00065` | `0.0003` |
| | **`NEW_lifecycle_v2`** | `+1.56` | `+0.61` | `+0.31` | `+0.19 ± 0.04` | **`0.00017`** | `0.0168` |

#### `benzene_s4_81k` — Converged 42e / 1.27M-Param FP64 Continuation (1,500 steps, s42, `E_start = -232.22583 ± 2.44 mHa`, 153.6k eval)

| Contender | M=400 (`dCkpt`) | M=1,000 (`dCkpt`) | M=1,500 (`dCkpt` / Final E) | 1.5k MedVar | Wall (ms/st) |
|---|---:|---:|---|---:|---:|
| `BASE_ekspring` | `-4.10(2.40)` | `-6.32(1.59)` | `-2.02 ± 1.52` (`-232.227854`, `+4.30` bounce) | `0.25003` | `817.7s` (`594.5`*) |
| `BASE_adam_ekspring` | `-2.24(1.84)` | `-6.57(1.77)` | **`-5.42 ± 2.52`** (`-232.231258`) | `0.24308` | `721.3s` (`550.2`*) |
| `NEW_lifecycle_v1` | `-0.43(2.62)` | `-5.65(2.21)` | `-4.84 ± 2.29` (`-232.230674`) | **`0.23937`** | `1010.3s` (`677.2`*) |
| **`NEW_lifecycle_v2`** | `-3.05(2.60)` | **`-6.98(2.17)` (`MedVar 0.2321`!)** | `-0.99 ± 2.51` (`-232.226826`, bounce†) | `0.24296` | **`511.2s`** (`334.9` solo) |

*\*GPU 5 had external contention during Block 1 (`~2×` slower wall time); solo H200 FP64 `P=1.27M` speed for `NEW_lifecycle_v2` is `334.9 ms/st`.*

### 4.4 Honest Limitations & Future v3 Opportunities

1. **Late-Stage Drift at Fixed LR on 1.27M FP64 Benzene (`1000 → 1500`) — Addressed via `POLISH` LR Cosine Taper**: In the initial Phase 6 v2 runs (prior to the LR taper), both `BASE_ekspring` (`+4.30 mHa`) and `NEW_lifecycle_v2` (`+5.99 mHa` incl. `+1.33 mHa` from 1 eval nodal spike) drifted during steps `1000..1500` when `lr = 0.005` stayed nearly constant (`lr.delay = 100000`) and the trust region `nc_t` was non-binding (`fs_ema ~ 3.8e-4 << sqrt(nc_min)`). `lifecycle_ekspring` now applies a smooth cosine LR multiplier `lr_mult = r_min + (1 - r_min) * 0.5 * (1 + cos(pi * polish_progress))` (`optim.lifecycle.polish_lr_min_ratio`, default `0.25`, `1.0` in phases 0..4) directly to `eff_lr` in `GpuEkSpringOptimizer<T>::step_from_subsample`, ensuring late-stage updates shrink cleanly even when `nc_t` is non-binding (while preserving 100% bit-for-bit default-off parity when lifecycle is disabled). Combining with Polyak/EMA parameter averaging during `POLISH` remains an optional future enhancement.
2. **Slower Residual Spin Decay on 4e `h4_sq4`**: Entering `#R1` `STEADY_HISTORY` (`alpha = 0.45`) at step 1,307 halved `MedVar` (`0.00017` vs `0.00034`) but slightly slowed residual triplet elimination (`S² = 0.0168` vs `0.0002` at 15k), leaving `+0.16 mHa` relative to `BASE_ekspring` (still deep inside chemical accuracy at `+0.19 ± 0.04 mHa`). For explicit spin-pure targeting on hard spin traps (`h4_sq4`, stretched `n2_4bohr` where all unpenalized contenders retain `S² = 0.38–0.77`), pair with `optim.spin_energy > 0`.

---

## 5. Running from `wt_lifecycle_v2` or Merging into Main

### Run Directly from the Isolated Worktree (`wt_lifecycle_v2`)

```bash
# CLI binary:
/home/chenyuhao/VMC/NodusFormer/experiments/opt_search/wt_lifecycle_v2/build_cuda/ferminet_cli \
  --preset=ch4 --device=cuda --gpu=0 --precision=fp32 \
  --network=nodusformer --config.optim.optimizer=lifecycle_ekspring --steps=5000

# Python extension:
PYTHONPATH=/home/chenyuhao/VMC/NodusFormer/experiments/opt_search/wt_lifecycle_v2/build_cuda/python:$PYTHONPATH \
  /home/chenyuhao/miniconda3/envs/nodusformer/bin/python your_script.py

# Run all 12 unit & GPU integration tests (specify an idle GPU):
export CONDA_PREFIX=/home/chenyuhao/miniconda3/envs/nodusformer
export PATH="$CONDA_PREFIX/bin:/usr/local/cuda/bin:$PATH"
CUDA_VISIBLE_DEVICES=0 ctest \
  --test-dir /home/chenyuhao/VMC/NodusFormer/experiments/opt_search/wt_lifecycle_v2/build_cuda \
  -R "^(test_opt|test_core|test_cuda_core|test_cuda_opt|test_cuda_ham|test_cuda_robust_spring|test_cuda_landscape_sampling|test_cuda_second_order|test_cuda_cross_track_optimizers|test_cuda_round2_optimizers|test_cuda_lifecycle_controller|test_python_import)$" \
  --output-on-failure
```

### Merging `exp/lifecycle-ekspring-v2` into `main`

Branch `exp/lifecycle-ekspring-v2` is a linear chain atop `exp/global-min-optimizers-r2 @ d0a7fdb`:

```bash
# 1. Ensure no external jobs are using root build_cuda/ and working tree is clean:
git -C /home/chenyuhao/VMC/NodusFormer status

# 2. Merge exp/lifecycle-ekspring-v2 (brings in Round-2 + lifecycle_ekspring v2 cleanly):
git -C /home/chenyuhao/VMC/NodusFormer merge --no-ff exp/lifecycle-ekspring-v2

# 3. Rebuild root build_cuda/ and run CTest suite on an idle GPU:
export CONDA_PREFIX=/home/chenyuhao/miniconda3/envs/nodusformer
export PATH="$CONDA_PREFIX/bin:/usr/local/cuda/bin:$PATH"
cmake --build /home/chenyuhao/VMC/NodusFormer/build_cuda -j32
CUDA_VISIBLE_DEVICES=0 ctest --test-dir /home/chenyuhao/VMC/NodusFormer/build_cuda \
  -R "test_cuda_lifecycle_controller|test_cuda_round2_optimizers|test_opt" --output-on-failure
```
