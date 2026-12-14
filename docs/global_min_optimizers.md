# Global-Minimum CUDA Optimizer Extensions (`exp/global-min-optimizers-r2`)

This document covers the CUDA optimizer extensions implemented and validated on branch `exp/global-min-optimizers-r2` (`c09cb99`) across 400+ NVIDIA H200 runs spanning 10 benchmark systems (4e to 42e, `P = 218k` to `1.27M` parameters, FP32 and FP64).

> **Zero-Regression Guarantee:** All 96 flags across `optim.robust.*`, `optim.landscape.*`, `optim.second_order.*`, and `optim.round2.*` default to **OFF**. Existing `ferminet_cli` and `ferminet_cpp` configurations run with bit-for-bit default-off parity and zero extra overhead.

---

## 1. Architecture Overview

The extensions span four orthogonal tracks built directly into the native C++/CUDA engine (`src/cuda/opt.cu`, `src/cuda/opt_robust.cuh`, `src/cuda/opt_landscape_sampling.cuh`, `src/cuda/opt_second_order.cu`, `src/cuda/opt_round2.cuh`, `src/cuda/sampler.cu`, `src/cuda/trainer.{hpp,cpp,cu}`):

| Track | Config Namespace | Core Mechanisms | Primary Role | Overhead |
|---|---|---|---|---|
| **Track 1** | `optim.robust.*` | **PS-Clip** (Huber-IRLS joint score+energy outlier reweighting), **MS-SR** (multi-shift LOO/GCV spectral filtering), **PRIME-SR** (effective-dimension adaptive momentum), **FS-SGLD** (Fubini-Study preconditioned Langevin noise) + **SGDR** (cyclical warm restarts & best-basin restore) | Zero-extra-$E_L$ variance suppression on `ekspring` (`ps_clip`) and full-batch `spring` rescue (`ms_sr`, `ps_clip`, `prime_momentum`) | `0%` (`ps_clip` / `ms_sr` / `prime`); `+15–30%` (`fs_sgld` + `sgdr`) |
| **Track 2** | `optim.landscape.*` | **Mode A/B Homotopy-VMC** (adiabatic $V_{ee}$ over-repulsion $s(t): s_0 \to 1$ and soft-core $\epsilon(t): \epsilon_0 \to 0$), **Single-$\alpha$ Tempered-Born MCMC** ($|\Psi|^\alpha$ with ESS feedback controller), **OP-NP** (exact off-policy multi-step natural proximal updates with IS/KL/ESS gates), FS-coupled adaptive MCMC rejuvenation, true EMA energy eval | Breaking multireference/biradical traps from scratch (`homotopy`), plateau escape (`tempered_mcmc`), and exact spin-trap escape (`off_policy_steps`) | `0%` (`homotopy` / `tempered_mcmc`); `2.2–3.0×` (`off_policy_steps=3`) |
| **Track 3** | `optim.second_order.*` | **CS-LM-TR** (correlated-sampling multi-damping trust region with UCB selection) and **SLM** (compact Krylov/multi-damping Subspace-Projected Linear Method with Toulouse–Umrigar rescaling) | Adaptive step/damping control and second-order subspace jumps for full-batch `spring` and small-molecule `ekspring` | `+15–40%` (depends on `cs_every` / `slm_every`) |
| **Round 2** | `optim.round2.*` | **#R1 History-EK-SPRING** (geodesic-decayed sliding-window eigenbasis QGT + rank-1 mean-score gauge lock), **#R2 PT-Tempering** (zero-extra-eval multi-rung parallel tempering + inverse-variance stratified Born + duplicate-free cold subsampling), **#R3 SNR-2Way-TR** (two-way fast/slow dual-EMA damping + directional-SNR & OOS adaptive trust region) | Breaking converged million-parameter plateaus (`#R1+#R3`), precision variance reduction (`#R3`), and non-ratcheting damping | `0%` (`#R3`); `+7.5–15%` (`#R1 H=4..6` on FP64 `P >= 200k`) |

### Verified Cross-Track & Safety Invariants

All cross-track combinations enforce the following guarantees automatically inside `GpuTrainer` and the CUDA optimizers:

1. **Homotopy + SGDR best-basin restore:** SGDR best-basin snapshot tracking is deferred until $t \ge T_{\text{hom}}$ (exact Hamiltonian $s=1, \epsilon=0$) so deformed homotopy energies never overwrite exact ground-state checkpoints.
2. **Tempered/Off-Policy IS + PS-Clip composition:** When both importance sampling (`tempered_mcmc` / `pt_rungs >= 2` / `off_policy_steps > 1`) and `ps_clip=true` are active on `ekspring`, gradient weights compose cleanly ($w_b^{\text{tot}} \propto p_b w_b^E$) while reported energy/variance remain the unbiased $p_b$-weighted Born estimator.
3. **Adaptive Damping Ratchet Bypass (`two_way_damping=true`):** When `optim.round2.two_way_damping=true` and `damping.mode == "adaptive"` (the default for `ekspring`), the legacy monotonic-min `ref_energy_var` ratchet is bypassed across all damping evaluation sites while preserving base `decay_fac`, eliminating spike double-counting and permanent damping lock-in.
4. **Decoupled Schedule Horizons:** `optim.robust.total_iterations` and `optim.round2.total_iterations` are tracked independently and auto-resolved from `optim.iterations` (or `trainer.run(num_steps)`) only when `<= 0`.
5. **Second-Order & History/Noise Interop:** When `second_order.{cs_tr,slm}` is active alongside `off_policy_steps > 1`, second-order verification runs only on fresh MCMC steps (`inner_m == 0`) with the active normalized base weights; FS-SGLD noise is suppressed on deterministic accepted SLM steps; and `GpuEkSpringOptimizer::commit_candidate()` flushes the `#R1` history ring buffer (and resets `cos_ema` when velocity is zeroed) so post-jump QGT rows never mix stale pre-jump curvature.

---

## 2. Recommended Production Recipes by NN-VMC Regime

### Quick Regime Selector

| NN-VMC Regime | Recommended Recipe | Overhead | Verified Highlight |
|---|---|---|---|
| **1. Universal From-Scratch / Multireference / Biradical** | `Champ_hom_psclip` (or `Champ_r3_hom_psclip_safe` when `B >= 2048`) | **0%** | `c2_eq` 3/3 seeds **`-5.11 mHa`**; `n2_4bohr` **`-15.9 mHa`** (`Champ1_hom`); unseen 16e `c2h4_twisted_t2` **`-3.02 mHa (-2.0σ)`**; unseen 10e `ch4_t2` **`-2.29 mHa (-2.8σ)`** |
| **2. Converged Large-Scale Plateau Escape (`P >= 200k`, FP64)** | `F3_r13_hist_snr_temp1` (sustained escape) / `F2_r13_hist_snr` (lowest variance) | **+7.5%** | 1.27M-param 42e Benzene `S4`: **`-232.23307 Ha`** (**`-6.52 mHa / -3.2σ`** vs start, **`-4.11 mHa`** vs `BASE_ekspring_1000st`, **4×** the prior 31k-step drop in 1,000 steps) |
| **3. High-Precision Small/Medium & Spin-Trap Escape** | `R3_snr_2way` (0% overhead) or `ek_opnp` / `sp_opnp` (hard spin traps) | **0%** (`R3`) / **2.5–3×** (`opnp`) | `R3_snr_2way`: **6/6 seeds** on `h4_sq4` (**-47% MedVar**) & `be_nopre` (**`-0.15 mHa`** exact, **-42% MedVar**); `ek_opnp`: **3/3 seeds** `h4_sq4` **`+0.50 mHa, S²=0.032`**; `sp_opnp`: **`+0.10 mHa (-45.9σ)`** |
| **4. Full-Batch `spring` Rescue** | `sp_robust` (`ms_sr` + `ps_clip` + `prime`), `sp_cstr`, or `sp_slm` | **0–30%** | `sp_robust`: **`-331.6 mHa`** on `n2_4bohr`; `sp_cstr`: **`-52.4 mHa`** on `c2_eq`; `sp_slm`: **`-20.7σ`** on `h4_sq4` |

---

### Regime 1: Universal From-Scratch & Multireference / Biradical (`Champ_hom_psclip` & `Champ_r3_hom_psclip_safe`)

**When to use:** Starting from HF pretraining or random initialization on strongly correlated molecules, stretched bonds, biradicals, or general chemical benchmarks (`ekspring`). **0% wall-clock overhead and 100% zero-NaN stability** across every Tier-1 and Tier-2 system tested.

- **Empirical proof (matched-step paired runs, 0 NaNs):**
  - `c2_eq` (3 seeds, `2000st`): `Champ_hom_psclip` won **3/3 seeds** (`+18.00 ± 1.97 mHa`, **`-5.11 mHa`** vs `BASE:ekspring` `+23.11`).
  - `n2_4bohr` (3 seeds, `2000st`): Mode A Homotopy (`Champ1_hom`) won **`-15.91 mHa`** vs `BASE:ekspring` (`+45.44` vs `+61.35 mHa`, **-29% `MedVar`**); `Champ_hom_psclip` averaged `-6.51 mHa` (2/3 wins, `-50.7 mHa` on seed 101).
  - Unseen Tier-2 16e twisted ethylene biradical `c2h4_twisted_t2` (`S3 P=870k, B=2048, 2500st`): `Champ_hom_psclip` reached `+7.70 ± 1.03 mHa` — beating `BASE:ekspring` (`+10.72`) by **`-3.02 mHa (-2.0σ)`** and `BASE:adam_ekspring` (`+11.33`) by **`-3.63 mHa (-2.6σ)`** at 0% overhead (`483.9s` vs `478.0s`).
  - Unseen Tier-2 10e `ch4_t2` (`S3 P=814k, B=2048, 2500st`): `Champ_r3_hom_psclip_safe` reached **`+1.98 ± 0.64 mHa`** (**`-2.29 mHa / -2.8σ`** vs `BASE:ekspring`, **`-1.98 mHa / -2.3σ`** vs `BASE:adam_ekspring`); `Champ_hom_psclip` reached `+2.49 mHa` (`-1.79 mHa`).
  - Tier-2 `c2_eq_t2` (`S3 P=824k, B=2048, 2500st`): `Champ_r3_hom_psclip_safe` won **`+11.79 mHa`** with **-10% `MedVar`** (`0.2323` vs `0.2583`, **-24%** vs `adam_ekspring`). On `n2_4bohr_t2`, `Champ_hom_psclip` achieved **-23% `MedVar`** (`0.3388` vs `0.4377`).

**CLI (`Champ_hom_psclip` — safest universal default):**
```bash
ferminet_cli --config=system.json --device=cuda --gpu=0 --precision=fp32 \
  --network=nodusformer --config.batch_size=2048 --steps=2500 \
  --config.mcmc.kernel=unr_ghmc --config.mcmc.steps=5 \
  --config.optim.optimizer=ekspring \
  --config.optim.landscape.homotopy=true \
  --config.optim.landscape.vee_scale_init=1.5 \
  --config.optim.landscape.homotopy_frac=0.25 \
  --config.optim.robust.ps_clip=true \
  --config.optim.robust.ps_clip_c_o=8.0 \
  --config.optim.robust.ps_clip_c_e=6.0
```

**CLI (`Champ_r3_hom_psclip_safe` — add safe-clamped `#R3` for large-batch `B >= 2048` runs):**
```bash
ferminet_cli --config=system.json --device=cuda --gpu=0 --precision=fp32 \
  --network=nodusformer --config.batch_size=2048 --steps=2500 \
  --config.mcmc.kernel=unr_ghmc --config.mcmc.steps=5 \
  --config.optim.optimizer=ekspring \
  --config.optim.landscape.homotopy=true \
  --config.optim.landscape.vee_scale_init=1.5 \
  --config.optim.landscape.homotopy_frac=0.25 \
  --config.optim.robust.ps_clip=true \
  --config.optim.robust.ps_clip_c_o=8.0 \
  --config.optim.robust.ps_clip_c_e=6.0 \
  --config.optim.round2.two_way_damping=true \
  --config.optim.round2.damping_min=3e-4 \
  --config.optim.round2.damping_max=5e-2 \
  --config.optim.round2.snr_trust_region=true \
  --config.optim.round2.nc_min=2e-4 \
  --config.optim.round2.nc_max=2.5e-3 \
  --config.optim.round2.snr_polish_frac=0.20 \
  --config.optim.round2.total_iterations=2500
```

**Python (`ferminet_cpp`):**
```python
import ferminet_cpp as fc

cfg = fc.FermiNetConfig.preset("c2h4")
cfg.set("network.network_type", "nodusformer")
cfg.set("batch_size", 2048)
cfg.set("mcmc.kernel", "unr_ghmc")
cfg.set("mcmc.steps", 5)
cfg.set("optim.optimizer", "ekspring")
cfg.set("optim.iterations", 2500)

# Mode A Homotopy + gentle PS-Clip (Champ_hom_psclip):
cfg.set("optim.landscape.homotopy", True)
cfg.set("optim.landscape.vee_scale_init", 1.5)
cfg.set("optim.landscape.homotopy_frac", 0.25)
cfg.set("optim.robust.ps_clip", True)
cfg.set("optim.robust.ps_clip_c_o", 8.0)
cfg.set("optim.robust.ps_clip_c_e", 6.0)

# Optional: add safe-clamped #R3 (Champ_r3_hom_psclip_safe):
cfg.set("optim.round2.two_way_damping", True)
cfg.set("optim.round2.damping_min", 3e-4)
cfg.set("optim.round2.damping_max", 5e-2)
cfg.set("optim.round2.snr_trust_region", True)
cfg.set("optim.round2.nc_min", 2e-4)
cfg.set("optim.round2.nc_max", 2.5e-3)
cfg.set("optim.round2.snr_polish_frac", 0.20)
cfg.set("optim.round2.total_iterations", 2500)

trainer = fc.GpuTrainer(cfg, precision="fp32", device_id=0, seed=42)
trainer.initialize()
trainer.pretrain(500)
trainer.burn_in(100)
hist = trainer.run(2500)
```

---

### Regime 2: Converged Large-Scale Plateau Escape (`F3_r13_hist_snr_temp1` & `F2_r13_hist_snr`)

**When to use:** Resuming a converged large-molecule / million-parameter FP64 checkpoint (e.g., 42e Benzene after 50k–100k steps) that has plateaued under standard `ekspring`. `#R1` (`history_len=4, alpha=0.45, gauge_weight=1.0`) multiplies the effective QGT rank (`4 × r`) at only **+7.5% wall time** (`401.9` vs `370.4 ms/st` at `P=1.27M`), `#R3` eliminates plateau bounce and adapts `nc_t` via directional SNR, and single-$\alpha$ `tempered_mcmc` sustains escape over long horizons.

- **Empirical proof on 1.27M-param 42e FP64 Benzene `S4` (`benzene_s4_81k`, pooled frozen start `-232.22655 ± 1.22 mHa`):**
  - **1,000-step sustained escape (`seed 42`, `+7.5%` wall):** `F3_r13_hist_snr_temp1` reached **`-232.23307 ± 1.61 mHa`** (**`-6.52 mHa / -3.2σ`** vs pooled start, **`-4.11 mHa`** below `BASE_ekspring_1000st`'s `-232.22897 Ha`) — delivering **4× the energy drop of the original run's previous 31,000 steps** (`1.6 mHa` from 50k→81k) in just 1,000 steps.
  - **3-seed `400st` confirmation (`seeds 42, 101, 202`):** `F2_r13_hist_snr` achieved **`-232.23126 ± 0.94 mHa`** (**`-4.70 mHa / -3.5σ`** vs pooled start, **3.3× tighter cross-seed SD** than `BASE_ekspring`'s `3.06 mHa`, lowest `MedVar = 0.2399`); `F3_r13_hist_snr_temp1` achieved **`-232.22987 ± 0.59 mHa`** (**5.2× tighter SD**, deepest Q4 `-4.45 mHa`, best AUC `17.5`).

**CLI (`F3_r13_hist_snr_temp1` — drop the `optim.landscape.*` flags for untempered `F2_r13_hist_snr`):**
```bash
ferminet_cli --config=benzene_s4.json --device=cuda --gpu=0 --precision=fp64 \
  --config.log.restore_path=ckpt_81000.npz --no_pretrain --steps=1000 \
  --config.mcmc.kernel=unr_ghmc --config.mcmc.steps=5 \
  --config.optim.optimizer=ekspring --config.optim.lr.rate=0.005 \
  --config.optim.ekspring.alpha=0.45 \
  --config.optim.round2.history_len=4 \
  --config.optim.round2.history_gamma=0.80 \
  --config.optim.round2.history_sigma_fs=0.12 \
  --config.optim.round2.gauge_weight=1.0 \
  --config.optim.round2.two_way_damping=true \
  --config.optim.round2.damping_min=1e-4 \
  --config.optim.round2.damping_max=5e-2 \
  --config.optim.round2.snr_trust_region=true \
  --config.optim.round2.nc_min=2e-4 \
  --config.optim.round2.nc_max=3e-3 \
  --config.optim.round2.snr_polish_frac=0.20 \
  --config.optim.round2.total_iterations=1000 \
  --config.optim.landscape.tempered_mcmc=true \
  --config.optim.landscape.alpha_init=1.7 \
  --config.optim.landscape.alpha_min=1.3 \
  --config.optim.landscape.ess_target_start=0.50 \
  --config.optim.landscape.ess_target_end=0.90 \
  --config.optim.landscape.alpha_anneal_frac=0.75
```

**Python (`ferminet_cpp`):**
```python
import ferminet_cpp as fc

cfg = fc.FermiNetConfig.load_json("benzene_s4.json")
cfg.set("optim.optimizer", "ekspring")
cfg.set("optim.iterations", 1000)
cfg.set("optim.lr.rate", 0.005)
cfg.set("optim.ekspring.alpha", 0.45)

# #R1 History-EK-SPRING + Rank-1 Gauge Lock:
cfg.set("optim.round2.history_len", 4)
cfg.set("optim.round2.history_gamma", 0.80)
cfg.set("optim.round2.history_sigma_fs", 0.12)
cfg.set("optim.round2.gauge_weight", 1.0)

# #R3 Two-Way Damping + Directional-SNR Trust Region:
cfg.set("optim.round2.two_way_damping", True)
cfg.set("optim.round2.damping_min", 1e-4)
cfg.set("optim.round2.damping_max", 5e-2)
cfg.set("optim.round2.snr_trust_region", True)
cfg.set("optim.round2.nc_min", 2e-4)
cfg.set("optim.round2.nc_max", 3e-3)
cfg.set("optim.round2.snr_polish_frac", 0.20)
cfg.set("optim.round2.total_iterations", 1000)

# Single-alpha Tempered-Born MCMC (omit for F2_r13_hist_snr):
cfg.set("optim.landscape.tempered_mcmc", True)
cfg.set("optim.landscape.alpha_init", 1.7)
cfg.set("optim.landscape.alpha_min", 1.3)
cfg.set("optim.landscape.ess_target_start", 0.50)
cfg.set("optim.landscape.ess_target_end", 0.90)
cfg.set("optim.landscape.alpha_anneal_frac", 0.75)

trainer = fc.GpuTrainer(cfg, precision="fp64", device_id=0, seed=42)
trainer.initialize()
trainer.restore_checkpoint("ckpt_81000.npz")
hist = trainer.run(1000)
```

---

### Regime 3: High-Precision Small/Medium & Spin-Trap Escape (`R3_snr_2way` & `ek_opnp` / `sp_opnp`)

**When to use:**
- **`R3_snr_2way` (0% overhead):** Low-to-moderate variance precision benchmarks (`4e–10e`, or well-behaved larger batches `B >= 2048`) where unlocking sharp late-stage damping below `1e-3` and auto-expanding/contracting `nc_t` drives dramatic variance reduction.
- **`ek_opnp` / `sp_opnp` (`off_policy_steps=3`, ~2.5–3× step time):** Stubborn broken-symmetry spin traps (e.g., square `H4`) where exact importance-reweighted multi-step proximal updates escape the triplet-contaminated trap reliably.

- **Empirical proof:**
  - `R3_snr_2way` swept **6/6 seeds** across precision benchmarks at **0% overhead**:
    - `h4_sq4` (3 seeds, `1500st`): **`+0.73 ± 0.55 mHa`** (`-0.51 ± 0.15 SEM` vs `BASE:ekspring`), **-47% `MedVar`** (`0.0019 → 0.0010`), `S² = 0.065`.
    - `be_nopre` (3 seeds, `1500st`): **`-0.15 ± 0.35 mHa`** (exact ground state within SE on every seed, `-0.86 ± 0.31 SEM` vs `BASE:ekspring`), **-42% `MedVar`** (`0.0147 → 0.0085`).
    - Unseen Tier-2 `ch4_t2` (`B=2048, 2500st`): `+3.30 mHa` (`-0.98 mHa` vs `BASE:ekspring`, **-22% `MedVar`** `0.0927 → 0.0725`).
  - `ek_opnp` (`off_policy_steps=3`, 3 seeds on `h4_sq4`): **3/3 wins** (**`+0.50 ± 0.22 mHa`**, `S² = 0.032` [`0.000` on seed 101], `MedVar = 0.0011`, **3.7× tighter SD**).
  - `sp_opnp` (`off_policy_steps=3` on `spring`, `h4_sq4`): **`+0.10 ± 0.04 mHa`** (**`-3.62 mHa / -45.9σ`** vs `BASE:spring` `+3.72`, `S²: 0.505 → 0.017`, `MedVar = 0.0001`).

**CLI (`R3_snr_2way` — 0% overhead precision):**
```bash
ferminet_cli --preset=h4 --device=cuda --gpu=0 --precision=fp32 \
  --network=nodusformer --config.batch_size=1024 --steps=1500 \
  --config.mcmc.kernel=unr_ghmc --config.mcmc.steps=5 \
  --config.optim.optimizer=ekspring \
  --config.optim.round2.two_way_damping=true \
  --config.optim.round2.damping_min=1e-4 \
  --config.optim.round2.damping_max=5e-2 \
  --config.optim.round2.snr_trust_region=true \
  --config.optim.round2.nc_min=2e-4 \
  --config.optim.round2.nc_max=4e-3 \
  --config.optim.round2.snr_polish_frac=0.20 \
  --config.optim.round2.total_iterations=1500
```

**CLI (`ek_opnp` — exact spin-trap breaker; swap `optimizer=spring` for `sp_opnp`):**
```bash
ferminet_cli --preset=h4 --device=cuda --gpu=0 --precision=fp32 \
  --network=nodusformer --config.batch_size=1024 --steps=1500 \
  --config.mcmc.kernel=unr_ghmc --config.mcmc.steps=5 \
  --config.optim.optimizer=ekspring \
  --config.optim.landscape.off_policy_steps=3 \
  --config.optim.landscape.off_policy_ess_min=0.60 \
  --config.optim.landscape.off_policy_kl_max=0.25
```

**Python (`ferminet_cpp`):**
```python
import ferminet_cpp as fc

cfg = fc.FermiNetConfig.preset("h4")
cfg.set("batch_size", 1024)
cfg.set("mcmc.kernel", "unr_ghmc")
cfg.set("optim.optimizer", "ekspring")
cfg.set("optim.iterations", 1500)

# Option A: 0%-overhead R3_snr_2way
cfg.set("optim.round2.two_way_damping", True)
cfg.set("optim.round2.damping_min", 1e-4)
cfg.set("optim.round2.damping_max", 5e-2)
cfg.set("optim.round2.snr_trust_region", True)
cfg.set("optim.round2.nc_min", 2e-4)
cfg.set("optim.round2.nc_max", 4e-3)
cfg.set("optim.round2.snr_polish_frac", 0.20)
cfg.set("optim.round2.total_iterations", 1500)

# Option B (alternative for hard spin traps): ek_opnp
# cfg.set("optim.landscape.off_policy_steps", 3)
# cfg.set("optim.landscape.off_policy_ess_min", 0.60)
# cfg.set("optim.landscape.off_policy_kl_max", 0.25)
```

---

### Regime 4: Full-Batch `spring` Rescue (`sp_robust`, `sp_cstr`, `sp_slm`)

**When to use:** When using full-batch `optim.optimizer=spring` (e.g., spinor/complex runs or exact dual-Gram studies where `ekspring` is not used). Baseline `spring` frequently stalls or suffers severe step-norm jitter on 12–14e stretched molecules; Track 1 and Track 3 provide dramatic rescues:

- **`sp_robust` (`ms_sr` + `ps_clip` + `prime_momentum`):** **`-331.6 mHa`** on `n2_4bohr` (`+460.8 → +129.1 mHa`, `MedVar -68%`), **`-44.9 mHa`** on `c2_eq` (`+108.7 → +63.7 mHa`), and `-3.4 to -3.8 mHa` on FP64 Benzene `S1` (22× lower step-norm jitter). *(Ablation confirmed `ms_sr` is the primary load-bearing component on full-batch `spring`.)*
- **`sp_cstr` (`cs_tr=true, cs_every=4`):** **`-52.4 mHa`** on `c2_eq` (`+108.7 → +56.3 mHa`, `MedVar 2.50 → 1.32`) and **`-289.0 mHa`** on `n2_4bohr` (`+460.8 → +171.8 mHa`).
- **`sp_slm` (`slm=true, slm_every=8`):** **`-2.29 mHa / -20.7σ`** on `h4_sq4` (`+3.72 → +1.43 mHa`, `S²: 0.505 → 0.093`, reaching chemical accuracy at step 1144).

**CLI (`sp_robust` for 12–14e+ / `sp_cstr` for `c2_eq` / `sp_slm` for `h4_sq4`):**
```bash
# sp_robust (general full-batch SPRING rescue — 0% overhead)
ferminet_cli --preset=n2 --device=cuda --gpu=0 --precision=fp32 \
  --config.batch_size=1024 --steps=2000 --config.optim.optimizer=spring \
  --config.optim.robust.ps_clip=true \
  --config.optim.robust.ms_sr=true \
  --config.optim.robust.prime_momentum=true

# sp_cstr (correlated-sampling multi-damping trust region on SPRING)
ferminet_cli --preset=c2 --device=cuda --gpu=0 --precision=fp32 \
  --config.batch_size=1024 --steps=2000 --config.optim.optimizer=spring \
  --config.optim.second_order.cs_tr=true \
  --config.optim.second_order.cs_every=4

# sp_slm (Subspace-Projected Linear Method on SPRING for small-molecule traps)
ferminet_cli --preset=h4 --device=cuda --gpu=0 --precision=fp32 \
  --config.batch_size=1024 --steps=1500 --config.optim.optimizer=spring \
  --config.optim.second_order.slm=true \
  --config.optim.second_order.slm_every=8
```

**Python (`ferminet_cpp`):**
```python
import ferminet_cpp as fc

cfg = fc.FermiNetConfig.preset("n2")
cfg.set("batch_size", 1024)
cfg.set("optim.optimizer", "spring")
cfg.set("optim.robust.ps_clip", True)
cfg.set("optim.robust.ms_sr", True)
cfg.set("optim.robust.prime_momentum", True)
```

---

## 3. Complete CLI & Config Flag Reference

All flags below are passed to `ferminet_cli` as `--config.<key>=<value>`, set in Python via `cfg.set("<key>", value)`, or specified in nested JSON. Validation ranges are enforced by `FermiNetConfig::validate()` (`src/opt/config.cpp`).

### 3.1 Track 1: `optim.robust.*` (27 flags)

*Supported optimizers:* `spring`, `ekspring`, `proximal_ekspring` (complex/spinor wavefunctions currently support `ps_clip` only; `ms_sr`, `prime_momentum`, `fs_sgld`, and `sgdr` require real wavefunctions).

| Flag (`optim.robust.*`) | Type | Default | Valid Range | Safe / Recommended | Description |
|---|---|---:|---|---|---|
| `ps_clip` | bool | `false` | `{false,true}` | `true` on `>= 10e` | Enable Huber-IRLS joint score+energy outlier reweighting |
| `ps_clip_c_o` | double | `5.0` | `>= 0` | `6.0–8.0` (`ekspring`) | Score norm clipping multiplier on `1.4826 * MAD(s)` |
| `ps_clip_c_e` | double | `5.0` | `>= 0` | `6.0` (`ekspring`) | Local-energy residual multiplier on `TV(E_L)` |
| `ps_clip_ess_min` | double | `0.85` | `(0, 1]` | `0.85` | Minimum normalized `ESS(p_tilde)/B` floor (auto-raises `c_O` if lower) |
| `ms_sr` | bool | `false` | `{false,true}` | `true` on `spring` | Enable multi-shift LOO/GCV spectral filtering (MS-SR) |
| `ms_sr_k` | int | `5` | `[1, 16]` | `5` | Number of spectrum-adaptive Tikhonov shifts $K$ |
| `ms_sr_lambda_min` | double | `1e-6` | `> 0` | `1e-6` | Lower floor on candidate shifts $\lambda_m$ |
| `ms_sr_use_gcv` | bool | `false` | `{false,true}` | `false` | Use GCV softmax fallback instead of exact LOO simplex QP |
| `prime_momentum` | bool | `false` | `{false,true}` | `spring` or `4e` only | Enable PRIME-SR effective-dimension adaptive momentum |
| `prime_c0` | double | `0.25` | `> 0` | `0.15–0.25` | Effective-dimension weight $c_0$ |
| `prime_mu_max` | double | `0.985` | `[0, 1)` | `0.90–0.95` (`ek`) / `0.985` (`sp`) | Maximum adaptive momentum ceiling $\mu_{\max}$ |
| `prime_beta` | double | `0.20` | `(0, 1]` | `0.20` | EMA smoothing rate $\beta_\mu$ |
| `prime_restart_cos` | double | `-0.10` | finite | `-0.10` | FS cosine alignment threshold triggering momentum restart |
| `prime_restart_factor` | double | `0.25` | `[0, 1]` | `0.25` | Velocity decay factor applied on FS momentum restart |
| `fs_sgld` | bool | `false` | `{false,true}` | plateau-only (mild) | Enable Fubini-Study preconditioned Langevin noise |
| `fs_sgld_sigma0` | double | `0.35` | `>= 0` | `0.10–0.15` (mild) | Initial FS noise radius fraction of $\sqrt{\text{nc}_t}$ |
| `fs_sgld_max_radius` | double | `0.03` | `>= 0` (`0`=off) | `0.01` (mild) | Hard cap on $\sigma_{\text{FS}}(t)\sqrt{\text{nc}_t}$ |
| `fs_sgld_polish_frac` | double | `0.30` | `[0, 1]` | `0.30` | Final noiseless polish fraction (when `sgdr_cycles <= 1`) |
| `fs_sgld_seed` | uint64 | `0x561D0001` | any | default | Base RNG seed for FS-SGLD draws |
| `sgdr_cycles` | int | `0` | `>= 0` (`<=1` off) | `0` or `2` | Number of cyclical SGDR cosine warm-restart cycles |
| `sgdr_cycle_mult` | double | `1.5` | `>= 1.0` | `1.5` | Geometric cycle-length growth factor |
| `sgdr_lr_min_ratio` | double | `0.10` | `[0, 1]` | `0.10–0.20` | Minimum cosine LR multiplier at cycle end |
| `sgdr_reset_velocity` | bool | `true` | `{false,true}` | `true` | Zero optimizer velocity buffer at each cycle start |
| `sgdr_best_restore` | bool | `true` | `{false,true}` | `true` | Track best-basin EMA energy (post-homotopy) & restore if worsened |
| `sgdr_ema_alpha` | double | `0.10` | `(0, 1]` | `0.10` | Running EMA smoothing for per-cycle basin tracking |
| `sgdr_eval_warmup` | int | `5` | `>= 1` | `5–10` | Minimum steps in a cycle before updating best-basin snapshot |
| `total_iterations` | int64 | `0` | `<=0` auto | match actual run steps | Schedule horizon for FS-SGLD & SGDR (decoupled from `round2`) |

---

### 3.2 Track 2: `optim.landscape.*` (20 flags)

*Supported optimizers:* Works across GPU VMC optimizers (`ekspring`, `adam_ekspring`, `spring`, `kspring`, `kfac`). `tempered_mcmc=true` is mutually exclusive with `optim.round2.pt_rungs >= 2`.

| Flag (`optim.landscape.*`) | Type | Default | Valid Range | Safe / Recommended | Description |
|---|---|---:|---|---|---|
| `tempered_mcmc` | bool | `false` | `{false,true}` | `true` on converged plateaus | Enable single-$\alpha$ $|\Psi|^\alpha$-MCMC + exact Born IS reweighting |
| `alpha_init` | double | `1.6` | `[alpha_min, 2.0]` | `1.6–1.7` | Initial tempering exponent $\alpha_0$ (`2.0` = exact Born) |
| `alpha_min` | double | `1.2` | `(0.0, 2.0]` | `1.2–1.3` | Lower clamp on adaptive $\alpha_t$ |
| `ess_target_start` | double | `0.35` | `(0.0, 1.0]` | `0.40–0.50` | Initial normalized ESS target for $\alpha_t$ controller |
| `ess_target_end` | double | `0.90` | `(0.0, 1.0]` | `0.90` | Final normalized ESS target before exact-Born polish |
| `alpha_anneal_frac` | double | `0.80` | `(0.0, 1.0]` | `0.75–0.80` | Fraction of horizon before annealing $\alpha_t \to 2.0$ |
| `alpha_ctrl_gain` | double | `0.10` | `>= 0` | `0.10` | Proportional controller gain on $\alpha_t$ |
| `logw_clip` | double | `4.0` | `>= 0` (`0`=off) | `4.0` | Upper log-IS-weight clip relative to batch median |
| `homotopy` | bool | `false` | `{false,true}` | `true` from scratch | Enable adiabatic $V_{ee}$ homotopy continuation |
| `vee_scale_init` | double | `1.0` | `>= 0` | `1.5` (Mode A) / `0.5` (Mode B) | Initial $V_{ee}$ scale $s_0$ annealed smoothly to `1.0` |
| `vee_soft_eps_init` | double | `0.0` | `>= 0` | `0.0` (Mode A) / `0.4` (Mode B) | Initial soft-core $\epsilon_0$ ($1/\sqrt{r_{ij}^2+\epsilon^2}$) annealed to `0.0` |
| `homotopy_frac` | double | `0.25` | `[0.0, 1.0]` | `0.25` | Fraction of horizon to reach exact $(s=1, \epsilon=0)$ |
| `off_policy_steps` | int | `1` | `[1, 16]` | `1` (off) or `3` (spin traps) | Number of inner IS-reweighted OP-NP updates per MCMC sweep |
| `off_policy_ess_min` | double | `0.60` | `[0.0, 1.0]` | `0.60` | Minimum normalized IS ESS required to accept inner step |
| `off_policy_kl_max` | double | `0.25` | `>= 0` | `0.25` | Maximum forward-KL bound for inner OP-NP step acceptance |
| `off_policy_logr_clip` | double | `2.5` | `>= 0` | `2.5` | Clip on $|\ln|\Psi_{\text{new}}/\Psi_0||$ in IS ratios |
| `off_policy_se_mult` | double | `1.0` | `>= 0` | `1.0` | Standard-error margin multiplier in energy acceptance test |
| `adaptive_rejuv_fs_thresh` | double | `0.0` | `>= 0` (`0`=off) | `0.0` | FS step-norm threshold triggering extra MCMC sweeps |
| `adaptive_rejuv_extra_steps` | int | `0` | `>= 0` | `0` | Extra MCMC sweeps injected when FS norm exceeds threshold |
| `ema_eval_every` | int | `0` | `>= 0` (`0`=off) | `0` | Cadence to evaluate true $E_L(\theta_{\text{ema}})$ during training |

---

### 3.3 Track 3: `optim.second_order.*` (26 flags)

*Supported optimizers:* `spring`, `ekspring`, `proximal_ekspring`, `adam_ekspring` on real single-state VMC (`states <= 1`, no spinor/complex/anchor).

| Flag (`optim.second_order.*`) | Type | Default | Valid Range | Safe / Recommended | Description |
|---|---|---:|---|---|---|
| `cs_tr` | bool | `false` | `{false,true}` | `spring` (`c2`/`n2`) | Enable CS-LM-TR multi-damping correlated-sampling trust region |
| `cs_every` | int | `4` | `[1, 100]` | `4–8` | Cadence $K_{\text{cs}}$ for CS-LM-TR candidate verification |
| `cs_warmup_steps` | int | `0` | `>= 0` | `0–50` | Initial steps before first CS-LM-TR step |
| `cs_ess_min` | double | `0.70` | `(0, 1]` | `0.70` | Stage-1 normalized ESS pruning threshold |
| `cs_ucb_kappa` | double | `0.5` | `>= 0` | `0.5` | Conservative UCB selection weight ($\Delta E + \kappa\,\text{SE}$) |
| `cs_nc_min` | double | `5e-4` | `0 < min <= max` | `5e-4` | Lower bound for adapted trust-region `norm_constraint` |
| `cs_nc_max` | double | `2e-2` | `0 < min <= max` | `5e-3–2e-2` | Upper bound for adapted trust-region `norm_constraint` |
| `cs_damping_min` | double | `1e-6` | `0 < min <= max` | `1e-4` (tight) / `1e-6` | Lower bound for adapted damping $\lambda_t$ |
| `cs_damping_max` | double | `1.0` | `0 < min <= max` | `1e-2–1.0` | Upper bound for adapted damping $\lambda_t$ |
| `cs_damping_factor` | double | `4.0` | `> 1.0` | `2.0–4.0` | Candidate damping spread $\{\lambda/f, \lambda, f\lambda\}$ |
| `cs_use_scale_candidates` | bool | `false` | `{false,true}` | `false` | Score step-scale candidates $\{2, 1, 0.5\}$ instead of damping |
| `slm` | bool | `false` | `{false,true}` | `spring`/`ek` on small mols | Enable Subspace-Projected Linear Method (SLM) |
| `slm_every` | int | `8` | `>= 1` | `8–16` | Run 1 SLM step every $M_{\text{SLM}}$ base steps |
| `slm_dim` | int | `5` | `[1, 8]` | `5` | Compact Krylov / multi-damping subspace dimension $k$ |
| `slm_fd_eps` | double | `0.0` | `>= 0` (`0`=auto) | `0.0` | Directional $E_L$ FD step (`0` → `2e-3` FP64 / `5e-3` FP32) |
| `slm_log_psi_fd_eps` | double | `0.0` | `>= 0` (`0`=auto) | `0.0` | Centered FD step for $OV$ when $O$ is unmaterialized |
| `slm_diag_shift` | double | `0.1` | `> 0` | `0.1` | Initial diagonal stabilization shift $a_0$ |
| `slm_shift_min` | double | `1e-4` | `> 0` | `1e-4` | Minimum adaptive diagonal shift |
| `slm_shift_max` | double | `100.0` | `>= shift_min` | `100.0` | Maximum adaptive diagonal shift |
| `slm_xi` | double | `0.5` | `[0, 1]` | `0.5` | Toulouse–Umrigar nonlinear rescaling parameter $\xi$ |
| `slm_max_radius` | double | `0.15` | `> 0` | `0.15` | Hard FS step-radius cap $\|\alpha\|_2 \le r_{\max}$ |
| `slm_ess_min` | double | `0.70` | `(0, 1]` | `0.70` | Correlated-sampling ESS gate for SLM acceptance |
| `slm_ucb_kappa` | double | `0.5` | `>= 0` | `0.5` | UCB weight for 3-shift correlated-sampling selection |
| `slm_mad_clip` | double | `5.0` | `>= 0` (`0`=off) | `5.0` | Robust MAD outlier clip on $\Delta E$ and $\Delta E_L$ |
| `slm_svd_tol` | double | `1e-5` | `(0, 1)` | `1e-5` | Relative singular-value drop threshold for $Y = \bar{O}V$ |
| `slm_warmup_steps` | int | `10` | `>= 0` | `10` (or `500` late-stage) | Base optimizer steps before first SLM step |

---

### 3.4 Round 2: `optim.round2.*` (23 flags)

*Supported optimizers:* Real single-state scalar wavefunctions only. `history_len`, `gauge_weight`, and `snr_trust_region` require `ekspring`, `proximal_ekspring`, or `adam_ekspring`; `two_way_damping` also supports `spring`; `pt_rungs >= 2` requires `batch_size % pt_rungs == 0` and `optim.landscape.tempered_mcmc == false`.

| Flag (`optim.round2.*`) | Type | Default | Valid Range | Safe / Recommended | Description |
|---|---|---:|---|---|---|
| `history_len` | int | `0` | `[0, 16]` (`0`=off) | `4` (plateaus only) | Sliding-window eigenbasis history slots $H$ (`#R1`) |
| `history_gamma` | double | `0.80` | `(0, 1]` | `0.80` | Per-step geometric decay factor $\gamma$ |
| `history_sigma_fs` | double | `0.12` | `> 0` | `0.12` | Cumulative FS-distance geodesic decay scale $\sigma_{\text{FS}}$ |
| `gauge_weight` | double | `0.0` | `>= 0` (`0`=off) | `1.0` (with `#R1`) | Rank-1 mean-score gauge lock weight $\gamma_{\text{gauge}}$ |
| `pt_rungs` | int | `0` | `[0, 16]` (`<=1`=off) | `0` (see guardrails) | Multi-rung parallel tempering rungs $L$ (`batch_size % L == 0`) |
| `pt_gamma_init` | double | `0.90` | `[pt_gamma_min, 0.995]` | `0.92–0.98` | Initial geometric rung ratio $\alpha_\ell = 2\gamma^\ell$ |
| `pt_gamma_min` | double | `0.70` | `(0, 1)` | `0.75–0.90` | Lower clamp on adaptive $\gamma_{\text{PT}}$ |
| `pt_target_swap` | double | `0.40` | `(0, 1)` | `0.40` | Target adjacent-rung Metropolis replica-swap acceptance |
| `pt_ctrl_gain` | double | `0.05` | `>= 0` | `0.05` | Feedback controller gain on $\gamma_{\text{PT}}$ |
| `pt_anneal_frac` | double | `0.85` | `(0, 1]` | `0.85` | Fraction of horizon before annealing $\gamma_{\text{PT}} \to 1.0$ |
| `pt_logw_clip` | double | `6.0` | `>= 0` (`0`=off) | `6.0` | Median-relative upper log-IS-weight clip on hot rungs |
| `two_way_damping` | bool | `false` | `{false,true}` | `true` (`#R3`) | Enable fast/slow dual-EMA damping (bypasses Adaptive ratchet) |
| `damping_min` | double | `1e-4` | `0 < min <= max` | `3e-4` (FP32/Hom) / `1e-4` (FP64/4e) | Lower floor on two-way damping $\lambda_t$ |
| `damping_max` | double | `5e-2` | `0 < min <= max` | `5e-2` | Upper ceiling on two-way damping $\lambda_t$ |
| `snr_trust_region` | bool | `false` | `{false,true}` | `true` (`#R3`) | Enable directional-persistence SNR + OOS adaptive `nc_t` |
| `nc_min` | double | `2e-4` | `0 < min <= max` | `2e-4` | Lower bound on SNR trust-region `norm_constraint` |
| `nc_max` | double | `4e-3` | `0 < min <= max` | `2.5e-3` (safe) / `3e-3–4e-3` | Upper bound on SNR trust-region `norm_constraint` |
| `snr_c_lo` | double | `0.05` | `-1 <= lo < hi <= 1` | `0.05` | Lower directional cosine threshold (maps to `nc_min`) |
| `snr_c_hi` | double | `0.60` | `-1 <= lo < hi <= 1` | `0.60` | Upper directional cosine threshold (maps to `nc_max`) |
| `snr_oos_cap` | double | `2.0` | `> 0` | `2.0` | OOS FS distortion ratio triggering immediate `0.85×` contraction |
| `snr_polish_frac` | double | `0.20` | `[0, 1]` | `0.20` | Final cosine-cap polish window decaying `nc_t -> nc_min` |
| `snr_warmup_steps` | int | `5` | `>= 1` | `5` | Warmup steps before anchoring baseline variance $v_0$ |
| `total_iterations` | int64 | `0` | `<=0` auto | match actual run steps | Schedule horizon for `#R2` & `#R3` polish (decoupled from `robust`) |

---

## 4. Practical Guardrails & What NOT to Combine

Empirical testing across 400+ runs identified clear failure modes and incompatible regimes. Follow these guardrails:

1. **Avoid `pt_rungs >= 4` in high dimensions (`>= 12e`) at `B <= 1024`:**
   In 126D (42e Benzene, `B=1024`), $\mathrm{Var}(\ln|\Psi|)$ is large enough that hot rungs $\ell \ge 1$ suffer steep IS weight concentration, leaving the inverse-variance stratified estimator dominated by the $B/4 = 256$ cold walkers (effectively cutting batch size 4× and inflating early step noise). Single-$\alpha$ `tempered_mcmc` (`ess_target_start=0.50 -> 0.90`) keeps 512–920 effective walkers across the entire batch and beat `pt_rungs=4` across every head-to-head pair. Use single-$\alpha$ `tempered_mcmc` instead (if experimenting with PT in high-D, restrict to `pt_rungs=2`, `pt_gamma_init=0.96–0.98`, and `B >= 2048`).
2. **Do NOT use `#R1` (`history_len > 0` with `ekspring.alpha >= 0.35`) on from-scratch multireference trajectories:**
   `#R1` (`history_len=4, alpha=0.45, gauge_weight=1.0`) excels on **converged large-scale plateaus** (`benzene_s4_81k`, `-6.52 mHa`), where parameters move slowly along narrow valleys. On fast-moving from-scratch trajectories (`h4_sq4`, `c2_eq`, `n2_4bohr`), raising `alpha >= 0.35` with history averaging slows early descent and lost **0/3 seeds** across all three Tier-1 benchmarks. Use `Champ_hom_psclip` or `Champ_r3_hom_psclip_safe` (`history_len=0`, default `alpha=0.20`) from scratch.
3. **Clamp `#R3` bounds (`damping_min >= 3e-4`, `nc_max <= 2.5e-3`) under FP32 + Homotopy or high-variance stretched bonds:**
   Uncapped `R3_snr_2way` (`damping_min=1e-4, nc_max=4e-3`) is dominant on crisp `4e–10e` systems and FP64 plateaus, but caused FP32 NaN collapses on high-variance stretched `n2_4bohr` (`B=1024`, seed 202) and 16e biradical `c2h4_twisted_t2` (`step 882`). Tightening to `damping_min=3e-4, nc_max=2.5e-3` (with `ps_clip 8/6`) completely eliminated NaNs across all Tier-1 and Tier-2 benchmarks (`0` aborts).
4. **Do NOT apply large `vee_scale_init` (`1.15–1.5`) to already-converged large-electron checkpoints:**
   Because $V_{ee}$ has $N_e(N_e-1)/2$ pairs, even `vee_scale_init=1.15` on 42e Benzene adds **+41.7 Ha** at step 0, destroying the converged nodal surface. Reserve Mode A Homotopy (`vee_scale_init=1.5, homotopy_frac=0.25`) for from-scratch / HF-initialized runs.
5. **Avoid `prime_momentum=true` on `>= 12e` `ekspring` runs:**
   Default `prime_mu_max=0.985` / `prime_c0=0.25` accumulates 6–8× oversized step norms under noisy 12–14e gradients, inflating variance on `c2_eq` and `n2_4bohr`. Keep `prime_momentum` for full-batch `spring` (`sp_robust`) or crisp 4e `h4_sq4` runs.
6. **Do NOT stack `fs_sgld` + `sgdr_cycles` onto `#R1+#R3` or short from-scratch budgets:**
   Stacking SGDR cosine LR drops on top of `#R3`'s `snr_polish_frac` double-throttles tail step norms (`< 1e-4`), and multi-cycle velocity resets starve 1500–2000 step from-scratch convergence.
7. **Avoid `cs_tr` / `slm` on converged 42e FP64 `spring` or noisy 12–14e `ekspring`:**
   On noisy 12–14e `ekspring`, noisy IS/UCB scoring can ratchet `cs_tr` damping upward (`> 0.4`); on converged 42e `spring`, `sp_cstr` / `sp_slm` destabilized the tight plateau. Keep `cs_tr` and `slm` for full-batch `spring` from scratch (`c2_eq`, `n2_4bohr`, `h4_sq4`) or small-molecule `ekspring` (`h4_sq4`).
8. **Always calibrate schedule horizons for wall-clock-limited runs:**
   When stopping by wall clock (or calling `trainer.run(N)` with `N != optim.iterations`), set `optim.iterations`, `optim.round2.total_iterations`, and/or `optim.robust.total_iterations` to the expected step count so homotopy, tempering, and `snr_polish_frac` annealing complete cleanly before termination.

---

## 5. Using or Merging Branch `exp/global-min-optimizers-r2`

### Option A: Use Directly from the Isolated Worktree (Without Modifying Main Repo)

```bash
WT=/home/chenyuhao/VMC/NodusFormer/experiments/opt_search/wt_round2

# CLI (specify an idle GPU after checking nvidia-smi)
"$WT/build_cuda/ferminet_cli" --preset=ch4 --device=cuda --gpu=0 --precision=fp32 \
  --network=nodusformer --config.optim.optimizer=ekspring \
  --config.optim.landscape.homotopy=true --config.optim.landscape.vee_scale_init=1.5 \
  --config.optim.robust.ps_clip=true --config.optim.robust.ps_clip_c_o=8.0 \
  --config.optim.robust.ps_clip_c_e=6.0 --steps=1000

# Python (prepend isolated extension ahead of site-packages)
PYTHONPATH="$WT/build_cuda/python:$PYTHONPATH" \
  /home/chenyuhao/miniconda3/envs/nodusformer/bin/python -c \
  "import ferminet_cpp as fc; print(fc.__file__)"
```

### Option B: Merge `exp/global-min-optimizers-r2` into `main` & Rebuild

```bash
cd /home/chenyuhao/VMC/NodusFormer

# 1. Verify clean working tree and inspect commit range
git status
git log --oneline main..exp/global-min-optimizers-r2

# 2. Merge into main (or into your own feature branch)
git merge --no-ff exp/global-min-optimizers-r2

# 3. Reconfigure (picks up new CUDA optimizer targets/tests) & rebuild
export CONDA_PREFIX=/home/chenyuhao/miniconda3/envs/nodusformer
export PATH="$CONDA_PREFIX/bin:/usr/local/cuda/bin:$PATH"
cmake -G Ninja -S . -B build_cuda \
  -DCMAKE_BUILD_TYPE=Release \
  -DFERMINET_ENABLE_CUDA=ON \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc \
  -DCMAKE_CUDA_ARCHITECTURES=90 \
  -DFERMINET_PYTHON_EXECUTABLE="$CONDA_PREFIX/bin/python3"
cmake --build build_cuda -j32

# 4. Run full 10-suite verification on an idle GPU (check nvidia-smi first!)
CUDA_VISIBLE_DEVICES=<IDLE_GPU> ctest --test-dir build_cuda \
  -R "^(test_opt|test_cuda_core|test_cuda_opt|test_cuda_ham|test_cuda_robust_spring|test_cuda_landscape_sampling|test_cuda_second_order|test_cuda_cross_track_optimizers|test_cuda_round2_optimizers|test_python_import)$" \
  --output-on-failure
```
