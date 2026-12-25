# NodusFormer — Sub-Quartic $O(N^3)$ Neural Wavefunction Architecture

**NodusFormer** is a sub-quartic neural-network VMC ansatz designed to eliminate the $O(N^4)$ Forward-Laplacian bottleneck of dense attention and dense backflow determinants while retaining chemical accuracy on all-electron molecules.

---

## 1. Architecture & Complexity

NodusFormer separates **1-electron fast coordinates** from **many-body slow correlations** inside a Fast-Slow Loop Transformer coupled to a low-rank backflow determinant and a bounded short-range neural pair Jastrow:

1. **5-Plane 1e-Sparse Backbone (`g`)**:
   - Electron-nuclear features (+ spin) are projected into $g_0 \in \mathbb{R}^{N \times d_g}$ (`embed_dim = 256`).
   - Across $L = 4$ layers, each electron evolves strictly independently via an MLP residual block with $g_0$ skip injection (`g0_scale`) and analytic RMSNorm (`norm_g`). Because electron $i$'s feature depends only on $\mathbf{r}_i$, its Forward-Laplacian Jet has only **5 planes** `(val, dx_i, dy_i, dz_i, lap_i)` ($O(N)$ instead of $O(N^2)$).
2. **8-Plane Pair-Sparse Smooth RBF + Factored Pair-Biased Attention (`a`)**:
   - Each electron pair $(i, j)$ computes 16 spin-separated smooth radial basis functions of $u_{ij} = \|\mathbf{r}_j - \mathbf{r}_i\|^2$ (1 constant + 12 Gaussian shells in $\sqrt{u_{ij} + c^2}$ + 3 inverse-power channels $(u_{ij} + a_m^2)^{-p_m}$), yielding an **8-plane** pair-sparse Jet `(val, d_i[3], d_j[3], lap)`.
   - Configurable RBF radial profile (`pair_rbf_profile`, default `"legacy"`):
     - `"legacy"` (default): $c = 0.30$ Bohr, shells spanning $0.30$–$6.60$ Bohr, inverse-power scales $a = \{0.30, 0.50, 1.00\}$.
     - `"core_resolved"` (**NodusFormer v2 A1**): $c = 0.12$ Bohr, log-spaced shells resolving $1s^2$ core separations ($0.12$–$6.40$ Bohr), and tightened inverse-power scales $a = \{0.15, 0.30, 0.80\}$, defined in [`include/ferminet/net/pair_rbf.hpp`](../include/ferminet/net/pair_rbf.hpp).
   - Multi-head pair-biased attention updates the many-body stream $a \in \mathbb{R}^{N \times d_a}$ (`num_heads = 4`, `heads_dim = 64` $\Rightarrow d_a = 256$, `qk_dim = 64`) at layer $0$ (sparse-QK) and `dense_steps = (1, 2, 3)` followed by a fused dense MLP + RMSNorm.
   - Optional L0 1e residual skip (**NodusFormer v2 A2**, `use_l0_residual`, default `false`): adds the layer-0 1-electron stream $g_0$ into the layer-0 many-body stream $a_0$ prior to RMSNorm (identity skip when $d_g = d_a$, or a learned linear projection `layers/attn_l0/res_w` when $d_g \neq d_a$).
   - Configurable dense-step attention mode (`attn_mode`):
     - `"dense_q"` (legacy): dense query $Q = (g W_q + a W_{qa})/\sqrt{d_{qk}}$ with 1e-sparse $K(g), V(g)$.
     - `"dense_v"` (default, multi-hop many-body propagation): 1e-sparse $Q(g), K(g)$ + 8-plane pair bias + dense value $V = g W_v + a W_{va}$, enabling full multi-hop many-body correlation propagation ($a_j \to a_i$) across every dense layer while keeping exact $O(H N^2 d_{qk} + 3 H N^3 d_v)$ sparse Forward Laplacian with **zero** $(3N, H, N, N)$ logit Jacobian allocation.
     - `"hybrid"`: `dense_v` on dense steps $0 \dots n_{\text{dense}} - 2$ and `dense_q` on the final dense step (or `dense_v` if $n_{\text{dense}} = 1$).
   - Optional cross-head linear output projection (`use_attn_out_proj`, default `false`): applies $W_o \in \mathbb{R}^{d_a \times d_a}$ after attention at layer $0$ and every dense step.
   - Complexity: $O(H N^2 d_a)$ for values and $O(H N^3 d_v)$ for exact Forward-Laplacian propagation (vs $O(N^4)$ in standard Psiformer).
3. **$O(N^3)$ Low-Rank Backflow Determinant & Multi-Reference Stability Options**:
   - Each determinant $k \in \{1, \dots, K\}$ (`K = 16`) is parameterized as a 1-electron base matrix plus a rank-$R$ (`R = 32`) many-body correction:
     $$A^{(k)} = A^{(k)}_{1e}(g) + P^{(k)}(a)\, V^{(k)}, \qquad P^{(k)} \in \mathbb{R}^{N \times R},\; V^{(k)} \in \mathbb{R}^{R \times N}.$$
   - Because $A_{1e}$ is 1e-sparse (5 planes) and $P$ is low-rank ($R \ll N$), the exact Forward-Laplacian of $\ln|\det A^{(k)}|$ runs in **$O(K N^3 + 3 K N^2 R^2)$** instead of $O(K N^4)$.
   - Optional gauge-safe determinant log-weights (`use_det_weights`, default `false`): adds zero-mean centered per-state log-weights $\tilde{w}_{s,k} = w_{s,k} - \frac{1}{K}\sum_m w_{s,m}$ inside `logsumexp` (zero spatial derivative, exact VJP $\partial \ln|\Psi_s|/\partial w_{s,k} = \alpha_{s,k} - 1/K$, orthogonal to the global scale gauge).
   - Optional smooth positive envelope decay floor (`envelope_sigma_min`, default `0.0`, recommended `0.05`): maps isotropic/bottleneck envelope decay exponents via $\sigma_{\text{eff}}(s) = \sigma_{\min} + \frac{1}{\beta}\operatorname{softplus}(\beta(s - \sigma_{\min}))$ ($\beta = 10.0$), preventing negative-$\sigma$ walker escape while remaining $C^\infty$-smooth and identity-like for $\sigma \gtrsim 0.5$.
4. **Bounded Short-Range Neural Pair Jastrow + Analytic `simple_ee` Cusp + Optional Many-Body Jastrow**:
   - Combines FermiNet's analytic `simple_ee` electron-electron cusp with a symmetric short-range pair MLP conditioned on pair RBFs and 1e context $u = g W_u \in \mathbb{R}^{N \times 16}$, bounded by $\frac{s}{1 + \|\mathbf{r}_{ij}\|^2 / r_0^2}\tanh(\cdot)$ (`s = 0.2, r_0 = 3.5` Bohr), propagated in 8 pair-sparse planes ($O(N^2)$).
   - Optional permutation-invariant many-body Jastrow (**NodusFormer v2 A3**, `use_mb_jastrow`, default `false`; `mb_jastrow_hidden_dim`, default `48`): adds $J_{\text{mb}}(a) = \sum_{i=1}^N w_2^\top \tanh(a_i W_1 + b_1)$ on the final many-body stream $a$ (`mb_jastrow/{w1,b1,w2}`), propagating exact Forward-Laplacian Jets in $O(3 N^2 d_a d_h)$ without increasing the $O(N^3)$ scaling envelope.

### NodusFormer v2 Switches & Companion Optimizer Options (Strict Backward Compatibility)

All NodusFormer v2 architectural and optimizer switches default to legacy behavior so existing checkpoints, configs, and scripts remain bit-for-bit compatible:

| Config Key | Default | NodusFormer v2 Setting | Purpose |
|---|---:|---:|---|
| `network.nodusformer.pair_rbf_profile` | `"legacy"` | `"core_resolved"` | A1: $c = 0.12$ Bohr log-spaced RBF shells resolving $1s^2$ core pairs |
| `network.nodusformer.use_l0_residual` | `false` | `true` | A2: 1e $g_0 \to a_0$ residual skip (identity if $d_g = d_a$, `res_w` if $d_g \neq d_a$) |
| `network.nodusformer.use_mb_jastrow` | `false` | `true` | A3: $O(N^2)$-Jet permutation-invariant many-body Jastrow $\sum_i \text{MLP}(a_i)$ |
| `network.nodusformer.mb_jastrow_hidden_dim` | `48` | `48` | Hidden width $d_h$ of `mb_jastrow` MLP |
| `optim.kfac.center_diag` / `optim.ekspring.center_diag` | `false` | `true` | O1: Center Diagonal/ScaleShift Fisher blocks ($2(\mathbb{E}[O^2] - \mathbb{E}[O]^2)$) |
| `optim.ekspring.ekfac_mode` | `"trace_matched"` | `"centered_shrink"` | O2: Centered-trace EKFAC shrinkage preserving true centered QGT trace $tr_E$ + $\sqrt{tr_E/tr_K}$-scaled $\pi$-damping |
| `optim.ekspring.centered_shrink_tau` | `0.15` | `0.15` | Shrinkage weight $\tau \in [0, 1]$ toward trace-rescaled KFAC spectrum in `centered_shrink` mode |
| `pretrain.optimizer` / `pretrain.lr` | `"adam"` / `3e-4` | `"lamb"` / `2e-3` | Configurable HF pretraining optimizer (`"adam"` or `"lamb"`) and learning rate |

*Note:* When any of `pair_rbf_profile="core_resolved"`, `use_l0_residual=true`, or `use_mb_jastrow=true` is enabled, CUDA single-electron trials automatically use full-forward evaluation (`supports_single_electron_batch() == false`).

### Compact profile for low-cost runs

`apply_nodusformer_compact_preset` keeps the legacy preset available and
selects a lower-cost configuration for exploratory runs. It uses
`heads_dim=16`, `qk_dim=8`, `lowrank_rank=16`, `dense_steps=(1,3)`, and
`attn_mode="dense_q"`. The profile recovers expressiveness with the L0
one-electron residual, core-resolved pair RBFs, and the many-body Jastrow.
It also enables runtime per-column envelope RMS normalization
(`normalize_envelope_pi`), runtime low-rank head RMS normalization
(`normalize_lowrank_heads`), ZORA-style envelope initialization
(`zora_envelope_init`), and LAMB/HF pretraining. These runtime
normalizations and initialization settings are smooth and keep the
parameter layout compatible with the selected configuration.

```cpp
ferminet::opt::presets::apply_nodusformer_compact_preset(cfg);
```

The compact profile is opt-in so existing checkpoints and benchmark presets
retain their previous dimensions.

### Thin-1e / Fat-Many-Body S1 & S2 Architecture Presets

For all-electron molecules (such as benzene, $\text{C}_6\text{H}_6$, 42e), shifting parameter
capacity out of the 1-electron MLP (`embed_dim`) into multi-hop `dense_v`/`hybrid` attention
with cross-head output projection (`use_attn_out_proj=true`, `H=4`, `qk_dim=16`, `R=32`) and
NodusFormer v2 features (`core_resolved` RBF, `use_l0_residual=true`, `use_mb_jastrow=true`,
`pair_jastrow_scale=0.5`, `envelope_sigma_min=0.05`, `bias_orbitals=true`) is exposed through
opt-in S1/S2 architecture presets (leaving `system`, `optim`, `mcmc`, and `pretrain` untouched):

| Preset (`--nodusformer-preset` / `preset=`) | Aliases | $d_g$ | $H \times d_v$ ($d_a$) | $d_{qk}$ | $K$ | $R$ | `attn_mode` | `Wo` | Jastrow $d_h$ | $\text{C}_6\text{H}_6$ Params |
|---|---|---:|---:|---:|---:|---:|---|---|---:|---:|
| `s1` | `s1_dv64`, `nodusformer_s1` | 48 | $4 \times 16$ (64) | 16 | 16 | 32 | `dense_v` | `true` | 48 | 329,410 |
| `s1_hybrid` | `s1_hyb64` | 48 | $4 \times 16$ (64) | 16 | 16 | 32 | `hybrid` | `true` | 48 | 329,410 |
| `s2` | `s2_dv96`, `nodusformer_s2` | 64 | $4 \times 24$ (96) | 16 | 24 | 32 | `dense_v` | `true` | 48 | 617,026 |
| `s2_hybrid` | `s2_hyb96` | 64 | $4 \times 24$ (96) | 16 | 24 | 32 | `hybrid` | `true` | 48 | 613,954 |
| `s2_wide` | `s2_dv128`, `s2_128` | 64 | $4 \times 32$ (128) | 16 | 24 | 32 | `dense_v` | `true` | 64 | 759,138 |
| `s2_wide_hybrid` | `s2_hyb128` | 64 | $4 \times 32$ (128) | 16 | 24 | 32 | `hybrid` | `true` | 64 | 750,946 |

Usage across C++, CLI, and Python:

```cpp
ferminet::opt::presets::apply_nodusformer_s1_preset(cfg);       // or apply_nodusformer_s2_preset(cfg)
ferminet::opt::presets::apply_nodusformer_tier_preset(cfg, "s2_wide");
```

```bash
# CLI: compose with any system preset (explicit --config.* overrides still take precedence)
./build_cuda/ferminet_cli --preset=benzene --nodusformer-preset=s2 --optimizer=lifecycle_ekspring --dump_config
./build_cuda/ferminet_cli --preset=ch4 --network=nodusformer_s1 --device=cuda --steps=1000
```

```python
import ferminet_cpp as fc
from nodusformer import make_nodusformer

# 1. Full trainer configuration
cfg = fc.FermiNetConfig.preset("benzene").apply_nodusformer_s2()
# or: cfg.apply_nodusformer_preset("s2_wide")

# 2. Native local-energy factory (explicit kwargs override preset fields)
net = make_nodusformer((21, 21), [6, 1] * 6, preset="s2", device="cuda")
```

---

## 2. Implementation Map

| Component | Path | Key Features |
|---|---|---|
| C++17 CPU Engine | [`include/ferminet/net/nodusformer.hpp`](../include/ferminet/net/nodusformer.hpp), [`src/net/nodusformer.cpp`](../src/net/nodusformer.cpp) | Exact JAX alphabetical PyTree layout, 5-plane 1e & 8-plane pair Jets, $O(N^3)$ low-rank `slogdet`, single-pass KFAC/SPRING VJP, `metric_chol_LT`, HF orbital VJP |
| CUDA GPU Engine | [`include/ferminet/cuda/net.hpp`](../include/ferminet/cuda/net.hpp), [`src/cuda/net_nodusformer.cu`](../src/cuda/net_nodusformer.cu) | `GpuNodusFormer<float\|double>`, batched 5p/8p Jets, FP64-promoted $O(N^3)$ LU `slogdet`/inverse, `DeviceKfacStats`, strided `d_spring_O`, HF orbital-MSE VJP |
| Config / Trainer / CLI / Python | [`src/opt/config.cpp`](../src/opt/config.cpp), [`src/train/trainer.cpp`](../src/train/trainer.cpp), [`src/cuda/trainer.cpp`](../src/cuda/trainer.cpp), [`src/bindings/`](../src/bindings/) (`bind_wavefunctions.cpp`, `bind_cuda_wf.cpp`, `bind_system_config.cpp`) | `network_type = "nodusformer"` (alias `"fast_psiformer_lowrank"`), `apply_nodusformer_preset`, `NodusFormerWavefunction`, `GpuNodusFormerF32`/`F64` |
| Standalone JAX + `folx` Reference | [`python/nodusformer/nodusformer.py`](../python/nodusformer/nodusformer.py) | Self-contained Flax/Haiku-free JAX implementation with custom `folx` Forward-Laplacian rules & KFAC registrations |
| Golden & Unit Tests | [`tests/test_nodusformer.cpp`](../tests/test_nodusformer.cpp), [`tests/test_cuda_nodusformer.cpp`](../tests/test_cuda_nodusformer.cpp), [`python/nodusformer/tests/test_nodusformer_jax.py`](../python/nodusformer/tests/test_nodusformer_jax.py) | Machine-precision `FP64` + `FP32` parity across open-shell, no-LN/no-NJ, `CH4`, and `H2O` (full `805k`-param production config) |

---

## 3. Usage

### CLI (`ferminet_cli`)
```bash
# GPU KFAC training with NodusFormer
./build_cuda/ferminet_cli --preset=ch4 --device=cuda --precision=fp32 \
  --config.network.network_type=nodusformer \
  --config.network.rescale_inputs=true \
  --config.batch_size=4096 --config.optim.optimizer=kfac --steps=1000
```

For a real scalar wavefunction, `--correlated` selects NodusFormer with full
determinants, rescaled inputs, orbital biases, simple electron-electron and
neural pair Jastrows, and EK-SPRING. It keeps the system, determinant count
and low-rank dimensions. Explicit CLI overrides take precedence. Orbital biases
change the parameter layout, so start a new run or use a matching checkpoint.

```bash
./build_cuda/ferminet_cli --preset=ch4 --correlated --device=cuda --config.batch_size=128 --benchmark
```

On SM80+, the standard FP32 Jet path may approximate a projection with three
FP16 products. Use `--precision=pedantic_fp32` to exclude that decomposition.
On builds with CUDA older than 12.6, `FERMINET_EKFAC_HOST_EIGH=1` optionally
groups small (up to 512) KFAC eigenproblems for host FP64 LAPACK instead of
serial cuSOLVER calls. Set BLAS thread counts to fit the CPU allocation.
Benchmark a full eigenbasis refresh cycle: transfers may offset the savings,
and near-degenerate eigenvectors may differ between solvers. CUDA 12.6+
continues to use batched cuSOLVER.

CUDA single-electron trials support dense-V and hybrid attention, output
projections, centered determinant weights and smooth isotropic sigma floors.
Only one-electron rows are reused; the many-body part of V is refreshed for
all electrons. The default multireference cache threshold is 1024 walkers.
On NVIDIA L4, FP32 hybrid batches with at least three trials per walker
use the cache from 128 walkers. For a matched comparison use `FERMINET_SE_FULL_FORWARD=1`
(full) or `0` (incremental when safe). This keeps the same proposals and
acceptance rule. FP32 dense-V with rank at least half the electron count,
unnormalized small Slaters and insufficient shared memory still use the
dense fallback. Unsupported envelopes do not advertise incremental support.

The native trainer supports a finite-range neural pair Jastrow through
`network.nodusformer.pair_jastrow_cutoff` (bohr; default 0 disables the window).
This multiplies its damping by the FiR P4 window, without truncating the cusp
term or the global low-rank attention. The pair list remains dense. The
[O3 example](../tests/golden/o3_multiref.json) uses 24 electrons, a 3.5 bohr
cutoff and hybrid attention. Its zero burn-in is for timing only.

```bash
FERMINET_SE_FULL_FORWARD=0 ./build_cuda/ferminet_cli --device=cuda --precision=fp32 \
  --config=tests/golden/o3_multiref.json --no_pretrain --no_output --steps=126 --print_every=1
```

### Python (`ferminet_cpp`)
```python
import ferminet_cpp as fc

cfg = fc.FermiNetConfig.preset("ch4")
cfg.set("network.network_type", "nodusformer")
cfg.set("network.rescale_inputs", True)
cfg.set("network.jastrow", "simple_ee")
cfg.set("batch_size", 4096)
cfg.set("optim.optimizer", "kfac")

trainer = fc.GpuTrainer(cfg, precision="fp32", device_id=0)
trainer.initialize()
trainer.pretrain(300)
trainer.burn_in(200)
hist = trainer.run(1000)
```

### CUDA walker scheduling

The default QK64/V64 model uses fused shared-memory attention forward and backward for up to 64 electrons when the device has sufficient shared memory. Larger systems retain the general path. The compact first-layer Forward Laplacian supports QK64 with four heads, dense-V updates and no output projection.

When resuming an older checkpoint, explicitly match its `qk_dim`, `attn_mode` and `lowrank_rank`. The old defaults were `8`, `dense_q` and `16`, respectively.

Older native configuration dumps used `[]` for an automatic dense-step schedule. To restore a checkpoint created with that convention, remove `network.nodusformer.dense_steps` or set it to `null`. New configurations use `[]` for zero dense-query layers.

The external batch size sets the number of walkers. Forward, Jet, parameter-gradient and pretraining evaluations choose their internal chunks separately. The first walker of a new evaluation mode contributes to the result and measures peak device-arena use. Later chunks use that measurement and the available GPU memory. KFAC statistics and weighted gradients retain the full-batch normalization.

For FP64 NodusFormer training on an A100, build the native CUDA targets with
`-DFERMINET_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=80`. The CLI and the
Python `ferminet_cpp.GpuTrainer` use the same coordinate-gradient and optimizer
kernels. The following command uses adaptive chunks and five UNR-GHMC proposals
per training step, with the geometry from your system configuration.

```bash
./build_cuda/ferminet_cli --config=system.json --network=nodusformer --precision=fp64 \
  --config.batch_size=4096 --config.optim.optimizer=ekspring \
  --config.mcmc.kernel=unr_ghmc --config.mcmc.steps=5
```

Use `--gpu-workspace-mib=1024` or Python `workspace_mib=1024` to target 1 GiB of chunk scratch. The scheduler also reserves headroom for the CUDA runtime and other allocations. A single walker is the minimum allocation unit. On a bound GPU wavefunction, `last_chunk_sizes` reports the largest forward, Jet, VJP and pretraining chunk actually used in the most recent call to each phase.

### Python local energy

The public `nodusformer` factories run the native forward Laplacian. A CUDA build with a visible GPU selects `GpuNodusFormerF32` and `GpuLocalEnergyF32`. CPU execution selects the C++ `NodusFormerWavefunction` and `LocalEnergyEvaluator` in FP64. Run `python python/example_native.py` from the repository root after building `ferminet_cpp_py` for the same Python interpreter.

```python
from nodusformer import make_nodusformer

net = make_nodusformer((2, 1), [3.0])
params = net.init(42)
energy = net.local_energy(params, [0.5, 0.1, 0.2, -0.4, 0.6, 0.1, 0.2, -0.7, 0.3],
                          atoms=[[0.0, 0.0, 0.0]])
```

The native interface accepts one flat walker or a batch shaped `(B, 3*N)` with shared nuclear coordinates in Bohr. `net.backend` and `net.precision` report the selected device and precision. Pass `device="cpu"`, `device="cuda"` or `precision="fp64"` to override a default. Native initialization returns a flat parameter array in the reference checkpoint order and uses the native RNG. For a numerical comparison, pass the same flat parameters or reference parameter tree to each implementation. The FermiNetData calling form is available through `make_nodusformer_local_energy(net.apply, charges, nspins)(params, key, data)` for real all-electron ground states.

### JAX and folx reference

For JAX transformations or folx reference calculations, import the factories from `nodusformer.jax_reference`. The local-energy factory there defaults to `laplacian_method="folx"`. In a JAX environment with a sibling FermiNet checkout, run `PYTHONPATH=../ferminet python python/example_jax_reference.py`. [Reference example](../python/example_jax_reference.py)

---

## 4. Machine-Precision Parity Verification (CPU, CUDA `sm_89`, JAX `FP64`)

| Golden Case | Params | CPU `FP64` vs JAX (`log / grad / lap / dp`) | GPU `FP64` vs JAX (`log / grad / lap / dp`) | GPU `FP32` vs JAX (`log / lap / dp`) |
|---|---:|---|---|---|
| `nodusformer_li` (3e open-shell) | `23,650` | `2.3e-15 / 2.0e-14 / 2.1e-14 / 3.6e-14` | `2.6e-15 / 1.5e-14 / 2.4e-14 / 2.5e-14` | `8.1e-07 / 9.2e-06 / 3.8e-06` |
| `nodusformer_be_noln_nonj` (4e, no LN/NJ) | `9,176` | `2.1e-15 / 8.5e-15 / 5.5e-15 / 1.4e-14` | `1.1e-15 / 4.0e-15 / 2.4e-15 / 3.0e-15` | `4.1e-07 / 1.9e-06 / 2.1e-06` |
| `nodusformer_ch4` (10e) | `44,546` | `2.1e-14 / 5.7e-13 / 6.3e-13 / 8.3e-13` | `1.8e-14 / 2.9e-13 / 5.1e-13 / 3.0e-13` | `2.3e-06 / 7.3e-05 / 3.4e-05` |
| `nodusformer_h2o_prod` (10e, `embed=64, K=8, R=8`) | `105,314` | `4.2e-16 / 1.3e-14 / 7.5e-15 / 3.5e-14` | `4.2e-16 / 8.7e-15 / 1.1e-14 / 2.7e-15` | `1.3e-07 / 1.9e-07 / 1.0e-06` |
| `H2O` Compact (`embed=256, hd=16, dense=(1,3), K=16, R=16`) | `805,026` | `1.5e-14 / 1.5e-13 / 1.6e-13 / 3.9e-13` | `1.5e-14 / 2.1e-13 / 4.0e-13 / 2.4e-13` | `1.1e-06 / 3.1e-05 / 3.2e-05` |
| `CH4` Multi-Chunk `KFAC / SPRING / HF-MSE / Metric` | `22,562` | Reference | `O=3.0e-13, KFAC=5.5e-13, MSE=1.8e-15, pre=2.8e-17` | `O=2.7e-05, KFAC=4.4e-05, MSE=1.9e-08` |

---

## 5. Production Benchmark Results (Single RTX 4090 24 GB)

All molecules trained with `bs = 4096`, `200k` KFAC steps (`30` MCMC steps/iter), `2.05M` evaluation samples, compact NodusFormer hyperparameters (`L=4, embed_dim=256, H=4, heads_dim=16, qk_dim=8, K=16, R=16, dense_steps=(1,3)`):

| Molecule | $N_e$ | NodusFormer $E$ (Ha) | $\Delta E$ vs CCSD(T) (mHa) | $\Delta E$ vs Psiformer S (mHa) | Peak VRAM |
|---|---:|---:|---:|---:|---:|
| `LiH` | 4 | `-8.070391 ± 0.000042` | `+0.30` | `+0.14` | `2.3 GiB` |
| `Li2` | 6 | `-14.994791 ± 0.000147` | `+0.28` | `+0.07` | `3.6 GiB` |
| `NH3` | 10 | `-56.564527 ± 0.000941` | **`-0.13`** | **`-0.86`** | `2.1 GiB` |
| `CH4` | 10 | `-40.514663 ± 0.000214` | `+0.34` | **`-0.12`** | `2.1 GiB` |
| `CO` | 14 | `-113.325059 ± 0.001706` | `+0.44` | **`-0.90`** | `3.1 GiB` |
| `N2` | 14 | `-109.543205 ± 0.003506` | **`-0.70`** | **`-1.83`** | `3.1 GiB` |
| `C2H4` | 16 | `-78.586695 ± 0.000313` | `+2.11` | `+0.93` | `3.6 GiB` |
| `methylamine` | 18 | `-95.858666 ± 0.001072` | `+6.63` | `+1.83` | `4.2 GiB` |

**Empirical production scaling (`N = 4..24`, `bs = 4096` KFAC + 30-step MCMC, 1× RTX 4090)**:
- Wall-clock step time scales as **$t \propto N^{1.40}$** across all 9 systems (**$t \propto N^{1.70}$** across heavy-atom molecules $N = 10\dots 24$), staying well below 5 GiB VRAM up to 24 electrons on a single 24 GB RTX 4090.
