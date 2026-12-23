# FiR-NodusFormer — Finite-Range Sparse Neural Wavefunction Architecture

**FiR-NodusFormer** (`network_type = "fir_nodusformer"`, alias `"fire_nodusformer"`) combines **FiRE finite-range sparsity** (`arXiv:2504.06087`) with **NodusFormer's** Fast-Slow Loop Transformer and low-rank Slater determinant, making the $O(K N^3)$ Slater LU factorization and inverse the sole cubic term in exact Forward-Laplacian evaluation.

---

## 1. Architecture & Complexity

FiR-NodusFormer preserves **exact 1-hop Jacobian sparsity** $\operatorname{dep}(a_i) \subseteq \{i\} \cup \mathcal{N}_i$ across any number of dense-query layers while maintaining global $C^2(\mathbb{R}^{3N})$ smoothness across every cutoff boundary:

1. **Smooth $p = 4$ $C^2$ Finite-Range Cutoff**:
   - All spatial cutoffs use the cancellation-free factored $p = 4$ polynomial for $x = r / c \in [0, 1)$, $t = 1 - x$:
     $$f_{\text{cut}}(x) = t^3\big(1 + x\,(3 + x\,(6 + 10x))\big), \qquad f_{\text{cut}}(1) = f'_{\text{cut}}(1) = f''_{\text{cut}}(1) = 0,$$
     with division-free $u = r^2$ derivatives $g'(u) = -\frac{30}{c^2} x^2 t^2$ and $g''(u) = -\frac{30}{c^4} t(1 - 2x)$ (zero singularity at $r = 0$).
2. **1e-Sparse 5-Plane Backbone (`g`) with Nuclear Cutoff (`en_cutoff`)**:
   - Each electron $i$ aggregates only nuclei $m \in \mathcal{N}_{\text{en}}(i)$ within `en_cutoff` (default `20.0` Bohr; `<= 0` disables), multiplying raw 1e features by $g_{\text{en}}(u_{im})$ before sparse atom-block projection into `embed` ($O(N k_{\text{en}} d_g)$) and a 5-plane residual MLP backbone (`embed_dim = 256`, `num_layers = 4`).
   - Orbital envelopes (`envelope_1e`, `envelope_lr`) default to global multi-atom envelopes (`envelope_cutoff = 0.0`) to preserve delocalized orbitals, and support an optional $C^2$ radial cutoff when `envelope_cutoff > 0.0`.
3. **1-Hop Cutoff-Sparse Self-Anchored Fast-Slow Loop Attention (`attn_l0` + `dense_steps`)**:
   - Pair RBFs (16 spin-separated smooth channels, 32 dims) and `pair_w` attention bias are evaluated only on active unordered electron pairs $\mathcal{E}_u$ within `ee_cutoff` (default `5.0` Bohr), yielding $E = 2 E_u$ directed edges.
   - Keys and values $(K_j, V_j)$ are projected strictly from the 1e-sparse backbone $g_j$ in both `attn_l0` and all `dense_steps`, while queries are self-anchored ($c_{ii} = 1$) and cutoff-weighted ($w_{ij} = c_{ij} \exp(\ell_{ij} - m_i)$).
   - Forward-Laplacian propagation uses an exact singularity-free quotient rule (no $\log f_{\text{cut}}$) over the $N + E$ active 1-hop Jacobian slots and factored local covariances in `dense_steps`, avoiding any $O(n_{\text{nb}}^2)$ loop.
4. **Sparse-Row Low-Rank Slater Determinant ($A^{(k)} = A^{(k)}_{1e}(g) + P^{(k)}(a) V^{(k)}$)**:
   - Uses FP64-promoted LU factorization and inverse with near-node rescue (`determinants = 16`, `lowrank_rank = 16`).
   - Low-rank Forward-Laplacian contractions ($C_{e,\gamma} = B\,\delta P_{e,\gamma}$ and cross term $q_{12}$) touch only reverse-support rows $i \in \bar{\mathcal{N}}_e$ via symmetric CSR.
5. **Three-Term Post-Determinant Jastrow**:
   - **Analytic `simple_ee` cusp** (`JastrowKind::kSimpleEE`, default).
   - **Cutoff-sparse bounded neural pair Jastrow** (`use_neural_pair_jastrow = true`): 8-plane pair MLP damped by $\frac{s}{1 + u / r_0^2} g_J(u)$ over active pairs within `jastrow_cutoff` (inherits `ee_cutoff` when `<= 0`).
   - **FiRE $O(N)$ spin-separated Global Register Cross-Attention Jastrow** (`use_register_jastrow = true`): spin-separated max-shifted register pooling (`num_registers = 16`, `register_dim = 16`) followed by a 2-layer SiLU MLP (`register_mlp_dim = 128`) and learnable scalar `reg_scale` (initialized to `0.0`).
6. **CPU Single-Electron Woodbury Updates**:
   - `FirNodusFormerWavefunction` implements exact incremental single-electron updates (`supports_single_electron() == true`) updating only $\mathcal{U} = \{\iota\} \cup \mathcal{N}_{\text{old}}(\iota) \cup \mathcal{N}_{\text{new}}(\iota)$ with rank-$|\mathcal{U}|$ Woodbury determinant ratios and rank-$|\mathcal{U}|$ inverse updates.

### Asymptotic Complexity Summary

Let $N = N_e$, $k_{\text{en}} = \overline{|\mathcal{N}_{\text{en}}(i)|}$, $n_{\text{nb}} = \overline{|\mathcal{N}_i|}$, $E = \sum_i |\mathcal{N}_i| = O(N n_{\text{nb}})$, $E_u = E/2$, $K = k_{\text{tot}}$, $R = \text{lowrank\_rank}$, $H = \text{num\_heads}$.

| Stage | Primal | Forward-Laplacian Jet | Parameter VJP |
|---|---|---|---|
| 1e Features & `embed` (`en_cutoff > 0`) | $O(N k_{\text{en}} d_g)$ | $O(N k_{\text{en}} d_g)$ | $O(N k_{\text{en}} d_g)$ |
| 1e Backbone MLP (`g`, 5-plane) | $O(L N d_g^2)$ | $O(L N d_g^2)$ | $O(L N d_g^2)$ |
| Active Pair RBF + `pair_w` | $O(E_u H)$ | $O(E_u H)$ | $O(E_u H)$ |
| `attn_l0` + `dense_steps` (1-hop, factored) | $O(H(N+E)(d_{qk}+d_v))$ | $O(H(N+E)(d_{qk}^2 + d_{qk} d_v))$ | $O(H(N+E)(d_{qk}+d_v))$ |
| `dense_mlp`, `RMSNorm`, `orbital_lr` | $O(N d_a^2 + N d_a K R)$ | $O((N+E)(d_a^2 + d_a K R))$ | $O(N d_a^2 + N d_a K R)$ |
| Slater Primal LU + Inv | $O(K N^3)$ | $O(K N^3)$ *(sole $O(N^3)$ term)* | $O(K N^3)$ |
| Slater FL Contractions (`t1,q11,t2,q22,q12`) | — | $O(3 K n_{\text{nb}} N^2 + 3 K N n_{\text{nb}} R^2)$ | — |
| Cutoff-Sparse Neural Pair Jastrow | $O(E_u^{(J)} d_h)$ | $O(E_u^{(J)} d_h)$ | $O(E_u^{(J)} d_h)$ |
| Global Register Cross-Attention Jastrow | $O(N N_{\text{reg}} d_{\text{reg}} + N_{\text{reg}} d_{\text{reg}} d_{\text{mlp}})$ | $O((N+E) N_{\text{reg}} d_{\text{reg}} + N N_{\text{reg}} d_{\text{reg}} d_{\text{mlp}})$ | $O(N N_{\text{reg}} d_{\text{reg}} + N_{\text{reg}} d_{\text{reg}} d_{\text{mlp}})$ |
| CPU Single-Electron Woodbury Ratio / Accept | $O(K |\mathcal{U}|^2 N + K |\mathcal{U}|^3)$ / $O(K |\mathcal{U}| N^2 + K |\mathcal{U}|^3)$ | — | — |

---

## 2. Implementation Map

| Component | Path | Key Features |
|---|---|---|
| C++17 CPU Engine | [`include/ferminet/net/fir_nodusformer.hpp`](../include/ferminet/net/fir_nodusformer.hpp), [`src/net/fir_nodusformer.cpp`](../src/net/fir_nodusformer.cpp) | Exact alphabetical parameter tree, smooth $p=4$ $C^2$ cutoffs, 1-hop sparse Forward-Laplacian Jet (`metric_chol_LT` supported), sparse-row low-rank Slater, sparse KFAC/SPRING VJP, HF orbital VJP, Woodbury 1e updates |
| CUDA GPU Engine | [`include/ferminet/cuda/net.hpp`](../include/ferminet/cuda/net.hpp), [`src/cuda/net_fir_nodusformer.cu`](../src/cuda/net_fir_nodusformer.cu) | `GpuFirNodusFormer<float\|double>`, fixed-cap CUDA Graph caching with exact-CSR overflow fallback, compacted-edge cuBLAS GEMMs for Jet/VJP/Pretrain, bit-consistent sparse `DeviceKfacStats`, strided `d_spring_O` |
| Config / Trainer / CLI / Python | [`include/ferminet/opt/config.hpp`](../include/ferminet/opt/config.hpp), [`src/opt/config.cpp`](../src/opt/config.cpp), [`src/train/trainer.cpp`](../src/train/trainer.cpp), [`src/cuda/trainer.cpp`](../src/cuda/trainer.cpp), [`src/bindings/`](../src/bindings/) (`bind_wavefunctions.cpp`, `bind_cuda_wf.cpp`, `bind_system_config.cpp`) | `network_type = "fir_nodusformer"`, `apply_fir_nodusformer_preset`, `FirNodusFormerConfig`, `FirNodusFormerWavefunction`, `GpuFirNodusFormerF32`/`F64` |
| Native Python Local Energy | [`python/nodusformer/native.py`](../python/nodusformer/native.py), [`python/nodusformer/__init__.py`](../python/nodusformer/__init__.py) | `make_fir_nodusformer`, `make_fir_nodusformer_local_energy` |
| Unit & Chunk Tests | [`tests/test_fir_nodusformer.cpp`](../tests/test_fir_nodusformer.cpp), [`tests/test_cuda_fir_nodusformer.cpp`](../tests/test_cuda_fir_nodusformer.cpp), [`tests/test_opt.cpp`](../tests/test_opt.cpp), [`tests/test_cuda_walker_chunks.py`](../tests/test_cuda_walker_chunks.py) | FD grad/lap/VJP/orbital-MSE parity, $C^2$ cutoff smoothness, CPU↔GPU FP64/FP32/TF32 parity, overflow fallback & chunk invariance, config validation & JSON round-trip |

---

## 3. Configuration Reference (`network.fir_nodusformer.*`)

| Key (`network.fir_nodusformer.<key>`) | Default | Constraint / Semantics |
|---|---:|---|
| `num_layers` | `4` | `>= 1` |
| `embed_dim` | `256` | `>= 1` |
| `num_heads` | `4` | `>= 1` |
| `heads_dim` | `16` | `>= 1` (`many_body_dim = num_heads * heads_dim`) |
| `qk_dim` | `8` | `>= 1` |
| `mlp_hidden_dims` | `[256]` | all entries `>= 1` |
| `dense_steps` | `null` | `null` derives schedule (`{mid, L-1}` for $L > 1$); `[]` uses `0` dense-query layers; each entry $0 < s < L$ |
| `use_layer_norm` | `true` | Analytic RMSNorm on 1e and many-body streams |
| `lowrank_rank` | `16` | `>= 1` |
| `use_neural_pair_jastrow` | `true` | Enable cutoff-sparse bounded neural pair Jastrow |
| `pair_jastrow_ctx_dim` | `16` | `>= 1` when `use_neural_pair_jastrow=true` |
| `pair_jastrow_hidden_dim` | `48` | `>= 1` when `use_neural_pair_jastrow=true` |
| `pair_jastrow_scale` | `0.2` | finite |
| `pair_jastrow_r0` | `3.5` | finite and `> 0` (Bohr) |
| `ee_cutoff` | `5.0` | finite and `> 0` (Bohr) |
| `en_cutoff` | `20.0` | finite (`<= 0` disables e-n cutoff) |
| `envelope_cutoff` | `0.0` | finite (`<= 0` keeps global multi-atom envelopes) |
| `jastrow_cutoff` | `0.0` | finite (`<= 0` inherits `ee_cutoff`) |
| `max_ee_neighbors` | `64` | `>= 0` (`0` sets cap to `N_e - 1`; CUDA Graph capacity hint only, never silently drops pairs) |
| `max_en_neighbors` | `64` | `>= 0` (`0` sets cap to `N_a`; CUDA Graph capacity hint only) |
| `use_register_jastrow` | `true` | Enable FiRE $O(N)$ spin-separated global register cross-attention Jastrow |
| `num_registers` | `16` | `>= 1` when `use_register_jastrow=true` |
| `register_dim` | `16` | `>= 1` when `use_register_jastrow=true` |
| `register_mlp_dim` | `128` | `>= 1` when `use_register_jastrow=true` |

### Top-Level Constraints
- Requires 3D open-boundary geometry (`system.ndim == 3`, PBC disabled).
- Requires real, non-spinor, full-determinant wavefunctions (`!network.spinor`, `!network.complex_output`, `network.full_det == true`, `network.determinants >= 1`).
- `network.jastrow` must be `"default"` (maps to `"simple_ee"`), `"simple_ee"`, or `"none"` (`"spatial_ee"` is rejected).
- `network.envelope` must be a pre-determinant molecular envelope: `"isotropic"`, `"diagonal"`, `"full"`, `"bottleneck"`, or `"null"` (pre-orbital `"sto"`/`"sto_poly"` and PBC `"multiwave"` are rejected).

---

## 4. Usage

### CLI (`ferminet_cli`)
```bash
# Inspect full resolved FiR-NodusFormer JSON config
./build_cuda/ferminet_cli --preset=ch4 --network=fir_nodusformer --dump_config

# GPU KFAC training with FiR-NodusFormer on an idle GPU
./build_cuda/ferminet_cli --preset=ch4 --device=cuda --gpu=3 --precision=fp32 \
  --network=fir_nodusformer --config.network.rescale_inputs=true \
  --config.network.fir_nodusformer.ee_cutoff=5.0 \
  --config.network.fir_nodusformer.en_cutoff=20.0 \
  --config.batch_size=4096 --config.optim.optimizer=kfac --steps=1000

# FP64 EK-SPRING + UNR-GHMC on a custom extended system JSON
./build_cuda/ferminet_cli --config=system.json --device=cuda --gpu=3 --precision=fp64 \
  --network=fir_nodusformer --config.batch_size=4096 \
  --config.optim.optimizer=ekspring --config.mcmc.kernel=unr_ghmc --config.mcmc.steps=5

# Throughput benchmark (no disk output)
./build_cuda/ferminet_cli --preset=ch4 --device=cuda --gpu=3 --precision=fp32 \
  --network=fir_nodusformer --config.batch_size=4096 --benchmark --bench_iters=5
```

### Python (`ferminet_cpp`)
```python
import numpy as np
import ferminet_cpp as fc

# 1. End-to-end GPU training via FermiNetConfig + GpuTrainer
cfg = fc.FermiNetConfig.preset("ch4")
cfg.set("network.network_type", "fir_nodusformer")
cfg.set("network.rescale_inputs", True)
cfg.set("network.jastrow", "simple_ee")
cfg.set("network.fir_nodusformer.ee_cutoff", 5.0)
cfg.set("network.fir_nodusformer.en_cutoff", 20.0)
cfg.set("batch_size", 1024)
cfg.set("optim.optimizer", "spring")

trainer = fc.GpuTrainer(cfg, precision="fp32", device_id=3, seed=42, verbose=True, write_outputs=False)
trainer.initialize()
trainer.pretrain(300)
trainer.burn_in(200)
hist = trainer.run(500)

# 2. Direct CPU/GPU wavefunction construction & CUDA neighbor-cap inspection
ctx = fc.CudaContext(device_id=3, arena_mb=256, precision="fp32")
mol = fc.SystemSpec([fc.Atom("C", 6, [0.0, 0.0, 0.0])], [4, 2])
fcfg = fc.FirNodusFormerConfig()
fcfg.ee_cutoff = 5.0
fcfg.max_ee_neighbors = 32

wf_cpu = fc.FirNodusFormerWavefunction(mol, fcfg, seed=42)
assert wf_cpu.supports_single_electron
wf_gpu = fc.GpuFirNodusFormerF32(wf_cpu, ctx=ctx)
ham_gpu = fc.GpuLocalEnergyF32(mol, ctx=ctx)

pos = np.random.default_rng(0).normal(size=(256, mol.coord_dim()))
e_local = ham_gpu.local_energy(wf_gpu, pos)
print("caps:", wf_gpu.ee_neighbor_cap, wf_gpu.en_neighbor_cap, "fallbacks:", wf_gpu.overflow_fallback_count)
```

### Native Python Local Energy (`nodusformer`)
```python
from nodusformer import make_fir_nodusformer, make_fir_nodusformer_local_energy

net = make_fir_nodusformer((2, 1), [3.0], device="cuda", precision="fp32", device_id=3, ee_cutoff=5.0)
params = net.init(42)
energy = net.local_energy(
    params,
    positions=[0.5, 0.1, 0.2, -0.4, 0.6, 0.1, 0.2, -0.7, 0.3],
    atoms=[[0.0, 0.0, 0.0]],
)
```

---

## 5. CUDA Execution & Scheduling

- **Fixed-Cap CUDA Graphs + Exact-CSR Overflow Fallback (`eval_log_psi`, `eval_val_grad`)**:
  - `max_ee_neighbors` and `max_en_neighbors` size deterministic fixed-capacity neighbor tables inside captured CUDA Graphs with zero host-device synchronization during replay.
  - Whenever an unthermalized or clustered walker exceeds the capacity hint, an atomic device flag triggers an automatic exact dynamic-CSR re-evaluation for that chunk (tracked via `overflow_fallback_count` and cleared with `reset_overflow_fallback_count()`), guaranteeing exact physics with zero silently dropped pairs.
- **Compacted-Edge cuBLAS GEMMs (`eval_jet`, `eval_param_grad`, `eval_orbitals_mse_grad`)**:
  - Active edges and active 1-hop Jacobian slots are compacted across each chunk so cuBLAS GEMMs execute on the exact active row counts ($M = E_{u,\text{tot}}$ or $3(B_c N_e + E_{\text{dir,tot}})$) with zero wasted padded FLOPs.
  - Arena probing uses deterministic worst-case per-walker capacities (`max(actual, B_c * cap)`) so adaptive `walker_chunks()` sizing remains sound and chunk-invariant.
- Use `--gpu-workspace-mib=N` (CLI) or `workspace_mib=N` / `wf.set_workspace_budget(bytes)` (Python) to cap per-chunk scratch memory, and inspect `wf.last_chunk_sizes` for the largest chunk sizes actually used per phase.
