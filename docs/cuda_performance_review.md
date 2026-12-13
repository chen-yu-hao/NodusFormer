# CUDA performance review

The reference build is commit `50d0fa9`, Release, CUDA 12.4, SM 90, on an
NVIDIA H200. The profiling workload was CH4 with 4096 walkers, NodusFormer,
FP32 and KFAC. Timings use the CLI's CUDA events on the context stream.
The standalone VJP has different inputs and tape reuse from a training step.
Do not add the stage timings to estimate the total.

## Findings

| Path | Observation and action |
| --- | --- |
| NodusFormer forward | The dense MLP copied a strided slice of the packed QKV matrix to a compact temporary. Read the original slice with its leading dimension. For CH4 FP32 at full batch and width 256 this removes a 40 MiB copy per dense layer per forward call. The allocator can retain its slabs, so this is not a prediction of peak VRAM. |
| RMSNorm | The forward-only 256-wide residual path evaluated tanh twice. Retain eight residuals per lane across the reduction. Keep the taped outputs and other widths on the general path. |
| Attention | For at most 32 electrons with QK width 8 and value width 64, map one key to each lane. Shuffle probabilities and compute two output columns per lane. Preserve the query scaling, pair bias, probability layout and key order. |
| MCMC and drift | The forward and coordinate VJP graph budgets and the eager arena budget can use a single free-memory snapshot per scheduling decision. Preserve independent reusable storage, per-mode calibration, explicit caps and capture handling. A new graph bucket can still query free memory before allocating. |
| Jet and FiR | Clamp the Jet graph key to the calibrated workspace limit and report the captured chunk size on replay. Update the VJP maximum when FiR reuses cached CSR partitions. Stale partition sizes made the original walker chunk test fail. |
| Shared linear VJP | For contiguous rows with at least 256 elements per walker, assign each walker its own grid row. This removes two per-element 64-bit divisions. Padded matrices, small rows and batches exceeding the grid height retain the general indexing. |
| Adam, LAMB, KFAC | Finish the clipping calculation in the FP64 reduction on the update stream. Reuse the temporary partial sums and download the scale with the step statistics. This removes one host dependency per clipped Adam/LAMB step and per nonempty KFAC step. |

## Scope and tradeoffs

Nsight Systems with CUDA graph node tracing attributed 14.7% of the
profiled kernel time to `fused_waa_tanh_rmsnorm_3xfp16_v2_kernel`, 6.7% to
`factored_dense_q_compact_c256_kernel` and 6.7% to
`biased_attention_primal_strided_kernel`. These percentages include
warmup and the CLI stage mix. They do not represent fractions of a
single training step.

## Measured results

Both binaries ran on GPU 0 with no other compute process detected at the
start of each invocation. The CLI used seed 42, three burn-in sweeps,
KFAC and four host threads. CH4 used five pairs with 15 iterations per
stage. N2 used three pairs with 12 iterations per stage. Each entry
shows baseline and candidate medians in ms, followed by the reduction.

| Stage | CH4 FP32, B=4096 | N2 FP64, B=1024 |
| --- | --- | --- |
| Forward | 5.339 to 4.768 (10.69%) | 2.479 to 2.163 (12.75%) |
| Local energy | 65.362 to 65.281 (0.12%) | 32.230 to 32.260 (-0.09%) |
| MCMC | 59.978 to 54.062 (9.86%) | 27.742 to 24.111 (13.09%) |
| Parameter VJP | 15.271 to 15.097 (1.14%) | 5.522 to 5.443 (1.43%) |
| Training step | 173.708 to 166.935 (3.90%) | 93.659 to 89.943 (3.97%) |

The training step improved in all five CH4 pairs and two of three N2
pairs. Median paired savings were 6.466 and 4.099 ms respectively.
The local energy and VJP differences were small relative to run-to-run
variation. Separate CH4 trials with another process on GPU 0 ranged from
a 4.83% slowdown to a 4.03% reduction in median step time. One trial
spanned a change in the other process's activity.

In separate five-iteration CH4 traces with one burn-in sweep, the
baseline on GPU 4 and candidate on GPU 0 had identical attention and
residual kernel counts. Mean duration fell from 214.8 to 153.8 us for
attention and 65.9 to 37.7 us for the fused residual kernel. Weighted
row scaling took 7.09 ms total before and 5.39 ms across both paths after.
There were 190 vs 350 free-memory queries and 64 vs 70 stream synchronizations
in the candidate vs baseline. Counts include setup. CUDA API durations
can include waiting for earlier stream work.

## Numerical checks

Fixed-position comparisons with the original extension used 2, 10, 14,
32 and 33 electrons in FP32 and FP64, with five walkers and a chunk of
three. Signs agreed. Across log amplitudes, coordinate derivatives,
Laplacians, parameter gradients and per-walker scores, the largest
`max(abs(new-old)) / max(1, max(abs(old)))` was below 1e-7 in FP32 and
3e-16 in FP64. Compute Sanitizer memcheck reported zero errors for the
two modified forward kernels in these runs.

Two tests also failed in a separate build of the original commit.
The 20-electron FP32 single-electron comparison without layer norm or
dense layers gave a scaled log-amplitude discrepancy of 5.02e-4 against
a 1e-4 threshold. At move index 11 the incremental and full FP32 results
were -20.03167 and -20.02162, while the FP64 full result was -20.02539.
The He EK-SPRING convergence check on the original GPU 0 build exceeded
its 2 mHa threshold in both precisions (+2.774 and +2.646 mHa). On GPU 0
the final build gave +2.774 and +3.353 mHa respectively. The FP64
difference cannot be attributed to a particular change or to training
variability from this one pair. The optimization leaves the thresholds
and training schedules unchanged. The full CTest run passed 26 of 28
tests. The final GPU 0 rerun passed 12 of 14 CUDA tests with the same
two failures.

- Adding one shared-memory column to the two compact Jet key tiles did
  not give a consistent improvement across CH4, N2 and C2H4. The change
  was discarded. The fused tensor-core kernel and the Slater precision
  policy are unchanged.
- On a separate 1024-walker Jet sweep, increasing the chunk from 256 to
  1024 lowered CH4 FP32 time from about 18.3 to 16.9 ms. The trainer
  already uses 1024 for CH4. For N2 and C2H4, increasing the trainer's
  512 limit to 1024 gave only a small improvement at higher memory cost.
  No global increase was made.
- KFAC already batches small factorizations. Its numerical recovery path,
  SPRING-family solves, sampler adaptation and nonlocal ECP sizing all
  use host decisions. Their synchronizations need separate profiling
  with those workloads before changing the control flow.
- The other wavefunctions, symmetry, excited states, core holes, FDE,
  relativistic and spinor paths were covered by the module-level scan
  and regression suite. The NodusFormer forward speedups should not be
  extrapolated to them.

## Reproduction

Build both CLIs with the same toolchain. Set `BASELINE` to the old binary
and `GPU` to an idle physical GPU index after checking `nvidia-smi`.
The comparison alternates process order and checks for active compute
processes before each invocation. It prints individual samples and the
percentage reduction in median milliseconds.

```bash
conda activate nodusformer
nvidia-smi
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 python tests/golden/compare_cuda_cli.py \
  "$BASELINE" build_cuda/ferminet_cli --gpu "$GPU" \
  --preset ch4 --batch 4096 --precision fp32 --pairs 5 --iters 15
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 python tests/golden/compare_cuda_cli.py \
  "$BASELINE" build_cuda/ferminet_cli --gpu "$GPU" \
  --preset n2 --batch 1024 --precision fp64 --pairs 3 --iters 12
```

For kernel attribution add `nsys profile --trace=cuda --cuda-graph-trace=node
--sample=none --cpuctxsw=none` before a single CLI benchmark command.
Use unprofiled runs for timing comparisons.
