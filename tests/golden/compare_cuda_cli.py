"""Compare two ferminet_cli builds on the same GPU. Emit JSON lines."""
import argparse
import json
import os
from pathlib import Path
import statistics
import subprocess


STAGES = ("log_psi (forward)", "local_energy (E_L)", "mcmc sweep",
          "param_grad (VJP)", "train step (total)")


def measure(executable, gpu, flags, allow_shared):
    processes = subprocess.check_output(
        ["nvidia-smi", "-i", str(gpu), "--query-compute-apps=pid", "--format=csv,noheader"],
        text=True,
    )
    if processes.strip() and not allow_shared:
        raise SystemExit(f"GPU {gpu} has active compute processes. Stopping.")
    output = subprocess.check_output(
        [str(executable.resolve()), "--device=cuda", "--gpu=0", "--benchmark", *flags],
        env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu)), text=True,
    )
    times = {}
    for line in output.splitlines():
        fields = line.rsplit(maxsplit=2)
        if len(fields) == 3 and fields[0] in STAGES:
            times[fields[0]] = float(fields[1])
    if times.keys() != set(STAGES):
        raise ValueError(f"Incomplete CLI benchmark output\n{output}")
    return times


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--allow-shared", action="store_true",
                        help="Run on an explicitly shared GPU. Timings may be noisy.")
    parser.add_argument("--pairs", type=int, default=5)
    parser.add_argument("--iters", type=int, default=10)
    parser.add_argument("--network", default="nodusformer")
    parser.add_argument("--preset", default="ch4")
    parser.add_argument("--batch", type=int, default=4096)
    parser.add_argument("--precision", choices=("fp32", "tf32", "fp64"), default="fp32")
    parser.add_argument("--optimizer", default="kfac")
    args = parser.parse_args()
    if min(args.pairs, args.iters, args.batch) < 1 or args.gpu < 0:
        parser.error("Use positive pairs, iters and batch, and a nonnegative GPU index.")
    flags = [f"--network={args.network}", f"--precision={args.precision}",
             f"--preset={args.preset}", f"--config.batch_size={args.batch}",
             f"--config.optim.optimizer={args.optimizer}", f"--bench_iters={args.iters}",
             "--config.mcmc.burn_in=3", "--seed=42"]
    runs = {"baseline": [], "candidate": []}
    for pair in range(args.pairs):
        for name in (reversed(runs) if pair % 2 else runs):
            times = measure(getattr(args, name), args.gpu, flags, args.allow_shared)
            runs[name].append(times)
            print(json.dumps(dict(pair=pair, build=name, ms=times)), flush=True)
    medians = {name: {s: statistics.median(row[s] for row in rows) for s in STAGES}
               for name, rows in runs.items()}
    reduction = {s: round(100 * (1 - medians["candidate"][s] / base), 2) if base else None
                 for s, base in medians["baseline"].items()}
    paired = {s: statistics.median(a[s] - b[s] for a, b in zip(runs["baseline"], runs["candidate"]))
              for s in STAGES}
    print(json.dumps(dict(gpu=args.gpu, allow_shared=args.allow_shared, flags=flags,
                          median_ms=medians, time_reduction_pct=reduction,
                          median_paired_saving_ms=paired)))


if __name__ == "__main__":
    main()
