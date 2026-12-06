#!/usr/bin/env bash
set -euo pipefail

PY="/home/lyl/anaconda3/envs/ferminet-gpu/bin/python3"
GDIR="/data2/lyl/VMC/ferminet_cpp/tests/golden"
H2H28="$GDIR/data/h2h_pinned_28c.jsonl"
H2H56="$GDIR/data/h2h_pinned_56c.jsonl"
CONV="$GDIR/data/convergence_pinned_28c.jsonl"

rm -f "$H2H28" "$H2H56" "$CONV" /tmp/h2h_smoke2.jsonl

run_pair_28c() {
  local sys=$1 arch=$2 b=$3 stages=$4 jopts=$5
  echo "=== [28c Socket-1] $sys | $arch | B=$b | stages=$stages ==="
  taskset -c 28-55 env JAX_PLATFORMS=cpu OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    "$PY" "$GDIR/h2h_bench.py" --side jax --system "$sys" --arch "$arch" --batch "$b" \
    --stages "$stages" --optimizers "$jopts" --out "$H2H28" 2>&1 | { grep -v "^WARNING" || true; }
  taskset -c 28-55 env OMP_NUM_THREADS=28 OMP_PROC_BIND=close OMP_PLACES=cores OMP_WAIT_POLICY=PASSIVE \
    "$PY" "$GDIR/h2h_bench.py" --side cpp --system "$sys" --arch "$arch" --batch "$b" \
    --stages "$stages" --optimizers "adam,kfac,spring" --out "$H2H28"
}

run_pair_56c() {
  local sys=$1 arch=$2 b=$3 stages=$4 jopts=$5
  echo "=== [56c Dual-Socket] $sys | $arch | B=$b | stages=$stages ==="
  taskset -c 0-55 env JAX_PLATFORMS=cpu OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    "$PY" "$GDIR/h2h_bench.py" --side jax --system "$sys" --arch "$arch" --batch "$b" \
    --stages "$stages" --optimizers "$jopts" --out "$H2H56" 2>&1 | { grep -v "^WARNING" || true; }
  taskset -c 0-55 env OMP_NUM_THREADS=56 OMP_PROC_BIND=close OMP_PLACES=cores OMP_WAIT_POLICY=PASSIVE \
    "$PY" "$GDIR/h2h_bench.py" --side cpp --system "$sys" --arch "$arch" --batch "$b" \
    --stages "$stages" --optimizers "adam,kfac,spring" --out "$H2H56"
}

# 1. Single-socket 28-core interleaved head-to-head matrix (Socket 1: CPUs 28-55)
run_pair_28c He      ferminet  64  "forward,energy,mcmc,train" "adam,kfac,spring"
run_pair_28c He      ferminet  256 "forward,energy,mcmc,train" "adam,kfac,spring"
run_pair_28c Be      ferminet  64  "forward,energy,mcmc,train" "adam,kfac,spring"
run_pair_28c Be      ferminet  256 "forward,energy,mcmc,train" "adam,kfac,spring"
run_pair_28c C       ferminet  64  "forward,energy,mcmc,train" "adam,kfac,spring"
run_pair_28c C       ferminet  256 "forward,energy,mcmc,train" "adam,kfac,spring"
run_pair_28c C_ccecp ferminet  64  "forward,energy,mcmc"       "adam"
run_pair_28c C_ccecp ferminet  256 "forward,energy,mcmc"       "adam"
run_pair_28c CH4     ferminet  64  "forward,energy,mcmc,train" "adam,kfac,spring"
run_pair_28c CH4     ferminet  256 "forward,energy,mcmc,train" "adam,spring"
run_pair_28c N2      ferminet  64  "forward,energy,mcmc,train" "adam,spring"
run_pair_28c N2      ferminet  256 "forward,energy,mcmc,train" "adam,spring"

run_pair_28c He      psiformer 64  "forward,energy,mcmc,train" "adam,spring"
run_pair_28c He      psiformer 256 "forward,energy,mcmc"       "adam"
run_pair_28c Be      psiformer 64  "forward,energy,mcmc"       "adam"
run_pair_28c Be      psiformer 256 "forward,energy,mcmc"       "adam"
run_pair_28c C       psiformer 64  "forward,energy,mcmc,train" "adam,spring"
run_pair_28c C       psiformer 256 "forward,energy,mcmc,train" "adam,spring"
run_pair_28c C_ccecp psiformer 64  "forward,energy,mcmc"       "adam"
run_pair_28c C_ccecp psiformer 256 "forward,energy,mcmc"       "adam"
run_pair_28c CH4     psiformer 64  "forward,energy,mcmc,train" "adam,spring"
run_pair_28c CH4     psiformer 256 "forward,energy,mcmc"       "adam"
run_pair_28c N2      psiformer 64  "forward,energy,mcmc"       "adam"
run_pair_28c N2      psiformer 256 "forward,energy,mcmc"       "adam"

# 2. Dual-socket 56-core interleaved head-to-head scaling check (CPUs 0-55)
run_pair_56c C       ferminet  256 "forward,energy,mcmc,train" "adam,spring"
run_pair_56c C       psiformer 256 "forward,energy,mcmc,train" "adam,spring"
run_pair_56c CH4     ferminet  256 "forward,energy,mcmc,train" "adam,spring"
run_pair_56c CH4     psiformer 256 "forward,energy,mcmc"       "adam"
run_pair_56c N2      ferminet  256 "forward,energy,mcmc"       "adam"
run_pair_56c N2      psiformer 256 "forward,energy,mcmc"       "adam"

# 3. Energy convergence vs wall-clock time (He 2e & Be 4e, B=512, Socket 1 28c)
for opt in spring kfac adam; do
  echo "=== [Convergence 28c] He | opt=$opt | B=512 | steps=250 ==="
  taskset -c 28-55 env OMP_NUM_THREADS=28 OMP_PROC_BIND=close OMP_PLACES=cores OMP_WAIT_POLICY=PASSIVE \
    "$PY" "$GDIR/convergence_bench.py" --side cpp --system He --optimizer "$opt" --steps 250 --batch 512 --out "$CONV"
  taskset -c 28-55 env JAX_PLATFORMS=cpu OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    "$PY" "$GDIR/convergence_bench.py" --side jax --system He --optimizer "$opt" --steps 250 --batch 512 --out "$CONV" 2>&1 | { grep -v "^WARNING" || true; }
done

for opt in spring kfac; do
  echo "=== [Convergence 28c] Be | opt=$opt | B=512 | steps=300 ==="
  taskset -c 28-55 env OMP_NUM_THREADS=28 OMP_PROC_BIND=close OMP_PLACES=cores OMP_WAIT_POLICY=PASSIVE \
    "$PY" "$GDIR/convergence_bench.py" --side cpp --system Be --optimizer "$opt" --steps 300 --batch 512 --out "$CONV"
  taskset -c 28-55 env JAX_PLATFORMS=cpu OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    "$PY" "$GDIR/convergence_bench.py" --side jax --system Be --optimizer "$opt" --steps 300 --batch 512 --out "$CONV" 2>&1 | { grep -v "^WARNING" || true; }
done

rm -rf "$GDIR/data/h2h_cache"
echo "=== ALL BENCHMARKS COMPLETED SUCCESSFULLY ==="
