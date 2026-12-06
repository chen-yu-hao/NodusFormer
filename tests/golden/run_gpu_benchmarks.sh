#!/usr/bin/env bash
set -euo pipefail

# Must execute on cn64 with CUDA_VISIBLE_DEVICES=7 and taskset -c 0-7
PY="/home/lyl/anaconda3/envs/ferminet-gpu/bin/python3"
GDIR="/data2/lyl/VMC/ferminet_cpp/tests/golden"
H2H="$GDIR/data/gpu_h2h_rtx4090.jsonl"
CONV="$GDIR/data/gpu_convergence_rtx4090.jsonl"

export CUDA_VISIBLE_DEVICES=7
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export JAX_DEFAULT_MATMUL_PRECISION=highest
export TMPDIR=/scratch/lyl/ferminet_cpp_gpu7/tmp
export OMP_NUM_THREADS=4
export LD_LIBRARY_PATH="/home/xdy/software/cuda-11.8/lib64:/home/lyl/anaconda3/lib:${LD_LIBRARY_PATH:-}"

mkdir -p -m 700 "$TMPDIR"
rm -rf /scratch/lyl/ferminet_cpp_gpu7/h2h_gpu_cache /scratch/lyl/ferminet_cpp_gpu7/smoke*.jsonl
rm -f "$H2H" "$CONV"

run_h2h() {
  local prec=$1 sys=$2 arch=$3 b=$4 stages=$5 jopts=$6 copts=$7 mala_flag=$8
  echo "=== [GPU7 $prec] $sys | $arch | B=$b | stages=$stages ==="
  "$PY" "$GDIR/h2h_gpu_bench.py" --side jax --precision "$prec" --system "$sys" --arch "$arch" \
    --batch "$b" --stages "$stages" --optimizers "$jopts" $mala_flag --out "$H2H" 2>&1 | { grep -v "^WARNING" || true; }
  "$PY" "$GDIR/h2h_gpu_bench.py" --side cpp --precision "$prec" --system "$sys" --arch "$arch" \
    --batch "$b" --stages "$stages" --optimizers "$copts" $mala_flag --out "$H2H"
}

# =============================================================================
# 1. FP64 Parity (all 7 systems x {ferminet, psiformer}) & FP64 Throughput (B=256, 1024)
# =============================================================================
for sys in He Be C C_ccecp CH4 N2 C2H4; do
  for arch in ferminet psiformer; do
    if [[ "$sys" == "He" && "$arch" == "ferminet" ]]; then
      run_h2h fp64 "$sys" "$arch" 256 "parity,forward,energy,mcmc,train" "adam,kfac,spring" "adam,kfac,spring" "--mala"
    else
      run_h2h fp64 "$sys" "$arch" 256 "parity,forward,energy,mcmc" "" "" ""
    fi
  done
done

for sys in He C C_ccecp CH4 N2; do
  if [[ "$sys" == "CH4" ]]; then
    run_h2h fp64 "$sys" ferminet  1024 "forward,energy,mcmc,train" "spring" "adam,kfac,spring" ""
  else
    run_h2h fp64 "$sys" ferminet  1024 "forward,energy,mcmc" "" "" ""
  fi
  run_h2h fp64 "$sys" psiformer 1024 "forward,energy,mcmc" "" "" ""
done

# =============================================================================
# 2. FP32 Parity (all 7 systems x {ferminet, psiformer}) & FP32 Throughput (B=256, 1024, 4096)
# =============================================================================
# B = 256 (with FP32 parity vs JAX FP32 AND vs cached JAX FP64!)
run_h2h fp32 He      ferminet  256 "parity,forward,energy,mcmc,train" "adam,kfac,spring" "adam,kfac,spring" "--mala"
run_h2h fp32 Be      ferminet  256 "parity,forward,energy,mcmc"       ""                 "adam,kfac,spring" ""
run_h2h fp32 C       ferminet  256 "parity,forward,energy,mcmc,train" "adam,kfac,spring" "adam,kfac,spring" "--mala"
run_h2h fp32 C_ccecp ferminet  256 "parity,forward,energy,mcmc"       ""                 ""                 ""
run_h2h fp32 CH4     ferminet  256 "parity,forward,energy,mcmc,train" "adam,kfac,spring" "adam,kfac,spring" "--mala"
run_h2h fp32 N2      ferminet  256 "parity,forward,energy,mcmc"       ""                 "adam,kfac,spring" "--mala"
run_h2h fp32 C2H4    ferminet  256 "parity,forward,energy,mcmc"       ""                 "adam,kfac,spring" "--mala"

run_h2h fp32 He      psiformer 256 "parity,forward,energy,mcmc,train" "adam,spring"      "adam,kfac,spring" "--mala"
run_h2h fp32 Be      psiformer 256 "parity,forward,energy,mcmc"       ""                 ""                 ""
run_h2h fp32 C       psiformer 256 "parity,forward,energy,mcmc,train" "adam,spring"      "adam,kfac,spring" "--mala"
run_h2h fp32 C_ccecp psiformer 256 "parity,forward,energy,mcmc"       ""                 ""                 ""
run_h2h fp32 CH4     psiformer 256 "parity,forward,energy,mcmc,train" "adam,spring"      "adam,kfac,spring" "--mala"
run_h2h fp32 N2      psiformer 256 "parity,forward,energy,mcmc"       ""                 ""                 "--mala"
run_h2h fp32 C2H4    psiformer 256 "parity,forward,energy,mcmc"       ""                 ""                 "--mala"

# B = 1024 (sweet-spot single-GPU production batch)
run_h2h fp32 He      ferminet  1024 "forward,energy,mcmc,train" "adam,kfac,spring" "adam,kfac,spring" "--mala"
run_h2h fp32 Be      ferminet  1024 "forward,energy,mcmc,train" "spring"           "adam,kfac,spring" ""
run_h2h fp32 C       ferminet  1024 "forward,energy,mcmc,train" "adam,kfac,spring" "adam,kfac,spring" "--mala"
run_h2h fp32 C_ccecp ferminet  1024 "forward,energy,mcmc,train" "spring"           "adam,kfac,spring" ""
run_h2h fp32 CH4     ferminet  1024 "forward,energy,mcmc,train" "adam,kfac,spring" "adam,kfac,spring" "--mala"
run_h2h fp32 N2      ferminet  1024 "forward,energy,mcmc,train" "adam,spring"      "adam,kfac,spring" "--mala"
run_h2h fp32 C2H4    ferminet  1024 "forward,energy,mcmc,train" "adam,spring"      "adam,kfac,spring" "--mala"

run_h2h fp32 He      psiformer 1024 "forward,energy,mcmc"       ""                 "adam,kfac,spring" ""
run_h2h fp32 C       psiformer 1024 "forward,energy,mcmc,train" "adam,spring"      "adam,kfac,spring" "--mala"
run_h2h fp32 C_ccecp psiformer 1024 "forward,energy,mcmc"       ""                 ""                 ""
run_h2h fp32 CH4     psiformer 1024 "forward,energy,mcmc,train" "adam,spring"      "adam,kfac,spring" "--mala"
run_h2h fp32 N2      psiformer 1024 "forward,energy,mcmc,train" "spring"           "adam,kfac,spring" ""
run_h2h fp32 C2H4    psiformer 1024 "forward,energy,mcmc,train" "adam,spring"      "adam,kfac,spring" "--mala"

# B = 4096 (large-batch 24 GB VRAM scaling & OOM resilience check, incl. C2H4 16e Psiformer!)
run_h2h fp32 He      ferminet  4096 "forward,energy,mcmc,train" "adam,kfac,spring" "adam,kfac,spring" ""
run_h2h fp32 C       ferminet  4096 "forward,energy,mcmc,train" "adam,spring"      "adam,kfac,spring" ""
run_h2h fp32 C_ccecp ferminet  4096 "forward,energy,mcmc"       ""                 ""                 ""
run_h2h fp32 CH4     ferminet  4096 "forward,energy,mcmc,train" "adam,kfac,spring" "adam,kfac,spring" "--mala"
run_h2h fp32 N2      ferminet  4096 "forward,energy,mcmc,train" "spring"           "adam,kfac,spring" ""
run_h2h fp32 C2H4    ferminet  4096 "forward,energy,mcmc,train" "spring"           "adam,kfac,spring" ""

run_h2h fp32 C       psiformer 4096 "forward,energy,mcmc,train" "spring"           "adam,kfac,spring" ""
run_h2h fp32 CH4     psiformer 4096 "forward,energy,mcmc,train" "spring"           "adam,kfac,spring" ""
run_h2h fp32 N2      psiformer 4096 "forward,energy,mcmc"       ""                 ""                 ""
run_h2h fp32 C2H4    psiformer 4096 "forward,energy,mcmc,train" "adam,spring"      "adam,kfac,spring" ""

# =============================================================================
# 3. Convergence vs Wall-Clock Time on GPU7 (He, Li, Be, C_ccecp, CH4)
# =============================================================================
run_conv() {
  local prec=$1 sys=$2 opt=$3
  echo "=== [GPU7 Convergence $prec] $sys | opt=$opt | B=1024 ==="
  "$PY" "$GDIR/convergence_gpu_bench.py" --side cpp --precision "$prec" --system "$sys" --optimizer "$opt" --batch 1024 --out "$CONV"
  "$PY" "$GDIR/convergence_gpu_bench.py" --side jax --precision "$prec" --system "$sys" --optimizer "$opt" --batch 1024 --out "$CONV" 2>&1 | { grep -v "^WARNING" || true; }
}

run_conv fp32 He      spring
run_conv fp64 He      spring
run_conv fp32 He      kfac
run_conv fp32 Li      spring
run_conv fp32 Be      kfac
run_conv fp32 Be      spring
run_conv fp32 C_ccecp spring
run_conv fp32 CH4     spring

rm -rf /scratch/lyl/ferminet_cpp_gpu7/h2h_gpu_cache
echo "=== ALL PHASE 4D GPU7 BENCHMARKS COMPLETED SUCCESSFULLY ==="
