#!/usr/bin/env bash
# Run all configs in config/grid/ across 2 GPUs.
# Shuffles the list so heavy/light runs are interleaved between GPUs.
set -e

mkdir -p logs

# Deterministic shuffle (change SEED to reshuffle)
SEED=42
configs=($(ls config/*/dpgrid_h64_n4_d1024.json | shuf --random-source=<(yes "$SEED")))

n=${#configs[@]}
half=$(( (n + 1) / 2 ))
echo "Total configs: $n  |  GPU 0: $half  |  GPU 1: $((n - half))"

# GPU 0
(
  i=0
  for cfg in "${configs[@]:0:half}"; do
    i=$((i+1))
    name=$(basename "$cfg" .json)
    echo "[GPU 0] ($i/$half) starting $name at $(date '+%F %T')"
    CUDA_VISIBLE_DEVICES=0 lerobot-train --config_path="$cfg" \
        > "logs/${name}.log" 2>&1
    echo "[GPU 0] ($i/$half) finished $name at $(date '+%F %T')"
  done
  echo "[GPU 0] ALL DONE"
) > logs/gpu0.log 2>&1 &
PID0=$!

# GPU 1
(
  i=0
  total=$((n - half))
  for cfg in "${configs[@]:half}"; do
    i=$((i+1))
    name=$(basename "$cfg" .json)
    echo "[GPU 1] ($i/$total) starting $name at $(date '+%F %T')"
    CUDA_VISIBLE_DEVICES=1 lerobot-train --config_path="$cfg" \
        > "logs/${name}.log" 2>&1
    echo "[GPU 1] ($i/$total) finished $name at $(date '+%F %T')"
  done
  echo "[GPU 1] ALL DONE"
) > logs/gpu1.log 2>&1 &
PID1=$!

echo "GPU 0 pid=$PID0  |  GPU 1 pid=$PID1"
echo "Tail logs:  tail -f logs/gpu0.log logs/gpu1.log"
wait
echo "sweep complete"
