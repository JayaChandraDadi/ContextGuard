#!/usr/bin/env bash
# Run every ContextGuard suite against several GGUF models, one llama-server each.
#
#   MODELS_DIR=~/models ./examples/compare_slms.sh
#
# Expects these files in $MODELS_DIR (any Q4_K_M instruct GGUF works; edit the list).
# Each model gets its own server, so total RAM = sum of the models; on a 16 GB laptop run
# two or three at a time (comment the rest out).
set -euo pipefail

MODELS_DIR=${MODELS_DIR:-$HOME/models}
CTX=${CTX:-8192}
OUT=${OUT:-reports}
# label=filename pairs (plain array, so it also runs on macOS's bash 3.2)
MODELS=(
  "llama3.2-3b=Llama-3.2-3B-Instruct-Q4_K_M.gguf"
  "phi3.5-mini=Phi-3.5-mini-instruct-Q4_K_M.gguf"
  "qwen2.5-3b=Qwen2.5-3B-Instruct-Q4_K_M.gguf"
  "gemma2-2b=gemma-2-2b-it-Q4_K_M.gguf"
)
NGL=${NGL:-99}

pids=(); args=(); port=8080
for entry in "${MODELS[@]}"; do
  name=${entry%%=*}
  file="$MODELS_DIR/${entry#*=}"
  [[ -f "$file" ]] || { echo "skip $name: $file not found"; continue; }
  llama-server -m "$file" -c "$CTX" --port "$port" -ngl "$NGL" --log-disable >/dev/null 2>&1 &
  pids+=($!); args+=(--url "http://127.0.0.1:$port" --model "$name")
  port=$((port + 1))
done
trap '[[ ${#pids[@]} -gt 0 ]] && kill "${pids[@]}" 2>/dev/null || true' EXIT

[[ ${#args[@]} -gt 0 ]] || { echo "no models found in $MODELS_DIR"; exit 1; }

# wait for every server to load its model
for ((p = 8080; p < port; p++)); do
  until curl -sf "http://127.0.0.1:$p/health" >/dev/null; do sleep 1; done
done

contextguard run suites/ "${args[@]}" --seed 42 --report "$OUT" -q || true
echo "reports written to $OUT/"
