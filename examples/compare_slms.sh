#!/usr/bin/env bash
# Run every ContextGuard suite against several GGUF models, one llama-server each.
#
#   MODELS_DIR=~/models ./examples/compare_slms.sh
#
# Expects these files in $MODELS_DIR (any Q4_K_M instruct GGUF works; edit the list):
set -euo pipefail

MODELS_DIR=${MODELS_DIR:-$HOME/models}
CTX=${CTX:-8192}
OUT=${OUT:-reports}
declare -A MODELS=(
  [llama3.2-3b]="Llama-3.2-3B-Instruct-Q4_K_M.gguf"
  [phi3.5-mini]="Phi-3.5-mini-instruct-Q4_K_M.gguf"
  [qwen2.5-3b]="Qwen2.5-3B-Instruct-Q4_K_M.gguf"
  [gemma2-2b]="gemma-2-2b-it-Q4_K_M.gguf"
)

pids=(); args=(); port=8080
for name in "${!MODELS[@]}"; do
  file="$MODELS_DIR/${MODELS[$name]}"
  [[ -f "$file" ]] || { echo "skip $name: $file not found"; continue; }
  llama-server -m "$file" -c "$CTX" --port "$port" -ngl 99 --log-disable >/dev/null 2>&1 &
  pids+=($!); args+=(--url "http://127.0.0.1:$port" --model "$name")
  port=$((port + 1))
done
trap 'kill "${pids[@]}" 2>/dev/null || true' EXIT

[[ ${#args[@]} -gt 0 ]] || { echo "no models found in $MODELS_DIR"; exit 1; }

# wait for every server to load its model
for ((p = 8080; p < port; p++)); do
  until curl -sf "http://127.0.0.1:$p/health" >/dev/null; do sleep 1; done
done

contextguard run suites/ "${args[@]}" --seed 42 --report "$OUT" -q || true
echo "reports written to $OUT/"
