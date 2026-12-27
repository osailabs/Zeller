#!/usr/bin/env bash
# Zero-Python multi-GPU / multi-node SPMD launcher for Zeller (replaces torchrun).
#
# Usage:
#   bash scripts/zeller_run.sh --nproc 8 -- ./zig-out/bin/zeller --preset frontier1b --precision fp8 --steps 100
#   bash scripts/zeller_run.sh --nproc 8 --nnodes 2 --node-rank 0 --rdv-file /shared/zeller.rdv -- ./zig-out/bin/zeller ...

set -euo pipefail

NPROC=1
NNODES=1
NODE_RANK=0
RDV_FILE=""
AUTO_RDV=1

while [[ $# -gt 0 ]]; do
  case "$1" in
    --nproc|--nproc-per-node)
      NPROC="$2"
      shift 2
      ;;
    --nnodes)
      NNODES="$2"
      shift 2
      ;;
    --node-rank)
      NODE_RANK="$2"
      shift 2
      ;;
    --rdv-file|--rendezvous)
      RDV_FILE="$2"
      AUTO_RDV=0
      shift 2
      ;;
    --)
      shift
      break
      ;;
    -h|--help)
      echo "Usage: $0 [--nproc N] [--nnodes M] [--node-rank R] [--rdv-file PATH] -- <zeller-binary> [args...]"
      exit 0
      ;;
    *)
      break
      ;;
  esac
done

if [[ $# -lt 1 ]]; then
  echo "[zeller_run] Error: missing command after '--'." >&2
  exit 2
fi

if [[ "$NPROC" -lt 1 || "$NNODES" -lt 1 || "$NODE_RANK" -lt 0 || "$NODE_RANK" -ge "$NNODES" ]]; then
  echo "[zeller_run] Error: invalid topology (nproc=${NPROC}, nnodes=${NNODES}, node_rank=${NODE_RANK})." >&2
  exit 2
fi

WORLD_SIZE=$((NPROC * NNODES))
if [[ -z "$RDV_FILE" ]]; then
  if [[ "$NNODES" -gt 1 ]]; then
    echo "[zeller_run] Error: --rdv-file is required when --nnodes > 1 (got nnodes=${NNODES})." >&2
    exit 2
  fi
  RDV_HOST="$(hostname 2>/dev/null || echo node)"
  RDV_TS="$(date +%s%N 2>/dev/null || date +%s)"
  RDV_RAND="${RANDOM:-0}"
  RDV_FILE="/tmp/zeller_rdv_${RDV_HOST}_${RDV_TS}_${RDV_RAND}_$$.bin"
fi

PIDS=()
cleanup() {
  for pid in "${PIDS[@]:-}"; do
    if [[ -n "$pid" ]] && kill -0 "$pid" 2>/dev/null; then
      kill -TERM "$pid" 2>/dev/null || true
    fi
  done
  if [[ "$AUTO_RDV" -eq 1 && -n "$RDV_FILE" ]]; then
    rm -f "$RDV_FILE" "${RDV_FILE}.tmp"
  fi
}
trap cleanup EXIT INT TERM

if [[ "$AUTO_RDV" -eq 1 ]]; then
  rm -f "$RDV_FILE" "${RDV_FILE}.tmp"
fi

echo "[zeller_run] Launching WORLD_SIZE=${WORLD_SIZE} (nproc=${NPROC}, nnodes=${NNODES}, node_rank=${NODE_RANK}, rdv=${RDV_FILE})"
for ((local_r = 0; local_r < NPROC; local_r++)); do
  global_r=$((NODE_RANK * NPROC + local_r))
  RANK="$global_r" \
  LOCAL_RANK="$local_r" \
  WORLD_SIZE="$WORLD_SIZE" \
  ZELLER_RENDEZVOUS_FILE="$RDV_FILE" \
  "$@" &
  PIDS+=("$!")
done

FAIL=0
REMAINING="${#PIDS[@]}"
while [[ "$REMAINING" -gt 0 ]]; do
  if ! wait -n "${PIDS[@]}"; then
    FAIL=1
    echo "[zeller_run] A rank exited with non-zero status; terminating remaining ranks." >&2
    for pid in "${PIDS[@]}"; do
      if kill -0 "$pid" 2>/dev/null; then
        kill -TERM "$pid" 2>/dev/null || true
      fi
    done
    break
  fi
  REMAINING=$((REMAINING - 1))
done

# Reap any remaining children so none linger as zombies.
for pid in "${PIDS[@]}"; do
  if ! wait "$pid" 2>/dev/null; then
    FAIL=1
  fi
done

if [[ "$FAIL" -ne 0 ]]; then
  echo "[zeller_run] One or more ranks exited with non-zero status." >&2
  exit 1
fi
echo "[zeller_run] All ${NPROC} local ranks completed cleanly."
