#!/bin/bash
# Submit Hauksson full-test-set (Berman et al.) v4 (NumPy magnitude sampler + int ingest)
# workflow on HGX via Slurm.
#
# Defaults to --dry-run (prints exact sbatch commands without submitting).
# Pass --smoke to run Stage 0 inversion preseed + a 1-seed smoke check (7d & 0.5d).
# Pass --submit to submit the full dependency-chained 6-horizon x 30-seed campaign:
#   Stage 0: CPU ETAS anchor inversion preseed (23 anchors; v3 untouched)
#   Stage 1: 6 seed chunks x 5 seeds (0..29) per horizon from step_000 on GPUs
#   Stage 2: Stage 3 cache_rolling_analysis + audit chained per horizon via afterok
#
# Examples:
#   bash scripts/submit_hauksson_full_v4_numpy_hgx.sh                     # dry-run plan
#   bash scripts/submit_hauksson_full_v4_numpy_hgx.sh --smoke             # preseed + seed 0 smoke
#   bash scripts/submit_hauksson_full_v4_numpy_hgx.sh --submit            # full 6-horizon 30-seed campaign
#   bash scripts/submit_hauksson_full_v4_numpy_hgx.sh --submit --horizons 0.5,1,4 \
#     --config config/rolling_continuation_hauksson_pre_ridgecrest_short_v4_numpy_hgx.json \
#     --out-prefix outputs/rolling_continuation_hauksson_pre_ridgecrest_short_v4_numpy

set -euo pipefail

MODE="dry-run"
SKIP_PRESEED=0
HORIZONS_ARG="300,60,7,4,1,0.5"
CONFIG="config/rolling_continuation_hauksson_full_v4_numpy_hgx.json"
OUT_PREFIX="outputs/rolling_continuation_hauksson_full_v4_numpy"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dry-run) MODE="dry-run"; shift ;;
    --smoke) MODE="smoke"; shift ;;
    --submit) MODE="submit"; shift ;;
    --skip-preseed) SKIP_PRESEED=1; shift ;;
    --horizons) HORIZONS_ARG="$2"; shift 2 ;;
    --config) CONFIG="$2"; shift 2 ;;
    --out-prefix) OUT_PREFIX="$2"; shift 2 ;;
    -h|--help)
      sed -n '2,19p' "$0"
      exit 0
      ;;
    *)
      echo "Unknown argument: $1" >&2
      exit 2
      ;;
  esac
done

submit_cmd() {
  if [[ "$MODE" == "dry-run" ]]; then
    echo "[DRY-RUN] $*" >&2
    echo "DRYID"
  else
    local jid
    jid=$("$@")
    echo "[SUBMITTED] job=${jid} :: $*" >&2
    echo "$jid"
  fi
}

PRESEED_DEP=()
if [[ "$SKIP_PRESEED" -eq 0 ]]; then
  PRESEED_ID=$(submit_cmd sbatch --parsable scripts/sbatch_hauksson_full_v4_numpy_preseed.sh "$HORIZONS_ARG" "$CONFIG" "$OUT_PREFIX")
  PRESEED_DEP=(--dependency="afterok:${PRESEED_ID}")
fi

if [[ "$MODE" == "smoke" ]]; then
  for h in 7 0.5; do
    out="${OUT_PREFIX}_h${h}d"
    submit_cmd sbatch --parsable \
      "${PRESEED_DEP[@]}" \
      --job-name="hfv4_smoke_${h}d_s0" \
      scripts/sbatch_hauksson_full_v3_walk.sh \
      "$h" "0" "0" "horizon_${h}d_seed0_smoke" "$CONFIG" "$out" >/dev/null
  done
  echo "Smoke jobs queued (seed 0 on 7d and 0.5d). Inspect outputs, then rerun with --submit --skip-preseed."
  exit 0
fi

# Six balanced 5-seed chunks covering seeds 0..29.
SEED_CHUNKS=(
  "0,1,2,3,4:s0_4"
  "5,6,7,8,9:s5_9"
  "10,11,12,13,14:s10_14"
  "15,16,17,18,19:s15_19"
  "20,21,22,23,24:s20_24"
  "25,26,27,28,29:s25_29"
)

IFS=',' read -r -a HORIZONS <<< "$HORIZONS_ARG"
for h in "${HORIZONS[@]}"; do
  h="${h// /}"
  [[ -z "$h" ]] && continue
  out="${OUT_PREFIX}_h${h}d"
  chunk_ids=()
  for spec in "${SEED_CHUNKS[@]}"; do
    seeds="${spec%%:*}"
    tag="${spec##*:}"
    jid=$(submit_cmd sbatch --parsable \
      "${PRESEED_DEP[@]}" \
      --job-name="hfv4_${h}d_${tag}" \
      scripts/sbatch_hauksson_full_v3_walk.sh \
      "$h" "0" "$seeds" "horizon_${h}d_${tag}" "$CONFIG" "$out")
    chunk_ids+=("$jid")
  done

  dep_join=$(IFS=':'; echo "${chunk_ids[*]}")
  submit_cmd sbatch --parsable \
    --dependency="afterok:${dep_join}" \
    --job-name="hfv4_score_${h}d" \
    scripts/sbatch_hauksson_full_v3_score.sh \
    "$h" "$CONFIG" "$out" >/dev/null
done

if [[ "$MODE" == "dry-run" ]]; then
  echo "Dry-run complete. Re-run with --smoke or --submit on HGX."
else
  echo "All Hauksson full-test v4 (NumPy) jobs submitted. Monitor with: squeue -u neriberman"
fi
