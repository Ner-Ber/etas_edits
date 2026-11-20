#!/bin/bash
#SBATCH -p debug
#SBATCH -N 1
#SBATCH -c 1
#SBATCH --mem=40G
#SBATCH --gres=gpu:1
#SBATCH -o /data/neriberman/etas/logs/%x_%j.out

# HGX Slurm launcher for Hauksson pre-Ridgecrest v3 rolling ETAS/FINE runs.
#
# Single seed or comma-separated seed list (one horizon per job):
#   sbatch --job-name=hv3_7d_s0 scripts/sbatch_rolling_v3_hgx.sh \
#     config/rolling_continuation_hauksson_pre_ridgecrest_v3.json \
#     7 \
#     outputs/rolling_continuation_hauksson_pre_ridgecrest_v3_h7d \
#     0 \
#     horizon_7d_seed_0
#
# Slurm job array (pass ARRAY as arg 4 to use SLURM_ARRAY_TASK_ID as seed):
#   sbatch --job-name=hv3_0.5d --array=0-29%6 scripts/sbatch_rolling_v3_hgx.sh \
#     config/rolling_continuation_hauksson_pre_ridgecrest_v3.json \
#     0.5 \
#     outputs/rolling_continuation_hauksson_pre_ridgecrest_v3_h0.5d \
#     ARRAY
#
# One job, one horizon: do not pass multiple horizons to one process
# (FeatureState rejects the time rewind between horizons).

set -euo pipefail

CONFIG=$1
HORIZON=$2
OUTROOT=$3
SEEDS_ARG=${4:-ARRAY}
LOGNAME=${5:-}

if [ "$SEEDS_ARG" = "ARRAY" ]; then
  if [ -z "${SLURM_ARRAY_TASK_ID:-}" ]; then
    echo "ERROR: SEEDS=ARRAY requires a Slurm job array (--array=...)" >&2
    exit 2
  fi
  SEEDS="$SLURM_ARRAY_TASK_ID"
  LOGNAME="${LOGNAME:-horizon_${HORIZON}d_seed_${SEEDS}}"
else
  SEEDS="$SEEDS_ARG"
  LOGNAME="${LOGNAME:-horizon_${HORIZON}d_seeds_${SEEDS//,/_}}"
fi

case "$HORIZON" in
  *,*)
    echo "ERROR: Pass a single horizon per Slurm job (got '$HORIZON')." >&2
    exit 2
    ;;
esac

# Guard: never write into earlier output roots.
case "$OUTROOT" in
  *rolling_continuation_hauksson_pre_ridgecrest_short|*rolling_continuation_hauksson_pre_ridgecrest_short/|*rolling_continuation_hauksson_pre_ridgecrest_short_v2|*rolling_continuation_hauksson_pre_ridgecrest_short_v2/)
    echo "ERROR: Refusing to write to earlier output root: $OUTROOT" >&2
    exit 2
    ;;
esac

cd /data/neriberman/etas
mkdir -p /data/neriberman/etas/logs "$OUTROOT/seed_pool_logs/$LOGNAME"

# Slurm allocates the GPU via --gres=gpu:1; never hardcode CUDA_VISIBLE_DEVICES.
GPU_ID="${CUDA_VISIBLE_DEVICES:-}"
if [ -z "$GPU_ID" ]; then
  echo "ERROR: CUDA_VISIBLE_DEVICES was not set by Slurm (--gres=gpu:1 required)." >&2
  exit 1
fi

# Per-GPU flock prevents VRAM collisions across queued/co-scheduled GPU jobs.
LOCK_DIR="/data/neriberman/etas/outputs/rolling_continuation_hauksson_pre_ridgecrest_v3_gpu_locks"
mkdir -p "$LOCK_DIR"
GPU_LOCK_KEY="${GPU_ID//[^A-Za-z0-9_-]/_}"
exec 9>"$LOCK_DIR/gpu_${GPU_LOCK_KEY}.lock"
echo "Acquiring flock on $LOCK_DIR/gpu_${GPU_LOCK_KEY}.lock (Slurm GPU=$GPU_ID)..."
flock 9

# Ensure >=4 GiB free VRAM on the Slurm-assigned GPU (worker peak ~0.5 GiB).
if [[ "$GPU_ID" =~ ^[0-9]+$ ]]; then
  while true; do
    free_mib=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "$GPU_ID" | tr -d ' ')
    if [ "${free_mib:-0}" -ge 4000 ]; then
      echo "GPU $GPU_ID ready (${free_mib} MiB free)."
      break
    fi
    echo "Waiting for >=4000 MiB free on GPU $GPU_ID (currently ${free_mib:-0} MiB)..." >&2
    sleep 30
  done
fi

source /opt/anaconda3/etc/profile.d/conda.sh
conda activate /data/neriberman/envs/etas_remote

WORKERS="${SLURM_CPUS_PER_TASK:-1}"
export PROJ_DATA="$CONDA_PREFIX/share/proj"
export PROJ_LIB="$PROJ_DATA"
export ETAS_FINE_AH_GPU=1
export TF_FORCE_GPU_ALLOW_GROWTH=true
export MAGNET_INCREMENTAL_ENCODERS=1
export MAGNET_INCREMENTAL_FEATURE_STATE=1
export MAGNET_INCREMENTAL_SLIDING=1

echo "job_id=${SLURM_JOB_ID:-none} array_task=${SLURM_ARRAY_TASK_ID:-none} gpu=$GPU_ID workers=$WORKERS horizon=$HORIZON seeds=$SEEDS outroot=$OUTROOT"
echo "branch=$(git -C /data/neriberman/etas branch --show-current) head=$(git -C /data/neriberman/etas rev-parse --short HEAD)"

export OMP_NUM_THREADS=$WORKERS
export OPENBLAS_NUM_THREADS=$WORKERS
export MKL_NUM_THREADS=$WORKERS
export VECLIB_MAXIMUM_THREADS=$WORKERS
export NUMEXPR_NUM_THREADS=$WORKERS
export TF_NUM_INTRAOP_THREADS=$WORKERS
export TF_NUM_INTEROP_THREADS=$WORKERS

/data/neriberman/envs/etas_remote/bin/python runnable_code/launch_rolling_seed_pool.py \
  --magnet-root /data/neriberman/eq_mag_prediction/eq_mag_prediction_clean-ifs \
  --config "$CONFIG" \
  --horizon-days "$HORIZON" \
  --seeds "$SEEDS" \
  --max-workers "$WORKERS" \
  --methods etas,FINE \
  --output-root "$OUTROOT" \
  --log-dir "$OUTROOT/seed_pool_logs/$LOGNAME"
