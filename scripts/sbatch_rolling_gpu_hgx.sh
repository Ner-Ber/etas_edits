#!/bin/bash
#SBATCH -p debug
#SBATCH -N 1
#SBATCH -c 4
#SBATCH --mem=80G
#SBATCH -o /data/neriberman/etas/logs/%x_%j.out

# Same walk as scripts/sbatch_rolling_gpu.sh. This node does not advertise
# gres/gpu in CfgTRES, so --gres=gpu:1 never starts. Claim a free A100 with
# a lock instead. GPU 2 is another user's job. One job, one horizon: do not
# pass several horizons to one process (FeatureState rejects the time rewind).
#
#   sbatch --job-name=NAME scripts/sbatch_rolling_gpu_hgx.sh CONFIG HORIZONS OUTROOT SEEDS LOGNAME

set -euo pipefail

CONFIG=$1
HORIZONS=$2
OUTROOT=$3
SEEDS=$4
LOGNAME=$5

cd /data/neriberman/etas
mkdir -p /data/neriberman/etas/logs "$OUTROOT/seed_pool_logs/$LOGNAME"

source /opt/anaconda3/etc/profile.d/conda.sh
conda activate /data/neriberman/envs/etas_remote
export PROJ_DATA="$CONDA_PREFIX/share/proj" PROJ_LIB="$PROJ_DATA"
export ETAS_FINE_AH_GPU=1
export TF_FORCE_GPU_ALLOW_GROWTH=true
export MAGNET_INCREMENTAL_ENCODERS=1 MAGNET_INCREMENTAL_FEATURE_STATE=1 MAGNET_INCREMENTAL_SLIDING=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export TF_NUM_INTRAOP_THREADS=1 TF_NUM_INTEROP_THREADS=1

LOCK_DIR=/data/neriberman/etas/outputs/rolling_continuation_hauksson_pre_ridgecrest_short/gpu_locks
ANSS_LOCK_DIR=/data/neriberman/etas/outputs/anss_magnet_hparam_grid/gpu_locks
mkdir -p "$LOCK_DIR" "$ANSS_LOCK_DIR"

# FIFO: hold the queue lock until this job owns a GPU, then release it so
# the next waiter can block. The GPU lock fds stay open for the walk.
exec 8>"$LOCK_DIR/queue.lock"
flock 8

claim_gpu() {
  local gpu=$1 fd_gpu=$2 fd_anss=$3 util
  eval "exec ${fd_gpu}>\"$LOCK_DIR/gpu${gpu}.lock\""
  if ! flock -n "$fd_gpu"; then
    eval "exec ${fd_gpu}>&-"
    return 1
  fi
  eval "exec ${fd_anss}>\"$ANSS_LOCK_DIR/gpu${gpu}.lock\""
  if ! flock -n "$fd_anss"; then
    flock -u "$fd_gpu"
    eval "exec ${fd_gpu}>&-"
    eval "exec ${fd_anss}>&-"
    return 1
  fi
  util=$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits -i "$gpu" | tr -d ' ')
  if [ "${util:-100}" -ge 15 ]; then
    flock -u "$fd_anss"
    flock -u "$fd_gpu"
    eval "exec ${fd_gpu}>&-"
    eval "exec ${fd_anss}>&-"
    return 1
  fi
  export CUDA_VISIBLE_DEVICES="$gpu"
  return 0
}

picked=""
while [ -z "$picked" ]; do
  for gpu in 0 1 3 4 5 6; do
    if claim_gpu "$gpu" 9 10; then
      picked=$gpu
      break
    fi
  done
  if [ -z "$picked" ]; then
    echo "Waiting for a free GPU (0,1,3,4,5,6); GPU 2 is taken" >&2
    sleep 30
  fi
done
echo "Using CUDA_VISIBLE_DEVICES=$picked"
flock -u 8

/data/neriberman/envs/etas_remote/bin/python runnable_code/launch_rolling_seed_pool.py \
  --magnet-root /data/neriberman/eq_mag_prediction/eq_mag_prediction_clean-ifs \
  --config "$CONFIG" \
  --horizon-days "$HORIZONS" \
  --seeds "$SEEDS" \
  --max-workers 1 \
  --methods etas,FINE \
  --output-root "$OUTROOT" \
  --log-dir "$OUTROOT/seed_pool_logs/$LOGNAME"
