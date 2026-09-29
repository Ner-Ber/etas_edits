#!/bin/bash
#SBATCH -p debug
#SBATCH -N 1
#SBATCH -c 4
#SBATCH --mem=32G
#SBATCH --array=0-15%4
#SBATCH -o /data/neriberman/etas/logs/%x_%A_%a.out
#
# This node's Slurm CfgTRES does not include gres/gpu, so --gres=gpu:1
# stays pending. GPUs are claimed here with a lock file instead.

# ANSS MAGNET lr × batch search. Epochs are scored from a 300-epoch curve.
# Splits and Kumaraswamy support are checked against the ANSS FINE model.
#
#   sbatch --job-name=anss_magnet_grid scripts/sbatch_anss_magnet_grid.sh

set -euo pipefail

cd /data/neriberman/etas
mkdir -p /data/neriberman/etas/logs

source /opt/anaconda3/etc/profile.d/conda.sh
conda activate /data/neriberman/envs/etas_remote
export PROJ_DATA="$CONDA_PREFIX/share/proj" PROJ_LIB="$PROJ_DATA"
export PYTHONPATH="/data/neriberman/etas:/data/neriberman/eq_mag_prediction/eq_mag_prediction_clean-ifs${PYTHONPATH:+:$PYTHONPATH}"
export TF_FORCE_GPU_ALLOW_GROWTH=true
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export TF_NUM_INTRAOP_THREADS=1 TF_NUM_INTEROP_THREADS=1

GPU_LOCK_DIR=/data/neriberman/etas/outputs/anss_magnet_hparam_grid/gpu_locks
mkdir -p "$GPU_LOCK_DIR"
picked=""
for gpu in 0 1 3 4 5 6; do
  exec 9>"$GPU_LOCK_DIR/gpu${gpu}.lock"
  if flock -n 9; then
    util=$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits -i "$gpu" | tr -d ' ')
    if [ "${util:-100}" -lt 15 ]; then
      export CUDA_VISIBLE_DEVICES="$gpu"
      picked="$gpu"
      break
    fi
    flock -u 9
  fi
done
if [ -z "$picked" ]; then
  echo "No free A100 for this array task" >&2
  exit 1
fi
echo "Using CUDA_VISIBLE_DEVICES=$picked" 

/data/neriberman/envs/etas_remote/bin/python runnable_code/grid_search_anss_magnet.py run \
  --index "${SLURM_ARRAY_TASK_ID}" \
  --max-epochs 300
